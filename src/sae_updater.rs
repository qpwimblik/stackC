//! Offline SAE/SAI Runner & Game/Demo Auto-Updater Engine (`sae_updater`).
//!
//! Pure Rust (`std`-only), zero network sockets. Synchronizes:
//! 1. Runner system binaries (`sae_runner.exe`, `sae_runner_front_end.exe`, `sc_top_runs.exe`,
//!    and `sae_updater.exe` self-update) into BOTH `%LOCALAPPDATA%\Programs\SAE_Runner\`
//!    and `%USERPROFILE%\sae_lib\medium\base_exs\`.
//! 2. All workspace games & demos (`games/*.sai`, `examples/*.sai`) into `%USERPROFILE%\sae_lib\`
//!    whenever SHA-256 changes on the workspace side or installed `.sae` / media needs repair.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, UNIX_EPOCH};

use crate::daemon_common::{
    cleanup_staged_prev_exe, clear_stop_signal_file, is_named_mutex_held,
    is_stop_signal_present, parse_kv_config_file, resolve_config_file_path,
    write_stop_signal, NamedMutexGuard,
};
use crate::sae;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

pub const CONFIG_FILE_NAME: &str = "sae_updater_config.txt";
pub const STATE_FILE_NAME: &str = "sae_updater_state.txt";
pub const STATUS_FILE_NAME: &str = "sae_updater_status.txt";
pub const LOG_FILE_NAME: &str = "sae_updater.log";
pub const STOP_SIGNAL_NAME: &str = "sae_updater.stop";
pub const DELETED_APPS_FILE_NAME: &str = "sae_deleted_apps.txt";
pub const DAEMON_MUTEX_NAME: &str = "Local\\STACKC_SAE_UPDATER_DAEMON_MUTEX";

const MAX_LOG_BYTES: u64 = 256 * 1024;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub struct SaeUpdaterSingleInstance(NamedMutexGuard);

impl SaeUpdaterSingleInstance {
    pub fn try_acquire() -> Option<Self> {
        NamedMutexGuard::try_acquire_named(DAEMON_MUTEX_NAME).map(Self)
    }

    pub fn release(self) {
        self.0.release();
    }
}

pub fn is_daemon_running() -> bool {
    is_named_mutex_held(DAEMON_MUTEX_NAME)
}

pub use crate::deep_io::now_secs as now_epoch_secs;

fn file_len_and_mtime_nanos(path: &Path) -> Option<(u64, u128)> {
    let md = fs::metadata(path).ok()?;
    let len = md.len();
    let mtime = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Some((len, mtime))
}

pub fn is_valid_pe_file(path: &Path) -> bool {
    let Ok(bytes) = fs::read(path) else {
        return false;
    };
    bytes.len() >= 4096 && bytes.starts_with(b"MZ")
}

pub fn request_daemon_stop(install_dir: &Path) -> Result<(), String> {
    write_stop_signal(install_dir, STOP_SIGNAL_NAME)
}

pub fn clear_stop_signal(install_dir: &Path) {
    clear_stop_signal_file(install_dir, STOP_SIGNAL_NAME);
}

pub fn is_stop_requested(install_dir: &Path) -> bool {
    is_stop_signal_present(install_dir, STOP_SIGNAL_NAME)
}

pub fn cleanup_prev_exe(current_exe: &Path) {
    cleanup_staged_prev_exe(current_exe, "sae_updater");
}

#[derive(Clone, Debug)]
pub struct SaeUpdaterConfig {
    pub workspace: PathBuf,
    pub sae_lib_dir: PathBuf,
    pub install_dir: PathBuf,
    pub poll_interval_secs: u64,
    pub auto_update_runners: bool,
    pub auto_update_apps: bool,
    pub auto_self_update: bool,
    pub offline_only: bool,
}

pub fn default_sae_lib_dir() -> PathBuf {
    if let Some(up) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        return PathBuf::from(up).join("sae_lib");
    }
    PathBuf::from("C:\\Users\\Public\\sae_lib")
}

pub fn default_install_dir() -> PathBuf {
    if let Some(la) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(la).join("Programs").join("SAE_Runner");
    }
    default_sae_lib_dir().join("medium").join("base_exs")
}

pub fn resolve_default_workspace() -> PathBuf {
    crate::daemon_common::resolve_stackc_workspace(
        "selfhost",
        "sae_runner.sc",
        CONFIG_FILE_NAME,
        Some(r"C:\Users\qpwim\.gemini\antigravity\scratch\stackC"),
    )
}

fn sae_default_config_for_dir(install_dir: &Path, workspace: &Path) -> SaeUpdaterConfig {
    SaeUpdaterConfig {
        workspace: workspace.to_path_buf(),
        sae_lib_dir: default_sae_lib_dir(),
        install_dir: install_dir.to_path_buf(),
        poll_interval_secs: 20,
        auto_update_runners: true,
        auto_update_apps: true,
        auto_self_update: true,
        offline_only: true,
    }
}

pub fn default_config_for_dir(install_dir: &Path, workspace: &Path) -> SaeUpdaterConfig {
    sae_default_config_for_dir(install_dir, workspace)
}

fn sae_format_config_text(cfg: &SaeUpdaterConfig) -> String {
    format!(
        "# sae_updater configuration (offline-first auto-updater for SAE/SAI runners, games, and demos)\r\n\
workspace={}\r\n\
sae_lib_dir={}\r\n\
poll_interval_secs={}\r\n\
auto_update_runners={}\r\n\
auto_update_apps={}\r\n\
auto_self_update={}\r\n\
offline_only={}\r\n",
        cfg.workspace.display(),
        cfg.sae_lib_dir.display(),
        cfg.poll_interval_secs,
        cfg.auto_update_runners,
        cfg.auto_update_apps,
        cfg.auto_self_update,
        cfg.offline_only
    )
}

pub fn format_config_text(cfg: &SaeUpdaterConfig) -> String {
    sae_format_config_text(cfg)
}

fn parse_sae_updater_config(override_path: Option<&Path>) -> SaeUpdaterConfig {
    let ws_default = resolve_default_workspace();
    let (chosen, install_dir) =
        resolve_config_file_path(override_path, &default_install_dir(), CONFIG_FILE_NAME, None);
    let mut cfg = default_config_for_dir(&install_dir, &ws_default);

    for (k, val) in parse_kv_config_file(&chosen) {
        match k.as_str() {
            "workspace" if !val.is_empty() => cfg.workspace = PathBuf::from(val),
            "sae_lib_dir" if !val.is_empty() => cfg.sae_lib_dir = PathBuf::from(val),
            "poll_interval_secs" => {
                if let Ok(n) = val.parse::<u64>() {
                    cfg.poll_interval_secs = n.clamp(5, 3600);
                }
            }
            "auto_update_runners" => {
                cfg.auto_update_runners = val.eq_ignore_ascii_case("true") || val == "1";
            }
            "auto_update_apps" => {
                cfg.auto_update_apps = val.eq_ignore_ascii_case("true") || val == "1";
            }
            "auto_self_update" => {
                cfg.auto_self_update = val.eq_ignore_ascii_case("true") || val == "1";
            }
            "offline_only" => {
                cfg.offline_only = val.eq_ignore_ascii_case("true") || val == "1";
            }
            _ => {}
        }
    }
    cfg
}

pub fn load_config(override_path: Option<&Path>) -> SaeUpdaterConfig {
    parse_sae_updater_config(override_path)
}

#[derive(Clone, Debug)]
pub struct RunnerStateEntry {
    pub len: u64,
    pub mtime_nanos: u128,
    pub sha256: String,
    pub updated_epoch: u64,
}

#[derive(Clone, Debug)]
pub struct AppStateEntry {
    pub source_rel: String,
    pub len: u64,
    pub mtime_nanos: u128,
    pub sha256: String,
    pub media_files: usize,
    pub updated_epoch: u64,
}

#[derive(Default, Clone, Debug)]
pub struct SaeSyncState {
    pub runners: BTreeMap<String, RunnerStateEntry>,
    pub apps: BTreeMap<String, AppStateEntry>,
}

fn load_sync_state(path: &Path) -> SaeSyncState {
    let mut st = SaeSyncState::default();
    let Ok(txt) = fs::read_to_string(path) else {
        return st;
    };
    for line in txt.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = t.split('|').collect();
        match parts.as_slice() {
            ["RUNNER", name, len_s, mt_s, sha, ep_s] => {
                if let (Ok(len), Ok(mtime_nanos), Ok(updated_epoch)) =
                    (len_s.parse::<u64>(), mt_s.parse::<u128>(), ep_s.parse::<u64>())
                {
                    st.runners.insert(
                        (*name).to_string(),
                        RunnerStateEntry {
                            len,
                            mtime_nanos,
                            sha256: (*sha).to_string(),
                            updated_epoch,
                        },
                    );
                }
            }
            ["APP", slug, rel, len_s, mt_s, sha, med_s, ep_s] => {
                if let (Ok(len), Ok(mtime_nanos), Ok(media_files), Ok(updated_epoch)) = (
                    len_s.parse::<u64>(),
                    mt_s.parse::<u128>(),
                    med_s.parse::<usize>(),
                    ep_s.parse::<u64>(),
                ) {
                    st.apps.insert(
                        (*slug).to_string(),
                        AppStateEntry {
                            source_rel: (*rel).to_string(),
                            len,
                            mtime_nanos,
                            sha256: (*sha).to_string(),
                            media_files,
                            updated_epoch,
                        },
                    );
                }
            }
            _ => {}
        }
    }
    st
}

fn save_sync_state(path: &Path, st: &SaeSyncState) -> Result<(), String> {
    if let Some(par) = path.parent() {
        fs::create_dir_all(par).map_err(|e| format!("state_mkdir_err:{}", e))?;
    }
    let mut out = String::from("# sae_updater persistent SHA-256 sync state\n");
    for (name, e) in &st.runners {
        out.push_str(&format!(
            "RUNNER|{}|{}|{}|{}|{}\n",
            name, e.len, e.mtime_nanos, e.sha256, e.updated_epoch
        ));
    }
    for (slug, e) in &st.apps {
        let rel_clean = e.source_rel.replace('|', "_");
        out.push_str(&format!(
            "APP|{}|{}|{}|{}|{}|{}|{}\n",
            slug, rel_clean, e.len, e.mtime_nanos, e.sha256, e.media_files, e.updated_epoch
        ));
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, out).map_err(|e| format!("state_write_err:{}", e))?;
    let _ = fs::remove_file(path);
    fs::rename(&tmp, path).map_err(|e| format!("state_rename_err:{}", e))
}

fn append_log(log_path: &Path, msg: &str) {
    if let Some(par) = log_path.parent() {
        let _ = fs::create_dir_all(par);
    }
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(f, "[{}] {}", now_epoch_secs(), msg);
    }
    let _ = crate::deep_log_pruner::prune_plain_log_if_oversize(
        log_path,
        160,
        MAX_LOG_BYTES as usize,
    );
}

/// Resolves the newest valid PE candidate among the provided paths.
pub fn resolve_newest_valid_pe(candidates: &[PathBuf]) -> Option<PathBuf> {
    let mut best: Option<(u128, PathBuf)> = None;
    for p in candidates {
        if !p.is_file() || !is_valid_pe_file(p) {
            continue;
        }
        let mtime = file_len_and_mtime_nanos(p).map(|(_, m)| m).unwrap_or(0);
        let replace = match &best {
            None => true,
            Some((bm, _)) => mtime > *bm,
        };
        if replace {
            best = Some((mtime, p.clone()));
        }
    }
    best.map(|(_, p)| p)
}

pub fn runner_candidates(workspace: &Path, name: &str) -> Vec<PathBuf> {
    let rel_release = workspace.join("target").join("release").join(name);
    let rel_root = workspace.join(name);
    match name {
        "sc_top_runs.exe" | "sae_updater.exe" => vec![rel_release, rel_root],
        _ => vec![rel_root, rel_release],
    }
}

/// Atomically installs/updates `dst` from `src`, verifying PE header, SHA-256, and optional smoke gate.
/// Returns `Ok((updated, sha256))`.
pub fn copy_exe_atomic_verified(
    src: &Path,
    dst: &Path,
    smoke_arg: Option<&str>,
    expected_substr: Option<&str>,
) -> Result<(bool, String), String> {
    if !src.is_file() || !is_valid_pe_file(src) {
        return Err(format!("invalid_source_pe:{}", src.display()));
    }
    let src_sha = sae::sc_sha256_file(&src.to_string_lossy());
    if src_sha.is_empty() {
        return Err(format!("sha256_failed:{}", src.display()));
    }
    if dst.is_file() {
        let dst_sha = sae::sc_sha256_file(&dst.to_string_lossy());
        if dst_sha == src_sha && is_valid_pe_file(dst) {
            return Ok((false, src_sha));
        }
    }
    if let Some(par) = dst.parent() {
        fs::create_dir_all(par).map_err(|e| format!("mkdir_dst_err:{}", e))?;
    }
    let stem = dst
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("binary");
    let dir = dst.parent().unwrap_or_else(|| Path::new("."));
    let staged = dir.join(format!("{}.new.exe", stem));
    let prev = dir.join(format!("{}.prev.exe", stem));

    let _ = fs::remove_file(&staged);
    fs::copy(src, &staged).map_err(|e| format!("stage_copy_err:{}", e))?;
    let staged_sha = sae::sc_sha256_file(&staged.to_string_lossy());
    if staged_sha != src_sha {
        let _ = fs::remove_file(&staged);
        return Err("staged_sha_mismatch".into());
    }

    if let Some(arg) = smoke_arg {
        let mut cmd = Command::new(&staged);
        cmd.arg(arg);
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);
        let out = cmd.output().map_err(|e| {
            let _ = fs::remove_file(&staged);
            format!("smoke_spawn_err:{}", e)
        })?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        let expect_ok = expected_substr.map_or(true, |sub| stdout.contains(sub));
        if !out.status.success() || !expect_ok {
            let _ = fs::remove_file(&staged);
            return Err(format!("smoke_failed:{}", stdout.trim()));
        }
    }

    if prev.exists() {
        let _ = fs::remove_file(&prev);
    }
    if dst.exists() {
        fs::rename(dst, &prev).map_err(|e| {
            let _ = fs::remove_file(&staged);
            format!("rename_dst_to_prev_err:{}", e)
        })?;
    }
    if let Err(e) = fs::rename(&staged, dst) {
        if prev.exists() {
            if let Err(re) = fs::rename(&prev, dst) {
                eprintln!("rollback_rename_err:{}", re);
            }
        }
        let _ = fs::remove_file(&staged);
        return Err(format!("rename_staged_to_dst_err:{}", e));
    }
    if prev.exists() {
        let _ = fs::remove_file(&prev);
    }
    Ok((true, staged_sha))
}

#[derive(Clone, Debug)]
pub struct SelfUpdateCheck {
    pub current_sha256: String,
    pub source_sha256: String,
    pub available: bool,
    pub reason: String,
    pub source_path: Option<PathBuf>,
}

pub fn check_self_update(current_exe: &Path, workspace: &Path) -> SelfUpdateCheck {
    let cur_sha = sae::sc_sha256_file(&current_exe.to_string_lossy());
    let Some(src) = resolve_newest_valid_pe(&runner_candidates(workspace, "sae_updater.exe")) else {
        return SelfUpdateCheck {
            current_sha256: cur_sha,
            source_sha256: String::new(),
            available: false,
            reason: "source_missing".into(),
            source_path: None,
        };
    };
    let src_sha = sae::sc_sha256_file(&src.to_string_lossy());
    let available = !cur_sha.is_empty() && !src_sha.is_empty() && cur_sha != src_sha;
    SelfUpdateCheck {
        current_sha256: cur_sha,
        source_sha256: src_sha,
        available,
        reason: if available {
            "update_ready".into()
        } else {
            "up_to_date".into()
        },
        source_path: Some(src),
    }
}

pub fn apply_self_update_atomic(
    cur_exe: &Path,
    src_exe: &Path,
    config_override: Option<&Path>,
) -> Result<(bool, String), String> {
    let (updated, sha) = copy_exe_atomic_verified(
        src_exe,
        cur_exe,
        Some("--self-check"),
        Some("SAE_UPDATER_SELF_CHECK_OK"),
    )?;
    if updated {
        let mut cmd = Command::new(cur_exe);
        cmd.arg("--daemon").arg("--post-update");
        if let Some(cp) = config_override {
            cmd.arg("--config").arg(cp);
        }
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);
        let _ = cmd.spawn();
    }
    Ok((updated, sha))
}

#[derive(Clone, Debug)]
pub struct SaiCandidate {
    pub path: PathBuf,
    pub rel_path: String,
    pub slug: String,
    pub sha256: String,
    pub media_count: usize,
    pub len: u64,
    pub mtime_nanos: u128,
    pub in_games: bool,
    pub filename_len: usize,
}

fn json_str_local(json: &str, key: &str) -> String {
    let pat = format!("\"{}\":\"", key);
    let Some(pos) = json.find(&pat) else {
        return String::new();
    };
    let st = pos + pat.len();
    let Some(rel_end) = json[st..].find('"') else {
        return String::new();
    };
    json[st..st + rel_end].to_string()
}

fn json_bool_local(json: &str, key: &str) -> bool {
    let pat = format!("\"{}\":true", key);
    json.contains(&pat)
}

fn json_usize_local(json: &str, key: &str) -> usize {
    let pat = format!("\"{}\":", key);
    let Some(pos) = json.find(&pat) else {
        return 0;
    };
    let rest = json[pos + pat.len()..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse::<usize>().unwrap_or(0)
}

/// Discovers and validates workspace `.sai` bundles across `games/` and `examples/`,
/// deduplicating shared slugs deterministically (newest mtime wins, tie-break `games/` > `examples/`).
pub fn discover_workspace_sai_bundles(workspace: &Path) -> (Vec<SaiCandidate>, Vec<String>) {
    let mut raw_paths: Vec<(bool, String, PathBuf)> = Vec::new();
    for (dir, in_games) in [("games", true), ("examples", false)] {
        let sub = workspace.join(dir);
        if let Ok(rd) = fs::read_dir(&sub) {
            for ent in rd.flatten() {
                let p = ent.path();
                let is_sai = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("sai"))
                    .unwrap_or(false);
                if is_sai && p.is_file() {
                    let fname = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_string();
                    raw_paths.push((in_games, format!("{}/{}", dir, fname), p));
                }
            }
        }
    }
    raw_paths.sort_by(|a, b| a.1.cmp(&b.1));

    let mut by_slug: BTreeMap<String, SaiCandidate> = BTreeMap::new();
    let mut warnings = Vec::new();

    for (in_games, rel_path, p) in raw_paths {
        let Some((len, mtime_nanos)) = file_len_and_mtime_nanos(&p) else {
            warnings.push(format!("unreadable_sai:{}", rel_path));
            continue;
        };
        let insp = sae::sc_sae_inspect_sai(&p.to_string_lossy());
        if !json_bool_local(&insp, "valid") {
            let err = json_str_local(&insp, "error");
            warnings.push(format!("invalid_sai:{}:{}", rel_path, err));
            continue;
        }
        let slug = json_str_local(&insp, "slug");
        let sha256 = json_str_local(&insp, "sha256");
        if slug.is_empty() || sha256.is_empty() {
            warnings.push(format!("missing_meta:{}", rel_path));
            continue;
        }
        let media_count = json_usize_local(&insp, "media_count");
        let filename_len = p
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.len())
            .unwrap_or(999);
        let cand = SaiCandidate {
            path: p,
            rel_path,
            slug: slug.clone(),
            sha256,
            media_count,
            len,
            mtime_nanos,
            in_games,
            filename_len,
        };
        let replace = match by_slug.get(&slug) {
            None => true,
            Some(prev) => {
                if cand.mtime_nanos != prev.mtime_nanos {
                    cand.mtime_nanos > prev.mtime_nanos
                } else if cand.in_games != prev.in_games {
                    cand.in_games && !prev.in_games
                } else if cand.filename_len != prev.filename_len {
                    cand.filename_len < prev.filename_len
                } else {
                    cand.rel_path < prev.rel_path
                }
            }
        };
        if replace {
            by_slug.insert(slug, cand);
        }
    }

    (by_slug.into_values().collect(), warnings)
}

#[derive(Clone, Debug, Default)]
pub struct SyncSummary {
    pub epoch_secs: u64,
    pub elapsed_ms: f64,
    pub runners_total: usize,
    pub runners_ready: usize,
    pub runners_updated: usize,
    pub apps_total: usize,
    pub apps_ready: usize,
    pub apps_updated: usize,
    pub self_update_available: bool,
    pub self_updated: bool,
    pub self_update_source: Option<PathBuf>,
    pub updated_items: Vec<String>,
    pub errors: Vec<String>,
}

const MANAGED_RUNNERS: [(&str, Option<&str>, Option<&str>); 2] = [
    ("sae_runner.exe", Some("--smoke-test"), Some("SAE RUNNER SMOKE TEST OK")),
    ("sc_top_runs.exe", None, None),
];

fn all_runner_targets_match(cfg: &SaeUpdaterConfig, name: &str, expected_sha: &str) -> bool {
    let base_exs = cfg.sae_lib_dir.join("medium").join("base_exs");
    let t1 = cfg.install_dir.join(name);
    let t2 = base_exs.join(name);
    let ok1 = t1.is_file()
        && sae::sc_sha256_file(&t1.to_string_lossy()) == expected_sha
        && is_valid_pe_file(&t1);
    let ok2 = t2.is_file()
        && sae::sc_sha256_file(&t2.to_string_lossy()) == expected_sha
        && is_valid_pe_file(&t2);
    ok1 && ok2
}

fn dir_has_any_entry(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    rd.flatten().next().is_some()
}

pub fn deleted_apps_path(sae_lib_dir: &Path) -> PathBuf {
    let base = PathBuf::from(sae::sc_sae_base_exs_dir(&sae_lib_dir.to_string_lossy()));
    if base.is_dir() {
        base.join(DELETED_APPS_FILE_NAME)
    } else {
        sae_lib_dir.join(format!(".{}", DELETED_APPS_FILE_NAME))
    }
}

pub fn load_deleted_app_slugs(sae_lib_dir: &Path) -> BTreeSet<String> {
    let path = deleted_apps_path(sae_lib_dir);
    let Ok(txt) = fs::read_to_string(&path) else {
        return BTreeSet::new();
    };
    txt.lines()
        .map(|l| l.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty() && !s.starts_with('#'))
        .collect()
}

pub fn save_deleted_app_slugs(
    sae_lib_dir: &Path,
    slugs: &BTreeSet<String>,
) -> Result<(), String> {
    let path = deleted_apps_path(sae_lib_dir);
    if slugs.is_empty() {
        if path.exists() {
            fs::remove_file(&path).map_err(|e| format!("deleted_remove_err:{}", e))?;
        }
        return Ok(());
    }
    let body = slugs.iter().cloned().collect::<Vec<_>>().join("\r\n") + "\r\n";
    crate::deep_io::write_atomic_str(&path, &body)
}

pub fn mark_app_deleted(sae_lib_dir: &Path, slug: &str) -> Result<(), String> {
    let clean = slug.trim().to_ascii_lowercase();
    if clean.is_empty() {
        return Err("empty_slug".to_string());
    }
    let mut slugs = load_deleted_app_slugs(sae_lib_dir);
    slugs.insert(clean);
    save_deleted_app_slugs(sae_lib_dir, &slugs)
}

pub fn unmark_app_deleted(sae_lib_dir: &Path, slug: &str) -> Result<(), String> {
    let clean = slug.trim().to_ascii_lowercase();
    if clean.is_empty() {
        return Ok(());
    }
    let mut slugs = load_deleted_app_slugs(sae_lib_dir);
    if slugs.remove(&clean) {
        save_deleted_app_slugs(sae_lib_dir, &slugs)?;
    }
    Ok(())
}

pub fn clear_deleted_apps(sae_lib_dir: &Path) -> Result<usize, String> {
    let slugs = load_deleted_app_slugs(sae_lib_dir);
    let count = slugs.len();
    if count > 0 {
        save_deleted_app_slugs(sae_lib_dir, &BTreeSet::new())?;
    }
    Ok(count)
}

/// Deletes an installed `.sae` app and its `medium/<stem>` assets from `sae_lib_dir`,
/// and records it in the auto-updater exclusion list so background sync does not re-install it.
pub fn delete_sae_program(sae_lib_dir: &Path, sae_path: &Path) -> Result<String, String> {
    let fname = sae_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "invalid_sae_path".to_string())?;
    let stem = fname
        .strip_suffix(".sae")
        .or_else(|| fname.strip_suffix(".SAE"))
        .unwrap_or(fname)
        .trim()
        .to_string();
    if stem.is_empty() {
        return Err("empty_app_stem".to_string());
    }
    let direct_sae = sae_lib_dir.join(format!("{}.sae", stem));
    let med_dir = sae_lib_dir.join("medium").join(&stem);
    if !sae_path.is_file() && !direct_sae.is_file() && !med_dir.is_dir() {
        return Err(format!("app_not_found:{}", stem));
    }

    let _ = sae::sc_sae_uninstall_pkg(&stem, &sae_lib_dir.to_string_lossy());
    for cand in [sae_path, direct_sae.as_path()] {
        if cand.is_file() {
            fs::remove_file(cand)
                .map_err(|e| format!("remove_sae_err:{}:{}", cand.display(), e))?;
        }
    }
    if med_dir.is_dir() {
        fs::remove_dir_all(&med_dir)
            .map_err(|e| format!("remove_media_err:{}:{}", med_dir.display(), e))?;
    }
    mark_app_deleted(sae_lib_dir, &stem)?;
    Ok(stem)
}

fn resolve_target_updater_exe(cfg: &SaeUpdaterConfig) -> Option<PathBuf> {
    let cur_exe = std::env::current_exe().unwrap_or_else(|_| cfg.install_dir.join("sae_updater.exe"));
    let is_updater_bin = cur_exe
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("sae_updater.exe"))
        .unwrap_or(false);
    if is_updater_bin && cur_exe.is_file() {
        return Some(cur_exe);
    }
    let inst = cfg.install_dir.join("sae_updater.exe");
    if inst.is_file() {
        return Some(inst);
    }
    None
}

pub fn check_pending_updates(cfg: &SaeUpdaterConfig) -> (usize, usize, Vec<String>) {
    let state_path = cfg.install_dir.join(STATE_FILE_NAME);
    let state = load_sync_state(&state_path);

    let mut pending_runners = 0usize;
    let mut pending_apps = 0usize;
    let mut details = Vec::new();

    if let Some(target_updater) = resolve_target_updater_exe(cfg) {
        let self_chk = check_self_update(&target_updater, &cfg.workspace);
        if self_chk.available {
            pending_runners += 1;
            details.push("runner:sae_updater.exe".to_string());
        } else if let Some(ref src) = self_chk.source_path {
            let base_upd = cfg.sae_lib_dir.join("medium").join("base_exs").join("sae_updater.exe");
            let src_sha = sae::sc_sha256_file(&src.to_string_lossy());
            let base_ok = base_upd.is_file()
                && sae::sc_sha256_file(&base_upd.to_string_lossy()) == src_sha
                && is_valid_pe_file(&base_upd);
            if !base_ok {
                pending_runners += 1;
                details.push("runner:sae_updater.exe(base_exs)".to_string());
            }
        }
    }

    for (name, _, _) in MANAGED_RUNNERS {
        if let Some(src) = resolve_newest_valid_pe(&runner_candidates(&cfg.workspace, name)) {
            let src_sha = sae::sc_sha256_file(&src.to_string_lossy());
            if !all_runner_targets_match(cfg, name, &src_sha) {
                pending_runners += 1;
                details.push(format!("runner:{}", name));
            }
        }
    }

    let (cands, _) = discover_workspace_sai_bundles(&cfg.workspace);
    let deleted = load_deleted_app_slugs(&cfg.sae_lib_dir);
    for c in &cands {
        if deleted.contains(&c.slug.to_ascii_lowercase()) {
            continue;
        }
        let sae_path = cfg.sae_lib_dir.join(format!("{}.sae", c.slug));
        let med_dir = cfg.sae_lib_dir.join("medium").join(&c.slug);
        let state_matches = state
            .apps
            .get(&c.slug)
            .map(|e| e.sha256 == c.sha256)
            .unwrap_or(false);
        let sae_ok = sae_path.is_file() && sae::sc_sae_verify(&sae_path.to_string_lossy());
        let med_ok = c.media_count == 0 || dir_has_any_entry(&med_dir);
        if !state_matches || !sae_ok || !med_ok {
            pending_apps += 1;
            details.push(format!("app:{}", c.slug));
        }
    }

    (pending_runners, pending_apps, details)
}

/// Runs a full offline sync of SAE runners (`install_dir` + `sae_lib/medium/base_exs/`)
/// and all unique workspace `.sai` games/demos (`sae_lib/`).
pub fn sync_all(
    cfg: &SaeUpdaterConfig,
    force_hash_check: bool,
    allow_self_update: bool,
    _is_daemon: bool,
) -> SyncSummary {
    let t0 = Instant::now();
    let _ = fs::create_dir_all(&cfg.install_dir);
    let base_exs = cfg.sae_lib_dir.join("medium").join("base_exs");
    let _ = fs::create_dir_all(&base_exs);

    let state_path = cfg.install_dir.join(STATE_FILE_NAME);
    let log_path = cfg.install_dir.join(LOG_FILE_NAME);
    let status_path = cfg.install_dir.join(STATUS_FILE_NAME);
    let mut state = load_sync_state(&state_path);

    let mut summary = SyncSummary {
        epoch_secs: now_epoch_secs(),
        runners_total: MANAGED_RUNNERS.len() + 1,
        ..SyncSummary::default()
    };

    // 1. Sync runner binaries (install_dir AND sae_lib/medium/base_exs/)
    if cfg.auto_update_runners {
        for (name, smoke_arg, expected_sub) in MANAGED_RUNNERS {
            let Some(src) = resolve_newest_valid_pe(&runner_candidates(&cfg.workspace, name)) else {
                summary.errors.push(format!("missing_runner_source:{}", name));
                continue;
            };
            let Some((len, mtime_nanos)) = file_len_and_mtime_nanos(&src) else {
                summary.errors.push(format!("stat_runner_failed:{}", name));
                continue;
            };
            let dst_inst = cfg.install_dir.join(name);
            let dst_base = base_exs.join(name);

            let fast_hit = !force_hash_check
                && dst_inst.is_file()
                && dst_base.is_file()
                && state
                    .runners
                    .get(name)
                    .map(|e| e.len == len && e.mtime_nanos == mtime_nanos && !e.sha256.is_empty())
                    .unwrap_or(false);

            if fast_hit {
                summary.runners_ready += 1;
                continue;
            }

            let mut any_updated = false;
            let mut target_ok = true;
            let mut final_sha = String::new();

            for dst in [&dst_inst, &dst_base] {
                match copy_exe_atomic_verified(&src, dst, smoke_arg, expected_sub) {
                    Ok((upd, sha)) => {
                        if upd {
                            any_updated = true;
                        }
                        final_sha = sha;
                    }
                    Err(e) => {
                        target_ok = false;
                        summary
                            .errors
                            .push(format!("runner_sync_err:{}:{}:{}", name, dst.display(), e));
                    }
                }
            }

            if target_ok && !final_sha.is_empty() {
                summary.runners_ready += 1;
                if any_updated {
                    summary.runners_updated += 1;
                    summary.updated_items.push(format!("runner:{}", name));
                    append_log(&log_path, &format!("RUNNER_UPDATED|{}|sha={}", name, final_sha));
                }
                state.runners.insert(
                    name.to_string(),
                    RunnerStateEntry {
                        len,
                        mtime_nanos,
                        sha256: final_sha,
                        updated_epoch: summary.epoch_secs,
                    },
                );
            }
        }
    }

    // Sync consolidated sae_updater.exe into both install_dir and sae_lib/medium/base_exs/
    let upd_base_dst = base_exs.join("sae_updater.exe");
    let upd_inst_dst = cfg.install_dir.join("sae_updater.exe");
    let upd_src_opt = if cfg.auto_update_runners {
        resolve_newest_valid_pe(&runner_candidates(&cfg.workspace, "sae_updater.exe"))
    } else {
        None
    };

    let mut upd_base_ok = upd_base_dst.is_file() && is_valid_pe_file(&upd_base_dst);
    let mut upd_base_changed = false;
    if let Some(ref src_upd) = upd_src_opt {
        match copy_exe_atomic_verified(
            src_upd,
            &upd_base_dst,
            Some("--self-check"),
            Some("SAE_UPDATER_SELF_CHECK_OK"),
        ) {
            Ok((upd, _)) => {
                upd_base_ok = true;
                upd_base_changed = upd;
            }
            Err(e) => {
                summary.errors.push(format!("updater_base_sync_err:{}", e));
            }
        }
    }

    if !upd_inst_dst.is_file() {
        if let Some(ref src_upd) = upd_src_opt {
            match copy_exe_atomic_verified(
                src_upd,
                &upd_inst_dst,
                Some("--self-check"),
                Some("SAE_UPDATER_SELF_CHECK_OK"),
            ) {
                Ok((upd, sha)) => {
                    if upd || upd_base_changed {
                        summary.runners_updated += 1;
                        summary.updated_items.push("runner:sae_updater.exe".to_string());
                    }
                    if upd_base_ok {
                        summary.runners_ready += 1;
                    }
                    if let Some((len, mtime_nanos)) = file_len_and_mtime_nanos(src_upd) {
                        state.runners.insert(
                            "sae_updater.exe".to_string(),
                            RunnerStateEntry {
                                len,
                                mtime_nanos,
                                sha256: sha,
                                updated_epoch: summary.epoch_secs,
                            },
                        );
                    }
                }
                Err(e) => {
                    summary.errors.push(format!("updater_inst_sync_err:{}", e));
                }
            }
        }
    } else if let Some(target_updater) = resolve_target_updater_exe(cfg) {
        let self_chk = check_self_update(&target_updater, &cfg.workspace);
        summary.self_update_available = self_chk.available;
        summary.self_update_source = self_chk.source_path.clone();
        if !self_chk.available && !self_chk.current_sha256.is_empty() {
            if upd_base_ok {
                summary.runners_ready += 1;
            }
            if upd_base_changed {
                summary.runners_updated += 1;
                summary.updated_items.push("runner:sae_updater.exe(base_exs)".to_string());
            }
        } else if self_chk.available && allow_self_update && cfg.auto_self_update {
            if let Some(ref src_exe) = self_chk.source_path {
                if let Some((len, mtime_nanos)) = file_len_and_mtime_nanos(src_exe) {
                    state.runners.insert(
                        "sae_updater.exe".to_string(),
                        RunnerStateEntry {
                            len,
                            mtime_nanos,
                            sha256: self_chk.source_sha256.clone(),
                            updated_epoch: summary.epoch_secs,
                        },
                    );
                }
            }
        }
    }

    // 2. Sync all unique .sai games & demos into cfg.sae_lib_dir (skipping user-deleted apps)
    if cfg.auto_update_apps {
        let (cands, scan_warnings) = discover_workspace_sai_bundles(&cfg.workspace);
        summary.errors.extend(scan_warnings);
        let deleted = load_deleted_app_slugs(&cfg.sae_lib_dir);
        let active_cands: Vec<SaiCandidate> = cands
            .into_iter()
            .filter(|c| !deleted.contains(&c.slug.to_ascii_lowercase()))
            .collect();
        summary.apps_total = active_cands.len();

        let mut seen_slugs = BTreeSet::new();
        for cand in active_cands {
            seen_slugs.insert(cand.slug.clone());
            let sae_dest = cfg.sae_lib_dir.join(format!("{}.sae", cand.slug));
            let med_dir = cfg.sae_lib_dir.join("medium").join(&cand.slug);

            let state_entry = state.apps.get(&cand.slug);
            let fast_state_hit = state_entry
                .map(|e| {
                    e.sha256 == cand.sha256
                        && (!force_hash_check || (e.len == cand.len && e.mtime_nanos == cand.mtime_nanos))
                })
                .unwrap_or(false);

            let installed_ok = sae_dest.is_file()
                && (fast_state_hit || sae::sc_sae_verify(&sae_dest.to_string_lossy()))
                && (cand.media_count == 0 || dir_has_any_entry(&med_dir));

            if fast_state_hit && installed_ok {
                summary.apps_ready += 1;
                continue;
            }

            let res = sae::sc_sae_install_sai(
                &cand.path.to_string_lossy(),
                &cfg.sae_lib_dir.to_string_lossy(),
            );
            if json_bool_local(&res, "ok") {
                let media_files = json_usize_local(&res, "media_files");
                summary.apps_ready += 1;
                summary.apps_updated += 1;
                summary
                    .updated_items
                    .push(format!("app:{} ({})", cand.slug, cand.rel_path));
                append_log(
                    &log_path,
                    &format!(
                        "APP_SYNCED|slug={}|src={}|media={}|sha={}",
                        cand.slug, cand.rel_path, media_files, cand.sha256
                    ),
                );
                state.apps.insert(
                    cand.slug.clone(),
                    AppStateEntry {
                        source_rel: cand.rel_path,
                        len: cand.len,
                        mtime_nanos: cand.mtime_nanos,
                        sha256: cand.sha256,
                        media_files,
                        updated_epoch: summary.epoch_secs,
                    },
                );
            } else {
                let err = json_str_local(&res, "error");
                summary
                    .errors
                    .push(format!("install_sai_err:{}:{}", cand.rel_path, err));
            }
        }
        state.apps.retain(|k, _| seen_slugs.contains(k));
    }

    // 3. Sync plain-text weekly digest, codebase guide & daily SOTA research log into sae_lib_dir
    for report_name in [
        "DEEP_CALC_WEEKLY_UPDATE.txt",
        "DEEP_CALC_CODEBASE_GUIDE.txt",
        "DEEP_CALC_SOTA_RESEARCH_LOG.txt",
    ] {
        let rep_src = cfg.workspace.join(report_name);
        if rep_src.is_file() {
            let rep_dst = cfg.sae_lib_dir.join(report_name);
            let src_sha = sae::sc_sha256_file(&rep_src.to_string_lossy());
            let dst_sha = if rep_dst.is_file() {
                sae::sc_sha256_file(&rep_dst.to_string_lossy())
            } else {
                String::new()
            };
            if !src_sha.is_empty() && src_sha != dst_sha {
                let _ = fs::create_dir_all(&cfg.sae_lib_dir);
                if let Ok(bytes) = fs::read(&rep_src) {
                    if let Err(e) = crate::deep_io::write_atomic_bytes(&rep_dst, &bytes) {
                        summary.errors.push(format!("report_sync_err:{}:{}", report_name, e));
                    } else {
                        summary.updated_items.push(format!("digest:{}", report_name));
                    }
                }
            }
        }
    }

    summary.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if let Err(e) = save_sync_state(&state_path, &state) {
        summary.errors.push(e);
    }

    let status_txt = format!(
        "SAE_UPDATER_SYNC|epoch={}|elapsed_ms={:.1}|runners={}/{}|runners_updated={}|apps={}/{}|apps_updated={}|self_update_available={}|offline_only={}|errors={}|workspace={}|sae_lib={}\n",
        summary.epoch_secs,
        summary.elapsed_ms,
        summary.runners_ready,
        summary.runners_total,
        summary.runners_updated,
        summary.apps_ready,
        summary.apps_total,
        summary.apps_updated,
        summary.self_update_available,
        cfg.offline_only,
        summary.errors.len(),
        cfg.workspace.display(),
        cfg.sae_lib_dir.display()
    );
    if let Err(e) = fs::write(&status_path, status_txt) {
        summary.errors.push(format!("status_write_err:{}", e));
    }

    summary
}

#[derive(Clone, Debug, Default)]
pub struct StatusSnapshot {
    pub exists: bool,
    pub age_secs: u64,
    pub last_line: String,
    pub tracked_runners: usize,
    pub tracked_apps: usize,
}

pub fn read_status_summary(cfg: &SaeUpdaterConfig) -> StatusSnapshot {
    let status_path = cfg.install_dir.join(STATUS_FILE_NAME);
    let state = load_sync_state(&cfg.install_dir.join(STATE_FILE_NAME));
    let Ok(txt) = fs::read_to_string(&status_path) else {
        return StatusSnapshot {
            exists: false,
            age_secs: 0,
            last_line: String::new(),
            tracked_runners: state.runners.len(),
            tracked_apps: state.apps.len(),
        };
    };
    let line = txt.lines().next().unwrap_or("").trim().to_string();
    let mut epoch = 0u64;
    for part in line.split('|') {
        if let Some(val) = part.strip_prefix("epoch=") {
            epoch = val.parse::<u64>().unwrap_or(0);
        }
    }
    let now = now_epoch_secs();
    StatusSnapshot {
        exists: true,
        age_secs: now.saturating_sub(epoch),
        last_line: line,
        tracked_runners: state.runners.len(),
        tracked_apps: state.apps.len(),
    }
}
