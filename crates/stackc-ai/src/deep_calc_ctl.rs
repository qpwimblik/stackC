//! Daemon lifecycle, IPC stop/lock guards, config parsing, and offline atomic updater
//! extracted from `src/deep_calc.rs` (an_out = 3: deep_docs_facade, deep_lm_facade, sae; cycles = 0).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use crate::deep_docs_facade::daemon_common::{
    cleanup_staged_prev_exe, clear_stop_signal_file, is_named_mutex_held,
    is_stop_signal_present, parse_kv_config_file, resolve_config_file_path,
    resolve_stackc_workspace, write_stop_signal, NamedMutexGuard,
};
use crate::deep_docs_facade::deep_hw::terminate_hung_exe_instances;
use crate::deep_docs_facade::deep_io::{
    configure_detached_daemon_command, configure_hidden_command,
    WIN_CREATE_BREAKAWAY_FROM_JOB, WIN_CREATE_NEW_PROCESS_GROUP, WIN_CREATE_NO_WINDOW,
    WIN_DETACHED_PROCESS,
};
use crate::deep_lm_facade;
use stackc::sae;

pub const STOP_SIGNAL_NAME: &str = "deep_calc.stop";
pub const ACTIVE_LOCK_NAME: &str = "target/sc_top_runs.active.lock";

static IN_PROC_ACTIVE_DEPTH: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Debug)]
pub struct DeepCalcConfig {
    pub workspace: PathBuf,
    pub update_source: PathBuf,
    pub sc_top_runs_bin: PathBuf,
    pub kb_path: PathBuf,
    pub install_dir: PathBuf,
    pub power_mode: String,
    pub ac_threads_pct: usize,
    pub ac_idle_threads_pct: usize,
    pub battery_threads_pct: usize,
    pub idle_boost_secs: u64,
    pub daily_research_enabled: bool,
    pub net_window_cadence_secs: u64,
    pub net_window_duration_secs: u64,
    pub unified_net_enabled: bool,
    pub unified_net_max_mbps: u64,
    pub unified_net_max_bytes_per_sec: u64,
    pub auto_update: bool,
    pub offline_only: bool,
}

#[derive(Clone, Debug)]
pub struct UpdateCheck {
    pub current_sha256: String,
    pub source_sha256: String,
    pub available: bool,
    pub source_valid_pe: bool,
    pub reason: String,
}

pub struct DaemonSingleInstance {
    _guard: NamedMutexGuard,
}

impl DaemonSingleInstance {
    pub fn try_acquire() -> Option<Self> {
        NamedMutexGuard::try_acquire_named("Local\\SC_TOP_RUNS_DEEP_CALC_DAEMON")
            .map(|guard| Self { _guard: guard })
    }
}

pub fn is_daemon_running() -> bool {
    is_named_mutex_held("Local\\SC_TOP_RUNS_DEEP_CALC_DAEMON")
}

/// RAII guard held by `sc_top_runs` while running batches so any background daemon yields immediately.
pub struct ScTopRunsActiveGuard {
    lock_path: PathBuf,
    created_lock: bool,
    noop: bool,
    _mutex_guard: Option<NamedMutexGuard>,
}

impl ScTopRunsActiveGuard {
    fn enter_active_guard(workspace: &Path) -> Self {
        let lock_path = workspace.join(ACTIVE_LOCK_NAME);
        if std::env::var_os("STACKC_ALPHA_EVOLVE_SUBPROC").is_some() {
            return Self {
                lock_path,
                created_lock: false,
                noop: true,
                _mutex_guard: None,
            };
        }
        let prev = IN_PROC_ACTIVE_DEPTH.fetch_add(1, Ordering::SeqCst);
        let mut created_lock = false;
        if prev == 0 {
            if let Some(par) = lock_path.parent() {
                let _ = fs::create_dir_all(par);
            }
            if !lock_path.exists() {
                let pid = std::process::id();
                let ts = now_epoch_secs();
                if fs::write(&lock_path, format!("pid={}|ts={}\n", pid, ts)).is_ok() {
                    created_lock = true;
                }
            }
        }
        let guard = NamedMutexGuard::hold_shared_named("Local\\SC_TOP_RUNS_ACTIVE_MUTEX");
        Self {
            lock_path,
            created_lock,
            noop: false,
            _mutex_guard: Some(guard),
        }
    }

    pub fn acquire(workspace: &Path) -> Self {
        Self::enter_active_guard(workspace)
    }
}

impl Drop for ScTopRunsActiveGuard {
    fn drop(&mut self) {
        if self.noop {
            return;
        }
        let prev = IN_PROC_ACTIVE_DEPTH.fetch_sub(1, Ordering::SeqCst);
        if prev == 1 && self.created_lock {
            let _ = fs::remove_file(&self.lock_path);
        }
    }
}

pub fn is_sc_top_runs_active(workspace: &Path) -> bool {
    if IN_PROC_ACTIVE_DEPTH.load(Ordering::SeqCst) > 0
        || is_named_mutex_held("Local\\SC_TOP_RUNS_ACTIVE_MUTEX")
    {
        return true;
    }
    let lock_path = workspace.join(ACTIVE_LOCK_NAME);
    if let Ok(meta) = fs::metadata(&lock_path) {
        if let Ok(mod_t) = meta.modified() {
            if mod_t.elapsed().map_or(false, |d| d < Duration::from_secs(120)) {
                return true;
            }
        }
    }
    false
}

/// Returns a yield reason when background brewing should defer to foreground `sc_top_runs`,
/// an active compiler/build process (`cargo`/`rustc`/`link`), or a temporary work-time lease.
pub fn should_yield_to_work_or_build(workspace: &Path) -> Option<String> {
    if is_sc_top_runs_active(workspace) {
        return Some("sc_top_runs".to_string());
    }
    deep_lm_facade::active_work_yield_reason(workspace)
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

pub use crate::deep_docs_facade::deep_io::now_secs as now_epoch_secs;

fn deep_calc_default_config_for_dir(install_dir: &Path, workspace: &Path) -> DeepCalcConfig {
    let release_bin = workspace.join("target").join("release").join("sc_top_runs_deep_calc.exe");
    let sc_runs_release = workspace.join("target").join("release").join("sc_top_runs.exe");
    let sc_runs_root = workspace.join("sc_top_runs.exe");
    let sc_top_runs_bin = if sc_runs_release.exists() {
        sc_runs_release
    } else {
        sc_runs_root
    };
    DeepCalcConfig {
        workspace: workspace.to_path_buf(),
        update_source: release_bin,
        sc_top_runs_bin,
        kb_path: workspace.join("DEEP_CALC_KB.txt"),
        install_dir: install_dir.to_path_buf(),
        power_mode: "high_medium_idle_turbo".to_string(),
        ac_threads_pct: 70,
        ac_idle_threads_pct: 90,
        battery_threads_pct: 35,
        idle_boost_secs: 120,
        daily_research_enabled: true,
        net_window_cadence_secs: crate::deep_docs_facade::deep_sota_research::NET_WINDOW_CADENCE_SECS,
        net_window_duration_secs: crate::deep_docs_facade::deep_sota_research::NET_WINDOW_DURATION_SECS,
        unified_net_enabled: true,
        unified_net_max_mbps: crate::deep_docs_facade::deep_net::UNIFIED_NET_MAX_MBPS,
        unified_net_max_bytes_per_sec: crate::deep_docs_facade::deep_net::UNIFIED_NET_MAX_BYTES_PER_SEC,
        auto_update: true,
        offline_only: true,
    }
}

pub fn default_config_for_dir(install_dir: &Path, workspace: &Path) -> DeepCalcConfig {
    deep_calc_default_config_for_dir(install_dir, workspace)
}

fn deep_calc_format_config_text(cfg: &DeepCalcConfig) -> String {
    format!(
        "# sc_top_runs_deep_calc configuration (AC+Idle Turbo, checkpointed, linked to sc_top_runs)\n\
workspace={}\n\
update_source={}\n\
sc_top_runs_bin={}\n\
kb_path={}\n\
power_mode={}\n\
ac_threads_pct={}\n\
ac_idle_threads_pct={}\n\
battery_threads_pct={}\n\
idle_boost_secs={}\n\
daily_research_enabled={}\n\
net_window_cadence_secs={}\n\
net_window_duration_secs={}\n\
unified_net_enabled={}\n\
unified_net_max_mbps={}\n\
unified_net_max_bytes_per_sec={}\n\
auto_update={}\n\
offline_only={}\n",
        cfg.workspace.display(),
        cfg.update_source.display(),
        cfg.sc_top_runs_bin.display(),
        cfg.kb_path.display(),
        cfg.power_mode,
        cfg.ac_threads_pct,
        cfg.ac_idle_threads_pct,
        cfg.battery_threads_pct,
        cfg.idle_boost_secs,
        cfg.daily_research_enabled,
        cfg.net_window_cadence_secs,
        cfg.net_window_duration_secs,
        cfg.unified_net_enabled,
        cfg.unified_net_max_mbps,
        cfg.unified_net_max_bytes_per_sec,
        cfg.auto_update,
        cfg.offline_only
    )
}

pub fn format_config_text(cfg: &DeepCalcConfig) -> String {
    deep_calc_format_config_text(cfg)
}

pub fn resolve_default_workspace() -> PathBuf {
    resolve_stackc_workspace("src", "deep_io.rs", "deep_calc_config.txt", None)
}

fn parse_deep_calc_config(config_path: Option<&Path>) -> DeepCalcConfig {
    let ws_default = resolve_default_workspace();
    let ws_fallback = ws_default.join("target").join("deep_calc_config.txt");
    let (chosen, install_dir) = resolve_config_file_path(
        config_path,
        Path::new("."),
        "deep_calc_config.txt",
        Some(&ws_fallback),
    );
    let mut cfg = deep_calc_default_config_for_dir(&install_dir, &ws_default);

    for (k, val) in parse_kv_config_file(&chosen) {
        match k.as_str() {
            "workspace" if !val.is_empty() => cfg.workspace = PathBuf::from(val),
            "update_source" if !val.is_empty() => cfg.update_source = PathBuf::from(val),
            "sc_top_runs_bin" if !val.is_empty() => cfg.sc_top_runs_bin = PathBuf::from(val),
            "kb_path" if !val.is_empty() => cfg.kb_path = PathBuf::from(val),
            "power_mode" if !val.is_empty() => cfg.power_mode = val,
            "ac_threads_pct" => {
                if let Ok(n) = val.parse::<usize>() {
                    cfg.ac_threads_pct = n.clamp(25, 90);
                }
            }
            "ac_idle_threads_pct" => {
                if let Ok(n) = val.parse::<usize>() {
                    cfg.ac_idle_threads_pct = n.clamp(50, 95);
                }
            }
            "battery_threads_pct" => {
                if let Ok(n) = val.parse::<usize>() {
                    cfg.battery_threads_pct = n.clamp(15, 70);
                }
            }
            "idle_boost_secs" => {
                if let Ok(n) = val.parse::<u64>() {
                    cfg.idle_boost_secs = n.clamp(30, 3600);
                }
            }
            "daily_research_enabled" => {
                cfg.daily_research_enabled = val.eq_ignore_ascii_case("true") || val == "1";
            }
            "net_window_cadence_secs" => {
                if let Ok(n) = val.parse::<u64>() {
                    cfg.net_window_cadence_secs = n.clamp(3600, 86400);
                }
            }
            "net_window_duration_secs" => {
                if let Ok(n) = val.parse::<u64>() {
                    cfg.net_window_duration_secs = n.clamp(60, 3600);
                }
            }
            "unified_net_enabled" => {
                cfg.unified_net_enabled = val.eq_ignore_ascii_case("true") || val == "1";
            }
            "unified_net_max_mbps" => {
                if let Ok(n) = val.parse::<u64>() {
                    cfg.unified_net_max_mbps = n.clamp(1, crate::deep_docs_facade::deep_net::UNIFIED_NET_MAX_MBPS);
                    cfg.unified_net_max_bytes_per_sec = cfg
                        .unified_net_max_mbps
                        .saturating_mul(125_000)
                        .min(crate::deep_docs_facade::deep_net::UNIFIED_NET_MAX_BYTES_PER_SEC);
                }
            }
            "unified_net_max_mb_per_sec" => {
                if let Ok(n) = val.parse::<u64>() {
                    let bps = n.saturating_mul(1_000_000).clamp(
                        64_000,
                        crate::deep_docs_facade::deep_net::UNIFIED_NET_MAX_BYTES_PER_SEC,
                    );
                    cfg.unified_net_max_bytes_per_sec = bps;
                    cfg.unified_net_max_mbps = (bps / 125_000)
                        .clamp(1, crate::deep_docs_facade::deep_net::UNIFIED_NET_MAX_MBPS);
                }
            }
            "unified_net_max_bytes_per_sec" => {
                if let Ok(n) = val.parse::<u64>() {
                    let bps = n.clamp(
                        64_000,
                        crate::deep_docs_facade::deep_net::UNIFIED_NET_MAX_BYTES_PER_SEC,
                    );
                    cfg.unified_net_max_bytes_per_sec = bps;
                    cfg.unified_net_max_mbps = (bps / 125_000)
                        .clamp(1, crate::deep_docs_facade::deep_net::UNIFIED_NET_MAX_MBPS);
                }
            }
            "auto_update" => cfg.auto_update = val.eq_ignore_ascii_case("true") || val == "1",
            "offline_only" => cfg.offline_only = val.eq_ignore_ascii_case("true") || val == "1",
            _ => {}
        }
    }
    cfg
}

pub fn load_config(config_path: Option<&Path>) -> DeepCalcConfig {
    parse_deep_calc_config(config_path)
}

pub fn check_update(current_exe: &Path, update_source: &Path) -> UpdateCheck {
    let cur_sha = sae::sc_sha256_file(&current_exe.to_string_lossy());
    if !update_source.is_file() {
        return UpdateCheck {
            current_sha256: cur_sha,
            source_sha256: String::new(),
            available: false,
            source_valid_pe: false,
            reason: "source_missing".into(),
        };
    }
    let Ok(bytes) = fs::read(update_source) else {
        return UpdateCheck {
            current_sha256: cur_sha,
            source_sha256: String::new(),
            available: false,
            source_valid_pe: false,
            reason: "source_unreadable".into(),
        };
    };
    let source_valid_pe = bytes.len() >= 4096 && bytes.starts_with(b"MZ");
    if !source_valid_pe {
        return UpdateCheck {
            current_sha256: cur_sha,
            source_sha256: String::new(),
            available: false,
            source_valid_pe: false,
            reason: "invalid_pe_header".into(),
        };
    }
    let src_sha = sae::sc_sha256_file(&update_source.to_string_lossy());
    let available = !cur_sha.is_empty() && !src_sha.is_empty() && cur_sha != src_sha;
    UpdateCheck {
        current_sha256: cur_sha,
        source_sha256: src_sha,
        available,
        source_valid_pe: true,
        reason: if available {
            "update_ready".into()
        } else {
            "up_to_date".into()
        },
    }
}

pub fn cleanup_prev_exe(current_exe: &Path) {
    cleanup_staged_prev_exe(current_exe, "sc_top_runs_deep_calc");
}

/// Resolves the live installed daemon `.exe` when `cur_exe` is invoked directly from `cfg.update_source`.
pub fn resolve_installed_daemon_exe(cfg: &DeepCalcConfig, cur_exe: &Path) -> PathBuf {
    let same_path = |a: &Path, b: &Path| -> bool {
        match (fs::canonicalize(a), fs::canonicalize(b)) {
            (Ok(ca), Ok(cb)) => ca == cb,
            _ => a.to_string_lossy().eq_ignore_ascii_case(&b.to_string_lossy()),
        }
    };
    if same_path(cur_exe, &cfg.update_source) {
        if let Some(lad) = std::env::var_os("LOCALAPPDATA") {
            let inst = PathBuf::from(lad)
                .join("Programs")
                .join("sc_top_runs_deep_calc")
                .join("sc_top_runs_deep_calc.exe");
            if inst.is_file() {
                return inst;
            }
        }
        let cfg_inst = cfg.install_dir.join("sc_top_runs_deep_calc.exe");
        if cfg_inst.is_file() {
            return cfg_inst;
        }
    }
    cur_exe.to_path_buf()
}

/// Signals any active tray daemon cleanly to stop, waits up to `wait_iters * 150ms`,
/// and clears any remaining hung process locking `target_exe != current_exe`.
pub fn stop_running_daemon_cleanly(
    cfg: &DeepCalcConfig,
    target_exe: Option<&Path>,
    wait_iters: usize,
) -> bool {
    if is_daemon_running() {
        if let Some(dir) = target_exe.and_then(|p| p.parent()) {
            let _ = request_daemon_stop(dir);
        }
        let _ = request_daemon_stop(&cfg.install_dir);
        for _ in 0..wait_iters.max(1) {
            if !is_daemon_running() {
                break;
            }
            std::thread::sleep(Duration::from_millis(150));
        }
    }
    if let Some(target) = target_exe {
        let cur = std::env::current_exe().ok();
        let same = cur
            .as_deref()
            .map(|c| match (fs::canonicalize(c), fs::canonicalize(target)) {
                (Ok(ca), Ok(cb)) => ca == cb,
                _ => c.to_string_lossy().eq_ignore_ascii_case(&target.to_string_lossy()),
            })
            .unwrap_or(false);
        if !same {
            let mut killed = terminate_hung_exe_instances(target);
            let stem = target
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("sc_top_runs_deep_calc");
            let prev_sibling = target.with_file_name(format!("{}.prev.exe", stem));
            if prev_sibling.is_file() {
                killed += terminate_hung_exe_instances(&prev_sibling);
            }
            if killed > 0 {
                std::thread::sleep(Duration::from_millis(300));
            }
        }
    }
    !is_daemon_running()
}

/// Spawns `exe` detached with `--daemon` (and optional `--post-update` / `--config`) cleanly.
pub fn spawn_daemon_detached(
    exe: &Path,
    post_update: bool,
    config_override: Option<&Path>,
) -> Result<u32, String> {
    let build_cmd = |breakaway: bool| {
        let mut cmd = Command::new(exe);
        configure_detached_daemon_command(&mut cmd);
        #[cfg(windows)]
        if breakaway {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(
                WIN_DETACHED_PROCESS
                    | WIN_CREATE_NEW_PROCESS_GROUP
                    | WIN_CREATE_NO_WINDOW
                    | WIN_CREATE_BREAKAWAY_FROM_JOB,
            );
        }
        #[cfg(not(windows))]
        let _ = breakaway;
        if let Some(dir) = exe.parent() {
            if dir.is_dir() {
                cmd.current_dir(dir);
            }
        }
        cmd.arg("--daemon");
        if post_update {
            cmd.arg("--post-update");
        }
        if let Some(cp) = config_override {
            cmd.arg("--config").arg(cp);
        }
        cmd
    };
    match build_cmd(true).spawn() {
        Ok(child) => Ok(child.id()),
        Err(_) => build_cmd(false)
            .spawn()
            .map(|child| child.id())
            .map_err(|e| format!("spawn_daemon_err:{}", e)),
    }
}

/// Starts or restarts the installed tray daemon cleanly and waits up to 3.0s for its mutex.
pub fn start_or_restart_installed_daemon(
    cfg: &DeepCalcConfig,
    cur_exe: &Path,
    restart: bool,
) -> Result<(bool, u32, PathBuf), String> {
    let target_exe = resolve_installed_daemon_exe(cfg, cur_exe);
    if !restart && is_daemon_running() {
        return Ok((false, 0, target_exe));
    }
    if restart {
        let _ = stop_running_daemon_cleanly(cfg, Some(&target_exe), 35);
    }
    if let Some(dir) = target_exe.parent() {
        clear_stop_signal(dir);
    }
    clear_stop_signal(&cfg.install_dir);
    let pid = spawn_daemon_detached(&target_exe, restart, None)?;
    for _ in 0..20 {
        if is_daemon_running() {
            break;
        }
        std::thread::sleep(Duration::from_millis(150));
    }
    Ok((true, pid, target_exe))
}

/// Reads the `PROOF1|...` header summary from `DEEP_CALC_PROOF_LEDGER.txt` for `DEEP_CALC_KB.txt`.
pub fn read_proof_ledger_kb_line(workspace: &Path) -> Option<String> {
    let txt = fs::read_to_string(workspace.join("DEEP_CALC_PROOF_LEDGER.txt")).ok()?;
    txt.lines()
        .find_map(|l| l.trim().strip_prefix("PROOF1|"))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Atomically verifies & stages `src_exe` over `cur_exe` using `--self-check` gate and `.prev.exe` backup.
pub fn apply_update_atomic(
    cur_exe: &Path,
    src_exe: &Path,
    restart_daemon: bool,
    config_override: Option<&Path>,
) -> Result<(bool, String), String> {
    let chk = check_update(cur_exe, src_exe);
    if !chk.source_valid_pe {
        return Err(format!("update_rejected:{}", chk.reason));
    }
    if !chk.available {
        return Ok((false, chk.current_sha256));
    }
    let dir = cur_exe
        .parent()
        .ok_or_else(|| "missing_exe_parent".to_string())?;
    let stem = cur_exe
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("sc_top_runs_deep_calc");
    let staged = dir.join(format!("{}.new.exe", stem));
    let prev = dir.join(format!("{}.prev.exe", stem));

    fs::copy(src_exe, &staged).map_err(|e| format!("stage_copy_err:{}", e))?;
    let staged_sha = sae::sc_sha256_file(&staged.to_string_lossy());
    if staged_sha != chk.source_sha256 {
        let _ = fs::remove_file(&staged);
        return Err("staged_sha_mismatch".into());
    }
    let mut self_chk = Command::new(&staged);
    configure_hidden_command(&mut self_chk, false);
    let out = self_chk
        .arg("--self-check")
        .stdin(Stdio::null())
        .output()
        .map_err(|e| {
            let _ = fs::remove_file(&staged);
            format!("self_check_spawn_err:{}", e)
        })?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    if !out.status.success() || !stdout.contains("DEEP_CALC_SELF_CHECK_OK") {
        let _ = fs::remove_file(&staged);
        return Err(format!("self_check_failed:{}", stdout.trim()));
    }
    let backup_prev = if prev.exists() && fs::remove_file(&prev).is_err() {
        dir.join(format!("{}.prev.{}.exe", stem, now_epoch_secs()))
    } else {
        prev
    };
    fs::rename(cur_exe, &backup_prev).map_err(|e| {
        let _ = fs::remove_file(&staged);
        format!("rename_cur_to_prev_err:{}", e)
    })?;
    if let Err(e) = fs::rename(&staged, cur_exe) {
        if let Err(re) = fs::rename(&backup_prev, cur_exe) {
            eprintln!("rollback_rename_err:{}", re);
        }
        return Err(format!("rename_staged_to_cur_err:{}", e));
    }
    clear_stop_signal(dir);
    if restart_daemon {
        let _ = spawn_daemon_detached(cur_exe, true, config_override);
    } else {
        let _ = fs::remove_file(&backup_prev);
    }
    Ok((true, staged_sha))
}
