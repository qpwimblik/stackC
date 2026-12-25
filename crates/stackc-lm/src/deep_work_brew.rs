//! Work-Time Yield Lease & Focus-Steered Background Brewing Coordinator.
//!
//! Leaf module (`fan_out = 2`, `cycles = 0`) keeping interactive `sc_top_runs` /
//! build bursts fast while steering `sc_top_runs_deep_calc` during idle brewing.

use std::path::{Path, PathBuf};

use stackc::deep_hw::{detect_foreground_aaa_game, detect_foreground_build_tool};
use stackc::deep_io::{now_secs, read_text_with_backup, sanitize_field, write_durable_with_backup};

pub const WORK_BREW_REL_PATH: &str = "target/deep_calc/work_brew.state";
pub const DEFAULT_INTERACTIVE_LEASE_SECS: u64 = 20;
pub const DEFAULT_BRIEF_LEASE_SECS: u64 = 45;

#[derive(Clone, Debug)]
pub struct WorkBrewState {
    pub version: usize,
    pub updated_ts: u64,
    pub work_lease_until_ts: u64,
    pub last_prompt_ts: u64,
    pub brew_focus: String,
    pub brew_cycles_since_prompt: usize,
    pub brew_gains_since_prompt: usize,
    pub last_brew_summary: String,
    pub total_work_yields: usize,
    pub total_brew_cycles: usize,
    pub used_backup: bool,
}

impl Default for WorkBrewState {
    fn default() -> Self {
        Self {
            version: 1,
            updated_ts: 0,
            work_lease_until_ts: 0,
            last_prompt_ts: 0,
            brew_focus: "auto".to_string(),
            brew_cycles_since_prompt: 0,
            brew_gains_since_prompt: 0,
            last_brew_summary: "none".to_string(),
            total_work_yields: 0,
            total_brew_cycles: 0,
            used_backup: false,
        }
    }
}

pub fn work_brew_state_path(ws: &Path) -> PathBuf {
    ws.join("target").join("deep_calc").join("work_brew.state")
}

/// Normalizes user/agent focus aliases into canonical brewing targets.
pub fn normalize_brew_focus(raw: &str) -> &'static str {
    let f = raw.trim().to_ascii_lowercase();
    if f.is_empty() || f == "auto" || f == "all" {
        "auto"
    } else if f.contains("eng") || f.contains("ecs") || f.contains("tspline") || f.contains("gfx") || f.contains("tile") {
        "engine"
    } else if f.contains("conic") || f.contains("hf") || f.contains("hyperfocal") || f.contains("math") {
        "hf_conics"
    } else if f.contains("lm") || f.contains("rwkv") || f.contains("qwen") || f.contains("vault") || f.contains("harn") {
        "lm4"
    } else if f.contains("sae") || f.contains("sai") || f.contains("rans") {
        "sae"
    } else if f.contains("arch") || f.contains("bug") || f.contains("audit") {
        "arch"
    } else if f.contains("solv") || f.contains("sat") || f.contains("color") || f.contains("graph") {
        "solver"
    } else {
        "auto"
    }
}

/// Maps a normalized brewing focus to an explicit AlphaEvolve track override.
pub fn focus_to_evolve_track(focus: &str) -> Option<&'static str> {
    match normalize_brew_focus(focus) {
        "engine" => Some("evo_ecstatica_simd_tile_sched"),
        "hf_conics" => Some("evo_codebase_hw_conic_opt"),
        "arch" => Some("evo_arch_monolith_decomp"),
        _ => None,
    }
}

/// Maps a normalized brewing focus to a 4+4x256M LM corpus domain.
pub fn focus_to_lm4_domain(focus: &str) -> Option<&'static str> {
    match normalize_brew_focus(focus) {
        "lm4" => Some("qwen_reason"),
        "engine" | "hf_conics" => Some("rwkv_reason"),
        "sae" | "arch" => Some("sc_mgmt"),
        "solver" => Some("harness_evo"),
        _ => None,
    }
}

/// Loads `WorkBrewState`, transparently recovering from `.bak` on primary corruption.
pub fn load_work_brew_state(ws: &Path) -> WorkBrewState {
    let mut st = WorkBrewState::default();
    let Some((txt, used_bak)) = read_text_with_backup(&work_brew_state_path(ws), "WB1|total_brew_cycles=") else {
        return st;
    };
    st.used_backup = used_bak;
    for line in txt.lines() {
        let Some(rest) = line.strip_prefix("WB1|") else {
            continue;
        };
        if let Some((k, v)) = rest.split_once('=') {
            match k {
                "ver" => st.version = v.parse().unwrap_or(1),
                "updated_ts" => st.updated_ts = v.parse().unwrap_or(0),
                "work_lease_until_ts" => st.work_lease_until_ts = v.parse().unwrap_or(0),
                "last_prompt_ts" => st.last_prompt_ts = v.parse().unwrap_or(0),
                "brew_focus" => st.brew_focus = normalize_brew_focus(v).to_string(),
                "brew_cycles_since_prompt" => st.brew_cycles_since_prompt = v.parse().unwrap_or(0),
                "brew_gains_since_prompt" => st.brew_gains_since_prompt = v.parse().unwrap_or(0),
                "last_brew_summary" => st.last_brew_summary = v.to_string(),
                "total_work_yields" => st.total_work_yields = v.parse().unwrap_or(0),
                "total_brew_cycles" => st.total_brew_cycles = v.parse().unwrap_or(0),
                _ => {}
            }
        }
    }
    st
}

/// Persists `WorkBrewState` atomically with a synced `.bak` mirror.
pub fn save_work_brew_state(ws: &Path, st: &WorkBrewState) -> Result<(), String> {
    let focus_clean = normalize_brew_focus(&st.brew_focus);
    let summary_clean: String = sanitize_field(&st.last_brew_summary).chars().take(140).collect();
    let body = format!(
        "# sc_top_runs <-> sc_top_runs_deep_calc work/brew coordinator\n\
         WB1|ver={}\n\
         WB1|updated_ts={}\n\
         WB1|work_lease_until_ts={}\n\
         WB1|last_prompt_ts={}\n\
         WB1|brew_focus={}\n\
         WB1|brew_cycles_since_prompt={}\n\
         WB1|brew_gains_since_prompt={}\n\
         WB1|last_brew_summary={}\n\
         WB1|total_work_yields={}\n\
         WB1|total_brew_cycles={}\n",
        st.version.max(1),
        st.updated_ts,
        st.work_lease_until_ts,
        st.last_prompt_ts,
        focus_clean,
        st.brew_cycles_since_prompt,
        st.brew_gains_since_prompt,
        if summary_clean.is_empty() { "none" } else { summary_clean.as_str() },
        st.total_work_yields,
        st.total_brew_cycles,
    );
    write_durable_with_backup(&work_brew_state_path(ws), body.as_bytes())
}

/// Extends or sets a foreground work-time lease so background brewing yields smoothly.
pub fn touch_work_lease(ws: &Path, lease_secs: u64, mark_prompt: bool) -> WorkBrewState {
    let now = now_secs();
    let mut st = load_work_brew_state(ws);
    st.updated_ts = now;
    st.work_lease_until_ts = now.saturating_add(lease_secs.clamp(5, 600));
    if mark_prompt {
        st.last_prompt_ts = now;
    }
    let _ = save_work_brew_state(ws, &st);
    st
}

/// Clears the active work lease so autonomous background brewing resumes at once.
pub fn release_work_lease_for_brewing(ws: &Path, focus_opt: Option<&str>) -> WorkBrewState {
    let now = now_secs();
    let mut st = load_work_brew_state(ws);
    st.updated_ts = now;
    st.work_lease_until_ts = 0;
    if let Some(f) = focus_opt {
        st.brew_focus = normalize_brew_focus(f).to_string();
    }
    let _ = save_work_brew_state(ws, &st);
    st
}

/// Updates the autonomous background brewing focus without altering lease timing.
pub fn set_brew_focus(ws: &Path, focus: &str) -> WorkBrewState {
    let now = now_secs();
    let mut st = load_work_brew_state(ws);
    st.updated_ts = now;
    st.brew_focus = normalize_brew_focus(focus).to_string();
    let _ = save_work_brew_state(ws, &st);
    st
}

/// Resets per-prompt brewing delta counters after interactive harvesting.
pub fn reset_prompt_watermark(ws: &Path) -> WorkBrewState {
    let now = now_secs();
    let mut st = load_work_brew_state(ws);
    st.updated_ts = now;
    st.last_prompt_ts = now;
    st.brew_cycles_since_prompt = 0;
    st.brew_gains_since_prompt = 0;
    let _ = save_work_brew_state(ws, &st);
    st
}

/// Records completion of an autonomous deep-calc brewing cycle.
pub fn record_brew_cycle_completed(
    ws: &Path,
    cycle_id: usize,
    gained: bool,
    summary: &str,
) -> WorkBrewState {
    let now = now_secs();
    let mut st = load_work_brew_state(ws);
    st.updated_ts = now;
    st.total_brew_cycles = st.total_brew_cycles.saturating_add(1);
    st.brew_cycles_since_prompt = st.brew_cycles_since_prompt.saturating_add(1);
    if gained {
        st.brew_gains_since_prompt = st.brew_gains_since_prompt.saturating_add(1);
    }
    st.last_brew_summary = sanitize_field(&format!("c{}:{}", cycle_id, summary)).chars().take(120).collect();
    let _ = save_work_brew_state(ws, &st);
    st
}

/// Rate-limited counter increment when the background daemon yields to interactive work/builds.
pub fn record_work_yield(ws: &Path) {
    let now = now_secs();
    let mut st = load_work_brew_state(ws);
    if now.saturating_sub(st.updated_ts) < 10 {
        return;
    }
    st.updated_ts = now;
    st.total_work_yields = st.total_work_yields.saturating_add(1);
    let _ = save_work_brew_state(ws, &st);
}

/// Returns `Some(reason)` when background brewing should yield to an active game, build, or work lease.
pub fn active_work_yield_reason(ws: &Path) -> Option<String> {
    if let Some(game) = detect_foreground_aaa_game() {
        return Some(format!("game:{}", game));
    }
    if let Some(tool) = detect_foreground_build_tool() {
        return Some(format!("build:{}", tool));
    }
    let st = load_work_brew_state(ws);
    let now = now_secs();
    if st.work_lease_until_ts > now {
        return Some(format!("work_lease:{}s", st.work_lease_until_ts - now));
    }
    None
}

/// Formats compact single-line telemetry for `DEEP_CALC_KB.txt`, `--status`, and `U:brew(status)`.
pub fn format_work_brew_compact(ws: &Path, fg_active: bool) -> String {
    let st = load_work_brew_state(ws);
    let now = now_secs();
    let lease_rem = st.work_lease_until_ts.saturating_sub(now);
    let build_tool = detect_foreground_build_tool().unwrap_or("none");
    let mode = if fg_active {
        "WORK_YIELD_SC"
    } else if build_tool != "none" {
        "WORK_YIELD_BUILD"
    } else if lease_rem > 0 {
        "WORK_YIELD_LEASE"
    } else {
        "BREWING"
    };
    format!(
        "mode={}|focus={}|brewed_since_prompt={}(+{}g)|total_brew={}|yields={}|lease_rem={}s|build={}|last={}",
        mode,
        st.brew_focus,
        st.brew_cycles_since_prompt,
        st.brew_gains_since_prompt,
        st.total_brew_cycles,
        st.total_work_yields,
        lease_rem,
        build_tool,
        if st.last_brew_summary.is_empty() { "none" } else { st.last_brew_summary.as_str() }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn work_brew_lease_release_focus_and_bak_recovery() {
        let dir = std::env::temp_dir().join(format!("stackc_wb_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let st1 = touch_work_lease(&dir, 30, true);
        assert!(st1.work_lease_until_ts >= st1.updated_ts + 25);
        assert!(active_work_yield_reason(&dir).is_some() || detect_foreground_build_tool().is_some());

        let st2 = release_work_lease_for_brewing(&dir, Some("ecstatica_tile"));
        assert_eq!(st2.work_lease_until_ts, 0);
        assert_eq!(st2.brew_focus, "engine");

        let _ = record_brew_cycle_completed(&dir, 99, true, "arch=100|ae=ok");
        let st3 = record_brew_cycle_completed(&dir, 100, false, "arch=100|ae=ok2");
        assert_eq!(st3.brew_cycles_since_prompt, 2);
        assert_eq!(st3.brew_gains_since_prompt, 1);
        assert_eq!(st3.total_brew_cycles, 2);

        // Simulate power-loss truncation on primary state file and verify .bak recovery.
        fs::write(work_brew_state_path(&dir), b"CORRUPT_POWER_CUT").unwrap();
        let recovered = load_work_brew_state(&dir);
        assert!(recovered.used_backup);
        assert_eq!(recovered.brew_focus, "engine");
        assert_eq!(recovered.total_brew_cycles, 1);

        let st4 = reset_prompt_watermark(&dir);
        assert_eq!(st4.brew_cycles_since_prompt, 0);
        assert_eq!(st4.brew_gains_since_prompt, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn foreground_build_detector_is_safe() {
        let _ = detect_foreground_build_tool();
        assert_eq!(focus_to_evolve_track("engine"), Some("evo_ecstatica_simd_tile_sched"));
        assert_eq!(focus_to_evolve_track("conics"), Some("evo_codebase_hw_conic_opt"));
        assert_eq!(focus_to_lm4_domain("sae"), Some("sc_mgmt"));
        assert_eq!(focus_to_lm4_domain("solver"), Some("harness_evo"));
        assert_eq!(focus_to_evolve_track("auto"), None);
    }
}
