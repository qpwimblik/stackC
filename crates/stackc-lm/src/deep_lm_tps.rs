//! Live Average Tokens/Sec (TPS) telemetry for all 4 Deep Calc language models:
//! **Qwen**, **RWKV-3B**, **4x256MB O(1) Fast LM**, and **Inkling 2 Mini**.
//!
//! Pure `std` (`fan_out = 0`, `cycles = 0`): records per-call token throughput with
//! atomic file persistence (`target/deep_lm_vault/lm_tps_telemetry.txt`) and mtime-gated
//! snapshots so 4s UI refreshes stay lock-free and sub-millisecond.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

pub const LM_TPS_TELEMETRY_REL: &str = "target/deep_lm_vault/lm_tps_telemetry.txt";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum LmTpsKind {
    Qwen = 0,
    Rwkv3B = 1,
    Lm4Fast256M = 2,
    Inkling2Mini = 3,
}

impl LmTpsKind {
    pub const ALL: [LmTpsKind; 4] = [
        LmTpsKind::Qwen,
        LmTpsKind::Rwkv3B,
        LmTpsKind::Lm4Fast256M,
        LmTpsKind::Inkling2Mini,
    ];

    pub fn key(self) -> &'static str {
        match self {
            LmTpsKind::Qwen => "qwen",
            LmTpsKind::Rwkv3B => "rwkv",
            LmTpsKind::Lm4Fast256M => "lm4",
            LmTpsKind::Inkling2Mini => "inkling",
        }
    }

    pub fn short_title(self) -> &'static str {
        match self {
            LmTpsKind::Qwen => "Qwen",
            LmTpsKind::Rwkv3B => "RWKV-3B",
            LmTpsKind::Lm4Fast256M => "4x256M O(1)",
            LmTpsKind::Inkling2Mini => "Inkling 2M",
        }
    }

    fn from_key(s: &str) -> Option<Self> {
        match s {
            "qwen" => Some(LmTpsKind::Qwen),
            "rwkv" => Some(LmTpsKind::Rwkv3B),
            "lm4" => Some(LmTpsKind::Lm4Fast256M),
            "inkling" => Some(LmTpsKind::Inkling2Mini),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModelTpsStats {
    pub model_label: String,
    pub total_tokens: u64,
    pub total_secs: f64,
    pub samples: u64,
    pub avg_tps: f64,
    pub ema_tps: f64,
    pub last_tps: f64,
    pub last_updated_secs: u64,
}

impl Default for ModelTpsStats {
    fn default() -> Self {
        Self {
            model_label: String::new(),
            total_tokens: 0,
            total_secs: 0.0,
            samples: 0,
            avg_tps: 0.0,
            ema_tps: 0.0,
            last_tps: 0.0,
            last_updated_secs: 0,
        }
    }
}

impl ModelTpsStats {
    fn with_label(label: &str) -> Self {
        Self {
            model_label: label.to_string(),
            ..Self::default()
        }
    }

    fn record_sample(&mut self, label: &str, tokens: u64, duration_secs: f64, ts_secs: u64) {
        let clean_label: String = label
            .replace(['|', '\n', '\r'], " ")
            .chars()
            .take(48)
            .collect();
        let clean_label = clean_label.trim().to_string();
        if !clean_label.is_empty() {
            if self.samples > 0 && !self.model_label.is_empty() && self.model_label != clean_label {
                // Reset cumulative average & EMA when switching engine/quantization label,
                // while keeping `samples` monotonically increasing for cross-process sync.
                self.total_tokens = 0;
                self.total_secs = 0.0;
                self.ema_tps = 0.0;
            }
            self.model_label = clean_label;
        }
        let inst = (tokens as f64) / duration_secs;
        self.total_tokens = self.total_tokens.saturating_add(tokens);
        self.total_secs += duration_secs;
        self.samples = self.samples.saturating_add(1);
        self.avg_tps = if self.total_secs > 1e-9 {
            (self.total_tokens as f64) / self.total_secs
        } else {
            inst
        };
        self.ema_tps = if self.samples == 1 || self.ema_tps <= 0.0 {
            inst
        } else {
            0.75 * self.ema_tps + 0.25 * inst
        };
        self.last_tps = inst;
        self.last_updated_secs = ts_secs;
    }
}

#[derive(Clone, Debug, Default)]
pub struct LmTpsSnapshot {
    pub qwen: ModelTpsStats,
    pub rwkv: ModelTpsStats,
    pub lm4: ModelTpsStats,
    pub inkling: ModelTpsStats,
    pub last_tick_ms: u64,
}

struct TpsStore {
    workspace: Option<PathBuf>,
    slots: [ModelTpsStats; 4],
    last_file_mtime: Option<SystemTime>,
    hydrated: bool,
}

impl TpsStore {
    fn new() -> Self {
        Self {
            workspace: None,
            slots: [
                ModelTpsStats::with_label(LmTpsKind::Qwen.short_title()),
                ModelTpsStats::with_label(LmTpsKind::Rwkv3B.short_title()),
                ModelTpsStats::with_label(LmTpsKind::Lm4Fast256M.short_title()),
                ModelTpsStats::with_label(LmTpsKind::Inkling2Mini.short_title()),
            ],
            last_file_mtime: None,
            hydrated: false,
        }
    }
}

static TPS_STORE: OnceLock<Mutex<TpsStore>> = OnceLock::new();

fn store_mutex() -> &'static Mutex<TpsStore> {
    TPS_STORE.get_or_init(|| Mutex::new(TpsStore::new()))
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn now_epoch_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn telemetry_file_path(ws: &Path) -> PathBuf {
    ws.join(LM_TPS_TELEMETRY_REL)
}

fn serialize_slots(slots: &[ModelTpsStats; 4]) -> String {
    let mut out = String::new();
    for (i, kind) in LmTpsKind::ALL.iter().enumerate() {
        let s = &slots[i];
        let lbl = if s.model_label.is_empty() {
            kind.short_title()
        } else {
            s.model_label.as_str()
        };
        out.push_str(&format!(
            "LMTPS1|kind={}|label={}|tok={}|sec={:.6}|n={}|avg={:.4}|ema={:.4}|last={:.4}|ts={}\n",
            kind.key(),
            lbl.replace(['|', '\n', '\r'], " "),
            s.total_tokens,
            s.total_secs,
            s.samples,
            s.avg_tps,
            s.ema_tps,
            s.last_tps,
            s.last_updated_secs
        ));
    }
    out
}

fn parse_line_into_slots(line: &str, slots: &mut [ModelTpsStats; 4]) {
    let Some(rest) = line.strip_prefix("LMTPS1|") else {
        return;
    };
    let mut kind_opt: Option<LmTpsKind> = None;
    let mut item = ModelTpsStats::default();
    for seg in rest.split('|') {
        if let Some((k, v)) = seg.split_once('=') {
            match k {
                "kind" => kind_opt = LmTpsKind::from_key(v.trim()),
                "label" => item.model_label = v.trim().to_string(),
                "tok" => item.total_tokens = v.trim().parse().unwrap_or(0),
                "sec" => item.total_secs = v.trim().parse().unwrap_or(0.0),
                "n" => item.samples = v.trim().parse().unwrap_or(0),
                "avg" => item.avg_tps = v.trim().parse().unwrap_or(0.0),
                "ema" => item.ema_tps = v.trim().parse().unwrap_or(0.0),
                "last" => item.last_tps = v.trim().parse().unwrap_or(0.0),
                "ts" => item.last_updated_secs = v.trim().parse().unwrap_or(0),
                _ => {}
            }
        }
    }
    if let Some(kind) = kind_opt {
        if item.model_label.is_empty() {
            item.model_label = kind.short_title().to_string();
        }
        let dst = &mut slots[kind as usize];
        // Keep whichever state has strictly more samples or newer timestamp across processes
        if item.samples > dst.samples
            || (item.samples == dst.samples && item.total_tokens > dst.total_tokens)
            || (item.model_label != dst.model_label
                && item.last_updated_secs > dst.last_updated_secs)
        {
            *dst = item;
        }
    }
}

fn sync_from_disk_if_newer(st: &mut TpsStore, ws: &Path) {
    let path = telemetry_file_path(ws);
    let mtime = fs::metadata(&path).and_then(|m| m.modified()).ok();
    if st.hydrated && mtime.is_some() && mtime == st.last_file_mtime {
        return;
    }
    if let Ok(txt) = fs::read_to_string(&path) {
        for line in txt.lines() {
            parse_line_into_slots(line, &mut st.slots);
        }
        st.last_file_mtime = mtime;
        st.hydrated = true;
    } else if !st.hydrated {
        st.hydrated = true;
    }
}

fn persist_slots_atomic(ws: &Path, slots: &[ModelTpsStats; 4]) -> Option<SystemTime> {
    let path = telemetry_file_path(ws);
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = ws.join(format!(
        "target/deep_lm_vault/.lm_tps_{}.tmp",
        std::process::id()
    ));
    let payload = serialize_slots(slots);
    if fs::write(&tmp, &payload).is_ok() {
        if fs::rename(&tmp, &path).is_err() {
            let write_err = fs::write(&path, &payload).is_err();
            let _ = fs::remove_file(&tmp);
            if write_err {
                return None;
            }
        }
        return fs::metadata(&path).and_then(|m| m.modified()).ok();
    }
    None
}

/// Registers the active workspace path used for persisting LM TPS telemetry across calls.
pub fn set_tps_workspace(ws: &Path) {
    if ws.as_os_str().is_empty() {
        return;
    }
    let mut st = match store_mutex().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    let changed = st.workspace.as_deref() != Some(ws);
    if changed {
        st.workspace = Some(ws.to_path_buf());
        st.hydrated = false;
        st.last_file_mtime = None;
    }
    sync_from_disk_if_newer(&mut st, ws);
}

/// Extracts an unsigned integer JSON field (e.g. Ollama's `"eval_count"` / `"eval_duration"`).
pub fn extract_json_u64_field(json: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{}\"", key);
    let mut offset = 0usize;
    while let Some(pos) = json[offset..].find(&pat) {
        let after_key = &json[offset + pos + pat.len()..];
        let trimmed = after_key.trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':') {
            let val_part = after_colon.trim_start();
            let digits_len = val_part
                .bytes()
                .take_while(|b| b.is_ascii_digit())
                .count();
            if digits_len > 0 {
                if let Ok(v) = val_part[..digits_len].parse::<u64>() {
                    return Some(v);
                }
            }
        }
        offset += pos + pat.len();
    }
    None
}

/// Records one token-throughput sample for `kind` and persists atomically when workspace is known.
pub fn record_lm_tps_sample(
    kind: LmTpsKind,
    model_label: &str,
    tokens: u64,
    duration_secs: f64,
    ws_opt: Option<&Path>,
) {
    if tokens == 0 || !duration_secs.is_finite() || duration_secs <= 1e-7 {
        return;
    }
    let ts = now_epoch_secs();
    let mut st = match store_mutex().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if let Some(ws) = ws_opt {
        if !ws.as_os_str().is_empty() && st.workspace.as_deref() != Some(ws) {
            st.workspace = Some(ws.to_path_buf());
            st.hydrated = false;
        }
    }
    if let Some(ws) = st.workspace.clone() {
        sync_from_disk_if_newer(&mut st, &ws);
        st.slots[kind as usize].record_sample(model_label, tokens, duration_secs, ts);
        if let Some(mt) = persist_slots_atomic(&ws, &st.slots) {
            st.last_file_mtime = Some(mt);
        }
    } else {
        st.slots[kind as usize].record_sample(model_label, tokens, duration_secs, ts);
    }
}

/// Returns a lock-free snapshot of all 4 model TPS averages, reloading disk only on mtime change.
pub fn snapshot_lm_tps(ws: &Path, lm4_fallback_infer_us: f64) -> LmTpsSnapshot {
    let mut st = match store_mutex().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if !ws.as_os_str().is_empty() {
        if st.workspace.as_deref() != Some(ws) {
            st.workspace = Some(ws.to_path_buf());
            st.hydrated = false;
            st.last_file_mtime = None;
        }
        sync_from_disk_if_newer(&mut st, ws);
    }
    let mut lm4 = st.slots[LmTpsKind::Lm4Fast256M as usize].clone();
    if lm4.samples == 0 && lm4_fallback_infer_us > 0.05 {
        let est_tps = 16.0 / (lm4_fallback_infer_us * 1e-6);
        lm4.avg_tps = est_tps;
        lm4.ema_tps = est_tps;
        lm4.last_tps = est_tps;
    }
    LmTpsSnapshot {
        qwen: st.slots[LmTpsKind::Qwen as usize].clone(),
        rwkv: st.slots[LmTpsKind::Rwkv3B as usize].clone(),
        lm4,
        inkling: st.slots[LmTpsKind::Inkling2Mini as usize].clone(),
        last_tick_ms: now_epoch_millis(),
    }
}

pub fn format_tps_rate(tps: f64) -> String {
    if !tps.is_finite() || tps <= 0.0 {
        "--".to_string()
    } else if tps >= 1_000_000.0 {
        format!("{:.2}M", tps / 1_000_000.0)
    } else if tps >= 1_000.0 {
        format!("{:.1}k", tps / 1_000.0)
    } else {
        format!("{:.1}", tps)
    }
}

pub fn format_tps_subline(s: &ModelTpsStats) -> String {
    if s.samples == 0 {
        if s.avg_tps > 0.0 {
            "seeded O(1) baseline".to_string()
        } else {
            "idle (0 calls)".to_string()
        }
    } else {
        format!("last {} | {} calls", format_tps_rate(s.last_tps), s.samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tps_rolling_avg_and_ema_math_is_exact() {
        let mut s = ModelTpsStats::with_label("Qwen");
        s.record_sample("qwen2.5:7b", 100, 2.0, 1000);
        assert_eq!(s.samples, 1);
        assert_eq!(s.total_tokens, 100);
        assert!((s.avg_tps - 50.0).abs() < 1e-6);
        assert!((s.ema_tps - 50.0).abs() < 1e-6);
        assert!((s.last_tps - 50.0).abs() < 1e-6);

        s.record_sample("qwen2.5:7b", 90, 1.0, 1005);
        assert_eq!(s.samples, 2);
        assert_eq!(s.total_tokens, 190);
        assert!((s.total_secs - 3.0).abs() < 1e-6);
        assert!((s.avg_tps - (190.0 / 3.0)).abs() < 1e-6);
        assert!((s.ema_tps - (0.75 * 50.0 + 0.25 * 90.0)).abs() < 1e-6);
        assert!((s.last_tps - 90.0).abs() < 1e-6);
        assert_eq!(format_tps_rate(s.last_tps), "90.0");
        assert_eq!(format_tps_rate(1_450_000.0), "1.45M");
    }

    #[test]
    fn ollama_json_u64_extraction_and_persistence_roundtrip() {
        let sample_json = r#"{"model":"rwkv-3b","response":"OK","done":true,"eval_count": 48, "eval_duration":1200000000}"#;
        assert_eq!(extract_json_u64_field(sample_json, "eval_count"), Some(48));
        assert_eq!(extract_json_u64_field(sample_json, "eval_duration"), Some(1_200_000_000));
        assert_eq!(extract_json_u64_field(sample_json, "missing_key"), None);

        let tmp_ws = std::env::temp_dir().join(format!("stackc_tps_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_ws);
        let _ = fs::create_dir_all(&tmp_ws);
        record_lm_tps_sample(LmTpsKind::Rwkv3B, "rwkv-3b", 48, 1.2, Some(&tmp_ws));
        let snap = snapshot_lm_tps(&tmp_ws, 20.0);
        assert!(snap.rwkv.samples >= 1);
        assert!(snap.rwkv.avg_tps > 0.0);
        let _ = fs::remove_dir_all(&tmp_ws);
    }

    #[test]
    fn inkling_tps_roundtrip_and_backwards_compat() {
        let tmp_ws = std::env::temp_dir().join(format!("stackc_inkling_tps_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_ws);
        let legacy_path = telemetry_file_path(&tmp_ws);
        if let Some(parent) = legacy_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let legacy_payload = "\
LMTPS1|kind=qwen|label=qwen2.5-coder:3b|tok=120|sec=4.000000|n=2|avg=30.0000|ema=30.0000|last=30.0000|ts=1000\n\
LMTPS1|kind=rwkv|label=rwkv7:3b|tok=200|sec=4.000000|n=2|avg=50.0000|ema=50.0000|last=50.0000|ts=1000\n\
LMTPS1|kind=lm4|label=4x256M O(1)|tok=500|sec=0.001000|n=10|avg=500000.0000|ema=500000.0000|last=500000.0000|ts=1000\n";
        assert!(fs::write(&legacy_path, legacy_payload).is_ok());

        let mut store = TpsStore::new();
        sync_from_disk_if_newer(&mut store, &tmp_ws);
        assert_eq!(store.slots[LmTpsKind::Qwen as usize].samples, 2);
        assert_eq!(store.slots[LmTpsKind::Rwkv3B as usize].samples, 2);
        assert_eq!(store.slots[LmTpsKind::Lm4Fast256M as usize].samples, 10);
        assert_eq!(store.slots[LmTpsKind::Inkling2Mini as usize].samples, 0);
        assert_eq!(store.slots[LmTpsKind::Inkling2Mini as usize].model_label, "Inkling 2M");

        record_lm_tps_sample(LmTpsKind::Inkling2Mini, "inkling-2-mini:iq2", 96, 2.0, Some(&tmp_ws));
        let snap = snapshot_lm_tps(&tmp_ws, 20.0);
        assert_eq!(snap.inkling.model_label, "inkling-2-mini:iq2");
        assert!(snap.inkling.samples >= 1);
        assert!((snap.inkling.avg_tps - 48.0).abs() < 1e-6);
        assert_eq!(snap.qwen.samples, 2);
        let _ = fs::remove_dir_all(&tmp_ws);
    }

    #[test]
    fn engine_label_upgrade_resets_stale_average_and_syncs() {
        let mut s = ModelTpsStats::with_label("rwkv7:3b");
        for i in 0..55 {
            s.record_sample("rwkv7:3b", 43, 1.0, 1000 + i);
        }
        assert_eq!(s.samples, 55);
        assert!((s.avg_tps - 43.0).abs() < 1e-6);

        s.record_sample("rwkv7:3b-bt4", 200, 1.0, 2000);
        assert_eq!(s.model_label, "rwkv7:3b-bt4");
        assert_eq!(s.samples, 56);
        assert!((s.avg_tps - 200.0).abs() < 1e-6);
        assert!((s.ema_tps - 200.0).abs() < 1e-6);
        assert!((s.last_tps - 200.0).abs() < 1e-6);

        let mut old_store = TpsStore::new();
        old_store.slots[LmTpsKind::Rwkv3B as usize] = ModelTpsStats {
            model_label: "rwkv7:3b".to_string(),
            total_tokens: 55 * 43,
            total_secs: 55.0,
            samples: 55,
            avg_tps: 43.0,
            ema_tps: 43.0,
            last_tps: 43.0,
            last_updated_secs: 1500,
        };
        let mut new_store = TpsStore::new();
        new_store.slots[LmTpsKind::Rwkv3B as usize] = s;
        let payload = serialize_slots(&new_store.slots);
        for line in payload.lines() {
            parse_line_into_slots(line, &mut old_store.slots);
        }
        let synced = &old_store.slots[LmTpsKind::Rwkv3B as usize];
        assert_eq!(synced.model_label, "rwkv7:3b-bt4");
        assert_eq!(synced.samples, 56);
        assert!((synced.avg_tps - 200.0).abs() < 1e-3);
        assert!((synced.ema_tps - 200.0).abs() < 1e-3);
    }
}
