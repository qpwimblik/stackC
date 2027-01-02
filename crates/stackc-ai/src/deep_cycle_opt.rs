//! Phase 4 Runtime Orchestrator Leaf: Shared `CycleSnapshot`, `ChromaSAT` Parallel Wave Planner,
//! LHL Cadence Jitter, Anytime `VoC` Cycle Budget, and Entropy Stream Health Watchdog.
//!
//! Pure Rust `std`-only, zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.
//! Acyclic leaf inside `stackc-ai` (`fan_out = 0` inside `stackc-ai`; depends only on root `stackc`).

use std::collections::HashMap;
use std::path::Path;

use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_io::{compute_workspace_fingerprint, read_text_lossy};
use stackc::deep_neuro_math::{verify_and_schedule_batch, SymbolicBatchOp};

/// Immutable per-cycle snapshot eliminating redundant disk re-reads across orchestrator stages.
#[derive(Clone, Debug)]
pub struct CycleSnapshot {
    pub workspace_fp: String,
    files: HashMap<String, String>,
    cache_hits: usize,
}

impl CycleSnapshot {
    /// Captures workspace fingerprint and hot flat-file snapshots once at cycle start.
    pub fn capture(ws: &Path, kb_path: &Path) -> Self {
        let workspace_fp = compute_workspace_fingerprint(ws);
        let mut files = HashMap::with_capacity(6);
        if let Some(txt) = read_text_lossy(kb_path) {
            files.insert("kb".to_string(), txt);
        }
        for (key, fname) in [
            ("good_results", "DEEP_CALC_GOOD_RESULTS.txt"),
            ("opt_missions", "DEEP_CALC_OPT_MISSIONS.txt"),
            ("bug_fixes", "DEEP_CALC_BUG_FIXES.txt"),
            ("arch_upgrades", "DEEP_CALC_ARCH_UPGRADES.txt"),
        ] {
            if let Some(txt) = read_text_lossy(&ws.join(fname)) {
                files.insert(key.to_string(), txt);
            }
        }
        Self {
            workspace_fp,
            files,
            cache_hits: 0,
        }
    }

    pub fn kb_text(&mut self) -> Option<&str> {
        if self.files.contains_key("kb") {
            self.cache_hits = self.cache_hits.saturating_add(1);
        }
        self.files.get("kb").map(String::as_str)
    }

    pub fn prev_kb_ws_fp(&mut self) -> String {
        self.kb_text()
            .and_then(|t| {
                t.lines().next().and_then(|l| {
                    l.split('|')
                        .find_map(|p| p.strip_prefix("ws_fp=").map(|s| s.to_string()))
                })
            })
            .unwrap_or_default()
    }

    pub fn good_results_count(&mut self) -> usize {
        if self.files.contains_key("good_results") {
            self.cache_hits = self.cache_hits.saturating_add(1);
        }
        self.files
            .get("good_results")
            .map(|t| t.lines().filter(|l| l.starts_with("GR1|")).count())
            .unwrap_or(0)
    }

    pub fn invalidate(&mut self, key: &str) {
        self.files.remove(key);
    }

    pub fn cache_hits(&self) -> usize {
        self.cache_hits
    }
}

/// Specification for one phase/task passed to the `ChromaSAT` conflict-free wave planner.
#[derive(Clone, Debug)]
pub struct PhaseTaskSpec {
    pub id: &'static str,
    pub resource_mask: u32,
    pub est_vram_mb: u32,
    pub mutating: bool,
    pub priority: f64,
}

/// Verified conflict-free parallel execution waves returned by `ChromaSAT` (`color3`).
#[derive(Clone, Debug)]
pub struct PhaseWavePlan {
    pub waves: Vec<Vec<usize>>,
    pub wave_count: usize,
    pub color_verified: bool,
    pub elapsed_us: f64,
}

/// Plans conflict-free parallel execution waves for independent Deep Calc phases using
/// `HyperSAT` + `ChromaSAT` (`verify_and_schedule_batch`).
pub fn plan_phase_waves(
    specs: &[PhaseTaskSpec],
    hard_exclusivity_pairs: &[(usize, usize)],
    vram_budget_mb: u32,
) -> PhaseWavePlan {
    if specs.is_empty() {
        return PhaseWavePlan {
            waves: Vec::new(),
            wave_count: 0,
            color_verified: true,
            elapsed_us: 0.0,
        };
    }
    let ops: Vec<SymbolicBatchOp> = specs
        .iter()
        .map(|s| SymbolicBatchOp {
            op: s.id.to_string(),
            est_vram_mb: s.est_vram_mb,
            resource_mask: s.resource_mask,
            mutating: s.mutating,
            priority: s.priority,
        })
        .collect();
    let rep = verify_and_schedule_batch(&ops, vram_budget_mb.max(256), hard_exclusivity_pairs);
    PhaseWavePlan {
        wave_count: rep.wave_count,
        color_verified: rep.color_verified,
        waves: rep.waves,
        elapsed_us: rep.elapsed_us,
    }
}

#[inline]
fn fnv64_seed(item_id: &str, epoch_gen: usize, last_run_cycle: usize) -> [u8; 32] {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in item_id.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= (epoch_gen as u64).rotate_left(19);
    h ^= (last_run_cycle as u64).rotate_left(37);
    let mut seed = [0u8; 32];
    for (i, chunk) in seed.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let mut x = h.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        chunk.copy_from_slice(&(x ^ (x >> 31)).to_le_bytes());
    }
    seed
}

/// Applies deterministic `±15%` cadence jitter to break harmonic thundering-herd spikes.
pub fn jittered_cadence(
    item_id: &str,
    base_cycles: usize,
    base_secs: u64,
    epoch_gen: usize,
    last_run_cycle: usize,
) -> (usize, u64) {
    let seed = fnv64_seed(item_id, epoch_gen, last_run_cycle);
    let mut stream = DeepEntropyStream::from_seed_bytes(seed, "dc_cadence_jitter", false);
    let eff_cycles = if base_cycles >= 4 {
        let stagger = if stream.next_f64_unit() >= 0.5 { 1 } else { 0 };
        base_cycles.saturating_add(stagger)
    } else {
        base_cycles.max(1)
    };
    let eff_secs = if base_secs >= 60 {
        let factor = 0.85 + 0.30 * stream.next_f64_unit(); // [0.85, 1.15]
        ((base_secs as f64) * factor).round().max(1.0) as u64
    } else {
        base_secs
    };
    (eff_cycles, eff_secs)
}

/// Anytime Value-of-Computation (`VoC`) cycle budget capping background CPU bursts.
#[derive(Clone, Copy, Debug)]
pub struct CycleVocBudget {
    pub soft_budget_ms: u64,
}

impl CycleVocBudget {
    pub fn for_hardware(on_ac: bool, turbo: bool, check_yield: bool) -> Self {
        let soft_budget_ms = if !check_yield {
            u64::MAX
        } else if !on_ac {
            15_000
        } else if turbo {
            120_000
        } else {
            45_000
        };
        Self { soft_budget_ms }
    }

    pub fn allow_task(&self, elapsed_ms: f64, priority: u8, force_initial: bool) -> bool {
        if force_initial || priority >= 8 || self.soft_budget_ms == u64::MAX {
            return true;
        }
        if priority <= 6 && elapsed_ms >= (self.soft_budget_ms as f64) * 0.85 {
            return false;
        }
        true
    }
}

/// Health report for Deep Calc's hardware-LHL + ChaCha20 entropy stream.
#[derive(Clone, Debug)]
pub struct EntropyWatchdogReport {
    pub health_ok: bool,
    pub hw_lhl_backed: bool,
    pub compact_line: String,
}

/// Runs a fast per-cycle entropy stream health check and formats `ENTROPY_OPT|...`.
pub fn run_cycle_entropy_watchdog(cycle_id: usize) -> EntropyWatchdogReport {
    let mut stream = DeepEntropyStream::from_hw_lhl(&format!("dc_wd_{}", cycle_id));
    let (health_ok, score) = stream.verify_stream_health();
    let rcpt = stream.receipt();
    let compact_line = format!(
        "health_ok={}|score={:.3}|hw_lhl={}|{}",
        health_ok,
        score,
        rcpt.hw_lhl_backed,
        rcpt.compact_tag()
    );
    EntropyWatchdogReport {
        health_ok,
        hw_lhl_backed: rcpt.hw_lhl_backed,
        compact_line,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_captures_and_invalidates() {
        let tmp = std::env::temp_dir().join(format!("dc_cycle_opt_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let kb = tmp.join("DEEP_CALC_KB.txt");
        std::fs::write(&kb, "DCKB1|cycle=1|ws_fp=abc123\n").unwrap();
        std::fs::write(tmp.join("DEEP_CALC_GOOD_RESULTS.txt"), "GR1|id=1\nGR1|id=2\n").unwrap();

        let mut snap = CycleSnapshot::capture(&tmp, &kb);
        assert_eq!(snap.prev_kb_ws_fp(), "abc123");
        assert_eq!(snap.good_results_count(), 2);
        assert!(snap.cache_hits() >= 2);
        snap.invalidate("good_results");
        assert_eq!(snap.good_results_count(), 0);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn chromasat_wave_planner_separates_exclusive_tasks() {
        let specs = [
            PhaseTaskSpec { id: "fiber", resource_mask: 1 << 0, est_vram_mb: 0, mutating: true, priority: 5.0 },
            PhaseTaskSpec { id: "hyperfocal", resource_mask: 1 << 0, est_vram_mb: 0, mutating: true, priority: 5.0 },
            PhaseTaskSpec { id: "hf_conic", resource_mask: 1 << 2, est_vram_mb: 0, mutating: false, priority: 10.0 },
        ];
        let plan = plan_phase_waves(&specs, &[], 2048);
        assert!(plan.color_verified);
        assert!(plan.wave_count >= 2, "expected >= 2 waves, got {:?}", plan);
        for wave in &plan.waves {
            assert!(!(wave.contains(&0) && wave.contains(&1)));
        }
    }

    #[test]
    fn cadence_jitter_bounds_and_spread() {
        let mut secs_vals = Vec::new();
        for i in 0..16 {
            let (ec, es) = jittered_cadence(&format!("work_{}", i), 6, 600, 1, 12);
            assert!(ec == 6 || ec == 7);
            assert!((510..=690).contains(&es), "es={} out of ±15% bounds", es);
            secs_vals.push(es);
        }
        secs_vals.sort_unstable();
        secs_vals.dedup();
        assert!(secs_vals.len() >= 6, "expected jitter spread across items");
    }

    #[test]
    fn voc_budget_and_entropy_watchdog() {
        let batt = CycleVocBudget::for_hardware(false, false, true);
        assert!(batt.allow_task(14_000.0, 9, false));
        assert!(batt.allow_task(14_000.0, 5, true));
        assert!(!batt.allow_task(14_000.0, 5, false));

        let unlim = CycleVocBudget::for_hardware(false, false, false);
        assert!(unlim.allow_task(999_999.0, 1, false));

        let wd = run_cycle_entropy_watchdog(1);
        assert!(wd.health_ok);
        assert!(wd.compact_line.contains("health_ok=true"));
    }
}
