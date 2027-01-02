//! Offline hardware-aware background deep-calculation engine linked to `sc_top_runs`.
//! Runs high-medium intensity sweeps, solver checks, and MSOP plan precomputation
//! when the laptop is on (offline-first, AC vs battery adaptive), yields immediately
//! when `sc_top_runs` is called, and supports offline SHA-256 atomic self-updating.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use stackc::compiler_facade::altbt_swar::frustum_cull_spheres_64;
pub use crate::deep_docs_facade::deep_hw::{
    apply_process_priority, compute_target_threads, compute_target_threads_adaptive,
    detect_cpu_topology, detect_simd_isa, ensure_windows_autostart, format_gpu_wake_hint,
    format_hw_audit_compact, probe_gpu_hardware, probe_hardware, probe_hardware_with_policy,
    sample_memory_stats, sample_user_idle_secs, terminate_hung_exe_instances, CpuTopologyInfo,
    GpuHardwareInfo, HardwareProfile, BELOW_NORMAL_PRIORITY_CLASS, IDLE_PRIORITY_CLASS,
};
pub use crate::deep_daily_chores as daily_chores;
pub use stackc_lm::deep_extended_mind;
pub use crate::deep_docs_facade::deep_hf_conic_research::run_conic_opt_benchmark;
pub use crate::deep_lm_facade;
use crate::deep_docs_facade::deep_io::{configure_hidden_command, read_rolling_ledger_count};
use crate::deep_facade::deep_opt_missions::{advance_opt_missions, load_or_seed_opt_missions, save_opt_missions};
use crate::deep_facade::eccentricity_journal::{
    advance_campaign_units, append_journal_entry, explore_eccentricities, load_or_seed_campaign,
    read_journal_summary, save_campaign,
};
use stackc::engine_facade::ecstatica_engine::{CpuEcstaticaRenderer, TileGrid};
pub use stackc::engine_facade::ecstatica_engine::{benchmark_simd_dot_vs_scalar, simd_dot_f32, ParallelPool};
use stackc::engine_facade::ecstatica_models::{ModelKind, ModelSceneState};
use stackc::engine_facade::hyperfocal::{pn_pack_2to1, pn_unpack_2to1};
use crate::msop_planner::{
    eval_fiber_anisotropy_point, generate_opt_plan, run_msop_scan, scan_sae_bundles, PlanItem,
};
use stackc::sae;
use stackc::engine_facade::solis_world::{GameState, InputState};

pub use crate::deep_calc_ctl::*;


#[derive(Clone, Debug)]
pub struct DeepCalcReport {
    pub cycle_id: usize,
    pub epoch_secs: u64,
    pub status: String,
    pub yielded: bool,
    pub elapsed_ms: f64,
    pub hw: HardwareProfile,
    pub workspace_fp: String,
    pub deep_calc_sha256: String,
    pub sc_top_runs_sha256: String,
    pub fiber_summary: String,
    pub hyperfocal_summary: String,
    pub hf_conic_summary: String,
    pub msop_health: usize,
    pub msop_summary: String,
    pub engine_summary: String,
    pub sae_summary: String,
    pub solver_summary: String,
    pub eccentricity_summary: String,
    pub campaign_summary: String,
    pub opt_missions_summary: String,
    pub bug_hunt_summary: String,
    pub arch_summary: String,
    pub brains_summary: String,
    pub coworkers_summary: String,
    pub neural_pipe_summary: String,
    pub log_prune_summary: String,
    pub rolling_work_summary: String,
    pub alpha_evolve_summary: String,
    pub sota_research_summary: String,
    pub codebase_guide_summary: String,
    pub lm4_summary: String,
    pub checkpoint_summary: String,
    pub work_brew_summary: String,
    pub entropy_opt_summary: String,
    pub new_good_result: Option<String>,
    pub top_plan: Vec<PlanItem>,
}


#[derive(Clone, Debug)]
pub struct DeepCalcKbView {
    pub exists: bool,
    pub path: String,
    pub cycle_id: usize,
    pub status: String,
    pub epoch_secs: u64,
    pub age_secs: u64,
    pub hw_line: String,
    pub fiber_line: String,
    pub hyperfocal_line: String,
    pub hf_conic_line: String,
    pub msop_line: String,
    pub engine_line: String,
    pub sae_line: String,
    pub solver_line: String,
    pub eccentricity_line: String,
    pub campaign_line: String,
    pub opt_missions_line: String,
    pub bug_hunt_line: String,
    pub arch_line: String,
    pub brains_line: String,
    pub coworkers_line: String,
    pub neural_pipe_line: String,
    pub log_prune_line: String,
    pub rolling_work_line: String,
    pub alpha_evolve_line: String,
    pub sota_research_line: String,
    pub codebase_guide_line: String,
    pub lm4_line: String,
    pub checkpoint_line: String,
    pub work_brew_line: String,
    pub plan_lines: Vec<String>,
    pub deep_sha256: String,
    pub sc_top_runs_sha256: String,
}

pub fn probe_hardware_adaptive(cfg: &DeepCalcConfig) -> HardwareProfile {
    probe_hardware_with_policy(
        cfg.ac_threads_pct,
        cfg.ac_idle_threads_pct,
        cfg.battery_threads_pct,
        cfg.idle_boost_secs,
    )
}


pub use crate::deep_docs_facade::deep_io::compute_workspace_fingerprint;

fn read_prev_cycle_id(kb_path: &Path) -> usize {
    let Ok(txt) = fs::read_to_string(kb_path) else { return 0; };
    for l in txt.lines() {
        if l.starts_with("DCKB1|") {
            for p in l.split('|') {
                if let Some((k, v)) = p.split_once('=') {
                    if k == "cycle" {
                        return v.parse::<usize>().unwrap_or(0);
                    }
                }
            }
        }
    }
    0
}

fn make_aborted_report(
    cycle_id: usize,
    hw: HardwareProfile,
    cfg: &DeepCalcConfig,
    reason: &str,
    yielded: bool,
    t0: Instant,
) -> DeepCalcReport {
    let cur_exe = std::env::current_exe().unwrap_or_else(|_| cfg.update_source.clone());
    DeepCalcReport {
        cycle_id,
        epoch_secs: now_epoch_secs(),
        status: reason.to_string(),
        yielded,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        hw,
        workspace_fp: compute_workspace_fingerprint(&cfg.workspace),
        deep_calc_sha256: sae::sc_sha256_file(&cur_exe.to_string_lossy()),
        sc_top_runs_sha256: sae::sc_sha256_file(&cfg.sc_top_runs_bin.to_string_lossy()),
        fiber_summary: reason.into(),
        hyperfocal_summary: reason.into(),
        hf_conic_summary: reason.into(),
        msop_health: 0,
        msop_summary: reason.into(),
        engine_summary: reason.into(),
        sae_summary: reason.into(),
        solver_summary: reason.into(),
        eccentricity_summary: reason.into(),
        campaign_summary: reason.into(),
        opt_missions_summary: reason.into(),
        bug_hunt_summary: reason.into(),
        arch_summary: reason.into(),
        brains_summary: reason.into(),
        coworkers_summary: reason.into(),
        neural_pipe_summary: reason.into(),
        log_prune_summary: reason.into(),
        rolling_work_summary: reason.into(),
        alpha_evolve_summary: reason.into(),
        sota_research_summary: reason.into(),
        codebase_guide_summary: reason.into(),
        lm4_summary: reason.into(),
        checkpoint_summary: reason.into(),
        work_brew_summary: reason.into(),
        entropy_opt_summary: reason.into(),
        new_good_result: None,
        top_plan: Vec::new(),
    }
}

pub fn run_deep_cycle(cfg: &DeepCalcConfig, check_yield: bool) -> Result<DeepCalcReport, String> {
    let t0 = Instant::now();
    deep_lm_facade::set_tps_workspace(&cfg.workspace);
    let cycle_id = read_prev_cycle_id(&cfg.kb_path) + 1;
    let hw = probe_hardware_adaptive(cfg);
    let _ = apply_process_priority(hw.priority_class);

    if hw.paused_low_battery {
        let rep = make_aborted_report(cycle_id, hw, cfg, "PAUSED_LOW_BATTERY", false, t0);
        write_deep_kb_and_log(cfg, &rep)?;
        return Ok(rep);
    }

    static CWD_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    let _cwd_mutex = CWD_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    struct CwdRestoreGuard(Option<std::path::PathBuf>);
    impl Drop for CwdRestoreGuard {
        fn drop(&mut self) {
            if let Some(ref oc) = self.0 {
                let _ = std::env::set_current_dir(oc);
            }
        }
    }
    let orig_cwd = std::env::current_dir().ok();
    let switched_cwd = orig_cwd.as_deref() != Some(cfg.workspace.as_path())
        && cfg.workspace.join("Cargo.toml").is_file();
    let _restore = CwdRestoreGuard(if switched_cwd { orig_cwd } else { None });
    if switched_cwd {
        let _ = std::env::set_current_dir(&cfg.workspace);
    }
    run_deep_cycle_inner(cfg, cycle_id, hw, check_yield, t0)
}

fn parse_grid_dims(param: Option<&str>, def_e: usize, def_f: usize) -> (usize, usize) {
    if let Some(p) = param {
        if let Some((a, b)) = p.split_once('x') {
            let e = a.trim().parse::<usize>().unwrap_or(def_e).clamp(2, 1920);
            let f = b.trim().parse::<usize>().unwrap_or(def_f).clamp(2, 1080);
            return (e, f);
        }
    }
    (def_e, def_f)
}

fn parse_cached_plan_lines(kb_path: &Path) -> Vec<PlanItem> {
    let Ok(txt) = fs::read_to_string(kb_path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in txt.lines() {
        let Some(rest) = line.strip_prefix("PLAN|") else {
            continue;
        };
        let mut item = PlanItem {
            rank: 0,
            id: String::new(),
            wave: 1,
            subsystem: String::new(),
            roi: 0.0,
            impact: 0.0,
            effort: 1.0,
            urgency: 1.0,
            confidence: 1.0,
            blast_radius: 1,
            files: String::new(),
            gain: String::new(),
            oracle: String::new(),
            test_filter: String::new(),
            guard: String::new(),
        };
        for p in rest.split('|') {
            if let Some((k, v)) = p.split_once('=') {
                match k {
                    "rank" => item.rank = v.parse().unwrap_or(0),
                    "w" => item.wave = v.parse().unwrap_or(1),
                    "sub" => item.subsystem = v.to_string(),
                    "id" => item.id = v.to_string(),
                    "roi" => item.roi = v.parse().unwrap_or(0.0),
                    "gain" => item.gain = v.to_string(),
                    "oracle" => item.oracle = v.to_string(),
                    "test" => item.test_filter = v.to_string(),
                    _ => {}
                }
            }
        }
        if !item.id.is_empty() {
            out.push(item);
        }
    }
    out
}

struct CycleCtx<'a> {
    cfg: &'a DeepCalcConfig,
    pool: &'a ParallelPool,
    rw_st: &'a mut crate::deep_facade::deep_rolling_work::RollingWorkState,
    ckpt: &'a mut crate::deep_docs_facade::deep_checkpoint::DeepCalcCheckpoint,
    snap: &'a mut crate::deep_cycle_opt::CycleSnapshot,
    voc: &'a crate::deep_cycle_opt::CycleVocBudget,
    waves_executed: usize,
    ckpt_dirty: bool,
    resumed_phase: usize,
    resumed_map: &'a BTreeMap<String, String>,
    cycle_id: usize,
    now_s: u64,
    code_changed_quiet: bool,
    force_initial: bool,
    turbo_boost: bool,
    hw: &'a HardwareProfile,
    check_yield: bool,
    t0: Instant,
}

impl<'a> CycleCtx<'a> {
    fn can_skip(&self, phase_idx: usize, key: &str) -> Option<String> {
        if self.resumed_phase >= phase_idx {
            self.resumed_map.get(key).cloned()
        } else {
            None
        }
    }

    fn work_due(&self, id: &str) -> bool {
        let prio = crate::deep_facade::deep_rolling_work::item_priority(self.rw_st, id);
        if !self.voc.allow_task(self.t0.elapsed().as_secs_f64() * 1000.0, prio, self.force_initial) {
            return false;
        }
        crate::deep_facade::deep_rolling_work::is_work_due_jittered(
            self.rw_st,
            id,
            self.cycle_id,
            self.now_s,
            self.code_changed_quiet,
            self.force_initial,
        )
    }

    fn should_yield(&self) -> bool {
        self.check_yield
            && (should_yield_to_work_or_build(&self.cfg.workspace).is_some()
                || is_stop_requested(&self.cfg.install_dir))
    }

    fn aborted_yield(&self) -> DeepCalcReport {
        make_aborted_report(
            self.cycle_id,
            self.hw.clone(),
            self.cfg,
            "YIELDED_FOREGROUND",
            true,
            self.t0,
        )
    }

    /// Updates in-memory checkpoint state; flushes to disk are coalesced per stage boundary.
    fn mark_phase(&mut self, phase_idx: usize, name: &str, key: &str, summary: &str) {
        if self.resumed_phase < phase_idx {
            self.ckpt.last_completed_phase = phase_idx;
            self.ckpt.phase_name = name.to_string();
            self.ckpt.updated_ts = crate::deep_docs_facade::deep_io::now_secs();
            self.ckpt
                .phase_summaries
                .insert(key.to_string(), summary.to_string());
            self.ckpt_dirty = true;
        }
    }

    fn flush_checkpoint(&mut self) {
        if self.ckpt_dirty {
            let _ = crate::deep_docs_facade::deep_checkpoint::save_checkpoint(
                &self.cfg.workspace,
                self.ckpt,
            );
            self.ckpt_dirty = false;
        }
    }

    fn cached_summary(&self, id: &str) -> String {
        crate::deep_facade::deep_rolling_work::cached_work_summary(self.rw_st, id)
            .unwrap_or_else(|| "paused".into())
    }
}

fn eval_fiber_task(n_ei: usize, n_fi: usize, cycle_id: usize) -> String {
    let (mut f_min, mut f_max, mut f_sum) = (f64::MAX, 0.0_f64, 0.0_f64);
    let (mut f_min_pt, mut f_max_pt, mut f_pts) = ((0.0, 0.0), (0.0, 0.0), 0usize);
    for ei in 0..n_ei {
        let e = 0.70 + (ei as f64) * 0.15;
        for fi in 0..n_fi {
            let f = 0.80 + (fi as f64) * 0.20;
            let (a, _, _) = eval_fiber_anisotropy_point(e, f);
            if a < f_min {
                f_min = a;
                f_min_pt = (e, f);
            }
            if a > f_max {
                f_max = a;
                f_max_pt = (e, f);
            }
            f_sum += a;
            f_pts += 1;
        }
    }
    let mut lhs_stream = stackc::deep_entropy_stream::DeepEntropyStream::from_hw_lhl(&format!("fiber_lhs_{}", cycle_id));
    let lhs_pts = crate::deep_work_stoch::sample_lhs_2d(
        16,
        0.70,
        0.70 + (n_ei.saturating_sub(1) as f64) * 0.15,
        0.80,
        0.80 + (n_fi.saturating_sub(1) as f64) * 0.20,
        &mut lhs_stream,
    );
    let mut race = crate::deep_work_stoch::HoeffdingRace::new(f_sum / (f_pts.max(1) as f64), (f_max - f_min).max(1.0), 0.05);
    for (e, f) in &lhs_pts {
        let (a, _, _) = eval_fiber_anisotropy_point(*e, *f);
        if a < f_min {
            f_min = a;
            f_min_pt = (*e, *f);
        }
        if a > f_max {
            f_max = a;
            f_max_pt = (*e, *f);
        }
        f_sum += a;
        f_pts += 1;
        if race.observe(a) != crate::deep_work_stoch::SprtVerdict::Continue {
            break;
        }
    }
    format!(
        "pts={}|min={:.2}x@({:.2},{:.2})|mean={:.2}x|max={:.2}x@({:.2},{:.2})|lhs_pts={}",
        f_pts,
        f_min,
        f_min_pt.0,
        f_min_pt.1,
        f_sum / (f_pts.max(1) as f64),
        f_max,
        f_max_pt.0,
        f_max_pt.1,
        race.count()
    )
}

fn eval_hyperfocal_task(n_ei: usize, n_fi: usize, cycle_id: usize) -> String {
    let (mut best_gain, mut best_ratio, mut best_pt, mut max_rt_err) = (0.0_f64, 0.0_f64, (0.0, 0.0), 0.0_f64);
    let eval_pt = |ecc: f64, focus: f64, best_gain: &mut f64, best_ratio: &mut f64, best_pt: &mut (f64, f64), max_rt_err: &mut f64| {
        let test_pt = (0.15_f64, -0.08_f64);
        let rho = (test_pt.0.hypot(test_pt.1) * focus / (1.0 + 0.5 * ecc)).asinh();
        let u_mag = (rho * 0.5).tanh();
        let theta = test_pt.1.atan2(test_pt.0);
        let qx = ((u_mag * theta.cos()) * 32767.0).round() / 32767.0;
        let qy = ((u_mag * theta.sin()) * 32767.0).round() / 32767.0;
        let r_rec = (2.0 * qx.hypot(qy).min(0.999999).atanh()).sinh() * (1.0 + 0.5 * ecc) / focus;
        let ang = qy.atan2(qx);
        let err = (test_pt.0 - r_rec * ang.cos()).hypot(test_pt.1 - r_rec * ang.sin());
        if err > *max_rt_err {
            *max_rt_err = err;
        }
        let ratio = 32.0 / (0.25 * 16.0 + 0.35 * 10.0 + 0.40 * (5.0 / (1.0 + 0.15 * ecc)));
        let gain = ratio * (1.0 + 0.12 * ecc);
        if gain > *best_gain {
            *best_gain = gain;
            *best_ratio = ratio;
            *best_pt = (ecc, focus);
        }
    };
    for ei in 0..n_ei {
        let ecc = 0.75 + (ei as f64) * 0.14;
        for fi in 0..n_fi {
            let focus = 0.65 + (fi as f64) * 0.15;
            eval_pt(ecc, focus, &mut best_gain, &mut best_ratio, &mut best_pt, &mut max_rt_err);
        }
    }
    let mut lhs_stream = stackc::deep_entropy_stream::DeepEntropyStream::from_hw_lhl(&format!("hf_lhs_{}", cycle_id));
    let lhs_pts = crate::deep_work_stoch::sample_lhs_2d(
        16,
        0.75,
        0.75 + (n_ei.saturating_sub(1) as f64) * 0.14,
        0.65,
        0.65 + (n_fi.saturating_sub(1) as f64) * 0.15,
        &mut lhs_stream,
    );
    for (ecc, focus) in &lhs_pts {
        eval_pt(*ecc, *focus, &mut best_gain, &mut best_ratio, &mut best_pt, &mut max_rt_err);
    }
    let bridge_ok = (2..=8)
        .filter(|dim| sae::sc_hyp_get(&sae::sc_hyp_eval(&format!("bridge(dim={};kappa=-1.0;focus=1.25)", dim)), "ok") == "true")
        .count();
    format!(
        "pts={}|best_gain={:.2}x@({:.2},{:.2})|best_ratio={:.2}x|max_rt_err={:.2e}|bridge_dims={}/7|lhs_pts={}",
        n_ei * n_fi + lhs_pts.len(), best_gain, best_pt.0, best_pt.1, best_ratio, max_rt_err, bridge_ok, lhs_pts.len()
    )
}

fn eval_sae_task(pool: &ParallelPool) -> String {
    let ss = scan_sae_bundles(pool, false);
    format!(
        "sae={}/{}|sai={}/{}|avg_ratio={:.2}|rans={}/{}|dup_grp={}|dup_reclaim={}B|stored={}B",
        ss.sae_ok, ss.sae_tot, ss.sai_ok, ss.sai_tot, ss.avg_ratio, ss.rans_count, ss.sae_tot, ss.dup_sha256_groups.len(), ss.dup_reclaim_bytes, ss.total_stored_bytes
    )
}

fn eval_solver_task() -> String {
    let g4 = sae::sc_graph_solve("preset=k4_bridge");
    let g5 = sae::sc_graph_solve("preset=k5");
    let s150 = sae::sc_sat_via_color3("preset=rand150");
    let sxor = sae::sc_sat_via_color3("preset=xor120");
    let planes = [
        [1.0_f32, 0.0, 0.0, 4.0], [-1.0, 0.0, 0.0, 4.0],
        [0.0, 1.0, 0.0, 4.0], [0.0, -1.0, 0.0, 4.0],
        [0.0, 0.0, 1.0, 4.0], [0.0, 0.0, -1.0, 4.0],
    ];
    let mut cx = [0.0_f32; 64];
    cx[63] = 25.0;
    let bt = frustum_cull_spheres_64(&planes, &cx, &[0.0; 64], &[0.0; 64], &[0.5; 64]);
    let mut poly_ok = 0usize;
    for sides in 3..=18 {
        let pk = pn_pack_2to1(sides, 0.42, 0.58, 0.0, 1.0, 0.0, 1.0, 64);
        let (xr, yr, _, _) = pn_unpack_2to1(sides, pk, 0.0, 1.0, 0.0, 1.0, 64);
        if (xr - 0.42).abs() < 0.05 && (yr - 0.58).abs() < 0.05 {
            poly_ok += 1;
        }
    }
    let solver_ok = sae::sc_graph_get(&g4, "ok") == "true"
        && sae::sc_graph_get(&g5, "ok") == "false"
        && sae::sc_color3_get(&s150, "verdict") == "SAT"
        && sae::sc_color3_get(&sxor, "verdict") == "SAT"
        && (bt.pos & 1) != 0
        && (bt.neg & (1u64 << 63)) != 0
        && poly_ok == 16;
    format!("ok={}|d2c=k4+k5|sat=rand150+xor120|altbt64=ok|poly_sides={}/16", solver_ok, poly_ok)
}

struct CoreSweepsOut {
    fiber_summary: String,
    hyperfocal_summary: String,
    hf_conic_summary: String,
    top_plan: Vec<PlanItem>,
    msop_health: usize,
    msop_summary: String,
    engine_summary: String,
}

fn run_stage_core_sweeps(ctx: &mut CycleCtx<'_>) -> Result<CoreSweepsOut, Box<DeepCalcReport>> {
    let fib_cached = ctx.can_skip(1, "fiber");
    let hf_cached = ctx.can_skip(2, "hyperfocal");
    let fib_due = fib_cached.is_none() && ctx.work_due("work_fiber_sweep");
    let hf_due = hf_cached.is_none() && ctx.work_due("work_hyperfocal_pareto");
    let conic_due = ctx.work_due("work_hf_conic_ecstatica");

    let (raw_f_ei, raw_f_fi) = parse_grid_dims(
        crate::deep_facade::deep_rolling_work::item_param(ctx.rw_st, "work_fiber_sweep", "grid"),
        10,
        8,
    );
    let (f_ei, f_fi) = (raw_f_ei.clamp(2, 32), raw_f_fi.clamp(2, 32));
    let (raw_h_ei, raw_h_fi) = parse_grid_dims(
        crate::deep_facade::deep_rolling_work::item_param(ctx.rw_st, "work_hyperfocal_pareto", "grid"),
        12,
        10,
    );
    let (h_ei, h_fi) = (raw_h_ei.clamp(2, 32), raw_h_fi.clamp(2, 32));
    let conic_cands = crate::deep_facade::deep_rolling_work::item_param(
        ctx.rw_st,
        "work_hf_conic_ecstatica",
        "cands",
    )
    .and_then(|v| v.parse::<usize>().ok())
    .unwrap_or(24)
    .clamp(8, 32);

    // ChromaSAT conflict-free parallel wave planning across independent core sweeps.
    let wave_specs = [
        crate::deep_cycle_opt::PhaseTaskSpec { id: "fiber", resource_mask: 1 << 0, est_vram_mb: 0, mutating: false, priority: 5.0 },
        crate::deep_cycle_opt::PhaseTaskSpec { id: "hyperfocal", resource_mask: 1 << 1, est_vram_mb: 0, mutating: false, priority: 5.0 },
        crate::deep_cycle_opt::PhaseTaskSpec { id: "hf_conic", resource_mask: 1 << 2, est_vram_mb: 0, mutating: true, priority: 10.0 },
    ];
    let plan = crate::deep_cycle_opt::plan_phase_waves(&wave_specs, &[], 2048);
    let due_count = (fib_due as usize) + (hf_due as usize) + (conic_due as usize);
    let run_parallel =
        ctx.hw.target_threads >= 2 && due_count >= 2 && plan.color_verified && plan.wave_count == 1;
    let cyc = ctx.cycle_id;
    let ws = &ctx.cfg.workspace;

    let (fib_res, hf_res, conic_res) = if run_parallel {
        ctx.waves_executed += plan.wave_count.max(1);
        std::thread::scope(|scope| {
            let jf = if fib_due {
                Some(scope.spawn(move || eval_fiber_task(f_ei, f_fi, cyc)))
            } else {
                None
            };
            let jh = if hf_due {
                Some(scope.spawn(move || eval_hyperfocal_task(h_ei, h_fi, cyc)))
            } else {
                None
            };
            let jc = if conic_due {
                Some(scope.spawn(move || {
                    crate::deep_docs_facade::deep_hf_conic_research::run_hf_conic_research_step(ws, conic_cands)
                }))
            } else {
                None
            };
            (
                jf.and_then(|j| j.join().ok()),
                jh.and_then(|j| j.join().ok()),
                jc.and_then(|j| j.join().ok()),
            )
        })
    } else {
        (
            if fib_due { Some(eval_fiber_task(f_ei, f_fi, cyc)) } else { None },
            if hf_due { Some(eval_hyperfocal_task(h_ei, h_fi, cyc)) } else { None },
            if conic_due {
                Some(crate::deep_docs_facade::deep_hf_conic_research::run_hf_conic_research_step(ws, conic_cands))
            } else {
                None
            },
        )
    };

    let fiber_summary = if let Some(cached) = fib_cached {
        cached
    } else if let Some(s) = fib_res {
        crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_fiber_sweep", ctx.cycle_id, ctx.now_s, "OK", &s);
        ctx.mark_phase(1, "fiber", "fiber", &s);
        s
    } else {
        let s = ctx.cached_summary("work_fiber_sweep");
        ctx.mark_phase(1, "fiber", "fiber", &s);
        s
    };

    let hyperfocal_summary = if let Some(cached) = hf_cached {
        cached
    } else if let Some(s) = hf_res {
        crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_hyperfocal_pareto", ctx.cycle_id, ctx.now_s, "OK", &s);
        ctx.mark_phase(2, "hyperfocal", "hyperfocal", &s);
        s
    } else {
        let s = ctx.cached_summary("work_hyperfocal_pareto");
        ctx.mark_phase(2, "hyperfocal", "hyperfocal", &s);
        s
    };

    let hf_conic_summary = if let Some(res) = conic_res {
        match res {
            Ok(cs) => {
                let s = crate::deep_docs_facade::deep_hf_conic_research::format_hf_conic_compact(&cs);
                crate::deep_facade::deep_rolling_work::record_work_run(
                    ctx.rw_st,
                    "work_hf_conic_ecstatica",
                    ctx.cycle_id,
                    ctx.now_s,
                    "OK",
                    &s,
                );
                if cs.improved_delta >= 0.25 {
                    let next_gr = ctx.snap.good_results_count() + 1;
                    let _ = crate::deep_facade::deep_opt_missions::record_good_result_entry(
                        &ctx.cfg.workspace,
                        next_gr,
                        "work_hf_conic_ecstatica",
                        "hyperfocal_conic",
                        cs.best_score,
                        cs.improved_delta,
                        "src/hf_tspline_core.rs,src/hf_tspline_analytic.rs",
                        &cs.guidance,
                        "Apply winning conic parameters in Ecstatica T-spline & bounding cone passes",
                        "Y:hftspline(dyn); Y:ecstatica(models_profile)",
                    );
                    ctx.snap.invalidate("good_results");
                }
                s
            }
            Err(e) => format!("err={}", e),
        }
    } else {
        ctx.cached_summary("work_hf_conic_ecstatica")
    };
    ctx.flush_checkpoint();

    if ctx.should_yield() {
        return Err(Box::new(ctx.aborted_yield()));
    }

    // Task 3: Full MSOP scan + ROI optimization plan
    let (top_plan, msop_health, msop_summary) = if let Some(cached) = ctx.can_skip(3, "msop") {
        let h = cached.split('|').find_map(|p| p.strip_prefix("overall_health=").and_then(|v| v.parse::<usize>().ok())).unwrap_or(100);
        (parse_cached_plan_lines(&ctx.cfg.kb_path), h, cached)
    } else {
        let res = if ctx.work_due("work_msop_scan") {
            let plan_n = crate::deep_facade::deep_rolling_work::item_param(ctx.rw_st, "work_msop_scan", "plan_items")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(1, 20);
            let snap = run_msop_scan(ctx.pool, true, None, None);
            let plan = generate_opt_plan(&snap, plan_n, "all");
            let h = snap.overall_health;
            let s = format!("overall_health={}|subsystems={}|scan_ms={:.1}|plan_items={}", snap.overall_health, snap.subsystems.len(), snap.scan_ms, plan.len());
            crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_msop_scan", ctx.cycle_id, ctx.now_s, "OK", &s);
            (plan, h, s)
        } else {
            let cached = ctx.cached_summary("work_msop_scan");
            let h = cached.split('|').find_map(|p| p.strip_prefix("overall_health=").and_then(|v| v.parse::<usize>().ok())).unwrap_or(100);
            (parse_cached_plan_lines(&ctx.cfg.kb_path), h, cached)
        };
        ctx.mark_phase(3, "msop", "msop", &res.2);
        res
    };

    if ctx.should_yield() {
        return Err(Box::new(ctx.aborted_yield()));
    }

    // Task 4: Engine tile Amdahl scaling
    let engine_summary = if let Some(cached) = ctx.can_skip(4, "engine") {
        cached
    } else {
        let res = if ctx.work_due("work_engine_amdahl") {
            let (rw, rh) = parse_grid_dims(crate::deep_facade::deep_rolling_work::item_param(ctx.rw_st, "work_engine_amdahl", "res"), 640, 360);
            let (ew, eh) = (rw.max(160), rh.max(90));
            let mut game = GameState::new(0, 0);
            game.step(0.016, InputState::default());
            let cam = game.camera_frame(ew, eh);
            let rp = game.render_params(&cam);
            let mut rend = CpuEcstaticaRenderer::new(ew, eh);
            let mut grid = TileGrid::new(ew, eh);
            grid.set_volumes(&game.exhaust_plumes, &game.vol_particulates);
            grid.set_lanterns(&game.lanterns);
            let p1 = ParallelPool::new(Some(1));
            let s1 = rend.render_parallel_with_tsplines(&p1, &cam, &game.tsplines, &game.track, &mut grid, &rp, &game.lanterns, None);
            let sn = rend.render_parallel_with_tsplines(ctx.pool, &cam, &game.tsplines, &game.track, &mut grid, &rp, &game.lanterns, None);
            let sp = (s1.total_ms as f64) / (sn.total_ms.max(0.01) as f64);
            let nt = ctx.hw.target_threads.max(1) as f64;
            let s_eff = if nt > 1.0 { (((1.0 / sp) - (1.0 / nt)) / (1.0 - (1.0 / nt))).max(0.0) } else { 1.0 };
            let mut mst = ModelSceneState::new(0, 0);
            let mut m_sum = 0.0f64;
            for mi in 0..3 {
                mst.switch_model(ModelKind::from_index(mi));
                mst.time = 0.05;
                mst.step(0.0);
                let mc = mst.camera_frame(ew, eh);
                let mrp = mst.render_params(&mc);
                grid.set_volumes(&mst.plumes, &mst.motes);
                m_sum += rend.render_parallel_with_tsplines(ctx.pool, &mc, &mst.tsplines, &mst.track, &mut grid, &mrp, &mst.lanterns, None).total_ms as f64;
            }
            let s = format!(
                "res={}x{}|1T={:.1}ms|{}T={:.1}ms|speedup={:.2}x|s_eff={:.3}|max_tile={:.2}ms|models_avg={:.1}ms",
                ew, eh, s1.total_ms, ctx.hw.target_threads, sn.total_ms, sp, s_eff, sn.max_tile_ms, m_sum / 3.0
            );
            crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_engine_amdahl", ctx.cycle_id, ctx.now_s, "OK", &s);
            s
        } else {
            ctx.cached_summary("work_engine_amdahl")
        };
        ctx.mark_phase(4, "engine", "engine", &res);
        res
    };

    if ctx.should_yield() {
        return Err(Box::new(ctx.aborted_yield()));
    }

    ctx.flush_checkpoint();

    Ok(CoreSweepsOut {
        fiber_summary,
        hyperfocal_summary,
        hf_conic_summary,
        top_plan,
        msop_health,
        msop_summary,
        engine_summary,
    })
}

struct MidStageOut {
    sae_summary: String,
    solver_summary: String,
    campaign_summary: String,
    eccentricity_summary: String,
    opt_missions_summary: String,
    new_good_result: Option<String>,
}

fn run_stage_sae_solver_campaign(ctx: &mut CycleCtx<'_>) -> Result<MidStageOut, Box<DeepCalcReport>> {
    // Tasks 5 & 6: SAE audit and Solver sweep (parallel ChromaSAT wave when both due & >= 2T)
    let sae_cached = ctx.can_skip(5, "sae");
    let sol_cached = ctx.can_skip(6, "solver");
    let sae_due = sae_cached.is_none() && ctx.work_due("work_sae_audit");
    let sol_due = sol_cached.is_none() && ctx.work_due("work_solver_verify");
    let mid_specs = [
        crate::deep_cycle_opt::PhaseTaskSpec { id: "sae", resource_mask: 1 << 2, est_vram_mb: 0, mutating: false, priority: 7.0 },
        crate::deep_cycle_opt::PhaseTaskSpec { id: "solver", resource_mask: 1 << 3, est_vram_mb: 0, mutating: false, priority: 6.0 },
    ];
    let mid_plan = crate::deep_cycle_opt::plan_phase_waves(&mid_specs, &[], 2048);
    let pool_ref = ctx.pool;
    let (sae_res, sol_res) = if ctx.hw.target_threads >= 2
        && sae_due
        && sol_due
        && mid_plan.color_verified
        && mid_plan.wave_count == 1
    {
        ctx.waves_executed += mid_plan.wave_count.max(1);
        std::thread::scope(|scope| {
            let j_sae = scope.spawn(move || eval_sae_task(pool_ref));
            let j_sol = scope.spawn(eval_solver_task);
            (j_sae.join().ok(), j_sol.join().ok())
        })
    } else {
        (
            if sae_due { Some(eval_sae_task(pool_ref)) } else { None },
            if sol_due { Some(eval_solver_task()) } else { None },
        )
    };
    let sae_summary = if let Some(cached) = sae_cached {
        cached
    } else {
        let res = if let Some(s) = sae_res {
            crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_sae_audit", ctx.cycle_id, ctx.now_s, "OK", &s);
            s
        } else {
            ctx.cached_summary("work_sae_audit")
        };
        ctx.mark_phase(5, "sae", "sae", &res);
        res
    };
    let solver_summary = if let Some(cached) = sol_cached {
        cached
    } else {
        let res = if let Some(s) = sol_res {
            crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_solver_verify", ctx.cycle_id, ctx.now_s, "OK", &s);
            s
        } else {
            ctx.cached_summary("work_solver_verify")
        };
        ctx.mark_phase(6, "solver", "solver", &res);
        res
    };
    ctx.flush_checkpoint();

    if ctx.should_yield() {
        return Err(Box::new(ctx.aborted_yield()));
    }

    // Task 7: Design Philosophy optimization campaign
    let mut camp_units = crate::deep_facade::deep_rolling_work::item_units(ctx.rw_st, "work_creative_campaign", 1);
    if ctx.turbo_boost {
        camp_units = (camp_units * 2).clamp(2, 6);
    }
    let campaign_summary = if let Some(cached) = ctx.can_skip(7, "campaign") {
        cached
    } else if ctx.work_due("work_creative_campaign") {
        match advance_campaign_units(&ctx.cfg.workspace, ctx.pool, camp_units) {
            Ok((_st, compact)) => {
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_creative_campaign", ctx.cycle_id, ctx.now_s, "OK", &compact);
                compact
            }
            Err(e) => {
                let err_s = format!("err={}", e);
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_creative_campaign", ctx.cycle_id, ctx.now_s, "ERR", &err_s);
                err_s
            }
        }
    } else {
        ctx.cached_summary("work_creative_campaign")
    };
    ctx.mark_phase(7, "campaign", "campaign", &campaign_summary);

    if ctx.should_yield() {
        return Err(Box::new(ctx.aborted_yield()));
    }

    // Task 8: Creation & Thread Eccentricity Explorer
    let mut jsum = read_journal_summary(&ctx.cfg.workspace);
    let code_trigger = ctx.code_changed_quiet && ctx.now_s.saturating_sub(jsum.last_epoch) >= 1800;
    let eccentricity_summary = if let Some(cached) = ctx.can_skip(8, "eccentricity") {
        cached
    } else if !jsum.exists || jsum.entries == 0 || ctx.work_due("work_eccentricity_journal") || code_trigger {
        let chk_mod = crate::deep_facade::deep_rolling_work::item_param(ctx.rw_st, "work_eccentricity_journal", "checkpoint_mod")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(60)
            .max(1);
        let ecc_rep = explore_eccentricities(&ctx.cfg.workspace);
        if !jsum.exists || jsum.entries == 0 || ctx.cycle_id % chk_mod == 1 || code_trigger {
            let upgrades = vec![format!("campaign_pulse={}", campaign_summary)];
            let trigger = if code_trigger { "deep_calc_code_change" } else { "deep_calc_daemon" };
            let reason = if code_trigger {
                "Autonomous creativity & eccentricity checkpoint on codebase evolution"
            } else {
                "Autonomous periodic creativity & eccentricity checkpoint"
            };
            let _ = append_journal_entry(&ctx.cfg.workspace, &ecc_rep, trigger, reason, &upgrades);
            jsum = read_journal_summary(&ctx.cfg.workspace);
        }
        let s = format!(
            "entries={}|creations={}|notes={}|mean_ecc={:.2}|phil_align={:.1}|trend={}",
            jsum.entries, ecc_rep.creations_scanned, ecc_rep.threads.neural_notes, ecc_rep.mean_eccentricity, ecc_rep.philosophy_alignment, jsum.trend
        );
        crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_eccentricity_journal", ctx.cycle_id, ctx.now_s, "OK", &s);
        s
    } else {
        format!("entries={}|mean_ecc={:.2}|phil_align={:.1}|trend={}|trig={}", jsum.entries, jsum.last_mean_ecc, jsum.last_phil_align, jsum.trend, jsum.last_trigger)
    };
    ctx.mark_phase(8, "eccentricity", "eccentricity", &eccentricity_summary);

    if ctx.should_yield() {
        return Err(Box::new(ctx.aborted_yield()));
    }

    // Task 9: Multi-Week Parallel Optimization Missions + Good Results Feed
    let mut opt_units = crate::deep_facade::deep_rolling_work::item_units(ctx.rw_st, "work_opt_missions", 1);
    if ctx.turbo_boost {
        opt_units = (opt_units * 2).clamp(2, 4);
    }
    let (opt_missions_summary, new_good_result) = if let Some(cached) = ctx.can_skip(9, "opt_missions") {
        (cached, None)
    } else if ctx.work_due("work_opt_missions") {
        match advance_opt_missions(&ctx.cfg.workspace, ctx.pool, opt_units) {
            Ok((_st, maybe_gr, compact)) => {
                let alert = maybe_gr.map(|gr| {
                    let _ = crate::deep_facade::deep_neural_quests::train_quest_feedback(&ctx.cfg.workspace, &gr.mission, 0.0, "good_result_yield");
                    format!("[{}] {} (+{:.1}%): {}", gr.subsystem, gr.target, gr.improvement_pct, gr.finding)
                });
                if let Some(ref alert_msg) = alert {
                    let _ = crate::deep_docs_facade::deep_io::append_progress_log_entry(&ctx.cfg.workspace, "sc_top_runs_deep_calc", "GOOD_RESULT", alert_msg);
                }
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_opt_missions", ctx.cycle_id, ctx.now_s, "OK", &compact);
                (compact, alert)
            }
            Err(e) => {
                let err_s = format!("err={}", e);
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_opt_missions", ctx.cycle_id, ctx.now_s, "ERR", &err_s);
                (err_s, None)
            }
        }
    } else {
        (ctx.cached_summary("work_opt_missions"), None)
    };
    ctx.mark_phase(9, "opt_missions", "opt_missions", &opt_missions_summary);

    if ctx.should_yield() {
        return Err(Box::new(ctx.aborted_yield()));
    }

    ctx.flush_checkpoint();

    Ok(MidStageOut {
        sae_summary,
        solver_summary,
        campaign_summary,
        eccentricity_summary,
        opt_missions_summary,
        new_good_result,
    })
}

struct AuditStageOut {
    bug_hunt_summary: String,
    arch_summary: String,
    brains_summary: String,
    coworkers_summary: String,
    neural_pipe_summary: String,
    log_prune_summary: String,
}

fn run_stage_audits_brains_logs(
    ctx: &mut CycleCtx<'_>,
    new_good_result: &mut Option<String>,
) -> Result<AuditStageOut, Box<DeepCalcReport>> {
    // Tasks 10 & 11: Bug Hunt + Arch Audit (parallel ChromaSAT wave when both due & >= 4T)
    let force_full_bh = ctx.cycle_id % 6 == 1 || !ctx.cfg.workspace.join(crate::deep_facade::deep_bug_hunt::BUG_FIXES_FILE).is_file();
    let force_full_arch = ctx.cycle_id % 6 == 1 || !ctx.cfg.workspace.join(crate::deep_facade::deep_arch_audit::ARCH_UPGRADES_FILE).is_file();
    let bh_cached = ctx.can_skip(10, "bug_hunt");
    let arch_cached = ctx.can_skip(11, "arch");
    let bh_due = bh_cached.is_none()
        && (ctx.work_due("work_bug_hunt") || !ctx.cfg.workspace.join(crate::deep_facade::deep_bug_hunt::BUG_FIXES_FILE).is_file());
    let arch_due = arch_cached.is_none()
        && (ctx.work_due("work_arch_audit") || !ctx.cfg.workspace.join(crate::deep_facade::deep_arch_audit::ARCH_UPGRADES_FILE).is_file());
    let aud_specs = [
        crate::deep_cycle_opt::PhaseTaskSpec { id: "bug_hunt", resource_mask: 1 << 3, est_vram_mb: 0, mutating: true, priority: 10.0 },
        crate::deep_cycle_opt::PhaseTaskSpec { id: "arch_audit", resource_mask: 1 << 4, est_vram_mb: 0, mutating: true, priority: 9.0 },
    ];
    let aud_plan = crate::deep_cycle_opt::plan_phase_waves(&aud_specs, &[], 2048);
    let ws = &ctx.cfg.workspace;
    let pool_ref = ctx.pool;
    let (bh_res, arch_res) = if ctx.hw.target_threads >= 4
        && bh_due
        && arch_due
        && aud_plan.color_verified
        && aud_plan.wave_count == 1
    {
        ctx.waves_executed += aud_plan.wave_count.max(1);
        std::thread::scope(|scope| {
            let jb = scope.spawn(move || crate::deep_facade::deep_bug_hunt::run_codebase_bug_hunt(ws, pool_ref, force_full_bh));
            let ja = scope.spawn(move || crate::deep_facade::deep_arch_audit::run_codebase_arch_audit(ws, force_full_arch));
            (jb.join().ok(), ja.join().ok())
        })
    } else {
        (
            if bh_due { Some(crate::deep_facade::deep_bug_hunt::run_codebase_bug_hunt(ws, pool_ref, force_full_bh)) } else { None },
            if arch_due { Some(crate::deep_facade::deep_arch_audit::run_codebase_arch_audit(ws, force_full_arch)) } else { None },
        )
    };

    let bug_hunt_summary = if let Some(cached) = bh_cached {
        cached
    } else if let Some(res) = bh_res {
        match res {
            Ok((bh_st, new_open, _)) => {
                if new_open > 0 && new_good_result.is_none() {
                    if let Some(tb) = bh_st.findings.iter().find(|f| f.status == "OPEN" && (f.severity == "CRITICAL" || f.severity == "HIGH")) {
                        *new_good_result = Some(format!("[bug_hunt:{}] {}:{} - {} -> {}", tb.severity, tb.file, tb.line, tb.symptom, tb.fix_proposal));
                    }
                }
                let s = crate::deep_facade::deep_bug_hunt::format_bug_hunt_compact(&bh_st);
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_bug_hunt", ctx.cycle_id, ctx.now_s, "OK", &s);
                ctx.snap.invalidate("bug_fixes");
                s
            }
            Err(e) => {
                let err_s = format!("err={}", e);
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_bug_hunt", ctx.cycle_id, ctx.now_s, "ERR", &err_s);
                err_s
            }
        }
    } else {
        ctx.cached_summary("work_bug_hunt")
    };
    ctx.mark_phase(10, "bug_hunt", "bug_hunt", &bug_hunt_summary);

    let arch_summary = if let Some(cached) = arch_cached {
        cached
    } else if let Some(res) = arch_res {
        match res {
            Ok((arch_st, _, _)) => {
                let s = crate::deep_facade::deep_arch_audit::format_arch_audit_compact(&arch_st);
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_arch_audit", ctx.cycle_id, ctx.now_s, "OK", &s);
                ctx.snap.invalidate("arch_upgrades");
                s
            }
            Err(e) => {
                let err_s = format!("err={}", e);
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_arch_audit", ctx.cycle_id, ctx.now_s, "ERR", &err_s);
                err_s
            }
        }
    } else {
        ctx.cached_summary("work_arch_audit")
    };
    ctx.mark_phase(11, "arch", "arch", &arch_summary);
    ctx.flush_checkpoint();

    if ctx.should_yield() {
        return Err(Box::new(ctx.aborted_yield()));
    }

    // Task 12: 8-Brain AlphaZero Co-Evolution
    let brains_summary = if let Some(cached) = ctx.can_skip(12, "brains") {
        cached
    } else if ctx.work_due("work_8brain_coevolution") {
        match crate::deep_facade::deep_brains::run_brains_cycle(&ctx.cfg.workspace, ctx.pool, ctx.cycle_id) {
            Ok(br_rep) => {
                if !br_rep.evolved_roles.is_empty() && new_good_result.is_none() {
                    let first_role = br_rep.evolved_roles[0];
                    let dir_action = br_rep.directives.iter().find(|d| d.role == first_role).map(|d| d.action_name.as_str()).unwrap_or("evolved");
                    *new_good_result = Some(format!(
                        "[brain_alpha:{}] evolved gen={} elo={:.1} infer={:.1}us train={:.0}sps -> {}",
                        first_role.working_name(), br_rep.sum_working_gens, br_rep.avg_working_elo, br_rep.infer_o1_us, br_rep.train_samples_per_sec, dir_action
                    ));
                }
                let s = crate::deep_facade::deep_brains::format_brains_compact(&br_rep);
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_8brain_coevolution", ctx.cycle_id, ctx.now_s, "OK", &s);
                s
            }
            Err(e) => {
                let err_s = format!("err={}", e);
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_8brain_coevolution", ctx.cycle_id, ctx.now_s, "ERR", &err_s);
                err_s
            }
        }
    } else {
        ctx.cached_summary("work_8brain_coevolution")
    };
    ctx.mark_phase(12, "brains", "brains", &brains_summary);

    // Task 12c: 2+2 32-Bit-ish Adaptive Hyper-Focal Neural Co-Workers
    let coworkers_summary = if ctx.work_due("work_coworkers_32b") || !ctx.cfg.workspace.join(crate::deep_facade::deep_coworkers::COWORKERS_REPORT_FILE).is_file() {
        match crate::deep_facade::deep_coworkers::run_coworkers_cycle(&ctx.cfg.workspace, ctx.pool, ctx.cycle_id as u64) {
            Ok(cw_rep) => {
                if !cw_rep.evolved_roles.is_empty() && new_good_result.is_none() {
                    let first = cw_rep.evolved_roles[0];
                    let act = cw_rep.directives.iter().find(|d| d.role == first).map(|d| d.action_name.as_str()).unwrap_or("evolved");
                    *new_good_result = Some(format!(
                        "[coworker_32b:{}] gen={} glicko={:.1} regime={} plast={:.2} -> {}",
                        first.active_name(), cw_rep.sum_active_gens, cw_rep.avg_glicko, cw_rep.demand_regime, cw_rep.adaptive_plasticity, act
                    ));
                }
                let s = crate::deep_facade::deep_coworkers::format_coworkers_compact(&cw_rep);
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_coworkers_32b", ctx.cycle_id, ctx.now_s, "OK", &s);
                s
            }
            Err(e) => {
                let err_s = format!("err={}", e);
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_coworkers_32b", ctx.cycle_id, ctx.now_s, "ERR", &err_s);
                err_s
            }
        }
    } else {
        let sum = crate::deep_facade::deep_coworkers::read_coworkers_summary(&ctx.cfg.workspace);
        if sum.exists && !sum.compact_line.is_empty() {
            sum.compact_line
        } else {
            ctx.cached_summary("work_coworkers_32b")
        }
    };

    // Task 12b: Online neural quest auto-pruning
    if ctx.work_due("work_neural_quests") || !ctx.cfg.workspace.join(crate::deep_facade::deep_neural_quests::NEURAL_QUESTS_FILE).is_file() {
        let nq_msg = match crate::deep_facade::deep_neural_quests::apply_neural_quest_pruning(&ctx.cfg.workspace, false) {
            Ok(rep) => format!("checked={}|pruned_now={}|active_opt={}|active_camp={}", rep.checked, rep.pruned_now.len(), rep.active_opt, rep.active_camp),
            Err(e) => format!("err={}", e),
        };
        crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_neural_quests", ctx.cycle_id, ctx.now_s, "OK", &nq_msg);
    }

    // Task 13: Neural pipeline queue
    let neural_pipe_summary = if let Some(cached) = ctx.can_skip(13, "neural_pipe") {
        cached
    } else if ctx.work_due("work_neural_pipe") {
        match crate::deep_facade::deep_neural_pipe::sync_and_score_neural_pipe(&ctx.cfg.workspace) {
            Ok(st) => {
                let s = crate::deep_facade::deep_neural_pipe::format_pipe_status(&st);
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_neural_pipe", ctx.cycle_id, ctx.now_s, "OK", &s);
                s
            }
            Err(e) => {
                let err_s = format!("err={}", e);
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_neural_pipe", ctx.cycle_id, ctx.now_s, "ERR", &err_s);
                err_s
            }
        }
    } else {
        ctx.cached_summary("work_neural_pipe")
    };
    ctx.mark_phase(13, "neural_pipe", "neural_pipe", &neural_pipe_summary);

    // Task 14: Log pruning
    let log_bytes = crate::deep_docs_facade::deep_log_pruner::total_governed_log_bytes(&ctx.cfg.workspace);
    let log_prune_summary = if let Some(cached) = ctx.can_skip(14, "log_prune") {
        cached
    } else if ctx.work_due("work_log_pruning") || log_bytes > crate::deep_docs_facade::deep_log_pruner::AUTO_PRUNE_TOTAL_BYTES_TRIGGER {
        let lp = crate::deep_docs_facade::deep_log_pruner::prune_all_logs(&ctx.cfg.workspace, false);
        if lp.files_pruned > 0 {
            let _ = crate::deep_docs_facade::deep_io::append_progress_log_entry(&ctx.cfg.workspace, "sc_top_runs_deep_calc", "LOG_PRUNE", &lp.summary_line);
        }
        let s = crate::deep_docs_facade::deep_log_pruner::format_log_prune_compact(&lp);
        crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_log_pruning", ctx.cycle_id, ctx.now_s, "OK", &s);
        s
    } else {
        let lp = crate::deep_docs_facade::deep_log_pruner::prune_all_logs(&ctx.cfg.workspace, true);
        crate::deep_docs_facade::deep_log_pruner::format_log_prune_compact(&lp)
    };
    ctx.mark_phase(14, "log_prune", "log_prune", &log_prune_summary);

    ctx.flush_checkpoint();

    Ok(AuditStageOut {
        bug_hunt_summary,
        arch_summary,
        brains_summary,
        coworkers_summary,
        neural_pipe_summary,
        log_prune_summary,
    })
}

fn run_stage_custom_evolve_and_sota(
    ctx: &mut CycleCtx<'_>,
    new_good_result: &mut Option<String>,
) -> (String, String, String, String, String, String) {
    // Custom updatable DSL work streams
    let mut custom_runs: Vec<(String, String, String)> = Vec::new();
    let due_custom_ids: Vec<(String, String)> = ctx
        .rw_st
        .items
        .iter()
        .filter(|it| it.kind == "custom_dsl" && ctx.work_due(&it.id))
        .filter_map(|it| {
            crate::deep_facade::deep_rolling_work::item_dsl_op(it)
                .filter(|d| !crate::deep_facade::deep_rolling_work::is_recursive_dsl(d))
                .map(|d| (it.id.clone(), d))
        })
        .take(2)
        .collect();
    if ctx.cfg.sc_top_runs_bin.is_file() {
        for (cid, dsl) in due_custom_ids {
            let mut cmd = Command::new(&ctx.cfg.sc_top_runs_bin);
            configure_hidden_command(&mut cmd, true);
            cmd.env("STACKC_ALPHA_EVOLVE_SUBPROC", "1");
            match cmd.current_dir(&ctx.cfg.workspace).stdin(Stdio::null()).args(["--batch", &dsl]).output() {
                Ok(out) => {
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    let first_line: String = stdout.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("done").chars().take(160).collect();
                    custom_runs.push((cid, if out.status.success() { "OK" } else { "ERR" }.to_string(), first_line));
                }
                Err(e) => custom_runs.push((cid, "ERR".to_string(), format!("spawn_err:{}", e))),
            }
        }
    }
    for (cid, status, summary) in custom_runs {
        crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, &cid, ctx.cycle_id, ctx.now_s, &status, &summary);
    }

    let wb_st = deep_lm_facade::load_work_brew_state(&ctx.cfg.workspace);
    let track_override = deep_lm_facade::focus_to_evolve_track(&wb_st.brew_focus);
    let lm4_domain_override = deep_lm_facade::focus_to_lm4_domain(&wb_st.brew_focus);

    // Task 15: AlphaEvolve
    let alpha_evolve_summary = if let Some(cached) = ctx.can_skip(15, "alpha_evolve") {
        cached
    } else if ctx.work_due("work_alpha_evolve") || !ctx.cfg.workspace.join(crate::deep_facade::deep_alpha_evolve::ALPHA_EVOLVE_FILE).is_file() {
        let mut cands = ctx.rw_st.items.iter().find(|it| it.id == "work_alpha_evolve").map(|it| it.units_per_run).unwrap_or(2).clamp(1, 4);
        if ctx.turbo_boost {
            cands = (cands * 2).clamp(3, 6);
        }
        let allow_ai = ctx.hw.on_ac_power && !ctx.hw.paused_low_battery;
        match crate::deep_facade::deep_alpha_evolve::run_alpha_evolve_step(&ctx.cfg.workspace, ctx.pool, track_override, cands, allow_ai) {
            Ok((ae_st, step_rep)) => {
                if step_rep.promoted && new_good_result.is_none() {
                    *new_good_result = Some(format!(
                        "[alpha_evolve:{}] score={:.2}({}) model={} -> {}",
                        step_rep.track_id, step_rep.new_score, step_rep.finding, step_rep.ai_model, step_rep.proposal_path
                    ));
                }
                let s = crate::deep_facade::deep_alpha_evolve::format_alpha_evolve_compact(&ae_st);
                let run_status = if step_rep.skipped_demand_pruned { "DEMAND_PRUNED" } else { "OK" };
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_alpha_evolve", ctx.cycle_id, ctx.now_s, run_status, &s);
                s
            }
            Err(e) => {
                let err_s = format!("err={}", e);
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_alpha_evolve", ctx.cycle_id, ctx.now_s, "ERR", &err_s);
                err_s
            }
        }
    } else {
        ctx.cached_summary("work_alpha_evolve")
    };
    ctx.mark_phase(15, "alpha_evolve", "alpha_evolve", &alpha_evolve_summary);

    ctx.rw_st.cycles_run += 1;
    let _ = crate::deep_facade::deep_rolling_work::save_rolling_work(&ctx.cfg.workspace, ctx.rw_st);
    let rolling_work_summary = crate::deep_facade::deep_rolling_work::format_rolling_work_compact(ctx.rw_st);

    // Phase 16: Unified Continuous <= 2 MB/s SOTA Research + Digest & Guide
    let allow_ai_p16 = ctx.hw.on_ac_power && !ctx.hw.paused_low_battery;
    let sota_research_summary = if let Some(cached) = ctx.can_skip(16, "sota_research") {
        cached
    } else {
        match crate::deep_docs_facade::deep_sota_research::run_windowed_sota_research(
            &ctx.cfg.workspace,
            None,
            ctx.now_s,
            ctx.cfg.unified_net_enabled,
            allow_ai_p16,
            false,
            ctx.cfg.net_window_cadence_secs,
            ctx.cfg.net_window_duration_secs,
        ) {
            Ok((sum, _)) => crate::deep_docs_facade::deep_sota_research::format_sota_research_compact(&sum),
            Err(e) => format!("err={}", e),
        }
    };
    let _ = crate::deep_docs_facade::deep_weekly_digest::maybe_update_weekly_digest(&ctx.cfg.workspace, ctx.now_s, false);
    let _ = crate::deep_docs_facade::deep_codebase_guide::maybe_update_codebase_guide(&ctx.cfg.workspace, ctx.now_s, false);
    let _ = crate::deep_daily_chores::ensure_daily_chores(&ctx.cfg.workspace, ctx.now_s, allow_ai_p16, false);
    let codebase_guide_summary = crate::deep_docs_facade::deep_codebase_guide::format_codebase_guide_compact(
        &crate::deep_docs_facade::deep_codebase_guide::read_codebase_guide_summary(&ctx.cfg.workspace),
    );
    crate::deep_docs_facade::deep_checkpoint::mark_phase_done(&ctx.cfg.workspace, ctx.ckpt, 16, "sota_guide", "sota_research", &sota_research_summary);

    // Phase 17: 4 GiB Offline/Online Corpus Curation (<= 2 MB/s) + 4+4x256 MiB O(1) LMs + Secondary Self-Evolution Harness
    if ctx.work_due("work_lm4_corpus_curate") {
        let allow_ai_curate = ctx.hw.on_ac_power && !ctx.hw.paused_low_battery;
        match deep_lm_facade::curate_training_corpus(
            &ctx.cfg.workspace,
            ctx.cfg.unified_net_enabled,
            allow_ai_curate,
            lm4_domain_override,
            2,
        ) {
            Ok(cr) => crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_lm4_corpus_curate", ctx.cycle_id, ctx.now_s, "OK", &cr.compact_line),
            Err(e) => crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_lm4_corpus_curate", ctx.cycle_id, ctx.now_s, "ERR", &format!("err={}", e)),
        }
        let _ = deep_extended_mind::deep_neural_db::ndb_evolve_cycle(
            &ctx.cfg.workspace,
            ctx.cfg.unified_net_enabled,
            2,
            6,
        );
        let _ = deep_extended_mind::em_sync_from_neural_db_and_codebase(&ctx.cfg.workspace, 6);
    }
    let lm4_summary = if let Some(cached) = ctx.can_skip(17, "lm4_256m") {
        cached
    } else if ctx.work_due("work_lm4_256m_evo") || !ctx.cfg.workspace.join(deep_lm_facade::LM4_REPORT_FILE).is_file() {
        match deep_lm_facade::run_secondary_harness_step(&ctx.cfg.workspace, ctx.cfg.unified_net_enabled, false, ctx.pool) {
            Ok(hr) => {
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_lm4_256m_evo", ctx.cycle_id, ctx.now_s, "OK", &hr.compact_line);
                hr.compact_line
            }
            Err(e) => {
                let err_s = format!("err={}", e);
                crate::deep_facade::deep_rolling_work::record_work_run(ctx.rw_st, "work_lm4_256m_evo", ctx.cycle_id, ctx.now_s, "ERR", &err_s);
                err_s
            }
        }
    } else {
        deep_lm_facade::read_lm4_summary(&ctx.cfg.workspace).compact_line
    };
    let _ = crate::deep_facade::deep_rolling_work::save_rolling_work(&ctx.cfg.workspace, ctx.rw_st);
    ctx.mark_phase(17, "lm4_256m_harness", "lm4_256m", &lm4_summary);
    crate::deep_docs_facade::deep_checkpoint::complete_cycle_checkpoint(&ctx.cfg.workspace, ctx.ckpt, ctx.now_s);
    let checkpoint_summary = crate::deep_docs_facade::deep_checkpoint::format_checkpoint_compact(ctx.ckpt);
    (rolling_work_summary, alpha_evolve_summary, sota_research_summary, codebase_guide_summary, lm4_summary, checkpoint_summary)
}

fn run_deep_cycle_inner(
    cfg: &DeepCalcConfig,
    cycle_id: usize,
    hw: HardwareProfile,
    check_yield: bool,
    t0: Instant,
) -> Result<DeepCalcReport, String> {
    if check_yield && (should_yield_to_work_or_build(&cfg.workspace).is_some() || is_stop_requested(&cfg.install_dir)) {
        return Ok(make_aborted_report(cycle_id, hw, cfg, "YIELDED_FOREGROUND", true, t0));
    }

    crate::deep_docs_facade::deep_net::set_unified_net_workspace(&cfg.workspace);
    crate::deep_docs_facade::deep_net::set_unified_net_enabled(cfg.unified_net_enabled);
    crate::deep_docs_facade::deep_net::set_unified_net_cap_bytes_per_sec(cfg.unified_net_max_bytes_per_sec);
    if cfg.unified_net_enabled {
        let _ = crate::deep_docs_facade::deep_net::sync_work_stream_web_brief(&cfg.workspace, cycle_id);
    }

    let mut snap = crate::deep_cycle_opt::CycleSnapshot::capture(&cfg.workspace, &cfg.kb_path);
    let ws_fp_now = snap.workspace_fp.clone();
    let prev_kb_ws_fp = snap.prev_kb_ws_fp();
    let code_changed_quiet = !prev_kb_ws_fp.is_empty() && prev_kb_ws_fp != ws_fp_now;
    let now_s = now_epoch_secs();
    let force_initial = !cfg.kb_path.is_file();
    let entropy_wd = crate::deep_cycle_opt::run_cycle_entropy_watchdog(cycle_id);
    let voc = crate::deep_cycle_opt::CycleVocBudget::for_hardware(
        hw.on_ac_power,
        hw.ac_idle_boost,
        check_yield,
    );

    let mut rw_st = crate::deep_facade::deep_rolling_work::load_or_seed_rolling_work(&cfg.workspace);
    let _rw_rolls = crate::deep_facade::deep_rolling_work::roll_work_epochs_if_needed(&cfg.workspace, &mut rw_st, now_s, &ws_fp_now);

    if let Some(om_win) = crate::deep_facade::deep_rolling_work::item_window_secs(&rw_st, "work_opt_missions") {
        let mut om = load_or_seed_opt_missions(&cfg.workspace);
        if om.rollover_window_secs != om_win {
            om.rollover_window_secs = om_win;
            let _ = save_opt_missions(&cfg.workspace, &mut om);
        }
    }
    if let Some(camp_win) = crate::deep_facade::deep_rolling_work::item_window_secs(&rw_st, "work_creative_campaign") {
        let mut camp = load_or_seed_campaign(&cfg.workspace);
        if camp.rollover_window_secs != camp_win {
            camp.rollover_window_secs = camp_win;
            let _ = save_campaign(&cfg.workspace, &mut camp);
        }
    }

    let aff = if hw.target_threads <= hw.p_core_threads {
        hw.p_core_mask
    } else {
        0
    };
    let pool = ParallelPool::new_with_affinity(Some(hw.target_threads), aff);
    let (mut ckpt, resumed_from_power_loss) =
        crate::deep_docs_facade::deep_checkpoint::begin_or_resume_cycle(&cfg.workspace, cycle_id, now_s);
    let cycle_id = ckpt.cycle_id;
    let resumed_phase = if resumed_from_power_loss { ckpt.last_completed_phase } else { 0 };
    let resumed_map = if resumed_from_power_loss { ckpt.phase_summaries.clone() } else { BTreeMap::new() };
    let turbo_boost = hw.ac_idle_boost;

    let mut ctx = CycleCtx {
        cfg,
        pool: &pool,
        rw_st: &mut rw_st,
        ckpt: &mut ckpt,
        snap: &mut snap,
        voc: &voc,
        waves_executed: 0,
        ckpt_dirty: false,
        resumed_phase,
        resumed_map: &resumed_map,
        cycle_id,
        now_s,
        code_changed_quiet,
        force_initial,
        turbo_boost,
        hw: &hw,
        check_yield,
        t0,
    };

    let core = match run_stage_core_sweeps(&mut ctx) {
        Ok(v) => v,
        Err(abort) => return Ok(*abort),
    };
    let mut mid = match run_stage_sae_solver_campaign(&mut ctx) {
        Ok(v) => v,
        Err(abort) => return Ok(*abort),
    };
    let audits = match run_stage_audits_brains_logs(&mut ctx, &mut mid.new_good_result) {
        Ok(v) => v,
        Err(abort) => return Ok(*abort),
    };
    let (
        rolling_work_summary,
        alpha_evolve_summary,
        sota_research_summary,
        codebase_guide_summary,
        lm4_summary,
        checkpoint_summary,
    ) = run_stage_custom_evolve_and_sota(&mut ctx, &mut mid.new_good_result);
    let entropy_opt_summary = format!(
        "{}|waves={}|snap_hits={}",
        entropy_wd.compact_line,
        ctx.waves_executed,
        ctx.snap.cache_hits()
    );

    let brew_note = format!(
        "arch={}|ae={}",
        audits.arch_summary.chars().take(28).collect::<String>(),
        alpha_evolve_summary.chars().take(36).collect::<String>()
    );
    let _ = deep_lm_facade::record_brew_cycle_completed(
        &cfg.workspace,
        cycle_id,
        mid.new_good_result.is_some(),
        &brew_note,
    );
    let work_brew_summary = deep_lm_facade::format_work_brew_compact(&cfg.workspace, false);

    let cur_exe = std::env::current_exe().unwrap_or_else(|_| cfg.update_source.clone());
    let rep = DeepCalcReport {
        cycle_id,
        epoch_secs: now_epoch_secs(),
        status: "OK".into(),
        yielded: false,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        hw,
        workspace_fp: ws_fp_now,
        deep_calc_sha256: sae::sc_sha256_file(&cur_exe.to_string_lossy()),
        sc_top_runs_sha256: sae::sc_sha256_file(&cfg.sc_top_runs_bin.to_string_lossy()),
        fiber_summary: core.fiber_summary,
        hyperfocal_summary: core.hyperfocal_summary,
        hf_conic_summary: core.hf_conic_summary,
        msop_health: core.msop_health,
        msop_summary: core.msop_summary,
        engine_summary: core.engine_summary,
        sae_summary: mid.sae_summary,
        solver_summary: mid.solver_summary,
        eccentricity_summary: mid.eccentricity_summary,
        campaign_summary: mid.campaign_summary,
        opt_missions_summary: mid.opt_missions_summary,
        bug_hunt_summary: audits.bug_hunt_summary,
        arch_summary: audits.arch_summary,
        brains_summary: audits.brains_summary,
        coworkers_summary: audits.coworkers_summary,
        neural_pipe_summary: audits.neural_pipe_summary,
        log_prune_summary: audits.log_prune_summary,
        rolling_work_summary,
        alpha_evolve_summary,
        sota_research_summary,
        codebase_guide_summary,
        lm4_summary,
        checkpoint_summary,
        work_brew_summary,
        entropy_opt_summary,
        new_good_result: mid.new_good_result,
        top_plan: core.top_plan,
    };
    write_deep_kb_and_log(cfg, &rep)?;
    Ok(rep)
}

pub fn write_deep_kb_and_log(cfg: &DeepCalcConfig, rep: &DeepCalcReport) -> Result<(), String> {
    if let Some(par) = cfg.kb_path.parent() {
        fs::create_dir_all(par).map_err(|e| format!("kb_mkdir_err:{}", e))?;
    }
    let pwr_str = if rep.hw.on_ac_power { "AC" } else { "BATTERY" };
    let mut lines = Vec::new();
    lines.push(format!(
        "DCKB1|cycle={}|ts={}|status={}|elapsed_ms={:.1}|ws_fp={}|deep_sha={}|runs_sha={}",
        rep.cycle_id,
        rep.epoch_secs,
        rep.status,
        rep.elapsed_ms,
        rep.workspace_fp,
        rep.deep_calc_sha256,
        rep.sc_top_runs_sha256
    ));
    let tier = if rep.hw.paused_low_battery {
        "LOW_BATT"
    } else if !rep.hw.on_ac_power {
        "BATT_ECO"
    } else if rep.hw.ac_idle_boost {
        "AC_IDLE_TURBO"
    } else {
        "AC_ACTIVE"
    };
    let gpu_tag = if rep.hw.gpu.nvidia_detected {
        format!("RTX({})", rep.hw.gpu.nvidia_state)
    } else {
        "iGPU".to_string()
    };
    lines.push(format!(
        "HW|cpus={}|PE={}+{}|simd={}|gpu={}|power={}|batt_pct={}|busy_pct={:.1}|idle_s={}|turbo={}|ram_pct={}|ram_avail_mb={}|target_threads={}|duty={}%|tier={}",
        rep.hw.logical_cpus,
        rep.hw.p_core_threads,
        rep.hw.e_core_threads,
        rep.hw.simd_isa,
        gpu_tag,
        pwr_str,
        rep.hw.battery_pct,
        rep.hw.cpu_busy_pct,
        rep.hw.user_idle_secs,
        rep.hw.ac_idle_boost,
        rep.hw.ram_used_pct,
        rep.hw.ram_avail_mb,
        rep.hw.target_threads,
        rep.hw.duty_cycle_pct,
        tier
    ));
    lines.push(format!("FIBER|{}", rep.fiber_summary));
    lines.push(format!("HYPERFOCAL|{}", rep.hyperfocal_summary));
    lines.push(format!("HF_CONIC|{}", rep.hf_conic_summary));
    lines.push(format!("MSOP|{}", rep.msop_summary));
    lines.push(format!("ENGINE|{}", rep.engine_summary));
    lines.push(format!("SAE|{}", rep.sae_summary));
    lines.push(format!("SOLVER|{}", rep.solver_summary));
    lines.push(format!("ECCENTRICITY|{}", rep.eccentricity_summary));
    lines.push(format!("CAMPAIGN|{}", rep.campaign_summary));
    lines.push(format!("OPTMISSIONS|{}", rep.opt_missions_summary));
    lines.push(format!("BUGHUNT|{}", rep.bug_hunt_summary));
    lines.push(format!("ARCH|{}", rep.arch_summary));
    lines.push(format!("BRAINS|{}", rep.brains_summary));
    lines.push(format!("COWORKERS32|{}", rep.coworkers_summary));
    lines.push(format!("NEURAL_PIPE|{}", rep.neural_pipe_summary));
    lines.push(format!("LOG_PRUNE|{}", rep.log_prune_summary));
    lines.push(format!("ROLLING_WORK|{}", rep.rolling_work_summary));
    lines.push(format!("ALPHA_EVOLVE|{}", rep.alpha_evolve_summary));
    lines.push(format!("SOTA_RESEARCH|{}", rep.sota_research_summary));
    lines.push(format!("CODEBASE_GUIDE|{}", rep.codebase_guide_summary));
    lines.push(format!("LM4_256M|{}", rep.lm4_summary));
    lines.push(format!("CHECKPOINT|{}", rep.checkpoint_summary));
    lines.push(format!("WORK_BREW|{}", rep.work_brew_summary));
    lines.push(format!("ENTROPY_OPT|{}", rep.entropy_opt_summary));
    if let Some(pl) = read_proof_ledger_kb_line(&cfg.workspace) {
        lines.push(format!("PROOF|{}", pl));
    }
    let nf_m = crate::deep_lm_facade::deep_ai_harness::deep_neuro_foundry::read_foundry_summary(&cfg.workspace);
    let eg_m = crate::deep_lm_facade::deep_ai_harness::deep_neuro_foundry::deep_egraph::read_egraph_summary(&cfg.workspace);
    let cm_m = crate::deep_lm_facade::deep_ai_harness::deep_neuro_foundry::deep_causal_memory::read_causal_memory_summary(&cfg.workspace);
    lines.push(format!(
        "FOUNDRY_MEM|elites={}/{}|eg_rules={}|eg_save={:.1}%|mem_ep={}|mem_lem={}|mem_ng={}|mem_sat={}",
        nf_m.elite_count, nf_m.max_elites, eg_m.rule_count, eg_m.mean_save_pct,
        cm_m.episodes, cm_m.lemmas, cm_m.nogoods, cm_m.consistent
    ));
    for p in &rep.top_plan {
        lines.push(format!(
            "PLAN|rank={}|w={}|sub={}|id={}|roi={:.2}|gain={}|oracle={}|test={}",
            p.rank, p.wave, p.subsystem, p.id, p.roi, p.gain, p.oracle, p.test_filter
        ));
    }

    crate::deep_docs_facade::deep_io::write_atomic_str(&cfg.kb_path, &(lines.join("\n") + "\n"))
        .map_err(|e| format!("kb_atomic_err:{}", e))?;

    // Bounded append-only rolling log <= 48 KB inside install_dir (or target/)
    let log_dir = if cfg.install_dir.exists()
        && fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(cfg.install_dir.join("deep_calc.log"))
            .is_ok()
    {
        cfg.install_dir.clone()
    } else {
        cfg.workspace.join("target")
    };
    let _ = fs::create_dir_all(&log_dir);
    let log_path = log_dir.join("deep_calc.log");
    {
        use std::io::Write;
        if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(&log_path) {
            let _ = writeln!(
                f,
                "ts={}|cycle={}|status={}|power={}|threads={}|ms={:.1}|msop_health={}",
                rep.epoch_secs,
                rep.cycle_id,
                rep.status,
                pwr_str,
                rep.hw.target_threads,
                rep.elapsed_ms,
                rep.msop_health
            );
        }
    }
    crate::deep_docs_facade::deep_log_pruner::prune_plain_log_if_oversize(&log_path, 100, 16 * 1024);
    Ok(())
}

pub fn read_deep_calc_kb(cfg: &DeepCalcConfig) -> DeepCalcKbView {
    let path_str = cfg.kb_path.display().to_string();
    let Ok(txt) = fs::read_to_string(&cfg.kb_path) else {
        return DeepCalcKbView {
            exists: false,
            path: path_str,
            cycle_id: 0,
            status: "UNINITIALIZED".into(),
            epoch_secs: 0,
            age_secs: 0,
            hw_line: String::new(),
            fiber_line: String::new(),
            hyperfocal_line: String::new(),
            hf_conic_line: String::new(),
            msop_line: String::new(),
            engine_line: String::new(),
            sae_line: String::new(),
            solver_line: String::new(),
            eccentricity_line: String::new(),
            campaign_line: String::new(),
            opt_missions_line: String::new(),
            bug_hunt_line: String::new(),
            arch_line: String::new(),
            brains_line: String::new(),
            coworkers_line: String::new(),
            neural_pipe_line: String::new(),
            log_prune_line: String::new(),
            rolling_work_line: String::new(),
            alpha_evolve_line: String::new(),
            sota_research_line: String::new(),
            codebase_guide_line: String::new(),
            lm4_line: String::new(),
            checkpoint_line: String::new(),
            work_brew_line: String::new(),
            plan_lines: Vec::new(),
            deep_sha256: String::new(),
            sc_top_runs_sha256: String::new(),
        };
    };
    let mut cycle_id = 0usize;
    let mut status = "UNKNOWN".to_string();
    let mut epoch_secs = 0u64;
    let mut deep_sha256 = String::new();
    let mut sc_top_runs_sha256 = String::new();
    let mut hw_line = String::new();
    let mut fiber_line = String::new();
    let mut hyperfocal_line = String::new();
    let mut hf_conic_line = String::new();
    let mut msop_line = String::new();
    let mut engine_line = String::new();
    let mut sae_line = String::new();
    let mut solver_line = String::new();
    let mut eccentricity_line = String::new();
    let mut campaign_line = String::new();
    let mut opt_missions_line = String::new();
    let mut bug_hunt_line = String::new();
    let mut arch_line = String::new();
    let mut brains_line = String::new();
    let mut coworkers_line = String::new();
    let mut neural_pipe_line = String::new();
    let mut log_prune_line = String::new();
    let mut rolling_work_line = String::new();
    let mut alpha_evolve_line = String::new();
    let mut sota_research_line = String::new();
    let mut codebase_guide_line = String::new();
    let mut lm4_line = String::new();
    let mut checkpoint_line = String::new();
    let mut work_brew_line = String::new();
    let mut plan_lines = Vec::new();
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("DCKB1|") {
            for p in rest.split('|') {
                if let Some((k, v)) = p.split_once('=') {
                    match k {
                        "cycle" => cycle_id = v.parse().unwrap_or(0),
                        "ts" => epoch_secs = v.parse().unwrap_or(0),
                        "status" => status = v.to_string(),
                        "deep_sha" => deep_sha256 = v.to_string(),
                        "runs_sha" => sc_top_runs_sha256 = v.to_string(),
                        _ => {}
                    }
                }
            }
        } else if let Some(r) = line.strip_prefix("HW|") {
            hw_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("FIBER|") {
            fiber_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("HYPERFOCAL|") {
            hyperfocal_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("HF_CONIC|") {
            hf_conic_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("MSOP|") {
            msop_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("ENGINE|") {
            engine_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("SAE|") {
            sae_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("SOLVER|") {
            solver_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("ECCENTRICITY|") {
            eccentricity_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("CAMPAIGN|") {
            campaign_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("OPTMISSIONS|") {
            opt_missions_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("BUGHUNT|") {
            bug_hunt_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("ARCH|") {
            arch_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("BRAINS|") {
            brains_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("COWORKERS32|") {
            coworkers_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("NEURAL_PIPE|") {
            neural_pipe_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("LOG_PRUNE|") {
            log_prune_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("ROLLING_WORK|") {
            rolling_work_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("ALPHA_EVOLVE|") {
            alpha_evolve_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("SOTA_RESEARCH|") {
            sota_research_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("CODEBASE_GUIDE|") {
            codebase_guide_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("LM4_256M|") {
            lm4_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("CHECKPOINT|") {
            checkpoint_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("WORK_BREW|") {
            work_brew_line = r.to_string();
        } else if let Some(r) = line.strip_prefix("PLAN|") {
            plan_lines.push(r.to_string());
        }
    }
    let age_secs = now_epoch_secs().saturating_sub(epoch_secs);
    DeepCalcKbView {
        exists: true,
        path: path_str,
        cycle_id,
        status,
        epoch_secs,
        age_secs,
        hw_line,
        fiber_line,
        hyperfocal_line,
        hf_conic_line,
        msop_line,
        engine_line,
        sae_line,
        solver_line,
        eccentricity_line,
        campaign_line,
        opt_missions_line,
        bug_hunt_line,
        arch_line,
        brains_line,
        coworkers_line,
        neural_pipe_line,
        log_prune_line,
        rolling_work_line,
        alpha_evolve_line,
        sota_research_line,
        codebase_guide_line,
        lm4_line,
        checkpoint_line,
        work_brew_line,
        plan_lines,
        deep_sha256,
        sc_top_runs_sha256,
    }
}

/// Formats combined auto-rolling telemetry for both the 3-week optimization schemes and
/// 3-day creative explorations so `sc_top_runs` and `sc_top_runs_deep_calc` can inspect them.
pub fn format_rolling_status(workspace: &Path) -> String {
    let now = now_epoch_secs();
    let om = load_or_seed_opt_missions(workspace);
    let active_m = om
        .missions
        .iter()
        .filter(|m| m.status != "PRUNED" && m.status != "DONE" && m.units_done < m.units_total)
        .count();
    let opt_age_h = (now.saturating_sub(om.epoch_started_ts) as f64) / 3600.0;
    let opt_rem_h = (om.rollover_window_secs as f64 / 3600.0 - opt_age_h).max(0.0);

    let camp = load_or_seed_campaign(workspace);
    let camp_age_h = (now.saturating_sub(camp.epoch_started_ts) as f64) / 3600.0;
    let camp_rem_h = (camp.rollover_window_secs as f64 / 3600.0 - camp_age_h).max(0.0);

    let ledger_events = read_rolling_ledger_count(workspace);
    let rw = crate::deep_facade::deep_rolling_work::read_rolling_work_summary(workspace);
    format!(
        "opt_3w(gen={},rolling={},rolls={},active={}/{},age_h={:.2},rem_h={:.1},units={})|creative_3d(gen={},rolling={},rolls={},age_h={:.2},rem_h={:.1},cycles={},disc={})|ledger_events={}|work_rolling(rev={},gen={},enabled={}/{},rolls={})",
        om.epoch_gen,
        om.rolling,
        om.total_rollovers,
        active_m,
        om.missions.len(),
        opt_age_h,
        opt_rem_h,
        om.total_units_run,
        camp.epoch_gen,
        camp.rolling,
        camp.total_rollovers,
        camp_age_h,
        camp_rem_h,
        camp.total_cycles,
        camp.total_discoveries,
        ledger_events,
        rw.spec_rev,
        rw.epoch_gen,
        rw.enabled_count,
        rw.total_count,
        rw.total_rolls
    )
}
