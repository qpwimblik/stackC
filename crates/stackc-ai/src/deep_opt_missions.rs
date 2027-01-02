//! Multi-Week (3-Week / 21-Day / 504-Hour / 120,000-Unit) Parallel Optimization Missions
//! and Quality-Gated "Good Results" Inbox for `sc_top_runs_deep_calc` and `sc_top_runs`.
//!
//! Runs round-robin alongside the daemon's core sweeps, eccentricity journal, and 4-day
//! design philosophy campaign, surfacing verified breakthroughs into `DEEP_CALC_GOOD_RESULTS.txt`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use stackc::compiler_facade::altbt_swar::frustum_cull_spheres_64;
use stackc::compiler_facade::components::merge_programs;
use stackc::compiler_facade::graph_opt::{analyze_program_graphs, analyze_program_hyperbolic_focal};
use stackc::compiler_facade::optimizer::optimize_program;
use stackc::compiler_facade::parser::parse_source;
use crate::deep_arch_audit;
use crate::deep_bug_hunt;
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_io::{now_secs, read_text_lossy, sanitize_field, write_atomic_str as write_atomic};
use crate::deep_work_stoch::MissionBanditState;
use stackc::engine_facade::ecstatica_engine::{CpuEcstaticaRenderer, ParallelPool, TileGrid};
use stackc::engine_facade::ecstatica_models::{ModelKind, ModelSceneState};
use stackc::engine_facade::hyperfocal::{halton, pn_pack_2to1, pn_unpack_2to1};
use stackc::engine_facade::solis_world::{GameState, InputState};
use crate::msop_planner::{audit_html_file, eval_fiber_anisotropy_point};
use stackc::sae;

pub use stackc::deep_io::{append_rolling_ledger, read_rolling_ledger_count, ROLLING_LEDGER_FILE};
pub const OPT_MISSIONS_FILE: &str = "DEEP_CALC_OPT_MISSIONS.txt";
pub const GOOD_RESULTS_FILE: &str = "DEEP_CALC_GOOD_RESULTS.txt";
pub const OPT_ROLLING_WINDOW_SECS: u64 = 21 * 24 * 3600;
pub const OPT_GEN_SEED_STRIDE: usize = 100_003;

#[derive(Clone, Debug)]
pub struct OptMission {
    pub id: String,
    pub week_focus: usize,
    pub subsystem: String,
    pub target: String,
    pub units_done: usize,
    pub units_total: usize,
    pub target_hours: f64,
    pub best_score: f64,
    pub baseline_score: f64,
    pub good_results_found: usize,
    pub last_good_unit: usize,
    pub best_summary: String,
    pub status: String,
}

#[derive(Clone, Debug)]
pub struct OptMissionsState {
    pub version: usize,
    pub created_ts: u64,
    pub updated_ts: u64,
    pub rr_cursor: usize,
    pub total_units_run: usize,
    pub total_compute_ms: f64,
    pub total_good_results: usize,
    pub epoch_gen: usize,
    pub epoch_started_ts: u64,
    pub rolling: bool,
    pub rollover_window_secs: u64,
    pub last_ws_fp: String,
    pub total_rollovers: usize,
    pub missions: Vec<OptMission>,
}

#[derive(Clone, Debug)]
pub struct GoodResult {
    pub id: usize,
    pub ts: u64,
    pub mission: String,
    pub subsystem: String,
    pub status: String,
    pub gain_score: f64,
    pub improvement_pct: f64,
    pub target: String,
    pub finding: String,
    pub action: String,
    pub oracle: String,
}

#[derive(Clone, Debug)]
pub struct GoodResultsSummary {
    pub exists: bool,
    pub path: String,
    pub total: usize,
    pub new_count: usize,
    pub harvested_count: usize,
    pub latest_line: String,
}

fn shannon_entropy_bytes(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 8.0;
    }
    let mut freq = [0usize; 256];
    for &b in data {
        freq[b as usize] += 1;
    }
    let n = data.len() as f64;
    let mut h = 0.0f64;
    for c in freq {
        if c > 0 {
            let p = (c as f64) / n;
            h -= p * p.ln() / std::f64::consts::LN_2;
        }
    }
    h
}

pub fn default_multiweek_missions() -> OptMissionsState {
    let now = now_secs();
    let specs: [(&str, usize, &str, &str); 9] = [
        ("opt_sae_rans_codec_tune", 1, "sae", "selfhost/sae_runtime.rs"),
        ("opt_fiber_aniso_envelope", 1, "particulate", "src/hf_particulate.rs"),
        ("opt_ecstatica_tile_budget", 2, "engine", "src/ecstatica_engine.rs"),
        ("opt_hyperfocal_quant_lut", 2, "hyperfocal", "src/hyperfocal.rs"),
        ("opt_compiler_inline_cache", 2, "compiler", "src/optimizer.rs"),
        ("opt_polynum_swar_packing", 3, "math_solvers", "src/poly_swar.rs"),
        ("opt_solver_latency_landscape", 3, "math_solvers", "src/hypersat.rs"),
        ("opt_html_monolith_trimmer", 3, "html", "games/*.html + monoliths"),
        ("opt_codebase_bug_hunt", 1, "bug_hunt", "src/ + games/ + examples/ + invariants"),
    ];
    let missions = specs
        .iter()
        .map(|(id, wk, sub, tgt)| OptMission {
            id: (*id).to_string(),
            week_focus: *wk,
            subsystem: (*sub).to_string(),
            target: (*tgt).to_string(),
            units_done: 0,
            units_total: 15_000, // 9 * 15,000 = 135,000 units (~504h / 21 days / 3 weeks)
            target_hours: 56.0,
            best_score: 0.0,
            baseline_score: 0.0,
            good_results_found: 0,
            last_good_unit: 0,
            best_summary: "pending".to_string(),
            status: "PENDING".to_string(),
        })
        .collect();
    OptMissionsState {
        version: 1,
        created_ts: now,
        updated_ts: now,
        rr_cursor: 0,
        total_units_run: 0,
        total_compute_ms: 0.0,
        total_good_results: 0,
        epoch_gen: 1,
        epoch_started_ts: now,
        rolling: true,
        rollover_window_secs: OPT_ROLLING_WINDOW_SECS,
        last_ws_fp: String::new(),
        total_rollovers: 0,
        missions,
    }
}

pub fn save_opt_missions(workspace: &Path, st: &OptMissionsState) -> Result<(), String> {
    let mut lines = Vec::with_capacity(st.missions.len() + 2);
    lines.push(format!(
        "OPTM1|ver={}|created={}|updated={}|rr={}|units={}|ms={:.1}|good={}|gen={}|ep_ts={}|roll={}|win_s={}|rolls={}|ws_fp={}",
        st.version,
        st.created_ts,
        st.updated_ts,
        st.rr_cursor,
        st.total_units_run,
        st.total_compute_ms,
        st.total_good_results,
        st.epoch_gen,
        st.epoch_started_ts,
        if st.rolling { 1 } else { 0 },
        st.rollover_window_secs,
        st.total_rollovers,
        sanitize_field(&st.last_ws_fp)
    ));
    for m in &st.missions {
        lines.push(format!(
            "MISS|id={}|wk={}|sub={}|tgt={}|done={}|tot={}|hrs={:.1}|best={:.4}|base={:.4}|good={}|lgu={}|status={}|summary={}",
            m.id,
            m.week_focus,
            m.subsystem,
            sanitize_field(&m.target),
            m.units_done,
            m.units_total,
            m.target_hours,
            m.best_score,
            m.baseline_score,
            m.good_results_found,
            m.last_good_unit,
            m.status,
            sanitize_field(&m.best_summary)
        ));
    }
    write_atomic(&workspace.join(OPT_MISSIONS_FILE), &(lines.join("\n") + "\n"))
}

pub fn load_or_seed_opt_missions(workspace: &Path) -> OptMissionsState {
    let p = workspace.join(OPT_MISSIONS_FILE);
    let Some(txt) = read_text_lossy(&p) else {
        let st = default_multiweek_missions();
        let _ = save_opt_missions(workspace, &st);
        return st;
    };
    let mut st = default_multiweek_missions();
    let mut by_id: HashMap<String, OptMission> = HashMap::new();
    let mut saw_ep_ts = false;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("OPTM1|") {
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "ver" => st.version = v.parse().unwrap_or(1),
                        "created" => st.created_ts = v.parse().unwrap_or(st.created_ts),
                        "updated" => st.updated_ts = v.parse().unwrap_or(st.updated_ts),
                        "rr" => st.rr_cursor = v.parse().unwrap_or(0),
                        "units" => st.total_units_run = v.parse().unwrap_or(0),
                        "ms" => st.total_compute_ms = v.parse().unwrap_or(0.0),
                        "good" => st.total_good_results = v.parse().unwrap_or(0),
                        "gen" => st.epoch_gen = v.parse::<usize>().unwrap_or(1).max(1),
                        "ep_ts" => {
                            st.epoch_started_ts = v.parse().unwrap_or(st.created_ts);
                            saw_ep_ts = true;
                        }
                        "roll" => st.rolling = v != "0" && !v.eq_ignore_ascii_case("false"),
                        "win_s" => st.rollover_window_secs = v.parse::<u64>().unwrap_or(OPT_ROLLING_WINDOW_SECS).max(60),
                        "rolls" => st.total_rollovers = v.parse().unwrap_or(0),
                        "ws_fp" => st.last_ws_fp = v.to_string(),
                        _ => {}
                    }
                }
            }
            if !saw_ep_ts {
                st.epoch_started_ts = st.created_ts;
            }
        } else if let Some(rest) = line.strip_prefix("MISS|") {
            let mut m = OptMission {
                id: String::new(),
                week_focus: 1,
                subsystem: String::new(),
                target: String::new(),
                units_done: 0,
                units_total: 15_000,
                target_hours: 63.0,
                best_score: 0.0,
                baseline_score: 0.0,
                good_results_found: 0,
                last_good_unit: 0,
                best_summary: "pending".into(),
                status: "PENDING".into(),
            };
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "id" => m.id = v.to_string(),
                        "wk" => m.week_focus = v.parse().unwrap_or(1),
                        "sub" => m.subsystem = v.to_string(),
                        "tgt" => m.target = v.to_string(),
                        "done" => m.units_done = v.parse().unwrap_or(0),
                        "tot" => m.units_total = v.parse().unwrap_or(15_000).max(1),
                        "hrs" => m.target_hours = v.parse().unwrap_or(63.0),
                        "best" => m.best_score = v.parse().unwrap_or(0.0),
                        "base" => m.baseline_score = v.parse().unwrap_or(0.0),
                        "good" => m.good_results_found = v.parse().unwrap_or(0),
                        "lgu" => m.last_good_unit = v.parse().unwrap_or(0),
                        "status" => m.status = v.to_string(),
                        "summary" => m.best_summary = v.to_string(),
                        _ => {}
                    }
                }
            }
            if !m.id.is_empty() {
                by_id.insert(m.id.clone(), m);
            }
        }
    }
    for m in &mut st.missions {
        if let Some(pm) = by_id.get(&m.id) {
            m.units_done = pm.units_done.min(pm.units_total);
            m.units_total = pm.units_total;
            m.best_score = pm.best_score;
            m.baseline_score = pm.baseline_score;
            m.good_results_found = pm.good_results_found;
            m.last_good_unit = pm.last_good_unit.min(m.units_done);
            m.best_summary = pm.best_summary.clone();
            m.status = pm.status.clone();
        }
    }
    st
}

pub fn seed_opt_missions(workspace: &Path, force_reset: bool) -> Result<OptMissionsState, String> {
    let mp = workspace.join(OPT_MISSIONS_FILE);
    if !force_reset && mp.exists() {
        return Ok(load_or_seed_opt_missions(workspace));
    }
    let st = default_multiweek_missions();
    save_opt_missions(workspace, &st)?;
    let gp = workspace.join(GOOD_RESULTS_FILE);
    if force_reset || !gp.exists() {
        let hdr = format!(
            "================================================================================\n\
             sc_top_runs_deep_calc — VERIFIED MULTI-WEEK OPTIMIZATION GOOD RESULTS INBOX\n\
             Initialized epoch={} | 9 concurrent missions | 504h (3-week) schedule\n\
             ================================================================================\n",
            st.created_ts
        );
        write_atomic(&gp, &hdr)?;
    }
    Ok(st)
}

struct MissionEval {
    score: f64,
    target: String,
    finding: String,
    action: String,
    oracle: String,
}

fn collect_ext_files(workspace: &Path, dirs: &[&str], ext: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for d in dirs {
        let p = workspace.join(d);
        if let Ok(rd) = fs::read_dir(p) {
            for ent in rd.flatten() {
                let ep = ent.path();
                if ep.is_file() && ep.extension().and_then(|e| e.to_str()) == Some(ext) {
                    out.push(ep);
                }
            }
        }
    }
    out.sort();
    out
}

fn eval_mission_unit(
    m: &OptMission,
    unit_idx: usize,
    workspace: &Path,
    pool: &ParallelPool,
) -> MissionEval {
    let h2 = halton(unit_idx + 1, 2);
    let h3 = halton(unit_idx + 1, 3);
    let h5 = halton(unit_idx + 1, 5);

    match m.id.as_str() {
        "opt_sae_rans_codec_tune" => {
            let bundles = collect_ext_files(workspace, &["games", "examples"], "sae");
            let strides = [1usize, 2, 4, 8];
            let stride = strides[unit_idx % strides.len()];
            if !bundles.is_empty() {
                let p = &bundles[(unit_idx / strides.len()) % bundles.len()];
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("bundle.sae");
                let raw = fs::read(p).unwrap_or_default();
                let sample = &raw[..raw.len().min(32 * 1024)];
                let h_raw = shannon_entropy_bytes(sample);
                let mut delta = Vec::with_capacity(sample.len());
                for i in 0..sample.len() {
                    let prev = if i >= stride { sample[i - stride] } else { 0 };
                    delta.push(sample[i].wrapping_sub(prev));
                }
                let h_del = shannon_entropy_bytes(&delta);
                let mut xor_b = Vec::with_capacity(sample.len());
                for i in 0..sample.len() {
                    let prev = if i >= stride { sample[i - stride] } else { 0 };
                    xor_b.push(sample[i] ^ prev);
                }
                let h_xor = shannon_entropy_bytes(&xor_b);
                let best_h = h_raw.min(h_del).min(h_xor).max(0.5);
                let mode = if best_h == h_del {
                    format!("delta{}", stride)
                } else if best_h == h_xor {
                    format!("xor{}", stride)
                } else {
                    "raw".into()
                };
                let proj_ratio = 8.0 / best_h;
                let score = proj_ratio * 25.0 + (h_raw - best_h).max(0.0) * 18.0;
                MissionEval {
                    score,
                    target: fname.to_string(),
                    finding: format!(
                        "{} mode={} H_raw={:.3} H_best={:.3} proj_ratio={:.2}x",
                        fname, mode, h_raw, best_h, proj_ratio
                    ),
                    action: format!("Test SAE_FLAG_RANS with {} prefilter on {}", mode, fname),
                    oracle: "U:sweep(sae); A:audit(all)".into(),
                }
            } else {
                // Fallback deterministic synthetic stream test (e.g., isolated test dir)
                let synth: Vec<u8> = (0..1024)
                    .map(|i| (((i * stride) ^ (unit_idx * 17)) & 0xFF) as u8)
                    .collect();
                let h = shannon_entropy_bytes(&synth).max(0.5);
                let proj = 8.0 / h;
                MissionEval {
                    score: proj * 25.0,
                    target: "synthetic_sae_stream".into(),
                    finding: format!("stride={} H={:.3} proj_ratio={:.2}x", stride, h, proj),
                    action: "Benchmark delta-rANS entropy coding".into(),
                    oracle: "U:sweep(sae)".into(),
                }
            }
        }
        "opt_fiber_aniso_envelope" => {
            let ecc = 0.45 + 2.15 * h2;
            let focus = 0.55 + 2.45 * h3;
            let (aniso, linei, grain) = eval_fiber_anisotropy_point(ecc, focus);
            let score = aniso * 6.5 + (linei as f64) * 12.0 + (grain as f64) * 4.0;
            MissionEval {
                score,
                target: "src/hf_particulate.rs".into(),
                finding: format!(
                    "ecc={:.3} focus={:.3} -> aniso={:.2}x lineiness={:.2} grain={:.4}",
                    ecc, focus, aniso, linei, grain
                ),
                action: format!("Add LUT anchor (ecc={:.3}, focus={:.3}) to fiber preset table", ecc, focus),
                oracle: "Y:hfpart(fiber); U:sweep(fiber)".into(),
            }
        }
        "opt_ecstatica_tile_budget" => {
            let mut rend = CpuEcstaticaRenderer::new(160, 90);
            let mut grid = TileGrid::new(160, 90);
            if unit_idx % 2 == 0 {
                let mut game = GameState::new(0, 0);
                let mut inp = InputState::default();
                inp.steer = ((h2 - 0.5) * 0.8) as f32;
                game.step(0.016, inp);
                let cam = game.camera_frame(160, 90);
                let rp = game.render_params(&cam);
                grid.set_volumes(&game.exhaust_plumes, &game.vol_particulates);
                grid.set_lanterns(&game.lanterns);
                let st = rend.render_parallel_with_tsplines(pool, &cam, &game.tsplines, &game.track, &mut grid, &rp, &game.lanterns, None);
                let score = 250.0 / ((st.max_tile_ms as f64) + 0.15) + (st.empty_tile_pct as f64) * 0.4;
                MissionEval {
                    score,
                    target: "solis_world/160x90".into(),
                    finding: format!(
                        "steer={:.2} total={:.2}ms max_tile={:.2}ms empty={:.1}%",
                        inp.steer, st.total_ms, st.max_tile_ms, st.empty_tile_pct
                    ),
                    action: "Tune 16x16 sub-tile skip threshold using measured empty/max_tile angle".into(),
                    oracle: "Y:ecstatica(profile)".into(),
                }
            } else {
                let kind = ModelKind::from_index((unit_idx / 2) % 3);
                let mut mst = ModelSceneState::new(0, 0);
                mst.switch_model(kind);
                mst.time = (0.05 + h3 * 2.5) as f32;
                mst.step(0.0);
                let mc = mst.camera_frame(160, 90);
                let mrp = mst.render_params(&mc);
                grid.set_volumes(&mst.plumes, &mst.motes);
                let st = rend.render_parallel_with_tsplines(
                    pool, &mc, &mst.tsplines, &mst.track, &mut grid, &mrp, &mst.lanterns, None,
                );
                let score = 250.0 / ((st.max_tile_ms as f64) + 0.15) + (st.interp4x4_pct as f64) * 0.5;
                MissionEval {
                    score,
                    target: format!("ecstatica_models/{:?}", kind),
                    finding: format!(
                        "t={:.2} total={:.2}ms max_tile={:.2}ms interp4={:.1}%",
                        mst.time, st.total_ms, st.max_tile_ms, st.interp4x4_pct
                    ),
                    action: format!("Profile SIMD 4-wide SDF ray packet on {:?}", kind),
                    oracle: "Y:ecstatica(models_profile)".into(),
                }
            }
        }
        "opt_hyperfocal_quant_lut" => {
            let dim = 2 + (unit_idx % 11);
            let ecc = 0.60 + 2.00 * h2;
            let focus = 0.60 + 2.10 * h3;
            let kappa = -0.4 - 1.6 * h5;
            let bits = 12 + (unit_idx % 5); // 12..16 bits
            let qscale = ((1u32 << (bits - 1)) - 1) as f64;
            let pkt = sae::sc_hyp_eval(&format!("bridge(dim={};kappa={:.2};focus={:.2})", dim, kappa, focus));
            let ok = sae::sc_hyp_get(&pkt, "ok") == "true";
            let r0 = 0.18_f64.hypot(-0.11);
            let rho = (r0 * focus / (1.0 + 0.5 * ecc)).asinh();
            let u_mag = (rho * 0.5).tanh();
            let qx = ((u_mag * 0.85) * qscale).round() / qscale;
            let qy = ((u_mag * -0.52) * qscale).round() / qscale;
            let r_rec = (2.0 * qx.hypot(qy).min(0.999999).atanh()).sinh() * (1.0 + 0.5 * ecc) / focus;
            let err = (r0 - r_rec).abs();
            let ratio = (32.0 / (bits as f64)) * (1.0 + 0.18 * ecc);
            let score = if ok && err < 2e-3 {
                ratio * 35.0 + (1.0 / (err * 1e4 + 0.1))
            } else {
                0.0
            };
            MissionEval {
                score,
                target: format!("src/hyperfocal.rs(dim={})", dim),
                finding: format!(
                    "dim={} {}b ecc={:.2} focus={:.2} gain={:.2}x rt_err={:.2e}",
                    dim, bits, ecc, focus, ratio, err
                ),
                action: format!("Adopt {}b hyperfocal quant preset (ecc={:.2},focus={:.2})", bits, ecc, focus),
                oracle: "Y:ecstatica(zbuf); U:sweep(hyperfocal)".into(),
            }
        }
        "opt_compiler_inline_cache" => {
            let scs = collect_ext_files(workspace, &["games", "examples"], "sc");
            if !scs.is_empty() {
                let p = &scs[unit_idx % scs.len()];
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("prog.sc");
                let src = read_text_lossy(p).unwrap_or_default();
                if let Ok(pr) = parse_source(&src) {
                    if let Ok(merged) = merge_programs(vec![(p.display().to_string(), pr)]) {
                        let (opt, st) = optimize_program(&merged);
                        let hr = analyze_program_hyperbolic_focal(&opt);
                        let gr = analyze_program_graphs(&opt);
                        let score = (st.folded_exprs as f64) * 0.2
                            + (st.inlined_calls as f64) * 2.0
                            + hr.icache_gain_pct * 0.8
                            + gr.bank_eff * 25.0;
                        return MissionEval {
                            score,
                            target: fname.to_string(),
                            finding: format!(
                                "{} fold={} fma={} inl={} icache={:.1}% hotspot={}({}v/{}e)",
                                fname,
                                st.folded_exprs,
                                st.fma_fused,
                                st.inlined_calls,
                                hr.icache_gain_pct,
                                gr.hotspot_fn,
                                gr.hotspot_vars,
                                gr.hotspot_edges
                            ),
                            action: format!(
                                "Inline leaf helpers or @cache pin hotspot `{}` in {}",
                                gr.hotspot_fn, fname
                            ),
                            oracle: format!("O:{}; Q:{}", fname, fname),
                        };
                    }
                }
            }
            let snippet = "@mem(256KB); @cache(4KB); @call(4KB); fn main() -> i64 { return 2 * 3 + 7; }";
            let (fold, fma) = match parse_source(snippet) {
                Ok(pr) => {
                    let (_, st) = optimize_program(&pr);
                    (st.folded_exprs, st.fma_fused)
                }
                Err(_) => (0, 0),
            };
            MissionEval {
                score: 40.0 + (fold as f64) * 10.0,
                target: "compiler_fold_kernel".into(),
                finding: format!("fold={} fma={}", fold, fma),
                action: "Verify compiler constant-folding invariants".into(),
                oracle: "O:all".into(),
            }
        }
        "opt_polynum_swar_packing" => {
            let sides = 3 + ((unit_idx % 64) as i64);
            let bins_tbl = [32i64, 64, 128, 256];
            let bins = bins_tbl[(unit_idx / 64) % bins_tbl.len()];
            let a = 0.12 + 0.76 * h2;
            let b = 0.12 + 0.76 * h3;
            let pk = pn_pack_2to1(sides, a, b, 0.0, 1.0, 0.0, 1.0, bins);
            let (ar, br, _, _) = pn_unpack_2to1(sides, pk, 0.0, 1.0, 0.0, 1.0, bins);
            let err = (ar - a).hypot(br - b);
            let pow2_shift = ((sides - 2).max(1) as u64).is_power_of_two();
            let planes = [
                [1.0_f32, 0.0, 0.0, 4.0],
                [-1.0, 0.0, 0.0, 4.0],
                [0.0, 1.0, 0.0, 4.0],
                [0.0, -1.0, 0.0, 4.0],
                [0.0, 0.0, 1.0, 4.0],
                [0.0, 0.0, -1.0, 4.0],
            ];
            let mut cx = [0.0_f32; 64];
            cx[63] = 24.0;
            let bt = frustum_cull_spheres_64(&planes, &cx, &[0.0; 64], &[0.0; 64], &[0.5; 64]);
            let cull_ok = (bt.pos & 1) != 0 && (bt.neg & (1u64 << 63)) != 0;
            let score = if cull_ok {
                (1.0 / (err + 1e-4)).min(150.0) + if pow2_shift { 35.0 } else { 0.0 }
            } else {
                0.0
            };
            MissionEval {
                score,
                target: format!("src/poly_swar.rs(s={},bins={})", sides, bins),
                finding: format!(
                    "s={} bins={} pow2_shift={} rt_err={:.5} cull_ok={}",
                    sides, bins, pow2_shift, err, cull_ok
                ),
                action: format!("Use division-free s={} (bins={}) in SWAR packing", sides, bins),
                oracle: "Y:poly4_opt; Y:altbt_opt".into(),
            }
        }
        "opt_codebase_bug_hunt" => {
            let out = deep_bug_hunt::eval_bug_hunt_unit(workspace, pool, unit_idx);
            MissionEval {
                score: out.score,
                target: out.target,
                finding: out.finding,
                action: out.action,
                oracle: out.oracle,
            }
        }
        "opt_solver_latency_landscape" => {
            let presets = [
                "preset=rand150",
                "preset=xor120",
                "preset=xor512_crypto",
                "preset=xor256_unsat",
                "preset=tseitin_grid",
                "preset=php",
                "preset=k4_bridge",
                "preset=k5",
            ];
            let preset = presets[unit_idx % presets.len()];
            let t0 = Instant::now();
            let verified = if preset.starts_with("preset=k") {
                let r = sae::sc_graph_solve(preset);
                !sae::sc_graph_get(&r, "ok").is_empty()
            } else if matches!(preset, "preset=xor512_crypto" | "preset=xor256_unsat" | "preset=tseitin_grid") {
                let r = sae::sc_sat_solve(preset);
                !sae::sc_sat_get(&r, "verdict").is_empty()
            } else {
                let r = sae::sc_sat_via_color3(preset);
                !sae::sc_color3_get(&r, "verdict").is_empty()
            };
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let score = if verified { 180.0 / (ms + 0.15) } else { 0.0 };
            MissionEval {
                score,
                target: preset.to_string(),
                finding: format!("{} verified={} elapsed={:.3}ms", preset, verified, ms),
                action: format!("Track solver latency baseline for {}", preset),
                oracle: "C3:satbench; C3:satbench_pro; G:preset".into(),
            }
        }
        _ => {
            // opt_html_monolith_trimmer
            let htmls = collect_ext_files(workspace, &["games", "examples"], "html");
            if unit_idx % 2 == 0 && !htmls.is_empty() {
                let p = &htmls[(unit_idx / 2) % htmls.len()];
                if let Ok(aud) = audit_html_file(p) {
                    let headroom = (100usize.saturating_sub(aud.score) as f64)
                        + if aud.kb > 160.0 { (aud.kb - 160.0) * 0.5 } else { 0.0 };
                    let score = 40.0 + headroom * 2.5 + if aud.score == 100 { 35.0 } else { 0.0 };
                    return MissionEval {
                        score,
                        target: aud.fname.clone(),
                        finding: format!(
                            "{} score={}/100 size={:.1}KB notes={}",
                            aud.fname, aud.score, aud.kb, aud.notes
                        ),
                        action: if aud.score < 100 {
                            format!("Fix `{}` on {} to reach 100/100 HTML audit", aud.notes, aud.fname)
                        } else {
                            format!("Verified 100/100 offline HTML compliance on {}", aud.fname)
                        },
                        oracle: format!("Y:html_audit({})", aud.fname),
                    };
                }
            }
            let ao = deep_arch_audit::eval_arch_audit_unit(workspace, unit_idx / 2);
            MissionEval {
                score: ao.score,
                target: ao.target,
                finding: ao.finding,
                action: ao.action,
                oracle: ao.oracle,
            }
        }
    }
}

pub fn read_good_results(workspace: &Path, only_new: bool, limit: usize) -> Vec<GoodResult> {
    let gp = workspace.join(GOOD_RESULTS_FILE);
    let Some(txt) = read_text_lossy(&gp) else {
        return Vec::new();
    };
    let mut rows = Vec::new();
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("GOOD1|") {
            let mut gr = GoodResult {
                id: 0,
                ts: 0,
                mission: String::new(),
                subsystem: String::new(),
                status: "NEW".into(),
                gain_score: 0.0,
                improvement_pct: 0.0,
                target: String::new(),
                finding: String::new(),
                action: String::new(),
                oracle: String::new(),
            };
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "id" => gr.id = v.parse().unwrap_or(0),
                        "ts" => gr.ts = v.parse().unwrap_or(0),
                        "mission" => gr.mission = v.to_string(),
                        "sub" => gr.subsystem = v.to_string(),
                        "status" => gr.status = v.to_string(),
                        "score" => gr.gain_score = v.parse().unwrap_or(0.0),
                        "imp_pct" => gr.improvement_pct = v.parse().unwrap_or(0.0),
                        "target" => gr.target = v.to_string(),
                        "finding" => gr.finding = v.to_string(),
                        "action" => gr.action = v.to_string(),
                        "oracle" => gr.oracle = v.to_string(),
                        _ => {}
                    }
                }
            }
            if !only_new || gr.status == "NEW" {
                rows.push(gr);
            }
        }
    }
    if rows.len() > limit {
        rows.split_off(rows.len() - limit)
    } else {
        rows
    }
}

pub fn read_good_results_summary(workspace: &Path) -> GoodResultsSummary {
    let gp = workspace.join(GOOD_RESULTS_FILE);
    let path = gp.display().to_string();
    let Some(txt) = read_text_lossy(&gp) else {
        return GoodResultsSummary {
            exists: false,
            path,
            total: 0,
            new_count: 0,
            harvested_count: 0,
            latest_line: "none".into(),
        };
    };
    let all = read_good_results(workspace, false, 10_000);
    let total = all.len();
    let new_count = all.iter().filter(|g| g.status == "NEW").count();
    let harvested_count = total.saturating_sub(new_count);
    let latest_line = all
        .last()
        .map(|g| format!("#{} [{}|{}] {} -> {}", g.id, g.status, g.subsystem, g.finding, g.action))
        .unwrap_or_else(|| "none".into());
    GoodResultsSummary {
        exists: !txt.is_empty(),
        path,
        total,
        new_count,
        harvested_count,
        latest_line,
    }
}

pub fn record_good_result_entry(
    workspace: &Path,
    next_id: usize,
    mission: &str,
    subsystem: &str,
    gain_score: f64,
    imp_pct: f64,
    target: &str,
    finding: &str,
    action: &str,
    oracle: &str,
) -> Option<GoodResult> {
    let gp = workspace.join(GOOD_RESULTS_FILE);
    let mut existing = read_text_lossy(&gp).unwrap_or_else(|| {
        "================================================================================\n\
         sc_top_runs_deep_calc — VERIFIED MULTI-WEEK OPTIMIZATION GOOD RESULTS INBOX\n\
         ================================================================================\n"
            .to_string()
    });
    let mut max_existing_id = 0usize;
    for line in existing.lines() {
        if let Some(rest) = line.strip_prefix("GOOD1|id=") {
            if let Some(id_str) = rest.split('|').next() {
                if let Ok(parsed_id) = id_str.trim().parse::<usize>() {
                    max_existing_id = max_existing_id.max(parsed_id);
                }
            }
        }
    }
    let eff_id = next_id.max(max_existing_id.saturating_add(1));
    let gr = GoodResult {
        id: eff_id,
        ts: now_secs(),
        mission: mission.to_string(),
        subsystem: subsystem.to_string(),
        status: "NEW".into(),
        gain_score,
        improvement_pct: imp_pct,
        target: sanitize_field(target),
        finding: sanitize_field(finding),
        action: sanitize_field(action),
        oracle: sanitize_field(oracle),
    };
    existing.push_str(&format!(
        "GOOD1|id={}|ts={}|mission={}|sub={}|status=NEW|score={:.4}|imp_pct={:.2}|target={}|finding={}|action={}|oracle={}\n",
        gr.id, gr.ts, gr.mission, gr.subsystem, gr.gain_score, gr.improvement_pct, gr.target, gr.finding, gr.action, gr.oracle
    ));
    if existing.len() > 1024 * 1024 {
        let mut cut = existing.len() - 512 * 1024;
        while cut < existing.len() && !existing.is_char_boundary(cut) {
            cut += 1;
        }
        if let Some(pos) = existing[cut..].find("GOOD1|") {
            existing = format!(
                "================================================================================\n\
                 sc_top_runs_deep_calc — GOOD RESULTS INBOX (trimmed older entries)\n\
                 ================================================================================\n{}",
                &existing[cut + pos..]
            );
        }
    }
    if write_atomic(&gp, &existing).is_ok() {
        Some(gr)
    } else {
        None
    }
}

fn append_good_result(
    workspace: &Path,
    next_id: usize,
    m: &OptMission,
    ev: &MissionEval,
    imp_pct: f64,
) -> Option<GoodResult> {
    record_good_result_entry(
        workspace,
        next_id,
        &m.id,
        &m.subsystem,
        ev.score,
        imp_pct,
        &ev.target,
        &ev.finding,
        &ev.action,
        &ev.oracle,
    )
}

pub fn harvest_good_results(workspace: &Path) -> Result<usize, String> {
    let gp = workspace.join(GOOD_RESULTS_FILE);
    let Some(txt) = read_text_lossy(&gp) else {
        return Ok(0);
    };
    let mut harvested = 0usize;
    let mut out = Vec::new();
    for line in txt.lines() {
        if line.starts_with("GOOD1|") && line.contains("|status=NEW|") {
            harvested += 1;
            out.push(line.replacen("|status=NEW|", "|status=HARVESTED|", 1));
        } else {
            out.push(line.to_string());
        }
    }
    if harvested > 0 {
        write_atomic(&gp, &(out.join("\n") + "\n"))?;
    }
    Ok(harvested)
}

pub fn format_missions_compact(st: &OptMissionsState) -> String {
    let tot: usize = st.missions.iter().map(|m| m.units_total).sum();
    let done: usize = st.missions.iter().map(|m| m.units_done).sum();
    let pct = if tot > 0 { (done as f64) * 100.0 / (tot as f64) } else { 100.0 };
    let rem_days = 21.0 * (1.0 - (pct / 100.0)).max(0.0);
    let active_cnt = st
        .missions
        .iter()
        .filter(|m| m.status != "PRUNED" && m.status != "DONE" && m.units_done < m.units_total)
        .count();
    let pruned_cnt = st.missions.iter().filter(|m| m.status == "PRUNED").count();
    format!(
        "missions={}/{}|pruned={}|units={}/{}|pct={:.2}%|rem_d={:.1}d|good_total={}|gen={}|roll=3w",
        active_cnt,
        st.missions.len(),
        pruned_cnt,
        done,
        tot,
        pct,
        rem_days,
        st.total_good_results,
        st.epoch_gen
    )
}

/// Checks if workspace changed (auto-wakens PRUNED missions) or if the 3-week epoch completed/expired
/// and automatically rolls into Generation N+1 without stopping.
pub fn roll_opt_missions_if_needed(
    workspace: &Path,
    st: &mut OptMissionsState,
    now: u64,
    ws_fp: &str,
) -> bool {
    if !st.last_ws_fp.is_empty() && st.last_ws_fp != ws_fp {
        let mut unpruned = 0usize;
        for m in &mut st.missions {
            if m.status == "PRUNED" {
                m.status = if m.units_done >= m.units_total {
                    "DONE".into()
                } else {
                    "ACTIVE".into()
                };
                m.last_good_unit = m.units_done;
                unpruned += 1;
            }
        }
        if unpruned > 0 {
            append_rolling_ledger(
                workspace,
                &format!(
                    "WAKEUP|ts={}|kind=opt_3w|gen={}|unpruned={}|ws_fp={}",
                    now, st.epoch_gen, unpruned, ws_fp
                ),
            );
        }
    }
    st.last_ws_fp = ws_fp.to_string();

    if !st.rolling {
        return false;
    }

    let any_open = st
        .missions
        .iter()
        .any(|m| m.status != "PRUNED" && m.status != "DONE" && m.units_done < m.units_total);
    let all_done = !any_open && !st.missions.is_empty();
    let window_expired = now.saturating_sub(st.epoch_started_ts) >= st.rollover_window_secs;

    if all_done || window_expired {
        let from_gen = st.epoch_gen;
        let to_gen = from_gen + 1;
        let units_in_gen: usize = st.missions.iter().map(|m| m.units_done).sum();
        let reason = if window_expired { "window_3w" } else { "units_complete" };
        append_rolling_ledger(
            workspace,
            &format!(
                "ROLL3W|ts={}|reason={}|from_gen={}|to_gen={}|units_in_gen={}|good_total={}|ws_fp={}",
                now, reason, from_gen, to_gen, units_in_gen, st.total_good_results, ws_fp
            ),
        );
        st.epoch_gen = to_gen;
        st.total_rollovers += 1;
        st.epoch_started_ts = now;
        st.rr_cursor = 0;
        for m in &mut st.missions {
            m.units_done = 0;
            m.last_good_unit = 0;
            m.status = "ACTIVE".to_string();
            let recal = m.best_score * 0.96;
            if recal > m.baseline_score {
                m.baseline_score = recal;
            }
            m.best_score = recal;
        }
        return true;
    }
    false
}

#[derive(Clone, Debug, Default)]
pub struct MissionPruneReport {
    pub checked: usize,
    pub pruned_now: Vec<(String, String)>,
    pub already_pruned: usize,
    pub active_ids: Vec<String>,
    pub unpruned_now: Vec<String>,
}

/// Evaluates all missions for stagnation / diminishing returns and marks stagnant ones `PRUNED`.
/// Always keeps at least the top 2 highest-yield/most-recent missions active.
pub fn prune_stagnant_missions(
    workspace: &Path,
    max_stagnant_units: usize,
    dry_run: bool,
) -> Result<MissionPruneReport, String> {
    let mut st = load_or_seed_opt_missions(workspace);
    let all_goods = read_good_results(workspace, false, 10_000);
    let now = now_secs();
    let recent_tail_start = all_goods.len().saturating_sub(3);
    let recent_missions: Vec<&str> = all_goods[recent_tail_start..]
        .iter()
        .map(|g| g.mission.as_str())
        .collect();

    let mut latest_ts_by_mission: HashMap<String, u64> = HashMap::new();
    for g in &all_goods {
        latest_ts_by_mission
            .entry(g.mission.clone())
            .and_modify(|ts| *ts = (*ts).max(g.ts))
            .or_insert(g.ts);
    }

    let mut active_indices: Vec<(usize, f64)> = Vec::new();
    let mut already_pruned = 0usize;
    for (idx, m) in st.missions.iter().enumerate() {
        if m.status == "PRUNED" {
            already_pruned += 1;
            continue;
        }
        if m.status == "DONE" || m.units_done >= m.units_total {
            continue;
        }
        let yield_rate = (m.good_results_found as f64) / (m.units_done.max(1) as f64);
        let rel_gain = if m.baseline_score > 0.0 {
            ((m.best_score - m.baseline_score) / m.baseline_score).max(0.0)
        } else {
            0.0
        };
        let recent_bonus = if recent_missions.iter().any(|&id| id == m.id) {
            100.0
        } else {
            0.0
        };
        active_indices.push((idx, yield_rate * 1000.0 + rel_gain * 10.0 + recent_bonus));
    }
    // Sort descending by productivity score so the top 2 can always be protected
    active_indices.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let protected_count = active_indices.len().min(2);
    let protected: Vec<usize> = active_indices[..protected_count]
        .iter()
        .map(|(i, _)| *i)
        .collect();

    let mut report = MissionPruneReport {
        checked: st.missions.len(),
        already_pruned,
        ..MissionPruneReport::default()
    };

    let thresh = max_stagnant_units.max(20);
    for (idx, _) in &active_indices {
        if protected.contains(idx) {
            continue;
        }
        let m = &mut st.missions[*idx];
        let stale_units = m.units_done.saturating_sub(m.last_good_unit);
        let in_recent_tail = recent_missions.iter().any(|&id| id == m.id);
        let age_since_good = latest_ts_by_mission
            .get(&m.id)
            .map(|ts| now.saturating_sub(*ts))
            .unwrap_or(u64::MAX);
        let rel_gain = if m.baseline_score > 0.0 {
            ((m.best_score - m.baseline_score) / m.baseline_score).max(0.0)
        } else {
            0.0
        };

        let reason = if m.units_done >= thresh
            && stale_units >= thresh
            && !in_recent_tail
            && (age_since_good > 3600 || m.last_good_unit == 0)
        {
            Some(format!(
                "stagnant_units={}_age_s={}",
                stale_units,
                if age_since_good == u64::MAX { 99999 } else { age_since_good }
            ))
        } else if m.units_done >= 200 && rel_gain < 0.05 && !in_recent_tail {
            Some(format!(
                "low_marginal_gain={:.1}%_at_{}u",
                rel_gain * 100.0,
                m.units_done
            ))
        } else {
            None
        };

        if let Some(why) = reason {
            let mid = m.id.clone();
            if !dry_run {
                m.status = "PRUNED".to_string();
            }
            report.pruned_now.push((mid, why));
        }
    }

    for m in &st.missions {
        if m.status != "PRUNED" && m.status != "DONE" && m.units_done < m.units_total {
            let is_newly_pruned = dry_run && report.pruned_now.iter().any(|(id, _)| id == &m.id);
            if !is_newly_pruned {
                report.active_ids.push(m.id.clone());
            }
        }
    }

    if !dry_run && !report.pruned_now.is_empty() {
        st.updated_ts = now;
        save_opt_missions(workspace, &st)?;
    }
    Ok(report)
}

/// Restores `status = "ACTIVE"` for a specific mission ID or `"all"`, resetting its stagnation cursor.
pub fn unprune_missions(workspace: &Path, target: &str) -> Result<Vec<String>, String> {
    let mut st = load_or_seed_opt_missions(workspace);
    let tgt = target.trim();
    let mut restored = Vec::new();
    for m in &mut st.missions {
        if m.status == "PRUNED" && (tgt.is_empty() || tgt.eq_ignore_ascii_case("all") || m.id == tgt) {
            m.status = if m.units_done >= m.units_total {
                "DONE".into()
            } else {
                "ACTIVE".into()
            };
            m.last_good_unit = m.units_done;
            restored.push(m.id.clone());
        }
    }
    if !restored.is_empty() {
        st.updated_ts = now_secs();
        save_opt_missions(workspace, &st)?;
    }
    Ok(restored)
}

/// Runs `max_units` round-robin optimization steps across the 8 multi-week missions.
/// Skips `PRUNED` and `DONE` missions. Returns updated state, the highest-gain newly verified
/// `GoodResult` (if any), and compact summary.
pub fn advance_opt_missions(
    workspace: &Path,
    pool: &ParallelPool,
    max_units: usize,
) -> Result<(OptMissionsState, Option<GoodResult>, String), String> {
    let mut st = load_or_seed_opt_missions(workspace);
    let now = now_secs();
    let ws_fp = stackc::deep_io::compute_workspace_fingerprint(workspace);
    roll_opt_missions_if_needed(workspace, &mut st, now, &ws_fp);

    let n_miss = st.missions.len().max(1);
    let steps = max_units.clamp(1, 40);
    let t0 = Instant::now();
    let mut best_new_gr: Option<GoodResult> = None;
    let mut bandit = MissionBanditState::load_or_default(workspace);
    let mut mb_stream = DeepEntropyStream::from_hw_lhl("opt_mission_bandit");

    for step_i in 0..steps {
        let mut chosen: Option<usize> = None;
        let mut boosted_pipe_task_id: Option<String> = None;
        if st.total_units_run % 2 == 0 {
            let eligible_ids: Vec<String> = st
                .missions
                .iter()
                .filter(|m| m.status != "PRUNED" && m.status != "DONE" && m.units_done < m.units_total)
                .map(|m| m.id.clone())
                .collect();
            if let Some((pipe_tid, boosted_mid, _)) =
                stackc::deep_io::pick_pipe_mission_boost_from_disk(workspace, &eligible_ids)
            {
                if let Some(idx) = st.missions.iter().position(|m| {
                    m.id == boosted_mid
                        && m.status != "PRUNED"
                        && m.status != "DONE"
                        && m.units_done < m.units_total
                }) {
                    chosen = Some(idx);
                    boosted_pipe_task_id = Some(pipe_tid);
                }
            }
        }
        if chosen.is_none() {
            let mut rr_pick: Option<usize> = None;
            for off in 0..n_miss {
                let idx = (st.rr_cursor + off) % n_miss;
                let m = &st.missions[idx];
                if m.status != "PRUNED" && m.status != "DONE" && m.units_done < m.units_total {
                    rr_pick = Some(idx);
                    break;
                }
            }
            if let Some(rr_idx) = rr_pick {
                let eligible: Vec<(usize, &str)> = st
                    .missions
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.status != "PRUNED" && m.status != "DONE" && m.units_done < m.units_total)
                    .map(|(i, m)| (i, m.id.as_str()))
                    .collect();
                let pick = bandit.select_mission_thompson(&eligible, rr_idx, step_i + 1, &mut mb_stream);
                chosen = Some(pick);
                st.rr_cursor = (pick + 1) % n_miss;
            }
        }
        if chosen.is_none() && st.rolling {
            let roll_now = now_secs();
            if roll_opt_missions_if_needed(workspace, &mut st, roll_now, &ws_fp) {
                for off in 0..n_miss {
                    let idx = (st.rr_cursor + off) % n_miss;
                    let m = &st.missions[idx];
                    if m.status != "PRUNED" && m.status != "DONE" && m.units_done < m.units_total {
                        chosen = Some(idx);
                        st.rr_cursor = (idx + 1) % n_miss;
                        break;
                    }
                }
            }
        }
        let Some(mi) = chosen else {
            break;
        };

        let unit_idx = st.missions[mi].units_done;
        let eval_idx = unit_idx + st.epoch_gen.saturating_sub(1).saturating_mul(OPT_GEN_SEED_STRIDE);
        let unit_t0 = Instant::now();
        let ev = eval_mission_unit(&st.missions[mi], eval_idx, workspace, pool);
        let unit_ms = unit_t0.elapsed().as_secs_f64() * 1000.0;
        let m = &mut st.missions[mi];
        m.units_done += 1;
        if m.baseline_score == 0.0 && ev.score > 0.0 {
            m.baseline_score = ev.score;
        }
        let is_first_valid = m.good_results_found == 0 && ev.score > 0.0;
        let is_breakthrough = m.best_score > 0.0 && ev.score > m.best_score * 1.015;
        let imp_pct = if m.baseline_score > 0.0 {
            ((ev.score - m.baseline_score) * 100.0 / m.baseline_score).max(0.0)
        } else {
            0.0
        };
        if ev.score > m.best_score {
            m.best_score = ev.score;
            m.best_summary = ev.finding.clone();
        }
        m.status = if m.units_done >= m.units_total {
            "DONE".into()
        } else {
            "ACTIVE".into()
        };
        st.total_units_run += 1;

        let yielded_good = is_first_valid || is_breakthrough;
        bandit.record_outcome(&m.id, yielded_good, unit_ms);
        let eval_finding = ev.finding.clone();
        if yielded_good {
            let next_id = st.total_good_results + 1;
            if let Some(gr) = append_good_result(workspace, next_id, m, &ev, imp_pct) {
                m.good_results_found += 1;
                m.last_good_unit = m.units_done;
                st.total_good_results += 1;
                let replace = best_new_gr
                    .as_ref()
                    .map_or(true, |cur| gr.improvement_pct > cur.improvement_pct || cur.improvement_pct == 0.0);
                if replace {
                    best_new_gr = Some(gr);
                }
            }
        }
        if let Some(pipe_tid) = boosted_pipe_task_id {
            stackc::deep_io::append_pipe_dispatch_outcome_pending(
                workspace,
                &pipe_tid,
                yielded_good,
                &eval_finding,
            );
        }
    }

    st.updated_ts = now_secs();
    st.total_compute_ms += t0.elapsed().as_secs_f64() * 1000.0;
    let _ = bandit.save(workspace);
    save_opt_missions(workspace, &st)?;
    let compact = format_missions_compact(&st);
    Ok((st, best_new_gr, compact))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::record_good_result_entry;

    #[test]
    fn good_result_ids_stay_strictly_monotonic_even_with_repeated_next_id() {
        let dir = std::env::temp_dir().join(format!("stackc_good_ids_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let g1 = record_good_result_entry(
            &dir,
            49,
            "hf_vision_optics",
            "hf_vision_optics",
            71.0,
            4.0,
            "src/hf_vision.rs",
            "f1",
            "a1",
            "Y:hfvision(audit)",
        )
        .unwrap();
        let g2 = record_good_result_entry(
            &dir,
            49,
            "hf_vision_optics",
            "hf_vision_optics",
            72.0,
            5.0,
            "src/hf_vision.rs",
            "f2",
            "a2",
            "Y:hfvision(audit)",
        )
        .unwrap();
        let g3 = record_good_result_entry(
            &dir,
            49,
            "hf_vision_optics",
            "hf_vision_optics",
            73.0,
            6.0,
            "src/hf_vision.rs",
            "f3",
            "a3",
            "Y:hfvision(audit)",
        )
        .unwrap();

        assert_eq!(g1.id, 49);
        assert_eq!(g2.id, 50);
        assert_eq!(g3.id, 51);
        let _ = fs::remove_dir_all(&dir);
    }
}
