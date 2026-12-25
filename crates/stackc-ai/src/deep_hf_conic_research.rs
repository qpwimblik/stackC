//! Continuous Hyper-Focal & Conical Relationship Research for Optimal Ecstatica Engine
//! Implementation (`DEEP_CALC_HF_CONIC_RESEARCH.txt`, format `HFCR1`, strictly <= 8 KB).
//!
//! Continuously explores elliptic (`e < 1`), parabolic (`e ~ 1`), and hyperbolic (`e > 1`)
//! conic relationships, confocal dual-pole orthogonality, rational Bézier conic weights, and
//! conservative `ray_bounding_cone_reject` culling against live `HfTSplineSoA` /
//! `TSplineTileGrid` tile evaluation (`eval_tile_tspline_row4`).

use std::path::Path;
use std::time::Instant;

use stackc::compiler_facade::{altbt_swar, color3, hypersat, poly_swar};
use stackc::deep_io::{now_secs, read_text_lossy, sanitize_field, write_atomic_str};
use stackc::deep_neuro_math::{
    certified_conic_branch_and_bound, global_opt_propose_track_candidates,
    global_opt_record_track_outcome, swar21_pack_objectives, swar21_pareto_nondominated,
};
use stackc::ecstatica_core::{CameraFrame, FAR_VIEW_DIST};
use stackc::sae;
use stackc::hf_tspline_analytic::{eval_tile_tspline_row4, intersect_revolution_lathe_analytic};
use stackc::hf_tspline_core::{
    eval_hf_rational_conic_arc, hf_4d_glome_lift_4x_f32, hf_confocal_dual_pole_coords,
    hf_conic_from_eccentricity, hf_conic_polar_radius, ray_bounding_cone_reject,
    ray_bounding_cone_reject_4wide, HfTSplineDesc, HfTSplineSoA, TSplineMatTag, TSplinePatchKind,
    TSplineTileGrid,
};
use stackc::hyperfocal::{
    eval_hf_4d_glome_lighting_fast_f32, halton, hf_4d_glome_lift_f32, hf_select_quant_preset,
};

pub const HF_CONIC_RESEARCH_FILE: &str = "DEEP_CALC_HF_CONIC_RESEARCH.txt";
pub const HF_CONIC_MAX_BYTES: usize = 8 * 1024;
const MAX_PARETO: usize = 4;
const MAX_RECENT: usize = 4;

#[derive(Clone, Copy, Debug)]
pub struct HfConicCandidate {
    pub ecc: f32,
    pub half_angle_deg: f32,
    pub asinh_focus: f32,
    pub conic_weight_blend: f32,
    pub cone_pad: f32,
    pub curv_aa: f32,
}

#[derive(Clone, Debug, Default)]
pub struct HfConicParetoEntry {
    pub score: f64,
    pub ecc: f32,
    pub half_angle_deg: f32,
    pub asinh_focus: f32,
    pub conic_err: f64,
    pub cull_pct: f64,
    pub tile_us: f64,
    pub regime: String,
}

#[derive(Clone, Debug, Default)]
pub struct HfConicResearchSummary {
    pub exists: bool,
    pub runs: usize,
    pub evals_total: usize,
    pub updated_ts: u64,
    pub best_score: f64,
    pub best_ecc: f32,
    pub best_half_angle_deg: f32,
    pub best_asinh_focus: f32,
    pub best_cone_cull_pct: f64,
    pub best_conic_err: f64,
    pub best_tile_us: f64,
    pub regime: String,
    pub guidance: String,
    pub improved_delta: f64,
    pub bytes: usize,
}

struct StoredConicState {
    sum: HfConicResearchSummary,
    pareto: Vec<HfConicParetoEntry>,
    recent: Vec<String>,
}

fn regime_for_ecc(e: f32) -> &'static str {
    if e < 0.999 {
        "ELLIPTIC"
    } else if e <= 1.001 {
        "PARABOLIC"
    } else {
        "HYPERBOLIC"
    }
}

fn load_conic_state(ws: &Path) -> StoredConicState {
    let path = ws.join(HF_CONIC_RESEARCH_FILE);
    let mut sum = HfConicResearchSummary {
        regime: "HYPERBOLIC".to_string(),
        ..HfConicResearchSummary::default()
    };
    let mut pareto = Vec::new();
    let mut recent = Vec::new();
    let Some(txt) = read_text_lossy(&path) else {
        return StoredConicState { sum, pareto, recent };
    };
    sum.exists = true;
    sum.bytes = txt.len();
    for line in txt.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("HFCR1|") {
            for p in rest.split('|') {
                if let Some((k, v)) = p.split_once('=') {
                    match k {
                        "runs" => sum.runs = v.parse().unwrap_or(0),
                        "evals" => sum.evals_total = v.parse().unwrap_or(0),
                        "ts" => sum.updated_ts = v.parse().unwrap_or(0),
                        "best" => sum.best_score = v.parse().unwrap_or(0.0),
                        "ecc" => sum.best_ecc = v.parse().unwrap_or(0.0),
                        "ha" => sum.best_half_angle_deg = v.parse().unwrap_or(0.0),
                        "foc" => sum.best_asinh_focus = v.parse().unwrap_or(0.0),
                        "cull_pct" => sum.best_cone_cull_pct = v.parse().unwrap_or(0.0),
                        "err" => sum.best_conic_err = v.parse().unwrap_or(0.0),
                        "tile_us" => sum.best_tile_us = v.parse().unwrap_or(0.0),
                        "regime" => sum.regime = v.to_string(),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = tr.strip_prefix("GUIDANCE|") {
            sum.guidance = rest.trim().to_string();
        } else if let Some(rest) = tr.strip_prefix("PARETO|") {
            let mut pe = HfConicParetoEntry::default();
            for p in rest.split('|') {
                if let Some((k, v)) = p.split_once('=') {
                    match k {
                        "score" => pe.score = v.parse().unwrap_or(0.0),
                        "ecc" => pe.ecc = v.parse().unwrap_or(0.0),
                        "ha" => pe.half_angle_deg = v.parse().unwrap_or(0.0),
                        "foc" => pe.asinh_focus = v.parse().unwrap_or(0.0),
                        "err" => pe.conic_err = v.parse().unwrap_or(0.0),
                        "cull" => pe.cull_pct = v.parse().unwrap_or(0.0),
                        "us" => pe.tile_us = v.parse().unwrap_or(0.0),
                        "reg" => pe.regime = v.to_string(),
                        _ => {}
                    }
                }
            }
            if pe.score > 0.0 {
                pareto.push(pe);
            }
        } else if let Some(rest) = tr.strip_prefix("NOTE|") {
            recent.push(rest.trim().to_string());
        }
    }
    StoredConicState { sum, pareto, recent }
}

fn eval_candidate_conic_and_ecstatica(c: &HfConicCandidate) -> (f64, f64, f64, f64, bool) {
    let ha_rad = c.half_angle_deg.to_radians();
    let cp = hf_conic_from_eccentricity(c.ecc, 1.0, ha_rad, c.asinh_focus);

    // 1. Conic rational Bézier arc + confocal dual-pole accuracy check
    let cos_h = ha_rad.cos().max(0.12);
    let sin_h = ha_rad.sin().max(0.12);
    let p0 = [cos_h, -sin_h, 0.0];
    let p1 = [1.0 / cos_h, 0.0, 0.0];
    let p2 = [cos_h, sin_h, 0.0];
    let w = (cp.rational_w * (1.0 - 0.15 * c.conic_weight_blend)
        + ha_rad.cos().max(0.08) * 0.15 * c.conic_weight_blend)
        .clamp(0.05, 3.4);

    let mut conic_err = 0.0_f64;
    let mut pole_sum = 0.0_f64;
    for s in 0..=8usize {
        let t = (s as f32) / 8.0;
        let (pt, tan, curv) = eval_hf_rational_conic_arc(p0, p1, p2, w, t);
        let r_ref = (pt[0] * pt[0] + pt[1] * pt[1]).sqrt();
        if cp.eccentricity < 0.999 {
            conic_err += (r_ref as f64 - 1.0).abs();
        }
        let tan_n = (tan[0] * tan[0] + tan[1] * tan[1] + tan[2] * tan[2]).sqrt();
        conic_err += (tan_n as f64 - 1.0).abs() + if curv.is_finite() { 0.0 } else { 1.0 };

        let (r1, r2, xi, eta) = hf_confocal_dual_pole_coords(pt[0], pt[1], cp.focal_c.min(0.92));
        let _rp = hf_conic_polar_radius(cp.semi_latus_p, cp.eccentricity, eta);
        if !xi.is_finite() || !eta.is_finite() || !r1.is_finite() || !r2.is_finite() {
            conic_err += 1.0;
        } else {
            pole_sum += (r1 + r2) as f64;
        }
    }
    conic_err = (conic_err / 9.0) + if pole_sum > 0.0 { 0.0 } else { 1.0 };

    // 1b. 4D Glome S^3 conformal lift & Hopf S^2 lighting invariant check
    let g_pts = [
        [0.4 * c.ecc, 0.7, -0.35],
        [-0.55, 0.9 + 0.1 * c.asinh_focus, 0.42],
        [0.18, 1.25, 0.65],
        [-0.28, 0.35, -0.82],
    ];
    let q4 = hf_4d_glome_lift_4x_f32(&g_pts, [0.0, 0.7, 0.0], c.asinh_focus);
    let mut glome_err = 0.0_f64;
    for q in &q4 {
        let n2 = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) as f64;
        glome_err += (n2 - 1.0).abs();
    }
    let gl_smp = eval_hf_4d_glome_lighting_fast_f32(
        g_pts[0],
        [0.0, 1.0, 0.0],
        [0.0, 0.2, 0.98],
        [0.5, 0.8, 0.3],
        [0.0, 0.7, 0.0],
        c.ecc,
        c.asinh_focus,
        true,
    );
    if !gl_smp.geodesic_wrap.is_finite()
        || !gl_smp.conjugate_caustic.is_finite()
        || !gl_smp.hopf_tint[0].is_finite()
    {
        glome_err += 1.0;
    }
    conic_err += glome_err * 0.25;

    // 2. Live Ecstatica HfTSplineSoA + 4-wide bounding cone reject + row4 tile benchmark
    let mut soa = HfTSplineSoA::with_capacity(3);
    soa.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.0, 1.4, 0.0],
        radii: [0.18, 0.28, 0.44, 0.62],
        cross_shape: [1.0, 1.0, 0.06, 0.03],
        ecc: c.ecc,
        focus: c.asinh_focus,
        tjunc: 0.42,
        blend_group: 1,
        blend_k: 0.12,
        mat: TSplineMatTag::TunicFabric,
        ..HfTSplineDesc::default()
    });
    soa.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [-0.25, 0.6, 0.12],
        cp1: [-0.08, 0.9, 0.22],
        cp2: [0.12, 1.15, 0.14],
        cp3: [0.32, 1.35, -0.05],
        radii: [0.07, 0.08, 0.06, 0.04],
        ecc: c.ecc,
        focus: c.asinh_focus,
        tjunc: 0.35,
        blend_group: 1,
        blend_k: 0.08,
        mat: TSplineMatTag::SkinSss,
        spine_tension: 0.35,
        ..HfTSplineDesc::default()
    });

    let cam = CameraFrame::build([0.0, 0.9, 3.2], [0.0, 0.7, 0.0], 45.0, 64, 64);
    let mut grid = TSplineTileGrid::new(64, 64);
    grid.bin_tsplines(&cam, &soa, c.ecc, c.asinh_focus);

    let slope = (0.62 - 0.18) / 1.4;
    let apex = [0.0, 0.0, 0.0];
    let axis = [0.0, 1.0, 0.0];
    let pad = 0.18 + c.cone_pad;
    let mut tested = 0usize;
    let mut rejected = 0usize;
    let mut false_reject = false;

    let t0 = Instant::now();
    for py in (4..60).step_by(2) {
        let mut px = 4usize;
        while px + 6 < 60 {
            let rds = [
                cam.ray_dir_px(px, py),
                cam.ray_dir_px(px + 2, py),
                cam.ray_dir_px(px + 4, py),
                cam.ray_dir_px(px + 6, py),
            ];
            tested += 4;
            let rej_mask = ray_bounding_cone_reject_4wide(
                cam.eye,
                &rds,
                &[FAR_VIEW_DIST; 4],
                apex,
                axis,
                slope,
                1.4,
                pad,
            );
            let mut rm = rej_mask;
            while rm != 0 {
                let lane = rm.trailing_zeros() as usize;
                rm &= rm - 1;
                rejected += 1;
                if intersect_revolution_lathe_analytic(cam.eye, rds[lane], FAR_VIEW_DIST, &soa, 0).is_some() {
                    false_reject = true;
                }
            }
            px += 8;
        }
        while px < 60 {
            let rd = cam.ray_dir_px(px, py);
            tested += 1;
            if ray_bounding_cone_reject(cam.eye, rd, FAR_VIEW_DIST, apex, axis, slope, 1.4, pad) {
                rejected += 1;
                if intersect_revolution_lathe_analytic(cam.eye, rd, FAR_VIEW_DIST, &soa, 0).is_some() {
                    false_reject = true;
                }
            }
            px += 2;
        }
    }
    let tid = 0usize;
    let mut rds = [[0.0_f32; 3]; 4];
    for lane in 0..4 {
        rds[lane] = cam.ray_dir_px(28 + lane, 32);
    }
    let _row = eval_tile_tspline_row4(
        cam.eye,
        &rds,
        &[FAR_VIEW_DIST; 4],
        0x0F,
        0xFFFF,
        tid.min(grid.tile_counts.len().saturating_sub(1)),
        &soa,
        &grid,
        c.ecc,
        c.asinh_focus,
    );
    let tile_us = (t0.elapsed().as_secs_f64() * 1e6).max(1.0);
    let cull_pct = (rejected as f64) * 100.0 / (tested.max(1) as f64);

    let sound_bonus = if false_reject { -50.0 } else { 40.0 };
    let err_term = (35.0 / (1.0 + conic_err * 8.0)).clamp(0.0, 35.0);
    let cull_term = (cull_pct * 0.28).clamp(0.0, 22.0);
    let speed_term = (18.0 / (1.0 + tile_us / 180.0)).clamp(0.0, 18.0);
    let score = (sound_bonus + err_term + cull_term + speed_term).max(0.0);
    (score, conic_err, cull_pct, tile_us, false_reject)
}

/// Executes one compact research step exploring hyper-focal + conic Ecstatica implementations
/// using `RlsLinUcb` + `S^3` geodesic pre-screening, `SWAR21` Pareto basins, and certified conic BnB.
pub fn run_hf_conic_research_step(
    workspace: &Path,
    cands: usize,
) -> Result<HfConicResearchSummary, String> {
    const CONIC_RANGES: [(f64, f64); 6] = [
        (0.35, 2.65),
        (12.0, 74.0),
        (0.60, 2.80),
        (0.0, 1.0),
        (0.03, 0.20),
        (0.30, 1.20),
    ];
    let mut st = load_conic_state(workspace);
    let prev_best = st.sum.best_score;
    let n_cands = cands.clamp(8, 32);
    let seed_off = (st.sum.evals_total + 17) as usize;

    let mut run_best = HfConicParetoEntry::default();
    for e in st.pareto.iter().rev() {
        let g_seed = [e.ecc as f64, e.half_angle_deg as f64, e.asinh_focus as f64, 0.5, 0.08, 0.7];
        global_opt_record_track_outcome(
            "hf_conic",
            &g_seed,
            &CONIC_RANGES,
            e.score,
            [
                (e.cull_pct / 100.0).clamp(0.0, 1.0),
                (1.0 / (1.0 + e.conic_err * 8.0)).clamp(0.0, 1.0),
                (1.0 / (1.0 + e.tile_us / 180.0)).clamp(0.0, 1.0),
            ],
        );
    }

    let seed_g = st.pareto.first().map_or([1.45, 28.0, 1.4, 0.5, 0.08, 0.7], |e| {
        [e.ecc as f64, e.half_angle_deg as f64, e.asinh_focus as f64, 0.5, 0.08, 0.7]
    });
    let mut g_pool = global_opt_propose_track_candidates(
        "hf_conic",
        &seed_g,
        &CONIC_RANGES,
        &[],
        seed_off,
        48,
        n_cands.saturating_sub(1).max(1),
    );

    // Certified Lipschitz Conic Branch-and-Bound over active (ecc, half_angle, asinh_focus) subspace.
    let bnb_ranges = [
        CONIC_RANGES[0],
        CONIC_RANGES[1],
        CONIC_RANGES[2],
        (seed_g[3], seed_g[3]),
        (seed_g[4], seed_g[4]),
        (seed_g[5], seed_g[5]),
    ];
    let bnb = certified_conic_branch_and_bound(&bnb_ranges, 0.35, 36, 0.02, |p| {
        let ha = (p[1] as f32).to_radians();
        let params = hf_conic_from_eccentricity(p[0] as f32, 1.0, ha, p[2] as f32);
        let (pt, _, _) = eval_hf_rational_conic_arc(
            [ha.cos(), -ha.sin(), 0.0],
            [1.0 / ha.cos().max(0.25), 0.0, 0.0],
            [ha.cos(), ha.sin(), 0.0],
            params.rational_w,
            0.5,
        );
        let radius_ok = (pt[0].hypot(pt[1]) - 0.95).abs() as f64;
        let cull_est = (1.0 - (p[1] - 12.0) / 72.0).clamp(0.15, 0.95);
        (0.60 * cull_est + 0.40 / (1.0 + radius_ok * 4.0)).clamp(0.0, 1.0)
    });
    g_pool.push(bnb.best_point);

    for (k, gp) in g_pool.into_iter().take(n_cands).enumerate() {
        let s = seed_off + k;
        let cand = HfConicCandidate {
            ecc: (gp[0] as f32).clamp(0.35, 2.65),
            half_angle_deg: (gp[1] as f32).clamp(12.0, 74.0),
            asinh_focus: (gp[2] as f32).clamp(0.60, 2.80),
            conic_weight_blend: ((gp[3] + 0.25 * halton(s, 7)).fract() as f32).clamp(0.0, 1.0),
            cone_pad: (gp[4] as f32).clamp(0.03, 0.20),
            curv_aa: (gp[5] as f32).clamp(0.30, 1.20),
        };
        let (score, err, cull_pct, tile_us, _false_reject) = eval_candidate_conic_and_ecstatica(&cand);
        let reg = regime_for_ecc(cand.ecc).to_string();
        global_opt_record_track_outcome(
            "hf_conic",
            &[
                cand.ecc as f64,
                cand.half_angle_deg as f64,
                cand.asinh_focus as f64,
                cand.conic_weight_blend as f64,
                cand.cone_pad as f64,
                cand.curv_aa as f64,
            ],
            &CONIC_RANGES,
            score,
            [
                (cull_pct / 100.0).clamp(0.0, 1.0),
                (1.0 / (1.0 + err * 8.0)).clamp(0.0, 1.0),
                (1.0 / (1.0 + tile_us / 180.0)).clamp(0.0, 1.0),
            ],
        );
        if score > run_best.score {
            run_best = HfConicParetoEntry {
                score,
                ecc: cand.ecc,
                half_angle_deg: cand.half_angle_deg,
                asinh_focus: cand.asinh_focus,
                conic_err: err,
                cull_pct,
                tile_us,
                regime: reg.clone(),
            };
        }
        st.pareto.push(HfConicParetoEntry {
            score,
            ecc: cand.ecc,
            half_angle_deg: cand.half_angle_deg,
            asinh_focus: cand.asinh_focus,
            conic_err: err,
            cull_pct,
            tile_us,
            regime: reg,
        });
    }

    st.pareto.dedup_by(|a, b| (a.ecc - b.ecc).abs() < 0.02 && (a.asinh_focus - b.asinh_focus).abs() < 0.03);
    let p_keys: Vec<u64> = st
        .pareto
        .iter()
        .map(|e| {
            swar21_pack_objectives(
                (e.cull_pct / 100.0).clamp(0.0, 1.0),
                (1.0 / (1.0 + e.conic_err * 8.0)).clamp(0.0, 1.0),
                (1.0 / (1.0 + e.tile_us / 180.0)).clamp(0.0, 1.0),
            )
        })
        .collect();
    let p_nd = swar21_pareto_nondominated(&p_keys);
    let mut order: Vec<usize> = (0..st.pareto.len()).collect();
    order.sort_by(|&ia, &ib| {
        p_nd[ib]
            .cmp(&p_nd[ia])
            .then_with(|| st.pareto[ib].score.total_cmp(&st.pareto[ia].score))
    });
    order.truncate(MAX_PARETO);
    let mut next_pareto = Vec::with_capacity(order.len());
    for idx in order {
        next_pareto.push(st.pareto[idx].clone());
    }
    next_pareto.sort_by(|a, b| b.score.total_cmp(&a.score));
    st.pareto = next_pareto;

    st.sum.runs += 1;
    st.sum.evals_total += n_cands;
    st.sum.updated_ts = now_secs();
    if let Some(top) = st.pareto.first() {
        st.sum.improved_delta = (top.score - prev_best).max(0.0);
        st.sum.best_score = top.score;
        st.sum.best_ecc = top.ecc;
        st.sum.best_half_angle_deg = top.half_angle_deg;
        st.sum.best_asinh_focus = top.asinh_focus;
        st.sum.best_cone_cull_pct = top.cull_pct;
        st.sum.best_conic_err = top.conic_err;
        st.sum.best_tile_us = top.tile_us;
        st.sum.regime = top.regime.clone();
    }
    st.sum.guidance = format!(
        "Conic {} (e={:.3}, ha={:.1}deg, f={:.2}): cone_cull={:.1}% conic_err={:.4} tile={:.1}us",
        st.sum.regime,
        st.sum.best_ecc,
        st.sum.best_half_angle_deg,
        st.sum.best_asinh_focus,
        st.sum.best_cone_cull_pct,
        st.sum.best_conic_err,
        st.sum.best_tile_us
    );

    let note = format!(
        "run={} best={:.2} e={:.3} ha={:.1} cull={:.1}% err={:.4} us={:.1}",
        st.sum.runs,
        run_best.score,
        run_best.ecc,
        run_best.half_angle_deg,
        run_best.cull_pct,
        run_best.conic_err,
        run_best.tile_us
    );
    st.recent.push(note);
    while st.recent.len() > MAX_RECENT {
        st.recent.remove(0);
    }

    let render = |p: &[HfConicParetoEntry], r: &[String]| -> String {
        let mut out = Vec::with_capacity(14);
        out.push("# sc_top_runs_deep_calc Hyper-Focal & Conical Ecstatica Research (HFCR1, <=8KB)".into());
        out.push(format!(
            "HFCR1|runs={}|evals={}|ts={}|best={:.3}|ecc={:.4}|ha={:.2}|foc={:.3}|cull_pct={:.2}|err={:.5}|tile_us={:.2}|regime={}",
            st.sum.runs,
            st.sum.evals_total,
            st.sum.updated_ts,
            st.sum.best_score,
            st.sum.best_ecc,
            st.sum.best_half_angle_deg,
            st.sum.best_asinh_focus,
            st.sum.best_cone_cull_pct,
            st.sum.best_conic_err,
            st.sum.best_tile_us,
            sanitize_field(&st.sum.regime),
        ));
        out.push(format!("GUIDANCE|{}", sanitize_field(&st.sum.guidance)));
        for pe in p {
            out.push(format!(
                "PARETO|score={:.3}|ecc={:.4}|ha={:.2}|foc={:.3}|err={:.5}|cull={:.2}|us={:.2}|reg={}",
                pe.score, pe.ecc, pe.half_angle_deg, pe.asinh_focus, pe.conic_err, pe.cull_pct, pe.tile_us, pe.regime
            ));
        }
        for nline in r {
            out.push(format!("NOTE|{}", sanitize_field(nline)));
        }
        out.join("\n") + "\n"
    };

    let mut content = render(&st.pareto, &st.recent);
    while st.recent.len() > 1 && content.len() > HF_CONIC_MAX_BYTES {
        st.recent.remove(0);
        content = render(&st.pareto, &st.recent);
    }
    write_atomic_str(&workspace.join(HF_CONIC_RESEARCH_FILE), &content)?;
    st.sum.exists = true;
    st.sum.bytes = content.len();
    Ok(st.sum)
}

#[derive(Clone, Copy, Debug)]
pub struct SolverPhaseProbe {
    pub ok: bool,
    pub rand150_ms: f64,
    pub c3_rand150_ms: f64,
    pub php6_ms: f64,
    pub php6_conflicts: usize,
    pub php6_props: usize,
    pub php6_props_per_conflict: f64,
    pub xor120_ms: f64,
    pub k4_bridge_ok: bool,
    pub k4_bridge_ms: f64,
    pub day4_phase_score: f64,
    pub cull_neg: u64,
    pub pow2_s34_ok: bool,
    pub altbt_gray_ok: bool,
}

/// Probes HyperSAT, ChromaSAT, `k4_bridge` D2C graph solving, Day-3 `s=34` zero-div SWAR packing, AltBT Gray, and frustum culling together.
pub fn eval_solver_phase_transition_probe() -> SolverPhaseProbe {
    let hs_sat = hypersat::solve_text("preset=rand150", "auto", true);
    let hs_unsat = hypersat::solve_text("preset=php6", "cdcl", true);
    let hs_xor = hypersat::solve_text("preset=xor120", "cdcl", true);
    let c3_sat = color3::solve_3sat_via_color3("preset=rand150");
    let t_k4 = Instant::now();
    let k4_pkt = sae::sc_graph_solve("preset=k4_bridge");
    let k4_bridge_ms = t_k4.elapsed().as_secs_f64() * 1000.0;
    let k4_bridge_ok = sae::sc_graph_get(&k4_pkt, "ok") == "true";
    let planes = [
        [1.0_f32, 0.0, 0.0, 4.0],
        [-1.0, 0.0, 0.0, 4.0],
        [0.0, 1.0, 0.0, 4.0],
        [0.0, -1.0, 0.0, 4.0],
        [0.0, 0.0, 1.0, 4.0],
        [0.0, 0.0, -1.0, 4.0],
    ];
    let mut cx = [0.0_f32; 64];
    cx[63] = 20.0;
    let bt = altbt_swar::frustum_cull_spheres_64(&planes, &cx, &[0.0; 64], &[0.0; 64], &[0.5; 64]);
    let cull_neg = (bt.neg >> 63) & 1;
    let w21 = 0x1122_3344_5512_0415u64 & altbt_swar::ALTBT_ALL63 & !altbt_swar::ALTBT_M2;
    let swar_ok = poly_swar::poly8_snake_enc8(poly_swar::poly8_snake_dec8(0xFF00_FEDC_BA98_7654)) == 0xFF00_FEDC_BA98_7654
        && poly_swar::poly4_snake_enc16(poly_swar::poly4_snake_dec16(0xFEDC_BA98_7654_3210)) == 0xFEDC_BA98_7654_3210
        && altbt_swar::swar_gray_dec(altbt_swar::swar_gray_enc(w21)) == w21;
    let pow2_s34_ok = poly_swar::poly_pn_dec_pow2(5, poly_swar::poly_pn_enc_pow2(5, 19, 27)) == (19, 27);
    let altbt_gray_ok = altbt_swar::gray_dec(0, altbt_swar::gray_enc(0, 2879)) == 2879
        && altbt_swar::gray_dec(1, altbt_swar::gray_enc(1, 2879)) == 2879;
    let ok = hs_sat.ok
        && hs_sat.verdict == "SAT"
        && hs_unsat.verdict == "UNSAT"
        && hs_xor.ok
        && hs_xor.verdict == "SAT"
        && c3_sat.ok
        && c3_sat.verdict == "SAT"
        && k4_bridge_ok
        && (bt.pos & 1) != 0
        && cull_neg == 1
        && swar_ok
        && pow2_s34_ok
        && altbt_gray_ok;
    let php6_props_per_conflict = (hs_unsat.propagations as f64) / (hs_unsat.conflicts.max(1) as f64);
    let day4_phase_score = if ok { 100.0 / (k4_bridge_ms + 0.25) } else { 0.0 };
    SolverPhaseProbe {
        ok,
        rand150_ms: hs_sat.elapsed_ms,
        c3_rand150_ms: c3_sat.elapsed_ms,
        php6_ms: hs_unsat.elapsed_ms,
        php6_conflicts: hs_unsat.conflicts,
        php6_props: hs_unsat.propagations,
        php6_props_per_conflict,
        xor120_ms: hs_xor.elapsed_ms,
        k4_bridge_ok,
        k4_bridge_ms,
        day4_phase_score,
        cull_neg,
        pow2_s34_ok,
        altbt_gray_ok,
    }
}

/// Benchmarks 4D Glome `S^3` SIMD lift, confocal/conic arcs, and 4-wide cone culling parity (`Y:conic_opt`).
pub fn run_conic_opt_benchmark(workspace: &Path, mode: &str) -> String {
    let sample_pts: [[f32; 3]; 4] = [
        [0.45, 0.85, -0.32],
        [-0.72, 1.15, 0.48],
        [1.10, -0.25, 0.92],
        [-0.18, 0.62, -1.04],
    ];
    let origin = [0.0_f32, 0.7, 0.0];
    let q_preset = hf_select_quant_preset(4);
    let focus = q_preset.focus;

    let t0 = Instant::now();
    let mut simd_acc = 0.0_f32;
    for _ in 0..1024usize {
        let batch = std::hint::black_box(sample_pts);
        let qs = hf_4d_glome_lift_4x_f32(&batch, origin, focus);
        simd_acc += qs[0][3] + qs[1][3] + qs[2][3] + qs[3][3];
    }
    let simd_us = (t0.elapsed().as_secs_f64() * 1e6).max(0.1);
    let _ = std::hint::black_box(simd_acc);

    let t1 = Instant::now();
    let mut scalar_acc = 0.0_f32;
    for _ in 0..1024usize {
        let batch = std::hint::black_box(sample_pts);
        for p in &batch {
            let q = hf_4d_glome_lift_f32(*p, origin, focus);
            scalar_acc += q[3];
        }
    }
    let scalar_us = (t1.elapsed().as_secs_f64() * 1e6).max(0.1);
    let _ = std::hint::black_box(scalar_acc);

    let q4 = hf_4d_glome_lift_4x_f32(&sample_pts, origin, focus);
    let mut s3_err = 0.0_f32;
    let mut simd_parity = 0.0_f32;
    for i in 0..4usize {
        let n2 = q4[i][0] * q4[i][0] + q4[i][1] * q4[i][1] + q4[i][2] * q4[i][2] + q4[i][3] * q4[i][3];
        s3_err = s3_err.max((n2 - 1.0).abs());
        let q1 = hf_4d_glome_lift_f32(sample_pts[i], origin, focus);
        for c in 0..4usize {
            simd_parity = simd_parity.max((q4[i][c] - q1[c]).abs());
        }
    }

    let cam = CameraFrame::build([0.0, 0.9, 3.2], [0.0, 0.7, 0.0], 45.0, 64, 64);
    let mut mismatches = 0usize;
    let mut tested = 0usize;
    let mut rejected = 0usize;
    let apex = [0.0, 0.0, 0.0];
    let axis = [0.0, 1.0, 0.0];
    for py in (4..60).step_by(2) {
        let mut px = 4usize;
        while px + 6 < 60 {
            let rds = [
                cam.ray_dir_px(px, py),
                cam.ray_dir_px(px + 2, py),
                cam.ray_dir_px(px + 4, py),
                cam.ray_dir_px(px + 6, py),
            ];
            let m4 = ray_bounding_cone_reject_4wide(cam.eye, &rds, &[FAR_VIEW_DIST; 4], apex, axis, 0.314, 1.4, 0.24);
            for lane in 0..4usize {
                let rs = ray_bounding_cone_reject(cam.eye, rds[lane], FAR_VIEW_DIST, apex, axis, 0.314, 1.4, 0.24);
                let r4 = ((m4 >> lane) & 1) != 0;
                if rs != r4 {
                    mismatches += 1;
                }
                if r4 {
                    rejected += 1;
                }
                tested += 1;
            }
            px += 8;
        }
    }

    let mode_l = mode.trim().to_ascii_lowercase();
    let step_note = match mode_l.as_str() {
        "" | "all" | "step" | "bench" => match run_hf_conic_research_step(workspace, 16) {
            Ok(s) => format!(
                "best={:.2}|e={:.4}|reg={}|tile={:.1}us|cull={:.1}%",
                s.best_score, s.best_ecc, s.regime, s.best_tile_us, s.best_cone_cull_pct
            ),
            Err(e) => format!("err={}", e),
        },
        _ => "step=skip".to_string(),
    };
    let sp_opt = match mode_l.as_str() {
        "" | "all" | "solver" | "bench" => Some(eval_solver_phase_transition_probe()),
        _ => None,
    };
    let solver_ok = sp_opt.map(|s| s.ok).unwrap_or(true);
    let ok = s3_err < 1e-4 && simd_parity < 1e-5 && mismatches == 0 && solver_ok && !step_note.starts_with("err=");
    let speedup = (scalar_us / simd_us).clamp(0.1, 25.0);
    let cull_pct = (rejected as f64) * 100.0 / (tested.max(1) as f64);
    let solver_suffix = match sp_opt {
        Some(sp) => format!(
            "|sat150={:.2}ms|c3_150={:.2}ms|php6={:.2}ms({}c)|xor120={:.2}ms|k4b={:.2}ms(s={:.1})|p6_ppc={:.1}|pow2_s34={}|gray23={}",
            sp.rand150_ms,
            sp.c3_rand150_ms,
            sp.php6_ms,
            sp.php6_conflicts,
            sp.xor120_ms,
            sp.k4_bridge_ms,
            sp.day4_phase_score,
            sp.php6_props_per_conflict,
            if sp.pow2_s34_ok { "OK" } else { "ERR" },
            if sp.altbt_gray_ok { "OK" } else { "ERR" },
        ),
        None => String::new(),
    };
    format!(
        "CONIC_OPT|{}|glome_4x={:.1}us({:.2}x)|s3_err={:.2e}|simd_diff={:.2e}|cone_4w_cull={:.1}%|mismatch={}|qdim{}_{}b(e={:.2},g={:.2}x)|{}{}",
        if ok { "OK" } else { "ERR" },
        simd_us,
        speedup,
        s3_err,
        simd_parity,
        cull_pct,
        mismatches,
        q_preset.dim,
        q_preset.bits,
        q_preset.ecc,
        q_preset.gain,
        step_note,
        solver_suffix
    )
}

pub fn read_hf_conic_summary(workspace: &Path) -> HfConicResearchSummary {
    load_conic_state(workspace).sum
}

pub fn format_hf_conic_compact(s: &HfConicResearchSummary) -> String {
    if !s.exists {
        return "runs=0|status=PENDING".to_string();
    }
    format!(
        "runs={}|evals={}|best={:.2}|e={:.3}({})|cull={:.1}%|err={:.4}|tile={:.1}us|{}B",
        s.runs,
        s.evals_total,
        s.best_score,
        s.best_ecc,
        s.regime,
        s.best_cone_cull_pct,
        s.best_conic_err,
        s.best_tile_us,
        s.bytes
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use stackc::deep_io::{push_quantized_f32_i8, read_compressed_bin, read_quantized_f32_i8, write_compressed_bin};
    use stackc::deep_log_pruner::{prune_orphan_temp_files, prune_orphan_temp_files_min_age};
    use crate::deep_sota_research::{eval_net_window, NET_WINDOW_CADENCE_SECS, NET_WINDOW_DURATION_SECS};
    use std::fs;

    #[test]
    fn test_hf_conic_math_and_ray_cone_soundness() {
        let p_ell = hf_conic_from_eccentricity(0.6, 1.0, std::f32::consts::FRAC_PI_4, 1.25);
        assert!(p_ell.rational_w < 1.0 && p_ell.rational_w > 0.5);
        let p_hyp = hf_conic_from_eccentricity(1.6, 1.0, std::f32::consts::FRAC_PI_4, 1.25);
        assert!(p_hyp.rational_w > 1.0);

        let ha = 0.6_f32;
        let (pt, tan, curv) = eval_hf_rational_conic_arc(
            [ha.cos(), -ha.sin(), 0.0],
            [1.0 / ha.cos(), 0.0, 0.0],
            [ha.cos(), ha.sin(), 0.0],
            ha.cos(),
            0.5,
        );
        let r = (pt[0] * pt[0] + pt[1] * pt[1]).sqrt();
        assert!((r - 1.0).abs() < 1e-4, "quarter-arc radius error: {r}");
        assert!((curv - 1.0).abs() < 0.05, "unit circle curvature error: {curv}");
        let tl = (tan[0] * tan[0] + tan[1] * tan[1]).sqrt();
        assert!((tl - 1.0).abs() < 1e-4);

        let (r1, r2, xi, eta) = hf_confocal_dual_pole_coords(1.0, 0.0, 0.6);
        assert!((r1 + r2 - 2.0).abs() < 1e-5);
        assert!(xi.is_finite() && eta.is_finite());
        let pr = hf_conic_polar_radius(0.64, 0.6, 0.0);
        assert!((pr - 0.4).abs() < 1e-4);

        let hit_ray = !ray_bounding_cone_reject(
            [0.0, 0.7, 3.0],
            [0.0, 0.0, -1.0],
            50.0,
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            0.35,
            1.4,
            0.20,
        );
        assert!(hit_ray);
        let miss_ray = ray_bounding_cone_reject(
            [2.5, 0.7, 3.0],
            [0.0, 0.0, -1.0],
            50.0,
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            0.35,
            1.4,
            0.20,
        );
        assert!(miss_ray);
    }

    #[test]
    fn test_4d_glome_4x_simd_parity_and_s3_norm() {
        let pts = [
            [0.45_f32, 0.85, -0.32],
            [-0.72, 1.15, 0.48],
            [1.10, -0.25, 0.92],
            [-0.18, 0.62, -1.04],
        ];
        let origin = [0.0_f32, 0.7, 0.0];
        let q4 = hf_4d_glome_lift_4x_f32(&pts, origin, 1.35);
        for (i, q) in q4.iter().enumerate() {
            let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
            assert!((n2 - 1.0).abs() < 1e-5, "4D glome S^3 norm departed: {}", n2);
            let q1 = hf_4d_glome_lift_f32(pts[i], origin, 1.35);
            for c in 0..4usize {
                assert!((q[c] - q1[c]).abs() < 1e-5, "SIMD/scalar mismatch at ({},{})", i, c);
            }
        }
        let s = eval_hf_4d_glome_lighting_fast_f32(
            pts[0],
            [0.0, 1.0, 0.0],
            [0.0, 0.2, 0.98],
            [0.5, 0.8, 0.3],
            origin,
            1.6,
            1.35,
            true,
        );
        assert!(s.geodesic_wrap.is_finite() && (0.0..=1.0).contains(&s.geodesic_wrap));
        assert!(s.hopf_tint.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_ray_bounding_cone_reject_4wide_exact_scalar_parity() {
        let cam = CameraFrame::build([0.0, 0.9, 3.2], [0.0, 0.7, 0.0], 45.0, 32, 32);
        let apex = [0.0_f32, 0.0, 0.0];
        let axis = [0.0_f32, 1.0, 0.0];
        for py in (2..30).step_by(2) {
            let mut px = 2usize;
            while px + 3 < 30 {
                let rds = [
                    cam.ray_dir_px(px, py),
                    cam.ray_dir_px(px + 1, py),
                    cam.ray_dir_px(px + 2, py),
                    cam.ray_dir_px(px + 3, py),
                ];
                let m4 = ray_bounding_cone_reject_4wide(
                    cam.eye,
                    &rds,
                    &[FAR_VIEW_DIST; 4],
                    apex,
                    axis,
                    0.35,
                    1.4,
                    0.20,
                );
                for lane in 0..4usize {
                    let rs = ray_bounding_cone_reject(
                        cam.eye,
                        rds[lane],
                        FAR_VIEW_DIST,
                        apex,
                        axis,
                        0.35,
                        1.4,
                        0.20,
                    );
                    let r4 = ((m4 >> lane) & 1) != 0;
                    assert_eq!(r4, rs, "4-wide cone reject mismatch at ({},{})", px + lane, py);
                }
                px += 4;
            }
        }
    }

    #[test]
    fn test_20min_per_7hour_internet_window_gating() {
        let cad = NET_WINDOW_CADENCE_SECS; // 25200 (7h)
        let dur = NET_WINDOW_DURATION_SECS; // 1200 (20m)
        assert_eq!(cad, 25200);
        assert_eq!(dur, 1200);

        let t0 = 1_700_000_000_u64;
        let w0 = eval_net_window(t0, 0, 0, cad, dur);
        assert!(w0.open);
        assert_eq!(w0.window_start, t0);
        assert_eq!(w0.remaining_secs, 1200);

        let w_mid = eval_net_window(t0 + 600, t0, 1, cad, dur);
        assert!(w_mid.open);
        assert_eq!(w_mid.remaining_secs, 600);

        let w_closed = eval_net_window(t0 + 1200, t0, 2, cad, dur);
        assert!(!w_closed.open);
        assert_eq!(w_closed.next_open_in_secs, 24000);

        let w_almost = eval_net_window(t0 + 25199, t0, 2, cad, dur);
        assert!(!w_almost.open);
        assert_eq!(w_almost.next_open_in_secs, 1);

        let w_reopen = eval_net_window(t0 + 25200, t0, 2, cad, dur);
        assert!(w_reopen.open);
        assert_eq!(w_reopen.queries_in_window, 0);
    }

    #[test]
    fn test_compressed_quantized_storage_and_tmp_cleanup() {
        let dir = std::env::temp_dir().join(format!("dc_compact_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");

        let mut floats = vec![0.0_f32; 4096];
        for (i, v) in floats.iter_mut().enumerate() {
            if i % 4 == 0 {
                *v = ((i as f32) * 0.03).sin() * 0.75;
            }
        }
        let mut qbuf = Vec::new();
        push_quantized_f32_i8(&mut qbuf, &floats);
        assert!(qbuf.len() < floats.len() * 4);
        let mut off = 0usize;
        let mut dec = vec![0.0_f32; 4096];
        assert!(read_quantized_f32_i8(&qbuf, &mut off, &mut dec));
        for (a, b) in floats.iter().zip(dec.iter()) {
            assert!((a - b).abs() < 0.02);
        }

        let bin_p = dir.join("test.bin");
        write_compressed_bin(&bin_p, &qbuf).expect("write compressed");
        let comp_len = fs::metadata(&bin_p).expect("meta").len();
        assert!(comp_len * 5 <= (floats.len() * 4) as u64, "compression <5x: {comp_len}");
        let back = read_compressed_bin(&bin_p, 1024 * 1024).expect("read compressed");
        assert_eq!(back, qbuf);

        let stale_p = dir.join("DEEP_CALC_BRAINS.bin.tmp.99999");
        fs::write(&stale_p, b"orphan").expect("write stale tmp");
        assert_eq!(prune_orphan_temp_files(&dir, true).before_bytes, 0);
        let stat = prune_orphan_temp_files_min_age(&dir, 0, false);
        assert_eq!(stat.before_bytes, 6);
        assert!(!stale_p.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_solver_phase_transition_probe_soundness() {
        let mut p = eval_solver_phase_transition_probe();
        for attempt in 0..3u64 {
            if p.day4_phase_score > 100.0 {
                break;
            }
            // Retry briefly if sibling parallel test threads transiently contended on CPU timing.
            std::thread::sleep(std::time::Duration::from_millis(50 * (attempt + 1)));
            p = eval_solver_phase_transition_probe();
        }
        assert!(p.ok, "solver phase transition probe failed: {:?}", p);
        assert_eq!(p.cull_neg, 1);
        assert!(p.php6_conflicts > 0);
        assert!(p.php6_props > 0);
        assert!(p.php6_props_per_conflict > 0.0);
        assert!(p.k4_bridge_ok);
        assert!(p.day4_phase_score > 100.0, "score={}", p.day4_phase_score);
        assert!(p.pow2_s34_ok);
        assert!(p.altbt_gray_ok);
    }
}
