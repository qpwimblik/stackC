//! Phase 3 Open-Ended Neuro-Foundry Engine: 64-Niche CVT-MAP-Elites +
//! LHL-Driven Stochastic E-Graph Expression Synthesis & Mutation.
//!
//! Strictly acyclic leaf module (`deep_neuro_foundry -> deep_foundry_opt`, NEVER reverse!).
//! Zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.

use std::path::{Path, PathBuf};

use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_io::{now_secs, read_text_with_backup, sanitize_field, write_durable_with_backup};
use stackc::hf_linalg_ext::exact_hypervolume_3d;
use stackc::math_m14_facade::deep_egraph::{
    eg_parse_expr, egraph_saturate_and_extract, EgCostModel,
};
use stackc::math_m14_facade::deep_egraph_opt::eg_verify_certified;

pub const CVT_NUM_NICHES: usize = 64;
pub const CVT_CKPT_REL: &str = "target/deep_lm_vault/checkpoints/foundry_cvt64_p3.state";

#[derive(Clone, Debug)]
pub struct CvtElite {
    pub niche_id: usize,
    pub bd: [f32; 4], // [saved_norm, novelty_norm, complexity_norm, family_norm]
    pub family: u8,
    pub score: f32,
    pub saved_pct: f32,
    pub orig_expr: String,
    pub opt_expr: String,
    pub cert_tag: String,
    pub seed_hex: String,
    pub ts: u64,
}

#[derive(Clone, Debug)]
pub struct CvtFoundryArchive {
    pub centroids: Vec<[f32; 4]>,
    pub elites: Vec<CvtElite>,
    pub best_hv3d: f64,
    pub synth_rounds_total: u64,
    pub certified_total: u64,
    pub updated_ts: u64,
}

pub fn cvt_ckpt_path(ws: &Path) -> PathBuf {
    ws.join(CVT_CKPT_REL)
}

fn sq_dist4(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    let d3 = a[3] - b[3];
    d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
}

/// Generates 64 deterministic Lloyd-relaxed CVT centroids inside `[0, 1]^4` using a canonical seed.
pub fn build_canonical_cvt64_centroids() -> Vec<[f32; 4]> {
    let mut s = DeepEntropyStream::from_seed_bytes([0xC7u8; 32], "cvt64_centroids", false);
    let mut centroids: Vec<[f32; 4]> = (0..CVT_NUM_NICHES)
        .map(|_| {
            [
                s.next_f64_unit() as f32,
                s.next_f64_unit() as f32,
                s.next_f64_unit() as f32,
                s.next_f64_unit() as f32,
            ]
        })
        .collect();
    let samples: Vec<[f32; 4]> = (0..512)
        .map(|_| {
            [
                s.next_f64_unit() as f32,
                s.next_f64_unit() as f32,
                s.next_f64_unit() as f32,
                s.next_f64_unit() as f32,
            ]
        })
        .collect();
    for _ in 0..6 {
        let mut sums = vec![[0.0_f64; 4]; CVT_NUM_NICHES];
        let mut cnts = vec![0usize; CVT_NUM_NICHES];
        for pt in &samples {
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for (ci, c) in centroids.iter().enumerate() {
                let d = sq_dist4(pt, c);
                if d < best_d {
                    best_d = d;
                    best = ci;
                }
            }
            cnts[best] += 1;
            for (acc, &v) in sums[best].iter_mut().zip(pt.iter()) {
                *acc += v as f64;
            }
        }
        for (ci, c) in centroids.iter_mut().enumerate() {
            if cnts[ci] > 0 {
                let inv = 1.0 / (cnts[ci] as f64);
                for (slot, &acc) in c.iter_mut().zip(sums[ci].iter()) {
                    *slot = (acc * inv) as f32;
                }
            }
        }
    }
    centroids
}

impl Default for CvtFoundryArchive {
    fn default() -> Self {
        Self::new()
    }
}

impl CvtFoundryArchive {
    pub fn new() -> Self {
        Self {
            centroids: build_canonical_cvt64_centroids(),
            elites: Vec::new(),
            best_hv3d: 0.0,
            synth_rounds_total: 0,
            certified_total: 0,
            updated_ts: now_secs(),
        }
    }

    pub fn nearest_centroid(&self, bd: [f32; 4]) -> usize {
        let mut best = 0usize;
        let mut best_d = f32::INFINITY;
        for (i, c) in self.centroids.iter().enumerate() {
            let d = sq_dist4(&bd, c);
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        best
    }

    pub fn recompute_hv3d(&mut self) -> f64 {
        let pts: Vec<[f64; 3]> = self
            .elites
            .iter()
            .map(|e| {
                [
                    e.bd[0].clamp(0.0, 1.0) as f64,
                    e.bd[1].clamp(0.0, 1.0) as f64,
                    (1.0 - e.bd[2]).clamp(0.0, 1.0) as f64,
                ]
            })
            .collect();
        let hv = exact_hypervolume_3d(&pts, [0.0, 0.0, 0.0]);
        self.best_hv3d = self.best_hv3d.max(hv);
        hv
    }

    pub fn insert_elite(&mut self, mut el: CvtElite) -> bool {
        let nid = self.nearest_centroid(el.bd);
        el.niche_id = nid;
        let inserted = if let Some(cur) = self.elites.iter_mut().find(|e| e.niche_id == nid) {
            if el.score > cur.score + 0.01 {
                *cur = el;
                true
            } else {
                false
            }
        } else if self.elites.len() < CVT_NUM_NICHES {
            self.elites.push(el);
            true
        } else {
            false
        };
        if inserted {
            self.recompute_hv3d();
        }
        inserted
    }
}

pub fn load_cvt_archive(ws: &Path) -> CvtFoundryArchive {
    let mut arch = CvtFoundryArchive::new();
    let Some((txt, _)) = read_text_with_backup(&cvt_ckpt_path(ws), "DCCVT1|") else {
        return arch;
    };
    for line in txt.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("DCCVT1|") {
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "hv" => arch.best_hv3d = v.parse().unwrap_or(0.0),
                        "rnd" => arch.synth_rounds_total = v.parse().unwrap_or(0),
                        "cert" => arch.certified_total = v.parse().unwrap_or(0),
                        "ts" => arch.updated_ts = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = tr.strip_prefix("CVTEL|") {
            let mut el = CvtElite {
                niche_id: 0,
                bd: [0.0; 4],
                family: 0,
                score: 0.0,
                saved_pct: 0.0,
                orig_expr: String::new(),
                opt_expr: String::new(),
                cert_tag: String::new(),
                seed_hex: String::new(),
                ts: 0,
            };
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "id" => el.niche_id = v.parse().unwrap_or(0),
                        "bd" => {
                            for (slot, part) in el.bd.iter_mut().zip(v.split(',')) {
                                if let Ok(x) = part.trim().parse::<f32>() {
                                    if x.is_finite() {
                                        *slot = x.clamp(0.0, 1.0);
                                    }
                                }
                            }
                        }
                        "fam" => el.family = v.parse().unwrap_or(0),
                        "sc" => el.score = v.parse().unwrap_or(0.0),
                        "sp" => el.saved_pct = v.parse().unwrap_or(0.0),
                        "orig" => el.orig_expr = v.to_string(),
                        "opt" => el.opt_expr = v.to_string(),
                        "cert" => el.cert_tag = v.to_string(),
                        "seed" => el.seed_hex = v.to_string(),
                        "ts" => el.ts = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
            if !el.orig_expr.is_empty() && arch.elites.len() < CVT_NUM_NICHES {
                arch.elites.push(el);
            }
        }
    }
    arch
}

pub fn save_cvt_archive(ws: &Path, arch: &mut CvtFoundryArchive) -> Result<(), String> {
    arch.updated_ts = now_secs();
    let mut out = format!(
        "DCCVT1|hv={:.6}|rnd={}|cert={}|ts={}\n",
        arch.best_hv3d, arch.synth_rounds_total, arch.certified_total, arch.updated_ts
    );
    for e in &arch.elites {
        out.push_str(&format!(
            "CVTEL|id={}|bd={:.3},{:.3},{:.3},{:.3}|fam={}|sc={:.3}|sp={:.1}|orig={}|opt={}|cert={}|seed={}|ts={}\n",
            e.niche_id,
            e.bd[0], e.bd[1], e.bd[2], e.bd[3],
            e.family,
            e.score,
            e.saved_pct,
            sanitize_field(&e.orig_expr).replace(['|', '\r', '\n'], " "),
            sanitize_field(&e.opt_expr).replace(['|', '\r', '\n'], " "),
            sanitize_field(&e.cert_tag),
            sanitize_field(&e.seed_hex),
            e.ts,
        ));
    }
    write_durable_with_backup(&cvt_ckpt_path(ws), out.as_bytes())
}

/// Synthesizes a valid `deep_egraph` expression from one of 4 algebraic families using LHL entropy.
/// Returns `(expr, family_id, normalized_diversity_hint)`.
pub fn synthesize_lhl_egraph_expr(
    family: usize,
    stream: &mut DeepEntropyStream,
) -> (String, u8, f32) {
    const VARS: [&str; 4] = ["a", "b", "c", "x"];
    let v0 = VARS[stream.next_usize(VARS.len())];
    let v1 = VARS[stream.next_usize(VARS.len())];
    let v2 = VARS[stream.next_usize(VARS.len())];
    let pick = stream.next_usize(5);
    let fam = (family % 4) as u8;
    let expr = match fam {
        0 => match pick {
            0 => format!("({v0} * {v1} + {v0} * {v2}) + 0"),
            1 => format!("({v0} * {v1} + {v2}) * 1"),
            2 => format!("({v0} + {v1}) - {v1}"),
            3 => format!("({v0} * 8) + ({v1} - {v1})"),
            _ => format!("({v0} * {v2} + {v1} * {v2}) + 0"),
        },
        1 => match pick {
            0 => format!("1 / sqrt({v0})"),
            1 => format!("asinh(-{v0}) + ({v1} - {v1})"),
            2 => format!("sinh(-{v0}) + cosh(0)"),
            3 => format!("(1 / sqrt({v0})) * 1 + 0"),
            _ => format!("abs(-{v0}) + ({v1} - {v1})"),
        },
        2 => match pick {
            0 => format!("({v0} | ({v0} & {v1})) ^ 0"),
            1 => format!("({v0} & {v1}) | ({v0} & ~{v1})"),
            2 => format!("~{v0} | ~{v1}"),
            3 => format!("~(~{v0}) & {v1}"),
            _ => format!("({v0} ^ {v0}) | ({v1} * 1)"),
        },
        _ => match pick {
            0 => format!("tor(tnot({v0}), tnot({v1}))"),
            1 => format!("tand(tnot({v0}), tnot({v1}))"),
            2 => format!("tnot(tnot({v0}))"),
            3 => format!("tor(tnot(tnot({v0})), tnot({v1}))"),
            _ => format!("tand({v0}, tnot(tnot({v1})))"),
        },
    };
    let div_hint = (0.15 + 0.22 * (fam as f32) + 0.04 * (pick as f32)).clamp(0.05, 1.0);
    (expr, fam, div_hint)
}

/// Applies an LHL-selected compositional algebraic mutation to an existing elite expression.
pub fn mutate_egraph_expr_lhl(
    parent_expr: &str,
    family: u8,
    stream: &mut DeepEntropyStream,
) -> String {
    let pick = stream.next_usize(4);
    match family % 4 {
        0 => match pick {
            0 => format!("({parent_expr}) + (y - y)"),
            1 => format!("({parent_expr}) * 1"),
            2 => format!("({parent_expr}) + 0"),
            _ => format!("(({parent_expr}) * 1) + 0"),
        },
        1 => match pick {
            0 => format!("({parent_expr}) + (z - z)"),
            1 => format!("({parent_expr}) * 1"),
            2 => format!("0 + ({parent_expr})"),
            _ => format!("({parent_expr}) + 0"),
        },
        2 => match pick {
            0 => format!("({parent_expr}) ^ 0"),
            1 => format!("~(~({parent_expr}))"),
            2 => format!("({parent_expr}) | 0"),
            _ => format!("(({parent_expr}) ^ 0) | 0"),
        },
        _ => match pick {
            0 => format!("tnot(tnot({parent_expr}))"),
            1 => format!("tnot(tnot({parent_expr}))"),
            _ => format!("tor(tnot(tnot({parent_expr})), tnot(b))"),
        },
    }
}

/// PUCT arm selection with gentle LHL Gamma exploration jitter so static arms never lock up.
pub fn nf_puct_select_lhl(
    visits: &[u32],
    value_sum: &[f32],
    priors: &[f32],
    stream: &mut DeepEntropyStream,
) -> usize {
    let n = visits.len().min(value_sum.len()).min(priors.len());
    if n == 0 {
        return 0;
    }
    let tot_n: u32 = visits.iter().take(n).copied().sum();
    let sqrt_n = ((tot_n + 1) as f32).sqrt();
    let mut best_i = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for i in 0..n {
        let ni = visits[i] as f32;
        let q = if ni > 0.0 { value_sum[i] / ni } else { 0.55 };
        let u = 1.25 * priors[i].clamp(0.05, 1.0) * (sqrt_n / (1.0 + ni));
        let jitter = if visits[i] > 0 {
            0.03 * (stream.next_gamma_f64(0.5) as f32).min(2.0)
        } else {
            0.0
        };
        let sc = q + u + jitter;
        if sc > best_val {
            best_val = sc;
            best_i = i;
        }
    }
    best_i
}

#[derive(Clone, Debug, Default)]
pub struct CvtSynthReport {
    pub rounds_run: usize,
    pub certified_hits: usize,
    pub new_cvt_elites: usize,
    pub total_cvt_elites: usize,
    pub best_hv3d: f64,
    pub seed_hex: String,
    pub receipt_sha256: String,
}

/// Runs `rounds` of open-ended LHL E-graph synthesis & elite mutation, formally certifying
/// equivalence via `eg_verify_certified`, inserting winners into the 64-niche CVT archive.
pub fn run_cvt_egraph_synthesis_rounds(
    ws: &Path,
    rounds: usize,
    stream: &mut DeepEntropyStream,
) -> CvtSynthReport {
    let mut arch = load_cvt_archive(ws);
    let ts = now_secs();
    let n_rounds = rounds.clamp(1, 32);
    let mut certified_hits = 0usize;
    let mut new_elites = 0usize;
    let rcpt_start = stream.receipt();

    for r in 0..n_rounds {
        arch.synth_rounds_total = arch.synth_rounds_total.saturating_add(1);
        let (expr, fam, div_hint) = if arch.elites.len() >= 2 && (r & 1) == 1 {
            let pid = stream.next_usize(arch.elites.len());
            let parent = &arch.elites[pid];
            let mutated = mutate_egraph_expr_lhl(&parent.orig_expr, parent.family, stream);
            (mutated, parent.family, (parent.bd[1] + 0.08).clamp(0.05, 1.0))
        } else {
            synthesize_lhl_egraph_expr(r % 4, stream)
        };

        let Ok(er) = egraph_saturate_and_extract(&expr, EgCostModel::Latency, 6) else {
            continue;
        };
        let (cert_tag, cert_ok) = match (eg_parse_expr(&er.orig_expr), eg_parse_expr(&er.opt_expr)) {
            (Ok(a), Ok(b)) => eg_verify_certified(&a, &b),
            _ => ("fallback", er.verified_equiv),
        };
        if !cert_ok || er.cost_after >= er.cost_before {
            continue;
        }
        certified_hits += 1;
        arch.certified_total = arch.certified_total.saturating_add(1);
        let saved_norm = (er.saved_pct / 85.0).clamp(0.05, 1.0);
        let comp_norm = ((er.opt_expr.len() as f32) / 64.0).clamp(0.02, 1.0);
        let fam_norm = ((fam as f32) + 0.5) / 4.0;
        let score = (0.45 + 0.012 * er.saved_pct + 0.25 * div_hint).clamp(0.1, 2.0);
        let el = CvtElite {
            niche_id: 0,
            bd: [saved_norm, div_hint, comp_norm, fam_norm],
            family: fam,
            score,
            saved_pct: er.saved_pct,
            orig_expr: er.orig_expr,
            opt_expr: er.opt_expr,
            cert_tag: cert_tag.to_string(),
            seed_hex: rcpt_start.seed_hex.clone(),
            ts,
        };
        if arch.insert_elite(el) {
            new_elites += 1;
        }
    }

    let _ = save_cvt_archive(ws, &mut arch);
    let rcpt = stream.receipt();
    CvtSynthReport {
        rounds_run: n_rounds,
        certified_hits,
        new_cvt_elites: new_elites,
        total_cvt_elites: arch.elites.len(),
        best_hv3d: arch.best_hv3d,
        seed_hex: rcpt.seed_hex,
        receipt_sha256: rcpt.receipt_sha256,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn cvt64_centroids_well_spread_and_assign_deterministically() {
        let a = build_canonical_cvt64_centroids();
        let b = build_canonical_cvt64_centroids();
        assert_eq!(a.len(), CVT_NUM_NICHES);
        assert_eq!(a, b);
        let arch = CvtFoundryArchive::new();
        let id1 = arch.nearest_centroid([0.1, 0.2, 0.3, 0.4]);
        let id2 = arch.nearest_centroid([0.9, 0.8, 0.7, 0.6]);
        assert_ne!(id1, id2);
    }

    #[test]
    fn lhl_egraph_synthesis_produces_certified_simplifications_and_grows_hv3d() {
        let dir = std::env::temp_dir().join(format!("stackc_cvt64_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut s = DeepEntropyStream::from_seed_bytes([0x31u8; 32], "cvt_synth_test", false);
        let rep = run_cvt_egraph_synthesis_rounds(&dir, 20, &mut s);
        assert!(rep.certified_hits >= 8, "rep={:?}", rep);
        assert!(rep.total_cvt_elites >= 4, "rep={:?}", rep);
        assert!(rep.best_hv3d > 0.0, "rep={:?}", rep);
        assert_eq!(rep.seed_hex.len(), 64);
        assert!(cvt_ckpt_path(&dir).is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cvt64_archive_durable_persistence_round_trip() {
        let dir = std::env::temp_dir().join(format!("stackc_cvt_rt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut arch = CvtFoundryArchive::new();
        assert!(arch.insert_elite(CvtElite {
            niche_id: 0,
            bd: [0.6, 0.7, 0.2, 0.5],
            family: 1,
            score: 1.25,
            saved_pct: 52.0,
            orig_expr: "1 / sqrt(x)".into(),
            opt_expr: "rsqrt(x)".into(),
            cert_tag: "sz_fp".into(),
            seed_hex: "b".repeat(64),
            ts: 123,
        }));
        save_cvt_archive(&dir, &mut arch).expect("save ok");
        let loaded = load_cvt_archive(&dir);
        assert_eq!(loaded.elites.len(), 1);
        assert!((loaded.best_hv3d - arch.best_hv3d).abs() < 1e-4);
        assert_eq!(loaded.elites[0].opt_expr, "rsqrt(x)");
        let _ = fs::remove_dir_all(&dir);
    }
}
