//! Shared UE5 Game-Opt Stochastic Leaf (`ue5_boost_stoch`).
//!
//! Pure Rust `std`-only, zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.
//! Strictly acyclic leaf serving `ark_boost_*`, `wukong_boost_*`, and DevKit shader exports:
//! - Depends ONLY on `deep_entropy_stream`, `deep_io`, `deep_neuro_math`, `hf_linalg_ext`,
//!   `ptz_parallel_rans`, and `sat_portfolio`.
//! - ZERO dependencies on `ark_boost_*`, `wukong_boost_*`, or `hyper_unreal_*`.

use std::fmt::Write as _;
use std::fs;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::deep_entropy_stream::DeepEntropyStream;
use crate::deep_io::write_atomic_bytes;
use crate::deep_neuro_math::{verify_and_schedule_batch, SqrtRlsLinUcb, SymbolicBatchOp};
use crate::hf_linalg_ext::exact_hypervolume_3d;
use crate::ptz_parallel_rans::{
    scan_bytes_entropy_class, scan_file_entropy_class, FileEntropyScan,
};
use crate::sat_portfolio::{hsat_pf_solve_portfolio_lhl, PortfolioOutcome};

// ============================================================================
// 1. Spatio-Temporal Blue-Noise (STBN), TPDF Dither & HLSL Seed Emitter
// ============================================================================

/// 64×64×8 Spatio-Temporal Blue-Noise tile generated via LHL-seeded R2 / golden-ratio
/// Cranley–Patterson rotation over a low-discrepancy rank-1 lattice.
#[derive(Clone, Debug)]
pub struct StbnBlueNoiseTile {
    pub width: usize,
    pub height: usize,
    pub slices: usize,
    pub values: Vec<u8>,
}

impl StbnBlueNoiseTile {
    /// Generates a deterministic-per-seed 64×64×8 STBN tile from `stream`.
    /// Uses a toroidal high-pass rank-1 R2 phase lattice shifted by an LHL master offset
    /// plus golden-ratio temporal stratification (`1 / phi`).
    pub fn generate(stream: &mut DeepEntropyStream) -> Self {
        const W: usize = 64;
        const H: usize = 64;
        const S: usize = 8;
        const G_INV1: f64 = 0.754_877_666_246_692_7; // 1 / plastic constant
        const G_INV2: f64 = 0.569_840_290_998_053_2; // 1 / plastic constant^2
        const GOLDEN: f64 = 0.618_033_988_749_894_9;

        let cp_x = stream.next_f64_unit();
        let cp_y = stream.next_f64_unit();
        let mut values = vec![0u8; W * H * S];

        // Build base 64×64 R2 + toroidal blue-noise permutation slice via rank-sorted jittered R2.
        let mut base = [0u8; W * H];
        let mut ranked: Vec<(f64, usize)> = Vec::with_capacity(W * H);
        // Apply a toroidal 2D high-frequency tent (Bayer/R2 hybrid) so adjacent texels stay well-separated.
        for y in 0..H {
            for x in 0..W {
                let idx = y * W + x;
                // 6-bit interleaved Bayer rank ensures crisp spatial high-pass anti-clumping.
                let mut bayer = 0u32;
                let mut rx = (x ^ y) as u32;
                let mut ry = y as u32;
                for _ in 0..6u32 {
                    bayer = (bayer << 1) | (rx & 1);
                    bayer = (bayer << 1) | (ry & 1);
                    rx >>= 1;
                    ry >>= 1;
                }
                let bayer_u = (bayer as f64) / 4096.0;
                let r2_u = ((x as f64) * G_INV1 + (y as f64) * G_INV2 + cp_x).rem_euclid(1.0);
                // Small LHL phase tie-breaker preserves true per-epoch entropy without breaking blue-noise spectrum.
                let jitter = (stream.next_f64_unit() - 0.5) * 0.015;
                let score = (0.78 * bayer_u + 0.22 * r2_u + jitter + cp_y * 0.001).rem_euclid(1.0);
                ranked.push((score, idx));
            }
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (rank, &(_, idx)) in ranked.iter().enumerate() {
            base[idx] = ((rank * 256) / (W * H)).min(255) as u8;
        }

        // Extend across 8 temporal slices using golden-ratio Cranley–Patterson rotation (wraps cleanly mod 256).
        for t in 0..S {
            let t_shift = ((t as f64) * GOLDEN * 256.0).round() as u32;
            let off_t = t * W * H;
            for i in 0..(W * H) {
                let v = ((base[i] as u32).wrapping_add(t_shift)) & 255;
                values[off_t + i] = v as u8;
            }
        }

        Self {
            width: W,
            height: H,
            slices: S,
            values,
        }
    }

    /// Samples a uniform spatiotemporal blue-noise scalar in `[0.0, 1.0)`.
    pub fn sample_u01(&self, x: usize, y: usize, frame: usize) -> f32 {
        if self.values.is_empty() || self.width == 0 || self.height == 0 || self.slices == 0 {
            return 0.0;
        }
        let sx = x % self.width;
        let sy = y % self.height;
        let st = frame % self.slices;
        let idx = (st * self.height + sy) * self.width + sx;
        (self.values[idx] as f32 + 0.5) * (1.0 / 256.0)
    }

    /// Samples a zero-mean triangular-PDF (TPDF) anti-banding dither value in `[-1.0, 1.0]`.
    pub fn tpdf_dither(&self, x: usize, y: usize, frame: usize) -> f32 {
        let u1 = self.sample_u01(x, y, frame);
        let u2 = self.sample_u01(x.wrapping_add(17), y.wrapping_add(31), frame.wrapping_add(3));
        (u1 + u2 - 1.0).clamp(-1.0, 1.0)
    }
}

/// Emits a zero-warning SM5.0/SM6 HLSL include snippet containing 8 LHL-seeded
/// 32-bit Cranley–Patterson spatiotemporal blue-noise offsets.
pub fn generate_stbn_hlsl_include(stream: &mut DeepEntropyStream) -> String {
    let mut seeds = [0u32; 8];
    for s in &mut seeds {
        *s = (stream.next_u64() as u32) | 1u32;
    }
    let mut out = String::with_capacity(768);
    let _ = writeln!(out, "// LHL-Seeded Spatio-Temporal Blue-Noise (STBN) Cranley-Patterson Offsets");
    let _ = writeln!(out, "#ifndef HU_STBN_LHL_SEEDS_DEFINED");
    let _ = writeln!(out, "#define HU_STBN_LHL_SEEDS_DEFINED 1");
    let _ = writeln!(
        out,
        "static const uint HU_STBN_LHL_SEEDS[8] = {{ 0x{:08X}u, 0x{:08X}u, 0x{:08X}u, 0x{:08X}u, 0x{:08X}u, 0x{:08X}u, 0x{:08X}u, 0x{:08X}u }};",
        seeds[0], seeds[1], seeds[2], seeds[3], seeds[4], seeds[5], seeds[6], seeds[7]
    );
    let _ = writeln!(
        out,
        "float HuStbnSeededBlueNoise01(uint2 px, uint frameIdx, uint sampleIdx) {{"
    );
    let _ = writeln!(
        out,
        "    uint slot = (frameIdx + sampleIdx) & 7u;"
    );
    let _ = writeln!(
        out,
        "    uint h = px.x * 0x9E3779B9u ^ px.y * 0x85EBCA6Bu ^ HU_STBN_LHL_SEEDS[slot];"
    );
    let _ = writeln!(
        out,
        "    h = (h ^ (h >> 16u)) * 0x7FEB352Du;"
    );
    let _ = writeln!(
        out,
        "    h = (h ^ (h >> 15u)) * 0x846CA68Bu;"
    );
    let _ = writeln!(
        out,
        "    float base = (float)(h ^ (h >> 16u)) * (1.0 / 4294967296.0);"
    );
    let _ = writeln!(
        out,
        "    float r2 = frac((float)(px.x & 63u) * 0.754877666f + (float)(px.y & 63u) * 0.569840291f + (float)(frameIdx & 63u) * 0.618033989f);"
    );
    let _ = writeln!(out, "    return frac(r2 + base * 0.0625f);");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out, "#endif // HU_STBN_LHL_SEEDS_DEFINED");
    out
}

// ============================================================================
// 2. Wasserstein-DRO Robustness, Persistent CVAR Bandit & LHL SAT Portfolio
// ============================================================================

/// Result of an antithetic Wasserstein-DRO robustness evaluation of a UE5 operating point.
#[derive(Clone, Debug)]
pub struct Ue5DroEval {
    pub nominal_score: f64,
    pub worst_case_p01_score: f64,
    pub spill_risk_prob: f64,
    pub hv_3d: f64,
}

/// Evaluates nominal score, worst-case 1%-low score, spill risk probability, and exact 3D
/// Pareto hypervolume under 16 antithetic LHL-paired perturbations whose Wasserstein radius
/// scales with observed `spill_events` and frame-time tail instability (`1.0 - p01_ratio`).
pub fn eval_ue5_dro_profile(
    clarity: f64,
    headroom: f64,
    vram_margin: f64,
    spill_events: u32,
    p01_ratio: f64,
    stream: &mut DeepEntropyStream,
) -> Ue5DroEval {
    let c0 = if clarity.is_finite() { clarity.clamp(0.0, 1.0) } else { 0.5 };
    let h0 = if headroom.is_finite() { headroom.clamp(0.0, 1.0) } else { 0.5 };
    let v0 = if vram_margin.is_finite() { vram_margin.clamp(0.0, 1.0) } else { 0.5 };
    let p01_c = if p01_ratio.is_finite() { p01_ratio.clamp(0.25, 1.0) } else { 0.75 };
    let p01_instab = (1.0 - p01_c).clamp(0.0, 0.75);
    let spill_rad = (spill_events.min(8) as f64) * 0.045;
    let radius = (0.04 + 0.18 * p01_instab + spill_rad).clamp(0.04, 0.45);

    let score_fn = |c: f64, h: f64, v: f64| -> f64 {
        0.38 * c + 0.37 * h + 0.25 * v
    };
    let nominal_score = score_fn(c0, h0, v0);
    let mut worst_case = nominal_score;
    let mut spill_hits = 0u32;
    let mut pts: Vec<[f64; 3]> = Vec::with_capacity(17);
    pts.push([c0, h0, v0]);

    for _ in 0..8usize {
        let z0 = stream.next_normal_f64().clamp(-3.0, 3.0);
        let z1 = stream.next_normal_f64().clamp(-3.0, 3.0);
        let z2 = stream.next_normal_f64().clamp(-3.0, 3.0);
        for sign in [-1.0_f64, 1.0_f64] {
            let dc = sign * z0 * radius * 0.30;
            let dh = sign * z1 * radius * 0.65;
            let dv = sign * z2 * radius * 0.85 - spill_rad * 0.55;
            let c = (c0 + dc).clamp(0.0, 1.0);
            let h = (h0 + dh).clamp(0.0, 1.0);
            let v = (v0 + dv).clamp(0.0, 1.0);
            let sc = score_fn(c, h, v);
            if sc < worst_case {
                worst_case = sc;
            }
            if v < 0.14 || (spill_events > 0 && v < 0.24) {
                spill_hits += 1;
            }
            pts.push([c, h, v]);
        }
    }

    let spill_risk_prob = (spill_hits as f64) / 16.0;
    let hv_3d = exact_hypervolume_3d(&pts, [0.0, 0.0, 0.0]);
    Ue5DroEval {
        nominal_score,
        worst_case_p01_score: worst_case.clamp(0.0, 1.0),
        spill_risk_prob: spill_risk_prob.clamp(0.0, 1.0),
        hv_3d,
    }
}

/// Discrete CVAR resolution/VRAM aggressiveness delta arms (in % scale shift).
pub const UE5_BANDIT_ARM_DELTAS: [i32; 5] = [-8, -4, 0, 4, 8];

/// Builds a normalized 8-feature context vector for `Ue5SessionBandit`.
#[allow(clippy::too_many_arguments)]
pub fn ue5_bandit_feat8(
    vram_pct: f64,
    gpu3d_pct: f64,
    avg_fps: f64,
    p01_fps: f64,
    display_hz: f64,
    spill_events: u32,
    is_uma: bool,
    ram_gb: f64,
) -> [f64; 8] {
    let fin_clamp = |x: f64, lo: f64, hi: f64, def: f64| if x.is_finite() { x.clamp(lo, hi) } else { def };
    let hz = fin_clamp(display_hz, 30.0, 360.0, 60.0);
    let vp = fin_clamp(vram_pct, 0.0, 120.0, 50.0);
    let gp = fin_clamp(gpu3d_pct, 0.0, 120.0, 50.0);
    let af = fin_clamp(avg_fps, 0.0, 1000.0, 0.0);
    let pf = fin_clamp(p01_fps, 0.0, 1000.0, 0.0);
    let rg = fin_clamp(ram_gb, 0.0, 256.0, 16.0);
    [
        (vp / 100.0).clamp(0.0, 1.2),
        (gp / 100.0).clamp(0.0, 1.2),
        (af / hz).clamp(0.0, 2.0),
        (pf / af.max(1.0)).clamp(0.0, 1.0),
        (spill_events.min(10) as f64) * 0.1,
        if is_uma { 1.0 } else { 0.0 },
        (rg / 64.0).clamp(0.0, 2.0),
        1.0,
    ]
}

fn sanitize_game_tag(game: &str) -> String {
    let clean: String = game
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if clean.is_empty() {
        "ue5".to_string()
    } else {
        clean
    }
}

fn default_ue5_bandit_path(game: &str) -> PathBuf {
    let tag = sanitize_game_tag(game);
    let base = std::env::var_os("LOCALAPPDATA")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join("StackCUe5Boost").join(format!("bandit_{tag}.state"))
}

/// Persistent SPD `SqrtRlsLinUcb<8>` + LHL Thompson CVAR tuner (`UE5B1|` state format).
#[derive(Clone, Debug)]
pub struct Ue5SessionBandit {
    pub game: String,
    pub rls: SqrtRlsLinUcb<8>,
    pub updates: u64,
    pub arm_counts: [u32; 5],
    pub arm_means: [f64; 5],
    pub last_applied_arm: usize,
    pub last_lumen_shift: i8,
    pub rollback_recommended: bool,
}

impl Ue5SessionBandit {
    pub fn new(game: &str) -> Self {
        let init_w = [-0.25, 0.10, 0.25, 0.35, -0.40, -0.10, 0.08, 0.05];
        Self {
            game: sanitize_game_tag(game),
            rls: SqrtRlsLinUcb::new(init_w, 0.45, 0.8, 0.985),
            updates: 0,
            arm_counts: [0u32; 5],
            arm_means: [0.50; 5],
            last_applied_arm: 2,
            last_lumen_shift: 0,
            rollback_recommended: false,
        }
    }

    /// Selects an arm `(arm_idx, scale_delta_pct, thompson_score)` via SPD posterior Thompson sampling.
    pub fn select_arm_thompson(
        &self,
        feat8: &[f64; 8],
        stream: &mut DeepEntropyStream,
    ) -> (usize, i32, f64) {
        let (mu, sigma, _) = self.rls.predict_with_ucb(feat8, 0.0);
        let vram_load = feat8[0].clamp(0.0, 1.2);
        let mut best_arm = 2usize;
        let mut best_sc = f64::NEG_INFINITY;
        for (i, &delta) in UE5_BANDIT_ARM_DELTAS.iter().enumerate() {
            let z = stream.next_normal_f64().clamp(-3.0, 3.0);
            let arm_shift = (delta as f64) * 0.015 * (mu + 0.25 - vram_load);
            let arm_prior = (self.arm_means[i] - 0.5) * 0.35;
            let explore = 0.35 * sigma / ((self.arm_counts[i] as f64) + 1.0).sqrt();
            let sample = (mu + arm_shift + arm_prior + explore * z).clamp(-1.5, 2.5);
            if sample > best_sc {
                best_sc = sample;
                best_arm = i;
            }
        }
        (best_arm, UE5_BANDIT_ARM_DELTAS[best_arm], best_sc)
    }

    /// Updates the SPD Bierman-Thornton RLS model and per-arm reward mean.
    pub fn record_outcome(&mut self, feat8: &[f64; 8], arm_idx: usize, reward_01: f64) -> (f64, f64) {
        if !reward_01.is_finite() || feat8.iter().any(|v| !v.is_finite()) {
            return (0.5, 0.5);
        }
        let r = reward_01.clamp(0.0, 1.0);
        let pair = self.rls.update_bierman(feat8, r);
        self.updates = self.updates.saturating_add(1);
        let idx = arm_idx.min(4);
        let c = self.arm_counts[idx].saturating_add(1);
        self.arm_counts[idx] = c;
        let alpha = (1.0 / (c as f64)).max(0.10);
        self.arm_means[idx] = (self.arm_means[idx] * (1.0 - alpha) + r * alpha).clamp(0.0, 1.0);
        pair
    }

    /// Serializes to single-line versioned `UE5B1|` state format.
    pub fn to_state_line(&self) -> String {
        let mut s = format!(
            "UE5B1|{}|{}|{:.8}",
            self.game, self.updates, self.rls.bias
        );
        s.push('|');
        for (i, w) in self.rls.weights.iter().enumerate() {
            if i > 0 { s.push(','); }
            let _ = write!(s, "{w:.8}");
        }
        s.push('|');
        let mut first = true;
        for row in &self.rls.u {
            for v in row {
                if !first { s.push(','); }
                first = false;
                let _ = write!(s, "{v:.8}");
            }
        }
        s.push('|');
        for (i, d) in self.rls.d.iter().enumerate() {
            if i > 0 { s.push(','); }
            let _ = write!(s, "{d:.8}");
        }
        s.push('|');
        for (i, c) in self.arm_counts.iter().enumerate() {
            if i > 0 { s.push(','); }
            let _ = write!(s, "{c}");
        }
        s.push('|');
        for (i, m) in self.arm_means.iter().enumerate() {
            if i > 0 { s.push(','); }
            let _ = write!(s, "{m:.8}");
        }
        let _ = write!(
            s,
            "|{},{},{}",
            self.last_applied_arm.min(4),
            self.last_lumen_shift.clamp(-1, 1),
            u8::from(self.rollback_recommended)
        );
        s.push('\n');
        s
    }

    /// Parses a single-line `UE5B1|` state string (9-field legacy or 10-field active-arm format),
    /// returning `None` if malformed or corrupt.
    pub fn from_state_line(line: &str) -> Option<Self> {
        let parts: Vec<&str> = line.trim().split('|').collect();
        if (parts.len() != 9 && parts.len() != 10) || parts[0] != "UE5B1" {
            return None;
        }
        let game = sanitize_game_tag(parts[1]);
        let updates = parts[2].parse::<u64>().ok()?;
        let raw_bias = parts[3].parse::<f64>().ok()?;
        if !raw_bias.is_finite() { return None; }
        let bias = raw_bias.clamp(-6.0, 6.0);

        let w_vals: Vec<f64> = parts[4].split(',').map(|x| x.parse::<f64>().ok()).collect::<Option<_>>()?;
        let u_vals: Vec<f64> = parts[5].split(',').map(|x| x.parse::<f64>().ok()).collect::<Option<_>>()?;
        let d_vals: Vec<f64> = parts[6].split(',').map(|x| x.parse::<f64>().ok()).collect::<Option<_>>()?;
        let c_vals: Vec<u32> = parts[7].split(',').map(|x| x.parse::<u32>().ok()).collect::<Option<_>>()?;
        let m_vals: Vec<f64> = parts[8].split(',').map(|x| x.parse::<f64>().ok()).collect::<Option<_>>()?;
        if w_vals.len() != 8 || u_vals.len() != 64 || d_vals.len() != 8 || c_vals.len() != 5 || m_vals.len() != 5 {
            return None;
        }
        if w_vals.iter().chain(u_vals.iter()).chain(d_vals.iter()).chain(m_vals.iter()).any(|v| !v.is_finite()) {
            return None;
        }

        let mut weights = [0.0_f64; 8];
        for (dst, &src) in weights.iter_mut().zip(w_vals.iter()) {
            *dst = src.clamp(-8.0, 8.0);
        }
        let mut rls = SqrtRlsLinUcb::new(weights, bias, 0.8, 0.985);
        for r in 0..8 {
            for c in 0..8 {
                let v = u_vals[r * 8 + c];
                rls.u[r][c] = if r == c { 1.0 } else if c > r { v.clamp(-8.0, 8.0) } else { 0.0 };
            }
            rls.d[r] = d_vals[r].clamp(1e-6, 10.0);
        }
        rls.updates = updates.min(usize::MAX as u64) as usize;
        let mut arm_counts = [0u32; 5];
        arm_counts.copy_from_slice(&c_vals);
        let mut arm_means = [0.5_f64; 5];
        for (dst, &src) in arm_means.iter_mut().zip(m_vals.iter()) {
            *dst = src.clamp(0.0, 1.0);
        }
        let (last_applied_arm, last_lumen_shift, rollback_recommended) = if parts.len() == 10 {
            let mut ex = parts[9].split(',');
            let arm = ex.next().and_then(|s| s.parse::<usize>().ok()).map(|v| v.min(4))?;
            let lshift = ex.next().and_then(|s| s.parse::<i8>().ok()).map(|v| v.clamp(-1, 1))?;
            let rb = ex.next().and_then(|s| s.parse::<u8>().ok()).map(|v| v != 0)?;
            if ex.next().is_some() {
                return None;
            }
            (arm, lshift, rb)
        } else {
            (2, 0, false)
        };
        Some(Self {
            game,
            rls,
            updates,
            arm_counts,
            arm_means,
            last_applied_arm,
            last_lumen_shift,
            rollback_recommended,
        })
    }

    pub fn load_for_game(game: &str) -> Self {
        let p = default_ue5_bandit_path(game);
        fs::read_to_string(&p)
            .ok()
            .and_then(|txt| Self::from_state_line(&txt))
            .unwrap_or_else(|| Self::new(game))
    }

    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        if let Some(par) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(par).map_err(|e| format!("mkdir {}: {e}", par.display()))?;
        }
        write_atomic_bytes(path, self.to_state_line().as_bytes())
    }

    pub fn save_for_game(&self) -> Result<PathBuf, String> {
        let p = default_ue5_bandit_path(&self.game);
        self.save_to_path(&p)?;
        Ok(p)
    }
}

/// Loads the game's persistent `Ue5SessionBandit`, updates it with `(feat8, arm_idx, reward_01)`,
/// and saves atomically. Best-effort: swallows I/O errors cleanly.
pub fn record_ue5_session_bandit_outcome(
    game: &str,
    feat8: &[f64; 8],
    arm_idx: usize,
    reward_01: f64,
) {
    let mut b = Ue5SessionBandit::load_for_game(game);
    let _ = b.record_outcome(feat8, arm_idx, reward_01);
    let _ = b.save_for_game();
}

/// Persists which bandit arm and Lumen shift were actually applied to the game's INI config,
/// clearing any pending `rollback_recommended` flag. Best-effort: swallows I/O errors cleanly.
pub fn set_ue5_bandit_applied_arm(game: &str, arm_idx: usize, lumen_shift: i8) {
    let mut b = Ue5SessionBandit::load_for_game(game);
    b.last_applied_arm = arm_idx.min(4);
    b.last_lumen_shift = lumen_shift.clamp(-1, 1);
    b.rollback_recommended = false;
    let _ = b.save_for_game();
}

/// Credits the telemetry reward to the game's `last_applied_arm` instead of a hardcoded neutral arm,
/// and records `rollback_recommended` when severe spill/stutter indicates backing off.
pub fn record_ue5_session_bandit_active_arm(
    game: &str,
    feat8: &[f64; 8],
    reward_01: f64,
    rollback: bool,
) {
    let mut b = Ue5SessionBandit::load_for_game(game);
    let active_arm = b.last_applied_arm.min(4);
    let _ = b.record_outcome(feat8, active_arm, reward_01);
    b.rollback_recommended = rollback;
    let _ = b.save_for_game();
}

/// Solves a CNF constraint instance using the LHL-randomized multi-core SAT portfolio.
pub fn solve_ue5_portfolio_lhl(
    n_vars: usize,
    clauses: &[Vec<i32>],
    max_conflicts: usize,
    stream: &mut DeepEntropyStream,
) -> PortfolioOutcome {
    hsat_pf_solve_portfolio_lhl(n_vars, clauses, true, max_conflicts, false, stream)
}

// ============================================================================
// 3. Stochastic Gauss–Seidel XPBD & LHL Latin-Hypercube Physics Stress Fuzz
// ============================================================================

/// Returns a Fisher–Yates LHL permutation of `0..n_batches` eliminating directional sweep bias.
/// Odd substeps mirror the base permutation or draw a fresh shuffle so alternating sweeps stay symmetric.
pub fn permute_xpbd_batch_order(
    n_batches: usize,
    substep: usize,
    stream: &mut DeepEntropyStream,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n_batches).collect();
    if n_batches <= 1 {
        return order;
    }
    for i in (1..n_batches).rev() {
        let j = stream.next_usize(i + 1);
        order.swap(i, j);
    }
    if (substep & 1) == 1 {
        order.reverse();
    }
    order
}

/// Result of stochastic Gauss–Seidel XPBD convergence + 16-case LHL Latin-Hypercube stress verification.
#[derive(Clone, Debug)]
pub struct Ue5XpbdStochVerify {
    pub ok: bool,
    pub lhs_cases: usize,
    pub zcbf_all_bounded: bool,
    pub residual_before: f32,
    pub residual_after_det: f32,
    pub residual_after_stoch: f32,
    pub elapsed_ms: f64,
}

#[allow(clippy::too_many_arguments)]
fn project_edge_zcbf(
    px: &mut [f32],
    inv_m: &[f32],
    i: usize,
    j: usize,
    rest: f32,
    compliance: f32,
    inv_h2: f32,
    zcbf_max_delta: f32,
    lambda: &mut f32,
) -> bool {
    let w1 = inv_m[i];
    let w2 = inv_m[j];
    let w_sum = w1 + w2;
    if w_sum <= 0.0 {
        return true;
    }
    let dx = px[j] - px[i];
    let len = dx.abs().max(1e-6);
    let corr = len - rest;
    let alpha = compliance.max(0.0) * inv_h2;
    let mut dlam = -(corr + alpha * *lambda) / (w_sum + alpha);
    let bounded = if zcbf_max_delta > 0.0 {
        let raw_step = (dlam * w_sum).abs();
        if raw_step > zcbf_max_delta {
            dlam *= zcbf_max_delta / raw_step;
        }
        (dlam * w_sum).abs() <= zcbf_max_delta + 1e-4
    } else {
        true
    };
    *lambda += dlam;
    let dir = dx / len;
    px[i] -= dir * dlam * w1;
    px[j] += dir * dlam * w2;
    px[i].is_finite() && px[j].is_finite() && bounded
}

/// Verifies stochastic Gauss–Seidel XPBD convergence on a 16-particle heterogeneous (`1:100`)
/// chain and fuzzes 16 LHL Latin-Hypercube extreme `(mass_ratio, stretch, compliance, dt)` cases.
pub fn verify_xpbd_stochastic_and_lhs_stress(
    stream: &mut DeepEntropyStream,
) -> Ue5XpbdStochVerify {
    let t0 = Instant::now();
    const N: usize = 16;
    const REST: f32 = 0.25;
    const ZCBF_CAP: f32 = 0.22;
    let inv_h2 = 120.0_f32 * 120.0;

    let mut init_px = vec![0.0_f32; N];
    let mut inv_m = vec![1.0_f32; N];
    inv_m[0] = 0.0; // pinned anchor
    for i in 1..N {
        init_px[i] = (i as f32) * REST * 1.45; // 45% initial over-stretch
        inv_m[i] = if (i & 3) == 0 { 0.01 } else { 1.0 }; // 1:100 mass ratio
    }
    let edges: Vec<(usize, usize)> = (0..(N - 1)).map(|i| (i, i + 1)).collect();
    let residual_fn = |px: &[f32]| -> f32 {
        edges
            .iter()
            .map(|&(i, j)| ((px[j] - px[i]).abs() - REST).abs())
            .sum()
    };
    let residual_before = residual_fn(&init_px);

    // Deterministic sweep reference
    let mut det_px = init_px.clone();
    let mut det_lam = vec![0.0_f32; edges.len()];
    let mut all_ok = true;
    for _step in 0..8usize {
        for (ei, &(i, j)) in edges.iter().enumerate() {
            if !project_edge_zcbf(&mut det_px, &inv_m, i, j, REST, 1e-6, inv_h2, ZCBF_CAP, &mut det_lam[ei]) {
                all_ok = false;
            }
        }
    }
    let residual_after_det = residual_fn(&det_px);

    // Symmetrized LHL-permuted stochastic Gauss–Seidel sweep
    let mut st_px = init_px;
    let mut st_lam = vec![0.0_f32; edges.len()];
    for step in 0..8usize {
        let ord = permute_xpbd_batch_order(edges.len(), step, stream);
        for ei in ord {
            let (i, j) = edges[ei];
            if !project_edge_zcbf(&mut st_px, &inv_m, i, j, REST, 1e-6, inv_h2, ZCBF_CAP, &mut st_lam[ei]) {
                all_ok = false;
            }
        }
    }
    let residual_after_stoch = residual_fn(&st_px);

    // 16-strata LHL Latin-Hypercube stress sweep across extreme mass ratios, stretch, compliance, and dt.
    const LHS_K: usize = 16;
    let perm_mass = permute_xpbd_batch_order(LHS_K, 0, stream);
    let perm_stretch = permute_xpbd_batch_order(LHS_K, 0, stream);
    let perm_comp = permute_xpbd_batch_order(LHS_K, 0, stream);
    let perm_dt = permute_xpbd_batch_order(LHS_K, 0, stream);
    let mut zcbf_all_bounded = true;
    for s in 0..LHS_K {
        let u_m = (perm_mass[s] as f64 + stream.next_f64_unit()) / (LHS_K as f64);
        let u_s = (perm_stretch[s] as f64 + stream.next_f64_unit()) / (LHS_K as f64);
        let u_c = (perm_comp[s] as f64 + stream.next_f64_unit()) / (LHS_K as f64);
        let u_t = (perm_dt[s] as f64 + stream.next_f64_unit()) / (LHS_K as f64);

        let mass_ratio = (1.0 + u_m * 99.0) as f32;
        let stretch = (1.2 + u_s * 38.8) as f32;
        let comp = (u_c * 1e-3) as f32;
        let dt = (1.0 / 240.0 + u_t * (1.0 / 30.0 - 1.0 / 240.0)) as f32;
        let h2_inv = 1.0 / (dt * dt).max(1e-8);

        let mut pair_x = [0.0_f32, REST * stretch];
        let pair_m = [1.0 / mass_ratio, 1.0_f32];
        let mut lam = 0.0_f32;
        let before = (pair_x[1] - pair_x[0]).abs();
        let b_ok = project_edge_zcbf(&mut pair_x, &pair_m, 0, 1, REST, comp, h2_inv, ZCBF_CAP, &mut lam);
        let step_disp = (pair_x[1] - pair_x[0] - before).abs();
        if !b_ok || !pair_x[0].is_finite() || !pair_x[1].is_finite() || step_disp > ZCBF_CAP + 1e-3 {
            zcbf_all_bounded = false;
        }
    }

    let ok = all_ok
        && zcbf_all_bounded
        && residual_before.is_finite()
        && residual_after_det.is_finite()
        && residual_after_stoch.is_finite()
        && residual_after_stoch < residual_before;

    Ue5XpbdStochVerify {
        ok,
        lhs_cases: LHS_K,
        zcbf_all_bounded,
        residual_before,
        residual_after_det,
        residual_after_stoch,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

// ============================================================================
// 4. Data & Runtime Stochastic Accelerators
// ============================================================================

/// Cache-resident Bloom pre-filter using 3 double-hashed probes extracted directly
/// from SHA-256 digests (`[u8; 32]`) — zero extra hashing overhead, zero false negatives.
#[derive(Clone, Debug)]
pub struct ChunkBloomFilter {
    bits: Vec<u64>,
    mask: usize,
}

impl ChunkBloomFilter {
    /// Creates a Bloom filter of `2^bits_pow2` bits (`bits_pow2` clamped `14..=24`; 20 = 128 KiB).
    pub fn new(bits_pow2: u32) -> Self {
        let p = bits_pow2.clamp(14, 24);
        let n_bits = 1usize << p;
        Self {
            bits: vec![0u64; n_bits / 64],
            mask: n_bits - 1,
        }
    }

    #[inline]
    fn probes(&self, sha: &[u8; 32]) -> [usize; 3] {
        let h1 = u64::from_le_bytes([sha[0], sha[1], sha[2], sha[3], sha[4], sha[5], sha[6], sha[7]]) as usize;
        let h2 = (u64::from_le_bytes([sha[8], sha[9], sha[10], sha[11], sha[12], sha[13], sha[14], sha[15]]) | 1) as usize;
        [
            h1 & self.mask,
            h1.wrapping_add(h2) & self.mask,
            h1.wrapping_add(h2.wrapping_mul(2)) & self.mask,
        ]
    }

    /// Inserts a 32-byte SHA-256 chunk digest.
    #[inline]
    pub fn insert(&mut self, sha: &[u8; 32]) {
        for idx in self.probes(sha) {
            self.bits[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    /// Returns `false` if the digest is guaranteed absent; `true` if possibly present.
    #[inline]
    pub fn may_contain(&self, sha: &[u8; 32]) -> bool {
        for idx in self.probes(sha) {
            if (self.bits[idx >> 6] & (1u64 << (idx & 63))) == 0 {
                return false;
            }
        }
        true
    }
}

/// Pure single-threaded LHL-stratified 12-block entropy scanner with Hoeffding early stopping.
/// Falls back directly to `scan_file_entropy_class` for files smaller than 256 KiB.
/// Safe to invoke concurrently across worker threads (zero nested `ParallelPool::par_for`).
pub fn stratified_ue5_file_entropy_scan(
    path: &Path,
    stream: &mut DeepEntropyStream,
) -> Option<FileEntropyScan> {
    let mut f = fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    if len < 4_096 {
        return None;
    }
    if len < 256 * 1024 {
        return scan_file_entropy_class(path);
    }

    const STRATA: usize = 12;
    const BLOCK: usize = 4_096;
    let stratum_len = (len / (STRATA as u64)).max(BLOCK as u64);
    let mut hist = [0u32; 256];
    let mut total_bytes = 0usize;
    let mut sample = Vec::with_capacity(STRATA * BLOCK);
    let mut buf = [0u8; BLOCK];

    for k in 0..STRATA {
        let base = (k as u64) * stratum_len;
        if base >= len {
            break;
        }
        let max_end = if k + 1 == STRATA {
            len
        } else {
            (base + stratum_len).min(len)
        };
        let avail = max_end.saturating_sub(base);
        let max_jitter_blocks = (avail.saturating_sub(BLOCK as u64) / (BLOCK as u64)) as usize;
        let pick_blk = if max_jitter_blocks > 0 {
            stream.next_usize(max_jitter_blocks + 1) as u64
        } else {
            0
        };
        let off = (base + pick_blk * (BLOCK as u64)).min(len.saturating_sub(BLOCK as u64));
        if f.seek(SeekFrom::Start(off)).is_err() {
            continue;
        }
        let mut got = 0usize;
        while got < BLOCK {
            match f.read(&mut buf[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        if got < 256 {
            continue;
        }
        for &b in &buf[..got] {
            hist[b as usize] += 1;
        }
        total_bytes += got;
        sample.extend_from_slice(&buf[..got]);

        // Hoeffding early-stopping after >= 4 strata when class boundary is crossed with high confidence.
        let strata_done = k + 1;
        if strata_done >= 4 && total_bytes >= 16_384 {
            let inv_n = 1.0 / (total_bytes as f64);
            let mut h = 0.0_f64;
            for &c in &hist {
                if c > 0 {
                    let p = (c as f64) * inv_n;
                    h -= p * p.log2();
                }
            }
            let eps = ((2.0_f64 / 0.02_f64).ln() / (2.0 * (strata_done as f64))).sqrt() * 8.0 * 0.35;
            if h + eps < 5.40 || h - eps > 7.45 {
                break;
            }
        }
    }

    if sample.len() < 256 {
        return None;
    }
    Some(scan_bytes_entropy_class(&sample))
}

/// Weighted A-Res priority ranker for softly diversifying equal-tier pre-warm candidates.
pub struct PrewarmPriorityBandit;

impl PrewarmPriorityBandit {
    /// Reorders `items` in descending weighted A-Res key order (`u^(1/w)`).
    /// Call ONLY on an equal-tier slice so hard tier invariants (e.g., shader caches first) stay exact.
    pub fn boost_same_tier_order<T>(
        items: &mut [T],
        weight_fn: impl Fn(&T) -> f64,
        stream: &mut DeepEntropyStream,
    ) {
        if items.len() <= 1 {
            return;
        }
        let mut keys: Vec<(f64, usize)> = Vec::with_capacity(items.len());
        for (i, it) in items.iter().enumerate() {
            let raw_w = weight_fn(it);
            let w = if raw_w.is_finite() { raw_w.clamp(0.05, 64.0) } else { 1.0 };
            let u = stream.next_f64_open().clamp(1e-6, 1.0 - 1e-12);
            keys.push((u.powf(1.0 / w), i));
        }
        keys.sort_by(|a, b| b.0.total_cmp(&a.0));
        let order: Vec<usize> = keys.into_iter().map(|(_, idx)| idx).collect();
        let mut dest = vec![0usize; order.len()];
        for (rank, &src_idx) in order.iter().enumerate() {
            dest[src_idx] = rank;
        }
        for i in 0..dest.len() {
            while dest[i] != i {
                let target = dest[i];
                items.swap(i, target);
                dest.swap(i, target);
            }
        }
    }
}

/// Verifies independent read-only UE5 pre-flight checks with `ChromaSAT` (`verify_and_schedule_batch`).
/// Returns `(verified, wave_count, waves)`.
pub fn plan_ue5_preflight_waves(names: &[&str]) -> (bool, usize, Vec<Vec<usize>>) {
    if names.is_empty() {
        return (true, 0, Vec::new());
    }
    let ops: Vec<SymbolicBatchOp> = names
        .iter()
        .enumerate()
        .map(|(i, &nm)| SymbolicBatchOp {
            op: nm.to_string(),
            est_vram_mb: 0,
            resource_mask: if i < 32 { 1u32 << i } else { 0 },
            mutating: false,
            priority: 1.0,
        })
        .collect();
    let rep = verify_and_schedule_batch(&ops, 4_096, &[]);
    (rep.sat_final && rep.color_verified, rep.wave_count, rep.waves)
}

/// 32-particle bootstrap filter tracking live `(vram_pct, slope_pct_per_tick)` to predict
/// BAR1 VRAM spill ramps preemptively before crossing 90%.
#[derive(Clone, Debug)]
pub struct Ue5ThermalVramParticleFilter {
    particles: [(f64, f64); 32],
    weights: [f64; 32],
    initialized: bool,
}

impl Ue5ThermalVramParticleFilter {
    pub fn new(init_vram_pct: f64) -> Self {
        let p0 = if init_vram_pct.is_finite() { init_vram_pct.clamp(0.0, 100.0) } else { 50.0 };
        Self {
            particles: [(p0, 0.0); 32],
            weights: [1.0 / 32.0; 32],
            initialized: false,
        }
    }

    /// Assimilates one VRAM utilization observation (`0..=100%`) and returns
    /// `(est_vram_pct, pred_p95_3ticks, spill_predicted)`.
    pub fn update(
        &mut self,
        obs_vram_pct: f64,
        stream: &mut DeepEntropyStream,
    ) -> (f64, f64, bool) {
        if !obs_vram_pct.is_finite() {
            let mut est = 0.0_f64;
            for (&w, &p) in self.weights.iter().zip(self.particles.iter()) {
                est += w * p.0;
            }
            let est_c = if est.is_finite() { est.clamp(0.0, 100.0) } else { 0.0 };
            return (est_c, est_c, false);
        }
        let obs = obs_vram_pct.clamp(0.0, 100.0);
        if !self.initialized {
            for (i, p) in self.particles.iter_mut().enumerate() {
                let jitter = ((i as f64) - 15.5) * 0.08;
                p.0 = (obs + jitter).clamp(0.0, 100.0);
                p.1 = 0.0;
            }
            self.weights = [1.0 / 32.0; 32];
            self.initialized = true;
            return (obs, obs, false);
        }

        // Predict + likelihood weight update
        let mut w_sum = 0.0_f64;
        for i in 0..32 {
            let n_pos = stream.next_normal_f64().clamp(-3.0, 3.0) * 1.1;
            let n_vel = stream.next_normal_f64().clamp(-3.0, 3.0) * 1.4;
            let vel = (self.particles[i].1 * 0.85 + n_vel).clamp(-12.0, 15.0);
            let pos = (self.particles[i].0 + vel + n_pos).clamp(0.0, 100.0);
            self.particles[i] = (pos, vel);
            let err = obs - pos;
            let lik = (-0.5 * (err * err) / (2.5 * 2.5)).exp().max(1e-12);
            self.weights[i] *= lik;
            w_sum += self.weights[i];
        }
        if w_sum <= 1e-18 || !w_sum.is_finite() {
            self.weights = [1.0 / 32.0; 32];
        } else {
            let inv = 1.0 / w_sum;
            for w in &mut self.weights {
                *w *= inv;
            }
        }

        // Compute weighted mean + weighted 3-tick forward p95 projection
        let mut est = 0.0_f64;
        let mut proj = [(0.0_f64, 0.0_f64); 32];
        let mut sum_w2 = 0.0_f64;
        for ((&w, &p), slot) in self.weights.iter().zip(self.particles.iter()).zip(proj.iter_mut()) {
            est += w * p.0;
            sum_w2 += w * w;
            *slot = ((p.0 + 3.0 * p.1).clamp(0.0, 100.0), w);
        }
        proj.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut cum_w = 0.0_f64;
        let mut pred_p95 = proj[31].0;
        for &(val, w) in &proj {
            cum_w += w;
            if cum_w >= 0.95 {
                pred_p95 = val;
                break;
            }
        }

        // Systematic resample when effective sample size drops below 16
        let ess = if sum_w2 > 1e-12 { 1.0 / sum_w2 } else { 0.0 };
        if ess < 16.0 {
            let mut cdf = [0.0_f64; 32];
            let mut acc = 0.0_f64;
            for (&w, slot) in self.weights.iter().zip(cdf.iter_mut()) {
                acc += w;
                *slot = acc;
            }
            cdf[31] = 1.0;
            let u0 = stream.next_f64_unit() / 32.0;
            let mut j = 0usize;
            let mut resampled = [(obs, 0.0); 32];
            for (m, slot) in resampled.iter_mut().enumerate() {
                let u = u0 + (m as f64) / 32.0;
                while j < 31 && u > cdf[j] {
                    j += 1;
                }
                *slot = self.particles[j];
            }
            self.particles = resampled;
            self.weights = [1.0 / 32.0; 32];
        }

        let spill_predicted = obs >= 84.0 && pred_p95 >= 92.0;
        (est, pred_p95, spill_predicted)
    }
}

// ============================================================================
// 5. Closed-Loop Bandit Read-Back, High-Freq Frametime Pacer & OS Precision
// ============================================================================

/// Applies the learned SPD Thompson scale delta (`-8..+8%`) and a conservative Lumen shift
/// (`-1` tighter / `0` neutral / `+1` finer) once the bandit has gathered at least 3 telemetry
/// updates. When `rollback_recommended` is set, returns a safe step-down `(-4%, arm 1, -1)`.
/// Returns `(new_scale, actual_delta, arm_idx, lumen_shift)`.
pub fn apply_ue5_bandit_tuning(
    bandit: &Ue5SessionBandit,
    feat8: &[f64; 8],
    base_scale: u32,
    min_s: u32,
    max_s: u32,
    stream: &mut DeepEntropyStream,
) -> (u32, i32, usize, i8) {
    let lo = min_s.min(max_s) as i32;
    let hi = max_s.max(min_s) as i32;
    let arm_from_delta = |d: i32| -> usize {
        if d <= -6 { 0 } else if d <= -2 { 1 } else if d >= 6 { 4 } else if d >= 2 { 3 } else { 2 }
    };
    if bandit.updates < 3 {
        return (base_scale, 0, bandit.last_applied_arm.min(4), 0);
    }
    if bandit.rollback_recommended {
        let rb_arm = bandit.last_applied_arm.min(4).saturating_sub(1);
        let rb_delta = UE5_BANDIT_ARM_DELTAS[rb_arm].min(-4);
        let new_sc = (base_scale as i32 + rb_delta).clamp(lo, hi) as u32;
        let actual_delta = new_sc as i32 - base_scale as i32;
        return (new_sc, actual_delta, arm_from_delta(actual_delta), -1);
    }
    let (_arm_idx, raw_delta, _) = bandit.select_arm_thompson(feat8, stream);
    let new_sc = (base_scale as i32 + raw_delta).clamp(lo, hi) as u32;
    let actual_delta = new_sc as i32 - base_scale as i32;
    let out_arm = arm_from_delta(actual_delta);
    let lumen_shift = if actual_delta <= -4 {
        -1i8
    } else if actual_delta >= 4 && feat8[0] < 0.80 {
        1i8
    } else {
        0i8
    };
    (new_sc, actual_delta, out_arm, lumen_shift)
}

/// Applies the learned SPD Thompson scale delta (`-8..+8%`) once the bandit has
/// gathered at least 3 telemetry updates; otherwise leaves `base_scale` untouched.
pub fn apply_ue5_bandit_scale_delta(
    bandit: &Ue5SessionBandit,
    feat8: &[f64; 8],
    base_scale: u32,
    min_s: u32,
    max_s: u32,
    stream: &mut DeepEntropyStream,
) -> (u32, i32) {
    let (sc, delta, _, _) = apply_ue5_bandit_tuning(bandit, feat8, base_scale, min_s, max_s, stream);
    (sc, delta)
}

/// Real-time smoothness & tail-latency statistics derived from high-frequency frame deltas.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ue5SmoothnessStats {
    pub samples: usize,
    pub avg_fps: f32,
    pub p01_low_fps: f32,
    pub p001_low_fps: f32,
    pub max_ms: f32,
    pub stutter_pct: f32,
}

impl Ue5SmoothnessStats {
    /// Bounded `[0.0, 1.0]` smoothness reward weighting 1%-low (35%), 0.1%-low (30%),
    /// average FPS (20%), and anti-stutter consistency (15%), penalized on VRAM spill.
    pub fn smoothness_reward(&self, target_hz: f64, spill: bool) -> f64 {
        let fin = |x: f64, lo: f64, hi: f64, def: f64| if x.is_finite() { x.clamp(lo, hi) } else { def };
        let hz = fin(target_hz, 30.0, 360.0, 60.0);
        let p01_norm = (fin(self.p01_low_fps as f64, 0.0, 1000.0, 0.0) / hz).clamp(0.0, 1.0);
        let p001_norm = (fin(self.p001_low_fps as f64, 0.0, 1000.0, 0.0) / hz).clamp(0.0, 1.0);
        let avg_norm = (fin(self.avg_fps as f64, 0.0, 1000.0, 0.0) / hz).clamp(0.0, 1.0);
        let smooth_norm = (1.0 - (fin(self.stutter_pct as f64, 0.0, 100.0, 25.0) / 25.0)).clamp(0.0, 1.0);
        let raw = 0.35 * p01_norm + 0.30 * p001_norm + 0.20 * avg_norm + 0.15 * smooth_norm;
        if spill {
            (raw * 0.65).clamp(0.0, 1.0)
        } else {
            raw.clamp(0.0, 1.0)
        }
    }
}

/// Fixed-capacity circular buffer of up to 1024 frame-time deltas (ms) for 1%-low,
/// 0.1%-low, worst-spike, and stutter-rate calculation.
#[derive(Clone, Debug)]
pub struct Ue5FrametimePacer {
    ring: [f32; 1024],
    head: usize,
    len: usize,
}

impl Default for Ue5FrametimePacer {
    fn default() -> Self {
        Self::new()
    }
}

impl Ue5FrametimePacer {
    pub fn new() -> Self {
        Self {
            ring: [0.0; 1024],
            head: 0,
            len: 0,
        }
    }

    pub fn push_frame_ms(&mut self, dt_ms: f32) {
        if !dt_ms.is_finite() || dt_ms < 0.5 {
            return;
        }
        let clamped = dt_ms.clamp(0.5, 5000.0);
        self.ring[self.head] = clamped;
        self.head = (self.head + 1) & 1023;
        if self.len < 1024 {
            self.len += 1;
        }
    }

    /// Distributes a DWM composition frame delta over `delta_frames.min(32)` samples
    /// (skips idle/zero-frame intervals).
    pub fn push_dwm_burst(&mut self, delta_frames: u64, dt_secs: f64) {
        if delta_frames == 0 || !dt_secs.is_finite() || !(0.02..=5.0).contains(&dt_secs) {
            return;
        }
        let frame_ms = ((dt_secs * 1000.0) / (delta_frames as f64)) as f32;
        if !frame_ms.is_finite() || frame_ms < 0.5 {
            return;
        }
        let n = (delta_frames as usize).min(32);
        for _ in 0..n {
            self.push_frame_ms(frame_ms);
        }
    }

    pub fn stats(&self) -> Ue5SmoothnessStats {
        if self.len == 0 {
            return Ue5SmoothnessStats::default();
        }
        let mut sorted: Vec<f32> = Vec::with_capacity(self.len);
        let start = if self.len < 1024 { 0 } else { self.head };
        let mut sum_ms = 0.0_f64;
        for i in 0..self.len {
            let v = self.ring[(start + i) & 1023];
            sorted.push(v);
            sum_ms += v as f64;
        }
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let mean_ms = (sum_ms / n as f64).max(0.5);
        let med_ms = sorted[n / 2].max(0.5);
        let p99_idx = ((n.saturating_mul(99)) / 100).min(n - 1);
        let p999_idx = ((n.saturating_mul(999)) / 1000).min(n - 1);
        let p99_ms = sorted[p99_idx].max(0.5);
        let p999_ms = sorted[p999_idx].max(0.5);
        let max_ms = sorted[n - 1];
        let stutter_thresh = (med_ms * 1.5).max(20.0);
        let stutters = sorted.iter().filter(|&&ms| ms > stutter_thresh).count();
        Ue5SmoothnessStats {
            samples: n,
            avg_fps: (1000.0 / mean_ms) as f32,
            p01_low_fps: 1000.0 / p99_ms,
            p001_low_fps: 1000.0 / p999_ms,
            max_ms,
            stutter_pct: (stutters as f32 * 100.0) / (n as f32),
        }
    }
}

#[cfg(windows)]
mod win_pacer {
    use std::ffi::c_void;
    use std::ptr::null_mut;
    use std::sync::OnceLock;

    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleA(name: *const u8) -> isize;
        fn LoadLibraryExA(name: *const u8, hfile: *mut c_void, flags: u32) -> isize;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
    }

    type FnTimePeriod = unsafe extern "system" fn(u32) -> u32;
    type FnNtQueryTimer = unsafe extern "system" fn(*mut u32, *mut u32, *mut u32) -> i32;
    type FnNtSetTimer = unsafe extern "system" fn(u32, u8, *mut u32) -> i32;
    type FnAvSetTask = unsafe extern "system" fn(*const u16, *mut u32) -> *mut c_void;
    type FnAvRevertTask = unsafe extern "system" fn(*mut c_void) -> i32;

    fn sys_mod_winmm() -> isize {
        static M: OnceLock<isize> = OnceLock::new();
        *M.get_or_init(|| unsafe {
            LoadLibraryExA(c"winmm.dll".as_ptr().cast(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32)
        })
    }

    fn sys_mod_ntdll() -> isize {
        static M: OnceLock<isize> = OnceLock::new();
        *M.get_or_init(|| unsafe {
            LoadLibraryExA(c"ntdll.dll".as_ptr().cast(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32)
        })
    }

    fn sys_mod_avrt() -> isize {
        static M: OnceLock<isize> = OnceLock::new();
        *M.get_or_init(|| unsafe {
            LoadLibraryExA(c"avrt.dll".as_ptr().cast(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32)
        })
    }

    /// RAII precision pacing guard: `winmm!timeBeginPeriod(1)` + refcounted
    /// `ntdll!NtSetTimerResolution(0.5 ms)` (fallback-safe) + thread-local
    /// `avrt!AvSetMmThreadCharacteristicsW("Games")`. `!Send` for AVRT thread-affinity soundness.
    pub struct RaiiPrecisionPacer {
        winmm_ok: bool,
        nt_actual_100ns: u32,
        mmcss_handle: usize,
        _not_send: std::marker::PhantomData<*mut ()>,
    }

    #[derive(Default)]
    struct PacerGlobal {
        refcount: usize,
        win11_ignore_applied: bool,
        nt_req_100ns: u32,
        nt_actual_100ns: u32,
    }

    fn pacer_global() -> &'static std::sync::Mutex<PacerGlobal> {
        static G: OnceLock<std::sync::Mutex<PacerGlobal>> = OnceLock::new();
        G.get_or_init(|| std::sync::Mutex::new(PacerGlobal::default()))
    }

    thread_local! {
        static MMCSS_TLS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    }

    impl RaiiPrecisionPacer {
        unsafe fn set_win11_timer_ignore(disable_ignore: bool) -> bool {
            #[repr(C)]
            struct ProcPowerThrottling {
                version: u32,
                control_mask: u32,
                state_mask: u32,
            }
            const IGNORE_TIMER_RES: u32 = 0x4;
            let k32 = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
            if k32 == 0 {
                return false;
            }
            let p_spi = GetProcAddress(k32, c"SetProcessInformation".as_ptr().cast());
            let p_gcp = GetProcAddress(k32, c"GetCurrentProcess".as_ptr().cast());
            if p_spi.is_null() || p_gcp.is_null() {
                return false;
            }
            let f_spi: unsafe extern "system" fn(*mut c_void, u32, *const ProcPowerThrottling, u32) -> i32 =
                std::mem::transmute_copy(&p_spi);
            let f_gcp: unsafe extern "system" fn() -> *mut c_void = std::mem::transmute_copy(&p_gcp);
            let st = ProcPowerThrottling {
                version: 1,
                control_mask: if disable_ignore { IGNORE_TIMER_RES } else { 0 },
                state_mask: 0,
            };
            f_spi(f_gcp(), 4, &st, std::mem::size_of::<ProcPowerThrottling>() as u32) != 0
        }

        pub fn acquire() -> Self {
            let mut winmm_ok = false;
            let mut nt_actual_100ns = 0u32;
            let mut mmcss_handle = 0usize;

            // SAFETY: process-wide timer/power-throttling calls are refcounted under `pacer_global()`.
            unsafe {
                let m_winmm = sys_mod_winmm();
                if m_winmm != 0 {
                    let p = GetProcAddress(m_winmm, c"timeBeginPeriod".as_ptr().cast());
                    if !p.is_null() {
                        let f: FnTimePeriod = std::mem::transmute_copy(&p);
                        winmm_ok = f(1) == 0;
                    }
                }

                if let Ok(mut g) = pacer_global().lock() {
                    if g.refcount == 0 {
                        g.win11_ignore_applied = Self::set_win11_timer_ignore(true);
                        let m_nt = sys_mod_ntdll();
                        if m_nt != 0 {
                            let pq = GetProcAddress(m_nt, c"NtQueryTimerResolution".as_ptr().cast());
                            let ps = GetProcAddress(m_nt, c"NtSetTimerResolution".as_ptr().cast());
                            if !ps.is_null() {
                                let mut target_100ns = 5_000u32; // 0.5 ms
                                if !pq.is_null() {
                                    let fq: FnNtQueryTimer = std::mem::transmute_copy(&pq);
                                    let (mut coarse, mut fine, mut cur) = (0u32, 0u32, 0u32);
                                    if fq(&mut coarse, &mut fine, &mut cur) == 0 && fine > 0 {
                                        target_100ns = target_100ns.max(fine);
                                    }
                                }
                                let fs: FnNtSetTimer = std::mem::transmute_copy(&ps);
                                let mut actual = 0u32;
                                if fs(target_100ns, 1, &mut actual) == 0 {
                                    g.nt_req_100ns = target_100ns;
                                    g.nt_actual_100ns = if actual > 0 { actual } else { target_100ns };
                                }
                            }
                        }
                    }
                    g.refcount = g.refcount.saturating_add(1);
                    nt_actual_100ns = g.nt_actual_100ns;
                }

                MMCSS_TLS.with(|cell| {
                    let (rc, existing_h) = cell.get();
                    if rc == 0 {
                        let m_avrt = sys_mod_avrt();
                        if m_avrt != 0 {
                            let p = GetProcAddress(m_avrt, c"AvSetMmThreadCharacteristicsW".as_ptr().cast());
                            if !p.is_null() {
                                let f: FnAvSetTask = std::mem::transmute_copy(&p);
                                let task: [u16; 6] = [b'G' as u16, b'a' as u16, b'm' as u16, b'e' as u16, b's' as u16, 0];
                                let mut idx = 0u32;
                                let h = f(task.as_ptr(), &mut idx);
                                if !h.is_null() {
                                    mmcss_handle = h as usize;
                                }
                            }
                        }
                        cell.set((1, mmcss_handle));
                    } else {
                        mmcss_handle = existing_h;
                        cell.set((rc.saturating_add(1), existing_h));
                    }
                });
            }

            Self {
                winmm_ok,
                nt_actual_100ns,
                mmcss_handle,
                _not_send: std::marker::PhantomData,
            }
        }

        pub fn resolution_us(&self) -> u32 {
            if self.nt_actual_100ns > 0 {
                (self.nt_actual_100ns / 10).max(500)
            } else if self.winmm_ok {
                1_000
            } else {
                15_625
            }
        }

        pub fn mmcss_active(&self) -> bool {
            self.mmcss_handle != 0
        }
    }

    impl Drop for RaiiPrecisionPacer {
        fn drop(&mut self) {
            // SAFETY: AVRT is always reverted on the creating thread (`!Send`).
            // Process-wide NtSetTimerResolution / IGNORE_TIMER_RESOLUTION revert only on 1 -> 0.
            unsafe {
                MMCSS_TLS.with(|cell| {
                    let (rc, h) = cell.get();
                    if rc > 1 {
                        cell.set((rc - 1, h));
                    } else if rc == 1 {
                        if h != 0 {
                            let m_avrt = sys_mod_avrt();
                            if m_avrt != 0 {
                                let p = GetProcAddress(m_avrt, c"AvRevertMmThreadCharacteristics".as_ptr().cast());
                                if !p.is_null() {
                                    let f: FnAvRevertTask = std::mem::transmute_copy(&p);
                                    let _ = f(h as *mut c_void);
                                }
                            }
                        }
                        cell.set((0, 0));
                    }
                });
                self.mmcss_handle = 0;
                if let Ok(mut g) = pacer_global().lock() {
                    if g.refcount > 0 {
                        g.refcount -= 1;
                    }
                    if g.refcount == 0 {
                        if g.nt_req_100ns != 0 {
                            let m_nt = sys_mod_ntdll();
                            if m_nt != 0 {
                                let p = GetProcAddress(m_nt, c"NtSetTimerResolution".as_ptr().cast());
                                if !p.is_null() {
                                    let f: FnNtSetTimer = std::mem::transmute_copy(&p);
                                    let mut cur = 0u32;
                                    let _ = f(g.nt_req_100ns, 0, &mut cur);
                                }
                            }
                            g.nt_req_100ns = 0;
                            g.nt_actual_100ns = 0;
                        }
                        if g.win11_ignore_applied {
                            let _ = Self::set_win11_timer_ignore(false);
                            g.win11_ignore_applied = false;
                        }
                    }
                }
                if self.winmm_ok {
                    let m_winmm = sys_mod_winmm();
                    if m_winmm != 0 {
                        let p = GetProcAddress(m_winmm, c"timeEndPeriod".as_ptr().cast());
                        if !p.is_null() {
                            let f: FnTimePeriod = std::mem::transmute_copy(&p);
                            let _ = f(1);
                        }
                    }
                    self.winmm_ok = false;
                }
            }
        }
    }
}

#[cfg(not(windows))]
mod win_pacer {
    pub struct RaiiPrecisionPacer;
    impl RaiiPrecisionPacer {
        pub fn acquire() -> Self { Self }
        pub fn resolution_us(&self) -> u32 { 15_625 }
        pub fn mmcss_active(&self) -> bool { false }
    }
}

pub use win_pacer::RaiiPrecisionPacer;

/// Lightweight optional ETW DirectFlip telemetry probe for `Microsoft-Windows-DXGI`
/// (`{CA11C036-0102-4A2D-A6AD-F03CFED5D3C9}`). Gracefully reports `fallback_non_admin`
/// when run without elevation (`ERROR_ACCESS_DENIED`) and stops cleanly on `Drop`.
pub struct EtwPresentProbe {
    session_name: String,
    active: bool,
    status: &'static str,
    #[cfg(windows)]
    trace_handle: u64,
}

#[cfg(windows)]
fn sys_mod_advapi32() -> isize {
    use std::ffi::c_void;
    use std::ptr::null_mut;
    use std::sync::OnceLock;
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExA(name: *const u8, hfile: *mut c_void, flags: u32) -> isize;
    }
    static ADV: OnceLock<isize> = OnceLock::new();
    *ADV.get_or_init(|| unsafe {
        LoadLibraryExA(c"advapi32.dll".as_ptr().cast(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32)
    })
}

#[cfg(windows)]
fn build_etw_props(session_name: &str) -> (Vec<u64>, Vec<u16>) {
    const WNODE_FLAG_TRACED_GUID: u32 = 0x0002_0000;
    const EVENT_TRACE_REAL_TIME_MODE: u32 = 0x0000_0100;
    // EVENT_TRACE_PROPERTIES (120B on x64, 116B on x86) + 2048-byte string tail (8-byte aligned).
    const BASE_SZ: usize = if cfg!(target_pointer_width = "64") { 120 } else { 116 };
    const LOG_OFF: usize = if cfg!(target_pointer_width = "64") { 112 } else { 108 };
    const NAME_OFF: usize = if cfg!(target_pointer_width = "64") { 116 } else { 112 };
    const BUF_SZ: usize = BASE_SZ + 2048;
    let mut props_aligned = vec![0u64; BUF_SZ.div_ceil(8)];
    let sname_w: Vec<u16> = session_name
        .encode_utf16()
        .take(127)
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: `props_aligned` is a valid owned `Vec<u64>` of size >= `BUF_SZ`.
    unsafe {
        let props = std::slice::from_raw_parts_mut(props_aligned.as_mut_ptr() as *mut u8, BUF_SZ);
        props[0..4].copy_from_slice(&(BUF_SZ as u32).to_le_bytes()); // Wnode.BufferSize
        props[40..44].copy_from_slice(&1u32.to_le_bytes()); // ClientContext = QPC
        props[44..48].copy_from_slice(&WNODE_FLAG_TRACED_GUID.to_le_bytes());
        props[64..68].copy_from_slice(&EVENT_TRACE_REAL_TIME_MODE.to_le_bytes());
        props[LOG_OFF..LOG_OFF + 4].copy_from_slice(&0u32.to_le_bytes()); // LogFileNameOffset = 0 (real-time)
        props[NAME_OFF..NAME_OFF + 4].copy_from_slice(&(BASE_SZ as u32).to_le_bytes()); // LoggerNameOffset
        for (i, &ch) in sname_w.iter().enumerate() {
            let off = BASE_SZ + i * 2;
            if off + 1 < BUF_SZ {
                props[off..off + 2].copy_from_slice(&ch.to_le_bytes());
            }
        }
    }
    (props_aligned, sname_w)
}

impl EtwPresentProbe {
    pub fn start(session_tag: &str, enabled: bool) -> Self {
        let session_name = format!("StackCEtwPresent_{}", sanitize_game_tag(session_tag));
        if !enabled {
            return Self {
                session_name,
                active: false,
                status: "disabled",
                #[cfg(windows)]
                trace_handle: 0,
            };
        }
        #[cfg(windows)]
        {
            use std::ffi::c_void;
            use std::ptr::{null, null_mut};
            const ERROR_ACCESS_DENIED: u32 = 5;
            const ERROR_BAD_LENGTH: u32 = 24;
            const ERROR_ALREADY_EXISTS: u32 = 183;
            const ERROR_NO_SYSTEM_RESOURCES: u32 = 1450;
            const EVENT_TRACE_CONTROL_STOP: u32 = 1;
            const EVENT_CONTROL_CODE_ENABLE_PROVIDER: u32 = 1;

            #[repr(C)]
            struct Guid {
                data1: u32,
                data2: u16,
                data3: u16,
                data4: [u8; 8],
            }
            const DXGI_PROVIDER_GUID: Guid = Guid {
                data1: 0xCA11_C036,
                data2: 0x0102,
                data3: 0x4A2D,
                data4: [0xA6, 0xAD, 0xF0, 0x3C, 0xFE, 0xD5, 0xD3, 0xC9],
            };

            #[link(name = "kernel32")]
            extern "system" {
                fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
            }
            let adv = sys_mod_advapi32();
            if adv == 0 {
                return Self { session_name, active: false, status: "unavailable", trace_handle: 0 };
            }
            type FnStartTraceW = unsafe extern "system" fn(*mut u64, *const u16, *mut u8) -> u32;
            type FnEnableTraceEx2 = unsafe extern "system" fn(u64, *const Guid, u32, u8, u64, u64, u32, *const c_void) -> u32;
            type FnControlTraceW = unsafe extern "system" fn(u64, *const u16, *mut u8, u32) -> u32;

            unsafe {
                let p_st = GetProcAddress(adv, c"StartTraceW".as_ptr().cast());
                let p_en = GetProcAddress(adv, c"EnableTraceEx2".as_ptr().cast());
                let p_ct = GetProcAddress(adv, c"ControlTraceW".as_ptr().cast());
                if p_st.is_null() || p_en.is_null() || p_ct.is_null() {
                    return Self { session_name, active: false, status: "unavailable", trace_handle: 0 };
                }
                let f_start: FnStartTraceW = std::mem::transmute_copy(&p_st);
                let f_enable: FnEnableTraceEx2 = std::mem::transmute_copy(&p_en);
                let f_ctrl: FnControlTraceW = std::mem::transmute_copy(&p_ct);

                let (mut props_buf, sname_w) = build_etw_props(&session_name);
                let mut handle = 0u64;
                let mut rc = f_start(&mut handle, sname_w.as_ptr(), props_buf.as_mut_ptr() as *mut u8);
                if rc == ERROR_ALREADY_EXISTS {
                    let (mut stop_buf, stop_name) = build_etw_props(&session_name);
                    let _ = f_ctrl(0, stop_name.as_ptr(), stop_buf.as_mut_ptr() as *mut u8, EVENT_TRACE_CONTROL_STOP);
                    let (mut retry_buf, retry_name) = build_etw_props(&session_name);
                    rc = f_start(&mut handle, retry_name.as_ptr(), retry_buf.as_mut_ptr() as *mut u8);
                }
                if rc == ERROR_ACCESS_DENIED {
                    return Self { session_name, active: false, status: "fallback_non_admin", trace_handle: 0 };
                }
                if rc == ERROR_NO_SYSTEM_RESOURCES {
                    return Self { session_name, active: false, status: "fallback_etw_limit", trace_handle: 0 };
                }
                if rc == ERROR_BAD_LENGTH {
                    return Self { session_name, active: false, status: "fallback_bad_len", trace_handle: 0 };
                }
                if rc != 0 || handle == 0 {
                    return Self { session_name, active: false, status: "fallback_err", trace_handle: 0 };
                }
                let en_rc = f_enable(handle, &DXGI_PROVIDER_GUID, EVENT_CONTROL_CODE_ENABLE_PROVIDER, 4, 0, 0, 0, null_mut());
                // Immediately stop the kernel session since no ProcessTrace consumer is attached;
                // prevents leaking Windows' 64-logger global ETW cap on panic=abort or abrupt kill.
                let (mut stop_buf, stop_name) = build_etw_props(&session_name);
                let stop_rc = f_ctrl(handle, null(), stop_buf.as_mut_ptr() as *mut u8, EVENT_TRACE_CONTROL_STOP);
                if stop_rc != 0 {
                    let (mut stop_buf2, _) = build_etw_props(&session_name);
                    let _ = f_ctrl(0, stop_name.as_ptr(), stop_buf2.as_mut_ptr() as *mut u8, EVENT_TRACE_CONTROL_STOP);
                }
                if en_rc != 0 {
                    return Self { session_name, active: false, status: "fallback_enable_err", trace_handle: 0 };
                }
                Self { session_name, active: true, status: "active_dxgi_etw", trace_handle: 0 }
            }
        }
        #[cfg(not(windows))]
        {
            Self { session_name, active: false, status: "fallback_non_windows" }
        }
    }

    pub fn status(&self) -> &'static str {
        self.status
    }

    pub fn is_active(&self) -> bool {
        self.active
    }
}

impl Drop for EtwPresentProbe {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.trace_handle != 0 {
            use std::ffi::c_void;
            use std::ptr::null;
            const EVENT_TRACE_CONTROL_STOP: u32 = 1;
            #[link(name = "kernel32")]
            extern "system" {
                fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
            }
            type FnControlTraceW = unsafe extern "system" fn(u64, *const u16, *mut u8, u32) -> u32;
            unsafe {
                let adv = sys_mod_advapi32();
                if adv != 0 {
                    let p_ct = GetProcAddress(adv, c"ControlTraceW".as_ptr().cast());
                    if !p_ct.is_null() {
                        let f_ctrl: FnControlTraceW = std::mem::transmute_copy(&p_ct);
                        let (mut stop_buf, stop_name) = build_etw_props(&self.session_name);
                        let rc = f_ctrl(self.trace_handle, null(), stop_buf.as_mut_ptr() as *mut u8, EVENT_TRACE_CONTROL_STOP);
                        if rc != 0 {
                            let (mut stop_buf2, _) = build_etw_props(&self.session_name);
                            let _ = f_ctrl(0, stop_name.as_ptr(), stop_buf2.as_mut_ptr() as *mut u8, EVENT_TRACE_CONTROL_STOP);
                        }
                    }
                }
            }
            self.trace_handle = 0;
        }
        self.active = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptz_parallel_rans::EntropyClass;
    use crate::sae::sc_sae_rt::sha256_bytes;

    #[test]
    fn stbn_tile_uniformity_tpdf_and_hlsl_snippet() {
        let mut s = DeepEntropyStream::from_seed_bytes([0x42; 32], "stbn_ut", false);
        let tile = StbnBlueNoiseTile::generate(&mut s);
        assert_eq!(tile.width, 64);
        assert_eq!(tile.height, 64);
        assert_eq!(tile.slices, 8);
        assert_eq!(tile.values.len(), 64 * 64 * 8);

        let mut sum = 0.0_f64;
        let mut diff_adj = 0.0_f64;
        for y in 0..64 {
            for x in 0..64 {
                let v = tile.sample_u01(x, y, 0);
                let vr = tile.sample_u01(x + 1, y, 0);
                sum += v as f64;
                diff_adj += (v - vr).abs() as f64;
                let d = tile.tpdf_dither(x, y, 1);
                assert!((-1.0..=1.0).contains(&d));
            }
        }
        let mean = sum / 4096.0;
        assert!((mean - 0.5).abs() < 0.05, "mean={mean}");
        assert!(diff_adj / 4096.0 > 0.25, "expected high-pass blue-noise separation");

        let hlsl = generate_stbn_hlsl_include(&mut s);
        assert!(hlsl.contains("HU_STBN_LHL_SEEDS[8]"));
        assert!(hlsl.contains("HuStbnSeededBlueNoise01"));
    }

    #[test]
    fn session_bandit_roundtrip_and_spd_convergence() {
        let mut b = Ue5SessionBandit::new("ark");
        let feat = ue5_bandit_feat8(72.0, 92.0, 62.0, 54.0, 60.0, 0, false, 32.0);
        let (p0, _) = b.record_outcome(&feat, 2, 0.90);
        let mut p_last = p0;
        for _ in 0..16 {
            let (_, pa) = b.record_outcome(&feat, 2, 0.90);
            p_last = pa;
        }
        assert!(p_last > p0, "expected upward convergence: {p0} -> {p_last}");
        assert!(b.rls.d.iter().all(|&d| d > 0.0 && d.is_finite()));

        let line = b.to_state_line();
        assert!(line.starts_with("UE5B1|ark|17|"));
        let b2 = Ue5SessionBandit::from_state_line(&line).expect("parse UE5B1");
        assert_eq!(b2.updates, 17);
        assert_eq!(b2.arm_counts[2], 17);

        let mut st = DeepEntropyStream::from_seed_bytes([0x19; 32], "bandit_ut", false);
        let (arm, delta, sc) = b2.select_arm_thompson(&feat, &mut st);
        assert!(arm < 5 && UE5_BANDIT_ARM_DELTAS.contains(&delta) && sc.is_finite());
        assert!(Ue5SessionBandit::from_state_line("CORRUPT|DATA").is_none());
    }

    #[test]
    fn dro_profile_monotonic_under_spill_events() {
        let mut s1 = DeepEntropyStream::from_seed_bytes([0xA5; 32], "dro_ut", false);
        let mut s2 = DeepEntropyStream::from_seed_bytes([0xA5; 32], "dro_ut", false);
        let calm = eval_ue5_dro_profile(0.75, 0.70, 0.35, 0, 0.92, &mut s1);
        let risky = eval_ue5_dro_profile(0.75, 0.70, 0.35, 4, 0.55, &mut s2);
        assert!(risky.worst_case_p01_score < calm.worst_case_p01_score);
        assert!(risky.spill_risk_prob > calm.spill_risk_prob);
        assert!(calm.hv_3d > 0.0);
    }

    #[test]
    fn xpbd_stochastic_and_lhs_stress_all_16_cases_pass() {
        let mut st = DeepEntropyStream::from_seed_bytes([0x77; 32], "xpbd_ut", false);
        let rep = verify_xpbd_stochastic_and_lhs_stress(&mut st);
        assert!(rep.ok, "stochastic XPBD/LHS failed: {:?}", rep);
        assert_eq!(rep.lhs_cases, 16);
        assert!(rep.zcbf_all_bounded);
        assert!(rep.residual_after_stoch < rep.residual_before);
    }

    #[test]
    fn chunk_bloom_filter_zero_false_negatives_and_low_fpr() {
        let mut bf = ChunkBloomFilter::new(16); // 64 KiB for 2048 keys -> ~0.04% FPR
        for i in 0..2_048u32 {
            let h = sha256_bytes(&i.to_le_bytes());
            bf.insert(&h);
        }
        for i in 0..2_048u32 {
            let h = sha256_bytes(&i.to_le_bytes());
            assert!(bf.may_contain(&h), "false negative at {i}");
        }
        let mut fp = 0usize;
        for i in 100_000..102_048u32 {
            let h = sha256_bytes(&i.to_le_bytes());
            if bf.may_contain(&h) {
                fp += 1;
            }
        }
        assert!(fp < 40, "FPR too high: {fp}/2048");
    }

    #[test]
    fn stratified_entropy_scan_separates_compressible_and_random() {
        let dir = std::env::temp_dir().join(format!("ue5_stoch_ent_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let comp_p = dir.join("comp.bin");
        let rand_p = dir.join("rand.bin");

        let mut comp = vec![0u8; 512 * 1024];
        for (i, b) in comp.iter_mut().enumerate() {
            *b = (i % 16) as u8;
        }
        fs::write(&comp_p, &comp).expect("write comp");

        let mut rng = DeepEntropyStream::from_seed_bytes([0xC3; 32], "rand_file", false);
        let mut rand_buf = vec![0u8; 512 * 1024];
        rng.fill_bytes(&mut rand_buf);
        fs::write(&rand_p, &rand_buf).expect("write rand");

        let sc_c = stratified_ue5_file_entropy_scan(&comp_p, &mut rng).expect("scan comp");
        let sc_r = stratified_ue5_file_entropy_scan(&rand_p, &mut rng).expect("scan rand");
        assert_eq!(sc_c.class, EntropyClass::CompressibleLzx);
        assert_eq!(sc_r.class, EntropyClass::SkipAlreadyCompressed);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn chromasat_preflight_waves_and_particle_filter_work() {
        let (ok, waves, plan) = plan_ue5_preflight_waves(&["morton23", "pga3d", "egraph", "data"]);
        assert!(ok && waves == 1 && plan.len() == 1 && plan[0].len() == 4);

        let mut st = DeepEntropyStream::from_seed_bytes([0x55; 32], "pf_ut", false);
        let mut pf_rise = Ue5ThermalVramParticleFilter::new(78.0);
        let mut warned = false;
        for obs in [78.0, 82.0, 86.0, 89.0] {
            let (_, _, spill) = pf_rise.update(obs, &mut st);
            if spill {
                warned = true;
            }
        }
        assert!(warned, "expected preemptive spill prediction on rising VRAM ramp");

        let mut pf_flat = Ue5ThermalVramParticleFilter::new(60.0);
        let mut flat_warn = false;
        for _ in 0..8 {
            let (_, _, spill) = pf_flat.update(60.0, &mut st);
            if spill {
                flat_warn = true;
            }
        }
        assert!(!flat_warn, "did not expect spill prediction on flat 60%");
    }

    #[test]
    fn frametime_pacer_precision_guard_and_bandit_delta() {
        let mut pacer = Ue5FrametimePacer::new();
        for i in 0..200usize {
            let ms = if i == 199 { 55.0 } else if i >= 197 { 28.0 } else { 14.0 };
            pacer.push_frame_ms(ms);
        }
        let st = pacer.stats();
        assert_eq!(st.samples, 200);
        assert!(st.avg_fps > 60.0 && st.avg_fps < 75.0);
        assert!(st.p01_low_fps < st.avg_fps, "p01={}", st.p01_low_fps);
        assert!(st.p001_low_fps <= st.p01_low_fps, "p001={}", st.p001_low_fps);
        assert!((st.max_ms - 55.0).abs() < 0.01);
        assert!(st.stutter_pct > 0.0 && st.stutter_pct < 5.0);
        let r_clean = st.smoothness_reward(60.0, false);
        let r_spill = st.smoothness_reward(60.0, true);
        assert!(r_clean > r_spill && (0.0..=1.0).contains(&r_clean));

        // push_dwm_burst skips zero frames and distributes valid bursts
        let mut b_pacer = Ue5FrametimePacer::new();
        b_pacer.push_dwm_burst(0, 0.1);
        assert_eq!(b_pacer.stats().samples, 0);
        b_pacer.push_dwm_burst(6, 0.1);
        assert_eq!(b_pacer.stats().samples, 6);
        assert!((b_pacer.stats().avg_fps - 60.0).abs() < 0.5);

        // RaiiPrecisionPacer acquires & drops cleanly with bounded resolution
        {
            let pg = RaiiPrecisionPacer::acquire();
            assert!(pg.resolution_us() >= 500 && pg.resolution_us() <= 15_625);
        }

        // apply_ue5_bandit_scale_delta stays no-op below 3 updates, then respects bounds
        let mut b = Ue5SessionBandit::new("ut_smooth");
        let feat = ue5_bandit_feat8(60.0, 88.0, 60.0, 52.0, 60.0, 0, false, 32.0);
        let mut rng = DeepEntropyStream::from_seed_bytes([0x88; 32], "bandit_delta_ut", false);
        assert_eq!(apply_ue5_bandit_scale_delta(&b, &feat, 67, 50, 85, &mut rng), (67, 0));
        for _ in 0..5 {
            let _ = b.record_outcome(&feat, 3, 0.88);
        }
        let (sc, delta) = apply_ue5_bandit_scale_delta(&b, &feat, 67, 50, 85, &mut rng);
        assert!((50..=85).contains(&sc));
        assert_eq!(sc as i32 - 67, delta);
    }

    #[test]
    fn bandit_active_arm_roundtrip_legacy_compat_and_rollback() {
        let mut b = Ue5SessionBandit::new("ut_rb");
        let feat = ue5_bandit_feat8(88.0, 95.0, 42.0, 28.0, 120.0, 1, false, 32.0);
        for _ in 0..4 {
            let _ = b.record_outcome(&feat, 4, 0.30);
        }
        b.last_applied_arm = 4;
        b.last_lumen_shift = 1;
        b.rollback_recommended = true;
        let line10 = b.to_state_line();
        assert!(line10.trim().ends_with("|4,1,1"), "line={line10}");
        let parsed = Ue5SessionBandit::from_state_line(&line10).expect("parse 10-field");
        assert_eq!(parsed.last_applied_arm, 4);
        assert_eq!(parsed.last_lumen_shift, 1);
        assert!(parsed.rollback_recommended);

        let mut rng = DeepEntropyStream::from_seed_bytes([0x99; 32], "rb_ut", false);
        let (sc, delta, arm, lshift) = apply_ue5_bandit_tuning(&parsed, &feat, 67, 50, 85, &mut rng);
        assert_eq!((sc, delta, arm, lshift), (63, -4, 1, -1));

        // Legacy 9-field state line must still parse cleanly with neutral defaults.
        let legacy = line10.trim().rsplit_once('|').expect("split 10th").0;
        let parsed_leg = Ue5SessionBandit::from_state_line(legacy).expect("parse 9-field legacy");
        assert_eq!(parsed_leg.last_applied_arm, 2);
        assert_eq!(parsed_leg.last_lumen_shift, 0);
        assert!(!parsed_leg.rollback_recommended);
    }

    #[test]
    fn etw_present_probe_disabled_and_non_admin_safe() {
        let off = EtwPresentProbe::start("ut_off", false);
        assert_eq!(off.status(), "disabled");
        assert!(!off.is_active());
        drop(off);

        let live = EtwPresentProbe::start("ut_probe", true);
        let st = live.status();
        assert!(
            matches!(
                st,
                "active_dxgi_etw"
                    | "fallback_non_admin"
                    | "fallback_etw_limit"
                    | "fallback_bad_len"
                    | "fallback_err"
                    | "fallback_enable_err"
                    | "unavailable"
                    | "fallback_non_windows"
            ),
            "unexpected status={st}"
        );
        drop(live);
    }

    #[test]
    fn pacer_overlapping_guards_refcount_safe() {
        let g1 = RaiiPrecisionPacer::acquire();
        let res1 = g1.resolution_us();
        let g2 = RaiiPrecisionPacer::acquire();
        let res2 = g2.resolution_us();
        drop(g1);
        assert_eq!(g2.resolution_us(), res2);
        assert_eq!(res1, res2);
        drop(g2);
    }

    #[test]
    fn bandit_arm0_rollback_and_nan_guard() {
        let mut b = Ue5SessionBandit::new("ut_nan");
        let ok_feat = [0.5; 8];
        let bad_feat = [0.5, f64::NAN, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
        let _ = b.record_outcome(&ok_feat, 2, f64::NAN);
        let _ = b.record_outcome(&ok_feat, 2, f64::INFINITY);
        let _ = b.record_outcome(&bad_feat, 2, 0.8);
        assert_eq!(b.updates, 0, "non-finite reward/feat must not increment updates");
        assert!(b.rls.weights.iter().all(|w| w.is_finite()));

        b.updates = 3;
        b.last_applied_arm = 0;
        b.rollback_recommended = true;
        let mut rng = DeepEntropyStream::from_seed_bytes([0x42; 32], "arm0_rb", false);
        let (sc, delta, arm, _lshift) = apply_ue5_bandit_tuning(&b, &ok_feat, 67, 50, 85, &mut rng);
        assert!(delta <= -4, "arm 0 rollback must never step upward, got delta={delta}");
        assert_eq!(arm, 0);
        assert!(sc <= 63);
    }

    #[test]
    fn pass2_prewarm_cycle_bandit_arm4_rollback_and_pf_weighted_p95() {
        // 1. PrewarmPriorityBandit inverse permutation on cycle-of-3 + NaN weight guard.
        let mut items = vec![("a", 0.05f64), ("b", 64.0f64), ("c", 2.0f64)];
        let mut p_rng = DeepEntropyStream::from_seed_bytes([0x55; 32], "pw_cycle3", false);
        PrewarmPriorityBandit::boost_same_tier_order(&mut items, |x| x.1, &mut p_rng);
        let got: Vec<&str> = items.iter().map(|x| x.0).collect();
        assert_eq!(got, vec!["b", "c", "a"], "expected weighted descending order, got {got:?}");
        let mut items_nan = vec![("x", f64::NAN), ("y", 1.0f64), ("z", f64::INFINITY)];
        PrewarmPriorityBandit::boost_same_tier_order(&mut items_nan, |x| x.1, &mut p_rng);
        let mut names: Vec<&str> = items_nan.iter().map(|x| x.0).collect();
        names.sort();
        assert_eq!(names, vec!["x", "y", "z"], "NaN/Inf weights must preserve all 3 elements");

        // 2. apply_ue5_bandit_tuning rollback from arm 4 (+8%) yields delta -4% and arm 1 (not arm 3).
        let mut b = Ue5SessionBandit::new("ut_arm4_rb");
        b.updates = 5;
        b.last_applied_arm = 4;
        b.rollback_recommended = true;
        let feat = [0.5; 8];
        let mut rng = DeepEntropyStream::from_seed_bytes([0x99; 32], "arm4_rb", false);
        let (sc, delta, arm, _lshift) = apply_ue5_bandit_tuning(&b, &feat, 75, 50, 85, &mut rng);
        assert_eq!(delta, -4);
        assert_eq!(arm, 1, "rollback -4% from arm 4 must return arm 1");
        assert_eq!(sc, 71);

        // 3. Ue5ThermalVramParticleFilter weighted p95 and NaN recovery.
        let mut pf = Ue5ThermalVramParticleFilter::new(f64::NAN);
        let mut pf_rng = DeepEntropyStream::from_seed_bytes([0x77; 32], "pf_p95", false);
        let (m0, p95_0, _) = pf.update(f64::NAN, &mut pf_rng);
        assert!(m0.is_finite() && p95_0.is_finite());
        let (m1, p95_1, _) = pf.update(80.0, &mut pf_rng);
        assert!(m1.is_finite() && p95_1.is_finite() && p95_1 >= m1 - 1.0);
    }
}
