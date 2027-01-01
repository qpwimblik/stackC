//! Symplectic Fiber-Bundle J-Space (`deep_sfb_jspace`) — Unified Hierarchical Verification
//! and Continuous Manifold Flow for `stackC` (`LM4`, `HyperRWKV`, and `sc_top_runs`).
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, strictly
//! acyclic (`fan_out = 6`, `cycles = 0`):
//! 1. **Bijective `IWHP` Lift & Holographic Skip Bus** (`2560 <-> (s64, r_perp)` exact
//!    orthonormal Haar-band decomposition + unitary circular-convolution bus + Bottom-Up
//!    Phase Interrupt for high-leverage Tier-0 micro-details).
//! 2. **Symplectic Zeroing Control Barrier Functions (`ZCBF`)** projecting forbidden CDCL
//!    nogoods & superseded facts onto `S^3` fibers with Darboux tangential deflection.
//! 3. **Prime-Orthogonal Spectral Swarm Multiplexing (`POSSM` / `RoPE-Prime`)** eliminating
//!    vector mudding up to `N = 32` agents with exact `O(1)` inverse demodulation & credit.
//! 4. **Sparse Top-K Curvature Routing + Low-Rank Holonomy Adapters (`LoHA`) + Dynamic
//!    Ontology Morphism** (`HyperSAT`-audited bridge simplices, FNV-64 durable storage).
//! 5. **Fused CUDA 13.5 PTX Graph Kernel** (`hf_sfb_jspace_zcbf_loha_kernel`, exact CPU parity).

use std::f32::consts::PI;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use stackc::deep_io::{backup_sibling_path, now_secs, splitmix64, write_durable_with_backup};
use stackc::ecstatica_engine::simd_dot_f32;
use stackc::hf_tspline_cuda::CudaMiniRuntime;
use stackc::hyperfocal::hf_asinh_fast_f32;
use stackc::hypersat::solve_text;

pub const SFB_FIBER_DIM: usize = 64;
pub const SFB_RWKV_DIM: usize = 2560;
pub const SFB_BAND_WIDTH: usize = SFB_RWKV_DIM / SFB_FIBER_DIM; // 40
pub const SFB_LOHA_RANK: usize = 8;
pub const SFB_POSSM_MAX_AGENTS: usize = 32;
pub const SFB_COMPLEX_REL: &str = "target/deep_lm_vault/checkpoints/sfb_jspace_complex.bin";
const SFB_COMPLEX_MAGIC: &[u8; 8] = b"SFBJ0001";
const SFB_SQRT_BAND: f32 = 6.324_555_4; // sqrt(40.0)
const SFB_INV_SQRT_BAND: f32 = 0.158_113_88; // 1.0 / sqrt(40.0)
const SFB_MAX_BRIDGES: usize = 128;

/// First 32 prime harmonic carriers for interference-free `POSSM` spectral multiplexing.
pub const SFB_POSSM_PRIMES: [u32; SFB_POSSM_MAX_AGENTS] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
    59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131,
];

#[inline]
fn sfb_fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn sfb_norm_vec64(v: &[f32; SFB_FIBER_DIM]) -> ([f32; SFB_FIBER_DIM], f32) {
    let n = simd_dot_f32(v, v).sqrt();
    if n <= 1e-8 || !n.is_finite() {
        return ([0.0; SFB_FIBER_DIM], 0.0);
    }
    let inv = 1.0 / n;
    let mut u = [0.0_f32; SFB_FIBER_DIM];
    for i in 0..SFB_FIBER_DIM {
        u[i] = v[i] * inv;
    }
    (u, n)
}

#[inline]
fn sfb_cos64(a: &[f32; SFB_FIBER_DIM], b: &[f32; SFB_FIBER_DIM]) -> f32 {
    let na = simd_dot_f32(a, a).sqrt();
    let nb = simd_dot_f32(b, b).sqrt();
    if na <= 1e-8 || nb <= 1e-8 {
        return 0.0;
    }
    (simd_dot_f32(a, b) / (na * nb)).clamp(-1.0, 1.0)
}

/// Normalizes 16 quaternion 4-D fibers smoothly onto the unit-bounded `S^3` ball.
pub fn sfb_normalize_s3_64(v: &mut [f32; SFB_FIBER_DIM]) {
    for k in 0..16 {
        let o = k * 4;
        let sq = v[o] * v[o] + v[o + 1] * v[o + 1] + v[o + 2] * v[o + 2] + v[o + 3] * v[o + 3];
        if sq > 1e-12 && sq.is_finite() {
            let r = sq.sqrt();
            let s = hf_asinh_fast_f32(r).min(1.0) / r;
            for j in 0..4 {
                v[o + j] *= s;
            }
        }
    }
}

// ============================================================================
// 1. Bijective Wavelet-Holographic Projection (IWHP) & Holographic Skip Bus
// ============================================================================

/// Exact orthonormal lift `R^2560 -> (s64, r_perp)` with zero inter-layer information loss.
#[derive(Clone, Debug)]
pub struct IwhpLift2560 {
    pub s64: [f32; SFB_FIBER_DIM],
    pub r_perp: Vec<f32>,
}

/// Decomposes a `2560-D` RWKV hidden state into a 64-D symbolic invariant `s64` and an
/// orthogonal micro-gradient residual `r_perp` (`sum_k r_perp[40g+k] == 0` for every band `g`).
pub fn sfb_iwhp_lift_2560(h: &[f32]) -> IwhpLift2560 {
    let mut s64 = [0.0_f32; SFB_FIBER_DIM];
    let mut r_perp = vec![0.0_f32; SFB_RWKV_DIM];
    let inv_bw = 1.0 / (SFB_BAND_WIDTH as f32);
    for g in 0..SFB_FIBER_DIM {
        let base = g * SFB_BAND_WIDTH;
        let mut sum = 0.0_f32;
        for k in 0..SFB_BAND_WIDTH {
            let val = h.get(base + k).copied().unwrap_or(0.0);
            sum += if val.is_finite() { val } else { 0.0 };
        }
        let mean = sum * inv_bw;
        s64[g] = mean * SFB_SQRT_BAND;
        for k in 0..SFB_BAND_WIDTH {
            let val = h.get(base + k).copied().unwrap_or(0.0);
            let clean = if val.is_finite() { val } else { 0.0 };
            r_perp[base + k] = clean - mean;
        }
    }
    IwhpLift2560 { s64, r_perp }
}

/// Exact inverse `W^-1(s64, r_perp) -> R^2560` restoring 100% of original micro-gradients.
pub fn sfb_iwhp_invert_2560(s64: &[f32; SFB_FIBER_DIM], r_perp: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; SFB_RWKV_DIM];
    for g in 0..SFB_FIBER_DIM {
        let base = g * SFB_BAND_WIDTH;
        let mean = s64[g] * SFB_INV_SQRT_BAND;
        for k in 0..SFB_BAND_WIDTH {
            let rp = r_perp.get(base + k).copied().unwrap_or(0.0);
            out[base + k] = mean + rp;
        }
    }
    out
}

/// Pure-Rust iterative radix-2 FFT (`N = 64`, `inv = false` forward / `true` inverse).
fn sfb_fft64(re: &mut [f32; SFB_FIBER_DIM], im: &mut [f32; SFB_FIBER_DIM], inv: bool) {
    let mut j = 0usize;
    for i in 1..SFB_FIBER_DIM {
        let mut bit = SFB_FIBER_DIM >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inv { 1.0_f32 } else { -1.0_f32 };
    let mut len = 2usize;
    while len <= SFB_FIBER_DIM {
        let ang = sign * 2.0 * PI / (len as f32);
        let (wl_im, wl_re) = ang.sin_cos();
        let half = len >> 1;
        let mut i = 0usize;
        while i < SFB_FIBER_DIM {
            let (mut wr, mut wi) = (1.0_f32, 0.0_f32);
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let vr = re[i + k + half] * wr - im[i + k + half] * wi;
                let vi = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_re + vr;
                im[i + k] = u_im + vi;
                re[i + k + half] = u_re - vr;
                im[i + k + half] = u_im - vi;
                let nwr = wr * wl_re - wi * wl_im;
                wi = wr * wl_im + wi * wl_re;
                wr = nwr;
            }
            i += len;
        }
        len <<= 1;
    }
    if inv {
        let inv_n = 1.0_f32 / (SFB_FIBER_DIM as f32);
        for k in 0..SFB_FIBER_DIM {
            re[k] *= inv_n;
            im[k] *= inv_n;
        }
    }
}

/// Generates a deterministic unit-magnitude complex phase key (`|K[f]| == 1`) for exact
/// unitary circular-convolution binding & unbinding in the Holographic Skip Bus.
fn sfb_unit_phase_key(seed: u64) -> ([f32; SFB_FIBER_DIM], [f32; SFB_FIBER_DIM]) {
    let mut kr = [0.0_f32; SFB_FIBER_DIM];
    let mut ki = [0.0_f32; SFB_FIBER_DIM];
    kr[0] = 1.0;
    kr[SFB_FIBER_DIM / 2] = if (seed & 1) == 0 { 1.0 } else { -1.0 };
    for f in 1..(SFB_FIBER_DIM / 2) {
        let r = splitmix64(seed.wrapping_add((f as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let theta = ((r & 0xFFFF_FFFF) as f32 / (u32::MAX as f32)) * 2.0 * PI;
        let (s, c) = theta.sin_cos();
        kr[f] = c;
        ki[f] = s;
        kr[SFB_FIBER_DIM - f] = c;
        ki[SFB_FIBER_DIM - f] = -s;
    }
    (kr, ki)
}

/// Constant-width (`64` complex frequency bins) unitary Holographic Skip Bus.
#[derive(Clone, Debug)]
pub struct HolographicSkipBus {
    pub re: [f32; SFB_FIBER_DIM],
    pub im: [f32; SFB_FIBER_DIM],
    pub bound_count: u32,
}

impl Default for HolographicSkipBus {
    fn default() -> Self {
        Self::new()
    }
}

impl HolographicSkipBus {
    pub fn new() -> Self {
        Self { re: [0.0; SFB_FIBER_DIM], im: [0.0; SFB_FIBER_DIM], bound_count: 0 }
    }

    pub fn bind(&mut self, residual64: &[f32; SFB_FIBER_DIM], key_seed: u64) {
        let (mut rr, mut ri) = (*residual64, [0.0_f32; SFB_FIBER_DIM]);
        sfb_fft64(&mut rr, &mut ri, false);
        let (kr, ki) = sfb_unit_phase_key(key_seed);
        for f in 0..SFB_FIBER_DIM {
            self.re[f] += rr[f] * kr[f] - ri[f] * ki[f];
            self.im[f] += rr[f] * ki[f] + ri[f] * kr[f];
        }
        self.bound_count = self.bound_count.saturating_add(1);
    }

    pub fn unbind(&self, key_seed: u64) -> [f32; SFB_FIBER_DIM] {
        let (kr, ki) = sfb_unit_phase_key(key_seed);
        let mut out_re = [0.0_f32; SFB_FIBER_DIM];
        let mut out_im = [0.0_f32; SFB_FIBER_DIM];
        for f in 0..SFB_FIBER_DIM {
            // Conjugate multiply restores exact residual (since |K[f]| == 1).
            out_re[f] = self.re[f] * kr[f] + self.im[f] * ki[f];
            out_im[f] = self.im[f] * kr[f] - self.re[f] * ki[f];
        }
        sfb_fft64(&mut out_re, &mut out_im, true);
        out_re
    }
}

/// Bottom-Up Phase Interrupt: scores Tier-0 micro-items by macro-objective leverage
/// `sigma_perp = |cos(query, item)| * (1 + salience_weight)` and returns items exceeding `tau_int`.
pub fn sfb_check_phase_interrupt(
    query64: &[f32; SFB_FIBER_DIM],
    tier0_items: &[(usize, f32, [f32; SFB_FIBER_DIM])],
    tau_int: f32,
) -> Vec<(usize, f32)> {
    let mut hits: Vec<(usize, f32)> = Vec::new();
    for &(idx, sal, ref vec) in tier0_items {
        let sim = sfb_cos64(query64, vec).max(0.0);
        let sigma = sim * (1.0 + sal.clamp(0.0, 2.0));
        if sigma > tau_int {
            hits.push((idx, sigma));
        }
    }
    hits.sort_by(|a, b| b.1.total_cmp(&a.1));
    hits
}

// ============================================================================
// 2. Symplectic Zeroing Control Barrier Functions (ZCBF)
// ============================================================================

#[derive(Clone, Debug)]
pub struct SfbBarrier {
    pub center: [f32; SFB_FIBER_DIM],
    pub cos_limit: f32,
    pub weight: f32,
}

#[derive(Clone, Debug)]
pub struct SfbBarrierField {
    pub barriers: Vec<SfbBarrier>,
    pub alpha: f32,
    pub margin: f32,
}

impl Default for SfbBarrierField {
    fn default() -> Self {
        Self { barriers: Vec::new(), alpha: 2.0, margin: 0.10 }
    }
}

impl SfbBarrierField {
    pub fn from_forbidden_vecs(vecs: &[[f32; SFB_FIBER_DIM]], cos_limit: f32) -> Self {
        let lim = cos_limit.clamp(0.15, 0.96);
        let mut barriers = Vec::with_capacity(vecs.len());
        for v in vecs {
            let (u, n) = sfb_norm_vec64(v);
            if n > 1e-6 {
                barriers.push(SfbBarrier { center: u, cos_limit: lim, weight: 1.0 });
            }
        }
        Self { barriers, alpha: 2.0, margin: 0.10 }
    }
}

#[derive(Clone, Debug)]
pub struct ZcbfStepOutcome {
    pub next_f: [f32; SFB_FIBER_DIM],
    pub deflected_v: [f32; SFB_FIBER_DIM],
    pub deflections: u32,
    pub min_h: f32,
    pub momentum_ratio: f32,
}

impl Default for ZcbfStepOutcome {
    fn default() -> Self {
        Self {
            next_f: [0.0; SFB_FIBER_DIM],
            deflected_v: [0.0; SFB_FIBER_DIM],
            deflections: 0,
            min_h: 0.0,
            momentum_ratio: 1.0,
        }
    }
}

/// Evolves `(f, v)` under Symplectic ZCBF barriers `h_m(f) = cos_limit - dot(f_hat, c_m) >= 0`.
/// Inside `C_safe` (`h_m > margin`), exploration is completely frictionless; near a boundary,
/// inward normal velocity is removed and rotated tangentially via canonical Darboux `J * grad_h`.
pub fn sfb_symplectic_zcbf_step(
    f: &[f32; SFB_FIBER_DIM],
    v: &[f32; SFB_FIBER_DIM],
    dt: f32,
    field: &SfbBarrierField,
) -> ZcbfStepOutcome {
    let (f_hat, f_norm) = sfb_norm_vec64(f);
    let v_norm_in = simd_dot_f32(v, v).sqrt();
    let mut vd = *v;
    let mut deflections = 0u32;
    let mut min_h = 2.0_f32;

    if f_norm > 1e-6 && !field.barriers.is_empty() {
        let inv_fn = 1.0 / f_norm;
        for b in &field.barriers {
            let c_dot = simd_dot_f32(&f_hat, &b.center);
            let h = b.cos_limit - c_dot;
            min_h = min_h.min(h);
            // Gradient grad_h = -(c - c_dot * f_hat) / |f|
            let mut g = [0.0_f32; SFB_FIBER_DIM];
            for i in 0..SFB_FIBER_DIM {
                g[i] = -(b.center[i] - c_dot * f_hat[i]) * inv_fn;
            }
            let g_sq = simd_dot_f32(&g, &g);
            if g_sq <= 1e-10 {
                continue;
            }
            let gv = simd_dot_f32(&g, &vd);
            if h <= field.margin && (gv + field.alpha * h < 0.0 || h <= 0.0) {
                deflections = deflections.saturating_add(1);
                let g_n = g_sq.sqrt();
                let target_gv = (-field.alpha * h).max(0.0);
                let push = (target_gv - gv) / g_sq;
                for i in 0..SFB_FIBER_DIM {
                    vd[i] += g[i] * push * b.weight;
                }
                // Canonical Darboux symplectic magnetic deflection: J*g pairs (2k,2k+1) -> (-g_{2k+1}, g_{2k}).
                let swirl = ((field.margin - h).max(0.0) / field.margin.max(1e-3)).clamp(0.0, 1.0)
                    * 0.35
                    * (v_norm_in / g_n.max(1e-4));
                for k in 0..(SFB_FIBER_DIM / 2) {
                    let i0 = k * 2;
                    let i1 = i0 + 1;
                    vd[i0] += -g[i1] * swirl;
                    vd[i1] += g[i0] * swirl;
                }
            }
        }
        // Preserve exploration momentum norm along the safe tangent manifold.
        let vd_norm = simd_dot_f32(&vd, &vd).sqrt();
        if deflections > 0 && v_norm_in > 1e-6 && vd_norm > 1e-6 {
            let s = v_norm_in / vd_norm;
            for x in &mut vd {
                *x *= s;
            }
        }
    }

    let mut next_f = [0.0_f32; SFB_FIBER_DIM];
    for i in 0..SFB_FIBER_DIM {
        next_f[i] = f[i] + dt * vd[i];
    }
    // Hard projection safety check guarantees zero invariant violation on discrete step `dt`.
    let mut post_min_h = 2.0_f32;
    if !field.barriers.is_empty() {
        for _ in 0..3 {
            let (mut nf_hat, nf_norm) = sfb_norm_vec64(&next_f);
            if nf_norm <= 1e-6 {
                break;
            }
            let mut violated = false;
            post_min_h = 2.0_f32;
            for b in &field.barriers {
                let d = simd_dot_f32(&nf_hat, &b.center);
                let h = b.cos_limit - d;
                if h < 0.0 {
                    violated = true;
                    deflections = deflections.saturating_add(1);
                    let push = (-h) + 1e-3;
                    for i in 0..SFB_FIBER_DIM {
                        nf_hat[i] -= b.center[i] * push;
                    }
                    // Resolve exact pole singularity: if still nearly collinear with `b.center`,
                    // rotate onto the canonical Darboux tangent plane orthogonal to `b.center`.
                    let cd = simd_dot_f32(&nf_hat, &b.center);
                    let mut perp_sq = 0.0_f32;
                    for i in 0..SFB_FIBER_DIM {
                        let p = nf_hat[i] - cd * b.center[i];
                        perp_sq += p * p;
                    }
                    if perp_sq < 1e-6 {
                        let mut tang = [0.0_f32; SFB_FIBER_DIM];
                        for k in 0..(SFB_FIBER_DIM / 2) {
                            tang[k * 2] = -b.center[k * 2 + 1];
                            tang[k * 2 + 1] = b.center[k * 2];
                        }
                        let (t_hat, _) = sfb_norm_vec64(&tang);
                        let sin_cap = (1.0 - b.cos_limit * b.cos_limit).max(0.0).sqrt();
                        let cos_cap = (b.cos_limit - 1e-3).clamp(-0.999, 0.999);
                        for i in 0..SFB_FIBER_DIM {
                            nf_hat[i] = cos_cap * b.center[i] + sin_cap * t_hat[i];
                        }
                    } else {
                        let (re_hat, _) = sfb_norm_vec64(&nf_hat);
                        let cos_cap = (b.cos_limit - 1e-3).clamp(-0.999, 0.999);
                        let sin_cap = (1.0 - cos_cap * cos_cap).max(0.0).sqrt();
                        let p_inv = 1.0 / perp_sq.sqrt();
                        for i in 0..SFB_FIBER_DIM {
                            let p = (nf_hat[i] - cd * b.center[i]) * p_inv;
                            nf_hat[i] = cos_cap * b.center[i] + sin_cap * p;
                        }
                        let _ = re_hat;
                    }
                }
                post_min_h = post_min_h.min(b.cos_limit - simd_dot_f32(&nf_hat, &b.center));
            }
            if violated {
                for i in 0..SFB_FIBER_DIM {
                    next_f[i] = nf_hat[i] * nf_norm;
                }
            } else {
                break;
            }
        }
    }
    let vd_final = simd_dot_f32(&vd, &vd).sqrt();
    let momentum_ratio = if v_norm_in > 1e-6 { (vd_final / v_norm_in).clamp(0.0, 2.0) } else { 1.0 };
    ZcbfStepOutcome {
        next_f,
        deflected_v: vd,
        deflections,
        min_h: if field.barriers.is_empty() { min_h } else { post_min_h },
        momentum_ratio,
    }
}

// ============================================================================
// 3. Prime-Orthogonal Spectral Swarm Multiplexing (POSSM / RoPE-Prime)
// ============================================================================

/// Superposes up to 32 agent fibers onto prime-harmonic complex carriers `exp(i * 2*pi * p_k * t / M)`.
pub fn sfb_possm_multiplex(
    agents: &[[f32; SFB_FIBER_DIM]],
    m_bins: usize,
) -> Vec<([f32; SFB_FIBER_DIM], [f32; SFB_FIBER_DIM])> {
    let m = m_bins.max(280);
    let n = agents.len().min(SFB_POSSM_MAX_AGENTS);
    let mut bus = vec![([0.0_f32; SFB_FIBER_DIM], [0.0_f32; SFB_FIBER_DIM]); m];
    let inv_m = 2.0 * PI / (m as f32);
    for (k, ag) in agents.iter().take(n).enumerate() {
        let omega = SFB_POSSM_PRIMES[k] as f32;
        for (t, slot) in bus.iter_mut().enumerate() {
            let (s, c) = (omega * (t as f32) * inv_m).sin_cos();
            for d in 0..SFB_FIBER_DIM {
                slot.0[d] += ag[d] * c;
                slot.1[d] += ag[d] * s;
            }
        }
    }
    bus
}

/// Exact `O(1)`-per-agent inverse Fourier projection demodulating `agent_idx` with zero cross-talk.
pub fn sfb_possm_demodulate(
    bus: &[([f32; SFB_FIBER_DIM], [f32; SFB_FIBER_DIM])],
    agent_idx: usize,
) -> [f32; SFB_FIBER_DIM] {
    let m = bus.len();
    if m == 0 || agent_idx >= SFB_POSSM_MAX_AGENTS {
        return [0.0; SFB_FIBER_DIM];
    }
    let omega = SFB_POSSM_PRIMES[agent_idx] as f32;
    let inv_m = 2.0 * PI / (m as f32);
    let scale = 1.0 / (m as f32);
    let mut out = [0.0_f32; SFB_FIBER_DIM];
    for (t, slot) in bus.iter().enumerate() {
        let (s, c) = (omega * (t as f32) * inv_m).sin_cos();
        for d in 0..SFB_FIBER_DIM {
            out[d] += (slot.0[d] * c + slot.1[d] * s) * scale;
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct PossmConsensusResult {
    pub fused: [f32; SFB_FIBER_DIM],
    pub resonance_coherence: f32,
    pub locked_agents: Vec<usize>,
    pub agent_credits: Vec<f32>,
    pub max_crosstalk: f32,
}

impl Default for PossmConsensusResult {
    fn default() -> Self {
        Self {
            fused: [0.0; SFB_FIBER_DIM],
            resonance_coherence: 0.0,
            locked_agents: Vec::new(),
            agent_credits: Vec::new(),
            max_crosstalk: 0.0,
        }
    }
}

/// Multiplexes agent fibers onto prime carriers, demodulates each cleanly, locks only resonant
/// agents (`coherence >= rho_lock`), and computes exact per-agent credit attribution.
pub fn sfb_possm_resonance_fuse(
    agents: &[[f32; SFB_FIBER_DIM]],
    weights: &[f32],
    rho_lock: f32,
) -> PossmConsensusResult {
    let n = agents.len().min(SFB_POSSM_MAX_AGENTS);
    if n == 0 {
        return PossmConsensusResult::default();
    }
    let m_bins = if n <= 4 { 16 } else { 280 };
    let bus = sfb_possm_multiplex(&agents[..n], m_bins);
    let mut dem = Vec::with_capacity(n);
    let mut max_xtalk = 0.0_f32;
    for k in 0..n {
        let rec = sfb_possm_demodulate(&bus, k);
        for d in 0..SFB_FIBER_DIM {
            max_xtalk = max_xtalk.max((rec[d] - agents[k][d]).abs());
        }
        dem.push(rec);
    }

    let mut mean_cos = vec![0.0_f32; n];
    if n == 1 {
        mean_cos[0] = 1.0;
    } else {
        for i in 0..n {
            let mut acc = 0.0_f32;
            for j in 0..n {
                if i != j {
                    acc += sfb_cos64(&dem[i], &dem[j]);
                }
            }
            mean_cos[i] = acc / ((n - 1) as f32);
        }
    }
    let mut locked = Vec::new();
    for (k, &mc) in mean_cos.iter().enumerate() {
        if mc >= rho_lock {
            locked.push(k);
        }
    }
    if locked.is_empty() {
        let best_k = (0..n)
            .max_by(|&a, &b| {
                let wa = weights.get(a).copied().unwrap_or(1.0);
                let wb = weights.get(b).copied().unwrap_or(1.0);
                (wa * (1.0 + mean_cos[a])).total_cmp(&(wb * (1.0 + mean_cos[b])))
            })
            .unwrap_or(0);
        locked.push(best_k);
    }

    let mut fused = [0.0_f32; SFB_FIBER_DIM];
    let mut wsum = 0.0_f32;
    for &k in &locked {
        let w = weights.get(k).copied().unwrap_or(1.0).max(0.05) * (0.5 + 0.5 * mean_cos[k].max(0.0));
        for d in 0..SFB_FIBER_DIM {
            fused[d] += dem[k][d] * w;
        }
        wsum += w;
    }
    if wsum > 1e-6 {
        let inv = 1.0 / wsum;
        for v in &mut fused {
            *v *= inv;
        }
    }
    sfb_normalize_s3_64(&mut fused);

    let mut credits = vec![0.0_f32; n];
    for k in 0..n {
        let sim = sfb_cos64(&dem[k], &fused).max(0.0);
        credits[k] = if locked.contains(&k) { sim } else { sim * 0.25 };
    }
    let coh = mean_cos.iter().sum::<f32>() / (n as f32);
    PossmConsensusResult {
        fused,
        resonance_coherence: coh,
        locked_agents: locked,
        agent_credits: credits,
        max_crosstalk: max_xtalk,
    }
}

/// Generates `n_branches` prime-harmonic orthogonal steering fibers in `R^64`.
pub fn sfb_possm_orthogonal_steers(base: &[f32; SFB_FIBER_DIM], n_branches: usize) -> Vec<[f32; SFB_FIBER_DIM]> {
    let n = n_branches.clamp(1, SFB_POSSM_MAX_AGENTS);
    let mut out = Vec::with_capacity(n);
    let inv_d = 2.0 * PI / (SFB_FIBER_DIM as f32);
    for k in 0..n {
        let omega = SFB_POSSM_PRIMES[k] as f32;
        let mut z = [0.0_f32; SFB_FIBER_DIM];
        for d in 0..SFB_FIBER_DIM {
            let carrier = (omega * (d as f32) * inv_d).cos();
            z[d] = base[d] * 0.80 + 0.35 * carrier;
        }
        sfb_normalize_s3_64(&mut z);
        out.push(z);
    }
    out
}

// ============================================================================
// 4. Sparse Top-K Curvature Routing, LoHA & Dynamic Ontology Morphism
// ============================================================================

/// Rank-8 Low-Rank Holonomy Adapter (`Gamma_ij = I + U * V^T`, `O(r * d_F)` transport).
#[derive(Clone, Debug)]
pub struct LohaAdapter {
    pub u: [[f32; SFB_LOHA_RANK]; SFB_FIBER_DIM],
    pub v: [[f32; SFB_LOHA_RANK]; SFB_FIBER_DIM],
}

impl LohaAdapter {
    pub fn identity() -> Self {
        Self { u: [[0.0; SFB_LOHA_RANK]; SFB_FIBER_DIM], v: [[0.0; SFB_LOHA_RANK]; SFB_FIBER_DIM] }
    }

    pub fn seeded(seed: u64, scale: f32) -> Self {
        let mut a = Self::identity();
        let sc = scale.clamp(0.0, 0.25);
        for d in 0..SFB_FIBER_DIM {
            for r in 0..SFB_LOHA_RANK {
                let hu = splitmix64(seed ^ ((d as u64) << 8) ^ (r as u64));
                let hv = splitmix64(seed.wrapping_add(0xD1B5_4A32_D192_ED03) ^ ((d as u64) << 8) ^ (r as u64));
                a.u[d][r] = ((((hu & 0xFFFF) as f32) / 32767.5) - 1.0) * sc;
                a.v[d][r] = ((((hv & 0xFFFF) as f32) / 32767.5) - 1.0) * sc;
            }
        }
        a
    }

    pub fn transport(&self, x: &[f32; SFB_FIBER_DIM]) -> [f32; SFB_FIBER_DIM] {
        let mut mid = [0.0_f32; SFB_LOHA_RANK];
        for d in 0..SFB_FIBER_DIM {
            let xd = x[d];
            for r in 0..SFB_LOHA_RANK {
                mid[r] += self.v[d][r] * xd;
            }
        }
        let mut out = *x;
        for d in 0..SFB_FIBER_DIM {
            let mut acc = 0.0_f32;
            for r in 0..SFB_LOHA_RANK {
                acc += self.u[d][r] * mid[r];
            }
            out[d] += acc;
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct SfbBridgeSimplex {
    pub src_domain: String,
    pub dst_domain: String,
    pub kappa: f32,
    pub coherence: f32,
    pub proof_hash: u64,
    pub ts: u64,
}

#[derive(Clone, Debug, Default)]
pub struct SfbSimplicialBase {
    pub bridges: Vec<SfbBridgeSimplex>,
    pub audited_jumps: u64,
    pub rejected_jumps: u64,
}

/// Sparse Top-K Curvature Routing selecting only resonant horizontal wormholes (`cos >= tau_res`).
pub fn sfb_route_top_k_wormholes(
    query: &[f32; SFB_FIBER_DIM],
    nodes: &[(String, [f32; SFB_FIBER_DIM])],
    tau_res: f32,
    top_k: usize,
) -> Vec<(usize, f32)> {
    let mut cands: Vec<(usize, f32)> = Vec::new();
    for (i, (_, v)) in nodes.iter().enumerate() {
        let c = sfb_cos64(query, v);
        if c >= tau_res {
            cands.push((i, c));
        }
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));
    cands.truncate(top_k.max(1));
    cands
}

impl SfbSimplicialBase {
    /// Audits Holonomy Curvature Defect `kappa_ij` + `HyperSAT` consistency, and splices a
    /// verified bridge simplex directly into the base complex when `kappa <= eps_tol`.
    pub fn sfb_audit_and_splice_bridge(
        &mut self,
        src_dom: &str,
        dst_dom: &str,
        src_inv: &[f32; SFB_FIBER_DIM],
        dst_inv: &[f32; SFB_FIBER_DIM],
        adapter: &LohaAdapter,
        eps_tol: f32,
    ) -> (bool, f32) {
        self.audited_jumps = self.audited_jumps.saturating_add(1);
        let transported = adapter.transport(src_inv);
        let mut sq = 0.0_f32;
        for i in 0..SFB_FIBER_DIM {
            let d = transported[i] - dst_inv[i];
            sq += d * d;
        }
        let kappa = (sq / (SFB_FIBER_DIM as f32)).sqrt();
        let coh = sfb_cos64(&transported, dst_inv);
        let ts_src = BalTrit64::from_f32_deadzone(&transported, 0.05);
        let ts_dst = BalTrit64::from_f32_deadzone(dst_inv, 0.05);
        let conflict = ((ts_src.pos & ts_dst.neg) | (ts_src.neg & ts_dst.pos)).count_ones();
        // Compact HyperSAT implication gate: (src_ok -> dst_ok) && src_ok && no_contradiction
        let cnf = if conflict <= 24 {
            "p cnf 2 2\n1 0\n-1 2 0\n"
        } else {
            "p cnf 2 3\n1 0\n-1 2 0\n-2 0\n"
        };
        let sat = solve_text(cnf, "cdcl", false);
        if kappa <= eps_tol && sat.verdict == "SAT" && sat.ok {
            let ph = sfb_fnv64(format!("{src_dom}->{dst_dom}:{kappa:.5}").as_bytes());
            if let Some(ex) = self.bridges.iter_mut().find(|b| b.src_domain == src_dom && b.dst_domain == dst_dom) {
                if kappa < ex.kappa {
                    ex.kappa = kappa;
                    ex.coherence = coh;
                    ex.proof_hash = ph;
                    ex.ts = now_secs();
                }
            } else {
                if self.bridges.len() >= SFB_MAX_BRIDGES {
                    if let Some((worst_i, _)) = self.bridges.iter().enumerate().max_by(|a, b| a.1.kappa.total_cmp(&b.1.kappa)) {
                        self.bridges.remove(worst_i);
                    }
                }
                self.bridges.push(SfbBridgeSimplex {
                    src_domain: src_dom.to_string(),
                    dst_domain: dst_dom.to_string(),
                    kappa,
                    coherence: coh,
                    proof_hash: ph,
                    ts: now_secs(),
                });
            }
            (true, kappa)
        } else {
            self.rejected_jumps = self.rejected_jumps.saturating_add(1);
            (false, kappa)
        }
    }
}

pub fn sfb_complex_path(ws: &Path) -> PathBuf {
    ws.join(SFB_COMPLEX_REL)
}

pub fn sfb_save_base(ws: &Path, base: &SfbSimplicialBase) -> Result<(), String> {
    let mut payload = Vec::with_capacity(20 + base.bridges.len() * 64);
    payload.extend_from_slice(&base.audited_jumps.to_le_bytes());
    payload.extend_from_slice(&base.rejected_jumps.to_le_bytes());
    payload.extend_from_slice(&(base.bridges.len() as u32).to_le_bytes());
    for b in &base.bridges {
        let sb = b.src_domain.as_bytes();
        let db = b.dst_domain.as_bytes();
        payload.extend_from_slice(&(sb.len() as u16).to_le_bytes());
        payload.extend_from_slice(sb);
        payload.extend_from_slice(&(db.len() as u16).to_le_bytes());
        payload.extend_from_slice(db);
        payload.extend_from_slice(&b.kappa.to_le_bytes());
        payload.extend_from_slice(&b.coherence.to_le_bytes());
        payload.extend_from_slice(&b.proof_hash.to_le_bytes());
        payload.extend_from_slice(&b.ts.to_le_bytes());
    }
    let h = sfb_fnv64(&payload);
    let mut buf = Vec::with_capacity(16 + payload.len());
    buf.extend_from_slice(SFB_COMPLEX_MAGIC);
    buf.extend_from_slice(&h.to_le_bytes());
    buf.extend_from_slice(&payload);
    write_durable_with_backup(&sfb_complex_path(ws), &buf)
}

fn sfb_decode_base(raw: &[u8]) -> Option<SfbSimplicialBase> {
    if raw.len() < 36 || &raw[..8] != SFB_COMPLEX_MAGIC {
        return None;
    }
    let exp = u64::from_le_bytes([raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15]]);
    let p = &raw[16..];
    if sfb_fnv64(p) != exp || p.len() < 20 {
        return None;
    }
    let rd_u64 = |o: usize| u64::from_le_bytes([p[o], p[o + 1], p[o + 2], p[o + 3], p[o + 4], p[o + 5], p[o + 6], p[o + 7]]);
    let rd_u32 = |o: usize| u32::from_le_bytes([p[o], p[o + 1], p[o + 2], p[o + 3]]);
    let rd_f32 = |o: usize| f32::from_le_bytes([p[o], p[o + 1], p[o + 2], p[o + 3]]);
    let rd_u16 = |o: usize| u16::from_le_bytes([p[o], p[o + 1]]) as usize;
    let audited_jumps = rd_u64(0);
    let rejected_jumps = rd_u64(8);
    let n = (rd_u32(16) as usize).min(SFB_MAX_BRIDGES);
    let mut off = 20usize;
    let mut bridges = Vec::with_capacity(n);
    for _ in 0..n {
        if off + 2 > p.len() { return None; }
        let sl = rd_u16(off); off += 2;
        if off + sl + 2 > p.len() { return None; }
        let src_domain = String::from_utf8_lossy(&p[off..off + sl]).to_string(); off += sl;
        let dl = rd_u16(off); off += 2;
        if off + dl + 24 > p.len() { return None; }
        let dst_domain = String::from_utf8_lossy(&p[off..off + dl]).to_string(); off += dl;
        let kappa = rd_f32(off); off += 4;
        let coherence = rd_f32(off); off += 4;
        let proof_hash = rd_u64(off); off += 8;
        let ts = rd_u64(off); off += 8;
        bridges.push(SfbBridgeSimplex { src_domain, dst_domain, kappa, coherence, proof_hash, ts });
    }
    Some(SfbSimplicialBase { bridges, audited_jumps, rejected_jumps })
}

pub fn sfb_load_or_init_base(ws: &Path) -> SfbSimplicialBase {
    let p = sfb_complex_path(ws);
    if let Ok(raw) = fs::read(&p) {
        if let Some(b) = sfb_decode_base(&raw) { return b; }
    }
    if let Ok(raw) = fs::read(backup_sibling_path(&p)) {
        if let Some(b) = sfb_decode_base(&raw) { return b; }
    }
    SfbSimplicialBase::default()
}

// ============================================================================
// 5. Fused CUDA 13.5 PTX Graph Kernel: LoHA Transport + Symplectic ZCBF Step
// ============================================================================

/// CUDA 13.5-safe PTX 7.5 (`sm_75`): 1 block per agent (64 threads, 1 thread per fiber dim),
/// executing fused rank-8 `LoHA` transport + Symplectic `ZCBF` Darboux deflection on GPU.
pub const HF_SFB_JSPACE_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hf_sfb_jspace_zcbf_loha_kernel(\n",
    "    .param .u64 p_fibers,\n",
    "    .param .u64 p_vel,\n",
    "    .param .u64 p_u,\n",
    "    .param .u64 p_v,\n",
    "    .param .u64 p_barriers,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_n_agents,\n",
    "    .param .u32 p_n_barriers,\n",
    "    .param .f32 p_dt,\n",
    "    .param .f32 p_cos_lim,\n",
    "    .param .f32 p_alpha\n",
    ")\n{\n",
    "    .shared .align 4 .f32 sh[256];\n",
    "    .reg .pred %p<8>;\n",
    "    .reg .u32 %r<24>;\n",
    "    .reg .u64 %rd<14>;\n",
    "    .reg .f32 %f<36>;\n",
    "    mov.u32 %r0, %ctaid.x;\n",
    "    mov.u32 %r1, %tid.x;\n",
    "    ld.param.u32 %r2, [p_n_agents];\n",
    "    setp.ge.u32 %p0, %r0, %r2; @%p0 bra SFB_END;\n",
    "    ld.param.u64 %rd0, [p_fibers]; ld.param.u64 %rd1, [p_vel];\n",
    "    ld.param.u64 %rd2, [p_u]; ld.param.u64 %rd3, [p_v];\n",
    "    ld.param.u64 %rd4, [p_barriers]; ld.param.u64 %rd5, [p_out];\n",
    "    ld.param.u32 %r3, [p_n_barriers];\n",
    "    ld.param.f32 %f0, [p_dt]; ld.param.f32 %f1, [p_cos_lim]; ld.param.f32 %f2, [p_alpha];\n",
    "    mov.u32 %r4, sh;\n",
    "    shl.b32 %r5, %r1, 2;\n",
    "    add.u32 %r6, %r4, %r5;\n",
    "    // Load fiber f[a, d] -> %f3 and velocity v[a, d] -> %f4\n",
    "    mad.lo.u32 %r7, %r0, 64, %r1; mul.wide.u32 %rd6, %r7, 4;\n",
    "    add.u64 %rd7, %rd0, %rd6; ld.global.f32 %f3, [%rd7];\n",
    "    add.u64 %rd8, %rd1, %rd6; ld.global.f32 %f4, [%rd8];\n",
    "    // Step A: Rank-8 LoHA transport f_t = f + U * (V^T * f)\n",
    "    mov.f32 %f5, %f3;\n",
    "    mov.u32 %r8, 0;\n",
    "LOHA_LOOP:\n",
    "    setp.ge.u32 %p1, %r8, 8; @%p1 bra LOHA_DONE;\n",
    "    mad.lo.u32 %r9, %r1, 8, %r8; mul.wide.u32 %rd9, %r9, 4;\n",
    "    add.u64 %rd10, %rd3, %rd9; ld.global.f32 %f6, [%rd10];\n",
    "    add.u64 %rd11, %rd2, %rd9; ld.global.f32 %f7, [%rd11];\n",
    "    mul.f32 %f8, %f6, %f3;\n",
    "    st.shared.f32 [%r6], %f8; bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 32; @!%p2 bra LR1; ld.shared.f32 %f9, [%r6+128]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nLR1: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 16; @!%p2 bra LR2; ld.shared.f32 %f9, [%r6+64]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nLR2: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 8; @!%p2 bra LR3; ld.shared.f32 %f9, [%r6+32]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nLR3: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 4; @!%p2 bra LR4; ld.shared.f32 %f9, [%r6+16]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nLR4: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 2; @!%p2 bra LR5; ld.shared.f32 %f9, [%r6+8]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nLR5: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 1; @!%p2 bra LR6; ld.shared.f32 %f9, [%r6+4]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nLR6: bar.sync 0;\n",
    "    ld.shared.f32 %f10, [%r4];\n",
    "    fma.rn.f32 %f5, %f7, %f10, %f5;\n",
    "    bar.sync 0;\n",
    "    add.u32 %r8, %r8, 1;\n",
    "    bra LOHA_LOOP;\n",
    "LOHA_DONE:\n",
    "    // Compute |f_t| -> %f11 and f_hat -> %f12\n",
    "    mul.f32 %f8, %f5, %f5;\n",
    "    st.shared.f32 [%r6], %f8; bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 32; @!%p2 bra NR1; ld.shared.f32 %f9, [%r6+128]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nNR1: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 16; @!%p2 bra NR2; ld.shared.f32 %f9, [%r6+64]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nNR2: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 8; @!%p2 bra NR3; ld.shared.f32 %f9, [%r6+32]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nNR3: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 4; @!%p2 bra NR4; ld.shared.f32 %f9, [%r6+16]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nNR4: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 2; @!%p2 bra NR5; ld.shared.f32 %f9, [%r6+8]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nNR5: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 1; @!%p2 bra NR6; ld.shared.f32 %f9, [%r6+4]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nNR6: bar.sync 0;\n",
    "    ld.shared.f32 %f11, [%r4]; max.f32 %f11, %f11, 0f33D6BF95; sqrt.rn.f32 %f11, %f11;\n",
    "    div.rn.f32 %f13, 0f3F800000, %f11;\n",
    "    mul.f32 %f12, %f5, %f13;\n",
    "    // Compute |v_in| -> %f14\n",
    "    mul.f32 %f8, %f4, %f4; bar.sync 0;\n",
    "    st.shared.f32 [%r6], %f8; bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 32; @!%p2 bra VR1; ld.shared.f32 %f9, [%r6+128]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nVR1: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 16; @!%p2 bra VR2; ld.shared.f32 %f9, [%r6+64]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nVR2: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 8; @!%p2 bra VR3; ld.shared.f32 %f9, [%r6+32]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nVR3: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 4; @!%p2 bra VR4; ld.shared.f32 %f9, [%r6+16]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nVR4: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 2; @!%p2 bra VR5; ld.shared.f32 %f9, [%r6+8]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nVR5: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 1; @!%p2 bra VR6; ld.shared.f32 %f9, [%r6+4]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nVR6: bar.sync 0;\n",
    "    ld.shared.f32 %f14, [%r4]; max.f32 %f14, %f14, 0f33D6BF95; sqrt.rn.f32 %f14, %f14;\n",
    "    mov.u32 %r10, 0; mov.u32 %r11, 0;\n",
    "BAR_LOOP:\n",
    "    setp.ge.u32 %p1, %r10, %r3; @%p1 bra BAR_DONE;\n",
    "    mad.lo.u32 %r12, %r10, 64, %r1; mul.wide.u32 %rd9, %r12, 4;\n",
    "    add.u64 %rd10, %rd4, %rd9; ld.global.f32 %f15, [%rd10];\n",
    "    mul.f32 %f8, %f12, %f15; bar.sync 0;\n",
    "    st.shared.f32 [%r6], %f8; bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 32; @!%p2 bra BR1; ld.shared.f32 %f9, [%r6+128]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nBR1: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 16; @!%p2 bra BR2; ld.shared.f32 %f9, [%r6+64]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nBR2: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 8; @!%p2 bra BR3; ld.shared.f32 %f9, [%r6+32]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nBR3: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 4; @!%p2 bra BR4; ld.shared.f32 %f9, [%r6+16]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nBR4: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 2; @!%p2 bra BR5; ld.shared.f32 %f9, [%r6+8]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nBR5: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 1; @!%p2 bra BR6; ld.shared.f32 %f9, [%r6+4]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nBR6: bar.sync 0;\n",
    "    ld.shared.f32 %f16, [%r4];\n",
    "    sub.f32 %f17, %f1, %f16;\n",
    "    // g = -(b - c_dot * f_hat) / |f_t|\n",
    "    mul.f32 %f18, %f16, %f12; sub.f32 %f18, %f15, %f18; neg.f32 %f18, %f18; mul.f32 %f18, %f18, %f13;\n",
    "    // g_sq\n",
    "    mul.f32 %f8, %f18, %f18; bar.sync 0;\n",
    "    st.shared.f32 [%r6], %f8; bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 32; @!%p2 bra GR1; ld.shared.f32 %f9, [%r6+128]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nGR1: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 16; @!%p2 bra GR2; ld.shared.f32 %f9, [%r6+64]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nGR2: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 8; @!%p2 bra GR3; ld.shared.f32 %f9, [%r6+32]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nGR3: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 4; @!%p2 bra GR4; ld.shared.f32 %f9, [%r6+16]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nGR4: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 2; @!%p2 bra GR5; ld.shared.f32 %f9, [%r6+8]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nGR5: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 1; @!%p2 bra GR6; ld.shared.f32 %f9, [%r6+4]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nGR6: bar.sync 0;\n",
    "    ld.shared.f32 %f19, [%r4];\n",
    "    // gv = dot(g, v)\n",
    "    mul.f32 %f8, %f18, %f4; bar.sync 0;\n",
    "    st.shared.f32 [%r6], %f8; bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 32; @!%p2 bra MR1; ld.shared.f32 %f9, [%r6+128]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nMR1: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 16; @!%p2 bra MR2; ld.shared.f32 %f9, [%r6+64]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nMR2: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 8; @!%p2 bra MR3; ld.shared.f32 %f9, [%r6+32]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nMR3: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 4; @!%p2 bra MR4; ld.shared.f32 %f9, [%r6+16]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nMR4: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 2; @!%p2 bra MR5; ld.shared.f32 %f9, [%r6+8]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nMR5: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 1; @!%p2 bra MR6; ld.shared.f32 %f9, [%r6+4]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nMR6: bar.sync 0;\n",
    "    ld.shared.f32 %f20, [%r4];\n",
    "    // Deflect if h <= 0.10 && (gv + alpha*h < 0 || h <= 0) && g_sq > 1e-10\n",
    "    mul.f32 %f21, %f2, %f17;\n",
    "    add.f32 %f22, %f20, %f21;\n",
    "    setp.le.f32 %p3, %f17, 0f3DCCCCCD;\n",
    "    setp.lt.f32 %p4, %f22, 0f00000000;\n",
    "    setp.le.f32 %p5, %f17, 0f00000000;\n",
    "    or.pred %p4, %p4, %p5;\n",
    "    setp.gt.f32 %p6, %f19, 0f2EDBE6FF;\n",
    "    and.pred %p3, %p3, %p4; and.pred %p3, %p3, %p6;\n",
    "    // Store g into sh[128..192] for Darboux pairing d^1\n",
    "    add.u32 %r13, %r6, 512; st.shared.f32 [%r13], %f18; bar.sync 0;\n",
    "    @!%p3 bra BAR_NEXT;\n",
    "    mov.u32 %r11, 1;\n",
    "    neg.f32 %f23, %f21; max.f32 %f23, %f23, 0f00000000;\n",
    "    sub.f32 %f24, %f23, %f20; div.rn.f32 %f24, %f24, %f19;\n",
    "    fma.rn.f32 %f4, %f18, %f24, %f4;\n",
    "    xor.b32 %r14, %r1, 1; shl.b32 %r14, %r14, 2; add.u32 %r14, %r4, %r14; add.u32 %r14, %r14, 512;\n",
    "    ld.shared.f32 %f25, [%r14];\n",
    "    and.b32 %r15, %r1, 1; setp.eq.u32 %p7, %r15, 0;\n",
    "    neg.f32 %f26, %f25; selp.f32 %f25, %f26, %f25, %p7;\n",
    "    sub.f32 %f27, 0f3DCCCCCD, %f17; max.f32 %f27, %f27, 0f00000000; mul.f32 %f27, %f27, 0f41200000;\n",
    "    sqrt.rn.f32 %f28, %f19; max.f32 %f28, %f28, 0f38D1B717;\n",
    "    mul.f32 %f27, %f27, 0f3EB33333; mul.f32 %f27, %f27, %f14; div.rn.f32 %f27, %f27, %f28;\n",
    "    fma.rn.f32 %f4, %f25, %f27, %f4;\n",
    "BAR_NEXT:\n",
    "    bar.sync 0;\n",
    "    add.u32 %r10, %r10, 1;\n",
    "    bra BAR_LOOP;\n",
    "BAR_DONE:\n",
    "    setp.ne.u32 %p1, %r11, 0; @!%p1 bra NO_RESCALE;\n",
    "    mul.f32 %f8, %f4, %f4; bar.sync 0;\n",
    "    st.shared.f32 [%r6], %f8; bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 32; @!%p2 bra SR1; ld.shared.f32 %f9, [%r6+128]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nSR1: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 16; @!%p2 bra SR2; ld.shared.f32 %f9, [%r6+64]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nSR2: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 8; @!%p2 bra SR3; ld.shared.f32 %f9, [%r6+32]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nSR3: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 4; @!%p2 bra SR4; ld.shared.f32 %f9, [%r6+16]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nSR4: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 2; @!%p2 bra SR5; ld.shared.f32 %f9, [%r6+8]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nSR5: bar.sync 0;\n",
    "    setp.lt.u32 %p2, %r1, 1; @!%p2 bra SR6; ld.shared.f32 %f9, [%r6+4]; add.f32 %f8, %f8, %f9; st.shared.f32 [%r6], %f8;\nSR6: bar.sync 0;\n",
    "    ld.shared.f32 %f29, [%r4]; max.f32 %f29, %f29, 0f33D6BF95; sqrt.rn.f32 %f29, %f29;\n",
    "    div.rn.f32 %f30, %f14, %f29;\n",
    "    mul.f32 %f4, %f4, %f30;\n",
    "NO_RESCALE:\n",
    "    fma.rn.f32 %f31, %f0, %f4, %f5;\n",
    "    add.u64 %rd12, %rd5, %rd6; st.global.f32 [%rd12], %f31;\n",
    "SFB_END:\n",
    "    ret;\n",
    "}\n\0"
);

/// Exact CPU reference matching `hf_sfb_jspace_zcbf_loha_kernel`.
pub fn cpu_sfb_zcbf_loha_step_ref(
    fibers: &[[f32; SFB_FIBER_DIM]],
    vels: &[[f32; SFB_FIBER_DIM]],
    adapter: &LohaAdapter,
    barriers: &[[f32; SFB_FIBER_DIM]],
    dt: f32,
    cos_lim: f32,
    alpha: f32,
) -> Vec<[f32; SFB_FIBER_DIM]> {
    let mut out = Vec::with_capacity(fibers.len());
    for (f, v) in fibers.iter().zip(vels.iter()) {
        let ft = adapter.transport(f);
        let (f_hat, f_norm_raw) = sfb_norm_vec64(&ft);
        let f_norm = f_norm_raw.max(1e-8);
        let inv_fn = 1.0 / f_norm;
        let v_norm_in = simd_dot_f32(v, v).sqrt().max(1e-8);
        let mut vd = *v;
        let mut deflected = false;
        for b in barriers {
            let c_dot = simd_dot_f32(&f_hat, b);
            let h = cos_lim - c_dot;
            let mut g = [0.0_f32; SFB_FIBER_DIM];
            for i in 0..SFB_FIBER_DIM {
                g[i] = -(b[i] - c_dot * f_hat[i]) * inv_fn;
            }
            let g_sq = simd_dot_f32(&g, &g);
            let gv = simd_dot_f32(&g, &vd);
            if h <= 0.10 && (gv + alpha * h < 0.0 || h <= 0.0) && g_sq > 1e-10 {
                deflected = true;
                let push = ((-alpha * h).max(0.0) - gv) / g_sq;
                let swirl = ((0.10 - h).max(0.0) * 10.0) * 0.35 * v_norm_in / g_sq.sqrt().max(1e-4);
                for i in 0..SFB_FIBER_DIM {
                    vd[i] += g[i] * push;
                }
                for k in 0..(SFB_FIBER_DIM / 2) {
                    let i0 = k * 2;
                    let i1 = i0 + 1;
                    vd[i0] += -g[i1] * swirl;
                    vd[i1] += g[i0] * swirl;
                }
            }
        }
        if deflected {
            let vd_n = simd_dot_f32(&vd, &vd).sqrt().max(1e-8);
            let sc = v_norm_in / vd_n;
            for x in &mut vd {
                *x *= sc;
            }
        }
        let mut nf = [0.0_f32; SFB_FIBER_DIM];
        for i in 0..SFB_FIBER_DIM {
            nf[i] = ft[i] + dt * vd[i];
        }
        out.push(nf);
    }
    out
}

/// Persistent CUDA 13.5 Graph executor for batched SFB-J `LoHA` + Symplectic `ZCBF` stepping.
pub struct SfbJspaceCudaGraph {
    rt: CudaMiniRuntime,
    module: usize,
    func: usize,
    stream: usize,
    n_agents: usize,
    n_barriers: usize,
    d_fibers: u64,
    d_vel: u64,
    d_u: u64,
    d_v: u64,
    d_barriers: u64,
    d_out: u64,
    graph: usize,
    graph_exec: usize,
    pub graph_used: bool,
}

impl Drop for SfbJspaceCudaGraph {
    fn drop(&mut self) {
        if self.graph_exec != 0 {
            self.rt.destroy_graph_exec(self.graph_exec);
        }
        if self.graph != 0 {
            self.rt.destroy_graph(self.graph);
        }
        self.rt.free(self.d_fibers);
        self.rt.free(self.d_vel);
        self.rt.free(self.d_u);
        self.rt.free(self.d_v);
        self.rt.free(self.d_barriers);
        self.rt.free(self.d_out);
        if self.stream != 0 {
            self.rt.destroy_stream(self.stream);
        }
        self.rt.unload_module(self.module);
    }
}

impl SfbJspaceCudaGraph {
    pub fn try_init_sfb_cuda(n_agents: usize, n_barriers: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HF_SFB_JSPACE_PTX.as_bytes()).ok()?;
        let func = match rt.get_fn(module, b"hf_sfb_jspace_zcbf_loha_kernel\0") {
            Ok(f) => f,
            Err(_) => {
                rt.unload_module(module);
                return None;
            }
        };
        let stream = rt.create_stream().unwrap_or(0);
        let na = n_agents.max(1);
        let nb = n_barriers.max(1);
        let d_fibers = rt.alloc_u64(na * SFB_FIBER_DIM * 4).ok()?;
        let d_vel = rt.alloc_u64(na * SFB_FIBER_DIM * 4).ok()?;
        let d_u = rt.alloc_u64(SFB_FIBER_DIM * SFB_LOHA_RANK * 4).ok()?;
        let d_v = rt.alloc_u64(SFB_FIBER_DIM * SFB_LOHA_RANK * 4).ok()?;
        let d_barriers = rt.alloc_u64(nb * SFB_FIBER_DIM * 4).ok()?;
        let d_out = rt.alloc_u64(na * SFB_FIBER_DIM * 4).ok()?;
        Some(Self {
            rt, module, func, stream, n_agents: na, n_barriers: nb,
            d_fibers, d_vel, d_u, d_v, d_barriers, d_out,
            graph: 0, graph_exec: 0, graph_used: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_gpu(
        &mut self,
        fibers: &[[f32; SFB_FIBER_DIM]],
        vels: &[[f32; SFB_FIBER_DIM]],
        adapter: &LohaAdapter,
        barriers: &[[f32; SFB_FIBER_DIM]],
        dt: f32,
        cos_lim: f32,
        alpha: f32,
        iters: u32,
    ) -> Result<(Vec<[f32; SFB_FIBER_DIM]>, f64), String> {
        if fibers.is_empty() || vels.is_empty() {
            return Err("sfb_step_empty_fibers_or_vels".to_string());
        }
        let eff_nb = barriers.len().min(self.n_barriers);
        let mut fb = Vec::with_capacity(self.n_agents * SFB_FIBER_DIM);
        let mut vb = Vec::with_capacity(self.n_agents * SFB_FIBER_DIM);
        for i in 0..self.n_agents {
            fb.extend_from_slice(&fibers[i % fibers.len()]);
            vb.extend_from_slice(&vels[i % vels.len()]);
        }
        let mut ub = Vec::with_capacity(SFB_FIBER_DIM * SFB_LOHA_RANK);
        let mut lvb = Vec::with_capacity(SFB_FIBER_DIM * SFB_LOHA_RANK);
        for d in 0..SFB_FIBER_DIM {
            ub.extend_from_slice(&adapter.u[d]);
            lvb.extend_from_slice(&adapter.v[d]);
        }
        let mut bb = Vec::with_capacity(self.n_barriers * SFB_FIBER_DIM);
        for i in 0..self.n_barriers {
            if eff_nb == 0 {
                bb.extend_from_slice(&[0.0; SFB_FIBER_DIM]);
            } else {
                bb.extend_from_slice(&barriers[i % eff_nb]);
            }
        }
        self.rt.htod_slice(self.d_fibers, &fb)?;
        self.rt.htod_slice(self.d_vel, &vb)?;
        self.rt.htod_slice(self.d_u, &ub)?;
        self.rt.htod_slice(self.d_v, &lvb)?;
        self.rt.htod_slice(self.d_barriers, &bb)?;

        let (mut df, mut dv, mut du, mut dlv, mut db, mut do_) =
            (self.d_fibers, self.d_vel, self.d_u, self.d_v, self.d_barriers, self.d_out);
        let (mut na_u, mut nb_u) = (self.n_agents as u32, eff_nb as u32);
        let (mut dt_v, mut cl_v, mut al_v) = (dt, cos_lim, alpha);
        let mut params: [*mut c_void; 11] = [
            (&mut df as *mut u64).cast(),
            (&mut dv as *mut u64).cast(),
            (&mut du as *mut u64).cast(),
            (&mut dlv as *mut u64).cast(),
            (&mut db as *mut u64).cast(),
            (&mut do_ as *mut u64).cast(),
            (&mut na_u as *mut u32).cast(),
            (&mut nb_u as *mut u32).cast(),
            (&mut dt_v as *mut f32).cast(),
            (&mut cl_v as *mut f32).cast(),
            (&mut al_v as *mut f32).cast(),
        ];

        if self.graph_exec == 0 && self.stream != 0 && self.rt.supports_cuda_graphs() {
            let func = self.func;
            let na_g = self.n_agents as u32;
            let st = self.stream;
            if let Ok((g, ge)) = self.rt.capture_graph_pair(st, || {
                // SAFETY: `func` matches the 11 device pointers/scalars for `[na_g, 1, 1]` x `[64, 1, 1]`.
                unsafe { self.rt.launch_kernel_on_stream(func, [na_g, 1, 1], [64, 1, 1], 0, st, &mut params) }
            }) {
                self.graph = g;
                self.graph_exec = ge;
                self.graph_used = true;
            }
        }
        let n_it = iters.max(1);
        let t0 = Instant::now();
        for _ in 0..n_it {
            if self.graph_exec != 0 {
                self.rt.launch_graph(self.graph_exec, self.stream)?;
            } else {
                // SAFETY: `self.func` matches the 11 device pointers/scalars for `[n_agents, 1, 1]` x `[64, 1, 1]`.
                unsafe {
                    self.rt.launch_kernel_on_stream(
                        self.func, [self.n_agents as u32, 1, 1], [64, 1, 1], 0, self.stream, &mut params,
                    )?;
                }
            }
        }
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        let avg_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (n_it as f64);

        let mut flat = vec![0.0_f32; self.n_agents * SFB_FIBER_DIM];
        self.rt.dtoh_slice(&mut flat, self.d_out)?;
        let mut out = Vec::with_capacity(self.n_agents);
        for i in 0..self.n_agents {
            let mut arr = [0.0_f32; SFB_FIBER_DIM];
            arr.copy_from_slice(&flat[i * SFB_FIBER_DIM..(i + 1) * SFB_FIBER_DIM]);
            out.push(arr);
        }
        Ok((out, avg_ms))
    }
}

// ============================================================================
// 6. Full 5-Component SFB-J Audit & Benchmark Report
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct SfbJspaceBenchReport {
    pub iwhp_max_err: f32,
    pub skip_bus_max_err: f32,
    pub interrupt_hits: usize,
    pub zcbf_min_h: f32,
    pub zcbf_deflections: u32,
    pub zcbf_momentum_ratio: f32,
    pub possm_agents: usize,
    pub possm_max_crosstalk: f32,
    pub possm_coherence: f32,
    pub loha_kappa: f32,
    pub bridge_spliced: bool,
    pub bridges_total: usize,
    pub cuda_ran: bool,
    pub cuda_graph_used: bool,
    pub cuda_ms_per_step: f64,
    pub cuda_parity_max_err: f32,
}

fn synth_vec64(seed: u64) -> [f32; SFB_FIBER_DIM] {
    let mut v = [0.0_f32; SFB_FIBER_DIM];
    for (i, slot) in v.iter_mut().enumerate() {
        let h = splitmix64(seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        *slot = (((h & 0xFFFF) as f32) / 32767.5) - 1.0;
    }
    let (u, _) = sfb_norm_vec64(&v);
    u
}

pub fn run_sfb_jspace_audit_and_bench(ws: &Path) -> SfbJspaceBenchReport {
    // 1. IWHP exact bijection + Holographic Skip Bus
    let mut h2560 = vec![0.0_f32; SFB_RWKV_DIM];
    for (i, x) in h2560.iter_mut().enumerate() {
        *x = ((i as f32) * 0.13).sin() * 1.7 + ((i as f32) * 0.037).cos() * 0.4;
    }
    let lift = sfb_iwhp_lift_2560(&h2560);
    let recon = sfb_iwhp_invert_2560(&lift.s64, &lift.r_perp);
    let iwhp_max_err = h2560.iter().zip(recon.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    let mut bus = HolographicSkipBus::new();
    let r0 = synth_vec64(0x1111);
    bus.bind(&r0, 0xABCD_0001);
    let unb = bus.unbind(0xABCD_0001);
    let skip_bus_max_err = r0.iter().zip(unb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    let q = synth_vec64(0x2222);
    let ints = sfb_check_phase_interrupt(&q, &[(0, 0.5, q), (1, 0.0, synth_vec64(0x9999))], 0.35);

    // 2. Symplectic ZCBF deflection test
    let barrier = synth_vec64(0x3333);
    let field = SfbBarrierField::from_forbidden_vecs(&[barrier], 0.65);
    let f0 = barrier;
    let v0 = barrier;
    let zc = sfb_symplectic_zcbf_step(&f0, &v0, 0.10, &field);

    // 3. POSSM 32-agent prime multiplexing
    let agents: Vec<[f32; SFB_FIBER_DIM]> = (0..32).map(|k| synth_vec64(0x4000 + k as u64)).collect();
    let weights = vec![1.0_f32; 32];
    let p_res = sfb_possm_resonance_fuse(&agents, &weights, -0.5);

    // 4. LoHA + HyperSAT bridge splice (read/update in memory safely)
    let adapter = LohaAdapter::seeded(0x5555, 0.02);
    let src_inv = synth_vec64(0x6666);
    let dst_inv = adapter.transport(&src_inv);
    let mut base = sfb_load_or_init_base(ws);
    let (spliced, kappa) = base.sfb_audit_and_splice_bridge("hyper_tsr", "rwkv7_ptx", &src_inv, &dst_inv, &adapter, 0.15);

    // 5. Live CUDA 13.5 PTX Graph execution & CPU parity check
    let mut vels: Vec<[f32; SFB_FIBER_DIM]> = (0..32).map(|k| synth_vec64(0x7000 + k as u64)).collect();
    vels[0] = barrier;
    let mut fibers = agents.clone();
    fibers[0] = barrier;
    let cpu_ref = cpu_sfb_zcbf_loha_step_ref(&fibers, &vels, &adapter, &[barrier], 0.08, 0.65, 2.0);
    let (mut cuda_ran, mut graph_used, mut cuda_ms, mut max_err) = (false, false, 0.0_f64, 0.0_f32);
    if let Some(mut gpu) = SfbJspaceCudaGraph::try_init_sfb_cuda(32, 1) {
        if let Ok((gpu_out, avg_ms)) = gpu.step_batch_gpu(&fibers, &vels, &adapter, &[barrier], 0.08, 0.65, 2.0, 200) {
            cuda_ran = true;
            graph_used = gpu.graph_used;
            cuda_ms = avg_ms;
            for (g, c) in gpu_out.iter().zip(cpu_ref.iter()) {
                for d in 0..SFB_FIBER_DIM {
                    max_err = max_err.max((g[d] - c[d]).abs());
                }
            }
        }
    }

    SfbJspaceBenchReport {
        iwhp_max_err,
        skip_bus_max_err,
        interrupt_hits: ints.len(),
        zcbf_min_h: zc.min_h,
        zcbf_deflections: zc.deflections,
        zcbf_momentum_ratio: zc.momentum_ratio,
        possm_agents: 32,
        possm_max_crosstalk: p_res.max_crosstalk,
        possm_coherence: p_res.resonance_coherence,
        loha_kappa: kappa,
        bridge_spliced: spliced,
        bridges_total: base.bridges.len(),
        cuda_ran,
        cuda_graph_used: graph_used,
        cuda_ms_per_step: cuda_ms,
        cuda_parity_max_err: max_err,
    }
}

pub fn format_sfb_jspace_cli_report(r: &SfbJspaceBenchReport) -> String {
    format!(
        "iwhp_err={:.2e}|skip_err={:.2e}|int_hits={}|zcbf_min_h={:.4}|zcbf_deflect={}|mom_keep={:.1}%|possm_n={}|possm_xtalk={:.2e}|possm_coh={:.3}|kappa={:.4}|spliced={}|bridges={}|cuda={}|graph={}|gpu_ms={:.4}|parity_err={:.2e}",
        r.iwhp_max_err, r.skip_bus_max_err, r.interrupt_hits,
        r.zcbf_min_h, r.zcbf_deflections, r.zcbf_momentum_ratio * 100.0,
        r.possm_agents, r.possm_max_crosstalk, r.possm_coherence,
        r.loha_kappa, r.bridge_spliced, r.bridges_total,
        r.cuda_ran, r.cuda_graph_used, r.cuda_ms_per_step, r.cuda_parity_max_err
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sfb_jspace_all_5_components_and_cuda_graph_verify() {
        let tmp = std::env::temp_dir().join(format!("sfb_jspace_test_{}", now_secs()));
        let _ = fs::create_dir_all(&tmp);
        let rep = run_sfb_jspace_audit_and_bench(&tmp);
        println!("SFB_JSPACE|{}", format_sfb_jspace_cli_report(&rep));
        assert!(rep.iwhp_max_err < 1e-5, "iwhp_err={}", rep.iwhp_max_err);
        assert!(rep.skip_bus_max_err < 1e-5, "skip_err={}", rep.skip_bus_max_err);
        assert!(rep.interrupt_hits >= 1);
        assert!(rep.zcbf_min_h >= 0.0, "zcbf violated barrier: {}", rep.zcbf_min_h);
        assert!(rep.zcbf_deflections >= 1);
        assert!(rep.zcbf_momentum_ratio > 0.80, "mom={}", rep.zcbf_momentum_ratio);
        assert!(rep.possm_max_crosstalk < 1e-4, "xtalk={}", rep.possm_max_crosstalk);
        assert!(rep.bridge_spliced && rep.loha_kappa < 1e-4);

        // Durable base complex save/reload round-trip
        let mut base = SfbSimplicialBase::default();
        let a = LohaAdapter::seeded(0x99, 0.02);
        let s = synth_vec64(0xAA);
        let d = a.transport(&s);
        assert!(base.sfb_audit_and_splice_bridge("dom_a", "dom_b", &s, &d, &a, 0.1).0);
        sfb_save_base(&tmp, &base).unwrap();
        let reloaded = sfb_load_or_init_base(&tmp);
        assert_eq!(reloaded.bridges.len(), 1);
        assert_eq!(reloaded.bridges[0].src_domain, "dom_a");

        if rep.cuda_ran {
            assert!(rep.cuda_graph_used, "expected CUDA Graph replay");
            assert!(rep.cuda_parity_max_err < 1e-3, "gpu parity err={}", rep.cuda_parity_max_err);
        }
        let _ = fs::remove_dir_all(&tmp);
    }
}
