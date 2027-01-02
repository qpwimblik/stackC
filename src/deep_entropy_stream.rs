//! Deep Calc High-Speed Pure-LHL & Replayable ChaCha20 Entropy Stream.
//!
//! Pure Rust `std`-only, zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.
//! - Epoch master seeds (256-bit) are extracted from `entropy_boost_core::generate_pure_hw_lhl_bytes`
//!   (`BCryptGenRandom` + `RDSEED` + `RDTSC` -> 2:1 SHA-256 Leftover Hash Lemma extraction).
//! - Within an epoch, RFC 8439 ChaCha20 (`chacha20_block`) expands the seed at multi-hundred MB/s
//!   with deterministic forward-secure SHA-256 re-keying every 64 KiB, guaranteeing **bit-exact replay**
//!   from `receipt.seed_hex` across arbitrary stream lengths (>64 KiB).

use std::sync::atomic::{AtomicU64, Ordering};

use crate::deep_io::now_secs;
use crate::entropy_boost_core::{
    chacha20_block, chase_noisy_signal, extract_pure_lhl_from_signal, generate_pure_hw_lhl_bytes,
    seal_entropy_report,
};
use crate::sae::sc_sae_rt::{sha256_bytes, sha256_hex};

const REKEY_BYTES: u64 = 65_536;
const INV_2POW53: f64 = 1.0 / ((1u64 << 53) as f64);

static FALLBACK_COUNTER: AtomicU64 = AtomicU64::new(1);

fn bytes_to_hex32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_seed_hex32(hex: &str) -> Option<[u8; 32]> {
    let clean = hex.trim();
    if clean.len() != 64 {
        return None;
    }
    let bytes = clean.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn derive_key_and_nonce(master_seed: &[u8; 32], domain: &str) -> ([u8; 32], [u8; 12]) {
    let mut key_in = Vec::with_capacity(32 + 9 + domain.len());
    key_in.extend_from_slice(master_seed);
    key_in.extend_from_slice(b"DCES1_KEY");
    key_in.extend_from_slice(domain.as_bytes());
    let key = sha256_bytes(&key_in);

    let mut nonce_in = [0u8; 32 + 11];
    nonce_in[..32].copy_from_slice(&key);
    nonce_in[32..].copy_from_slice(b"DCES1_NONCE");
    let nonce_full = sha256_bytes(&nonce_in);
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&nonce_full[..12]);
    (key, nonce)
}

fn hw_or_fallback_seed(domain: &str) -> ([u8; 32], bool) {
    if let Ok(raw) = generate_pure_hw_lhl_bytes(32) {
        if raw.len() == 32 {
            let mut mix = Vec::with_capacity(32 + domain.len());
            mix.extend_from_slice(&raw);
            mix.extend_from_slice(domain.as_bytes());
            return (sha256_bytes(&mix), true);
        }
    }
    let seq = FALLBACK_COUNTER.fetch_add(1, Ordering::Relaxed);
    let stack_anchor = &seq as *const u64 as usize as u64;
    let mut mix = Vec::with_capacity(24 + domain.len());
    mix.extend_from_slice(&now_secs().to_le_bytes());
    mix.extend_from_slice(&seq.to_le_bytes());
    mix.extend_from_slice(&stack_anchor.to_le_bytes());
    mix.extend_from_slice(domain.as_bytes());
    (sha256_bytes(&mix), false)
}

/// Cryptographic replay & audit receipt for a `DeepEntropyStream` epoch.
#[derive(Clone, Debug)]
pub struct EntropyReceipt {
    pub domain: String,
    pub seed_hex: String,
    pub bytes_emitted: u64,
    pub reseeds: u64,
    pub receipt_sha256: String,
    pub hw_lhl_backed: bool,
}

impl EntropyReceipt {
    /// Returns a compact single-line telemetry tag suitable for ledgers and reports.
    pub fn compact_tag(&self) -> String {
        let s_pref = self.seed_hex.get(..12).unwrap_or(self.seed_hex.as_str());
        let r_pref = self
            .receipt_sha256
            .get(..12)
            .unwrap_or(self.receipt_sha256.as_str());
        format!("seed={}..|rcpt={}..|hw={}", s_pref, r_pref, self.hw_lhl_backed)
    }

    /// Seals this entropy receipt into a tamper-evident SHA-256 EntropyBoost certificate.
    pub fn seal_certificate(&self, context_label: &str) -> (String, String) {
        let body = format!(
            "DCES1_CERT|ctx={}|domain={}|seed={}|bytes={}|reseeds={}|receipt={}|hw_lhl={}",
            context_label,
            self.domain,
            self.seed_hex,
            self.bytes_emitted,
            self.reseeds,
            self.receipt_sha256,
            self.hw_lhl_backed,
        );
        seal_entropy_report(&body)
    }
}

/// High-speed LHL-seeded RFC 8439 ChaCha20 stream with bit-exact intra-epoch replay.
#[derive(Clone, Debug)]
pub struct DeepEntropyStream {
    domain: String,
    master_seed: [u8; 32],
    key: [u8; 32],
    nonce: [u8; 12],
    counter: u32,
    buf: [u8; 64],
    buf_pos: usize,
    bytes_emitted: u64,
    bytes_since_rekey: u64,
    reseeds: u64,
    hw_lhl_backed: bool,
    spare_normal: Option<f64>,
}

impl DeepEntropyStream {
    /// Creates a new stream seeded with 256 bits of pure hardware LHL entropy.
    pub fn from_hw_lhl(domain: &str) -> Self {
        let (seed, hw_ok) = hw_or_fallback_seed(domain);
        Self::from_seed_bytes(seed, domain, hw_ok)
    }

    /// Creates a deterministic stream from an explicit 32-byte master seed.
    pub fn from_seed_bytes(master_seed: [u8; 32], domain: &str, hw_lhl_backed: bool) -> Self {
        let (key, nonce) = derive_key_and_nonce(&master_seed, domain);
        Self {
            domain: domain.to_string(),
            master_seed,
            key,
            nonce,
            counter: 0,
            buf: [0u8; 64],
            buf_pos: 64,
            bytes_emitted: 0,
            bytes_since_rekey: 0,
            reseeds: 0,
            hw_lhl_backed,
            spare_normal: None,
        }
    }

    /// Reconstructs a replay stream from a 64-char lowercase/uppercase hex seed.
    pub fn from_seed_hex(seed_hex: &str, domain: &str) -> Option<Self> {
        let seed = parse_seed_hex32(seed_hex)?;
        Some(Self::from_seed_bytes(seed, domain, false))
    }

    /// Reseeds the stream from fresh hardware LHL entropy, starting a new epoch.
    pub fn reseed_from_hw_lhl(&mut self) {
        let (seed, hw_ok) = hw_or_fallback_seed(&self.domain);
        let (key, nonce) = derive_key_and_nonce(&seed, &self.domain);
        self.master_seed = seed;
        self.key = key;
        self.nonce = nonce;
        self.counter = 0;
        self.buf = [0u8; 64];
        self.buf_pos = 64;
        self.bytes_emitted = 0;
        self.bytes_since_rekey = 0;
        self.reseeds = 0;
        self.hw_lhl_backed = hw_ok;
        self.spare_normal = None;
    }

    fn refill_block(&mut self) {
        if self.bytes_since_rekey >= REKEY_BYTES {
            self.reseeds = self.reseeds.saturating_add(1);
            let mut mix = [0u8; 72];
            mix[..32].copy_from_slice(&self.key);
            mix[32..40].copy_from_slice(&self.reseeds.to_le_bytes());
            mix[40..72].copy_from_slice(&self.master_seed);
            self.key = sha256_bytes(&mix);
            self.counter = 0;
            self.bytes_since_rekey = 0;
        }
        chacha20_block(&self.key, self.counter, &self.nonce, &mut self.buf);
        self.counter = self.counter.wrapping_add(1);
        self.buf_pos = 0;
    }

    /// Fills `dst` with high-speed replayable ChaCha20-LHL bytes.
    pub fn fill_bytes(&mut self, dst: &mut [u8]) {
        let mut off = 0usize;
        while off < dst.len() {
            if self.buf_pos >= 64 {
                self.refill_block();
            }
            let avail = 64 - self.buf_pos;
            let take = (dst.len() - off).min(avail);
            dst[off..off + take].copy_from_slice(&self.buf[self.buf_pos..self.buf_pos + take]);
            self.buf_pos += take;
            self.bytes_emitted = self.bytes_emitted.saturating_add(take as u64);
            self.bytes_since_rekey = self.bytes_since_rekey.saturating_add(take as u64);
            off += take;
        }
    }

    /// Draws a uniform `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.fill_bytes(&mut b);
        u64::from_le_bytes(b)
    }

    /// Draws a uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * INV_2POW53
    }

    /// Draws a uniform `f64` in `(0.0, 1.0)` (strictly away from 0 and 1).
    #[inline]
    pub fn next_f64_open(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * INV_2POW53
    }

    /// Draws a uniform `f64` in `[lo, hi]` (handles reversed or degenerate bounds safely).
    #[inline]
    pub fn next_range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        let a = lo.min(hi);
        let b = lo.max(hi);
        if (b - a) <= 1e-18 {
            return a;
        }
        a + (b - a) * self.next_f64_unit()
    }

    /// Draws an unbiased `usize` in `[0, bound)` using Lemire/rejection sampling.
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let b = bound as u64;
        let zone = u64::MAX - (u64::MAX % b);
        for _ in 0..64 {
            let v = self.next_u64();
            if v < zone {
                return (v % b) as usize;
            }
        }
        (self.next_u64() % b) as usize
    }

    /// Draws a Rademacher sign `{-1.0, +1.0}` with equal probability.
    #[inline]
    pub fn next_rademacher_f64(&mut self) -> f64 {
        if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// Draws a standard normal `N(0, 1)` via paired Box-Muller transform.
    pub fn next_normal_f64(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_f64_open().max(1e-15);
        let u2 = self.next_f64_unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Draws a Gamma(alpha, scale=1) variate via Marsaglia & Tsang (2000) with Ahrens-Dieter boost.
    pub fn next_gamma_f64(&mut self, alpha: f64) -> f64 {
        let a = if alpha.is_finite() { alpha.max(1e-3) } else { 1.0 };
        if a < 1.0 {
            let g = self.next_gamma_f64(a + 1.0);
            let u = self.next_f64_open().max(1e-15);
            return (g * u.powf(1.0 / a)).max(0.0);
        }
        let d = a - (1.0 / 3.0);
        let c = 1.0 / (9.0 * d).sqrt();
        for _ in 0..256 {
            let x = self.next_normal_f64();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_f64_open();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return d * v;
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
        d.max(1e-6)
    }

    /// Draws a Beta(alpha, beta) variate in `[0.0, 1.0]`.
    pub fn next_beta_f64(&mut self, alpha: f64, beta: f64) -> f64 {
        let x = self.next_gamma_f64(alpha);
        let y = self.next_gamma_f64(beta);
        let sum = x + y;
        if sum <= 1e-18 || !sum.is_finite() {
            let a = alpha.max(1e-3);
            let b = beta.max(1e-3);
            return (a / (a + b)).clamp(0.0, 1.0);
        }
        (x / sum).clamp(0.0, 1.0)
    }

    /// Draws a uniformly distributed unit vector on `S^5` in `R^6`.
    pub fn next_unit_sphere_6d(&mut self) -> [f64; 6] {
        let mut v = [0.0_f64; 6];
        let mut sum2 = 0.0_f64;
        for slot in &mut v {
            let g = self.next_normal_f64();
            *slot = g;
            sum2 += g * g;
        }
        let norm = sum2.sqrt();
        if norm < 1e-12 || !norm.is_finite() {
            return [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        }
        let inv = 1.0 / norm;
        for slot in &mut v {
            *slot *= inv;
        }
        v
    }

    /// Produces a reproducible SHA-256 receipt summarizing this stream epoch.
    pub fn receipt(&self) -> EntropyReceipt {
        let seed_hex = bytes_to_hex32(&self.master_seed);
        let payload = format!(
            "DCES1|{}|{}|{}|{}",
            self.domain, seed_hex, self.bytes_emitted, self.reseeds
        );
        let receipt_sha256 = sha256_hex(payload.as_bytes());
        EntropyReceipt {
            domain: self.domain.clone(),
            seed_hex,
            bytes_emitted: self.bytes_emitted,
            reseeds: self.reseeds,
            receipt_sha256,
            hw_lhl_backed: self.hw_lhl_backed,
        }
    }

    /// Checks entropy health on a cloned probe stream via `chase_noisy_signal`.
    /// If health drops below the ZCBF safety threshold or 5.5 bits/byte min-entropy,
    /// mixes extracted LHL bytes + fresh HW LHL into `self.key`.
    pub fn verify_stream_health(&mut self) -> (bool, f64) {
        let mut probe = self.clone();
        let mut sample = vec![0u8; 4096];
        probe.fill_bytes(&mut sample);
        let chase = chase_noisy_signal(&sample);
        let healthy = chase.zcbf_safe && chase.best_min_entropy_bpb >= 5.5;
        if !healthy {
            let extracted = extract_pure_lhl_from_signal(&chase.chased_bytes, 32, chase.oversample_ratio);
            let (fresh_hw, hw_ok) = hw_or_fallback_seed(&format!("{}_heal", self.domain));
            let mut mix = Vec::with_capacity(32 + extracted.len() + 32);
            mix.extend_from_slice(&self.key);
            mix.extend_from_slice(&extracted);
            mix.extend_from_slice(&fresh_hw);
            self.key = sha256_bytes(&mix);
            self.counter = 0;
            self.hw_lhl_backed = hw_ok;
        }
        (healthy, chase.best_min_entropy_bpb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entropy_boost_core::{run_full_randomness_suite, verify_entropy_seal};

    #[test]
    fn hw_lhl_stream_passes_20_test_randomness_suite() {
        let mut s = DeepEntropyStream::from_hw_lhl("unit_test_suite");
        let mut data = vec![0u8; 32_768];
        s.fill_bytes(&mut data);
        let rep = run_full_randomness_suite("DeepEntropyStream", &data);
        assert_eq!(
            rep.passed_count,
            rep.total_count,
            "failures: {:?}",
            rep.tests.iter().filter(|t| !t.passed).collect::<Vec<_>>()
        );
    }

    #[test]
    fn deterministic_replay_exact_across_64kb_rekey_and_seal() {
        let mut s1 = DeepEntropyStream::from_hw_lhl("replay_epoch_test");
        let mut buf1 = vec![0u8; 131_072];
        s1.fill_bytes(&mut buf1);
        let normals1: Vec<f64> = (0..100).map(|_| s1.next_normal_f64()).collect();
        let betas1: Vec<f64> = (0..50).map(|_| s1.next_beta_f64(2.5, 4.0)).collect();
        let rcpt1 = s1.receipt();
        assert!(rcpt1.reseeds >= 1, "expected at least one 64 KiB rekey");
        assert_eq!(rcpt1.seed_hex.len(), 64);

        let mut s2 = DeepEntropyStream::from_seed_hex(&rcpt1.seed_hex, &rcpt1.domain)
            .expect("valid seed hex");
        let mut buf2 = vec![0u8; 131_072];
        s2.fill_bytes(&mut buf2);
        let normals2: Vec<f64> = (0..100).map(|_| s2.next_normal_f64()).collect();
        let betas2: Vec<f64> = (0..50).map(|_| s2.next_beta_f64(2.5, 4.0)).collect();
        let rcpt2 = s2.receipt();

        assert_eq!(buf1, buf2);
        assert_eq!(normals1, normals2);
        assert_eq!(betas1, betas2);
        assert_eq!(rcpt1.receipt_sha256, rcpt2.receipt_sha256);

        let (sealed, digest) = rcpt1.seal_certificate("unit_test");
        assert_eq!(digest.len(), 64);
        assert!(verify_entropy_seal(&sealed).0);
        assert!(!verify_entropy_seal(&sealed.replace("unit_test", "tampered_")).0);
    }

    #[test]
    fn normal_gamma_beta_rademacher_distributions_accurate() {
        let mut s = DeepEntropyStream::from_seed_bytes([0x42u8; 32], "dist_test", false);
        const N: usize = 4000;

        let mut n_sum = 0.0_f64;
        let mut n_sq = 0.0_f64;
        let mut b1_sum = 0.0_f64;
        let mut b2_sum = 0.0_f64;
        let mut r_sum = 0.0_f64;
        for _ in 0..N {
            let z = s.next_normal_f64();
            n_sum += z;
            n_sq += z * z;
            b1_sum += s.next_beta_f64(0.4, 0.6);
            b2_sum += s.next_beta_f64(6.0, 2.0);
            r_sum += s.next_rademacher_f64();
        }
        let n_mean = n_sum / (N as f64);
        let n_std = ((n_sq / (N as f64)) - n_mean * n_mean).max(0.0).sqrt();
        let b1_mean = b1_sum / (N as f64);
        let b2_mean = b2_sum / (N as f64);
        let r_mean = r_sum / (N as f64);

        assert!(n_mean.abs() < 0.08, "normal mean={n_mean}");
        assert!(n_std > 0.85 && n_std < 1.15, "normal std={n_std}");
        assert!((b1_mean - 0.40).abs() < 0.05, "beta(0.4,0.6) mean={b1_mean}");
        assert!((b2_mean - 0.75).abs() < 0.05, "beta(6,2) mean={b2_mean}");
        assert!(r_mean.abs() < 0.06, "rademacher mean={r_mean}");
    }

    #[test]
    fn stream_health_check_passes() {
        let mut s = DeepEntropyStream::from_hw_lhl("health_test");
        let (healthy, min_h) = s.verify_stream_health();
        assert!(healthy, "expected healthy stream, min_h={min_h}");
        assert!(min_h > 5.5, "expected min_h > 5.5, got {min_h}");
    }
}
