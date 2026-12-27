//! RWKV-7 Native Coherent Sampler (Exact Full-Vocab Logits):
//! - Exponentially-decaying full-history presence + frequency penalties (`decay = 0.996`)
//!   with grammar, punctuation, and newline exemption (eliminates the 64-token cliff and
//!   prevents corrupting `" the"`, `"."`, `"\n"`, etc.).
//! - Full-history **DRY** (Don't Repeat Yourself) n-gram continuation blocker (`k >= 2`),
//!   exponentially suppressing the exact token that would continue any repeated phrase.
//! - **Entropy-Adaptive Min-P + Top-P** nucleus sampling with deterministic SplitMix64 RNG
//!   and per-branch fluency (`mean_logprob`) + `dry_hits` telemetry.
//!
//! Pure Rust `std` leaf (`fan_out = 0`, `cycles = 0`, zero `unsafe`, zero `.unwrap()` outside tests).

const TOP_CAND_K: usize = 64;

const GLUE_WORDS: &[&str] = &[
    "the", "a", "an", "of", "to", "in", "is", "are", "and", "for", "on", "that", "with", "as",
    "it", "be", "by", "this", "from", "or", "was", "were", "not", "can", "at", "have", "has",
    "had", "but", "if", "so", "we", "you", "they", "will", "would", "all", "its", "which",
];

#[derive(Clone, Copy, Debug)]
pub struct CoherentSamplerConfig {
    pub base_temp: f32,
    pub min_p: f32,
    pub top_p: f32,
    pub alpha_presence: f32,
    pub alpha_frequency: f32,
    pub penalty_decay: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_min_match: usize,
    pub dry_max_match: usize,
}

impl Default for CoherentSamplerConfig {
    fn default() -> Self {
        Self {
            base_temp: 0.56,
            min_p: 0.06,
            top_p: 0.88,
            alpha_presence: 0.35,
            alpha_frequency: 0.35,
            penalty_decay: 0.996,
            dry_multiplier: 0.85,
            dry_base: 1.75,
            dry_min_match: 2,
            dry_max_match: 16,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BranchSampleStats {
    pub mean_logprob: f32,
    pub dry_hits: u32,
    pub tokens_sampled: u32,
}

fn sampler_splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn sampler_rand01(seed: u64) -> f32 {
    let bits = (sampler_splitmix64(seed) >> 40) as u32;
    (bits as f32) / ((1u32 << 24) as f32)
}

fn is_glue_or_punct_token(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if bytes.iter().all(|b| b.is_ascii_whitespace()) {
        return true;
    }
    if bytes.len() == 1 {
        return matches!(
            bytes[0],
            b'.' | b',' | b';' | b':' | b'!' | b'?' | b'(' | b')' | b'"' | b'\'' | b'-' | b'/'
        );
    }
    if bytes.len() <= 8 && bytes.is_ascii() {
        let Ok(s) = std::str::from_utf8(bytes) else { return false; };
        let t = s.trim_start_matches(' ');
        if !t.is_empty() && t.len() <= 6 && t.bytes().all(|b| b.is_ascii_alphabetic()) {
            let low = t.to_ascii_lowercase();
            return GLUE_WORDS.contains(&low.as_str());
        }
    }
    false
}

/// Exact-logit coherent sampler combining decaying presence/frequency penalties,
/// full-history DRY n-gram blocking, and entropy-adaptive Min-P + Top-P sampling.
pub struct Rwkv7CoherentSampler {
    cfg: CoherentSamplerConfig,
    exempt: Vec<bool>,
    has_hyphen: Vec<bool>,
    occ: Vec<f32>,
    history: Vec<u32>,
    logprob_sum: f64,
    dry_hits: u32,
    tokens_sampled: u32,
}

impl Rwkv7CoherentSampler {
    pub fn new(vocab_bytes: &[Vec<u8>], cfg: CoherentSamplerConfig) -> Self {
        let n = vocab_bytes.len();
        let mut exempt = Vec::with_capacity(n);
        let mut has_hyphen = Vec::with_capacity(n);
        for vb in vocab_bytes {
            exempt.push(is_glue_or_punct_token(vb));
            has_hyphen.push(vb.contains(&b'-'));
        }
        Self {
            cfg,
            exempt,
            has_hyphen,
            occ: vec![0.0_f32; n],
            history: Vec::with_capacity(256),
            logprob_sum: 0.0,
            dry_hits: 0,
            tokens_sampled: 0,
        }
    }

    /// Adds light initial presence (`0.15`) for non-exempt tokens in the trailing prompt window
    /// to discourage verbatim prompt echoing without polluting DRY sequence history.
    pub fn seed_prompt_tail(&mut self, tail: &[u32]) {
        let start = tail.len().saturating_sub(48);
        let vlim = self.occ.len();
        for &tok in &tail[start..] {
            let ti = tok as usize;
            if ti > 0 && ti < vlim && !self.exempt[ti] {
                self.occ[ti] = (self.occ[ti] + 0.15).min(0.45);
            }
        }
    }

    /// Seeds already-generated assistant tokens (used by `O(delta)` continuation) into both
    /// full-history occurrence counts and DRY sequence history.
    pub fn seed_generated_history(&mut self, prior: &[u32]) {
        let vlim = self.occ.len();
        let dec = self.cfg.penalty_decay.clamp(0.90, 0.9999);
        for &tok in prior {
            for c in &mut self.occ {
                if *c > 0.001 {
                    *c *= dec;
                }
            }
            let ti = tok as usize;
            if ti > 0 && ti < vlim && !self.exempt[ti] {
                self.occ[ti] = (self.occ[ti] + 1.0).min(12.0);
            }
            self.history.push(tok);
        }
    }

    /// Computes exact per-token DRY continuation penalties matching trailing suffixes of `self.history`.
    fn collect_dry_penalties(&self) -> Vec<(usize, f32)> {
        let n = self.history.len();
        let min_m = self.cfg.dry_min_match.max(2);
        if self.cfg.dry_multiplier <= 0.0 || n < min_m + 1 {
            return Vec::new();
        }
        let max_m = self.cfg.dry_max_match.max(min_m).min(n - 1);
        let vlim = self.occ.len();
        let last_tok = self.history[n - 1];
        let mut pens: Vec<(usize, f32)> = Vec::new();

        // Scan backwards across all prior occurrences of `last_tok`.
        let mut pos = n - 1;
        while pos >= min_m {
            pos -= 1;
            if self.history[pos] != last_tok {
                continue;
            }
            let mut k = 1usize;
            while k < max_m && pos >= k && self.history[pos - k] == self.history[n - 1 - k] {
                k += 1;
            }
            if k >= min_m {
                let next_tok = self.history[pos + 1] as usize;
                if next_tok > 0 && next_tok < vlim {
                    let exp_p = ((k - 1) as f32).min(8.0);
                    let pen = self.cfg.dry_multiplier * self.cfg.dry_base.powf(exp_p);
                    if let Some(ex) = pens.iter_mut().find(|(t, _)| *t == next_tok) {
                        if pen > ex.1 { ex.1 = pen; }
                    } else {
                        pens.push((next_tok, pen));
                    }
                }
            }
        }
        pens
    }

    /// Samples the next token ID from full exact raw logits and updates state & telemetry.
    pub fn sample_next(
        &mut self,
        raw_logits: &[f32],
        banned: &[u32],
        avoid_hyphen: bool,
        step_seed: u64,
    ) -> u32 {
        let lim = raw_logits.len().min(self.occ.len());
        if lim <= 1 {
            return 0;
        }
        let dry_pens = self.collect_dry_penalties();

        // Find raw top-1 for DRY telemetry & compute top-64 adjusted logits.
        let mut raw_best_id = 0usize;
        let mut raw_best_lv = f32::NEG_INFINITY;
        let mut top: Vec<(f32, usize)> = Vec::with_capacity(TOP_CAND_K);
        let mut floor_v = f32::NEG_INFINITY;

        for tid in 1..lim {
            let raw = raw_logits[tid];
            if !raw.is_finite() {
                continue;
            }
            if raw > raw_best_lv {
                raw_best_lv = raw;
                raw_best_id = tid;
            }
            if banned.contains(&(tid as u32)) {
                continue;
            }
            let mut adj = raw;
            if !self.exempt[tid] {
                let oc = self.occ[tid];
                if oc > 0.01 {
                    adj -= self.cfg.alpha_presence + self.cfg.alpha_frequency * oc;
                }
            }
            if avoid_hyphen && self.has_hyphen[tid] {
                adj -= 4.0;
            }
            if !dry_pens.is_empty() {
                if let Some(&(_, dp)) = dry_pens.iter().find(|(t, _)| *t == tid) {
                    adj -= dp;
                }
            }
            if top.len() < TOP_CAND_K {
                top.push((adj, tid));
                if adj < floor_v || top.len() == 1 {
                    floor_v = adj;
                }
            } else if adj > floor_v {
                if let Some((min_i, _)) = top
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1 .0.total_cmp(&b.1 .0))
                {
                    top[min_i] = (adj, tid);
                    floor_v = top.iter().map(|x| x.0).fold(f32::INFINITY, f32::min);
                }
            }
        }
        if dry_pens.iter().any(|(t, _)| *t == raw_best_id) {
            self.dry_hits = self.dry_hits.saturating_add(1);
        }
        if top.is_empty() {
            return 0;
        }
        top.sort_by(|a, b| b.0.total_cmp(&a.0));

        // Base softmax over top-64 to compute exact Shannon entropy `H`.
        let max_adj = top[0].0;
        let mut base_sum = 0.0_f32;
        let mut probs: Vec<f32> = Vec::with_capacity(top.len());
        for &(lv, _) in &top {
            let e = (lv - max_adj).clamp(-30.0, 0.0).exp();
            probs.push(e);
            base_sum += e;
        }
        let inv_base = 1.0 / base_sum.max(1e-8);
        let mut entropy = 0.0_f32;
        for p in &mut probs {
            *p *= inv_base;
            if *p > 1e-7 {
                entropy -= *p * p.ln();
            }
        }

        // Entropy-adaptive temperature, Min-P, and Top-P nucleus thresholds.
        let (eff_temp, eff_min_p, eff_top_p) = if entropy < 0.70 {
            ((self.cfg.base_temp * 0.55).max(0.20), self.cfg.min_p, self.cfg.top_p)
        } else if entropy > 2.20 {
            (
                self.cfg.base_temp,
                (self.cfg.min_p * 1.60).min(0.14),
                (self.cfg.top_p - 0.08).max(0.75),
            )
        } else {
            (self.cfg.base_temp, self.cfg.min_p, self.cfg.top_p)
        };

        let chosen = if eff_temp <= 0.05 {
            top[0].1
        } else {
            let inv_t = 1.0 / eff_temp;
            let mut t_weights: Vec<(usize, f32)> = Vec::with_capacity(top.len());
            let mut t_sum = 0.0_f32;
            for &(lv, tid) in &top {
                let w = ((lv - max_adj) * inv_t).clamp(-30.0, 0.0).exp();
                t_weights.push((tid, w));
                t_sum += w;
            }
            let inv_ts = 1.0 / t_sum.max(1e-8);
            for (_, w) in &mut t_weights {
                *w *= inv_ts;
            }
            let p_max = t_weights[0].1;
            let min_thresh = p_max * eff_min_p.clamp(0.0, 0.5);
            let mut kept: Vec<(usize, f32)> = Vec::with_capacity(t_weights.len());
            let mut cum = 0.0_f32;
            for (idx, (tid, p)) in t_weights.into_iter().enumerate() {
                if idx > 0 && p < min_thresh {
                    break;
                }
                kept.push((tid, p));
                cum += p;
                if cum >= eff_top_p.clamp(0.2, 1.0) {
                    break;
                }
            }
            let kept_sum: f32 = kept.iter().map(|x| x.1).sum();
            let r = sampler_rand01(step_seed) * kept_sum.max(1e-8);
            let mut acc = 0.0_f32;
            let mut pick = kept[0].0;
            for &(tid, p) in &kept {
                acc += p;
                if acc >= r {
                    pick = tid;
                    break;
                }
            }
            pick
        };

        // Record exact raw log-probability for fluency scoring.
        let mut raw_lse_sum = 0.0_f32;
        for &(_, tid) in &top {
            let rv = raw_logits[tid];
            if rv.is_finite() {
                raw_lse_sum += (rv - raw_best_lv).clamp(-30.0, 0.0).exp();
            }
        }
        let chosen_raw = raw_logits[chosen];
        if chosen_raw.is_finite() && raw_lse_sum > 1e-8 {
            let lp = ((chosen_raw - raw_best_lv) - raw_lse_sum.ln()).clamp(-15.0, 0.0);
            self.logprob_sum += lp as f64;
        }
        self.tokens_sampled = self.tokens_sampled.saturating_add(1);

        // Exponentially decay full-history occurrence table & record chosen token.
        let dec = self.cfg.penalty_decay.clamp(0.90, 0.9999);
        for c in &mut self.occ {
            if *c > 0.001 {
                *c *= dec;
            }
        }
        if chosen < self.occ.len() && !self.exempt[chosen] {
            self.occ[chosen] = (self.occ[chosen] + 1.0).min(12.0);
        }
        self.history.push(chosen as u32);
        chosen as u32
    }

    pub fn stats(&self) -> BranchSampleStats {
        let mean_logprob = if self.tokens_sampled > 0 {
            (self.logprob_sum / (self.tokens_sampled as f64)) as f32
        } else {
            -10.0
        };
        BranchSampleStats {
            mean_logprob,
            dry_hits: self.dry_hits,
            tokens_sampled: self.tokens_sampled,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_vocab() -> Vec<Vec<u8>> {
        vec![
            vec![],
            b" the".to_vec(),
            b".".to_vec(),
            b"\n\n".to_vec(),
            b" optical".to_vec(),
            b" flow".to_vec(),
            b" estimates".to_vec(),
            b" motion".to_vec(),
            b"vectors".to_vec(),
            b"hyper-loop".to_vec(),
            b" frames".to_vec(),
        ]
    }

    #[test]
    fn grammar_glue_exempt_and_long_range_decay_works() {
        let vocab = mk_vocab();
        let mut s = Rwkv7CoherentSampler::new(&vocab, CoherentSamplerConfig { base_temp: 0.0, ..Default::default() });
        assert!(s.exempt[1] && s.exempt[2] && s.exempt[3]);
        assert!(!s.exempt[4] && !s.exempt[5]);

        // Seed token 4 (" optical") then 110 unrelated tokens — occurrence must persist past 64!
        let mut prior = vec![4u32];
        prior.extend(std::iter::repeat(1u32).take(110));
        s.seed_generated_history(&prior);
        assert!(s.occ[4] > 0.50, "expected long-range penalty persistence > 0.50, got {}", s.occ[4]);
        assert_eq!(s.occ[1], 0.0, "glue token ' the' must remain exempt");
    }

    #[test]
    fn dry_blocks_repeated_phrase_over_100_tokens_later() {
        let vocab = mk_vocab();
        let mut s = Rwkv7CoherentSampler::new(
            &vocab,
            CoherentSamplerConfig { base_temp: 0.0, alpha_presence: 0.0, alpha_frequency: 0.0, ..Default::default() },
        );
        // History has [4, 5, 6] (" optical flow estimates"), then 100 tokens, then [4, 5] again.
        let mut prior = vec![4u32, 5, 6];
        prior.extend(std::iter::repeat(1u32).take(100));
        prior.push(4);
        prior.push(5);
        s.seed_generated_history(&prior);

        // Give token 6 (the loop continuation) a slight raw lead over token 7 (" motion").
        let mut logits = vec![-5.0_f32; vocab.len()];
        logits[6] = 3.0;
        logits[7] = 2.6;
        let pick = s.sample_next(&logits, &[], true, 42);
        assert_eq!(pick, 7, "DRY must block repeated phrase continuation token 6");
        assert_eq!(s.stats().dry_hits, 1);
    }

    #[test]
    fn hyphen_avoidance_and_min_p_fluency_stats_work() {
        let vocab = mk_vocab();
        let mut s = Rwkv7CoherentSampler::new(&vocab, CoherentSamplerConfig::default());
        let mut logits = vec![-10.0_f32; vocab.len()];
        logits[9] = 4.0; // "hyper-loop"
        logits[7] = 3.5; // " motion"
        let pick = s.sample_next(&logits, &[], true, 99);
        assert_eq!(pick, 7, "hyphenated token should be suppressed when avoid_hyphen=true");
        let st = s.stats();
        assert_eq!(st.tokens_sampled, 1);
        assert!(st.mean_logprob.is_finite() && st.mean_logprob <= 0.0);
    }
}
