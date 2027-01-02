//! RWKV-7 Native Coherent Sampler (Exact Full-Vocab Logits):
//! - Exponentially-decaying full-history presence + frequency penalties (`decay = 0.996`)
//!   with *gentle* `0.30x` scaling for short English glue words / basic prose punctuation
//!   and *full* `1.00x` penalty for content words, colons (`:`), and newlines (`\n`) so
//!   neither `the / for / example` nor `Simple:\nLight:` escape loops can survive.
//! - Anti-echo prompt sequence matcher: stores trailing prompt token IDs separately from
//!   `occ` so topic words are NEVER suppressed while verbatim 4+-token prompt echoes are blocked.
//! - Full-history **DRY** (Don't Repeat Yourself) n-gram continuation blocker (`k >= 2`),
//!   plus a recent-window colon-spam guard (`>= 2` colon tokens in last 8 generated tokens).
//! - **Entropy-Adaptive Min-P + Top-P** nucleus sampling with deterministic SplitMix64 RNG
//!   and per-branch fluency (`mean_logprob`) + `dry_hits` telemetry.
//!
//! Pure Rust `std` leaf (`fan_out = 0`, `cycles = 0`, zero `unsafe`, zero `.unwrap()` outside tests).

use stackc::deep_entropy_stream::{DeepEntropyStream, EntropyReceipt};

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
            base_temp: 0.60,
            min_p: 0.06,
            top_p: 0.85,
            alpha_presence: 0.35,
            alpha_frequency: 0.35,
            penalty_decay: 0.996,
            dry_multiplier: 1.25,
            dry_base: 1.85,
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

/// Returns the per-token penalty multiplier (`0.30` for light glue/basic prose punctuation,
/// `1.0` for all content words, colons, and newlines so escape loops cannot hide behind exemptions).
fn token_penalty_scale(bytes: &[u8]) -> f32 {
    if bytes.is_empty() {
        return 1.0;
    }
    if bytes.contains(&b':') || bytes.contains(&b'\n') || bytes.contains(&b'\r') {
        return 1.0;
    }
    if bytes.iter().all(|&b| b == b' ' || b == b'\t') {
        return 0.30;
    }
    if bytes.len() == 1 {
        return if matches!(
            bytes[0],
            b'.' | b',' | b';' | b'!' | b'?' | b'(' | b')' | b'"' | b'\'' | b'-' | b'/'
        ) {
            0.30
        } else {
            1.0
        };
    }
    if bytes.len() <= 8 && bytes.is_ascii() {
        let Ok(s) = std::str::from_utf8(bytes) else { return 1.0; };
        let t = s.trim_start_matches(' ');
        if !t.is_empty() && t.len() <= 6 && t.bytes().all(|b| b.is_ascii_alphabetic()) {
            let low = t.to_ascii_lowercase();
            if GLUE_WORDS.contains(&low.as_str()) {
                return 0.30;
            }
        }
    }
    1.0
}

fn token_ends_with_colon(bytes: &[u8]) -> bool {
    let mut end = bytes.len();
    while end > 0 && matches!(bytes[end - 1], b' ' | b'\t' | b'\r' | b'\n') {
        end -= 1;
    }
    end > 0 && bytes[end - 1] == b':'
}

/// Exact-logit coherent sampler combining scaled decaying presence/frequency penalties,
/// full-history DRY n-gram blocking, verbatim prompt-echo blocking, colon-spam guarding,
/// and entropy-adaptive Min-P + Top-P sampling.
pub struct Rwkv7CoherentSampler {
    cfg: CoherentSamplerConfig,
    pen_scale: Vec<f32>,
    has_hyphen: Vec<bool>,
    ends_with_colon: Vec<bool>,
    ends_with_newline: Vec<bool>,
    occ: Vec<f32>,
    active_occ: Vec<usize>,
    history: Vec<u32>,
    prompt_echo_history: Vec<u32>,
    logprob_sum: f64,
    dry_hits: u32,
    tokens_sampled: u32,
    entropy_stream: Option<DeepEntropyStream>,
}

struct ShapedNucleus {
    raw_best_lv: f32,
    top: Vec<(f32, usize)>,
    kept: Vec<(usize, f32)>,
    dry_hit: bool,
    eff_temp: f32,
}

impl Rwkv7CoherentSampler {
    pub fn new(vocab_bytes: &[Vec<u8>], cfg: CoherentSamplerConfig) -> Self {
        let n = vocab_bytes.len();
        let mut pen_scale = Vec::with_capacity(n);
        let mut has_hyphen = Vec::with_capacity(n);
        let mut ends_with_colon = Vec::with_capacity(n);
        let mut ends_with_newline = Vec::with_capacity(n);
        for vb in vocab_bytes {
            pen_scale.push(token_penalty_scale(vb));
            has_hyphen.push(vb.contains(&b'-'));
            ends_with_colon.push(token_ends_with_colon(vb));
            ends_with_newline.push(vb.contains(&b'\n'));
        }
        Self {
            cfg,
            pen_scale,
            has_hyphen,
            ends_with_colon,
            ends_with_newline,
            occ: vec![0.0_f32; n],
            active_occ: Vec::with_capacity(256),
            history: Vec::with_capacity(256),
            prompt_echo_history: Vec::new(),
            logprob_sum: 0.0,
            dry_hits: 0,
            tokens_sampled: 0,
            entropy_stream: None,
        }
    }

    /// Attaches a replayable `DeepEntropyStream` to drive nucleus sampling.
    pub fn with_entropy_stream(mut self, stream: DeepEntropyStream) -> Self {
        self.entropy_stream = Some(stream);
        self
    }

    /// Attaches a fresh hardware-LHL `DeepEntropyStream` for `domain`.
    pub fn attach_lhl_stream(&mut self, domain: &str) {
        self.entropy_stream = Some(DeepEntropyStream::from_hw_lhl(domain));
    }

    /// Returns the cryptographic replay receipt when a `DeepEntropyStream` is attached.
    pub fn entropy_receipt(&self) -> Option<EntropyReceipt> {
        self.entropy_stream.as_ref().map(DeepEntropyStream::receipt)
    }

    /// Records the trailing prompt tokens (up to 96) ONLY for 4+-token verbatim echo detection.
    /// Does NOT populate `self.occ`, so the user's topic words are never suppressed!
    pub fn seed_prompt_tail(&mut self, tail: &[u32]) {
        let start = tail.len().saturating_sub(96);
        self.prompt_echo_history.clear();
        self.prompt_echo_history.extend_from_slice(&tail[start..]);
    }

    /// Seeds already-generated assistant tokens (used by `O(delta)` continuation) into both
    /// full-history occurrence counts and DRY sequence history.
    pub fn seed_generated_history(&mut self, prior: &[u32]) {
        let vlim = self.occ.len();
        let dec = self.cfg.penalty_decay.clamp(0.90, 0.9999);
        for &tok in prior {
            let occ = &mut self.occ;
            self.active_occ.retain(|&idx| {
                occ[idx] *= dec;
                if occ[idx] <= 0.001 {
                    occ[idx] = 0.0;
                    false
                } else {
                    true
                }
            });
            let ti = tok as usize;
            if ti > 0 && ti < vlim {
                if self.occ[ti] == 0.0 {
                    self.active_occ.push(ti);
                }
                self.occ[ti] = (self.occ[ti] + 1.0).min(12.0);
            }
            self.history.push(tok);
        }
    }

    /// Computes exact per-token DRY continuation penalties matching trailing suffixes of
    /// `self.history` AND 4+-token verbatim echoes of `self.prompt_echo_history`.
    fn collect_dry_penalties(&self) -> Vec<(usize, f32)> {
        let n = self.history.len();
        let min_m = self.cfg.dry_min_match.max(2);
        let vlim = self.occ.len();
        let mut pens: Vec<(usize, f32)> = Vec::new();
        let mut push_pen = |tok: usize, pen: f32| {
            if tok == 0 || tok >= vlim {
                return;
            }
            if let Some(ex) = pens.iter_mut().find(|(t, _)| *t == tok) {
                if pen > ex.1 {
                    ex.1 = pen;
                }
            } else {
                pens.push((tok, pen));
            }
        };

        if self.cfg.dry_multiplier > 0.0 && n > min_m {
            let max_m = self.cfg.dry_max_match.max(min_m).min(n - 1);
            let last_tok = self.history[n - 1];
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
                    let exp_p = ((k - 1) as f32).min(8.0);
                    let pen = self.cfg.dry_multiplier * self.cfg.dry_base.powf(exp_p);
                    push_pen(next_tok, pen);
                }
            }
        }

        // Block 4+-token verbatim echoes of the user prompt without penalizing individual words.
        if self.cfg.dry_multiplier > 0.0 && n >= 4 && self.prompt_echo_history.len() >= 5 {
            let pn = self.prompt_echo_history.len();
            let last_tok = self.history[n - 1];
            let max_k = n.min(pn - 1).min(16);
            for pos in 3..(pn - 1) {
                if self.prompt_echo_history[pos] != last_tok {
                    continue;
                }
                let mut k = 1usize;
                while k < max_k
                    && pos >= k
                    && self.prompt_echo_history[pos - k] == self.history[n - 1 - k]
                {
                    k += 1;
                }
                if k >= 4 {
                    let next_tok = self.prompt_echo_history[pos + 1] as usize;
                    let pen = (3.5_f32 + 0.75 * ((k - 4) as f32)).min(8.0);
                    push_pen(next_tok, pen);
                }
            }
        }
        pens
    }

    fn recent_colon_count(&self) -> usize {
        let start = self.history.len().saturating_sub(8);
        let lim = self.ends_with_colon.len();
        self.history[start..]
            .iter()
            .filter(|&&t| (t as usize) < lim && self.ends_with_colon[t as usize])
            .count()
    }

    /// Returns tokens that have already opened `>= 2` lines within the last 48 generated tokens
    /// whenever the most recent token ended with a newline.
    fn collect_repeated_line_openers(&self) -> Vec<u32> {
        let n = self.history.len();
        let lim = self.ends_with_newline.len();
        if n < 3 {
            return Vec::new();
        }
        let last = self.history[n - 1] as usize;
        if last >= lim || !self.ends_with_newline[last] {
            return Vec::new();
        }
        let start = n.saturating_sub(48);
        let mut counts: Vec<(u32, u8)> = Vec::new();
        for i in (start + 1)..n {
            let prev = self.history[i - 1] as usize;
            if prev < lim && self.ends_with_newline[prev] {
                let opener = self.history[i];
                if let Some(ex) = counts.iter_mut().find(|(t, _)| *t == opener) {
                    ex.1 = ex.1.saturating_add(1);
                } else {
                    counts.push((opener, 1));
                }
            }
        }
        counts
            .into_iter()
            .filter_map(|(t, c)| if c >= 2 { Some(t) } else { None })
            .collect()
    }

    /// Computes the penalty-shaped top-64 candidates, entropy-adaptive nucleus, and DRY hit flag.
    fn compute_shaped_nucleus(
        &self,
        raw_logits: &[f32],
        banned: &[u32],
        avoid_hyphen: bool,
    ) -> Option<ShapedNucleus> {
        let lim = raw_logits.len().min(self.occ.len());
        if lim <= 1 {
            return None;
        }
        let dry_pens = self.collect_dry_penalties();
        let block_colon_spam = self.recent_colon_count() >= 2;
        let line_open_block = self.collect_repeated_line_openers();

        let mut raw_best_id = 0usize;
        let mut raw_best_lv = f32::NEG_INFINITY;
        let mut top: Vec<(f32, usize)> = Vec::with_capacity(TOP_CAND_K);
        let mut floor_v = f32::NEG_INFINITY;
        let mut floor_i = 0usize;
        let can_prunes_nonneg = self.cfg.alpha_presence >= 0.0
            && self.cfg.alpha_frequency >= 0.0
            && self.cfg.dry_multiplier >= 0.0;

        for (tid, &raw) in raw_logits.iter().enumerate().take(lim).skip(1) {
            if !raw.is_finite() {
                continue;
            }
            if raw > raw_best_lv {
                raw_best_lv = raw;
                raw_best_id = tid;
            }
            if can_prunes_nonneg && top.len() == TOP_CAND_K && raw <= floor_v {
                continue;
            }
            if banned.contains(&(tid as u32)) {
                continue;
            }
            let mut adj = raw;
            let oc = self.occ[tid];
            if oc > 0.01 {
                adj -= self.pen_scale[tid]
                    * (self.cfg.alpha_presence + self.cfg.alpha_frequency * oc);
            }
            if avoid_hyphen && self.has_hyphen[tid] {
                adj -= 4.0;
            }
            if block_colon_spam && self.ends_with_colon[tid] {
                adj -= 2.5;
            }
            if !line_open_block.is_empty() && line_open_block.contains(&(tid as u32)) {
                adj -= 2.5;
            }
            if !dry_pens.is_empty() {
                if let Some(&(_, dp)) = dry_pens.iter().find(|(t, _)| *t == tid) {
                    adj -= dp;
                }
            }
            if top.len() < TOP_CAND_K {
                let idx = top.len();
                top.push((adj, tid));
                if adj < floor_v || idx == 0 {
                    floor_v = adj;
                    floor_i = idx;
                }
            } else if adj > floor_v {
                top[floor_i] = (adj, tid);
                let mut nv = f32::INFINITY;
                let mut ni = 0usize;
                for (i, &(v, _)) in top.iter().enumerate() {
                    if v < nv {
                        nv = v;
                        ni = i;
                    }
                }
                floor_v = nv;
                floor_i = ni;
            }
        }
        let dry_hit = dry_pens.iter().any(|(t, _)| *t == raw_best_id);
        if top.is_empty() {
            return None;
        }
        top.sort_by(|a, b| b.0.total_cmp(&a.0));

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

        let (eff_temp, eff_min_p, eff_top_p) = if self.cfg.base_temp <= 0.05 {
            (0.0, self.cfg.min_p, self.cfg.top_p)
        } else if entropy < 0.70 {
            ((self.cfg.base_temp * 0.70).max(0.30), self.cfg.min_p, self.cfg.top_p)
        } else if entropy > 2.20 {
            (
                self.cfg.base_temp,
                (self.cfg.min_p * 1.40).min(0.14),
                (self.cfg.top_p - 0.06).max(0.75),
            )
        } else {
            (self.cfg.base_temp, self.cfg.min_p, self.cfg.top_p)
        };

        let kept = if eff_temp <= 0.05 {
            vec![(top[0].1, 1.0_f32)]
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
            let mut out_kept: Vec<(usize, f32)> = Vec::with_capacity(t_weights.len());
            let mut cum = 0.0_f32;
            for (idx, (tid, p)) in t_weights.into_iter().enumerate() {
                if idx > 0 && p < min_thresh {
                    break;
                }
                out_kept.push((tid, p));
                cum += p;
                if cum >= eff_top_p.clamp(0.2, 1.0) {
                    break;
                }
            }
            out_kept
        };
        Some(ShapedNucleus {
            raw_best_lv,
            top,
            kept,
            dry_hit,
            eff_temp,
        })
    }

    /// Samples up to `k` distinct tokens from the shaped nucleus without replacement using
    /// i.i.d. Gumbel-Top-K perturbations from `stream` (maximizing Best-of-N branch diversity).
    pub fn sample_gumbel_top_k(
        &self,
        raw_logits: &[f32],
        banned: &[u32],
        avoid_hyphen: bool,
        k: usize,
        stream: &mut DeepEntropyStream,
    ) -> Vec<(u32, f32)> {
        if k == 0 {
            return Vec::new();
        }
        let Some(nuc) = self.compute_shaped_nucleus(raw_logits, banned, avoid_hyphen) else {
            return Vec::new();
        };
        let kept = nuc.kept;
        if kept.is_empty() {
            return Vec::new();
        }
        let mut perturbed: Vec<(f64, u32, f32)> = Vec::with_capacity(kept.len());
        let kept_sum: f32 = kept.iter().map(|x| x.1).sum();
        let inv_s = 1.0 / kept_sum.max(1e-8);
        for &(tid, raw_p) in &kept {
            let p = (raw_p * inv_s).clamp(1e-9, 1.0);
            let u = stream.next_f64_open().clamp(1e-12, 1.0 - 1e-12);
            let gumbel = -(-u.ln()).ln();
            perturbed.push(((p as f64).ln() + gumbel, tid as u32, p));
        }
        perturbed.sort_by(|a, b| b.0.total_cmp(&a.0));
        perturbed
            .into_iter()
            .take(k.min(kept.len()))
            .map(|(_, tid, p)| (tid, p))
            .collect()
    }

    /// Samples the next token ID from full exact raw logits and updates state & telemetry.
    pub fn sample_next(
        &mut self,
        raw_logits: &[f32],
        banned: &[u32],
        avoid_hyphen: bool,
        step_seed: u64,
    ) -> u32 {
        let Some(ShapedNucleus {
            raw_best_lv,
            top,
            kept,
            dry_hit,
            eff_temp,
        }) = self.compute_shaped_nucleus(raw_logits, banned, avoid_hyphen)
        else {
            return 0;
        };
        if dry_hit {
            self.dry_hits = self.dry_hits.saturating_add(1);
        }

        let chosen = if eff_temp <= 0.05 || kept.len() == 1 {
            kept[0].0
        } else {
            let kept_sum: f32 = kept.iter().map(|x| x.1).sum();
            let u01 = match self.entropy_stream.as_mut() {
                Some(s) => s.next_f64_unit() as f32,
                None => sampler_rand01(step_seed),
            };
            let r = u01 * kept_sum.max(1e-8);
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

        // Exponentially decay sparse active occurrence table & record chosen token.
        let dec = self.cfg.penalty_decay.clamp(0.90, 0.9999);
        {
            let occ = &mut self.occ;
            self.active_occ.retain(|&idx| {
                occ[idx] *= dec;
                if occ[idx] <= 0.001 {
                    occ[idx] = 0.0;
                    false
                } else {
                    true
                }
            });
        }
        if chosen > 0 && chosen < self.occ.len() {
            if self.occ[chosen] == 0.0 {
                self.active_occ.push(chosen);
            }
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
            b":".to_vec(),
            b"Simple:".to_vec(),
        ]
    }

    #[test]
    fn scaled_glue_penalties_and_full_colon_newline_penalties_work() {
        let vocab = mk_vocab();
        let mut s = Rwkv7CoherentSampler::new(
            &vocab,
            CoherentSamplerConfig { base_temp: 0.0, ..Default::default() },
        );
        assert!((s.pen_scale[1] - 0.30).abs() < 1e-4, "glue word gets light 0.30x scale");
        assert!((s.pen_scale[2] - 0.30).abs() < 1e-4, "period gets light 0.30x scale");
        assert!((s.pen_scale[3] - 1.0).abs() < 1e-4, "newline must get full 1.0x penalty");
        assert!((s.pen_scale[10] - 1.0).abs() < 1e-4, "colon must get full 1.0x penalty");
        assert!((s.pen_scale[11] - 1.0).abs() < 1e-4, "word: must get full 1.0x penalty");
        assert!(s.ends_with_colon[10] && s.ends_with_colon[11]);

        // Seed token 4 (" optical") then 110 unrelated tokens — occurrence must persist past 64!
        let mut prior = vec![4u32];
        prior.extend(std::iter::repeat(1u32).take(110));
        s.seed_generated_history(&prior);
        assert!(s.occ[4] > 0.50, "expected long-range penalty persistence > 0.50, got {}", s.occ[4]);
        assert!(s.occ[1] > 0.0, "glue token ' the' tracks occ at light 0.30x scale to break loops");
    }

    #[test]
    fn seed_prompt_tail_preserves_topic_words_and_blocks_verbatim_echo() {
        let vocab = mk_vocab();
        let mut s = Rwkv7CoherentSampler::new(
            &vocab,
            CoherentSamplerConfig {
                base_temp: 0.0,
                alpha_presence: 0.0,
                alpha_frequency: 0.0,
                ..Default::default()
            },
        );
        // Prompt contains [4, 5, 6, 7, 8] (" optical flow estimates motion vectors").
        s.seed_prompt_tail(&[4, 5, 6, 7, 8]);
        assert_eq!(s.occ[4], 0.0, "topic words must not be pre-penalized in occ");

        // Repeating 4 tokens from prompt should strongly block the 5th echoed token (8).
        s.seed_generated_history(&[4, 5, 6, 7]);
        let mut logits = vec![-5.0_f32; vocab.len()];
        logits[8] = 3.0; // verbatim echo token
        logits[1] = 2.0; // alternative natural continuation
        let pick = s.sample_next(&logits, &[], true, 77);
        assert_eq!(pick, 1, "4+-token verbatim prompt echo must be blocked");
        assert_eq!(s.stats().dry_hits, 1);
    }

    #[test]
    fn colon_spam_guard_suppresses_repeated_colon_tokens() {
        let vocab = mk_vocab();
        let mut s = Rwkv7CoherentSampler::new(
            &vocab,
            CoherentSamplerConfig {
                base_temp: 0.0,
                alpha_presence: 0.0,
                alpha_frequency: 0.0,
                dry_multiplier: 0.0,
                ..Default::default()
            },
        );
        s.seed_generated_history(&[11, 3, 10, 4]); // 2 colon tokens in last 8
        let mut logits = vec![-5.0_f32; vocab.len()];
        logits[10] = 3.0; // ":"
        logits[7] = 1.5;  // " motion"
        let pick = s.sample_next(&logits, &[], true, 12);
        assert_eq!(pick, 7, "colon-spam guard must suppress repeated ':' tokens");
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

    #[test]
    fn line_start_guard_suppresses_repeated_line_openers() {
        let vocab = mk_vocab();
        let mut s = Rwkv7CoherentSampler::new(
            &vocab,
            CoherentSamplerConfig {
                base_temp: 0.0,
                alpha_presence: 0.0,
                alpha_frequency: 0.0,
                dry_multiplier: 0.0,
                ..Default::default()
            },
        );
        // Two recent lines opened with token 4 (" optical"), now right after newline token 3.
        s.seed_generated_history(&[3, 4, 5, 3, 4, 6, 3]);
        let mut logits = vec![-5.0_f32; vocab.len()];
        logits[4] = 3.0; // repeated line opener
        logits[7] = 1.5; // fresh opener
        let pick = s.sample_next(&logits, &[], true, 55);
        assert_eq!(pick, 7, "line-start guard must suppress repeated line opener token 4");
    }

    #[test]
    fn zero_temp_is_strictly_greedy() {
        let vocab = mk_vocab();
        let mut s = Rwkv7CoherentSampler::new(
            &vocab,
            CoherentSamplerConfig {
                base_temp: 0.0,
                alpha_presence: 0.0,
                alpha_frequency: 0.0,
                dry_multiplier: 0.0,
                ..Default::default()
            },
        );
        let mut logits = vec![-2.0_f32; vocab.len()];
        logits[7] = 5.0;
        logits[6] = 4.9;
        for seed in 0..8 {
            assert_eq!(s.sample_next(&logits, &[], true, seed), 7);
        }
    }

    #[test]
    fn entropy_stream_replay_is_bit_exact() {
        let vocab = mk_vocab();
        let cfg = CoherentSamplerConfig {
            base_temp: 0.85,
            min_p: 0.01,
            top_p: 0.99,
            alpha_presence: 0.1,
            alpha_frequency: 0.1,
            dry_multiplier: 0.0,
            ..Default::default()
        };
        let mut logits = vec![0.0_f32; vocab.len()];
        for (i, slot) in logits.iter_mut().enumerate().skip(1) {
            *slot = 1.0 + (i as f32) * 0.1;
        }
        let s_master = DeepEntropyStream::from_seed_bytes([0xAB; 32], "rwkv7_replay_t", false);
        let seed_hex = s_master.receipt().seed_hex.clone();
        let mut s1 = Rwkv7CoherentSampler::new(&vocab, cfg).with_entropy_stream(s_master);
        let mut s2 = Rwkv7CoherentSampler::new(&vocab, cfg)
            .with_entropy_stream(DeepEntropyStream::from_seed_hex(&seed_hex, "rwkv7_replay_t").unwrap());

        let seq1: Vec<u32> = (0..12).map(|i| s1.sample_next(&logits, &[0], false, i)).collect();
        let seq2: Vec<u32> = (0..12).map(|i| s2.sample_next(&logits, &[0], false, i + 99)).collect();
        assert_eq!(seq1, seq2);
        assert!(s1.entropy_receipt().is_some());
    }

    #[test]
    fn gumbel_top_k_returns_distinct_valid_tokens() {
        let vocab = mk_vocab();
        let cfg = CoherentSamplerConfig {
            base_temp: 0.90,
            min_p: 0.01,
            top_p: 0.99,
            alpha_presence: 0.0,
            alpha_frequency: 0.0,
            dry_multiplier: 0.0,
            ..Default::default()
        };
        let s = Rwkv7CoherentSampler::new(&vocab, cfg);
        let mut logits = vec![0.5_f32; vocab.len()];
        logits[4] = 2.4;
        logits[5] = 2.2;
        logits[6] = 2.0;
        logits[7] = 1.9;
        let mut stream = DeepEntropyStream::from_seed_bytes([0xCD; 32], "gumbel_t", false);
        let picks = s.sample_gumbel_top_k(&logits, &[0, 4], false, 3, &mut stream);
        assert_eq!(picks.len(), 3);
        let mut ids: Vec<u32> = picks.iter().map(|&(id, _)| id).collect();
        assert!(!ids.contains(&0));
        assert!(!ids.contains(&4));
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 3, "Gumbel-Top-K must return strictly distinct token IDs");
    }
}
