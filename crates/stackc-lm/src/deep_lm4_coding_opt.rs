//! Coding-Support Optimization Co-Processor for the `4+4 x 256 MiB` LM4 System.
//!
//! Provides (`fan_out = 5`, `cycles = 0`, pure Rust `std` + `altbt_swar` + `ecstatica_engine`):
//! 1. Code-aware 64D feature enrichment (`lm4c_enrich_code_features_64`): Rust/`.sc` syntax,
//!    compiler diagnostic codes (`E0NNN`), brace/paren balance, diff markers, JSON tokens, `sc_top_runs` ops.
//! 2. Cache-aligned 4096-slot flat open-addressed table (`FlatSlotTable`) with Fisher+LRU eviction.
//! 3. Adaptive decoupled AdamW + cosine LR + merge-rejection backoff schedule.
//! 4. 4-bank coding-support specialization (`CodingMode`, `CodingSupportAdvice`) and `< 15 us`
//!    RWKV-7 co-processor advising RAG boost terms, speculative draft seeds, and `B=4` reranking.
//! 5. Deterministic workspace coding training batch builder (`lm4c_build_coding_training_batch`).

use std::fs;
use std::path::Path;

use stackc::altbt_swar::{baltrit64_text_signature, BalTrit64};
use stackc::deep_io::splitmix64;
use crate::deep_lm_corpus::{classify_semantic_subclass, TrainingSample};
use stackc::ecstatica_engine::simd_dot_f32;
use stackc::hyperfocal::hf_asinh_fast_f32;

pub const LM4C_STATE_DIM: usize = 64;
pub const LM4C_SLOT_DIM: usize = 256;
pub const LM4C_OUT_CLASSES: usize = 16;
pub const LM4C_MAX_HOT_SLOTS: usize = 4096;
const LM4C_FLAT_CAP: usize = 8192; // load factor <= 0.5
const LM4C_FLAT_MASK: usize = LM4C_FLAT_CAP - 1;
const LM4C_EMPTY_KEY: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum CodingMode {
    RustCoder = 0,
    ScPlanner = 1,
    BugDebugger = 2,
    JsonToolCaller = 3,
}

impl CodingMode {
    pub const ALL: [CodingMode; 4] = [
        CodingMode::RustCoder,
        CodingMode::ScPlanner,
        CodingMode::BugDebugger,
        CodingMode::JsonToolCaller,
    ];

    pub fn mode_label(self) -> &'static str {
        match self {
            CodingMode::RustCoder => "RUST_CODER",
            CodingMode::ScPlanner => "SC_PLANNER",
            CodingMode::BugDebugger => "BUG_DEBUGGER",
            CodingMode::JsonToolCaller => "JSON_TOOL",
        }
    }

    pub fn from_idx(idx: usize) -> Self {
        match idx % 4 {
            0 => CodingMode::RustCoder,
            1 => CodingMode::ScPlanner,
            2 => CodingMode::BugDebugger,
            _ => CodingMode::JsonToolCaller,
        }
    }

    pub fn system_prompt_prefix(self) -> &'static str {
        match self {
            CodingMode::RustCoder => "[MODE:RUST_CODER] Emit clean, warning-free, zero-unwrap Rust code with balanced braces.",
            CodingMode::ScPlanner => "[MODE:SC_PLANNER] Emit valid sc_top_runs batch ops (U:/Y:/A:/Z:/Q:/O: joined by ;;) or verified .sc code.",
            CodingMode::BugDebugger => "[MODE:BUG_DEBUGGER] Diagnose the root cause precisely and output a minimal verified fix or diff hunk.",
            CodingMode::JsonToolCaller => "[MODE:JSON_TOOL] Emit strictly valid RFC-8259 JSON matching the requested keys with zero prose.",
        }
    }

    /// Rich compact multi-shot verified turns baked into each mode's O(1) initial WKV7 state.
    pub fn state_tuning_primer(self) -> &'static str {
        match self {
            CodingMode::RustCoder => concat!(
                "User: Write a zero-unwrap Rust function pub fn sum_two_i32(a: i32, b: i32) -> i32.\n",
                "Assistant:\npub fn sum_two_i32(a: i32, b: i32) -> i32 { a + b }\n\n",
                "User: Write a zero-unwrap Rust function pub fn safe_div(a: i64, b: i64) -> Option<i64>.\n",
                "Assistant:\npub fn safe_div(a: i64, b: i64) -> Option<i64> { if b == 0 { None } else { Some(a / b) } }\n\n",
                "User: Write a zero-unwrap Rust function pub fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32.\n",
                "Assistant:\npub fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 { x.clamp(lo, hi) }"
            ),
            CodingMode::ScPlanner => concat!(
                "User: Emit read-only sc_top_runs ops for arch and deep status.\n\n",
                "Assistant:\nU:arch(status);; U:deep(status)\n\n",
                "User: Emit read-only sc_top_runs ops for hardware audit and ecstatica profile.\n\n",
                "Assistant:\nU:hw(audit);; Y:ecstatica(models_profile)"
            ),
            CodingMode::BugDebugger => concat!(
                "User: Emit a unified diff hunk replacing .unwrap() with .ok()? on parse.\n",
                "Assistant:\n@@ -1,2 +1,2 @@\n- let n = s.parse::<u32>().unwrap();\n+ let n = s.parse::<u32>().ok()?;\n\n",
                "User: Emit a unified diff hunk replacing .unwrap() on map lookup.\n",
                "Assistant:\n@@ -1,2 +1,2 @@\n- let v = map.get(k).unwrap();\n+ let v = map.get(k).ok_or(\"missing\")?;"
            ),
            CodingMode::JsonToolCaller => concat!(
                "User: Output ONLY strict JSON with keys ops and rationale.\n",
                "Assistant:\n{\"ops\":[\"U:arch(scan)\",\"U:deep(bug_hunt)\"],\"rationale\":\"verify dag and bugs\"}\n\n",
                "User: Output ONLY strict JSON with keys status and ok.\n",
                "Assistant:\n{\"status\":\"ok\",\"ok\":true}"
            ),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CodingSupportAdvice {
    pub mode: CodingMode,
    pub rag_boost_terms: String,
    pub draft_seed_tokens: Vec<String>,
    pub bank_confidences: [f32; 4],
    pub bank_logits: [[f32; LM4C_OUT_CLASSES]; 4],
    pub latency_us: f64,
    pub recommended_sc_op: &'static str,
}

#[derive(Clone, Debug)]
pub struct AdaptiveMergePlan {
    pub lr: f32,
    pub alphas: [f32; 6],
    pub fracs: [f32; 4],
    pub anchor_replay_count: usize,
    pub reanchor_lerp: f32,
    pub basin_hop_enabled: bool,
}

#[inline]
pub fn lm4c_bank_coding_role(role_idx: usize) -> &'static str {
    match role_idx % 4 {
        0 => "CodeStructure_AST_RAG_Nav",
        1 => "RWKV7_State_SpecDraft_Ctrl",
        2 => "Compiler_Verifier_ScTopRuns_Oracle",
        _ => "Distill_Curriculum_HardMiner",
    }
}

#[inline]
fn lm4c_fnv_hash(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= b.to_ascii_lowercase() as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Enriches a 64D LM4 feature vector with code-aware syntax, compiler error codes,
/// nesting balance, diff markers, JSON tokens, `sc_top_runs` ops, and `BalTrit64` hashes.
pub fn lm4c_enrich_code_features_64(text: &str, domain_id: usize, feat: &mut [f32; LM4C_STATE_DIM]) {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return;
    }
    let n = bytes.len().min(4096);
    let mut brace_bal = 0i32;
    let mut paren_bal = 0i32;
    let mut brack_bal = 0i32;
    let mut max_depth = 0i32;
    let mut lines = 1usize;
    let mut indent_chars = 0usize;
    let mut at_line_start = true;
    let mut json_hits = 0u32;
    let mut diff_hits = 0u32;
    let mut op_hits = 0u32;
    let mut err_hits = 0u32;

    for (i, &b) in bytes[..n].iter().enumerate() {
        match b {
            b'{' => {
                brace_bal += 1;
                max_depth = max_depth.max(brace_bal + paren_bal);
                if i + 1 < n && bytes[i + 1] == b'"' {
                    json_hits = json_hits.saturating_add(1);
                }
            }
            b'}' => brace_bal -= 1,
            b'(' => {
                paren_bal += 1;
                max_depth = max_depth.max(brace_bal + paren_bal);
            }
            b')' => paren_bal -= 1,
            b'[' => brack_bal += 1,
            b']' => brack_bal -= 1,
            b'\n' => {
                lines += 1;
                at_line_start = true;
            }
            b' ' | b'\t' if at_line_start => indent_chars += 1,
            b':' => {
                if i > 0 && bytes[i - 1] == b'"' {
                    json_hits = json_hits.saturating_add(1);
                } else if i > 0 && matches!(bytes[i - 1], b'U' | b'Y' | b'A' | b'Z' | b'Q' | b'O') {
                    op_hits = op_hits.saturating_add(1);
                }
            }
            b';' if i + 1 < n && bytes[i + 1] == b';' => op_hits = op_hits.saturating_add(1),
            b'E' if i + 4 < n
                && bytes[i + 1] == b'0'
                && bytes[i + 2].is_ascii_digit()
                && bytes[i + 3].is_ascii_digit()
                && bytes[i + 4].is_ascii_digit() =>
            {
                err_hits = err_hits.saturating_add(2);
            }
            b'+' | b'-' if at_line_start => {
                if i + 1 < n && (bytes[i + 1] == b' ' || bytes[i + 1] == b) {
                    diff_hits = diff_hits.saturating_add(1);
                }
                at_line_start = false;
            }
            b'@' if at_line_start && i + 1 < n && bytes[i + 1] == b'@' => {
                diff_hits = diff_hits.saturating_add(2);
                at_line_start = false;
            }
            _ => at_line_start = false,
        }
    }

    let low = text.to_ascii_lowercase();
    const RUST_KWS: [&str; 18] = [
        "fn ", "impl ", "pub ", "struct ", "enum ", "match ", "result<", "option<",
        "unsafe ", "mut ", "let ", "for ", "while ", "return", "mod ", "use ", "trait ", "async ",
    ];
    let mut rust_score = 0.0_f32;
    for kw in RUST_KWS {
        if low.contains(kw) {
            rust_score += 0.35;
            let h = lm4c_fnv_hash(kw.as_bytes());
            feat[(h as usize) & 31] += if ((h >> 8) & 1) == 0 { 0.45 } else { -0.45 };
        }
    }
    const SC_KWS: [&str; 6] = ["stackc", ".sc", "proc ", "var ", "verify", "vm "];
    let mut sc_score = 0.0_f32;
    for kw in SC_KWS {
        if low.contains(kw) {
            sc_score += 0.45;
        }
    }
    const ERR_KWS: [&str; 6] = ["error[", "warning:", "panicked", "mismatch", "borrow", "unwrap"];
    for kw in ERR_KWS {
        if low.contains(kw) {
            err_hits = err_hits.saturating_add(1);
        }
    }
    const HTML_KWS: [&str; 8] = [
        "<!doctype", "<script", "<style", "<canvas", "function ", "const ",
        "addeventlistener", "document.getelementbyid",
    ];
    let mut html_score = 0.0_f32;
    for kw in HTML_KWS {
        if low.contains(kw) {
            html_score += 0.35;
        }
    }
    const SYS_KWS: [&str; 10] = [
        "binary_search", "dijkstra", "dynamic programming", "lifetime", "trait ",
        "async ", "mutex", "atomic", "simd", "ptx",
    ];
    for kw in SYS_KWS {
        if low.contains(kw) {
            rust_score += 0.22;
        }
    }

    let inv_n = 1.0 / (n as f32).max(1.0);
    // Dedicated structural channels (48..64) keep base domain features clean while boosting code signals.
    feat[48] += hf_asinh_fast_f32(rust_score).clamp(-2.0, 2.0);
    feat[49] += hf_asinh_fast_f32(sc_score + (op_hits as f32) * 0.4).clamp(-2.0, 2.0);
    feat[50] += hf_asinh_fast_f32(err_hits as f32 * 0.7).clamp(-2.0, 2.0);
    feat[51] += hf_asinh_fast_f32(json_hits as f32 * 0.65 + html_score * 0.5).clamp(-2.0, 2.0);
    feat[52] += hf_asinh_fast_f32(diff_hits as f32 * 0.6).clamp(-2.0, 2.0);
    feat[53] += hf_asinh_fast_f32(max_depth as f32 * 0.45).clamp(-2.0, 2.0);
    feat[54] += ((brace_bal.abs() + paren_bal.abs() + brack_bal.abs()) as f32 * 0.35).clamp(0.0, 2.0);
    feat[55] += ((indent_chars as f32) * inv_n * 6.0).clamp(0.0, 2.0);
    feat[56] += ((lines as f32).ln_1p() * 0.4).clamp(0.0, 2.0);
    feat[57] += ((domain_id as f32) * 0.25).clamp(0.0, 1.0);

    // Fold BalTrit64 identifier signature into channels 58..64 (deterministic POPCNT summary).
    let sig: BalTrit64 = baltrit64_text_signature(text);
    for lane in 0..6usize {
        let shift = lane * 10;
        let p_bits = ((sig.pos >> shift) & 0x3FF).count_ones() as f32;
        let n_bits = ((sig.neg >> shift) & 0x3FF).count_ones() as f32;
        feat[58 + lane] += ((p_bits - n_bits) * 0.14).clamp(-1.5, 1.5);
    }
}

#[derive(Clone, Debug)]
struct FlatSlotBucket {
    key: u32,
    fisher: f32,
    touches: u32,
    last_tick: u64,
    weights: [f32; LM4C_SLOT_DIM],
}

impl Default for FlatSlotBucket {
    fn default() -> Self {
        Self {
            key: LM4C_EMPTY_KEY,
            fisher: 0.0,
            touches: 0,
            last_tick: 0,
            weights: [0.0_f32; LM4C_SLOT_DIM],
        }
    }
}

/// Cache-aligned flat open-addressed table for up to 4096 hot LM4 slots (load factor <= 0.5).
#[repr(align(64))]
#[derive(Clone, Debug)]
pub struct FlatSlotTable {
    buckets: Vec<FlatSlotBucket>,
    len: usize,
    tick: u64,
}

impl Default for FlatSlotTable {
    fn default() -> Self {
        Self::new()
    }
}

impl FlatSlotTable {
    pub fn new() -> Self {
        Self {
            buckets: vec![FlatSlotBucket::default(); LM4C_FLAT_CAP],
            len: 0,
            tick: 1,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn probe_home(key: u32) -> usize {
        ((key.wrapping_mul(0x9E37_79B9)) as usize) & LM4C_FLAT_MASK
    }

    #[inline]
    fn retention_score(b: &FlatSlotBucket, cur_tick: u64) -> f32 {
        let age = cur_tick.saturating_sub(b.last_tick) as f32;
        let recency = 0.998_f32.powf(age.min(2000.0));
        b.fisher * recency + 0.05 * (1.0 + b.touches as f32).ln()
    }

    #[inline]
    pub fn get(&self, key: u32) -> Option<&[f32; LM4C_SLOT_DIM]> {
        if key == LM4C_EMPTY_KEY {
            return None;
        }
        let mut idx = Self::probe_home(key);
        for _ in 0..LM4C_FLAT_CAP {
            let b = &self.buckets[idx];
            if b.key == key {
                return Some(&b.weights);
            }
            if b.key == LM4C_EMPTY_KEY {
                return None;
            }
            idx = (idx + 1) & LM4C_FLAT_MASK;
        }
        None
    }

    pub fn insert_or_evict_fisher_lru(
        &mut self,
        key: u32,
        weights: [f32; LM4C_SLOT_DIM],
        fisher: f32,
        touches: u32,
    ) {
        if key == LM4C_EMPTY_KEY {
            return;
        }
        self.tick = self.tick.wrapping_add(1);
        let cur_tick = self.tick;
        let mut idx = Self::probe_home(key);
        let mut first_empty: Option<usize> = None;
        for _ in 0..LM4C_FLAT_CAP {
            let b = &mut self.buckets[idx];
            if b.key == key {
                b.weights = weights;
                b.fisher = fisher.max(1e-5);
                b.touches = touches;
                b.last_tick = cur_tick;
                return;
            }
            if b.key == LM4C_EMPTY_KEY {
                first_empty = Some(idx);
                break;
            }
            idx = (idx + 1) & LM4C_FLAT_MASK;
        }

        if self.len >= LM4C_MAX_HOT_SLOTS {
            let mut ev_idx = 0usize;
            let mut ev_score = f32::INFINITY;
            for (i, b) in self.buckets.iter().enumerate() {
                if b.key != LM4C_EMPTY_KEY {
                    let sc = Self::retention_score(b, cur_tick);
                    if sc < ev_score {
                        ev_score = sc;
                        ev_idx = i;
                    }
                }
            }
            self.buckets[ev_idx] = FlatSlotBucket::default();
            self.len = self.len.saturating_sub(1);
            // Compact the probe cluster starting immediately after ev_idx.
            let mut hole = ev_idx;
            let mut cur = (ev_idx + 1) & LM4C_FLAT_MASK;
            for _ in 0..LM4C_FLAT_CAP {
                if self.buckets[cur].key == LM4C_EMPTY_KEY {
                    break;
                }
                let home = Self::probe_home(self.buckets[cur].key);
                let wraps = if hole <= cur {
                    home <= hole || home > cur
                } else {
                    home <= hole && home > cur
                };
                if wraps {
                    let moved = self.buckets[cur].clone();
                    self.buckets[hole] = moved;
                    self.buckets[cur] = FlatSlotBucket::default();
                    hole = cur;
                }
                cur = (cur + 1) & LM4C_FLAT_MASK;
            }
            first_empty = None;
        }

        let target = if let Some(slot) = first_empty {
            slot
        } else {
            let mut pos = Self::probe_home(key);
            while self.buckets[pos].key != LM4C_EMPTY_KEY {
                pos = (pos + 1) & LM4C_FLAT_MASK;
            }
            pos
        };
        self.buckets[target] = FlatSlotBucket {
            key,
            fisher: fisher.max(1e-5),
            touches,
            last_tick: cur_tick,
            weights,
        };
        self.len += 1;
    }

    pub fn from_slot_pairs(pairs: &[(u32, [f32; LM4C_SLOT_DIM], f32, u32)]) -> Self {
        let mut tbl = Self::new();
        for &(k, w, f, t) in pairs {
            tbl.insert_or_evict_fisher_lru(k, w, f, t);
        }
        tbl
    }

    pub fn to_slot_pairs(&self) -> Vec<(u32, [f32; LM4C_SLOT_DIM], f32, u32)> {
        let mut out = Vec::with_capacity(self.len);
        for b in &self.buckets {
            if b.key != LM4C_EMPTY_KEY {
                out.push((b.key, b.weights, b.fisher, b.touches));
            }
        }
        out
    }
}

/// Cosine-annealed LR with warmup and merge-rejection-aware trust-region backoff.
pub fn lm4c_adaptive_lr(merge_gen: usize, recent_accept_rate: f32, consec_rejects: u16) -> f32 {
    let phase = ((merge_gen % 96) as f32) / 96.0;
    let warmup = if merge_gen < 4 {
        (merge_gen as f32 + 1.0) * 0.25
    } else {
        1.0
    };
    let cos_w = 0.5 * (1.0 + (std::f32::consts::PI * phase).cos());
    let base = (0.012 + 0.056 * cos_w) * warmup;
    let rej_scale = 0.80_f32.powi((consec_rejects.min(8)) as i32);
    let acc_boost = if recent_accept_rate >= 0.45 {
        1.10
    } else if recent_accept_rate < 0.15 {
        0.65
    } else if recent_accept_rate < 0.25 {
        0.82
    } else {
        1.0
    };
    (base * rej_scale * acc_boost).clamp(0.0025, 0.080)
}

/// Computes an adaptive trust-region merge grid + anchor replay + shadow re-anchor lerp.
pub fn lm4c_adaptive_merge_grid(
    alpha_bias: f32,
    sparsity_bias: f32,
    consec_rejects: u16,
) -> AdaptiveMergePlan {
    let backoff = (consec_rejects.min(10) as f32) * 0.07;
    let eff_a = (alpha_bias * (1.0 - backoff * 0.78)).clamp(0.04, 0.80);
    let eff_s = (sparsity_bias * (1.0 - backoff * 0.35)).clamp(0.18, 0.95);
    let alphas = [
        0.006_f32,
        0.018_f32,
        0.045_f32,
        (eff_a * 0.42).clamp(0.06, 0.42),
        (eff_a * 0.78).clamp(0.10, 0.70),
        eff_a.clamp(0.12, 0.85),
    ];
    let fracs = [
        (eff_s * 0.28).clamp(0.08, 0.38),
        (eff_s * 0.55).clamp(0.16, 0.70),
        eff_s.clamp(0.25, 1.0),
        (eff_s * 1.25).clamp(0.40, 1.0),
    ];
    let anchor_replay_count = match consec_rejects {
        0..=1 => 2,
        2..=4 => 3,
        _ => 4,
    };
    let reanchor_lerp = (0.14 + (consec_rejects.min(8) as f32) * 0.05).clamp(0.14, 0.55);
    let basin_hop_enabled = consec_rejects >= 10 && (consec_rejects % 6 == 0);
    let lr = lm4c_adaptive_lr(0, 0.25, consec_rejects);
    AdaptiveMergePlan {
        lr,
        alphas,
        fracs,
        anchor_replay_count,
        reanchor_lerp,
        basin_hop_enabled,
    }
}

/// Decoupled AdamW-style clipped readout update for a single online training sample.
pub fn lm4c_decoupled_adamw_readout_step(
    readout: &mut [[f32; LM4C_STATE_DIM]; LM4C_OUT_CLASSES],
    hidden: &[f32; LM4C_STATE_DIM],
    probs: &[f32; LM4C_OUT_CLASSES],
    target: usize,
    eff_lr: f32,
    weight_decay: f32,
    h_grad: &mut [f32; LM4C_STATE_DIM],
) {
    let wd_mul = (1.0 - eff_lr * weight_decay.clamp(0.0, 0.05)).clamp(0.990, 1.0);
    let tgt = target % LM4C_OUT_CLASSES;
    for (c, row) in readout.iter_mut().enumerate() {
        let err = (if c == tgt { 1.0 - probs[c] } else { -probs[c] }).clamp(-1.0, 1.0);
        for j in 0..LM4C_STATE_DIM {
            let g = (err * hidden[j]).clamp(-1.5, 1.5);
            h_grad[j] += row[j] * err;
            let decoupled = row[j] * wd_mul;
            row[j] = (decoupled + eff_lr * g).clamp(-6.0, 6.0);
        }
    }
    let g_norm = simd_dot_f32(h_grad, h_grad).sqrt();
    if g_norm > 4.0 {
        let s = 4.0 / g_norm;
        for v in h_grad.iter_mut() {
            *v *= s;
        }
    }
}

/// Infers `CodingMode`, RAG boost keywords, and RWKV-7 speculative draft seeds in `< 2 us`.
pub fn lm4c_advise_coding_support(
    prompt: &str,
    bank_logits: &[[f32; LM4C_OUT_CLASSES]; 4],
    bank_confs: [f32; 4],
    latency_us: f64,
) -> CodingSupportAdvice {
    let low = prompt.to_ascii_lowercase();
    let mode = if low.contains("[mode:rust_coder]") {
        CodingMode::RustCoder
    } else if low.contains("[mode:sc_planner]") {
        CodingMode::ScPlanner
    } else if low.contains("[mode:bug_debugger]") {
        CodingMode::BugDebugger
    } else if low.contains("[mode:json_tool]") {
        CodingMode::JsonToolCaller
    } else {
        let wants_json = low.contains("json")
            || low.contains("schema")
            || low.contains("{\"")
            || low.contains("tool call");
        let wants_diff = low.contains("diff")
            || low.contains("patch")
            || low.contains("hunk")
            || low.contains("@@ ");
        let wants_bug = low.contains("fix")
            || low.contains("bug")
            || low.contains("error")
            || low.contains("e0")
            || low.contains("panic");
        let has_sc_op = prompt.as_bytes().windows(2).enumerate().any(|(i, w)| {
            matches!(w[0], b'U' | b'Y')
                && w[1] == b':'
                && (i == 0
                    || !prompt.as_bytes()[i - 1].is_ascii_alphanumeric()
                        && prompt.as_bytes()[i - 1] != b'_')
        });
        let wants_sc = has_sc_op
            || low.contains("sc_top_runs")
            || low.contains(".sc")
            || low.contains("stackc")
            || low.contains("batch op")
            || low.contains("@mem(")
            || prompt.contains(";;");
        let wants_rust = low.contains("rust")
            || low.contains("pub fn ")
            || low.contains("impl ")
            || low.contains("-> result<")
            || low.contains("-> option<");

        if wants_json {
            CodingMode::JsonToolCaller
        } else if wants_diff {
            CodingMode::BugDebugger
        } else if wants_sc {
            CodingMode::ScPlanner
        } else if wants_bug {
            CodingMode::BugDebugger
        } else if wants_rust {
            CodingMode::RustCoder
        } else {
            let mut best_bank = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for b in 0..4usize {
                let max_l = bank_logits[b].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sc = max_l * 0.25 + bank_confs[b];
                if sc > best_val {
                    best_val = sc;
                    best_bank = b;
                }
            }
            CodingMode::from_idx(best_bank)
        }
    };

    let (rag_boost_terms, draft_seed_tokens, recommended_sc_op) = match mode {
        CodingMode::RustCoder => (
            "rust fn impl pub struct Result Option zero_unwrap arch_scan".to_string(),
            vec![
                "pub fn ".to_string(),
                " -> Result<".to_string(),
                "let mut ".to_string(),
                "match ".to_string(),
                "return Ok(".to_string(),
            ],
            "U:arch(scan)",
        ),
        CodingMode::ScPlanner => (
            "sc_top_runs stackc batch op U:arch U:deep Y:ecstatica proc var".to_string(),
            vec![
                "U:arch(scan);; ".to_string(),
                "U:deep(bug_hunt);; ".to_string(),
                "Y:ecstatica(models_profile)".to_string(),
                "@mem(4KB);\n@cache(1KB);\n@call(1KB);\nfn main() -> void {".to_string(),
            ],
            "U:deep(status)",
        ),
        CodingMode::BugDebugger => (
            "bug fix compiler error borrow lifetime unwrap diff patch".to_string(),
            vec![
                "@@ -".to_string(),
                "if let Some(".to_string(),
                "else { return ".to_string(),
                "Err(".to_string(),
            ],
            "U:deep(bug_hunt)",
        ),
        CodingMode::JsonToolCaller => (
            "json schema strict valid object keys ops rationale".to_string(),
            vec![
                "{\"ops\":[\"".to_string(),
                "\"rationale\":\"".to_string(),
                "\"status\":\"ok\"".to_string(),
                "]}".to_string(),
            ],
            "U:lm4(status)",
        ),
    };

    CodingSupportAdvice {
        mode,
        rag_boost_terms,
        draft_seed_tokens,
        bank_confidences: bank_confs,
        bank_logits: *bank_logits,
        latency_us,
        recommended_sc_op,
    }
}

/// Deterministic LM4 candidate reranker for RWKV-7 `B=4` Best-of-N coding generation.
pub fn lm4c_score_coding_candidate(
    prompt: &str,
    candidate: &str,
    mode: CodingMode,
    bank_logits: &[[f32; LM4C_OUT_CLASSES]; 4],
) -> f32 {
    let trimmed = candidate.trim();
    if trimmed.is_empty() {
        return -10.0;
    }
    let mut score = 0.0_f32;
    let (mut br, mut pa, mut bk) = (0i32, 0i32, 0i32);
    for b in trimmed.bytes() {
        match b {
            b'{' => br += 1,
            b'}' => br -= 1,
            b'(' => pa += 1,
            b')' => pa -= 1,
            b'[' => bk += 1,
            b']' => bk -= 1,
            _ => {}
        }
    }
    let imbalance = br.abs() + pa.abs() + bk.abs();
    score += if imbalance == 0 { 2.5 } else { -(imbalance as f32) * 1.2 };

    // Anti-repetition check via unique line/token ratio.
    let toks: Vec<&str> = trimmed.split_whitespace().collect();
    if !toks.is_empty() {
        let mut uniq = toks.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let ratio = (uniq.len() as f32) / (toks.len() as f32);
        score += if ratio < 0.35 && toks.len() >= 12 {
            -4.0
        } else {
            ratio * 1.8
        };
    }

    match mode {
        CodingMode::RustCoder | CodingMode::BugDebugger => {
            if trimmed.contains("fn ") || trimmed.contains("if ") || trimmed.contains("@@") {
                score += 1.5;
            }
            if trimmed.contains(".unwrap()") {
                score -= 2.0;
            }
            if trimmed.contains("Result<") || trimmed.contains("Option<") || trimmed.contains("let ") {
                score += 0.8;
            }
        }
        CodingMode::ScPlanner => {
            for pfx in ["U:", "Y:", "A:", "Z:", "Q:", "O:"] {
                if trimmed.contains(pfx) {
                    score += 0.9;
                }
            }
            if trimmed.contains("@mem(") && trimmed.contains("fn main(") {
                score += 1.4;
            }
            if trimmed.contains("clear ") {
                score += 0.5;
            }
        }
        CodingMode::JsonToolCaller => {
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                score += 3.0;
            } else {
                score -= 3.0;
            }
            if trimmed.contains("\":") {
                score += 1.0;
            }
        }
    }

    // Small LM4 bank alignment bonus based on prompt-token overlap (incl. exact digits) & bank max logit.
    let p_low = prompt.to_ascii_lowercase();
    let c_low = trimmed.to_ascii_lowercase();
    if mode == CodingMode::RustCoder {
        let (lb, rb) = (b'\x7b' as char, b'\x7d' as char);
        if let (Some(o), Some(c)) = (c_low.find(lb), c_low.rfind(rb)) {
            if c > o {
                let body = &c_low[o + 1..c];
                if p_low.contains("max") || p_low.contains("greatest") || p_low.contains("largest") {
                    if body.contains(".max(") || body.contains('>') { score += 1.5; } else if body.contains(" - ") { score -= 0.6; }
                }
                if p_low.contains("min") || p_low.contains("smallest") {
                    if body.contains(".min(") || body.contains('<') { score += 1.5; }
                }
                if p_low.contains("clamp") || p_low.contains("bound") {
                    if body.contains(".clamp(") || (body.contains(".max(") && body.contains(".min(")) || (body.contains('<') && body.contains('>')) { score += 1.5; }
                }
                if p_low.contains("sum") || p_low.contains("add") || p_low.contains('+') {
                    if body.contains(".sum(") || body.contains('+') { score += 1.5; }
                }
                if p_low.contains("parse") && body.contains(".parse(") { score += 1.5; }
            }
        }
    }
    let mut overlap = 0usize;
    let mut num_hits = 0usize;
    for w in p_low.split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_') {
        let is_num = !w.is_empty() && w.chars().all(|c| c.is_ascii_digit());
        if (w.len() >= 4 || is_num) && c_low.contains(w) {
            if overlap < 10 {
                overlap += 1;
            }
            if is_num && num_hits < 6 {
                num_hits += 1;
            }
        }
    }
    score += (overlap as f32) * 0.35 + (num_hits as f32) * 0.6;
    let b_idx = mode as usize;
    let max_l = bank_logits[b_idx].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max_l.is_finite() {
        score += (max_l * 0.08).clamp(-0.5, 0.8);
    }
    score
}

/// Builds a wide coding + codebase training batch blending 40 canonical multi-domain anchors,
/// a full rotating scan over `src/*.rs`, `examples/*.sc`, and `DEEP_CALC_CODEBASE_GUIDE.txt`,
/// plus live compressed samples from the 6 GiB `NeuralDb` and 4 GiB `ExtendedMind`.
pub fn lm4c_build_coding_training_batch(
    ws: &Path,
    role_idx: usize,
    cursor: usize,
    count: usize,
) -> Vec<TrainingSample> {
    let n = count.clamp(1, 64);
    let r = role_idx % 4;
    let mut corpus: Vec<(String, usize, f32)> = vec![
        ("pub fn safe_div(a: i64, b: i64) -> Option<i64> { if b == 0 { None } else { Some(a / b) } }".into(), 0, 1.05),
        ("impl Handler { pub fn run(&self) -> Result<(), String> { Ok(()) } }".into(), 1, 1.00),
        ("U:arch(scan);; U:deep(bug_hunt);; Y:ecstatica(models_profile)".into(), 2, 1.05),
        ("U:hw(audit);; U:sweep(tile);; A:audit(all)".into(), 3, 1.00),
        ("error[E0308]: mismatched types expected Result<usize, String> found usize".into(), 4, 1.05),
        ("error[E0502]: cannot borrow state as mutable because it is borrowed as immutable".into(), 5, 1.05),
        ("@@ -12,4 +12,4 @@\n- let v = opt.unwrap();\n+ let v = opt.ok_or(\"missing\")?;".into(), 6, 1.10),
        ("{\"ops\":[\"U:arch(scan)\"],\"rationale\":\"verify dag health\"}".into(), 7, 1.10),
        ("{\"tool\":\"verify_sc\",\"target\":\"examples/hello.sc\",\"strict\":true}".into(), 8, 1.05),
        ("proc main() -> int { var x: int = 21; return x * 2; }".into(), 9, 1.05),
        ("proc sum_to(n: int) -> int { var s: int = 0; var i: int = 1; while i <= n { s = s + i; i = i + 1; } return s; }".into(), 10, 1.05),
        ("Y:hftspline(dyn);; Y:hfvision(audit);; U:deep(proof)".into(), 11, 1.00),
        ("struct FlatTable { key: u32, fisher: f32, touches: u32 }".into(), 12, 0.98),
        ("fn check_json(raw: &str) -> bool { raw.starts_with('{') && raw.ends_with('}') }".into(), 13, 0.98),
        ("U:lm4(train_coding);; U:lm4(distill_rwkv);; U:lm4(takeover_status)".into(), 14, 1.08),
        ("match res { Ok(v) => v, Err(e) => { return Err(e); } }".into(), 15, 1.00),
        // Wide Rust systems, traits, lifetimes, concurrency, SIMD/PTX
        ("pub trait Encoder: Send + Sync { fn encode(&self, x: &[f32]) -> [i8; 64]; }".into(), 0, 1.05),
        ("pub fn longest<'a>(a: &'a str, b: &'a str) -> &'a str { if a.len() >= b.len() { a } else { b } }".into(), 1, 1.05),
        ("pub fn binary_search_i64(xs: &[i64], tgt: i64) -> Option<usize> { let (mut lo, mut hi) = (0usize, xs.len()); while lo < hi { let m = lo + (hi - lo) / 2; if xs[m] < tgt { lo = m + 1; } else if xs[m] > tgt { hi = m; } else { return Some(m); } } None }".into(), 2, 1.08),
        ("pub fn clamp_i64(x: i64, lo: i64, hi: i64) -> i64 { if x < lo { lo } else if x > hi { hi } else { x } }".into(), 3, 1.06),
        ("pub fn parse_port(s: &str) -> Option<u16> { s.trim().parse().ok() }".into(), 4, 1.06),
        ("pub fn sum_slice(xs: &[i64]) -> i64 { xs.iter().copied().sum() }".into(), 5, 1.06),
        ("pub fn dedup_sorted<T: PartialEq>(v: &mut Vec<T>) { v.dedup(); }".into(), 6, 1.02),
        ("use std::sync::atomic::{AtomicU64, Ordering}; fn inc(c: &AtomicU64) -> u64 { c.fetch_add(1, Ordering::Relaxed) }".into(), 7, 1.04),
        ("fn simd_dot_safe(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x,y)| x * y).sum() }".into(), 8, 1.04),
        ("error[E0597]: borrowed value does not live long enough; clone or return owned String".into(), 9, 1.05),
        ("error[E0499]: cannot borrow map as mutable more than once; use entry API".into(), 10, 1.05),
        // Single-file HTML5 / CSS3 / JS interactive craft
        ("<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>App</title><style>body{margin:0;}</style></head><body><canvas id=\"cv\"></canvas><script>const cv=document.getElementById('cv');window.addEventListener('error',()=>{});</script></body></html>".into(), 11, 1.08),
        ("const state = { count: 0 }; document.getElementById('btn').addEventListener('click', () => { state.count += 1; });".into(), 12, 1.04),
        ("function stepPhysics(dt) { vel += acc * dt; pos += vel * dt; requestAnimationFrame(() => stepPhysics(0.016)); }".into(), 13, 1.04),
        ("display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px;".into(), 14, 1.00),
        ("const ctx = new (window.AudioContext || window.webkitAudioContext)(); const osc = ctx.createOscillator();".into(), 15, 1.02),
        // Algorithms, SAT/CNF, DAG, stackC architecture & neural DB
        ("fn dijkstra(adj: &[Vec<(usize,u32)>], src: usize) -> Vec<u32> { let mut d = vec![u32::MAX; adj.len()]; d[src] = 0; d }".into(), 0, 1.04),
        ("CDCL SAT invariant: every learned clause is asserting and verified by unit propagation".into(), 1, 1.05),
        ("stackC architecture rule: fan_out <= 10, cycles == 0, CodeLOC < 2200, zero unwrap".into(), 2, 1.10),
        ("PTZ-LZ2 compression packs vault_corpus.vpk and extended_mind.bin inside 4 GiB cap".into(), 3, 1.06),
        ("U:lm4(ndb_status);; U:lm4(mind_status);; U:lm4(latent_bench);; U:arch(scan)".into(), 4, 1.08),
        ("U:lm4(html_gen,prompt=single HTML scientific calculator);; U:deep(proof)".into(), 5, 1.08),
        ("RWKV-7 generalized delta rule keeps O(1) inference state with recency-ordered context".into(), 6, 1.06),
        ("fn fnv1a_64(bytes: &[u8]) -> u64 { bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3)) }".into(), 7, 1.06),
        ("Unboxed 64-bit FastNum bytecode VM (src/vm_bytecode.rs): NaN-free tagged register ops with 56.2x speedup and emit-rs -77.4% SAE runtime pruning.".into(), 8, 1.08),
        ("1024-bit SwarIpBloom IP blacklist filter: two 64-bit hash lanes into 16 u64 words for zero-alloc O(1) packet filtering before HashSet lookup.".into(), 9, 1.08),
        ("HyperSAT CDCL firewall guard (hyperwin_sniffnet_watch.rs): verifies outbound block rules via stackc::hypersat::solve_text before applying.".into(), 10, 1.08),
        ("2-stage PGO + fat-LTO (build_pgo.ps1): profile-generate representative workloads, llvm-profdata merge, then release-max profile-use with lld-link.".into(), 11, 1.08),
        ("Fused NV12 1080p->4K60 CUDA PTX sm_80 (hyperwin_stream4k60.rs): Ada L2 persist 12MB, BalTrit64 skip, ReBAR-aware HyperSAT 12ms budget governor, NTSC 60000/1001 cadence.".into(), 12, 1.08),
    ];

    // Full sorted rotating scan across ALL 7 workspace crates + Sniffnet bridge + examples + DEEP_CALC_CODEBASE_GUIDE.txt.
    let mut paths: Vec<(std::path::PathBuf, usize)> = Vec::new();
    for (dir_name, ext, dom_cls) in [
        ("src", "rs", 0usize),
        ("crates/stackc-lm/src", "rs", 0usize),
        ("crates/stackc-ai/src", "rs", 0usize),
        ("crates/stackc-bot/src", "rs", 0usize),
        ("crates/stackc-hyperwin/src", "rs", 0usize),
        ("crates/stackc-dos/src", "rs", 0usize),
        ("crates/stackc-games/src", "rs", 0usize),
        ("apps/hyperwin_sniffnet/src/hyperwin_bridge", "rs", 0usize),
        ("apps/hyperwin_sniffnet/lib/hyperwin-pcap/src", "rs", 0usize),
        ("examples", "sc", 9usize),
    ] {
        let dir = ws.join(dir_name);
        if let Ok(rd) = fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case(ext))
                    .unwrap_or(false)
                {
                    paths.push((p, dom_cls));
                }
            }
        }
    }
    paths.sort_by(|a, b| a.0.cmp(&b.0));
    if !paths.is_empty() {
        let start = cursor.wrapping_mul(3) % paths.len();
        let mut picked = 0usize;
        for step in 0..paths.len().min(24) {
            if picked >= 10 {
                break;
            }
            let (ref p, dom_cls) = paths[(start + step) % paths.len()];
            if let Ok(txt) = fs::read_to_string(p) {
                let rel = p.strip_prefix(ws).unwrap_or(p).to_string_lossy().replace('\\', "/");
                let snippet: String = txt
                    .lines()
                    .map(str::trim)
                    .filter(|t| {
                        t.starts_with("//!")
                            || t.starts_with("pub fn ")
                            || t.starts_with("pub struct ")
                            || t.starts_with("pub enum ")
                            || t.starts_with("fn ")
                            || t.starts_with("proc ")
                    })
                    .take(5)
                    .collect::<Vec<_>>()
                    .join(" | ");
                if snippet.len() >= 16 {
                    let text: String = format!("{}: {}", rel, snippet).chars().take(280).collect();
                    let cls = classify_semantic_subclass(r, &text);
                    let _ = dom_cls;
                    corpus.push((text, cls, 0.99));
                    picked += 1;
                }
            }
        }
    }
    if let Ok(guide) = fs::read_to_string(ws.join("DEEP_CALC_CODEBASE_GUIDE.txt")) {
        let glines: Vec<&str> = guide.lines().filter(|l| l.trim().len() > 24).collect();
        if !glines.is_empty() {
            let pick: String = glines[cursor % glines.len()].chars().take(240).collect();
            let cls = classify_semantic_subclass(r, &pick);
            corpus.push((pick, cls, 1.02));
        }
    }

    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let i = out.len();
        let mix = splitmix64(((cursor.wrapping_add(i)) as u64) ^ ((r as u64) << 20)) as usize;
        let idx = (cursor + i * 3 + r + (mix & 7)) % corpus.len();
        let (ref txt, _cls, q) = corpus[idx];
        out.push(TrainingSample {
            text: txt.clone(),
            domain_id: r,
            quality: q,
            target_class: classify_semantic_subclass(r, txt),
        });
    }
    out
}

/// Appends external neuralized samples (e.g. from the 6 GiB `NeuralDb` or 4 GiB `ExtendedMind`)
/// into a coding training batch without adding cyclic dependencies into `deep_lm4_coding_opt`.
pub fn lm4c_merge_external_coding_samples(
    batch: &mut Vec<TrainingSample>,
    role_idx: usize,
    extra: &[(String, u8, f32)],
    max_add: usize,
) {
    let r = role_idx % 4;
    for (txt, _cat, q) in extra.iter().take(max_add) {
        if txt.trim().is_empty() {
            continue;
        }
        let clip: String = txt.chars().take(300).collect();
        let cls = classify_semantic_subclass(r, &clip);
        batch.push(TrainingSample {
            text: clip,
            domain_id: r,
            quality: q.clamp(0.5, 1.15),
            target_class: cls,
        });
    }
}

/// Runs one cosine-decayed AdamW readout update over accumulated joint-Pareto gradients and
/// returns the updated `(readout, m_ro, v_ro)` state in-place. Pure zero-dep math helper.
pub fn lm4c_joint_pareto_adamw_apply(
    readout: &mut [[f32; 64]; 16],
    m_ro: &mut [[f32; 64]; 16],
    v_ro: &mut [[f32; 64]; 16],
    g_ro: &[[f32; 64]; 16],
    lr: f32,
    step_idx: i32,
) {
    let (beta1, beta2, eps, wd) = (0.85_f32, 0.98_f32, 1e-6_f32, 0.004_f32);
    let bc1 = (1.0 - beta1.powi(step_idx)).max(1e-6);
    let bc2 = (1.0 - beta2.powi(step_idx)).max(1e-6);
    for c in 0..16usize {
        for j in 0..64usize {
            let g = g_ro[c][j].clamp(-4.0, 4.0);
            m_ro[c][j] = beta1 * m_ro[c][j] + (1.0 - beta1) * g;
            v_ro[c][j] = beta2 * v_ro[c][j] + (1.0 - beta2) * g * g;
            let m_hat = m_ro[c][j] / bc1;
            let v_hat = v_ro[c][j] / bc2;
            readout[c][j] = (readout[c][j] * (1.0 - lr * wd) - lr * (m_hat / (v_hat.sqrt() + eps)))
                .clamp(-6.0, 6.0);
        }
    }
}

/// Accumulates cross-entropy gradients for one `(hidden, probs, target, scale)` sample into
/// `g_ro` and returns the preconditioned `h_grad` vector for routed slot updates.
pub fn lm4c_joint_pareto_accum_sample(
    readout: &[[f32; 64]; 16],
    hidden: &[f32; 64],
    probs: &[f32; 16],
    target: usize,
    scale: f32,
    g_ro: &mut [[f32; 64]; 16],
) -> [f32; 64] {
    let mut h_grad = [0.0_f32; 64];
    for c in 0..16usize {
        let dl = (probs[c] - if c == target { 1.0 } else { 0.0 }) * scale;
        for j in 0..64usize {
            g_ro[c][j] += dl * hidden[j];
            h_grad[j] += dl * readout[c][j];
        }
    }
    h_grad
}

/// Runs the full cosine-decayed joint-Pareto mini-batch AdamW loop using caller closures for
/// forward evaluation, `asinh` gradient preconditioning, and routed `hot_slots` updates.
pub fn lm4c_run_joint_pareto_adamw_loop<F, P, U>(
    readout: &mut [[f32; 64]; 16],
    items: &[([f32; 64], usize, f32)],
    epochs: usize,
    base_lr: f32,
    mut forward_probs_loss: F,
    mut precond: P,
    mut apply_slot_grads: U,
) -> (f32, f32, usize)
where
    F: FnMut(&[[f32; 64]; 16], &[f32; 64], usize) -> ([f32; 64], Vec<u32>, [f32; 16], f32),
    P: FnMut(&mut [f32; 64]),
    U: FnMut(Vec<(u32, [f32; 64], f32)>, f32),
{
    if items.is_empty() {
        return (2.7726, 2.7726, 0);
    }
    let tot_w: f32 = items.iter().map(|t| t.2).sum::<f32>().max(1e-6);
    let steps = epochs.clamp(1, 16);
    let (mut m_ro, mut v_ro) = ([[0.0_f32; 64]; 16], [[0.0_f32; 64]; 16]);
    let (mut first_loss, mut last_loss) = (0.0_f32, 0.0_f32);
    for ep in 0..steps {
        let mut g_ro = [[0.0_f32; 64]; 16];
        let mut ep_loss = 0.0_f32;
        let mut slot_grads: Vec<(u32, [f32; 64], f32)> = Vec::new();
        for &(ref x, tc, wt) in items {
            let (hidden, keys, probs, loss) = forward_probs_loss(readout, x, tc);
            ep_loss += wt * loss;
            let sc = wt / tot_w;
            let mut hg = lm4c_joint_pareto_accum_sample(readout, &hidden, &probs, tc, sc, &mut g_ro);
            precond(&mut hg);
            for &k in &keys {
                slot_grads.push((k, hg, sc));
            }
        }
        ep_loss /= tot_w;
        if ep == 0 {
            first_loss = ep_loss;
        }
        last_loss = ep_loss;
        let lr = base_lr
            * (0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * (ep as f32) / (steps as f32)).cos()));
        lm4c_joint_pareto_adamw_apply(readout, &mut m_ro, &mut v_ro, &g_ro, lr, (ep + 1) as i32);
        apply_slot_grads(slot_grads, lr);
    }
    (first_loss, last_loss, steps)
}

/// 4D Glome `S^3` norm-preserving geodesic interpolation warped by rational conic weight `conic_w`.
pub fn slerp_4d_glome_block(a: &[f32], b: &[f32], t: f32, conic_w: f32, out: &mut [f32]) {
    let tc = t.clamp(0.0, 1.0);
    let omt = 1.0 - tc;
    let num = 2.0 * omt * tc * conic_w * 0.5 + tc * tc;
    let den = (omt * omt + 2.0 * omt * tc * conic_w + tc * tc).max(1e-6);
    let s = (num / den).clamp(0.0, 1.0);
    let n_chunks = a.len().min(b.len()).min(out.len()) / 4;
    for q in 0..n_chunks {
        let o = q * 4;
        let (a0, a1, a2, a3) = (a[o], a[o + 1], a[o + 2], a[o + 3]);
        let (b0, b1, b2, b3) = (b[o], b[o + 1], b[o + 2], b[o + 3]);
        let na = (a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3).sqrt();
        let nb = (b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3).sqrt();
        if na < 1e-6 || nb < 1e-6 {
            out[o] = a0 + (b0 - a0) * s;
            out[o + 1] = a1 + (b1 - a1) * s;
            out[o + 2] = a2 + (b2 - a2) * s;
            out[o + 3] = a3 + (b3 - a3) * s;
            continue;
        }
        let (ia, ib) = (1.0 / na, 1.0 / nb);
        let ua = [a0 * ia, a1 * ia, a2 * ia, a3 * ia];
        let ub = [b0 * ib, b1 * ib, b2 * ib, b3 * ib];
        let dot = ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2] + ua[3] * ub[3];
        let theta = dot.clamp(-0.9999, 0.9999).acos();
        let sin_t = theta.sin();
        let target_r = na * (1.0 - s) + nb * s;
        if sin_t > 1e-4 {
            let (w_a, w_b) = (((1.0 - s) * theta).sin() / sin_t, (s * theta).sin() / sin_t);
            for j in 0..4 {
                out[o + j] = (w_a * ua[j] + w_b * ub[j]) * target_r;
            }
        } else {
            let mut l = [
                ua[0] + (ub[0] - ua[0]) * s,
                ua[1] + (ub[1] - ua[1]) * s,
                ua[2] + (ub[2] - ua[2]) * s,
                ua[3] + (ub[3] - ua[3]) * s,
            ];
            let inv_l = target_r / (l[0] * l[0] + l[1] * l[1] + l[2] * l[2] + l[3] * l[3]).sqrt().max(1e-6);
            for v in &mut l {
                *v *= inv_l;
            }
            out[o..(o + 4)].copy_from_slice(&l);
        }
    }
    for j in (n_chunks * 4)..a.len().min(b.len()).min(out.len()) {
        out[j] = a[j] + (b[j] - a[j]) * s;
    }
}

/// Sentinel marking an empty bucket in `FlatU32Map`'s compact 4-byte index table.
const FLAT_EMPTY: u32 = u32::MAX;

/// Cache-line-friendly flat open-addressed `u32 -> V` map with Fibonacci hashing,
/// zero-tombstone backshift deletion, load factor <= 0.65, and dense contiguous entry storage
/// so 16 index probes fit in one 64-byte cache line even when `V` is 1 KiB (`SlotDelta`).
#[derive(Debug, Clone)]
pub struct FlatU32Map<V> {
    table: Vec<u32>,
    entries: Vec<(u32, V)>,
}

/// Entry view returned by [`FlatU32Map::entry`].
pub enum FlatEntry<'a, V> {
    Occupied(&'a mut V),
    Vacant {
        map: &'a mut FlatU32Map<V>,
        key: u32,
        slot: usize,
    },
}

impl<'a, V> FlatEntry<'a, V> {
    #[inline]
    pub fn or_insert_with<F: FnOnce() -> V>(self, default: F) -> &'a mut V {
        match self {
            FlatEntry::Occupied(v) => v,
            FlatEntry::Vacant { map, key, slot } => map.insert_at_vacant(key, slot, default()),
        }
    }

    #[inline]
    pub fn or_insert(self, default: V) -> &'a mut V {
        match self {
            FlatEntry::Occupied(v) => v,
            FlatEntry::Vacant { map, key, slot } => map.insert_at_vacant(key, slot, default),
        }
    }
}

impl<V> Default for FlatU32Map<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> FlatU32Map<V> {
    #[inline]
    pub fn new() -> Self {
        Self {
            table: Vec::new(),
            entries: Vec::new(),
        }
    }

    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        let tbl_cap = if cap == 0 {
            0
        } else {
            ((cap.saturating_mul(20) / 13).max(16)).next_power_of_two()
        };
        Self {
            table: if tbl_cap == 0 { Vec::new() } else { vec![FLAT_EMPTY; tbl_cap] },
            entries: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.table.fill(FLAT_EMPTY);
        self.entries.clear();
    }

    #[inline]
    fn bucket(key: u32, mask: usize, shift: u32) -> usize {
        (key.wrapping_mul(2_654_435_761) >> shift) as usize & mask
    }

    #[inline]
    fn find_slot(&self, key: u32) -> Option<usize> {
        let cap = self.table.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let shift = 32 - cap.trailing_zeros();
        let mut s = Self::bucket(key, mask, shift);
        loop {
            let idx = self.table[s];
            if idx == FLAT_EMPTY {
                return None;
            }
            if self.entries[idx as usize].0 == key {
                return Some(s);
            }
            s = (s + 1) & mask;
        }
    }

    #[inline]
    fn find_slot_or_empty(&self, key: u32) -> (usize, bool) {
        let cap = self.table.len();
        let mask = cap - 1;
        let shift = 32 - cap.trailing_zeros();
        let mut s = Self::bucket(key, mask, shift);
        loop {
            let idx = self.table[s];
            if idx == FLAT_EMPTY {
                return (s, false);
            }
            if self.entries[idx as usize].0 == key {
                return (s, true);
            }
            s = (s + 1) & mask;
        }
    }

    fn grow_to(&mut self, new_cap: usize) {
        let cap = new_cap.max(16).next_power_of_two();
        self.table = vec![FLAT_EMPTY; cap];
        let mask = cap - 1;
        let shift = 32 - cap.trailing_zeros();
        for (i, (k, _)) in self.entries.iter().enumerate() {
            let mut s = Self::bucket(*k, mask, shift);
            while self.table[s] != FLAT_EMPTY {
                s = (s + 1) & mask;
            }
            self.table[s] = i as u32;
        }
    }

    #[inline]
    fn ensure_load(&mut self) {
        let cap = self.table.len();
        if cap == 0 {
            self.grow_to(16);
        } else if (self.entries.len() + 1).saturating_mul(20) > cap.saturating_mul(13) {
            self.grow_to(cap.saturating_mul(2));
        }
    }

    #[inline]
    fn insert_at_vacant(&mut self, key: u32, slot: usize, val: V) -> &mut V {
        let idx = self.entries.len();
        self.entries.push((key, val));
        self.table[slot] = idx as u32;
        &mut self.entries[idx].1
    }

    #[inline]
    pub fn contains_key(&self, key: &u32) -> bool {
        self.find_slot(*key).is_some()
    }

    #[inline]
    pub fn get(&self, key: &u32) -> Option<&V> {
        let s = self.find_slot(*key)?;
        let idx = self.table[s] as usize;
        Some(&self.entries[idx].1)
    }

    #[inline]
    pub fn get_mut(&mut self, key: &u32) -> Option<&mut V> {
        let s = self.find_slot(*key)?;
        let idx = self.table[s] as usize;
        Some(&mut self.entries[idx].1)
    }

    #[inline]
    fn insert_fresh(&mut self, key: u32, val: V) {
        self.ensure_load();
        let (slot, _) = self.find_slot_or_empty(key);
        let idx = self.entries.len();
        self.entries.push((key, val));
        self.table[slot] = idx as u32;
    }

    #[inline]
    pub fn insert(&mut self, key: u32, val: V) -> Option<V> {
        if let Some(s) = self.find_slot(key) { return Some(std::mem::replace(&mut self.entries[self.table[s] as usize].1, val)); }
        self.insert_fresh(key, val); None
    }

    #[inline]
    pub fn entry(&mut self, key: u32) -> FlatEntry<'_, V> {
        if let Some(s) = self.find_slot(key) {
            let idx = self.table[s] as usize;
            return FlatEntry::Occupied(&mut self.entries[idx].1);
        }
        self.ensure_load();
        let (slot, _) = self.find_slot_or_empty(key);
        FlatEntry::Vacant { map: self, key, slot }
    }

    #[inline]
    pub fn remove(&mut self, key: &u32) -> Option<V> {
        let del_slot = self.find_slot(*key)?;
        let cap = self.table.len();
        let mask = cap - 1;
        let shift = 32 - cap.trailing_zeros();
        let del_idx = self.table[del_slot] as usize;

        // Backshift deletion in index table so zero tombstones ever accumulate.
        self.table[del_slot] = FLAT_EMPTY;
        let mut hole = del_slot;
        let mut scan = (del_slot + 1) & mask;
        loop {
            let idx = self.table[scan];
            if idx == FLAT_EMPTY {
                break;
            }
            let home = Self::bucket(self.entries[idx as usize].0, mask, shift);
            let dist_scan = scan.wrapping_sub(home) & mask;
            let dist_hole = scan.wrapping_sub(hole) & mask;
            if dist_scan >= dist_hole {
                self.table[hole] = idx;
                self.table[scan] = FLAT_EMPTY;
                hole = scan;
            }
            scan = (scan + 1) & mask;
        }

        let last_idx = self.entries.len() - 1;
        let removed = self.entries.swap_remove(del_idx).1;
        if del_idx < last_idx {
            let moved_key = self.entries[del_idx].0;
            let mut s = Self::bucket(moved_key, mask, shift);
            loop {
                if self.table[s] as usize == last_idx {
                    self.table[s] = del_idx as u32;
                    break;
                }
                s = (s + 1) & mask;
            }
        }
        Some(removed)
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (&u32, &V)> {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    #[inline]
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&u32, &mut V)> {
        self.entries.iter_mut().map(|(k, v)| (&*k, v))
    }

    #[inline]
    pub fn keys(&self) -> impl Iterator<Item = &u32> {
        self.entries.iter().map(|(k, _)| k)
    }

    #[inline]
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.entries.iter().map(|(_, v)| v)
    }
}

impl<'a, V> IntoIterator for &'a FlatU32Map<V> {
    type Item = (&'a u32, &'a V);
    type IntoIter = std::iter::Map<std::slice::Iter<'a, (u32, V)>, fn(&'a (u32, V)) -> (&'a u32, &'a V)>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        fn map_ref<V>(kv: &(u32, V)) -> (&u32, &V) {
            (&kv.0, &kv.1)
        }
        self.entries.iter().map(map_ref)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lm4c_flat_slot_table_parity_and_fisher_lru_eviction() {
        let mut tbl = FlatSlotTable::new();
        let mut anchor_w = [0.0_f32; LM4C_SLOT_DIM];
        anchor_w[0] = 3.25;
        tbl.insert_or_evict_fisher_lru(1, anchor_w, 50.0, 500);
        for k in 2..=4500u32 {
            let mut w = [0.0_f32; LM4C_SLOT_DIM];
            w[0] = k as f32;
            tbl.insert_or_evict_fisher_lru(k, w, 0.01, 1);
        }
        assert!(tbl.len() <= LM4C_MAX_HOT_SLOTS);
        let got_anchor = tbl.get(1);
        assert!(got_anchor.is_some(), "high-Fisher anchor slot must survive eviction");
        assert!((got_anchor.unwrap()[0] - 3.25).abs() < 1e-6);
        let pairs = tbl.to_slot_pairs();
        assert_eq!(pairs.len(), tbl.len());
    }

    #[test]
    fn lm4c_code_features_distinguish_rust_sc_json_errors() {
        let mut f_rust = [0.0_f32; LM4C_STATE_DIM];
        let mut f_json = [0.0_f32; LM4C_STATE_DIM];
        let mut f_err = [0.0_f32; LM4C_STATE_DIM];
        let mut f_sc = [0.0_f32; LM4C_STATE_DIM];
        lm4c_enrich_code_features_64("pub fn run() -> Result<(), String> { Ok(()) }", 0, &mut f_rust);
        lm4c_enrich_code_features_64("{\"ops\":[\"U:arch(scan)\"],\"ok\":true}", 3, &mut f_json);
        lm4c_enrich_code_features_64("error[E0308]: mismatched types unwrap panic", 2, &mut f_err);
        lm4c_enrich_code_features_64("U:arch(scan);; U:deep(bug_hunt);; proc main() {}", 1, &mut f_sc);
        assert!(f_rust[48] > 0.2);
        assert!(f_json[51] > 0.2);
        assert!(f_err[50] > 0.2);
        assert!(f_sc[49] > 0.2);
        for v in f_rust.iter().chain(f_json.iter()).chain(f_err.iter()).chain(f_sc.iter()) {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn lm4c_adaptive_merge_backoff_reduces_lr_and_tightens_reanchor() {
        let p0 = lm4c_adaptive_merge_grid(0.45, 0.65, 0);
        let p6 = lm4c_adaptive_merge_grid(0.45, 0.65, 6);
        let p10 = lm4c_adaptive_merge_grid(0.45, 0.65, 10);
        let p12 = lm4c_adaptive_merge_grid(0.45, 0.65, 12);
        assert!(p6.lr < p0.lr);
        assert!(p10.lr < p6.lr);
        assert!(p6.alphas[5] < p0.alphas[5]);
        assert!(p10.alphas[5] <= p6.alphas[5]);
        assert!(p6.reanchor_lerp > p0.reanchor_lerp);
        assert!(p6.anchor_replay_count >= p0.anchor_replay_count);
        assert!(!p6.basin_hop_enabled, "do not basin-hop prematurely at 6 rejects");
        assert!(!p10.basin_hop_enabled, "basin-hop waits for modulo-6 cycle at 12 rejects");
        assert!(p12.basin_hop_enabled, "allow basin-hop at 12 rejects");
        let lr_low_acc = lm4c_adaptive_lr(8, 0.05, 0);
        let lr_mid_acc = lm4c_adaptive_lr(8, 0.20, 0);
        let lr_high_acc = lm4c_adaptive_lr(8, 0.50, 0);
        assert!(lr_low_acc < lr_mid_acc && lr_mid_acc < lr_high_acc);
    }

    #[test]
    fn lm4c_coding_advice_and_candidate_scorer_prefer_valid_code() {
        let logits = [[0.2_f32; LM4C_OUT_CLASSES]; 4];
        let adv_json = lm4c_advise_coding_support("emit strict JSON schema for tool call", &logits, [0.5; 4], 8.2);
        assert_eq!(adv_json.mode, CodingMode::JsonToolCaller);
        let good = lm4c_score_coding_candidate("write json tool", "{\"ops\":[\"U:arch(scan)\"]}", CodingMode::JsonToolCaller, &logits);
        let bad = lm4c_score_coding_candidate("write json tool", "unclosed {{{ bad bad bad bad bad bad bad bad bad bad bad bad", CodingMode::JsonToolCaller, &logits);
        assert!(good > bad);
        let r_good = lm4c_score_coding_candidate("safe rust fn", "pub fn add(a: i32, b: i32) -> Result<i32, String> { Ok(a + b) }", CodingMode::RustCoder, &logits);
        let r_bad = lm4c_score_coding_candidate("safe rust fn", "fn x() { a.unwrap(); b.unwrap(); c.unwrap();", CodingMode::RustCoder, &logits);
        assert!(r_good > r_bad);
    }

    #[test]
    fn lm4c_explicit_mode_tag_rust_routing_and_numeric_scoring() {
        let logits = [[0.1_f32; LM4C_OUT_CLASSES]; 4];
        let adv_tag = lm4c_advise_coding_support(
            "[MODE:RUST_CODER] fix stackc error json bug",
            &logits,
            [0.5; 4],
            4.0,
        );
        assert_eq!(adv_tag.mode, CodingMode::RustCoder);
        let adv_rust = lm4c_advise_coding_support(
            "Write a single zero-unwrap Rust function pub fn add_pair(x: i64, y: i64) -> i64 returning x + y.",
            &logits,
            [0.5; 4],
            4.0,
        );
        assert_eq!(adv_rust.mode, CodingMode::RustCoder);
        let sc_prompt = "Write a stackC program using @mem(4KB); @cache(1KB); @call(1KB); fn main() -> void that prints 7 * 9 and clears vars.";
        let cand_good = "@mem(4KB);\n@cache(1KB);\n@call(1KB);\nfn main() -> void { i_x = 7; i_y = 9; print(i_x * i_y); clear i_x i_y; }";
        let cand_stale = "@mem(4KB);\n@cache(1KB);\n@call(1KB);\nfn main() -> void { i_x = 11; i_y = 3; print(i_x * i_y); clear i_x i_y; }";
        let s_good = lm4c_score_coding_candidate(sc_prompt, cand_good, CodingMode::ScPlanner, &logits);
        let s_stale = lm4c_score_coding_candidate(sc_prompt, cand_stale, CodingMode::ScPlanner, &logits);
        assert!(s_good > s_stale, "good={s_good} must exceed stale={s_stale}");
        let adv_sc_bug = lm4c_advise_coding_support(
            "Emit ONLY valid read-only sc_top_runs ops separated by ;; for arch scan, bug hunt, and hardware audit.",
            &logits,
            [0.5; 4],
            4.0,
        );
        assert_eq!(adv_sc_bug.mode, CodingMode::ScPlanner);
        let adv_diff = lm4c_advise_coding_support(
            "Emit a unified diff hunk replacing .unwrap() with .ok()?",
            &logits,
            [0.5; 4],
            4.0,
        );
        assert_eq!(adv_diff.mode, CodingMode::BugDebugger);
    }

    #[test]
    fn flat_u32_map_matches_btreemap_with_backshift_delete_and_resize() {
        let mut fm: FlatU32Map<u32> = FlatU32Map::new();
        let mut bm: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
        fm.insert(u32::MAX, 999);
        bm.insert(u32::MAX, 999);
        for k in 0..2048u32 {
            let v = k.wrapping_mul(31).wrapping_add(7);
            assert_eq!(fm.insert(k, v), bm.insert(k, v));
        }
        assert_eq!(fm.len(), bm.len());
        for k in (0..2048u32).step_by(3) {
            assert_eq!(fm.remove(&k), bm.remove(&k));
        }
        assert_eq!(fm.len(), bm.len());
        for k in 0..2048u32 {
            assert_eq!(fm.get(&k), bm.get(&k));
            assert_eq!(fm.contains_key(&k), bm.contains_key(&k));
        }
        assert_eq!(fm.get(&u32::MAX), Some(&999));
        let e = fm.entry(4242).or_insert_with(|| 77);
        assert_eq!(*e, 77);
        *fm.entry(4242).or_insert(1) += 3;
        assert_eq!(fm.get(&4242), Some(&80));
        let mut fk: Vec<u32> = fm.keys().copied().collect();
        fk.sort_unstable();
        bm.insert(4242, 80);
        let bk: Vec<u32> = bm.keys().copied().collect();
        assert_eq!(fk, bk);
    }

    #[test]
    fn lm4c_coding_batch_aligns_labels_to_role_subspace() {
        let ws = std::path::Path::new(".");
        for r in 0..4usize {
            let mut batch = lm4c_build_coding_training_batch(ws, r, 7, 24);
            let extra = vec![
                ("pub fn fast_hash(x: u64) -> u64 { x.wrapping_mul(31) }".to_string(), 1u8, 1.0_f32),
                ("ecstatica hyperfocal tspline conic render audit".to_string(), 3u8, 0.95_f32),
            ];
            lm4c_merge_external_coding_samples(&mut batch, r, &extra, 2);
            assert!(batch.len() >= 26);
            for smp in &batch {
                assert_eq!(
                    smp.target_class / 4,
                    r,
                    "role {r} sample escaped subspace: cls={} text={}",
                    smp.target_class,
                    smp.text
                );
            }
        }
    }
}
