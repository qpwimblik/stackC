//! HyperRWKV Stage 2-4 Synthesis Engine:
//! - Intent & complexity router (`QuickChat`, `DirectFact`, `ExplainAnalyze`, `SummarizeSynthesize`)
//! - SFB-J POSSM Resonance Fusion + Simplicial Wormhole multi-hop routing + `HolographicSkipBus`
//! - Intent-aware RWKV-7 G1 prompt framing & rich rolling discussion digest
//! - 6-factor intelligence/coverage critic + `O(delta)` continuation gap detector
//!
//! Pure Rust `std` + existing internal bridges (`fan_out = 4`, zero `.unwrap()` outside tests).

use std::collections::HashSet;
use std::path::Path;

use stackc_lm::deep_rag::is_stopword;

use crate::hyper_rwkv_common::{cos_q8, fnv64, normalize_s3_64};
use crate::hyper_rwkv_lm_bridge::{
    aisat_encode_knowledge_packet, cm_check_nogood, cm_load_store, sfb_load_or_init_base,
    sfb_possm_orthogonal_steers, sfb_possm_resonance_fuse, sfb_route_top_k_wormholes,
    HolographicSkipBus, LatentThoughtPacket64, SharedLatentBridge, AISAT_STATE_DIM,
};
use crate::hyper_rwkv_memory::lexical_overlap_score;
use crate::hyper_rwkv_profile::UserInfoFlowProfile;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponseIntent {
    QuickChat,
    DirectFact,
    ExplainAnalyze,
    SummarizeSynthesize,
}

impl ResponseIntent {
    pub fn synth_intent_label(self) -> &'static str {
        match self {
            Self::QuickChat => "CHAT",
            Self::DirectFact => "FACT",
            Self::ExplainAnalyze => "EXPLAIN",
            Self::SummarizeSynthesize => "SUMM",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ResponsePlan {
    pub intent: ResponseIntent,
    pub max_tokens: usize,
    pub outline_tokens: usize,
    pub min_target_words: usize,
    pub prefer_structured: bool,
    pub rag_top_k: usize,
    pub rag_budget: usize,
    pub allow_continuation: bool,
}

#[derive(Clone, Debug)]
pub struct SfbPossmFusionResult {
    pub resonance_coherence: f32,
    pub wormhole_hits: usize,
    pub skip_bus: HolographicSkipBus,
    pub branch_steers: Vec<Vec<f32>>,
}

#[derive(Clone, Debug, Default)]
pub struct CandidateEvalV2 {
    pub score: f32,
    pub aspect_coverage: f32,
    pub sentence_novelty: f32,
    pub nogood_hit: bool,
    pub complete_ending: bool,
}

pub const SYNTH_SKIP_KEY_QUERY: u64 = 0x51A0_0001_CAFE_BABEu64;
pub const SYNTH_SKIP_KEY_RAG: u64 = 0x51A0_0002_FEED_FACEu64;

fn synth_clip_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

/// Extracts distinct lowercase content terms (filtering stopwords and short noise).
pub fn extract_synth_content_terms(text: &str) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        let t = raw.trim().to_ascii_lowercase();
        if t.len() < 3 || is_stopword(&t) {
            continue;
        }
        if seen.insert(t.clone()) {
            out.push(t);
        }
    }
    out
}

/// Classifies a prompt + mode into a complexity-matched `ResponsePlan` driving token budgets,
/// hybrid `<think>` outline planning, RAG depth, and `O(delta)` continuation gating.
pub fn classify_response_plan(
    user_msg: &str,
    has_docs: bool,
    is_deep_mode: bool,
    is_fast_or_off: bool,
) -> ResponsePlan {
    let low = user_msg.trim().to_ascii_lowercase();
    let words = low.split_whitespace().count();

    let is_greeting = words <= 4
        && (low.starts_with("hi")
            || low.starts_with("hello")
            || low.starts_with("hey")
            || low.starts_with("yo")
            || low.starts_with("thanks")
            || low.starts_with("thank you")
            || low.starts_with("bye")
            || low == "how are you"
            || low == "how are u");

    let wants_summary = [
        "summarize", "summarise", "summary", "overview", "recap", "tldr", "tl;dr",
        "key points", "main points", "takeaways", "what does it say", "what is this about",
        "what is the document", "what is this document", "break down", "digest", "synthesize",
        "synthesise", "full picture", "all about", "comprehensive",
    ]
    .iter()
    .any(|k| low.contains(k));

    let wants_explain = [
        "explain", "how does", "how do", "how can", "why does", "why is", "why do",
        "in detail", "detailed", "thorough", "deep dive", "compare", "contrast", "difference",
        "analyze", "analyse", "walk through", "step by step", "steps", "list", "pros and cons",
        "architecture", "improve", "optimize", "optimise", "design", "longer", "elaborate",
    ]
    .iter()
    .any(|k| low.contains(k));

    let multi_clause = user_msg.matches('?').count() >= 2
        || low.contains(" and also ")
        || low.contains(" as well as ")
        || words >= 18;

    let intent = if wants_summary || (has_docs && (words >= 8 || low.contains("about"))) {
        ResponseIntent::SummarizeSynthesize
    } else if wants_explain || multi_clause || has_docs {
        ResponseIntent::ExplainAnalyze
    } else if is_greeting {
        ResponseIntent::QuickChat
    } else {
        ResponseIntent::DirectFact
    };

    let (max_tokens, outline_tokens, min_target_words, prefer_structured, rag_top_k, rag_budget, allow_continuation) =
        match intent {
            ResponseIntent::QuickChat => (224, 0, 8, false, 6, 1024, false),
            ResponseIntent::DirectFact => (
                if is_deep_mode { 448 } else { 320 },
                0,
                12,
                false,
                8,
                1280,
                false,
            ),
            ResponseIntent::ExplainAnalyze => (
                if is_deep_mode { 768 } else if is_fast_or_off { 448 } else { 640 },
                if is_fast_or_off { 0 } else if is_deep_mode { 64 } else { 48 },
                55,
                true,
                10,
                1600,
                !is_fast_or_off,
            ),
            ResponseIntent::SummarizeSynthesize => (
                if is_deep_mode { 960 } else if is_fast_or_off { 576 } else { 832 },
                if is_fast_or_off { 0 } else if is_deep_mode { 80 } else { 64 },
                90,
                true,
                12,
                2048,
                !is_fast_or_off,
            ),
        };

    ResponsePlan {
        intent,
        max_tokens,
        outline_tokens,
        min_target_words,
        prefer_structured,
        rag_top_k,
        rag_budget,
        allow_continuation,
    }
}

fn synth_domain_vec64(label: &str, seed: u64) -> [f32; AISAT_STATE_DIM] {
    let mut out = [0.0_f32; AISAT_STATE_DIM];
    let mut st = fnv64(label.as_bytes()) ^ seed;
    for v in &mut out {
        st = st.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xBF58_476D_1CE4_E5B9);
        let bits = (st >> 40) as u32;
        *v = (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
    }
    normalize_s3_64(&mut out);
    out
}

/// Smoothly adapts token budgets, structure preference, and outline planning from the
/// user's evolving `user_info_flow.profile` (leaving `QuickChat` crisp).
pub fn apply_user_flow_to_plan(plan: &mut ResponsePlan, profile: &UserInfoFlowProfile) {
    if profile.turns_observed == 0 || plan.intent == ResponseIntent::QuickChat {
        return;
    }
    let scale = 0.78 + 0.50 * profile.preferred_depth.clamp(0.15, 1.0); // 0.855x .. 1.28x
    plan.max_tokens = (((plan.max_tokens as f32) * scale).round() as usize).clamp(224, 1024);
    plan.min_target_words = (((plan.min_target_words as f32) * scale).round() as usize).clamp(10, 160);
    if profile.prefer_bullets >= 0.65 && matches!(plan.intent, ResponseIntent::ExplainAnalyze | ResponseIntent::SummarizeSynthesize) {
        plan.prefer_structured = true;
    }
    if profile.preferred_depth >= 0.78 && plan.intent == ResponseIntent::DirectFact && plan.outline_tokens == 0 {
        plan.outline_tokens = 32;
        plan.max_tokens = plan.max_tokens.max(448);
    }
}

/// Injects the concise user-flow style/domain cue into an intent-framed `User:` prompt.
pub fn inject_profile_cue_into_turn(turn: &str, profile_cue: &str) -> String {
    let cue = profile_cue.trim();
    if cue.is_empty() {
        return turn.to_string();
    }
    if let Some(rest) = turn.strip_prefix("User: ") {
        format!("User: {}\n{}", cue, rest)
    } else {
        format!("User: {}\n\n{}", cue, turn)
    }
}

/// Profile-aware wrapper around `fuse_thought_with_sfb_possm` blending the user's long-term
/// `S^3` information-flow centroid into the POSSM resonance bus when available.
pub fn fuse_thought_with_profile_possm(
    root: &Path,
    bridge: &SharedLatentBridge,
    thought: &mut LatentThoughtPacket64,
    rag_hits_count: usize,
    rag_consensus: &[f32; AISAT_STATE_DIM],
    assist_vec_opt: Option<&[f32; AISAT_STATE_DIM]>,
    profile_vec_opt: Option<&[f32; AISAT_STATE_DIM]>,
    branches: usize,
) -> SfbPossmFusionResult {
    if let Some(pv) = profile_vec_opt {
        let pnorm: f32 = pv.iter().map(|x| x * x).sum();
        if pnorm.is_finite() && pnorm > 1e-4 {
            let mut blended = thought.glome_vec;
            for j in 0..AISAT_STATE_DIM {
                blended[j] = 0.84 * blended[j] + 0.16 * pv[j];
            }
            normalize_s3_64(&mut blended);
            thought.glome_vec = blended;
        }
    }
    fuse_thought_with_sfb_possm(
        root,
        bridge,
        thought,
        rag_hits_count,
        rag_consensus,
        assist_vec_opt,
        branches,
    )
}

/// Fuses LM4 latent thought, RAG consensus, optional Assist Bot vector, and top-K simplicial
/// wormhole bridges via SFB-J `sfb_possm_resonance_fuse`, populates a unitary `HolographicSkipBus`,
/// and builds orthogonal `S^3` POSSM branch steers.
pub fn fuse_thought_with_sfb_possm(
    root: &Path,
    bridge: &SharedLatentBridge,
    thought: &mut LatentThoughtPacket64,
    rag_hits_count: usize,
    rag_consensus: &[f32; AISAT_STATE_DIM],
    assist_vec_opt: Option<&[f32; AISAT_STATE_DIM]>,
    branches: usize,
) -> SfbPossmFusionResult {
    let mut skip_bus = HolographicSkipBus::new();
    skip_bus.bind(&thought.glome_vec, SYNTH_SKIP_KEY_QUERY);
    if rag_hits_count > 0 {
        skip_bus.bind(rag_consensus, SYNTH_SKIP_KEY_RAG);
    }

    let base = sfb_load_or_init_base(root);
    let mut nodes: Vec<(String, [f32; AISAT_STATE_DIM])> = Vec::with_capacity(base.bridges.len());
    for br in &base.bridges {
        let key = format!("{}->{}", br.src_domain, br.dst_domain);
        nodes.push((key.clone(), synth_domain_vec64(&key, br.proof_hash)));
    }
    let routed = if !nodes.is_empty() {
        sfb_route_top_k_wormholes(&thought.glome_vec, &nodes, 0.05, 3)
    } else {
        Vec::new()
    };
    let wormhole_hits = routed.len();

    let mut agents: Vec<[f32; AISAT_STATE_DIM]> = Vec::with_capacity(4);
    let mut weights: Vec<f32> = Vec::with_capacity(4);
    agents.push(thought.glome_vec);
    weights.push(1.0);
    if rag_hits_count > 0 {
        agents.push(*rag_consensus);
        weights.push(0.55);
    }
    if let Some(av) = assist_vec_opt {
        agents.push(*av);
        weights.push(0.40);
    }
    if !routed.is_empty() {
        let mut wh = [0.0_f32; AISAT_STATE_DIM];
        let mut wsum = 0.0_f32;
        for (ni, sim) in &routed {
            let w = sim.max(0.05);
            for j in 0..AISAT_STATE_DIM {
                wh[j] += nodes[*ni].1[j] * w;
            }
            wsum += w;
        }
        if wsum > 1e-6 {
            let inv = 1.0 / wsum;
            for v in &mut wh { *v *= inv; }
            normalize_s3_64(&mut wh);
            agents.push(wh);
            weights.push(0.25);
        }
    }

    let fused = sfb_possm_resonance_fuse(&agents, &weights, 0.20);
    let mut fused_norm = fused.fused;
    let f_sq: f32 = fused_norm.iter().map(|x| x * x).sum();
    if f_sq.is_finite() && f_sq > 1e-8 {
        normalize_s3_64(&mut fused_norm);
        thought.glome_vec = fused_norm;
    }

    let bn = branches.clamp(1, 4);
    let branch_steers: Vec<Vec<f32>> = sfb_possm_orthogonal_steers(&thought.glome_vec, bn)
        .into_iter()
        .map(|z| bridge.project_64_to_rwkv(&z, 0.045))
        .collect();

    SfbPossmFusionResult {
        resonance_coherence: fused.resonance_coherence,
        wormhole_hits,
        skip_bus,
        branch_steers,
    }
}

/// Strips internal storage prefixes (`web:`, `doc_skel:`, `sec_*k:`, `chap_*k:`, `epoch_*m:`)
/// from retrieved context lines so RWKV-7 G1 never mimics internal metadata labels.
pub fn sanitize_context_for_prompt(raw: &str) -> String {
    let mut out_lines: Vec<String> = Vec::new();
    for line in raw.lines() {
        let mut s = line.trim();
        for pfx in ["web:", "doc_skel:", "fact:", "reply:"] {
            if let Some(rest) = s.strip_prefix(pfx) {
                s = rest.trim_start();
            }
        }
        // Strip pyramid tags like `sec_4k: ...`, `chap_64k: ...`, `epoch_1m: ...`
        if let Some((tag, rest)) = s.split_once(':') {
            let tl = tag.trim().to_ascii_lowercase();
            if (tl.starts_with("sec_") || tl.starts_with("chap_") || tl.starts_with("epoch_"))
                && tl.len() <= 14
            {
                s = rest.trim_start();
            }
        }
        if !s.is_empty() {
            out_lines.push(s.to_string());
        }
    }
    out_lines.join("\n")
}

/// Generates a subtle, natural single-sentence style instruction (zero echoable meta-tags)
/// for `ExplainAnalyze` and `SummarizeSynthesize` turns.
pub fn natural_profile_instruction(profile: &UserInfoFlowProfile) -> String {
    if profile.turns_observed == 0 {
        return String::new();
    }
    let depth = if profile.preferred_depth >= 0.72 {
        "thorough and detailed"
    } else if profile.preferred_depth <= 0.35 {
        "concise and direct"
    } else {
        "clear and well-balanced"
    };
    let structure = if profile.prefer_bullets >= 0.65 {
        "a brief overview followed by structured bullet points"
    } else {
        "clean, well-organized paragraphs"
    };
    let level = if profile.prefer_technical >= 0.68 {
        "precise technical terminology"
    } else {
        "accessible explanations"
    };
    format!("Please respond in a {} style using {} and {}.", depth, structure, level)
}

/// Computes `S^3` 64-D glome cosine similarity between two texts for topic-shift detection.
pub fn topic_glome_similarity(a: &str, b: &str) -> f32 {
    if a.trim().is_empty() || b.trim().is_empty() {
        return 0.0;
    }
    let pa = aisat_encode_knowledge_packet(a, false);
    let pb = aisat_encode_knowledge_packet(b, false);
    let gc = cos_q8(&pa.glome_q8, &pb.glome_q8);
    let tc = pa.trit_sig.cosine_f32(pb.trit_sig);
    (0.55 * gc + 0.45 * tc).clamp(-1.0, 1.0)
}

/// Computes an intent-aware RWKV-7 G1 `User: ...\n\nAssistant:` turn block incorporating
/// document skeletons / macro summaries and clear structural instructions on deep/summary prompts.
pub fn build_intent_user_turn(
    plan: &ResponsePlan,
    user_msg: &str,
    rag_block: &str,
    macro_summary: &str,
    doc_names: &str,
) -> String {
    let user_clipped = synth_clip_chars(user_msg.trim(), 1400);
    let rag_chars = plan.rag_budget.saturating_mul(4);
    let clean_rag = sanitize_context_for_prompt(rag_block);
    let clean_macro = sanitize_context_for_prompt(macro_summary);
    let has_rag = !clean_rag.trim().is_empty();
    let has_macro = !clean_macro.trim().is_empty();
    let has_docs = !doc_names.trim().is_empty();

    match plan.intent {
        ResponseIntent::SummarizeSynthesize => {
            let mut body = String::new();
            body.push_str("User: Write a clear, thorough, well-structured summary grounded strictly in the context below. Organize it with a concise overview paragraph, bulleted key points, and practical takeaways.\n\n");
            if has_macro {
                body.push_str(&format!(
                    "Overview:\n{}\n\n",
                    synth_clip_chars(clean_macro.trim(), 850)
                ));
            }
            if has_rag {
                let hdr = if has_docs {
                    format!("Source Excerpts ({})", doc_names.trim())
                } else {
                    "Relevant Context".to_string()
                };
                body.push_str(&format!(
                    "{}:\n{}\n\n",
                    hdr,
                    synth_clip_chars(clean_rag.trim(), rag_chars)
                ));
            }
            body.push_str(&format!("Request: {}\n\nAssistant:", user_clipped));
            body
        }
        ResponseIntent::ExplainAnalyze => {
            let mut body = String::new();
            body.push_str("User: Give a thorough, intelligent, multi-paragraph answer addressing every part of the question clearly.\n\n");
            if has_macro {
                body.push_str(&format!(
                    "Background:\n{}\n\n",
                    synth_clip_chars(clean_macro.trim(), 600)
                ));
            }
            if has_rag {
                let hdr = if has_docs {
                    format!("Document Context ({})", doc_names.trim())
                } else {
                    "Context".to_string()
                };
                body.push_str(&format!(
                    "{}:\n{}\n\n",
                    hdr,
                    synth_clip_chars(clean_rag.trim(), rag_chars)
                ));
            }
            body.push_str(&format!("Question: {}\n\nAssistant:", user_clipped));
            body
        }
        ResponseIntent::QuickChat | ResponseIntent::DirectFact => {
            if has_rag {
                let hdr = if has_docs {
                    format!("Based on ({})", doc_names.trim())
                } else {
                    "Context".to_string()
                };
                format!(
                    "User: {}:\n{}\n\nQuestion: {}\n\nAssistant:",
                    hdr,
                    synth_clip_chars(clean_rag.trim(), rag_chars),
                    user_clipped
                )
            } else {
                format!("User: {}\n\nAssistant:", user_clipped)
            }
        }
    }
}

/// Expands the rolling discussion digest up to `720` chars retaining distinct topic bullets.
pub fn update_rich_rolling_summary(prev_summary: &str, user_msg: &str, reply: &str) -> String {
    let u = synth_clip_chars(&user_msg.split_whitespace().collect::<Vec<_>>().join(" "), 100);
    let r = synth_clip_chars(&reply.split_whitespace().collect::<Vec<_>>().join(" "), 150);
    let entry = format!("Q:{} -> A:{}", u, r);
    if prev_summary.trim().is_empty() {
        return synth_clip_chars(&entry, 720);
    }
    let mut parts: Vec<&str> = prev_summary
        .split(" | ")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    parts.push(entry.as_str());
    let mut joined = parts.join(" | ");
    while joined.chars().count() > 720 && parts.len() > 1 {
        parts.remove(0);
        joined = parts.join(" | ");
    }
    synth_clip_chars(&joined, 720)
}

/// Computes average pairwise sentence uniqueness (`0.0..=1.0`) combining lexical Jaccard
/// and `BalTrit64`/`S^3` semantic cosine similarity to catch both verbatim and paraphrase loops.
pub fn sentence_novelty_score(text: &str) -> f32 {
    let raw_sents: Vec<(String, HashSet<String>, [i8; AISAT_STATE_DIM])> = text
        .split(['.', '!', '?', '\n'])
        .filter_map(|raw| {
            let ts = extract_synth_content_terms(raw);
            if ts.len() < 3 { return None; }
            let tr = raw.trim().to_string();
            let q = aisat_encode_knowledge_packet(&tr, false).glome_q8;
            Some((tr, ts.into_iter().collect(), q))
        })
        .collect();
    if raw_sents.len() <= 1 {
        return 1.0;
    }
    let mut dup_pen = 0.0_f32;
    let mut pairs = 0usize;
    for i in 0..raw_sents.len() {
        for j in (i + 1)..raw_sents.len() {
            let inter = raw_sents[i].1.intersection(&raw_sents[j].1).count() as f32;
            let union = raw_sents[i].1.union(&raw_sents[j].1).count().max(1) as f32;
            let jac = inter / union;
            let sem = cos_q8(&raw_sents[i].2, &raw_sents[j].2);
            if jac > 0.55 {
                dup_pen += (jac - 0.55) / 0.45;
            } else if sem > 0.85 {
                dup_pen += ((sem - 0.85) / 0.15) * 0.85;
            }
            pairs += 1;
        }
    }
    let avg = if pairs > 0 { dup_pen / (pairs as f32) } else { 0.0 };
    (1.0 - avg * 2.5).clamp(0.0, 1.0)
}

/// Folds exact sampler fluency (`mean_logprob`) and DRY loop triggers into `CandidateEvalV2`.
pub fn apply_sampler_fluency_adjustment(
    eval: &mut CandidateEvalV2,
    mean_logprob: Option<f32>,
    dry_hits: u32,
    word_count: usize,
) {
    if let Some(mlp) = mean_logprob {
        if mlp.is_finite() {
            if (-2.2..=-0.15).contains(&mlp) {
                eval.score += 0.04;
            } else if mlp < -3.0 {
                eval.score -= ((mlp.abs() - 3.0) * 0.12).min(0.28);
            }
        }
    }
    if dry_hits >= 4 {
        let ratio = (dry_hits as f32) / (word_count.max(16) as f32);
        eval.score -= (0.04 + ratio * 0.30).min(0.22);
    }
}

fn split_sentences_preserve(para: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in para.chars() {
        cur.push(ch);
        if matches!(ch, '.' | '!' | '?') {
            let t = cur.trim();
            if !t.is_empty() {
                out.push(t.to_string());
            }
            cur.clear();
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

/// Deterministically removes consecutive or trailing duplicate / paraphrased sentences
/// (`cos_q8 > 0.88` or lexical Jaccard `> 0.68` on `>= 5`-word sentences) while preserving
/// clean multi-paragraph and bulleted formatting.
pub fn dedup_semantic_loops(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.len() < 40 {
        return trimmed.to_string();
    }
    let mut seen_vecs: Vec<(HashSet<String>, [i8; AISAT_STATE_DIM])> = Vec::new();
    let mut out_paras: Vec<String> = Vec::new();

    for raw_para in trimmed.split("\n\n") {
        let p_trim = raw_para.trim();
        if p_trim.is_empty() {
            continue;
        }
        // Keep bullet/numbered list lines individually checked by line.
        let is_list = p_trim.lines().all(|l| {
            let lt = l.trim_start();
            lt.starts_with("- ") || lt.starts_with("* ") || lt.bytes().next().is_some_and(|b| b.is_ascii_digit())
        }) && p_trim.contains('\n');
        let units: Vec<String> = if is_list {
            p_trim.lines().map(|l| l.trim_end().to_string()).collect()
        } else {
            split_sentences_preserve(p_trim)
        };
        let mut kept: Vec<String> = Vec::new();
        for u in units {
            let wc = u.split_whitespace().count();
            if wc < 5 {
                kept.push(u);
                continue;
            }
            let terms: HashSet<String> = extract_synth_content_terms(&u).into_iter().collect();
            let q = aisat_encode_knowledge_packet(&u, false).glome_q8;
            let mut is_dup = false;
            for (st, sq) in &seen_vecs {
                let inter = terms.intersection(st).count() as f32;
                let union = terms.union(st).count().max(1) as f32;
                let jac = inter / union;
                let sem = cos_q8(&q, sq);
                if jac > 0.68 || sem > 0.88 {
                    is_dup = true;
                    break;
                }
            }
            if !is_dup {
                seen_vecs.push((terms, q));
                kept.push(u);
            }
        }
        if !kept.is_empty() {
            out_paras.push(if is_list { kept.join("\n") } else { kept.join(" ") });
        }
    }
    if out_paras.is_empty() {
        trimmed.to_string()
    } else {
        out_paras.join("\n\n")
    }
}

fn ends_with_clean_punct(text: &str) -> bool {
    let t = text.trim_end();
    if t.is_empty() { return false; }
    t.ends_with(['.', '!', '?', '"', '\'', ')'])
}

/// 6-factor intelligence, coverage, grounding, depth/structure, critic & novelty evaluator.
#[allow(clippy::too_many_arguments)]
pub fn score_candidate_v2(
    root: &Path,
    bridge: &SharedLatentBridge,
    h2560: &[f32],
    thought: &LatentThoughtPacket64,
    plan: &ResponsePlan,
    cand_text: &str,
    rag_block: &str,
    user_msg: &str,
    base_coherence: f32,
    is_echo: bool,
) -> CandidateEvalV2 {
    let trimmed = cand_text.trim();
    if trimmed.is_empty() {
        return CandidateEvalV2 { score: -1.0, ..Default::default() };
    }
    if base_coherence < 0.35 {
        return CandidateEvalV2 { score: -1.0 + base_coherence, ..Default::default() };
    }

    // 1. Query-aspect coverage
    let q_terms = extract_synth_content_terms(user_msg);
    let cand_low = trimmed.to_ascii_lowercase();
    let aspect_cov = if q_terms.is_empty() {
        1.0
    } else {
        let hit = q_terms.iter().filter(|t| cand_low.contains(t.as_str())).count();
        (hit as f32) / (q_terms.len() as f32)
    };

    // 2. Grounding + CausalMemory nogood penalty
    let mut cm_st = cm_load_store(root);
    let nogood_hit = cm_check_nogood(&mut cm_st, "chat", trimmed).is_some();
    let grounding = if !rag_block.trim().is_empty() {
        0.70 * lexical_overlap_score(rag_block, trimmed) + 0.30 * aspect_cov
    } else {
        aspect_cov
    };

    // 3. Complexity-matched depth & clean multi-paragraph structure
    let words = trimmed.split_whitespace().count();
    let target_w = plan.min_target_words.max(24) as f32;
    let depth_raw = ((words as f32) / target_w).clamp(0.15, 1.0);
    let has_struct = trimmed.contains("\n\n") || trimmed.contains("\n- ") || trimmed.contains("\n* ");
    let struct_bonus = if plan.prefer_structured && has_struct && words >= 35 { 0.08 } else { 0.0 };
    let complete_ending = ends_with_clean_punct(trimmed) || words <= 5;
    let trunc_pen = if !complete_ending && words >= 10 { 0.18 } else { 0.0 };

    // 4. POSSM latent critic alignment
    let z64 = bridge.project_rwkv_to_64(h2560);
    let critic = bridge.score_latent_critic(&z64, thought);

    // 5. Combined 3-gram + sentence-level novelty decay
    let sent_nov = sentence_novelty_score(trimmed);
    let novelty = 0.55 * base_coherence + 0.45 * sent_nov;

    // 6. Hard safety/artifact penalties
    let echo_pen = if is_echo { 0.90 } else { 0.0 };
    let artifact_pen = if trimmed.contains("Assistant:")
        || trimmed.contains("User:")
        || trimmed.ends_with('-')
    {
        0.90
    } else {
        0.0
    };
    let nogood_pen = if nogood_hit { 0.35 } else { 0.0 };

    let score = if plan.prefer_structured {
        0.24 * critic
            + 0.24 * grounding
            + 0.16 * aspect_cov
            + 0.18 * depth_raw
            + 0.18 * novelty
            + struct_bonus
            - trunc_pen
            - echo_pen
            - artifact_pen
            - nogood_pen
    } else {
        0.40 * critic + 0.25 * grounding + 0.35 * novelty - trunc_pen - echo_pen - artifact_pen - nogood_pen
    };

    CandidateEvalV2 {
        score,
        aspect_coverage: aspect_cov,
        sentence_novelty: sent_nov,
        nogood_hit,
        complete_ending,
    }
}

/// Detects whether an `ExplainAnalyze` or `SummarizeSynthesize` reply stopped too early or
/// skipped major sub-topics, returning a concise continuation cue for `O(delta)` WKV completion.
pub fn needs_continuation(
    plan: &ResponsePlan,
    user_msg: &str,
    reply: &str,
    eval: &CandidateEvalV2,
) -> Option<String> {
    if !plan.allow_continuation {
        return None;
    }
    let words = reply.split_whitespace().count();
    let q_terms = extract_synth_content_terms(user_msg);
    let r_low = reply.to_ascii_lowercase();
    let missed: Vec<String> = q_terms
        .into_iter()
        .filter(|t| !r_low.contains(t.as_str()))
        .take(4)
        .collect();

    if !eval.complete_ending && words >= 16 {
        return Some(" ".to_string());
    }
    if words < plan.min_target_words.saturating_mul(2) / 3 {
        if !missed.is_empty() {
            return Some(format!(
                "\n\nAdditionally, covering {}:",
                missed.join(", ")
            ));
        }
        return Some("\n\nIn more detail:".to_string());
    }
    if eval.aspect_coverage < 0.60 && !missed.is_empty() {
        return Some(format!(
            "\n\nRegarding {}:",
            missed.join(", ")
        ));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper_rwkv_lm_bridge::lt_load_or_init_bridge;

    #[test]
    fn response_plan_routes_all_four_intents() {
        let q = classify_response_plan("hi", false, false, false);
        assert_eq!(q.intent, ResponseIntent::QuickChat);
        assert_eq!(q.outline_tokens, 0);

        let f = classify_response_plan("What port is my server on?", false, false, false);
        assert_eq!(f.intent, ResponseIntent::DirectFact);
        assert!(f.max_tokens >= 320);

        let e = classify_response_plan("Explain how ray tracing works in detail and compare BVH depth.", false, true, false);
        assert_eq!(e.intent, ResponseIntent::ExplainAnalyze);
        assert!(e.max_tokens >= 768 && e.outline_tokens >= 48);

        let s = classify_response_plan("Summarize the key points of this attached PDF", true, false, false);
        assert_eq!(s.intent, ResponseIntent::SummarizeSynthesize);
        assert!(s.max_tokens >= 832 && s.outline_tokens >= 64 && s.rag_top_k >= 12);
    }

    #[test]
    fn critic_v2_prefers_structured_complete_summary_over_stub_and_repetition() {
        let dir = std::env::temp_dir().join(format!("hrwkv_synth_c2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let br = lt_load_or_init_bridge(&dir);
        let thought = LatentThoughtPacket64 {
            glome_vec: [0.125; AISAT_STATE_DIM],
            trit_sig: stackc::altbt_swar::BalTrit64::new(0, 0),
            confidence: 0.8,
            conflict_bits: 0,
            loops_executed: 2,
            ponder_steps_rec: 3,
            bank_logits: [[0.0; 16]; 4],
            rag_prior_hits: 3,
            latency_us: 10.0,
        };
        let h2560 = vec![0.02_f32; 2560];
        let plan = classify_response_plan("Summarize caching, latency, and throughput.", false, false, false);
        let rag = "Caching reduces disk reads. Latency drops with local rings. Throughput rises with batching.";

        let stub = "Caching improves speed.";
        let rich = "Caching, latency, and throughput all work together in a modern pipeline.\n\n\
            - Caching cuts repeated disk reads by holding hot blocks in memory.\n\
            - Latency drops sharply when local ring buffers avoid extra host copies.\n\
            - Throughput increases as batch scheduling keeps the GPU fully fed.\n\n\
            Overall, combining smart caching with low-overhead batching yields the strongest balance of responsiveness and capacity.";
        let rep = "Caching helps speed and latency. Caching helps speed and latency. Caching helps speed and latency. Caching helps speed and latency.";
        let cut = "Caching, latency, and throughput all depend on memory bandwidth and carefully tuned batch sizes across";

        let e_stub = score_candidate_v2(&dir, &br, &h2560, &thought, &plan, stub, rag, "Summarize caching, latency, and throughput.", 0.75, false);
        let e_rich = score_candidate_v2(&dir, &br, &h2560, &thought, &plan, rich, rag, "Summarize caching, latency, and throughput.", 0.95, false);
        let e_rep = score_candidate_v2(&dir, &br, &h2560, &thought, &plan, rep, rag, "Summarize caching, latency, and throughput.", 0.50, false);
        let e_cut = score_candidate_v2(&dir, &br, &h2560, &thought, &plan, cut, rag, "Summarize caching, latency, and throughput.", 0.85, false);

        assert!(e_rich.score > e_stub.score, "rich ({}) must beat stub ({})", e_rich.score, e_stub.score);
        assert!(e_rich.score > e_rep.score, "rich ({}) must beat repetitive ({})", e_rich.score, e_rep.score);
        assert!(e_rich.score > e_cut.score, "rich ({}) must beat truncated ({})", e_rich.score, e_cut.score);
        assert!(needs_continuation(&plan, "Summarize caching, latency, and throughput.", stub, &e_stub).is_some());
        assert!(needs_continuation(&plan, "Summarize caching, latency, and throughput.", rich, &e_rich).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn possm_fusion_returns_finite_normalized_vectors() {
        let dir = std::env::temp_dir().join(format!("hrwkv_synth_p_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let br = lt_load_or_init_bridge(&dir);
        let mut thought = LatentThoughtPacket64 {
            glome_vec: synth_domain_vec64("query", 1),
            trit_sig: stackc::altbt_swar::BalTrit64::new(0, 0),
            confidence: 0.8,
            conflict_bits: 0,
            loops_executed: 2,
            ponder_steps_rec: 3,
            bank_logits: [[0.0; 16]; 4],
            rag_prior_hits: 4,
            latency_us: 10.0,
        };
        let rag_c = synth_domain_vec64("rag", 2);
        let res = fuse_thought_with_sfb_possm(&dir, &br, &mut thought, 4, &rag_c, None, 3);
        assert_eq!(res.branch_steers.len(), 3);
        assert!(thought.glome_vec.iter().all(|v| v.is_finite()));
        assert!(res.skip_bus.bound_count >= 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_hygiene_strips_internal_prefixes_and_dedups_loops() {
        let dirty = "doc_skel:report.pdf: Opening summary.\nweb:Optical Flow: Motion vectors across frames.\nsec_4k: Earlier section.";
        let clean = sanitize_context_for_prompt(dirty);
        assert!(!clean.contains("doc_skel:") && !clean.contains("web:") && !clean.contains("sec_4k:"));
        assert!(clean.contains("Opening summary.") && clean.contains("Motion vectors across frames."));

        let looped = "Optical flow estimates pixel motion between consecutive video frames accurately.\n\n\
            CUDA ring buffers eliminate redundant host-to-device memory copies during encoding.\n\n\
            Optical flow estimates pixel motion between consecutive video frames accurately.";
        let pruned = dedup_semantic_loops(looped);
        assert_eq!(pruned.matches("Optical flow estimates pixel motion").count(), 1);
        assert!(pruned.contains("CUDA ring buffers eliminate redundant"));

        let mut ev_good = CandidateEvalV2 { score: 0.70, ..Default::default() };
        let mut ev_bad = CandidateEvalV2 { score: 0.70, ..Default::default() };
        apply_sampler_fluency_adjustment(&mut ev_good, Some(-1.1), 0, 80);
        apply_sampler_fluency_adjustment(&mut ev_bad, Some(-3.8), 10, 80);
        assert!(ev_good.score > ev_bad.score);

        let mut prof = UserInfoFlowProfile::default();
        prof.turns_observed = 3;
        let nat = natural_profile_instruction(&prof);
        assert!(nat.starts_with("Please respond") && !nat.contains("User style:"));
    }
}
