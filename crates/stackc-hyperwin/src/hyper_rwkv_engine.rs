//! HyperRWKV — Fixed-Window Prompt Builder, Latent-Space Thinking & 3-Tier Continual Learning.
//!
//! Pairs Deep Calc's `Lm4ClusterState` + `SharedLatentBridge` (`S^3` 64-D blackboard) with the
//! isolated second `RWKV-7 3B (BT7M0007)` GPU engine for silent continuous latent pondering,
//! orthogonal branch generation + critic/RAG scoring, and continual learning across discussions.

use std::collections::HashSet;
use std::path::Path;

use stackc::deep_io::now_secs;
use stackc::hyperfocal::hf_asinh_fast_f32;

use crate::hyper_rwkv_assist::{
    assist_bot_infer_for_chat, record_rwkv_tps, train_and_judge_assist_bot,
    HYPER_RWKV_ASSIST_MEM_CAP_BYTES,
};
use crate::hyper_rwkv_lm_bridge::{
    lm4_shared_latent_think, load_or_seed_lm4, lt_load_or_init_bridge, lt_save_bridge,
    lt_train_bridge_and_ties, reload_cached_rwkv7_coder_lora, rwkv7_native_advance_state_bytes,
    rwkv7_native_continue_chat_from_state, rwkv7_native_extract_hidden_and_logits,
    rwkv7_native_latent_chat_generate_rich, rwkv7_native_latent_chat_generate_with_state,
    rwkv7_native_tokenize_ids, rwkv_ptx_train_lora_step, rwkv_tr_load_or_init_lora,
    rwkv_tr_save_lora, save_lm4_checkpoint, SfbBarrierField, StoredLatentThought,
    AISAT_STATE_DIM, LT_DIM, RWKV_TR_HIDDEN_DIM, RWKV_TR_LORA_RANK, RWKV_TR_VOCAB_HEAD,
};
use crate::hyper_rwkv_mem16m::{
    build_active_state_seed_text, delete_thread_wkv_state, load_thread_16m_stats,
    load_thread_wkv_state, recall_16m_coherent_before, record_assistant_turn_16m,
    record_user_turn_16m, save_thread_wkv_state, Recall16mResult, HYPER_RWKV_16M_MAX_TOKENS,
    HYPER_RWKV_16M_RAG_BUDGET,
};
use crate::hyper_rwkv_memory::{
    consolidate_discussion_turn, consolidate_web_knowledge_with_cap,
    ingest_text_into_chat_with_cap, retrieve_fixed_rag, retrieve_web_enrichment, save_chat,
    ChatMessage, ChatSession, HYPER_RWKV_EXT_MEM_CAP_BYTES, HYPER_RWKV_FIXED_CTX_TOKENS,
    HYPER_RWKV_HISTORY_TOKEN_BUDGET, HYPER_RWKV_RAG_TOKEN_BUDGET,
};
use crate::hyper_rwkv_profile::{
    extract_phrase_concepts, fetch_public_knowledge_card, frontier_is_fresh,
    frontier_record_fetch, load_learn_frontier, load_user_flow_profile, observe_user_flow_turn,
    record_web_topic_wormhole, save_learn_frontier, UserInfoFlowProfile, DEFAULT_FRONTIER_TTL_SECS,
};
use crate::hyper_rwkv_setup::init_isolated_rwkv_vault;
use crate::hyper_rwkv_synth::{
    apply_sampler_fluency_adjustment, apply_user_flow_to_plan, build_intent_user_turn,
    classify_response_plan, dedup_semantic_loops, fuse_thought_with_profile_possm,
    inject_profile_cue_into_turn, natural_profile_instruction, needs_continuation,
    score_candidate_v2, topic_glome_similarity, update_rich_rolling_summary, ResponsePlan,
    SYNTH_SKIP_KEY_QUERY,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatentThinkMode {
    Auto,
    Deep,
    Fast,
    Off,
}

impl Default for LatentThinkMode {
    fn default() -> Self {
        Self::Auto
    }
}

impl LatentThinkMode {
    pub fn cycle_think_mode(self) -> Self {
        match self {
            Self::Auto => Self::Deep,
            Self::Deep => Self::Fast,
            Self::Fast => Self::Off,
            Self::Off => Self::Auto,
        }
    }

    pub fn next(self) -> Self { self.cycle_think_mode() }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "AUTO",
            Self::Deep => "DEEP",
            Self::Fast => "FAST",
            Self::Off => "OFF",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "deep" => Self::Deep,
            "fast" => Self::Fast,
            "off" | "none" => Self::Off,
            _ => Self::Auto,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LatentReplyReport {
    pub reply: String,
    pub ponder_steps: usize,
    pub branches_scored: usize,
    pub winner_score: f32,
    pub rag_hits: usize,
    pub last_cos: f32,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub vram_mb: f64,
    pub prompt_tokens: usize,
    pub critic_acc: f32,
    pub ponder_kl: f32,
    pub lora_step: u32,
    pub assist_stage: String,
    pub assist_ready: bool,
    pub assist_tps: f64,
    pub ctx16m_tokens: u64,
    pub wkv_state_live: bool,
    pub superseded_facts: usize,
    pub meta_line: String,
}

#[derive(Clone, Debug, Default)]
pub struct OnlineLearnReport {
    pub pairs_used: usize,
    pub lora_step: u32,
    pub lora_used_gpu: bool,
    pub lora_nll: f32,
    pub lora_kl: f32,
    pub reloaded_on_gpu: bool,
    pub summary: String,
}

fn estimate_tokens(root: &Path, text: &str) -> usize {
    if let Some(ids) = rwkv7_native_tokenize_ids(root, text) {
        ids.len()
    } else {
        (text.len() + 3) / 4
    }
}

fn clip_to_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

/// Normalizes casual short chat prompts for RWKV-7 G1's native tokenizer/training distribution
/// (expands chat shorthand like `u`/`dos`, capitalizes the opening letter, and adds `?`/`!`).
/// Leaves code-heavy or multi-line messages untouched. Only fed to the model/WKV state; the
/// transcript and 16M fact index keep the user's original text verbatim.
pub fn normalize_prompt_for_rwkv(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains('\n')
        || trimmed.contains('{')
        || trimmed.contains(';')
        || trimmed.len() > 280
    {
        return trimmed.to_string();
    }
    let mut out_words: Vec<String> = Vec::new();
    for tok in trimmed.split_whitespace() {
        let trim_end = tok
            .rfind(|c: char| c.is_ascii_alphanumeric())
            .map(|i| i + 1)
            .unwrap_or(tok.len());
        let (core, punct) = tok.split_at(trim_end);
        let mapped = match core.to_ascii_lowercase().as_str() {
            "u" => "you",
            "ur" => "your",
            "r" => "are",
            "im" => "I'm",
            "dont" => "don't",
            "cant" => "can't",
            "wont" => "won't",
            "dos" => "DOS",
            "os" => "OS",
            "cpu" => "CPU",
            "gpu" => "GPU",
            "ram" => "RAM",
            "pdf" => "PDF",
            "ai" => "AI",
            _ => core,
        };
        out_words.push(format!("{}{}", mapped, punct));
    }
    if out_words.is_empty() {
        return trimmed.to_string();
    }
    let mut s = out_words.join(" ");
    if let Some(first) = s.get_mut(0..1) {
        if first.bytes().next().is_some_and(|b| b.is_ascii_lowercase()) {
            first.make_ascii_uppercase();
        }
    }
    if !s.ends_with(['.', '?', '!']) {
        let first_low = out_words[0]
            .trim_matches(|c: char| !c.is_ascii_alphanumeric())
            .to_ascii_lowercase();
        if matches!(
            first_low.as_str(),
            "what" | "who" | "where" | "when" | "why" | "how" | "is" | "are"
                | "can" | "could" | "do" | "does" | "did" | "will" | "would" | "should"
        ) {
            s.push('?');
        } else if out_words.len() <= 2
            && matches!(first_low.as_str(), "hi" | "hello" | "hey" | "yo" | "greetings")
        {
            s.push('!');
        }
    }
    s
}

/// Builds a strict `<= HYPER_RWKV_FIXED_CTX_TOKENS` (`2048`-token) prompt in RWKV-7 G1's native
/// `User: ...\n\nAssistant:` dialogue format.
pub fn build_fixed_context_prompt(
    root: &Path,
    session: &ChatSession,
    user_msg: &str,
    rag_block: &str,
) -> (String, usize) {
    let sys_part = "";
    let user_clipped = clip_to_chars(user_msg.trim(), 1400);
    let cur_user = if rag_block.trim().is_empty() {
        format!("User: {}\n\nAssistant:", user_clipped)
    } else if !session.docs.is_empty() {
        let max_rag_chars = HYPER_RWKV_RAG_TOKEN_BUDGET * 4;
        let doc_names = session
            .docs
            .iter()
            .map(|d| d.file_name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "User: Based on the attached document ({}), answer the question clearly in complete sentences.\n\nDocument:\n{}\n\nQuestion: {}\n\nAssistant:",
            doc_names,
            clip_to_chars(rag_block.trim(), max_rag_chars),
            user_clipped
        )
    } else {
        let max_rag_chars = HYPER_RWKV_RAG_TOKEN_BUDGET * 4;
        format!(
            "User: Context: {}\nQuestion: {}\n\nAssistant:",
            clip_to_chars(rag_block.trim(), max_rag_chars),
            user_clipped
        )
    };

    let fixed_overhead = estimate_tokens(root, sys_part)
        + estimate_tokens(root, &cur_user)
        + 16;
    let hist_budget = HYPER_RWKV_FIXED_CTX_TOKENS
        .saturating_sub(fixed_overhead)
        .min(HYPER_RWKV_HISTORY_TOKEN_BUDGET);

    let mut chosen_rev: Vec<String> = Vec::new();
    let mut hist_used = 0usize;
    let mut truncated_earlier = false;
    for m in session.messages.iter().rev() {
        if m.role != "user" && m.role != "assistant" {
            continue;
        }
        let role_lbl = if m.role == "user" { "User" } else { "Assistant" };
        let line = format!("{}: {}\n\n", role_lbl, clip_to_chars(m.text.trim(), 900));
        let lt = estimate_tokens(root, &line);
        if hist_used + lt > hist_budget {
            truncated_earlier = true;
            break;
        }
        hist_used += lt;
        chosen_rev.push(line);
    }
    chosen_rev.reverse();

    let mut prompt = String::with_capacity(sys_part.len() + cur_user.len() + hist_budget * 4);
    prompt.push_str(sys_part);
    if truncated_earlier && !session.rolling_summary.trim().is_empty() {
        let sum_line = format!(
            "User: Earlier summary: {}\n\nAssistant: Noted.\n\n",
            clip_to_chars(session.rolling_summary.trim(), 200)
        );
        if estimate_tokens(root, &sum_line) + fixed_overhead + hist_used <= HYPER_RWKV_FIXED_CTX_TOKENS {
            prompt.push_str(&sum_line);
        }
    }
    for ln in &chosen_rev {
        prompt.push_str(ln);
    }
    prompt.push_str(&cur_user);

    // Final hard clamp guarantee <= 2048 tokens.
    let mut toks = estimate_tokens(root, &prompt);
    while toks > HYPER_RWKV_FIXED_CTX_TOKENS && !chosen_rev.is_empty() {
        chosen_rev.remove(0);
        prompt.clear();
        prompt.push_str(sys_part);
        for ln in &chosen_rev { prompt.push_str(ln); }
        prompt.push_str(&cur_user);
        toks = estimate_tokens(root, &prompt);
    }
    (prompt, toks)
}

/// Detects implicit user feedback (`false` if correcting a previous mistake, `true` otherwise).
pub fn classify_implicit_feedback(user_msg: &str) -> bool {
    let low = user_msg.to_ascii_lowercase();
    for neg in [
        "that's wrong", "thats wrong", "you're wrong", "youre wrong",
        "no, actually", "not quite", "incorrect", "that failed", "fix your",
        "wrong answer", "mistake",
    ] {
        if low.contains(neg) {
            return false;
        }
    }
    true
}

fn norm_ascii_words(s: &str) -> String {
    s.to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Detects verbatim echoes or short non-numeric prompt fragments (e.g. `"hi" -> "hi"`,
/// `"how are u" -> "i"`, `"what is dos" -> "dos"`, `"what is a file" -> "a file"`),
/// while allowing short numeric/code answers like `"42"`, `"9090"`, or `"AURORA-77"`.
pub fn is_echo_or_fragment(user_msg: &str, reply: &str) -> bool {
    let nr = norm_ascii_words(reply);
    if nr.is_empty() {
        return true;
    }
    let has_digit = nr.bytes().any(|b| b.is_ascii_digit());
    if nr.len() < 2 && !has_digit {
        return true;
    }
    let nu = norm_ascii_words(user_msg);
    if nu.is_empty() {
        return false;
    }
    if nr == nu {
        return true;
    }
    if nr.len() < 14 && !has_digit {
        if nu.contains(&nr) {
            return true;
        }
        let u_words: Vec<&str> = nu.split_whitespace().collect();
        return nr.split_whitespace().all(|w| u_words.contains(&w));
    }
    false
}

/// Measures non-repetition coherence (`0.0..=1.0`) penalizing repeated 3-grams, hyphen chains,
/// `<think>` leakage, colon-list degeneration, short fragments, and empty outputs.
pub fn coherence_score(text: &str) -> f32 {
    if text.contains("<think") || text.contains("</think") {
        return 0.10;
    }
    let colon_lines = text
        .lines()
        .filter(|l| {
            let lt = l.trim();
            !lt.is_empty() && lt.ends_with(':')
        })
        .count();
    if colon_lines >= 3 {
        return 0.10;
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return 0.0;
    }
    if words.len() >= 4 {
        let colon_toks = words.iter().filter(|w| w.contains(':')).count();
        if (colon_toks as f32) / (words.len() as f32) >= 0.35 {
            return 0.10;
        }
    }
    if words.iter().any(|t| t.bytes().filter(|&b| b == b'-').count() >= 4) {
        return 0.15;
    }
    let non_ws = text.chars().filter(|c| !c.is_whitespace()).count();
    let alnum = text.chars().filter(|c| c.is_alphanumeric()).count();
    if non_ws >= 2 && (alnum as f32 / non_ws as f32) < 0.45 {
        return 0.05;
    }
    if words.len() < 4 {
        if text.contains(':') || text.contains('\n') {
            return 0.15;
        }
        if alnum < 2 {
            return 0.10;
        }
        if words.len() == 1 {
            return 0.72;
        }
        let first = words[0].to_ascii_lowercase();
        let all_same = words.iter().all(|w| w.eq_ignore_ascii_case(&first));
        return if all_same { 0.25 } else { 0.78 };
    }
    let mut seen: HashSet<(&str, &str, &str)> = HashSet::new();
    let total = words.len() - 2;
    let mut unique = 0usize;
    for w in words.windows(3) {
        if seen.insert((w[0], w[1], w[2])) {
            unique += 1;
        }
    }
    let uniq_ratio = unique as f32 / total.max(1) as f32;
    let len_bonus = (words.len() as f32 / 24.0).clamp(0.2, 1.0);
    (0.75 * uniq_ratio + 0.25 * len_bonus).clamp(0.0, 1.0)
}

fn build_auto_title(msg: &str) -> String {
    let flat = msg.split_whitespace().collect::<Vec<_>>().join(" ");
    let t = clip_to_chars(&flat, 42);
    if t.is_empty() { "New Chat".to_string() } else { t }
}

/// Runs Tier-3 KL-anchored Rank-16 QLoRA continual learning on recent verified `(prompt, reply)` pairs.
pub fn consolidate_online_learning_now(
    root: &Path,
    session: &ChatSession,
) -> Result<OnlineLearnReport, String> {
    init_isolated_rwkv_vault(root)?;
    let mut lora = rwkv_tr_load_or_init_lora(root);
    let mut pairs: Vec<(Vec<f32>, Vec<f32>, u32)> = Vec::new();

    for w in session.messages.windows(2).rev().take(6) {
        if w[0].role != "user" || w[1].role != "assistant" {
            continue;
        }
        let p = format!("User: {}\n\nAssistant: ", clip_to_chars(&w[0].text, 300));
        if let Some((h, logits, ptoks)) = rwkv7_native_extract_hidden_and_logits(root, &p) {
            let reply_tok = rwkv7_native_tokenize_ids_first(root, &w[1].text)
                .or_else(|| ptoks.last().copied())
                .unwrap_or(11);
            pairs.push((h, logits, reply_tok));
        }
    }
    if pairs.is_empty() {
        return Ok(OnlineLearnReport {
            lora_step: lora.step,
            lora_nll: lora.val_nll,
            lora_kl: lora.anchor_kl,
            summary: "No discussion pairs ready yet for Rank-16 QLoRA update.".to_string(),
            ..Default::default()
        });
    }

    let (d, r, k) = (RWKV_TR_HIDDEN_DIM, RWKV_TR_LORA_RANK, RWKV_TR_VOCAB_HEAD);
    let batch = pairs.len();
    let mut x = vec![0.0_f32; batch * d];
    let mut base_y = vec![0.0_f32; batch * k];
    let mut anchor_probs = vec![0.0_f32; batch * k];
    let mut targets = vec![0usize; batch];
    let mut tok_slots = lora.tok_ids.clone();
    if tok_slots.len() != k {
        tok_slots = (1..=(k as u32)).collect();
    }
    for (bi, (h, logits, tid)) in pairs.iter().enumerate() {
        let len_c = h.len().min(d);
        x[bi * d..bi * d + len_c].copy_from_slice(&h[..len_c]);
        let slot = if let Some(pos) = tok_slots.iter().position(|&t| t == *tid) {
            pos
        } else {
            let s = bi % k;
            tok_slots[s] = (*tid).clamp(1, (logits.len().saturating_sub(1)) as u32);
            s
        };
        targets[bi] = slot;
        let mut mx = f32::NEG_INFINITY;
        for (ki, &tk) in tok_slots.iter().enumerate() {
            let lv = logits.get(tk as usize).copied().unwrap_or(0.0);
            let safe = if lv.is_finite() { lv } else { 0.0 };
            base_y[bi * k + ki] = safe;
            if safe > mx { mx = safe; }
        }
        let mut sum = 0.0_f32;
        for ki in 0..k {
            let e = (base_y[bi * k + ki] - mx).clamp(-20.0, 20.0).exp();
            anchor_probs[bi * k + ki] = e;
            sum += e;
        }
        let inv = 1.0 / sum.max(1e-8);
        for ki in 0..k { anchor_probs[bi * k + ki] *= inv; }
    }

    let snap_a = lora.a_mat.clone();
    let snap_b = lora.b_mat.clone();
    let snap_toks = lora.tok_ids.clone();
    lora.tok_ids = tok_slots;
    let next_step = lora.step.saturating_add(1);
    let rep = rwkv_ptx_train_lora_step(
        &x,
        &mut lora.a_mat, &mut lora.m_a, &mut lora.v_a,
        &mut lora.b_mat, &mut lora.m_b, &mut lora.v_b,
        &base_y, &anchor_probs, None, &targets,
        batch, d, r, k, lora.scale, next_step, 1e-4, 0.01, 2.0, 0.0,
    );
    let mut kl_ok = rep.kl_loss.is_finite() && rep.kl_loss <= 0.02;
    if !kl_ok {
        lora.a_mat = snap_a;
        lora.b_mat = snap_b;
        lora.tok_ids = snap_toks;
        kl_ok = false;
    } else {
        lora.step = next_step;
        lora.val_nll = rep.ce_loss;
        lora.anchor_kl = rep.kl_loss;
    }
    rwkv_tr_save_lora(root, &lora)?;
    let reloaded = reload_cached_rwkv7_coder_lora(root);
    let summary = format!(
        "QLoRA step={} pairs={} gpu={} nll={:.3} kl={:.5} kept={} reloaded={}",
        lora.step, batch, rep.used_gpu, lora.val_nll, lora.anchor_kl, kl_ok, reloaded
    );
    Ok(OnlineLearnReport {
        pairs_used: batch,
        lora_step: lora.step,
        lora_used_gpu: rep.used_gpu,
        lora_nll: lora.val_nll,
        lora_kl: lora.anchor_kl,
        reloaded_on_gpu: reloaded,
        summary,
    })
}

fn rwkv7_native_tokenize_ids_first(root: &Path, text: &str) -> Option<u32> {
    let ids = rwkv7_native_tokenize_ids(root, text)?;
    ids.into_iter().find(|&id| id > 0)
}

/// Generates a grounded, latent-space reasoned reply on the isolated second RWKV-7 `BT7M0007`.
/// Continuous learning (`shared_latent_think` training + periodic Rank-16 QLoRA) ONLY runs when
/// `continuous_learning_on` is explicitly toggled ON by the user.
pub fn generate_latent_reply(
    root: &Path,
    session: &mut ChatSession,
    user_msg: &str,
    mode: LatentThinkMode,
    on_status: &mut dyn FnMut(&str),
) -> Result<LatentReplyReport, String> {
    generate_latent_reply_with_opts(root, session, user_msg, mode, false, on_status)
}

#[allow(clippy::too_many_arguments)]
fn gather_rag_and_web_context(
    root: &Path,
    session: &ChatSession,
    clean_msg: &str,
    plan: &ResponsePlan,
    user_profile: &UserInfoFlowProfile,
    pre_chunk_count: usize,
    continuous_learning_on: bool,
    on_status: &mut dyn FnMut(&str),
) -> (Recall16mResult, String, usize, [f32; AISAT_STATE_DIM]) {
    on_status("Retrieving 16M-token coherent memory (BalTrit64 + BM25 + MMR + SAT gate)...");
    let r16 = recall_16m_coherent_before(
        root,
        &session.id,
        clean_msg,
        plan.rag_top_k,
        plan.rag_budget.max(HYPER_RWKV_16M_RAG_BUDGET),
        Some(pre_chunk_count),
    );
    let fallback_rag =
        if r16.hits.is_empty() && (!session.docs.is_empty() || r16.scanned_chunks == 0) {
            Some(retrieve_fixed_rag(
                root,
                &session.id,
                clean_msg,
                plan.rag_top_k.min(8),
                HYPER_RWKV_RAG_TOKEN_BUDGET,
            ))
        } else {
            None
        };
    let (mut rag_block, mut rag_hits_count, rag_consensus) = if !r16.hits.is_empty() {
        (r16.prompt_block.clone(), r16.hits.len(), r16.consensus_glome64)
    } else if let Some(ref fr) = fallback_rag {
        (fr.prompt_block.clone(), fr.hits.len(), fr.consensus_glome64)
    } else {
        (String::new(), 0, [0.0; AISAT_STATE_DIM])
    };
    // Stage 3: Live global web enrichment (chat_hash == 0) only on non-casual, non-document chats
    // with zero cross-thread chat/document leakage.
    let mut web_hits_count = 0usize;
    if session.docs.is_empty() && plan.intent != crate::hyper_rwkv_synth::ResponseIntent::QuickChat {
        let wr = retrieve_web_enrichment(
            root,
            clean_msg,
            Some(&user_profile.profile_glome64),
            3,
            512,
        );
        if !wr.hits.is_empty() {
            web_hits_count = wr.hits.len();
            rag_hits_count = rag_hits_count.saturating_add(web_hits_count);
            if rag_block.trim().is_empty() {
                rag_block = wr.prompt_block;
            } else {
                rag_block.push_str("\nBackground Knowledge:\n");
                rag_block.push_str(&wr.prompt_block);
            }
        }
    }
    // Optional fast knowledge-gap lookup when Continuous Learning is ON and local recall missed.
    if continuous_learning_on
        && session.docs.is_empty()
        && plan.intent != crate::hyper_rwkv_synth::ResponseIntent::QuickChat
        && rag_hits_count == 0
        && web_hits_count == 0
    {
        if let Some(gap_topic) = extract_phrase_concepts(clean_msg, 1).into_iter().next() {
            let mut frontier = load_learn_frontier(root);
            let now_ts = now_secs();
            let blocked = user_profile
                .blocked_topics
                .iter()
                .any(|b| !b.is_empty() && gap_topic.to_ascii_lowercase().contains(b.as_str()));
            if !blocked
                && !frontier_is_fresh(&frontier, &gap_topic, now_ts, DEFAULT_FRONTIER_TTL_SECS)
            {
                let no_cancel = std::sync::atomic::AtomicBool::new(false);
                if let Ok(Some(card)) =
                    fetch_public_knowledge_card(&gap_topic, false, 3, &no_cancel)
                {
                    let _ = consolidate_web_knowledge_with_cap(
                        root,
                        &card.title,
                        &card.extract,
                        HYPER_RWKV_EXT_MEM_CAP_BYTES,
                    );
                    frontier_record_fetch(&mut frontier, &gap_topic, "", &card.source, 0.80, now_ts);
                    let _ = save_learn_frontier(root, &frontier);
                    if let Some(top_dom) = user_profile.interests.first() {
                        record_web_topic_wormhole(root, &top_dom.phrase, &card.title, 0.68);
                    }
                    rag_hits_count = 1;
                    rag_block = format!(
                        "web:{}: {}",
                        card.title,
                        clip_to_chars(&card.extract, 650)
                    );
                }
            }
        }
    }
    (r16, rag_block, rag_hits_count, rag_consensus)
}

#[allow(clippy::too_many_arguments)]
fn persist_wkv_and_16m_turn(
    root: &Path,
    session_id: &str,
    base_wkv: Option<&(Vec<u8>, u64)>,
    r16_total_tokens: u64,
    wkv_was_live: bool,
    clean_msg: &str,
    prompt_msg: &str,
    final_reply: &str,
    reply_coh: f32,
    bad_echo: bool,
    best_sc: f32,
    is_quick_chat: bool,
    superseded_now: usize,
) -> (bool, u64) {
    let coherent_reply = reply_coh >= 0.45 && !bad_echo;
    // Strict WKV poisoning gate: never bake an echo, fragment, tag leak, colon-stub, or low-score reply into .wkvstate.
    let wkv_coherent = reply_coh >= 0.65
        && !bad_echo
        && best_sc >= 0.30
        && !final_reply.contains("<think")
        && !final_reply.contains("</think")
        && (final_reply.split_whitespace().count() >= 3 || is_quick_chat);

    let mut wkv_saved = wkv_was_live;
    let mut delta_toks_u64 = ((clean_msg.len() + final_reply.len() + 6) / 4) as u64;
    if wkv_coherent || superseded_now > 0 {
        let clean_turn = format!(
            "User: {}\n\nAssistant: {}\n\n",
            clip_to_chars(prompt_msg, 1400),
            clip_to_chars(final_reply, 2400)
        );
        let (seed_base, advance_text) = if superseded_now > 0 {
            let seed = build_active_state_seed_text(root, session_id, 1800);
            let clean_seed = if seed.trim().is_empty() {
                format!(
                    "User: {}\n\nAssistant: Noted.\n\n",
                    clip_to_chars(clean_msg, 1200)
                )
            } else {
                seed
            };
            (None, clean_seed)
        } else {
            (base_wkv.map(|(b, _)| b.as_slice()), clean_turn)
        };
        if let Some((new_st, dt)) =
            rwkv7_native_advance_state_bytes(root, seed_base, &advance_text)
        {
            delta_toks_u64 = dt as u64;
            let new_total = if superseded_now > 0 {
                r16_total_tokens.max(delta_toks_u64)
            } else {
                base_wkv
                    .map(|(_, t)| *t)
                    .unwrap_or(0)
                    .saturating_add(delta_toks_u64)
            }
            .min(HYPER_RWKV_16M_MAX_TOKENS);
            if save_thread_wkv_state(root, session_id, &new_st, new_total).is_ok() {
                wkv_saved = true;
            }
        }
    }
    let est_added = ((clean_msg.len() + final_reply.len() + 6) / 4) as u64;
    let extra_delta = if superseded_now > 0 {
        0
    } else {
        delta_toks_u64.saturating_sub(est_added)
    };
    let total_ctx16m_tokens = record_assistant_turn_16m(
        root,
        session_id,
        final_reply,
        coherent_reply && superseded_now == 0,
        extra_delta,
    )
    .unwrap_or(r16_total_tokens);
    (wkv_saved, total_ctx16m_tokens)
}

#[allow(clippy::too_many_arguments)]
fn build_turn_prompt_and_wkv(
    root: &Path,
    session: &ChatSession,
    clean_msg: &str,
    prompt_msg: &str,
    plan: &ResponsePlan,
    rag_block: &str,
    macro_sum: &str,
    doc_names: &str,
    profile_cue: &str,
    superseded_now: usize,
) -> (Option<(Vec<u8>, u64)>, bool, String, usize) {
    let last_user_text = session
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.text.as_str());
    let last_asst_text = session
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "assistant")
        .map(|m| m.text.as_str());
    let topic_shifted = if let Some(lu) = last_user_text {
        clean_msg.split_whitespace().count() >= 4
            && lu.split_whitespace().count() >= 4
            && topic_glome_similarity(clean_msg, lu) < 0.22
    } else {
        false
    };
    let prev_low_coh = last_asst_text.is_some_and(|la| coherence_score(la) < 0.52);
    let base_wkv = if !session.messages.is_empty()
        && superseded_now == 0
        && !topic_shifted
        && !prev_low_coh
    {
        load_thread_wkv_state(root, &session.id)
    } else {
        None
    };
    let wkv_was_live = base_wkv.is_some();
    let (prompt, prompt_tokens) = if wkv_was_live {
        let p = inject_profile_cue_into_turn(
            &build_intent_user_turn(plan, prompt_msg, rag_block, macro_sum, doc_names),
            profile_cue,
        );
        let pt = estimate_tokens(root, &p);
        (p, pt)
    } else if superseded_now > 0 {
        let seed = build_active_state_seed_text(root, &session.id, 1800);
        let turn = inject_profile_cue_into_turn(
            &build_intent_user_turn(plan, prompt_msg, rag_block, macro_sum, doc_names),
            profile_cue,
        );
        let p = format!("{}{}", seed, turn);
        let pt = estimate_tokens(root, &p);
        (p, pt)
    } else if matches!(
        plan.intent,
        crate::hyper_rwkv_synth::ResponseIntent::SummarizeSynthesize
            | crate::hyper_rwkv_synth::ResponseIntent::ExplainAnalyze
    ) {
        let turn = inject_profile_cue_into_turn(
            &build_intent_user_turn(plan, prompt_msg, rag_block, macro_sum, doc_names),
            profile_cue,
        );
        let (hist_prompt, _) = build_fixed_context_prompt(root, session, prompt_msg, "");
        let hist_prefix = hist_prompt
            .rsplit_once("User:")
            .map(|(pre, _)| pre)
            .unwrap_or("");
        let p = format!("{}{}", hist_prefix, turn);
        let pt = estimate_tokens(root, &p);
        if pt <= HYPER_RWKV_FIXED_CTX_TOKENS + 256 {
            (p, pt)
        } else {
            let pt_only = estimate_tokens(root, &turn);
            (turn, pt_only)
        }
    } else {
        build_fixed_context_prompt(root, session, prompt_msg, rag_block)
    };
    (base_wkv, wkv_was_live, prompt, prompt_tokens)
}

#[allow(clippy::too_many_arguments)]
fn append_and_save_chat_turn(
    root: &Path,
    session: &mut ChatSession,
    clean_msg: &str,
    final_reply: &str,
    meta_line: &str,
    rag_hits_count: usize,
    decode_tps: f64,
    pos_fb: bool,
    best_sc: f32,
) -> Result<(), String> {
    let now = now_secs();
    if session.messages.is_empty() && (session.title == "New Chat" || session.title.is_empty()) {
        session.title = build_auto_title(clean_msg);
    }
    session.messages.push(ChatMessage {
        role: "user".into(),
        text: clean_msg.to_string(),
        ts: now,
        latent_meta: String::new(),
        rag_hits: 0,
    });
    let reply_toks = ((final_reply.len() + 3) / 4).max(1) as u64;
    let dec_secs = if decode_tps > 1e-3 {
        (reply_toks as f64) / decode_tps
    } else {
        0.0
    };
    if dec_secs > 1e-5 {
        record_rwkv_tps(root, reply_toks, dec_secs);
    }
    session.messages.push(ChatMessage {
        role: "assistant".into(),
        text: final_reply.to_string(),
        ts: now,
        latent_meta: meta_line.to_string(),
        rag_hits: rag_hits_count as u32,
    });
    session.rolling_summary =
        update_rich_rolling_summary(&session.rolling_summary, clean_msg, final_reply);
    let _ = observe_user_flow_turn(root, clean_msg, final_reply, pos_fb, best_sc.max(0.0));
    session.updated_ts = now;
    save_chat(root, session)
}

#[allow(clippy::too_many_arguments)]
fn try_unpondered_fallback(
    root: &Path,
    plan: &ResponsePlan,
    prompt_msg: &str,
    rag_block: &str,
    macro_sum: &str,
    doc_names: &str,
    clean_msg: &str,
    max_toks: usize,
    lora_on: bool,
) -> Option<(String, f32)> {
    let fb_prompt = build_intent_user_turn(plan, prompt_msg, rag_block, macro_sum, doc_names);
    let fb_out = rwkv7_native_latent_chat_generate_with_state(
        root,
        &fb_prompt,
        0,
        |_, _| Vec::new(),
        &[],
        max_toks,
        0.65,
        lora_on,
        None,
    )?;
    let fb_clean = fb_out.candidates.first()?.trim();
    let fb_coh = coherence_score(fb_clean);
    let fb_echo = is_echo_or_fragment(clean_msg, fb_clean);
    if !fb_clean.is_empty() && !fb_echo && fb_coh >= 0.45 {
        Some((fb_clean.to_string(), fb_coh))
    } else {
        None
    }
}

fn format_turn_meta_line(
    intent_label: &str,
    ponder_steps: usize,
    candidates: usize,
    aspect_coverage: f32,
    sentence_novelty: f32,
    win_mlp: f32,
    win_dry: u32,
    last_cos: f32,
    rag_hits_count: usize,
    prompt_tokens: usize,
    total_ctx16m_tokens: u64,
    wkv_saved: bool,
    decode_tps: f64,
    best_sc: f32,
    assist_stage: &str,
) -> String {
    format!(
        "int={} | ponder={} | br={} | cov={:.0}% | nov={:.0}% | lp={:.2} | dry={} | cos={:.3} | rag={} | ctx={} | ctx16m={}/16.7M | wkv={} | {:.1} tok/s | sc={:.2} | bot={}",
        intent_label,
        ponder_steps,
        candidates,
        aspect_coverage * 100.0,
        sentence_novelty * 100.0,
        win_mlp,
        win_dry,
        last_cos,
        rag_hits_count,
        prompt_tokens,
        total_ctx16m_tokens,
        if wkv_saved { "LIVE" } else { "NEW" },
        decode_tps,
        best_sc.max(0.0),
        assist_stage
    )
}

fn maybe_run_wkv_continuation(
    root: &Path,
    base_wkv: Option<&[u8]>,
    prompt: &str,
    final_reply: &str,
    cue: &str,
    lora_on: bool,
) -> Option<(String, f32)> {
    let pref = format!("{} {}", prompt, final_reply);
    let (cont_raw, _cst, _ctps) =
        rwkv7_native_continue_chat_from_state(root, base_wkv, &pref, cue, 256, 0.62, lora_on)?;
    let cont_trim = cont_raw.trim();
    if cont_trim.len() < 20 {
        return None;
    }
    let merged = if cue == " " {
        format!("{} {}", final_reply.trim_end(), cont_trim)
    } else {
        format!(
            "{}{}{}",
            final_reply.trim_end(),
            cue,
            if cue.ends_with(':') {
                format!(" {}", cont_trim)
            } else {
                cont_trim.to_string()
            }
        )
    };
    let m_coh = coherence_score(&merged);
    if m_coh >= 0.45 {
        Some((merged, m_coh))
    } else {
        None
    }
}

/// Generates a grounded latent-space reply with explicit opt-in `continuous_learning_on` gating.
pub fn generate_latent_reply_with_opts(
    root: &Path,
    session: &mut ChatSession,
    user_msg: &str,
    mode: LatentThinkMode,
    continuous_learning_on: bool,
    on_status: &mut dyn FnMut(&str),
) -> Result<LatentReplyReport, String> {
    init_isolated_rwkv_vault(root)?;
    let clean_msg = user_msg.trim();
    if clean_msg.is_empty() {
        return Err("Message is empty".to_string());
    }
    if clean_msg.len() > 1100 {
        on_status("Indexing long message into active chat 2 GiB memory...");
        let _ = ingest_text_into_chat_with_cap(
            root,
            &session.id,
            "user_note",
            clean_msg,
            HYPER_RWKV_EXT_MEM_CAP_BYTES,
        );
    }

    let pos_fb = classify_implicit_feedback(clean_msg);
    let is_correction = !pos_fb;
    let pre_chunk_count = load_thread_16m_stats(root, &session.id).chunk_count;
    let (superseded_now, _) =
        record_user_turn_16m(root, &session.id, clean_msg, is_correction).unwrap_or((0, 0));
    if superseded_now > 0 {
        // Purge stale facts from the GPU persistent WKV state before recall/generation.
        delete_thread_wkv_state(root, &session.id);
    }

    let mut plan = classify_response_plan(
        clean_msg,
        !session.docs.is_empty(),
        mode == LatentThinkMode::Deep,
        matches!(mode, LatentThinkMode::Fast | LatentThinkMode::Off),
    );
    let user_profile = load_user_flow_profile(root);
    apply_user_flow_to_plan(&mut plan, &user_profile);
    let profile_cue = if matches!(plan.intent, crate::hyper_rwkv_synth::ResponseIntent::SummarizeSynthesize | crate::hyper_rwkv_synth::ResponseIntent::ExplainAnalyze) {
        natural_profile_instruction(&user_profile)
    } else {
        String::new()
    };
    let (r16, rag_block, rag_hits_count, rag_consensus) = gather_rag_and_web_context(
        root,
        session,
        clean_msg,
        &plan,
        &user_profile,
        pre_chunk_count,
        continuous_learning_on,
        on_status,
    );
    let macro_sum = r16.macro_summary.clone();
    let doc_names = session
        .docs
        .iter()
        .map(|d| d.file_name.as_str())
        .collect::<Vec<_>>()
        .join(", ");

    // Reuse persistent per-thread WKV state only when prior turns exist, no facts were
    // superseded, the previous assistant reply was coherent, and no sharp topic jump occurred.
    let prompt_msg = normalize_prompt_for_rwkv(clean_msg);
    let (base_wkv, wkv_was_live, prompt, prompt_tokens) = build_turn_prompt_and_wkv(
        root,
        session,
        clean_msg,
        &prompt_msg,
        &plan,
        &rag_block,
        &macro_sum,
        &doc_names,
        &profile_cue,
        superseded_now,
    );

    on_status("Thinking in 64-D S^3 latent blackboard (SFB-J POSSM + Wormholes)...");
    let mut lm4 = load_or_seed_lm4(root);
    let mut bridge = lt_load_or_init_bridge(root);
    let mut thought = lm4_shared_latent_think(root, &lm4, &bridge, clean_msg, 4);
    let assist_opt = assist_bot_infer_for_chat(root, clean_msg);
    let (assist_stage, assist_ready, assist_tps, assist_vec_opt) = if let Some(ref ab) = assist_opt {
        (
            ab.stage.short_label().to_string(),
            ab.ready_in_action,
            ab.bot_tps,
            if ab.ready_in_action { Some(&ab.glome_vec) } else { None },
        )
    } else {
        ("S0:SEED".to_string(), false, 0.0, None)
    };

    let (ponder_steps, branches) = match mode {
        LatentThinkMode::Auto => ((thought.ponder_steps_rec as usize).clamp(2, 6), 3),
        LatentThinkMode::Deep => (5, 3),
        LatentThinkMode::Fast => (2, 1),
        LatentThinkMode::Off => (0, 1),
    };
    let max_toks = plan.max_tokens;
    let outline_toks = plan.outline_tokens;
    let possm = fuse_thought_with_profile_possm(
        root,
        &bridge,
        &mut thought,
        rag_hits_count,
        &rag_consensus,
        assist_vec_opt,
        Some(&user_profile.profile_glome64),
        branches,
    );
    let steers = possm.branch_steers;
    let q_anchor_64 = possm.skip_bus.unbind(SYNTH_SKIP_KEY_QUERY);
    let lora_cfg = rwkv_tr_load_or_init_lora(root);
    let looks_like_code = clean_msg.contains("```")
        || clean_msg.contains("fn ")
        || clean_msg.contains("struct ")
        || clean_msg.contains("impl ")
        || clean_msg.contains("def ");
    let lora_on = looks_like_code && lora_cfg.step > 0 && lora_cfg.anchor_kl <= 0.015;

    on_status(&format!(
        "RWKV-7 GPU latent ponder (intent={}, steps={}, outl={}, max={}, wkv={})...",
        plan.intent.synth_intent_label(),
        ponder_steps,
        outline_toks,
        max_toks,
        if wkv_was_live { "LIVE" } else { "NEW" }
    ));
    let sfb_barriers = SfbBarrierField::from_forbidden_vecs(
        &r16.superseded_barriers,
        0.62,
    );
    let out = rwkv7_native_latent_chat_generate_rich(
        root,
        &prompt,
        ponder_steps,
        |h, si| {
            let steer_ref = if si >= 1 { Some(&q_anchor_64) } else { Some(&thought.glome_vec) };
            bridge.compute_ponder_delta_iwhp_shielded(h, steer_ref, 0.032, &sfb_barriers)
        },
        &steers,
        max_toks,
        outline_toks,
        0.60,
        lora_on,
        base_wkv.as_ref().map(|(b, _)| b.as_slice()),
    )
    .ok_or_else(|| "RWKV-7 BT7M0007 GPU engine unavailable (run --setup-model or check CUDA/VRAM)".to_string())?;

    let mut best_i = 0usize;
    let mut best_sc = f32::NEG_INFINITY;
    let mut best_eval = score_candidate_v2(
        root, &bridge, &[], &thought, &plan, "", &rag_block, clean_msg, 0.0, true,
    );
    for (i, cand) in out.candidates.iter().enumerate() {
        let h_ref = out.branch_hiddens.get(i).map(Vec::as_slice).unwrap_or(&[]);
        let c_coh = coherence_score(cand);
        let c_echo = is_echo_or_fragment(clean_msg, cand);
        let mut ev = score_candidate_v2(
            root, &bridge, h_ref, &thought, &plan, cand, &rag_block, clean_msg, c_coh, c_echo,
        );
        apply_sampler_fluency_adjustment(
            &mut ev,
            out.branch_mean_logprobs.get(i).copied(),
            out.branch_dry_hits.get(i).copied().unwrap_or(0),
            cand.split_whitespace().count(),
        );
        let mut sc = ev.score;
        // Slight tie-break favoring SFB-J pondered branches when coherence & grounding are strong.
        if i < 2 && out.ponder_steps_done > 0 && c_coh >= 0.65 && !c_echo {
            sc += 0.02;
        }
        if sc > best_sc {
            best_sc = sc;
            best_i = i;
            best_eval = ev;
        }
    }
    let reply = out
        .candidates
        .get(best_i)
        .cloned()
        .unwrap_or_default()
        .trim()
        .to_string();
    let mut final_reply = if reply.is_empty() {
        "I pondered that in latent space but produced an empty reply — try rephrasing or switching LATENT mode.".to_string()
    } else {
        reply
    };
    let mut reply_coh = coherence_score(&final_reply);
    let mut bad_echo = is_echo_or_fragment(clean_msg, &final_reply);

    // One clean unpondered fallback if all branches echoed, fragmented, or emitted a hyphen chain.
    if (bad_echo || reply_coh < 0.35) && mode != LatentThinkMode::Off && session.docs.is_empty() {
        if let Some((fb_txt, fb_coh)) = try_unpondered_fallback(
            root, &plan, &prompt_msg, &rag_block, &macro_sum, &doc_names, clean_msg, max_toks, lora_on,
        ) {
            final_reply = fb_txt;
            reply_coh = fb_coh;
            bad_echo = false;
            best_eval = score_candidate_v2(
                root, &bridge, &[], &thought, &plan, &final_reply, &rag_block, clean_msg, fb_coh, false,
            );
            best_sc = best_eval.score;
        }
    }

    let best_dry_pre_cont = out.branch_dry_hits.get(best_i).copied().unwrap_or(0);
    // Stage 4: Optional O(delta) WKV continuation if a deep/summary answer stopped short or missed aspects.
    if !bad_echo && reply_coh >= 0.45 && mode != LatentThinkMode::Off && best_dry_pre_cont < 8 {
        if let Some(cue) = needs_continuation(&plan, clean_msg, &final_reply, &best_eval) {
            on_status("Continuing summary from live WKV state to cover remaining points...");
            if let Some((merged, m_coh)) = maybe_run_wkv_continuation(
                root,
                base_wkv.as_ref().map(|(b, _)| b.as_slice()),
                &prompt,
                &final_reply,
                &cue,
                lora_on,
            ) {
                let h_slice = out.branch_hiddens.get(best_i).map(Vec::as_slice).unwrap_or(&[]);
                let m_ev = score_candidate_v2(
                    root, &bridge, h_slice, &thought, &plan, &merged, &rag_block, clean_msg, m_coh, false,
                );
                if m_ev.score > best_eval.score {
                    final_reply = merged;
                    reply_coh = m_coh;
                    best_eval = m_ev;
                    best_sc = best_eval.score;
                }
            }
        }
    }

    // Stage 4: Deterministic semantic-loop deduplication before display, summary, and .wkvstate write.
    if !bad_echo && reply_coh >= 0.45 {
        let deduped = dedup_semantic_loops(&final_reply);
        if !deduped.trim().is_empty() {
            final_reply = deduped;
            reply_coh = coherence_score(&final_reply);
        }
    }

    // Tier 1 + Tier 2 continual learning + 16M-token Stage-1..4 state/pyramid/SAT update
    let salience = if pos_fb { 0.25 } else { 0.65 };
    let glome64_arr: [f32; AISAT_STATE_DIM] = thought.glome_vec;
    let coherent_reply = reply_coh >= 0.45 && !bad_echo;
    if coherent_reply {
        let _ = consolidate_discussion_turn(root, &session.id, clean_msg, &final_reply, Some(&glome64_arr), salience);
    }

    let (wkv_saved, total_ctx16m_tokens) = persist_wkv_and_16m_turn(
        root,
        &session.id,
        base_wkv.as_ref(),
        r16.total_thread_tokens,
        wkv_was_live,
        clean_msg,
        &prompt_msg,
        &final_reply,
        reply_coh,
        bad_echo,
        best_sc,
        plan.intent == crate::hyper_rwkv_synth::ResponseIntent::QuickChat,
        superseded_now,
    );
    let total_superseded = r16.superseded_facts.max(superseded_now);

    let win_h = out.branch_hiddens.get(best_i).cloned().unwrap_or_else(|| vec![0.0_f32; RWKV_TR_HIDDEN_DIM]);
    if continuous_learning_on {
        bridge.thoughts.push(StoredLatentThought {
            mode_idx: mode as u8,
            trit_sig: thought.trit_sig,
            glome_vec: thought.glome_vec,
            quality: if pos_fb { best_sc.clamp(0.1, 1.0) } else { 0.25 },
            ts: now_secs(),
            prompt_hash: hash_str(clean_msg),
        });
        if bridge.thoughts.len() > 256 {
            let drain = bridge.thoughts.len() - 256;
            bridge.thoughts.drain(..drain);
        }
        let _lt_rep = lt_train_bridge_and_ties(root, &mut bridge, &mut lm4, &[(win_h, clean_msg.to_string(), (mode as usize) % 4, pos_fb)]);
        let _ = lt_save_bridge(root, &bridge);
        let _ = save_lm4_checkpoint(root, &lm4, "hyper_rwkv_turn");
    } else {
        let _ = win_h;
    }

    // Save chat history & rolling summary
    let win_dry = out.branch_dry_hits.get(best_i).copied().unwrap_or(0);
    let win_mlp = out.branch_mean_logprobs.get(best_i).copied().unwrap_or(-1.0);
    let meta_line = format_turn_meta_line(
        plan.intent.synth_intent_label(),
        out.ponder_steps_done,
        out.candidates.len(),
        best_eval.aspect_coverage,
        best_eval.sentence_novelty,
        win_mlp,
        win_dry,
        out.last_cos,
        rag_hits_count,
        prompt_tokens,
        total_ctx16m_tokens,
        wkv_saved,
        out.decode_tps,
        best_sc,
        &assist_stage,
    );
    append_and_save_chat_turn(
        root,
        session,
        clean_msg,
        &final_reply,
        &meta_line,
        rag_hits_count,
        out.decode_tps,
        pos_fb,
        best_sc,
    )?;

    // Tier 3 periodic Rank-16 QLoRA + Assistant Bot training ONLY when Continuous Learning is ON.
    let user_turns = session.messages.iter().filter(|m| m.role == "user").count();
    let mut lora_step = lora_cfg.step;
    let mut final_assist_stage = assist_stage;
    let mut final_assist_ready = assist_ready;
    let mut final_assist_tps = assist_tps;
    if continuous_learning_on {
        if let Ok(ar) = train_and_judge_assist_bot(root, 8, HYPER_RWKV_ASSIST_MEM_CAP_BYTES) {
            final_assist_stage = ar.new_stage.short_label().to_string();
            final_assist_ready = ar.ready_in_action;
            final_assist_tps = ar.bot_tps;
        }
        if user_turns >= 2 && user_turns % 4 == 0 {
            on_status("Running periodic Rank-16 QLoRA continual learning...");
            if let Ok(lr) = consolidate_online_learning_now(root, session) {
                lora_step = lr.lora_step;
            }
        }
    }

    let _ = hf_asinh_fast_f32(1.0);
    let _ = LT_DIM;
    Ok(LatentReplyReport {
        reply: final_reply,
        ponder_steps: out.ponder_steps_done,
        branches_scored: out.candidates.len(),
        winner_score: best_sc.max(0.0),
        rag_hits: rag_hits_count,
        last_cos: out.last_cos,
        prefill_tps: out.prefill_tps,
        decode_tps: out.decode_tps,
        vram_mb: out.vram_mb,
        prompt_tokens,
        critic_acc: bridge.critic_acc,
        ponder_kl: bridge.ponder_kl,
        lora_step,
        assist_stage: final_assist_stage,
        assist_ready: final_assist_ready,
        assist_tps: final_assist_tps,
        ctx16m_tokens: total_ctx16m_tokens,
        wkv_state_live: wkv_saved,
        superseded_facts: total_superseded,
        meta_line,
    })
}

fn hash_str(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper_rwkv_memory::create_chat;

    #[test]
    fn fixed_context_prompt_stays_within_2048_tokens() {
        let dir = std::env::temp_dir().join(format!("hrwkv_ctx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = create_chat(&dir, "Long").expect("chat");
        for i in 0..40 {
            s.messages.push(ChatMessage {
                role: if i % 2 == 0 { "user".into() } else { "assistant".into() },
                text: "Detailed conversation turn about orbital mechanics and delta-v budgets. ".repeat(8),
                ts: now_secs(),
                latent_meta: String::new(),
                rag_hits: 0,
            });
        }
        s.rolling_summary = "Earlier: discussed Hohmann transfers".into();
        let rag = "doc: delta-v = ve * ln(m0/m1) ".repeat(120);
        let (prompt, est_toks) = build_fixed_context_prompt(&dir, &s, "Summarize transfer cost.", &rag);
        assert!(est_toks <= HYPER_RWKV_FIXED_CTX_TOKENS, "prompt exceeded 2048 tokens: {}", est_toks);
        assert!(prompt.ends_with("Assistant:"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn coherence_and_feedback_classifier_work() {
        let good = "The reactor stabilizes through active cooling loops and balanced harmonic feedback control.";
        let bad = "the the the the the the the the the the the the";
        assert!(coherence_score(good) > coherence_score(bad));
        assert!(coherence_score("</") < 0.15);
        assert!(coherence_score("::::") < 0.15);
        assert!(coherence_score("AURORA-77") >= 0.70);
        assert!(coherence_score("Paris.") >= 0.70);
        assert!(classify_implicit_feedback("Thanks, that makes total sense! Next question."));
        assert!(!classify_implicit_feedback("No, that's wrong, the codename was HELIOS-42."));
    }

    #[test]
    fn echo_fragment_guard_and_hyphen_chain_penalty_work() {
        assert!(is_echo_or_fragment("hi", "hi"));
        assert!(is_echo_or_fragment("how are u", "i"));
        assert!(is_echo_or_fragment("when are u", "when u"));
        assert!(is_echo_or_fragment("what is dos", "dos"));
        assert!(is_echo_or_fragment("what is a file", "a file"));
        assert!(!is_echo_or_fragment("What is 15 + 27?", "42"));
        assert!(!is_echo_or_fragment("What is my port?", "9090"));
        assert!(!is_echo_or_fragment("what is a file", "A file stores structured data on disk."));
        assert!(coherence_score("hyper-virtual-memory-system-for-human-history") <= 0.20);
        assert_eq!(normalize_prompt_for_rwkv("hi"), "Hi!");
        assert_eq!(normalize_prompt_for_rwkv("how are u"), "How are you?");
        assert_eq!(normalize_prompt_for_rwkv("what is dos"), "What is DOS?");
        assert_eq!(normalize_prompt_for_rwkv("what is a file"), "What is a file?");
        assert_eq!(normalize_prompt_for_rwkv("fn main() { let x = 1; }"), "fn main() { let x = 1; }");
        assert!(coherence_score("You\n\nSo") < 0.30);
        assert!(coherence_score("I: So") < 0.30);
        assert!(coherence_score("Simple:\nLight:\nA:\nIt:") < 0.20);
        assert!(coherence_score("</think> hello") < 0.20);
    }
}
