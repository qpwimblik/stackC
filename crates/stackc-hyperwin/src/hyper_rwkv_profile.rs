//! HyperRWKV Stage 1-2: Evolving User Information-Flow Profile (`user_info_flow.profile`),
//! Persistent Knowledge Frontier (`learn_frontier.txt`), and Bandwidth-Optimal Multi-Source
//! Public Knowledge Fetcher (`--compressed`, `<= 1 MB/s`, `CREATE_NO_WINDOW`).
//!
//! Strictly acyclic (`fan_out = 4`, zero `.unwrap()` outside tests).

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use stackc::deep_io::{
    extract_json_string_field, now_secs, read_text_with_backup, write_durable_with_backup,
};
use stackc_lm::deep_rag::is_stopword;

use crate::hyper_rwkv_common::{configure_hidden_command, find_curl_exe, fnv64, normalize_s3_64};
use crate::hyper_rwkv_lm_bridge::{
    cm_load_store, cm_record_episode, cm_record_nogood, cm_save_store, cm_verify_consistency_sat,
    sfb_load_or_init_base, sfb_save_base, SfbBridgeSimplex, AISAT_STATE_DIM,
};

pub const USER_FLOW_PROFILE_FILE: &str = "user_info_flow.profile";
pub const LEARN_FRONTIER_REL: &str = "target/deep_lm_vault/learn_frontier.txt";
pub const DEFAULT_FRONTIER_TTL_SECS: u64 = 14 * 86_400; // 14 days
pub const PROFILE_CURL_LIMIT: &str = "1000k";
pub const PROFILE_MAX_FETCH_BYTES: usize = 256 * 1024;
const MAX_INTERESTS: usize = 64;
const MAX_STANDING_NOTES: usize = 16;
const MAX_FRONTIER_ENTRIES: usize = 512;

#[derive(Clone, Debug)]
pub struct UserInterestTopic {
    pub phrase: String,
    pub weight: f32,
    pub familiarity: f32,
    pub mentions: u32,
    pub last_ts: u64,
}

#[derive(Clone, Debug)]
pub struct UserInfoFlowProfile {
    pub version: u32,
    pub created_ts: u64,
    pub updated_ts: u64,
    pub turns_observed: u64,
    pub preferred_depth: f32,
    pub prefer_bullets: f32,
    pub prefer_technical: f32,
    pub avg_user_words: f32,
    pub interests: Vec<UserInterestTopic>,
    pub standing_notes: Vec<String>,
    pub blocked_topics: Vec<String>,
    pub profile_glome64: [f32; AISAT_STATE_DIM],
}

impl Default for UserInfoFlowProfile {
    fn default() -> Self {
        let now = now_secs();
        Self {
            version: 1,
            created_ts: now,
            updated_ts: now,
            turns_observed: 0,
            preferred_depth: 0.62,
            prefer_bullets: 0.55,
            prefer_technical: 0.55,
            avg_user_words: 14.0,
            interests: Vec::new(),
            standing_notes: Vec::new(),
            blocked_topics: Vec::new(),
            profile_glome64: [0.0; AISAT_STATE_DIM],
        }
    }
}

pub fn user_flow_profile_path(root: &Path) -> PathBuf {
    root.join(USER_FLOW_PROFILE_FILE)
}

pub fn learn_frontier_path(root: &Path) -> PathBuf {
    root.join(LEARN_FRONTIER_REL)
}

fn sanitize_line_field(s: &str, max_chars: usize) -> String {
    s.replace(['\r', '\n', '|'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(max_chars)
        .collect()
}

fn topic_vec64(phrase: &str) -> [f32; AISAT_STATE_DIM] {
    let mut out = [0.0_f32; AISAT_STATE_DIM];
    let mut st = fnv64(phrase.to_ascii_lowercase().as_bytes()) ^ 0x5EED_F10F_2026_1227;
    for v in &mut out {
        st = st.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xBF58_476D_1CE4_E5B9);
        let bits = (st >> 40) as u32;
        *v = (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
    }
    normalize_s3_64(&mut out);
    out
}

fn recompute_profile_glome(p: &mut UserInfoFlowProfile, now: u64) {
    let mut acc = [0.0_f32; AISAT_STATE_DIM];
    let mut wsum = 0.0_f32;
    for it in &p.interests {
        let age_h = (now.saturating_sub(it.last_ts) as f32) / 3600.0;
        let dec = (-age_h / 336.0).clamp(-10.0, 0.0).exp();
        let w = (it.weight * dec).max(0.0);
        if w <= 1e-4 { continue; }
        let v = topic_vec64(&it.phrase);
        for j in 0..AISAT_STATE_DIM {
            acc[j] += v[j] * w;
        }
        wsum += w;
    }
    if wsum > 1e-5 {
        let inv = 1.0 / wsum;
        for v in &mut acc { *v *= inv; }
        normalize_s3_64(&mut acc);
        p.profile_glome64 = acc;
    } else {
        p.profile_glome64 = [0.0; AISAT_STATE_DIM];
    }
}

fn format_user_flow_profile(p: &UserInfoFlowProfile) -> String {
    let mut out = String::with_capacity(1024);
    out.push_str("# HyperRWKV User Information-Flow Profile (v1)\n");
    out.push_str("# Automatically created on first setup and refined as you chat.\n");
    out.push_str("# You may edit standing notes or add blocked_topic lines at any time.\n");
    out.push_str(&format!(
        "version={}\ncreated_ts={}\nupdated_ts={}\nturns_observed={}\npreferred_depth={:.4}\nprefer_bullets={:.4}\nprefer_technical={:.4}\navg_user_words={:.2}\n",
        p.version, p.created_ts, p.updated_ts, p.turns_observed,
        p.preferred_depth.clamp(0.15, 1.0),
        p.prefer_bullets.clamp(0.0, 1.0),
        p.prefer_technical.clamp(0.0, 1.0),
        p.avg_user_words.clamp(1.0, 200.0),
    ));
    for it in &p.interests {
        out.push_str(&format!(
            "interest={}|{:.4}|{:.4}|{}|{}\n",
            sanitize_line_field(&it.phrase, 48),
            it.weight.clamp(0.0, 10.0),
            it.familiarity.clamp(0.0, 1.0),
            it.mentions,
            it.last_ts
        ));
    }
    for note in &p.standing_notes {
        out.push_str(&format!("note={}\n", sanitize_line_field(note, 140)));
    }
    for bt in &p.blocked_topics {
        out.push_str(&format!("blocked_topic={}\n", sanitize_line_field(bt, 48)));
    }
    out
}

fn parse_user_flow_profile(raw: &str) -> UserInfoFlowProfile {
    let mut p = UserInfoFlowProfile::default();
    for line in raw.lines() {
        let tr = line.trim();
        if tr.is_empty() || tr.starts_with('#') { continue; }
        let Some((k, v)) = tr.split_once('=') else { continue; };
        let val = v.trim();
        match k.trim() {
            "version" => if let Ok(n) = val.parse::<u32>() { p.version = n; },
            "created_ts" => if let Ok(n) = val.parse::<u64>() { p.created_ts = n; },
            "updated_ts" => if let Ok(n) = val.parse::<u64>() { p.updated_ts = n; },
            "turns_observed" => if let Ok(n) = val.parse::<u64>() { p.turns_observed = n; },
            "preferred_depth" => if let Ok(f) = val.parse::<f32>() { if f.is_finite() { p.preferred_depth = f.clamp(0.15, 1.0); } },
            "prefer_bullets" => if let Ok(f) = val.parse::<f32>() { if f.is_finite() { p.prefer_bullets = f.clamp(0.0, 1.0); } },
            "prefer_technical" => if let Ok(f) = val.parse::<f32>() { if f.is_finite() { p.prefer_technical = f.clamp(0.0, 1.0); } },
            "avg_user_words" => if let Ok(f) = val.parse::<f32>() { if f.is_finite() { p.avg_user_words = f.clamp(1.0, 200.0); } },
            "interest" => {
                let parts: Vec<&str> = val.split('|').collect();
                if parts.len() >= 5 && !parts[0].trim().is_empty() {
                    let weight = parts[1].parse::<f32>().unwrap_or(0.5).clamp(0.0, 10.0);
                    let familiarity = parts[2].parse::<f32>().unwrap_or(0.5).clamp(0.0, 1.0);
                    let mentions = parts[3].parse::<u32>().unwrap_or(1);
                    let last_ts = parts[4].parse::<u64>().unwrap_or(p.updated_ts);
                    p.interests.push(UserInterestTopic {
                        phrase: parts[0].trim().to_string(),
                        weight,
                        familiarity,
                        mentions,
                        last_ts,
                    });
                }
            }
            "note" => if !val.is_empty() && p.standing_notes.len() < MAX_STANDING_NOTES {
                p.standing_notes.push(val.to_string());
            },
            "blocked_topic" => if !val.is_empty() {
                p.blocked_topics.push(val.to_ascii_lowercase());
            },
            _ => {}
        }
    }
    let ref_ts = if p.updated_ts > 0 { p.updated_ts } else { now_secs() };
    recompute_profile_glome(&mut p, ref_ts);
    p
}

pub fn load_user_flow_profile(root: &Path) -> UserInfoFlowProfile {
    let path = user_flow_profile_path(root);
    let Some((raw, _)) = read_text_with_backup(&path, "# HyperRWKV User Information-Flow Profile") else {
        return UserInfoFlowProfile::default();
    };
    parse_user_flow_profile(&raw)
}

pub fn save_user_flow_profile(root: &Path, p: &UserInfoFlowProfile) -> Result<(), String> {
    if let Some(parent) = user_flow_profile_path(root).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let body = format_user_flow_profile(p);
    write_durable_with_backup(&user_flow_profile_path(root), body.as_bytes())
}

/// Creates `<root>/user_info_flow.profile` on first setup without overwriting existing data.
pub fn ensure_user_flow_profile_initialized(root: &Path) -> Result<PathBuf, String> {
    let path = user_flow_profile_path(root);
    if path.is_file() {
        return Ok(path);
    }
    let p = UserInfoFlowProfile::default();
    save_user_flow_profile(root, &p)?;
    Ok(path)
}

const PHRASE_NOISE: &[&str] = &[
    "about", "after", "again", "also", "always", "answer", "because", "before", "being",
    "between", "briefly", "build", "chat", "cool", "could", "doing", "during", "email",
    "every", "explain", "first", "found", "going", "good", "great", "hello", "having",
    "hyperrwkv", "hyperwin", "important", "include", "into", "just", "know", "large",
    "learn", "learning", "like", "longer", "make", "many", "maybe", "more", "most",
    "much", "need", "never", "next", "nice", "nope", "notes", "okay", "only", "other",
    "over", "phase", "please", "question", "really", "right", "same", "say", "second",
    "short", "shorter", "should", "since", "small", "some", "something", "still", "stuff",
    "such", "sure", "talk", "tell", "thank", "thanks", "that", "their", "them", "then",
    "there", "these", "they", "thing", "think", "this", "those", "through", "time",
    "turn", "under", "understand", "understanding", "using", "very", "want", "well",
    "were", "what", "when", "where", "which", "while", "with", "within", "without",
    "work", "working", "would", "write", "yeah", "yep", "your", "better", "relative",
    "summarize", "summary",
];

fn clean_concept_token(raw: &str) -> Option<String> {
    let trimmed = raw.trim_matches(|c: char| {
        matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>')
    });
    if trimmed.is_empty()
        || trimmed.contains('@')
        || trimmed.contains("://")
        || trimmed.contains("www.")
        || trimmed.contains('\\')
        || trimmed.contains('/')
        || trimmed.ends_with(".exe")
        || trimmed.ends_with(".txt")
        || trimmed.ends_with(".rs")
        || trimmed.ends_with(".pdf")
        || trimmed.ends_with(".msi")
    {
        return None;
    }
    let clean = trimmed
        .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .trim_matches('-');
    let low = clean.to_ascii_lowercase();
    if low.len() < 3 || low.len() > 32 {
        return None;
    }
    if low.chars().all(|c| c.is_ascii_digit() || c == '-') {
        return None;
    }
    if !low.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    if is_stopword(&low) || PHRASE_NOISE.contains(&low.as_str()) {
        return None;
    }
    Some(clean.to_string())
}

/// Extracts clean non-PII multi-word concept phrases (bigrams/trigrams) plus high-signal
/// technical single words from user text.
pub fn extract_phrase_concepts(text: &str, max_phrases: usize) -> Vec<String> {
    if max_phrases == 0 || text.trim().is_empty() {
        return Vec::new();
    }
    let mut toks: Vec<Option<String>> = Vec::new();
    for ws in text.split_whitespace() {
        toks.push(clean_concept_token(ws));
    }
    let mut scored: Vec<(String, i32)> = Vec::new();
    let mut add_cand = |phrase: String, bonus: i32| {
        let key = phrase.to_ascii_lowercase();
        if let Some(e) = scored.iter_mut().find(|(p, _)| p.to_ascii_lowercase() == key) {
            e.1 = e.1.saturating_add(bonus);
        } else {
            scored.push((phrase, bonus));
        }
    };

    // Bigrams first (e.g. "optical flow", "dolby vision", "ray tracing")
    for w in toks.windows(2) {
        if let (Some(a), Some(b)) = (&w[0], &w[1]) {
            if !a.eq_ignore_ascii_case(b) {
                add_cand(format!("{} {}", a, b), 4);
            }
        }
    }
    // Single technical / capitalized words
    for t_opt in &toks {
        if let Some(t) = t_opt {
            let cap = t.chars().next().is_some_and(|c| c.is_ascii_uppercase());
            let has_tech = t.contains('-') || t.bytes().any(|b| b.is_ascii_digit()) || t.len() >= 8;
            let b = if cap || has_tech { 3 } else { 1 };
            add_cand(t.clone(), b);
        }
    }
    scored.sort_by(|a, b| b.1.cmp(&a.1));
    scored.into_iter().take(max_phrases).map(|(p, _)| p).collect()
}

fn is_topic_blocked(profile: &UserInfoFlowProfile, topic: &str) -> bool {
    let low = topic.to_ascii_lowercase();
    profile.blocked_topics.iter().any(|b| !b.is_empty() && low.contains(b.as_str()))
}

/// Updates `user_info_flow.profile`, `CausalMemoryStore`, and `SfbSimplicialBase` after a turn.
pub fn observe_user_flow_turn(
    root: &Path,
    user_msg: &str,
    reply: &str,
    positive_fb: bool,
    reply_score: f32,
) -> UserInfoFlowProfile {
    let mut p = load_user_flow_profile(root);
    let now = now_secs();
    let low = user_msg.trim().to_ascii_lowercase();
    let words = low.split_whitespace().count().max(1) as f32;

    p.turns_observed = p.turns_observed.saturating_add(1);
    p.updated_ts = now;
    p.avg_user_words = 0.85 * p.avg_user_words + 0.15 * words;

    // 1. Update depth / structure / technical style EMAs from user cues
    if ["in detail", "detailed", "longer", "thorough", "deep dive", "comprehensive", "elaborate", "full picture"]
        .iter()
        .any(|k| low.contains(k))
    {
        p.preferred_depth = (0.75 * p.preferred_depth + 0.25 * 0.95).clamp(0.15, 1.0);
    } else if ["shorter", "brief", "tldr", "tl;dr", "quick answer", "one sentence", "concise"]
        .iter()
        .any(|k| low.contains(k))
    {
        p.preferred_depth = (0.75 * p.preferred_depth + 0.25 * 0.25).clamp(0.15, 1.0);
    }

    if ["bullet", "list", "step by step", "steps", "summary", "summarize", "key points", "takeaways"]
        .iter()
        .any(|k| low.contains(k))
    {
        p.prefer_bullets = (0.80 * p.prefer_bullets + 0.20 * 0.92).clamp(0.0, 1.0);
    } else if low.contains("paragraph") || low.contains("prose") {
        p.prefer_bullets = (0.80 * p.prefer_bullets + 0.20 * 0.20).clamp(0.0, 1.0);
    }

    let tech_cue = user_msg.contains("fn ")
        || user_msg.contains("::")
        || user_msg.contains("```")
        || ["cuda", "ptx", "rwkv", "tensor", "shader", "manifold", "symplectic", "kernel", "api", "memory", "fps", "hdr", "dlss", "latency", "algorithm", "math"]
            .iter()
            .any(|k| low.contains(k));
    let tech_target = if tech_cue { 0.88 } else { 0.45 };
    p.prefer_technical = (0.88 * p.prefer_technical + 0.12 * tech_target).clamp(0.0, 1.0);

    // 2. Capture explicit standing preferences (e.g. "remember I prefer...", "always...")
    if ["i prefer ", "always give me", "always explain", "remember that i", "keep answers"]
        .iter()
        .any(|k| low.contains(k))
    {
        let clean_note = sanitize_line_field(user_msg.trim(), 140);
        if clean_note.len() >= 10
            && !p.standing_notes.iter().any(|n| n.eq_ignore_ascii_case(&clean_note))
        {
            p.standing_notes.push(clean_note);
            if p.standing_notes.len() > MAX_STANDING_NOTES {
                let drop_n = p.standing_notes.len() - MAX_STANDING_NOTES;
                p.standing_notes.drain(..drop_n);
            }
        }
    }

    // 3. Extract multi-word concepts & calibrate familiarity
    let asks_basics = low.starts_with("what is ")
        || low.starts_with("what are ")
        || low.starts_with("how does ")
        || low.contains("explain ");
    let phrases = extract_phrase_concepts(user_msg, 6);
    for ph in &phrases {
        if is_topic_blocked(&p, ph) { continue; }
        let key = ph.to_ascii_lowercase();
        if let Some(it) = p.interests.iter_mut().find(|x| x.phrase.to_ascii_lowercase() == key) {
            let age_h = (now.saturating_sub(it.last_ts) as f32) / 3600.0;
            let dec = (-age_h / 336.0).clamp(-10.0, 0.0).exp();
            it.weight = (it.weight * dec + if positive_fb { 0.55 } else { 0.25 }).clamp(0.1, 10.0);
            it.familiarity = if asks_basics {
                (it.familiarity - 0.10).clamp(0.05, 1.0)
            } else {
                (it.familiarity + 0.07).clamp(0.05, 1.0)
            };
            it.mentions = it.mentions.saturating_add(1);
            it.last_ts = now;
        } else {
            p.interests.push(UserInterestTopic {
                phrase: ph.clone(),
                weight: 0.75,
                familiarity: if asks_basics { 0.28 } else { 0.58 },
                mentions: 1,
                last_ts: now,
            });
        }
    }
    if p.interests.len() > MAX_INTERESTS {
        p.interests.sort_by(|a, b| {
            let sa = a.weight * (-((now.saturating_sub(a.last_ts) as f32) / 3600.0) / 336.0).clamp(-10.0, 0.0).exp();
            let sb = b.weight * (-((now.saturating_sub(b.last_ts) as f32) / 3600.0) / 336.0).clamp(-10.0, 0.0).exp();
            sb.total_cmp(&sa)
        });
        p.interests.truncate(MAX_INTERESTS);
    }
    recompute_profile_glome(&mut p, now);
    let _ = save_user_flow_profile(root, &p);

    // 4. Closed-loop CausalMemoryStore feedback + HyperSAT consistency check
    let mut cm = cm_load_store(root);
    let dom = "chat";
    if positive_fb && reply_score >= 0.45 && reply.trim().len() >= 16 {
        let ph = fnv64(format!("{}|{}", user_msg, reply).as_bytes());
        let pre: String = user_msg.chars().take(68).collect();
        let act: String = reply.chars().take(90).collect();
        let _ = cm_record_episode(&mut cm, dom, &pre, &act, reply_score.clamp(0.1, 2.0), ph, now);
    } else if !positive_fb {
        let pat: String = user_msg.chars().take(72).collect();
        let _ = cm_record_nogood(&mut cm, dom, "user_correction", &pat, now);
    }
    let _ = cm_verify_consistency_sat(&cm);
    let _ = cm_save_store(root, &mut cm);

    // 5. Link co-occurring top concepts into SfbSimplicialBase wormhole graph
    if phrases.len() >= 2 {
        record_web_topic_wormhole(root, &phrases[0], &phrases[1], reply_score.clamp(0.2, 1.0));
    }
    p
}

/// Generates a concise adaptation cue describing the user's learned information flow.
pub fn profile_guidance_line(profile: &UserInfoFlowProfile, query: &str) -> String {
    if profile.turns_observed == 0 && profile.standing_notes.is_empty() {
        return String::new();
    }
    let depth_s = if profile.preferred_depth >= 0.72 {
        "thorough, detailed"
    } else if profile.preferred_depth <= 0.35 {
        "concise, direct"
    } else {
        "clear, well-balanced"
    };
    let fmt_s = if profile.prefer_bullets >= 0.65 {
        "overview + structured bullets"
    } else if profile.prefer_bullets <= 0.35 {
        "flowing multi-paragraph prose"
    } else {
        "structured paragraphs"
    };
    let tech_s = if profile.prefer_technical >= 0.68 {
        "assume strong technical fluency"
    } else {
        "explain core concepts clearly"
    };
    let q_low = query.to_ascii_lowercase();
    let rel: Vec<&str> = profile
        .interests
        .iter()
        .filter(|it| q_low.contains(&it.phrase.to_ascii_lowercase()) || it.weight >= 1.5)
        .take(3)
        .map(|it| it.phrase.as_str())
        .collect();
    let mut s = format!("User style: {} ({}; {}).", depth_s, fmt_s, tech_s);
    if !rel.is_empty() {
        s.push_str(&format!(" Active topics: {}.", rel.join(", ")));
    }
    if let Some(last_note) = profile.standing_notes.last() {
        s.push_str(&format!(" Preference: {}", sanitize_line_field(last_note, 96)));
    }
    s
}

/// Ranks user-flow topics for background internet enrichment by momentum and learning gap.
pub fn profile_priority_topics(profile: &UserInfoFlowProfile, max_k: usize) -> Vec<(String, f32)> {
    let now = now_secs();
    let mut scored: Vec<(String, f32)> = Vec::new();
    for it in &profile.interests {
        if is_topic_blocked(profile, &it.phrase) { continue; }
        let age_h = (now.saturating_sub(it.last_ts) as f32) / 3600.0;
        let dec = (-age_h / 336.0).clamp(-10.0, 0.0).exp();
        let prio = it.weight * dec * (1.35 - 0.50 * it.familiarity);
        if prio > 0.05 {
            scored.push((it.phrase.clone(), prio));
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.into_iter().take(max_k).collect()
}

// =============================================================================
// 2. Persistent Knowledge Frontier (`learn_frontier.txt`)
// =============================================================================

#[derive(Clone, Debug)]
pub struct FrontierEntry {
    pub key: String,
    pub last_ts: u64,
    pub etag: String,
    pub source: String,
    pub quality: f32,
    pub hits: u32,
}

#[derive(Clone, Debug, Default)]
pub struct LearnFrontier {
    pub entries: Vec<FrontierEntry>,
}

pub fn load_learn_frontier(root: &Path) -> LearnFrontier {
    let path = learn_frontier_path(root);
    let Some((raw, _)) = read_text_with_backup(&path, "HRFRONTIER1") else {
        return LearnFrontier::default();
    };
    let mut entries = Vec::new();
    for line in raw.lines().skip(1) {
        let p: Vec<&str> = line.split('|').collect();
        if p.len() >= 6 && !p[0].trim().is_empty() {
            entries.push(FrontierEntry {
                key: p[0].trim().to_ascii_lowercase(),
                last_ts: p[1].parse::<u64>().unwrap_or(0),
                etag: p[2].trim().to_string(),
                source: p[3].trim().to_string(),
                quality: p[4].parse::<f32>().unwrap_or(0.5).clamp(0.0, 1.0),
                hits: p[5].parse::<u32>().unwrap_or(1),
            });
        }
    }
    LearnFrontier { entries }
}

pub fn save_learn_frontier(root: &Path, f: &LearnFrontier) -> Result<(), String> {
    let path = learn_frontier_path(root);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut out = String::with_capacity(64 + f.entries.len() * 64);
    out.push_str("HRFRONTIER1\n");
    for e in &f.entries {
        out.push_str(&format!(
            "{}|{}|{}|{}|{:.3}|{}\n",
            sanitize_line_field(&e.key, 64).to_ascii_lowercase(),
            e.last_ts,
            sanitize_line_field(&e.etag, 48),
            sanitize_line_field(&e.source, 16),
            e.quality.clamp(0.0, 1.0),
            e.hits
        ));
    }
    write_durable_with_backup(&path, out.as_bytes())
}

pub fn frontier_is_fresh(f: &LearnFrontier, topic: &str, now_ts: u64, ttl_secs: u64) -> bool {
    let key = topic.trim().to_ascii_lowercase();
    f.entries
        .iter()
        .any(|e| e.key == key && now_ts.saturating_sub(e.last_ts) < ttl_secs)
}

pub fn frontier_record_fetch(
    f: &mut LearnFrontier,
    topic: &str,
    etag: &str,
    source: &str,
    quality: f32,
    now_ts: u64,
) {
    let key = topic.trim().to_ascii_lowercase();
    if key.is_empty() { return; }
    if let Some(e) = f.entries.iter_mut().find(|x| x.key == key) {
        e.last_ts = now_ts;
        if !etag.is_empty() { e.etag = etag.to_string(); }
        e.source = source.to_string();
        e.quality = quality.clamp(0.0, 1.0);
        e.hits = e.hits.saturating_add(1);
    } else {
        f.entries.push(FrontierEntry {
            key,
            last_ts: now_ts,
            etag: etag.to_string(),
            source: source.to_string(),
            quality: quality.clamp(0.0, 1.0),
            hits: 1,
        });
    }
    if f.entries.len() > MAX_FRONTIER_ENTRIES {
        f.entries.sort_by_key(|e| std::cmp::Reverse(e.last_ts));
        f.entries.truncate(MAX_FRONTIER_ENTRIES);
    }
}

// =============================================================================
// 3. Multi-Source Compressed Public Knowledge Fetcher & Wormhole Linker
// =============================================================================

#[derive(Clone, Debug)]
pub struct PublicKnowledgeCard {
    pub title: String,
    pub extract: String,
    pub source: String,
    pub bytes_used: u64,
    pub related_topics: Vec<String>,
}

fn percent_encode_url_part(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push('_');
        } else {
            out.push('%');
            let hi = (b >> 4) & 0x0F;
            let lo = b & 0x0F;
            out.push(char::from(if hi < 10 { b'0' + hi } else { b'A' + hi - 10 }));
            out.push(char::from(if lo < 10 { b'0' + lo } else { b'A' + lo - 10 }));
        }
    }
    out
}

fn curl_fetch_compressed(url: &str, timeout_secs: u32, cancel: &AtomicBool) -> Result<Option<Vec<u8>>, String> {
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let curl = find_curl_exe();
    let max_t = timeout_secs.clamp(2, 15).to_string();
    let conn_t = timeout_secs.clamp(2, 8).to_string();
    let mut cmd = Command::new(&curl);
    configure_hidden_command(&mut cmd, true);
    let mut child = cmd
        .args([
            "-L",
            "-f",
            "-s",
            "-S",
            "--compressed",
            "--limit-rate",
            PROFILE_CURL_LIMIT,
            "--max-filesize",
            "262144",
            "--max-time",
            &max_t,
            "--connect-timeout",
            &conn_t,
            "-A",
            "HyperRWKV-ProfileLearn/2.0",
            url,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("curl spawn failed: {}", e))?;

    let stdout = child.stdout.take();
    let reader_handle = stdout.map(|mut so| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let mut limited = so.by_ref().take(PROFILE_MAX_FETCH_BYTES as u64);
            let _ = limited.read_to_end(&mut buf);
            buf
        })
    });
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(jh) = reader_handle { let _ = jh.join(); }
            return Ok(None);
        }
        match child.try_wait() {
            Ok(Some(st)) => {
                let buf = reader_handle
                    .and_then(|jh| jh.join().ok())
                    .unwrap_or_default();
                if !st.success() { return Ok(None); }
                return Ok(Some(buf));
            }
            Ok(None) => thread::sleep(Duration::from_millis(35)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(jh) = reader_handle { let _ = jh.join(); }
                return Err(format!("curl wait error: {}", e));
            }
        }
    }
}

fn parse_first_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{}", tag);
    let close = format!("</{}>", tag);
    let st = xml.find(&open)?;
    let after_gt = xml[st..].find('>')? + st + 1;
    let en = xml[after_gt..].find(&close)? + after_gt;
    let raw = xml[after_gt..en].trim();
    if raw.is_empty() {
        None
    } else {
        Some(raw.split_whitespace().collect::<Vec<_>>().join(" "))
    }
}

fn parse_opensearch_title(json: &str) -> Option<String> {
    let st = json.find('[')?;
    let list_st = json[st + 1..].find('[')? + st + 2;
    let q1 = json[list_st..].find('"')? + list_st + 1;
    let mut out = String::new();
    let mut chars = json[q1..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                let t = out.trim();
                return if t.is_empty() { None } else { Some(t.to_string()) };
            }
            '\\' => if let Some(n) = chars.next() {
                if n == '"' || n == '\\' { out.push(n); } else { out.push(' '); }
            },
            other => out.push(other),
        }
    }
    None
}

fn is_research_topic(topic: &str) -> bool {
    let low = topic.to_ascii_lowercase();
    [
        "algorithm", "manifold", "symplectic", "cuda", "transformer", "rwkv", "ray tracing",
        "optical flow", "shader", "quantum", "theorem", "neural", "tensor", "codec",
        "compression", "dlss", "kernel", "diffusion", "attention", "spectral", "fiber bundle",
    ]
    .iter()
    .any(|k| low.contains(k))
}

/// Fetches a compressed public knowledge card from Wikipedia REST (+ MediaWiki deeper extract
/// when `deep_extract` is true) and falls back to arXiv Atom API for technical/research phrases.
pub fn fetch_public_knowledge_card(
    topic: &str,
    deep_extract: bool,
    timeout_secs: u32,
    cancel: &AtomicBool,
) -> Result<Option<PublicKnowledgeCard>, String> {
    let clean = topic.trim();
    if clean.is_empty() || cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let enc = percent_encode_url_part(clean);
    let mut bytes_used = 0u64;

    // 1. Wikipedia REST summary
    let sum_url = format!("https://en.wikipedia.org/api/rest_v1/page/summary/{}", enc);
    let mut wiki_body = curl_fetch_compressed(&sum_url, timeout_secs, cancel)?;
    if let Some(ref b) = wiki_body {
        bytes_used = bytes_used.saturating_add(b.len() as u64);
    }

    // 2. OpenSearch canonical redirect if direct slug missed
    if wiki_body.is_none() && !cancel.load(Ordering::Relaxed) {
        let os_url = format!(
            "https://en.wikipedia.org/w/api.php?action=opensearch&search={}&limit=1&format=json",
            enc
        );
        if let Some(sb) = curl_fetch_compressed(&os_url, timeout_secs, cancel)? {
            bytes_used = bytes_used.saturating_add(sb.len() as u64);
            let s_txt = String::from_utf8_lossy(&sb);
            if let Some(canon) = parse_opensearch_title(&s_txt) {
                let c_url = format!(
                    "https://en.wikipedia.org/api/rest_v1/page/summary/{}",
                    percent_encode_url_part(&canon)
                );
                if let Some(b2) = curl_fetch_compressed(&c_url, timeout_secs, cancel)? {
                    bytes_used = bytes_used.saturating_add(b2.len() as u64);
                    wiki_body = Some(b2);
                }
            }
        }
    }

    if let Some(wb) = wiki_body {
        let txt = String::from_utf8_lossy(&wb);
        if let Some(ext) = extract_json_string_field(&txt, "extract") {
            let mut best_ext = ext.split_whitespace().collect::<Vec<_>>().join(" ");
            let title = extract_json_string_field(&txt, "title").unwrap_or_else(|| clean.to_string());
            let mut source = "wiki".to_string();
            // Deeper MediaWiki plain-text multi-section extract when learning in background
            if deep_extract && best_ext.len() < 650 && !cancel.load(Ordering::Relaxed) {
                let deep_url = format!(
                    "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&exchars=2200&titles={}&format=json",
                    percent_encode_url_part(&title)
                );
                if let Some(db) = curl_fetch_compressed(&deep_url, timeout_secs, cancel)? {
                    bytes_used = bytes_used.saturating_add(db.len() as u64);
                    let dt = String::from_utf8_lossy(&db);
                    if let Some(d_ext) = extract_json_string_field(&dt, "extract") {
                        let d_clean = d_ext.split_whitespace().collect::<Vec<_>>().join(" ");
                        if d_clean.len() > best_ext.len() + 80 {
                            best_ext = d_clean.chars().take(2200).collect();
                            source = "wiki_deep".to_string();
                        }
                    }
                }
            }
            if best_ext.len() >= 30 {
                let rel = extract_phrase_concepts(&best_ext, 4);
                return Ok(Some(PublicKnowledgeCard {
                    title,
                    extract: best_ext,
                    source,
                    bytes_used,
                    related_topics: rel,
                }));
            }
        }
    }

    // 3. arXiv Atom API fallback for scientific / technical concepts
    if is_research_topic(clean) && !cancel.load(Ordering::Relaxed) {
        let ax_url = format!(
            "https://export.arxiv.org/api/query?search_query=all:{}&max_results=1",
            enc.replace('_', "+")
        );
        if let Some(ab) = curl_fetch_compressed(&ax_url, timeout_secs, cancel)? {
            bytes_used = bytes_used.saturating_add(ab.len() as u64);
            let xml = String::from_utf8_lossy(&ab);
            if let Some(entry_pos) = xml.find("<entry>") {
                let entry = &xml[entry_pos..];
                if let (Some(t), Some(sum)) = (
                    parse_first_xml_tag(entry, "title"),
                    parse_first_xml_tag(entry, "summary"),
                ) {
                    let clean_sum: String = sum.chars().take(2200).collect();
                    if clean_sum.len() >= 40 {
                        let rel = extract_phrase_concepts(&clean_sum, 4);
                        return Ok(Some(PublicKnowledgeCard {
                            title: t,
                            extract: clean_sum,
                            source: "arxiv".to_string(),
                            bytes_used,
                            related_topics: rel,
                        }));
                    }
                }
            }
        }
    }
    Ok(None)
}

/// Persists a semantic wormhole bridge between two related topics in `SfbSimplicialBase`.
pub fn record_web_topic_wormhole(root: &Path, src_topic: &str, dst_topic: &str, coherence: f32) {
    let s = sanitize_line_field(src_topic, 32).to_ascii_lowercase();
    let d = sanitize_line_field(dst_topic, 32).to_ascii_lowercase();
    if s.len() < 3 || d.len() < 3 || s == d {
        return;
    }
    let mut base = sfb_load_or_init_base(root);
    let now = now_secs();
    if let Some(ex) = base.bridges.iter_mut().find(|b| b.src_domain == s && b.dst_domain == d) {
        ex.coherence = (0.7 * ex.coherence + 0.3 * coherence).clamp(0.1, 1.0);
        ex.ts = now;
    } else if base.bridges.len() < 64 {
        base.bridges.push(SfbBridgeSimplex {
            src_domain: s.clone(),
            dst_domain: d.clone(),
            kappa: 0.25,
            coherence: coherence.clamp(0.1, 1.0),
            proof_hash: fnv64(format!("{}->{}", s, d).as_bytes()),
            ts: now,
        });
    }
    let _ = sfb_save_base(root, &base);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_flow_profile_initializes_evolves_and_persists() {
        let dir = std::env::temp_dir().join(format!("hrwkv_prof_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = ensure_user_flow_profile_initialized(&dir).expect("init profile");
        assert!(path.is_file());
        let p1 = observe_user_flow_turn(
            &dir,
            "Explain Optical Flow and Dolby Vision in detail with bullet points. I prefer structured technical breakdowns.",
            "Optical flow estimates motion vectors between frames.\n\n- Dolby Vision carries dynamic HDR metadata.",
            true,
            0.88,
        );
        assert!(p1.turns_observed == 1);
        assert!(p1.preferred_depth > 0.62);
        assert!(p1.prefer_bullets > 0.55);
        assert!(!p1.standing_notes.is_empty());
        assert!(p1.interests.iter().any(|i| i.phrase.to_ascii_lowercase().contains("optical flow")));

        // Never overwrite existing profile on re-init
        let _ = ensure_user_flow_profile_initialized(&dir).expect("re-init");
        let loaded = load_user_flow_profile(&dir);
        assert_eq!(loaded.turns_observed, 1);
        let cue = profile_guidance_line(&loaded, "optical flow");
        assert!(cue.contains("User style:") && cue.to_ascii_lowercase().contains("optical flow"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn phrase_extractor_and_frontier_ttl_work() {
        let phrases = extract_phrase_concepts(
            "Compare Symplectic Fiber manifolds with Optical Flow and ignore me@test.com C:\\tmp\\a.rs",
            8,
        );
        assert!(phrases.iter().any(|p| p.eq_ignore_ascii_case("Optical Flow")));
        assert!(!phrases.iter().any(|p| p.contains('@') || p.contains(".rs") || p.contains("tmp")));

        let dir = std::env::temp_dir().join(format!("hrwkv_front_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut f = LearnFrontier::default();
        let now = 1_700_000_000u64;
        frontier_record_fetch(&mut f, "Optical Flow", "etag1", "wiki_deep", 0.9, now);
        save_learn_frontier(&dir, &f).expect("save frontier");
        let f2 = load_learn_frontier(&dir);
        assert!(frontier_is_fresh(&f2, "optical flow", now + 3600, DEFAULT_FRONTIER_TTL_SECS));
        assert!(!frontier_is_fresh(&f2, "optical flow", now + DEFAULT_FRONTIER_TTL_SECS + 10, DEFAULT_FRONTIER_TTL_SECS));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn arxiv_xml_parser_extracts_title_and_summary() {
        let sample = "<feed><entry><title>Symplectic\n  Bundles</title><summary>A study of geometry\n  and phase spaces.</summary></entry></feed>";
        assert_eq!(parse_first_xml_tag(sample, "title").as_deref(), Some("Symplectic Bundles"));
        assert_eq!(parse_first_xml_tag(sample, "summary").as_deref(), Some("A study of geometry and phase spaces."));
    }
}
