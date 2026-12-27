//! HyperRWKV — Opt-In Continuous Learning Mode (`OFF` on Startup, `<= 1 MB/s` Hard Cap).
//!
//! - Startup & launch default is strictly `OFF` (`ContinuousLearnConfig::default().enabled == false`).
//! - Never runs automatically on system boot or when idle unless the user explicitly turns it ON.
//! - Throttles all supporting network knowledge fetches (`curl --limit-rate 1000k`) AND local
//!   memory-consolidation I/O through a strict `1 MiB/s` (`1,048,576 B/s`) sliding-window limiter.
//! - Interruptible within `<= 50 ms` when the user toggles Continuous Learning OFF or closes the app.
//! - Automatically yields while the user is actively chatting (`user_busy` atomic guard).

use std::collections::{HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::hyper_rwkv_assist::{
    assist_bot_score_topic, assist_ingest_memory_with_cap, format_tps, load_assist_bot_status,
    train_and_judge_assist_bot, HYPER_RWKV_ASSIST_MEM_CAP_BYTES,
};
use crate::hyper_rwkv_engine::{coherence_score, consolidate_online_learning_now};
use crate::hyper_rwkv_lm_bridge::{
    lm4_shared_latent_think, load_or_seed_lm4, lt_load_or_init_bridge, lt_save_bridge,
    lt_train_bridge_and_ties, rwkv7_native_extract_hidden_and_logits, rwkv_tr_load_or_init_lora,
    save_lm4_checkpoint,
};
use crate::hyper_rwkv_memory::{
    consolidate_web_knowledge_with_cap, list_chats, load_chat, HYPER_RWKV_EXT_MEM_CAP_BYTES,
};
use crate::hyper_rwkv_profile::{
    extract_phrase_concepts, fetch_public_knowledge_card, frontier_is_fresh,
    frontier_record_fetch, load_learn_frontier, load_user_flow_profile, profile_priority_topics,
    record_web_topic_wormhole, save_learn_frontier, DEFAULT_FRONTIER_TTL_SECS,
};
use crate::hyper_rwkv_setup::{init_isolated_rwkv_vault, rwkv_model_ready};

/// Hard cap: 1 MiB/s (`1,048,576` bytes/second) maximum bandwidth/access budget.
pub const HYPER_RWKV_LEARN_MAX_BYTES_PER_SEC: u64 = 1_048_576;
/// Socket-level curl throttle strictly below 1 MiB/s (`1000k` = 1,024,000 B/s).
pub const HYPER_RWKV_LEARN_CURL_LIMIT: &str = "1000k";
/// Per-fetch response ceiling (256 KiB).
pub const HYPER_RWKV_LEARN_MAX_FETCH_BYTES: usize = 256 * 1024;
/// Pause between background learning cycles so CPU/GPU stay quiet.
pub const HYPER_RWKV_LEARN_CYCLE_PAUSE_SECS: u64 = 12;

/// In-memory session configuration. Never persisted as `ON` across restarts.
#[derive(Clone, Debug)]
pub struct ContinuousLearnConfig {
    pub enabled: bool,
    pub max_bytes_per_sec: u64,
    pub web_enrichment: bool,
    pub allow_qlora_update: bool,
}

impl Default for ContinuousLearnConfig {
    fn default() -> Self {
        Self {
            enabled: false, // Strictly OFF on system startup and app launch.
            max_bytes_per_sec: HYPER_RWKV_LEARN_MAX_BYTES_PER_SEC,
            web_enrichment: true,
            allow_qlora_update: true,
        }
    }
}

/// Sliding-window 1-second byte rate limiter enforcing `<= 1 MiB/s`.
#[derive(Clone, Debug)]
pub struct LearnRateLimiter {
    cap_bytes_per_sec: u64,
    window: VecDeque<(Instant, u64)>,
    window_bytes: u64,
    total_bytes: u64,
}

impl LearnRateLimiter {
    pub fn new(cap_bytes_per_sec: u64) -> Self {
        let cap = cap_bytes_per_sec.clamp(16_384, HYPER_RWKV_LEARN_MAX_BYTES_PER_SEC);
        Self {
            cap_bytes_per_sec: cap,
            window: VecDeque::new(),
            window_bytes: 0,
            total_bytes: 0,
        }
    }

    pub fn cap_bytes_per_sec(&self) -> u64 {
        self.cap_bytes_per_sec
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    fn prune(&mut self, now: Instant) {
        let cutoff = Duration::from_secs(1);
        while let Some(&(ts, b)) = self.window.front() {
            if now.saturating_duration_since(ts) >= cutoff {
                self.window_bytes = self.window_bytes.saturating_sub(b);
                self.window.pop_front();
            } else {
                break;
            }
        }
    }

    /// Returns instantaneous throughput over the trailing 1-second window in KiB/s (`<= 1024.0`).
    pub fn current_kbps(&mut self) -> f64 {
        let now = Instant::now();
        self.prune(now);
        (self.window_bytes as f64) / 1024.0
    }

    /// Waits in interruptible `<= 25 ms` slices until `bytes` fits within `cap_bytes_per_sec`.
    /// Returns `false` immediately if `cancel` is set.
    pub fn acquire_bytes(&mut self, bytes: u64, cancel: &AtomicBool) -> bool {
        if bytes == 0 {
            return !cancel.load(Ordering::Relaxed);
        }
        let mut remaining = bytes;
        while remaining > 0 {
            if cancel.load(Ordering::Relaxed) {
                return false;
            }
            let now = Instant::now();
            self.prune(now);
            let avail = self.cap_bytes_per_sec.saturating_sub(self.window_bytes);
            if avail > 0 {
                let take = remaining.min(avail);
                self.window.push_back((now, take));
                self.window_bytes = self.window_bytes.saturating_add(take);
                self.total_bytes = self.total_bytes.saturating_add(take);
                remaining = remaining.saturating_sub(take);
                continue;
            }
            let wait = if let Some(&(oldest, _)) = self.window.front() {
                Duration::from_secs(1)
                    .saturating_sub(now.saturating_duration_since(oldest))
                    .min(Duration::from_millis(25))
                    .max(Duration::from_millis(2))
            } else {
                Duration::from_millis(10)
            };
            thread::sleep(wait);
        }
        !cancel.load(Ordering::Relaxed)
    }
}

#[derive(Clone, Debug, Default)]
pub struct LearnCycleReport {
    pub topic: String,
    pub web_fetched: bool,
    pub bytes_used: u64,
    pub rate_kbps: f64,
    pub engrams_added: usize,
    pub bridge_trained: bool,
    pub lora_step: u32,
    pub bot_stage: String,
    pub bot_ready: bool,
    pub bot_tps: f64,
    pub bot_mem_mb: f64,
    pub summary: String,
}

/// Lowers the background learning thread priority on Windows so interactive apps/games win.
pub fn lower_current_thread_priority() {
    #[cfg(windows)]
    {
        const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadPriority(hThread: isize, nPriority: i32) -> i32;
        }
        // SAFETY: Setting the calling thread's scheduling priority is thread-safe with no aliasing.
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
}

const STOP_WORDS: &[&str] = &[
    "about", "above", "after", "again", "against", "always", "among", "answer", "another",
    "because", "before", "being", "below", "between", "briefly", "build", "could", "doing",
    "during", "email", "every", "explain", "first", "found", "great", "hello", "https",
    "having", "hyper", "hyperrwkv", "hyperwin", "important", "include", "into", "just",
    "know", "large", "learn", "learning", "like", "make", "many", "maybe", "memory", "model",
    "more", "most", "much", "need", "never", "notes", "only", "other", "over", "please",
    "question", "really", "right", "rwkv", "same", "second", "sentence", "short", "should",
    "since", "small", "some", "something", "still", "such", "system", "tell", "thank",
    "thanks", "that", "their", "them", "then", "there", "these", "they", "thing", "think",
    "this", "those", "through", "time", "turn", "under", "understood", "using", "very",
    "want", "well", "were", "what", "when", "where", "which", "while", "with", "within",
    "without", "work", "working", "would", "write", "your",
];

fn is_safe_public_topic(raw: &str) -> bool {
    let low = raw.to_ascii_lowercase();
    if low.len() < 4 || low.len() > 36 {
        return false;
    }
    if low.contains('@')
        || low.contains("://")
        || low.contains("www.")
        || low.contains('\\')
        || low.contains('/')
        || low.contains(".exe")
        || low.contains(".txt")
        || low.contains(".rs")
        || low.contains(".pdf")
    {
        return false;
    }
    if low.chars().all(|c| c.is_ascii_digit() || c == '_' || c == '-') {
        return false;
    }
    if !low.chars().next().map(|c| c.is_ascii_alphabetic()).unwrap_or(false) {
        return false;
    }
    !STOP_WORDS.contains(&low.as_str())
}

/// Extracts clean, non-private multi-word & technical knowledge topics combining recent
/// conversations with `user_info_flow.profile` momentum, skipping fresh `LearnFrontier` entries.
pub fn extract_learning_topics(root: &Path, visited: &HashSet<String>, max_topics: usize) -> Vec<String> {
    if max_topics == 0 {
        return Vec::new();
    }
    let profile = load_user_flow_profile(root);
    let frontier = load_learn_frontier(root);
    let now = stackc::deep_io::now_secs();
    let chats = list_chats(root);
    let mut scores: Vec<(String, f32)> = Vec::new();
    let mut push_topic = |phrase: String, pts: f32| {
        let key = phrase.to_ascii_lowercase();
        if visited.contains(&key)
            || frontier_is_fresh(&frontier, &key, now, DEFAULT_FRONTIER_TTL_SECS)
            || profile.blocked_topics.iter().any(|b| !b.is_empty() && key.contains(b.as_str()))
        {
            return;
        }
        if let Some(entry) = scores.iter_mut().find(|(k, _)| k.to_ascii_lowercase() == key) {
            entry.1 += pts;
        } else {
            scores.push((phrase, pts));
        }
    };

    // Priority 1: evolving user information-flow profile interests (multi-word & momentum-weighted).
    for (phrase, prio) in profile_priority_topics(&profile, max_topics.saturating_mul(2)) {
        push_topic(phrase, prio * 2.5);
    }

    // Priority 2: fresh multi-word phrases & technical terms from recent user turns.
    for cs in chats.into_iter().take(8) {
        let Ok(sess) = load_chat(root, &cs.id) else { continue; };
        for msg in sess.messages.iter().rev().take(12) {
            if msg.role != "user" { continue; }
            for ph in extract_phrase_concepts(&msg.text, 5) {
                if !is_safe_public_topic(&ph.replace(' ', "-")) && !ph.contains(' ') {
                    continue;
                }
                let cap_bonus = if ph.chars().next().is_some_and(|c| c.is_ascii_uppercase()) { 1.5 } else { 1.0 };
                let phrase_bonus = if ph.contains(' ') { 1.8 } else { 1.0 };
                push_topic(ph, cap_bonus * phrase_bonus);
            }
        }
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    scores.into_iter().take(max_topics).map(|(k, _)| k).collect()
}

pub use stackc::deep_io::extract_json_string_field;

/// Fetches a concise public Wikipedia/MediaWiki/arXiv knowledge card strictly throttled to `<= 1 MB/s`.
/// Returns `Ok(None)` if offline, cancelled, or no article matched.
pub fn fetch_topic_knowledge_throttled(
    topic: &str,
    limiter: &mut LearnRateLimiter,
    cancel: &AtomicBool,
) -> Result<Option<(String, String, u64)>, String> {
    let clean = topic.trim();
    if clean.is_empty() || cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let Some(card) = fetch_public_knowledge_card(clean, true, 12, cancel)? else {
        return Ok(None);
    };
    if !limiter.acquire_bytes(card.bytes_used, cancel) {
        return Ok(None);
    }
    Ok(Some((card.title, card.extract, card.bytes_used)))
}

/// Executes one throttled (`<= 1 MB/s`) continuous-learning cycle:
/// optional web summary lookup -> 2 GiB-capped Extended Memory consolidation -> latent bridge
/// alignment -> optional KL-guarded Rank-16 QLoRA update on recent coherent chat pairs.
pub fn run_continuous_learn_cycle(
    root: &Path,
    limiter: &mut LearnRateLimiter,
    visited: &mut HashSet<String>,
    cancel: &AtomicBool,
    user_busy: &AtomicBool,
    allow_qlora: bool,
    override_topic: Option<&str>,
) -> Result<LearnCycleReport, String> {
    if cancel.load(Ordering::Relaxed) || user_busy.load(Ordering::Relaxed) {
        return Ok(LearnCycleReport {
            rate_kbps: limiter.current_kbps(),
            summary: "Yielded (cancelled or user actively chatting).".to_string(),
            ..Default::default()
        });
    }
    init_isolated_rwkv_vault(root)?;

    let topic = if let Some(t) = override_topic.map(str::trim).filter(|s| !s.is_empty()) {
        t.to_string()
    } else {
        let cands = extract_learning_topics(root, visited, 6);
        let ast_st = load_assist_bot_status(root);
        if ast_st.ready_in_action && cands.len() >= 2 {
            let ctx = list_chats(root)
                .first()
                .and_then(|c| load_chat(root, &c.id).ok())
                .map(|s| s.rolling_summary)
                .unwrap_or_default();
            cands
                .into_iter()
                .max_by(|a, b| {
                    let sa = assist_bot_score_topic(root, a, &ctx);
                    let sb = assist_bot_score_topic(root, b, &ctx);
                    sa.total_cmp(&sb)
                })
                .unwrap_or_default()
        } else {
            cands.into_iter().next().unwrap_or_default()
        }
    };

    let mut web_fetched = false;
    let mut bytes_used = 0u64;
    let mut engrams_added = 0usize;
    let mut chosen_label = topic.clone();

    if !topic.is_empty() && !cancel.load(Ordering::Relaxed) && !user_busy.load(Ordering::Relaxed) {
        visited.insert(topic.to_ascii_lowercase());
        if let Some(card) = fetch_public_knowledge_card(&topic, true, 12, cancel)? {
            if !limiter.acquire_bytes(card.bytes_used, cancel) {
                return Ok(LearnCycleReport {
                    topic: chosen_label,
                    rate_kbps: limiter.current_kbps().min(1024.0),
                    summary: "Yielded during throttled web fetch.".to_string(),
                    ..Default::default()
                });
            }
            bytes_used = bytes_used.saturating_add(card.bytes_used);
            chosen_label = card.title.clone();
            let written_b = consolidate_web_knowledge_with_cap(
                root,
                &card.title,
                &card.extract,
                HYPER_RWKV_EXT_MEM_CAP_BYTES,
            );
            if written_b > 0 {
                engrams_added = 1;
                bytes_used = bytes_used.saturating_add(written_b);
                let _ = limiter.acquire_bytes(written_b, cancel);
            }
            let assist_b = assist_ingest_memory_with_cap(
                root,
                &format!("web:{}", card.title),
                &format!("{}: {}", card.title, card.extract),
                0.50,
                HYPER_RWKV_ASSIST_MEM_CAP_BYTES,
            );
            if assist_b > 0 {
                bytes_used = bytes_used.saturating_add(assist_b);
                let _ = limiter.acquire_bytes(assist_b, cancel);
            }
            // Persist into LearnFrontier & wire semantic wormholes into SfbSimplicialBase.
            let mut frontier = load_learn_frontier(root);
            let now = stackc::deep_io::now_secs();
            frontier_record_fetch(&mut frontier, &topic, "", &card.source, 0.85, now);
            if !card.title.eq_ignore_ascii_case(&topic) {
                frontier_record_fetch(&mut frontier, &card.title, "", &card.source, 0.85, now);
            }
            let _ = save_learn_frontier(root, &frontier);
            let prof = load_user_flow_profile(root);
            if let Some(top_dom) = prof.interests.first() {
                record_web_topic_wormhole(root, &top_dom.phrase, &card.title, 0.72);
            }
            for rel in card.related_topics.iter().take(2) {
                record_web_topic_wormhole(root, &card.title, rel, 0.58);
            }
            web_fetched = true;
        }
    }

    let mut bridge_trained = false;
    let mut lora_step = rwkv_tr_load_or_init_lora(root).step;

    let mut bot_stage = "S0:SEED".to_string();
    let mut bot_ready = false;
    let mut bot_tps = 0.0_f64;
    let mut bot_mem_mb = 0.0_f64;

    if !cancel.load(Ordering::Relaxed) && !user_busy.load(Ordering::Relaxed) {
        if let Ok(br) = train_and_judge_assist_bot(root, 12, HYPER_RWKV_ASSIST_MEM_CAP_BYTES) {
            bot_stage = br.new_stage.short_label().to_string();
            bot_ready = br.ready_in_action;
            bot_tps = br.bot_tps;
            bot_mem_mb = br.mem_bytes as f64 / 1_048_576.0;
        }
        // Lightweight SharedLatentBridge alignment on the latest coherent chat pair.
        let mut lm4 = load_or_seed_lm4(root);
        let mut bridge = lt_load_or_init_bridge(root);
        if let Some(cs) = list_chats(root).first() {
            if let Ok(sess) = load_chat(root, &cs.id) {
                if let Some(w) = sess.messages.windows(2).rev().find(|w| w[0].role == "user" && w[1].role == "assistant") {
                    if coherence_score(&w[1].text) >= 0.45 {
                        let th = lm4_shared_latent_think(root, &lm4, &bridge, &w[0].text, 2);
                        // Stage 4 fix: align SharedLatentBridge using real RWKV hidden state (when GPU ready)
                        // or projected S^3 glome thought vector — never an all-zero dummy vector!
                        let pair_prompt = format!("User: {}\n\nAssistant: ", w[0].text.chars().take(280).collect::<String>());
                        let h_real = if rwkv_model_ready(root) {
                            rwkv7_native_extract_hidden_and_logits(root, &pair_prompt)
                                .map(|(h, _, _)| h)
                                .unwrap_or_else(|| bridge.project_64_to_rwkv(&th.glome_vec, 1.0))
                        } else {
                            bridge.project_64_to_rwkv(&th.glome_vec, 1.0)
                        };
                        let _ = lt_train_bridge_and_ties(
                            root,
                            &mut bridge,
                            &mut lm4,
                            &[(h_real, w[0].text.clone(), 0usize, true)],
                        );
                        let _ = lt_save_bridge(root, &bridge);
                        let _ = save_lm4_checkpoint(root, &lm4, "hyper_rwkv_cont_learn");
                        bridge_trained = true;
                    }
                }
                if allow_qlora
                    && rwkv_model_ready(root)
                    && !cancel.load(Ordering::Relaxed)
                    && !user_busy.load(Ordering::Relaxed)
                {
                    if let Ok(lr) = consolidate_online_learning_now(root, &sess) {
                        lora_step = lr.lora_step;
                    }
                }
            }
        }
    }

    let rate_kbps = limiter.current_kbps().min(1024.0);
    let summary = format!(
        "topic={} | web={} | bytes={} | rate={:.1}/1024KB/s | engrams+={} | bridge={} | lora_step={} | bot={} ready={} ({}) mem={:.2}/1024MB",
        if chosen_label.is_empty() { "(local)" } else { &chosen_label },
        web_fetched,
        bytes_used,
        rate_kbps,
        engrams_added,
        bridge_trained,
        lora_step,
        bot_stage,
        bot_ready,
        format_tps(bot_tps),
        bot_mem_mb
    );
    Ok(LearnCycleReport {
        topic: chosen_label,
        web_fetched,
        bytes_used,
        rate_kbps,
        engrams_added,
        bridge_trained,
        lora_step,
        bot_stage,
        bot_ready,
        bot_tps,
        bot_mem_mb,
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper_rwkv_memory::{create_chat, save_chat, ChatMessage};
    use stackc::deep_io::now_secs;

    #[test]
    fn startup_default_is_off_and_cap_is_1mbps() {
        let cfg = ContinuousLearnConfig::default();
        assert!(!cfg.enabled, "continuous learning must default OFF on startup");
        assert_eq!(cfg.max_bytes_per_sec, 1_048_576);
        let clamped = LearnRateLimiter::new(50 * 1_048_576);
        assert_eq!(clamped.cap_bytes_per_sec(), 1_048_576);
    }

    #[test]
    fn rate_limiter_enforces_cap_and_cancels_promptly() {
        let cancel = AtomicBool::new(false);
        let mut lim = LearnRateLimiter::new(65_536);
        assert!(lim.acquire_bytes(65_536, &cancel));
        assert!(lim.current_kbps() <= 65.0);

        let cancel2 = ArcBool(std::sync::Arc::new(AtomicBool::new(false)));
        let c_flag = cancel2.0.clone();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(35));
            c_flag.store(true, Ordering::Relaxed);
        });
        let t0 = Instant::now();
        let ok = lim.acquire_bytes(65_536, &cancel2.0);
        assert!(!ok, "rate limiter must abort promptly when cancelled");
        assert!(t0.elapsed() < Duration::from_millis(250));
    }

    struct ArcBool(std::sync::Arc<AtomicBool>);

    #[test]
    fn json_extract_and_topic_extraction_clean() {
        let j = r#"{"title":"Saturn","extract":"Saturn is the \"sixth\" planet from the Sun.\nRings \u0026 moons."}"#;
        assert_eq!(extract_json_string_field(j, "title").as_deref(), Some("Saturn"));
        let ex = extract_json_string_field(j, "extract").expect("extract");
        assert!(ex.contains("\"sixth\""));
        assert!(ex.contains('&'));

        let dir = std::env::temp_dir().join(format!("hrwkv_learn_topic_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = create_chat(&dir, "Space").expect("chat");
        s.messages.push(ChatMessage {
            role: "user".into(),
            text: "Explain Thermodynamics and email me@example.com or C:\\temp\\foo.rs".into(),
            ts: now_secs(),
            latent_meta: String::new(),
            rag_hits: 0,
        });
        save_chat(&dir, &s).expect("save");
        let topics = extract_learning_topics(&dir, &HashSet::new(), 5);
        assert!(topics.iter().any(|t| t.eq_ignore_ascii_case("Thermodynamics")));
        assert!(!topics.iter().any(|t| t.contains('@') || t.contains(".rs") || t.contains("temp")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
