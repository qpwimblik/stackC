//! HyperRWKV — Opt-In Continuous Learning Mode (`OFF` on Startup, `<= 1 MB/s` Hard Cap).
//!
//! - Startup & launch default is strictly `OFF` (`ContinuousLearnConfig::default().enabled == false`).
//! - Never runs automatically on system boot or when idle unless the user explicitly turns it ON.
//! - Throttles all supporting network knowledge fetches (`curl --limit-rate 1000k`) AND local
//!   memory-consolidation I/O through a strict `1 MiB/s` (`1,048,576 B/s`) sliding-window limiter.
//! - Interruptible within `<= 50 ms` when the user toggles Continuous Learning OFF or closes the app.
//! - Automatically yields while the user is actively chatting (`user_busy` atomic guard).

use std::collections::{HashSet, VecDeque};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use stackc_lm::deep_latent_think::{
    lm4_shared_latent_think, lt_load_or_init_bridge, lt_save_bridge, lt_train_bridge_and_ties,
};
use stackc_lm::deep_lm4_256m::{load_or_seed_lm4, save_lm4_checkpoint};
use stackc_lm::deep_rwkv7_train::{rwkv_tr_load_or_init_lora, RWKV_TR_HIDDEN_DIM};

use crate::hyper_rwkv_assist::{
    assist_bot_score_topic, assist_ingest_memory_with_cap, format_tps, load_assist_bot_status,
    train_and_judge_assist_bot, HYPER_RWKV_ASSIST_MEM_CAP_BYTES,
};
use crate::hyper_rwkv_engine::{coherence_score, consolidate_online_learning_now};
use crate::hyper_rwkv_memory::{
    consolidate_web_knowledge_with_cap, list_chats, load_chat, HYPER_RWKV_EXT_MEM_CAP_BYTES,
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

/// Extracts clean, non-private candidate knowledge topics from recent conversations.
pub fn extract_learning_topics(root: &Path, visited: &HashSet<String>, max_topics: usize) -> Vec<String> {
    if max_topics == 0 {
        return Vec::new();
    }
    let chats = list_chats(root);
    let mut scores: Vec<(String, usize)> = Vec::new();
    for cs in chats.into_iter().take(8) {
        let Ok(sess) = load_chat(root, &cs.id) else { continue; };
        for msg in sess.messages.iter().rev().take(12) {
            if msg.role != "user" {
                continue;
            }
            for raw_ws in msg.text.split_whitespace() {
                let raw_trim = raw_ws.trim_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>'));
                if raw_trim.is_empty()
                    || raw_trim.contains('@')
                    || raw_trim.contains("://")
                    || raw_trim.contains('\\')
                    || raw_trim.contains('/')
                    || raw_trim.contains('.')
                {
                    continue;
                }
                let clean = raw_trim.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-');
                let clean = clean.trim_matches('-');
                if !is_safe_public_topic(clean) {
                    continue;
                }
                let key = clean.to_ascii_lowercase();
                if visited.contains(&key) {
                    continue;
                }
                // Slight preference for capitalized proper nouns/technical terms.
                let bonus = if clean.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false) {
                    2
                } else {
                    1
                };
                if let Some(entry) = scores.iter_mut().find(|(k, _)| k == &key) {
                    entry.1 = entry.1.saturating_add(bonus);
                } else {
                    scores.push((clean.to_string(), bonus));
                }
            }
        }
    }
    scores.sort_by(|a, b| b.1.cmp(&a.1));
    scores.into_iter().take(max_topics).map(|(k, _)| k).collect()
}

fn percent_encode_component(s: &str) -> String {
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

/// Pure-Rust JSON string field extractor (supports `\"`, `\\`, `\n`, `\t`, `\uXXXX`).
pub fn extract_json_string_field(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\"", key);
    let mut search = json;
    while let Some(pos) = search.find(&needle) {
        let after = search[pos + needle.len()..].trim_start();
        if let Some(rest) = after.strip_prefix(':') {
            let val_s = rest.trim_start();
            if let Some(mut chars) = val_s.strip_prefix('"').map(|x| x.chars()) {
                let mut out = String::new();
                while let Some(ch) = chars.next() {
                    match ch {
                        '"' => return Some(out),
                        '\\' => match chars.next() {
                            Some('"') => out.push('"'),
                            Some('\\') => out.push('\\'),
                            Some('/') => out.push('/'),
                            Some('n') => out.push('\n'),
                            Some('r') => {}
                            Some('t') => out.push(' '),
                            Some('u') => {
                                let mut hex = String::with_capacity(4);
                                for _ in 0..4 {
                                    if let Some(h) = chars.next() {
                                        hex.push(h);
                                    }
                                }
                                if let Ok(cp) = u32::from_str_radix(&hex, 16) {
                                    if let Some(uc) = char::from_u32(cp) {
                                        out.push(uc);
                                    }
                                }
                            }
                            Some(other) => out.push(other),
                            None => break,
                        },
                        other => out.push(other),
                    }
                }
                return None;
            }
        }
        search = &search[pos + needle.len()..];
    }
    None
}

fn extract_opensearch_first_title(json: &str) -> Option<String> {
    // OpenSearch JSON format: ["query", ["Title 1", ...], ...]
    let start = json.find('[')?;
    let rest = &json[start + 1..];
    let list_start = rest.find('[')?;
    let inside = &rest[list_start + 1..];
    let q1 = inside.find('"')?;
    let after_q1 = &inside[q1 + 1..];
    let mut out = String::new();
    let mut chars = after_q1.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                let t = out.trim();
                return if t.is_empty() { None } else { Some(t.to_string()) };
            }
            '\\' => {
                if let Some(n) = chars.next() {
                    if n == '"' || n == '\\' { out.push(n); } else { out.push(' '); }
                }
            }
            other => out.push(other),
        }
    }
    None
}

fn find_curl_exe() -> PathBuf {
    let sys = PathBuf::from(r"C:\Windows\System32\curl.exe");
    if sys.is_file() {
        sys
    } else {
        PathBuf::from("curl.exe")
    }
}

fn curl_get_throttled(url: &str, cancel: &AtomicBool) -> Result<Option<Vec<u8>>, String> {
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let curl = find_curl_exe();
    let mut child = Command::new(&curl)
        .args([
            "-L",
            "-f",
            "-s",
            "-S",
            "--limit-rate",
            HYPER_RWKV_LEARN_CURL_LIMIT,
            "--max-filesize",
            "262144",
            "--max-time",
            "15",
            "--connect-timeout",
            "8",
            "-A",
            "HyperRWKV-ContinuousLearn/1.0",
            url,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("curl spawn failed: {}", e))?;

    let mut stdout = child.stdout.take();
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(None);
        }
        match child.try_wait() {
            Ok(Some(st)) => {
                if !st.success() {
                    return Ok(None);
                }
                let mut buf = Vec::new();
                if let Some(mut so) = stdout.take() {
                    let mut limited = so.by_ref().take(HYPER_RWKV_LEARN_MAX_FETCH_BYTES as u64);
                    let _ = limited.read_to_end(&mut buf);
                }
                return Ok(Some(buf));
            }
            Ok(None) => thread::sleep(Duration::from_millis(40)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("curl wait error: {}", e));
            }
        }
    }
}

/// Fetches a concise public Wikipedia summary for `topic` strictly throttled to `<= 1 MB/s`.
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
    let mut bytes_total = 0u64;
    let enc = percent_encode_component(clean);
    let summary_url = format!("https://en.wikipedia.org/api/rest_v1/page/summary/{}", enc);
    let mut body_opt = curl_get_throttled(&summary_url, cancel)?;
    if let Some(ref b) = body_opt {
        bytes_total = bytes_total.saturating_add(b.len() as u64);
        if !limiter.acquire_bytes(b.len() as u64, cancel) {
            return Ok(None);
        }
    }

    if body_opt.is_none() && !cancel.load(Ordering::Relaxed) {
        let search_url = format!(
            "https://en.wikipedia.org/w/api.php?action=opensearch&search={}&limit=1&format=json",
            enc
        );
        if let Some(sb) = curl_get_throttled(&search_url, cancel)? {
            bytes_total = bytes_total.saturating_add(sb.len() as u64);
            if !limiter.acquire_bytes(sb.len() as u64, cancel) {
                return Ok(None);
            }
            let s_txt = String::from_utf8_lossy(&sb);
            if let Some(canonical) = extract_opensearch_first_title(&s_txt) {
                let c_url = format!(
                    "https://en.wikipedia.org/api/rest_v1/page/summary/{}",
                    percent_encode_component(&canonical)
                );
                body_opt = curl_get_throttled(&c_url, cancel)?;
                if let Some(ref b2) = body_opt {
                    bytes_total = bytes_total.saturating_add(b2.len() as u64);
                    if !limiter.acquire_bytes(b2.len() as u64, cancel) {
                        return Ok(None);
                    }
                }
            }
        }
    }

    let Some(body) = body_opt else { return Ok(None); };
    let text = String::from_utf8_lossy(&body);
    let Some(extract) = extract_json_string_field(&text, "extract") else {
        return Ok(None);
    };
    let clean_extract = extract.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean_extract.len() < 30 {
        return Ok(None);
    }
    let title = extract_json_string_field(&text, "title").unwrap_or_else(|| clean.to_string());
    Ok(Some((title, clean_extract, bytes_total)))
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
        if let Some((title, extract, net_b)) = fetch_topic_knowledge_throttled(&topic, limiter, cancel)? {
            bytes_used = bytes_used.saturating_add(net_b);
            chosen_label = title.clone();
            let written_b = consolidate_web_knowledge_with_cap(
                root,
                &title,
                &extract,
                HYPER_RWKV_EXT_MEM_CAP_BYTES,
            );
            if written_b > 0 {
                engrams_added = 1;
                bytes_used = bytes_used.saturating_add(written_b);
                let _ = limiter.acquire_bytes(written_b, cancel);
            }
            let assist_b = assist_ingest_memory_with_cap(
                root,
                &format!("web:{}", title),
                &format!("{}: {}", title, extract),
                0.50,
                HYPER_RWKV_ASSIST_MEM_CAP_BYTES,
            );
            if assist_b > 0 {
                bytes_used = bytes_used.saturating_add(assist_b);
                let _ = limiter.acquire_bytes(assist_b, cancel);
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
                        let _th = lm4_shared_latent_think(root, &lm4, &bridge, &w[0].text, 2);
                        let h_zero = vec![0.0_f32; RWKV_TR_HIDDEN_DIM];
                        let _ = lt_train_bridge_and_ties(
                            root,
                            &mut bridge,
                            &mut lm4,
                            &[(h_zero, w[0].text.clone(), 0usize, true)],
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

        let os = r#"["jupiter",["Jupiter","Juno"],[],[]]"#;
        assert_eq!(extract_opensearch_first_title(os).as_deref(), Some("Jupiter"));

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
