//! SC Bot Conversation Engine, Internet Search Assist & Strict Work-Utility Filter.
//!
//! Manages up to 2 closeable persistent conversations (`DEEP_CALC_BOT_CHATS.txt`),
//! optionally queries free public internet endpoints (`en.wikipedia.org` and `api.openalex.org`)
//! via WinHTTP, answers through local Ollama (or offline fallback), and strictly filters
//! user communications so ONLY actionable, work-relevant directives enter the
//! `sc_top_runs_deep_calc` work pipeline (`DEEP_CALC_BOT_WORK_SIGNALS.txt` + Neural Pipe).

use std::fs;
use std::path::Path;

use stackc_lm::deep_alpha_evolve_tools::{
    extract_json_string_field, is_inkling_model_name, probe_desktop_ai, query_desktop_ai_opt,
};
use crate::deep_correspondence::record_chat_correspondence_reflection;
use stackc_ai::deep_docs_facade::deep_io::{
    append_progress_log_entry, format_utc_datetime, now_secs, read_text_lossy, sanitize_field,
    write_atomic_str,
};
use stackc_ai::deep_docs_facade::deep_net::unified_https_get;
use stackc_ai::deep_facade::deep_alpha_evolve::read_alpha_evolve_summary;
use stackc_ai::deep_facade::deep_arch_audit::read_arch_audit_summary;
use stackc_ai::deep_facade::deep_brains::read_brains_summary;
use stackc_ai::deep_facade::deep_coworkers::read_coworkers_summary;
use stackc_ai::deep_facade::deep_bug_hunt::read_bug_hunt_summary;
use stackc_ai::deep_facade::deep_neural_pipe::enqueue_pipe_request;
use stackc_lm::deep_extended_mind::{em_consolidate_engram, em_retrieve_associative, EngramKind};
use crate::deep_html_forge::{
    describe_html_engine_human, format_html_evo_prompt_hint, generate_and_proof_single_html,
    record_chat_html_taste_signal,
};
pub use crate::deep_html_forge::{is_html_refinement_followup, is_single_html_generation_request};
use stackc_lm::deep_latent_think::{
    lm4_shared_latent_think, lt_load_or_init_bridge, lt_save_bridge, LatentThoughtPacket64,
    SharedLatentBridge,
};
use stackc_ai::deep_lm_facade::{
    baltrit64_text_signature,
    deep_ai_router::{
        code_intuition_classify, prepare_vram_for_route, select_model_chat_route, AiRouteDecision,
        AiRouteTier,
    },
    deep_rag::{
        format_neural_notes_block, map_focus_to_rag_domain, pack_context_for_inkling_baltrit64,
        record_neural_note,
    },
    retrieve_vault_rag_baltrit64,
};

pub const BOT_CHATS_FILE: &str = "DEEP_CALC_BOT_CHATS.txt";
pub const BOT_WORK_SIGNALS_FILE: &str = "DEEP_CALC_BOT_WORK_SIGNALS.txt";
pub const MAX_OPEN_CONVERSATIONS: usize = 2;
const MAX_MSGS_PER_CONV: usize = 36;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WebSnippet {
    pub source: String,
    pub title: String,
    pub snippet: String,
    pub url: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkUtilityVerdict {
    pub useful: bool,
    pub subsystem: String,
    pub summary: String,
    pub proposed_op: String,
    pub reason: String,
}

#[derive(Clone, Debug, Default)]
pub struct BotMessage {
    pub role: String,
    pub ts: u64,
    pub text: String,
    pub web_sources: String,
    pub work_status: String,
    pub html_path: String,
}

#[derive(Clone, Debug, Default)]
pub struct BotConversation {
    pub id: u64,
    pub model_target: String,
    pub title: String,
    pub created_ts: u64,
    pub updated_ts: u64,
    pub web_enabled: bool,
    pub messages: Vec<BotMessage>,
}

#[derive(Clone, Debug)]
pub struct BotChatStore {
    pub next_id: u64,
    pub active_idx: usize,
    pub conversations: Vec<BotConversation>,
    pub total_signals_adopted: usize,
    pub total_messages_ignored: usize,
}

fn default_model_conv(id: u64, target: &str, title: &str, now: u64) -> BotConversation {
    BotConversation {
        id,
        model_target: target.to_string(),
        title: title.to_string(),
        created_ts: now,
        updated_ts: now,
        web_enabled: true,
        messages: Vec::new(),
    }
}

/// Ensures slot 0 is always `"inkling"` (`Inkling 2M Chat`, migrating any saved `"qwen"` tab)
/// and slot 1 is always `"rwkv"` (`RWKV Chat`), preserving saved message history across restarts.
pub fn ensure_dual_model_tabs(store: &mut BotChatStore) {
    let now = now_secs();
    let existing = std::mem::take(&mut store.conversations);
    let mut inkling_conv: Option<BotConversation> = None;
    let mut rwkv_conv: Option<BotConversation> = None;
    let mut others: Vec<BotConversation> = Vec::new();
    for c in existing {
        if c.model_target == "inkling"
            || c.model_target == "qwen"
            || c.title.eq_ignore_ascii_case("Inkling 2M Chat")
            || c.title.eq_ignore_ascii_case("Qwen Chat")
        {
            if inkling_conv.is_none() {
                inkling_conv = Some(c);
            }
        } else if c.model_target == "rwkv" || c.title.eq_ignore_ascii_case("RWKV Chat") {
            if rwkv_conv.is_none() {
                rwkv_conv = Some(c);
            }
        } else {
            others.push(c);
        }
    }
    for c in others {
        if inkling_conv.is_none() {
            inkling_conv = Some(c);
        } else if rwkv_conv.is_none() {
            rwkv_conv = Some(c);
        }
    }
    let mut primary = inkling_conv
        .unwrap_or_else(|| default_model_conv(1, "inkling", "Inkling 2M Chat", now));
    primary.id = 1;
    primary.model_target = "inkling".to_string();
    primary.title = "Inkling 2M Chat".to_string();
    let mut r = rwkv_conv.unwrap_or_else(|| default_model_conv(2, "rwkv", "RWKV Chat", now));
    r.id = 2;
    r.model_target = "rwkv".to_string();
    r.title = "RWKV Chat".to_string();
    store.conversations = vec![primary, r];
    store.next_id = store.next_id.max(3);
    store.active_idx = store.active_idx.min(1);
}

impl Default for BotChatStore {
    fn default() -> Self {
        let mut s = Self {
            next_id: 3,
            active_idx: 0,
            conversations: Vec::new(),
            total_signals_adopted: 0,
            total_messages_ignored: 0,
        };
        ensure_dual_model_tabs(&mut s);
        s
    }
}

fn escape_chat_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            '|' => out.push_str("\\p"),
            c => out.push(c),
        }
    }
    out
}

fn unescape_chat_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('p') => out.push('|'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

pub fn load_bot_chat_store(ws: &Path) -> BotChatStore {
    let path = ws.join(BOT_CHATS_FILE);
    let Some(raw) = read_text_lossy(&path) else {
        return BotChatStore::default();
    };
    let mut store = BotChatStore {
        next_id: 1,
        active_idx: 0,
        conversations: Vec::new(),
        total_signals_adopted: 0,
        total_messages_ignored: 0,
    };
    let mut cur_conv: Option<BotConversation> = None;

    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("SCBOTCHAT1|") {
            for tok in rest.split('|') {
                if let Some((k, v)) = tok.split_once('=') {
                    match k {
                        "next_id" => store.next_id = v.parse().unwrap_or(1).max(1),
                        "active_idx" => store.active_idx = v.parse().unwrap_or(0),
                        "adopted" => store.total_signals_adopted = v.parse().unwrap_or(0),
                        "ignored" => store.total_messages_ignored = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = line.strip_prefix("CONV|") {
            if let Some(c) = cur_conv.take() {
                if store.conversations.len() < MAX_OPEN_CONVERSATIONS {
                    store.conversations.push(c);
                }
            }
            let mut c = BotConversation::default();
            for tok in rest.split('|') {
                if let Some((k, v)) = tok.split_once('=') {
                    match k {
                        "id" => c.id = v.parse().unwrap_or(1),
                        "model" => c.model_target = unescape_chat_field(v),
                        "created" => c.created_ts = v.parse().unwrap_or(0),
                        "updated" => c.updated_ts = v.parse().unwrap_or(0),
                        "web" => c.web_enabled = v != "0",
                        "title" => c.title = unescape_chat_field(v),
                        _ => {}
                    }
                }
            }
            if c.title.is_empty() {
                c.title = format!("Chat {}", c.id);
            }
            cur_conv = Some(c);
        } else if let Some(rest) = line.strip_prefix("MSG|") {
            if let Some(ref mut c) = cur_conv {
                let mut m = BotMessage::default();
                for tok in rest.split('|') {
                    if let Some((k, v)) = tok.split_once('=') {
                        match k {
                            "role" => m.role = unescape_chat_field(v),
                            "ts" => m.ts = v.parse().unwrap_or(0),
                            "web" => m.web_sources = unescape_chat_field(v),
                            "work" => m.work_status = unescape_chat_field(v),
                            "html" => m.html_path = unescape_chat_field(v),
                            "text" => m.text = unescape_chat_field(v),
                            _ => {}
                        }
                    }
                }
                if !m.role.is_empty() && !m.text.is_empty() {
                    c.messages.push(m);
                }
            }
        }
    }
    if let Some(c) = cur_conv.take() {
        if store.conversations.len() < MAX_OPEN_CONVERSATIONS {
            store.conversations.push(c);
        }
    }
    ensure_dual_model_tabs(&mut store);
    store
}

pub fn save_bot_chat_store(ws: &Path, store: &BotChatStore) -> Result<(), String> {
    let mut out = String::new();
    out.push_str("# SC Bot Persistent Conversation Log & Work-Relevance Ledger\n");
    out.push_str(&format!(
        "SCBOTCHAT1|next_id={}|active_idx={}|adopted={}|ignored={}\n",
        store.next_id.max(1),
        store.active_idx,
        store.total_signals_adopted,
        store.total_messages_ignored
    ));
    for c in store.conversations.iter().take(MAX_OPEN_CONVERSATIONS) {
        out.push_str(&format!(
            "CONV|id={}|model={}|created={}|updated={}|web={}|title={}\n",
            c.id,
            escape_chat_field(&c.model_target),
            c.created_ts,
            c.updated_ts,
            if c.web_enabled { 1 } else { 0 },
            escape_chat_field(&c.title)
        ));
        let start = c.messages.len().saturating_sub(MAX_MSGS_PER_CONV);
        for m in &c.messages[start..] {
            out.push_str(&format!(
                "MSG|role={}|ts={}|web={}|work={}|html={}|text={}\n",
                escape_chat_field(&m.role),
                m.ts,
                escape_chat_field(&m.web_sources),
                escape_chat_field(&m.work_status),
                escape_chat_field(&m.html_path),
                escape_chat_field(&m.text)
            ));
        }
    }
    write_atomic_str(&ws.join(BOT_CHATS_FILE), &out)
}

pub fn create_conversation(store: &mut BotChatStore, title: Option<&str>) -> Result<usize, String> {
    if store.conversations.len() >= MAX_OPEN_CONVERSATIONS {
        return Err(format!(
            "Max {} active conversations allowed. Close one first.",
            MAX_OPEN_CONVERSATIONS
        ));
    }
    let id = store.next_id.max(1);
    store.next_id = id + 1;
    let now = now_secs();
    let label = title
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("Chat {}", id));
    store.conversations.push(BotConversation {
        id,
        model_target: if store.conversations.is_empty() { "qwen".to_string() } else { "rwkv".to_string() },
        title: label,
        created_ts: now,
        updated_ts: now,
        web_enabled: true,
        messages: Vec::new(),
    });
    let idx = store.conversations.len() - 1;
    store.active_idx = idx;
    Ok(idx)
}

/// Clears ONLY the active conversation's messages so the user can start fresh on that tab
/// while keeping the model tab and the sibling model's conversation intact.
pub fn clear_conversation(store: &mut BotChatStore, idx: usize) -> Result<String, String> {
    if idx >= store.conversations.len() {
        return Err("conversation_index_out_of_range".to_string());
    }
    let conv = &mut store.conversations[idx];
    conv.messages.clear();
    conv.updated_ts = now_secs();
    Ok(conv.title.clone())
}

pub fn close_conversation(store: &mut BotChatStore, idx: usize) -> Result<u64, String> {
    if idx >= store.conversations.len() {
        return Err("conversation_index_out_of_range".to_string());
    }
    let removed = store.conversations.remove(idx);
    if store.conversations.is_empty() {
        store.active_idx = 0;
    } else if store.active_idx >= store.conversations.len() {
        store.active_idx = store.conversations.len() - 1;
    } else if idx < store.active_idx {
        store.active_idx = store.active_idx.saturating_sub(1);
    }
    Ok(removed.id)
}

fn encode_url_query(q: &str) -> String {
    let clean: String = q.split_whitespace().take(12).collect::<Vec<_>>().join(" ");
    let mut out = String::with_capacity(clean.len() * 2);
    for b in clean.as_bytes() {
        match *b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' => out.push(*b as char),
            b' ' => out.push('+'),
            v => out.push_str(&format!("%{:02X}", v)),
        }
    }
    out
}

fn strip_html_and_entities(raw: &str) -> String {
    let mut no_tags = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => no_tags.push(ch),
            _ => {}
        }
    }
    let decoded = no_tags
        .replace("&quot;", "\"")
        .replace("&#039;", "'")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">");
    decoded
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(180)
        .collect()
}

fn parse_wikipedia_search_json(json: &str) -> Vec<WebSnippet> {
    let mut out = Vec::new();
    let mut rest = json;
    while out.len() < 2 {
        let Some(pos) = rest.find("\"title\"") else {
            break;
        };
        let slice = &rest[pos..];
        let title = extract_json_string_field(slice, "title").unwrap_or_default();
        let snip = extract_json_string_field(slice, "snippet").unwrap_or_default();
        if !title.is_empty() {
            out.push(WebSnippet {
                source: "Wikipedia".to_string(),
                title: strip_html_and_entities(&title),
                snippet: strip_html_and_entities(&snip),
                url: format!(
                    "https://en.wikipedia.org/wiki/{}",
                    title.replace(' ', "_")
                ),
            });
        }
        rest = &rest[pos + 7..];
    }
    out
}

fn parse_openalex_search_json(json: &str) -> Vec<WebSnippet> {
    let mut out = Vec::new();
    let mut rest = json;
    while out.len() < 2 {
        let Some(pos) = rest.find("\"display_name\"") else {
            break;
        };
        let slice = &rest[pos..];
        let title = extract_json_string_field(slice, "display_name").unwrap_or_default();
        let id_url = extract_json_string_field(slice, "id").unwrap_or_default();
        if title.len() >= 6 && !out.iter().any(|s: &WebSnippet| s.title == title) {
            out.push(WebSnippet {
                source: "OpenAlex".to_string(),
                title: strip_html_and_entities(&title),
                snippet: format!("Research work indexed by OpenAlex ({})", id_url),
                url: id_url,
            });
        }
        rest = &rest[pos + 14..];
    }
    out
}

fn normalize_search_token(raw: &str) -> String {
    let trimmed = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_');
    let low = trimmed.to_ascii_lowercase();
    match low.as_str() {
        "tspline" | "tsplines" | "t-spline" | "t-splines" => "T-spline".to_string(),
        "hfpart" => "particulate simulation".to_string(),
        "wgsl" => "WGSL shader".to_string(),
        "simd" => "SIMD".to_string(),
        "avx2" => "AVX2".to_string(),
        _ => trimmed.to_string(),
    }
}

fn is_web_stop_or_repo_word(low: &str) -> bool {
    matches!(
        low,
        "please" | "hello" | "hi" | "hey" | "could" | "would" | "can" | "you" | "me" | "my"
            | "the" | "a" | "an" | "in" | "on" | "for" | "of" | "to" | "is" | "are" | "was"
            | "with" | "using" | "use" | "about" | "today" | "how" | "what" | "why" | "help"
            | "stackc" | "sc_top_runs" | "sc_top_runs_deep_calc" | "deep_calc" | "ecstatica"
            | "sae" | "sai" | "speedup"
    )
}

fn build_web_search_queries(raw: &str) -> (String, Option<String>) {
    let mut kept = Vec::new();
    for tok in raw.split_whitespace() {
        let cleaned = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_');
        if cleaned.len() < 2 {
            continue;
        }
        let low = cleaned.to_ascii_lowercase();
        if is_web_stop_or_repo_word(&low) {
            continue;
        }
        let norm = normalize_search_token(cleaned);
        if !norm.is_empty() && !kept.iter().any(|k: &String| k.eq_ignore_ascii_case(&norm)) {
            kept.push(norm);
        }
        if kept.len() >= 4 {
            break;
        }
    }
    if kept.is_empty() {
        return (raw.trim().to_string(), None);
    }
    let primary = kept.join(" ");
    let fallback = if kept.len() >= 3 {
        Some(kept[..2].join(" "))
    } else {
        None
    };
    (primary, fallback)
}

fn query_public_web_sources(q: &str) -> Vec<WebSnippet> {
    let encoded = encode_url_query(q);
    if encoded.is_empty() {
        return Vec::new();
    }
    let mut snippets = Vec::new();

    let wiki_path = format!(
        "/w/api.php?action=query&list=search&srsearch={}&srlimit=3&format=json&utf8=1",
        encoded
    );
    if let Ok(body) = unified_https_get("sc_bot_chat", "en.wikipedia.org", &wiki_path, 48 * 1024) {
        snippets.extend(parse_wikipedia_search_json(&body));
    }

    let oa_path = format!(
        "/works?search={}&per-page=3&sort=cited_by_count:desc",
        encoded
    );
    if let Ok(body) = unified_https_get("sc_bot_chat", "api.openalex.org", &oa_path, 64 * 1024) {
        snippets.extend(parse_openalex_search_json(&body));
    }

    snippets.truncate(4);
    snippets
}

/// Fetches up to 4 live public internet context snippets for `query` via WinHTTP.
/// Returns an empty list gracefully when offline or when a request errors out.
pub fn fetch_web_context_for_query(query: &str) -> Vec<WebSnippet> {
    let trimmed = query.trim();
    if trimmed.len() < 3 {
        return Vec::new();
    }
    let (primary, fallback) = build_web_search_queries(trimmed);
    let mut snippets = query_public_web_sources(&primary);
    if snippets.is_empty() {
        if let Some(fb) = fallback {
            snippets = query_public_web_sources(&fb);
        }
    }
    snippets.truncate(4);
    snippets
}

fn contains_any(hay: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| hay.contains(n))
}

fn map_domain_and_op(low: &str) -> (&'static str, &'static str, f64) {
    if contains_any(low, &["particulate", "hfpart", "hair", "fur", "strand", "fluid"]) {
        ("particulate", "Y:hfpart(all)", 2.35)
    } else if contains_any(
        low,
        &[
            "ecstatica", "tspline", "hyperfocal", "engine", "tile", "shader", "render", "fps",
            "perf", "solis", "studio",
        ],
    ) {
        ("engine", "Y:ecstatica(profile)", 2.60)
    } else if contains_any(low, &["arch", "monolith", "coupling", "cycle", "refactor", "split", "consolidat", "health"]) {
        ("arch", "U:arch(scan)", 2.40)
    } else if contains_any(low, &["bug", "crash", "unwrap", "panick", "safety"]) {
        ("bug_hunt", "U:deep(bug_hunt)", 2.75)
    } else if contains_any(low, &["sae", "sai", "bundle", "compress", "dedup"]) {
        ("sae", "A:audit(all)", 2.45)
    } else if contains_any(low, &["solver", "sat", "color3", "altbt", "poly4", "msop"]) {
        ("solver", "Z:preset=rand150", 2.25)
    } else if contains_any(low, &["compiler", "optimizer", "verifier", "vm", "codegen", "wgsl", "simd", "avx2", "cache", "q:all"]) {
        ("compiler", "O:all", 2.30)
    } else if contains_any(low, &["alpha_evolve", "alphaevolve", "brain", "evolve", "sota", "research", "prune"]) {
        ("alpha_evolve", "U:evolve(run)", 2.50)
    } else {
        ("deep_calc", "Q:all", 2.10)
    }
}

/// Evaluates whether a user message contains work-useful signals relative to what `model_role`
/// (`"qwen"` or `"rwkv"`) chooses to work on in `sc_top_runs_deep_calc`.
pub fn evaluate_model_work_utility(
    ws: &Path,
    model_role: &str,
    user_msg: &str,
    snippets: &[WebSnippet],
    ai_model: Option<&str>,
) -> WorkUtilityVerdict {
    let route_owned = ai_model.map(|_| {
        let ai = probe_desktop_ai();
        select_model_chat_route(&ai, model_role == "rwkv", user_msg)
    });
    evaluate_model_work_utility_routed(
        ws,
        model_role,
        user_msg,
        snippets,
        ai_model,
        route_owned.as_ref(),
    )
}

fn evaluate_model_work_utility_routed(
    ws: &Path,
    model_role: &str,
    user_msg: &str,
    snippets: &[WebSnippet],
    ai_model: Option<&str>,
    route_opt: Option<&AiRouteDecision>,
) -> WorkUtilityVerdict {
    let clean = sanitize_field(user_msg);
    let low = clean.to_ascii_lowercase();
    let intui = code_intuition_classify(&low);

    let casual_phrases = [
        "hello", "hi ", "hey ", "good morning", "good evening", "how are you",
        "tell me a joke", "weather", "recipe", "dinner", "movie", "music", "favorite",
    ];
    let explicit_stackc_terms = [
        "stackc", "sc_top_runs", "deep_calc", "ecstatica", "tspline", "hyperfocal",
        "particulate", "hfpart", "sae", "sai", "altbt", "poly4", "color3", "alpha_evolve",
        "alphaevolve", "solis", "wgsl", "simd", "avx2", "monolith", "unwrap",
    ];
    let generic_eng_terms = [
        "engine", "compiler", "optimizer", "verifier", "vm", "codegen", "solver", "sat",
        "bug", "arch", "health", "brain", "tile", "cache", "perf", "fps", "shader",
        "studio", "audit", "sota", "prune", "rwkv", "inkling", "qwen",
    ];
    let explicit_hits = explicit_stackc_terms.iter().filter(|t| low.contains(**t)).count();
    let generic_hits = generic_eng_terms.iter().filter(|t| low.contains(**t)).count();
    let has_explicit = explicit_hits > 0;
    let domain_hits = explicit_hits + generic_hits;
    let has_domain = domain_hits > 0 || intui.confidence >= 0.30;
    let has_action = contains_any(
        &low,
        &[
            "optimize", "optimise", "fix", "audit", "benchmark", "improve", "speedup", "reduce",
            "investigate", "tune", "profile", "refactor", "split", "consolidate", "add", "check",
            "verify", "test", "prune", "research", "focus", "prioritize", "target", "use", "try",
            "implement", "dedup", "faster", "latency",
        ],
    );
    let strong_match = (has_explicit || domain_hits >= 2 || (has_domain && intui.confidence >= 0.34)) && has_action;

    if clean.len() < 8
        || (!has_explicit && !strong_match && casual_phrases.iter().any(|p| low.contains(p)))
        || (!has_explicit && !strong_match && domain_hits == 0 && intui.confidence < 0.16)
    {
        return WorkUtilityVerdict {
            useful: false,
            subsystem: String::new(),
            summary: String::new(),
            proposed_op: String::new(),
            reason: "casual or non-work conversation (BalTrit64 fast gate)".to_string(),
        };
    }

    if !strong_match && ai_model.is_none() {
        return WorkUtilityVerdict {
            useful: false,
            subsystem: String::new(),
            summary: String::new(),
            proposed_op: String::new(),
            reason: if !has_domain {
                "outside stackC/deep_calc engineering scope".to_string()
            } else {
                "observational only; no actionable engineering directive".to_string()
            },
        };
    }

    let (default_sub, default_op, roi) = map_domain_and_op(&low);
    let mut sub = default_sub.to_string();
    let mut op = default_op.to_string();
    let mut summary: String = clean.chars().take(140).collect();

    // Fast-adopt unambiguous stackC action directives without paying an extra LLM gate round-trip.
    let fast_adopt = strong_match && intui.confidence >= 0.24;
    if !fast_adopt && !(strong_match && ai_model.map(is_inkling_model_name).unwrap_or(false)) {
        if let Some(model) = ai_model {
            let model_tag = if model_role == "rwkv" { "RWKV" } else { "Inkling 2M" };
            let web_hint = if snippets.is_empty() {
                "none".to_string()
            } else {
                snippets
                    .iter()
                    .map(|s| format!("{}: {}", s.source, s.title))
                    .collect::<Vec<_>>()
                    .join("; ")
            };
            let gate_prompt = format!(
                "You are {} choosing what to focus on in stackC / sc_top_runs_deep_calc \
(Rust compiler/VM, Ecstatica/T-spline/HF-Conic 3D engine, particulate sim, SAT/3-coloring solvers, \
SAE/SAI bundler, arch & bug audits, 8-brain/4x256M LMs, AlphaEvolve).\n\
IGNORE all casual chat, small talk, or off-topic parts of the message.\n\
Decide whether ANY part of the message is genuinely useful to the work YOU choose to do.\n\
BalTrit64 Intuition: domain={} conf={:.2} op={}\n\
User message: \"{}\"\nWeb context: {}\n\
Answer ONLY 3 lines:\n\
USEFUL: YES or NO\n\
SUBSYSTEM: one of engine|compiler|arch|bug_hunt|sae|solver|particulate|alpha_evolve\n\
SUMMARY: concise <=100 char extract of ONLY the work-useful part",
                model_tag, intui.domain, intui.confidence, intui.recommended_op, clean, web_hint
            );
            let (thr, ngpu, nbatch, nctx, ka) = match route_opt {
                Some(r) => (
                    r.num_threads,
                    r.num_gpu,
                    r.num_batch,
                    r.num_ctx.min(1536),
                    r.keep_alive_primary.as_str(),
                ),
                None => (4, -1, 256, 1536, "3m"),
            };
            let gate_timeout = if is_inkling_model_name(model) { 45 } else { 12 };
            if let Ok(resp) = query_desktop_ai_opt(model, &gate_prompt, 110, gate_timeout, ka, false, thr, ngpu, nbatch, nctx) {
                let mut ai_says_yes = false;
                let mut ai_says_no = false;
                for ln in resp.lines() {
                    let t = ln.trim();
                    if let Some(v) = t.strip_prefix("USEFUL:") {
                        let up = v.trim().to_ascii_uppercase();
                        if up.starts_with("YES") {
                            ai_says_yes = true;
                        } else if up.starts_with("NO") {
                            ai_says_no = true;
                        }
                    } else if let Some(v) = t.strip_prefix("SUBSYSTEM:") {
                        let candidate = v.trim().to_ascii_lowercase();
                        if matches!(
                            candidate.as_str(),
                            "engine" | "compiler" | "arch" | "bug_hunt" | "sae" | "solver" | "particulate" | "alpha_evolve"
                        ) {
                            sub = candidate;
                        }
                    } else if let Some(v) = t.strip_prefix("SUMMARY:") {
                        let s_clean = sanitize_field(v.trim());
                        if s_clean.len() >= 10 {
                            summary = s_clean.chars().take(120).collect();
                        }
                    }
                }
                if !strong_match && (ai_says_no || !ai_says_yes) {
                    return WorkUtilityVerdict {
                        useful: false,
                        subsystem: String::new(),
                        summary: String::new(),
                        proposed_op: String::new(),
                        reason: format!("ignored non-work parts ({} selective gate)", model_tag),
                    };
                }
            } else if !strong_match {
                return WorkUtilityVerdict {
                    useful: false,
                    subsystem: String::new(),
                    summary: String::new(),
                    proposed_op: String::new(),
                    reason: "casual / non-work conversation".to_string(),
                };
            }
        }
    }

    if !matches!(
        op.as_str(),
        "Y:ecstatica(profile)" | "Y:hfpart(all)" | "U:arch(scan)" | "U:deep(bug_hunt)" | "Q:all" | "O:all" | "A:audit(all)" | "U:evolve(run)" | "Z:preset=rand150"
    ) {
        op = "Q:all".to_string();
    }

    let sig_src = if model_role == "rwkv" { "rwkv_chat" } else { "qwen_chat" };
    let _ = enqueue_pipe_request(ws, sig_src, &sub, &op, roi, &summary);
    let sig_line = format!(
        "{}|ts={}|src={}|sub={}|op={}|roi={:.2}|summary={}\n",
        format_utc_datetime(now_secs()),
        now_secs(),
        sig_src,
        sub,
        op,
        roi,
        sanitize_field(&summary)
    );
    let sig_path = ws.join(BOT_WORK_SIGNALS_FILE);
    let mut prev = read_text_lossy(&sig_path).unwrap_or_default();
    let mut lines: Vec<String> = prev.lines().map(str::to_string).collect();
    if lines.len() >= 40 {
        let drop_n = lines.len() - 39;
        lines.drain(0..drop_n);
    }
    lines.push(sig_line.trim_end().to_string());
    prev = lines.join("\n") + "\n";
    let _ = write_atomic_str(&sig_path, &prev);
    let _ = append_progress_log_entry(
        ws,
        sig_src,
        "BOT_WORK_SIGNAL",
        &format!("sub={}|op={}|summary={}", sub, op, sanitize_field(&summary)),
    );

    WorkUtilityVerdict {
        useful: true,
        subsystem: sub,
        summary,
        proposed_op: op,
        reason: format!("adopted by {} selective work listener", model_role),
    }
}

/// Strictly evaluates whether a user chat message contains actionable signal useful to
/// `sc_top_runs_deep_calc` work. Casual chat and off-topic questions are always rejected.
pub fn evaluate_work_utility(
    ws: &Path,
    user_msg: &str,
    snippets: &[WebSnippet],
    ai_model: Option<&str>,
) -> WorkUtilityVerdict {
    evaluate_model_work_utility(ws, "qwen", user_msg, snippets, ai_model)
}

fn build_workspace_context_brief(ws: &Path) -> String {
    let arch = read_arch_audit_summary(ws);
    let bug = read_bug_hunt_summary(ws);
    let ae = read_alpha_evolve_summary(ws);
    let br = read_brains_summary(ws);
    let cw = read_coworkers_summary(ws);
    format!(
        "arch_health={}/100 open={} monoliths={} cycles={}; bugs_open={} fixed={}; ae_week={} gains={} top={}; brains_gens={} elo={}; cw32_gens={} glicko={:.1} regime={}",
        arch.arch_health, arch.open_total, arch.monolith_files, arch.cycles_detected,
        bug.open_total, bug.fixed_total, ae.week_gen, ae.verified_gains, ae.top_track_id,
        br.gens, br.elo, cw.sum_active_gens, cw.avg_glicko, cw.demand_regime
    )
}

fn generate_fallback_reply(
    user_text: &str,
    ws_brief: &str,
    snippets: &[WebSnippet],
    verdict: &WorkUtilityVerdict,
) -> String {
    let mut out = format!(
        "SC Bot processed your message cleanly (live AI model offline/unavailable, responding deterministically).\nLive telemetry: {}.",
        ws_brief
    );
    if !snippets.is_empty() {
        out.push_str("\nWeb lookup highlights:");
        for s in snippets.iter().take(2) {
            out.push_str(&format!("\n- [{}] {}: {}", s.source, s.title, s.snippet));
        }
    }
    if verdict.useful {
        out.push_str(&format!(
            "\nWork engine action: ADOPTED into subsystem `{}` -> queued `{}` ({}).",
            verdict.subsystem, verdict.proposed_op, verdict.summary
        ));
    } else {
        out.push_str(&format!(
            "\nWork engine action: IGNORED ({}) — your input will not alter deep_calc priorities or queues (asked: \"{}\").",
            verdict.reason,
            user_text.trim().chars().take(72).collect::<String>()
        ));
    }
    out
}

/// Processes one full user -> SC Bot turn in `store.conversations[conv_idx]` (text mode).
pub fn process_bot_chat_turn(
    ws: &Path,
    store: &mut BotChatStore,
    conv_idx: usize,
    user_text: &str,
) -> Result<BotMessage, String> {
    process_bot_chat_turn_mode(ws, store, conv_idx, user_text, false)
}

struct CodebaseSymEntry {
    rel: String,
    nm_low: String,
    doc_line: String,
    syms: Vec<(String, String)>, // (original_trimmed, lowercased)
}

fn search_live_codebase_context(ws: &Path, query: &str, max_hits: usize) -> String {
    let low = query.to_ascii_lowercase();
    let toks: Vec<&str> = low
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|w| {
            w.len() >= 3
                && !matches!(
                    *w,
                    "the" | "and" | "for" | "with" | "how" | "what" | "can" | "you" | "about"
                        | "code" | "rust" | "file" | "this" | "that" | "from" | "explain"
                )
        })
        .take(10)
        .collect();
    if toks.is_empty() {
        return String::new();
    }
    const CODE_DIRS: [&str; 14] = [
        "src",
        "src/bin",
        "crates/stackc-lm/src",
        "crates/stackc-lm/src/bin",
        "crates/stackc-ai/src",
        "crates/stackc-ai/src/bin",
        "crates/stackc-bot/src",
        "crates/stackc-bot/src/bin",
        "crates/stackc-hyperwin/src",
        "crates/stackc-hyperwin/src/bin",
        "crates/stackc-dos/src",
        "crates/stackc-dos/src/bin",
        "crates/stackc-games/src",
        "crates/stackc-games/src/bin",
    ];
    let mut file_cnt = 0usize;
    let mut max_mtime = 0u128;
    for rel_dir in CODE_DIRS {
        let Ok(rd) = fs::read_dir(ws.join(rel_dir)) else { continue; };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) != Some("rs") { continue; }
            file_cnt += 1;
            if let Ok(m) = p.metadata() {
                let ns = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
                if ns > max_mtime { max_mtime = ns; }
            }
        }
    }
    static CODE_CACHE: std::sync::OnceLock<std::sync::Mutex<(String, usize, u128, Vec<CodebaseSymEntry>)>> =
        std::sync::OnceLock::new();
    let ws_key = ws.to_string_lossy().into_owned();
    let mu = CODE_CACHE.get_or_init(|| std::sync::Mutex::new((String::new(), 0, 0, Vec::new())));
    let score_entries = |entries: &[CodebaseSymEntry]| -> String {
        let mut scored: Vec<(usize, String)> = Vec::new();
        for e in entries {
            let mut sc = toks.iter().filter(|t| e.nm_low.contains(**t)).count() * 4;
            let mut matched_syms = Vec::new();
            for (orig, tl) in &e.syms {
                let h = toks.iter().filter(|t| tl.contains(**t)).count();
                if h > 0 {
                    sc += h * 2;
                    if matched_syms.len() < 3 {
                        matched_syms.push(orig.as_str());
                    }
                }
            }
            if sc >= 3 {
                let sym_str = if matched_syms.is_empty() {
                    e.doc_line.clone()
                } else {
                    format!("{} | {}", e.doc_line, matched_syms.join("; "))
                };
                scored.push((sc, format!("- {}: {}", e.rel, sym_str)));
            }
        }
        scored.sort_by(|a, b| b.0.cmp(&a.0));
        let mut out = String::new();
        for (_, line) in scored.into_iter().take(max_hits) {
            if out.len() + line.len() + 1 > 1200 {
                break;
            }
            out.push_str(&line);
            out.push('\n');
        }
        out.trim().to_string()
    };
    {
        let g = mu.lock().unwrap_or_else(|e| e.into_inner());
        if g.0 == ws_key && g.1 == file_cnt && g.2 == max_mtime {
            return score_entries(&g.3);
        }
    }
    let mut built = Vec::new();
    for rel_dir in CODE_DIRS {
        let Ok(rd) = fs::read_dir(ws.join(rel_dir)) else { continue; };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) != Some("rs") { continue; }
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            let nm_low = fname.to_ascii_lowercase();
            let Some(txt) = read_text_lossy(&p) else { continue; };
            let mut doc_line = String::new();
            let mut syms = Vec::new();
            for ln in txt.lines() {
                let tr = ln.trim();
                if doc_line.is_empty() && tr.starts_with("//!") {
                    doc_line = tr.trim_start_matches("//!").trim().chars().take(90).collect();
                }
                if tr.starts_with("pub fn ") || tr.starts_with("pub struct ") || tr.starts_with("pub enum ") {
                    let orig: String = tr.chars().take(72).collect();
                    let tl = orig.to_ascii_lowercase();
                    syms.push((orig, tl));
                }
            }
            built.push(CodebaseSymEntry {
                rel: format!("{}/{}", rel_dir, fname),
                nm_low,
                doc_line,
                syms,
            });
        }
    }
    let result = score_entries(&built);
    {
        let mut g = mu.lock().unwrap_or_else(|e| e.into_inner());
        *g = (ws_key, file_cnt, max_mtime, built);
    }
    result
}

/// Converts a local HTML file path into a clickable `file:///` URI with forward slashes.
pub fn format_html_file_uri(path: &Path) -> String {
    let norm = path.to_string_lossy().replace('\\', "/");
    if norm.starts_with('/') {
        format!("file://{}", norm)
    } else {
        format!("file:///{}", norm)
    }
}

/// Strips `<think>` blocks, control tokens, echoed persona labels, and leaked internal prompt lines
/// so chat responses stay clean, warm, and human-readable.
pub fn sanitize_human_readable_chat_reply(raw: &str, persona_name: &str) -> String {
    let mut s = raw.to_string();
    while let Some(st) = s.find("<think>") {
        if let Some(rel_end) = s[st..].find("</think>") {
            s.replace_range(st..st + rel_end + 8, "");
        } else {
            s.truncate(st);
            break;
        }
    }
    for tok in ["<|im_end|>", "<|endoftext|>", "<|im_start|>assistant", "<|im_start|>"] {
        s = s.replace(tok, "");
    }
    let mut trimmed = s.trim();
    for pfx in [
        format!("{}:", persona_name),
        "RWKV:".to_string(),
        "Inkling 2M:".to_string(),
        "Assistant:".to_string(),
    ] {
        if let Some(rest) = trimmed.strip_prefix(&pfx) {
            trimmed = rest.trim_start();
        }
    }
    let mut kept_lines: Vec<&str> = Vec::new();
    let mut blank_run = 0usize;
    for ln in trimmed.lines() {
        let lt = ln.trim_start();
        let leaked = lt.starts_with("WORK ENGINE STATUS:")
            || lt.starts_with("Shared Latent Thought:")
            || lt.starts_with("[MODE:")
            || lt.starts_with("Telemetry is:")
            || lt.starts_with("Local Vault RAG (BalTrit64):");
        if leaked {
            continue;
        }
        if lt.is_empty() {
            blank_run += 1;
            if blank_run <= 1 {
                kept_lines.push("");
            }
        } else {
            blank_run = 0;
            kept_lines.push(ln.trim_end());
        }
    }
    kept_lines.join("\n").trim().to_string()
}

/// Proof-gates a chat turn before allowing it to update Extended Mind, 8 GiB Neural DB,
/// Shared Latent Bridge, or the HTML user-evolution profile.
pub fn proof_chat_turn_for_learning(prompt: &str, reply: &str) -> (bool, f32, &'static str) {
    let rt = reply.trim();
    if rt.len() < 24 {
        return (false, 0.0, "too_short");
    }
    let words: Vec<&str> = rt.split_whitespace().collect();
    let mut uniq = words.clone();
    uniq.sort_unstable();
    uniq.dedup();
    let uniq_ratio = if words.is_empty() {
        0.0
    } else {
        (uniq.len() as f32) / (words.len() as f32)
    };
    if words.len() >= 12 && uniq_ratio < 0.34 {
        return (false, uniq_ratio, "repetition_collapse");
    }
    if rt.matches("```").count() % 2 != 0 {
        return (false, 0.2, "unclosed_code_fence");
    }
    let low_r = rt.to_ascii_lowercase();
    if (low_r.contains("fn ") && low_r.contains("```rust"))
        && (low_r.contains("todo!(") || low_r.contains("unimplemented!("))
    {
        return (false, 0.25, "stub_code");
    }
    let q_sig = baltrit64_text_signature(prompt);
    let r_sig = baltrit64_text_signature(rt);
    let cos = q_sig.cosine_f32(r_sig);
    let p_low = prompt.to_ascii_lowercase();
    let shared_tok = p_low
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|w| w.len() >= 4)
        .any(|w| low_r.contains(w));
    let polite_general = rt.len() >= 40 && uniq_ratio >= 0.50;
    if cos < 0.04 && !shared_tok && !polite_general {
        return (false, cos.max(0.0), "low_relevance");
    }
    let q = (0.45 * uniq_ratio.min(1.0) + 0.35 * cos.clamp(0.0, 1.0) + 0.20 * if shared_tok { 1.0 } else { 0.5 })
        .clamp(0.3, 1.0);
    (true, q, "proofed")
}

fn handle_html_forge_chat_turn(
    ws: &Path,
    store: &mut BotChatStore,
    conv_idx: usize,
    effective_prompt: &str,
) -> Result<BotMessage, String> {
    let bot_msg = match generate_and_proof_single_html(ws, effective_prompt, None, true) {
        Ok(res) => {
            record_chat_correspondence_reflection(ws, true, true, res.repair_rounds, true, effective_prompt, &res.filename);
            let file_uri = format_html_file_uri(&res.path);
            let kb = (res.bytes as f64) / 1024.0;
            let engine_desc = describe_html_engine_human(res.used_engine);
            BotMessage {
                role: "bot".to_string(),
                ts: now_secs(),
                text: format!(
                    "Ready! I built and verified \"{}\" ({}/{} proof checks passed).\nWhat's inside: {} ({}).\nSaved file: {} ({:.1} KB in sae_lib\\htmls)\nOpen link: {}",
                    res.title,
                    res.proof.passed_count,
                    res.proof.total_count,
                    res.summary_human,
                    engine_desc,
                    res.filename,
                    kb,
                    file_uri
                ),
                web_sources: "offline self-contained HTML5".to_string(),
                work_status: format!(
                    "Verified {}/{} proofs · Learned (Evo #{})",
                    res.proof.passed_count, res.proof.total_count, res.evo_level
                ),
                html_path: res.path.to_string_lossy().into_owned(),
            }
        }
        Err(e) => {
            record_chat_correspondence_reflection(ws, true, false, 4, false, effective_prompt, &e);
            BotMessage {
            role: "bot".to_string(),
            ts: now_secs(),
            text: format!(
                "I couldn't save that HTML app yet because it didn't pass every safety and quality check ({}). Try rephrasing what you want it to do and I'll rebuild and re-verify it.",
                e
            ),
            web_sources: "local proofer".to_string(),
            work_status: "HTML proof blocked (not saved)".to_string(),
            html_path: String::new(),
        }
        },
    };
    let conv = &mut store.conversations[conv_idx];
    conv.updated_ts = bot_msg.ts;
    conv.messages.push(bot_msg.clone());
    if conv.messages.len() > MAX_MSGS_PER_CONV {
        let drop_n = conv.messages.len() - MAX_MSGS_PER_CONV;
        conv.messages.drain(0..drop_n);
    }
    store.active_idx = conv_idx;
    save_bot_chat_store(ws, store)?;
    Ok(bot_msg)
}

#[allow(clippy::too_many_arguments)]
fn apply_proofed_chat_learning(
    ws: &Path,
    clean_in: &str,
    reply: &str,
    verdict_useful: bool,
    has_codebase_hits: bool,
    thought_pkt: &stackc_lm::deep_latent_think::LatentThoughtPacket64,
    bridge: &mut stackc_lm::deep_latent_think::SharedLatentBridge,
) -> Option<String> {
    let (passed, quality, _reason) = proof_chat_turn_for_learning(clean_in, reply);
    if !passed {
        return None;
    }
    let low = format!("{} {}", clean_in, reply).to_ascii_lowercase();
    let is_html_related = [
        "html", "css", "canvas", "web app", "ui", "dashboard", "game", "layout", "theme", "slider",
    ]
    .iter()
    .any(|k| low.contains(k));
    let is_code_related = has_codebase_hits
        || verdict_useful
        || ["rust", "code", "function", "bug", "shader", "script", "app"]
            .iter()
            .any(|k| low.contains(k));

    let insight = format!(
        "Q: {} | A: {}",
        clean_in.chars().take(180).collect::<String>(),
        reply.chars().take(380).collect::<String>()
    );
    let kind = if is_html_related {
        EngramKind::HtmlAppPattern
    } else if is_code_related {
        EngramKind::CodePattern
    } else {
        EngramKind::ChatInsight
    };
    let dom_idx = if is_html_related { 2 } else if is_code_related { 1 } else { 3 };
    let _ = em_consolidate_engram(ws, kind, dom_idx, &insight, Some(&thought_pkt.glome_vec), 0.14 + quality * 0.12, false);

    let ndb_cat = if is_html_related {
        stackc_lm::deep_extended_mind::deep_neural_db::NeuralDbCategory::WebHtmlAppCraft
    } else if is_code_related {
        stackc_lm::deep_extended_mind::deep_neural_db::NeuralDbCategory::UltraCoderAgent
    } else {
        stackc_lm::deep_extended_mind::deep_neural_db::NeuralDbCategory::GeneralChatReasoning
    };
    let _ = stackc_lm::deep_extended_mind::deep_neural_db::ndb_record_thought_or_fact(
        ws,
        ndb_cat,
        stackc_lm::deep_extended_mind::deep_neural_db::NeuralDbSource::ChatDistill,
        &clean_in.chars().take(80).collect::<String>(),
        &insight,
        false,
        true,
    );

    let mut evo_badge = "Proofed & learned".to_string();
    if is_html_related || is_code_related {
        let evo_n = record_chat_html_taste_signal(ws, clean_in, reply);
        evo_badge = format!("Proofed & learned (Evo #{})", evo_n);
    }
    if quality >= 0.65 && (verdict_useful || has_codebase_hits || is_html_related) {
        bridge.record_verified_thought(ws, clean_in, dom_idx, thought_pkt, &insight);
        let _ = lt_save_bridge(ws, bridge);
    }
    Some(evo_badge)
}

struct PreparedChatContext {
    persona_name: &'static str,
    is_rwkv_tab: bool,
    snippets: Vec<WebSnippet>,
    web_sources: String,
    web_block: String,
    work_status: String,
    verdict: WorkUtilityVerdict,
    chosen_model_opt: Option<String>,
    route: AiRouteDecision,
    ai_rwkv_model: Option<String>,
    ws_brief: String,
    history_tail: String,
    rag_block: String,
    rag_top_snip: Option<(String, String)>,
    mind_prompt: String,
    ndb_block: String,
    codebase_block: String,
    latent_hint: String,
    html_evo_hint: String,
    lt_br: SharedLatentBridge,
    thought_pkt: LatentThoughtPacket64,
}

fn prepare_bot_chat_context(
    ws: &Path,
    store: &mut BotChatStore,
    conv_idx: usize,
    clean_in: &str,
    voice_mode: bool,
) -> PreparedChatContext {
    let model_target = store.conversations[conv_idx].model_target.clone();
    let is_rwkv_tab = model_target == "rwkv" || conv_idx == 1;
    let model_role = if is_rwkv_tab { "rwkv" } else { "inkling" };
    let persona_name = if is_rwkv_tab { "RWKV" } else { "Inkling 2M" };
    let web_enabled = store.conversations[conv_idx].web_enabled;
    let low_in = clean_in.to_ascii_lowercase();
    let wants_web_voice = low_in.contains("search")
        || low_in.contains("look up")
        || low_in.contains("latest")
        || low_in.contains("news")
        || low_in.contains("wikipedia")
        || low_in.contains("online");
    let snippets = if web_enabled && (!voice_mode || wants_web_voice) {
        let comp = stackc_lm::deep_extended_mind::deep_neural_db::ndb_complement_web_search(
            ws,
            "sc_bot_chat",
            clean_in,
            true,
            4,
        );
        let mapped: Vec<WebSnippet> = comp
            .items
            .into_iter()
            .map(|it| WebSnippet {
                source: if it.from_db { format!("[8GB-DB] {}", it.source) } else { it.source },
                title: it.title,
                snippet: it.summary,
                url: it.url,
            })
            .collect();
        if mapped.is_empty() {
            fetch_web_context_for_query(clean_in)
        } else {
            mapped
        }
    } else {
        Vec::new()
    };

    let ai = probe_desktop_ai();
    let route = select_model_chat_route(&ai, is_rwkv_tab, clean_in);
    prepare_vram_for_route(&ai, &route);
    let chosen_model_opt: Option<String> = if ai.reachable && route.tier != AiRouteTier::NeuralLocal {
        Some(route.primary_model.clone())
    } else {
        None
    };

    let verdict = evaluate_model_work_utility_routed(
        ws,
        model_role,
        clean_in,
        &snippets,
        chosen_model_opt.as_deref(),
        Some(&route),
    );
    if verdict.useful {
        store.total_signals_adopted += 1;
        let _ = record_neural_note(ws, &verdict.subsystem, "bot_chat", &verdict.proposed_op, clean_in, 0.95, true);
    } else {
        store.total_messages_ignored += 1;
    }

    let work_status = if verdict.useful {
        format!("{} ADOPTED -> {} [{}]: {}", persona_name, verdict.subsystem, verdict.proposed_op, verdict.summary)
    } else {
        format!("IGNORED ({})", verdict.reason)
    };
    let web_sources = if snippets.is_empty() {
        if web_enabled { "offline / no hits".to_string() } else { "web assist disabled".to_string() }
    } else {
        snippets.iter().take(3).map(|s| format!("[{}] {}", s.source, s.title)).collect::<Vec<_>>().join(" ; ")
    };

    let ws_brief = build_workspace_context_brief(ws);
    let history_tail = {
        let conv = &store.conversations[conv_idx];
        let n = conv.messages.len();
        if n <= 6 {
            conv.messages.iter().map(|m| format!("{}: {}", m.role.to_ascii_uppercase(), m.text)).collect::<Vec<_>>().join("\n")
        } else {
            let tail_start = n - 4;
            let q_sig = baltrit64_text_signature(clean_in);
            let mut scored_older: Vec<(usize, f32)> = conv.messages[..tail_start]
                .iter()
                .enumerate()
                .filter_map(|(i, m)| {
                    let cos = q_sig.cosine_f32(baltrit64_text_signature(&m.text));
                    if cos >= 0.12 { Some((i, cos)) } else { None }
                })
                .collect();
            scored_older.sort_by(|a, b| b.1.total_cmp(&a.1));
            scored_older.truncate(2);
            if is_rwkv_tab {
                scored_older.sort_by(|a, b| a.1.total_cmp(&b.1));
            } else {
                scored_older.sort_by_key(|&(i, _)| i);
            }
            let mut lines: Vec<String> = scored_older
                .into_iter()
                .map(|(i, _)| {
                    let m = &conv.messages[i];
                    format!("[recalled] {}: {}", m.role.to_ascii_uppercase(), m.text)
                })
                .collect();
            for m in &conv.messages[tail_start..] {
                lines.push(format!("{}: {}", m.role.to_ascii_uppercase(), m.text));
            }
            lines.join("\n")
        }
    };
    let web_block = if snippets.is_empty() {
        "None".to_string()
    } else {
        snippets.iter().map(|s| format!("- [{}] {}: {} ({})", s.source, s.title, s.snippet, s.url)).collect::<Vec<_>>().join("\n")
    };
    let rag_dom = map_focus_to_rag_domain(clean_in).unwrap_or(if is_rwkv_tab { "rwkv_reason" } else { "qwen_reason" });
    let rag_hits = retrieve_vault_rag_baltrit64(ws, clean_in, Some(rag_dom), 3);
    let rag_top_snip = rag_hits.first().map(|h0| (h0.domain.clone(), h0.snippet.chars().take(160).collect()));
    let mut selected_rag: Vec<_> = rag_hits.iter().take(3).collect();
    if is_rwkv_tab {
        selected_rag.reverse();
    }
    let rag_lines: Vec<String> = selected_rag
        .into_iter()
        .map(|h| {
            let snip: String = h.snippet.chars().take(190).collect();
            format!("- [vault:{} s={:.2} a={}] {}", h.domain, h.score, u8::from(h.anchor), snip)
        })
        .collect();
    let notes_ctx = format_neural_notes_block(ws, clean_in, Some(rag_dom), 3, 300, is_rwkv_tab);
    let rag_block_base = match (rag_hits.is_empty(), notes_ctx.is_empty()) {
        (true, true) => "None".to_string(),
        (false, true) => rag_lines.join("\n"),
        (true, false) => format!("Neural Notes (<=16KB):\n{}", notes_ctx),
        (false, false) => format!("{}\nNeural Notes (<=16KB):\n{}", rag_lines.join("\n"), notes_ctx),
    };
    let rag_block = if !is_rwkv_tab
        && chosen_model_opt.as_deref().map(is_inkling_model_name).unwrap_or(false)
        && rag_block_base != "None"
    {
        pack_context_for_inkling_baltrit64(clean_in, &rag_block_base, 1100).0
    } else {
        rag_block_base
    };
    let mind_rec = em_retrieve_associative(ws, clean_in, None, 4);
    let ndb_block = stackc_lm::deep_extended_mind::deep_neural_db::ndb_collect_reasoning_bundle(ws, clean_in, false).prompt_block;
    let codebase_block = search_live_codebase_context(ws, clean_in, 4);
    let lm4_st = stackc_lm::deep_lm4_256m::infer_all_4_mains_o1(ws, clean_in).1;
    let lt_br = lt_load_or_init_bridge(ws);
    let thought_pkt = lm4_shared_latent_think(ws, &lm4_st, &lt_br, clean_in, 3);
    let html_evo_hint = format_html_evo_prompt_hint(ws);
    let latent_hint = format!(
        "loops={} conf={:.2} conflict={} priors={}",
        thought_pkt.loops_executed, thought_pkt.confidence, thought_pkt.conflict_bits, thought_pkt.rag_prior_hits
    );
    PreparedChatContext {
        persona_name, is_rwkv_tab, snippets, web_sources, web_block,
        work_status, verdict, chosen_model_opt, route, ai_rwkv_model: ai.rwkv_model, ws_brief,
        history_tail, rag_block, rag_top_snip, mind_prompt: mind_rec.prompt_block, ndb_block,
        codebase_block, latent_hint, html_evo_hint, lt_br, thought_pkt,
    }
}

/// Processes one user -> SC Bot turn; in `voice_mode`, skips unprompted web lookups and optimizes
/// RWKV/Inkling responses into crisp 2-4 sentence spoken prose for real-time back-and-forth speech.
pub fn process_bot_chat_turn_mode(
    ws: &Path,
    store: &mut BotChatStore,
    conv_idx: usize,
    user_text: &str,
    voice_mode: bool,
) -> Result<BotMessage, String> {
    let clean_in = user_text.trim();
    if clean_in.is_empty() {
        return Err("empty_message".to_string());
    }
    if conv_idx >= store.conversations.len() {
        return Err("invalid_conversation_index".to_string());
    }
    let prev_html_ctx: Option<String> = store.conversations[conv_idx]
        .messages
        .iter()
        .rev()
        .position(|m| !m.html_path.is_empty() || m.text.contains("sae_lib\\htmls"))
        .and_then(|rev_pos| {
            let msgs = &store.conversations[conv_idx].messages;
            let bot_idx = msgs.len().saturating_sub(1 + rev_pos);
            msgs[..bot_idx].iter().rev().find(|m| m.role == "user").map(|m| m.text.clone())
        });
    let now = now_secs();
    {
        let conv = &mut store.conversations[conv_idx];
        conv.updated_ts = now;
        conv.messages.push(BotMessage {
            role: "user".to_string(),
            ts: now,
            text: clean_in.to_string(),
            web_sources: String::new(),
            work_status: String::new(),
            html_path: String::new(),
        });
    }
    if is_single_html_generation_request(clean_in) {
        return handle_html_forge_chat_turn(ws, store, conv_idx, clean_in);
    }
    if is_html_refinement_followup(clean_in, prev_html_ctx.as_deref()) {
        let base_ctx = prev_html_ctx.unwrap_or_default();
        let merged = format!("{} | Refinement: {}", base_ctx.chars().take(160).collect::<String>(), clean_in);
        return handle_html_forge_chat_turn(ws, store, conv_idx, &merged);
    }

    let mut ctx = prepare_bot_chat_context(ws, store, conv_idx, clean_in, voice_mode);
    let reply_text = if let Some(ref model) = ctx.chosen_model_opt {
        let status_instruction = if ctx.verdict.useful {
            format!(
                "WORK ENGINE STATUS: {} — You chose to adopt the work-useful part into `{}`. \
Ignore non-work chatter for scheduling, and feel free to chat naturally about anything else in the user's message.",
                ctx.work_status, ctx.verdict.subsystem
            )
        } else {
            "WORK ENGINE STATUS: IGNORED FOR WORK QUEUE — Nothing in this message needs to enter your deep_calc work queue; \
chat naturally and helpfully with the user about whatever topic they brought up!".to_string()
        };
        let voice_instr = if voice_mode {
            "VOICE CONVERSATION MODE: Reply naturally out loud in 2 to 4 concise spoken sentences in plain prose (no markdown, code fences, or bullet lists).\n"
        } else {
            "STYLE: Write a clear, natural, human-readable reply (no raw internal telemetry dumps, no [MODE:] tags, no echoed headers).\n"
        };
        let chat_prompt = format!(
            "You are {} in sc_top_runs Deep Calc — an expert coding engineer (Rust, Python, JS/TS, HTML5/CSS3, C/systems, algorithms, debugging, architecture) AND deep specialist in the main `stackC` codebase.\n\
You can chat naturally about anything regarding coding, the codebase, science, or general topics.\n\
{}{}\
If relevant to stackC work, Telemetry is: {}\n\
Shared Latent Thought: {}\n{}\n\
Web Context:\n{}\nLocal Vault RAG (BalTrit64):\n{}\n\
Extended Mind (4 GiB consolidated engrams):\n{}\nNeuralized SSD DB (8 GiB):\n{}\n\
Live Codebase Symbols (src/*.rs):\n{}\nRecent Conversation:\n{}\nReply directly as {} in <= {}:",
            ctx.persona_name,
            voice_instr,
            if ctx.html_evo_hint.is_empty() { String::new() } else { format!("{}\n", ctx.html_evo_hint) },
            ctx.ws_brief,
            ctx.latent_hint,
            status_instruction,
            ctx.web_block,
            ctx.rag_block,
            if ctx.mind_prompt.is_empty() { "None" } else { &ctx.mind_prompt },
            if ctx.ndb_block.is_empty() { "None" } else { &ctx.ndb_block },
            if ctx.codebase_block.is_empty() { "None" } else { &ctx.codebase_block },
            ctx.history_tail,
            ctx.persona_name,
            if voice_mode { "4 spoken sentences" } else { "14 lines" }
        );
        let chat_timeout = if is_inkling_model_name(model) { 90 } else { 25 };
        let raw_ai = query_desktop_ai_opt(
            model, &chat_prompt, if voice_mode { 180 } else { 480 }, chat_timeout,
            &ctx.route.keep_alive_primary, false, ctx.route.num_threads, ctx.route.num_gpu,
            ctx.route.num_batch, ctx.route.num_ctx,
        ).unwrap_or_default();
        let cleaned_ai = sanitize_human_readable_chat_reply(&raw_ai, ctx.persona_name);
        if cleaned_ai.is_empty() {
            let mut fb = generate_fallback_reply(clean_in, &ctx.ws_brief, &ctx.snippets, &ctx.verdict);
            fb = fb.replacen("SC Bot", ctx.persona_name, 1);
            if !ctx.codebase_block.is_empty() {
                fb.push_str(&format!("\nLive codebase match:\n{}", ctx.codebase_block));
            } else if let Some((ref dom, ref snip)) = ctx.rag_top_snip {
                fb.push_str(&format!("\nLocal Vault RAG hit: [{}] {}", dom, snip));
            }
            fb
        } else {
            if let Some(learn_badge) = apply_proofed_chat_learning(
                ws, clean_in, &cleaned_ai, ctx.verdict.useful, !ctx.codebase_block.is_empty(),
                &ctx.thought_pkt, &mut ctx.lt_br,
            ) {
                ctx.work_status = format!("{} · {}", ctx.work_status, learn_badge);
                if ctx.verdict.useful {
                    record_chat_correspondence_reflection(ws, false, true, 0, true, clean_in, &ctx.verdict.subsystem);
                }
            }
            cleaned_ai
        }
    } else {
        record_chat_correspondence_reflection(ws, false, false, 0, false, clean_in, "model offline or standby");
        let mut fb = generate_fallback_reply(clean_in, &ctx.ws_brief, &ctx.snippets, &ctx.verdict);
        if ctx.is_rwkv_tab {
            fb = format!("[RWKV offline/standby — {}] {}", ctx.ai_rwkv_model.as_deref().unwrap_or("rwkv7:3b"), fb);
        }
        if !ctx.codebase_block.is_empty() {
            fb.push_str(&format!("\nLive codebase match:\n{}", ctx.codebase_block));
        }
        if let Some((ref dom, ref snip)) = ctx.rag_top_snip {
            fb.push_str(&format!("\nLocal Vault RAG hit: [{}] {}", dom, snip));
        }
        fb
    };

    let bot_msg = BotMessage {
        role: "bot".to_string(),
        ts: now_secs(),
        text: reply_text,
        web_sources: ctx.web_sources,
        work_status: ctx.work_status,
        html_path: String::new(),
    };
    let conv = &mut store.conversations[conv_idx];
    conv.updated_ts = bot_msg.ts;
    conv.messages.push(bot_msg.clone());
    if conv.messages.len() > MAX_MSGS_PER_CONV {
        let drop_n = conv.messages.len() - MAX_MSGS_PER_CONV;
        conv.messages.drain(0..drop_n);
    }
    store.active_idx = conv_idx;
    save_bot_chat_store(ws, store)?;
    Ok(bot_msg)
}

/// Self-check verifying persistent Inkling 2M + RWKV tabs, selective per-tab Clear Chat,
/// save/load round-trip across restarts, and selective work-relevance filtering.
pub fn verify_bot_chat_assets() -> bool {
    let mut store = BotChatStore::default();
    if store.conversations.len() != 2
        || store.conversations[0].model_target != "inkling"
        || store.conversations[1].model_target != "rwkv"
    {
        return false;
    }
    store.conversations[0].messages.push(BotMessage {
        role: "user".into(),
        ts: 100,
        text: "inkling saved message".into(),
        web_sources: String::new(),
        work_status: String::new(),
        html_path: String::new(),
    });
    store.conversations[1].messages.push(BotMessage {
        role: "user".into(),
        ts: 101,
        text: "rwkv saved message".into(),
        web_sources: String::new(),
        work_status: String::new(),
        html_path: String::new(),
    });

    let tmp_ws = std::env::temp_dir().join(format!("stackc_scbot_selftest_{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp_ws);
    let save_ok = save_bot_chat_store(&tmp_ws, &store).is_ok();
    let mut loaded = load_bot_chat_store(&tmp_ws);
    let persisted_ok = loaded.conversations.len() == 2
        && loaded.conversations[0].model_target == "inkling"
        && loaded.conversations[1].model_target == "rwkv"
        && loaded.conversations[0].messages.len() == 1
        && loaded.conversations[1].messages.len() == 1;

    let clear_ok = clear_conversation(&mut loaded, 0).is_ok()
        && loaded.conversations[0].messages.is_empty()
        && loaded.conversations[1].messages.len() == 1;

    let casual = evaluate_model_work_utility(&tmp_ws, "inkling", "hi how is the weather today?", &[], None);
    let ambiguous_casual = evaluate_model_work_utility(&tmp_ws, "rwkv", "check my health and tell me a dinner recipe", &[], None);
    let actionable = evaluate_model_work_utility(
        &tmp_ws,
        "rwkv",
        "please optimize ecstatica tspline tile rendering speedup in stackC",
        &[],
        None,
    );
    let _ = fs::remove_dir_all(&tmp_ws);

    save_ok && persisted_ok && clear_ok && !casual.useful && !ambiguous_casual.useful && actionable.useful
}

/// Thin acyclic bridge so `sc_top_runs_deep_calc` stops the managed Inkling sidecar without
/// adding a direct crate/module dependency edge.
pub fn stop_managed_sidecar(ws: &Path) -> bool {
    stackc_lm::deep_latent_think::deep_inkling_sidecar::stop_managed_sidecar(ws)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bot_chat_html_path_roundtrip_and_file_uri() {
        let dir = std::env::temp_dir().join(format!("stackc_chat_html_rt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);
        let mut st = BotChatStore::default();
        let html_p = r"C:\Users\demo\sae_lib\htmls\wave_lab.html";
        st.conversations[1].messages.push(BotMessage {
            role: "bot".into(),
            ts: 42,
            text: "Ready!".into(),
            web_sources: "offline".into(),
            work_status: "Verified 10/10".into(),
            html_path: html_p.into(),
        });
        save_bot_chat_store(&dir, &st).unwrap();
        let loaded = load_bot_chat_store(&dir);
        assert_eq!(loaded.conversations[1].messages[0].html_path, html_p);
        assert_eq!(format_html_file_uri(Path::new(html_p)), "file:///C:/Users/demo/sae_lib/htmls/wave_lab.html");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sanitize_and_proof_gate_enforce_human_readable_learning() {
        let noisy = "<think>internal chain</think>\nRWKV: WORK ENGINE STATUS: IGNORED\nShared Latent Thought: loops=3\nHere is a clean emerald HTML dashboard with smooth sliders and keyboard shortcuts.<|im_end|>";
        let clean = sanitize_human_readable_chat_reply(noisy, "RWKV");
        assert!(!clean.contains("<think>") && !clean.contains("WORK ENGINE STATUS:") && !clean.contains("<|im_end|>"));
        assert!(clean.starts_with("Here is a clean emerald HTML dashboard"));

        let (ok, q, tag) = proof_chat_turn_for_learning("build an emerald html dashboard", &clean);
        assert!(ok && q >= 0.45 && tag == "proofed", "ok={ok} q={q} tag={tag}");

        let (rep_ok, _, rep_tag) = proof_chat_turn_for_learning(
            "explain rust",
            "bad bad bad bad bad bad bad bad bad bad bad bad bad bad bad bad",
        );
        assert!(!rep_ok && rep_tag == "repetition_collapse");

        let (stub_ok, _, stub_tag) = proof_chat_turn_for_learning(
            "write rust fn",
            "```rust\npub fn broken() { todo!(\"later\"); }\n```",
        );
        assert!(!stub_ok && stub_tag == "stub_code");

        let (fence_ok, _, fence_tag) = proof_chat_turn_for_learning("write code", "```rust\npub fn ok() {} // unclosed fence here");
        assert!(!fence_ok && fence_tag == "unclosed_code_fence");
    }
}
