//! 2-Stage Hybrid `BalTrit64` Vault RAG Engine (`POPCNT` Stage-1 Recall -> Lexical + MMR Stage-2).
//!
//! Pure Rust `std` leaf module (`fan_out = 2`: `altbt_swar`, `deep_io`; `cycles = 0`).
//! Keeps an mtime-keyed in-memory `manifest.txt` signature table and a bounded 64-shard
//! body cache so repeat queries across `deep_ai_router`, `deep_alpha_evolve`,
//! `deep_daily_chores`, `deep_sota_research`, `sc_bot_chat`, and `U:lm4(rag)` incur near-zero I/O.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, UNIX_EPOCH};

pub use stackc::altbt_swar::{baltrit64_text_signature, BalTrit64};
use stackc::deep_io::{read_text_lossy, read_text_with_backup, sanitize_field};
use crate::deep_mem_lsh::{BalTritLshIndex, CountMinSketch4x256, HyperLogLog64};
use stackc::ptz_codecs::{ptz_crans_decode, ptz_lz2_decode, ptz_o1rans_decode};
pub use crate::deep_neural_notes::{
    dispatch_neural_notes_cli, distill_neural_notes_from_workspace, format_neural_notes_block,
    load_neural_notes, record_neural_note, retrieve_neural_notes, sample_neural_notes_for_training,
    summarize_neural_notes, NeuralNote, NeuralNotesSummary, MAX_NEURAL_NOTES,
    MAX_NEURAL_NOTES_BYTES,
};

const BODY_CACHE_CAP: usize = 256;
const MAX_CACHED_VPK_BYTES: u64 = 16 * 1024 * 1024;

static RAG_QUERIES: AtomicU64 = AtomicU64::new(0);
static RAG_INDEX_HITS: AtomicU64 = AtomicU64::new(0);
static RAG_BODY_HITS: AtomicU64 = AtomicU64::new(0);
static RAG_DISK_READS: AtomicU64 = AtomicU64::new(0);
static RAG_TOTAL_NS: AtomicU64 = AtomicU64::new(0);
static RAG_LAST_CULL_BP: AtomicU64 = AtomicU64::new(0);
static RWKV_PACK_CALLS: AtomicU64 = AtomicU64::new(0);
static RWKV_LINES_DROPPED: AtomicU64 = AtomicU64::new(0);
static INKLING_PACK_CALLS: AtomicU64 = AtomicU64::new(0);
static INKLING_LINES_DROPPED: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug)]
struct RagIndexEntry {
    sha16: String,
    simhash: u64,
    trit_sig: BalTrit64,
    domain: String,
    source: String,
    quality: f32,
    anchor: bool,
    pack_off: u64,
    pack_clen: u32,
    pack_rlen: u32,
}

struct RagIndexSnapshot {
    /// L1d-resident contiguous `BalTrit64` SoA signatures (1,495 x 16 B = 23.9 KB).
    sigs: Vec<BalTrit64>,
    entries: Vec<RagIndexEntry>,
    lsh: BalTritLshIndex,
}

static RAG_QUERY_SKETCH: OnceLock<Mutex<(CountMinSketch4x256, HyperLogLog64)>> = OnceLock::new();

fn record_rag_query_sketch(query: &str) {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for b in query.trim().to_ascii_lowercase().bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    let mu = RAG_QUERY_SKETCH.get_or_init(|| Mutex::new((CountMinSketch4x256::new(), HyperLogLog64::new())));
    let mut g = match mu.lock() {
        Ok(guard) => guard,
        Err(p) => p.into_inner(),
    };
    g.0.increment(h);
    g.1.add(h);
}

/// Returns `(total_queries_recorded, estimated_unique_queries)` from L1 Count-Min + HyperLogLog sketches.
pub fn rag_query_sketch_stats() -> (u64, f64) {
    let total = RAG_QUERIES.load(Ordering::Relaxed);
    let mu = RAG_QUERY_SKETCH.get_or_init(|| Mutex::new((CountMinSketch4x256::new(), HyperLogLog64::new())));
    let g = match mu.lock() {
        Ok(guard) => guard,
        Err(p) => p.into_inner(),
    };
    (total, g.1.estimate_cardinality())
}

#[derive(Default)]
struct RagCacheState {
    manifest_key: String,
    modified_ns: u128,
    file_len: u64,
    snap: Option<Arc<RagIndexSnapshot>>,
    body_tick: u64,
    bodies: HashMap<String, (u64, Arc<String>)>,
    vpk_key: String,
    vpk_modified_ns: u128,
    vpk_len: u64,
    vpk_bytes: Option<Arc<Vec<u8>>>,
}

static RAG_CACHE: OnceLock<Mutex<RagCacheState>> = OnceLock::new();

#[derive(Clone, Debug)]
pub struct RagShardHit {
    pub sha16: String,
    pub domain: String,
    pub source: String,
    pub score: f32,
    pub stage1_cos: f32,
    pub lex_score: f32,
    pub anchor: bool,
    pub snippet: String,
}

#[derive(Clone, Debug, Default)]
pub struct RagTelemetrySnapshot {
    pub indexed_shards: usize,
    pub trit_covered: usize,
    pub queries: u64,
    pub index_cache_hits: u64,
    pub body_cache_hits: u64,
    pub disk_reads: u64,
    pub avg_us: f64,
    pub last_cull_pct: f64,
}

#[derive(Clone, Debug, Default)]
pub struct RagBenchReport {
    pub shards: usize,
    pub trit_covered: usize,
    pub queries: usize,
    pub stage1_us_per_q: f64,
    pub total_us_per_q: f64,
    pub cull_pct: f64,
    pub mean_top1_score: f32,
    pub unique_hits_pct: f64,
    pub all_hit: bool,
}

/// Strips volatile counters (`ts=`, `cycle=`, `upd_ts=`, etc.) before hashing or `BalTrit64` projection.
pub fn normalize_volatile_corpus_text(raw: &str) -> String {
    let mut cleaned = Vec::new();
    for tok in raw.split(|c: char| c.is_whitespace() || c == '|') {
        if tok.is_empty() {
            continue;
        }
        let low = tok.to_ascii_lowercase();
        let volatile = low.starts_with("ts=")
            || low.starts_with("upd_ts=")
            || low.starts_with("cycle=")
            || low.starts_with("age_s=")
            || low.starts_with("elapsed=")
            || low.starts_with("win_start=")
            || low.starts_with("last_rx_ms=")
            || low.starts_with("runs=")
            || low.starts_with("evals=")
            || low.starts_with("req=")
            || low.starts_with("ok=")
            || low.starts_with("err=")
            || low.starts_with("bytes=");
        if volatile {
            if let Some((k, _)) = tok.split_once('=') {
                cleaned.push(format!("{}=<t>", k));
                continue;
            }
        }
        cleaned.push(tok.to_string());
    }
    cleaned.join(" ")
}

fn vault_manifest_path(ws: &Path) -> PathBuf {
    ws.join("target").join("deep_lm_vault").join("manifest.txt")
}

fn vault_corpus_dir(ws: &Path) -> PathBuf {
    ws.join("target").join("deep_lm_vault").join("corpus")
}

fn manifest_stamp(mp: &Path) -> (u128, u64) {
    let target = if mp.is_file() {
        mp.to_path_buf()
    } else {
        let bak = mp.with_extension("txt.bak");
        if bak.is_file() {
            bak
        } else {
            return (0, 0);
        }
    };
    match fs::metadata(&target) {
        Ok(m) => {
            let mod_ns = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            (mod_ns, m.len())
        }
        Err(_) => (0, 0),
    }
}

fn parse_manifest_entries(txt: &str) -> Vec<RagIndexEntry> {
    let mut entries = Vec::new();
    for line in txt.lines() {
        let Some(rest) = line.trim().strip_prefix("SHARD|") else {
            continue;
        };
        let mut sha16 = String::new();
        let mut simhash = 0u64;
        let mut tp = 0u64;
        let mut tn = 0u64;
        let mut domain = String::from("qwen_reason");
        let mut source = String::from("local_codebase");
        let mut quality = 0.5_f32;
        let mut anchor = false;
        let mut pack_off = 0u64;
        let mut pack_clen = 0u32;
        let mut pack_rlen = 0u32;
        for kv in rest.split('|') {
            if let Some((k, v)) = kv.split_once('=') {
                match k {
                    "id" => sha16 = v.to_string(),
                    "sh" => simhash = u64::from_str_radix(v, 16).unwrap_or(0),
                    "tp" => tp = u64::from_str_radix(v, 16).unwrap_or(0),
                    "tn" => tn = u64::from_str_radix(v, 16).unwrap_or(0),
                    "dom" => domain = v.to_string(),
                    "src" => source = v.to_string(),
                    "q" => quality = v.parse().unwrap_or(0.5),
                    "anc" => anchor = v == "1" || v == "true",
                    "po" => pack_off = v.parse().unwrap_or(0),
                    "pc" => pack_clen = v.parse().unwrap_or(0),
                    "pr" => pack_rlen = v.parse().unwrap_or(0),
                    _ => {}
                }
            }
        }
        if !sha16.is_empty() {
            entries.push(RagIndexEntry {
                sha16,
                simhash,
                trit_sig: BalTrit64::new(tp, tn),
                domain,
                source,
                quality: quality.clamp(0.0, 1.0),
                anchor,
                pack_off,
                pack_clen,
                pack_rlen,
            });
        }
    }
    entries
}

fn load_cached_index_soa(ws: &Path, count_hit: bool) -> Arc<RagIndexSnapshot> {
    let mp = vault_manifest_path(ws);
    let key = mp.to_string_lossy().into_owned();
    let (mod_ns, file_len) = manifest_stamp(&mp);
    let mu = RAG_CACHE.get_or_init(|| Mutex::new(RagCacheState::default()));
    let mut guard = match mu.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if guard.manifest_key == key && guard.modified_ns == mod_ns && guard.file_len == file_len && mod_ns != 0 {
        if let Some(ref snap) = guard.snap {
            if count_hit {
                RAG_INDEX_HITS.fetch_add(1, Ordering::Relaxed);
            }
            return Arc::clone(snap);
        }
    }
    let parsed = match read_text_with_backup(&mp, "DCLMC1|") {
        Some((txt, _)) => parse_manifest_entries(&txt),
        None => Vec::new(),
    };
    let sigs: Vec<BalTrit64> = parsed.iter().map(|e| e.trit_sig).collect();
    let lsh = BalTritLshIndex::build(&sigs);
    let snap = Arc::new(RagIndexSnapshot {
        sigs,
        entries: parsed,
        lsh,
    });
    if guard.manifest_key != key {
        guard.bodies.clear();
        guard.body_tick = 0;
        guard.vpk_bytes = None;
        guard.vpk_modified_ns = 0;
        guard.vpk_len = 0;
    }
    guard.manifest_key = key;
    guard.modified_ns = mod_ns;
    guard.file_len = file_len;
    guard.snap = Some(Arc::clone(&snap));
    snap
}

/// Invalidates the in-memory vault manifest and shard body caches after manifest updates.
pub fn invalidate_rag_cache() {
    let mu = RAG_CACHE.get_or_init(|| Mutex::new(RagCacheState::default()));
    let mut guard = match mu.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    guard.modified_ns = 0;
    guard.file_len = 0;
    guard.snap = None;
    guard.bodies.clear();
    guard.body_tick = 0;
    guard.vpk_bytes = None;
    guard.vpk_modified_ns = 0;
    guard.vpk_len = 0;
}

fn load_vpk_bytes_cached(ws: &Path) -> Option<Arc<Vec<u8>>> {
    let vpk = vault_corpus_dir(ws).join("vault_corpus.vpk");
    let (mod_ns, file_len) = manifest_stamp(&vpk);
    if file_len == 0 || file_len > MAX_CACHED_VPK_BYTES {
        return None;
    }
    let key = vpk.to_string_lossy().into_owned();
    let mu = RAG_CACHE.get_or_init(|| Mutex::new(RagCacheState::default()));
    {
        let guard = match mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if guard.vpk_key == key
            && guard.vpk_modified_ns == mod_ns
            && guard.vpk_len == file_len
            && mod_ns != 0
        {
            if let Some(ref bytes) = guard.vpk_bytes {
                return Some(Arc::clone(bytes));
            }
        }
    }
    let raw = fs::read(&vpk).ok()?;
    let arc = Arc::new(raw);
    let mut guard = match mu.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    guard.vpk_key = key;
    guard.vpk_modified_ns = mod_ns;
    guard.vpk_len = file_len;
    guard.vpk_bytes = Some(Arc::clone(&arc));
    Some(arc)
}

fn decode_vpk_payload(magic: &[u8], data: &[u8], rlen: u32) -> Option<String> {
    let max_out = (rlen as usize).saturating_add(64);
    let raw = if magic == b"VLZ1" {
        ptz_lz2_decode(data, max_out).ok()?
    } else if magic == b"VO1R" {
        ptz_o1rans_decode(data, max_out).ok()?
    } else if magic == b"VCR1" {
        ptz_crans_decode(data, max_out).ok()?
    } else if magic == b"VRW1" {
        data.to_vec()
    } else {
        return None;
    };
    Some(String::from_utf8_lossy(&raw).into_owned())
}

fn read_vpk_shard_raw(ws: &Path, entry: &RagIndexEntry) -> Option<String> {
    if entry.pack_clen == 0 {
        return None;
    }
    let clen = entry.pack_clen as usize;
    if clen > 4 * 1024 * 1024 {
        return None;
    }
    if let Some(vpk_buf) = load_vpk_bytes_cached(ws) {
        let off = usize::try_from(entry.pack_off).ok()?;
        let pay_start = off.checked_add(4)?;
        let pay_end = pay_start.checked_add(clen)?;
        let magic = vpk_buf.get(off..pay_start)?;
        let data = vpk_buf.get(pay_start..pay_end)?;
        return decode_vpk_payload(magic, data, entry.pack_rlen);
    }
    let vpk = vault_corpus_dir(ws).join("vault_corpus.vpk");
    let mut f = File::open(&vpk).ok()?;
    f.seek(SeekFrom::Start(entry.pack_off)).ok()?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).ok()?;
    let mut data = vec![0u8; clen];
    f.read_exact(&mut data).ok()?;
    decode_vpk_payload(&magic, &data, entry.pack_rlen)
}

fn load_shard_body_cached(ws: &Path, entry: &RagIndexEntry) -> Option<Arc<String>> {
    let sha16 = entry.sha16.as_str();
    let mu = RAG_CACHE.get_or_init(|| Mutex::new(RagCacheState::default()));
    {
        let mut guard = match mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let next_tick = guard.body_tick.wrapping_add(1);
        if let Some((tick, body)) = guard.bodies.get_mut(sha16) {
            *tick = next_tick;
            let out = Arc::clone(body);
            guard.body_tick = next_tick;
            RAG_BODY_HITS.fetch_add(1, Ordering::Relaxed);
            return Some(out);
        }
    }
    let raw = if entry.pack_clen > 0 {
        read_vpk_shard_raw(ws, entry)?
    } else {
        if sha16.is_empty() || !sha16.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let path = vault_corpus_dir(ws).join(format!("shard_{}.txt", sha16));
        read_text_lossy(&path)?
    };
    RAG_DISK_READS.fetch_add(1, Ordering::Relaxed);
    let body = raw.split_once('\n').map(|(_, b)| b).unwrap_or(&raw);
    let collapsed = collapse_ws(body);
    if collapsed.is_empty() {
        return None;
    }
    let arc = Arc::new(collapsed);
    let mut guard = match mu.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    guard.body_tick = guard.body_tick.wrapping_add(1);
    let cur_tick = guard.body_tick;
    if !guard.bodies.contains_key(sha16) {
        if guard.bodies.len() >= BODY_CACHE_CAP {
            if let Some(evict_key) = guard
                .bodies
                .iter()
                .min_by_key(|(_, (t, _))| *t)
                .map(|(k, _)| k.clone())
            {
                guard.bodies.remove(&evict_key);
            }
        }
        guard.bodies.insert(sha16.to_string(), (cur_tick, Arc::clone(&arc)));
    }
    Some(arc)
}

fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len().min(2048));
    let mut prev_ws = true;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

pub fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "is" | "it" | "its" | "of" | "to" | "in" | "on" | "at" | "as" | "by" | "be" | "an"
            | "or" | "do" | "does" | "did" | "my" | "me" | "we" | "he" | "she" | "no" | "so"
            | "up" | "if" | "the" | "and" | "for" | "with" | "that" | "this" | "from" | "into"
            | "onto" | "over" | "under" | "what" | "how" | "why" | "can" | "could" | "you"
            | "make" | "use" | "our" | "your" | "are" | "was" | "were" | "been" | "being"
            | "have" | "has" | "had" | "not" | "but" | "all" | "any" | "more" | "most"
            | "very" | "just" | "also" | "about" | "when" | "where" | "which" | "who"
            | "will" | "would" | "should" | "using" | "only" | "now" | "then" | "than"
            | "there" | "their" | "they" | "them"
    )
}

fn extract_query_terms(query: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in query.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != ':') {
        if raw.len() < 3 {
            continue;
        }
        let low = raw.to_ascii_lowercase();
        if is_stopword(&low) {
            continue;
        }
        if seen.insert(low.clone()) {
            out.push(low);
            if out.len() >= 18 {
                break;
            }
        }
    }
    out
}

fn score_body_lexical(body_low: &str, terms: &[String]) -> f32 {
    if terms.is_empty() || body_low.is_empty() {
        return 0.0;
    }
    let mut w_sum = 0.0_f32;
    let mut w_hit = 0.0_f32;
    for t in terms {
        let w = if t.len() >= 6 || t.contains('_') || t.contains(':') {
            2.0_f32
        } else {
            1.0_f32
        };
        w_sum += w;
        if body_low.contains(t.as_str()) {
            w_hit += w;
        }
    }
    let mut base = if w_sum > 0.0 { w_hit / w_sum } else { 0.0 };
    if terms.len() >= 2 {
        for pair in terms.windows(2) {
            let bigram = format!("{} {}", pair[0], pair[1]);
            if body_low.contains(&bigram) {
                base += 0.10;
                break;
            }
        }
    }
    base.clamp(0.0, 1.0)
}

fn strip_file_banner(compact: &str) -> &str {
    if let Some(after_prefix) = compact.strip_prefix("File: ") {
        if let Some((_, rest)) = after_prefix.split_once(' ') {
            let trimmed = rest.trim_start();
            if !trimmed.is_empty() {
                return trimmed;
            }
        }
    }
    compact
}

fn extract_focused_snippet(compact_body: &str, terms: &[String], max_chars: usize) -> String {
    let body = strip_file_banner(compact_body);
    let cap = max_chars.max(48);
    let char_starts: Vec<usize> = body.char_indices().map(|(i, _)| i).collect();
    if char_starts.len() <= cap {
        return body.to_string();
    }
    let body_low = body.to_ascii_lowercase();
    let mut best_char_idx = 0usize;
    let mut best_hits = 0usize;
    let mut step = 0usize;
    while step < char_starts.len() {
        let end_char = (step + cap).min(char_starts.len());
        let s_byte = char_starts[step];
        let e_byte = if end_char < char_starts.len() {
            char_starts[end_char]
        } else {
            body.len()
        };
        let win_low = &body_low[s_byte..e_byte];
        let hits: usize = terms
            .iter()
            .filter(|t| win_low.contains(t.as_str()))
            .map(|t| {
                if t.contains('_') || t.contains(':') {
                    3
                } else if t.len() >= 6 {
                    2
                } else {
                    1
                }
            })
            .sum();
        if hits > best_hits {
            best_hits = hits;
            best_char_idx = step;
        }
        if end_char == char_starts.len() {
            break;
        }
        step += 48;
    }
    // Snap forward to word start if we jumped mid-word inside the document.
    if best_char_idx > 0 {
        let b0 = char_starts[best_char_idx];
        if !body[..b0].ends_with(' ') {
            if let Some(rel) = body[b0..].find(' ') {
                let snapped_byte = b0 + rel + 1;
                if let Some(idx) = char_starts.iter().position(|&b| b >= snapped_byte) {
                    if idx + 32 < char_starts.len() {
                        best_char_idx = idx;
                    }
                }
            }
        }
    }
    let end_char = (best_char_idx + cap).min(char_starts.len());
    let s_byte = char_starts[best_char_idx];
    let e_byte = if end_char < char_starts.len() {
        char_starts[end_char]
    } else {
        body.len()
    };
    body[s_byte..e_byte].trim().to_string()
}

/// Maps free-text task focus strings to one of the 4 LM4 vault domains when strongly indicated.
pub fn map_focus_to_rag_domain(hint: &str) -> Option<&'static str> {
    let h = hint.to_ascii_lowercase();
    if h.contains("rwkv") || h.contains("inkling") || h.contains("vram") || h.contains("ollama") {
        Some("rwkv_reason")
    } else if h.contains("arch")
        || h.contains("bug")
        || h.contains("audit")
        || h.contains("proof")
        || h.contains("pipe")
        || h.contains("monolith")
    {
        Some("sc_mgmt")
    } else if h.contains("evolve")
        || h.contains("harness")
        || h.contains("lm4")
        || h.contains("fisher")
        || h.contains("merge")
        || h.contains("corpus")
        || h.contains("rag")
    {
        Some("harness_evo")
    } else if h.contains("ecstatica")
        || h.contains("hyperfocal")
        || h.contains("tspline")
        || h.contains("conic")
        || h.contains("baltrit")
        || h.contains("hypersat")
        || h.contains("poly4")
    {
        Some("qwen_reason")
    } else {
        None
    }
}

/// 2-stage Hybrid `BalTrit64` RAG retrieval:
/// 1) O(N) `POPCNT` cosine recall over the mtime-cached `manifest.txt` signature table.
/// 2) Exact lexical/identifier reranking + SimHash/cosine MMR duplicate suppression + focused snippet.
pub fn retrieve_vault_rag_baltrit64(
    ws: &Path,
    query: &str,
    domain_opt: Option<&str>,
    top_k: usize,
) -> Vec<RagShardHit> {
    if top_k == 0 || query.trim().len() < 3 {
        return Vec::new();
    }
    let want_k = top_k.min(8);
    let t0 = Instant::now();
    let norm_q = normalize_volatile_corpus_text(query);
    record_rag_query_sketch(&norm_q);
    let q_sig = baltrit64_text_signature(&norm_q);
    if q_sig.active_count() == 0 {
        return Vec::new();
    }
    let snap = load_cached_index_soa(ws, true);
    let sigs = &snap.sigs;
    let entries = &snap.entries;
    if entries.is_empty() {
        return Vec::new();
    }
    let n_total = entries.len();
    let mut stage1: Vec<(usize, f32, f32)> = Vec::new();
    let mut relaxed: Vec<(usize, f32, f32)> = Vec::new();
    let score_idxs = |idxs: &[usize], stage1: &mut Vec<(usize, f32, f32)>, relaxed: &mut Vec<(usize, f32, f32)>| {
        for &idx in idxs {
            let sig = sigs[idx];
            if sig.active_count() == 0 {
                continue;
            }
            let cos = q_sig.cosine_f32(sig);
            if cos <= 0.0 {
                continue;
            }
            let sh = &entries[idx];
            let dom_boost = if domain_opt == Some(sh.domain.as_str()) {
                0.10_f32
            } else {
                0.0
            };
            let anc_boost = if sh.anchor { 0.06_f32 } else { 0.0 };
            let s1 = 0.74 * cos + 0.12 * sh.quality + dom_boost + anc_boost;
            if cos >= 0.08 {
                stage1.push((idx, s1, cos));
            } else {
                relaxed.push((idx, s1, cos));
            }
        }
    };
    if n_total > 128 {
        let lsh_cands = snap
            .lsh
            .query_candidates(q_sig, (want_k * 8).max(32), (want_k * 24).max(96));
        score_idxs(&lsh_cands, &mut stage1, &mut relaxed);
        if stage1.len() + relaxed.len() < want_k {
            stage1.clear();
            relaxed.clear();
            let all: Vec<usize> = (0..n_total).collect();
            score_idxs(&all, &mut stage1, &mut relaxed);
        }
    } else {
        let all: Vec<usize> = (0..n_total).collect();
        score_idxs(&all, &mut stage1, &mut relaxed);
    }
    if stage1.len() < want_k {
        stage1.extend(relaxed);
    }
    stage1.sort_by(|a, b| b.1.total_cmp(&a.1));
    let cand_k = (want_k * 6).clamp(16, 36).min(stage1.len());
    let cull_pct = if n_total > 0 {
        (1.0 - (cand_k as f64 / n_total as f64)).clamp(0.0, 1.0) * 100.0
    } else {
        0.0
    };
    RAG_LAST_CULL_BP.store((cull_pct * 100.0).round() as u64, Ordering::Relaxed);

    let q_terms = extract_query_terms(query);
    struct Cand {
        idx: usize,
        cos: f32,
        lex: f32,
        score: f32,
        body: Arc<String>,
    }
    let mut cands = Vec::with_capacity(cand_k);
    for &(idx, _, cos) in stage1.iter().take(cand_k) {
        let sh = &entries[idx];
        let Some(body) = load_shard_body_cached(ws, sh) else {
            continue;
        };
        let body_low = body.to_ascii_lowercase();
        let lex = score_body_lexical(&body_low, &q_terms);
        let dom_boost = if domain_opt == Some(sh.domain.as_str()) {
            0.07_f32
        } else {
            0.0
        };
        let anc_boost = if sh.anchor { 0.05_f32 } else { 0.0 };
        let score = 0.38 * cos.max(0.0) + 0.42 * lex + 0.08 * sh.quality + dom_boost + anc_boost;
        let score = if !q_terms.is_empty() && lex <= 0.0 {
            score * 0.45
        } else {
            score
        };
        cands.push(Cand {
            idx,
            cos,
            lex,
            score,
            body,
        });
    }
    cands.sort_by(|a, b| b.score.total_cmp(&a.score));

    // Greedy MMR selection with SimHash & high-cosine duplicate suppression.
    let mut picked: Vec<usize> = Vec::with_capacity(want_k);
    let mut used_flags = vec![false; cands.len()];
    while picked.len() < want_k {
        let mut best_pos: Option<usize> = None;
        let mut best_mmr = f32::NEG_INFINITY;
        for (ci, c) in cands.iter().enumerate() {
            if used_flags[ci] {
                continue;
            }
            let e = &entries[c.idx];
            let dup = picked.iter().any(|&pi| {
                let pe = &entries[cands[pi].idx];
                (e.simhash != 0 && e.simhash == pe.simhash) || e.trit_sig.cosine_f32(pe.trit_sig) >= 0.88
            });
            if dup {
                used_flags[ci] = true;
                continue;
            }
            let max_sim = picked
                .iter()
                .map(|&pi| e.trit_sig.cosine_f32(entries[cands[pi].idx].trit_sig).max(0.0))
                .fold(0.0_f32, f32::max);
            let mmr = c.score - 0.22 * max_sim;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_pos = Some(ci);
            }
        }
        match best_pos {
            Some(ci) => {
                used_flags[ci] = true;
                picked.push(ci);
            }
            None => break,
        }
    }

    let hits: Vec<RagShardHit> = picked
        .into_iter()
        .map(|ci| {
            let c = &cands[ci];
            let sh = &entries[c.idx];
            RagShardHit {
                sha16: sh.sha16.clone(),
                domain: sh.domain.clone(),
                source: sh.source.clone(),
                score: c.score,
                stage1_cos: c.cos,
                lex_score: c.lex,
                anchor: sh.anchor,
                snippet: extract_focused_snippet(&c.body, &q_terms, 220),
            }
        })
        .collect();

    RAG_QUERIES.fetch_add(1, Ordering::Relaxed);
    RAG_TOTAL_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    hits
}

/// Formats compact 2-stage vault RAG context lines bounded by `max_total_chars` for LLM prompts.
pub fn format_rag_context_block(
    ws: &Path,
    query: &str,
    domain_opt: Option<&str>,
    top_k: usize,
    snippet_chars: usize,
    max_total_chars: usize,
) -> String {
    let hits = retrieve_vault_rag_baltrit64(ws, query, domain_opt, top_k);
    if hits.is_empty() || max_total_chars == 0 {
        return String::new();
    }
    let lines: Vec<String> = hits
        .into_iter()
        .map(|h| {
            let snip: String = h.snippet.chars().take(snippet_chars.max(40)).collect();
            format!(
                "- [vault:{} s={:.2} l={:.2}] {}",
                h.domain, h.score, h.lex_score, snip
            )
        })
        .collect();
    lines.join("\n").chars().take(max_total_chars).collect()
}

/// Returns live 2-stage RAG index coverage and runtime cache/latency telemetry.
pub fn snapshot_rag_telemetry(ws: &Path) -> RagTelemetrySnapshot {
    let snap = load_cached_index_soa(ws, false);
    let entries = &snap.entries;
    let trit_covered = entries.iter().filter(|e| e.trit_sig.active_count() > 0).count();
    let queries = RAG_QUERIES.load(Ordering::Relaxed);
    let total_ns = RAG_TOTAL_NS.load(Ordering::Relaxed);
    let avg_us = if queries > 0 {
        (total_ns as f64) / ((queries as f64) * 1000.0)
    } else {
        0.0
    };
    RagTelemetrySnapshot {
        indexed_shards: entries.len(),
        trit_covered,
        queries,
        index_cache_hits: RAG_INDEX_HITS.load(Ordering::Relaxed),
        body_cache_hits: RAG_BODY_HITS.load(Ordering::Relaxed),
        disk_reads: RAG_DISK_READS.load(Ordering::Relaxed),
        avg_us,
        last_cull_pct: (RAG_LAST_CULL_BP.load(Ordering::Relaxed) as f64) / 100.0,
    }
}

/// Benchmarks Stage-1 POPCNT scan latency and Stage-2 end-to-end 2-stage RAG retrieval over 6 stackC queries.
pub fn benchmark_vault_rag(ws: &Path) -> RagBenchReport {
    let queries = [
        "hyperfocal conic frustum culling ecstatica tspline ray_bounding_cone_reject_4wide",
        "BalTrit64 W158A8 AVX2 GEMV bitpacking Kleene deadzone cosine",
        "HyperSAT CDCL LBD VSIDS random 1500 UNSAT phase transition",
        "arch DAG monolith ceiling bug hunt deep proof 12 gates",
        "LM4 256M contrastive Fisher TIES partial merge anchor loss",
        "RWKV 3B Inkling 2 Mini RTX 4050 VRAM layer offload router",
    ];
    let snap = load_cached_index_soa(ws, false);
    let sigs = &snap.sigs;
    let entries = &snap.entries;
    let shards = entries.len();
    let trit_covered = sigs.iter().filter(|s| s.active_count() > 0).count();
    if shards == 0 {
        return RagBenchReport::default();
    }

    // Warm index & Stage-1 timing pass over L1d-contiguous BalTrit64 SoA slice
    let t_s1 = Instant::now();
    let mut s1_dummy = 0.0_f32;
    for q in &queries {
        let qs = baltrit64_text_signature(&normalize_volatile_corpus_text(q));
        for &sig in sigs {
            if sig.active_count() > 0 {
                s1_dummy += qs.cosine_f32(sig);
            }
        }
    }
    let _ = s1_dummy;
    let stage1_us_per_q = t_s1.elapsed().as_secs_f64() * 1_000_000.0 / (queries.len() as f64);

    // Warm bodies once then time steady-state 2-stage hybrid retrieval
    for q in &queries {
        let _ = retrieve_vault_rag_baltrit64(ws, q, map_focus_to_rag_domain(q), 3);
    }
    let t_all = Instant::now();
    let mut top1_sum = 0.0_f32;
    let mut all_hit = true;
    let mut total_hits = 0usize;
    let mut unique_ids = HashSet::new();
    for q in &queries {
        let hits = retrieve_vault_rag_baltrit64(ws, q, map_focus_to_rag_domain(q), 3);
        if hits.is_empty() {
            all_hit = false;
        } else {
            top1_sum += hits[0].score;
        }
        for h in hits {
            total_hits += 1;
            unique_ids.insert(h.sha16);
        }
    }
    let total_us_per_q = t_all.elapsed().as_secs_f64() * 1_000_000.0 / (queries.len() as f64);
    let snap = snapshot_rag_telemetry(ws);
    RagBenchReport {
        shards,
        trit_covered,
        queries: queries.len(),
        stage1_us_per_q,
        total_us_per_q,
        cull_pct: snap.last_cull_pct,
        mean_top1_score: top1_sum / (queries.len() as f32),
        unique_hits_pct: if total_hits > 0 {
            (unique_ids.len() as f64) * 100.0 / (total_hits as f64)
        } else {
            0.0
        },
        all_hit,
    }
}

/// CLI handler for `U:lm4(rag|rag_bench|notes|notes_distill|notes_query|note)` invoked by `deep_cli_ops::dispatch_lm4_op`.
pub fn dispatch_lm4_rag_cli(ws: &Path, idx: usize, cmd: &str, arg_raw: &str) -> (bool, String) {
    if matches!(cmd, "notes" | "notes_distill" | "notes_query" | "note") {
        return dispatch_neural_notes_cli(ws, idx, cmd, arg_raw);
    }
    if cmd == "rag_bench" {
        let b = benchmark_vault_rag(ws);
        let snap = snapshot_rag_telemetry(ws);
        return (
            false,
            format!(
                "{}|U|LM4_RAG_BENCH|OK|shards={}|trit={}|q={}|s1_us={:.1}|tot_us={:.1}|cull={:.1}%|top1={:.3}|uniq={:.1}%|all_hit={}|idx_hits={}|body_hits={}|disk={}",
                idx,
                b.shards,
                b.trit_covered,
                b.queries,
                b.stage1_us_per_q,
                b.total_us_per_q,
                b.cull_pct,
                b.mean_top1_score,
                b.unique_hits_pct,
                b.all_hit,
                snap.index_cache_hits,
                snap.body_cache_hits,
                snap.disk_reads
            ),
        );
    }
    let q = if arg_raw.trim().is_empty() {
        "hyperfocal conic ecstatica tspline baltrit64"
    } else {
        arg_raw.trim()
    };
    let hits = retrieve_vault_rag_baltrit64(ws, q, map_focus_to_rag_domain(q), 3);
    let snap = snapshot_rag_telemetry(ws);
    let hit_list: Vec<String> = hits
        .iter()
        .map(|h| {
            format!(
                "{}:{}({:.2}/cos={:.2}/lex={:.2}/a={}):{}",
                h.domain,
                h.sha16,
                h.score,
                h.stage1_cos,
                h.lex_score,
                u8::from(h.anchor),
                sanitize_field(&h.snippet.chars().take(90).collect::<String>())
            )
        })
        .collect();
    (
        false,
        format!(
            "{}|U|LM4_RAG|OK|shards={}|trit={}|hits={}|cull={:.1}%|avg_us={:.1}|results=[{}]",
            idx,
            snap.indexed_shards,
            snap.trit_covered,
            hits.len(),
            snap.last_cull_pct,
            snap.avg_us,
            hit_list.join("; ")
        ),
    )
}

fn is_pinned_context_line(line: &str) -> bool {
    let l = line.trim_start();
    (l.starts_with("[N:") && l.contains("]*"))
        || [
            "Goal:",
            "Question:",
            "Track=",
            "Track:",
            "Topic=",
            "Date:",
            "Role:",
            "Directive:",
            "Oracle=",
            "Genome=",
            "VaultRAG:",
        ]
        .iter()
        .any(|p| l.starts_with(p))
}

fn pack_context_baltrit64_core(
    task_hint: &str,
    raw_context: &str,
    max_chars: usize,
    u_shaped_for_inkling: bool,
) -> (String, usize, usize) {
    let cleaned = raw_context.replace('`', "");
    if max_chars == 0 || cleaned.trim().is_empty() {
        return (String::new(), 0, 0);
    }

    let mut lines: Vec<String> = Vec::new();
    for raw in cleaned.lines() {
        let tr = raw.trim();
        if !tr.is_empty() {
            lines.push(tr.to_string());
        }
    }
    if lines.is_empty() {
        return (String::new(), 0, 0);
    }
    let total_lines = lines.len();

    let mut q_buf = String::from(task_hint);
    for l in &lines {
        if is_pinned_context_line(l) {
            q_buf.push(' ');
            q_buf.push_str(l);
        }
    }
    let q_norm = normalize_volatile_corpus_text(&q_buf);
    let q_sig = baltrit64_text_signature(&q_norm);
    let q_terms = extract_query_terms(&q_buf);

    struct LineCand {
        idx: usize,
        text: String,
        norm: String,
        sig: BalTrit64,
        pinned: bool,
        base_score: f32,
        chars: usize,
    }

    let mut cands = Vec::with_capacity(total_lines);
    for (idx, text) in lines.into_iter().enumerate() {
        let norm = normalize_volatile_corpus_text(&text);
        let sig = baltrit64_text_signature(&norm);
        let cos = if q_sig.active_count() > 0 && sig.active_count() > 0 {
            q_sig.cosine_f32(sig).max(0.0)
        } else {
            0.0
        };
        let lex = score_body_lexical(&text.to_ascii_lowercase(), &q_terms);
        let pinned = is_pinned_context_line(&text);
        let base_score = 0.45 * cos + 0.40 * lex + if pinned { 0.45 } else { 0.0 };
        let chars = text.chars().count();
        cands.push(LineCand {
            idx,
            text,
            norm,
            sig,
            pinned,
            base_score,
            chars,
        });
    }

    let mut chosen: Vec<usize> = Vec::new();
    let mut used = vec![false; cands.len()];
    let mut used_chars = 0usize;

    // Select pinned structural anchors first, then highest-MMR lines until max_chars.
    for pass in 0..2 {
        loop {
            let mut best_ci: Option<usize> = None;
            let mut best_val = f32::NEG_INFINITY;
            for (ci, c) in cands.iter().enumerate() {
                if used[ci] || (pass == 0 && !c.pinned) {
                    continue;
                }
                let dup = chosen.iter().any(|&pi| {
                    let prev = &cands[pi];
                    prev.norm == c.norm
                        || (c.sig.active_count() >= 10
                            && prev.sig.active_count() >= 10
                            && prev.sig.cosine_f32(c.sig) >= 0.88)
                });
                if dup {
                    used[ci] = true;
                    continue;
                }
                let sep = if chosen.is_empty() { 0 } else { 1 };
                if used_chars + sep + c.chars > max_chars && !chosen.is_empty() {
                    continue;
                }
                let max_sim = chosen
                    .iter()
                    .map(|&pi| c.sig.cosine_f32(cands[pi].sig).max(0.0))
                    .fold(0.0_f32, f32::max);
                let mmr = c.base_score - 0.25 * max_sim;
                if mmr > best_val {
                    best_val = mmr;
                    best_ci = Some(ci);
                }
            }
            match best_ci {
                Some(ci) => {
                    used[ci] = true;
                    let sep = if chosen.is_empty() { 0 } else { 1 };
                    used_chars += sep + cands[ci].chars;
                    chosen.push(ci);
                }
                None => break,
            }
        }
    }

    if u_shaped_for_inkling {
        // U-shaped Transformer ordering for Inkling 2 Mini: pinned anchors TOP, filler MIDDLE,
        // highest-scoring exact-identifier lines BOTTOM right before generation.
        let mut pinned_idxs: Vec<usize> = chosen
            .iter()
            .copied()
            .filter(|&ci| cands[ci].pinned)
            .collect();
        let mut unpinned_idxs: Vec<usize> = chosen
            .iter()
            .copied()
            .filter(|&ci| !cands[ci].pinned)
            .collect();
        pinned_idxs.sort_by_key(|&ci| cands[ci].idx);
        unpinned_idxs.sort_by(|&a, &b| {
            cands[a]
                .base_score
                .total_cmp(&cands[b].base_score)
                .then_with(|| cands[a].idx.cmp(&cands[b].idx))
        });
        chosen.clear();
        chosen.extend(pinned_idxs);
        chosen.extend(unpinned_idxs);
    } else {
        // Recency-order ascending by relevance (background first, highest-signal facts & goal LAST).
        chosen.sort_by(|&a, &b| {
            cands[a]
                .base_score
                .total_cmp(&cands[b].base_score)
                .then_with(|| cands[a].idx.cmp(&cands[b].idx))
        });
    }

    let kept = chosen.len();
    let dropped = total_lines.saturating_sub(kept);
    let packed: String = chosen
        .into_iter()
        .map(|ci| cands[ci].text.as_str())
        .collect::<Vec<_>>()
        .join("\n")
        .chars()
        .take(max_chars)
        .collect();
    (packed, kept, dropped)
}

/// Dead-zone + MMR deduplicating, recency-ordered context packer for RWKV's decaying state window.
/// Removes duplicate/low-signal filler and places highest-signal lines LAST (right before RWKV's reply).
pub fn pack_context_for_rwkv_baltrit64(
    task_hint: &str,
    raw_context: &str,
    max_chars: usize,
) -> (String, usize, usize) {
    RWKV_PACK_CALLS.fetch_add(1, Ordering::Relaxed);
    let (packed, kept, dropped) = pack_context_baltrit64_core(task_hint, raw_context, max_chars, false);
    if dropped > 0 {
        RWKV_LINES_DROPPED.fetch_add(dropped as u64, Ordering::Relaxed);
    }
    (packed, kept, dropped)
}

/// U-shaped `BalTrit64` + MMR context packer for Inkling 2 Mini (`IQ1` looped MoE Transformer):
/// anchors pinned invariants at the TOP, places deduplicated filler in the MIDDLE, and puts
/// the highest-scoring exact-identifier lines at the BOTTOM right before generation.
pub fn pack_context_for_inkling_baltrit64(
    task_hint: &str,
    raw_context: &str,
    max_chars: usize,
) -> (String, usize, usize) {
    INKLING_PACK_CALLS.fetch_add(1, Ordering::Relaxed);
    let (packed, kept, dropped) = pack_context_baltrit64_core(task_hint, raw_context, max_chars, true);
    if dropped > 0 {
        INKLING_LINES_DROPPED.fetch_add(dropped as u64, Ordering::Relaxed);
    }
    (packed, kept, dropped)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use stackc::altbt_swar::baltrit64_text_signature;
    use stackc::deep_io::write_durable_with_backup;

    use super::{
        format_rag_context_block, invalidate_rag_cache, map_focus_to_rag_domain,
        normalize_volatile_corpus_text, pack_context_for_inkling_baltrit64,
        pack_context_for_rwkv_baltrit64, retrieve_vault_rag_baltrit64, snapshot_rag_telemetry,
        vault_corpus_dir, vault_manifest_path,
    };

    static RAG_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn write_test_shard(ws: &Path, sha16: &str, simhash: u64, dom: &str, anchor: bool, body: &str) -> String {
        let corp = ws.join("target").join("deep_lm_vault").join("corpus");
        fs::create_dir_all(&corp).unwrap();
        let payload = format!("DOMAIN={}|SOURCE=test|SHA16={}\n{}\n", dom, sha16, body);
        fs::write(corp.join(format!("shard_{}.txt", sha16)), payload).unwrap();
        let tsig = baltrit64_text_signature(&normalize_volatile_corpus_text(body));
        format!(
            "SHARD|id={}|sh={:016x}|dom={}|src=test|bytes={}|q=0.900|ts=1|used=0|n=0|anc={}|tp={:016x}|tn={:016x}",
            sha16,
            simhash,
            dom,
            body.len(),
            usize::from(anchor),
            tsig.pos,
            tsig.neg
        )
    }

    #[test]
    fn test_two_stage_rag_reranks_exact_identifier_and_dedups_clone_anchors() {
        let _g = RAG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("stackc_deep_rag_t1_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let clone_body = "Hyperfocal conic frustum culling uses 4D glome S3 projection for ecstatica tile cone passes and BVH bounds across 720p frames.";
        let unique_body = format!(
            "File: src/hf_tspline_core.rs\nHyperfocal conic frustum culling notes. {} Vector packet ray_bounding_cone_reject_4wide accelerates ecstatica culling by rejecting miss lanes before meridian Newton refinement.",
            "Introductory boilerplate context padding for scene geometry and camera parameters. ".repeat(3)
        );
        let noise_body = "Sourdough fermentation bakery recipe with yeast flour warm oven steamcrust timing.";

        let l1 = write_test_shard(&dir, "aaaa000000000001", 0x1111_2222_3333_4444, "qwen_reason", true, clone_body);
        let l2 = write_test_shard(&dir, "aaaa000000000002", 0x1111_2222_3333_4444, "qwen_reason", true, clone_body);
        let l3 = write_test_shard(&dir, "bbbb000000000003", 0x5555_6666_7777_8888, "qwen_reason", false, &unique_body);
        let l4 = write_test_shard(&dir, "cccc000000000004", 0x9999_aaaa_bbbb_cccc, "sc_mgmt", false, noise_body);

        let mp = dir.join("target").join("deep_lm_vault").join("manifest.txt");
        let manifest = format!("DCLMC1|ver=1|upd_ts=1\n{}\n{}\n{}\n{}\n", l1, l2, l3, l4);
        write_durable_with_backup(&mp, manifest.as_bytes()).unwrap();

        let hits = retrieve_vault_rag_baltrit64(
            &dir,
            "hyperfocal conic culling ray_bounding_cone_reject_4wide ecstatica",
            Some("qwen_reason"),
            3,
        );
        assert!(hits.len() >= 2);
        assert_eq!(hits[0].sha16, "bbbb000000000003");
        assert!(hits[0].lex_score > 0.5, "lex={}", hits[0].lex_score);
        assert!(
            hits[0].snippet.contains("ray_bounding_cone_reject_4wide"),
            "snippet={}",
            hits[0].snippet
        );
        // Duplicate clone anchor (same simhash 0x1111...) must be collapsed to 1 hit
        let clone_count = hits
            .iter()
            .filter(|h| h.sha16 == "aaaa000000000001" || h.sha16 == "aaaa000000000002")
            .count();
        assert_eq!(clone_count, 1);

        let idx_hits_before = snapshot_rag_telemetry(&dir).index_cache_hits;
        let _ = retrieve_vault_rag_baltrit64(&dir, "hyperfocal conic frustum culling", Some("qwen_reason"), 2);
        assert!(snapshot_rag_telemetry(&dir).index_cache_hits > idx_hits_before);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_rag_domain_mapper_and_context_block_budget() {
        assert_eq!(map_focus_to_rag_domain("Inkling 2 Mini VRAM layer budget"), Some("rwkv_reason"));
        assert_eq!(map_focus_to_rag_domain("U:arch(scan) and proof ledger"), Some("sc_mgmt"));
        assert_eq!(map_focus_to_rag_domain("LM4 contrastive Fisher merge"), Some("harness_evo"));
        assert_eq!(map_focus_to_rag_domain("Ecstatica hyperfocal tspline"), Some("qwen_reason"));

        let dir = std::env::temp_dir().join(format!("stackc_deep_rag_t2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let l1 = write_test_shard(
            &dir,
            "dddd000000000001",
            0x2222_3333_4444_5555,
            "harness_evo",
            true,
            &"Fisher TIES contrastive LM4 merge protects anchor weights cleanly across 256M banks. ".repeat(4),
        );
        let mp = dir.join("target").join("deep_lm_vault").join("manifest.txt");
        write_durable_with_backup(&mp, format!("DCLMC1|ver=1|upd_ts=1\n{}\n", l1).as_bytes()).unwrap();

        let ctx = format_rag_context_block(&dir, "Fisher TIES LM4 merge", Some("harness_evo"), 2, 100, 120);
        assert!(!ctx.is_empty());
        assert!(ctx.chars().count() <= 120);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_rwkv_baltrit64_context_packer_dedups_and_recency_orders() {
        let raw = "\
Status note about build timestamps and idle power duty cycle=12 ts=100\n\
Duplicate ambient log noise line cycles=1000\n\
Duplicate ambient log noise line cycles=1001\n\
Duplicate ambient log noise line cycles=1002\n\
Background general notes about disk storage quotas and file backups.\n\
Goal: accelerate hyperfocal conic ray_bounding_cone_reject_4wide in ecstatica_tspline_pass\n";
        let (packed, kept, dropped) = pack_context_for_rwkv_baltrit64(
            "optimize hyperfocal conic ray_bounding_cone_reject_4wide",
            raw,
            260,
        );
        assert!(dropped >= 2, "expected dedup drops, got dropped={}", dropped);
        assert!(kept >= 2);
        assert!(packed.chars().count() <= 260);
        let pos_bg = packed.find("Background general notes");
        let pos_goal = packed.find("Goal: accelerate hyperfocal conic");
        assert!(pos_goal.is_some(), "packed={}", packed);
        if let (Some(bg), Some(g)) = (pos_bg, pos_goal) {
            assert!(g > bg, "expected highest-relevance Goal last for RWKV recency: {}", packed);
        }
    }

    #[test]
    fn test_inkling_baltrit64_u_shaped_packer_anchors_edges_and_dedups() {
        let raw = "\
Background general notes about disk storage quotas and file backups.\n\
Duplicate ambient log noise line cycles=1000\n\
Duplicate ambient log noise line cycles=1001\n\
Duplicate ambient log noise line cycles=1002\n\
- [vault:engine s=0.92] Target ray_bounding_cone_reject_4wide vector packet in ecstatica_tspline_pass cuts tile tail.\n\
[N:arch]* Keep std-only and zero unchecked unwrap calls.\n\
Goal: accelerate ecstatica_tspline_pass ray_bounding_cone_reject_4wide\n";
        let (packed, kept, dropped) = pack_context_for_inkling_baltrit64(
            "ecstatica_tspline_pass ray_bounding_cone_reject_4wide",
            raw,
            420,
        );
        assert!(dropped >= 2, "expected dedup drops, got dropped={}", dropped);
        assert!(kept >= 4, "kept={}", kept);
        assert!(packed.chars().count() <= 420);
        let pos_note = packed.find("[N:arch]*");
        let pos_goal = packed.find("Goal: accelerate");
        let pos_bg = packed.find("Background general notes");
        let pos_hit = packed.find("ray_bounding_cone_reject_4wide vector packet");
        assert!(
            pos_note.is_some() && pos_goal.is_some() && pos_bg.is_some() && pos_hit.is_some(),
            "packed={}",
            packed
        );
        let p_note = pos_note.unwrap();
        let p_goal = pos_goal.unwrap();
        let p_bg = pos_bg.unwrap();
        let p_hit = pos_hit.unwrap();
        assert!(p_note < p_bg && p_goal < p_bg, "pinned invariants must lead at TOP: {}", packed);
        assert!(p_hit > p_bg, "top technical evidence must land at BOTTOM edge: {}", packed);
    }

    #[test]
    fn vpk_rag_decodes_vo1r_and_vcr1_records() {
        let _g = RAG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use stackc::ptz_codecs::{ptz_crans_encode, ptz_o1rans_encode};
        let dir = std::env::temp_dir().join(format!("stackc_rag_mc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let corp = vault_corpus_dir(&dir);
        fs::create_dir_all(&corp).unwrap();

        let txt_o1 = "HEADER\nHyperfocal conic S3 Hopf fibration conformal ray tracing acceleration in stackC ecstatica engine.";
        let txt_cr = "HEADER\nAsymmetric numeral systems rANS entropy coding with LZ77 sliding window compression for VPK shards.";
        let raw_o1 = txt_o1.as_bytes();
        let raw_cr = txt_cr.as_bytes();
        let (m1, b1) = match ptz_o1rans_encode(raw_o1) {
            Some(c) => (b"VO1R", c),
            None => (b"VRW1", raw_o1.to_vec()),
        };
        let b2 = ptz_crans_encode(raw_cr);

        let mut vpk = Vec::new();
        let off1 = 0u64;
        vpk.extend_from_slice(m1);
        vpk.extend_from_slice(&b1);
        let off2 = vpk.len() as u64;
        vpk.extend_from_slice(b"VCR1");
        vpk.extend_from_slice(&b2);
        fs::write(corp.join("vault_corpus.vpk"), &vpk).unwrap();

        let t1 = baltrit64_text_signature(txt_o1);
        let t2 = baltrit64_text_signature(txt_cr);
        let manifest = format!(
            "DCLMC1|\n\
             SHARD|id=aaaa1111bbbb2222|dom=qwen_reason|src=test|bytes={}|q=0.90|ts=1|lu=0|uc=0|anc=1|sh=0|tp={:016x}|tn={:016x}|po={}|pc={}|pr={}\n\
             SHARD|id=cccc3333dddd4444|dom=sc_mgmt|src=test|bytes={}|q=0.90|ts=1|lu=0|uc=0|anc=1|sh=0|tp={:016x}|tn={:016x}|po={}|pc={}|pr={}\n",
            4 + b1.len(), t1.pos, t1.neg, off1, b1.len(), raw_o1.len(),
            4 + b2.len(), t2.pos, t2.neg, off2, b2.len(), raw_cr.len(),
        );
        fs::write(vault_manifest_path(&dir), manifest).unwrap();
        invalidate_rag_cache();

        let a1 = super::load_cached_index_soa(&dir, false);
        let a2 = super::load_cached_index_soa(&dir, false);
        assert!(std::sync::Arc::ptr_eq(&a1, &a2), "expected zero-copy Arc cache hit");
        let h1 = retrieve_vault_rag_baltrit64(&dir, "hyperfocal conic S3 Hopf ecstatica", None, 2);
        assert!(h1.iter().any(|h| h.snippet.contains("Hopf fibration")), "h1={:?}", h1);
        let h2 = retrieve_vault_rag_baltrit64(&dir, "asymmetric numeral systems rANS entropy", None, 2);
        assert!(h2.iter().any(|h| h.snippet.contains("entropy coding")), "h2={:?}", h2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vpk_archive_and_arc_body_cache_hit_and_invalidate() {
        let _g = RAG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("stackc_rag_vc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let corp = vault_corpus_dir(&dir);
        fs::create_dir_all(&corp).unwrap();

        let txt = "HEADER\nZero-copy Arc body cache and in-memory VPK slice lookup test payload.";
        let raw = txt.as_bytes();
        let mut vpk = Vec::new();
        vpk.extend_from_slice(b"VRW1");
        vpk.extend_from_slice(raw);
        fs::write(corp.join("vault_corpus.vpk"), &vpk).unwrap();

        let sig = baltrit64_text_signature(txt);
        let manifest = format!(
            "DCLMC1|\nSHARD|id=eeee5555ffff6666|dom=qwen_reason|src=test|bytes={}|q=0.95|ts=1|lu=0|uc=0|anc=1|sh=0|tp={:016x}|tn={:016x}|po=0|pc={}|pr={}\n",
            4 + raw.len(), sig.pos, sig.neg, raw.len(), raw.len()
        );
        fs::write(vault_manifest_path(&dir), manifest).unwrap();
        invalidate_rag_cache();

        let v1 = super::load_vpk_bytes_cached(&dir).unwrap();
        let v2 = super::load_vpk_bytes_cached(&dir).unwrap();
        assert!(std::sync::Arc::ptr_eq(&v1, &v2), "expected cached VPK Arc hit");

        let idx = super::load_cached_index_soa(&dir, false);
        let e = &idx.entries[0];
        let b1 = super::load_shard_body_cached(&dir, e).unwrap();
        let b2 = super::load_shard_body_cached(&dir, e).unwrap();
        assert!(std::sync::Arc::ptr_eq(&b1, &b2), "expected cached Arc<String> body hit");
        assert!(b1.contains("in-memory VPK slice lookup"));

        invalidate_rag_cache();
        let v3 = super::load_vpk_bytes_cached(&dir).unwrap();
        assert!(!std::sync::Arc::ptr_eq(&v1, &v3), "expected fresh VPK Arc after invalidation");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_shard_body_rejects_path_traversal_sha16() {
        let dir = std::env::temp_dir().join(format!("stackc_rag_trav_{}", std::process::id()));
        let entry = super::RagIndexEntry {
            sha16: "../secret".to_string(),
            simhash: 0,
            trit_sig: stackc::altbt_swar::BalTrit64::default(),
            domain: "test".to_string(),
            source: "test".to_string(),
            quality: 1.0,
            anchor: false,
            pack_off: 0,
            pack_clen: 0,
            pack_rlen: 0,
        };
        assert!(super::load_shard_body_cached(&dir, &entry).is_none());
    }
}
