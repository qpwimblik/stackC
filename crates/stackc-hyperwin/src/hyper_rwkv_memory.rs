//! HyperRWKV — Saved Chat Store, Document Ingestion & Fixed-Cap 2 GiB Extended Memory + RAG.
//!
//! Pure Rust `std` + `stackc` + `stackc-lm`. Zero external crates, zero `.unwrap()` outside tests.
//! All data lives isolated under `%LOCALAPPDATA%\HyperWinRWKV\` (or `HYPER_RWKV_HOME`).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use stackc::altbt_swar::BalTrit64;
use stackc::deep_io::{
    backup_sibling_path, now_secs, read_text_lossy, sanitize_field, write_durable_with_backup,
};
use stackc::ptz_codecs::{ptz_crans_decode, ptz_lz2_decode, ptz_o1rans_decode};
use stackc_lm::deep_aisat_encoder::{aisat_encode_knowledge_packet, AISAT_STATE_DIM};

use crate::hyper_rwkv_common::{
    cos_q8, encode_best_codec_text as encode_best_codec, f32_to_q8, fnv64, normalize_s3_64,
    q8_to_f32,
};

pub const HYPER_RWKV_EXT_MEM_CAP_BYTES: u64 = 2 * 1024 * 1024 * 1024; // 2 GiB strict cap
pub const HYPER_RWKV_16M_CTX_TOKENS: u64 = crate::hyper_rwkv_mem16m::HYPER_RWKV_16M_MAX_TOKENS; // 16,777,216 tokens
pub const HYPER_RWKV_FIXED_CTX_TOKENS: usize = 2048;
pub const HYPER_RWKV_RAG_TOKEN_BUDGET: usize = 640;
pub const HYPER_RWKV_HISTORY_TOKEN_BUDGET: usize = 960;

const RWEM_MAGIC: &[u8; 8] = b"RWEM0001";
const RWEM_REL: &str = "target/deep_lm_vault/rwkv_chat_memory.bin";
const CHAT_MAX_FIELD_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RwemKind {
    Discussion = 0,
    Document = 1,
    Summary = 2,
    Preference = 3,
}

impl RwemKind {
    pub fn mem_kind_from_u8(v: u8) -> Self {
        match v {
            1 => Self::Document,
            2 => Self::Summary,
            3 => Self::Preference,
            _ => Self::Discussion,
        }
    }

    pub fn from_u8(v: u8) -> Self { Self::mem_kind_from_u8(v) }

    pub fn label(self) -> &'static str {
        match self {
            Self::Discussion => "chat",
            Self::Document => "doc",
            Self::Summary => "sum",
            Self::Preference => "pref",
        }
    }
}

#[derive(Clone, Debug)]
pub struct RwemEngram {
    pub id: u64,
    pub kind: u8,
    pub codec: u8, // 0=raw, 1=ptz_lz2, 2=ptz_o1rans, 3=ptz_crans
    pub chat_hash: u64,
    pub doc_hash: u64,
    pub trit_sig: BalTrit64,
    pub glome_q8: [i8; AISAT_STATE_DIM],
    pub salience: f32,
    pub hits: u32,
    pub ts: u64,
    pub raw_len: u32,
    pub source_label: String,
    pub payload: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
pub struct RwkvChatMemory {
    pub version: u32,
    pub consolidations: u64,
    pub evictions: u64,
    pub updated_ts: u64,
    pub engrams: Vec<RwemEngram>,
}

#[derive(Clone, Debug, Default)]
pub struct MemoryUsageStats {
    pub vault_bytes: u64,
    pub memory_file_bytes: u64,
    pub cap_bytes: u64,
    pub engram_count: usize,
    pub doc_engram_count: usize,
    pub chat_engram_count: usize,
    pub raw_bytes: u64,
    pub compressed_bytes: u64,
    pub comp_ratio: f64,
    pub consolidations: u64,
    pub evictions: u64,
}

#[derive(Clone, Debug)]
pub struct RagHit {
    pub id: u64,
    pub kind: RwemKind,
    pub score: f32,
    pub active_chat_match: bool,
    pub source_label: String,
    pub text: String,
    pub glome64: [f32; AISAT_STATE_DIM],
}

#[derive(Clone, Debug)]
pub struct RagRecallResult {
    pub hits: Vec<RagHit>,
    pub consensus_glome64: [f32; AISAT_STATE_DIM],
    pub prompt_block: String,
    pub tokens_used: usize,
}

#[derive(Clone, Debug)]
pub struct ChatSummary {
    pub id: String,
    pub title: String,
    pub updated_ts: u64,
    pub msg_count: usize,
    pub doc_count: usize,
}

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: String, // "user" | "assistant" | "system"
    pub text: String,
    pub ts: u64,
    pub latent_meta: String,
    pub rag_hits: u32,
}

#[derive(Clone, Debug)]
pub struct AttachedDocMeta {
    pub doc_id: String,
    pub file_name: String,
    pub orig_path: String,
    pub chunk_count: usize,
    pub raw_bytes: usize,
    pub added_ts: u64,
}

#[derive(Clone, Debug)]
pub struct ChatSession {
    pub id: String,
    pub title: String,
    pub created_ts: u64,
    pub updated_ts: u64,
    pub rolling_summary: String,
    pub docs: Vec<AttachedDocMeta>,
    pub messages: Vec<ChatMessage>,
}

/// Resolves the isolated HyperRWKV data root (never touches Deep Calc's workspace).
pub fn default_rwkv_data_root() -> PathBuf {
    if let Ok(ov) = std::env::var("HYPER_RWKV_HOME") {
        let t = ov.trim();
        if !t.is_empty() {
            return PathBuf::from(t);
        }
    }
    if let Ok(la) = std::env::var("LOCALAPPDATA") {
        let t = la.trim();
        if !t.is_empty() {
            return PathBuf::from(t).join("HyperWinRWKV");
        }
    }
    std::env::temp_dir().join("HyperWinRWKV")
}

pub fn rwkv_chats_dir(root: &Path) -> PathBuf {
    root.join("chats")
}

pub fn rwkv_vault_dir(root: &Path) -> PathBuf {
    root.join("target").join("deep_lm_vault")
}

pub fn rwkv_memory_path(root: &Path) -> PathBuf {
    root.join(RWEM_REL)
}

#[inline]
fn sanitize_chat_id(id: &str) -> String {
    let s: String = id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(48)
        .collect();
    if s.is_empty() {
        "chat_default".to_string()
    } else {
        s
    }
}

fn decode_payload(e: &RwemEngram) -> Option<String> {
    let raw_len = e.raw_len as usize;
    let bytes = match e.codec {
        0 => e.payload.clone(),
        1 => ptz_lz2_decode(&e.payload, raw_len).ok()?,
        2 => ptz_o1rans_decode(&e.payload, raw_len).ok()?,
        3 => ptz_crans_decode(&e.payload, raw_len).ok()?,
        _ => return None,
    };
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

fn escape_tsv_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out
}

fn unescape_tsv_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(o) => {
                    out.push('\\');
                    out.push(o);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

// =============================================================================
// 1. Saved Chat CRUD (Durable Atomic Files under `<root>/chats/`)
// =============================================================================

fn chat_index_path(root: &Path) -> PathBuf {
    rwkv_chats_dir(root).join("index.txt")
}

fn chat_file_path(root: &Path, id: &str) -> PathBuf {
    rwkv_chats_dir(root).join(format!("{}.chat", sanitize_chat_id(id)))
}

fn save_chat_index(root: &Path, items: &[ChatSummary]) -> Result<(), String> {
    let mut out = String::from("#RWKV_CHAT_INDEX_V1\n");
    for it in items {
        let title = sanitize_field(&it.title).replace('\t', " ");
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\n",
            sanitize_chat_id(&it.id),
            it.updated_ts,
            it.msg_count,
            it.doc_count,
            escape_tsv_field(&title)
        ));
    }
    write_durable_with_backup(&chat_index_path(root), out.as_bytes())
}

pub fn list_chats(root: &Path) -> Vec<ChatSummary> {
    let p = chat_index_path(root);
    let txt = if p.is_file() {
        read_text_lossy(&p).unwrap_or_default()
    } else if backup_sibling_path(&p).is_file() {
        read_text_lossy(&backup_sibling_path(&p)).unwrap_or_default()
    } else {
        return Vec::new();
    };
    let mut items = Vec::new();
    for line in txt.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(5, '\t');
        let Some(id) = parts.next() else { continue; };
        let ts = parts.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
        let mc = parts.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        let dc = parts.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        let title = parts.next().map(unescape_tsv_field).unwrap_or_else(|| "New Chat".to_string());
        if chat_file_path(root, id).is_file() || backup_sibling_path(&chat_file_path(root, id)).is_file() {
            items.push(ChatSummary {
                id: sanitize_chat_id(id),
                title,
                updated_ts: ts,
                msg_count: mc,
                doc_count: dc,
            });
        }
    }
    items.sort_by(|a, b| b.updated_ts.cmp(&a.updated_ts));
    items
}

pub fn create_chat(root: &Path, title: &str) -> Result<ChatSession, String> {
    let _ = fs::create_dir_all(rwkv_chats_dir(root));
    let ts = now_secs();
    let seq = (ts ^ (std::process::id() as u64).rotate_left(13)).wrapping_mul(0x9E37_79B9);
    let existing = list_chats(root);
    let mut id = format!("c_{}_{:06x}", ts, seq & 0xFF_FFFF);
    let mut bump = 1u32;
    while existing.iter().any(|c| c.id == id) || chat_file_path(root, &id).exists() {
        id = format!("c_{}_{:06x}_{}", ts, seq & 0xFF_FFFF, bump);
        bump += 1;
    }
    let clean_title = if title.trim().is_empty() {
        "New Chat".to_string()
    } else {
        title.trim().chars().take(64).collect()
    };
    let s = ChatSession {
        id,
        title: clean_title,
        created_ts: ts,
        updated_ts: ts,
        rolling_summary: String::new(),
        docs: Vec::new(),
        messages: Vec::new(),
    };
    save_chat(root, &s)?;
    Ok(s)
}

pub fn save_chat(root: &Path, s: &ChatSession) -> Result<(), String> {
    let _ = fs::create_dir_all(rwkv_chats_dir(root));
    let cid = sanitize_chat_id(&s.id);
    let mut out = String::with_capacity(512 + s.messages.len() * 256);
    out.push_str("#RWKV_CHAT_V1\n");
    out.push_str(&format!("ID\t{}\n", cid));
    out.push_str(&format!("TITLE\t{}\n", escape_tsv_field(&s.title)));
    out.push_str(&format!("CREATED\t{}\n", s.created_ts));
    out.push_str(&format!("UPDATED\t{}\n", s.updated_ts));
    out.push_str(&format!("SUMMARY\t{}\n", escape_tsv_field(&s.rolling_summary)));
    for d in &s.docs {
        out.push_str(&format!(
            "DOC\t{}\t{}\t{}\t{}\t{}\t{}\n",
            escape_tsv_field(&d.doc_id),
            escape_tsv_field(&d.file_name),
            escape_tsv_field(&d.orig_path),
            d.chunk_count,
            d.raw_bytes,
            d.added_ts
        ));
    }
    for m in &s.messages {
        let clipped: String = if m.text.len() > CHAT_MAX_FIELD_BYTES {
            m.text.chars().take(CHAT_MAX_FIELD_BYTES / 2).collect()
        } else {
            m.text.clone()
        };
        out.push_str(&format!(
            "MSG\t{}\t{}\t{}\t{}\t{}\n",
            escape_tsv_field(&m.role),
            m.ts,
            m.rag_hits,
            escape_tsv_field(&m.latent_meta),
            escape_tsv_field(&clipped)
        ));
    }
    write_durable_with_backup(&chat_file_path(root, &cid), out.as_bytes())?;

    let mut idx = list_chats(root);
    let entry = ChatSummary {
        id: cid.clone(),
        title: s.title.clone(),
        updated_ts: s.updated_ts,
        msg_count: s.messages.len(),
        doc_count: s.docs.len(),
    };
    if let Some(pos) = idx.iter().position(|c| c.id == cid) {
        idx[pos] = entry;
    } else {
        idx.push(entry);
    }
    idx.sort_by(|a, b| b.updated_ts.cmp(&a.updated_ts));
    save_chat_index(root, &idx)
}

fn parse_chat_text(txt: &str, fallback_id: &str) -> ChatSession {
    let mut s = ChatSession {
        id: sanitize_chat_id(fallback_id),
        title: "Saved Chat".to_string(),
        created_ts: now_secs(),
        updated_ts: now_secs(),
        rolling_summary: String::new(),
        docs: Vec::new(),
        messages: Vec::new(),
    };
    for line in txt.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("ID\t") {
            s.id = sanitize_chat_id(rest);
        } else if let Some(rest) = line.strip_prefix("TITLE\t") {
            s.title = unescape_tsv_field(rest);
        } else if let Some(rest) = line.strip_prefix("CREATED\t") {
            s.created_ts = rest.parse::<u64>().unwrap_or(s.created_ts);
        } else if let Some(rest) = line.strip_prefix("UPDATED\t") {
            s.updated_ts = rest.parse::<u64>().unwrap_or(s.updated_ts);
        } else if let Some(rest) = line.strip_prefix("SUMMARY\t") {
            s.rolling_summary = unescape_tsv_field(rest);
        } else if let Some(rest) = line.strip_prefix("DOC\t") {
            let mut p = rest.splitn(6, '\t');
            let Some(doc_id) = p.next() else { continue; };
            let Some(fname) = p.next() else { continue; };
            let orig = p.next().unwrap_or("");
            let cc = p.next().and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
            let rb = p.next().and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
            let ts = p.next().and_then(|x| x.parse::<u64>().ok()).unwrap_or(0);
            s.docs.push(AttachedDocMeta {
                doc_id: unescape_tsv_field(doc_id),
                file_name: unescape_tsv_field(fname),
                orig_path: unescape_tsv_field(orig),
                chunk_count: cc,
                raw_bytes: rb,
                added_ts: ts,
            });
        } else if let Some(rest) = line.strip_prefix("MSG\t") {
            let mut p = rest.splitn(5, '\t');
            let Some(role) = p.next() else { continue; };
            let ts = p.next().and_then(|x| x.parse::<u64>().ok()).unwrap_or(0);
            let rh = p.next().and_then(|x| x.parse::<u32>().ok()).unwrap_or(0);
            let lm = p.next().map(unescape_tsv_field).unwrap_or_default();
            let text = p.next().map(unescape_tsv_field).unwrap_or_default();
            s.messages.push(ChatMessage {
                role: unescape_tsv_field(role),
                text,
                ts,
                latent_meta: lm,
                rag_hits: rh,
            });
        }
    }
    s
}

pub fn load_chat(root: &Path, id: &str) -> Result<ChatSession, String> {
    let cid = sanitize_chat_id(id);
    let p = chat_file_path(root, &cid);
    let target = if p.is_file() {
        p
    } else {
        let bak = backup_sibling_path(&p);
        if bak.is_file() {
            bak
        } else {
            return Err(format!("chat '{}' not found", cid));
        }
    };
    let txt = fs::read_to_string(&target).map_err(|e| format!("read chat {}: {}", cid, e))?;
    Ok(parse_chat_text(&txt, &cid))
}

pub fn delete_chat(root: &Path, id: &str, prune_docs: bool) -> Result<(), String> {
    let cid = sanitize_chat_id(id);
    let p = chat_file_path(root, &cid);
    let _ = fs::remove_file(&p);
    let _ = fs::remove_file(backup_sibling_path(&p));
    let mut idx = list_chats(root);
    idx.retain(|c| c.id != cid);
    save_chat_index(root, &idx)?;
    if prune_docs {
        let ch = fnv64(cid.as_bytes());
        let mut mem = load_chat_memory(root);
        let before = mem.engrams.len();
        mem.engrams.retain(|e| e.chat_hash != ch);
        if mem.engrams.len() != before {
            let _ = save_chat_memory(root, &mut mem);
        }
        crate::hyper_rwkv_mem16m::delete_thread_16m(root, &cid);
    }
    Ok(())
}

// =============================================================================
// 2. Binary Extended Memory (`RWEM0001`, FNV-64 Checksum, `.bak` Backup)
// =============================================================================

fn decode_chat_memory(raw: &[u8]) -> Option<RwkvChatMemory> {
    if raw.len() < 48 || &raw[..8] != RWEM_MAGIC {
        return None;
    }
    let body_len = raw.len() - 8;
    let stored_chk = u64::from_le_bytes([
        raw[body_len], raw[body_len + 1], raw[body_len + 2], raw[body_len + 3],
        raw[body_len + 4], raw[body_len + 5], raw[body_len + 6], raw[body_len + 7],
    ]);
    if fnv64(&raw[..body_len]) != stored_chk {
        return None;
    }
    let rd_u32 = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
    let rd_u64 = |o: usize| u64::from_le_bytes([
        raw[o], raw[o + 1], raw[o + 2], raw[o + 3], raw[o + 4], raw[o + 5], raw[o + 6], raw[o + 7],
    ]);
    let rd_f32 = |o: usize| f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);

    let version = rd_u32(8);
    let count = rd_u32(12) as usize;
    let consolidations = rd_u64(16);
    let evictions = rd_u64(24);
    let updated_ts = rd_u64(32);
    let mut off = 40usize;
    let mut engrams = Vec::with_capacity(count.min(100_000));
    for _ in 0..count {
        if off + 34 + AISAT_STATE_DIM + 28 > body_len {
            return None;
        }
        let id = rd_u64(off); off += 8;
        let kind = raw[off]; off += 1;
        let codec = raw[off]; off += 1;
        let chat_hash = rd_u64(off); off += 8;
        let doc_hash = rd_u64(off); off += 8;
        let pos = rd_u64(off); off += 8;
        let neg = rd_u64(off); off += 8;
        let mut glome_q8 = [0i8; AISAT_STATE_DIM];
        for v in &mut glome_q8 {
            *v = raw[off] as i8;
            off += 1;
        }
        let salience = rd_f32(off); off += 4;
        let hits = rd_u32(off); off += 4;
        let ts = rd_u64(off); off += 8;
        let raw_len = rd_u32(off); off += 4;
        let slen = rd_u32(off) as usize; off += 4;
        let plen = rd_u32(off) as usize; off += 4;
        if off + slen + plen > body_len {
            return None;
        }
        let source_label = String::from_utf8_lossy(&raw[off..off + slen]).into_owned();
        off += slen;
        let payload = raw[off..off + plen].to_vec();
        off += plen;
        engrams.push(RwemEngram {
            id, kind, codec, chat_hash, doc_hash,
            trit_sig: BalTrit64::new(pos, neg), glome_q8,
            salience, hits, ts, raw_len, source_label, payload,
        });
    }
    Some(RwkvChatMemory { version, consolidations, evictions, updated_ts, engrams })
}

pub fn load_chat_memory(root: &Path) -> RwkvChatMemory {
    let p = rwkv_memory_path(root);
    if let Ok(b) = fs::read(&p) {
        if let Some(m) = decode_chat_memory(&b) {
            return m;
        }
    }
    if let Ok(b) = fs::read(backup_sibling_path(&p)) {
        if let Some(m) = decode_chat_memory(&b) {
            return m;
        }
    }
    RwkvChatMemory { version: 1, updated_ts: now_secs(), ..Default::default() }
}

pub fn save_chat_memory(root: &Path, mem: &mut RwkvChatMemory) -> Result<(), String> {
    let _ = fs::create_dir_all(rwkv_vault_dir(root));
    mem.version = mem.version.max(1);
    mem.updated_ts = now_secs();
    let est: usize = mem.engrams.iter().map(|e| 136 + e.source_label.len() + e.payload.len()).sum();
    let mut buf = Vec::with_capacity(48 + est);
    buf.extend_from_slice(RWEM_MAGIC);
    buf.extend_from_slice(&mem.version.to_le_bytes());
    buf.extend_from_slice(&(mem.engrams.len() as u32).to_le_bytes());
    buf.extend_from_slice(&mem.consolidations.to_le_bytes());
    buf.extend_from_slice(&mem.evictions.to_le_bytes());
    buf.extend_from_slice(&mem.updated_ts.to_le_bytes());
    for e in &mem.engrams {
        let sb = e.source_label.as_bytes();
        buf.extend_from_slice(&e.id.to_le_bytes());
        buf.push(e.kind);
        buf.push(e.codec);
        buf.extend_from_slice(&e.chat_hash.to_le_bytes());
        buf.extend_from_slice(&e.doc_hash.to_le_bytes());
        buf.extend_from_slice(&e.trit_sig.pos.to_le_bytes());
        buf.extend_from_slice(&e.trit_sig.neg.to_le_bytes());
        for &v in &e.glome_q8 {
            buf.push(v as u8);
        }
        buf.extend_from_slice(&e.salience.to_le_bytes());
        buf.extend_from_slice(&e.hits.to_le_bytes());
        buf.extend_from_slice(&e.ts.to_le_bytes());
        buf.extend_from_slice(&e.raw_len.to_le_bytes());
        buf.extend_from_slice(&(sb.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(e.payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(sb);
        buf.extend_from_slice(&e.payload);
    }
    let chk = fnv64(&buf);
    buf.extend_from_slice(&chk.to_le_bytes());
    write_durable_with_backup(&rwkv_memory_path(root), &buf)
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let Ok(rd) = fs::read_dir(dir) else { return 0; };
    for ent in rd.flatten() {
        let p = ent.path();
        if let Ok(m) = ent.metadata() {
            if m.is_file() {
                total = total.saturating_add(m.len());
            } else if m.is_dir() {
                total = total.saturating_add(dir_size_bytes(&p));
            }
        }
    }
    total
}

fn estimate_engrams_bytes(mem: &RwkvChatMemory) -> u64 {
    48u64 + mem
        .engrams
        .iter()
        .map(|e| 136u64 + e.source_label.len() as u64 + e.payload.len() as u64)
        .sum::<u64>()
}

/// Strictly enforces `vault_dir` disk usage `<= cap_bytes` with Sleep Deduplication on near-duplicate
/// global `web:*` engrams followed by Ebbinghaus utility eviction (`salience * exp(-age_h / 336)`).
pub fn enforce_vault_cap_bytes(root: &Path, mem: &mut RwkvChatMemory, cap_bytes: u64) -> u64 {
    let total_vault = dir_size_bytes(&rwkv_vault_dir(root));
    let mem_disk = fs::metadata(rwkv_memory_path(root)).map(|m| m.len()).unwrap_or(0);
    let non_mem = total_vault.saturating_sub(mem_disk);
    let allowed_mem = cap_bytes.saturating_sub(non_mem).max(512);
    let mut evicted = 0u64;

    // Sleep deduplication: merge near-duplicate global web engrams before dropping useful knowledge.
    if estimate_engrams_bytes(mem) > allowed_mem {
        let mut i = 0usize;
        while i < mem.engrams.len() {
            if mem.engrams[i].chat_hash != 0 || !mem.engrams[i].source_label.starts_with("web:") {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < mem.engrams.len() {
                if mem.engrams[j].chat_hash == 0
                    && mem.engrams[j].source_label.starts_with("web:")
                    && cos_q8(&mem.engrams[i].glome_q8, &mem.engrams[j].glome_q8) > 0.90
                {
                    let keep_j = mem.engrams[j].salience > mem.engrams[i].salience
                        || mem.engrams[j].payload.len() > mem.engrams[i].payload.len() + 64;
                    if keep_j {
                        mem.engrams[i].salience = mem.engrams[i].salience.max(mem.engrams[j].salience);
                        mem.engrams.swap(i, j);
                    } else {
                        mem.engrams[i].salience = mem.engrams[i].salience.max(mem.engrams[j].salience);
                    }
                    mem.engrams.remove(j);
                    evicted += 1;
                    mem.evictions = mem.evictions.saturating_add(1);
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
    }

    let now = now_secs();
    while estimate_engrams_bytes(mem) > allowed_mem && !mem.engrams.is_empty() {
        let drop_idx = mem
            .engrams
            .iter()
            .enumerate()
            .min_by(|a, b| {
                let ua = a.1.salience * (-((now.saturating_sub(a.1.ts) as f32) / 3600.0) / 336.0).clamp(-10.0, 0.0).exp();
                let ub = b.1.salience * (-((now.saturating_sub(b.1.ts) as f32) / 3600.0) / 336.0).clamp(-10.0, 0.0).exp();
                ua.total_cmp(&ub).then_with(|| a.1.ts.cmp(&b.1.ts))
            })
            .map(|(i, _)| i);
        let Some(idx) = drop_idx else { break; };
        mem.engrams.remove(idx);
        evicted += 1;
        mem.evictions = mem.evictions.saturating_add(1);
    }
    evicted
}

fn insert_or_consolidate_engram(
    mem: &mut RwkvChatMemory,
    kind: RwemKind,
    chat_hash: u64,
    doc_hash: u64,
    source_label: &str,
    text: &str,
    glome_ext: Option<&[f32; AISAT_STATE_DIM]>,
    salience_boost: f32,
) -> bool {
    let clean = text.trim();
    if clean.len() < 12 {
        return false;
    }
    let clipped: String = clean.chars().take(2400).collect();
    let is_code = clipped.contains("fn ") || clipped.contains("struct ") || clipped.contains('{');
    let enc = aisat_encode_knowledge_packet(&clipped, is_code);
    let mut g64 = q8_to_f32(&enc.glome_q8);
    if let Some(ext) = glome_ext {
        for i in 0..AISAT_STATE_DIM {
            if ext[i].is_finite() {
                g64[i] = 0.55 * g64[i] + 0.45 * ext[i];
            }
        }
        normalize_s3_64(&mut g64);
    }
    let gq = f32_to_q8(&g64);
    let ts_now = now_secs();

    // Only spherically merge matching-kind engrams (and same doc for document chunks).
    let mut merge_i = None;
    for (i, ex) in mem.engrams.iter().enumerate() {
        if ex.kind != kind as u8 {
            continue;
        }
        if kind == RwemKind::Document && (ex.chat_hash != chat_hash || ex.doc_hash != doc_hash) {
            continue;
        }
        let tc = if enc.trit_sig.active_count() >= 10 && ex.trit_sig.active_count() >= 10 {
            ex.trit_sig.cosine_f32(enc.trit_sig)
        } else {
            0.0
        };
        let gc = cos_q8(&ex.glome_q8, &gq);
        if tc >= 0.88 || gc >= 0.92 {
            merge_i = Some(i);
            break;
        }
    }
    if let Some(i) = merge_i {
        let ex = &mut mem.engrams[i];
        let mut blended = q8_to_f32(&ex.glome_q8);
        for d in 0..AISAT_STATE_DIM {
            blended[d] = 0.72 * blended[d] + 0.28 * g64[d];
        }
        normalize_s3_64(&mut blended);
        ex.glome_q8 = f32_to_q8(&blended);
        ex.salience = (ex.salience + salience_boost.max(0.08)).clamp(0.15, 10.0);
        ex.hits = ex.hits.saturating_add(1);
        ex.ts = ts_now;
        if clipped.len() > (ex.raw_len as usize) + 48 {
            let (codec, raw_len, payload) = encode_best_codec(&clipped);
            ex.codec = codec;
            ex.raw_len = raw_len;
            ex.payload = payload;
        }
        mem.consolidations = mem.consolidations.saturating_add(1);
        return true;
    }

    let (codec, raw_len, payload) = encode_best_codec(&clipped);
    let src_short: String = source_label.chars().take(64).collect();
    let id = fnv64(clipped.as_bytes()) ^ ts_now.rotate_left(19) ^ (mem.engrams.len() as u64);
    mem.engrams.push(RwemEngram {
        id,
        kind: kind as u8,
        codec,
        chat_hash,
        doc_hash,
        trit_sig: enc.trit_sig,
        glome_q8: gq,
        salience: (0.65 + enc.coder_utility * 0.35 + salience_boost).clamp(0.15, 10.0),
        hits: 1,
        ts: ts_now,
        raw_len,
        source_label: src_short,
        payload,
    });
    true
}

/// Consolidates a conversation turn into the strictly capped 2 GiB Extended Memory.
pub fn consolidate_discussion_turn(
    root: &Path,
    chat_id: &str,
    user_msg: &str,
    assistant_msg: &str,
    glome_opt: Option<&[f32; AISAT_STATE_DIM]>,
    salience_boost: f32,
) -> bool {
    consolidate_discussion_turn_with_cap(
        root,
        chat_id,
        user_msg,
        assistant_msg,
        glome_opt,
        salience_boost,
        HYPER_RWKV_EXT_MEM_CAP_BYTES,
    )
}

pub fn consolidate_discussion_turn_with_cap(
    root: &Path,
    chat_id: &str,
    user_msg: &str,
    assistant_msg: &str,
    glome_opt: Option<&[f32; AISAT_STATE_DIM]>,
    salience_boost: f32,
    cap_bytes: u64,
) -> bool {
    let mut mem = load_chat_memory(root);
    let ch = fnv64(sanitize_chat_id(chat_id).as_bytes());
    let u_clip: String = user_msg.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(600).collect();
    let a_clip: String = assistant_msg.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(900).collect();
    let combined = format!("User asked: {} | Answer: {}", u_clip, a_clip);
    let added = insert_or_consolidate_engram(
        &mut mem,
        RwemKind::Discussion,
        ch,
        0,
        "discussion",
        &combined,
        glome_opt,
        salience_boost,
    );
    if !added {
        return false;
    }
    let _ = enforce_vault_cap_bytes(root, &mut mem, cap_bytes);
    save_chat_memory(root, &mut mem).is_ok()
}

/// Persists a throttled public web-knowledge snippet into the global 2 GiB-capped Extended Memory
/// (`chat_hash = 0`, `source_label = "web:<title>"`) and returns persisted byte count.
pub fn consolidate_web_knowledge_with_cap(
    root: &Path,
    title: &str,
    extract: &str,
    cap_bytes: u64,
) -> u64 {
    let clean_t: String = title.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(64).collect();
    let clean_e: String = extract.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(2200).collect();
    if clean_t.is_empty() || clean_e.len() < 24 {
        return 0;
    }
    let mut mem = load_chat_memory(root);
    let label = format!("web:{}", clean_t);
    let combined = format!("{}: {}", clean_t, clean_e);
    let added = insert_or_consolidate_engram(
        &mut mem,
        RwemKind::Discussion,
        0,
        fnv64(label.as_bytes()),
        &label,
        &combined,
        None,
        0.45,
    );
    if !added {
        return 0;
    }
    let _ = enforce_vault_cap_bytes(root, &mut mem, cap_bytes);
    if save_chat_memory(root, &mut mem).is_ok() {
        combined.len() as u64
    } else {
        0
    }
}

/// Indexes an arbitrary text snippet into the active chat as a document engram (used for overflow messages too).
pub fn ingest_text_into_chat_with_cap(
    root: &Path,
    chat_id: &str,
    doc_label: &str,
    text: &str,
    cap_bytes: u64,
) -> Result<(String, usize), String> {
    let chunks = chunk_text_overlap(text, 512, 64);
    if chunks.is_empty() {
        return Err("No readable text content found in document".to_string());
    }
    let cid = sanitize_chat_id(chat_id);
    let ch = fnv64(cid.as_bytes());
    let doc_id = format!("d_{:08x}", fnv64(format!("{}_{}", doc_label, now_secs()).as_bytes()) & 0xFFFF_FFFF);
    let dh = fnv64(doc_id.as_bytes());
    let mut mem = load_chat_memory(root);
    let mut added = 0usize;
    for (ci, ck) in chunks.iter().enumerate() {
        let lbl = format!("{}#{}", doc_label, ci + 1);
        if insert_or_consolidate_engram(&mut mem, RwemKind::Document, ch, dh, &lbl, ck, None, 0.45) {
            added += 1;
        }
    }
    let _ = enforce_vault_cap_bytes(root, &mut mem, cap_bytes);
    save_chat_memory(root, &mut mem)?;
    Ok((doc_id, added))
}

// =============================================================================
// 3. Document Text Extraction (delegated to pure-Rust `hyper_rwkv_doc`)
// =============================================================================

pub fn extract_document_text(path: &Path) -> Result<String, String> {
    crate::hyper_rwkv_doc::extract_document_text(path)
}

fn chunk_text_overlap(text: &str, chunk_chars: usize, overlap: usize) -> Vec<String> {
    let norm = text
        .replace("\r\n", "\n")
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    if norm.is_empty() {
        return Vec::new();
    }
    let chars: Vec<char> = norm.chars().collect();
    if chars.len() <= chunk_chars {
        return vec![norm];
    }
    let mut chunks = Vec::new();
    let step = chunk_chars.saturating_sub(overlap).max(64);
    let mut start = 0usize;
    while start < chars.len() {
        let mut end = (start + chunk_chars).min(chars.len());
        if end < chars.len() {
            if let Some(rel) = chars[start..end].iter().rposition(|c| *c == '\n' || *c == ' ') {
                if rel >= chunk_chars / 2 {
                    end = start + rel;
                }
            }
        }
        let s: String = chars[start..end].iter().collect();
        if s.trim().len() >= 12 {
            chunks.push(s.trim().to_string());
        }
        if end >= chars.len() {
            break;
        }
        start = start.saturating_add(step).min(end);
    }
    chunks
}

pub fn ingest_document_into_chat(
    root: &Path,
    session: &mut ChatSession,
    doc_path: &Path,
) -> Result<AttachedDocMeta, String> {
    let raw_text = extract_document_text(doc_path)?;
    let raw_bytes = raw_text.len();
    let file_name = doc_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("document.txt")
        .to_string();
    let (doc_id, chunk_count) = ingest_text_into_chat_with_cap(
        root,
        &session.id,
        &file_name,
        &raw_text,
        HYPER_RWKV_EXT_MEM_CAP_BYTES,
    )?;
    let chunks_16m = chunk_text_overlap(&raw_text, 512, 64);
    let _ = crate::hyper_rwkv_mem16m::append_doc_chunks_16m(
        root,
        &session.id,
        &doc_id,
        &file_name,
        &chunks_16m,
    );
    let meta = AttachedDocMeta {
        doc_id,
        file_name,
        orig_path: doc_path.to_string_lossy().into_owned(),
        chunk_count,
        raw_bytes,
        added_ts: now_secs(),
    };
    session.docs.push(meta.clone());
    session.updated_ts = now_secs();
    save_chat(root, session)?;
    Ok(meta)
}

pub fn clear_chat_documents(root: &Path, session: &mut ChatSession) -> Result<usize, String> {
    let ch = fnv64(sanitize_chat_id(&session.id).as_bytes());
    let mut mem = load_chat_memory(root);
    let before = mem.engrams.len();
    mem.engrams.retain(|e| !(e.kind == RwemKind::Document as u8 && e.chat_hash == ch));
    let removed = before.saturating_sub(mem.engrams.len());
    if removed > 0 {
        save_chat_memory(root, &mut mem)?;
    }
    let _ = crate::hyper_rwkv_mem16m::clear_docs_16m(root, &session.id);
    crate::hyper_rwkv_mem16m::delete_thread_wkv_state(root, &session.id);
    session.docs.clear();
    session.updated_ts = now_secs();
    save_chat(root, session)?;
    Ok(removed)
}

// =============================================================================
// 4. Hybrid RAG Retrieval (Active-Chat Boost + MMR + Strict Token Budget)
// =============================================================================

pub fn lexical_overlap_score(query: &str, doc: &str) -> f32 {
    let q_low = query.to_ascii_lowercase();
    let q_terms: HashSet<&str> = q_low
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|t| t.len() >= 3)
        .collect();
    if q_terms.is_empty() {
        return 0.0;
    }
    let d_low = doc.to_ascii_lowercase();
    let mut matched = 0usize;
    for t in &q_terms {
        if d_low.contains(t) {
            matched += 1;
        }
    }
    (matched as f32) / (q_terms.len() as f32)
}

fn chunk_index_from_label(label: &str) -> Option<usize> {
    label.rsplit_once('#').and_then(|(_, n)| n.parse::<usize>().ok())
}

fn doc_base_name(label: &str) -> &str {
    label.rsplit_once('#').map(|(b, _)| b).unwrap_or(label)
}

/// Fixed-budget hybrid RAG retrieval with STRICT per-conversation isolation:
/// - Never leaks `Document` or `Discussion` engrams from other chat threads.
/// - Allows global `web:` snippets (`chat_hash == 0`) only when the active chat has no attached docs
///   and strict lexical relevance is met.
/// - Prioritizes opening chunks (`#1`, `#2`) on overview questions for attached documents.
pub fn retrieve_fixed_rag(
    root: &Path,
    active_chat_id: &str,
    query: &str,
    top_k: usize,
    max_tokens: usize,
) -> RagRecallResult {
    let empty = RagRecallResult {
        hits: Vec::new(),
        consensus_glome64: [0.0; AISAT_STATE_DIM],
        prompt_block: String::new(),
        tokens_used: 0,
    };
    if top_k == 0 || max_tokens == 0 || query.trim().is_empty() {
        return empty;
    }
    let mem = load_chat_memory(root);
    if mem.engrams.is_empty() {
        return empty;
    }
    let ch = fnv64(sanitize_chat_id(active_chat_id).as_bytes());
    let has_active_docs = mem
        .engrams
        .iter()
        .any(|e| e.kind == RwemKind::Document as u8 && e.chat_hash == ch);
    let q_enc = aisat_encode_knowledge_packet(query, false);

    // Stage 1: Strict per-thread BalTrit64 + S^3 glome scoring.
    let mut scored: Vec<(usize, f32, bool, bool)> = Vec::with_capacity(mem.engrams.len());
    for (i, e) in mem.engrams.iter().enumerate() {
        let is_doc = e.kind == RwemKind::Document as u8;
        let is_web = e.chat_hash == 0 && e.source_label.starts_with("web:");
        if is_doc {
            if e.chat_hash != ch {
                continue; // Zero cross-thread document leakage.
            }
        } else if e.chat_hash == ch {
            // Active thread's own discussion history.
        } else if is_web && !has_active_docs {
            // Global web enrichment only when no document is attached to this chat.
        } else {
            continue; // Zero cross-thread conversation leakage.
        }

        let tc = e.trit_sig.cosine_f32(q_enc.trit_sig);
        let gc = cos_q8(&e.glome_q8, &q_enc.glome_q8);
        let active_doc = is_doc && e.chat_hash == ch;
        let boost = if active_doc {
            let open_bonus = match chunk_index_from_label(&e.source_label) {
                Some(1) => 0.18,
                Some(2) => 0.10,
                _ => 0.0,
            };
            0.45 + open_bonus
        } else if e.chat_hash == ch {
            0.10
        } else {
            0.0
        };
        let sc = 0.40 * tc + 0.40 * gc + (e.salience.min(4.0)) * 0.05 + boost;
        if sc > 0.08 || active_doc {
            scored.push((i, sc, active_doc, is_web));
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(top_k.saturating_mul(5).max(16));

    // Stage 2: Decode candidates, blend lexical overlap, and MMR-select diverse hits.
    let mut pool: Vec<RagHit> = Vec::with_capacity(scored.len());
    for (i, base_sc, active_doc, is_web) in scored {
        let e = &mem.engrams[i];
        let Some(text) = decode_payload(e) else { continue; };
        let lex = lexical_overlap_score(query, &text);
        let final_sc = base_sc + 0.65 * lex;
        if is_web {
            if lex < 0.35 || final_sc < 0.60 {
                continue;
            }
        } else if !(active_doc || lex >= 0.15 || final_sc >= 0.42) {
            continue;
        }
        pool.push(RagHit {
            id: e.id,
            kind: RwemKind::from_u8(e.kind),
            score: final_sc,
            active_chat_match: active_doc,
            source_label: e.source_label.clone(),
            text,
            glome64: q8_to_f32(&e.glome_q8),
        });
    }

    let mut chosen: Vec<RagHit> = Vec::with_capacity(top_k);
    while chosen.len() < top_k && !pool.is_empty() {
        let mut best_pos = 0usize;
        let mut best_mmr = f32::NEG_INFINITY;
        for (pi, cand) in pool.iter().enumerate() {
            let max_sim = chosen
                .iter()
                .map(|c| {
                    let mut d = 0.0_f32;
                    for j in 0..AISAT_STATE_DIM {
                        d += cand.glome64[j] * c.glome64[j];
                    }
                    d.clamp(0.0, 1.0)
                })
                .fold(0.0_f32, f32::max);
            let mmr = 0.78 * cand.score - 0.22 * max_sim;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_pos = pi;
            }
        }
        chosen.push(pool.swap_remove(best_pos));
    }

    let mut consensus = [0.0_f32; AISAT_STATE_DIM];
    let mut w_sum = 0.0_f32;
    for h in &chosen {
        let w = h.score.max(0.05);
        for d in 0..AISAT_STATE_DIM {
            consensus[d] += h.glome64[d] * w;
        }
        w_sum += w;
    }
    if w_sum > 1e-6 {
        let inv = 1.0 / w_sum;
        for v in &mut consensus {
            *v *= inv;
        }
        normalize_s3_64(&mut consensus);
    }

    let distinct_doc_names: HashSet<&str> = chosen
        .iter()
        .filter(|h| h.kind == RwemKind::Document)
        .map(|h| doc_base_name(&h.source_label))
        .collect();
    let multi_docs = distinct_doc_names.len() > 1;

    // Order lowest -> highest relevance so RWKV-7's linear state keeps the sharpest fact freshest.
    let char_budget = max_tokens.saturating_mul(4);
    let mut lines: Vec<String> = Vec::new();
    let mut used_chars = 0usize;
    let mut seen_doc_header: HashSet<String> = HashSet::new();
    for h in &chosen {
        let snip: String = h.text.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(480).collect();
        let line = if h.kind == RwemKind::Document {
            if multi_docs {
                let dn = doc_base_name(&h.source_label);
                if seen_doc_header.insert(dn.to_string()) {
                    format!("[{}]\n{}", dn, snip)
                } else {
                    snip
                }
            } else {
                snip
            }
        } else {
            format!("{}: {}", h.source_label, snip)
        };
        if used_chars + line.len() + 1 > char_budget && !lines.is_empty() {
            break;
        }
        used_chars += line.len() + 1;
        lines.push(line);
    }
    lines.reverse();
    let prompt_block = lines.join("\n");
    let tokens_used = (prompt_block.len() + 3) / 4;
    RagRecallResult { hits: chosen, consensus_glome64: consensus, prompt_block, tokens_used }
}

/// Retrieves global `web:*` enrichment engrams (`chat_hash == 0`) with optional user-flow
/// profile glome alignment and MMR diversity. Strictly NEVER reads another chat's messages or docs.
pub fn retrieve_web_enrichment(
    root: &Path,
    query: &str,
    profile_glome: Option<&[f32; AISAT_STATE_DIM]>,
    top_k: usize,
    max_tokens: usize,
) -> RagRecallResult {
    let empty = RagRecallResult {
        hits: Vec::new(),
        consensus_glome64: [0.0; AISAT_STATE_DIM],
        prompt_block: String::new(),
        tokens_used: 0,
    };
    if top_k == 0 || max_tokens == 0 || query.trim().is_empty() {
        return empty;
    }
    let mut mem = load_chat_memory(root);
    if mem.engrams.is_empty() {
        return empty;
    }
    let q_enc = aisat_encode_knowledge_packet(query, false);
    let mut scored: Vec<(usize, f32)> = Vec::new();
    for (i, e) in mem.engrams.iter().enumerate() {
        if e.chat_hash != 0 || !e.source_label.starts_with("web:") {
            continue;
        }
        let tc = e.trit_sig.cosine_f32(q_enc.trit_sig);
        let gc = cos_q8(&e.glome_q8, &q_enc.glome_q8);
        let pc = if let Some(pg) = profile_glome {
            let eg = q8_to_f32(&e.glome_q8);
            let mut dot = 0.0_f32;
            for j in 0..AISAT_STATE_DIM { dot += eg[j] * pg[j]; }
            dot.clamp(-1.0, 1.0).max(0.0)
        } else {
            0.0
        };
        let sc = 0.35 * tc + 0.35 * gc + 0.10 * pc + (e.salience.min(5.0)) * 0.04;
        if sc > 0.10 {
            scored.push((i, sc));
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(top_k.saturating_mul(4).max(12));

    let mut pool: Vec<(usize, RagHit)> = Vec::new();
    let q_low = query.to_ascii_lowercase();
    let q_content: HashSet<&str> = q_low
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|t| t.len() >= 3 && !stackc_lm::deep_rag::is_stopword(t))
        .collect();
    for (i, base_sc) in scored {
        let e = &mem.engrams[i];
        let Some(text) = decode_payload(e) else { continue; };
        let lex = if q_content.is_empty() {
            0.0
        } else {
            let d_low = text.to_ascii_lowercase();
            let hits_c = q_content.iter().filter(|t| d_low.contains(*t)).count();
            (hits_c as f32) / (q_content.len() as f32)
        };
        let final_sc = base_sc + 0.65 * lex;
        if lex < 0.35 || final_sc < 0.58 {
            continue;
        }
        pool.push((
            i,
            RagHit {
                id: e.id,
                kind: RwemKind::from_u8(e.kind),
                score: final_sc,
                active_chat_match: false,
                source_label: e.source_label.clone(),
                text,
                glome64: q8_to_f32(&e.glome_q8),
            },
        ));
    }

    let mut chosen: Vec<(usize, RagHit)> = Vec::with_capacity(top_k);
    while chosen.len() < top_k && !pool.is_empty() {
        let mut best_pos = 0usize;
        let mut best_mmr = f32::NEG_INFINITY;
        for (pi, (_, cand)) in pool.iter().enumerate() {
            let max_sim = chosen
                .iter()
                .map(|(_, c)| {
                    let mut d = 0.0_f32;
                    for j in 0..AISAT_STATE_DIM { d += cand.glome64[j] * c.glome64[j]; }
                    d.clamp(0.0, 1.0)
                })
                .fold(0.0_f32, f32::max);
            let mmr = 0.75 * cand.score - 0.25 * max_sim;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_pos = pi;
            }
        }
        chosen.push(pool.swap_remove(best_pos));
    }

    let mut dirty = false;
    let mut consensus = [0.0_f32; AISAT_STATE_DIM];
    let mut w_sum = 0.0_f32;
    let char_budget = max_tokens.saturating_mul(4);
    let mut lines: Vec<String> = Vec::new();
    let mut used = 0usize;
    let mut hits: Vec<RagHit> = Vec::with_capacity(chosen.len());
    for (ei, h) in chosen {
        if let Some(en) = mem.engrams.get_mut(ei) {
            if en.salience < 6.0 {
                en.salience = (en.salience + 0.08).min(6.0);
                dirty = true;
            }
        }
        let w = h.score.max(0.05);
        for d in 0..AISAT_STATE_DIM { consensus[d] += h.glome64[d] * w; }
        w_sum += w;
        let snip: String = h.text.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(650).collect();
        let line = format!("{}: {}", h.source_label, snip);
        if used + line.len() + 1 <= char_budget || lines.is_empty() {
            used += line.len() + 1;
            lines.push(line);
        }
        hits.push(h);
    }
    if dirty {
        let _ = save_chat_memory(root, &mut mem);
    }
    if w_sum > 1e-6 {
        let inv = 1.0 / w_sum;
        for v in &mut consensus { *v *= inv; }
        normalize_s3_64(&mut consensus);
    }
    let prompt_block = lines.join("\n");
    let tokens_used = (prompt_block.len() + 3) / 4;
    RagRecallResult { hits, consensus_glome64: consensus, prompt_block, tokens_used }
}

pub fn compute_memory_stats(root: &Path) -> MemoryUsageStats {
    let mem = load_chat_memory(root);
    let vault_bytes = dir_size_bytes(&rwkv_vault_dir(root));
    let memory_file_bytes = fs::metadata(rwkv_memory_path(root)).map(|m| m.len()).unwrap_or(0);
    let mut doc_n = 0usize;
    let mut chat_n = 0usize;
    let mut raw_bytes = 0u64;
    let mut comp_bytes = 0u64;
    for e in &mem.engrams {
        if e.kind == RwemKind::Document as u8 { doc_n += 1; } else { chat_n += 1; }
        raw_bytes = raw_bytes.saturating_add(e.raw_len as u64);
        comp_bytes = comp_bytes.saturating_add(e.payload.len() as u64);
    }
    let ratio = if comp_bytes > 0 { raw_bytes as f64 / comp_bytes as f64 } else { 1.0 };
    MemoryUsageStats {
        vault_bytes,
        memory_file_bytes,
        cap_bytes: HYPER_RWKV_EXT_MEM_CAP_BYTES,
        engram_count: mem.engrams.len(),
        doc_engram_count: doc_n,
        chat_engram_count: chat_n,
        raw_bytes,
        compressed_bytes: comp_bytes,
        comp_ratio: ratio,
        consolidations: mem.consolidations,
        evictions: mem.evictions,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_crud_persists_and_deletes_cleanly() {
        let dir = std::env::temp_dir().join(format!("hrwkv_crud_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut s = create_chat(&dir, "First Chat").expect("create");
        s.messages.push(ChatMessage {
            role: "user".into(),
            text: "Hello RWKV-7".into(),
            ts: now_secs(),
            latent_meta: String::new(),
            rag_hits: 0,
        });
        save_chat(&dir, &s).expect("save");
        let list = list_chats(&dir);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].title, "First Chat");
        let loaded = load_chat(&dir, &s.id).expect("load");
        assert_eq!(loaded.messages.len(), 1);
        assert_eq!(loaded.messages[0].text, "Hello RWKV-7");
        delete_chat(&dir, &s.id, true).expect("delete");
        assert!(list_chats(&dir).is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn doc_attach_boosts_active_chat_rag_and_clear_removes_it() {
        let dir = std::env::temp_dir().join(format!("hrwkv_doc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut s1 = create_chat(&dir, "Alpha").expect("c1");
        let s2 = create_chat(&dir, "Beta").expect("c2");
        let doc = dir.join("secret_spec.txt");
        fs::write(&doc, "Project Zephyr uses a golden reactor core codenamed HELIOS-42 operating at 918 Kelvin.").expect("write");
        let meta = ingest_document_into_chat(&dir, &mut s1, &doc).expect("ingest");
        assert_eq!(meta.chunk_count, 1);

        let r1 = retrieve_fixed_rag(&dir, &s1.id, "What is Project Zephyr reactor codename?", 4, 512);
        assert!(!r1.hits.is_empty());
        assert!(r1.hits[0].active_chat_match);
        assert!(r1.prompt_block.contains("HELIOS-42"));

        let r2 = retrieve_fixed_rag(&dir, &s2.id, "What is Project Zephyr reactor codename?", 4, 512);
        assert!(r2.hits.is_empty() || !r2.hits[0].active_chat_match);

        let removed = clear_chat_documents(&dir, &mut s1).expect("clear");
        assert_eq!(removed, 1);
        assert!(s1.docs.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn strict_thread_isolation_blocks_cross_chat_docs_and_messages() {
        let dir = std::env::temp_dir().join(format!("hrwkv_iso_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut a = create_chat(&dir, "Thread A").expect("a");
        let b = create_chat(&dir, "Thread B").expect("b");
        let doc = dir.join("omega.txt");
        fs::write(&doc, "Classified station codename is OMEGA-91 located near Titan.").expect("write");
        let _ = ingest_document_into_chat(&dir, &mut a, &doc).expect("ingest");
        assert!(consolidate_discussion_turn(&dir, &a.id, "What is the Alpha Secret code?", "The Alpha Secret code is VECTRA-5.", None, 0.5));

        let ra_doc = retrieve_fixed_rag(&dir, &a.id, "What is OMEGA-91?", 4, 512);
        assert!(ra_doc.prompt_block.contains("OMEGA-91"));
        let ra_chat = retrieve_fixed_rag(&dir, &a.id, "What is the Alpha Secret code?", 4, 512);
        assert!(ra_chat.prompt_block.contains("VECTRA-5"));

        // Thread B must see ZERO hits from Thread A's doc or discussion
        let rb_doc = retrieve_fixed_rag(&dir, &b.id, "What is OMEGA-91?", 4, 512);
        assert!(rb_doc.hits.is_empty(), "cross-thread doc leak: {:?}", rb_doc.prompt_block);
        let rb_chat = retrieve_fixed_rag(&dir, &b.id, "What is the Alpha Secret code?", 4, 512);
        assert!(rb_chat.hits.is_empty(), "cross-thread chat leak: {:?}", rb_chat.prompt_block);

        // Deleting Thread A removes both its doc and discussion engrams
        delete_chat(&dir, &a.id, true).expect("del");
        assert!(load_chat_memory(&dir).engrams.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn overview_question_retrieves_opening_doc_chunks() {
        let dir = std::env::temp_dir().join(format!("hrwkv_open_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut s = create_chat(&dir, "Overview").expect("s");
        let mut body = String::from("Opening Executive Summary: This manual covers the Falcon-9 telemetry architecture and power bus.\n");
        for i in 0..8 {
            body.push_str(&format!("Appendix section {} contains auxiliary calibration table entries and sensor offsets {}.\n", i, i * 113).repeat(6));
        }
        let doc = dir.join("falcon_manual.txt");
        fs::write(&doc, body).expect("write");
        let _ = ingest_document_into_chat(&dir, &mut s, &doc).expect("ingest");
        let r = retrieve_fixed_rag(&dir, &s.id, "What is this document about?", 4, 512);
        assert!(!r.hits.is_empty());
        assert!(r.hits.iter().any(|h| h.source_label.ends_with("#1")), "expected #1 chunk, got: {:?}", r.hits.iter().map(|h| &h.source_label).collect::<Vec<_>>());
        assert!(r.prompt_block.contains("Executive Summary"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extended_memory_enforces_strict_cap_eviction() {
        let dir = std::env::temp_dir().join(format!("hrwkv_cap_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cap = 4096u64;
        for i in 0..25 {
            let u = format!("Unique discussion topic number {} about quantum lattice {} and crystals.", i, i * 17);
            let a = format!("Detailed response {} covering stabilizer code {} with parity checks.", i, i * 31);
            assert!(consolidate_discussion_turn_with_cap(&dir, "c1", &u, &a, None, 0.1, cap));
        }
        let mem = load_chat_memory(&dir);
        assert!(mem.evictions > 0, "cap eviction should have triggered");
        assert!(estimate_engrams_bytes(&mem) <= cap, "estimated bytes must stay <= cap");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn web_enrichment_recall_is_live_and_isolated_from_private_chats() {
        let dir = std::env::temp_dir().join(format!("hrwkv_web_iso_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = consolidate_web_knowledge_with_cap(
            &dir,
            "Optical Flow",
            "Optical flow estimates apparent motion vectors of brightness patterns between consecutive video frames for frame generation.",
            HYPER_RWKV_EXT_MEM_CAP_BYTES,
        );
        let _ = consolidate_discussion_turn(
            &dir,
            "private_chat",
            "Optical flow secret code is SECRET-OF-99.",
            "Saved private secret SECRET-OF-99.",
            None,
            0.9,
        );
        let wr = retrieve_web_enrichment(&dir, "How does optical flow work?", None, 3, 512);
        assert!(!wr.hits.is_empty(), "expected live web hit");
        assert!(wr.prompt_block.contains("web:Optical Flow"));
        assert!(!wr.prompt_block.contains("SECRET-OF-99"), "web recall leaked private chat");
        let _ = fs::remove_dir_all(&dir);
    }
}
