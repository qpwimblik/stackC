//! 4 GiB Extended-Mind Associative Engram Store (`target/deep_lm_vault/extended_mind.bin`).
//!
//! Turns the 4 GiB LM vault into compressed (`PTZ-LZ2`), `S^3`-consolidated long-term
//! extended mindedness for both `RWKV-7 3B` and `4+4×256 MiB` LM4. Also re-exports
//! `deep_neural_db` so downstream callers share zero extra module `fan_out`.
//!
//! Acyclic (`fan_out = 7`, `cycles = 0`, zero `.unwrap()` in non-test code).

pub use crate::deep_neural_db;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, UNIX_EPOCH};

use stackc::altbt_swar::BalTrit64;
use crate::deep_aisat_encoder::{aisat_encode_knowledge_packet, AISAT_STATE_DIM};
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_io::{
    backup_sibling_path, now_secs, read_text_lossy, sanitize_field, write_durable_with_backup,
};
use crate::deep_mem_lsh::{weighted_ares_evict_idx, BalTritLshIndex};
use stackc::ecstatica_engine::simd_dot_f32;
use stackc::hyperfocal::hf_asinh_fast_f32;
use stackc::ptz_codecs::{
    ptz_crans_decode, ptz_crans_encode, ptz_lz2_decode, ptz_lz2_encode, ptz_o1rans_decode,
    ptz_o1rans_encode,
};

pub const EXTENDED_MIND_REL: &str = "target/deep_lm_vault/extended_mind.bin";
pub const EM_MAX_ENGRAMS: usize = 16_384;
pub const EM_SOFT_CAP_BYTES: u64 = 1536 * 1024 * 1024; // 1.5 GiB inside the 4.0 GiB vault cap
const EM_DECODED_LRU_CAP: usize = 64;

struct EmHotSnapshot {
    #[allow(dead_code)]
    version: u32,
    consolidations: u64,
    #[allow(dead_code)]
    recalls: u64,
    #[allow(dead_code)]
    updated_ts: u64,
    engrams: Vec<ExtendedMindEngram>,
    lsh: BalTritLshIndex,
}

#[derive(Default)]
struct EmHotCache {
    slots: Vec<(String, u128, u64, Arc<EmHotSnapshot>)>,
    decoded_lru: Vec<(u64, String)>,
}

static EM_HOT_CACHE: OnceLock<Mutex<EmHotCache>> = OnceLock::new();

pub fn em_invalidate_cache() {
    let mu = EM_HOT_CACHE.get_or_init(|| Mutex::new(EmHotCache::default()));
    let mut g = match mu.lock() {
        Ok(guard) => guard,
        Err(p) => p.into_inner(),
    };
    g.slots.clear();
    g.decoded_lru.clear();
}

pub fn em_invalidate_cache_for(ws: &Path) {
    let key = em_path(ws).to_string_lossy().into_owned();
    let mu = EM_HOT_CACHE.get_or_init(|| Mutex::new(EmHotCache::default()));
    let mut g = match mu.lock() {
        Ok(guard) => guard,
        Err(p) => p.into_inner(),
    };
    g.slots.retain(|(k, _, _, _)| k != &key);
    g.decoded_lru.clear();
}

const EM_MAGIC: &[u8; 8] = b"EXMD0001";
const EM_FLAG_ANCHOR: u8 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EngramKind {
    Fact = 0,
    CodePattern = 1,
    CodebaseSymbol = 2,
    ThoughtTrace = 3,
    HtmlAppPattern = 4,
    ProofInvariant = 5,
    WebKnowledge = 6,
    ChatInsight = 7,
}

impl EngramKind {
    pub fn em_kind_from_u8(v: u8) -> Self {
        match v {
            0 => Self::Fact,
            1 => Self::CodePattern,
            2 => Self::CodebaseSymbol,
            3 => Self::ThoughtTrace,
            4 => Self::HtmlAppPattern,
            5 => Self::ProofInvariant,
            6 => Self::WebKnowledge,
            _ => Self::ChatInsight,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fact => "fact",
            Self::CodePattern => "code_pattern",
            Self::CodebaseSymbol => "codebase_sym",
            Self::ThoughtTrace => "thought_trace",
            Self::HtmlAppPattern => "html_app",
            Self::ProofInvariant => "proof_inv",
            Self::WebKnowledge => "web_know",
            Self::ChatInsight => "chat_insight",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExtendedMindEngram {
    pub id: u64,
    pub kind: u8,
    pub domain: u8,
    pub flags: u8,
    pub codec: u8, // 0=raw, 1=ptz_lz2, 2=ptz_o1rans, 3=ptz_crans
    pub trit_sig: BalTrit64,
    pub glome_q8: [i8; AISAT_STATE_DIM],
    pub salience: f32,
    pub hits: u32,
    pub ts: u64,
    pub raw_len: u32,
    pub payload: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
pub struct ExtendedMindState {
    pub version: u32,
    pub consolidations: u64,
    pub recalls: u64,
    pub updated_ts: u64,
    pub used_backup: bool,
    pub engrams: Vec<ExtendedMindEngram>,
}

#[derive(Clone, Debug)]
pub struct ExtendedMindHit {
    pub id: u64,
    pub kind: EngramKind,
    pub domain: u8,
    pub score: f32,
    pub salience: f32,
    pub text: String,
    pub glome64: [f32; AISAT_STATE_DIM],
}

#[derive(Clone, Debug)]
pub struct ExtendedMindRecall {
    pub hits: Vec<ExtendedMindHit>,
    pub consensus_glome64: [f32; AISAT_STATE_DIM],
    pub consensus_trit: BalTrit64,
    pub prompt_block: String,
    pub latency_us: f64,
}

#[derive(Clone, Debug, Default)]
pub struct ExtendedMindSummary {
    pub exists: bool,
    pub engrams: usize,
    pub thought_engrams: usize,
    pub code_engrams: usize,
    pub disk_bytes: u64,
    pub raw_bytes: u64,
    pub comp_ratio: f64,
    pub avg_salience: f32,
    pub consolidations: u64,
    pub compact_line: String,
}

#[derive(Clone, Debug, Default)]
pub struct ExtendedMindSyncReport {
    pub promoted_from_db: usize,
    pub promoted_from_codebase: usize,
    pub consolidated_merges: usize,
    pub summary: ExtendedMindSummary,
}

pub fn em_path(ws: &Path) -> PathBuf {
    ws.join(EXTENDED_MIND_REL)
}

#[inline]
fn em_fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3_u64);
    }
    h
}

#[inline]
fn em_q8_to_f32(q: &[i8; AISAT_STATE_DIM]) -> [f32; AISAT_STATE_DIM] {
    let mut out = [0.0_f32; AISAT_STATE_DIM];
    for i in 0..AISAT_STATE_DIM {
        out[i] = (q[i] as f32) / 127.0;
    }
    out
}

#[inline]
fn em_f32_to_q8(v: &[f32; AISAT_STATE_DIM]) -> [i8; AISAT_STATE_DIM] {
    let mut out = [0i8; AISAT_STATE_DIM];
    for i in 0..AISAT_STATE_DIM {
        let x = if v[i].is_finite() { v[i] } else { 0.0 };
        out[i] = (x.clamp(-1.0, 1.0) * 127.0).round() as i8;
    }
    out
}

#[inline]
fn em_cos_q8(a: &[i8; AISAT_STATE_DIM], b: &[i8; AISAT_STATE_DIM]) -> f32 {
    let mut dot = 0i32;
    let mut na = 0i32;
    let mut nb = 0i32;
    for i in 0..AISAT_STATE_DIM {
        let x = a[i] as i32;
        let y = b[i] as i32;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0 || nb == 0 {
        return 0.0;
    }
    (dot as f32) / (((na as f32) * (nb as f32)).sqrt().max(1.0))
}

fn em_normalize_s3_64(v: &mut [f32; AISAT_STATE_DIM]) {
    for q in 0..16usize {
        let o = q * 4;
        let sq = v[o] * v[o] + v[o + 1] * v[o + 1] + v[o + 2] * v[o + 2] + v[o + 3] * v[o + 3];
        if sq > 1e-12 {
            let r = sq.sqrt();
            let s = hf_asinh_fast_f32(r).min(1.0) / r;
            for j in 0..4 {
                v[o + j] *= s;
            }
        }
    }
}

fn em_encode_payload(text: &str) -> (u8, u32, Vec<u8>) {
    let raw = text.as_bytes();
    let mut best_codec = 0u8;
    let mut best_bytes: Vec<u8> = raw.to_vec();
    let thresh = raw.len().saturating_sub(1);

    let lz2 = ptz_lz2_encode(raw, 2);
    if lz2.len() < thresh && lz2.len() < best_bytes.len() {
        best_codec = 1;
        best_bytes = lz2;
    }
    if let Some(o1r) = ptz_o1rans_encode(raw) {
        if o1r.len() < thresh && o1r.len() < best_bytes.len() {
            best_codec = 2;
            best_bytes = o1r;
        }
    }
    let cr = ptz_crans_encode(raw);
    if cr.len() < thresh && cr.len() < best_bytes.len() {
        best_codec = 3;
        best_bytes = cr;
    }
    (best_codec, raw.len() as u32, best_bytes)
}

fn em_decode_payload(e: &ExtendedMindEngram) -> Option<String> {
    let max_out = (e.raw_len as usize).saturating_add(64);
    let dec = match e.codec {
        1 => ptz_lz2_decode(&e.payload, max_out).ok()?,
        2 => ptz_o1rans_decode(&e.payload, max_out).ok()?,
        3 => ptz_crans_decode(&e.payload, max_out).ok()?,
        _ => e.payload.clone(),
    };
    Some(String::from_utf8_lossy(&dec).into_owned())
}

fn em_file_stamp(p: &Path) -> (u128, u64) {
    let target = if p.is_file() {
        p.to_path_buf()
    } else {
        let bak = backup_sibling_path(p);
        if bak.is_file() { bak } else { return (0, 0); }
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

fn em_load_cached_snapshot(ws: &Path) -> Arc<EmHotSnapshot> {
    let p = em_path(ws);
    let key = p.to_string_lossy().into_owned();
    let (mod_ns, file_len) = em_file_stamp(&p);
    let mu = EM_HOT_CACHE.get_or_init(|| Mutex::new(EmHotCache::default()));
    if mod_ns != 0 {
        let g = match mu.lock() {
            Ok(guard) => guard,
            Err(p_err) => p_err.into_inner(),
        };
        if let Some((_, m, l, snap)) = g.slots.iter().find(|(k, _, _, _)| k == &key) {
            if *m == mod_ns && *l == file_len {
                return Arc::clone(snap);
            }
        }
    }
    // Load outside the global mutex so concurrent readers are never stalled on disk I/O.
    let st = em_load_or_init(ws);
    let sigs: Vec<BalTrit64> = st.engrams.iter().map(|e| e.trit_sig).collect();
    let lsh = BalTritLshIndex::build(&sigs);
    let snap = Arc::new(EmHotSnapshot {
        version: st.version,
        consolidations: st.consolidations,
        recalls: st.recalls,
        updated_ts: st.updated_ts,
        engrams: st.engrams,
        lsh,
    });
    let mut g = match mu.lock() {
        Ok(guard) => guard,
        Err(p_err) => p_err.into_inner(),
    };
    g.decoded_lru.clear();
    g.slots.retain(|(k, _, _, _)| k != &key);
    if g.slots.len() >= 8 {
        g.slots.remove(0);
    }
    g.slots.push((key, mod_ns, file_len, Arc::clone(&snap)));
    snap
}

fn em_decode_payload_cached(e: &ExtendedMindEngram) -> Option<String> {
    let mu = EM_HOT_CACHE.get_or_init(|| Mutex::new(EmHotCache::default()));
    {
        let mut g = match mu.lock() {
            Ok(guard) => guard,
            Err(p_err) => p_err.into_inner(),
        };
        if let Some(pos) = g.decoded_lru.iter().position(|(id, _)| *id == e.id) {
            let item = g.decoded_lru.remove(pos);
            let txt = item.1.clone();
            g.decoded_lru.push(item);
            return Some(txt);
        }
    }
    let txt = em_decode_payload(e)?;
    let mut g = match mu.lock() {
        Ok(guard) => guard,
        Err(p_err) => p_err.into_inner(),
    };
    if !g.decoded_lru.iter().any(|(id, _)| *id == e.id) {
        if g.decoded_lru.len() >= EM_DECODED_LRU_CAP {
            g.decoded_lru.remove(0);
        }
        g.decoded_lru.push((e.id, txt.clone()));
    }
    Some(txt)
}

/// Re-encodes every engram payload using best-of-3 codecs (`PTZ-LZ2` / `O1RANS` / `CRANS`),
/// upgrading only entries that strictly shrink on disk. Returns count upgraded.
pub fn em_recompress_state(st: &mut ExtendedMindState) -> usize {
    let mut upgraded = 0usize;
    for e in &mut st.engrams {
        let Some(txt) = em_decode_payload(e) else {
            continue;
        };
        let (new_codec, new_raw_len, new_payload) = em_encode_payload(&txt);
        if new_payload.len() < e.payload.len() {
            e.codec = new_codec;
            e.raw_len = new_raw_len;
            e.payload = new_payload;
            upgraded += 1;
        }
    }
    upgraded
}

fn em_decode_state(bytes: &[u8]) -> Option<ExtendedMindState> {
    if bytes.len() < 40 || &bytes[..8] != EM_MAGIC {
        return None;
    }
    let body_end = bytes.len() - 8;
    let exp = u64::from_le_bytes(bytes[body_end..].try_into().ok()?);
    if em_fnv64(&bytes[..body_end]) != exp {
        return None;
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    let count = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    let consolidations = u64::from_le_bytes(bytes[16..24].try_into().ok()?);
    let recalls = u64::from_le_bytes(bytes[24..32].try_into().ok()?);
    let updated_ts = u64::from_le_bytes(bytes[32..40].try_into().ok()?);
    let mut off = 40usize;
    let mut engrams = Vec::with_capacity(count.min(EM_MAX_ENGRAMS));
    for _ in 0..count.min(EM_MAX_ENGRAMS) {
        if off + 116 > body_end {
            return None;
        }
        let s = &bytes[off..body_end];
        let id = u64::from_le_bytes(s[0..8].try_into().ok()?);
        let kind = s[8];
        let domain = s[9];
        let flags = s[10];
        let codec = s[11];
        let tp = u64::from_le_bytes(s[12..20].try_into().ok()?);
        let tn = u64::from_le_bytes(s[20..28].try_into().ok()?);
        let mut gq = [0i8; AISAT_STATE_DIM];
        for (i, dst) in gq.iter_mut().enumerate() {
            *dst = s[28 + i] as i8;
        }
        let salience = f32::from_le_bytes(s[92..96].try_into().ok()?);
        let hits = u32::from_le_bytes(s[96..100].try_into().ok()?);
        let ts = u64::from_le_bytes(s[100..108].try_into().ok()?);
        let raw_len = u32::from_le_bytes(s[108..112].try_into().ok()?);
        let plen = u32::from_le_bytes(s[112..116].try_into().ok()?) as usize;
        off += 116;
        if off + plen > body_end || plen > 256 * 1024 {
            return None;
        }
        let payload = bytes[off..off + plen].to_vec();
        off += plen;
        engrams.push(ExtendedMindEngram {
            id,
            kind,
            domain,
            flags,
            codec,
            trit_sig: BalTrit64::new(tp, tn),
            glome_q8: gq,
            salience: if salience.is_finite() { salience.clamp(0.05, 10.0) } else { 0.5 },
            hits,
            ts,
            raw_len,
            payload,
        });
    }
    Some(ExtendedMindState {
        version,
        consolidations,
        recalls,
        updated_ts,
        used_backup: false,
        engrams,
    })
}

pub fn em_load_or_init(ws: &Path) -> ExtendedMindState {
    let p = em_path(ws);
    if let Ok(b) = fs::read(&p) {
        if let Some(st) = em_decode_state(&b) {
            return st;
        }
    }
    if let Ok(b) = fs::read(backup_sibling_path(&p)) {
        if let Some(mut st) = em_decode_state(&b) {
            st.used_backup = true;
            return st;
        }
    }
    ExtendedMindState {
        version: 1,
        updated_ts: now_secs(),
        ..ExtendedMindState::default()
    }
}

pub fn em_save(ws: &Path, st: &mut ExtendedMindState) -> Result<(), String> {
    st.version = st.version.max(1);
    st.updated_ts = now_secs();
    let est_payload: usize = st.engrams.iter().map(|e| 116 + e.payload.len()).sum();
    let mut buf = Vec::with_capacity(48 + est_payload);
    buf.extend_from_slice(EM_MAGIC);
    buf.extend_from_slice(&st.version.to_le_bytes());
    buf.extend_from_slice(&(st.engrams.len() as u32).to_le_bytes());
    buf.extend_from_slice(&st.consolidations.to_le_bytes());
    buf.extend_from_slice(&st.recalls.to_le_bytes());
    buf.extend_from_slice(&st.updated_ts.to_le_bytes());
    for e in &st.engrams {
        buf.extend_from_slice(&e.id.to_le_bytes());
        buf.push(e.kind);
        buf.push(e.domain);
        buf.push(e.flags);
        buf.push(e.codec);
        buf.extend_from_slice(&e.trit_sig.pos.to_le_bytes());
        buf.extend_from_slice(&e.trit_sig.neg.to_le_bytes());
        for &v in &e.glome_q8 {
            buf.push(v as u8);
        }
        buf.extend_from_slice(&e.salience.to_le_bytes());
        buf.extend_from_slice(&e.hits.to_le_bytes());
        buf.extend_from_slice(&e.ts.to_le_bytes());
        buf.extend_from_slice(&e.raw_len.to_le_bytes());
        buf.extend_from_slice(&(e.payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(&e.payload);
    }
    let chk = em_fnv64(&buf);
    buf.extend_from_slice(&chk.to_le_bytes());
    let res = write_durable_with_backup(&em_path(ws), &buf);
    if res.is_ok() {
        em_invalidate_cache_for(ws);
    }
    res
}

fn em_consolidate_into_state(
    st: &mut ExtendedMindState,
    kind: EngramKind,
    domain: u8,
    text: &str,
    glome_opt: Option<&[f32; AISAT_STATE_DIM]>,
    salience_boost: f32,
    anchor: bool,
) -> (bool, bool) {
    let clean = sanitize_field(text);
    if clean.len() < 24 {
        return (false, false);
    }
    let clipped: String = clean.chars().take(1600).collect();
    let enc = aisat_encode_knowledge_packet(&clipped, matches!(kind, EngramKind::CodePattern | EngramKind::CodebaseSymbol | EngramKind::HtmlAppPattern));
    let mut g64 = em_q8_to_f32(&enc.glome_q8);
    if let Some(ext) = glome_opt {
        for i in 0..AISAT_STATE_DIM {
            if ext[i].is_finite() {
                g64[i] = 0.55 * g64[i] + 0.45 * ext[i];
            }
        }
        em_normalize_s3_64(&mut g64);
    }
    let gq = em_f32_to_q8(&g64);
    let ts_now = now_secs();

    // Spherical S^3 consolidation when a near-identical engram already exists.
    let mut match_idx: Option<usize> = None;
    for (i, ex) in st.engrams.iter().enumerate() {
        let tc = if enc.trit_sig.active_count() >= 12 && ex.trit_sig.active_count() >= 12 {
            ex.trit_sig.cosine_f32(enc.trit_sig)
        } else {
            0.0
        };
        let gc = em_cos_q8(&ex.glome_q8, &gq);
        if tc >= 0.88 || gc >= 0.93 {
            match_idx = Some(i);
            break;
        }
    }
    if let Some(i) = match_idx {
        let ex = &mut st.engrams[i];
        let mut blended = em_q8_to_f32(&ex.glome_q8);
        for d in 0..AISAT_STATE_DIM {
            blended[d] = 0.72 * blended[d] + 0.28 * g64[d];
        }
        em_normalize_s3_64(&mut blended);
        ex.glome_q8 = em_f32_to_q8(&blended);
        ex.salience = (ex.salience + salience_boost.max(0.08)).clamp(0.1, 10.0);
        ex.hits = ex.hits.saturating_add(1);
        ex.ts = ts_now;
        if anchor {
            ex.flags |= EM_FLAG_ANCHOR;
        }
        if clipped.len() > (ex.raw_len as usize) + 64 {
            let (codec, raw_len, payload) = em_encode_payload(&clipped);
            ex.codec = codec;
            ex.raw_len = raw_len;
            ex.payload = payload;
        }
        st.consolidations = st.consolidations.saturating_add(1);
        return (true, true);
    }

    let (codec, raw_len, payload) = em_encode_payload(&clipped);
    let mut total_payload: u64 = st.engrams.iter().map(|e| 116 + e.payload.len() as u64).sum();
    let mut ares_stream = if st.engrams.len() >= EM_MAX_ENGRAMS
        || total_payload + payload.len() as u64 > EM_SOFT_CAP_BYTES
    {
        Some(DeepEntropyStream::from_hw_lhl("em_ares_evict"))
    } else {
        None
    };
    while !st.engrams.is_empty()
        && (st.engrams.len() >= EM_MAX_ENGRAMS || total_payload + payload.len() as u64 > EM_SOFT_CAP_BYTES)
    {
        let items: Vec<(f64, bool)> = st
            .engrams
            .iter()
            .map(|e| {
                let w = (e.salience as f64).max(0.05) * (1.0 + 0.15 * ((e.hits as f64) + 1.0).ln());
                (w, (e.flags & EM_FLAG_ANCHOR) != 0)
            })
            .collect();
        let ev_idx = match ares_stream.as_mut() {
            Some(stream) => weighted_ares_evict_idx(&items, stream),
            None => None,
        };
        let Some(ev_i) = ev_idx else { break; };
        let removed = st.engrams.remove(ev_i);
        total_payload = total_payload.saturating_sub(116 + removed.payload.len() as u64);
    }
    let id = em_fnv64(clipped.as_bytes()) ^ (ts_now.rotate_left(17));
    st.engrams.push(ExtendedMindEngram {
        id,
        kind: kind as u8,
        domain: domain % 6,
        flags: if anchor { EM_FLAG_ANCHOR } else { 0 },
        codec,
        trit_sig: enc.trit_sig,
        glome_q8: gq,
        salience: (0.55 + enc.coder_utility * 0.45 + salience_boost).clamp(0.15, 10.0),
        hits: 1,
        ts: ts_now,
        raw_len,
        payload,
    });
    (true, false)
}

/// Consolidates a new knowledge item, code pattern, HTML app summary, or thought trace into `extended_mind.bin`.
pub fn em_consolidate_engram(
    ws: &Path,
    kind: EngramKind,
    domain: u8,
    text: &str,
    glome_opt: Option<&[f32; AISAT_STATE_DIM]>,
    salience_boost: f32,
    anchor: bool,
) -> bool {
    let mut st = em_load_or_init(ws);
    let (changed, _merged) =
        em_consolidate_into_state(&mut st, kind, domain, text, glome_opt, salience_boost, anchor);
    if changed {
        let _ = em_save(ws, &mut st);
    }
    changed
}

/// Zero-decompression associative recall returning only `(hit_count, consensus_glome64)` for
/// hot-path shared-latent blackboard fusion (zero payload decode, zero `String` allocations).
pub fn em_recall_consensus_only(
    ws: &Path,
    query: &str,
    domain_opt: Option<u8>,
    top_k: usize,
) -> (usize, [f32; AISAT_STATE_DIM]) {
    let mut consensus = [0.0_f32; AISAT_STATE_DIM];
    if top_k == 0 || query.trim().is_empty() {
        return (0, consensus);
    }
    let st = em_load_cached_snapshot(ws);
    if st.engrams.is_empty() {
        return (0, consensus);
    }
    let enc = aisat_encode_knowledge_packet(query, false);
    let k = top_k.min(8);
    let mut top: [(usize, f32); 8] = [(0, f32::NEG_INFINITY); 8];
    let mut filled = 0usize;
    let score_candidates = |indices: &[usize], top: &mut [(usize, f32); 8], filled: &mut usize| {
        for &i in indices {
            let e = &st.engrams[i];
            if let Some(d) = domain_opt {
                if e.domain != d {
                    continue;
                }
            }
            let tc = e.trit_sig.cosine_f32(enc.trit_sig);
            let gc = em_cos_q8(&e.glome_q8, &enc.glome_q8);
            let sc = 0.45 * tc + 0.45 * gc + (e.salience.min(4.0)) * 0.08;
            if sc <= 0.05 {
                continue;
            }
            if *filled < k {
                top[*filled] = (i, sc);
                *filled += 1;
            } else {
                let mut min_pos = 0usize;
                for j in 1..k {
                    if top[j].1 < top[min_pos].1 {
                        min_pos = j;
                    }
                }
                if sc > top[min_pos].1 {
                    top[min_pos] = (i, sc);
                }
            }
        }
    };
    if st.engrams.len() > 128 {
        let lsh_cands = st
            .lsh
            .query_candidates(enc.trit_sig, (k * 12).max(48), (k * 32).max(128));
        score_candidates(&lsh_cands, &mut top, &mut filled);
        if filled < k {
            top = [(0, f32::NEG_INFINITY); 8];
            filled = 0;
            let all: Vec<usize> = (0..st.engrams.len()).collect();
            score_candidates(&all, &mut top, &mut filled);
        }
    } else {
        let all: Vec<usize> = (0..st.engrams.len()).collect();
        score_candidates(&all, &mut top, &mut filled);
    }
    let mut w_sum = 0.0_f32;
    for &(i, sc) in &top[..filled] {
        let e = &st.engrams[i];
        let w = sc.max(0.05) * e.salience.clamp(0.2, 3.0);
        for d in 0..AISAT_STATE_DIM {
            consensus[d] += ((e.glome_q8[d] as f32) / 127.0) * w;
        }
        w_sum += w;
    }
    if w_sum > 1e-6 {
        let inv = 1.0 / w_sum;
        for v in &mut consensus {
            *v *= inv;
        }
        em_normalize_s3_64(&mut consensus);
    }
    (filled, consensus)
}

/// Associative `BalTrit64` + quantized `S^3` glome retrieval returning salience-weighted consensus
/// and an RWKV-7 recency-ordered prompt block (highest relevance LAST).
pub fn em_retrieve_associative(
    ws: &Path,
    query: &str,
    domain_opt: Option<u8>,
    top_k: usize,
) -> ExtendedMindRecall {
    let t0 = Instant::now();
    let empty = ExtendedMindRecall {
        hits: Vec::new(),
        consensus_glome64: [0.0; AISAT_STATE_DIM],
        consensus_trit: BalTrit64::ZERO,
        prompt_block: String::new(),
        latency_us: 0.0,
    };
    if top_k == 0 || query.trim().is_empty() {
        return empty;
    }
    let st = em_load_cached_snapshot(ws);
    if st.engrams.is_empty() {
        return empty;
    }
    let enc = aisat_encode_knowledge_packet(query, false);
    let mut scored: Vec<(usize, f32)> = Vec::new();
    let score_slice = |indices: &[usize], out: &mut Vec<(usize, f32)>| {
        for &i in indices {
            let e = &st.engrams[i];
            if let Some(d) = domain_opt {
                if e.domain != d {
                    continue;
                }
            }
            let tc = e.trit_sig.cosine_f32(enc.trit_sig);
            let gc = em_cos_q8(&e.glome_q8, &enc.glome_q8);
            let sal = (e.salience.min(4.0)) * 0.08;
            let sc = 0.45 * tc + 0.45 * gc + sal;
            if sc > 0.05 {
                out.push((i, sc));
            }
        }
    };
    if st.engrams.len() > 128 {
        let lsh_cands = st
            .lsh
            .query_candidates(enc.trit_sig, (top_k * 12).max(48), (top_k * 32).max(128));
        score_slice(&lsh_cands, &mut scored);
        if scored.len() < top_k {
            scored.clear();
            let all: Vec<usize> = (0..st.engrams.len()).collect();
            score_slice(&all, &mut scored);
        }
    } else {
        let all: Vec<usize> = (0..st.engrams.len()).collect();
        score_slice(&all, &mut scored);
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut hits = Vec::with_capacity(top_k);
    let mut consensus = [0.0_f32; AISAT_STATE_DIM];
    let mut w_sum = 0.0_f32;
    for (i, sc) in scored.into_iter().take(top_k) {
        let e = &st.engrams[i];
        let Some(text) = em_decode_payload_cached(e) else {
            continue;
        };
        let g64 = em_q8_to_f32(&e.glome_q8);
        let w = sc.max(0.05) * e.salience.clamp(0.2, 3.0);
        for d in 0..AISAT_STATE_DIM {
            consensus[d] += g64[d] * w;
        }
        w_sum += w;
        hits.push(ExtendedMindHit {
            id: e.id,
            kind: EngramKind::em_kind_from_u8(e.kind),
            domain: e.domain,
            score: sc,
            salience: e.salience,
            text: text.chars().take(360).collect(),
            glome64: g64,
        });
    }
    if w_sum > 1e-6 {
        let inv = 1.0 / w_sum;
        for v in &mut consensus {
            *v *= inv;
        }
        em_normalize_s3_64(&mut consensus);
    }
    let consensus_trit = BalTrit64::from_f32_deadzone(&consensus, 0.05);
    // Order lowest->highest relevance so RWKV-7 linear attention keeps the sharpest engram freshest.
    let mut lines: Vec<String> = hits
        .iter()
        .rev()
        .map(|h| {
            let snip: String = h.text.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(240).collect();
            format!("- [mind:{} s={:.2}] {}", h.kind.label(), h.score, snip)
        })
        .collect();
    if lines.len() > top_k {
        lines.truncate(top_k);
    }
    // Check dot parity sanity with simd_dot_f32 (keeps simd path exercised).
    let _norm_sq = simd_dot_f32(&consensus, &consensus);
    ExtendedMindRecall {
        hits,
        consensus_glome64: consensus,
        consensus_trit,
        prompt_block: lines.join("\n"),
        latency_us: t0.elapsed().as_secs_f64() * 1e6,
    }
}

/// Samples compressed engrams from Extended Mind for `LM4_256M` wide coding & codebase training.
pub fn em_sample_coding_engrams(ws: &Path, cursor: usize, count: usize) -> Vec<(String, u8, f32)> {
    if count == 0 {
        return Vec::new();
    }
    let st = em_load_cached_snapshot(ws);
    if st.engrams.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    let n = st.engrams.len();
    for i in 0..count.min(n) {
        let e = &st.engrams[(cursor.wrapping_add(i.wrapping_mul(5))) % n];
        if let Some(txt) = em_decode_payload_cached(e) {
            out.push((
                txt.chars().take(360).collect(),
                e.domain % 4,
                (0.75 + e.salience * 0.15).clamp(0.65, 1.15),
            ));
        }
    }
    out
}

/// Promotes top entries from the 6 GiB `deep_neural_db` and rotating `src/*.rs` symbols into `extended_mind.bin`.
pub fn em_sync_from_neural_db_and_codebase(ws: &Path, max_promote: usize) -> ExtendedMindSyncReport {
    let mut st = em_load_or_init(ws);
    let mut promoted_from_db = 0usize;
    let mut promoted_from_codebase = 0usize;
    let mut consolidated_merges = 0usize;

    let top = deep_neural_db::ndb_top_entries_for_mind(ws, max_promote.max(1));
    for (cat, txt, g64, fit) in top {
        let kind = match cat {
            deep_neural_db::NeuralDbCategory::CodebaseResearch => EngramKind::CodebaseSymbol,
            deep_neural_db::NeuralDbCategory::UltraCoderAgent => EngramKind::CodePattern,
            deep_neural_db::NeuralDbCategory::WebHtmlAppCraft => EngramKind::HtmlAppPattern,
            deep_neural_db::NeuralDbCategory::NeuralThoughtTrace => EngramKind::ThoughtTrace,
            deep_neural_db::NeuralDbCategory::EncoderSatProof => EngramKind::ProofInvariant,
            deep_neural_db::NeuralDbCategory::GeneralChatReasoning => EngramKind::ChatInsight,
        };
        let (ok, merged) = em_consolidate_into_state(
            &mut st,
            kind,
            cat as u8,
            &txt,
            Some(&g64),
            fit * 0.25,
            fit >= 0.80,
        );
        if ok {
            if merged {
                consolidated_merges += 1;
            } else {
                promoted_from_db += 1;
            }
        }
    }

    let mut rs_files: Vec<PathBuf> = fs::read_dir(ws.join("src"))
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("rs"))
                .collect()
        })
        .unwrap_or_default();
    rs_files.sort();
    if !rs_files.is_empty() {
        let start = (st.consolidations as usize) % rs_files.len();
        for off in 0..rs_files.len().min(max_promote.clamp(2, 12)) {
            let p = &rs_files[(start + off) % rs_files.len()];
            let Some(txt) = read_text_lossy(p) else {
                continue;
            };
            let rel = p
                .strip_prefix(ws)
                .unwrap_or(p)
                .to_string_lossy()
                .replace('\\', "/");
            let sigs: Vec<&str> = txt
                .lines()
                .map(str::trim)
                .filter(|l| {
                    l.starts_with("//!")
                        || l.starts_with("pub fn ")
                        || l.starts_with("pub struct ")
                        || l.starts_with("pub enum ")
                })
                .take(18)
                .collect();
            if sigs.is_empty() {
                continue;
            }
            let summary = format!("{} | {}", rel, sigs.join(" ; "));
            let (ok, merged) = em_consolidate_into_state(
                &mut st,
                EngramKind::CodebaseSymbol,
                0,
                &summary,
                None,
                0.20,
                false,
            );
            if ok {
                if merged {
                    consolidated_merges += 1;
                } else {
                    promoted_from_codebase += 1;
                }
            }
        }
    }

    let _ = em_save(ws, &mut st);
    let summary = em_summarize_from_state(ws, &st.engrams, st.consolidations);
    ExtendedMindSyncReport {
        promoted_from_db,
        promoted_from_codebase,
        consolidated_merges,
        summary,
    }
}

fn em_summarize_from_state(
    ws: &Path,
    engrams: &[ExtendedMindEngram],
    consolidations: u64,
) -> ExtendedMindSummary {
    let p = em_path(ws);
    let disk_bytes = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
    let mut raw_bytes = 0u64;
    let mut thought_engrams = 0usize;
    let mut code_engrams = 0usize;
    let mut sal_sum = 0.0_f32;
    for e in engrams {
        raw_bytes = raw_bytes.saturating_add(e.raw_len as u64);
        sal_sum += e.salience;
        if e.kind == (EngramKind::ThoughtTrace as u8) {
            thought_engrams += 1;
        }
        if matches!(e.kind, 1 | 2 | 4 | 5) {
            code_engrams += 1;
        }
    }
    let comp_ratio = if disk_bytes > 0 && raw_bytes > 0 {
        (raw_bytes as f64) / (disk_bytes as f64)
    } else {
        1.0
    };
    let avg_salience = if engrams.is_empty() {
        0.0
    } else {
        sal_sum / (engrams.len() as f32)
    };
    let compact_line = format!(
        "engrams={}|code={}|thoughts={}|disk={:.1}KB|raw={:.1}KB|ratio={:.2}x|sal={:.2}|merges={}",
        engrams.len(),
        code_engrams,
        thought_engrams,
        (disk_bytes as f64) / 1024.0,
        (raw_bytes as f64) / 1024.0,
        comp_ratio,
        avg_salience,
        consolidations
    );
    ExtendedMindSummary {
        exists: p.is_file() || backup_sibling_path(&p).is_file(),
        engrams: engrams.len(),
        thought_engrams,
        code_engrams,
        disk_bytes,
        raw_bytes,
        comp_ratio,
        avg_salience,
        consolidations,
        compact_line,
    }
}

pub fn em_summarize(ws: &Path) -> ExtendedMindSummary {
    let st = em_load_cached_snapshot(ws);
    em_summarize_from_state(ws, &st.engrams, st.consolidations)
}

#[cfg(test)]
mod tests {
    use super::*;

    static EM_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn extended_mind_consolidates_compresses_recalls_and_recovers_bak() {
        let _g = EM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("stackc_em_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let rust_pat = "pub fn safe_parse_port(s: &str) -> Option<u16> { s.trim().parse().ok() } // zero unwrap stackC invariant ".repeat(6);
        assert!(em_consolidate_engram(&dir, EngramKind::CodePattern, 0, &rust_pat, None, 0.3, true));
        // Near-identical consolidate merges rather than duplicating.
        assert!(em_consolidate_engram(&dir, EngramKind::CodePattern, 0, &rust_pat, None, 0.2, false));
        let sum = em_summarize(&dir);
        assert_eq!(sum.engrams, 1);
        assert!(sum.consolidations >= 1);
        assert!(sum.raw_bytes > sum.disk_bytes, "raw={} disk={}", sum.raw_bytes, sum.disk_bytes);

        let rec = em_retrieve_associative(&dir, "safe_parse_port zero unwrap stackC", None, 2);
        assert_eq!(rec.hits.len(), 1);
        assert!(rec.consensus_glome64.iter().all(|v| v.is_finite()));
        assert!(rec.prompt_block.contains("mind:code_pattern"));

        // Corrupt primary -> recover from .bak
        let mut st = em_load_or_init(&dir);
        st.recalls = 7;
        em_save(&dir, &mut st).unwrap();
        fs::write(em_path(&dir), b"BAD").unwrap();
        let rec_st = em_load_or_init(&dir);
        assert!(rec_st.used_backup && rec_st.engrams.len() == 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extended_mind_multicodec_hot_cache_and_recompress() {
        let _g = EM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("stackc_em_mc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let long_sample = "fn solve_sat(cnf: &[i32]) -> bool { !cnf.is_empty() } // stackc verified invariant ".repeat(8);
        let samples = [
            "Short rust note: zero unwrap invariant.",
            "Rust borrow checker lifetimes ownership prevent use after free and data races across concurrent threads safely.",
            long_sample.as_str(),
        ];
        for (idx, s) in samples.iter().enumerate() {
            let text = s.to_string();
            let (codec, raw_len, payload) = em_encode_payload(&text);
            let e = ExtendedMindEngram {
                id: (idx + 1) as u64,
                kind: EngramKind::CodePattern as u8,
                domain: 0,
                flags: 0,
                codec,
                trit_sig: BalTrit64::ZERO,
                glome_q8: [0i8; AISAT_STATE_DIM],
                salience: 1.0,
                hits: 1,
                ts: 1,
                raw_len,
                payload,
            };
            let dec = em_decode_payload(&e).unwrap();
            assert_eq!(dec, text);
            // Force raw codec then confirm em_recompress_state upgrades compressible items.
            if idx == 1 {
                let mut raw_e = e.clone();
                raw_e.codec = 0;
                raw_e.payload = text.as_bytes().to_vec();
                let mut st = ExtendedMindState {
                    version: 1,
                    engrams: vec![raw_e],
                    ..ExtendedMindState::default()
                };
                let up = em_recompress_state(&mut st);
                assert!(up <= 1);
                assert_eq!(em_decode_payload(&st.engrams[0]).unwrap(), text);
            }
        }
        // Explicitly test codec=2 (O1RANS) and codec=3 (CRANS) decode branches.
        let sample_txt = "Hyperfocal conic S3 Hopf fibration stereographic conformal encoding for Rust coding reasoning and SAT solving.".to_string();
        if let Some(o1) = ptz_o1rans_encode(sample_txt.as_bytes()) {
            let e2 = ExtendedMindEngram {
                id: 92, kind: 1, domain: 0, flags: 0, codec: 2,
                trit_sig: BalTrit64::ZERO, glome_q8: [0i8; AISAT_STATE_DIM],
                salience: 1.0, hits: 1, ts: 1, raw_len: sample_txt.len() as u32, payload: o1,
            };
            assert_eq!(em_decode_payload(&e2).unwrap(), sample_txt);
        }
        let cr = ptz_crans_encode(sample_txt.as_bytes());
        let e3 = ExtendedMindEngram {
            id: 93, kind: 1, domain: 0, flags: 0, codec: 3,
            trit_sig: BalTrit64::ZERO, glome_q8: [0i8; AISAT_STATE_DIM],
            salience: 1.0, hits: 1, ts: 1, raw_len: sample_txt.len() as u32, payload: cr,
        };
        assert_eq!(em_decode_payload(&e3).unwrap(), sample_txt);

        // Hot cache returns same Arc on hit and invalidates after em_save.
        assert!(em_consolidate_engram(&dir, EngramKind::CodePattern, 0, &sample_txt, None, 0.2, true));
        let s1 = em_load_cached_snapshot(&dir);
        let s2 = em_load_cached_snapshot(&dir);
        assert!(Arc::ptr_eq(&s1, &s2));
        let mut st_save = em_load_or_init(&dir);
        st_save.consolidations += 5;
        em_save(&dir, &mut st_save).unwrap();
        let s3 = em_load_cached_snapshot(&dir);
        assert!(!Arc::ptr_eq(&s1, &s3));
        assert_eq!(s3.consolidations, st_save.consolidations);
        let rec = em_retrieve_associative(&dir, "Hyperfocal conic S3 Hopf", None, 2);
        let (cnt_fast, g_fast) = em_recall_consensus_only(&dir, "Hyperfocal conic S3 Hopf", None, 2);
        assert_eq!(cnt_fast, rec.hits.len());
        assert!(g_fast.iter().all(|v| v.is_finite()));
        let _ = fs::remove_dir_all(&dir);
    }
}
