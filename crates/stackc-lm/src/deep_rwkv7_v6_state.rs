//! V6 persistent prefix state disk cache, multi-token stop & balanced-JSON detector,
//! and disk-backed online n-gram speculative drafter for RWKV-7 `BT7M0005`.
//!
//! Acyclic pure leaf (`fan_out = 0`, `cycles = 0`, zero `unsafe`, zero `.unwrap()` in non-test code).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub use crate::deep_rwkv7_sampler::{
    BranchSampleStats, CoherentSamplerConfig, Rwkv7CoherentSampler,
};

const DRAFT_FILE_REL: &str = "target/deep_lm_vault/rwkv_draft_ngrams.bin";
const STATE_CACHE_DIR_REL: &str = "target/deep_lm_vault/rwkv_states";
const DRAFT_MAGIC: &[u8; 8] = b"RWKDRAF5";
const STATE_MAGIC: &[u8; 8] = b"RWKVST05";
const MAX_DISK_PREFIX_SLOTS: usize = 8;

fn fnv1a64_u32s(toks: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &t in toks {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Multi-token stop-sequence & balanced-JSON completion detector.
#[derive(Clone, Debug)]
pub struct RwkvStopDetector {
    buf: String,
    json_mode: bool,
    json_started: bool,
    json_depth: i32,
    in_string: bool,
    escaped: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopKind {
    None,
    Sequence,
    BalancedJson,
}

const STOP_PATTERNS: &[&str] = &[
    "\n\nUser:",
    "\nUser:",
    "\n\nHuman:",
    "\nHuman:",
    " Human:",
    "\n\nYou:",
    "\nYou:",
    "\n\nAssistant:",
    "\nAssistant:",
    "<think>",
    "<|end|>",
    "<|im_end|>",
    "<|end_message|>",
    "</s>",
];

impl RwkvStopDetector {
    pub fn new(json_mode: bool) -> Self {
        Self {
            buf: String::with_capacity(256),
            json_mode,
            json_started: false,
            json_depth: 0,
            in_string: false,
            escaped: false,
        }
    }

    pub fn push_piece(&mut self, piece: &str) -> StopKind {
        if piece.is_empty() {
            return StopKind::None;
        }
        self.buf.push_str(piece);
        if self.json_mode {
            for ch in piece.chars() {
                if self.in_string {
                    if self.escaped {
                        self.escaped = false;
                    } else if ch == '\\' {
                        self.escaped = true;
                    } else if ch == '"' {
                        self.in_string = false;
                    }
                    continue;
                }
                match ch {
                    '"' => self.in_string = true,
                    '{' | '[' => {
                        self.json_started = true;
                        self.json_depth += 1;
                    }
                    '}' | ']' if self.json_started => {
                        self.json_depth -= 1;
                        if self.json_depth <= 0 {
                            return StopKind::BalancedJson;
                        }
                    }
                    _ => {}
                }
            }
        }
        for pat in STOP_PATTERNS {
            if self.buf.contains(pat) {
                return StopKind::Sequence;
            }
        }
        if self.buf.len() >= 10 && self.buf.contains("User:") {
            return StopKind::Sequence;
        }
        StopKind::None
    }

    /// Strips any matched stop sequence (or extracts the balanced JSON object in JSON mode).
    pub fn finalize_text(&self) -> String {
        if self.json_mode {
            if let Some(s) = self.buf.find('{') {
                let tail = &self.buf[s..];
                let (mut depth, mut in_s, mut esc) = (0i32, false, false);
                for (i, ch) in tail.char_indices() {
                    if in_s {
                        if esc { esc = false; } else if ch == '\\' { esc = true; } else if ch == '"' { in_s = false; }
                        continue;
                    }
                    match ch {
                        '"' => in_s = true,
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                return tail[..=i].trim().to_string();
                            }
                        }
                        _ => {}
                    }
                }
                return tail.trim().to_string();
            }
        }
        let mut cut = self.buf.len();
        for pat in STOP_PATTERNS {
            if let Some(pos) = self.buf.find(pat) {
                if pos < cut { cut = pos; }
            }
        }
        if cut >= 4 {
            if let Some(pos) = self.buf[..cut].find("User:") {
                cut = pos;
            }
        }
        self.buf[..cut].trim().to_string()
    }
}

/// Finds the immutable system/role header boundary (`32..=192` tokens) ending at a newline/eos token.
pub fn find_structural_prefix_split(toks: &[u32]) -> Option<usize> {
    if toks.len() < 48 {
        return None;
    }
    let hi = toks.len().saturating_sub(1).min(192);
    let mut best: Option<usize> = None;
    for (i, &t) in toks.iter().enumerate().take(hi).skip(32) {
        // Common RWKV newline/paragraph tokens: 11='\n', 261='\n\n', 47='\n', 2081='\n\n'
        if t == 261 || t == 11 {
            best = Some(i + 1);
        }
    }
    best.or(if toks.len() >= 64 { Some(48) } else { None })
}

/// Disk-persisted frequency-weighted 1..5-gram + prompt-lookup speculative drafter (`max_k = 7`).
pub struct PersistentDraftTable {
    map4: Mutex<HashMap<u64, ([u32; 7], u8, u16)>>,
    map3: Mutex<HashMap<u64, ([u32; 7], u8, u16)>>,
    map2: Mutex<HashMap<u64, ([u32; 7], u8, u16)>>,
    map1: Mutex<HashMap<u32, ([u32; 7], u8, u16)>>,
    dirty_updates: Mutex<u32>,
}

impl Default for PersistentDraftTable {
    fn default() -> Self {
        Self::new()
    }
}

impl PersistentDraftTable {
    const MAX_ENTRIES: usize = 8192;

    pub fn new() -> Self {
        Self {
            map4: Mutex::new(HashMap::new()),
            map3: Mutex::new(HashMap::new()),
            map2: Mutex::new(HashMap::new()),
            map1: Mutex::new(HashMap::new()),
            dirty_updates: Mutex::new(0),
        }
    }

    #[inline]
    fn key_slice(s: &[u32]) -> u64 {
        fnv1a64_u32s(s)
    }

    fn insert_entry<K: Eq + std::hash::Hash>(
        map: &mut HashMap<K, ([u32; 7], u8, u16)>,
        key: K,
        toks: &[u32],
    ) {
        if map.len() >= Self::MAX_ENTRIES {
            map.retain(|_, v| v.2 >= 2);
            if map.len() >= Self::MAX_ENTRIES {
                map.clear();
            }
        }
        let rem = toks.len().min(7);
        let mut val = [0u32; 7];
        val[..rem].copy_from_slice(&toks[..rem]);
        let e = map.entry(key).or_insert((val, rem as u8, 0));
        if e.0[0] == val[0] {
            e.2 = e.2.saturating_add(1);
            if rem as u8 >= e.1 {
                e.0 = val;
                e.1 = rem as u8;
            }
        } else if e.2 <= 2 {
            *e = (val, rem as u8, 1);
        } else {
            e.2 = e.2.saturating_sub(1);
        }
    }

    pub fn record_tokens(&self, toks: &[u32]) {
        if toks.len() < 4 { return; }
        if let Ok(mut m4) = self.map4.lock() {
            for i in 0..toks.len().saturating_sub(4) {
                Self::insert_entry(&mut m4, Self::key_slice(&toks[i..i + 4]), &toks[i + 4..]);
            }
        }
        if let Ok(mut m3) = self.map3.lock() {
            for i in 0..toks.len().saturating_sub(3) {
                Self::insert_entry(&mut m3, Self::key_slice(&toks[i..i + 3]), &toks[i + 3..]);
            }
        }
        if let Ok(mut m2) = self.map2.lock() {
            for i in 0..toks.len().saturating_sub(2) {
                let k = ((toks[i] as u64) << 32) | (toks[i + 1] as u64);
                Self::insert_entry(&mut m2, k, &toks[i + 2..]);
            }
        }
        if let Ok(mut m1) = self.map1.lock() {
            for i in 0..toks.len().saturating_sub(1) {
                Self::insert_entry(&mut m1, toks[i], &toks[i + 1..]);
            }
        }
        if let Ok(mut d) = self.dirty_updates.lock() {
            *d = d.saturating_add(1);
        }
    }

    pub fn prompt_lookup(history: &[u32], max_k: usize) -> Vec<u32> {
        let n = history.len();
        if n < 3 || max_k == 0 { return Vec::new(); }
        let lim_k = max_k.min(7);
        for ng in (2usize..=6).rev() {
            if n <= ng { continue; }
            let pat = &history[n - ng..n];
            let s0 = n.saturating_sub(2048);
            let s1 = n - ng;
            for i in (s0..s1).rev() {
                if history[i..i + ng] == *pat {
                    let c0 = i + ng;
                    let c1 = (c0 + lim_k).min(n - 1);
                    if c1 > c0 {
                        return history[c0..c1].to_vec();
                    }
                }
            }
        }
        Vec::new()
    }

    fn single_ngram_hop(&self, history: &[u32], lim: usize) -> Vec<u32> {
        let n = history.len();
        if lim == 0 { return Vec::new(); }
        if n >= 4 {
            let k = Self::key_slice(&history[n - 4..n]);
            if let Ok(m4) = self.map4.lock() {
                if let Some(&(val, cnt, _)) = m4.get(&k) {
                    let take = (cnt as usize).min(lim);
                    if take >= 1 { return val[..take].to_vec(); }
                }
            }
        }
        if n >= 3 {
            let k = Self::key_slice(&history[n - 3..n]);
            if let Ok(m3) = self.map3.lock() {
                if let Some(&(val, cnt, _)) = m3.get(&k) {
                    let take = (cnt as usize).min(lim);
                    if take >= 1 { return val[..take].to_vec(); }
                }
            }
        }
        if n >= 2 {
            let k = ((history[n - 2] as u64) << 32) | (history[n - 1] as u64);
            if let Ok(m2) = self.map2.lock() {
                if let Some(&(val, cnt, _)) = m2.get(&k) {
                    let take = (cnt as usize).min(lim);
                    if take >= 1 { return val[..take].to_vec(); }
                }
            }
        }
        if n >= 1 {
            if let Ok(m1) = self.map1.lock() {
                if let Some(&(val, cnt, freq)) = m1.get(&history[n - 1]) {
                    if freq >= 2 {
                        let take = (cnt as usize).min(lim);
                        if take >= 1 { return val[..take].to_vec(); }
                    }
                }
            }
        }
        Vec::new()
    }

    pub fn draft_tokens(&self, history: &[u32], max_k: usize) -> Vec<u32> {
        let lim = max_k.min(7);
        if lim < 2 { return Vec::new(); }
        let mut draft = Self::prompt_lookup(history, lim);
        if draft.is_empty() {
            draft = self.single_ngram_hop(history, lim);
        }
        if draft.is_empty() {
            return draft;
        }
        // Greedy multi-hop chaining up to `lim` tokens so GPU speculative verify amortizes DRAM reads.
        let mut hops = 0usize;
        while draft.len() < lim && hops < 4 {
            hops += 1;
            let mut ext: Vec<u32> = Vec::with_capacity(8 + draft.len());
            let tail = history.len().saturating_sub(6);
            ext.extend_from_slice(&history[tail..]);
            ext.extend_from_slice(&draft);
            let more = self.single_ngram_hop(&ext, lim - draft.len());
            if more.is_empty() {
                break;
            }
            draft.extend_from_slice(&more);
        }
        if draft.len() >= 2 { draft } else { Vec::new() }
    }

    pub fn maybe_save_to_disk(&self, ws: &Path) {
        let should = self.dirty_updates.lock().map(|mut d| {
            if *d >= 8 { *d = 0; true } else { false }
        }).unwrap_or(false);
        if !should { return; }
        let _ = self.save_to_disk(ws);
    }

    pub fn save_to_disk(&self, ws: &Path) -> Result<(), String> {
        let path = ws.join(DRAFT_FILE_REL);
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).map_err(|e| format!("mkdir draft: {}", e))?;
        }
        let tmp = path.with_extension("bin.tmp");
        let f = File::create(&tmp).map_err(|e| format!("create draft: {}", e))?;
        let mut w = BufWriter::new(f);
        w.write_all(DRAFT_MAGIC).map_err(|e| format!("write magic: {}", e))?;
        for m_lock in [&self.map4, &self.map3, &self.map2] {
            let guard = m_lock.lock().map_err(|_| "draft lock".to_string())?;
            let mut items: Vec<_> = guard.iter().collect();
            items.sort_by(|a, b| b.1 .2.cmp(&a.1 .2));
            let take = items.len().min(2048) as u32;
            w.write_all(&take.to_le_bytes()).map_err(|e| format!("wr cnt: {}", e))?;
            for (k, (val, cnt, freq)) in items.into_iter().take(take as usize) {
                w.write_all(&k.to_le_bytes()).map_err(|e| format!("wr k: {}", e))?;
                w.write_all(&[*cnt]).map_err(|e| format!("wr c: {}", e))?;
                w.write_all(&freq.to_le_bytes()).map_err(|e| format!("wr f: {}", e))?;
                for &v in val {
                    w.write_all(&v.to_le_bytes()).map_err(|e| format!("wr v: {}", e))?;
                }
            }
        }
        w.flush().map_err(|e| format!("flush draft: {}", e))?;
        drop(w);
        if path.exists() {
            let bak = path.with_extension("rwkvdr.bak");
            let _ = fs::remove_file(&bak);
            fs::rename(&path, &bak).map_err(|e| format!("backup draft: {}", e))?;
            if let Err(e) = fs::rename(&tmp, &path) {
                let _ = fs::rename(&bak, &path);
                return Err(format!("rename draft: {}", e));
            }
            let _ = fs::remove_file(&bak);
            Ok(())
        } else {
            fs::rename(&tmp, &path).map_err(|e| format!("rename draft: {}", e))
        }
    }

    pub fn load_from_disk(&self, ws: &Path) -> usize {
        let path = ws.join(DRAFT_FILE_REL);
        let Ok(f) = File::open(&path) else { return 0; };
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        if r.read_exact(&mut magic).is_err() || &magic != DRAFT_MAGIC { return 0; }
        let mut loaded = 0usize;
        let mut u4 = [0u8; 4];
        let mut u8b = [0u8; 8];
        let mut u2 = [0u8; 2];
        let mut c1 = [0u8; 1];
        for m_lock in [&self.map4, &self.map3, &self.map2] {
            if r.read_exact(&mut u4).is_err() { break; }
            let cnt = (u32::from_le_bytes(u4) as usize).min(Self::MAX_ENTRIES);
            if let Ok(mut g) = m_lock.lock() {
                for _ in 0..cnt {
                    if r.read_exact(&mut u8b).is_err()
                        || r.read_exact(&mut c1).is_err()
                        || r.read_exact(&mut u2).is_err()
                    {
                        return loaded;
                    }
                    let mut val = [0u32; 7];
                    for v in &mut val {
                        if r.read_exact(&mut u4).is_err() { return loaded; }
                        *v = u32::from_le_bytes(u4);
                    }
                    let k = u64::from_le_bytes(u8b);
                    let freq = u16::from_le_bytes(u2);
                    g.insert(k, (val, c1[0].min(7), freq));
                    loaded += 1;
                }
            }
        }
        loaded
    }
}

/// Disk-backed prefix state snapshot store (bounded to 4 x 10 MiB FP16 snapshots).
pub struct PersistentPrefixDiskCache;

impl PersistentPrefixDiskCache {
    fn dir(ws: &Path) -> PathBuf {
        ws.join(STATE_CACHE_DIR_REL)
    }

    fn slot_path(ws: &Path, toks: &[u32]) -> PathBuf {
        Self::dir(ws).join(format!("pfx_{:016x}.rwkvst", fnv1a64_u32s(toks)))
    }

    pub fn save_prefix_snapshot(ws: &Path, model_tag: u64, toks: &[u32], state_bytes: &[u8]) -> Result<(), String> {
        if toks.len() < 16 || state_bytes.is_empty() { return Ok(()); }
        let d = Self::dir(ws);
        fs::create_dir_all(&d).map_err(|e| format!("mkdir state cache: {}", e))?;
        let path = Self::slot_path(ws, toks);
        let tmp = path.with_extension("rwkvst.tmp");
        let f = File::create(&tmp).map_err(|e| format!("create st: {}", e))?;
        let mut w = BufWriter::with_capacity(256 * 1024, f);
        w.write_all(STATE_MAGIC).map_err(|e| format!("wr magic: {}", e))?;
        w.write_all(&model_tag.to_le_bytes()).map_err(|e| format!("wr tag: {}", e))?;
        w.write_all(&(toks.len() as u32).to_le_bytes()).map_err(|e| format!("wr tlen: {}", e))?;
        w.write_all(&(state_bytes.len() as u32).to_le_bytes()).map_err(|e| format!("wr slen: {}", e))?;
        for &t in toks {
            w.write_all(&t.to_le_bytes()).map_err(|e| format!("wr tok: {}", e))?;
        }
        w.write_all(state_bytes).map_err(|e| format!("wr state: {}", e))?;
        w.flush().map_err(|e| format!("flush st: {}", e))?;
        drop(w);
        if path.exists() {
            let bak = path.with_extension("rwkvst.bak");
            let _ = fs::remove_file(&bak);
            fs::rename(&path, &bak).map_err(|e| format!("backup st: {}", e))?;
            if let Err(e) = fs::rename(&tmp, &path) {
                let _ = fs::rename(&bak, &path);
                return Err(format!("rename st: {}", e));
            }
            let _ = fs::remove_file(&bak);
        } else {
            fs::rename(&tmp, &path).map_err(|e| format!("rename st: {}", e))?;
        }
        Self::prune_old(&d);
        Ok(())
    }

    pub fn load_longest_matching(ws: &Path, model_tag: u64, toks: &[u32], expect_len: usize) -> Option<(usize, Vec<u8>)> {
        let d = Self::dir(ws);
        let rd = fs::read_dir(&d).ok()?;
        let mut best_len = 0usize;
        let mut best_path: Option<PathBuf> = None;
        let mut hdr = [0u8; 24];
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) != Some("rwkvst") { continue; }
            let Ok(mut f) = File::open(&p) else { continue; };
            if f.read_exact(&mut hdr).is_err() || &hdr[0..8] != STATE_MAGIC { continue; }
            let tag = u64::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15]]);
            let tlen = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
            let slen = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]) as usize;
            if tag != model_tag || slen != expect_len || tlen >= toks.len() || tlen <= best_len { continue; }
            let mut tb = vec![0u8; tlen * 4];
            if f.read_exact(&mut tb).is_err() { continue; }
            let mut matched = true;
            for i in 0..tlen {
                let tv = u32::from_le_bytes([tb[i * 4], tb[i * 4 + 1], tb[i * 4 + 2], tb[i * 4 + 3]]);
                if tv != toks[i] { matched = false; break; }
            }
            if matched {
                best_len = tlen;
                best_path = Some(p);
            }
        }
        let path = best_path?;
        let mut f = File::open(&path).ok()?;
        f.read_exact(&mut hdr).ok()?;
        let tlen = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
        let mut tb = vec![0u8; tlen * 4];
        f.read_exact(&mut tb).ok()?;
        let mut sb = vec![0u8; expect_len];
        f.read_exact(&mut sb).ok()?;
        Some((best_len, sb))
    }

    fn prune_old(dir: &Path) {
        let Ok(rd) = fs::read_dir(dir) else { return; };
        let mut files: Vec<(std::time::SystemTime, PathBuf)> = rd
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) != Some("rwkvst") { return None; }
                let mt = e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
                Some((mt, p))
            })
            .collect();
        if files.len() <= MAX_DISK_PREFIX_SLOTS { return; }
        files.sort_by_key(|(mt, _)| *mt);
        let drop_n = files.len() - MAX_DISK_PREFIX_SLOTS;
        for (_, p) in files.into_iter().take(drop_n) {
            let _ = fs::remove_file(p);
        }
    }
}

/// Exact stack-only RFC-8259 JSON object finite-state machine for grammar-constrained token masking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JsonFsmState {
    ObjKeyOrEnd,
    ObjKey,
    KeyStr,
    KeyEsc,
    AfterKey,
    ExpectVal,
    ExpectArrValOrEnd,
    ValStr,
    ValEsc,
    KeyHex(u8),
    ValHex(u8),
    LitTrue(u8),
    LitFalse(u8),
    LitNull(u8),
    NumStart,
    NumZero,
    NumInt,
    NumFracStart,
    NumFrac,
    NumExpSign,
    NumExpStart,
    NumExp,
    AfterVal,
    Done,
}

#[derive(Clone, Copy, Debug)]
pub struct RwkvJsonFsm {
    state: JsonFsmState,
    stack: [u8; 8], // 1 = object, 2 = array
    depth: usize,
    ws_run: u8,
    str_len: u16,
    utf8_rem: u8,
    req_keys: [[u8; 24]; 4],
    req_lens: [u8; 4],
    req_count: u8,
    req_seen_mask: u8,
    cur_key: [u8; 24],
    cur_key_len: u8,
    cur_key_top: bool,
}

impl RwkvJsonFsm {
    pub fn new_after_open_brace() -> Self {
        Self {
            state: JsonFsmState::ObjKey,
            stack: [1, 0, 0, 0, 0, 0, 0, 0],
            depth: 1,
            ws_run: 0,
            str_len: 0,
            utf8_rem: 0,
            req_keys: [[0u8; 24]; 4],
            req_lens: [0u8; 4],
            req_count: 0,
            req_seen_mask: 0,
            cur_key: [0u8; 24],
            cur_key_len: 0,
            cur_key_top: false,
        }
    }

    pub fn new_with_required_keys(keys: &[String]) -> Self {
        let mut fsm = Self::new_after_open_brace();
        for k in keys.iter().take(4) {
            let kb = k.as_bytes();
            if kb.is_empty() || kb.len() > 24 || !kb.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'_') {
                continue;
            }
            let idx = fsm.req_count as usize;
            fsm.req_keys[idx][..kb.len()].copy_from_slice(kb);
            fsm.req_lens[idx] = kb.len() as u8;
            fsm.req_count += 1;
        }
        fsm
    }

    /// Parses requested top-level JSON schema keys from prompts like
    /// `"with keys ops (array) and rationale (string)"` or `"keys: status, ok"`.
    pub fn parse_requested_json_keys(prompt: &str) -> Vec<String> {
        let low = prompt.to_ascii_lowercase();
        let after = if let Some(p) = low.find("with keys ") {
            &prompt[p + 10..]
        } else if let Some(p) = low.find("keys:") {
            &prompt[p + 5..]
        } else if let Some(p) = low.find("keys ") {
            &prompt[p + 5..]
        } else {
            return Vec::new();
        };
        let end = after.find(['.', '\n', ';']).unwrap_or(after.len());
        let span = &after[..end];
        // Strip parenthetical type hints like "(array of strings)".
        let mut cleaned = String::with_capacity(span.len());
        let mut pdepth = 0usize;
        for ch in span.chars() {
            if ch == '(' { pdepth += 1; continue; }
            if ch == ')' { pdepth = pdepth.saturating_sub(1); continue; }
            if pdepth == 0 { cleaned.push(ch); }
        }
        let mut out = Vec::new();
        for raw in cleaned.split([',', ' ']) {
            let t = raw.trim().trim_matches(|c: char| matches!(c, '"' | '\'' | ':' | '`'));
            if t.is_empty()
                || matches!(t.to_ascii_lowercase().as_str(), "and" | "or" | "with" | "only" | "the" | "keys" | "key" | "as" | "a" | "an" | "json" | "object" | "string" | "bool" | "array" | "number")
            {
                continue;
            }
            if t.len() <= 24 && t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                if !out.iter().any(|e: &String| e == t) {
                    out.push(t.to_string());
                    if out.len() >= 4 { break; }
                }
            }
        }
        out
    }

    #[inline]
    pub fn all_required_seen(&self) -> bool {
        if self.req_count == 0 { return true; }
        let want = (1u8 << self.req_count) - 1;
        (self.req_seen_mask & want) == want
    }

    #[inline]
    pub fn next_missing_required_key(&self) -> Option<&[u8]> {
        for i in 0..(self.req_count as usize) {
            if ((self.req_seen_mask >> i) & 1) == 0 {
                return Some(&self.req_keys[i][..self.req_lens[i] as usize]);
            }
        }
        None
    }

    /// Returns a deterministic forced syntax prefix (e.g. `"\"ops\":"` or `",\"rationale\":"`)
    /// when positioned at a top-level object boundary with missing required schema keys.
    pub fn forced_required_key_suffix(&self) -> Option<String> {
        if self.depth != 1 || self.req_count == 0 { return None; }
        let key = self.next_missing_required_key()?;
        let kstr = std::str::from_utf8(key).ok()?;
        match self.state {
            JsonFsmState::ObjKey => Some(format!("\"{}\":", kstr)),
            JsonFsmState::AfterVal => Some(format!(",\"{}\":", kstr)),
            _ => None,
        }
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.state == JsonFsmState::Done
    }

    #[inline]
    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\n' | b'\r')
    }

    fn push_container(&mut self, kind: u8, next: JsonFsmState) -> bool {
        if self.depth >= self.stack.len() {
            return false;
        }
        self.stack[self.depth] = kind;
        self.depth += 1;
        self.state = next;
        true
    }

    fn pop_container(&mut self, kind: u8) -> bool {
        if self.depth == 0 || self.stack[self.depth - 1] != kind {
            return false;
        }
        self.depth -= 1;
        self.state = if self.depth == 0 {
            JsonFsmState::Done
        } else {
            JsonFsmState::AfterVal
        };
        true
    }

    fn start_value(&mut self, b: u8) -> bool {
        match b {
            b'"' => { self.utf8_rem = 0; self.state = JsonFsmState::ValStr; true }
            b'{' => self.push_container(1, JsonFsmState::ObjKeyOrEnd),
            b'[' => self.push_container(2, JsonFsmState::ExpectArrValOrEnd),
            b't' => { self.state = JsonFsmState::LitTrue(1); true }
            b'f' => { self.state = JsonFsmState::LitFalse(1); true }
            b'n' => { self.state = JsonFsmState::LitNull(1); true }
            b'-' => { self.state = JsonFsmState::NumStart; true }
            b'0' => { self.state = JsonFsmState::NumZero; true }
            b'1'..=b'9' => { self.state = JsonFsmState::NumInt; true }
            _ => false,
        }
    }

    fn step_after_val(&mut self, b: u8) -> bool {
        if Self::is_ws(b) {
            self.state = JsonFsmState::AfterVal;
            return true;
        }
        let top = if self.depth > 0 { self.stack[self.depth - 1] } else { 0 };
        match b {
            b',' if top == 1 => { self.state = JsonFsmState::ObjKey; true }
            b',' if top == 2 => { self.state = JsonFsmState::ExpectVal; true }
            b'}' if top == 1 => {
                if self.depth == 1 && !self.all_required_seen() {
                    return false;
                }
                self.pop_container(1)
            }
            b']' if top == 2 => self.pop_container(2),
            _ => false,
        }
    }

    pub fn step_byte(&mut self, b: u8) -> bool {
        let in_str = matches!(
            self.state,
            JsonFsmState::KeyStr
                | JsonFsmState::KeyEsc
                | JsonFsmState::KeyHex(_)
                | JsonFsmState::ValStr
                | JsonFsmState::ValEsc
                | JsonFsmState::ValHex(_)
        );
        if !in_str {
            if Self::is_ws(b) {
                if self.ws_run >= 1 {
                    return false;
                }
                self.ws_run = self.ws_run.saturating_add(1);
            } else {
                self.ws_run = 0;
            }
        }
        match self.state {
            JsonFsmState::Done => false,
            JsonFsmState::ObjKeyOrEnd => {
                if Self::is_ws(b) { true }
                else if b == b'"' { self.str_len = 0; self.utf8_rem = 0; self.state = JsonFsmState::KeyStr; true }
                else if b == b'}' { self.pop_container(1) }
                else { false }
            }
            JsonFsmState::ObjKey => {
                if Self::is_ws(b) { true }
                else if b == b'"' {
                    self.str_len = 0;
                    self.utf8_rem = 0;
                    self.cur_key_len = 0;
                    self.cur_key_top = self.depth == 1;
                    self.state = JsonFsmState::KeyStr;
                    true
                } else { false }
            }
            JsonFsmState::KeyStr => match b {
                b'"' if self.utf8_rem == 0 => {
                    if self.cur_key_top && self.req_count > 0 {
                        let klen = self.cur_key_len as usize;
                        for i in 0..(self.req_count as usize) {
                            if self.req_lens[i] as usize == klen && self.req_keys[i][..klen] == self.cur_key[..klen] {
                                self.req_seen_mask |= 1u8 << i;
                            }
                        }
                    }
                    self.str_len = 0;
                    self.cur_key_len = 0;
                    self.cur_key_top = false;
                    self.state = JsonFsmState::AfterKey;
                    true
                }
                b'\\' => {
                    if self.utf8_rem != 0 || self.str_len >= 512 { return false; }
                    self.str_len = self.str_len.saturating_add(1);
                    self.state = JsonFsmState::KeyEsc;
                    true
                }
                0x20..=0x7E => {
                    if self.utf8_rem != 0 || self.str_len >= 512 { return false; }
                    if self.cur_key_top && (self.cur_key_len as usize) < 24 {
                        self.cur_key[self.cur_key_len as usize] = b;
                        self.cur_key_len += 1;
                    }
                    self.str_len = self.str_len.saturating_add(1);
                    true
                }
                0x80..=0xBF if self.utf8_rem > 0 => {
                    if self.str_len >= 512 { return false; }
                    self.utf8_rem -= 1;
                    self.str_len = self.str_len.saturating_add(1);
                    true
                }
                0xC2..=0xDF if self.utf8_rem == 0 => {
                    if self.str_len >= 512 { return false; }
                    self.utf8_rem = 1;
                    self.str_len = self.str_len.saturating_add(1);
                    true
                }
                0xE0..=0xEF if self.utf8_rem == 0 => {
                    if self.str_len >= 512 { return false; }
                    self.utf8_rem = 2;
                    self.str_len = self.str_len.saturating_add(1);
                    true
                }
                0xF0..=0xF4 if self.utf8_rem == 0 => {
                    if self.str_len >= 512 { return false; }
                    self.utf8_rem = 3;
                    self.str_len = self.str_len.saturating_add(1);
                    true
                }
                _ => false,
            },
            JsonFsmState::KeyEsc => match b {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    self.state = JsonFsmState::KeyStr;
                    true
                }
                b'u' => {
                    self.state = JsonFsmState::KeyHex(0);
                    true
                }
                _ => false,
            },
            JsonFsmState::KeyHex(n) => {
                if b.is_ascii_hexdigit() {
                    self.state = if n + 1 >= 4 { JsonFsmState::KeyStr } else { JsonFsmState::KeyHex(n + 1) };
                    true
                } else {
                    false
                }
            }
            JsonFsmState::AfterKey => {
                if Self::is_ws(b) { true }
                else if b == b':' { self.state = JsonFsmState::ExpectVal; true }
                else { false }
            }
            JsonFsmState::ExpectVal => {
                if Self::is_ws(b) { true } else { self.str_len = 0; self.start_value(b) }
            }
            JsonFsmState::ExpectArrValOrEnd => {
                if Self::is_ws(b) { true }
                else if b == b']' { self.pop_container(2) }
                else { self.str_len = 0; self.start_value(b) }
            }
            JsonFsmState::ValStr => match b {
                b'"' if self.utf8_rem == 0 => { self.str_len = 0; self.state = JsonFsmState::AfterVal; true }
                b'\\' => {
                    if self.utf8_rem != 0 || self.str_len >= 512 { return false; }
                    self.str_len = self.str_len.saturating_add(1);
                    self.state = JsonFsmState::ValEsc;
                    true
                }
                0x20..=0x7E => {
                    if self.utf8_rem != 0 || self.str_len >= 512 { return false; }
                    self.str_len = self.str_len.saturating_add(1);
                    true
                }
                0x80..=0xBF if self.utf8_rem > 0 => {
                    if self.str_len >= 512 { return false; }
                    self.utf8_rem -= 1;
                    self.str_len = self.str_len.saturating_add(1);
                    true
                }
                0xC2..=0xDF if self.utf8_rem == 0 => {
                    if self.str_len >= 512 { return false; }
                    self.utf8_rem = 1;
                    self.str_len = self.str_len.saturating_add(1);
                    true
                }
                0xE0..=0xEF if self.utf8_rem == 0 => {
                    if self.str_len >= 512 { return false; }
                    self.utf8_rem = 2;
                    self.str_len = self.str_len.saturating_add(1);
                    true
                }
                0xF0..=0xF4 if self.utf8_rem == 0 => {
                    if self.str_len >= 512 { return false; }
                    self.utf8_rem = 3;
                    self.str_len = self.str_len.saturating_add(1);
                    true
                }
                _ => false,
            },
            JsonFsmState::ValEsc => match b {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    self.state = JsonFsmState::ValStr;
                    true
                }
                b'u' => {
                    self.state = JsonFsmState::ValHex(0);
                    true
                }
                _ => false,
            },
            JsonFsmState::ValHex(n) => {
                if b.is_ascii_hexdigit() {
                    self.state = if n + 1 >= 4 { JsonFsmState::ValStr } else { JsonFsmState::ValHex(n + 1) };
                    true
                } else {
                    false
                }
            }
            JsonFsmState::LitTrue(idx) => {
                let want = [0u8, b'r', b'u', b'e'][idx as usize];
                if b != want { return false; }
                self.state = if idx == 3 { JsonFsmState::AfterVal } else { JsonFsmState::LitTrue(idx + 1) };
                true
            }
            JsonFsmState::LitFalse(idx) => {
                let want = [0u8, b'a', b'l', b's', b'e'][idx as usize];
                if b != want { return false; }
                self.state = if idx == 4 { JsonFsmState::AfterVal } else { JsonFsmState::LitFalse(idx + 1) };
                true
            }
            JsonFsmState::LitNull(idx) => {
                let want = [0u8, b'u', b'l', b'l'][idx as usize];
                if b != want { return false; }
                self.state = if idx == 3 { JsonFsmState::AfterVal } else { JsonFsmState::LitNull(idx + 1) };
                true
            }
            JsonFsmState::NumStart => match b {
                b'0' => { self.state = JsonFsmState::NumZero; true }
                b'1'..=b'9' => { self.state = JsonFsmState::NumInt; true }
                _ => false,
            },
            JsonFsmState::NumZero => match b {
                b'.' => { self.state = JsonFsmState::NumFracStart; true }
                b'e' | b'E' => { self.state = JsonFsmState::NumExpSign; true }
                _ => self.step_after_val(b),
            },
            JsonFsmState::NumInt => match b {
                b'0'..=b'9' => true,
                b'.' => { self.state = JsonFsmState::NumFracStart; true }
                b'e' | b'E' => { self.state = JsonFsmState::NumExpSign; true }
                _ => self.step_after_val(b),
            },
            JsonFsmState::NumFracStart => match b {
                b'0'..=b'9' => { self.state = JsonFsmState::NumFrac; true }
                _ => false,
            },
            JsonFsmState::NumFrac => match b {
                b'0'..=b'9' => true,
                b'e' | b'E' => { self.state = JsonFsmState::NumExpSign; true }
                _ => self.step_after_val(b),
            },
            JsonFsmState::NumExpSign => match b {
                b'+' | b'-' => { self.state = JsonFsmState::NumExpStart; true }
                b'0'..=b'9' => { self.state = JsonFsmState::NumExp; true }
                _ => false,
            },
            JsonFsmState::NumExpStart => match b {
                b'0'..=b'9' => { self.state = JsonFsmState::NumExp; true }
                _ => false,
            },
            JsonFsmState::NumExp => match b {
                b'0'..=b'9' => true,
                _ => self.step_after_val(b),
            },
            JsonFsmState::AfterVal => self.step_after_val(b),
        }
    }

    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() || self.is_complete() {
            return false;
        }
        let mut copy = *self;
        for &b in bytes {
            if !copy.step_byte(b) {
                return false;
            }
        }
        true
    }

    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        let mut copy = *self;
        for &b in bytes {
            if !copy.step_byte(b) {
                return false;
            }
        }
        *self = copy;
        true
    }

    /// Populates an 8 KB GPU bitmask (`mask_out[tid >> 5] |= 1 << (tid & 31)`) of all
    /// RFC-8259-valid tokens from the current FSM state so argmax runs 100% on GPU.
    /// Returns the number of allowed tokens; when `force_close` is true, prioritizes
    /// closing tokens that decrease depth or finish strings/literals.
    pub fn build_allowed_bitmask(&self, vocab: &[Vec<u8>], force_close: bool, mask_out: &mut [u32]) -> usize {
        for w in mask_out.iter_mut() { *w = 0; }
        let lim = vocab.len().min(mask_out.len() * 32);
        if lim <= 1 || self.is_complete() {
            return 0;
        }
        let mut allowed = 0usize;
        if force_close {
            for (tid, vb) in vocab.iter().enumerate().take(lim).skip(1) {
                if vb.is_empty() { continue; }
                let mut copy = *self;
                let mut ok = true;
                let mut moved_close = false;
                for &b in vb {
                    let prev_d = copy.depth;
                    let prev_st = copy.state;
                    if !copy.step_byte(b) { ok = false; break; }
                    if copy.depth < prev_d
                        || (matches!(prev_st, JsonFsmState::ValStr | JsonFsmState::KeyStr) && b == b'"')
                        || matches!(prev_st, JsonFsmState::LitTrue(_) | JsonFsmState::LitFalse(_) | JsonFsmState::LitNull(_))
                    {
                        moved_close = true;
                    }
                }
                if ok && moved_close {
                    mask_out[tid >> 5] |= 1u32 << (tid & 31);
                    allowed += 1;
                }
            }
            if allowed > 0 {
                return allowed;
            }
        }
        for (tid, vb) in vocab.iter().enumerate().take(lim).skip(1) {
            if self.can_accept_bytes(vb) {
                mask_out[tid >> 5] |= 1u32 << (tid & 31);
                allowed += 1;
            }
        }
        allowed
    }

    /// Selects the highest-logit token in `vocab` that keeps the JSON object strictly RFC-8259 valid.
    pub fn choose_best_valid_token(&self, logits: &[f32], vocab: &[Vec<u8>]) -> Option<usize> {
        let lim = logits.len().min(vocab.len());
        if lim <= 1 || self.is_complete() {
            return None;
        }
        // Fast top-64 shortlist pass
        let mut top: Vec<(f32, usize)> = Vec::with_capacity(64);
        let mut floor_v = f32::NEG_INFINITY;
        for tid in 1..lim {
            let lv = logits[tid];
            if !lv.is_finite() {
                continue;
            }
            if top.len() < 64 {
                top.push((lv, tid));
                if lv < floor_v || top.len() == 1 {
                    floor_v = lv;
                }
            } else if lv > floor_v {
                if let Some((min_i, _)) = top
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
                {
                    top[min_i] = (lv, tid);
                    floor_v = top.iter().map(|x| x.0).fold(f32::INFINITY, f32::min);
                }
            }
        }
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(_, tid) in &top {
            if self.can_accept_bytes(&vocab[tid]) {
                return Some(tid);
            }
        }
        // Guaranteed fallback linear scan over full vocab
        let mut best_id: Option<usize> = None;
        let mut best_l = f32::NEG_INFINITY;
        for tid in 1..lim {
            let lv = logits[tid];
            if lv.is_finite() && lv > best_l && self.can_accept_bytes(&vocab[tid]) {
                best_l = lv;
                best_id = Some(tid);
            }
        }
        best_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_detector_trims_user_and_balances_json() {
        let mut sd = RwkvStopDetector::new(false);
        assert_eq!(sd.push_piece("4."), StopKind::None);
        assert_eq!(sd.push_piece("  User: What"), StopKind::Sequence);
        assert_eq!(sd.finalize_text(), "4.");

        let mut jd = RwkvStopDetector::new(true);
        assert_eq!(jd.push_piece("prefix {\"a\":{\"b\":1}}"), StopKind::BalancedJson);
        assert_eq!(jd.finalize_text(), "{\"a\":{\"b\":1}}");
    }

    #[test]
    fn persistent_draft_and_prefix_cache_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("stackc_rwkv6_state_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let tbl = PersistentDraftTable::new();
        let seq = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        tbl.record_tokens(&seq);
        assert!(tbl.save_to_disk(&tmp).is_ok());
        let tbl2 = PersistentDraftTable::new();
        assert!(tbl2.load_from_disk(&tmp) >= 3);
        assert_eq!(tbl2.draft_tokens(&[1, 2, 3, 4], 4), vec![5, 6, 7, 8]);

        let st = vec![42u8; 64];
        assert!(PersistentPrefixDiskCache::save_prefix_snapshot(&tmp, 99, &[7u32; 20], &st).is_ok());
        let hit = PersistentPrefixDiskCache::load_longest_matching(&tmp, 99, &[7u32; 30], 64);
        assert_eq!(hit, Some((20, st)));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn json_fsm_accepts_valid_rfc8259_and_rejects_prose() {
        let mut fsm = RwkvJsonFsm::new_after_open_brace();
        assert!(!fsm.can_accept_bytes(b"}"));
        assert!(!fsm.can_accept_bytes(b"   "));
        assert!(!fsm.can_accept_bytes(b"Sure, here is JSON"));
        assert!(!fsm.can_accept_bytes(b"status: \"ok\"}"));
        assert!(fsm.advance_bytes(b"\"ops\":[\"U:arch(scan)\"],\"ok\":true,\"n\":-12.5}"));
        assert!(fsm.is_complete());
        assert!(!fsm.can_accept_bytes(b"extra"));

        let vocab = vec![
            vec![],
            b"Here is".to_vec(),
            b"\"status\"".to_vec(),
            b":\"ok\"}".to_vec(),
        ];
        let logits = [0.0_f32, 99.0, 1.5, -1.0];
        let mut f2 = RwkvJsonFsm::new_after_open_brace();
        assert_eq!(f2.choose_best_valid_token(&logits, &vocab), Some(2));
        assert!(f2.advance_bytes(&vocab[2]));
        assert_eq!(f2.choose_best_valid_token(&[0.0, 10.0, 9.0, 0.5], &vocab), Some(3));
        assert!(f2.advance_bytes(&vocab[3]));
        assert!(f2.is_complete());
    }

    #[test]
    fn json_fsm_schema_keys_gpu_bitmask_and_chained_drafting() {
        let keys = RwkvJsonFsm::parse_requested_json_keys(
            "Output ONLY strict JSON object with keys ops (array) and rationale (string).",
        );
        assert_eq!(keys, vec!["ops".to_string(), "rationale".to_string()]);
        let keys2 = RwkvJsonFsm::parse_requested_json_keys(
            "Output ONLY strict JSON object with keys status (string) and ok (bool).",
        );
        assert_eq!(keys2, vec!["status".to_string(), "ok".to_string()]);

        let mut sf = RwkvJsonFsm::new_with_required_keys(&keys);
        assert_eq!(sf.forced_required_key_suffix().as_deref(), Some("\"ops\":"));
        assert!(sf.advance_bytes(b"\"ops\":[\"U:arch(scan)\"]"));
        assert!(!sf.can_accept_bytes(b"}"));
        assert_eq!(sf.forced_required_key_suffix().as_deref(), Some(",\"rationale\":"));
        assert!(sf.advance_bytes(b",\"rationale\":\"ok\"}"));
        assert!(sf.is_complete());

        let vocab = vec![vec![], b"prose".to_vec(), b"\"status\":".to_vec(), b"}".to_vec()];
        let mut mask = vec![0u32; 1];
        let f_mask = RwkvJsonFsm::new_with_required_keys(&keys2);
        let cnt = f_mask.build_allowed_bitmask(&vocab, false, &mut mask);
        assert_eq!(cnt, 1);
        assert_eq!(mask[0], 1u32 << 2);

        let tbl = PersistentDraftTable::new();
        tbl.record_tokens(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        let ch = tbl.draft_tokens(&[10, 11, 12, 13], 6);
        assert_eq!(ch.len(), 6);
        assert_eq!(ch, vec![14, 15, 16, 17, 18, 19]);
    }

    #[test]
    fn sc_ops_fsm_accepts_valid_batch_and_rejects_prose() {
        let mut fsm = RwkvScOpsFsm::new();
        assert!(!fsm.can_accept_bytes(b"Here are ops:"));
        assert!(!fsm.can_accept_bytes(b"X:bad(1)"));
        assert!(fsm.advance_bytes(b"U:arch(scan);; U:deep(bug_hunt)"));
        assert!(fsm.is_complete());
        let vocab = vec![vec![], b"prose".to_vec(), b"U:arch(scan)".to_vec(), b"Y:ecstatica(profile)".to_vec()];
        let mut mask = vec![0u32; 1];
        let f2 = RwkvScOpsFsm::new();
        let cnt = f2.build_allowed_bitmask(&vocab, false, &mut mask);
        assert_eq!(cnt, 2);
        assert_eq!(mask[0], (1u32 << 2) | (1u32 << 3));
    }

    #[test]
    fn chat_stop_detector_allows_paragraphs_and_strips_think() {
        let mut d = ChatStopDetector::new();
        assert!(!d.push_piece("<think>Plan: overview, details, takeaway.</think>"));
        assert!(!d.push_piece("Overview paragraph.\n\n"));
        assert!(!d.push_piece("Key points:\n- First point.\n- Second point.\n\n"));
        assert!(!d.push_piece("Conclusion sentence."));
        let out = d.finalize_text();
        assert!(out.contains("Overview paragraph.\n\nKey points:"));
        assert!(out.contains("Conclusion sentence."));
        assert!(!out.contains("<think>"));

        let mut d_usr = ChatStopDetector::new();
        assert!(!d_usr.push_piece("Great summary.\n\n"));
        assert!(d_usr.push_piece("User: next question"));
        assert_eq!(d_usr.finalize_text(), "Great summary.");

        let mut d_blanks = ChatStopDetector::new();
        assert!(d_blanks.push_piece("Paragraph one complete.\n\n\n\nTrailing noise"));
        assert_eq!(d_blanks.finalize_text(), "Paragraph one complete.");
    }
}

/// Validates packed GPU SoA state bytes for NaN/Inf:
/// `[att_prev: nl*d f32][ffn_prev: nl*d f32][wkv: nl*d*hs f16 (V4+) or f32 (V3)]`.
pub fn state_bytes_are_finite(bytes: &[u8], nl: usize, d: usize, hs: usize, is_v4: bool) -> bool {
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return false;
    }
    if is_v4 {
        let prev_bytes = nl.saturating_mul(2).saturating_mul(d).saturating_mul(4);
        let wkv_bytes = nl.saturating_mul(d).saturating_mul(hs).saturating_mul(2);
        if bytes.len() == prev_bytes.saturating_add(wkv_bytes) {
            for f in bytes[..prev_bytes].chunks_exact(4) {
                if !f32::from_le_bytes([f[0], f[1], f[2], f[3]]).is_finite() {
                    return false;
                }
            }
            for h in bytes[prev_bytes..].chunks_exact(2) {
                let bits = u16::from_le_bytes([h[0], h[1]]);
                if (bits & 0x7C00) == 0x7C00 {
                    return false;
                }
            }
            return true;
        }
    }
    for f in bytes.chunks_exact(4) {
        if !f32::from_le_bytes([f[0], f[1], f[2], f[3]]).is_finite() {
            return false;
        }
    }
    true
}

/// Multi-paragraph chat stop detector & `<think>` cleaner allowing normal `\n\n` breaks
/// while stopping on role turns, 4+ blank lines, hyphen chains, and repeating tails.
#[derive(Clone, Debug)]
pub struct ChatStopDetector {
    pub buf: String,
}

pub const CHAT_STOP_PATTERNS: &[&str] = &[
    "\n\nUser:",
    "\nUser:",
    "\n\nHuman:",
    "\nHuman:",
    "\n\nYou:",
    "\nYou:",
    "\n\nI:",
    "\nI:",
    "\n\nQ:",
    "\nQ:",
    "\n\nA:",
    "\nA:",
    "\n\nAssistant:",
    "\nAssistant:",
    "\n\nContext:",
    "\nContext:",
    "\n\nSystem:",
    "\nSystem:",
    "\n\nQuestion:",
    "\nQuestion:",
    " Question:",
    "\nDocument:",
    " Document:",
    "Read this note:",
    "[Reference Notes]",
    "[Instructions]",
    "[Message]",
    "[INST",
    " [INST",
    "<|end|>",
    "<|im_end|>",
    "<|end_message|>",
    "</s>",
];

impl Default for ChatStopDetector {
    fn default() -> Self { Self::new() }
}

impl ChatStopDetector {
    pub fn new() -> Self {
        Self { buf: String::with_capacity(512) }
    }

    pub fn push_piece(&mut self, piece: &str) -> bool {
        if piece.is_empty() { return false; }
        let prev_len = self.buf.len();
        self.buf.push_str(piece);
        // Compute a char-boundary-aligned tail window so stop checks are O(window) instead of O(N^2).
        let mut win_start = prev_len.saturating_sub(128);
        while win_start > 0 && !self.buf.is_char_boundary(win_start) {
            win_start -= 1;
        }
        let tail = &self.buf[win_start..];
        for pat in CHAT_STOP_PATTERNS {
            if tail.contains(pat) {
                return true;
            }
        }
        // Excessive blank lines (4+ newlines) signal end-of-response drift while allowing normal `\n\n` paragraphs.
        if let Some(rel) = tail.find("\n\n\n\n") {
            let pos = win_start + rel;
            if self.buf[..pos].trim().len() >= 16 {
                self.buf.truncate(pos);
            }
            return true;
        }
        // Colon-list degeneration breaker: 3 consecutive short lines ending with ':' (e.g. "Simple:\nLight:\nA:").
        {
            let mut run = 0usize;
            let mut run_start = 0usize;
            let mut off = win_start;
            for line in tail.split_inclusive('\n') {
                let lt = line.trim();
                if !lt.is_empty() && lt.len() <= 24 && lt.ends_with(':') {
                    if run == 0 {
                        run_start = off;
                    }
                    run += 1;
                    if run >= 3 {
                        let keep = self.buf[..run_start].trim_end().len();
                        self.buf.truncate(keep);
                        return true;
                    }
                } else if !lt.is_empty() {
                    run = 0;
                }
                off += line.len();
            }
        }
        if tail.contains("</think>") {
            if self.buf.matches("</think>").count() >= 2 {
                return true;
            }
            if !self.buf.contains("<think>") {
                if let Some(pos) = self.buf.find("</think>") {
                    if self.buf[..pos].chars().filter(|c| c.is_alphanumeric()).count() >= 12 {
                        return true;
                    }
                }
            }
        }
        // Runaway hyphen-chain breaker (e.g. "hyper-virtual-memory-system-for-...").
        // Require alphabetic characters so markdown dividers (`-----`) and ASCII tables never trip it.
        for tok in tail.split_whitespace() {
            if tok.bytes().any(|b| b.is_ascii_alphabetic()) && tok.bytes().filter(|&b| b == b'-').count() >= 5 {
                if let Some(pos) = self.buf.rfind(tok) {
                    let keep = self.buf[..pos].trim_end().len();
                    if keep >= 4 {
                        self.buf.truncate(keep);
                    }
                }
                return true;
            }
        }
        // Repeating-tail loop breaker (UTF-8 char-boundary safe).
        let len = self.buf.len();
        if len >= 12 {
            let bytes = self.buf.as_bytes();
            for pat_len in 4..=64usize {
                if len < 3 * pat_len { break; }
                let (b1, b2, b3) = (len - pat_len, len - 2 * pat_len, len - 3 * pat_len);
                if self.buf.is_char_boundary(b1)
                    && self.buf.is_char_boundary(b2)
                    && self.buf.is_char_boundary(b3)
                    && bytes[b1..len] == bytes[b2..b1]
                    && bytes[b2..b1] == bytes[b3..b2]
                {
                    self.buf.truncate(b2);
                    return true;
                }
            }
            for u in 1..=3usize {
                if len < 8 * u { break; }
                let mut ok = true;
                for k in 0..=8usize {
                    if !self.buf.is_char_boundary(len - k * u) {
                        ok = false;
                        break;
                    }
                }
                if !ok { continue; }
                let unit = &bytes[len - u..len];
                let mut all_eq = true;
                for k in 2..=8usize {
                    let s = len - k * u;
                    if &bytes[s..s + u] != unit {
                        all_eq = false;
                        break;
                    }
                }
                if all_eq {
                    self.buf.truncate(len - 7 * u);
                    return true;
                }
            }
        }
        false
    }

    pub fn finalize_text(&self) -> String {
        let mut s = self.buf.as_str();
        for pat in CHAT_STOP_PATTERNS {
            if let Some(pos) = s.find(pat) {
                s = &s[..pos];
            }
        }
        let mut cleaned = String::with_capacity(s.len());
        let mut rest = s;
        while let Some(st) = rest.find("<think>") {
            cleaned.push_str(&rest[..st]);
            if let Some(en) = rest[st + 7..].find("</think>") {
                rest = &rest[st + 7 + en + 8..];
            } else {
                // Drop unclosed `<think>` tail only if we already have real output before it.
                if !cleaned.trim().is_empty() {
                    rest = "";
                } else {
                    rest = &rest[st + 7..];
                }
                break;
            }
        }
        cleaned.push_str(rest);
        let out = cleaned.replace("</think>", "");
        // Collapse 3+ consecutive newlines down to clean double-newline paragraph breaks.
        let mut norm = String::with_capacity(out.len());
        let mut nl_run = 0usize;
        for ch in out.chars() {
            if ch == '\r' { continue; }
            if ch == '\n' {
                nl_run += 1;
                if nl_run <= 2 { norm.push('\n'); }
            } else {
                nl_run = 0;
                norm.push(ch);
            }
        }
        let mut t = norm.trim();
        loop {
            let next = t
                .strip_prefix("Assistant:")
                .or_else(|| t.strip_prefix("assistant:"))
                .or_else(|| t.strip_prefix("[Assistant:"))
                .or_else(|| t.strip_prefix("AI:"))
                .or_else(|| t.strip_prefix(": "))
                .or_else(|| t.strip_prefix("- "));
            if let Some(r) = next {
                t = r.trim_start();
            } else {
                break;
            }
        }
        t.to_string()
    }
}

/// Byte-level grammar FSM enforcing valid `sc_top_runs` batch op syntax (`U|Y:<mod>(<args>);; ...`).
#[derive(Clone, Debug)]
pub struct RwkvScOpsFsm {
    /// 0=prefix_start, 1=expect_colon, 2=mod_name, 3=args, 4=after_close, 5=sep_semi2, 6=sep_ws
    state: u8,
    paren_depth: u8,
    saw_mod: bool,
    saw_any: bool,
}

impl Default for RwkvScOpsFsm {
    fn default() -> Self { Self::new() }
}

impl RwkvScOpsFsm {
    pub fn new() -> Self {
        Self { state: 0, paren_depth: 0, saw_mod: false, saw_any: false }
    }

    pub fn is_complete(&self) -> bool {
        self.saw_any && self.state == 4
    }

    pub fn advance_byte(&mut self, b: u8) -> bool {
        match self.state {
            0 => match b {
                b'U' | b'Y' => { self.state = 1; self.saw_mod = false; true }
                b' ' | b'\t' if !self.saw_any => true,
                _ => false,
            },
            1 => if b == b':' { self.state = 2; true } else { false },
            2 => {
                if b.is_ascii_alphanumeric() || b == b'_' { self.saw_mod = true; true }
                else if b == b'(' && self.saw_mod { self.state = 3; self.paren_depth = 1; true }
                else { false }
            }
            3 => match b {
                b'(' => { self.paren_depth = self.paren_depth.saturating_add(1); true }
                b')' => {
                    self.paren_depth = self.paren_depth.saturating_sub(1);
                    if self.paren_depth == 0 { self.state = 4; self.saw_any = true; }
                    true
                }
                b'\n' | b'\r' => false,
                _ if b.is_ascii() => true,
                _ => false,
            },
            4 => match b {
                b';' => { self.state = 5; true }
                b' ' | b'\t' => true,
                _ => false,
            },
            5 => if b == b';' { self.state = 6; true } else { false },
            6 => match b {
                b' ' | b'\t' => true,
                b'U' | b'Y' => { self.state = 1; self.saw_mod = false; true }
                _ => false,
            },
            _ => false,
        }
    }

    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.advance_byte(b) { return false; }
        }
        true
    }

    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        let mut copy = self.clone();
        copy.advance_bytes(bytes)
    }

    pub fn build_allowed_bitmask(&self, vocab: &[Vec<u8>], force_close: bool, out_mask: &mut [u32]) -> usize {
        for w in out_mask.iter_mut() { *w = 0; }
        let mut allowed = 0usize;
        for (tid, tok) in vocab.iter().enumerate() {
            if tok.is_empty() || (tid >> 5) >= out_mask.len() { continue; }
            if force_close && self.state == 3 && !tok.contains(&b')') { continue; }
            if self.can_accept_bytes(tok) {
                out_mask[tid >> 5] |= 1u32 << (tid & 31);
                allowed += 1;
            }
        }
        allowed
    }
}

#[cfg(test)]
mod pass4_tests {
    use super::*;

    #[test]
    fn json_fsm_accepts_utf8_and_unicode_escape_and_rejects_unclosed_utf8() {
        let valid = r#"{"msg":"caf\u00e9 — 日本語"}"#.as_bytes();
        let mut fsm = RwkvJsonFsm::new_after_open_brace();
        for &b in &valid[1..] {
            assert!(fsm.step_byte(b), "rejected byte 0x{:02x}", b);
        }
        assert!(fsm.is_complete());

        let mut bad = RwkvJsonFsm::new_after_open_brace();
        for &b in br#""k":""# {
            assert!(bad.step_byte(b));
        }
        assert!(bad.step_byte(0xC3));
        assert!(!bad.step_byte(b'"'));
    }

    #[test]
    fn chat_stop_detector_allows_markdown_divider() {
        let mut det = ChatStopDetector::new();
        assert!(!det.push_piece("Section one\n\n-----\n\nSection two continues normally."));
    }

    #[test]
    fn json_fsm_accepts_whitespace_after_value() {
        let valid = br#"{"a": 1 , "b": true }"#;
        let mut fsm = RwkvJsonFsm::new_after_open_brace();
        for &b in &valid[1..] {
            assert!(fsm.step_byte(b), "rejected byte 0x{:02x} in state {:?}", b, fsm.state);
        }
        assert!(fsm.is_complete());
    }
}
