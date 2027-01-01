//! Hyper Video Director — Stage 2: 10,000+ Character Single-Prompt Script Parser,
//! Fixed-Memory (`O(1)`) `BalTrit64` + `PZR1` 32-Way rANS + `SWAR21` Pareto RAG Vault,
//! and Fixed `<= 256`-Token Storyboard Compiler for `FastWan2.2 TI2V 5B` + `piper.exe`.
//!
//! Compact leaf module (`fan_out = 4` -> `stackc::altbt_swar`, `stackc::deep_neuro_math`,
//! `stackc::ecstatica_core`, `stackc::ptz_parallel_rans`, `cycles = 0`, zero external crates,
//! zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`).

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use stackc::altbt_swar::{baltrit64_text_signature, BalTrit64};
use stackc::deep_neuro_math::{swar21_dominates, swar21_pack_objectives};
use stackc::ecstatica_core::ParallelPool;
use stackc::ptz_parallel_rans::{decode_parallel_rans_32way, encode_parallel_rans_32way};

pub const HV_DIR_MAX_PROMPT_CHARS: usize = 16_384;
pub const HV_DIR_MAX_TOKENS_PER_BEAT: usize = 256;
pub const HV_DIR_BIBLE_MAX_TOKENS: usize = 60;
pub const HV_DIR_RAG_MAX_TOKENS: usize = 72;
pub const HV_DIR_ACTION_MAX_TOKENS: usize = 124;
pub const HV_DIR_DEFAULT_VAULT_SLOTS: usize = 512;
pub const HV_DIR_MAX_VAULT_RAW_BYTES: usize = 2 * 1024 * 1024;
const HV_DIR_VAULT_MAGIC: [u8; 4] = *b"HVDR";
const HV_DIR_CUT_COSINE_THRESH: f32 = 0.22;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RagEntryKind {
    GlobalBible,
    CharacterCard,
    LocationCard,
    ShotAnchor,
    StyleRecipe,
}

impl RagEntryKind {
    pub fn hv_dir_kind_byte(self) -> u8 {
        match self {
            Self::GlobalBible => 1,
            Self::CharacterCard => 2,
            Self::LocationCard => 3,
            Self::ShotAnchor => 4,
            Self::StyleRecipe => 5,
        }
    }

    pub fn hv_dir_kind_from_byte(b: u8) -> Self {
        match b {
            1 => Self::GlobalBible,
            2 => Self::CharacterCard,
            3 => Self::LocationCard,
            4 => Self::ShotAnchor,
            _ => Self::StyleRecipe,
        }
    }

    pub fn hv_dir_kind_tag(self) -> &'static str {
        match self {
            Self::GlobalBible => "bible",
            Self::CharacterCard => "character",
            Self::LocationCard => "location",
            Self::ShotAnchor => "anchor",
            Self::StyleRecipe => "style",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RagSlotMeta {
    pub id: String,
    pub kind: RagEntryKind,
    pub pinned: bool,
    pub last_used_tick: u64,
    pub hits: u32,
    pub quality: f32,
    pub anchor_hint: String,
}

/// Strictly bounded `O(1)` memory RAG vault:
/// - L1-resident `BalTrit64` signatures (`16 B` per slot; 512 slots = `8.0 KB`)
/// - `PZR1` 32-way parallel rANS compressed cold body slab
/// - Branchless `SWAR21` Pareto eviction (pinned Global Bible / Character cards protected)
pub struct FixedVideoRagVault {
    pub max_slots: usize,
    pub max_raw_bytes: usize,
    pub tick: u64,
    pub sigs: Vec<BalTrit64>,
    pub metas: Vec<RagSlotMeta>,
    raw_bodies: Vec<String>,
    raw_bytes_used: usize,
    pub pzr1_slab: Vec<u8>,
    pub pzr1_offsets: Vec<(usize, usize)>,
    pool: ParallelPool,
}

impl Default for FixedVideoRagVault {
    fn default() -> Self {
        Self::hv_dir_new_vault(HV_DIR_DEFAULT_VAULT_SLOTS, HV_DIR_MAX_VAULT_RAW_BYTES)
    }
}

impl FixedVideoRagVault {
    pub fn hv_dir_new_vault(max_slots: usize, max_raw_bytes: usize) -> Self {
        let cap = max_slots.max(4);
        Self {
            max_slots: cap,
            max_raw_bytes: max_raw_bytes.max(1024),
            tick: 1,
            sigs: Vec::with_capacity(cap.min(64)),
            metas: Vec::with_capacity(cap.min(64)),
            raw_bodies: Vec::with_capacity(cap.min(64)),
            raw_bytes_used: 0,
            pzr1_slab: Vec::new(),
            pzr1_offsets: Vec::with_capacity(cap.min(64)),
            pool: ParallelPool::new(Some(4)),
        }
    }

    pub fn hv_dir_vault_len(&self) -> usize {
        self.sigs.len()
    }

    pub fn hv_dir_raw_bytes(&self) -> usize {
        self.raw_bytes_used
    }

    pub fn hv_dir_l1_index_kb(&self) -> f64 {
        ((self.sigs.len() * std::mem::size_of::<BalTrit64>()) as f64) / 1024.0
    }

    pub fn hv_dir_compression_ratio(&self) -> f64 {
        if self.raw_bytes_used == 0 || self.pzr1_slab.is_empty() {
            1.0
        } else {
            (self.raw_bytes_used as f64) / (self.pzr1_slab.len() as f64)
        }
    }

    fn hv_dir_rebuild_pzr1_slab(&mut self) {
        let mut flat = Vec::with_capacity(self.raw_bytes_used);
        let mut offs = Vec::with_capacity(self.raw_bodies.len());
        for b in &self.raw_bodies {
            let st = flat.len();
            flat.extend_from_slice(b.as_bytes());
            offs.push((st, b.len()));
        }
        self.raw_bytes_used = flat.len();
        self.pzr1_offsets = offs;
        self.pzr1_slab = if flat.is_empty() {
            Vec::new()
        } else {
            encode_parallel_rans_32way(&flat, &self.pool)
        };
    }

    fn hv_dir_pick_swar21_victim(&self) -> Option<usize> {
        let max_hits = self.metas.iter().map(|m| m.hits).max().unwrap_or(1).max(1) as f64;
        let now = self.tick.max(1) as f64;
        let mut candidates: Vec<(usize, u64, f64)> = Vec::new();
        for (i, m) in self.metas.iter().enumerate() {
            if m.pinned {
                continue;
            }
            let recency = ((m.last_used_tick as f64) / now).clamp(0.0, 1.0);
            let hits_n = ((m.hits as f64) / max_hits).clamp(0.0, 1.0);
            let qual = (m.quality as f64).clamp(0.0, 1.0);
            let packed = swar21_pack_objectives(recency, hits_n, qual);
            let scalar = 0.40 * recency + 0.30 * hits_n + 0.30 * qual;
            candidates.push((i, packed, scalar));
        }
        if candidates.is_empty() {
            return None;
        }
        // Prefer evicting strictly SWAR21-dominated unpinned slots first, breaking ties by lowest scalar utility.
        let mut best_victim: Option<(usize, bool, f64)> = None;
        for (a_idx, &(_, a_pack, a_sc)) in candidates.iter().enumerate() {
            let dominated = candidates
                .iter()
                .enumerate()
                .any(|(b_idx, &(_, b_pack, _))| a_idx != b_idx && swar21_dominates(b_pack, a_pack));
            let replace = match best_victim {
                None => true,
                Some((_, prev_dom, prev_sc)) => (dominated && !prev_dom) || (dominated == prev_dom && a_sc < prev_sc),
            };
            if replace {
                best_victim = Some((candidates[a_idx].0, dominated, a_sc));
            }
        }
        best_victim.map(|v| v.0)
    }

    fn hv_dir_remove_slot(&mut self, idx: usize) {
        if idx >= self.sigs.len() {
            return;
        }
        let removed_len = self.raw_bodies[idx].len();
        self.sigs.remove(idx);
        self.metas.remove(idx);
        self.raw_bodies.remove(idx);
        self.raw_bytes_used = self.raw_bytes_used.saturating_sub(removed_len);
    }

    pub fn hv_dir_upsert_entry(
        &mut self,
        id: &str,
        kind: RagEntryKind,
        body: &str,
        pinned: bool,
        quality: f32,
        anchor_hint: &str,
    ) {
        self.tick = self.tick.saturating_add(1);
        let clipped_body = hv_dir_clip_bytes_utf8(body.trim(), (self.max_raw_bytes / 4).max(1));
        if clipped_body.is_empty() {
            return;
        }
        let sig = baltrit64_text_signature(&format!("{} {}", id, clipped_body));
        let new_len = clipped_body.len();

        if let Some(pos) = self.metas.iter().position(|m| m.id == id) {
            let old_len = self.raw_bodies[pos].len();
            self.raw_bytes_used = self.raw_bytes_used.saturating_sub(old_len).saturating_add(new_len);
            self.sigs[pos] = sig;
            self.raw_bodies[pos] = clipped_body;
            self.metas[pos].kind = kind;
            self.metas[pos].pinned = pinned || self.metas[pos].pinned;
            self.metas[pos].last_used_tick = self.tick;
            self.metas[pos].quality = quality.clamp(0.0, 1.0);
            if !anchor_hint.is_empty() {
                self.metas[pos].anchor_hint = anchor_hint.to_string();
            }
            while self.raw_bytes_used > self.max_raw_bytes {
                let Some(v) = self.hv_dir_pick_swar21_victim() else {
                    break;
                };
                self.hv_dir_remove_slot(v);
            }
            self.hv_dir_rebuild_pzr1_slab();
            return;
        }

        while self.sigs.len() >= self.max_slots || self.raw_bytes_used.saturating_add(new_len) > self.max_raw_bytes {
            let Some(v) = self.hv_dir_pick_swar21_victim() else {
                break;
            };
            self.hv_dir_remove_slot(v);
        }
        if self.sigs.len() >= self.max_slots {
            return;
        }
        self.sigs.push(sig);
        self.metas.push(RagSlotMeta {
            id: id.to_string(),
            kind,
            pinned,
            last_used_tick: self.tick,
            hits: 1,
            quality: quality.clamp(0.0, 1.0),
            anchor_hint: anchor_hint.to_string(),
        });
        self.raw_bytes_used = self.raw_bytes_used.saturating_add(new_len);
        self.raw_bodies.push(clipped_body);
        self.hv_dir_rebuild_pzr1_slab();
    }

    /// Scans all L1-resident `BalTrit64` signatures and decodes winning entries from the `PZR1` slab.
    pub fn hv_dir_query_topk(&mut self, query: &str, k: usize) -> Vec<(String, f32, String)> {
        if self.sigs.is_empty() || k == 0 {
            return Vec::new();
        }
        self.tick = self.tick.saturating_add(1);
        let qsig = baltrit64_text_signature(query);
        let mut scored: Vec<(usize, f32)> = self
            .sigs
            .iter()
            .enumerate()
            .map(|(i, s)| (i, qsig.cosine_f32(*s)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(k.min(scored.len()));

        let decoded_slab = if self.pzr1_slab.is_empty() {
            None
        } else {
            decode_parallel_rans_32way(&self.pzr1_slab, &self.pool).ok()
        };

        let mut out = Vec::with_capacity(scored.len());
        for (idx, score) in scored {
            self.metas[idx].hits = self.metas[idx].hits.saturating_add(1);
            self.metas[idx].last_used_tick = self.tick;
            let body = if let (Some(slab), Some(&(st, ln))) = (&decoded_slab, self.pzr1_offsets.get(idx)) {
                slab.get(st..st.saturating_add(ln))
                    .and_then(|slice| std::str::from_utf8(slice).ok())
                    .map(str::to_string)
                    .unwrap_or_else(|| self.raw_bodies[idx].clone())
            } else {
                self.raw_bodies[idx].clone()
            };
            out.push((self.metas[idx].id.clone(), score, body));
        }
        out
    }

    /// Saves the vault durably as `HVDR` header + slot metadata + `PZR1` 32-way rANS body slab.
    pub fn hv_dir_save_vault_pzr1(&self, path: &Path) -> Result<(), String> {
        let mut buf = Vec::with_capacity(64 + self.metas.len() * 64 + self.pzr1_slab.len());
        buf.extend_from_slice(&HV_DIR_VAULT_MAGIC);
        buf.extend_from_slice(&(self.max_slots as u32).to_le_bytes());
        buf.extend_from_slice(&(self.max_raw_bytes as u32).to_le_bytes());
        buf.extend_from_slice(&self.tick.to_le_bytes());
        buf.extend_from_slice(&(self.metas.len() as u32).to_le_bytes());
        for i in 0..self.metas.len() {
            let m = &self.metas[i];
            let s = self.sigs[i];
            let (off, len) = self.pzr1_offsets.get(i).copied().unwrap_or((0, 0));
            buf.extend_from_slice(&s.pos.to_le_bytes());
            buf.extend_from_slice(&s.neg.to_le_bytes());
            buf.push(m.kind.hv_dir_kind_byte());
            buf.push(u8::from(m.pinned));
            buf.extend_from_slice(&m.last_used_tick.to_le_bytes());
            buf.extend_from_slice(&m.hits.to_le_bytes());
            buf.extend_from_slice(&m.quality.to_le_bytes());
            buf.extend_from_slice(&(off as u32).to_le_bytes());
            buf.extend_from_slice(&(len as u32).to_le_bytes());
            hv_dir_put_str(&mut buf, &m.id);
            hv_dir_put_str(&mut buf, &m.anchor_hint);
        }
        buf.extend_from_slice(&(self.pzr1_slab.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.pzr1_slab);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        fs::write(path, buf).map_err(|e| format!("save vault failed: {}", e))
    }

    /// Loads a durable `HVDR` vault back into memory, verifying the `PZR1` slab integrity.
    pub fn hv_dir_load_vault_pzr1(path: &Path) -> Result<Self, String> {
        let b = fs::read(path).map_err(|e| format!("read vault failed: {}", e))?;
        if b.len() < 24 || b[..4] != HV_DIR_VAULT_MAGIC {
            return Err("invalid HVDR vault magic".to_string());
        }
        let mut p = 4usize;
        let max_slots = hv_dir_take_u32(&b, &mut p)? as usize;
        let max_raw_bytes = hv_dir_take_u32(&b, &mut p)? as usize;
        let tick = hv_dir_take_u64(&b, &mut p)?;
        let count = hv_dir_take_u32(&b, &mut p)? as usize;
        let max_count = max_slots.min(100_000);
        if count > max_count {
            return Err(format!("HVDR slot count {} exceeds limit {}", count, max_count));
        }
        let min_entry_bytes = 38usize; // 2*u64 + 2 + u64 + u32 + u32 + u32 + u32
        let need_bytes = count.checked_mul(min_entry_bytes).ok_or_else(|| "HVDR slot table size overflow".to_string())?;
        if p.checked_add(need_bytes).is_none_or(|end| end > b.len()) {
            return Err(format!("HVDR vault truncated for {} slots", count));
        }

        let mut sigs = Vec::with_capacity(count);
        let mut metas = Vec::with_capacity(count);
        let mut offs = Vec::with_capacity(count);
        for _ in 0..count {
            let pos = hv_dir_take_u64(&b, &mut p)?;
            let neg = hv_dir_take_u64(&b, &mut p)?;
            if p + 2 > b.len() {
                return Err("truncated HVDR slot flags".to_string());
            }
            let kind = RagEntryKind::hv_dir_kind_from_byte(b[p]);
            let pinned = b[p + 1] != 0;
            p += 2;
            let last_used_tick = hv_dir_take_u64(&b, &mut p)?;
            let hits = hv_dir_take_u32(&b, &mut p)?;
            let quality = f32::from_bits(hv_dir_take_u32(&b, &mut p)?);
            let off = hv_dir_take_u32(&b, &mut p)? as usize;
            let len = hv_dir_take_u32(&b, &mut p)? as usize;
            let id = hv_dir_take_str(&b, &mut p)?;
            let anchor_hint = hv_dir_take_str(&b, &mut p)?;
            sigs.push(BalTrit64 { pos, neg });
            metas.push(RagSlotMeta { id, kind, pinned, last_used_tick, hits, quality, anchor_hint });
            offs.push((off, len));
        }
        let slab_len = hv_dir_take_u32(&b, &mut p)? as usize;
        if p + slab_len > b.len() {
            return Err("truncated HVDR PZR1 slab".to_string());
        }
        let pzr1_slab = b[p..p + slab_len].to_vec();
        let pool = ParallelPool::new(Some(4));
        let raw_slab = if pzr1_slab.is_empty() {
            Vec::new()
        } else {
            decode_parallel_rans_32way(&pzr1_slab, &pool)?
        };
        let mut raw_bodies = Vec::with_capacity(count);
        for &(off, len) in &offs {
            let slice = raw_slab
                .get(off..off.saturating_add(len))
                .ok_or_else(|| "HVDR offset out of bounds".to_string())?;
            let s = std::str::from_utf8(slice)
                .map_err(|e| format!("HVDR UTF-8 error: {}", e))?
                .to_string();
            raw_bodies.push(s);
        }
        Ok(Self {
            max_slots: max_slots.max(4),
            max_raw_bytes: max_raw_bytes.max(1024),
            tick,
            sigs,
            metas,
            raw_bodies,
            raw_bytes_used: raw_slab.len(),
            pzr1_slab,
            pzr1_offsets: offs,
            pool,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeechCueKind {
    NarratorVo,
    OnCameraDialogue,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpeechCue {
    pub kind: SpeechCueKind,
    pub speaker_id: String,
    pub voice_key: String,
    pub raw_text: String,
    pub normalized_text: String,
    pub est_duration_s: f32,
    pub needs_lipsync: bool,
    pub length_scale: f32,
    pub noise_scale: f32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BeatChainMode {
    FreshT2V,
    ChainPrevLastFrame,
    RecallRagAnchor(String),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContinuityMode {
    #[default]
    FilmShort,
    OneTake,
    FastCuts,
}

impl ContinuityMode {
    pub fn hv_dir_continuity_next(self) -> Self {
        match self {
            Self::FilmShort => Self::OneTake,
            Self::OneTake => Self::FastCuts,
            Self::FastCuts => Self::FilmShort,
        }
    }

    pub fn hv_dir_continuity_label(self) -> &'static str {
        match self {
            Self::FilmShort => "FILM SHORT",
            Self::OneTake => "ONE-TAKE",
            Self::FastCuts => "FAST CUTS",
        }
    }

    pub fn hv_dir_continuity_cli_tag(self) -> &'static str {
        match self {
            Self::FilmShort => "film",
            Self::OneTake => "onetake",
            Self::FastCuts => "fast",
        }
    }

    pub fn hv_dir_continuity_from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "onetake" | "one-take" | "continuous" => Self::OneTake,
            "fast" | "fastcuts" | "cuts" => Self::FastCuts,
            _ => Self::FilmShort,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StoryboardBeat {
    pub index: usize,
    pub scene_id: usize,
    pub start_s: f32,
    pub duration_s: f32,
    pub wan_frames: u32,
    pub fps: u32,
    pub visual_action: String,
    pub compiled_prompt: String,
    pub token_count: usize,
    pub speech_cue: Option<SpeechCue>,
    pub chain_mode: BeatChainMode,
    pub hard_scene_cut: bool,
    pub rag_hits: Vec<String>,
    pub seed: i64,
}

#[derive(Clone, Debug)]
pub struct DirectorConfig {
    pub target_duration_s: f32,
    pub default_beat_s: f32,
    pub fps: u32,
    pub base_seed: i64,
    pub max_tokens_per_beat: usize,
    pub rag_top_k: usize,
    pub continuity_mode: ContinuityMode,
    pub look_cue: String,
    pub physics_grounding: bool,
}

impl Default for DirectorConfig {
    fn default() -> Self {
        Self {
            target_duration_s: 120.0,
            default_beat_s: 5.0,
            fps: 16,
            base_seed: 1024,
            max_tokens_per_beat: HV_DIR_MAX_TOKENS_PER_BEAT,
            rag_top_k: 2,
            continuity_mode: ContinuityMode::FilmShort,
            look_cue: String::new(),
            physics_grounding: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DirectorStoryboard {
    pub global_bible: String,
    pub beats: Vec<StoryboardBeat>,
    pub ref_images: Vec<(String, PathBuf)>,
    pub total_duration_s: f32,
    pub total_beats: usize,
    pub speaking_beats: usize,
    pub lipsync_beats: usize,
    pub max_beat_tokens: usize,
    pub vault_slots_used: usize,
    pub vault_l1_kb: f64,
    pub vault_compression_ratio: f64,
    pub summary: String,
}

/// Normalizes text for crisp, exact `piper.exe` pronunciation.
pub fn hv_dir_normalize_speech_text(raw: &str) -> String {
    let mut s = raw
        .replace('%', " percent")
        .replace('&', " and ")
        .replace("24/96", "twenty four bit ninety six kilohertz")
        .replace("RTX 4050", "R T X forty fifty")
        .replace("4K60", "four K sixty")
        .replace("4K", "four K")
        .replace("60fps", "sixty frames per second")
        .replace("60 fps", "sixty frames per second")
        .replace('*', "")
        .replace('_', " ")
        .replace(['"', '[', ']'], "");
    if s.contains("  ") {
        s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    }
    s.trim().to_string()
}

pub fn hv_dir_count_tokens(text: &str) -> usize {
    text.split_whitespace().count()
}

pub fn hv_dir_clip_tokens(text: &str, max_tokens: usize) -> String {
    if max_tokens == 0 {
        return String::new();
    }
    text.split_whitespace()
        .take(max_tokens)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Aligns frame counts to Wan2.2's strict `4k + 1` latent temporal grid, clamped to `[17, 81]`.
pub fn hv_dir_align_wan_frames(duration_s: f32, fps: u32) -> u32 {
    let f_rate = fps.max(1) as f32;
    let raw = (duration_s.max(0.5) * f_rate).round() as u32;
    let clamped = raw.clamp(17, 81);
    let k = ((clamped - 1) + 2) / 4;
    (4 * k + 1).clamp(17, 81)
}

fn hv_dir_voice_for_speaker(speaker: &str) -> String {
    let low = speaker.to_ascii_lowercase();
    if low.contains("narrator") || low == "vo" || low == "voiceover" {
        "narrator".to_string()
    } else if low.contains("char_b") || low.contains("female") || low.contains("alba") || low.contains("sarah") || low.contains("maya") {
        "speaker_b".to_string()
    } else {
        "speaker_a".to_string()
    }
}

fn hv_dir_split_speech_chunks(norm: &str, max_words: usize) -> Vec<String> {
    let words: Vec<&str> = norm.split_whitespace().collect();
    if words.is_empty() {
        return Vec::new();
    }
    words
        .chunks(max_words.max(4))
        .map(|c| c.join(" "))
        .collect()
}

fn hv_dir_emotion_prosody(speaker_tag: &str) -> (f32, f32) {
    let low = speaker_tag.to_ascii_lowercase();
    if low.contains("urgent") || low.contains("fast") || low.contains("excited") {
        (0.88, 0.80)
    } else if low.contains("calm") || low.contains("slow") || low.contains("soft") {
        (1.12, 0.55)
    } else if low.contains("dramatic") || low.contains("epic") || low.contains("tense") {
        (1.04, 0.85)
    } else {
        (1.0, 0.667)
    }
}

fn hv_dir_discover_ollama_model() -> Option<String> {
    let addr = "127.0.0.1:11434".parse().ok()?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(500)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
    stream
        .write_all(b"GET /api/tags HTTP/1.1\r\nHost: 127.0.0.1:11434\r\nConnection: close\r\n\r\n")
        .ok()?;
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
    let mut found = Vec::new();
    let mut rest = resp.as_str();
    while let Some(pos) = rest.find("\"name\":\"") {
        let after = &rest[pos + 8..];
        if let Some(end) = after.find('"') {
            found.push(after[..end].to_string());
            rest = &after[end + 1..];
        } else {
            break;
        }
    }
    for pref in ["inkling-2-mini-cpu:latest", "inkling-2-mini:iq1", "rwkv7:3b"] {
        if let Some(m) = found.iter().find(|x| x.eq_ignore_ascii_case(pref)) {
            return Some(m.clone());
        }
    }
    found.into_iter().next()
}

/// Optional Phase-0 local LLM screenwriter (`127.0.0.1:11434`, auto-discovers live Ollama model).
/// Returns `None` cleanly if Ollama is offline so deterministic storyboard expansion runs immediately.
pub fn hv_dir_expand_prompt_with_local_llm(short_prompt: &str, target_duration_s: f32) -> Option<String> {
    let model = hv_dir_discover_ollama_model()?;
    let beats = ((target_duration_s / 5.0).ceil() as usize).clamp(2, 24);
    let instruction = format!(
        "Expand this idea into a {} beat physically grounded short-film screenplay grouped into coherent multi-beat scenes separated by [SCENE] tags. Lock one consistent hero appearance, wardrobe, lighting direction, and lens in [STYLE: ...], and write 1 clear physical action per beat. Use ONLY tags [STYLE: ...], [CHAR_A: ...], [LOC_A: ...], [NARRATOR: \"...\"], [CHAR_A SPEAKS: \"...\"], [SCENE]. Idea: {}",
        beats, short_prompt.trim()
    );
    let body = format!(
        "{{\"model\":\"{}\",\"prompt\":\"{}\",\"stream\":false}}",
        hv_dir_json_esc(&model),
        hv_dir_json_esc(&instruction)
    );
    let addr = "127.0.0.1:11434".parse().ok()?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(600)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(20)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let req = format!(
        "POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1:11434\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(), body
    );
    stream.write_all(req.as_bytes()).ok()?;
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
    let key = "\"response\":\"";
    let start = resp.find(key)? + key.len();
    let tail = &resp[start..];
    let mut out = String::new();
    let mut esc = false;
    for ch in tail.chars() {
        if esc {
            match ch {
                'n' => out.push('\n'),
                'r' => {}
                't' => out.push(' '),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                other => out.push(other),
            }
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '"' {
            break;
        } else {
            out.push(ch);
        }
    }
    if out.contains('[') && out.len() >= 24 { Some(out) } else { None }
}

fn hv_dir_parse_tagged_script(input: &str) -> (String, Vec<(String, Option<String>)>, Vec<(String, PathBuf)>, Vec<(String, bool, String)>) {
    // Returns (global_bible, pinned_cards, ref_images, raw_beats(visual, force_cut, speech))
    let mut bible_parts: Vec<String> = Vec::new();
    let mut cards: Vec<(String, Option<String>)> = Vec::new();
    let mut refs: Vec<(String, PathBuf)> = Vec::new();
    let mut segs: Vec<(String, bool, String)> = Vec::new();
    let mut pos = 0usize;
    let mut pending_cut = false;
    let mut cur_visual = String::new();

    while pos < input.len() {
        let rest = &input[pos..];
        let Some(open_rel) = rest.find('[') else {
            cur_visual.push_str(rest);
            break;
        };
        let before = rest[..open_rel].trim();
        if !before.is_empty() {
            if !cur_visual.is_empty() {
                cur_visual.push(' ');
            }
            cur_visual.push_str(before);
        }
        let after_open = &rest[open_rel + 1..];
        let Some(close_rel) = after_open.find(']') else {
            cur_visual.push_str(&rest[open_rel..]);
            break;
        };
        let tag_raw = after_open[..close_rel].trim();
        pos += open_rel + 1 + close_rel + 1;

        let tag_up = tag_raw.to_ascii_uppercase();
        if tag_up == "CUT" || tag_up.starts_with("SCENE") {
            if !cur_visual.trim().is_empty() {
                segs.push((cur_visual.trim().to_string(), pending_cut, String::new()));
                cur_visual.clear();
            }
            pending_cut = true;
            if let Some((_, val)) = tag_raw.split_once(':') {
                let v = val.trim();
                if !v.is_empty() {
                    cur_visual.push_str(v);
                }
            }
            continue;
        }
        if let Some((k, v)) = tag_raw.split_once(':') {
            let ku = k.trim().to_ascii_uppercase();
            let val = v.trim().trim_matches('"').to_string();
            if ku == "STYLE" || ku == "BIBLE" {
                bible_parts.push(val);
            } else if ku == "NARRATOR" || ku == "VO" || ku.contains("SPEAKS") || ku.contains("SAYS") {
                let vis = if cur_visual.trim().is_empty() {
                    format!("cinematic shot matching: {}", hv_dir_clip_tokens(&val, 18))
                } else {
                    cur_visual.trim().to_string()
                };
                segs.push((vis, pending_cut, format!("{}::{}", k.trim(), val)));
                cur_visual.clear();
                pending_cut = false;
            } else if ku.ends_with("_REF") || ku.starts_with("REF ") {
                let id = ku.trim_end_matches("_REF").trim_start_matches("REF ").trim().to_string();
                let rp = PathBuf::from(&val);
                if rp.is_file() {
                    refs.push((id, rp));
                }
            } else if ku.starts_with("CHAR") || ku.starts_with("LOC") {
                cards.push((k.trim().to_string(), Some(val)));
            } else {
                cur_visual.push(' ');
                cur_visual.push_str(&val);
            }
        }
    }
    if !cur_visual.trim().is_empty() {
        segs.push((cur_visual.trim().to_string(), pending_cut, String::new()));
    }
    (bible_parts.join(", "), cards, refs, segs)
}

const HV_DIR_CAMERA_BEATS: [&str; 8] = [
    "wide establishing shot, slow forward dolly",
    "medium tracking shot, smooth lateral pan",
    "low-angle heroic push-in, atmospheric depth",
    "close-up detail shot, subtle rack focus",
    "sweeping orbital camera move, rich rim lighting",
    "over-the-shoulder perspective, natural parallax",
    "high-angle crane reveal, dramatic shadows",
    "lingering finale pull-back, golden hour glow",
];

const HV_DIR_ONETAKE_ARCS: [&str; 8] = [
    "wide establishing view, slow steady forward glide",
    "gliding smoothly forward into medium view, consistent lighting",
    "continuing steady tracking motion, seamless depth and parallax",
    "gently pushing closer on subject details, smooth unbroken camera",
    "lingering steady focus as action unfolds, natural motion continuity",
    "smooth slow lateral drift around the subject, coherent atmosphere",
    "gradual pull-back revealing the surrounding environment smoothly",
    "serene lingering finale pull-back, continuous golden light",
];

const HV_DIR_SCENE_ARCS: [[&str; 4]; 3] = [
    [
        "act one wide establishing scene, gentle forward push-in",
        "continuing seamlessly forward into medium view, matched lighting",
        "smoothly tracking alongside subject motion, coherent atmosphere",
        "lingering steady close framing completing the opening moment",
    ],
    [
        "act two rising action, steady medium tracking shot, matched palette",
        "gliding smoothly closer as tension builds, unbroken motion",
        "subtle slow lateral arc keeping subject centered in frame",
        "holding steady on emotional detail before the turn",
    ],
    [
        "act three dramatic reveal, smooth low-angle push-in, matched color grade",
        "continuing unbroken tracking move across the scene",
        "gentle elevated pull-back revealing the full world",
        "lingering peaceful resolution, soft warm horizon glow",
    ],
];

/// Compiles any single prompt (from 1 sentence up to 16,384 chars) into a fixed-memory,
/// `<= 256`-token multi-beat storyboard ready for `FastWan2.2 TI2V 5B` + `piper.exe` + lip-sync.
pub fn hv_dir_plan_storyboard(
    raw_prompt: &str,
    cfg: &DirectorConfig,
    vault: &mut FixedVideoRagVault,
) -> Result<DirectorStoryboard, String> {
    let trimmed = raw_prompt.trim();
    if trimmed.is_empty() {
        return Err("Prompt cannot be empty".to_string());
    }
    let bounded: String = trimmed.chars().take(HV_DIR_MAX_PROMPT_CHARS).collect();
    let (parsed_bible, cards, ref_images, mut segs) = hv_dir_parse_tagged_script(&bounded);

    let default_bible_src = if !parsed_bible.is_empty() {
        parsed_bible
    } else {
        hv_dir_clip_tokens(&bounded, 36)
    };
    let mut bible_combined = default_bible_src;
    if !cfg.look_cue.trim().is_empty() {
        bible_combined = format!("{}, {}", bible_combined, cfg.look_cue.trim());
    }
    if cfg.physics_grounding {
        bible_combined = format!("{}, consistent light direction, natural gravity and grounded contact shadows", bible_combined);
    }
    let global_bible = hv_dir_clip_tokens(&bible_combined, HV_DIR_BIBLE_MAX_TOKENS);
    vault.hv_dir_upsert_entry("global_bible", RagEntryKind::GlobalBible, &global_bible, true, 1.0, "shot_0");

    let mut known_locations: Vec<(String, String)> = Vec::new();
    for (id, body_opt) in cards {
        if let Some(body) = body_opt {
            let is_loc = id.to_ascii_uppercase().starts_with("LOC");
            let kind = if is_loc {
                RagEntryKind::LocationCard
            } else {
                RagEntryKind::CharacterCard
            };
            vault.hv_dir_upsert_entry(&id, kind, &body, true, 0.95, &id);
            if is_loc {
                known_locations.push((id, body));
            }
        }
    }

    // Split long prose paragraphs into concise sentence-based beats when no explicit dialogue tags split them.
    if segs.len() == 1 && segs[0].2.is_empty() {
        let prose = segs[0].0.clone();
        let sentences: Vec<String> = prose
            .split(['.', '!', '?'])
            .map(str::trim)
            .filter(|s| s.len() >= 10)
            .map(str::to_string)
            .collect();
        if sentences.len() > 1 {
            segs = sentences.into_iter().map(|s| (s, false, String::new())).collect();
        }
    }

    // Expand brief prompts to cover target_duration_s (e.g., 1 sentence -> 24 beats = 120 s).
    let beat_s = cfg.default_beat_s.clamp(2.0, 5.0);
    let desired_beats = ((cfg.target_duration_s.max(beat_s) / beat_s).ceil() as usize).clamp(1, 60);
    if segs.is_empty() {
        segs.push((global_bible.clone(), true, String::new()));
    }
    let has_speech_tags = segs.iter().any(|s| !s.2.is_empty());
    if !has_speech_tags && segs.len() < desired_beats {
        let base_items: Vec<String> = segs.iter().map(|s| s.0.clone()).collect();
        let mut expanded = Vec::with_capacity(desired_beats);
        for i in 0..desired_beats {
            let src = &base_items[i % base_items.len()];
            let (cam, cut) = match cfg.continuity_mode {
                ContinuityMode::OneTake => (HV_DIR_ONETAKE_ARCS[i % HV_DIR_ONETAKE_ARCS.len()], i == 0),
                ContinuityMode::FilmShort => {
                    let scene_idx = i / 4;
                    let in_scene = i % 4;
                    (HV_DIR_SCENE_ARCS[scene_idx % HV_DIR_SCENE_ARCS.len()][in_scene], in_scene == 0)
                }
                ContinuityMode::FastCuts => (HV_DIR_CAMERA_BEATS[i % HV_DIR_CAMERA_BEATS.len()], i == 0 || i % 4 == 0),
            };
            expanded.push((format!("{}, {}", hv_dir_clip_tokens(src, 48), cam), cut, String::new()));
        }
        segs = expanded;
    }

    let max_tok = cfg.max_tokens_per_beat.clamp(64, HV_DIR_MAX_TOKENS_PER_BEAT);
    let mut beats: Vec<StoryboardBeat> = Vec::new();
    let mut cursor_s = 0.0f32;
    let mut cur_scene_id = 0usize;
    let mut prev_vis_sig: Option<BalTrit64> = None;
    let mut speaking_beats = 0usize;
    let mut lipsync_beats = 0usize;
    let mut max_seen_tokens = 0usize;

    for (vis_raw, explicit_cut, speech_raw) in segs {
        let sub_cues: Vec<Option<SpeechCue>> = if speech_raw.is_empty() {
            vec![None]
        } else if let Some((speaker_raw, line_raw)) = speech_raw.split_once("::") {
            let speaker_up = speaker_raw.to_ascii_uppercase();
            let is_narr = speaker_up.contains("NARRATOR") || speaker_up == "VO";
            let (length_scale, noise_scale) = hv_dir_emotion_prosody(speaker_raw);
            let speaker_id = speaker_raw
                .split('(')
                .next()
                .unwrap_or(speaker_raw)
                .replace("SPEAKS", "")
                .replace("SAYS", "")
                .trim()
                .to_string();
            let voice_key = hv_dir_voice_for_speaker(&speaker_id);
            let norm = hv_dir_normalize_speech_text(line_raw);
            let chunks = hv_dir_split_speech_chunks(&norm, 10);
            if chunks.is_empty() {
                vec![None]
            } else {
                chunks
                    .into_iter()
                    .map(|chunk| {
                        let wc = chunk.split_whitespace().count() as f32;
                        let est = (wc / 2.42 * length_scale + 0.45).clamp(1.2, 5.0);
                        Some(SpeechCue {
                            kind: if is_narr { SpeechCueKind::NarratorVo } else { SpeechCueKind::OnCameraDialogue },
                            speaker_id: if speaker_id.is_empty() { "NARRATOR".to_string() } else { speaker_id.clone() },
                            voice_key: voice_key.clone(),
                            raw_text: line_raw.to_string(),
                            normalized_text: chunk,
                            est_duration_s: est,
                            needs_lipsync: !is_narr,
                            length_scale,
                            noise_scale,
                        })
                    })
                    .collect()
            }
        } else {
            vec![None]
        };

        for (sub_i, cue_opt) in sub_cues.into_iter().enumerate() {
            let idx = beats.len();
            let dur_s = match cue_opt {
                Some(ref c) => c.est_duration_s.max(beat_s.min(3.0)).min(5.0),
                None => beat_s,
            };
            let wan_frames = hv_dir_align_wan_frames(dur_s, cfg.fps);
            let act_clip = hv_dir_clip_tokens(&vis_raw, HV_DIR_ACTION_MAX_TOKENS);
            let hits = vault.hv_dir_query_topk(&act_clip, cfg.rag_top_k);
            let rag_ids: Vec<String> = hits.iter().map(|h| h.0.clone()).collect();
            let rag_text = hv_dir_clip_tokens(
                &hits
                    .iter()
                    .filter(|h| h.0 != "global_bible")
                    .map(|h| h.2.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                HV_DIR_RAG_MAX_TOKENS,
            );
            let raw_compiled = if rag_text.is_empty() {
                format!("{}. {}", global_bible, act_clip)
            } else {
                format!("{}. {}. {}", global_bible, rag_text, act_clip)
            };
            let compiled_prompt = hv_dir_clip_tokens(&raw_compiled, max_tok);
            let token_count = hv_dir_count_tokens(&compiled_prompt);
            max_seen_tokens = max_seen_tokens.max(token_count);

            let vis_sig = baltrit64_text_signature(&act_clip);
            let low_overlap = prev_vis_sig
                .map(|p| p.cosine_f32(vis_sig) < HV_DIR_CUT_COSINE_THRESH)
                .unwrap_or(true);
            let matched_loc = known_locations.iter().find(|(id, _)| rag_ids.iter().any(|r| r == id));
            let (hard_scene_cut, chain_mode) = match cfg.continuity_mode {
                ContinuityMode::OneTake => {
                    let hc = idx == 0;
                    let cm = if idx == 0 { BeatChainMode::FreshT2V } else { BeatChainMode::ChainPrevLastFrame };
                    (hc, cm)
                }
                ContinuityMode::FilmShort => {
                    let hc = idx == 0 || (explicit_cut && sub_i == 0);
                    let cm = if idx == 0 {
                        BeatChainMode::FreshT2V
                    } else if hc {
                        cur_scene_id += 1;
                        if let Some((loc_id, _)) = matched_loc {
                            BeatChainMode::RecallRagAnchor(loc_id.clone())
                        } else {
                            BeatChainMode::RecallRagAnchor("scene_0".to_string())
                        }
                    } else {
                        BeatChainMode::ChainPrevLastFrame
                    };
                    (hc, cm)
                }
                ContinuityMode::FastCuts => {
                    let hc = idx == 0 || (explicit_cut && sub_i == 0) || low_overlap;
                    if hc && idx > 0 {
                        cur_scene_id += 1;
                    }
                    let cm = if idx == 0 || (explicit_cut && sub_i == 0) {
                        if let Some((loc_id, _)) = matched_loc {
                            if idx > 0 { BeatChainMode::RecallRagAnchor(loc_id.clone()) } else { BeatChainMode::FreshT2V }
                        } else {
                            BeatChainMode::FreshT2V
                        }
                    } else if hc {
                        BeatChainMode::FreshT2V
                    } else {
                        BeatChainMode::ChainPrevLastFrame
                    };
                    (hc, cm)
                }
            };

            if let Some(ref c) = cue_opt {
                speaking_beats += 1;
                if c.needs_lipsync {
                    lipsync_beats += 1;
                }
            }

            // Record compact anchor entry in vault (unpinned -> SWAR21 Pareto evicted under O(1) cap).
            let anchor_id = format!("shot_{}", idx);
            vault.hv_dir_upsert_entry(
                &anchor_id,
                RagEntryKind::ShotAnchor,
                &hv_dir_clip_tokens(&act_clip, 24),
                false,
                if cue_opt.is_some() { 0.85 } else { 0.65 },
                &anchor_id,
            );

            beats.push(StoryboardBeat {
                index: idx,
                scene_id: cur_scene_id,
                start_s: cursor_s,
                duration_s: dur_s,
                wan_frames,
                fps: cfg.fps,
                visual_action: act_clip,
                compiled_prompt,
                token_count,
                speech_cue: cue_opt,
                chain_mode,
                hard_scene_cut,
                rag_hits: rag_ids,
                seed: cfg.base_seed + idx as i64,
            });
            cursor_s += dur_s;
            prev_vis_sig = Some(vis_sig);
        }
    }

    let total_beats = beats.len();
    let vault_l1_kb = vault.hv_dir_l1_index_kb();
    let vault_compression_ratio = vault.hv_dir_compression_ratio();
    let summary = format!(
        "{} beats | {:.1}s | speech={} (lipsync={}) | max_tok={}/{} | vault={}/{} ({:.2} KB L1, {:.2}x PZR1)",
        total_beats,
        cursor_s,
        speaking_beats,
        lipsync_beats,
        max_seen_tokens,
        max_tok,
        vault.hv_dir_vault_len(),
        vault.max_slots,
        vault_l1_kb,
        vault_compression_ratio
    );

    Ok(DirectorStoryboard {
        global_bible,
        beats,
        ref_images,
        total_duration_s: cursor_s,
        total_beats,
        speaking_beats,
        lipsync_beats,
        max_beat_tokens: max_seen_tokens,
        vault_slots_used: vault.hv_dir_vault_len(),
        vault_l1_kb,
        vault_compression_ratio,
        summary,
    })
}

/// Exports a compiled `DirectorStoryboard` to clean JSON without external crates.
pub fn hv_dir_export_storyboard_json(sb: &DirectorStoryboard, path: &Path) -> Result<(), String> {
    let mut j = String::with_capacity(sb.beats.len() * 384 + 256);
    j.push_str("{\n");
    j.push_str(&format!("  \"global_bible\": \"{}\",\n", hv_dir_json_esc(&sb.global_bible)));
    j.push_str(&format!("  \"total_duration_s\": {:.2},\n", sb.total_duration_s));
    j.push_str(&format!("  \"total_beats\": {},\n", sb.total_beats));
    j.push_str(&format!("  \"speaking_beats\": {},\n", sb.speaking_beats));
    j.push_str(&format!("  \"lipsync_beats\": {},\n", sb.lipsync_beats));
    j.push_str(&format!("  \"max_beat_tokens\": {},\n", sb.max_beat_tokens));
    j.push_str(&format!("  \"vault_slots_used\": {},\n", sb.vault_slots_used));
    j.push_str(&format!("  \"vault_l1_kb\": {:.3},\n", sb.vault_l1_kb));
    j.push_str(&format!("  \"vault_compression_ratio\": {:.3},\n", sb.vault_compression_ratio));
    j.push_str("  \"beats\": [\n");
    for (i, b) in sb.beats.iter().enumerate() {
        let chain_s = match &b.chain_mode {
            BeatChainMode::FreshT2V => "fresh_t2v".to_string(),
            BeatChainMode::ChainPrevLastFrame => "chain_prev".to_string(),
            BeatChainMode::RecallRagAnchor(id) => format!("recall:{}", id),
        };
        j.push_str("    {\n");
        j.push_str(&format!("      \"index\": {}, \"scene_id\": {}, \"start_s\": {:.2}, \"duration_s\": {:.2}, \"wan_frames\": {}, \"fps\": {},\n", b.index, b.scene_id, b.start_s, b.duration_s, b.wan_frames, b.fps));
        j.push_str(&format!("      \"token_count\": {}, \"chain_mode\": \"{}\", \"hard_scene_cut\": {}, \"seed\": {},\n", b.token_count, hv_dir_json_esc(&chain_s), b.hard_scene_cut, b.seed));
        j.push_str(&format!("      \"compiled_prompt\": \"{}\"", hv_dir_json_esc(&b.compiled_prompt)));
        if let Some(ref c) = b.speech_cue {
            j.push_str(&format!(
                ",\n      \"speech\": {{\"speaker\": \"{}\", \"voice\": \"{}\", \"lipsync\": {}, \"text\": \"{}\"}}",
                hv_dir_json_esc(&c.speaker_id),
                hv_dir_json_esc(&c.voice_key),
                c.needs_lipsync,
                hv_dir_json_esc(&c.normalized_text)
            ));
        }
        j.push_str(if i + 1 < sb.beats.len() { "\n    },\n" } else { "\n    }\n" });
    }
    j.push_str("  ]\n}\n");
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(path, j).map_err(|e| format!("export storyboard json failed: {}", e))
}

fn hv_dir_clip_bytes_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

fn hv_dir_json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

fn hv_dir_put_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn hv_dir_take_u32(b: &[u8], p: &mut usize) -> Result<u32, String> {
    let s = b.get(*p..*p + 4).ok_or_else(|| "truncated u32".to_string())?;
    *p += 4;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn hv_dir_take_u64(b: &[u8], p: &mut usize) -> Result<u64, String> {
    let s = b.get(*p..*p + 8).ok_or_else(|| "truncated u64".to_string())?;
    *p += 8;
    Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn hv_dir_take_str(b: &[u8], p: &mut usize) -> Result<String, String> {
    let len = hv_dir_take_u32(b, p)? as usize;
    let s = b.get(*p..*p + len).ok_or_else(|| "truncated string".to_string())?;
    *p += len;
    std::str::from_utf8(s).map(str::to_string).map_err(|e| format!("bad utf8: {}", e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hv_dir_ingests_10000_char_prompt_with_fixed_256_token_window() {
        let mut script = String::from(
            "[STYLE: cyberpunk noir cinema, 35mm anamorphic lens, rainy neon reflections, moody contrast]\
             [CHAR_A: detective wearing dark trenchcoat and glowing amber visor]\
             [CHAR_B: female scientist in silver jacket holding holographic tablet]\
             [LOC_MARKET: crowded rain-soaked night market beneath elevated trains]",
        );
        for i in 0..28 {
            script.push_str(&format!(
                "[CUT] Shot {} at LOC_MARKET with wide neon billboards, puddles, drifting steam, and intricate architectural reflections across wet glass storefronts. ",
                i + 1
            ));
            if i % 3 == 0 {
                script.push_str("[CHAR_A SPEAKS: \"We have only two minutes before the RTX 4050 signal lock drops to zero percent.\"] ");
            } else if i % 3 == 1 {
                script.push_str("[NARRATOR: \"Across the rain-drenched skyline, every voice stays 100% locked to the frame at 60fps.\"] ");
            } else {
                script.push_str("[CHAR_B SPEAKS: \"Confirmed. Routing 24/96 audio telemetry through the fixed memory vault now.\"] ");
            }
        }
        assert!(script.chars().count() >= 4_500);
        // Pad with prose to exceed 10,000 characters
        while script.chars().count() < 10_200 {
            script.push_str("Atmospheric rain droplets catch cyan and magenta signage while distant hover traffic glides silently above the glass towers. ");
        }
        assert!(script.chars().count() >= 10_000);

        let mut vault = FixedVideoRagVault::hv_dir_new_vault(32, 64 * 1024);
        let cfg = DirectorConfig::default();
        let sb = hv_dir_plan_storyboard(&script, &cfg, &mut vault).expect("storyboard compiles");

        assert!(sb.total_beats >= 20);
        assert!(sb.speaking_beats >= 15);
        assert!(sb.lipsync_beats >= 8);
        assert!(sb.max_beat_tokens <= HV_DIR_MAX_TOKENS_PER_BEAT);
        assert!(sb.vault_slots_used <= 32);
        assert!(sb.vault_l1_kb <= 1.0);
        assert!(sb.beats.iter().all(|b| (b.wan_frames - 1) % 4 == 0 && b.wan_frames >= 17 && b.wan_frames <= 81));
    }

    #[test]
    fn hv_dir_single_sentence_expands_to_full_2_minute_storyboard() {
        let mut vault = FixedVideoRagVault::default();
        let cfg = DirectorConfig {
            target_duration_s: 120.0,
            default_beat_s: 5.0,
            ..Default::default()
        };
        let sb = hv_dir_plan_storyboard("A lone traveler walks through an ancient sunlit cedar forest in mist", &cfg, &mut vault)
            .expect("expand 2-min storyboard");
        assert_eq!(sb.total_beats, 24);
        assert!((sb.total_duration_s - 120.0).abs() < 0.01);
        assert!(sb.max_beat_tokens <= HV_DIR_MAX_TOKENS_PER_BEAT);
    }

    #[test]
    fn hv_dir_fixed_vault_enforces_o1_memory_with_swar21_eviction_and_pzr1_roundtrip() {
        let mut vault = FixedVideoRagVault::hv_dir_new_vault(8, 8192);
        vault.hv_dir_upsert_entry("bible", RagEntryKind::GlobalBible, "pinned cyberpunk noir look", true, 1.0, "shot_0");
        vault.hv_dir_upsert_entry("hero", RagEntryKind::CharacterCard, "pinned hero red coat visor", true, 1.0, "hero");
        for i in 0..20 {
            vault.hv_dir_upsert_entry(
                &format!("tmp_{}", i),
                RagEntryKind::ShotAnchor,
                &format!("temporary alley shot number {} with neon rain reflections and puddles", i),
                false,
                (i as f32) / 20.0,
                &format!("s_{}", i),
            );
        }
        assert_eq!(vault.hv_dir_vault_len(), 8);
        assert!(vault.metas.iter().any(|m| m.id == "bible" && m.pinned));
        assert!(vault.metas.iter().any(|m| m.id == "hero" && m.pinned));

        let hits = vault.hv_dir_query_topk("hero red coat", 2);
        assert!(!hits.is_empty());

        let tmp_file = std::env::temp_dir().join("hv_dir_vault_test.hvdr");
        vault.hv_dir_save_vault_pzr1(&tmp_file).expect("save vault");
        let loaded = FixedVideoRagVault::hv_dir_load_vault_pzr1(&tmp_file).expect("load vault");
        assert_eq!(loaded.hv_dir_vault_len(), 8);
        assert!(loaded.hv_dir_compression_ratio() > 0.5);
        let _ = fs::remove_file(&tmp_file);
    }

    #[test]
    fn hv_dir_speech_normalizer_and_wan_frame_alignment() {
        let norm = hv_dir_normalize_speech_text("Running [RTX 4050] at 100% in 4K60 & 24/96 audio!");
        assert!(norm.contains("R T X forty fifty"));
        assert!(norm.contains("percent"));
        assert!(norm.contains("four K sixty"));
        assert!(norm.contains("twenty four bit ninety six kilohertz"));
        assert!(!norm.contains('[') && !norm.contains('%'));

        for dur in [0.5f32, 1.0, 2.0, 3.0, 4.0, 5.0, 9.0] {
            let f = hv_dir_align_wan_frames(dur, 16);
            assert!(f >= 17 && f <= 81);
            assert_eq!((f - 1) % 4, 0, "dur={} -> frames={}", dur, f);
        }
    }

    #[test]
    fn hv_dir_continuity_modes_build_onetake_and_filmshort_scenes() {
        let mut v1 = FixedVideoRagVault::default();
        let cfg_one = DirectorConfig {
            target_duration_s: 60.0,
            default_beat_s: 5.0,
            continuity_mode: ContinuityMode::OneTake,
            ..Default::default()
        };
        let sb_one = hv_dir_plan_storyboard("A traveler walks across a misty valley", &cfg_one, &mut v1)
            .expect("one-take storyboard");
        assert_eq!(sb_one.total_beats, 12);
        assert_eq!(sb_one.beats[0].chain_mode, BeatChainMode::FreshT2V);
        for b in &sb_one.beats[1..] {
            assert_eq!(b.chain_mode, BeatChainMode::ChainPrevLastFrame);
            assert!(!b.hard_scene_cut);
            assert_eq!(b.scene_id, 0);
        }

        let mut v2 = FixedVideoRagVault::default();
        let cfg_film = DirectorConfig {
            target_duration_s: 60.0,
            default_beat_s: 5.0,
            continuity_mode: ContinuityMode::FilmShort,
            ..Default::default()
        };
        let sb_film = hv_dir_plan_storyboard("A traveler walks across a misty valley", &cfg_film, &mut v2)
            .expect("film-short storyboard");
        assert_eq!(sb_film.total_beats, 12);
        assert_eq!(sb_film.beats[0].scene_id, 0);
        assert_eq!(sb_film.beats[4].scene_id, 1);
        assert_eq!(sb_film.beats[8].scene_id, 2);
        for idx in [1usize, 2, 3, 5, 6, 7, 9, 10, 11] {
            assert_eq!(sb_film.beats[idx].chain_mode, BeatChainMode::ChainPrevLastFrame);
            assert!(!sb_film.beats[idx].hard_scene_cut);
        }
        for idx in [4usize, 8] {
            assert!(matches!(sb_film.beats[idx].chain_mode, BeatChainMode::RecallRagAnchor(_)));
            assert!(sb_film.beats[idx].hard_scene_cut);
        }
    }
}
