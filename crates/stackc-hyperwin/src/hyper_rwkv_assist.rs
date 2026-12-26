//! HyperRWKV — 4-Way 256 MiB (1,024 MiB / 1.00 GiB) Shared-Latent Assistant Bot, 1 GiB Extended Memory,
//! 5-Stage Readiness Judge (`S0: SEED` -> `S4: IN ACTION`), and Dual-Model Live TPS Telemetry.
//!
//! Pure Rust `std` + `stackc` + `stackc-lm`. Zero external crates, zero `.unwrap()` outside tests.
//! All files live isolated under `%LOCALAPPDATA%\HyperWinRWKV\target\deep_lm_vault\`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use stackc::altbt_swar::{part1by1_64, BalTrit64};
use stackc::deep_io::{
    backup_sibling_path, now_secs, splitmix64, write_atomic_str, write_durable_with_backup,
};
use stackc::ecstatica_engine::{simd_axpy_f32, simd_dot_f32, simd_lerp_inplace_f32};
use stackc::hyperfocal::hf_asinh_fast_f32;
use stackc::ptz_codecs::{
    ptz_crans_decode, ptz_crans_encode, ptz_lz2_decode, ptz_lz2_encode, ptz_o1rans_decode,
    ptz_o1rans_encode,
};
use stackc_lm::deep_aisat_encoder::{aisat_encode_knowledge_packet, AISAT_STATE_DIM};
use stackc_lm::deep_lm4_256m::{
    base_slot_weights, encode_text_features, rwkv7_delta_state_step, LM_OUT_CLASSES, LM_STATE_DIM,
};
use stackc_lm::deep_neural_core::{fuse_cross_tier_consensus, slerp_4d_glome_slice};

use crate::hyper_rwkv_memory::{list_chats, load_chat, rwkv_vault_dir};

// =============================================================================
// 1. Exact 4-Way 256.00 MiB (1,024.00 MiB / 1.00 GiB) Geometry & 1.00 GiB Memory Cap
// =============================================================================

pub const ASSIST_WAYS: usize = 4;
pub const ASSIST_HEADS_PER_WAY: usize = 16;
pub const ASSIST_SLOTS_PER_HEAD: usize = 16_384;
pub const ASSIST_SLOT_DIM: usize = 256;
/// `16 * 16384 * 256 * 4 = 268,435,456` bytes (256.00 MiB) per way.
pub const ASSIST_WAY_BYTES: usize =
    ASSIST_HEADS_PER_WAY * ASSIST_SLOTS_PER_HEAD * ASSIST_SLOT_DIM * std::mem::size_of::<f32>();
/// `4 * 256.00 MiB = 1,073,741,824` bytes (1,024.00 MiB = 1.00 GiB) total virtual parameter capacity.
pub const ASSIST_TOTAL_BYTES: usize = ASSIST_WAYS * ASSIST_WAY_BYTES;
pub const ASSIST_STATE_DIM: usize = LM_STATE_DIM; // 64
pub const ASSIST_OUT_CLASSES: usize = LM_OUT_CLASSES; // 16
pub const ASSIST_MAX_HOT_SLOTS: usize = 4096;

/// Strict 1.00 GiB Extended Memory cap for the Assistant Bot.
pub const HYPER_RWKV_ASSIST_MEM_CAP_BYTES: u64 = 1024 * 1024 * 1024;

const ABOT_MAGIC: &[u8; 8] = b"ABOT4X25";
const ABOT_REL: &str = "target/deep_lm_vault/assist_bot_4x256m.bin";
const AEM_MAGIC: &[u8; 8] = b"AEM10001";
const AEM_REL: &str = "target/deep_lm_vault/assist_bot_memory.bin";
const TPS_REL: &str = "target/deep_lm_vault/rwkv_chat_tps.txt";

#[inline]
fn fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn slot_key(head: usize, slot: usize) -> u32 {
    ((head as u32) << 16) | (slot as u32 & 0xFFFF)
}

#[inline]
fn route_head_slot(head: usize, x: &[f32; ASSIST_STATE_DIM], h: &[f32; ASSIST_STATE_DIM]) -> usize {
    let b0 = (head * 4) % ASSIST_STATE_DIM;
    let b1 = (b0 + 17) % ASSIST_STATE_DIM;
    let b2 = (b0 + 29) % ASSIST_STATE_DIM;
    let b3 = (b0 + 43) % ASSIST_STATE_DIM;
    let u = x[b0] * 1.15 + h[b1] * 0.85 + x[b3] * 0.45;
    let v = x[b2] * 1.15 + h[b0] * 0.85 - h[b3] * 0.45;
    let focus = 1.45_f32;
    let inv_scale = 1.0 / hf_asinh_fast_f32(3.5 * focus).max(1e-5);
    let u01 = (0.5 + 0.5 * (hf_asinh_fast_f32(u * focus) * inv_scale)).clamp(0.0, 0.99999);
    let v01 = (0.5 + 0.5 * (hf_asinh_fast_f32(v * focus) * inv_scale)).clamp(0.0, 0.99999);
    let gx = (u01 * 128.0) as u64;
    let gy = (v01 * 128.0) as u64;
    ((part1by1_64(gx) | (part1by1_64(gy) << 1)) as usize) % ASSIST_SLOTS_PER_HEAD
}

fn normalize_s3_64(v: &mut [f32; ASSIST_STATE_DIM]) {
    for k in 0..16usize {
        let o = k * 4;
        let sq = v[o] * v[o] + v[o + 1] * v[o + 1] + v[o + 2] * v[o + 2] + v[o + 3] * v[o + 3];
        if sq > 1e-12 {
            let r = sq.sqrt();
            let target = hf_asinh_fast_f32(r).min(1.0);
            let s = target / r;
            for j in 0..4usize {
                v[o + j] *= s;
            }
        }
    }
}

fn softmax_ce(logits: &[f32; ASSIST_OUT_CLASSES], target: usize) -> ([f32; ASSIST_OUT_CLASSES], f32) {
    let mut probs = [0.0_f32; ASSIST_OUT_CLASSES];
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for (p, &l) in probs.iter_mut().zip(logits.iter()) {
        let e = (l - mx).clamp(-20.0, 20.0).exp();
        *p = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-8);
    for p in &mut probs {
        *p *= inv;
    }
    let loss = -(probs[target % ASSIST_OUT_CLASSES].max(1e-6)).ln();
    (probs, loss)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum AssistWayRole {
    ChatIntent = 0,
    LatentSteer = 1,
    MemCurator = 2,
    ContLearnJudge = 3,
}

impl AssistWayRole {
    pub const ALL: [AssistWayRole; 4] = [
        Self::ChatIntent,
        Self::LatentSteer,
        Self::MemCurator,
        Self::ContLearnJudge,
    ];

    pub fn seed_base(self) -> u64 {
        match self {
            Self::ChatIntent => 0xAB07_0001_4348_4154,
            Self::LatentSteer => 0xAB07_0002_4C41_544E,
            Self::MemCurator => 0xAB07_0003_4D45_4D43,
            Self::ContLearnJudge => 0xAB07_0004_4A55_4447,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum AssistBotStage {
    Seed = 0,
    Warmup = 1,
    LatentAlign = 2,
    ShadowVerify = 3,
    InAction = 4,
}

impl Default for AssistBotStage {
    fn default() -> Self {
        Self::Seed
    }
}

impl AssistBotStage {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Warmup,
            2 => Self::LatentAlign,
            3 => Self::ShadowVerify,
            4 => Self::InAction,
            _ => Self::Seed,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Seed => "S0: SEED",
            Self::Warmup => "S1: WARMUP",
            Self::LatentAlign => "S2: LATENT",
            Self::ShadowVerify => "S3: SHADOW",
            Self::InAction => "S4: IN ACTION",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Seed => "S0:SEED",
            Self::Warmup => "S1:WARM",
            Self::LatentAlign => "S2:LAT",
            Self::ShadowVerify => "S3:SHAD",
            Self::InAction => "S4:ACTION",
        }
    }

    pub fn is_ready(self) -> bool {
        self == Self::InAction
    }
}

pub fn assist_bot_path(root: &Path) -> PathBuf {
    root.join(ABOT_REL)
}

pub fn assist_memory_path(root: &Path) -> PathBuf {
    root.join(AEM_REL)
}

pub fn dual_tps_path(root: &Path) -> PathBuf {
    root.join(TPS_REL)
}

// =============================================================================
// 2. Dual-Model Live TPS Telemetry (Refreshed Every 2s in Chat UI)
// =============================================================================

#[derive(Clone, Debug, Default)]
pub struct DualTpsSnapshot {
    pub rwkv_last_tps: f64,
    pub rwkv_ema_tps: f64,
    pub rwkv_avg_tps: f64,
    pub rwkv_tokens: u64,
    pub rwkv_secs: f64,
    pub rwkv_samples: u64,
    pub rwkv_ts: u64,
    pub bot_last_tps: f64,
    pub bot_ema_tps: f64,
    pub bot_avg_tps: f64,
    pub bot_tokens: u64,
    pub bot_secs: f64,
    pub bot_samples: u64,
    pub bot_ts: u64,
}

static TPS_MEM: OnceLock<Mutex<Option<(PathBuf, DualTpsSnapshot)>>> = OnceLock::new();

fn tps_store() -> &'static Mutex<Option<(PathBuf, DualTpsSnapshot)>> {
    TPS_MEM.get_or_init(|| Mutex::new(None))
}

fn parse_tps_text(txt: &str) -> DualTpsSnapshot {
    let mut s = DualTpsSnapshot::default();
    for line in txt.lines() {
        let Some((k, v)) = line.split_once('=') else { continue; };
        let vt = v.trim();
        match k.trim() {
            "rwkv_last" => s.rwkv_last_tps = vt.parse().unwrap_or(0.0),
            "rwkv_ema" => s.rwkv_ema_tps = vt.parse().unwrap_or(0.0),
            "rwkv_avg" => s.rwkv_avg_tps = vt.parse().unwrap_or(0.0),
            "rwkv_tokens" => s.rwkv_tokens = vt.parse().unwrap_or(0),
            "rwkv_secs" => s.rwkv_secs = vt.parse().unwrap_or(0.0),
            "rwkv_samples" => s.rwkv_samples = vt.parse().unwrap_or(0),
            "rwkv_ts" => s.rwkv_ts = vt.parse().unwrap_or(0),
            "bot_last" => s.bot_last_tps = vt.parse().unwrap_or(0.0),
            "bot_ema" => s.bot_ema_tps = vt.parse().unwrap_or(0.0),
            "bot_avg" => s.bot_avg_tps = vt.parse().unwrap_or(0.0),
            "bot_tokens" => s.bot_tokens = vt.parse().unwrap_or(0),
            "bot_secs" => s.bot_secs = vt.parse().unwrap_or(0.0),
            "bot_samples" => s.bot_samples = vt.parse().unwrap_or(0),
            "bot_ts" => s.bot_ts = vt.parse().unwrap_or(0),
            _ => {}
        }
    }
    s
}

fn save_dual_tps_disk(root: &Path, s: &DualTpsSnapshot) {
    let p = dual_tps_path(root);
    if let Some(parent) = p.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let body = format!(
        "rwkv_last={:.3}\nrwkv_ema={:.3}\nrwkv_avg={:.3}\nrwkv_tokens={}\nrwkv_secs={:.6}\nrwkv_samples={}\nrwkv_ts={}\n\
         bot_last={:.3}\nbot_ema={:.3}\nbot_avg={:.3}\nbot_tokens={}\nbot_secs={:.6}\nbot_samples={}\nbot_ts={}\n",
        s.rwkv_last_tps, s.rwkv_ema_tps, s.rwkv_avg_tps, s.rwkv_tokens, s.rwkv_secs, s.rwkv_samples, s.rwkv_ts,
        s.bot_last_tps, s.bot_ema_tps, s.bot_avg_tps, s.bot_tokens, s.bot_secs, s.bot_samples, s.bot_ts
    );
    let _ = write_atomic_str(&p, &body);
}

pub fn load_dual_tps(root: &Path) -> DualTpsSnapshot {
    let disk = fs::read_to_string(dual_tps_path(root))
        .ok()
        .map(|t| parse_tps_text(&t));
    if let Ok(mut g) = tps_store().lock() {
        if let Some((ref cr, ref cached)) = *g {
            if cr == root {
                if let Some(d) = disk {
                    // Prefer whichever has more samples across CLI/GUI processes.
                    if d.rwkv_samples + d.bot_samples >= cached.rwkv_samples + cached.bot_samples {
                        *g = Some((root.to_path_buf(), d.clone()));
                        return d;
                    }
                }
                return cached.clone();
            }
        }
        let chosen = disk.unwrap_or_default();
        *g = Some((root.to_path_buf(), chosen.clone()));
        return chosen;
    }
    disk.unwrap_or_default()
}

pub fn record_rwkv_tps(root: &Path, tokens: u64, duration_secs: f64) {
    if tokens == 0 || !duration_secs.is_finite() || duration_secs <= 1e-6 {
        return;
    }
    let inst = (tokens as f64) / duration_secs;
    if !inst.is_finite() || inst <= 0.0 {
        return;
    }
    let mut snap = load_dual_tps(root);
    snap.rwkv_tokens = snap.rwkv_tokens.saturating_add(tokens);
    snap.rwkv_secs += duration_secs;
    snap.rwkv_samples = snap.rwkv_samples.saturating_add(1);
    snap.rwkv_last_tps = inst;
    snap.rwkv_avg_tps = (snap.rwkv_tokens as f64) / snap.rwkv_secs.max(1e-6);
    snap.rwkv_ema_tps = if snap.rwkv_samples == 1 || snap.rwkv_ema_tps <= 0.0 {
        inst
    } else {
        0.70 * snap.rwkv_ema_tps + 0.30 * inst
    };
    snap.rwkv_ts = now_secs();
    save_dual_tps_disk(root, &snap);
    if let Ok(mut g) = tps_store().lock() {
        *g = Some((root.to_path_buf(), snap));
    }
}

pub fn record_assist_bot_tps(root: &Path, tokens: u64, duration_secs: f64) {
    if tokens == 0 || !duration_secs.is_finite() || duration_secs <= 1e-7 {
        return;
    }
    let inst = (tokens as f64) / duration_secs;
    if !inst.is_finite() || inst <= 0.0 {
        return;
    }
    let mut snap = load_dual_tps(root);
    snap.bot_tokens = snap.bot_tokens.saturating_add(tokens);
    snap.bot_secs += duration_secs;
    snap.bot_samples = snap.bot_samples.saturating_add(1);
    snap.bot_last_tps = inst;
    snap.bot_avg_tps = (snap.bot_tokens as f64) / snap.bot_secs.max(1e-7);
    snap.bot_ema_tps = if snap.bot_samples == 1 || snap.bot_ema_tps <= 0.0 {
        inst
    } else {
        0.70 * snap.bot_ema_tps + 0.30 * inst
    };
    snap.bot_ts = now_secs();
    save_dual_tps_disk(root, &snap);
    if let Ok(mut g) = tps_store().lock() {
        *g = Some((root.to_path_buf(), snap));
    }
}

pub fn format_tps(tps: f64) -> String {
    if !tps.is_finite() || tps <= 0.0 {
        "--".to_string()
    } else if tps < 1_000.0 {
        format!("{:.1} t/s", tps)
    } else if tps < 1_000_000.0 {
        format!("{:.1}k t/s", tps / 1_000.0)
    } else {
        format!("{:.2}M t/s", tps / 1_000_000.0)
    }
}

// =============================================================================
// 3. Dedicated 1.00 GiB Assistant Extended Memory (`AEM10001`)
// =============================================================================

#[derive(Clone, Debug)]
pub struct AssistEngram {
    pub id: u64,
    pub codec: u8, // 0=raw, 1=lz2, 2=o1rans, 3=crans
    pub trit_sig: BalTrit64,
    pub glome_q8: [i8; AISAT_STATE_DIM],
    pub salience: f32,
    pub hits: u32,
    pub ts: u64,
    pub raw_len: u32,
    pub label: String,
    pub payload: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
pub struct AssistExtMemory {
    pub version: u32,
    pub consolidations: u64,
    pub evictions: u64,
    pub engrams: Vec<AssistEngram>,
}

#[derive(Clone, Debug, Default)]
pub struct AssistMemoryStats {
    pub file_bytes: u64,
    pub cap_bytes: u64,
    pub engram_count: usize,
    pub raw_bytes: u64,
    pub compressed_bytes: u64,
    pub comp_ratio: f64,
    pub consolidations: u64,
    pub evictions: u64,
}

#[inline]
fn f32_to_q8(v: &[f32; AISAT_STATE_DIM]) -> [i8; AISAT_STATE_DIM] {
    let mut out = [0i8; AISAT_STATE_DIM];
    for i in 0..AISAT_STATE_DIM {
        let x = if v[i].is_finite() { v[i] } else { 0.0 };
        out[i] = (x.clamp(-1.0, 1.0) * 127.0).round() as i8;
    }
    out
}

#[inline]
fn q8_to_f32(q: &[i8; AISAT_STATE_DIM]) -> [f32; AISAT_STATE_DIM] {
    let mut out = [0.0_f32; AISAT_STATE_DIM];
    for i in 0..AISAT_STATE_DIM {
        out[i] = (q[i] as f32) / 127.0;
    }
    out
}

#[inline]
fn cos_q8(a: &[i8; AISAT_STATE_DIM], b: &[i8; AISAT_STATE_DIM]) -> f32 {
    let (mut dot, mut na, mut nb) = (0i32, 0i32, 0i32);
    for i in 0..AISAT_STATE_DIM {
        let x = a[i] as i32;
        let y = b[i] as i32;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = ((na as f32) * (nb as f32)).sqrt().max(1.0);
    (dot as f32) / denom
}

fn encode_best_codec(raw: &[u8]) -> (u8, Vec<u8>) {
    let mut best_c = 0u8;
    let mut best = raw.to_vec();
    if raw.len() >= 48 {
        let lz = ptz_lz2_encode(raw, 4);
        if lz.len() < best.len() {
            best_c = 1;
            best = lz;
        }
        if let Some(o1) = ptz_o1rans_encode(raw) {
            if o1.len() < best.len() {
                best_c = 2;
                best = o1;
            }
        }
        let cr = ptz_crans_encode(raw);
        if cr.len() < best.len() {
            best_c = 3;
            best = cr;
        }
    }
    (best_c, best)
}

fn decode_codec(e: &AssistEngram) -> Option<String> {
    let max_out = (e.raw_len as usize).max(4096);
    let bytes = match e.codec {
        0 => e.payload.clone(),
        1 => ptz_lz2_decode(&e.payload, max_out).ok()?,
        2 => ptz_o1rans_decode(&e.payload, max_out).ok()?,
        3 => ptz_crans_decode(&e.payload, max_out).ok()?,
        _ => return None,
    };
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

fn decode_assist_memory(raw: &[u8]) -> Option<AssistExtMemory> {
    if raw.len() < 40 || &raw[..8] != AEM_MAGIC {
        return None;
    }
    let body_len = raw.len() - 8;
    let exp = u64::from_le_bytes([
        raw[body_len], raw[body_len + 1], raw[body_len + 2], raw[body_len + 3],
        raw[body_len + 4], raw[body_len + 5], raw[body_len + 6], raw[body_len + 7],
    ]);
    if fnv64(&raw[..body_len]) != exp {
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
    let mut off = 32usize;
    let mut engrams = Vec::with_capacity(count.min(100_000));
    for _ in 0..count {
        if off + 25 + AISAT_STATE_DIM + 24 > body_len {
            return None;
        }
        let id = rd_u64(off); off += 8;
        let codec = raw[off]; off += 1;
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
        let lbl_len = rd_u32(off) as usize; off += 4;
        if off + lbl_len + 4 > body_len { return None; }
        let label = String::from_utf8_lossy(&raw[off..off + lbl_len]).into_owned();
        off += lbl_len;
        let pay_len = rd_u32(off) as usize; off += 4;
        if off + pay_len > body_len { return None; }
        let payload = raw[off..off + pay_len].to_vec();
        off += pay_len;
        engrams.push(AssistEngram {
            id, codec, trit_sig: BalTrit64::new(pos, neg), glome_q8,
            salience, hits, ts, raw_len, label, payload,
        });
    }
    Some(AssistExtMemory { version, consolidations, evictions, engrams })
}

fn load_assist_memory(root: &Path) -> AssistExtMemory {
    let p = assist_memory_path(root);
    if let Ok(raw) = fs::read(&p) {
        if let Some(m) = decode_assist_memory(&raw) { return m; }
    }
    if let Ok(raw) = fs::read(backup_sibling_path(&p)) {
        if let Some(m) = decode_assist_memory(&raw) { return m; }
    }
    AssistExtMemory { version: 1, ..Default::default() }
}

fn estimate_aem_size(mem: &AssistExtMemory) -> u64 {
    let mut tot = 40u64;
    for e in &mem.engrams {
        tot = tot.saturating_add(25 + AISAT_STATE_DIM as u64 + 28 + e.label.len() as u64 + e.payload.len() as u64);
    }
    tot
}

fn enforce_assist_cap(mem: &mut AssistExtMemory, cap_bytes: u64) -> usize {
    let mut evicted = 0usize;
    let now = now_secs();
    while !mem.engrams.is_empty() && estimate_aem_size(mem) > cap_bytes {
        let idx = mem
            .engrams
            .iter()
            .enumerate()
            .min_by(|a, b| {
                let age_a = now.saturating_sub(a.1.ts) as f32;
                let age_b = now.saturating_sub(b.1.ts) as f32;
                let sa = a.1.salience / (1.0 + age_a / 3600.0) + (a.1.hits as f32) * 0.05;
                let sb = b.1.salience / (1.0 + age_b / 3600.0) + (b.1.hits as f32) * 0.05;
                sa.total_cmp(&sb)
            })
            .map(|(i, _)| i)
            .unwrap_or(0);
        mem.engrams.swap_remove(idx);
        mem.evictions = mem.evictions.saturating_add(1);
        evicted += 1;
    }
    evicted
}

fn save_assist_memory(root: &Path, mem: &mut AssistExtMemory) -> Result<(), String> {
    let p = assist_memory_path(root);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir assist vault: {}", e))?;
    }
    let mut buf = Vec::with_capacity(estimate_aem_size(mem) as usize);
    buf.extend_from_slice(AEM_MAGIC);
    buf.extend_from_slice(&mem.version.max(1).to_le_bytes());
    buf.extend_from_slice(&(mem.engrams.len() as u32).to_le_bytes());
    buf.extend_from_slice(&mem.consolidations.to_le_bytes());
    buf.extend_from_slice(&mem.evictions.to_le_bytes());
    for e in &mem.engrams {
        buf.extend_from_slice(&e.id.to_le_bytes());
        buf.push(e.codec);
        buf.extend_from_slice(&e.trit_sig.pos.to_le_bytes());
        buf.extend_from_slice(&e.trit_sig.neg.to_le_bytes());
        for &qv in &e.glome_q8 { buf.push(qv as u8); }
        buf.extend_from_slice(&e.salience.to_le_bytes());
        buf.extend_from_slice(&e.hits.to_le_bytes());
        buf.extend_from_slice(&e.ts.to_le_bytes());
        buf.extend_from_slice(&e.raw_len.to_le_bytes());
        buf.extend_from_slice(&(e.label.len() as u32).to_le_bytes());
        buf.extend_from_slice(e.label.as_bytes());
        buf.extend_from_slice(&(e.payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(&e.payload);
    }
    let chk = fnv64(&buf);
    buf.extend_from_slice(&chk.to_le_bytes());
    write_durable_with_backup(&p, &buf)
}

/// Inserts or spherically consolidates a snippet into the Assistant Bot's 1 GiB Extended Memory.
/// Returns persisted byte length (`0` if skipped or empty).
pub fn assist_ingest_memory_with_cap(
    root: &Path,
    source_label: &str,
    text: &str,
    salience: f32,
    cap_bytes: u64,
) -> u64 {
    let clean: String = text.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(1200).collect();
    if clean.len() < 12 {
        return 0;
    }
    let mut mem = load_assist_memory(root);
    let pkt = aisat_encode_knowledge_packet(&clean, false);
    let id = fnv64(clean.as_bytes());
    let now = now_secs();
    if let Some(ex) = mem.engrams.iter_mut().find(|e| e.id == id || (e.trit_sig.cosine_f32(pkt.trit_sig) > 0.96 && e.label == source_label)) {
        let mut g_old = q8_to_f32(&ex.glome_q8);
        let g_new = q8_to_f32(&pkt.glome_q8);
        slerp_4d_glome_slice(&mut g_old, &g_new, 0.25, 1.25, 2.0);
        ex.glome_q8 = f32_to_q8(&g_old);
        ex.salience = (ex.salience + salience * 0.5).clamp(0.05, 8.0);
        ex.hits = ex.hits.saturating_add(1);
        ex.ts = now;
        mem.consolidations = mem.consolidations.saturating_add(1);
        let _ = enforce_assist_cap(&mut mem, cap_bytes);
        let _ = save_assist_memory(root, &mut mem);
        return 0;
    }
    let (codec, payload) = encode_best_codec(clean.as_bytes());
    let lbl: String = source_label.chars().take(64).collect();
    let p_len = payload.len() as u64;
    mem.engrams.push(AssistEngram {
        id,
        codec,
        trit_sig: pkt.trit_sig,
        glome_q8: pkt.glome_q8,
        salience: salience.clamp(0.05, 8.0),
        hits: 1,
        ts: now,
        raw_len: clean.len() as u32,
        label: lbl,
        payload,
    });
    let _ = enforce_assist_cap(&mut mem, cap_bytes);
    if save_assist_memory(root, &mut mem).is_ok() {
        p_len.max(1)
    } else {
        0
    }
}

/// Recalls top-K consensus vectors + sharpest hint from the 1 GiB Assistant Extended Memory.
pub fn assist_recall_consensus(root: &Path, query: &str, top_k: usize) -> (usize, [f32; AISAT_STATE_DIM], String) {
    let mem = load_assist_memory(root);
    if mem.engrams.is_empty() || top_k == 0 || query.trim().is_empty() {
        return (0, [0.0; AISAT_STATE_DIM], String::new());
    }
    let q_pkt = aisat_encode_knowledge_packet(query, false);
    let mut scored: Vec<(usize, f32)> = mem
        .engrams
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let tc = e.trit_sig.cosine_f32(q_pkt.trit_sig);
            let gc = cos_q8(&e.glome_q8, &q_pkt.glome_q8);
            (i, 0.5 * tc + 0.5 * gc + 0.03 * e.salience.min(4.0))
        })
        .filter(|(_, sc)| *sc > 0.12)
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(top_k);
    if scored.is_empty() {
        return (0, [0.0; AISAT_STATE_DIM], String::new());
    }
    let mut acc = [0.0_f32; AISAT_STATE_DIM];
    let mut wsum = 0.0_f32;
    for &(idx, sc) in &scored {
        let g = q8_to_f32(&mem.engrams[idx].glome_q8);
        let w = sc.max(0.05);
        for d in 0..AISAT_STATE_DIM {
            acc[d] += g[d] * w;
        }
        wsum += w;
    }
    if wsum > 1e-6 {
        let inv = 1.0 / wsum;
        for v in &mut acc { *v *= inv; }
        normalize_s3_64(&mut acc);
    }
    let hint = decode_codec(&mem.engrams[scored[0].0])
        .unwrap_or_default()
        .chars()
        .take(180)
        .collect();
    (scored.len(), acc, hint)
}

pub fn compute_assist_memory_stats(root: &Path) -> AssistMemoryStats {
    let mem = load_assist_memory(root);
    let file_bytes = fs::metadata(assist_memory_path(root)).map(|m| m.len()).unwrap_or(0);
    let mut raw_b = 0u64;
    let mut comp_b = 0u64;
    for e in &mem.engrams {
        raw_b = raw_b.saturating_add(e.raw_len as u64);
        comp_b = comp_b.saturating_add(e.payload.len() as u64);
    }
    let ratio = if comp_b > 0 { raw_b as f64 / comp_b as f64 } else { 1.0 };
    AssistMemoryStats {
        file_bytes,
        cap_bytes: HYPER_RWKV_ASSIST_MEM_CAP_BYTES,
        engram_count: mem.engrams.len(),
        raw_bytes: raw_b,
        compressed_bytes: comp_b,
        comp_ratio: ratio,
        consolidations: mem.consolidations,
        evictions: mem.evictions,
    }
}

// =============================================================================
// 4. 4-Way 256.00 MiB (1.00 GiB) Shared-Latent Assistant Bot (`ABOT4X25`)
// =============================================================================

#[derive(Clone, Debug)]
struct AssistSlotDelta {
    weights: [f32; ASSIST_SLOT_DIM],
    fisher: f32,
    touches: u32,
}

#[derive(Clone, Debug)]
struct AssistWay256M {
    seed: u64,
    rec_state: [f32; ASSIST_STATE_DIM],
    readout: [[f32; ASSIST_STATE_DIM]; ASSIST_OUT_CLASSES],
    hot_slots: HashMap<u32, AssistSlotDelta>,
    steps_done: u64,
}

impl AssistWay256M {
    fn new(role: AssistWayRole) -> Self {
        let seed = role.seed_base();
        let mut readout = [[0.0_f32; ASSIST_STATE_DIM]; ASSIST_OUT_CLASSES];
        for (c, row) in readout.iter_mut().enumerate() {
            for (j, w) in row.iter_mut().enumerate() {
                let r = splitmix64(seed ^ ((c as u64) << 12) ^ (j as u64));
                *w = (((r & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.05;
            }
        }
        Self {
            seed,
            rec_state: [0.0; ASSIST_STATE_DIM],
            readout,
            hot_slots: HashMap::new(),
            steps_done: 0,
        }
    }

    fn forward_o1(&self, x: &[f32; ASSIST_STATE_DIM]) -> ([f32; ASSIST_STATE_DIM], [u32; ASSIST_HEADS_PER_WAY], [f32; ASSIST_OUT_CLASSES]) {
        let mut h = self.rec_state;
        rwkv7_delta_state_step(&mut h, x, 0.35);
        let mut hidden = [0.0_f32; ASSIST_STATE_DIM];
        simd_lerp_inplace_f32(&mut hidden, &h, 0.50);
        let mut keys = [0u32; ASSIST_HEADS_PER_WAY];
        for head in 0..ASSIST_HEADS_PER_WAY {
            let k = slot_key(head, route_head_slot(head, x, &h));
            keys[head] = k;
            let sw = if let Some(d) = self.hot_slots.get(&k) {
                d.weights
            } else {
                base_slot_weights(self.seed, k)
            };
            let proj = simd_dot_f32(&sw[..ASSIST_STATE_DIM], &h).tanh();
            simd_axpy_f32(&mut hidden, &sw[64..128], proj * 0.14);
        }
        let h_norm = simd_dot_f32(&hidden, &hidden).sqrt().max(1e-5);
        let inv_h = 1.0 / h_norm;
        for v in &mut hidden { *v *= inv_h; }
        let mut logits = [0.0_f32; ASSIST_OUT_CLASSES];
        for (c, row) in self.readout.iter().enumerate() {
            logits[c] = simd_dot_f32(row, &hidden).clamp(-12.0, 12.0);
        }
        (hidden, keys, logits)
    }

    fn train_step_o1(&mut self, x: &[f32; ASSIST_STATE_DIM], target_cls: usize, lr: f32) -> (f32, [f32; ASSIST_STATE_DIM]) {
        let tc = target_cls % ASSIST_OUT_CLASSES;
        let (hidden, keys, logits) = self.forward_o1(x);
        let mut h_fwd = self.rec_state;
        rwkv7_delta_state_step(&mut h_fwd, x, 0.35);
        let (probs, loss) = softmax_ce(&logits, tc);
        let eff_lr = lr.clamp(0.05, 1.5);
        let mut h_grad = [0.0_f32; ASSIST_STATE_DIM];
        for c in 0..ASSIST_OUT_CLASSES {
            let dl = probs[c] - if c == tc { 1.0 } else { 0.0 };
            for j in 0..ASSIST_STATE_DIM {
                h_grad[j] += dl * self.readout[c][j];
                self.readout[c][j] = (self.readout[c][j] * 0.9997 - eff_lr * dl * hidden[j]).clamp(-8.0, 8.0);
            }
        }
        let grad_sq = simd_dot_f32(&h_grad, &h_grad);
        for &k in &keys {
            if !self.hot_slots.contains_key(&k) && self.hot_slots.len() >= ASSIST_MAX_HOT_SLOTS {
                if let Some((&ek, _)) = self.hot_slots.iter().min_by(|a, b| {
                    let sa = a.1.fisher * (1.0 + 0.05 * (a.1.touches as f32).ln_1p());
                    let sb = b.1.fisher * (1.0 + 0.05 * (b.1.touches as f32).ln_1p());
                    sa.total_cmp(&sb)
                }) {
                    self.hot_slots.remove(&ek);
                }
            }
            let seed = self.seed;
            let e = self.hot_slots.entry(k).or_insert_with(|| AssistSlotDelta {
                weights: base_slot_weights(seed, k),
                fisher: 1e-4,
                touches: 0,
            });
            let proj = simd_dot_f32(&e.weights[..ASSIST_STATE_DIM], &h_fwd).tanh();
            let slr = (lr * 0.12).clamp(0.0, 0.08);
            for j in 0..ASSIST_STATE_DIM {
                e.weights[64 + j] = (e.weights[64 + j] - slr * h_grad[j] * proj).clamp(-4.0, 4.0);
            }
            e.fisher = (e.fisher * 0.96 + grad_sq).clamp(1e-5, 1e4);
            e.touches = e.touches.saturating_add(1);
        }
        // Keep gentle state tracking so eval_dataset stays stationary and low-drift.
        rwkv7_delta_state_step(&mut self.rec_state, x, 0.005);
        self.steps_done = self.steps_done.saturating_add(1);
        (loss, hidden)
    }
}

#[derive(Clone, Debug)]
struct AssistBot4x256 {
    ways: [AssistWay256M; ASSIST_WAYS],
    cross_w: [[[f32; ASSIST_STATE_DIM]; ASSIST_STATE_DIM]; ASSIST_WAYS],
    stage: AssistBotStage,
    train_steps: u64,
    shadow_passes: u32,
    val_loss: f32,
    val_acc: f32,
    anchor_loss: f32,
    anchor_baseline: f32,
    anchor_drift: f32,
    latent_agreement: f32,
    readiness_pct: f32,
    updated_ts: u64,
}

impl AssistBot4x256 {
    fn new_seeded() -> Self {
        let mut cross_w = [[[0.0_f32; ASSIST_STATE_DIM]; ASSIST_STATE_DIM]; ASSIST_WAYS];
        for w in 0..ASSIST_WAYS {
            for r in 0..ASSIST_STATE_DIM {
                for c in 0..ASSIST_STATE_DIM {
                    let s = splitmix64(0xAB07_C205 ^ ((w as u64) << 20) ^ ((r as u64) << 8) ^ (c as u64));
                    cross_w[w][r][c] = (((s & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.015;
                }
            }
        }
        Self {
            ways: [
                AssistWay256M::new(AssistWayRole::ChatIntent),
                AssistWay256M::new(AssistWayRole::LatentSteer),
                AssistWay256M::new(AssistWayRole::MemCurator),
                AssistWay256M::new(AssistWayRole::ContLearnJudge),
            ],
            cross_w,
            stage: AssistBotStage::Seed,
            train_steps: 0,
            shadow_passes: 0,
            val_loss: 2.7726,
            val_acc: 0.0625,
            anchor_loss: 2.7726,
            anchor_baseline: 2.7726,
            anchor_drift: 0.0,
            latent_agreement: 0.5,
            readiness_pct: 0.0,
            updated_ts: now_secs(),
        }
    }

    /// 4-way shared-latent `S^3` blackboard looped inference (`1..=3` adaptive loops).
    fn forward_shared_latent(&self, text: &str, max_loops: usize) -> ([f32; ASSIST_STATE_DIM], [f32; ASSIST_OUT_CLASSES], f32, u8) {
        let base_x = encode_text_features(text, 0);
        let mut hs = [[0.0_f32; ASSIST_STATE_DIM]; ASSIST_WAYS];
        let mut lg = [[0.0_f32; ASSIST_OUT_CLASSES]; ASSIST_WAYS];
        let mut conf = [0.0_f32; ASSIST_WAYS];
        for w in 0..ASSIST_WAYS {
            let (hw, _, lw) = self.ways[w].forward_o1(&base_x);
            let (pr, _) = softmax_ce(&lw, 0);
            conf[w] = pr.iter().copied().fold(0.0_f32, f32::max);
            hs[w] = hw;
            lg[w] = lw;
        }
        let mut z_shared = hs[0];
        let mut wsum = conf[0].max(0.05);
        for w in 1..ASSIST_WAYS {
            let ww = conf[w].max(0.05);
            slerp_4d_glome_slice(&mut z_shared, &hs[w], (ww / (wsum + ww)).clamp(0.1, 0.5), 1.25, 2.0);
            wsum += ww;
        }
        normalize_s3_64(&mut z_shared);
        let mut loops_done = 1u8;
        let mut agreement = 0.5_f32;
        for li in 1..=max_loops.clamp(1, 3) {
            let t01 = BalTrit64::from_f32_deadzone(&hs[0], 0.04);
            let t23 = BalTrit64::from_f32_deadzone(&hs[2], 0.04);
            let t_bb = BalTrit64::from_f32_deadzone(&z_shared, 0.04);
            let (_maj, cf) = fuse_cross_tier_consensus(t01, t23, t_bb);
            // Pairwise cosine agreement across all 4 ways
            let mut cs = 0.0_f32;
            let mut cnt = 0.0_f32;
            for a in 0..ASSIST_WAYS {
                let na = simd_dot_f32(&hs[a], &hs[a]).sqrt().max(1e-6);
                for b in (a + 1)..ASSIST_WAYS {
                    let nb = simd_dot_f32(&hs[b], &hs[b]).sqrt().max(1e-6);
                    let c = (simd_dot_f32(&hs[a], &hs[b]) / (na * nb)).clamp(-1.0, 1.0);
                    cs += 0.5 + 0.5 * c;
                    cnt += 1.0;
                }
            }
            agreement = if cnt > 0.0 { cs / cnt } else { 0.5 };
            loops_done = li as u8;
            if li >= 2 && cf <= 4 {
                break;
            }
            if li == max_loops.clamp(1, 3) {
                break;
            }
            for w in 0..ASSIST_WAYS {
                let mut mx = base_x;
                for j in 0..ASSIST_STATE_DIM {
                    let d = simd_dot_f32(&self.cross_w[w][j], &z_shared).tanh();
                    mx[j] = (mx[j] + 0.15 * d).clamp(-4.0, 4.0);
                }
                let (nh, _, nl) = self.ways[w].forward_o1(&mx);
                for j in 0..ASSIST_STATE_DIM {
                    hs[w][j] = (0.65 * hs[w][j] + 0.35 * nh[j]).clamp(-4.0, 4.0);
                }
                lg[w] = nl;
            }
        }
        let mut avg_lg = [0.0_f32; ASSIST_OUT_CLASSES];
        for c in 0..ASSIST_OUT_CLASSES {
            avg_lg[c] = (0..ASSIST_WAYS).map(|w| lg[w][c]).sum::<f32>() * 0.25;
        }
        (z_shared, avg_lg, agreement, loops_done)
    }

    fn ties_and_cross_align(&mut self) {
        let mut avg_ro = [[0.0_f32; ASSIST_STATE_DIM]; ASSIST_OUT_CLASSES];
        for c in 0..ASSIST_OUT_CLASSES {
            for j in 0..ASSIST_STATE_DIM {
                avg_ro[c][j] = (0..ASSIST_WAYS).map(|w| self.ways[w].readout[c][j]).sum::<f32>() * 0.25;
            }
        }
        for w in 0..ASSIST_WAYS {
            for c in 0..ASSIST_OUT_CLASSES {
                let tw = BalTrit64::from_f32_deadzone(&self.ways[w].readout[c], 0.02);
                let ta = BalTrit64::from_f32_deadzone(&avg_ro[c], 0.02);
                if tw.sign_conflict_mask(ta).count_ones() <= 24 {
                    simd_lerp_inplace_f32(&mut self.ways[w].readout[c], &avg_ro[c], 0.12);
                }
            }
        }
    }
}

fn encode_f32s(out: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals { out.extend_from_slice(&v.to_le_bytes()); }
}

fn decode_f32s(raw: &[u8], off: &mut usize, dst: &mut [f32]) -> bool {
    let need = dst.len() * 4;
    if *off + need > raw.len() { return false; }
    for v in dst.iter_mut() {
        *v = f32::from_le_bytes([raw[*off], raw[*off + 1], raw[*off + 2], raw[*off + 3]]);
        if !v.is_finite() { return false; }
        *off += 4;
    }
    true
}

fn save_assist_bot(root: &Path, bot: &AssistBot4x256) -> Result<(), String> {
    let p = assist_bot_path(root);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir assist bot: {}", e))?;
    }
    let mut payload = Vec::with_capacity(128 * 1024);
    payload.push(bot.stage as u8);
    payload.extend_from_slice(&bot.train_steps.to_le_bytes());
    payload.extend_from_slice(&bot.shadow_passes.to_le_bytes());
    payload.extend_from_slice(&bot.val_loss.to_le_bytes());
    payload.extend_from_slice(&bot.val_acc.to_le_bytes());
    payload.extend_from_slice(&bot.anchor_loss.to_le_bytes());
    payload.extend_from_slice(&bot.anchor_baseline.to_le_bytes());
    payload.extend_from_slice(&bot.anchor_drift.to_le_bytes());
    payload.extend_from_slice(&bot.latent_agreement.to_le_bytes());
    payload.extend_from_slice(&bot.readiness_pct.to_le_bytes());
    payload.extend_from_slice(&bot.updated_ts.to_le_bytes());
    for bank in &bot.cross_w {
        for row in bank { encode_f32s(&mut payload, row); }
    }
    for w in &bot.ways {
        payload.extend_from_slice(&w.steps_done.to_le_bytes());
        encode_f32s(&mut payload, &w.rec_state);
        for row in &w.readout { encode_f32s(&mut payload, row); }
        let n_hs = w.hot_slots.len().min(ASSIST_MAX_HOT_SLOTS) as u32;
        payload.extend_from_slice(&n_hs.to_le_bytes());
        for (&k, sd) in w.hot_slots.iter().take(n_hs as usize) {
            payload.extend_from_slice(&k.to_le_bytes());
            payload.extend_from_slice(&sd.fisher.to_le_bytes());
            payload.extend_from_slice(&sd.touches.to_le_bytes());
            encode_f32s(&mut payload, &sd.weights);
        }
    }
    let chk = fnv64(&payload);
    let mut buf = Vec::with_capacity(16 + payload.len());
    buf.extend_from_slice(ABOT_MAGIC);
    buf.extend_from_slice(&chk.to_le_bytes());
    buf.extend_from_slice(&payload);
    write_durable_with_backup(&p, &buf)
}

fn decode_assist_bot(raw: &[u8]) -> Option<AssistBot4x256> {
    if raw.len() < 64 || &raw[..8] != ABOT_MAGIC { return None; }
    let exp = u64::from_le_bytes([raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15]]);
    let payload = &raw[16..];
    if fnv64(payload) != exp || payload.len() < 49 { return None; }
    let rd_u32 = |o: usize| u32::from_le_bytes([payload[o], payload[o + 1], payload[o + 2], payload[o + 3]]);
    let rd_u64 = |o: usize| u64::from_le_bytes([payload[o], payload[o + 1], payload[o + 2], payload[o + 3], payload[o + 4], payload[o + 5], payload[o + 6], payload[o + 7]]);
    let rd_f32 = |o: usize| f32::from_le_bytes([payload[o], payload[o + 1], payload[o + 2], payload[o + 3]]);

    let mut bot = AssistBot4x256::new_seeded();
    bot.stage = AssistBotStage::from_u8(payload[0]);
    bot.train_steps = rd_u64(1);
    bot.shadow_passes = rd_u32(9);
    bot.val_loss = rd_f32(13);
    bot.val_acc = rd_f32(17);
    bot.anchor_loss = rd_f32(21);
    bot.anchor_baseline = rd_f32(25);
    bot.anchor_drift = rd_f32(29);
    bot.latent_agreement = rd_f32(33);
    bot.readiness_pct = rd_f32(37);
    bot.updated_ts = rd_u64(41);
    let mut off = 49usize;
    for bank in &mut bot.cross_w {
        for row in bank {
            if !decode_f32s(payload, &mut off, row) { return None; }
        }
    }
    for w in &mut bot.ways {
        if off + 8 > payload.len() { return None; }
        w.steps_done = u64::from_le_bytes([payload[off], payload[off + 1], payload[off + 2], payload[off + 3], payload[off + 4], payload[off + 5], payload[off + 6], payload[off + 7]]);
        off += 8;
        if !decode_f32s(payload, &mut off, &mut w.rec_state) { return None; }
        for row in &mut w.readout {
            if !decode_f32s(payload, &mut off, row) { return None; }
        }
        if off + 4 > payload.len() { return None; }
        let n_hs = u32::from_le_bytes([payload[off], payload[off + 1], payload[off + 2], payload[off + 3]]) as usize;
        off += 4;
        w.hot_slots.clear();
        for _ in 0..n_hs.min(ASSIST_MAX_HOT_SLOTS) {
            if off + 12 + ASSIST_SLOT_DIM * 4 > payload.len() { return None; }
            let k = u32::from_le_bytes([payload[off], payload[off + 1], payload[off + 2], payload[off + 3]]); off += 4;
            let fisher = f32::from_le_bytes([payload[off], payload[off + 1], payload[off + 2], payload[off + 3]]); off += 4;
            let touches = u32::from_le_bytes([payload[off], payload[off + 1], payload[off + 2], payload[off + 3]]); off += 4;
            let mut weights = [0.0_f32; ASSIST_SLOT_DIM];
            if !decode_f32s(payload, &mut off, &mut weights) { return None; }
            w.hot_slots.insert(k, AssistSlotDelta { weights, fisher, touches });
        }
    }
    Some(bot)
}

fn load_or_init_assist_bot(root: &Path) -> AssistBot4x256 {
    let p = assist_bot_path(root);
    if let Ok(raw) = fs::read(&p) {
        if let Some(b) = decode_assist_bot(&raw) { return b; }
    }
    if let Ok(raw) = fs::read(backup_sibling_path(&p)) {
        if let Some(b) = decode_assist_bot(&raw) { return b; }
    }
    AssistBot4x256::new_seeded()
}

// =============================================================================
// 5. Chat-Relative Dataset, Stage Judge & Inference Assist
// =============================================================================

#[derive(Clone, Debug)]
struct AssistSample {
    text: String,
    cls: usize,
}

fn classify_chat_intent(text: &str) -> usize {
    let low = text.to_ascii_lowercase();
    let buckets: &[(&[&str], usize)] = &[
        (&["capital", "country", "city", "france", "paris", "history", "world"], 0),
        (&["planet", "saturn", "orbit", "space", "star", "nasa", "galaxy", "aurora"], 1),
        (&["rust", "code", "compile", "cargo", "function", "bug", "error", "struct"], 2),
        (&["document", "attached", "file", "pdf", "docx", "readme", "note"], 3),
        (&["math", "equation", "solve", "sheep", "sum", "prime", "calculus", "number"], 4),
        (&["physics", "quantum", "energy", "thermodynamics", "laser", "gravity"], 5),
        (&["memory", "remember", "recall", "vault", "rag", "engram", "learn"], 6),
        (&["plan", "schedule", "step", "roadmap", "task", "design", "architecture"], 7),
        (&["gpu", "cuda", "rtx", "vram", "shader", "dlss", "frame"], 8),
        (&["video", "hdr", "4k", "60hz", "av1", "hevc", "nvenc", "fps", "ffmpeg"], 9),
        (&["audio", "flac", "wasapi", "voice", "sound", "music", "khz"], 10),
        (&["network", "wifi", "dns", "bandwidth", "curl", "http", "socket"], 11),
        (&["security", "encrypt", "aes", "key", "password", "firewall", "hash"], 12),
        (&["windows", "msi", "install", "driver", "tray", "process", "core"], 13),
        (&["summary", "summarize", "explain", "briefly", "compare", "difference"], 14),
    ];
    for &(kws, cls) in buckets {
        if kws.iter().any(|k| low.contains(k)) {
            return cls;
        }
    }
    15
}

fn core_anchor_samples() -> Vec<AssistSample> {
    let anchors: &[(&str, usize)] = &[
        ("What is the capital city of France and Paris history", 0),
        ("Saturn planet orbit space ring galaxy NASA", 1),
        ("Rust code compile cargo struct function bug error", 2),
        ("Attached document file pdf docx readme note", 3),
        ("Math equation solve calculus prime number sum", 4),
        ("Physics quantum energy thermodynamics laser gravity", 5),
        ("Memory remember recall vault rag engram learn", 6),
        ("Plan schedule step roadmap task design architecture", 7),
        ("GPU CUDA RTX VRAM shader DLSS frame generation", 8),
        ("Video HDR 4K 60Hz AV1 HEVC NVENC FPS FFmpeg", 9),
        ("Audio FLAC WASAPI voice sound music 96kHz", 10),
        ("Network WiFi DNS bandwidth curl HTTP socket", 11),
        ("Security encrypt AES key hash firewall", 12),
        ("Windows MSI install driver tray process core", 13),
        ("Summary summarize explain briefly compare difference", 14),
        ("Hello greetings everyday conversation friendly chat", 15),
    ];
    anchors
        .iter()
        .map(|&(t, c)| AssistSample { text: t.to_string(), cls: c })
        .collect()
}

fn build_chat_relative_dataset(root: &Path) -> (Vec<AssistSample>, Vec<AssistSample>, Vec<AssistSample>) {
    let anchors = core_anchor_samples();
    let mut train = anchors.clone();
    let mut val: Vec<AssistSample> = Vec::new();
    let mut seen_i = 0usize;

    for cs in list_chats(root).into_iter().take(12) {
        if let Ok(sess) = load_chat(root, &cs.id) {
            for m in &sess.messages {
                let t = m.text.trim();
                if t.len() < 6 { continue; }
                let cls = classify_chat_intent(t);
                let sample = AssistSample { text: t.chars().take(240).collect(), cls };
                if seen_i % 4 == 0 {
                    val.push(sample);
                } else {
                    train.push(sample);
                }
                seen_i += 1;
            }
        }
    }
    let mem = load_assist_memory(root);
    for e in mem.engrams.iter().rev().take(24) {
        if let Some(txt) = decode_codec(e) {
            let cls = classify_chat_intent(&txt);
            let sample = AssistSample { text: txt.chars().take(240).collect(), cls };
            if seen_i % 4 == 0 {
                val.push(sample);
            } else {
                train.push(sample);
            }
            seen_i += 1;
        }
    }
    if val.len() < 8 {
        // Ensure a stable held-out validation set of all intent domains when chat history is still small.
        for a in &anchors {
            val.push(AssistSample {
                text: format!("Question about {}", a.text),
                cls: a.cls,
            });
        }
    }
    (train, val, anchors)
}

fn eval_dataset(bot: &AssistBot4x256, ds: &[AssistSample]) -> (f32, f32, f32) {
    if ds.is_empty() {
        return (2.7726, 0.0, 0.5);
    }
    let mut tot_loss = 0.0_f32;
    let mut ok = 0usize;
    let mut tot_agree = 0.0_f32;
    for s in ds {
        let (_z, lg, ag, _lp) = bot.forward_shared_latent(&s.text, 2);
        let (_pr, loss) = softmax_ce(&lg, s.cls);
        tot_loss += loss;
        tot_agree += ag;
        let best = lg.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
        if best == s.cls % ASSIST_OUT_CLASSES {
            ok += 1;
        }
    }
    let n = ds.len() as f32;
    (tot_loss / n, ok as f32 / n, tot_agree / n)
}

fn compute_readiness_pct(bot: &AssistBot4x256, assist_engrams: usize) -> f32 {
    match bot.stage {
        AssistBotStage::Seed => {
            let s = (bot.train_steps as f32 / 8.0).clamp(0.0, 1.0);
            let m = if assist_engrams >= 1 { 1.0 } else { 0.0 };
            (15.0 * s + 5.0 * m).clamp(0.0, 24.0)
        }
        AssistBotStage::Warmup => {
            let s = (bot.train_steps as f32 / 24.0).clamp(0.0, 1.0);
            let a = (bot.val_acc / 0.45).clamp(0.0, 1.0);
            (25.0 + 12.0 * s + 12.0 * a).clamp(25.0, 49.0)
        }
        AssistBotStage::LatentAlign => {
            let s = (bot.train_steps as f32 / 48.0).clamp(0.0, 1.0);
            let a = (bot.val_acc / 0.65).clamp(0.0, 1.0);
            let g = (bot.latent_agreement / 0.60).clamp(0.0, 1.0);
            (50.0 + 8.0 * s + 8.0 * a + 8.0 * g).clamp(50.0, 74.0)
        }
        AssistBotStage::ShadowVerify => {
            let a = (bot.val_acc / 0.75).clamp(0.0, 1.0);
            let g = (bot.latent_agreement / 0.70).clamp(0.0, 1.0);
            let sh = (bot.shadow_passes as f32 / 2.0).clamp(0.0, 1.0);
            (75.0 + 8.0 * a + 8.0 * g + 8.0 * sh).clamp(75.0, 99.0)
        }
        AssistBotStage::InAction => 100.0,
    }
}

fn judge_stage(bot: &mut AssistBot4x256, assist_engrams: usize) -> bool {
    let prev = bot.stage;
    match bot.stage {
        AssistBotStage::Seed => {
            if bot.train_steps >= 8 && assist_engrams >= 1 && bot.val_loss.is_finite() {
                bot.stage = AssistBotStage::Warmup;
            }
        }
        AssistBotStage::Warmup => {
            if bot.train_steps >= 24 && bot.val_loss < 2.20 && bot.val_acc >= 0.45 {
                bot.stage = AssistBotStage::LatentAlign;
            }
        }
        AssistBotStage::LatentAlign => {
            if bot.train_steps >= 48
                && bot.val_loss < 1.65
                && bot.val_acc >= 0.65
                && bot.latent_agreement >= 0.60
                && bot.anchor_drift <= 0.25
            {
                bot.stage = AssistBotStage::ShadowVerify;
                bot.shadow_passes = 0;
            }
        }
        AssistBotStage::ShadowVerify => {
            if bot.train_steps >= 72
                && bot.val_loss < 1.35
                && bot.val_acc >= 0.75
                && bot.latent_agreement >= 0.70
                && bot.anchor_drift <= 0.20
            {
                bot.shadow_passes = bot.shadow_passes.saturating_add(1);
                if bot.shadow_passes >= 2 {
                    bot.stage = AssistBotStage::InAction;
                }
            } else {
                bot.shadow_passes = 0;
            }
        }
        AssistBotStage::InAction => {
            if bot.anchor_drift > 0.35 || bot.val_acc < 0.55 {
                bot.stage = AssistBotStage::ShadowVerify;
                bot.shadow_passes = 0;
            }
        }
    }
    bot.readiness_pct = compute_readiness_pct(bot, assist_engrams);
    bot.stage != prev
}

#[derive(Clone, Debug, Default)]
pub struct AssistBotStatus {
    pub stage: AssistBotStage,
    pub stage_label: String,
    pub ready_in_action: bool,
    pub readiness_pct: f32,
    pub train_steps: u64,
    pub shadow_passes: u32,
    pub val_loss: f32,
    pub val_acc: f32,
    pub anchor_drift: f32,
    pub latent_agreement: f32,
    pub mem_bytes: u64,
    pub mem_cap_bytes: u64,
    pub mem_engrams: usize,
    pub bot_tps: f64,
    pub rwkv_tps: f64,
    pub virtual_param_mib: f64,
}

#[derive(Clone, Debug)]
pub struct AssistJudgeReport {
    pub prev_stage: AssistBotStage,
    pub new_stage: AssistBotStage,
    pub stage_changed: bool,
    pub ready_in_action: bool,
    pub readiness_pct: f32,
    pub steps_added: usize,
    pub train_steps_total: u64,
    pub val_loss: f32,
    pub val_acc: f32,
    pub anchor_drift: f32,
    pub latent_agreement: f32,
    pub bot_tps: f64,
    pub mem_engrams: usize,
    pub mem_bytes: u64,
    pub summary: String,
}

#[derive(Clone, Debug)]
pub struct AssistInferOutcome {
    pub ready_in_action: bool,
    pub stage: AssistBotStage,
    pub glome_vec: [f32; ASSIST_STATE_DIM],
    pub agreement: f32,
    pub bot_tps: f64,
    pub mem_hits: usize,
    pub mem_hint: String,
}

/// Fast read-only status for the 2-second UI refresh timer and `--status` CLI.
pub fn load_assist_bot_status(root: &Path) -> AssistBotStatus {
    let bot = load_or_init_assist_bot(root);
    let ms = compute_assist_memory_stats(root);
    let tps = load_dual_tps(root);
    AssistBotStatus {
        stage: bot.stage,
        stage_label: bot.stage.label().to_string(),
        ready_in_action: bot.stage.is_ready(),
        readiness_pct: bot.readiness_pct,
        train_steps: bot.train_steps,
        shadow_passes: bot.shadow_passes,
        val_loss: bot.val_loss,
        val_acc: bot.val_acc,
        anchor_drift: bot.anchor_drift,
        latent_agreement: bot.latent_agreement,
        mem_bytes: ms.file_bytes,
        mem_cap_bytes: ms.cap_bytes,
        mem_engrams: ms.engram_count,
        bot_tps: if tps.bot_ema_tps > 0.0 { tps.bot_ema_tps } else { tps.bot_last_tps },
        rwkv_tps: if tps.rwkv_ema_tps > 0.0 { tps.rwkv_ema_tps } else { tps.rwkv_last_tps },
        virtual_param_mib: (ASSIST_TOTAL_BYTES as f64) / 1_048_576.0,
    }
}

/// Trains the 4-way 256 MiB (1,024 MiB / 1.00 GiB) shared-latent Assistant Bot relative to saved chats & its 1 GiB
/// Extended Memory, records real `tok/s`, and runs the 5-stage Readiness Judge.
pub fn train_and_judge_assist_bot(
    root: &Path,
    steps_budget: usize,
    cap_bytes: u64,
) -> Result<AssistJudgeReport, String> {
    let vault = rwkv_vault_dir(root);
    fs::create_dir_all(&vault).map_err(|e| format!("mkdir vault: {}", e))?;

    // Distill latest coherent chat turns into the Assistant Bot's 1 GiB Extended Memory.
    for cs in list_chats(root).into_iter().take(6) {
        if let Ok(sess) = load_chat(root, &cs.id) {
            for w in sess.messages.windows(2).rev().take(4) {
                if w[0].role == "user" && w[1].role == "assistant" && w[1].text.len() >= 6 {
                    let snip = format!("Q: {} | A: {}", w[0].text.chars().take(180).collect::<String>(), w[1].text.chars().take(240).collect::<String>());
                    let _ = assist_ingest_memory_with_cap(root, "chat_distill", &snip, 0.35, cap_bytes);
                }
            }
        }
    }

    let mut bot = load_or_init_assist_bot(root);
    let prev_stage = bot.stage;
    let (train_ds, val_ds, anchors) = build_chat_relative_dataset(root);
    if bot.train_steps == 0 {
        let (a0, _, _) = eval_dataset(&bot, &anchors);
        bot.anchor_baseline = a0;
    }

    let steps = steps_budget.max(1);
    let t0 = Instant::now();
    let mut est_tokens = 0u64;
    let lr_base = 0.55_f32;
    for si in 0..steps {
        let s = &train_ds[(bot.train_steps as usize) % train_ds.len().max(1)];
        let x = encode_text_features(&s.text, 0);
        let tok_n = ((s.text.len() + 3) / 4).max(4) as u64;
        let mut h_ways = [[0.0_f32; ASSIST_STATE_DIM]; ASSIST_WAYS];
        for w in 0..ASSIST_WAYS {
            let (_loss, hw) = bot.ways[w].train_step_o1(&x, s.cls, lr_base);
            h_ways[w] = hw;
            est_tokens = est_tokens.saturating_add(tok_n);
        }
        // Align shared-latent coupling `cross_w` toward 4-way consensus.
        let mut z_mean = [0.0_f32; ASSIST_STATE_DIM];
        for j in 0..ASSIST_STATE_DIM {
            z_mean[j] = (0..ASSIST_WAYS).map(|w| h_ways[w][j]).sum::<f32>() * 0.25;
        }
        normalize_s3_64(&mut z_mean);
        for w in 0..ASSIST_WAYS {
            for r in 0..ASSIST_STATE_DIM {
                let err = (z_mean[r] - h_ways[w][r]).clamp(-1.0, 1.0);
                for c in 0..ASSIST_STATE_DIM {
                    bot.cross_w[w][r][c] = (bot.cross_w[w][r][c] + 0.004 * err * z_mean[c]).clamp(-0.25, 0.25);
                }
            }
        }
        if si % 4 == 3 {
            bot.ties_and_cross_align();
        }
        bot.train_steps = bot.train_steps.saturating_add(1);
    }
    let dt = t0.elapsed().as_secs_f64();
    let bot_tps = (est_tokens as f64) / dt.max(1e-7);
    record_assist_bot_tps(root, est_tokens, dt);

    let (v_loss, v_acc, v_agree) = eval_dataset(&bot, &val_ds);
    let (a_loss, _, _) = eval_dataset(&bot, &anchors);
    bot.val_loss = v_loss;
    bot.val_acc = v_acc;
    bot.latent_agreement = v_agree;
    bot.anchor_loss = a_loss;
    // Measure regression drift only when anchor loss worsens above baseline.
    bot.anchor_drift = (a_loss - bot.anchor_baseline).max(0.0);
    bot.updated_ts = now_secs();

    let ms = compute_assist_memory_stats(root);
    let changed = judge_stage(&mut bot, ms.engram_count.max(1));
    save_assist_bot(root, &bot)?;

    let summary = format!(
        "stage={} ready={} ({:.0}%) steps={} acc={:.1}% loss={:.3} agree={:.1}% drift={:.3} tps={} mem={:.2}/1024MB",
        bot.stage.short_label(),
        bot.stage.is_ready(),
        bot.readiness_pct,
        bot.train_steps,
        bot.val_acc * 100.0,
        bot.val_loss,
        bot.latent_agreement * 100.0,
        bot.anchor_drift,
        format_tps(bot_tps),
        ms.file_bytes as f64 / 1_048_576.0
    );
    Ok(AssistJudgeReport {
        prev_stage,
        new_stage: bot.stage,
        stage_changed: changed,
        ready_in_action: bot.stage.is_ready(),
        readiness_pct: bot.readiness_pct,
        steps_added: steps,
        train_steps_total: bot.train_steps,
        val_loss: bot.val_loss,
        val_acc: bot.val_acc,
        anchor_drift: bot.anchor_drift,
        latent_agreement: bot.latent_agreement,
        bot_tps,
        mem_engrams: ms.engram_count,
        mem_bytes: ms.file_bytes,
        summary,
    })
}

/// Runs fast 4-way shared-latent inference + 1 GiB memory recall to assist RWKV-7 during chat.
pub fn assist_bot_infer_for_chat(root: &Path, query: &str) -> Option<AssistInferOutcome> {
    if query.trim().is_empty() {
        return None;
    }
    let bot = load_or_init_assist_bot(root);
    let t0 = Instant::now();
    let (mut z, _lg, agreement, _lp) = bot.forward_shared_latent(query, 3);
    let (mem_hits, mem_g, mem_hint) = assist_recall_consensus(root, query, 4);
    if mem_hits > 0 {
        slerp_4d_glome_slice(&mut z, &mem_g, 0.28, 1.25, 2.0);
    }
    let dt = t0.elapsed().as_secs_f64();
    let est_tokens = ((query.len() + 3) / 4).max(4) as u64 * (ASSIST_WAYS as u64);
    record_assist_bot_tps(root, est_tokens, dt);
    let bot_tps = (est_tokens as f64) / dt.max(1e-7);
    Some(AssistInferOutcome {
        ready_in_action: bot.stage.is_ready(),
        stage: bot.stage,
        glome_vec: z,
        agreement,
        bot_tps,
        mem_hits,
        mem_hint,
    })
}

/// Scores a candidate continuous-learning topic when the Assistant Bot is `S4: IN ACTION`.
pub fn assist_bot_score_topic(root: &Path, topic: &str, chat_context: &str) -> f32 {
    let bot = load_or_init_assist_bot(root);
    let (zt, _lt, agt, _) = bot.forward_shared_latent(topic, 2);
    let (zc, _lc, _agc, _) = bot.forward_shared_latent(chat_context, 2);
    let (mh, _mg, _) = assist_recall_consensus(root, topic, 2);
    let dot = simd_dot_f32(&zt, &zc);
    let n1 = simd_dot_f32(&zt, &zt).sqrt().max(1e-6);
    let n2 = simd_dot_f32(&zc, &zc).sqrt().max(1e-6);
    let align = 0.5 + 0.5 * (dot / (n1 * n2)).clamp(-1.0, 1.0);
    let novelty = if mh == 0 { 0.25 } else { 0.05 };
    (0.55 * align + 0.20 * agt + novelty).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assist_bot_4x256mb_geometry_and_o1_speed() {
        assert_eq!(ASSIST_WAYS, 4);
        assert_eq!(ASSIST_SLOTS_PER_HEAD, 16_384);
        assert_eq!(ASSIST_WAY_BYTES, 256 * 1024 * 1024);
        assert_eq!(ASSIST_TOTAL_BYTES, 1024 * 1024 * 1024);
        assert_eq!(HYPER_RWKV_ASSIST_MEM_CAP_BYTES, 1024 * 1024 * 1024);
        let bot = AssistBot4x256::new_seeded();
        let (z, _lg, ag, lp) = bot.forward_shared_latent("Explain Saturn rings and orbital physics", 3);
        assert!(z.iter().all(|v| v.is_finite()));
        assert!((0.0..=1.0).contains(&ag));
        assert!((1..=3).contains(&lp));
    }

    #[test]
    fn assist_1gb_memory_strict_cap_eviction() {
        let dir = std::env::temp_dir().join(format!("hrwkv_assist_mem_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let small_cap = 900u64;
        for i in 0..15 {
            let txt = format!("Assistant memory fact number {} covering unique domain topic alpha_{}.", i, i * 17);
            let _ = assist_ingest_memory_with_cap(&dir, "test", &txt, 0.2, small_cap);
        }
        let st = compute_assist_memory_stats(&dir);
        assert!(st.evictions >= 1, "expected evictions under strict cap, got {}", st.evictions);
        assert!(st.engram_count >= 1 && st.engram_count < 15, "kept={}", st.engram_count);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stage_judge_promotes_to_in_action_on_chat_data() {
        let dir = std::env::temp_dir().join(format!("hrwkv_assist_judge_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = assist_ingest_memory_with_cap(
            &dir,
            "seed",
            "Saturn is a gas giant orbiting the Sun with iconic icy rings.",
            0.6,
            HYPER_RWKV_ASSIST_MEM_CAP_BYTES,
        );
        let mut last = None;
        for _ in 0..18 {
            let rep = train_and_judge_assist_bot(&dir, 16, HYPER_RWKV_ASSIST_MEM_CAP_BYTES).expect("train");
            last = Some(rep.clone());
            if rep.ready_in_action {
                break;
            }
        }
        let fin = last.expect("report");
        assert!(
            fin.ready_in_action,
            "expected S4 IN ACTION promotion, got: {}",
            fin.summary
        );
        assert_eq!(fin.new_stage, AssistBotStage::InAction);
        assert!(fin.val_acc >= 0.75);
        assert!(fin.bot_tps > 0.0);
        let inf = assist_bot_infer_for_chat(&dir, "Tell me about Saturn").expect("infer");
        assert!(inf.ready_in_action);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tps_telemetry_roundtrips_both_models() {
        let dir = std::env::temp_dir().join(format!("hrwkv_tps_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        record_rwkv_tps(&dir, 120, 1.0);
        record_assist_bot_tps(&dir, 6400, 0.01);
        let snap = load_dual_tps(&dir);
        assert!(snap.rwkv_ema_tps > 100.0 && snap.rwkv_samples == 1);
        assert!(snap.bot_ema_tps > 100_000.0 && snap.bot_samples == 1);
        assert_eq!(format_tps(0.0), "--");
        assert_eq!(format_tps(123.4), "123.4 t/s");
        assert_eq!(format_tps(45_200.0), "45.2k t/s");
        assert_eq!(format_tps(2_500_000.0), "2.50M t/s");
        let _ = fs::remove_dir_all(&dir);
    }
}
