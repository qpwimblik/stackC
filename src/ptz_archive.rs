//! `.ptz` ("Poly-Trit-Zip") High-Ratio Solid & Adaptive Archiver (`PTZ2` + `PTZ1` compat).
//!
//! Powered by the `stackC` compression & integrity engine:
//! - Content-aware solid block grouping (`Exec` / `Text` / `Data` / `BMP` / `Precomp`)
//! - Whole-file SHA-256 deduplication across folders & nested subdirectories
//! - Bijective domain pre-filters (`BCJ-x86+Jcc`, `Paeth-BMP`, `Poly4-BMP`, `StrideDelta`, `Poly4-Delta`)
//! - 9 adaptive codecs: `Stored`, `LZSS`, `rANS`, `LZSS+rANS`, `Delta+rANS`, `Poly4+Delta+rANS`,
//!   `PTZ-LZ2` (long-window 3-rep-offset split-stream), `PTZ-BWT` (`SA-IS` + `MTF` + range coder),
//!   and `PTZ-CM` (5-model logistic context mixing + hash-match bitwise range coder)
//! - Multi-core `ParallelPool::par_for` solid-block compression, verification & extraction
//! - Zip-Slip traversal validation + per-block/per-file SHA-256 + whole-archive tamper seal.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Instant, UNIX_EPOCH};

use crate::dos_zpt::{poly4_delta_decode, poly4_delta_encode, validate_zpt_rel_path};
use crate::ecstatica_core::ParallelPool;
use crate::ptz_codecs::{
    ptz_apply_filter, ptz_bwt_decode, ptz_bwt_encode, ptz_cm_decode, ptz_cm_encode,
    ptz_crans_decode, ptz_crans_encode, ptz_detect_candidate_filters, ptz_is_high_entropy,
    ptz_lz2_decode, ptz_lz2_encode, ptz_o1rans_encode, ptz_undo_filter, PtzFilter,
    PTZ_MAX_CODEC_RAW,
};
use crate::sae::sc_sae_rt::{
    lzss_compress, lzss_decompress, rans_compress, rans_decompress, sha256_bytes,
};

pub const PTZ_MAGIC: &[u8; 8] = b"PTZ1\0\x01\0\0";
pub const PTZ2_MAGIC: &[u8; 8] = b"PTZ2\0\x02\0\0";
pub const PTZ_VERSION: u32 = 1;
pub const PTZ2_VERSION: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PtzCodec {
    Stored = 0,
    Lzss = 1,
    Rans = 2,
    LzssRans = 3,
    DeltaRans = 4,
    Poly4DeltaRans = 5,
    Lz2SplitRans = 6,
    BwtMtfRans = 7,
    ContextMixRc = 8,
}

impl PtzCodec {
    pub fn codec_from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Stored),
            1 => Some(Self::Lzss),
            2 => Some(Self::Rans),
            3 => Some(Self::LzssRans),
            4 => Some(Self::DeltaRans),
            5 => Some(Self::Poly4DeltaRans),
            6 => Some(Self::Lz2SplitRans),
            7 => Some(Self::BwtMtfRans),
            8 => Some(Self::ContextMixRc),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Stored => "Stored",
            Self::Lzss => "LZSS",
            Self::Rans => "rANS",
            Self::LzssRans => "LZSS+rANS",
            Self::DeltaRans => "Delta+rANS",
            Self::Poly4DeltaRans => "Poly4+Delta+rANS",
            Self::Lz2SplitRans => "PTZ-LZ2",
            Self::BwtMtfRans => "PTZ-BWT",
            Self::ContextMixRc => "PTZ-CM",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtzLevel {
    Fast,
    Balanced,
    Ultra,
    Max,
}

impl PtzLevel {
    pub fn level_from_name(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "fast" | "1" => Self::Fast,
            "balanced" | "normal" | "default" | "2" => Self::Balanced,
            "max" | "extreme" | "4" => Self::Max,
            _ => Self::Ultra,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Balanced => "balanced",
            Self::Ultra => "ultra",
            Self::Max => "max",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Self::Fast => "Fast: 512KB PTZ-LZ2 + instant pre-filters (beats standard ZIP)",
            Self::Balanced => "Balanced: 2MB solid blocks + Lazy PTZ-LZ2 + SA-IS PTZ-BWT",
            Self::Ultra => "Ultra: 2MB solid blocks + BWT + 5-Model Context Mixing (beats Zstd/Bz2/XZ)",
            Self::Max => "Max: 4MB solid blocks + deep CM + exhaustive filter sweep (maximum ratio)",
        }
    }
}

pub struct PtzProgress {
    pub blocks_done: AtomicUsize,
    pub blocks_total: AtomicUsize,
    pub bytes_done: AtomicUsize,
    pub bytes_total: AtomicUsize,
    phase: Mutex<String>,
}

impl Default for PtzProgress {
    fn default() -> Self {
        Self::new()
    }
}

impl PtzProgress {
    pub fn new() -> Self {
        Self {
            blocks_done: AtomicUsize::new(0),
            blocks_total: AtomicUsize::new(0),
            bytes_done: AtomicUsize::new(0),
            bytes_total: AtomicUsize::new(0),
            phase: Mutex::new("Preparing...".into()),
        }
    }

    pub fn set_phase(&self, msg: &str) {
        if let Ok(mut g) = self.phase.lock() {
            *g = msg.to_string();
        }
    }

    pub fn phase(&self) -> String {
        self.phase.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn fraction(&self) -> f32 {
        let bt = self.bytes_total.load(Ordering::Relaxed);
        let bd = self.bytes_done.load(Ordering::Relaxed);
        if bt > 0 {
            return ((bd as f32) / (bt as f32)).clamp(0.0, 1.0);
        }
        let tot = self.blocks_total.load(Ordering::Relaxed);
        let dn = self.blocks_done.load(Ordering::Relaxed);
        if tot > 0 {
            ((dn as f32) / (tot as f32)).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

#[derive(Clone, Debug)]
pub struct PtzBlobMeta {
    pub codec: PtzCodec,
    pub filter: PtzFilter,
    pub raw_len: usize,
    pub comp_len: usize,
    pub sha256: [u8; 32],
    pub data_off: usize,
}

#[derive(Clone, Debug)]
pub struct PtzEntry {
    pub rel_path: String,
    pub is_dir: bool,
    pub blob_id: u32,
    pub block_off: usize,
    pub raw_len: usize,
    pub comp_len: usize,
    pub codec: PtzCodec,
    pub filter: PtzFilter,
    pub file_sha256: [u8; 32],
    pub mtime: u64,
}

#[derive(Clone, Debug)]
pub struct PtzArchiveReport {
    pub comment: String,
    pub format_ver: u32,
    pub file_count: usize,
    pub dir_count: usize,
    pub unique_blobs: usize,
    pub solid_blocks: usize,
    pub dedup_saved_bytes: usize,
    pub total_raw_bytes: usize,
    pub archive_bytes: usize,
    pub ratio: f64,
    pub saved_pct: f64,
    pub codec_counts: [usize; 9],
    pub filter_counts: [usize; 9],
    pub seal_ok: bool,
    pub elapsed_ms: f64,
    pub entries: Vec<PtzEntry>,
}

pub fn ptz_validate_rel_path(rel: &str) -> Result<String, String> {
    validate_zpt_rel_path(rel)
}

fn ptz_delta_only_encode(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut prev = 0u8;
    for &b in raw {
        out.push(b.wrapping_sub(prev));
        prev = b;
    }
    out
}

fn ptz_delta_only_decode(enc: &[u8], raw_len: usize) -> Result<Vec<u8>, String> {
    if enc.len() != raw_len {
        return Err(format!("delta length mismatch: {} != {}", enc.len(), raw_len));
    }
    let mut out = Vec::with_capacity(raw_len);
    let mut prev = 0u8;
    for &d in enc {
        prev = prev.wrapping_add(d);
        out.push(prev);
    }
    Ok(out)
}

pub fn ptz_compress_blob(raw: &[u8], level: PtzLevel) -> (PtzCodec, Vec<u8>) {
    if raw.is_empty() {
        return (PtzCodec::Stored, Vec::new());
    }
    let mut best_codec = PtzCodec::Stored;
    let mut best = raw.to_vec();
    let mut try_pick = |codec: PtzCodec, cand: Vec<u8>| {
        if !cand.is_empty() && cand.len() < best.len() {
            best_codec = codec;
            best = cand;
        }
    };

    let lz = lzss_compress(raw);
    try_pick(PtzCodec::Lzss, lz.clone());
    try_pick(PtzCodec::Rans, rans_compress(raw));

    if level == PtzLevel::Fast {
        try_pick(PtzCodec::Lz2SplitRans, ptz_lz2_encode(raw, 0));
        return (best_codec, best);
    }

    try_pick(PtzCodec::LzssRans, rans_compress(&lz));
    let dl = ptz_delta_only_encode(raw);
    try_pick(PtzCodec::DeltaRans, rans_compress(&dl));
    try_pick(PtzCodec::Lz2SplitRans, ptz_lz2_encode(raw, 1));
    if raw.len() <= 2 * 1024 * 1024 {
        try_pick(PtzCodec::BwtMtfRans, ptz_bwt_encode(raw));
    }

    if matches!(level, PtzLevel::Ultra | PtzLevel::Max) {
        let pd = poly4_delta_encode(raw);
        try_pick(PtzCodec::Poly4DeltaRans, rans_compress(&pd));
        if raw.len() <= 1024 * 1024 {
            try_pick(PtzCodec::ContextMixRc, ptz_cm_encode(raw));
        }
    }

    (best_codec, best)
}

pub fn ptz_decompress_blob_filtered(
    codec: PtzCodec,
    filter: PtzFilter,
    comp: &[u8],
    raw_len: usize,
) -> Result<Vec<u8>, String> {
    if raw_len > PTZ_MAX_CODEC_RAW {
        return Err(format!("ptz block raw_len {} exceeds cap", raw_len));
    }
    if raw_len == 0 && comp.is_empty() {
        return Ok(Vec::new());
    }
    let dec_cap = raw_len.saturating_add(4096).min(PTZ_MAX_CODEC_RAW);
    let stage = match codec {
        PtzCodec::Stored => comp.to_vec(),
        PtzCodec::Lzss => lzss_decompress(comp, dec_cap)?,
        PtzCodec::Rans => {
            if comp.len() >= 4 && &comp[..4] == b"CRN1" {
                ptz_crans_decode(comp, dec_cap)?
            } else if comp.len() >= 4 && &comp[..4] == b"O1R1" {
                crate::ptz_codecs::ptz_o1rans_decode(comp, dec_cap)?
            } else {
                rans_decompress(comp, dec_cap)?
            }
        }
        PtzCodec::LzssRans => {
            let max_lz = dec_cap.saturating_mul(2).max(256).min(PTZ_MAX_CODEC_RAW);
            let lz = rans_decompress(comp, max_lz)?;
            lzss_decompress(&lz, dec_cap)?
        }
        PtzCodec::DeltaRans => {
            let dl = rans_decompress(comp, dec_cap)?;
            ptz_delta_only_decode(&dl, raw_len)?
        }
        PtzCodec::Poly4DeltaRans => {
            let pd = rans_decompress(comp, dec_cap)?;
            poly4_delta_decode(&pd, raw_len)?
        }
        PtzCodec::Lz2SplitRans => ptz_lz2_decode(comp, dec_cap)?,
        PtzCodec::BwtMtfRans => ptz_bwt_decode(comp, dec_cap)?,
        PtzCodec::ContextMixRc => ptz_cm_decode(comp, dec_cap)?,
    };
    let out = ptz_undo_filter(&stage, filter, raw_len)?;
    if out.len() != raw_len {
        return Err(format!("ptz decoded block len {} != {}", out.len(), raw_len));
    }
    Ok(out)
}

pub fn ptz_decompress_blob(codec: PtzCodec, comp: &[u8], raw_len: usize) -> Result<Vec<u8>, String> {
    ptz_decompress_blob_filtered(codec, PtzFilter::None, comp, raw_len)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PtzContentClass {
    Precomp,
    Bmp,
    Exec,
    Text,
    Data,
}

fn ptz_ext_of(rel: &str) -> String {
    Path::new(rel)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default()
}

fn ptz_classify_file(rel: &str, raw: &[u8]) -> PtzContentClass {
    let ext = ptz_ext_of(rel);
    if matches!(
        ext.as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "mp4" | "mkv" | "mp3" | "ogg" | "flac"
            | "zip" | "7z" | "gz" | "xz" | "zst" | "bz2" | "rar" | "ptz" | "zpt"
    ) || ptz_is_high_entropy(raw)
    {
        return PtzContentClass::Precomp;
    }
    if ext == "bmp" || (raw.len() >= 54 && &raw[..2] == b"BM") {
        return PtzContentClass::Bmp;
    }
    if matches!(ext.as_str(), "exe" | "dll" | "sys" | "so" | "o" | "obj" | "lib" | "msi")
        || (raw.len() >= 4 && (&raw[..2] == b"MZ" || &raw[..4] == b"\x7FELF"))
    {
        return PtzContentClass::Exec;
    }
    if matches!(
        ext.as_str(),
        "rs" | "c" | "h" | "cpp" | "hpp" | "py" | "js" | "ts" | "json" | "xml" | "html"
            | "css" | "md" | "txt" | "toml" | "yaml" | "yml" | "csv" | "log" | "ini"
            | "cfg" | "ps1" | "bat" | "sh" | "svg"
    ) {
        return PtzContentClass::Text;
    }
    if !raw.is_empty() {
        let samp = &raw[..raw.len().min(512)];
        let ascii_like = samp.iter().filter(|&&b| b == b'\t' || b == b'\n' || b == b'\r' || (32..=126).contains(&b)).count();
        if ascii_like * 10 >= samp.len() * 9 {
            return PtzContentClass::Text;
        }
    }
    PtzContentClass::Data
}

fn ptz_compress_solid_block(
    raw: &[u8],
    class: PtzContentClass,
    level: PtzLevel,
) -> (PtzCodec, PtzFilter, Vec<u8>) {
    if raw.is_empty() {
        return (PtzCodec::Stored, PtzFilter::None, Vec::new());
    }
    let mut best_codec = PtzCodec::Stored;
    let mut best_filter = PtzFilter::None;
    let mut best = raw.to_vec();

    let mut try_pick = |codec: PtzCodec, filter: PtzFilter, cand: Vec<u8>| {
        if !cand.is_empty() && cand.len() < best.len() {
            best_codec = codec;
            best_filter = filter;
            best = cand;
        }
    };

    if class == PtzContentClass::Precomp {
        if raw.len() <= 256 * 1024 {
            try_pick(PtzCodec::Rans, PtzFilter::None, ptz_crans_encode(raw));
        }
        return (best_codec, best_filter, best);
    }

    if level == PtzLevel::Fast {
        let fast_filter = match class {
            PtzContentClass::Bmp => PtzFilter::BmpPaethPlane,
            PtzContentClass::Exec => PtzFilter::BcjX86,
            _ => PtzFilter::None,
        };
        if fast_filter != PtzFilter::None {
            if let Some(fbuf) = ptz_apply_filter(raw, fast_filter) {
                try_pick(PtzCodec::Lz2SplitRans, fast_filter, ptz_lz2_encode(&fbuf, 0));
            }
        }
        try_pick(PtzCodec::Lz2SplitRans, PtzFilter::None, ptz_lz2_encode(raw, 0));
        if raw.len() < 8192 {
            try_pick(PtzCodec::Lzss, PtzFilter::None, lzss_compress(raw));
            try_pick(PtzCodec::Rans, PtzFilter::None, ptz_crans_encode(raw));
        }
        return (best_codec, best_filter, best);
    }

    let deep = matches!(level, PtzLevel::Ultra | PtzLevel::Max);
    let mut filters = ptz_detect_candidate_filters(raw, deep);
    if level == PtzLevel::Max && class == PtzContentClass::Data && !filters.contains(&PtzFilter::Delta1) {
        filters.push(PtzFilter::Delta1);
    }
    let lz_depth = match level {
        PtzLevel::Balanced => 1,
        PtzLevel::Ultra | PtzLevel::Max => 2,
        PtzLevel::Fast => 0,
    };
    let cm_limit = match level {
        PtzLevel::Ultra => {
            if matches!(class, PtzContentClass::Bmp | PtzContentClass::Text | PtzContentClass::Exec) {
                2 * 1024 * 1024 + 512 * 1024
            } else {
                1024 * 1024
            }
        }
        PtzLevel::Max => 4 * 1024 * 1024,
        _ => 0,
    };

    for filter in filters {
        let Some(fbuf) = ptz_apply_filter(raw, filter) else {
            continue;
        };
        if fbuf.len() < 16384 {
            try_pick(PtzCodec::Rans, filter, ptz_crans_encode(&fbuf));
            if let Some(o1) = ptz_o1rans_encode(&fbuf) {
                try_pick(PtzCodec::Rans, filter, o1);
            }
            if filter == PtzFilter::None {
                let lz = lzss_compress(raw);
                try_pick(PtzCodec::Lzss, PtzFilter::None, lz.clone());
                try_pick(PtzCodec::LzssRans, PtzFilter::None, rans_compress(&lz));
            }
        }

        let lz2 = ptz_lz2_encode(&fbuf, lz_depth);
        try_pick(PtzCodec::Lz2SplitRans, filter, lz2);

        if fbuf.len() <= 4 * 1024 * 1024 && fbuf.len() >= 128 {
            try_pick(PtzCodec::BwtMtfRans, filter, ptz_bwt_encode(&fbuf));
        }

        let allow_cm = match level {
            PtzLevel::Ultra => {
                // In Ultra, run CM only on the natural filter (or raw) to keep latency crisp while beating XZ.
                filter == PtzFilter::None
                    || matches!(filter, PtzFilter::BmpPaethPlane | PtzFilter::BcjX86 | PtzFilter::Delta1 | PtzFilter::StrideDelta4)
            }
            PtzLevel::Max => true,
            _ => false,
        };
        if allow_cm && fbuf.len() <= cm_limit && fbuf.len() >= 64 {
            try_pick(PtzCodec::ContextMixRc, filter, ptz_cm_encode(&fbuf));
        }
    }

    (best_codec, best_filter, best)
}

fn ptz_file_mtime(path: &Path) -> u64 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

struct StagedSourceItem {
    rel_path: String,
    is_dir: bool,
    raw: Vec<u8>,
    mtime: u64,
}

fn ptz_collect_folder(
    cur_dir: &Path,
    rel_prefix: &str,
    out: &mut BTreeMap<String, StagedSourceItem>,
) -> Result<(), String> {
    let rd = fs::read_dir(cur_dir).map_err(|e| format!("read_dir {}: {}", cur_dir.display(), e))?;
    let mut children: Vec<(PathBuf, bool)> = rd
        .flatten()
        .filter_map(|e| {
            let ft = e.file_type().ok()?;
            if ft.is_symlink() {
                return None;
            }
            Some((e.path(), ft.is_dir()))
        })
        .collect();
    children.sort_by(|a, b| a.0.cmp(&b.0));
    if children.is_empty() {
        if let Ok(clean) = ptz_validate_rel_path(rel_prefix) {
            out.entry(clean.clone()).or_insert(StagedSourceItem {
                rel_path: clean,
                is_dir: true,
                raw: Vec::new(),
                mtime: ptz_file_mtime(cur_dir),
            });
        }
        return Ok(());
    }
    for (ch, is_dir) in children {
        let name = ch.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name.is_empty() {
            continue;
        }
        let child_rel = format!("{}/{}", rel_prefix, name);
        if is_dir {
            ptz_collect_folder(&ch, &child_rel, out)?;
        } else if ch.is_file() {
            let clean = ptz_validate_rel_path(&child_rel)?;
            let raw = fs::read(&ch).map_err(|e| format!("read {}: {}", ch.display(), e))?;
            out.insert(
                clean.clone(),
                StagedSourceItem {
                    rel_path: clean,
                    is_dir: false,
                    raw,
                    mtime: ptz_file_mtime(&ch),
                },
            );
        }
    }
    Ok(())
}

fn ptz_collect_inputs(inputs: &[PathBuf]) -> Result<Vec<StagedSourceItem>, String> {
    if inputs.is_empty() {
        return Err("no input files or folders provided".into());
    }
    let mut by_rel: BTreeMap<String, StagedSourceItem> = BTreeMap::new();
    for inp in inputs {
        if !inp.exists() {
            return Err(format!("input path does not exist: {}", inp.display()));
        }
        let base = inp
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("cannot determine filename for {}", inp.display()))?;
        if inp.is_dir() {
            ptz_collect_folder(inp, base, &mut by_rel)?;
        } else if inp.is_file() {
            let clean = ptz_validate_rel_path(base)?;
            let raw = fs::read(inp).map_err(|e| format!("read {}: {}", inp.display(), e))?;
            by_rel.insert(
                clean.clone(),
                StagedSourceItem {
                    rel_path: clean,
                    is_dir: false,
                    raw,
                    mtime: ptz_file_mtime(inp),
                },
            );
        }
    }
    if by_rel.is_empty() {
        return Err("input folders contain no packable files or subdirectories".into());
    }
    Ok(by_rel.into_values().collect())
}

pub fn ptz_compress_inputs(
    inputs: &[PathBuf],
    out_ptz: &Path,
    level: PtzLevel,
    comment: &str,
    pool: &ParallelPool,
) -> Result<PtzArchiveReport, String> {
    ptz_compress_inputs_with_progress(inputs, out_ptz, level, comment, pool, None)
}

pub fn ptz_compress_inputs_with_progress(
    inputs: &[PathBuf],
    out_ptz: &Path,
    level: PtzLevel,
    comment: &str,
    pool: &ParallelPool,
    progress: Option<&PtzProgress>,
) -> Result<PtzArchiveReport, String> {
    let t0 = Instant::now();
    if let Some(p) = progress {
        p.set_phase("Scanning files & deduplicating...");
    }
    let staged = ptz_collect_inputs(inputs)?;

    struct UniqueFile {
        raw: Vec<u8>,
        sha: [u8; 32],
        class: PtzContentClass,
        sort_key: String,
    }

    let mut hash_to_uid: HashMap<[u8; 32], usize> = HashMap::new();
    let mut unique_files: Vec<UniqueFile> = Vec::new();
    let mut staged_uid: Vec<Option<usize>> = vec![None; staged.len()];
    let mut file_count = 0usize;
    let mut dir_count = 0usize;
    let mut total_raw_bytes = 0usize;
    let mut unique_raw_bytes = 0usize;

    for (idx, item) in staged.iter().enumerate() {
        if item.is_dir {
            dir_count += 1;
            continue;
        }
        file_count += 1;
        total_raw_bytes = total_raw_bytes.saturating_add(item.raw.len());
        let h = sha256_bytes(&item.raw);
        let uid = if let Some(&existing) = hash_to_uid.get(&h) {
            existing
        } else {
            let uid = unique_files.len();
            unique_raw_bytes = unique_raw_bytes.saturating_add(item.raw.len());
            let class = ptz_classify_file(&item.rel_path, &item.raw);
            let ext = ptz_ext_of(&item.rel_path);
            let sort_key = format!("{}|{}", ext, item.rel_path);
            hash_to_uid.insert(h, uid);
            unique_files.push(UniqueFile {
                raw: item.raw.clone(),
                sha: h,
                class,
                sort_key,
            });
            uid
        };
        staged_uid[idx] = Some(uid);
    }

    let mut order: Vec<usize> = (0..unique_files.len()).collect();
    order.sort_by(|&a, &b| {
        unique_files[a]
            .class
            .cmp(&unique_files[b].class)
            .then_with(|| unique_files[a].sort_key.cmp(&unique_files[b].sort_key))
    });

    let block_target = match level {
        PtzLevel::Fast => 1024 * 1024usize,
        PtzLevel::Balanced | PtzLevel::Ultra => 2 * 1024 * 1024usize,
        PtzLevel::Max => 4 * 1024 * 1024usize,
    };

    struct SolidJob {
        class: PtzContentClass,
        raw: Vec<u8>,
        sha: [u8; 32],
    }
    let mut blocks: Vec<SolidJob> = Vec::new();
    let mut uid_loc: Vec<(u32, usize)> = vec![(0, 0); unique_files.len()];

    let mut cur_class = PtzContentClass::Precomp;
    let mut cur_buf: Vec<u8> = Vec::new();
    let mut has_open = false;

    let flush_cur = |blocks: &mut Vec<SolidJob>, buf: &mut Vec<u8>, cls: PtzContentClass| {
        let raw = std::mem::take(buf);
        let sha = sha256_bytes(&raw);
        blocks.push(SolidJob { class: cls, raw, sha });
    };

    for uid in order {
        let uf = &unique_files[uid];
        if uf.raw.len() > PTZ_MAX_CODEC_RAW {
            return Err(format!(
                "file exceeds PTZ single-block limit ({} > {} bytes); split file or use ARKZ v2",
                uf.raw.len(),
                PTZ_MAX_CODEC_RAW
            ));
        }
        if matches!(uf.class, PtzContentClass::Precomp | PtzContentClass::Bmp)
            || uf.raw.len() >= block_target
        {
            if has_open {
                flush_cur(&mut blocks, &mut cur_buf, cur_class);
                has_open = false;
            }
            let bid = blocks.len() as u32;
            uid_loc[uid] = (bid, 0);
            blocks.push(SolidJob {
                class: uf.class,
                raw: uf.raw.clone(),
                sha: uf.sha,
            });
            continue;
        }
        if has_open && (cur_class != uf.class || cur_buf.len() + uf.raw.len() > block_target) {
            flush_cur(&mut blocks, &mut cur_buf, cur_class);
            has_open = false;
        }
        if !has_open {
            cur_class = uf.class;
            has_open = true;
        }
        let bid = blocks.len() as u32;
        let off = cur_buf.len();
        uid_loc[uid] = (bid, off);
        cur_buf.extend_from_slice(&uf.raw);
    }
    if has_open {
        flush_cur(&mut blocks, &mut cur_buf, cur_class);
    }

    if let Some(p) = progress {
        p.blocks_total.store(blocks.len(), Ordering::Relaxed);
        p.blocks_done.store(0, Ordering::Relaxed);
        p.bytes_total.store(unique_raw_bytes.max(1), Ordering::Relaxed);
        p.bytes_done.store(0, Ordering::Relaxed);
        p.set_phase(&format!(
            "Compressing {} solid block(s) ({})...",
            blocks.len(),
            level.label()
        ));
    }

    let compressed_slots: Vec<Mutex<Option<(PtzCodec, PtzFilter, Vec<u8>)>>> =
        (0..blocks.len()).map(|_| Mutex::new(None)).collect();
    pool.par_for(blocks.len(), 1, |s, e| {
        for bi in s..e {
            let res = ptz_compress_solid_block(&blocks[bi].raw, blocks[bi].class, level);
            if let Ok(mut g) = compressed_slots[bi].lock() {
                *g = Some(res);
            }
            if let Some(p) = progress {
                let done = p.blocks_done.fetch_add(1, Ordering::Relaxed) + 1;
                p.bytes_done.fetch_add(blocks[bi].raw.len(), Ordering::Relaxed);
                p.set_phase(&format!(
                    "Compressing block {}/{} ({})...",
                    done,
                    blocks.len(),
                    level.label()
                ));
            }
        }
    });

    let mut codec_counts = [0usize; 9];
    let mut filter_counts = [0usize; 9];
    let mut block_results: Vec<(PtzCodec, PtzFilter, Vec<u8>, usize, [u8; 32])> =
        Vec::with_capacity(blocks.len());
    for (bi, slot) in compressed_slots.into_iter().enumerate() {
        let (codec, filter, comp) = slot
            .into_inner()
            .ok()
            .flatten()
            .unwrap_or_else(|| (PtzCodec::Stored, PtzFilter::None, blocks[bi].raw.clone()));
        codec_counts[codec as usize] += 1;
        filter_counts[filter as usize] += 1;
        block_results.push((codec, filter, comp, blocks[bi].raw.len(), blocks[bi].sha));
    }

    if let Some(p) = progress {
        p.set_phase("Sealing archive with SHA-256...");
    }
    let c_bytes = comment.as_bytes();
    let mut buf: Vec<u8> = Vec::with_capacity(512 + unique_raw_bytes / 3);
    buf.extend_from_slice(PTZ2_MAGIC);
    buf.extend_from_slice(&PTZ2_VERSION.to_le_bytes());
    buf.extend_from_slice(&(level as u32).to_le_bytes());
    buf.extend_from_slice(&(c_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(c_bytes);
    buf.extend_from_slice(&(block_results.len() as u32).to_le_bytes());
    for (codec, filter, comp, raw_len, sha) in &block_results {
        if *raw_len > PTZ_MAX_CODEC_RAW || *raw_len > u32::MAX as usize || comp.len() > u32::MAX as usize {
            return Err("PTZ block size exceeds format limit".into());
        }
        buf.push(*codec as u8);
        buf.push(*filter as u8);
        buf.extend_from_slice(&(*raw_len as u32).to_le_bytes());
        buf.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        buf.extend_from_slice(sha);
        buf.extend_from_slice(comp);
    }

    let mut entries = Vec::with_capacity(staged.len());
    let mut table_raw = Vec::with_capacity(staged.len() * 64);
    table_raw.extend_from_slice(&(staged.len() as u32).to_le_bytes());
    for (idx, item) in staged.iter().enumerate() {
        let (bid, boff, fsha, codec, filter, comp_share) = if item.is_dir {
            (u32::MAX, 0usize, [0u8; 32], PtzCodec::Stored, PtzFilter::None, 0usize)
        } else {
            let uid = staged_uid[idx].unwrap_or(0);
            let (bid, boff) = uid_loc[uid];
            let br = &block_results[bid as usize];
            let share = if br.3 > 0 {
                ((br.2.len() as u64) * (item.raw.len() as u64) / (br.3 as u64)).max(1) as usize
            } else {
                0
            };
            (bid, boff, unique_files[uid].sha, br.0, br.1, share)
        };
        let pb = item.rel_path.as_bytes();
        table_raw.extend_from_slice(&(pb.len() as u32).to_le_bytes());
        table_raw.extend_from_slice(pb);
        table_raw.push(if item.is_dir { 1 } else { 0 });
        table_raw.extend_from_slice(&bid.to_le_bytes());
        table_raw.extend_from_slice(&(boff as u32).to_le_bytes());
        table_raw.extend_from_slice(&(item.raw.len() as u32).to_le_bytes());
        table_raw.extend_from_slice(&fsha);
        table_raw.extend_from_slice(&item.mtime.to_le_bytes());
        entries.push(PtzEntry {
            rel_path: item.rel_path.clone(),
            is_dir: item.is_dir,
            blob_id: bid,
            block_off: boff,
            raw_len: item.raw.len(),
            comp_len: comp_share,
            codec,
            filter,
            file_sha256: fsha,
            mtime: item.mtime,
        });
    }

    let mut tbl_mode = 0u8;
    let mut tbl_payload = table_raw.clone();
    let lz_tbl = ptz_lz2_encode(&table_raw, 0);
    if lz_tbl.len() < tbl_payload.len() {
        tbl_mode = 1;
        tbl_payload = lz_tbl;
    }
    let cr_tbl = ptz_crans_encode(&table_raw);
    if cr_tbl.len() < tbl_payload.len() {
        tbl_mode = 2;
        tbl_payload = cr_tbl;
    }
    buf.push(tbl_mode);
    buf.extend_from_slice(&(table_raw.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(tbl_payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(&tbl_payload);

    let seal = sha256_bytes(&buf);
    buf.extend_from_slice(&seal);

    if let Some(par) = out_ptz.parent() {
        if !par.as_os_str().is_empty() {
            fs::create_dir_all(par).map_err(|e| format!("mkdir {}: {}", par.display(), e))?;
        }
    }
    fs::write(out_ptz, &buf).map_err(|e| format!("write {}: {}", out_ptz.display(), e))?;

    let archive_bytes = buf.len();
    let dedup_saved_bytes = total_raw_bytes.saturating_sub(unique_raw_bytes);
    let ratio = if archive_bytes > 0 {
        (total_raw_bytes as f64) / (archive_bytes as f64)
    } else {
        1.0
    };
    let saved_pct = if total_raw_bytes > 0 {
        (1.0 - (archive_bytes as f64) / (total_raw_bytes as f64)) * 100.0
    } else {
        0.0
    };
    Ok(PtzArchiveReport {
        comment: comment.to_string(),
        format_ver: PTZ2_VERSION,
        file_count,
        dir_count,
        unique_blobs: unique_files.len(),
        solid_blocks: block_results.len(),
        dedup_saved_bytes,
        total_raw_bytes,
        archive_bytes,
        ratio,
        saved_pct,
        codec_counts,
        filter_counts,
        seal_ok: true,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        entries,
    })
}

struct ParsedPtz {
    format_ver: u32,
    raw: Vec<u8>,
    comment: String,
    blobs: Vec<PtzBlobMeta>,
    entries: Vec<PtzEntry>,
    codec_counts: [usize; 9],
    filter_counts: [usize; 9],
    seal_ok: bool,
}

fn ptz_rd_u32(b: &[u8], off: &mut usize) -> Result<u32, String> {
    let s = b.get(*off..*off + 4).ok_or_else(|| "truncated u32 in .ptz".to_string())?;
    *off += 4;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn ptz_rd_u64(b: &[u8], off: &mut usize) -> Result<u64, String> {
    let s = b.get(*off..*off + 8).ok_or_else(|| "truncated u64 in .ptz".to_string())?;
    *off += 8;
    Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn parse_ptz_v1_body(
    raw: Vec<u8>,
    seal_ok: bool,
) -> Result<ParsedPtz, String> {
    let body_end = raw.len() - 32;
    let payload = &raw[..body_end];
    let mut off = 8usize;
    let ver = ptz_rd_u32(payload, &mut off)?;
    if ver != PTZ_VERSION {
        return Err(format!("unsupported PTZ1 version {}", ver));
    }
    let _level_flag = ptz_rd_u32(payload, &mut off)?;
    let clen = ptz_rd_u32(payload, &mut off)? as usize;
    let cslice = payload.get(off..off + clen).ok_or_else(|| "bad comment slice".to_string())?;
    off += clen;
    let comment = String::from_utf8_lossy(cslice).into_owned();

    let blob_cnt = ptz_rd_u32(payload, &mut off)? as usize;
    let mut blobs = Vec::with_capacity(blob_cnt.min(65536));
    let mut codec_counts = [0usize; 9];
    let mut filter_counts = [0usize; 9];
    for _ in 0..blob_cnt {
        let cb = *payload.get(off).ok_or_else(|| "truncated blob codec".to_string())?;
        off += 1;
        let codec = PtzCodec::codec_from_u8(cb).ok_or_else(|| format!("unknown codec {}", cb))?;
        let raw_len = ptz_rd_u32(payload, &mut off)? as usize;
        let comp_len = ptz_rd_u32(payload, &mut off)? as usize;
        let sha_s = payload.get(off..off + 32).ok_or_else(|| "truncated blob sha".to_string())?;
        off += 32;
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(sha_s);
        let data_off = off;
        if off.checked_add(comp_len).map(|e| e > payload.len()).unwrap_or(true) {
            return Err("blob payload extends past archive".into());
        }
        off += comp_len;
        codec_counts[codec as usize] += 1;
        filter_counts[0] += 1;
        blobs.push(PtzBlobMeta {
            codec,
            filter: PtzFilter::None,
            raw_len,
            comp_len,
            sha256,
            data_off,
        });
    }

    let ent_cnt = ptz_rd_u32(payload, &mut off)? as usize;
    let mut entries = Vec::with_capacity(ent_cnt.min(65536));
    for _ in 0..ent_cnt {
        let plen = ptz_rd_u32(payload, &mut off)? as usize;
        let pslice = payload.get(off..off + plen).ok_or_else(|| "bad entry path".to_string())?;
        off += plen;
        let raw_str = String::from_utf8(pslice.to_vec()).map_err(|e| format!("utf8 path: {}", e))?;
        let rel_path = ptz_validate_rel_path(&raw_str)?;
        let is_dir = *payload.get(off).ok_or_else(|| "missing is_dir".to_string())? != 0;
        off += 1;
        let blob_id = ptz_rd_u32(payload, &mut off)?;
        let raw_len = ptz_rd_u32(payload, &mut off)? as usize;
        let mtime = ptz_rd_u64(payload, &mut off)?;
        let (codec, comp_len, fsha) = if is_dir {
            (PtzCodec::Stored, 0, [0u8; 32])
        } else {
            let b = blobs.get(blob_id as usize).ok_or_else(|| format!("invalid blob_id {}", blob_id))?;
            (b.codec, b.comp_len, b.sha256)
        };
        entries.push(PtzEntry {
            rel_path,
            is_dir,
            blob_id,
            block_off: 0,
            raw_len,
            comp_len,
            codec,
            filter: PtzFilter::None,
            file_sha256: fsha,
            mtime,
        });
    }

    Ok(ParsedPtz {
        format_ver: 1,
        raw,
        comment,
        blobs,
        entries,
        codec_counts,
        filter_counts,
        seal_ok,
    })
}

fn parse_ptz_v2_body(raw: Vec<u8>, seal_ok: bool) -> Result<ParsedPtz, String> {
    if !seal_ok {
        return Err("PTZ2 archive SHA-256 seal mismatch (refusing to decode untrusted header)".into());
    }
    let body_end = raw.len() - 32;
    let payload = &raw[..body_end];
    let mut off = 8usize;
    let ver = ptz_rd_u32(payload, &mut off)?;
    if ver != PTZ2_VERSION {
        return Err(format!("unsupported PTZ2 version {}", ver));
    }
    let _level_flag = ptz_rd_u32(payload, &mut off)?;
    let clen = ptz_rd_u32(payload, &mut off)? as usize;
    let cslice = payload.get(off..off + clen).ok_or_else(|| "bad comment slice".to_string())?;
    off += clen;
    let comment = String::from_utf8_lossy(cslice).into_owned();

    let block_cnt = ptz_rd_u32(payload, &mut off)? as usize;
    let mut blobs = Vec::with_capacity(block_cnt.min(65536));
    let mut codec_counts = [0usize; 9];
    let mut filter_counts = [0usize; 9];
    for _ in 0..block_cnt {
        let cb = *payload.get(off).ok_or_else(|| "truncated block codec".to_string())?;
        let fb = *payload.get(off + 1).ok_or_else(|| "truncated block filter".to_string())?;
        off += 2;
        let codec = PtzCodec::codec_from_u8(cb).ok_or_else(|| format!("unknown codec {}", cb))?;
        let filter = PtzFilter::ptz_filter_from_u8(fb).ok_or_else(|| format!("unknown filter {}", fb))?;
        let raw_len = ptz_rd_u32(payload, &mut off)? as usize;
        let comp_len = ptz_rd_u32(payload, &mut off)? as usize;
        let sha_s = payload.get(off..off + 32).ok_or_else(|| "truncated block sha".to_string())?;
        off += 32;
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(sha_s);
        let data_off = off;
        if off.checked_add(comp_len).map(|e| e > payload.len()).unwrap_or(true) {
            return Err("solid block payload extends past archive".into());
        }
        off += comp_len;
        codec_counts[codec as usize] += 1;
        filter_counts[filter as usize] += 1;
        blobs.push(PtzBlobMeta {
            codec,
            filter,
            raw_len,
            comp_len,
            sha256,
            data_off,
        });
    }

    let tbl_mode = *payload.get(off).ok_or_else(|| "missing table mode".to_string())?;
    off += 1;
    let tbl_raw_len = ptz_rd_u32(payload, &mut off)? as usize;
    const PTZ2_MAX_TBL_RAW: usize = 64 * 1024 * 1024;
    if tbl_raw_len > PTZ2_MAX_TBL_RAW {
        return Err(format!("PTZ2 entry table raw_len exceeds limit: {tbl_raw_len}"));
    }
    let tbl_comp_len = ptz_rd_u32(payload, &mut off)? as usize;
    let tbl_end = off
        .checked_add(tbl_comp_len)
        .ok_or_else(|| "PTZ2 entry table offset overflow".to_string())?;
    let tbl_slice = payload
        .get(off..tbl_end)
        .ok_or_else(|| "truncated PTZ2 entry table".to_string())?;
    let table_raw = match tbl_mode {
        0 => tbl_slice.to_vec(),
        1 => ptz_lz2_decode(tbl_slice, tbl_raw_len)?,
        2 => ptz_crans_decode(tbl_slice, tbl_raw_len)?,
        _ => return Err(format!("unknown PTZ2 table codec {}", tbl_mode)),
    };

    let mut toff = 0usize;
    let ent_cnt = ptz_rd_u32(&table_raw, &mut toff)? as usize;
    let mut entries = Vec::with_capacity(ent_cnt.min(131072));
    for _ in 0..ent_cnt {
        let plen = ptz_rd_u32(&table_raw, &mut toff)? as usize;
        let pslice = table_raw.get(toff..toff + plen).ok_or_else(|| "bad PTZ2 path".to_string())?;
        toff += plen;
        let raw_str = String::from_utf8(pslice.to_vec()).map_err(|e| format!("utf8 path: {}", e))?;
        let rel_path = ptz_validate_rel_path(&raw_str)?;
        let is_dir = *table_raw.get(toff).ok_or_else(|| "missing is_dir".to_string())? != 0;
        toff += 1;
        let block_id = ptz_rd_u32(&table_raw, &mut toff)?;
        let block_off = ptz_rd_u32(&table_raw, &mut toff)? as usize;
        let raw_len = ptz_rd_u32(&table_raw, &mut toff)? as usize;
        let sha_s = table_raw.get(toff..toff + 32).ok_or_else(|| "missing file sha".to_string())?;
        toff += 32;
        let mut file_sha256 = [0u8; 32];
        file_sha256.copy_from_slice(sha_s);
        let mtime = ptz_rd_u64(&table_raw, &mut toff)?;
        let (codec, filter, comp_len) = if is_dir {
            (PtzCodec::Stored, PtzFilter::None, 0)
        } else {
            let b = blobs.get(block_id as usize).ok_or_else(|| format!("invalid block_id {}", block_id))?;
            if block_off.checked_add(raw_len).map(|e| e > b.raw_len).unwrap_or(true) {
                return Err("entry slice outside solid block".into());
            }
            let share = if b.raw_len > 0 {
                ((b.comp_len as u64) * (raw_len as u64) / (b.raw_len as u64)).max(1) as usize
            } else {
                0
            };
            (b.codec, b.filter, share)
        };
        entries.push(PtzEntry {
            rel_path,
            is_dir,
            blob_id: block_id,
            block_off,
            raw_len,
            comp_len,
            codec,
            filter,
            file_sha256,
            mtime,
        });
    }

    Ok(ParsedPtz {
        format_ver: 2,
        raw,
        comment,
        blobs,
        entries,
        codec_counts,
        filter_counts,
        seal_ok,
    })
}

fn parse_ptz_bytes(raw: Vec<u8>) -> Result<ParsedPtz, String> {
    if raw.len() < 48 {
        return Err("invalid .ptz file (too short)".into());
    }
    let body_end = raw.len() - 32;
    let seal_ok = sha256_bytes(&raw[..body_end]) == raw[body_end..];
    if &raw[..8] == PTZ_MAGIC {
        parse_ptz_v1_body(raw, seal_ok)
    } else if &raw[..8] == PTZ2_MAGIC {
        parse_ptz_v2_body(raw, seal_ok)
    } else {
        Err("invalid .ptz header (expected PTZ1 or PTZ2 magic)".into())
    }
}

fn build_ptz_report(parsed: &ParsedPtz, archive_bytes: usize, elapsed_ms: f64) -> PtzArchiveReport {
    let mut total_raw_bytes = 0usize;
    let mut file_count = 0usize;
    let mut dir_count = 0usize;
    let mut unique_hashes = std::collections::HashSet::new();
    for e in &parsed.entries {
        if e.is_dir {
            dir_count += 1;
        } else {
            file_count += 1;
            total_raw_bytes = total_raw_bytes.saturating_add(e.raw_len);
            unique_hashes.insert(e.file_sha256);
        }
    }
    let solid_raw: usize = parsed.blobs.iter().map(|b| b.raw_len).sum();
    let dedup_saved_bytes = total_raw_bytes.saturating_sub(solid_raw);
    let ratio = if archive_bytes > 0 {
        (total_raw_bytes as f64) / (archive_bytes as f64)
    } else {
        1.0
    };
    let saved_pct = if total_raw_bytes > 0 {
        (1.0 - (archive_bytes as f64) / (total_raw_bytes as f64)) * 100.0
    } else {
        0.0
    };
    PtzArchiveReport {
        comment: parsed.comment.clone(),
        format_ver: parsed.format_ver,
        file_count,
        dir_count,
        unique_blobs: unique_hashes.len(),
        solid_blocks: parsed.blobs.len(),
        dedup_saved_bytes,
        total_raw_bytes,
        archive_bytes,
        ratio,
        saved_pct,
        codec_counts: parsed.codec_counts,
        filter_counts: parsed.filter_counts,
        seal_ok: parsed.seal_ok,
        elapsed_ms,
        entries: parsed.entries.clone(),
    }
}

pub fn ptz_inspect_archive(path: &Path) -> Result<PtzArchiveReport, String> {
    let t0 = Instant::now();
    let raw = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let archive_bytes = raw.len();
    let parsed = parse_ptz_bytes(raw)?;
    Ok(build_ptz_report(&parsed, archive_bytes, t0.elapsed().as_secs_f64() * 1000.0))
}

fn ptz_decode_needed_blocks(
    parsed: &ParsedPtz,
    needed_ids: Option<&[bool]>,
    pool: &ParallelPool,
    progress: Option<&PtzProgress>,
) -> Result<Vec<Option<Vec<u8>>>, String> {
    if !parsed.seal_ok {
        return Err("whole-archive SHA-256 seal verification failed (corrupted or tampered)".into());
    }
    let job_ids: Vec<usize> = (0..parsed.blobs.len())
        .filter(|&bi| needed_ids.map(|m| m.get(bi).copied().unwrap_or(false)).unwrap_or(true))
        .collect();
    if let Some(p) = progress {
        p.blocks_total.store(job_ids.len(), Ordering::Relaxed);
        p.blocks_done.store(0, Ordering::Relaxed);
        let tot_b: usize = job_ids.iter().map(|&bi| parsed.blobs[bi].raw_len).sum();
        p.bytes_total.store(tot_b.max(1), Ordering::Relaxed);
        p.bytes_done.store(0, Ordering::Relaxed);
        p.set_phase(&format!("Decoding & verifying {} block(s)...", job_ids.len()));
    }
    let slots: Vec<Mutex<Option<Result<Vec<u8>, String>>>> =
        (0..job_ids.len()).map(|_| Mutex::new(None)).collect();
    pool.par_for(job_ids.len(), 1, |s, e| {
        for ji in s..e {
            let bi = job_ids[ji];
            let b = &parsed.blobs[bi];
            let comp = &parsed.raw[b.data_off..b.data_off + b.comp_len];
            let res = ptz_decompress_blob_filtered(b.codec, b.filter, comp, b.raw_len).and_then(|dec| {
                if dec.len() != b.raw_len {
                    Err(format!("block {} length mismatch", bi))
                } else if sha256_bytes(&dec) != b.sha256 {
                    Err(format!("block {} SHA-256 mismatch", bi))
                } else {
                    Ok(dec)
                }
            });
            if let Ok(mut g) = slots[ji].lock() {
                *g = Some(res);
            }
            if let Some(p) = progress {
                p.blocks_done.fetch_add(1, Ordering::Relaxed);
                p.bytes_done.fetch_add(b.raw_len, Ordering::Relaxed);
            }
        }
    });
    let mut out = vec![None; parsed.blobs.len()];
    for (ji, slot) in slots.into_iter().enumerate() {
        let dec = slot
            .into_inner()
            .ok()
            .flatten()
            .unwrap_or_else(|| Err(format!("missing decoded block {}", job_ids[ji])))?;
        out[job_ids[ji]] = Some(dec);
    }
    Ok(out)
}

pub fn ptz_verify_archive(path: &Path, pool: &ParallelPool) -> Result<PtzArchiveReport, String> {
    ptz_verify_archive_with_progress(path, pool, None)
}

pub fn ptz_verify_archive_with_progress(
    path: &Path,
    pool: &ParallelPool,
    progress: Option<&PtzProgress>,
) -> Result<PtzArchiveReport, String> {
    let t0 = Instant::now();
    let raw = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let archive_bytes = raw.len();
    let parsed = parse_ptz_bytes(raw)?;
    let decoded = ptz_decode_needed_blocks(&parsed, None, pool, progress)?;
    for ent in &parsed.entries {
        if ent.is_dir {
            continue;
        }
        let blk = decoded
            .get(ent.blob_id as usize)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| format!("missing block {}", ent.blob_id))?;
        let slice = blk
            .get(ent.block_off..ent.block_off + ent.raw_len)
            .ok_or_else(|| format!("entry {} out of block bounds", ent.rel_path))?;
        if sha256_bytes(slice) != ent.file_sha256 {
            return Err(format!("per-file SHA-256 mismatch on {}", ent.rel_path));
        }
    }
    Ok(build_ptz_report(&parsed, archive_bytes, t0.elapsed().as_secs_f64() * 1000.0))
}

pub fn ptz_extract_archive(
    path: &Path,
    out_dir: &Path,
    filter_entry: Option<&str>,
    pool: &ParallelPool,
) -> Result<usize, String> {
    ptz_extract_archive_with_progress(path, out_dir, filter_entry, pool, None)
}

pub fn ptz_extract_archive_with_progress(
    path: &Path,
    out_dir: &Path,
    filter_entry: Option<&str>,
    pool: &ParallelPool,
    progress: Option<&PtzProgress>,
) -> Result<usize, String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let parsed = parse_ptz_bytes(raw)?;
    let filt = filter_entry.map(|f| f.trim().replace('\\', "/"));

    let mut needed = vec![false; parsed.blobs.len()];
    for ent in &parsed.entries {
        if !ent.is_dir {
            let take = filt
                .as_ref()
                .map(|f| ent.rel_path.eq_ignore_ascii_case(f))
                .unwrap_or(true);
            if take && (ent.blob_id as usize) < needed.len() {
                needed[ent.blob_id as usize] = true;
            }
        }
    }

    let decoded = ptz_decode_needed_blocks(&parsed, Some(&needed), pool, progress)?;
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {}", out_dir.display(), e))?;
    if let Some(p) = progress {
        p.set_phase("Writing extracted files...");
    }

    let mut written = 0usize;
    for ent in &parsed.entries {
        if let Some(ref f) = filt {
            if !ent.rel_path.eq_ignore_ascii_case(f) {
                continue;
            }
        }
        let clean = ptz_validate_rel_path(&ent.rel_path)?;
        let dst = out_dir.join(&clean);
        if ent.is_dir {
            fs::create_dir_all(&dst).map_err(|e| format!("mkdir {}: {}", dst.display(), e))?;
            written += 1;
            continue;
        }
        if let Some(par) = dst.parent() {
            fs::create_dir_all(par).map_err(|e| format!("mkdir {}: {}", par.display(), e))?;
        }
        let blk = decoded
            .get(ent.blob_id as usize)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| format!("block {} missing", ent.blob_id))?;
        let bytes = blk
            .get(ent.block_off..ent.block_off + ent.raw_len)
            .ok_or_else(|| format!("entry slice {} out of block bounds", ent.rel_path))?;
        if sha256_bytes(bytes) != ent.file_sha256 {
            return Err(format!("per-file SHA-256 mismatch on {}", ent.rel_path));
        }
        fs::write(&dst, bytes).map_err(|e| format!("write {}: {}", dst.display(), e))?;
        written += 1;
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptz_mixed_files_dirs_levels_selective_extract_and_tamper() {
        let root = std::env::temp_dir().join(format!("stackc_ptz_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let src_dir = root.join("Project");
        let sub_a = src_dir.join("assets");
        let empty_d = src_dir.join("empty_folder");
        fs::create_dir_all(&sub_a).unwrap();
        fs::create_dir_all(&empty_d).unwrap();

        let shared = vec![0x41u8; 3072];
        let ramp: Vec<u8> = (0..1024usize).map(|i| ((i * 5) & 0xFF) as u8).collect();
        let single_file = root.join("notes.txt");
        fs::write(&single_file, b"Standalone note file repeated\r\n".repeat(24)).unwrap();
        fs::write(src_dir.join("dup1.bin"), &shared).unwrap();
        fs::write(sub_a.join("dup2.bin"), &shared).unwrap();
        fs::write(sub_a.join("grad.pal"), &ramp).unwrap();

        let pool = ParallelPool::new(Some(2));
        for lvl in [PtzLevel::Fast, PtzLevel::Balanced, PtzLevel::Ultra, PtzLevel::Max] {
            let out_ptz = root.join(format!("bundle_{}.ptz", lvl.label()));
            let prog = PtzProgress::new();
            let rep = ptz_compress_inputs_with_progress(
                &[src_dir.clone(), single_file.clone()],
                &out_ptz,
                lvl,
                "Unit Test PTZ2",
                &pool,
                Some(&prog),
            )
            .expect("compress");
            assert_eq!(rep.format_ver, 2);
            assert_eq!(rep.file_count, 4);
            assert_eq!(rep.dir_count, 1);
            assert_eq!(rep.unique_blobs, 3);
            assert_eq!(rep.dedup_saved_bytes, 3072);
            assert!(rep.solid_blocks >= 1);
            assert!(rep.ratio > 3.0);
            assert!(rep.seal_ok);
            assert_eq!(prog.blocks_done.load(Ordering::Relaxed), rep.solid_blocks);

            let ver = ptz_verify_archive(&out_ptz, &pool).expect("verify");
            assert_eq!(ver.comment, "Unit Test PTZ2");
            assert!(ver.seal_ok);
        }

        let out_ptz = root.join("bundle_ultra.ptz");
        let sel_dir = root.join("sel");
        let sel_n = ptz_extract_archive(&out_ptz, &sel_dir, Some("Project/assets/grad.pal"), &pool).expect("sel");
        assert_eq!(sel_n, 1);
        assert_eq!(fs::read(sel_dir.join("Project/assets/grad.pal")).unwrap(), ramp);

        let full_dir = root.join("full");
        let full_n = ptz_extract_archive(&out_ptz, &full_dir, None, &pool).expect("full");
        assert_eq!(full_n, 5);
        assert!(full_dir.join("Project/empty_folder").is_dir());
        assert_eq!(fs::read(full_dir.join("notes.txt")).unwrap(), fs::read(&single_file).unwrap());
        assert_eq!(fs::read(full_dir.join("Project/assets/dup2.bin")).unwrap(), shared);

        // Zip-Slip path traversal guard
        assert!(ptz_validate_rel_path("../../etc/passwd").is_err());

        // 1-bit tamper check fails cleanly
        let mut raw = fs::read(&out_ptz).unwrap();
        raw[18] ^= 0x04;
        let bad = root.join("bad.ptz");
        fs::write(&bad, &raw).unwrap();
        assert!(ptz_verify_archive(&bad, &pool).is_err());

        let _ = fs::remove_dir_all(&root);
    }
}
