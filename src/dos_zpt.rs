//! `.zpt` ("Zip-Poly-Trit") Archival Format & Copy-On-Write Virtual DOS Drive.
//!
//! Optimized for storing retro DOS game collections (`8086` -> `Pentium III`):
//! - Content-addressed SHA-256 deduplication across identical drivers/extenders (`DOS4GW`, etc.)
//! - Adaptive 5-codec per-blob selector (`Stored`, `Lzss`, `Rans`, `LzssRans`, `Poly4DeltaRans`)
//! - Trailing full-archive SHA-256 integrity seal (`ZPT1`)
//! - Strict path traversal sandbox validation & immutable mount + host CoW save overlay.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use crate::hf_algebra_core::{poly4_snake_dec_packed_bytes_avx2, poly4_snake_enc_packed_bytes_avx2};
use crate::sae::sc_sae_rt::{
    lzss_compress, lzss_decompress, rans_compress, rans_decompress, sha256_bytes,
};

pub const ZPT_MAGIC: &[u8; 8] = b"ZPT1\0\x01\0\0";
pub const ZPT_VERSION: u32 = 1;
const ZPT_MAX_BLOB_RAW: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ZptCodec {
    Stored = 0,
    Lzss = 1,
    Rans = 2,
    LzssRans = 3,
    Poly4DeltaRans = 4,
}

impl ZptCodec {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Stored),
            1 => Some(Self::Lzss),
            2 => Some(Self::Rans),
            3 => Some(Self::LzssRans),
            4 => Some(Self::Poly4DeltaRans),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Stored => "Stored",
            Self::Lzss => "LZSS",
            Self::Rans => "rANS",
            Self::LzssRans => "LZSS+rANS",
            Self::Poly4DeltaRans => "Poly4+Delta+rANS",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ZptMeta {
    pub title: String,
    pub year: String,
    pub cpu_profile: String,
    pub video_mode: String,
    pub entry_exe: String,
    pub dos_ver: String,
    pub cfg_override: String,
}

impl ZptMeta {
    pub fn to_ini_bytes(&self) -> Vec<u8> {
        let san = |s: &str| s.replace('\r', " ").replace('\n', "\\n");
        let dv = if self.dos_ver.is_empty() { "4.10".to_string() } else { san(&self.dos_ver) };
        let text = format!(
            "title={}\nyear={}\ncpu_profile={}\nvideo_mode={}\nentry_exe={}\ndos_ver={}\ncfg_override={}\n",
            san(&self.title),
            san(&self.year),
            san(&self.cpu_profile),
            san(&self.video_mode),
            san(&self.entry_exe),
            dv,
            san(&self.cfg_override),
        );
        text.into_bytes()
    }

    pub fn from_ini_bytes(raw: &[u8]) -> Self {
        let mut m = Self::default();
        let s = String::from_utf8_lossy(raw);
        for line in s.lines() {
            let Some((k, v)) = line.split_once('=') else { continue };
            let val = v.replace("\\n", "\n");
            match k.trim() {
                "title" => m.title = val,
                "year" => m.year = val,
                "cpu_profile" => m.cpu_profile = val,
                "video_mode" => m.video_mode = val,
                "entry_exe" => m.entry_exe = val,
                "dos_ver" => m.dos_ver = val,
                "cfg_override" => m.cfg_override = val,
                _ => {}
            }
        }
        m
    }
}

#[derive(Clone, Debug)]
pub struct ZptBlobHeader {
    pub codec: ZptCodec,
    pub raw_len: usize,
    pub comp_len: usize,
    pub sha256: [u8; 32],
    pub data_off: usize,
}

#[derive(Clone, Debug)]
pub struct ZptFileEntry {
    pub rel_path: String,
    pub blob_id: u32,
    pub raw_len: usize,
    pub dos_attr: u8,
    pub mtime: u64,
}

#[derive(Clone, Debug)]
pub struct ZptInspectReport {
    pub meta: ZptMeta,
    pub file_count: usize,
    pub unique_blobs: usize,
    pub dedup_saved_bytes: usize,
    pub total_raw_bytes: usize,
    pub archive_bytes: usize,
    pub ratio: f64,
    pub codec_counts: [usize; 5],
    pub archive_sha256_ok: bool,
    pub entries: Vec<ZptFileEntry>,
}

#[derive(Clone, Debug)]
pub struct ZptPackStats {
    pub file_count: usize,
    pub unique_blobs: usize,
    pub dedup_saved_bytes: usize,
    pub total_raw_bytes: usize,
    pub archive_bytes: usize,
    pub ratio: f64,
    pub codec_counts: [usize; 5],
}

pub fn validate_zpt_rel_path(rel: &str) -> Result<String, String> {
    if rel.is_empty() || rel.contains('\0') {
        return Err("empty or NUL path in zpt".into());
    }
    let norm = rel.replace('\\', "/");
    if norm.starts_with('/') || norm.contains(':') {
        return Err(format!("absolute or drive-qualified path rejected: {}", rel));
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in norm.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(format!("path traversal '..' rejected: {}", rel));
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        return Err(format!("empty normalized path: {}", rel));
    }
    Ok(parts.join("/"))
}

pub(crate) fn poly4_delta_encode(raw: &[u8]) -> Vec<u8> {
    let mut delta = Vec::with_capacity(raw.len());
    let mut prev = 0u8;
    for &b in raw {
        delta.push(b.wrapping_sub(prev));
        prev = b;
    }
    let mut out = vec![0u8; delta.len()];
    poly4_snake_enc_packed_bytes_avx2(&delta, &mut out);
    out
}

pub(crate) fn poly4_delta_decode(enc: &[u8], raw_len: usize) -> Result<Vec<u8>, String> {
    if enc.len() != raw_len {
        return Err(format!("poly4 delta length mismatch: {} != {}", enc.len(), raw_len));
    }
    let mut out = vec![0u8; raw_len];
    poly4_snake_dec_packed_bytes_avx2(enc, &mut out);
    let mut prev = 0u8;
    for b in &mut out {
        prev = prev.wrapping_add(*b);
        *b = prev;
    }
    Ok(out)
}

pub fn compress_blob_best(raw: &[u8]) -> (ZptCodec, Vec<u8>) {
    if raw.is_empty() {
        return (ZptCodec::Stored, Vec::new());
    }
    let mut best_codec = ZptCodec::Stored;
    let mut best = raw.to_vec();

    let lz = lzss_compress(raw);
    if lz.len() < best.len() {
        best_codec = ZptCodec::Lzss;
        best = lz.clone();
    }
    let rn = rans_compress(raw);
    if rn.len() < best.len() {
        best_codec = ZptCodec::Rans;
        best = rn;
    }
    let lz_rn = rans_compress(&lz);
    if lz_rn.len() < best.len() {
        best_codec = ZptCodec::LzssRans;
        best = lz_rn;
    }
    let p4 = poly4_delta_encode(raw);
    let p4_rn = rans_compress(&p4);
    if p4_rn.len() < best.len() {
        best_codec = ZptCodec::Poly4DeltaRans;
        best = p4_rn;
    }
    (best_codec, best)
}

pub fn decompress_blob(codec: ZptCodec, comp: &[u8], raw_len: usize) -> Result<Vec<u8>, String> {
    if raw_len > ZPT_MAX_BLOB_RAW {
        return Err(format!("zpt blob exceeds max cap: {}", raw_len));
    }
    match codec {
        ZptCodec::Stored => {
            if comp.len() != raw_len {
                return Err(format!("stored len mismatch: {} != {}", comp.len(), raw_len));
            }
            Ok(comp.to_vec())
        }
        ZptCodec::Lzss => lzss_decompress(comp, raw_len.saturating_add(64)),
        ZptCodec::Rans => rans_decompress(comp, raw_len.saturating_add(64)),
        ZptCodec::LzssRans => {
            let lz = rans_decompress(comp, raw_len.saturating_mul(2).saturating_add(256))?;
            lzss_decompress(&lz, raw_len.saturating_add(64))
        }
        ZptCodec::Poly4DeltaRans => {
            let p4 = rans_decompress(comp, raw_len.saturating_add(64))?;
            poly4_delta_decode(&p4, raw_len)
        }
    }
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn rd_u32(buf: &[u8], off: &mut usize) -> Result<u32, String> {
    let s = buf.get(*off..*off + 4).ok_or_else(|| "unexpected eof reading u32".to_string())?;
    *off += 4;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u64(buf: &[u8], off: &mut usize) -> Result<u64, String> {
    let s = buf.get(*off..*off + 8).ok_or_else(|| "unexpected eof reading u64".to_string())?;
    *off += 8;
    Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn rd_u8(buf: &[u8], off: &mut usize) -> Result<u8, String> {
    let b = *buf.get(*off).ok_or_else(|| "unexpected eof reading u8".to_string())?;
    *off += 1;
    Ok(b)
}

fn collect_files_recursive(base: &Path, cur: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<(), String> {
    let mut rd: Vec<(PathBuf, bool)> = fs::read_dir(cur)
        .map_err(|e| format!("read_dir {}: {}", cur.display(), e))?
        .filter_map(|e| {
            let ent = e.ok()?;
            let ft = ent.file_type().ok()?;
            if ft.is_symlink() {
                return None;
            }
            Some((ent.path(), ft.is_dir()))
        })
        .collect();
    rd.sort_by(|a, b| a.0.cmp(&b.0));
    for (p, is_dir) in rd {
        if is_dir {
            collect_files_recursive(base, &p, out)?;
        } else if p.is_file() {
            let rel = p
                .strip_prefix(base)
                .map_err(|e| format!("strip_prefix: {}", e))?
                .to_string_lossy()
                .replace('\\', "/");
            let clean = validate_zpt_rel_path(&rel)?;
            out.push((clean, p));
        }
    }
    Ok(())
}

/// Packs a host DOS game directory into a deduplicated, SHA-256-sealed `.zpt` archive.
pub fn zpt_pack_dir(src_dir: &Path, out_zpt: &Path, meta: &ZptMeta) -> Result<ZptPackStats, String> {
    if !src_dir.is_dir() {
        return Err(format!("source directory not found: {}", src_dir.display()));
    }
    let mut files = Vec::new();
    collect_files_recursive(src_dir, src_dir, &mut files)?;

    struct BlobData {
        codec: ZptCodec,
        raw_len: usize,
        sha256: [u8; 32],
        payload: Vec<u8>,
    }

    let mut blobs: Vec<BlobData> = Vec::new();
    let mut by_sha: HashMap<[u8; 32], u32> = HashMap::new();
    let mut entries: Vec<ZptFileEntry> = Vec::with_capacity(files.len());
    let mut total_raw_bytes = 0usize;
    let mut dedup_saved_bytes = 0usize;
    let mut codec_counts = [0usize; 5];

    for (rel_path, full_path) in &files {
        let raw = fs::read(full_path).map_err(|e| format!("read {}: {}", full_path.display(), e))?;
        let raw_len = raw.len();
        total_raw_bytes = total_raw_bytes.saturating_add(raw_len);
        let sha = sha256_bytes(&raw);
        let blob_id = if let Some(&existing) = by_sha.get(&sha) {
            dedup_saved_bytes = dedup_saved_bytes.saturating_add(raw_len);
            existing
        } else {
            let (codec, payload) = compress_blob_best(&raw);
            let id = blobs.len() as u32;
            codec_counts[codec as usize] += 1;
            by_sha.insert(sha, id);
            blobs.push(BlobData {
                codec,
                raw_len,
                sha256: sha,
                payload,
            });
            id
        };
        let md = fs::metadata(full_path).ok();
        let ro = md.as_ref().map(|m| m.permissions().readonly()).unwrap_or(false);
        let mtime = md
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        entries.push(ZptFileEntry {
            rel_path: rel_path.clone(),
            blob_id,
            raw_len,
            dos_attr: if ro { 0x01 } else { 0x20 },
            mtime,
        });
    }

    let meta_bytes = meta.to_ini_bytes();
    let mut buf = Vec::with_capacity(1024 + blobs.iter().map(|b| b.payload.len() + 64).sum::<usize>());
    buf.extend_from_slice(ZPT_MAGIC);
    push_u32(&mut buf, ZPT_VERSION);
    push_u32(&mut buf, 0);
    push_u32(&mut buf, meta_bytes.len() as u32);
    buf.extend_from_slice(&meta_bytes);
    push_u32(&mut buf, blobs.len() as u32);
    for b in &blobs {
        buf.push(b.codec as u8);
        push_u32(&mut buf, b.raw_len as u32);
        push_u32(&mut buf, b.payload.len() as u32);
        buf.extend_from_slice(&b.sha256);
        buf.extend_from_slice(&b.payload);
    }
    push_u32(&mut buf, entries.len() as u32);
    for e in &entries {
        let rb = e.rel_path.as_bytes();
        push_u32(&mut buf, rb.len() as u32);
        buf.extend_from_slice(rb);
        push_u32(&mut buf, e.blob_id);
        push_u32(&mut buf, e.raw_len as u32);
        buf.push(e.dos_attr);
        push_u64(&mut buf, e.mtime);
    }
    let whole_sha = sha256_bytes(&buf);
    buf.extend_from_slice(&whole_sha);

    if let Some(parent) = out_zpt.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_zpt, &buf).map_err(|e| format!("write {}: {}", out_zpt.display(), e))?;
    let archive_bytes = buf.len();
    let ratio = if archive_bytes > 0 {
        (total_raw_bytes as f64) / (archive_bytes as f64)
    } else {
        1.0
    };
    Ok(ZptPackStats {
        file_count: entries.len(),
        unique_blobs: blobs.len(),
        dedup_saved_bytes,
        total_raw_bytes,
        archive_bytes,
        ratio,
        codec_counts,
    })
}

struct ParsedZptArchive {
    raw: Vec<u8>,
    meta: ZptMeta,
    blobs: Vec<ZptBlobHeader>,
    entries: Vec<ZptFileEntry>,
    archive_sha256_ok: bool,
}

fn parse_zpt_bytes(raw: Vec<u8>) -> Result<ParsedZptArchive, String> {
    if raw.len() < 48 {
        return Err("zpt archive too small".into());
    }
    if &raw[..8] != ZPT_MAGIC {
        return Err("invalid ZPT1 magic header".into());
    }
    let body_len = raw.len() - 32;
    let calc_sha = sha256_bytes(&raw[..body_len]);
    let archive_sha256_ok = calc_sha[..] == raw[body_len..];

    let mut off = 8usize;
    let ver = rd_u32(&raw, &mut off)?;
    if ver != ZPT_VERSION {
        return Err(format!("unsupported zpt version {}", ver));
    }
    let _flags = rd_u32(&raw, &mut off)?;
    let meta_len = rd_u32(&raw, &mut off)? as usize;
    let meta_slice = raw.get(off..off + meta_len).ok_or_else(|| "bad zpt meta slice".to_string())?;
    off += meta_len;
    let meta = ZptMeta::from_ini_bytes(meta_slice);

    let blob_cnt = rd_u32(&raw, &mut off)? as usize;
    let mut blobs = Vec::with_capacity(blob_cnt.min(65536));
    for _ in 0..blob_cnt {
        let cb = rd_u8(&raw, &mut off)?;
        let codec = ZptCodec::from_u8(cb).ok_or_else(|| format!("unknown codec {}", cb))?;
        let raw_len = rd_u32(&raw, &mut off)? as usize;
        let comp_len = rd_u32(&raw, &mut off)? as usize;
        let sha_slice = raw.get(off..off + 32).ok_or_else(|| "bad blob sha".to_string())?;
        let mut sha = [0u8; 32];
        sha.copy_from_slice(sha_slice);
        off += 32;
        if off + comp_len > body_len {
            return Err("blob payload exceeds archive body".into());
        }
        let data_off = off;
        off += comp_len;
        blobs.push(ZptBlobHeader {
            codec,
            raw_len,
            comp_len,
            sha256: sha,
            data_off,
        });
    }

    let entry_cnt = rd_u32(&raw, &mut off)? as usize;
    let mut entries = Vec::with_capacity(entry_cnt.min(65536));
    for _ in 0..entry_cnt {
        let plen = rd_u32(&raw, &mut off)? as usize;
        let pslice = raw.get(off..off + plen).ok_or_else(|| "bad entry path slice".to_string())?;
        off += plen;
        let p_str = String::from_utf8(pslice.to_vec()).map_err(|e| format!("utf8 path: {}", e))?;
        let rel_path = validate_zpt_rel_path(&p_str)?;
        let blob_id = rd_u32(&raw, &mut off)?;
        if (blob_id as usize) >= blobs.len() {
            return Err(format!("entry blob_id {} out of range", blob_id));
        }
        let raw_len = rd_u32(&raw, &mut off)? as usize;
        let dos_attr = rd_u8(&raw, &mut off)?;
        let mtime = rd_u64(&raw, &mut off)?;
        entries.push(ZptFileEntry {
            rel_path,
            blob_id,
            raw_len,
            dos_attr,
            mtime,
        });
    }

    Ok(ParsedZptArchive {
        raw,
        meta,
        blobs,
        entries,
        archive_sha256_ok,
    })
}

pub fn zpt_inspect(path: &Path) -> Result<ZptInspectReport, String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let archive_bytes = raw.len();
    let parsed = parse_zpt_bytes(raw)?;
    let mut total_raw_bytes = 0usize;
    let mut unique_raw = 0usize;
    let mut codec_counts = [0usize; 5];
    for b in &parsed.blobs {
        codec_counts[b.codec as usize] += 1;
        unique_raw = unique_raw.saturating_add(b.raw_len);
    }
    for e in &parsed.entries {
        total_raw_bytes = total_raw_bytes.saturating_add(e.raw_len);
    }
    let dedup_saved_bytes = total_raw_bytes.saturating_sub(unique_raw);
    let ratio = if archive_bytes > 0 {
        (total_raw_bytes as f64) / (archive_bytes as f64)
    } else {
        1.0
    };
    Ok(ZptInspectReport {
        meta: parsed.meta,
        file_count: parsed.entries.len(),
        unique_blobs: parsed.blobs.len(),
        dedup_saved_bytes,
        total_raw_bytes,
        archive_bytes,
        ratio,
        codec_counts,
        archive_sha256_ok: parsed.archive_sha256_ok,
        entries: parsed.entries,
    })
}

pub fn zpt_verify(path: &Path) -> Result<ZptInspectReport, String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let archive_bytes = raw.len();
    let parsed = parse_zpt_bytes(raw)?;
    if !parsed.archive_sha256_ok {
        return Err("whole-archive SHA-256 verification failed (corrupted or tampered)".into());
    }
    let mut unique_raw = 0usize;
    let mut codec_counts = [0usize; 5];
    for (bi, b) in parsed.blobs.iter().enumerate() {
        let comp = &parsed.raw[b.data_off..b.data_off + b.comp_len];
        let dec = decompress_blob(b.codec, comp, b.raw_len)?;
        if dec.len() != b.raw_len {
            return Err(format!("blob {} length mismatch after decode", bi));
        }
        if sha256_bytes(&dec) != b.sha256 {
            return Err(format!("blob {} SHA-256 mismatch", bi));
        }
        codec_counts[b.codec as usize] += 1;
        unique_raw = unique_raw.saturating_add(b.raw_len);
    }
    let total_raw_bytes: usize = parsed.entries.iter().map(|e| e.raw_len).sum();
    let dedup_saved_bytes = total_raw_bytes.saturating_sub(unique_raw);
    let ratio = if archive_bytes > 0 {
        (total_raw_bytes as f64) / (archive_bytes as f64)
    } else {
        1.0
    };
    Ok(ZptInspectReport {
        meta: parsed.meta,
        file_count: parsed.entries.len(),
        unique_blobs: parsed.blobs.len(),
        dedup_saved_bytes,
        total_raw_bytes,
        archive_bytes,
        ratio,
        codec_counts,
        archive_sha256_ok: true,
        entries: parsed.entries,
    })
}

pub fn zpt_unpack(path: &Path, out_dir: &Path) -> Result<usize, String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let parsed = parse_zpt_bytes(raw)?;
    if !parsed.archive_sha256_ok {
        return Err("refusing to unpack tampered .zpt (SHA-256 mismatch)".into());
    }
    let mut decoded_cache: Vec<Option<Vec<u8>>> = vec![None; parsed.blobs.len()];
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {}", out_dir.display(), e))?;
    for e in &parsed.entries {
        let clean = validate_zpt_rel_path(&e.rel_path)?;
        let bi = e.blob_id as usize;
        if decoded_cache[bi].is_none() {
            let b = &parsed.blobs[bi];
            let comp = &parsed.raw[b.data_off..b.data_off + b.comp_len];
            let dec = decompress_blob(b.codec, comp, b.raw_len)?;
            if sha256_bytes(&dec) != b.sha256 {
                return Err(format!("blob {} SHA-256 mismatch on unpack", bi));
            }
            decoded_cache[bi] = Some(dec);
        }
        let target = out_dir.join(clean);
        if let Some(p) = target.parent() {
            fs::create_dir_all(p).map_err(|er| format!("mkdir {}: {}", p.display(), er))?;
        }
        if let Some(ref bytes) = decoded_cache[bi] {
            fs::write(&target, bytes).map_err(|er| format!("write {}: {}", target.display(), er))?;
        }
    }
    Ok(parsed.entries.len())
}

/// Read-only mounted `.zpt` collection paired with an optional host Copy-on-Write overlay dir.
#[derive(Clone, Debug)]
pub struct ZptVirtualDrive {
    pub archive_path: PathBuf,
    pub cow_dir: Option<PathBuf>,
    pub meta: ZptMeta,
    raw: Vec<u8>,
    blobs: Vec<ZptBlobHeader>,
    entries_by_upper: BTreeMap<String, usize>,
    entries: Vec<ZptFileEntry>,
}

impl ZptVirtualDrive {
    pub fn open(archive_path: &Path, cow_dir: Option<PathBuf>, verify_sha: bool) -> Result<Self, String> {
        let raw = fs::read(archive_path).map_err(|e| format!("read {}: {}", archive_path.display(), e))?;
        let parsed = parse_zpt_bytes(raw)?;
        if verify_sha && !parsed.archive_sha256_ok {
            return Err("mounted .zpt failed SHA-256 verification".into());
        }
        if let Some(ref cd) = cow_dir {
            let _ = fs::create_dir_all(cd);
        }
        let mut entries_by_upper = BTreeMap::new();
        for (i, e) in parsed.entries.iter().enumerate() {
            entries_by_upper.insert(e.rel_path.to_ascii_uppercase(), i);
        }
        Ok(Self {
            archive_path: archive_path.to_path_buf(),
            cow_dir,
            meta: parsed.meta,
            raw: parsed.raw,
            blobs: parsed.blobs,
            entries_by_upper,
            entries: parsed.entries,
        })
    }

    pub fn zpt_read_bytes(&self, rel: &str) -> Option<Vec<u8>> {
        let clean = validate_zpt_rel_path(rel).ok()?;
        if let Some(ref cd) = self.cow_dir {
            let cow_p = cd.join(&clean);
            if cow_p.is_file() {
                return fs::read(&cow_p).ok();
            }
        }
        let &ei = self.entries_by_upper.get(&clean.to_ascii_uppercase())?;
        let bi = self.entries.get(ei)?.blob_id as usize;
        let b = self.blobs.get(bi)?;
        let comp = self.raw.get(b.data_off..b.data_off + b.comp_len)?;
        decompress_blob(b.codec, comp, b.raw_len).ok()
    }

    pub fn zpt_write_bytes(&mut self, rel: &str, data: &[u8]) -> Result<(), String> {
        let clean = validate_zpt_rel_path(rel)?;
        let Some(ref cd) = self.cow_dir else {
            return Err("zpt drive mounted read-only (no CoW overlay configured)".into());
        };
        let cow_p = cd.join(&clean);
        if let Some(p) = cow_p.parent() {
            fs::create_dir_all(p).map_err(|e| format!("mkdir CoW: {}", e))?;
        }
        fs::write(&cow_p, data).map_err(|e| format!("write CoW {}: {}", cow_p.display(), e))
    }

    pub fn zpt_list_entries(&self, sub_rel: &str) -> Vec<(String, usize, bool)> {
        let prefix = if sub_rel.trim().is_empty() {
            String::new()
        } else {
            format!("{}/", sub_rel.trim().replace('\\', "/").trim_matches('/').to_ascii_uppercase())
        };
        let mut seen_dirs: BTreeMap<String, bool> = BTreeMap::new();
        let mut out: Vec<(String, usize, bool)> = Vec::new();
        for e in &self.entries {
            let up = e.rel_path.to_ascii_uppercase();
            if !up.starts_with(&prefix) {
                continue;
            }
            let rest = &e.rel_path[prefix.len()..];
            if let Some((dir_name, _)) = rest.split_once('/') {
                let dk = dir_name.to_ascii_uppercase();
                if let std::collections::btree_map::Entry::Vacant(ve) = seen_dirs.entry(dk) {
                    ve.insert(true);
                    out.push((dir_name.to_string(), 0, true));
                }
            } else {
                out.push((rest.to_string(), e.raw_len, false));
            }
        }
        if let Some(ref cd) = self.cow_dir {
            let dir_p = if prefix.is_empty() { cd.clone() } else { cd.join(prefix.trim_end_matches('/')) };
            if let Ok(rd) = fs::read_dir(&dir_p) {
                for ent in rd.flatten() {
                    let name = ent.file_name().to_string_lossy().to_string();
                    let is_dir = ent.path().is_dir();
                    let sz = ent.metadata().map(|m| m.len() as usize).unwrap_or(0);
                    if let Some(existing) = out.iter_mut().find(|x| x.0.eq_ignore_ascii_case(&name)) {
                        if !is_dir {
                            existing.1 = sz;
                        }
                    } else {
                        out.push((name, sz, is_dir));
                    }
                }
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zpt_roundtrip_dedup_codecs_tamper_and_cow() {
        let dir = std::env::temp_dir().join(format!("stackc_zpt_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let src = dir.join("game");
        let sub = src.join("DATA");
        let _ = fs::create_dir_all(&sub);

        let shared_extender = vec![0x90u8; 4096];
        let mut ramp_pal = Vec::with_capacity(2048);
        for i in 0..2048usize {
            ramp_pal.push(((i * 3) & 0xFF) as u8);
        }
        let mut text_cfg = Vec::new();
        for i in 0..40 {
            text_cfg.extend_from_slice(format!("ITEM_{}=VALUE_{}\r\n", i, i % 7).as_bytes());
        }
        fs::write(src.join("DOS4GW.EXE"), &shared_extender).unwrap();
        fs::write(sub.join("DOS4GW_DUP.EXE"), &shared_extender).unwrap();
        fs::write(sub.join("WALLS.VGA"), &ramp_pal).unwrap();
        fs::write(src.join("GAME.CFG"), &text_cfg).unwrap();

        let zpt_path = dir.join("collection.zpt");
        let meta = ZptMeta {
            title: "Test Collection".into(),
            year: "1996".into(),
            cpu_profile: "pentium3".into(),
            video_mode: "3dfx_voodoo".into(),
            entry_exe: "GAME.EXE".into(),
            dos_ver: "4.10".into(),
            cfg_override: String::new(),
        };
        let st = zpt_pack_dir(&src, &zpt_path, &meta).expect("pack");
        assert_eq!(st.file_count, 4);
        assert_eq!(st.unique_blobs, 3);
        assert_eq!(st.dedup_saved_bytes, 4096);
        assert!(st.ratio > 2.0, "expected strong ratio, got {:.2}", st.ratio);

        let ver = zpt_verify(&zpt_path).expect("verify");
        assert!(ver.archive_sha256_ok);
        assert_eq!(ver.meta.title, "Test Collection");

        let unpacked = dir.join("unpacked");
        let n = zpt_unpack(&zpt_path, &unpacked).expect("unpack");
        assert_eq!(n, 4);
        assert_eq!(fs::read(unpacked.join("DATA/WALLS.VGA")).unwrap(), ramp_pal);
        assert_eq!(fs::read(unpacked.join("GAME.CFG")).unwrap(), text_cfg);

        // CoW overlay keeps archive clean while saving writable files
        let cow_dir = dir.join("cow");
        let mut drv = ZptVirtualDrive::open(&zpt_path, Some(cow_dir.clone()), true).expect("mount");
        assert_eq!(drv.zpt_read_bytes("DATA/WALLS.VGA").unwrap(), ramp_pal);
        drv.zpt_write_bytes("HISCORE.DAT", b"PLAYER1:9999").expect("cow write");
        assert_eq!(drv.zpt_read_bytes("HISCORE.DAT").unwrap(), b"PLAYER1:9999");
        assert!(zpt_verify(&zpt_path).is_ok());

        // Path traversal guard
        assert!(validate_zpt_rel_path("../evil.exe").is_err());
        assert!(validate_zpt_rel_path("C:\\WINDOWS\\WIN.COM").is_err());

        // 1-bit tamper check
        let mut raw = fs::read(&zpt_path).unwrap();
        raw[16] ^= 0x01;
        let bad_path = dir.join("tampered.zpt");
        fs::write(&bad_path, &raw).unwrap();
        assert!(zpt_verify(&bad_path).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
