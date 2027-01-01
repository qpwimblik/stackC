//! High-Ratio Compression Filters & Codecs for `PTZ2` Archives (`ptz_codecs`).
//!
//! Zero external crates; pure Rust `std`:
//! - Bijective domain pre-filters (`BcjX86`, `Poly4Bmp`, `BmpPaethPlane`, `StrideDelta2/4/8`,
//!   `Poly4SnakeDelta`, `Delta1`) + automatic entropy/stride classifier
//! - Compact sparse Order-0 rANS (`CRN1`) & 16-context Order-1 rANS (`O1R1`)
//! - Carry-safe 32-bit/64-bit binary range coder (`PtzRangeEnc` / `PtzRangeDec`)
//! - `PTZ-LZ2` (`PLZ2`): 2-4 MiB window, 3-rep-offset, lazy cost-aware parser, 5 split entropy streams
//! - `PTZ-BWT` (`PBW2`): linear `O(N)` SA-IS BWT + MTF + bijective base-2 zero-RLE + adaptive range coder
//! - `PTZ-CM`  (`PCM2`): 5-model logistic context-mixing + hash-match bitwise range coder.

use std::sync::OnceLock;

use crate::dos_zpt::{poly4_delta_decode, poly4_delta_encode};
use crate::hf_algebra_core::{rans_build_rcp_table, BarrettDivU32};
use crate::sae::sc_sae_rt::{
    bcj_x86_decode, bcj_x86_encode, poly4_snake_bmp_decode, poly4_snake_bmp_encode,
};

pub const PTZ_MAX_CODEC_RAW: usize = 128 * 1024 * 1024;
const PTZ_RANS_BITS: u32 = 12;
const PTZ_RANS_SCALE: u32 = 1 << PTZ_RANS_BITS;
const PTZ_RANS_L: u32 = 1 << 23;
const PTZ_RC_TOP: u32 = 1 << 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PtzFilter {
    None = 0,
    BcjX86 = 1,
    Poly4Bmp = 2,
    BmpPaethPlane = 3,
    StrideDelta2 = 4,
    StrideDelta4 = 5,
    StrideDelta8 = 6,
    Poly4SnakeDelta = 7,
    Delta1 = 8,
}

impl PtzFilter {
    pub fn ptz_filter_from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::BcjX86),
            2 => Some(Self::Poly4Bmp),
            3 => Some(Self::BmpPaethPlane),
            4 => Some(Self::StrideDelta2),
            5 => Some(Self::StrideDelta4),
            6 => Some(Self::StrideDelta8),
            7 => Some(Self::Poly4SnakeDelta),
            8 => Some(Self::Delta1),
            _ => None,
        }
    }

    pub fn ptz_filter_label(self) -> &'static str {
        match self {
            Self::None => "Raw",
            Self::BcjX86 => "BCJ-x86",
            Self::Poly4Bmp => "Poly4-BMP",
            Self::BmpPaethPlane => "Paeth-BMP",
            Self::StrideDelta2 => "Stride2",
            Self::StrideDelta4 => "Stride4",
            Self::StrideDelta8 => "Stride8",
            Self::Poly4SnakeDelta => "Poly4-Delta",
            Self::Delta1 => "Delta1",
        }
    }
}

// ============================================================================
// 1. Bijective Pre-Filters & Entropy / Structure Detection
// ============================================================================

fn ptz_bcj_jcc_pass(buf: &mut [u8], encode: bool) {
    let mut i = 0usize;
    while i + 6 <= buf.len() {
        if buf[i] == 0x0F && (0x80..=0x8F).contains(&buf[i + 1]) {
            let v = u32::from_le_bytes([buf[i + 2], buf[i + 3], buf[i + 4], buf[i + 5]]);
            let adj = if encode {
                v.wrapping_add((i + 6) as u32)
            } else {
                v.wrapping_sub((i + 6) as u32)
            };
            buf[i + 2..i + 6].copy_from_slice(&adj.to_le_bytes());
            i += 6;
        } else {
            i += 1;
        }
    }
}

fn ptz_paeth(a: u8, b: u8, c: u8) -> u8 {
    let ai = a as i32;
    let bi = b as i32;
    let ci = c as i32;
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn ptz_bmp_paeth_encode(bmp: &[u8]) -> Option<Vec<u8>> {
    if bmp.len() < 54 || &bmp[..2] != b"BM" {
        return None;
    }
    let pix_off = u32::from_le_bytes([bmp[10], bmp[11], bmp[12], bmp[13]]) as usize;
    let dib_sz = u32::from_le_bytes([bmp[14], bmp[15], bmp[16], bmp[17]]) as usize;
    let w_i = i32::from_le_bytes([bmp[18], bmp[19], bmp[20], bmp[21]]);
    let h_i = i32::from_le_bytes([bmp[22], bmp[23], bmp[24], bmp[25]]);
    let planes = u16::from_le_bytes([bmp[26], bmp[27]]);
    let bpp = u16::from_le_bytes([bmp[28], bmp[29]]);
    let comp = u32::from_le_bytes([bmp[30], bmp[31], bmp[32], bmp[33]]);
    if pix_off < 54 || pix_off > bmp.len() || dib_sz < 40 || planes != 1 || comp != 0 {
        return None;
    }
    if w_i < 8 || h_i < 8 || (bpp != 24 && bpp != 32) {
        return None;
    }
    let (w, h, ch) = (w_i as usize, h_i as usize, (bpp / 8) as usize);
    let row_data = w.checked_mul(ch)?;
    let row_stride = (row_data + 3) & !3;
    let expected = pix_off.checked_add(row_stride.checked_mul(h)?)?;
    if bmp.len() != expected {
        return None;
    }
    for row in 0..h {
        let start = pix_off + row * row_stride;
        if bmp[start + row_data..start + row_stride].iter().any(|&b| b != 0) {
            return None;
        }
    }
    let npix = w.checked_mul(h)?;
    let mut out = Vec::with_capacity(17 + pix_off + npix.checked_mul(ch)?);
    out.extend_from_slice(b"PPB1");
    out.extend_from_slice(&(pix_off as u32).to_le_bytes());
    out.extend_from_slice(&(w as u32).to_le_bytes());
    out.extend_from_slice(&(h as u32).to_le_bytes());
    out.push(ch as u8);
    out.extend_from_slice(&bmp[..pix_off]);
    for c in 0..ch {
        for y in 0..h {
            let r_cur = pix_off + y * row_stride;
            let r_up = pix_off + y.saturating_sub(1) * row_stride;
            for x in 0..w {
                let cur = bmp[r_cur + x * ch + c];
                let left = if x > 0 { bmp[r_cur + (x - 1) * ch + c] } else { 0 };
                let up = if y > 0 { bmp[r_up + x * ch + c] } else { 0 };
                let up_left = if x > 0 && y > 0 { bmp[r_up + (x - 1) * ch + c] } else { 0 };
                out.push(cur.wrapping_sub(ptz_paeth(left, up, up_left)));
            }
        }
    }
    Some(out)
}

fn ptz_bmp_paeth_decode(enc: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if enc.len() < 17 || &enc[..4] != b"PPB1" {
        return Err("invalid PPB1 header".into());
    }
    let pix_off = u32::from_le_bytes([enc[4], enc[5], enc[6], enc[7]]) as usize;
    let w = u32::from_le_bytes([enc[8], enc[9], enc[10], enc[11]]) as usize;
    let h = u32::from_le_bytes([enc[12], enc[13], enc[14], enc[15]]) as usize;
    let ch = enc[16] as usize;
    if pix_off < 54 || w == 0 || h == 0 || (ch != 3 && ch != 4) || 17 + pix_off > enc.len() {
        return Err("PPB1 corrupt dimensions".into());
    }
    let npix = w.checked_mul(h).ok_or_else(|| "PPB1 size overflow".to_string())?;
    let total_res = npix.checked_mul(ch).ok_or_else(|| "PPB1 channel overflow".to_string())?;
    if enc.len() != 17 + pix_off + total_res {
        return Err("PPB1 payload length mismatch".into());
    }
    let row_stride = (w * ch + 3) & !3;
    let out_len = pix_off
        .checked_add(row_stride.checked_mul(h).ok_or_else(|| "PPB1 stride overflow".to_string())?)
        .ok_or_else(|| "PPB1 len overflow".to_string())?;
    if out_len > max_out {
        return Err("PPB1 decoded size exceeds cap".into());
    }
    let mut out = vec![0u8; out_len];
    out[..pix_off].copy_from_slice(&enc[17..17 + pix_off]);
    let mut p_idx = 17 + pix_off;
    for c in 0..ch {
        for y in 0..h {
            let r_cur = pix_off + y * row_stride;
            let r_up = pix_off + y.saturating_sub(1) * row_stride;
            for x in 0..w {
                let left = if x > 0 { out[r_cur + (x - 1) * ch + c] } else { 0 };
                let up = if y > 0 { out[r_up + x * ch + c] } else { 0 };
                let up_left = if x > 0 && y > 0 { out[r_up + (x - 1) * ch + c] } else { 0 };
                let val = enc[p_idx].wrapping_add(ptz_paeth(left, up, up_left));
                out[r_cur + x * ch + c] = val;
                p_idx += 1;
            }
        }
    }
    Ok(out)
}

fn ptz_stride_delta_encode(raw: &[u8], stride: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    for lane in 0..stride {
        let mut prev = 0u8;
        let mut idx = lane;
        while idx < raw.len() {
            let b = raw[idx];
            out.push(b.wrapping_sub(prev));
            prev = b;
            idx += stride;
        }
    }
    out
}

fn ptz_stride_delta_decode(enc: &[u8], raw_len: usize, stride: usize) -> Result<Vec<u8>, String> {
    if enc.len() != raw_len {
        return Err(format!("stride{} length mismatch: {} != {}", stride, enc.len(), raw_len));
    }
    let mut out = vec![0u8; raw_len];
    let q = raw_len / stride;
    let rem = raw_len % stride;
    let mut src_off = 0usize;
    for lane in 0..stride {
        let cnt = q + usize::from(lane < rem);
        let mut acc = 0u8;
        for k in 0..cnt {
            acc = acc.wrapping_add(enc[src_off + k]);
            out[lane + k * stride] = acc;
        }
        src_off += cnt;
    }
    Ok(out)
}

pub fn ptz_apply_filter(raw: &[u8], filter: PtzFilter) -> Option<Vec<u8>> {
    match filter {
        PtzFilter::None => Some(raw.to_vec()),
        PtzFilter::BcjX86 => {
            if raw.len() < 32 {
                return None;
            }
            let mut out = raw.to_vec();
            bcj_x86_encode(&mut out);
            ptz_bcj_jcc_pass(&mut out, true);
            Some(out)
        }
        PtzFilter::Poly4Bmp => poly4_snake_bmp_encode(raw),
        PtzFilter::BmpPaethPlane => ptz_bmp_paeth_encode(raw),
        PtzFilter::StrideDelta2 => Some(ptz_stride_delta_encode(raw, 2)),
        PtzFilter::StrideDelta4 => Some(ptz_stride_delta_encode(raw, 4)),
        PtzFilter::StrideDelta8 => Some(ptz_stride_delta_encode(raw, 8)),
        PtzFilter::Poly4SnakeDelta => Some(poly4_delta_encode(raw)),
        PtzFilter::Delta1 => Some(ptz_stride_delta_encode(raw, 1)),
    }
}

pub fn ptz_undo_filter(enc: &[u8], filter: PtzFilter, max_out: usize) -> Result<Vec<u8>, String> {
    if enc.len() > PTZ_MAX_CODEC_RAW || max_out > PTZ_MAX_CODEC_RAW {
        return Err("filter payload exceeds safety limit".into());
    }
    match filter {
        PtzFilter::None => Ok(enc.to_vec()),
        PtzFilter::BcjX86 => {
            let mut out = enc.to_vec();
            ptz_bcj_jcc_pass(&mut out, false);
            bcj_x86_decode(&mut out);
            Ok(out)
        }
        PtzFilter::Poly4Bmp => poly4_snake_bmp_decode(enc, max_out),
        PtzFilter::BmpPaethPlane => ptz_bmp_paeth_decode(enc, max_out),
        PtzFilter::StrideDelta2 => ptz_stride_delta_decode(enc, max_out, 2),
        PtzFilter::StrideDelta4 => ptz_stride_delta_decode(enc, max_out, 4),
        PtzFilter::StrideDelta8 => ptz_stride_delta_decode(enc, max_out, 8),
        PtzFilter::Poly4SnakeDelta => poly4_delta_decode(enc, max_out),
        PtzFilter::Delta1 => ptz_stride_delta_decode(enc, max_out, 1),
    }
}

pub fn ptz_is_high_entropy(raw: &[u8]) -> bool {
    if raw.len() < 4096 {
        return false;
    }
    if &raw[..2] == b"BM" || &raw[..2] == b"MZ" || (raw.len() >= 4 && &raw[..4] == b"\x7FELF") {
        return false;
    }
    let mut counts = [0u32; 256];
    let n1 = 2048usize;
    for &b in &raw[..n1] {
        counts[b as usize] += 1;
    }
    let mid = raw.len() / 2;
    let m0 = mid.saturating_sub(1024);
    for &b in &raw[m0..m0 + 2048] {
        counts[b as usize] += 1;
    }
    let tot = 4096.0f64;
    let mut ent = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = (c as f64) / tot;
            ent -= p * p.log2();
        }
    }
    ent > 7.88
}

pub fn ptz_detect_candidate_filters(raw: &[u8], deep: bool) -> Vec<PtzFilter> {
    let mut out = vec![PtzFilter::None];
    if raw.len() >= 54 && &raw[..2] == b"BM" {
        if ptz_bmp_paeth_encode(&raw[..raw.len().min(65536)]).is_some() || raw.len() > 65536 {
            out.push(PtzFilter::BmpPaethPlane);
        }
        if deep {
            out.push(PtzFilter::Poly4Bmp);
        }
        return out;
    }
    let is_exec = (raw.len() >= 4 && (&raw[..2] == b"MZ" || &raw[..4] == b"\x7FELF")) || {
        let samp = &raw[..raw.len().min(16384)];
        let calls = samp.iter().filter(|&&b| b == 0xE8 || b == 0xE9).count();
        calls * 64 >= samp.len() && samp.len() >= 512
    };
    if is_exec {
        out.push(PtzFilter::BcjX86);
    }
    let samp = &raw[..raw.len().min(8192)];
    if samp.len() >= 64 {
        let raw_small = samp.iter().filter(|&&b| b <= 4 || b >= 252).count();
        let mut best_stride = (0usize, raw_small);
        for &st in &[1usize, 2, 4, 8] {
            let mut sm = 0usize;
            for i in st..samp.len() {
                let d = samp[i].wrapping_sub(samp[i - st]);
                if d <= 4 || d >= 252 {
                    sm += 1;
                }
            }
            if sm > best_stride.1 + samp.len() / 8 {
                best_stride = (st, sm);
            }
        }
        match best_stride.0 {
            1 => out.push(PtzFilter::Delta1),
            2 => out.push(PtzFilter::StrideDelta2),
            4 => out.push(PtzFilter::StrideDelta4),
            8 => out.push(PtzFilter::StrideDelta8),
            _ => {}
        }
        if deep && raw.len() <= 512 * 1024 && best_stride.0 > 0 {
            out.push(PtzFilter::Poly4SnakeDelta);
        }
    }
    out
}

// ============================================================================
// 2. Compact Order-0 (`CRN1`) & 16-Context Order-1 rANS (`O1R1`)
// ============================================================================

pub(crate) fn ptz_norm_probs(counts: &[u64; 256], total: usize) -> [u16; 256] {
    let mut norm = [0u16; 256];
    if total == 0 {
        return norm;
    }
    let n_u128 = total as u128;
    let mut sum = 0i64;
    let mut max_sym = 0usize;
    let mut max_cnt = 0u64;
    for s in 0..256 {
        let c = counts[s];
        if c > 0 {
            let f = (((c as u128) * (PTZ_RANS_SCALE as u128)) / n_u128).max(1) as u16;
            norm[s] = f;
            sum += f as i64;
            if c > max_cnt {
                max_cnt = c;
                max_sym = s;
            }
        }
    }
    let target = PTZ_RANS_SCALE as i64;
    if sum < target {
        norm[max_sym] = (norm[max_sym] as i64 + (target - sum)) as u16;
    } else if sum > target {
        let mut excess = sum - target;
        while excess > 0 {
            let mut best_s = 256usize;
            let mut best_f = 1u16;
            for s in 0..256 {
                if norm[s] > best_f {
                    best_f = norm[s];
                    best_s = s;
                }
            }
            if best_s >= 256 {
                break;
            }
            let take = ((norm[best_s] - 1) as i64).min(excess);
            norm[best_s] -= take as u16;
            excess -= take;
        }
    }
    norm
}

fn ptz_push_v16(out: &mut Vec<u8>, v: u16) {
    if v < 128 {
        out.push(v as u8);
    } else {
        out.push(((v & 0x7F) as u8) | 0x80);
        out.push((v >> 7) as u8);
    }
}

fn ptz_read_v16(src: &[u8], pos: &mut usize) -> Result<u16, String> {
    let b0 = *src.get(*pos).ok_or_else(|| "crans truncated varint".to_string())?;
    *pos += 1;
    if b0 < 128 {
        return Ok(b0 as u16);
    }
    let b1 = *src.get(*pos).ok_or_else(|| "crans truncated varint hi".to_string())?;
    *pos += 1;
    Ok(((b0 & 0x7F) as u16) | ((b1 as u16) << 7))
}

pub(crate) fn ptz_write_freq_table(out: &mut Vec<u8>, norm: &[u16; 256]) {
    let active: Vec<(u8, u16)> = (0..256)
        .filter(|&s| norm[s] > 0)
        .map(|s| (s as u8, norm[s]))
        .collect();
    if active.len() == 1 {
        out.push(2);
        out.push(active[0].0);
    } else if active.len() <= 64 {
        out.push(0);
        out.push(active.len() as u8);
        for (sym, f) in active {
            out.push(sym);
            ptz_push_v16(out, f);
        }
    } else {
        out.push(1);
        let mut mask = [0u8; 32];
        for s in 0..256 {
            if norm[s] > 0 {
                mask[s >> 3] |= 1u8 << (s & 7);
            }
        }
        out.extend_from_slice(&mask);
        for s in 0..256 {
            if norm[s] > 0 {
                ptz_push_v16(out, norm[s]);
            }
        }
    }
}

pub(crate) fn ptz_read_freq_table(src: &[u8], pos: &mut usize) -> Result<[u16; 256], String> {
    let mode = *src.get(*pos).ok_or_else(|| "crans missing table mode".to_string())?;
    *pos += 1;
    let mut norm = [0u16; 256];
    let mut sum = 0u32;
    if mode == 2 {
        let sym = *src.get(*pos).ok_or_else(|| "crans missing solo sym".to_string())?;
        *pos += 1;
        norm[sym as usize] = PTZ_RANS_SCALE as u16;
        return Ok(norm);
    } else if mode == 0 {
        let cnt = *src.get(*pos).ok_or_else(|| "crans missing sparse count".to_string())? as usize;
        *pos += 1;
        for _ in 0..cnt {
            let sym = *src.get(*pos).ok_or_else(|| "crans missing sparse sym".to_string())?;
            *pos += 1;
            let f = ptz_read_v16(src, pos)?;
            if f == 0 || norm[sym as usize] != 0 {
                return Err("crans invalid sparse entry".into());
            }
            norm[sym as usize] = f;
            sum += f as u32;
        }
    } else if mode == 1 {
        let mask = src.get(*pos..*pos + 32).ok_or_else(|| "crans truncated mask".to_string())?;
        *pos += 32;
        for s in 0..256 {
            if (mask[s >> 3] & (1u8 << (s & 7))) != 0 {
                let f = ptz_read_v16(src, pos)?;
                if f == 0 {
                    return Err("crans zero active freq".into());
                }
                norm[s] = f;
                sum += f as u32;
            }
        }
    } else {
        return Err("crans unknown table mode".into());
    }
    if sum != PTZ_RANS_SCALE {
        return Err("crans freq table sum mismatch".into());
    }
    Ok(norm)
}

pub(crate) fn ptz_build_cum_lut(norm: &[u16; 256]) -> Result<([u32; 257], [u8; 4096]), String> {
    let mut cum = [0u32; 257];
    let mut lut = [0u8; 4096];
    for s in 0..256 {
        let st = cum[s] as usize;
        let en = st + (norm[s] as usize);
        cum[s + 1] = en as u32;
        if en > 4096 {
            return Err("crans lut overflow".into());
        }
        lut[st..en].fill(s as u8);
    }
    Ok((cum, lut))
}

pub fn ptz_crans_encode(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((input.len() * 3 / 4).max(32));
    out.extend_from_slice(b"CRN1");
    out.extend_from_slice(&(input.len() as u32).to_le_bytes());
    if input.is_empty() {
        return out;
    }
    let mut counts = [0u64; 256];
    for &b in input {
        counts[b as usize] += 1;
    }
    let norm = ptz_norm_probs(&counts, input.len());
    ptz_write_freq_table(&mut out, &norm);
    let mut cum = [0u32; 257];
    for s in 0..256 {
        cum[s + 1] = cum[s] + (norm[s] as u32);
    }
    let rcp = rans_build_rcp_table(&norm);
    let mut rev_bytes = Vec::with_capacity(input.len() / 2);
    let mut x = PTZ_RANS_L;
    for &sym in input.iter().rev() {
        let su = sym as usize;
        let f = norm[su] as u32;
        let x_max = ((PTZ_RANS_L >> PTZ_RANS_BITS) << 8) * f;
        while x >= x_max {
            rev_bytes.push((x & 0xFF) as u8);
            x >>= 8;
        }
        let (q, r) = rcp[su].div_rem(x);
        x = (q << PTZ_RANS_BITS) + cum[su] + r;
    }
    out.extend_from_slice(&x.to_le_bytes());
    out.extend(rev_bytes.iter().rev().copied());
    out
}

pub fn ptz_crans_decode(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if data.len() < 8 || &data[..4] != b"CRN1" {
        return Err("invalid CRN1 header".into());
    }
    let raw_len = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if raw_len > max_out {
        return Err("CRN1 exceeds safety cap".into());
    }
    if raw_len == 0 {
        return Ok(Vec::new());
    }
    let mut pos = 8usize;
    let norm = ptz_read_freq_table(data, &mut pos)?;
    let (cum, lut) = ptz_build_cum_lut(&norm)?;
    if pos + 4 > data.len() {
        return Err("CRN1 truncated state".into());
    }
    let mut x = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
    pos += 4;
    let mut out = Vec::with_capacity(raw_len);
    for _ in 0..raw_len {
        let slot = (x & (PTZ_RANS_SCALE - 1)) as usize;
        let s = lut[slot];
        out.push(s);
        let su = s as usize;
        x = (norm[su] as u32) * (x >> PTZ_RANS_BITS) + ((slot as u32) - cum[su]);
        while x < PTZ_RANS_L {
            let b = *data.get(pos).ok_or_else(|| "CRN1 truncated stream".to_string())?;
            pos += 1;
            x = (x << 8) | (b as u32);
        }
    }
    if pos != data.len() || x != PTZ_RANS_L {
        return Err("CRN1 end-state mismatch".into());
    }
    Ok(out)
}

pub fn ptz_o1rans_encode(input: &[u8]) -> Option<Vec<u8>> {
    if input.len() < 256 {
        return None;
    }
    let mut counts = [[0u64; 256]; 16];
    let mut totals = [0usize; 16];
    let mut prev = 0u8;
    for &b in input {
        let ctx = (prev >> 4) as usize;
        counts[ctx][b as usize] += 1;
        totals[ctx] += 1;
        prev = b;
    }
    let mut ctx_mask = 0u16;
    let mut norms = [[0u16; 256]; 16];
    let mut cums = [[0u32; 257]; 16];
    let mut rcps = [[BarrettDivU32::new(1); 256]; 16];
    for ctx in 0..16 {
        if totals[ctx] > 0 {
            ctx_mask |= 1u16 << ctx;
            norms[ctx] = ptz_norm_probs(&counts[ctx], totals[ctx]);
            rcps[ctx] = rans_build_rcp_table(&norms[ctx]);
            for s in 0..256 {
                cums[ctx][s + 1] = cums[ctx][s] + (norms[ctx][s] as u32);
            }
        }
    }
    let mut out = Vec::with_capacity((input.len() * 3 / 4).max(64));
    out.extend_from_slice(b"O1R1");
    out.extend_from_slice(&(input.len() as u32).to_le_bytes());
    out.extend_from_slice(&ctx_mask.to_le_bytes());
    for ctx in 0..16 {
        if (ctx_mask & (1u16 << ctx)) != 0 {
            ptz_write_freq_table(&mut out, &norms[ctx]);
        }
    }
    let mut rev_bytes = Vec::with_capacity(input.len() / 2);
    let mut x = PTZ_RANS_L;
    for i in (0..input.len()).rev() {
        let p = if i == 0 { 0u8 } else { input[i - 1] };
        let ctx = (p >> 4) as usize;
        let su = input[i] as usize;
        let f = norms[ctx][su] as u32;
        let x_max = ((PTZ_RANS_L >> PTZ_RANS_BITS) << 8) * f;
        while x >= x_max {
            rev_bytes.push((x & 0xFF) as u8);
            x >>= 8;
        }
        let (q, r) = rcps[ctx][su].div_rem(x);
        x = (q << PTZ_RANS_BITS) + cums[ctx][su] + r;
    }
    out.extend_from_slice(&x.to_le_bytes());
    out.extend(rev_bytes.iter().rev().copied());
    Some(out)
}

pub fn ptz_o1rans_decode(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if data.len() < 10 || &data[..4] != b"O1R1" {
        return Err("invalid O1R1 header".into());
    }
    let raw_len = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if raw_len > max_out {
        return Err("O1R1 exceeds safety cap".into());
    }
    let ctx_mask = u16::from_le_bytes([data[8], data[9]]);
    let mut pos = 10usize;
    let mut norms = [[0u16; 256]; 16];
    let mut cums = [[0u32; 257]; 16];
    let mut luts: Vec<[u8; 4096]> = vec![[0u8; 4096]; 16];
    for ctx in 0..16 {
        if (ctx_mask & (1u16 << ctx)) != 0 {
            norms[ctx] = ptz_read_freq_table(data, &mut pos)?;
            let (c, l) = ptz_build_cum_lut(&norms[ctx])?;
            cums[ctx] = c;
            luts[ctx] = l;
        }
    }
    if pos + 4 > data.len() {
        return Err("O1R1 truncated state".into());
    }
    let mut x = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
    pos += 4;
    let mut out = Vec::with_capacity(raw_len);
    let mut prev = 0u8;
    for _ in 0..raw_len {
        let ctx = (prev >> 4) as usize;
        if (ctx_mask & (1u16 << ctx)) == 0 {
            return Err("O1R1 inactive context encountered".into());
        }
        let slot = (x & (PTZ_RANS_SCALE - 1)) as usize;
        let s = luts[ctx][slot];
        out.push(s);
        prev = s;
        let su = s as usize;
        x = (norms[ctx][su] as u32) * (x >> PTZ_RANS_BITS) + ((slot as u32) - cums[ctx][su]);
        while x < PTZ_RANS_L {
            let b = *data.get(pos).ok_or_else(|| "O1R1 truncated stream".to_string())?;
            pos += 1;
            x = (x << 8) | (b as u32);
        }
    }
    if pos != data.len() || x != PTZ_RANS_L {
        return Err("O1R1 end-state mismatch".into());
    }
    Ok(out)
}

fn ptz_pack_substream(raw: &[u8], try_o1: bool) -> (u8, Vec<u8>) {
    let mut mode = 0u8;
    let mut best = raw.to_vec();
    let cr = ptz_crans_encode(raw);
    if cr.len() < best.len() {
        mode = 1;
        best = cr;
    }
    if try_o1 {
        if let Some(o1) = ptz_o1rans_encode(raw) {
            if o1.len() < best.len() {
                mode = 2;
                best = o1;
            }
        }
    }
    (mode, best)
}

fn ptz_unpack_substream(mode: u8, enc: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    match mode {
        0 => Ok(enc.to_vec()),
        1 => ptz_crans_decode(enc, max_out),
        2 => ptz_o1rans_decode(enc, max_out),
        _ => Err(format!("unknown substream mode {}", mode)),
    }
}

// ============================================================================
// 3. Carry-Safe 32/64-Bit Binary Range Coder (`PtzRangeEnc` / `PtzRangeDec`)
// ============================================================================

pub struct PtzRangeEnc {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

impl PtzRangeEnc {
    pub fn new(cap: usize) -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            cache: 0,
            cache_size: 1,
            out: Vec::with_capacity(cap.max(64)),
        }
    }

    #[inline(always)]
    fn shift_low(&mut self) {
        if (self.low as u32) < 0xFF00_0000 || (self.low >> 32) != 0 {
            let mut temp = self.cache;
            let carry = (self.low >> 32) as u8;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low >> 24) & 0xFF) as u8;
        }
        self.cache_size += 1;
        self.low = ((self.low as u32) << 8) as u64;
    }

    #[inline(always)]
    pub fn encode_bit(&mut self, prob: u16, bit: u8) {
        let p = (prob as u32).clamp(1, 4095);
        let bound = (self.range >> 12) * p;
        if bit == 1 {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        while self.range < PTZ_RC_TOP {
            self.range <<= 8;
            self.shift_low();
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

pub struct PtzRangeDec<'a> {
    src: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
    pub eof_overread: bool,
}

impl<'a> PtzRangeDec<'a> {
    pub fn new(src: &'a [u8]) -> Result<Self, String> {
        if src.len() < 5 {
            return Err("range stream shorter than 5 bytes".into());
        }
        let mut code = 0u32;
        for &b in &src[..5] {
            code = (code << 8) | (b as u32);
        }
        Ok(Self {
            src,
            pos: 5,
            range: u32::MAX,
            code,
            eof_overread: false,
        })
    }

    #[inline(always)]
    pub fn decode_bit(&mut self, prob: u16) -> u8 {
        let p = (prob as u32).clamp(1, 4095);
        let bound = (self.range >> 12) * p;
        let bit = if self.code < bound {
            self.range = bound;
            1
        } else {
            self.code -= bound;
            self.range -= bound;
            0
        };
        while self.range < PTZ_RC_TOP {
            self.range <<= 8;
            let nb = if self.pos < self.src.len() {
                let b = self.src[self.pos];
                self.pos += 1;
                b
            } else {
                self.eof_overread = true;
                0
            };
            self.code = (self.code << 8) | (nb as u32);
        }
        bit
    }
}

// ============================================================================
// 4. Codec 6: `PTZ-LZ2` (`PLZ2`) — Long-Window Split-Stream Rep-Offset LZ
// ============================================================================

fn ptz_push_uleb(dst: &mut Vec<u8>, mut v: usize) {
    while v >= 128 {
        dst.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    dst.push(v as u8);
}

fn ptz_read_uleb(src: &[u8], pos: &mut usize) -> Result<usize, String> {
    let mut v = 0usize;
    let mut shift = 0u32;
    loop {
        let b = *src.get(*pos).ok_or_else(|| "PLZ2 truncated varint".to_string())?;
        *pos += 1;
        v |= ((b & 0x7F) as usize) << shift;
        if (b & 0x80) == 0 {
            return Ok(v);
        }
        shift += 7;
        if shift > 28 {
            return Err("PLZ2 varint overflow".into());
        }
    }
}

fn ptz_dist_to_slot(dist: usize) -> (u8, u8, u32) {
    let d = (dist - 1) as u32;
    if d < 4 {
        return ((3 + d) as u8, 0, 0);
    }
    let msb = 31 - d.leading_zeros();
    let ebits = (msb - 1) as u8;
    let slot = 3 + 4 + ((msb - 2) * 2) + ((d >> ebits) & 1);
    let eval = d & ((1u32 << ebits) - 1);
    (slot as u8, ebits, eval)
}

fn ptz_slot_ebits(slot: u8) -> u8 {
    if slot < 7 {
        0
    } else {
        (slot - 5) >> 1
    }
}

fn ptz_slot_to_dist(slot: u8, eval: u32) -> Result<usize, String> {
    if slot < 3 || slot > 48 {
        return Err(format!("PLZ2 invalid dslot {}", slot));
    }
    if slot < 7 {
        return Ok((slot - 3) as usize + 1);
    }
    let ebits = ptz_slot_ebits(slot) as u32;
    let base = (2u32 + (((slot - 5) & 1) as u32)) << ebits;
    Ok((base + eval) as usize + 1)
}

fn ptz_lz2_find(
    input: &[u8],
    pos: usize,
    rep: &[usize; 3],
    h4: &[u32],
    h3: &[u32],
    prev: &[u32],
    win_mask: usize,
    max_chain: usize,
    min_pos: usize,
) -> (usize, usize, usize, i32) {
    let rem = input.len() - pos;
    if rem < 3 {
        return (0, 0, usize::MAX, 0);
    }
    let max_m = rem.min(65535);
    let mut best_len = 0usize;
    let mut best_dist = 0usize;
    let mut best_rep = usize::MAX;
    let mut best_score = 0i32;

    for (ri, &rd) in rep.iter().enumerate() {
        if rd > 0 && rd <= pos {
            let c = pos - rd;
            if c >= min_pos && input[c] == input[pos] && input[c + 1] == input[pos + 1] && input[c + 2] == input[pos + 2] {
                let mut l = 3usize;
                while l < max_m && input[c + l] == input[pos + l] {
                    l += 1;
                }
                let score = (l as i32) * 9 - (2 + (ri as i32) * 2);
                if score > best_score {
                    best_score = score;
                    best_len = l;
                    best_dist = rd;
                    best_rep = ri;
                }
            }
        }
    }

    if rem >= 3 {
        let key3 = ((input[pos] as usize) | ((input[pos + 1] as usize) << 8) | ((input[pos + 2] as usize) << 16))
            .wrapping_mul(2654435761usize) >> 17;
        let c3 = h3[key3 & 0x7FFF];
        if c3 != u32::MAX {
            let c = c3 as usize;
            if c >= min_pos && c < pos && (pos - c) <= 8192
                && input[c] == input[pos] && input[c + 1] == input[pos + 1] && input[c + 2] == input[pos + 2]
            {
                let mut l = 3usize;
                while l < max_m && input[c + l] == input[pos + l] {
                    l += 1;
                }
                let dist = pos - c;
                let (_, eb, _) = ptz_dist_to_slot(dist);
                let score = (l as i32) * 9 - (5 + eb as i32);
                if score > best_score {
                    best_score = score;
                    best_len = l;
                    best_dist = dist;
                    best_rep = usize::MAX;
                }
            }
        }
    }

    if rem >= 4 && best_len < 128 {
        let v = u32::from_le_bytes([input[pos], input[pos + 1], input[pos + 2], input[pos + 3]]);
        let h = (v.wrapping_mul(2654435761u32) >> 14) as usize;
        let mut cand = h4[h & 0x3FFFF];
        let mut chain = 0usize;
        while cand != u32::MAX && chain < max_chain {
            let c = cand as usize;
            if c < min_pos || c >= pos || (pos - c) > win_mask {
                break;
            }
            if input[c] == input[pos]
                && input[c + 1] == input[pos + 1]
                && input[c + 2] == input[pos + 2]
                && input[c + 3] == input[pos + 3]
            {
                let mut l = 4usize;
                while l < max_m && input[c + l] == input[pos + l] {
                    l += 1;
                }
                let dist = pos - c;
                if l >= 4 || dist <= 8192 {
                    let (_, eb, _) = ptz_dist_to_slot(dist);
                    let score = (l as i32) * 9 - (5 + eb as i32);
                    if score > best_score {
                        best_score = score;
                        best_len = l;
                        best_dist = dist;
                        best_rep = usize::MAX;
                    }
                }
                if l >= 192 {
                    break;
                }
            }
            let nxt = prev[c & win_mask];
            if nxt >= cand {
                break;
            }
            cand = nxt;
            chain += 1;
        }
    }

    (best_len, best_dist, best_rep, best_score)
}

pub fn ptz_lz2_encode(input: &[u8], depth: u8) -> Vec<u8> {
    if input.is_empty() {
        let mut out = Vec::with_capacity(8);
        out.extend_from_slice(b"PLZ2");
        out.extend_from_slice(&0u32.to_le_bytes());
        return out;
    }
    let (win_size, max_chain, do_lazy) = match depth {
        0 => (512 * 1024usize, 16usize, false),
        1 => (2 * 1024 * 1024usize, 64usize, true),
        _ => (4 * 1024 * 1024usize, 192usize, true),
    };
    let win_mask = win_size - 1;
    let mut h4 = vec![u32::MAX; 1 << 18];
    let mut h3 = vec![u32::MAX; 1 << 15];
    let mut prev = vec![u32::MAX; win_size.min(input.len().next_power_of_two().max(4096))];
    let pmask = prev.len() - 1;

    let insert_at = |k: usize, h4: &mut [u32], h3: &mut [u32], prev: &mut [u32]| {
        if k + 3 <= input.len() {
            let key3 = ((input[k] as usize) | ((input[k + 1] as usize) << 8) | ((input[k + 2] as usize) << 16))
                .wrapping_mul(2654435761usize) >> 17;
            h3[key3 & 0x7FFF] = k as u32;
        }
        if k + 4 <= input.len() {
            let v = u32::from_le_bytes([input[k], input[k + 1], input[k + 2], input[k + 3]]);
            let h = (v.wrapping_mul(2654435761u32) >> 14) as usize;
            prev[k & pmask] = h4[h & 0x3FFFF];
            h4[h & 0x3FFFF] = k as u32;
        }
    };

    let mut lits = Vec::with_capacity(input.len() / 2);
    let mut toks = Vec::with_capacity(input.len() / 6);
    let mut dslots = Vec::with_capacity(input.len() / 6);
    let mut elens = Vec::with_capacity(1024);
    let mut ebits = Vec::with_capacity(input.len() / 8);
    let mut bit_acc = 0u64;
    let mut bit_cnt = 0u32;
    let mut num_seqs = 0u32;

    let mut rep = [1usize, 4usize, 8usize];
    let mut pos = 0usize;
    let mut lit_start = 0usize;

    while pos < input.len() {
        let min_pos = pos.saturating_sub(win_mask.min(pmask));
        let (mut mlen, mut mdist, mut mrep, mscore) =
            ptz_lz2_find(input, pos, &rep, &h4, &h3, &prev, win_mask.min(pmask), max_chain, min_pos);
        insert_at(pos, &mut h4, &mut h3, &mut prev);

        if mlen >= 3 {
            if do_lazy && mlen < 48 && pos + 1 < input.len() {
                let min_p2 = (pos + 1).saturating_sub(win_mask.min(pmask));
                let (nl, _, _, nscore) =
                    ptz_lz2_find(input, pos + 1, &rep, &h4, &h3, &prev, win_mask.min(pmask), max_chain / 2, min_p2);
                if nl >= 3 && nscore >= mscore + 14 {
                    pos += 1;
                    continue;
                }
            }
            let ll = pos - lit_start;
            lits.extend_from_slice(&input[lit_start..pos]);
            let ml_v = mlen - 3;
            let ll_c = ll.min(15) as u8;
            let ml_c = ml_v.min(15) as u8;
            toks.push((ll_c << 4) | ml_c);
            if ll >= 15 {
                ptz_push_uleb(&mut elens, ll - 15);
            }
            if ml_v >= 15 {
                ptz_push_uleb(&mut elens, ml_v - 15);
            }
            if mrep < 3 {
                dslots.push(mrep as u8);
                if mrep == 1 {
                    rep.swap(0, 1);
                } else if mrep == 2 {
                    let r = rep[2];
                    rep[2] = rep[1];
                    rep[1] = rep[0];
                    rep[0] = r;
                }
            } else {
                let (sl, eb, ev) = ptz_dist_to_slot(mdist);
                dslots.push(sl);
                if eb > 0 {
                    bit_acc |= (ev as u64) << bit_cnt;
                    bit_cnt += eb as u32;
                    while bit_cnt >= 8 {
                        ebits.push((bit_acc & 0xFF) as u8);
                        bit_acc >>= 8;
                        bit_cnt -= 8;
                    }
                }
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = mdist;
            }
            num_seqs += 1;
            let end = pos + mlen;
            let step = if mlen > 32 { 2 } else { 1 };
            let mut k = pos + 1;
            while k < end {
                insert_at(k, &mut h4, &mut h3, &mut prev);
                k += step;
            }
            if step > 1 && end > 2 {
                insert_at(end - 1, &mut h4, &mut h3, &mut prev);
            }
            pos = end;
            lit_start = pos;
            mlen = 0;
            mdist = 0;
            mrep = usize::MAX;
            let _ = (mlen, mdist, mrep);
        } else {
            pos += 1;
        }
    }
    if bit_cnt > 0 {
        ebits.push((bit_acc & 0xFF) as u8);
    }
    let tail_lits = input.len() - lit_start;
    lits.extend_from_slice(&input[lit_start..]);

    let (ml, pl) = ptz_pack_substream(&lits, depth >= 1);
    let (mt, pt) = ptz_pack_substream(&toks, false);
    let (md, pd) = ptz_pack_substream(&dslots, false);
    let (me, pe) = ptz_pack_substream(&elens, false);

    let mut out = Vec::with_capacity(48 + pl.len() + pt.len() + pd.len() + pe.len() + ebits.len());
    out.extend_from_slice(b"PLZ2");
    out.extend_from_slice(&(input.len() as u32).to_le_bytes());
    out.extend_from_slice(&num_seqs.to_le_bytes());
    out.extend_from_slice(&(tail_lits as u32).to_le_bytes());
    out.extend_from_slice(&[ml, mt, md, me]);
    out.extend_from_slice(&(lits.len() as u32).to_le_bytes());
    out.extend_from_slice(&(pl.len() as u32).to_le_bytes());
    out.extend_from_slice(&(toks.len() as u32).to_le_bytes());
    out.extend_from_slice(&(pt.len() as u32).to_le_bytes());
    out.extend_from_slice(&(dslots.len() as u32).to_le_bytes());
    out.extend_from_slice(&(pd.len() as u32).to_le_bytes());
    out.extend_from_slice(&(elens.len() as u32).to_le_bytes());
    out.extend_from_slice(&(pe.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ebits.len() as u32).to_le_bytes());
    out.extend_from_slice(&pl);
    out.extend_from_slice(&pt);
    out.extend_from_slice(&pd);
    out.extend_from_slice(&pe);
    out.extend_from_slice(&ebits);
    out
}

pub fn ptz_lz2_decode(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if data.len() < 8 || &data[..4] != b"PLZ2" {
        return Err("invalid PLZ2 header".into());
    }
    let raw_len = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if raw_len > max_out {
        return Err("PLZ2 exceeds safety cap".into());
    }
    if raw_len == 0 {
        return Ok(Vec::new());
    }
    if data.len() < 56 {
        return Err("PLZ2 truncated header".into());
    }
    let rd32 = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]) as usize;
    let num_seqs = rd32(8);
    let tail_lits = rd32(12);
    let (ml, mt, md, me) = (data[16], data[17], data[18], data[19]);
    let (lits_raw, lits_c) = (rd32(20), rd32(24));
    let (toks_raw, toks_c) = (rd32(28), rd32(32));
    let (dsl_raw, dsl_c) = (rd32(36), rd32(40));
    let (el_raw, el_c) = (rd32(44), rd32(48));
    let eb_len = rd32(52);
    let total_payload = lits_c
        .checked_add(toks_c)
        .and_then(|v| v.checked_add(dsl_c))
        .and_then(|v| v.checked_add(el_c))
        .and_then(|v| v.checked_add(eb_len))
        .ok_or_else(|| "PLZ2 size overflow".to_string())?;
    if 56 + total_payload != data.len() || toks_raw != num_seqs || dsl_raw != num_seqs {
        return Err("PLZ2 stream length mismatch".into());
    }
    if lits_raw > max_out
        || toks_raw > max_out
        || dsl_raw > max_out
        || el_raw > max_out.saturating_mul(2).max(1024)
    {
        return Err("PLZ2 substream size exceeds safety cap".into());
    }
    let mut off = 56usize;
    let lits = ptz_unpack_substream(ml, &data[off..off + lits_c], lits_raw)?;
    off += lits_c;
    let toks = ptz_unpack_substream(mt, &data[off..off + toks_c], toks_raw)?;
    off += toks_c;
    let dslots = ptz_unpack_substream(md, &data[off..off + dsl_c], dsl_raw)?;
    off += dsl_c;
    let elens = ptz_unpack_substream(me, &data[off..off + el_c], el_raw)?;
    off += el_c;
    if lits.len() != lits_raw
        || toks.len() != num_seqs
        || dslots.len() != num_seqs
        || elens.len() != el_raw
    {
        return Err("PLZ2 unpacked substream length mismatch".into());
    }
    let ebits = &data[off..off + eb_len];

    let mut out = Vec::with_capacity(raw_len);
    let mut lit_pos = 0usize;
    let mut el_pos = 0usize;
    let mut eb_pos = 0usize;
    let mut bit_acc = 0u64;
    let mut bit_cnt = 0u32;
    let mut rep = [1usize, 4usize, 8usize];

    for seq in 0..num_seqs {
        let tk = toks[seq];
        let mut ll = (tk >> 4) as usize;
        if ll == 15 {
            ll = ll
                .checked_add(ptz_read_uleb(&elens, &mut el_pos)?)
                .ok_or_else(|| "PLZ2 literal length overflow".to_string())?;
        }
        let mut mlen = ((tk & 0x0F) as usize) + 3;
        if (tk & 0x0F) == 15 {
            mlen = mlen
                .checked_add(ptz_read_uleb(&elens, &mut el_pos)?)
                .ok_or_else(|| "PLZ2 match length overflow".to_string())?;
        }
        let lit_end = lit_pos
            .checked_add(ll)
            .ok_or_else(|| "PLZ2 literal offset overflow".to_string())?;
        let out_end = out
            .len()
            .checked_add(ll)
            .and_then(|v| v.checked_add(mlen))
            .ok_or_else(|| "PLZ2 output length overflow".to_string())?;
        if lit_end > lits.len() || out_end > raw_len {
            return Err("PLZ2 literal/match overflow".into());
        }
        out.extend_from_slice(&lits[lit_pos..lit_end]);
        lit_pos = lit_end;

        let slot = dslots[seq];
        let dist = if slot < 3 {
            let d = rep[slot as usize];
            if slot == 1 {
                rep.swap(0, 1);
            } else if slot == 2 {
                let r = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = r;
            }
            d
        } else {
            if slot > 48 {
                return Err(format!("PLZ2 invalid dslot {}", slot));
            }
            let need = ptz_slot_ebits(slot);
            while bit_cnt < need as u32 {
                let b = *ebits.get(eb_pos).ok_or_else(|| "PLZ2 truncated ebits".to_string())?;
                eb_pos += 1;
                bit_acc |= (b as u64) << bit_cnt;
                bit_cnt += 8;
            }
            let mask = (1u64 << need) - 1;
            let eval = (bit_acc & mask) as u32;
            bit_acc >>= need as u32;
            bit_cnt -= need as u32;
            let d = ptz_slot_to_dist(slot, eval)?;
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = d;
            d
        };
        if dist == 0 || dist > out.len() {
            return Err("PLZ2 invalid match distance".into());
        }
        let start = out.len() - dist;
        if dist >= mlen {
            out.extend_from_within(start..start + mlen);
        } else {
            for k in 0..mlen {
                let b = out[start + k];
                out.push(b);
            }
        }
    }
    if lit_pos.checked_add(tail_lits) != Some(lits.len())
        || out.len().checked_add(tail_lits) != Some(raw_len)
    {
        return Err("PLZ2 trailing literal mismatch".into());
    }
    out.extend_from_slice(&lits[lit_pos..lit_pos + tail_lits]);
    Ok(out)
}

// ============================================================================
// 5. Codec 7: `PTZ-BWT` (`PBW2`) — O(N) SA-IS + MTF + Base-2 ZeroRLE + RC
// ============================================================================

fn ptz_sais_induce(text: &[u32], sa: &mut [u32], t: &[bool], k: usize, bkt: &mut [usize], counts: &[usize]) {
    let n = text.len();
    bkt[0] = 0;
    for c in 1..k {
        bkt[c] = bkt[c - 1] + counts[c - 1];
    }
    for i in 0..n {
        let s = sa[i];
        if s != u32::MAX && s > 0 {
            let j = (s - 1) as usize;
            if !t[j] {
                let c = text[j] as usize;
                sa[bkt[c]] = j as u32;
                bkt[c] += 1;
            }
        }
    }
    let mut sum = 0usize;
    for c in 0..k {
        sum += counts[c];
        bkt[c] = sum;
    }
    for i in (0..n).rev() {
        let s = sa[i];
        if s != u32::MAX && s > 0 {
            let j = (s - 1) as usize;
            if t[j] {
                let c = text[j] as usize;
                bkt[c] -= 1;
                sa[bkt[c]] = j as u32;
            }
        }
    }
}

fn ptz_sais_u32(text: &[u32], k: usize) -> Vec<u32> {
    let n = text.len();
    if n <= 1 {
        return if n == 1 { vec![0] } else { Vec::new() };
    }
    let mut t = vec![false; n];
    t[n - 1] = true;
    for i in (0..n - 1).rev() {
        t[i] = text[i] < text[i + 1] || (text[i] == text[i + 1] && t[i + 1]);
    }
    let mut counts = vec![0usize; k];
    for &c in text {
        counts[c as usize] += 1;
    }
    let mut bkt = vec![0usize; k];
    let mut sum = 0usize;
    for c in 0..k {
        sum += counts[c];
        bkt[c] = sum;
    }
    let mut sa = vec![u32::MAX; n];
    let is_lms = |idx: usize, tb: &[bool]| idx > 0 && tb[idx] && !tb[idx - 1];
    for i in 1..n {
        if is_lms(i, &t) {
            let c = text[i] as usize;
            bkt[c] -= 1;
            sa[bkt[c]] = i as u32;
        }
    }
    ptz_sais_induce(text, &mut sa, &t, k, &mut bkt, &counts);

    let mut lms_sorted = Vec::new();
    for &s in &sa {
        let u = s as usize;
        if is_lms(u, &t) {
            lms_sorted.push(u);
        }
    }
    let n1 = lms_sorted.len();
    let mut name_map = vec![u32::MAX; n];
    let mut name = 0u32;
    let mut prev_lms = lms_sorted[0];
    name_map[prev_lms] = 0;
    for &cur in &lms_sorted[1..] {
        let mut diff = false;
        let mut off = 0usize;
        while off < n {
            if prev_lms + off >= n || cur + off >= n {
                diff = true;
                break;
            }
            if text[prev_lms + off] != text[cur + off] || t[prev_lms + off] != t[cur + off] {
                diff = true;
                break;
            }
            if off > 0 && (is_lms(prev_lms + off, &t) || is_lms(cur + off, &t)) {
                if is_lms(prev_lms + off, &t) != is_lms(cur + off, &t) {
                    diff = true;
                }
                break;
            }
            off += 1;
        }
        if diff {
            name += 1;
        }
        name_map[cur] = name;
        prev_lms = cur;
    }
    let mut s1 = Vec::with_capacity(n1);
    let mut p1 = Vec::with_capacity(n1);
    for i in 1..n {
        if is_lms(i, &t) {
            p1.push(i as u32);
            s1.push(name_map[i]);
        }
    }
    let sa1 = if (name as usize) + 1 < n1 {
        ptz_sais_u32(&s1, (name as usize) + 1)
    } else {
        let mut tmp = vec![0u32; n1];
        for (idx, &v) in s1.iter().enumerate() {
            tmp[v as usize] = idx as u32;
        }
        tmp
    };

    sa.fill(u32::MAX);
    sum = 0;
    for c in 0..k {
        sum += counts[c];
        bkt[c] = sum;
    }
    for &idx1 in sa1.iter().rev() {
        let orig = p1[idx1 as usize];
        let c = text[orig as usize] as usize;
        bkt[c] -= 1;
        sa[bkt[c]] = orig;
    }
    ptz_sais_induce(text, &mut sa, &t, k, &mut bkt, &counts);
    sa
}

fn ptz_adapt_rc(prob: &mut u16, bit: u8, rate: u32) {
    if bit == 0 {
        *prob -= (*prob >> rate).min(*prob - 1);
    } else {
        let inc = (4096 - *prob) >> rate;
        *prob = (*prob + inc.max(1)).min(4095);
    }
}

fn ptz_bwt_encode_block(block: &[u8]) -> Vec<u8> {
    let n = block.len();
    let mut primary_idx = 0u32;
    let mut bwt = Vec::with_capacity(n);
    if n <= 1 || block.iter().all(|&b| b == block[0]) {
        bwt.extend_from_slice(block);
    } else {
        let mut dbl = Vec::with_capacity(n * 2 + 1);
        for &b in block {
            dbl.push((b as u32) + 1);
        }
        for &b in block {
            dbl.push((b as u32) + 1);
        }
        dbl.push(0);
        let sa = ptz_sais_u32(&dbl, 257);
        for &s in &sa {
            let u = s as usize;
            if u < n {
                if u == 0 {
                    primary_idx = bwt.len() as u32;
                }
                let ch = if u == 0 { block[n - 1] } else { block[u - 1] };
                bwt.push(ch);
            }
        }
    }

    let mut mtf_tbl = [0u8; 256];
    for i in 0..256 {
        mtf_tbl[i] = i as u8;
    }
    let mut tokens: Vec<u16> = Vec::with_capacity(n / 2 + 16);
    let mut zrun = 0usize;
    let flush_z = |zr: &mut usize, dst: &mut Vec<u16>| {
        while *zr > 0 {
            let v = *zr - 1;
            dst.push((v & 1) as u16);
            *zr = v >> 1;
        }
    };
    for &b in &bwt {
        if mtf_tbl[0] == b {
            zrun += 1;
        } else {
            flush_z(&mut zrun, &mut tokens);
            let mut pos = 1usize;
            while mtf_tbl[pos] != b {
                pos += 1;
            }
            let tmp = b;
            mtf_tbl.copy_within(0..pos, 1);
            mtf_tbl[0] = tmp;
            tokens.push((pos as u16) + 1);
        }
    }
    flush_z(&mut zrun, &mut tokens);

    let mut rc = PtzRangeEnc::new(tokens.len() / 2);
    let mut p_is_nz = [2048u16; 16];
    let mut p_run = [[2048u16; 16]; 2];
    let mut p_nz_tier = [[2048u16; 9]; 16];
    let mut p_nz_bit = [2048u16; 512];
    let mut prev_state = 0usize;
    let mut run_pos = 0usize;
    let mut prev_run_b = 0usize;

    for &tok in &tokens {
        if tok <= 1 {
            rc.encode_bit(p_is_nz[prev_state], 0);
            ptz_adapt_rc(&mut p_is_nz[prev_state], 0, 4);
            let rb = tok as u8;
            let rp = run_pos.min(15);
            rc.encode_bit(p_run[prev_run_b][rp], rb);
            ptz_adapt_rc(&mut p_run[prev_run_b][rp], rb, 4);
            prev_run_b = rb as usize;
            run_pos += 1;
            prev_state = (prev_state >> 1).min(3);
        } else {
            rc.encode_bit(p_is_nz[prev_state], 1);
            ptz_adapt_rc(&mut p_is_nz[prev_state], 1, 4);
            run_pos = 0;
            let rank = (tok - 1) as usize;
            let tier = if rank == 1 {
                0
            } else if rank == 2 {
                1
            } else if rank == 3 {
                2
            } else if rank < 8 {
                3
            } else if rank < 16 {
                4
            } else if rank < 32 {
                5
            } else if rank < 64 {
                6
            } else if rank < 128 {
                7
            } else {
                8
            };
            for t_i in 0..8 {
                let is_more = if tier > t_i { 1u8 } else { 0u8 };
                rc.encode_bit(p_nz_tier[prev_state][t_i], is_more);
                ptz_adapt_rc(&mut p_nz_tier[prev_state][t_i], is_more, 4);
                if is_more == 0 {
                    break;
                }
            }
            if tier >= 3 {
                let nbits = tier - 1;
                let base = 1usize << nbits;
                let rem = rank - base;
                let mut ctx = base;
                for bi in (0..nbits).rev() {
                    let bit = ((rem >> bi) & 1) as u8;
                    rc.encode_bit(p_nz_bit[ctx & 511], bit);
                    ptz_adapt_rc(&mut p_nz_bit[ctx & 511], bit, 5);
                    ctx = (ctx << 1) | (bit as usize);
                }
            }
            prev_state = (4 + tier.min(11)).min(15);
        }
    }
    let payload = rc.finish();
    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&primary_idx.to_le_bytes());
    out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

fn ptz_bwt_decode_block(enc: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if enc.len() < 12 {
        return Err("PBW2 truncated block".into());
    }
    let n = u32::from_le_bytes([enc[0], enc[1], enc[2], enc[3]]) as usize;
    let primary_idx = u32::from_le_bytes([enc[4], enc[5], enc[6], enc[7]]) as usize;
    let tok_cnt = u32::from_le_bytes([enc[8], enc[9], enc[10], enc[11]]) as usize;
    if n > max_out || tok_cnt > n || (n > 0 && primary_idx >= n) {
        return Err("PBW2 invalid block header".into());
    }
    let mut dec = PtzRangeDec::new(&enc[12..])?;
    let mut p_is_nz = [2048u16; 16];
    let mut p_run = [[2048u16; 16]; 2];
    let mut p_nz_tier = [[2048u16; 9]; 16];
    let mut p_nz_bit = [2048u16; 512];
    let mut prev_state = 0usize;
    let mut run_pos = 0usize;
    let mut prev_run_b = 0usize;

    let mut mtf_tbl = [0u8; 256];
    for i in 0..256 {
        mtf_tbl[i] = i as u8;
    }
    let mut bwt = Vec::with_capacity(n.min(1 << 20));
    let mut zacc = 0usize;
    let mut zpow = 1usize;

    for _ in 0..tok_cnt {
        let is_nz = dec.decode_bit(p_is_nz[prev_state]);
        ptz_adapt_rc(&mut p_is_nz[prev_state], is_nz, 4);
        if is_nz == 0 {
            let rp = run_pos.min(15);
            let rb = dec.decode_bit(p_run[prev_run_b][rp]);
            ptz_adapt_rc(&mut p_run[prev_run_b][rp], rb, 4);
            let inc = (1usize + rb as usize)
                .checked_mul(zpow)
                .ok_or_else(|| "PBW2 zero run mul overflow".to_string())?;
            zacc = zacc
                .checked_add(inc)
                .ok_or_else(|| "PBW2 zero run add overflow".to_string())?;
            if zpow == 0 || zpow > n {
                return Err("PBW2 zero run shift overflow".into());
            }
            zpow = zpow.saturating_mul(2);
            prev_run_b = rb as usize;
            run_pos += 1;
            prev_state = (prev_state >> 1).min(3);
            if bwt.len().saturating_add(zacc) > n {
                return Err("PBW2 zero run overflow".into());
            }
        } else {
            if zacc > 0 {
                if bwt.len() + zacc > n {
                    return Err("PBW2 flush overflow".into());
                }
                bwt.resize(bwt.len() + zacc, mtf_tbl[0]);
                zacc = 0;
                zpow = 1;
            }
            run_pos = 0;
            let mut tier = 0usize;
            while tier < 8 {
                let more = dec.decode_bit(p_nz_tier[prev_state][tier]);
                ptz_adapt_rc(&mut p_nz_tier[prev_state][tier], more, 4);
                if more == 0 {
                    break;
                }
                tier += 1;
            }
            let rank = if tier < 3 {
                tier + 1
            } else {
                let nbits = tier - 1;
                let base = 1usize << nbits;
                let mut rem = 0usize;
                let mut ctx = base;
                for _ in 0..nbits {
                    let bit = dec.decode_bit(p_nz_bit[ctx & 511]);
                    ptz_adapt_rc(&mut p_nz_bit[ctx & 511], bit, 5);
                    rem = (rem << 1) | (bit as usize);
                    ctx = (ctx << 1) | (bit as usize);
                }
                base + rem
            };
            if rank >= 256 || bwt.len() >= n {
                return Err("PBW2 invalid MTF rank".into());
            }
            let ch = mtf_tbl[rank];
            mtf_tbl.copy_within(0..rank, 1);
            mtf_tbl[0] = ch;
            bwt.push(ch);
            prev_state = (4 + tier.min(11)).min(15);
        }
    }
    if zacc > 0 {
        if bwt.len() + zacc > n {
            return Err("PBW2 trailing zero run overflow".into());
        }
        bwt.resize(bwt.len() + zacc, mtf_tbl[0]);
    }
    if bwt.len() != n {
        return Err(format!("PBW2 decoded bwt len {} != {}", bwt.len(), n));
    }
    if n <= 1 {
        return Ok(bwt);
    }

    let mut counts = [0usize; 256];
    for &b in &bwt {
        counts[b as usize] += 1;
    }
    let mut starts = [0usize; 256];
    let mut acc = 0usize;
    for c in 0..256 {
        starts[c] = acc;
        acc += counts[c];
    }
    let mut lf = vec![0u32; n];
    for i in 0..n {
        let c = bwt[i] as usize;
        lf[i] = starts[c] as u32;
        starts[c] += 1;
    }
    let mut out = vec![0u8; n];
    let mut idx = primary_idx;
    for i in (0..n).rev() {
        out[i] = bwt[idx];
        idx = lf[idx] as usize;
    }
    Ok(out)
}

pub fn ptz_bwt_encode(input: &[u8]) -> Vec<u8> {
    const CHUNK: usize = 1024 * 1024;
    let mut out = Vec::with_capacity(input.len() / 2 + 32);
    out.extend_from_slice(b"PBW2");
    out.extend_from_slice(&(input.len() as u32).to_le_bytes());
    if input.is_empty() {
        out.extend_from_slice(&0u32.to_le_bytes());
        return out;
    }
    let n_chunks = (input.len() + CHUNK - 1) / CHUNK;
    out.extend_from_slice(&(n_chunks as u32).to_le_bytes());
    for ch in input.chunks(CHUNK) {
        let blk = ptz_bwt_encode_block(ch);
        out.extend_from_slice(&(blk.len() as u32).to_le_bytes());
        out.extend_from_slice(&blk);
    }
    out
}

pub fn ptz_bwt_decode(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if data.len() < 12 || &data[..4] != b"PBW2" {
        return Err("invalid PBW2 header".into());
    }
    let raw_len = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let n_chunks = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
    if raw_len > max_out {
        return Err("PBW2 exceeds safety cap".into());
    }
    if raw_len == 0 && n_chunks == 0 {
        return Ok(Vec::new());
    }
    let mut pos = 12usize;
    let mut out = Vec::with_capacity(raw_len);
    for _ in 0..n_chunks {
        let blen = u32::from_le_bytes(
            data.get(pos..pos + 4)
                .ok_or_else(|| "PBW2 truncated chunk len".to_string())?
                .try_into()
                .map_err(|_| "PBW2 slice".to_string())?,
        ) as usize;
        pos += 4;
        let slice = data.get(pos..pos + blen).ok_or_else(|| "PBW2 truncated chunk".to_string())?;
        pos += blen;
        let blk = ptz_bwt_decode_block(slice, raw_len.saturating_sub(out.len()))?;
        out.extend_from_slice(&blk);
    }
    if pos != data.len() || out.len() != raw_len {
        return Err("PBW2 total length mismatch".into());
    }
    Ok(out)
}

// ============================================================================
// 6. Codec 8: `PTZ-CM` (`PCM2`) — 5-Model Logistic Context Mixer + Hash-Match
// ============================================================================

struct PtzLogisticTables {
    stretch: [i16; 4096],
    squash: [u16; 4096],
}

fn ptz_cm_tables() -> &'static PtzLogisticTables {
    static TBL: OnceLock<PtzLogisticTables> = OnceLock::new();
    TBL.get_or_init(|| {
        let mut stretch = [0i16; 4096];
        for p in 1..4096usize {
            let pf = (p as f64) / 4096.0;
            let s = (pf / (1.0 - pf)).ln() * 256.0;
            stretch[p] = s.round().clamp(-2047.0, 2047.0) as i16;
        }
        stretch[0] = -2047;
        let mut squash = [2048u16; 4096];
        for i in 0..4096usize {
            let x = (i as i32 - 2048) as f64;
            let sq = 4096.0 / (1.0 + (-x / 256.0).exp());
            squash[i] = sq.round().clamp(1.0, 4095.0) as u16;
        }
        PtzLogisticTables { stretch, squash }
    })
}

struct PtzCmEngine {
    o0: [u16; 256],
    o1: Vec<u16>,
    o2: Vec<u16>,
    o3: Vec<u16>,
    o4: Vec<u16>,
    match_ht: Vec<u32>,
    weights: [[i32; 6]; 128],
    hist: Vec<u8>,
    match_pos: usize,
    match_len: usize,
    p_hist: u32,
}

impl PtzCmEngine {
    fn new(cap_hist: usize) -> Self {
        Self {
            o0: [2048u16; 256],
            o1: vec![2048u16; 65536],
            o2: vec![2048u16; 1 << 18],
            o3: vec![2048u16; 1 << 19],
            o4: vec![2048u16; 1 << 19],
            match_ht: vec![u32::MAX; 1 << 18],
            weights: [[384, 640, 768, 768, 768, 768]; 128],
            hist: Vec::with_capacity(cap_hist.min(4 * 1024 * 1024)),
            match_pos: 0,
            match_len: 0,
            p_hist: 0,
        }
    }

    #[inline(always)]
    fn hashes(&self, c0: usize) -> (usize, usize, usize, usize) {
        let p1 = (self.p_hist & 0xFF) as usize;
        let i1 = (p1 << 8) | c0;
        let p12 = self.p_hist & 0xFFFF;
        let p123 = self.p_hist & 0x00FF_FFFF;
        let h2 = ((p12.wrapping_mul(0x9E37_79B1)) ^ ((c0 as u32).wrapping_mul(0x85EB_CA6B))) & 0x3FFFF;
        let h3 = ((p123.wrapping_mul(0x517C_C1B7)) ^ ((c0 as u32).wrapping_mul(0x27D4_EB2F))) & 0x7FFFF;
        let h4 = ((self.p_hist.wrapping_mul(0xC2B2_AE35)) ^ ((c0 as u32).wrapping_mul(0x27D4_EB2F))) & 0x7FFFF;
        (i1, h2 as usize, h3 as usize, h4 as usize)
    }

    #[inline(always)]
    fn predict(&mut self, tbl: &PtzLogisticTables, c0: usize, bpos: usize) -> (u16, usize, usize, usize, usize, u16, usize, [i16; 6]) {
        let (i1, h2, h3, h4) = self.hashes(c0);
        let p_match = if self.match_len > 0 && self.match_pos < self.hist.len() {
            let mbyte = self.hist[self.match_pos];
            let expected_prefix = ((mbyte as usize) >> (8 - bpos)) | (1usize << bpos);
            if expected_prefix != c0 {
                self.match_len = 0;
                2048
            } else {
                let mbit = (mbyte >> (7 - bpos)) & 1;
                let sh = self.match_len.min(7).max(1);
                if mbit == 1 {
                    4096 - (2048 >> sh)
                } else {
                    2048 >> sh
                }
            }
        } else {
            2048
        };
        let p_vec = [self.o0[c0], self.o1[i1], self.o2[h2], self.o3[h3], self.o4[h4], p_match];
        let st = [
            tbl.stretch[(p_vec[0] as usize).min(4095)],
            tbl.stretch[(p_vec[1] as usize).min(4095)],
            tbl.stretch[(p_vec[2] as usize).min(4095)],
            tbl.stretch[(p_vec[3] as usize).min(4095)],
            tbl.stretch[(p_vec[4] as usize).min(4095)],
            tbl.stretch[(p_vec[5] as usize).min(4095)],
        ];
        let mc = ((((self.p_hist & 0xF0) as usize) >> 1) | (bpos & 7)) & 127;
        let w = &self.weights[mc];
        let mut sum = 0i64;
        for k in 0..6 {
            sum += (w[k] as i64) * (st[k] as i64);
        }
        let sq_idx = ((sum >> 10) + 2048).clamp(0, 4095) as usize;
        (tbl.squash[sq_idx], i1, h2, h3, h4, mc as u16, c0, st)
    }

    #[inline(always)]
    fn update_bit(&mut self, bit: u8, pmix: u16, i1: usize, h2: usize, h3: usize, h4: usize, mc: usize, c0: usize, st: [i16; 6]) {
        ptz_adapt_rc(&mut self.o0[c0], bit, 5);
        ptz_adapt_rc(&mut self.o1[i1], bit, 4);
        ptz_adapt_rc(&mut self.o2[h2], bit, 3);
        ptz_adapt_rc(&mut self.o3[h3], bit, 3);
        ptz_adapt_rc(&mut self.o4[h4], bit, 3);
        let err = ((bit as i32) << 12) - (pmix as i32);
        let w = &mut self.weights[mc];
        for k in 0..6 {
            w[k] = (w[k] + ((err * (st[k] as i32)) >> 17)).clamp(-4096, 8192);
        }
    }

    fn finish_byte(&mut self, byte: u8) {
        let cur_idx = self.hist.len();
        if self.match_len > 0 {
            if self.match_pos < cur_idx && self.hist[self.match_pos] == byte {
                self.match_pos += 1;
                self.match_len = self.match_len.saturating_add(1).min(255);
            } else {
                self.match_len = 0;
            }
        }
        self.hist.push(byte);
        self.p_hist = (self.p_hist << 8) | (byte as u32);
        let key = (self.p_hist.wrapping_mul(2654435761u32) >> 14) as usize & 0x3FFFF;
        let prev_idx = self.match_ht[key];
        self.match_ht[key] = (cur_idx + 1) as u32;
        if self.match_len == 0 && prev_idx != u32::MAX {
            let p = prev_idx as usize;
            if p >= 4 && cur_idx + 1 >= 4 && self.hist[p - 4..p] == self.hist[cur_idx - 3..=cur_idx] {
                self.match_pos = p;
                self.match_len = 4;
            }
        }
    }
}

pub fn ptz_cm_encode(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() / 2 + 16);
    out.extend_from_slice(b"PCM2");
    out.extend_from_slice(&(input.len() as u32).to_le_bytes());
    if input.is_empty() {
        return out;
    }
    let tbl = ptz_cm_tables();
    let mut eng = PtzCmEngine::new(input.len());
    let mut rc = PtzRangeEnc::new(input.len() / 2);
    for &byte in input {
        let mut c0 = 1usize;
        for bpos in 0..8usize {
            let (pmix, i1, h2, h3, h4, mc, c_idx, st) = eng.predict(tbl, c0, bpos);
            let bit = (byte >> (7 - bpos)) & 1;
            rc.encode_bit(pmix, bit);
            eng.update_bit(bit, pmix, i1, h2, h3, h4, mc as usize, c_idx, st);
            c0 = (c0 << 1) | (bit as usize);
        }
        eng.finish_byte(byte);
    }
    out.extend_from_slice(&rc.finish());
    out
}

pub fn ptz_cm_decode(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if data.len() < 8 || &data[..4] != b"PCM2" {
        return Err("invalid PCM2 header".into());
    }
    let raw_len = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if raw_len > max_out {
        return Err("PCM2 exceeds safety cap".into());
    }
    if raw_len == 0 {
        return Ok(Vec::new());
    }
    let tbl = ptz_cm_tables();
    let mut eng = PtzCmEngine::new(raw_len);
    let mut rc = PtzRangeDec::new(&data[8..])?;
    for _ in 0..raw_len {
        let mut c0 = 1usize;
        for bpos in 0..8usize {
            let (pmix, i1, h2, h3, h4, mc, c_idx, st) = eng.predict(tbl, c0, bpos);
            let bit = rc.decode_bit(pmix);
            eng.update_bit(bit, pmix, i1, h2, h3, h4, mc as usize, c_idx, st);
            c0 = (c0 << 1) | (bit as usize);
        }
        eng.finish_byte((c0 & 0xFF) as u8);
    }
    Ok(eng.hist)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_synthetic_bmp(w: usize, h: usize, ch: usize) -> Vec<u8> {
        let row_data = w * ch;
        let row_stride = (row_data + 3) & !3;
        let pix_off = 54usize;
        let mut out = vec![0u8; pix_off + row_stride * h];
        out[0] = b'B';
        out[1] = b'M';
        out[10..14].copy_from_slice(&(pix_off as u32).to_le_bytes());
        out[14..18].copy_from_slice(&40u32.to_le_bytes());
        out[18..22].copy_from_slice(&(w as u32).to_le_bytes());
        out[22..26].copy_from_slice(&(h as u32).to_le_bytes());
        out[26..28].copy_from_slice(&1u16.to_le_bytes());
        out[28..30].copy_from_slice(&((ch * 8) as u16).to_le_bytes());
        for y in 0..h {
            for x in 0..w {
                let p = pix_off + y * row_stride + x * ch;
                out[p] = ((x * 5 + y * 3) & 0xFF) as u8;
                out[p + 1] = ((x * 2 + y * 7) & 0xFF) as u8;
                out[p + 2] = ((x + y * 11) & 0xFF) as u8;
                if ch == 4 {
                    out[p + 3] = 255;
                }
            }
        }
        out
    }

    #[test]
    fn ptz_all_filters_and_codecs_roundtrip() {
        let bmp = mk_synthetic_bmp(24, 18, 4);
        let text = b"pub fn alpha_beta_gamma(x: u64) -> u64 { x.wrapping_mul(2654435761) }\r\n".repeat(40);
        let rep_all = vec![0x5Au8; 2048];
        let periodic = b"abacabacabac".repeat(90);
        let x86_like: Vec<u8> = [
            &b"MZ\x90\x00"[..],
            &[0xE8, 0x10, 0x00, 0x00, 0x00, 0x0F, 0x84, 0x20, 0x00, 0x00, 0x00, 0x90],
        ]
        .concat()
        .repeat(30);

        for f in [
            PtzFilter::None,
            PtzFilter::BcjX86,
            PtzFilter::StrideDelta2,
            PtzFilter::StrideDelta4,
            PtzFilter::StrideDelta8,
            PtzFilter::Poly4SnakeDelta,
            PtzFilter::Delta1,
        ] {
            if let Some(enc) = ptz_apply_filter(&x86_like, f) {
                let dec = ptz_undo_filter(&enc, f, x86_like.len()).expect("undo filter");
                assert_eq!(dec, x86_like, "filter {:?}", f);
            }
        }
        for f in [PtzFilter::BmpPaethPlane, PtzFilter::Poly4Bmp] {
            let enc = ptz_apply_filter(&bmp, f).expect("bmp filter");
            let dec = ptz_undo_filter(&enc, f, bmp.len()).expect("bmp undo");
            assert_eq!(dec, bmp);
        }

        for sample in [&[][..], b"a", &rep_all, &periodic, &text, &bmp, &x86_like] {
            let cr = ptz_crans_encode(sample);
            assert_eq!(ptz_crans_decode(&cr, sample.len()).unwrap(), sample);
            if let Some(o1) = ptz_o1rans_encode(sample) {
                assert_eq!(ptz_o1rans_decode(&o1, sample.len()).unwrap(), sample);
            }
            for depth in [0u8, 1, 2] {
                let lz = ptz_lz2_encode(sample, depth);
                assert_eq!(ptz_lz2_decode(&lz, sample.len()).unwrap(), sample);
            }
            let bw = ptz_bwt_encode(sample);
            assert_eq!(ptz_bwt_decode(&bw, sample.len()).unwrap(), sample);
            let cm = ptz_cm_encode(sample);
            assert_eq!(ptz_cm_decode(&cm, sample.len()).unwrap(), sample);
        }
    }

    #[test]
    fn ptz_lz2_decode_rejects_corrupt_slot_truncated_substream_and_oom_header() {
        // 1. Corrupt dslot=255 must return Err cleanly (never shift overflow panic)
        let mut bad_slot = Vec::new();
        bad_slot.extend_from_slice(b"PLZ2");
        bad_slot.extend_from_slice(&10u32.to_le_bytes()); // raw_len
        bad_slot.extend_from_slice(&1u32.to_le_bytes());  // num_seqs
        bad_slot.extend_from_slice(&0u32.to_le_bytes());  // tail_lits
        bad_slot.extend_from_slice(&[0u8, 0, 0, 0]);      // raw modes
        bad_slot.extend_from_slice(&7u32.to_le_bytes());  // lits_raw
        bad_slot.extend_from_slice(&7u32.to_le_bytes());  // lits_c
        bad_slot.extend_from_slice(&1u32.to_le_bytes());  // toks_raw
        bad_slot.extend_from_slice(&1u32.to_le_bytes());  // toks_c
        bad_slot.extend_from_slice(&1u32.to_le_bytes());  // dsl_raw
        bad_slot.extend_from_slice(&1u32.to_le_bytes());  // dsl_c
        bad_slot.extend_from_slice(&0u32.to_le_bytes());  // el_raw
        bad_slot.extend_from_slice(&0u32.to_le_bytes());  // el_c
        bad_slot.extend_from_slice(&0u32.to_le_bytes());  // eb_len
        bad_slot.extend_from_slice(b"abcdefg");           // 7 lits
        bad_slot.push(0x70);                              // ll=7, ml=3
        bad_slot.push(255u8);                             // invalid slot
        assert!(ptz_lz2_decode(&bad_slot, 64).is_err());

        // 2. Declared lits_raw larger than actual raw substream -> length mismatch
        let mut trunc = bad_slot.clone();
        trunc[20..24].copy_from_slice(&8u32.to_le_bytes());
        trunc[56 + 7 + 1] = 0; // valid rep slot
        assert!(ptz_lz2_decode(&trunc, 64).is_err());

        // 3. Declared substream size exceeding max_out cap
        let mut oom = bad_slot;
        oom[20..24].copy_from_slice(&(u32::MAX).to_le_bytes());
        oom[56 + 7 + 1] = 0;
        assert!(ptz_lz2_decode(&oom, 64).is_err());
    }

    #[test]
    fn ptz_bwt_decode_rejects_crafted_tok_cnt_and_huge_zero_run() {
        // 1. tok_cnt > n must fail cleanly without panic or OOM
        let mut bad_tok = vec![0u8; 24];
        bad_tok[0..4].copy_from_slice(&8u32.to_le_bytes());   // n = 8
        bad_tok[4..8].copy_from_slice(&0u32.to_le_bytes());   // primary_idx = 0
        bad_tok[8..12].copy_from_slice(&99u32.to_le_bytes()); // tok_cnt = 99 > n
        assert!(ptz_bwt_decode_block(&bad_tok, 64).is_err());

        // 2. All-0xFF range-coder stream drives zero-run decoding until zpow > n / overflow check
        let mut huge_run = vec![0xFFu8; 4096];
        huge_run[0..4].copy_from_slice(&16u32.to_le_bytes());  // n = 16
        huge_run[4..8].copy_from_slice(&0u32.to_le_bytes());   // primary_idx = 0
        huge_run[8..12].copy_from_slice(&16u32.to_le_bytes()); // tok_cnt = 16
        assert!(ptz_bwt_decode_block(&huge_run, 64).is_err());
    }
}
