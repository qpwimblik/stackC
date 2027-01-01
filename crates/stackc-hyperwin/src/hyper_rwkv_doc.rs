//! HyperRWKV — Pure-Rust Multi-Format Document Extractor (Zero External Crates).
//!
//! Supports:
//! - Plain text & source code (`.txt`, `.md`, `.rs`, `.py`, `.csv`, `.json`, `.toml`, `.log`, ...)
//!   with smart UTF-8 BOM / UTF-16 LE / UTF-16 BE / BOM-less UTF-16LE / Latin-1 decoding.
//! - HTML / XML (strips `<script>`/`<style>` blocks, tags, decodes named & numeric entities).
//! - Office Open XML & OpenDocument via pure-Rust ZIP + RFC 1951 DEFLATE inflater:
//!   `.docx` (document + headers/footers), `.pptx` (slides), `.xlsx` (sharedStrings + sheets),
//!   `.odt` / `.ods` / `.odp` (`content.xml`), with safe env-var PowerShell fallback for ZIP64.
//! - PDF (`.pdf`): optional `pdftotext` + pure-Rust `/FlateDecode` zlib/deflate stream inflater,
//!   `ToUnicode` CMap decoding (`beginbfchar` / `beginbfrange`), `Tj`/`TJ`/`'`/`"` literal &
//!   UTF-16BE `<FEFF...>` hex strings.
//! - RTF (`.rtf`): skips metadata groups, handles `\par`, `\line`, `\tab`, `\'hh`, `\uN?`.
//! - Legacy `.doc` / unknown binary: extracts readable UTF-16LE and ASCII text runs.
//!
//! Zero `unsafe`, zero `.unwrap()` outside `#[cfg(test)]`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::Command;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

const MAX_INFLATE_BYTES: usize = 16 * 1024 * 1024;
const MAX_EXTRACTED_CHARS: usize = 2_000_000;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn run_hidden(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

// =============================================================================
// 1. RFC 1951 DEFLATE & RFC 1950 zlib Inflater (Stored, Fixed & Dynamic Huffman)
// =============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bit_buf: 0, bits: 0 }
    }

    #[inline]
    fn ensure(&mut self, n: u32) {
        while self.bits < n && self.pos < self.data.len() {
            self.bit_buf |= (self.data[self.pos] as u64) << self.bits;
            self.bits += 8;
            self.pos += 1;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 { return Ok(0); }
        self.ensure(n);
        if self.bits < n {
            return Err("deflate: unexpected EOF".to_string());
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        self.bit_buf >>= drop;
        self.bits -= drop;
    }

    fn read_bytes_aligned(&mut self, n: usize) -> Result<Vec<u8>, String> {
        self.align_byte();
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if self.bits >= 8 {
                out.push((self.bit_buf & 0xFF) as u8);
                self.bit_buf >>= 8;
                self.bits -= 8;
            } else if self.pos < self.data.len() {
                out.push(self.data[self.pos]);
                self.pos += 1;
            } else {
                return Err("deflate: unexpected EOF in stored block".to_string());
            }
        }
        Ok(out)
    }
}

struct HuffTable {
    max_len: u32,
    counts: [i32; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0i32; 16];
        let mut max_len = 0u32;
        for &l in lengths {
            if l > 15 { return Err("deflate: huffman length > 15".to_string()); }
            if l > 0 {
                counts[l as usize] += 1;
                if (l as u32) > max_len { max_len = l as u32; }
            }
        }
        if max_len == 0 {
            return Ok(Self { max_len: 0, counts, symbols: Vec::new() });
        }
        // Check oversubscription
        let mut left = 1i32;
        for len in 1..=15 {
            left <<= 1;
            left -= counts[len];
            if left < 0 {
                return Err("deflate: oversubscribed huffman tree".to_string());
            }
        }
        let mut offs = [0usize; 16];
        let mut sum = 0usize;
        for len in 1..15 {
            offs[len + 1] = sum + counts[len] as usize;
            sum = offs[len + 1];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (sym, &len) in lengths.iter().enumerate() {
            if len != 0 {
                let idx = offs[len as usize];
                if idx >= symbols.len() {
                    return Err("deflate: huffman index overflow".to_string());
                }
                symbols[idx] = sym as u16;
                offs[len as usize] += 1;
            }
        }
        Ok(Self { max_len, counts, symbols })
    }

    #[inline]
    fn decode_huff_sym(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        if self.max_len == 0 {
            return Err("deflate: empty huffman table".to_string());
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=self.max_len as usize {
            let bit = br.read_bits(1)? as i32;
            code |= bit;
            let count = self.counts[len];
            if code - count < first {
                let s_idx = (index + (code - first)) as usize;
                return self.symbols.get(s_idx).copied().ok_or_else(|| "deflate: bad huffman symbol".to_string());
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("deflate: invalid huffman code".to_string())
    }
}

const LEN_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn fixed_tables() -> Result<(HuffTable, HuffTable), String> {
    let mut ll = [0u8; 288];
    for (i, v) in ll.iter_mut().enumerate() {
        *v = if i <= 143 { 8 } else if i <= 255 { 9 } else if i <= 279 { 7 } else { 8 };
    }
    let dl = [5u8; 32];
    Ok((HuffTable::from_lengths(&ll)?, HuffTable::from_lengths(&dl)?))
}

fn dynamic_tables(br: &mut BitReader<'_>) -> Result<(HuffTable, HuffTable), String> {
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err("deflate: bad dynamic table counts".to_string());
    }
    let mut cl_lens = [0u8; 19];
    for i in 0..hclen {
        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
    }
    let cl_tab = HuffTable::from_lengths(&cl_lens)?;
    let mut lengths = Vec::with_capacity(hlit + hdist);
    while lengths.len() < hlit + hdist {
        let sym = cl_tab.decode_huff_sym(br)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let rep = br.read_bits(2)? as usize + 3;
                let prev = *lengths.last().ok_or_else(|| "deflate: repeat with no previous".to_string())?;
                for _ in 0..rep {
                    if lengths.len() >= hlit + hdist { break; }
                    lengths.push(prev);
                }
            }
            17 => {
                let rep = br.read_bits(3)? as usize + 3;
                for _ in 0..rep {
                    if lengths.len() >= hlit + hdist { break; }
                    lengths.push(0);
                }
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                for _ in 0..rep {
                    if lengths.len() >= hlit + hdist { break; }
                    lengths.push(0);
                }
            }
            _ => return Err("deflate: invalid code length symbol".to_string()),
        }
    }
    Ok((
        HuffTable::from_lengths(&lengths[..hlit])?,
        HuffTable::from_lengths(&lengths[hlit..hlit + hdist])?,
    ))
}

/// Decompresses a raw RFC 1951 DEFLATE stream up to `max_out` bytes.
pub fn deflate_inflate(src: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let cap = max_out.min(MAX_INFLATE_BYTES);
    let mut br = BitReader::new(src);
    let mut out = Vec::new();
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let hdr = br.read_bytes_aligned(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if (len as u16) != !nlen {
                    return Err("deflate: stored block length mismatch".to_string());
                }
                if out.len().saturating_add(len) > cap {
                    return Err("deflate: output exceeds safety cap".to_string());
                }
                let blk = br.read_bytes_aligned(len)?;
                out.extend_from_slice(&blk);
            }
            1 | 2 => {
                let (ll_tab, dist_tab) = if btype == 1 { fixed_tables()? } else { dynamic_tables(&mut br)? };
                loop {
                    let sym = ll_tab.decode_huff_sym(&mut br)? as usize;
                    if sym < 256 {
                        if out.len() >= cap {
                            return Err("deflate: output exceeds safety cap".to_string());
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = sym - 257;
                        let length = LEN_BASE[li] + br.read_bits(LEN_EXTRA[li])? as usize;
                        let dsym = dist_tab.decode_huff_sym(&mut br)? as usize;
                        if dsym >= 30 {
                            return Err("deflate: invalid distance symbol".to_string());
                        }
                        let dist = DIST_BASE[dsym] + br.read_bits(DIST_EXTRA[dsym])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("deflate: distance beyond window".to_string());
                        }
                        if out.len().saturating_add(length) > cap {
                            return Err("deflate: output exceeds safety cap".to_string());
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        return Err("deflate: invalid litlen symbol".to_string());
                    }
                }
            }
            _ => return Err("deflate: reserved block type 3".to_string()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

/// Decompresses an RFC 1950 zlib-wrapped DEFLATE stream (as used by PDF `/FlateDecode`).
pub fn zlib_inflate(src: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if src.len() < 6 {
        return Err("zlib: input too short".to_string());
    }
    let cmf = src[0];
    let flg = src[1];
    if (cmf & 0x0F) != 8 || (cmf >> 4) > 7 {
        return Err("zlib: unsupported compression method".to_string());
    }
    if (((cmf as u16) << 8) | (flg as u16)) % 31 != 0 {
        return Err("zlib: bad header check".to_string());
    }
    let mut start = 2usize;
    if (flg & 0x20) != 0 {
        if src.len() < 10 { return Err("zlib: missing dict".to_string()); }
        start = 6;
    }
    deflate_inflate(&src[start..], max_out)
}

// =============================================================================
// 2. Smart Text, XML/HTML, RTF & Binary Decoding
// =============================================================================

pub fn decode_text_bytes(raw: &[u8]) -> String {
    if raw.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8_lossy(&raw[3..]).into_owned();
    }
    if raw.starts_with(&[0xFF, 0xFE]) {
        let mut units = Vec::with_capacity((raw.len() - 2) / 2);
        let body = &raw[2..];
        let mut i = 0usize;
        while i + 1 < body.len() {
            units.push(u16::from_le_bytes([body[i], body[i + 1]]));
            i += 2;
        }
        return String::from_utf16_lossy(&units);
    }
    if raw.starts_with(&[0xFE, 0xFF]) {
        let mut units = Vec::with_capacity((raw.len() - 2) / 2);
        let body = &raw[2..];
        let mut i = 0usize;
        while i + 1 < body.len() {
            units.push(u16::from_be_bytes([body[i], body[i + 1]]));
            i += 2;
        }
        return String::from_utf16_lossy(&units);
    }
    // BOM-less UTF-16LE heuristic (many NULs in odd byte slots)
    let sample = raw.len().min(512);
    if sample >= 8 && raw.len() % 2 == 0 {
        let mut odd_nul = 0usize;
        let mut even_asc = 0usize;
        let mut i = 0usize;
        while i + 1 < sample {
            if raw[i + 1] == 0 && (raw[i] == 0x0A || raw[i] == 0x0D || raw[i] == 0x09 || (0x20..=0x7E).contains(&raw[i])) {
                odd_nul += 1;
                even_asc += 1;
            }
            i += 2;
        }
        let pairs = sample / 2;
        if pairs >= 4 && odd_nul * 4 >= pairs * 3 && even_asc == odd_nul {
            let mut units = Vec::with_capacity(raw.len() / 2);
            let mut j = 0usize;
            while j + 1 < raw.len() {
                units.push(u16::from_le_bytes([raw[j], raw[j + 1]]));
                j += 2;
            }
            return String::from_utf16_lossy(&units);
        }
    }
    if let Ok(s) = std::str::from_utf8(raw) {
        return s.to_string();
    }
    // Windows-1252 / Latin-1 fallback preserving printable chars
    let mut out = String::with_capacity(raw.len());
    for &b in raw {
        out.push(win1252_char(b));
    }
    out
}

fn win1252_char(b: u8) -> char {
    match b {
        0x80 => '\u{20AC}', 0x82 => '\u{201A}', 0x83 => '\u{0192}', 0x84 => '\u{201E}',
        0x85 => '\u{2026}', 0x86 => '\u{2020}', 0x87 => '\u{2021}', 0x88 => '\u{02C6}',
        0x89 => '\u{2030}', 0x8A => '\u{0160}', 0x8B => '\u{2039}', 0x8C => '\u{0152}',
        0x8E => '\u{017D}', 0x91 => '\u{2018}', 0x92 => '\u{2019}', 0x93 => '\u{201C}',
        0x94 => '\u{201D}', 0x95 => '\u{2022}', 0x96 => '\u{2013}', 0x97 => '\u{2014}',
        0x98 => '\u{02DC}', 0x99 => '\u{2122}', 0x9A => '\u{0161}', 0x9B => '\u{203A}',
        0x9C => '\u{0153}', 0x9E => '\u{017E}', 0x9F => '\u{0178}',
        _ => b as char,
    }
}

fn decode_xml_entities(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let bytes = src.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(rel) = src[i..].find(';') {
                if rel > 1 && rel <= 12 {
                    let ent = &src[i + 1..i + rel];
                    let rep = match ent {
                        "amp" => Some('&'),
                        "lt" => Some('<'),
                        "gt" => Some('>'),
                        "quot" => Some('"'),
                        "apos" => Some('\''),
                        "nbsp" => Some(' '),
                        _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                            u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32)
                        }
                        _ if ent.starts_with('#') => {
                            ent[1..].parse::<u32>().ok().and_then(char::from_u32)
                        }
                        _ => None,
                    };
                    if let Some(ch) = rep {
                        out.push(ch);
                        i += rel + 1;
                        continue;
                    }
                }
            }
        }
        let Some(ch) = src[i..].chars().next() else { break; };
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn strip_html_blocks(src: &str, tag: &str) -> String {
    let low = src.to_ascii_lowercase();
    let open = format!("<{}", tag);
    let close = format!("</{}>", tag);
    let mut out = String::with_capacity(src.len());
    let mut cur = 0usize;
    while cur < src.len() {
        if let Some(pos) = low[cur..].find(&open) {
            out.push_str(&src[cur..cur + pos]);
            let after_open = cur + pos + open.len();
            if let Some(end_rel) = low[after_open..].find(&close) {
                cur = after_open + end_rel + close.len();
            } else {
                break;
            }
        } else {
            out.push_str(&src[cur..]);
            break;
        }
    }
    out
}

fn strip_markup_tags(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut in_tag = false;
    for ch in src.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    decode_xml_entities(&out)
}

fn extract_html_text(raw: &[u8]) -> String {
    let s = decode_text_bytes(raw);
    let s = strip_html_blocks(&s, "script");
    let s = strip_html_blocks(&s, "style");
    let s = s
        .replace("<br>", "\n")
        .replace("<br/>", "\n")
        .replace("<br />", "\n")
        .replace("</p>", "\n")
        .replace("</div>", "\n")
        .replace("</li>", "\n")
        .replace("</tr>", "\n");
    strip_markup_tags(&s)
}

fn extract_rtf_text(raw: &[u8]) -> String {
    let bytes = raw;
    let mut out = String::with_capacity(bytes.len() / 2);
    let mut skip_depth = 0usize;
    let mut depth = 0usize;
    let mut uc_skip = 1usize;
    let mut skip_next_uc = 0usize;
    let mut i = 0usize;
    let mut group_stack: Vec<usize> = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'{' {
            depth += 1;
            group_stack.push(uc_skip);
            i += 1;
            continue;
        }
        if b == b'}' {
            if skip_depth == depth && skip_depth > 0 {
                skip_depth = 0;
            }
            depth = depth.saturating_sub(1);
            uc_skip = group_stack.pop().unwrap_or(1);
            i += 1;
            continue;
        }
        if b == b'\\' && i + 1 < bytes.len() {
            i += 1;
            let nb = bytes[i];
            if nb == b'*' {
                if skip_depth == 0 { skip_depth = depth; }
                i += 1;
                continue;
            }
            if nb == b'\'' && i + 2 < bytes.len() {
                if skip_depth == 0 && skip_next_uc == 0 {
                    let h = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                    if let Ok(val) = u8::from_str_radix(h, 16) {
                        out.push(win1252_char(val));
                    }
                } else if skip_next_uc > 0 {
                    skip_next_uc -= 1;
                }
                i += 3;
                continue;
            }
            if matches!(nb, b'\\' | b'{' | b'}') {
                if skip_depth == 0 && skip_next_uc == 0 { out.push(nb as char); }
                else if skip_next_uc > 0 { skip_next_uc -= 1; }
                i += 1;
                continue;
            }
            if nb == b'\n' || nb == b'\r' {
                if skip_depth == 0 { out.push('\n'); }
                i += 1;
                continue;
            }
            let wstart = i;
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() { i += 1; }
            let word = std::str::from_utf8(&bytes[wstart..i]).unwrap_or("");
            let nstart = i;
            if i < bytes.len() && bytes[i] == b'-' { i += 1; }
            while i < bytes.len() && bytes[i].is_ascii_digit() { i += 1; }
            let num: Option<i32> = if i > nstart {
                std::str::from_utf8(&bytes[nstart..i]).ok().and_then(|s| s.parse().ok())
            } else {
                None
            };
            if i < bytes.len() && bytes[i] == b' ' { i += 1; }
            match word {
                "fonttbl" | "colortbl" | "stylesheet" | "info" | "pict" | "object" | "themedata" | "colorschememapping" => {
                    if skip_depth == 0 { skip_depth = depth; }
                }
                "par" | "line" | "row" => if skip_depth == 0 { out.push('\n'); },
                "tab" | "cell" => if skip_depth == 0 { out.push(' '); },
                "uc" => if let Some(n) = num { uc_skip = n.clamp(0, 8) as usize; },
                "u" => {
                    if skip_depth == 0 {
                        if let Some(n) = num {
                            let cp = if n < 0 { (n + 65536) as u32 } else { n as u32 };
                            if let Some(ch) = char::from_u32(cp) { out.push(ch); }
                        }
                        skip_next_uc = uc_skip;
                    }
                }
                _ => {}
            }
            continue;
        }
        if skip_depth == 0 && b != b'\r' && b != b'\n' {
            if skip_next_uc > 0 {
                skip_next_uc -= 1;
            } else if b >= 0x20 {
                out.push(win1252_char(b));
            }
        }
        i += 1;
    }
    out
}

fn extract_binary_text_runs(raw: &[u8]) -> String {
    let mut parts: Vec<String> = Vec::new();
    // 1. UTF-16LE printable runs (common in legacy Word .doc)
    let mut i = 0usize;
    let mut cur = String::new();
    while i + 1 < raw.len() {
        let ch = u16::from_le_bytes([raw[i], raw[i + 1]]);
        if (0x20..=0x7E).contains(&ch) || ch == 0x09 {
            cur.push(ch as u8 as char);
        } else {
            if cur.trim().len() >= 8 {
                parts.push(cur.trim().to_string());
            }
            cur.clear();
        }
        i += 2;
    }
    if cur.trim().len() >= 8 { parts.push(cur.trim().to_string()); }
    // 2. Fallback ASCII runs if UTF-16LE yielded very little
    if parts.iter().map(|s| s.len()).sum::<usize>() < 64 {
        let mut a_cur = String::new();
        for &b in raw {
            if (0x20..=0x7E).contains(&b) || b == b'\t' {
                a_cur.push(b as char);
            } else {
                if a_cur.trim().len() >= 6 && a_cur.chars().any(|c| c.is_ascii_alphabetic()) {
                    parts.push(a_cur.trim().to_string());
                }
                a_cur.clear();
            }
        }
        if a_cur.trim().len() >= 6 { parts.push(a_cur.trim().to_string()); }
    }
    parts.join("\n")
}

// =============================================================================
// 3. Pure-Rust ZIP Reader + Office / OpenDocument Extraction
// =============================================================================

fn rd_u16_le(b: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes([*b.get(o)?, *b.get(o + 1)?]))
}

fn rd_u32_le(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes([*b.get(o)?, *b.get(o + 1)?, *b.get(o + 2)?, *b.get(o + 3)?]))
}

/// Extracts matching entries (Stored=0 or Deflate=8) from a standard ZIP archive.
pub fn zip_extract_entries<F>(raw: &[u8], mut want: F) -> Vec<(String, Vec<u8>)>
where
    F: FnMut(&str) -> bool,
{
    let mut results = Vec::new();
    if raw.len() < 22 {
        return results;
    }
    let search_start = raw.len().saturating_sub(65_557);
    let mut eocd = None;
    let mut i = raw.len().saturating_sub(22);
    loop {
        if raw[i] == 0x50 && raw[i + 1] == 0x4B && raw[i + 2] == 0x05 && raw[i + 3] == 0x06 {
            eocd = Some(i);
            break;
        }
        if i <= search_start { break; }
        i -= 1;
    }
    let Some(eocd_off) = eocd else { return results; };
    let Some(cd_entries) = rd_u16_le(raw, eocd_off + 10) else { return results; };
    let Some(cd_offset) = rd_u32_le(raw, eocd_off + 16) else { return results; };
    let mut cur = cd_offset as usize;
    for _ in 0..cd_entries {
        if cur + 46 > raw.len() { break; }
        if &raw[cur..cur + 4] != b"PK\x01\x02" { break; }
        let method = rd_u16_le(raw, cur + 10).unwrap_or(99);
        let comp_sz = rd_u32_le(raw, cur + 20).unwrap_or(0) as usize;
        let uncomp_sz = rd_u32_le(raw, cur + 24).unwrap_or(0) as usize;
        let name_len = rd_u16_le(raw, cur + 28).unwrap_or(0) as usize;
        let extra_len = rd_u16_le(raw, cur + 30).unwrap_or(0) as usize;
        let comm_len = rd_u16_le(raw, cur + 32).unwrap_or(0) as usize;
        let lfh_off = rd_u32_le(raw, cur + 42).unwrap_or(0) as usize;
        let name_end = cur + 46 + name_len;
        if name_end > raw.len() { break; }
        let name = String::from_utf8_lossy(&raw[cur + 46..name_end]).into_owned();
        cur = name_end + extra_len + comm_len;

        if !want(&name) { continue; }
        if lfh_off + 30 > raw.len() || &raw[lfh_off..lfh_off + 4] != b"PK\x03\x04" { continue; }
        let l_name_len = rd_u16_le(raw, lfh_off + 26).unwrap_or(0) as usize;
        let l_extra_len = rd_u16_le(raw, lfh_off + 28).unwrap_or(0) as usize;
        let data_start = lfh_off + 30 + l_name_len + l_extra_len;
        let data_end = data_start.saturating_add(comp_sz);
        if data_end > raw.len() { continue; }
        let slice = &raw[data_start..data_end];
        let cap = uncomp_sz.max(MAX_INFLATE_BYTES / 2).min(MAX_INFLATE_BYTES);
        let decoded = match method {
            0 => Ok(slice.to_vec()),
            8 => deflate_inflate(slice, cap),
            _ => Err("unsupported zip method".to_string()),
        };
        if let Ok(bytes) = decoded {
            results.push((name, bytes));
        }
    }
    results
}

fn ps_zip_entry_fallback(path: &Path, entry_name: &str) -> Option<String> {
    let ps = "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; Add-Type -AssemblyName System.IO.Compression.FileSystem; $z=[System.IO.Compression.ZipFile]::OpenRead($env:HYPER_DOC_PATH); try { $e=$z.GetEntry($env:HYPER_DOC_ENTRY); if (-not $e) { exit 2 }; $sr=New-Object System.IO.StreamReader($e.Open()); [Console]::Out.Write($sr.ReadToEnd()); $sr.Close() } finally { $z.Dispose() }";
    let mut cmd = Command::new("powershell.exe");
    run_hidden(&mut cmd)
        .args(["-NoProfile", "-Command", ps])
        .env("HYPER_DOC_PATH", path)
        .env("HYPER_DOC_ENTRY", entry_name);
    let out = cmd.output().ok()?;
    if !out.status.success() { return None; }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn numeric_suffix(s: &str) -> u32 {
    let mut acc = 0u32;
    let mut saw = false;
    for b in s.bytes() {
        if b.is_ascii_digit() {
            saw = true;
            acc = acc.saturating_mul(10).saturating_add((b - b'0') as u32);
        } else if saw {
            break;
        }
    }
    acc
}

fn extract_docx_text(path: &Path, raw: &[u8]) -> Result<String, String> {
    let mut entries = zip_extract_entries(raw, |n| {
        let l = n.to_ascii_lowercase();
        l == "word/document.xml"
            || (l.starts_with("word/header") && l.ends_with(".xml"))
            || (l.starts_with("word/footer") && l.ends_with(".xml"))
    });
    if entries.is_empty() {
        if let Some(xml) = ps_zip_entry_fallback(path, "word/document.xml") {
            entries.push(("word/document.xml".to_string(), xml.into_bytes()));
        }
    }
    if entries.is_empty() {
        return Err(format!("Could not extract XML from .docx ({})", path.display()));
    }
    entries.sort_by(|a, b| {
        let rank = |n: &str| {
            let l = n.to_ascii_lowercase();
            if l.starts_with("word/header") { 0 } else if l == "word/document.xml" { 1 } else { 2 }
        };
        rank(&a.0).cmp(&rank(&b.0)).then_with(|| a.0.cmp(&b.0))
    });
    let mut out = String::new();
    for (_, bytes) in entries {
        let xml = decode_text_bytes(&bytes)
            .replace("</w:p>", "\n")
            .replace("</w:tr>", "\n")
            .replace("</w:tc>", " | ")
            .replace("<w:tab/>", " ")
            .replace("<w:br/>", "\n");
        let txt = strip_markup_tags(&xml);
        if !txt.trim().is_empty() {
            out.push_str(&txt);
            out.push('\n');
        }
    }
    Ok(out)
}

fn extract_pptx_text(path: &Path, raw: &[u8]) -> Result<String, String> {
    let mut slides = zip_extract_entries(raw, |n| {
        let l = n.to_ascii_lowercase();
        l.starts_with("ppt/slides/slide") && l.ends_with(".xml")
    });
    if slides.is_empty() {
        return Err(format!("Could not extract slides from .pptx ({})", path.display()));
    }
    slides.sort_by_key(|(n, _)| numeric_suffix(n));
    let mut out = String::new();
    for (name, bytes) in slides {
        let xml = decode_text_bytes(&bytes)
            .replace("</a:p>", "\n")
            .replace("<a:br/>", "\n");
        let txt = strip_markup_tags(&xml);
        if !txt.trim().is_empty() {
            out.push_str(&format!("[Slide {}]\n{}\n", numeric_suffix(&name), txt.trim()));
        }
    }
    Ok(out)
}

fn extract_xml_tag_values(xml: &str, tag: &str) -> Vec<String> {
    let open = format!("<{}", tag);
    let close = format!("</{}>", tag);
    let mut out = Vec::new();
    let mut cur = 0usize;
    let xb = xml.as_bytes();
    while let Some(pos) = xml[cur..].find(&open) {
        let p = cur + pos;
        let after = p + open.len();
        if after < xb.len() && !matches!(xb[after], b'>' | b'/' | b' ' | b'\t' | b'\r' | b'\n') {
            cur = after;
            continue;
        }
        let Some(gt_rel) = xml[p..].find('>') else { break; };
        let body_start = p + gt_rel + 1;
        if body_start > p + 1 && xb[body_start - 2] == b'/' {
            cur = body_start;
            continue;
        }
        let Some(cl_rel) = xml[body_start..].find(&close) else { break; };
        out.push(decode_xml_entities(&xml[body_start..body_start + cl_rel]));
        cur = body_start + cl_rel + close.len();
    }
    out
}

fn extract_xlsx_text(path: &Path, raw: &[u8]) -> Result<String, String> {
    let mut entries = zip_extract_entries(raw, |n| {
        let l = n.to_ascii_lowercase();
        l == "xl/sharedstrings.xml" || (l.starts_with("xl/worksheets/sheet") && l.ends_with(".xml"))
    });
    if entries.is_empty() {
        return Err(format!("Could not extract sheets from .xlsx ({})", path.display()));
    }
    let mut shared: Vec<String> = Vec::new();
    if let Some((_, ss_bytes)) = entries.iter().find(|(n, _)| n.eq_ignore_ascii_case("xl/sharedstrings.xml")) {
        let xml = decode_text_bytes(ss_bytes);
        for si in extract_xml_tag_values(&xml, "si") {
            shared.push(strip_markup_tags(&si).trim().to_string());
        }
    }
    entries.retain(|(n, _)| n.to_ascii_lowercase().starts_with("xl/worksheets/sheet"));
    entries.sort_by_key(|(n, _)| numeric_suffix(n));
    let mut out = String::new();
    for (name, bytes) in entries {
        let xml = decode_text_bytes(&bytes);
        let mut sheet_out = String::new();
        for row in extract_xml_tag_values(&xml, "row") {
            let mut vals: Vec<String> = Vec::new();
            let mut cur = 0usize;
            while let Some(cp) = row[cur..].find("<c") {
                let abs = cur + cp;
                let after = abs + 2;
                let rb = row.as_bytes();
                if after < rb.len() && !matches!(rb[after], b'>' | b'/' | b' ' | b'\t' | b'\r' | b'\n') {
                    cur = after;
                    continue;
                }
                let Some(gt_rel) = row[abs..].find('>') else { break; };
                let head = &row[abs..abs + gt_rel + 1];
                let is_str = head.contains("t=\"s\"");
                let is_inl = head.contains("t=\"inlineStr\"");
                let body_start = abs + gt_rel + 1;
                if head.ends_with("/>") {
                    cur = body_start;
                    continue;
                }
                let Some(cl_rel) = row[body_start..].find("</c>") else { break; };
                let cell_body = &row[body_start..body_start + cl_rel];
                if is_inl {
                    let t = strip_markup_tags(cell_body).trim().to_string();
                    if !t.is_empty() { vals.push(t); }
                } else if let Some(v) = extract_xml_tag_values(cell_body, "v").into_iter().next() {
                    if is_str {
                        if let Ok(idx) = v.trim().parse::<usize>() {
                            if let Some(sv) = shared.get(idx) { vals.push(sv.clone()); }
                        }
                    } else if !v.trim().is_empty() {
                        vals.push(v.trim().to_string());
                    }
                }
                cur = body_start + cl_rel + 4;
            }
            if !vals.is_empty() {
                sheet_out.push_str(&vals.join(" | "));
                sheet_out.push('\n');
            }
        }
        if !sheet_out.trim().is_empty() {
            out.push_str(&format!("[Sheet {}]\n{}", numeric_suffix(&name), sheet_out));
        }
    }
    Ok(out)
}

fn extract_odt_text(path: &Path, raw: &[u8]) -> Result<String, String> {
    let mut entries = zip_extract_entries(raw, |n| n.eq_ignore_ascii_case("content.xml"));
    if entries.is_empty() {
        if let Some(xml) = ps_zip_entry_fallback(path, "content.xml") {
            entries.push(("content.xml".to_string(), xml.into_bytes()));
        }
    }
    if entries.is_empty() {
        return Err(format!("Could not extract content.xml from OpenDocument ({})", path.display()));
    }
    let xml = decode_text_bytes(&entries[0].1)
        .replace("</text:p>", "\n")
        .replace("</text:h>", "\n")
        .replace("</table:table-row>", "\n")
        .replace("</table:table-cell>", " | ");
    Ok(strip_markup_tags(&xml))
}

// =============================================================================
// 4. PDF Text Extraction (`/FlateDecode` + `ToUnicode` CMap + `Tj`/`TJ`/UTF-16BE)
// =============================================================================

fn parse_pdf_hex_bytes(hex: &[u8]) -> Vec<u8> {
    let mut nibs = Vec::with_capacity(hex.len());
    for &b in hex {
        if let Some(n) = stackc::deep_io::hex_nibble(b) {
            nibs.push(n);
        }
    }
    if nibs.len() % 2 == 1 { nibs.push(0); }
    let mut out = Vec::with_capacity(nibs.len() / 2);
    let mut i = 0usize;
    while i + 1 < nibs.len() {
        out.push((nibs[i] << 4) | nibs[i + 1]);
        i += 2;
    }
    out
}

fn decode_pdf_hex_string(hex: &[u8], cmap: &HashMap<Vec<u8>, String>) -> String {
    let bytes = parse_pdf_hex_bytes(hex);
    if bytes.is_empty() { return String::new(); }
    if bytes.starts_with(&[0xFE, 0xFF]) {
        let mut units = Vec::new();
        let mut i = 2usize;
        while i + 1 < bytes.len() {
            units.push(u16::from_be_bytes([bytes[i], bytes[i + 1]]));
            i += 2;
        }
        return String::from_utf16_lossy(&units);
    }
    if !cmap.is_empty() {
        let mut out = String::new();
        let mut i = 0usize;
        let mut matched_any = false;
        while i < bytes.len() {
            if i + 2 <= bytes.len() {
                if let Some(s) = cmap.get(&bytes[i..i + 2]) {
                    out.push_str(s);
                    i += 2;
                    matched_any = true;
                    continue;
                }
            }
            if let Some(s) = cmap.get(&bytes[i..i + 1]) {
                out.push_str(s);
                i += 1;
                matched_any = true;
                continue;
            }
            out.push(win1252_char(bytes[i]));
            i += 1;
        }
        if matched_any { return out; }
    }
    let mut out = String::with_capacity(bytes.len());
    for &b in &bytes {
        if b == 0 { continue; }
        if b >= 0x20 || b == b'\n' || b == b'\t' {
            out.push(win1252_char(b));
        }
    }
    out
}

fn decode_cmap_target(dst: &[u8]) -> String {
    if dst.len() >= 2 && dst.len() % 2 == 0 {
        let units: Vec<u16> = dst
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&units)
    } else {
        dst.iter().map(|&b| win1252_char(b)).collect()
    }
}

fn parse_tounicode_cmap(data: &[u8], cmap: &mut HashMap<Vec<u8>, String>) {
    let txt = String::from_utf8_lossy(data);
    if !txt.contains("beginbfchar") && !txt.contains("beginbfrange") {
        return;
    }
    let mut in_char = false;
    let mut in_range = false;
    for line in txt.lines() {
        let t = line.trim();
        if t.ends_with("beginbfchar") { in_char = true; continue; }
        if t.ends_with("endbfchar") { in_char = false; continue; }
        if t.ends_with("beginbfrange") { in_range = true; continue; }
        if t.ends_with("endbfrange") { in_range = false; continue; }
        if !(in_char || in_range) { continue; }
        let mut hexes: Vec<Vec<u8>> = Vec::new();
        let mut cur = 0usize;
        while let Some(lt) = t[cur..].find('<') {
            let s = cur + lt + 1;
            let Some(gt_rel) = t[s..].find('>') else { break; };
            hexes.push(parse_pdf_hex_bytes(&t.as_bytes()[s..s + gt_rel]));
            cur = s + gt_rel + 1;
        }
        if in_char && hexes.len() >= 2 {
            // Support multiple <src> <dst> pairs on one line
            let mut p = 0usize;
            while p + 1 < hexes.len() {
                cmap.insert(hexes[p].clone(), decode_cmap_target(&hexes[p + 1]));
                p += 2;
            }
        } else if in_range && hexes.len() >= 3 && hexes[0].len() == hexes[1].len() && (1..=2).contains(&hexes[0].len()) {
            let start_k = if hexes[0].len() == 2 { u16::from_be_bytes([hexes[0][0], hexes[0][1]]) } else { hexes[0][0] as u16 };
            let end_k = if hexes[1].len() == 2 { u16::from_be_bytes([hexes[1][0], hexes[1][1]]) } else { hexes[1][0] as u16 };
            let span = end_k.saturating_sub(start_k).min(512);
            if t.contains('[') {
                // Array form: <start> <end> [<dst0> <dst1> ...]
                for off in 0..=span {
                    if let Some(dst) = hexes.get(2 + off as usize) {
                        if dst.is_empty() { continue; }
                        let k = start_k + off;
                        let key = if hexes[0].len() == 2 { k.to_be_bytes().to_vec() } else { vec![k as u8] };
                        cmap.insert(key, decode_cmap_target(dst));
                    }
                }
            } else if !hexes[2].is_empty() {
                if hexes[2].len() > 2 && hexes[2].len() % 2 == 0 {
                    let base = hexes[2].clone();
                    for off in 0..=span {
                        let k = start_k + off;
                        let key = if hexes[0].len() == 2 { k.to_be_bytes().to_vec() } else { vec![k as u8] };
                        let mut cur_b = base.clone();
                        let last = cur_b.len() - 2;
                        let last_u = u16::from_be_bytes([cur_b[last], cur_b[last + 1]]).wrapping_add(off);
                        cur_b[last..].copy_from_slice(&last_u.to_be_bytes());
                        cmap.insert(key, decode_cmap_target(&cur_b));
                    }
                } else {
                    let dst0 = if hexes[2].len() == 2 { u16::from_be_bytes([hexes[2][0], hexes[2][1]]) } else { hexes[2][0] as u16 };
                    for off in 0..=span {
                        let k = start_k + off;
                        let key = if hexes[0].len() == 2 { k.to_be_bytes().to_vec() } else { vec![k as u8] };
                        if let Some(ch) = char::from_u32((dst0 as u32).saturating_add(off as u32)) {
                            cmap.insert(key, ch.to_string());
                        }
                    }
                }
            }
        }
    }
}

fn find_bytes(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from + needle.len() > hay.len() { return None; }
    hay[from..].windows(needle.len()).position(|w| w == needle).map(|p| from + p)
}

#[inline]
fn is_pdf_delim(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b'\x0C' | b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
}

#[inline]
fn token_matches_op(data: &[u8], pos: usize, op: &[u8]) -> bool {
    if pos + op.len() > data.len() || &data[pos..pos + op.len()] != op {
        return false;
    }
    let before_ok = pos == 0 || is_pdf_delim(data[pos - 1]);
    let after_ok = pos + op.len() == data.len() || is_pdf_delim(data[pos + op.len()]);
    before_ok && after_ok
}

fn stream_has_pdf_text_block(data: &[u8]) -> bool {
    let mut has_bt = false;
    let mut has_show = false;
    let mut i = 0usize;
    while i < data.len() {
        if data[i] == b'%' {
            while i < data.len() && data[i] != b'\n' { i += 1; }
            continue;
        }
        if !has_bt && token_matches_op(data, i, b"BT") {
            has_bt = true;
            i += 2;
            continue;
        }
        if has_bt && (token_matches_op(data, i, b"Tj") || token_matches_op(data, i, b"TJ") || data[i] == b'\'' || data[i] == b'"') {
            has_show = true;
            break;
        }
        i += 1;
    }
    has_bt && has_show
}

fn parse_pdf_literal_string(data: &[u8], start_after_open: usize) -> (String, usize) {
    let mut s = String::new();
    let mut i = start_after_open;
    let mut depth = 1i32;
    while i < data.len() {
        let b = data[i];
        if b == b'\\' && i + 1 < data.len() {
            i += 1;
            let nb = data[i];
            match nb {
                b'n' => s.push('\n'),
                b'r' => {}
                b't' => s.push(' '),
                b'b' => {}
                b'f' => s.push('\n'),
                b'(' | b')' | b'\\' => s.push(nb as char),
                b'0'..=b'7' => {
                    let mut val = (nb - b'0') as u32;
                    for _ in 0..2 {
                        if i + 1 < data.len() && (b'0'..=b'7').contains(&data[i + 1]) {
                            i += 1;
                            val = val * 8 + (data[i] - b'0') as u32;
                        } else {
                            break;
                        }
                    }
                    if (0x20..=0xFF).contains(&val) {
                        s.push(win1252_char(val as u8));
                    }
                }
                b'\r' => {
                    if i + 1 < data.len() && data[i + 1] == b'\n' { i += 1; }
                }
                b'\n' => {}
                _ => s.push(win1252_char(nb)),
            }
        } else if b == b'(' {
            depth += 1;
            s.push('(');
        } else if b == b')' {
            depth -= 1;
            if depth <= 0 {
                return (s, i + 1);
            }
            s.push(')');
        } else if b >= 0x20 || b == b'\n' || b == b'\t' {
            s.push(win1252_char(b));
        }
        i += 1;
    }
    (s, i)
}

fn push_space_if_needed(out: &mut String) {
    if !out.is_empty() && !out.ends_with(' ') && !out.ends_with('\n') && !out.ends_with('\t') {
        out.push(' ');
    }
}

fn push_newline_if_needed(out: &mut String) {
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
}

fn extract_pdf_text_from_content(data: &[u8], cmap: &HashMap<Vec<u8>, String>, out: &mut String) {
    let mut i = 0usize;
    let mut in_bt = false;
    let mut in_tj_arr = false;
    let mut pending_str = String::new();
    let mut nums: Vec<f32> = Vec::new();
    let mut tm_prev_y: Option<f32> = None;

    while i < data.len() {
        let b = data[i];
        if b == b'%' {
            while i < data.len() && data[i] != b'\n' { i += 1; }
            continue;
        }
        if !in_bt {
            if token_matches_op(data, i, b"BT") {
                in_bt = true;
                in_tj_arr = false;
                pending_str.clear();
                nums.clear();
                tm_prev_y = None;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if b == b'(' {
            let (s, next_i) = parse_pdf_literal_string(data, i + 1);
            pending_str.push_str(&s);
            i = next_i;
            continue;
        }
        if b == b'<' && i + 1 < data.len() && data[i + 1] == b'<' {
            // Skip tagged-PDF dictionary delimiters `<< ... >>` instead of decoding `/MCID` as hex.
            let mut j = i + 2;
            let mut depth = 1usize;
            while j + 1 < data.len() && depth > 0 {
                if data[j] == b'<' && data[j + 1] == b'<' {
                    depth += 1;
                    j += 2;
                } else if data[j] == b'>' && data[j + 1] == b'>' {
                    depth -= 1;
                    j += 2;
                } else {
                    j += 1;
                }
            }
            i = j;
            continue;
        }
        if b == b'<' && i + 1 < data.len() && data[i + 1] != b'<' {
            let start = i + 1;
            if let Some(gt) = find_bytes(data, b">", start) {
                let s = decode_pdf_hex_string(&data[start..gt], cmap);
                pending_str.push_str(&s);
                i = gt + 1;
                continue;
            }
        }
        if b == b'[' {
            in_tj_arr = true;
            pending_str.clear();
            i += 1;
            continue;
        }
        if b == b']' && in_tj_arr {
            in_tj_arr = false;
            i += 1;
            continue;
        }
        if b.is_ascii_digit() || ((b == b'-' || b == b'+' || b == b'.') && i + 1 < data.len() && (data[i + 1].is_ascii_digit() || data[i + 1] == b'.')) {
            let ns = i;
            i += 1;
            while i < data.len() && (data[i].is_ascii_digit() || data[i] == b'.' || data[i] == b'e' || data[i] == b'E' || data[i] == b'-' || data[i] == b'+') {
                if (data[i] == b'-' || data[i] == b'+') && !matches!(data[i - 1], b'e' | b'E') {
                    break;
                }
                i += 1;
            }
            if let Ok(v) = std::str::from_utf8(&data[ns..i]).unwrap_or("").parse::<f32>() {
                if in_tj_arr {
                    // Negative TJ kerning adjustment <= -140 (in 1/1000 em) represents a word space.
                    if v <= -140.0 {
                        push_space_if_needed(&mut pending_str);
                    }
                } else {
                    if nums.len() >= 6 { nums.remove(0); }
                    nums.push(v);
                }
            }
            continue;
        }
        if token_matches_op(data, i, b"ET") {
            if !pending_str.is_empty() {
                out.push_str(&pending_str);
                pending_str.clear();
            }
            push_newline_if_needed(out);
            in_bt = false;
            in_tj_arr = false;
            nums.clear();
            tm_prev_y = None;
            i += 2;
            continue;
        }
        if token_matches_op(data, i, b"Tj") || token_matches_op(data, i, b"TJ") {
            if !pending_str.is_empty() {
                out.push_str(&pending_str);
                pending_str.clear();
            }
            nums.clear();
            i += 2;
            continue;
        }
        if token_matches_op(data, i, b"Td") || token_matches_op(data, i, b"TD") {
            if !pending_str.is_empty() {
                out.push_str(&pending_str);
                pending_str.clear();
            }
            if nums.len() >= 2 {
                let dx = nums[nums.len() - 2];
                let dy = nums[nums.len() - 1];
                if dy.abs() > 1.0 {
                    push_newline_if_needed(out);
                } else if dx > 2.0 {
                    push_space_if_needed(out);
                }
            } else {
                push_newline_if_needed(out);
            }
            nums.clear();
            i += 2;
            continue;
        }
        if token_matches_op(data, i, b"Tm") {
            if !pending_str.is_empty() {
                out.push_str(&pending_str);
                pending_str.clear();
            }
            if nums.len() >= 6 {
                let ty = nums[5];
                if let Some(py) = tm_prev_y {
                    if (ty - py).abs() > 1.5 {
                        push_newline_if_needed(out);
                    }
                }
                tm_prev_y = Some(ty);
            }
            nums.clear();
            i += 2;
            continue;
        }
        if token_matches_op(data, i, b"T*") {
            if !pending_str.is_empty() {
                out.push_str(&pending_str);
                pending_str.clear();
            }
            push_newline_if_needed(out);
            nums.clear();
            i += 2;
            continue;
        }
        if (b == b'\'' || b == b'"') && !in_tj_arr {
            if !pending_str.is_empty() {
                out.push_str(&pending_str);
                push_newline_if_needed(out);
                pending_str.clear();
            }
            nums.clear();
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() {
            while i < data.len() && (data[i].is_ascii_alphanumeric() || data[i] == b'*' || data[i] == b'_') {
                i += 1;
            }
            if !in_tj_arr {
                nums.clear();
            }
            continue;
        }
        i += 1;
    }
    if !pending_str.trim().is_empty() {
        out.push_str(&pending_str);
        push_newline_if_needed(out);
    }
}

fn is_readable_ratio(s: &str) -> bool {
    let total = s.chars().count();
    if total == 0 { return false; }
    let good = s.chars().filter(|c| c.is_alphanumeric() || c.is_ascii_punctuation() || c.is_whitespace()).count();
    good * 10 >= total * 7
}

fn is_binary_font_or_xml_stream(data: &[u8]) -> bool {
    if data.len() < 4 { return false; }
    if &data[..4] == b"\x00\x01\x00\x00"
        || &data[..4] == b"OTTO"
        || &data[..4] == b"true"
        || &data[..4] == b"ttcf"
    {
        return true;
    }
    let head = String::from_utf8_lossy(&data[..data.len().min(64)]);
    head.starts_with("%!PS-AdobeFont")
        || head.starts_with("%!FontType1")
        || head.starts_with("<?xpacket")
        || head.starts_with("<?xml")
}

fn header_should_skip_stream(hdr: &str) -> bool {
    for marker in [
        "/Length1",
        "/Subtype/Image",
        "/Subtype /Image",
        "/Subtype/XML",
        "/Subtype /XML",
        "/Type/Metadata",
        "/Type /Metadata",
        "/Type/XRef",
        "/Type /XRef",
        "/Type/ObjStm",
        "/Type /ObjStm",
        "/DCTDecode",
        "/JPXDecode",
        "/JBIG2Decode",
        "/CCITTFaxDecode",
        "/ONLYOFFICEFORM",
    ] {
        if hdr.contains(marker) {
            return true;
        }
    }
    false
}

fn normalize_pdf_text(src: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut prev_blank = false;
    for ln in src.replace('\r', "").lines() {
        let collapsed = ln.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            if !prev_blank && !lines.is_empty() {
                lines.push(String::new());
                prev_blank = true;
            }
        } else {
            lines.push(collapsed);
            prev_blank = false;
        }
    }
    lines.join("\n").trim().to_string()
}

fn extract_pdf_text(path: &Path, raw: &[u8]) -> Result<String, String> {
    // 1. Optional external `pdftotext` (hidden window, zero console flash)
    if let Ok(out) = run_hidden(Command::new("pdftotext").arg(path).arg("-")).output() {
        if out.status.success() {
            let txt = decode_text_bytes(&out.stdout);
            if txt.trim().len() >= 16 {
                return Ok(txt);
            }
        }
    }

    // 2. Collect content streams & ToUnicode CMaps (skipping fonts, images, XML metadata, XRef, ObjStm)
    let mut streams: Vec<Vec<u8>> = Vec::new();
    let mut cmap: HashMap<Vec<u8>, String> = HashMap::new();
    let mut cur = 0usize;
    while let Some(sp) = find_bytes(raw, b"stream", cur) {
        if sp >= 3 && &raw[sp - 3..sp] == b"end" {
            cur = sp + 6;
            continue;
        }
        let mut ds = sp + 6;
        if ds < raw.len() && raw[ds] == b'\r' { ds += 1; }
        if ds < raw.len() && raw[ds] == b'\n' { ds += 1; }
        else {
            cur = sp + 6;
            continue;
        }
        let Some(ep) = find_bytes(raw, b"endstream", ds) else { break; };
        let mut de = ep;
        if de > ds && raw[de - 1] == b'\n' { de -= 1; }
        if de > ds && raw[de - 1] == b'\r' { de -= 1; }
        let body = &raw[ds..de];
        let mut hdr_start = sp.saturating_sub(512);
        if let Some(prev_eo) = raw[hdr_start..sp].windows(6).rposition(|w| w == b"endobj") {
            hdr_start += prev_eo + 6;
        }
        if let Some(prev_es) = raw[hdr_start..sp].windows(9).rposition(|w| w == b"endstream") {
            hdr_start += prev_es + 9;
        }
        let hdr = String::from_utf8_lossy(&raw[hdr_start..sp]);
        if !header_should_skip_stream(&hdr) {
            let is_flate = hdr.contains("/FlateDecode") || hdr.contains("/Fl ");
            let decoded = if is_flate {
                zlib_inflate(body, MAX_INFLATE_BYTES)
                    .or_else(|_| deflate_inflate(body, MAX_INFLATE_BYTES))
                    .ok()
            } else {
                zlib_inflate(body, MAX_INFLATE_BYTES).ok()
            };
            let content = decoded.unwrap_or_else(|| body.to_vec());
            if is_binary_font_or_xml_stream(&content) {
                cur = ep + 9;
                continue;
            }
            let txt_preview = String::from_utf8_lossy(&content[..content.len().min(4096)]);
            if txt_preview.contains("begincmap") || txt_preview.contains("beginbfchar") || txt_preview.contains("beginbfrange") {
                parse_tounicode_cmap(&content, &mut cmap);
            } else if stream_has_pdf_text_block(&content) {
                streams.push(content);
            }
        }
        cur = ep + 9;
    }

    let mut out = String::new();
    for st in &streams {
        let mut chunk = String::new();
        extract_pdf_text_from_content(st, &cmap, &mut chunk);
        let norm = normalize_pdf_text(&chunk);
        if norm.len() >= 2 && is_readable_ratio(&norm) {
            out.push_str(&norm);
            out.push('\n');
        }
        if out.len() >= MAX_EXTRACTED_CHARS { break; }
    }

    // 3. Fallback scan of uncompressed raw bytes only for minimal stream-less PDFs
    if out.trim().len() < 8 && streams.is_empty() {
        let mut raw_chunk = String::new();
        extract_pdf_text_from_content(raw, &cmap, &mut raw_chunk);
        let norm = normalize_pdf_text(&raw_chunk);
        if norm.len() > out.trim().len() && is_readable_ratio(&norm) {
            out = norm;
        }
    }

    let clean = normalize_pdf_text(&out);
    if clean.is_empty() {
        return Err("PDF contains no extractable text (scanned image PDFs need OCR or .txt/.docx)".to_string());
    }
    Ok(clean)
}

// =============================================================================
// 5. Public Entrypoint
// =============================================================================

pub fn extract_document_text(path: &Path) -> Result<String, String> {
    if !path.is_file() {
        return Err(format!("Document not found: {}", path.display()));
    }
    const MAX_DOC_BYTES: u64 = 64 * 1024 * 1024;
    let fsize = fs::metadata(path).map_err(|e| format!("stat doc {}: {}", path.display(), e))?.len();
    if fsize > MAX_DOC_BYTES {
        return Err(format!("Document too large ({} MB > 64 MB cap): {}", fsize / (1024 * 1024), path.display()));
    }
    let raw = fs::read(path).map_err(|e| format!("read doc {}: {}", path.display(), e))?;
    if raw.is_empty() {
        return Err(format!("Document is empty: {}", path.display()));
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let text = match ext.as_str() {
        "docx" => extract_docx_text(path, &raw)?,
        "pptx" => extract_pptx_text(path, &raw)?,
        "xlsx" => extract_xlsx_text(path, &raw)?,
        "odt" | "ods" | "odp" => extract_odt_text(path, &raw)?,
        "pdf" => extract_pdf_text(path, &raw)?,
        "rtf" => extract_rtf_text(&raw),
        "html" | "htm" | "xml" => extract_html_text(&raw),
        "doc" => extract_binary_text_runs(&raw),
        _ => {
            if raw.starts_with(b"%PDF-") {
                extract_pdf_text(path, &raw)?
            } else if raw.starts_with(b"{\\rtf") {
                extract_rtf_text(&raw)
            } else {
                decode_text_bytes(&raw)
            }
        }
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(format!("No readable text extracted from {}", path.display()));
    }
    if trimmed.chars().count() > MAX_EXTRACTED_CHARS {
        Ok(trimmed.chars().take(MAX_EXTRACTED_CHARS).collect())
    } else {
        Ok(trimmed.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adler32(data: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &x in data {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }

    fn deflate_stored(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let chunks: Vec<&[u8]> = if data.is_empty() { vec![&[]] } else { data.chunks(65535).collect() };
        for (idx, ch) in chunks.iter().enumerate() {
            let bfinal = if idx + 1 == chunks.len() { 1u8 } else { 0u8 };
            out.push(bfinal); // BTYPE=00
            let len = ch.len() as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(ch);
        }
        out
    }

    fn zlib_stored(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78u8, 0x01u8];
        out.extend_from_slice(&deflate_stored(data));
        out.extend_from_slice(&adler32(data).to_be_bytes());
        out
    }

    fn build_fixed_huff_sample(msg: &[u8]) -> Vec<u8> {
        // Minimal bit writer for RFC 1951 fixed Huffman literal-only block
        let mut bits: Vec<u8> = Vec::new();
        let mut cur = 0u8;
        let mut nbits = 0u32;
        let mut push_bits = |val: u32, count: u32, msb_first: bool| {
            for idx in 0..count {
                let k = if msb_first { count - 1 - idx } else { idx };
                cur |= (((val >> k) & 1) as u8) << nbits;
                nbits += 1;
                if nbits == 8 { bits.push(cur); cur = 0; nbits = 0; }
            }
        };
        push_bits(1, 1, false); // BFINAL=1
        push_bits(1, 2, false); // BTYPE=01 (fixed)
        for &b in msg {
            if b <= 143 {
                push_bits(0x30 + b as u32, 8, true);
            } else {
                push_bits(0x190 + (b as u32 - 144), 9, true);
            }
        }
        push_bits(0, 7, true); // EOB = 256
        if nbits > 0 { bits.push(cur); }
        bits
    }

    fn make_zip(entries: &[(&str, u16, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, method, data) in entries {
            let lfh_off = out.len() as u32;
            let comp = if method == 8 { deflate_stored(data) } else { data.to_vec() };
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&method.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&comp);

            cd.extend_from_slice(b"PK\x01\x02");
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&lfh_off.to_le_bytes());
            cd.extend_from_slice(name.as_bytes());
        }
        let cd_off = out.len() as u32;
        let cd_sz = cd.len() as u32;
        out.extend_from_slice(&cd);
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_sz.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn deflate_stored_and_fixed_huffman_roundtrip() {
        let msg = b"HyperRWKV pure-Rust DEFLATE test message 12345!";
        let st = zlib_stored(msg);
        assert_eq!(zlib_inflate(&st, 4096).expect("zlib stored"), msg);
        let fx = build_fixed_huff_sample(msg);
        assert_eq!(deflate_inflate(&fx, 4096).expect("fixed huff"), msg);
    }

    #[test]
    fn docx_zip_stored_and_deflated_extracts_cleanly() {
        let dir = std::env::temp_dir().join(format!("hrwkv_docx_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let xml = b"<w:document><w:body><w:p><w:r><w:t>Project ORION-99</w:t></w:r></w:p><w:p><w:r><w:t>Thrust &amp; Fuel: 420 kN</w:t></w:r></w:p></w:body></w:document>";
        for (idx, method) in [0u16, 8u16].iter().enumerate() {
            let p = dir.join(format!("test_{}.docx", idx));
            fs::write(&p, make_zip(&[("word/document.xml", *method, xml)])).expect("write");
            let txt = extract_document_text(&p).expect("extract docx");
            assert!(txt.contains("Project ORION-99"), "got: {}", txt);
            assert!(txt.contains("Thrust & Fuel: 420 kN"), "got: {}", txt);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn flatedecode_pdf_and_utf16_hex_extracts_cleanly() {
        let dir = std::env::temp_dir().join(format!("hrwkv_pdf_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let stream_plain = b"BT /F1 12 Tf (Secret codename: ) Tj [(NOVA-77)] TJ Td <FEFF00480065006C006C006F> Tj ET";
        let z = zlib_stored(stream_plain);
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n1 0 obj\n<< /Length ");
        pdf.extend_from_slice(z.len().to_string().as_bytes());
        pdf.extend_from_slice(b" /Filter /FlateDecode >>\nstream\n");
        pdf.extend_from_slice(&z);
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");
        let p = dir.join("sample.pdf");
        fs::write(&p, pdf).expect("write pdf");
        let txt = extract_document_text(&p).expect("extract pdf");
        assert!(txt.contains("NOVA-77"), "got: {}", txt);
        assert!(txt.contains("Hello"), "got: {}", txt);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rtf_utf16le_and_html_extract_cleanly() {
        let dir = std::env::temp_dir().join(format!("hrwkv_misc_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let rtf_p = dir.join("a.rtf");
        fs::write(&rtf_p, r"{\rtf1\ansi{\fonttbl{\f0 Arial;}}Hello \par RTF World!}").expect("write");
        let rt = extract_document_text(&rtf_p).expect("rtf");
        assert!(rt.contains("Hello") && rt.contains("RTF World!"), "got: {}", rt);

        let u16_p = dir.join("u16.txt");
        let mut bytes = vec![0xFFu8, 0xFEu8];
        for cu in "UTF16 Saturn Note".encode_utf16() {
            bytes.extend_from_slice(&cu.to_le_bytes());
        }
        fs::write(&u16_p, bytes).expect("write u16");
        let ut = extract_document_text(&u16_p).expect("u16");
        assert!(ut.contains("UTF16 Saturn Note"), "got: {}", ut);

        let html_p = dir.join("page.html");
        fs::write(&html_p, "<html><head><style>body{color:red}</style></head><body><script>bad()</script><p>Clean &amp; Crisp</p></body></html>").expect("write html");
        let ht = extract_document_text(&html_p).expect("html");
        assert!(ht.contains("Clean & Crisp") && !ht.contains("bad()") && !ht.contains("color:red"), "got: {}", ht);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cidfont_tounicode_tj_kerning_and_embedded_font_skipped() {
        let dir = std::env::temp_dir().join(format!("hrwkv_cid_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let content_s = zlib_stored(
            b"q BT /F1 11 Tf 72 720 Td [<0001000200030004>-277.8<00030004>]TJ 0 -14 Td <0001> Tj <0002> Tj <0003> Tj <0004> Tj <0005> Tj <0003> Tj <0004> Tj ET Q",
        );
        let fake_font_s = zlib_stored(b"\x00\x01\x00\x00 BT (LICENSE CONTRACT AUTHORS) Tj ET");
        let cmap_s = zlib_stored(
            b"/CIDInit /ProcSet findresource begin begincmap 5 beginbfchar\n<0001> <0054>\n<0002> <0068>\n<0003> <0069>\n<0004> <0073>\n<0005> <0020>\nendbfchar endcmap",
        );
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.7\n1 0 obj << /Filter [/FlateDecode] /Length ");
        pdf.extend_from_slice(content_s.len().to_string().as_bytes());
        pdf.extend_from_slice(b" >>\nstream\n");
        pdf.extend_from_slice(&content_s);
        pdf.extend_from_slice(b"\nendstream\nendobj\n2 0 obj << /Filter [/FlateDecode] /Length1 40 /Length ");
        pdf.extend_from_slice(fake_font_s.len().to_string().as_bytes());
        pdf.extend_from_slice(b" >>\nstream\n");
        pdf.extend_from_slice(&fake_font_s);
        pdf.extend_from_slice(b"\nendstream\nendobj\n3 0 obj << /Filter [/FlateDecode] /Length ");
        pdf.extend_from_slice(cmap_s.len().to_string().as_bytes());
        pdf.extend_from_slice(b" >>\nstream\n");
        pdf.extend_from_slice(&cmap_s);
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");
        let p = dir.join("cid.pdf");
        fs::write(&p, pdf).expect("write cid pdf");
        let txt = extract_document_text(&p).expect("extract cid pdf");
        assert!(txt.contains("This is"), "expected 'This is', got: {:?}", txt);
        assert!(txt.contains("This is"), "char-by-char Tj failed: {:?}", txt);
        assert!(!txt.contains("LICENSE") && !txt.contains("CONTRACT"), "font leaked: {:?}", txt);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn workspace_hyperdos_pdf_extracts_real_text() {
        let p = Path::new(r"C:\Users\qpwim\.gemini\antigravity\scratch\stackC\HYPERDOS4_EXPERT_GUIDE.pdf");
        if p.is_file() {
            let txt = extract_document_text(p).expect("hyperdos pdf");
            assert!(txt.len() >= 200, "too short: {}", txt.len());
            assert!(txt.to_ascii_lowercase().contains("hyperdos"), "unexpected text: {}", &txt[..txt.len().min(200)]);
        }
    }

    #[test]
    fn pass4_pdf_cmap_dict_and_xml_boundaries() {
        let mut cmap = HashMap::new();
        parse_tounicode_cmap(b"beginbfrange\n<> <> <>\n<00> <01> <0041>\nendbfrange\n", &mut cmap);
        assert_eq!(cmap.get(&vec![0x00]), Some(&"A".to_string()));
        assert_eq!(cmap.get(&vec![0x01]), Some(&"B".to_string()));

        let mut out = String::new();
        extract_pdf_text_from_content(b"BT /P <</MCID 12>> BDC (Hello) Tj EMC ET", &cmap, &mut out);
        assert!(out.contains("Hello") && !out.contains('\u{00CD}'), "got: {:?}", out);

        let xml = "<rowBreaks><brk/></rowBreaks><row>Real</row>";
        let vals = extract_xml_tag_values(xml, "row");
        assert_eq!(vals, vec!["Real".to_string()]);
    }
}
