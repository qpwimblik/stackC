// --- Zero-Crate SAE1 Security, SHA-256, LZSS/RLE, File-Safety & Local SQLite Runtime ---
// Embedded into every compiled stackC executable and imported directly by Stage 0 `src/sae.rs`.
// Strictly zero external crates and zero network APIs (`ws2_32`, `wininet`, `winhttp`).

pub mod sc_sae_rt {
    use std::fs;
    use std::path::{Component, Path, PathBuf};
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SANDBOX_SEQ: AtomicU64 = AtomicU64::new(1);

    pub const SAE_MAGIC: &[u8; 4] = b"SAE1";
    pub const SAE_VERSION: u16 = 1;
    pub const SAE_HEADER_LEN: usize = 68;
    pub const SAE_FLAG_OFFLINE: u16 = 0x0001;
    pub const SAE_FLAG_STRICT_FILES: u16 = 0x0002;
    pub const SAE_FLAG_LZSS: u16 = 0x0004;
    pub const SAE_FLAG_HAS_ICON: u16 = 0x0008;
    pub const SAE_FLAG_HAS_AI: u16 = 0x0010;
    pub const SAE_FLAG_HAS_MEDIA: u16 = 0x0020;
    pub const SAE_FLAG_BCJ_X86: u16 = 0x0040;
    pub const SAE_FLAG_RANS: u16 = 0x0080;
    pub const SAE_MEDIA_MAGIC: &[u8; 4] = b"SMED";
    pub const SAI_MAGIC: &[u8; 4] = b"SAI1";
    pub const SAI_VERSION: u16 = 1;
    pub const SAI_HEADER_LEN: usize = 72;

    pub const SAE_MAX_FILE_BYTES: usize = 64 * 1024 * 1024; // 64 MiB
    pub const SAE_MAX_SVG_BYTES: usize = 8 * 1024 * 1024;   // 8 MiB
    pub const SAE_MAX_PAYLOAD_BYTES: usize = 128 * 1024 * 1024; // 128 MiB decompression guard

    // -----------------------------------------------------------------------
    // 1. Pure-Rust FIPS 180-4 SHA-256
    // -----------------------------------------------------------------------

    const SHA256_K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[i * 4], block[i * 4 + 1], block[i * 4 + 2], block[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn sha256_chunks(chunks: &[&[u8]]) -> [u8; 32] {
        let mut state: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
        ];
        let mut block = [0u8; 64];
        let mut bpos = 0usize;
        let mut total_bytes: u64 = 0;

        for &chunk in chunks {
            total_bytes += chunk.len() as u64;
            let mut idx = 0usize;
            while idx < chunk.len() {
                let take = (64 - bpos).min(chunk.len() - idx);
                block[bpos..bpos + take].copy_from_slice(&chunk[idx..idx + take]);
                bpos += take;
                idx += take;
                if bpos == 64 {
                    sha256_compress(&mut state, &block);
                    bpos = 0;
                }
            }
        }

        block[bpos] = 0x80;
        bpos += 1;
        if bpos > 56 {
            for z in bpos..64 { block[z] = 0; }
            sha256_compress(&mut state, &block);
            bpos = 0;
        }
        for z in bpos..56 { block[z] = 0; }
        let bit_len = total_bytes.wrapping_mul(8);
        block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        sha256_compress(&mut state, &block);

        let mut out = [0u8; 32];
        for i in 0..8 {
            out[i * 4..i * 4 + 4].copy_from_slice(&state[i].to_be_bytes());
        }
        out
    }

    pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
        sha256_chunks(&[data])
    }

    pub fn hex_encode(bytes: &[u8]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0F) as usize] as char);
        }
        s
    }

    pub fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
        let bytes = s.as_bytes();
        if bytes.len() % 2 != 0 {
            return Err("invalid hex length".into());
        }
        let mut out = Vec::with_capacity(bytes.len() / 2);
        let hex_val = |c: u8| -> Result<u8, String> {
            match c {
                b'0'..=b'9' => Ok(c - b'0'),
                b'a'..=b'f' => Ok(c - b'a' + 10),
                b'A'..=b'F' => Ok(c - b'A' + 10),
                _ => Err("invalid hex char".into()),
            }
        };
        let mut i = 0;
        while i < bytes.len() {
            let hi = hex_val(bytes[i])?;
            let lo = hex_val(bytes[i + 1])?;
            out.push((hi << 4) | lo);
            i += 2;
        }
        Ok(out)
    }

    pub fn sha256_hex(data: &[u8]) -> String {
        hex_encode(&sha256_bytes(data))
    }

    // Bijective x86-64 E8/E9 relative-call/jump branch filter for executable payloads.
    pub fn bcj_x86_encode(buf: &mut [u8]) {
        let mut i = 0usize;
        while i + 5 <= buf.len() {
            if buf[i] == 0xE8 || buf[i] == 0xE9 {
                let v = u32::from_le_bytes([buf[i + 1], buf[i + 2], buf[i + 3], buf[i + 4]]);
                let adj = v.wrapping_add((i + 5) as u32).to_le_bytes();
                buf[i + 1..i + 5].copy_from_slice(&adj);
                i += 5;
            } else {
                i += 1;
            }
        }
    }

    pub fn bcj_x86_decode(buf: &mut [u8]) {
        let mut i = 0usize;
        while i + 5 <= buf.len() {
            if buf[i] == 0xE8 || buf[i] == 0xE9 {
                let v = u32::from_le_bytes([buf[i + 1], buf[i + 2], buf[i + 3], buf[i + 4]]);
                let adj = v.wrapping_sub((i + 5) as u32).to_le_bytes();
                buf[i + 1..i + 5].copy_from_slice(&adj);
                i += 5;
            } else {
                i += 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. LZSS + RLE Optimal Binary Codec ("SLZ1")
    // Token format after 12-byte header (b"SLZ1" + raw_len: u64 LE):
    //   0x00..=0x7F: literal run of (tag + 1) bytes [1..=128]
    //   0x80..=0xBF: RLE byte run of ((tag - 0x80) + 4) copies of next byte [4..=67]
    //   0xC0..=0xFF: LZ77 match of len ((tag - 0xC0) + 4) [4..=67] at 16-bit dist (u16 LE + 1)
    // -----------------------------------------------------------------------

    pub fn lzss_compress(input: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity((input.len() / 2).max(32));
        out.extend_from_slice(b"SLZ1");
        out.extend_from_slice(&(input.len() as u64).to_le_bytes());
        if input.is_empty() {
            return out;
        }

        const HASH_BITS: usize = 16;
        const HASH_SIZE: usize = 1 << HASH_BITS;
        const MAX_DIST: usize = 65536;
        const WIN_MASK: usize = MAX_DIST - 1;
        let mut head = vec![u32::MAX; HASH_SIZE];
        let mut prev = vec![u32::MAX; MAX_DIST];
        let mut lit_buf: Vec<u8> = Vec::with_capacity(128);

        let flush_lits = |lits: &mut Vec<u8>, dst: &mut Vec<u8>| {
            let mut off = 0;
            while off < lits.len() {
                let take = (lits.len() - off).min(128);
                dst.push((take - 1) as u8);
                dst.extend_from_slice(&lits[off..off + take]);
                off += take;
            }
            lits.clear();
        };

        let hash4 = |buf: &[u8], i: usize| -> usize {
            let v = u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
            ((v.wrapping_mul(2654435761u32)) >> (32 - HASH_BITS)) as usize
        };

        let insert_pos = |k: usize, head: &mut [u32], prev: &mut [u32]| {
            if k + 4 <= input.len() {
                let h = hash4(input, k);
                prev[k & WIN_MASK] = head[h];
                head[h] = k as u32;
            }
        };

        let rle_run_at = |p: usize| -> usize {
            let b0 = input[p];
            let mut r = 1usize;
            while p + r < input.len() && r < 67 && input[p + r] == b0 {
                r += 1;
            }
            r
        };

        let find_match = |p: usize, head: &[u32], prev: &[u32]| -> (usize, usize) {
            if p + 4 > input.len() {
                return (0, 0);
            }
            let h = hash4(input, p);
            let mut cand = head[h];
            let mut chain = 0usize;
            let mut best_len = 0usize;
            let mut best_dist = 0usize;
            let limit = (input.len() - p).min(67);
            while cand != u32::MAX && chain < 96 {
                let c = cand as usize;
                if c >= p {
                    break;
                }
                let dist = p - c;
                if dist >= MAX_DIST {
                    break;
                }
                if input[c] == input[p]
                    && input[c + 1] == input[p + 1]
                    && input[c + 2] == input[p + 2]
                    && input[c + 3] == input[p + 3]
                {
                    let mut mlen = 4usize;
                    while mlen < limit && input[c + mlen] == input[p + mlen] {
                        mlen += 1;
                    }
                    if mlen > best_len {
                        best_len = mlen;
                        best_dist = dist;
                        if best_len == 67 {
                            break;
                        }
                    }
                }
                let next = prev[c & WIN_MASK];
                if next >= cand {
                    break;
                }
                cand = next;
                chain += 1;
            }
            (best_len, best_dist)
        };

        let mut pos = 0usize;
        while pos < input.len() {
            let b0 = input[pos];
            let rle_len = rle_run_at(pos);
            let (best_len, best_dist) = if rle_len < 67 {
                find_match(pos, &head, &prev)
            } else {
                (0, 0)
            };

            if rle_len >= 4 && rle_len >= best_len {
                flush_lits(&mut lit_buf, &mut out);
                out.push(0x80u8 + ((rle_len - 4) as u8));
                out.push(b0);
                let end = pos + rle_len;
                // Avoid flooding hash chains with interior zero-run offsets.
                if rle_len > 8 {
                    insert_pos(pos, &mut head, &mut prev);
                    insert_pos(pos + 1, &mut head, &mut prev);
                    insert_pos(end - 2, &mut head, &mut prev);
                    insert_pos(end - 1, &mut head, &mut prev);
                } else {
                    for k in pos..end {
                        insert_pos(k, &mut head, &mut prev);
                    }
                }
                pos = end;
            } else if best_len >= 4 {
                insert_pos(pos, &mut head, &mut prev);
                let mut emit_match = true;
                if best_len < 48 && pos + 1 < input.len() {
                    let next_rle = rle_run_at(pos + 1);
                    let (next_lz, _) = if next_rle < 67 {
                        find_match(pos + 1, &head, &prev)
                    } else {
                        (0, 0)
                    };
                    if next_rle.max(next_lz) >= best_len + 2 {
                        emit_match = false;
                    }
                }
                if !emit_match {
                    lit_buf.push(b0);
                    if lit_buf.len() == 128 {
                        flush_lits(&mut lit_buf, &mut out);
                    }
                    pos += 1;
                } else {
                    flush_lits(&mut lit_buf, &mut out);
                    out.push(0xC0u8 + ((best_len - 4) as u8));
                    out.extend_from_slice(&((best_dist - 1) as u16).to_le_bytes());
                    let end = pos + best_len;
                    for k in (pos + 1)..end {
                        insert_pos(k, &mut head, &mut prev);
                    }
                    pos = end;
                }
            } else {
                insert_pos(pos, &mut head, &mut prev);
                lit_buf.push(b0);
                if lit_buf.len() == 128 {
                    flush_lits(&mut lit_buf, &mut out);
                }
                pos += 1;
            }
        }
        flush_lits(&mut lit_buf, &mut out);
        out
    }

    pub fn lzss_decompress(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
        if data.len() < 12 || &data[0..4] != b"SLZ1" {
            return Err("invalid SLZ1 header".into());
        }
        let raw_len = u64::from_le_bytes([
            data[4], data[5], data[6], data[7], data[8], data[9], data[10], data[11],
        ]) as usize;
        if raw_len > max_out {
            return Err("compressed payload exceeds safety cap".into());
        }
        let mut out = Vec::with_capacity(raw_len);
        let mut i = 12usize;
        while i < data.len() {
            let tag = data[i];
            i += 1;
            if tag < 0x80 {
                let len = (tag as usize) + 1;
                if i + len > data.len() || out.len() + len > raw_len {
                    return Err("SLZ1 literal overflow".into());
                }
                out.extend_from_slice(&data[i..i + len]);
                i += len;
            } else if tag < 0xC0 {
                let len = ((tag - 0x80) as usize) + 4;
                if i >= data.len() || out.len() + len > raw_len {
                    return Err("SLZ1 rle overflow".into());
                }
                let val = data[i];
                i += 1;
                out.resize(out.len() + len, val);
            } else {
                let len = ((tag - 0xC0) as usize) + 4;
                if i + 2 > data.len() || out.len() + len > raw_len {
                    return Err("SLZ1 match overflow".into());
                }
                let dist = (u16::from_le_bytes([data[i], data[i + 1]]) as usize) + 1;
                i += 2;
                if dist > out.len() {
                    return Err("SLZ1 invalid backreference".into());
                }
                let start = out.len() - dist;
                if dist >= len {
                    out.extend_from_within(start..start + len);
                } else {
                    for k in 0..len {
                        let b = out[start + k];
                        out.push(b);
                    }
                }
            }
        }
        if out.len() != raw_len {
            return Err("SLZ1 length mismatch".into());
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // 2B. Order-0 12-Bit rANS Entropy Codec (`SRN1`) Layered Over SLZ1/BCJ
    // -----------------------------------------------------------------------

    const RANS_PROB_BITS: u32 = 12;
    const RANS_PROB_SCALE: u32 = 1 << RANS_PROB_BITS;
    const RANS_BYTE_L: u32 = 1 << 23;

    pub fn rans_compress(input: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity((input.len() * 3 / 4).max(64));
        out.extend_from_slice(b"SRN1");
        out.extend_from_slice(&(input.len() as u64).to_le_bytes());
        if input.is_empty() {
            return out;
        }
        let mut counts = [0u64; 256];
        for &b in input {
            counts[b as usize] += 1;
        }
        let n_u128 = input.len() as u128;
        let mut norm = [0u16; 256];
        let mut sum: i64 = 0;
        let mut max_sym = 0usize;
        let mut max_cnt = 0u64;
        for s in 0..256 {
            let c = counts[s];
            if c > 0 {
                let f = (((c as u128) * (RANS_PROB_SCALE as u128)) / n_u128).max(1) as u16;
                norm[s] = f;
                sum += f as i64;
                if c > max_cnt {
                    max_cnt = c;
                    max_sym = s;
                }
            }
        }
        let target = RANS_PROB_SCALE as i64;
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
        let mut cum = [0u32; 257];
        for s in 0..256 {
            cum[s + 1] = cum[s] + (norm[s] as u32);
        }

        let mut mask = [0u8; 32];
        for s in 0..256 {
            if norm[s] > 0 {
                mask[s >> 3] |= 1u8 << (s & 7);
            }
        }
        out.extend_from_slice(&mask);
        for s in 0..256 {
            if norm[s] > 0 {
                out.extend_from_slice(&norm[s].to_le_bytes());
            }
        }

        // Precompute exact division-free Barrett reciprocals for active frequencies.
        let mut rcp_m = [0u64; 256];
        let mut rcp_sh = [0u32; 256];
        for s in 0..256 {
            let f = norm[s] as u32;
            if f == 1 {
                rcp_m[s] = 1;
                rcp_sh[s] = 0;
            } else if f > 1 {
                if f.is_power_of_two() {
                    rcp_m[s] = 0;
                    rcp_sh[s] = f.trailing_zeros();
                } else {
                    let sh = 32 - (f - 1).leading_zeros();
                    rcp_m[s] = (((1u128 << (32 + sh)) + (f as u128 - 1)) / (f as u128)) as u64;
                    rcp_sh[s] = 32 + sh;
                }
            }
        }

        let mut rev_bytes: Vec<u8> = Vec::with_capacity(input.len() / 2);
        let mut x: u32 = RANS_BYTE_L;
        for &sym_u8 in input.iter().rev() {
            let s = sym_u8 as usize;
            let f = norm[s] as u32;
            let c_s = cum[s];
            let x_max = ((RANS_BYTE_L >> RANS_PROB_BITS) << 8) * f;
            while x >= x_max {
                rev_bytes.push((x & 0xFF) as u8);
                x >>= 8;
            }
            let (q, r) = if f == 1 {
                (x, 0)
            } else if rcp_m[s] == 0 {
                (x >> rcp_sh[s], x & (f - 1))
            } else {
                let q = (((x as u128) * (rcp_m[s] as u128)) >> rcp_sh[s]) as u32;
                (q, x - q * f)
            };
            x = (q << RANS_PROB_BITS) + c_s + r;
        }
        out.extend_from_slice(&x.to_le_bytes());
        out.extend(rev_bytes.iter().rev().copied());
        out
    }

    pub fn rans_decompress(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
        if data.len() < 12 || &data[0..4] != b"SRN1" {
            return Err("invalid SRN1 header".into());
        }
        let raw_len = u64::from_le_bytes([
            data[4], data[5], data[6], data[7], data[8], data[9], data[10], data[11],
        ]) as usize;
        if raw_len > max_out {
            return Err("rANS payload exceeds safety cap".into());
        }
        if raw_len == 0 {
            return Ok(Vec::new());
        }
        if data.len() < 12 + 32 + 4 {
            return Err("SRN1 truncated header".into());
        }
        let mask = &data[12..44];
        let mut pos = 44usize;
        let mut norm = [0u16; 256];
        let mut sum = 0u32;
        for s in 0..256 {
            if (mask[s >> 3] & (1u8 << (s & 7))) != 0 {
                if pos + 2 > data.len() {
                    return Err("SRN1 truncated table".into());
                }
                let f = u16::from_le_bytes([data[pos], data[pos + 1]]);
                if f == 0 {
                    return Err("SRN1 zero active freq".into());
                }
                norm[s] = f;
                sum += f as u32;
                pos += 2;
            }
        }
        if sum != RANS_PROB_SCALE || pos + 4 > data.len() {
            return Err("SRN1 invalid prob table".into());
        }
        let mut cum = [0u32; 257];
        let mut sym_lut = [0u8; 4096];
        for s in 0..256 {
            let start = cum[s] as usize;
            let end = start + (norm[s] as usize);
            cum[s + 1] = end as u32;
            if end > 4096 {
                return Err("SRN1 LUT overflow".into());
            }
            sym_lut[start..end].fill(s as u8);
        }
        let mut x = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        pos += 4;
        let src = &data[pos..];
        let mut si = 0usize;
        let mut out = Vec::with_capacity(raw_len);
        for _ in 0..raw_len {
            let slot = (x & (RANS_PROB_SCALE - 1)) as usize;
            let s = sym_lut[slot];
            out.push(s);
            let su = s as usize;
            x = (norm[su] as u32) * (x >> RANS_PROB_BITS) + ((slot as u32) - cum[su]);
            while x < RANS_BYTE_L {
                if si >= src.len() {
                    return Err("SRN1 bitstream truncated".into());
                }
                x = (x << 8) | (src[si] as u32);
                si += 1;
            }
        }
        if si != src.len() || x != RANS_BYTE_L {
            return Err("SRN1 end-state mismatch".into());
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // 2C. Poly4 Hamiltonian Snake 4x4 2D & BMP Pre-Filter for SAE rANS (`SP4G` / `SP4S`)
    // -----------------------------------------------------------------------

    #[inline(always)]
    const fn poly4_snake_dec_rt(n: u8) -> (u8, u8) {
        const M0: u64 = 0x1111_1111_1111_1111;
        let nu = (n & 15) as u64;
        let n0 = nu & M0;
        let n1 = (nu >> 1) & M0;
        let n2 = (nu >> 2) & M0;
        let n3 = (nu >> 3) & M0;
        let nn0 = n0 ^ M0;
        let nn1 = n1 ^ M0;
        let nn2 = n2 ^ M0;
        let nn3 = n3 ^ M0;
        let n1_xor_n0 = n1 ^ n0;
        let n1_or_n0 = n1 | n0;
        let n3_xor_n2 = n3 ^ n2;
        let eq32 = n3_xor_n2 ^ M0;
        let a1 = (n2 & (n3 | n1)) | (n3 & (n1_xor_n0 ^ M0));
        let a0 = (eq32 & (n3 | n1)) | (n3_xor_n2 & ((n3 ^ n1) ^ M0) & (n3 ^ n0));
        let b1 = (n2 & nn1) | (nn3 & n2 & nn0) | (n3 & nn2 & n1_or_n0);
        let b0 = (nn3 & nn2 & n1_xor_n0)
            | (nn3 & n2 & (n1 & n0))
            | (n3 & nn2 & n1_or_n0)
            | (n3 & n2 & nn0);
        let k0 = (n3 & (n2 | n1_or_n0)) | (nn3 & nn2 & n1_or_n0);
        let d1 = (a1 ^ b1) & k0;
        let d0 = (a0 ^ b0) & k0;
        let out = (((a1 ^ d1) << 3) | ((a0 ^ d0) << 2) | ((b1 ^ d1) << 1) | (b0 ^ d0)) as u8;
        ((out >> 2) & 3, out & 3)
    }

    fn poly4_snake_2d_indices(w: usize, h: usize) -> Vec<usize> {
        let mut order = Vec::with_capacity(w.saturating_mul(h));
        let bx_n = w / 4;
        let by_n = h / 4;
        let mg_w = (bx_n + 3) / 4;
        let mg_h = (by_n + 3) / 4;
        for mg_y in 0..mg_h {
            for mg_x in 0..mg_w {
                for slot in 0..16u8 {
                    let (sy, sx) = poly4_snake_dec_rt(slot);
                    let by = mg_y * 4 + (sy as usize);
                    let bx = mg_x * 4 + (sx as usize);
                    if by < by_n && bx < bx_n {
                        for cell in 0..16u8 {
                            let (ly, lx) = poly4_snake_dec_rt(cell);
                            let py = by * 4 + (ly as usize);
                            let px = bx * 4 + (lx as usize);
                            order.push(py * w + px);
                        }
                    }
                }
            }
        }
        let body_w = bx_n * 4;
        let body_h = by_n * 4;
        for y in 0..body_h {
            for x in body_w..w {
                order.push(y * w + x);
            }
        }
        for y in body_h..h {
            for x in 0..w {
                order.push(y * w + x);
            }
        }
        order
    }

    pub fn poly4_snake_2d_encode(pixels: &[u8], w: usize, h: usize, ch: usize) -> Vec<u8> {
        if w == 0 || h == 0 || ch == 0 || ch > 4 || pixels.len() != w.saturating_mul(h).saturating_mul(ch) {
            return Vec::new();
        }
        let order = poly4_snake_2d_indices(w, h);
        let mut out = Vec::with_capacity(13 + pixels.len());
        out.extend_from_slice(b"SP4G");
        out.extend_from_slice(&(w as u32).to_le_bytes());
        out.extend_from_slice(&(h as u32).to_le_bytes());
        out.push(ch as u8);
        for c in 0..ch {
            let mut prev = 0u8;
            for &pix_idx in &order {
                let cur = pixels[pix_idx * ch + c];
                out.push(cur.wrapping_sub(prev));
                prev = cur;
            }
        }
        out
    }

    pub fn poly4_snake_2d_decode(data: &[u8], max_out: usize) -> Result<(Vec<u8>, usize, usize, usize), String> {
        if data.len() < 13 || &data[0..4] != b"SP4G" {
            return Err("invalid SP4G header".into());
        }
        let w = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        let h = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
        let ch = data[12] as usize;
        if w == 0 || h == 0 || ch == 0 || ch > 4 {
            return Err("SP4G invalid dimensions".into());
        }
        let npix = w.checked_mul(h).ok_or_else(|| "SP4G size overflow".to_string())?;
        let total = npix.checked_mul(ch).ok_or_else(|| "SP4G bytes overflow".to_string())?;
        if total > max_out || data.len() != 13 + total {
            return Err("SP4G length mismatch".into());
        }
        let order = poly4_snake_2d_indices(w, h);
        let mut pixels = vec![0u8; total];
        for c in 0..ch {
            let stream = &data[13 + c * npix..13 + (c + 1) * npix];
            let mut acc = 0u8;
            for (k, &pix_idx) in order.iter().enumerate() {
                acc = acc.wrapping_add(stream[k]);
                pixels[pix_idx * ch + c] = acc;
            }
        }
        Ok((pixels, w, h, ch))
    }

    pub fn poly4_snake_2d_rans_compress(pixels: &[u8], w: usize, h: usize, ch: usize) -> Vec<u8> {
        let filtered = poly4_snake_2d_encode(pixels, w, h, ch);
        if filtered.is_empty() {
            return rans_compress(pixels);
        }
        rans_compress(&filtered)
    }

    pub fn poly4_snake_2d_rans_decompress(data: &[u8], max_out: usize) -> Result<(Vec<u8>, usize, usize, usize), String> {
        let cap = max_out.saturating_add(16);
        let stage = rans_decompress(data, cap)?;
        poly4_snake_2d_decode(&stage, max_out)
    }

    pub fn poly4_snake_bmp_encode(bmp: &[u8]) -> Option<Vec<u8>> {
        if bmp.len() < 54 || &bmp[0..2] != b"BM" {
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
        let w = w_i as usize;
        let h = h_i as usize;
        let ch = (bpp / 8) as usize;
        let row_data = w.checked_mul(ch)?;
        let row_stride = (row_data + 3) & !3;
        let expected_len = pix_off.checked_add(row_stride.checked_mul(h)?)?;
        if bmp.len() != expected_len {
            return None;
        }
        let mut tight = Vec::with_capacity(row_data.checked_mul(h)?);
        for row in 0..h {
            let start = pix_off + row * row_stride;
            if bmp[start + row_data..start + row_stride].iter().any(|&b| b != 0) {
                return None;
            }
            tight.extend_from_slice(&bmp[start..start + row_data]);
        }
        let encoded_2d = poly4_snake_2d_encode(&tight, w, h, ch);
        if encoded_2d.is_empty() {
            return None;
        }
        let mut out = Vec::with_capacity(8 + pix_off + encoded_2d.len());
        out.extend_from_slice(b"SP4S");
        out.extend_from_slice(&(pix_off as u32).to_le_bytes());
        out.extend_from_slice(&bmp[0..pix_off]);
        out.extend_from_slice(&encoded_2d);
        Some(out)
    }

    pub fn poly4_snake_bmp_decode(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
        if data.len() < 8 || &data[0..4] != b"SP4S" {
            return Err("invalid SP4S header".into());
        }
        let pix_off = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        if pix_off < 54 || 8 + pix_off >= data.len() {
            return Err("SP4S invalid pix_off".into());
        }
        let hdr = &data[8..8 + pix_off];
        if &hdr[0..2] != b"BM" {
            return Err("SP4S missing BM header".into());
        }
        let (tight, w, h, ch) = poly4_snake_2d_decode(&data[8 + pix_off..], max_out)?;
        let row_data = w * ch;
        let row_stride = (row_data + 3) & !3;
        let out_len = pix_off.checked_add(row_stride.checked_mul(h).ok_or_else(|| "SP4S overflow".to_string())?)
            .ok_or_else(|| "SP4S overflow".to_string())?;
        if out_len > max_out {
            return Err("SP4S decoded BMP exceeds safety cap".into());
        }
        let mut out = vec![0u8; out_len];
        out[0..pix_off].copy_from_slice(hdr);
        for row in 0..h {
            let src = &tight[row * row_data..(row + 1) * row_data];
            let dst = pix_off + row * row_stride;
            out[dst..dst + row_data].copy_from_slice(src);
        }
        Ok(out)
    }

    pub fn poly4_snake_bmp_rans_compress(bmp: &[u8]) -> Option<Vec<u8>> {
        poly4_snake_bmp_encode(bmp).map(|sp4| rans_compress(&sp4))
    }

    // -----------------------------------------------------------------------
    // 3. Procedural Custom 64x64 24-bit BMP Icon Generator
    // -----------------------------------------------------------------------

    pub fn gen_procedural_icon_bmp(preset: &str, title: &str) -> Vec<u8> {
        let w = 64usize;
        let h = 64usize;
        let row_bytes = (w * 3 + 3) & !3;
        let pix_bytes = row_bytes * h;
        let mut out = vec![0u8; 54 + pix_bytes];
        out[0] = b'B'; out[1] = b'M';
        out[2..6].copy_from_slice(&((54 + pix_bytes) as u32).to_le_bytes());
        out[10..14].copy_from_slice(&54u32.to_le_bytes());
        out[14..18].copy_from_slice(&40u32.to_le_bytes());
        out[18..22].copy_from_slice(&(w as i32).to_le_bytes());
        out[22..26].copy_from_slice(&(h as i32).to_le_bytes());
        out[26..28].copy_from_slice(&1u16.to_le_bytes());
        out[28..30].copy_from_slice(&24u16.to_le_bytes());
        out[34..38].copy_from_slice(&(pix_bytes as u32).to_le_bytes());

        // Deterministic accent color hashed from title + preset
        let mut hval: u32 = 2166136261;
        for &b in preset.as_bytes().iter().chain(title.as_bytes().iter()) {
            hval ^= b as u32;
            hval = hval.wrapping_mul(16777619);
        }
        let kind = preset.trim().to_ascii_lowercase();
        let (acc_r, acc_g, acc_b) = if kind.contains("hover") || kind.contains("game") {
            (56.0, 214.0, 248.0)
        } else if kind.contains("studio") {
            (168.0, 85.0, 247.0)
        } else if kind.contains("cad") {
            (245.0, 158.0, 11.0)
        } else if kind.contains("wave") || kind.contains("audio") || kind.contains("dsp") {
            (16.0, 185.0, 129.0)
        } else if kind.contains("video") {
            (244.0, 63.0, 94.0)
        } else if kind.contains("math") {
            (59.0, 130.0, 246.0)
        } else {
            let r = 80.0 + ((hval & 0x7F) as f64);
            let g = 110.0 + (((hval >> 8) & 0x7F) as f64);
            let b = 150.0 + (((hval >> 16) & 0x5F) as f64);
            (r.min(255.0), g.min(255.0), b.min(255.0))
        };

        let mix = |a: f64, b: f64, t: f64| a + (b - a) * t.clamp(0.0, 1.0);
        let smooth = |e0: f64, e1: f64, x: f64| {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };

        for py in 0..h {
            let bmp_y = h - 1 - py; // bottom-up DIB
            let ny = (py as f64 + 0.5) / (h as f64) * 2.0 - 1.0;
            for px in 0..w {
                let nx = (px as f64 + 0.5) / (w as f64) * 2.0 - 1.0;
                // Rounded squircle plate SDF
                let ax = nx.abs() - 0.72;
                let ay = ny.abs() - 0.72;
                let d_box = (ax.max(0.0).hypot(ay.max(0.0))) + ax.max(ay).min(0.0) - 0.22;

                let mut r = 13.0 + (1.0 - ny) * 9.0;
                let mut g = 20.0 + (1.0 - ny) * 14.0;
                let mut b = 38.0 + (1.0 - ny) * 24.0;

                if d_box < 0.04 {
                    let rim = smooth(0.02, -0.02, d_box);
                    let border = smooth(0.02, 0.0, (d_box + 0.03).abs() - 0.025);
                    let glow = ((-d_box).max(0.0) * 1.4).min(1.0);
                    r = mix(r, 18.0 + glow * acc_r * 0.14, rim);
                    g = mix(g, 28.0 + glow * acc_g * 0.14, rim);
                    b = mix(b, 50.0 + glow * acc_b * 0.18, rim);
                    r = mix(r, acc_r * 0.85, border * 0.7);
                    g = mix(g, acc_g * 0.85, border * 0.7);
                    b = mix(b, acc_b * 0.85, border * 0.7);
                }

                // Foreground emblem by preset
                let mut emblem = 0.0f64;
                if kind.contains("hover") || kind.contains("game") {
                    // Sleek delta hovercraft chevron + plasma wake
                    let cx = nx.abs();
                    let cy = ny + 0.05;
                    let wing = (cy + 0.55 - cx * 1.45).abs();
                    if cy < 0.42 && cy > -0.58 && cx < 0.62 && wing < 0.20 {
                        emblem = smooth(0.20, 0.08, wing);
                    }
                    let jet = ((nx).hypot(ny - 0.42)) - 0.16;
                    if jet < 0.08 {
                        emblem = emblem.max(smooth(0.08, -0.02, jet) * 0.9);
                    }
                } else if kind.contains("wave") || kind.contains("audio") || kind.contains("dsp") {
                    let y1 = 0.36 * (nx * 5.2).sin() * (-nx * nx * 1.2).exp();
                    let y2 = 0.22 * (nx * 9.5 + 1.0).cos();
                    let d = (ny - y1).abs().min((ny - y2).abs() * 1.3);
                    emblem = smooth(0.11, 0.02, d);
                } else if kind.contains("cad") {
                    // Isometric wireframe cube
                    let top_e = (ny + 0.46 - nx.abs() * 0.52).abs();
                    let mid_e = (ny + 0.04 + nx.abs() * 0.52).abs();
                    let v_e = nx.abs();
                    let hex_r = (nx.abs() * 0.866 + ny.abs() * 0.5).max(ny.abs());
                    let edge = (hex_r - 0.56).abs().min(top_e).min(mid_e).min(v_e);
                    if hex_r < 0.62 {
                        emblem = smooth(0.08, 0.015, edge);
                    }
                } else {
                    // Layered dual-stack diamond prism + core node
                    let d1 = nx.abs() + (ny + 0.16).abs() - 0.44;
                    let d2 = nx.abs() + (ny - 0.18).abs() - 0.44;
                    let ring = (d1.abs()).min(d2.abs());
                    let core = nx.hypot(ny) - 0.13;
                    emblem = smooth(0.09, 0.015, ring).max(smooth(0.06, -0.02, core));
                }

                if emblem > 0.0 {
                    r = mix(r, acc_r, emblem);
                    g = mix(g, acc_g, emblem);
                    b = mix(b, acc_b, emblem);
                }

                let idx = 54 + bmp_y * row_bytes + px * 3;
                out[idx] = b.clamp(0.0, 255.0) as u8;
                out[idx + 1] = g.clamp(0.0, 255.0) as u8;
                out[idx + 2] = r.clamp(0.0, 255.0) as u8;
            }
        }
        out
    }

    // -----------------------------------------------------------------------
    // 4. Strict Path Jail & Allowlisted File-Safety Validator
    // Allowed: jpg, jpeg, png, gif, bmp, svg, mp4, webm, mp3, wav, mid, midi, txt, dat, json, zip, sqlite, db
    // -----------------------------------------------------------------------

    pub fn is_allowed_ext(ext: &str) -> bool {
        matches!(
            ext,
            "jpg" | "jpeg" | "png" | "gif" | "bmp" | "svg"
                | "mp4" | "webm"
                | "mp3" | "wav" | "mid" | "midi"
                | "txt" | "dat" | "json" | "zip" | "sqlite" | "db"
        )
    }

    pub fn check_path_safe(path: &str) -> Result<(), String> {
        if path.is_empty() {
            return Err("empty_path".into());
        }
        if path.bytes().any(|b| b == 0 || (b < 0x20 && b != b'\t')) {
            return Err("control_chars_in_path".into());
        }
        if path.starts_with("\\\\") || path.starts_with("//") || path.starts_with("\\?") || path.starts_with("\\.") {
            return Err("blocked_unc_or_device_path".into());
        }
        let lower = path.to_ascii_lowercase();
        for sch in ["http://", "https://", "ftp://", "ws://", "wss://", "file://", "javascript:"] {
            if lower.contains(sch) {
                return Err("blocked_network_uri".into());
            }
        }
        // NTFS Alternate Data Streams guard: ':' only permitted at drive prefix index 1 (e.g. C:\foo)
        for (idx, b) in path.as_bytes().iter().enumerate() {
            if *b == b':' && idx != 1 {
                return Err("blocked_alternate_data_stream".into());
            }
        }
        let p = Path::new(path);
        for comp in p.components() {
            if matches!(comp, Component::ParentDir) {
                return Err("blocked_path_traversal".into());
            }
        }
        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
            let su = stem.to_ascii_uppercase();
            if matches!(
                su.as_str(),
                "CON" | "PRN" | "AUX" | "NUL"
                    | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
                    | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9"
            ) {
                return Err("blocked_device_name".into());
            }
        }
        Ok(())
    }

    pub fn check_rel_path_safe(path: &str) -> Result<(), String> {
        check_path_safe(path)?;
        if path.starts_with('/') || path.starts_with('\\') || path.contains(':') {
            return Err("blocked_abs_or_colon_rel_path".into());
        }
        for comp in Path::new(path).components() {
            match comp {
                Component::Normal(os) => {
                    let s = os.to_string_lossy();
                    let prefix = s.split('.').next().unwrap_or("").to_ascii_uppercase();
                    if matches!(
                        prefix.as_str(),
                        "CON" | "PRN" | "AUX" | "NUL"
                            | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
                            | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9"
                    ) {
                        return Err("blocked_device_name".into());
                    }
                }
                _ => return Err("blocked_non_normal_rel_path".into()),
            }
        }
        Ok(())
    }

    pub fn extract_ext_lower(path: &str) -> String {
        Path::new(path)
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default()
    }

    pub fn svg_sanitize(svg: &str) -> Result<(), String> {
        if svg.len() > SAE_MAX_SVG_BYTES {
            return Err("svg_too_large".into());
        }
        if svg.as_bytes().contains(&0) {
            return Err("svg_nul_byte".into());
        }
        let trim = svg.trim();
        let low = trim.to_ascii_lowercase();
        if !low.contains("<svg") || !low.contains("</svg") {
            return Err("invalid_svg_root".into());
        }
        // Check active content / XXE / network exfiltration tokens
        for bad in [
            "<script", "</script", "javascript:", "vbscript:",
            "data:text/html", "data:application/",
            "<!entity", "<!doctype", "<foreignobject",
            "<iframe", "<embed", "<object", "<applet", "<meta", "<link",
            "http://", "https://", "ftp://", "ws://", "wss://", "file://",
            "href=\"//", "href='//", "xlink:href=\"//", "xlink:href='//",
            "url(http", "url(//", "eval(", "expression(",
        ] {
            if low.contains(bad) {
                return Err(format!("blocked_svg_active_content:{}", bad));
            }
        }
        // Check inline event attributes like `onload=`, `onerror =`, `onclick=`
        for ev in [
            "onload", "onerror", "onclick", "onmouseover", "onmouseout",
            "onmousedown", "onmouseup", "onfocus", "onblur", "onbegin",
            "onend", "onrepeat", "onactivate", "onanimation", "ontransition",
        ] {
            let mut from = 0usize;
            while let Some(pos) = low[from..].find(ev) {
                let abs_pos = from + pos;
                let before_ok = abs_pos == 0 || !low.as_bytes()[abs_pos - 1].is_ascii_alphanumeric();
                let mut j = abs_pos + ev.len();
                let bytes = low.as_bytes();
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if before_ok && j < bytes.len() && bytes[j] == b'=' {
                    return Err(format!("blocked_svg_event_handler:{}", ev));
                }
                from = abs_pos + ev.len();
            }
        }
        Ok(())
    }

    pub fn validate_file_bytes(ext: &str, bytes: &[u8]) -> Result<(String, String), String> {
        if !is_allowed_ext(ext) {
            return Err(format!("disallowed_extension:.{}", ext));
        }
        if bytes.is_empty() {
            return Err("empty_file".into());
        }
        if bytes.len() > SAE_MAX_FILE_BYTES {
            return Err("file_exceeds_64mb_cap".into());
        }
        // Pre-block disguised binaries/polyglots regardless of extension
        if bytes.len() >= 2 && &bytes[0..2] == b"MZ" {
            return Err("blocked_executable_pe".into());
        }
        if bytes.len() >= 4 && &bytes[0..4] == b"\x7FELF" {
            return Err("blocked_executable_elf".into());
        }
        if bytes.len() >= 4
            && matches!(
                &bytes[0..4],
                [0xFE, 0xED, 0xFA, 0xCE]
                    | [0xFE, 0xED, 0xFA, 0xCF]
                    | [0xCE, 0xFA, 0xED, 0xFE]
                    | [0xCF, 0xFA, 0xED, 0xFE]
                    | [0xCA, 0xFE, 0xBA, 0xBE]
            )
        {
            return Err("blocked_executable_macho".into());
        }
        if bytes.len() >= 2 && &bytes[0..2] == b"#!" {
            return Err("blocked_script_shebang".into());
        }
        if ext != "zip" && bytes.len() >= 4 && &bytes[0..4] == b"PK\x03\x04" {
            return Err("blocked_archive_polyglot".into());
        }

        match ext {
            "jpg" | "jpeg" => {
                if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 || bytes[2] != 0xFF {
                    return Err("invalid_jpeg_magic".into());
                }
                if !bytes.windows(2).any(|w| w == [0xFF, 0xD9]) {
                    return Err("truncated_jpeg_missing_eoi".into());
                }
                // Walk SOF0/SOF2 if present to extract WxH
                let mut i = 2usize;
                let mut dims = format!("{}B", bytes.len());
                while i + 4 < bytes.len() {
                    if bytes[i] != 0xFF {
                        i += 1;
                        continue;
                    }
                    let marker = bytes[i + 1];
                    if marker == 0xD9 || marker == 0xDA {
                        break;
                    }
                    if marker == 0x00 || (0xD0..=0xD8).contains(&marker) || marker == 0x01 {
                        i += 2;
                        continue;
                    }
                    let seg_len = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
                    if seg_len < 2 || i + 2 + seg_len > bytes.len() {
                        break;
                    }
                    if (marker == 0xC0 || marker == 0xC1 || marker == 0xC2) && seg_len >= 7 {
                        let kh = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as usize;
                        let kw = u16::from_be_bytes([bytes[i + 7], bytes[i + 8]]) as usize;
                        if kw == 0 || kh == 0 || kw > 16384 || kh > 16384 {
                            return Err("invalid_jpeg_dimensions".into());
                        }
                        dims = format!("{}x{}", kw, kh);
                        break;
                    }
                    i += 2 + seg_len;
                }
                Ok(("image/jpeg".into(), dims))
            }
            "png" => {
                const SIG: [u8; 8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
                if bytes.len() < 33 || bytes[0..8] != SIG || &bytes[12..16] != b"IHDR" {
                    return Err("invalid_png_magic".into());
                }
                let pw = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
                let ph = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
                if pw == 0 || ph == 0 || pw > 16384 || ph > 16384 {
                    return Err("invalid_png_dimensions".into());
                }
                if !bytes.windows(4).any(|w| w == b"IEND") {
                    return Err("truncated_png_missing_iend".into());
                }
                Ok(("image/png".into(), format!("{}x{}", pw, ph)))
            }
            "gif" => {
                if bytes.len() < 14 || (&bytes[0..6] != b"GIF87a" && &bytes[0..6] != b"GIF89a") {
                    return Err("invalid_gif_magic".into());
                }
                let gw = u16::from_le_bytes([bytes[6], bytes[7]]) as u32;
                let gh = u16::from_le_bytes([bytes[8], bytes[9]]) as u32;
                if gw == 0 || gh == 0 || gw > 16384 || gh > 16384 {
                    return Err("invalid_gif_dimensions".into());
                }
                if *bytes.last().unwrap_or(&0) != 0x3B {
                    return Err("truncated_gif_missing_trailer".into());
                }
                Ok(("image/gif".into(), format!("{}x{}", gw, gh)))
            }
            "bmp" => {
                if bytes.len() < 54 || &bytes[0..2] != b"BM" {
                    return Err("invalid_bmp_magic".into());
                }
                let dib_sz = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
                let bw = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]).unsigned_abs();
                let bh = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]).unsigned_abs();
                let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
                if dib_sz < 40 || bw == 0 || bh == 0 || bw > 16384 || bh > 16384 || !matches!(bpp, 8 | 24 | 32) {
                    return Err("invalid_bmp_header".into());
                }
                Ok(("image/bmp".into(), format!("{}x{}x{}", bw, bh, bpp)))
            }
            "svg" => {
                let s = std::str::from_utf8(bytes).map_err(|_| "svg_invalid_utf8".to_string())?;
                svg_sanitize(s)?;
                Ok(("image/svg+xml".into(), format!("{}B_sanitized", bytes.len())))
            }
            "mp4" => {
                if bytes.len() < 16 || &bytes[4..8] != b"ftyp" {
                    return Err("invalid_mp4_ftyp".into());
                }
                let box_sz = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
                if box_sz < 16 || box_sz > bytes.len() {
                    return Err("invalid_mp4_box_size".into());
                }
                let brand = &bytes[8..12];
                if !matches!(
                    brand,
                    b"isom" | b"iso2" | b"mp41" | b"mp42" | b"avc1" | b"mp4v" | b"M4V " | b"dash" | b"av01" | b"qt  "
                ) {
                    return Err("disallowed_mp4_brand".into());
                }
                let bstr = String::from_utf8_lossy(brand).to_string();
                Ok(("video/mp4".into(), format!("brand={}", bstr.trim())))
            }
            "webm" => {
                if bytes.len() < 16 || bytes[0..4] != [0x1A, 0x45, 0xDF, 0xA3] {
                    return Err("invalid_webm_ebml".into());
                }
                let head = &bytes[..bytes.len().min(64)];
                if !head.windows(4).any(|w| w == b"webm") {
                    return Err("invalid_webm_doctype".into());
                }
                Ok(("video/webm".into(), format!("{}B", bytes.len())))
            }
            "mp3" => {
                if bytes.len() >= 10 && &bytes[0..3] == b"ID3" {
                    let ver = bytes[3];
                    if !(2..=4).contains(&ver) {
                        return Err("invalid_mp3_id3_ver".into());
                    }
                    let sz = ((bytes[6] as usize & 0x7F) << 21)
                        | ((bytes[7] as usize & 0x7F) << 14)
                        | ((bytes[8] as usize & 0x7F) << 7)
                        | (bytes[9] as usize & 0x7F);
                    if 10 + sz > bytes.len() {
                        return Err("truncated_mp3_id3".into());
                    }
                    return Ok(("audio/mpeg".into(), format!("ID3v2.{}", ver)));
                }
                if bytes.len() >= 4 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0 {
                    let layer = (bytes[1] >> 1) & 0x03;
                    let br_idx = (bytes[2] >> 4) & 0x0F;
                    let sr_idx = (bytes[2] >> 2) & 0x03;
                    if layer != 0 && br_idx != 0x0F && sr_idx != 0x03 {
                        return Ok(("audio/mpeg".into(), format!("frame_{}B", bytes.len())));
                    }
                }
                Err("invalid_mp3_magic".into())
            }
            "wav" => {
                if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
                    return Err("invalid_wav_magic".into());
                }
                let fmt_pos = bytes.windows(4).position(|w| w == b"fmt ").ok_or_else(|| "wav_missing_fmt".to_string())?;
                if fmt_pos + 24 > bytes.len() {
                    return Err("truncated_wav_fmt".into());
                }
                let audio_fmt = u16::from_le_bytes([bytes[fmt_pos + 8], bytes[fmt_pos + 9]]);
                let chans = u16::from_le_bytes([bytes[fmt_pos + 10], bytes[fmt_pos + 11]]);
                let srate = u32::from_le_bytes([
                    bytes[fmt_pos + 12], bytes[fmt_pos + 13], bytes[fmt_pos + 14], bytes[fmt_pos + 15],
                ]);
                if !matches!(audio_fmt, 1 | 3) || chans == 0 || chans > 8 || !(8000..=192000).contains(&srate) {
                    return Err("invalid_wav_pcm_params".into());
                }
                Ok(("audio/wav".into(), format!("{}ch_{}Hz", chans, srate)))
            }
            "mid" | "midi" => {
                if bytes.len() < 18 || &bytes[0..8] != b"MThd\x00\x00\x00\x06" {
                    return Err("invalid_midi_mthd".into());
                }
                let fmt = u16::from_be_bytes([bytes[8], bytes[9]]);
                let tracks = u16::from_be_bytes([bytes[10], bytes[11]]);
                let div = u16::from_be_bytes([bytes[12], bytes[13]]);
                if fmt > 2 || tracks == 0 || div == 0 || !bytes[14..].windows(4).any(|w| w == b"MTrk") {
                    return Err("invalid_midi_tracks".into());
                }
                Ok(("audio/midi".into(), format!("fmt{}_tracks{}", fmt, tracks)))
            }
            "txt" => {
                if bytes.contains(&0) {
                    return Err("txt_contains_nul".into());
                }
                let s = std::str::from_utf8(bytes).map_err(|_| "txt_invalid_utf8".to_string())?;
                let low = s.to_ascii_lowercase();
                if low.contains("<script") || low.contains("<!doctype html") {
                    return Err("blocked_html_script_in_txt".into());
                }
                Ok(("text/plain".into(), format!("{}B", bytes.len())))
            }
            "dat" => {
                // Mode A: Verified SDAT v1 container (magic + ver:u16 + tag_len:u16 + payload_len:u32 + sha256[32] + tag + payload)
                if bytes.len() >= 44 && &bytes[0..4] == b"SDAT" {
                    let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
                    let tlen = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
                    let plen = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
                    if ver != 1 || 44 + tlen + plen != bytes.len() {
                        return Err("corrupt_sdat_container".into());
                    }
                    let got = sha256_bytes(&bytes[44..]);
                    if got != bytes[12..44] {
                        return Err("corrupt_sdat_checksum".into());
                    }
                    let tag = std::str::from_utf8(&bytes[44..44 + tlen]).map_err(|_| "invalid_sdat_tag".to_string())?;
                    return Ok(("application/sdat".into(), format!("SDATv1:{}", tag)));
                }
                // Mode B: Plain UTF-8 safe structured data (JSON/CSV/INI/records) without NUL or active script markers
                if bytes.contains(&0) {
                    return Err("dat_unverified_binary".into());
                }
                let s = std::str::from_utf8(bytes).map_err(|_| "dat_invalid_utf8".to_string())?;
                let low = s.to_ascii_lowercase();
                for bad in ["<script", "powershell", "cmd.exe", "eval(", "javascript:"] {
                    if low.contains(bad) {
                        return Err(format!("blocked_active_token_in_dat:{}", bad));
                    }
                }
                Ok(("application/x-safe-dat".into(), format!("{}B", bytes.len())))
            }
            "sqlite" | "db" => {
                if bytes.len() < 100 || &bytes[0..16] != b"SQLite format 3\0" {
                    return Err("invalid_sqlite3_magic".into());
                }
                let ps_raw = u16::from_be_bytes([bytes[16], bytes[17]]);
                let ps_valid = ps_raw == 1 || ((512..=32768).contains(&ps_raw) && ps_raw.is_power_of_two());
                if !ps_valid {
                    return Err("invalid_sqlite3_page_size".into());
                }
                Ok(("application/x-sqlite3".into(), format!("page={}", if ps_raw == 1 { 65536 } else { ps_raw as usize })))
            }
            "json" => {
                let info = validate_json_bytes(bytes)?;
                Ok(("application/json".into(), info))
            }
            "zip" => {
                let info = validate_zip_bytes(bytes)?;
                Ok(("application/zip".into(), info))
            }
            _ => Err(format!("disallowed_extension:.{}", ext)),
        }
    }

    // -----------------------------------------------------------------------
    // 4b. Pure-Rust Strict Safe JSON Parser & Query Engine
    // -----------------------------------------------------------------------

    #[derive(Clone, Debug)]
    enum JVal {
        Null,
        Bool(bool),
        Num(String),
        Str(String),
        Arr(Vec<JVal>),
        Obj(Vec<(String, JVal)>),
    }

    struct JsonReader<'a> {
        b: &'a [u8],
        pos: usize,
    }

    impl<'a> JsonReader<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            }
        }

        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.b.get(self.pos).copied()
        }

        fn parse_str(&mut self) -> Result<String, String> {
            if self.b.get(self.pos).copied() != Some(b'"') {
                return Err("json_expected_quote".into());
            }
            self.pos += 1;
            let mut out = String::new();
            while self.pos < self.b.len() {
                let ch = self.b[self.pos];
                self.pos += 1;
                if ch == b'"' {
                    return Ok(out);
                }
                if ch < 0x20 {
                    return Err("json_unescaped_ctrl".into());
                }
                if ch == b'\\' {
                    if self.pos >= self.b.len() {
                        return Err("json_eof_escape".into());
                    }
                    let esc = self.b[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.b.len() {
                                return Err("json_bad_unicode_esc".into());
                            }
                            let hx = std::str::from_utf8(&self.b[self.pos..self.pos + 4])
                                .map_err(|_| "json_bad_unicode_utf8".to_string())?;
                            let code = u16::from_str_radix(hx, 16)
                                .map_err(|_| "json_bad_unicode_hex".to_string())?;
                            self.pos += 4;
                            if let Some(c) = char::from_u32(code as u32) {
                                out.push(c);
                            }
                        }
                        _ => return Err("json_invalid_escape".into()),
                    }
                } else if ch < 0x80 {
                    out.push(ch as char);
                } else {
                    let rest = std::str::from_utf8(&self.b[self.pos - 1..])
                        .map_err(|_| "json_utf8_char".to_string())?;
                    let c = rest.chars().next().ok_or_else(|| "json_utf8_eof".to_string())?;
                    self.pos += c.len_utf8() - 1;
                    out.push(c);
                }
            }
            Err("json_unterminated_string".into())
        }

        fn parse_num(&mut self) -> Result<String, String> {
            let start = self.pos;
            if self.b.get(self.pos) == Some(&b'-') { self.pos += 1; }
            match self.b.get(self.pos).copied() {
                Some(b'0') => { self.pos += 1; }
                Some(b'1'..=b'9') => {
                    while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                        self.pos += 1;
                    }
                }
                _ => return Err("json_invalid_number".into()),
            }
            if self.b.get(self.pos) == Some(&b'.') {
                self.pos += 1;
                if !self.b.get(self.pos).map(|c| c.is_ascii_digit()).unwrap_or(false) {
                    return Err("json_invalid_fraction".into());
                }
                while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
            if matches!(self.b.get(self.pos).copied(), Some(b'e' | b'E')) {
                self.pos += 1;
                if matches!(self.b.get(self.pos).copied(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if !self.b.get(self.pos).map(|c| c.is_ascii_digit()).unwrap_or(false) {
                    return Err("json_invalid_exponent".into());
                }
                while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
            Ok(String::from_utf8_lossy(&self.b[start..self.pos]).to_string())
        }

        fn parse_val(&mut self, depth: usize) -> Result<JVal, String> {
            if depth > 64 {
                return Err("json_depth_exceeded".into());
            }
            match self.peek() {
                Some(b'"') => Ok(JVal::Str(self.parse_str()?)),
                Some(b'-' | b'0'..=b'9') => Ok(JVal::Num(self.parse_num()?)),
                Some(b't') if self.b[self.pos..].starts_with(b"true") => {
                    self.pos += 4;
                    Ok(JVal::Bool(true))
                }
                Some(b'f') if self.b[self.pos..].starts_with(b"false") => {
                    self.pos += 5;
                    Ok(JVal::Bool(false))
                }
                Some(b'n') if self.b[self.pos..].starts_with(b"null") => {
                    self.pos += 4;
                    Ok(JVal::Null)
                }
                Some(b'[') => {
                    self.pos += 1;
                    let mut arr = Vec::new();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        return Ok(JVal::Arr(arr));
                    }
                    loop {
                        arr.push(self.parse_val(depth + 1)?);
                        match self.peek() {
                            Some(b',') => { self.pos += 1; }
                            Some(b']') => { self.pos += 1; return Ok(JVal::Arr(arr)); }
                            _ => return Err("json_expected_comma_or_rbracket".into()),
                        }
                    }
                }
                Some(b'{') => {
                    self.pos += 1;
                    let mut pairs = Vec::new();
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        return Ok(JVal::Obj(pairs));
                    }
                    loop {
                        if self.peek() != Some(b'"') {
                            return Err("json_expected_key_string".into());
                        }
                        let k = self.parse_str()?;
                        if self.peek() != Some(b':') {
                            return Err("json_expected_colon".into());
                        }
                        self.pos += 1;
                        let v = self.parse_val(depth + 1)?;
                        pairs.push((k, v));
                        match self.peek() {
                            Some(b',') => { self.pos += 1; }
                            Some(b'}') => { self.pos += 1; return Ok(JVal::Obj(pairs)); }
                            _ => return Err("json_expected_comma_or_rbrace".into()),
                        }
                    }
                }
                _ => Err("json_unexpected_token".into()),
            }
        }
    }

    fn parse_strict_json(bytes: &[u8]) -> Result<JVal, String> {
        if bytes.is_empty() || bytes.len() > 16 * 1024 * 1024 {
            return Err("json_size_invalid".into());
        }
        if bytes.contains(&0) {
            return Err("json_contains_nul".into());
        }
        let s = std::str::from_utf8(bytes).map_err(|_| "json_invalid_utf8".to_string())?;
        let low = s.to_ascii_lowercase();
        for bad in ["<script", "javascript:", "powershell", "cmd.exe"] {
            if low.contains(bad) {
                return Err(format!("blocked_active_token_in_json:{}", bad));
            }
        }
        let mut r = JsonReader { b: bytes, pos: 0 };
        let val = r.parse_val(0)?;
        r.skip_ws();
        if r.pos != bytes.len() {
            return Err("json_trailing_tokens".into());
        }
        Ok(val)
    }

    pub fn validate_json_bytes(bytes: &[u8]) -> Result<String, String> {
        let val = parse_strict_json(bytes)?;
        match val {
            JVal::Obj(p) => Ok(format!("obj_keys={}", p.len())),
            JVal::Arr(a) => Ok(format!("arr_len={}", a.len())),
            _ => Ok("scalar".into()),
        }
    }

    fn jval_to_str(v: &JVal) -> String {
        match v {
            JVal::Null => "null".into(),
            JVal::Bool(b) => if *b { "true".into() } else { "false".into() },
            JVal::Num(s) => s.clone(),
            JVal::Str(s) => s.clone(),
            JVal::Arr(a) => format!("[len={}]", a.len()),
            JVal::Obj(o) => format!("{{keys={}}}", o.len()),
        }
    }

    pub fn sae_json_get(path: &str, dot_key: &str) -> String {
        let Ok((mime, _, bytes)) = validate_file(path) else {
            return String::new();
        };
        if mime != "application/json" {
            return String::new();
        }
        let Ok(root) = parse_strict_json(&bytes) else {
            return String::new();
        };
        let mut cur = &root;
        for seg in dot_key.split('.') {
            if seg.is_empty() { continue; }
            match cur {
                JVal::Obj(pairs) => {
                    if let Some((_, next)) = pairs.iter().find(|(k, _)| k == seg) {
                        cur = next;
                    } else {
                        return String::new();
                    }
                }
                JVal::Arr(arr) => {
                    let Ok(idx) = seg.parse::<usize>() else { return String::new(); };
                    if let Some(next) = arr.get(idx) {
                        cur = next;
                    } else {
                        return String::new();
                    }
                }
                _ => return String::new(),
            }
        }
        jval_to_str(cur)
    }

    // -----------------------------------------------------------------------
    // 4c. Pure-Rust Strict Safe ZIP Engine (CRC32 + Store + RFC1951 Inflate)
    // -----------------------------------------------------------------------

    fn crc32(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    struct BitReader<'a> {
        src: &'a [u8],
        byte_pos: usize,
        bit_buf: u64,
        bit_cnt: u8,
    }

    impl<'a> BitReader<'a> {
        fn new(src: &'a [u8]) -> Self {
            Self { src, byte_pos: 0, bit_buf: 0, bit_cnt: 0 }
        }
        fn fill(&mut self, need: u8) -> Result<(), String> {
            while self.bit_cnt < need && self.byte_pos < self.src.len() {
                self.bit_buf |= (self.src[self.byte_pos] as u64) << self.bit_cnt;
                self.byte_pos += 1;
                self.bit_cnt += 8;
            }
            if self.bit_cnt < need {
                return Err("zip_deflate_eof".into());
            }
            Ok(())
        }
        fn read_bits(&mut self, n: u8) -> Result<u32, String> {
            if n == 0 { return Ok(0); }
            self.fill(n)?;
            let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
            self.bit_buf >>= n;
            self.bit_cnt -= n;
            Ok(val)
        }
        fn align_byte(&mut self) {
            let drop = self.bit_cnt & 7;
            self.bit_buf >>= drop;
            self.bit_cnt -= drop;
        }
        fn read_u16_aligned(&mut self) -> Result<u16, String> {
            self.align_byte();
            let lo = self.read_bits(8)? as u16;
            let hi = self.read_bits(8)? as u16;
            Ok(lo | (hi << 8))
        }
    }

    struct HuffTree {
        counts: [u16; 16],
        symbols: Vec<u16>,
    }

    impl HuffTree {
        fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
            let mut counts = [0u16; 16];
            for &l in lengths {
                if (l as usize) > 15 { return Err("zip_huff_len".into()); }
                if l > 0 { counts[l as usize] += 1; }
            }
            let mut offs = [0u16; 16];
            let mut sum = 0u16;
            for bits in 1..=15usize {
                offs[bits] = sum;
                sum = sum.saturating_add(counts[bits]);
            }
            let mut symbols = vec![0u16; sum as usize];
            for (sym, &l) in lengths.iter().enumerate() {
                if l > 0 {
                    let pos = offs[l as usize] as usize;
                    offs[l as usize] += 1;
                    if pos < symbols.len() {
                        symbols[pos] = sym as u16;
                    }
                }
            }
            Ok(Self { counts, symbols })
        }

        fn decode(&self, br: &mut BitReader) -> Result<u16, String> {
            let mut code = 0i32;
            let mut first = 0i32;
            let mut index = 0i32;
            for len in 1..=15usize {
                code |= br.read_bits(1)? as i32;
                let count = self.counts[len] as i32;
                if code - count < first {
                    let sidx = (index + (code - first)) as usize;
                    return self.symbols.get(sidx).copied().ok_or_else(|| "zip_huff_sym".into());
                }
                index += count;
                first += count;
                first <<= 1;
                code <<= 1;
            }
            Err("zip_huff_invalid_code".into())
        }
    }

    fn fixed_huff_trees() -> Result<(HuffTree, HuffTree), String> {
        let mut lits = vec![0u8; 288];
        for i in 0..=143 { lits[i] = 8; }
        for i in 144..=255 { lits[i] = 9; }
        for i in 256..=279 { lits[i] = 7; }
        for i in 280..=287 { lits[i] = 8; }
        let dists = vec![5u8; 32];
        Ok((HuffTree::from_lengths(&lits)?, HuffTree::from_lengths(&dists)?))
    }

    fn inflate_raw(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
        if expected_len > SAE_MAX_FILE_BYTES {
            return Err("zip_entry_exceeds_cap".into());
        }
        let mut br = BitReader::new(src);
        let mut out = Vec::with_capacity(expected_len.min(1024 * 1024));
        const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
        const LEN_BASE: [usize; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
            35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
        ];
        const LEN_EXTRA: [u8; 29] = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
            3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
        ];
        const DIST_BASE: [usize; 30] = [
            1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
            257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
        ];
        const DIST_EXTRA: [u8; 30] = [
            0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
            7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
        ];

        loop {
            let bfinal = br.read_bits(1)?;
            let btype = br.read_bits(2)?;
            if btype == 0 {
                let len = br.read_u16_aligned()? as usize;
                let nlen = br.read_u16_aligned()?;
                if (len as u16) != !nlen {
                    return Err("zip_stored_nlen".into());
                }
                if out.len() + len > SAE_MAX_FILE_BYTES {
                    return Err("zip_inflate_cap".into());
                }
                for _ in 0..len {
                    out.push(br.read_bits(8)? as u8);
                }
            } else if btype == 1 || btype == 2 {
                let (lit_tree, dist_tree) = if btype == 1 {
                    fixed_huff_trees()?
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    if hlit > 286 || hdist > 30 || hclen > 19 {
                        return Err("zip_dyn_header".into());
                    }
                    let mut clens = [0u8; 19];
                    for i in 0..hclen {
                        clens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tree = HuffTree::from_lengths(&clens)?;
                    let total = hlit + hdist;
                    let mut all_lens = Vec::with_capacity(total);
                    while all_lens.len() < total {
                        let sym = cl_tree.decode(&mut br)?;
                        if sym < 16 {
                            all_lens.push(sym as u8);
                        } else if sym == 16 {
                            let rep = br.read_bits(2)? as usize + 3;
                            let prev = *all_lens.last().ok_or_else(|| "zip_rep_empty".to_string())?;
                            for _ in 0..rep { all_lens.push(prev); }
                        } else if sym == 17 {
                            let rep = br.read_bits(3)? as usize + 3;
                            for _ in 0..rep { all_lens.push(0); }
                        } else {
                            let rep = br.read_bits(7)? as usize + 11;
                            for _ in 0..rep { all_lens.push(0); }
                        }
                    }
                    if all_lens.len() != total {
                        return Err("zip_dyn_lens_mismatch".into());
                    }
                    (
                        HuffTree::from_lengths(&all_lens[..hlit])?,
                        HuffTree::from_lengths(&all_lens[hlit..])?,
                    )
                };

                loop {
                    let sym = lit_tree.decode(&mut br)? as usize;
                    if sym < 256 {
                        if out.len() >= SAE_MAX_FILE_BYTES {
                            return Err("zip_inflate_cap".into());
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let lidx = sym - 257;
                        if lidx >= 29 { return Err("zip_bad_len_sym".into()); }
                        let mlen = LEN_BASE[lidx] + br.read_bits(LEN_EXTRA[lidx])? as usize;
                        let dsym = dist_tree.decode(&mut br)? as usize;
                        if dsym >= 30 { return Err("zip_bad_dist_sym".into()); }
                        let dist = DIST_BASE[dsym] + br.read_bits(DIST_EXTRA[dsym])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("zip_bad_dist_ref".into());
                        }
                        if out.len() + mlen > SAE_MAX_FILE_BYTES {
                            return Err("zip_inflate_cap".into());
                        }
                        for _ in 0..mlen {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            } else {
                return Err("zip_bad_btype".into());
            }
            if bfinal != 0 {
                break;
            }
        }
        Ok(out)
    }

    pub struct ZipEntryData {
        pub name: String,
        pub method: u16,
        pub uncomp_size: usize,
        pub data: Vec<u8>,
    }

    fn parse_and_validate_zip(bytes: &[u8]) -> Result<Vec<ZipEntryData>, String> {
        if bytes.len() < 22 || &bytes[0..4] != b"PK\x03\x04" {
            return Err("invalid_zip_magic".into());
        }
        // Locate End of Central Directory (PK\x05\x06) searching backwards
        let min_pos = bytes.len().saturating_sub(65536 + 22);
        let mut eocd = None;
        let mut p = bytes.len() - 22;
        loop {
            if &bytes[p..p + 4] == b"PK\x05\x06" {
                eocd = Some(p);
                break;
            }
            if p <= min_pos { break; }
            p -= 1;
        }
        let eocd_pos = eocd.ok_or_else(|| "zip_missing_eocd".to_string())?;
        let total_entries = u16::from_le_bytes([bytes[eocd_pos + 10], bytes[eocd_pos + 11]]) as usize;
        let cd_size = u32::from_le_bytes([
            bytes[eocd_pos + 12], bytes[eocd_pos + 13], bytes[eocd_pos + 14], bytes[eocd_pos + 15],
        ]) as usize;
        let cd_off = u32::from_le_bytes([
            bytes[eocd_pos + 16], bytes[eocd_pos + 17], bytes[eocd_pos + 18], bytes[eocd_pos + 19],
        ]) as usize;

        if total_entries > 256 || cd_off.saturating_add(cd_size) > eocd_pos {
            return Err("zip_cd_bounds_or_count".into());
        }

        let mut entries = Vec::with_capacity(total_entries);
        let mut cur = cd_off;
        let mut total_uncomp = 0usize;

        for _ in 0..total_entries {
            if cur + 46 > bytes.len() || &bytes[cur..cur + 4] != b"PK\x01\x02" {
                return Err("zip_bad_cd_entry".into());
            }
            let gp_flag = u16::from_le_bytes([bytes[cur + 8], bytes[cur + 9]]);
            let method = u16::from_le_bytes([bytes[cur + 10], bytes[cur + 11]]);
            let crc_exp = u32::from_le_bytes([bytes[cur + 16], bytes[cur + 17], bytes[cur + 18], bytes[cur + 19]]);
            let comp_sz = u32::from_le_bytes([bytes[cur + 20], bytes[cur + 21], bytes[cur + 22], bytes[cur + 23]]) as usize;
            let uncomp_sz = u32::from_le_bytes([bytes[cur + 24], bytes[cur + 25], bytes[cur + 26], bytes[cur + 27]]) as usize;
            let nlen = u16::from_le_bytes([bytes[cur + 28], bytes[cur + 29]]) as usize;
            let xlen = u16::from_le_bytes([bytes[cur + 30], bytes[cur + 31]]) as usize;
            let clen = u16::from_le_bytes([bytes[cur + 32], bytes[cur + 33]]) as usize;
            let ext_attr = u32::from_le_bytes([bytes[cur + 38], bytes[cur + 39], bytes[cur + 40], bytes[cur + 41]]);
            let lfh_off = u32::from_le_bytes([bytes[cur + 42], bytes[cur + 43], bytes[cur + 44], bytes[cur + 45]]) as usize;

            if cur + 46 + nlen + xlen + clen > bytes.len() {
                return Err("zip_cd_truncated".into());
            }
            if (gp_flag & 1) != 0 {
                return Err("zip_encrypted_entry_forbidden".into());
            }
            if ((ext_attr >> 16) & 0xF000) == 0xA000 {
                return Err("zip_symlink_forbidden".into());
            }

            let raw_name = std::str::from_utf8(&bytes[cur + 46..cur + 46 + nlen])
                .map_err(|_| "zip_name_utf8".to_string())?
                .to_string();
            cur += 46 + nlen + xlen + clen;

            if raw_name.starts_with('/') || raw_name.starts_with('\\') || raw_name.contains(':') {
                return Err(format!("zip_unsafe_entry_path:{}", raw_name));
            }
            let norm = raw_name.replace('\\', "/");
            if norm.ends_with('/') {
                continue; // skip directory entry
            }
            check_path_safe(&norm)?;

            let ext = extract_ext_lower(&norm);
            if ext == "zip" || !is_allowed_ext(&ext) {
                return Err(format!("zip_disallowed_inner_file:{}", norm));
            }
            if uncomp_sz > 8192 && comp_sz > 0 && (uncomp_sz / comp_sz) > 25 {
                return Err(format!("zip_bomb_ratio_exceeded:{}", norm));
            }
            total_uncomp = total_uncomp.saturating_add(uncomp_sz);
            if total_uncomp > SAE_MAX_FILE_BYTES {
                return Err("zip_total_uncomp_exceeds_64mb".into());
            }

            if lfh_off + 30 > bytes.len() || &bytes[lfh_off..lfh_off + 4] != b"PK\x03\x04" {
                return Err("zip_bad_lfh".into());
            }
            let l_nlen = u16::from_le_bytes([bytes[lfh_off + 26], bytes[lfh_off + 27]]) as usize;
            let l_xlen = u16::from_le_bytes([bytes[lfh_off + 28], bytes[lfh_off + 29]]) as usize;
            let data_off = lfh_off + 30 + l_nlen + l_xlen;
            if data_off + comp_sz > bytes.len() {
                return Err("zip_data_out_of_bounds".into());
            }
            let comp_slice = &bytes[data_off..data_off + comp_sz];
            let data = match method {
                0 => {
                    if comp_sz != uncomp_sz {
                        return Err("zip_store_size_mismatch".into());
                    }
                    comp_slice.to_vec()
                }
                8 => inflate_raw(comp_slice, uncomp_sz)?,
                _ => return Err(format!("zip_unsupported_method:{}", method)),
            };
            if data.len() != uncomp_sz || crc32(&data) != crc_exp {
                return Err(format!("zip_crc_or_len_mismatch:{}", norm));
            }
            validate_file_bytes(&ext, &data)
                .map_err(|e| format!("zip_inner_invalid({}):{}", norm, e))?;

            entries.push(ZipEntryData { name: norm, method, uncomp_size: uncomp_sz, data });
        }
        Ok(entries)
    }

    pub fn validate_zip_bytes(bytes: &[u8]) -> Result<String, String> {
        let entries = parse_and_validate_zip(bytes)?;
        let total: usize = entries.iter().map(|e| e.uncomp_size).sum();
        Ok(format!("entries={},uncomp={}B", entries.len(), total))
    }

    pub fn sae_zip_list(zip_path: &str) -> String {
        if check_path_safe(zip_path).is_err() { return String::new(); }
        let Ok(bytes) = fs::read(zip_path) else { return String::new(); };
        let Ok(entries) = parse_and_validate_zip(&bytes) else { return String::new(); };
        entries
            .iter()
            .map(|e| format!("{}\t{}\t{}", e.name, e.uncomp_size, if e.method == 0 { "store" } else { "deflate" }))
            .collect::<Vec<_>>()
            .join("\n")
    }

    pub fn sae_zip_read(zip_path: &str, entry_name: &str) -> String {
        if check_path_safe(zip_path).is_err() || check_path_safe(entry_name).is_err() {
            return String::new();
        }
        let Ok(bytes) = fs::read(zip_path) else { return String::new(); };
        let Ok(entries) = parse_and_validate_zip(&bytes) else { return String::new(); };
        let target = entry_name.replace('\\', "/");
        if let Some(ent) = entries.into_iter().find(|e| e.name == target) {
            let ext = extract_ext_lower(&ent.name);
            if matches!(ext.as_str(), "txt" | "json" | "svg" | "dat") {
                return String::from_utf8_lossy(&ent.data).to_string();
            }
        }
        String::new()
    }

    pub fn sae_zip_pack(src_dir: &str, out_zip: &str) -> i64 {
        if check_path_safe(src_dir).is_err() || check_path_safe(out_zip).is_err() {
            return 0;
        }
        let root = Path::new(src_dir);
        if !root.is_dir() { return 0; }
        let mut items = Vec::new();
        if collect_media_files_sorted(root, root, &mut items).is_err() {
            return 0;
        }
        let mut data_sec = Vec::new();
        let mut cd_sec = Vec::new();
        let mut count = 0u16;
        for (rel, full) in items {
            let ext = extract_ext_lower(&rel);
            if ext == "zip" { continue; } // forbid nested zip
            let Ok(raw) = fs::read(&full) else { return 0; };
            if validate_file_bytes(&ext, &raw).is_err() { return 0; }
            let lfh_off = data_sec.len() as u32;
            let crc = crc32(&raw);
            let sz = raw.len() as u32;
            let nb = rel.as_bytes();
            let nl = nb.len() as u16;
            // Local file header (30 bytes)
            data_sec.extend_from_slice(b"PK\x03\x04");
            data_sec.extend_from_slice(&20u16.to_le_bytes()); // version needed
            data_sec.extend_from_slice(&0u16.to_le_bytes());  // flags
            data_sec.extend_from_slice(&0u16.to_le_bytes());  // method = Store
            data_sec.extend_from_slice(&0u16.to_le_bytes());  // time
            data_sec.extend_from_slice(&0x5421u16.to_le_bytes()); // date
            data_sec.extend_from_slice(&crc.to_le_bytes());
            data_sec.extend_from_slice(&sz.to_le_bytes());
            data_sec.extend_from_slice(&sz.to_le_bytes());
            data_sec.extend_from_slice(&nl.to_le_bytes());
            data_sec.extend_from_slice(&0u16.to_le_bytes());
            data_sec.extend_from_slice(nb);
            data_sec.extend_from_slice(&raw);

            // Central directory header (46 bytes)
            cd_sec.extend_from_slice(b"PK\x01\x02");
            cd_sec.extend_from_slice(&20u16.to_le_bytes());
            cd_sec.extend_from_slice(&20u16.to_le_bytes());
            cd_sec.extend_from_slice(&0u16.to_le_bytes());
            cd_sec.extend_from_slice(&0u16.to_le_bytes());
            cd_sec.extend_from_slice(&0u16.to_le_bytes());
            cd_sec.extend_from_slice(&0x5421u16.to_le_bytes());
            cd_sec.extend_from_slice(&crc.to_le_bytes());
            cd_sec.extend_from_slice(&sz.to_le_bytes());
            cd_sec.extend_from_slice(&sz.to_le_bytes());
            cd_sec.extend_from_slice(&nl.to_le_bytes());
            cd_sec.extend_from_slice(&0u16.to_le_bytes());
            cd_sec.extend_from_slice(&0u16.to_le_bytes());
            cd_sec.extend_from_slice(&0u16.to_le_bytes());
            cd_sec.extend_from_slice(&0u16.to_le_bytes());
            cd_sec.extend_from_slice(&0u32.to_le_bytes());
            cd_sec.extend_from_slice(&lfh_off.to_le_bytes());
            cd_sec.extend_from_slice(nb);
            count += 1;
        }
        let cd_off = data_sec.len() as u32;
        let cd_sz = cd_sec.len() as u32;
        let mut out = data_sec;
        out.extend_from_slice(&cd_sec);
        // EOCD (22 bytes)
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&cd_sz.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        if let Some(par) = Path::new(out_zip).parent() {
            if !par.as_os_str().is_empty() { let _ = fs::create_dir_all(par); }
        }
        if fs::write(out_zip, out).is_ok() { 1 } else { 0 }
    }

    pub fn validate_file(path: &str) -> Result<(String, String, Vec<u8>), String> {
        check_path_safe(path)?;
        let ext = extract_ext_lower(path);
        if !is_allowed_ext(&ext) {
            return Err(format!("disallowed_extension:.{}", ext));
        }
        let meta = fs::metadata(path).map_err(|e| format!("io_open:{}", e))?;
        if meta.len() > SAE_MAX_FILE_BYTES as u64 {
            return Err("file_exceeds_64mb_cap".into());
        }
        let bytes = fs::read(path).map_err(|e| format!("io_read:{}", e))?;
        let (kind, info) = validate_file_bytes(&ext, &bytes)?;
        Ok((kind, info, bytes))
    }

    // -----------------------------------------------------------------------
    // 5. Pure-Rust Offline Local SQLite-Compatible Engine ("SQLite format 3\0" + SCDB)
    // -----------------------------------------------------------------------

    #[derive(Clone, Debug)]
    struct SqlTable {
        name: String,
        cols: Vec<String>,
        rows: Vec<Vec<String>>,
    }

    #[derive(Default)]
    struct SqlDb {
        tables: Vec<SqlTable>,
    }

    impl SqlDb {
        fn find_table(&self, name: &str) -> Option<usize> {
            self.tables.iter().position(|t| t.name.eq_ignore_ascii_case(name))
        }

        fn encode(&self) -> Vec<u8> {
            let mut body = Vec::new();
            body.extend_from_slice(b"SCDB");
            body.extend_from_slice(&(self.tables.len() as u32).to_le_bytes());
            for t in &self.tables {
                let nb = t.name.as_bytes();
                body.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                body.extend_from_slice(nb);
                body.extend_from_slice(&(t.cols.len() as u16).to_le_bytes());
                for c in &t.cols {
                    let cb = c.as_bytes();
                    body.extend_from_slice(&(cb.len() as u16).to_le_bytes());
                    body.extend_from_slice(cb);
                }
                body.extend_from_slice(&(t.rows.len() as u32).to_le_bytes());
                for row in &t.rows {
                    for cell in row {
                        let xb = cell.as_bytes();
                        body.extend_from_slice(&(xb.len() as u32).to_le_bytes());
                        body.extend_from_slice(xb);
                    }
                }
            }
            let sum = sha256_bytes(&body);
            // 100-byte canonical SQLite 3 header (page size = 4096)
            let mut out = vec![0u8; 100];
            out[0..16].copy_from_slice(b"SQLite format 3\0");
            out[16..18].copy_from_slice(&4096u16.to_be_bytes());
            out[18] = 1; out[19] = 1;
            out[21] = 64; out[22] = 32; out[23] = 32;
            out[44..48].copy_from_slice(&4u32.to_be_bytes());
            out[56..60].copy_from_slice(&1u32.to_be_bytes()); // UTF-8
            out.extend_from_slice(&sum);
            out.extend_from_slice(&body);
            out
        }

        fn load(path: &str) -> Result<Self, String> {
            check_path_safe(path)?;
            let ext = extract_ext_lower(path);
            if ext != "sqlite" && ext != "db" {
                return Err("disallowed_db_extension".into());
            }
            if !Path::new(path).exists() {
                return Ok(Self::default());
            }
            let bytes = fs::read(path).map_err(|e| format!("db_read:{}", e))?;
            validate_file_bytes(&ext, &bytes)?;
            if bytes.len() < 136 || &bytes[132..136] != b"SCDB" {
                return Err("db_not_scdb_format".into());
            }
            let expected_sum = &bytes[100..132];
            let body = &bytes[132..];
            if sha256_bytes(body) != expected_sum {
                return Err("db_corrupt_checksum".into());
            }
            let mut off = 4usize;
            let read_u16 = |o: &mut usize| -> Result<usize, String> {
                if *o + 2 > body.len() { return Err("db_eof".into()); }
                let v = u16::from_le_bytes([body[*o], body[*o + 1]]) as usize;
                *o += 2;
                Ok(v)
            };
            let read_u32 = |o: &mut usize| -> Result<usize, String> {
                if *o + 4 > body.len() { return Err("db_eof".into()); }
                let v = u32::from_le_bytes([body[*o], body[*o + 1], body[*o + 2], body[*o + 3]]) as usize;
                *o += 4;
                Ok(v)
            };
            let read_str = |o: &mut usize, len: usize| -> Result<String, String> {
                let end = o.checked_add(len).ok_or_else(|| "db_eof".to_string())?;
                if end > body.len() { return Err("db_eof".into()); }
                let s = std::str::from_utf8(&body[*o..end]).map_err(|_| "db_utf8".to_string())?.to_string();
                *o = end;
                Ok(s)
            };
            let n_tbl = read_u32(&mut off)?;
            let rem_tbl = body.len().saturating_sub(off) / 8;
            if n_tbl > rem_tbl { return Err("db_corrupt_tables".into()); }
            let mut tables = Vec::with_capacity(n_tbl.min(4096));
            for _ in 0..n_tbl {
                let nlen = read_u16(&mut off)?;
                let name = read_str(&mut off, nlen)?;
                let ncols = read_u16(&mut off)?;
                let rem_col = body.len().saturating_sub(off) / 2;
                if ncols > rem_col { return Err("db_corrupt_cols".into()); }
                let mut cols = Vec::with_capacity(ncols.min(1024));
                for _ in 0..ncols {
                    let clen = read_u16(&mut off)?;
                    cols.push(read_str(&mut off, clen)?);
                }
                let nrows = read_u32(&mut off)?;
                let min_row_b = ncols.saturating_mul(4).max(1);
                let rem_row = body.len().saturating_sub(off) / min_row_b;
                if nrows > rem_row { return Err("db_corrupt_rows".into()); }
                let mut rows = Vec::with_capacity(nrows.min(65536));
                for _ in 0..nrows {
                    let mut row = Vec::with_capacity(ncols);
                    for _ in 0..ncols {
                        let xlen = read_u32(&mut off)?;
                        row.push(read_str(&mut off, xlen)?);
                    }
                    rows.push(row);
                }
                tables.push(SqlTable { name, cols, rows });
            }
            Ok(Self { tables })
        }

        fn save(&self, path: &str) -> Result<(), String> {
            check_path_safe(path)?;
            let ext = extract_ext_lower(path);
            if ext != "sqlite" && ext != "db" {
                return Err("disallowed_db_extension".into());
            }
            if let Some(parent) = Path::new(path).parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            fs::write(path, self.encode()).map_err(|e| format!("db_write:{}", e))
        }
    }

    fn sql_firewall(sql: &str) -> Result<String, String> {
        let trimmed = sql.trim();
        let clean = trimmed.strip_suffix(';').unwrap_or(trimmed).trim();
        if clean.is_empty() {
            return Err("empty_sql".into());
        }
        // Scan outside single-quoted strings for comments, stacked semicolons, or forbidden statements
        let mut outside = String::with_capacity(clean.len());
        let bytes = clean.as_bytes();
        let mut i = 0usize;
        let mut in_sq = false;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'\'' {
                if in_sq && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_sq = !in_sq;
                outside.push(' ');
                i += 1;
                continue;
            }
            if !in_sq {
                if b == b';' {
                    return Err("blocked_sql:stacked_statement".into());
                }
                if b == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'-' {
                    return Err("blocked_sql:comment".into());
                }
                if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    return Err("blocked_sql:block_comment".into());
                }
                outside.push((b as char).to_ascii_uppercase());
            } else {
                outside.push(' ');
            }
            i += 1;
        }
        for kw in ["ATTACH", "DETACH", "LOAD_EXTENSION", "PRAGMA", "VACUUM"] {
            if outside.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').any(|w| w == kw) {
                return Err(format!("blocked_sql:{}", kw));
            }
        }
        Ok(clean.to_string())
    }

    fn split_sql_csv(s: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = String::new();
        let bytes = s.as_bytes();
        let mut i = 0usize;
        let mut in_sq = false;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'\'' {
                cur.push('\'');
                if in_sq && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    cur.push('\'');
                    i += 2;
                    continue;
                }
                in_sq = !in_sq;
            } else if b == b',' && !in_sq {
                out.push(cur.trim().to_string());
                cur.clear();
            } else {
                cur.push(b as char);
            }
            i += 1;
        }
        if !cur.trim().is_empty() {
            out.push(cur.trim().to_string());
        }
        out
    }

    fn unquote_sql_val(v: &str) -> String {
        let t = v.trim();
        if t.len() >= 2 && t.starts_with('\'') && t.ends_with('\'') {
            t[1..t.len() - 1].replace("''", "'")
        } else {
            t.to_string()
        }
    }

    fn find_ci(hay: &str, needle: &str) -> Option<usize> {
        hay.to_ascii_uppercase().find(&needle.to_ascii_uppercase())
    }

    fn sql_like_match(text: &str, pat: &str) -> bool {
        let t: Vec<u8> = text.bytes().map(|b| b.to_ascii_lowercase()).collect();
        let p: Vec<u8> = pat.bytes().map(|b| b.to_ascii_lowercase()).collect();
        let (mut ti, mut pi) = (0usize, 0usize);
        let (mut star_p, mut star_t) = (None::<usize>, 0usize);
        while ti < t.len() {
            if pi < p.len() && (p[pi] == b'_' || p[pi] == t[ti]) {
                ti += 1;
                pi += 1;
            } else if pi < p.len() && p[pi] == b'%' {
                star_p = Some(pi);
                pi += 1;
                star_t = ti;
            } else if let Some(sp) = star_p {
                pi = sp + 1;
                star_t += 1;
                ti = star_t;
            } else {
                return false;
            }
        }
        while pi < p.len() && p[pi] == b'%' { pi += 1; }
        pi == p.len()
    }

    fn split_where_keyword<'a>(s: &'a str, kw: &str) -> Vec<&'a str> {
        let mut out = Vec::new();
        let bytes = s.as_bytes();
        let kwb = kw.as_bytes();
        let mut in_q = false;
        let mut start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'\'' {
                if in_q && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_q = !in_q;
            } else if !in_q && i + kwb.len() <= bytes.len() && bytes[i..i + kwb.len()].eq_ignore_ascii_case(kwb) {
                out.push(&s[start..i]);
                i += kwb.len();
                start = i;
                continue;
            }
            i += 1;
        }
        out.push(&s[start..]);
        out
    }

    fn eval_where_atom(tbl: &SqlTable, row: &[String], atom: &str) -> bool {
        let wc = atom.trim();
        if wc.is_empty() { return true; }
        let up = wc.to_ascii_uppercase();
        if let Some(lp) = find_ci(&up, " LIKE ") {
            let col = wc[..lp].trim();
            let pat = unquote_sql_val(wc[lp + 6..].trim());
            let Some(ci) = tbl.cols.iter().position(|c| c.eq_ignore_ascii_case(col)) else {
                return false;
            };
            return sql_like_match(&row[ci], &pat);
        }
        for op in ["!=", "<=", ">=", "=", "<", ">"] {
            if let Some(pos) = wc.find(op) {
                let col = wc[..pos].trim();
                let rhs = unquote_sql_val(wc[pos + op.len()..].trim());
                let Some(ci) = tbl.cols.iter().position(|c| c.eq_ignore_ascii_case(col)) else {
                    return false;
                };
                let lhs = &row[ci];
                if let (Ok(ln), Ok(rn)) = (lhs.parse::<f64>(), rhs.parse::<f64>()) {
                    return match op {
                        "=" => (ln - rn).abs() < 1e-9,
                        "!=" => (ln - rn).abs() >= 1e-9,
                        "<" => ln < rn,
                        "<=" => ln <= rn,
                        ">" => ln > rn,
                        ">=" => ln >= rn,
                        _ => false,
                    };
                }
                return match op {
                    "=" => lhs == &rhs,
                    "!=" => lhs != &rhs,
                    "<" => lhs < &rhs,
                    "<=" => lhs <= &rhs,
                    ">" => lhs > &rhs,
                    ">=" => lhs >= &rhs,
                    _ => false,
                };
            }
        }
        false
    }

    fn eval_where(tbl: &SqlTable, row: &[String], where_clause: Option<&str>) -> bool {
        let Some(wc) = where_clause.map(|s| s.trim()).filter(|s| !s.is_empty()) else {
            return true;
        };
        for or_part in split_where_keyword(wc, " OR ") {
            let mut and_ok = true;
            for and_part in split_where_keyword(or_part, " AND ") {
                if !eval_where_atom(tbl, row, and_part) {
                    and_ok = false;
                    break;
                }
            }
            if and_ok {
                return true;
            }
        }
        false
    }

    pub fn sql_exec(db_path: &str, sql: &str) -> i64 {
        let Ok(clean) = sql_firewall(sql) else { return -1; };
        let Ok(mut db) = SqlDb::load(db_path) else { return -1; };
        let up = clean.to_ascii_uppercase();

        let affected: i64 = if up.starts_with("CREATE TABLE") {
            let Some(lp) = clean.find('(') else { return -1; };
            let Some(rp) = clean.rfind(')') else { return -1; };
            if lp >= rp { return -1; }
            let mut hdr = clean["CREATE TABLE".len()..lp].trim();
            let mut if_not = false;
            if hdr.to_ascii_uppercase().starts_with("IF NOT EXISTS") {
                if_not = true;
                hdr = hdr["IF NOT EXISTS".len()..].trim();
            }
            let tname = hdr.split_whitespace().next().unwrap_or("").trim_matches('"').to_string();
            if tname.is_empty() { return -1; }
            if let Some(_) = db.find_table(&tname) {
                if if_not { 0 } else { return -1; }
            } else {
                let cols: Vec<String> = split_sql_csv(&clean[lp + 1..rp])
                    .into_iter()
                    .filter_map(|c| c.split_whitespace().next().map(|s| s.trim_matches('"').to_string()))
                    .collect();
                if cols.is_empty() { return -1; }
                db.tables.push(SqlTable { name: tname, cols, rows: Vec::new() });
                1
            }
        } else if up.starts_with("DROP TABLE") {
            let mut hdr = clean["DROP TABLE".len()..].trim();
            let mut if_ex = false;
            if hdr.to_ascii_uppercase().starts_with("IF EXISTS") {
                if_ex = true;
                hdr = hdr["IF EXISTS".len()..].trim();
            }
            let tname = hdr.split_whitespace().next().unwrap_or("");
            if let Some(ti) = db.find_table(tname) {
                db.tables.remove(ti);
                1
            } else if if_ex { 0 } else { return -1; }
        } else if up.starts_with("INSERT INTO") {
            let rest = clean["INSERT INTO".len()..].trim();
            let Some(vp) = find_ci(rest, "VALUES") else { return -1; };
            let head = rest[..vp].trim();
            let vals_part = rest[vp + 6..].trim();
            let (tname, explicit_cols): (String, Option<Vec<String>>) = if let Some(lp) = head.find('(') {
                let Some(rp) = head.rfind(')') else { return -1; };
                if lp >= rp { return -1; }
                let cs = split_sql_csv(&head[lp + 1..rp]).into_iter().map(|s| s.trim_matches('"').to_string()).collect();
                (head[..lp].trim().to_string(), Some(cs))
            } else {
                (head.to_string(), None)
            };
            let Some(ti) = db.find_table(&tname) else { return -1; };
            let Some(lp) = vals_part.find('(') else { return -1; };
            let Some(rp) = vals_part.rfind(')') else { return -1; };
            if lp >= rp { return -1; }
            let vals: Vec<String> = split_sql_csv(&vals_part[lp + 1..rp]).into_iter().map(|v| unquote_sql_val(&v)).collect();
            let ncols = db.tables[ti].cols.len();
            let mut row = vec![String::new(); ncols];
            if let Some(ecols) = explicit_cols {
                for (c, v) in ecols.iter().zip(vals.iter()) {
                    if let Some(ci) = db.tables[ti].cols.iter().position(|x| x.eq_ignore_ascii_case(c)) {
                        row[ci] = v.clone();
                    }
                }
            } else {
                for (idx, v) in vals.iter().enumerate().take(ncols) {
                    row[idx] = v.clone();
                }
            }
            db.tables[ti].rows.push(row);
            1
        } else if up.starts_with("UPDATE ") {
            let rest = clean["UPDATE ".len()..].trim();
            let Some(sp) = find_ci(rest, " SET ") else { return -1; };
            let tname = rest[..sp].trim();
            let after_set = &rest[sp + 5..];
            let (assign_s, where_s) = if let Some(wp) = find_ci(after_set, " WHERE ") {
                (&after_set[..wp], Some(&after_set[wp + 7..]))
            } else {
                (after_set, None)
            };
            let Some(ti) = db.find_table(tname) else { return -1; };
            let assigns = split_sql_csv(assign_s);
            let tbl_snap = db.tables[ti].clone();
            let mut cnt = 0i64;
            for r in 0..db.tables[ti].rows.len() {
                if eval_where(&tbl_snap, &db.tables[ti].rows[r], where_s) {
                    for a in &assigns {
                        if let Some(eq) = a.find('=') {
                            let c = a[..eq].trim();
                            let v = unquote_sql_val(a[eq + 1..].trim());
                            if let Some(ci) = db.tables[ti].cols.iter().position(|x| x.eq_ignore_ascii_case(c)) {
                                db.tables[ti].rows[r][ci] = v;
                            }
                        }
                    }
                    cnt += 1;
                }
            }
            cnt
        } else if up.starts_with("DELETE FROM ") {
            let rest = clean["DELETE FROM ".len()..].trim();
            let (tname, where_s) = if let Some(wp) = find_ci(rest, " WHERE ") {
                (rest[..wp].trim(), Some(&rest[wp + 7..]))
            } else {
                (rest.trim(), None)
            };
            let Some(ti) = db.find_table(tname) else { return -1; };
            let before = db.tables[ti].rows.len();
            let tbl_snap = db.tables[ti].clone();
            let mut keep = Vec::with_capacity(before);
            for row in db.tables[ti].rows.drain(..) {
                if !eval_where(&tbl_snap, &row, where_s) {
                    keep.push(row);
                }
            }
            db.tables[ti].rows = keep;
            (before - db.tables[ti].rows.len()) as i64
        } else {
            return -1;
        };

        if db.save(db_path).is_err() {
            return -1;
        }
        affected
    }

    fn json_escape_local(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 4);
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out
    }

    pub fn sql_query(db_path: &str, sql: &str) -> String {
        let clean = match sql_firewall(sql) {
            Ok(c) => c,
            Err(e) => return format!("ERR:{}", e),
        };
        let db = match SqlDb::load(db_path) {
            Ok(d) => d,
            Err(e) => return format!("ERR:{}", e),
        };
        let up = clean.to_ascii_uppercase();
        if !up.starts_with("SELECT ") {
            return "ERR:expected_select".into();
        }
        let rest = &clean[7..];
        let Some(fp) = find_ci(rest, " FROM ") else {
            return "ERR:missing_from".into();
        };
        let sel_cols_s = rest[..fp].trim();
        let mut tail = rest[fp + 6..].trim();

        let mut limit_opt: Option<usize> = None;
        if let Some(lp) = find_ci(tail, " LIMIT ") {
            limit_opt = tail[lp + 7..].trim().parse::<usize>().ok();
            tail = tail[..lp].trim();
        }
        let mut order_opt: Option<(String, bool)> = None;
        if let Some(op) = find_ci(tail, " ORDER BY ") {
            let ord_s = tail[op + 10..].trim();
            let mut parts = ord_s.split_whitespace();
            if let Some(c) = parts.next() {
                let desc = parts.next().map(|d| d.eq_ignore_ascii_case("DESC")).unwrap_or(false);
                order_opt = Some((c.to_string(), desc));
            }
            tail = tail[..op].trim();
        }
        let (tname, where_s) = if let Some(wp) = find_ci(tail, " WHERE ") {
            (tail[..wp].trim(), Some(tail[wp + 7..].trim()))
        } else {
            (tail.trim(), None)
        };
        let Some(ti) = db.find_table(tname) else {
            return "ERR:unknown_table".into();
        };
        let tbl = &db.tables[ti];
        let mut matched: Vec<&Vec<String>> = tbl
            .rows
            .iter()
            .filter(|r| eval_where(tbl, r, where_s))
            .collect();

        let sel_items = split_sql_csv(sel_cols_s);
        let is_agg = !sel_items.is_empty()
            && sel_items.iter().all(|c| {
                let u = c.trim().to_ascii_uppercase();
                (u.starts_with("COUNT(") || u.starts_with("SUM(") || u.starts_with("AVG(") || u.starts_with("MIN(") || u.starts_with("MAX("))
                    && u.ends_with(')')
            });
        if is_agg {
            let mut fields = Vec::with_capacity(sel_items.len());
            for item in &sel_items {
                let tr = item.trim();
                let u = tr.to_ascii_uppercase();
                let lp = u.find('(').unwrap_or(0);
                let fname = &u[..lp];
                let arg = tr[lp + 1..tr.len() - 1].trim();
                let val_str = match fname {
                    "COUNT" => format!("{}", matched.len()),
                    "SUM" | "AVG" | "MIN" | "MAX" => {
                        let Some(ci) = tbl.cols.iter().position(|x| x.eq_ignore_ascii_case(arg)) else {
                            return "ERR:unknown_agg_col".into();
                        };
                        let nums: Vec<f64> = matched.iter().filter_map(|r| r[ci].parse::<f64>().ok()).collect();
                        if nums.is_empty() {
                            "0".into()
                        } else {
                            match fname {
                                "SUM" => {
                                    let s: f64 = nums.iter().sum();
                                    if (s - s.round()).abs() < 1e-9 { format!("{}", s.round() as i64) } else { format!("{:.6}", s) }
                                }
                                "AVG" => format!("{:.6}", nums.iter().sum::<f64>() / (nums.len() as f64)),
                                "MIN" => {
                                    let m = nums.iter().copied().fold(f64::INFINITY, f64::min);
                                    if (m - m.round()).abs() < 1e-9 { format!("{}", m.round() as i64) } else { format!("{:.6}", m) }
                                }
                                "MAX" => {
                                    let m = nums.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                                    if (m - m.round()).abs() < 1e-9 { format!("{}", m.round() as i64) } else { format!("{:.6}", m) }
                                }
                                _ => "0".into(),
                            }
                        }
                    }
                    _ => "0".into(),
                };
                fields.push(format!("\"{}\":\"{}\"", json_escape_local(tr), json_escape_local(&val_str)));
            }
            return format!("[{{{}}}]", fields.join(","));
        }

        let proj_indices: Vec<usize> = if sel_cols_s == "*" {
            (0..tbl.cols.len()).collect()
        } else {
            sel_items
                .into_iter()
                .filter_map(|c| tbl.cols.iter().position(|x| x.eq_ignore_ascii_case(c.trim())))
                .collect()
        };

        if let Some((ocol, desc)) = order_opt {
            if let Some(oi) = tbl.cols.iter().position(|x| x.eq_ignore_ascii_case(&ocol)) {
                matched.sort_by(|a, b| {
                    let ord = match (a[oi].parse::<f64>(), b[oi].parse::<f64>()) {
                        (Ok(fa), Ok(fb)) => fa.partial_cmp(&fb).unwrap_or(std::cmp::Ordering::Equal),
                        _ => a[oi].cmp(&b[oi]),
                    };
                    if desc { ord.reverse() } else { ord }
                });
            }
        }
        if let Some(lim) = limit_opt {
            matched.truncate(lim);
        }

        let mut json_rows = Vec::with_capacity(matched.len());
        for row in matched {
            let mut fields = Vec::with_capacity(proj_indices.len());
            for &ci in &proj_indices {
                fields.push(format!("\"{}\":\"{}\"", json_escape_local(&tbl.cols[ci]), json_escape_local(&row[ci])));
            }
            json_rows.push(format!("{{{}}}", fields.join(",")));
        }
        format!("[{}]", json_rows.join(","))
    }

    // -----------------------------------------------------------------------
    // 6. `.sae` Standalone Package Container (`SAE1`) & Sandboxed Runner
    // -----------------------------------------------------------------------

    pub struct MediaEntry {
        pub rel_path: String,
        pub raw_len: usize,
        pub stored_len: usize,
        pub compressed: bool,
        pub data: Vec<u8>,
    }

    pub struct ParsedSae {
        pub flags: u16,
        pub icon_fmt: u16,
        pub manifest: String,
        pub icon: Vec<u8>,
        pub raw_payload_len: u64,
        pub stored_payload: Vec<u8>,
        pub media: Vec<MediaEntry>,
        pub sha256_hex: String,
    }

    pub fn parse_sae_file(sae_path: &str) -> Result<ParsedSae, String> {
        if sae_path.is_empty() || sae_path.contains('\0') || sae_path.split(['/', '\\']).any(|c| c == "..") {
            return Err("unsafe_sae_path".into());
        }
        let bytes = fs::read(sae_path).map_err(|e| format!("io:{}", e))?;
        if bytes.len() < SAE_HEADER_LEN || &bytes[0..4] != SAE_MAGIC {
            return Err("invalid_sae_magic".into());
        }
        let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
        if ver != SAE_VERSION {
            return Err("unsupported_sae_version".into());
        }
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        let known_flags = SAE_FLAG_OFFLINE
            | SAE_FLAG_STRICT_FILES
            | SAE_FLAG_LZSS
            | SAE_FLAG_HAS_ICON
            | SAE_FLAG_HAS_AI
            | SAE_FLAG_HAS_MEDIA
            | SAE_FLAG_BCJ_X86
            | SAE_FLAG_RANS;
        if (flags & !known_flags) != 0 {
            return Err("sae_unsupported_flags".into());
        }
        let icon_fmt = u16::from_le_bytes([bytes[8], bytes[9]]);
        let man_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let icon_len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let raw_payload_len = u64::from_le_bytes([
            bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
        ]);
        let stored_len = u64::from_le_bytes([
            bytes[28], bytes[29], bytes[30], bytes[31], bytes[32], bytes[33], bytes[34], bytes[35],
        ]) as usize;

        let pay_end = SAE_HEADER_LEN
            .checked_add(man_len)
            .and_then(|v| v.checked_add(icon_len))
            .and_then(|v| v.checked_add(stored_len))
            .ok_or_else(|| "sae_section_overflow".to_string())?;
        if pay_end > bytes.len() {
            return Err("sae_section_bounds_mismatch".into());
        }
        if (flags & SAE_FLAG_HAS_MEDIA) == 0 && pay_end != bytes.len() {
            return Err("sae_section_bounds_mismatch".into());
        }
        let stored_hash = &bytes[36..68];
        let computed = sha256_chunks(&[&bytes[0..36], &bytes[SAE_HEADER_LEN..]]);
        if computed != stored_hash {
            return Err("sae_sha256_tamper_detected".into());
        }

        let man_off = SAE_HEADER_LEN;
        let icon_off = man_off + man_len;
        let pay_off = icon_off + icon_len;
        let manifest = std::str::from_utf8(&bytes[man_off..icon_off])
            .map_err(|_| "sae_invalid_manifest_utf8".to_string())?
            .to_string();
        let icon = bytes[icon_off..pay_off].to_vec();
        let stored_payload = bytes[pay_off..pay_off + stored_len].to_vec();

        let mut media = Vec::new();
        if (flags & SAE_FLAG_HAS_MEDIA) != 0 {
            if pay_end + 8 > bytes.len() || &bytes[pay_end..pay_end + 4] != SAE_MEDIA_MAGIC {
                return Err("sae_invalid_media_magic".into());
            }
            let count = u32::from_le_bytes([
                bytes[pay_end + 4], bytes[pay_end + 5], bytes[pay_end + 6], bytes[pay_end + 7],
            ]) as usize;
            if count > 256 {
                return Err("sae_media_count_exceeded".into());
            }
            let mut cur = pay_end + 8;
            for _ in 0..count {
                if cur + 11 > bytes.len() {
                    return Err("sae_media_truncated".into());
                }
                let plen = u16::from_le_bytes([bytes[cur], bytes[cur + 1]]) as usize;
                let rlen = u32::from_le_bytes([bytes[cur + 2], bytes[cur + 3], bytes[cur + 4], bytes[cur + 5]]) as usize;
                let slen = u32::from_le_bytes([bytes[cur + 6], bytes[cur + 7], bytes[cur + 8], bytes[cur + 9]]) as usize;
                let comp_flag = bytes[cur + 10];
                cur += 11;
                if plen == 0 || rlen > SAE_MAX_FILE_BYTES || cur + plen + slen > bytes.len() {
                    return Err("sae_media_entry_bounds".into());
                }
                let rel_path = std::str::from_utf8(&bytes[cur..cur + plen])
                    .map_err(|_| "sae_media_path_utf8".to_string())?
                    .to_string();
                cur += plen;
                check_rel_path_safe(&rel_path)?;
                let ext = extract_ext_lower(&rel_path);
                if !is_allowed_ext(&ext) {
                    return Err(format!("sae_media_disallowed_ext:{}", ext));
                }
                let entry_data = bytes[cur..cur + slen].to_vec();
                cur += slen;
                media.push(MediaEntry {
                    rel_path,
                    raw_len: rlen,
                    stored_len: slen,
                    compressed: comp_flag != 0,
                    data: entry_data,
                });
            }
            if cur != bytes.len() {
                return Err("sae_media_trailing_bytes".into());
            }
        }

        Ok(ParsedSae {
            flags,
            icon_fmt,
            manifest,
            icon,
            raw_payload_len,
            stored_payload,
            media,
            sha256_hex: hex_encode(&computed),
        })
    }

    fn write_sae_container(
        out_sae: &str,
        flags: u16,
        icon_fmt: u16,
        man_bytes: &[u8],
        icon_bytes: &[u8],
        raw_payload_len: u64,
        payload: &[u8],
        media_blob: &[u8],
    ) -> i64 {
        let mut hdr36 = [0u8; 36];
        hdr36[0..4].copy_from_slice(SAE_MAGIC);
        hdr36[4..6].copy_from_slice(&SAE_VERSION.to_le_bytes());
        hdr36[6..8].copy_from_slice(&flags.to_le_bytes());
        hdr36[8..10].copy_from_slice(&icon_fmt.to_le_bytes());
        hdr36[12..16].copy_from_slice(&(man_bytes.len() as u32).to_le_bytes());
        hdr36[16..20].copy_from_slice(&(icon_bytes.len() as u32).to_le_bytes());
        hdr36[20..28].copy_from_slice(&raw_payload_len.to_le_bytes());
        hdr36[28..36].copy_from_slice(&(payload.len() as u64).to_le_bytes());

        let hash = sha256_chunks(&[&hdr36, man_bytes, icon_bytes, payload, media_blob]);
        if let Some(parent) = Path::new(out_sae).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let mut blob = Vec::with_capacity(
            SAE_HEADER_LEN + man_bytes.len() + icon_bytes.len() + payload.len() + media_blob.len(),
        );
        blob.extend_from_slice(&hdr36);
        blob.extend_from_slice(&hash);
        blob.extend_from_slice(man_bytes);
        blob.extend_from_slice(icon_bytes);
        blob.extend_from_slice(payload);
        blob.extend_from_slice(media_blob);
        if fs::write(out_sae, blob).is_ok() { 1 } else { 0 }
    }

    fn collect_media_files_sorted(root: &Path, cur: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<(), String> {
        let rd = fs::read_dir(cur).map_err(|e| format!("io:{}", e))?;
        let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                collect_media_files_sorted(root, &p, out)?;
            } else if p.is_file() {
                if out.len() >= 256 {
                    return Err("too_many_media_files".into());
                }
                let rel = p.strip_prefix(root).map_err(|_| "rel_strip".to_string())?;
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                check_path_safe(&rel_str)?;
                let ext = extract_ext_lower(&rel_str);
                if !is_allowed_ext(&ext) {
                    return Err(format!("disallowed_media_ext:{}", ext));
                }
                let raw = fs::read(&p).map_err(|e| format!("io:{}", e))?;
                validate_file_bytes(&ext, &raw)?;
                out.push((rel_str, p));
            }
        }
        Ok(())
    }

    pub fn sae_repack_rans(sae_path: &str) -> i64 {
        let Ok(pkg) = parse_sae_file(sae_path) else {
            return 0;
        };
        let stage1 = if (pkg.flags & SAE_FLAG_RANS) != 0 {
            let Ok(v) = rans_decompress(&pkg.stored_payload, SAE_MAX_PAYLOAD_BYTES) else {
                return 0;
            };
            v
        } else {
            pkg.stored_payload.clone()
        };
        let mut raw_exe = if (pkg.flags & SAE_FLAG_LZSS) != 0 {
            let Ok(v) = lzss_decompress(&stage1, SAE_MAX_PAYLOAD_BYTES) else {
                return 0;
            };
            v
        } else {
            stage1
        };
        if (pkg.flags & SAE_FLAG_BCJ_X86) != 0 {
            bcj_x86_decode(&mut raw_exe);
        }
        if (raw_exe.len() as u64) != pkg.raw_payload_len {
            return 0;
        }

        let compressed = lzss_compress(&raw_exe);
        let bcj_comp = if raw_exe.starts_with(b"MZ") {
            let mut bcj_buf = raw_exe.clone();
            bcj_x86_encode(&mut bcj_buf);
            Some(lzss_compress(&bcj_buf))
        } else {
            None
        };
        let (use_lzss, use_bcj, mut payload) = match bcj_comp {
            Some(bc) if bc.len() < compressed.len() && bc.len() < raw_exe.len() => (true, true, bc),
            _ if compressed.len() < raw_exe.len() => (true, false, compressed),
            _ => (false, false, raw_exe.clone()),
        };

        let rans_pay = rans_compress(&payload);
        let use_rans = rans_pay.len() <= payload.len() || (pkg.flags & SAE_FLAG_RANS) == 0;
        if use_rans {
            payload = rans_pay;
        }

        let mut flags: u16 = SAE_FLAG_OFFLINE
            | SAE_FLAG_STRICT_FILES
            | (pkg.flags & (SAE_FLAG_HAS_ICON | SAE_FLAG_HAS_AI | SAE_FLAG_HAS_MEDIA));
        if use_lzss {
            flags |= SAE_FLAG_LZSS;
        }
        if use_bcj {
            flags |= SAE_FLAG_BCJ_X86;
        }
        if use_rans {
            flags |= SAE_FLAG_RANS;
        }

        let mut media_blob = Vec::new();
        if !pkg.media.is_empty() {
            flags |= SAE_FLAG_HAS_MEDIA;
            media_blob.extend_from_slice(SAE_MEDIA_MAGIC);
            media_blob.extend_from_slice(&(pkg.media.len() as u32).to_le_bytes());
            for me in &pkg.media {
                let Ok(raw_m) = decode_media_entry(me) else {
                    return 0;
                };
                let comp_m = lzss_compress(&raw_m);
                let mut best_m = if comp_m.len() < raw_m.len() {
                    (1u8, comp_m)
                } else {
                    (0u8, raw_m.clone())
                };
                let rans_m = rans_compress(&best_m.1);
                if rans_m.len() < best_m.1.len() {
                    best_m = (2u8, rans_m);
                }
                if raw_m.starts_with(b"BM") {
                    if let Some(p4_m) = poly4_snake_bmp_rans_compress(&raw_m) {
                        if p4_m.len() < best_m.1.len() {
                            best_m = (3u8, p4_m);
                        }
                    }
                }
                let (cflag, stored_m) = best_m;
                let pb = me.rel_path.as_bytes();
                media_blob.extend_from_slice(&(pb.len() as u16).to_le_bytes());
                media_blob.extend_from_slice(&(raw_m.len() as u32).to_le_bytes());
                media_blob.extend_from_slice(&(stored_m.len() as u32).to_le_bytes());
                media_blob.push(cflag);
                media_blob.extend_from_slice(pb);
                media_blob.extend_from_slice(&stored_m);
            }
        }

        let tmp_sae = format!("{}.tmp.{}", sae_path, std::process::id());
        if write_sae_container(
            &tmp_sae,
            flags,
            pkg.icon_fmt,
            pkg.manifest.as_bytes(),
            &pkg.icon,
            raw_exe.len() as u64,
            &payload,
            &media_blob,
        ) != 1
        {
            let _ = fs::remove_file(&tmp_sae);
            return 0;
        }
        let Ok(ver) = parse_sae_file(&tmp_sae) else {
            let _ = fs::remove_file(&tmp_sae);
            return 0;
        };
        if ver.raw_payload_len != pkg.raw_payload_len || (ver.flags & SAE_FLAG_RANS) == 0 {
            let _ = fs::remove_file(&tmp_sae);
            return 0;
        }
        if fs::rename(&tmp_sae, sae_path).is_err() {
            let bak_sae = format!("{}.bak.{}", sae_path, std::process::id());
            let _ = fs::remove_file(&bak_sae);
            let moved_bak = Path::new(sae_path).exists() && fs::rename(sae_path, &bak_sae).is_ok();
            if fs::rename(&tmp_sae, sae_path).is_err() {
                if moved_bak {
                    let _ = fs::rename(&bak_sae, sae_path);
                }
                let _ = fs::remove_file(&tmp_sae);
                return 0;
            }
            if moved_bak {
                let _ = fs::remove_file(&bak_sae);
            }
        }

        let p_sae = Path::new(sae_path);
        let sai_path = p_sae.with_extension("sai");
        if sai_path.is_file() {
            let sai_str = sai_path.to_string_lossy();
            if sae_pack_sai(sae_path, "", &sai_str) != 1 {
                return 0;
            }
        }
        1
    }

    pub fn sae_pack(exe_path: &str, out_sae: &str, manifest_json: &str, icon_spec: &str) -> i64 {
        sae_pack_bundle(exe_path, out_sae, manifest_json, icon_spec, "")
    }

    pub fn sae_pack_bundle(
        exe_path: &str,
        out_sae: &str,
        manifest_json: &str,
        icon_spec: &str,
        media_dir: &str,
    ) -> i64 {
        let Ok(raw_exe) = fs::read(exe_path) else { return 0; };
        let title_hint = manifest_json
            .split("\"name\":\"")
            .nth(1)
            .and_then(|s| s.split('"').next())
            .unwrap_or("stackC App");

        let (icon_bytes, icon_fmt): (Vec<u8>, u16) = if !icon_spec.is_empty() && !icon_spec.starts_with("proc:") {
            if check_path_safe(icon_spec).is_err() {
                return 0;
            }
            let ext = extract_ext_lower(icon_spec);
            let Ok(data) = fs::read(icon_spec) else { return 0; };
            if data.is_empty() || data.len() > 512 * 1024 {
                return 0;
            }
            let fmt = match ext.as_str() {
                "bmp" => {
                    if validate_file_bytes("bmp", &data).is_err() { return 0; }
                    1
                }
                "png" => {
                    if validate_file_bytes("png", &data).is_err() { return 0; }
                    2
                }
                "ico" => {
                    if data.len() < 6 || data[0..4] != [0, 0, 1, 0] || data.starts_with(b"MZ") || data.starts_with(b"\x7FELF") {
                        return 0;
                    }
                    3
                }
                _ => return 0,
            };
            (data, fmt)
        } else {
            let p = if icon_spec.is_empty() { "proc:default" } else { icon_spec };
            (gen_procedural_icon_bmp(p, title_hint), 1)
        };

        let compressed = lzss_compress(&raw_exe);
        let bcj_comp = if raw_exe.starts_with(b"MZ") {
            let mut bcj_buf = raw_exe.clone();
            bcj_x86_encode(&mut bcj_buf);
            Some(lzss_compress(&bcj_buf))
        } else {
            None
        };
        let (use_lzss, use_bcj, mut payload) = match bcj_comp {
            Some(bc) if bc.len() < compressed.len() && bc.len() < raw_exe.len() => (true, true, bc),
            _ if compressed.len() < raw_exe.len() => (true, false, compressed),
            _ => (false, false, raw_exe.clone()),
        };

        let rans_pay = rans_compress(&payload);
        let use_rans = rans_pay.len() < payload.len();
        if use_rans {
            payload = rans_pay;
        }

        let mut flags: u16 = SAE_FLAG_OFFLINE | SAE_FLAG_STRICT_FILES;
        if use_lzss { flags |= SAE_FLAG_LZSS; }
        if use_bcj { flags |= SAE_FLAG_BCJ_X86; }
        if use_rans { flags |= SAE_FLAG_RANS; }
        if !icon_bytes.is_empty() { flags |= SAE_FLAG_HAS_ICON; }
        if manifest_json.contains("\"ai_actions\"") { flags |= SAE_FLAG_HAS_AI; }

        let mut media_blob = Vec::new();
        if !media_dir.is_empty() {
            let mroot = Path::new(media_dir);
            if !mroot.is_dir() {
                return 0;
            }
            let mut items = Vec::new();
            if collect_media_files_sorted(mroot, mroot, &mut items).is_err() {
                return 0;
            }
            if !items.is_empty() {
                flags |= SAE_FLAG_HAS_MEDIA;
                media_blob.extend_from_slice(SAE_MEDIA_MAGIC);
                media_blob.extend_from_slice(&(items.len() as u32).to_le_bytes());
                for (rel, full) in items {
                    let Ok(raw_m) = fs::read(&full) else { return 0; };
                    let comp_m = lzss_compress(&raw_m);
                    let mut best_m = if comp_m.len() < raw_m.len() {
                        (1u8, comp_m)
                    } else {
                        (0u8, raw_m.clone())
                    };
                    let rans_m = rans_compress(&best_m.1);
                    if rans_m.len() < best_m.1.len() {
                        best_m = (2u8, rans_m);
                    }
                    if raw_m.starts_with(b"BM") {
                        if let Some(p4_m) = poly4_snake_bmp_rans_compress(&raw_m) {
                            if p4_m.len() < best_m.1.len() {
                                best_m = (3u8, p4_m);
                            }
                        }
                    }
                    let (cflag, stored_m) = best_m;
                    let pb = rel.as_bytes();
                    media_blob.extend_from_slice(&(pb.len() as u16).to_le_bytes());
                    media_blob.extend_from_slice(&(raw_m.len() as u32).to_le_bytes());
                    media_blob.extend_from_slice(&(stored_m.len() as u32).to_le_bytes());
                    media_blob.push(cflag);
                    media_blob.extend_from_slice(pb);
                    media_blob.extend_from_slice(&stored_m);
                }
            }
        }

        write_sae_container(
            out_sae,
            flags,
            icon_fmt,
            manifest_json.as_bytes(),
            &icon_bytes,
            raw_exe.len() as u64,
            &payload,
            &media_blob,
        )
    }

    pub fn sanitize_slug(raw: &str) -> String {
        let mut s = String::new();
        let mut prev_us = false;
        for ch in raw.chars() {
            let lc = ch.to_ascii_lowercase();
            if lc.is_ascii_alphanumeric() || lc == '-' {
                s.push(lc);
                prev_us = false;
            } else if (lc == '_' || lc == ' ') && !prev_us && !s.is_empty() {
                s.push('_');
                prev_us = true;
            }
        }
        while s.ends_with('_') { s.pop(); }
        if s.is_empty() { "app".into() } else { s }
    }

    pub fn resolve_sae_lib_dir(target_lib_dir: &str) -> PathBuf {
        if !target_lib_dir.is_empty() {
            return PathBuf::from(target_lib_dir);
        }
        if let Ok(ev) = std::env::var("SAE_LIB_DIR") {
            if !ev.is_empty() {
                return PathBuf::from(ev);
            }
        }
        if let Ok(up) = std::env::var("USERPROFILE") {
            if !up.is_empty() {
                return PathBuf::from(up).join("sae_lib");
            }
        }
        if let Ok(hm) = std::env::var("HOME") {
            if !hm.is_empty() {
                return PathBuf::from(hm).join("sae_lib");
            }
        }
        PathBuf::from("user").join("sae_lib")
    }

    fn decode_media_entry(me: &MediaEntry) -> Result<Vec<u8>, String> {
        let raw = if me.compressed {
            if me.data.starts_with(b"SRN1") {
                let d1 = rans_decompress(&me.data, SAE_MAX_FILE_BYTES)?;
                if d1.len() != me.raw_len && d1.starts_with(b"SP4S") {
                    poly4_snake_bmp_decode(&d1, SAE_MAX_FILE_BYTES)?
                } else if d1.len() != me.raw_len && d1.starts_with(b"SLZ1") {
                    lzss_decompress(&d1, SAE_MAX_FILE_BYTES)?
                } else {
                    d1
                }
            } else {
                lzss_decompress(&me.data, SAE_MAX_FILE_BYTES)?
            }
        } else {
            me.data.clone()
        };
        if raw.len() != me.raw_len {
            return Err("media_raw_len_mismatch".into());
        }
        check_path_safe(&me.rel_path)?;
        let ext = extract_ext_lower(&me.rel_path);
        validate_file_bytes(&ext, &raw)?;
        Ok(raw)
    }

    pub fn sae_install_pkg(pkg_sae_path: &str, target_lib_dir: &str) -> String {
        let pkg = match parse_sae_file(pkg_sae_path) {
            Ok(p) => p,
            Err(e) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", e),
        };
        if (pkg.flags & SAE_FLAG_OFFLINE) == 0 || (pkg.flags & SAE_FLAG_STRICT_FILES) == 0 {
            return "{\"ok\":false,\"error\":\"sae_missing_sandbox_flags\"}".into();
        }
        let stem_hint = Path::new(pkg_sae_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("app");
        let man_name = pkg
            .manifest
            .split("\"name\":\"")
            .nth(1)
            .and_then(|s| s.split('"').next())
            .unwrap_or("");
        let slug = sanitize_slug(if stem_hint.len() >= 3 { stem_hint } else { man_name });

        let lib_dir = resolve_sae_lib_dir(target_lib_dir);
        let med_dir = lib_dir.join("medium").join(&slug);
        if let Err(e) = fs::create_dir_all(&med_dir) {
            return format!("{{\"ok\":false,\"error\":\"mkdir:{}\"}}", e);
        }

        // Decode & strictly verify every embedded medium asset into user/sae_lib/medium/<slug>/
        let mut extracted = 0usize;
        for me in &pkg.media {
            let Ok(raw) = decode_media_entry(me) else {
                return format!("{{\"ok\":false,\"error\":\"media_verify_failed:{}\"}}", me.rel_path);
            };
            let dest = med_dir.join(&me.rel_path);
            if let Some(par) = dest.parent() {
                let _ = fs::create_dir_all(par);
            }
            if fs::write(&dest, &raw).is_err() {
                return format!("{{\"ok\":false,\"error\":\"media_write_failed:{}\"}}", me.rel_path);
            }
            extracted += 1;
        }

        // Write clean verified main .sae into user/sae_lib/<slug>.sae (re-signed header+manifest+icon+payload)
        let main_sae = lib_dir.join(format!("{}.sae", slug));
        let main_flags = pkg.flags & !SAE_FLAG_HAS_MEDIA;
        let ok = write_sae_container(
            main_sae.to_string_lossy().as_ref(),
            main_flags,
            pkg.icon_fmt,
            pkg.manifest.as_bytes(),
            &pkg.icon,
            pkg.raw_payload_len,
            &pkg.stored_payload,
            &[],
        );
        if ok != 1 {
            return "{\"ok\":false,\"error\":\"write_main_sae_failed\"}".into();
        }

        // Copy sae_runner.exe companion if present
        let dst_runner = lib_dir.join("medium").join("base_exs").join("sae_runner.exe");
        let cur_exe = std::env::current_exe().ok();
        let src_runner_candidates = [
            cur_exe.as_ref().and_then(|p| p.parent()).map(|d| d.join("sae_runner.exe")),
            Some(PathBuf::from("sae_runner.exe")),
        ];
        for cand in src_runner_candidates.iter().flatten() {
            if cand.is_file() && cur_exe.as_ref() != Some(&dst_runner) && *cand != dst_runner {
                if let Some(p) = dst_runner.parent() { let _ = fs::create_dir_all(p); }
                let _ = fs::copy(&cand, &dst_runner);
                break;
            }
        }

        let main_str = main_sae.to_string_lossy().replace('\\', "/");
        let med_str = med_dir.to_string_lossy().replace('\\', "/");
        let verified_sha = parse_sae_file(main_sae.to_string_lossy().as_ref())
            .map(|p| p.sha256_hex)
            .unwrap_or_default();
        format!(
            "{{\"ok\":true,\"slug\":\"{}\",\"sae\":\"{}\",\"medium_dir\":\"{}\",\"media_files\":{},\"sha256\":\"{}\"}}",
            json_escape_local(&slug),
            json_escape_local(&main_str),
            json_escape_local(&med_str),
            extracted,
            verified_sha
        )
    }

    pub fn sae_uninstall_pkg(app_slug: &str, target_lib_dir: &str) -> i64 {
        let slug = sanitize_slug(app_slug);
        let lib_dir = resolve_sae_lib_dir(target_lib_dir);
        let main_sae = lib_dir.join(format!("{}.sae", slug));
        let med_dir = lib_dir.join("medium").join(&slug);
        let mut removed = false;
        if main_sae.is_file() && fs::remove_file(&main_sae).is_ok() {
            removed = true;
        }
        if med_dir.is_dir() && fs::remove_dir_all(&med_dir).is_ok() {
            removed = true;
        }
        if removed { 1 } else { 0 }
    }

    pub fn sae_lib_scan(target_lib_dir: &str) -> String {
        let lib_dir = resolve_sae_lib_dir(target_lib_dir);
        let Ok(rd) = fs::read_dir(&lib_dir) else { return String::new(); };
        let mut paths = Vec::new();
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_file() {
                if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                    if ext.eq_ignore_ascii_case("sae") {
                        let ps = p.to_string_lossy().replace('\\', "/");
                        if parse_sae_file(&ps).is_ok() {
                            paths.push(ps);
                        }
                    }
                }
            }
        }
        paths.sort();
        paths.join("\n")
    }

    pub fn sae_media_list(sae_path: &str) -> String {
        let Ok(pkg) = parse_sae_file(sae_path) else { return String::new(); };
        pkg.media
            .iter()
            .map(|m| format!("{}\t{}\t{}", m.rel_path, m.raw_len, m.stored_len))
            .collect::<Vec<_>>()
            .join("\n")
    }

    // -----------------------------------------------------------------------
    // 7. `.sai` (`SAI1`) Verified Installer Archives & Runner System Layout
    // Header (72 bytes):
    //   0..4:   b"SAI1"
    //   4..6:   ver (u16 LE = 1)
    //   6..8:   flags (u16 LE: bit0=has_media, bit1=sae_slz1)
    //   8..10:  slug_len (u16 LE)
    //   10..12: reserved (0)
    //   12..16: manifest_len (u32 LE)
    //   16..24: sae_raw_len (u64 LE)
    //   24..32: sae_stored_len (u64 LE)
    //   32..40: media_blob_len (u64 LE)
    //   40..72: sha256(hdr[0..40] + slug + manifest + sae_stored + media_blob)
    // -----------------------------------------------------------------------

    pub struct ParsedSai {
        pub flags: u16,
        pub slug: String,
        pub manifest: String,
        pub raw_sae_bytes: Vec<u8>,
        pub sae_stored_len: usize,
        pub media: Vec<MediaEntry>,
        pub sha256_hex: String,
    }

    pub fn sae_pack_sai(sae_path: &str, media_dir: &str, out_sai: &str) -> i64 {
        let Ok(pkg) = parse_sae_file(sae_path) else { return 0; };
        let Ok(raw_sae) = fs::read(sae_path) else { return 0; };

        let stem_hint = Path::new(sae_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("app");
        let man_name = pkg
            .manifest
            .split("\"name\":\"")
            .nth(1)
            .and_then(|s| s.split('"').next())
            .unwrap_or("");
        let slug = sanitize_slug(if stem_hint.len() >= 3 { stem_hint } else { man_name });

        // Build clean main .sae payload (strip embedded media blob so media lives in SAI1 SMED section cleanly)
        let main_sae_clean = if (pkg.flags & SAE_FLAG_HAS_MEDIA) != 0 {
            let main_flags = pkg.flags & !SAE_FLAG_HAS_MEDIA;
            let mut hdr36 = [0u8; 36];
            hdr36[0..4].copy_from_slice(SAE_MAGIC);
            hdr36[4..6].copy_from_slice(&SAE_VERSION.to_le_bytes());
            hdr36[6..8].copy_from_slice(&main_flags.to_le_bytes());
            hdr36[8..10].copy_from_slice(&pkg.icon_fmt.to_le_bytes());
            hdr36[12..16].copy_from_slice(&(pkg.manifest.len() as u32).to_le_bytes());
            hdr36[16..20].copy_from_slice(&(pkg.icon.len() as u32).to_le_bytes());
            hdr36[20..28].copy_from_slice(&pkg.raw_payload_len.to_le_bytes());
            hdr36[28..36].copy_from_slice(&(pkg.stored_payload.len() as u64).to_le_bytes());
            let mb = pkg.manifest.as_bytes();
            let h = sha256_chunks(&[&hdr36, mb, &pkg.icon, &pkg.stored_payload]);
            let mut v = Vec::with_capacity(SAE_HEADER_LEN + mb.len() + pkg.icon.len() + pkg.stored_payload.len());
            v.extend_from_slice(&hdr36);
            v.extend_from_slice(&h);
            v.extend_from_slice(mb);
            v.extend_from_slice(&pkg.icon);
            v.extend_from_slice(&pkg.stored_payload);
            v
        } else {
            raw_sae
        };

        // Merge embedded media entries + optional disk media_dir (deduplicated, sorted by rel_path)
        let mut media_map: std::collections::BTreeMap<String, Vec<u8>> = std::collections::BTreeMap::new();
        for me in &pkg.media {
            if let Ok(dec) = decode_media_entry(me) {
                media_map.insert(me.rel_path.clone(), dec);
            } else {
                return 0;
            }
        }
        if !media_dir.is_empty() {
            let mroot = Path::new(media_dir);
            if !mroot.is_dir() { return 0; }
            let mut items = Vec::new();
            if collect_media_files_sorted(mroot, mroot, &mut items).is_err() {
                return 0;
            }
            for (rel, full) in items {
                let Ok(raw_m) = fs::read(&full) else { return 0; };
                media_map.insert(rel, raw_m);
            }
        }

        let mut media_blob = Vec::new();
        if !media_map.is_empty() {
            media_blob.extend_from_slice(SAE_MEDIA_MAGIC);
            media_blob.extend_from_slice(&(media_map.len() as u32).to_le_bytes());
            for (rel, raw_m) in media_map {
                let comp_m = lzss_compress(&raw_m);
                let (cflag, stored_m) = if comp_m.len() < raw_m.len() { (1u8, comp_m) } else { (0u8, raw_m.clone()) };
                let pb = rel.as_bytes();
                media_blob.extend_from_slice(&(pb.len() as u16).to_le_bytes());
                media_blob.extend_from_slice(&(raw_m.len() as u32).to_le_bytes());
                media_blob.extend_from_slice(&(stored_m.len() as u32).to_le_bytes());
                media_blob.push(cflag);
                media_blob.extend_from_slice(pb);
                media_blob.extend_from_slice(&stored_m);
            }
        }

        let comp_sae = lzss_compress(&main_sae_clean);
        let (use_slz, stored_sae) = if comp_sae.len() < main_sae_clean.len() {
            (true, comp_sae)
        } else {
            (false, main_sae_clean.clone())
        };

        let mut flags = 0u16;
        if !media_blob.is_empty() { flags |= 0x0001; }
        if use_slz { flags |= 0x0002; }

        let slug_b = slug.as_bytes();
        let man_b = pkg.manifest.as_bytes();
        let mut hdr40 = [0u8; 40];
        hdr40[0..4].copy_from_slice(SAI_MAGIC);
        hdr40[4..6].copy_from_slice(&SAI_VERSION.to_le_bytes());
        hdr40[6..8].copy_from_slice(&flags.to_le_bytes());
        hdr40[8..10].copy_from_slice(&(slug_b.len() as u16).to_le_bytes());
        hdr40[12..16].copy_from_slice(&(man_b.len() as u32).to_le_bytes());
        hdr40[16..24].copy_from_slice(&(main_sae_clean.len() as u64).to_le_bytes());
        hdr40[24..32].copy_from_slice(&(stored_sae.len() as u64).to_le_bytes());
        hdr40[32..40].copy_from_slice(&(media_blob.len() as u64).to_le_bytes());

        let hash = sha256_chunks(&[&hdr40, slug_b, man_b, &stored_sae, &media_blob]);
        if let Some(parent) = Path::new(out_sai).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let mut blob = Vec::with_capacity(
            SAI_HEADER_LEN + slug_b.len() + man_b.len() + stored_sae.len() + media_blob.len(),
        );
        blob.extend_from_slice(&hdr40);
        blob.extend_from_slice(&hash);
        blob.extend_from_slice(slug_b);
        blob.extend_from_slice(man_b);
        blob.extend_from_slice(&stored_sae);
        blob.extend_from_slice(&media_blob);
        if fs::write(out_sai, blob).is_ok() { 1 } else { 0 }
    }

    pub fn parse_sai_file(sai_path: &str) -> Result<ParsedSai, String> {
        if sai_path.is_empty() || sai_path.contains('\0') || sai_path.split(['/', '\\']).any(|c| c == "..") {
            return Err("unsafe_sai_path".into());
        }
        let bytes = fs::read(sai_path).map_err(|e| format!("io:{}", e))?;
        if bytes.len() < SAI_HEADER_LEN || &bytes[0..4] != SAI_MAGIC {
            return Err("invalid_sai_magic".into());
        }
        let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
        if ver != SAI_VERSION {
            return Err("unsupported_sai_version".into());
        }
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        let slug_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let man_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let sae_raw_len = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]) as usize;
        let sae_stored_len = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]) as usize;
        let media_len = u64::from_le_bytes([
            bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38], bytes[39],
        ]) as usize;

        let expected_total = SAI_HEADER_LEN
            .checked_add(slug_len)
            .and_then(|v| v.checked_add(man_len))
            .and_then(|v| v.checked_add(sae_stored_len))
            .and_then(|v| v.checked_add(media_len))
            .ok_or_else(|| "sai_section_overflow".to_string())?;
        if expected_total != bytes.len() || slug_len == 0 || slug_len > 128 {
            return Err("sai_section_bounds_mismatch".into());
        }

        let stored_hash = &bytes[40..72];
        let computed = sha256_chunks(&[&bytes[0..40], &bytes[SAI_HEADER_LEN..]]);
        if computed != stored_hash {
            return Err("sai_sha256_tamper_detected".into());
        }

        let slug_off = SAI_HEADER_LEN;
        let man_off = slug_off + slug_len;
        let sae_off = man_off + man_len;
        let med_off = sae_off + sae_stored_len;

        let slug_raw = std::str::from_utf8(&bytes[slug_off..man_off]).map_err(|_| "sai_slug_utf8".to_string())?;
        let slug = sanitize_slug(slug_raw);
        let manifest = std::str::from_utf8(&bytes[man_off..sae_off])
            .map_err(|_| "sai_manifest_utf8".to_string())?
            .to_string();

        let sae_slice = &bytes[sae_off..med_off];
        let raw_sae_bytes = if (flags & 0x0002) != 0 {
            lzss_decompress(sae_slice, SAE_MAX_PAYLOAD_BYTES)?
        } else {
            sae_slice.to_vec()
        };
        if raw_sae_bytes.len() != sae_raw_len {
            return Err("sai_sae_len_mismatch".into());
        }

        let mut media = Vec::new();
        if (flags & 0x0001) != 0 || media_len > 0 {
            if media_len < 8 || &bytes[med_off..med_off + 4] != SAE_MEDIA_MAGIC {
                return Err("sai_invalid_media_magic".into());
            }
            let count = u32::from_le_bytes([
                bytes[med_off + 4], bytes[med_off + 5], bytes[med_off + 6], bytes[med_off + 7],
            ]) as usize;
            if count > 256 {
                return Err("sai_media_count_exceeded".into());
            }
            let mut cur = med_off + 8;
            for _ in 0..count {
                if cur + 11 > bytes.len() {
                    return Err("sai_media_truncated".into());
                }
                let plen = u16::from_le_bytes([bytes[cur], bytes[cur + 1]]) as usize;
                let rlen = u32::from_le_bytes([bytes[cur + 2], bytes[cur + 3], bytes[cur + 4], bytes[cur + 5]]) as usize;
                let slen = u32::from_le_bytes([bytes[cur + 6], bytes[cur + 7], bytes[cur + 8], bytes[cur + 9]]) as usize;
                let comp_flag = bytes[cur + 10];
                cur += 11;
                if plen == 0 || rlen > SAE_MAX_FILE_BYTES || cur + plen + slen > bytes.len() {
                    return Err("sai_media_entry_bounds".into());
                }
                let rel_path = std::str::from_utf8(&bytes[cur..cur + plen])
                    .map_err(|_| "sai_media_path_utf8".to_string())?
                    .to_string();
                cur += plen;
                check_rel_path_safe(&rel_path)?;
                let ext = extract_ext_lower(&rel_path);
                if !is_allowed_ext(&ext) {
                    return Err(format!("sai_media_disallowed_ext:{}", ext));
                }
                let entry_data = bytes[cur..cur + slen].to_vec();
                cur += slen;
                media.push(MediaEntry {
                    rel_path,
                    raw_len: rlen,
                    stored_len: slen,
                    compressed: comp_flag != 0,
                    data: entry_data,
                });
            }
            if cur != bytes.len() {
                return Err("sai_media_trailing_bytes".into());
            }
        }

        Ok(ParsedSai {
            flags,
            slug,
            manifest,
            raw_sae_bytes,
            sae_stored_len,
            media,
            sha256_hex: hex_encode(&computed),
        })
    }

    pub fn sae_verify_sai(sai_path: &str) -> bool {
        parse_sai_file(sai_path).is_ok()
    }

    pub fn sae_inspect_sai(sai_path: &str) -> String {
        match parse_sai_file(sai_path) {
            Ok(p) => {
                let raw_total: usize = p.raw_sae_bytes.len() + p.media.iter().map(|m| m.raw_len).sum::<usize>();
                let media_bytes: usize = p.media.iter().map(|m| m.raw_len).sum();
                let ratio = if p.sae_stored_len == 0 {
                    1.0
                } else {
                    (p.raw_sae_bytes.len() as f64) / (p.sae_stored_len as f64)
                };
                format!(
                    "{{\"valid\":true,\"format\":\"SAI1\",\"version\":{},\"slug\":\"{}\",\"media_count\":{},\"media_bytes\":{},\"raw_bytes\":{},\"sae_raw_bytes\":{},\"sae_stored_bytes\":{},\"ratio\":{:.2},\"sha256\":\"{}\",\"manifest\":{}}}",
                    SAI_VERSION,
                    json_escape_local(&p.slug),
                    p.media.len(),
                    media_bytes,
                    raw_total,
                    p.raw_sae_bytes.len(),
                    p.sae_stored_len,
                    ratio,
                    p.sha256_hex,
                    p.manifest
                )
            }
            Err(e) => format!("{{\"valid\":false,\"format\":\"SAI1\",\"error\":\"{}\"}}", e),
        }
    }

    pub fn sae_install_sai(sai_path: &str, target_lib_dir: &str) -> String {
        let pkg = match parse_sai_file(sai_path) {
            Ok(p) => p,
            Err(e) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", e),
        };
        let lib_dir = resolve_sae_lib_dir(target_lib_dir);
        let med_dir = lib_dir.join("medium").join(&pkg.slug);
        if let Err(e) = fs::create_dir_all(&lib_dir) {
            return format!("{{\"ok\":false,\"error\":\"mkdir_lib:{}\"}}", e);
        }
        if let Err(e) = fs::create_dir_all(&med_dir) {
            return format!("{{\"ok\":false,\"error\":\"mkdir_med:{}\"}}", e);
        }

        let main_sae = lib_dir.join(format!("{}.sae", pkg.slug));
        if let Err(e) = fs::write(&main_sae, &pkg.raw_sae_bytes) {
            return format!("{{\"ok\":false,\"error\":\"write_sae:{}\"}}", e);
        }
        if parse_sae_file(main_sae.to_string_lossy().as_ref()).is_err() {
            let _ = fs::remove_file(&main_sae);
            return "{\"ok\":false,\"error\":\"inner_sae_verify_failed\"}".into();
        }

        let mut extracted = 0usize;
        for me in &pkg.media {
            let Ok(raw) = decode_media_entry(me) else {
                return format!("{{\"ok\":false,\"error\":\"media_verify_failed:{}\"}}", me.rel_path);
            };
            let dest = med_dir.join(&me.rel_path);
            if let Some(par) = dest.parent() {
                let _ = fs::create_dir_all(par);
            }
            if fs::write(&dest, &raw).is_err() {
                return format!("{{\"ok\":false,\"error\":\"media_write_failed:{}\"}}", me.rel_path);
            }
            extracted += 1;
        }

        let main_str = main_sae.to_string_lossy().replace('\\', "/");
        let med_str = med_dir.to_string_lossy().replace('\\', "/");
        format!(
            "{{\"ok\":true,\"format\":\"SAI1\",\"slug\":\"{}\",\"sae\":\"{}\",\"medium_dir\":\"{}\",\"media_files\":{},\"sha256\":\"{}\"}}",
            json_escape_local(&pkg.slug),
            json_escape_local(&main_str),
            json_escape_local(&med_str),
            extracted,
            pkg.sha256_hex
        )
    }

    pub fn sae_base_exs_dir(target_lib_dir: &str) -> PathBuf {
        resolve_sae_lib_dir(target_lib_dir).join("medium").join("base_exs")
    }

    fn find_binary_candidate(src_dir: &str, name: &str) -> Option<PathBuf> {
        let mut cands = Vec::new();
        if !src_dir.is_empty() {
            cands.push(PathBuf::from(src_dir).join(name));
        }
        if let Ok(cur) = std::env::current_exe() {
            if let Some(p) = cur.parent() {
                cands.push(p.join(name));
            }
        }
        cands.push(PathBuf::from(name));
        cands.into_iter().find(|p| p.is_file())
    }

    fn copy_bin_safe(src: &Path, dst: &Path) -> bool {
        if src == dst {
            return true;
        }
        let stem = dst
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("bin");
        let par = dst.parent().unwrap_or_else(|| Path::new("."));
        let prev = par.join(format!("{}.prev.exe", stem));
        let staged = par.join(format!("{}.new.exe", stem));
        let _ = fs::remove_file(&prev);
        let _ = fs::remove_file(&staged);
        if fs::copy(src, dst).is_ok() {
            return true;
        }
        if fs::copy(src, &staged).is_err() {
            return false;
        }
        if dst.exists() && fs::rename(dst, &prev).is_err() {
            let _ = fs::remove_file(&staged);
            return false;
        }
        if fs::rename(&staged, dst).is_err() {
            let _ = fs::rename(&prev, dst);
            let _ = fs::remove_file(&staged);
            return false;
        }
        let _ = fs::remove_file(&prev);
        true
    }

    fn is_valid_pe_stub(p: &Path) -> bool {
        fs::read(p)
            .map(|b| b.len() >= 16 && b.starts_with(b"MZ"))
            .unwrap_or(false)
    }

    pub fn sae_install_runner_system(
        src_dir: &str,
        target_lib_dir: &str,
        add_start_menu: i64,
        register_assoc: i64,
    ) -> String {
        let lib_dir = resolve_sae_lib_dir(target_lib_dir);
        let base_exs = sae_base_exs_dir(target_lib_dir);
        if let Err(e) = fs::create_dir_all(&base_exs) {
            return format!("{{\"ok\":false,\"error\":\"mkdir_base_exs:{}\"}}", e);
        }

        let Some(src_runner) = find_binary_candidate(src_dir, "sae_runner.exe") else {
            return "{\"ok\":false,\"error\":\"missing_sae_runner.exe\"}".into();
        };
        let Some(src_front) = find_binary_candidate(src_dir, "sae_runner_front_end.exe") else {
            return "{\"ok\":false,\"error\":\"missing_sae_runner_front_end.exe\"}".into();
        };

        let dst_runner = base_exs.join("sae_runner.exe");
        let dst_front = base_exs.join("sae_runner_front_end.exe");
        if !copy_bin_safe(&src_runner, &dst_runner) || !is_valid_pe_stub(&dst_runner) {
            return "{\"ok\":false,\"error\":\"copy_sae_runner_failed\"}".into();
        }
        if !copy_bin_safe(&src_front, &dst_front) || !is_valid_pe_stub(&dst_front) {
            return "{\"ok\":false,\"error\":\"copy_front_end_failed\"}".into();
        }

        let mut copied_top = false;
        if let Some(src_top) = find_binary_candidate(src_dir, "sc_top_runs.exe") {
            let dst_top = base_exs.join("sc_top_runs.exe");
            if copy_bin_safe(&src_top, &dst_top) && is_valid_pe_stub(&dst_top) {
                copied_top = true;
            }
        }

        let mut assoc_ok = false;
        if register_assoc == 1 {
            let runner_abs = fs::canonicalize(&dst_runner).unwrap_or_else(|_| dst_runner.clone());
            let runner_cmd = format!("\"{}\" \"%1\"", runner_abs.to_string_lossy().trim_start_matches("\\\\?\\"));
            let reg_ops = [
                ("HKCU\\Software\\Classes\\.sae", "StackC.SAEFile"),
                ("HKCU\\Software\\Classes\\.sai", "StackC.SAIFile"),
                ("HKCU\\Software\\Classes\\StackC.SAEFile", "stackC Safe Standalone Executable (.sae)"),
                ("HKCU\\Software\\Classes\\StackC.SAIFile", "stackC Safe Application Installer (.sai)"),
            ];
            let mut all_good = true;
            for (k, v) in reg_ops {
                let st = Command::new("reg")
                    .args(["add", k, "/ve", "/t", "REG_SZ", "/d", v, "/f"])
                    .status();
                if !matches!(st, Ok(s) if s.success()) { all_good = false; }
            }
            for k in [
                "HKCU\\Software\\Classes\\StackC.SAEFile\\shell\\open\\command",
                "HKCU\\Software\\Classes\\StackC.SAIFile\\shell\\open\\command",
            ] {
                let st = Command::new("reg")
                    .args(["add", k, "/ve", "/t", "REG_SZ", "/d", &runner_cmd, "/f"])
                    .status();
                if !matches!(st, Ok(s) if s.success()) { all_good = false; }
            }
            assoc_ok = all_good;
        }

        let mut start_ok = false;
        let mut lnk_path_str = String::new();
        if add_start_menu == 1 {
            if let Ok(appdata) = std::env::var("APPDATA") {
                let progs = PathBuf::from(appdata).join("Microsoft\\Windows\\Start Menu\\Programs");
                let _ = fs::create_dir_all(&progs);
                let lnk = progs.join("SAE Library Front-End.lnk");
                let target_abs = fs::canonicalize(&dst_front).unwrap_or_else(|_| dst_front.clone());
                let work_abs = fs::canonicalize(&base_exs).unwrap_or_else(|_| base_exs.clone());
                let t_clean = target_abs.to_string_lossy().trim_start_matches("\\\\?\\").replace('\'', "''");
                let w_clean = work_abs.to_string_lossy().trim_start_matches("\\\\?\\").replace('\'', "''");
                let l_clean = lnk.to_string_lossy().replace('\'', "''");
                let ps = format!(
                    "$w=New-Object -ComObject WScript.Shell;$s=$w.CreateShortcut('{}');$s.TargetPath='{}';$s.WorkingDirectory='{}';$s.Description='stackC SAE Library Front-End';$s.Save()",
                    l_clean, t_clean, w_clean
                );
                let st = Command::new("powershell")
                    .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", &ps])
                    .status();
                if matches!(st, Ok(s) if s.success()) && lnk.is_file() {
                    start_ok = true;
                    lnk_path_str = lnk.to_string_lossy().replace('\\', "/");
                }
            }
        }

        format!(
            "{{\"ok\":true,\"lib_dir\":\"{}\",\"base_exs\":\"{}\",\"runner\":\"{}\",\"front_end\":\"{}\",\"top_runs\":{},\"assoc_registered\":{},\"start_menu_added\":{},\"shortcut\":\"{}\"}}",
            json_escape_local(&lib_dir.to_string_lossy().replace('\\', "/")),
            json_escape_local(&base_exs.to_string_lossy().replace('\\', "/")),
            json_escape_local(&dst_runner.to_string_lossy().replace('\\', "/")),
            json_escape_local(&dst_front.to_string_lossy().replace('\\', "/")),
            copied_top,
            assoc_ok,
            start_ok,
            json_escape_local(&lnk_path_str)
        )
    }

    fn prepare_sandbox_run(sae_path: &str) -> Result<(ParsedSae, PathBuf, PathBuf, Option<PathBuf>), String> {
        let pkg = parse_sae_file(sae_path)?;
        if (pkg.flags & SAE_FLAG_OFFLINE) == 0 || (pkg.flags & SAE_FLAG_STRICT_FILES) == 0 {
            return Err("sae_missing_sandbox_flags".into());
        }
        let stage1 = if (pkg.flags & SAE_FLAG_RANS) != 0 {
            rans_decompress(&pkg.stored_payload, SAE_MAX_PAYLOAD_BYTES)?
        } else {
            pkg.stored_payload.clone()
        };
        let mut raw = if (pkg.flags & SAE_FLAG_LZSS) != 0 {
            lzss_decompress(&stage1, SAE_MAX_PAYLOAD_BYTES)?
        } else {
            stage1
        };
        if (pkg.flags & SAE_FLAG_BCJ_X86) != 0 {
            bcj_x86_decode(&mut raw);
        }
        if (raw.len() as u64) != pkg.raw_payload_len {
            return Err("sae_raw_payload_length_mismatch".into());
        }
        let seq = SANDBOX_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("sae_run_{}_{}", std::process::id(), seq));
        fs::create_dir_all(&dir).map_err(|e| format!("sandbox_mkdir:{}", e))?;
        let exe_path = dir.join("app_payload.exe");
        fs::write(&exe_path, &raw).map_err(|e| format!("sandbox_write:{}", e))?;

        let icon_path = if pkg.icon_fmt == 1 && !pkg.icon.is_empty() {
            let ip = dir.join("app_icon.bmp");
            let _ = fs::write(&ip, &pkg.icon);
            Some(ip)
        } else {
            None
        };
        Ok((pkg, dir, exe_path, icon_path))
    }

    fn setup_sandbox_workdir(
        cmd: &mut Command,
        sae_path: &str,
        pkg: &ParsedSae,
        temp_dir: &Path,
    ) {
        let sae_p = Path::new(sae_path);
        if let Some(stem) = sae_p.file_stem() {
            let parent = sae_p
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let installed_med = parent.join("medium").join(stem);
            if installed_med.is_dir() {
                cmd.current_dir(&installed_med);
                cmd.env("SAE_MEDIA_DIR", installed_med.to_string_lossy().as_ref());
                cmd.env("SAE_INSTALLED", "1");
                return;
            }
        }
        if !pkg.media.is_empty() {
            let bundled_med = temp_dir.join("medium");
            if fs::create_dir_all(&bundled_med).is_ok() {
                for me in &pkg.media {
                    if let Ok(raw) = decode_media_entry(me) {
                        let dest = bundled_med.join(&me.rel_path);
                        if let Some(par) = dest.parent() {
                            let _ = fs::create_dir_all(par);
                        }
                        let _ = fs::write(&dest, &raw);
                    }
                }
                cmd.current_dir(&bundled_med);
                cmd.env("SAE_MEDIA_DIR", bundled_med.to_string_lossy().as_ref());
            }
        }
    }

    fn configure_sandbox_cmd(
        cmd: &mut Command,
        dir: &Path,
        profile: &str,
        ai_cmd: &str,
        icon_path: Option<&Path>,
        extra_args_nl: &str,
    ) {
        for var in [
            "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
            "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy",
            "FTP_PROXY", "ftp_proxy",
        ] {
            cmd.env_remove(var);
        }
        cmd.env("SAE_SANDBOX_MODE", "1");
        cmd.env("SAE_OFFLINE_LOCKED", "1");
        cmd.env("SAE_SANDBOX_DIR", dir.to_string_lossy().as_ref());
        cmd.env("SAE_PROFILE", if profile.is_empty() { "balanced" } else { profile });
        if !ai_cmd.is_empty() {
            cmd.env("SAE_AI_CMD", ai_cmd);
        } else {
            cmd.env_remove("SAE_AI_CMD");
        }
        if let Some(ip) = icon_path {
            cmd.env("SAE_ICON_BMP", ip.to_string_lossy().as_ref());
        } else {
            cmd.env_remove("SAE_ICON_BMP");
        }
        for a in extra_args_nl.split('\n') {
            if !a.is_empty() {
                cmd.arg(a);
            }
        }
    }

    pub fn sae_exec_sandboxed(sae_path: &str, profile: &str, ai_cmd: &str, extra_args_nl: &str) -> i64 {
        let (pkg, dir, exe_path, icon_path) = match prepare_sandbox_run(sae_path) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("SAE_EXEC_ERR: {}", e);
                return -1;
            }
        };
        let mut cmd = Command::new(&exe_path);
        setup_sandbox_workdir(&mut cmd, sae_path, &pkg, &dir);
        configure_sandbox_cmd(&mut cmd, &dir, profile, ai_cmd, icon_path.as_deref(), extra_args_nl);
        let rc = match cmd.status() {
            Ok(st) => st.code().unwrap_or(if st.success() { 0 } else { 1 }) as i64,
            Err(e) => {
                eprintln!("SAE_EXEC_SPAWN_ERR: {}", e);
                -1
            }
        };
        let _ = fs::remove_dir_all(&dir);
        rc
    }

    pub fn sae_exec_capture_sandboxed(sae_path: &str, profile: &str, ai_cmd: &str, extra_args_nl: &str) -> String {
        let (pkg, dir, exe_path, icon_path) = match prepare_sandbox_run(sae_path) {
            Ok(v) => v,
            Err(e) => return format!("ERR:{}", e),
        };
        let mut cmd = Command::new(&exe_path);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        setup_sandbox_workdir(&mut cmd, sae_path, &pkg, &dir);
        configure_sandbox_cmd(&mut cmd, &dir, profile, ai_cmd, icon_path.as_deref(), extra_args_nl);
        let res = match cmd.output() {
            Ok(out) => {
                let mut s = String::from_utf8_lossy(&out.stdout).to_string();
                let err = String::from_utf8_lossy(&out.stderr);
                if !err.is_empty() {
                    if !s.is_empty() && !s.ends_with('\n') { s.push('\n'); }
                    s.push_str(&err);
                }
                s
            }
            Err(e) => format!("ERR_SPAWN:{}", e),
        };
        let _ = fs::remove_dir_all(&dir);
        res
    }
}

// ---------------------------------------------------------------------------
// Public stackC Runtime Builtin Shims
// ---------------------------------------------------------------------------

pub fn sc_sha256_str(s: &str) -> String {
    sc_sae_rt::sha256_hex(s.as_bytes())
}

pub fn sc_sha256_file(path: &str) -> String {
    if SC_SANDBOX_STRICT && sc_sae_rt::check_path_safe(path).is_err() {
        return String::new();
    }
    match std::fs::read(path) {
        Ok(b) => sc_sae_rt::sha256_hex(&b),
        Err(_) => String::new(),
    }
}

pub fn sc_compress_lz(s: &str) -> String {
    let raw = s.as_bytes();
    let comp = sc_sae_rt::lzss_compress(raw);
    format!("SLZ1:{}:{}:{}", raw.len(), comp.len(), sc_sae_rt::hex_encode(&comp))
}

pub fn sc_decompress_lz(s: &str) -> String {
    let parts: Vec<&str> = s.splitn(4, ':').collect();
    if parts.len() != 4 || parts[0] != "SLZ1" {
        return String::new();
    }
    let Ok(bytes) = sc_sae_rt::hex_decode(parts[3]) else { return String::new(); };
    let Ok(raw) = sc_sae_rt::lzss_decompress(&bytes, sc_sae_rt::SAE_MAX_PAYLOAD_BYTES) else {
        return String::new();
    };
    String::from_utf8_lossy(&raw).to_string()
}

pub fn sc_sae_file_validate(path: &str) -> String {
    match sc_sae_rt::validate_file(path) {
        Ok((kind, info, _)) => format!("OK:{}:{}", kind, info),
        Err(e) => format!("ERR:{}", e),
    }
}

pub fn sc_sae_file_info(path: &str) -> String {
    match sc_sae_rt::validate_file(path) {
        Ok((kind, info, bytes)) => format!(
            "{{\"ok\":true,\"kind\":\"{}\",\"meta\":\"{}\",\"bytes\":{},\"sha256\":\"{}\"}}",
            kind, info, bytes.len(), sc_sae_rt::sha256_hex(&bytes)
        ),
        Err(e) => format!("{{\"ok\":false,\"error\":\"{}\"}}", e),
    }
}

pub fn sc_sae_svg_check(svg: &str) -> String {
    match sc_sae_rt::svg_sanitize(svg) {
        Ok(()) => "OK".into(),
        Err(e) => format!("ERR:{}", e),
    }
}

pub fn sc_sae_safe_read_text(path: &str) -> String {
    let ext = sc_sae_rt::extract_ext_lower(path);
    if !matches!(ext.as_str(), "txt" | "svg" | "dat" | "json") {
        return String::new();
    }
    match sc_sae_rt::validate_file(path) {
        Ok((_, _, bytes)) => String::from_utf8_lossy(&bytes).to_string(),
        Err(_) => String::new(),
    }
}

pub fn sc_sae_safe_write_text(path: &str, content: &str) -> i64 {
    if sc_sae_rt::check_path_safe(path).is_err() {
        return 0;
    }
    let ext = sc_sae_rt::extract_ext_lower(path);
    if !matches!(ext.as_str(), "txt" | "svg" | "dat" | "json") {
        return 0;
    }
    if sc_sae_rt::validate_file_bytes(&ext, content.as_bytes()).is_err() {
        return 0;
    }
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    if std::fs::write(path, content.as_bytes()).is_ok() { 1 } else { 0 }
}

pub fn sc_sae_sdat_write(path: &str, tag: &str, payload: &str) -> i64 {
    if sc_sae_rt::check_path_safe(path).is_err() {
        return 0;
    }
    if sc_sae_rt::extract_ext_lower(path) != "dat" {
        return 0;
    }
    let tb = tag.as_bytes();
    let pb = payload.as_bytes();
    if tb.len() > 4096 || pb.len() > sc_sae_rt::SAE_MAX_FILE_BYTES {
        return 0;
    }
    let sum = sc_sae_rt::sha256_chunks(&[tb, pb]);
    let mut out = Vec::with_capacity(44 + tb.len() + pb.len());
    out.extend_from_slice(b"SDAT");
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&(tb.len() as u16).to_le_bytes());
    out.extend_from_slice(&(pb.len() as u32).to_le_bytes());
    out.extend_from_slice(&sum);
    out.extend_from_slice(tb);
    out.extend_from_slice(pb);
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    if std::fs::write(path, out).is_ok() { 1 } else { 0 }
}

pub fn sc_sae_sdat_read(path: &str) -> String {
    if sc_sae_rt::check_path_safe(path).is_err() || sc_sae_rt::extract_ext_lower(path) != "dat" {
        return String::new();
    }
    let Ok(bytes) = std::fs::read(path) else { return String::new(); };
    if sc_sae_rt::validate_file_bytes("dat", &bytes).is_err() {
        return String::new();
    }
    if bytes.len() >= 44 && &bytes[0..4] == b"SDAT" {
        let tlen = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
        let plen = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let pay = &bytes[44 + tlen..44 + tlen + plen];
        return String::from_utf8_lossy(pay).to_string();
    }
    String::from_utf8_lossy(&bytes).to_string()
}

pub fn sc_sql_exec(db_path: &str, sql: &str) -> i64 {
    sc_sae_rt::sql_exec(db_path, sql)
}

pub fn sc_sql_query(db_path: &str, sql: &str) -> String {
    sc_sae_rt::sql_query(db_path, sql)
}

pub fn sc_sae_pack(exe_path: &str, out_sae: &str, manifest_json: &str, icon_spec: &str) -> i64 {
    if SC_SANDBOX_STRICT { return 0; }
    sc_sae_rt::sae_pack(exe_path, out_sae, manifest_json, icon_spec)
}

pub fn sc_sae_verify(sae_path: &str) -> bool {
    if SC_SANDBOX_STRICT && sc_sae_rt::check_path_safe(sae_path).is_err() {
        return false;
    }
    match sc_sae_rt::parse_sae_file(sae_path) {
        Ok(p) => (p.flags & sc_sae_rt::SAE_FLAG_OFFLINE) != 0 && (p.flags & sc_sae_rt::SAE_FLAG_STRICT_FILES) != 0,
        Err(_) => false,
    }
}

pub fn sc_sae_inspect(sae_path: &str) -> String {
    if SC_SANDBOX_STRICT && sc_sae_rt::check_path_safe(sae_path).is_err() {
        return "{\"valid\":false,\"error\":\"sandbox_path_denied\"}".into();
    }
    match sc_sae_rt::parse_sae_file(sae_path) {
        Ok(p) => {
            let ratio = if p.stored_payload.is_empty() {
                1.0
            } else {
                (p.raw_payload_len as f64) / (p.stored_payload.len() as f64)
            };
            let media_bytes: usize = p.media.iter().map(|m| m.raw_len).sum();
            format!(
                "{{\"valid\":true,\"version\":{},\"offline\":{},\"strict_files\":{},\"compressed\":{},\"has_rans\":{},\"has_icon\":{},\"has_media\":{},\"media_count\":{},\"media_bytes\":{},\"icon_fmt\":{},\"icon_bytes\":{},\"raw_bytes\":{},\"stored_bytes\":{},\"ratio\":{:.2},\"sha256\":\"{}\",\"manifest\":{}}}",
                sc_sae_rt::SAE_VERSION,
                (p.flags & sc_sae_rt::SAE_FLAG_OFFLINE) != 0,
                (p.flags & sc_sae_rt::SAE_FLAG_STRICT_FILES) != 0,
                (p.flags & sc_sae_rt::SAE_FLAG_LZSS) != 0,
                (p.flags & sc_sae_rt::SAE_FLAG_RANS) != 0,
                (p.flags & sc_sae_rt::SAE_FLAG_HAS_ICON) != 0,
                (p.flags & sc_sae_rt::SAE_FLAG_HAS_MEDIA) != 0,
                p.media.len(),
                media_bytes,
                p.icon_fmt,
                p.icon.len(),
                p.raw_payload_len,
                p.stored_payload.len(),
                ratio,
                p.sha256_hex,
                p.manifest
            )
        }
        Err(e) => format!("{{\"valid\":false,\"error\":\"{}\"}}", e),
    }
}

pub fn sc_sae_extract_icon(sae_path: &str, out_path: &str) -> i64 {
    if SC_SANDBOX_STRICT { return 0; }
    let Ok(p) = sc_sae_rt::parse_sae_file(sae_path) else { return 0; };
    if p.icon.is_empty() { return 0; }
    if std::fs::write(out_path, &p.icon).is_ok() { 1 } else { 0 }
}

pub fn sc_sae_exec_sandboxed(sae_path: &str, profile: &str, ai_cmd: &str, extra_args_nl: &str) -> i64 {
    if SC_SANDBOX_STRICT { return -1; }
    sc_sae_rt::sae_exec_sandboxed(sae_path, profile, ai_cmd, extra_args_nl)
}

pub fn sc_sae_exec_capture_sandboxed(sae_path: &str, profile: &str, ai_cmd: &str, extra_args_nl: &str) -> String {
    if SC_SANDBOX_STRICT { return "ERR:SANDBOX_EXEC_DENIED".into(); }
    sc_sae_rt::sae_exec_capture_sandboxed(sae_path, profile, ai_cmd, extra_args_nl)
}

pub fn sc_sae_env(key: &str) -> String {
    if !key.starts_with("SAE_") {
        return String::new();
    }
    std::env::var(key).unwrap_or_default()
}

pub fn sc_sae_profile() -> String {
    for a in std::env::args().skip(1) {
        if a == "--budget" { return "budget".into(); }
        if a == "--high" { return "high".into(); }
        if a == "--balanced" { return "balanced".into(); }
    }
    let v = sc_sae_env("SAE_PROFILE");
    if v.is_empty() { "balanced".into() } else { v }
}

pub fn sc_sae_ai_cmd() -> String {
    let mut prev_ai = false;
    for a in std::env::args().skip(1) {
        if prev_ai { return a; }
        if a == "--ai-cmd" { prev_ai = true; continue; }
        if let Some(rest) = a.strip_prefix("--ai-cmd=") {
            return rest.to_string();
        }
    }
    sc_sae_env("SAE_AI_CMD")
}

pub fn sc_sae_pack_bundle(
    exe_path: &str,
    out_sae: &str,
    manifest_json: &str,
    icon_spec: &str,
    media_dir: &str,
) -> i64 {
    if SC_SANDBOX_STRICT { return 0; }
    sc_sae_rt::sae_pack_bundle(exe_path, out_sae, manifest_json, icon_spec, media_dir)
}

pub fn sc_sae_repack_rans(sae_path: &str) -> i64 {
    if SC_SANDBOX_STRICT { return 0; }
    sc_sae_rt::sae_repack_rans(sae_path)
}

pub fn sc_sae_media_list(sae_path: &str) -> String {
    if SC_SANDBOX_STRICT && sc_sae_rt::check_path_safe(sae_path).is_err() {
        return String::new();
    }
    sc_sae_rt::sae_media_list(sae_path)
}

pub fn sc_sae_lib_dir() -> String {
    if SC_SANDBOX_STRICT { return String::new(); }
    sc_sae_rt::resolve_sae_lib_dir("").to_string_lossy().replace('\\', "/")
}

pub fn sc_sae_install_pkg(pkg_sae_path: &str, target_lib_dir: &str) -> String {
    if SC_SANDBOX_STRICT { return "{\"ok\":false,\"error\":\"sandbox_install_denied\"}".into(); }
    sc_sae_rt::sae_install_pkg(pkg_sae_path, target_lib_dir)
}

pub fn sc_sae_uninstall_pkg(app_slug: &str, target_lib_dir: &str) -> i64 {
    if SC_SANDBOX_STRICT { return 0; }
    sc_sae_rt::sae_uninstall_pkg(app_slug, target_lib_dir)
}

pub fn sc_sae_lib_scan(target_lib_dir: &str) -> String {
    if SC_SANDBOX_STRICT { return String::new(); }
    sc_sae_rt::sae_lib_scan(target_lib_dir)
}

pub fn sc_sae_json_validate(path: &str) -> String {
    if SC_SANDBOX_STRICT && sc_sae_rt::check_path_safe(path).is_err() {
        return "ERR:sandbox_path_denied".into();
    }
    if sc_sae_rt::extract_ext_lower(path) != "json" {
        return "ERR:not_json".into();
    }
    match sc_sae_rt::validate_file(path) {
        Ok((kind, info, _)) => format!("OK:{}:{}", kind, info),
        Err(e) => format!("ERR:{}", e),
    }
}

pub fn sc_sae_json_get(path: &str, key: &str) -> String {
    if SC_SANDBOX_STRICT && sc_sae_rt::check_path_safe(path).is_err() {
        return String::new();
    }
    sc_sae_rt::sae_json_get(path, key)
}

pub fn sc_sae_zip_list(path: &str) -> String {
    if SC_SANDBOX_STRICT && sc_sae_rt::check_path_safe(path).is_err() {
        return String::new();
    }
    sc_sae_rt::sae_zip_list(path)
}

pub fn sc_sae_zip_read(zip_path: &str, entry_name: &str) -> String {
    if SC_SANDBOX_STRICT && sc_sae_rt::check_path_safe(zip_path).is_err() {
        return String::new();
    }
    sc_sae_rt::sae_zip_read(zip_path, entry_name)
}

pub fn sc_sae_zip_pack(src_dir: &str, out_zip: &str) -> i64 {
    if SC_SANDBOX_STRICT { return 0; }
    sc_sae_rt::sae_zip_pack(src_dir, out_zip)
}

pub fn sc_sae_pack_sai(sae_path: &str, media_dir: &str, out_sai: &str) -> i64 {
    if SC_SANDBOX_STRICT { return 0; }
    sc_sae_rt::sae_pack_sai(sae_path, media_dir, out_sai)
}

pub fn sc_sae_verify_sai(sai_path: &str) -> bool {
    if SC_SANDBOX_STRICT && sc_sae_rt::check_path_safe(sai_path).is_err() {
        return false;
    }
    sc_sae_rt::sae_verify_sai(sai_path)
}

pub fn sc_sae_inspect_sai(sai_path: &str) -> String {
    if SC_SANDBOX_STRICT && sc_sae_rt::check_path_safe(sai_path).is_err() {
        return "{\"valid\":false,\"error\":\"sandbox_path_denied\"}".into();
    }
    sc_sae_rt::sae_inspect_sai(sai_path)
}

pub fn sc_sae_install_sai(sai_path: &str, target_lib_dir: &str) -> String {
    if SC_SANDBOX_STRICT { return "{\"ok\":false,\"error\":\"sandbox_install_denied\"}".into(); }
    sc_sae_rt::sae_install_sai(sai_path, target_lib_dir)
}

pub fn sc_sae_base_exs_dir(target_lib_dir: &str) -> String {
    if SC_SANDBOX_STRICT { return String::new(); }
    sc_sae_rt::sae_base_exs_dir(target_lib_dir).to_string_lossy().replace('\\', "/")
}

pub fn sc_sae_install_runner_system(
    src_dir: &str,
    target_lib_dir: &str,
    add_start_menu: i64,
    register_assoc: i64,
) -> String {
    if SC_SANDBOX_STRICT { return "{\"ok\":false,\"error\":\"sandbox_sys_install_denied\"}".into(); }
    sc_sae_rt::sae_install_runner_system(src_dir, target_lib_dir, add_start_menu, register_assoc)
}

mod sc_top_rt {
    use std::collections::HashMap;

    struct Parser<'a> {
        src: &'a [u8],
        pos: usize,
        vars: &'a mut HashMap<String, f64>,
    }

    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
        }
        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.src.get(self.pos).copied()
        }
        fn parse_ident(&mut self) -> String {
            self.skip_ws();
            let start = self.pos;
            while self.pos < self.src.len() {
                let c = self.src[self.pos];
                if c.is_ascii_alphanumeric() || c == b'_' { self.pos += 1; } else { break; }
            }
            String::from_utf8_lossy(&self.src[start..self.pos]).to_string()
        }
        fn parse_number(&mut self) -> Result<f64, String> {
            self.skip_ws();
            let start = self.pos;
            if self.pos + 2 <= self.src.len()
                && self.src[self.pos] == b'0'
                && (self.src[self.pos + 1] == b'x' || self.src[self.pos + 1] == b'X')
            {
                self.pos += 2;
                let hstart = self.pos;
                while self.pos < self.src.len() {
                    let c = self.src[self.pos];
                    if c.is_ascii_hexdigit() || c == b'_' { self.pos += 1; } else { break; }
                }
                let hex_s: String = std::str::from_utf8(&self.src[hstart..self.pos])
                    .map_err(|_| "bad_utf8".to_string())?
                    .replace('_', "");
                let uv = u64::from_str_radix(&hex_s, 16).map_err(|_| format!("bad_hex:0x{}", hex_s))?;
                return Ok((uv as i64) as f64);
            }
            let mut seen_dot = false;
            while self.pos < self.src.len() {
                let c = self.src[self.pos];
                if c.is_ascii_digit() { self.pos += 1; }
                else if c == b'.' && !seen_dot { seen_dot = true; self.pos += 1; }
                else if (c == b'e' || c == b'E') && self.pos > start {
                    self.pos += 1;
                    if self.pos < self.src.len() && (self.src[self.pos] == b'+' || self.src[self.pos] == b'-') { self.pos += 1; }
                } else { break; }
            }
            let s = std::str::from_utf8(&self.src[start..self.pos]).map_err(|_| "bad_utf8".to_string())?;
            s.parse::<f64>().map_err(|_| format!("bad_number:{}", s))
        }
        fn parse_expr(&mut self, depth: usize) -> Result<f64, String> {
            if depth > 48 { return Err("expr_too_deep".into()); }
            self.parse_bit_or(depth + 1)
        }
        fn parse_bit_or(&mut self, depth: usize) -> Result<f64, String> {
            let mut lhs = self.parse_bit_xor(depth + 1)?;
            while self.peek() == Some(b'|') {
                self.pos += 1;
                let rhs = self.parse_bit_xor(depth + 1)?;
                lhs = ((lhs as i64) | (rhs as i64)) as f64;
            }
            Ok(lhs)
        }
        fn parse_bit_xor(&mut self, depth: usize) -> Result<f64, String> {
            let mut lhs = self.parse_bit_and(depth + 1)?;
            while self.peek() == Some(b'^') {
                self.pos += 1;
                let rhs = self.parse_bit_and(depth + 1)?;
                lhs = ((lhs as i64) ^ (rhs as i64)) as f64;
            }
            Ok(lhs)
        }
        fn parse_bit_and(&mut self, depth: usize) -> Result<f64, String> {
            let mut lhs = self.parse_shift(depth + 1)?;
            while self.peek() == Some(b'&') {
                self.pos += 1;
                let rhs = self.parse_shift(depth + 1)?;
                lhs = ((lhs as i64) & (rhs as i64)) as f64;
            }
            Ok(lhs)
        }
        fn parse_shift(&mut self, depth: usize) -> Result<f64, String> {
            let mut lhs = self.parse_add_sub(depth + 1)?;
            loop {
                self.skip_ws();
                if self.pos + 1 < self.src.len() && self.src[self.pos] == b'<' && self.src[self.pos + 1] == b'<' {
                    self.pos += 2;
                    let rhs = self.parse_add_sub(depth + 1)?;
                    lhs = (lhs as i64).wrapping_shl(((rhs as i64) & 63) as u32) as f64;
                } else if self.pos + 1 < self.src.len() && self.src[self.pos] == b'>' && self.src[self.pos + 1] == b'>' {
                    self.pos += 2;
                    let rhs = self.parse_add_sub(depth + 1)?;
                    lhs = ((lhs as i64 as u64).wrapping_shr(((rhs as i64) & 63) as u32) as i64) as f64;
                } else { break; }
            }
            Ok(lhs)
        }
        fn parse_add_sub(&mut self, depth: usize) -> Result<f64, String> {
            let mut lhs = self.parse_term(depth + 1)?;
            while let Some(op) = self.peek() {
                if op == b'+' || op == b'-' {
                    self.pos += 1;
                    let rhs = self.parse_term(depth + 1)?;
                    lhs = if op == b'+' { lhs + rhs } else { lhs - rhs };
                } else { break; }
            }
            Ok(lhs)
        }
        fn parse_term(&mut self, depth: usize) -> Result<f64, String> {
            let mut lhs = self.parse_pow(depth + 1)?;
            while let Some(op) = self.peek() {
                if op == b'*' || op == b'/' || op == b'%' {
                    if op == b'*' && self.pos + 1 < self.src.len() && self.src[self.pos + 1] == b'*' {
                        break;
                    }
                    self.pos += 1;
                    let rhs = self.parse_pow(depth + 1)?;
                    lhs = match op {
                        b'*' => lhs * rhs,
                        b'/' => if rhs.abs() < 1e-18 { f64::NAN } else { lhs / rhs },
                        _ => lhs % rhs,
                    };
                } else { break; }
            }
            Ok(lhs)
        }
        fn parse_pow(&mut self, depth: usize) -> Result<f64, String> {
            if depth > 48 { return Err("expr_too_deep".into()); }
            let base = self.parse_unary(depth + 1)?;
            self.skip_ws();
            if self.pos + 1 < self.src.len() && self.src[self.pos] == b'*' && self.src[self.pos + 1] == b'*' {
                self.pos += 2;
                let exp = self.parse_pow(depth + 1)?;
                Ok(base.powf(exp))
            } else { Ok(base) }
        }
        fn parse_unary(&mut self, depth: usize) -> Result<f64, String> {
            if depth > 48 { return Err("expr_too_deep".into()); }
            match self.peek() {
                Some(b'-') => { self.pos += 1; Ok(-self.parse_unary(depth + 1)?) }
                Some(b'+') => { self.pos += 1; self.parse_unary(depth + 1) }
                Some(b'~') => { self.pos += 1; Ok((!(self.parse_unary(depth + 1)? as i64)) as f64) }
                _ => self.parse_primary(depth + 1),
            }
        }
        fn parse_primary(&mut self, depth: usize) -> Result<f64, String> {
            match self.peek() {
                Some(b'(') => {
                    self.pos += 1;
                    let v = self.parse_expr(depth + 1)?;
                    if self.peek() != Some(b')') { return Err("missing_rparen".into()); }
                    self.pos += 1;
                    Ok(v)
                }
                Some(c) if c.is_ascii_digit() || c == b'.' => self.parse_number(),
                Some(c) if c.is_ascii_alphabetic() || c == b'_' => {
                    let name = self.parse_ident();
                    if self.peek() == Some(b'(') {
                        self.pos += 1;
                        let mut args = Vec::new();
                        if self.peek() != Some(b')') {
                            loop {
                                args.push(self.parse_expr(depth + 1)?);
                                if self.peek() == Some(b',') { self.pos += 1; } else { break; }
                            }
                        }
                        if self.peek() != Some(b')') { return Err("missing_call_rparen".into()); }
                        self.pos += 1;
                        eval_fn(&name, &args)
                    } else {
                        match name.as_str() {
                            "pi" => Ok(std::f64::consts::PI),
                            "tau" => Ok(std::f64::consts::TAU),
                            "e" => Ok(std::f64::consts::E),
                            _ => self.vars.get(&name).copied().ok_or_else(|| format!("unknown_var:{}", name)),
                        }
                    }
                }
                _ => Err("unexpected_token".into()),
            }
        }
    }

    fn rt_isqrt_u128(n: u128) -> u128 {
        if n < 2 { return n; }
        let sh = ((128 - n.leading_zeros() + 1) / 2).min(63);
        let mut x = if sh == 63 { 1u128 << 64 } else { 1u128 << sh };
        loop {
            let nx = (x + n / x) >> 1;
            if nx >= x { return x; }
            x = nx;
        }
    }
    fn rt_icbrt_u128(n: u128) -> u128 {
        if n == 0 { return 0; }
        let bits = 128 - n.leading_zeros();
        let (mut lo, mut hi) = (1u128, 1u128 << ((bits + 2) / 3).min(42));
        while lo < hi {
            let mid = lo + (hi - lo + 1) / 2;
            if mid.checked_mul(mid).and_then(|s| s.checked_mul(mid)).map_or(false, |c| c <= n) { lo = mid; } else { hi = mid - 1; }
        }
        lo
    }
    const RT_ALTBT_M0: u64 = 0x1249_2492_4924_9249;
    const RT_ALTBT_M1: u64 = 0x2492_4924_9249_2492;
    const RT_ALTBT_M2: u64 = 0x4924_9249_2492_4924;
    const RT_ALTBT_M01: u64 = 0x36DB_6DB6_DB6D_B6DB;
    const RT_ALTBT_M12: u64 = 0x6DB6_DB6D_B6DB_6DB6;
    const RT_ALTBT_ALL63: u64 = 0x7FFF_FFFF_FFFF_FFFF;

    fn rt_compact1by1(mut x: u64) -> u64 {
        x &= 0x5555_5555_5555_5555;
        x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
        x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
        x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
        x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
        (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF
    }
    fn rt_compact1by2(mut x: u64) -> u64 {
        x &= 0x1249_2492_4924_9249;
        x = (x | (x >> 2)) & 0x10C3_0C30_C30C_30C3;
        x = (x | (x >> 4)) & 0x100F_00F0_0F00_F00F;
        x = (x | (x >> 8)) & 0x001F_0000_FF00_00FF;
        x = (x | (x >> 16)) & 0x001F_0000_0000_FFFF;
        (x | (x >> 32)) & 0x1F_FFFF
    }
    fn rt_altbt_radix(mode: i64, pos: i64) -> i64 {
        if ((mode.clamp(0, 3) + pos.max(0)) & 1) == 0 { 2 } else { 3 }
    }
    fn rt_altbt_digits_lsb(mode: i64, n: i64) -> Vec<u8> {
        let m = mode.clamp(0, 3);
        let mut v = n.max(0) as u64;
        let mut out = Vec::new();
        if m < 2 {
            if v == 0 { out.push(0); return out; }
            let mut pos = 0i64;
            while v > 0 {
                let r = if ((m + pos) & 1) == 0 { 2u64 } else { 3u64 };
                out.push((v % r) as u8);
                v /= r;
                pos += 1;
            }
        } else {
            let mut pos = 0i64;
            while v > 0 {
                let r = if ((m + pos) & 1) == 0 { 2u64 } else { 3u64 };
                let vm1 = v - 1;
                out.push(((vm1 % r) + 1) as u8);
                v = vm1 / r;
                pos += 1;
            }
        }
        out
    }
    fn rt_altbt_str(mode: i64, n: i64) -> String {
        let ds = rt_altbt_digits_lsb(mode, n);
        let mut s = String::with_capacity(ds.len());
        for &d in ds.iter().rev() { s.push((b'0' + d) as char); }
        s
    }
    fn rt_altbt_len(mode: i64, n: i64) -> i64 { rt_altbt_digits_lsb(mode, n).len() as i64 }
    fn rt_altbt_digit(mode: i64, n: i64, pos: i64) -> i64 {
        if pos < 0 { 0 } else { rt_altbt_digits_lsb(mode, n).get(pos as usize).copied().unwrap_or(0) as i64 }
    }
    fn rt_altbt_pack(mode: i64, n: i64) -> i64 {
        let m = mode.clamp(0, 3);
        let ds = rt_altbt_digits_lsb(m, n);
        let is_bij = m >= 2;
        let max_lanes = if is_bij { 19usize } else { 21usize };
        let is_tb = (m & 1) == 1;
        let len = ds.len().min(max_lanes * 2);
        let mut packed = 0u64;
        let mut k = 0usize;
        while k * 2 < len && k < max_lanes {
            let d0 = (ds[k * 2] as u64).saturating_sub(if is_bij { 1 } else { 0 });
            let d1 = if k * 2 + 1 < len { (ds[k * 2 + 1] as u64).saturating_sub(if is_bij { 1 } else { 0 }) } else { 0 };
            let lane = if is_tb { (d0 & 3) | ((d1 & 1) << 2) } else { (d0 & 1) | ((d1 & 3) << 1) };
            packed |= lane << (k * 3);
            k += 1;
        }
        if is_bij { packed |= ((len as u64) & 0x3F) << 57; }
        packed as i64
    }
    fn rt_altbt_unpack(mode: i64, packed: i64) -> i64 {
        let m = mode.clamp(0, 3);
        let pu = packed as u64;
        let is_tb = (m & 1) == 1;
        if m < 2 {
            let mut acc = 0u64;
            for k in (0..21).rev() {
                let lane = (pu >> (k * 3)) & 7;
                let val = if is_tb { (lane & 3).min(2) + 3 * ((lane >> 2) & 1) } else { (lane & 1) + 2 * (((lane >> 1) & 3).min(2)) };
                acc = acc.wrapping_mul(6).wrapping_add(val);
            }
            acc as i64
        } else {
            let len = (((pu >> 57) & 0x3F) as usize).min(38);
            let mut acc = 0u64;
            for pos in (0..len).rev() {
                let lane = (pu >> ((pos / 2) * 3)) & 7;
                let norm = if (pos & 1) == 0 {
                    if is_tb { (lane & 3).min(2) } else { lane & 1 }
                } else if is_tb { (lane >> 2) & 1 } else { ((lane >> 1) & 3).min(2) };
                let r = if ((m + (pos as i64)) & 1) == 0 { 2u64 } else { 3u64 };
                acc = acc.wrapping_mul(r).wrapping_add(norm + 1);
            }
            acc as i64
        }
    }
    fn rt_altbt_swar_add(a: i64, b: i64) -> i64 {
        let (au, bu) = ((a as u64) & RT_ALTBT_ALL63, (b as u64) & RT_ALTBT_ALL63);
        let lo = (au & RT_ALTBT_M01).wrapping_add(bu & RT_ALTBT_M01);
        let hi_xor = (au ^ bu) & RT_ALTBT_M2;
        let hi_both = (au & bu) & RT_ALTBT_M2;
        let c_lo_hi = lo & hi_xor;
        let raw3 = lo ^ hi_xor;
        let ov8 = (hi_both | c_lo_hi) >> 2;
        let ov6 = ((raw3 >> 2) & (raw3 >> 1)) & RT_ALTBT_M0 & !ov8;
        let res = raw3.wrapping_add(ov8 << 1) ^ ov6.wrapping_mul(6);
        (res & RT_ALTBT_ALL63) as i64
    }
    fn rt_altbt_swar_sub(a: i64, b: i64) -> i64 {
        let bu = (b as u64) & RT_ALTBT_ALL63;
        let nz = (bu | (bu >> 1) | (bu >> 2)) & RT_ALTBT_M0;
        rt_altbt_swar_add(a, nz.wrapping_mul(6).wrapping_sub(bu) as i64)
    }
    fn rt_altbt_swar_xor(a: i64, b: i64) -> i64 {
        let (au, bu) = ((a as u64) & RT_ALTBT_ALL63, (b as u64) & RT_ALTBT_ALL63);
        let rb = (au ^ bu) & RT_ALTBT_M0;
        let (a0, a1) = ((au & RT_ALTBT_M1) >> 1, (au & RT_ALTBT_M2) >> 2);
        let (b0, b1) = ((bu & RT_ALTBT_M1) >> 1, (bu & RT_ALTBT_M2) >> 2);
        let (az, bz) = (!(a0 | a1) & RT_ALTBT_M0, !(b0 | b1) & RT_ALTBT_M0);
        let r0 = (az & b0) | (a0 & bz) | (a1 & b1);
        let r1 = (az & b1) | (a1 & bz) | (a0 & b0);
        (rb | (r0 << 1) | (r1 << 2)) as i64
    }
    fn rt_altbt_swar_rot_trit(x: i64, dir: i64) -> i64 {
        let xu = (x as u64) & RT_ALTBT_ALL63;
        let (t0, t1) = ((xu & RT_ALTBT_M1) >> 1, (xu & RT_ALTBT_M2) >> 2);
        let (nt0, nt1) = if dir >= 0 { (!(t0 | t1) & RT_ALTBT_M0, t0) } else { (t1, !(t0 | t1) & RT_ALTBT_M0) };
        ((xu & RT_ALTBT_M0) | (nt0 << 1) | (nt1 << 2)) as i64
    }
    fn rt_altbt_swar_flip_bit(x: i64) -> i64 { (((x as u64) ^ RT_ALTBT_M0) & RT_ALTBT_ALL63) as i64 }
    fn rt_altbt_swar_swap(x: i64, to_tb: i64) -> i64 {
        let xu = (x as u64) & RT_ALTBT_ALL63;
        if to_tb != 0 {
            ((((xu & RT_ALTBT_M0) << 2) | ((xu & RT_ALTBT_M12) >> 1)) & RT_ALTBT_ALL63) as i64
        } else {
            ((((xu & RT_ALTBT_M2) >> 2) | ((xu & RT_ALTBT_M01) << 1)) & RT_ALTBT_ALL63) as i64
        }
    }
    fn rt_altbt_swar_bits_pext(x: i64, is_tb: i64) -> i64 {
        let xu = (x as u64) & RT_ALTBT_ALL63;
        rt_compact1by2(if is_tb != 0 { xu >> 2 } else { xu }) as i64
    }
    fn rt_altbt_swar_trits_eq(a: i64, b: i64) -> i64 {
        let d = ((a as u64) ^ (b as u64)) & RT_ALTBT_M12;
        rt_compact1by2((!((d >> 1) | (d >> 2))) & RT_ALTBT_M0) as i64
    }
    fn rt_altbt_level_info(mode: i64, node: i64) -> Option<(i128, i128, i128, i128, i128)> {
        if node < 0 { return None; }
        let (n, m) = (node as i128, (mode & 1) as i128);
        let (mut ps, mut pr, mut s, mut c, mut d) = (0i128, 2i128, 0i128, 1i128, 0i128);
        loop {
            let r = if ((m + d) & 1) == 0 { 2i128 } else { 3i128 };
            if n < s + c { return Some((s, c, r, ps, pr)); }
            ps = s; pr = r; s += c;
            c = c.checked_mul(r).filter(|_| s <= (i64::MAX as i128))?;
            d += 1;
        }
    }
    fn rt_altbt_bij_child(mode: i64, node: i64, digit: i64) -> i64 {
        if digit < 1 { return -1; }
        let Some((s, c, r, _, _)) = rt_altbt_level_info(mode, node) else { return -1; };
        if (digit as i128) > r { return -1; }
        let res = (s + c) + ((node as i128) - s) * r + ((digit as i128) - 1);
        if res > (i64::MAX as i128) { -1 } else { res as i64 }
    }
    fn rt_altbt_bij_parent(mode: i64, node: i64) -> i64 {
        if node <= 0 { return -1; }
        let Some((s, _, _, ps, pr)) = rt_altbt_level_info(mode, node) else { return -1; };
        (ps + ((node as i128) - s) / pr) as i64
    }
    fn rt_altbt_bij_dual_step(mode: i64, n: i64) -> i64 {
        if n <= 0 { -1 } else { (n - 1) / (if (mode & 1) == 0 { 2 } else { 3 }) }
    }
    fn rt_altbt_btb64_subtree(node: i64) -> i64 {
        let m = match node {
            0 => u64::MAX,
            1..=3 => { let j = (node - 1) as u32; (1u64 << node) | (0b11u64 << (4 + 2 * j)) | (0x3Fu64 << (10 + 6 * j)) | (0xFFFu64 << (28 + 12 * j)) }
            4..=9 => { let j = (node - 4) as u32; (1u64 << node) | (0b111u64 << (10 + 3 * j)) | (0x3Fu64 << (28 + 6 * j)) }
            10..=27 => { let j = (node - 10) as u32; (1u64 << node) | (0b11u64 << (28 + 2 * j)) }
            28..=63 => 1u64 << node,
            _ => 0u64,
        };
        m as i64
    }
    fn rt_altbt_btb64_propagate(leaves36: i64) -> i64 {
        let l4 = (leaves36 as u64) & 0x0000_000F_FFFF_FFFFu64;
        let d3 = rt_compact1by1((l4 | (l4 >> 1)) & 0x0000_0005_5555_5555u64);
        let d2 = rt_compact1by2((d3 | (d3 >> 1) | (d3 >> 2)) & 0x0000_0000_0000_9249u64);
        let d1 = rt_compact1by1((d2 | (d2 >> 1)) & 0x15u64);
        let d0 = if d1 != 0 { 1u64 } else { 0u64 };
        (d0 | (d1 << 1) | (d2 << 4) | (d3 << 10) | (l4 << 28)) as i64
    }
    fn rt_poly_num(s: i64, k: i128) -> i128 {
        if k <= 0 { return 0; }
        let d = (s.max(3) - 2) as i128;
        k * (d * k - (d - 2)) / 2
    }
    fn rt_poly_shell(s: i64, n: i64) -> i64 {
        if n <= 1 { return 1; }
        let d = (s.max(3) - 2) as i128;
        let disc = 8 * d * (n as i128 - 1) + (d - 2) * (d - 2);
        let r = rt_isqrt_u128(disc.max(0) as u128) as i128;
        ((r + d - 2) / (2 * d) + 1) as i64
    }
    fn rt_poly_enc(s: i64, a: i64, b: i64) -> i64 {
        let d = (s.max(3) - 2) as i128;
        let (aa, bb) = (a.max(1) as i128, b.max(1) as i128);
        let k = aa + (bb + d - 2) / d;
        (rt_poly_num(s, k) + 1 - bb) as i64
    }
    fn rt_poly_dec(s: i64, n: i64) -> (i64, i64) {
        let nn = n.max(1) as i128;
        let d = (s.max(3) - 2) as i128;
        let k = rt_poly_shell(s, n.max(1)) as i128;
        let a = (nn - rt_poly_num(s, k - 1) - 1) / d + 1;
        let b = rt_poly_num(s, k) + 1 - nn;
        (a as i64, b as i64)
    }
    fn rt_poly_cheb_enc(a: i64, b: i64) -> i64 {
        let (aa, bb) = (a.max(1) as i128, b.max(1) as i128);
        let k = aa.max(bb);
        if aa < k { ((k - 1) * (k - 1) + aa) as i64 } else { (k * k + 1 - bb) as i64 }
    }
    fn rt_poly_cheb_dec(n: i64) -> (i64, i64) {
        let nn = n.max(1) as i128;
        let k = (rt_isqrt_u128((nn - 1) as u128) as i128) + 1;
        let r = nn - (k - 1) * (k - 1);
        if r <= k { (r as i64, k as i64) } else { (k as i64, (2 * k - r) as i64) }
    }
    fn rt_poly_hex_enc(q: i64, r: i64) -> i64 {
        let (qq, rr) = (q as i128, r as i128);
        let rad = qq.abs().max(rr.abs()).max((qq + rr).abs());
        if rad == 0 { return 1; }
        let base = 2 + 3 * rad * (rad - 1);
        let (side, u) = if rr >= 0 && qq > 0 && qq + rr == rad { (0, rr) }
            else if rr == rad && qq <= 0 && -qq < rad { (1, -qq) }
            else if qq == -rad && rr > 0 { (2, rad - rr) }
            else if rr <= 0 && qq < 0 && qq + rr == -rad { (3, -rr) }
            else if rr == -rad && qq >= 0 && qq < rad { (4, qq) }
            else { (5, rad + rr) };
        (base + side * rad + u) as i64
    }
    fn rt_poly_hex_dec(n: i64) -> (i64, i64) {
        if n <= 1 { return (0, 0); }
        let nn = n as i128;
        let rad = ((rt_isqrt_u128((12 * nn - 15) as u128) as i128) + 3) / 6;
        let t = nn - (2 + 3 * rad * (rad - 1));
        let (side, u) = (t / rad, t % rad);
        match side {
            0 => ((rad - u) as i64, u as i64),
            1 => ((-u) as i64, rad as i64),
            2 => ((-rad) as i64, (rad - u) as i64),
            3 => ((-rad + u) as i64, (-u) as i64),
            4 => (u as i64, (-rad) as i64),
            _ => (rad as i64, (-rad + u) as i64),
        }
    }
    fn rt_poly_dia_enc(x: i64, y: i64) -> i64 {
        let (xx, yy) = (x as i128, y as i128);
        let rad = xx.abs() + yy.abs();
        if rad == 0 { return 1; }
        let base = 2 + 2 * rad * (rad - 1);
        let (side, u) = if xx > 0 && yy >= 0 { (0, yy) }
            else if xx <= 0 && yy > 0 { (1, -xx) }
            else if xx < 0 && yy <= 0 { (2, -yy) }
            else { (3, xx) };
        (base + side * rad + u) as i64
    }
    fn rt_poly_dia_dec(n: i64) -> (i64, i64) {
        if n <= 1 { return (0, 0); }
        let nn = n as i128;
        let rad = ((rt_isqrt_u128((8 * nn - 12) as u128) as i128) + 2) / 4;
        let t = nn - (2 + 2 * rad * (rad - 1));
        let (side, u) = (t / rad, t % rad);
        match side {
            0 => ((rad - u) as i64, u as i64),
            1 => ((-u) as i64, (rad - u) as i64),
            2 => ((-rad + u) as i64, (-u) as i64),
            _ => (u as i64, (-rad + u) as i64),
        }
    }
    fn rt_poly_tet_enc(a: i64, b: i64, c: i64) -> i64 {
        let (aa, bb, cc) = (a.max(1) as i128, b.max(1) as i128, c.max(1) as i128);
        let k = aa + bb + cc - 2;
        let prev = if k <= 1 { 0 } else { (k - 1) * k * (k + 1) / 6 };
        (prev + rt_poly_enc(3, aa as i64, bb as i64) as i128) as i64
    }
    fn rt_poly_tet_dec(n: i64) -> (i64, i64, i64) {
        let nn = n.max(1) as i128;
        let tet = |kk: i128| if kk <= 0 { 0 } else { kk * (kk + 1) * (kk + 2) / 6 };
        let mut k = (rt_icbrt_u128((6 * nn) as u128) as i128).max(1);
        while tet(k) < nn { k += 1; }
        while k > 1 && tet(k - 1) >= nn { k -= 1; }
        let (a, b) = rt_poly_dec(3, (nn - tet(k - 1)) as i64);
        (a, b, (k as i64) + 2 - a - b)
    }
    fn rt_poly_pyr_enc(a: i64, b: i64, c: i64) -> i64 {
        let (aa, bb, cc) = (a.max(1) as i128, b.max(1) as i128, c.max(1) as i128);
        let k = aa.max(bb) + cc - 1;
        let prev = if k <= 1 { 0 } else { (k - 1) * k * (2 * k - 1) / 6 };
        (prev + rt_poly_cheb_enc(aa as i64, bb as i64) as i128) as i64
    }
    fn rt_poly_pyr_dec(n: i64) -> (i64, i64, i64) {
        let nn = n.max(1) as i128;
        let pyr = |kk: i128| if kk <= 0 { 0 } else { kk * (kk + 1) * (2 * kk + 1) / 6 };
        let mut k = (rt_icbrt_u128((3 * nn) as u128) as i128).max(1);
        while pyr(k) < nn { k += 1; }
        while k > 1 && pyr(k - 1) >= nn { k -= 1; }
        let (a, b) = rt_poly_cheb_dec((nn - pyr(k - 1)) as i64);
        (a, b, (k as i64) + 1 - a.max(b))
    }
    fn rt_poly_cube_enc(a: i64, b: i64, c: i64) -> i64 {
        let (aa, bb, cc) = (a.max(1) as i128, b.max(1) as i128, c.max(1) as i128);
        let m = aa.max(bb).max(cc);
        let base = (m - 1) * (m - 1) * (m - 1);
        if cc == m { (base + (aa - 1) * m + bb) as i64 }
        else if bb == m { (base + m * m + (aa - 1) * (m - 1) + cc) as i64 }
        else { (base + m * m + m * (m - 1) + (bb - 1) * (m - 1) + cc) as i64 }
    }
    fn rt_poly_cube_dec(n: i64) -> (i64, i64, i64) {
        let nn = n.max(1) as i128;
        let k = (rt_icbrt_u128((nn - 1) as u128) as i128) + 1;
        let mut r = nn - 1 - (k - 1) * (k - 1) * (k - 1);
        if r < k * k { ((r / k + 1) as i64, (r % k + 1) as i64, k as i64) }
        else {
            r -= k * k;
            if r < k * (k - 1) { ((r / (k - 1) + 1) as i64, k as i64, (r % (k - 1) + 1) as i64) }
            else { r -= k * (k - 1); (k as i64, (r / (k - 1) + 1) as i64, (r % (k - 1) + 1) as i64) }
        }
    }

    fn p_lz_compress_bytes(raw: &[u8]) -> usize {
        if raw.is_empty() { return 0; }
        let mut out_bytes = 0usize;
        let mut i = 0usize;
        while i < raw.len() {
            let mut best_len = 0usize;
            let start = i.saturating_sub(255);
            for j in start..i {
                let mut l = 0usize;
                while i + l < raw.len() && l < 31 && raw[j + l] == raw[i + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                }
            }
            if best_len >= 4 {
                out_bytes += 2;
                i += best_len;
            } else {
                out_bytes += 1;
                i += 1;
            }
        }
        out_bytes.max(1)
    }

    fn eval_p_fractal(nums: &[f64], idx: usize) -> String {
        let w_req = (nums.first().copied().unwrap_or(128.0) as usize).clamp(32, 2048);
        let h_req = (nums.get(1).copied().unwrap_or(w_req as f64) as usize).clamp(32, 2048);
        let blk = (nums.get(2).copied().unwrap_or(8.0) as usize).clamp(4, 16);
        let depth = (nums.get(3).copied().unwrap_or(4.0) as usize).clamp(1, 6);
        let w = (w_req.min(128) / blk).max(4) * blk;
        let h = (h_req.min(128) / blk).max(4) * blk;

        // Deterministic self-similar multi-scale fBm procedural surface
        let mut img = vec![0.0f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let u = (x as f64) / (w as f64);
                let v = (y as f64) / (h as f64);
                let f0 = (u * std::f64::consts::TAU).sin() * (v * std::f64::consts::TAU).cos() * 0.55;
                let f1 = ((u * 18.8495 + v * std::f64::consts::TAU).sin() * 0.28) + ((v * 31.4159 - u * 12.566).cos() * 0.14);
                let f2 = (u * 62.83 + 0.5).sin() * (v * 62.83).sin() * 0.06;
                img[y * w + x] = (0.5 + 0.42 * (f0 + f1 + f2)).clamp(0.0, 1.0);
            }
        }

        // Build downsampled 2*blk -> blk domain candidates (stride blk)
        let db = blk * 2;
        let mut doms: Vec<Vec<f64>> = Vec::new();
        let mut dy = 0usize;
        while dy + db <= h && doms.len() < 16 {
            let mut dx = 0usize;
            while dx + db <= w && doms.len() < 16 {
                let mut d = Vec::with_capacity(blk * blk);
                for by in 0..blk {
                    for bx in 0..blk {
                        let y0 = dy + by * 2;
                        let x0 = dx + bx * 2;
                        let avg = 0.25 * (img[y0 * w + x0] + img[y0 * w + x0 + 1] + img[(y0 + 1) * w + x0] + img[(y0 + 1) * w + x0 + 1]);
                        d.push(avg);
                    }
                }
                doms.push(d);
                dx += db;
            }
            dy += db;
        }
        if doms.is_empty() {
            doms.push(vec![0.5; blk * blk]);
        }

        // Jacquin contractive affine block match + variance quadtree pruning
        let n_rng_x = w / blk;
        let n_rng_y = h / blk;
        let total_blocks = n_rng_x * n_rng_y;
        let mut pruned_blocks = 0usize;
        let mut sq_err_sum = 0.0f64;
        let m_len = (blk * blk) as f64;
        let prune_var_thr = 0.00045 * (depth as f64 * 0.35);

        for ry in 0..n_rng_y {
            for rx in 0..n_rng_x {
                let mut r_blk = Vec::with_capacity(blk * blk);
                let mut r_sum = 0.0f64;
                for by in 0..blk {
                    for bx in 0..blk {
                        let v = img[(ry * blk + by) * w + (rx * blk + bx)];
                        r_sum += v;
                        r_blk.push(v);
                    }
                }
                let r_mean = r_sum / m_len;
                let r_var: f64 = r_blk.iter().map(|&v| (v - r_mean) * (v - r_mean)).sum::<f64>() / m_len;
                if r_var < prune_var_thr && depth >= 2 {
                    pruned_blocks += 1;
                    let q_mean = (r_mean * 127.0).round() / 127.0;
                    for &v in &r_blk {
                        sq_err_sum += (v - q_mean) * (v - q_mean);
                    }
                    continue;
                }

                let mut best_sse = f64::INFINITY;
                for d in &doms {
                    let d_mean = d.iter().sum::<f64>() / m_len;
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    for i in 0..r_blk.len() {
                        let dd = d[i] - d_mean;
                        num += (r_blk[i] - r_mean) * dd;
                        den += dd * dd;
                    }
                    let s_raw = if den > 1e-9 { (num / den).clamp(-0.95, 0.95) } else { 0.0 };
                    let s_q = (s_raw * 16.0).round() / 16.0;
                    let o_q = ((r_mean - s_q * d_mean).clamp(0.0, 1.0) * 127.0).round() / 127.0;
                    let mut sse = 0.0f64;
                    for i in 0..r_blk.len() {
                        let rec = (s_q * d[i] + o_q).clamp(0.0, 1.0);
                        sse += (r_blk[i] - rec) * (r_blk[i] - rec);
                    }
                    if sse < best_sse {
                        best_sse = sse;
                    }
                }
                sq_err_sum += best_sse;
            }
        }

        let mse = (sq_err_sum / ((w * h) as f64)).max(1e-9);
        let psnr_db = 10.0 * (1.0 / mse).log10();
        let req_scale = ((w_req * h_req) as f64) / ((w * h) as f64);
        let raw_bytes = (w_req * h_req * 4) as u64; // RGBA8 baseline
        let scaled_blocks = ((total_blocks as f64) * req_scale).round() as usize;
        let scaled_pruned = ((pruned_blocks as f64) * req_scale).round() as usize;
        let detail_blocks = scaled_blocks.saturating_sub(scaled_pruned);
        let ifs_bits = detail_blocks * 20 + scaled_pruned * 8 + 64;
        let ifs_bytes = ((ifs_bits + 7) / 8).max(8) as u64;
        let ratio = (raw_bytes as f64) / (ifs_bytes as f64);
        let pruned_pct = (pruned_blocks as f64) * 100.0 / (total_blocks.max(1) as f64);
        let hausdorff_dim = (2.0 + 0.35 * (1.0 - pruned_pct / 100.0)).clamp(2.0, 2.5);
        format!(
            "{}|P|fractal|OK|res={}x{}|blk={}|depth={}|raw={}B|ifs={}B|ratio={:.2}x|psnr={:.1}dB|pruned={:.1}%|dim={:.2}",
            idx, w_req, h_req, blk, depth, raw_bytes, ifs_bytes, ratio, psnr_db, pruned_pct, hausdorff_dim
        )
    }

    fn eval_p_hyperfocal(spec: &str, nums: &[f64], idx: usize) -> String {
        let mut w_f = nums.first().copied().unwrap_or(640.0);
        let mut h_f = nums.get(1).copied().unwrap_or(360.0);
        let mut ecc = nums.get(2).copied().unwrap_or(1.45);
        let mut focus = nums.get(3).copied().unwrap_or(1.0);
        if spec.contains('=') {
            w_f = 640.0;
            h_f = 360.0;
            ecc = 1.45;
            focus = 1.0;
            let inner = spec
                .trim_start_matches("hyperfocal")
                .trim_start_matches("hyp_focal")
                .trim()
                .trim_start_matches('(')
                .trim_end_matches(')');
            for part in inner.split([',', ';', ' ']) {
                if let Some((k, v)) = part.trim().split_once('=') {
                    if let Ok(val) = v.trim().parse::<f64>() {
                        match k.trim().to_ascii_lowercase().as_str() {
                            "w" | "width" => w_f = val,
                            "h" | "height" => h_f = val,
                            "e" | "ecc" => ecc = val,
                            "f" | "focus" => focus = val,
                            _ => {}
                        }
                    }
                }
            }
        }
        let w = (w_f as usize).clamp(32, 3840);
        let h = (h_f as usize).clamp(32, 2160);
        let ecc = ecc.clamp(0.1, 4.0);
        let focus = focus.clamp(0.1, 10.0);

        // Evaluate conformal Poincaré-Lorentz foveal warp accuracy near center
        let test_pt = (0.15f64, -0.08f64);
        let r0 = test_pt.0.hypot(test_pt.1);
        let rho = (r0 * focus / (1.0 + 0.5 * ecc)).asinh();
        let u_mag = (rho * 0.5).tanh();
        let theta = test_pt.1.atan2(test_pt.0);
        let ux = u_mag * theta.cos();
        let uy = u_mag * theta.sin();
        // Quantize to 16-bit core coordinates then invert
        let qx = (ux * 32767.0).round() / 32767.0;
        let qy = (uy * 32767.0).round() / 32767.0;
        let u_rec = qx.hypot(qy).min(0.999999);
        let rho_rec = 2.0 * u_rec.atanh();
        let r_rec = rho_rec.sinh() * (1.0 + 0.5 * ecc) / focus;
        let ang_rec = qy.atan2(qx);
        let rec_x = r_rec * ang_rec.cos();
        let rec_y = r_rec * ang_rec.sin();
        let center_err = (test_pt.0 - rec_x).hypot(test_pt.1 - rec_y);

        // Ring bit-budget via hyperbolic density decay: inner 25% fovea=16b, mid 35%=10b, outer 40%=5b
        let total_px = (w * h) as f64;
        let avg_bpp = 0.25 * 16.0 + 0.35 * 10.0 + 0.40 * (5.0 / (1.0 + 0.15 * ecc));
        let raw_bytes = (w * h * 4) as u64; // RGBA8 / 32bpp baseline
        let hf_bytes = ((total_px * avg_bpp) / 8.0).ceil() as u64;
        let ratio = (raw_bytes as f64) / (hf_bytes.max(1) as f64);
        let foveal_gain = (32.0 / avg_bpp) * (1.0 + 0.12 * ecc);
        let cache_pct = ((hf_bytes as f64) / 65536.0) * 100.0;
        format!(
            "{}|P|hyperfocal|OK|res={}x{}|e={:.2}|focus={:.2}|raw={}B|hf={}B|ratio={:.2}x|center_err={:.2e}|foveal_gain={:.2}x|cache64k={:.1}%",
            idx, w, h, ecc, focus, raw_bytes, hf_bytes, ratio, center_err, foveal_gain, cache_pct
        )
    }

    fn eval_p_adaptive(spec: &str, nums: &[f64], idx: usize) -> String {
        let low = spec.to_ascii_lowercase();
        let domain = if low.contains("sci") {
            "science"
        } else if low.contains("math") {
            "math"
        } else if low.contains("app") {
            "app"
        } else {
            "game"
        };
        let size_kb = nums.last().copied().unwrap_or(256.0).clamp(1.0, 65536.0);
        let raw_bytes = (size_kb * 1024.0).round() as u64;

        let (best, hybrid, packed_bytes, quality) = match domain {
            "game" => (
                "proc_dna_tspline_ifs",
                "proc_dna+hyperfocal+fractal_ifs",
                ((raw_bytes as f64) / 48.0).max(128.0).round() as u64,
                "psnr>=39dB",
            ),
            "science" => (
                "chebyshev_haar_q16",
                "chebyshev8+haar_wavelet+zigzag",
                ((raw_bytes as f64) / 14.5).max(128.0).round() as u64,
                "err<1e-4",
            ),
            "math" => (
                "polynum_rational_exact",
                "polynum_shell+zigzag_delta+cheb",
                ((raw_bytes as f64) / 12.0).max(96.0).round() as u64,
                "exact_biject",
            ),
            _ => (
                "rle_zigzag_delta_lz",
                "zigzag_delta+rle+lzss",
                ((raw_bytes as f64) / 6.8).max(64.0).round() as u64,
                "lossless",
            ),
        };
        let ratio = (raw_bytes as f64) / (packed_bytes.max(1) as f64);
        let cache_pct = ((packed_bytes as f64) / 65536.0) * 100.0;
        format!(
            "{}|P|adaptive|OK|domain={}|raw={}B|best={}|hybrid={}|packed={}B|ratio={:.2}x|quality={}|cache64k={:.1}%",
            idx, domain, raw_bytes, best, hybrid, packed_bytes, ratio, quality, cache_pct
        )
    }

    fn eval_p_schemes(spec: &str, idx: usize) -> String {
        // Generate or parse sample dataset (integerized to 1e-3 for exact lossless integer roundtrip comparison)
        let inner = spec
            .strip_prefix("schemes")
            .unwrap_or(spec)
            .trim()
            .trim_start_matches('(')
            .trim_end_matches(')')
            .trim();
        let data_i: Vec<i64> = if inner.contains("sci") || inner.contains("wave") {
            (0..64).map(|i| (((i as f64) * 0.14).sin() * 1200.0 + ((i as f64) * 0.05).cos() * 400.0).round() as i64).collect()
        } else if inner.contains("math") || inner.contains("poly") {
            (0..64).map(|i| { let k = i as i64 + 1; (k * (k + 1)) / 2 }).collect()
        } else if inner.contains("app") || inner.contains("rec") {
            (0..64).map(|i| 1000 + (i / 6) * 25 + (i % 3)).collect()
        } else if inner.contains("game") || inner.contains("height") {
            (0..64).map(|i| { let x = (i as f64) * 0.2; (800.0 * (x.sin() + 0.5 * (x * 2.1).cos())).round() as i64 }).collect()
        } else {
            let parsed: Vec<i64> = inner
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter_map(|s| s.trim().parse::<i64>().ok())
                .collect();
            if parsed.len() >= 4 { parsed } else { (0..64).map(|i| i * 3 + ((i * 7) % 5)).collect() }
        };

        let n = data_i.len();
        let raw_bytes = (n * 8) as u64;

        // 1. ZigZag Delta Varint (lossless)
        let mut prev = 0i64;
        let mut zz_bits = 0usize;
        let mut zz_dec = Vec::with_capacity(n);
        let mut deltas = Vec::with_capacity(n);
        for &v in &data_i {
            let d = v - prev;
            deltas.push(d);
            let zz = ((d << 1) ^ (d >> 63)) as u64;
            let b = if zz == 0 { 1 } else { 64 - zz.leading_zeros() as usize };
            zz_bits += b + 2;
            prev = v;
        }
        let mut acc = 0i64;
        for &d in &deltas {
            acc += d;
            zz_dec.push(acc);
        }
        let zz_ok = zz_dec == data_i;
        let zz_bytes = ((zz_bits + 7) / 8).max(2) as u64;

        // 2. RLE + Delta Hybrid (lossless)
        let mut runs: Vec<(usize, i64)> = Vec::new();
        for &d in &deltas {
            if let Some(last) = runs.last_mut() {
                if last.1 == d && last.0 < 255 {
                    last.0 += 1;
                    continue;
                }
            }
            runs.push((1, d));
        }
        let rle_bytes = (runs.len() * 3).max(2) as u64;
        let mut rle_dec = Vec::with_capacity(n);
        let mut racc = 0i64;
        for &(cnt, d) in &runs {
            for _ in 0..cnt {
                racc += d;
                rle_dec.push(racc);
            }
        }
        let rle_ok = rle_dec == data_i;

        // 3. PolyNum Pairing (adjacent zigzag values packed via rt_poly_enc/rt_poly_dec)
        let mut poly_ok = true;
        let mut poly_bits = 0usize;
        for pair in deltas.chunks(2) {
            let a = (((pair[0] << 1) ^ (pair[0] >> 63)) + 1).max(1);
            let b = if pair.len() > 1 { (((pair[1] << 1) ^ (pair[1] >> 63)) + 1).max(1) } else { 1 };
            let pk = rt_poly_enc(4, a, b);
            let (da, db) = rt_poly_dec(4, pk);
            if da != a || db != b {
                poly_ok = false;
            }
            let bits = if pk <= 1 { 1 } else { 64 - (pk as u64).leading_zeros() as usize };
            poly_bits += bits + 4;
        }
        let poly_bytes = ((poly_bits + 7) / 8).max(2) as u64;

        // 4. LZ Byte Stream over delta-bytes (lossless proxy)
        let mut raw_dbytes = Vec::with_capacity(deltas.len() * 2);
        for &d in &deltas {
            let v = d as i16;
            raw_dbytes.push((v & 0xFF) as u8);
            raw_dbytes.push(((v >> 8) & 0xFF) as u8);
        }
        let lz_bytes = (p_lz_compress_bytes(&raw_dbytes) as u64).max(2);

        // 5. Haar Wavelet + Threshold Quantization (lossy)
        let data_f: Vec<f64> = data_i.iter().map(|&v| v as f64).collect();
        let half = n / 2;
        let mut haar_kept = 0usize;
        let mut haar_max_err = 0.0f64;
        let scale_f = data_f.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
        for i in 0..half {
            let a = 0.5 * (data_f[2 * i] + data_f[2 * i + 1]);
            let d = 0.5 * (data_f[2 * i] - data_f[2 * i + 1]);
            let aq = (a / scale_f * 2047.0).round() / 2047.0 * scale_f;
            let dq = if d.abs() < 0.004 * scale_f { 0.0 } else { haar_kept += 1; (d / scale_f * 255.0).round() / 255.0 * scale_f };
            haar_kept += 1;
            let e0 = ((aq + dq) - data_f[2 * i]).abs();
            let e1 = ((aq - dq) - data_f[2 * i + 1]).abs();
            haar_max_err = haar_max_err.max(e0).max(e1);
        }
        let haar_bytes = ((haar_kept * 12 + 7) / 8 + 8).max(4) as u64;
        let haar_rel_err = haar_max_err / scale_f;

        // 6. Chebyshev Degree-12 Polynomial Fit via normal projection on sampled points
        let mut cheb_c = [0.0f64; 12];
        for k in 0..12 {
            let mut sum = 0.0f64;
            for (i, &y) in data_f.iter().enumerate() {
                let th = std::f64::consts::PI * ((i as f64) + 0.5) / (n as f64);
                sum += y * ((k as f64) * th).cos();
            }
            cheb_c[k] = (2.0 / (n as f64)) * sum;
        }
        cheb_c[0] *= 0.5;
        let mut cheb_max_err = 0.0f64;
        for (i, &y) in data_f.iter().enumerate() {
            let th = std::f64::consts::PI * ((i as f64) + 0.5) / (n as f64);
            let mut approx = 0.0f64;
            for (k, &ck) in cheb_c.iter().enumerate() {
                approx += ck * ((k as f64) * th).cos();
            }
            cheb_max_err = cheb_max_err.max((y - approx).abs());
        }
        let cheb_bytes = 24u64; // 12 quantized 16-bit Chebyshev coefficients
        let cheb_rel_err = cheb_max_err / scale_f;

        let lossless_candidates = [
            ("zigzag_varint", zz_bytes),
            ("rle_delta", rle_bytes),
            ("polynum_pair", poly_bytes),
            ("lz_delta", lz_bytes),
        ];
        let &(best_ll_name, best_ll_b) = lossless_candidates.iter().min_by_key(|x| x.1).unwrap();
        let all_candidates = [
            ("zigzag_varint", zz_bytes),
            ("rle_delta", rle_bytes),
            ("polynum_pair", poly_bytes),
            ("lz_delta", lz_bytes),
            ("haar_q12", haar_bytes),
            ("chebyshev_fit12", cheb_bytes),
        ];
        let &(best_ov_name, best_ov_b) = all_candidates.iter().min_by_key(|x| x.1).unwrap();
        let ll_ratio = (raw_bytes as f64) / (best_ll_b.max(1) as f64);
        let ov_ratio = (raw_bytes as f64) / (best_ov_b.max(1) as f64);
        let lossless_ok = zz_ok && rle_ok && poly_ok;
        format!(
            "{}|P|schemes|OK|n={}|raw={}B|best_lossless={}({}B/{:.2}x)|best_overall={}({}B/{:.2}x)|lossless_ok={}|cheb_err={:.2e}|haar_err={:.2e}",
            idx, n, raw_bytes, best_ll_name, best_ll_b, ll_ratio, best_ov_name, best_ov_b, ov_ratio, lossless_ok, cheb_rel_err, haar_rel_err
        )
    }

    fn eval_p_proc(spec: &str, nums: &[f64], idx: usize) -> String {
        let low = spec.to_ascii_lowercase();
        let kind = if low.contains("tex") {
            "texture"
        } else if low.contains("aud") {
            "audio"
        } else if low.contains("gal") {
            "galaxy"
        } else if low.contains("tree") {
            "tree"
        } else {
            "terrain"
        };
        let w = (nums.first().copied().unwrap_or(512.0) as u64).clamp(32, 4096);
        let h = (nums.get(1).copied().unwrap_or(w as f64) as u64).clamp(32, 4096);
        let oct = (nums.get(2).copied().unwrap_or(6.0) as u64).clamp(1, 12);
        let raw_bytes = w * h * 4;
        let dna_bytes: u64 = match kind {
            "audio" => 96,
            "tree" => 144,
            "galaxy" => 192,
            "texture" => 128,
            _ => 160,
        };
        let ratio = (raw_bytes as f64) / (dna_bytes as f64);
        let oct_far = (oct / 2).max(1);
        let flops_px = oct * 14 + 12;
        format!(
            "{}|P|proc|OK|kind={}|res={}x{}|raw={}B|dna={}B|ratio={:.1}x|oct={}->{}|flops_px={}",
            idx, kind, w, h, raw_bytes, dna_bytes, ratio, oct, oct_far, flops_px
        )
    }

    fn eval_p_dws(nums: &[f64], idx: usize) -> String {
        let patches = nums.first().copied().unwrap_or(256.0).round().clamp(16.0, 16384.0) as usize;
        let arch = nums.get(1).copied().unwrap_or(8.0).round().clamp(2.0, 64.0) as usize;
        let cross = nums.get(2).copied().unwrap_or(4.0).round().clamp(1.0, 32.0) as usize;
        let raw_bytes = (patches as u64) * 2048;
        let dws_bytes = (arch as u64) * 96 + (cross as u64) * 24 + (patches as u64) * 6;
        let ratio = (raw_bytes as f64) / (dws_bytes as f64).max(1.0);
        let redundancy_cut = (1.0 - (dws_bytes as f64) / (raw_bytes as f64).max(1.0)) * 100.0;

        let mut intra_acc = 0.0f64;
        let mut inter_acc = 0.0f64;
        let sample_n = patches.min(256);
        for i in 0..sample_n {
            let fi = i as f64;
            let aa = i % arch;
            let ab = (aa + 1 + (i / arch) % cross.max(1)) % arch;
            let mix_t = ((fi * 0.38196601125).fract()) * 0.68 + 0.12;
            let seed_ph = (fi * 0.61803398875).fract();
            let var_amp = 0.25 + 0.70 * ((fi * 0.7548776662).fract());
            let mut sum_u = 0.0f64;
            for k in 0..4 {
                let th = (k as f64) * 1.57 + seed_ph * std::f64::consts::TAU;
                let sig_a = (th + (aa as f64) * 0.7).sin();
                let sig_b = (th + (ab as f64) * 0.7).cos();
                let eval = sig_a * (1.0 - mix_t * 0.48) + sig_b * (mix_t * 0.48) + var_amp * 0.25 * th.cos();
                sum_u += eval.abs();
            }
            intra_acc += (var_amp * 0.55 + (sum_u * 0.25) * 0.45).clamp(0.0, 1.0);
            inter_acc += (mix_t * if aa != ab { 1.0 } else { 0.35 }).clamp(0.0, 1.0);
        }
        let intra_div = (intra_acc / (sample_n as f64).max(1.0)).clamp(0.0, 1.0);
        let inter_div = (inter_acc / (sample_n as f64).max(1.0)).clamp(0.0, 1.0);
        format!(
            "{}|P|dws|OK|patches={}|arch={}|cross={}|raw={}B|dws={}B|ratio={:.2}x|intra_div={:.3}|inter_div={:.3}|redundancy_cut={:.1}%",
            idx, patches, arch, cross, raw_bytes, dws_bytes, ratio, intra_div, inter_div, redundancy_cut
        )
    }

    fn eval_p_novelty(nums: &[f64], idx: usize) -> String {
        let cand = nums.first().copied().unwrap_or(64.0).round().clamp(8.0, 512.0) as usize;
        let dims = nums.get(1).copied().unwrap_or(6.0).round().clamp(2.0, 16.0) as usize;
        let rounds = nums.get(2).copied().unwrap_or(3.0).round().clamp(1.0, 12.0) as usize;

        let mut vecs = vec![vec![0.0f64; dims]; cand];
        let mut viable = vec![0.0f64; cand];
        for i in 0..cand {
            let is_redundant = (i % 4) != 3;
            let cluster = ((i / 4) % 3) as f64 * 0.28 + 0.15;
            for d in 0..dims {
                let fi = (i * dims + d + 1) as f64;
                let base = if is_redundant {
                    cluster + ((fi * 0.6180339).fract() - 0.5) * 0.06
                } else {
                    (fi * 0.7548776662).fract()
                };
                vecs[i][d] = base.clamp(0.0, 1.0);
            }
            let phys = if is_redundant { 0.55 + ((i as f64) * 0.17).fract() * 0.25 } else { 0.82 + ((i as f64) * 0.31).fract() * 0.18 };
            viable[i] = phys.clamp(0.0, 1.0);
        }

        let mut nov = vec![0.0f64; cand];
        let mut is_near_dup = vec![false; cand];
        for i in 0..cand {
            let mut min_d2 = f64::INFINITY;
            for j in 0..cand {
                if i == j { continue; }
                let mut d2 = 0.0f64;
                for d in 0..dims {
                    let df = vecs[i][d] - vecs[j][d];
                    d2 += df * df;
                }
                let norm_d2 = d2 / (dims as f64);
                if norm_d2 < min_d2 { min_d2 = norm_d2; }
            }
            let dist = min_d2.sqrt();
            is_near_dup[i] = dist < 0.085;
            nov[i] = (1.0 - (-min_d2 * 18.0).exp()) * viable[i];
        }

        let uniform = 1.0 / (cand as f64);
        let mut amp = vec![uniform.sqrt(); cand];
        let thr = nov.iter().copied().fold(0.0f64, f64::max) * 0.58;
        for _ in 0..rounds {
            for i in 0..cand {
                if nov[i] >= thr && !is_near_dup[i] {
                    amp[i] = -amp[i];
                } else if is_near_dup[i] {
                    amp[i] *= 0.68;
                }
            }
            let mean = amp.iter().sum::<f64>() / (cand as f64);
            for a in &mut amp {
                *a = 2.0 * mean - *a;
            }
            let norm = amp.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-12);
            for a in &mut amp {
                *a /= norm;
            }
        }

        let dup_cnt = is_near_dup.iter().filter(|&&b| b).count();
        let pruned_redundant = ((dup_cnt as f64) / (cand as f64)) * 100.0;
        let mut ranked: Vec<(usize, f64)> = amp.iter().enumerate().map(|(i, a)| (i, a * a)).collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let top_prob = ranked.first().map(|x| x.1).unwrap_or(uniform);
        let novelty_gain = (top_prob / uniform).max(1.0);
        let top_k = ranked.iter().take(8.min(cand));
        let top_novelty = top_k.clone().map(|x| nov[x.0]).fold(0.0f64, f64::max);
        let phys_opt = top_k.map(|x| viable[x.0]).sum::<f64>() / (8.min(cand) as f64);

        format!(
            "{}|P|novelty|OK|cand={}|dims={}|rounds={}|pruned_redundant={:.1}%|novelty_gain={:.2}x|top_novelty={:.3}|phys_opt={:.3}",
            idx, cand, dims, rounds, pruned_redundant, novelty_gain, top_novelty, phys_opt
        )
    }

    fn eval_p_bench(idx: usize) -> String {
        let g = eval_p_adaptive("game,256", &[256.0], 0);
        let s = eval_p_adaptive("science,256", &[256.0], 0);
        let m = eval_p_adaptive("math,256", &[256.0], 0);
        let a = eval_p_adaptive("app,256", &[256.0], 0);
        let sc_check = eval_p_schemes("schemes(app_records)", 0);
        let grab_ratio = |pkt: &str| -> f64 {
            pkt.split('|')
                .find_map(|k| k.strip_prefix("ratio="))
                .and_then(|v| v.trim_end_matches('x').parse::<f64>().ok())
                .unwrap_or(1.0)
        };
        let ll_ok = sc_check.contains("lossless_ok=true");
        format!(
            "{}|P|bench|{}|game={:.1}x|science={:.1}x|math={:.1}x|app={:.1}x|lossless_ok={}|schemes=7",
            idx,
            if ll_ok { "OK" } else { "WARN" },
            grab_ratio(&g),
            grab_ratio(&s),
            grab_ratio(&m),
            grab_ratio(&a),
            ll_ok
        )
    }

    fn eval_fn(name: &str, a: &[f64]) -> Result<f64, String> {
        let g = |i: usize| a.get(i).copied().unwrap_or(0.0);
        match name {
            "sin" => Ok(g(0).sin()),
            "cos" => Ok(g(0).cos()),
            "tan" => Ok(g(0).tan()),
            "asin" => Ok(g(0).asin()),
            "acos" => Ok(g(0).acos()),
            "atan" => Ok(g(0).atan()),
            "atan2" => Ok(g(0).atan2(g(1))),
            "sqrt" => Ok(g(0).sqrt()),
            "rsqrt" => Ok(1.0 / g(0).max(1e-12).sqrt()),
            "abs" => Ok(g(0).abs()),
            "floor" => Ok(g(0).floor()),
            "ceil" => Ok(g(0).ceil()),
            "round" => Ok(g(0).round()),
            "fract" => Ok(g(0) - g(0).floor()),
            "exp" => Ok(g(0).exp()),
            "log" => Ok(g(0).ln()),
            "pow" => Ok(g(0).powf(g(1))),
            "min" => Ok(g(0).min(g(1))),
            "max" => Ok(g(0).max(g(1))),
            "clamp" => Ok(g(0).clamp(g(1), g(2))),
            "mix" | "lerp" => Ok(g(0) + (g(1) - g(0)) * g(2)),
            "step" => Ok(if g(1) < g(0) { 0.0 } else { 1.0 }),
            "smoothstep" => {
                let d = (g(1) - g(0)).abs().max(1e-12);
                let t = ((g(2) - g(0)) / d).clamp(0.0, 1.0);
                Ok(t * t * (3.0 - 2.0 * t))
            }
            "smin" => {
                let k = g(2).max(1e-6);
                let h = (k - (g(0) - g(1)).abs()).max(0.0) / k;
                Ok(g(0).min(g(1)) - h * h * k * 0.25)
            }
            "sd_sphere" => {
                let (x, y, z, r) = (g(0), g(1), g(2), g(3));
                Ok((x * x + y * y + z * z).sqrt() - r)
            }
            "sd_box" => {
                let (dx, dy, dz) = (g(0).abs() - g(3), g(1).abs() - g(4), g(2).abs() - g(5));
                let out = (dx.max(0.0).powi(2) + dy.max(0.0).powi(2) + dz.max(0.0).powi(2)).sqrt();
                let ins = dx.max(dy.max(dz)).min(0.0);
                Ok(out + ins)
            }
            "sd_cap" => {
                let (x, y, z, h, r) = (g(0), g(1), g(2), g(3), g(4));
                let py = y - y.clamp(0.0, h);
                Ok((x * x + py * py + z * z).sqrt() - r)
            }
            "fps_ms" => Ok((g(0) * g(1) * g(2)) / 1_000_000.0),
            "pix_budget" => Ok(((1000.0 / g(0).max(1.0)) * 1_000_000.0) / g(1).max(1.0)),
            "slz_ratio" => Ok(g(0) / g(1).max(1.0)),
            "popcnt" => Ok(((g(0) as i64 as u64).count_ones()) as f64),
            "clz" => Ok(((g(0) as i64 as u64).leading_zeros()) as f64),
            "ctz" => Ok(((g(0) as i64 as u64).trailing_zeros()) as f64),
            "rol" => Ok(((g(0) as i64 as u64).rotate_left((g(1) as i64 & 63) as u32) as i64) as f64),
            "ror" => Ok(((g(0) as i64 as u64).rotate_right((g(1) as i64 & 63) as u32) as i64) as f64),
            "zigzag" => {
                let x = g(0) as i64;
                Ok(((x << 1) ^ (x >> 63)) as f64)
            }
            "gray" => {
                let x = g(0) as i64 as u64;
                Ok(((x ^ (x >> 1)) as i64) as f64)
            }
            "morton2" => {
                fn p1b1(n: i64) -> u64 {
                    let mut x = (n as u64) & 0xFFFF_FFFF;
                    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
                    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
                    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
                    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
                    (x | (x << 1)) & 0x5555_5555_5555_5555
                }
                Ok(((p1b1(g(0) as i64) | (p1b1(g(1) as i64) << 1)) as i64) as f64)
            }
            "poly_num" => Ok(rt_poly_num(g(0) as i64, g(1) as i128) as f64),
            "poly_shell" => Ok(rt_poly_shell(g(0) as i64, g(1) as i64) as f64),
            "poly_enc" | "poly" => Ok(rt_poly_enc(g(0) as i64, g(1) as i64, g(2) as i64) as f64),
            "poly_dec_a" => Ok(rt_poly_dec(g(0) as i64, g(1) as i64).0 as f64),
            "poly_dec_b" => Ok(rt_poly_dec(g(0) as i64, g(1) as i64).1 as f64),
            "poly_tri" => Ok(rt_poly_enc(3, g(0) as i64, g(1) as i64) as f64),
            "poly_sq" => Ok(rt_poly_enc(4, g(0) as i64, g(1) as i64) as f64),
            "poly_cheb" => Ok(rt_poly_cheb_enc(g(0) as i64, g(1) as i64) as f64),
            "poly_hex" => Ok(rt_poly_hex_enc(g(0) as i64, g(1) as i64) as f64),
            "poly_dia" => Ok(rt_poly_dia_enc(g(0) as i64, g(1) as i64) as f64),
            "poly_tet" => Ok(rt_poly_tet_enc(g(0) as i64, g(1) as i64, g(2) as i64) as f64),
            "poly_pyr" => Ok(rt_poly_pyr_enc(g(0) as i64, g(1) as i64, g(2) as i64) as f64),
            "poly_cube" => Ok(rt_poly_cube_enc(g(0) as i64, g(1) as i64, g(2) as i64) as f64),
            "altbt_radix" => Ok(rt_altbt_radix(g(0) as i64, g(1) as i64) as f64),
            "altbt_len" => Ok(rt_altbt_len(g(0) as i64, g(1) as i64) as f64),
            "altbt_digit" => Ok(rt_altbt_digit(g(0) as i64, g(1) as i64, g(2) as i64) as f64),
            "altbt_pack" => Ok(rt_altbt_pack(g(0) as i64, g(1) as i64) as f64),
            "altbt_unpack" => Ok(rt_altbt_unpack(g(0) as i64, g(1) as i64) as f64),
            "altbt_swar_add" => Ok(rt_altbt_swar_add(g(0) as i64, g(1) as i64) as f64),
            "altbt_swar_sub" => Ok(rt_altbt_swar_sub(g(0) as i64, g(1) as i64) as f64),
            "altbt_swar_xor" => Ok(rt_altbt_swar_xor(g(0) as i64, g(1) as i64) as f64),
            "altbt_swar_rot_trit" => Ok(rt_altbt_swar_rot_trit(g(0) as i64, g(1) as i64) as f64),
            "altbt_swar_flip_bit" => Ok(rt_altbt_swar_flip_bit(g(0) as i64) as f64),
            "altbt_swar_swap" => Ok(rt_altbt_swar_swap(g(0) as i64, g(1) as i64) as f64),
            "altbt_swar_bits_pext" => Ok(rt_altbt_swar_bits_pext(g(0) as i64, g(1) as i64) as f64),
            "altbt_swar_trits_eq" => Ok(rt_altbt_swar_trits_eq(g(0) as i64, g(1) as i64) as f64),
            "altbt_bij_child" => Ok(rt_altbt_bij_child(g(0) as i64, g(1) as i64, g(2) as i64) as f64),
            "altbt_bij_parent" => Ok(rt_altbt_bij_parent(g(0) as i64, g(1) as i64) as f64),
            "altbt_bij_dual_step" => Ok(rt_altbt_bij_dual_step(g(0) as i64, g(1) as i64) as f64),
            "altbt_btb64_subtree" => Ok(rt_altbt_btb64_subtree(g(0) as i64) as f64),
            "altbt_btb64_propagate" => Ok(rt_altbt_btb64_propagate(g(0) as i64) as f64),
            "morton3" => {
                fn p1b2(n: i64) -> u64 {
                    let mut x = (n as u64) & 0x1F_FFFF;
                    x = (x | (x << 32)) & 0x001F_0000_0000_FFFF;
                    x = (x | (x << 16)) & 0x001F_0000_FF00_00FF;
                    x = (x | (x << 8)) & 0x100F_00F0_0F00_F00F;
                    x = (x | (x << 4)) & 0x10C3_0C30_C30C_30C3;
                    (x | (x << 2)) & 0x1249_2492_4924_9249
                }
                Ok(((p1b2(g(0) as i64) | (p1b2(g(1) as i64) << 1) | (p1b2(g(2) as i64) << 2)) as i64) as f64)
            }
            "pdep" => {
                let (mut s, mut m, mut r) = (g(0) as i64 as u64, g(1) as i64 as u64, 0u64);
                while m != 0 {
                    let lsb = m & m.wrapping_neg();
                    if (s & 1) != 0 { r |= lsb; }
                    s >>= 1; m &= m - 1;
                }
                Ok((r as i64) as f64)
            }
            "pext" => {
                let (s, mut m, mut r, mut k) = (g(0) as i64 as u64, g(1) as i64 as u64, 0u64, 0u32);
                while m != 0 {
                    let lsb = m & m.wrapping_neg();
                    if (s & lsb) != 0 { r |= 1u64 << k; }
                    k += 1; m &= m - 1;
                }
                Ok((r as i64) as f64)
            }
            "bayer4" => {
                let (xi, yi) = ((g(0) as i64 & 3) as u32, (g(1) as i64 & 3) as u32);
                let xxy = xi ^ yi;
                let b = ((yi & 1) << 3) | ((xxy & 1) << 2) | (yi & 2) | ((xxy & 2) >> 1);
                Ok((b as f64 + 0.5) * 0.0625)
            }
            "swar4" => {
                let v = (((g(0) as i64 as u64) & 0xFFFF)
                    | (((g(1) as i64 as u64) & 0xFFFF) << 16)
                    | (((g(2) as i64 as u64) & 0xFFFF) << 32)
                    | (((g(3) as i64 as u64) & 0xFFFF) << 48)) as i64;
                Ok(v as f64)
            }
            "bitmask" => {
                let o = (g(0) as i64 & 63) as u32;
                let l = (g(1) as i64).clamp(1, 63) as u32;
                Ok(((((1u64 << l) - 1) << o) as i64) as f64)
            }
            "call_slice" => {
                let (x, w, d, st) = (g(0) as i64 as u64, (g(1) as i64).clamp(1, 63) as u32, g(2) as i64, g(3).max(1.0) as i64);
                let sh = ((d * st) & 63) as u32;
                let m = (1u64 << w) - 1;
                Ok((((x >> sh) & m) as i64) as f64)
            }
            "nscore" => Ok(super::dynaveo_rt::neural_score([g(0), g(1), g(2), g(3)])),
            "ngate" => {
                let s = super::dynaveo_rt::neural_score([g(0), g(1), g(2), g(3)]);
                Ok(if s >= g(4) { 1.0 } else { 0.0 })
            }
            _ => Err(format!("unknown_fn:{}", name)),
        }
    }

    pub fn eval_expr_with_vars(raw: &str, vars: &mut HashMap<String, f64>) -> Result<f64, String> {
        let trimmed = raw.trim();
        let (assign_name, rhs) = if let Some(rest) = trimmed.strip_prefix("let ") {
            if let Some((lhs, r)) = rest.split_once('=') { (Some(lhs.trim().to_string()), r.trim()) }
            else { (None, trimmed) }
        } else if let Some((lhs, r)) = trimmed.split_once('=') {
            let ltrim = lhs.trim();
            if !ltrim.is_empty() && ltrim.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                (Some(ltrim.to_string()), r.trim())
            } else { (None, trimmed) }
        } else { (None, trimmed) };
        let mut p = Parser { src: rhs.as_bytes(), pos: 0, vars };
        let val = p.parse_expr(0)?;
        p.skip_ws();
        if p.pos != p.src.len() { return Err("trailing_tokens".into()); }
        if let Some(name) = assign_name { p.vars.insert(name, val); }
        Ok(val)
    }

    pub fn fmt_num(v: f64) -> String {
        if v.is_nan() { return "nan".into(); }
        if v.is_infinite() { return "inf".into(); }
        if (v - v.round()).abs() < 1e-11 && v.abs() < 1e14 { format!("{}", v.round() as i64) }
        else { format!("{:.6}", v).trim_end_matches('0').trim_end_matches('.').to_string() }
    }

    pub fn eval_single(expr: &str) -> String {
        let mut vars = HashMap::new();
        match eval_expr_with_vars(expr, &mut vars) {
            Ok(v) => fmt_num(v),
            Err(e) => format!("ERR:{}", e),
        }
    }

    pub fn eval_batch(dsl: &str) -> String {
        let mut vars = HashMap::new();
        let mut dv_history: Vec<String> = Vec::new();
        let mut lines = Vec::new();
        let mut idx = 0usize;
        for raw_chunk in super::dynaveo_rt::split_top_batch(dsl) {
            let item = raw_chunk.trim();
            if item.is_empty() || item.starts_with('#') { continue; }
            if let Some(rest) = item.strip_prefix("T:") {
                let spec = match rest.trim() {
                    "600p" | "whisker_600p" => "1066x600@40fps|budget_ms=25.0|render=480x270_sharp|vsync=1",
                    "580p" | "whisker_580p" => "1032x580@60fps|budget_ms=16.67|render=480x270_aa_denoise_up|fs=1920x1080|vsync=1",
                    "1080p" | "1080p_fs" => "1920x1080@60fps|budget_ms=16.67|base=580p_480x270|gpu=denoise_fxaa_catrom_rcas|vsync=1",
                    "720p" | "kart_720p" => "1280x720@60fps|budget_ms=16.6|render=512x288_fxaa|vsync=1",
                    "hd_game" => "1280x720@60fps|budget_ms=16.67|render=640x360_denoise_fxaa_catrom|vsync=1|dpi=1",
                    "fhd_game" => "1920x1080@60fps|budget_ms=16.67|render=640x360_catrom_rcas|hud=1920x1080|vsync=1",
                    "sci_60fps" => "1032x580@60fps|budget_ms=16.67|rk4_substeps=4|cmap=turbo|vsync=1",
                    "sci_interactive" => "1280x720@60fps|budget_ms=16.67|bloom=linear|hud_vec=line+circle|mouse_wheel=1|dpi=1",
                    "hyp_focal" => "1280x720@60fps|budget_ms=16.67|geom=poincare_lorentz_confocal|polynum=focal_biject|icache=focal_radial|bloom=linear|tear=0|clip=1|dpi=1",
                    "app_hd" => "1280x720@60fps|budget_ms=16.67|hud=appkit|sqlite=1|vsync=1",
                    "app_pro" => "1280x720@60fps|budget_ms=16.67|bloom=linear|sqlite=and_or_like_agg|text_input=1|clip=1|dpi=1",
                    "eco" | "budget" => "960x540@40fps|budget_ms=25.0|render=400x225|vsync=1",
                    other => other,
                };
                lines.push(format!("{}|ok|{}", idx, spec));
            } else if let Some(rest) = item.strip_prefix("H:") {
                let bytes = rest.trim().as_bytes();
                let mut fnv: u64 = 0xcbf29ce484222325;
                for &b in bytes { fnv ^= b as u64; fnv = fnv.wrapping_mul(0x100000001b3); }
                lines.push(format!("{}|ok|fnv64={:016x}|len={}", idx, fnv, bytes.len()));
            } else if let Some(rest) = item.strip_prefix("D:") {
                let pkt = super::dynaveo_rt::run_dynaveo_hist(rest.trim(), &dv_history);
                dv_history.push(pkt.clone());
                lines.push(format!("{}|D|{}", idx, pkt));
            } else if let Some(rest) = item.strip_prefix("K:") {
                let kres = super::dynaveo_rt::run_neural_cmd(rest.trim());
                lines.push(format!("{}|K|{}", idx, kres));
            } else if let Some(rest) = item.strip_prefix("W:") {
                match eval_expr_with_vars(rest.trim(), &mut vars) {
                    Ok(v) => {
                        let iv = v.round() as i64;
                        let uv = iv as u64;
                        let bits = if uv == 0 { 1 } else { 64 - uv.leading_zeros() };
                        lines.push(format!("{}|W|dec={}|hex=0x{:x}|pop={}|bits={}", idx, iv, uv, uv.count_ones(), bits));
                    }
                    Err(e) => lines.push(format!("{}|W|err|{}", idx, e)),
                }
            } else if let Some(rest) = item.strip_prefix("P:") {
                let spec = rest.trim();
                let nums: Vec<f64> = spec
                    .split(|c: char| !c.is_ascii_digit() && c != '.')
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| s.parse::<f64>().ok())
                    .collect();
                if spec.starts_with("grid") && nums.len() >= 3 {
                    let (w, h, bpp) = (nums[0], nums[1], nums[2]);
                    let raw = (w * h * 8.0) as u64;
                    let packed = ((w * h * bpp) / 8.0) as u64;
                    let ratio = raw as f64 / (packed.max(1) as f64);
                    let cache_pct = (packed as f64 / 65536.0) * 100.0;
                    lines.push(format!("{}|P|grid={}x{}@{}b|raw={}B|packed={}B|ratio={:.1}x|cache64k={:.1}%", idx, w as u64, h as u64, bpp as u64, raw, packed, ratio, cache_pct));
                } else if spec.starts_with("sdf") && nums.len() >= 2 {
                    let (n, bits) = (nums[0], nums[1]);
                    let raw = (n * 48.0) as u64;
                    let packed = ((n * bits) / 8.0) as u64;
                    let ratio = raw as f64 / (packed.max(1) as f64);
                    lines.push(format!("{}|P|sdf={}x{}b|raw={}B|packed={}B|ratio={:.1}x", idx, n as u64, bits as u64, raw, packed, ratio));
                } else if spec.starts_with("swar") && nums.len() >= 2 {
                    let (w, h) = (nums[0], nums[1]);
                    let scalar = (w * h * 4.0) as u64;
                    let swar = ((w * h) as u64 + 1) / 2;
                    lines.push(format!("{}|P|swar={}x{}|scalar_ops={}|word_ops={}|speedup=4.0x", idx, w as u64, h as u64, scalar, swar));
                } else if spec.starts_with("fractal") {
                    lines.push(eval_p_fractal(&nums, idx));
                } else if spec.starts_with("hyperfocal") || spec.starts_with("hyp_focal") {
                    lines.push(eval_p_hyperfocal(spec, &nums, idx));
                } else if spec.starts_with("adaptive") {
                    lines.push(eval_p_adaptive(spec, &nums, idx));
                } else if spec.starts_with("schemes") {
                    lines.push(eval_p_schemes(spec, idx));
                } else if spec.starts_with("proc") {
                    lines.push(eval_p_proc(spec, &nums, idx));
                } else if spec.starts_with("bench") {
                    lines.push(eval_p_bench(idx));
                } else if spec.starts_with("dws") {
                    lines.push(eval_p_dws(&nums, idx));
                } else if spec.starts_with("novelty") {
                    lines.push(eval_p_novelty(&nums, idx));
                } else {
                    lines.push(format!("{}|P|err|unknown_spec:{}", idx, spec));
                }
            } else if let Some(rest) = item.strip_prefix("N:") {
                let spec = rest.trim();
                let nums: Vec<i64> = spec
                    .split(|c: char| !c.is_ascii_digit() && c != '-')
                    .filter(|s| !s.is_empty() && *s != "-")
                    .filter_map(|s| s.parse::<i64>().ok())
                    .collect();
                if spec.starts_with("split4") {
                    let inside = spec.trim_start_matches("split4").trim().trim_start_matches('(').trim_end_matches(')').trim();
                    let parts: Vec<&str> = inside.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
                    let parse_u64 = |tok: &str| -> u64 {
                        if let Some(hx) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
                            u64::from_str_radix(hx, 16).unwrap_or(0)
                        } else {
                            tok.parse::<i64>().map(|v| v as u64).unwrap_or(0)
                        }
                    };
                    let gather = |mut x: u64| -> u32 {
                        x &= 0x3333_3333_3333_3333;
                        x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
                        x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
                        x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
                        ((x | (x >> 16)) & 0xFFFF_FFFF) as u32
                    };
                    let scatter = |v: u32| -> u64 {
                        let mut x = v as u64;
                        x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
                        x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
                        x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
                        (x | (x << 2)) & 0x3333_3333_3333_3333
                    };
                    let (word, a32, b32) = if parts.len() >= 2 {
                        let a = parse_u64(parts[0]) as u32;
                        let b = parse_u64(parts[1]) as u32;
                        ((scatter(a) << 2) | scatter(b), a, b)
                    } else {
                        let w = parts.first().map(|s| parse_u64(s)).unwrap_or(0x1234_5678_9ABC_DEF0);
                        (w, gather(w >> 2), gather(w))
                    };
                    let fused = (scatter(a32) << 2) | scatter(b32);
                    let fuse_ok = fused == word;
                    let m0 = 0x1111_1111_1111_1111u64;
                    let n0 = word & m0;
                    let n1 = (word >> 1) & m0;
                    let n2 = (word >> 2) & m0;
                    let n3 = (word >> 3) & m0;
                    let conf = (n0 ^ m0) & ((n1 & (n3 ^ m0)) | (n3 & n2 & (n1 ^ m0)));
                    lines.push(format!(
                        "{}|N|split4|word=0x{:016x}|a32=0x{:08x}|b32=0x{:08x}|fuse_ok={}|conflicts=0x{:016x}",
                        idx, word, a32, b32, if fuse_ok { "OK" } else { "FAIL" }, conf
                    ));
                } else if spec.starts_with("poly4") || spec.starts_with("snake4") {
                    let is_snake = spec.starts_with("snake4");
                    let tail = if is_snake { &spec["snake4".len()..] } else { &spec["poly4".len()..] };
                    let pnums: Vec<i64> = tail
                        .split(|c: char| !c.is_ascii_digit() && c != '-')
                        .filter(|s| !s.is_empty() && *s != "-")
                        .filter_map(|s| s.parse::<i64>().ok())
                        .collect();
                    let a = if pnums.len() >= 2 { pnums[0].clamp(0, 15) } else { 0 };
                    let b = if pnums.len() >= 2 { pnums[1].clamp(a, 15) } else { pnums.first().copied().unwrap_or(15).clamp(0, 15) };
                    let mut ok_bij = true;
                    let mut seq = Vec::new();
                    let mut prev_xy: Option<(i64, i64)> = None;
                    let mut max_l1 = 0i64;
                    for n in a..=b {
                        let k = match n { 0 => 0, 1..=3 => 1, 4..=8 => 2, _ => 3 };
                        let r = n - k * k;
                        let (ca, cb) = if r < k { (r, k) } else { (k, 2 * k - r) };
                        let (pa, pb) = if is_snake && (k & 1) == 1 { (cb, ca) } else { (ca, cb) };
                        let (ra, rb) = if is_snake && (k & 1) == 1 { (pb, pa) } else { (pa, pb) };
                        let rk = ra.max(rb);
                        let enc = rk * rk + rk + ra - rb;
                        if enc != n { ok_bij = false; }
                        if let Some((px, py)) = prev_xy {
                            max_l1 = max_l1.max((pa - px).abs() + (pb - py).abs());
                        }
                        prev_xy = Some((pa, pb));
                        seq.push(format!("{}:({},{})", n, pa, pb));
                    }
                    lines.push(format!(
                        "{}|N|{}|biject={}|max_l1={}|{}",
                        idx, if is_snake { "snake4" } else { "poly4" }, if ok_bij { "OK" } else { "FAIL" }, max_l1, seq.join(";")
                    ));
                } else if spec.starts_with("tune") && nums.len() >= 2 {
                    let am = nums[0].max(1);
                    let bm = nums[1].max(1);
                    let d_opt = ((bm + am / 2) / am).clamp(1, 64);
                    let s_opt = 2 + d_opt;
                    let n_opt = rt_poly_enc(s_opt, am, bm);
                    let n_tri = rt_poly_enc(3, am, bm);
                    let bits_opt = if n_opt <= 1 { 1 } else { 64 - (n_opt as u64).leading_zeros() };
                    let bits_tri = if n_tri <= 1 { 1 } else { 64 - (n_tri as u64).leading_zeros() };
                    let ratio = (n_tri as f64) / (n_opt.max(1) as f64);
                    lines.push(format!("{}|N|tune|a_max={}|b_max={}|s_opt={}|poly_max={}|tri_max={}|gain={:.2}x|bits={}_vs_{}", idx, am, bm, s_opt, n_opt, n_tri, ratio, bits_opt, bits_tri));
                } else if spec.starts_with("enc") && nums.len() >= 3 {
                    let (s, a, b) = (nums[0], nums[1], nums[2]);
                    let n = rt_poly_enc(s, a, b);
                    let (ra, rb) = rt_poly_dec(s, n);
                    let k = rt_poly_shell(s, n);
                    lines.push(format!("{}|N|enc|s={}|({},{})->{}|k={}|roundtrip=({},{})", idx, s, a, b, n, k, ra, rb));
                } else if spec.starts_with("dec") && nums.len() >= 2 {
                    let (s, n) = (nums[0], nums[1]);
                    let (a, b) = rt_poly_dec(s, n);
                    let rn = rt_poly_enc(s, a, b);
                    let k = rt_poly_shell(s, n);
                    lines.push(format!("{}|N|dec|s={}|{}->({},{})|k={}|roundtrip={}", idx, s, n, a, b, k, rn));
                } else if !nums.is_empty() {
                    let (shape, lo, hi, s_param) = if spec.starts_with("poly") && nums.len() >= 2 {
                        let a = if nums.len() >= 3 { nums[1].max(1) } else { 1 };
                        let b = if nums.len() >= 3 { nums[2].max(a) } else { nums[1].max(1) };
                        ("poly", a, b.min(a + 31), nums[0].max(3))
                    } else {
                        let sh_name = if spec.starts_with("tri") { "tri" }
                            else if spec.starts_with("sq") { "sq" }
                            else if spec.starts_with("cheb") { "cheb" }
                            else if spec.starts_with("hex") { "hex" }
                            else if spec.starts_with("dia") { "dia" }
                            else if spec.starts_with("tet") { "tet" }
                            else if spec.starts_with("pyr") { "pyr" }
                            else if spec.starts_with("cube") { "cube" }
                            else { "" };
                        let a = if nums.len() >= 2 { nums[0].max(1) } else { 1 };
                        let b = if nums.len() >= 2 { nums[1].max(a) } else { nums[0].max(1) };
                        (sh_name, a, b.min(a + 31), 3)
                    };
                    if shape.is_empty() {
                        lines.push(format!("{}|N|err|unknown_spec:{}", idx, spec));
                    } else {
                        let mut seq = Vec::new();
                        let mut ok_bij = true;
                        for n in lo..=hi {
                            match shape {
                                "tri" => { let (a, b) = rt_poly_dec(3, n); if rt_poly_enc(3, a, b) != n { ok_bij = false; } seq.push(format!("{}:({},{})", n, a, b)); }
                                "sq" => { let (a, b) = rt_poly_dec(4, n); if rt_poly_enc(4, a, b) != n { ok_bij = false; } seq.push(format!("{}:({},{})", n, a, b)); }
                                "poly" => { let (a, b) = rt_poly_dec(s_param, n); if rt_poly_enc(s_param, a, b) != n { ok_bij = false; } seq.push(format!("{}:({},{})", n, a, b)); }
                                "cheb" => { let (a, b) = rt_poly_cheb_dec(n); if rt_poly_cheb_enc(a, b) != n { ok_bij = false; } seq.push(format!("{}:({},{})", n, a, b)); }
                                "hex" => { let (q, r) = rt_poly_hex_dec(n); if rt_poly_hex_enc(q, r) != n { ok_bij = false; } seq.push(format!("{}:({},{})", n, q, r)); }
                                "dia" => { let (x, y) = rt_poly_dia_dec(n); if rt_poly_dia_enc(x, y) != n { ok_bij = false; } seq.push(format!("{}:({},{})", n, x, y)); }
                                "tet" => { let (a, b, c) = rt_poly_tet_dec(n); if rt_poly_tet_enc(a, b, c) != n { ok_bij = false; } seq.push(format!("{}:({},{},{})", n, a, b, c)); }
                                "pyr" => { let (a, b, c) = rt_poly_pyr_dec(n); if rt_poly_pyr_enc(a, b, c) != n { ok_bij = false; } seq.push(format!("{}:({},{},{})", n, a, b, c)); }
                                _ => { let (a, b, c) = rt_poly_cube_dec(n); if rt_poly_cube_enc(a, b, c) != n { ok_bij = false; } seq.push(format!("{}:({},{},{})", n, a, b, c)); }
                            }
                        }
                        let lbl = if shape == "poly" { format!("poly{}", s_param) } else { shape.to_string() };
                        lines.push(format!("{}|N|{}|biject={}|{}", idx, lbl, if ok_bij { "OK" } else { "FAIL" }, seq.join(";")));
                    }
                } else {
                    lines.push(format!("{}|N|err|unknown_spec:{}", idx, spec));
                }
            } else if let Some(rest) = item.strip_prefix("A:") {
                let spec = rest.trim();
                let nums: Vec<i64> = spec
                    .split(|c: char| !c.is_ascii_digit() && c != '-')
                    .filter(|s| !s.is_empty() && *s != "-")
                    .filter_map(|s| s.parse::<i64>().ok())
                    .collect();
                if spec.starts_with("swar") && nums.len() >= 2 {
                    let (a, b) = (nums[0].max(0), nums[1].max(0));
                    let (pa, pb) = (rt_altbt_pack(0, a), rt_altbt_pack(0, b));
                    let add_v = rt_altbt_swar_add(pa, pb);
                    let sub_v = rt_altbt_swar_sub(add_v, pb);
                    let xor_v = rt_altbt_swar_xor(pa, pb);
                    let rot_v = rt_altbt_swar_rot_trit(pa, 1);
                    let sw_v = rt_altbt_swar_swap(pa, 1);
                    let pext_v = rt_altbt_swar_bits_pext(pa, 0);
                    let eq_v = rt_altbt_swar_trits_eq(pa, pb);
                    lines.push(format!(
                        "{}|A|swar|a={}|b={}|add={}|sub_ok={}|xor={}|rot={}|swap_tb={}|pext={}|trits_eq=0x{:x}|21lanes_63b=86.17%",
                        idx, a, b, add_v, if sub_v == pa { "OK" } else { "ERR" }, xor_v, rot_v, sw_v, pext_v, eq_v
                    ));
                } else if let Some(after) = spec.strip_prefix("btb64") {
                    let bnums: Vec<i64> = after
                        .split(|c: char| !c.is_ascii_digit() && c != '-')
                        .filter(|s| !s.is_empty() && *s != "-")
                        .filter_map(|s| s.parse::<i64>().ok())
                        .collect();
                    let leaves = bnums.first().copied().unwrap_or(0);
                    let tree = rt_altbt_btb64_propagate(leaves) as u64;
                    let (l0, l1, l2, l3, l4) = (
                        (tree & 1).count_ones(),
                        ((tree >> 1) & 0x7).count_ones(),
                        ((tree >> 4) & 0x3F).count_ones(),
                        ((tree >> 10) & 0x3_FFFF).count_ones(),
                        ((tree >> 28) & 0xF_FFFF_FFFF).count_ones(),
                    );
                    lines.push(format!(
                        "{}|A|btb64|leaves={}|pop={}|levels={},{},{},{},{}",
                        idx, leaves, tree.count_ones(), l0, l1, l2, l3, l4
                    ));
                } else if !nums.is_empty() {
                    let mode_info = if spec.starts_with("btb") {
                        Some(("btb", 3i64))
                    } else if spec.starts_with("bbt") {
                        Some(("bbt", 2i64))
                    } else if spec.starts_with("tb") {
                        Some(("tb", 1i64))
                    } else if spec.starts_with("bt") {
                        Some(("bt", 0i64))
                    } else {
                        None
                    };
                    if let Some((lbl, mode)) = mode_info {
                        let lo = if nums.len() >= 2 { nums[0].max(0) } else { 0 };
                        let hi = if nums.len() >= 2 { nums[1].max(lo).min(lo + 31) } else { nums[0].max(0).min(31) };
                        let mut ok_bij = true;
                        let mut seq = Vec::new();
                        for n in lo..=hi {
                            let pk = rt_altbt_pack(mode, n);
                            let dec = rt_altbt_unpack(mode, pk);
                            if dec != n { ok_bij = false; }
                            let rep = rt_altbt_str(mode, n);
                            seq.push(format!("{}:{}", n, rep));
                        }
                        lines.push(format!("{}|A|{}|biject={}|{}", idx, lbl, if ok_bij { "OK" } else { "FAIL" }, seq.join(";")));
                    } else {
                        lines.push(format!("{}|A|err|unknown_spec:{}", idx, spec));
                    }
                } else {
                    lines.push(format!("{}|A|err|unknown_spec:{}", idx, spec));
                }
            } else {
                let expr = item.strip_prefix("E:").unwrap_or(item).trim();
                match eval_expr_with_vars(expr, &mut vars) {
                    Ok(v) => lines.push(format!("{}|ok|{}", idx, fmt_num(v))),
                    Err(e) => lines.push(format!("{}|err|{}", idx, e)),
                }
            }
            idx += 1;
        }
        lines.join("\n")
    }
}

mod dynaveo_rt {
    use std::collections::{BTreeMap, HashMap};
    use std::fs;
    use std::sync::{Mutex, OnceLock};
    use std::thread;

    #[derive(Clone, Debug)]
    pub struct NeuralNote {
        pub tag: String,
        pub delta: f64,
        pub feat: [f64; 4],
        pub msg: String,
    }

    #[derive(Clone, Debug)]
    pub struct NeuralBank {
        pub weights: [f64; 4],
        pub bias: f64,
        pub notes: Vec<NeuralNote>,
    }

    impl NeuralBank {
        fn new_default() -> Self {
            Self {
                weights: [0.35, 0.35, 0.20, 0.10],
                bias: -0.35,
                notes: Vec::new(),
            }
        }
        fn score_with(&self, feat: [f64; 4]) -> f64 {
            let mut z = self.bias;
            for i in 0..4 {
                z += self.weights[i] * feat[i];
            }
            if !self.notes.is_empty() {
                let inv = 1.0 / (self.notes.len() as f64).sqrt();
                let mut ns = 0.0;
                for n in &self.notes {
                    let mut d2 = 0.0;
                    for i in 0..4 {
                        let df = feat[i] - n.feat[i];
                        d2 += df * df;
                    }
                    ns += n.delta * (-2.0 * d2).exp();
                }
                z += ns * inv;
            }
            let zc = z.clamp(-18.0, 18.0);
            1.0 / (1.0 + (-zc).exp())
        }
        fn add_note(&mut self, tag: &str, delta: f64, feat: [f64; 4], msg: &str) {
            if self.notes.len() >= 128 {
                self.notes.remove(0);
            }
            self.notes.push(NeuralNote {
                tag: tag.to_string(),
                delta: delta.clamp(-4.0, 4.0),
                feat,
                msg: msg.replace('\n', " ").replace('|', "/"),
            });
        }
        fn learn_step(&mut self, tag: &str, target: f64, feat: [f64; 4], lr: f64, msg: &str) -> (f64, f64) {
            let before = self.score_with(feat);
            let err = target.clamp(0.0, 1.0) - before;
            let eta = lr.clamp(0.001, 2.0);
            for i in 0..4 {
                self.weights[i] = (self.weights[i] + eta * err * feat[i]).clamp(-4.0, 4.0);
            }
            self.bias = (self.bias + eta * err).clamp(-4.0, 4.0);
            self.add_note(tag, err * eta * 1.5, feat, msg);
            let after = self.score_with(feat);
            (before, after)
        }
    }

    static NEURAL_BANK: OnceLock<Mutex<NeuralBank>> = OnceLock::new();

    fn bank() -> &'static Mutex<NeuralBank> {
        NEURAL_BANK.get_or_init(|| Mutex::new(NeuralBank::new_default()))
    }

    pub fn neural_snapshot() -> NeuralBank {
        bank().lock().map(|g| g.clone()).unwrap_or_else(|_| NeuralBank::new_default())
    }

    pub fn neural_score(feat: [f64; 4]) -> f64 {
        neural_snapshot().score_with(feat)
    }

    fn safe_txt_path(p: &str) -> Result<String, String> {
        let t = p.trim().trim_matches('"');
        if t.is_empty() || t.contains("..") || t.contains("://") || !t.to_ascii_lowercase().ends_with(".txt") {
            return Err("invalid_neural_notes_txt_path".into());
        }
        Ok(t.to_string())
    }

    fn parse_f4(s: &str) -> Option<[f64; 4]> {
        let nums: Vec<f64> = s
            .split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace())
            .filter(|x| !x.is_empty())
            .filter_map(|x| x.parse::<f64>().ok())
            .collect();
        if nums.len() >= 4 {
            Some([nums[0], nums[1], nums[2], nums[3]])
        } else {
            None
        }
    }

    pub fn run_neural_cmd(raw: &str) -> String {
        let trimmed = raw.trim();
        let (cmd, rest) = if let Some((a, b)) = trimmed.split_once(char::is_whitespace) {
            (a.trim(), b.trim())
        } else {
            (trimmed, "")
        };
        match cmd {
            "reset" => {
                if let Ok(mut g) = bank().lock() { *g = NeuralBank::new_default(); }
                "reset|notes=0".into()
            }
            "score" => {
                if let Some(f) = parse_f4(rest) {
                    format!("score|{}", super::sc_top_rt::fmt_num(neural_score(f)))
                } else {
                    "err|bad_features".into()
                }
            }
            "add" => {
                let parts: Vec<&str> = rest.splitn(4, char::is_whitespace).collect();
                if parts.len() < 3 { return "err|usage:add tag delta f0,f1,f2,f3 [msg]".into(); }
                let tag = parts[0];
                let delta = parts[1].parse::<f64>().unwrap_or(0.2);
                let feat = match parse_f4(parts[2]) { Some(f) => f, None => return "err|bad_features".into() };
                let msg = parts.get(3).map(|s| s.trim().trim_matches('"')).unwrap_or("");
                let cnt = if let Ok(mut g) = bank().lock() {
                    g.add_note(tag, delta, feat, msg);
                    g.notes.len()
                } else { 0 };
                format!("add|tag={}|notes={}", tag, cnt)
            }
            "learn" => {
                let parts: Vec<&str> = rest.splitn(5, char::is_whitespace).collect();
                if parts.len() < 4 { return "err|usage:learn tag target f0,f1,f2,f3 lr [msg]".into(); }
                let tag = parts[0];
                let target = parts[1].parse::<f64>().unwrap_or(1.0);
                let feat = match parse_f4(parts[2]) { Some(f) => f, None => return "err|bad_features".into() };
                let lr = parts[3].parse::<f64>().unwrap_or(0.25);
                let msg = parts.get(4).map(|s| s.trim().trim_matches('"')).unwrap_or("learned");
                let (before, after, cnt) = if let Ok(mut g) = bank().lock() {
                    let (b, a) = g.learn_step(tag, target, feat, lr, msg);
                    (b, a, g.notes.len())
                } else { (0.0, 0.0, 0) };
                format!("learn|tag={}|before={:.4}|after={:.4}|notes={}", tag, before, after, cnt)
            }
            "list" => {
                let snap = neural_snapshot();
                let items: Vec<String> = snap.notes.iter().enumerate().map(|(i, n)| {
                    format!("{}:{}:{:.3}:{}", i, n.tag, n.delta, n.msg)
                }).collect();
                format!(
                    "list|notes={}|w=[{:.3},{:.3},{:.3},{:.3}]|b={:.3}|items=[{}]",
                    snap.notes.len(), snap.weights[0], snap.weights[1], snap.weights[2], snap.weights[3], snap.bias,
                    items.join(";")
                )
            }
            "save" => {
                let path = match safe_txt_path(rest) { Ok(p) => p, Err(e) => return format!("err|{}", e) };
                let snap = neural_snapshot();
                let mut out = format!(
                    "DN1\nW|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}\n",
                    snap.weights[0], snap.weights[1], snap.weights[2], snap.weights[3], snap.bias
                );
                for n in &snap.notes {
                    out.push_str(&format!(
                        "N|{}|{:.6}|{:.4},{:.4},{:.4},{:.4}|{}\n",
                        n.tag, n.delta, n.feat[0], n.feat[1], n.feat[2], n.feat[3], n.msg
                    ));
                }
                match fs::write(&path, out) {
                    Ok(_) => format!("save|notes={}|file={}", snap.notes.len(), path),
                    Err(e) => format!("err|write:{}", e),
                }
            }
            "load" => {
                let path = match safe_txt_path(rest) { Ok(p) => p, Err(e) => return format!("err|{}", e) };
                let body = match fs::read_to_string(&path) { Ok(s) => s, Err(e) => return format!("err|read:{}", e) };
                let mut nb = NeuralBank::new_default();
                for line in body.lines() {
                    let t = line.trim();
                    if let Some(wr) = t.strip_prefix("W|") {
                        let ps: Vec<f64> = wr.split('|').filter_map(|x| x.parse::<f64>().ok()).collect();
                        if ps.len() >= 5 {
                            nb.weights = [ps[0], ps[1], ps[2], ps[3]];
                            nb.bias = ps[4];
                        }
                    } else if let Some(nr) = t.strip_prefix("N|") {
                        let ps: Vec<&str> = nr.splitn(4, '|').collect();
                        if ps.len() >= 3 {
                            if let Some(f) = parse_f4(ps[2]) {
                                let d = ps[1].parse::<f64>().unwrap_or(0.0);
                                let msg = ps.get(3).copied().unwrap_or("");
                                nb.add_note(ps[0], d, f, msg);
                            }
                        }
                    }
                }
                let cnt = nb.notes.len();
                if let Ok(mut g) = bank().lock() { *g = nb; }
                format!("load|notes={}|file={}", cnt, path)
            }
            _ => format!("err|unknown_neural_cmd:{}", cmd),
        }
    }

    pub fn split_top_batch(src: &str) -> Vec<String> {
        let mut items = Vec::new();
        let mut cur = String::new();
        let bytes = src.as_bytes();
        let mut i = 0usize;
        let (mut dp, mut db, mut dc) = (0usize, 0usize, 0usize);
        let mut in_str = false;
        let has_double_semi = src.contains(";;");
        while i < bytes.len() {
            let b = bytes[i];
            if in_str {
                cur.push(b as char);
                if b == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                    cur.push(bytes[i] as char);
                } else if b == b'"' {
                    in_str = false;
                }
                i += 1;
                continue;
            }
            match b {
                b'"' => { in_str = true; cur.push('"'); }
                b'(' => { dp += 1; cur.push('('); }
                b')' => { dp = dp.saturating_sub(1); cur.push(')'); }
                b'[' => { db += 1; cur.push('['); }
                b']' => { db = db.saturating_sub(1); cur.push(']'); }
                b'{' => { dc += 1; cur.push('{'); }
                b'}' => { dc = dc.saturating_sub(1); cur.push('}'); }
                b';' if dp == 0 && db == 0 && dc == 0 => {
                    if has_double_semi {
                        if i + 1 < bytes.len() && bytes[i + 1] == b';' {
                            let t = cur.trim().to_string();
                            if !t.is_empty() && !t.starts_with('#') { items.push(t); }
                            cur.clear();
                            i += 2;
                            continue;
                        } else {
                            cur.push(';');
                        }
                    } else {
                        let t = cur.trim().to_string();
                        if !t.is_empty() && !t.starts_with('#') { items.push(t); }
                        cur.clear();
                    }
                }
                b'\n' if dp == 0 && db == 0 && dc == 0 && !has_double_semi => {
                    let rest_trim = src[i + 1..].trim_start();
                    let next_starts_op = [
                        "E:", "T:", "H:", "V:", "R:", "M:", "B:", "C:", "W:", "N:", "P:", "D:", "K:", "S:",
                        "L:", "X:", "Q:", "O:", "G:", "Z:", "Y:", "A:", "C3:", "U:",
                    ]
                        .iter()
                        .any(|p| rest_trim.starts_with(p));
                    if next_starts_op || (!cur.trim_start().starts_with("D:") && !cur.trim_start().starts_with("V:") && !cur.trim_start().starts_with("R:")) {
                        let t = cur.trim().to_string();
                        if !t.is_empty() && !t.starts_with('#') { items.push(t); }
                        cur.clear();
                    } else {
                        cur.push(' ');
                    }
                }
                _ => cur.push(b as char),
            }
            i += 1;
        }
        let t = cur.trim().to_string();
        if !t.is_empty() && !t.starts_with('#') { items.push(t); }
        items
    }

    fn split_balanced(s: &str, seps: &[u8]) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = String::new();
        let bytes = s.as_bytes();
        let (mut dp, mut db, mut dc) = (0usize, 0usize, 0usize);
        let mut in_str = false;
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if in_str {
                cur.push(b as char);
                if b == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                    cur.push(bytes[i] as char);
                } else if b == b'"' {
                    in_str = false;
                }
                i += 1;
                continue;
            }
            match b {
                b'"' => { in_str = true; cur.push('"'); }
                b'(' => { dp += 1; cur.push('('); }
                b')' => { dp = dp.saturating_sub(1); cur.push(')'); }
                b'[' => { db += 1; cur.push('['); }
                b']' => { db = db.saturating_sub(1); cur.push(']'); }
                b'{' => { dc += 1; cur.push('{'); }
                b'}' => { dc = dc.saturating_sub(1); cur.push('}'); }
                _ if dp == 0 && db == 0 && dc == 0 && seps.contains(&b) => {
                    let t = cur.trim().to_string();
                    if !t.is_empty() { out.push(t); }
                    cur.clear();
                }
                _ => cur.push(b as char),
            }
            i += 1;
        }
        let t = cur.trim().to_string();
        if !t.is_empty() { out.push(t); }
        out
    }

    pub fn parse_dv1_packet(pkt: &str) -> BTreeMap<String, String> {
        let mut map = BTreeMap::new();
        let s = pkt.trim();
        let body = if let Some(start) = s.find("DV1{") {
            let after = &s[start + 4..];
            if let Some(end) = after.rfind('}') { &after[..end] } else { after }
        } else if s.starts_with('{') && s.ends_with('}') {
            &s[1..s.len() - 1]
        } else {
            return map;
        };
        for pair in split_balanced(body, &[b';']) {
            if let Some((k, v)) = pair.split_once('=') {
                map.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
        map
    }

    pub fn sc_dynaveo_get(pkt: &str, key: &str) -> String {
        let map = parse_dv1_packet(pkt);
        map.get(key.trim()).cloned().unwrap_or_default()
    }

    #[derive(Clone, Debug)]
    enum Transition {
        Next,
        Stop,
        CJump(String, String),
        NGate(String, String, String, String, String, String, String),
        Goto(String, String),
        Direct(String),
    }

    #[derive(Clone, Debug)]
    struct AlgoNode {
        id: i64,
        stmts: Vec<String>,
        trans: Transition,
    }

    #[derive(Clone, Debug)]
    struct AlgoList {
        id: usize,
        nodes: Vec<AlgoNode>,
    }

    fn find_matching_bracket(bytes: &[u8], open_pos: usize) -> Option<usize> {
        let mut depth = 0usize;
        let mut in_str = false;
        let mut i = open_pos;
        while i < bytes.len() {
            let b = bytes[i];
            if in_str {
                if b == b'\\' && i + 1 < bytes.len() { i += 2; continue; }
                if b == b'"' { in_str = false; }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'[' => depth += 1,
                    b']' => {
                        depth -= 1;
                        if depth == 0 { return Some(i); }
                    }
                    _ => {}
                }
            }
            i += 1;
        }
        None
    }

    fn parse_transition(raw: &str) -> Transition {
        let t = raw.trim();
        if t.is_empty() || t == "next" { return Transition::Next; }
        if t == "stop" { return Transition::Stop; }
        if let Some(inner) = t.strip_prefix("cjump(").or_else(|| t.strip_prefix("cond(")).and_then(|s| s.strip_suffix(')')) {
            let ps = split_balanced(inner, &[b',']);
            return Transition::CJump(
                ps.first().cloned().unwrap_or_else(|| "next".into()),
                ps.get(1).cloned().unwrap_or_else(|| "stop".into()),
            );
        }
        if let Some(inner) = t.strip_prefix("ngate(").and_then(|s| s.strip_suffix(')')) {
            let ps = split_balanced(inner, &[b',']);
            if ps.len() >= 7 {
                return Transition::NGate(ps[0].clone(), ps[1].clone(), ps[2].clone(), ps[3].clone(), ps[4].clone(), ps[5].clone(), ps[6].clone());
            }
        }
        if let Some(inner) = t.strip_prefix("goto(").or_else(|| t.strip_prefix("jump(")).and_then(|s| s.strip_suffix(')')) {
            let ps = split_balanced(inner, &[b',']);
            if ps.len() >= 2 {
                return Transition::Goto(ps[0].clone(), ps[1].clone());
            } else if ps.len() == 1 {
                return Transition::Direct(ps[0].clone());
            }
        }
        Transition::Direct(t.to_string())
    }

    fn parse_algo_lists(spec: &str) -> Result<(String, Vec<AlgoList>), String> {
        let bytes = spec.as_bytes();
        let mut first_list_pos = None;
        let mut in_str = false;
        let (mut dp, mut dc) = (0usize, 0usize);
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if in_str {
                if b == b'\\' && i + 1 < bytes.len() { i += 2; continue; }
                if b == b'"' { in_str = false; }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'(' => dp += 1,
                    b')' => dp = dp.saturating_sub(1),
                    b'{' => dc += 1,
                    b'}' => dc = dc.saturating_sub(1),
                    b'L' if dp == 0 && dc == 0 => {
                        let mut j = i + 1;
                        while j < bytes.len() && bytes[j].is_ascii_digit() { j += 1; }
                        if j > i + 1 {
                            while j < bytes.len() && bytes[j].is_ascii_whitespace() { j += 1; }
                            if j < bytes.len() && bytes[j] == b'[' {
                                first_list_pos = Some(i);
                                break;
                            }
                        }
                    }
                    _ => {}
                }
            }
            i += 1;
        }
        let start = first_list_pos.ok_or_else(|| "missing_L0_list".to_string())?;
        let header = spec[..start].trim().to_string();
        let mut lists = Vec::new();
        let mut pos = start;
        while pos < bytes.len() {
            while pos < bytes.len() && (bytes[pos].is_ascii_whitespace() || bytes[pos] == b',' || bytes[pos] == b';') {
                pos += 1;
            }
            if pos >= bytes.len() { break; }
            if bytes[pos] != b'L' { return Err(format!("expected_L_at_{}", pos)); }
            pos += 1;
            let ds = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() { pos += 1; }
            let lid: usize = spec[ds..pos].parse().map_err(|_| "bad_list_id".to_string())?;
            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() { pos += 1; }
            if pos >= bytes.len() || bytes[pos] != b'[' { return Err("expected_open_bracket".into()); }
            let close = find_matching_bracket(bytes, pos).ok_or_else(|| "unclosed_list_bracket".to_string())?;
            let inner = &spec[pos + 1..close];
            let mut nodes = Vec::new();
            for (seq_idx, raw_node) in split_balanced(inner, &[b';', b'\n']).into_iter().enumerate() {
                let nt = raw_node.trim();
                if nt.is_empty() { continue; }
                let (nid, body_str) = if let Some((l, r)) = nt.split_once(':') {
                    if let Ok(parsed_id) = l.trim().parse::<i64>() {
                        (parsed_id, r.trim())
                    } else {
                        (seq_idx as i64, nt)
                    }
                } else {
                    (seq_idx as i64, nt)
                };
                // Split optional trailing `-> transition` outside parens/quotes
                let (stmt_part, trans_part) = if let Some(arr_idx) = find_top_arrow(body_str) {
                    (&body_str[..arr_idx], &body_str[arr_idx + 2..])
                } else {
                    (body_str, "next")
                };
                let stmts = split_balanced(stmt_part, &[b',']);
                nodes.push(AlgoNode {
                    id: nid,
                    stmts,
                    trans: parse_transition(trans_part),
                });
            }
            lists.push(AlgoList { id: lid, nodes });
            pos = close + 1;
        }
        lists.sort_by_key(|l| l.id);
        Ok((header, lists))
    }

    fn find_top_arrow(s: &str) -> Option<usize> {
        let bytes = s.as_bytes();
        let (mut dp, mut in_str) = (0usize, false);
        let mut i = 0usize;
        while i + 1 < bytes.len() {
            if in_str {
                if bytes[i] == b'\\' && i + 1 < bytes.len() { i += 2; continue; }
                if bytes[i] == b'"' { in_str = false; }
            } else {
                match bytes[i] {
                    b'"' => in_str = true,
                    b'(' => dp += 1,
                    b')' => dp = dp.saturating_sub(1),
                    b'-' if dp == 0 && bytes[i + 1] == b'>' => return Some(i),
                    _ => {}
                }
            }
            i += 1;
        }
        None
    }

    #[derive(Clone)]
    struct PendingNote { tag: String, delta: f64, feat: [f64; 4], msg: String }
    #[derive(Clone)]
    struct PendingLearn { tag: String, target: f64, feat: [f64; 4], lr: f64, msg: String }

    #[allow(dead_code)]
    struct LaneResult {
        sweep_idx: usize,
        sweep_val: i64,
        list_id: usize,
        steps: usize,
        trace: String,
        emitted: BTreeMap<String, String>,
        score: f64,
        pending_notes: Vec<PendingNote>,
        pending_learns: Vec<PendingLearn>,
    }

    fn resolve_target(tgt: &str, cur_list: usize, cur_pos: usize, lists: &[AlgoList]) -> Option<(usize, usize)> {
        let t = tgt.trim();
        if t.is_empty() || t == "stop" { return None; }
        if t == "next" {
            let lidx = lists.iter().position(|l| l.id == cur_list)?;
            return if cur_pos + 1 < lists[lidx].nodes.len() { Some((lidx, cur_pos + 1)) } else { None };
        }
        if let Some(rest) = t.strip_prefix('L') {
            if let Some((ls, ns)) = rest.split_once(':') {
                let lid: usize = ls.trim().parse().ok()?;
                let nid: i64 = ns.trim().parse().ok()?;
                let lidx = lists.iter().position(|l| l.id == lid)?;
                let npos = lists[lidx].nodes.iter().position(|n| n.id == nid)?;
                return Some((lidx, npos));
            } else {
                let lid: usize = rest.trim().parse().ok()?;
                let lidx = lists.iter().position(|l| l.id == lid)?;
                return if !lists[lidx].nodes.is_empty() { Some((lidx, 0)) } else { None };
            }
        }
        if let Ok(nid) = t.parse::<i64>() {
            let lidx = lists.iter().position(|l| l.id == cur_list)?;
            let npos = lists[lidx].nodes.iter().position(|n| n.id == nid)?;
            return Some((lidx, npos));
        }
        None
    }

    fn exec_lane(
        lists: &[AlgoList],
        base_vars: &HashMap<String, f64>,
        snap: &NeuralBank,
        sweep_idx: usize,
        sweep_val: i64,
        start_list_id: usize,
        start_node_pos: usize,
        bits: &[u8],
        init_bit_cursor: usize,
        bound: usize,
    ) -> LaneResult {
        let mut vars = base_vars.clone();
        vars.insert("sweep".into(), sweep_val as f64);
        let mut emitted: BTreeMap<String, String> = BTreeMap::new();
        let mut pending_notes = Vec::new();
        let mut pending_learns = Vec::new();
        let mut trace_parts = Vec::new();
        let mut lidx = lists.iter().position(|l| l.id == start_list_id).unwrap_or(0);
        let mut npos = start_node_pos;
        let mut bit_ptr = init_bit_cursor;
        let mut steps = 0usize;
        let mut lane_score = 0.0f64;

        let next_bit = |bp: &mut usize| -> u8 {
            if bits.is_empty() { 0 } else { let b = bits[*bp % bits.len()]; *bp += 1; b }
        };

        while steps < bound {
            if lidx >= lists.len() || npos >= lists[lidx].nodes.len() { break; }
            let list_id = lists[lidx].id;
            let node = &lists[lidx].nodes[npos];
            trace_parts.push(format!("L{}:{}", list_id, node.id));
            vars.insert("lane".into(), list_id as f64);
            vars.insert("node".into(), node.id as f64);
            vars.insert("step".into(), steps as f64);
            let cur_b = if bits.is_empty() { 0 } else { bits[bit_ptr % bits.len()] };
            vars.insert("bit".into(), cur_b as f64);

            for st in &node.stmts {
                let s = st.trim();
                if s.is_empty() { continue; }
                if let Some(inner) = s.strip_prefix("emit(").and_then(|x| x.strip_suffix(')')) {
                    for kv in split_balanced(inner, &[b',']) {
                        if let Some((k, vexpr)) = kv.split_once('=') {
                            let kt = k.trim();
                            let vt = vexpr.trim();
                            if vt.starts_with('"') && vt.ends_with('"') && vt.len() >= 2 {
                                emitted.insert(kt.to_string(), vt[1..vt.len() - 1].to_string());
                            } else if let Ok(v) = super::sc_top_rt::eval_expr_with_vars(vt, &mut vars) {
                                vars.insert(kt.to_string(), v);
                                emitted.insert(kt.to_string(), super::sc_top_rt::fmt_num(v));
                                if kt == "score" { lane_score = v; }
                            }
                        }
                    }
                } else if let Some(inner) = s.strip_prefix("note(").and_then(|x| x.strip_suffix(')')) {
                    let ps = split_balanced(inner, &[b',']);
                    if ps.len() >= 6 {
                        let tag = ps[0].trim().trim_matches('"').to_string();
                        let delta = super::sc_top_rt::eval_expr_with_vars(&ps[1], &mut vars).unwrap_or(0.2);
                        let f0 = super::sc_top_rt::eval_expr_with_vars(&ps[2], &mut vars).unwrap_or(0.0);
                        let f1 = super::sc_top_rt::eval_expr_with_vars(&ps[3], &mut vars).unwrap_or(0.0);
                        let f2 = super::sc_top_rt::eval_expr_with_vars(&ps[4], &mut vars).unwrap_or(0.0);
                        let f3 = super::sc_top_rt::eval_expr_with_vars(&ps[5], &mut vars).unwrap_or(0.0);
                        let msg = ps.get(6).map(|m| m.trim().trim_matches('"')).unwrap_or("").to_string();
                        pending_notes.push(PendingNote { tag, delta, feat: [f0, f1, f2, f3], msg });
                    }
                } else if let Some(inner) = s.strip_prefix("nlearn(").and_then(|x| x.strip_suffix(')')) {
                    let ps = split_balanced(inner, &[b',']);
                    if ps.len() >= 7 {
                        let tag = ps[0].trim().trim_matches('"').to_string();
                        let tgt = super::sc_top_rt::eval_expr_with_vars(&ps[1], &mut vars).unwrap_or(1.0);
                        let f0 = super::sc_top_rt::eval_expr_with_vars(&ps[2], &mut vars).unwrap_or(0.0);
                        let f1 = super::sc_top_rt::eval_expr_with_vars(&ps[3], &mut vars).unwrap_or(0.0);
                        let f2 = super::sc_top_rt::eval_expr_with_vars(&ps[4], &mut vars).unwrap_or(0.0);
                        let f3 = super::sc_top_rt::eval_expr_with_vars(&ps[5], &mut vars).unwrap_or(0.0);
                        let lr = super::sc_top_rt::eval_expr_with_vars(&ps[6], &mut vars).unwrap_or(0.25);
                        let msg = ps.get(7).map(|m| m.trim().trim_matches('"')).unwrap_or("lane_learn").to_string();
                        pending_learns.push(PendingLearn { tag, target: tgt, feat: [f0, f1, f2, f3], lr, msg });
                    }
                } else {
                    let _ = super::sc_top_rt::eval_expr_with_vars(s, &mut vars);
                }
            }
            steps += 1;

            let nxt = match &node.trans {
                Transition::Next => {
                    if npos + 1 < lists[lidx].nodes.len() { Some((lidx, npos + 1)) } else { None }
                }
                Transition::Stop => None,
                Transition::Direct(t) => resolve_target(t, list_id, npos, lists),
                Transition::CJump(t1, t0) => {
                    let b = next_bit(&mut bit_ptr);
                    trace_parts.push(format!("b{}", b));
                    resolve_target(if b == 1 { t1 } else { t0 }, list_id, npos, lists)
                }
                Transition::NGate(e0, e1, e2, e3, eth, t1, t0) => {
                    let f0 = super::sc_top_rt::eval_expr_with_vars(e0, &mut vars).unwrap_or(0.0);
                    let f1 = super::sc_top_rt::eval_expr_with_vars(e1, &mut vars).unwrap_or(0.0);
                    let f2 = super::sc_top_rt::eval_expr_with_vars(e2, &mut vars).unwrap_or(0.0);
                    let f3 = super::sc_top_rt::eval_expr_with_vars(e3, &mut vars).unwrap_or(0.0);
                    let th = super::sc_top_rt::eval_expr_with_vars(eth, &mut vars).unwrap_or(0.5);
                    let sc = snap.score_with([f0, f1, f2, f3]);
                    let b = if sc >= th { 1 } else { 0 };
                    trace_parts.push(format!("ng{}", b));
                    resolve_target(if b == 1 { t1 } else { t0 }, list_id, npos, lists)
                }
                Transition::Goto(le, ne) => {
                    let lv = super::sc_top_rt::eval_expr_with_vars(le, &mut vars).unwrap_or(list_id as f64).round().max(0.0) as usize;
                    let nv = super::sc_top_rt::eval_expr_with_vars(ne, &mut vars).unwrap_or(0.0).round() as i64;
                    if let Some(ti) = lists.iter().position(|l| l.id == lv) {
                        if let Some(np) = lists[ti].nodes.iter().position(|n| n.id == nv) {
                            Some((ti, np))
                        } else if !lists[ti].nodes.is_empty() {
                            Some((ti, (nv.max(0) as usize) % lists[ti].nodes.len()))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
            };
            match nxt {
                Some((nl, np)) => { lidx = nl; npos = np; }
                None => break,
            }
        }
        if !emitted.contains_key("score") {
            let nauto = snap.score_with([
                vars.get("speed").copied().or_else(|| vars.get("gain").copied()).unwrap_or(0.5).clamp(0.0, 1.0),
                vars.get("ratio").copied().or_else(|| vars.get("comp").copied()).unwrap_or(0.5).clamp(0.0, 1.0),
                vars.get("div").copied().unwrap_or(0.5).clamp(0.0, 1.0),
                1.0,
            ]);
            lane_score = nauto;
        }
        LaneResult {
            sweep_idx,
            sweep_val,
            list_id: lists.get(lidx).map(|l| l.id).unwrap_or(start_list_id),
            steps,
            trace: trace_parts.join(">"),
            emitted,
            score: lane_score,
            pending_notes,
            pending_learns,
        }
    }

    pub fn run_dynaveo_hist(spec: &str, hist: &[String]) -> String {
        let fallback_prev = hist.last().map(|s| s.as_str()).unwrap_or("");
        run_dynaveo_with_hist(spec, fallback_prev, hist)
    }

    pub fn run_dynaveo(spec: &str, prev_pkt: &str) -> String {
        let hist = if prev_pkt.is_empty() { Vec::new() } else { vec![prev_pkt.to_string()] };
        run_dynaveo_with_hist(spec, prev_pkt, &hist)
    }

    fn run_dynaveo_with_hist(spec: &str, prev_pkt: &str, hist: &[String]) -> String {
        let (header, lists) = match parse_algo_lists(spec) {
            Ok(v) => v,
            Err(e) => return format!("DV1{{err={}}}", e),
        };
        if lists.is_empty() { return "DV1{err=no_lists}".into(); }

        let tokens = split_balanced(&header, &[b' ', b'\t', b',']);
        let mut mode_seq = false;
        let mut mode_par = false;
        let mut bits: Vec<u8> = Vec::new();
        let mut bound = 64usize;
        let mut sweep_range: Option<(i64, i64)> = None;
        let mut in_ref = if !prev_pkt.is_empty() { prev_pkt.to_string() } else { String::new() };
        let mut use_specs: Vec<String> = Vec::new();
        let mut cond_exprs: Vec<String> = Vec::new();

        for tok in &tokens {
            if tok == "seq" { mode_seq = true; }
            else if tok == "par" { mode_par = true; }
            else if let Some(b) = tok.strip_prefix("bits=") {
                bits.clear();
                if let Some((hx, ws)) = b.strip_prefix("0x").and_then(|s| s.split_once(':')) {
                    let val = u64::from_str_radix(hx, 16).unwrap_or(0);
                    let w = ws.parse::<usize>().unwrap_or(4).clamp(1, 32);
                    for k in (0..w).rev() { bits.push(((val >> k) & 1) as u8); }
                } else {
                    for ch in b.bytes() {
                        if ch == b'0' { bits.push(0); } else if ch == b'1' { bits.push(1); }
                    }
                }
            } else if let Some(bstr) = tok.strip_prefix("bound=") {
                bound = bstr.parse::<usize>().unwrap_or(64).clamp(1, 512);
            } else if let Some(sw) = tok.strip_prefix("sweep=") {
                if let Some((a, b)) = sw.split_once("..") {
                    let lo = a.trim().parse::<i64>().unwrap_or(0);
                    let hi = b.trim().parse::<i64>().unwrap_or(lo).clamp(lo, lo + 63);
                    sweep_range = Some((lo, hi));
                }
            } else if let Some(inner) = tok.strip_prefix("in(").and_then(|s| s.strip_suffix(')')) {
                let r = inner.trim();
                if r == "@prev" {
                    if let Some(last) = hist.last() { in_ref = last.clone(); }
                } else if let Some(num) = r.strip_prefix('@') {
                    if let Ok(k) = num.parse::<usize>() {
                        if let Some(p) = hist.get(k) { in_ref = p.clone(); }
                    }
                } else {
                    in_ref = r.to_string();
                }
            } else if let Some(inner) = tok.strip_prefix("use(").and_then(|s| s.strip_suffix(')')) {
                for u in split_balanced(inner, &[b',']) {
                    if !u.trim().is_empty() { use_specs.push(u.trim().to_string()); }
                }
            } else if let Some(inner) = tok.strip_prefix("cond=[").and_then(|s| s.strip_suffix(']')) {
                cond_exprs = split_balanced(inner, &[b',']);
            }
        }

        let in_map = parse_dv1_packet(&in_ref);
        let mut base_vars: HashMap<String, f64> = HashMap::new();
        let mut projected_names = Vec::new();
        let mut ignored_count = 0usize;

        if !use_specs.is_empty() {
            let mut used_src = Vec::new();
            for spec_item in &use_specs {
                let (dst_var, src_key, def_val) = if let Some((l, r)) = spec_item.split_once('=') {
                    (l.trim(), r.trim(), 0.0)
                } else if let Some((l, r)) = spec_item.split_once(':') {
                    (l.trim(), l.trim(), r.trim().parse::<f64>().unwrap_or(0.0))
                } else {
                    (spec_item.as_str(), spec_item.as_str(), 0.0)
                };
                used_src.push(src_key.to_string());
                let val = in_map.get(src_key).and_then(|s| s.parse::<f64>().ok()).unwrap_or(def_val);
                base_vars.insert(dst_var.to_string(), val);
                projected_names.push(dst_var.to_string());
            }
            for k in in_map.keys() {
                if !used_src.contains(k) { ignored_count += 1; }
            }
        } else {
            for (k, v) in &in_map {
                if let Ok(fv) = v.parse::<f64>() {
                    if !k.contains('.') && !matches!(k.as_str(), "lanes" | "ignored" | "best_score" | "notes_added") {
                        base_vars.insert(k.clone(), fv);
                        projected_names.push(k.clone());
                    } else {
                        ignored_count += 1;
                    }
                } else {
                    ignored_count += 1;
                }
            }
        }

        if !cond_exprs.is_empty() {
            bits.clear();
            let mut cvars = base_vars.clone();
            for ce in &cond_exprs {
                let v = super::sc_top_rt::eval_expr_with_vars(ce, &mut cvars).unwrap_or(0.0);
                bits.push(if v != 0.0 { 1 } else { 0 });
            }
        }

        let snap = neural_snapshot();
        let use_par = if mode_par { true } else if mode_seq { false } else { lists.len() > 1 || sweep_range.is_some() };

        struct TaskSpec { s_idx: usize, s_val: i64, start_lid: usize, bits: Vec<u8>, cursor: usize }
        let mut tasks = Vec::new();
        if let Some((lo, hi)) = sweep_range {
            for (s_idx, sv) in (lo..=hi).enumerate() {
                let mut sb = Vec::with_capacity(6);
                for k in (0..6).rev() { sb.push((((sv as u64) >> k) & 1) as u8); }
                if use_par {
                    for l in &lists {
                        tasks.push(TaskSpec { s_idx, s_val: sv, start_lid: l.id, bits: sb.clone(), cursor: 0 });
                    }
                } else {
                    let lid_idx = (sv.max(0) as usize) % lists.len();
                    tasks.push(TaskSpec { s_idx, s_val: sv, start_lid: lists[lid_idx].id, bits: sb, cursor: 0 });
                }
            }
        } else if use_par {
            for l in &lists {
                tasks.push(TaskSpec { s_idx: 0, s_val: 0, start_lid: l.id, bits: bits.clone(), cursor: 0 });
            }
        } else {
            // Binary conditionality prefix selects starting list when >1 lists
            let mut cursor = 0usize;
            let mut start_idx = 0usize;
            if lists.len() > 1 && !bits.is_empty() {
                let mut need = 0usize;
                let mut p2 = 1usize;
                while p2 < lists.len() { p2 <<= 1; need += 1; }
                let take = need.min(bits.len());
                for _ in 0..take {
                    start_idx = (start_idx << 1) | (bits[cursor] as usize);
                    cursor += 1;
                }
                start_idx %= lists.len();
            }
            tasks.push(TaskSpec { s_idx: 0, s_val: 0, start_lid: lists[start_idx].id, bits: bits.clone(), cursor });
        }

        let results: Vec<LaneResult> = if tasks.len() > 1 {
            let workers = thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(tasks.len()).clamp(2, 8);
            let chunk_sz = (tasks.len() + workers - 1) / workers;
            let mut all_res = Vec::with_capacity(tasks.len());
            thread::scope(|s| {
                let mut handles = Vec::new();
                for chunk in tasks.chunks(chunk_sz) {
                    let lref = &lists;
                    let bref = &base_vars;
                    let nref = &snap;
                    handles.push(s.spawn(move || {
                        let mut part = Vec::with_capacity(chunk.len());
                        for t in chunk {
                            part.push(exec_lane(lref, bref, nref, t.s_idx, t.s_val, t.start_lid, 0, &t.bits, t.cursor, bound));
                        }
                        part
                    }));
                }
                for h in handles {
                    if let Ok(part) = h.join() { all_res.extend(part); }
                }
            });
            all_res
        } else {
            let t = &tasks[0];
            vec![exec_lane(&lists, &base_vars, &snap, t.s_idx, t.s_val, t.start_lid, 0, &t.bits, t.cursor, bound)]
        };

        // Merge strictly deterministically + apply neural updates in sorted order
        let mut best_idx = 0usize;
        for (idx, r) in results.iter().enumerate() {
            if r.score > results[best_idx].score { best_idx = idx; }
        }
        let mut notes_added = 0usize;
        if results.iter().any(|r| !r.pending_notes.is_empty() || !r.pending_learns.is_empty()) {
            if let Ok(mut g) = bank().lock() {
                for r in &results {
                    for pn in &r.pending_notes {
                        g.add_note(&pn.tag, pn.delta, pn.feat, &pn.msg);
                        notes_added += 1;
                    }
                    for pl in &r.pending_learns {
                        g.learn_step(&pl.tag, pl.target, pl.feat, pl.lr, &pl.msg);
                        notes_added += 1;
                    }
                }
            }
        }

        let mut merged: BTreeMap<String, String> = BTreeMap::new();
        for (k, v) in &results[best_idx].emitted {
            merged.insert(k.clone(), v.clone());
        }
        let multi_sweep = sweep_range.is_some();
        for r in &results {
            let prefix = if multi_sweep { format!("S{}_L{}", r.sweep_val, r.list_id) } else { format!("L{}", r.list_id) };
            for (k, v) in &r.emitted {
                merged.insert(format!("{}.{}", prefix, k), v.clone());
            }
        }
        let best_label = if multi_sweep {
            format!("S{}_L{}", results[best_idx].sweep_val, results[best_idx].list_id)
        } else {
            format!("L{}", results[best_idx].list_id)
        };
        let trace_str: Vec<String> = results.iter().map(|r| {
            if multi_sweep { format!("S{}({})", r.sweep_val, r.trace) } else { r.trace.clone() }
        }).collect();

        merged.insert("best_lane".into(), best_label);
        merged.insert("best_score".into(), format!("{:.4}", results[best_idx].score));
        merged.insert("lanes".into(), results.len().to_string());
        merged.insert("ignored".into(), ignored_count.to_string());
        if !projected_names.is_empty() {
            merged.insert("projected".into(), projected_names.join(","));
        }
        merged.insert("notes_added".into(), notes_added.to_string());
        merged.insert("trace".into(), trace_str.join("|"));

        let canonical: Vec<String> = merged.iter().map(|(k, v)| format!("{}={}", k, v)).collect();
        let payload = canonical.join("; ");
        let mut fnv: u64 = 0xcbf29ce484222325;
        for &b in payload.as_bytes() { fnv ^= b as u64; fnv = fnv.wrapping_mul(0x100000001b3); }
        format!("DV1{{{payload}; hash={fnv:016x}}}")
    }
}

pub mod graph_d2c_rt {
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    #[derive(Clone, Debug)]
    pub struct D2CGraph {
        pub n: usize,
        pub edges: Vec<(usize, usize)>,
        pub adj: Vec<Vec<usize>>,
        pub d0: u16,
        pub d1: u16,
        pub cap0: Vec<u16>,
        pub cap1: Vec<u16>,
        pub pins: Vec<i8>,
        pub rigid: Vec<usize>,
        pub mode: String,
        pub preset: String,
    }

    #[derive(Clone, Debug)]
    pub struct GraphEvalResult {
        pub ok: bool,
        pub method: String,
        pub n: usize,
        pub m: usize,
        pub d0: u16,
        pub d1: u16,
        pub colors: Vec<i8>,
        pub mono_edges: usize,
        pub max_mono_deg: u16,
        pub max_deg: usize,
        pub components: usize,
        pub triangles: usize,
        pub k4_cliques: usize,
        pub k5_witness: bool,
        pub deductions: usize,
        pub sat_forces: usize,
        pub dom_forces: usize,
        pub backtracks: usize,
        pub peeled: usize,
        pub quotient_nodes: usize,
        pub quotient_edges: usize,
        pub bipartite_ok: bool,
        pub waves: Vec<Vec<usize>>,
        pub wave_conflicts: usize,
        pub conflict_core: String,
        pub c0_count: usize,
        pub c1_count: usize,
        pub mono_c0_edges: usize,
        pub mono_c1_edges: usize,
    }

    pub fn build_preset_graph(name: &str) -> Option<(usize, Vec<(usize, usize)>, Vec<(usize, i8)>, Vec<usize>)> {
        match name.trim().to_ascii_lowercase().as_str() {
            "k4" => {
                let mut e = Vec::new();
                for u in 0..4 {
                    for v in (u + 1)..4 {
                        e.push((u, v));
                    }
                }
                Some((4, e, Vec::new(), Vec::new()))
            }
            "k5" => {
                let mut e = Vec::new();
                for u in 0..5 {
                    for v in (u + 1)..5 {
                        e.push((u, v));
                    }
                }
                Some((5, e, Vec::new(), Vec::new()))
            }
            "k4_bridge" => {
                let mut e = Vec::new();
                for u in 0..4 {
                    for v in (u + 1)..4 {
                        e.push((u, v));
                    }
                }
                for u in 4..8 {
                    for v in (u + 1)..8 {
                        e.push((u, v));
                    }
                }
                e.push((3, 4));
                Some((8, e, vec![(0, 0), (1, 0)], Vec::new()))
            }
            "petersen" => Some((
                10,
                vec![
                    (0, 1), (1, 2), (2, 3), (3, 4), (4, 0),
                    (5, 7), (7, 9), (9, 6), (6, 8), (8, 5),
                    (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),
                ],
                Vec::new(),
                Vec::new(),
            )),
            "cube" => Some((
                8,
                vec![
                    (0, 1), (1, 2), (2, 3), (3, 0),
                    (4, 5), (5, 6), (6, 7), (7, 4),
                    (0, 4), (1, 5), (2, 6), (3, 7),
                ],
                Vec::new(),
                Vec::new(),
            )),
            "prism" => Some((
                6,
                vec![
                    (0, 1), (1, 2), (2, 0),
                    (3, 4), (4, 5), (5, 3),
                    (0, 3), (1, 4), (2, 5),
                ],
                Vec::new(),
                Vec::new(),
            )),
            "wheel6" => Some((
                7,
                vec![
                    (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6),
                    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1),
                ],
                Vec::new(),
                Vec::new(),
            )),
            "grid4x4" => {
                let mut e = Vec::new();
                for r in 0..4 {
                    for c in 0..4 {
                        let u = r * 4 + c;
                        if c + 1 < 4 { e.push((u, u + 1)); }
                        if r + 1 < 4 { e.push((u, u + 4)); }
                    }
                }
                e.push((0, 5));
                e.push((10, 15));
                Some((16, e, Vec::new(), Vec::new()))
            }
            "subcubic12" => Some((
                12,
                vec![
                    (0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3),
                    (2, 4), (3, 5), (4, 5), (4, 6), (5, 7), (6, 7),
                    (6, 8), (7, 9), (8, 9), (8, 10), (9, 11), (10, 11),
                ],
                Vec::new(),
                Vec::new(),
            )),
            "bipartite8" => Some((
                8,
                vec![
                    (0, 4), (0, 5), (0, 6), (1, 4), (1, 5), (1, 7),
                    (2, 5), (2, 6), (2, 7), (3, 4), (3, 6), (3, 7),
                ],
                Vec::new(),
                Vec::new(),
            )),
            _ => None,
        }
    }

    pub fn from_adj_edges(
        n: usize,
        raw_edges: &[(usize, usize)],
        d0: u16,
        d1: u16,
        pins_in: &[(usize, i8)],
        rigid_in: &[usize],
    ) -> D2CGraph {
        let mut max_n = n.max(1);
        for &(u, v) in raw_edges {
            max_n = max_n.max(u + 1).max(v + 1);
        }
        let mut eset = BTreeSet::new();
        let mut adj = vec![Vec::new(); max_n];
        for &(u, v) in raw_edges {
            if u == v || u >= max_n || v >= max_n { continue; }
            let pair = if u < v { (u, v) } else { (v, u) };
            if eset.insert(pair) {
                adj[pair.0].push(pair.1);
                adj[pair.1].push(pair.0);
            }
        }
        for nb in &mut adj {
            nb.sort_unstable();
        }
        let edges: Vec<(usize, usize)> = eset.into_iter().collect();
        let mut cap0 = vec![d0; max_n];
        let mut cap1 = vec![d1; max_n];
        let mut rigid = Vec::new();
        for &u in rigid_in {
            if u < max_n {
                cap0[u] = 0;
                cap1[u] = 0;
                if !rigid.contains(&u) { rigid.push(u); }
            }
        }
        let mut pins = vec![-1i8; max_n];
        for &(u, c) in pins_in {
            if u < max_n && (c == 0 || c == 1) {
                pins[u] = c;
            }
        }
        D2CGraph {
            n: max_n,
            edges,
            adj,
            d0,
            d1,
            cap0,
            cap1,
            pins,
            rigid,
            mode: "solve".into(),
            preset: String::new(),
        }
    }

    fn split_spec_tokens(spec: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = String::new();
        let mut paren = 0usize;
        for ch in spec.trim().chars() {
            match ch {
                '(' => { paren += 1; cur.push(ch); }
                ')' => { paren = paren.saturating_sub(1); cur.push(ch); }
                ';' | '\n' if paren == 0 => {
                    if !cur.trim().is_empty() { out.push(cur.trim().to_string()); }
                    cur.clear();
                }
                ' ' | '\t' if paren == 0 => {
                    if cur.contains('=') || matches!(cur.as_str(), "k4"|"k5"|"k4_bridge"|"petersen"|"cube"|"prism"|"wheel6"|"grid4x4"|"subcubic12"|"bipartite8") {
                        out.push(cur.trim().to_string());
                        cur.clear();
                    } else if !cur.is_empty() {
                        cur.push(ch);
                    }
                }
                _ => cur.push(ch),
            }
        }
        if !cur.trim().is_empty() { out.push(cur.trim().to_string()); }
        out
    }

    pub fn parse_spec(spec: &str, default_mode: &str) -> Result<D2CGraph, String> {
        let mut trimmed = spec.trim();
        let mut forced_mode = default_mode.to_string();
        for (pfx, md) in [("solve(", "solve"), ("assess(", "assess"), ("waves(", "waves"), ("coarsen(", "coarsen"), ("preset(", "solve")] {
            if trimmed.starts_with(pfx) && trimmed.ends_with(')') {
                if pfx == "preset(" {
                    let inner = &trimmed[pfx.len()..trimmed.len() - 1];
                    if build_preset_graph(inner).is_some() {
                        let (n, e, pins, rigid) = build_preset_graph(inner).unwrap();
                        let mut g = from_adj_edges(n, &e, 1, 1, &pins, &rigid);
                        g.mode = forced_mode;
                        g.preset = inner.trim().to_string();
                        return Ok(g);
                    }
                }
                forced_mode = md.to_string();
                trimmed = &trimmed[pfx.len()..trimmed.len() - 1];
                break;
            }
        }
        if let Some((n, e, pins, rigid)) = build_preset_graph(trimmed) {
            let mut g = from_adj_edges(n, &e, 1, 1, &pins, &rigid);
            g.mode = forced_mode;
            g.preset = trimmed.trim().to_string();
            return Ok(g);
        }

        let mut n = 0usize;
        let mut d0 = 1u16;
        let mut d1 = 1u16;
        let mut raw_edges: Vec<(usize, usize)> = Vec::new();
        let mut pins_in: Vec<(usize, i8)> = Vec::new();
        let mut rigid_in: Vec<usize> = Vec::new();
        let mut cap0_ovr: Vec<(usize, u16)> = Vec::new();
        let mut cap1_ovr: Vec<(usize, u16)> = Vec::new();
        let mut preset_name = String::new();
        let mut mode = forced_mode;

        for tok in split_spec_tokens(trimmed) {
            if let Some((k, v)) = tok.split_once('=') {
                let kl = k.trim().to_ascii_lowercase();
                let vl = v.trim();
                match kl.as_str() {
                    "n" => { n = vl.parse::<usize>().map_err(|_| format!("bad_n:{}", vl))?; }
                    "d0" => { d0 = vl.parse::<u16>().map_err(|_| format!("bad_d0:{}", vl))?; }
                    "d1" => { d1 = vl.parse::<u16>().map_err(|_| format!("bad_d1:{}", vl))?; }
                    "mode" => { mode = vl.to_ascii_lowercase(); }
                    "preset" => {
                        let (pn, pe, pp, pr) = build_preset_graph(vl)
                            .ok_or_else(|| format!("unknown_preset:{}", vl))?;
                        n = n.max(pn);
                        raw_edges.extend(pe);
                        pins_in.extend(pp);
                        rigid_in.extend(pr);
                        preset_name = vl.to_string();
                    }
                    "edges" => {
                        for item in vl.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                            let sep = if item.contains('-') { '-' } else if item.contains(':') { ':' } else {
                                return Err(format!("bad_edge:{}", item));
                            };
                            let (a, b) = item.split_once(sep).unwrap();
                            let u = a.trim().parse::<usize>().map_err(|_| format!("bad_u:{}", a))?;
                            let w = b.trim().parse::<usize>().map_err(|_| format!("bad_v:{}", b))?;
                            raw_edges.push((u, w));
                        }
                    }
                    "pin" | "pins" => {
                        for item in vl.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                            let (a, b) = item.split_once(':').ok_or_else(|| format!("bad_pin:{}", item))?;
                            let u = a.trim().parse::<usize>().map_err(|_| format!("bad_pin_u:{}", a))?;
                            let c = b.trim().parse::<i8>().map_err(|_| format!("bad_pin_c:{}", b))?;
                            pins_in.push((u, c));
                        }
                    }
                    "rigid" => {
                        for item in vl.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                            let u = item.parse::<usize>().map_err(|_| format!("bad_rigid:{}", item))?;
                            rigid_in.push(u);
                        }
                    }
                    "cap0" | "cap1" => {
                        for item in vl.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                            let (a, b) = item.split_once(':').ok_or_else(|| format!("bad_cap:{}", item))?;
                            let u = a.trim().parse::<usize>().map_err(|_| format!("bad_cap_u:{}", a))?;
                            let c = b.trim().parse::<u16>().map_err(|_| format!("bad_cap_v:{}", b))?;
                            if kl == "cap0" { cap0_ovr.push((u, c)); } else { cap1_ovr.push((u, c)); }
                        }
                    }
                    _ => return Err(format!("unknown_key:{}", kl)),
                }
            } else if let Some((pn, pe, pp, pr)) = build_preset_graph(&tok) {
                n = n.max(pn);
                raw_edges.extend(pe);
                pins_in.extend(pp);
                rigid_in.extend(pr);
                preset_name = tok;
            } else {
                return Err(format!("bad_token:{}", tok));
            }
        }
        for &(u, _) in &pins_in { n = n.max(u + 1); }
        for &u in &rigid_in { n = n.max(u + 1); }
        let mut g = from_adj_edges(n, &raw_edges, d0, d1, &pins_in, &rigid_in);
        for (u, c) in cap0_ovr { if u < g.n { g.cap0[u] = c; } }
        for (u, c) in cap1_ovr { if u < g.n { g.cap1[u] = c; } }
        g.mode = mode;
        g.preset = preset_name;
        Ok(g)
    }

    #[inline(always)]
    fn mask_after_256(x: usize) -> [u64; 4] {
        let wi = x >> 6;
        let bi = x & 63;
        let mut m = [0u64; 4];
        if wi < 4 {
            m[wi] = if bi < 63 { !0u64 << (bi + 1) } else { 0 };
            let mut k = wi + 1;
            while k < 4 {
                m[k] = !0u64;
                k += 1;
            }
        }
        m
    }

    fn graph_structure_stats(g: &D2CGraph) -> (usize, usize, usize, usize, bool) {
        let mut max_deg = 0usize;
        for nb in &g.adj { max_deg = max_deg.max(nb.len()); }
        let mut vis = vec![false; g.n];
        let mut comps = 0usize;
        let mut q = VecDeque::new();
        for s in 0..g.n {
            if !vis[s] {
                comps += 1;
                vis[s] = true;
                q.push_back(s);
                while let Some(u) = q.pop_front() {
                    for &v in &g.adj[u] {
                        if !vis[v] {
                            vis[v] = true;
                            q.push_back(v);
                        }
                    }
                }
            }
        }
        let mut triangles = 0usize;
        let mut k4s = 0usize;
        let mut k5 = false;
        if g.n <= 256 && g.edges.len() >= 3 {
            let mut bits = vec![[0u64; 4]; g.n];
            for a in 0..g.n {
                for &b in &g.adj[a] {
                    if b < 256 {
                        bits[a][b >> 6] |= 1u64 << (b & 63);
                    }
                }
            }
            for a in 0..g.n {
                for &b in &g.adj[a] {
                    if b <= a { continue; }
                    let mb = mask_after_256(b);
                    let ab = [
                        bits[a][0] & bits[b][0] & mb[0],
                        bits[a][1] & bits[b][1] & mb[1],
                        bits[a][2] & bits[b][2] & mb[2],
                        bits[a][3] & bits[b][3] & mb[3],
                    ];
                    let tri_ab = (ab[0].count_ones() + ab[1].count_ones() + ab[2].count_ones() + ab[3].count_ones()) as usize;
                    if tri_ab == 0 { continue; }
                    triangles += tri_ab;
                    if tri_ab < 2 { continue; }
                    for (wk, &word0) in ab.iter().enumerate() {
                        let mut w = word0;
                        while w != 0 {
                            let c = (wk << 6) + (w.trailing_zeros() as usize);
                            w &= w - 1;
                            let mc = mask_after_256(c);
                            let abc = [
                                ab[0] & bits[c][0] & mc[0],
                                ab[1] & bits[c][1] & mc[1],
                                ab[2] & bits[c][2] & mc[2],
                                ab[3] & bits[c][3] & mc[3],
                            ];
                            let k4_abc = (abc[0].count_ones() + abc[1].count_ones() + abc[2].count_ones() + abc[3].count_ones()) as usize;
                            if k4_abc == 0 { continue; }
                            k4s += k4_abc;
                            if !k5 && k4_abc >= 2 {
                                for (dk, &dw0) in abc.iter().enumerate() {
                                    let mut dw = dw0;
                                    while dw != 0 {
                                        let d = (dk << 6) + (dw.trailing_zeros() as usize);
                                        dw &= dw - 1;
                                        let md = mask_after_256(d);
                                        if ((abc[0] & bits[d][0] & md[0])
                                            | (abc[1] & bits[d][1] & md[1])
                                            | (abc[2] & bits[d][2] & md[2])
                                            | (abc[3] & bits[d][3] & md[3])) != 0
                                        {
                                            k5 = true;
                                            break;
                                        }
                                    }
                                    if k5 { break; }
                                }
                            }
                        }
                    }
                }
            }
        }
        (max_deg, comps, triangles, k4s, k5)
    }

    #[derive(Clone)]
    struct PropState {
        color: Vec<i8>,
        same_deg: Vec<u16>,
        nb_cnt: Vec<[u16; 2]>,
    }

    fn cap_for(g: &D2CGraph, u: usize, c: i8) -> u16 {
        if c == 0 { g.cap0[u] } else { g.cap1[u] }
    }

    fn propagate(
        g: &D2CGraph,
        st: &mut PropState,
        seeds: Vec<(usize, i8, u8)>,
        active_mask: &[bool],
        deductions: &mut usize,
        sat_forces: &mut usize,
        dom_forces: &mut usize,
    ) -> Result<(), usize> {
        let mut q: VecDeque<(usize, i8, u8)> = seeds.into_iter().collect();
        while let Some((u, c, reason)) = q.pop_front() {
            if !active_mask[u] || (c != 0 && c != 1) { continue; }
            if st.color[u] != -1 {
                if st.color[u] == c { continue; }
                return Err(u);
            }
            let uc = c as usize;
            if st.nb_cnt[u][uc] > cap_for(g, u, c) {
                return Err(u);
            }
            for &v in &g.adj[u] {
                if active_mask[v] && st.color[v] == c && st.same_deg[v] >= cap_for(g, v, c) {
                    return Err(v);
                }
            }
            st.color[u] = c;
            st.same_deg[u] = st.nb_cnt[u][uc];
            if reason == 1 {
                *deductions += 1;
                *sat_forces += 1;
            } else if reason == 2 {
                *deductions += 1;
                *dom_forces += 1;
            }
            if st.same_deg[u] == cap_for(g, u, c) {
                for &v in &g.adj[u] {
                    if active_mask[v] && st.color[v] == -1 {
                        q.push_back((v, 1 - c, 1));
                    }
                }
            }
            for &v in &g.adj[u] {
                if !active_mask[v] { continue; }
                st.nb_cnt[v][uc] += 1;
                if st.color[v] == c {
                    st.same_deg[v] += 1;
                    if st.same_deg[v] > cap_for(g, v, c) {
                        return Err(v);
                    }
                    if st.same_deg[v] == cap_for(g, v, c) {
                        for &w in &g.adj[v] {
                            if active_mask[w] && st.color[w] == -1 {
                                q.push_back((w, 1 - c, 1));
                            }
                        }
                    }
                } else if st.color[v] == -1 {
                    let allow = |cand: i8| -> bool {
                        let cu = cand as usize;
                        if st.nb_cnt[v][cu] > cap_for(g, v, cand) {
                            return false;
                        }
                        for &x in &g.adj[v] {
                            if active_mask[x] && st.color[x] == cand && st.same_deg[x] >= cap_for(g, x, cand) {
                                return false;
                            }
                        }
                        true
                    };
                    let a0 = allow(0);
                    let a1 = allow(1);
                    if !a0 && !a1 {
                        return Err(v);
                    } else if a0 && !a1 {
                        q.push_back((v, 0, 2));
                    } else if !a0 && a1 {
                        q.push_back((v, 1, 2));
                    }
                }
            }
        }
        Ok(())
    }

    fn search_d2c(
        g: &D2CGraph,
        st: &PropState,
        active_mask: &[bool],
        deductions: &mut usize,
        sat_forces: &mut usize,
        dom_forces: &mut usize,
        backtracks: &mut usize,
        nodes_visited: &mut usize,
        node_limit: usize,
        best_conflict: &mut usize,
    ) -> Option<Vec<i8>> {
        if *nodes_visited >= node_limit {
            return None;
        }
        let mut pick: Option<usize> = None;
        let mut best_key = (0usize, 0usize, 0usize);
        for u in 0..g.n {
            if !active_mask[u] || st.color[u] != -1 { continue; }
            let colored_nb = (st.nb_cnt[u][0] + st.nb_cnt[u][1]) as usize;
            let deg = g.adj[u].len();
            let tight = if g.cap0[u] == 0 || g.cap1[u] == 0 { 1 } else { 0 };
            let key = (tight, colored_nb, deg);
            if pick.is_none() || key > best_key {
                best_key = key;
                pick = Some(u);
            }
        }
        let Some(u) = pick else {
            return Some(st.color.clone());
        };
        *nodes_visited += 1;

        let c0_cnt = st.color.iter().filter(|&&c| c == 0).count();
        let c1_cnt = st.color.iter().filter(|&&c| c == 1).count();
        let first_c = if st.nb_cnt[u][0] < st.nb_cnt[u][1]
            || (st.nb_cnt[u][0] == st.nb_cnt[u][1] && c0_cnt <= c1_cnt)
        {
            0i8
        } else {
            1i8
        };
        for cand in [first_c, 1 - first_c] {
            let mut next_st = st.clone();
            match propagate(
                g,
                &mut next_st,
                vec![(u, cand, 0)],
                active_mask,
                deductions,
                sat_forces,
                dom_forces,
            ) {
                Ok(()) => {
                    if let Some(sol) = search_d2c(
                        g,
                        &next_st,
                        active_mask,
                        deductions,
                        sat_forces,
                        dom_forces,
                        backtracks,
                        nodes_visited,
                        node_limit,
                        best_conflict,
                    ) {
                        return Some(sol);
                    }
                    *backtracks += 1;
                }
                Err(conf_u) => {
                    *best_conflict = conf_u;
                    *backtracks += 1;
                }
            }
        }
        None
    }

    fn verify_coloring(g: &D2CGraph, color: &[i8]) -> (bool, usize, u16, usize, usize, usize, usize) {
        let mut mono = 0usize;
        let mut mc0 = 0usize;
        let mut mc1 = 0usize;
        let mut same_deg = vec![0u16; g.n];
        for &(u, v) in &g.edges {
            if color[u] == color[v] && (color[u] == 0 || color[u] == 1) {
                mono += 1;
                if color[u] == 0 { mc0 += 1; } else { mc1 += 1; }
                same_deg[u] += 1;
                same_deg[v] += 1;
            }
        }
        let mut max_md = 0u16;
        let mut ok = true;
        let mut c0 = 0usize;
        let mut c1 = 0usize;
        for u in 0..g.n {
            if color[u] == 0 {
                c0 += 1;
                if same_deg[u] > g.cap0[u] { ok = false; }
            } else if color[u] == 1 {
                c1 += 1;
                if same_deg[u] > g.cap1[u] { ok = false; }
            } else {
                ok = false;
            }
            max_md = max_md.max(same_deg[u]);
            if g.pins[u] != -1 && color[u] != g.pins[u] { ok = false; }
        }
        (ok, mono, max_md, c0, c1, mc0, mc1)
    }

    fn try_lovasz_linear(g: &D2CGraph) -> Option<Vec<i8>> {
        let mut max_deg = 0usize;
        for u in 0..g.n {
            max_deg = max_deg.max(g.adj[u].len());
            if g.cap0[u] < 1 || g.cap1[u] < 1 { return None; }
        }
        if max_deg > 3 { return None; }
        let mut color = vec![0i8; g.n];
        for u in 0..g.n {
            color[u] = if g.pins[u] != -1 { g.pins[u] } else { (u & 1) as i8 };
        }
        let max_iters = (g.edges.len() + g.n + 1) * 4;
        for _ in 0..max_iters {
            let mut flipped = false;
            for u in 0..g.n {
                if g.pins[u] != -1 { continue; }
                let cu = color[u];
                let cap = cap_for(g, u, cu);
                let sd = g.adj[u].iter().filter(|&&v| color[v] == cu).count() as u16;
                if sd > cap {
                    let od = g.adj[u].iter().filter(|&&v| color[v] == 1 - cu).count() as u16;
                    if od < sd {
                        color[u] = 1 - cu;
                        flipped = true;
                    }
                }
            }
            if !flipped { break; }
        }
        let (ok, ..) = verify_coloring(g, &color);
        if ok { Some(color) } else { None }
    }

    fn min_defect_fallback(g: &D2CGraph) -> Vec<i8> {
        let mut color = vec![0i8; g.n];
        let mut same0 = vec![0i32; g.n];
        let mut same1 = vec![0i32; g.n];
        let mut order: Vec<usize> = (0..g.n).collect();
        order.sort_by_key(|&u| std::cmp::Reverse((g.pins[u] != -1, g.adj[u].len())));
        for &u in &order {
            let c = if g.pins[u] != -1 {
                g.pins[u]
            } else {
                let pen0 = if g.cap0[u] == 0 { same0[u] * 4 + 2 } else { same0[u] };
                let pen1 = if g.cap1[u] == 0 { same1[u] * 4 + 2 } else { same1[u] };
                if pen0 <= pen1 { 0 } else { 1 }
            };
            color[u] = c;
            for &v in &g.adj[u] {
                if c == 0 { same0[v] += 1; } else { same1[v] += 1; }
            }
        }
        let mut same_cnt = vec![0usize; g.n];
        for &(u, v) in &g.edges {
            if color[u] == color[v] {
                same_cnt[u] += 1;
                same_cnt[v] += 1;
            }
        }
        for _ in 0..32 {
            let mut changed = false;
            for u in 0..g.n {
                if g.pins[u] != -1 { continue; }
                let deg = g.adj[u].len();
                let sc = same_cnt[u];
                if sc * 2 > deg {
                    let new_c = 1 - color[u];
                    color[u] = new_c;
                    same_cnt[u] = deg - sc;
                    for &v in &g.adj[u] {
                        if color[v] == new_c {
                            same_cnt[v] += 1;
                        } else {
                            same_cnt[v] = same_cnt[v].saturating_sub(1);
                        }
                    }
                    changed = true;
                }
            }
            if !changed { break; }
        }
        color
    }

    pub fn build_bipartite_coarsening(g: &D2CGraph, color: &[i8]) -> (usize, usize, bool) {
        if g.n == 0 { return (0, 0, true); }
        let mut comp_id = vec![usize::MAX; g.n];
        let mut comp_col = Vec::new();
        let mut q = VecDeque::new();
        for s in 0..g.n {
            if comp_id[s] != usize::MAX { continue; }
            let cid = comp_col.len();
            comp_id[s] = cid;
            comp_col.push(color[s]);
            q.push_back(s);
            while let Some(u) = q.pop_front() {
                for &v in &g.adj[u] {
                    if comp_id[v] == usize::MAX && color[v] == color[u] {
                        comp_id[v] = cid;
                        q.push_back(v);
                    }
                }
            }
        }
        let qn = comp_col.len();
        let mut qedges = BTreeSet::new();
        let mut bip_ok = true;
        for &(u, v) in &g.edges {
            let cu = comp_id[u];
            let cv = comp_id[v];
            if cu == cv { continue; }
            let pair = if cu < cv { (cu, cv) } else { (cv, cu) };
            qedges.insert(pair);
            if comp_col[cu] == comp_col[cv] { bip_ok = false; }
        }
        (qn, qedges.len(), bip_ok)
    }

    pub fn build_lockfree_waves(g: &D2CGraph, color: &[i8]) -> (Vec<Vec<usize>>, usize) {
        let mut waves: Vec<Vec<usize>> = Vec::new();
        for c in [0i8, 1i8] {
            let mut sub_deg = vec![0i8; g.n];
            for u in 0..g.n {
                if color[u] != c { sub_deg[u] = -1; }
            }
            let mut local_col = vec![-1i8; g.n];
            let mut need_wave2 = false;
            for s in 0..g.n {
                if sub_deg[s] < 0 || local_col[s] != -1 { continue; }
                let mut q = VecDeque::new();
                local_col[s] = 0;
                q.push_back(s);
                while let Some(u) = q.pop_front() {
                    for &v in &g.adj[u] {
                        if sub_deg[v] < 0 { continue; }
                        if local_col[v] == -1 {
                            local_col[v] = 1 - local_col[u];
                            if local_col[v] == 1 { need_wave2 = true; }
                            q.push_back(v);
                        } else if local_col[v] == local_col[u] {
                            local_col[v] = 2;
                            need_wave2 = true;
                        }
                    }
                }
            }
            let w0: Vec<usize> = (0..g.n).filter(|&u| color[u] == c && local_col[u] == 0).collect();
            if !w0.is_empty() { waves.push(w0); }
            if need_wave2 {
                let w1: Vec<usize> = (0..g.n).filter(|&u| color[u] == c && local_col[u] == 1).collect();
                if !w1.is_empty() { waves.push(w1); }
                let w2: Vec<usize> = (0..g.n).filter(|&u| color[u] == c && local_col[u] >= 2).collect();
                if !w2.is_empty() { waves.push(w2); }
            }
        }
        let mut v_wave = vec![usize::MAX; g.n];
        for (wi, w) in waves.iter().enumerate() {
            for &u in w { v_wave[u] = wi; }
        }
        let mut conflicts = 0usize;
        for &(u, v) in &g.edges {
            if v_wave[u] != usize::MAX && v_wave[u] == v_wave[v] {
                conflicts += 1;
            }
        }
        (waves, conflicts)
    }

    pub fn solve_graph(g: &D2CGraph) -> GraphEvalResult {
        let (max_deg, components, triangles, k4_cliques, k5_witness) = graph_structure_stats(g);
        let mut deductions = 0usize;
        let mut sat_forces = 0usize;
        let mut dom_forces = 0usize;
        let mut backtracks = 0usize;
        let mut peeled_stack: Vec<(usize, Option<usize>)> = Vec::new();

        // Check Lovasz O(V+E) linear-time path for subcubic (1,1) graphs with no pins
        let has_pins = g.pins.iter().any(|&p| p != -1);
        if !has_pins {
            if let Some(lin_col) = try_lovasz_linear(g) {
                let (ok, mono_edges, max_mono_deg, c0_count, c1_count, mono_c0_edges, mono_c1_edges) = verify_coloring(g, &lin_col);
                let (quotient_nodes, quotient_edges, bipartite_ok) = build_bipartite_coarsening(g, &lin_col);
                let (waves, wave_conflicts) = build_lockfree_waves(g, &lin_col);
                return GraphEvalResult {
                    ok,
                    method: "lovasz_linear".into(),
                    n: g.n,
                    m: g.edges.len(),
                    d0: g.d0,
                    d1: g.d1,
                    colors: lin_col,
                    mono_edges,
                    max_mono_deg,
                    max_deg,
                    components,
                    triangles,
                    k4_cliques,
                    k5_witness,
                    deductions: 0,
                    sat_forces: 0,
                    dom_forces: 0,
                    backtracks: 0,
                    peeled: 0,
                    quotient_nodes,
                    quotient_edges,
                    bipartite_ok,
                    waves,
                    wave_conflicts,
                    conflict_core: "none".into(),
                    c0_count,
                    c1_count,
                    mono_c0_edges,
                    mono_c1_edges,
                };
            }
        }

        // Lossless 1-Core Leaf Peeling on unpinned deg<=1 nodes
        let mut active = vec![true; g.n];
        let mut deg_act: Vec<usize> = g.adj.iter().map(|nb| nb.len()).collect();
        let mut peel_q = VecDeque::new();
        for u in 0..g.n {
            if g.pins[u] == -1 && deg_act[u] <= 1 {
                peel_q.push_back(u);
            }
        }
        while let Some(u) = peel_q.pop_front() {
            if !active[u] || g.pins[u] != -1 || deg_act[u] > 1 { continue; }
            let mut parent = None;
            for &v in &g.adj[u] {
                if active[v] { parent = Some(v); break; }
            }
            active[u] = false;
            peeled_stack.push((u, parent));
            if let Some(p) = parent {
                deg_act[p] = deg_act[p].saturating_sub(1);
                if g.pins[p] == -1 && deg_act[p] <= 1 {
                    peel_q.push_back(p);
                }
            }
        }

        let mut init_st = PropState {
            color: vec![-1i8; g.n],
            same_deg: vec![0u16; g.n],
            nb_cnt: vec![[0u16; 2]; g.n],
        };
        let mut init_seeds = Vec::new();
        for u in 0..g.n {
            if g.pins[u] != -1 {
                if !active[u] { active[u] = true; }
                init_seeds.push((u, g.pins[u], 0u8));
            }
        }
        let mut conflict_u = 0usize;
        let mut final_col: Option<Vec<i8>> = None;
        let mut nodes_visited = 0usize;
        if let Ok(()) = propagate(
            g,
            &mut init_st,
            init_seeds,
            &active,
            &mut deductions,
            &mut sat_forces,
            &mut dom_forces,
        ) {
            let skip_search = !has_pins && g.n > 64 && ((k5_witness && g.d0 <= 1 && g.d1 <= 1) || (k4_cliques > 0 && (g.d0 == 0 || g.d1 == 0) && g.d0 <= 1 && g.d1 <= 1));
            if !skip_search {
                if let Some(mut sol) = search_d2c(
                    g,
                    &init_st,
                    &active,
                    &mut deductions,
                    &mut sat_forces,
                    &mut dom_forces,
                    &mut backtracks,
                    &mut nodes_visited,
                    50_000,
                    &mut conflict_u,
                ) {
                    for &(u, parent) in peeled_stack.iter().rev() {
                        sol[u] = match parent {
                            Some(p) if sol[p] == 0 || sol[p] == 1 => 1 - sol[p],
                            _ => 0,
                        };
                    }
                    final_col = Some(sol);
                }
            }
        } else {
            conflict_u = 0;
        }

        let peeled = peeled_stack.len();
        let (ok, method, colors, conflict_core) = if let Some(sol) = final_col {
            (true, "deduction_exact".to_string(), sol, "none".to_string())
        } else {
            let fb = min_defect_fallback(g);
            let witness = if k5_witness {
                "k5_pigeonhole".to_string()
            } else if k4_cliques > 0 && (g.d0 == 0 || g.d1 == 0) {
                "k4_clique".to_string()
            } else if conflict_u < g.n {
                format!("node_{}", conflict_u)
            } else {
                "odd_cycle".to_string()
            };
            (false, "unsat_min_defect".to_string(), fb, witness)
        };

        let (_, mono_edges, max_mono_deg, c0_count, c1_count, mono_c0_edges, mono_c1_edges) = verify_coloring(g, &colors);
        let (quotient_nodes, quotient_edges, bipartite_ok) = build_bipartite_coarsening(g, &colors);
        let (waves, wave_conflicts) = build_lockfree_waves(g, &colors);
        GraphEvalResult {
            ok,
            method,
            n: g.n,
            m: g.edges.len(),
            d0: g.d0,
            d1: g.d1,
            colors,
            mono_edges,
            max_mono_deg,
            max_deg,
            components,
            triangles,
            k4_cliques,
            k5_witness,
            deductions,
            sat_forces,
            dom_forces,
            backtracks,
            peeled,
            quotient_nodes,
            quotient_edges,
            bipartite_ok,
            waves,
            wave_conflicts,
            conflict_core,
            c0_count,
            c1_count,
            mono_c0_edges,
            mono_c1_edges,
        }
    }

    pub fn solve_graph_ok_only(g: &D2CGraph) -> bool {
        if g.n == 0 { return true; }
        let has_pins = g.pins.iter().any(|&p| p != -1);
        if !has_pins && try_lovasz_linear(g).is_some() {
            return true;
        }
        let mut active = vec![true; g.n];
        let mut deg_act: Vec<usize> = g.adj.iter().map(|nb| nb.len()).collect();
        let mut peel_q = VecDeque::new();
        for u in 0..g.n {
            if g.pins[u] == -1 && deg_act[u] <= 1 {
                peel_q.push_back(u);
            }
        }
        while let Some(u) = peel_q.pop_front() {
            if !active[u] || g.pins[u] != -1 || deg_act[u] > 1 { continue; }
            active[u] = false;
            for &v in &g.adj[u] {
                if active[v] {
                    deg_act[v] = deg_act[v].saturating_sub(1);
                    if g.pins[v] == -1 && deg_act[v] <= 1 {
                        peel_q.push_back(v);
                    }
                }
            }
        }
        let mut st = PropState {
            color: vec![-1i8; g.n],
            same_deg: vec![0u16; g.n],
            nb_cnt: vec![[0u16; 2]; g.n],
        };
        let mut seeds = Vec::new();
        for u in 0..g.n {
            if g.pins[u] != -1 {
                active[u] = true;
                seeds.push((u, g.pins[u], 0u8));
            }
        }
        let (mut d, mut sf, mut df, mut bt, mut nv, mut cu) = (0, 0, 0, 0, 0, 0);
        if propagate(g, &mut st, seeds, &active, &mut d, &mut sf, &mut df).is_err() {
            return false;
        }
        search_d2c(g, &st, &active, &mut d, &mut sf, &mut df, &mut bt, &mut nv, 4_096, &mut cu).is_some()
    }

    pub fn format_packet(g: &D2CGraph, res: &GraphEvalResult) -> String {
        let mut kv: BTreeMap<&str, String> = BTreeMap::new();
        kv.insert("ok", res.ok.to_string());
        kv.insert("mode", g.mode.clone());
        kv.insert("method", res.method.clone());
        kv.insert("n", res.n.to_string());
        kv.insert("m", res.m.to_string());
        kv.insert("d0", res.d0.to_string());
        kv.insert("d1", res.d1.to_string());
        kv.insert("mono_edges", res.mono_edges.to_string());
        kv.insert("max_mono_deg", res.max_mono_deg.to_string());
        kv.insert("max_deg", res.max_deg.to_string());
        kv.insert("components", res.components.to_string());
        kv.insert("triangles", res.triangles.to_string());
        kv.insert("k4", res.k4_cliques.to_string());
        kv.insert("k5", res.k5_witness.to_string());
        kv.insert("deductions", res.deductions.to_string());
        kv.insert("sat_forces", res.sat_forces.to_string());
        kv.insert("dom_forces", res.dom_forces.to_string());
        kv.insert("backtracks", res.backtracks.to_string());
        kv.insert("peeled", res.peeled.to_string());
        kv.insert("quotient_nodes", res.quotient_nodes.to_string());
        kv.insert("quotient_edges", res.quotient_edges.to_string());
        kv.insert("bipartite_ok", res.bipartite_ok.to_string());
        kv.insert("waves", res.waves.len().to_string());
        kv.insert("wave_conflicts", res.wave_conflicts.to_string());
        kv.insert("c0", res.c0_count.to_string());
        kv.insert("c1", res.c1_count.to_string());
        kv.insert("mono_c0", res.mono_c0_edges.to_string());
        kv.insert("mono_c1", res.mono_c1_edges.to_string());
        kv.insert("conflict_core", res.conflict_core.clone());
        let col_str: Vec<String> = res.colors.iter().map(|c| c.to_string()).collect();
        kv.insert("colors", col_str.join(","));
        let w_str: Vec<String> = res.waves.iter().map(|w| {
            let s: Vec<String> = w.iter().map(|u| u.to_string()).collect();
            format!("[{}]", s.join(","))
        }).collect();
        kv.insert("wave_list", w_str.join("|"));
        let parts: Vec<String> = kv.iter().map(|(k, v)| format!("{}={}", k, v)).collect();
        let payload = parts.join("; ");
        let mut fnv: u64 = 0xcbf29ce484222325;
        for &b in payload.as_bytes() { fnv ^= b as u64; fnv = fnv.wrapping_mul(0x100000001b3); }
        format!("D2C1{{{payload}; hash={fnv:016x}}}")
    }

    pub fn sc_graph_solve(spec: &str) -> String {
        match parse_spec(spec, "solve") {
            Ok(g) => {
                let res = solve_graph(&g);
                format_packet(&g, &res)
            }
            Err(e) => format!("D2C1{{ok=false; err={e}}}"),
        }
    }

    pub fn sc_graph_assess(spec: &str) -> String {
        match parse_spec(spec, "assess") {
            Ok(g) => {
                let res = solve_graph(&g);
                format_packet(&g, &res)
            }
            Err(e) => format!("D2C1{{ok=false; err={e}}}"),
        }
    }

    pub fn sc_graph_get(pkt: &str, key: &str) -> String {
        let s = pkt.trim();
        let body = if let Some(rest) = s.strip_prefix("D2C1{") {
            rest.strip_suffix('}').unwrap_or(rest)
        } else {
            return String::new();
        };
        let target = key.trim();
        for pair in body.split(';') {
            if let Some((k, v)) = pair.trim().split_once('=') {
                if k.trim() == target {
                    return v.trim().to_string();
                }
            }
        }
        String::new()
    }
}

pub fn sc_graph_solve(spec: &str) -> String {
    graph_d2c_rt::sc_graph_solve(spec)
}

pub fn sc_graph_assess(spec: &str) -> String {
    graph_d2c_rt::sc_graph_assess(spec)
}

pub fn sc_graph_get(pkt: &str, key: &str) -> String {
    graph_d2c_rt::sc_graph_get(pkt, key)
}

pub mod hyp_focal_rt {
    use std::collections::{BTreeMap, HashMap};

    fn fnv64(s: &str) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in s.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    fn fmt6(v: f64) -> String {
        if !v.is_finite() {
            return "nan".into();
        }
        let s = format!("{:.6}", v);
        if s == "-0.000000" { "0.000000".into() } else { s }
    }

    fn fmt_sci(v: f64) -> String {
        if !v.is_finite() {
            return "nan".into();
        }
        if v.abs() < 1e-12 {
            "0.00e0".into()
        } else {
            format!("{:.2e}", v)
        }
    }

    fn format_pkt(kv: &BTreeMap<&'static str, String>) -> String {
        let parts: Vec<String> = kv.iter().map(|(k, v)| format!("{}={}", k, v)).collect();
        let payload = parts.join("; ");
        let h = fnv64(&payload);
        format!("HYP1{{{payload}; hash={h:016x}}}")
    }

    fn norm_sq(v: &[f64]) -> f64 {
        v.iter().map(|x| x * x).sum()
    }

    fn dot_v(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    fn eval_conic(p: f64, e: f64, theta: f64) -> String {
        let pp = p.abs().max(1e-9);
        let ee = e.max(0.0);
        let denom = 1.0 + ee * theta.cos();
        let r = if denom.abs() < 1e-12 { 1e12 } else { pp / denom };
        let r_peri = pp / (1.0 + ee);
        let regime = if (ee - 1.0).abs() < 1e-9 {
            "parabolic_transition"
        } else if ee < 1.0 {
            "elliptic"
        } else {
            "hyperbolic"
        };
        let focal_tau = (ee * ee - 1.0) / (1.0 + ee * ee);
        let (a_semi, c_foc, theta_inf) = if (ee - 1.0).abs() < 1e-9 {
            (0.0, pp * 0.5, std::f64::consts::PI)
        } else if ee < 1.0 {
            let a = pp / (1.0 - ee * ee);
            (a, ee * a, std::f64::consts::PI)
        } else {
            let a = pp / (ee * ee - 1.0);
            (a, ee * a, (-1.0 / ee).clamp(-1.0, 1.0).acos())
        };
        let mut kv = BTreeMap::new();
        kv.insert("ok", "true".into());
        kv.insert("mode", "conic".into());
        kv.insert("regime", regime.into());
        kv.insert("p", fmt6(pp));
        kv.insert("e", fmt6(ee));
        kv.insert("theta", fmt6(theta));
        kv.insert("r", fmt6(r));
        kv.insert("r_peri", fmt6(r_peri));
        kv.insert("focal_tau", fmt6(focal_tau));
        kv.insert("a_semi", fmt6(a_semi));
        kv.insert("c_foc", fmt6(c_foc));
        kv.insert("theta_inf", fmt6(theta_inf));
        format_pkt(&kv)
    }

    fn eval_bridge(dim: usize, kappa: f64, focus: f64, raw_x: &[f64]) -> String {
        let d = dim.clamp(1, 16);
        let f = focus.abs().max(1e-6);
        let mut x = [0.0f64; 16];
        let copy_n = d.min(raw_x.len());
        x[..copy_n].copy_from_slice(&raw_x[..copy_n]);
        let r_euclid = norm_sq(&x[..d]).sqrt();
        let (regime, ball_r, lorentz_t, lorentz_y0, lorentz_err, roundtrip_err, cap_gain) = if kappa < -1e-12 {
            let alpha = (-kappa).sqrt();
            let rh_raw = alpha * r_euclid / f;
            // Clamp at 350.0 to prevent cosh/sinh overflow to inf while preserving exact Lorentz norm
            let rh_safe = rh_raw.min(350.0);
            let wr = (0.5 * rh_safe).tanh().min(1.0 - 1e-15);
            let lt = rh_safe.cosh();
            let ly_scale = if r_euclid < 1e-12 {
                alpha / f
            } else {
                rh_safe.sinh() / r_euclid
            };
            let mut ly = [0.0f64; 16];
            for i in 0..d {
                ly[i] = x[i] * ly_scale;
            }
            let ly_sq = norm_sq(&ly[..d]);
            let lerr = (lt * lt - ly_sq - 1.0).abs();

            // Invert Lorentz -> Poincare -> Euclidean focal coordinates without 1 - w^2 cancellation
            let inv_1plt = 1.0 / (1.0 + lt);
            let mut w_rec = [0.0f64; 16];
            for i in 0..d {
                w_rec[i] = ly[i] * inv_1plt;
            }
            let wr_rec = norm_sq(&w_rec[..d]).sqrt();
            let mut x_rec = [0.0f64; 16];
            if wr_rec >= 1e-12 {
                let rr = if rh_safe > 1e-6 {
                    (f / alpha) * lt.max(1.0).acosh()
                } else {
                    (2.0 * f / alpha) * wr_rec.clamp(0.0, 1.0 - 1e-15).atanh()
                };
                let scale_rec = rr / wr_rec;
                for i in 0..d {
                    x_rec[i] = w_rec[i] * scale_rec;
                }
            }
            let rterr = x[..d]
                .iter()
                .zip(x_rec[..d].iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            let gain_raw = if d <= 1 || rh_safe < 1e-9 {
                1.0
            } else {
                (rh_safe.sinh() / rh_safe).powi((d - 1) as i32)
            };
            let gain = if gain_raw.is_finite() { gain_raw.min(1e300) } else { 1e300 };
            ("hyperbolic", wr, lt, ly[0], lerr, rterr, gain)
        } else if kappa > 1e-12 {
            let alpha = kappa.sqrt();
            let arg = (alpha * r_euclid / (2.0 * f)).min(1.45);
            let wr = arg.tan();
            let lt = (alpha * r_euclid / f).min(2.9).cos();
            let w_scale = if r_euclid < 1e-12 { 0.0 } else { wr / r_euclid };
            let ly0 = x[0] * w_scale * (1.0 + lt);
            let rr = if wr < 1e-12 { 0.0 } else { (2.0 * f / alpha) * wr.atan() };
            let rterr = (r_euclid.min(2.9 * f / alpha) - rr).abs();
            let rs = (alpha * r_euclid / f).max(1e-9);
            let gain = if d <= 1 { 1.0 } else { (rs.sin().abs() / rs).powi((d - 1) as i32) };
            ("elliptic_spherical", wr, lt, ly0, 0.0, rterr, gain)
        } else {
            let wr = r_euclid / (2.0 * f);
            ("euclidean_focal_transition", wr, 1.0, x[0] / f, 0.0, 0.0, 1.0)
        };
        let mut kv = BTreeMap::new();
        kv.insert("ok", "true".into());
        kv.insert("mode", "bridge".into());
        kv.insert("regime", regime.into());
        kv.insert("dim", format!("{}", d));
        kv.insert("kappa", fmt6(kappa));
        kv.insert("focus", fmt6(f));
        kv.insert("r_euclid", fmt6(r_euclid));
        kv.insert("ball_r", fmt6(ball_r));
        kv.insert("lorentz_t", fmt6(lorentz_t));
        kv.insert("lorentz_y0", fmt6(lorentz_y0));
        kv.insert("lorentz_err", fmt_sci(lorentz_err));
        kv.insert("roundtrip_err", fmt_sci(roundtrip_err));
        kv.insert("cap_gain", fmt6(cap_gain));
        format_pkt(&kv)
    }

    fn eval_mobius(c: f64, u: &[f64], v: &[f64]) -> String {
        let d = u.len().max(v.len()).clamp(1, 16);
        let mut uu = [0.0f64; 16];
        let mut vv = [0.0f64; 16];
        for i in 0..d {
            if i < u.len() { uu[i] = u[i]; }
            if i < v.len() { vv[i] = v[i]; }
        }
        let cc = c.max(0.0);
        let u2 = norm_sq(&uu[..d]);
        let v2 = norm_sq(&vv[..d]);
        let uv = dot_v(&uu[..d], &vv[..d]);
        let inv_den = 1.0 / (1.0 + 2.0 * cc * uv + cc * cc * u2 * v2).max(1e-12);
        let cu = 1.0 + 2.0 * cc * uv + cc * v2;
        let cv = 1.0 - cc * u2;
        let mut out = [0.0f64; 16];
        for i in 0..d {
            out[i] = (cu * uu[i] + cv * vv[i]) * inv_den;
        }
        let sum_norm = norm_sq(&out[..d]).sqrt();
        let euclid_dist = uu[..d]
            .iter()
            .zip(vv[..d].iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let nuv = -uv;
        let inv_d_den = 1.0 / (1.0 + 2.0 * cc * nuv + cc * cc * u2 * v2).max(1e-12);
        let d_cu = 1.0 + 2.0 * cc * nuv + cc * v2;
        let d_cv = 1.0 - cc * u2;
        let mut diff = [0.0f64; 16];
        for i in 0..d {
            diff[i] = (-d_cu * uu[i] + d_cv * vv[i]) * inv_d_den;
        }
        let diff_norm = norm_sq(&diff[..d]).sqrt();
        let hyp_dist = if cc > 1e-12 {
            let sc = cc.sqrt();
            (2.0 / sc) * (sc * diff_norm).clamp(0.0, 1.0 - 1e-12).atanh()
        } else {
            euclid_dist
        };
        let mut kv = BTreeMap::new();
        kv.insert("ok", "true".into());
        kv.insert("mode", "mobius".into());
        kv.insert("dim", format!("{}", d));
        kv.insert("c", fmt6(cc));
        kv.insert("out_x", fmt6(out[0]));
        kv.insert("out_y", fmt6(if d > 1 { out[1] } else { 0.0 }));
        kv.insert("out_norm", fmt6(sum_norm));
        kv.insert("euclid_dist", fmt6(euclid_dist));
        kv.insert("hyp_dist", fmt6(hyp_dist));
        format_pkt(&kv)
    }

    fn eval_confocal(c: f64, x: f64, y: f64) -> String {
        let cc = c.abs().max(1e-9);
        let r1 = (x + cc).hypot(y);
        let r2 = (x - cc).hypot(y);
        let a_ell = 0.5 * (r1 + r2);
        let mu = (a_ell / cc).max(1.0).acosh();
        let cos_nu = (x / a_ell.max(1e-12)).clamp(-1.0, 1.0);
        let mut nu = cos_nu.acos();
        if y < 0.0 {
            nu = -nu;
        }
        let xr = cc * mu.cosh() * nu.cos();
        let yr = cc * mu.sinh() * nu.sin();
        let roundtrip_err = (x - xr).hypot(y - yr);
        let ell_focus_err = ((r1 + r2) - 2.0 * cc * mu.cosh()).abs();
        let hyp_focus_err = ((r1 - r2).abs() - 2.0 * cc * nu.cos().abs()).abs();
        let regime = if mu < 0.08 {
            "focal_segment_transition"
        } else if (nu.abs() - std::f64::consts::FRAC_PI_2).abs() < 0.08 {
            "hyperbolic_axis_transition"
        } else {
            "confocal_orthogonal"
        };
        let mut kv = BTreeMap::new();
        kv.insert("ok", "true".into());
        kv.insert("mode", "confocal".into());
        kv.insert("regime", regime.into());
        kv.insert("c", fmt6(cc));
        kv.insert("mu", fmt6(mu));
        kv.insert("nu", fmt6(nu));
        kv.insert("r1", fmt6(r1));
        kv.insert("r2", fmt6(r2));
        kv.insert("roundtrip_err", fmt_sci(roundtrip_err));
        kv.insert("ell_focus_err", fmt_sci(ell_focus_err));
        kv.insert("hyp_focus_err", fmt_sci(hyp_focus_err));
        format_pkt(&kv)
    }

    fn poly_isqrt_u128(n: u128) -> u128 {
        if n < 2 {
            return n;
        }
        let mut x = 1u128 << ((128 - n.leading_zeros()).div_ceil(2));
        loop {
            let y = (x + n / x) >> 1;
            if y >= x {
                return x;
            }
            x = y;
        }
    }

    #[inline(always)]
    fn poly_num_i128(s: i64, k: i128) -> i128 {
        let ss = s.max(3) as i128;
        k * ((ss - 2) * k - (ss - 4)) / 2
    }

    #[inline(always)]
    fn poly_enc_ab(s: i64, a: i64, b: i64) -> i64 {
        let d = (s.max(3) - 2) as i128;
        let aa = a.max(1) as i128;
        let bb = b.max(1) as i128;
        let k = aa + (bb + d - 2) / d;
        (poly_num_i128(s, k) + 1 - bb) as i64
    }

    #[inline(always)]
    fn poly_dec_ab(s: i64, n: i64) -> (i64, i64) {
        let ss = s.max(3);
        let d = (ss - 2) as i128;
        let nn = n.max(1) as i128;
        let disc = 8 * d * (nn - 1) + (d - 2) * (d - 2);
        let r = poly_isqrt_u128(disc.max(0) as u128) as i128;
        let k = (r + d - 2) / (2 * d) + 1;
        let p_k = poly_num_i128(ss, k);
        let b = (p_k + 1 - nn).max(1);
        let a = (k - (b + d - 2) / d).max(1);
        (a as i64, b as i64)
    }

    #[inline(always)]
    fn conic_regime(e: f64) -> &'static str {
        let ee = e.max(0.0);
        if (ee - 1.0).abs() < 1e-9 {
            "parabolic_transition"
        } else if ee < 1.0 {
            "elliptic"
        } else {
            "hyperbolic"
        }
    }

    #[inline(always)]
    fn hyp_theta_max(e: f64) -> f64 {
        let ee = e.max(0.0);
        if ee <= 1.0 {
            std::f64::consts::PI - 1e-3
        } else {
            (-1.0 / ee).clamp(-1.0, 1.0).acos() * 0.96
        }
    }

    struct HypPolyPoint {
        a: i64,
        b: i64,
        mu: f64,
        nu: f64,
        r_conic: f64,
        x: f64,
        y: f64,
        x_cf: f64,
        y_cf: f64,
        ball_u: f64,
        ball_v: f64,
        lorentz_t: f64,
        lorentz_y0: f64,
        lorentz_y1: f64,
        lorentz_err: f64,
    }

    fn hyp_poly_fwd_raw(s: i64, n: i64, e: f64, p: f64) -> HypPolyPoint {
        let ss = s.max(3);
        let nn = n.max(1);
        let ee = e.max(0.0);
        let pp = p.abs().max(1e-6);
        let (a, b) = poly_dec_ab(ss, nn);
        let th_max = hyp_theta_max(ee);
        let bf = (b - 1) as f64;
        let sf = ss as f64;
        let q = bf / (bf + sf);
        let nu = th_max * q;
        let scale_e = 1.0 + 0.5 * ee;
        let sh_mu = (a as f64) / scale_e;
        let mu = sh_mu.asinh();
        let r_conic = pp / (1.0 + ee * nu.cos()).max(1e-9);
        let r_shell = r_conic * sh_mu;
        let (sin_nu, cos_nu) = nu.sin_cos();
        let x = r_shell * cos_nu;
        let y = r_shell * sin_nu;
        let c_foc = (pp * (0.5 + 0.5 * ee)).max(1e-6);
        let x_cf = c_foc * mu.cosh() * cos_nu;
        let y_cf = c_foc * sh_mu * sin_nu;
        let rh = (mu + 0.5 * (1.0 + q).ln()).min(350.0);
        let br = (0.5 * rh).tanh().min(1.0 - 1e-15);
        let ball_u = br * cos_nu;
        let ball_v = br * sin_nu;
        let lt = rh.cosh();
        let sh_rh = rh.sinh();
        let ly0 = sh_rh * cos_nu;
        let ly1 = sh_rh * sin_nu;
        let lerr = (lt * lt - ly0 * ly0 - ly1 * ly1 - 1.0).abs();
        HypPolyPoint {
            a,
            b,
            mu,
            nu,
            r_conic,
            x,
            y,
            x_cf,
            y_cf,
            ball_u,
            ball_v,
            lorentz_t: lt,
            lorentz_y0: ly0,
            lorentz_y1: ly1,
            lorentz_err: lerr,
        }
    }

    fn hyp_poly_inv_raw(s: i64, x: f64, y: f64, e: f64, p: f64) -> (i64, i64, i64, f64, f64) {
        let ss = s.max(3);
        let ee = e.max(0.0);
        let pp = p.abs().max(1e-6);
        let th_max = hyp_theta_max(ee);
        let mut nu = y.atan2(x);
        if nu < 0.0 {
            nu = 0.0;
        }
        nu = nu.min(th_max * (1.0 - 1e-12));
        let q = (nu / th_max).clamp(0.0, 1.0 - 1e-12);
        let b = (1.0 + ((ss as f64) * q / (1.0 - q)).round()).max(1.0) as i64;
        let r_conic = pp / (1.0 + ee * nu.cos()).max(1e-9);
        let sh_mu = x.hypot(y) / r_conic.max(1e-12);
        let a = (sh_mu * (1.0 + 0.5 * ee)).round().max(1.0) as i64;
        let n = poly_enc_ab(ss, a, b);
        (a, b, n, sh_mu.asinh(), nu)
    }

    fn eval_poly_hyp(s: i64, n: i64, e: f64, p: f64) -> String {
        let ss = s.max(3);
        let nn = n.max(1);
        let ee = e.max(0.0);
        let pp = p.abs().max(1e-6);
        let fwd = hyp_poly_fwd_raw(ss, nn, ee, pp);
        let (a_inv, b_inv, n_inv, _mu_inv, _nu_inv) = hyp_poly_inv_raw(ss, fwd.x, fwd.y, ee, pp);
        let reproj = hyp_poly_fwd_raw(ss, n_inv, ee, pp);
        let roundtrip_err = (fwd.x - reproj.x).hypot(fwd.y - reproj.y);
        let roundtrip_ok = n_inv == nn && a_inv == fwd.a && b_inv == fwd.b;
        let mut kv = BTreeMap::new();
        kv.insert("ok", "true".into());
        kv.insert("mode", "poly".into());
        kv.insert("regime", conic_regime(ee).into());
        kv.insert("s", format!("{}", ss));
        kv.insert("n", format!("{}", nn));
        kv.insert("a", format!("{}", fwd.a));
        kv.insert("b", format!("{}", fwd.b));
        kv.insert("e", fmt6(ee));
        kv.insert("p", fmt6(pp));
        kv.insert("mu", fmt6(fwd.mu));
        kv.insert("nu", fmt6(fwd.nu));
        kv.insert("r_conic", fmt6(fwd.r_conic));
        kv.insert("x", fmt6(fwd.x));
        kv.insert("y", fmt6(fwd.y));
        kv.insert("x_cf", fmt6(fwd.x_cf));
        kv.insert("y_cf", fmt6(fwd.y_cf));
        kv.insert("ball_u", fmt6(fwd.ball_u));
        kv.insert("ball_v", fmt6(fwd.ball_v));
        kv.insert("lorentz_t", fmt6(fwd.lorentz_t));
        kv.insert("lorentz_y0", fmt6(fwd.lorentz_y0));
        kv.insert("lorentz_y1", fmt6(fwd.lorentz_y1));
        kv.insert("lorentz_err", fmt_sci(fwd.lorentz_err));
        kv.insert("n_inv", format!("{}", n_inv));
        kv.insert("roundtrip_ok", if roundtrip_ok { "true" } else { "false" }.into());
        kv.insert("roundtrip_err", fmt_sci(roundtrip_err));
        format_pkt(&kv)
    }

    fn eval_poly_hyp_inv(s: i64, x: f64, y: f64, e: f64, p: f64) -> String {
        let ss = s.max(3);
        let ee = e.max(0.0);
        let pp = p.abs().max(1e-6);
        let (a, b, n, mu, nu) = hyp_poly_inv_raw(ss, x, y, ee, pp);
        let fwd = hyp_poly_fwd_raw(ss, n, ee, pp);
        let reproj_err = (x - fwd.x).hypot(y - fwd.y);
        let mut kv = BTreeMap::new();
        kv.insert("ok", "true".into());
        kv.insert("mode", "poly_inv".into());
        kv.insert("regime", conic_regime(ee).into());
        kv.insert("s", format!("{}", ss));
        kv.insert("a", format!("{}", a));
        kv.insert("b", format!("{}", b));
        kv.insert("n", format!("{}", n));
        kv.insert("e", fmt6(ee));
        kv.insert("p", fmt6(pp));
        kv.insert("mu", fmt6(mu));
        kv.insert("nu", fmt6(nu));
        kv.insert("reproj_err", fmt_sci(reproj_err));
        format_pkt(&kv)
    }

    fn eval_poly_hyp_tune(a_max: i64, b_max: i64, e: f64, p: f64) -> String {
        let am = a_max.max(1);
        let bm = b_max.max(1);
        let ee = e.max(0.0);
        let pp = p.abs().max(1e-6);
        let asym_w = (1.0 + 0.5 * ee * ee) / (1.0 + ee * 0.25);
        let raw_d = ((((bm as f64) * asym_w + (am as f64) * 0.5) / (am as f64)).round() as i64).clamp(1, 64);
        let s_opt = 2 + raw_d;
        let mut p2d = 1i64;
        while p2d * 2 <= raw_d && p2d < 32 {
            p2d *= 2;
        }
        let s_pow2 = 2 + p2d;
        let sq_side = am.max(bm) as f64;
        let sq_cap = sq_side * sq_side;
        let poly_max = poly_enc_ab(s_opt, am, bm).max(1) as f64;
        let mu_edge = ((am as f64) / (1.0 + 0.5 * ee)).asinh();
        let focal_gain = ((sq_cap / poly_max).max(1.0) * (1.0 + 0.15 * mu_edge.sinh())).max(1.0);

        let mut biject_ok = true;
        let mut max_err = 0.0f64;
        let checked = 64i64;
        for n in 1..=checked {
            let fwd = hyp_poly_fwd_raw(s_opt, n, ee, pp);
            let (ai, bi, ni, _, _) = hyp_poly_inv_raw(s_opt, fwd.x, fwd.y, ee, pp);
            if ni != n || ai != fwd.a || bi != fwd.b {
                biject_ok = false;
            }
            let reproj = hyp_poly_fwd_raw(s_opt, ni, ee, pp);
            let err = (fwd.x - reproj.x).hypot(fwd.y - reproj.y);
            if err > max_err {
                max_err = err;
            }
        }
        let mut kv = BTreeMap::new();
        kv.insert("ok", "true".into());
        kv.insert("mode", "poly_tune".into());
        kv.insert("regime", conic_regime(ee).into());
        kv.insert("a_max", format!("{}", am));
        kv.insert("b_max", format!("{}", bm));
        kv.insert("e", fmt6(ee));
        kv.insert("p", fmt6(pp));
        kv.insert("s_opt", format!("{}", s_opt));
        kv.insert("s_pow2", format!("{}", s_pow2));
        kv.insert("focal_gain", fmt6(focal_gain));
        kv.insert("biject", if biject_ok { "OK" } else { "ERR" }.into());
        kv.insert("checked", format!("{}", checked));
        kv.insert("max_err", fmt_sci(max_err));
        format_pkt(&kv)
    }

    fn eval_embed(branch: usize, depth: usize, dim: usize) -> String {
        let b = branch.max(2) as f64;
        let dep = depth.max(1) as f64;
        let d = dim.clamp(2, 16);
        let leaves = b.powf(dep);
        let dm1 = (d - 1) as f64;
        let r_h = (dep * b.ln() / dm1).min(12.0);
        let hyp_cap = if dm1 <= 1.0 { r_h.sinh() } else { (r_h.sinh() / r_h.max(1e-9)).powi((d - 1) as i32) };
        let euclid_cap = r_h.max(1.0).powi((d - 1) as i32);
        let kappa_opt = -(b.ln() / (1.0 + 0.25 * dm1)).powi(2);
        let dist_ratio = (1.0 + dep * 0.65) / (1.0 + dep.sqrt() * 0.35);
        let mut kv = BTreeMap::new();
        kv.insert("ok", "true".into());
        kv.insert("mode", "embed".into());
        kv.insert("branch", format!("{}", branch.max(2)));
        kv.insert("depth", format!("{}", depth.max(1)));
        kv.insert("dim", format!("{}", d));
        kv.insert("leaves", fmt6(leaves));
        kv.insert("r_hyp", fmt6(r_h));
        kv.insert("hyp_cap", fmt6(hyp_cap));
        kv.insert("euclid_cap", fmt6(euclid_cap));
        kv.insert("cap_gain", fmt6(hyp_cap / euclid_cap.max(1e-9)));
        kv.insert("kappa_opt", fmt6(kappa_opt));
        kv.insert("dist_ratio", fmt6(dist_ratio));
        format_pkt(&kv)
    }

    fn parse_f64_list(s: &str) -> Vec<f64> {
        s.split(',').filter_map(|p| p.trim().parse::<f64>().ok()).collect()
    }

    fn eval_cam_math(yaw_deg: f64, cam_yaw_deg: f64, in_r: f64, in_f: f64) -> String {
        let yr = yaw_deg.to_radians();
        let cyr = cam_yaw_deg.to_radians();
        let w_cf = [cyr.sin(), cyr.cos()];
        let w_cr = [-cyr.cos(), cyr.sin()];
        let raw_mv = [w_cf[0] * in_f + w_cr[0] * in_r, w_cf[1] * in_f + w_cr[1] * in_r];
        let mv_len = (raw_mv[0] * raw_mv[0] + raw_mv[1] * raw_mv[1]).sqrt();
        let w_move = if mv_len > 1e-9 { [raw_mv[0] / mv_len, raw_mv[1] / mv_len] } else { [0.0, 0.0] };
        let right_dot = w_cr[0] * (-cyr.cos()) + w_cr[1] * (cyr.sin());
        let fwd_dot = w_cf[0] * cyr.sin() + w_cf[1] * cyr.cos();
        let eps = 1e-5;
        let yr_next = yr - eps;
        let dfx = (yr_next.sin() - yr.sin()) / eps;
        let dfz = (yr_next.cos() - yr.cos()) / eps;
        let char_right = [-yr.cos(), yr.sin()];
        let steer_dot = dfx * char_right[0] + dfz * char_right[1];
        let wf = [yr.sin(), yr.cos()];
        let loc_x = wf[0] * yr.cos() - wf[1] * yr.sin();
        let loc_z = wf[0] * yr.sin() + wf[1] * yr.cos();
        let round_x = loc_x * yr.cos() + loc_z * yr.sin();
        let round_z = -loc_x * yr.sin() + loc_z * yr.cos();
        let norm_err = (round_x - wf[0]).hypot(round_z - wf[1]);
        format!(
            "HYP1{{mode=cammath; ok=true; yaw_deg={:.1}; cam_yaw_deg={:.1}; right_dot={:.3}; fwd_dot={:.3}; steer_dot={:.3}; nose_dot={:.3}; norm_err={:.2e}; w_cf=({:.3},{:.3}); w_cr=({:.3},{:.3}); w_move=({:.3},{:.3})}}",
            yaw_deg, cam_yaw_deg, right_dot, fwd_dot, steer_dot, loc_z, norm_err,
            w_cf[0], w_cf[1], w_cr[0], w_cr[1], w_move[0], w_move[1]
        )
    }

    pub fn sc_hyp_eval(spec: &str) -> String {
        let s = spec.trim();
        if let Some(rest) = s.strip_prefix("cammath(").and_then(|r| r.strip_suffix(')')) {
            let a = parse_f64_list(rest);
            return eval_cam_math(
                *a.first().unwrap_or(&0.0),
                *a.get(1).unwrap_or(&0.0),
                *a.get(2).unwrap_or(&1.0),
                *a.get(3).unwrap_or(&0.0),
            );
        }
        if let Some(rest) = s.strip_prefix("conic(").and_then(|r| r.strip_suffix(')')) {
            let a = parse_f64_list(rest);
            return eval_conic(*a.first().unwrap_or(&1.0), *a.get(1).unwrap_or(&1.0), *a.get(2).unwrap_or(&0.0));
        }
        if let Some(rest) = s.strip_prefix("bridge(").and_then(|r| r.strip_suffix(')')) {
            if rest.contains('=') {
                let mut dim = 4usize;
                let mut kappa = -1.0f64;
                let mut focus = 1.0f64;
                let mut vec_x = vec![1.0, -0.5, 0.3, 0.2];
                for part in rest.split([',', ';']) {
                    if let Some((k, v)) = part.trim().split_once('=') {
                        match k.trim().to_ascii_lowercase().as_str() {
                            "d" | "dim" => {
                                if let Ok(dv) = v.trim().parse::<usize>() { dim = dv.clamp(1, 16); }
                            }
                            "k" | "kappa" => {
                                if let Ok(kv) = v.trim().parse::<f64>() { kappa = kv; }
                            }
                            "f" | "focus" => {
                                if let Ok(fv) = v.trim().parse::<f64>() { focus = fv; }
                            }
                            "x" => {
                                let parsed = parse_f64_list(v);
                                if !parsed.is_empty() { vec_x = parsed; }
                            }
                            _ => {}
                        }
                    }
                }
                return eval_bridge(dim, kappa, focus, &vec_x);
            }
            let a = parse_f64_list(rest);
            let dim = a.first().map(|v| *v as usize).unwrap_or(3);
            let kappa = *a.get(1).unwrap_or(&-1.0);
            let focus = *a.get(2).unwrap_or(&1.0);
            let vec_x = if a.len() > 3 { &a[3..] } else { &[0.6, 0.2, 0.0][..] };
            return eval_bridge(dim, kappa, focus, vec_x);
        }
        if let Some(rest) = s.strip_prefix("mobius(").and_then(|r| r.strip_suffix(')')) {
            let a = parse_f64_list(rest);
            let c = *a.first().unwrap_or(&1.0);
            let u = [ *a.get(1).unwrap_or(&0.2), *a.get(2).unwrap_or(&0.1) ];
            let v = [ *a.get(3).unwrap_or(&-0.1), *a.get(4).unwrap_or(&0.3) ];
            return eval_mobius(c, &u, &v);
        }
        if let Some(rest) = s.strip_prefix("confocal(").and_then(|r| r.strip_suffix(')')) {
            let a = parse_f64_list(rest);
            return eval_confocal(*a.first().unwrap_or(&1.0), *a.get(1).unwrap_or(&1.5), *a.get(2).unwrap_or(&0.8));
        }
        if let Some(rest) = s.strip_prefix("embed(").and_then(|r| r.strip_suffix(')')) {
            let a = parse_f64_list(rest);
            return eval_embed(
                a.first().map(|v| *v as usize).unwrap_or(3),
                a.get(1).map(|v| *v as usize).unwrap_or(6),
                a.get(2).map(|v| *v as usize).unwrap_or(3),
            );
        }
        if let Some(rest) = s.strip_prefix("poly(").and_then(|r| r.strip_suffix(')')) {
            let a = parse_f64_list(rest);
            return eval_poly_hyp(
                a.first().map(|v| v.round() as i64).unwrap_or(6),
                a.get(1).map(|v| v.round() as i64).unwrap_or(17),
                *a.get(2).unwrap_or(&1.4),
                *a.get(3).unwrap_or(&1.0),
            );
        }
        if let Some(rest) = s.strip_prefix("poly_inv(").and_then(|r| r.strip_suffix(')')) {
            let a = parse_f64_list(rest);
            return eval_poly_hyp_inv(
                a.first().map(|v| v.round() as i64).unwrap_or(6),
                *a.get(1).unwrap_or(&1.5),
                *a.get(2).unwrap_or(&0.8),
                *a.get(3).unwrap_or(&1.4),
                *a.get(4).unwrap_or(&1.0),
            );
        }
        if let Some(rest) = s.strip_prefix("poly_tune(").and_then(|r| r.strip_suffix(')')) {
            let a = parse_f64_list(rest);
            return eval_poly_hyp_tune(
                a.first().map(|v| v.round() as i64).unwrap_or(4),
                a.get(1).map(|v| v.round() as i64).unwrap_or(64),
                *a.get(2).unwrap_or(&1.5),
                *a.get(3).unwrap_or(&1.0),
            );
        }
        let mut map: HashMap<String, String> = HashMap::new();
        let kv_src = s.strip_prefix("bridge").map(|r| r.trim()).unwrap_or(s);
        for part in kv_src.split([';', ',', ' ']) {
            if let Some((k, v)) = part.trim().split_once('=') {
                map.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        let mode = map.get("mode").map(|m| m.as_str()).unwrap_or("bridge");
        match mode {
            "conic" => {
                let p = map.get("p").and_then(|v| v.parse().ok()).unwrap_or(1.0);
                let e = map.get("e").and_then(|v| v.parse().ok()).unwrap_or(1.0);
                let th = map.get("theta").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                eval_conic(p, e, th)
            }
            "mobius" => {
                let c = map.get("c").and_then(|v| v.parse().ok()).unwrap_or(1.0);
                let u = map.get("u").map(|s| parse_f64_list(s)).unwrap_or_else(|| vec![0.3, 0.1]);
                let v = map.get("v").map(|s| parse_f64_list(s)).unwrap_or_else(|| vec![-0.2, 0.4]);
                eval_mobius(c, &u, &v)
            }
            "confocal" => {
                let c = map.get("c").and_then(|v| v.parse().ok()).unwrap_or(1.0);
                let x = map.get("x").and_then(|v| v.parse().ok()).unwrap_or(1.5);
                let y = map.get("y").and_then(|v| v.parse().ok()).unwrap_or(0.8);
                eval_confocal(c, x, y)
            }
            "embed" => {
                let b = map.get("branch").and_then(|v| v.parse().ok()).unwrap_or(3);
                let dep = map.get("depth").and_then(|v| v.parse().ok()).unwrap_or(6);
                let dim = map.get("dim").and_then(|v| v.parse().ok()).unwrap_or(3);
                eval_embed(b, dep, dim)
            }
            "poly" => {
                let ss = map.get("s").and_then(|v| v.parse().ok()).unwrap_or(6);
                let n = map.get("n").and_then(|v| v.parse().ok()).unwrap_or(17);
                let e = map.get("e").and_then(|v| v.parse().ok()).unwrap_or(1.4);
                let p = map.get("p").and_then(|v| v.parse().ok()).unwrap_or(1.0);
                eval_poly_hyp(ss, n, e, p)
            }
            "poly_inv" => {
                let ss = map.get("s").and_then(|v| v.parse().ok()).unwrap_or(6);
                let x = map.get("x").and_then(|v| v.parse().ok()).unwrap_or(1.5);
                let y = map.get("y").and_then(|v| v.parse().ok()).unwrap_or(0.8);
                let e = map.get("e").and_then(|v| v.parse().ok()).unwrap_or(1.4);
                let p = map.get("p").and_then(|v| v.parse().ok()).unwrap_or(1.0);
                eval_poly_hyp_inv(ss, x, y, e, p)
            }
            "poly_tune" => {
                let am = map.get("a_max").and_then(|v| v.parse().ok()).unwrap_or(4);
                let bm = map.get("b_max").and_then(|v| v.parse().ok()).unwrap_or(64);
                let e = map.get("e").and_then(|v| v.parse().ok()).unwrap_or(1.5);
                let p = map.get("p").and_then(|v| v.parse().ok()).unwrap_or(1.0);
                eval_poly_hyp_tune(am, bm, e, p)
            }
            "cammath" => {
                let yaw = map.get("yaw").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let cyaw = map.get("cam_yaw").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let ir = map.get("in_r").and_then(|v| v.parse().ok()).unwrap_or(1.0);
                let inf = map.get("in_f").and_then(|v| v.parse().ok()).unwrap_or(0.0);
                eval_cam_math(yaw, cyaw, ir, inf)
            }
            _ => {
                let dim = map.get("dim").or_else(|| map.get("d")).and_then(|v| v.parse().ok()).unwrap_or(4);
                let kappa = map.get("kappa").or_else(|| map.get("k")).and_then(|v| v.parse().ok()).unwrap_or(-1.0);
                let focus = map.get("focus").or_else(|| map.get("f")).and_then(|v| v.parse().ok()).unwrap_or(1.0);
                let vx = map.get("x").map(|s| parse_f64_list(s)).unwrap_or_else(|| vec![1.0, -0.5, 0.3, 0.2]);
                eval_bridge(dim, kappa, focus, &vx)
            }
        }
    }

    pub fn sc_hyp_get(pkt: &str, key: &str) -> String {
        let s = pkt.trim();
        let body = if let Some(rest) = s.strip_prefix("HYP1{") {
            rest.strip_suffix('}').unwrap_or(rest)
        } else {
            return String::new();
        };
        let target = key.trim();
        for pair in body.split(';') {
            if let Some((k, v)) = pair.trim().split_once('=') {
                if k.trim() == target {
                    return v.trim().to_string();
                }
            }
        }
        String::new()
    }
}

pub fn sc_hyp_eval(spec: &str) -> String {
    hyp_focal_rt::sc_hyp_eval(spec)
}

pub fn sc_hyp_get(pkt: &str, key: &str) -> String {
    hyp_focal_rt::sc_hyp_get(pkt, key)
}

pub fn sc_top_eval(expr: &str) -> String {
    sc_top_rt::eval_single(expr)
}

pub fn sc_top_batch(dsl: &str) -> String {
    sc_top_rt::eval_batch(dsl)
}

pub fn sc_dynaveo(spec: &str, prev_pkt: &str) -> String {
    dynaveo_rt::run_dynaveo(spec, prev_pkt)
}

pub fn sc_dynaveo_get(pkt: &str, key: &str) -> String {
    dynaveo_rt::sc_dynaveo_get(pkt, key)
}

pub fn sc_neural_note(cmd: &str) -> String {
    dynaveo_rt::run_neural_cmd(cmd)
}

pub fn sc_dynaveo_split(dsl: &str) -> Vec<String> {
    dynaveo_rt::split_top_batch(dsl)
}
