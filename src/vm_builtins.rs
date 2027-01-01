//! Builtin Function Evaluators for the stackC Dual-Stack VM (m_builtins).
//!
//! Separated from m via VmBuiltinHost (cycles = 0, an_out = 5).

use std::collections::HashMap;

use crate::ast::Expr;
use crate::poly_swar::poly_isqrt_u128;
use crate::vm_types::{RuntimeVar, StackImg, StackMat, Value, VmStackReflect};

pub(crate) trait VmBuiltinHost {
    fn eval_arg(&mut self, expr: &Expr, env: &mut HashMap<String, RuntimeVar>) -> Result<Value, String>;
    fn call_ctx(&self) -> u64;
    fn set_call_ctx(&mut self, val: u64);
    fn push_stdout(&mut self, line: String);
    fn elapsed_ms(&self) -> f64;
    fn stacks(&self) -> &HashMap<String, VmStackReflect>;
    fn stacks_mut(&mut self) -> &mut HashMap<String, VmStackReflect>;
    fn fn_sigs(&self) -> &HashMap<String, String>;
}
fn vm_call_rel_shift(call_ctx: u64, base_k: i64) -> u32 {
        let depth = (call_ctx & 0xFF) as i64;
        let stride = (((call_ctx >> 8) & 0xFF).max(1)) as i64;
        ((base_k.wrapping_add(depth.wrapping_mul(stride))) & 63) as u32
    }

pub(crate) fn vm_call_slice(call_ctx: u64, x: i64, width: i64) -> i64 {
        let w = width.clamp(1, 63) as u32;
        let m = (1u64 << w) - 1;
        (((x as u64).wrapping_shr(vm_call_rel_shift(call_ctx, 0))) & m) as i64
    }

fn vm_part1by1_64(n: i64) -> u64 {
        let mut x = (n as u64) & 0x0000_0000_FFFF_FFFF;
        x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
        x = (x | (x << 8))  & 0x00FF_00FF_00FF_00FF;
        x = (x | (x << 4))  & 0x0F0F_0F0F_0F0F_0F0F;
        x = (x | (x << 2))  & 0x3333_3333_3333_3333;
        (x | (x << 1)) & 0x5555_5555_5555_5555
    }

fn vm_compact1by1_64(mut x: u64) -> i64 {
        x &= 0x5555_5555_5555_5555;
        x = (x | (x >> 1))  & 0x3333_3333_3333_3333;
        x = (x | (x >> 2))  & 0x0F0F_0F0F_0F0F_0F0F;
        x = (x | (x >> 4))  & 0x00FF_00FF_00FF_00FF;
        x = (x | (x >> 8))  & 0x0000_FFFF_0000_FFFF;
        ((x | (x >> 16)) & 0x0000_0000_FFFF_FFFF) as i64
    }

fn vm_part1by2_64(n: i64) -> u64 {
        let mut x = (n as u64) & 0x1F_FFFF;
        x = (x | (x << 32)) & 0x001F_0000_0000_FFFF;
        x = (x | (x << 16)) & 0x001F_0000_FF00_00FF;
        x = (x | (x << 8))  & 0x100F_00F0_0F00_F00F;
        x = (x | (x << 4))  & 0x10C3_0C30_C30C_30C3;
        (x | (x << 2)) & 0x1249_2492_4924_9249
    }

fn vm_compact1by2_64(mut x: u64) -> i64 {
        x &= 0x1249_2492_4924_9249;
        x = (x | (x >> 2))  & 0x10C3_0C30_C30C_30C3;
        x = (x | (x >> 4))  & 0x100F_00F0_0F00_F00F;
        x = (x | (x >> 8))  & 0x001F_0000_FF00_00FF;
        x = (x | (x >> 16)) & 0x001F_0000_0000_FFFF;
        ((x | (x >> 32)) & 0x1F_FFFF) as i64
    }

    #[inline(never)]
fn req_arg<'a>(args: &'a [Expr], idx: usize, name: &str) -> Result<&'a Expr, String> {
    args.get(idx).ok_or_else(|| format!("Builtin '{name}' expects at least {} argument(s), got {}", idx + 1, args.len()))
}

fn eval_bit_call_builtin<H: VmBuiltinHost>(
    host: &mut H,
        name: &str,
        args: &[Expr],
        env: &mut HashMap<String, RuntimeVar>,
    ) -> Result<Value, String> {
        let mut vals = Vec::with_capacity(args.len());
        for a in args {
            vals.push(host.eval_arg(a, env)?);
        }
        let iv = |i: usize| vals.get(i).map(|v| v.as_i64()).unwrap_or(0);
        let fv = |i: usize| vals.get(i).map(|v| v.as_f64()).unwrap_or(0.0);
        match name {
            "call_depth" => Ok(Value::Int((host.call_ctx() & 0xFF) as i64)),
            "call_ctx" => Ok(Value::Int(host.call_ctx() as i64)),
            "call_set_stride" => {
                let s = iv(0).clamp(1, 16) as u64;
                let cc = host.call_ctx();
                let old = ((cc >> 8) & 0xFF) as i64;
                host.set_call_ctx((cc & !0xFF00) | (s << 8));
                Ok(Value::Int(old))
            }
            "call_set_mode" => {
                let m = iv(0).clamp(0, 3) as u64;
                let cc = host.call_ctx();
                let old = ((cc >> 16) & 0xF) as i64;
                host.set_call_ctx((cc & !(0xFu64 << 16)) | (m << 16));
                Ok(Value::Int(old))
            }
            "call_shl" => Ok(Value::Int((iv(0) as u64).wrapping_shl(vm_call_rel_shift(host.call_ctx(), iv(1))) as i64)),
            "call_shr" => Ok(Value::Int((iv(0) as u64).wrapping_shr(vm_call_rel_shift(host.call_ctx(), iv(1))) as i64)),
            "call_ror" => Ok(Value::Int((iv(0) as u64).rotate_right(vm_call_rel_shift(host.call_ctx(), iv(1))) as i64)),
            "call_mask" => {
                let w = iv(0).clamp(1, 63) as u32;
                let m = (1u64 << w) - 1;
                Ok(Value::Int(m.wrapping_shl(vm_call_rel_shift(host.call_ctx(), 0)) as i64))
            }
            "call_slice" | "call_switch_key" => Ok(Value::Int(vm_call_slice(host.call_ctx(), iv(0), iv(1)))),
            "call_pack_frame" => {
                let parent = iv(0) as u64;
                let val = iv(1) as u64;
                let w = iv(2).clamp(1, 63) as u32;
                let sh = vm_call_rel_shift(host.call_ctx(), 0);
                let m = (1u64 << w) - 1;
                Ok(Value::Int(((parent & !(m.wrapping_shl(sh))) | ((val & m).wrapping_shl(sh))) as i64))
            }
            "call_bit_hash" => {
                let x = iv(0) as u64;
                let depth = host.call_ctx() & 0xFF;
                let mut z = x ^ host.call_ctx() ^ depth.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                Ok(Value::Int((z ^ (z >> 31)) as i64))
            }
            "bit_switch_idx" => {
                let m = iv(0);
                Ok(Value::Int(if m == 0 { -1 } else { (m as u64).trailing_zeros() as i64 }))
            }
            "bit_not" => Ok(Value::Int(!iv(0))),
            "bit_popcnt" => Ok(Value::Int((iv(0) as u64).count_ones() as i64)),
            "bit_clz" => Ok(Value::Int((iv(0) as u64).leading_zeros() as i64)),
            "bit_ctz" => Ok(Value::Int((iv(0) as u64).trailing_zeros() as i64)),
            "bit_rol" => Ok(Value::Int((iv(0) as u64).rotate_left((iv(1) & 63) as u32) as i64)),
            "bit_ror" => Ok(Value::Int((iv(0) as u64).rotate_right((iv(1) & 63) as u32) as i64)),
            "bit_rev" => Ok(Value::Int((iv(0) as u64).reverse_bits() as i64)),
            "bit_bswap" => Ok(Value::Int((iv(0) as u64).swap_bytes() as i64)),
            "bit_pdep" => {
                let (mut s, mut m, mut res) = (iv(0) as u64, iv(1) as u64, 0u64);
                while m != 0 {
                    let lsb = 1u64 << m.trailing_zeros();
                    if (s & 1) != 0 { res |= lsb; }
                    s >>= 1; m &= m - 1;
                }
                Ok(Value::Int(res as i64))
            }
            "bit_pext" => {
                let (s, mut m, mut res, mut k) = (iv(0) as u64, iv(1) as u64, 0u64, 0u32);
                while m != 0 {
                    let lsb = 1u64 << m.trailing_zeros();
                    if (s & lsb) != 0 { res |= 1u64 << k; }
                    k += 1; m &= m - 1;
                }
                Ok(Value::Int(res as i64))
            }
            "bit_blend" => Ok(Value::Int((iv(0) & !iv(2)) | (iv(1) & iv(2)))),
            "bit_field_get" => {
                let (x, o, l) = (iv(0) as u64, (iv(1) & 63) as u32, iv(2).clamp(1, 64) as u32);
                let m = if l >= 64 { u64::MAX } else { (1u64 << l) - 1 };
                Ok(Value::Int(((x >> o) & m) as i64))
            }
            "bit_field_set" => {
                let (d, v, o, l) = (iv(0) as u64, iv(1) as u64, (iv(2) & 63) as u32, iv(3).clamp(1, 64) as u32);
                let m = if l >= 64 { u64::MAX } else { (1u64 << l) - 1 };
                let sm = m.wrapping_shl(o);
                Ok(Value::Int(((d & !sm) | ((v & m).wrapping_shl(o))) as i64))
            }
            "bit_gray_enc" => { let x = iv(0) as u64; Ok(Value::Int((x ^ (x >> 1)) as i64)) }
            "bit_gray_dec" => {
                let mut v = iv(0) as u64;
                v ^= v >> 1; v ^= v >> 2; v ^= v >> 4; v ^= v >> 8; v ^= v >> 16; v ^= v >> 32;
                Ok(Value::Int(v as i64))
            }
            "bit_zigzag_enc" => { let x = iv(0); Ok(Value::Int((x << 1) ^ (x >> 63))) }
            "bit_zigzag_dec" => { let u = iv(0); Ok(Value::Int((((u as u64) >> 1) as i64) ^ -(u & 1))) }
            "bit_morton2_enc" => Ok(Value::Int((vm_part1by1_64(iv(0)) | (vm_part1by1_64(iv(1)) << 1)) as i64)),
            "bit_morton2_dec_x" => Ok(Value::Int(vm_compact1by1_64(iv(0) as u64))),
            "bit_morton2_dec_y" => Ok(Value::Int(vm_compact1by1_64((iv(0) as u64) >> 1))),
            "bit_morton3_enc" => Ok(Value::Int((vm_part1by2_64(iv(0)) | (vm_part1by2_64(iv(1)) << 1) | (vm_part1by2_64(iv(2)) << 2)) as i64)),
            "bit_morton3_dec" => Ok(Value::Int(vm_compact1by2_64((iv(0) as u64) >> (iv(1).clamp(0, 2) as u32)))),
            "swar_pack4" => Ok(Value::Int((((iv(0) as u64) & 0xFFFF) | (((iv(1) as u64) & 0xFFFF) << 16) | (((iv(2) as u64) & 0xFFFF) << 32) | (((iv(3) as u64) & 0xFFFF) << 48)) as i64)),
            "swar_unpack4" => Ok(Value::Int((((iv(0) as u64) >> ((iv(1) & 3) * 16)) & 0xFFFF) as i64)),
            "swar_add4" => {
                let (au, bu, m) = (iv(0) as u64, iv(1) as u64, 0x7FFF_7FFF_7FFF_7FFFu64);
                Ok(Value::Int((((au & m).wrapping_add(bu & m)) ^ ((au ^ bu) & 0x8000_8000_8000_8000u64)) as i64))
            }
            "swar_sub4" => {
                let (au, bu, m, hi) = (iv(0) as u64, iv(1) as u64, 0x7FFF_7FFF_7FFF_7FFFu64, 0x8000_8000_8000_8000u64);
                Ok(Value::Int((((au | hi).wrapping_sub(bu & m)) ^ ((au ^ !bu) & hi)) as i64))
            }
            "swar_avg4" => {
                let (au, bu) = (iv(0) as u64, iv(1) as u64);
                Ok(Value::Int(((au & bu).wrapping_add(((au ^ bu) & 0xFFFE_FFFE_FFFE_FFFEu64) >> 1)) as i64))
            }
            "swar_shl4" => {
                let (p, sh) = (iv(0) as u64, iv(1).clamp(0, 15) as u32);
                let mask = ((0xFFFFu64 >> sh) & 0xFFFF) * 0x0001_0001_0001_0001u64;
                Ok(Value::Int(((p & mask) << sh) as i64))
            }
            "swar_shr4" => {
                let (p, sh) = (iv(0) as u64, iv(1).clamp(0, 15) as u32);
                let mask = ((0xFFFFu64 << sh) & 0xFFFF) * 0x0001_0001_0001_0001u64;
                Ok(Value::Int(((p & mask) >> sh) as i64))
            }
            "swar_rgba_lerp" => {
                let (a, b, t) = (iv(0) as u64, iv(1) as u64, iv(2).clamp(0, 256) as u64);
                let inv = 256u64 - t;
                let rb = (((a & 0x00FF_00FFu64) * inv + (b & 0x00FF_00FFu64) * t) >> 8) & 0x00FF_00FFu64;
                let ga = (((a >> 8) & 0x00FF_00FFu64) * inv + ((b >> 8) & 0x00FF_00FFu64) * t) & 0xFF00_FF00u64;
                Ok(Value::Int((rb | ga) as i64))
            }
            "bit_bayer4" => {
                let (xi, yi) = ((iv(0) & 3) as u32, (iv(1) & 3) as u32);
                let xxy = xi ^ yi;
                let b = ((yi & 1) << 3) | ((xxy & 1) << 2) | (yi & 2) | ((xxy & 2) >> 1);
                Ok(Value::Float((b as f64 + 0.5) * 0.0625))
            }
            "bit_hash_f01" => {
                let mut h = (iv(0) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (iv(1) as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    ^ (iv(2) as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
                h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                h ^= h >> 31;
                Ok(Value::Float(((h >> 11) as f64) * (1.0 / 9007199254740992.0)))
            }
            "bit_pack_sdf64" => {
                let v = match vals.get(2) { Some(Value::Vec3(u)) => *u, _ => [0.0; 3] };
                let (lo, hi) = (fv(3), fv(4));
                let inv = 1.0 / (hi - lo).abs().max(1e-12);
                let qx = (((v[0] - lo) * inv).clamp(0.0, 1.0) * 262143.0 + 0.5) as u64 & 0x3_FFFF;
                let qy = (((v[1] - lo) * inv).clamp(0.0, 1.0) * 262143.0 + 0.5) as u64 & 0x3_FFFF;
                let qz = (((v[2] - lo) * inv).clamp(0.0, 1.0) * 262143.0 + 0.5) as u64 & 0x3_FFFF;
                Ok(Value::Int((((iv(0) as u64) & 0xF) | (((iv(1) as u64) & 0x3F) << 4) | (qx << 10) | (qy << 28) | (qz << 46)) as i64))
            }
            "bit_unpack_sdf_pos" => {
                let (pu, lo, hi) = (iv(0) as u64, fv(1), fv(2));
                let scale = (hi - lo) / 262143.0;
                Ok(Value::Vec3([
                    lo + (((pu >> 10) & 0x3_FFFF) as f64) * scale,
                    lo + (((pu >> 28) & 0x3_FFFF) as f64) * scale,
                    lo + (((pu >> 46) & 0x3_FFFF) as f64) * scale,
                ]))
            }
            _ => Err(format!("Unknown bit/call builtin '{}'", name)),
        }
    }

    #[inline(never)]
fn poly_icbrt_u128(n: u128) -> u128 {
        if n == 0 { return 0; }
        let bits = 128 - n.leading_zeros();
        let mut lo = 1u128;
        let mut hi = 1u128 << bits.div_ceil(3).min(42);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if mid.checked_mul(mid).and_then(|sq| sq.checked_mul(mid)).is_some_and(|cb| cb <= n) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    }

fn poly_num_i128(s: i64, k: i128) -> i128 {
        if k <= 0 { return 0; }
        let d = (s.max(3).saturating_sub(2)) as i128;
        let inner = d.saturating_mul(k).saturating_sub(d - 2);
        k.saturating_mul(inner) / 2
    }

fn poly_shell_i128(s: i64, n: i64) -> i128 {
        if n <= 1 { return 1; }
        let d = (s.max(3).saturating_sub(2)) as i128;
        let t1 = (8i128).saturating_mul(d).saturating_mul(n as i128 - 1);
        let t2 = (d - 2).saturating_mul(d - 2);
        let disc = t1.saturating_add(t2);
        let r = poly_isqrt_u128(disc.max(0) as u128) as i128;
        (r.saturating_add(d - 2)) / (2 * d) + 1
    }

fn poly_enc_i64(s: i64, a: i64, b: i64) -> i64 {
        let d = (s.max(3) - 2) as i128;
        let aa = a.max(1) as i128;
        let bb = b.max(1) as i128;
        let k = aa + (bb + d - 2) / d;
        (poly_num_i128(s, k) + 1 - bb) as i64
    }

fn poly_tri_dec(n: i64) -> (i64, i64) {
        let nn = n.max(1) as i128;
        let k = ((poly_isqrt_u128((8 * nn - 7) as u128) as i128) - 1) / 2 + 1;
        ((nn - (k - 1) * k / 2) as i64, (k * (k + 1) / 2 + 1 - nn) as i64)
    }

fn poly_cheb_enc_i64(a: i64, b: i64) -> i64 {
        let aa = a.max(1) as i128;
        let bb = b.max(1) as i128;
        let k = aa.max(bb);
        if aa < k { ((k - 1) * (k - 1) + aa) as i64 } else { (k * k + 1 - bb) as i64 }
    }

fn poly_cheb_dec(n: i64) -> (i64, i64) {
        let nn = n.max(1) as i128;
        let k = (poly_isqrt_u128((nn - 1) as u128) as i128) + 1;
        let r = nn - (k - 1) * (k - 1);
        if r <= k { (r as i64, k as i64) } else { (k as i64, (2 * k - r) as i64) }
    }

fn poly_hex_dec(n: i64) -> (i64, i64) {
        if n <= 1 { return (0, 0); }
        let nn = n as i128;
        let rad = ((poly_isqrt_u128((12 * nn - 15) as u128) as i128) + 3) / 6;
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

fn poly_dia_dec(n: i64) -> (i64, i64) {
        if n <= 1 { return (0, 0); }
        let nn = n as i128;
        let rad = ((poly_isqrt_u128((8 * nn - 12) as u128) as i128) + 2) / 4;
        let t = nn - (2 + 2 * rad * (rad - 1));
        let (side, u) = (t / rad, t % rad);
        match side {
            0 => ((rad - u) as i64, u as i64),
            1 => ((-u) as i64, (rad - u) as i64),
            2 => ((-rad + u) as i64, (-u) as i64),
            _ => (u as i64, (-rad + u) as i64),
        }
    }

    #[inline(never)]
fn eval_poly_builtin<H: VmBuiltinHost>(
    host: &mut H,
        name: &str,
        args: &[Expr],
        env: &mut HashMap<String, RuntimeVar>,
    ) -> Result<Value, String> {
        let mut vals = Vec::with_capacity(args.len());
        for a in args {
            vals.push(host.eval_arg(a, env)?);
        }
        let iv = |idx: usize| vals.get(idx).map(|v| v.as_i64()).unwrap_or(0);
        match name {
            "poly_num" => Ok(Value::Int(poly_num_i128(iv(0), iv(1) as i128) as i64)),
            "poly_shell" => Ok(Value::Int(poly_shell_i128(iv(0), iv(1)) as i64)),
            "poly_enc" => Ok(Value::Int(poly_enc_i64(iv(0), iv(1), iv(2)))),
            "poly_dec_a" => {
                let s = iv(0);
                let nn = iv(1).max(1) as i128;
                let d = (s.max(3) - 2) as i128;
                let k = poly_shell_i128(s, iv(1));
                let r = nn - poly_num_i128(s, k - 1);
                Ok(Value::Int(((r - 1) / d + 1) as i64))
            }
            "poly_dec_b" => {
                let s = iv(0);
                let nn = iv(1).max(1) as i128;
                let k = poly_shell_i128(s, iv(1));
                Ok(Value::Int((poly_num_i128(s, k) + 1 - nn) as i64))
            }
            "poly_tri_enc" => {
                let (aa, bb) = (iv(0).max(1) as i128, iv(1).max(1) as i128);
                let k = aa + bb - 1;
                Ok(Value::Int((k * (k + 1) / 2 + 1 - bb) as i64))
            }
            "poly_tri_dec_a" => Ok(Value::Int(poly_tri_dec(iv(0)).0)),
            "poly_tri_dec_b" => Ok(Value::Int(poly_tri_dec(iv(0)).1)),
            "poly_sq_enc" => {
                let (aa, bb) = (iv(0).max(1) as i128, iv(1).max(1) as i128);
                let k = aa + (bb >> 1);
                Ok(Value::Int((k * k + 1 - bb) as i64))
            }
            "poly_sq_dec_a" => {
                let nn = iv(0).max(1) as i128;
                let k = (poly_isqrt_u128((nn - 1) as u128) as i128) + 1;
                Ok(Value::Int((((nn - (k - 1) * (k - 1)) + 1) >> 1) as i64))
            }
            "poly_sq_dec_b" => {
                let nn = iv(0).max(1) as i128;
                let k = (poly_isqrt_u128((nn - 1) as u128) as i128) + 1;
                Ok(Value::Int((k * k + 1 - nn) as i64))
            }
            "poly_cheb_enc" => Ok(Value::Int(poly_cheb_enc_i64(iv(0), iv(1)))),
            "poly_cheb_dec_a" => Ok(Value::Int(poly_cheb_dec(iv(0)).0)),
            "poly_cheb_dec_b" => Ok(Value::Int(poly_cheb_dec(iv(0)).1)),
            "poly4_cheb_enc16" => Ok(Value::Int(crate::poly_swar::poly4_cheb_enc16(iv(0) as u64) as i64)),
            "poly4_cheb_dec16" => Ok(Value::Int(crate::poly_swar::poly4_cheb_dec16(iv(0) as u64) as i64)),
            "poly4_snake_enc16" => Ok(Value::Int(crate::poly_swar::poly4_snake_enc16(iv(0) as u64) as i64)),
            "poly4_snake_dec16" => Ok(Value::Int(crate::poly_swar::poly4_snake_dec16(iv(0) as u64) as i64)),
            "poly4_split_a16" => Ok(Value::Int(crate::poly_swar::poly4_split_a16(iv(0) as u64) as i64)),
            "poly4_split_b16" => Ok(Value::Int(crate::poly_swar::poly4_split_b16(iv(0) as u64) as i64)),
            "poly4_fuse16" => Ok(Value::Int(crate::poly_swar::poly4_fuse16(iv(0) as u32, iv(1) as u32) as i64)),
            "poly4_conflict_mask16" => Ok(Value::Int(crate::poly_swar::poly4_conflict_mask16(iv(0) as u64) as i64)),
            "poly2_cheb_enc32" => Ok(Value::Int(crate::poly_swar::poly2_cheb_enc32(iv(0) as u64) as i64)),
            "poly2_cheb_dec32" => Ok(Value::Int(crate::poly_swar::poly2_cheb_dec32(iv(0) as u64) as i64)),
            "poly8_snake_enc8" => Ok(Value::Int(crate::poly_swar::poly8_snake_enc8(iv(0) as u64) as i64)),
            "poly8_snake_dec8" => Ok(Value::Int(crate::poly_swar::poly8_snake_dec8(iv(0) as u64) as i64)),
            "poly_hex_enc" => {
                let (qq, rr) = (iv(0) as i128, iv(1) as i128);
                let rad = qq.abs().max(rr.abs()).max((qq + rr).abs());
                if rad == 0 { return Ok(Value::Int(1)); }
                let base = 2 + 3 * rad * (rad - 1);
                let (side, u) = if rr >= 0 && qq > 0 && qq + rr == rad {
                    (0, rr)
                } else if rr == rad && qq <= 0 && -qq < rad {
                    (1, -qq)
                } else if qq == -rad && rr > 0 {
                    (2, rad - rr)
                } else if rr <= 0 && qq < 0 && qq + rr == -rad {
                    (3, -rr)
                } else if rr == -rad && qq >= 0 && qq < rad {
                    (4, qq)
                } else {
                    (5, rad + rr)
                };
                Ok(Value::Int((base + side * rad + u) as i64))
            }
            "poly_hex_dec_q" => Ok(Value::Int(poly_hex_dec(iv(0)).0)),
            "poly_hex_dec_r" => Ok(Value::Int(poly_hex_dec(iv(0)).1)),
            "poly_dia_enc" => {
                let (xx, yy) = (iv(0) as i128, iv(1) as i128);
                let rad = xx.abs() + yy.abs();
                if rad == 0 { return Ok(Value::Int(1)); }
                let base = 2 + 2 * rad * (rad - 1);
                let (side, u) = if xx > 0 && yy >= 0 {
                    (0, yy)
                } else if xx <= 0 && yy > 0 {
                    (1, -xx)
                } else if xx < 0 && yy <= 0 {
                    (2, -yy)
                } else {
                    (3, xx)
                };
                Ok(Value::Int((base + side * rad + u) as i64))
            }
            "poly_dia_dec_x" => Ok(Value::Int(poly_dia_dec(iv(0)).0)),
            "poly_dia_dec_y" => Ok(Value::Int(poly_dia_dec(iv(0)).1)),
            "poly_tet_enc" => {
                let (aa, bb, cc) = (iv(0).max(1) as i128, iv(1).max(1) as i128, iv(2).max(1) as i128);
                let k = aa + bb + cc - 2;
                let te_prev = if k <= 1 { 0 } else { (k - 1) * k * (k + 1) / 6 };
                let tri = poly_enc_i64(3, aa as i64, bb as i64) as i128;
                Ok(Value::Int((te_prev + tri) as i64))
            }
            "poly_tet_dec" => {
                let nn = iv(0).max(1) as i128;
                let tet = |kk: i128| -> i128 { if kk <= 0 { 0 } else { kk * (kk + 1) * (kk + 2) / 6 } };
                let mut k = (poly_icbrt_u128((6 * nn) as u128) as i128).max(1);
                while tet(k) < nn { k += 1; }
                while k > 1 && tet(k - 1) >= nn { k -= 1; }
                let (a, b) = poly_tri_dec((nn - tet(k - 1)) as i64);
                Ok(Value::Int(match iv(1) { 0 => a, 1 => b, _ => (k as i64) + 2 - a - b }))
            }
            "poly_pyr_enc" => {
                let (aa, bb, cc) = (iv(0).max(1) as i128, iv(1).max(1) as i128, iv(2).max(1) as i128);
                let k = aa.max(bb) + cc - 1;
                let py_prev = if k <= 1 { 0 } else { (k - 1) * k * (2 * k - 1) / 6 };
                let ch = poly_cheb_enc_i64(aa as i64, bb as i64) as i128;
                Ok(Value::Int((py_prev + ch) as i64))
            }
            "poly_pyr_dec" => {
                let nn = iv(0).max(1) as i128;
                let pyr = |kk: i128| -> i128 { if kk <= 0 { 0 } else { kk * (kk + 1) * (2 * kk + 1) / 6 } };
                let mut k = (poly_icbrt_u128((3 * nn) as u128) as i128).max(1);
                while pyr(k) < nn { k += 1; }
                while k > 1 && pyr(k - 1) >= nn { k -= 1; }
                let (a, b) = poly_cheb_dec((nn - pyr(k - 1)) as i64);
                Ok(Value::Int(match iv(1) { 0 => a, 1 => b, _ => (k as i64) + 1 - a.max(b) }))
            }
            "poly_cube_enc" => {
                let (aa, bb, cc) = (iv(0).max(1) as i128, iv(1).max(1) as i128, iv(2).max(1) as i128);
                let m = aa.max(bb).max(cc);
                let base = (m - 1) * (m - 1) * (m - 1);
                let out = if cc == m {
                    base + (aa - 1) * m + bb
                } else if bb == m {
                    base + m * m + (aa - 1) * (m - 1) + cc
                } else {
                    base + m * m + m * (m - 1) + (bb - 1) * (m - 1) + cc
                };
                Ok(Value::Int(out as i64))
            }
            "poly_cube_dec" => {
                let nn = iv(0).max(1) as i128;
                let k = (poly_icbrt_u128((nn - 1) as u128) as i128) + 1;
                let mut r = nn - 1 - (k - 1) * (k - 1) * (k - 1);
                let (a, b, c) = if r < k * k {
                    (r / k + 1, r % k + 1, k)
                } else {
                    r -= k * k;
                    if r < k * (k - 1) {
                        (r / (k - 1) + 1, k, r % (k - 1) + 1)
                    } else {
                        r -= k * (k - 1);
                        (k, r / (k - 1) + 1, r % (k - 1) + 1)
                    }
                };
                Ok(Value::Int(match iv(1) { 0 => a as i64, 1 => b as i64, _ => c as i64 }))
            }
            "poly_proc_f01" => {
                let s = iv(0);
                let zz = |v: i64| -> i64 { (v << 1) ^ (v >> 63) };
                let n = poly_enc_i64(s, zz(iv(1)) + 1, zz(iv(2)) + 1) as u64;
                let mut z = n.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (s as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                Ok(Value::Float(((z >> 11) as f64) * (1.0 / 9007199254740992.0)))
            }
            "poly_call_enc" => {
                let d = (host.call_ctx() & 0xFF) as i64;
                let s = 3 + (d % 14);
                let zz = |v: i64| -> i64 { (v << 1) ^ (v >> 63) };
                Ok(Value::Int(poly_enc_i64(s, zz(iv(0)) + 1, zz(iv(1)) + 1)))
            }
            _ => Err(format!("Unknown poly builtin '{}'", name)),
        }
    }

fn altbt_digits_lsb(mode: i64, n: i64) -> Vec<u8> {
        let m = mode.clamp(0, 3);
        let mut v = n.max(0) as u64;
        let mut out = Vec::new();
        if m < 2 {
            if v == 0 {
                out.push(0);
                return out;
            }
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

fn altbt_level_info(mode: i64, node: i64) -> Option<(i128, i128, i128, i128, i128)> {
        if node < 0 { return None; }
        let n = node as i128;
        let m = (mode & 1) as i128;
        let mut prev_start = 0i128;
        let mut prev_r = 2i128;
        let mut start = 0i128;
        let mut count = 1i128;
        let mut d = 0i128;
        loop {
            let r = if ((m + d) & 1) == 0 { 2i128 } else { 3i128 };
            if n < start + count {
                return Some((start, count, r, prev_start, prev_r));
            }
            prev_start = start;
            prev_r = r;
            start += count;
            count = match count.checked_mul(r) {
                Some(v) if start <= (i64::MAX as i128) => v,
                _ => return None,
            };
            d += 1;
        }
    }

fn eval_altbt_builtin<H: VmBuiltinHost>(host: &mut H, name: &str, args: &[Expr], env: &mut HashMap<String, RuntimeVar>) -> Result<Value, String> {
        let mut vals = Vec::with_capacity(args.len());
        for a in args {
            vals.push(host.eval_arg(a, env)?);
        }
        let iv = |i: usize| -> i64 { vals.get(i).map(|v| v.as_i64()).unwrap_or(0) };
        const M0: u64 = 0x1249_2492_4924_9249;
        const M1: u64 = 0x2492_4924_9249_2492;
        const M2: u64 = 0x4924_9249_2492_4924;
        const M01: u64 = 0x36DB_6DB6_DB6D_B6DB;
        const M12: u64 = 0x6DB6_DB6D_B6DB_6DB6;
        const ALL63: u64 = 0x7FFF_FFFF_FFFF_FFFF;
        let swar_add = |a: i64, b: i64| -> i64 {
            let au = (a as u64) & ALL63;
            let bu = (b as u64) & ALL63;
            let lo = (au & M01).wrapping_add(bu & M01);
            let hi_xor = (au ^ bu) & M2;
            let hi_both = (au & bu) & M2;
            let c_lo_hi = lo & hi_xor;
            let raw3 = lo ^ hi_xor;
            let ov8 = (hi_both | c_lo_hi) >> 2;
            let ov6 = ((raw3 >> 2) & (raw3 >> 1)) & M0 & !ov8;
            let res = raw3.wrapping_add(ov8 << 1) ^ ov6.wrapping_mul(6);
            (res & ALL63) as i64
        };
        let compact1by1 = |mut x: u64| -> u64 {
            x &= 0x5555_5555_5555_5555;
            x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
            x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
            x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
            x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
            (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF
        };
        let compact1by2 = |mut x: u64| -> u64 {
            x &= 0x1249_2492_4924_9249;
            x = (x | (x >> 2)) & 0x10C3_0C30_C30C_30C3;
            x = (x | (x >> 4)) & 0x100F_00F0_0F00_F00F;
            x = (x | (x >> 8)) & 0x001F_0000_FF00_00FF;
            x = (x | (x >> 16)) & 0x001F_0000_0000_FFFF;
            (x | (x >> 32)) & 0x1F_FFFF
        };

        match name {
            "altbt_radix" => {
                let m = iv(0).clamp(0, 3);
                let p = iv(1).max(0);
                Ok(Value::Int(if ((m + p) & 1) == 0 { 2 } else { 3 }))
            }
            "altbt_len" => Ok(Value::Int(altbt_digits_lsb(iv(0), iv(1)).len() as i64)),
            "altbt_str" => {
                let ds = altbt_digits_lsb(iv(0), iv(1));
                let mut s = String::with_capacity(ds.len());
                for &d in ds.iter().rev() { s.push((b'0' + d) as char); }
                Ok(Value::Str(s))
            }
            "altbt_digit" => {
                let pos = iv(2);
                if pos < 0 { return Ok(Value::Int(0)); }
                let ds = altbt_digits_lsb(iv(0), iv(1));
                Ok(Value::Int(ds.get(pos as usize).copied().unwrap_or(0) as i64))
            }
            "altbt_pack" => {
                let m = iv(0).clamp(0, 3);
                let ds = altbt_digits_lsb(m, iv(1));
                let is_bij = m >= 2;
                let max_lanes = if is_bij { 19usize } else { 21usize };
                let is_tb = (m & 1) == 1;
                let len = ds.len().min(max_lanes * 2);
                let mut packed = 0u64;
                let mut k = 0usize;
                while k * 2 < len && k < max_lanes {
                    let d0 = (ds[k * 2] as u64).saturating_sub(if is_bij { 1 } else { 0 });
                    let d1 = if k * 2 + 1 < len {
                        (ds[k * 2 + 1] as u64).saturating_sub(if is_bij { 1 } else { 0 })
                    } else { 0 };
                    let lane = if is_tb { (d0 & 3) | ((d1 & 1) << 2) } else { (d0 & 1) | ((d1 & 3) << 1) };
                    packed |= lane << (k * 3);
                    k += 1;
                }
                if is_bij { packed |= ((len as u64) & 0x3F) << 57; }
                Ok(Value::Int(packed as i64))
            }
            "altbt_unpack" => {
                let m = iv(0).clamp(0, 3);
                let pu = iv(1) as u64;
                let is_bij = m >= 2;
                let is_tb = (m & 1) == 1;
                if !is_bij {
                    let mut acc = 0u64;
                    for k in (0..21).rev() {
                        let lane = (pu >> (k * 3)) & 7;
                        let val = if is_tb { (lane & 3).min(2) + 3 * ((lane >> 2) & 1) } else { (lane & 1) + 2 * (((lane >> 1) & 3).min(2)) };
                        acc = acc.wrapping_mul(6).wrapping_add(val);
                    }
                    Ok(Value::Int(acc as i64))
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
                    Ok(Value::Int(acc as i64))
                }
            }
            "altbt_swar_add" => Ok(Value::Int(swar_add(iv(0), iv(1)))),
            "altbt_swar_sub" => {
                let bu = (iv(1) as u64) & ALL63;
                let nz = (bu | (bu >> 1) | (bu >> 2)) & M0;
                let neg_b = nz.wrapping_mul(6).wrapping_sub(bu);
                Ok(Value::Int(swar_add(iv(0), neg_b as i64)))
            }
            "altbt_swar_xor" => {
                let (au, bu) = ((iv(0) as u64) & ALL63, (iv(1) as u64) & ALL63);
                let rb = (au ^ bu) & M0;
                let (a0, a1) = ((au & M1) >> 1, (au & M2) >> 2);
                let (b0, b1) = ((bu & M1) >> 1, (bu & M2) >> 2);
                let (az, bz) = (!(a0 | a1) & M0, !(b0 | b1) & M0);
                let r0 = (az & b0) | (a0 & bz) | (a1 & b1);
                let r1 = (az & b1) | (a1 & bz) | (a0 & b0);
                Ok(Value::Int((rb | (r0 << 1) | (r1 << 2)) as i64))
            }
            "altbt_swar_rot_trit" => {
                let xu = (iv(0) as u64) & ALL63;
                let (t0, t1) = ((xu & M1) >> 1, (xu & M2) >> 2);
                let (nt0, nt1) = if iv(1) >= 0 { (!(t0 | t1) & M0, t0) } else { (t1, !(t0 | t1) & M0) };
                Ok(Value::Int(((xu & M0) | (nt0 << 1) | (nt1 << 2)) as i64))
            }
            "altbt_swar_flip_bit" => Ok(Value::Int((((iv(0) as u64) ^ M0) & ALL63) as i64)),
            "altbt_swar_swap" => {
                let xu = (iv(0) as u64) & ALL63;
                let out = if iv(1) != 0 {
                    (((xu & M0) << 2) | ((xu & M12) >> 1)) & ALL63
                } else {
                    (((xu & M2) >> 2) | ((xu & M01) << 1)) & ALL63
                };
                Ok(Value::Int(out as i64))
            }
            "altbt_swar_bits_pext" => {
                let xu = (iv(0) as u64) & ALL63;
                Ok(Value::Int(compact1by2(if iv(1) != 0 { xu >> 2 } else { xu }) as i64))
            }
            "altbt_swar_trits_eq" => {
                let d = ((iv(0) as u64) ^ (iv(1) as u64)) & M12;
                let eq = (!((d >> 1) | (d >> 2))) & M0;
                Ok(Value::Int(compact1by2(eq) as i64))
            }
            "altbt_bij_child" => {
                let (mode, node, digit) = (iv(0), iv(1), iv(2));
                if digit < 1 { return Ok(Value::Int(-1)); }
                let Some((start, count, r, _, _)) = altbt_level_info(mode, node) else { return Ok(Value::Int(-1)); };
                if (digit as i128) > r { return Ok(Value::Int(-1)); }
                let res = (start + count) + ((node as i128) - start) * r + ((digit as i128) - 1);
                Ok(Value::Int(if res > (i64::MAX as i128) { -1 } else { res as i64 }))
            }
            "altbt_bij_parent" => {
                let (mode, node) = (iv(0), iv(1));
                if node <= 0 { return Ok(Value::Int(-1)); }
                let Some((start, _, _, prev_start, prev_r)) = altbt_level_info(mode, node) else { return Ok(Value::Int(-1)); };
                Ok(Value::Int((prev_start + ((node as i128) - start) / prev_r) as i64))
            }
            "altbt_bij_dual_step" => {
                let (mode, n) = (iv(0), iv(1));
                if n <= 0 { return Ok(Value::Int(-1)); }
                let r = if (mode & 1) == 0 { 2 } else { 3 };
                Ok(Value::Int((n - 1) / r))
            }
            "altbt_btb64_subtree" => {
                let node = iv(0);
                let m = match node {
                    0 => u64::MAX,
                    1..=3 => { let j = (node - 1) as u32; (1u64 << node) | (0b11u64 << (4 + 2 * j)) | (0x3Fu64 << (10 + 6 * j)) | (0xFFFu64 << (28 + 12 * j)) }
                    4..=9 => { let j = (node - 4) as u32; (1u64 << node) | (0b111u64 << (10 + 3 * j)) | (0x3Fu64 << (28 + 6 * j)) }
                    10..=27 => { let j = (node - 10) as u32; (1u64 << node) | (0b11u64 << (28 + 2 * j)) }
                    28..=63 => 1u64 << node,
                    _ => 0u64,
                };
                Ok(Value::Int(m as i64))
            }
            "altbt_btb64_propagate" => {
                let l4 = (iv(0) as u64) & 0x0000_000F_FFFF_FFFFu64;
                let d3 = compact1by1((l4 | (l4 >> 1)) & 0x0000_0005_5555_5555u64);
                let d2 = compact1by2((d3 | (d3 >> 1) | (d3 >> 2)) & 0x0000_0000_0000_9249u64);
                let d1 = compact1by1((d2 | (d2 >> 1)) & 0x15u64);
                let d0 = if d1 != 0 { 1u64 } else { 0u64 };
                Ok(Value::Int((d0 | (d1 << 1) | (d2 << 4) | (d3 << 10) | (l4 << 28)) as i64))
            }
            "altbt_call_step" => {
                let d = (host.call_ctx() & 0xFF) as i64;
                let ds = altbt_digits_lsb(iv(0), iv(1));
                Ok(Value::Int(ds.get(d.max(0) as usize).copied().unwrap_or(0) as i64))
            }
            "altbt_swar_gt_mask" => Ok(Value::Int(crate::altbt_swar::swar_gt_mask(iv(0) as u64, iv(1) as u64) as i64)),
            "altbt_swar_min" => Ok(Value::Int(crate::altbt_swar::swar_min(iv(0) as u64, iv(1) as u64) as i64)),
            "altbt_swar_max" => Ok(Value::Int(crate::altbt_swar::swar_max(iv(0) as u64, iv(1) as u64) as i64)),
            "altbt_swar_gray_enc" => Ok(Value::Int(crate::altbt_swar::swar_gray_enc(iv(0) as u64) as i64)),
            "altbt_swar_gray_dec" => Ok(Value::Int(crate::altbt_swar::swar_gray_dec(iv(0) as u64) as i64)),
            "altbt_gray_enc" => Ok(Value::Int(crate::altbt_swar::gray_enc(iv(0), iv(1)))),
            "altbt_gray_dec" => Ok(Value::Int(crate::altbt_swar::gray_dec(iv(0), iv(1)))),
            "altbt_morton23_enc" => Ok(Value::Int(crate::altbt_swar::morton23_enc(iv(0) as u32, iv(1) as u32, iv(2).rem_euclid(3) as u8) as i64)),
            "altbt_morton23_dec" => {
                let (x, y, t) = crate::altbt_swar::morton23_dec(iv(0) as u64);
                Ok(Value::Int(match iv(1) { 0 => x as i64, 1 => y as i64, _ => t as i64 }))
            }
            "altbt_bij_depth" => Ok(Value::Int(crate::altbt_swar::bij_depth_fast(iv(0), iv(1)))),
            "altbt_bal32_pack" => Ok(Value::Int(crate::altbt_swar::bal32_pack(iv(0), iv(1)))),
            "altbt_bal32_not" => Ok(Value::Int(crate::altbt_swar::bal32_not(iv(0)))),
            "altbt_bal32_and" => Ok(Value::Int(crate::altbt_swar::bal32_and(iv(0), iv(1)))),
            "altbt_bal32_or" => Ok(Value::Int(crate::altbt_swar::bal32_or(iv(0), iv(1)))),
            "altbt_bal32_mul" => Ok(Value::Int(crate::altbt_swar::bal32_mul(iv(0), iv(1)))),
            "altbt_bal32_dot" => Ok(Value::Int(crate::altbt_swar::bal32_dot(iv(0), iv(1)))),
            "altbt_bal32_add_sum" => Ok(Value::Int(crate::altbt_swar::bal32_add_sum(iv(0), iv(1)))),
            "altbt_bal32_add_carry" => Ok(Value::Int(crate::altbt_swar::bal32_add_carry(iv(0), iv(1)))),
            _ => Err(format!("Unknown altbt builtin '{}'", name)),
        }
    }

fn eval_core_str_fs_builtin<H: VmBuiltinHost>(
    host: &mut H,
    name: &str,
    args: &[Expr],
    env: &mut HashMap<String, RuntimeVar>,
) -> Result<Value, String> {
    match name {
                    "print" => {
                        let mut parts = Vec::new();
                        for a in args {
                            parts.push(host.eval_arg(a, env)?.to_string());
                        }
                        host.push_stdout(parts.join(" "));
                        Ok(Value::Void)
                    }
                    "len" => {
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::List(l) => Ok(Value::Int(l.data.len() as i64)),
                            Value::Str(s) => Ok(Value::Int(s.len() as i64)),
                            Value::Vec4(_) => Ok(Value::Int(4)),
                            Value::Mat(m) => Ok(Value::Int((m.rows * m.cols) as i64)),
                            _ => Ok(Value::Int(0)),
                        };
                    }
                    "min" | "max" => {
                        if args.len() == 2 {
                            let a = host.eval_arg(req_arg(args, 0, name)?, env)?;
                            let b = host.eval_arg(req_arg(args, 1, name)?, env)?;
                            let is_min = name == "min";
                            let pick = |x: f64, y: f64| if is_min { x.min(y) } else { x.max(y) };
                            return match (a, b) {
                                (Value::Vec2(u), Value::Vec2(v)) => Ok(Value::Vec2([pick(u[0], v[0]), pick(u[1], v[1])])),
                                (Value::Vec2(u), s) => { let sv = s.as_f64(); Ok(Value::Vec2([pick(u[0], sv), pick(u[1], sv)])) }
                                (Value::Vec3(u), Value::Vec3(v)) => Ok(Value::Vec3([pick(u[0], v[0]), pick(u[1], v[1]), pick(u[2], v[2])])),
                                (Value::Vec3(u), s) => { let sv = s.as_f64(); Ok(Value::Vec3([pick(u[0], sv), pick(u[1], sv), pick(u[2], sv)])) }
                                (Value::Vec4(u), Value::Vec4(v)) => Ok(Value::Vec4([pick(u[0], v[0]), pick(u[1], v[1]), pick(u[2], v[2]), pick(u[3], v[3])])),
                                (Value::Vec4(u), s) => { let sv = s.as_f64(); Ok(Value::Vec4([pick(u[0], sv), pick(u[1], sv), pick(u[2], sv), pick(u[3], sv)])) }
                                (x, y) => Ok(Value::Float(pick(x.as_f64(), y.as_f64()))),
                            };
                        }
                        let mut m = if name == "min" { f64::INFINITY } else { f64::NEG_INFINITY };
                        for a in args {
                            let v = host.eval_arg(a, env)?.as_f64();
                            m = if name == "min" { m.min(v) } else { m.max(v) };
                        }
                        Ok(Value::Float(m))
                    }
                    "abs" => {
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Vec2([v[0].abs(), v[1].abs()])),
                            Value::Vec3(v) => Ok(Value::Vec3([v[0].abs(), v[1].abs(), v[2].abs()])),
                            Value::Vec4(v) => Ok(Value::Vec4([v[0].abs(), v[1].abs(), v[2].abs(), v[3].abs()])),
                            x => Ok(Value::Float(x.as_f64().abs())),
                        };
                    }
                    "int" => Ok(Value::Int(host.eval_arg(req_arg(args, 0, name)?, env)?.as_i64())),
                    "float" => Ok(Value::Float(host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64())),
                    "str" => Ok(Value::Str(host.eval_arg(req_arg(args, 0, name)?, env)?.to_string())),
                    "clock_ms" => Ok(Value::Float(host.elapsed_ms())),
                    "args_len" => Ok(Value::Int(std::env::args().count() as i64)),
                    "arg_at" => {
                        let i = host.eval_arg(req_arg(args, 0, name)?, env)?.as_i64();
                        let s = if i >= 0 { std::env::args().nth(i as usize).unwrap_or_default() } else { String::new() };
                        Ok(Value::Str(s))
                    }
                    "pid" => Ok(Value::Int(std::process::id() as i64)),
                    "read_file" => {
                        let p = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        Ok(Value::Str(std::fs::read_to_string(&p).unwrap_or_default()))
                    }
                    "write_file" => {
                        let p = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let c = host.eval_arg(req_arg(args, 1, name)?, env)?.to_string();
                        if let Some(par) = std::path::Path::new(&p).parent() {
                            if !par.as_os_str().is_empty() { let _ = std::fs::create_dir_all(par); }
                        }
                        Ok(Value::Int(if std::fs::write(&p, c).is_ok() { 1 } else { 0 }))
                    }
                    "file_exists" => {
                        let p = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        Ok(Value::Bool(std::path::Path::new(&p).exists()))
                    }
                    "remove_file" => {
                        let p = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        Ok(Value::Int(if std::fs::remove_file(&p).is_ok() { 1 } else { 0 }))
                    }
                    "list_dir" => {
                        let d = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let s = if let Ok(rd) = std::fs::read_dir(&d) {
                            let mut n: Vec<String> = rd.filter_map(|e| e.ok()).filter_map(|e| e.file_name().into_string().ok()).collect();
                            n.sort();
                            n.join("\n")
                        } else { String::new() };
                        Ok(Value::Str(s))
                    }
                    "path_dir" => {
                        let p = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        Ok(Value::Str(std::path::Path::new(&p).parent().and_then(|x| x.to_str()).unwrap_or("").to_string()))
                    }
                    "path_name" => {
                        let p = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        Ok(Value::Str(std::path::Path::new(&p).file_name().and_then(|x| x.to_str()).unwrap_or("").to_string()))
                    }
                    "exe_dir" => {
                        let s = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_string_lossy().to_string())).unwrap_or_default();
                        Ok(Value::Str(s))
                    }
                    "temp_dir" => Ok(Value::Str(std::env::temp_dir().to_string_lossy().to_string())),
                    "exec_cmd" => {
                        let prog = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let arg_nl = host.eval_arg(req_arg(args, 1, name)?, env)?.to_string();
                        let mut cmd = std::process::Command::new(&prog);
                        for a in arg_nl.split('\n') { if !a.is_empty() { cmd.arg(a); } }
                        let code = match cmd.status() {
                            Ok(st) => st.code().unwrap_or(0) as i64,
                            Err(_) => -1,
                        };
                        Ok(Value::Int(code))
                    }
                    "exec_capture" => {
                        let prog = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let arg_nl = host.eval_arg(req_arg(args, 1, name)?, env)?.to_string();
                        let mut cmd = std::process::Command::new(&prog);
                        for a in arg_nl.split('\n') { if !a.is_empty() { cmd.arg(a); } }
                        let out_s = match cmd.output() {
                            Ok(o) => String::from_utf8_lossy(&o.stdout).to_string(),
                            Err(e) => format!("ERR_SPAWN: {}", e),
                        };
                        Ok(Value::Str(out_s))
                    }
                    "str_len" => Ok(Value::Int(host.eval_arg(req_arg(args, 0, name)?, env)?.to_string().len() as i64)),
                    "str_byte" => {
                        let s = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let idx = host.eval_arg(req_arg(args, 1, name)?, env)?.as_i64();
                        let b = if idx >= 0 { s.as_bytes().get(idx as usize).copied().map(|v| v as i64).unwrap_or(-1) } else { -1 };
                        Ok(Value::Int(b))
                    }
                    "str_slice" => {
                        let s = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let a = host.eval_arg(req_arg(args, 1, name)?, env)?.as_i64().max(0) as usize;
                        let b = host.eval_arg(req_arg(args, 2, name)?, env)?.as_i64().max(0) as usize;
                        let lo = a.min(s.len()); let hi = b.min(s.len());
                        let out_s = if lo < hi { String::from_utf8_lossy(&s.as_bytes()[lo..hi]).to_string() } else { String::new() };
                        Ok(Value::Str(out_s))
                    }
                    "str_find" => {
                        let h = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let n = host.eval_arg(req_arg(args, 1, name)?, env)?.to_string();
                        let from = host.eval_arg(req_arg(args, 2, name)?, env)?.as_i64().max(0) as usize;
                        let mut start = from.min(h.len());
                        while start < h.len() && !h.is_char_boundary(start) {
                            start += 1;
                        }
                        let res = if n.is_empty() { start as i64 } else { h[start..].find(&n).map(|k| (start + k) as i64).unwrap_or(-1) };
                        Ok(Value::Int(res))
                    }
                    "str_starts_with" => {
                        let s = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let p = host.eval_arg(req_arg(args, 1, name)?, env)?.to_string();
                        Ok(Value::Bool(s.starts_with(&p)))
                    }
                    "str_ends_with" => {
                        let s = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let p = host.eval_arg(req_arg(args, 1, name)?, env)?.to_string();
                        Ok(Value::Bool(s.ends_with(&p)))
                    }
                    "str_contains" => {
                        let s = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let p = host.eval_arg(req_arg(args, 1, name)?, env)?.to_string();
                        Ok(Value::Bool(s.contains(&p)))
                    }
                    "str_replace" => {
                        let s = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let a = host.eval_arg(req_arg(args, 1, name)?, env)?.to_string();
                        let b = host.eval_arg(req_arg(args, 2, name)?, env)?.to_string();
                        Ok(Value::Str(if a.is_empty() { s } else { s.replace(&a, &b) }))
                    }
                    "str_trim" => Ok(Value::Str(host.eval_arg(req_arg(args, 0, name)?, env)?.to_string().trim().to_string())),
                    "str_from_byte" => {
                        let b = host.eval_arg(req_arg(args, 0, name)?, env)?.as_i64().clamp(0, 127) as u8 as char;
                        Ok(Value::Str(b.to_string()))
                    }
                    "str_to_int" => Ok(Value::Int(host.eval_arg(req_arg(args, 0, name)?, env)?.to_string().trim().parse::<i64>().unwrap_or(0))),
                    "str_to_float" => Ok(Value::Float(host.eval_arg(req_arg(args, 0, name)?, env)?.to_string().trim().parse::<f64>().unwrap_or(0.0))),
                    "str_split_count" => {
                        let s = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let sep = host.eval_arg(req_arg(args, 1, name)?, env)?.to_string();
                        let c = if s.is_empty() || sep.is_empty() { if s.is_empty() { 0 } else { 1 } } else { s.split(&sep).count() as i64 };
                        Ok(Value::Int(c))
                    }
                    "str_split_at" => {
                        let s = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let sep = host.eval_arg(req_arg(args, 1, name)?, env)?.to_string();
                        let idx = host.eval_arg(req_arg(args, 2, name)?, env)?.as_i64();
                        let res = if idx >= 0 && !sep.is_empty() { s.split(&sep).nth(idx as usize).unwrap_or("").to_string() } else { String::new() };
                        Ok(Value::Str(res))
                    }
                    "str_escape_json" => {
                        let s = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        Ok(Value::Str(crate::telemetry::escape_json(&s)))
                    }
                    "str_quote" => {
                        let s = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        Ok(Value::Str(format!("{:?}", s)))
                    }
                    n if n.starts_with("win_") => {
                        for a in args { let _ = host.eval_arg(a, env)?; }
                        return Ok(if matches!(n, "win_get_editor" | "win_open_dlg" | "win_save_dlg") {
                            Value::Str(String::new())
                        } else {
                            Value::Int(0)
                        });
                    }
                    n if n.starts_with("game_") => {
                        for a in args { let _ = host.eval_arg(a, env)?; }
                        return Ok(match n {
                            "game_key_down" | "game_key_pressed" | "game_joy_connected" => Value::Bool(false),
                            "game_joy_axis" => Value::Float(0.0),
                            "game_gpu_info" => Value::Str("VM Headless".into()),
                            "game_clipboard_get" | "game_text_input" => Value::Str(String::new()),
                            "game_mouse_click_x" | "game_mouse_click_y" | "game_mouse_x" | "game_mouse_y" => Value::Int(-1),
                            "game_hud_begin" | "game_hud_rect" | "game_hud_line" | "game_hud_circle" | "game_hud_text" | "game_hud_end"
                            | "game_sleep_ms" | "game_destroy" | "game_stop_audio" | "game_clipboard_set" => Value::Void,
                            _ => Value::Int(0),
                        });
                    }
                    "vec2" => {
                        let x = host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64();
                        let y = args.get(1).map(|e| host.eval_arg(e, env)).transpose()?.map(|v| v.as_f64()).unwrap_or(x);
                        Ok(Value::Vec2([x, y]))
                    }
                    "vec3" => {
                        let a0 = host.eval_arg(req_arg(args, 0, name)?, env)?;
                        if let Value::Vec2(p) = a0 {
                            let z = args.get(1).map(|e| host.eval_arg(e, env)).transpose()?.map(|v| v.as_f64()).unwrap_or(0.0);
                            return Ok(Value::Vec3([p[0], p[1], z]));
                        }
                        let x = a0.as_f64();
                        let y = args.get(1).map(|e| host.eval_arg(e, env)).transpose()?.map(|v| v.as_f64()).unwrap_or(x);
                        let z = args.get(2).map(|e| host.eval_arg(e, env)).transpose()?.map(|v| v.as_f64()).unwrap_or(x);
                        Ok(Value::Vec3([x, y, z]))
                    }
                    "vec4" => {
                        let a0 = host.eval_arg(req_arg(args, 0, name)?, env)?;
                        if let Value::Vec3(w) = a0 {
                            let a = args.get(1).map(|e| host.eval_arg(e, env)).transpose()?.map(|v| v.as_f64()).unwrap_or(1.0);
                            return Ok(Value::Vec4([w[0], w[1], w[2], a]));
                        }
                        let x = a0.as_f64();
                        let y = args.get(1).map(|e| host.eval_arg(e, env)).transpose()?.map(|v| v.as_f64()).unwrap_or(x);
                        let z = args.get(2).map(|e| host.eval_arg(e, env)).transpose()?.map(|v| v.as_f64()).unwrap_or(x);
                        let w = args.get(3).map(|e| host.eval_arg(e, env)).transpose()?.map(|v| v.as_f64()).unwrap_or(x);
                        Ok(Value::Vec4([x, y, z, w]))
                    }
                    "bit_and" => {
                        let a = host.eval_arg(req_arg(args, 0, name)?, env)?.as_i64();
                        let b = host.eval_arg(req_arg(args, 1, name)?, env)?.as_i64();
                        Ok(Value::Int(a & b))
                    }
                    "bit_or" => {
                        let a = host.eval_arg(req_arg(args, 0, name)?, env)?.as_i64();
                        let b = host.eval_arg(req_arg(args, 1, name)?, env)?.as_i64();
                        Ok(Value::Int(a | b))
                    }
                    "bit_xor" => {
                        let a = host.eval_arg(req_arg(args, 0, name)?, env)?.as_i64();
                        let b = host.eval_arg(req_arg(args, 1, name)?, env)?.as_i64();
                        Ok(Value::Int(a ^ b))
                    }
                    "bit_shl" => {
                        let a = host.eval_arg(req_arg(args, 0, name)?, env)?.as_i64();
                        let s = host.eval_arg(req_arg(args, 1, name)?, env)?.as_i64();
                        Ok(Value::Int(a.wrapping_shl((s & 63) as u32)))
                    }
                    "bit_shr" => {
                        let a = host.eval_arg(req_arg(args, 0, name)?, env)?.as_i64();
                        let s = host.eval_arg(req_arg(args, 1, name)?, env)?.as_i64();
                        Ok(Value::Int(a.wrapping_shr((s & 63) as u32)))
                    }
                    "call_depth" | "call_ctx" | "call_set_stride" | "call_set_mode"
                    | "call_shl" | "call_shr" | "call_ror" | "call_mask"
                    | "call_slice" | "call_pack_frame" | "call_bit_hash"
                    | "call_switch_key" | "bit_switch_idx"
                    | "bit_not" | "bit_popcnt" | "bit_clz" | "bit_ctz"
                    | "bit_rol" | "bit_ror" | "bit_rev" | "bit_bswap"
                    | "bit_pdep" | "bit_pext" | "bit_blend"
                    | "bit_field_get" | "bit_field_set"
                    | "bit_gray_enc" | "bit_gray_dec" | "bit_zigzag_enc" | "bit_zigzag_dec"
                    | "bit_morton2_enc" | "bit_morton2_dec_x" | "bit_morton2_dec_y"
                    | "bit_morton3_enc" | "bit_morton3_dec"
                    | "swar_pack4" | "swar_unpack4" | "swar_add4" | "swar_sub4"
                    | "swar_avg4" | "swar_shl4" | "swar_shr4" | "swar_rgba_lerp"
                    | "bit_bayer4" | "bit_hash_f01" | "bit_pack_sdf64" | "bit_unpack_sdf_pos" => {
                        eval_bit_call_builtin(host, name, args, env)
                    }
                    "poly_num" | "poly_shell" | "poly_enc" | "poly_dec_a" | "poly_dec_b"
                    | "poly_tri_enc" | "poly_tri_dec_a" | "poly_tri_dec_b"
                    | "poly_sq_enc" | "poly_sq_dec_a" | "poly_sq_dec_b"
                    | "poly_cheb_enc" | "poly_cheb_dec_a" | "poly_cheb_dec_b"
                    | "poly_hex_enc" | "poly_hex_dec_q" | "poly_hex_dec_r"
                    | "poly_dia_enc" | "poly_dia_dec_x" | "poly_dia_dec_y"
                    | "poly_tet_enc" | "poly_tet_dec" | "poly_pyr_enc" | "poly_pyr_dec"
                    | "poly_cube_enc" | "poly_cube_dec" | "poly_proc_f01" | "poly_call_enc"
                    | "poly4_cheb_enc16" | "poly4_cheb_dec16"
                    | "poly4_snake_enc16" | "poly4_snake_dec16"
                    | "poly4_split_a16" | "poly4_split_b16" | "poly4_fuse16"
                    | "poly4_conflict_mask16"
                    | "poly2_cheb_enc32" | "poly2_cheb_dec32"
                    | "poly8_snake_enc8" | "poly8_snake_dec8" => {
                        eval_poly_builtin(host, name, args, env)
                    }
                    "altbt_radix" | "altbt_len" | "altbt_str" | "altbt_digit"
                    | "altbt_pack" | "altbt_unpack"
                    | "altbt_swar_add" | "altbt_swar_sub" | "altbt_swar_xor"
                    | "altbt_swar_rot_trit" | "altbt_swar_flip_bit" | "altbt_swar_swap"
                    | "altbt_swar_bits_pext" | "altbt_swar_trits_eq"
                    | "altbt_bij_child" | "altbt_bij_parent" | "altbt_bij_dual_step"
                    | "altbt_btb64_subtree" | "altbt_btb64_propagate" | "altbt_call_step"
                    | "altbt_swar_gt_mask" | "altbt_swar_min" | "altbt_swar_max"
                    | "altbt_swar_gray_enc" | "altbt_swar_gray_dec"
                    | "altbt_gray_enc" | "altbt_gray_dec"
                    | "altbt_morton23_enc" | "altbt_morton23_dec" | "altbt_bij_depth"
                    | "altbt_bal32_pack" | "altbt_bal32_not" | "altbt_bal32_and" | "altbt_bal32_or"
                    | "altbt_bal32_mul" | "altbt_bal32_dot" | "altbt_bal32_add_sum" | "altbt_bal32_add_carry" => {
                        eval_altbt_builtin(host, name, args, env)
                    }
        _ => unreachable!(),
    }
}

fn eval_pack_noise_reflect_builtin<H: VmBuiltinHost>(
    host: &mut H,
    name: &str,
    args: &[Expr],
    env: &mut HashMap<String, RuntimeVar>,
) -> Result<Value, String> {
    match name {
                    "pack_q16" => {
                        let a = host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64();
                        let b = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64();
                        let lo = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                        let hi = host.eval_arg(req_arg(args, 3, name)?, env)?.as_f64();
                        let span = (hi - lo).abs().max(1e-12);
                        let qa = (((a - lo) / span).clamp(0.0, 1.0) * 65535.0 + 0.5) as i64;
                        let qb = (((b - lo) / span).clamp(0.0, 1.0) * 65535.0 + 0.5) as i64;
                        Ok(Value::Int((qa & 0xFFFF) | ((qb & 0xFFFF) << 16)))
                    }
                    "unpack_q16_x" => {
                        let p = host.eval_arg(req_arg(args, 0, name)?, env)?.as_i64();
                        let lo = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64();
                        let hi = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                        Ok(Value::Float(lo + ((p & 0xFFFF) as f64 / 65535.0) * (hi - lo)))
                    }
                    "unpack_q16_y" => {
                        let p = host.eval_arg(req_arg(args, 0, name)?, env)?.as_i64();
                        let lo = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64();
                        let hi = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                        Ok(Value::Float(lo + (((p >> 16) & 0xFFFF) as f64 / 65535.0) * (hi - lo)))
                    }
                    "pack_q10" => {
                        let v = match host.eval_arg(req_arg(args, 0, name)?, env)? { Value::Vec3(u) => u, _ => [0.0; 3] };
                        let lo = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64();
                        let hi = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                        let inv = 1.0 / (hi - lo).abs().max(1e-12);
                        let qx = (((v[0] - lo) * inv).clamp(0.0, 1.0) * 1023.0 + 0.5) as i64;
                        let qy = (((v[1] - lo) * inv).clamp(0.0, 1.0) * 1023.0 + 0.5) as i64;
                        let qz = (((v[2] - lo) * inv).clamp(0.0, 1.0) * 1023.0 + 0.5) as i64;
                        Ok(Value::Int((qx & 0x3FF) | ((qy & 0x3FF) << 10) | ((qz & 0x3FF) << 20)))
                    }
                    "unpack_q10" => {
                        let p = host.eval_arg(req_arg(args, 0, name)?, env)?.as_i64();
                        let lo = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64();
                        let hi = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                        let s = (hi - lo) / 1023.0;
                        return Ok(Value::Vec3([
                            lo + ((p & 0x3FF) as f64) * s,
                            lo + (((p >> 10) & 0x3FF) as f64) * s,
                            lo + (((p >> 20) & 0x3FF) as f64) * s,
                        ]));
                    }
                    "oct_encode" => {
                        let n = match host.eval_arg(req_arg(args, 0, name)?, env)? { Value::Vec3(u) => u, _ => [0.0, 0.0, 1.0] };
                        let l1 = (n[0].abs() + n[1].abs() + n[2].abs()).max(1e-12);
                        let (mut px, mut py) = (n[0] / l1, n[1] / l1);
                        if n[2] < 0.0 {
                            let (ox, oy) = (px, py);
                            px = (1.0 - oy.abs()) * (if ox >= 0.0 { 1.0 } else { -1.0 });
                            py = (1.0 - ox.abs()) * (if oy >= 0.0 { 1.0 } else { -1.0 });
                        }
                        Ok(Value::Vec2([px, py]))
                    }
                    "oct_decode" => {
                        let e = match host.eval_arg(req_arg(args, 0, name)?, env)? { Value::Vec2(u) => u, _ => [0.0; 2] };
                        let (mut x, mut y) = (e[0], e[1]);
                        let z = 1.0 - x.abs() - y.abs();
                        if z < 0.0 {
                            let (ox, oy) = (x, y);
                            x = (1.0 - oy.abs()) * (if ox >= 0.0 { 1.0 } else { -1.0 });
                            y = (1.0 - ox.abs()) * (if oy >= 0.0 { 1.0 } else { -1.0 });
                        }
                        let l = (x * x + y * y + z * z).sqrt().max(1e-12);
                        Ok(Value::Vec3([x / l, y / l, z / l]))
                    }
                    "hash1" => {
                        let x = host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64();
                        let s = (x * 127.1).sin() * 43758.5453123;
                        Ok(Value::Float(s - s.floor()))
                    }
                    "noise2" => {
                        let p = match host.eval_arg(req_arg(args, 0, name)?, env)? { Value::Vec2(u) => u, v => [v.as_f64(), 0.0] };
                        let h2 = |ix: f64, iy: f64| -> f64 { let s = (ix * 127.1 + iy * 311.7).sin() * 43758.5453123; s - s.floor() };
                        let (ix, iy) = (p[0].floor(), p[1].floor());
                        let (fx, fy) = (p[0] - ix, p[1] - iy);
                        let (ux, uy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
                        let a = h2(ix, iy); let b = h2(ix + 1.0, iy); let c = h2(ix, iy + 1.0); let d = h2(ix + 1.0, iy + 1.0);
                        let ab = a + (b - a) * ux; let cd = c + (d - c) * ux;
                        Ok(Value::Float(ab + (cd - ab) * uy))
                    }
                    "noise3" => {
                        let p = match host.eval_arg(req_arg(args, 0, name)?, env)? { Value::Vec3(u) => u, _ => [0.0; 3] };
                        let h3 = |ix: f64, iy: f64, iz: f64| -> f64 { let s = (ix * 127.1 + iy * 311.7 + iz * 74.7).sin() * 43758.5453123; s - s.floor() };
                        let (ix, iy, iz) = (p[0].floor(), p[1].floor(), p[2].floor());
                        let (fx, fy, fz) = (p[0] - ix, p[1] - iy, p[2] - iz);
                        let (ux, uy, uz) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy), fz * fz * (3.0 - 2.0 * fz));
                        let x00 = h3(ix,iy,iz) + (h3(ix+1.0,iy,iz)-h3(ix,iy,iz))*ux;
                        let x10 = h3(ix,iy+1.0,iz) + (h3(ix+1.0,iy+1.0,iz)-h3(ix,iy+1.0,iz))*ux;
                        let x01 = h3(ix,iy,iz+1.0) + (h3(ix+1.0,iy,iz+1.0)-h3(ix,iy,iz+1.0))*ux;
                        let x11 = h3(ix,iy+1.0,iz+1.0) + (h3(ix+1.0,iy+1.0,iz+1.0)-h3(ix,iy+1.0,iz+1.0))*ux;
                        let y0 = x00 + (x10 - x00) * uy; let y1 = x01 + (x11 - x01) * uy;
                        Ok(Value::Float(y0 + (y1 - y0) * uz))
                    }
                    "fbm2" => {
                        let mut p = match host.eval_arg(req_arg(args, 0, name)?, env)? { Value::Vec2(u) => u, v => [v.as_f64(), 0.0] };
                        let oct = host.eval_arg(req_arg(args, 1, name)?, env)?.as_i64().clamp(1, 8);
                        let h2 = |ix: f64, iy: f64| -> f64 { let s = (ix * 127.1 + iy * 311.7).sin() * 43758.5453123; s - s.floor() };
                        let (mut sum, mut amp) = (0.0, 0.5);
                        for _ in 0..oct {
                            let (ix, iy) = (p[0].floor(), p[1].floor());
                            let (fx, fy) = (p[0] - ix, p[1] - iy);
                            let (ux, uy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
                            let ab = h2(ix, iy) + (h2(ix + 1.0, iy) - h2(ix, iy)) * ux;
                            let cd = h2(ix, iy + 1.0) + (h2(ix + 1.0, iy + 1.0) - h2(ix, iy + 1.0)) * ux;
                            sum += amp * (ab + (cd - ab) * uy);
                            p = [p[0] * 2.03 + 17.1, p[1] * 2.01 + 31.7];
                            amp *= 0.5;
                        }
                        Ok(Value::Float(sum))
                    }
                    "fbm3" => {
                        let mut p = match host.eval_arg(req_arg(args, 0, name)?, env)? { Value::Vec3(u) => u, _ => [0.0; 3] };
                        let oct = host.eval_arg(req_arg(args, 1, name)?, env)?.as_i64().clamp(1, 8);
                        let h3 = |ix: f64, iy: f64, iz: f64| -> f64 { let s = (ix * 127.1 + iy * 311.7 + iz * 74.7).sin() * 43758.5453123; s - s.floor() };
                        let (mut sum, mut amp) = (0.0, 0.5);
                        for _ in 0..oct {
                            let (ix, iy, iz) = (p[0].floor(), p[1].floor(), p[2].floor());
                            let (fx, fy, fz) = (p[0] - ix, p[1] - iy, p[2] - iz);
                            let (ux, uy, uz) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy), fz * fz * (3.0 - 2.0 * fz));
                            let x00 = h3(ix,iy,iz) + (h3(ix+1.0,iy,iz)-h3(ix,iy,iz))*ux;
                            let x10 = h3(ix,iy+1.0,iz) + (h3(ix+1.0,iy+1.0,iz)-h3(ix,iy+1.0,iz))*ux;
                            let x01 = h3(ix,iy,iz+1.0) + (h3(ix+1.0,iy,iz+1.0)-h3(ix,iy,iz+1.0))*ux;
                            let x11 = h3(ix,iy+1.0,iz+1.0) + (h3(ix+1.0,iy+1.0,iz+1.0)-h3(ix,iy+1.0,iz+1.0))*ux;
                            let y0 = x00 + (x10 - x00) * uy; let y1 = x01 + (x11 - x01) * uy;
                            sum += amp * (y0 + (y1 - y0) * uz);
                            p = [p[0] * 2.03 + 17.1, p[1] * 2.01 + 31.7, p[2] * 2.05 + 11.3];
                            amp *= 0.5;
                        }
                        Ok(Value::Float(sum))
                    }
                    "list_sum" => {
                        if let Value::List(l) = host.eval_arg(req_arg(args, 0, name)?, env)? {
                            return Ok(Value::Float(l.data.iter().map(|x| x.as_f64()).sum()));
                        }
                        Ok(Value::Float(0.0))
                    }
                    "list_dot" => {
                        if let (Value::List(a), Value::List(b)) = (host.eval_arg(req_arg(args, 0, name)?, env)?, host.eval_arg(req_arg(args, 1, name)?, env)?) {
                            let s: f64 = a.data.iter().zip(b.data.iter()).map(|(x, y)| x.as_f64() * y.as_f64()).sum();
                            return Ok(Value::Float(s));
                        }
                        Ok(Value::Float(0.0))
                    }
                    "typeof" => {
                        if let Some(Expr::VarRef { name, .. }) = args.first() {
                            if let Some(rv) = env.get(name) {
                                return Ok(Value::Str(rv.ptype.clone()));
                            }
                        }
                        let v = host.eval_arg(req_arg(args, 0, name)?, env)?;
                        let t = match v {
                            Value::Int(_) => "i64",
                            Value::Float(_) => "f64",
                            Value::Bool(_) => "bool",
                            Value::Str(_) => "str",
                            Value::List(_) => "list",
                            Value::Vec2(_) => "vec2",
                            Value::Vec3(_) => "vec3",
                            Value::Vec4(_) => "vec4",
                            Value::Quat(_) => "quat",
                            Value::Rgba(_) => "rgba",
                            Value::Mat(_) => "mat",
                            Value::Img(_) => "img",
                            Value::Void => "void",
                        };
                        Ok(Value::Str(t.into()))
                    }
                    "sizeof" => {
                        if let Some(Expr::VarRef { name, .. }) = args.first() {
                            if let Some(rv) = env.get(name) {
                                return Ok(Value::Int(rv.mem_bytes as i64));
                            }
                        }
                        let v = host.eval_arg(req_arg(args, 0, name)?, env)?;
                        let sz = match v {
                            Value::Vec2(_) => 16,
                            Value::Vec3(_) | Value::Vec4(_) | Value::Quat(_) | Value::Rgba(_) => 32,
                            Value::Str(_) => 64,
                            Value::List(l) => 16 + l.capacity * 8,
                            Value::Mat(m) => 16 + m.rows * m.cols * 8,
                            Value::Img(g) => 16 + g.width * g.height * 4,
                            _ => 8,
                        };
                        Ok(Value::Int(sz as i64))
                    }
                    "stack_of" => {
                        let res = if let Some(Expr::VarRef { name, .. }) = args.first() {
                            env.get(name)
                                .and_then(|rv| rv.stack_name.clone())
                                .unwrap_or_else(|| "@mem".into())
                        } else {
                            "@mem".into()
                        };
                        Ok(Value::Str(res))
                    }
                    "reflect_stack_info" => {
                        let sn = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let js = if let Some(s) = host.stacks().get(&sn) {
                            let eff = (s.reclaimed_bytes as f64) / (s.peak_bytes.max(1) as f64);
                            format!(
                                "{{\"name\":\"{}\",\"gc\":\"{}\",\"live\":{},\"peak\":{},\"cap\":{},\"reclaimed\":{},\"reclaims\":{},\"efficiency\":{:.2}}}",
                                s.name, s.gc_mode, s.live_bytes, s.peak_bytes, s.cap_bytes, s.reclaimed_bytes, s.reclaim_count, eff
                            )
                        } else {
                            format!("{{\"name\":\"{}\",\"gc\":\"off\",\"live\":0,\"peak\":0,\"cap\":0,\"reclaimed\":0,\"reclaims\":0,\"efficiency\":0.00}}", sn)
                        };
                        Ok(Value::Str(js))
                    }
                    "reflect_stack_live" => {
                        let sn = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        Ok(Value::Int(host.stacks().get(&sn).map(|s| s.live_bytes as i64).unwrap_or(0)))
                    }
                    "reflect_stack_reclaimed" => {
                        let sn = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        Ok(Value::Int(host.stacks().get(&sn).map(|s| s.reclaimed_bytes as i64).unwrap_or(0)))
                    }
                    "reflect_stack_cap" => {
                        let sn = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        Ok(Value::Int(host.stacks().get(&sn).map(|s| s.cap_bytes as i64).unwrap_or(0)))
                    }
                    "reflect_gc_efficiency" => {
                        let sn = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let eff = host.stacks().get(&sn)
                            .map(|s| {
                                if s.peak_bytes + s.reclaimed_bytes == 0 {
                                    0.0
                                } else {
                                    (s.reclaimed_bytes as f64) / (s.peak_bytes.max(1) as f64)
                                }
                            })
                            .unwrap_or(0.0);
                        Ok(Value::Float(eff))
                    }
                    "reflect_gc_sweep" => {
                        let sn = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        let freed = if let Some(s) = host.stacks_mut().get_mut(&sn) {
                            if s.gc_mode == "off" {
                                0
                            } else {
                                s.reclaim_count += 1;
                                if s.gc_mode == "reflect" && s.live_slots > 0 && s.live_bytes > s.cap_bytes {
                                    let slack = s.live_bytes - s.cap_bytes;
                                    s.live_bytes = s.cap_bytes;
                                    s.reclaimed_bytes += slack;
                                    slack as i64
                                } else {
                                    0
                                }
                            }
                        } else {
                            0
                        };
                        Ok(Value::Int(freed))
                    }
                    "reflect_fn_sig" => {
                        let fnm = host.eval_arg(req_arg(args, 0, name)?, env)?.to_string();
                        Ok(Value::Str(host.fn_sigs().get(&fnm).cloned().unwrap_or_default()))
                    }
                    "reflect_fields_count" => {
                        Ok(Value::Int((host.stacks().len() + host.fn_sigs().len()) as i64))
                    }
        _ => unreachable!(),
    }
}

fn eval_scalar_vec_math_builtin<H: VmBuiltinHost>(
    host: &mut H,
    name: &str,
    args: &[Expr],
    env: &mut HashMap<String, RuntimeVar>,
) -> Result<Value, String> {
    match name {
                    "rgba" => {
                        let r = host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64();
                        let g = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64();
                        let b = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                        let a = args.get(3).map(|e| host.eval_arg(e, env)).transpose()?.map(|v| v.as_f64()).unwrap_or(1.0);
                        Ok(Value::Rgba([r, g, b, a]))
                    }
                    "img" => {
                        let w = host.eval_arg(req_arg(args, 0, name)?, env)?.as_i64().max(1) as usize;
                        let h = host.eval_arg(req_arg(args, 1, name)?, env)?.as_i64().max(1) as usize;
                        Ok(Value::Img(Box::new(StackImg::try_new(w, h, crate::vm_types::MAX_STACK_ALLOC_BYTES)?)))
                    }
                    "quat" => {
                        let x = host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64();
                        let y = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64();
                        let z = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                        let w = host.eval_arg(req_arg(args, 3, name)?, env)?.as_f64();
                        Ok(Value::Quat([x, y, z, w]))
                    }
                    "quat_axis_angle" => {
                        let ax = match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec3(v) => v,
                            _ => [0.0, 1.0, 0.0],
                        };
                        let ang = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64() * 0.5;
                        let len = (ax[0]*ax[0] + ax[1]*ax[1] + ax[2]*ax[2]).sqrt().max(1e-12);
                        let s = ang.sin() / len;
                        Ok(Value::Quat([ax[0] * s, ax[1] * s, ax[2] * s, ang.cos()]))
                    }
                    "quat_mul" => {
                        if let (Value::Quat(a), Value::Quat(b)) = (host.eval_arg(req_arg(args, 0, name)?, env)?, host.eval_arg(req_arg(args, 1, name)?, env)?) {
                            return Ok(Value::Quat([
                                a[3]*b[0] + a[0]*b[3] + a[1]*b[2] - a[2]*b[1],
                                a[3]*b[1] - a[0]*b[2] + a[1]*b[3] + a[2]*b[0],
                                a[3]*b[2] + a[0]*b[1] - a[1]*b[0] + a[2]*b[3],
                                a[3]*b[3] - a[0]*b[0] - a[1]*b[1] - a[2]*b[2],
                            ]));
                        }
                        Ok(Value::Quat([0.0, 0.0, 0.0, 1.0]))
                    }
                    "quat_rotate" => {
                        if let (Value::Quat(q), Value::Vec3(v)) = (host.eval_arg(req_arg(args, 0, name)?, env)?, host.eval_arg(req_arg(args, 1, name)?, env)?) {
                            let u = [q[0], q[1], q[2]];
                            let s = q[3];
                            let dot_uv = u[0]*v[0] + u[1]*v[1] + u[2]*v[2];
                            let dot_uu = u[0]*u[0] + u[1]*u[1] + u[2]*u[2];
                            let cx = u[1]*v[2] - u[2]*v[1];
                            let cy = u[2]*v[0] - u[0]*v[2];
                            let cz = u[0]*v[1] - u[1]*v[0];
                            let c1 = 2.0 * dot_uv;
                            let c2 = s*s - dot_uu;
                            let c3 = 2.0 * s;
                            return Ok(Value::Vec3([
                                c1 * u[0] + c2 * v[0] + c3 * cx,
                                c1 * u[1] + c2 * v[1] + c3 * cy,
                                c1 * u[2] + c2 * v[2] + c3 * cz,
                            ]));
                        }
                        Ok(Value::Vec3([0.0; 3]))
                    }
                    "quat_slerp" => {
                        if let (Value::Quat(a), Value::Quat(mut b)) = (host.eval_arg(req_arg(args, 0, name)?, env)?, host.eval_arg(req_arg(args, 1, name)?, env)?) {
                            let t = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                            let mut dot = a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
                            if dot < 0.0 {
                                dot = -dot;
                                b = [-b[0], -b[1], -b[2], -b[3]];
                            }
                            if dot > 0.9995 {
                                let r = [a[0] + t*(b[0]-a[0]), a[1] + t*(b[1]-a[1]), a[2] + t*(b[2]-a[2]), a[3] + t*(b[3]-a[3])];
                                let l = (r[0]*r[0]+r[1]*r[1]+r[2]*r[2]+r[3]*r[3]).sqrt().max(1e-12);
                                return Ok(Value::Quat([r[0]/l, r[1]/l, r[2]/l, r[3]/l]));
                            }
                            let theta0 = dot.clamp(-1.0, 1.0).acos();
                            let theta = theta0 * t;
                            let s0 = (theta0 - theta).sin() / theta0.sin();
                            let s1 = theta.sin() / theta0.sin();
                            return Ok(Value::Quat([s0*a[0]+s1*b[0], s0*a[1]+s1*b[1], s0*a[2]+s1*b[2], s0*a[3]+s1*b[3]]));
                        }
                        Ok(Value::Quat([0.0, 0.0, 0.0, 1.0]))
                    }
                    "fma" => {
                        let a = host.eval_arg(req_arg(args, 0, name)?, env)?;
                        let b = host.eval_arg(req_arg(args, 1, name)?, env)?;
                        let c = host.eval_arg(req_arg(args, 2, name)?, env)?;
                        return match (a, b, c) {
                            (Value::Vec3(va), Value::Vec3(vb), Value::Vec3(vc)) => Ok(Value::Vec3([va[0].mul_add(vb[0], vc[0]), va[1].mul_add(vb[1], vc[1]), va[2].mul_add(vb[2], vc[2])])),
                            (Value::Vec2(va), Value::Vec2(vb), Value::Vec2(vc)) => Ok(Value::Vec2([va[0].mul_add(vb[0], vc[0]), va[1].mul_add(vb[1], vc[1])])),
                            (Value::Vec4(va), Value::Vec4(vb), Value::Vec4(vc)) => Ok(Value::Vec4([va[0].mul_add(vb[0], vc[0]), va[1].mul_add(vb[1], vc[1]), va[2].mul_add(vb[2], vc[2]), va[3].mul_add(vb[3], vc[3])])),
                            (va, vb, vc) => Ok(Value::Float(va.as_f64().mul_add(vb.as_f64(), vc.as_f64()))),
                        };
                    }
                    "select" => {
                        let cond = host.eval_arg(req_arg(args, 0, name)?, env)?.as_bool();
                        Ok(if cond { host.eval_arg(req_arg(args, 1, name)?, env)? } else { host.eval_arg(req_arg(args, 2, name)?, env)? })
                    }
                    "clamp" => {
                        let x = host.eval_arg(req_arg(args, 0, name)?, env)?;
                        let lo = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64();
                        let hi = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                        let (l, h) = if lo <= hi { (lo, hi) } else if hi < lo { (hi, lo) } else { (f64::NEG_INFINITY, f64::INFINITY) };
                        let cl = |v: f64| v.max(l).min(h);
                        return match x {
                            Value::Vec3(v) => Ok(Value::Vec3([cl(v[0]), cl(v[1]), cl(v[2])])),
                            Value::Vec2(v) => Ok(Value::Vec2([cl(v[0]), cl(v[1])])),
                            Value::Rgba(v) => Ok(Value::Rgba([cl(v[0]), cl(v[1]), cl(v[2]), cl(v[3])])),
                            other => Ok(Value::Float(cl(other.as_f64()))),
                        };
                    }
                    "saturate" => {
                        let x = host.eval_arg(req_arg(args, 0, name)?, env)?;
                        return match x {
                            Value::Vec3(v) => Ok(Value::Vec3([v[0].clamp(0.0, 1.0), v[1].clamp(0.0, 1.0), v[2].clamp(0.0, 1.0)])),
                            Value::Rgba(v) => Ok(Value::Rgba([v[0].clamp(0.0, 1.0), v[1].clamp(0.0, 1.0), v[2].clamp(0.0, 1.0), v[3].clamp(0.0, 1.0)])),
                            other => Ok(Value::Float(other.as_f64().clamp(0.0, 1.0))),
                        };
                    }
                    "mix" => {
                        let a = host.eval_arg(req_arg(args, 0, name)?, env)?;
                        let b = host.eval_arg(req_arg(args, 1, name)?, env)?;
                        let t = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                        return match (a, b) {
                            (Value::Vec3(va), Value::Vec3(vb)) => Ok(Value::Vec3([va[0] + (vb[0]-va[0])*t, va[1] + (vb[1]-va[1])*t, va[2] + (vb[2]-va[2])*t])),
                            (Value::Vec2(va), Value::Vec2(vb)) => Ok(Value::Vec2([va[0] + (vb[0]-va[0])*t, va[1] + (vb[1]-va[1])*t])),
                            (Value::Rgba(va), Value::Rgba(vb)) => Ok(Value::Rgba([va[0] + (vb[0]-va[0])*t, va[1] + (vb[1]-va[1])*t, va[2] + (vb[2]-va[2])*t, va[3] + (vb[3]-va[3])*t])),
                            (va, vb) => Ok(Value::Float(va.as_f64() + (vb.as_f64() - va.as_f64()) * t)),
                        };
                    }
                    "step" => {
                        let edge = host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64();
                        let x = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64();
                        Ok(Value::Float(if x < edge { 0.0 } else { 1.0 }))
                    }
                    "smoothstep" => {
                        let e0 = host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64();
                        let e1 = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64();
                        let x = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                        let d = e1 - e0;
                        let denom = if d >= 0.0 { d.max(1e-12) } else { d.min(-1e-12) };
                        let t = ((x - e0) / denom).clamp(0.0, 1.0);
                        Ok(Value::Float(t * t * (3.0 - 2.0 * t)))
                    }
                    "fract" => {
                        let f = |v: f64| v - v.floor();
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Vec2([f(v[0]), f(v[1])])),
                            Value::Vec3(v) => Ok(Value::Vec3([f(v[0]), f(v[1]), f(v[2])])),
                            Value::Vec4(v) => Ok(Value::Vec4([f(v[0]), f(v[1]), f(v[2]), f(v[3])])),
                            x => Ok(Value::Float(f(x.as_f64()))),
                        };
                    }
                    "floor" => {
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Vec2([v[0].floor(), v[1].floor()])),
                            Value::Vec3(v) => Ok(Value::Vec3([v[0].floor(), v[1].floor(), v[2].floor()])),
                            Value::Vec4(v) => Ok(Value::Vec4([v[0].floor(), v[1].floor(), v[2].floor(), v[3].floor()])),
                            x => Ok(Value::Float(x.as_f64().floor())),
                        };
                    }
                    "ceil" => {
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Vec2([v[0].ceil(), v[1].ceil()])),
                            Value::Vec3(v) => Ok(Value::Vec3([v[0].ceil(), v[1].ceil(), v[2].ceil()])),
                            Value::Vec4(v) => Ok(Value::Vec4([v[0].ceil(), v[1].ceil(), v[2].ceil(), v[3].ceil()])),
                            x => Ok(Value::Float(x.as_f64().ceil())),
                        };
                    }
                    "sign" => {
                        let f = |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Vec2([f(v[0]), f(v[1])])),
                            Value::Vec3(v) => Ok(Value::Vec3([f(v[0]), f(v[1]), f(v[2])])),
                            Value::Vec4(v) => Ok(Value::Vec4([f(v[0]), f(v[1]), f(v[2]), f(v[3])])),
                            x => Ok(Value::Float(f(x.as_f64()))),
                        };
                    }
                    "sqrt" => {
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Vec2([v[0].max(0.0).sqrt(), v[1].max(0.0).sqrt()])),
                            Value::Vec3(v) => Ok(Value::Vec3([v[0].max(0.0).sqrt(), v[1].max(0.0).sqrt(), v[2].max(0.0).sqrt()])),
                            Value::Vec4(v) => Ok(Value::Vec4([v[0].max(0.0).sqrt(), v[1].max(0.0).sqrt(), v[2].max(0.0).sqrt(), v[3].max(0.0).sqrt()])),
                            x => Ok(Value::Float(x.as_f64().max(0.0).sqrt())),
                        };
                    }
                    "rsqrt" => Ok(Value::Float(1.0 / host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64().max(1e-12).sqrt())),
                    "sin" => {
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Vec2([v[0].sin(), v[1].sin()])),
                            Value::Vec3(v) => Ok(Value::Vec3([v[0].sin(), v[1].sin(), v[2].sin()])),
                            Value::Vec4(v) => Ok(Value::Vec4([v[0].sin(), v[1].sin(), v[2].sin(), v[3].sin()])),
                            x => Ok(Value::Float(x.as_f64().sin())),
                        };
                    }
                    "cos" => {
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Vec2([v[0].cos(), v[1].cos()])),
                            Value::Vec3(v) => Ok(Value::Vec3([v[0].cos(), v[1].cos(), v[2].cos()])),
                            Value::Vec4(v) => Ok(Value::Vec4([v[0].cos(), v[1].cos(), v[2].cos(), v[3].cos()])),
                            x => Ok(Value::Float(x.as_f64().cos())),
                        };
                    }
                    "tan" => Ok(Value::Float(host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64().tan())),
                    "sinh" => {
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Vec2([v[0].sinh(), v[1].sinh()])),
                            Value::Vec3(v) => Ok(Value::Vec3([v[0].sinh(), v[1].sinh(), v[2].sinh()])),
                            Value::Vec4(v) => Ok(Value::Vec4([v[0].sinh(), v[1].sinh(), v[2].sinh(), v[3].sinh()])),
                            x => Ok(Value::Float(x.as_f64().sinh())),
                        };
                    }
                    "cosh" => {
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Vec2([v[0].cosh(), v[1].cosh()])),
                            Value::Vec3(v) => Ok(Value::Vec3([v[0].cosh(), v[1].cosh(), v[2].cosh()])),
                            Value::Vec4(v) => Ok(Value::Vec4([v[0].cosh(), v[1].cosh(), v[2].cosh(), v[3].cosh()])),
                            x => Ok(Value::Float(x.as_f64().cosh())),
                        };
                    }
                    "tanh" => {
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Vec2([v[0].tanh(), v[1].tanh()])),
                            Value::Vec3(v) => Ok(Value::Vec3([v[0].tanh(), v[1].tanh(), v[2].tanh()])),
                            Value::Vec4(v) => Ok(Value::Vec4([v[0].tanh(), v[1].tanh(), v[2].tanh(), v[3].tanh()])),
                            x => Ok(Value::Float(x.as_f64().tanh())),
                        };
                    }
                    "asinh" => {
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Vec2([v[0].asinh(), v[1].asinh()])),
                            Value::Vec3(v) => Ok(Value::Vec3([v[0].asinh(), v[1].asinh(), v[2].asinh()])),
                            Value::Vec4(v) => Ok(Value::Vec4([v[0].asinh(), v[1].asinh(), v[2].asinh(), v[3].asinh()])),
                            x => Ok(Value::Float(x.as_f64().asinh())),
                        };
                    }
                    "acosh" => {
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Vec2([v[0].max(1.0).acosh(), v[1].max(1.0).acosh()])),
                            Value::Vec3(v) => Ok(Value::Vec3([v[0].max(1.0).acosh(), v[1].max(1.0).acosh(), v[2].max(1.0).acosh()])),
                            Value::Vec4(v) => Ok(Value::Vec4([v[0].max(1.0).acosh(), v[1].max(1.0).acosh(), v[2].max(1.0).acosh(), v[3].max(1.0).acosh()])),
                            x => Ok(Value::Float(x.as_f64().max(1.0).acosh())),
                        };
                    }
                    "atanh" => {
                        let c = |x: f64| x.clamp(-0.999999999999, 0.999999999999).atanh();
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Vec2([c(v[0]), c(v[1])])),
                            Value::Vec3(v) => Ok(Value::Vec3([c(v[0]), c(v[1]), c(v[2])])),
                            Value::Vec4(v) => Ok(Value::Vec4([c(v[0]), c(v[1]), c(v[2]), c(v[3])])),
                            x => Ok(Value::Float(c(x.as_f64()))),
                        };
                    }
                    "asin" => Ok(Value::Float(host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64().clamp(-1.0, 1.0).asin())),
                    "acos" => Ok(Value::Float(host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64().clamp(-1.0, 1.0).acos())),
                    "atan2" => Ok(Value::Float(host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64().atan2(host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64()))),
                    "exp" => Ok(Value::Float(host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64().exp())),
                    "log" => Ok(Value::Float(host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64().max(1e-12).ln())),
                    "pow" => {
                        let a = host.eval_arg(req_arg(args, 0, name)?, env)?;
                        let b = host.eval_arg(req_arg(args, 1, name)?, env)?;
                        return match (a, b) {
                            (Value::Vec2(v), s) => { let sv = s.as_f64(); Ok(Value::Vec2([v[0].powf(sv), v[1].powf(sv)])) }
                            (Value::Vec3(v), s) => { let sv = s.as_f64(); Ok(Value::Vec3([v[0].powf(sv), v[1].powf(sv), v[2].powf(sv)])) }
                            (Value::Vec4(v), s) => { let sv = s.as_f64(); Ok(Value::Vec4([v[0].powf(sv), v[1].powf(sv), v[2].powf(sv), v[3].powf(sv)])) }
                            (x, y) => Ok(Value::Float(x.as_f64().powf(y.as_f64()))),
                        };
                    }
                    "modf" => {
                        let a = host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64();
                        let b = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64();
                        Ok(Value::Float(if b == 0.0 { 0.0 } else { a - b * (a / b).floor() }))
                    }
        _ => unreachable!(),
    }
}

fn eval_linalg_mat_builtin<H: VmBuiltinHost>(
    host: &mut H,
    name: &str,
    args: &[Expr],
    env: &mut HashMap<String, RuntimeVar>,
) -> Result<Value, String> {
    match name {
                    "dot" => {
                        let a = host.eval_arg(req_arg(args, 0, name)?, env)?;
                        let b = host.eval_arg(req_arg(args, 1, name)?, env)?;
                        return match (a, b) {
                            (Value::Vec2(x), Value::Vec2(y)) => Ok(Value::Float(x[0]*y[0] + x[1]*y[1])),
                            (Value::Vec3(x), Value::Vec3(y)) => Ok(Value::Float(x[0]*y[0] + x[1]*y[1] + x[2]*y[2])),
                            (Value::Vec4(x) | Value::Quat(x) | Value::Rgba(x), Value::Vec4(y) | Value::Quat(y) | Value::Rgba(y)) => {
                                Ok(Value::Float(x[0]*y[0] + x[1]*y[1] + x[2]*y[2] + x[3]*y[3]))
                            }
                            _ => Ok(Value::Float(0.0)),
                        };
                    }
                    "cross" => {
                        if let (Value::Vec3(a), Value::Vec3(b)) = (host.eval_arg(req_arg(args, 0, name)?, env)?, host.eval_arg(req_arg(args, 1, name)?, env)?) {
                            return Ok(Value::Vec3([a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]));
                        }
                        Ok(Value::Vec3([0.0; 3]))
                    }
                    "length" => {
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => Ok(Value::Float((v[0]*v[0] + v[1]*v[1]).sqrt())),
                            Value::Vec3(v) => Ok(Value::Float((v[0]*v[0] + v[1]*v[1] + v[2]*v[2]).sqrt())),
                            Value::Vec4(v) => Ok(Value::Float((v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]).sqrt())),
                            x => Ok(Value::Float(x.as_f64().abs())),
                        };
                    }
                    "distance" => {
                        let a = host.eval_arg(req_arg(args, 0, name)?, env)?;
                        let b = host.eval_arg(req_arg(args, 1, name)?, env)?;
                        return match (a, b) {
                            (Value::Vec2(x), Value::Vec2(y)) => Ok(Value::Float(((x[0]-y[0]).powi(2) + (x[1]-y[1]).powi(2)).sqrt())),
                            (Value::Vec3(x), Value::Vec3(y)) => Ok(Value::Float(((x[0]-y[0]).powi(2) + (x[1]-y[1]).powi(2) + (x[2]-y[2]).powi(2)).sqrt())),
                            (Value::Vec4(x) | Value::Quat(x) | Value::Rgba(x), Value::Vec4(y) | Value::Quat(y) | Value::Rgba(y)) => {
                                Ok(Value::Float(((x[0]-y[0]).powi(2) + (x[1]-y[1]).powi(2) + (x[2]-y[2]).powi(2) + (x[3]-y[3]).powi(2)).sqrt()))
                            }
                            (x, y) => Ok(Value::Float((x.as_f64() - y.as_f64()).abs())),
                        };
                    }
                    "normalize" => {
                        return match host.eval_arg(req_arg(args, 0, name)?, env)? {
                            Value::Vec2(v) => { let l = (v[0]*v[0]+v[1]*v[1]).sqrt().max(1e-12); Ok(Value::Vec2([v[0]/l, v[1]/l])) }
                            Value::Vec3(v) => { let l = (v[0]*v[0]+v[1]*v[1]+v[2]*v[2]).sqrt().max(1e-12); Ok(Value::Vec3([v[0]/l, v[1]/l, v[2]/l])) }
                            Value::Vec4(v) => { let l = (v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]).sqrt().max(1e-12); Ok(Value::Vec4([v[0]/l, v[1]/l, v[2]/l, v[3]/l])) }
                            Value::Quat(v) => { let l = (v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]).sqrt().max(1e-12); Ok(Value::Quat([v[0]/l, v[1]/l, v[2]/l, v[3]/l])) }
                            x => Ok(x),
                        };
                    }
                    "reflect" => {
                        if let (Value::Vec3(i), Value::Vec3(n)) = (host.eval_arg(req_arg(args, 0, name)?, env)?, host.eval_arg(req_arg(args, 1, name)?, env)?) {
                            let d = 2.0 * (i[0]*n[0] + i[1]*n[1] + i[2]*n[2]);
                            return Ok(Value::Vec3([i[0] - d*n[0], i[1] - d*n[1], i[2] - d*n[2]]));
                        }
                        Ok(Value::Vec3([0.0; 3]))
                    }
                    "refract" => {
                        if let (Value::Vec3(i), Value::Vec3(n)) = (host.eval_arg(req_arg(args, 0, name)?, env)?, host.eval_arg(req_arg(args, 1, name)?, env)?) {
                            let eta = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                            let d = i[0]*n[0] + i[1]*n[1] + i[2]*n[2];
                            let k = 1.0 - eta * eta * (1.0 - d * d);
                            if k < 0.0 {
                                return Ok(Value::Vec3([0.0; 3]));
                            }
                            let c = eta * d + k.sqrt();
                            return Ok(Value::Vec3([eta*i[0] - c*n[0], eta*i[1] - c*n[1], eta*i[2] - c*n[2]]));
                        }
                        Ok(Value::Vec3([0.0; 3]))
                    }
                    "mat4_identity" => {
                        let mut m = StackMat::new(4, 4, 0.0);
                        for i in 0..4 { m.data[i * 4 + i] = 1.0; }
                        Ok(Value::Mat(Box::new(m)))
                    }
                    "mat4_mul" => {
                        if let (Value::Mat(a), Value::Mat(b)) = (host.eval_arg(req_arg(args, 0, name)?, env)?, host.eval_arg(req_arg(args, 1, name)?, env)?) {
                            if a.data.len() < 16 || b.data.len() < 16 {
                                return Err("mat4_mul requires 4x4 matrices (16 elements)".into());
                            }
                            let mut out = StackMat::new(4, 4, 0.0);
                            for r in 0..4 {
                                for c in 0..4 {
                                    let mut s = 0.0;
                                    for k in 0..4 {
                                        s += a.data[r * 4 + k] * b.data[k * 4 + c];
                                    }
                                    out.data[r * 4 + c] = s;
                                }
                            }
                            return Ok(Value::Mat(Box::new(out)));
                        }
                        Ok(Value::Mat(Box::new(StackMat::new(4, 4, 0.0))))
                    }
                    "mat4_mul_vec" => {
                        if let (Value::Mat(m), Value::Vec4(v)) = (host.eval_arg(req_arg(args, 0, name)?, env)?, host.eval_arg(req_arg(args, 1, name)?, env)?) {
                            if m.data.len() < 16 {
                                return Err("mat4_mul_vec requires a 4x4 matrix (16 elements)".into());
                            }
                            let mut out = [0.0; 4];
                            for (slot, row_idx) in out.iter_mut().zip(0..4) {
                                *slot = m.data[row_idx*4]*v[0] + m.data[row_idx*4+1]*v[1] + m.data[row_idx*4+2]*v[2] + m.data[row_idx*4+3]*v[3];
                            }
                            return Ok(Value::Vec4(out));
                        }
                        Ok(Value::Vec4([0.0; 4]))
                    }
                    "mat4_perspective" => {
                        let fov = host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64();
                        let aspect = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64();
                        let near = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                        let far = host.eval_arg(req_arg(args, 3, name)?, env)?.as_f64();
                        let f = 1.0 / (fov * 0.5).tan();
                        let mut m = StackMat::new(4, 4, 0.0);
                        m.data[0] = f / aspect;
                        m.data[5] = f;
                        m.data[10] = (far + near) / (near - far);
                        m.data[11] = (2.0 * far * near) / (near - far);
                        m.data[14] = -1.0;
                        Ok(Value::Mat(Box::new(m)))
                    }
                    "mat4_lookat" => {
                        if let (Value::Vec3(eye), Value::Vec3(tgt), Value::Vec3(up)) = (
                            host.eval_arg(req_arg(args, 0, name)?, env)?,
                            host.eval_arg(req_arg(args, 1, name)?, env)?,
                            host.eval_arg(req_arg(args, 2, name)?, env)?,
                        ) {
                            let f = [tgt[0]-eye[0], tgt[1]-eye[1], tgt[2]-eye[2]];
                            let fl = (f[0]*f[0]+f[1]*f[1]+f[2]*f[2]).sqrt().max(1e-12);
                            let f = [f[0]/fl, f[1]/fl, f[2]/fl];
                            let s = [f[1]*up[2]-f[2]*up[1], f[2]*up[0]-f[0]*up[2], f[0]*up[1]-f[1]*up[0]];
                            let sl = (s[0]*s[0]+s[1]*s[1]+s[2]*s[2]).sqrt().max(1e-12);
                            let s = [s[0]/sl, s[1]/sl, s[2]/sl];
                            let u = [s[1]*f[2]-s[2]*f[1], s[2]*f[0]-s[0]*f[2], s[0]*f[1]-s[1]*f[0]];
                            let mut m = StackMat::new(4, 4, 0.0);
                            m.data[0] = s[0]; m.data[1] = s[1]; m.data[2] = s[2]; m.data[3] = -(s[0]*eye[0]+s[1]*eye[1]+s[2]*eye[2]);
                            m.data[4] = u[0]; m.data[5] = u[1]; m.data[6] = u[2]; m.data[7] = -(u[0]*eye[0]+u[1]*eye[1]+u[2]*eye[2]);
                            m.data[8] = -f[0]; m.data[9] = -f[1]; m.data[10] = -f[2]; m.data[11] = f[0]*eye[0]+f[1]*eye[1]+f[2]*eye[2];
                            m.data[15] = 1.0;
                            return Ok(Value::Mat(Box::new(m)));
                        }
                        Ok(Value::Mat(Box::new(StackMat::new(4, 4, 0.0))))
                    }
                    "mat4_rotate_x" => {
                        let r = host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64();
                        let (s, c) = r.sin_cos();
                        let mut m = StackMat::new(4, 4, 0.0);
                        m.data[0] = 1.0; m.data[5] = c; m.data[6] = -s; m.data[9] = s; m.data[10] = c; m.data[15] = 1.0;
                        Ok(Value::Mat(Box::new(m)))
                    }
                    "mat4_rotate_y" => {
                        let r = host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64();
                        let (s, c) = r.sin_cos();
                        let mut m = StackMat::new(4, 4, 0.0);
                        m.data[0] = c; m.data[2] = s; m.data[5] = 1.0; m.data[8] = -s; m.data[10] = c; m.data[15] = 1.0;
                        Ok(Value::Mat(Box::new(m)))
                    }
                    "mat4_translate" => {
                        let x = host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64();
                        let y = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64();
                        let z = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                        let mut m = StackMat::new(4, 4, 0.0);
                        m.data[0]=1.0; m.data[5]=1.0; m.data[10]=1.0; m.data[15]=1.0;
                        m.data[3]=x; m.data[7]=y; m.data[11]=z;
                        Ok(Value::Mat(Box::new(m)))
                    }
                    "mat4_scale" => {
                        let x = host.eval_arg(req_arg(args, 0, name)?, env)?.as_f64();
                        let y = host.eval_arg(req_arg(args, 1, name)?, env)?.as_f64();
                        let z = host.eval_arg(req_arg(args, 2, name)?, env)?.as_f64();
                        let mut m = StackMat::new(4, 4, 0.0);
                        m.data[0]=x; m.data[5]=y; m.data[10]=z; m.data[15]=1.0;
                        Ok(Value::Mat(Box::new(m)))
                    }
        _ => unreachable!(),
    }
}

fn eval_sae_builtin<H: VmBuiltinHost>(
    host: &mut H,
    n: &str,
    args: &[Expr],
    env: &mut HashMap<String, RuntimeVar>,
) -> Result<Option<Value>, String> {
    let mut sargs = Vec::with_capacity(args.len());
    let is_sae = matches!(
        n,
        "sha256_str"
            | "sha256_file"
            | "compress_lz"
            | "decompress_lz"
            | "sae_file_validate"
            | "sae_file_info"
            | "sae_svg_check"
            | "sae_safe_read_text"
            | "sae_safe_write_text"
            | "sae_sdat_write"
            | "sae_sdat_read"
            | "sql_exec"
            | "sql_query"
            | "sae_verify"
            | "sae_inspect"
            | "sae_env"
            | "sae_profile"
            | "sae_ai_cmd"
            | "sae_media_list"
            | "sae_lib_dir"
            | "sae_install_pkg"
            | "sae_uninstall_pkg"
            | "sae_lib_scan"
            | "sae_json_validate"
            | "sae_json_get"
            | "sae_zip_list"
            | "sae_zip_read"
            | "sae_verify_sai"
            | "sae_inspect_sai"
            | "sae_base_exs_dir"
            | "sc_top_eval"
            | "sc_top_batch"
            | "sc_dynaveo"
            | "sc_dynaveo_get"
            | "sc_graph_solve"
            | "sc_graph_assess"
            | "sc_graph_get"
            | "sc_sat_solve"
            | "sc_sat_solve_opt"
            | "sc_sat_verify"
            | "sc_sat_get"
            | "sc_color3_solve"
            | "sc_color3_solve_opt"
            | "sc_color3_verify"
            | "sc_color3_get"
            | "sc_sat_via_color3"
            | "sc_sat_via_color3_get"
            | "sc_hyp_eval"
            | "sc_hyp_get"
            | "sc_neural_note"
            | "win_set_canvas_mode"
            | "win_attach_console"
            | "win_set_icon_bmp"
            | "win_open_sae_dlg"
    );
    if !is_sae {
        return Ok(None);
    }
    for a in args {
        sargs.push(host.eval_arg(a, env)?.to_string());
    }
    let s0 = sargs.first().map(|s| s.as_str()).unwrap_or("");
    let s1 = sargs.get(1).map(|s| s.as_str()).unwrap_or("");
    let s2 = sargs.get(2).map(|s| s.as_str()).unwrap_or("");
    let v = match n {
        "sha256_str" => Value::Str(crate::sae::sc_sha256_str(s0)),
        "sha256_file" => Value::Str(crate::sae::sc_sha256_file(s0)),
        "compress_lz" => Value::Str(crate::sae::sc_compress_lz(s0)),
        "decompress_lz" => Value::Str(crate::sae::sc_decompress_lz(s0)),
        "sae_file_validate" => Value::Str(crate::sae::sc_sae_file_validate(s0)),
        "sae_file_info" => Value::Str(crate::sae::sc_sae_file_info(s0)),
        "sae_svg_check" => Value::Str(crate::sae::sc_sae_svg_check(s0)),
        "sae_safe_read_text" => Value::Str(crate::sae::sc_sae_safe_read_text(s0)),
        "sae_safe_write_text" => Value::Int(crate::sae::sc_sae_safe_write_text(s0, s1)),
        "sae_sdat_write" => Value::Int(crate::sae::sc_sae_sdat_write(s0, s1, s2)),
        "sae_sdat_read" => Value::Str(crate::sae::sc_sae_sdat_read(s0)),
        "sql_exec" => Value::Int(crate::sae::sc_sql_exec(s0, s1)),
        "sql_query" => Value::Str(crate::sae::sc_sql_query(s0, s1)),
        "sae_verify" => Value::Bool(crate::sae::sc_sae_verify(s0)),
        "sae_inspect" => Value::Str(crate::sae::sc_sae_inspect(s0)),
        "sae_env" => Value::Str(crate::sae::sc_sae_env(s0)),
        "sae_profile" => Value::Str(crate::sae::sc_sae_profile()),
        "sae_ai_cmd" => Value::Str(crate::sae::sc_sae_ai_cmd()),
        "sae_media_list" => Value::Str(crate::sae::sc_sae_media_list(s0)),
        "sae_lib_dir" => Value::Str(crate::sae::sc_sae_lib_dir()),
        "sae_install_pkg" => Value::Str(crate::sae::sc_sae_install_pkg(s0, s1)),
        "sae_uninstall_pkg" => Value::Int(crate::sae::sc_sae_uninstall_pkg(s0, s1)),
        "sae_lib_scan" => Value::Str(crate::sae::sc_sae_lib_scan(s0)),
        "sae_json_validate" => Value::Str(crate::sae::sc_sae_json_validate(s0)),
        "sae_json_get" => Value::Str(crate::sae::sc_sae_json_get(s0, s1)),
        "sae_zip_list" => Value::Str(crate::sae::sc_sae_zip_list(s0)),
        "sae_zip_read" => Value::Str(crate::sae::sc_sae_zip_read(s0, s1)),
        "sae_verify_sai" => Value::Bool(crate::sae::sc_sae_verify_sai(s0)),
        "sae_inspect_sai" => Value::Str(crate::sae::sc_sae_inspect_sai(s0)),
        "sae_base_exs_dir" => Value::Str(crate::sae::sc_sae_base_exs_dir(s0)),
        "sc_top_eval" => Value::Str(crate::sae::sc_top_eval(s0)),
        "sc_top_batch" => Value::Str(crate::sae::sc_top_batch(s0)),
        "sc_dynaveo" => Value::Str(crate::sae::sc_dynaveo(s0, s1)),
        "sc_dynaveo_get" => Value::Str(crate::sae::sc_dynaveo_get(s0, s1)),
        "sc_graph_solve" => Value::Str(crate::sae::sc_graph_solve(s0)),
        "sc_graph_assess" => Value::Str(crate::sae::sc_graph_assess(s0)),
        "sc_graph_get" => Value::Str(crate::sae::sc_graph_get(s0, s1)),
        "sc_sat_solve" => Value::Str(crate::sae::sc_sat_solve(s0)),
        "sc_sat_solve_opt" => Value::Str(crate::sae::sc_sat_solve_opt(s0, s1)),
        "sc_sat_verify" => Value::Int(crate::sae::sc_sat_verify(s0, s1)),
        "sc_sat_get" => Value::Str(crate::sae::sc_sat_get(s0, s1)),
        "sc_color3_solve" => Value::Str(crate::sae::sc_color3_solve(s0)),
        "sc_color3_solve_opt" => Value::Str(crate::sae::sc_color3_solve_opt(s0, s1)),
        "sc_color3_verify" => Value::Int(crate::sae::sc_color3_verify(s0, s1)),
        "sc_color3_get" => Value::Str(crate::sae::sc_color3_get(s0, s1)),
        "sc_sat_via_color3" => Value::Str(crate::sae::sc_sat_via_color3(s0)),
        "sc_sat_via_color3_get" => Value::Str(crate::sae::sc_sat_via_color3_get(s0, s1)),
        "sc_hyp_eval" => Value::Str(crate::sae::sc_hyp_eval(s0)),
        "sc_hyp_get" => Value::Str(crate::sae::sc_hyp_get(s0, s1)),
        "sc_neural_note" => Value::Str(crate::sae::sc_neural_note(s0)),
        "win_set_canvas_mode" | "win_attach_console" => Value::Void,
        "win_set_icon_bmp" => Value::Int(1),
        "win_open_sae_dlg" => Value::Str(String::new()),
        _ => unreachable!(),
    };
    Ok(Some(v))
}

fn dispatch_core_math_builtins<H: VmBuiltinHost>(
    host: &mut H,
    name: &str,
    args: &[Expr],
    env: &mut HashMap<String, RuntimeVar>,
) -> Result<Option<Value>, String> {
    if name.starts_with("win_") && !matches!(name, "win_set_canvas_mode" | "win_attach_console" | "win_set_icon_bmp" | "win_open_sae_dlg") {
        return eval_core_str_fs_builtin(host, name, args, env).map(Some);
    }
    if name.starts_with("game_") {
        return eval_core_str_fs_builtin(host, name, args, env).map(Some);
    }
    if matches!(
        name,
        "print" | "len" | "min" | "max" | "abs" | "int" | "float" | "str" | "clock_ms"
        | "args_len" | "arg_at" | "pid" | "read_file" | "write_file" | "file_exists" | "remove_file"
        | "list_dir" | "path_dir" | "path_name" | "exe_dir" | "temp_dir" | "exec_cmd" | "exec_capture"
        | "str_len" | "str_byte" | "str_slice" | "str_find" | "str_starts_with" | "str_ends_with"
        | "str_contains" | "str_replace" | "str_trim" | "str_from_byte" | "str_to_int" | "str_to_float"
        | "str_split_count" | "str_split_at" | "str_escape_json" | "str_quote"
        | "vec2" | "vec3" | "vec4" | "bit_and" | "bit_or" | "bit_xor" | "bit_shl" | "bit_shr"
        | "call_depth" | "call_ctx" | "call_set_stride" | "call_set_mode" | "call_shl" | "call_shr"
        | "call_ror" | "call_mask" | "call_slice" | "call_pack_frame" | "call_bit_hash" | "call_switch_key"
        | "bit_switch_idx" | "bit_not" | "bit_popcnt" | "bit_clz" | "bit_ctz" | "bit_rol" | "bit_ror"
        | "bit_rev" | "bit_bswap" | "bit_pdep" | "bit_pext" | "bit_blend" | "bit_field_get" | "bit_field_set"
        | "bit_gray_enc" | "bit_gray_dec" | "bit_zigzag_enc" | "bit_zigzag_dec" | "bit_morton2_enc"
        | "bit_morton2_dec_x" | "bit_morton2_dec_y" | "bit_morton3_enc" | "bit_morton3_dec"
        | "swar_pack4" | "swar_unpack4" | "swar_add4" | "swar_sub4" | "swar_avg4" | "swar_shl4"
        | "swar_shr4" | "swar_rgba_lerp" | "bit_bayer4" | "bit_hash_f01" | "bit_pack_sdf64"
        | "bit_unpack_sdf_pos" | "poly_num" | "poly_shell" | "poly_enc" | "poly_dec_a" | "poly_dec_b"
        | "poly_tri_enc" | "poly_tri_dec_a" | "poly_tri_dec_b" | "poly_sq_enc" | "poly_sq_dec_a" | "poly_sq_dec_b"
        | "poly_cheb_enc" | "poly_cheb_dec_a" | "poly_cheb_dec_b" | "poly_hex_enc" | "poly_hex_dec_q" | "poly_hex_dec_r"
        | "poly_dia_enc" | "poly_dia_dec_x" | "poly_dia_dec_y" | "poly_tet_enc" | "poly_tet_dec"
        | "poly_pyr_enc" | "poly_pyr_dec" | "poly_cube_enc" | "poly_cube_dec" | "poly_proc_f01" | "poly_call_enc"
        | "poly4_cheb_enc16" | "poly4_cheb_dec16" | "poly4_snake_enc16" | "poly4_snake_dec16"
        | "poly4_split_a16" | "poly4_split_b16" | "poly4_fuse16" | "poly4_conflict_mask16"
        | "poly2_cheb_enc32" | "poly2_cheb_dec32" | "poly8_snake_enc8" | "poly8_snake_dec8"
        | "altbt_radix" | "altbt_len" | "altbt_str" | "altbt_digit" | "altbt_pack" | "altbt_unpack"
        | "altbt_swar_add" | "altbt_swar_sub" | "altbt_swar_xor" | "altbt_swar_rot_trit"
        | "altbt_swar_flip_bit" | "altbt_swar_swap" | "altbt_swar_bits_pext" | "altbt_swar_trits_eq"
        | "altbt_bij_child" | "altbt_bij_parent" | "altbt_bij_dual_step" | "altbt_btb64_subtree"
        | "altbt_btb64_propagate" | "altbt_call_step" | "altbt_swar_gt_mask" | "altbt_swar_min"
        | "altbt_swar_max" | "altbt_swar_gray_enc" | "altbt_swar_gray_dec" | "altbt_gray_enc"
        | "altbt_gray_dec" | "altbt_morton23_enc" | "altbt_morton23_dec" | "altbt_bij_depth"
        | "altbt_bal32_pack" | "altbt_bal32_not" | "altbt_bal32_and" | "altbt_bal32_or"
        | "altbt_bal32_mul" | "altbt_bal32_dot" | "altbt_bal32_add_sum" | "altbt_bal32_add_carry"
    ) {
        return eval_core_str_fs_builtin(host, name, args, env).map(Some);
    }
    if matches!(
        name,
        "pack_q16" | "unpack_q16_x" | "unpack_q16_y" | "pack_q10" | "unpack_q10"
        | "oct_encode" | "oct_decode" | "hash1" | "noise2" | "noise3" | "fbm2" | "fbm3"
        | "list_sum" | "list_dot" | "typeof" | "sizeof" | "stack_of"
        | "reflect_stack_info" | "reflect_stack_live" | "reflect_stack_reclaimed"
        | "reflect_stack_cap" | "reflect_gc_efficiency" | "reflect_gc_sweep"
        | "reflect_fn_sig" | "reflect_fields_count"
    ) {
        return eval_pack_noise_reflect_builtin(host, name, args, env).map(Some);
    }
    if matches!(
        name,
        "rgba" | "img" | "quat" | "quat_axis_angle" | "quat_mul" | "quat_rotate" | "quat_slerp"
        | "fma" | "select" | "clamp" | "saturate" | "mix" | "step" | "smoothstep"
        | "fract" | "floor" | "ceil" | "sign" | "sqrt" | "rsqrt" | "sin" | "cos" | "tan"
        | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh" | "asin" | "acos" | "atan2"
        | "exp" | "log" | "pow" | "modf"
    ) {
        return eval_scalar_vec_math_builtin(host, name, args, env).map(Some);
    }
    if matches!(
        name,
        "dot" | "cross" | "length" | "distance" | "normalize" | "reflect" | "refract"
        | "mat4_identity" | "mat4_mul" | "mat4_mul_vec" | "mat4_perspective" | "mat4_lookat"
        | "mat4_rotate_x" | "mat4_rotate_y" | "mat4_translate" | "mat4_scale"
    ) {
        return eval_linalg_mat_builtin(host, name, args, env).map(Some);
    }
    Ok(None)
}
pub(crate) fn try_eval_builtin_call<H: VmBuiltinHost>(
    host: &mut H,
    name: &str,
    args: &[Expr],
    env: &mut HashMap<String, RuntimeVar>,
) -> Result<Option<Value>, String> {
    if let Some(v) = dispatch_core_math_builtins(host, name, args, env)? {
        return Ok(Some(v));
    }
    eval_sae_builtin(host, name, args, env)
}
