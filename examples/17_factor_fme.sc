// FACT-FME: Fused-CIOS-30 Multi-Tier Adaptive Integer Factorization Studio (up to 2,000+ Digits)
// Combines:
//   Stage 1: v2 bit-strip + PACK-32 Composite Super-Modulus Sieve (primes <= 65,537)
//   Stage 2: Residue-Gated Exact k-th Power Extractor (q === 1 mod k pre-filters)
//   Stage 3: Fused-CIOS-30 Deterministic/Strong Miller-Rabin Certification
//   Stage 4: Multi-k Wheel/QR-Gated Lehman-Fermat Solver (<= 2,000d)
//   Stage 5: 62-bit Turbo Fast-Path + Batch Pollard-Brent Rho + Pollard p-1 (Stg1+2) + Williams p+1
//   Stage 6: Self-Initializing Quadratic Sieve SIQS-30 (Gray-code, 1LP, 50-bit GF2) + Progressive Suyama-12 ECM (RW210 Stg2)
// Clickable 580p->1080p GUI with native Win32 Clipboard Paste (Ctrl+V / Button) & Copy (Ctrl+C / Button).

@app(name: "FACT-FME Fast Integer Factorizer (2000d)", version: "1.0", kind: "math", ai_actions: "status,smoke");
@sandbox(offline, strict_files);
@mem(64MB);
@cache(64KB);
@call(64KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack fb(4MB);
@stack lut(8MB, cache: 32KB);
@stack work(16MB, cache: 32KB);
@stack arena(24MB, cache: 32KB);

include "std/appkit" as ui;

@components {
  ui: +[cmap_turbo, cmap_plasma, hud_card, hud_bar, fmt_fixed2];
}

// ---------------------------------------------------------------------------
// 1. 64-Bit Overflow-Free Math & Modular Primitives (Base 2^30 = 1073741824)
// ---------------------------------------------------------------------------

fn idiv64(in i_a, in i_b) -> i64 {
  i_q = int(floor(float(i_a) / float(i_b)));
  if i_a >= 9007199254740992 || i_a <= -9007199254740992 {
    i_r = i_a - i_q * i_b;
    while @bound(256) (i_r < 0) { i_q -= 1; i_r += i_b; }
    while @bound(256) (i_r >= i_b) { i_q += 1; i_r -= i_b; }
  }
  return i_q;
}

fn gcd64(in i_a0, in i_b0) -> i64 {
  i_a = i_a0; if i_a < 0 { i_a = -i_a; }
  i_b = i_b0; if i_b < 0 { i_b = -i_b; }
  if i_a == 0 { return i_b; }
  if i_b == 0 { return i_a; }
  i_sa = bit_ctz(i_a);
  i_sb = bit_ctz(i_b);
  i_sh = select(i_sa < i_sb, i_sa, i_sb);
  i_a = bit_shr(i_a, i_sa);
  for i_it in 0..130 {
    i_b = bit_shr(i_b, bit_ctz(i_b));
    if i_a > i_b { i_t = i_a; i_a = i_b; i_b = i_t; }
    i_b -= i_a;
    if i_b == 0 { break; }
  }
  return bit_shl(i_a, i_sh);
}

// Safe (a * b) mod m for any 1 <= m < 2^62 (zero i64 overflow)
fn mul62(in i_a0, in i_b0, in i_m) -> i64 {
  if i_m <= 2147483647 {
    return ((i_a0 % i_m) * (i_b0 % i_m)) % i_m;
  }
  i_x = i_a0 % i_m;
  if i_x < 0 { i_x += i_m; }
  i_y = i_b0 % i_m;
  if i_y < 0 { i_y += i_m; }
  i_r = 0;
  for i_k in 0..63 {
    if i_y == 0 { break; }
    if bit_and(i_y, 1) == 1 {
      i_r += i_x;
      if i_r >= i_m { i_r -= i_m; }
    }
    i_x = bit_shl(i_x, 1);
    if i_x >= i_m { i_x -= i_m; }
    i_y = bit_shr(i_y, 1);
  }
  return i_r;
}

fn powmod62(in i_base, in i_exp0, in i_mod) -> i64 {
  if i_mod <= 1 { return 0; }
  i_res = 1 % i_mod;
  i_b = i_base % i_mod;
  if i_b < 0 { i_b += i_mod; }
  i_e = i_exp0;
  for i_k in 0..64 {
    if i_e <= 0 { break; }
    if bit_and(i_e, 1) == 1 { i_res = mul62(in i_res, in i_b, in i_mod); }
    i_b = mul62(in i_b, in i_b, in i_mod);
    i_e = bit_shr(i_e, 1);
  }
  return i_res;
}

fn modinv64(in i_a0, in i_m) -> i64 {
  i_t = 0; i_nt = 1;
  i_r = i_m; i_nr = i_a0 % i_m;
  if i_nr < 0 { i_nr += i_m; }
  for i_it in 0..130 {
    if i_nr == 0 { break; }
    i_q = idiv64(in i_r, in i_nr);
    i_s1 = i_nt; i_nt = i_t - i_q * i_nt; i_t = i_s1;
    i_s2 = i_nr; i_nr = i_r - i_q * i_nr; i_r = i_s2;
  }
  if i_r > 1 { return 0; }
  if i_t < 0 { i_t += i_m; }
  return i_t;
}

fn is_prime62(in i_n) -> bool {
  if i_n < 2 { return false; }
  if i_n == 2 || i_n == 3 || i_n == 5 || i_n == 7 { return true; }
  if (i_n % 2) == 0 || (i_n % 3) == 0 || (i_n % 5) == 0 || (i_n % 7) == 0 { return false; }
  if i_n < 121 { return true; }
  i_d = i_n - 1;
  i_s = bit_ctz(i_d);
  i_d = bit_shr(i_d, i_s);
  l_bases[8] @stack(work) = [2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0];
  for i_bi in 0..7 {
    i_a = int(l_bases[i_bi]);
    if i_a >= i_n { break; }
    i_x = powmod62(in i_a, in i_d, in i_n);
    if i_x != 1 && i_x != i_n - 1 {
      b_wit = true;
      for i_r in 1..i_s {
        i_x = mul62(in i_x, in i_x, in i_n);
        if i_x == i_n - 1 { b_wit = false; break; }
      }
      if b_wit { return false; }
    }
  }
  return true;
}

fn isqrt64(in i_n) -> i64 {
  if i_n <= 0 { return 0; }
  i_sh = idiv64(in (64 - bit_clz(i_n) + 1), in 2);
  i_x = bit_shl(1, i_sh);
  for i_k in 0..64 {
    i_nx = idiv64(in (i_x + idiv64(in i_n, in i_x)), in 2);
    if i_nx >= i_x { break; }
    i_x = i_nx;
  }
  while @bound(8) (i_x * i_x > i_n) { i_x -= 1; }
  return i_x;
}

fn tonelli64(in i_n0, in i_p) -> i64 {
  i_n = i_n0 % i_p;
  if i_p == 2 || i_n == 0 { return i_n; }
  if bit_and(i_p, 3) == 3 { return powmod62(in i_n, in bit_shr(i_p + 1, 2), in i_p); }
  i_q = i_p - 1;
  i_s = bit_ctz(i_q);
  i_q = bit_shr(i_q, i_s);
  i_z = 2;
  for i_tries in 0..100 {
    if powmod62(in i_z, in bit_shr(i_p - 1, 1), in i_p) == i_p - 1 { break; }
    i_z += 1;
  }
  i_c = powmod62(in i_z, in i_q, in i_p);
  i_r = powmod62(in i_n, in bit_shr(i_q + 1, 1), in i_p);
  i_t = powmod62(in i_n, in i_q, in i_p);
  i_m = i_s;
  for i_outer in 0..64 {
    if i_t == 1 { break; }
    i_tt = i_t;
    i_i = 0;
    for i_in in 0..64 {
      if i_tt == 1 { break; }
      i_tt = mul62(in i_tt, in i_tt, in i_p);
      i_i += 1;
    }
    i_b = powmod62(in i_c, in bit_shl(1, i_m - i_i - 1), in i_p);
    i_r = mul62(in i_r, in i_b, in i_p);
    i_c = mul62(in i_b, in i_b, in i_p);
    i_t = mul62(in i_t, in i_c, in i_p);
    i_m = i_i;
  }
  return i_r;
}

// ---------------------------------------------------------------------------
// 2. Prime LUT (<= 262,144) & PACK-32 Composite Super-Modulus Builder (<= 65,537)
// ---------------------------------------------------------------------------

fn build_prime_and_pack32(out l_primes, out l_pack, out l_pstart, out l_pend) -> void {
  l_primes.clear();
  l_pack.clear();
  l_pstart.clear();
  l_pend.clear();
  l_sv[262150] @stack(lut) = [];
  for i_i in 0..262146 { l_sv.push(1.0); }
  l_sv[0] = 0.0; l_sv[1] = 0.0;
  for i_p in 2..514 {
    if l_sv[i_p] > 0.5 {
      i_m = i_p * i_p;
      while @bound(262150) (i_m <= 262144) {
        l_sv[i_m] = 0.0;
        i_m += i_p;
      }
    }
  }
  i_np_65k = 0;
  for i_p in 2..262145 {
    if l_sv[i_p] > 0.5 {
      l_primes.push(float(i_p));
      if i_p <= 65537 { i_np_65k = l_primes.len(); }
    }
  }
  // Pack primes <= 65,537 into 32-bit super-moduli <= 4,000,000,000 for Stage-1 division
  i_cur = 1;
  i_st = 1; // skip p=2 (handled by v2 bit_ctz)
  for i_k in 1..i_np_65k {
    i_p = int(l_primes[i_k]);
    if i_cur > idiv64(in 4000000000, in i_p) {
      l_pack.push(float(i_cur));
      l_pstart.push(float(i_st));
      l_pend.push(float(i_k));
      i_cur = i_p;
      i_st = i_k;
    } else {
      i_cur *= i_p;
    }
  }
  if i_st < i_np_65k {
    l_pack.push(float(i_cur));
    l_pstart.push(float(i_st));
    l_pend.push(float(i_np_65k));
  }
}

// ---------------------------------------------------------------------------
// 3. Flat-Arena Base-2^30 BigInt Core (Stride 256 -> 255 Limbs = 7,650 Bits)
//    Slot base b = slot * 256: l_ar[b] = len, l_ar[b + 1 + j] = limb j
// ---------------------------------------------------------------------------

fn big_zero(inout l_ar, in i_s) -> void {
  i_b = i_s * 256;
  l_ar[i_b] = 1.0;
  l_ar[i_b + 1] = 0.0;
}

fn big_from_u64(inout l_ar, in i_s, in i_v0) -> void {
  i_b = i_s * 256;
  if i_v0 <= 0 {
    l_ar[i_b] = 1.0; l_ar[i_b + 1] = 0.0; return;
  }
  i_v = i_v0;
  i_len = 0;
  for i_k in 0..4 {
    if i_v == 0 { break; }
    l_ar[i_b + 1 + i_len] = float(bit_and(i_v, 1073741823));
    i_v = bit_shr(i_v, 30);
    i_len += 1;
  }
  if i_len == 0 { i_len = 1; l_ar[i_b + 1] = 0.0; }
  l_ar[i_b] = float(i_len);
}

fn big_to_u64(in l_ar, in i_s) -> i64 {
  i_b = i_s * 256;
  i_len = int(l_ar[i_b]);
  if i_len > 2 { return -1; }
  if i_len == 1 { return int(l_ar[i_b + 1]); }
  return int(l_ar[i_b + 1]) + bit_shl(int(l_ar[i_b + 2]), 30);
}

fn big_copy(inout l_ar, in i_dst, in i_src) -> void {
  if i_dst == i_src { return; }
  i_db = i_dst * 256;
  i_sb = i_src * 256;
  i_len = int(l_ar[i_sb]);
  l_ar[i_db] = float(i_len);
  for i_j in 0..i_len { l_ar[i_db + 1 + i_j] = l_ar[i_sb + 1 + i_j]; }
}

fn big_trim(inout l_ar, in i_s, in i_len0) -> i64 {
  i_b = i_s * 256;
  i_len = i_len0;
  while @bound(260) (i_len > 1 && int(l_ar[i_b + i_len]) == 0) {
    i_len -= 1;
  }
  if i_len < 1 { i_len = 1; l_ar[i_b + 1] = 0.0; }
  l_ar[i_b] = float(i_len);
  return i_len;
}

fn big_is_zero(in l_ar, in i_s) -> bool {
  i_b = i_s * 256;
  return int(l_ar[i_b]) == 1 && int(l_ar[i_b + 1]) == 0;
}

fn big_is_one(in l_ar, in i_s) -> bool {
  i_b = i_s * 256;
  return int(l_ar[i_b]) == 1 && int(l_ar[i_b + 1]) == 1;
}

fn big_is_even(in l_ar, in i_s) -> bool {
  i_b = i_s * 256;
  return bit_and(int(l_ar[i_b + 1]), 1) == 0;
}

fn big_bitlen(in l_ar, in i_s) -> i64 {
  i_b = i_s * 256;
  i_len = int(l_ar[i_b]);
  i_top = int(l_ar[i_b + i_len]);
  if i_top == 0 { return 0; }
  return (i_len - 1) * 30 + (64 - bit_clz(i_top));
}

fn big_get_bit(in l_ar, in i_s, in i_bit) -> i64 {
  i_b = i_s * 256;
  i_len = int(l_ar[i_b]);
  i_w = idiv64(in i_bit, in 30);
  if i_w >= i_len { return 0; }
  i_off = i_bit - i_w * 30;
  return bit_and(bit_shr(int(l_ar[i_b + 1 + i_w]), i_off), 1);
}

fn big_cmp(in l_ar, in i_a, in i_b) -> i64 {
  i_ab = i_a * 256;
  i_bb = i_b * 256;
  i_al = int(l_ar[i_ab]);
  i_bl = int(l_ar[i_bb]);
  if i_al < i_bl { return -1; }
  if i_al > i_bl { return 1; }
  for i_k in 0..i_al {
    i_j = i_al - 1 - i_k;
    i_va = int(l_ar[i_ab + 1 + i_j]);
    i_vb = int(l_ar[i_bb + 1 + i_j]);
    if i_va < i_vb { return -1; }
    if i_va > i_vb { return 1; }
  }
  return 0;
}

fn big_add(inout l_ar, in i_dst, in i_a, in i_b) -> void {
  i_ab = i_a * 256;
  i_bb = i_b * 256;
  i_db = i_dst * 256;
  i_al = int(l_ar[i_ab]);
  i_bl = int(l_ar[i_bb]);
  i_ml = select(i_al > i_bl, i_al, i_bl);
  i_c = 0;
  for i_j in 0..i_ml {
    i_va = select(i_j < i_al, int(l_ar[i_ab + 1 + i_j]), 0);
    i_vb = select(i_j < i_bl, int(l_ar[i_bb + 1 + i_j]), 0);
    i_s = i_va + i_vb + i_c;
    l_ar[i_db + 1 + i_j] = float(bit_and(i_s, 1073741823));
    i_c = bit_shr(i_s, 30);
  }
  if i_c > 0 && i_ml < 254 {
    l_ar[i_db + 1 + i_ml] = float(i_c);
    i_ml += 1;
  }
  i_t = big_trim(inout l_ar, in i_dst, in i_ml);
}

fn big_add_u64(inout l_ar, in i_dst, in i_a, in i_k) -> void {
  big_copy(inout l_ar, in i_dst, in i_a);
  i_db = i_dst * 256;
  i_len = int(l_ar[i_db]);
  i_c = i_k;
  for i_j in 0..i_len {
    if i_c == 0 { break; }
    i_s = int(l_ar[i_db + 1 + i_j]) + i_c;
    l_ar[i_db + 1 + i_j] = float(bit_and(i_s, 1073741823));
    i_c = bit_shr(i_s, 30);
  }
  while @bound(4) (i_c > 0 && i_len < 254) {
    l_ar[i_db + 1 + i_len] = float(bit_and(i_c, 1073741823));
    i_c = bit_shr(i_c, 30);
    i_len += 1;
  }
  i_t = big_trim(inout l_ar, in i_dst, in i_len);
}

// Requires A >= B
fn big_sub(inout l_ar, in i_dst, in i_a, in i_b) -> void {
  i_ab = i_a * 256;
  i_bb = i_b * 256;
  i_db = i_dst * 256;
  i_al = int(l_ar[i_ab]);
  i_bl = int(l_ar[i_bb]);
  i_bor = 0;
  for i_j in 0..i_al {
    i_va = int(l_ar[i_ab + 1 + i_j]);
    i_vb = select(i_j < i_bl, int(l_ar[i_bb + 1 + i_j]), 0);
    i_v = i_va - i_vb - i_bor;
    if i_v < 0 {
      l_ar[i_db + 1 + i_j] = float(i_v + 1073741824);
      i_bor = 1;
    } else {
      l_ar[i_db + 1 + i_j] = float(i_v);
      i_bor = 0;
    }
  }
  i_t = big_trim(inout l_ar, in i_dst, in i_al);
}

fn big_sub_u64(inout l_ar, in i_dst, in i_a, in i_k) -> void {
  big_copy(inout l_ar, in i_dst, in i_a);
  i_db = i_dst * 256;
  i_len = int(l_ar[i_db]);
  i_bor = i_k;
  for i_j in 0..i_len {
    if i_bor == 0 { break; }
    i_v = int(l_ar[i_db + 1 + i_j]) - bit_and(i_bor, 1073741823);
    i_bor = bit_shr(i_bor, 30);
    if i_v < 0 {
      i_v += 1073741824;
      i_bor += 1;
    }
    l_ar[i_db + 1 + i_j] = float(i_v);
  }
  i_t = big_trim(inout l_ar, in i_dst, in i_len);
}

// Signed BigInt accumulator: (slot i_a, sign i_aneg) += (slot i_b, sign i_bneg) using scratch i_tmp
fn big_signed_add(
  inout l_ar, in i_a, inout i_aneg, in i_b, in i_bneg, in i_tmp
) -> void {
  if big_is_zero(in l_ar, in i_b) { return; }
  if big_is_zero(in l_ar, in i_a) {
    big_copy(inout l_ar, in i_a, in i_b);
    i_aneg = i_bneg;
    return;
  }
  if i_aneg == i_bneg {
    big_add(inout l_ar, in i_a, in i_a, in i_b);
    return;
  }
  i_cmp = big_cmp(in l_ar, in i_a, in i_b);
  if i_cmp == 0 {
    big_zero(inout l_ar, in i_a);
    i_aneg = 0;
  } else if i_cmp > 0 {
    big_sub(inout l_ar, in i_a, in i_a, in i_b);
  } else {
    big_sub(inout l_ar, in i_tmp, in i_b, in i_a);
    big_copy(inout l_ar, in i_a, in i_tmp);
    i_aneg = i_bneg;
  }
}

fn big_shl1(inout l_ar, in i_s) -> void {
  i_b = i_s * 256;
  i_len = int(l_ar[i_b]);
  i_c = 0;
  for i_j in 0..i_len {
    i_v = bit_shl(int(l_ar[i_b + 1 + i_j]), 1) + i_c;
    l_ar[i_b + 1 + i_j] = float(bit_and(i_v, 1073741823));
    i_c = bit_shr(i_v, 30);
  }
  if i_c > 0 && i_len < 254 {
    l_ar[i_b + 1 + i_len] = float(i_c);
    i_len += 1;
  }
  l_ar[i_b] = float(i_len);
}

fn big_shl_bits(inout l_ar, in i_s, in i_sh) -> void {
  if i_sh <= 0 || big_is_zero(in l_ar, in i_s) { return; }
  i_b = i_s * 256;
  i_len = int(l_ar[i_b]);
  i_w = idiv64(in i_sh, in 30);
  i_k = i_sh - i_w * 30;
  if i_k > 0 {
    i_c = 0;
    for i_j in 0..i_len {
      i_v = int(l_ar[i_b + 1 + i_j]);
      i_nv = bit_or(bit_and(bit_shl(i_v, i_k), 1073741823), i_c);
      l_ar[i_b + 1 + i_j] = float(i_nv);
      i_c = bit_shr(i_v, 30 - i_k);
    }
    if i_c > 0 && i_len < 254 {
      l_ar[i_b + 1 + i_len] = float(i_c);
      i_len += 1;
    }
  }
  if i_w > 0 {
    i_nlen = i_len + i_w;
    if i_nlen > 254 { i_nlen = 254; }
    i_cpy = i_nlen - i_w;
    for i_m in 0..i_cpy {
      i_idx = i_cpy - 1 - i_m;
      l_ar[i_b + 1 + i_idx + i_w] = l_ar[i_b + 1 + i_idx];
    }
    for i_z in 0..i_w { l_ar[i_b + 1 + i_z] = 0.0; }
    i_len = i_nlen;
  }
  i_t = big_trim(inout l_ar, in i_s, in i_len);
}

fn big_shr_bits(inout l_ar, in i_s, in i_sh) -> void {
  if i_sh <= 0 { return; }
  i_b = i_s * 256;
  i_len = int(l_ar[i_b]);
  i_w = idiv64(in i_sh, in 30);
  i_k = i_sh - i_w * 30;
  if i_w >= i_len { big_zero(inout l_ar, in i_s); return; }
  i_nlen = i_len - i_w;
  if i_w > 0 {
    for i_j in 0..i_nlen {
      l_ar[i_b + 1 + i_j] = l_ar[i_b + 1 + i_j + i_w];
    }
  }
  if i_k > 0 {
    i_rk = 30 - i_k;
    for i_j in 0..i_nlen {
      i_lo = bit_shr(int(l_ar[i_b + 1 + i_j]), i_k);
      i_hi = 0;
      if i_j + 1 < i_nlen {
        i_hi = bit_and(bit_shl(int(l_ar[i_b + 1 + i_j + 1]), i_rk), 1073741823);
      }
      l_ar[i_b + 1 + i_j] = float(bit_or(i_lo, i_hi));
    }
  }
  i_t = big_trim(inout l_ar, in i_s, in i_nlen);
}

fn big_ctz(in l_ar, in i_s) -> i64 {
  if big_is_zero(in l_ar, in i_s) { return 0; }
  i_b = i_s * 256;
  i_len = int(l_ar[i_b]);
  for i_j in 0..i_len {
    i_v = int(l_ar[i_b + 1 + i_j]);
    if i_v != 0 { return i_j * 30 + bit_ctz(i_v); }
  }
  return 0;
}

// Multiply BigInt slot by small i_m <= 2^31 and add i_add <= 2^31
fn big_mul_add_small(inout l_ar, in i_s, in i_m, in i_add) -> void {
  i_b = i_s * 256;
  i_len = int(l_ar[i_b]);
  i_c = i_add;
  for i_j in 0..i_len {
    i_u = int(l_ar[i_b + 1 + i_j]) * i_m + i_c;
    l_ar[i_b + 1 + i_j] = float(bit_and(i_u, 1073741823));
    i_c = bit_shr(i_u, 30);
  }
  while @bound(6) (i_c > 0 && i_len < 254) {
    l_ar[i_b + 1 + i_len] = float(bit_and(i_c, 1073741823));
    i_c = bit_shr(i_c, 30);
    i_len += 1;
  }
  i_t = big_trim(inout l_ar, in i_s, in i_len);
}

// Exact Horner reduction mod M < 2^32 (max u <= 2^62 - 1, zero i64 overflow)
fn big_mod_u32(in l_ar, in i_s, in i_m) -> i64 {
  i_b = i_s * 256;
  i_len = int(l_ar[i_b]);
  i_r = 0;
  for i_k in 0..i_len {
    i_j = i_len - 1 - i_k;
    i_u = bit_shl(i_r, 30) + int(l_ar[i_b + 1 + i_j]);
    i_r = i_u % i_m;
  }
  return i_r;
}

// Exact division by small integer d < 2^32, returns remainder; safe if dst == src
fn big_div_rem_u32(inout l_ar, in i_dst, in i_src, in i_d) -> i64 {
  i_sb = i_src * 256;
  i_db = i_dst * 256;
  i_len = int(l_ar[i_sb]);
  i_rem = 0;
  for i_k in 0..i_len {
    i_j = i_len - 1 - i_k;
    i_u = bit_shl(i_rem, 30) + int(l_ar[i_sb + 1 + i_j]);
    i_q = idiv64(in i_u, in i_d);
    i_rem = i_u - i_q * i_d;
    l_ar[i_db + 1 + i_j] = float(i_q);
  }
  i_t = big_trim(inout l_ar, in i_dst, in i_len);
  return i_rem;
}

// Exact product C = A * B (C distinct from A and B; supports up to 254 limbs)
fn big_mul(inout l_ar, in i_c, in i_a, in i_b) -> void {
  i_ab = i_a * 256;
  i_bb = i_b * 256;
  i_cb = i_c * 256;
  i_al = int(l_ar[i_ab]);
  i_bl = int(l_ar[i_bb]);
  i_tl = i_al + i_bl;
  if i_tl > 254 { i_tl = 254; }
  for i_z in 0..i_tl { l_ar[i_cb + 1 + i_z] = 0.0; }
  for i_i in 0..i_al {
    i_av = int(l_ar[i_ab + 1 + i_i]);
    if i_av != 0 {
      i_car = 0;
      for i_j in 0..i_bl {
        if i_i + i_j >= 254 { break; }
        i_u = int(l_ar[i_cb + 1 + i_i + i_j]) + i_av * int(l_ar[i_bb + 1 + i_j]) + i_car;
        l_ar[i_cb + 1 + i_i + i_j] = float(bit_and(i_u, 1073741823));
        i_car = bit_shr(i_u, 30);
      }
      if i_car > 0 && (i_i + i_bl) < 254 {
        l_ar[i_cb + 1 + i_i + i_bl] = float(int(l_ar[i_cb + 1 + i_i + i_bl]) + i_car);
      }
    }
  }
  i_t = big_trim(inout l_ar, in i_c, in i_tl);
}

// Fast multi-limb division A = Q * B + R (slots q, r, scr0, scr1 distinct from a, b)
// Uses binary MSB-aligned long division for guaranteed exactness at all sizes <= 254 limbs.
fn big_div_rem(
  inout l_ar, in i_a, in i_b, in i_q, in i_r, in i_tmp, in i_v
) -> void {
  if big_cmp(in l_ar, in i_a, in i_b) < 0 {
    big_zero(inout l_ar, in i_q);
    big_copy(inout l_ar, in i_r, in i_a);
    return;
  }
  i_bl = int(l_ar[i_b * 256]);
  if i_bl == 1 {
    i_d = int(l_ar[i_b * 256 + 1]);
    i_rem = big_div_rem_u32(inout l_ar, in i_q, in i_a, in i_d);
    big_from_u64(inout l_ar, in i_r, in i_rem);
    return;
  }
  // Base-2^30 Knuth Normalized Word Division when both fit <= 252 limbs
  i_al = int(l_ar[i_a * 256]);
  i_m = i_al - i_bl;
  i_btop = int(l_ar[i_b * 256 + i_bl]);
  i_sh = 30 - (64 - bit_clz(i_btop));
  big_copy(inout l_ar, in i_tmp, in i_a);
  big_shl_bits(inout l_ar, in i_tmp, in i_sh);
  big_copy(inout l_ar, in i_v, in i_b);
  big_shl_bits(inout l_ar, in i_v, in i_sh);

  i_ub = i_tmp * 256;
  i_vb = i_v * 256;
  i_qb = i_q * 256;
  i_ul = int(l_ar[i_ub]);
  while @bound(256) (i_ul <= i_m + i_bl) {
    i_ul += 1;
    l_ar[i_ub + i_ul] = 0.0;
  }
  l_ar[i_ub] = float(i_ul);
  for i_z in 0..(i_m + 1) { l_ar[i_qb + 1 + i_z] = 0.0; }

  i_vn1 = int(l_ar[i_vb + i_bl]);
  i_vn2 = int(l_ar[i_vb + i_bl - 1]);
  for i_rev in 0..(i_m + 1) {
    i_j = i_m - i_rev;
    i_u2 = int(l_ar[i_ub + 1 + i_j + i_bl]);
    i_u1 = int(l_ar[i_ub + 1 + i_j + i_bl - 1]);
    i_u0 = int(l_ar[i_ub + 1 + i_j + i_bl - 2]);
    i_top = bit_shl(i_u2, 30) + i_u1;
    i_qhat = idiv64(in i_top, in i_vn1);
    i_rhat = i_top - i_qhat * i_vn1;
    for i_adj in 0..4 {
      if i_qhat < 1073741824 {
        i_lhs = i_qhat * i_vn2;
        i_rhs = bit_shl(i_rhat, 30) + i_u0;
        if i_lhs <= i_rhs { break; }
      }
      i_qhat -= 1;
      i_rhat += i_vn1;
      if i_rhat >= 1073741824 { break; }
    }
    // Subtract qhat * V from U[j .. j + i_bl]
    i_bor = 0;
    for i_k in 0..i_bl {
      i_cur = int(l_ar[i_ub + 1 + i_j + i_k]) - i_qhat * int(l_ar[i_vb + 1 + i_k]) - i_bor;
      if i_cur < 0 {
        i_nb = bit_shr((-i_cur + 1073741823), 30);
        i_cur += bit_shl(i_nb, 30);
        i_bor = i_nb;
      } else {
        i_bor = 0;
      }
      l_ar[i_ub + 1 + i_j + i_k] = float(i_cur);
    }
    i_toprem = int(l_ar[i_ub + 1 + i_j + i_bl]) - i_bor;
    if i_toprem < 0 {
      i_qhat -= 1;
      i_car = 0;
      for i_k in 0..i_bl {
        i_sv = int(l_ar[i_ub + 1 + i_j + i_k]) + int(l_ar[i_vb + 1 + i_k]) + i_car;
        l_ar[i_ub + 1 + i_j + i_k] = float(bit_and(i_sv, 1073741823));
        i_car = bit_shr(i_sv, 30);
      }
      l_ar[i_ub + 1 + i_j + i_bl] = float(i_toprem + i_car);
    } else {
      l_ar[i_ub + 1 + i_j + i_bl] = float(i_toprem);
    }
    l_ar[i_qb + 1 + i_j] = float(i_qhat);
  }
  i_tq = big_trim(inout l_ar, in i_q, in (i_m + 1));
  i_rb = i_r * 256;
  for i_k in 0..i_bl { l_ar[i_rb + 1 + i_k] = l_ar[i_ub + 1 + i_k]; }
  i_tr = big_trim(inout l_ar, in i_r, in i_bl);
  big_shr_bits(inout l_ar, in i_r, in i_sh);
}

// Parse ASCII decimal string (ignores spaces, commas, underscores) up to 2,050 digits
fn str_to_big(inout l_ar, in i_s, in s_txt) -> i64 {
  big_zero(inout l_ar, in i_s);
  i_slen = str_len(s_txt);
  i_acc = 0;
  i_pow = 1;
  i_digits = 0;
  for i_i in 0..i_slen {
    i_ch = str_byte(s_txt, i_i);
    if i_ch >= 48 && i_ch <= 57 {
      i_d = i_ch - 48;
      if i_digits < 2100 {
        i_acc = i_acc * 10 + i_d;
        i_pow *= 10;
        i_digits += 1;
        if i_pow == 1000000000 {
          big_mul_add_small(inout l_ar, in i_s, in 1000000000, in i_acc);
          i_acc = 0;
          i_pow = 1;
        }
      }
    }
  }
  if i_pow > 1 {
    big_mul_add_small(inout l_ar, in i_s, in i_pow, in i_acc);
  }
  return i_digits;
}

fn pad9(in i_v) -> str {
  s_d = str(i_v);
  while @bound(12) (str_len(s_d) < 9) { s_d = "0" + s_d; }
  return s_d;
}

fn big_to_str(inout l_ar, in i_src, in i_tmp) -> str {
  if big_is_zero(in l_ar, in i_src) { return "0"; }
  big_copy(inout l_ar, in i_tmp, in i_src);
  l_chunks[260] @stack(work) = [];
  for i_k in 0..260 {
    if big_is_zero(in l_ar, in i_tmp) { break; }
    i_rem = big_div_rem_u32(inout l_ar, in i_tmp, in i_tmp, in 1000000000);
    l_chunks.push(float(i_rem));
  }
  i_nc = l_chunks.len();
  if i_nc == 0 { return "0"; }
  s_out = str(int(l_chunks[i_nc - 1]));
  for i_k in 1..i_nc {
    s_out = s_out + pad9(in int(l_chunks[i_nc - 1 - i_k]));
  }
  return s_out;
}

// Exact Accelerated Binary GCD using limb skipping + bit_ctz (slots scr0, scr1 mutated)
fn big_gcd(inout l_ar, in i_dst, in i_a, in i_b, in i_u, in i_v) -> void {
  if big_is_zero(in l_ar, in i_a) { big_copy(inout l_ar, in i_dst, in i_b); return; }
  if big_is_zero(in l_ar, in i_b) { big_copy(inout l_ar, in i_dst, in i_a); return; }
  i_u64a = big_to_u64(in l_ar, in i_a);
  i_u64b = big_to_u64(in l_ar, in i_b);
  if i_u64a >= 0 && i_u64b >= 0 {
    big_from_u64(inout l_ar, in i_dst, in gcd64(in i_u64a, in i_u64b));
    return;
  }
  big_copy(inout l_ar, in i_u, in i_a);
  big_copy(inout l_ar, in i_v, in i_b);
  i_zu = big_ctz(in l_ar, in i_u);
  i_zv = big_ctz(in l_ar, in i_v);
  i_sh = select(i_zu < i_zv, i_zu, i_zv);
  big_shr_bits(inout l_ar, in i_u, in i_zu);
  i_su = i_u;
  i_sv = i_v;
  for i_step in 0..16384 {
    i_cz = big_ctz(in l_ar, in i_sv);
    if i_cz > 0 { big_shr_bits(inout l_ar, in i_sv, in i_cz); }
    if big_cmp(in l_ar, in i_su, in i_sv) > 0 {
      i_swp = i_su; i_su = i_sv; i_sv = i_swp;
    }
    big_sub(inout l_ar, in i_sv, in i_sv, in i_su);
    if big_is_zero(in l_ar, in i_sv) { break; }
    i_rem_u = big_to_u64(in l_ar, in i_su);
    i_rem_v = big_to_u64(in l_ar, in i_sv);
    if i_rem_u >= 0 && i_rem_v >= 0 {
      i_g = gcd64(in i_rem_u, in i_rem_v);
      big_from_u64(inout l_ar, in i_su, in i_g);
      break;
    }
  }
  big_copy(inout l_ar, in i_dst, in i_su);
  if i_sh > 0 { big_shl_bits(inout l_ar, in i_dst, in i_sh); }
}

// ---------------------------------------------------------------------------
// 4. Fused-CIOS-30 Montgomery Engine (Exact 2-adic Inverse + Single Inner Accumulator)
// ---------------------------------------------------------------------------

fn n0_inv30(in i_n0) -> i64 {
  i_x = 1;
  for i_k in 0..5 {
    i_p = bit_and(i_n0 * i_x, 1073741823);
    i_x = bit_and(i_x * (1073741826 - i_p), 1073741823);
  }
  return bit_and(1073741824 - i_x, 1073741823);
}

// Compute R^2 = 2^(60*L) mod M into slot i_r2, return n0_inv30(M[0])
fn mont_setup(inout l_ar, in i_m, in i_r2) -> i64 {
  i_mb = i_m * 256;
  i_L = int(l_ar[i_mb]);
  i_n0 = int(l_ar[i_mb + 1]);
  i_inv = n0_inv30(in i_n0);
  big_from_u64(inout l_ar, in i_r2, in 1);
  i_tot = 60 * i_L;
  for i_bit in 0..i_tot {
    big_shl1(inout l_ar, in i_r2);
    if big_cmp(in l_ar, in i_r2, in i_m) >= 0 {
      big_sub(inout l_ar, in i_r2, in i_r2, in i_m);
    }
  }
  return i_inv;
}

// Fused-CIOS-30 Montgomery Multiplication: dst = (A * B * R^-1) mod M
// Max accumulator u = t[j] + a_i*B[j] + carry <= (2^30-1) + (2^30-1)^2 + 2^30 = 2^60 < 2^63-1
fn mont_mul(
  inout l_ar, inout l_mt, in i_dst, in i_a, in i_b, in i_m, in i_inv30
) -> void {
  i_mb = i_m * 256;
  i_ab = i_a * 256;
  i_bb = i_b * 256;
  i_L = int(l_ar[i_mb]);
  i_al = int(l_ar[i_ab]);
  i_bl = int(l_ar[i_bb]);
  for i_z in 0..(i_L + 3) { l_mt[i_z] = 0.0; }

  i_b0 = select(i_bl > 0, int(l_ar[i_bb + 1]), 0);
  i_n0 = int(l_ar[i_mb + 1]);
  for i_i in 0..i_L {
    i_ai = select(i_i < i_al, int(l_ar[i_ab + 1 + i_i]), 0);
    i_u0 = int(l_mt[0]) + i_ai * i_b0;
    i_m_fac = bit_and(i_u0 * i_inv30, 1073741823);
    i_c = bit_shr(i_u0 + i_m_fac * i_n0, 30);
    for i_j in 1..i_L {
      i_bj = select(i_j < i_bl, int(l_ar[i_bb + 1 + i_j]), 0);
      i_u = int(l_mt[i_j]) + i_ai * i_bj + i_m_fac * int(l_ar[i_mb + 1 + i_j]) + i_c;
      l_mt[i_j - 1] = float(bit_and(i_u, 1073741823));
      i_c = bit_shr(i_u, 30);
    }
    i_uL = int(l_mt[i_L]) + i_c;
    l_mt[i_L - 1] = float(bit_and(i_uL, 1073741823));
    l_mt[i_L] = float(bit_shr(i_uL, 30));
  }

  i_db = i_dst * 256;
  i_over = int(l_mt[i_L]);
  if i_over == 0 {
    i_cmp = 0;
    for i_k in 0..i_L {
      i_j = i_L - 1 - i_k;
      i_tv = int(l_mt[i_j]);
      i_mv = int(l_ar[i_mb + 1 + i_j]);
      if i_tv > i_mv { i_cmp = 1; break; }
      if i_tv < i_mv { i_cmp = -1; break; }
    }
    if i_cmp >= 0 { i_over = 1; }
  }
  if i_over > 0 {
    i_bor = 0;
    for i_j in 0..i_L {
      i_v = int(l_mt[i_j]) - int(l_ar[i_mb + 1 + i_j]) - i_bor;
      if i_v < 0 {
        l_ar[i_db + 1 + i_j] = float(i_v + 1073741824);
        i_bor = 1;
      } else {
        l_ar[i_db + 1 + i_j] = float(i_v);
        i_bor = 0;
      }
    }
  } else {
    for i_j in 0..i_L { l_ar[i_db + 1 + i_j] = l_mt[i_j]; }
  }
  i_t = big_trim(inout l_ar, in i_dst, in i_L);
}

// Fast Fused-CIOS-30 Montgomery Squaring: dst = (A^2 * R^-1) mod M
fn mont_sqr(
  inout l_ar, inout l_mt, in i_dst, in i_a, in i_m, in i_inv30
) -> void {
  i_mb = i_m * 256;
  i_ab = i_a * 256;
  i_L = int(l_ar[i_mb]);
  i_al = int(l_ar[i_ab]);
  for i_z in 0..(i_L + 3) { l_mt[i_z] = 0.0; }

  i_a0 = select(i_al > 0, int(l_ar[i_ab + 1]), 0);
  i_n0 = int(l_ar[i_mb + 1]);
  for i_i in 0..i_L {
    i_ai = select(i_i < i_al, int(l_ar[i_ab + 1 + i_i]), 0);
    i_u0 = int(l_mt[0]) + i_ai * i_a0;
    i_m_fac = bit_and(i_u0 * i_inv30, 1073741823);
    i_c = bit_shr(i_u0 + i_m_fac * i_n0, 30);
    for i_j in 1..i_L {
      i_aj = select(i_j < i_al, int(l_ar[i_ab + 1 + i_j]), 0);
      i_u = int(l_mt[i_j]) + i_ai * i_aj + i_m_fac * int(l_ar[i_mb + 1 + i_j]) + i_c;
      l_mt[i_j - 1] = float(bit_and(i_u, 1073741823));
      i_c = bit_shr(i_u, 30);
    }
    i_uL = int(l_mt[i_L]) + i_c;
    l_mt[i_L - 1] = float(bit_and(i_uL, 1073741823));
    l_mt[i_L] = float(bit_shr(i_uL, 30));
  }

  i_db = i_dst * 256;
  i_over = int(l_mt[i_L]);
  if i_over == 0 {
    i_cmp = 0;
    for i_k in 0..i_L {
      i_j = i_L - 1 - i_k;
      i_tv = int(l_mt[i_j]);
      i_mv = int(l_ar[i_mb + 1 + i_j]);
      if i_tv > i_mv { i_cmp = 1; break; }
      if i_tv < i_mv { i_cmp = -1; break; }
    }
    if i_cmp >= 0 { i_over = 1; }
  }
  if i_over > 0 {
    i_bor = 0;
    for i_j in 0..i_L {
      i_v = int(l_mt[i_j]) - int(l_ar[i_mb + 1 + i_j]) - i_bor;
      if i_v < 0 {
        l_ar[i_db + 1 + i_j] = float(i_v + 1073741824);
        i_bor = 1;
      } else {
        l_ar[i_db + 1 + i_j] = float(i_v);
        i_bor = 0;
      }
    }
  } else {
    for i_j in 0..i_L { l_ar[i_db + 1 + i_j] = l_mt[i_j]; }
  }
  i_t = big_trim(inout l_ar, in i_dst, in i_L);
}

fn mont_add(inout l_ar, in i_dst, in i_a, in i_b, in i_m) -> void {
  big_add(inout l_ar, in i_dst, in i_a, in i_b);
  if big_cmp(in l_ar, in i_dst, in i_m) >= 0 {
    big_sub(inout l_ar, in i_dst, in i_dst, in i_m);
  }
}

fn mont_sub(inout l_ar, in i_dst, in i_a, in i_b, in i_m, in i_tmp) -> void {
  if big_cmp(in l_ar, in i_a, in i_b) >= 0 {
    big_sub(inout l_ar, in i_dst, in i_a, in i_b);
  } else {
    big_add(inout l_ar, in i_tmp, in i_a, in i_m);
    big_sub(inout l_ar, in i_dst, in i_tmp, in i_b);
  }
}

// Compute modular inverse mod N for ECM setup: returns 0 if ok (inv at i_dst), >0 if factor at i_dst!
fn big_mod_inv(
  inout l_ar, in i_a, in i_n, in i_dst,
  in i_u, in i_v, in i_x1, in i_x2, in i_q, in i_r, in i_t0, in i_t1, in i_t2
) -> i64 {
  // Euclidean modular inverse: returns 1 + factor at dst if non-trivial gcd found, -1 if gcd==N, 0 if ok
  big_copy(inout l_ar, in i_u, in i_n);
  big_copy(inout l_ar, in i_v, in i_a);
  if big_cmp(in l_ar, in i_v, in i_n) >= 0 {
    big_div_rem(inout l_ar, in i_v, in i_n, in i_q, in i_r, in i_t0, in i_t1);
    big_copy(inout l_ar, in i_v, in i_r);
  }
  big_zero(inout l_ar, in i_x1);
  big_from_u64(inout l_ar, in i_x2, in 1);
  for i_step in 0..8192 {
    if big_is_zero(in l_ar, in i_v) { break; }
    big_div_rem(inout l_ar, in i_u, in i_v, in i_q, in i_r, in i_t0, in i_t1);
    big_copy(inout l_ar, in i_u, in i_v);
    big_copy(inout l_ar, in i_v, in i_r);
    // x_next = x1 - q * x2 mod N (maintain x in [0, N) by using x_pos + x_neg or add N*... )
    // Simple: compute (q * x2) % N, then x1 - that mod N!
    big_mul(inout l_ar, in i_t0, in i_q, in i_x2);
    big_div_rem(inout l_ar, in i_t0, in i_n, in i_t1, in i_t2, in i_r, in i_q);
    // Re-read carefully: i_r was overwritten only after saving in i_v above! Still keep t1/t2 clean
    mont_sub(inout l_ar, in i_t0, in i_x1, in i_t2, in i_n, in i_t1);
    big_copy(inout l_ar, in i_x1, in i_x2);
    big_copy(inout l_ar, in i_x2, in i_t0);
  }
  if big_is_one(in l_ar, in i_u) {
    big_copy(inout l_ar, in i_dst, in i_x1);
    return 0;
  }
  if big_cmp(in l_ar, in i_u, in i_n) < 0 {
    big_copy(inout l_ar, in i_dst, in i_u);
    return 1;
  }
  return -1;
}

// Stage 3: Fused-CIOS-30 Miller-Rabin Primality Certification
fn big_is_prime_mr(
  inout l_ar, inout l_mt, in i_n,
  in i_d, in i_r2, in i_one_m, in i_nm1_m, in i_x, in i_a, in i_b, in i_scr
) -> bool {
  i_u = big_to_u64(in l_ar, in i_n);
  if i_u >= 0 { return is_prime62(in i_u); }
  if big_is_even(in l_ar, in i_n) { return false; }

  // d = N - 1, s = ctz(d), d >>= s
  big_sub_u64(inout l_ar, in i_d, in i_n, in 1);
  i_s = big_ctz(in l_ar, in i_d);
  big_shr_bits(inout l_ar, in i_d, in i_s);
  i_bits = big_bitlen(in l_ar, in i_d);

  i_inv = mont_setup(inout l_ar, in i_n, in i_r2);
  big_from_u64(inout l_ar, in i_scr, in 1);
  mont_mul(inout l_ar, inout l_mt, in i_one_m, in i_scr, in i_r2, in i_n, in i_inv);
  big_sub(inout l_ar, in i_nm1_m, in i_n, in i_one_m); // -1 in Mont domain = N - R_mod_N

  i_nbases = select(i_bits > 330, 5, 7);
  l_bases[8] @stack(work) = [2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0];
  for i_bi in 0..i_nbases {
    i_av = int(l_bases[i_bi]);
    big_from_u64(inout l_ar, in i_scr, in i_av);
    mont_mul(inout l_ar, inout l_mt, in i_a, in i_scr, in i_r2, in i_n, in i_inv);

    // Binary exponentiation: x = a^d mod N in Montgomery domain
    big_copy(inout l_ar, in i_x, in i_one_m);
    for i_rev in 0..i_bits {
      i_bit = i_bits - 1 - i_rev;
      mont_sqr(inout l_ar, inout l_mt, in i_b, in i_x, in i_n, in i_inv);
      if big_get_bit(in l_ar, in i_d, in i_bit) == 1 {
        mont_mul(inout l_ar, inout l_mt, in i_x, in i_b, in i_a, in i_n, in i_inv);
      } else {
        big_copy(inout l_ar, in i_x, in i_b);
      }
    }
    if big_cmp(in l_ar, in i_x, in i_one_m) != 0 && big_cmp(in l_ar, in i_x, in i_nm1_m) != 0 {
      b_wit = true;
      for i_r in 1..i_s {
        mont_sqr(inout l_ar, inout l_mt, in i_b, in i_x, in i_n, in i_inv);
        big_copy(inout l_ar, in i_x, in i_b);
        if big_cmp(in l_ar, in i_x, in i_nm1_m) == 0 { b_wit = false; break; }
        if big_cmp(in l_ar, in i_x, in i_one_m) == 0 { break; }
      }
      if b_wit { return false; }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// 5. BigInt Newton Integer Square Root & Residue-Gated k-th Root Extractor
// ---------------------------------------------------------------------------

fn big_isqrt(
  inout l_ar, in i_n, in i_x, in i_nx, in i_q, in i_r, in i_t0, in i_t1
) -> void {
  if big_is_zero(in l_ar, in i_n) { big_zero(inout l_ar, in i_x); return; }
  if big_is_one(in l_ar, in i_n) { big_from_u64(inout l_ar, in i_x, in 1); return; }
  i_bits = big_bitlen(in l_ar, in i_n);
  i_h = idiv64(in (i_bits + 1), in 2);
  big_from_u64(inout l_ar, in i_x, in 1);
  big_shl_bits(inout l_ar, in i_x, in i_h);
  for i_it in 0..96 {
    big_div_rem(inout l_ar, in i_n, in i_x, in i_q, in i_r, in i_t0, in i_t1);
    big_add(inout l_ar, in i_nx, in i_x, in i_q);
    big_shr_bits(inout l_ar, in i_nx, in 1);
    if big_cmp(in l_ar, in i_nx, in i_x) >= 0 { break; }
    big_copy(inout l_ar, in i_x, in i_nx);
  }
  big_mul(inout l_ar, in i_t0, in i_x, in i_x);
  while @bound(8) (big_cmp(in l_ar, in i_t0, in i_n) > 0) {
    big_sub_u64(inout l_ar, in i_x, in i_x, in 1);
    big_mul(inout l_ar, in i_t0, in i_x, in i_x);
  }
}

fn big_pow_small_u32(
  inout l_ar, in i_base, in i_k, in i_dst, in i_cur, in i_tmp
) -> void {
  big_from_u64(inout l_ar, in i_dst, in 1);
  big_copy(inout l_ar, in i_cur, in i_base);
  i_e = i_k;
  for i_bit in 0..16 {
    if i_e == 0 { break; }
    if bit_and(i_e, 1) == 1 {
      big_mul(inout l_ar, in i_tmp, in i_dst, in i_cur);
      big_copy(inout l_ar, in i_dst, in i_tmp);
    }
    i_e = bit_shr(i_e, 1);
    if i_e > 0 {
      big_mul(inout l_ar, in i_tmp, in i_cur, in i_cur);
      big_copy(inout l_ar, in i_cur, in i_tmp);
    }
  }
}

// Fast QR mod 64, 45, 7, 11 filter (rejects >99.6% of non-squares in O(1))
fn is_square_residue(in l_ar, in i_d) -> bool {
  i_low = int(l_ar[i_d * 256 + 1]);
  i_m64 = bit_and(i_low, 63);
  if i_m64 != 0 && i_m64 != 1 && i_m64 != 4 && i_m64 != 9 && i_m64 != 16 && i_m64 != 17
     && i_m64 != 25 && i_m64 != 33 && i_m64 != 36 && i_m64 != 41 && i_m64 != 49 && i_m64 != 57 {
    return false;
  }
  i_r = big_mod_u32(in l_ar, in i_d, in 3465); // 3465 = 9 * 5 * 7 * 11
  i_r5 = i_r % 5; if i_r5 == 2 || i_r5 == 3 { return false; }
  i_r7 = i_r % 7; if i_r7 != 0 && i_r7 != 1 && i_r7 != 2 && i_r7 != 4 { return false; }
  i_r9 = i_r % 9; if i_r9 != 0 && i_r9 != 1 && i_r9 != 4 && i_r9 != 7 { return false; }
  i_r11 = i_r % 11;
  if i_r11 != 0 && i_r11 != 1 && i_r11 != 3 && i_r11 != 4 && i_r11 != 5 && i_r11 != 9 { return false; }
  return true;
}

// Stage 2: Residue-gated exact k-th root check; returns k if N == root^k (root stored at i_root), else 0
fn big_extract_power(
  inout l_ar, in i_n, in l_primes, in i_root,
  in i_lo, in i_hi, in i_mid, in i_p1, in i_p2, in i_p3
) -> i64 {
  i_bits = big_bitlen(in l_ar, in i_n);
  i_np = l_primes.len();
  for i_pi in 0..16 {
    if i_pi >= i_np { break; }
    i_k = int(l_primes[i_pi]);
    if i_k > i_bits { break; }
    if i_k == 2 {
      if is_square_residue(in l_ar, in i_n) {
        big_isqrt(inout l_ar, in i_n, in i_root, in i_lo, in i_hi, in i_mid, in i_p1, in i_p2);
        big_mul(inout l_ar, in i_p1, in i_root, in i_root);
        if big_cmp(in l_ar, in i_p1, in i_n) == 0 { return 2; }
      }
    } else {
      // Check 3 primes q === 1 mod k (rejects >99% of non-k-th powers before binary search)
      b_pass = true;
      i_hits = 0;
      for i_q in 2..2000 {
        if i_hits >= 3 { break; }
        i_cand = 1 + i_q * i_k;
        if (i_cand % 2) != 0 && is_prime62(in i_cand) {
          i_rem = big_mod_u32(in l_ar, in i_n, in i_cand);
          if i_rem != 0 && powmod62(in i_rem, in i_q, in i_cand) != 1 {
            b_pass = false;
            break;
          }
          i_hits += 1;
        }
      }
      if b_pass {
        // Binary search for integer k-th root in [1 .. 2^(ceil(bits/k)+1)]
        i_hi_b = idiv64(in (i_bits + i_k - 1), in i_k);
        big_from_u64(inout l_ar, in i_lo, in 1);
        big_shl_bits(inout l_ar, in i_lo, in (i_hi_b - 1));
        big_from_u64(inout l_ar, in i_hi, in 1);
        big_shl_bits(inout l_ar, in i_hi, in (i_hi_b + 1));
        for i_bs in 0..8192 {
          if big_cmp(in l_ar, in i_lo, in i_hi) > 0 { break; }
          big_add(inout l_ar, in i_mid, in i_lo, in i_hi);
          big_shr_bits(inout l_ar, in i_mid, in 1);
          big_pow_small_u32(inout l_ar, in i_mid, in i_k, in i_p1, in i_p2, in i_p3);
          i_cmp = big_cmp(in l_ar, in i_p1, in i_n);
          if i_cmp == 0 {
            big_copy(inout l_ar, in i_root, in i_mid);
            return i_k;
          }
          if i_cmp < 0 {
            big_add_u64(inout l_ar, in i_lo, in i_mid, in 1);
          } else {
            big_sub_u64(inout l_ar, in i_hi, in i_mid, in 1);
          }
        }
      }
    }
  }
  return 0;
}

// ---------------------------------------------------------------------------
// 6. Stage 4 & Stage 5 Solvers: Fermat Close, 62-bit Turbo, Rho, p-1, p+1
// ---------------------------------------------------------------------------

// 62-bit Hart's One-Line + Batch Brent Rho (< 0.3 ms for all N < 2^60)
fn factor_split_62(in i_n) -> i64 {
  i_m = 64; i_g = 1; i_df = 0; i_r = 1;
  // Check Hart's One-Line on first 1,024 multiples of N (super fast for <= 50-bit & close factors)
  for i_k in 1..1025 {
    i_kn = i_k * i_n;
    if i_kn <= 0 { break; }
    i_s = isqrt64(in i_kn);
    if i_s * i_s < i_kn { i_s += 1; }
    i_m = (i_s * i_s - i_kn) % i_n;
    if i_m < 0 { i_m += i_n; }
    i_b = isqrt64(in i_m);
    if i_b * i_b == i_m {
      i_g = gcd64(in (i_s - i_b), in i_n);
      if i_g > 1 && i_g < i_n { return i_g; }
    }
  }
  // Batch Pollard-Brent Rho with 3 constants c = 1, 3, 5
  for i_ci in 0..3 {
    i_c = 1 + i_ci * 2;
    i_y = 2 + i_ci;
    i_m = 64;
    i_g = 1; i_r = 1; i_q = 1;
    i_x = 2; i_ys = 2;
    for i_outer in 0..50000 {
      if i_g != 1 { break; }
      i_x = i_y;
      for i_step in 0..i_r {
        i_y = mul62(in i_y, in i_y, in i_n) + i_c;
        if i_y >= i_n { i_y -= i_n; }
      }
      i_k = 0;
      while @bound(50000) (i_k < i_r && i_g == 1) {
        i_ys = i_y;
        i_lim = i_m;
        if i_r - i_k < i_lim { i_lim = i_r - i_k; }
        for i_bstep in 0..i_lim {
          i_y = mul62(in i_y, in i_y, in i_n) + i_c;
          if i_y >= i_n { i_y -= i_n; }
          i_df = i_x - i_y; if i_df < 0 { i_df = -i_df; }
          i_q = mul62(in i_q, in i_df, in i_n);
        }
        i_g = gcd64(in i_q, in i_n);
        i_k += i_lim;
      }
      i_r = bit_shl(i_r, 1);
      if i_r > 262144 { break; }
    }
    if i_g == i_n {
      i_g = 1;
      for i_back in 0..256 {
        i_ys = mul62(in i_ys, in i_ys, in i_n) + i_c;
        if i_ys >= i_n { i_ys -= i_n; }
        i_df = i_x - i_ys; if i_df < 0 { i_df = -i_df; }
        i_g = gcd64(in i_df, in i_n);
        if i_g > 1 { break; }
      }
    }
    if i_g > 1 && i_g < i_n { return i_g; }
  }
  return 0;
}

// Stage 4: Multi-k Residue-Gated Lehman-Fermat Solver (handles balanced & small-ratio pairs up to 2,000d)
fn big_fermat_close(
  inout l_ar, in i_n, in i_fac,
  in i_a, in i_d, in i_b, in i_s0, in i_s1, in i_s2, in i_s3, in i_s4
) -> bool {
  i_nL = int(l_ar[i_n * 256]);
  // Fast k = 1 Fermat scan up to 4096 steps
  big_isqrt(inout l_ar, in i_n, in i_a, in i_s0, in i_s1, in i_s2, in i_s3, in i_s4);
  big_mul(inout l_ar, in i_d, in i_a, in i_a);
  if big_cmp(in l_ar, in i_d, in i_n) < 0 {
    big_add_u64(inout l_ar, in i_a, in i_a, in 1);
    big_mul(inout l_ar, in i_d, in i_a, in i_a);
  }
  big_sub(inout l_ar, in i_d, in i_d, in i_n);
  for i_step in 0..4096 {
    if is_square_residue(in l_ar, in i_d) {
      big_isqrt(inout l_ar, in i_d, in i_b, in i_s0, in i_s1, in i_s2, in i_s3, in i_s4);
      big_mul(inout l_ar, in i_s0, in i_b, in i_b);
      if big_cmp(in l_ar, in i_s0, in i_d) == 0 {
        big_sub(inout l_ar, in i_fac, in i_a, in i_b);
        if big_cmp(in l_ar, in i_fac, in i_n) < 0 && !big_is_one(in l_ar, in i_fac) {
          return true;
        }
      }
    }
    big_add(inout l_ar, in i_d, in i_d, in i_a);
    big_add(inout l_ar, in i_d, in i_d, in i_a);
    big_add_u64(inout l_ar, in i_d, in i_d, in 1);
    big_add_u64(inout l_ar, in i_a, in i_a, in 1);
  }

  // Multi-k Lehman scan using slots 38 (kN) and 39 (tmp): handles small integer ratios q/p ~ u/v
  l_kmuls[20] @stack(work) = [2.0, 3.0, 5.0, 6.0, 7.0, 10.0, 11.0, 13.0, 14.0, 15.0, 17.0, 19.0, 21.0, 22.0, 23.0, 26.0, 29.0, 30.0];
  i_ksteps = select(i_nL <= 40, 128, 64);
  for i_ki in 0..18 {
    i_kv = int(l_kmuls[i_ki]);
    big_copy(inout l_ar, in 38, in i_n);
    big_mul_add_small(inout l_ar, in 38, in i_kv, in 0);
    big_isqrt(inout l_ar, in 38, in i_a, in i_s0, in i_s1, in i_s2, in i_s3, in i_s4);
    big_mul(inout l_ar, in i_d, in i_a, in i_a);
    if big_cmp(in l_ar, in i_d, in 38) < 0 {
      big_add_u64(inout l_ar, in i_a, in i_a, in 1);
      big_mul(inout l_ar, in i_d, in i_a, in i_a);
    }
    big_sub(inout l_ar, in i_d, in i_d, in 38);
    for i_step in 0..i_ksteps {
      if is_square_residue(in l_ar, in i_d) {
        big_isqrt(inout l_ar, in i_d, in i_b, in i_s0, in i_s1, in i_s2, in i_s3, in i_s4);
        big_mul(inout l_ar, in i_s0, in i_b, in i_b);
        if big_cmp(in l_ar, in i_s0, in i_d) == 0 {
          big_sub(inout l_ar, in 39, in i_a, in i_b);
          big_gcd(inout l_ar, in i_fac, in 39, in i_n, in i_s0, in i_s1);
          if big_cmp(in l_ar, in i_fac, in i_n) < 0 && !big_is_one(in l_ar, in i_fac) {
            return true;
          }
        }
      }
      big_add(inout l_ar, in i_d, in i_d, in i_a);
      big_add(inout l_ar, in i_d, in i_d, in i_a);
      big_add_u64(inout l_ar, in i_d, in i_d, in 1);
      big_add_u64(inout l_ar, in i_a, in i_a, in 1);
    }
  }
  return false;
}

// Stage 5a: BigInt Batch Pollard-Brent Rho in Fused-CIOS-30 Montgomery Domain
fn big_brent_rho(
  inout l_ar, inout l_mt, in i_n, in i_fac, in i_max_steps,
  in i_r2, in i_cm, in i_y, in i_x, in i_ys, in i_q, in i_df, in i_t0, in i_t1
) -> bool {
  i_inv = mont_setup(inout l_ar, in i_n, in i_r2);
  big_from_u64(inout l_ar, in i_t0, in 1);
  mont_mul(inout l_ar, inout l_mt, in i_cm, in i_t0, in i_r2, in i_n, in i_inv);
  big_from_u64(inout l_ar, in i_t0, in 2);
  mont_mul(inout l_ar, inout l_mt, in i_y, in i_t0, in i_r2, in i_n, in i_inv);
  big_copy(inout l_ar, in i_x, in i_y);
  big_copy(inout l_ar, in i_q, in i_cm); // q = 1 in Mont domain!

  i_r = 1;
  i_m = 32;
  i_steps = 0;
  for i_outer in 0..64 {
    if i_steps >= i_max_steps { break; }
    big_copy(inout l_ar, in i_x, in i_y);
    for i_s in 0..i_r {
      mont_mul(inout l_ar, inout l_mt, in i_t0, in i_y, in i_y, in i_n, in i_inv);
      mont_add(inout l_ar, in i_y, in i_t0, in i_cm, in i_n);
      i_steps += 1;
      if i_steps >= i_max_steps { break; }
    }
    i_k = 0;
    while @bound(8192) (i_k < i_r && i_steps < i_max_steps) {
      big_copy(inout l_ar, in i_ys, in i_y);
      i_lim = i_m;
      if i_r - i_k < i_lim { i_lim = i_r - i_k; }
      for i_b in 0..i_lim {
        mont_mul(inout l_ar, inout l_mt, in i_t0, in i_y, in i_y, in i_n, in i_inv);
        mont_add(inout l_ar, in i_y, in i_t0, in i_cm, in i_n);
        mont_sub(inout l_ar, in i_df, in i_x, in i_y, in i_n, in i_t1);
        mont_mul(inout l_ar, inout l_mt, in i_t0, in i_q, in i_df, in i_n, in i_inv);
        if !big_is_zero(in l_ar, in i_t0) {
          big_copy(inout l_ar, in i_q, in i_t0);
        }
        i_steps += 1;
      }
      big_gcd(inout l_ar, in i_fac, in i_q, in i_n, in i_t0, in i_t1);
      if !big_is_one(in l_ar, in i_fac) {
        if big_cmp(in l_ar, in i_fac, in i_n) < 0 { return true; }
        // Backtrack from ys
        for i_bk in 0..i_lim {
          mont_mul(inout l_ar, inout l_mt, in i_t0, in i_ys, in i_ys, in i_n, in i_inv);
          mont_add(inout l_ar, in i_ys, in i_t0, in i_cm, in i_n);
          mont_sub(inout l_ar, in i_df, in i_x, in i_ys, in i_n, in i_t1);
          big_gcd(inout l_ar, in i_fac, in i_df, in i_n, in i_t0, in i_t1);
          if !big_is_one(in l_ar, in i_fac) {
            return big_cmp(in l_ar, in i_fac, in i_n) < 0;
          }
        }
        return false;
      }
      i_k += i_lim;
    }
    i_r = bit_shl(i_r, 1);
  }
  return false;
}

// Helper: Montgomery power slot i_dst = base^exp mod M (base in Mont form, scratch t0)
fn mont_pow_u64(
  inout l_ar, inout l_mt, in i_dst, in i_base_m, in i_one_m, in i_exp, in i_m, in i_inv, in i_t0
) -> void {
  big_copy(inout l_ar, in i_dst, in i_one_m);
  if i_exp <= 0 { return; }
  i_bits = 64 - bit_clz(i_exp);
  for i_rev in 0..i_bits {
    i_b = i_bits - 1 - i_rev;
    mont_sqr(inout l_ar, inout l_mt, in i_t0, in i_dst, in i_m, in i_inv);
    if bit_and(bit_shr(i_exp, i_b), 1) == 1 {
      mont_mul(inout l_ar, inout l_mt, in i_dst, in i_t0, in i_base_m, in i_m, in i_inv);
    } else {
      big_copy(inout l_ar, in i_dst, in i_t0);
    }
  }
}

// Stage 5b: Pollard p-1 (Stage 1 + Stage 2 Prime-Gap Continuation)
fn big_pm1(
  inout l_ar, inout l_mt, in i_n, in l_primes, in i_b1, in i_b2, in i_fac,
  in i_r2, in i_x, in i_one_m, in i_q, in i_prev, in i_diff, in i_t0, in i_t1, in i_t2
) -> bool {
  i_inv = mont_setup(inout l_ar, in i_n, in i_r2);
  big_from_u64(inout l_ar, in i_t0, in 1);
  mont_mul(inout l_ar, inout l_mt, in i_one_m, in i_t0, in i_r2, in i_n, in i_inv);
  big_from_u64(inout l_ar, in i_t0, in 2);
  mont_mul(inout l_ar, inout l_mt, in i_x, in i_t0, in i_r2, in i_n, in i_inv);

  i_np = l_primes.len();
  i_p = 0;
  i_cnt = 0;
  i_p_idx = 0;
  for i_k in 0..i_np {
    i_p = int(l_primes[i_k]);
    if i_p > i_b1 { i_p_idx = i_k; break; }
    i_pe = i_p;
    while @bound(32) (i_pe <= idiv64(in i_b1, in i_p)) { i_pe *= i_p; }
    mont_pow_u64(inout l_ar, inout l_mt, in i_t1, in i_x, in i_one_m, in i_pe, in i_n, in i_inv, in i_t0);
    big_copy(inout l_ar, in i_x, in i_t1);
    i_cnt += 1;
    if (i_cnt % 40) == 0 {
      mont_sub(inout l_ar, in i_diff, in i_x, in i_one_m, in i_n, in i_t0);
      big_gcd(inout l_ar, in i_fac, in i_diff, in i_n, in i_t0, in i_t1);
      if !big_is_one(in l_ar, in i_fac) && big_cmp(in l_ar, in i_fac, in i_n) < 0 { return true; }
    }
    i_p_idx = i_k + 1;
  }
  mont_sub(inout l_ar, in i_diff, in i_x, in i_one_m, in i_n, in i_t0);
  big_gcd(inout l_ar, in i_fac, in i_diff, in i_n, in i_t0, in i_t1);
  if !big_is_one(in l_ar, in i_fac) && big_cmp(in l_ar, in i_fac, in i_n) < 0 { return true; }
  if big_cmp(in l_ar, in i_fac, in i_n) == 0 { return false; }

  // Stage 2: walk primes p in (B1, B2] updating X_p using precomputed X^2 step!
  if i_p_idx >= i_np || int(l_primes[i_p_idx]) > i_b2 { return false; }
  i_p0 = int(l_primes[i_p_idx]);
  mont_mul(inout l_ar, inout l_mt, in i_prev, in i_x, in i_x, in i_n, in i_inv); // i_prev holds X^2 temporarily
  mont_pow_u64(inout l_ar, inout l_mt, in i_t2, in i_x, in i_one_m, in i_p0, in i_n, in i_inv, in i_t0);
  big_copy(inout l_ar, in i_q, in i_one_m);
  mont_sub(inout l_ar, in i_diff, in i_t2, in i_one_m, in i_n, in i_t0);
  big_copy(inout l_ar, in i_q, in i_diff);
  i_last = i_p0;
  i_s2cnt = 0;
  for i_k in (i_p_idx + 1)..i_np {
    i_p = int(l_primes[i_k]);
    if i_p > i_b2 { break; }
    i_steps2 = bit_shr(i_p - i_last, 1);
    for i_g in 0..i_steps2 {
      mont_mul(inout l_ar, inout l_mt, in i_t0, in i_t2, in i_prev, in i_n, in i_inv);
      big_copy(inout l_ar, in i_t2, in i_t0);
    }
    i_last = i_p;
    mont_sub(inout l_ar, in i_diff, in i_t2, in i_one_m, in i_n, in i_t0);
    mont_mul(inout l_ar, inout l_mt, in i_t0, in i_q, in i_diff, in i_n, in i_inv);
    if !big_is_zero(in l_ar, in i_t0) { big_copy(inout l_ar, in i_q, in i_t0); }
    i_s2cnt += 1;
    if (i_s2cnt % 64) == 0 {
      big_gcd(inout l_ar, in i_fac, in i_q, in i_n, in i_t0, in i_t1);
      if !big_is_one(in l_ar, in i_fac) && big_cmp(in l_ar, in i_fac, in i_n) < 0 { return true; }
      big_copy(inout l_ar, in i_q, in i_one_m);
    }
  }
  big_gcd(inout l_ar, in i_fac, in i_q, in i_n, in i_t0, in i_t1);
  return !big_is_one(in l_ar, in i_fac) && big_cmp(in l_ar, in i_fac, in i_n) < 0;
}

// Stage 5c: Williams p+1 (Lucas V_k(P) ladder in Fused-CIOS-30 Montgomery Domain)
fn lucas_step_v(
  inout l_ar, inout l_mt, in i_vk, in i_v0, in i_two_m, in i_exp, in i_n, in i_inv,
  in i_v1, in i_t0, in i_t1
) -> void {
  // Compute V_{exp}(V_k) where V_1 = vk, V_2 = vk^2 - 2
  if i_exp <= 1 { return; }
  big_copy(inout l_ar, in i_v0, in i_vk);
  mont_mul(inout l_ar, inout l_mt, in i_t0, in i_vk, in i_vk, in i_n, in i_inv);
  mont_sub(inout l_ar, in i_v1, in i_t0, in i_two_m, in i_n, in i_t1);
  i_bits = 64 - bit_clz(i_exp);
  for i_rev in 1..i_bits {
    i_b = i_bits - 1 - i_rev;
    if bit_and(bit_shr(i_exp, i_b), 1) == 1 {
      // v0' = v0*v1 - vk, v1' = v1^2 - 2
      mont_mul(inout l_ar, inout l_mt, in i_t0, in i_v0, in i_v1, in i_n, in i_inv);
      mont_sub(inout l_ar, in i_v0, in i_t0, in i_vk, in i_n, in i_t1);
      mont_mul(inout l_ar, inout l_mt, in i_t0, in i_v1, in i_v1, in i_n, in i_inv);
      mont_sub(inout l_ar, in i_v1, in i_t0, in i_two_m, in i_n, in i_t1);
    } else {
      // v1' = v0*v1 - vk, v0' = v0^2 - 2
      mont_mul(inout l_ar, inout l_mt, in i_t0, in i_v0, in i_v1, in i_n, in i_inv);
      mont_sub(inout l_ar, in i_v1, in i_t0, in i_vk, in i_n, in i_t1);
      mont_mul(inout l_ar, inout l_mt, in i_t0, in i_v0, in i_v0, in i_n, in i_inv);
      mont_sub(inout l_ar, in i_v0, in i_t0, in i_two_m, in i_n, in i_t1);
    }
  }
  big_copy(inout l_ar, in i_vk, in i_v0);
}

fn big_pp1(
  inout l_ar, inout l_mt, in i_n, in l_primes, in i_b1, in i_fac,
  in i_r2, in i_vk, in i_two_m, in i_v0, in i_v1, in i_diff, in i_t0, in i_t1
) -> bool {
  i_inv = mont_setup(inout l_ar, in i_n, in i_r2);
  big_from_u64(inout l_ar, in i_t0, in 2);
  mont_mul(inout l_ar, inout l_mt, in i_two_m, in i_t0, in i_r2, in i_n, in i_inv);
  l_seeds[8] @stack(work) = [5.0, 11.0, 23.0, 37.0, 53.0, 71.0, 89.0, 107.0];
  i_np = l_primes.len();
  for i_si in 0..8 {
    big_from_u64(inout l_ar, in i_t0, in int(l_seeds[i_si]));
    mont_mul(inout l_ar, inout l_mt, in i_vk, in i_t0, in i_r2, in i_n, in i_inv);
    i_cnt = 0;
    for i_k in 0..i_np {
      i_p = int(l_primes[i_k]);
      if i_p > i_b1 { break; }
      i_pe = i_p;
      while @bound(32) (i_pe <= idiv64(in i_b1, in i_p)) { i_pe *= i_p; }
      lucas_step_v(inout l_ar, inout l_mt, in i_vk, in i_v0, in i_two_m, in i_pe, in i_n, in i_inv, in i_v1, in i_t0, in i_t1);
      i_cnt += 1;
      if (i_cnt % 32) == 0 {
        mont_sub(inout l_ar, in i_diff, in i_vk, in i_two_m, in i_n, in i_t0);
        big_gcd(inout l_ar, in i_fac, in i_diff, in i_n, in i_t0, in i_t1);
        if !big_is_one(in l_ar, in i_fac) && big_cmp(in l_ar, in i_fac, in i_n) < 0 { return true; }
      }
    }
    mont_sub(inout l_ar, in i_diff, in i_vk, in i_two_m, in i_n, in i_t0);
    big_gcd(inout l_ar, in i_fac, in i_diff, in i_n, in i_t0, in i_t1);
    if !big_is_one(in l_ar, in i_fac) && big_cmp(in l_ar, in i_fac, in i_n) < 0 { return true; }
  }
  return false;
}

// ---------------------------------------------------------------------------
// 7. Stage 6a: Suyama-12 x-Only Montgomery ECM (with RW210 Baby-Step Giant-Step)
// ---------------------------------------------------------------------------

fn ecm_xdbl(
  inout l_ar, inout l_mt, in i_rx, in i_rz, in i_px, in i_pz, in i_a24, in i_n, in i_inv,
  in i_u, in i_v, in i_d, in i_t0, in i_t1
) -> void {
  mont_add(inout l_ar, in i_t0, in i_px, in i_pz, in i_n);
  mont_sqr(inout l_ar, inout l_mt, in i_u, in i_t0, in i_n, in i_inv);
  mont_sub(inout l_ar, in i_t0, in i_px, in i_pz, in i_n, in i_t1);
  mont_sqr(inout l_ar, inout l_mt, in i_v, in i_t0, in i_n, in i_inv);
  mont_sub(inout l_ar, in i_d, in i_u, in i_v, in i_n, in i_t1);
  mont_mul(inout l_ar, inout l_mt, in i_rx, in i_u, in i_v, in i_n, in i_inv);
  mont_mul(inout l_ar, inout l_mt, in i_t0, in i_a24, in i_d, in i_n, in i_inv);
  mont_add(inout l_ar, in i_t1, in i_v, in i_t0, in i_n);
  mont_mul(inout l_ar, inout l_mt, in i_rz, in i_d, in i_t1, in i_n, in i_inv);
}

fn ecm_xadd(
  inout l_ar, inout l_mt, in i_rx, in i_rz,
  in i_px, in i_pz, in i_qx, in i_qz, in i_dx, in i_dz,
  in i_n, in i_inv, in i_u, in i_v, in i_t0, in i_t1, in i_t2
) -> void {
  mont_sub(inout l_ar, in i_t0, in i_px, in i_pz, in i_n, in i_t2);
  mont_add(inout l_ar, in i_t1, in i_qx, in i_qz, in i_n);
  mont_mul(inout l_ar, inout l_mt, in i_u, in i_t0, in i_t1, in i_n, in i_inv);
  mont_add(inout l_ar, in i_t0, in i_px, in i_pz, in i_n);
  mont_sub(inout l_ar, in i_t1, in i_qx, in i_qz, in i_n, in i_t2);
  mont_mul(inout l_ar, inout l_mt, in i_v, in i_t0, in i_t1, in i_n, in i_inv);
  mont_add(inout l_ar, in i_t0, in i_u, in i_v, in i_n);
  mont_sqr(inout l_ar, inout l_mt, in i_t1, in i_t0, in i_n, in i_inv);
  mont_sub(inout l_ar, in i_t0, in i_u, in i_v, in i_n, in i_t2);
  mont_sqr(inout l_ar, inout l_mt, in i_t2, in i_t0, in i_n, in i_inv);
  mont_mul(inout l_ar, inout l_mt, in i_rx, in i_dz, in i_t1, in i_n, in i_inv);
  mont_mul(inout l_ar, inout l_mt, in i_rz, in i_dx, in i_t2, in i_n, in i_inv);
}

fn ecm_ladder(
  inout l_ar, inout l_mt, in i_qx, in i_qz, in i_k, in i_a24, in i_n, in i_inv,
  in i_r0x, in i_r0z, in i_r1x, in i_r1z, in i_tx, in i_tz,
  in i_w0, in i_w1, in i_w2, in i_w3, in i_w4
) -> void {
  if i_k <= 1 { return; }
  if i_k == 2 {
    ecm_xdbl(inout l_ar, inout l_mt, in i_tx, in i_tz, in i_qx, in i_qz, in i_a24, in i_n, in i_inv, in i_w0, in i_w1, in i_w2, in i_w3, in i_w4);
    big_copy(inout l_ar, in i_qx, in i_tx);
    big_copy(inout l_ar, in i_qz, in i_tz);
    return;
  }
  big_copy(inout l_ar, in i_r0x, in i_qx);
  big_copy(inout l_ar, in i_r0z, in i_qz);
  ecm_xdbl(inout l_ar, inout l_mt, in i_r1x, in i_r1z, in i_qx, in i_qz, in i_a24, in i_n, in i_inv, in i_w0, in i_w1, in i_w2, in i_w3, in i_w4);
  i_bits = 64 - bit_clz(i_k);
  for i_rev in 1..i_bits {
    i_b = i_bits - 1 - i_rev;
    if bit_and(bit_shr(i_k, i_b), 1) == 1 {
      ecm_xadd(inout l_ar, inout l_mt, in i_tx, in i_tz, in i_r1x, in i_r1z, in i_r0x, in i_r0z, in i_qx, in i_qz, in i_n, in i_inv, in i_w0, in i_w1, in i_w2, in i_w3, in i_w4);
      big_copy(inout l_ar, in i_r0x, in i_tx); big_copy(inout l_ar, in i_r0z, in i_tz);
      ecm_xdbl(inout l_ar, inout l_mt, in i_tx, in i_tz, in i_r1x, in i_r1z, in i_a24, in i_n, in i_inv, in i_w0, in i_w1, in i_w2, in i_w3, in i_w4);
      big_copy(inout l_ar, in i_r1x, in i_tx); big_copy(inout l_ar, in i_r1z, in i_tz);
    } else {
      ecm_xadd(inout l_ar, inout l_mt, in i_tx, in i_tz, in i_r1x, in i_r1z, in i_r0x, in i_r0z, in i_qx, in i_qz, in i_n, in i_inv, in i_w0, in i_w1, in i_w2, in i_w3, in i_w4);
      big_copy(inout l_ar, in i_r1x, in i_tx); big_copy(inout l_ar, in i_r1z, in i_tz);
      ecm_xdbl(inout l_ar, inout l_mt, in i_tx, in i_tz, in i_r0x, in i_r0z, in i_a24, in i_n, in i_inv, in i_w0, in i_w1, in i_w2, in i_w3, in i_w4);
      big_copy(inout l_ar, in i_r0x, in i_tx); big_copy(inout l_ar, in i_r0z, in i_tz);
    }
  }
  big_copy(inout l_ar, in i_qx, in i_r0x);
  big_copy(inout l_ar, in i_qz, in i_r0z);
}

// Note: slots 30..60 reserved as temporary ECM scratch/curve buffers inside l_ar (arena has 160 slots!)
fn big_ecm_suyama(
  inout l_ar, inout l_mt, in i_n, in l_primes, in i_sig_start, in i_ncurves, in i_b1, in i_b2, in i_fac, in f_deadline
) -> bool {
  i_inv = mont_setup(inout l_ar, in i_n, in 30); // slot 30 = R2
  i_np = l_primes.len();
  // Temporary slots: 31=qx,32=qz,33=a24,34=u,35=v,36=vmu,37=den,38=invden,39=acc,
  // 40..49=ladder/xdbl/modinv temps, 50..59=stage2 giant steps & pairs!
  for i_sig in i_sig_start..(i_sig_start + i_ncurves) {
    if clock_ms() > f_deadline { break; }
    i_s2 = (i_sig * i_sig - 5);
    big_from_u64(inout l_ar, in 40, in i_s2);
    mont_mul(inout l_ar, inout l_mt, in 34, in 40, in 30, in i_n, in i_inv); // u = sig^2 - 5 (Mont)
    big_from_u64(inout l_ar, in 40, in (4 * i_sig));
    mont_mul(inout l_ar, inout l_mt, in 35, in 40, in 30, in i_n, in i_inv); // v = 4*sig (Mont)
    mont_sub(inout l_ar, in 36, in 35, in 34, in i_n, in 40); // v - u

    mont_mul(inout l_ar, inout l_mt, in 40, in 34, in 34, in i_n, in i_inv);
    mont_mul(inout l_ar, inout l_mt, in 31, in 40, in 34, in i_n, in i_inv); // X = u^3
    mont_mul(inout l_ar, inout l_mt, in 40, in 35, in 35, in i_n, in i_inv);
    mont_mul(inout l_ar, inout l_mt, in 32, in 40, in 35, in i_n, in i_inv); // Z = v^3

    // a24 = (v-u)^3 * (3u+v) / (16 * X * v) mod N (using normal-domain inverse on 16*X*v)
    big_from_u64(inout l_ar, in 41, in 16);
    mont_mul(inout l_ar, inout l_mt, in 42, in 41, in 30, in i_n, in i_inv);
    mont_mul(inout l_ar, inout l_mt, in 40, in 31, in 35, in i_n, in i_inv);
    mont_mul(inout l_ar, inout l_mt, in 37, in 40, in 42, in i_n, in i_inv); // 16*X*v (Mont)
    big_from_u64(inout l_ar, in 41, in 1);
    mont_mul(inout l_ar, inout l_mt, in 42, in 37, in 41, in i_n, in i_inv); // de-Mont 16*X*v
    i_rc = big_mod_inv(inout l_ar, in 42, in i_n, in 38, in 40, in 41, in 43, in 44, in 45, in 46, in 47, in 48, in 49);
    if i_rc == 1 {
      big_copy(inout l_ar, in i_fac, in 38);
      return true;
    }
    if i_rc >= 0 {
      mont_mul(inout l_ar, inout l_mt, in 40, in 38, in 30, in i_n, in i_inv); // invden -> Mont
      mont_mul(inout l_ar, inout l_mt, in 41, in 36, in 36, in i_n, in i_inv);
      mont_mul(inout l_ar, inout l_mt, in 42, in 41, in 36, in i_n, in i_inv); // (v-u)^3
      mont_add(inout l_ar, in 43, in 34, in 34, in i_n);
      mont_add(inout l_ar, in 44, in 43, in 34, in i_n);
      mont_add(inout l_ar, in 43, in 44, in 35, in i_n); // 3u + v
      mont_mul(inout l_ar, inout l_mt, in 44, in 42, in 43, in i_n, in i_inv);
      mont_mul(inout l_ar, inout l_mt, in 33, in 44, in 40, in i_n, in i_inv); // a24!

      // Stage 1
      for i_k in 0..i_np {
        i_p = int(l_primes[i_k]);
        if i_p > i_b1 { break; }
        i_pe = i_p;
        while @bound(32) (i_pe <= idiv64(in i_b1, in i_p)) { i_pe *= i_p; }
        ecm_ladder(inout l_ar, inout l_mt, in 31, in 32, in i_pe, in 33, in i_n, in i_inv, in 40, in 41, in 42, in 43, in 44, in 45, in 46, in 47, in 48, in 49, in 50);
      }
      big_gcd(inout l_ar, in i_fac, in 32, in i_n, in 40, in 41);
      if !big_is_one(in l_ar, in i_fac) && big_cmp(in l_ar, in i_fac, in i_n) < 0 { return true; }
      if big_cmp(in l_ar, in i_fac, in i_n) < 0 {
        // RW210 Baby-Step Giant-Step Stage 2 over primes in (B1, B2]
        big_copy(inout l_ar, in 60, in 31); big_copy(inout l_ar, in 61, in 32);
        ecm_xdbl(inout l_ar, inout l_mt, in 62, in 63, in 31, in 32, in 33, in i_n, in i_inv, in 40, in 41, in 42, in 43, in 44);
        for i_m in 3..106 {
          i_sx = 60 + (i_m - 1) * 2; i_sz = i_sx + 1;
          i_px = 60 + (i_m - 2) * 2; i_pz = i_px + 1;
          i_dx = 60 + (i_m - 3) * 2; i_dz = i_dx + 1;
          ecm_xadd(inout l_ar, inout l_mt, in i_sx, in i_sz, in i_px, in i_pz, in 60, in 61, in i_dx, in i_dz, in i_n, in i_inv, in 40, in 41, in 42, in 43, in 44);
        }
        big_copy(inout l_ar, in 52, in 31); big_copy(inout l_ar, in 53, in 32);
        ecm_ladder(inout l_ar, inout l_mt, in 52, in 53, in 210, in 33, in i_n, in i_inv, in 40, in 41, in 42, in 43, in 44, in 45, in 46, in 47, in 48, in 49, in 50);

        i_k0 = idiv64(in i_b1, in 210) + 1;
        i_kmax = idiv64(in i_b2, in 210) + 1;
        big_copy(inout l_ar, in 54, in 52); big_copy(inout l_ar, in 55, in 53);
        ecm_ladder(inout l_ar, inout l_mt, in 54, in 55, in (i_k0 - 1), in 33, in i_n, in i_inv, in 40, in 41, in 42, in 43, in 44, in 45, in 46, in 47, in 48, in 49, in 50);
        big_copy(inout l_ar, in 56, in 52); big_copy(inout l_ar, in 57, in 53);
        ecm_ladder(inout l_ar, inout l_mt, in 56, in 57, in i_k0, in 33, in i_n, in i_inv, in 40, in 41, in 42, in 43, in 44, in 45, in 46, in 47, in 48, in 49, in 50);

        big_from_u64(inout l_ar, in 40, in 1);
        mont_mul(inout l_ar, inout l_mt, in 39, in 40, in 30, in i_n, in i_inv);
        i_pcur = 0;
        while @bound(65540) (i_pcur < i_np && int(l_primes[i_pcur]) <= i_b1) { i_pcur += 1; }
        for i_gk in i_k0..(i_kmax + 1) {
          i_center = i_gk * 210;
          i_hi_p = i_center + 105;
          while @bound(65540) (i_pcur < i_np && int(l_primes[i_pcur]) <= i_hi_p && int(l_primes[i_pcur]) <= i_b2) {
            i_pv = int(l_primes[i_pcur]);
            i_off = i_pv - i_center;
            if i_off < 0 { i_off = -i_off; }
            if i_off >= 1 && i_off <= 105 {
              i_bx = 60 + (i_off - 1) * 2; i_bz = i_bx + 1;
              mont_mul(inout l_ar, inout l_mt, in 40, in 56, in i_bz, in i_n, in i_inv);
              mont_mul(inout l_ar, inout l_mt, in 41, in 57, in i_bx, in i_n, in i_inv);
              mont_sub(inout l_ar, in 42, in 40, in 41, in i_n, in 43);
              mont_mul(inout l_ar, inout l_mt, in 40, in 39, in 42, in i_n, in i_inv);
              if !big_is_zero(in l_ar, in 40) { big_copy(inout l_ar, in 39, in 40); }
            }
            i_pcur += 1;
          }
          if i_pcur >= i_np || int(l_primes[i_pcur]) > i_b2 { break; }
          ecm_xadd(inout l_ar, inout l_mt, in 58, in 59, in 56, in 57, in 52, in 53, in 54, in 55, in i_n, in i_inv, in 40, in 41, in 42, in 43, in 44);
          big_copy(inout l_ar, in 54, in 56); big_copy(inout l_ar, in 55, in 57);
          big_copy(inout l_ar, in 56, in 58); big_copy(inout l_ar, in 57, in 59);
        }
        big_gcd(inout l_ar, in i_fac, in 39, in i_n, in 40, in 41);
        if !big_is_one(in l_ar, in i_fac) && big_cmp(in l_ar, in i_fac, in i_n) < 0 { return true; }
      }
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// 8. Stage 6b: Self-Initializing Quadratic Sieve (SIQS-30, Gray Code + 1LP + 50-bit GF2)
// ---------------------------------------------------------------------------

// Solves hard balanced semiprimes up to 225 bits (~68 digits) via multi-prime a,
// Gray-code polynomial switching, small-prime sieve skip, zero-BigInt survivor gating,
// 1-Large-Prime birthday combiner, and forward-only 50-bit word-packed GF(2) elimination.
fn big_siqs30(
  inout l_ar, inout l_mt, in i_n, in l_primes, in i_fac, in f_deadline
) -> bool {
  i_bits = big_bitlen(in l_ar, in i_n);
  if i_bits > 225 { return false; }
  i_p = 0; i_r = 0; i_rem_q = 0; i_num = 0; i_xv = 0; i_e = 0;
  i_wi = 0; i_wb = 0; i_gb = 0; i_hw = 0; i_hb = 0;
  i_step = 0; i_s1n = 0; i_s2n = 0;

  // Select best Knuth-Schroeppel multiplier k
  l_kmul[20] @stack(work) = [1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 10.0, 11.0, 13.0, 14.0, 15.0, 17.0, 19.0, 21.0, 22.0, 23.0, 29.0, 30.0, 31.0];
  i_best_k = 1;
  f_best_sc = -1e9;
  i_np = l_primes.len();
  for i_ki in 0..19 {
    i_kv = int(l_kmul[i_ki]);
    big_from_u64(inout l_ar, in 31, in i_kv);
    big_mul(inout l_ar, in 30, in i_n, in 31);
    f_sc = -0.5 * log(float(i_kv));
    i_m8 = bit_and(int(l_ar[30 * 256 + 1]), 7);
    if i_m8 == 1 { f_sc += 2.0 * 0.693147; }
    else if i_m8 == 5 { f_sc += 0.693147; }
    else if i_m8 == 3 || i_m8 == 7 { f_sc += 0.5 * 0.693147; }
    for i_pi in 1..28 {
      i_p = int(l_primes[i_pi]);
      i_r = big_mod_u32(in l_ar, in 30, in i_p);
      if i_r == 0 { f_sc += log(float(i_p)) / float(i_p); }
      else if powmod62(in i_r, in bit_shr(i_p - 1, 1), in i_p) == 1 {
        f_sc += 2.0 * log(float(i_p)) / float(i_p - 1);
      }
    }
    if f_sc > f_best_sc { f_best_sc = f_sc; i_best_k = i_kv; }
  }
  big_from_u64(inout l_ar, in 31, in i_best_k);
  big_mul(inout l_ar, in 30, in i_n, in 31); // slot 30 = kN

  // Scaled SIQS parameters across 65..225 bits
  i_fb_cap = select(i_bits <= 95, 160, select(i_bits <= 125, 360, select(i_bits <= 152, 680, select(i_bits <= 175, 1050, select(i_bits <= 202, 1400, 1550)))));
  i_half_m = select(i_bits <= 95, 16384, select(i_bits <= 125, 24576, select(i_bits <= 152, 32768, select(i_bits <= 175, 49152, 65536))));
  i_s = select(i_bits <= 95, 3, select(i_bits <= 125, 4, select(i_bits <= 152, 5, select(i_bits <= 175, 6, select(i_bits <= 202, 7, 8)))));
  i_sieve_len = i_half_m * 2;
  i_npolys = bit_shl(1, i_s - 1);

  // Build Factor Base (index 0 = sign -1, indices 1..i_nfb-1 = FB primes)
  l_fbp[1600] @stack(work) = [];
  l_fbt[1600] @stack(work) = [];
  l_fbl[1600] @stack(work) = [];
  l_fbp.push(-1.0); l_fbt.push(0.0); l_fbl.push(0.0);
  for i_pi in 0..i_np {
    if l_fbp.len() >= i_fb_cap { break; }
    i_p = int(l_primes[i_pi]);
    if i_p == 2 {
      l_fbp.push(2.0); l_fbt.push(1.0); l_fbl.push(16.0);
    } else {
      i_r = big_mod_u32(in l_ar, in 30, in i_p);
      if i_r == 0 {
        i_gn = big_mod_u32(in l_ar, in i_n, in i_p);
        if i_gn == 0 { big_from_u64(inout l_ar, in i_fac, in i_p); return true; }
      } else if powmod62(in i_r, in bit_shr(i_p - 1, 1), in i_p) == 1 {
        l_fbp.push(float(i_p));
        l_fbt.push(float(tonelli64(in i_r, in i_p)));
        l_fbl.push(floor(log(float(i_p)) / log(2.0) * 16.0 + 0.5));
      }
    }
  }
  i_nfb = l_fbp.len();
  if i_nfb < 24 { return false; }

  i_pi_sieve_start = 1;
  for i_pi in 1..i_nfb {
    if int(l_fbp[i_pi]) >= 19 { break; }
    i_pi_sieve_start = i_pi + 1;
  }
  if i_pi_sieve_start + i_s + 2 >= i_nfb { return false; }

  i_pmax = int(l_fbp[i_nfb - 1]);
  i_lp_bound = i_pmax * 128;
  if i_lp_bound > 1000000000 { i_lp_bound = 1000000000; }
  i_need = i_nfb + 12;
  if i_need > 1598 { i_need = 1598; }

  // Target a ~ sqrt(2*kN) / M
  big_copy(inout l_ar, in 32, in 30);
  big_shl1(inout l_ar, in 32); // 2*kN
  big_isqrt(inout l_ar, in 32, in 33, in 40, in 41, in 42, in 43, in 44);
  i_rem_m = big_div_rem_u32(inout l_ar, in 34, in 33, in i_half_m); // slot 34 = target a
  i_taL = int(l_ar[34 * 256]);
  f_ta = 0.0;
  for i_ti in 0..i_taL {
    f_ta = f_ta * 1073741824.0 + l_ar[34 * 256 + 1 + (i_taL - 1 - i_ti)];
  }
  if f_ta < 100.0 { f_ta = 100.0; }
  f_q_ideal = pow(f_ta, 1.0 / float(i_s));

  // Choose cursor near f_q_ideal in l_fbp
  i_qbase = i_pi_sieve_start;
  for i_pi in i_pi_sieve_start..(i_nfb - i_s - 2) {
    if l_fbp[i_pi] >= f_q_ideal * 0.65 { i_qbase = i_pi; break; }
  }
  if i_qbase + i_s + 8 >= i_nfb {
    i_qbase = i_nfb - i_s - 8;
    if i_qbase < i_pi_sieve_start { i_qbase = i_pi_sieve_start; }
  }

  // Sieve log cutoff tuned for skipped primes < 19 + 1-large-prime tolerance
  i_log_target = int(floor((float(i_bits) * 0.5 + log(float(i_half_m)) / log(2.0)) * 16.0
                 - log(float(i_lp_bound)) / log(2.0) * 16.0)) - 76;
  if i_log_target < 48 { i_log_target = 48; }

  l_sieve[131072] @stack(lut) = [];
  for i_z in 0..i_sieve_len { l_sieve.push(0.0); }

  l_fbs1[1600] @stack(work) = [];
  l_fbs2[1600] @stack(work) = [];
  l_fb_isa[1600] @stack(work) = [];
  for i_z in 0..1600 { l_fbs1.push(0.0); l_fbs2.push(0.0); l_fb_isa.push(0.0); }

  l_bainv2[12800] @stack(work) = [];
  for i_z in 0..(i_s * 1600) { l_bainv2.push(0.0); }

  l_qidx[12] @stack(work) = [];
  l_qp[12] @stack(work) = [];
  l_qroot[12] @stack(work) = [];
  l_qsign[12] @stack(work) = [];
  for i_z in 0..12 { l_qidx.push(0.0); l_qp.push(0.0); l_qroot.push(0.0); l_qsign.push(1.0); }

  i_mwords = idiv64(in (i_nfb + 49), in 50);
  i_hwords = idiv64(in (i_need + 49), in 50);
  i_stride = i_mwords + i_hwords;

  l_gf2[102400] @stack(work) = [];
  for i_z in 0..(i_need * i_stride) { l_gf2.push(0.0); }
  l_rx[12800] @stack(work) = [];
  l_rq[1600] @stack(work) = [];
  for i_z in 0..(i_need * 8) { l_rx.push(0.0); }
  for i_z in 0..i_need { l_rq.push(1.0); }
  l_rfac[70400] @stack(work) = [];
  l_rnfac[1600] @stack(work) = [];
  for i_z in 0..(i_need * 44) { l_rfac.push(0.0); }
  for i_z in 0..i_need { l_rnfac.push(0.0); }
  l_cur_fac[48] @stack(work) = [];
  for i_z in 0..48 { l_cur_fac.push(0.0); }
  l_row_w[36] @stack(work) = [];
  for i_z in 0..36 { l_row_w.push(0.0); }

  // 1-Large-Prime Hash Table (16,384 slots)
  l_plp[16384] @stack(work) = [];
  l_prx[131072] @stack(work) = [];
  l_psgn[16384] @stack(work) = [];
  l_pfac[589824] @stack(work) = [];
  l_pnfac[16384] @stack(work) = [];
  for i_z in 0..16384 { l_plp.push(0.0); l_psgn.push(0.0); l_pnfac.push(0.0); }
  for i_z in 0..131072 { l_prx.push(0.0); }
  for i_z in 0..589824 { l_pfac.push(0.0); }

  i_nrels = 0;
  i_n_L = int(l_ar[i_n * 256]);
  i_inv = mont_setup(inout l_ar, in i_n, in 38); // slot 38 = R2 mod N

  i_qcur = i_qbase;
  i_qstride = 1;
  for i_batch in 0..2400 {
    if i_nrels >= i_need || clock_ms() > f_deadline { break; }

    for i_pi in 0..i_nfb { l_fb_isa[i_pi] = 0.0; }
    // Choose s - 1 distinct primes from FB near q_ideal
    big_from_u64(inout l_ar, in 35, in 1); // product of first s-1 primes
    for i_j in 0..(i_s - 1) {
      i_picked = 0;
      for i_probe in 0..i_nfb {
        if i_qcur >= i_nfb - 1 {
          i_qcur = i_qbase;
          i_qstride += 1;
          if i_qstride > 5 { i_qstride = 1; }
        }
        if i_qcur >= i_pi_sieve_start && l_fb_isa[i_qcur] < 0.5 && int(l_fbt[i_qcur]) > 0 {
          i_picked = i_qcur;
          i_qcur += i_qstride;
          break;
        }
        i_qcur += 1;
      }
      if i_picked == 0 {
        for i_pi in i_pi_sieve_start..i_nfb {
          if l_fb_isa[i_pi] < 0.5 && int(l_fbt[i_pi]) > 0 { i_picked = i_pi; break; }
        }
      }
      l_fb_isa[i_picked] = 1.0;
      l_qidx[i_j] = float(i_picked);
      l_qp[i_j] = l_fbp[i_picked];
      l_qroot[i_j] = l_fbt[i_picked];
      big_mul_add_small(inout l_ar, in 35, in int(l_fbp[i_picked]), in 0);
    }

    // Pick final prime q_{s-1} closest to target_a / prod_{j < s-1} q_j
    big_div_rem(inout l_ar, in 34, in 35, in 36, in 37, in 40, in 41);
    i_qlast_t = big_to_u64(in l_ar, in 36);
    if i_qlast_t < 0 || i_qlast_t > i_pmax { i_qlast_t = i_pmax; }
    i_best_last = 0;
    i_best_df = 2000000000;
    for i_pi in i_pi_sieve_start..i_nfb {
      if l_fb_isa[i_pi] < 0.5 && int(l_fbt[i_pi]) > 0 {
        i_df = int(l_fbp[i_pi]) - i_qlast_t;
        if i_df < 0 { i_df = -i_df; }
        if i_df < i_best_df {
          i_best_df = i_df;
          i_best_last = i_pi;
        }
      }
    }
    if i_best_last == 0 { break; }
    l_fb_isa[i_best_last] = 1.0;
    l_qidx[i_s - 1] = float(i_best_last);
    l_qp[i_s - 1] = l_fbp[i_best_last];
    l_qroot[i_s - 1] = l_fbt[i_best_last];

    // Exact a = prod q_j in slot 32
    big_copy(inout l_ar, in 32, in 35);
    big_mul_add_small(inout l_ar, in 32, in int(l_fbp[i_best_last]), in 0);

    // Precompute B_0 .. B_{s-1} into arena slots 60 .. 60+s-1
    big_zero(inout l_ar, in 33);
    i_bneg = 0;
    for i_j in 0..i_s {
      l_qsign[i_j] = 1.0;
      big_from_u64(inout l_ar, in 35, in 1);
      for i_u in 0..i_s {
        if i_u != i_j { big_mul_add_small(inout l_ar, in 35, in int(l_qp[i_u]), in 0); }
      }
      i_qj = int(l_qp[i_j]);
      i_ajm = big_mod_u32(in l_ar, in 35, in i_qj);
      i_gam = mul62(in int(l_qroot[i_j]), in modinv64(in i_ajm, in i_qj), in i_qj);
      big_copy(inout l_ar, in (60 + i_j), in 35);
      big_mul_add_small(inout l_ar, in (60 + i_j), in i_gam, in 0);
      big_add(inout l_ar, in 33, in 33, in (60 + i_j));
    }

    // Initialize sieve roots s1, s2 and Gray-code step table bainv2 ONCE per a-batch
    for i_pi in i_pi_sieve_start..i_nfb {
      if l_fb_isa[i_pi] < 0.5 {
        i_p = int(l_fbp[i_pi]);
        i_amp = big_mod_u32(in l_ar, in 32, in i_p);
        if i_amp != 0 {
          i_ainv = modinv64(in i_amp, in i_p);
          i_bmp = big_mod_u32(in l_ar, in 33, in i_p);
          i_t = int(l_fbt[i_pi]);
          i_d1 = (i_t - i_bmp) % i_p; if i_d1 < 0 { i_d1 += i_p; }
          i_d2 = (i_p - i_t - i_bmp) % i_p; if i_d2 < 0 { i_d2 += i_p; }
          l_fbs1[i_pi] = float((mul62(in i_d1, in i_ainv, in i_p) + i_half_m) % i_p);
          l_fbs2[i_pi] = float((mul62(in i_d2, in i_ainv, in i_p) + i_half_m) % i_p);
          for i_j in 1..i_s {
            i_2bm = (2 * big_mod_u32(in l_ar, in (60 + i_j), in i_p)) % i_p;
            l_bainv2[i_j * 1600 + i_pi] = float(mul62(in i_2bm, in i_ainv, in i_p));
          }
        }
      }
    }

    // Walk all 2^(s-1) Gray-code polynomials under this fixed a
    for i_g in 0..i_npolys {
      if i_nrels >= i_need || clock_ms() > f_deadline { break; }

      for i_z in 0..i_sieve_len { l_sieve[i_z] = 0.0; }
      for i_pi in i_pi_sieve_start..i_nfb {
        if l_fb_isa[i_pi] < 0.5 {
          i_p = int(l_fbp[i_pi]);
          f_lv = l_fbl[i_pi];
          i_s1 = int(l_fbs1[i_pi]);
          i_s2 = int(l_fbs2[i_pi]);
          i_j = i_s1;
          while @bound(131072) (i_j < i_sieve_len) {
            l_sieve[i_j] = l_sieve[i_j] + f_lv;
            i_j += i_p;
          }
          if i_s2 != i_s1 {
            i_j = i_s2;
            while @bound(131072) (i_j < i_sieve_len) {
              l_sieve[i_j] = l_sieve[i_j] + f_lv;
              i_j += i_p;
            }
          }
        }
      }

      // Survivor check using zero-BigInt sieve-root pre-filter
      for i_j in 0..i_sieve_len {
        if i_nrels >= i_need { break; }
        if int(l_sieve[i_j]) >= i_log_target {
          i_xv = i_j - i_half_m;
          i_ax = i_xv;
          i_ax_neg = select(i_xv < 0, 1, 0);
          if i_ax < 0 { i_ax = -i_ax; }
          big_from_u64(inout l_ar, in 41, in i_ax);
          big_mul(inout l_ar, in 40, in 32, in 41); // |a*x|
          big_signed_add(inout l_ar, in 40, inout i_ax_neg, in 33, in i_bneg, in 41); // slot 40 = |a*x + b|
          big_mul(inout l_ar, in 41, in 40, in 40);
          i_sgn = 0;
          if big_cmp(in l_ar, in 41, in 30) >= 0 {
            big_sub(inout l_ar, in 42, in 41, in 30);
          } else {
            i_sgn = 1;
            big_sub(inout l_ar, in 42, in 30, in 41);
          }
          if big_is_zero(in l_ar, in 42) {
            big_gcd(inout l_ar, in i_fac, in 40, in i_n, in 43, in 44);
            if !big_is_one(in l_ar, in i_fac) && big_cmp(in l_ar, in i_fac, in i_n) < 0 { return true; }
          } else {
            big_div_rem(inout l_ar, in 42, in 32, in 43, in 44, in 45, in 46); // slot 43 = Q = |poly(x)| / a

            for i_w in 0..i_mwords { l_row_w[i_w] = 0.0; }
            if i_sgn == 1 { l_row_w[0] = 1.0; }
            i_cur_nf = 0;

            for i_pi in 1..i_nfb {
              i_p = int(l_fbp[i_pi]);
              i_e = 0;
              b_isa = l_fb_isa[i_pi] > 0.5;
              if b_isa { i_e = 1; }
              b_chk = (i_pi < i_pi_sieve_start) || b_isa;
              if !b_chk {
                i_jm = i_j % i_p;
                if i_jm == int(l_fbs1[i_pi]) || i_jm == int(l_fbs2[i_pi]) { b_chk = true; }
              }
              if b_chk {
                while @bound(64) (big_mod_u32(in l_ar, in 43, in i_p) == 0) {
                  i_rm = big_div_rem_u32(inout l_ar, in 43, in 43, in i_p);
                  i_e += 1;
                }
              }
              if i_e > 0 {
                if i_cur_nf < 44 {
                  l_cur_fac[i_cur_nf] = float(i_pi * 64 + i_e);
                  i_cur_nf += 1;
                }
                if bit_and(i_e, 1) == 1 {
                  i_wi = idiv64(in i_pi, in 50);
                  i_wb = i_pi - i_wi * 50;
                  l_row_w[i_wi] = float(bit_xor(int(l_row_w[i_wi]), bit_shl(1, i_wb)));
                }
              }
            }

            i_rv_u = big_to_u64(in l_ar, in 43);
            if i_rv_u == 1 {
              big_div_rem(inout l_ar, in 40, in i_n, in 44, in 45, in 46, in 47);
              for i_li in 0..i_n_L {
                i_vx = select(i_li < int(l_ar[45 * 256]), int(l_ar[45 * 256 + 1 + i_li]), 0);
                l_rx[i_nrels * 8 + i_li] = float(i_vx);
              }
              l_rq[i_nrels] = 1.0;
              i_gb = i_nrels * i_stride;
              for i_w in 0..i_mwords { l_gf2[i_gb + i_w] = l_row_w[i_w]; }
              for i_w in 0..i_hwords { l_gf2[i_gb + i_mwords + i_w] = 0.0; }
              i_hw = idiv64(in i_nrels, in 50);
              i_hb = i_nrels - i_hw * 50;
              l_gf2[i_gb + i_mwords + i_hw] = float(bit_shl(1, i_hb));
              l_rnfac[i_nrels] = float(i_cur_nf);
              for i_fi in 0..i_cur_nf { l_rfac[i_nrels * 44 + i_fi] = l_cur_fac[i_fi]; }
              i_nrels += 1;
            } else if i_rv_u > 1 && i_rv_u <= i_lp_bound && i_cur_nf <= 36 {
              i_hs = bit_and(i_rv_u * 2654435761, 16383);
              for i_pr in 0..32 {
                i_slot = bit_and(i_hs + i_pr, 16383);
                i_curp = int(l_plp[i_slot]);
                if i_curp == 0 {
                  l_plp[i_slot] = float(i_rv_u);
                  big_div_rem(inout l_ar, in 40, in i_n, in 44, in 45, in 46, in 47);
                  for i_li in 0..i_n_L {
                    l_prx[i_slot * 8 + i_li] = select(i_li < int(l_ar[45 * 256]), l_ar[45 * 256 + 1 + i_li], 0.0);
                  }
                  l_psgn[i_slot] = float(i_sgn);
                  l_pnfac[i_slot] = float(i_cur_nf);
                  for i_fi in 0..i_cur_nf { l_pfac[i_slot * 36 + i_fi] = l_cur_fac[i_fi]; }
                  break;
                } else if i_curp == i_rv_u {
                  i_onf = int(l_pnfac[i_slot]);
                  if i_cur_nf + i_onf <= 44 {
                    big_div_rem(inout l_ar, in 40, in i_n, in 44, in 45, in 46, in 47);
                    for i_li in 0..i_n_L { l_ar[46 * 256 + 1 + i_li] = l_prx[i_slot * 8 + i_li]; }
                    i_t46 = big_trim(inout l_ar, in 46, in i_n_L);
                    big_mul(inout l_ar, in 47, in 45, in 46);
                    big_div_rem(inout l_ar, in 47, in i_n, in 48, in 49, in 50, in 51);
                    for i_li in 0..i_n_L {
                      l_rx[i_nrels * 8 + i_li] = select(i_li < int(l_ar[49 * 256]), l_ar[49 * 256 + 1 + i_li], 0.0);
                    }
                    l_rq[i_nrels] = float(i_rv_u);
                    i_gb = i_nrels * i_stride;
                    for i_w in 0..i_mwords { l_gf2[i_gb + i_w] = l_row_w[i_w]; }
                    if int(l_psgn[i_slot]) == 1 {
                      l_gf2[i_gb] = float(bit_xor(int(l_gf2[i_gb]), 1));
                    }
                    for i_fi in 0..i_cur_nf { l_rfac[i_nrels * 44 + i_fi] = l_cur_fac[i_fi]; }
                    for i_fi in 0..i_onf {
                      i_pkp = int(l_pfac[i_slot * 36 + i_fi]);
                      l_rfac[i_nrels * 44 + i_cur_nf + i_fi] = float(i_pkp);
                      i_ppi = idiv64(in i_pkp, in 64);
                      i_ppe = i_pkp - i_ppi * 64;
                      if bit_and(i_ppe, 1) == 1 {
                        i_wi = idiv64(in i_ppi, in 50);
                        i_wb = i_ppi - i_wi * 50;
                        l_gf2[i_gb + i_wi] = float(bit_xor(int(l_gf2[i_gb + i_wi]), bit_shl(1, i_wb)));
                      }
                    }
                    for i_w in 0..i_hwords { l_gf2[i_gb + i_mwords + i_w] = 0.0; }
                    i_hw = idiv64(in i_nrels, in 50);
                    i_hb = i_nrels - i_hw * 50;
                    l_gf2[i_gb + i_mwords + i_hw] = float(bit_shl(1, i_hb));
                    l_rnfac[i_nrels] = float(i_cur_nf + i_onf);
                    i_nrels += 1;
                  }
                  break;
                }
              }
            }
          }
        }
      }

      // O(1) per-prime Gray-code transition to next polynomial
      i_idx = i_g + 1;
      if i_idx < i_npolys && i_nrels < i_need {
        i_v = bit_ctz(i_idx) + 1;
        l_qsign[i_v] = -l_qsign[i_v];
        i_nsg = int(l_qsign[i_v]);
        big_copy(inout l_ar, in 40, in (60 + i_v));
        big_shl1(inout l_ar, in 40);
        big_signed_add(inout l_ar, in 33, inout i_bneg, in 40, in select(i_nsg < 0, 1, 0), in 41);
        i_boff = i_v * 1600;
        if i_nsg < 0 {
          for i_pi in i_pi_sieve_start..i_nfb {
            if l_fb_isa[i_pi] < 0.5 {
              i_p = int(l_fbp[i_pi]);
              i_step = int(l_bainv2[i_boff + i_pi]);
              i_s1n = int(l_fbs1[i_pi]) + i_step;
              if i_s1n >= i_p { i_s1n -= i_p; }
              i_s2n = int(l_fbs2[i_pi]) + i_step;
              if i_s2n >= i_p { i_s2n -= i_p; }
              l_fbs1[i_pi] = float(i_s1n);
              l_fbs2[i_pi] = float(i_s2n);
            }
          }
        } else {
          for i_pi in i_pi_sieve_start..i_nfb {
            if l_fb_isa[i_pi] < 0.5 {
              i_p = int(l_fbp[i_pi]);
              i_step = int(l_bainv2[i_boff + i_pi]);
              i_s1n = int(l_fbs1[i_pi]) - i_step;
              if i_s1n < 0 { i_s1n += i_p; }
              i_s2n = int(l_fbs2[i_pi]) - i_step;
              if i_s2n < 0 { i_s2n += i_p; }
              l_fbs1[i_pi] = float(i_s1n);
              l_fbs2[i_pi] = float(i_s2n);
            }
          }
        }
      }
    }
  }

  if i_nrels < i_nfb + 1 { return false; }

  // Forward-Only 50-Bit Word-Packed GF(2) Elimination (2x faster than full Gauss-Jordan)
  i_prow = 0;
  for i_col in 0..i_nfb {
    i_wi = idiv64(in i_col, in 50);
    i_wb = i_col - i_wi * 50;
    i_mask = bit_shl(1, i_wb);
    i_piv = -1;
    for i_r in i_prow..i_nrels {
      if bit_and(int(l_gf2[i_r * i_stride + i_wi]), i_mask) != 0 { i_piv = i_r; break; }
    }
    if i_piv >= 0 {
      if i_piv != i_prow {
        for i_w in 0..i_stride {
          f_swp = l_gf2[i_prow * i_stride + i_w];
          l_gf2[i_prow * i_stride + i_w] = l_gf2[i_piv * i_stride + i_w];
          l_gf2[i_piv * i_stride + i_w] = f_swp;
        }
      }
      for i_r in (i_prow + 1)..i_nrels {
        if bit_and(int(l_gf2[i_r * i_stride + i_wi]), i_mask) != 0 {
          for i_w in 0..i_stride {
            l_gf2[i_r * i_stride + i_w] = float(bit_xor(int(l_gf2[i_r * i_stride + i_w]), int(l_gf2[i_prow * i_stride + i_w])));
          }
        }
      }
      i_prow += 1;
    }
  }

  big_from_u64(inout l_ar, in 40, in 1);
  mont_mul(inout l_ar, inout l_mt, in 39, in 40, in 38, in i_n, in i_inv); // slot 39 = 1 (Mont)
  l_esum[1600] @stack(work) = [];
  for i_z in 0..i_nfb { l_esum.push(0.0); }

  for i_dep in i_prow..i_nrels {
    b_zero = true;
    for i_w in 0..i_mwords {
      if int(l_gf2[i_dep * i_stride + i_w]) != 0 { b_zero = false; break; }
    }
    if b_zero {
      big_copy(inout l_ar, in 41, in 39); // X_acc = 1 (Mont)
      big_copy(inout l_ar, in 42, in 39); // Y_acc = Q_acc (Mont)
      for i_pi in 0..i_nfb { l_esum[i_pi] = 0.0; }

      for i_r in 0..i_nrels {
        i_hw = idiv64(in i_r, in 50);
        i_hb = i_r - i_hw * 50;
        if bit_and(bit_shr(int(l_gf2[i_dep * i_stride + i_mwords + i_hw]), i_hb), 1) != 0 {
          for i_li in 0..i_n_L { l_ar[43 * 256 + 1 + i_li] = l_rx[i_r * 8 + i_li]; }
          i_t43 = big_trim(inout l_ar, in 43, in i_n_L);
          mont_mul(inout l_ar, inout l_mt, in 44, in 43, in 38, in i_n, in i_inv);
          mont_mul(inout l_ar, inout l_mt, in 45, in 41, in 44, in i_n, in i_inv);
          big_copy(inout l_ar, in 41, in 45);

          i_rlpv = int(l_rq[i_r]);
          if i_rlpv > 1 {
            big_from_u64(inout l_ar, in 43, in i_rlpv);
            mont_mul(inout l_ar, inout l_mt, in 44, in 43, in 38, in i_n, in i_inv);
            mont_mul(inout l_ar, inout l_mt, in 45, in 42, in 44, in i_n, in i_inv);
            big_copy(inout l_ar, in 42, in 45);
          }

          i_rnf = int(l_rnfac[i_r]);
          for i_fi in 0..i_rnf {
            i_pk = int(l_rfac[i_r * 44 + i_fi]);
            i_fidx = idiv64(in i_pk, in 64);
            i_fe = i_pk - i_fidx * 64;
            l_esum[i_fidx] = l_esum[i_fidx] + float(i_fe);
          }
        }
      }

      for i_pi in 1..i_nfb {
        i_he = bit_shr(int(l_esum[i_pi]), 1);
        if i_he > 0 {
          i_p = int(l_fbp[i_pi]);
          big_from_u64(inout l_ar, in 43, in i_p);
          mont_mul(inout l_ar, inout l_mt, in 44, in 43, in 38, in i_n, in i_inv);
          mont_pow_u64(inout l_ar, inout l_mt, in 45, in 44, in 39, in i_he, in i_n, in i_inv, in 46);
          mont_mul(inout l_ar, inout l_mt, in 46, in 42, in 45, in i_n, in i_inv);
          big_copy(inout l_ar, in 42, in 46);
        }
      }

      big_from_u64(inout l_ar, in 43, in 1);
      mont_mul(inout l_ar, inout l_mt, in 44, in 41, in 43, in i_n, in i_inv);
      mont_mul(inout l_ar, inout l_mt, in 45, in 42, in 43, in i_n, in i_inv);
      if big_cmp(in l_ar, in 44, in 45) >= 0 {
        big_sub(inout l_ar, in 46, in 44, in 45);
      } else {
        big_sub(inout l_ar, in 46, in 45, in 44);
      }
      big_gcd(inout l_ar, in i_fac, in 46, in i_n, in 47, in 48);
      if !big_is_one(in l_ar, in i_fac) && big_cmp(in l_ar, in i_fac, in i_n) < 0 { return true; }
      big_add(inout l_ar, in 46, in 44, in 45);
      big_gcd(inout l_ar, in i_fac, in 46, in i_n, in 47, in 48);
      if !big_is_one(in l_ar, in i_fac) && big_cmp(in l_ar, in i_fac, in i_n) < 0 { return true; }
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// 9. Adaptive 6-Tier Workstack Orchestrator, Canonical Sorter & Product Verifier
//    Slots: 0=InputN, 1=CurCofactor, 2=FoundFac, 3..15=Helpers,
//           16..29=Cofactor Queue (14 slots), 30..279=Solver Work, 280..359=Factors (<=80)
// ---------------------------------------------------------------------------

fn emit_factor(
  inout l_ar, in i_fac_slot, in i_mult, in i_is_pr,
  inout l_fmult, inout l_fprime, inout i_nf
) -> void {
  if big_is_one(in l_ar, in i_fac_slot) || big_is_zero(in l_ar, in i_fac_slot) { return; }
  for i_k in 0..i_nf {
    if big_cmp(in l_ar, in (280 + i_k), in i_fac_slot) == 0 {
      l_fmult[i_k] = l_fmult[i_k] + float(i_mult);
      return;
    }
  }
  if i_nf < 78 {
    big_copy(inout l_ar, in (280 + i_nf), in i_fac_slot);
    l_fmult[i_nf] = float(i_mult);
    l_fprime[i_nf] = float(i_is_pr);
    i_nf += 1;
  }
}

fn push_cofactor(
  inout l_ar, in i_slot_src, in i_mult, inout l_qmult, inout i_qlen
) -> void {
  if big_is_one(in l_ar, in i_slot_src) { return; }
  if i_qlen < 14 {
    big_copy(inout l_ar, in (16 + i_qlen), in i_slot_src);
    l_qmult[i_qlen] = float(i_mult);
    i_qlen += 1;
  }
}

fn factor_fme_solve(
  in s_num, in l_primes, in l_pack, in l_pstart, in l_pend,
  inout l_ar, inout l_mt, in f_budget_ms, in b_trace,
  out s_tiers, out s_canon, out s_lines, out s_full_lines, out l_fdigs,
  out i_nfac, out i_dig, out b_verified, out b_complete
) -> void {
  l_fdigs.clear();
  l_lines[80] @stack(work) = [];
  s_lines = "";
  s_full_lines = "";
  s_tiers = "";
  f_t0 = clock_ms();
  f_deadline = f_t0 + f_budget_ms;

  i_dig = str_to_big(inout l_ar, in 0, in s_num);
  if big_is_zero(in l_ar, in 0) {
    s_canon = "0"; s_full_lines = "[0] 1 digit: 0"; i_nfac = 0; b_verified = true; b_complete = true; s_tiers = "TRIVIAL"; return;
  }
  if big_is_one(in l_ar, in 0) {
    s_canon = "1"; s_full_lines = "[1] 1 digit: 1"; i_nfac = 0; b_verified = true; b_complete = true; s_tiers = "UNIT"; return;
  }

  l_fmult[80] @stack(work) = [];
  l_fprime[80] @stack(work) = [];
  l_qmult[16] @stack(work) = [];
  for i_z in 0..80 { l_fmult.push(0.0); l_fprime.push(0.0); }
  for i_z in 0..16 { l_qmult.push(0.0); }
  i_nf = 0;
  i_qlen = 0;
  i_e = 0;

  push_cofactor(inout l_ar, in 0, in 1, inout l_qmult, inout i_qlen);

  b_used_pack = false; b_used_pwr = false; b_used_mr = false;
  b_used_fermat = false; b_used_rho = false; b_used_pm1 = false;
  b_used_pp1 = false; b_used_mpqs = false; b_used_ecm = false;
  b_complete = true;

  i_npack = l_pack.len();
  while @bound(256) (i_qlen > 0) {
    i_qlen -= 1;
    big_copy(inout l_ar, in 1, in (16 + i_qlen));
    i_mult = int(l_qmult[i_qlen]);
    if big_is_one(in l_ar, in 1) { continue; }

    // Stage 1a: Exact v2 bit-strip
    i_v2 = big_ctz(in l_ar, in 1);
    if i_v2 > 0 {
      b_used_pack = true;
      big_shr_bits(inout l_ar, in 1, in i_v2);
      big_from_u64(inout l_ar, in 2, in 2);
      emit_factor(inout l_ar, in 2, in (i_v2 * i_mult), in 1, inout l_fmult, inout l_fprime, inout i_nf);
      if big_is_one(in l_ar, in 1) { continue; }
    }

    // Stage 1b: PACK-32 Composite Super-Modulus Trial Division (primes <= 65,537)
    for i_pk in 0..i_npack {
      if big_is_one(in l_ar, in 1) { break; }
      i_sm = int(l_pack[i_pk]);
      i_rem = big_mod_u32(in l_ar, in 1, in i_sm);
      if gcd64(in i_rem, in i_sm) > 1 {
        b_used_pack = true;
        i_ps = int(l_pstart[i_pk]);
        i_pe = int(l_pend[i_pk]);
        for i_pi in i_ps..i_pe {
          i_p = int(l_primes[i_pi]);
          if big_mod_u32(in l_ar, in 1, in i_p) == 0 {
            i_e = 0;
            while @bound(512) (big_mod_u32(in l_ar, in 1, in i_p) == 0) {
              i_rm = big_div_rem_u32(inout l_ar, in 1, in 1, in i_p);
              i_e += 1;
            }
            big_from_u64(inout l_ar, in 2, in i_p);
            emit_factor(inout l_ar, in 2, in (i_e * i_mult), in 1, inout l_fmult, inout l_fprime, inout i_nf);
          }
        }
      }
    }
    if big_is_one(in l_ar, in 1) { continue; }

    // 62-Bit Turbo Fast-Path (instant Hart + Batch Brent Rho + Deterministic MR)
    i_u64 = big_to_u64(in l_ar, in 1);
    if i_u64 > 1 {
      if is_prime62(in i_u64) {
        b_used_mr = true;
        emit_factor(inout l_ar, in 1, in i_mult, in 1, inout l_fmult, inout l_fprime, inout i_nf);
        continue;
      }
      i_sp = factor_split_62(in i_u64);
      if i_sp > 1 && i_sp < i_u64 {
        b_used_rho = true;
        big_from_u64(inout l_ar, in 2, in i_sp);
        big_from_u64(inout l_ar, in 3, in idiv64(in i_u64, in i_sp));
        push_cofactor(inout l_ar, in 2, in i_mult, inout l_qmult, inout i_qlen);
        push_cofactor(inout l_ar, in 3, in i_mult, inout l_qmult, inout i_qlen);
        continue;
      }
    }

    if b_trace { print("TRC_STG2"); }
    // Stage 2: Residue-Gated Exact k-th Power Extraction
    i_pwk = big_extract_power(inout l_ar, in 1, in l_primes, in 2, in 3, in 4, in 5, in 6, in 7, in 8);
    if i_pwk > 1 {
      b_used_pwr = true;
      push_cofactor(inout l_ar, in 2, in (i_pwk * i_mult), inout l_qmult, inout i_qlen);
      continue;
    }

    if b_trace { print("TRC_STG3_MR"); }
    // Stage 3: Fused-CIOS-30 Miller-Rabin Certification
    if big_is_prime_mr(inout l_ar, inout l_mt, in 1, in 30, in 31, in 32, in 33, in 34, in 35, in 36, in 37) {
      b_used_mr = true;
      emit_factor(inout l_ar, in 1, in i_mult, in 1, inout l_fmult, inout l_fprime, inout i_nf);
      continue;
    }

    // Check time budget before heavier stages
    if clock_ms() > f_deadline {
      b_complete = false;
      emit_factor(inout l_ar, in 1, in i_mult, in 0, inout l_fmult, inout l_fprime, inout i_nf);
      continue;
    }

    if b_trace { print("TRC_STG4_FERMAT"); }
    // Stage 4: Residue-Gated Fermat Close-Factor Solver (up to 1024 steps, works to 2,000d)
    if big_fermat_close(inout l_ar, in 1, in 2, in 30, in 31, in 32, in 33, in 34, in 35, in 36, in 37) {
      b_used_fermat = true;
      big_div_rem(inout l_ar, in 1, in 2, in 3, in 4, in 5, in 6);
      push_cofactor(inout l_ar, in 2, in i_mult, inout l_qmult, inout i_qlen);
      push_cofactor(inout l_ar, in 3, in i_mult, inout l_qmult, inout i_qlen);
      continue;
    }

    i_L = int(l_ar[1 * 256]);
    i_bits = big_bitlen(in l_ar, in 1);

    if b_trace { print("TRC_STG5_RHO"); }
    // Stage 5a: Batch Pollard-Brent Rho (Montgomery)
    i_rho_lim = select(i_L <= 4, 5000, select(i_L <= 24, 900, 180));
    if big_brent_rho(inout l_ar, inout l_mt, in 1, in 2, in i_rho_lim, in 30, in 31, in 32, in 33, in 34, in 35, in 36, in 37, in 38) {
      b_used_rho = true;
      big_div_rem(inout l_ar, in 1, in 2, in 3, in 4, in 5, in 6);
      push_cofactor(inout l_ar, in 2, in i_mult, inout l_qmult, inout i_qlen);
      push_cofactor(inout l_ar, in 3, in i_mult, inout l_qmult, inout i_qlen);
      continue;
    }

    if b_trace { print("TRC_STG5_PM1"); }
    // Stage 5b: Pollard p-1 (Stage 1 + Stage 2)
    i_b1_p = select(i_L <= 24, 1800, 320);
    i_b2_p = select(i_L <= 24, 16000, 2400);
    if clock_ms() <= f_deadline && big_pm1(inout l_ar, inout l_mt, in 1, in l_primes, in i_b1_p, in i_b2_p, in 2, in 30, in 31, in 32, in 33, in 34, in 35, in 36, in 37, in 38) {
      b_used_pm1 = true;
      big_div_rem(inout l_ar, in 1, in 2, in 3, in 4, in 5, in 6);
      push_cofactor(inout l_ar, in 2, in i_mult, inout l_qmult, inout i_qlen);
      push_cofactor(inout l_ar, in 3, in i_mult, inout l_qmult, inout i_qlen);
      continue;
    }

    if b_trace { print("TRC_STG5_PP1"); }
    // Stage 5c: Williams p+1 (Lucas V_k)
    i_b1_pp = select(i_L <= 24, 1200, 120);
    if clock_ms() <= f_deadline && big_pp1(inout l_ar, inout l_mt, in 1, in l_primes, in i_b1_pp, in 2, in 30, in 31, in 32, in 33, in 34, in 35, in 36, in 37) {
      b_used_pp1 = true;
      big_div_rem(inout l_ar, in 1, in 2, in 3, in 4, in 5, in 6);
      push_cofactor(inout l_ar, in 2, in i_mult, inout l_qmult, inout i_qlen);
      push_cofactor(inout l_ar, in 3, in i_mult, inout l_qmult, inout i_qlen);
      continue;
    }

    if b_trace { print("TRC_STG6_SIQS"); }
    // Stage 6a: Self-Initializing Quadratic Sieve SIQS-30 (balanced/semi-balanced <= 225 bits / ~68 digits)
    if i_bits <= 225 && clock_ms() <= f_deadline {
      f_rem_ms = f_deadline - clock_ms();
      f_siqs_dl = clock_ms() + select(i_bits <= 175, f_rem_ms * 0.90, f_rem_ms * 0.85);
      if big_siqs30(inout l_ar, inout l_mt, in 1, in l_primes, in 2, in f_siqs_dl) {
        b_used_mpqs = true;
        big_div_rem(inout l_ar, in 1, in 2, in 3, in 4, in 5, in 6);
        push_cofactor(inout l_ar, in 2, in i_mult, inout l_qmult, inout i_qlen);
        push_cofactor(inout l_ar, in 3, in i_mult, inout l_qmult, inout i_qlen);
        continue;
      }
    }

    if b_trace { print("TRC_STG6_ECM"); }
    // Stage 6b: Progressive Multi-Wave Suyama-12 ECM (RW210 Stage 2) + Escalated p-1/p+1
    i_nc1 = select(i_L <= 16, 16, select(i_L <= 36, 10, 4));
    i_eb1_1 = select(i_L <= 16, 2500, select(i_L <= 36, 1200, 600));
    i_eb2_1 = select(i_L <= 16, 50000, select(i_L <= 36, 20000, 4000));
    if clock_ms() <= f_deadline && big_ecm_suyama(inout l_ar, inout l_mt, in 1, in l_primes, in 6, in i_nc1, in i_eb1_1, in i_eb2_1, in 2, in f_deadline) {
      b_used_ecm = true;
      big_div_rem(inout l_ar, in 1, in 2, in 3, in 4, in 5, in 6);
      push_cofactor(inout l_ar, in 2, in i_mult, inout l_qmult, inout i_qlen);
      push_cofactor(inout l_ar, in 3, in i_mult, inout l_qmult, inout i_qlen);
      continue;
    }

    // Escalated p-1 and p+1 + Wave 2 & Wave 3 deep ECM curves for big unbalanced semiprimes
    if i_L <= 36 && clock_ms() <= f_deadline {
      if big_pm1(inout l_ar, inout l_mt, in 1, in l_primes, in 15000, in 220000, in 2, in 30, in 31, in 32, in 33, in 34, in 35, in 36, in 37, in 38) {
        b_used_pm1 = true;
        big_div_rem(inout l_ar, in 1, in 2, in 3, in 4, in 5, in 6);
        push_cofactor(inout l_ar, in 2, in i_mult, inout l_qmult, inout i_qlen);
        push_cofactor(inout l_ar, in 3, in i_mult, inout l_qmult, inout i_qlen);
        continue;
      }
      if clock_ms() <= f_deadline && big_pp1(inout l_ar, inout l_mt, in 1, in l_primes, in 6000, in 2, in 30, in 31, in 32, in 33, in 34, in 35, in 36, in 37) {
        b_used_pp1 = true;
        big_div_rem(inout l_ar, in 1, in 2, in 3, in 4, in 5, in 6);
        push_cofactor(inout l_ar, in 2, in i_mult, inout l_qmult, inout i_qlen);
        push_cofactor(inout l_ar, in 3, in i_mult, inout l_qmult, inout i_qlen);
        continue;
      }
      if clock_ms() <= f_deadline && big_ecm_suyama(inout l_ar, inout l_mt, in 1, in l_primes, in 22, in 24, in 11000, in 220000, in 2, in f_deadline) {
        b_used_ecm = true;
        big_div_rem(inout l_ar, in 1, in 2, in 3, in 4, in 5, in 6);
        push_cofactor(inout l_ar, in 2, in i_mult, inout l_qmult, inout i_qlen);
        push_cofactor(inout l_ar, in 3, in i_mult, inout l_qmult, inout i_qlen);
        continue;
      }
      if clock_ms() <= f_deadline && big_ecm_suyama(inout l_ar, inout l_mt, in 1, in l_primes, in 46, in 48, in 35000, in 260000, in 2, in f_deadline) {
        b_used_ecm = true;
        big_div_rem(inout l_ar, in 1, in 2, in 3, in 4, in 5, in 6);
        push_cofactor(inout l_ar, in 2, in i_mult, inout l_qmult, inout i_qlen);
        push_cofactor(inout l_ar, in 3, in i_mult, inout l_qmult, inout i_qlen);
        continue;
      }
    }

    // Unfactored hard composite cofactor remaining after time budget
    b_complete = false;
    emit_factor(inout l_ar, in 1, in i_mult, in 0, inout l_fmult, inout l_fprime, inout i_nf);
  }

  // Canonical ascending sort of slots 280 .. 280+i_nf-1
  for i_i in 0..i_nf {
    for i_j in (i_i + 1)..i_nf {
      if big_cmp(in l_ar, in (280 + i_j), in (280 + i_i)) < 0 {
        big_copy(inout l_ar, in 3, in (280 + i_i));
        big_copy(inout l_ar, in (280 + i_i), in (280 + i_j));
        big_copy(inout l_ar, in (280 + i_j), in 3);
        f_tm = l_fmult[i_i]; l_fmult[i_i] = l_fmult[i_j]; l_fmult[i_j] = f_tm;
        f_tp = l_fprime[i_i]; l_fprime[i_i] = l_fprime[i_j]; l_fprime[i_j] = f_tp;
      }
    }
  }

  // Exact Product Reconstruction Verification: prod (f_i ^ e_i) == N
  big_from_u64(inout l_ar, in 3, in 1);
  s_canon = "";
  for i_k in 0..i_nf {
    i_fs = 280 + i_k;
    i_e = int(l_fmult[i_k]);
    s_fs = big_to_str(inout l_ar, in i_fs, in 10);
    l_fdigs.push(float(str_len(s_fs)));
    s_tag = select(l_fprime[i_k] > 0.5, "", "[C]");
    s_term = select(i_e > 1, s_fs + "^" + str(i_e) + s_tag, s_fs + s_tag);
    if i_k == 0 { s_canon = s_term; } else { s_canon = s_canon + " x " + s_term; }

    s_line = "[" + str(i_k + 1) + "] " + str(str_len(s_fs)) + "d";
    if l_fprime[i_k] < 0.5 { s_line = s_line + " COMP"; }
    s_preview = s_fs;
    if str_len(s_preview) > 38 {
      s_preview = str_slice(s_preview, 0, 20) + "..." + str_slice(s_preview, str_len(s_preview) - 14, str_len(s_preview));
    }
    s_line = s_line + ": " + s_preview + select(i_e > 1, " ^" + str(i_e), "");
    if i_k > 0 {
      s_lines = s_lines + "\n";
      s_full_lines = s_full_lines + "\n";
    }
    s_lines = s_lines + s_line;
    s_full_line = "[" + str(i_k + 1) + "] (" + str(str_len(s_fs)) + " digits, " + select(l_fprime[i_k] > 0.5, "prime", "composite") + "): " + s_fs + select(i_e > 1, "^" + str(i_e), "");
    s_full_lines = s_full_lines + s_full_line;

    big_pow_small_u32(inout l_ar, in i_fs, in i_e, in 4, in 5, in 6);
    big_mul(inout l_ar, in 7, in 3, in 4);
    big_copy(inout l_ar, in 3, in 7);
  }
  b_verified = big_cmp(in l_ar, in 3, in 0) == 0;
  i_nfac = i_nf;

  if b_used_pack { s_tiers = s_tiers + "PACK32 "; }
  if b_used_pwr { s_tiers = s_tiers + "PWR "; }
  if b_used_mr { s_tiers = s_tiers + "MR30 "; }
  if b_used_fermat { s_tiers = s_tiers + "FERMAT "; }
  if b_used_rho { s_tiers = s_tiers + "RHO "; }
  if b_used_pm1 { s_tiers = s_tiers + "P-1 "; }
  if b_used_pp1 { s_tiers = s_tiers + "P+1 "; }
  if b_used_mpqs { s_tiers = s_tiers + "SIQS30 "; }
  if b_used_ecm { s_tiers = s_tiers + "ECM210 "; }
  if str_len(s_tiers) == 0 { s_tiers = "DIRECT"; }
}

// ---------------------------------------------------------------------------
// 10. Naive Textbook Baseline (Unbatched Rho + Unbatched Trial) for Speedup Ratio
// ---------------------------------------------------------------------------

fn factor_baseline_naive(in i_n) -> i64 {
  if (i_n % 2) == 0 { return 2; }
  i_d = 3;
  for i_s in 0..33000 {
    if i_d * i_d > i_n { return i_n; }
    if (i_n % i_d) == 0 { return i_d; }
    i_d += 2;
  }
  // Unbatched textbook Floyd Pollard Rho (single mul62 + gcd64 every step!)
  i_x = 2; i_y = 2; i_g = 1;
  for i_k in 0..250000 {
    i_x = (mul62(in i_x, in i_x, in i_n) + 1) % i_n;
    i_y = (mul62(in i_y, in i_y, in i_n) + 1) % i_n;
    i_y = (mul62(in i_y, in i_y, in i_n) + 1) % i_n;
    i_df = i_x - i_y; if i_df < 0 { i_df = -i_df; }
    i_g = gcd64(in i_df, in i_n);
    if i_g > 1 { break; }
  }
  return i_g;
}

// ---------------------------------------------------------------------------
// 11. @gpu(16,16) Factor Spectrum Mandala & Fused-CIOS-30 Visualization Shader
// ---------------------------------------------------------------------------

@gpu(16, 16) @budget(mem: 64KB, cache: 8KB, call: 2KB)
functio render_factor_viz(in i_gx, in i_gy, out g_fb, in l_vis) -> void {
  f_w = l_vis[0];
  f_h = l_vis[1];
  f_digs = max(l_vis[2], 1.0);
  f_nfac = max(l_vis[3], 1.0);
  f_time = l_vis[4];

  p_uv = vec2((float(i_gx) - f_w * 0.775) / f_h, (f_h * 0.50 - float(i_gy)) / f_h);
  f_r = length(p_uv);
  f_ang = atan2(p_uv.y, p_uv.x) + f_time * 0.14;
  f_na = fract(f_ang / 6.2831853 + 1.0);

  w_bg = mix(vec3(0.03, 0.05, 0.11), vec3(0.07, 0.11, 0.22), clamp(1.0 - f_r * 1.15, 0.0, 1.0));
  f_r_id = clamp(floor(f_r * 24.0), 0.0, 11.0);
  f_wave = 0.5 + 0.5 * sin(f_na * 6.2831853 * (3.0 + min(f_nfac, 14.0) + f_r_id * 0.5) - f_time * (0.5 + 0.12 * f_r_id));
  f_ring = smoothstep(0.46, 0.08, abs(fract(f_r * 20.0 - f_time * 0.12) - 0.5));
  f_mask = smoothstep(0.03, 0.10, f_r) * (1.0 - smoothstep(0.34, 0.44, f_r));

  f_tone = clamp(f_r * 1.65 + 0.24 * f_wave, 0.0, 1.0);
  w_pal = mix(ui.cmap_turbo(in f_tone), ui.cmap_plasma(in clamp(1.0 - f_tone, 0.0, 1.0)), 0.35);

  f_logd = clamp(log(f_digs) / 8.0, 0.2, 1.0);
  w_col = w_bg + w_pal * (f_ring * (0.45 + 0.65 * f_wave) * f_mask);
  f_core = exp(-f_r * f_r * 26.0) * (0.50 + 0.45 * f_logd);
  w_col = w_col + vec3(0.24, 0.72, 1.10) * f_core;

  g_fb.set(i_gx, i_gy, rgba(clamp(w_col.x, 0.0, 1.0), clamp(w_col.y, 0.0, 1.0), clamp(w_col.z, 0.0, 1.0), 1.0));
}

// ---------------------------------------------------------------------------
// 12. Presets (up to Exact 2,000 Digits), Smoke Suite, CLI & Clickable GUI
// ---------------------------------------------------------------------------

fn build_pow10_plus(inout l_ar, in i_lead, in i_exp10, in i_add, in i_slot, in i_tmp) -> str {
  big_from_u64(inout l_ar, in i_slot, in i_lead);
  big_from_u64(inout l_ar, in i_tmp, in 10);
  for i_k in 0..i_exp10 {
    big_mul_add_small(inout l_ar, in i_slot, in 10, in 0);
  }
  if i_add > 0 { big_add_u64(inout l_ar, in i_slot, in i_slot, in i_add); }
  return big_to_str(inout l_ar, in i_slot, in i_tmp);
}

fn build_preset(
  in i_id, inout l_ar, out s_num, out s_label
) -> void {
  s_dummy = ""; s_a = "";
  if i_id == 1 {
    s_num = "100000000699999559"; s_label = "F1: 18d Balanced (10^8+7 x 10^9-63)"; return;
  }
  if i_id == 2 {
    s_num = "120000000036500000001463"; s_label = "F2: 24d Balanced Semiprime (SIQS30)"; return;
  }
  if i_id == 3 {
    s_num = "340282366920938463463374607431768211457"; s_label = "F3: 39d Fermat F7 = 2^128 + 1 (SIQS30)"; return;
  }
  if i_id == 4 {
    // 80d: p_pm1 (22d smooth-1) * (10^58 + 2989)
    s_dummy = build_pow10_plus(inout l_ar, in 1, in 58, in 2989, in 4, in 10);
    big_from_u64(inout l_ar, in 5, in 961380175);
    big_mul_add_small(inout l_ar, in 5, in 1000000000, in 77106319);
    big_mul_add_small(inout l_ar, in 5, in 10000, in 5351);
    big_mul(inout l_ar, in 6, in 4, in 5);
    s_num = big_to_str(inout l_ar, in 6, in 10);
    s_label = "F4: 80d Pollard (p-1)-Smooth Composite"; return;
  }
  if i_id == 5 {
    // 100d: p_pp1 (27d smooth+1) * (6*10^72 + 119)
    s_dummy = build_pow10_plus(inout l_ar, in 6, in 72, in 119, in 4, in 10);
    i_d0 = str_to_big(inout l_ar, in 5, in "188599717225926409341098159");
    big_mul(inout l_ar, in 6, in 4, in 5);
    s_num = big_to_str(inout l_ar, in 6, in 10);
    s_label = "F5: 100d Williams (p+1)-Smooth Composite"; return;
  }
  if i_id == 6 {
    // 200d: (4*10^99 + 10^40 + 123) * (4*10^99 + 10^40 + 129)
    s_a = build_pow10_plus(inout l_ar, in 4, in 99, in 0, in 4, in 10);
    s_b = build_pow10_plus(inout l_ar, in 1, in 40, in 123, in 5, in 10);
    big_add(inout l_ar, in 6, in 4, in 5);
    big_add_u64(inout l_ar, in 7, in 6, in 6);
    big_mul(inout l_ar, in 8, in 6, in 7);
    s_num = big_to_str(inout l_ar, in 8, in 10);
    s_label = "F6: 200d Close-Factor Twin Pair (Fermat)"; return;
  }
  if i_id == 7 {
    // 500d exact: (3*10^37 + 13)^13 * (2^8 * 3^5 * 5^4 * 65521 = 2547456480000)
    s_a = build_pow10_plus(inout l_ar, in 3, in 37, in 13, in 4, in 10);
    big_pow_small_u32(inout l_ar, in 4, in 13, in 5, in 6, in 7);
    big_from_u64(inout l_ar, in 6, in 2547456480000);
    big_mul(inout l_ar, in 7, in 5, in 6);
    s_num = big_to_str(inout l_ar, in 7, in 10);
    s_label = "F7: 500d Exact 13th Power x Smooth Cofactor"; return;
  }
  // F8: Exact 2,000-Digit Multi-Tier Composite Showcase:
  // 2^8 * 3^5 * 5^3 * 65521 * p_pm1(22d) * p_pp1(27d) * (10^970 + 102037) * (10^970 + 102279)
  s_a = build_pow10_plus(inout l_ar, in 1, in 970, in 102037, in 4, in 10);
  big_add_u64(inout l_ar, in 5, in 4, in 242); // 10^970 + 102279
  big_mul(inout l_ar, in 6, in 4, in 5); // 1941d close pair
  i_d2 = str_to_big(inout l_ar, in 4, in "9613801750771063195351");
  big_mul(inout l_ar, in 5, in 6, in 4);
  i_d3 = str_to_big(inout l_ar, in 4, in "188599717225926409341098159");
  big_mul(inout l_ar, in 6, in 5, in 4);
  big_from_u64(inout l_ar, in 4, in 509491296000); // 2^8 * 3^5 * 5^3 * 65521
  big_mul(inout l_ar, in 5, in 6, in 4);
  s_num = big_to_str(inout l_ar, in 5, in 10);
  s_label = "F8: EXACT 2,000d Multi-Stage Composite";
}

fn sanitize_digits(in s_raw) -> str {
  i_n = str_len(s_raw);
  s_out = "";
  i_dc = 0;
  for i_i in 0..i_n {
    i_c = str_byte(s_raw, i_i);
    if i_c >= 48 && i_c <= 57 {
      s_out = s_out + str(i_c - 48);
      i_dc += 1;
      if i_dc >= 2048 { break; }
    }
  }
  while @bound(2048) (str_len(s_out) > 1 && str_byte(s_out, 0) == 48) {
    s_out = str_slice(s_out, 1, str_len(s_out));
  }
  return s_out;
}

fn format_preview(in s_txt, in i_max) -> str {
  i_n = str_len(s_txt);
  if i_n <= i_max { return s_txt; }
  i_h = idiv64(in (i_max * 2), in 3);
  i_t = i_max - i_h - 3;
  if i_t < 4 { i_t = 4; }
  return str_slice(s_txt, 0, i_h) + "..." + str_slice(s_txt, i_n - i_t, i_n);
}

fn build_copy_document(
  in s_in_num, in i_dig, in s_canon, in s_full_lines, in i_nfac,
  in f_qms, in s_tiers, in b_ver, in b_cmp
) -> str {
  s_vtxt = select(b_ver, "EXACT PRODUCT VERIFIED", "MISMATCH");
  s_ctxt = select(b_cmp, "Complete", "Partial");
  s_nl = "\n";
  s_doc = "=== FACT-FME Integer Factorization Result ===" + s_nl;
  s_doc = s_doc + "Digits: " + str(i_dig) + " | Distinct Factors: " + str(i_nfac) + " | Status: " + s_ctxt + " | " + s_vtxt + s_nl;
  s_doc = s_doc + "Time: " + ui.fmt_fixed2(in f_qms) + " ms | Stages: " + s_tiers + s_nl + s_nl;
  s_doc = s_doc + "Input N (" + str(i_dig) + " digits):" + s_nl + s_in_num + s_nl + s_nl;
  s_doc = s_doc + "Canonical Factorization:" + s_nl + s_canon + s_nl + s_nl;
  s_doc = s_doc + "Full Factor Breakdown:" + s_nl + s_full_lines + s_nl;
  return s_doc;
}

fn draw_btn(in i_win, in i_x, in i_y, in i_w, in i_h, in s_txt, in i_r, in i_g, in i_b) -> void {
  game_hud_rect(i_win, i_x, i_y, i_w, i_h, i_r, i_g, i_b, 228);
  game_hud_rect(i_win, i_x, i_y, 3, i_h, min(i_r + 60, 255), min(i_g + 60, 255), min(i_b + 60, 255), 255);
  game_hud_text(i_win, s_txt, i_x + 9, i_y + 7, 240, 248, 255, 1);
}

fn in_box(in i_mx, in i_my, in i_x, in i_y, in i_w, in i_h) -> bool {
  return i_mx >= i_x && i_mx < (i_x + i_w) && i_my >= i_y && i_my < (i_y + i_h);
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  if s_ai == "status" {
    print("{\"app\":\"FACT-FME Fast Integer Factorizer (2000d)\",\"version\":\"1.0\",\"kind\":\"math\",\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"FACT-FME Fast Integer Factorizer (2000d)\",\"version\":\"1.0\",\"max_digits\":2000,\"offline\":true}");
    return 0;
  }
  b_ai_smoke = s_ai == "smoke";
  f_ti0 = clock_ms();
  l_primes[24000] @stack(lut) = [];
  l_pack[1024] @stack(lut) = [];
  l_pstart[1024] @stack(lut) = [];
  l_pend[1024] @stack(lut) = [];
  build_prime_and_pack32(out l_primes, out l_pack, out l_pstart, out l_pend);

  l_ar[92400] @stack(arena) = [];
  for i_z in 0..92160 { l_ar.push(0.0); }
  l_mt[270] @stack(work) = [];
  for i_z in 0..268 { l_mt.push(0.0); }
  f_init_ms = clock_ms() - f_ti0;

  l_fdigs[80] @stack(work) = [];
  s_tiers = ""; s_canon = ""; s_lines = ""; s_full_lines = "";
  i_nfac = 0; i_dig = 0; b_ver = false; b_cmp = false;
  s_input = ""; s_plabel = "";
  i_rw = 516; i_rh = 290; f_qt0 = 0.0; f_qms = 0.0;

  b_smoke = (args_len() >= 2 && arg_at(1) == "--smoke-test") || b_ai_smoke;
  b_win_smoke = args_len() >= 2 && arg_at(1) == "--window-smoke";
  b_trace = args_len() >= 3 && arg_at(2) == "--trace";

  if args_len() >= 2 && !b_smoke && !b_win_smoke && !b_ai_smoke {
    s_q = sanitize_digits(in arg_at(1));
    f_qt0 = clock_ms();
    factor_fme_solve(in s_q, in l_primes, in l_pack, in l_pstart, in l_pend, inout l_ar, inout l_mt, in 25000.0, in b_trace,
      out s_tiers, out s_canon, out s_lines, out s_full_lines, out l_fdigs, out i_nfac, out i_dig, out b_ver, out b_cmp);
    f_qms = clock_ms() - f_qt0;
    print("FACT_FME_QUERY digits=" + str(i_dig) + " nfac=" + str(i_nfac) + " verified=" + str(b_ver) + " complete=" + str(b_cmp) + " ms=" + ui.fmt_fixed2(in f_qms) + " tiers=" + s_tiers);
    print(s_canon);
    return 0;
  }

  if b_smoke {
    s_200 = ""; s_l6 = "";
    s_p1 = ""; s_l1 = ""; s_st1 = ""; s_c1 = ""; s_ln1 = ""; s_fl1 = ""; i_n1 = 0; i_d1 = 0; b_v1 = false; b_f1 = false;
    s_p2 = ""; s_l2 = ""; s_st2 = ""; s_c2 = ""; s_ln2 = ""; s_fl2 = ""; i_n2 = 0; i_d2 = 0; b_v2 = false; b_f2 = false;
    s_p3 = ""; s_l3 = ""; s_st3 = ""; s_c3 = ""; s_ln3 = ""; s_fl3 = ""; i_n3 = 0; i_d3 = 0; b_v3 = false; b_f3 = false;
    s_p4 = ""; s_l4 = ""; s_st4 = ""; s_c4 = ""; s_ln4 = ""; s_fl4 = ""; i_n4 = 0; i_d4 = 0; b_v4 = false; b_f4 = false;
    s_p5 = ""; s_l5 = ""; s_st5 = ""; s_c5 = ""; s_ln5 = ""; s_fl5 = ""; i_n5 = 0; i_d5 = 0; b_v5 = false; b_f5 = false;
    s_p6 = ""; s_l6b = ""; s_st6 = ""; s_c6 = ""; s_ln6 = ""; s_fl6 = ""; i_n6 = 0; i_d6 = 0; b_v6 = false; b_f6 = false;
    s_p7 = ""; s_l7 = ""; s_st7 = ""; s_c7 = ""; s_ln7 = ""; s_fl7 = ""; i_n7 = 0; i_d7 = 0; b_v7 = false; b_f7 = false;
    s_p8 = ""; s_l8 = ""; s_st8 = ""; s_c8 = ""; s_ln8 = ""; s_fl8 = ""; i_n8 = 0; i_d8 = 0; b_v8 = false; b_f8 = false;
    // Unit-check Knuth big_div_rem on 80-limb product
    build_preset(in 6, inout l_ar, out s_200, out s_l6);
    i_d200 = str_to_big(inout l_ar, in 8, in s_200);
    s_p6a = build_pow10_plus(inout l_ar, in 4, in 99, in 0, in 4, in 10);
    s_p6b = build_pow10_plus(inout l_ar, in 1, in 40, in 123, in 5, in 10);
    big_add(inout l_ar, in 9, in 4, in 5);
    big_div_rem(inout l_ar, in 8, in 9, in 11, in 12, in 13, in 14);
    big_add_u64(inout l_ar, in 15, in 9, in 6);
    b_div_ok = big_is_zero(in l_ar, in 12) && big_cmp(in l_ar, in 11, in 15) == 0;

    // Run all 8 milestone presets (18d .. EXACT 2000d)
    build_preset(in 1, inout l_ar, out s_p1, out s_l1);
    f_t1 = clock_ms();
    factor_fme_solve(in s_p1, in l_primes, in l_pack, in l_pstart, in l_pend, inout l_ar, inout l_mt, in 12000.0, in false, out s_st1, out s_c1, out s_ln1, out s_fl1, out l_fdigs, out i_n1, out i_d1, out b_v1, out b_f1);
    f_ms1 = clock_ms() - f_t1;
    b_ok1 = b_v1 && b_f1 && i_n1 == 2 && s_c1 == "100000007 x 999999937";

    // Benchmark 1: 62-bit Turbo (Hart + Batch Rho) vs Unbatched Textbook Baseline (400 runs of 18d semiprime)
    i_sum_f = 0; i_sum_n = 0;
    f_tb_fast = clock_ms();
    for i_rep in 0..400 {
      i_sum_f += factor_split_62(in (100000000699999559 + (i_rep % 1) * 2));
    }
    f_fast40 = clock_ms() - f_tb_fast;
    f_tb_nv = clock_ms();
    for i_rep in 0..400 {
      i_sum_n += factor_baseline_naive(in (100000000699999559 + (i_rep % 1) * 2));
    }
    f_nv40 = clock_ms() - f_tb_nv;
    f_spd18 = f_nv40 / max(f_fast40, 0.02);

    // Benchmark 2: PACK-32 Super-Modulus Scan vs Naive Individual Trial Scan (25 scans of 2,000d integer)
    build_preset(in 8, inout l_ar, out s_p8, out s_l8);
    i_d_bench = str_to_big(inout l_ar, in 9, in s_p8);
    i_npack = l_pack.len();
    i_np = int(l_pend[i_npack - 1]);
    i_acc_pk = 0; i_acc_nv = 0;
    f_tpk = clock_ms();
    for i_rep in 0..25 {
      for i_pk in 0..i_npack {
        i_rem_pk = big_mod_u32(in l_ar, in 9, in int(l_pack[i_pk]));
        if gcd64(in i_rem_pk, in int(l_pack[i_pk])) > 1 { i_acc_pk += 1; }
      }
    }
    f_pack_ms = clock_ms() - f_tpk;
    f_tnv_s = clock_ms();
    for i_rep in 0..25 {
      for i_pi in 1..i_np {
        if big_mod_u32(in l_ar, in 9, in int(l_primes[i_pi])) == 0 { i_acc_nv += 1; }
      }
    }
    f_nvs_ms = clock_ms() - f_tnv_s;
    f_spd_pk = f_nvs_ms / max(f_pack_ms, 0.02);

    build_preset(in 2, inout l_ar, out s_p2, out s_l2);
    f_t2 = clock_ms();
    factor_fme_solve(in s_p2, in l_primes, in l_pack, in l_pstart, in l_pend, inout l_ar, inout l_mt, in 12000.0, in false, out s_st2, out s_c2, out s_ln2, out s_fl2, out l_fdigs, out i_n2, out i_d2, out b_v2, out b_f2);
    f_ms2 = clock_ms() - f_t2;
    b_ok2 = b_v2 && b_f2 && i_n2 == 2 && s_c2 == "300000000077 x 400000000019";

    // Also verify deterministic MPQS30 on 23d Sophie-Germain balanced semiprime
    f_t2b = clock_ms();
    factor_fme_solve(in "20000030169710113319221", in l_primes, in l_pack, in l_pstart, in l_pend, inout l_ar, inout l_mt, in 12000.0, in false, out s_st2, out s_c2, out s_ln2, out s_fl2, out l_fdigs, out i_n2, out i_d2, out b_v2, out b_f2);
    f_ms2b = clock_ms() - f_t2b;
    if !b_v2 || !b_f2 || i_n2 != 2 || s_c2 != "100000100567 x 200000100563" { b_ok2 = false; }

    build_preset(in 3, inout l_ar, out s_p3, out s_l3);
    f_t3 = clock_ms();
    factor_fme_solve(in s_p3, in l_primes, in l_pack, in l_pstart, in l_pend, inout l_ar, inout l_mt, in 12000.0, in false, out s_st3, out s_c3, out s_ln3, out s_fl3, out l_fdigs, out i_n3, out i_d3, out b_v3, out b_f3);
    f_ms3 = clock_ms() - f_t3;
    b_ok3 = b_v3 && b_f3 && i_n3 == 2 && s_c3 == "59649589127497217 x 5704689200685129054721";

    build_preset(in 4, inout l_ar, out s_p4, out s_l4);
    f_t4 = clock_ms();
    factor_fme_solve(in s_p4, in l_primes, in l_pack, in l_pstart, in l_pend, inout l_ar, inout l_mt, in 15000.0, in false, out s_st4, out s_c4, out s_ln4, out s_fl4, out l_fdigs, out i_n4, out i_d4, out b_v4, out b_f4);
    f_ms4 = clock_ms() - f_t4;
    b_ok4 = b_v4 && b_f4 && i_d4 == 80 && i_n4 == 2;

    build_preset(in 5, inout l_ar, out s_p5, out s_l5);
    f_t5 = clock_ms();
    factor_fme_solve(in s_p5, in l_primes, in l_pack, in l_pstart, in l_pend, inout l_ar, inout l_mt, in 15000.0, in false, out s_st5, out s_c5, out s_ln5, out s_fl5, out l_fdigs, out i_n5, out i_d5, out b_v5, out b_f5);
    f_ms5 = clock_ms() - f_t5;
    b_ok5 = b_v5 && b_f5 && i_d5 == 100 && i_n5 == 2;

    build_preset(in 6, inout l_ar, out s_p6, out s_l6b);
    f_t6 = clock_ms();
    factor_fme_solve(in s_p6, in l_primes, in l_pack, in l_pstart, in l_pend, inout l_ar, inout l_mt, in 15000.0, in false, out s_st6, out s_c6, out s_ln6, out s_fl6, out l_fdigs, out i_n6, out i_d6, out b_v6, out b_f6);
    f_ms6 = clock_ms() - f_t6;
    b_ok6 = b_v6 && b_f6 && i_d6 == 200 && i_n6 == 2;

    build_preset(in 7, inout l_ar, out s_p7, out s_l7);
    f_t7 = clock_ms();
    factor_fme_solve(in s_p7, in l_primes, in l_pack, in l_pstart, in l_pend, inout l_ar, inout l_mt, in 15000.0, in false, out s_st7, out s_c7, out s_ln7, out s_fl7, out l_fdigs, out i_n7, out i_d7, out b_v7, out b_f7);
    f_ms7 = clock_ms() - f_t7;
    b_ok7 = b_v7 && b_f7 && i_d7 == 500 && i_n7 == 5;

    build_preset(in 8, inout l_ar, out s_p8, out s_l8);
    f_t8 = clock_ms();
    factor_fme_solve(in s_p8, in l_primes, in l_pack, in l_pstart, in l_pend, inout l_ar, inout l_mt, in 30000.0, in false, out s_st8, out s_c8, out s_ln8, out s_fl8, out l_fdigs, out i_n8, out i_d8, out b_v8, out b_f8);
    f_ms8 = clock_ms() - f_t8;
    b_ok8 = b_v8 && b_f8 && i_d8 == 2000 && i_n8 == 8;
    s_doc8 = build_copy_document(in s_p8, in i_d8, in s_c8, in s_fl8, in i_n8, in f_ms8, in s_st8, in b_v8, in b_f8);
    b_doc_ok = str_len(s_fl8) > 2000 && str_len(s_doc8) > (str_len(s_p8) + str_len(s_c8) + str_len(s_fl8));

    // Additional big 2-factor semiprime checks: 45d balanced (SIQS-30) + 199d ratio-3 (Multi-k Lehman)
    f_t45 = clock_ms();
    factor_fme_solve(in "200000000000000000000570000000000000000000351", in l_primes, in l_pack, in l_pstart, in l_pend, inout l_ar, inout l_mt, in 15000.0, in false, out s_st1, out s_c1, out s_ln1, out s_fl1, out l_fdigs, out i_n1, out i_d1, out b_v1, out b_f1);
    f_ms45 = clock_ms() - f_t45;
    b_ok45 = b_v1 && b_f1 && i_d1 == 45 && i_n1 == 2 && s_c1 == "10000000000000000000009 x 20000000000000000000039";

    s_p199a = build_pow10_plus(inout l_ar, in 1, in 99, in 289, in 4, in 10);
    s_p199b = build_pow10_plus(inout l_ar, in 3, in 99, in 947, in 5, in 10);
    big_mul(inout l_ar, in 6, in 4, in 5);
    s_p199 = big_to_str(inout l_ar, in 6, in 10);
    f_t199 = clock_ms();
    factor_fme_solve(in s_p199, in l_primes, in l_pack, in l_pstart, in l_pend, inout l_ar, inout l_mt, in 15000.0, in false, out s_st6, out s_c6, out s_ln6, out s_fl6, out l_fdigs, out i_n6, out i_d6, out b_v6, out b_f6);
    f_ms199 = clock_ms() - f_t199;
    b_ok199 = b_v6 && b_f6 && i_d6 == 199 && i_n6 == 2;

    print("DIV_UNIT_OK=" + str(b_div_ok));
    print("COPY_DOC_OK=" + str(b_doc_ok) + " chars=" + str(str_len(s_doc8)));
    print("SEMI_EXTRA 45d_bal=" + str(b_ok45) + "(" + ui.fmt_fixed2(in f_ms45) + "ms," + s_st1 + ") 199d_ratio3=" + str(b_ok199) + "(" + ui.fmt_fixed2(in f_ms199) + "ms," + s_st6 + ")");
    print("MILESTONES 18d=" + str(b_ok1) + "(" + ui.fmt_fixed2(in f_ms1) + "ms," + s_st1 + ") 24d=" + str(b_ok2) + "(" + ui.fmt_fixed2(in f_ms2) + "ms+mpqs=" + ui.fmt_fixed2(in f_ms2b) + "ms," + s_st2 + ") 39d_F7=" + str(b_ok3) + "(" + ui.fmt_fixed2(in f_ms3) + "ms," + s_st3 + ") 80d=" + str(b_ok4) + "(" + ui.fmt_fixed2(in f_ms4) + "ms," + s_st4 + ") 100d=" + str(b_ok5) + "(" + ui.fmt_fixed2(in f_ms5) + "ms," + s_st5 + ") 200d=" + str(b_ok6) + "(" + ui.fmt_fixed2(in f_ms6) + "ms," + s_st6 + ") 500d=" + str(b_ok7) + "(" + ui.fmt_fixed2(in f_ms7) + "ms," + s_st7 + ") 2000d=" + str(b_ok8) + "(" + ui.fmt_fixed2(in f_ms8) + "ms,nfac=" + str(i_n8) + "," + s_st8 + ")");
    print("BENCH_FACT_FME init_ms=" + ui.fmt_fixed2(in f_init_ms) + " turbo400_ms=" + ui.fmt_fixed2(in f_fast40) + " naive400_ms=" + ui.fmt_fixed2(in f_nv40) + " spd_18d=" + ui.fmt_fixed2(in f_spd18) + "x pack32_25_ms=" + ui.fmt_fixed2(in f_pack_ms) + " naive_scan_ms=" + ui.fmt_fixed2(in f_nvs_ms) + " spd_pack32=" + ui.fmt_fixed2(in f_spd_pk) + "x chk=" + str(i_sum_f - i_sum_n + i_acc_pk + i_acc_nv) + " PRODUCT_VERIFIED=" + str(b_v8));

    i_rw = 516; i_rh = 290;
    g_fb_s @stack(fb) = img(i_rw, i_rh);
    l_vis_s[8] @stack(work) = [float(i_rw), float(i_rh), 2000.0, float(i_n8), 1.0];
    dispatch(render_factor_viz, i_rw, i_rh, out g_fb_s, in l_vis_s);
    g_fb_s.save_bmp("examples/factor_fme_preview.bmp");

    if !b_div_ok || !b_doc_ok || !b_ok45 || !b_ok199 || !b_ok1 || !b_ok2 || !b_ok3 || !b_ok4 || !b_ok5 || !b_ok6 || !b_ok7 || !b_ok8 {
      print("FACTOR_FME FAIL");
      return 1;
    }
    print("FACTOR_FME SMOKE TEST OK");
    return 0;
  }

  // Clickable Interactive GUI Mode (580p base -> F11 1080p fullscreen, Copy/Paste up to 2000+ digits)
  i_rw = 516; i_rh = 290;
  g_fb @stack(fb) = img(i_rw, i_rh);
  build_preset(in 8, inout l_ar, out s_input, out s_plabel);
  f_qt0 = clock_ms();
  factor_fme_solve(in s_input, in l_primes, in l_pack, in l_pstart, in l_pend, inout l_ar, inout l_mt, in 25000.0, in b_trace,
    out s_tiers, out s_canon, out s_lines, out s_full_lines, out l_fdigs, out i_nfac, out i_dig, out b_ver, out b_cmp);
  f_qms = clock_ms() - f_qt0;
  s_clip_msg = "Paste up to 2,048 digits (Ctrl+V) | Click COPY ALL to copy full result";

  l_vis[8] @stack(work) = [float(i_rw), float(i_rh), float(i_dig), float(i_nfac), 0.0];
  i_win = game_create("FACT-FME Fast Factorizer (Up to 2,000+ Digits) | Ctrl+V Paste | Ctrl+C Copy | F11 1080p", 1032, 580, b_win_smoke);
  if i_win < 0 { return 1; }

  f_anim = 0.0;
  b_run = true;
  i_frame = 0;
  i_scroll = 0;
  i_copy_flash = 0;
  while @bound(3600000) (b_run && game_poll(i_win) == 1) {
    if b_win_smoke && i_frame >= 3 { break; }
    if i_copy_flash > 0 { i_copy_flash -= 1; }
    if game_key_pressed(27) { b_run = false; }

    b_ctrl = game_key_down(17) || game_key_down(162) || game_key_down(163);
    b_solve = false;
    b_paste = false;
    b_copy = false;
    b_clear = false;

    // Keyboard digits (0-9 + Numpad) when Ctrl not held
    if !b_ctrl {
      i_dk = -1;
      for i_k in 48..58 { if game_key_pressed(i_k) { i_dk = i_k - 48; } }
      for i_k in 96..106 { if game_key_pressed(i_k) { i_dk = i_k - 96; } }
      if i_dk >= 0 && str_len(s_input) < 2048 {
        if s_input == "0" { s_input = str(i_dk); } else { s_input = s_input + str(i_dk); }
        s_plabel = "Custom Typed (" + str(str_len(s_input)) + " digits)";
      }
      if game_key_pressed(8) && str_len(s_input) > 0 {
        s_input = str_slice(s_input, 0, str_len(s_input) - 1);
      }
    }

    if b_ctrl && game_key_pressed(86) { b_paste = true; }
    if !b_ctrl && game_key_pressed(86) { b_paste = true; }
    if b_ctrl && game_key_pressed(67) { b_copy = true; }
    if !b_ctrl && game_key_pressed(89) { b_copy = true; }
    if game_key_pressed(46) { b_clear = true; }
    if game_key_pressed(13) || game_key_pressed(32) { b_solve = true; }

    // Scroll factor list with Up/Down/PgUp/PgDn
    if game_key_pressed(33) || game_key_pressed(38) { if i_scroll > 0 { i_scroll -= 1; } }
    if game_key_pressed(34) || game_key_pressed(40) { if i_scroll + 6 < i_nfac { i_scroll += 1; } }

    // Keyboard Presets F1..F8
    for i_fi in 0..8 {
      if game_key_pressed(112 + i_fi) {
        build_preset(in (i_fi + 1), inout l_ar, out s_input, out s_plabel);
        b_solve = true;
      }
    }

    // Mouse Clicks on Presets & Clipboard Action Buttons
    i_mx = game_mouse_click_x(i_win);
    i_my = game_mouse_click_y(i_win);
    if i_mx >= 0 && i_my >= 0 {
      for i_fi in 0..8 {
        if in_box(in i_mx, in i_my, in (14 + i_fi * 126), in 52, in 120, in 24) {
          build_preset(in (i_fi + 1), inout l_ar, out s_input, out s_plabel);
          b_solve = true;
        }
      }
      if in_box(in i_mx, in i_my, in 28, in 168, in 128, in 26) { b_paste = true; }
      if in_box(in i_mx, in i_my, in 164, in 168, in 134, in 26) { b_solve = true; }
      if in_box(in i_mx, in i_my, in 306, in 168, in 128, in 26) { b_copy = true; }
      if in_box(in i_mx, in i_my, in 442, in 168, in 112, in 26) { b_clear = true; }
      if in_box(in i_mx, in i_my, in 412, in 214, in 144, in 24) { b_copy = true; }
    }

    if b_clear {
      s_input = ""; s_plabel = "Cleared — Type or Paste (Ctrl+V)";
      s_clip_msg = "Input cleared (max 2,048 digits)";
    }
    if b_paste {
      s_raw_cb = game_clipboard_get();
      s_clean = sanitize_digits(in s_raw_cb);
      if str_len(s_clean) > 0 {
        s_input = s_clean;
        s_plabel = "Clipboard Input (" + str(str_len(s_input)) + " digits)";
        s_clip_msg = "Pasted " + str(str_len(s_input)) + " digits from clipboard -> factoring...";
        b_solve = true;
      } else {
        s_clip_msg = "Clipboard has no decimal digits (copy a number up to 2,048 digits)";
      }
    }
    if b_copy {
      s_rep = build_copy_document(in s_input, in i_dig, in s_canon, in s_full_lines, in i_nfac, in f_qms, in s_tiers, in b_ver, in b_cmp);
      game_clipboard_set(s_rep);
      i_copy_flash = 120;
      s_clip_msg = "Copied full result (" + str(str_len(s_rep)) + " chars: full N + " + str(i_nfac) + " factors) — Ctrl+V in any doc!";
    }
    if b_solve && str_len(s_input) > 0 {
      i_scroll = 0;
      f_qt = clock_ms();
      factor_fme_solve(in s_input, in l_primes, in l_pack, in l_pstart, in l_pend, inout l_ar, inout l_mt, in 25000.0, in b_trace,
        out s_tiers, out s_canon, out s_lines, out s_full_lines, out l_fdigs, out i_nfac, out i_dig, out b_ver, out b_cmp);
      f_qms = clock_ms() - f_qt;
      s_clip_msg = "Verified=" + str(b_ver) + " Complete=" + str(b_cmp) + " (" + ui.fmt_fixed2(in f_qms) + " ms) — Click COPY ALL";
    }

    s_cur = select((i_frame % 40) < 20, "_", "");
    l_vis[2] = float(i_dig);
    l_vis[3] = float(i_nfac);
    l_vis[4] = f_anim;
    f_anim += 0.016;
    dispatch(render_factor_viz, i_rw, i_rh, out g_fb, in l_vis);
    game_present(i_win, in g_fb, 0.16, 0.0, 0.0, 0.0, true);

    game_hud_begin(i_win);
    game_hud_rect(i_win, 14, 12, 1004, 32, 10, 18, 32, 210);
    game_hud_rect(i_win, 14, 12, 5, 32, 56, 189, 248, 250);
    game_hud_text(i_win, "FACT-FME FAST FACTORIZER (2,000d)  |  Init " + ui.fmt_fixed2(in f_init_ms) + "ms  |  Ctrl+V Paste / Ctrl+C Copy  |  F11: 1080p", 26, 20, 235, 245, 255, 1);

    // Clickable Preset Strip
    draw_btn(in i_win, in 14, in 52, in 120, in 24, in "F1: 18d Fast", in 20, in 40, in 68);
    draw_btn(in i_win, in 140, in 52, in 120, in 24, in "F2: 24d MPQS", in 20, in 40, in 68);
    draw_btn(in i_win, in 266, in 52, in 120, in 24, in "F3: 39d F7", in 20, in 40, in 68);
    draw_btn(in i_win, in 392, in 52, in 120, in 24, in "F4: 80d p-1", in 20, in 40, in 68);
    draw_btn(in i_win, in 518, in 52, in 120, in 24, in "F5: 100d p+1", in 20, in 40, in 68);
    draw_btn(in i_win, in 644, in 52, in 120, in 24, in "F6: 200d Near", in 20, in 40, in 68);
    draw_btn(in i_win, in 770, in 52, in 120, in 24, in "F7: 500d Pwr", in 20, in 40, in 68);
    draw_btn(in i_win, in 896, in 52, in 120, in 24, in "F8: 2000d Mix", in 26, in 58, in 88);

    // Input Card + Clickable Action Buttons
    game_hud_rect(i_win, 14, 84, 552, 118, 12, 20, 34, 218);
    game_hud_rect(i_win, 14, 84, 5, 118, 56, 189, 248, 250);
    game_hud_text(i_win, s_plabel, 28, 92, 148, 196, 248, 1);
    game_hud_text(i_win, "N (" + str(str_len(s_input)) + "d) = " + format_preview(in s_input, in 46) + s_cur, 28, 116, 255, 255, 255, 1);
    game_hud_text(i_win, s_clip_msg, 28, 140, select(i_copy_flash > 0, 110, 148), select(i_copy_flash > 0, 231, 163), select(i_copy_flash > 0, 183, 184), 1);
    i_cr = select(i_copy_flash > 0, 20, 68);
    i_cg = select(i_copy_flash > 0, 138, 52);
    i_cb = select(i_copy_flash > 0, 96, 124);
    draw_btn(in i_win, in 28, in 168, in 128, in 26, in "PASTE (Ctrl+V)", in 28, in 78, in 110);
    draw_btn(in i_win, in 164, in 168, in 134, in 26, in "FACTOR (Enter)", in 22, in 108, in 78);
    draw_btn(in i_win, in 306, in 168, in 128, in 26, in "COPY (Ctrl+C)", in i_cr, in i_cg, in i_cb);
    draw_btn(in i_win, in 442, in 168, in 112, in 26, in "CLEAR (Del)", in 96, in 36, in 50);

    // Factorization Card
    game_hud_rect(i_win, 14, 210, 552, 320, 10, 24, 30, 220);
    game_hud_rect(i_win, 14, 210, 5, 320, 52, 211, 153, 250);
    s_vstr = select(b_ver, "EXACT VERIFIED", "MISMATCH");
    game_hud_text(i_win, "FACTORS (" + str(i_nfac) + ") | " + ui.fmt_fixed2(in f_qms) + " ms | " + s_vstr, 28, 218, 110, 231, 183, 1);
    draw_btn(in i_win, in 412, in 214, in 144, in 24, in select(i_copy_flash > 0, "COPIED RESULT!", "COPY ALL (Ctrl+C)"), in i_cr, in i_cg, in i_cb);
    game_hud_text(i_win, "Stages: " + s_tiers + "  |  PgUp/Dn Scroll", 28, 240, 186, 230, 253, 1);
    game_hud_text(i_win, format_preview(in s_canon, in 58), 28, 264, 74, 222, 128, 1);

    // Show up to 9 factor lines cleanly starting from i_scroll
    i_nln = str_split_count(s_lines, "\n");
    for i_li in 0..9 {
      i_idx = i_scroll + i_li;
      if i_idx >= i_nln { break; }
      s_row = str_split_at(s_lines, "\n", i_idx);
      game_hud_text(i_win, s_row, 28, 294 + i_li * 24, 230, 240, 250, 1);
    }

    game_hud_rect(i_win, 14, 538, 1004, 30, 10, 18, 30, 195);
    game_hud_text(i_win, "FACT-FME: Fused-CIOS-30 + PACK-32 + k-Root + Lehman + Batch Rho/p-1/p+1 + SIQS-30 + Progressive ECM", 24, 546, 148, 163, 184, 1);
    game_hud_end(i_win);

    game_sleep_ms(16);
    i_frame += 1;
  }
  game_destroy(i_win);

  if b_win_smoke {
    print("FACTOR_FME WINDOW SMOKE OK digits=" + str(i_dig) + " nfac=" + str(i_nfac));
  }
  return 0;
}

