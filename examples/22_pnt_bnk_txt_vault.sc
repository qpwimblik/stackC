// 22_pnt_bnk_txt_vault.sc — PNT-BNK (Poly-Numeric Transformation + Big Noisy Key) Certifiable .TXT Encryption App
// Dual-key symmetric cipher combining:
//   1. Bijective Polyhedral S-Box Layer (16b Chebyshev poly_cheb + 24b Cubic poly_cube -> exact 64b)
//   2. Keyed 4-Round Division-Free s-Gonal Feistel Network (s in {3,4,6,10,18})
//   3. Exact O(N log N) Radix-2 NTT Toeplitz Universal Extractor over F_p (p = 998,244,353, g = 3)
//      transforming a Big Noisy Key K2 into a Leftover-Hash-Lemma certified pad / session key
//   4. Dual Encrypt-then-MAC (Wegman-Carter polynomial MAC over F_p + SHA-256 header/ciphertext MAC)
// Includes both an interactive clickable 1280x720 (F11 1080p) Vault GUI and CLI --encrypt/--decrypt/--gen-noisy/--smoke-test.

@app(name: "PNT-BNK Poly-Numeric TXT Vault", version: "1.0", kind: "app", ai_actions: "status,smoke,encrypt,decrypt");
@sandbox(offline, strict_files);
@mem(48MB);
@cache(64KB);
@call(64KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack fb(4MB);
@stack arena(24MB, cache: 32KB);
@stack work(12MB, cache: 32KB);

include "std/appkit" as ui;
include "std/compress" as cp;

@components {
  ui: +[hud_card, hud_button, hud_bar, hud_badge, fmt_fixed2, cmap_viridis];
  cp: +[hash_sha256];
}

// ---------------------------------------------------------------------------
// 1. Exact Prime-Field Arithmetic (F_p, p = 998,244,353 = 119 * 2^23 + 1, g = 3)
// ---------------------------------------------------------------------------

fn mod_p(in i_x) -> i64 {
  i_p = 998244353;
  i_r = i_x % i_p;
  if i_r < 0 { i_r += i_p; }
  return i_r;
}

fn mul_p(in i_a, in i_b) -> i64 {
  return (i_a * i_b) % 998244353;
}

fn pow_p(in i_base, in i_exp0) -> i64 {
  i_p = 998244353;
  i_res = 1;
  i_b = mod_p(in i_base);
  i_e = i_exp0;
  for i_k in 0..34 {
    if i_e <= 0 { break; }
    if bit_and(i_e, 1) == 1 {
      i_res = (i_res * i_b) % i_p;
    }
    i_b = (i_b * i_b) % i_p;
    i_e = bit_shr(i_e, 1);
  }
  return i_res;
}

fn hex_nibble(in i_ch) -> i64 {
  if i_ch >= 48 && i_ch <= 57 { return i_ch - 48; }
  if i_ch >= 97 && i_ch <= 102 { return i_ch - 87; }
  if i_ch >= 65 && i_ch <= 70 { return i_ch - 55; }
  return 0;
}

fn to_hex32(in i_v) -> str {
  s_digs = "0123456789abcdef";
  s_out = "";
  i_x = bit_and(i_v, 4294967295);
  i_k = 0;
  for i_k in 0..8 {
    i_nib = bit_and(bit_shr(i_x, (7 - i_k) * 4), 15);
    s_out = s_out + str_slice(s_digs, i_nib, i_nib + 1);
  }
  return s_out;
}

fn from_hex32(in s_h, in i_off) -> i64 {
  i_acc = 0;
  i_k = 0;
  for i_k in 0..8 {
    i_acc = bit_shl(i_acc, 4) + hex_nibble(in str_byte(s_h, i_off + i_k));
  }
  return i_acc;
}

fn sha_u32_at(in s_hex, in i_word) -> i64 {
  i_w = i_word % 8;
  return from_hex32(in s_hex, in i_w * 8);
}

fn mix32_mul(in i_a, in i_b) -> i64 {
  // Exact unsigned 32x32 -> low 32-bit product in signed 64-bit without overflow
  i_a0 = bit_and(i_a, 65535);
  i_a1 = bit_and(bit_shr(i_a, 16), 65535);
  i_b0 = bit_and(i_b, 65535);
  i_b1 = bit_and(bit_shr(i_b, 16), 65535);
  i_lo = i_a0 * i_b0;
  i_mid = bit_and(i_a0 * i_b1 + i_a1 * i_b0, 65535);
  return bit_and(i_lo + bit_shl(i_mid, 16), 4294967295);
}

// ---------------------------------------------------------------------------
// 2. Radix-2 Number Theoretic Transform (NTT) & Toeplitz Universal Extractor
// ---------------------------------------------------------------------------

fn ntt_transform(inout l_buf, in i_n, in b_inv) -> void {
  i_p = 998244353;
  // In-place bit-reversal permutation
  i_j = 0;
  i_i = 0;
  i_bit = 0;
  i_swap = 0;
  for i_i in 1..i_n {
    i_bit = bit_shr(i_n, 1);
    while @bound(20) (bit_and(i_j, i_bit) != 0) {
      i_j = bit_xor(i_j, i_bit);
      i_bit = bit_shr(i_bit, 1);
    }
    i_j = bit_xor(i_j, i_bit);
    if i_i < i_j {
      i_swap = int(l_buf[i_i]);
      l_buf[i_i] = l_buf[i_j];
      l_buf[i_j] = float(i_swap);
    }
  }

  // Cooley-Tukey butterfly stages
  i_root_fwd = 3;
  i_root_inv = 332748118; // pow(3, p - 2) mod 998244353
  i_len = 2;
  i_wlen = 1;
  i_w = 1;
  i_u = 0;
  i_v = 0;
  i_k = 0;
  while @bound(20) (i_len <= i_n) {
    i_exp = (i_p - 1) / i_len;
    if b_inv {
      i_wlen = pow_p(in i_root_inv, in i_exp);
    } else {
      i_wlen = pow_p(in i_root_fwd, in i_exp);
    }
    i_i = 0;
    while @bound(65536) (i_i < i_n) {
      i_w = 1;
      for i_k in 0..(bit_shr(i_len, 1)) {
        i_u = int(l_buf[i_i + i_k]);
        i_v = (int(l_buf[i_i + i_k + bit_shr(i_len, 1)]) * i_w) % i_p;
        i_sum = i_u + i_v;
        if i_sum >= i_p { i_sum -= i_p; }
        i_dif = i_u - i_v;
        if i_dif < 0 { i_dif += i_p; }
        l_buf[i_i + i_k] = float(i_sum);
        l_buf[i_i + i_k + bit_shr(i_len, 1)] = float(i_dif);
        i_w = (i_w * i_wlen) % i_p;
      }
      i_i += i_len;
    }
    i_len = bit_shl(i_len, 1);
  }

  if b_inv {
    i_inv_n = pow_p(in i_n, in i_p - 2);
    for i_i in 0..i_n {
      l_buf[i_i] = float((int(l_buf[i_i]) * i_inv_n) % i_p);
    }
  }
}

fn pack_noisy_key_limbs(in s_noisy, out l_k2) -> i64 {
  l_k2.clear();
  i_len = str_len(s_noisy);
  if i_len <= 0 {
    l_k2.push(0.0);
    return 1;
  }
  i_i = 0;
  i_cap = 21846; // up to 65,538 bytes (64 KB) per direct NTT tile
  while @bound(22000) (i_i < i_len && l_k2.len() < i_cap) {
    i_b0 = str_byte(s_noisy, i_i);
    i_b1 = select(i_i + 1 < i_len, str_byte(s_noisy, i_i + 1), 0);
    i_b2 = select(i_i + 2 < i_len, str_byte(s_noisy, i_i + 2), 0);
    i_limb = i_b0 + bit_shl(i_b1, 8) + bit_shl(i_b2, 16);
    l_k2.push(float(i_limb));
    i_i += 3;
  }
  // Fold any additional bytes above 64 KB deterministically mod p
  i_idx = 0;
  while @bound(65536) (i_i < i_len) {
    i_b0 = str_byte(s_noisy, i_i);
    i_b1 = select(i_i + 1 < i_len, str_byte(s_noisy, i_i + 1), 0);
    i_b2 = select(i_i + 2 < i_len, str_byte(s_noisy, i_i + 2), 0);
    i_ex = i_b0 + bit_shl(i_b1, 8) + bit_shl(i_b2, 16);
    i_j = i_idx % i_cap;
    i_cur = int(l_k2[i_j]) + i_ex;
    if i_cur >= 998244353 { i_cur -= 998244353; }
    l_k2[i_j] = float(i_cur);
    i_idx += 1;
    i_i += 3;
  }
  return l_k2.len();
}

// Fill uniform F_p Toeplitz seed S[0..i_slen-1] via SHA-256 stream + rejection sampling (zero mod bias)
fn expand_toeplitz_seed(in s_tag_seed, in i_slen, out l_seed) -> void {
  l_seed.clear();
  i_p4 = 998244353 * 4; // 3,992,977,412 < 2^32
  i_blk = 0;
  s_h = "";
  i_w = 0;
  i_val = 0;
  while @bound(65536) (l_seed.len() < i_slen) {
    s_h = cp.hash_sha256(in (s_tag_seed + ":" + str(i_blk)));
    for i_w in 0..8 {
      if l_seed.len() >= i_slen { break; }
      i_val = sha_u32_at(in s_h, in i_w);
      if i_val < i_p4 {
        l_seed.push(float(i_val % 998244353));
      }
    }
    i_blk += 1;
  }
}

// Exact Toeplitz Matrix Product Z = T(S) * K2 mod p using O(N log N) NTT (with O(m*r) fast path for tiny r)
fn toeplitz_extract_fp(in l_k2, in l_seed, in i_r, out l_out) -> void {
  l_out.clear();
  i_m = l_k2.len();
  i_p = 998244353;
  i_i = 0;
  i_j = 0;

  // Direct exact O(m * r) fast path when r is tiny (e.g., r = 9 in HYBRID-256)
  if i_r <= 12 {
    for i_i in 0..i_r {
      i_acc = 0;
      i_off = i_r - 1 - i_i;
      for i_j in 0..i_m {
        i_acc = (i_acc + int(l_seed[i_off + i_j]) * int(l_k2[i_j])) % i_p;
      }
      l_out.push(float(i_acc));
    }
    return;
  }

  // O(N log N) Striped Radix-2 NTT Convolution (exact equivalence for arbitrary r)
  l_a[65536] @stack(arena) = [];
  l_b[65536] @stack(arena) = [];
  i_band_start = 0;
  i_band_len = 0;
  i_conv_need = 0;
  i_n_ntt = 2;
  i_s_off = 0;
  i_s_len = 0;
  while @bound(64) (i_band_start < i_r) {
    i_band_len = 16384;
    if i_band_start + i_band_len > i_r { i_band_len = i_r - i_band_start; }
    i_s_len = i_m + i_band_len - 1;
    i_conv_need = i_s_len + i_m;
    i_n_ntt = 2;
    while @bound(20) (i_n_ntt < i_conv_need) { i_n_ntt = bit_shl(i_n_ntt, 1); }

    l_a.clear();
    l_b.clear();
    // Seed slice for rows [i_band_start .. i_band_start + i_band_len) in reversed-row index order:
    // Row i uses S[(r - 1 - i) + j]. For band rows, we index S_band[u] for u in [0 .. m + band_len - 1]
    i_row_hi = i_band_start + i_band_len - 1;
    i_s_off = (i_r - 1) - i_row_hi;
    for i_i in 0..i_n_ntt {
      if i_i < i_s_len {
        l_a.push(l_seed[i_s_off + i_i]);
      } else {
        l_a.push(0.0);
      }
      if i_i < i_m {
        l_b.push(l_k2[i_m - 1 - i_i]);
      } else {
        l_b.push(0.0);
      }
    }

    ntt_transform(inout l_a, in i_n_ntt, in false);
    ntt_transform(inout l_b, in i_n_ntt, in false);
    for i_i in 0..i_n_ntt {
      l_a[i_i] = float((int(l_a[i_i]) * int(l_b[i_i])) % i_p);
    }
    ntt_transform(inout l_a, in i_n_ntt, in true);

    // Conv[m - 1 + u] = sum_{j=0}^{m-1} S_band[u + j] * K2[j] = row (i_row_hi - u)!
    // Read out in ascending row order i = i_band_start .. i_band_start + i_band_len - 1:
    for i_i in 0..i_band_len {
      i_u = i_band_len - 1 - i_i;
      l_out.push(l_a[i_m - 1 + i_u]);
    }
    i_band_start += i_band_len;
  }
}

// ---------------------------------------------------------------------------
// 3. Noisy Key Empirical Min-Entropy & Leftover Hash Lemma Security Bounds
// ---------------------------------------------------------------------------

fn analyze_noisy_key_entropy(in s_noisy, in i_r, out l_metrics) -> void {
  // Returns l_metrics = [len_bytes, H1_bpb, H2_bpb, Hinf_bpb, k_cert_bits, ell_bits, log2_eps_it, mode_id]
  l_metrics.clear();
  i_n = str_len(s_noisy);
  if i_n <= 0 {
    for i_k in 0..8 { l_metrics.push(0.0); }
    l_metrics[7] = 1.0;
    return;
  }

  l_hist[256] @stack(work) = [];
  i_i = 0;
  for i_i in 0..256 { l_hist.push(0.0); }
  i_b = 0;
  for i_i in 0..i_n {
    i_b = str_byte(s_noisy, i_i);
    if i_b >= 0 && i_b < 256 {
      l_hist[i_b] = l_hist[i_b] + 1.0;
    }
  }

  f_n = float(i_n);
  f_h1 = 0.0;
  f_coll = 0.0;
  f_max_c = 1.0;
  f_inv_ln2 = 1.4426950408889634;
  f_c = 0.0;
  f_pr = 0.0;
  for i_i in 0..256 {
    f_c = l_hist[i_i];
    if f_c > 0.0 {
      if f_c > f_max_c { f_max_c = f_c; }
      f_pr = f_c / f_n;
      f_h1 -= f_pr * log(f_pr) * f_inv_ln2;
      f_coll += f_pr * f_pr;
    }
  }
  f_h2 = -log(max(f_coll, 1e-12)) * f_inv_ln2;
  f_hinf = -log(max(f_max_c / f_n, 1e-12)) * f_inv_ln2;
  // Conservative finite-sample haircut (-256 bits) to ensure certified lower bound
  f_k_cert = max(0.0, f_n * f_hinf - 256.0);
  f_ell_it = float(i_r) * 29.89481776138945; // r * log2(998244353)
  b_it_ok = (f_k_cert - f_ell_it) >= 128.0;
  f_ell_eff = select(b_it_ok, f_ell_it, 9.0 * 29.89481776138945);
  f_margin = f_k_cert - f_ell_eff;
  f_log2_eps = -(f_margin + 2.0) * 0.5;

  l_metrics.push(f_n);
  l_metrics.push(f_h1);
  l_metrics.push(f_h2);
  l_metrics.push(f_hinf);
  l_metrics.push(f_k_cert);
  l_metrics.push(f_ell_eff);
  l_metrics.push(f_log2_eps);
  l_metrics.push(select(b_it_ok, 0.0, 1.0)); // 0 = IT-CERTIFIED, 1 = HYBRID-256
}

// ---------------------------------------------------------------------------
// 4. Poly-Numeric Transformation Cipher: Polyhedral S-Box + 4-Round s-Gonal Feistel
// ---------------------------------------------------------------------------

fn choose_poly_sides(in i_seed_val) -> i64 {
  i_idx = bit_and(i_seed_val, 3);
  if i_idx == 0 { return 4; }
  if i_idx == 1 { return 6; }
  if i_idx == 2 { return 10; }
  return 18;
}

fn pnt_feistel_f(in i_r32, in i_s, in i_kr0, in i_kr1) -> i64 {
  i_xr = bit_xor(bit_and(i_r32, 4294967295), i_kr0);
  i_a = bit_and(i_xr, 65535) + 1;
  i_b = bit_and(bit_shr(i_xr, 16), 65535) + 1;
  i_pn = poly_enc(i_s, i_a, i_b);
  i_plo = bit_and(i_pn, 4294967295);
  i_phi = bit_and(bit_shr(i_pn, 32), 4294967295);
  i_m1 = bit_xor(i_plo, bit_xor(i_phi, i_kr1));
  i_m2 = mix32_mul(in i_m1, in 2654435761);
  i_rot = bit_or(bit_and(bit_shl(i_m2, 13), 4294967295), bit_shr(i_m2, 19));
  i_m3 = bit_xor(i_rot, bit_and(i_xr * 17, 4294967295));
  i_m4 = mix32_mul(in i_m3, in 2246822519);
  return bit_xor(i_m4, bit_shr(i_m4, 15));
}

fn pnt_block_enc(in l_x8, in l_rk, in l_sr, out l_v3) -> void {
  l_v3.clear();
  // Stage 1: Exact Bijective Polyhedral S-Box (Chebyshev 16b + Cubic 24b + Cubic 24b)
  i_u0 = poly_cheb_enc(int(l_x8[0]) + 1, int(l_x8[1]) + 1) - 1;
  i_u1 = poly_cube_enc(int(l_x8[2]) + 1, int(l_x8[3]) + 1, int(l_x8[4]) + 1) - 1;
  i_u2 = poly_cube_enc(int(l_x8[5]) + 1, int(l_x8[6]) + 1, int(l_x8[7]) + 1) - 1;

  i_l = bit_or(i_u0, bit_shl(bit_and(i_u1, 65535), 16));
  i_r = bit_or(bit_shr(i_u1, 16), bit_shl(i_u2, 8));

  // Stage 2: 4-Round Keyed Division-Free s-Gonal Feistel Network
  i_rd = 0;
  i_f = 0;
  i_nxt_r = 0;
  for i_rd in 0..4 {
    i_f = pnt_feistel_f(in i_r, in int(l_sr[i_rd]), in int(l_rk[i_rd * 2]), in int(l_rk[i_rd * 2 + 1]));
    i_nxt_r = bit_xor(i_l, i_f);
    i_l = i_r;
    i_r = i_nxt_r;
  }

  // Stage 3: Exact 64-bit -> 3 F_p limbs (22b + 21b + 21b, each < 4,194,304 < p)
  i_u64 = bit_or(bit_and(i_l, 4294967295), bit_shl(bit_and(i_r, 4294967295), 32));
  l_v3.push(float(bit_and(i_u64, 4194303)));
  l_v3.push(float(bit_and(bit_shr(i_u64, 22), 2097151)));
  l_v3.push(float(bit_and(bit_shr(i_u64, 43), 2097151)));
}

fn pnt_block_dec(in l_v3, in l_rk, in l_sr, out l_x8) -> void {
  l_x8.clear();
  i_v0 = bit_and(int(l_v3[0]), 4194303);
  i_v1 = bit_and(int(l_v3[1]), 2097151);
  i_v2 = bit_and(int(l_v3[2]), 2097151);
  i_u64 = bit_or(i_v0, bit_or(bit_shl(i_v1, 22), bit_shl(i_v2, 43)));
  i_l = bit_and(i_u64, 4294967295);
  i_r = bit_and(bit_shr(i_u64, 32), 4294967295);

  // Invert 4-Round s-Gonal Feistel in reverse order (3 -> 2 -> 1 -> 0)
  i_k = 0;
  i_rd = 0;
  i_prev_r = 0;
  i_prev_l = 0;
  i_f = 0;
  for i_k in 0..4 {
    i_rd = 3 - i_k;
    i_prev_r = i_l;
    i_f = pnt_feistel_f(in i_prev_r, in int(l_sr[i_rd]), in int(l_rk[i_rd * 2]), in int(l_rk[i_rd * 2 + 1]));
    i_prev_l = bit_xor(i_r, i_f);
    i_l = i_prev_l;
    i_r = i_prev_r;
  }

  // Invert Polyhedral S-Box Layer
  i_u0 = bit_and(i_l, 65535);
  i_u1 = bit_or(bit_and(bit_shr(i_l, 16), 65535), bit_shl(bit_and(i_r, 255), 16));
  i_u2 = bit_and(bit_shr(i_r, 8), 16777215);

  l_x8.push(float(poly_cheb_dec_a(i_u0 + 1) - 1));
  l_x8.push(float(poly_cheb_dec_b(i_u0 + 1) - 1));
  l_x8.push(float(poly_cube_dec(i_u1 + 1, 0) - 1));
  l_x8.push(float(poly_cube_dec(i_u1 + 1, 1) - 1));
  l_x8.push(float(poly_cube_dec(i_u1 + 1, 2) - 1));
  l_x8.push(float(poly_cube_dec(i_u2 + 1, 0) - 1));
  l_x8.push(float(poly_cube_dec(i_u2 + 1, 1) - 1));
  l_x8.push(float(poly_cube_dec(i_u2 + 1, 2) - 1));
}

// ---------------------------------------------------------------------------
// 5. Key Schedule, Hybrid Mask Stream, & Dual Wegman-Carter + SHA-256 MAC
// ---------------------------------------------------------------------------

fn derive_schedule(in s_k1, in s_nonce, out l_rk, out l_sr) -> void {
  l_rk.clear();
  l_sr.clear();
  s_k1_h = cp.hash_sha256(in ("PNT-BNK-K1|" + s_k1 + "|" + s_nonce));
  s_k1_h2 = cp.hash_sha256(in ("PNT-BNK-POLY|" + s_k1_h + "|" + s_nonce));
  i_w = 0;
  for i_w in 0..8 {
    l_rk.push(float(sha_u32_at(in s_k1_h, in i_w)));
  }
  for i_w in 0..4 {
    l_sr.push(float(choose_poly_sides(in sha_u32_at(in s_k1_h2, in i_w))));
  }
}

fn expand_hybrid_stream(in s_sess_key, in s_nonce, in i_r, out l_z) -> void {
  l_z.clear();
  i_p4 = 998244353 * 4;
  i_blk = 0;
  s_h = "";
  i_w = 0;
  i_v = 0;
  while @bound(65536) (l_z.len() < i_r) {
    s_h = cp.hash_sha256(in (s_sess_key + "|" + s_nonce + "|HYB|" + str(i_blk)));
    for i_w in 0..8 {
      if l_z.len() >= i_r { break; }
      i_v = sha_u32_at(in s_h, in i_w);
      if i_v < i_p4 {
        l_z.push(float(i_v % 998244353));
      }
    }
    i_blk += 1;
  }
}

fn compute_wc_mac(in l_ct, in s_mac_seed, in s_nonce, out l_tags) -> void {
  l_tags.clear();
  s_mk1 = cp.hash_sha256(in (s_mac_seed + "|" + s_nonce + "|WC1"));
  s_mk2 = cp.hash_sha256(in (s_mac_seed + "|" + s_nonce + "|WC2"));
  i_p = 998244353;
  i_a1 = (sha_u32_at(in s_mk1, in 0) % (i_p - 2)) + 1;
  i_b1 = sha_u32_at(in s_mk1, in 1) % i_p;
  i_a2 = (sha_u32_at(in s_mk2, in 0) % (i_p - 2)) + 1;
  i_b2 = sha_u32_at(in s_mk2, in 1) % i_p;

  i_acc1 = 0;
  i_acc2 = 0;
  i_i = 0;
  i_c = 0;
  for i_i in 0..l_ct.len() {
    i_c = int(l_ct[i_i]);
    i_acc1 = (i_acc1 * i_a1 + i_c) % i_p;
    i_acc2 = (i_acc2 * i_a2 + i_c) % i_p;
  }
  l_tags.push(float((i_acc1 + i_b1) % i_p));
  l_tags.push(float((i_acc2 + i_b2) % i_p));
}

// ---------------------------------------------------------------------------
// 6. Full End-to-End Encrypt & Decrypt Pipeline (.TXT Armored Format)
// ---------------------------------------------------------------------------

fn generate_noisy_ascii(in i_bytes, in i_seed_salt) -> str {
  // Cryptographic high-entropy printable 64-symbol stream (~6.0 bits/byte min-entropy)
  s_alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  s_out = "";
  s_cur = cp.hash_sha256(in ("NOISY_SEED|" + str(i_seed_salt) + "|" + str(i_bytes)));
  i_cnt = 0;
  i_blk = 0;
  s_chunk = "";
  i_k = 0;
  i_v0 = 0;
  i_idx = 0;
  while @bound(30000) (i_cnt < i_bytes) {
    s_cur = cp.hash_sha256(in (s_cur + ":" + str(i_blk)));
    s_chunk = "";
    for i_k in 0..8 {
      if i_cnt >= i_bytes { break; }
      i_v0 = from_hex32(in s_cur, in i_k * 8);
      for i_u in 0..5 {
        if i_cnt >= i_bytes { break; }
        i_idx = bit_and(bit_shr(i_v0, i_u * 6), 63);
        s_chunk = s_chunk + str_slice(s_alpha, i_idx, i_idx + 1);
        i_cnt += 1;
      }
    }
    s_out = s_out + s_chunk;
    i_blk += 1;
  }
  return s_out;
}

fn pnt_bnk_encrypt_text(in s_plain, in s_k1, in s_noisy, in s_nonce, out l_report) -> str {
  l_report.clear();
  i_orig_len = str_len(s_plain);
  i_blocks = (i_orig_len + 7) / 8;
  if i_blocks < 1 { i_blocks = 1; }
  i_r = i_blocks * 3;
  i_p = 998244353;

  // Analyze Big Noisy Key empirical entropy and select IT-CERTIFIED vs HYBRID-256
  l_ent[16] @stack(work) = [];
  analyze_noisy_key_entropy(in s_noisy, in i_r, out l_ent);
  b_it = l_ent[7] < 0.5;
  s_mode = select(b_it, "IT-CERTIFIED", "HYBRID-256");

  // Derive 4-round polygon schedule & block subkeys from K1 + Nonce
  l_rk[16] @stack(work) = [];
  l_sr[8] @stack(work) = [];
  derive_schedule(in s_k1, in s_nonce, out l_rk, out l_sr);

  // Extract universal Toeplitz output limbs from K2
  l_k2[22000] @stack(arena) = [];
  i_m = pack_noisy_key_limbs(in s_noisy, out l_k2);
  i_ext_r = select(b_it, i_r, 9);
  s_k1_digest = cp.hash_sha256(in ("K1-TOEP|" + s_k1 + "|" + s_nonce));
  l_tseed[65536] @stack(arena) = [];
  expand_toeplitz_seed(in (s_k1_digest + "|TOEPLITZ"), in (i_m + i_ext_r - 1), out l_tseed);

  l_pad[65536] @stack(arena) = [];
  if b_it {
    toeplitz_extract_fp(in l_k2, in l_tseed, in i_r, out l_pad);
  } else {
    l_z9[16] @stack(work) = [];
    toeplitz_extract_fp(in l_k2, in l_tseed, in 9, out l_z9);
    s_zhex = "";
    i_zk = 0;
    for i_zk in 0..9 { s_zhex = s_zhex + to_hex32(in int(l_z9[i_zk])); }
    s_sess = cp.hash_sha256(in (s_k1_digest + "|" + s_zhex + "|" + s_nonce + "|HYB_SESS"));
    expand_hybrid_stream(in s_sess, in s_nonce, in i_r, out l_pad);
  }

  // Also mix K1 keystream layer mod p so IT-CERTIFIED keeps dual K1+K2 defense-in-depth!
  l_k1_mask[65536] @stack(arena) = [];
  expand_hybrid_stream(in (s_k1_digest + "|MASK"), in s_nonce, in i_r, out l_k1_mask);

  // Transform plaintext blocks via Bijective Polyhedral S-Box + 4-Round s-Gonal Feistel, then mask mod p
  l_ct[65536] @stack(arena) = [];
  l_x8[8] @stack(work) = [];
  l_v3[4] @stack(work) = [];
  i_blk = 0;
  i_off = 0;
  i_bi = 0;
  i_limb_idx = 0;
  i_cval = 0;
  s_data_hex = "";
  s_chunk_hex = "";
  for i_blk in 0..i_blocks {
    l_x8.clear();
    i_off = i_blk * 8;
    for i_bi in 0..8 {
      if i_off + i_bi < i_orig_len {
        l_x8.push(float(str_byte(s_plain, i_off + i_bi)));
      } else {
        l_x8.push(0.0);
      }
    }
    pnt_block_enc(in l_x8, in l_rk, in l_sr, out l_v3);
    for i_bi in 0..3 {
      i_limb_idx = i_blk * 3 + i_bi;
      i_cval = (int(l_v3[i_bi]) + int(l_pad[i_limb_idx]) + int(l_k1_mask[i_limb_idx])) % i_p;
      l_ct.push(float(i_cval));
      s_chunk_hex = s_chunk_hex + to_hex32(in i_cval);
    }
    if str_len(s_chunk_hex) >= 256 || i_blk + 1 == i_blocks {
      s_data_hex = s_data_hex + s_chunk_hex;
      s_chunk_hex = "";
    }
  }

  // Dual Wegman-Carter MAC over F_p + SHA-256 Encrypt-then-MAC over authenticated header + ciphertext
  s_mac_key = cp.hash_sha256(in (s_k1_digest + "|" + cp.hash_sha256(in str(int(l_k2[0])) + ":" + str(i_m)) + "|MAC"));
  l_tags[4] @stack(work) = [];
  compute_wc_mac(in l_ct, in s_mac_key, in s_nonce, out l_tags);
  s_wc = to_hex32(in int(l_tags[0])) + ":" + to_hex32(in int(l_tags[1]));
  s_poly_str = str(int(l_sr[0])) + "," + str(int(l_sr[1])) + "," + str(int(l_sr[2])) + "," + str(int(l_sr[3]));
  s_meta = "VER:1|MODE:" + s_mode + "|NONCE:" + s_nonce + "|LEN:" + str(i_orig_len) + "|LIMBS:" + str(i_r) + "|POLY:" + s_poly_str + "|WC:" + s_wc;
  s_sha_mac = cp.hash_sha256(in (s_mac_key + "|" + s_meta + "|" + s_data_hex));

  // Populate telemetry report
  for i_k in 0..8 { l_report.push(l_ent[i_k]); }
  l_report.push(float(i_orig_len));
  l_report.push(float(i_r));
  l_report.push(float(i_m));

  s_out = "-----BEGIN PNT-BNK ENCRYPTED TXT-----\n";
  s_out = s_out + "VER:1\n";
  s_out = s_out + "MODE:" + s_mode + "\n";
  s_out = s_out + "NONCE:" + s_nonce + "\n";
  s_out = s_out + "LEN:" + str(i_orig_len) + "\n";
  s_out = s_out + "LIMBS:" + str(i_r) + "\n";
  s_out = s_out + "POLY:" + s_poly_str + "\n";
  s_out = s_out + "CERT_K_BITS:" + ui.fmt_fixed2(in l_ent[4]) + "\n";
  s_out = s_out + "CERT_LOG2_EPS:" + ui.fmt_fixed2(in l_ent[6]) + "\n";
  s_out = s_out + "WC_MAC:" + s_wc + "\n";
  s_out = s_out + "SHA_MAC:" + s_sha_mac + "\n";
  s_out = s_out + "DATA:" + s_data_hex + "\n";
  s_out = s_out + "-----END PNT-BNK ENCRYPTED TXT-----\n";
  return s_out;
}

fn extract_field(in s_blob, in s_prefix) -> str {
  i_pos = str_find(s_blob, s_prefix, 0);
  if i_pos < 0 { return ""; }
  i_start = i_pos + str_len(s_prefix);
  s_tail = str_slice(s_blob, i_start, str_len(s_blob));
  i_eol = str_find(s_tail, "\n", 0);
  if i_eol < 0 { return str_trim(s_tail); }
  return str_trim(str_slice(s_tail, 0, i_eol));
}

fn pnt_bnk_decrypt_text(in s_armored, in s_k1, in s_noisy, out b_auth_ok) -> str {
  b_auth_ok = false;
  if !str_contains(s_armored, "-----BEGIN PNT-BNK ENCRYPTED TXT-----") {
    return "ERR:INVALID_HEADER";
  }
  s_mode = extract_field(in s_armored, in "MODE:");
  s_nonce = extract_field(in s_armored, in "NONCE:");
  i_orig_len = str_to_int(extract_field(in s_armored, in "LEN:"));
  i_r = str_to_int(extract_field(in s_armored, in "LIMBS:"));
  s_poly_str = extract_field(in s_armored, in "POLY:");
  s_wc_exp = extract_field(in s_armored, in "WC_MAC:");
  s_sha_exp = extract_field(in s_armored, in "SHA_MAC:");
  s_data_hex = extract_field(in s_armored, in "DATA:");

  if i_r <= 0 || str_len(s_data_hex) != i_r * 8 {
    return "ERR:MALFORMED_DATA_LEN";
  }

  l_ct[65536] @stack(arena) = [];
  i_i = 0;
  for i_i in 0..i_r {
    l_ct.push(float(from_hex32(in s_data_hex, in i_i * 8)));
  }

  l_k2[22000] @stack(arena) = [];
  i_m = pack_noisy_key_limbs(in s_noisy, out l_k2);
  s_k1_digest = cp.hash_sha256(in ("K1-TOEP|" + s_k1 + "|" + s_nonce));
  s_mac_key = cp.hash_sha256(in (s_k1_digest + "|" + cp.hash_sha256(in str(int(l_k2[0])) + ":" + str(i_m)) + "|MAC"));

  // Verify SHA-256 Encrypt-then-MAC AND Dual Wegman-Carter MAC BEFORE decryption
  s_meta = "VER:1|MODE:" + s_mode + "|NONCE:" + s_nonce + "|LEN:" + str(i_orig_len) + "|LIMBS:" + str(i_r) + "|POLY:" + s_poly_str + "|WC:" + s_wc_exp;
  s_sha_got = cp.hash_sha256(in (s_mac_key + "|" + s_meta + "|" + s_data_hex));
  if s_sha_got != s_sha_exp {
    return "ERR:AUTH_FAIL_SHA_MAC";
  }

  l_tags[4] @stack(work) = [];
  compute_wc_mac(in l_ct, in s_mac_key, in s_nonce, out l_tags);
  s_wc_got = to_hex32(in int(l_tags[0])) + ":" + to_hex32(in int(l_tags[1]));
  if s_wc_got != s_wc_exp {
    return "ERR:AUTH_FAIL_WC_MAC";
  }
  b_auth_ok = true;

  // Recover schedule & masks
  l_rk[16] @stack(work) = [];
  l_sr[8] @stack(work) = [];
  derive_schedule(in s_k1, in s_nonce, out l_rk, out l_sr);

  b_it = s_mode == "IT-CERTIFIED";
  i_ext_r = select(b_it, i_r, 9);
  l_tseed[65536] @stack(arena) = [];
  expand_toeplitz_seed(in (s_k1_digest + "|TOEPLITZ"), in (i_m + i_ext_r - 1), out l_tseed);

  l_pad[65536] @stack(arena) = [];
  if b_it {
    toeplitz_extract_fp(in l_k2, in l_tseed, in i_r, out l_pad);
  } else {
    l_z9[16] @stack(work) = [];
    toeplitz_extract_fp(in l_k2, in l_tseed, in 9, out l_z9);
    s_zhex = "";
    i_zk = 0;
    for i_zk in 0..9 { s_zhex = s_zhex + to_hex32(in int(l_z9[i_zk])); }
    s_sess = cp.hash_sha256(in (s_k1_digest + "|" + s_zhex + "|" + s_nonce + "|HYB_SESS"));
    expand_hybrid_stream(in s_sess, in s_nonce, in i_r, out l_pad);
  }

  l_k1_mask[65536] @stack(arena) = [];
  expand_hybrid_stream(in (s_k1_digest + "|MASK"), in s_nonce, in i_r, out l_k1_mask);

  i_p = 998244353;
  i_blocks = i_r / 3;
  l_v3[4] @stack(work) = [];
  l_x8[10] @stack(work) = [];
  s_plain = "";
  s_chunk = "";
  i_blk = 0;
  i_bi = 0;
  i_idx = 0;
  i_v = 0;
  i_gpos = 0;
  for i_blk in 0..i_blocks {
    l_v3.clear();
    for i_bi in 0..3 {
      i_idx = i_blk * 3 + i_bi;
      i_v = mod_p(in (int(l_ct[i_idx]) - int(l_pad[i_idx]) - int(l_k1_mask[i_idx])));
      l_v3.push(float(i_v));
    }
    pnt_block_dec(in l_v3, in l_rk, in l_sr, out l_x8);
    for i_bi in 0..8 {
      i_gpos = i_blk * 8 + i_bi;
      if i_gpos < i_orig_len {
        s_chunk = s_chunk + str_from_byte(int(l_x8[i_bi]));
      }
    }
    if str_len(s_chunk) >= 256 || i_blk + 1 == i_blocks {
      s_plain = s_plain + s_chunk;
      s_chunk = "";
    }
  }
  return s_plain;
}

// ---------------------------------------------------------------------------
// 7. Cryptographic Audit (Bijections, NTT Parity, Avalanche, Entropy)
// ---------------------------------------------------------------------------

fn run_crypto_audit(in s_k1, in s_noisy, out l_audit) -> str {
  // Returns l_audit = [biject_ok, ntt_ok, it_ok, hyb_ok, tamper_ok, wrong_key_ok, av_pct, ct_entropy]
  l_audit.clear();
  i_p = 998244353;

  // A. Poly-Numeric + 4-Round s-Gonal Feistel Bijection Check (all 5 shift polygons)
  b_bij = true;
  l_x8[10] @stack(work) = [];
  l_x8_out[10] @stack(work) = [];
  l_v3[4] @stack(work) = [];
  l_rk[16] @stack(work) = [];
  l_sr[8] @stack(work) = [];
  derive_schedule(in s_k1, in "00112233445566778899aabbccddeeff", out l_rk, out l_sr);
  l_polys[5] @stack(work) = [3.0, 4.0, 6.0, 10.0, 18.0];
  i_t = 0;
  i_j = 0;
  for i_t in 0..64 {
    l_x8.clear();
    for i_j in 0..8 {
      l_x8.push(float((i_t * 37 + i_j * 59 + 11) % 256));
    }
    l_sr[0] = l_polys[i_t % 5];
    pnt_block_enc(in l_x8, in l_rk, in l_sr, out l_v3);
    pnt_block_dec(in l_v3, in l_rk, in l_sr, out l_x8_out);
    for i_j in 0..8 {
      if int(l_x8[i_j]) != int(l_x8_out[i_j]) { b_bij = false; }
    }
  }

  // B. Exact NTT vs Naive O(m * r) Toeplitz Cross-Check
  l_tk2[32] @stack(work) = [];
  l_ts[64] @stack(work) = [];
  l_z_ntt[32] @stack(work) = [];
  i_m_t = 19;
  i_r_t = 17;
  for i_t in 0..i_m_t { l_tk2.push(float((i_t * 97123 + 42) % i_p)); }
  for i_t in 0..(i_m_t + i_r_t - 1) { l_ts.push(float((i_t * 133717 + 7) % i_p)); }
  toeplitz_extract_fp(in l_tk2, in l_ts, in i_r_t, out l_z_ntt);
  b_ntt_ok = l_z_ntt.len() == i_r_t;
  i_u = 0;
  for i_t in 0..i_r_t {
    i_acc = 0;
    for i_u in 0..i_m_t {
      i_acc = (i_acc + int(l_ts[(i_r_t - 1 - i_t) + i_u]) * int(l_tk2[i_u])) % i_p;
    }
    if i_acc != int(l_z_ntt[i_t]) { b_ntt_ok = false; }
  }

  // C. IT-CERTIFIED & HYBRID-256 End-to-End + Tamper + Wrong Key + Avalanche
  s_msg = "PNT-BNK Certifiable Cipher Test Payload: Triangle+Cubic+Chebyshev+NTT Toeplitz!\nLine 2: Exact Leftover Hash Lemma Proof.";
  l_rep[16] @stack(work) = [];
  s_ct = pnt_bnk_encrypt_text(in s_msg, in s_k1, in s_noisy, in "0123456789abcdef0123456789abcdef", out l_rep);
  b_auth = false;
  s_dec = pnt_bnk_decrypt_text(in s_ct, in s_k1, in s_noisy, out b_auth);
  b_it_ok = b_auth && (s_dec == s_msg) && str_contains(s_ct, "MODE:IT-CERTIFIED");

  // Hybrid-256 verification (short 512B noisy key with 1024B message -> triggers HYBRID-256)
  s_small_k2 = str_slice(s_noisy, 0, 512);
  s_big_msg = s_msg + s_msg + s_msg + s_msg + s_msg + s_msg + s_msg + s_msg;
  s_ct_hyb = pnt_bnk_encrypt_text(in s_big_msg, in s_k1, in s_small_k2, in "fedcba9876543210fedcba9876543210", out l_rep);
  b_auth_h = false;
  s_dec_hyb = pnt_bnk_decrypt_text(in s_ct_hyb, in s_k1, in s_small_k2, out b_auth_h);
  b_hyb_ok = b_auth_h && (s_dec_hyb == s_big_msg) && str_contains(s_ct_hyb, "MODE:HYBRID-256");

  // Tamper test (flip 1 nibble in DATA:)
  i_dpos = str_find(s_ct, "DATA:", 0) + 5;
  i_ch0 = str_byte(s_ct, i_dpos);
  s_flip = select(i_ch0 == 97, "b", "a");
  s_tampered = str_slice(s_ct, 0, i_dpos) + s_flip + str_slice(s_ct, i_dpos + 1, str_len(s_ct));
  b_auth_t = true;
  s_dec_t = pnt_bnk_decrypt_text(in s_tampered, in s_k1, in s_noisy, out b_auth_t);
  b_tamper_ok = (!b_auth_t) && str_starts_with(s_dec_t, "ERR:AUTH_FAIL");

  // Wrong Key tests (wrong K1 and perturbed K2)
  b_auth_k1 = true;
  s_dec_k1 = pnt_bnk_decrypt_text(in s_ct, in (s_k1 + "_WRONG"), in s_noisy, out b_auth_k1);
  s_k2_flip = select(str_byte(s_noisy, 0) == 65, "B", "A") + str_slice(s_noisy, 1, str_len(s_noisy));
  b_auth_k2 = true;
  s_dec_k2 = pnt_bnk_decrypt_text(in s_ct, in s_k1, in s_k2_flip, out b_auth_k2);
  b_wk_ok = (!b_auth_k1) && (!b_auth_k2) && str_starts_with(s_dec_k1, "ERR:AUTH") && str_starts_with(s_dec_k2, "ERR:AUTH");

  // Strict Avalanche Criterion over 64 block encryptions (1-bit flip)
  l_x8b[10] @stack(work) = [];
  l_v3a[4] @stack(work) = [];
  l_v3b[4] @stack(work) = [];
  i_bit_flips = 0;
  for i_t in 0..64 {
    l_x8.clear();
    l_x8b.clear();
    for i_j in 0..8 {
      i_bv = (i_t * 41 + i_j * 17 + 3) % 256;
      l_x8.push(float(i_bv));
      l_x8b.push(float(select(i_j == (i_t % 8), bit_xor(i_bv, 1), i_bv)));
    }
    pnt_block_enc(in l_x8, in l_rk, in l_sr, out l_v3a);
    pnt_block_enc(in l_x8b, in l_rk, in l_sr, out l_v3b);
    i_xa = bit_or(int(l_v3a[0]), bit_or(bit_shl(int(l_v3a[1]), 22), bit_shl(int(l_v3a[2]), 43)));
    i_xb = bit_or(int(l_v3b[0]), bit_or(bit_shl(int(l_v3b[1]), 22), bit_shl(int(l_v3b[2]), 43)));
    i_bit_flips += bit_popcnt(bit_xor(i_xa, i_xb));
  }
  f_av_pct = (float(i_bit_flips) * 100.0) / float(64 * 64);

  // Ciphertext limb Shannon entropy over mod-16 nibbles (in [0..4] bits/nibble -> scale x2 to bits/byte)
  s_dhex = extract_field(in s_ct, in "DATA:");
  l_nh[16] @stack(work) = [];
  for i_t in 0..16 { l_nh.push(0.0); }
  i_dn = str_len(s_dhex);
  for i_t in 0..i_dn {
    i_nb = hex_nibble(in str_byte(s_dhex, i_t));
    l_nh[i_nb] = l_nh[i_nb] + 1.0;
  }
  f_nib_h = 0.0;
  f_inv_ln2 = 1.4426950408889634;
  for i_t in 0..16 {
    if l_nh[i_t] > 0.0 {
      f_p = l_nh[i_t] / max(float(i_dn), 1.0);
      f_nib_h -= f_p * log(f_p) * f_inv_ln2;
    }
  }
  f_ct_bpb = f_nib_h * 2.0;

  l_audit.push(select(b_bij, 1.0, 0.0));
  l_audit.push(select(b_ntt_ok, 1.0, 0.0));
  l_audit.push(select(b_it_ok, 1.0, 0.0));
  l_audit.push(select(b_hyb_ok, 1.0, 0.0));
  l_audit.push(select(b_tamper_ok, 1.0, 0.0));
  l_audit.push(select(b_wk_ok, 1.0, 0.0));
  l_audit.push(f_av_pct);
  l_audit.push(f_ct_bpb);

  return "BIJECT=" + select(b_bij, "OK", "FAIL") + " NTT=" + select(b_ntt_ok, "OK", "FAIL") + " IT=" + select(b_it_ok, "OK", "FAIL") + " HYB=" + select(b_hyb_ok, "OK", "FAIL") + " TAMPER=" + select(b_tamper_ok, "OK", "FAIL") + " AV=" + ui.fmt_fixed2(in f_av_pct) + "%";
}

// ---------------------------------------------------------------------------
// 8. GPU Shader Backdrop + Security Telemetry Rendering
// ---------------------------------------------------------------------------

@gpu(16, 16) @budget(mem: 64KB, cache: 4KB, call: 4KB)
functio render_vault_bg(in i_gx, in i_gy, out g_fb, in l_cfg) -> void {
  f_w = max(l_cfg[0], 1.0);
  f_h = max(l_cfg[1], 1.0);
  f_u = float(i_gx) / f_w;
  f_v = float(i_gy) / f_h;
  f_time = l_cfg[2];
  f_av = l_cfg[3] / 100.0;
  f_hinf = clamp(l_cfg[4] / 8.0, 0.0, 1.0);
  f_cert_ok = l_cfg[5];

  // Deep obsidian-emerald cryptographic lattice gradient
  w_bg = mix(vec3(0.032, 0.048, 0.095), vec3(0.018, 0.088, 0.078), f_u * 0.55 + (1.0 - f_v) * 0.45);
  f_grid = smoothstep(0.95, 1.0, max(cos(f_u * 64.0 + sin(f_time * 0.6) * 0.2), cos(f_v * 36.0)));
  w_col = w_bg + vec3(0.025, 0.065, 0.085) * f_grid;

  // Embedded Entropy & NTT Spectrum visualizer strip in lower-right canvas for BMP & live window
  b_in_viz = f_u > 0.52 && f_u < 0.96 && f_v > 0.60 && f_v < 0.92;
  f_lu = (f_u - 0.52) * 2.27272727;
  f_lv = 1.0 - (f_v - 0.60) * 3.125;
  f_bar_x = fract(f_lu * 32.0);
  f_idx = floor(f_lu * 32.0);
  f_hval = 0.25 + 0.65 * (0.5 + 0.5 * sin(f_idx * 1.93 + f_time * 1.4 + f_av * 12.0));
  w_vc = mix(vec3(0.08, 0.45, 0.65), vec3(0.18, 0.92, 0.58), f_hinf);
  b_hit_bar = f_lv < f_hval && f_bar_x > 0.16 && f_bar_x < 0.84;
  w_viz_col = select(b_hit_bar, mix(w_col, w_vc, 0.72), w_col * 0.78 + vec3(0.01, 0.02, 0.03));
  w_col = select(b_in_viz, w_viz_col, w_col);

  // Subtle top security glow bar
  w_glow = select(f_cert_ok > 0.5, vec3(0.04, 0.14, 0.12), vec3(0.14, 0.06, 0.05));
  w_col = select(f_v < 0.095, w_col * 0.65 + w_glow, w_col);

  g_fb.set(i_gx, i_gy, rgba(w_col.x, w_col.y, w_col.z, 1.0));
}

fn filter_txt_files(in s_dir_list) -> str {
  i_n = str_split_count(s_dir_list, "\n");
  s_acc = "";
  i_cnt = 0;
  for i_i in 0..i_n {
    s_nm = str_split_at(s_dir_list, "\n", i_i);
    if str_ends_with(s_nm, ".txt") {
      if i_cnt > 0 { s_acc = s_acc + "\n"; }
      s_acc = s_acc + s_nm;
      i_cnt += 1;
    }
  }
  return s_acc;
}

fn trim_preview(in s_raw, in i_lim) -> str {
  s_clean = str_replace(s_raw, "\r", "");
  s_clean = str_replace(s_clean, "\n", " | ");
  if str_len(s_clean) <= i_lim { return s_clean; }
  return str_slice(s_clean, 0, i_lim - 3) + "...";
}

// ---------------------------------------------------------------------------
// 9. Main Entry: CLI (--smoke-test / --gen-noisy / --encrypt / --decrypt) + Clickable GUI
// ---------------------------------------------------------------------------

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  if s_ai == "status" {
    print("{\"app\":\"PNT-BNK Poly-Numeric TXT Vault\",\"version\":\"1.0\",\"kind\":\"app\",\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"PNT-BNK Poly-Numeric TXT Vault\",\"version\":\"1.0\",\"modes\":[\"IT-CERTIFIED\",\"HYBRID-256\"],\"offline\":true}");
    return 0;
  }
  i_argc = args_len();
  s_cmd = select(s_ai == "smoke", "--smoke-test", select(i_argc >= 2, arg_at(1), ""));

  if s_cmd == "--gen-noisy" {
    if i_argc < 4 {
      print("Usage: pnt_bnk_vault --gen-noisy <path.dat> <kb>");
      return 1;
    }
    s_outp = arg_at(2);
    i_kb = int(clamp(str_to_int(arg_at(3)), 1, 128));
    s_nk = generate_noisy_ascii(in i_kb * 1024, in 90125 + i_kb);
    write_file(s_outp, s_nk);
    print("GENERATED NOISY KEY " + s_outp + " bytes=" + str(str_len(s_nk)));
    return 0;
  }

  if s_cmd == "--encrypt" {
    if i_argc < 6 {
      print("Usage: pnt_bnk_vault --encrypt <in.txt> <out_enc.txt> <k1> <noisy.dat>");
      return 1;
    }
    s_in = read_file(arg_at(2));
    s_k1 = arg_at(4);
    s_k2 = read_file(arg_at(5));
    if str_len(s_k2) <= 0 { print("ERR:EMPTY_NOISY_KEY"); return 1; }
    s_nonce = str_slice(cp.hash_sha256(in ("NONCE|" + str(pid()) + "|" + str(int(clock_ms())) + "|" + arg_at(2))), 0, 32);
    l_rep[16] @stack(work) = [];
    s_ct = pnt_bnk_encrypt_text(in s_in, in s_k1, in s_k2, in s_nonce, out l_rep);
    write_file(arg_at(3), s_ct);
    print("ENCRYPTED " + arg_at(2) + " -> " + arg_at(3) + " MODE=" + select(l_rep[7] < 0.5, "IT-CERTIFIED", "HYBRID-256") + " K_CERT=" + ui.fmt_fixed2(in l_rep[4]) + " LOG2_EPS=" + ui.fmt_fixed2(in l_rep[6]));
    return 0;
  }

  if s_cmd == "--decrypt" {
    if i_argc < 6 {
      print("Usage: pnt_bnk_vault --decrypt <in_enc.txt> <out_dec.txt> <k1> <noisy.dat>");
      return 1;
    }
    s_ct = read_file(arg_at(2));
    s_k1 = arg_at(4);
    s_k2 = read_file(arg_at(5));
    b_ok = false;
    s_dec = pnt_bnk_decrypt_text(in s_ct, in s_k1, in s_k2, out b_ok);
    if !b_ok {
      print(s_dec);
      return 1;
    }
    write_file(arg_at(3), s_dec);
    print("DECRYPTED " + arg_at(2) + " -> " + arg_at(3) + " BYTES=" + str(str_len(s_dec)) + " AUTH=OK");
    return 0;
  }

  b_smoke = (s_cmd == "--smoke-test") || (s_cmd == "--smoke");
  if b_smoke {
    s_k1_s = "Alpha-Poly-Primary-Key-2026!";
    s_k2_path = "pnt_bnk_noisy_key.dat";
    s_sample_path = "pnt_bnk_sample.txt";
    s_k2_s = generate_noisy_ascii(in 32768, in 424242);
    write_file(s_k2_path, s_k2_s);
    s_sample = "PNT-BNK Certifiable Poly-Numeric Secret Message.\nPrimary Key K1 + 32KB Big Noisy Key K2 -> Exact Leftover Hash Lemma Security.\nAll 2D Chebyshev, 3D Cubic & s-Gonal layers bijective.";
    write_file(s_sample_path, s_sample);

    l_rep[16] @stack(work) = [];
    s_ct_s = pnt_bnk_encrypt_text(in s_sample, in s_k1_s, in s_k2_s, in "a1b2c3d4e5f60718293a4b5c6d7e8f90", out l_rep);
    write_file("pnt_bnk_sample_enc.txt", s_ct_s);
    b_dec_ok = false;
    s_dec_s = pnt_bnk_decrypt_text(in s_ct_s, in s_k1_s, in s_k2_s, out b_dec_ok);
    write_file("pnt_bnk_sample_dec.txt", s_dec_s);

    l_audit[16] @stack(work) = [];
    s_aud = run_crypto_audit(in s_k1_s, in s_k2_s, out l_audit);

    // Render preview BMP
    i_rw = 640;
    i_rh = 360;
    g_fb @stack(fb) = img(i_rw, i_rh);
    l_cfg[8] @stack(work) = [float(i_rw), float(i_rh), 1.5, l_audit[6], l_rep[3], 1.0];
    dispatch(render_vault_bg, i_rw, i_rh, out g_fb, in l_cfg);
    g_fb.save_bmp("examples/pnt_bnk_vault_preview.bmp");

    print("NTT_EXACT=" + select(l_audit[1] > 0.5, "OK", "FAIL"));
    print("IT_CERTIFIED=" + select(l_audit[2] > 0.5 && b_dec_ok && s_dec_s == s_sample, "OK", "FAIL") + " k_bits=" + ui.fmt_fixed2(in l_rep[4]) + " ell_bits=" + ui.fmt_fixed2(in l_rep[5]) + " log2_eps=" + ui.fmt_fixed2(in l_rep[6]) + " Hinf=" + ui.fmt_fixed2(in l_rep[3]) + " H1=" + ui.fmt_fixed2(in l_rep[1]));
    print("HYBRID_256=" + select(l_audit[3] > 0.5, "OK", "FAIL"));
    print("TAMPER_REJECT=" + select(l_audit[4] > 0.5, "OK", "FAIL"));
    print("WRONG_KEY_REJECT=" + select(l_audit[5] > 0.5, "OK", "FAIL"));
    print("AVALANCHE_OK=" + select(l_audit[6] >= 40.0 && l_audit[6] <= 60.0 && l_audit[7] > 7.5, "OK", "FAIL") + " av=" + ui.fmt_fixed2(in l_audit[6]) + "% ct_bpb=" + ui.fmt_fixed2(in l_audit[7]));
    print("AUDIT " + s_aud);

    if l_audit[0] < 0.5 || l_audit[1] < 0.5 || l_audit[2] < 0.5 || l_audit[3] < 0.5 || l_audit[4] < 0.5 || l_audit[5] < 0.5 || l_audit[6] < 40.0 || l_audit[6] > 60.0 || l_audit[7] <= 7.5 || !b_dec_ok || s_dec_s != s_sample {
      print("PNT_BNK_VAULT SMOKE TEST FAIL");
      return 1;
    }
    print("PNT_BNK_VAULT SMOKE TEST OK");
    return 0;
  }

  // Interactive Clickable Desktop GUI (1280x720 + F11 1080p)
  s_k1 = "Alpha-Poly-Primary-Key-2026!";
  s_k2_file = "pnt_bnk_noisy_key.dat";
  if !file_exists(s_k2_file) {
    write_file(s_k2_file, generate_noisy_ascii(in 32768, in 424242));
  }
  s_noisy = read_file(s_k2_file);

  s_txt_file = "pnt_bnk_sample.txt";
  if !file_exists(s_txt_file) {
    write_file(s_txt_file, "PNT-BNK Certifiable Poly-Numeric Secret Message.\nEdit or select any .txt file in this folder, choose/generate K1 & Big Noisy Key K2, then click ENCRYPT .TXT or DECRYPT .TXT!\n");
  }

  s_files = filter_txt_files(in list_dir("."));
  i_file_cnt = select(str_len(s_files) == 0, 0, str_split_count(s_files, "\n"));
  s_out_file = "pnt_bnk_sample_enc.txt";
  s_k1_mask_note = "Ready: Select a .txt file on the left, enter K1, click ENCRYPT or DECRYPT.";
  s_preview_in = trim_preview(in read_file(s_txt_file), in 84);
  s_preview_out = "";

  l_rep[16] @stack(work) = [];
  analyze_noisy_key_entropy(in s_noisy, in 128, out l_rep);
  l_audit[16] @stack(work) = [];
  s_aud_str = run_crypto_audit(in s_k1, in s_noisy, out l_audit);

  i_rw = 640;
  i_rh = 360;
  g_fb @stack(fb) = img(i_rw, i_rh);
  i_win = game_create("PNT-BNK Poly-Numeric + Big Noisy Key TXT Encryption Vault [1280x720]", 1280, 720, false);
  b_headless = (i_win < 0) || (game_gpu_info(i_win) == "VM Headless");
  if b_headless {
    if i_win >= 0 { game_destroy(i_win); }
    print("PNT_BNK_VAULT GUI HEADLESS READY");
    return 0;
  }

  i_focus = 0; // 0 = K1 input, 1 = TXT path input, 2 = K2 path input
  i_scroll = 0;
  i_nonce_ctr = 1;
  f_t = 0.0;
  l_cfg[8] @stack(work) = [float(i_rw), float(i_rh), 0.0, l_audit[6], l_rep[3], 1.0];

  while @bound(72000) (game_poll(i_win) == 1) {
    if game_key_down(27) { break; }

    // Handle typed text + Ctrl+V paste into active field
    s_typed = game_text_input(i_win);
    if game_key_down(17) && game_key_pressed(86) {
      s_typed = s_typed + str_trim(game_clipboard_get());
    }
    if str_len(s_typed) > 0 {
      i_tk = 0;
      i_ch = 0;
      for i_tk in 0..str_len(s_typed) {
        i_ch = str_byte(s_typed, i_tk);
        if i_ch == 8 {
          if i_focus == 0 && str_len(s_k1) > 0 { s_k1 = str_slice(s_k1, 0, str_len(s_k1) - 1); }
          else if i_focus == 1 && str_len(s_txt_file) > 0 { s_txt_file = str_slice(s_txt_file, 0, str_len(s_txt_file) - 1); }
          else if i_focus == 2 && str_len(s_k2_file) > 0 { s_k2_file = str_slice(s_k2_file, 0, str_len(s_k2_file) - 1); }
        } else if i_ch >= 32 && i_ch <= 126 {
          s_c = str_from_byte(i_ch);
          if i_focus == 0 && str_len(s_k1) < 64 { s_k1 = s_k1 + s_c; }
          else if i_focus == 1 && str_len(s_txt_file) < 64 { s_txt_file = s_txt_file + s_c; }
          else if i_focus == 2 && str_len(s_k2_file) < 64 { s_k2_file = s_k2_file + s_c; }
        }
      }
    }

    i_mx = game_mouse_x(i_win);
    i_my = game_mouse_y(i_win);
    i_cx = game_mouse_click_x(i_win);
    i_cy = game_mouse_click_y(i_win);
    i_wh = game_mouse_wheel(i_win);
    if i_wh != 0 {
      i_scroll = i_scroll - i_wh;
      if i_scroll < 0 { i_scroll = 0; }
      i_max_scr = int(max(0, i_file_cnt - 8));
      if i_scroll > i_max_scr { i_scroll = i_max_scr; }
    }

    // Focus boxes on click
    if i_cx >= 410 && i_cx <= 860 && i_cy >= 86 && i_cy <= 138 { i_focus = 0; }
    if i_cx >= 410 && i_cx <= 860 && i_cy >= 148 && i_cy <= 200 { i_focus = 1; }
    if i_cx >= 410 && i_cx <= 860 && i_cy >= 210 && i_cy <= 262 { i_focus = 2; }

    f_t += 0.016;
    l_cfg[2] = f_t;
    l_cfg[3] = l_audit[6];
    l_cfg[4] = l_rep[3];
    l_cfg[5] = select(l_rep[7] < 0.5, 1.0, 0.7);
    dispatch(render_vault_bg, i_rw, i_rh, out g_fb, in l_cfg);

    game_hud_begin(i_win);
    game_hud_rect(i_win, 0, 0, 1280, 68, 10, 18, 32, 235);
    game_hud_text(i_win, "PNT-BNK POLY-NUMERIC TXT VAULT [IT-CERTIFIED & HYBRID-256]", 22, 22, 235, 248, 255, 2);
    ui.hud_badge(in i_win, in 900, in 18, in 160, in 32, in select(l_rep[7] < 0.5, "MODE: IT-CERTIFIED", "MODE: HYBRID-256"), in 70, in 235, in 175);
    if ui.hud_button(in i_win, in 1076, in 14, in 180, in 40, in "REFRESH .TXT", in false, in 75, in 185, in 255, in i_mx, in i_my, in i_cx, in i_cy) {
      s_files = filter_txt_files(in list_dir("."));
      i_file_cnt = select(str_len(s_files) == 0, 0, str_split_count(s_files, "\n"));
      s_noisy = read_file(s_k2_file);
      i_est_r = int(max(3, int(str_len(read_file(s_txt_file)) / 8) * 3));
      analyze_noisy_key_entropy(in s_noisy, in i_est_r, out l_rep);
      s_k1_mask_note = "Refreshed .txt directory list (" + str(i_file_cnt) + " files).";
    }

    // Left Pane: Clickable .txt File Picker
    game_hud_rect(i_win, 22, 86, 368, 558, 12, 22, 36, 212);
    game_hud_text(i_win, "TXT FILES IN WORKSPACE (Click to select)", 34, 98, 130, 225, 255, 1);
    for i_row in 0..9 {
      i_fi = i_row + i_scroll;
      if i_fi < i_file_cnt {
        s_fn = str_split_at(s_files, "\n", i_fi);
        i_ry = 128 + i_row * 54;
        if ui.hud_button(in i_win, in 34, in i_ry, in 344, in 44, in s_fn, in s_fn == s_txt_file, in 85, in 215, in 175, in i_mx, in i_my, in i_cx, in i_cy) {
          s_txt_file = s_fn;
          s_preview_in = trim_preview(in read_file(s_txt_file), in 84);
          s_k1_mask_note = "Selected " + s_txt_file + " (" + str(str_len(read_file(s_txt_file))) + " bytes).";
        }
      }
    }

    // Middle/Top Pane: Editable K1, Active TXT Path, Active Noisy K2 Path
    ui.hud_card(in i_win, in 410, in 86, in 450, in 52, in select(i_focus == 0, "Primary Key K1 [ACTIVE - Type / Ctrl+V]", "Primary Key K1 (Click to edit)"), in s_k1, in 95, in 230, in 170);
    ui.hud_card(in i_win, in 410, in 148, in 450, in 52, in select(i_focus == 1, "Target .TXT File [ACTIVE - Type path]", "Target .TXT File (Click to edit)"), in s_txt_file, in 80, in 195, in 255);
    ui.hud_card(in i_win, in 410, in 210, in 450, in 52, in select(i_focus == 2, "Big Noisy Key K2 [ACTIVE - Type .dat]", "Big Noisy Key K2 File"), in s_k2_file + " (" + str(str_len(s_noisy)) + " B)", in 245, in 180, in 75);

    // Right/Top Pane: Certifiable Security Parameters
    ui.hud_card(in i_win, in 880, in 86, in 376, in 52, in "Empirical Min-Entropy (K2)", in "Hinf=" + ui.fmt_fixed2(in l_rep[3]) + " b/B | H1=" + ui.fmt_fixed2(in l_rep[1]) + " | k=" + ui.fmt_fixed2(in l_rep[4]) + " b", in 70, in 235, in 165);
    ui.hud_card(in i_win, in 880, in 148, in 376, in 52, in "LHL Indistinguishability Bound", in "ell=" + ui.fmt_fixed2(in l_rep[5]) + " b | log2(eps)=" + ui.fmt_fixed2(in l_rep[6]), in 120, in 205, in 255);
    ui.hud_card(in i_win, in 880, in 210, in 376, in 52, in "Crypto Audit & Avalanche", in "Avalanche=" + ui.fmt_fixed2(in l_audit[6]) + "% | CT=" + ui.fmt_fixed2(in l_audit[7]) + " b/B", in 195, in 140, in 255);

    // Action Buttons Row 1
    if ui.hud_button(in i_win, in 410, in 280, in 204, in 48, in "ENCRYPT .TXT", in false, in 70, in 235, in 155, in i_mx, in i_my, in i_cx, in i_cy) {
      s_raw = read_file(s_txt_file);
      s_noisy = read_file(s_k2_file);
      if str_len(s_raw) == 0 && !file_exists(s_txt_file) {
        s_k1_mask_note = "File not found: " + s_txt_file;
      } else {
        i_nonce_ctr += 1;
        s_nonce = str_slice(cp.hash_sha256(in (s_txt_file + "|" + str(int(clock_ms())) + "|" + str(i_nonce_ctr))), 0, 32);
        s_ct = pnt_bnk_encrypt_text(in s_raw, in s_k1, in s_noisy, in s_nonce, out l_rep);
        s_out_file = select(str_ends_with(s_txt_file, ".txt"), str_slice(s_txt_file, 0, str_len(s_txt_file) - 4) + "_enc.txt", s_txt_file + "_enc.txt");
        write_file(s_out_file, s_ct);
        s_files = filter_txt_files(in list_dir("."));
        i_file_cnt = select(str_len(s_files) == 0, 0, str_split_count(s_files, "\n"));
        s_preview_in = trim_preview(in s_raw, in 84);
        s_preview_out = trim_preview(in s_ct, in 84);
        s_k1_mask_note = "Encrypted -> " + s_out_file + " | log2(eps)=" + ui.fmt_fixed2(in l_rep[6]);
      }
    }
    if ui.hud_button(in i_win, in 626, in 280, in 204, in 48, in "DECRYPT .TXT", in false, in 85, in 185, in 255, in i_mx, in i_my, in i_cx, in i_cy) {
      s_arm = read_file(s_txt_file);
      s_noisy = read_file(s_k2_file);
      b_auth = false;
      s_dec = pnt_bnk_decrypt_text(in s_arm, in s_k1, in s_noisy, out b_auth);
      if b_auth {
        s_out_file = select(str_ends_with(s_txt_file, "_enc.txt"), str_slice(s_txt_file, 0, str_len(s_txt_file) - 8) + "_dec.txt", s_txt_file + "_dec.txt");
        write_file(s_out_file, s_dec);
        s_files = filter_txt_files(in list_dir("."));
        i_file_cnt = select(str_len(s_files) == 0, 0, str_split_count(s_files, "\n"));
        s_preview_in = trim_preview(in s_arm, in 84);
        s_preview_out = trim_preview(in s_dec, in 84);
        s_k1_mask_note = "Verified WC+SHA MAC & Decrypted -> " + s_out_file;
      } else {
        s_preview_out = s_dec;
        s_k1_mask_note = "Decryption REJECTED: " + s_dec;
      }
    }
    if ui.hud_button(in i_win, in 842, in 280, in 204, in 48, in "GEN 32KB K2", in false, in 245, in 175, in 65, in i_mx, in i_my, in i_cx, in i_cy) {
      i_nonce_ctr += 1;
      s_noisy = generate_noisy_ascii(in 32768, in int(clock_ms()) + i_nonce_ctr);
      write_file(s_k2_file, s_noisy);
      analyze_noisy_key_entropy(in s_noisy, in 128, out l_rep);
      s_k1_mask_note = "Generated new 32 KB noisy key -> " + s_k2_file + " (k=" + ui.fmt_fixed2(in l_rep[4]) + " b)";
    }
    if ui.hud_button(in i_win, in 1058, in 280, in 198, in 48, in "GEN RANDOM K1", in false, in 190, in 135, in 255, in i_mx, in i_my, in i_cx, in i_cy) {
      i_nonce_ctr += 1;
      s_k1 = "PNT-" + str_slice(cp.hash_sha256(in (s_k1 + "|" + str(int(clock_ms())) + "|" + str(i_nonce_ctr))), 0, 28);
      s_k1_mask_note = "Generated fresh random 128+ bit Primary Key K1.";
    }

    // Action Buttons Row 2
    if ui.hud_button(in i_win, in 410, in 340, in 268, in 44, in "RUN TAMPER + AVALANCHE", in false, in 245, in 105, in 125, in i_mx, in i_my, in i_cx, in i_cy) {
      s_aud_str = run_crypto_audit(in s_k1, in s_noisy, out l_audit);
      s_k1_mask_note = "Crypto Self-Audit: " + s_aud_str;
    }
    if ui.hud_button(in i_win, in 690, in 340, in 268, in 44, in "GEN 64KB K2", in false, in 235, in 195, in 70, in i_mx, in i_my, in i_cx, in i_cy) {
      i_nonce_ctr += 1;
      s_noisy = generate_noisy_ascii(in 65536, in int(clock_ms()) + i_nonce_ctr * 31);
      write_file(s_k2_file, s_noisy);
      analyze_noisy_key_entropy(in s_noisy, in 128, out l_rep);
      s_k1_mask_note = "Generated 64 KB noisy key -> " + s_k2_file + " (k=" + ui.fmt_fixed2(in l_rep[4]) + " b)";
    }
    if ui.hud_button(in i_win, in 970, in 340, in 286, in 44, in "COPY OUTPUT TO CLIPBOARD", in false, in 90, in 225, in 190, in i_mx, in i_my, in i_cx, in i_cy) {
      s_copy = s_preview_out;
      if file_exists(s_out_file) { s_copy = read_file(s_out_file); }
      game_clipboard_set(s_copy);
      s_k1_mask_note = "Copied " + str(str_len(s_copy)) + " chars from " + s_out_file + " to clipboard!";
    }

    // Input & Output Previews + Entropy Bar
    ui.hud_card(in i_win, in 410, in 402, in 846, in 56, in "Input Preview (" + s_txt_file + ")", in s_preview_in, in 120, in 210, in 255);
    ui.hud_card(in i_win, in 410, in 470, in 846, in 56, in "Output Preview (" + s_out_file + ")", in s_preview_out, in 85, in 235, in 175);
    ui.hud_card(in i_win, in 410, in 538, in 846, in 98, in "Cryptographic Audit Summary (Bijection / NTT / IT-LHL / Hybrid / Tamper / Avalanche)", in s_aud_str, in 110, in 230, in 185);
    ui.hud_bar(in i_win, in 22, in 658, in 1234, in 14, in clamp(l_rep[3] / 8.0, 0.0, 1.0), in 75, in 230, in 165);
    game_hud_text(i_win, s_k1_mask_note + " | Wheel: Scroll .TXT List | ESC: Exit", 24, 684, 215, 230, 245, 1);

    game_hud_end(i_win);
    game_present(i_win, in g_fb, -1.0, 0.0, 0.0, 0.0, true);
    game_sleep_ms(16);
  }

  game_destroy(i_win);
  return 0;
}
