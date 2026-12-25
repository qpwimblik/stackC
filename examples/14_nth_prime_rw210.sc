// LMO-W210: Riemann-R16 Newton Inversion + Deleglise-Rivat/LMO Wheel-210 Block-Popcount + Zero-Div Sieve
// Exact LMO-W210 up to N = 10^11 (100 Billion) and R16-Newton + MR64 Certified Prime up to N = 10^16.

@app(name: "RW210 Nth Prime Explorer", version: "1.3", kind: "math", ai_actions: "status,smoke");
@sandbox(offline, strict_files);
@mem(32MB);
@cache(64KB);
@call(64KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack fb(4MB);
@stack sieve_lut(8MB, cache: 32KB);
@stack work(4MB, cache: 32KB);

include "std/appkit" as ui;

@components {
  ui: +[cmap_turbo, cmap_viridis, hud_card, hud_bar, fmt_fixed2];
}

// ---------------------------------------------------------------------------
// 1. Exact 64-Bit Integer Arithmetic, Floor Roots & Deterministic MR64
// ---------------------------------------------------------------------------

fn idiv(in i_a, in i_b) -> i64 {
  i_q = int(floor(float(i_a) / float(i_b)));
  if i_a >= 9007199254740992 {
    i_r = i_a - i_q * i_b;
    while @bound(256) (i_r < 0) { i_q -= 1; i_r += i_b; }
    while @bound(256) (i_r >= i_b) { i_q += 1; i_r -= i_b; }
  }
  return i_q;
}

fn idiv_fast(in i_a, in i_b) -> i64 {
  return int(float(i_a) / float(i_b));
}

fn imod(in i_a, in i_b) -> i64 {
  return i_a % i_b;
}

fn pow10_i64(in i_e) -> i64 {
  i_v = 1;
  for i_k in 0..i_e { i_v *= 10; }
  return i_v;
}

fn mulmod_i64(in i_a0, in i_b0, in i_m) -> i64 {
  i_a = i_a0 % i_m;
  i_b = i_b0;
  i_res = 0;
  while @bound(64) (i_b > 0) {
    if bit_and(i_b, 1) != 0 {
      i_res += i_a;
      if i_res >= i_m { i_res -= i_m; }
    }
    i_a += i_a;
    if i_a >= i_m { i_a -= i_m; }
    i_b = bit_shr(i_b, 1);
  }
  return i_res;
}

fn powmod_i64(in i_base0, in i_exp0, in i_m) -> i64 {
  i_res = 1;
  i_b = i_base0 % i_m;
  i_e = i_exp0;
  while @bound(64) (i_e > 0) {
    if bit_and(i_e, 1) != 0 { i_res = mulmod_i64(in i_res, in i_b, in i_m); }
    i_b = mulmod_i64(in i_b, in i_b, in i_m);
    i_e = bit_shr(i_e, 1);
  }
  return i_res;
}

fn is_prime_u64(in i_n) -> bool {
  if i_n < 2 { return false; }
  l_sp[16] @stack(work) = [2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0, 31.0, 37.0];
  for i_i in 0..12 {
    i_p = int(l_sp[i_i]);
    if i_n == i_p { return true; }
    if i_n % i_p == 0 { return false; }
  }
  if i_n < 1681 { return true; }
  i_d = i_n - 1;
  i_s = 0;
  while @bound(64) (bit_and(i_d, 1) == 0) {
    i_d = bit_shr(i_d, 1);
    i_s += 1;
  }
  // Sinclair's 7-base deterministic Miller-Rabin set valid for all n < 2^64
  l_bases[8] @stack(work) = [2.0, 325.0, 9375.0, 28178.0, 450775.0, 9780504.0, 1795265022.0];
  for i_j in 0..7 {
    i_a = int(l_bases[i_j]) % i_n;
    if i_a != 0 {
      i_x = powmod_i64(in i_a, in i_d, in i_n);
      if i_x != 1 && i_x != i_n - 1 {
        b_comp = true;
        for i_r in 1..i_s {
          i_x = mulmod_i64(in i_x, in i_x, in i_n);
          if i_x == i_n - 1 { b_comp = false; break; }
        }
        if b_comp { return false; }
      }
    }
  }
  return true;
}

fn nearest_prime_u64(in i_x0) -> i64 {
  i_c = i_x0;
  if i_c < 2 { return 2; }
  if i_c == 2 { return 2; }
  if i_c % 2 == 0 { i_c += 1; }
  if is_prime_u64(in i_c) { return i_c; }
  for i_d in 1..1000 {
    i_hi = i_c + 2 * i_d;
    if is_prime_u64(in i_hi) { return i_hi; }
    i_lo = i_c - 2 * i_d;
    if i_lo >= 3 && is_prime_u64(in i_lo) { return i_lo; }
  }
  return i_c;
}

fn isqrt_i64(in i_n) -> i64 {
  if i_n <= 0 { return 0; }
  i_r = int(floor(sqrt(float(i_n))));
  while @bound(8) ((i_r + 1) * (i_r + 1) <= i_n) { i_r += 1; }
  while @bound(8) (i_r * i_r > i_n) { i_r -= 1; }
  return i_r;
}

fn icbrt_i64(in i_n) -> i64 {
  if i_n <= 0 { return 0; }
  i_r = int(floor(pow(float(i_n), 0.3333333333333333)));
  while @bound(8) ((i_r + 1) * (i_r + 1) * (i_r + 1) <= i_n) { i_r += 1; }
  while @bound(8) (i_r * i_r * i_r > i_n) { i_r -= 1; }
  return i_r;
}

fn iroot4_i64(in i_n) -> i64 {
  return isqrt_i64(in isqrt_i64(in i_n));
}

// ---------------------------------------------------------------------------
// 2. Wheel-210 (48-Bit Word) Tables, Zero-Div Sieve, O(1) Pi-LUT & Squarefree LPF
// ---------------------------------------------------------------------------

fn w210_step_init(
  in i_p, in l_bit, in l_cnt, in l_res,
  in i_kmin,
  out i_ki_out, out i_w_out, out i_r_out,
  out i_dw2, out i_dr2, out i_dw4, out i_dr4, out i_dw6, out i_dr6,
  out i_dw8, out i_dr8, out i_dw10, out i_dr10
) -> void {
  i_kw = idiv_fast(in i_kmin, in 210);
  i_kr = i_kmin - i_kw * 210;
  i_b0 = int(l_bit[i_kr]);
  if i_b0 >= 0 {
    i_ki_out = i_b0;
  } else {
    i_ki_out = int(l_cnt[i_kr]);
    if i_ki_out >= 48 { i_kw += 1; i_ki_out = 0; }
  }
  i_k0 = i_kw * 210 + int(l_res[i_ki_out]);
  i_m0 = i_k0 * i_p;
  i_w_out = idiv_fast(in i_m0, in 210);
  i_r_out = i_m0 - i_w_out * 210;

  i_dp2 = 2 * i_p;
  i_dw2 = idiv_fast(in i_dp2, in 210); i_dr2 = i_dp2 - i_dw2 * 210;
  i_dp4 = 4 * i_p;
  i_dw4 = idiv_fast(in i_dp4, in 210); i_dr4 = i_dp4 - i_dw4 * 210;
  i_dp6 = 6 * i_p;
  i_dw6 = idiv_fast(in i_dp6, in 210); i_dr6 = i_dp6 - i_dw6 * 210;
  i_dp8 = 8 * i_p;
  i_dw8 = idiv_fast(in i_dp8, in 210); i_dr8 = i_dp8 - i_dw8 * 210;
  i_dp10 = 10 * i_p;
  i_dw10 = idiv_fast(in i_dp10, in 210); i_dr10 = i_dp10 - i_dw10 * 210;
}

fn build_rw210_tables(
  out l_res, out l_bit, out l_cnt, out l_w210_step,
  out l_bits, out l_pref, out l_primes, out l_s_lpf, out l_sf_m, out l_sf_slpf
) -> void {
  l_res.clear(); l_bit.clear(); l_cnt.clear(); l_w210_step.clear();
  l_bits.clear(); l_pref.clear(); l_primes.clear();
  l_s_lpf.clear(); l_sf_m.clear(); l_sf_slpf.clear();

  i_bidx = 0;
  for i_r in 0..210 {
    l_bit.push(-1.0);
    if i_r >= 1 && i_r % 2 != 0 && i_r % 3 != 0 && i_r % 5 != 0 && i_r % 7 != 0 {
      l_bit[i_r] = float(i_bidx);
      l_res.push(float(i_r));
      i_bidx += 1;
    }
    l_cnt.push(float(i_bidx));
  }
  l_cnt.push(float(i_bidx));
  for i_i in 0..47 {
    l_w210_step.push(float(int(l_res[i_i + 1]) - int(l_res[i_i])));
  }
  l_w210_step.push(2.0);

  // L_LUT = 8,400,000 (40,000 Wheel-210 words, 48 bits/word) -> exact LMO-W210 up to N = 10^11
  i_full48 = 281474976710655;
  for i_w in 0..40000 { l_bits.push(float(i_full48)); }
  l_bits.push(0.0);
  l_bits[0] = float(i_full48 - 1);

  // Zero-division Wheel-210 sieve for primes 11 <= p <= 2899 (> sqrt(8,400,000))
  i_ki = 0; i_mw = 0; i_mr = 0;
  i_dw2 = 0; i_dr2 = 0; i_dw4 = 0; i_dr4 = 0; i_dw6 = 0; i_dr6 = 0; i_dw8 = 0; i_dr8 = 0; i_dw10 = 0; i_dr10 = 0;
  for i_p in 11..2900 {
    i_rp = imod(in i_p, in 210);
    i_bp = int(l_bit[i_rp]);
    if i_bp >= 0 {
      i_wp = idiv(in i_p, in 210);
      if bit_and(int(l_bits[i_wp]), bit_shl(1, i_bp)) != 0 {
        w210_step_init(
          in i_p, in l_bit, in l_cnt, in l_res, in i_p,
          out i_ki, out i_mw, out i_mr,
          out i_dw2, out i_dr2, out i_dw4, out i_dr4, out i_dw6, out i_dr6, out i_dw8, out i_dr8, out i_dw10, out i_dr10
        );
        while @bound(300000) (i_mw < 40000) {
          i_bm = int(l_bit[i_mr]);
          l_bits[i_mw] = float(bit_and(int(l_bits[i_mw]), bit_not(bit_shl(1, i_bm))));
          i_gap = int(l_w210_step[i_ki]);
          i_ki += 1; if i_ki == 48 { i_ki = 0; }
          if i_gap == 4 { i_mw += i_dw4; i_mr += i_dr4; }
          else if i_gap == 2 { i_mw += i_dw2; i_mr += i_dr2; }
          else if i_gap == 6 { i_mw += i_dw6; i_mr += i_dr6; }
          else if i_gap == 8 { i_mw += i_dw8; i_mr += i_dr8; }
          else { i_mw += i_dw10; i_mr += i_dr10; }
          if i_mr >= 210 { i_mr -= 210; i_mw += 1; }
        }
      }
    }
  }

  // Prefix popcount over all 40,000 words + extract primes up to 1,680,000 (w < 8000, > sqrt(p_{10^11}))
  i_run = 0;
  l_primes.push(0.0);
  l_primes.push(2.0); l_primes.push(3.0); l_primes.push(5.0); l_primes.push(7.0);
  for i_w in 0..40000 {
    l_pref.push(float(i_run));
    i_wd = int(l_bits[i_w]);
    i_run += bit_popcnt(i_wd);
    if i_w < 8000 {
      i_base = i_w * 210;
      while @bound(48) (i_wd != 0) {
        i_tz = bit_ctz(i_wd);
        l_primes.push(float(i_base + int(l_res[i_tz])));
        i_wd = bit_and(i_wd, i_wd - 1);
      }
    }
  }
  l_pref.push(float(i_run));
  l_primes[0] = float(l_primes.len() - 1);

  // Build signed lpf*mu table for squarefree m < 350,000 coprime to 210, then compact into (l_sf_m, l_sf_slpf)
  i_sf_lim = 350000;
  i_mmod = 0;
  for i_m in 0..i_sf_lim {
    if i_m >= 1 && int(l_bit[i_mmod]) >= 0 {
      l_s_lpf.push(1.0);
    } else {
      l_s_lpf.push(0.0);
    }
    i_mmod += 1;
    if i_mmod == 210 { i_mmod = 0; }
  }
  i_np = int(l_primes[0]);
  for i_idx in 5..(i_np + 1) {
    i_p = int(l_primes[i_idx]);
    if i_p >= i_sf_lim { break; }
    if i_p <= 592 {
      i_p2 = i_p * i_p;
      i_p2_step = 2 * i_p2;
      i_k2 = i_p2;
      while @bound(2500) (i_k2 < i_sf_lim) {
        l_s_lpf[i_k2] = 0.0;
        i_k2 += i_p2_step;
      }
    }
    i_p_step = 2 * i_p;
    i_k = i_p;
    while @bound(25000) (i_k < i_sf_lim) {
      i_v = int(l_s_lpf[i_k]);
      if i_v != 0 {
        if i_v == 1 { l_s_lpf[i_k] = float(-i_p); }
        else { l_s_lpf[i_k] = float(-i_v); }
      }
      i_k += i_p_step;
    }
  }
  for i_m in 1..i_sf_lim {
    i_v = int(l_s_lpf[i_m]);
    if i_v != 0 {
      l_sf_m.push(float(i_m));
      l_sf_slpf.push(float(i_v));
    }
  }
}

fn pi_lut_o1(in i_x, in l_bits, in l_pref, in l_cnt) -> i64 {
  if i_x < 2 { return 0; }
  if i_x == 2 { return 1; }
  if i_x < 5 { return 2; }
  if i_x < 7 { return 3; }
  if i_x < 11 { return 4; }
  i_w = idiv_fast(in i_x, in 210);
  i_r = i_x - i_w * 210;
  i_k = int(l_cnt[i_r]);
  i_mask = bit_shl(1, i_k) - 1;
  return 4 + int(l_pref[i_w]) + bit_popcnt(bit_and(int(l_bits[i_w]), i_mask));
}

// ---------------------------------------------------------------------------
// 3. Stage 1: Machine-Precision Riemann-R16 Newton Predictor & Dusart Bounds
// ---------------------------------------------------------------------------

fn li_series(in f_x) -> f64 {
  if f_x <= 1.0001 { return 0.0; }
  f_u = log(f_x);
  if f_u <= 18.0 {
    f_sum = 0.57721566490153286 + log(f_u);
    f_term = 1.0;
    for i_k in 1..85 {
      f_term = f_term * f_u / float(i_k);
      f_sum += f_term / float(i_k);
    }
    return f_sum;
  }
  f_inv = 1.0 / f_u;
  f_asym = 1.0;
  f_tk = 1.0;
  for i_k in 1..16 {
    f_tk = f_tk * float(i_k) * f_inv;
    f_asym += f_tk;
  }
  return f_x * f_inv * f_asym;
}

fn r16_val(in f_x) -> f64 {
  f_s = li_series(in f_x)
    - 0.5 * li_series(in sqrt(f_x))
    - li_series(in pow(f_x, 0.3333333333333333)) / 3.0
    - li_series(in pow(f_x, 0.2)) / 5.0
    + li_series(in pow(f_x, 0.16666666666666666)) / 6.0
    - li_series(in pow(f_x, 0.14285714285714285)) / 7.0;
  if f_x >= 1024.0 {
    f_s = f_s
      + li_series(in pow(f_x, 0.1)) / 10.0
      - li_series(in pow(f_x, 0.09090909090909091)) / 11.0
      - li_series(in pow(f_x, 0.07692307692307693)) / 13.0
      + li_series(in pow(f_x, 0.07142857142857142)) / 14.0
      + li_series(in pow(f_x, 0.06666666666666667)) / 15.0;
  }
  return f_s;
}

fn r16_inv_guess(in i_n) -> i64 {
  f_n = float(i_n);
  f_l = log(max(f_n, 2.0));
  f_ll = log(max(f_l, 1.0));
  f_x = max(f_n * (f_l + f_ll - 1.0 + (f_ll - 2.0) / max(f_l, 1.0)), 11.0);
  for i_it in 0..6 {
    f_fx = r16_val(in f_x) - f_n;
    f_df = max((1.0 - 0.5 / sqrt(f_x)) / log(f_x), 1e-12);
    f_x -= f_fx / f_df;
  }
  return int(floor(f_x + 0.5));
}

fn dusart_bounds(in i_n, out i_lo, out i_hi) -> void {
  f_n = float(i_n);
  f_l = log(max(f_n, 3.0));
  f_ll = log(max(f_l, 1.1));
  if i_n >= 688383 {
    i_lo = int(floor(f_n * (f_l + f_ll - 1.0 + (f_ll - 2.1) / f_l)));
    i_hi = int(ceil(f_n * (f_l + f_ll - 1.0 + (f_ll - 2.0) / f_l)));
  } else {
    i_lo = int(floor(f_n * max(f_l + f_ll - 1.2, 1.0)));
    i_hi = int(ceil(f_n * (f_l + f_ll + 1.0)));
  }
}

// ---------------------------------------------------------------------------
// 4. Stage 2: Exact Deleglise-Rivat / LMO Block-Popcount Wheel-210 Pi(x)
// ---------------------------------------------------------------------------

fn phi_w210_base(in i_x, in l_cnt) -> i64 {
  i_w = idiv_fast(in i_x, in 210);
  return i_w * 48 + int(l_cnt[i_x - i_w * 210]);
}

fn pi_lmo_exact(
  in i_x,
  in l_res, in l_bit, in l_cnt, in l_w210_step, in l_bits, in l_pref, in l_primes, in l_sf_m, in l_sf_slpf,
  inout l_phi_bits, inout l_phi_blk, inout l_phi_base, inout l_m_ptr
) -> i64 {
  if i_x <= 8400000 { return pi_lut_o1(in i_x, in l_bits, in l_pref, in l_cnt); }

  i_c3_val = icbrt_i64(in i_x);
  i_s2_val = isqrt_i64(in i_x);
  i_r4_val = iroot4_i64(in i_x);

  f_lx = log(float(i_x));
  i_y_opt = int(floor(float(i_c3_val) * 0.008 * f_lx * f_lx));
  i_y_min = i_c3_val;
  if i_y_min < 11 { i_y_min = 11; }
  i_y_div = idiv_fast(in i_x, in 8400000) + 1;
  if i_y_min < i_y_div { i_y_min = i_y_div; }
  i_y_max = i_s2_val;
  if i_y_max > 349000 { i_y_max = 349000; }
  i_y = i_y_opt;
  if i_y < i_y_min { i_y = i_y_min; }
  if i_y > i_y_max { i_y = i_y_max; }

  i_a = pi_lut_o1(in i_y, in l_bits, in l_pref, in l_cnt);
  i_bmax = pi_lut_o1(in i_s2_val, in l_bits, in l_pref, in l_cnt);
  i_c3 = pi_lut_o1(in i_c3_val, in l_bits, in l_pref, in l_cnt);
  if i_c3 > i_a { i_c3 = i_a; }
  i_b4 = pi_lut_o1(in i_r4_val, in l_bits, in l_pref, in l_cnt);
  if i_b4 > i_a { i_b4 = i_a; }
  i_b_sqy = pi_lut_o1(in isqrt_i64(in i_y), in l_bits, in l_pref, in l_cnt);
  if i_b_sqy > i_b4 { i_b_sqy = i_b4; }
  i_z = idiv_fast(in i_x, in i_y);

  // P2 (P3 == 0 since y >= x^(1/3))
  i_p2 = 0;
  for i_i in (i_a + 1)..(i_bmax + 1) {
    i_p2 += pi_lut_o1(in idiv_fast(in i_x, in int(l_primes[i_i])), in l_bits, in l_pref, in l_cnt) - (i_i - 1);
  }

  // Binary search largest squarefree m <= y
  i_sf_lo = 0;
  i_sf_hi = l_sf_m.len() - 1;
  while @bound(32) (i_sf_lo < i_sf_hi) {
    i_mid = idiv_fast(in i_sf_lo + i_sf_hi + 1, in 2);
    if int(l_sf_m[i_mid]) <= i_y { i_sf_lo = i_mid; } else { i_sf_hi = i_mid - 1; }
  }
  i_sf_end = i_sf_lo;

  // S0: Ordinary leaves sum_{m <= y} mu(m) * phi_w210_base(x / m)
  i_s0 = 0;
  for i_idx in 0..(i_sf_end + 1) {
    i_q = idiv_fast(in i_x, in int(l_sf_m[i_idx]));
    i_v = phi_w210_base(in i_q, in l_cnt);
    if int(l_sf_slpf[i_idx]) > 0 { i_s0 += i_v; } else { i_s0 -= i_v; }
  }

  // S_easy Region 3 (b > max(4, c3)): phi(q, b-1) == 1
  i_s_easy = 0;
  i_b3_lo = i_c3 + 1;
  if i_b3_lo < 5 { i_b3_lo = 5; }
  if i_b3_lo <= i_a {
    i_k3 = i_a - i_b3_lo + 1;
    i_s_easy += idiv_fast(in i_k3 * (i_k3 - 1), in 2);
  }

  // S_easy Region 2 (max(4, b4) < b <= c3): only prime m = p_j contribute, phi = O(1) via LUT
  i_b2_lo = i_b4 + 1;
  if i_b2_lo < 5 { i_b2_lo = 5; }
  if i_b2_lo <= i_c3 {
    for i_b in i_b2_lo..(i_c3 + 1) {
      i_pb = int(l_primes[i_b]);
      i_jcut = pi_lut_o1(in idiv_fast(in i_x, in i_pb * i_pb), in l_bits, in l_pref, in l_cnt);
      if i_jcut > i_a { i_jcut = i_a; }
      if i_jcut < i_b { i_jcut = i_b; }
      i_s_easy += i_a - i_jcut;
      for i_j in (i_b + 1)..(i_jcut + 1) {
        i_q = idiv_fast(in i_x, in i_pb * int(l_primes[i_j]));
        i_s_easy += pi_lut_o1(in i_q, in l_bits, in l_pref, in l_cnt) - i_b + 2;
      }
    }
  }

  // Region 1A (5 <= b <= b_sqy): Subcase 1b over l_sf_m with hoisted i_m_lo & lpf filter BEFORE idiv_fast
  for i_b in 5..(i_b_sqy + 1) {
    i_pb = int(l_primes[i_b]);
    i_y_div_pb = idiv_fast(in i_y, in i_pb);
    i_m_lo = idiv_fast(in i_x, in i_pb * i_pb * i_pb);
    if i_m_lo < i_y_div_pb { i_m_lo = i_y_div_pb; }
    i_idx = i_sf_end;
    while @bound(100000) (i_idx >= 0) {
      i_m = int(l_sf_m[i_idx]);
      if i_m <= i_m_lo { break; }
      i_slpf = int(l_sf_slpf[i_idx]);
      if i_slpf > i_pb || i_slpf < -i_pb {
        i_q = idiv_fast(in i_x, in i_m * i_pb);
        i_pv = 0;
        if i_q > 0 {
          if i_q < i_pb { i_pv = 1; } else { i_pv = pi_lut_o1(in i_q, in l_bits, in l_pref, in l_cnt) - i_b + 2; }
        }
        if i_slpf > 0 { i_s_easy -= i_pv; } else { i_s_easy += i_pv; }
      }
      i_idx -= 1;
    }
    l_m_ptr[i_b] = float(i_idx);
    l_phi_base[i_b - 1] = 0.0;
  }

  // Region 1B (max(4, b_sqy) < b <= b4): only single primes p_j (mu = -1 -> always +phi)
  i_b1b_lo = i_b_sqy + 1;
  if i_b1b_lo < 5 { i_b1b_lo = 5; }
  if i_b1b_lo <= i_b4 {
    for i_b in i_b1b_lo..(i_b4 + 1) {
      i_pb = int(l_primes[i_b]);
      i_m_stop = idiv_fast(in i_x, in i_pb * i_pb * i_pb);
      i_j = i_a;
      while @bound(40000) (i_j > i_b) {
        i_pj = int(l_primes[i_j]);
        if i_pj <= i_m_stop { break; }
        i_q = idiv_fast(in i_x, in i_pj * i_pb);
        if i_q > 0 {
          if i_q < i_pb { i_s_easy += 1; } else { i_s_easy += pi_lut_o1(in i_q, in l_bits, in l_pref, in l_cnt) - i_b + 2; }
        }
        i_j -= 1;
      }
      l_m_ptr[i_b] = float(i_j);
      l_phi_base[i_b - 1] = 0.0;
    }
  }

  // Region 1 Subcase 1a (q >= p_b^2): Segmented L1-Resident Wheel-210 Block-Popcount Phi-Sieve
  i_s_hard = 0;
  i_full48 = 281474976710655;
  if i_b4 >= 5 {
    i_n_segs = idiv_fast(in i_z, in 53760) + 1;
    i_ki = 0; i_mw = 0; i_mr = 0;
    i_dw2 = 0; i_dr2 = 0; i_dw4 = 0; i_dr4 = 0; i_dw6 = 0; i_dr6 = 0; i_dw8 = 0; i_dr8 = 0; i_dw10 = 0; i_dr10 = 0;
    for i_seg in 0..i_n_segs {
      i_seg_w0 = i_seg * 256;
      i_seg_l = i_seg * 53760;
      i_seg_r = i_seg_l + 53760;
      for i_wi in 0..256 { l_phi_bits[i_wi] = float(i_full48); }
      for i_bi in 0..16 { l_phi_blk[i_bi] = 768.0; }
      i_seg_alive = 12288;

      for i_b in 5..(i_b4 + 1) {
        i_pb = int(l_primes[i_b]);
        i_bbase = int(l_phi_base[i_b - 1]);
        i_m_stop = idiv_fast(in i_x, in i_pb * i_seg_r);

        if i_b <= i_b_sqy {
          i_y_div_pb = idiv_fast(in i_y, in i_pb);
          i_m_lo = i_m_stop;
          if i_m_lo < i_y_div_pb { i_m_lo = i_y_div_pb; }
          i_idx = int(l_m_ptr[i_b]);
          while @bound(100000) (i_idx >= 0) {
            i_m = int(l_sf_m[i_idx]);
            if i_m <= i_m_lo { break; }
            i_slpf = int(l_sf_slpf[i_idx]);
            if i_slpf > i_pb || i_slpf < -i_pb {
              i_q = idiv_fast(in i_x, in i_m * i_pb);
              i_qw0 = idiv_fast(in i_q, in 210);
              i_qr = i_q - i_qw0 * 210;
              i_qw = i_qw0 - i_seg_w0;
              i_qblk = bit_shr(i_qw, 4);
              i_qpref = 0;
              for i_bi in 0..i_qblk { i_qpref += int(l_phi_blk[i_bi]); }
              i_wstart = bit_shl(i_qblk, 4);
              for i_wi in i_wstart..i_qw { i_qpref += bit_popcnt(int(l_phi_bits[i_wi])); }
              i_qk = int(l_cnt[i_qr]);
              i_qmask = bit_shl(1, i_qk) - 1;
              i_qpref += bit_popcnt(bit_and(int(l_phi_bits[i_qw]), i_qmask));
              i_pv = i_bbase + i_qpref;
              if i_slpf > 0 { i_s_hard -= i_pv; } else { i_s_hard += i_pv; }
            }
            i_idx -= 1;
          }
          l_m_ptr[i_b] = float(i_idx);
        } else {
          i_j = int(l_m_ptr[i_b]);
          while @bound(40000) (i_j > i_b) {
            i_pj = int(l_primes[i_j]);
            if i_pj <= i_m_stop { break; }
            i_q = idiv_fast(in i_x, in i_pj * i_pb);
            i_qw0 = idiv_fast(in i_q, in 210);
            i_qr = i_q - i_qw0 * 210;
            i_qw = i_qw0 - i_seg_w0;
            i_qblk = bit_shr(i_qw, 4);
            i_qpref = 0;
            for i_bi in 0..i_qblk { i_qpref += int(l_phi_blk[i_bi]); }
            i_wstart = bit_shl(i_qblk, 4);
            for i_wi in i_wstart..i_qw { i_qpref += bit_popcnt(int(l_phi_bits[i_wi])); }
            i_qk = int(l_cnt[i_qr]);
            i_qmask = bit_shl(1, i_qk) - 1;
            i_qpref += bit_popcnt(bit_and(int(l_phi_bits[i_qw]), i_qmask));
            i_s_hard += i_bbase + i_qpref;
            i_j -= 1;
          }
          l_m_ptr[i_b] = float(i_j);
        }

        l_phi_base[i_b - 1] = float(i_bbase + i_seg_alive);

        if i_b < i_b4 {
          // Cross off multiples k * i_pb in [i_seg_l, i_seg_r), starting from k >= 1 (zero divisions in loop)
          i_kmin = idiv_fast(in i_seg_l + i_pb - 1, in i_pb);
          if i_kmin < 1 { i_kmin = 1; }
          w210_step_init(
            in i_pb, in l_bit, in l_cnt, in l_res, in i_kmin,
            out i_ki, out i_mw, out i_mr,
            out i_dw2, out i_dr2, out i_dw4, out i_dr4, out i_dw6, out i_dr6, out i_dw8, out i_dr8, out i_dw10, out i_dr10
          );
          i_w_rel = i_mw - i_seg_w0;
          while @bound(4096) (i_w_rel < 256) {
            i_bm = int(l_bit[i_mr]);
            i_bitmask = bit_shl(1, i_bm);
            i_wd = int(l_phi_bits[i_w_rel]);
            if bit_and(i_wd, i_bitmask) != 0 {
              l_phi_bits[i_w_rel] = float(bit_xor(i_wd, i_bitmask));
              i_blki = bit_shr(i_w_rel, 4);
              l_phi_blk[i_blki] = float(int(l_phi_blk[i_blki]) - 1);
              i_seg_alive -= 1;
            }
            i_gap = int(l_w210_step[i_ki]);
            i_ki += 1; if i_ki == 48 { i_ki = 0; }
            if i_gap == 4 { i_w_rel += i_dw4; i_mr += i_dr4; }
            else if i_gap == 2 { i_w_rel += i_dw2; i_mr += i_dr2; }
            else if i_gap == 6 { i_w_rel += i_dw6; i_mr += i_dr6; }
            else if i_gap == 8 { i_w_rel += i_dw8; i_mr += i_dr8; }
            else { i_w_rel += i_dw10; i_mr += i_dr10; }
            if i_mr >= 210 { i_mr -= 210; i_w_rel += 1; }
          }
        }
      }
    }
  }

  return i_s0 + i_s_easy + i_s_hard + i_a - 1 - i_p2;
}

// ---------------------------------------------------------------------------
// 5. Stage 3: Zero-Division Wheel-210 Segment Extraction & Sieve
// ---------------------------------------------------------------------------

fn sieve_w210_segment(
  in i_w_lo, in i_wc,
  in l_res, in l_bit, in l_cnt, in l_w210_step, in l_primes, inout l_seg
) -> void {
  i_full48 = 281474976710655;
  for i_k in 0..i_wc { l_seg[i_k] = float(i_full48); }
  if i_w_lo == 0 { l_seg[0] = float(i_full48 - 1); }

  i_x_lo = i_w_lo * 210;
  i_x_hi = (i_w_lo + i_wc) * 210 - 1;
  i_s_lim = isqrt_i64(in i_x_hi);
  i_np = int(l_primes[0]);

  i_ki = 0; i_mw = 0; i_mr = 0;
  i_dw2 = 0; i_dr2 = 0; i_dw4 = 0; i_dr4 = 0; i_dw6 = 0; i_dr6 = 0; i_dw8 = 0; i_dr8 = 0; i_dw10 = 0; i_dr10 = 0;
  for i_idx in 5..(i_np + 1) {
    i_p = int(l_primes[i_idx]);
    if i_p > i_s_lim { break; }
    i_kmin = idiv(in i_x_lo + i_p - 1, in i_p);
    if i_kmin < i_p { i_kmin = i_p; }
    w210_step_init(
      in i_p, in l_bit, in l_cnt, in l_res, in i_kmin,
      out i_ki, out i_mw, out i_mr,
      out i_dw2, out i_dr2, out i_dw4, out i_dr4, out i_dw6, out i_dr6, out i_dw8, out i_dr8, out i_dw10, out i_dr10
    );
    i_wi = i_mw - i_w_lo;
    while @bound(16384) (i_wi < i_wc) {
      i_bm = int(l_bit[i_mr]);
      l_seg[i_wi] = float(bit_and(int(l_seg[i_wi]), bit_not(bit_shl(1, i_bm))));
      i_gap = int(l_w210_step[i_ki]);
      i_ki += 1; if i_ki == 48 { i_ki = 0; }
      if i_gap == 4 { i_wi += i_dw4; i_mr += i_dr4; }
      else if i_gap == 2 { i_wi += i_dw2; i_mr += i_dr2; }
      else if i_gap == 6 { i_wi += i_dw6; i_mr += i_dr6; }
      else if i_gap == 8 { i_wi += i_dw8; i_mr += i_dr8; }
      else { i_wi += i_dw10; i_mr += i_dr10; }
      if i_mr >= 210 { i_mr -= 210; i_wi += 1; }
    }
  }
}

fn nth_prime_rw210(
  in i_n,
  in l_res, in l_bit, in l_cnt, in l_w210_step, in l_bits, in l_pref, in l_primes, in l_sf_m, in l_sf_slpf,
  inout l_phi_bits, inout l_phi_blk, inout l_phi_base, inout l_m_ptr, inout l_seg,
  out i_x0_out, out i_pi0_out, out i_delta_out
) -> i64 {
  i_x0_out = i_n; i_pi0_out = i_n; i_delta_out = 0;
  i_rem = 0; i_wd = 0;
  if i_n <= 4 {
    if i_n == 1 { return 2; }
    if i_n == 2 { return 3; }
    if i_n == 3 { return 5; }
    return 7;
  }

  i_end = l_pref.len() - 1;
  i_lut_max = 4 + int(l_pref[i_end]);
  if i_n <= i_lut_max {
    i_target = i_n - 4;
    i_lo = 0; i_hi = 39999;
    while @bound(20) (i_lo < i_hi) {
      i_mid = idiv(in i_lo + i_hi + 1, in 2);
      if int(l_pref[i_mid]) < i_target { i_lo = i_mid; } else { i_hi = i_mid - 1; }
    }
    i_rem = i_target - int(l_pref[i_lo]);
    i_wd = int(l_bits[i_lo]);
    for i_step in 1..i_rem { i_wd = bit_and(i_wd, i_wd - 1); }
    i_ans = i_lo * 210 + int(l_res[bit_ctz(i_wd)]);
    i_x0_out = i_ans; i_pi0_out = i_n; i_delta_out = 0;
    return i_ans;
  }

  i_x0 = r16_inv_guess(in i_n);
  i_m = pi_lmo_exact(in i_x0, in l_res, in l_bit, in l_cnt, in l_w210_step, in l_bits, in l_pref, in l_primes, in l_sf_m, in l_sf_slpf, inout l_phi_bits, inout l_phi_blk, inout l_phi_base, inout l_m_ptr);
  i_delta = i_n - i_m;
  i_x0_out = i_x0; i_pi0_out = i_m; i_delta_out = i_delta;

  i_w0 = idiv(in i_x0, in 210);
  i_r0 = i_x0 - i_w0 * 210;
  i_k0 = int(l_cnt[i_r0]);
  i_abs_d = i_delta;
  if i_abs_d < 0 { i_abs_d = -i_abs_d; }
  i_abs_d += 1;
  i_est_span = i_abs_d * (int(floor(log(float(i_x0)))) + 2) + 1024;
  i_wc_seg = idiv(in i_est_span, in 210) + 4;
  if i_wc_seg < 16 { i_wc_seg = 16; }
  if i_wc_seg > 2048 { i_wc_seg = 2048; }

  if i_delta > 0 {
    i_rem = i_delta;
    i_cur_w = i_w0;
    i_low_keep = bit_not(bit_shl(1, i_k0) - 1);
    for i_seg_iter in 0..512 {
      sieve_w210_segment(in i_cur_w, in i_wc_seg, in l_res, in l_bit, in l_cnt, in l_w210_step, in l_primes, inout l_seg);
      if i_seg_iter == 0 { l_seg[0] = float(bit_and(int(l_seg[0]), i_low_keep)); }
      for i_wi in 0..i_wc_seg {
        i_wd = int(l_seg[i_wi]);
        i_pc = bit_popcnt(i_wd);
        if i_rem <= i_pc {
          for i_s in 1..i_rem { i_wd = bit_and(i_wd, i_wd - 1); }
          return (i_cur_w + i_wi) * 210 + int(l_res[bit_ctz(i_wd)]);
        }
        i_rem -= i_pc;
      }
      i_cur_w += i_wc_seg;
    }
  } else {
    i_rem = 1 - i_delta;
    i_hi_w = i_w0;
    i_top_keep = bit_shl(1, i_k0) - 1;
    for i_seg_iter in 0..512 {
      i_lo_w = i_hi_w - (i_wc_seg - 1);
      if i_lo_w < 0 { i_lo_w = 0; }
      i_wc = i_hi_w - i_lo_w + 1;
      sieve_w210_segment(in i_lo_w, in i_wc, in l_res, in l_bit, in l_cnt, in l_w210_step, in l_primes, inout l_seg);
      if i_seg_iter == 0 {
        l_seg[i_wc - 1] = float(bit_and(int(l_seg[i_wc - 1]), i_top_keep));
      }
      i_wi = i_wc - 1;
      while @bound(2048) (i_wi >= 0) {
        i_wd = int(l_seg[i_wi]);
        i_pc = bit_popcnt(i_wd);
        if i_rem <= i_pc {
          for i_s in 1..i_rem {
            i_hb = 63 - bit_clz(i_wd);
            i_wd = bit_xor(i_wd, bit_shl(1, i_hb));
          }
          i_ans_b = 63 - bit_clz(i_wd);
          return (i_lo_w + i_wi) * 210 + int(l_res[i_ans_b]);
        }
        i_rem -= i_pc;
        i_wi -= 1;
      }
      i_hi_w = i_lo_w - 1;
    }
  }
  return -1;
}

// Baseline full odd-only segmented sieve (O(p_n log log p_n)) for true speedup comparison
fn nth_prime_sieve_baseline(in i_n, in l_primes, inout l_seg) -> i64 {
  if i_n == 1 { return 2; }
  i_lim = int(float(i_n) * (log(max(float(i_n), 4.0)) + log(log(max(float(i_n), 4.0))) + 3.0)) + 64;
  i_seg_half = 8192; // covers 16,384 integers per chunk in 8192 slots
  i_cnt = 1;
  i_np = int(l_primes[0]);
  i_base = 1;
  while @bound(30000) (i_base <= i_lim) {
    for i_j in 0..i_seg_half { l_seg[i_j] = 1.0; }
    if i_base == 1 { l_seg[0] = 0.0; }
    i_hi = i_base + 2 * i_seg_half - 2;
    i_sq = isqrt_i64(in i_hi);
    for i_k in 2..(i_np + 1) {
      i_p = int(l_primes[i_k]);
      if i_p > i_sq { break; }
      i_st = i_p * i_p;
      if i_st < i_base {
        i_st = idiv(in i_base + i_p - 1, in i_p) * i_p;
      }
      if i_st % 2 == 0 { i_st += i_p; }
      i_m = i_st;
      while @bound(8192) (i_m <= i_hi) {
        l_seg[idiv(in i_m - i_base, in 2)] = 0.0;
        i_m += 2 * i_p;
      }
    }
    for i_j in 0..i_seg_half {
      if l_seg[i_j] > 0.5 {
        i_cnt += 1;
        if i_cnt == i_n { return i_base + 2 * i_j; }
      }
    }
    i_base += 2 * i_seg_half;
  }
  return -1;
}

// ---------------------------------------------------------------------------
// 6. Branchless @gpu Wheel-210 & R6 Error Heatmap Renderer
// ---------------------------------------------------------------------------

@gpu(16, 16) @budget(mem: 64KB, cache: 8KB, call: 2KB)
functio render_prime_viz(in i_gx, in i_gy, out g_fb, in l_bits, in l_res, in l_vis) -> void {
  f_w = l_vis[0]; f_h = l_vis[1]; f_speedup = l_vis[2]; f_t = l_vis[3];
  p_uv = vec2((float(i_gx) - f_w * 0.5) / f_h, (f_h * 0.5 - float(i_gy)) / f_h);
  f_rad = length(p_uv);
  f_ang = atan2(p_uv.y, p_uv.x) + f_t * 0.15;
  f_norm_a = fract((f_ang / 6.2831853) + 1.0);

  // Wheel-210 angular sector + radial prime LUT density ring
  i_wi = int(clamp(floor(f_rad * 520.0), 0.0, 499.0));
  i_bi = int(clamp(floor(f_norm_a * 48.0), 0.0, 47.0));
  i_wd = int(l_bits[i_wi]);
  f_is_prime = float(bit_and(bit_shr(i_wd, i_bi), 1));
  f_dens = clamp(float(bit_popcnt(i_wd)) / 24.0, 0.0, 1.0);
  w_cm = ui.cmap_turbo(in clamp(f_dens * 0.72 + f_is_prime * 0.25, 0.0, 1.0));
  f_ring = smoothstep(0.06, 0.46, f_rad) * (1.0 - smoothstep(0.45, 0.49, f_rad));
  w_bg = mix(vec3(0.04, 0.06, 0.12), vec3(0.08, 0.13, 0.22), clamp(1.0 - f_rad, 0.0, 1.0));
  w_col = mix(w_bg, w_cm * (0.45 + 0.65 * f_is_prime), f_ring);
  f_glow = pow(clamp(1.0 - abs(f_rad - 0.25) * 4.0, 0.0, 1.0), 3.0) * clamp(f_speedup * 0.04, 0.0, 0.6);
  w_col = clamp(w_col + vec3(0.15, 0.65, 0.95) * f_glow, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0));
  g_fb.set(i_gx, i_gy, rgba(w_col.x, w_col.y, w_col.z, 1.0));
}

// ---------------------------------------------------------------------------
// 7. Hybrid Solver: Exact LMO-W210 (N <= 10^11) + R16-MR64 Certified (<= 10^16)
// ---------------------------------------------------------------------------

fn solve_nth_prime_up_to_1e16(
  in i_n,
  in l_res, in l_bit, in l_cnt, in l_w210_step, in l_bits, in l_pref, in l_primes, in l_sf_m, in l_sf_slpf,
  inout l_phi_bits, inout l_phi_blk, inout l_phi_base, inout l_m_ptr, inout l_seg,
  out i_x0_out, out i_pi0_out, out i_delta_out, out i_lo_out, out i_hi_out, out b_exact_out
) -> i64 {
  dusart_bounds(in i_n, out i_lo_out, out i_hi_out);
  if i_n <= 100000000000 {
    b_exact_out = true;
    return nth_prime_rw210(in i_n, in l_res, in l_bit, in l_cnt, in l_w210_step, in l_bits, in l_pref, in l_primes, in l_sf_m, in l_sf_slpf, inout l_phi_bits, inout l_phi_blk, inout l_phi_base, inout l_m_ptr, inout l_seg, out i_x0_out, out i_pi0_out, out i_delta_out);
  }
  b_exact_out = false;
  i_x0_out = r16_inv_guess(in i_n);
  i_p = nearest_prime_u64(in i_x0_out);
  i_pi0_out = i_n;
  i_delta_out = i_p - i_x0_out;
  return i_p;
}

// ---------------------------------------------------------------------------
// 8. Entry Point: Direct Click-to-Launch GUI Window + CLI & Smoke Modes
// ---------------------------------------------------------------------------

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  if s_ai == "status" {
    print("{\"app\":\"RW210 Nth Prime Explorer\",\"version\":\"1.3\",\"kind\":\"math\",\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"RW210 Nth Prime Explorer\",\"version\":\"1.3\",\"max_n\":10000000000000000,\"offline\":true}");
    return 0;
  }
  b_ai_smoke = s_ai == "smoke";
  l_res[64] @stack(sieve_lut) = [];
  l_bit[224] @stack(sieve_lut) = [];
  l_cnt[224] @stack(sieve_lut) = [];
  l_w210_step[64] @stack(sieve_lut) = [];
  l_bits[40016] @stack(sieve_lut) = [];
  l_pref[40016] @stack(sieve_lut) = [];
  l_primes[135000] @stack(sieve_lut) = [];
  l_s_lpf[350000] @stack(sieve_lut) = [];
  l_sf_m[82000] @stack(sieve_lut) = [];
  l_sf_slpf[82000] @stack(sieve_lut) = [];

  l_phi_bits[264] @stack(work) = [];
  for i_z in 0..264 { l_phi_bits.push(0.0); }
  l_phi_blk[32] @stack(work) = [];
  for i_z in 0..32 { l_phi_blk.push(0.0); }
  l_phi_base[320] @stack(work) = [];
  for i_z in 0..320 { l_phi_base.push(0.0); }
  l_m_ptr[320] @stack(work) = [];
  for i_z in 0..320 { l_m_ptr.push(0.0); }
  l_seg[8192] @stack(work) = [];
  for i_z in 0..8192 { l_seg.push(0.0); }

  f_t_init = clock_ms();
  build_rw210_tables(out l_res, out l_bit, out l_cnt, out l_w210_step, out l_bits, out l_pref, out l_primes, out l_s_lpf, out l_sf_m, out l_sf_slpf);
  f_init_ms = clock_ms() - f_t_init;
  i_x0 = 0; i_pi0 = 0; i_d = 0; i_lo = 0; i_hi = 0; b_exact = true; f_t0 = 0.0;

  // Interactive single-query CLI mode: `sae_runner.exe examples/nth_prime_rw210.sae -- <N>`
  if args_len() >= 2 && arg_at(1) != "--smoke-test" && arg_at(1) != "--window" && arg_at(1) != "--window-smoke" && !b_ai_smoke {
    i_q = str_to_int(arg_at(1));
    if i_q < 1 { i_q = 1; }
    if i_q > 10000000000000000 { i_q = 10000000000000000; }
    f_t0 = clock_ms();
    i_p = solve_nth_prime_up_to_1e16(in i_q, in l_res, in l_bit, in l_cnt, in l_w210_step, in l_bits, in l_pref, in l_primes, in l_sf_m, in l_sf_slpf, inout l_phi_bits, inout l_phi_blk, inout l_phi_base, inout l_m_ptr, inout l_seg, out i_x0, out i_pi0, out i_d, out i_lo, out i_hi, out b_exact);
    f_ms = clock_ms() - f_t0;
    s_mode_c = select(b_exact, "EXACT_LMO_W210", "R16_MR64_CERT");
    print("RW210_QUERY N=" + str(i_q) + " mode=" + s_mode_c + " x0=" + str(i_x0) + " pi_x0=" + str(i_pi0) + " delta=" + str(i_d) + " p_n=" + str(i_p) + " dusart=[" + str(i_lo) + "," + str(i_hi) + "] query_ms=" + ui.fmt_fixed2(in f_ms) + " init_ms=" + ui.fmt_fixed2(in f_init_ms));
    return 0;
  }

  // Headless verification + baseline benchmark mode: `--smoke-test`
  if (args_len() >= 2 && arg_at(1) == "--smoke-test") || b_ai_smoke {
    l_tests[16] @stack(work) = [1.0, 2.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0, 10000000.0, 100000000.0];
    l_exp[16] @stack(work) = [2.0, 3.0, 29.0, 541.0, 7919.0, 104729.0, 1299709.0, 15485863.0, 179424673.0, 2038074743.0];

    b_all_ok = true;
    f_ms_1e6 = 0.0; f_ms_1e7 = 0.0; f_ms_1e8 = 0.0;
    for i_i in 0..10 {
      i_nq = int(l_tests[i_i]);
      i_ex = int(l_exp[i_i]);
      f_t0 = clock_ms();
      i_got = nth_prime_rw210(in i_nq, in l_res, in l_bit, in l_cnt, in l_w210_step, in l_bits, in l_pref, in l_primes, in l_sf_m, in l_sf_slpf, inout l_phi_bits, inout l_phi_blk, inout l_phi_base, inout l_m_ptr, inout l_seg, out i_x0, out i_pi0, out i_d);
      f_dt = clock_ms() - f_t0;
      if i_got != i_ex { b_all_ok = false; }
      if i_nq == 1000000 { f_ms_1e6 = f_dt; }
      if i_nq == 10000000 { f_ms_1e7 = f_dt; }
      if i_nq == 100000000 { f_ms_1e8 = f_dt; }
      print("p(" + str(i_nq) + ")=" + str(i_got) + " expected=" + str(i_ex) + " ok=" + str(i_got == i_ex) + " x0=" + str(i_x0) + " delta=" + str(i_d) + " ms=" + ui.fmt_fixed2(in f_dt));
    }

    // Exact N = 10^9, N = 10^10 and N = 10^11 LMO-W210 checks
    f_t9 = clock_ms();
    i_p9 = nth_prime_rw210(in 1000000000, in l_res, in l_bit, in l_cnt, in l_w210_step, in l_bits, in l_pref, in l_primes, in l_sf_m, in l_sf_slpf, inout l_phi_bits, inout l_phi_blk, inout l_phi_base, inout l_m_ptr, inout l_seg, out i_x0, out i_pi0, out i_d);
    f_ms9 = clock_ms() - f_t9;
    b_ok9 = i_p9 == 22801763489;
    if !b_ok9 { b_all_ok = false; }
    print("p(1000000000)=" + str(i_p9) + " expected=22801763489 ok=" + str(b_ok9) + " x0=" + str(i_x0) + " delta=" + str(i_d) + " ms=" + ui.fmt_fixed2(in f_ms9));

    f_t10 = clock_ms();
    i_p10 = nth_prime_rw210(in 10000000000, in l_res, in l_bit, in l_cnt, in l_w210_step, in l_bits, in l_pref, in l_primes, in l_sf_m, in l_sf_slpf, inout l_phi_bits, inout l_phi_blk, inout l_phi_base, inout l_m_ptr, inout l_seg, out i_x0, out i_pi0, out i_d);
    f_ms10 = clock_ms() - f_t10;
    b_ok10 = i_p10 == 252097800623;
    if !b_ok10 { b_all_ok = false; }
    print("p(10000000000)=" + str(i_p10) + " expected=252097800623 ok=" + str(b_ok10) + " x0=" + str(i_x0) + " delta=" + str(i_d) + " ms=" + ui.fmt_fixed2(in f_ms10));

    f_t11 = clock_ms();
    i_p11 = nth_prime_rw210(in 100000000000, in l_res, in l_bit, in l_cnt, in l_w210_step, in l_bits, in l_pref, in l_primes, in l_sf_m, in l_sf_slpf, inout l_phi_bits, inout l_phi_blk, inout l_phi_base, inout l_m_ptr, inout l_seg, out i_x0, out i_pi0, out i_d);
    f_ms11 = clock_ms() - f_t11;
    b_ok11 = i_p11 == 2760727302517;
    if !b_ok11 { b_all_ok = false; }
    print("p(100000000000)=" + str(i_p11) + " expected=2760727302517 ok=" + str(b_ok11) + " x0=" + str(i_x0) + " delta=" + str(i_d) + " ms=" + ui.fmt_fixed2(in f_ms11));

    // Analytic R16-Newton + Deterministic MR64 + Dusart check at N = 10^16
    i_n16 = 10000000000000000;
    f_t16 = clock_ms();
    i_p16 = solve_nth_prime_up_to_1e16(in i_n16, in l_res, in l_bit, in l_cnt, in l_w210_step, in l_bits, in l_pref, in l_primes, in l_sf_m, in l_sf_slpf, inout l_phi_bits, inout l_phi_blk, inout l_phi_base, inout l_m_ptr, inout l_seg, out i_x0, out i_pi0, out i_d, out i_lo, out i_hi, out b_exact);
    f_ms16 = clock_ms() - f_t16;
    b_ok16 = !b_exact && is_prime_u64(in i_p16) && i_p16 >= i_lo && i_p16 <= i_hi;
    if !b_ok16 { b_all_ok = false; }
    print("p_est(10000000000000000)=" + str(i_p16) + " mr64_prime=" + str(is_prime_u64(in i_p16)) + " in_dusart=" + str(i_p16 >= i_lo && i_p16 <= i_hi) + " dusart=[" + str(i_lo) + "," + str(i_hi) + "] ms=" + ui.fmt_fixed2(in f_ms16));

    f_sb0 = clock_ms();
    i_b6 = nth_prime_sieve_baseline(in 1000000, in l_primes, inout l_seg);
    f_base_1e6 = clock_ms() - f_sb0;

    f_sb1 = clock_ms();
    i_b7 = nth_prime_sieve_baseline(in 10000000, in l_primes, inout l_seg);
    f_base_1e7 = clock_ms() - f_sb1;

    f_spd7 = f_base_1e7 / max(f_ms_1e7, 0.05);
    print("BASELINE_VS_RW210 init_ms=" + ui.fmt_fixed2(in f_init_ms) + " base_1e6_ms=" + ui.fmt_fixed2(in f_base_1e6) + " rw210_1e6_ms=" + ui.fmt_fixed2(in f_ms_1e6) + " base_1e7_ms=" + ui.fmt_fixed2(in f_base_1e7) + " rw210_1e7_ms=" + ui.fmt_fixed2(in f_ms_1e7) + " rw210_1e8_ms=" + ui.fmt_fixed2(in f_ms_1e8) + " speedup_1e7=" + ui.fmt_fixed2(in f_spd7) + "x base_ok=" + str(i_b6 == 15485863 && i_b7 == 179424673));

    g_fb_s @stack(fb) = img(480, 270);
    l_vis_s[8] @stack(work) = [480.0, 270.0, f_spd7, 1.0];
    dispatch(render_prime_viz, 480, 270, out g_fb_s, in l_bits, in l_res, in l_vis_s);
    g_fb_s.save_bmp("examples/nth_prime_rw210_preview.bmp");

    if !b_all_ok || i_b6 != 15485863 || i_b7 != 179424673 {
      print("NTH_PRIME_RW210 FAIL");
      return 1;
    }
    print("NTH_PRIME_RW210 SMOKE TEST OK");
    return 0;
  }

  // Default click-to-launch GUI window mode (no args, `--window`, or `--window-smoke`)
  b_win_smoke = args_len() >= 2 && arg_at(1) == "--window-smoke";
  g_fb @stack(fb) = img(480, 270);
  l_vis[8] @stack(work) = [480.0, 270.0, 330.0, 0.0];

  i_sel = 10000000;
  s_input = "10000000";
  i_cx0 = 0; i_cpi = 0; i_cd = 0; i_clo = 0; i_chi = 0; b_cexact = true;
  f_qt0 = clock_ms();
  i_cur_p = solve_nth_prime_up_to_1e16(in i_sel, in l_res, in l_bit, in l_cnt, in l_w210_step, in l_bits, in l_pref, in l_primes, in l_sf_m, in l_sf_slpf, inout l_phi_bits, inout l_phi_blk, inout l_phi_base, inout l_m_ptr, inout l_seg, out i_cx0, out i_cpi, out i_cd, out i_clo, out i_chi, out b_cexact);
  f_qms = clock_ms() - f_qt0;

  s_h0 = "p(" + str(i_sel) + ")=" + str(i_cur_p) + " [" + ui.fmt_fixed2(in f_qms) + "ms]";
  s_h1 = ""; s_h2 = ""; s_h3 = ""; s_h4 = "";

  i_win = game_create("LMO-W210 N-th Prime Explorer (Up to 10^16) | F1-F11 Exact | Shift+F1..F5 | F11 1080p", 1032, 580, b_win_smoke);
  if i_win < 0 {
    print("NTH_PRIME_RW210 WINDOW CREATE FAIL");
    return 1;
  }

  f_anim = 0.0;
  b_run = true;
  i_frame = 0;
  while @bound(3600000) (b_run && game_poll(i_win) == 1) {
    if b_win_smoke && i_frame >= 3 { break; }
    if game_key_pressed(27) { b_run = false; }

    // Direct digit typing up to 17 digits (`10^16`): top row 0..9 (48..57) & Numpad 0..9 (96..105)
    for i_dkey in 48..58 {
      if game_key_pressed(i_dkey) && str_len(s_input) < 17 {
        if s_input == "0" { s_input = str(i_dkey - 48); } else { s_input = s_input + str(i_dkey - 48); }
      }
    }
    for i_nkey in 96..106 {
      if game_key_pressed(i_nkey) && str_len(s_input) < 17 {
        if s_input == "0" { s_input = str(i_nkey - 96); } else { s_input = s_input + str(i_nkey - 96); }
      }
    }
    if game_key_pressed(8) {
      i_slen = str_len(s_input);
      if i_slen > 0 { s_input = str_slice(s_input, 0, i_slen - 1); }
    }
    if game_key_pressed(46) || game_key_pressed(67) { s_input = ""; }

    b_solve = false;
    if game_key_pressed(13) || game_key_pressed(32) {
      if str_len(s_input) > 0 {
        i_sel = str_to_int(s_input);
        b_solve = true;
      }
    }
    b_shift = game_key_down(16);
    // F1..F10 => 10^1..10^10 (Exact); Shift+F1..F6 => 10^11..10^16 (R16+MR64)
    for i_fkey in 112..122 {
      if game_key_pressed(i_fkey) {
        i_exp = i_fkey - 111;
        if b_shift && i_exp <= 6 { i_exp += 10; }
        i_sel = pow10_i64(in i_exp);
        s_input = str(i_sel);
        b_solve = true;
      }
    }
    if game_key_pressed(38) { i_sel += 1; s_input = str(i_sel); b_solve = true; }
    if game_key_pressed(40) { i_sel -= 1; s_input = str(i_sel); b_solve = true; }
    if game_key_pressed(39) {
      if i_sel <= 1000000000000000 { i_sel *= 10; } else { i_sel = 10000000000000000; }
      s_input = str(i_sel);
      b_solve = true;
    }
    if game_key_pressed(37) { i_sel = idiv(in i_sel, in 10); s_input = str(i_sel); b_solve = true; }
    if game_key_pressed(33) { i_sel += 1000; s_input = str(i_sel); b_solve = true; }
    if game_key_pressed(34) { i_sel -= 1000; s_input = str(i_sel); b_solve = true; }

    if b_solve {
      if i_sel < 1 { i_sel = 1; }
      if i_sel > 10000000000000000 { i_sel = 10000000000000000; }
      s_input = str(i_sel);
      f_qt = clock_ms();
      i_cur_p = solve_nth_prime_up_to_1e16(in i_sel, in l_res, in l_bit, in l_cnt, in l_w210_step, in l_bits, in l_pref, in l_primes, in l_sf_m, in l_sf_slpf, inout l_phi_bits, inout l_phi_blk, inout l_phi_base, inout l_m_ptr, inout l_seg, out i_cx0, out i_cpi, out i_cd, out i_clo, out i_chi, out b_cexact);
      f_qms = clock_ms() - f_qt;
      s_h4 = s_h3; s_h3 = s_h2; s_h2 = s_h1; s_h1 = s_h0;
      s_tag_h = select(b_cexact, "=", "~");
      s_h0 = "p(" + str(i_sel) + ")" + s_tag_h + str(i_cur_p) + " [" + ui.fmt_fixed2(in f_qms) + "ms]";
    }

    s_cursor = select(imod(in i_frame, in 40) < 20, "_", " ");
    s_disp_in = select(str_len(s_input) > 0, s_input + s_cursor, "<type N>" + s_cursor);
    s_ans_hdr = "EXACT LMO-W210 N-TH PRIME (" + ui.fmt_fixed2(in f_qms) + " ms):";
    s_stage = "LUT O(log W)";
    i_ar = 52; i_ag = 211; i_ab = 153;
    s_t1 = "Stage 1 (R16 Newton x0): " + str(i_cx0) + "  (|err|=" + str(abs(i_cx0 - i_cur_p)) + ")";
    s_t2 = "Stage 2 (LMO-W210 pi):   " + str(i_cpi);
    s_t3 = "Stage 3 (Delta Step):    " + str(i_cd) + " primes shifted";
    if b_cexact {
      if i_sel > 565000 {
        s_dir = select(i_cd > 0, "fwd ctz", "bwd clz");
        s_stage = "R16 + LMO-W210 + " + s_dir + " (Exact)";
      }
    } else {
      s_ans_hdr = "R16 + MR64 CERTIFIED PRIME (" + ui.fmt_fixed2(in f_qms) + " ms):";
      s_stage = "R16-Newton + 7-Base MR64 + Dusart Bounds";
      i_ar = 56; i_ag = 189; i_ab = 248;
      s_t1 = "Stage 1 (R16 Newton x0): " + str(i_cx0);
      s_t2 = "MR64 Proven Prime Shift: " + str(i_cd) + " from x0";
      s_t3 = "Dusart: [" + str(i_clo) + ", " + str(i_chi) + "]";
    }

    l_vis[2] = clamp(18.0 / max(f_qms, 0.05), 1.0, 40.0);
    l_vis[3] = f_anim;
    f_anim += 0.016;
    dispatch(render_prime_viz, 480, 270, out g_fb, in l_bits, in l_res, in l_vis);
    game_present(i_win, in g_fb, 0.16, 0.0, 0.0, 0.0, true);

    game_hud_begin(i_win);
    game_hud_rect(i_win, 14, 12, 1004, 34, 10, 18, 30, 200);
    game_hud_rect(i_win, 14, 12, 5, 34, 56, 189, 248, 245);
    game_hud_text(i_win, "LMO-W210 N-TH PRIME EXPLORER (1 .. 10^16)  |  Init " + ui.fmt_fixed2(in f_init_ms) + " ms  |  F11: Fullscreen  |  ESC: Quit", 28, 22, 235, 245, 255, 1);

    game_hud_rect(i_win, 14, 56, 516, 78, 12, 20, 34, 210);
    game_hud_rect(i_win, 14, 56, 5, 78, 56, 189, 248, 240);
    game_hud_text(i_win, "TYPE INDEX N (0-9, BACKSPACE, ENTER TO SOLVE):", 28, 64, 148, 196, 248, 1);
    game_hud_text(i_win, "N = " + s_disp_in, 28, 84, 255, 255, 255, 2);
    game_hud_text(i_win, "Exact LMO-W210: 1..10^11 | R16+MR64: >10^11..10^16 [C/Del: Clear]", 28, 114, 148, 163, 184, 1);

    game_hud_rect(i_win, 14, 144, 516, 86, 10, 26, 28, 215);
    game_hud_rect(i_win, 14, 144, 5, 86, i_ar, i_ag, i_ab, 245);
    game_hud_text(i_win, s_ans_hdr, 28, 152, 110, 231, 183, 1);
    game_hud_text(i_win, "p_n = " + str(i_cur_p), 28, 174, 74, 222, 128, 2);
    game_hud_text(i_win, "Mode: " + s_stage, 28, 208, 186, 230, 253, 1);

    game_hud_rect(i_win, 14, 240, 516, 118, 12, 20, 34, 205);
    game_hud_rect(i_win, 14, 240, 5, 118, 167, 139, 250, 240);
    game_hud_text(i_win, "ALGORITHM PIPELINE TELEMETRY:", 28, 248, 196, 181, 253, 1);
    game_hud_text(i_win, s_t1, 28, 270, 226, 232, 240, 1);
    game_hud_text(i_win, s_t2, 28, 290, 226, 232, 240, 1);
    game_hud_text(i_win, s_t3, 28, 310, 253, 224, 71, 1);
    ui.hud_bar(in i_win, in 28, in 332, in 486, in 10, in clamp(1.0 - f_qms / 16.67, 0.05, 1.0), in i_ar, in i_ag, in i_ab);

    ui.hud_card(in i_win, in 624, in 56, in 394, in 78, in "PRESETS & NAVIGATION KEYS", in "F1-F10: 10^1..10^10 | Shift+F1..F6: 10^11..10^16", in 56, in 189, in 248);
    game_hud_rect(i_win, 624, 144, 394, 156, 12, 20, 34, 200);
    game_hud_rect(i_win, 624, 144, 5, 156, 245, 158, 11, 240);
    game_hud_text(i_win, "RECENT QUERIES (= Exact, ~ R16+MR64):", 638, 152, 251, 191, 36, 1);
    if str_len(s_h0) > 0 { game_hud_text(i_win, s_h0, 638, 176, 226, 232, 240, 1); }
    if str_len(s_h1) > 0 { game_hud_text(i_win, s_h1, 638, 198, 203, 213, 225, 1); }
    if str_len(s_h2) > 0 { game_hud_text(i_win, s_h2, 638, 220, 180, 196, 214, 1); }
    if str_len(s_h3) > 0 { game_hud_text(i_win, s_h3, 638, 242, 148, 163, 184, 1); }
    if str_len(s_h4) > 0 { game_hud_text(i_win, s_h4, 638, 264, 128, 142, 162, 1); }

    game_hud_rect(i_win, 14, 536, 1004, 30, 10, 18, 30, 190);
    game_hud_text(i_win, "Up/Dn: +/-1  |  L/R: /10 or x10  |  PgUp/Dn: +/-1000  |  LMO Wheel-210 L=8.4M LUT | O(x^(2/3)/log^2 x)", 24, 545, 148, 163, 184, 1);
    game_hud_end(i_win);

    game_sleep_ms(16);
    i_frame += 1;
  }
  game_destroy(i_win);

  if b_win_smoke {
    print("NTH_PRIME_RW210 WINDOW SMOKE OK p=" + str(i_cur_p));
  }
  return 0;
}
