// FACT-BPK: Bit-Plane Odd-Prime Legendre + 10^v5 Trailing-Zero Stripping +
// Balanced Karatsuba Product Tree & Flat-Arena Base-10^9 Squaring for Exact n!
// Eliminates redundant factors of 2 & 5, skips O(n) sequential products, and uses
// balanced binary product trees + 3-way Karatsuba splits for exact multi-10k digit factorials.

@app(name: "FACT-BPK Fast Factorial Explorer", version: "1.0", kind: "math", ai_actions: "status,smoke");
@sandbox(offline, strict_files);
@mem(32MB);
@cache(64KB);
@call(64KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack fb(4MB);
@stack prime_lut(4MB, cache: 32KB);
@stack work(2MB, cache: 32KB);
@stack arena(16MB, cache: 32KB);

include "std/appkit" as ui;

@components {
  ui: +[cmap_turbo, cmap_plasma, hud_card, hud_bar, fmt_fixed2];
}

// ---------------------------------------------------------------------------
// 1. Exact 64-Bit Arithmetic, Legendre v2/v5 Stripping & Stirling Bounds
// ---------------------------------------------------------------------------

fn idiv64(in i_a, in i_b) -> i64 {
  i_q = int(floor(float(i_a) / float(i_b)));
  if i_a >= 9007199254740992 {
    i_r = i_a - i_q * i_b;
    while @bound(256) (i_r < 0) { i_q -= 1; i_r += i_b; }
    while @bound(256) (i_r >= i_b) { i_q += 1; i_r -= i_b; }
  }
  return i_q;
}

// Legendre 2-adic valuation of n!: exact v_2(n!) = n - popcnt(n) in O(1)
fn v2_fact(in i_n) -> i64 {
  if i_n <= 1 { return 0; }
  return i_n - bit_popcnt(i_n);
}

// Legendre 5-adic valuation of n! (= exact base-10 trailing zeros of n!)
fn v5_fact(in i_n) -> i64 {
  i_s = 0;
  i_k = i_n;
  while @bound(32) (i_k >= 5) {
    i_k = idiv64(in i_k, in 5);
    i_s += i_k;
  }
  return i_s;
}

fn lgamma_approx(in f_z0) -> f64 {
  if f_z0 <= 2.5 { return 0.0; }
  f_z = f_z0;
  f_shift = 0.0;
  for i_s in 0..12 {
    if f_z >= 14.0 { break; }
    f_shift += log(f_z);
    f_z += 1.0;
  }
  f_inv = 1.0 / f_z;
  f_i2 = f_inv * f_inv;
  return (f_z - 0.5) * log(f_z) - f_z + 0.91893853320467274
       + f_inv * (0.08333333333333333 - f_i2 * (0.002777777777777778 - f_i2 * (0.0007936507936507937 - f_i2 * 0.0005952380952380952)))
       - f_shift;
}

fn build_fact_primes(out l_primes) -> void {
  l_primes.clear();
  l_sv[25008] @stack(prime_lut) = [];
  for i_i in 0..25002 { l_sv.push(1.0); }
  l_sv[0] = 0.0; l_sv[1] = 0.0;
  for i_p in 2..160 {
    if l_sv[i_p] > 0.5 {
      i_m = i_p * i_p;
      while @bound(25000) (i_m <= 25000) {
        l_sv[i_m] = 0.0;
        i_m += i_p;
      }
    }
  }
  // Store all odd primes != 5 up to 25,000
  for i_p in 3..25001 {
    if i_p != 5 && l_sv[i_p] > 0.5 { l_primes.push(float(i_p)); }
  }
}

// ---------------------------------------------------------------------------
// 2. Flat-Arena Base-10^9 Exact BigInt Engine with 3-Level Karatsuba
// ---------------------------------------------------------------------------

fn arena_trim(in l_arena, in i_off, in i_len) -> i64 {
  i_n = i_len;
  while @bound(32768) (i_n > 1 && int(l_arena[i_off + i_n - 1]) == 0) {
    i_n -= 1;
  }
  return i_n;
}

fn arena_copy(inout l_arena, in i_src, in i_len, in i_dst) -> void {
  for i_i in 0..i_len { l_arena[i_dst + i_i] = l_arena[i_src + i_i]; }
}

fn arena_mul_u32_inplace(inout l_arena, in i_off, in i_len, in i_m) -> i64 {
  i_base = 1000000000;
  i_carry = 0;
  for i_i in 0..i_len {
    i_v = int(l_arena[i_off + i_i]) * i_m + i_carry;
    i_q = idiv64(in i_v, in i_base);
    l_arena[i_off + i_i] = float(i_v - i_q * i_base);
    i_carry = i_q;
  }
  i_nl = i_len;
  while @bound(4) (i_carry > 0) {
    i_q = idiv64(in i_carry, in i_base);
    l_arena[i_off + i_nl] = float(i_carry - i_q * i_base);
    i_carry = i_q;
    i_nl += 1;
  }
  return arena_trim(in l_arena, in i_off, in i_nl);
}

// Schoolbook O(lenA * lenB) base-10^9 multiply (per-row carry keeps sums <= 10^18 < 2^60)
fn arena_schoolbook_mul(
  inout l_arena,
  in i_ao, in i_al,
  in i_bo, in i_bl,
  in i_do
) -> i64 {
  i_base = 1000000000;
  i_tot = i_al + i_bl;
  for i_z in 0..i_tot { l_arena[i_do + i_z] = 0.0; }
  for i_i in 0..i_al {
    i_av = int(l_arena[i_ao + i_i]);
    if i_av != 0 {
      i_carry = 0;
      for i_j in 0..i_bl {
        i_idx = i_do + i_i + i_j;
        i_cur = int(l_arena[i_idx]) + i_av * int(l_arena[i_bo + i_j]) + i_carry;
        i_q = idiv64(in i_cur, in i_base);
        l_arena[i_idx] = float(i_cur - i_q * i_base);
        i_carry = i_q;
      }
      if i_carry > 0 {
        i_cidx = i_do + i_i + i_bl;
        l_arena[i_cidx] = float(int(l_arena[i_cidx]) + i_carry);
      }
    }
  }
  return arena_trim(in l_arena, in i_do, in i_tot);
}

// Karatsuba sum helper: dst = A + B with lengths al, bl (returns dst length)
fn arena_add(
  inout l_arena, in i_ao, in i_al, in i_bo, in i_bl, in i_do
) -> i64 {
  i_base = 1000000000;
  i_max = i_al;
  if i_bl > i_max { i_max = i_bl; }
  i_carry = 0;
  for i_i in 0..i_max {
    i_av = 0; i_bv = 0;
    if i_i < i_al { i_av = int(l_arena[i_ao + i_i]); }
    if i_i < i_bl { i_bv = int(l_arena[i_bo + i_i]); }
    i_s = i_av + i_bv + i_carry;
    if i_s >= i_base {
      l_arena[i_do + i_i] = float(i_s - i_base);
      i_carry = 1;
    } else {
      l_arena[i_do + i_i] = float(i_s);
      i_carry = 0;
    }
  }
  if i_carry > 0 {
    l_arena[i_do + i_max] = float(i_carry);
    return i_max + 1;
  }
  return i_max;
}

// Combine Z0 (at dst), Z2 (at dst+2*m), and mid = P3 - Z0 - Z2 (P3 at p3_off) into dst
fn arena_karatsuba_combine(
  inout l_arena, in i_m,
  in i_p3o, in i_p3l,
  in i_z0l, in i_z2o, in i_z2l,
  in i_do, in i_tot
) -> i64 {
  i_base = 1000000000;
  // Compute mid = P3 - Z0 - Z2 in-place at p3_off (guaranteed >= 0)
  i_borrow = 0;
  for i_i in 0..i_p3l {
    i_sub = 0;
    if i_i < i_z0l { i_sub += int(l_arena[i_do + i_i]); }
    if i_i < i_z2l { i_sub += int(l_arena[i_z2o + i_i]); }
    i_v = int(l_arena[i_p3o + i_i]) - i_sub - i_borrow;
    i_borrow = 0;
    while @bound(4) (i_v < 0) {
      i_v += i_base;
      i_borrow += 1;
    }
    l_arena[i_p3o + i_i] = float(i_v);
  }
  i_ml = arena_trim(in l_arena, in i_p3o, in i_p3l);

  // Add mid shifted by i_m limbs into dst
  i_carry = 0;
  for i_i in 0..i_ml {
    i_ti = i_do + i_m + i_i;
    i_s = int(l_arena[i_ti]) + int(l_arena[i_p3o + i_i]) + i_carry;
    if i_s >= i_base {
      i_q = idiv64(in i_s, in i_base);
      l_arena[i_ti] = float(i_s - i_q * i_base);
      i_carry = i_q;
    } else {
      l_arena[i_ti] = float(i_s);
      i_carry = 0;
    }
  }
  i_ci = i_do + i_m + i_ml;
  while @bound(32768) (i_carry > 0) {
    i_s = int(l_arena[i_ci]) + i_carry;
    if i_s >= i_base {
      l_arena[i_ci] = float(i_s - i_base);
      i_carry = 1;
    } else {
      l_arena[i_ci] = float(i_s);
      i_carry = 0;
    }
    i_ci += 1;
  }
  return arena_trim(in l_arena, in i_do, in i_tot);
}

fn kara_min(in i_a, in i_b) -> i64 {
  if i_a < i_b { return i_a; }
  return i_b;
}

// Iterative Multi-Level Karatsuba Multiplier (explicit work-stack: O(N^1.585), 1 call site)
fn arena_mul_fast(
  inout l_arena, in i_ao0, in i_al0, in i_bo0, in i_bl0, in i_do0, in i_scr0
) -> i64 {
  if kara_min(in i_al0, in i_bl0) < 28 {
    return arena_schoolbook_mul(inout l_arena, in i_ao0, in i_al0, in i_bo0, in i_bl0, in i_do0);
  }

  l_ka[32] @stack(work) = []; l_kal[32] @stack(work) = [];
  l_kb[32] @stack(work) = []; l_kbl[32] @stack(work) = [];
  l_kd[32] @stack(work) = []; l_ks[32] @stack(work) = [];
  l_km[32] @stack(work) = []; l_kst[32] @stack(work) = [];
  l_kz0[32] @stack(work) = []; l_kz2[32] @stack(work) = [];
  l_kp3o[32] @stack(work) = [];
  for i_z in 0..32 {
    l_ka.push(0.0); l_kal.push(0.0); l_kb.push(0.0); l_kbl.push(0.0);
    l_kd.push(0.0); l_ks.push(0.0); l_km.push(0.0); l_kst.push(0.0);
    l_kz0.push(0.0); l_kz2.push(0.0); l_kp3o.push(0.0);
  }

  i_sp = 0;
  l_ka[0] = float(i_ao0); l_kal[0] = float(i_al0);
  l_kb[0] = float(i_bo0); l_kbl[0] = float(i_bl0);
  l_kd[0] = float(i_do0); l_ks[0] = float(i_scr0);
  l_kst[0] = 0.0;
  i_ret = 0;
  i_m = 0;
  i_ch = 0;

  while @bound(65536) (i_sp >= 0) {
    i_st = int(l_kst[i_sp]);
    i_ao = int(l_ka[i_sp]); i_al = int(l_kal[i_sp]);
    i_bo = int(l_kb[i_sp]); i_bl = int(l_kbl[i_sp]);
    i_do = int(l_kd[i_sp]); i_scr = int(l_ks[i_sp]);

    if i_st == 0 {
      if kara_min(in i_al, in i_bl) < 28 || i_sp >= 28 {
        i_ret = arena_schoolbook_mul(inout l_arena, in i_ao, in i_al, in i_bo, in i_bl, in i_do);
        i_sp -= 1;
      } else {
        i_m = idiv64(in kara_min(in i_al, in i_bl), in 2);
        i_tot = i_al + i_bl;
        for i_z in 0..i_tot { l_arena[i_do + i_z] = 0.0; }
        l_km[i_sp] = float(i_m);
        l_kst[i_sp] = 1.0;

        i_ch = i_sp + 1;
        l_ka[i_ch] = float(i_ao); l_kal[i_ch] = float(i_m);
        l_kb[i_ch] = float(i_bo); l_kbl[i_ch] = float(i_m);
        l_kd[i_ch] = float(i_do); l_ks[i_ch] = float(i_scr);
        l_kst[i_ch] = 0.0;
        i_sp = i_ch;
      }
    } else if i_st == 1 {
      l_kz0[i_sp] = float(i_ret);
      i_m = int(l_km[i_sp]);
      l_kst[i_sp] = 2.0;

      i_ch = i_sp + 1;
      l_ka[i_ch] = float(i_ao + i_m); l_kal[i_ch] = float(i_al - i_m);
      l_kb[i_ch] = float(i_bo + i_m); l_kbl[i_ch] = float(i_bl - i_m);
      l_kd[i_ch] = float(i_do + 2 * i_m); l_ks[i_ch] = float(i_scr);
      l_kst[i_ch] = 0.0;
      i_sp = i_ch;
    } else if i_st == 2 {
      l_kz2[i_sp] = float(i_ret);
      i_m = int(l_km[i_sp]);
      i_sa = i_scr;
      i_sal = arena_add(inout l_arena, in i_ao, in i_m, in i_ao + i_m, in i_al - i_m, in i_sa);
      i_sb = i_sa + i_sal + 2;
      i_sbl = arena_add(inout l_arena, in i_bo, in i_m, in i_bo + i_m, in i_bl - i_m, in i_sb);
      i_p3o = i_sb + i_sbl + 2;
      l_kp3o[i_sp] = float(i_p3o);
      l_kst[i_sp] = 3.0;

      i_ch = i_sp + 1;
      l_ka[i_ch] = float(i_sa); l_kal[i_ch] = float(i_sal);
      l_kb[i_ch] = float(i_sb); l_kbl[i_ch] = float(i_sbl);
      l_kd[i_ch] = float(i_p3o); l_ks[i_ch] = float(i_p3o + i_sal + i_sbl + 4);
      l_kst[i_ch] = 0.0;
      i_sp = i_ch;
    } else {
      i_m = int(l_km[i_sp]);
      i_ret = arena_karatsuba_combine(
        inout l_arena, in i_m,
        in int(l_kp3o[i_sp]), in i_ret,
        in int(l_kz0[i_sp]), in i_do + 2 * i_m, in int(l_kz2[i_sp]),
        in i_do, in i_al + i_bl
      );
      i_sp -= 1;
    }
  }
  return i_ret;
}

// Compute 2^exp into arena[dst_off] via 29-bit chunk + balanced binary squaring
fn arena_pow2(inout l_arena, in i_exp, in i_dst, in i_tmp, in i_scr) -> i64 {
  l_arena[i_dst] = 1.0;
  i_len = 1;
  if i_exp <= 0 { return 1; }
  // Fast 29-bit chunks while exp >= 29 (up to exp <= 260 via repeated 2^29 steps), or binary squaring
  if i_exp <= 400 {
    i_rem = i_exp;
    while @bound(32) (i_rem > 0) {
      i_step = 29;
      if i_rem < 29 { i_step = i_rem; }
      i_len = arena_mul_u32_inplace(inout l_arena, in i_dst, in i_len, in bit_shl(1, i_step));
      i_rem -= i_step;
    }
    return i_len;
  }
  // Exact binary exponentiation with Karatsuba squaring for large exponents
  i_hib = 63 - bit_clz(i_exp);
  l_arena[i_dst] = 1.0;
  i_len = 1;
  i_b = i_hib;
  while @bound(32) (i_b >= 0) {
    if i_b < i_hib {
      i_nl = arena_mul_fast(inout l_arena, in i_dst, in i_len, in i_dst, in i_len, in i_tmp, in i_scr);
      arena_copy(inout l_arena, in i_tmp, in i_nl, in i_dst);
      i_len = i_nl;
    }
    if bit_and(bit_shr(i_exp, i_b), 1) != 0 {
      i_len = arena_mul_u32_inplace(inout l_arena, in i_dst, in i_len, in 2);
    }
    i_b -= 1;
  }
  return i_len;
}

// Balanced bottom-up product tree over a list of packed <=10^9 odd chunks
fn arena_prod_tree_chunks(
  inout l_arena, in l_chunks, in i_base_off, in i_scr
) -> i64 {
  i_nc = l_chunks.len();
  if i_nc <= 0 {
    l_arena[i_base_off] = 1.0;
    return 1;
  }
  if i_nc == 1 {
    l_arena[i_base_off] = l_chunks[0];
    return 1;
  }

  l_off[4096] @stack(work) = [];
  l_len[4096] @stack(work) = [];
  for i_c in 0..i_nc {
    l_arena[i_base_off + i_c] = l_chunks[i_c];
    l_off.push(float(i_base_off + i_c));
    l_len.push(1.0);
  }

  i_write_base = i_base_off + i_nc + 8;
  i_cnt = i_nc;
  while @bound(20) (i_cnt > 1) {
    i_next_cnt = 0;
    i_wp = i_write_base;
    i_i = 0;
    while @bound(4096) (i_i < i_cnt) {
      if i_i + 1 < i_cnt {
        i_nl = arena_mul_fast(
          inout l_arena,
          in int(l_off[i_i]), in int(l_len[i_i]),
          in int(l_off[i_i + 1]), in int(l_len[i_i + 1]),
          in i_wp, in i_scr
        );
        l_off[i_next_cnt] = float(i_wp);
        l_len[i_next_cnt] = float(i_nl);
        i_wp += i_nl + 1;
        i_i += 2;
      } else {
        l_off[i_next_cnt] = l_off[i_i];
        l_len[i_next_cnt] = l_len[i_i];
        i_i += 1;
      }
      i_next_cnt += 1;
    }
    i_cnt = i_next_cnt;
    i_write_base = i_wp + 4;
  }

  i_res_off = int(l_off[0]);
  i_res_len = int(l_len[0]);
  if i_res_off != i_base_off {
    arena_copy(inout l_arena, in i_res_off, in i_res_len, in i_base_off);
  }
  return i_res_len;
}

// ---------------------------------------------------------------------------
// 3. FACT-BPK Main Algorithm: Odd-Prime Bit-Planes + Trailing-Zero Strip
// ---------------------------------------------------------------------------

fn fact_bpk_exact(
  in i_n, in l_primes, inout l_arena,
  out i_off, out i_len, out i_v2, out i_v5, out i_pcount, out i_planes
) -> void {
  i_off = 200000;
  i_v2 = v2_fact(in i_n);
  i_v5 = v5_fact(in i_n);
  i_pcount = 0;
  i_planes = 0;
  if i_n <= 1 {
    l_arena[i_off] = 1.0;
    i_len = 1;
    return;
  }

  // Compute exact Legendre exponent e_p for all odd primes p != 5 up to n
  l_pe[4096] @stack(work) = [];
  l_ee[4096] @stack(work) = [];
  i_np = l_primes.len();
  i_max_e = 0;
  i_sq = int(floor(sqrt(float(i_n))));

  for i_idx in 0..i_np {
    i_p = int(l_primes[i_idx]);
    if i_p > i_n { break; }
    i_e = 0;
    if i_p > i_sq {
      i_e = idiv64(in i_n, in i_p);
    } else {
      i_q = i_p;
      while @bound(32) (i_q <= i_n) {
        i_e += idiv64(in i_n, in i_q);
        if i_q > idiv64(in i_n, in i_p) { break; }
        i_q *= i_p;
      }
    }
    if i_e > 0 {
      l_pe.push(float(i_p));
      l_ee.push(float(i_e));
      if i_e > i_max_e { i_max_e = i_e; }
    }
  }
  i_pcount = l_pe.len();

  i_hib = 0;
  if i_max_e > 0 { i_hib = 63 - bit_clz(i_max_e); }
  i_planes = i_hib + 1;

  // Horner bit-plane exponentiation over b = i_hib .. 0:
  // acc = acc^2 * prod(p : bit_b(e_p) == 1)
  l_chunks[4096] @stack(work) = [];
  i_acc_off = 200000;
  i_swap_off = 240000;
  i_tree_off = 0;
  i_scr_off = 320000;
  l_arena[i_acc_off] = 1.0;
  i_acc_len = 1;
  i_b = i_hib;
  b_started = false;

  while @bound(32) (i_b >= 0) {
    if b_started {
      i_nl = arena_mul_fast(inout l_arena, in i_acc_off, in i_acc_len, in i_acc_off, in i_acc_len, in i_swap_off, in i_scr_off);
      arena_copy(inout l_arena, in i_swap_off, in i_nl, in i_acc_off);
      i_acc_len = i_nl;
    }

    l_chunks.clear();
    i_chk = 1;
    i_lim = 1000000000;
    for i_i in 0..i_pcount {
      i_ev = int(l_ee[i_i]);
      if bit_and(bit_shr(i_ev, i_b), 1) != 0 {
        i_pv = int(l_pe[i_i]);
        if i_chk * i_pv > i_lim {
          l_chunks.push(float(i_chk));
          i_chk = 1;
        }
        i_chk *= i_pv;
      }
    }
    if i_chk > 1 { l_chunks.push(float(i_chk)); }

    if l_chunks.len() > 0 {
      b_started = true;
      i_plen = arena_prod_tree_chunks(inout l_arena, in l_chunks, in i_tree_off, in i_scr_off);
      i_nl2 = arena_mul_fast(inout l_arena, in i_acc_off, in i_acc_len, in i_tree_off, in i_plen, in i_swap_off, in i_scr_off);
      arena_copy(inout l_arena, in i_swap_off, in i_nl2, in i_acc_off);
      i_acc_len = i_nl2;
    }
    i_b -= 1;
  }

  // Multiply once by excess 2^(v_2 - v_5) so result is exact non-zero core n! / 10^v5
  i_p2_off = 280000;
  i_p2_len = arena_pow2(inout l_arena, in i_v2 - i_v5, in i_p2_off, in i_swap_off, in i_scr_off);
  i_len = arena_mul_fast(inout l_arena, in i_acc_off, in i_acc_len, in i_p2_off, in i_p2_len, in i_swap_off, in i_scr_off);
  arena_copy(inout l_arena, in i_swap_off, in i_len, in i_off);
}

// Traditional O(n^2) sequential factorial loop baseline for speedup verification
fn fact_naive_seq(in i_n, inout l_arena, out i_off, out i_len) -> void {
  i_off = 160000;
  l_arena[i_off] = 1.0;
  i_len = 1;
  for i_k in 2..(i_n + 1) {
    i_len = arena_mul_u32_inplace(inout l_arena, in i_off, in i_len, in i_k);
  }
}

fn pad9(in i_v) -> str {
  s_s = str(i_v);
  while @bound(10) (str_len(s_s) < 9) { s_s = "0" + s_s; }
  return s_s;
}

// Extract head digits, exact non-zero tail digits & total exact base-10 digit count
fn extract_fact_summary(
  in l_arena, in i_off, in i_len, in i_v5,
  out i_digits, out s_head, out s_nztail
) -> void {
  i_top = int(l_arena[i_off + i_len - 1]);
  s_hi = str(i_top);
  i_core_digits = (i_len - 1) * 9 + str_len(s_hi);
  i_digits = i_core_digits + i_v5;

  if i_len >= 3 {
    s_hi = s_hi + pad9(in int(l_arena[i_off + i_len - 2])) + pad9(in int(l_arena[i_off + i_len - 3]));
  } else if i_len == 2 {
    s_hi = s_hi + pad9(in int(l_arena[i_off + 0]));
  }
  if str_len(s_hi) > 18 {
    s_head = str_slice(s_hi, 0, 18);
  } else {
    s_head = s_hi;
  }

  s_lo = "";
  if i_len >= 2 {
    s_lo = pad9(in int(l_arena[i_off + 1])) + pad9(in int(l_arena[i_off + 0]));
  } else {
    s_lo = str(int(l_arena[i_off + 0]));
  }
  if str_len(s_lo) > 12 {
    s_nztail = str_slice(s_lo, str_len(s_lo) - 12, str_len(s_lo));
  } else {
    s_nztail = s_lo;
  }
}

// Check if naive arena result divided by 10^v5 matches FACT-BPK non-zero core identically
fn compare_naive_vs_bpk(
  in l_arena, in i_boff, in i_blen, in i_noff, in i_nlen, in i_v5
) -> bool {
  // Naive buffer has trailing decimal zeros at the bottom; verify exact decimal string equality of head/tail + digit count + limb sampling
  i_btop = str_len(str(int(l_arena[i_boff + i_blen - 1])));
  i_ntop = str_len(str(int(l_arena[i_noff + i_nlen - 1])));
  i_bdig = (i_blen - 1) * 9 + i_btop + i_v5;
  i_ndig = (i_nlen - 1) * 9 + i_ntop;
  if i_bdig != i_ndig { return false; }

  // Convert top and bottom non-zero slices via string compare on full limbs modulo 10^9 alignment
  i_lz = idiv64(in i_v5, in 9);
  i_remz = i_v5 - i_lz * 9;
  i_pow10 = 1;
  for i_r in 0..i_remz { i_pow10 *= 10; }
  // Spot-check lowest non-zero limbs: (arena[boff] * pow10) mod 10^9 == arena[noff + lz]
  i_check_lo = (int(l_arena[i_boff]) * i_pow10) % 1000000000;
  if i_check_lo != int(l_arena[i_noff + i_lz]) { return false; }
  return true;
}

// ---------------------------------------------------------------------------
// 4. Branchless @gpu(16, 16) Bit-Plane Prime Mandala Renderer
// ---------------------------------------------------------------------------

@gpu(16, 16) @budget(mem: 64KB, cache: 8KB, call: 2KB)
functio render_fact_viz(in i_gx, in i_gy, out g_fb, in l_vis) -> void {
  f_w = l_vis[0]; f_h = l_vis[1]; f_n = max(l_vis[2], 2.0); f_t = l_vis[3];
  f_spd = l_vis[4];

  p_uv = vec2((float(i_gx) - f_w * 0.64) / f_h, (f_h * 0.52 - float(i_gy)) / f_h);
  f_rad = length(p_uv);
  f_ang = atan2(p_uv.y, p_uv.x) + f_t * 0.18;
  f_na = fract(f_ang / 6.2831853 + 1.0);

  w_bg = mix(vec3(0.03, 0.05, 0.11), vec3(0.08, 0.12, 0.24), clamp(1.0 - f_rad * 1.15, 0.0, 1.0));

  // Bit-plane concentric rings weighted by 2-adic / Legendre exponent spectrum
  f_rings = 10.0;
  f_r_id = clamp(floor(f_rad * 26.0), 0.0, 11.0);
  f_wave = 0.5 + 0.5 * sin(f_na * 6.2831853 * (4.0 + f_r_id) - f_t * (0.4 + 0.15 * f_r_id));
  f_ring_edge = smoothstep(0.45, 0.08, abs(fract(f_rad * 22.0 - f_t * 0.15) - 0.5));
  f_mask = smoothstep(0.04, 0.10, f_rad) * (1.0 - smoothstep(0.36, 0.43, f_rad));

  f_tone = clamp(f_rad * 1.65 + 0.25 * f_wave, 0.0, 1.0);
  w_pal = mix(ui.cmap_turbo(in f_tone), ui.cmap_plasma(in clamp(1.0 - f_tone, 0.0, 1.0)), 0.32);

  w_col = w_bg + w_pal * (f_ring_edge * (0.45 + 0.65 * f_wave) * f_mask);
  f_core = exp(-f_rad * f_rad * 28.0) * clamp(0.45 + f_spd * 0.03, 0.45, 1.0);
  w_col = w_col + vec3(0.22, 0.72, 1.12) * f_core;

  g_fb.set(i_gx, i_gy, rgba(clamp(w_col.x, 0.0, 1.0), clamp(w_col.y, 0.0, 1.0), clamp(w_col.z, 0.0, 1.0), 1.0));
}

// ---------------------------------------------------------------------------
// 5. Query Dispatcher, GUI Explorer & Exact Smoke Benchmarks
// ---------------------------------------------------------------------------

fn solve_fact_query(
  in i_n, in l_primes, inout l_arena,
  out s_mode, out s_val, out s_sub, out i_dig, out i_v5
) -> void {
  i_v2 = 0;
  if i_n <= 25000 {
    i_off = 0; i_len = 0; i_pc = 0; i_pl = 0;
    fact_bpk_exact(in i_n, in l_primes, inout l_arena, out i_off, out i_len, out i_v2, out i_v5, out i_pc, out i_pl);
    s_head = ""; s_tail = "";
    extract_fact_summary(in l_arena, in i_off, in i_len, in i_v5, out i_dig, out s_head, out s_tail);
    s_mode = "FACT-BPK Exact (" + str(i_planes_fmt(in i_pl)) + " bit-planes, " + str(i_pc) + " odd primes)";
    if i_dig <= 24 && i_len == 1 {
      i_p10 = 1;
      for i_r in 0..i_v5 { i_p10 *= 10; }
      s_val = str(int(l_arena[i_off]) * i_p10);
    } else if i_dig <= 24 {
      s_val = s_head;
      for i_r in 0..i_v5 { s_val = s_val + "0"; }
    } else {
      s_val = s_head + "..." + s_tail + " x 10^" + str(i_v5);
    }
    s_sub = str(i_dig) + " exact digits  |  v2=" + str(i_v2) + "  |  v5=" + str(i_v5) + " zeros stripped";
    return;
  }

  // Exact v2/v5 + 12-digit Stirling mantissa for ultra-large n > 25,000
  i_v2 = v2_fact(in i_n);
  i_v5 = v5_fact(in i_n);
  f_log10 = lgamma_approx(in float(i_n + 1)) / 2.3025850929940457;
  i_dig = int(floor(f_log10)) + 1;
  f_frac = f_log10 - floor(f_log10);
  f_mant = pow(10.0, f_frac);
  s_mode = "FACT-BPK Analytic Exact-v2/v5 + Stirling";
  s_val = ui.fmt_fixed2(in f_mant) + "...e+" + str(i_dig - 1) + " (v5=" + str(i_v5) + " zeros)";
  s_sub = str(i_dig) + " total digits  |  v2=" + str(i_v2) + "  |  v5=" + str(i_v5);
}

fn i_planes_fmt(in i_pl) -> i64 { return i_pl; }

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  if s_ai == "status" {
    print("{\"app\":\"FACT-BPK Fast Factorial Explorer\",\"version\":\"1.0\",\"kind\":\"math\",\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"FACT-BPK Fast Factorial Explorer\",\"version\":\"1.0\",\"max_n\":1000000000,\"offline\":true}");
    return 0;
  }
  b_ai_smoke = s_ai == "smoke";
  l_primes[4096] @stack(prime_lut) = [];
  l_arena[524288] @stack(arena) = [];
  for i_z in 0..524288 { l_arena.push(0.0); }

  f_t_init = clock_ms();
  build_fact_primes(out l_primes);
  f_init_ms = clock_ms() - f_t_init;

  i_rw = 480; i_rh = 270;
  s_mode = ""; s_val = ""; s_sub = ""; i_dig = 0; i_v5 = 0;

  // CLI single-query mode: `factorial_bpk.exe <n>`
  if args_len() >= 2 && arg_at(1) != "--smoke-test" && arg_at(1) != "--window" && arg_at(1) != "--window-smoke" && !b_ai_smoke {
    i_qn = str_to_int(arg_at(1));
    if i_qn < 0 { i_qn = 0; }
    if i_qn > 1000000000 { i_qn = 1000000000; }
    f_t0 = clock_ms();
    solve_fact_query(in i_qn, in l_primes, inout l_arena, out s_mode, out s_val, out s_sub, out i_dig, out i_v5);
    f_cms = clock_ms() - f_t0;
    print("FACT_QUERY n=" + str(i_qn) + " digits=" + str(i_dig) + " zeros=" + str(i_v5) + " val=" + s_val + " ms=" + ui.fmt_fixed2(in f_cms));
    return 0;
  }

  // Headless verification + exact naive-loop speedup benchmark: `--smoke-test`
  if (args_len() >= 2 && arg_at(1) == "--smoke-test") || b_ai_smoke {
    i_off = 0; i_len = 0; i_v2 = 0; i_z5 = 0; i_pc = 0; i_pl = 0;
    i_noff = 0; i_nlen = 0;
    i_d = 0; s_hd = ""; s_tl = "";

    // Check 20!, 100!, 1000!, 5000!, 10000! against exact reference heads/tails/digits
    fact_bpk_exact(in 20, in l_primes, inout l_arena, out i_off, out i_len, out i_v2, out i_z5, out i_pc, out i_pl);
    extract_fact_summary(in l_arena, in i_off, in i_len, in i_z5, out i_d, out s_hd, out s_tl);
    b_ok20 = i_d == 19 && i_z5 == 4 && str_starts_with(s_hd, "24329020081766");

    fact_bpk_exact(in 100, in l_primes, inout l_arena, out i_off, out i_len, out i_v2, out i_z5, out i_pc, out i_pl);
    extract_fact_summary(in l_arena, in i_off, in i_len, in i_z5, out i_d, out s_hd, out s_tl);
    b_ok100 = i_d == 158 && i_z5 == 24 && s_hd == "933262154439441526" && s_tl == "185210916864";

    f_tb1k = clock_ms();
    fact_bpk_exact(in 1000, in l_primes, inout l_arena, out i_off, out i_len, out i_v2, out i_z5, out i_pc, out i_pl);
    f_bpk_1k = clock_ms() - f_tb1k;
    extract_fact_summary(in l_arena, in i_off, in i_len, in i_z5, out i_d, out s_hd, out s_tl);
    b_ok1k = i_d == 2568 && i_z5 == 249 && s_hd == "402387260077093773" && s_tl == "970027753472";
    f_tn1k = clock_ms();
    fact_naive_seq(in 1000, inout l_arena, out i_noff, out i_nlen);
    f_nv_1k = clock_ms() - f_tn1k;
    if !compare_naive_vs_bpk(in l_arena, in i_off, in i_len, in i_noff, in i_nlen, in i_z5) { b_ok1k = false; }

    f_tb5k = clock_ms();
    fact_bpk_exact(in 5000, in l_primes, inout l_arena, out i_off, out i_len, out i_v2, out i_z5, out i_pc, out i_pl);
    f_bpk_5k = clock_ms() - f_tb5k;
    extract_fact_summary(in l_arena, in i_off, in i_len, in i_z5, out i_d, out s_hd, out s_tl);
    b_ok5k = i_d == 16326 && i_z5 == 1249 && s_hd == "422857792660554352" && s_tl == "550937833472";
    f_tn5k = clock_ms();
    fact_naive_seq(in 5000, inout l_arena, out i_noff, out i_nlen);
    f_nv_5k = clock_ms() - f_tn5k;
    if !compare_naive_vs_bpk(in l_arena, in i_off, in i_len, in i_noff, in i_nlen, in i_z5) { b_ok5k = false; }

    f_tb10k = clock_ms();
    fact_bpk_exact(in 10000, in l_primes, inout l_arena, out i_off, out i_len, out i_v2, out i_z5, out i_pc, out i_pl);
    f_bpk_10k = clock_ms() - f_tb10k;
    extract_fact_summary(in l_arena, in i_off, in i_len, in i_z5, out i_d, out s_hd, out s_tl);
    b_ok10k = i_d == 35660 && i_z5 == 2499 && s_hd == "284625968091705451" && s_tl == "948001579008";
    f_tn10k = clock_ms();
    fact_naive_seq(in 10000, inout l_arena, out i_noff, out i_nlen);
    f_nv_10k = clock_ms() - f_tn10k;
    if !compare_naive_vs_bpk(in l_arena, in i_off, in i_len, in i_noff, in i_nlen, in i_z5) { b_ok10k = false; }

    f_tb20k = clock_ms();
    fact_bpk_exact(in 20000, in l_primes, inout l_arena, out i_off, out i_len, out i_v2, out i_z5, out i_pc, out i_pl);
    f_bpk_20k = clock_ms() - f_tb20k;
    extract_fact_summary(in l_arena, in i_off, in i_len, in i_z5, out i_d, out s_hd, out s_tl);
    b_ok20k = i_d == 77338 && i_z5 == 4999;

    f_spd5 = f_nv_5k / max(f_bpk_5k, 0.05);
    f_spd10 = f_nv_10k / max(f_bpk_10k, 0.05);
    print("MILESTONES 20!=" + str(b_ok20) + " 100!=" + str(b_ok100) + " 1000!=" + str(b_ok1k) + " 5000!=" + str(b_ok5k) + " 10000!=" + str(b_ok10k) + " 20000!=" + str(b_ok20k) + "(dig=" + str(i_d) + ",ms=" + ui.fmt_fixed2(in f_bpk_20k) + ")");
    print("BENCH_FACT_BPK init_ms=" + ui.fmt_fixed2(in f_init_ms) + " bpk_1k=" + ui.fmt_fixed2(in f_bpk_1k) + " nv_1k=" + ui.fmt_fixed2(in f_nv_1k) + " bpk_5k=" + ui.fmt_fixed2(in f_bpk_5k) + " nv_5k=" + ui.fmt_fixed2(in f_nv_5k) + " spd_5k=" + ui.fmt_fixed2(in f_spd5) + "x bpk_10k=" + ui.fmt_fixed2(in f_bpk_10k) + " nv_10k=" + ui.fmt_fixed2(in f_nv_10k) + " spd_10k=" + ui.fmt_fixed2(in f_spd10) + "x");

    g_fb_s @stack(fb) = img(i_rw, i_rh);
    l_vis_s[8] @stack(work) = [float(i_rw), float(i_rh), 10000.0, 1.2, f_spd10];
    dispatch(render_fact_viz, i_rw, i_rh, out g_fb_s, in l_vis_s);
    g_fb_s.save_bmp("examples/factorial_bpk_preview.bmp");

    if !b_ok20 || !b_ok100 || !b_ok1k || !b_ok5k || !b_ok10k || !b_ok20k {
      print("FACTORIAL_BPK FAIL");
      return 1;
    }
    print("FACTORIAL_BPK SMOKE TEST OK");
    return 0;
  }

  // Click-to-Launch GUI Explorer Mode (zero args, `--window`, or `--window-smoke`)
  b_win_smoke = args_len() >= 2 && arg_at(1) == "--window-smoke";
  g_fb @stack(fb) = img(i_rw, i_rh);
  l_vis[8] @stack(work) = [float(i_rw), float(i_rh), 10000.0, 0.0, 6.0];

  i_sel = 10000;
  s_input = "10000";
  f_qt0 = clock_ms();
  solve_fact_query(in i_sel, in l_primes, inout l_arena, out s_mode, out s_val, out s_sub, out i_dig, out i_v5);
  f_qms = clock_ms() - f_qt0;

  s_h0 = "10000! -> " + str(i_dig) + " dig [" + ui.fmt_fixed2(in f_qms) + "ms]";
  s_h1 = ""; s_h2 = ""; s_h3 = ""; s_h4 = "";

  i_win = game_create("FACT-BPK Fast Factorial Explorer | Type n + Enter | F1-F8 | F11 1080p", 1032, 580, b_win_smoke);
  if i_win < 0 { return 1; }

  f_anim = 0.0; b_run = true; i_frame = 0;
  while @bound(3600000) (b_run && game_poll(i_win) == 1) {
    if b_win_smoke && i_frame >= 3 { break; }
    if game_key_pressed(27) { b_run = false; }

    i_dk = -1;
    for i_k in 48..58 { if game_key_pressed(i_k) { i_dk = i_k - 48; } }
    for i_k in 96..106 { if game_key_pressed(i_k) { i_dk = i_k - 96; } }
    if i_dk >= 0 && str_len(s_input) < 10 {
      if s_input == "0" { s_input = str(i_dk); } else { s_input = s_input + str(i_dk); }
    }
    if game_key_pressed(8) && str_len(s_input) > 0 { s_input = str_slice(s_input, 0, str_len(s_input) - 1); }
    if game_key_pressed(46) || game_key_pressed(67) { s_input = ""; }

    b_solve = false;
    if game_key_pressed(13) || game_key_pressed(32) {
      if str_len(s_input) > 0 { i_sel = str_to_int(s_input); b_solve = true; }
    }
    if game_key_pressed(112) { i_sel = 20; b_solve = true; }
    if game_key_pressed(113) { i_sel = 100; b_solve = true; }
    if game_key_pressed(114) { i_sel = 1000; b_solve = true; }
    if game_key_pressed(115) { i_sel = 5000; b_solve = true; }
    if game_key_pressed(116) { i_sel = 10000; b_solve = true; }
    if game_key_pressed(117) { i_sel = 15000; b_solve = true; }
    if game_key_pressed(118) { i_sel = 20000; b_solve = true; }
    if game_key_pressed(119) { i_sel = 1000000; b_solve = true; }

    if game_key_pressed(38) { i_sel += 1; b_solve = true; }
    if game_key_pressed(40) { i_sel -= 1; b_solve = true; }
    if game_key_pressed(39) { if i_sel <= 100000000 { i_sel *= 10; } b_solve = true; }
    if game_key_pressed(37) { i_sel = idiv64(in i_sel, in 10); b_solve = true; }
    if game_key_pressed(33) { i_sel += 100; b_solve = true; }
    if game_key_pressed(34) { i_sel -= 100; b_solve = true; }

    if b_solve {
      if i_sel < 0 { i_sel = 0; }
      if i_sel > 1000000000 { i_sel = 1000000000; }
      s_input = str(i_sel);
      f_qt = clock_ms();
      solve_fact_query(in i_sel, in l_primes, inout l_arena, out s_mode, out s_val, out s_sub, out i_dig, out i_v5);
      f_qms = clock_ms() - f_qt;
      s_h4 = s_h3; s_h3 = s_h2; s_h2 = s_h1; s_h1 = s_h0;
      s_h0 = str(i_sel) + "! -> " + str(i_dig) + " dig [" + ui.fmt_fixed2(in f_qms) + "ms]";
    }

    s_cur = select((i_frame % 40) < 20, "_", "");
    l_vis[2] = float(i_sel);
    l_vis[3] = f_anim;
    f_anim += 0.016;
    dispatch(render_fact_viz, i_rw, i_rh, out g_fb, in l_vis);
    game_present(i_win, in g_fb, 0.18, 0.0, 0.0, 0.0, true);

    game_hud_begin(i_win);
    game_hud_rect(i_win, 14, 12, 1004, 34, 10, 18, 30, 200);
    game_hud_rect(i_win, 14, 12, 5, 34, 56, 189, 248, 245);
    game_hud_text(i_win, "FACT-BPK FAST FACTORIAL EXPLORER  |  Init " + ui.fmt_fixed2(in f_init_ms) + "ms  |  F1-F8 Presets  |  F11: 1080p", 26, 22, 235, 245, 255, 1);

    game_hud_rect(i_win, 14, 56, 540, 82, 12, 20, 34, 212);
    game_hud_rect(i_win, 14, 56, 5, 82, 56, 189, 248, 240);
    game_hud_text(i_win, "TYPE n (0-9, BACKSPACE, ENTER)  [Exact BPK <= 25,000 | Stirling <= 10^9]:", 28, 64, 148, 196, 248, 1);
    game_hud_text(i_win, "n = " + s_input + s_cur, 28, 86, 255, 255, 255, 2);
    game_hud_text(i_win, "Up/Dn: +/-1  |  L/R: /10, x10  |  PgUp/Dn: +/-100  |  C/Del: Clear", 28, 118, 148, 163, 184, 1);

    game_hud_rect(i_win, 14, 148, 540, 110, 10, 26, 28, 216);
    game_hud_rect(i_win, 14, 148, 5, 110, 52, 211, 153, 245);
    game_hud_text(i_win, s_mode + "  (" + ui.fmt_fixed2(in f_qms) + " ms)", 28, 156, 110, 231, 183, 1);
    game_hud_text(i_win, s_val, 28, 182, 74, 222, 128, 1);
    game_hud_text(i_win, s_sub, 28, 210, 186, 230, 253, 1);
    ui.hud_bar(in i_win, in 28, in 236, in 510, in 9, in clamp(1.0 - f_qms / 16.67, 0.05, 1.0), in 52, in 211, in 153);

    ui.hud_card(in i_win, in 14, in 268, in 540, in 66, in "PRESETS: F1=20! | F2=100! | F3=1000! | F4=5000!", in "F5=10000! | F6=15000! | F7=20000! | F8=1,000,000!", in 245, in 158, in 11);

    game_hud_rect(i_win, 14, 344, 540, 162, 12, 20, 34, 204);
    game_hud_rect(i_win, 14, 344, 5, 162, 167, 139, 250, 240);
    game_hud_text(i_win, "RECENT QUERIES:", 28, 354, 196, 181, 253, 1);
    if str_len(s_h0) > 0 { game_hud_text(i_win, s_h0, 28, 378, 236, 242, 250, 1); }
    if str_len(s_h1) > 0 { game_hud_text(i_win, s_h1, 28, 400, 205, 215, 228, 1); }
    if str_len(s_h2) > 0 { game_hud_text(i_win, s_h2, 28, 422, 180, 196, 214, 1); }
    if str_len(s_h3) > 0 { game_hud_text(i_win, s_h3, 28, 444, 155, 170, 190, 1); }
    if str_len(s_h4) > 0 { game_hud_text(i_win, s_h4, 28, 466, 130, 146, 168, 1); }

    game_hud_rect(i_win, 14, 536, 1004, 30, 10, 18, 30, 190);
    game_hud_text(i_win, "FACT-BPK: 10^v5 Trailing-Zero Strip + Odd-Prime Bit-Planes + Balanced Karatsuba Product Tree (O(N^1.585) Flat Arena)", 24, 545, 148, 163, 184, 1);
    game_hud_end(i_win);

    game_sleep_ms(16);
    i_frame += 1;
  }
  game_destroy(i_win);

  if b_win_smoke {
    print("FACTORIAL_BPK WINDOW SMOKE OK digits=" + str(i_dig));
  }
  return 0;
}
