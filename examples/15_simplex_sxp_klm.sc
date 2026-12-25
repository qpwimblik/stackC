// SXP-KLM: Fast 2-Adic Division-Free + Legendre-Kummer Prime-Power + Stirling-Centered
// O(1)-Inverse Algorithm for d-Dimensional Triangular (Simplex) Numbers T_d(n) = C(n+d-1, d)
// Covers all integer dimensions d >= 2 (2D Triangle, 3D Tetrahedron, 4D Pentatope, ..., N-D).

@app(name: "SXP-KLM N-D Simplex Explorer", version: "1.0", kind: "math", ai_actions: "status,smoke");
@sandbox(offline, strict_files);
@mem(16MB);
@cache(64KB);
@call(64KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack fb(4MB);
@stack sxp_lut(4MB, cache: 32KB);
@stack work(4MB, cache: 32KB);

include "std/appkit" as ui;

@components {
  ui: +[cmap_turbo, cmap_plasma, hud_card, hud_bar, fmt_fixed2];
}

// ---------------------------------------------------------------------------
// 1. Exact 64-Bit Split Modular Arithmetic & Machine-Precision Log-Gamma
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
  f_ser = (f_z - 0.5) * log(f_z) - f_z + 0.91893853320467274
        + f_inv * (0.08333333333333333 - f_i2 * (0.002777777777777778 - f_i2 * (0.0007936507936507937 - f_i2 * 0.0005952380952380952)));
  return f_ser - f_shift;
}

// Overflow-free (a * b) mod 2^62 using 31-bit split (fits safely inside signed i64)
fn mul_mod62(in i_a0, in i_b0) -> i64 {
  i_m31 = 2147483647;
  i_m62 = bit_shl(1, 62) - 1;
  i_a = bit_and(i_a0, i_m62);
  i_b = bit_and(i_b0, i_m62);
  i_alo = bit_and(i_a, i_m31);
  i_ahi = bit_shr(i_a, 31);
  i_blo = bit_and(i_b, i_m31);
  i_bhi = bit_shr(i_b, 31);
  i_p0 = i_alo * i_blo;
  i_mid = bit_and(bit_and(i_alo * i_bhi, i_m31) + bit_and(i_ahi * i_blo, i_m31), i_m31);
  return bit_and(i_p0 + bit_shl(i_mid, 31), i_m62);
}

// Quadratic Newton iteration for odd a^-1 mod 2^62 (exact in 6 iterations: 2^1 -> 2^64)
fn inv_odd62(in i_a) -> i64 {
  i_m62 = bit_shl(1, 62) - 1;
  i_x = 1;
  for i_it in 0..6 {
    i_ax = mul_mod62(in i_a, in i_x);
    i_t = bit_and(2 - i_ax, i_m62);
    i_x = mul_mod62(in i_x, in i_t);
  }
  return i_x;
}

// ---------------------------------------------------------------------------
// 2. Precompute Exact 2-Adic Inverse Factorial Tables (k<=64) & Primes (<=25000)
// ---------------------------------------------------------------------------

fn build_sxp_tables(
  out l_inv_lo, out l_inv_hi, out l_v2, out l_primes
) -> void {
  l_inv_lo.clear(); l_inv_hi.clear(); l_v2.clear(); l_primes.clear();
  i_m31 = 2147483647;
  i_of = 1;
  i_vf = 0;

  // k = 0
  l_inv_lo.push(1.0); l_inv_hi.push(0.0); l_v2.push(0.0);
  for i_k in 1..65 {
    i_tz = bit_ctz(i_k);
    i_vf += i_tz;
    i_of = mul_mod62(in i_of, in bit_shr(i_k, i_tz));
    i_inv = inv_odd62(in i_of);
    l_inv_lo.push(float(bit_and(i_inv, i_m31)));
    l_inv_hi.push(float(bit_shr(i_inv, 31)));
    l_v2.push(float(i_vf));
  }

  // Sieve primes up to 25,000 in bit-packed sieve scratch
  l_sv[25008] @stack(sxp_lut) = [];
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
  for i_p in 2..25001 {
    if l_sv[i_p] > 0.5 { l_primes.push(float(i_p)); }
  }
}

// ---------------------------------------------------------------------------
// 3. Tier 1: Division-Free 2-Adic Exact O(min(d, n-1)) Engine (T_d(n) < 2^62)
// ---------------------------------------------------------------------------

fn simplex_ln_bound(in i_d, in i_n) -> f64 {
  i_N = i_n + i_d - 1;
  i_k = i_d;
  if i_n - 1 < i_k { i_k = i_n - 1; }
  if i_k <= 0 { return 0.0; }
  if i_k == 1 { return log(max(float(i_N), 1.0)); }
  return lgamma_approx(in float(i_N + 1))
       - lgamma_approx(in float(i_k + 1))
       - lgamma_approx(in float(i_N - i_k + 1));
}

fn simplex_2adic_u64(
  in i_d, in i_n,
  in l_inv_lo, in l_inv_hi, in l_v2
) -> i64 {
  if i_n <= 1 || i_d <= 0 { return 1; }
  i_N = i_n + i_d - 1;
  i_k = i_d;
  if i_n - 1 < i_k { i_k = i_n - 1; }
  if i_k == 1 { return i_N; }
  if i_k > 64 { return -1; }

  i_on = 1;
  i_vn = 0;
  for i_j in 0..i_k {
    i_val = i_N - i_j;
    i_tz = bit_ctz(i_val);
    i_vn += i_tz;
    i_on = mul_mod62(in i_on, in bit_shr(i_val, i_tz));
  }
  i_inv = int(l_inv_lo[i_k]) + bit_shl(int(l_inv_hi[i_k]), 31);
  i_odd_res = mul_mod62(in i_on, in i_inv);
  i_sh = i_vn - int(l_v2[i_k]);
  return bit_shl(i_odd_res, i_sh);
}

// Traditional divide-each-step baseline for verified speedup comparison
fn simplex_naive_div_u64(in i_d, in i_n) -> i64 {
  if i_n <= 1 || i_d <= 0 { return 1; }
  i_N = i_n + i_d - 1;
  i_k = i_d;
  if i_n - 1 < i_k { i_k = i_n - 1; }
  i_res = 1;
  for i_j in 1..(i_k + 1) {
    i_res = idiv64(in i_res * (i_N - i_k + i_j), in i_j);
  }
  return i_res;
}

// ---------------------------------------------------------------------------
// 4. Tier 2: Arbitrary-Precision Legendre-Kummer Prime-Power Engine (SXP-KLM)
// ---------------------------------------------------------------------------

fn big_mul_u32(inout l_big, in i_mult) -> void {
  if i_mult <= 1 { return; }
  i_base = 1000000000;
  i_carry = 0;
  i_len = l_big.len();
  for i_i in 0..i_len {
    i_cur = int(l_big[i_i]) * i_mult + i_carry;
    i_q = idiv64(in i_cur, in i_base);
    l_big[i_i] = float(i_cur - i_q * i_base);
    i_carry = i_q;
  }
  while @bound(4) (i_carry > 0) {
    i_q = idiv64(in i_carry, in i_base);
    l_big.push(float(i_carry - i_q * i_base));
    i_carry = i_q;
  }
}

fn pad9(in i_v) -> str {
  s_s = str(i_v);
  while @bound(10) (str_len(s_s) < 9) { s_s = "0" + s_s; }
  return s_s;
}

fn big_to_str(in l_big) -> str {
  i_len = l_big.len();
  if i_len <= 0 { return "0"; }
  i_top = i_len - 1;
  s_out = str(int(l_big[i_top]));
  i_i = i_top - 1;
  while @bound(1000) (i_i >= 0) {
    s_out = s_out + pad9(in int(l_big[i_i]));
    i_i -= 1;
  }
  return s_out;
}

fn simplex_klm_bigint(
  in i_d, in i_n, in l_primes, out l_big, out i_pfactors
) -> str {
  l_big.clear();
  l_big.push(1.0);
  i_pfactors = 0;
  if i_n <= 1 || i_d <= 0 { return "1"; }

  i_N = i_n + i_d - 1;
  i_k = i_d;
  if i_n - 1 < i_k { i_k = i_n - 1; }
  if i_k == 1 { return str(i_N); }
  i_nk = i_N - i_k;

  i_np = l_primes.len();
  i_chunk = 1;
  i_lim_chunk = 1000000000;

  for i_idx in 0..i_np {
    i_p = int(l_primes[i_idx]);
    if i_p > i_N { break; }

    i_e = 0;
    if i_p > i_nk && i_p > i_k {
      // Kummer fast path: prime p > max(k, N-k) has exponent 1 iff floor(N/p) > floor(k/p)+floor((N-k)/p)
      i_e = idiv64(in i_N, in i_p) - idiv64(in i_k, in i_p) - idiv64(in i_nk, in i_p);
    } else {
      i_q = i_p;
      while @bound(32) (i_q <= i_N) {
        i_e += idiv64(in i_N, in i_q) - idiv64(in i_k, in i_q) - idiv64(in i_nk, in i_q);
        if i_q > idiv64(in i_N, in i_p) { break; }
        i_q *= i_p;
      }
    }

    if i_e > 0 {
      i_pfactors += 1;
      for i_r in 0..i_e {
        if i_chunk * i_p > i_lim_chunk {
          big_mul_u32(inout l_big, in i_chunk);
          i_chunk = 1;
        }
        i_chunk *= i_p;
      }
    }
  }
  if i_chunk > 1 { big_mul_u32(inout l_big, in i_chunk); }
  return big_to_str(in l_big);
}

// ---------------------------------------------------------------------------
// 5. Tier 3: One-Shot Centered-Stirling Inverse T_d^-1(M) & d-D Coordinates
// ---------------------------------------------------------------------------

fn simplex_inv_oneshot(
  in i_d, in i_M,
  in l_inv_lo, in l_inv_hi, in l_v2,
  out i_rem_out, out i_steps_out
) -> i64 {
  i_rem_out = 0;
  i_steps_out = 0;
  if i_M <= 1 { return 1; }
  if i_d <= 1 { return i_M; }

  f_df = float(i_d);
  f_u = exp((lgamma_approx(in f_df + 1.0) + log(float(i_M))) / f_df);
  i_n0 = int(floor(f_u - 0.5 * (f_df - 1.0) + (f_df * f_df - 1.0) / (24.0 * max(f_u, 1.0)) + 1e-9));
  if i_n0 < 1 { i_n0 = 1; }

  for i_up in 0..16 {
    f_lb = simplex_ln_bound(in i_d, in i_n0 + 1);
    if f_lb > 42.9 { break; }
    i_t = simplex_2adic_u64(in i_d, in i_n0 + 1, in l_inv_lo, in l_inv_hi, in l_v2);
    if i_t < 0 || i_t > i_M { break; }
    i_n0 += 1;
    i_steps_out += 1;
  }
  while @bound(16) (i_n0 > 1) {
    f_lb2 = simplex_ln_bound(in i_d, in i_n0);
    if f_lb2 <= 42.9 {
      i_tc = simplex_2adic_u64(in i_d, in i_n0, in l_inv_lo, in l_inv_hi, in l_v2);
      if i_tc >= 0 && i_tc <= i_M { break; }
    }
    i_n0 -= 1;
    i_steps_out += 1;
  }
  i_tbase = simplex_2adic_u64(in i_d, in i_n0, in l_inv_lo, in l_inv_hi, in l_v2);
  i_rem_out = i_M - i_tbase;
  return i_n0;
}

// Binary-search inverse baseline for head-to-head comparison
fn simplex_inv_bsearch(
  in i_d, in i_M,
  in l_inv_lo, in l_inv_hi, in l_v2
) -> i64 {
  if i_M <= 1 { return 1; }
  i_lo = 1;
  i_hi = i_M;
  if i_hi > 2000000000 { i_hi = 2000000000; }
  while @bound(64) (i_lo < i_hi) {
    i_mid = i_lo + idiv64(in i_hi - i_lo + 1, in 2);
    f_lb = simplex_ln_bound(in i_d, in i_mid);
    i_val = -1;
    if f_lb <= 42.8 {
      i_val = simplex_2adic_u64(in i_d, in i_mid, in l_inv_lo, in l_inv_hi, in l_v2);
    }
    if i_val >= 0 && i_val <= i_M { i_lo = i_mid; } else { i_hi = i_mid - 1; }
  }
  return i_lo;
}

// Extract exact d-D poly-numeral simplex coordinates (c_1, c_2, ..., c_d) for index M >= 1
fn simplex_unrank_coords(
  in i_d, in i_M,
  in l_inv_lo, in l_inv_hi, in l_v2
) -> str {
  if i_d <= 1 { return "(" + str(i_M) + ")"; }
  i_cur = i_M - 1;
  i_dim = i_d;
  s_coords = "";
  while @bound(16) (i_dim >= 2) {
    i_rem = 0; i_st = 0;
    i_n = simplex_inv_oneshot(in i_dim, in i_cur + 1, in l_inv_lo, in l_inv_hi, in l_v2, out i_rem, out i_st);
    // Count how many steps below T_dim(n): rank_dim = i_n, remainder in lower (dim-1) simplex
    i_tprev = 0;
    if i_n > 1 {
      i_tprev = simplex_2adic_u64(in i_dim, in i_n - 1, in l_inv_lo, in l_inv_hi, in l_v2);
    }
    i_cur = i_cur - i_tprev;
    if str_len(s_coords) > 0 { s_coords = s_coords + ", "; }
    s_coords = s_coords + str(i_n);
    i_dim -= 1;
  }
  return "(" + s_coords + ", " + str(i_cur + 1) + ")";
}

// ---------------------------------------------------------------------------
// 6. Branchless @gpu(16, 16) N-D Rotating Simplex Lattice Mandala Renderer
// ---------------------------------------------------------------------------

@gpu(16, 16) @budget(mem: 64KB, cache: 8KB, call: 2KB)
functio render_simplex_viz(in i_gx, in i_gy, out g_fb, in l_vis) -> void {
  f_w = l_vis[0]; f_h = l_vis[1]; f_d = clamp(l_vis[2], 2.0, 24.0); f_t = l_vis[3];
  f_speed = l_vis[4];

  // Center visual focus slightly right so HUD cards stay ultra readable
  p_uv = vec2((float(i_gx) - f_w * 0.64) / f_h, (f_h * 0.52 - float(i_gy)) / f_h);
  f_rad = length(p_uv);
  f_ang = atan2(p_uv.y, p_uv.x);

  // Dark cosmic slate gradient
  w_bg = mix(vec3(0.03, 0.05, 0.11), vec3(0.08, 0.12, 0.22), clamp(1.0 - f_rad * 1.15, 0.0, 1.0));

  // Projected N-D Simplex K_{d+1} symmetry ring: d+1 outer vertices + glowing chords + pascal rings
  f_k = clamp(floor(f_d + 0.5) + 1.0, 3.0, 14.0);
  f_r_outer = 0.34;
  f_sector = 6.2831853 / f_k;
  f_a_rot = f_ang - f_t * 0.32;
  f_sec_id = floor(f_a_rot / f_sector + 0.5);
  f_da = f_a_rot - f_sec_id * f_sector;

  // Triangle/simplex concentric shells scaling gracefully with dimension d
  f_poly_r = f_r_outer * cos(f_sector * 0.5) / max(cos(f_da), 0.2);
  f_shell = fract((f_rad / max(f_poly_r, 0.01)) * 5.0 - f_t * 0.25);
  f_edge = smoothstep(0.08, 0.0, abs(f_rad - f_poly_r))
         + smoothstep(0.06, 0.0, abs(f_shell - 0.5)) * step(f_rad, f_poly_r) * 0.55;

  // Radial simplex diagonal axes
  f_ray = smoothstep(0.018, 0.002, abs(f_da) * max(f_rad, 0.04)) * step(f_rad, f_poly_r + 0.04);

  // Vertex glow nodes at rotated K_{d+1} corners
  f_vx = cos(f_sec_id * f_sector + f_t * 0.32) * f_r_outer;
  f_vy = sin(f_sec_id * f_sector + f_t * 0.32) * f_r_outer;
  f_vdist = length(p_uv - vec2(f_vx, f_vy));
  f_node = smoothstep(0.042, 0.006, f_vdist);

  f_tone = clamp(f_rad * 1.45 + 0.15 * sin(f_d * 0.7 + f_t), 0.0, 1.0);
  w_pal = mix(ui.cmap_turbo(in f_tone), ui.cmap_plasma(in clamp(1.0 - f_tone, 0.0, 1.0)), 0.38);

  w_col = w_bg + w_pal * clamp(f_edge * 0.95 + f_ray * 0.65, 0.0, 1.35);
  w_col = w_col + vec3(0.45, 0.95, 1.25) * (f_node * 1.15);
  f_core = exp(-f_rad * f_rad * 26.0) * clamp(0.4 + f_speed * 0.02, 0.4, 1.0);
  w_col = w_col + vec3(0.18, 0.65, 1.05) * f_core;

  g_fb.set(i_gx, i_gy, rgba(clamp(w_col.x, 0.0, 1.0), clamp(w_col.y, 0.0, 1.0), clamp(w_col.z, 0.0, 1.0), 1.0));
}

// ---------------------------------------------------------------------------
// 7. Solver Dispatcher & Interactive Click-to-Launch GUI + Smoke Verification
// ---------------------------------------------------------------------------

fn solve_simplex_query(
  in b_inv_mode, in i_d, in i_n,
  in l_inv_lo, in l_inv_hi, in l_v2, in l_primes,
  inout l_big, out s_mode_out, out s_val_out, out s_sub_out, out i_digits_out
) -> void {
  if b_inv_mode {
    s_mode_out = "SXP-INV (O(1) Centered Stirling)";
    i_rem = 0; i_st = 0;
    i_idx = simplex_inv_oneshot(in i_d, in i_n, in l_inv_lo, in l_inv_hi, in l_v2, out i_rem, out i_st);
    s_coords = "";
    if i_d <= 8 && i_n <= 1000000000000 {
      s_coords = "  Coords: " + simplex_unrank_coords(in i_d, in i_n, in l_inv_lo, in l_inv_hi, in l_v2);
    }
    s_val_out = "n = " + str(i_idx) + " (rem +" + str(i_rem) + ")";
    s_sub_out = "Correction steps: " + str(i_st) + " (vs log2 bsearch)" + s_coords;
    i_digits_out = str_len(str(i_idx));
    return;
  }

  f_lb = simplex_ln_bound(in i_d, in i_n);
  if f_lb < 42.90 {
    i_ans = simplex_2adic_u64(in i_d, in i_n, in l_inv_lo, in l_inv_hi, in l_v2);
    if i_ans >= 0 {
      i_k = i_d;
      if i_n - 1 < i_k { i_k = i_n - 1; }
      s_mode_out = "SXP-2ADIC (0 divs, k=" + str(i_k) + " ops)";
      s_val_out = str(i_ans);
      s_sub_out = "Exact 64-bit | 0 divisions | O(min(d, n-1)) duality";
      i_digits_out = str_len(s_val_out);
      return;
    }
  }

  i_pf = 0;
  s_big = simplex_klm_bigint(in i_d, in i_n, in l_primes, out l_big, out i_pf);
  i_digits_out = str_len(s_big);
  s_mode_out = "SXP-KLM Prime-Power BigInt";
  if i_digits_out <= 32 {
    s_val_out = s_big;
  } else {
    s_val_out = str_slice(s_big, 0, 18) + "..." + str_slice(s_big, i_digits_out - 12, i_digits_out);
  }
  s_sub_out = str(i_digits_out) + " exact digits | " + str(i_pf) + " prime powers (0 BigInt divs)";
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  if s_ai == "status" {
    print("{\"app\":\"SXP-KLM N-D Simplex Explorer\",\"version\":\"1.0\",\"kind\":\"math\",\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"SXP-KLM N-D Simplex Explorer\",\"version\":\"1.0\",\"algo\":\"2-adic_sxp_klm\",\"offline\":true}");
    return 0;
  }
  b_ai_smoke = s_ai == "smoke";
  l_inv_lo[128] @stack(sxp_lut) = [];
  l_inv_hi[128] @stack(sxp_lut) = [];
  l_v2[128] @stack(sxp_lut) = [];
  l_primes[4096] @stack(sxp_lut) = [];
  l_big[512] @stack(work) = [];

  f_t_init = clock_ms();
  build_sxp_tables(out l_inv_lo, out l_inv_hi, out l_v2, out l_primes);
  f_init_ms = clock_ms() - f_t_init;

  // Declare loop/branch scalars in outer scope before any `if` block
  i_rw = 480; i_rh = 270;
  s_mode = ""; s_val = ""; s_sub = ""; i_dig = 0;

  // CLI mode: `simplex_sxp_klm.exe <d> <n>`
  if args_len() >= 3 && arg_at(1) != "--smoke-test" && arg_at(1) != "--window" && arg_at(1) != "--window-smoke" && !b_ai_smoke {
    i_qd = str_to_int(arg_at(1));
    i_qn = str_to_int(arg_at(2));
    if i_qd < 2 { i_qd = 2; }
    if i_qn < 1 { i_qn = 1; }
    if i_qd + i_qn > 25000 && i_qn > 64 { i_qd = 25000 - i_qn; }
    f_tc = clock_ms();
    solve_simplex_query(false, in i_qd, in i_qn, in l_inv_lo, in l_inv_hi, in l_v2, in l_primes, inout l_big, out s_mode, out s_val, out s_sub, out i_dig);
    f_cms = clock_ms() - f_tc;
    print("SXP_QUERY d=" + str(i_qd) + " n=" + str(i_qn) + " mode=" + s_mode + " digits=" + str(i_dig) + " val=" + s_val + " ms=" + ui.fmt_fixed2(in f_cms));
    return 0;
  }

  // Headless smoke test & head-to-head benchmark: `--smoke-test`
  if (args_len() >= 2 && arg_at(1) == "--smoke-test") || b_ai_smoke {
    i_t2 = simplex_2adic_u64(in 2, in 1000, in l_inv_lo, in l_inv_hi, in l_v2);
    i_t3 = simplex_2adic_u64(in 3, in 1000, in l_inv_lo, in l_inv_hi, in l_v2);
    i_t4 = simplex_2adic_u64(in 4, in 1000, in l_inv_lo, in l_inv_hi, in l_v2);
    i_t8 = simplex_2adic_u64(in 8, in 500, in l_inv_lo, in l_inv_hi, in l_v2);
    i_tdual = simplex_2adic_u64(in 100000, in 5, in l_inv_lo, in l_inv_hi, in l_v2);
    b_u64_ok = i_t2 == 500500 && i_t3 == 167167000 && i_t4 == 41917125250 && str(i_t8) == "102432860235795375" && str(i_tdual) == "4167083347916875001";
    print("2ADIC_CHECKS T2=" + str(i_t2) + " T3=" + str(i_t3) + " T4=" + str(i_t4) + " T8=" + str(i_t8) + " T100k_5=" + str(i_tdual) + " ok=" + str(b_u64_ok));

    i_pf50 = 0; i_pf200 = 0; i_pf1000 = 0;
    f_t50_0 = clock_ms();
    s_50 = simplex_klm_bigint(in 50, in 100, in l_primes, out l_big, out i_pf50);
    f_ms50 = clock_ms() - f_t50_0;
    s_200 = simplex_klm_bigint(in 200, in 200, in l_primes, out l_big, out i_pf200);
    f_t1k_0 = clock_ms();
    s_1000 = simplex_klm_bigint(in 1000, in 500, in l_primes, out l_big, out i_pf1000);
    f_ms1k = clock_ms() - f_t1k_0;

    b_big50 = str_len(s_50) == 41 && str_starts_with(s_50, "134191072731546215") && str_ends_with(s_50, "286210498760");
    b_big200 = str_len(s_200) == 119 && str_starts_with(s_200, "514762500677072164") && str_ends_with(s_200, "298753387060");
    b_big1k = str_len(s_1000) == 413 && str_starts_with(s_1000, "326701710149409732") && str_ends_with(s_1000, "500548107040");
    print("KLM_BIGINT T50=" + str(str_len(s_50)) + "dig(" + ui.fmt_fixed2(in f_ms50) + "ms) T200=" + str(str_len(s_200)) + "dig T1000=" + str(str_len(s_1000)) + "dig(" + ui.fmt_fixed2(in f_ms1k) + "ms) ok=" + str(b_big50 && b_big200 && b_big1k));

    // Benchmark SXP-2ADIC vs naive div loop over 200,000 calls at (d=12, n=25)
    f_b0 = clock_ms();
    i_acc_a = 0;
    for i_rep in 0..200000 { i_acc_a += simplex_2adic_u64(in 12, in 25 + (i_rep % 7), in l_inv_lo, in l_inv_hi, in l_v2); }
    f_sxp_5k = clock_ms() - f_b0;

    f_b1 = clock_ms();
    i_acc_b = 0;
    for i_rep in 0..200000 { i_acc_b += simplex_naive_div_u64(in 12, in 25 + (i_rep % 7)); }
    f_div_5k = clock_ms() - f_b1;

    // Benchmark SXP-INV (O(1)) vs binary search over 20,000 inverse queries & verify coords
    b_inv_ok = (i_acc_a == i_acc_b);
    i_max_steps = 0;
    f_iv0 = clock_ms();
    for i_rep in 0..20000 {
      i_dv = 2 + (i_rep % 15);
      i_nv = 20 + (i_rep % 30);
      i_mv = simplex_2adic_u64(in i_dv, in i_nv, in l_inv_lo, in l_inv_hi, in l_v2);
      i_rm = 0; i_st = 0;
      i_got = simplex_inv_oneshot(in i_dv, in i_mv, in l_inv_lo, in l_inv_hi, in l_v2, out i_rm, out i_st);
      if i_got != i_nv || i_rm != 0 { b_inv_ok = false; }
      if i_st > i_max_steps { i_max_steps = i_st; }
    }
    f_inv_ms = clock_ms() - f_iv0;

    f_iv1 = clock_ms();
    for i_rep in 0..20000 {
      i_dv = 2 + (i_rep % 15);
      i_nv = 20 + (i_rep % 30);
      i_mv = simplex_2adic_u64(in i_dv, in i_nv, in l_inv_lo, in l_inv_hi, in l_v2);
      i_bs = simplex_inv_bsearch(in i_dv, in i_mv, in l_inv_lo, in l_inv_hi, in l_v2);
      if i_bs != i_nv { b_inv_ok = false; }
    }
    f_bs_ms = clock_ms() - f_iv1;

    f_spd_fwd = f_div_5k / max(f_sxp_5k, 0.01);
    f_spd_inv = f_bs_ms / max(f_inv_ms, 0.01);
    s_c3 = simplex_unrank_coords(in 3, in 15, in l_inv_lo, in l_inv_hi, in l_v2);
    print("BENCHMARK init_ms=" + ui.fmt_fixed2(in f_init_ms) + " sxp200k_ms=" + ui.fmt_fixed2(in f_sxp_5k) + " div200k_ms=" + ui.fmt_fixed2(in f_div_5k) + " fwd_speedup=" + ui.fmt_fixed2(in f_spd_fwd) + "x inv20k_ms=" + ui.fmt_fixed2(in f_inv_ms) + " bsearch20k_ms=" + ui.fmt_fixed2(in f_bs_ms) + " inv_speedup=" + ui.fmt_fixed2(in f_spd_inv) + "x max_inv_steps=" + str(i_max_steps) + " tet15=" + s_c3);

    g_fb_s @stack(fb) = img(i_rw, i_rh);
    l_vis_s[8] @stack(work) = [float(i_rw), float(i_rh), 4.0, 1.25, f_spd_fwd];
    dispatch(render_simplex_viz, i_rw, i_rh, out g_fb_s, in l_vis_s);
    g_fb_s.save_bmp("examples/simplex_sxp_klm_preview.bmp");

    if !b_u64_ok || !b_big50 || !b_big200 || !b_big1k || !b_inv_ok || i_max_steps > 1 {
      print("SIMPLEX_SXP_KLM FAIL");
      return 1;
    }
    print("SIMPLEX_SXP_KLM SMOKE TEST OK");
    return 0;
  }

  // Click-to-Launch GUI Explorer Mode (no args, `--window`, or `--window-smoke`)
  b_win_smoke = args_len() >= 2 && arg_at(1) == "--window-smoke";
  g_fb @stack(fb) = img(i_rw, i_rh);
  l_vis[8] @stack(work) = [float(i_rw), float(i_rh), 4.0, 0.0, 12.0];

  b_inv_mode = false;
  i_active_field = 1; // 0 = d (dimension), 1 = n or M
  i_d = 4;
  i_n = 1000;
  s_d_in = "4";
  s_n_in = "1000";

  f_qt0 = clock_ms();
  solve_simplex_query(b_inv_mode, in i_d, in i_n, in l_inv_lo, in l_inv_hi, in l_v2, in l_primes, inout l_big, out s_mode, out s_val, out s_sub, out i_dig);
  f_qms = clock_ms() - f_qt0;

  s_h0 = "T_4(1000) = " + s_val + " [" + ui.fmt_fixed2(in f_qms) + "ms]";
  s_h1 = ""; s_h2 = ""; s_h3 = ""; s_h4 = "";

  i_win = game_create("SXP-KLM N-D Triangle & Simplex Explorer | Tab: Field | M: Inverse | F1-F8 | F11 1080p", 1032, 580, b_win_smoke);
  if i_win < 0 { return 1; }

  f_anim = 0.0;
  b_run = true;
  i_frame = 0;

  while @bound(3600000) (b_run && game_poll(i_win) == 1) {
    if b_win_smoke && i_frame >= 3 { break; }
    if game_key_pressed(27) { b_run = false; }

    // Tab (9): toggle focus between Dimension d and Rank n/M; M (77): toggle Forward vs Inverse mode
    if game_key_pressed(9) { i_active_field = 1 - i_active_field; }
    b_solve = false;
    if game_key_pressed(77) {
      b_inv_mode = !b_inv_mode;
      b_solve = true;
    }

    // Typing digits 0..9 (48..57) and Numpad 0..9 (96..105) into active box
    i_digit_hit = -1;
    for i_k in 48..58 { if game_key_pressed(i_k) { i_digit_hit = i_k - 48; } }
    for i_k in 96..106 { if game_key_pressed(i_k) { i_digit_hit = i_k - 96; } }
    if i_digit_hit >= 0 {
      if i_active_field == 0 && str_len(s_d_in) < 6 {
        if s_d_in == "0" { s_d_in = str(i_digit_hit); } else { s_d_in = s_d_in + str(i_digit_hit); }
      } else if i_active_field == 1 && str_len(s_n_in) < 18 {
        if s_n_in == "0" { s_n_in = str(i_digit_hit); } else { s_n_in = s_n_in + str(i_digit_hit); }
      }
    }

    // Backspace (8) / Delete (46) / C (67)
    if game_key_pressed(8) {
      if i_active_field == 0 && str_len(s_d_in) > 0 { s_d_in = str_slice(s_d_in, 0, str_len(s_d_in) - 1); }
      if i_active_field == 1 && str_len(s_n_in) > 0 { s_n_in = str_slice(s_n_in, 0, str_len(s_n_in) - 1); }
    }
    if game_key_pressed(46) || game_key_pressed(67) {
      if i_active_field == 0 { s_d_in = ""; } else { s_n_in = ""; }
    }

    // Enter (13) or Space (32) triggers calculation
    if game_key_pressed(13) || game_key_pressed(32) {
      if str_len(s_d_in) > 0 { i_d = str_to_int(s_d_in); }
      if str_len(s_n_in) > 0 { i_n = str_to_int(s_n_in); }
      b_solve = true;
    }

    // Quick Presets F1..F8 (112..119)
    if game_key_pressed(112) { i_d = 2; i_n = 1000000; b_inv_mode = false; b_solve = true; }
    if game_key_pressed(113) { i_d = 3; i_n = 10000; b_inv_mode = false; b_solve = true; }
    if game_key_pressed(114) { i_d = 4; i_n = 1000; b_inv_mode = false; b_solve = true; }
    if game_key_pressed(115) { i_d = 8; i_n = 500; b_inv_mode = false; b_solve = true; }
    if game_key_pressed(116) { i_d = 100000; i_n = 5; b_inv_mode = false; b_solve = true; }
    if game_key_pressed(117) { i_d = 50; i_n = 100; b_inv_mode = false; b_solve = true; }
    if game_key_pressed(118) { i_d = 200; i_n = 200; b_inv_mode = false; b_solve = true; }
    if game_key_pressed(119) { i_d = 1000; i_n = 500; b_inv_mode = false; b_solve = true; }

    // Up/Down step n/M +/-1, Left/Right step d +/-1
    if game_key_pressed(38) { i_n += 1; b_solve = true; }
    if game_key_pressed(40) { i_n -= 1; b_solve = true; }
    if game_key_pressed(39) { i_d += 1; b_solve = true; }
    if game_key_pressed(37) { i_d -= 1; b_solve = true; }

    if b_solve {
      if i_d < 2 { i_d = 2; }
      if i_n < 1 { i_n = 1; }
      if !b_inv_mode && i_d + i_n > 25000 && i_n > 64 { i_n = 25000 - i_d; }
      if b_inv_mode && i_n > 1000000000000000 { i_n = 1000000000000000; }
      s_d_in = str(i_d);
      s_n_in = str(i_n);

      f_qt = clock_ms();
      solve_simplex_query(b_inv_mode, in i_d, in i_n, in l_inv_lo, in l_inv_hi, in l_v2, in l_primes, inout l_big, out s_mode, out s_val, out s_sub, out i_dig);
      f_qms = clock_ms() - f_qt;

      s_h4 = s_h3; s_h3 = s_h2; s_h2 = s_h1; s_h1 = s_h0;
      s_prefix = select(b_inv_mode, "Inv_", "T_");
      s_h0 = s_prefix + str(i_d) + "(" + str(i_n) + ")=" + s_val + " [" + ui.fmt_fixed2(in f_qms) + "ms]";
    }

    s_cur_d = select(i_active_field == 0 && imod_viz(in i_frame) < 20, "_", "");
    s_cur_n = select(i_active_field == 1 && imod_viz(in i_frame) < 20, "_", "");
    s_lbl_n = select(b_inv_mode, "Target M:", "Index n:");

    l_vis[2] = float(i_d);
    l_vis[3] = f_anim;
    f_anim += 0.016;
    dispatch(render_simplex_viz, i_rw, i_rh, out g_fb, in l_vis);
    game_present(i_win, in g_fb, 0.18, 0.0, 0.0, 0.0, true);

    game_hud_begin(i_win);
    game_hud_rect(i_win, 14, 12, 1004, 34, 10, 18, 30, 200);
    game_hud_rect(i_win, 14, 12, 5, 34, 56, 189, 248, 245);
    game_hud_text(i_win, "SXP-KLM N-DIMENSIONAL TRIANGLE & SIMPLEX EXPLORER  |  Init " + ui.fmt_fixed2(in f_init_ms) + "ms  |  M: Inv  |  Tab: Field  |  F11: 1080p", 26, 22, 235, 245, 255, 1);

    // Input Card
    game_hud_rect(i_win, 14, 56, 520, 92, 12, 20, 34, 212);
    game_hud_rect(i_win, 14, 56, 5, 92, 56, 189, 248, 240);
    game_hud_text(i_win, "INPUT DIMENSION d >= 2 & " + select(b_inv_mode, "VALUE M", "INDEX n") + " (Tab Switches | Enter Computes):", 28, 64, 148, 196, 248, 1);
    game_hud_text(i_win, "d = " + s_d_in + s_cur_d, 28, 86, select(i_active_field == 0, 255, 180), 255, select(i_active_field == 0, 140, 210), 2);
    game_hud_text(i_win, s_lbl_n + " " + s_n_in + s_cur_n, 230, 86, select(i_active_field == 1, 255, 180), 255, select(i_active_field == 1, 140, 210), 2);
    game_hud_text(i_win, "Up/Dn: n+/-1  |  L/R: d+/-1  |  C/Del: Clear", 28, 124, 148, 163, 184, 1);

    // Output Card
    game_hud_rect(i_win, 14, 158, 520, 108, 10, 26, 28, 216);
    game_hud_rect(i_win, 14, 158, 5, 108, 52, 211, 153, 245);
    game_hud_text(i_win, s_mode + "  (" + ui.fmt_fixed2(in f_qms) + " ms)", 28, 166, 110, 231, 183, 1);
    game_hud_text(i_win, s_val, 28, 190, 74, 222, 128, 2);
    game_hud_text(i_win, s_sub, 28, 224, 186, 230, 253, 1);
    ui.hud_bar(in i_win, in 28, in 246, in 490, in 9, in clamp(1.0 - f_qms / 16.67, 0.06, 1.0), in 52, in 211, in 153);

    // Presets Card
    ui.hud_card(in i_win, in 14, in 276, in 520, in 68, in "PRESETS: F1=2D | F2=3D | F3=4D | F4=8D", in "F5=100,000D Duality | F6=50D(41dig) | F7=200D(119dig) | F8=1000D(413dig)", in 245, in 158, in 11);

    // Recent History Card
    game_hud_rect(i_win, 14, 354, 520, 154, 12, 20, 34, 204);
    game_hud_rect(i_win, 14, 354, 5, 154, 167, 139, 250, 240);
    game_hud_text(i_win, "RECENT EXACT QUERIES:", 28, 362, 196, 181, 253, 1);
    if str_len(s_h0) > 0 { game_hud_text(i_win, s_h0, 28, 386, 236, 242, 250, 1); }
    if str_len(s_h1) > 0 { game_hud_text(i_win, s_h1, 28, 408, 205, 215, 228, 1); }
    if str_len(s_h2) > 0 { game_hud_text(i_win, s_h2, 28, 430, 180, 196, 214, 1); }
    if str_len(s_h3) > 0 { game_hud_text(i_win, s_h3, 28, 452, 155, 170, 190, 1); }
    if str_len(s_h4) > 0 { game_hud_text(i_win, s_h4, 28, 474, 130, 146, 168, 1); }

    game_hud_rect(i_win, 14, 536, 1004, 30, 10, 18, 30, 190);
    game_hud_text(i_win, "T_d(n) = C(n+d-1, d): SXP-2ADIC O(min(d,n-1)) (0 divs) | SXP-KLM Prime-Power BigInt | SXP-INV O(1) Inverse", 24, 545, 148, 163, 184, 1);
    game_hud_end(i_win);

    game_sleep_ms(16);
    i_frame += 1;
  }
  game_destroy(i_win);

  if b_win_smoke {
    print("SIMPLEX_SXP_KLM WINDOW SMOKE OK val=" + s_val);
  }
  return 0;
}

fn imod_viz(in i_f) -> i64 {
  return i_f % 40;
}
