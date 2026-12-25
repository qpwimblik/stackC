// 23_lattice_weakness_lab.sc — Lattice Encryption Weakness Cryptanalysis & Verification Lab
// Executes and empirically verifies six formal mathematical weaknesses of lattice schemes:
//   1. Exact Gaussian Elimination (D=1) & Arora-Ge Degree-2 Linearization (binary noise e in {0,1})
//   2. Regev/Kyber Decryption-Failure Half-Space Leakage & Directional Key Recovery
//   3. Ring-LWE Root-Evaluation (ev_1) Homomorphism Collapse in Z_q[x]/(x^N - 1)
//   4. LLL (delta=3/4) + Kannan Embedding uSVP Full Secret Recovery
//   5. Dual-Lattice LLL Short Vector & Fourier IND-CPA Distinguisher
//   6. DDGR Linear Side-Channel Hint Dimension Collapse (Gaussian projection -> reduced Kannan)

@app(name: "Lattice Encryption Weakness Lab", version: "1.0", kind: "science", ai_actions: "status,smoke");
@sandbox(offline, strict_files);
@mem(32MB);
@cache(64KB);
@call(64KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack fb(4MB);
@stack work(16MB, cache: 32KB);
@stack lll_st(8MB, cache: 32KB);

include "std/appkit" as ui;

@components {
  ui: +[hud_card, hud_button, hud_bar, hud_badge, fmt_fixed2, cmap_viridis];
}

// ---------------------------------------------------------------------------
// 1. Exact Modular Arithmetic & Dense Linear Solver over F_q
// ---------------------------------------------------------------------------

fn mod_q(in i_x, in i_q) -> i64 {
  i_r = i_x % i_q;
  if i_r < 0 { i_r += i_q; }
  return i_r;
}

fn mod_sym(in i_x, in i_q) -> i64 {
  i_r = mod_q(in i_x, in i_q);
  if i_r * 2 > i_q { i_r -= i_q; }
  return i_r;
}

fn inv_mod_q(in i_a, in i_q) -> i64 {
  i_t = 0;
  i_nt = 1;
  i_r = i_q;
  i_nr = mod_q(in i_a, in i_q);
  i_qdiv = 0;
  i_sw = 0;
  while @bound(64) (i_nr != 0) {
    i_qdiv = int(floor(float(i_r) / float(i_nr)));
    i_sw = i_nt;
    i_nt = i_t - i_qdiv * i_nt;
    i_t = i_sw;
    i_sw = i_nr;
    i_nr = i_r - i_qdiv * i_nr;
    i_r = i_sw;
  }
  if i_r > 1 { return 0; }
  if i_t < 0 { i_t += i_q; }
  return i_t;
}

fn gauss_solve_mod_q(inout l_mat, in i_rows, in i_cols, in i_q, out l_sol) -> bool {
  // Solve A * x = b mod q where l_mat has stride (i_cols + 1)
  l_sol.clear();
  for i_k in 0..i_cols { l_sol.push(0.0); }
  i_stride = i_cols + 1;
  i_row = 0;
  i_col = 0;
  i_piv = 0;
  i_r2 = 0;
  i_c2 = 0;
  i_sw = 0;
  i_inv = 0;
  i_fac = 0;
  i_val = 0;
  for i_col in 0..i_cols {
    if i_row < i_rows {
      i_piv = -1;
      for i_r2 in i_row..i_rows {
        if mod_q(in int(l_mat[i_r2 * i_stride + i_col]), in i_q) != 0 {
          i_piv = i_r2;
          break;
        }
      }
      if i_piv >= 0 {
        if i_piv != i_row {
          for i_c2 in i_col..i_stride {
            i_sw = int(l_mat[i_row * i_stride + i_c2]);
            l_mat[i_row * i_stride + i_c2] = l_mat[i_piv * i_stride + i_c2];
            l_mat[i_piv * i_stride + i_c2] = float(i_sw);
          }
        }
        i_inv = inv_mod_q(in int(l_mat[i_row * i_stride + i_col]), in i_q);
        for i_c2 in i_col..i_stride {
          i_val = (mod_q(in int(l_mat[i_row * i_stride + i_c2]), in i_q) * i_inv) % i_q;
          l_mat[i_row * i_stride + i_c2] = float(i_val);
        }
        for i_r2 in 0..i_rows {
          if i_r2 != i_row {
            i_fac = mod_q(in int(l_mat[i_r2 * i_stride + i_col]), in i_q);
            if i_fac != 0 {
              for i_c2 in i_col..i_stride {
                i_val = mod_q(in (int(l_mat[i_r2 * i_stride + i_c2]) - i_fac * int(l_mat[i_row * i_stride + i_c2])), in i_q);
                l_mat[i_r2 * i_stride + i_c2] = float(i_val);
              }
            }
          }
        }
        i_row += 1;
      }
    }
  }
  if i_row < i_cols { return false; }
  for i_col in 0..i_cols {
    l_sol[i_col] = float(mod_q(in int(l_mat[i_col * i_stride + i_cols]), in i_q));
  }
  return true;
}

// ---------------------------------------------------------------------------
// 2. Genuine LLL Lattice Basis Reduction (delta = 3/4, GSO + Size-Reduce + Swap)
// ---------------------------------------------------------------------------

fn compute_gso(in l_b, in i_d, out l_mu, out l_bnorm) -> void {
  l_bstar[400] @stack(lll_st) = [];
  for i_k in 0..(i_d * i_d) { l_bstar.push(0.0); }
  l_mu.clear();
  for i_k in 0..(i_d * i_d) { l_mu.push(0.0); }
  l_bnorm.clear();
  for i_k in 0..i_d { l_bnorm.push(0.0); }

  i_i = 0;
  i_j = 0;
  i_c = 0;
  f_dot = 0.0;
  f_m = 0.0;
  for i_i in 0..i_d {
    for i_c in 0..i_d {
      l_bstar[i_i * i_d + i_c] = l_b[i_i * i_d + i_c];
    }
    for i_j in 0..i_i {
      f_dot = 0.0;
      for i_c in 0..i_d {
        f_dot += l_b[i_i * i_d + i_c] * l_bstar[i_j * i_d + i_c];
      }
      f_m = f_dot / max(l_bnorm[i_j], 1e-12);
      l_mu[i_i * i_d + i_j] = f_m;
      for i_c in 0..i_d {
        l_bstar[i_i * i_d + i_c] = l_bstar[i_i * i_d + i_c] - f_m * l_bstar[i_j * i_d + i_c];
      }
    }
    f_dot = 0.0;
    for i_c in 0..i_d {
      f_dot += l_bstar[i_i * i_d + i_c] * l_bstar[i_i * i_d + i_c];
    }
    l_bnorm[i_i] = f_dot;
  }
}

fn lll_reduce(inout l_b, in i_d, out l_bnorm, out i_swaps) -> void {
  l_mu[400] @stack(lll_st) = [];
  compute_gso(in l_b, in i_d, out l_mu, out l_bnorm);
  i_k = 1;
  i_j = 0;
  i_c = 0;
  f_q = 0.0;
  f_lhs = 0.0;
  f_rhs = 0.0;
  f_sw = 0.0;
  f_mk = 0.0;
  i_swaps = 0;

  while @bound(4096) (i_k < i_d) {
    // Size reduction for all j = k-1 down to 0
    for i_step in 0..i_k {
      i_j = i_k - 1 - i_step;
      f_mk = l_mu[i_k * i_d + i_j];
      if abs(f_mk) > 0.5 {
        f_q = floor(f_mk + 0.5);
        for i_c in 0..i_d {
          l_b[i_k * i_d + i_c] = l_b[i_k * i_d + i_c] - f_q * l_b[i_j * i_d + i_c];
        }
        compute_gso(in l_b, in i_d, out l_mu, out l_bnorm);
      }
    }

    // Lovasz condition check (delta = 0.75)
    f_mk = l_mu[i_k * i_d + (i_k - 1)];
    f_lhs = l_bnorm[i_k];
    f_rhs = (0.75 - f_mk * f_mk) * l_bnorm[i_k - 1];
    if f_lhs + 1e-9 < f_rhs {
      for i_c in 0..i_d {
        f_sw = l_b[i_k * i_d + i_c];
        l_b[i_k * i_d + i_c] = l_b[(i_k - 1) * i_d + i_c];
        l_b[(i_k - 1) * i_d + i_c] = f_sw;
      }
      compute_gso(in l_b, in i_d, out l_mu, out l_bnorm);
      i_swaps += 1;
      if i_k > 1 { i_k -= 1; }
    } else {
      i_k += 1;
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Six Live Cryptanalysis Proofs of Lattice Weaknesses
// ---------------------------------------------------------------------------

// Weakness 1: Zero-Noise Gaussian Collapse (D=1) & Arora-Ge Degree-2 Binary-Noise Linearization
fn attack_arora_ge(out i_d1_hits, out i_d2_hits) -> bool {
  i_q = 3329;
  i_d1_hits = 0;
  i_d2_hits = 0;

  // Part 1A: Zero-noise LWE (n=12, m=16) collapses completely via Gaussian elimination
  i_n1 = 12;
  i_m1 = 16;
  l_s1[16] @stack(work) = [117.0, 2904.0, 41.0, 1588.0, 2219.0, 777.0, 3102.0, 519.0, 1804.0, 991.0, 2600.0, 13.0];
  l_mat1[256] @stack(work) = [];
  l_sol1[16] @stack(work) = [];
  i_r = 0;
  i_c = 0;
  i_a = 0;
  i_b = 0;
  i_seed = 31415926;
  for i_r in 0..i_m1 {
    i_b = 0;
    for i_c in 0..i_n1 {
      i_seed = mod_q(in (i_seed * 48271), in 2147483647);
      i_a = i_seed % i_q;
      l_mat1.push(float(i_a));
      i_b = (i_b + i_a * int(l_s1[i_c])) % i_q;
    }
    l_mat1.push(float(i_b));
  }
  b_ok1 = gauss_solve_mod_q(inout l_mat1, in i_m1, in i_n1, in i_q, out l_sol1);
  if b_ok1 {
    for i_c in 0..i_n1 {
      if int(l_sol1[i_c]) == int(l_s1[i_c]) { i_d1_hits += 1; }
    }
  }

  // Part 1B: Arora-Ge Degree-2 Linearization with binary noise e_i in {0, 1}
  // n = 4 secret coordinates -> 4 linear + 4 square + 6 cross = 14 monomials, m = 40 noisy samples
  i_n2 = 4;
  i_cols2 = 14;
  i_m2 = 40;
  l_s2[4] @stack(work) = [317.0, 1409.0, 2851.0, 912.0];
  l_mat2[640] @stack(work) = [];
  l_a2[4] @stack(work) = [0.0, 0.0, 0.0, 0.0];
  l_sol2[16] @stack(work) = [];
  i_e = 0;
  i_lin = 0;
  i_j = 0;
  i_k = 0;
  i_lin_fac = 0;
  for i_r in 0..i_m2 {
    i_b = 0;
    for i_c in 0..i_n2 {
      i_seed = mod_q(in (i_seed * 48271), in 2147483647);
      i_a = i_seed % i_q;
      l_a2[i_c] = float(i_a);
      i_b = (i_b + i_a * int(l_s2[i_c])) % i_q;
    }
    i_e = (i_r * 7 + 1) % 2; // Every sample has nonzero-pattern binary noise e in {0, 1}
    i_b = (i_b + i_e) % i_q;

    // Linearized annihilator: r^2 - (2b - 1)r + b(b - 1) = 0 mod q
    i_lin_fac = mod_q(in (1 - 2 * i_b), in i_q);
    // 4 linear terms: s_0..s_3
    for i_c in 0..i_n2 {
      l_mat2.push(float((i_lin_fac * int(l_a2[i_c])) % i_q));
    }
    // 4 square terms: s_0^2..s_3^2
    for i_c in 0..i_n2 {
      i_ac = int(l_a2[i_c]);
      l_mat2.push(float((i_ac * i_ac) % i_q));
    }
    // 6 cross terms: s_j * s_k for 0 <= j < k < 4
    for i_j in 0..i_n2 {
      for i_k in (i_j + 1)..i_n2 {
        i_coef = (2 * int(l_a2[i_j]) * int(l_a2[i_k])) % i_q;
        l_mat2.push(float(i_coef));
      }
    }
    // RHS: -b(b - 1) mod q
    l_mat2.push(float(mod_q(in (-(i_b * (i_b - 1))), in i_q)));
  }

  b_ok2 = gauss_solve_mod_q(inout l_mat2, in i_m2, in i_cols2, in i_q, out l_sol2);
  if b_ok2 {
    for i_c in 0..i_n2 {
      if int(l_sol2[i_c]) == int(l_s2[i_c]) { i_d2_hits += 1; }
    }
  }
  return (i_d1_hits == i_n1) && (i_d2_hits == i_n2);
}

// Weakness 2: Decryption-Failure Half-Space Oracle Directional Key Recovery
fn attack_decryption_failure_oracle(out f_cos, out i_sign_hits, out i_fails) -> bool {
  i_n = 16;
  i_tau = 26; // Boosted Regev threshold (tau = q/4 scaled for compact discrete challenge vectors)
  l_s[16] @stack(work) = [2.0, -2.0, 2.0, -1.0, 1.0, -2.0, 2.0, -2.0, 1.0, 2.0, -1.0, -2.0, 2.0, -1.0, 2.0, -2.0];
  l_est[16] @stack(work) = [];
  for i_j in 0..i_n { l_est.push(0.0); }

  l_w[16] @stack(work) = [];
  for i_j in 0..i_n { l_w.push(0.0); }
  i_fails = 0;
  i_q = 0;
  i_dot = 0;
  i_e2 = 0;
  i_eta = 0;
  i_sgn = 0;
  i_seed = 1234567;
  i_val = 0;

  while @bound(8000) (i_q < 4000 && i_fails < 160) {
    i_seed = mod_q(in (i_seed * 1103515245 + 12345), in 2147483647);
    i_dot = 0;
    for i_j in 0..i_n {
      i_seed = mod_q(in (i_seed * 1103515245 + 12345), in 2147483647);
      // Sparse high-norm probe noise vector w_j in {-3, -2, 0, 2, 3}
      i_val = (bit_shr(i_seed, 16) % 7) - 3;
      l_w[i_j] = float(i_val);
      i_dot += int(l_s[i_j]) * i_val;
    }
    i_e2 = ((i_q * 5 + 3) % 7) - 3;
    i_eta = i_dot + i_e2;
    if int(abs(i_eta)) >= i_tau {
      i_fails += 1;
      i_sgn = select(i_eta > 0, 1, -1);
      for i_j in 0..i_n {
        l_est[i_j] = l_est[i_j] + float(i_sgn) * l_w[i_j];
      }
    }
    i_q += 1;
  }

  f_num = 0.0;
  f_ns = 0.0;
  f_ne = 0.0;
  i_sign_hits = 0;
  for i_j in 0..i_n {
    f_sj = l_s[i_j];
    f_ej = l_est[i_j];
    f_num += f_sj * f_ej;
    f_ns += f_sj * f_sj;
    f_ne += f_ej * f_ej;
    if (f_sj > 0.0 && f_ej > 0.0) || (f_sj < 0.0 && f_ej < 0.0) {
      i_sign_hits += 1;
    }
  }
  f_cos = f_num / max(sqrt(f_ns * f_ne), 1e-9);
  return (i_fails >= 160) && (f_cos >= 0.85) && (i_sign_hits >= 14);
}

// Weakness 3: Ring-LWE ev_1 Root-Evaluation Homomorphism Collapse
fn attack_rlwe_homomorphism(out i_s1_true, out i_s1_rec, out i_inband_hits, out f_dist_score) -> bool {
  i_q = 3329;
  i_n = 16;
  // Secret polynomial s(x) in Z_q[x]/(x^16 - 1)
  l_s[16] @stack(work) = [412.0, 1903.0, 88.0, 2714.0, 619.0, 1502.0, 3199.0, 725.0, 121.0, 2408.0, 991.0, 300.0, 1744.0, 2111.0, 504.0, 1882.0];
  i_s1_true = 0;
  for i_j in 0..i_n { i_s1_true = (i_s1_true + int(l_s[i_j])) % i_q; }

  i_samples = 48;
  l_a1[64] @stack(work) = [];
  l_b1[64] @stack(work) = [];
  i_seed = 9876543;
  i_t = 0;
  i_j = 0;
  i_k = 0;
  i_cidx = 0;
  i_sum_a = 0;
  i_sum_b = 0;
  l_ai[16] @stack(work) = [];
  for i_j in 0..i_n { l_ai.push(0.0); }

  for i_t in 0..i_samples {
    i_sum_a = 0;
    for i_j in 0..i_n {
      i_seed = mod_q(in (i_seed * 48271), in 2147483647);
      i_av = i_seed % i_q;
      l_ai[i_j] = float(i_av);
      i_sum_a = (i_sum_a + i_av) % i_q;
    }
    i_sum_b = 0;
    // Convolution a(x)*s(x) mod (x^16 - 1, q) + small error e(x) in {-2..2}^16
    for i_j in 0..i_n {
      i_conv = 0;
      for i_k in 0..i_n {
        i_cidx = (i_j - i_k + i_n) % i_n;
        i_conv = (i_conv + int(l_ai[i_cidx]) * int(l_s[i_k])) % i_q;
      }
      i_ej = ((i_t * 17 + i_j * 31 + 3) % 5) - 2;
      i_sum_b = mod_q(in (i_sum_b + i_conv + i_ej), in i_q);
    }
    l_a1.push(float(i_sum_a));
    l_b1.push(float(i_sum_b));
  }

  // Exhaustively sweep candidate s(1) in 0..q-1 checking small residual |b(1) - a(1)*g| <= 32
  i_s1_rec = -1;
  i_inband_hits = 0;
  i_g = 0;
  i_hits = 0;
  i_res = 0;
  for i_g in 0..i_q {
    i_hits = 0;
    for i_t in 0..i_samples {
      i_res = mod_sym(in (int(l_b1[i_t]) - int(l_a1[i_t]) * i_g), in i_q);
      if int(abs(i_res)) <= 32 { i_hits += 1; }
    }
    if i_hits > i_inband_hits {
      i_inband_hits = i_hits;
      i_s1_rec = i_g;
    }
  }
  f_dist_score = float(i_inband_hits) / float(i_samples);
  return (i_s1_rec == i_s1_true) && (i_inband_hits == i_samples);
}

// Helper: Kannan LLL attack on arbitrary (n=4, m=6, q=257) LWE matrix A and vector b
fn solve_kannan_n4_m6(in l_a_mat, in l_b_vec, in l_s_true, in i_q, out f_hermite_ratio, out i_swaps, out i_hits) -> bool {
  i_n = 4;
  i_m = 6;
  i_d = 11; // m + n + 1 = 11
  l_lat[200] @stack(lll_st) = [];
  for i_k in 0..(i_d * i_d) { l_lat.push(0.0); }

  // Rows 0..5: [ q*I_6 | 0 | 0 ]
  for i_i in 0..i_m {
    l_lat[i_i * i_d + i_i] = float(i_q);
  }
  // Rows 6..9: [ A^T | I_4 | 0 ]
  for i_j in 0..i_n {
    for i_i in 0..i_m {
      l_lat[(i_m + i_j) * i_d + i_i] = l_a_mat[i_i * i_n + i_j];
    }
    l_lat[(i_m + i_j) * i_d + (i_m + i_j)] = 1.0;
  }
  // Row 10: [ b^T | 0 | 1 ]
  for i_i in 0..i_m {
    l_lat[10 * i_d + i_i] = l_b_vec[i_i];
  }
  l_lat[10 * i_d + 10] = 1.0;

  f_b0_init = 0.0;
  for i_c in 0..i_d { f_b0_init += l_lat[i_c] * l_lat[i_c]; }

  l_bnorm[16] @stack(lll_st) = [];
  lll_reduce(inout l_lat, in i_d, out l_bnorm, out i_swaps);

  f_b0_red = 0.0;
  for i_c in 0..i_d { f_b0_red += l_lat[i_c] * l_lat[i_c]; }
  f_hermite_ratio = sqrt(f_b0_init / max(f_b0_red, 1e-9));

  // Scan reduced basis for target (+-e, -/+s, +-1)
  i_hits = 0;
  i_r = 0;
  i_last = 0;
  i_sgn = 0;
  i_cand = 0;
  for i_r in 0..i_d {
    i_last = int(floor(l_lat[i_r * i_d + 10] + 0.5));
    if int(abs(i_last)) == 1 {
      i_sgn = select(i_last > 0, -1, 1);
      i_hits = 0;
      for i_j in 0..i_n {
        i_cand = mod_sym(in (i_sgn * int(floor(l_lat[i_r * i_d + (i_m + i_j)] + 0.5))), in i_q);
        if i_cand == int(l_s_true[i_j]) { i_hits += 1; }
      }
      if i_hits == i_n { break; }
    }
  }
  return i_hits == i_n;
}

// Weakness 4: LLL + Kannan Embedding uSVP Full Secret Recovery
fn attack_lll_kannan_usvp(out f_hermite_ratio, out i_swaps, out i_hits) -> bool {
  i_q = 257;
  l_a[24] @stack(work) = [
    17.0, 93.0, 204.0, 41.0,
    129.0, 18.0, 77.0, 215.0,
    64.0, 151.0, 19.0, 188.0,
    241.0, 52.0, 113.0, 9.0,
    83.0, 199.0, 31.0, 142.0,
    166.0, 27.0, 228.0, 74.0
  ];
  l_s[4] @stack(work) = [2.0, -1.0, 1.0, -2.0];
  l_e[6] @stack(work) = [1.0, 0.0, -1.0, 1.0, 0.0, -1.0];
  l_b[6] @stack(work) = [];
  for i_i in 0..6 {
    i_acc = int(l_e[i_i]);
    for i_j in 0..4 { i_acc += int(l_a[i_i * 4 + i_j]) * int(l_s[i_j]); }
    l_b.push(float(mod_q(in i_acc, in i_q)));
  }
  return solve_kannan_n4_m6(in l_a, in l_b, in l_s, in i_q, out f_hermite_ratio, out i_swaps, out i_hits);
}

// Weakness 5: Dual-Lattice LLL Short Vector & Fourier IND-CPA Distinguisher
fn attack_dual_fourier(out i_w_norm2, out f_emp_bias, out f_unif_bias, out f_theo_bias) -> bool {
  // n = 4, m = 8, q = 3329; construct canonical dual basis for A^T * w = 0 mod q
  i_q = 3329;
  i_n = 4;
  i_m = 8;
  // Build A^T = [ I_4 | P^T ] where P is 4x4, ensuring exact invertibility & zero ambiguity:
  // A (8 x 4) has top 4x4 = I_4 and bottom 4x4 = P.
  // Dual basis (8 x 8): rows 0..3 = [ -P_j | e_j ], rows 4..7 = [ q * I_4 | 0 ].
  l_p[16] @stack(work) = [
    1412.0, 719.0, 2901.0, 53.0,
    884.0, 2113.0, 199.0, 1776.0,
    2510.0, 408.0, 1327.0, 3002.0,
    615.0, 1899.0, 942.0, 1117.0
  ];
  l_dual[64] @stack(lll_st) = [];
  for i_k in 0..64 { l_dual.push(0.0); }
  for i_j in 0..4 {
    for i_c in 0..4 {
      // Check: w = [-P^T col_j ; e_j] -> A^T * w = I_4*(-P^T[:,j]) + P^T*e_j = 0 mod q!
      l_dual[i_j * 8 + i_c] = float(mod_q(in (-int(l_p[i_j * 4 + i_c])), in i_q));
    }
    l_dual[i_j * 8 + (4 + i_j)] = 1.0;
  }
  for i_i in 0..4 {
    l_dual[(4 + i_i) * 8 + i_i] = float(i_q);
  }

  l_bnorm[8] @stack(lll_st) = [];
  i_swaps = 0;
  lll_reduce(inout l_dual, in i_m, out l_bnorm, out i_swaps);

  // Pick shortest nonzero dual vector w from row 0 and verify A^T * w = 0 mod q
  l_w[8] @stack(work) = [];
  i_w_norm2 = 0;
  for i_c in 0..8 {
    i_wi = int(floor(l_dual[i_c] + 0.5));
    l_w.push(float(i_wi));
    i_w_norm2 += i_wi * i_wi;
  }

  b_annihilated = true;
  for i_j in 0..4 {
    i_chk = int(l_w[i_j]);
    for i_c in 0..4 {
      i_chk += int(l_p[i_c * 4 + i_j]) * int(l_w[4 + i_c]);
    }
    if mod_q(in i_chk, in i_q) != 0 { b_annihilated = false; }
  }

  // Test Fourier Distinguisher over K = 256 LWE samples (sigma_eff ~ 2.0, small ternary/centered e in {-3..3}) vs 256 Uniform samples
  i_k_samp = 256;
  f_sum_lwe = 0.0;
  f_sum_uni = 0.0;
  f_tau_scale = 6.283185307179586 / float(i_q);
  l_s[4] @stack(work) = [1901.0, 412.0, 2773.0, 128.0];
  i_seed = 7711993;
  l_bvec[8] @stack(work) = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
  i_t = 0;
  i_ev = 0;
  i_dot = 0;
  for i_t in 0..i_k_samp {
    // 1. LWE sample b = A * s + e mod q
    for i_c in 0..4 {
      i_seed = mod_q(in (i_seed * 48271), in 2147483647);
      l_s[i_c] = float(i_seed % i_q);
    }
    for i_i in 0..4 {
      i_ev = ((i_t * 13 + i_i * 29 + 5) % 5) - 2; // centered noise {-2,-1,0,1,2} -> Var = 2.0
      l_bvec[i_i] = float(mod_q(in (int(l_s[i_i]) + i_ev), in i_q));
    }
    for i_i in 0..4 {
      i_acc = ((i_t * 37 + (i_i + 4) * 19 + 1) % 5) - 2;
      for i_j in 0..4 {
        i_acc += int(l_p[i_i * 4 + i_j]) * int(l_s[i_j]);
      }
      l_bvec[4 + i_i] = float(mod_q(in i_acc, in i_q));
    }
    i_dot = 0;
    for i_i in 0..8 { i_dot += int(l_w[i_i]) * int(l_bvec[i_i]); }
    f_sum_lwe += cos(f_tau_scale * float(mod_q(in i_dot, in i_q)));

    // 2. Uniform sample u in Z_q^8
    i_dot = 0;
    for i_i in 0..8 {
      i_seed = mod_q(in (i_seed * 48271), in 2147483647);
      i_dot += int(l_w[i_i]) * (i_seed % i_q);
    }
    f_sum_uni += cos(f_tau_scale * float(mod_q(in i_dot, in i_q)));
  }

  f_emp_bias = abs(f_sum_lwe / float(i_k_samp));
  f_unif_bias = abs(f_sum_uni / float(i_k_samp));
  f_theo_bias = exp(-2.0 * 9.869604401089358 * float(i_w_norm2) * 2.0 / float(i_q * i_q));
  return b_annihilated && (i_w_norm2 > 0) && (f_emp_bias > 0.35) && (f_unif_bias < 0.20);
}

// Weakness 6: DDGR Linear Side-Channel Hint Dimension Collapse
fn attack_hint_collapse(out i_n_orig, out i_n_red, out i_full_hits) -> bool {
  // Original n=8 LWE instance; inject k=4 dense linear hints <h_r, s> = ell_r mod 257
  // Eliminate 4 variables via Gaussian elimination -> solve remaining n_eff=4 variables via Kannan LLL
  i_q = 257;
  i_n_orig = 8;
  i_n_red = 4;
  i_m = 6;
  l_s_true[8] @stack(work) = [2.0, -1.0, 1.0, -2.0, 1.0, 2.0, -1.0, 0.0];
  l_e[6] @stack(work) = [1.0, 0.0, -1.0, 1.0, 0.0, -1.0];

  // Generate 6x8 matrix A and LWE ciphertext b = A*s + e mod 257
  l_a8[48] @stack(work) = [];
  l_b8[6] @stack(work) = [];
  i_seed_h = 6543217;
  for i_i in 0..i_m {
    i_acc = int(l_e[i_i]);
    for i_j in 0..i_n_orig {
      i_seed_h = mod_q(in (i_seed_h * 48271), in 2147483647);
      i_av = i_seed_h % i_q;
      l_a8.push(float(i_av));
      i_acc += i_av * int(l_s_true[i_j]);
    }
    l_b8.push(float(mod_q(in i_acc, in i_q)));
  }

  // 4 Side-Channel Hints on s[4..7] mixed with s[0..3]: H_tail * s[4..7] + H_head * s[0..3] = ell
  l_h_head[16] @stack(work) = [];
  l_h_tail[16] @stack(work) = [];
  l_ell[4] @stack(work) = [];
  l_inv_sys[32] @stack(work) = [];
  // Choose full-rank H_tail and solve s[4..7] = D_mat * s[0..3] + c_vec mod 257
  for i_r in 0..4 {
    i_ev = 0;
    for i_c in 0..4 {
      i_seed_h = mod_q(in (i_seed_h * 48271), in 2147483647);
      i_hv = i_seed_h % i_q;
      l_h_head.push(float(i_hv));
      i_ev += i_hv * int(l_s_true[i_c]);
    }
    for i_c in 0..4 {
      i_tv = select(i_r == i_c, 7, (i_r * 3 + i_c * 5 + 1) % 3);
      l_h_tail.push(float(i_tv));
      i_ev += i_tv * int(l_s_true[4 + i_c]);
    }
    l_ell.push(float(mod_q(in i_ev, in i_q)));
  }

  // Solve H_tail * c_vec = ell and H_tail * D_col = -H_head_col for each c in 0..3 using Gauss
  l_cvec[4] @stack(work) = [];
  for i_r in 0..4 {
    for i_c in 0..4 { l_inv_sys.push(l_h_tail[i_r * 4 + i_c]); }
    l_inv_sys.push(l_ell[i_r]);
  }
  b_g0 = gauss_solve_mod_q(inout l_inv_sys, in 4, in 4, in i_q, out l_cvec);
  if !b_g0 { return false; }

  l_dmat[16] @stack(work) = [];
  for i_c in 0..16 { l_dmat.push(0.0); }
  l_dcol[4] @stack(work) = [];
  for i_src in 0..4 {
    l_inv_sys.clear();
    for i_r in 0..4 {
      for i_c in 0..4 { l_inv_sys.push(l_h_tail[i_r * 4 + i_c]); }
      l_inv_sys.push(float(mod_q(in (-int(l_h_head[i_r * 4 + i_src])), in i_q)));
    }
    if !gauss_solve_mod_q(inout l_inv_sys, in 4, in 4, in i_q, out l_dcol) { return false; }
    for i_r in 0..4 { l_dmat[i_r * 4 + i_src] = l_dcol[i_r]; }
  }

  // Collapse A (6x8) and b (6) into reduced A_red (6x4) and b_red (6) over s_red = s[0..3]
  l_ared[24] @stack(work) = [];
  l_bred[6] @stack(work) = [];
  for i_i in 0..i_m {
    i_shift = 0;
    for i_r in 0..4 {
      i_shift += int(l_a8[i_i * 8 + (4 + i_r)]) * int(l_cvec[i_r]);
    }
    l_bred.push(float(mod_q(in (int(l_b8[i_i]) - i_shift), in i_q)));
    for i_j in 0..4 {
      i_coef = int(l_a8[i_i * 8 + i_j]);
      for i_r in 0..4 {
        i_coef += int(l_a8[i_i * 8 + (4 + i_r)]) * int(l_dmat[i_r * 4 + i_j]);
      }
      l_ared.push(float(mod_q(in i_coef, in i_q)));
    }
  }

  // Recover s[0..3] via Kannan LLL on reduced sublattice
  l_s4[4] @stack(work) = [l_s_true[0], l_s_true[1], l_s_true[2], l_s_true[3]];
  f_hr = 0.0;
  i_sw = 0;
  i_hits4 = 0;
  b_red_ok = solve_kannan_n4_m6(in l_ared, in l_bred, in l_s4, in i_q, out f_hr, out i_sw, out i_hits4);
  if !b_red_ok { return false; }

  // Back-substitute s[4..7] from s[0..3] and hints -> verify 8/8 full recovery!
  i_full_hits = i_hits4;
  for i_r in 0..4 {
    i_sv = int(l_cvec[i_r]);
    for i_j in 0..4 { i_sv += int(l_dmat[i_r * 4 + i_j]) * int(l_s4[i_j]); }
    if mod_sym(in i_sv, in i_q) == int(l_s_true[4 + i_r]) { i_full_hits += 1; }
  }
  return i_full_hits == 8;
}

// ---------------------------------------------------------------------------
// 4. Branchless @gpu Shader Visualizing LLL Decay, Dual Bias & Attack Telemetry
// ---------------------------------------------------------------------------

@gpu(16, 16) @budget(mem: 64KB, cache: 4KB, call: 4KB)
functio render_lattice_viz(in i_gx, in i_gy, out g_fb, in l_cfg) -> void {
  f_w = max(l_cfg[0], 1.0);
  f_h = max(l_cfg[1], 1.0);
  f_u = float(i_gx) / f_w;
  f_v = float(i_gy) / f_h;
  f_time = l_cfg[2];
  f_cos = clamp(l_cfg[3], 0.0, 1.0);
  f_bias = clamp(l_cfg[4], 0.0, 1.0);
  f_herm = clamp(l_cfg[5] / 120.0, 0.0, 1.0);

  // Dark indigo-crimson lattice wave grid
  w_bg = mix(vec3(0.042, 0.032, 0.088), vec3(0.085, 0.028, 0.068), f_u * 0.6 + (1.0 - f_v) * 0.4);
  f_lat_x = smoothstep(0.94, 1.0, cos(f_u * 52.0 + f_v * 14.0 + sin(f_time * 0.5) * 0.25));
  f_lat_y = smoothstep(0.94, 1.0, cos(f_v * 34.0 - f_u * 10.0));
  w_col = w_bg + vec3(0.06, 0.03, 0.11) * max(f_lat_x, f_lat_y);

  // Left-bottom visual: 11-bar Gram-Schmidt ||b_i*|| LLL decay curve
  b_in_gso = f_u > 0.05 && f_u < 0.47 && f_v > 0.54 && f_v < 0.92;
  f_gu = (f_u - 0.05) * 2.38095238;
  f_gv = 1.0 - (f_v - 0.54) * 2.63157895;
  f_bar = fract(f_gu * 11.0);
  f_idx = floor(f_gu * 11.0) / 10.0;
  f_decay = 0.88 * exp(-1.8 * (1.0 - f_idx) * (0.4 + f_herm));
  b_hit_g = f_gv < f_decay && f_bar > 0.16 && f_bar < 0.84;
  w_gc = mix(vec3(0.95, 0.42, 0.22), vec3(0.98, 0.78, 0.25), f_idx);
  w_gpanel = select(b_hit_g, mix(w_col, w_gc, 0.82), w_col * 0.76 + vec3(0.015, 0.01, 0.025));
  w_col = select(b_in_gso, w_gpanel, w_col);

  // Right-bottom visual: Dual Fourier cosine wave cos(2*pi*<w,b>/q) vs Flat Uniform noise
  b_in_fou = f_u > 0.53 && f_u < 0.95 && f_v > 0.54 && f_v < 0.92;
  f_fu = (f_u - 0.53) * 2.38095238;
  f_fv = 1.0 - (f_v - 0.54) * 2.63157895;
  f_wave = 0.50 + 0.36 * f_bias * cos(f_fu * 18.84955 + f_time * 1.2);
  b_hit_w = abs(f_fv - f_wave) < 0.045;
  b_hit_u = abs(f_fv - 0.50) < 0.020;
  w_fc = select(b_hit_w, vec3(0.22, 0.94, 0.62), select(b_hit_u, vec3(0.35, 0.65, 0.98), w_col * 0.76 + vec3(0.01, 0.02, 0.03)));
  w_col = select(b_in_fou, w_fc, w_col);

  // Subtle top banner tint driven by failure-oracle alignment
  w_col = select(f_v < 0.10, w_col * 0.68 + vec3(0.08 * f_cos, 0.04, 0.14), w_col);
  g_fb.set(i_gx, i_gy, rgba(w_col.x, w_col.y, w_col.z, 1.0));
}

// ---------------------------------------------------------------------------
// 5. Main Entry: --smoke-test Cryptanalysis Suite + Interactive Dashboard
// ---------------------------------------------------------------------------

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  if s_ai == "status" {
    print("{\"app\":\"Lattice Encryption Weakness Lab\",\"version\":\"1.0\",\"kind\":\"science\",\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"Lattice Encryption Weakness Lab\",\"version\":\"1.0\",\"attacks\":6,\"offline\":true}");
    return 0;
  }
  b_smoke = (args_len() >= 2 && (arg_at(1) == "--smoke-test" || arg_at(1) == "--smoke")) || s_ai == "smoke";

  i_d1 = 0; i_d2 = 0;
  b_w1 = attack_arora_ge(out i_d1, out i_d2);

  f_cos = 0.0; i_sfails = 0; i_fails = 0;
  b_w2 = attack_decryption_failure_oracle(out f_cos, out i_sfails, out i_fails);

  i_s1t = 0; i_s1r = 0; i_rhits = 0; f_rscore = 0.0;
  b_w3 = attack_rlwe_homomorphism(out i_s1t, out i_s1r, out i_rhits, out f_rscore);

  f_herm = 0.0; i_swaps = 0; i_khits = 0;
  b_w4 = attack_lll_kannan_usvp(out f_herm, out i_swaps, out i_khits);

  i_wn2 = 0; f_bias = 0.0; f_ubias = 0.0; f_tbias = 0.0;
  b_w5 = attack_dual_fourier(out i_wn2, out f_bias, out f_ubias, out f_tbias);

  i_norig = 0; i_nred = 0; i_hhits = 0;
  b_w6 = attack_hint_collapse(out i_norig, out i_nred, out i_hhits);

  i_rw = 640;
  i_rh = 360;
  g_fb @stack(fb) = img(i_rw, i_rh);
  l_cfg[8] @stack(work) = [float(i_rw), float(i_rh), 1.0, f_cos, f_bias, f_herm, 0.0, 0.0];
  dispatch(render_lattice_viz, i_rw, i_rh, out g_fb, in l_cfg);
  g_fb.save_bmp("examples/lattice_weakness_preview.bmp");

  print("ARORA_GE_LINEAR=" + select(b_w1, "OK", "FAIL") + " D1=" + str(i_d1) + "/12 D2_binary_noise=" + str(i_d2) + "/4");
  print("DEC_FAIL_ORACLE=" + select(b_w2, "OK", "FAIL") + " fails=" + str(i_fails) + " cos=" + ui.fmt_fixed2(in f_cos) + " signs=" + str(i_sfails) + "/16");
  print("RLWE_EVAL_COLLAPSE=" + select(b_w3, "OK", "FAIL") + " true_s1=" + str(i_s1t) + " rec_s1=" + str(i_s1r) + " hits=" + str(i_rhits) + "/48");
  print("LLL_KANNAN_USVP=" + select(b_w4, "OK", "FAIL") + " d=11 swaps=" + str(i_swaps) + " hermite=" + ui.fmt_fixed2(in f_herm) + " recovered=" + str(i_khits) + "/4");
  print("DUAL_FOURIER_ADV=" + select(b_w5, "OK", "FAIL") + " w_norm2=" + str(i_wn2) + " bias=" + ui.fmt_fixed2(in f_bias) + " theo=" + ui.fmt_fixed2(in f_tbias) + " unif=" + ui.fmt_fixed2(in f_ubias));
  print("HINT_COLLAPSE=" + select(b_w6, "OK", "FAIL") + " n=" + str(i_norig) + "->" + str(i_nred) + " recovered=" + str(i_hhits) + "/8");

  b_all_ok = b_w1 && b_w2 && b_w3 && b_w4 && b_w5 && b_w6;

  if !b_smoke {
    i_win = game_create("Lattice Encryption Weakness Cryptanalysis Lab [1280x720]", 1280, 720, false);
    b_headless = (i_win < 0) || (game_gpu_info(i_win) == "VM Headless");
    if !b_headless {
      f_t = 0.0;
      while @bound(36000) (game_poll(i_win) == 1) {
        if game_key_down(27) { break; }
        f_t += 0.016;
        l_cfg[2] = f_t;
        dispatch(render_lattice_viz, i_rw, i_rh, out g_fb, in l_cfg);

        game_hud_begin(i_win);
        game_hud_rect(i_win, 0, 0, 1280, 68, 14, 14, 30, 236);
        game_hud_text(i_win, "LATTICE ENCRYPTION WEAKNESS CRYPTANALYSIS LAB (6 PROVED VECTORS)", 24, 22, 240, 244, 255, 2);
        ui.hud_badge(in i_win, in 1070, in 18, in 186, in 32, in select(b_all_ok, "6/6 PROOFS: VERIFIED", "AUDIT FAILED"), in 80, in 240, in 175);

        ui.hud_card(in i_win, in 24, in 88, in 398, in 68, in "1. Arora-Ge / Gaussian Elimination", in "D1=" + str(i_d1) + "/12 | D2 (e in {0,1})=" + str(i_d2) + "/4 exact", in 90, in 225, in 175);
        ui.hud_card(in i_win, in 440, in 88, in 400, in 68, in "2. Decryption Failure Oracle", in "Fails=" + str(i_fails) + " | cos=" + ui.fmt_fixed2(in f_cos) + " | signs=" + str(i_sfails) + "/16", in 245, in 175, in 75);
        ui.hud_card(in i_win, in 858, in 88, in 398, in 68, in "3. Ring-LWE ev_1 Homomorphism", in "s(1)=" + str(i_s1t) + " rec=" + str(i_s1r) + " (" + str(i_rhits) + "/48 hits)", in 115, in 200, in 255);

        ui.hud_card(in i_win, in 24, in 174, in 398, in 68, in "4. LLL + Kannan uSVP Recovery", in "d=11 | swaps=" + str(i_swaps) + " | herm=" + ui.fmt_fixed2(in f_herm) + "x | 4/4", in 255, in 125, in 145);
        ui.hud_card(in i_win, in 440, in 174, in 400, in 68, in "5. Dual-Lattice Fourier Bias", in "|w|^2=" + str(i_wn2) + " | LWE=" + ui.fmt_fixed2(in f_bias) + " vs Uni=" + ui.fmt_fixed2(in f_ubias), in 80, in 240, in 190);
        ui.hud_card(in i_win, in 858, in 174, in 398, in 68, in "6. DDGR Linear Hint Collapse", in "n=" + str(i_norig) + "->4 via 4 hints | recovered " + str(i_hhits) + "/8", in 205, in 140, in 255);

        game_hud_text(i_win, "Bottom Left: LLL Gram-Schmidt ||b_i*|| Decay  |  Bottom Right: Dual-Lattice Cosine Bias vs Uniform Noise  |  ESC: Exit", 24, 268, 210, 224, 245, 1);
        ui.hud_bar(in i_win, in 24, in 676, in 1232, in 12, in f_cos, in 85, in 235, in 175);
        game_hud_end(i_win);
        game_present(i_win, in g_fb, -1.0, 0.0, 0.0, 0.0, true);
        game_sleep_ms(16);
      }
      game_destroy(i_win);
    } else if i_win >= 0 {
      game_destroy(i_win);
    }
  }

  if !b_all_ok {
    print("LATTICE_WEAKNESS_LAB FAIL");
    return 1;
  }
  print("LATTICE_WEAKNESS_LAB SMOKE TEST OK");
  return 0;
}
