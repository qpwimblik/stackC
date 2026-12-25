// 25_sudoku_bs9_omega.sc — SUDOKU BS9-OMEGA: Hard-Puzzle Turbo Solver & Interactive App
// Powered by sc_top_runs (W:/P:/G:/Y:/D:/K:):
//   * 512-entry precomputed Triplet Box-Line Claiming/Pointing LUTs (O(1) per band/stack)
//   * Hardware SWAR bit_morton3_dec + 1-cycle triplet Hidden Singles detection
//   * 3-Bit Cross-Band Strong-Link Chain Degree + dom/wdeg Conflict Activity
//   * Bilocal-House Binary Fallback when zero bivalue cells exist
// Paired with live 3-engine race against BS9-HYPER v1 and Textbook 81-Cell MRV.

@app(name: "SUDOKU BS9-OMEGA Hard-Puzzle Turbo Solver", version: "2.0", kind: "app", ai_actions: "status,smoke,solve");
@sandbox(offline, strict_files);
@mem(24MB);
@cache(64KB);
@call(64KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack fb(4MB);
@stack solver(8MB, cache: 32KB);
@stack work(8MB, cache: 32KB);

include "std/appkit" as ui;

@components {
  ui: +[hud_card, hud_button, hud_bar, hud_badge, fmt_fixed2, fmt_fixed4];
}

// ---------------------------------------------------------------------------
// 1. Canonical 8-Puzzle Suite (Easy through Easter Monster & Inkala 2010)
// ---------------------------------------------------------------------------

fn get_preset_name(in i_idx) -> str {
  if i_idx == 0 { return "CLASSIC EASY"; }
  if i_idx == 1 { return "17-CLUE MINIMAL"; }
  if i_idx == 2 { return "AI ESCARGOT"; }
  if i_idx == 3 { return "WORLD'S HARDEST"; }
  if i_idx == 4 { return "PLATINUM BLONDE"; }
  if i_idx == 5 { return "GOLDEN NUGGET"; }
  if i_idx == 6 { return "EASTER MONSTER"; }
  return "INKALA 2010";
}

fn get_preset_puzzle(in i_idx) -> str {
  if i_idx == 0 { return "530070000600195000098000060800060003400803001700020006060000280000419005000080079"; }
  if i_idx == 1 { return "000000010400000000020000000000050407008000300001090000300400200050100000000806000"; }
  if i_idx == 2 { return "100007090030020008009600500005300900010080002600004000300000010040000007007000300"; }
  if i_idx == 3 { return "800000000003600000070090200050007000000045700000100030001000068008500010090000400"; }
  if i_idx == 4 { return "000000012000000003002300400001800005060070800000009000008500000900040500470006000"; }
  if i_idx == 5 { return "000000039000001005003050800008090006070002000100400000009080050020000600400700000"; }
  if i_idx == 6 { return "100000002090400050006000700050903000000070000000850040700000600030009080002000001"; }
  return "005300000800000020070010500400005300010070006003200080060500009004000030000009700";
}

fn parse_clues(in s_raw, out l_clues) -> void {
  l_clues.clear();
  i_n = str_len(s_raw);
  for i_k in 0..i_n {
    if l_clues.len() >= 81 { break; }
    i_c = str_byte(s_raw, i_k);
    if i_c >= 49 && i_c <= 57 {
      l_clues.push(float(i_c - 48));
    } else if i_c == 48 || i_c == 46 || i_c == 95 {
      l_clues.push(0.0);
    }
  }
  while @bound(96) (l_clues.len() < 81) {
    l_clues.push(0.0);
  }
}

fn grid_to_str(in l_grid) -> str {
  s_out = "";
  for i_i in 0..81 {
    s_out = s_out + str(int(l_grid[i_i]));
  }
  return s_out;
}

fn validate_sudoku_solution(in l_clues, in l_sol) -> bool {
  if l_clues.len() != 81 || l_sol.len() != 81 { return false; }
  for i_i in 0..81 {
    i_v = int(l_sol[i_i]);
    if i_v < 1 || i_v > 9 { return false; }
    i_cl = int(l_clues[i_i]);
    if i_cl != 0 && i_cl != i_v { return false; }
  }
  l_rm[9] @stack(work) = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
  l_cm[9] @stack(work) = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
  l_bm[9] @stack(work) = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
  for i_r in 0..9 {
    for i_c in 0..9 {
      i_bit = bit_shl(1, int(l_sol[i_r * 9 + i_c]) - 1);
      i_bx = int(i_r / 3) * 3 + int(i_c / 3);
      l_rm[i_r] = float(bit_or(int(l_rm[i_r]), i_bit));
      l_cm[i_c] = float(bit_or(int(l_cm[i_c]), i_bit));
      l_bm[i_bx] = float(bit_or(int(l_bm[i_bx]), i_bit));
    }
  }
  for i_k in 0..9 {
    if int(l_rm[i_k]) != 511 || int(l_cm[i_k]) != 511 || int(l_bm[i_k]) != 511 {
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// 2. BS9-OMEGA Precomputed 27-Bit Band Bitboards + 512-Entry Box-Line LUTs
// ---------------------------------------------------------------------------

fn init_omega_luts(
  out l_row_mask,
  out l_box_mask,
  out l_col_mask,
  out l_peer_same,
  out l_peer_same_inc,
  out l_peer_other,
  out l_p_col,
  out l_bl_keep9,
  out l_bl_keep27,
  out l_bl_sing27
) -> void {
  l_row_mask.clear();
  l_row_mask.push(511.0);
  l_row_mask.push(float(bit_shl(511, 9)));
  l_row_mask.push(float(bit_shl(511, 18)));

  l_box_mask.clear();
  l_box_mask.push(1838599.0);
  l_box_mask.push(14708792.0);
  l_box_mask.push(117670336.0);

  l_col_mask.clear();
  for i_c in 0..9 {
    l_col_mask.push(float(bit_shl(262657, i_c)));
  }

  l_peer_same.clear();
  l_peer_same_inc.clear();
  l_peer_other.clear();
  l_p_col.clear();
  i_all27 = 134217727;
  for i_p in 0..27 {
    i_lr = int(i_p / 9);
    i_lc = i_p - i_lr * 9;
    i_lbx = int(i_lc / 3);
    i_union = bit_or(int(l_row_mask[i_lr]), int(l_box_mask[i_lbx]));
    l_peer_same.push(float(bit_xor(i_union, i_all27)));
    l_peer_same_inc.push(float(bit_xor(i_union, bit_shl(1, i_p))));
    l_peer_other.push(float(bit_xor(int(l_col_mask[i_lc]), i_all27)));
    l_p_col.push(float(i_lc));
  }

  // 512-entry Triplet Box-Line Fixed-Point LUTs:
  // Any 3x3 triplet matrix occ9 undergoes iterative row->box claiming & box->row pointing.
  l_bl_keep9.clear();
  l_bl_keep27.clear();
  l_bl_sing27.clear();
  for i_occ in 0..512 {
    i_m = i_occ;
    b_ok = true;
    for i_pass in 0..4 {
      i_prev = i_m;
      for i_r in 0..3 {
        i_rm = bit_and(bit_shr(i_m, i_r * 3), 7);
        if i_rm == 0 {
          b_ok = false;
          break;
        }
        if bit_and(i_rm, i_rm - 1) == 0 {
          i_c = bit_ctz(i_rm);
          for i_r2 in 0..3 {
            if i_r2 != i_r {
              i_m = bit_and(i_m, bit_xor(bit_shl(1, i_r2 * 3 + i_c), 511));
            }
          }
        }
      }
      if !b_ok { break; }
      for i_c in 0..3 {
        i_cm = bit_and(bit_shr(i_m, i_c), 1)
             + bit_shl(bit_and(bit_shr(i_m, 3 + i_c), 1), 1)
             + bit_shl(bit_and(bit_shr(i_m, 6 + i_c), 1), 2);
        if i_cm == 0 {
          b_ok = false;
          break;
        }
        if bit_and(i_cm, i_cm - 1) == 0 {
          i_r = bit_ctz(i_cm);
          for i_c2 in 0..3 {
            if i_c2 != i_c {
              i_m = bit_and(i_m, bit_xor(bit_shl(1, i_r * 3 + i_c2), 511));
            }
          }
        }
      }
      if !b_ok || i_m == i_prev { break; }
    }

    if !b_ok {
      l_bl_keep9.push(0.0);
      l_bl_keep27.push(0.0);
      l_bl_sing27.push(0.0);
    } else {
      l_bl_keep9.push(float(i_m));
      i_k27 = 0;
      i_s27 = 0;
      for i_r in 0..3 {
        i_rm = bit_and(bit_shr(i_m, i_r * 3), 7);
        b_rsing = bit_and(i_rm, i_rm - 1) == 0;
        for i_c in 0..3 {
          if bit_and(bit_shr(i_m, i_r * 3 + i_c), 1) != 0 {
            i_tri = bit_shl(7, i_r * 9 + i_c * 3);
            i_k27 = bit_or(i_k27, i_tri);
            i_cm = bit_and(bit_shr(i_m, i_c), 1)
                 + bit_shl(bit_and(bit_shr(i_m, 3 + i_c), 1), 1)
                 + bit_shl(bit_and(bit_shr(i_m, 6 + i_c), 1), 2);
            if b_rsing || bit_and(i_cm, i_cm - 1) == 0 {
              i_s27 = bit_or(i_s27, i_tri);
            }
          }
        }
      }
      l_bl_keep27.push(float(i_k27));
      l_bl_sing27.push(float(i_s27));
    }
  }
}

// ---------------------------------------------------------------------------
// 3. BS9-OMEGA Fast Assignment & O(1) 512-LUT morton3_dec Propagator
// ---------------------------------------------------------------------------

fn omega_assign(
  inout l_cur,
  in i_b,
  in i_p,
  in i_d,
  inout i_dirty_db,
  inout i_dirty_b,
  inout i_dirty_col,
  in l_peer_same,
  in l_peer_other
) -> bool {
  i_bit = bit_shl(1, i_p);
  i_idx = i_d * 3 + i_b;
  i_cm = int(l_cur[i_idx]);
  if bit_and(i_cm, i_bit) == 0 { return false; }

  i_ab = int(l_cur[27 + i_b]);
  if bit_and(i_ab, i_bit) != 0 { return true; }

  l_cur[27 + i_b] = float(bit_or(i_ab, i_bit));
  i_new_m = bit_or(bit_and(i_cm, int(l_peer_same[i_p])), i_bit);
  if i_new_m != i_cm {
    l_cur[i_idx] = float(i_new_m);
    i_dirty_db = bit_or(i_dirty_db, bit_shl(1, i_idx));
    i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_b));
    i_dirty_col = bit_or(i_dirty_col, bit_shl(1, i_d));
  }

  i_omask = int(l_peer_other[i_p]);
  i_bd = i_d * 3;
  for i_bo in 0..3 {
    if i_bo != i_b {
      i_oidx = i_bd + i_bo;
      i_om = int(l_cur[i_oidx]);
      i_om2 = bit_and(i_om, i_omask);
      if i_om2 != i_om {
        l_cur[i_oidx] = float(i_om2);
        i_dirty_db = bit_or(i_dirty_db, bit_shl(1, i_oidx));
        i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_bo));
        i_dirty_col = bit_or(i_dirty_col, bit_shl(1, i_d));
      }
    }
  }

  for i_d2 in 0..9 {
    if i_d2 != i_d {
      i_didx = i_d2 * 3 + i_b;
      i_dm = int(l_cur[i_didx]);
      if bit_and(i_dm, i_bit) != 0 {
        l_cur[i_didx] = float(bit_xor(i_dm, i_bit));
        i_dirty_db = bit_or(i_dirty_db, bit_shl(1, i_didx));
        i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_b));
        i_dirty_col = bit_or(i_dirty_col, bit_shl(1, i_d2));
      }
    }
  }
  return true;
}

fn omega_propagate(
  inout l_cur,
  inout i_dirty_db,
  inout i_dirty_b,
  inout i_dirty_col,
  in l_col_mask,
  in l_peer_same,
  in l_peer_other,
  in l_bl_keep9,
  in l_bl_keep27,
  in l_bl_sing27,
  inout i_blr_hits,
  out i_fail_b,
  out i_fail_d,
  out i_fail_mask
) -> bool {
  i_all27 = 134217727;
  i_tri0 = 19173961; // 0o111111111 = bits 0,3,6,...,24
  i_fail_b = -1;
  i_fail_d = -1;
  i_fail_mask = 0;

  while @bound(512) (i_dirty_db != 0 || i_dirty_b != 0 || i_dirty_col != 0) {
    // 1. 27-Cell Parallel Band SWAR Naked Singles (seen1 / seen2)
    while @bound(16) (i_dirty_b != 0) {
      i_b = bit_ctz(i_dirty_b);
      i_dirty_b = bit_xor(i_dirty_b, bit_shl(1, i_b));
      i_s1 = 0;
      i_s2 = 0;
      for i_d in 0..9 {
        i_m = int(l_cur[i_d * 3 + i_b]);
        i_s2 = bit_or(i_s2, bit_and(i_s1, i_m));
        i_s1 = bit_or(i_s1, i_m);
      }
      if i_s1 != i_all27 {
        i_fail_b = i_b;
        i_fail_d = -1;
        i_fail_mask = bit_xor(i_s1, i_all27);
        return false;
      }

      i_unass = bit_xor(int(l_cur[27 + i_b]), i_all27);
      i_ns = bit_and(bit_and(i_s1, bit_xor(i_s2, i_all27)), i_unass);
      while @bound(32) (i_ns != 0) {
        i_p = bit_ctz(i_ns);
        i_pbit = bit_shl(1, i_p);
        i_ns = bit_xor(i_ns, i_pbit);
        i_fd = -1;
        for i_d in 0..9 {
          if bit_and(int(l_cur[i_d * 3 + i_b]), i_pbit) != 0 {
            i_fd = i_d;
            break;
          }
        }
        if i_fd < 0 || !omega_assign(inout l_cur, in i_b, in i_p, in i_fd, inout i_dirty_db, inout i_dirty_b, inout i_dirty_col, in l_peer_same, in l_peer_other) {
          i_fail_b = i_b;
          i_fail_d = i_fd;
          i_fail_mask = i_pbit;
          return false;
        }
      }
    }

    // 2. O(1) morton3_dec + 512-LUT Band Box-Line + SWAR Triplet Hidden Singles
    if i_dirty_db != 0 {
      i_w = i_dirty_db;
      i_dirty_db = 0;
      while @bound(32) (i_w != 0) {
        i_db = bit_ctz(i_w);
        i_w = bit_xor(i_w, bit_shl(1, i_db));
        i_d = int(i_db / 3);
        i_b = i_db - i_d * 3;
        i_mb = int(l_cur[i_db]);
        i_ab = int(l_cur[27 + i_b]);

        if bit_and(i_mb, bit_xor(i_ab, i_all27)) == 0 {
          if bit_popcnt(i_mb) != 3 {
            i_fail_b = i_b;
            i_fail_d = i_d;
            return false;
          }
        } else {
          i_any = bit_and(bit_or(i_mb, bit_or(bit_shr(i_mb, 1), bit_shr(i_mb, 2))), i_tri0);
          i_occ = bit_morton3_dec(i_any, 0);
          i_keep = int(l_bl_keep27[i_occ]);
          if i_keep == 0 {
            i_fail_b = i_b;
            i_fail_d = i_d;
            return false;
          }
          i_nmb = bit_and(i_mb, i_keep);
          if i_nmb != i_mb {
            l_cur[i_db] = float(i_nmb);
            i_mb = i_nmb;
            i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_b));
            i_dirty_col = bit_or(i_dirty_col, bit_shl(1, i_d));
            i_blr_hits += 1;
            i_any = bit_and(bit_or(i_mb, bit_or(bit_shr(i_mb, 1), bit_shr(i_mb, 2))), i_tri0);
            i_occ = bit_morton3_dec(i_any, 0);
            if int(l_bl_keep27[i_occ]) == 0 {
              i_fail_b = i_b;
              i_fail_d = i_d;
              return false;
            }
          }

          i_sm = bit_and(i_mb, int(l_bl_sing27[i_occ]));
          if i_sm != 0 {
            i_t0 = bit_and(i_sm, i_tri0);
            i_t1 = bit_and(bit_shr(i_sm, 1), i_tri0);
            i_t2 = bit_and(bit_shr(i_sm, 2), i_tri0);
            i_one = bit_and(bit_xor(i_t0, bit_xor(i_t1, i_t2)), bit_xor(bit_and(i_t0, bit_and(i_t1, i_t2)), i_tri0));
            i_hs = bit_and(bit_and(i_sm, bit_or(i_one, bit_or(bit_shl(i_one, 1), bit_shl(i_one, 2)))), bit_xor(i_ab, i_all27));
            while @bound(32) (i_hs != 0) {
              i_p = bit_ctz(i_hs);
              i_hs = bit_xor(i_hs, bit_shl(1, i_p));
              if !omega_assign(inout l_cur, in i_b, in i_p, in i_d, inout i_dirty_db, inout i_dirty_b, inout i_dirty_col, in l_peer_same, in l_peer_other) {
                i_fail_b = i_b;
                i_fail_d = i_d;
                i_fail_mask = bit_shl(1, i_p);
                return false;
              }
            }
          }
        }
      }
    }

    // 3. Only check Vertical Stacks (Col Hidden Singles + 512-LUT Stack Claim/Point) when horizontal settles
    if i_dirty_db == 0 && i_dirty_b == 0 && i_dirty_col != 0 {
      i_wd = i_dirty_col;
      i_dirty_col = 0;
      while @bound(16) (i_wd != 0) {
        i_d = bit_ctz(i_wd);
        i_wd = bit_xor(i_wd, bit_shl(1, i_d));
        i_bd = i_d * 3;
        i_m0 = int(l_cur[i_bd]);
        i_m1 = int(l_cur[i_bd + 1]);
        i_m2 = int(l_cur[i_bd + 2]);

        i_r0a = bit_and(i_m0, 511); i_r0b = bit_and(bit_shr(i_m0, 9), 511); i_r0c = bit_and(bit_shr(i_m0, 18), 511);
        i_or0 = bit_or(i_r0a, bit_or(i_r0b, i_r0c));
        i_dp0 = bit_or(bit_and(i_r0a, i_r0b), bit_and(bit_or(i_r0a, i_r0b), i_r0c));

        i_r1a = bit_and(i_m1, 511); i_r1b = bit_and(bit_shr(i_m1, 9), 511); i_r1c = bit_and(bit_shr(i_m1, 18), 511);
        i_or1 = bit_or(i_r1a, bit_or(i_r1b, i_r1c));
        i_dp1 = bit_or(bit_and(i_r1a, i_r1b), bit_and(bit_or(i_r1a, i_r1b), i_r1c));

        i_r2a = bit_and(i_m2, 511); i_r2b = bit_and(bit_shr(i_m2, 9), 511); i_r2c = bit_and(bit_shr(i_m2, 18), 511);
        i_or2 = bit_or(i_r2a, bit_or(i_r2b, i_r2c));
        i_dp2 = bit_or(bit_and(i_r2a, i_r2b), bit_and(bit_or(i_r2a, i_r2b), i_r2c));

        i_cor = bit_or(i_or0, bit_or(i_or1, i_or2));
        if i_cor != 511 {
          i_fail_d = i_d;
          return false;
        }

        // 512-LUT Vertical Stack Box-Col Pointing & Col-Box Claiming
        for i_st in 0..3 {
          i_sh = i_st * 3;
          i_occv = bit_or(
            bit_and(bit_shr(i_or0, i_sh), 7),
            bit_or(
              bit_shl(bit_and(bit_shr(i_or1, i_sh), 7), 3),
              bit_shl(bit_and(bit_shr(i_or2, i_sh), 7), 6)
            )
          );
          i_kv = int(l_bl_keep9[i_occv]);
          if i_kv == 0 {
            i_fail_d = i_d;
            return false;
          }
          if i_kv != i_occv {
            i_diff = bit_xor(i_occv, i_kv);
            for i_b in 0..3 {
              i_dm = bit_and(bit_shr(i_diff, i_b * 3), 7);
              if i_dm != 0 {
                i_cm = 0;
                if bit_and(i_dm, 1) != 0 { i_cm = bit_or(i_cm, int(l_col_mask[i_sh])); }
                if bit_and(i_dm, 2) != 0 { i_cm = bit_or(i_cm, int(l_col_mask[i_sh + 1])); }
                if bit_and(i_dm, 4) != 0 { i_cm = bit_or(i_cm, int(l_col_mask[i_sh + 2])); }
                i_oidx = i_bd + i_b;
                i_omb = int(l_cur[i_oidx]);
                i_nmb = bit_and(i_omb, bit_xor(i_cm, i_all27));
                if i_nmb != i_omb {
                  l_cur[i_oidx] = float(i_nmb);
                  i_dirty_db = bit_or(i_dirty_db, bit_shl(1, i_oidx));
                  i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_b));
                  i_dirty_col = bit_or(i_dirty_col, bit_shl(1, i_d));
                  i_blr_hits += 1;
                }
              }
            }
          }
        }

        // Parallel All-9-Columns Hidden Singles
        i_cdup = bit_or(bit_or(i_dp0, i_dp1), bit_or(i_dp2, bit_or(bit_and(i_or0, i_or1), bit_and(bit_or(i_or0, i_or1), i_or2))));
        i_cs = bit_and(i_cor, bit_xor(i_cdup, 511));
        while @bound(12) (i_cs != 0) {
          i_c = bit_ctz(i_cs);
          i_cs = bit_xor(i_cs, bit_shl(1, i_c));
          i_cmk = int(l_col_mask[i_c]);
          i_tb = 2;
          i_c0 = bit_and(int(l_cur[i_bd]), i_cmk);
          i_c1 = bit_and(int(l_cur[i_bd + 1]), i_cmk);
          i_tp = bit_ctz(bit_and(int(l_cur[i_bd + 2]), i_cmk));
          if i_c0 != 0 {
            i_tb = 0;
            i_tp = bit_ctz(i_c0);
          } else if i_c1 != 0 {
            i_tb = 1;
            i_tp = bit_ctz(i_c1);
          }
          if bit_and(int(l_cur[27 + i_tb]), bit_shl(1, i_tp)) == 0 {
            if !omega_assign(inout l_cur, in i_tb, in i_tp, in i_d, inout i_dirty_db, inout i_dirty_b, inout i_dirty_col, in l_peer_same, in l_peer_other) {
              i_fail_b = i_tb;
              i_fail_d = i_d;
              i_fail_mask = bit_shl(1, i_tp);
              return false;
            }
          }
        }
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// 4. BS9-OMEGA Solver: Strong-Link Degree + dom/wdeg + Bilocal Fallback
// ---------------------------------------------------------------------------

fn omega_fanout(
  in l_cur,
  in l_bv,
  in l_peer_same_inc,
  in l_col_mask,
  in l_p_col,
  in i_b,
  in i_p,
  in i_d,
  out i_k,
  out i_e
) -> void {
  i_pm = int(l_peer_same_inc[i_p]);
  i_cm = int(l_col_mask[int(l_p_col[i_p])]);
  i_bd = i_d * 3;
  i_tsame = bit_and(int(l_cur[i_bd + i_b]), i_pm);
  i_k = bit_popcnt(bit_and(i_tsame, int(l_bv[i_b])));
  i_e = bit_popcnt(i_tsame);
  for i_bo in 0..3 {
    if i_bo != i_b {
      i_to = bit_and(int(l_cur[i_bd + i_bo]), i_cm);
      i_k += bit_popcnt(bit_and(i_to, int(l_bv[i_bo])));
      i_e += bit_popcnt(i_to);
    }
  }
}

fn solve_bs9_omega(
  in l_clues,
  in l_row_mask,
  in l_box_mask,
  in l_col_mask,
  in l_peer_same,
  in l_peer_same_inc,
  in l_peer_other,
  in l_p_col,
  in l_bl_keep9,
  in l_bl_keep27,
  in l_bl_sing27,
  out l_sol,
  out i_guesses,
  out i_blr_hits,
  out i_wdeg_bumps
) -> bool {
  l_sol.clear();
  for i_k in 0..81 { l_sol.push(0.0); }
  i_guesses = 0;
  i_blr_hits = 0;
  i_wdeg_bumps = 0;

  l_cur[32] @stack(solver) = [];
  for i_k in 0..27 { l_cur.push(134217727.0); }
  for i_k in 27..32 { l_cur.push(0.0); }

  l_stk[2688] @stack(solver) = [];
  for i_k in 0..2688 { l_stk.push(0.0); }

  l_w_cell[81] @stack(solver) = [];
  for i_k in 0..81 { l_w_cell.push(0.0); }
  l_w_dig[9] @stack(solver) = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
  l_bv[3] @stack(solver) = [0.0, 0.0, 0.0];

  i_dirty_db = 0;
  i_dirty_b = 0;
  i_dirty_col = 0;
  for i_cell in 0..81 {
    i_cv = int(l_clues[i_cell]);
    if i_cv >= 1 && i_cv <= 9 {
      i_b = select(i_cell >= 54, 2, select(i_cell >= 27, 1, 0));
      i_p = i_cell - i_b * 27;
      if !omega_assign(inout l_cur, in i_b, in i_p, in i_cv - 1, inout i_dirty_db, inout i_dirty_b, inout i_dirty_col, in l_peer_same, in l_peer_other) {
        return false;
      }
    }
  }

  i_all27 = 134217727;
  i_sp = 0;
  b_need_prop = true;
  b_solved = false;
  i_fail_b = -1;
  i_fail_d = -1;
  i_fail_mask = 0;

  while @bound(200000) (true) {
    b_ok = true;
    if b_need_prop {
      b_ok = omega_propagate(
        inout l_cur, inout i_dirty_db, inout i_dirty_b, inout i_dirty_col,
        in l_col_mask, in l_peer_same, in l_peer_other,
        in l_bl_keep9, in l_bl_keep27, in l_bl_sing27,
        inout i_blr_hits, out i_fail_b, out i_fail_d, out i_fail_mask
      );
      if !b_ok {
        i_wdeg_bumps += 1;
        if i_fail_d >= 0 { l_w_dig[i_fail_d] = l_w_dig[i_fail_d] + 2.0; }
        if i_fail_b >= 0 && i_fail_mask != 0 {
          i_fc = i_fail_b * 27 + bit_ctz(i_fail_mask);
          l_w_cell[i_fc] = l_w_cell[i_fc] + 4.0;
        }
      }
    }

    if b_ok {
      if int(l_cur[27]) == i_all27 && int(l_cur[28]) == i_all27 && int(l_cur[29]) == i_all27 {
        b_solved = true;
        break;
      }

      // 1. Compute bivalue bitmasks for all 3 bands upfront for cross-band Strong-Link scoring
      for i_b in 0..3 {
        i_unass = bit_xor(int(l_cur[27 + i_b]), i_all27);
        if i_unass == 0 {
          l_bv[i_b] = 0.0;
        } else {
          i_s1 = 0; i_s2 = 0; i_s3 = 0;
          for i_d in 0..9 {
            i_m = int(l_cur[i_d * 3 + i_b]);
            i_s3 = bit_or(i_s3, bit_and(i_s2, i_m));
            i_s2 = bit_or(i_s2, bit_and(i_s1, i_m));
            i_s1 = bit_or(i_s1, i_m);
          }
          l_bv[i_b] = float(bit_and(bit_and(i_s2, bit_xor(i_s3, i_all27)), i_unass));
        }
      }

      i_best_type = 0; // 0=cell(bivalue), 1=bilocal house, 2=fallback MRV
      i_best_a = -1;
      i_best_b = -1;
      i_best_d1 = 0;
      i_best_d2 = 0;
      i_best_cnt = 10;
      i_best_score = -1;

      // 2. Bivalue Cells: exact cross-band Strong-Link chain degree + dom/wdeg
      for i_b in 0..3 {
        i_scan = int(l_bv[i_b]);
        while @bound(32) (i_scan != 0) {
          i_p = bit_ctz(i_scan);
          i_pbit = bit_shl(1, i_p);
          i_scan = bit_xor(i_scan, i_pbit);
          i_d1 = -1;
          i_d2 = -1;
          for i_d in 0..9 {
            if bit_and(int(l_cur[i_d * 3 + i_b]), i_pbit) != 0 {
              if i_d1 < 0 { i_d1 = i_d; }
              else { i_d2 = i_d; break; }
            }
          }
          i_k1 = 0; i_e1 = 0; i_k2 = 0; i_e2 = 0;
          omega_fanout(in l_cur, in l_bv, in l_peer_same_inc, in l_col_mask, in l_p_col, in i_b, in i_p, in i_d1, out i_k1, out i_e1);
          omega_fanout(in l_cur, in l_bv, in l_peer_same_inc, in l_col_mask, in l_p_col, in i_b, in i_p, in i_d2, out i_k2, out i_e2);
          i_km = select(i_k1 < i_k2, i_k1, i_k2);
          i_em = select(i_e1 < i_e2, i_e1, i_e2);
          i_cell = i_b * 27 + i_p;
          i_wd = (int(l_w_dig[i_d1]) + int(l_w_dig[i_d2])) * 3 + int(l_w_cell[i_cell]) * 5;
          i_sc = i_km * 20 + (i_k1 + i_k2) * 5 + i_em * 3 + (i_e1 + i_e2) + i_wd * 2;
          if i_best_cnt > 2 || i_sc > i_best_score {
            i_best_cnt = 2;
            i_best_score = i_sc;
            i_best_type = 0;
            i_best_a = i_cell;
            if (i_k1 * 4 + i_e1) >= (i_k2 * 4 + i_e2) {
              i_best_d1 = i_d1;
              i_best_d2 = i_d2;
            } else {
              i_best_d1 = i_d2;
              i_best_d2 = i_d1;
            }
          }
        }
      }

      // 3. Bilocal-House Binary Fallback when zero bivalue cells exist
      if i_best_cnt > 2 {
        for i_d in 0..9 {
          i_bd = i_d * 3;
          for i_b in 0..3 {
            i_un = bit_and(int(l_cur[i_bd + i_b]), bit_xor(int(l_cur[27 + i_b]), i_all27));
            if i_un != 0 {
              for i_h in 0..6 {
                i_hm = int(l_row_mask[select(i_h < 3, i_h, 0)]);
                if i_h >= 3 {
                  i_hm = int(l_box_mask[i_h - 3]);
                }
                i_rm = bit_and(i_un, i_hm);
                if i_rm != 0 {
                  i_r1 = bit_and(i_rm, i_rm - 1);
                  if i_r1 != 0 && bit_and(i_r1, i_r1 - 1) == 0 {
                    i_p1 = bit_ctz(i_rm);
                    i_p2 = bit_ctz(i_r1);
                    i_k1 = 0; i_e1 = 0; i_k2 = 0; i_e2 = 0;
                    omega_fanout(in l_cur, in l_bv, in l_peer_same_inc, in l_col_mask, in l_p_col, in i_b, in i_p1, in i_d, out i_k1, out i_e1);
                    omega_fanout(in l_cur, in l_bv, in l_peer_same_inc, in l_col_mask, in l_p_col, in i_b, in i_p2, in i_d, out i_k2, out i_e2);
                    i_km = select(i_k1 < i_k2, i_k1, i_k2);
                    i_em = select(i_e1 < i_e2, i_e1, i_e2);
                    i_sc = i_km * 20 + (i_k1 + i_k2) * 5 + i_em * 3 + (i_e1 + i_e2) + int(l_w_dig[i_d]) * 12;
                    if i_best_cnt > 2 || i_sc > i_best_score {
                      i_best_cnt = 2;
                      i_best_score = i_sc;
                      i_best_type = 1;
                      i_best_d1 = i_d;
                      i_c1 = i_b * 27 + i_p1;
                      i_c2 = i_b * 27 + i_p2;
                      if (i_k1 * 4 + i_e1) >= (i_k2 * 4 + i_e2) {
                        i_best_a = i_c1;
                        i_best_b = i_c2;
                      } else {
                        i_best_a = i_c2;
                        i_best_b = i_c1;
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }

      // 4. Fallback 3+ candidate MRV cell scan
      if i_best_cnt > 2 {
        for i_b in 0..3 {
          i_scan = bit_xor(int(l_cur[27 + i_b]), i_all27);
          while @bound(32) (i_scan != 0) {
            i_p = bit_ctz(i_scan);
            i_pbit = bit_shl(1, i_p);
            i_scan = bit_xor(i_scan, i_pbit);
            i_cnt = 0;
            for i_d in 0..9 {
              if bit_and(int(l_cur[i_d * 3 + i_b]), i_pbit) != 0 { i_cnt += 1; }
            }
            if i_cnt < i_best_cnt {
              i_best_cnt = i_cnt;
              i_best_type = 2;
              i_best_a = i_b * 27 + i_p;
            }
          }
        }
      }

      if i_best_a >= 0 && i_best_cnt >= 2 {
        i_bb = select(i_best_a >= 54, 2, select(i_best_a >= 27, 1, 0));
        i_bp = i_best_a - i_bb * 27;
        if i_best_type == 0 {
          if i_sp < 83 {
            i_off = i_sp * 32;
            for i_k in 0..30 { l_stk[i_off + i_k] = l_cur[i_k]; }
            l_stk[i_off + 30] = float(i_best_a);
            l_stk[i_off + 31] = float(bit_shl(1, i_best_d2));
            i_sp += 1;
          }
          i_guesses += 1;
          i_dirty_db = 0; i_dirty_b = 0; i_dirty_col = 0;
          b_ok = omega_assign(inout l_cur, in i_bb, in i_bp, in i_best_d1, inout i_dirty_db, inout i_dirty_b, inout i_dirty_col, in l_peer_same, in l_peer_other);
          b_need_prop = b_ok;
        } else if i_best_type == 1 {
          if i_sp < 83 {
            i_off = i_sp * 32;
            for i_k in 0..30 { l_stk[i_off + i_k] = l_cur[i_k]; }
            l_stk[i_off + 30] = float(-1 - i_best_b);
            l_stk[i_off + 31] = float(i_best_d1);
            i_sp += 1;
          }
          i_guesses += 1;
          i_dirty_db = 0; i_dirty_b = 0; i_dirty_col = 0;
          b_ok = omega_assign(inout l_cur, in i_bb, in i_bp, in i_best_d1, inout i_dirty_db, inout i_dirty_b, inout i_dirty_col, in l_peer_same, in l_peer_other);
          b_need_prop = b_ok;
        } else {
          i_bpbit = bit_shl(1, i_bp);
          i_dmask = 0;
          for i_d in 0..9 {
            if bit_and(int(l_cur[i_d * 3 + i_bb]), i_bpbit) != 0 {
              i_dmask = bit_or(i_dmask, bit_shl(1, i_d));
            }
          }
          i_first_d = bit_ctz(i_dmask);
          i_rem_mask = bit_xor(i_dmask, bit_shl(1, i_first_d));
          if i_sp < 83 {
            i_off = i_sp * 32;
            for i_k in 0..30 { l_stk[i_off + i_k] = l_cur[i_k]; }
            l_stk[i_off + 30] = float(i_best_a);
            l_stk[i_off + 31] = float(i_rem_mask);
            i_sp += 1;
          }
          i_guesses += 1;
          i_dirty_db = 0; i_dirty_b = 0; i_dirty_col = 0;
          b_ok = omega_assign(inout l_cur, in i_bb, in i_bp, in i_first_d, inout i_dirty_db, inout i_dirty_b, inout i_dirty_col, in l_peer_same, in l_peer_other);
          b_need_prop = b_ok;
        }
      } else {
        b_ok = false;
      }
    }

    if !b_ok {
      if i_sp <= 0 { break; }
      i_sp -= 1;
      i_off = i_sp * 32;
      for i_k in 0..30 { l_cur[i_k] = l_stk[i_off + i_k]; }
      i_bcell = int(l_stk[i_off + 30]);
      i_rm = int(l_stk[i_off + 31]);
      i_rcell = i_bcell;
      i_next_d = i_rm;
      if i_bcell >= 0 {
        i_next_d = bit_ctz(i_rm);
        i_rm2 = bit_xor(i_rm, bit_shl(1, i_next_d));
        if i_rm2 != 0 {
          l_stk[i_off + 31] = float(i_rm2);
          i_sp += 1;
        }
      } else {
        i_rcell = -1 - i_bcell;
      }
      i_bb = select(i_rcell >= 54, 2, select(i_rcell >= 27, 1, 0));
      i_bp = i_rcell - i_bb * 27;
      i_guesses += 1;
      i_dirty_db = 0; i_dirty_b = 0; i_dirty_col = 0;
      b_need_prop = omega_assign(inout l_cur, in i_bb, in i_bp, in i_next_d, inout i_dirty_db, inout i_dirty_b, inout i_dirty_col, in l_peer_same, in l_peer_other);
    }
  }

  if b_solved {
    for i_b in 0..3 {
      for i_p in 0..27 {
        i_pbit = bit_shl(1, i_p);
        for i_d in 0..9 {
          if bit_and(int(l_cur[i_d * 3 + i_b]), i_pbit) != 0 {
            l_sol[i_b * 27 + i_p] = float(i_d + 1);
            break;
          }
        }
      }
    }
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// 5. Reference Solvers: BS9-HYPER v1 & Textbook 81-Cell MRV Baseline
// ---------------------------------------------------------------------------

fn v1_assign(inout l_cur, in i_b, in i_p, in i_d, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other) -> bool {
  i_bit = bit_shl(1, i_p);
  i_idx = i_d * 3 + i_b;
  i_cm = int(l_cur[i_idx]);
  if bit_and(i_cm, i_bit) == 0 { return false; }
  i_ab = int(l_cur[27 + i_b]);
  if bit_and(i_ab, i_bit) != 0 { return true; }
  l_cur[27 + i_b] = float(bit_or(i_ab, i_bit));
  i_new_m = bit_or(bit_and(i_cm, int(l_peer_same[i_p])), i_bit);
  if i_new_m != i_cm {
    l_cur[i_idx] = float(i_new_m);
    i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_b));
    i_dirty_d = bit_or(i_dirty_d, bit_shl(1, i_d));
  }
  i_omask = int(l_peer_other[i_p]);
  for i_bo in 0..3 {
    if i_bo != i_b {
      i_oidx = i_d * 3 + i_bo;
      i_om = int(l_cur[i_oidx]);
      i_om2 = bit_and(i_om, i_omask);
      if i_om2 != i_om {
        l_cur[i_oidx] = float(i_om2);
        i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_bo));
        i_dirty_d = bit_or(i_dirty_d, bit_shl(1, i_d));
      }
    }
  }
  for i_d2 in 0..9 {
    if i_d2 != i_d {
      i_didx = i_d2 * 3 + i_b;
      i_dm = int(l_cur[i_didx]);
      if bit_and(i_dm, i_bit) != 0 {
        l_cur[i_didx] = float(bit_xor(i_dm, i_bit));
        i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_b));
        i_dirty_d = bit_or(i_dirty_d, bit_shl(1, i_d2));
      }
    }
  }
  return true;
}

fn v1_propagate(inout l_cur, inout i_dirty_d, inout i_dirty_b, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_other) -> bool {
  i_all27 = 134217727;
  i_blr_dirty = 0;
  while @bound(512) (i_dirty_b != 0 || i_dirty_d != 0 || i_blr_dirty != 0) {
    while @bound(512) (i_dirty_b != 0 || i_dirty_d != 0) {
      if i_dirty_b != 0 {
        for i_b in 0..3 {
          i_bb = bit_shl(1, i_b);
          if bit_and(i_dirty_b, i_bb) != 0 {
            i_dirty_b = bit_xor(i_dirty_b, i_bb);
            i_s1 = 0; i_s2 = 0;
            for i_d in 0..9 {
              i_m = int(l_cur[i_d * 3 + i_b]);
              i_s2 = bit_or(i_s2, bit_and(i_s1, i_m));
              i_s1 = bit_or(i_s1, i_m);
            }
            if i_s1 != i_all27 { return false; }
            i_unass = bit_xor(int(l_cur[27 + i_b]), i_all27);
            i_ns = bit_and(bit_and(i_s1, bit_xor(i_s2, i_all27)), i_unass);
            while @bound(32) (i_ns != 0) {
              i_p = bit_ctz(i_ns); i_pbit = bit_shl(1, i_p); i_ns = bit_xor(i_ns, i_pbit);
              i_fd = -1;
              for i_d in 0..9 { if bit_and(int(l_cur[i_d * 3 + i_b]), i_pbit) != 0 { i_fd = i_d; break; } }
              if i_fd < 0 || !v1_assign(inout l_cur, in i_b, in i_p, in i_fd, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other) { return false; }
            }
          }
        }
      }
      if i_dirty_d != 0 {
        i_blr_dirty = bit_or(i_blr_dirty, i_dirty_d);
        i_work_d = i_dirty_d;
        i_dirty_d = 0;
        while @bound(16) (i_work_d != 0) {
          i_d = bit_ctz(i_work_d); i_work_d = bit_xor(i_work_d, bit_shl(1, i_d));
          i_done_bands = 0;
          for i_b in 0..3 {
            i_mb = int(l_cur[i_d * 3 + i_b]); i_ab = int(l_cur[27 + i_b]);
            if bit_and(i_mb, bit_xor(i_ab, i_all27)) == 0 {
              if bit_popcnt(i_mb) != 3 { return false; }
              i_done_bands += 1;
            } else {
              for i_lr in 0..3 {
                i_rm = bit_and(bit_shr(i_mb, i_lr * 9), 511);
                if i_rm == 0 { return false; }
                if bit_and(i_rm, i_rm - 1) == 0 {
                  i_pr = i_lr * 9 + bit_ctz(i_rm);
                  if bit_and(i_ab, bit_shl(1, i_pr)) == 0 {
                    if !v1_assign(inout l_cur, in i_b, in i_pr, in i_d, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other) { return false; }
                    i_mb = int(l_cur[i_d * 3 + i_b]); i_ab = int(l_cur[27 + i_b]);
                  }
                }
              }
              i_r0 = bit_and(i_mb, 511); i_r1 = bit_and(bit_shr(i_mb, 9), 511); i_r2 = bit_and(bit_shr(i_mb, 18), 511);
              for i_bx in 0..3 {
                i_sh = i_bx * 3;
                i_box9 = bit_or(bit_and(bit_shr(i_r0, i_sh), 7), bit_or(bit_shl(bit_and(bit_shr(i_r1, i_sh), 7), 3), bit_shl(bit_and(bit_shr(i_r2, i_sh), 7), 6)));
                if i_box9 == 0 { return false; }
                if bit_and(i_box9, i_box9 - 1) == 0 {
                  i_id9 = bit_ctz(i_box9);
                  i_lr = select(i_id9 >= 6, 2, select(i_id9 >= 3, 1, 0));
                  i_pb = i_lr * 9 + i_bx * 3 + (i_id9 - i_lr * 3);
                  if bit_and(i_ab, bit_shl(1, i_pb)) == 0 {
                    if !v1_assign(inout l_cur, in i_b, in i_pb, in i_d, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other) { return false; }
                    i_mb = int(l_cur[i_d * 3 + i_b]); i_ab = int(l_cur[27 + i_b]);
                    i_r0 = bit_and(i_mb, 511); i_r1 = bit_and(bit_shr(i_mb, 9), 511); i_r2 = bit_and(bit_shr(i_mb, 18), 511);
                  }
                }
              }
            }
          }
          if i_done_bands < 3 {
            i_m0 = int(l_cur[i_d * 3]); i_m1 = int(l_cur[i_d * 3 + 1]); i_m2 = int(l_cur[i_d * 3 + 2]);
            i_r0a = bit_and(i_m0, 511); i_r0b = bit_and(bit_shr(i_m0, 9), 511); i_r0c = bit_and(bit_shr(i_m0, 18), 511);
            i_or0 = bit_or(i_r0a, bit_or(i_r0b, i_r0c)); i_dp0 = bit_or(bit_and(i_r0a, i_r0b), bit_and(bit_or(i_r0a, i_r0b), i_r0c));
            i_r1a = bit_and(i_m1, 511); i_r1b = bit_and(bit_shr(i_m1, 9), 511); i_r1c = bit_and(bit_shr(i_m1, 18), 511);
            i_or1 = bit_or(i_r1a, bit_or(i_r1b, i_r1c)); i_dp1 = bit_or(bit_and(i_r1a, i_r1b), bit_and(bit_or(i_r1a, i_r1b), i_r1c));
            i_r2a = bit_and(i_m2, 511); i_r2b = bit_and(bit_shr(i_m2, 9), 511); i_r2c = bit_and(bit_shr(i_m2, 18), 511);
            i_or2 = bit_or(i_r2a, bit_or(i_r2b, i_r2c)); i_dp2 = bit_or(bit_and(i_r2a, i_r2b), bit_and(bit_or(i_r2a, i_r2b), i_r2c));
            i_cor = bit_or(i_or0, bit_or(i_or1, i_or2));
            if i_cor != 511 { return false; }
            i_cdup = bit_or(bit_or(i_dp0, i_dp1), bit_or(i_dp2, bit_or(bit_and(i_or0, i_or1), bit_and(bit_or(i_or0, i_or1), i_or2))));
            i_cs = bit_and(i_cor, bit_xor(i_cdup, 511));
            while @bound(12) (i_cs != 0) {
              i_c = bit_ctz(i_cs); i_cs = bit_xor(i_cs, bit_shl(1, i_c)); i_cmk = int(l_col_mask[i_c]);
              i_c0 = bit_and(int(l_cur[i_d * 3]), i_cmk); i_c1 = bit_and(int(l_cur[i_d * 3 + 1]), i_cmk);
              i_tb = 2; i_tp = bit_ctz(bit_and(int(l_cur[i_d * 3 + 2]), i_cmk));
              if i_c0 != 0 { i_tb = 0; i_tp = bit_ctz(i_c0); }
              else if i_c1 != 0 { i_tb = 1; i_tp = bit_ctz(i_c1); }
              if bit_and(int(l_cur[27 + i_tb]), bit_shl(1, i_tp)) == 0 {
                if !v1_assign(inout l_cur, in i_tb, in i_tp, in i_d, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other) { return false; }
              }
            }
          }
        }
      }
    }
    if i_blr_dirty != 0 {
      i_d = bit_ctz(i_blr_dirty); i_dbit = bit_shl(1, i_d); i_blr_dirty = bit_xor(i_blr_dirty, i_dbit);
      for i_b in 0..3 {
        i_mb = int(l_cur[i_d * 3 + i_b]); i_ab = int(l_cur[27 + i_b]);
        if bit_and(i_mb, bit_xor(i_ab, i_all27)) != 0 {
          for i_lr in 0..3 {
            i_rm = bit_and(bit_shr(i_mb, i_lr * 9), 511);
            if bit_and(i_rm, i_rm - 1) != 0 {
              i_bm = select(bit_and(i_rm, 7) != 0, 1, 0) + select(bit_and(i_rm, 56) != 0, 2, 0) + select(bit_and(i_rm, 448) != 0, 4, 0);
              if i_bm == 1 || i_bm == 2 || i_bm == 4 {
                i_bx = bit_ctz(i_bm);
                i_clr = bit_and(int(l_box_mask[i_bx]), bit_xor(int(l_row_mask[i_lr]), i_all27));
                i_nmb = bit_and(i_mb, bit_xor(i_clr, i_all27));
                if i_nmb != i_mb {
                  i_mb = i_nmb; l_cur[i_d * 3 + i_b] = float(i_nmb);
                  i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_b)); i_dirty_d = bit_or(i_dirty_d, i_dbit); i_blr_dirty = bit_or(i_blr_dirty, i_dbit);
                }
              }
            }
          }
          i_r0 = bit_and(i_mb, 511); i_r1 = bit_and(bit_shr(i_mb, 9), 511); i_r2 = bit_and(bit_shr(i_mb, 18), 511);
          for i_bx in 0..3 {
            i_mr0 = bit_and(bit_shr(i_r0, i_bx * 3), 7); i_mr1 = bit_and(bit_shr(i_r1, i_bx * 3), 7); i_mr2 = bit_and(bit_shr(i_r2, i_bx * 3), 7);
            i_rml = select(i_mr0 != 0, 1, 0) + select(i_mr1 != 0, 2, 0) + select(i_mr2 != 0, 4, 0);
            if i_rml == 1 || i_rml == 2 || i_rml == 4 {
              i_lr = bit_ctz(i_rml);
              i_clr = bit_and(int(l_row_mask[i_lr]), bit_xor(int(l_box_mask[i_bx]), i_all27));
              i_cmb = int(l_cur[i_d * 3 + i_b]); i_nmb = bit_and(i_cmb, bit_xor(i_clr, i_all27));
              if i_nmb != i_cmb {
                l_cur[i_d * 3 + i_b] = float(i_nmb);
                i_r0 = bit_and(i_nmb, 511); i_r1 = bit_and(bit_shr(i_nmb, 9), 511); i_r2 = bit_and(bit_shr(i_nmb, 18), 511);
                i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_b)); i_dirty_d = bit_or(i_dirty_d, i_dbit); i_blr_dirty = bit_or(i_blr_dirty, i_dbit);
              }
            }
            i_mc = bit_or(i_mr0, bit_or(i_mr1, i_mr2));
            if i_mc != 0 && bit_and(i_mc, i_mc - 1) == 0 {
              i_cmask_inv = bit_xor(int(l_col_mask[i_bx * 3 + bit_ctz(i_mc)]), i_all27);
              for i_bo in 0..3 {
                if i_bo != i_b {
                  i_cmb = int(l_cur[i_d * 3 + i_bo]); i_nmb = bit_and(i_cmb, i_cmask_inv);
                  if i_nmb != i_cmb {
                    l_cur[i_d * 3 + i_bo] = float(i_nmb);
                    i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_bo)); i_dirty_d = bit_or(i_dirty_d, i_dbit); i_blr_dirty = bit_or(i_blr_dirty, i_dbit);
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  return true;
}

fn solve_bs9_v1(in l_clues, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_other, out l_sol, out i_guesses) -> bool {
  l_sol.clear();
  for i_k in 0..81 { l_sol.push(0.0); }
  i_guesses = 0;
  l_cur[32] @stack(work) = [];
  for i_k in 0..27 { l_cur.push(134217727.0); }
  for i_k in 27..32 { l_cur.push(0.0); }
  l_stk[2688] @stack(work) = [];
  for i_k in 0..2688 { l_stk.push(0.0); }
  i_dirty_d = 0; i_dirty_b = 0;
  for i_cell in 0..81 {
    i_cv = int(l_clues[i_cell]);
    if i_cv >= 1 && i_cv <= 9 {
      i_b = select(i_cell >= 54, 2, select(i_cell >= 27, 1, 0));
      if !v1_assign(inout l_cur, in i_b, in i_cell - i_b * 27, in i_cv - 1, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other) { return false; }
    }
  }
  i_all27 = 134217727; i_sp = 0; b_need_prop = true; b_solved = false;
  while @bound(200000) (true) {
    b_ok = true;
    if b_need_prop { b_ok = v1_propagate(inout l_cur, inout i_dirty_d, inout i_dirty_b, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_other); }
    if b_ok {
      if int(l_cur[27]) == i_all27 && int(l_cur[28]) == i_all27 && int(l_cur[29]) == i_all27 { b_solved = true; break; }
      i_best_cell = -1; i_best_cnt = 10; i_best_score = -1;
      for i_b in 0..3 {
        i_unass = bit_xor(int(l_cur[27 + i_b]), i_all27);
        if i_unass != 0 {
          i_s1 = 0; i_s2 = 0; i_s3 = 0;
          for i_d in 0..9 {
            i_m = int(l_cur[i_d * 3 + i_b]); i_s3 = bit_or(i_s3, bit_and(i_s2, i_m)); i_s2 = bit_or(i_s2, bit_and(i_s1, i_m)); i_s1 = bit_or(i_s1, i_m);
          }
          i_bv = bit_and(bit_and(i_s2, bit_xor(i_s3, i_all27)), i_unass);
          if i_bv != 0 {
            i_scan = i_bv;
            while @bound(32) (i_scan != 0) {
              i_p = bit_ctz(i_scan); i_scan = bit_xor(i_scan, bit_shl(1, i_p));
              i_lr = select(i_p >= 18, 2, select(i_p >= 9, 1, 0));
              i_remc = i_p - i_lr * 9;
              i_lbx = select(i_remc >= 6, 2, select(i_remc >= 3, 1, 0));
              i_peers = bit_or(int(l_row_mask[i_lr]), int(l_box_mask[i_lbx]));
              i_sc = bit_popcnt(bit_and(i_peers, i_bv)) * 4 + bit_popcnt(bit_and(i_peers, int(l_cur[27 + i_b])));
              if i_best_cnt > 2 || i_sc > i_best_score { i_best_cnt = 2; i_best_score = i_sc; i_best_cell = i_b * 27 + i_p; }
            }
          } else if i_best_cnt > 2 {
            i_scan = i_unass;
            while @bound(32) (i_scan != 0) {
              i_p = bit_ctz(i_scan); i_pbit = bit_shl(1, i_p); i_scan = bit_xor(i_scan, i_pbit);
              i_cnt = 0;
              for i_d in 0..9 { if bit_and(int(l_cur[i_d * 3 + i_b]), i_pbit) != 0 { i_cnt += 1; } }
              if i_cnt < i_best_cnt { i_best_cnt = i_cnt; i_best_cell = i_b * 27 + i_p; }
            }
          }
        }
      }
      if i_best_cell >= 0 && i_best_cnt >= 2 {
        i_bb = select(i_best_cell >= 54, 2, select(i_best_cell >= 27, 1, 0));
        i_bp = i_best_cell - i_bb * 27; i_bpbit = bit_shl(1, i_bp);
        i_dmask = 0;
        for i_d in 0..9 { if bit_and(int(l_cur[i_d * 3 + i_bb]), i_bpbit) != 0 { i_dmask = bit_or(i_dmask, bit_shl(1, i_d)); } }
        i_first_d = bit_ctz(i_dmask); i_rem_mask = bit_xor(i_dmask, bit_shl(1, i_first_d));
        if i_sp < 83 {
          i_off = i_sp * 32;
          for i_k in 0..30 { l_stk[i_off + i_k] = l_cur[i_k]; }
          l_stk[i_off + 30] = float(i_best_cell); l_stk[i_off + 31] = float(i_rem_mask); i_sp += 1;
        }
        i_guesses += 1; i_dirty_d = 0; i_dirty_b = 0;
        b_ok = v1_assign(inout l_cur, in i_bb, in i_bp, in i_first_d, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other);
        b_need_prop = b_ok;
      } else { b_ok = false; }
    }
    if !b_ok {
      if i_sp <= 0 { break; }
      i_sp -= 1; i_off = i_sp * 32;
      for i_k in 0..30 { l_cur[i_k] = l_stk[i_off + i_k]; }
      i_bcell = int(l_stk[i_off + 30]); i_rm = int(l_stk[i_off + 31]);
      i_next_d = bit_ctz(i_rm); i_rm2 = bit_xor(i_rm, bit_shl(1, i_next_d));
      if i_rm2 != 0 { l_stk[i_off + 31] = float(i_rm2); i_sp += 1; }
      i_bb = select(i_bcell >= 54, 2, select(i_bcell >= 27, 1, 0));
      i_bp = i_bcell - i_bb * 27; i_guesses += 1; i_dirty_d = 0; i_dirty_b = 0;
      b_need_prop = v1_assign(inout l_cur, in i_bb, in i_bp, in i_next_d, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other);
    }
  }
  if b_solved {
    for i_b in 0..3 {
      for i_p in 0..27 {
        i_pbit = bit_shl(1, i_p);
        for i_d in 0..9 { if bit_and(int(l_cur[i_d * 3 + i_b]), i_pbit) != 0 { l_sol[i_b * 27 + i_p] = float(i_d + 1); break; } }
      }
    }
    return true;
  }
  return false;
}

fn solve_baseline_mrv(in l_clues, out l_sol, out i_nodes) -> bool {
  l_sol.clear();
  for i_k in 0..81 { l_sol.push(0.0); }
  i_nodes = 0;
  l_cur[110] @stack(work) = [];
  for i_k in 0..81 { l_cur.push(0.0); }
  for i_k in 81..110 { l_cur.push(0.0); }
  for i_k in 81..108 { l_cur[i_k] = 511.0; }
  for i_c in 0..81 {
    i_v = int(l_clues[i_c]);
    if i_v >= 1 && i_v <= 9 {
      i_r = int(i_c / 9); i_col = i_c - i_r * 9; i_bx = int(i_r / 3) * 3 + int(i_col / 3); i_bit = bit_shl(1, i_v - 1);
      i_avail = bit_and(int(l_cur[81 + i_r]), bit_and(int(l_cur[90 + i_col]), int(l_cur[99 + i_bx])));
      if bit_and(i_avail, i_bit) == 0 { return false; }
      l_cur[i_c] = float(i_v);
      l_cur[81 + i_r] = float(bit_xor(int(l_cur[81 + i_r]), i_bit));
      l_cur[90 + i_col] = float(bit_xor(int(l_cur[90 + i_col]), i_bit));
      l_cur[99 + i_bx] = float(bit_xor(int(l_cur[99 + i_bx]), i_bit));
    }
  }
  l_stk[9240] @stack(work) = [];
  for i_k in 0..9240 { l_stk.push(0.0); }
  i_sp = 0; b_solved = false;
  while @bound(800000) (true) {
    i_best_c = -1; i_best_m = 0; i_best_cnt = 10;
    for i_c in 0..81 {
      if int(l_cur[i_c]) == 0 {
        i_r = int(i_c / 9); i_col = i_c - i_r * 9; i_bx = int(i_r / 3) * 3 + int(i_col / 3);
        i_av = bit_and(int(l_cur[81 + i_r]), bit_and(int(l_cur[90 + i_col]), int(l_cur[99 + i_bx])));
        i_cnt = bit_popcnt(i_av);
        if i_cnt < i_best_cnt { i_best_cnt = i_cnt; i_best_c = i_c; i_best_m = i_av; if i_cnt <= 1 { break; } }
      }
    }
    if i_best_c < 0 { b_solved = true; break; }
    if i_best_cnt == 0 {
      if i_sp <= 0 { break; }
      i_sp -= 1; i_off = i_sp * 110;
      for i_k in 0..108 { l_cur[i_k] = l_stk[i_off + i_k]; }
      i_bc = int(l_stk[i_off + 108]); i_rm = int(l_stk[i_off + 109]);
      i_d = bit_ctz(i_rm); i_rm2 = bit_xor(i_rm, bit_shl(1, i_d));
      if i_rm2 != 0 { l_stk[i_off + 109] = float(i_rm2); i_sp += 1; }
      i_r = int(i_bc / 9); i_col = i_bc - i_r * 9; i_bx = int(i_r / 3) * 3 + int(i_col / 3); i_bit = bit_shl(1, i_d);
      l_cur[i_bc] = float(i_d + 1);
      l_cur[81 + i_r] = float(bit_xor(int(l_cur[81 + i_r]), i_bit));
      l_cur[90 + i_col] = float(bit_xor(int(l_cur[90 + i_col]), i_bit));
      l_cur[99 + i_bx] = float(bit_xor(int(l_cur[99 + i_bx]), i_bit));
      i_nodes += 1;
    } else {
      i_d = bit_ctz(i_best_m); i_rm = bit_xor(i_best_m, bit_shl(1, i_d));
      if i_rm != 0 && i_sp < 83 {
        i_off = i_sp * 110;
        for i_k in 0..108 { l_stk[i_off + i_k] = l_cur[i_k]; }
        l_stk[i_off + 108] = float(i_best_c); l_stk[i_off + 109] = float(i_rm); i_sp += 1;
      }
      i_r = int(i_best_c / 9); i_col = i_best_c - i_r * 9; i_bx = int(i_r / 3) * 3 + int(i_col / 3); i_bit = bit_shl(1, i_d);
      l_cur[i_best_c] = float(i_d + 1);
      l_cur[81 + i_r] = float(bit_xor(int(l_cur[81 + i_r]), i_bit));
      l_cur[90 + i_col] = float(bit_xor(int(l_cur[90 + i_col]), i_bit));
      l_cur[99 + i_bx] = float(bit_xor(int(l_cur[99 + i_bx]), i_bit));
      i_nodes += 1;
    }
  }
  if b_solved { for i_k in 0..81 { l_sol[i_k] = l_cur[i_k]; } return true; }
  return false;
}

// ---------------------------------------------------------------------------
// 6. Branchless @gpu Shader Rendering Turbo OMEGA Backdrop & BMP Preview
// ---------------------------------------------------------------------------

@gpu(16, 16) @budget(mem: 64KB, cache: 4KB, call: 4KB)
functio render_omega_bg(in i_gx, in i_gy, out g_fb, in l_cfg) -> void {
  f_w = max(l_cfg[0], 1.0);
  f_h = max(l_cfg[1], 1.0);
  f_u = float(i_gx) / f_w;
  f_v = float(i_gy) / f_h;
  f_time = l_cfg[2];
  f_spd = clamp(l_cfg[3] / 12.0, 0.1, 1.0);

  w_bg = mix(vec3(0.036, 0.030, 0.088), vec3(0.020, 0.072, 0.098), f_u * 0.5 + (1.0 - f_v) * 0.5);
  f_wave = 0.5 + 0.5 * sin(f_u * 9.0 - f_v * 6.0 + f_time * 1.4);
  w_bg = w_bg + vec3(0.014, 0.026, 0.020) * f_wave;

  f_gx0 = 0.04; f_gy0 = 0.14; f_gsz = 0.42;
  f_lx = (f_u - f_gx0) / f_gsz;
  f_ly = (f_v - f_gy0) / f_gsz;
  f_in_box = select(f_lx >= 0.0 && f_lx <= 1.0 && f_ly >= 0.0 && f_ly <= 1.0, 1.0, 0.0);
  f_cell_x = fract(f_lx * 9.0);
  f_cell_y = fract(f_ly * 9.0);
  f_box_x = fract(f_lx * 3.0);
  f_box_y = fract(f_ly * 3.0);
  f_thin = max(select(f_cell_x < 0.06 || f_cell_x > 0.94, 1.0, 0.0), select(f_cell_y < 0.06 || f_cell_y > 0.94, 1.0, 0.0));
  f_thick = max(select(f_box_x < 0.045 || f_box_x > 0.955, 1.0, 0.0), select(f_box_y < 0.045 || f_box_y > 0.955, 1.0, 0.0));
  w_board = mix(vec3(0.070, 0.068, 0.145), vec3(0.11, 0.24, 0.34), f_thin * 0.55);
  w_board = mix(w_board, vec3(0.32, 0.96, 0.72), f_thick * 0.9);

  f_bx = (f_u - 0.52) / 0.43;
  f_by = (f_v - 0.18) / 0.66;
  f_in_bars = select(f_bx >= 0.0 && f_bx <= 1.0 && f_by >= 0.0 && f_by <= 1.0, 1.0, 0.0);
  f_lane = floor(clamp(f_by, 0.0, 0.999) * 8.0);
  f_ly_bar = fract(clamp(f_by, 0.0, 0.999) * 8.0);
  f_fill = select(f_bx < clamp(0.45 + 0.06 * f_lane, 0.1, 0.98) * f_spd && f_ly_bar > 0.22 && f_ly_bar < 0.78, 1.0, 0.0);
  w_bar_col = mix(vec3(0.28, 0.96, 0.72), vec3(0.98, 0.75, 0.28), f_lane / 7.0);

  w_col = mix(w_bg, w_board, f_in_box);
  w_col = mix(w_col, w_bar_col, f_in_bars * f_fill * 0.85);
  w_col = clamp(w_col, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0));
  g_fb.set(i_gx, i_gy, rgba(w_col.x, w_col.y, w_col.z, 1.0));
}

// ---------------------------------------------------------------------------
// 7. Smoke Suite Runner & Interactive 1280x720 Desktop App
// ---------------------------------------------------------------------------

fn run_smoke_suite(
  in l_row_mask,
  in l_box_mask,
  in l_col_mask,
  in l_peer_same,
  in l_peer_same_inc,
  in l_peer_other,
  in l_p_col,
  in l_bl_keep9,
  in l_bl_keep27,
  in l_bl_sing27
) -> i64 {
  l_clues[84] @stack(work) = [];
  l_sol_o[84] @stack(work) = [];
  l_sol_1[84] @stack(work) = [];
  l_sol_b[84] @stack(work) = [];

  f_tot_o = 0.0;
  f_tot_v1 = 0.0;
  f_tot_base = 0.0;
  i_tot_og = 0;
  i_tot_v1g = 0;
  i_tot_bn = 0;
  b_all_ok = true;

  for i_p in 0..8 {
    parse_clues(in get_preset_puzzle(in i_p), out l_clues);
    i_og = 0; i_ob = 0; i_ow = 0; i_v1g = 0; i_bn = 0;

    i_reps = 200;
    b_o = false;
    f_t0 = clock_ms();
    for i_rep in 0..i_reps {
      b_o = solve_bs9_omega(in l_clues, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_same_inc, in l_peer_other, in l_p_col, in l_bl_keep9, in l_bl_keep27, in l_bl_sing27, out l_sol_o, out i_og, out i_ob, out i_ow);
    }
    f_t1 = clock_ms();
    f_o_us = ((f_t1 - f_t0) * 1000.0) / float(i_reps);

    f_v0 = clock_ms();
    for i_rep in 0..i_reps {
      b_v1 = solve_bs9_v1(in l_clues, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_other, out l_sol_1, out i_v1g);
    }
    f_v1 = clock_ms();
    f_v1_us = ((f_v1 - f_v0) * 1000.0) / float(i_reps);

    i_breps = select(i_p == 6, 40, i_reps);
    f_b0 = clock_ms();
    for i_rep in 0..i_breps {
      b_b = solve_baseline_mrv(in l_clues, out l_sol_b, out i_bn);
    }
    f_b1 = clock_ms();
    f_b_us = ((f_b1 - f_b0) * 1000.0) / float(i_breps);

    b_ok = b_o && validate_sudoku_solution(in l_clues, in l_sol_o) && validate_sudoku_solution(in l_clues, in l_sol_1) && validate_sudoku_solution(in l_clues, in l_sol_b);
    if !b_ok { b_all_ok = false; }

    f_tot_o += f_o_us;
    f_tot_v1 += f_v1_us;
    f_tot_base += f_b_us;
    i_tot_og += i_og;
    i_tot_v1g += i_v1g;
    i_tot_bn += i_bn;

    f_vs_v1 = f_v1_us / max(f_o_us, 0.05);
    f_vs_b = f_b_us / max(f_o_us, 0.05);
    print("PUZZLE[" + str(i_p) + "] " + get_preset_name(in i_p) + ": VALID=" + select(b_ok, "OK", "FAIL") + " OMEGA_us=" + ui.fmt_fixed2(in f_o_us) + " V1_us=" + ui.fmt_fixed2(in f_v1_us) + " BASE_us=" + ui.fmt_fixed2(in f_b_us) + " VS_V1=" + ui.fmt_fixed2(in f_vs_v1) + "x VS_BASE=" + ui.fmt_fixed2(in f_vs_b) + "x g=" + str(i_og) + " v1_g=" + str(i_v1g) + " blr=" + str(i_ob));
  }

  f_avg_v1 = f_tot_v1 / max(f_tot_o, 0.1);
  f_avg_b = f_tot_base / max(f_tot_o, 0.1);
  i_rw = 640; i_rh = 360;
  g_fb @stack(fb) = img(i_rw, i_rh);
  l_cfg[8] @stack(work) = [float(i_rw), float(i_rh), 1.0, f_avg_v1 * 3.0, 0.0, 0.0, 0.0, 0.0];
  dispatch(render_omega_bg, i_rw, i_rh, out g_fb, in l_cfg);
  g_fb.save_bmp("examples/sudoku_bs9_omega_preview.bmp");

  print("ALL_8_VALID=" + select(b_all_ok, "OK", "FAIL") + " TOTAL_OMEGA_us=" + ui.fmt_fixed2(in f_tot_o) + " TOTAL_V1_us=" + ui.fmt_fixed2(in f_tot_v1) + " TOTAL_BASE_us=" + ui.fmt_fixed2(in f_tot_base) + " SPEEDUP_VS_V1=" + ui.fmt_fixed2(in f_avg_v1) + "x SPEEDUP_VS_BASE=" + ui.fmt_fixed2(in f_avg_b) + "x g_omega=" + str(i_tot_og) + " g_v1=" + str(i_tot_v1g) + " base_nodes=" + str(i_tot_bn));
  if !b_all_ok {
    print("SUDOKU_BS9_OMEGA FAIL");
    return 1;
  }
  print("SUDOKU_BS9_OMEGA SMOKE TEST OK");
  return 0;
}

fn run_omega_gui(
  in l_row_mask,
  in l_box_mask,
  in l_col_mask,
  in l_peer_same,
  in l_peer_same_inc,
  in l_peer_other,
  in l_p_col,
  in l_bl_keep9,
  in l_bl_keep27,
  in l_bl_sing27
) -> i64 {
  l_clues[84] @stack(work) = [];
  l_sol[84] @stack(work) = [];
  l_sol_v1[84] @stack(work) = [];
  l_sol_b[84] @stack(work) = [];
  i_cur_preset = 3;
  parse_clues(in get_preset_puzzle(in i_cur_preset), out l_clues);
  for i_k in 0..81 { l_sol.push(0.0); }

  i_sel_cell = 0;
  i_og = 0; i_ob = 0; i_ow = 0; i_v1g = 0; i_bn = 0;
  f_o_us = 0.0; f_o_ms = 0.0; f_v1_us = 0.0; f_b_us = 0.0;
  f_vs_v1 = 1.0; f_vs_b = 1.0;
  b_has_sol = false; b_valid = false;

  // Initial warm solve on World's Hardest
  i_warm = 50;
  f_s0 = clock_ms();
  for i_w in 0..i_warm { b_has_sol = solve_bs9_omega(in l_clues, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_same_inc, in l_peer_other, in l_p_col, in l_bl_keep9, in l_bl_keep27, in l_bl_sing27, out l_sol, out i_og, out i_ob, out i_ow); }
  f_s1 = clock_ms();
  f_o_ms = (f_s1 - f_s0) / float(i_warm); f_o_us = f_o_ms * 1000.0;

  f_v0 = clock_ms();
  for i_w in 0..i_warm { b_v1 = solve_bs9_v1(in l_clues, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_other, out l_sol_v1, out i_v1g); }
  f_v1 = clock_ms();
  f_v1_us = ((f_v1 - f_v0) * 1000.0) / float(i_warm);

  f_b0 = clock_ms();
  for i_w in 0..i_warm { b_hb = solve_baseline_mrv(in l_clues, out l_sol_b, out i_bn); }
  f_b1 = clock_ms();
  f_b_us = ((f_b1 - f_b0) * 1000.0) / float(i_warm);

  f_vs_v1 = f_v1_us / max(f_o_us, 0.05);
  f_vs_b = f_b_us / max(f_o_us, 0.05);
  b_valid = b_has_sol && validate_sudoku_solution(in l_clues, in l_sol);
  s_status = "OMEGA solved " + get_preset_name(in i_cur_preset) + " in " + ui.fmt_fixed2(in f_o_us) + " us | " + ui.fmt_fixed2(in f_vs_v1) + "x faster than BS9-v1!";

  i_rw = 640; i_rh = 360;
  g_fb @stack(fb) = img(i_rw, i_rh);
  i_win = game_create("SUDOKU BS9-OMEGA Hard-Puzzle Turbo Solver [1280x720]", 1280, 720, false);
  b_headless = (i_win < 0) || (game_gpu_info(i_win) == "VM Headless");
  if b_headless {
    if i_win >= 0 { game_destroy(i_win); }
    print("SUDOKU_BS9_OMEGA GUI HEADLESS READY solve_us=" + ui.fmt_fixed2(in f_o_us));
    return 0;
  }

  l_cfg[8] @stack(work) = [float(i_rw), float(i_rh), 0.0, f_vs_b, 0.0, 0.0, 0.0, 0.0];
  f_t = 0.0;
  i_bx0 = 36; i_by0 = 92; i_csz = 60;

  while @bound(72000) (game_poll(i_win) == 1) {
    if game_key_down(27) { break; }

    if game_key_pressed(262) || game_key_pressed(39) { i_sel_cell = (i_sel_cell + 1) % 81; }
    if game_key_pressed(263) || game_key_pressed(37) { i_sel_cell = (i_sel_cell + 80) % 81; }
    if game_key_pressed(264) || game_key_pressed(40) { i_sel_cell = (i_sel_cell + 9) % 81; }
    if game_key_pressed(265) || game_key_pressed(38) { i_sel_cell = (i_sel_cell + 72) % 81; }

    if game_key_down(17) && game_key_pressed(86) {
      s_clip = str_trim(game_clipboard_get());
      if str_len(s_clip) > 0 {
        parse_clues(in s_clip, out l_clues);
        b_has_sol = false; b_valid = false;
        s_status = "Pasted 81-char clues from clipboard. Click SOLVE OMEGA!";
      }
    }
    s_typed = game_text_input(i_win);
    if str_len(s_typed) > 0 {
      for i_tk in 0..str_len(s_typed) {
        i_ch = str_byte(s_typed, i_tk);
        if i_ch >= 49 && i_ch <= 57 {
          l_clues[i_sel_cell] = float(i_ch - 48);
          i_sel_cell = (i_sel_cell + 1) % 81;
          b_has_sol = false; b_valid = false;
        } else if i_ch == 48 || i_ch == 46 || i_ch == 32 || i_ch == 8 {
          l_clues[i_sel_cell] = 0.0;
          b_has_sol = false; b_valid = false;
        }
      }
    }

    i_mx = game_mouse_x(i_win);
    i_my = game_mouse_y(i_win);
    i_cx = game_mouse_click_x(i_win);
    i_cy = game_mouse_click_y(i_win);

    if i_cx >= i_bx0 && i_cx < i_bx0 + 9 * i_csz && i_cy >= i_by0 && i_cy < i_by0 + 9 * i_csz {
      i_sc = int((i_cx - i_bx0) / i_csz);
      i_sr = int((i_cy - i_by0) / i_csz);
      i_sel_cell = i_sr * 9 + i_sc;
    }

    f_t += 0.016;
    l_cfg[2] = f_t;
    l_cfg[3] = f_vs_b;
    dispatch(render_omega_bg, i_rw, i_rh, out g_fb, in l_cfg);

    game_hud_begin(i_win);
    game_hud_rect(i_win, 0, 0, 1280, 68, 12, 16, 36, 238);
    game_hud_text(i_win, "SUDOKU BS9-OMEGA [512-LUT MORTON3 + STRONG-LINK + WDEG + BILOCAL]", 22, 22, 236, 248, 255, 2);
    ui.hud_badge(in i_win, in 1054, in 18, in 202, in 32, in select(b_valid, "VALID SOLUTION 81/81", "EDITING CLUES"), in 80, in 245, in 175);

    for i_r in 0..9 {
      for i_c in 0..9 {
        i_idx = i_r * 9 + i_c;
        i_px = i_bx0 + i_c * i_csz;
        i_py = i_by0 + i_r * i_csz;
        b_sel = (i_idx == i_sel_cell);
        i_cl = int(l_clues[i_idx]);
        i_sv = int(l_sol[i_idx]);
        b_alt = ((int(i_r / 3) + int(i_c / 3)) % 2) == 0;
        game_hud_rect(i_win, i_px + 2, i_py + 2, i_csz - 4, i_csz - 4, select(b_sel, 34, select(b_alt, 20, 28)), select(b_sel, 92, select(b_alt, 26, 36)), select(b_sel, 118, select(b_alt, 54, 68)), 228);
        if i_cl > 0 {
          game_hud_text(i_win, str(i_cl), i_px + 22, i_py + 18, 255, 255, 255, 2);
        } else if b_has_sol && i_sv > 0 {
          game_hud_text(i_win, str(i_sv), i_px + 22, i_py + 18, 82, 245, 178, 2);
        }
      }
    }
    for i_k in 0..4 {
      i_off = i_k * 3 * i_csz;
      game_hud_rect(i_win, i_bx0 + i_off - 1, i_by0, 3, 9 * i_csz, 82, 235, 190, 235);
      game_hud_rect(i_win, i_bx0, i_by0 + i_off - 1, 9 * i_csz, 3, 82, 235, 190, 235);
    }

    ui.hud_card(in i_win, in 610, in 92, in 314, in 64, in "BS9-OMEGA Solve Time", in ui.fmt_fixed2(in f_o_us) + " us (" + ui.fmt_fixed4(in f_o_ms) + " ms)", in 80, in 245, in 175);
    ui.hud_card(in i_win, in 940, in 92, in 316, in 64, in "Race: vs BS9-v1 & Base MRV", in "v1:" + ui.fmt_fixed2(in f_v1_us) + "us (" + ui.fmt_fixed2(in f_vs_v1) + "x) | B:" + ui.fmt_fixed2(in f_vs_b) + "x", in 105, in 210, in 255);
    ui.hud_card(in i_win, in 610, in 168, in 646, in 56, in "Search & Conflict Telemetry", in "OMEGA g=" + str(i_og) + " (vs v1=" + str(i_v1g) + ", Base=" + str(i_bn) + ") | BLR=" + str(i_ob) + " | wdeg=" + str(i_ow), in 250, in 188, in 75);

    if ui.hud_button(in i_win, in 610, in 238, in 204, in 50, in "SOLVE OMEGA", in false, in 75, in 240, in 160, in i_mx, in i_my, in i_cx, in i_cy) || game_key_pressed(257) {
      f_t0 = clock_ms();
      b_has_sol = solve_bs9_omega(in l_clues, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_same_inc, in l_peer_other, in l_p_col, in l_bl_keep9, in l_bl_keep27, in l_bl_sing27, out l_sol, out i_og, out i_ob, out i_ow);
      f_t1 = clock_ms();
      f_o_ms = max(f_t1 - f_t0, 0.0001); f_o_us = f_o_ms * 1000.0;
      b_valid = b_has_sol && validate_sudoku_solution(in l_clues, in l_sol);
      if b_valid {
        f_v0 = clock_ms(); b_v1 = solve_bs9_v1(in l_clues, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_other, out l_sol_v1, out i_v1g); f_v1 = clock_ms();
        f_v1_us = max((f_v1 - f_v0) * 1000.0, 0.1);
        f_b0 = clock_ms(); b_hb = solve_baseline_mrv(in l_clues, out l_sol_b, out i_bn); f_b1 = clock_ms();
        f_b_us = max((f_b1 - f_b0) * 1000.0, 0.1);
        f_vs_v1 = f_v1_us / max(f_o_us, 0.05); f_vs_b = f_b_us / max(f_o_us, 0.05);
        s_status = "Solved in " + ui.fmt_fixed2(in f_o_us) + " us (" + ui.fmt_fixed4(in f_o_ms) + " ms) | guesses=" + str(i_og) + " | VALID 81/81";
      } else {
        s_status = "No valid solution exists for the current clues!";
      }
    }

    if ui.hud_button(in i_win, in 830, in 238, in 204, in 50, in "RACE x500", in false, in 95, in 195, in 255, in i_mx, in i_my, in i_cx, in i_cy) {
      i_nrep = 500;
      f_h0 = clock_ms();
      for i_w in 0..i_nrep { b_has_sol = solve_bs9_omega(in l_clues, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_same_inc, in l_peer_other, in l_p_col, in l_bl_keep9, in l_bl_keep27, in l_bl_sing27, out l_sol, out i_og, out i_ob, out i_ow); }
      f_h1 = clock_ms();
      f_o_ms = (f_h1 - f_h0) / float(i_nrep); f_o_us = f_o_ms * 1000.0;
      b_valid = b_has_sol && validate_sudoku_solution(in l_clues, in l_sol);
      f_v0 = clock_ms();
      for i_w in 0..i_nrep { b_v1 = solve_bs9_v1(in l_clues, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_other, out l_sol_v1, out i_v1g); }
      f_v1 = clock_ms();
      f_v1_us = ((f_v1 - f_v0) * 1000.0) / float(i_nrep);
      f_b0 = clock_ms();
      for i_w in 0..100 { b_hb = solve_baseline_mrv(in l_clues, out l_sol_b, out i_bn); }
      f_b1 = clock_ms();
      f_b_us = ((f_b1 - f_b0) * 1000.0) / 100.0;
      f_vs_v1 = f_v1_us / max(f_o_us, 0.05); f_vs_b = f_b_us / max(f_o_us, 0.05);
      s_status = "500-run avg: OMEGA=" + ui.fmt_fixed2(in f_o_us) + "us vs v1=" + ui.fmt_fixed2(in f_v1_us) + "us (" + ui.fmt_fixed2(in f_vs_v1) + "x)!";
    }

    if ui.hud_button(in i_win, in 1050, in 238, in 206, in 50, in "CLEAR BOARD", in false, in 245, in 105, in 125, in i_mx, in i_my, in i_cx, in i_cy) {
      for i_k in 0..81 { l_clues[i_k] = 0.0; l_sol[i_k] = 0.0; }
      b_has_sol = false; b_valid = false; i_og = 0; i_ob = 0; i_ow = 0;
      s_status = "Cleared board. Enter clues via keyboard or keypad, then click SOLVE OMEGA.";
    }

    if ui.hud_button(in i_win, in 610, in 300, in 314, in 44, in "PASTE 81-CHAR CLUES (Ctrl+V)", in false, in 190, in 140, in 255, in i_mx, in i_my, in i_cx, in i_cy) {
      s_clip = str_trim(game_clipboard_get());
      if str_len(s_clip) > 0 {
        parse_clues(in s_clip, out l_clues);
        b_has_sol = false; b_valid = false;
        s_status = "Loaded clues from clipboard! Click SOLVE OMEGA.";
      }
    }
    if ui.hud_button(in i_win, in 940, in 300, in 316, in 44, in "COPY SOLUTION TO CLIPBOARD", in false, in 85, in 225, in 190, in i_mx, in i_my, in i_cx, in i_cy) {
      s_copy = select(b_has_sol, grid_to_str(in l_sol), grid_to_str(in l_clues));
      game_clipboard_set(s_copy);
      s_status = "Copied 81-char grid: " + str_slice(s_copy, 0, 27) + "...";
    }

    game_hud_text(i_win, "INPUT KEYPAD (Click cell -> click digit or type 1..9):", 610, 358, 175, 225, 255, 1);
    for i_d in 0..10 {
      i_kx = 610 + (i_d % 5) * 130;
      i_ky = 378 + int(i_d / 5) * 44;
      if ui.hud_button(in i_win, in i_kx, in i_ky, in 122, in 38, in select(i_d < 9, str(i_d + 1), "CLR"), in false, in 95, in 205, in 245, in i_mx, in i_my, in i_cx, in i_cy) {
        l_clues[i_sel_cell] = float(select(i_d < 9, i_d + 1, 0));
        if i_d < 9 { i_sel_cell = (i_sel_cell + 1) % 81; }
        b_has_sol = false; b_valid = false;
      }
    }

    game_hud_text(i_win, "HARD PUZZLE PRESETS (Click to load):", 610, 474, 175, 225, 255, 1);
    for i_p in 0..8 {
      i_px = 610 + (i_p % 4) * 163;
      i_py = 494 + int(i_p / 4) * 48;
      if ui.hud_button(in i_win, in i_px, in i_py, in 156, in 40, in get_preset_name(in i_p), in i_p == i_cur_preset, in 245, in 180, in 75, in i_mx, in i_my, in i_cx, in i_cy) {
        i_cur_preset = i_p;
        parse_clues(in get_preset_puzzle(in i_p), out l_clues);
        b_has_sol = false; b_valid = false;
        s_status = "Loaded preset: " + get_preset_name(in i_p) + ". Click SOLVE OMEGA or RACE x500!";
      }
    }

    game_hud_rect(i_win, 610, 608, 646, 44, 12, 22, 38, 224);
    game_hud_text(i_win, s_status, 622, 622, 115, 245, 185, 1);
    ui.hud_bar(in i_win, in 36, in 658, in 540, in 14, in clamp(f_vs_b / 15.0, 0.05, 1.0), in 80, in 245, in 175);
    game_hud_text(i_win, "Click cell + 1..9 | Arrows: Move | Enter: Solve | ESC: Exit", 36, 684, 210, 225, 242, 1);

    game_hud_end(i_win);
    game_present(i_win, in g_fb, -1.0, 0.0, 0.0, 0.0, true);
    game_sleep_ms(16);
  }

  game_destroy(i_win);
  return 0;
}

fn main() -> i64 {
  l_row_mask[4] @stack(work) = [];
  l_box_mask[4] @stack(work) = [];
  l_col_mask[10] @stack(work) = [];
  l_peer_same[32] @stack(work) = [];
  l_peer_same_inc[32] @stack(work) = [];
  l_peer_other[32] @stack(work) = [];
  l_p_col[32] @stack(work) = [];
  l_bl_keep9[520] @stack(work) = [];
  l_bl_keep27[520] @stack(work) = [];
  l_bl_sing27[520] @stack(work) = [];
  init_omega_luts(out l_row_mask, out l_box_mask, out l_col_mask, out l_peer_same, out l_peer_same_inc, out l_peer_other, out l_p_col, out l_bl_keep9, out l_bl_keep27, out l_bl_sing27);

  s_ai = sae_ai_cmd();
  if s_ai == "status" {
    print("{\"app\":\"SudokuBS9Omega\",\"version\":\"2.0\",\"kind\":\"app\",\"res\":\"1280x720\",\"presets\":8,\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"SudokuBS9Omega\",\"version\":\"2.0\",\"ai_actions\":[\"status\",\"smoke\",\"solve\"],\"omega_lut\":512,\"offline\":true}");
    return 0;
  }

  b_smoke = (s_ai == "smoke");
  s_solve_in = select(s_ai == "solve", get_preset_puzzle(in 7), "");
  i_argc = args_len();
  i_ai = 1;
  while @bound(32) (i_ai < i_argc) {
    s_arg = arg_at(i_ai);
    if s_arg == "--smoke-test" || s_arg == "--smoke" {
      b_smoke = true;
    } else if s_arg == "--solve" && i_ai + 1 < i_argc {
      i_ai += 1;
      s_solve_in = arg_at(i_ai);
    }
    i_ai += 1;
  }

  if str_len(s_solve_in) > 0 {
    l_clues[84] @stack(work) = [];
    l_sol[84] @stack(work) = [];
    parse_clues(in s_solve_in, out l_clues);
    i_g = 0; i_b = 0; i_w = 0;
    f_t0 = clock_ms();
    b_ok = solve_bs9_omega(in l_clues, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_same_inc, in l_peer_other, in l_p_col, in l_bl_keep9, in l_bl_keep27, in l_bl_sing27, out l_sol, out i_g, out i_b, out i_w);
    f_t1 = clock_ms();
    b_valid = b_ok && validate_sudoku_solution(in l_clues, in l_sol);
    f_us = max((f_t1 - f_t0) * 1000.0, 0.01);
    print("SOLUTION=" + grid_to_str(in l_sol) + " VALID=" + select(b_valid, "OK", "FAIL") + " SOLVE_US=" + ui.fmt_fixed2(in f_us) + " GUESSES=" + str(i_g) + " BLR=" + str(i_b) + " WDEG=" + str(i_w));
    return select(b_valid, 0, 1);
  }

  if b_smoke {
    return run_smoke_suite(in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_same_inc, in l_peer_other, in l_p_col, in l_bl_keep9, in l_bl_keep27, in l_bl_sing27);
  }

  return run_omega_gui(in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_same_inc, in l_peer_other, in l_p_col, in l_bl_keep9, in l_bl_keep27, in l_bl_sing27);
}
