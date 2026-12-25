// 24_sudoku_bs9_hyper.sc — SUDOKU BS9-HYPER: 27-Bit Band-SWAR + 3-Bit Parallel Counter
// + O(1) Box-Line Pointing/Claiming + Dirty-Flag Incremental + Zero-Recursion Trail Solver
// Designed with sc_top_runs (W:/D:/G:/Y:/K:) and paired with an interactive clickable 1280x720 GUI + CLI.

@app(name: "SUDOKU BS9-HYPER Ultra-Fast Solver", version: "1.0", kind: "app", ai_actions: "status,smoke,solve");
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
// 1. Preset Puzzles, Parsing, & Strict 27-House Validator
// ---------------------------------------------------------------------------

fn get_preset_name(in i_idx) -> str {
  if i_idx == 0 { return "CLASSIC EASY"; }
  if i_idx == 1 { return "17-CLUE MINIMAL"; }
  if i_idx == 2 { return "AI ESCARGOT"; }
  if i_idx == 3 { return "WORLD'S HARDEST"; }
  if i_idx == 4 { return "PLATINUM BLONDE"; }
  return "GOLDEN NUGGET";
}

fn get_preset_puzzle(in i_idx) -> str {
  if i_idx == 0 { return "530070000600195000098000060800060003400803001700020006060000280000419005000080079"; }
  if i_idx == 1 { return "000000010400000000020000000000050407008000300001090000300400200050100000000806000"; }
  if i_idx == 2 { return "100007090030020008009600500005300900010080002600004000300000010040000007007000300"; }
  if i_idx == 3 { return "800000000003600000070090200050007000000045700000100030001000068008500010090000400"; }
  if i_idx == 4 { return "000000012000000003002300400001800005060070800000009000008500000900040500470006000"; }
  return "000000039000001005003050800008090006070002000100400000009080050020000600400700000";
}

fn parse_clues(in s_raw, out l_clues) -> void {
  l_clues.clear();
  i_n = str_len(s_raw);
  i_ch = 0;
  for i_k in 0..i_n {
    if l_clues.len() >= 81 { break; }
    i_ch = str_byte(s_raw, i_k);
    if i_ch >= 49 && i_ch <= 57 {
      l_clues.push(float(i_ch - 48));
    } else if i_ch == 48 || i_ch == 46 || i_ch == 95 {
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
// 2. BS9-HYPER Precomputed 27-Bit Band Bitboard LUTs
// ---------------------------------------------------------------------------

fn init_bs9_luts(out l_row_mask, out l_box_mask, out l_col_mask, out l_peer_same, out l_peer_other) -> void {
  l_row_mask.clear();
  l_row_mask.push(511.0);
  l_row_mask.push(float(bit_shl(511, 9)));
  l_row_mask.push(float(bit_shl(511, 18)));

  l_box_mask.clear();
  l_box_mask.push(1838599.0);   // 0x1C0E07
  l_box_mask.push(14708792.0);  // 0xE07038
  l_box_mask.push(117670336.0); // 0x70381C0

  l_col_mask.clear();
  for i_c in 0..9 {
    l_col_mask.push(float(bit_shl(262657, i_c))); // (1 | (1<<9) | (1<<18)) << c
  }

  l_peer_same.clear();
  l_peer_other.clear();
  i_all27 = 134217727;
  for i_p in 0..27 {
    i_lr = int(i_p / 9);
    i_lc = i_p - i_lr * 9;
    i_lbx = int(i_lc / 3);
    i_union = bit_or(int(l_row_mask[i_lr]), int(l_box_mask[i_lbx]));
    l_peer_same.push(float(bit_xor(i_union, i_all27)));
    l_peer_other.push(float(bit_xor(int(l_col_mask[i_lc]), i_all27)));
  }
}

// ---------------------------------------------------------------------------
// 3. BS9-HYPER Core Primitives: Band-Assign & Fixed-Point SWAR + Box-Line Prop
// ---------------------------------------------------------------------------

fn bs9_assign(
  inout l_cur,
  in i_b,
  in i_p,
  in i_d,
  inout i_dirty_d,
  inout i_dirty_b,
  in l_peer_same,
  in l_peer_other
) -> bool {
  i_bit = bit_shl(1, i_p);
  i_idx = i_d * 3 + i_b;
  i_cm = int(l_cur[i_idx]);
  if bit_and(i_cm, i_bit) == 0 { return false; }

  // If cell (i_b, i_p) is already assigned in A[i_b], candidate check above guarantees it's digit i_d
  i_ab = int(l_cur[27 + i_b]);
  if bit_and(i_ab, i_bit) != 0 { return true; }

  // Mark cell assigned and clear row+box peers in band i_b (keeping i_bit)
  l_cur[27 + i_b] = float(bit_or(i_ab, i_bit));
  i_new_m = bit_or(bit_and(i_cm, int(l_peer_same[i_p])), i_bit);
  if i_new_m != i_cm {
    l_cur[i_idx] = float(i_new_m);
    i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_b));
    i_dirty_d = bit_or(i_dirty_d, bit_shl(1, i_d));
  }

  // Clear column peer across the OTHER two bands
  i_other_mask = int(l_peer_other[i_p]);
  for i_bo in 0..3 {
    if i_bo != i_b {
      i_oidx = i_d * 3 + i_bo;
      i_om = int(l_cur[i_oidx]);
      i_om2 = bit_and(i_om, i_other_mask);
      if i_om2 != i_om {
        l_cur[i_oidx] = float(i_om2);
        i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_bo));
        i_dirty_d = bit_or(i_dirty_d, bit_shl(1, i_d));
      }
    }
  }

  // Remove cell bit from all OTHER digits d2 != i_d in band i_b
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

fn bs9_propagate(
  inout l_cur,
  inout i_dirty_d,
  inout i_dirty_b,
  in l_row_mask,
  in l_box_mask,
  in l_col_mask,
  in l_peer_same,
  in l_peer_other,
  inout i_blr_hits
) -> bool {
  i_all27 = 134217727;
  i_blr_dirty = 0;
  while @bound(512) (i_dirty_b != 0 || i_dirty_d != 0 || i_blr_dirty != 0) {
    // Tier 1: Fast Naked Singles + Row/Box/Col Hidden Singles cascade until quiescence
    while @bound(512) (i_dirty_b != 0 || i_dirty_d != 0) {
      // Phase A: 27-Cell Parallel Band SWAR (seen1 / seen2) for dirty bands
      if i_dirty_b != 0 {
        for i_b in 0..3 {
          i_bb = bit_shl(1, i_b);
          if bit_and(i_dirty_b, i_bb) != 0 {
            i_dirty_b = bit_xor(i_dirty_b, i_bb);
            i_s1 = 0;
            i_s2 = 0;
            for i_d in 0..9 {
              i_m = int(l_cur[i_d * 3 + i_b]);
              i_s2 = bit_or(i_s2, bit_and(i_s1, i_m));
              i_s1 = bit_or(i_s1, i_m);
            }
            if i_s1 != i_all27 { return false; }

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
              if i_fd < 0 { return false; }
              if !bs9_assign(inout l_cur, in i_b, in i_p, in i_fd, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other) {
                return false;
              }
            }
          }
        }
      }

      // Phase B: Row, Box, and Parallel All-9-Col Hidden Singles for dirty digits
      if i_dirty_d != 0 {
        i_blr_dirty = bit_or(i_blr_dirty, i_dirty_d);
        i_work_d = i_dirty_d;
        i_dirty_d = 0;
        while @bound(16) (i_work_d != 0) {
          i_d = bit_ctz(i_work_d);
          i_dbit = bit_shl(1, i_d);
          i_work_d = bit_xor(i_work_d, i_dbit);
          i_done_bands = 0;

          for i_b in 0..3 {
            i_mb = int(l_cur[i_d * 3 + i_b]);
            i_ab = int(l_cur[27 + i_b]);
            if bit_and(i_mb, bit_xor(i_ab, i_all27)) == 0 {
              if bit_popcnt(i_mb) != 3 { return false; }
              i_done_bands += 1;
            } else {
              // Row Hidden Singles (rows 0..2)
              for i_lr in 0..3 {
                i_rm = bit_and(bit_shr(i_mb, i_lr * 9), 511);
                if i_rm == 0 { return false; }
                if bit_and(i_rm, i_rm - 1) == 0 {
                  i_pr = i_lr * 9 + bit_ctz(i_rm);
                  if bit_and(i_ab, bit_shl(1, i_pr)) == 0 {
                    if !bs9_assign(inout l_cur, in i_b, in i_pr, in i_d, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other) { return false; }
                    i_mb = int(l_cur[i_d * 3 + i_b]);
                    i_ab = int(l_cur[27 + i_b]);
                  }
                }
              }

              // Box Hidden Singles (boxes 0..2 in band i_b)
              i_r0 = bit_and(i_mb, 511);
              i_r1 = bit_and(bit_shr(i_mb, 9), 511);
              i_r2 = bit_and(bit_shr(i_mb, 18), 511);
              for i_bx in 0..3 {
                i_sh = i_bx * 3;
                i_box9 = bit_or(bit_and(bit_shr(i_r0, i_sh), 7), bit_or(bit_shl(bit_and(bit_shr(i_r1, i_sh), 7), 3), bit_shl(bit_and(bit_shr(i_r2, i_sh), 7), 6)));
                if i_box9 == 0 { return false; }
                if bit_and(i_box9, i_box9 - 1) == 0 {
                  i_id9 = bit_ctz(i_box9);
                  i_lr = select(i_id9 >= 6, 2, select(i_id9 >= 3, 1, 0));
                  i_pb = i_lr * 9 + i_bx * 3 + (i_id9 - i_lr * 3);
                  if bit_and(i_ab, bit_shl(1, i_pb)) == 0 {
                    if !bs9_assign(inout l_cur, in i_b, in i_pb, in i_d, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other) { return false; }
                    i_mb = int(l_cur[i_d * 3 + i_b]);
                    i_ab = int(l_cur[27 + i_b]);
                    i_r0 = bit_and(i_mb, 511);
                    i_r1 = bit_and(bit_shr(i_mb, 9), 511);
                    i_r2 = bit_and(bit_shr(i_mb, 18), 511);
                  }
                }
              }
            }
          }

          // Parallel All-9-Columns Hidden Singles (skip if all 3 bands already placed)
          if i_done_bands < 3 {
            i_m0 = int(l_cur[i_d * 3 + 0]);
            i_m1 = int(l_cur[i_d * 3 + 1]);
            i_m2 = int(l_cur[i_d * 3 + 2]);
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
            if i_cor != 511 { return false; }

            i_cdup = bit_or(bit_or(i_dp0, i_dp1), bit_or(i_dp2, bit_or(bit_and(i_or0, i_or1), bit_and(bit_or(i_or0, i_or1), i_or2))));
            i_cs = bit_and(i_cor, bit_xor(i_cdup, 511));
            while @bound(12) (i_cs != 0) {
              i_c = bit_ctz(i_cs);
              i_cbit = bit_shl(1, i_c);
              i_cs = bit_xor(i_cs, i_cbit);
              i_cmk = int(l_col_mask[i_c]);
              i_tb = -1;
              i_tp = 0;
              if bit_and(int(l_cur[i_d * 3 + 0]), i_cmk) != 0 {
                i_tb = 0;
                i_tp = bit_ctz(bit_and(int(l_cur[i_d * 3 + 0]), i_cmk));
              } else if bit_and(int(l_cur[i_d * 3 + 1]), i_cmk) != 0 {
                i_tb = 1;
                i_tp = bit_ctz(bit_and(int(l_cur[i_d * 3 + 1]), i_cmk));
              } else {
                i_tb = 2;
                i_tp = bit_ctz(bit_and(int(l_cur[i_d * 3 + 2]), i_cmk));
              }
              if bit_and(int(l_cur[27 + i_tb]), bit_shl(1, i_tp)) == 0 {
                if !bs9_assign(inout l_cur, in i_tb, in i_tp, in i_d, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other) {
                  return false;
                }
              }
            }
          }
        }
      }
    }

    // Tier 2: Deferred O(1) Box-Line Pointing & Line-Box Claiming when singles settle
    if i_blr_dirty != 0 {
      i_d = bit_ctz(i_blr_dirty);
      i_dbit = bit_shl(1, i_d);
      i_blr_dirty = bit_xor(i_blr_dirty, i_dbit);

      for i_b in 0..3 {
        i_mb = int(l_cur[i_d * 3 + i_b]);
        i_ab = int(l_cur[27 + i_b]);
        if bit_and(i_mb, bit_xor(i_ab, i_all27)) != 0 {
          // Line-Box Claiming across rows 0..2
          for i_lr in 0..3 {
            i_rm = bit_and(bit_shr(i_mb, i_lr * 9), 511);
            if bit_and(i_rm, i_rm - 1) != 0 {
              i_bm = select(bit_and(i_rm, 7) != 0, 1, 0) + select(bit_and(i_rm, 56) != 0, 2, 0) + select(bit_and(i_rm, 448) != 0, 4, 0);
              if i_bm == 1 || i_bm == 2 || i_bm == 4 {
                i_bx = bit_ctz(i_bm);
                i_clr = bit_and(int(l_box_mask[i_bx]), bit_xor(int(l_row_mask[i_lr]), i_all27));
                i_nmb = bit_and(i_mb, bit_xor(i_clr, i_all27));
                if i_nmb != i_mb {
                  i_mb = i_nmb;
                  l_cur[i_d * 3 + i_b] = float(i_nmb);
                  i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_b));
                  i_dirty_d = bit_or(i_dirty_d, i_dbit);
                  i_blr_dirty = bit_or(i_blr_dirty, i_dbit);
                  i_blr_hits += 1;
                }
              }
            }
          }

          // Box-Row Pointing & Box-Col Pointing across boxes 0..2
          i_r0 = bit_and(i_mb, 511);
          i_r1 = bit_and(bit_shr(i_mb, 9), 511);
          i_r2 = bit_and(bit_shr(i_mb, 18), 511);
          for i_bx in 0..3 {
            i_mr0 = bit_and(bit_shr(i_r0, i_bx * 3), 7);
            i_mr1 = bit_and(bit_shr(i_r1, i_bx * 3), 7);
            i_mr2 = bit_and(bit_shr(i_r2, i_bx * 3), 7);
            i_rmask_loc = select(i_mr0 != 0, 1, 0) + select(i_mr1 != 0, 2, 0) + select(i_mr2 != 0, 4, 0);
            if i_rmask_loc == 1 || i_rmask_loc == 2 || i_rmask_loc == 4 {
              i_lr = bit_ctz(i_rmask_loc);
              i_clr = bit_and(int(l_row_mask[i_lr]), bit_xor(int(l_box_mask[i_bx]), i_all27));
              i_cmb = int(l_cur[i_d * 3 + i_b]);
              i_nmb = bit_and(i_cmb, bit_xor(i_clr, i_all27));
              if i_nmb != i_cmb {
                l_cur[i_d * 3 + i_b] = float(i_nmb);
                i_r0 = bit_and(i_nmb, 511);
                i_r1 = bit_and(bit_shr(i_nmb, 9), 511);
                i_r2 = bit_and(bit_shr(i_nmb, 18), 511);
                i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_b));
                i_dirty_d = bit_or(i_dirty_d, i_dbit);
                i_blr_dirty = bit_or(i_blr_dirty, i_dbit);
                i_blr_hits += 1;
              }
            }
            i_mc = bit_or(i_mr0, bit_or(i_mr1, i_mr2));
            if bit_and(i_mc, i_mc - 1) == 0 && i_mc != 0 {
              i_c = i_bx * 3 + bit_ctz(i_mc);
              i_cmask_inv = bit_xor(int(l_col_mask[i_c]), i_all27);
              for i_bo in 0..3 {
                if i_bo != i_b {
                  i_cmb = int(l_cur[i_d * 3 + i_bo]);
                  i_nmb = bit_and(i_cmb, i_cmask_inv);
                  if i_nmb != i_cmb {
                    l_cur[i_d * 3 + i_bo] = float(i_nmb);
                    i_dirty_b = bit_or(i_dirty_b, bit_shl(1, i_bo));
                    i_dirty_d = bit_or(i_dirty_d, i_dbit);
                    i_blr_dirty = bit_or(i_blr_dirty, i_dbit);
                    i_blr_hits += 1;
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

// ---------------------------------------------------------------------------
// 4. BS9-HYPER Zero-Recursion Solver (3-Bit Bivalue Cluster MRV Branching)
// ---------------------------------------------------------------------------

fn solve_bs9_hyper(
  in l_clues,
  in l_row_mask,
  in l_box_mask,
  in l_col_mask,
  in l_peer_same,
  in l_peer_other,
  out l_sol,
  out i_guesses,
  out i_blr_hits
) -> bool {
  l_sol.clear();
  for i_k in 0..81 { l_sol.push(0.0); }
  i_guesses = 0;
  i_blr_hits = 0;

  // Flat stack: 32 words per depth (0..26 B[d,b], 27..29 A[b], 30 packed_cell, 31 rem_dmask)
  l_cur[32] @stack(solver) = [];
  for i_k in 0..27 { l_cur.push(134217727.0); }
  for i_k in 27..32 { l_cur.push(0.0); }

  l_stk[2688] @stack(solver) = []; // 84 depths * 32 words = 21.5 KB
  for i_k in 0..2688 { l_stk.push(0.0); }

  i_dirty_d = 0;
  i_dirty_b = 0;
  for i_cell in 0..81 {
    i_cv = int(l_clues[i_cell]);
    if i_cv >= 1 && i_cv <= 9 {
      i_b = select(i_cell >= 54, 2, select(i_cell >= 27, 1, 0));
      i_p = i_cell - i_b * 27;
      if !bs9_assign(inout l_cur, in i_b, in i_p, in i_cv - 1, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other) {
        return false;
      }
    }
  }

  i_all27 = 134217727;
  i_sp = 0;
  b_need_prop = true;
  b_solved = false;

  while @bound(200000) (true) {
    b_ok = true;
    if b_need_prop {
      b_ok = bs9_propagate(inout l_cur, inout i_dirty_d, inout i_dirty_b, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_other, inout i_blr_hits);
    }

    if b_ok {
      if int(l_cur[27]) == i_all27 && int(l_cur[28]) == i_all27 && int(l_cur[29]) == i_all27 {
        b_solved = true;
        break;
      }

      // Compute 3-bit parallel candidate counts per band to select tightest bivalue cell (2 choices)
      i_best_cell = -1;
      i_best_cnt = 10;
      i_best_score = -1;

      for i_b in 0..3 {
        i_unass = bit_xor(int(l_cur[27 + i_b]), i_all27);
        if i_unass != 0 {
          i_s1 = 0; i_s2 = 0; i_s3 = 0;
          for i_d in 0..9 {
            i_m = int(l_cur[i_d * 3 + i_b]);
            i_s3 = bit_or(i_s3, bit_and(i_s2, i_m));
            i_s2 = bit_or(i_s2, bit_and(i_s1, i_m));
            i_s1 = bit_or(i_s1, i_m);
          }
          // Strictly 2-candidate (bivalue) unassigned cells: s2 & ~s3 & ~A[b]
          i_bv = bit_and(bit_and(i_s2, bit_xor(i_s3, i_all27)), i_unass);
          if i_bv != 0 {
            i_scan = i_bv;
            while @bound(32) (i_scan != 0) {
              i_p = bit_ctz(i_scan);
              i_scan = bit_xor(i_scan, bit_shl(1, i_p));
              // Score bivalue cell by how many assigned peers + bivalue peers live in its row/box
              i_lr = select(i_p >= 18, 2, select(i_p >= 9, 1, 0));
              i_remc = i_p - i_lr * 9;
              i_lbx = select(i_remc >= 6, 2, select(i_remc >= 3, 1, 0));
              i_peers = bit_or(int(l_row_mask[i_lr]), int(l_box_mask[i_lbx]));
              i_sc = bit_popcnt(bit_and(i_peers, i_bv)) * 4 + bit_popcnt(bit_and(i_peers, int(l_cur[27 + i_b])));
              if i_best_cnt > 2 || i_sc > i_best_score {
                i_best_cnt = 2;
                i_best_score = i_sc;
                i_best_cell = i_b * 27 + i_p;
              }
            }
          } else if i_best_cnt > 2 {
            // Fallback MRV scan across remaining unassigned cells in band i_b
            i_scan = i_unass;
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
                i_best_cell = i_b * 27 + i_p;
              }
            }
          }
        }
      }

      if i_best_cell >= 0 && i_best_cnt >= 2 {
        i_bb = select(i_best_cell >= 54, 2, select(i_best_cell >= 27, 1, 0));
        i_bp = i_best_cell - i_bb * 27;
        i_bpbit = bit_shl(1, i_bp);
        i_dmask = 0;
        for i_d in 0..9 {
          if bit_and(int(l_cur[i_d * 3 + i_bb]), i_bpbit) != 0 {
            i_dmask = bit_or(i_dmask, bit_shl(1, i_d));
          }
        }
        i_first_d = bit_ctz(i_dmask);
        i_rem_mask = bit_xor(i_dmask, bit_shl(1, i_first_d));

        // Save snapshot for remaining branches onto stack
        if i_sp < 83 {
          i_off = i_sp * 32;
          for i_k in 0..30 { l_stk[i_off + i_k] = l_cur[i_k]; }
          l_stk[i_off + 30] = float(i_best_cell);
          l_stk[i_off + 31] = float(i_rem_mask);
          i_sp += 1;
        }
        i_guesses += 1;
        i_dirty_d = 0;
        i_dirty_b = 0;
        b_ok = bs9_assign(inout l_cur, in i_bb, in i_bp, in i_first_d, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other);
        b_need_prop = b_ok;
      } else {
        b_ok = false;
      }
    }

    if !b_ok {
      // Backtrack iteratively across trail stack
      if i_sp <= 0 { break; }
      i_sp -= 1;
      i_off = i_sp * 32;
      for i_k in 0..30 { l_cur[i_k] = l_stk[i_off + i_k]; }
      i_bcell = int(l_stk[i_off + 30]);
      i_rm = int(l_stk[i_off + 31]);
      i_next_d = bit_ctz(i_rm);
      i_rm2 = bit_xor(i_rm, bit_shl(1, i_next_d));
      if i_rm2 != 0 {
        l_stk[i_off + 31] = float(i_rm2);
        i_sp += 1; // keep frame for subsequent branch if needed
      }
      i_bb = select(i_bcell >= 54, 2, select(i_bcell >= 27, 1, 0));
      i_bp = i_bcell - i_bb * 27;
      i_guesses += 1;
      i_dirty_d = 0;
      i_dirty_b = 0;
      b_need_prop = bs9_assign(inout l_cur, in i_bb, in i_bp, in i_next_d, inout i_dirty_d, inout i_dirty_b, in l_peer_same, in l_peer_other);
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
// 5. Reference Baseline: Textbook 81-Cell Row/Col/Box MRV Bitmask Solver
// ---------------------------------------------------------------------------

fn solve_baseline_mrv(in l_clues, out l_sol, out i_nodes) -> bool {
  l_sol.clear();
  for i_k in 0..81 { l_sol.push(0.0); }
  i_nodes = 0;

  // Frame stride = 110: 0..80 cells, 81..89 rows, 90..98 cols, 99..107 boxes, 108 branch_cell, 109 rem_cands
  l_cur[110] @stack(work) = [];
  for i_k in 0..81 { l_cur.push(0.0); }
  for i_k in 81..110 { l_cur.push(0.0); }
  for i_k in 81..108 { l_cur[i_k] = 511.0; }

  for i_c in 0..81 {
    i_v = int(l_clues[i_c]);
    if i_v >= 1 && i_v <= 9 {
      i_r = int(i_c / 9);
      i_col = i_c - i_r * 9;
      i_bx = int(i_r / 3) * 3 + int(i_col / 3);
      i_bit = bit_shl(1, i_v - 1);
      i_avail = bit_and(int(l_cur[81 + i_r]), bit_and(int(l_cur[90 + i_col]), int(l_cur[99 + i_bx])));
      if bit_and(i_avail, i_bit) == 0 { return false; }
      l_cur[i_c] = float(i_v);
      l_cur[81 + i_r] = float(bit_xor(int(l_cur[81 + i_r]), i_bit));
      l_cur[90 + i_col] = float(bit_xor(int(l_cur[90 + i_col]), i_bit));
      l_cur[99 + i_bx] = float(bit_xor(int(l_cur[99 + i_bx]), i_bit));
    }
  }

  l_stk[9240] @stack(work) = []; // 84 depths * 110
  for i_k in 0..9240 { l_stk.push(0.0); }
  i_sp = 0;
  b_solved = false;

  while @bound(800000) (true) {
    // Pick empty cell with minimum bit_popcnt(avail)
    i_best_c = -1;
    i_best_m = 0;
    i_best_cnt = 10;
    for i_c in 0..81 {
      if int(l_cur[i_c]) == 0 {
        i_r = int(i_c / 9);
        i_col = i_c - i_r * 9;
        i_bx = int(i_r / 3) * 3 + int(i_col / 3);
        i_av = bit_and(int(l_cur[81 + i_r]), bit_and(int(l_cur[90 + i_col]), int(l_cur[99 + i_bx])));
        i_cnt = bit_popcnt(i_av);
        if i_cnt < i_best_cnt {
          i_best_cnt = i_cnt;
          i_best_c = i_c;
          i_best_m = i_av;
          if i_cnt <= 1 { break; }
        }
      }
    }

    if i_best_c < 0 {
      b_solved = true;
      break;
    }

    if i_best_cnt == 0 {
      // Dead end -> backtrack
      if i_sp <= 0 { break; }
      i_sp -= 1;
      i_off = i_sp * 110;
      for i_k in 0..108 { l_cur[i_k] = l_stk[i_off + i_k]; }
      i_bc = int(l_stk[i_off + 108]);
      i_rm = int(l_stk[i_off + 109]);
      i_d = bit_ctz(i_rm);
      i_rm2 = bit_xor(i_rm, bit_shl(1, i_d));
      if i_rm2 != 0 {
        l_stk[i_off + 109] = float(i_rm2);
        i_sp += 1;
      }
      i_r = int(i_bc / 9);
      i_col = i_bc - i_r * 9;
      i_bx = int(i_r / 3) * 3 + int(i_col / 3);
      i_bit = bit_shl(1, i_d);
      l_cur[i_bc] = float(i_d + 1);
      l_cur[81 + i_r] = float(bit_xor(int(l_cur[81 + i_r]), i_bit));
      l_cur[90 + i_col] = float(bit_xor(int(l_cur[90 + i_col]), i_bit));
      l_cur[99 + i_bx] = float(bit_xor(int(l_cur[99 + i_bx]), i_bit));
      i_nodes += 1;
    } else {
      i_d = bit_ctz(i_best_m);
      i_rm = bit_xor(i_best_m, bit_shl(1, i_d));
      if i_rm != 0 && i_sp < 83 {
        i_off = i_sp * 110;
        for i_k in 0..108 { l_stk[i_off + i_k] = l_cur[i_k]; }
        l_stk[i_off + 108] = float(i_best_c);
        l_stk[i_off + 109] = float(i_rm);
        i_sp += 1;
      }
      i_r = int(i_best_c / 9);
      i_col = i_best_c - i_r * 9;
      i_bx = int(i_r / 3) * 3 + int(i_col / 3);
      i_bit = bit_shl(1, i_d);
      l_cur[i_best_c] = float(i_d + 1);
      l_cur[81 + i_r] = float(bit_xor(int(l_cur[81 + i_r]), i_bit));
      l_cur[90 + i_col] = float(bit_xor(int(l_cur[90 + i_col]), i_bit));
      l_cur[99 + i_bx] = float(bit_xor(int(l_cur[99 + i_bx]), i_bit));
      i_nodes += 1;
    }
  }

  if b_solved {
    for i_k in 0..81 { l_sol[i_k] = l_cur[i_k]; }
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// 6. Branchless @gpu Shader Rendering Board Frame + Speedup Bars
// ---------------------------------------------------------------------------

@gpu(16, 16) @budget(mem: 64KB, cache: 4KB, call: 4KB)
functio render_sudoku_bg(in i_gx, in i_gy, out g_fb, in l_cfg) -> void {
  f_w = max(l_cfg[0], 1.0);
  f_h = max(l_cfg[1], 1.0);
  f_u = float(i_gx) / f_w;
  f_v = float(i_gy) / f_h;
  f_time = l_cfg[2];
  f_spd = clamp(l_cfg[3] / 12.0, 0.1, 1.0);

  // Subtle dark slate-cyan background + crisp 9x9 board backdrop on left half for BMP preview
  w_bg = mix(vec3(0.032, 0.044, 0.088), vec3(0.024, 0.068, 0.105), f_u * 0.5 + (1.0 - f_v) * 0.5);

  b_in_board = f_u > 0.035 && f_u < 0.48 && f_v > 0.13 && f_v < 0.90;
  f_bu = (f_u - 0.035) * 2.247191;
  f_bv = (f_v - 0.13) * 1.298701;
  f_box_u = floor(f_bu * 3.0);
  f_box_v = floor(f_bv * 3.0);
  f_cb = fract((f_box_u + f_box_v) * 0.5);
  w_bcell = select(f_cb > 0.25, vec3(0.06, 0.09, 0.16), vec3(0.08, 0.12, 0.21));
  b_grid3 = abs(fract(f_bu * 3.0) - 0.5) > 0.47 || abs(fract(f_bv * 3.0) - 0.5) > 0.47;
  b_grid9 = abs(fract(f_bu * 9.0) - 0.5) > 0.46 || abs(fract(f_bv * 9.0) - 0.5) > 0.46;
  w_bcol = select(b_grid3, vec3(0.32, 0.85, 0.98), select(b_grid9, vec3(0.14, 0.24, 0.38), w_bcell));
  w_col = select(b_in_board, w_bcol, w_bg);

  // Speedup bar gauge on lower-right canvas (also crisp in static BMP)
  b_in_viz = f_u > 0.53 && f_u < 0.95 && f_v > 0.58 && f_v < 0.88;
  f_vu = (f_u - 0.53) * 2.380952;
  f_vv = 1.0 - (f_v - 0.58) * 3.333333;
  f_bar = fract(f_vu * 6.0);
  f_idx = floor(f_vu * 6.0) / 5.0;
  f_bh = 0.22 + 0.68 * f_spd * (0.4 + 0.6 * sin(f_idx * 2.1 + f_time * 0.5 + 0.8));
  b_hit = f_vv < f_bh && f_bar > 0.18 && f_bar < 0.82;
  w_vcol = select(b_hit, mix(vec3(0.12, 0.88, 0.62), vec3(0.25, 0.72, 0.98), f_idx), w_col * 0.75 + vec3(0.01, 0.02, 0.03));
  w_col = select(b_in_viz, w_vcol, w_col);

  w_col = select(f_v < 0.095, w_col * 0.66 + vec3(0.03, 0.11, 0.16), w_col);
  g_fb.set(i_gx, i_gy, rgba(w_col.x, w_col.y, w_col.z, 1.0));
}

// ---------------------------------------------------------------------------
// 7. Interactive 9x9 Clickable Solver App + Benchmarks + CLI
// ---------------------------------------------------------------------------

fn main() -> i64 {
  l_row_mask[4] @stack(work) = [];
  l_box_mask[4] @stack(work) = [];
  l_col_mask[10] @stack(work) = [];
  l_peer_same[28] @stack(work) = [];
  l_peer_other[28] @stack(work) = [];
  init_bs9_luts(out l_row_mask, out l_box_mask, out l_col_mask, out l_peer_same, out l_peer_other);

  s_ai = sae_ai_cmd();
  if s_ai == "status" {
    print("{\"app\":\"SudokuBS9Hyper\",\"version\":\"1.0\",\"kind\":\"app\",\"res\":\"1280x720\",\"presets\":6,\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"SudokuBS9Hyper\",\"version\":\"1.0\",\"ai_actions\":[\"status\",\"smoke\",\"solve\"],\"swar_27bit\":true,\"offline\":true}");
    return 0;
  }

  i_argc = args_len();
  s_cmd = select(i_argc >= 2, arg_at(1), "");

  if (s_cmd == "--solve" && i_argc >= 3) || (s_ai == "solve") {
    s_puz = get_preset_puzzle(in 3);
    if s_cmd == "--solve" && i_argc >= 3 { s_puz = arg_at(2); }
    l_cl[84] @stack(work) = [];
    parse_clues(in s_puz, out l_cl);
    l_sl[84] @stack(work) = [];
    i_g = 0; i_blr = 0;
    f_t0 = clock_ms();
    b_ok = solve_bs9_hyper(in l_cl, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_other, out l_sl, out i_g, out i_blr);
    f_t1 = clock_ms();
    b_val = b_ok && validate_sudoku_solution(in l_cl, in l_sl);
    f_us = max((f_t1 - f_t0) * 1000.0, 0.1);
    print("SOLUTION=" + select(b_val, grid_to_str(in l_sl), "UNSOLVABLE") + " VALID=" + select(b_val, "OK", "FAIL") + " SOLVE_US=" + ui.fmt_fixed2(in f_us) + " GUESSES=" + str(i_g) + " BLR=" + str(i_blr));
    return select(b_val, 0, 1);
  }

  b_smoke = (s_cmd == "--smoke-test") || (s_cmd == "--smoke") || (s_ai == "smoke");
  if b_smoke {
    l_cl[84] @stack(work) = [];
    l_sl[84] @stack(work) = [];
    l_base_sl[84] @stack(work) = [];
    b_all_ok = true;
    f_tot_hyper_us = 0.0;
    f_tot_base_us = 0.0;
    i_tot_guesses = 0;
    i_tot_base_nodes = 0;

    for i_p in 0..6 {
      s_nm = get_preset_name(in i_p);
      parse_clues(in get_preset_puzzle(in i_p), out l_cl);

      i_g = 0; i_blr = 0; i_bn = 0;
      // 200-iteration warm timing benchmark for BS9-HYPER vs Baseline MRV
      i_iters = 200;
      f_h0 = clock_ms();
      b_hok = true;
      for i_it in 0..i_iters {
        b_hok = solve_bs9_hyper(in l_cl, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_other, out l_sl, out i_g, out i_blr);
      }
      f_h1 = clock_ms();

      f_b0 = clock_ms();
      b_bok = true;
      for i_it in 0..i_iters {
        b_bok = solve_baseline_mrv(in l_cl, out l_base_sl, out i_bn);
      }
      f_b1 = clock_ms();

      b_vh = b_hok && validate_sudoku_solution(in l_cl, in l_sl);
      b_vb = b_bok && validate_sudoku_solution(in l_cl, in l_base_sl);
      if !b_vh || !b_vb { b_all_ok = false; }

      f_hus = ((f_h1 - f_h0) * 1000.0) / float(i_iters);
      f_bus = ((f_b1 - f_b0) * 1000.0) / float(i_iters);
      f_spd = f_bus / max(f_hus, 0.05);
      f_tot_hyper_us += f_hus;
      f_tot_base_us += f_bus;
      i_tot_guesses += i_g;
      i_tot_base_nodes += i_bn;

      print("PUZZLE[" + str(i_p) + "] " + s_nm + ": VALID=" + select(b_vh, "OK", "FAIL") + " BS9_us=" + ui.fmt_fixed2(in f_hus) + " BASE_us=" + ui.fmt_fixed2(in f_bus) + " SPEEDUP=" + ui.fmt_fixed2(in f_spd) + "x guesses=" + str(i_g) + " base_nodes=" + str(i_bn) + " blr=" + str(i_blr));
    }

    f_avg_spd = f_tot_base_us / max(f_tot_hyper_us, 0.1);
    i_rw = 640; i_rh = 360;
    g_fb @stack(fb) = img(i_rw, i_rh);
    l_cfg[8] @stack(work) = [float(i_rw), float(i_rh), 1.0, f_avg_spd, 0.0, 0.0, 0.0, 0.0];
    dispatch(render_sudoku_bg, i_rw, i_rh, out g_fb, in l_cfg);
    g_fb.save_bmp("examples/sudoku_bs9_hyper_preview.bmp");

    print("ALL_6_VALID=" + select(b_all_ok, "OK", "FAIL") + " TOTAL_BS9_us=" + ui.fmt_fixed2(in f_tot_hyper_us) + " TOTAL_BASE_us=" + ui.fmt_fixed2(in f_tot_base_us) + " AVG_SPEEDUP=" + ui.fmt_fixed2(in f_avg_spd) + "x guesses=" + str(i_tot_guesses) + " vs base_nodes=" + str(i_tot_base_nodes));
    if !b_all_ok {
      print("SUDOKU_BS9_HYPER FAIL");
      return 1;
    }
    print("SUDOKU_BS9_HYPER SMOKE TEST OK");
    return 0;
  }

  // Interactive Clickable 1280x720 Desktop Sudoku App
  l_clues[84] @stack(work) = [];
  l_sol[84] @stack(work) = [];
  l_base_sol[84] @stack(work) = [];
  i_cur_preset = 3; // Default: World's Hardest
  parse_clues(in get_preset_puzzle(in i_cur_preset), out l_clues);
  for i_k in 0..81 { l_sol.push(0.0); }

  i_sel_cell = 0;
  i_guesses = 0;
  i_blr = 0;
  i_base_nodes = 0;
  f_solve_ms = 0.0;
  f_solve_us = 0.0;
  f_base_us = 0.0;
  f_spd = 1.0;
  b_has_sol = false;
  b_valid = false;
  s_status = "Click a board cell + type 1..9 (0=clear) or click a preset, then click SOLVE!";

  // Run initial solve immediately so user sees live timing on startup
  i_warm = 50;
  f_s0 = clock_ms();
  for i_w in 0..i_warm {
    b_has_sol = solve_bs9_hyper(in l_clues, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_other, out l_sol, out i_guesses, out i_blr);
  }
  f_s1 = clock_ms();
  f_solve_ms = (f_s1 - f_s0) / float(i_warm);
  f_solve_us = f_solve_ms * 1000.0;
  f_b0 = clock_ms();
  for i_w in 0..i_warm {
    b_hb = solve_baseline_mrv(in l_clues, out l_base_sol, out i_base_nodes);
  }
  f_b1 = clock_ms();
  f_base_us = ((f_b1 - f_b0) * 1000.0) / float(i_warm);
  f_spd = f_base_us / max(f_solve_us, 0.05);
  b_valid = b_has_sol && validate_sudoku_solution(in l_clues, in l_sol);
  s_status = "Solved " + get_preset_name(in i_cur_preset) + " in " + ui.fmt_fixed2(in f_solve_us) + " us (" + ui.fmt_fixed4(in f_solve_ms) + " ms) | " + ui.fmt_fixed2(in f_spd) + "x faster than Baseline MRV!";

  i_rw = 640; i_rh = 360;
  g_fb @stack(fb) = img(i_rw, i_rh);
  i_win = game_create("SUDOKU BS9-HYPER Ultra-Fast Solver [1280x720]", 1280, 720, false);
  b_headless = (i_win < 0) || (game_gpu_info(i_win) == "VM Headless");
  if b_headless {
    if i_win >= 0 { game_destroy(i_win); }
    print("SUDOKU_BS9_HYPER GUI HEADLESS READY solve_us=" + ui.fmt_fixed2(in f_solve_us));
    return 0;
  }

  l_cfg[8] @stack(work) = [float(i_rw), float(i_rh), 0.0, f_spd, 0.0, 0.0, 0.0, 0.0];
  f_t = 0.0;
  i_bx0 = 36; i_by0 = 92; i_csz = 60; // 9x9 board = 540x540

  while @bound(72000) (game_poll(i_win) == 1) {
    if game_key_down(27) { break; }

    // Arrow key cell navigation
    if game_key_pressed(262) || game_key_pressed(39) { i_sel_cell = (i_sel_cell + 1) % 81; }
    if game_key_pressed(263) || game_key_pressed(37) { i_sel_cell = (i_sel_cell + 80) % 81; }
    if game_key_pressed(264) || game_key_pressed(40) { i_sel_cell = (i_sel_cell + 9) % 81; }
    if game_key_pressed(265) || game_key_pressed(38) { i_sel_cell = (i_sel_cell + 72) % 81; }

    // Typed clues (1..9 sets digit, 0/Space/Backspace clears) or Ctrl+V paste 81-char puzzle
    s_typed = game_text_input(i_win);
    if game_key_down(17) && game_key_pressed(86) {
      s_clip = str_trim(game_clipboard_get());
      if str_len(s_clip) > 0 {
        parse_clues(in s_clip, out l_clues);
        b_has_sol = false; b_valid = false;
        s_status = "Pasted 81-char puzzle clues from clipboard. Click SOLVE NOW!";
      }
    }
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

    // Click to select board cell
    if i_cx >= i_bx0 && i_cx < i_bx0 + 9 * i_csz && i_cy >= i_by0 && i_cy < i_by0 + 9 * i_csz {
      i_sc = int((i_cx - i_bx0) / i_csz);
      i_sr = int((i_cy - i_by0) / i_csz);
      i_sel_cell = i_sr * 9 + i_sc;
    }

    f_t += 0.016;
    l_cfg[2] = f_t;
    l_cfg[3] = f_spd;
    dispatch(render_sudoku_bg, i_rw, i_rh, out g_fb, in l_cfg);

    game_hud_begin(i_win);
    game_hud_rect(i_win, 0, 0, 1280, 68, 12, 18, 34, 236);
    game_hud_text(i_win, "SUDOKU BS9-HYPER [27-BIT BAND-SWAR + BOX-LINE LOCKING SOLVER]", 24, 22, 236, 246, 255, 2);
    ui.hud_badge(in i_win, in 1054, in 18, in 202, in 32, in select(b_valid, "VALID SOLUTION 81/81", "EDITING CLUES"), in 75, in 235, in 175);

    // Draw 9x9 Sudoku Grid
    for i_r in 0..9 {
      for i_c in 0..9 {
        i_idx = i_r * 9 + i_c;
        i_px = i_bx0 + i_c * i_csz;
        i_py = i_by0 + i_r * i_csz;
        b_sel = (i_idx == i_sel_cell);
        i_cl = int(l_clues[i_idx]);
        i_sv = int(l_sol[i_idx]);
        b_alt = ((int(i_r / 3) + int(i_c / 3)) % 2) == 0;
        i_bg_r = select(b_sel, 35, select(b_alt, 18, 26));
        i_bg_g = select(b_sel, 78, select(b_alt, 28, 38));
        i_bg_b = select(b_sel, 118, select(b_alt, 48, 62));
        game_hud_rect(i_win, i_px + 2, i_py + 2, i_csz - 4, i_csz - 4, i_bg_r, i_bg_g, i_bg_b, 225);
        if i_cl > 0 {
          game_hud_text(i_win, str(i_cl), i_px + 22, i_py + 18, 255, 255, 255, 2);
        } else if b_has_sol && i_sv > 0 {
          game_hud_text(i_win, str(i_sv), i_px + 22, i_py + 18, 90, 240, 175, 2);
        }
      }
    }
    // Draw crisp 3x3 box divider lines
    for i_k in 0..4 {
      i_off = i_k * 3 * i_csz;
      game_hud_rect(i_win, i_bx0 + i_off - 1, i_by0, 3, 9 * i_csz, 90, 210, 255, 230);
      game_hud_rect(i_win, i_bx0, i_by0 + i_off - 1, 9 * i_csz, 3, 90, 210, 255, 230);
    }

    // Right Panel: Stats + Action Buttons + Keypad + Presets
    ui.hud_card(in i_win, in 610, in 92, in 314, in 64, in "BS9-HYPER Solve Time", in ui.fmt_fixed2(in f_solve_us) + " us (" + ui.fmt_fixed4(in f_solve_ms) + " ms)", in 80, in 240, in 175);
    ui.hud_card(in i_win, in 940, in 92, in 316, in 64, in "Baseline MRV Comparison", in ui.fmt_fixed2(in f_base_us) + " us -> " + ui.fmt_fixed2(in f_spd) + "x Faster", in 105, in 205, in 255);
    ui.hud_card(in i_win, in 610, in 168, in 646, in 56, in "Search & Deduction Telemetry", in "BS9 Guesses=" + str(i_guesses) + " | Box-Line Rules=" + str(i_blr) + " | Baseline Nodes=" + str(i_base_nodes), in 250, in 185, in 75);

    b_trigger_solve = ui.hud_button(in i_win, in 610, in 238, in 204, in 50, in "SOLVE NOW", in false, in 70, in 235, in 155, in i_mx, in i_my, in i_cx, in i_cy) || game_key_pressed(257);
    if b_trigger_solve {
      f_t0 = clock_ms();
      b_has_sol = solve_bs9_hyper(in l_clues, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_other, out l_sol, out i_guesses, out i_blr);
      f_t1 = clock_ms();
      f_solve_ms = max(f_t1 - f_t0, 0.0001);
      f_solve_us = f_solve_ms * 1000.0;
      b_valid = b_has_sol && validate_sudoku_solution(in l_clues, in l_sol);
      if b_valid {
        f_b0 = clock_ms();
        b_hb = solve_baseline_mrv(in l_clues, out l_base_sol, out i_base_nodes);
        f_b1 = clock_ms();
        f_base_us = max((f_b1 - f_b0) * 1000.0, 0.1);
        f_spd = f_base_us / max(f_solve_us, 0.1);
        s_status = "Solved in " + ui.fmt_fixed2(in f_solve_us) + " us (" + ui.fmt_fixed4(in f_solve_ms) + " ms) | guesses=" + str(i_guesses) + " | VALID 81/81";
      } else {
        s_status = "No valid solution exists for the current clues!";
      }
    }

    if ui.hud_button(in i_win, in 830, in 238, in 204, in 50, in "BENCH x500", in false, in 95, in 195, in 255, in i_mx, in i_my, in i_cx, in i_cy) {
      i_nrep = 500;
      f_h0 = clock_ms();
      for i_w in 0..i_nrep {
        b_has_sol = solve_bs9_hyper(in l_clues, in l_row_mask, in l_box_mask, in l_col_mask, in l_peer_same, in l_peer_other, out l_sol, out i_guesses, out i_blr);
      }
      f_h1 = clock_ms();
      f_solve_ms = (f_h1 - f_h0) / float(i_nrep);
      f_solve_us = f_solve_ms * 1000.0;
      b_valid = b_has_sol && validate_sudoku_solution(in l_clues, in l_sol);

      f_b0 = clock_ms();
      for i_w in 0..i_nrep {
        b_hb = solve_baseline_mrv(in l_clues, out l_base_sol, out i_base_nodes);
      }
      f_b1 = clock_ms();
      f_base_us = ((f_b1 - f_b0) * 1000.0) / float(i_nrep);
      f_spd = f_base_us / max(f_solve_us, 0.05);
      s_status = "500-run avg: BS9=" + ui.fmt_fixed2(in f_solve_us) + " us vs Base=" + ui.fmt_fixed2(in f_base_us) + " us (" + ui.fmt_fixed2(in f_spd) + "x)!";
    }

    if ui.hud_button(in i_win, in 1050, in 238, in 206, in 50, in "CLEAR BOARD", in false, in 245, in 105, in 125, in i_mx, in i_my, in i_cx, in i_cy) {
      for i_k in 0..81 { l_clues[i_k] = 0.0; l_sol[i_k] = 0.0; }
      b_has_sol = false; b_valid = false; i_guesses = 0; i_blr = 0;
      s_status = "Cleared board. Enter clues via keyboard or keypad below, then click SOLVE NOW.";
    }

    if ui.hud_button(in i_win, in 610, in 300, in 314, in 44, in "PASTE 81-CHAR CLUES (Ctrl+V)", in false, in 190, in 140, in 255, in i_mx, in i_my, in i_cx, in i_cy) {
      s_clip = str_trim(game_clipboard_get());
      if str_len(s_clip) > 0 {
        parse_clues(in s_clip, out l_clues);
        b_has_sol = false; b_valid = false;
        s_status = "Loaded clues from clipboard! Click SOLVE NOW.";
      }
    }
    if ui.hud_button(in i_win, in 940, in 300, in 316, in 44, in "COPY SOLUTION TO CLIPBOARD", in false, in 85, in 225, in 190, in i_mx, in i_my, in i_cx, in i_cy) {
      s_copy = select(b_has_sol, grid_to_str(in l_sol), grid_to_str(in l_clues));
      game_clipboard_set(s_copy);
      s_status = "Copied 81-char grid to clipboard: " + str_slice(s_copy, 0, 27) + "...";
    }

    // On-screen Digit Keypad (1..9 + CLR)
    game_hud_text(i_win, "INPUT KEYPAD (Click cell -> click digit or type 1..9):", 610, 360, 175, 225, 255, 1);
    for i_d in 0..10 {
      i_kx = 610 + (i_d % 5) * 130;
      i_ky = 382 + int(i_d / 5) * 48;
      s_lbl = select(i_d < 9, str(i_d + 1), "CLR");
      if ui.hud_button(in i_win, in i_kx, in i_ky, in 122, in 40, in s_lbl, in false, in 95, in 205, in 245, in i_mx, in i_my, in i_cx, in i_cy) {
        l_clues[i_sel_cell] = float(select(i_d < 9, i_d + 1, 0));
        if i_d < 9 { i_sel_cell = (i_sel_cell + 1) % 81; }
        b_has_sol = false; b_valid = false;
      }
    }

    // 6 Preset Benchmark Puzzles
    game_hud_text(i_win, "BENCHMARK PRESETS (Click to load):", 610, 488, 175, 225, 255, 1);
    for i_p in 0..6 {
      i_px = 610 + (i_p % 3) * 218;
      i_py = 510 + int(i_p / 3) * 48;
      if ui.hud_button(in i_win, in i_px, in i_py, in 208, in 40, in get_preset_name(in i_p), in i_p == i_cur_preset, in 245, in 180, in 75, in i_mx, in i_my, in i_cx, in i_cy) {
        i_cur_preset = i_p;
        parse_clues(in get_preset_puzzle(in i_p), out l_clues);
        b_has_sol = false; b_valid = false;
        s_status = "Loaded preset: " + get_preset_name(in i_p) + ". Click SOLVE NOW or BENCH x500!";
      }
    }

    game_hud_rect(i_win, 610, 616, 646, 42, 12, 22, 38, 220);
    game_hud_text(i_win, s_status, 622, 630, 115, 240, 185, 1);
    ui.hud_bar(in i_win, in 36, in 658, in 540, in 14, in clamp(f_spd / 12.0, 0.05, 1.0), in 80, in 240, in 175);
    game_hud_text(i_win, "Click cell + type 1..9 | Arrows: Move | Enter: Solve | ESC: Exit", 36, 684, 210, 225, 242, 1);

    game_hud_end(i_win);
    game_present(i_win, in g_fb, -1.0, 0.0, 0.0, 0.0, true);
    game_sleep_ms(16);
  }

  game_destroy(i_win);
  return 0;
}
