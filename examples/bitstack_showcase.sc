// stackC v4.5 Bitstack & Parallel Bitwise Showcase
// Demonstrates call-stack-relative bit-shifting, @call(mode: bitframe, pack: bit),
// optimized switch / switch @call(4) / switch @bit, SWAR 4-lane RGBA, Morton 2D/3D,
// ZigZag delta compression, Bayer ordered dither & GF(2^8)/FFT/CA math.

@app(name: "Bitstack Showcase", version: "1.0", kind: "demo", icon: "proc:bitstack");
@sandbox(offline, strict_files);
@mem(2MB);
@cache(32KB);
@call(32KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack bit_arena(256KB, cache: 16KB, pack: bit);

include "std/bitops" as bo;
include "std/compress" as comp;
include "std/extmath" as em;

@components {
  bo: +[bit_morton_tile_idx, bit_switch_lut4, swar_color_mul, bit_proc_micrograin, bit_bitset_set, bit_bitset_test, bit_bitset_popcnt_list];
  comp: +[zigzag_delta_encode_list, zigzag_delta_decode_list, morton_grid_pack, bitplane_pack4, bitplane_unpack4, call_proc_decode_step];
  em: +[bit_fast_ilog2, bit_popcnt_hamming, bit_fft_rev_idx, bit_galois_mul8, bit_ca_rule_step];
}

// Pure tiny leaf helper (auto-inlined by optimizer!)
fn leaf_bias(in i_x, in i_b) -> i64 => i_x * 3 + i_b;

// Tail-recursive summation for TCO verification
@max_depth(32)
fn tail_sum(in i_n, in i_acc) -> i64 {
  if i_n <= 0 { return i_acc; }
  return tail_sum(in i_n - 1, in i_acc + i_n);
}

// Call-stack-relative recursive procedural tree decoder:
// each call depth automatically shifts its own 4-bit opcode window!
@max_depth(8)
fn proc_tree_eval(in i_seed, in i_lvl, in i_max_lvl) -> i64 {
  i_d = call_depth();
  i_weight = 0;
  switch @call(4) i_seed {
    case 0 => i_weight = 3;
    case 1, 2 => i_weight = 7 + i_d;
    case 3..7 => i_weight = 11 + bit_and(call_bit_hash(i_seed), 3);
    default => i_weight = 15;
  }
  if i_lvl >= i_max_lvl {
    return i_weight;
  }
  i_sub = call_shl(i_weight, 0);
  return i_weight + proc_tree_eval(in i_seed, in i_lvl + 1, in i_max_lvl) + bit_and(i_sub, 15);
}

fn dispatch_bit_flags(in i_mask) -> i64 {
  i_tag = 0;
  switch @bit i_mask {
    case 0 => i_tag = 100;
    case 1..3 => i_tag = 200;
    case 4, 5 => i_tag = 300;
    default => i_tag = -1;
  }
  return i_tag;
}

fn main() -> i64 {
  b_f0 = true; b_f1 = false; b_f2 = true; b_f3 = true;

  // 1. Call-stack-relative frame packing + recursive switch @call(4)
  i_frame0 = call_pack_frame(0, 5, 4);
  i_tree = proc_tree_eval(in 0x15234, in 0, in 2);
  i_inline_v = leaf_bias(in 10, in 4);
  i_tco_v = tail_sum(in 20, in 0);

  // 2. Hardware/SWAR parallel bitwise + switch @bit
  i_flag_score = dispatch_bit_flags(in 0x18);
  i_swar_a = comp.bitplane_pack4(in 10, in 20, in 30, in 40);
  i_swar_b = comp.bitplane_pack4(in 2, in 4, in 6, in 8);
  i_swar_sum = swar_add4(i_swar_a, i_swar_b);
  i_swar_col = swar_rgba_lerp(0x102030FF, 0x90A0B0FF, 128);
  i_tint = bo.swar_color_mul(in i_swar_col, in 192);

  // 3. Morton Z-order + ZigZag delta + Bitset + Rendering bit accelerators
  i_m3 = comp.morton_grid_pack(in 5, in 3, in 2);
  i_mx = bit_morton3_dec(i_m3, 0);
  i_tile = bo.bit_morton_tile_idx(in 13, in 7, in 2);
  f_bayer = bit_bayer4(3, 2);
  f_grain = bo.bit_proc_micrograin(in 5, in 9, in 2, in 0.05);
  i_sdf64 = bit_pack_sdf64(1, 3, vec3(1.5, -0.5, 2.0), -10.0, 10.0);
  w_sdf_p = bit_unpack_sdf_pos(i_sdf64, -10.0, 10.0);

  l_raw[16] @stack(bit_arena) = [100.0, 103.0, 99.0, 104.0, 101.0];
  l_enc[16] @stack(bit_arena) = [];
  l_dec[16] @stack(bit_arena) = [];
  comp.zigzag_delta_encode_list(in l_raw, out l_enc);
  comp.zigzag_delta_decode_list(in l_enc, out l_dec);

  l_bs[4] @stack(bit_arena) = [0.0, 0.0, 0.0, 0.0];
  bo.bit_bitset_set(inout l_bs, in 3);
  bo.bit_bitset_set(inout l_bs, in 55);
  i_bpop = bo.bit_bitset_popcnt_list(in l_bs);

  // 4. Scientific & DSP bit math (GF(2^8), FFT bit-reverse, Rule-30 CA)
  i_gf = em.bit_galois_mul8(in 0x57, in 0x83);
  i_rev = em.bit_fft_rev_idx(in 6, in 4);
  i_ca = em.bit_ca_rule_step(in 0x100, in 30);

  if i_frame0 != 5 || i_inline_v != 34 || i_tco_v != 210 { return 1; }
  if i_flag_score != 200 || comp.bitplane_unpack4(in i_swar_sum, in 2) != 36 { return 2; }
  if i_mx != 5 || int(l_dec[4]) != 101 || i_bpop != 2 { return 3; }
  if i_gf != 193 || i_rev != 6 || i_ca == 0 { return 4; }
  if !b_f0 || b_f1 || !b_f2 || !b_f3 { return 5; }
  if length(w_sdf_p - vec3(1.5, -0.5, 2.0)) > 0.01 { return 6; }

  print("BITSTACK SHOWCASE OK tree=" + str(i_tree) + " tint=" + str(i_tint) + " tile=" + str(i_tile) + " bayer=" + str(f_bayer) + " grain=" + str(f_grain));
  return 0;
}
