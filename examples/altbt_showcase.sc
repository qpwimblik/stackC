// stackC v4.8 Alternating Binary-Trinary (BT / TB / BBT / BTB) & 21-Lane SWAR Showcase
// Demonstrates all 4 counting bases, exact 64-bit SWAR operations without carry bleed,
// BTB-64 exact 6x6 spatial hierarchy, BBT-57 tagged trees, and call-relative tree stepping.

@app(name: "AltBT SWAR64", version: "1.0", kind: "demo", icon: "proc:altbt");
@sandbox(offline, strict_files);
@mem(2MB);
@cache(16KB);
@call(16KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

include "std/altbt" as ab;
include "std/bitops" as bo;

@components {
  ab: +[altbt_btb64_tile_idx, altbt_btb64_query, altbt_btb64_prune, altbt_btb64_leaf_count, altbt_bbt_tag_pack, altbt_bbt_tag_get, altbt_path_push, altbt_path_pop];
  bo: +[bit_btb64_tile_mask];
}

@max_depth(8)
fn dispatch_walk(in i_mode, in i_code, in i_steps_left) -> i64 {
  i_d = altbt_call_step(i_mode, i_code);
  if i_steps_left <= 1 { return i_d; }
  return i_d + 10 * dispatch_walk(in i_mode, in i_code, in i_steps_left - 1);
}

fn main() -> i64 {
  // 1. Verify exact digit strings across all 4 alternating counting systems
  if altbt_str(0, 7) != "101" { return 1; }
  if altbt_str(1, 7) != "101" || altbt_str(1, 5) != "12" { return 2; }
  if altbt_str(2, 8) != "32" || altbt_str(2, 9) != "111" { return 3; }
  if altbt_str(3, 9) != "23" || altbt_str(3, 10) != "111" { return 4; }

  // 2. Pack/unpack round-trips across all 4 modes
  i_k = 0;
  for i_k in 0..4 {
    i_pk = altbt_pack(i_k, 12345);
    if altbt_unpack(i_k, i_pk) != 12345 { return 10 + i_k; }
  }

  // 3. 21-lane 63-bit SWAR arithmetic, GF(3) XOR, trit rotation & BT <-> TB swap
  i_pa = altbt_pack(0, 17);
  i_pb = altbt_pack(0, 29);
  i_add = altbt_swar_add(i_pa, i_pb);
  if altbt_swar_sub(i_add, i_pb) != i_pa { return 20; }
  i_r1 = altbt_swar_rot_trit(altbt_swar_rot_trit(altbt_swar_rot_trit(i_pa, 1), 1), 1);
  if i_r1 != i_pa { return 21; }
  if altbt_swar_flip_bit(altbt_swar_flip_bit(i_pa)) != i_pa { return 22; }
  i_sw = altbt_swar_swap(i_pa, 1);
  if altbt_swar_swap(i_sw, 0) != i_pa { return 23; }
  if altbt_swar_bits_pext(i_pa, 0) != altbt_swar_bits_pext(i_sw, 1) { return 24; }
  if bit_popcnt(altbt_swar_trits_eq(i_pa, i_pa)) != 21 { return 25; }

  // 4. BTB-64 exact 6x6 spatial hierarchy (1+3+6+18+36 = 64 bits in one i64)
  i_t0 = ab.altbt_btb64_tile_idx(in 0, in 1);
  i_t1 = ab.altbt_btb64_tile_idx(in 4, in 5);
  i_tree = altbt_btb64_propagate(bit_or(bit_shl(1, i_t0), bit_shl(1, i_t1)));
  if !ab.altbt_btb64_query(in i_tree, in 1) { return 30; }
  if ab.altbt_btb64_query(in i_tree, in 2) { return 31; }
  if !ab.altbt_btb64_query(in i_tree, in 3) { return 32; }
  if ab.altbt_btb64_leaf_count(in i_tree, in 0) != 2 { return 33; }
  i_pruned = ab.altbt_btb64_prune(in i_tree, in 1);
  if ab.altbt_btb64_leaf_count(in i_pruned, in 0) != 1 { return 34; }
  if bo.bit_btb64_tile_mask(in 0, in 1) == 0 { return 35; }

  // 5. BBT-57 7-bit tagged tree + bijective child/parent/dual_step + call-relative walk
  i_c1 = ab.altbt_path_push(in 3, in 0, in 2);
  i_c2 = ab.altbt_path_push(in 3, in i_c1, in 1);
  if ab.altbt_path_pop(in 3, in i_c2) != i_c1 { return 40; }
  if altbt_bij_dual_step(2, 8) != 3 { return 41; }
  i_tag = ab.altbt_bbt_tag_pack(in altbt_pack(2, 55), in 42);
  if ab.altbt_bbt_tag_get(in i_tag) != 42 { return 42; }
  i_walk = dispatch_walk(in 3, in 64, in 3);
  if i_walk != 111 { return 43; }
  if altbt_call_step(3, 142) != altbt_digit(3, 142, call_depth()) { return 44; }

  // 6. v12.0 Parallel Bit-Manipulation: 32-way Kleene/Avizienis Balanced Ternary, 21-lane SWAR Gray & Morton23
  i_ba = altbt_bal32_pack(0x00FF000F, 0x0F0000F0);
  i_bb = altbt_bal32_pack(0x000FF0FF, 0x00F00F00);
  i_band = altbt_bal32_and(i_ba, i_bb);
  if altbt_bal32_not(i_band) != altbt_bal32_or(altbt_bal32_not(i_ba), altbt_bal32_not(i_bb)) { return 50; }
  if altbt_bal32_dot(i_ba, i_bb) == 0 && i_ba == 0 { return 51; }
  i_g21 = altbt_swar_gray_enc(i_pa);
  if altbt_swar_gray_dec(i_g21) != i_pa { return 52; }
  if altbt_gray_dec(0, altbt_gray_enc(0, 777)) != 777 || altbt_gray_dec(1, altbt_gray_enc(1, 777)) != 777 { return 53; }
  i_m23 = altbt_morton23_enc(19, 42, 2);
  if altbt_morton23_dec(i_m23, 0) != 19 || altbt_morton23_dec(i_m23, 1) != 42 || altbt_morton23_dec(i_m23, 2) != 2 { return 54; }
  if altbt_bij_depth(0, 0) != 0 || altbt_bij_depth(1, 1) != 1 { return 55; }

  print("ALTBT SHOWCASE OK bt7=" + altbt_str(0, 7) + " btb10=" + altbt_str(3, 10) + " pop64=" + str(bit_popcnt(i_tree)) + " tag=" + str(ab.altbt_bbt_tag_get(in i_tag)));
  return 0;
}
