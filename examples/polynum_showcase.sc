// stackC v4.6 Poly-Numeral Transformation Engine Showcase
// Demonstrates exact O(1) u128 bijections across Triangle, Square, General s-gonal,
// Chebyshev L-Shell, Centered Hexagonal Spiral, Centered Diamond Spiral, 3D Tetrahedral,
// 3D Square Pyramidal, 3D Cubic, Skewed Pair Compression, and Procedural Diversity.

@app(name: "PolyNumeral Showcase", version: "1.0", kind: "demo", icon: "proc:polynum");
@sandbox(offline, strict_files);
@mem(2MB);
@cache(32KB);
@call(32KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack poly_arena(256KB, cache: 16KB, pack: bit);

include "std/polynum" as pn;
include "std/compress" as comp;

@components {
  pn: +[poly_best_sides, poly_pair_enc_signed, poly_pair_dec_signed_x, poly_pair_dec_signed_y, poly_hash_triple_x, poly_hash_triple_y, poly_hash_triple_z, poly_hex_cell_id, poly_hex_caustic, poly_skew_delta_encode_list, poly_skew_delta_decode_list, poly_rle_pack_list, poly_rle_unpack_list, poly_voxel_pack_list, poly_voxel_unpack_list, poly4_pack_pair, poly4_snake_pack_pair, poly4_swar_split_a, poly4_swar_split_b, poly4_swar_fuse, poly4_swar_conflicts];
  comp: +[poly_pair_compress_list, poly_pair_decompress_list, poly_triple_pack3, poly_triple_unpack3, poly_compress_bits_est];
}

@max_depth(8)
fn call_poly_walk(in i_d, in i_x, in i_y) -> i64 {
  i_pk = poly_call_enc(i_x, i_y);
  if i_d <= 0 { return i_pk; }
  return bit_xor(i_pk, call_poly_walk(in i_d - 1, in i_x + 1, in i_y + 2));
}

fn main() -> i64 {
  // 1. Exact user series check: Triangle (1..10) & Square (1..10)
  i_tri_ok = 1;
  if poly_tri_dec_a(1) != 1 || poly_tri_dec_b(1) != 1 { i_tri_ok = 0; }
  if poly_tri_dec_a(2) != 1 || poly_tri_dec_b(2) != 2 { i_tri_ok = 0; }
  if poly_tri_dec_a(3) != 2 || poly_tri_dec_b(3) != 1 { i_tri_ok = 0; }
  if poly_tri_dec_a(10) != 4 || poly_tri_dec_b(10) != 1 { i_tri_ok = 0; }

  i_sq_ok = 1;
  if poly_sq_dec_a(1) != 1 || poly_sq_dec_b(1) != 1 { i_sq_ok = 0; }
  if poly_sq_dec_a(2) != 1 || poly_sq_dec_b(2) != 3 { i_sq_ok = 0; }
  if poly_sq_dec_a(3) != 1 || poly_sq_dec_b(3) != 2 { i_sq_ok = 0; }
  if poly_sq_dec_a(4) != 2 || poly_sq_dec_b(4) != 1 { i_sq_ok = 0; }
  if poly_sq_dec_a(5) != 1 || poly_sq_dec_b(5) != 5 { i_sq_ok = 0; }
  if poly_sq_dec_a(7) != 2 || poly_sq_dec_b(7) != 3 { i_sq_ok = 0; }
  if poly_sq_dec_a(10) != 1 || poly_sq_dec_b(10) != 7 { i_sq_ok = 0; }
  if i_tri_ok == 0 || i_sq_ok == 0 { return 1; }

  // 2. Exhaustive 1..200 bijection verification across all shapes
  i_s = 0; i_n = 0;
  l_sides[8] @stack(poly_arena) = [3, 4, 5, 6, 8, 12];
  for i_s in 0..6 {
    i_poly = int(l_sides[i_s]);
    for i_n in 1..201 {
      i_a = poly_dec_a(i_poly, i_n);
      i_b = poly_dec_b(i_poly, i_n);
      if poly_enc(i_poly, i_a, i_b) != i_n { return 2; }
    }
  }
  for i_n in 1..201 {
    if poly_cheb_enc(poly_cheb_dec_a(i_n), poly_cheb_dec_b(i_n)) != i_n { return 3; }
    if poly_hex_enc(poly_hex_dec_q(i_n), poly_hex_dec_r(i_n)) != i_n { return 4; }
    if poly_dia_enc(poly_dia_dec_x(i_n), poly_dia_dec_y(i_n)) != i_n { return 5; }
    if poly_tet_enc(poly_tet_dec(i_n, 0), poly_tet_dec(i_n, 1), poly_tet_dec(i_n, 2)) != i_n { return 6; }
    if poly_pyr_enc(poly_pyr_dec(i_n, 0), poly_pyr_dec(i_n, 1), poly_pyr_dec(i_n, 2)) != i_n { return 7; }
    if poly_cube_enc(poly_cube_dec(i_n, 0), poly_cube_dec(i_n, 1), poly_cube_dec(i_n, 2)) != i_n { return 8; }
  }

  // 3. Adaptive s* compression benchmark on skewed pairs (a in 1..4, b in 1..64)
  i_s_opt = pn.poly_best_sides(in 4, in 64);
  i_n_cantor = poly_enc(3, 4, 64);
  i_n_opt = poly_enc(i_s_opt, 4, 64);
  i_bits_tri = comp.poly_compress_bits_est(in 3, in 4, in 64);
  i_bits_opt = comp.poly_compress_bits_est(in i_s_opt, in 4, in 64);
  if i_n_opt >= i_n_cantor { return 9; }

  // 4. Skewed RLE & 3D Voxel list round-trips
  l_raw[32] @stack(poly_arena) = [2, 2, 2, -5, -5, -5, -5, 11, 11, 0, 0, 0];
  l_rle[16] @stack(poly_arena) = [];
  l_back[32] @stack(poly_arena) = [];
  pn.poly_rle_pack_list(in l_raw, out l_rle, in i_s_opt);
  pn.poly_rle_unpack_list(in l_rle, out l_back, in i_s_opt);
  if l_back.len() != l_raw.len() || int(l_back[3]) != -5 { return 10; }

  l_vx[8] @stack(poly_arena) = [-2, 0, 4];
  l_vy[8] @stack(poly_arena) = [1, -3, 2];
  l_vz[8] @stack(poly_arena) = [5, 1, -4];
  l_vpk[8] @stack(poly_arena) = [];
  l_ox[8] @stack(poly_arena) = [];
  l_oy[8] @stack(poly_arena) = [];
  l_oz[8] @stack(poly_arena) = [];
  pn.poly_voxel_pack_list(in l_vx, in l_vy, in l_vz, out l_vpk);
  pn.poly_voxel_unpack_list(in l_vpk, out l_ox, out l_oy, out l_oz);
  if int(l_ox[2]) != 4 || int(l_oy[1]) != -3 || int(l_oz[0]) != 5 { return 11; }

  // 5. Procedural diversity & call-relative poly encoding
  i_hex = pn.poly_hex_cell_id(in 3.4, in 1.9, in 1.0);
  f_caus = pn.poly_hex_caustic(in 2.1, in 1.4, in 0.5);
  f_tx = pn.poly_hash_triple_x(in 42, in -3, in 7);
  f_ty = pn.poly_hash_triple_y(in 42, in -3, in 7);
  f_tz = pn.poly_hash_triple_z(in 42, in -3, in 7);
  i_cp = call_poly_walk(in 3, in -2, in 5);
  if i_hex <= 0 || f_caus < 0.0 || f_tx < 0.0 || f_ty < 0.0 || f_tz < 0.0 || i_cp == 0 { return 12; }

  // 6. Parallel 4b <-> 2x2b, 2b <-> 2x1b, & 8b <-> 2x4b SWAR Tower Verification
  i_sw_word = 81985529216486895; // 0x0123456789ABCDEF
  i_c4 = poly4_cheb_enc16(i_sw_word);
  if poly4_cheb_dec16(i_c4) != i_sw_word { return 13; }
  i_s4 = poly4_snake_enc16(i_sw_word);
  if poly4_snake_dec16(i_s4) != i_sw_word { return 14; }
  i_sa = pn.poly4_swar_split_a(in i_sw_word);
  i_sb = pn.poly4_swar_split_b(in i_sw_word);
  if pn.poly4_swar_fuse(in i_sa, in i_sb) != i_sw_word { return 15; }
  i_conf = pn.poly4_swar_conflicts(in i_sw_word);
  if bit_popcnt(i_conf) != 3 { return 16; }
  if poly2_cheb_enc32(poly2_cheb_dec32(i_sw_word)) != i_sw_word { return 17; }
  if poly8_snake_enc8(poly8_snake_dec8(i_sw_word)) != i_sw_word { return 18; }
  if pn.poly4_pack_pair(in 3, in 1) != 14 || pn.poly4_snake_pack_pair(in 3, in 1) != 10 { return 19; }

  print("POLYNUM SHOWCASE OK s_opt=" + str(i_s_opt) + " poly=" + str(i_n_opt) + "/" + str(i_n_cantor) + " bits=" + str(i_bits_opt) + "/" + str(i_bits_tri) + " hex=" + str(i_hex) + " caus=" + str(f_caus) + " swar_conf=" + str(bit_popcnt(i_conf)));
  return 0;
}
