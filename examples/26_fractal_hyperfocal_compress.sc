// Fractal, Hyper-Focal, Algorithmically Adaptive Procedural & Multi-Scheme Compression Lab
// Demonstrates unified compression across Games, Science/Math Demos, and Offline Apps

@app(name: "FractalHypCompressLab", version: "1.0", kind: "science", ai_actions: "status,smoke");
@sandbox(offline, strict_files);
@mem(4MB);
@cache(32KB);
@call(32KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack comp_buf(1MB, cache: 16KB, pack: bit);

include "std/fractal" as fr;
include "std/compress" as cp;
include "std/hyperbolic" as hyp;
include "std/polynum" as pn;

@components {
  fr: +[fractal_mandel_smooth, fractal_julia_field, fractal_ifs_affine_step, hyperfocal_lod_octaves, fractal_fbm_adaptive, fractal_ridged_multifractal, fractal_domain_warp, fractal_block_fit_scale, fractal_block_pack, fractal_block_unpack_dom, fractal_block_unpack_scale, fractal_block_unpack_off, hyperfocal_quant_pack, hyperfocal_quant_unpack, adaptive_scheme_pick];
  cp: +[haar_wavelet_encode_list, haar_wavelet_decode_list, haar_threshold_prune, chebyshev_fit4_list, chebyshev_eval4, rle_delta_hybrid_encode, rle_delta_hybrid_decode, lz_pack_str, lz_unpack_str, varint_zigzag_bits_est];
  hyp: +[hyp_conic_r, hyp_poincare_to_lorentz];
  pn: +[poly_hyp_focal_sides, poly_hyp_fwd_conic, poly_hyp_inv_conic];
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  if s_ai == "status" {
    print("{\"app\":\"FractalHypCompressLab\",\"version\":\"1.0\",\"kind\":\"science\",\"offline\":true}");
    return 0;
  }
  // 1. GAMES: Hyper-Focal Adaptive Procedural LOD + Domain-Warped Ridged Multifractal + IFS Block Fit
  i_oct_near = fr.hyperfocal_lod_octaves(in 1.5, in 1.0, in 1.45, in 8);
  i_oct_far = fr.hyperfocal_lod_octaves(in 42.0, in 1.0, in 1.45, in 8);
  p_warp = fr.fractal_domain_warp(in vec2(1.4, -0.7), in 0.35, in 3);
  f_terr = fr.fractal_fbm_adaptive(in p_warp, in 2.5, in 1.0, in 8) + fr.fractal_ridged_multifractal(in p_warp, in 2.05, in 1.2, in 4);
  p_ifs = fr.fractal_ifs_affine_step(in vec2(0.5, 0.25), in 0.5, in -0.25, in 0.25, in 0.5, in 0.1, in 0.2);

  i_hpk = fr.hyperfocal_quant_pack(in vec2(0.18, -0.14), in 1.45, in 1.0);
  p_hrec = fr.hyperfocal_quant_unpack(in i_hpk, in 1.45, in 1.0);
  f_hf_err = length(vec2(0.18, -0.14) - p_hrec);

  l_dom[16] @stack(comp_buf) = [];
  l_rng[16] @stack(comp_buf) = [];
  i_i = 0;
  for i_i in 0..8 {
    l_dom.push(float(i_i) * 0.10 + 0.05);
    l_rng.push(float(i_i) * 0.06 + 0.22);
  }
  p_so = fr.fractal_block_fit_scale(in l_dom, in l_rng);
  i_bpk = fr.fractal_block_pack(in 42, in 3, in p_so.x, in p_so.y);
  i_didx = fr.fractal_block_unpack_dom(in i_bpk);
  f_bscl = fr.fractal_block_unpack_scale(in i_bpk);
  f_boff = fr.fractal_block_unpack_off(in i_bpk);

  // 2. SCIENCE & MATH DEMOS: Escape-Time Fractals + Poly-Numeral Conic + Haar Wavelet + Chebyshev Fit
  f_mand = fr.fractal_mandel_smooth(in -0.745, in 0.186, in 80);
  f_jul = fr.fractal_julia_field(in 0.2, in -0.3, in -0.7, in 0.27015, in 64);
  f_conic = hyp.hyp_conic_r(in 1.0, in 1.45, in 0.3);
  w_lor = hyp.hyp_poincare_to_lorentz(in vec2(0.25, 0.15));
  i_psides = pn.poly_hyp_focal_sides(in 4, in 64, in 1.45);
  p_polypt = pn.poly_hyp_fwd_conic(in i_psides, in 17, in 1.45, in 1.0);
  i_polyinv = pn.poly_hyp_inv_conic(in i_psides, in p_polypt, in 1.45, in 1.0);

  l_wave[32] @stack(comp_buf) = [];
  l_wa[16] @stack(comp_buf) = [];
  l_wd[16] @stack(comp_buf) = [];
  l_wrec[32] @stack(comp_buf) = [];
  for i_i in 0..16 {
    l_wave.push(sin(float(i_i) * 0.25) * 1.5 + cos(float(i_i) * 0.12) * 0.4);
  }
  v_cheb = cp.chebyshev_fit4_list(in l_wave);
  f_cheb_mid = cp.chebyshev_eval4(in 0.0, in v_cheb);
  cp.haar_wavelet_encode_list(in l_wave, out l_wa, out l_wd);
  i_pruned = cp.haar_threshold_prune(inout l_wd, in 0.001);
  cp.haar_wavelet_decode_list(in l_wa, in l_wd, out l_wrec);
  f_haar_err = 0.0;
  for i_i in 0..16 {
    f_haar_err = max(f_haar_err, abs(l_wave[i_i] - l_wrec[i_i]));
  }

  // 3. APPS: Adaptive Multi-Scheme Selection + Exact Lossless RLE-Delta Hybrid + LZSS
  i_sch_game = fr.adaptive_scheme_pick(in 0.35, in 0.65, in 0.40, in false);
  i_sch_sci = fr.adaptive_scheme_pick(in 0.55, in 0.88, in 0.30, in false);
  i_sch_app = fr.adaptive_scheme_pick(in 0.28, in 0.20, in 0.15, in true);

  l_recs[32] @stack(comp_buf) = [];
  l_rpack[64] @stack(comp_buf) = [];
  l_rdec[32] @stack(comp_buf) = [];
  for i_i in 0..24 {
    l_recs.push(float(1000 + int(i_i / 6) * 10 + i_i * 3));
  }
  i_zzbits = cp.varint_zigzag_bits_est(in l_recs);
  cp.rle_delta_hybrid_encode(in l_recs, out l_rpack);
  cp.rle_delta_hybrid_decode(in l_rpack, out l_rdec);
  i_app_err = 0;
  for i_i in 0..24 {
    if int(l_recs[i_i]) != int(l_rdec[i_i]) { i_app_err += 1; }
  }
  s_msg = "record=ok;record=ok;record=ok;scheme=multi";
  s_lz = cp.lz_pack_str(in s_msg);
  s_unlz = cp.lz_unpack_str(in s_lz);
  b_lz_ok = s_unlz == s_msg;

  if i_didx != 42 || i_polyinv != 17 || i_app_err != 0 || !b_lz_ok || f_hf_err > 0.001 || f_haar_err > 0.002 {
    print("FAIL didx=" + str(i_didx) + " pinv=" + str(i_polyinv) + " app_err=" + str(i_app_err));
    return 1;
  }

  print("FRACTAL_HYPERFOCAL_COMPRESS_OK oct=" + str(i_oct_near) + "->" + str(i_oct_far) +
    " terr=" + str(f_terr) + " ifs_x=" + str(p_ifs.x) + " hf_err=" + str(f_hf_err) +
    " bfit=(" + str(f_bscl) + "," + str(f_boff) + ") mand=" + str(f_mand) + " jul=" + str(f_jul) +
    " conic=" + str(f_conic) + " lor_z=" + str(w_lor.z) + " pinv=" + str(i_polyinv) +
    " cheb=" + str(f_cheb_mid) + " pruned=" + str(i_pruned) + " haar_err=" + str(f_haar_err) +
    " schemes=" + str(i_sch_game) + "," + str(i_sch_sci) + "," + str(i_sch_app) +
    " zzbits=" + str(i_zzbits) + " app_err=" + str(i_app_err) + " lz_ok=" + str(b_lz_ok));
  return 0;
}
