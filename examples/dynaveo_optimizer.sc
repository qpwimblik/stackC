// stackC v4.7 Dynaveo Multi-List Binary-Conditional Parallel Optimizer Showcase
// Demonstrates binary conditionality lists (bits=...), cross-list cjump/ngate/goto,
// parallel std::thread::scope lane execution, selective DV1{...} chaining ignoring
// unneeded fields, and deterministic Neural Notes (nscore / sc_neural_note).

@app(name: "Dynaveo Optimizer", version: "1.0", kind: "demo", icon: "proc:dynaveo");
@sandbox(offline, strict_files);
@mem(4MB);
@cache(32KB);
@call(32KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

include "std/dynaveo" as dv;
include "std/polynum" as pn;

@components {
  dv: +[dv_run, dv_pipe, dv_get, dv_get_f64, dv_note_add, dv_note_score, dv_note_list];
  pn: +[poly_best_pow2_sides, poly_hex_caustic];
}

fn main() -> i64 {
  // 1. Seed deterministic small neural notes favoring power-of-2 polygons & 540p upscaling
  s_rst = sc_neural_note("reset");
  s_n1 = dv.dv_note_add(in "pow2_shift", in 0.65, in 0.92, in 0.90, in 0.70, in 1.0, in "d=16 shift >> 4");
  s_n2 = dv.dv_note_add(in "scale540", in 0.55, in 0.95, in 0.75, in 0.85, in 1.0, in "960x540 upscaled");
  f_ns = dv.dv_note_score(in 0.92, in 0.90, in 0.70, in 1.0);
  if f_ns <= 0.6 { return 1; }

  // 2. Binary-conditional sequential trace across 2 lists using cjump + cross-list goto + ngate
  s_seq = dv.dv_run(in "seq bits=010 L0[0: k=poly_sq(4,64), emit(k=k,step0=1,score=0.5) -> cjump(1, stop); 1: emit(step1=2) -> goto(1, 0)] L1[0: c=poly_enc(18,4,64), emit(c=c,routed=1,score=0.9) -> ngate(0.92,0.9,0.7,1.0,0.6,stop,1); 1: emit(fallback=1) -> stop]");
  s_seq_c = dv.dv_get(in s_seq, in "c");
  if s_seq_c != "393" { return 2; }

  // 3. Parallel multi-list sweep exploring skewed compression strategies + complex DV1 output
  s_stage1 = dv.dv_run(in "par bound=32 bits=101 L0[0: a=4, b=64, s=18, pk=poly_enc(s,a,b), tri=poly_enc(3,a,b), gain=tri/pk, emit(best_s=s, a_max=a, b_max=b, pk=pk, gain=gain, unused_a=111, unused_b=222, score=nscore(0.92,0.90,0.70,1.0)) -> cjump(1, stop); 1: emit(pow2=1) -> stop] L1[0: a=4, b=64, s=3, pk=poly_enc(s,a,b), emit(best_s=s, a_max=a, b_max=b, pk=pk, gain=1.0, extra_noise=999, score=0.40) -> stop] L2[0: a=4, b=64, s=10, pk=poly_enc(s,a,b), tri=poly_enc(3,a,b), gain=tri/pk, emit(best_s=s, a_max=a, b_max=b, pk=pk, gain=gain, score=0.78) -> stop]");
  f_g1 = dv.dv_get_f64(in s_stage1, in "gain");
  if f_g1 < 5.0 { return 3; }

  // 4. Chain Stage 1 complex output into Stage 2 selectively projecting ONLY (best_s, a_max, b_max)
  //    while cleanly ignoring unused_a, unused_b, extra_noise, trace, L0.*/L1.*/L2.*, and hash!
  s_stage2 = dv.dv_pipe(in "par use(best_s, a_max, b_max) L0[0: p=poly_enc(best_s, a_max, b_max), emit(verified_pk=p, best_s=best_s, score=0.99) -> stop] L1[0: d=poly_dec_b(best_s, poly_enc(best_s, a_max, b_max)), emit(chk_b=d, score=0.80) -> stop]", in s_stage1);
  if dv.dv_get(in s_stage2, in "verified_pk") != "393" { return 4; }
  if dv.dv_get(in s_stage2, in "ignored") == "0" { return 5; }

  i_p2s = pn.poly_best_pow2_sides(in 4, in 64);
  if i_p2s != 18 { return 6; }

  print("DYNAVEN OPTIMIZER OK best_s=" + dv.dv_get(in s_stage2, in "best_s") + " verified_pk=" + dv.dv_get(in s_stage2, in "verified_pk") + " ignored=" + dv.dv_get(in s_stage2, in "ignored") + " nscore=" + str(f_ns) + " hash=" + dv.dv_get(in s_stage2, in "hash"));
  return 0;
}
