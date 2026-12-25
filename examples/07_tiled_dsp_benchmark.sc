// Example 07: Full End-to-End Parallel Cache-Window DSP + SIMD Benchmark
@mem(32KB);
@cache(4KB);
@call(2KB);

include "std/simd" as simd;
include "std/dsp" as dsp;

@budget(mem: 8KB, cache: 2KB, call: 512B)
functio process_band(in l_band, out l_filtered, reduce(+) f_band_rms) -> void {
  region @cache(1536B) {
    pin l_band -> @cache[0];
    l_tmp_taps[8] @cache = [0.4, 0.3, 0.2, 0.1];
    dsp.fir4(in l_band, in l_tmp_taps, out l_filtered);
    pin l_filtered -> @cache[1];
    v_tmp_a = vec(pipe(l_filtered[0]), pipe(l_filtered[1]), pipe(l_filtered[2]), pipe(l_filtered[3]));
    v_tmp_sq = simd.vmul(in v_tmp_a, in v_tmp_a);
    f_band_rms += simd.vsum(in v_tmp_sq);
  }
}

fn main() -> f64 {
  l_ch0 = [1.0, 2.0, 3.0, 4.0, 2.0, 1.0];
  l_ch1 = [0.5, 1.5, 2.5, 3.5, 1.5, 0.5];
  l_out0[16] = [];
  l_out1[16] = [];
  f_total_sq = 0.0;

  par {
    functio process_band(in l_ch0, out l_out0, reduce(+) f_total_sq);
    functio process_band(in l_ch1, out l_out1, reduce(+) f_total_sq);
  }

  print("filtered ch0:", l_out0);
  print("filtered ch1:", l_out1);
  print("total_sq:", f_total_sq);
  clear l_ch0 l_ch1;
  return f_total_sq;
}

@components {
  simd: +[vmul, vsum], -[vsplat, vadd, vsub, vdot, vscale, vfma];
  dsp:  +[fir4], -[rms, normalize, ema_filter, peak_detect];
}
