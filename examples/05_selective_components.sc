// Example 05: Selective Includes & Bottom-of-File @components Manifest
@mem(16KB);
@cache(4KB);
@call(1KB);

include "std/math" as math;
include "std/dsp" as dsp;

fn main() -> f64 {
  l_wave = [0.2, 0.9, 1.8, 0.6, -1.2, 0.4, 0.1, -0.5];
  f_peak = dsp.normalize(inout l_wave);
  f_r = dsp.rms(in l_wave);
  f_s = math.sqrt(f_r);
  print("peak:", f_peak, "rms:", f_r, "sqrt(rms):", f_s);
  return f_s;
}

// Placed at the BOTTOM for single-pass AI generation:
// Compiler keeps only normalize (+ private _clamp_unit), rms, and sqrt;
// all other functions (fir4, ema_filter, peak_detect, sin, cos, exp, ...) are pruned!
@components {
  dsp: +[normalize, rms], -[fir4, ema_filter, peak_detect];
  math: +[sqrt], -[sin, cos, exp, log, pow];
}
