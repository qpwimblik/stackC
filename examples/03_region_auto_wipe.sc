// Example 03: Lightweight region {} Blocks & Automatic *_tmp* Stack Wipe
@mem(4KB);
@cache(2KB);
@call(1KB);

fn main() -> f64 {
  l_input[64] = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0];

  // Region 1 uses ~1.5 KB inside @cache; automatically wiped on '}'!
  f_stage1_peak = region @cache(1536B) {
    l_tmp_a[128] @cache = [];
    f_tmp_max = 0.0;
    for i_i in 0..l_input.len() {
      f_tmp_v = l_input[i_i] * 1.25;
      l_tmp_a.push(f_tmp_v);
      if f_tmp_v > f_tmp_max { f_tmp_max = f_tmp_v; }
    }
    yield f_tmp_max;
  };

  // Region 2 reuses the exact same @mem/@cache SP0 (max(R1, R2) <= 2KB)!
  f_norm_sum = region @cache(1536B) @wipe {
    l_tmp_b[128] @cache = [];
    f_tmp_acc = 0.0;
    for i_j in 0..l_input.len() {
      f_tmp_n = l_input[i_j] / f_stage1_peak;
      l_tmp_b.push(f_tmp_n);
      f_tmp_acc += f_tmp_n * f_tmp_n;
    }
    yield f_tmp_acc;
  };

  print("stage1_peak:", f_stage1_peak, "norm_sum:", f_norm_sum);
  return f_norm_sum;
}
