// Example 04: Lock-Free Parallel Computing with functio, par, spawn/join & reduce(+)
@mem(16KB);
@cache(4KB);
@call(2KB);

@budget(mem: 4KB, cache: 2KB, call: 256B)
functio scale_lane(in l_src, out l_dst, in f_gain, reduce(+) f_energy) -> void {
  region @cache(1KB) {
    pin l_src -> @cache[0];
    for i_i in 0..l_src.len() {
      f_tmp_val = pipe(l_src[i_i]) * f_gain;
      l_dst.push(f_tmp_val);
      f_energy += f_tmp_val * f_tmp_val;
    }
  }
}

fn main() -> f64 {
  l_left = [1.0, 2.0, 3.0, 4.0];
  l_right = [5.0, 6.0, 7.0, 8.0];
  l_out_a[16] = [];
  l_out_b[16] = [];
  f_total_energy = 0.0;

  // Disjoint Access Graph proven at compile time -> ZERO locks!
  par {
    functio scale_lane(in l_left, out l_out_a, in 2.0, reduce(+) f_total_energy);
    functio scale_lane(in l_right, out l_out_b, in 2.0, reduce(+) f_total_energy);
  }

  // Also works with explicit spawn / join handles
  l_extra = [9.0, 10.0];
  l_out_c[16] = [];
  t1 = spawn scale_lane(in l_extra, out l_out_c, in 0.5, reduce(+) f_total_energy);
  join t1;

  print("out_a:", l_out_a, "out_b:", l_out_b, "out_c:", l_out_c);
  print("lock-free total_energy:", f_total_energy);
  return f_total_energy;
}
