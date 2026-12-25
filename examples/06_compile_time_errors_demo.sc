// Example 06: Intentional Compile-Time Violations for AI Self-Repair (--diag=jsonl)
@mem(16KB);
@cache(1KB);
@call(1KB);

include "std/math" as math;

@components {
  math: +[abs], -[sin];
}

functio write_lane(in l_x, out l_y) -> void {
  l_y.push(l_x[0]);
}

fn bad_escape() -> list {
  l_ret = region {
    l_tmp_local[16] = [1.0, 2.0];
    yield l_tmp_local; // E_REGION_ESCAPE
  };
  return l_ret;
}

fn main() -> void {
  l_big[512] @cache = [1.0, 2.0]; // E_CACHE_OVF (4112B > 1024B)
  f_bad = math.sin(1.0);          // E_COMP_BANNED
  l_in = [1.0, 2.0];
  l_shared[8] = [];
  par {
    functio write_lane(in l_in, out l_shared);
    functio write_lane(in l_in, out l_shared); // E_RACE_CONFLICT
  }
}
