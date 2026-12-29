//! Comprehensive integration test suite for the Rust stackC compiler, verifier, VM, and codegen.

use std::fs;
use std::path::PathBuf;

use stackc::codegen::{emit_c11, emit_rust, emit_sc_ir, emit_sclib, emit_wgsl};
use stackc::components::merge_programs;
use stackc::optimizer::optimize_program;
use stackc::parser::parse_source;
use stackc::telemetry::{format_diagnostics, DiagFormat};
use stackc::tokens::{default_type_size, infer_preset_type, is_tmp_var};
use stackc::verifier::verify_program;
use stackc::vm::run_program;

fn ws_root() -> &'static std::path::Path {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    if manifest.join("examples").is_dir() {
        manifest
    } else {
        manifest.parent().and_then(std::path::Path::parent).unwrap_or(manifest)
    }
}

fn sibling_bin_exe(name: &str) -> PathBuf {
    let exe_name = format!("{}{}", name, std::env::consts::EXE_SUFFIX);
    if let Some(dir) = std::path::Path::new(env!("CARGO_BIN_EXE_sc_top_runs")).parent() {
        let p = dir.join(&exe_name);
        if p.is_file() {
            return p;
        }
    }
    let ws = ws_root();
    for prof in ["release", "fast-rel", "debug"] {
        let p = ws.join("target").join(prof).join(&exe_name);
        if p.is_file() {
            return p;
        }
    }
    ws.join("target").join("release").join(exe_name)
}

fn examples_dir() -> PathBuf {
    PathBuf::from(ws_root()).join("examples")
}

#[test]
fn test_preset_label_inference_and_sizing() {
    assert_eq!(infer_preset_type("i_count"), Some("i64"));
    assert_eq!(infer_preset_type("u_mask"), Some("u64"));
    assert_eq!(infer_preset_type("f_gain"), Some("f64"));
    assert_eq!(infer_preset_type("b_ok"), Some("bool"));
    assert_eq!(infer_preset_type("s_msg"), Some("str"));
    assert_eq!(infer_preset_type("l_buf1"), Some("list"));
    assert_eq!(infer_preset_type("v_lane"), Some("vec4"));
    assert_eq!(infer_preset_type("m_tile"), Some("mat"));
    assert_eq!(infer_preset_type("badname"), None);
    assert!(is_tmp_var("i_tmp1"));
    assert!(is_tmp_var("f_tmp_acc"));
    assert!(!is_tmp_var("f_total"));
    assert_eq!(default_type_size("i64", None, None), 8);
    assert_eq!(default_type_size("vec4", None, None), 32);
    assert_eq!(default_type_size("list", Some(16), None), 16 + 16 * 8);
    assert_eq!(default_type_size("mat", Some(4), Some(4)), 16 + 16 * 8);
}

#[test]
fn test_bad_prefix_rejected() {
    let src = r#"
        @mem(4KB); @cache(1KB); @call(1KB);
        fn main() -> void {
          counter = 10;
        }
    "#;
    let prog = parse_source(src).unwrap();
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(!rep.ok);
    assert!(rep.diagnostics.iter().any(|d| d.code == "E_BAD_PREFIX"));
}

#[test]
fn test_clear_gc_multi_wildcard_range_and_partial_list() {
    let src = r#"
        @mem(1KB); @cache(512B); @call(512B);
        fn main() -> void {
          l_a[64] = [1, 2, 3, 4, 5, 6];
          clear l_a;
          l_b[64] = [10, 20, 30, 40, 50];
          clear l_b[1..3];
          clear l_b.tail(1);
          clear l_b.head(1);
          l_b.push(99);
          l_b.push(100);
          clear l_b.keep(2);
          i_tmp1 = 1; i_tmp2 = 2; i_x1 = 3; i_x2 = 4;
          clear i_tmp*;
          clear i_x[1..2];
          print(l_b, l_b.len());
        }
    "#;
    let prog = parse_source(src).unwrap();
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    let res = run_program(&prog, &rep);
    assert!(res.ok);
    assert!(res.stdout.contains("[40.0, 99.0] 2") || res.stdout.contains("[40, 99] 2"), "stdout: {}", res.stdout);
    assert!(res.clear_events >= 6);
}

#[test]
fn test_region_sequential_reuse_and_escape_error() {
    let src_ok = r#"
        @mem(4KB); @cache(1KB); @call(512B);
        fn main() -> f64 {
          f_r1 = region @cache(768B) {
            l_tmp1[64] @cache = [1.0, 2.0, 3.0];
            yield l_tmp1[0] + l_tmp1[2];
          };
          f_r2 = region @cache(768B) @wipe {
            l_tmp2[64] @cache = [4.0, 5.0];
            yield l_tmp2[1] * 2.0;
          };
          return f_r1 + f_r2;
        }
    "#;
    let prog = parse_source(src_ok).unwrap();
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src_ok));
    let res = run_program(&prog, &rep);
    assert!((res.return_value.as_f64() - 14.0).abs() < 1e-6);
    assert_eq!(res.region_wipes, 2);

    let src_esc = r#"
        @mem(4KB); @cache(1KB); @call(512B);
        fn main() -> list {
          l_bad = region {
            l_tmp_x[16] = [1, 2];
            yield l_tmp_x;
          };
          return l_bad;
        }
    "#;
    let rep_esc = verify_program(&parse_source(src_esc).unwrap(), Some(&examples_dir()));
    assert!(!rep_esc.ok);
    assert!(rep_esc.diagnostics.iter().any(|d| d.code == "E_REGION_ESCAPE"));
}

#[test]
fn test_compile_time_overflow_and_recursion_bounds() {
    let src_ovf = r#"
        @mem(2KB); @cache(512B); @call(256B);
        @max_depth(10)
        fn rec(i_n) -> i64 {
          if i_n <= 0 { return 0; }
          return rec(i_n - 1);
        }
        fn main() -> void {
          l_huge[512] @cache = [];
          i_x = rec(3);
        }
    "#;
    let rep = verify_program(&parse_source(src_ovf).unwrap(), Some(&examples_dir()));
    assert!(rep.diagnostics.iter().any(|d| d.code == "E_MEM_OVF"));
    assert!(rep.diagnostics.iter().any(|d| d.code == "E_CACHE_OVF"));
    assert!(rep.diagnostics.iter().any(|d| d.code == "E_CALL_OVF"));

    let src_unb = r#"
        @mem(4KB); @cache(1KB); @call(1KB);
        fn loop_rec(i_n) -> i64 {
          if i_n <= 0 { return 0; }
          return loop_rec(i_n - 1);
        }
        fn main() -> void { i_r = loop_rec(2); }
    "#;
    let rep_unb = verify_program(&parse_source(src_unb).unwrap(), Some(&examples_dir()));
    assert!(rep_unb.diagnostics.iter().any(|d| d.code == "E_UNBOUNDED_RECURSION"));
}

#[test]
fn test_selective_components_top_and_bottom() {
    let src_top = r#"
        @mem(8KB); @cache(2KB); @call(1KB);
        include "std/math" as math;
        @components {
          math: +[abs, clamp], -[sin, cos, exp];
        }
        fn main() -> f64 {
          return math.clamp(in math.abs(in -5.0), in 0.0, in 3.5);
        }
    "#;
    let prog = parse_source(src_top).unwrap();
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(rep.ok);
    assert_eq!(rep.component_resolution.as_ref().unwrap().modules["math"].manifest_placement, "top");
    assert!(rep.pruned_fns > 5);
    let res = run_program(&prog, &rep);
    assert!((res.return_value.as_f64() - 3.5).abs() < 1e-6);

    let src_unpicked = r#"
        @mem(8KB); @cache(2KB); @call(1KB);
        include "std/math" as math;
        fn main() -> f64 { return math.pow(in 2.0, in 3); }
        @components {
          math: +[abs];
        }
    "#;
    let rep2 = verify_program(&parse_source(src_unpicked).unwrap(), Some(&examples_dir()));
    assert!(!rep2.ok);
    assert!(rep2.diagnostics.iter().any(|d| d.code == "E_COMP_UNPICKED"));
}

#[test]
fn test_lock_free_parallel_functio_and_race_rejection() {
    let src_ok = r#"
        @mem(16KB); @cache(4KB); @call(2KB);
        functio add_chunk(in l_in, out l_out, reduce(+) f_sum) -> void {
          for i_i in 0..l_in.len() {
            f_v = l_in[i_i] * 2.0;
            l_out.push(f_v);
            f_sum += f_v;
          }
        }
        fn main() -> f64 {
          l_a = [1.0, 2.0];
          l_b = [3.0, 4.0];
          l_o1[8] = [];
          l_o2[8] = [];
          f_tot = 0.0;
          par {
            functio add_chunk(in l_a, out l_o1, reduce(+) f_tot);
            functio add_chunk(in l_b, out l_o2, reduce(+) f_tot);
          }
          return f_tot;
        }
    "#;
    let prog = parse_source(src_ok).unwrap();
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(rep.ok);
    assert_eq!(rep.locks, 0);
    assert_eq!(rep.par_lanes, 2);
    let res = run_program(&prog, &rep);
    assert!((res.return_value.as_f64() - 20.0).abs() < 1e-6);

    let src_race = r#"
        @mem(16KB); @cache(4KB); @call(2KB);
        functio bad_w(in l_in, out l_shared) -> void {
          l_shared.push(l_in[0]);
        }
        fn main() -> void {
          l_a = [1.0];
          l_s[8] = [];
          par {
            functio bad_w(in l_a, out l_s);
            functio bad_w(in l_a, out l_s);
          }
        }
    "#;
    let rep_race = verify_program(&parse_source(src_race).unwrap(), Some(&examples_dir()));
    assert!(!rep_race.ok);
    assert!(rep_race.diagnostics.iter().any(|d| d.code == "E_RACE_CONFLICT"));
}

#[test]
fn test_telemetry_and_codegen_scir_c11_rust() {
    let p = examples_dir().join("07_tiled_dsp_benchmark.sc");
    let src = fs::read_to_string(&p).unwrap();
    let prog = parse_source(&src).unwrap();
    let rep = verify_program(&prog, p.parent());
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));

    let jsonl = format_diagnostics(&rep, DiagFormat::Jsonl, &src);
    assert!(jsonl.contains("\"ok\":true"));
    assert!(jsonl.contains("\"locks\":0"));
    let line_diag = format_diagnostics(&rep, DiagFormat::Line, &src);
    assert!(line_diag.starts_with("OK "));

    let ir = emit_sc_ir(&prog, &rep);
    assert!(ir.contains("CACHE_PIN"));
    assert!(ir.contains("PAR_SPAWN_LOCKFREE"));

    let c_code = emit_c11(&prog, &rep);
    assert!(c_code.contains("g_sc_mem_stack"));
    assert!(c_code.contains("g_sc_cache_window"));

    let rs_code = emit_rust(&prog, &rep);
    assert!(rs_code.contains("std::thread::scope"));
    assert!(rs_code.contains("mod lib_dsp"));
}

#[test]
fn test_all_examples() {
    let valid = [
        "01_hello_presets_clear.sc",
        "02_cache_window_pipe.sc",
        "03_region_auto_wipe.sc",
        "04_parallel_functio_lockfree.sc",
        "05_selective_components.sc",
        "07_tiled_dsp_benchmark.sc",
        "08_gfx2d_sdf_canvas.sc",
        "09_gfx3d_raymarch_pbr.sc",
        "10_gfx3d_raster_math.sc",
    ];
    for name in valid {
        let p = examples_dir().join(name);
        let src = fs::read_to_string(&p).unwrap();
        let prog = parse_source(&src).unwrap();
        let rep = verify_program(&prog, p.parent());
        assert!(rep.ok, "{} failed verify:\n{}", name, format_diagnostics(&rep, DiagFormat::Human, &src));
        let res = run_program(&prog, &rep);
        assert!(res.ok, "{} failed run: {:?}", name, res.error);
        if name.starts_with("08_") || name.starts_with("09_") || name.starts_with("10_") {
            assert!(res.last_framebuffer.is_some(), "{} missing framebuffer", name);
        }
    }

    let err_p = examples_dir().join("06_compile_time_errors_demo.sc");
    let err_src = fs::read_to_string(&err_p).unwrap();
    let err_rep = verify_program(&parse_source(&err_src).unwrap(), err_p.parent());
    assert!(!err_rep.ok);
    for code in ["E_CACHE_OVF", "E_COMP_BANNED", "E_REGION_ESCAPE", "E_RACE_CONFLICT"] {
        assert!(err_rep.diagnostics.iter().any(|d| d.code == code), "Missing {}", code);
    }
}

#[test]
fn test_math_vec_mat4_quat_intrinsics() {
    assert_eq!(infer_preset_type("p_uv"), Some("vec2"));
    assert_eq!(infer_preset_type("w_pos"), Some("vec3"));
    assert_eq!(infer_preset_type("q_rot"), Some("quat"));
    assert_eq!(infer_preset_type("c_pix"), Some("rgba"));
    assert_eq!(infer_preset_type("g_fb"), Some("img"));
    assert_eq!(default_type_size("img", Some(16), Some(16)), 16 + 16 * 16 * 4);

    let src = r#"
        @mem(32KB); @cache(4KB); @call(2KB);
        fn main() -> f64 {
          p_a = vec2(3.0, 4.0);
          w_x = vec3(1.0, 0.0, 0.0);
          w_y = vec3(0.0, 1.0, 0.0);
          w_z = cross(w_x, w_y);
          q_id = quat(0.0, 0.0, 0.0, 1.0);
          q_r = quat_axis_angle(vec3(0.0, 0.0, 1.0), 1.57079632679);
          q_half = quat_slerp(q_id, q_r, 0.5);
          w_rot = quat_rotate(q_r, vec3(1.0, 0.0, 0.0));
          m_t = mat4_translate(1.0, 2.0, 3.0);
          m_s = mat4_scale(2.0, 2.0, 2.0);
          m_ms = mat4_mul(m_t, m_s);
          v_p = mat4_mul_vec(m_ms, vec(1.0, 1.0, 1.0, 1.0));
          c_col = rgba(0.25, 0.5, 0.75, 1.0);
          w_rgb = c_col.rgb;
          p_xy = v_p.xy;
          f_fma = fma(2.0, 3.0, 4.0);
          f_sel = select(f_fma > 9.0, 1.0, 0.0);
          f_cl = clamp(1.5, 0.0, 1.0);
          f_mx = mix(0.0, 10.0, 0.3);
          return length(p_a) + dot(w_z, vec3(0.0, 0.0, 1.0)) + w_rot.y + p_xy.x + p_xy.y + w_rgb.z + f_fma + f_sel + f_cl + f_mx + q_half.w * 0.0;
        }
    "#;
    let prog = parse_source(src).unwrap();
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    assert!(rep.fma_ops >= 1);
    assert!(rep.simd_ops >= 4);
    let res = run_program(&prog, &rep);
    assert!(res.ok, "{:?}", res.error);
    // 5.0 + 1.0 + 1.0 + 3.0 + 4.0 + 0.75 + 10.0 + 1.0 + 1.0 + 3.0 = 29.75
    assert!((res.return_value.as_f64() - 29.75).abs() < 1e-4, "got {}", res.return_value.as_f64());
}

#[test]
fn test_gpu_warp_diverge_and_shared_overflow() {
    let src_bad = r#"
        @mem(16KB); @cache(4KB); @call(2KB);
        @gpu(8, 8) @shared(64B) @budget(mem: 2KB, cache: 512B, call: 256B)
        functio bad_kernel(in i_gx, in i_gy, out g_fb) -> void {
          l_sh[64] @shared = [1.0, 2.0];
          f_val = 0.0;
          if i_gx > 5 {
            f_val = 1.0;
          } else {
            f_val = 0.2;
          }
          g_fb.set(i_gx, i_gy, rgba(f_val, 0.0, 0.0, 1.0));
        }
        fn main() -> void {
          g_fb = img(16, 16);
          dispatch(bad_kernel, 16, 16, out g_fb);
        }
    "#;
    let prog = parse_source(src_bad).unwrap();
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(!rep.ok);
    assert!(rep.diagnostics.iter().any(|d| d.code == "E_SHARED_OVF"), "Expected E_SHARED_OVF");
    assert!(rep.diagnostics.iter().any(|d| d.code == "W_WARP_DIVERGE"), "Expected W_WARP_DIVERGE");
    assert!(rep.warp_eff < 1.0);

    let p3d = examples_dir().join("09_gfx3d_raymarch_pbr.sc");
    let src3d = fs::read_to_string(&p3d).unwrap();
    let prog3d = parse_source(&src3d).unwrap();
    let rep3d = verify_program(&prog3d, p3d.parent());
    assert!(rep3d.ok);
    assert!(rep3d.gpu_kernels >= 1);
    assert!((rep3d.warp_eff - 1.0).abs() < 1e-6);
    let wgsl = emit_wgsl(&prog3d, &rep3d);
    assert!(wgsl.contains("@compute @workgroup_size(8, 8, 1)"));
    assert!(wgsl.contains("var<storage, read_write> g_fb"));
}


#[test]
fn test_optimizer_folding_fma_strength_and_dce() {
    let src = r#"
        @mem(16KB); @cache(4KB); @call(2KB);
        fn compute_val(in f_a, in f_b, in f_c) -> f64 {
          f_k = 2.0 + 3.0 * 4.0;
          f_div = f_a / 2.0;
          f_mac = f_a * f_b + f_c;
          return f_k + f_div + f_mac;
          f_dead = 999.0;
          return f_dead;
        }
        fn unused_helper() -> f64 {
          return 123.0;
        }
        fn main() -> f64 {
          return compute_val(in 4.0, in 5.0, in 6.0);
        }
    "#;
    let prog = parse_source(src).unwrap();
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    let (opt, stats) = optimize_program(&prog);
    assert!(stats.folded_exprs >= 2, "expected constant folding, got {:?}", stats);
    assert!(stats.strength_reduced >= 1, "expected /2.0 strength reduction, got {:?}", stats);
    assert!(stats.fma_fused >= 1, "expected FMA fusion, got {:?}", stats);
    assert!(stats.dce_stmts >= 2, "expected unreachable statement DCE, got {:?}", stats);
    assert!(stats.pruned_fns >= 1, "expected dead fn pruning, got {:?}", stats);

    let res = run_program(&opt, &rep);
    assert!(res.ok, "{:?}", res.error);
    // f_k=14 + f_div=2 + f_mac=26 => 42.0
    assert!((res.return_value.as_f64() - 42.0).abs() < 1e-6, "got {}", res.return_value.as_f64());

    let rs = emit_rust(&opt, &rep);
    assert!(rs.contains("sc_fma("), "expected fused FMA in Rust codegen");
    assert!(rs.contains("#[inline(always)]"), "expected leaf inline hint");
}

#[test]
fn test_systems_string_and_file_builtins() {
    let tmp = std::env::temp_dir().join(format!("stackc_sys_test_{}.txt", std::process::id()));
    let tmp_s = tmp.to_string_lossy().replace('\\', "/");
    let src = format!(
        r#"
        @mem(16KB); @cache(4KB); @call(2KB);
        fn main() -> i64 {{
          s_raw = "  alpha,beta,gamma  ";
          s_tr = str_trim(s_raw);
          i_cnt = str_split_count(s_tr, ",");
          s_mid = str_split_at(s_tr, ",", 1);
          s_rep = str_replace(s_tr, "beta", "DELTA");
          i_idx = str_find(s_rep, "DELTA", 0);
          s_path = "{}";
          i_wr = write_file(s_path, s_rep);
          b_ex = file_exists(s_path);
          s_rd = read_file(s_path);
          i_rm = remove_file(s_path);
          if i_cnt == 3 && s_mid == "beta" && i_idx == 6 && i_wr == 1 && b_ex && s_rd == s_rep && i_rm == 1 {{
            return str_len(s_rd);
          }}
          return 0;
        }}
    "#,
        tmp_s
    );
    let prog = parse_source(&src).unwrap();
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    let res = run_program(&prog, &rep);
    assert!(res.ok, "{:?}", res.error);
    assert_eq!(res.return_value.as_i64(), 17);
}

#[test]
fn test_selfhost_sources_verify_cleanly() {
    let root = examples_dir().parent().unwrap().to_path_buf();
    for rel in ["selfhost/stackc_self.sc", "selfhost/stackide_self.sc"] {
        let p = root.join(rel);
        let src = fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {}", p.display(), e));
        let prog = parse_source(&src).unwrap_or_else(|e| panic!("parse {}: {:?}", rel, e));
        let rep = verify_program(&prog, p.parent());
        assert!(rep.ok, "{} failed verify:\n{}", rel, format_diagnostics(&rep, DiagFormat::Human, &src));
        let (_opt, _stats) = optimize_program(&prog);
    }
}

#[test]
fn test_tspline_stdlib_and_procedural_compression() {
    let root = examples_dir().parent().unwrap().to_path_buf();
    let src = r#"
        @mem(16KB); @cache(4KB); @call(4KB);
        include "std/tspline" as ts;
        @components {
          ts: +[bspline_basis, tspline_local_weights, tspline_eval3, tspline_curvature, tspline_kart_hull, tspline_hull_normal, tspline_compress_ratio];
        }
        fn main() -> f64 {
          v_b = ts.bspline_basis(in 0.35);
          f_sum_b = v_b.x + v_b.y + v_b.z + v_b.w;
          v_tw = ts.tspline_local_weights(in 0.4, in 0.7, in 1.0, in 1.25, in 0.9);
          f_sum_tw = v_tw.x + v_tw.y + v_tw.z + v_tw.w;
          w_p = ts.tspline_eval3(in vec3(0.0, 0.0, 0.0), in vec3(4.0, 2.0, 0.0), in vec3(8.0, 1.0, 4.0), in vec3(12.0, 0.0, 8.0), in v_tw);
          f_k = ts.tspline_curvature(in vec3(0.0, 0.0, 0.0), in vec3(4.0, 2.0, 0.0), in vec3(8.0, 1.0, 4.0), in vec3(12.0, 0.0, 8.0));
          w_hull = ts.tspline_kart_hull(in 0.2, in 0.4, in 1.1, in 1.0, in 0.95);
          w_nrm = ts.tspline_hull_normal(in 0.2, in 0.4, in 1.1, in 1.0, in 0.95);
          f_cr = ts.tspline_compress_ratio(in 16, in 180, in 512);
          f_scaled = (f_cr / 6.0) * 6.0;
          if abs(f_sum_b - 1.0) < 1e-6 && abs(f_sum_tw - 1.0) < 1e-6 && w_p.x > 0.0 && f_k > 0.05 && w_hull.y > 0.0 && abs(length(w_nrm) - 1.0) < 1e-4 && abs(f_scaled - f_cr) < 1e-6 && f_cr > 500.0 {
            return f_cr;
          }
          return 0.0;
        }
    "#;
    let fake_path = root.join("games");
    let prog = parse_source(src).unwrap();
    let rep = verify_program(&prog, Some(&fake_path));
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    let (opt, stats) = optimize_program(&prog);
    assert!(stats.strength_reduced > 0, "expected /6.0 reciprocal strength reduction in tspline basis");
    let res = run_program(&opt, &rep);
    assert!(res.ok, "{:?}", res.error);
    assert!(res.return_value.as_f64() > 500.0, "got {}", res.return_value.as_f64());
}

#[test]
fn test_hoverkart_verifies_and_emits_wgsl() {
    let root = examples_dir().parent().unwrap().to_path_buf();
    let mut game_path = root.join("games/zen_hoverkart.sc");
    if !game_path.is_file() {
        game_path = root.join("games/tracer_2035.sc");
    }
    let src = fs::read_to_string(&game_path).unwrap();
    let prog = parse_source(&src).unwrap_or_else(|e| panic!("parse hoverkart/racer: {:?}", e));
    let rep = verify_program(&prog, game_path.parent());
    assert!(rep.ok, "verify failed:\n{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    assert_eq!(rep.locks, 0);
    assert!((rep.warp_eff - 1.0).abs() < 1e-6, "expected 1.0 warp_eff, got {}", rep.warp_eff);
    let (opt, stats) = optimize_program(&prog);
    assert!(stats.fma_fused > 0, "expected hardware FMA fusion");
    let wgsl = emit_wgsl(&opt, &rep);
    assert!(wgsl.contains("@compute"), "expected WGSL compute kernel");
}

#[test]
fn test_named_stacks_clear_and_overflow_errors() {
    let src_ok = r#"
        @mem(64KB); @cache(4KB); @call(4KB);
        @stack geom(2KB, cache: 512B);
        @stack scratch(1KB);
        fn main() -> i64 {
          l_verts[64] @stack(geom) = [1.0, 2.0, 3.0];
          l_tmp[32] @stack(scratch) = [9.0, 8.0];
          f_s = list_sum(l_verts) + list_sum(l_tmp);
          clear @stack(scratch);
          l_tmp2[32] @stack(scratch) = [4.0];
          return int(f_s + list_sum(l_tmp2));
        }
    "#;
    let prog = parse_source(src_ok).unwrap();
    let rep = verify_program(&prog, None);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src_ok));
    assert_eq!(rep.stacks.len(), 2);
    let res = run_program(&prog, &rep);
    assert!(res.ok);
    assert_eq!(res.return_value.as_i64(), 27);

    let src_unk = r#"
        @mem(16KB); @cache(4KB); @call(2KB);
        fn main() -> void {
          l_a[8] @stack(missing_stack) = [];
        }
    "#;
    let rep_unk = verify_program(&parse_source(src_unk).unwrap(), None);
    assert!(!rep_unk.ok);
    assert!(rep_unk.diagnostics.iter().any(|d| d.code == "E_UNKNOWN_STACK"));

    let src_ovf = r#"
        @mem(16KB); @cache(4KB); @call(2KB);
        @stack tiny(64B);
        fn main() -> void {
          l_big[64] @stack(tiny) = [];
        }
    "#;
    let rep_ovf = verify_program(&parse_source(src_ovf).unwrap(), None);
    assert!(!rep_ovf.ok);
    assert!(rep_ovf.diagnostics.iter().any(|d| d.code == "E_STACK_OVF"));
}

#[test]
fn test_ai_compact_syntax_and_optimizer_strength_reduction() {
    let src = r#"
        @mem(64KB); @cache(4KB); @call(4KB);
        export fn sq_plus(in f_x, in f_c) -> f64 => f_x * f_x + f_c;
        fn main() -> f64 {
          f_a, f_b = 3.0, 4.0;
          f_k0, f_k1 = 2.0;
          f_pipe = f_a |> sq_plus(f_b);
          f_sel = (f_pipe > 10.0) ? f_pipe : 0.0;
          f_fold = true ? 5.0 : 99.0;
          f_p2 = pow(f_k0, 2.0);
          f_ps = pow(f_b, 0.5);
          f_rsq = 1.0 / sqrt(f_b);
          f_div = (f_a + f_b) / 7.0;
          w_splat = vec3(1.5) + vec3(vec2(1.0, 2.0), 3.0);
          p_xz = w_splat.xz;
          return f_sel + f_fold + f_p2 + f_ps + f_rsq + f_div + p_xz.x + p_xz.y;
        }
    "#;
    let prog = parse_source(src).unwrap();
    let rep = verify_program(&prog, None);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    let (opt, stats) = optimize_program(&prog);
    assert!(stats.strength_reduced >= 4, "expected strength reduction for pow/rsqrt/const-div, got {:?}", stats);
    let ir = emit_sc_ir(&opt, &rep);
    assert!(ir.contains("rsqrt"), "expected 1/sqrt -> rsqrt in IR:\n{}", ir);
    let res = run_program(&opt, &rep);
    assert!(res.ok, "{:?}", res.error);
    // 13 + 5 + 4 + 2 + 0.5 + 1.0 + (2.5 + 4.5) = 32.5
    assert!((res.return_value.as_f64() - 32.5).abs() < 1e-6, "got {}", res.return_value.as_f64());
}

#[test]
fn test_bitwise_quantization_oct_noise_and_list_builtins() {
    let src = r#"
        @mem(32KB); @cache(4KB); @call(4KB);
        fn main() -> f64 {
          i_bits = bit_or(bit_shl(bit_and(15, 6), 2), bit_xor(3, 1));
          i_sh = bit_shr(i_bits, 1);
          i_q16 = pack_q16(0.25, -0.5, -1.0, 1.0);
          f_x16 = unpack_q16_x(i_q16, -1.0, 1.0);
          f_y16 = unpack_q16_y(i_q16, -1.0, 1.0);
          w_orig = vec3(0.4, -0.6, 0.8);
          i_q10 = pack_q10(w_orig, -1.0, 1.0);
          w_back = unpack_q10(i_q10, -1.0, 1.0);
          w_n = normalize(vec3(0.4, 0.8, -0.45));
          p_oct = oct_encode(w_n);
          w_ndec = oct_decode(p_oct);
          f_noise = hash1(7.0) + noise2(vec2(1.2, 3.4)) + noise3(vec3(0.5, 1.5, 2.5)) + fbm2(vec2(1.1, 2.2), 3) + fbm3(vec3(0.3, 0.6, 0.9), 3);
          l_a = [1.0, 2.0, 3.0];
          l_b = [4.0, 5.0, 6.0];
          f_sum = list_sum(l_a) + list_dot(l_a, l_b);
          if i_bits == 26 && i_sh == 13 && abs(f_x16 - 0.25) < 1e-3 && abs(f_y16 + 0.5) < 1e-3 && length(w_orig - w_back) < 0.01 && length(w_n - w_ndec) < 1e-5 && f_noise >= 0.0 {
            return f_sum;
          }
          return -1.0;
        }
    "#;
    let prog = parse_source(src).unwrap();
    let rep = verify_program(&prog, None);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    let res = run_program(&prog, &rep);
    assert!(res.ok, "{:?}", res.error);
    assert!((res.return_value.as_f64() - 38.0).abs() < 1e-6);
}

#[test]
fn test_stdlib_nurbs_tspline_compress_engine3d() {
    let root = examples_dir().parent().unwrap().to_path_buf();
    let src = r#"
        @mem(64KB); @cache(4KB); @call(4KB);
        include "std/nurbs" as nb;
        include "std/tspline" as ts;
        include "std/compress" as cp;
        include "std/engine3d" as e3;
        fn main() -> f64 {
          w_b = nb.nurbs_basis_deg2(in 0.5, in 0.0, in 0.0, in 1.0, in 1.0);
          v_c0 = nb.nurbs_circle_cp(in 0, in 2.0);
          v_c1 = nb.nurbs_circle_cp(in 1, in 2.0);
          v_c2 = nb.nurbs_circle_cp(in 2, in 2.0);
          w_arc = nb.nurbs_eval_curve(in vec3(v_c0.x, v_c0.y, v_c0.z), in vec3(v_c1.x, v_c1.y, v_c1.z), in vec3(v_c2.x, v_c2.y, v_c2.z), in v_c0.w, in v_c1.w, in v_c2.w, in 0.4);
          f_arc_err = abs(length(w_arc) - 2.0);
          i_pk = cp.quant_pack_vec3(in vec3(0.5, -0.25, 0.75), in 2.0);
          w_up = cp.quant_unpack_vec3(in i_pk, in 2.0);
          i_npk = cp.normal_pack_i32(in normalize(vec3(0.3, 0.9, -0.2)));
          w_nup = cp.normal_unpack_i32(in i_npk);
          l_src = [10.0, 12.0, 12.0, 15.0];
          l_enc[16] = []; l_dec[16] = [];
          cp.delta_encode_list(in l_src, out l_enc);
          cp.delta_decode_list(in l_enc, out l_dec);
          i_tp = ts.tspline_pack_cp(in vec3(1.0, 2.0, -1.5), in 4.0);
          w_tu = ts.tspline_unpack_pos(in i_tp, in 4.0);
          f_sph = e3.sphere_intersect(in vec3(0.0, 0.0, 5.0), in vec3(0.0, 0.0, -1.0), in vec3(0.0, 0.0, 0.0), in 1.0);
          w_lit = e3.pbr_ibl_lit(in vec3(0.0), in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.5, 1.0), in vec3(0.7, 0.5, 0.3), in 0.4, in 0.1, in vec3(0.4, 0.8, 0.3));
          if abs(w_b.x + w_b.y + w_b.z - 1.0) < 1e-6 && f_arc_err < 1e-9 && length(w_up - vec3(0.5, -0.25, 0.75)) < 0.01 && abs(length(w_nup) - 1.0) < 1e-4 && list_dot(l_src, l_dec) > 500.0 && length(w_tu - vec3(1.0, 2.0, -1.5)) < 0.02 && abs(f_sph - 4.0) < 1e-6 && length(w_lit) > 0.1 {
            return f_sph;
          }
          return -1.0;
        }
    "#;
    let anchor = root.join("examples").join("main.sc");
    let prog = parse_source(src).unwrap();
    let rep = verify_program(&prog, anchor.parent());
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    let (opt, _stats) = optimize_program(&prog);
    let res = run_program(&opt, &rep);
    assert!(res.ok, "{:?}", res.error);
    assert!((res.return_value.as_f64() - 4.0).abs() < 1e-6);
}

#[test]
fn test_multifile_rc_merge_and_build_lib_selective_import() {
    let dir = examples_dir().join("nurbs_engine");
    let unit_names = ["main.sc", "nurbs_scene.rc", "renderer3d.rc"];
    let mut units = Vec::new();
    for u in unit_names {
        let p = dir.join(u);
        let src = fs::read_to_string(&p).unwrap();
        let prog = parse_source(&src).unwrap_or_else(|e| panic!("parse {}: {:?}", u, e));
        units.push((p.display().to_string(), prog));
    }
    let merged = merge_programs(units).unwrap();
    let rep = verify_program(&merged, Some(&dir));
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, ""));
    assert_eq!(rep.files, 3);
    assert_eq!(rep.stacks.len(), 3);
    let wgsl = emit_wgsl(&merged, &rep);
    assert!(wgsl.contains("fn render_nurbs_3d"));

    // Emit reusable library from .rc units and selectively import components
    let rc_units = ["nurbs_scene.rc", "renderer3d.rc"]
        .into_iter()
        .map(|u| {
            let p = dir.join(u);
            let s = fs::read_to_string(&p).unwrap();
            (p.display().to_string(), parse_source(&s).unwrap())
        })
        .collect();
    let lib_prog = merge_programs(rc_units).unwrap();
    let lib_rep = verify_program(&lib_prog, Some(&dir));
    assert!(lib_rep.ok, "{}", format_diagnostics(&lib_rep, DiagFormat::Human, ""));
    let sclib_text = emit_sclib(&lib_prog, &lib_rep, "custom/nurbs_kit");

    let tmp_lib = std::env::temp_dir().join(format!("stackc_nurbs_kit_{}.sclib", std::process::id()));
    fs::write(&tmp_lib, &sclib_text).unwrap();
    let client_src = format!(
        r#"
        @mem(32KB); @cache(4KB); @call(4KB);
        include "{}" as kit;
        @components {{
          kit: +[nurbs_surf_pos, pack_scene_patch];
        }}
        fn main() -> f64 {{
          w_p = kit.nurbs_surf_pos(in 0.5, in 0.5);
          p_k = kit.pack_scene_patch(in 0.5, in 0.5, in 10.0);
          return w_p.y + (p_k.x > 0.0 ? 1.0 : 0.0);
        }}
        "#,
        tmp_lib.display().to_string().replace('\\', "/")
    );
    let client_prog = parse_source(&client_src).unwrap();
    let client_rep = verify_program(&client_prog, Some(&dir));
    let _ = fs::remove_file(&tmp_lib);
    assert!(client_rep.ok, "{}", format_diagnostics(&client_rep, DiagFormat::Human, &client_src));
    let client_res = run_program(&client_prog, &client_rep);
    assert!(client_res.ok, "{:?}", client_res.error);
    assert!(client_res.return_value.as_f64() > 2.0);
}

#[test]
fn test_ai_compact_math_example_executes() {
    let p = examples_dir().join("ai_compact_math.sc");
    let src = fs::read_to_string(&p).unwrap();
    let prog = parse_source(&src).unwrap();
    let rep = verify_program(&prog, p.parent());
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    let (opt, _) = optimize_program(&prog);
    let res = run_program(&opt, &rep);
    assert!(res.ok, "{:?}", res.error);
}

#[test]
fn test_per_stack_auto_gc_prevents_overflow_and_zero_overhead_off() {
    let src_manual = r#"
        @mem(32KB); @cache(4KB); @call(4KB);
        @stack pool(1KB);
        fn main() -> f64 {
          l_a[64] @stack(pool) = [1.0, 2.0];
          l_b[64] @stack(pool) = [3.0, 4.0];
          l_c[64] @stack(pool) = [5.0, 6.0];
          return list_sum(l_a) + list_sum(l_b) + list_sum(l_c);
        }
    "#;
    let rep_man = verify_program(&parse_source(src_manual).unwrap(), None);
    assert!(!rep_man.ok);
    assert!(
        rep_man.diagnostics.iter().any(|d| d.code == "E_STACK_OVF"),
        "expected E_STACK_OVF without gc: auto, got {:?}",
        rep_man.diagnostics
    );

    let src_auto = r#"
        @mem(32KB); @cache(4KB); @call(4KB);
        @stack pool(1KB, gc: auto);
        fn main() -> f64 {
          f_acc = 0.0;
          l_a[64] @stack(pool) = [1.0, 2.0];
          f_acc += list_sum(l_a);
          l_b[64] @stack(pool) = [3.0, 4.0];
          f_acc += list_sum(l_b);
          l_c[64] @stack(pool) = [5.0, 6.0];
          f_acc += list_sum(l_c);
          l_d[64] @stack(pool) = [7.0, 8.0];
          f_acc += list_sum(l_d);
          return f_acc;
        }
    "#;
    let prog_auto = parse_source(src_auto).unwrap();
    let rep_auto = verify_program(&prog_auto, None);
    assert!(rep_auto.ok, "{}", format_diagnostics(&rep_auto, DiagFormat::Human, src_auto));
    assert_eq!(rep_auto.gc_stacks, 1);
    assert!(rep_auto.gc_auto_reclaims >= 2, "expected >=2 auto reclaims, got {}", rep_auto.gc_auto_reclaims);
    assert!(rep_auto.gc_saved_bytes >= 1056, "expected >=1056 saved bytes, got {}", rep_auto.gc_saved_bytes);

    let res = run_program(&prog_auto, &rep_auto);
    assert!(res.ok, "{:?}", res.error);
    assert!((res.return_value.as_f64() - 36.0).abs() < 1e-6);

    let rs = emit_rust(&prog_auto, &rep_auto);
    assert!(
        rs.contains("sc_reflect_init_stack(\"pool\", 1024_i64, 1_u8);")
            || rs.contains("sc_reflect_init_stack(\"pool\", 1024, 1);"),
        "missing init:\n{}",
        rs
    );
    assert!(rs.contains("sc_list_gc_drop("), "missing gc drop:\n{}", rs);
}

#[test]
fn test_dynamic_reflection_and_gc_vm_and_rust_codegen() {
    let src = r#"
        @mem(32KB); @cache(4KB); @call(4KB);
        @stack manual_s(2KB);
        @stack smart_s(2KB, cache: 512B, gc: reflect);
        fn helper_calc(in f_x, in i_n) -> f64 {
          return f_x * float(i_n);
        }
        fn main() -> i64 {
          w_p @stack(manual_s) = vec3(1.0, 2.0, 3.0);
          m_t @stack(manual_s) = mat(4, 4);
          l_tmp[64] @stack(smart_s) = [10.0, 20.0];
          f_lsum = list_sum(l_tmp);
          i_live_after = reflect_stack_live("smart_s");
          i_recl = reflect_stack_reclaimed("smart_s");
          i_cap = reflect_stack_cap("smart_s");
          f_eff = reflect_gc_efficiency("smart_s");
          s_info = reflect_stack_info("smart_s");
          s_sig = reflect_fn_sig("helper_calc");
          i_swept = reflect_gc_sweep("smart_s");
          if typeof(w_p) == "vec3"
             && sizeof(w_p) == 32
             && reflect_fields_count(w_p) >= 2
             && reflect_fields_count(m_t) >= 2
             && stack_of(w_p) == "manual_s"
             && i_live_after == 0
             && i_recl >= 528
             && i_cap == 2048
             && f_eff > 0.0
             && str_contains(s_info, "\"gc\":\"reflect\"")
             && str_contains(s_sig, "-> f64")
             && f_lsum == 30.0
             && i_swept >= 0
          {
            return int(helper_calc(in f_lsum, in 2));
          }
          return -1;
        }
    "#;
    let prog = parse_source(src).unwrap();
    let rep = verify_program(&prog, None);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    assert_eq!(rep.gc_stacks, 1);

    let res = run_program(&prog, &rep);
    assert!(res.ok, "{:?}", res.error);
    assert_eq!(res.return_value.as_i64(), 60, "stdout:\n{}", res.stdout);

    // Emit native Rust, verify zero-overhead non-GC manual_s has no sc_list_gc_drop, compile & run
    let rs = emit_rust(&prog, &rep);
    assert!(rs.contains("sc_reflect_init_stack(\"manual_s\", 2048_i64, 0_u8);") || rs.contains("sc_reflect_init_stack(\"manual_s\", 2048, 0);"));
    assert!(rs.contains("sc_reflect_init_stack(\"smart_s\", 2048_i64, 2_u8);") || rs.contains("sc_reflect_init_stack(\"smart_s\", 2048, 2);"));
    assert!(rs.contains("sc_reflect_init_fn(\"helper_calc\""));
    let pid = std::process::id();
    let tmp_rs = std::env::temp_dir().join(format!("stackc_reflect_test_{}.rs", pid));
    let tmp_exe = std::env::temp_dir().join(format!("stackc_reflect_test_{}.exe", pid));
    fs::write(&tmp_rs, &rs).unwrap();
    let rc = std::process::Command::new("rustc")
        .arg("--edition")
        .arg("2021")
        .arg("-O")
        .arg("-o")
        .arg(&tmp_exe)
        .arg(&tmp_rs)
        .output()
        .expect("rustc invocation failed");
    assert!(rc.status.success(), "rustc error:\n{}", String::from_utf8_lossy(&rc.stderr));
    let exe_out = std::process::Command::new(&tmp_exe).output().expect("exe failed");
    let _ = fs::remove_file(&tmp_rs);
    let _ = fs::remove_file(&tmp_exe);
    assert_eq!(exe_out.status.code(), Some(60));
}

#[test]
fn test_reflect_auto_gc_example_executes() {
    let p = examples_dir().join("11_reflect_auto_gc.sc");
    let src = fs::read_to_string(&p).unwrap();
    let prog = parse_source(&src).unwrap();
    let rep = verify_program(&prog, p.parent());
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    assert_eq!(rep.gc_stacks, 2);
    assert!(rep.gc_auto_reclaims >= 6);
    let res = run_program(&prog, &rep);
    assert!(res.ok, "{:?}", res.error);
    assert!(res.stdout.contains("auto_pool cap=2048B"), "stdout: {}", res.stdout);
}

#[test]
fn test_sae_sha256_and_lzss_roundtrip() {
    assert_eq!(
        stackc::sae::sc_sha256_str(""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        stackc::sae::sc_sha256_str("abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let raw = "STACKC_SAE_LZSS_STREAM_DATA_REPEAT_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ_".repeat(16);
    let comp = stackc::sae::sc_compress_lz(&raw);
    assert!(comp.starts_with("SLZ1:"));
    let raw_hex_len = raw.len() * 2;
    assert!(
        comp.len() < raw_hex_len,
        "expected compressed hex representation ({}) < raw hex len ({})",
        comp.len(),
        raw_hex_len
    );
    let decomp = stackc::sae::sc_decompress_lz(&comp);
    assert_eq!(decomp, raw);
}

#[test]
fn test_sae_strict_file_safety_allowlist_and_blocks() {
    let dir = format!("target/sae_it_files_{}", std::process::id());
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // Valid media & document headers satisfying every structural & magic-byte check
    let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    png.extend_from_slice(&13u32.to_be_bytes());
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&16u32.to_be_bytes());
    png.extend_from_slice(&16u32.to_be_bytes());
    png.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
    png.extend_from_slice(&[0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82]);

    let jpg = vec![
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0,
        0xFF, 0xD9,
    ];
    let gif = vec![b'G', b'I', b'F', b'8', b'9', b'a', 1, 0, 1, 0, 0x80, 0, 0, 0x3B];

    let mut bmp = Vec::new();
    bmp.extend_from_slice(b"BM");
    bmp.extend_from_slice(&58u32.to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());
    bmp.extend_from_slice(&54u32.to_le_bytes());
    bmp.extend_from_slice(&40u32.to_le_bytes());
    bmp.extend_from_slice(&1i32.to_le_bytes());
    bmp.extend_from_slice(&1i32.to_le_bytes());
    bmp.extend_from_slice(&1u16.to_le_bytes());
    bmp.extend_from_slice(&24u16.to_le_bytes());
    bmp.extend_from_slice(&[0u8; 24]);
    bmp.extend_from_slice(&[0u8; 4]);

    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&36u32.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&44100u32.to_le_bytes());
    wav.extend_from_slice(&88200u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&0u32.to_le_bytes());

    let samples: Vec<(&str, Vec<u8>)> = vec![
        ("a.png", png),
        ("a.jpg", jpg),
        ("a.gif", gif),
        ("a.bmp", bmp),
        ("a.svg", b"<svg width='32' height='32'><circle cx='16' cy='16' r='8'/></svg>".to_vec()),
        ("a.mp4", vec![0, 0, 0, 20, b'f', b't', b'y', b'p', b'i', b's', b'o', b'm', 0, 0, 2, 0, b'i', b's', b'o', b'm']),
        ("a.webm", vec![0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42, 0x86, 0x81, 0x01, 0x42, 0x82, 0x84, b'w', b'e', b'b', b'm']),
        ("a.mp3", vec![b'I', b'D', b'3', 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0, 0, 0, 0]),
        ("a.wav", wav),
        ("a.mid", b"MThd\x00\x00\x00\x06\x00\x01\x00\x01\x01\xe0MTrk\x00\x00\x00\x04\x00\xFF\x2F\x00".to_vec()),
        ("a.txt", b"Clean offline text\n".to_vec()),
    ];
    for (name, bytes) in &samples {
        let p = format!("{}/{}", dir, name);
        fs::write(&p, bytes).unwrap();
        let res = stackc::sae::sc_sae_file_validate(&p);
        assert!(res.starts_with("OK:"), "expected OK for {}, got {}", p, res);
    }

    let sdat_path = format!("{}/scene.dat", dir);
    assert_eq!(stackc::sae::sc_sae_sdat_write(&sdat_path, "cfg", "mode=offline"), 1);
    assert!(stackc::sae::sc_sae_file_validate(&sdat_path).starts_with("OK:"));
    assert_eq!(stackc::sae::sc_sae_sdat_read(&sdat_path), "mode=offline");

    // Disguised binaries & XSS SVG attacks
    let bad_jpg = format!("{}/disguised.jpg", dir);
    fs::write(&bad_jpg, b"MZ\x90\x00\x03\x00\x00\x00PE_DISGUISED").unwrap();
    assert!(stackc::sae::sc_sae_file_validate(&bad_jpg).starts_with("ERR:"));

    let bad_dat = format!("{}/disguised.dat", dir);
    fs::write(&bad_dat, b"MZ\x90\x00PE_EXEC").unwrap();
    assert!(stackc::sae::sc_sae_file_validate(&bad_dat).starts_with("ERR:"));

    let bad_png = format!("{}/disguised.png", dir);
    fs::write(&bad_png, b"\x7FELF_DISGUISED").unwrap();
    assert!(stackc::sae::sc_sae_file_validate(&bad_png).starts_with("ERR:"));

    assert!(stackc::sae::sc_sae_svg_check("<svg><script>alert(1)</script></svg>").starts_with("ERR:"));
    assert!(stackc::sae::sc_sae_svg_check("<svg onload='evil()'></svg>").starts_with("ERR:"));
    assert!(stackc::sae::sc_sae_svg_check("<svg><a href='javascript:evil()'/></svg>").starts_with("ERR:"));
    assert!(stackc::sae::sc_sae_svg_check("<!DOCTYPE svg [<!ENTITY xxe SYSTEM 'file:///c:/x'>]><svg/>").starts_with("ERR:"));
    assert!(stackc::sae::sc_sae_svg_check("<svg><foreignObject><body/></foreignObject></svg>").starts_with("ERR:"));

    // Traversal, non-allowlisted extension, and absolute host path blocks
    assert!(stackc::sae::sc_sae_file_validate("../secret.txt").starts_with("ERR:"));
    let bad_exe = format!("{}/evil.exe", dir);
    fs::write(&bad_exe, b"MZ\x90\x00").unwrap();
    assert!(stackc::sae::sc_sae_file_validate(&bad_exe).starts_with("ERR:"));
    assert!(stackc::sae::sc_sae_file_validate(r"C:\Windows\win.ini").starts_with("ERR:"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_sae_local_sqlite_crud_and_firewall() {
    let db = format!("target/sae_it_sql_{}.sqlite", std::process::id());
    let _ = fs::remove_file(&db);

    assert!(stackc::sae::sc_sql_exec(&db, "CREATE TABLE parts (id INTEGER PRIMARY KEY, title TEXT, qty INTEGER)") >= 0);
    assert_eq!(stackc::sae::sc_sql_exec(&db, "INSERT INTO parts (id, title, qty) VALUES (1, 'Turbine', 4)"), 1);
    assert_eq!(stackc::sae::sc_sql_exec(&db, "INSERT INTO parts (id, title, qty) VALUES (2, 'Stator', 8)"), 1);
    assert_eq!(stackc::sae::sc_sql_exec(&db, "UPDATE parts SET qty = 12 WHERE id = 1"), 1);

    let q = stackc::sae::sc_sql_query(&db, "SELECT title, qty FROM parts WHERE id = 1");
    assert!(q.contains("Turbine") && q.contains("12"), "query output: {}", q);

    assert_eq!(stackc::sae::sc_sql_exec(&db, "DELETE FROM parts WHERE id = 2"), 1);
    let q_all = stackc::sae::sc_sql_query(&db, "SELECT id FROM parts");
    assert!(q_all.contains('1') && !q_all.contains("\"id\":2"), "query output: {}", q_all);

    let hdr = fs::read(&db).unwrap();
    assert!(hdr.starts_with(b"SQLite format 3\0"));

    // SQL firewall blocks
    assert_eq!(stackc::sae::sc_sql_exec(&db, "ATTACH DATABASE 'other.db' AS x"), -1);
    assert_eq!(stackc::sae::sc_sql_exec(&db, "SELECT 1; DROP TABLE parts"), -1);
    assert!(stackc::sae::sc_sql_query(&db, "SELECT * FROM parts -- bypass").starts_with("ERR:"));
    assert!(stackc::sae::sc_sql_query("../escape.sqlite", "SELECT 1").starts_with("ERR:"));

    let _ = fs::remove_file(&db);
}

#[test]
fn test_sae_compile_time_sandbox_rejects_net_and_exec() {
    let bad_exec = r#"
@sandbox(offline, strict_files);
@mem(64KB); @cache(8KB); @call(4KB);
fn main() -> i64 {
  i_rc = exec_cmd("cmd.exe", "/c echo hi");
  s_cap = exec_capture("cmd.exe", "");
  return i_rc;
}
"#;
    let p_exec = parse_source(bad_exec).unwrap();
    let r_exec = stackc::verifier::verify_program_with_sae(&p_exec, None, true);
    assert!(!r_exec.ok);
    assert!(
        r_exec.diagnostics.iter().any(|d| d.code == "E_SANDBOX_EXEC"),
        "diags: {:?}", r_exec.diagnostics
    );

    let bad_net = r#"
@sandbox(offline, strict_files);
@mem(64KB); @cache(8KB); @call(4KB);
fn main() -> i64 {
  s_u1 = "https://example.com";
  s_u2 = "ws://localhost:9000";
  print(s_u1 + s_u2);
  return 0;
}
"#;
    let p_net = parse_source(bad_net).unwrap();
    let r_net = stackc::verifier::verify_program_with_sae(&p_net, None, true);
    assert!(!r_net.ok);
    assert!(
        r_net.diagnostics.iter().any(|d| d.code == "E_SANDBOX_NET"),
        "diags: {:?}", r_net.diagnostics
    );

    let clean_src = r#"
@app(name: "SafeApp", version: "1.0", kind: "app", icon: "proc:studio", ai_actions: "status");
@sandbox(offline, strict_files);
@mem(64KB); @cache(8KB); @call(4KB);
fn main() -> i64 {
  print("SAFE_APP");
  return 0;
}
"#;
    let p_ok = parse_source(clean_src).unwrap();
    let r_ok = stackc::verifier::verify_program_with_sae(&p_ok, None, true);
    assert!(r_ok.ok, "diags: {:?}", r_ok.diagnostics);
    let emitted = stackc::codegen::emit_rust_with_options(&p_ok, &r_ok, true);
    assert!(emitted.contains("SC_SANDBOX_STRICT: bool = true"));
    let code_only: String = emitted
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!code_only.contains("std::net"));
    assert!(!code_only.contains("ws2_32"));
    assert!(!code_only.contains("wininet"));
    assert!(!code_only.contains("winhttp"));
}

#[test]
fn test_sae_container_pack_verify_and_tamper_detection() {
    let pid = std::process::id();
    let exe_p = format!("target/sae_it_pkg_{}.exe", pid);
    let sae_p = format!("target/sae_it_pkg_{}.sae", pid);
    let ico_p = format!("target/sae_it_pkg_{}.bmp", pid);
    let _ = fs::remove_file(&exe_p);
    let _ = fs::remove_file(&sae_p);
    let _ = fs::remove_file(&ico_p);

    let mut dummy = b"MZ\x90\x00".to_vec();
    dummy.extend_from_slice(&b"SAE_PAYLOAD_DATA_REPEATED_FOR_LZSS_0123456789_".repeat(24));
    fs::write(&exe_p, &dummy).unwrap();

    let man = r#"{"name":"TestStudio","version":"1.0","kind":"studio","offline":true,"strict_files":true}"#;
    assert_eq!(stackc::sae::sc_sae_pack(&exe_p, &sae_p, man, "proc:studio"), 1);
    assert!(stackc::sae::sc_sae_verify(&sae_p));

    let insp = stackc::sae::sc_sae_inspect(&sae_p);
    assert!(insp.contains("\"valid\":true"), "insp: {}", insp);
    assert!(insp.contains("\"offline\":true"), "insp: {}", insp);
    assert!(insp.contains("\"strict_files\":true"), "insp: {}", insp);
    assert!(insp.contains("\"has_icon\":true"), "insp: {}", insp);

    assert_eq!(stackc::sae::sc_sae_extract_icon(&sae_p, &ico_p), 1);
    let ico_bytes = fs::read(&ico_p).unwrap();
    assert!(ico_bytes.starts_with(b"BM"));

    // Flip 1 byte in stored payload -> SHA-256 verification must fail
    let mut tampered = fs::read(&sae_p).unwrap();
    let last = tampered.len() - 1;
    tampered[last] ^= 0x5A;
    fs::write(&sae_p, &tampered).unwrap();

    assert!(!stackc::sae::sc_sae_verify(&sae_p));
    let bad_insp = stackc::sae::sc_sae_inspect(&sae_p);
    assert!(bad_insp.contains("\"valid\":false"), "bad_insp: {}", bad_insp);

    let _ = fs::remove_file(&exe_p);
    let _ = fs::remove_file(&sae_p);
    let _ = fs::remove_file(&ico_p);
}

#[test]
fn test_sae_studio_showcase_compile_and_run() {
    let p = examples_dir().join("12_sae_studio_showcase.sc");
    let src = fs::read_to_string(&p).unwrap();
    let prog = parse_source(&src).unwrap();
    let rep = stackc::verifier::verify_program_with_sae(&prog, p.parent(), true);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    let res = run_program(&prog, &rep);
    assert!(res.ok, "{:?}\nstdout: {}", res.error, res.stdout);
    assert!(res.stdout.contains("SAE STUDIO SHOWCASE OK"), "stdout: {}", res.stdout);
}

fn temp_test_dir(tag: &str) -> std::path::PathBuf {
    let mut p = std::path::PathBuf::from(ws_root());
    p.push("target");
    p.push(format!("sae_it_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn test_sae_media_bundle_pack_list_and_tamper() {
    let root = temp_test_dir("media");
    let med_dir = root.join("med");
    fs::create_dir_all(med_dir.join("docs")).unwrap();
    fs::create_dir_all(med_dir.join("badges")).unwrap();
    fs::create_dir_all(med_dir.join("data")).unwrap();

    fs::write(med_dir.join("docs/readme.txt"), b"Offline HoverKart bundle docs\n").unwrap();
    fs::write(
        med_dir.join("badges/emblem.svg"),
        b"<svg width=\"16\" height=\"16\"><rect width=\"16\" height=\"16\"/></svg>",
    )
    .unwrap();
    assert_eq!(
        stackc::sae::sc_sae_sdat_write(
            med_dir.join("data/preset.dat").to_str().unwrap(),
            "cfg",
            "track=1;lap=3",
        ),
        1
    );

    let exe_path = root.join("dummy.exe");
    fs::write(&exe_path, b"MZ\x90\x00TEST_PAYLOAD_FOR_SAE_BUNDLE").unwrap();
    let out_sae = root.join("bundle_test.sae");
    let manifest = r#"{"name":"Bundle Test","slug":"bundle_test","app_kind":"game","version":"1.0"}"#;

    let sz = stackc::sae::sc_sae_pack_bundle(
        exe_path.to_str().unwrap(),
        out_sae.to_str().unwrap(),
        manifest,
        "",
        med_dir.to_str().unwrap(),
    );
    assert!(sz > 0, "sc_sae_pack_bundle failed");
    assert!(stackc::sae::sc_sae_verify(out_sae.to_str().unwrap()));

    let info = stackc::sae::sc_sae_inspect(out_sae.to_str().unwrap());
    assert!(info.contains("\"has_media\":true"), "info: {}", info);
    assert!(info.contains("\"media_count\":3"), "info: {}", info);

    let listing = stackc::sae::sc_sae_media_list(out_sae.to_str().unwrap());
    assert!(listing.contains("docs/readme.txt"), "listing: {}", listing);
    assert!(listing.contains("badges/emblem.svg"), "listing: {}", listing);
    assert!(listing.contains("data/preset.dat"), "listing: {}", listing);

    // Flip 1 byte near the end of the bundled .sae and confirm verification catches it.
    let mut raw = fs::read(&out_sae).unwrap();
    let idx = raw.len() - 40;
    raw[idx] ^= 0x01;
    let tampered = root.join("tampered.sae");
    fs::write(&tampered, &raw).unwrap();
    assert!(!stackc::sae::sc_sae_verify(tampered.to_str().unwrap()));

    // Disguised PE executable with .jpg extension must be rejected by strict media validator.
    let bad_dir = root.join("bad_med");
    fs::create_dir_all(&bad_dir).unwrap();
    fs::write(bad_dir.join("evil.jpg"), b"MZ\x90\x00\x03\x00\x00\x00fake_jpeg").unwrap();
    let bad_sae = root.join("bad_bundle.sae");
    let bad_sz = stackc::sae::sc_sae_pack_bundle(
        exe_path.to_str().unwrap(),
        bad_sae.to_str().unwrap(),
        manifest,
        "",
        bad_dir.to_str().unwrap(),
    );
    assert_eq!(bad_sz, 0, "disguised MZ .jpg must be rejected");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_sae_installer_install_scan_and_uninstall() {
    let root = temp_test_dir("inst");
    let med_dir = root.join("med");
    let lib_dir = root.join("sae_lib");
    fs::create_dir_all(med_dir.join("docs")).unwrap();
    fs::create_dir_all(med_dir.join("data")).unwrap();
    fs::write(med_dir.join("docs/guide.txt"), b"Track notes").unwrap();
    assert_eq!(
        stackc::sae::sc_sae_sdat_write(
            med_dir.join("data/cfg.dat").to_str().unwrap(),
            "cfg",
            "fps=60",
        ),
        1
    );

    let exe_path = root.join("app.exe");
    fs::write(&exe_path, b"MZ\x90\x00INSTALLER_TEST_EXE").unwrap();
    let pkg_sae = root.join("inst_demo.sae");
    let manifest = r#"{"name":"Install Demo","slug":"inst_demo","app_kind":"app","version":"2.0"}"#;

    let sz = stackc::sae::sc_sae_pack_bundle(
        exe_path.to_str().unwrap(),
        pkg_sae.to_str().unwrap(),
        manifest,
        "",
        med_dir.to_str().unwrap(),
    );
    assert!(sz > 0);

    let res = stackc::sae::sc_sae_install_pkg(pkg_sae.to_str().unwrap(), lib_dir.to_str().unwrap());
    assert!(res.contains("\"ok\":true"), "install res: {}", res);

    let installed_sae = lib_dir.join("inst_demo.sae");
    assert!(installed_sae.is_file());
    assert!(stackc::sae::sc_sae_verify(installed_sae.to_str().unwrap()));
    assert!(lib_dir.join("medium/inst_demo/docs/guide.txt").is_file());
    assert!(lib_dir.join("medium/inst_demo/data/cfg.dat").is_file());

    let scan = stackc::sae::sc_sae_lib_scan(lib_dir.to_str().unwrap());
    assert!(scan.contains("inst_demo"), "scan: {}", scan);

    let rm = stackc::sae::sc_sae_uninstall_pkg("inst_demo", lib_dir.to_str().unwrap());
    assert_eq!(rm, 1);
    assert!(!installed_sae.exists());
    assert!(!lib_dir.join("medium/inst_demo").exists());
    let scan_after = stackc::sae::sc_sae_lib_scan(lib_dir.to_str().unwrap());
    assert!(!scan_after.contains("inst_demo"), "scan after uninstall: {}", scan_after);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_hoverkart_v4_sae_strict_verify() {
    let mut game_path = std::path::PathBuf::from(ws_root());
    game_path.push("games/zen_hoverkart.sc");
    if !game_path.is_file() {
        return;
    }
    let src = fs::read_to_string(&game_path).unwrap();
    let prog = parse_source(&src).unwrap();
    let rep = stackc::verifier::verify_program_with_sae(&prog, game_path.parent(), true);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    assert_eq!(rep.locks, 0, "expected lock-free hoverkart v4");
    assert!(
        (rep.warp_eff - 1.0).abs() < 1e-6,
        "expected warp_eff == 1.0, got {}",
        rep.warp_eff
    );
    let (opt, stats) = optimize_program(&prog);
    assert!(stats.fma_fused > 0, "expected positive fma_fused count");
    let wgsl = emit_wgsl(&opt, &rep);
    assert!(wgsl.contains("@compute"), "expected @compute in WGSL output");
}

#[test]
fn test_whisker_isle_sae_strict_verify() {
    let mut demo_path = std::path::PathBuf::from(ws_root());
    demo_path.push("games/whisker_isle.sc");
    let src = fs::read_to_string(&demo_path).unwrap();
    let prog = parse_source(&src).unwrap();
    let rep = stackc::verifier::verify_program_with_sae(&prog, demo_path.parent(), true);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    assert_eq!(rep.locks, 0, "expected lock-free Whisker Isle 3D");
    assert!(
        (rep.warp_eff - 1.0).abs() < 1e-6,
        "expected warp_eff == 1.0, got {}",
        rep.warp_eff
    );
    let (opt, stats) = optimize_program(&prog);
    assert!(stats.fma_fused > 0, "expected positive fma_fused count");
    let wgsl = emit_wgsl(&opt, &rep);
    assert!(wgsl.contains("@compute"), "expected @compute in WGSL output");
}

#[test]
fn test_sae_strict_json_firewall_and_get() {
    let root = temp_test_dir("json_fw");
    let valid_path = root.join("cfg.json");
    let invalid_path = root.join("bad.json");
    fs::write(
        &valid_path,
        br#"{"world":"Whisker Isle","fps":40,"safe":true}"#,
    )
    .unwrap();
    fs::write(&invalid_path, br#"{"broken": [1, 2,}"#).unwrap();

    let ok_msg = stackc::sae::sc_sae_json_validate(valid_path.to_str().unwrap());
    assert!(ok_msg.starts_with("OK:"), "expected OK JSON, got {}", ok_msg);
    assert_eq!(
        stackc::sae::sc_sae_json_get(valid_path.to_str().unwrap(), "world"),
        "Whisker Isle"
    );
    assert_eq!(
        stackc::sae::sc_sae_json_get(valid_path.to_str().unwrap(), "fps"),
        "40"
    );

    let err_msg = stackc::sae::sc_sae_json_validate(invalid_path.to_str().unwrap());
    assert!(
        err_msg.starts_with("ERR:"),
        "expected ERR JSON, got {}",
        err_msg
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_sae_strict_zip_pack_list_read_and_firewalls() {
    let root = temp_test_dir("zip_fw");
    let src_dir = root.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(src_dir.join("note.txt"), b"hello zip").unwrap();
    fs::write(src_dir.join("cfg.json"), br#"{"k":"v"}"#).unwrap();

    let out_zip = root.join("bundle.zip");
    assert_eq!(
        stackc::sae::sc_sae_zip_pack(src_dir.to_str().unwrap(), out_zip.to_str().unwrap()),
        1
    );
    let listed = stackc::sae::sc_sae_zip_list(out_zip.to_str().unwrap());
    assert!(listed.contains("note.txt"), "zip list: {}", listed);
    assert!(listed.contains("cfg.json"), "zip list: {}", listed);

    let read_ok = stackc::sae::sc_sae_zip_read(out_zip.to_str().unwrap(), "note.txt");
    assert_eq!(read_ok, "hello zip");

    let trav = stackc::sae::sc_sae_zip_read(out_zip.to_str().unwrap(), "../evil.txt");
    assert!(
        trav.is_empty() || trav.starts_with("ERR:"),
        "traversal read must not leak data: {}",
        trav
    );

    let bad_dir = root.join("bad_src");
    fs::create_dir_all(&bad_dir).unwrap();
    fs::write(bad_dir.join("evil.exe"), b"MZ\x90\x00EVIL").unwrap();
    let bad_zip = root.join("bad.zip");
    assert_eq!(
        stackc::sae::sc_sae_zip_pack(bad_dir.to_str().unwrap(), bad_zip.to_str().unwrap()),
        0,
        "executable inside zip src dir must be rejected"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_sai1_pack_verify_tamper_and_install() {
    let root = temp_test_dir("sai1_pkg");
    let med_dir = root.join("med");
    let lib_dir = root.join("sae_lib");
    fs::create_dir_all(&med_dir).unwrap();
    fs::write(med_dir.join("info.txt"), b"island medium notes").unwrap();

    let exe_path = root.join("app.exe");
    fs::write(&exe_path, b"MZ\x90\x00SAI1_TEST_PAYLOAD").unwrap();
    let pkg_sae = root.join("sai_test.sae");
    let manifest =
        r#"{"name":"Sai Test","slug":"sai_test","app_kind":"demo","version":"1.0"}"#;
    let sz = stackc::sae::sc_sae_pack_bundle(
        exe_path.to_str().unwrap(),
        pkg_sae.to_str().unwrap(),
        manifest,
        "",
        med_dir.to_str().unwrap(),
    );
    assert!(sz > 0);

    let out_sai = root.join("sai_test.sai");
    let packed = stackc::sae::sc_sae_pack_sai(
        pkg_sae.to_str().unwrap(),
        med_dir.to_str().unwrap(),
        out_sai.to_str().unwrap(),
    );
    assert!(packed > 0, "expected sc_sae_pack_sai > 0, got {}", packed);
    assert!(stackc::sae::sc_sae_verify_sai(out_sai.to_str().unwrap()));

    let info = stackc::sae::sc_sae_inspect_sai(out_sai.to_str().unwrap());
    assert!(info.contains("\"format\":\"SAI1\""), "info: {}", info);
    assert!(info.contains("\"slug\":\"sai_test\""), "info: {}", info);

    let inst =
        stackc::sae::sc_sae_install_sai(out_sai.to_str().unwrap(), lib_dir.to_str().unwrap());
    assert!(inst.contains("\"ok\":true"), "install res: {}", inst);
    assert!(lib_dir.join("sai_test.sae").is_file());
    assert!(lib_dir.join("medium/sai_test/info.txt").is_file());

    let tampered_sai = root.join("tampered.sai");
    let mut raw = fs::read(&out_sai).unwrap();
    let n = raw.len();
    raw[n - 1] ^= 0x55;
    fs::write(&tampered_sai, &raw).unwrap();
    assert!(
        !stackc::sae::sc_sae_verify_sai(tampered_sai.to_str().unwrap()),
        "tampered SAI1 archive must fail verification"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_sae_system_installer_base_exs_isolated() {
    let root = temp_test_dir("sys_base_exs");
    let src_bins = root.join("src_bins");
    let lib_dir = root.join("sae_lib");
    fs::create_dir_all(&src_bins).unwrap();
    for bin in ["sae_runner.exe", "sae_runner_front_end.exe", "sc_top_runs.exe"] {
        fs::write(src_bins.join(bin), b"MZ\x90\x00DUMMY_RUNNER_BIN").unwrap();
    }

    let res = stackc::sae::sc_sae_install_runner_system(
        src_bins.to_str().unwrap(),
        lib_dir.to_str().unwrap(),
        0,
        0,
    );
    assert!(res.contains("\"ok\":true"), "sys install res: {}", res);

    let base_dir = stackc::sae::sc_sae_base_exs_dir(lib_dir.to_str().unwrap());
    assert!(
        base_dir.ends_with("medium/base_exs"),
        "expected medium/base_exs suffix, got {}",
        base_dir
    );
    for bin in ["sae_runner.exe", "sae_runner_front_end.exe", "sc_top_runs.exe"] {
        assert!(
            lib_dir.join("medium/base_exs").join(bin).is_file(),
            "missing {} in medium/base_exs",
            bin
        );
    }
    let top_sae_count = fs::read_dir(&lib_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("sae"))
        .count();
    assert_eq!(top_sae_count, 0, "system installer must not pre-install .sae apps");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_sc_top_runs_batch_and_vm_runtime() {
    assert!(stackc::sae::sc_top_eval("2 + 3 * 4").contains("14"));
    let batch = stackc::sae::sc_top_batch("E:1000/25;; T:600p");
    assert!(batch.contains("40"), "batch output: {}", batch);
    assert!(batch.contains("1066x600"), "batch output: {}", batch);

    let src = r#"
@mem(4MB) @cache(64KB) @call(64KB)
fn main() -> i64 {
    s_eval = sc_top_eval("10+5");
    s_bat = sc_top_batch("E:6*7");
    if s_eval != "15" { return 1; }
    if !str_contains(s_bat, "42") { return 2; }
    return 0;
}
"#;
    let prog = parse_source(src).unwrap();
    let rep = verify_program(&prog, None);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    let res = run_program(&prog, &rep);
    assert!(res.ok, "vm error: {:?}", res.error);
    assert!((res.return_value.as_f64() - 0.0).abs() < 1e-6);
}

#[test]
fn test_call_stack_modes_leaf_tco_inline_and_bit_pack() {
    let src = r#"
@mem(4KB);
@call(1KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);
@stack frame_flags(64B, pack: bit);

fn add_leaf(in i_a, in i_b) -> i64 => i_a + i_b;

@max_depth(32)
fn sum_down(in i_n, in i_acc) -> i64 {
    if i_n <= 0 {
        return i_acc;
    }
    return sum_down(in i_n - 1, in i_acc + i_n);
}

@max_depth(8)
fn depth_trace(in i_d) -> i64 {
    if i_d <= 0 {
        return call_depth() * 100 + call_pack_frame(0, 4, 7);
    }
    return depth_trace(in i_d - 1);
}

fn main() -> i64 {
    b_ok = true;
    b_alt = false;
    b_f2 = true;
    b_f3 = false;
    i_leaf = add_leaf(in 10, in 20);
    i_tail = sum_down(in 10, in 0);
    i_tr = depth_trace(in 2);
    i_s0 = call_slice(i_tr, 0, 8);
    i_sh = call_shl(1, 0);
    if b_ok && !b_alt && b_f2 && !b_f3 {
        return i_leaf + i_tail + (i_s0 >= 0 ? 1 : 0) + (i_sh >= 1 ? 1 : 0);
    }
    return 0;
}
"#;
    let prog = parse_source(src).expect("parse bitframe call program");
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    assert_eq!(rep.call_mode, "bitframe");
    assert!(rep.saved_call_b > 0, "expected saved_call_b > 0, got {}", rep.saved_call_b);
    assert!(rep.var_stack_saved_b > 0, "expected var_stack_saved_b > 0, got {}", rep.var_stack_saved_b);
    let (opt, stats) = optimize_program(&prog);
    assert!(stats.inlined_calls > 0, "expected inlined_calls > 0, got {}", stats.inlined_calls);
    assert!(rep.opt_tco > 0, "expected rep.opt_tco > 0, got {}", rep.opt_tco);
    let res = run_program(&opt, &rep);
    assert!(res.ok, "vm run failed: {:?}", res.error);
    assert_eq!(res.return_value.as_i64(), 87);
    let rs = emit_rust(&opt, &rep);
    assert!(rs.contains("ScCallGuard"), "expected selective ScCallGuard in Rust output");
}

#[test]
fn test_switch_val_bit_call_and_auto_promote() {
    let src = r#"
@mem(16KB); @cache(4KB); @call(1KB, mode: compact, stride: 4);

fn classify_val(in i_k) -> i64 {
    switch i_k {
        case 0, 1 => return 10;
        case 2..4 => return 25;
        default => return 99;
    }
}

fn classify_chain(in i_k) -> i64 {
    if i_k == 1 {
        return 7;
    } else if i_k == 2 {
        return 14;
    } else if i_k == 3 {
        return 21;
    } else if i_k == 4 {
        return 28;
    } else {
        return 0;
    }
}

fn bit_probe(in i_mask) -> i64 {
    switch @bit i_mask {
        case 0 => return 100;
        case 2 => return 200;
        default => return 300;
    }
}

@max_depth(8)
fn call_probe(in i_d) -> i64 {
    if i_d > 0 {
        i_sub = call_probe(in i_d - 1);
        return i_sub;
    }
    switch @call(4) 0x2B19 {
        case 0x9, 0xB => return 5;
        default => return 1;
    }
}

@gpu(8, 8) @shared(1KB)
functio sw_kernel(in i_gx, in i_gy, out g_fb) -> void {
    f_c = 0.25;
    switch bit_popcnt(0x5) {
        case 1 => f_c = 0.5;
        case 2 => f_c = 0.75;
        default => f_c = 1.0;
    }
    g_fb.set(i_gx, i_gy, rgba(f_c, 0.2, 0.4, 1.0));
}

fn main() -> i64 {
    g_fb = img(8, 8);
    dispatch(sw_kernel, 8, 8, out g_fb);
    return classify_val(in 1) + classify_val(in 3) + classify_chain(in 2) + bit_probe(in 4) + call_probe(in 1);
}
"#;
    let prog = parse_source(src).expect("parse switch modes program");
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    assert!((rep.warp_eff - 1.0).abs() < 1e-6, "expected warp_eff == 1.0, got {}", rep.warp_eff);
    let (opt, stats) = optimize_program(&prog);
    assert!(stats.switches_optimized > 0, "expected else-if auto-promotion switches_optimized > 0");
    let res = run_program(&opt, &rep);
    assert!(res.ok, "vm run failed: {:?}", res.error);
    assert_eq!(res.return_value.as_i64(), 10 + 25 + 14 + 200 + 5);
    let rs = emit_rust(&opt, &rep);
    let c11 = emit_c11(&opt, &rep);
    let wgsl = emit_wgsl(&opt, &rep);
    assert!(rs.contains("match "), "expected Rust match for switch");
    assert!(c11.contains("switch "), "expected C11 switch");
    assert!(wgsl.contains("@compute"), "expected WGSL @compute");
}

#[test]
fn test_parallel_bitops_swar_morton_pdep_and_stdlib() {
    let src = r#"
@mem(4KB);
include "std/bitops" as bo;
include "std/compress" as comp;
include "std/extmath" as em;

@components {
    bo: +[bit_morton_tile_idx];
    comp: +[bitplane_pack4];
    em: +[bit_fast_ilog2];
}

fn main() -> i64 {
    i_pop = bit_popcnt(0xF0F0);
    i_clz = bit_clz(1);
    i_ctz = bit_ctz(8);
    i_m2 = bit_morton2_enc(12, 7);
    i_mx = bit_morton2_dec_x(i_m2);
    i_my = bit_morton2_dec_y(i_m2);
    i_m3 = bit_morton3_enc(3, 2, 1);
    i_m3z = bit_morton3_dec(i_m3, 2);
    i_dep = bit_pdep(0x5, 0x55);
    i_ext = bit_pext(i_dep, 0x55);
    i_sw = swar_add4(0x01020304, 0x01010101);
    i_lerp = swar_rgba_lerp(0x00000000, 0x64646464, 128);
    f_b = bit_bayer4(1, 2);
    i_pk = bit_pack_sdf64(1, 3, vec3(1.5, -0.5, 2.0), -10.0, 10.0);
    w_up = bit_unpack_sdf_pos(i_pk, -10.0, 10.0);
    i_tile = bo.bit_morton_tile_idx(in 13, in 7, in 2);
    i_pack = comp.bitplane_pack4(in 10, in 20, in 30, in 40);
    i_log = em.bit_fast_ilog2(in 256);
    if i_pop == 8 && i_clz == 63 && i_ctz == 3 && i_mx == 12 && i_my == 7
        && i_m3z == 1 && i_ext == 5 && i_sw == 0x02030405 && i_lerp > 0
        && f_b >= 0.0 && i_pk != 0 && w_up.x > 1.0 && i_tile >= 0
        && i_pack > 0 && i_log == 8
    {
        return 42;
    }
    return 0;
}
"#;
    let prog = parse_source(src).expect("parse parallel bitops + stdlib");
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    let (opt, _stats) = optimize_program(&prog);
    let res = run_program(&opt, &rep);
    assert!(res.ok, "vm run failed: {:?}", res.error);
    assert_eq!(res.return_value.as_i64(), 42);
}

#[test]
fn test_bitstack_showcase_example_and_sae() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let mut demo_path = PathBuf::from(ws_root());
            demo_path.push("examples/bitstack_showcase.sc");
            let src = fs::read_to_string(&demo_path).expect("read examples/bitstack_showcase.sc");
            let prog = parse_source(&src).expect("parse bitstack_showcase");
            let rep = stackc::verifier::verify_program_with_sae(&prog, demo_path.parent(), true);
            assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
            assert_eq!(rep.locks, 0);
            let (opt, _stats) = optimize_program(&prog);
            let res = run_program(&opt, &rep);
            assert!(res.ok, "vm run bitstack_showcase failed: {:?}", res.error);
            assert_eq!(res.return_value.as_i64(), 0);
        })
        .expect("spawn stack test thread")
        .join()
        .expect("join bitstack showcase thread");
}

#[test]
fn test_sc_top_runs_v45_opcodes() {
    let exe = sibling_bin_exe("sc_top_runs");
    assert!(exe.exists(), "sc_top_runs.exe must exist for test");
    let out = std::process::Command::new(&exe)
        .current_dir(ws_root())
        .args(["--batch", "W:morton2(12,7);; C:games\\whisker_isle.sc;; P:grid(256,256,16);; E:(0xF0 & 0x3C) << 2;; S:bitgame600p"])
        .output()
        .expect("run sc_top_runs.exe");
    assert!(out.status.success(), "sc_top_runs failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("0|W|dec=122|hex=0x7a"), "missing W output: {}", stdout);
    assert!(stdout.contains("1|C|OK|file=whisker_isle.sc|mode=bitframe"), "missing C output: {}", stdout);
    assert!(stdout.contains("2|P|grid=256x256@16b"), "missing P output: {}", stdout);
    assert!(stdout.contains("3|ok|192"), "expected 3|ok|192: {}", stdout);
    assert!(stdout.contains("4|S|bitgame600p|"), "missing S:bitgame600p output: {}", stdout);
}

#[test]
fn test_poly_numeral_exact_series_and_all_shapes_bijection() {
    let src = r#"
@mem(16KB); @cache(4KB); @call(1KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@gpu(8, 8) @shared(1KB)
functio poly_gpu_shade(in i_gx, in i_gy, out g_fb) -> void {
    f_c = poly_proc_f01(6, i_gx, i_gy);
    i_hx = poly_hex_enc(i_gx, i_gy);
    f_t = float(bit_and(i_hx, 15)) * 0.05;
    g_fb.set(i_gx, i_gy, rgba(f_c, f_t, 0.3, 1.0));
}

fn check_series(in i_k) -> i64 {
    i_fold = poly_tri_enc(2, 3) + poly_sq_enc(2, 3) + poly_cheb_enc(3, 2);
    if poly_tri_dec_a(1) != 1 || poly_tri_dec_b(1) != 1 { return 1; }
    if poly_tri_dec_a(2) != 1 || poly_tri_dec_b(2) != 2 { return 2; }
    if poly_tri_dec_a(3) != 2 || poly_tri_dec_b(3) != 1 { return 3; }
    if poly_tri_dec_a(4) != 1 || poly_tri_dec_b(4) != 3 { return 4; }
    if poly_tri_dec_a(5) != 2 || poly_tri_dec_b(5) != 2 { return 5; }
    if poly_tri_dec_a(6) != 3 || poly_tri_dec_b(6) != 1 { return 6; }
    if poly_tri_dec_a(10) != 4 || poly_tri_dec_b(10) != 1 { return 7; }

    if poly_sq_dec_a(1) != 1 || poly_sq_dec_b(1) != 1 { return 11; }
    if poly_sq_dec_a(2) != 1 || poly_sq_dec_b(2) != 3 { return 12; }
    if poly_sq_dec_a(3) != 1 || poly_sq_dec_b(3) != 2 { return 13; }
    if poly_sq_dec_a(4) != 2 || poly_sq_dec_b(4) != 1 { return 14; }
    if poly_sq_dec_a(5) != 1 || poly_sq_dec_b(5) != 5 { return 15; }
    if poly_sq_dec_a(6) != 1 || poly_sq_dec_b(6) != 4 { return 16; }
    if poly_sq_dec_a(7) != 2 || poly_sq_dec_b(7) != 3 { return 17; }
    if poly_sq_dec_a(8) != 2 || poly_sq_dec_b(8) != 2 { return 18; }
    if poly_sq_dec_a(9) != 3 || poly_sq_dec_b(9) != 1 { return 19; }
    if poly_sq_dec_a(10) != 1 || poly_sq_dec_b(10) != 7 { return 20; }

    l_sides[8] = [3, 4, 5, 6, 7, 8, 16];
    for i_i in 0..7 {
        i_s = int(l_sides[i_i]);
        for i_n in 1..257 {
            i_a = poly_dec_a(i_s, i_n);
            i_b = poly_dec_b(i_s, i_n);
            if poly_enc(i_s, i_a, i_b) != i_n { return 30 + i_s; }
        }
    }
    for i_n in 1..257 {
        if poly_cheb_enc(poly_cheb_dec_a(i_n), poly_cheb_dec_b(i_n)) != i_n { return 40; }
        if poly_hex_enc(poly_hex_dec_q(i_n), poly_hex_dec_r(i_n)) != i_n { return 41; }
        if poly_dia_enc(poly_dia_dec_x(i_n), poly_dia_dec_y(i_n)) != i_n { return 42; }
        if poly_tet_enc(poly_tet_dec(i_n, 0), poly_tet_dec(i_n, 1), poly_tet_dec(i_n, 2)) != i_n { return 43; }
        if poly_pyr_enc(poly_pyr_dec(i_n, 0), poly_pyr_dec(i_n, 1), poly_pyr_dec(i_n, 2)) != i_n { return 44; }
        if poly_cube_enc(poly_cube_dec(i_n, 0), poly_cube_dec(i_n, 1), poly_cube_dec(i_n, 2)) != i_n { return 45; }
    }
    if i_fold <= 0 { return 46; }
    return 99 + i_k;
}

fn main() -> i64 {
    g_fb = img(8, 8);
    dispatch(poly_gpu_shade, 8, 8, out g_fb);
    return check_series(in 1);
}
"#;
    let prog = parse_source(src).expect("parse poly numeral test");
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    assert!((rep.warp_eff - 1.0).abs() < 1e-6);
    let (opt, stats) = optimize_program(&prog);
    assert!(stats.folded_exprs > 0, "expected folded_exprs > 0");
    let res = run_program(&opt, &rep);
    assert!(res.ok, "vm run failed: {:?}", res.error);
    assert_eq!(res.return_value.as_i64(), 100);
    let rs = emit_rust(&opt, &rep);
    let c11 = emit_c11(&opt, &rep);
    let wgsl = emit_wgsl(&opt, &rep);
    assert!(rs.contains("sc_poly_"), "expected sc_poly_ in Rust codegen");
    assert!(c11.contains("sc_poly_"), "expected sc_poly_ in C11 codegen");
    assert!(wgsl.contains("@compute"), "expected @compute in WGSL");
    assert!(wgsl.contains("sc_poly_proc_f01"), "expected sc_poly_proc_f01 in WGSL");
}

#[test]
fn test_polynum_and_compress_stdlib_skewed_packing() {
    let src = r#"
@mem(16KB); @cache(4KB); @call(4KB, mode: bitframe, stride: 4);
include "std/polynum" as pn;
include "std/compress" as comp;

@components {
    pn: +[poly_best_sides, poly_pair_enc_signed, poly_pair_dec_signed_x, poly_pair_dec_signed_y, poly_hash_triple_x, poly_hash_triple_y, poly_hash_triple_z, poly_hex_cell_id, poly_hex_caustic, poly_skew_delta_encode_list, poly_skew_delta_decode_list, poly_rle_pack_list, poly_rle_unpack_list, poly_voxel_pack_list, poly_voxel_unpack_list];
    comp: +[poly_pair_compress_list, poly_pair_decompress_list, poly_triple_pack3, poly_triple_unpack3, poly_compress_bits_est];
}

fn main() -> i64 {
    i_s = pn.poly_best_sides(in 4, in 64);
    if i_s != 18 { return 1; }
    i_n_opt = poly_enc(i_s, 4, 64);
    i_n_tri = poly_enc(3, 4, 64);
    if i_n_opt != 393 || i_n_tri != 2215 || i_n_opt >= i_n_tri { return 2; }
    i_bopt = comp.poly_compress_bits_est(in i_s, in 4, in 64);
    i_btri = comp.poly_compress_bits_est(in 3, in 4, in 64);
    if i_bopt >= i_btri { return 3; }

    i_sp = pn.poly_pair_enc_signed(in i_s, in -3, in 17);
    if pn.poly_pair_dec_signed_x(in i_s, in i_sp) != -3 || pn.poly_pair_dec_signed_y(in i_s, in i_sp) != 17 { return 4; }

    l_rraw[16] = [4, 4, 4, -9, -9, 12, 12, 12, 12];
    l_rpk[8] = [];
    l_rout[16] = [];
    pn.poly_rle_pack_list(in l_rraw, out l_rpk, in i_s);
    pn.poly_rle_unpack_list(in l_rpk, out l_rout, in i_s);
    if l_rout.len() != l_rraw.len() || int(l_rout[3]) != -9 || int(l_rout[8]) != 12 { return 5; }

    l_draw[8] = [10, 12, 15, 11, 20, 21];
    l_dpk[8] = [];
    l_dout[8] = [];
    pn.poly_skew_delta_encode_list(in l_draw, out l_dpk, in 6);
    pn.poly_skew_delta_decode_list(in l_dpk, out l_dout, in 6);
    if l_dout.len() != l_draw.len() || int(l_dout[3]) != 11 || int(l_dout[5]) != 21 { return 6; }

    l_va[4] = [1, -2, 3];
    l_vb[4] = [10, -25, 40];
    l_vc[4] = [];
    l_oa[4] = [];
    l_ob[4] = [];
    comp.poly_pair_compress_list(in l_va, in l_vb, out l_vc, in i_s);
    comp.poly_pair_decompress_list(in l_vc, out l_oa, out l_ob, in i_s);
    if int(l_oa[1]) != -2 || int(l_ob[2]) != 40 { return 7; }

    l_vx[4] = [-1, 3, 0];
    l_vy[4] = [2, -4, 5];
    l_vz[4] = [0, 1, -2];
    l_vp[4] = [];
    l_ox[4] = []; l_oy[4] = []; l_oz[4] = [];
    pn.poly_voxel_pack_list(in l_vx, in l_vy, in l_vz, out l_vp);
    pn.poly_voxel_unpack_list(in l_vp, out l_ox, out l_oy, out l_oz);
    if int(l_ox[1]) != 3 || int(l_oy[2]) != 5 || int(l_oz[2]) != -2 { return 8; }

    i_tp = comp.poly_triple_pack3(in -4, in 7, in -1);
    if comp.poly_triple_unpack3(in i_tp, in 0) != -4 || comp.poly_triple_unpack3(in i_tp, in 2) != -1 { return 9; }

    if pn.poly_hex_cell_id(in 1.5, in 2.2, in 1.0) <= 0 { return 10; }
    if pn.poly_hex_caustic(in 1.5, in 2.2, in 0.4) < 0.0 { return 11; }
    if pn.poly_hash_triple_x(in 9, in 1, in -2) < 0.0 || pn.poly_hash_triple_y(in 9, in 1, in -2) < 0.0 || pn.poly_hash_triple_z(in 9, in 1, in -2) < 0.0 { return 12; }
    return 0;
}
"#;
    let prog = parse_source(src).expect("parse polynum stdlib test");
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    let (opt, _stats) = optimize_program(&prog);
    let res = run_program(&opt, &rep);
    assert!(res.ok, "vm run failed: {:?}", res.error);
    assert_eq!(res.return_value.as_i64(), 0);
}

#[test]
fn test_polynum_showcase_example_and_sae() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let mut demo_path = PathBuf::from(ws_root());
            demo_path.push("examples/polynum_showcase.sc");
            let src = fs::read_to_string(&demo_path).expect("read examples/polynum_showcase.sc");
            let prog = parse_source(&src).expect("parse polynum_showcase");
            let rep = stackc::verifier::verify_program_with_sae(&prog, demo_path.parent(), true);
            assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
            assert_eq!(rep.locks, 0);
            let (opt, _stats) = optimize_program(&prog);
            let res = run_program(&opt, &rep);
            assert!(res.ok, "vm run polynum_showcase failed: {:?}", res.error);
            assert_eq!(res.return_value.as_i64(), 0);
        })
        .expect("spawn stack test thread")
        .join()
        .expect("join polynum showcase thread");
}

#[test]
fn test_sc_top_runs_poly_numeral_opcode() {
    let exe = sibling_bin_exe("sc_top_runs");
    assert!(exe.exists(), "sc_top_runs.exe must exist for test");
    let out = std::process::Command::new(&exe)
        .current_dir(ws_root())
        .args(["--batch", "N:tri(1..10);; N:sq(1..10);; N:poly(5,1..6);; N:tune(4,64);; N:hex(1..7);; S:polyworld"])
        .output()
        .expect("run sc_top_runs.exe N:");
    assert!(out.status.success(), "sc_top_runs N: failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("0|N|tri|biject=OK|1:(1,1);2:(1,2);3:(2,1);"), "missing tri output: {}", stdout);
    assert!(stdout.contains("1|N|sq|biject=OK|1:(1,1);2:(1,3);3:(1,2);4:(2,1);5:(1,5);"), "missing sq output: {}", stdout);
    assert!(stdout.contains("2|N|poly5|biject=OK|"), "missing poly5 output: {}", stdout);
    assert!(stdout.contains("3|N|tune|a_max=4|b_max=64|s_opt=18|poly_max=393|tri_max=2215|gain=5.64x"), "missing tune output: {}", stdout);
    assert!(stdout.contains("4|N|hex|biject=OK|1:(0,0);"), "missing hex output: {}", stdout);
    assert!(stdout.contains("5|S|polyworld|"), "missing polyworld output: {}", stdout);
}

static NEURAL_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn test_dynaveo_binary_conditionality_cjump_goto_and_determinism() {
    // bits=010 (2 lists -> 1-bit prefix): bit0=0 starts at L0, bit1=1 takes cjump(1, stop) true branch -> goto(1, 0)
    let seq_spec = "seq bits=010 L0[0: v=poly_sq(4,64), emit(v=v,step0=1,score=0.45) -> cjump(1, stop); 1: emit(step1=2) -> goto(1, 0)] L1[0: pk=poly_enc(18,4,64), emit(pk=pk,routed=1,score=0.92) -> stop]";
    let seq_out = stackc::sae::sc_dynaveo(seq_spec, "");
    assert_eq!(stackc::sae::sc_dynaveo_get(&seq_out, "v"), "1233", "L0 step0 missing: {}", seq_out);
    assert_eq!(stackc::sae::sc_dynaveo_get(&seq_out, "step1"), "2", "cjump(1,stop) on bit1=1 failed: {}", seq_out);
    assert_eq!(stackc::sae::sc_dynaveo_get(&seq_out, "pk"), "393", "cross-list goto(1,0) failed: {}", seq_out);
    assert_eq!(stackc::sae::sc_dynaveo_get(&seq_out, "routed"), "1", "L1 routed flag missing: {}", seq_out);

    // bit0=1 selects L1 directly as starting list
    let seq_l1 = stackc::sae::sc_dynaveo("seq bits=110 L0[0: v=poly_sq(4,64), emit(v=v,score=0.45) -> cjump(1, stop); 1: emit(step1=2) -> goto(1, 0)] L1[0: pk=poly_enc(18,4,64), emit(pk=pk,routed=1,score=0.92) -> stop]", "");
    assert_eq!(stackc::sae::sc_dynaveo_get(&seq_l1, "v"), "", "bit0=1 must start at L1 directly, skipping L0");
    assert_eq!(stackc::sae::sc_dynaveo_get(&seq_l1, "pk"), "393", "L1 start missing: {}", seq_l1);

    // Binary bit=0 on L0 start (bit1=0) skips L0:0's true target via cjump(1, stop)
    let seq_stop = stackc::sae::sc_dynaveo(
        "seq bits=0 L0[0: v=11, emit(v=v,score=0.4) -> cjump(1, stop); 1: emit(step1=99) -> stop]",
        "",
    );
    assert_eq!(stackc::sae::sc_dynaveo_get(&seq_stop, "v"), "11");
    assert_eq!(stackc::sae::sc_dynaveo_get(&seq_stop, "step1"), "", "bit=0 must stop instead of taking cjump true branch");

    // Two parallel sweeps with identical spec must yield byte-identical DV1 packets and FNV-64 hash
    let par_spec = "par bound=32 bits=101 L0[0: a=4, b=64, s=18, pk=poly_enc(s,a,b), emit(best_s=s,a_max=a,b_max=b,pk=pk,score=0.88) -> cjump(1, stop); 1: emit(pow2=1) -> stop] L1[0: emit(noise=7,score=0.25) -> stop] L2[0: emit(s2=10,score=0.70) -> stop]";
    let r1 = stackc::sae::sc_dynaveo(par_spec, "");
    let r2 = stackc::sae::sc_dynaveo(par_spec, "");
    assert_eq!(r1, r2, "parallel dynaveo execution must be strictly deterministic");
    assert_eq!(stackc::sae::sc_dynaveo_get(&r1, "best_lane"), "L0");
    assert_eq!(stackc::sae::sc_dynaveo_get(&r1, "lanes"), "3");
    assert!(!stackc::sae::sc_dynaveo_get(&r1, "hash").is_empty());
}

#[test]
fn test_dynaveo_complex_chaining_ignores_unused_fields() {
    let stage1 = stackc::sae::sc_dynaveo(
        "par bits=11 L0[0: a=4, b=64, s=18, pk=poly_enc(s,a,b), emit(best_s=s,a_max=a,b_max=b,pk=pk,unused_x=111,unused_y=222,score=0.91) -> stop] L1[0: emit(noise_a=333,noise_b=444,score=0.30) -> stop]",
        "",
    );
    assert_eq!(stackc::sae::sc_dynaveo_get(&stage1, "pk"), "393");

    let stage2 = stackc::sae::sc_dynaveo(
        "par use(best_s, a_max, b_max) L0[0: vpk=poly_enc(best_s, a_max, b_max), emit(verified_pk=vpk, best_s=best_s, score=0.96) -> stop] L1[0: db=poly_dec_b(best_s, poly_enc(best_s, a_max, b_max)), emit(chk_b=db, score=0.80) -> stop]",
        &stage1,
    );
    assert_eq!(stackc::sae::sc_dynaveo_get(&stage2, "verified_pk"), "393", "stage2 failed: {}", stage2);
    assert_eq!(stackc::sae::sc_dynaveo_get(&stage2, "L1.chk_b"), "64", "stage2 L1 failed: {}", stage2);
    assert_eq!(stackc::sae::sc_dynaveo_get(&stage2, "unused_x"), "", "unused fields must not leak");
    assert_eq!(stackc::sae::sc_dynaveo_get(&stage2, "noise_a"), "", "unused fields must not leak");
    let ignored: i64 = stackc::sae::sc_dynaveo_get(&stage2, "ignored").parse().unwrap_or(0);
    assert!(ignored > 5, "expected ignored unused fields > 5, got {} in {}", ignored, stage2);
}

#[test]
fn test_dynaveo_neural_notes_determinism_and_ngate() {
    let _guard = NEURAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert!(stackc::sae::sc_neural_note("reset").contains("reset|notes=0"));
    assert!(stackc::sae::sc_neural_note("add pow2_shift 0.65 0.92,0.90,0.70,1.0 d=16 shift").contains("tag=pow2_shift"));

    let s1 = stackc::sae::sc_neural_note("score 0.92,0.90,0.70,1.0");
    let s2 = stackc::sae::sc_neural_note("score 0.92,0.90,0.70,1.0");
    assert_eq!(s1, s2, "neural score must be deterministic");

    let learned = stackc::sae::sc_neural_note("learn pow2_shift 0.95 0.92,0.90,0.70,1.0 0.25 tuned_d16");
    assert!(learned.contains("learn|tag=pow2_shift|"), "unexpected learn reply: {}", learned);

    // ngate branches to node 1 when nscore >= 0.55 and stops on low features (< 0.55)
    let hi = stackc::sae::sc_dynaveo(
        "seq L0[0: emit(branch=0) -> ngate(0.92,0.90,0.70,1.0,0.55,1,stop); 1: emit(taken=1,score=0.95) -> stop]",
        "",
    );
    assert_eq!(stackc::sae::sc_dynaveo_get(&hi, "taken"), "1", "ngate high branch failed: {}", hi);

    let lo = stackc::sae::sc_dynaveo(
        "seq L0[0: emit(branch=0) -> ngate(0.05,0.05,0.05,0.05,0.55,1,stop); 1: emit(taken=1,score=0.95) -> stop]",
        "",
    );
    assert_eq!(stackc::sae::sc_dynaveo_get(&lo, "taken"), "", "ngate low branch should stop: {}", lo);

    // Save/load persistence round-trip using a temporary file (never touching workspace root notes)
    let tmp_notes = std::env::temp_dir().join("stackc_test_neural_notes_v47.txt");
    let tmp_str = tmp_notes.to_string_lossy().replace('\\', "/");
    let saved = stackc::sae::sc_neural_note(&format!("save {}", tmp_str));
    assert!(saved.contains("save|notes=2|"), "save failed: {}", saved);
    assert!(stackc::sae::sc_neural_note("reset").contains("notes=0"));
    let loaded = stackc::sae::sc_neural_note(&format!("load {}", tmp_str));
    assert!(loaded.contains("load|notes=2|"), "load failed: {}", loaded);
    let _ = fs::remove_file(&tmp_notes);
}

#[test]
fn test_dynaveo_optimizer_example_and_cli_batch() {
    let _guard = NEURAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let mut demo_path = PathBuf::from(ws_root());
            demo_path.push("examples/dynaveo_optimizer.sc");
            let src = fs::read_to_string(&demo_path).expect("read examples/dynaveo_optimizer.sc");
            let prog = parse_source(&src).expect("parse dynaveo_optimizer");
            let rep = stackc::verifier::verify_program_with_sae(&prog, demo_path.parent(), true);
            assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
            assert_eq!(rep.locks, 0);
            let (opt, _stats) = optimize_program(&prog);
            let res = run_program(&opt, &rep);
            assert!(res.ok, "vm run dynaveo_optimizer failed: {:?}", res.error);
            assert_eq!(res.return_value.as_i64(), 0);
        })
        .expect("spawn dynaveo optimizer thread")
        .join()
        .expect("join dynaveo optimizer thread");

    let exe = sibling_bin_exe("sc_top_runs");
    assert!(exe.exists(), "sc_top_runs.exe must exist for test");
    let batch = concat!(
        "K:reset;; ",
        "K:add pow2_shift 0.65 0.92,0.90,0.70,1.0 d=16_shift;; ",
        "K:score 0.92,0.90,0.70,1.0;; ",
        "D:par bound=32 bits=101 L0[0: a=4, b=64, s=18, pk=poly_enc(s,a,b), emit(best_s=s,a_max=a,b_max=b,pk=pk,unused=77,score=0.92)->stop] L1[0: emit(noise=1,score=0.3)->stop];; ",
        "D:par in(@prev) use(best_s,a_max,b_max) L0[0: p=poly_enc(best_s,a_max,b_max), emit(vpk=p,score=0.98)->stop];; ",
        "S:dynaveo"
    );
    let out = std::process::Command::new(exe)
        .args(["--batch", batch])
        .output()
        .expect("run sc_top_runs.exe dynaveo batch");
    assert!(out.status.success(), "sc_top_runs dynaveo batch failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("1|K|add|tag=pow2_shift|notes=1"), "missing K:add output: {}", stdout);
    assert!(stdout.contains("3|D|DV1{") && stdout.contains("best_s=18"), "missing D:par stage1 output: {}", stdout);
    assert!(stdout.contains("4|D|DV1{") && stdout.contains("vpk=393") && stdout.contains("projected=best_s,a_max,b_max"), "missing in(@prev) projection: {}", stdout);
    assert!(stdout.contains("5|S|dynaveo|"), "missing S:dynaveo blueprint: {}", stdout);
}

#[test]
fn test_altbt_four_counting_modes_and_bijections() {
    let src = r#"
@mem(256KB); @cache(4KB); @call(8KB);
fn main() -> i64 {
    if altbt_radix(0, 0) != 2 || altbt_radix(0, 1) != 3 { return 1; }
    if altbt_radix(1, 0) != 3 || altbt_radix(1, 1) != 2 { return 2; }
    if altbt_str(0, 0) != "0" || altbt_str(0, 5) != "21" || altbt_str(0, 6) != "100" { return 3; }
    if altbt_str(1, 0) != "0" || altbt_str(1, 5) != "12" || altbt_str(1, 6) != "100" { return 4; }
    if altbt_str(2, 0) != "" || altbt_str(2, 8) != "32" || altbt_str(2, 9) != "111" { return 5; }
    if altbt_str(3, 0) != "" || altbt_str(3, 9) != "23" || altbt_str(3, 10) != "111" { return 6; }
    if altbt_len(2, 0) != 0 || altbt_len(3, 64) != 5 { return 7; }
    if altbt_digit(0, 5, 0) != 1 || altbt_digit(0, 5, 1) != 2 { return 8; }
    if altbt_bij_dual_step(2, 8) != 3 || altbt_bij_dual_step(3, 10) != 3 { return 9; }

    i_n = 0;
    for i_n in 0..2000 {
        i_m = 0;
        for i_m in 0..4 {
            i_pk = altbt_pack(i_m, i_n);
            if altbt_unpack(i_m, i_pk) != i_n { return 100 + i_m; }
        }
    }
    for i_m in 0..4 {
        if altbt_unpack(i_m, altbt_pack(i_m, 123456789)) != 123456789 { return 200 + i_m; }
        if altbt_unpack(i_m, altbt_pack(i_m, 98765432101)) != 98765432101 { return 210 + i_m; }
    }
    return 0;
}
"#;
    let prog = parse_source(src).expect("parse altbt four modes test");
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    let (opt, _stats) = optimize_program(&prog);
    let res = run_program(&opt, &rep);
    assert!(res.ok, "vm run altbt four modes failed: {:?}", res.error);
    assert_eq!(res.return_value.as_i64(), 0);
}

#[test]
fn test_altbt_swar21_and_btb64_hierarchy_ops() {
    let src = r#"
@mem(256KB); @cache(4KB); @call(8KB);
fn main() -> i64 {
    // Test all 36 (a, b) pairs in 0..6 across multiple lanes for SWAR add/sub/xor/rot/flip/swap/pext/trits_eq
    i_a = 0; i_b = 0;
    for i_a in 0..6 {
        for i_b in 0..6 {
            i_pa = bit_or(i_a, bit_or(bit_shl(i_a, 3), bit_shl(i_a, 60)));
            i_pb = bit_or(i_b, bit_or(bit_shl(i_b, 3), bit_shl(i_b, 60)));
            i_sum = altbt_swar_add(i_pa, i_pb);
            if altbt_swar_sub(i_sum, i_pb) != i_pa { return 10; }
            i_ab0 = bit_and(i_a, 1); i_at0 = bit_shr(i_a, 1);
            i_bb0 = bit_and(i_b, 1); i_bt0 = bit_shr(i_b, 1);
            i_sum0 = (i_a + i_b) % 6;
            if bit_and(i_sum, 7) != i_sum0 { return 11; }
            if bit_and(bit_shr(i_sum, 60), 7) != i_sum0 { return 12; }

            i_exp0 = bit_or(bit_xor(i_ab0, i_bb0), bit_shl((i_at0 + i_bt0) % 3, 1));
            i_x = altbt_swar_xor(i_pa, i_pb);
            if bit_and(i_x, 7) != i_exp0 || bit_and(bit_shr(i_x, 60), 7) != i_exp0 { return 13; }
            if altbt_swar_trits_eq(altbt_swar_xor(altbt_swar_xor(i_x, i_pb), i_pb), i_pa) != 0x1FFFFF { return 13; }
            if altbt_swar_flip_bit(altbt_swar_flip_bit(i_pa)) != i_pa { return 14; }
            i_rot3 = altbt_swar_rot_trit(altbt_swar_rot_trit(altbt_swar_rot_trit(i_pa, 1), 1), 1);
            if i_rot3 != i_pa { return 15; }
            if altbt_swar_rot_trit(altbt_swar_rot_trit(i_pa, 1), -1) != i_pa { return 16; }
            i_sw = altbt_swar_swap(i_pa, 1);
            if altbt_swar_swap(i_sw, 0) != i_pa { return 17; }
            if altbt_swar_bits_pext(i_pa, 0) != altbt_swar_bits_pext(i_sw, 1) { return 18; }
            i_eq = altbt_swar_trits_eq(i_pa, i_pb);
            if i_at0 == i_bt0 && i_eq != 0x1FFFFF { return 19; }
        }
    }

    // Verify BTB-64 propagate / subtree / child / parent consistency across all 64 nodes
    i_leaf = 0;
    for i_leaf in 0..36 {
        i_tree = altbt_btb64_propagate(bit_shl(1, i_leaf));
        if bit_popcnt(i_tree) != 5 { return 30; }
        i_node = 28 + i_leaf;
        i_p3 = altbt_bij_parent(3, i_node);
        i_p2 = altbt_bij_parent(3, i_p3);
        i_p1 = altbt_bij_parent(3, i_p2);
        if altbt_bij_parent(3, i_p1) != 0 { return 31; }
        if bit_and(i_tree, bit_shl(1, i_node)) == 0 { return 32; }
        if bit_and(i_tree, bit_shl(1, i_p1)) == 0 { return 33; }
        if bit_and(altbt_btb64_subtree(i_p1), bit_shl(1, i_node)) == 0 { return 34; }
    }
    if altbt_bij_child(3, 0, 2) != 2 || altbt_bij_child(3, 9, 3) != 27 || altbt_bij_child(3, 27, 2) != 63 { return 35; }
    return 0;
}
"#;
    let prog = parse_source(src).expect("parse altbt swar and btb64 test");
    let rep = verify_program(&prog, Some(&examples_dir()));
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    let (opt, _stats) = optimize_program(&prog);
    let res = run_program(&opt, &rep);
    assert!(res.ok, "vm run altbt swar/btb64 failed: {:?}", res.error);
    assert_eq!(res.return_value.as_i64(), 0);
}

#[test]
fn test_altbt_showcase_example_and_sc_top_runs_a_opcode() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let mut demo_path = PathBuf::from(ws_root());
            demo_path.push("examples/altbt_showcase.sc");
            let src = fs::read_to_string(&demo_path).expect("read examples/altbt_showcase.sc");
            let prog = parse_source(&src).expect("parse altbt_showcase");
            let rep = stackc::verifier::verify_program_with_sae(&prog, demo_path.parent(), true);
            assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
            assert_eq!(rep.locks, 0);
            let (opt, _stats) = optimize_program(&prog);
            let res = run_program(&opt, &rep);
            assert!(res.ok, "vm run altbt_showcase failed: {:?}", res.error);
            assert_eq!(res.return_value.as_i64(), 0);
        })
        .expect("spawn altbt showcase thread")
        .join()
        .expect("join altbt showcase thread");

    let exe = sibling_bin_exe("sc_top_runs");
    assert!(exe.exists(), "sc_top_runs.exe must exist for test");
    let out = std::process::Command::new(&exe)
        .current_dir(ws_root())
        .args(["--batch", "A:bt(0..9);; A:tb(0..9);; A:bbt(0..9);; A:btb(0..10);; A:swar(17,29);; A:btb64(37);; S:altbt"])
        .output()
        .expect("run sc_top_runs.exe A:");
    assert!(out.status.success(), "sc_top_runs A: failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("0|A|bt|biject=OK|0:0;1:1;2:10;3:11;4:20;5:21;6:100;"), "missing A:bt: {}", stdout);
    assert!(stdout.contains("1|A|tb|biject=OK|0:0;1:1;2:2;3:10;4:11;5:12;6:100;"), "missing A:tb: {}", stdout);
    assert!(stdout.contains("2|A|bbt|biject=OK|0:;1:1;2:2;3:11;4:12;5:21;6:22;7:31;8:32;9:111"), "missing A:bbt: {}", stdout);
    assert!(stdout.contains("3|A|btb|biject=OK|0:;1:1;2:2;3:3;4:11;5:12;6:13;7:21;8:22;9:23;10:111"), "missing A:btb: {}", stdout);
    assert!(stdout.contains("4|A|swar|a=17|b=29|") && stdout.contains("sub_ok=OK"), "missing A:swar: {}", stdout);
    assert!(stdout.contains("5|A|btb64|leaves=37|pop=9|levels=1,1,1,3,3"), "missing A:btb64: {}", stdout);
    assert!(stdout.contains("6|S|altbt|"), "missing S:altbt: {}", stdout);
}

#[test]
fn test_sc_top_runs_580p_1080p_and_whisker_v3_physics() {
    let exe = sibling_bin_exe("sc_top_runs");
    assert!(exe.exists(), "sc_top_runs.exe must exist for test");
    let out = std::process::Command::new(&exe)
        .current_dir(ws_root())
        .args(["--batch", "T:580p;; T:1080p_fs;; E:1920/480"])
        .output()
        .expect("run sc_top_runs.exe 580p/1080p");
    assert!(
        out.status.success(),
        "sc_top_runs 580p/1080p failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("0|ok|1032x580@60fps|budget_ms=16.67|render=480x270_aa_denoise_up|fs=1920x1080|vsync=1"),
        "missing T:580p preset: {}",
        stdout
    );
    assert!(
        stdout.contains("1|ok|1920x1080@60fps|budget_ms=16.67|base=580p_480x270|gpu=denoise_fxaa_catrom_rcas|vsync=1"),
        "missing T:1080p_fs preset: {}",
        stdout
    );
    assert!(stdout.contains("2|ok|4"), "missing E:1920/480=4: {}", stdout);

    let mut demo_path = PathBuf::from(ws_root());
    demo_path.push("games/whisker_isle.sc");
    let src = fs::read_to_string(&demo_path).expect("read games/whisker_isle.sc");
    assert!(src.contains("PHYSICS_AUDIT zero_clip="), "missing PHYSICS_AUDIT");
    assert!(src.contains("resolve_cat_obstacles"), "missing resolve_cat_obstacles");
    assert!(src.contains("clamp_cam_no_clip"), "missing clamp_cam_no_clip");

    let prog = parse_source(&src).expect("parse whisker_isle.sc v3.0");
    let rep = stackc::verifier::verify_program_with_sae(&prog, demo_path.parent(), true);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    assert_eq!(rep.locks, 0);
    assert!((rep.warp_eff - 1.0).abs() < 1e-6);
    let (_opt, stats) = optimize_program(&prog);
    assert!(stats.fma_fused > 0);

    let mut rt_path = PathBuf::from(ws_root());
    rt_path.push("selfhost/game_runtime.rs");
    let rt_src = fs::read_to_string(&rt_path).expect("read selfhost/game_runtime.rs");
    assert!(rt_src.contains("denoiseEdge"), "missing denoiseEdge shader pass");
    assert!(rt_src.contains("fxaaDir"), "missing fxaaDir shader pass");
    assert!(rt_src.contains("upscaleCatRomRcas"), "missing upscaleCatRomRcas shader pass");
    assert!(rt_src.contains("VK_F11"), "missing VK_F11 fullscreen toggle");
}

#[test]
fn test_v5_stdlib_sdf_lighting_physics_science_appkit() {
    let src = r#"
@app(name: "V5StdlibTest", version: "1.0", kind: "math");
@sandbox(offline, strict_files);
@mem(4MB);
@cache(32KB);
@call(32KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

include "std/sdf" as sdf;
include "std/lighting" as lt;
include "std/physics" as ph;
include "std/science" as sc;
include "std/appkit" as ui;

@components {
  sdf: +[sd_capsule, smin_poly];
  lt: +[pbr_ggx_direct, pbr_ibl_env, tonemap_aces_bayer];
  ph: +[push_circle_2d, push_obb_2d, sphere_elastic_impulse, kepler_energy];
  sc: +[rk4_kepler_step, linreg_slope_intercept, blackbody_rgb];
  ui: +[cmap_viridis, cmap_turbo, fmt_fixed2];
}

fn main() -> i64 {
  f_dc = sdf.sd_capsule(in vec3(0.0, 0.0, 0.0), in vec3(-1.0, 0.0, 0.0), in vec3(1.0, 0.0, 0.0), in 0.25);
  f_sm = sdf.smin_poly(in f_dc, in 0.1, in 0.2);
  w_p = vec3(2.0, 0.0, 0.0);
  w_v = vec3(0.0, 1.0, 0.0);
  f_e0 = ph.kepler_energy(in w_p, in w_v, in 2.0);
  sc.rk4_kepler_step(in w_p, in w_v, in 2.0, in 0.02, out w_p, out w_v);
  f_e1 = ph.kepler_energy(in w_p, in w_v, in 2.0);
  f_px = 0.2; f_pz = 0.0;
  b_c = ph.push_circle_2d(inout f_px, inout f_pz, in 0.0, in 0.0, in 1.0);
  f_ox = 0.1; f_oz = 0.1;
  b_o = ph.push_obb_2d(inout f_ox, inout f_oz, in 0.0, in 0.0, in 1.0, in 0.0, in 1.0, in 1.0, in 0.25);
  w_j = ph.sphere_elastic_impulse(in vec3(-0.4, 0.0, 0.0), in vec3(2.0, 0.0, 0.0), in 1.0, in vec3(0.4, 0.0, 0.0), in vec3(-1.0, 0.0, 0.0), in 1.0, in 1.0, in 1.0);
  l_x[8] = [1.0, 2.0, 3.0, 4.0];
  l_y[8] = [3.0, 5.0, 7.0, 9.0];
  w_ols = sc.linreg_slope_intercept(in l_x, in l_y);
  w_bb = sc.blackbody_rgb(in 5800.0);
  w_lit = lt.pbr_ggx_direct(in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.6, 0.8), in vec3(0.3, 0.9, 0.3), in w_bb, in 0.3, in 0.5, in vec3(2.0, 2.0, 2.0))
        + lt.pbr_ibl_env(in vec3(0.0, 1.0, 0.0), in vec3(0.0, 1.0, 0.0), in w_bb, in 0.3, in 0.5, in vec3(0.2, 0.5, 0.9), in vec3(0.7, 0.8, 0.9), in vec3(0.1, 0.1, 0.1), in 1.0);
  c_o = lt.tonemap_aces_bayer(in w_lit, in 2, in 3);
  w_cm = ui.cmap_viridis(in 0.5) + ui.cmap_turbo(in 0.5);
  print(str(abs(f_e1 - f_e0) < 1e-8) + "|" + str(b_c && b_o && f_px >= 0.99) + "|" + ui.fmt_fixed2(in w_ols.x) + "|" + ui.fmt_fixed2(in w_j.x) + "|" + ui.fmt_fixed2(in f_sm + c_o.r + w_cm.x));
  return 0;
}
"#;
    let prog = parse_source(src).expect("parse v5 stdlib test");
    let root = PathBuf::from(ws_root());
    let rep = stackc::verifier::verify_program_with_sae(&prog, Some(root.as_path()), true);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, src));
    assert_eq!(rep.locks, 0);
    let (opt, _stats) = optimize_program(&prog);
    let res = run_program(&opt, &rep);
    assert!(res.ok, "vm run failed: {:?}", res.error);
    assert!(res.stdout.contains("true|true|2.00|-3.00|"), "unexpected stdout: {}", res.stdout);
}

#[test]
fn test_v5_multi_stmt_leaf_inlining_and_sc_top_runs_lx() {
    let inline_src = r#"
@mem(256KB); @cache(4KB); @call(8KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);
fn smin_box(in f_a, in f_b, in f_k) -> f64 {
  f_h = clamp(0.5 + 0.5 * (f_b - f_a) / max(f_k, 0.001), 0.0, 1.0);
  f_m = mix(f_b, f_a, f_h);
  return f_m - f_k * f_h * (1.0 - f_h);
}
fn main() -> i64 {
  f_r = smin_box(in 0.25, in 0.45, in 0.2);
  print(int(f_r * 1000.0));
  return 0;
}
"#;
    let prog = parse_source(inline_src).expect("parse multi-stmt leaf test");
    let rep = verify_program(&prog, None);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, inline_src));
    let (opt, stats) = optimize_program(&prog);
    assert!(stats.inlined_calls > 0, "expected multi-stmt leaf inlining > 0");
    let res = run_program(&opt, &rep);
    assert!(res.ok, "vm failed: {:?}", res.error);

    let mut w_path = PathBuf::from(ws_root());
    w_path.push("games/whisker_isle.sc");
    let w_src = fs::read_to_string(&w_path).expect("read games/whisker_isle.sc");
    let w_prog = parse_source(&w_src).expect("parse whisker_isle.sc v3.1");
    let w_rep = stackc::verifier::verify_program_with_sae(&w_prog, w_path.parent(), true);
    assert!(w_rep.ok, "{}", format_diagnostics(&w_rep, DiagFormat::Human, &w_src));
    assert_eq!(w_rep.locks, 0);
    assert!((w_rep.warp_eff - 1.0).abs() < 1e-6);
    let (_w_opt, w_stats) = optimize_program(&w_prog);
    assert!(w_stats.inlined_calls > 0, "expected Whisker Isle inlined_calls > 0");

    let exe = sibling_bin_exe("sc_top_runs");
    assert!(exe.exists(), "sc_top_runs.exe must exist");
    let out = std::process::Command::new(&exe)
        .current_dir(ws_root())
        .args(["--batch", "L:all;; L:physics;; L:lighting;; L:science;; X:games\\whisker_isle.sc;; T:sci_60fps;; T:app_hd;; S:game580p;; S:sci_sim"])
        .output()
        .expect("run sc_top_runs L:/X:");
    assert!(out.status.success(), "sc_top_runs L:/X: failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("0|L|all|modules=[") && stdout.contains("sdf:16") && stdout.contains("science:15"), "missing L:all: {}", stdout);
    assert!(stdout.contains("1|L|physics|mod=std/physics|count=13|apis=[substep_count"), "missing L:physics: {}", stdout);
    assert!(stdout.contains("2|L|lighting|mod=std/lighting|count=29|apis=[pbr_ggx_direct"), "missing L:lighting: {}", stdout);
    assert!(stdout.contains("3|L|science|mod=std/science|count=15|apis=[rk4_kepler_step"), "missing L:science: {}", stdout);
    assert!(stdout.contains("4|X|OK|file=whisker_isle.sc|") && stdout.contains("|warp=1.00|"), "missing X:whisker_isle: {}", stdout);
    assert!(stdout.contains("5|ok|1032x580@60fps|budget_ms=16.67|rk4_substeps=4|cmap=turbo|vsync=1"), "missing T:sci_60fps: {}", stdout);
    assert!(stdout.contains("6|ok|1280x720@60fps|budget_ms=16.67|hud=appkit|sqlite=1|vsync=1"), "missing T:app_hd: {}", stdout);
    assert!(stdout.contains("7|S|game580p|"), "missing S:game580p: {}", stdout);
    assert!(stdout.contains("8|S|sci_sim|"), "missing S:sci_sim: {}", stdout);
}

#[test]
fn test_orbital_pbr_lab_demo_verify_and_run() {
    let mut demo_path = PathBuf::from(ws_root());
    demo_path.push("examples/13_orbital_pbr_lab.sc");
    let src = fs::read_to_string(&demo_path).expect("read examples/13_orbital_pbr_lab.sc");
    let prog = parse_source(&src).expect("parse 13_orbital_pbr_lab.sc");
    let rep = stackc::verifier::verify_program_with_sae(&prog, demo_path.parent(), true);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    assert_eq!(rep.locks, 0);
    assert!((rep.warp_eff - 1.0).abs() < 1e-6);
    let (opt, stats) = optimize_program(&prog);
    assert!(stats.fma_fused > 0);
    let wgsl = emit_wgsl(&opt, &rep);
    assert!(wgsl.contains("@compute"), "expected @compute in Orbital PBR Lab WGSL");

    let mut sae_path = PathBuf::from(ws_root());
    sae_path.push("examples/orbital_pbr_lab.sae");
    assert!(sae_path.exists(), "examples/orbital_pbr_lab.sae must exist");
    let sae_runner = PathBuf::from(ws_root()).join("sae_runner.exe");
    if sae_runner.exists() {
        let v_out = std::process::Command::new(&sae_runner)
            .args(["--verify", sae_path.to_str().unwrap()])
            .output()
            .expect("verify orbital_pbr_lab.sae");
        assert!(v_out.status.success(), "sae_runner --verify failed: {}", String::from_utf8_lossy(&v_out.stderr));
    }
}

#[test]
fn test_nth_prime_rw210_demo_exact_and_proof_pdf() {
    let mut demo_path = PathBuf::from(ws_root());
    demo_path.push("examples/14_nth_prime_rw210.sc");
    let src = fs::read_to_string(&demo_path).expect("read examples/14_nth_prime_rw210.sc");
    let prog = parse_source(&src).expect("parse 14_nth_prime_rw210.sc");
    let rep = stackc::verifier::verify_program_with_sae(&prog, demo_path.parent(), true);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    assert_eq!(rep.locks, 0);
    assert!((rep.warp_eff - 1.0).abs() < 1e-6);

    let (opt, stats) = optimize_program(&prog);
    assert!(stats.inlined_calls > 0, "expected positive inlining stats in 14_nth_prime_rw210.sc");
    assert!(stats.fma_fused > 0, "expected FMA fusion in 14_nth_prime_rw210.sc");
    let wgsl = emit_wgsl(&opt, &rep);
    assert!(wgsl.contains("@compute"), "expected @compute in RW210-48 demo WGSL");

    let root = PathBuf::from(ws_root());
    let sae_path = root.join("examples/nth_prime_rw210.sae");
    let sai_path = root.join("examples/nth_prime_rw210.sai");
    let exe_path = root.join("nth_prime_rw210.exe");
    let pdf_path = root.join("RW210_Nth_Prime_Proof.pdf");
    assert!(sae_path.exists(), "examples/nth_prime_rw210.sae must exist");
    assert!(sai_path.exists(), "examples/nth_prime_rw210.sai must exist");
    assert!(exe_path.exists(), "nth_prime_rw210.exe clickable GUI app must exist");
    assert!(pdf_path.exists(), "RW210_Nth_Prime_Proof.pdf must exist");
    assert!(fs::metadata(&pdf_path).unwrap().len() > 20_000, "RW210_Nth_Prime_Proof.pdf too small");

    let sae_runner = root.join("sae_runner.exe");
    if sae_runner.exists() {
        for pkg in [&sae_path, &sai_path] {
            let v_out = std::process::Command::new(&sae_runner)
                .args(["--verify", pkg.to_str().unwrap()])
                .output()
                .expect("verify RW210-48 package");
            assert!(
                v_out.status.success(),
                "sae_runner --verify {} failed: {}",
                pkg.display(),
                String::from_utf8_lossy(&v_out.stderr)
            );
        }
        let s_out = std::process::Command::new(&sae_runner)
            .args([sae_path.to_str().unwrap(), "--", "--smoke-test"])
            .output()
            .expect("run RW210-48 smoke test");
        assert!(
            s_out.status.success(),
            "RW210-48 smoke test failed: {}",
            String::from_utf8_lossy(&s_out.stderr)
        );
        let stdout = String::from_utf8_lossy(&s_out.stdout);
        assert!(stdout.contains("p(1000000)=15485863"), "missing 1e6 milestone: {}", stdout);
        assert!(stdout.contains("p(10000000)=179424673"), "missing 1e7 milestone: {}", stdout);
        assert!(stdout.contains("p(100000000)=2038074743"), "missing 1e8 milestone: {}", stdout);
        assert!(stdout.contains("p(1000000000)=22801763489"), "missing 1e9 milestone: {}", stdout);
        assert!(stdout.contains("p(10000000000)=252097800623"), "missing 1e10 milestone: {}", stdout);
        assert!(stdout.contains("p_est(10000000000000000)=") && stdout.contains("mr64_prime=true") && stdout.contains("in_dusart=true"), "missing 1e16 MR64 milestone: {}", stdout);
        assert!(stdout.contains("NTH_PRIME_RW210 SMOKE TEST OK"), "missing smoke ok: {}", stdout);

        let w_out = std::process::Command::new(&sae_runner)
            .args([sae_path.to_str().unwrap(), "--", "--window-smoke"])
            .output()
            .expect("run RW210-48 window smoke test");
        assert!(
            w_out.status.success(),
            "RW210-48 window smoke failed: {}",
            String::from_utf8_lossy(&w_out.stderr)
        );
        let w_stdout = String::from_utf8_lossy(&w_out.stdout);
        assert!(w_stdout.contains("NTH_PRIME_RW210 WINDOW SMOKE OK"), "missing window smoke ok: {}", w_stdout);
    }
}

#[test]
fn test_sunset_interceptor_3d_drift_verify_and_smoke() {
    let root = PathBuf::from(ws_root());
    let game_path = root.join("games/sunset_interceptor.sc");
    if !game_path.is_file() {
        return;
    }
    let src = fs::read_to_string(&game_path).expect("read games/sunset_interceptor.sc");
    let prog = parse_source(&src).expect("parse games/sunset_interceptor.sc");
    let rep = stackc::verifier::verify_program_with_sae(&prog, game_path.parent(), true);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    assert_eq!(rep.locks, 0);
    assert!((rep.warp_eff - 1.0).abs() < 1e-6);

    let (opt, stats) = optimize_program(&prog);
    assert!(stats.fma_fused > 0, "expected FMA fusion in sunset_interceptor.sc");
    let wgsl = emit_wgsl(&opt, &rep);
    assert!(wgsl.contains("@compute"), "expected @compute in Sunset Interceptor WGSL");

    let exe_path = root.join("sunset_interceptor.exe");
    let sae_path = root.join("games/sunset_interceptor.sae");
    let sai_path = root.join("games/sunset_interceptor.sai");
    let bmp_sun = root.join("games/sunset_interceptor_sunset.bmp");
    let bmp_twi = root.join("games/sunset_interceptor_twilight.bmp");
    let bmp_ngt = root.join("games/sunset_interceptor_cybernight.bmp");
    for p in [&exe_path, &sae_path, &sai_path, &bmp_sun, &bmp_twi, &bmp_ngt] {
        assert!(p.exists(), "missing expected Sunset Interceptor artifact: {}", p.display());
    }

    let sae_runner = root.join("sae_runner.exe");
    if sae_runner.exists() {
        for pkg in [&sae_path, &sai_path] {
            let v_out = std::process::Command::new(&sae_runner)
                .args(["--verify", pkg.to_str().unwrap()])
                .output()
                .expect("verify Sunset Interceptor package");
            assert!(
                v_out.status.success(),
                "sae_runner --verify {} failed: {}",
                pkg.display(),
                String::from_utf8_lossy(&v_out.stderr)
            );
        }
        let s_out = std::process::Command::new(&sae_runner)
            .args([sae_path.to_str().unwrap(), "--", "--smoke-test"])
            .output()
            .expect("run Sunset Interceptor smoke test");
        assert!(
            s_out.status.success(),
            "Sunset Interceptor smoke test failed: {}",
            String::from_utf8_lossy(&s_out.stderr)
        );
        let stdout = String::from_utf8_lossy(&s_out.stdout);
        assert!(stdout.contains("SUNSET_INTERCEPTOR SMOKE TEST OK"), "missing smoke ok: {}", stdout);

        let w_out = std::process::Command::new(&sae_runner)
            .args([sae_path.to_str().unwrap(), "--", "--window-smoke"])
            .output()
            .expect("run Sunset Interceptor window smoke test");
        assert!(
            w_out.status.success(),
            "Sunset Interceptor window smoke failed: {}",
            String::from_utf8_lossy(&w_out.stderr)
        );
        let w_stdout = String::from_utf8_lossy(&w_out.stdout);
        assert!(w_stdout.contains("SUNSET_INTERCEPTOR WINDOW SMOKE OK"), "missing window smoke ok: {}", w_stdout);
    }
}

#[test]
fn test_simplex_sxp_klm_nd_triangle_verify_and_smoke() {
    let root = PathBuf::from(ws_root());
    let ex_path = root.join("examples/15_simplex_sxp_klm.sc");
    let src = fs::read_to_string(&ex_path).expect("read examples/15_simplex_sxp_klm.sc");
    let prog = parse_source(&src).expect("parse examples/15_simplex_sxp_klm.sc");
    let rep = stackc::verifier::verify_program_with_sae(&prog, ex_path.parent(), true);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    assert_eq!(rep.locks, 0);
    assert!((rep.warp_eff - 1.0).abs() < 1e-6);

    let (opt, stats) = optimize_program(&prog);
    assert!(stats.fma_fused > 0, "expected FMA fusion in 15_simplex_sxp_klm.sc");
    let wgsl = emit_wgsl(&opt, &rep);
    assert!(wgsl.contains("@compute"), "expected @compute in SXP-KLM WGSL");

    let exe_path = root.join("simplex_sxp_klm.exe");
    let sae_path = root.join("examples/simplex_sxp_klm.sae");
    let sai_path = root.join("examples/simplex_sxp_klm.sai");
    let bmp_path = root.join("examples/simplex_sxp_klm_preview.bmp");
    for p in [&exe_path, &sae_path, &sai_path, &bmp_path] {
        assert!(p.exists(), "missing expected SXP-KLM artifact: {}", p.display());
    }

    let sae_runner = root.join("sae_runner.exe");
    if sae_runner.exists() {
        for pkg in [&sae_path, &sai_path] {
            let v_out = std::process::Command::new(&sae_runner)
                .args(["--verify", pkg.to_str().unwrap()])
                .output()
                .expect("verify SXP-KLM package");
            assert!(
                v_out.status.success(),
                "sae_runner --verify {} failed: {}",
                pkg.display(),
                String::from_utf8_lossy(&v_out.stderr)
            );
        }
        let s_out = std::process::Command::new(&sae_runner)
            .args([sae_path.to_str().unwrap(), "--", "--smoke-test"])
            .output()
            .expect("run SXP-KLM smoke test");
        assert!(
            s_out.status.success(),
            "SXP-KLM smoke test failed: {}",
            String::from_utf8_lossy(&s_out.stderr)
        );
        let stdout = String::from_utf8_lossy(&s_out.stdout);
        assert!(stdout.contains("2ADIC_CHECKS") && stdout.contains("T100k_5=4167083347916875001 ok=true"), "missing 2ADIC check: {}", stdout);
        assert!(stdout.contains("KLM_BIGINT") && stdout.contains("T1000=413dig") && stdout.contains("ok=true"), "missing KLM BigInt check: {}", stdout);
        assert!(stdout.contains("max_inv_steps=1") && stdout.contains("tet15=(3, 4, 5)"), "missing inverse check: {}", stdout);
        assert!(stdout.contains("SIMPLEX_SXP_KLM SMOKE TEST OK"), "missing smoke ok: {}", stdout);

        let w_out = std::process::Command::new(&sae_runner)
            .args([sae_path.to_str().unwrap(), "--", "--window-smoke"])
            .output()
            .expect("run SXP-KLM window smoke test");
        assert!(
            w_out.status.success(),
            "SXP-KLM window smoke failed: {}",
            String::from_utf8_lossy(&w_out.stderr)
        );
        let w_stdout = String::from_utf8_lossy(&w_out.stdout);
        assert!(w_stdout.contains("SIMPLEX_SXP_KLM WINDOW SMOKE OK val=41917125250"), "missing window smoke ok: {}", w_stdout);
    }
}

#[test]
fn test_factorial_bpk_exact_and_proof_pdf() {
    let root = PathBuf::from(ws_root());
    let sc_path = root.join("examples/16_factorial_bpk.sc");
    let exe_path = root.join("factorial_bpk.exe");
    let sae_path = root.join("examples/factorial_bpk.sae");
    let sai_path = root.join("examples/factorial_bpk.sai");
    let bmp_path = root.join("examples/factorial_bpk_preview.bmp");
    let pdf_path = root.join("FACT_BPK_Factorial_Proof.pdf");

    let src = fs::read_to_string(&sc_path).expect("read examples/16_factorial_bpk.sc");
    let prog = parse_source(&src).expect("parse examples/16_factorial_bpk.sc");
    let rep = stackc::verifier::verify_program_with_sae(&prog, sc_path.parent(), true);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    assert_eq!(rep.locks, 0);
    assert!((rep.warp_eff - 1.0).abs() < 1e-6);

    let (opt, stats) = optimize_program(&prog);
    assert!(stats.fma_fused > 0, "expected FMA fusion in 16_factorial_bpk.sc");
    let wgsl = emit_wgsl(&opt, &rep);
    assert!(wgsl.contains("@compute"), "expected @compute in FACT-BPK WGSL");

    for p in [&exe_path, &sae_path, &sai_path, &bmp_path, &pdf_path] {
        assert!(p.exists(), "missing expected FACT-BPK artifact: {}", p.display());
    }
    let pdf_len = fs::metadata(&pdf_path).unwrap().len();
    assert!(pdf_len > 20_000, "unexpectedly small proof PDF: {} bytes", pdf_len);

    let sae_runner = root.join("sae_runner.exe");
    assert!(sae_runner.exists(), "missing sae_runner.exe");

    for pkg in [&sae_path, &sai_path] {
        let v_out = std::process::Command::new(&sae_runner)
            .args(["--verify", pkg.to_str().unwrap()])
            .output()
            .expect("verify factorial_bpk package");
        assert!(
            v_out.status.success(),
            "verify failed for {}: {}",
            pkg.display(),
            String::from_utf8_lossy(&v_out.stderr)
        );
    }

    let s_out = std::process::Command::new(&sae_runner)
        .args([sae_path.to_str().unwrap(), "--", "--smoke-test"])
        .output()
        .expect("run FACT-BPK smoke test");
    assert!(
        s_out.status.success(),
        "FACT-BPK smoke test failed: {}",
        String::from_utf8_lossy(&s_out.stderr)
    );
    let s_stdout = String::from_utf8_lossy(&s_out.stdout);
    assert!(
        s_stdout.contains("MILESTONES 20!=true 100!=true 1000!=true 5000!=true 10000!=true 20000!=true"),
        "missing milestones: {}",
        s_stdout
    );
    assert!(
        s_stdout.contains("FACTORIAL_BPK SMOKE TEST OK"),
        "missing smoke ok: {}",
        s_stdout
    );

    let w_out = std::process::Command::new(&sae_runner)
        .args([sae_path.to_str().unwrap(), "--", "--window-smoke"])
        .output()
        .expect("run FACT-BPK window smoke test");
    assert!(
        w_out.status.success(),
        "FACT-BPK window smoke failed: {}",
        String::from_utf8_lossy(&w_out.stderr)
    );
    let w_stdout = String::from_utf8_lossy(&w_out.stdout);
    assert!(
        w_stdout.contains("FACTORIAL_BPK WINDOW SMOKE OK digits=35660"),
        "missing window smoke ok: {}",
        w_stdout
    );
}

#[test]
fn test_factor_fme_2000_digits_and_proof_pdf() {
    let root = PathBuf::from(ws_root());
    let sc_path = root.join("examples/17_factor_fme.sc");
    let exe_path = root.join("factor_fme.exe");
    let sae_path = root.join("examples/factor_fme.sae");
    let sai_path = root.join("examples/factor_fme.sai");
    let bmp_path = root.join("examples/factor_fme_preview.bmp");
    let pdf_path = root.join("FACT_FME_Factorization_Proof.pdf");

    let src = fs::read_to_string(&sc_path).expect("read examples/17_factor_fme.sc");
    let prog = parse_source(&src).expect("parse examples/17_factor_fme.sc");
    let rep = stackc::verifier::verify_program_with_sae(&prog, sc_path.parent(), true);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    assert_eq!(rep.locks, 0);
    assert!((rep.warp_eff - 1.0).abs() < 1e-6);

    let (opt, stats) = optimize_program(&prog);
    assert!(stats.fma_fused > 0, "expected FMA fusion in 17_factor_fme.sc");
    let wgsl = emit_wgsl(&opt, &rep);
    assert!(wgsl.contains("@compute"), "expected @compute in FACT-FME WGSL");

    for p in [&exe_path, &sae_path, &sai_path, &bmp_path, &pdf_path] {
        assert!(p.exists(), "missing expected FACT-FME artifact: {}", p.display());
    }
    let pdf_len = fs::metadata(&pdf_path).unwrap().len();
    assert!(pdf_len > 20_000, "unexpectedly small proof PDF: {} bytes", pdf_len);

    let sae_runner = root.join("sae_runner.exe");
    assert!(sae_runner.exists(), "missing sae_runner.exe");

    for pkg in [&sae_path, &sai_path] {
        let v_out = std::process::Command::new(&sae_runner)
            .args(["--verify", pkg.to_str().unwrap()])
            .output()
            .expect("verify factor_fme package");
        assert!(
            v_out.status.success(),
            "verify failed for {}: {}",
            pkg.display(),
            String::from_utf8_lossy(&v_out.stderr)
        );
    }

    let s_out = std::process::Command::new(&sae_runner)
        .args([sae_path.to_str().unwrap(), "--", "--smoke-test"])
        .output()
        .expect("run FACT-FME smoke test");
    assert!(
        s_out.status.success(),
        "FACT-FME smoke test failed (status={:?}):\nSTDOUT:\n{}\nSTDERR:\n{}",
        s_out.status.code(),
        String::from_utf8_lossy(&s_out.stdout),
        String::from_utf8_lossy(&s_out.stderr)
    );
    let s_stdout = String::from_utf8_lossy(&s_out.stdout);
    for needle in [
        "DIV_UNIT_OK=true",
        "COPY_DOC_OK=true",
        "45d_bal=true",
        "199d_ratio3=true",
        "18d=true",
        "24d=true",
        "39d_F7=true",
        "80d=true",
        "100d=true",
        "200d=true",
        "500d=true",
        "2000d=true",
        "PRODUCT_VERIFIED=true",
        "FACTOR_FME SMOKE TEST OK",
    ] {
        assert!(s_stdout.contains(needle), "missing {} in:\n{}", needle, s_stdout);
    }

    let w_out = std::process::Command::new(&sae_runner)
        .args([sae_path.to_str().unwrap(), "--", "--window-smoke"])
        .output()
        .expect("run FACT-FME window smoke test");
    assert!(
        w_out.status.success(),
        "FACT-FME window smoke failed (status={:?}):\nSTDOUT:\n{}\nSTDERR:\n{}",
        w_out.status.code(),
        String::from_utf8_lossy(&w_out.stdout),
        String::from_utf8_lossy(&w_out.stderr)
    );
    let w_stdout = String::from_utf8_lossy(&w_out.stdout);
    assert!(
        w_stdout.contains("FACTOR_FME WINDOW SMOKE OK digits=2000 nfac=8"),
        "missing window smoke ok: {}",
        w_stdout
    );
}

#[test]
fn test_graph_d2c_defective_2color_deductions_and_optimizer() {
    use stackc::graph_opt::analyze_program_graphs;
    use stackc::sae::graph_d2c_rt::{sc_graph_assess, sc_graph_get, sc_graph_solve};

    // 1. K4 defective (1,1) 2-coloring, quotient coarsening, lock-free waves
    let gk4 = sc_graph_solve("preset=k4");
    assert_eq!(sc_graph_get(&gk4, "ok"), "true", "{}", gk4);
    assert_eq!(sc_graph_get(&gk4, "mono_edges"), "2");
    assert_eq!(sc_graph_get(&gk4, "max_mono_deg"), "1");
    assert_eq!(sc_graph_get(&gk4, "bipartite_ok"), "true");
    assert_eq!(sc_graph_get(&gk4, "quotient_nodes"), "2");
    assert_eq!(sc_graph_get(&gk4, "wave_conflicts"), "0");

    // 2. Cascading single-color deductions across bridged K4s
    let gkb = sc_graph_solve("preset=k4_bridge");
    assert_eq!(sc_graph_get(&gkb, "ok"), "true", "{}", gkb);
    assert_eq!(sc_graph_get(&gkb, "backtracks"), "0");
    assert!(sc_graph_get(&gkb, "deductions").parse::<usize>().unwrap_or(0) >= 3);

    // 3. Asymmetric (1,0) + explicit rigid 0-repeat deductions
    let gasym = sc_graph_solve("n=5; d0=1; d1=0; edges=0-1,1-2,2-0,2-3,3-4,4-0");
    assert_eq!(sc_graph_get(&gasym, "ok"), "true", "{}", gasym);
    assert_eq!(sc_graph_get(&gasym, "mono_c1"), "0");

    let grig = sc_graph_solve("n=6; d0=1; d1=1; rigid=2,3; pin=0:0,1:0; edges=0-1,0-2,1-2,2-3,3-4,4-5,5-3");
    assert_eq!(sc_graph_get(&grig, "ok"), "true", "{}", grig);
    assert!(sc_graph_get(&grig, "deductions").parse::<usize>().unwrap_or(0) >= 2);

    // 4. Petersen (Lovasz linear) & K5 UNSAT pigeonhole certificate
    let gpet = sc_graph_assess("preset=petersen");
    assert_eq!(sc_graph_get(&gpet, "ok"), "true");
    assert_eq!(sc_graph_get(&gpet, "method"), "lovasz_linear");
    assert_eq!(sc_graph_get(&gpet, "wave_conflicts"), "0");

    let gk5 = sc_graph_solve("preset=k5");
    assert_eq!(sc_graph_get(&gk5, "ok"), "false");
    assert_eq!(sc_graph_get(&gk5, "conflict_core"), "k5_pigeonhole");

    // 5. Optimizer DSE + algebraic/bitwise identities + AST graph assessment
    let root = PathBuf::from(ws_root());
    let sc_path = root.join("examples/18_graph_d2c_opt.sc");
    let src = fs::read_to_string(&sc_path).expect("read 18_graph_d2c_opt.sc");
    let prog = parse_source(&src).expect("parse 18_graph_d2c_opt.sc");
    let rep = verify_program(&prog, sc_path.parent());
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, &src));
    assert_eq!(rep.locks, 0);

    let (opt, stats) = optimize_program(&prog);
    assert!(stats.dse_eliminated >= 1, "expected DSE in 18_graph_d2c_opt.sc: {:?}", stats);
    assert!(stats.folded_exprs >= 5, "expected algebraic/bitwise folds: {:?}", stats);
    let gr = analyze_program_graphs(&opt);
    assert!(gr.funcs >= 1 && gr.total_var_nodes >= 10 && gr.total_deductions >= 1);

    let vm_res = run_program(&opt, &rep);
    assert!(vm_res.ok, "18_graph_d2c_opt VM failed: {:?}", vm_res.error);
    assert!(vm_res.stdout.contains("GRAPH_D2C_OPT OK"), "{}", vm_res.stdout);

    // 6. Compiler Rust codegen & sc_top_runs G: CLI
    let rust_code = emit_rust(&opt, &rep);
    assert!(rust_code.contains("sc_graph_solve") && rust_code.contains("sc_graph_get"));

    let st_bin = sibling_bin_exe("sc_top_runs");
    assert!(st_bin.exists(), "missing sc_top_runs.exe");
    let st_smoke = std::process::Command::new(&st_bin)
        .arg("--smoke-test")
        .output()
        .expect("run sc_top_runs --smoke-test");
    assert!(st_smoke.status.success(), "{}", String::from_utf8_lossy(&st_smoke.stderr));
    assert!(String::from_utf8_lossy(&st_smoke.stdout).contains("SC TOP RUNS SMOKE TEST OK"));
}

#[test]
fn test_v58_whole_stack_hd_sci_app_and_sqlite_upgrades() {
    use stackc::sae::{sc_sql_exec as sql_exec, sc_sql_query as sql_query};
    use stackc::verifier::verify_program_with_sae;

    // 1. Offline SQLite AND / OR / LIKE + COUNT/SUM/AVG/MIN/MAX aggregates
    let db_path = std::env::temp_dir().join(format!("stackc_v58_sql_{}.sqlite", std::process::id()));
    let db_s = db_path.to_string_lossy().to_string();
    let _ = fs::remove_file(&db_path);
    assert!(sql_exec(&db_s, "CREATE TABLE ledger (id INTEGER, kind TEXT, label TEXT, val INTEGER)") >= 1);
    assert_eq!(sql_exec(&db_s, "INSERT INTO ledger (id, kind, label, val) VALUES (1, 'sci', 'rk4_pendulum', 120)"), 1);
    assert_eq!(sql_exec(&db_s, "INSERT INTO ledger (id, kind, label, val) VALUES (2, 'game', 'hd_bloom_720p', 280)"), 1);
    assert_eq!(sql_exec(&db_s, "INSERT INTO ledger (id, kind, label, val) VALUES (3, 'sci', 'rk4_kepler', 200)"), 1);
    assert_eq!(sql_exec(&db_s, "INSERT INTO ledger (id, kind, label, val) VALUES (4, 'app', 'sql_like_ui', 80)"), 1);

    let q_bool = sql_query(&db_s, "SELECT id, label FROM ledger WHERE kind = 'sci' AND label LIKE 'rk4_%' OR id = 4 ORDER BY id ASC");
    assert!(q_bool.contains("\"id\":\"1\"") && q_bool.contains("\"id\":\"3\"") && q_bool.contains("\"id\":\"4\"") && !q_bool.contains("\"id\":\"2\""), "{}", q_bool);
    let q_agg = sql_query(&db_s, "SELECT COUNT(*), SUM(val), MIN(val), MAX(val), AVG(val) FROM ledger WHERE kind = 'sci'");
    assert!(q_agg.contains("\"COUNT(*)\":\"2\"") && q_agg.contains("\"SUM(val)\":\"320\"") && q_agg.contains("\"MIN(val)\":\"120\"") && q_agg.contains("\"MAX(val)\":\"200\""), "{}", q_agg);
    let _ = fs::remove_file(&db_path);

    // 2. VM Math Parity + Optimizer (pow(-0.5) -> rsqrt, mix(0/1), fma-sub)
    let parity_src = r#"
@mem(256KB); @cache(4KB); @call(4KB);
fn math_check(in f_a, in f_b, in f_c) -> f64 {
    f_r = pow(f_a, -0.5);
    f_m = mix(f_r, f_b, 0.0);
    f_fma = (f_a * f_b) - f_c;
    w_q = sqrt(vec4(4.0, 9.0, 16.0, 25.0));
    f_d4 = distance(vec4(1.0, 2.0, 3.0, 4.0), vec4(1.0, 2.0, 3.0, 8.0));
    f_sa = asin(2.5) + acos(-2.5) + log(0.0) + modf(5.0, 0.0);
    return f_m + f_fma + w_q.w + f_d4 + select(f_sa > -1000.0, 1.0, 0.0);
}
fn main() -> i64 {
    f_v = math_check(in 4.0, in 3.0, in 2.0);
    print(f_v);
    return 0;
}
"#;
    let p_prog = parse_source(parity_src).expect("parse parity_src");
    let p_rep = verify_program(&p_prog, None);
    assert!(p_rep.ok, "{}", format_diagnostics(&p_rep, DiagFormat::Human, parity_src));
    let (p_opt, p_stats) = optimize_program(&p_prog);
    assert!(p_stats.strength_reduced >= 1 && p_stats.folded_exprs >= 1 && p_stats.fma_fused >= 1, "{:?}", p_stats);
    let p_vm = run_program(&p_opt, &p_rep);
    assert!(p_vm.ok, "{:?}", p_vm.error);
    let out_f: f64 = p_vm.stdout.trim().parse().expect("float output");
    // rsqrt(4.0)=0.5 + (4*3-2)=10 + sqrt(25)=5 + d4=4 + 1 = 20.5
    assert!((out_f - 20.5).abs() < 1e-6, "got {}", out_f);

    // 3. Interactive Science Workbench & Practical SQLite Ledger examples + codegen + zero diags
    let root = PathBuf::from(ws_root());
    for (rel, marker) in [
        ("examples/19_sci_math_workbench.sc", "SCI_MATH_WORKBENCH OK"),
        ("examples/20_practical_task_ledger.sc", "PRACTICAL_TASK_LEDGER OK"),
    ] {
        let fp = root.join(rel);
        let src = fs::read_to_string(&fp).expect("read example");
        let prog = parse_source(&src).expect("parse example");
        let rep = verify_program_with_sae(&prog, fp.parent(), true);
        assert!(rep.ok && rep.diagnostics.is_empty(), "{}: {}", rel, format_diagnostics(&rep, DiagFormat::Human, &src));
        assert_eq!(rep.locks, 0);
        let (opt, _) = optimize_program(&prog);
        let res = run_program(&opt, &rep);
        assert!(res.ok, "{} VM error: {:?}", rel, res.error);
        assert!(res.stdout.contains(marker), "{} stdout: {}", rel, res.stdout);
        let rs = emit_rust(&opt, &rep);
        assert!(rs.contains("game_mouse_x") && rs.contains("SetProcessDPIAware"), "{}", rel);
    }

    // 4. sc_top_runs Q:all zero-warning / zero-error quality gate
    let st_bin = sibling_bin_exe("sc_top_runs");
    let q_out = std::process::Command::new(&st_bin)
        .current_dir(&root)
        .args(["--batch", "Q:all;; T:hd_game;; S:hd_game;; S:sci_window;; S:practical_app"])
        .output()
        .expect("run sc_top_runs Q:all");
    let q_stdout = String::from_utf8_lossy(&q_out.stdout);
    assert!(q_out.status.success(), "stderr={}\nstdout={}", String::from_utf8_lossy(&q_out.stderr), q_stdout);
    assert!(q_stdout.contains("|Q|OK|scope=all|") && q_stdout.contains("|warn_files=[]|err_files=[]"), "{}", q_stdout);
    assert!(q_stdout.contains("|S|hd_game|") && q_stdout.contains("|S|sci_window|") && q_stdout.contains("|S|practical_app|"), "{}", q_stdout);
}

#[test]
fn test_v59_hyperbolic_focal_dimensionality_and_icache_opt() {
    // a. Native scalar + vec3 hyperbolic builtins, Minkowski invariant fold, & parity folding
    let hyp_src = r#"
@app(name: "HypTest", version: "1.0", kind: "math");
@sandbox(offline, strict_files);
@mem(4MB);
@cache(32KB);
@call(32KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

fn leaf_a(in f_x) -> f64 {
    return sinh(f_x) + tanh(f_x);
}

fn leaf_b(in f_x) -> f64 {
    return cosh(f_x) + atanh(clamp(tanh(f_x), -0.99, 0.99));
}

fn hyp_bridge(in f_x) -> f64 {
    f_inv = cosh(f_x) * cosh(f_x) - sinh(f_x) * sinh(f_x);
    f_even = cosh(-f_x) - cosh(f_x);
    f_odd = sinh(-f_x) + sinh(f_x);
    f_a = asinh(sinh(f_x)) + acosh(cosh(f_x)) + asinh(sinh(0.0));
    w_v = vec3(0.4, -0.3, 0.2);
    w_s = sinh(w_v);
    w_c = cosh(w_v);
    f_v_inv = w_c.x * w_c.x - w_s.x * w_s.x;
    return f_inv + f_even + f_odd + f_a + f_v_inv + leaf_a(in f_x) * 0.0 + leaf_b(in f_x) * 0.0;
}

fn main() -> i64 {
    f_r = hyp_bridge(in 0.75);
    print(f_r);
    return 0;
}
"#;
    let prog = parse_source(hyp_src).expect("parse hyp_src");
    let rep = verify_program(&prog, None);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, hyp_src));
    let (opt, stats) = optimize_program(&prog);
    // f_inv folds to 1.0, parity folds cosh(-x)->cosh(x), sinh(-x)->-sinh(x), and f_even/f_odd -> 0.0
    assert!(stats.folded_exprs >= 2, "expected hyperbolic folds: {:?}", stats);
    let vm_res = run_program(&opt, &rep);
    assert!(vm_res.ok, "{:?}", vm_res.error);
    let val: f64 = vm_res.stdout.trim().parse().expect("float output");
    // Expected: f_inv(1.0) + f_even(0.0) + f_odd(0.0) + f_a(1.5) + f_v_inv(1.0) = 3.5
    assert!((val - 3.5).abs() < 1e-6, "got {} stdout={}", val, vm_res.stdout);

    let rs_code = emit_rust(&prog, &rep);
    assert!(rs_code.contains(".sc_sinh()") && rs_code.contains(".sc_cosh()") && rs_code.contains(".sc_asinh()"));
    let rs_opt = emit_rust(&opt, &rep);
    assert!(rs_opt.contains("fn main()"));

    // b. sc_hyp_eval + sc_hyp_get across all 5 modes
    let p_conic = stackc::sae::sc_hyp_eval("conic(1.0,1.0,0.0)");
    assert_eq!(stackc::sae::sc_hyp_get(&p_conic, "regime"), "parabolic_transition");
    assert_eq!(stackc::sae::sc_hyp_get(&p_conic, "ok"), "true");

    let p_bridge = stackc::sae::sc_hyp_eval("bridge(4,-1.0,1.0,1.2,-0.6,0.4,0.8)");
    assert_eq!(stackc::sae::sc_hyp_get(&p_bridge, "lorentz_err"), "0.00e0");
    assert_eq!(stackc::sae::sc_hyp_get(&p_bridge, "roundtrip_err"), "0.00e0");
    let cap_gain: f64 = stackc::sae::sc_hyp_get(&p_bridge, "cap_gain").parse().expect("cap_gain");
    assert!(cap_gain > 2.0, "expected cap_gain > 2, got {}", cap_gain);

    let p_mobius = stackc::sae::sc_hyp_eval("mobius(0.5,0.3,0.1,-0.2,0.4)");
    assert_eq!(stackc::sae::sc_hyp_get(&p_mobius, "ok"), "true");

    let p_confocal = stackc::sae::sc_hyp_eval("confocal(1.0,1.5,0.8)");
    assert_eq!(stackc::sae::sc_hyp_get(&p_confocal, "roundtrip_err"), "0.00e0");
    assert_eq!(stackc::sae::sc_hyp_get(&p_confocal, "regime"), "confocal_orthogonal");

    let p_embed = stackc::sae::sc_hyp_eval("embed(3,6,3)");
    let embed_gain: f64 = stackc::sae::sc_hyp_get(&p_embed, "cap_gain").parse().expect("embed cap_gain");
    assert!(embed_gain > 1.0, "expected embed cap_gain > 1, got {}", embed_gain);

    // c. Hyperbolic-focal I-cache call-graph layout analysis + codegen order
    let hr_pre = stackc::graph_opt::analyze_program_hyperbolic_focal(&prog);
    let order_pre = stackc::graph_opt::hyperbolic_focal_fn_order(&prog);
    assert_eq!(hr_pre.funcs, 4);
    assert_eq!(order_pre.len(), hr_pre.funcs);
    assert!(hr_pre.jump_after <= hr_pre.jump_before, "{:?}", hr_pre);
    assert!(hr_pre.euclid_crowd_gain >= 1.0, "{:?}", hr_pre);
    assert!(!hr_pre.focal_hub.is_empty(), "{:?}", hr_pre);
    let hr = stackc::graph_opt::analyze_program_hyperbolic_focal(&opt);
    let order = stackc::graph_opt::hyperbolic_focal_fn_order(&opt);
    assert_eq!(hr.funcs, opt.functions.len());
    assert!(hr.funcs >= 1 && hr.funcs <= hr_pre.funcs, "{:?}", hr);
    assert_eq!(order.len(), hr.funcs);
    assert!(hr.jump_after <= hr.jump_before, "{:?}", hr);
    assert!(hr.euclid_crowd_gain >= 1.0, "{:?}", hr);
    assert!(!hr.focal_hub.is_empty(), "{:?}", hr);
    // Verify emitted Rust function order matches hyperbolic_focal_fn_order
    let mut prev_pos = 0usize;
    for &idx in &order_pre {
        let name = &prog.functions[idx].name;
        let rust_name = if name == "main" { "sc_main" } else { name.as_str() };
        let marker = format!("fn {}(", rust_name);
        let pos = rs_code.find(&marker).unwrap_or_else(|| panic!("missing {} in rs", marker));
        assert!(pos >= prev_pos, "out-of-order fn {} at {} < {}", rust_name, pos, prev_pos);
        prev_pos = pos;
    }

    // d. examples/21_hyperbolic_focal_lab.sc verify + optimize + VM + Rust codegen
    let root = PathBuf::from(ws_root());
    let lab_path = root.join("examples/21_hyperbolic_focal_lab.sc");
    let lab_src = fs::read_to_string(&lab_path).expect("read 21_hyperbolic_focal_lab.sc");
    let lab_prog = parse_source(&lab_src).expect("parse 21_hyperbolic_focal_lab.sc");
    let lab_rep = stackc::verifier::verify_program_with_sae(&lab_prog, lab_path.parent(), true);
    assert!(lab_rep.ok && lab_rep.diagnostics.is_empty(), "{}", format_diagnostics(&lab_rep, DiagFormat::Human, &lab_src));
    assert_eq!(lab_rep.locks, 0);
    let (lab_opt, _) = optimize_program(&lab_prog);
    let lab_hr = stackc::graph_opt::analyze_program_hyperbolic_focal(&lab_opt);
    let lab_order = stackc::graph_opt::hyperbolic_focal_fn_order(&lab_opt);
    assert_eq!(lab_hr.funcs, 4);
    assert_eq!(lab_hr.focal_hub, "main");
    assert!(lab_hr.euclid_crowd_gain > 2.0, "{:?}", lab_hr);
    let lab_vm = run_program(&lab_opt, &lab_rep);
    assert!(lab_vm.ok, "21_hyperbolic_focal_lab VM error: {:?}", lab_vm.error);
    assert!(lab_vm.stdout.contains("HYPERBOLIC_FOCAL_LAB OK"), "stdout={}", lab_vm.stdout);
    let lab_rs = emit_rust(&lab_opt, &lab_rep);
    assert!(lab_rs.contains("sc_hyp_eval") && (lab_rs.contains("sc_sinh") || lab_rs.contains("sc_asinh")));
    let mut lab_prev_pos = 0usize;
    for &idx in &lab_order {
        let name = &lab_opt.functions[idx].name;
        let rust_name = if name == "main" { "sc_main" } else { name.as_str() };
        let marker = format!("fn {}(", rust_name);
        let pos = lab_rs.find(&marker).unwrap_or_else(|| panic!("missing {} in lab_rs", marker));
        assert!(pos >= lab_prev_pos, "lab out-of-order fn {} at {} < {}", rust_name, pos, lab_prev_pos);
        lab_prev_pos = pos;
    }

    // e. sc_top_runs batch gate for L:hyperbolic, T:hyp_focal, S:hyp_focal, Y:*
    let st_bin = sibling_bin_exe("sc_top_runs");
    let y_out = std::process::Command::new(&st_bin)
        .current_dir(&root)
        .args([
            "--batch",
            "L:hyperbolic;; T:hyp_focal;; S:hyp_focal;; Y:conic(1.0,1.0,0.0);; Y:bridge(4,-1.0,1.0,1.2,-0.6,0.4,0.8);; Y:file(examples/21_hyperbolic_focal_lab.sc)",
        ])
        .output()
        .expect("run sc_top_runs Y: batch");
    let y_stdout = String::from_utf8_lossy(&y_out.stdout);
    assert!(y_out.status.success(), "stderr={}\nstdout={}", String::from_utf8_lossy(&y_out.stderr), y_stdout);
    assert!(y_stdout.contains("|L|hyperbolic|mod=std/hyperbolic|count=14|"), "{}", y_stdout);
    assert!(y_stdout.contains("|S|hyp_focal|"), "{}", y_stdout);
    assert!(y_stdout.contains("regime=parabolic_transition"), "{}", y_stdout);
    assert!(y_stdout.contains("|Y|OK|file=21_hyperbolic_focal_lab.sc|"), "{}", y_stdout);
}

#[test]
fn test_v60_whole_codebase_optimizer_sifting_and_runtime() {
    // a. Optimizer v6.0: pow3/4 strength reduction, min/max/sub identity, const prop + math folding,
    //    pure-math DSE, branchless if/return leaf inlining -> select, multi-OR if-else -> switch,
    //    dead loop DCE, and block-scope var_types isolation in Rust codegen.
    let v60_src = r#"
@app(name: "OptV60", version: "1.0", kind: "math");
@sandbox(offline, strict_files);
@mem(4MB);
@cache(32KB);
@call(32KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

fn c_max(in i_a, in i_b) -> i64 {
    if i_a > i_b { return i_a; }
    return i_b;
}

fn opt_demo(in f_x, in i_k) -> f64 {
    f_p3 = pow(f_x, 3.0);
    f_p4 = pow(f_x, 4.0);
    f_mm = min(f_x, f_x) + max(f_x, f_x) + (f_x - f_x);

    f_k0 = 0.0;
    f_k9 = 9.0;
    f_c = sin(f_k0) + sqrt(f_k9) + clamp(f_k9, 1.0, 4.0);

    f_dse = cos(f_x) + 10.0;
    f_dse = 5.0;

    i_a1 = i_k + 6;
    i_b1 = i_k + 14;
    i_mx = c_max(in i_a1, in i_b1);

    i_sw = 0;
    if i_k == 1 || i_k == 2 {
        i_sw = 10;
    } else if i_k == 3 {
        i_sw = 20;
    } else if i_k == 4 || i_k == 5 {
        i_sw = 30;
    } else {
        i_sw = 40;
    }

    i_dead = 0;
    while @bound(10) false {
        i_dead = 999;
    }
    for i_z in 5..2 {
        i_dead = 888;
    }

    for i_lp in 0..2 {
        f_scoped = f_x + 1.0;
    }
    f_scoped = f_x + 2.0;

    return f_p3 + f_p4 + f_mm + f_c + f_dse + float(i_mx + i_sw + i_dead) + f_scoped;
}

fn main() -> i64 {
    print(opt_demo(in 2.0, in 5));
    return 0;
}
"#;
    let prog = parse_source(v60_src).expect("parse v60_src");
    let rep = verify_program(&prog, None);
    assert!(rep.ok, "{}", format_diagnostics(&rep, DiagFormat::Human, v60_src));
    let (opt, stats) = optimize_program(&prog);
    assert!(stats.strength_reduced >= 2, "expected pow 3/4 strength reduction: {:?}", stats);
    assert!(stats.folded_exprs >= 6, "expected const prop + std math + identity folds: {:?}", stats);
    assert!(stats.dse_eliminated >= 1, "expected pure-math DSE: {:?}", stats);
    assert!(stats.inlined_calls >= 1, "expected branchless c_max leaf inline: {:?}", stats);
    assert!(stats.switches_optimized >= 1, "expected multi-OR if->switch: {:?}", stats);
    assert!(stats.dce_stmts >= 2, "expected dead while/for loop DCE: {:?}", stats);

    let vm_res = run_program(&opt, &rep);
    assert!(vm_res.ok, "{:?}", vm_res.error);
    let val: f64 = vm_res.stdout.trim().parse().expect("float output");
    assert!((val - 93.0).abs() < 1e-6, "got {} stdout={}", val, vm_res.stdout);

    let rs_code = emit_rust(&opt, &rep);
    assert!(rs_code.contains("sc_select("), "expected branchless select inline in Rust");
    assert!(rs_code.contains("1 | 2 =>") && rs_code.contains("4 | 5 =>"), "expected multi-pattern match in Rust");
    assert!(!rs_code.contains("999_i64") && !rs_code.contains("888_i64"), "dead loops should be eliminated");
    // Block-scoped f_scoped inside `for i_lp` must not prevent outer `let mut f_scoped = ...`
    assert!(rs_code.matches("let mut f_scoped").count() >= 1 && rs_code.contains("f_scoped = (f_x + 2.0);"), "expected valid f_scoped binding and outer assign:\n{}", rs_code);

    // b. Hyperbolic-focal sifting layout I-cache gains on stackc_self.sc and 17_factor_fme.sc
    let root = PathBuf::from(ws_root());
    for (rel, min_gain) in [
        ("selfhost/stackc_self.sc", 50.0),
        ("examples/17_factor_fme.sc", 45.0),
    ] {
        let fp = root.join(rel);
        let s = fs::read_to_string(&fp).expect("read sifting target");
        let p = parse_source(&s).expect("parse sifting target");
        let (o, _) = optimize_program(&p);
        let hr = stackc::graph_opt::analyze_program_hyperbolic_focal(&o);
        assert!(hr.jump_after <= hr.jump_before, "{}: {:?}", rel, hr);
        assert!(hr.icache_gain_pct > min_gain, "{} expected >{}%, got {:?}", rel, min_gain, hr);
    }

    // c. sc_top_runs O:all optimization audit & Q:all clean gate
    let st_bin = sibling_bin_exe("sc_top_runs");
    let o_out = std::process::Command::new(&st_bin)
        .current_dir(&root)
        .args(["--batch", "Q:all;; O:all;; O:selfhost/stackc_self.sc"])
        .output()
        .expect("run sc_top_runs O:all");
    let o_stdout = String::from_utf8_lossy(&o_out.stdout);
    assert!(o_out.status.success(), "stderr={}\nstdout={}", String::from_utf8_lossy(&o_out.stderr), o_stdout);
    assert!(o_stdout.contains("|Q|OK|scope=all|") && o_stdout.contains("|warn_files=[]|err_files=[]"), "{}", o_stdout);
    assert!(o_stdout.contains("|O|OK|scope=all|") && o_stdout.contains("|O|OK|file=stackc_self.sc|"), "{}", o_stdout);
}

#[test]
fn test_bark_manor_3d_dog_home_verify_and_smoke() {
    let root = PathBuf::from(ws_root());
    let sc_path = root.join("games/bark_manor.sc");
    let src = fs::read_to_string(&sc_path).expect("read bark_manor.sc");
    let prog = parse_source(&src).expect("parse bark_manor.sc");
    let (opt, opt_rep) = optimize_program(&prog);
    assert!(opt_rep.folded_exprs >= 150 && opt_rep.fma_fused >= 50, "expected FMA + const folding: {:?}", opt_rep);
    let hr = stackc::graph_opt::analyze_program_hyperbolic_focal(&opt);
    assert!(hr.icache_gain_pct > 50.0, "expected >50% I-cache span gain: {:?}", hr);

    let vr = verify_program(&opt, Some(&sc_path));
    assert!(vr.ok && vr.diagnostics.is_empty(), "verify diags: {:?}", vr.diagnostics);
    assert_eq!(vr.locks, 0);

    let sae_path = root.join("games/bark_manor.sae");
    let sae_bytes = fs::read(&sae_path).expect("read bark_manor.sae");
    assert!(sae_bytes.len() > 100_000, "unexpected .sae size: {}", sae_bytes.len());

    let exe_path = root.join("bark_manor.exe");
    let out = std::process::Command::new(&exe_path)
        .current_dir(&root)
        .arg("--smoke-test")
        .output()
        .expect("run bark_manor.exe --smoke-test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "stderr={}\nstdout={}", String::from_utf8_lossy(&out.stderr), stdout);
    assert!(stdout.contains("PHYSICS_AUDIT zero_clip=OK"), "{}", stdout);
    assert!(stdout.contains("BARK_MANOR_3D SMOKE TEST OK phys=1"), "{}", stdout);

    for bmp in [
        "games/bark_manor_downstairs.bmp",
        "games/bark_manor_upstairs.bmp",
        "games/bark_manor_garden.bmp",
        "games/bark_manor_evening.bmp",
    ] {
        let bytes = fs::read(root.join(bmp)).unwrap_or_else(|_| panic!("missing {}", bmp));
        assert!(bytes.len() > 380_000 && &bytes[0..2] == b"BM", "invalid BMP: {}", bmp);
    }
}

#[test]
fn test_pnt_bnk_encryption_app_proof_and_lean() {
    let root = PathBuf::from(ws_root());
    let sc_path = root.join("examples/22_pnt_bnk_txt_vault.sc");
    let src = fs::read_to_string(&sc_path).expect("read 22_pnt_bnk_txt_vault.sc");
    let prog = parse_source(&src).expect("parse 22_pnt_bnk_txt_vault.sc");
    let (opt, _opt_rep) = optimize_program(&prog);
    let vr = verify_program(&opt, Some(&sc_path));
    assert!(vr.ok && vr.diagnostics.is_empty(), "verify diags: {:?}", vr.diagnostics);
    assert_eq!(vr.locks, 0);

    let exe_path = root.join("pnt_bnk_vault.exe");
    let out = std::process::Command::new(&exe_path)
        .current_dir(&root)
        .arg("--smoke-test")
        .output()
        .expect("run pnt_bnk_vault.exe --smoke-test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "stderr={}\nstdout={}", String::from_utf8_lossy(&out.stderr), stdout);
    for needle in [
        "NTT_EXACT=OK",
        "IT_CERTIFIED=OK",
        "HYBRID_256=OK",
        "TAMPER_REJECT=OK",
        "WRONG_KEY_REJECT=OK",
        "AVALANCHE_OK=OK",
        "PNT_BNK_VAULT SMOKE TEST OK",
    ] {
        assert!(stdout.contains(needle), "missing {} in:\n{}", needle, stdout);
    }

    // CLI --encrypt / --decrypt roundtrip on a sample txt file in target/
    let sample_in = root.join("target/pnt_bnk_it_in.txt");
    let sample_enc = root.join("target/pnt_bnk_it_enc.txt");
    let sample_dec = root.join("target/pnt_bnk_it_dec.txt");
    let payload = "PNT-BNK Integration Test Payload: Bijective Poly-Numeric + LHL Toeplitz!\n";
    fs::write(&sample_in, payload).expect("write test txt");
    let enc_out = std::process::Command::new(&exe_path)
        .current_dir(&root)
        .args([
            "--encrypt",
            "target/pnt_bnk_it_in.txt",
            "target/pnt_bnk_it_enc.txt",
            "Integration-Test-K1!",
            "pnt_bnk_noisy_key.dat",
        ])
        .output()
        .expect("cli encrypt");
    assert!(enc_out.status.success(), "{}", String::from_utf8_lossy(&enc_out.stderr));
    let dec_out = std::process::Command::new(&exe_path)
        .current_dir(&root)
        .args([
            "--decrypt",
            "target/pnt_bnk_it_enc.txt",
            "target/pnt_bnk_it_dec.txt",
            "Integration-Test-K1!",
            "pnt_bnk_noisy_key.dat",
        ])
        .output()
        .expect("cli decrypt");
    assert!(dec_out.status.success(), "{}", String::from_utf8_lossy(&dec_out.stderr));
    let dec_txt = fs::read_to_string(&sample_dec).expect("read decrypted txt");
    assert_eq!(dec_txt, payload);
    let _ = fs::remove_file(&sample_in);
    let _ = fs::remove_file(&sample_enc);
    let _ = fs::remove_file(&sample_dec);

    // Proof PDF, Lean 4 formal proof, preview BMP, and SAE bundle
    let pdf_bytes = fs::read(root.join("PNT_BNK_Encryption_Proof.pdf")).expect("read PNT_BNK_Encryption_Proof.pdf");
    assert!(pdf_bytes.len() > 50_000 && &pdf_bytes[0..4] == b"%PDF", "invalid PDF ({} bytes)", pdf_bytes.len());

    let lean_src = fs::read_to_string(root.join("proofs/PNT_BNK_Proof.lean")).expect("read PNT_BNK_Proof.lean");
    assert!(!lean_src.contains("sorry") && !lean_src.contains("admit") && !lean_src.contains("axiom"), "Lean proof must be complete");
    for thm in [
        "polyChebDec_polyChebEnc",
        "polyDec_polyEnc",
        "feistel4Inv_feistel4",
        "shannon_perfect_secrecy",
        "fp_unique_linear_collision",
        "cauchy_schwarz_int",
        "leftover_hash_tv_certificate",
    ] {
        assert!(lean_src.contains(thm), "missing Lean theorem {}", thm);
    }

    let bmp_bytes = fs::read(root.join("examples/pnt_bnk_vault_preview.bmp")).expect("read pnt_bnk_vault_preview.bmp");
    assert!(bmp_bytes.len() > 380_000 && &bmp_bytes[0..2] == b"BM");
    let sae_bytes = fs::read(root.join("examples/pnt_bnk_vault.sae")).expect("read pnt_bnk_vault.sae");
    assert!(sae_bytes.len() > 100_000);
}

#[test]
fn test_lattice_weakness_lab_proof_and_lean() {
    let root = PathBuf::from(ws_root());
    let sc_path = root.join("examples/23_lattice_weakness_lab.sc");
    let src = fs::read_to_string(&sc_path).expect("read 23_lattice_weakness_lab.sc");
    let prog = parse_source(&src).expect("parse 23_lattice_weakness_lab.sc");
    let (opt, _opt_rep) = optimize_program(&prog);
    let vr = verify_program(&opt, Some(&sc_path));
    assert!(vr.ok && vr.diagnostics.is_empty(), "verify diags: {:?}", vr.diagnostics);
    assert_eq!(vr.locks, 0);

    let exe_path = root.join("lattice_weakness_lab.exe");
    let out = std::process::Command::new(&exe_path)
        .current_dir(&root)
        .arg("--smoke-test")
        .output()
        .expect("run lattice_weakness_lab.exe --smoke-test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "stderr={}\nstdout={}", String::from_utf8_lossy(&out.stderr), stdout);
    for needle in [
        "ARORA_GE_LINEAR=OK",
        "DEC_FAIL_ORACLE=OK",
        "RLWE_EVAL_COLLAPSE=OK",
        "LLL_KANNAN_USVP=OK",
        "DUAL_FOURIER_ADV=OK",
        "HINT_COLLAPSE=OK",
        "LATTICE_WEAKNESS_LAB SMOKE TEST OK",
    ] {
        assert!(stdout.contains(needle), "missing {} in:\n{}", needle, stdout);
    }

    let pdf_bytes = fs::read(root.join("Lattice_Encryption_Weakness_Proof.pdf"))
        .expect("read Lattice_Encryption_Weakness_Proof.pdf");
    assert!(pdf_bytes.len() > 50_000 && &pdf_bytes[0..4] == b"%PDF", "invalid PDF ({} bytes)", pdf_bytes.len());

    let lean_src = fs::read_to_string(root.join("proofs/Lattice_Weakness_Proof.lean"))
        .expect("read Lattice_Weakness_Proof.lean");
    assert!(!lean_src.contains("sorry") && !lean_src.contains("admit") && !lean_src.contains("axiom"), "Lean proof must be complete");
    for thm in [
        "arora_ge_general_annihilator",
        "failure_average_alignment",
        "rlwe_root_eval_collapse",
        "lll_hermite_product_bound",
        "dual_annihilates_secret",
        "hint_kernel_difference",
        "lwe_cannot_have_shannon_perfect_secrecy",
    ] {
        assert!(lean_src.contains(thm), "missing Lean theorem {}", thm);
    }

    let bmp_bytes = fs::read(root.join("examples/lattice_weakness_preview.bmp"))
        .expect("read lattice_weakness_preview.bmp");
    assert!(bmp_bytes.len() > 380_000 && &bmp_bytes[0..2] == b"BM");
    let sae_bytes = fs::read(root.join("examples/lattice_weakness_lab.sae"))
        .expect("read lattice_weakness_lab.sae");
    assert!(sae_bytes.len() > 100_000);
}

#[test]
fn test_sudoku_bs9_hyper_verify_and_smoke() {
    let root = PathBuf::from(ws_root());
    let sc_path = root.join("examples/24_sudoku_bs9_hyper.sc");
    let src = fs::read_to_string(&sc_path).expect("read 24_sudoku_bs9_hyper.sc");
    let prog = parse_source(&src).expect("parse 24_sudoku_bs9_hyper.sc");
    let (opt, _opt_rep) = optimize_program(&prog);
    let vr = verify_program(&opt, Some(&sc_path));
    assert!(vr.ok && vr.diagnostics.is_empty(), "verify diags: {:?}", vr.diagnostics);
    assert_eq!(vr.locks, 0);

    let exe_path = root.join("sudoku_bs9_hyper.exe");
    let out = std::process::Command::new(&exe_path)
        .current_dir(&root)
        .arg("--smoke-test")
        .output()
        .expect("run sudoku_bs9_hyper.exe --smoke-test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "stderr={}\nstdout={}", String::from_utf8_lossy(&out.stderr), stdout);
    for needle in [
        "CLASSIC EASY: VALID=OK",
        "17-CLUE MINIMAL: VALID=OK",
        "AI ESCARGOT: VALID=OK",
        "WORLD'S HARDEST: VALID=OK",
        "PLATINUM BLONDE: VALID=OK",
        "GOLDEN NUGGET: VALID=OK",
        "ALL_6_VALID=OK",
        "SUDOKU_BS9_HYPER SMOKE TEST OK",
    ] {
        assert!(stdout.contains(needle), "missing {} in:\n{}", needle, stdout);
    }

    let solve_out = std::process::Command::new(&exe_path)
        .current_dir(&root)
        .args([
            "--solve",
            "800000000003600000070090200050007000000045700000100030001000068008500010090000400",
        ])
        .output()
        .expect("run sudoku_bs9_hyper.exe --solve");
    let solve_stdout = String::from_utf8_lossy(&solve_out.stdout);
    assert!(solve_out.status.success(), "stderr={}\nstdout={}", String::from_utf8_lossy(&solve_out.stderr), solve_stdout);
    assert!(
        solve_stdout.contains("SOLUTION=812753649943682175675491283154237896369845721287169534521974368438526917796318452")
            && solve_stdout.contains("VALID=OK"),
        "unexpected --solve output:\n{}",
        solve_stdout
    );

    let bmp_bytes = fs::read(root.join("examples/sudoku_bs9_hyper_preview.bmp"))
        .expect("read sudoku_bs9_hyper_preview.bmp");
    assert!(bmp_bytes.len() > 380_000 && &bmp_bytes[0..2] == b"BM");
    let sae_bytes = fs::read(root.join("examples/sudoku_bs9_hyper.sae"))
        .expect("read sudoku_bs9_hyper.sae");
    assert!(sae_bytes.len() > 100_000);
}

#[test]
fn test_sudoku_bs9_omega_verify_and_smoke() {
    let root = PathBuf::from(ws_root());
    let sc_path = root.join("examples/25_sudoku_bs9_omega.sc");
    let src = fs::read_to_string(&sc_path).expect("read 25_sudoku_bs9_omega.sc");
    let prog = parse_source(&src).expect("parse 25_sudoku_bs9_omega.sc");
    let (opt, _opt_rep) = optimize_program(&prog);
    let vr = verify_program(&opt, Some(&sc_path));
    assert!(vr.ok && vr.diagnostics.is_empty(), "verify diags: {:?}", vr.diagnostics);
    assert_eq!(vr.locks, 0);

    let exe_path = root.join("sudoku_bs9_omega.exe");
    let out = std::process::Command::new(&exe_path)
        .current_dir(&root)
        .arg("--smoke-test")
        .output()
        .expect("run sudoku_bs9_omega.exe --smoke-test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "stderr={}\nstdout={}", String::from_utf8_lossy(&out.stderr), stdout);
    for needle in [
        "CLASSIC EASY: VALID=OK",
        "17-CLUE MINIMAL: VALID=OK",
        "AI ESCARGOT: VALID=OK",
        "WORLD'S HARDEST: VALID=OK",
        "PLATINUM BLONDE: VALID=OK",
        "GOLDEN NUGGET: VALID=OK",
        "EASTER MONSTER: VALID=OK",
        "INKALA 2010: VALID=OK",
        "ALL_8_VALID=OK",
        "SUDOKU_BS9_OMEGA SMOKE TEST OK",
    ] {
        assert!(stdout.contains(needle), "missing {} in:\n{}", needle, stdout);
    }

    let solve_out = std::process::Command::new(&exe_path)
        .current_dir(&root)
        .args([
            "--solve",
            "800000000003600000070090200050007000000045700000100030001000068008500010090000400",
        ])
        .output()
        .expect("run sudoku_bs9_omega.exe --solve");
    let solve_stdout = String::from_utf8_lossy(&solve_out.stdout);
    assert!(solve_out.status.success(), "stderr={}\nstdout={}", String::from_utf8_lossy(&solve_out.stderr), solve_stdout);
    assert!(
        solve_stdout.contains("SOLUTION=812753649943682175675491283154237896369845721287169534521974368438526917796318452")
            && solve_stdout.contains("VALID=OK"),
        "unexpected --solve output:\n{}",
        solve_stdout
    );

    let bmp_bytes = fs::read(root.join("examples/sudoku_bs9_omega_preview.bmp"))
        .expect("read sudoku_bs9_omega_preview.bmp");
    assert!(bmp_bytes.len() > 380_000 && &bmp_bytes[0..2] == b"BM");
    let sae_bytes = fs::read(root.join("examples/sudoku_bs9_omega.sae"))
        .expect("read sudoku_bs9_omega.sae");
    assert!(sae_bytes.len() > 100_000);
    let html = fs::read_to_string(root.join("examples/sudoku_bs9_omega.html"))
        .expect("read sudoku_bs9_omega.html");
    assert!(html.len() > 40_000 && html.contains("SUDOKU BS9-OMEGA") && html.contains("BL_KEEP27"));
}

#[test]
fn test_hypersat_native_benchmarks() {
    use stackc::hypersat::{generate_preset, sc_sat_get, sc_sat_solve, sc_sat_verify, solve_text};

    for (preset, expect_verdict) in [
        ("rand150", "SAT"),
        ("rand1500", "SAT"),
        ("php6", "UNSAT"),
        ("k4_unsat", "UNSAT"),
        ("sym", "SAT"),
    ] {
        let cnf = generate_preset(preset);
        let res = solve_text(&cnf, "auto", true);
        assert_eq!(res.verdict, expect_verdict, "preset {preset} failed: {res:?}");
        if expect_verdict == "SAT" {
            assert!(res.ok);
            assert_eq!(res.verified, res.num_clauses, "preset {preset} partial verify");
        }
    }

    let cnf = "p cnf 4 4\n1 2 0\n-1 3 0\n-2 4 0\n-3 -4 1 0\n";
    let pkt = sc_sat_solve(cnf);
    assert_eq!(sc_sat_get(&pkt, "verdict"), "SAT");
    assert_eq!(sc_sat_get(&pkt, "ok"), "true");
    let model = sc_sat_get(&pkt, "model");
    assert_eq!(sc_sat_verify(cnf, &model), 4);
}

#[test]
fn test_hypersat_vm_and_codegen() {
    let sat_src = r#"
        @mem(64KB); @cache(8KB); @call(2KB);
        fn main() -> i64 {
            s_cnf = "p cnf 3 4\n1 2 0\n-1 3 0\n-2 -3 0\n1 3 0\n";
            s_pkt = sc_sat_solve(s_cnf);
            s_v = sc_sat_get(s_pkt, "verdict");
            s_m = sc_sat_get(s_pkt, "model");
            i_ok = sc_sat_verify(s_cnf, s_m);
            print(s_v);
            print(i_ok);
            return i_ok;
        }
    "#;
    let prog = parse_source(sat_src).expect("parse sat_src");
    let vr = verify_program(&prog, Some(&examples_dir()));
    assert!(vr.ok, "verify failed: {:?}", vr.diagnostics);
    let vm_res = run_program(&prog, &vr);
    assert!(vm_res.ok, "vm_res not ok: {:?}", vm_res);
    assert_eq!(vm_res.return_value.as_i64(), 4, "stdout={:?}", vm_res.stdout);
    assert!(vm_res.stdout.lines().any(|l| l.trim() == "SAT"), "stdout={:?}", vm_res.stdout);

    let rust_sat = emit_rust(&prog, &vr);
    assert!(rust_sat.contains("mod hypersat_rt"), "expected hypersat_rt in SAT codegen");
    assert!(rust_sat.contains("sc_sat_solve"), "expected sc_sat_solve in SAT codegen");

    let plain_src = r#"
        @mem(8KB); @cache(2KB); @call(1KB);
        fn main() -> i64 {
            i_x = 2 + 3;
            return i_x;
        }
    "#;
    let plain_prog = parse_source(plain_src).expect("parse plain_src");
    let plain_vr = verify_program(&plain_prog, Some(&examples_dir()));
    assert!(plain_vr.ok, "plain verify failed: {:?}", plain_vr.diagnostics);
    let rust_plain = emit_rust(&plain_prog, &plain_vr);
    assert!(!rust_plain.contains("mod hypersat_rt"), "plain program should omit hypersat_rt");
}

#[test]
fn test_optimizer_sat_dead_branch_pruning() {
    let src = r#"
        @mem(8KB); @cache(2KB); @call(1KB);
        fn branch_test(in b_a, in b_b) -> i64 {
            if b_a && b_b {
                if !b_a {
                    return 999;
                }
                return 7;
            }
            return 1;
        }

        fn main() -> i64 {
            return branch_test(in true, in true);
        }
    "#;
    let prog = parse_source(src).expect("parse branch_test");
    let (_opt_prog, stats) = optimize_program(&prog);
    assert!(stats.sat_pruned >= 1, "expected stats.sat_pruned >= 1, got {stats:?}");
}

#[test]
fn test_graph_sat_k_coloring_and_vm_value_size() {
    use stackc::graph_opt::sat_analyze_program_coloring;
    use stackc::hypersat::sat_k_color_graph;

    let k4_edges = vec![(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    assert!(sat_k_color_graph(4, &k4_edges, 3).is_none(), "K4 must not be 3-colorable");
    let col = sat_k_color_graph(4, &k4_edges, 4).expect("K4 must be 4-colorable");
    assert_eq!(col.len(), 4);
    for &(u, v) in &k4_edges {
        assert_ne!(col[u], col[v], "adjacent nodes {u} and {v} share color");
    }

    let src = r#"
        @mem(8KB); @cache(2KB); @call(1KB);
        fn calc(in i_a, in i_b) -> i64 {
            i_c = i_a + i_b;
            i_d = i_c * 2;
            return i_d + i_a;
        }
        fn main() -> i64 {
            return calc(in 3, in 4);
        }
    "#;
    let prog = parse_source(src).expect("parse calc");
    let rep = sat_analyze_program_coloring(&prog);
    assert_eq!(rep.funcs, 2);
    assert!(rep.max_k_chromatic >= 1 && rep.max_k_chromatic <= 6);

    let val_bytes = std::mem::size_of::<stackc::vm::Value>();
    assert!(val_bytes <= 40, "Value enum too large after boxing: {val_bytes} bytes");
}

#[test]
fn test_color3_nonplanar_suite() {
    use stackc::color3::{
        generate_preset, sc_color3_get, sc_color3_solve, sc_color3_verify, solve_3color_edges,
    };

    for (preset, expect_verdict, expect_nonplanar) in [
        ("petersen", "COLORABLE", true),
        ("k5", "UNSAT", true),
        ("k33", "COLORABLE", true),
        ("mycielski4", "UNSAT", true),
        ("mycielski5", "UNSAT", true),
        ("flower_snark", "COLORABLE", true),
        ("diamond_cascade_120", "COLORABLE", true),
        ("nonplanar_200", "COLORABLE", true),
        ("nonplanar_1000", "COLORABLE", true),
        ("nonplanar_unsat_60", "UNSAT", true),
    ] {
        let g = generate_preset(preset);
        let res = solve_3color_edges(g.n, &g.edges);
        assert_eq!(res.verdict, expect_verdict, "preset {preset} failed: {res:?}");
        assert_eq!(res.nonplanar, expect_nonplanar, "preset {preset} nonplanar mismatch: {res:?}");
        if expect_verdict == "COLORABLE" {
            assert!(res.ok, "preset {preset} ok=false");
            assert_eq!(res.verified_edges, res.m, "preset {preset} partial verify");
        }
    }

    let pkt = sc_color3_solve("preset=petersen");
    assert_eq!(sc_color3_get(&pkt, "verdict"), "COLORABLE");
    assert_eq!(sc_color3_get(&pkt, "nonplanar"), "true");
    let cols = sc_color3_get(&pkt, "colors");
    assert_eq!(sc_color3_verify("preset=petersen", &cols), 15);
}

#[test]
fn test_color3_vm_stdlib_and_codegen() {
    let c3_src = r#"
        @mem(64KB); @cache(8KB); @call(4KB);
        include "std/color3" as c3;
        include "std/sat" as sat;
        @components {
            c3: +[color3_preset, color3_is_ok, color3_is_nonplanar, color3_get, color3_verify];
            sat: +[sat_3color_graph];
        }
        fn main() -> i64 {
            s_p = c3.color3_preset(in "petersen");
            if !c3.color3_is_ok(in s_p) || !c3.color3_is_nonplanar(in s_p) {
                return -1;
            }
            s_cols = c3.color3_get(in s_p, in "colors");
            i_ver = c3.color3_verify(in "preset=petersen", in s_cols);
            s_s3 = sat.sat_3color_graph(in 5, in "0-1,1-2,2-3,3-4,4-0,0-2,0-3,1-3,1-4,2-4");
            print(c3.color3_get(in s_s3, in "verdict"));
            return i_ver;
        }
    "#;
    let prog = parse_source(c3_src).expect("parse c3_src");
    let vr = verify_program(&prog, Some(&examples_dir()));
    assert!(vr.ok, "verify failed: {:?}", vr.diagnostics);
    let vm_res = run_program(&prog, &vr);
    assert!(vm_res.ok, "vm_res not ok: {:?}", vm_res);
    assert_eq!(vm_res.return_value.as_i64(), 15, "stdout={:?}", vm_res.stdout);
    assert!(vm_res.stdout.lines().any(|l| l.trim() == "UNSAT"), "stdout={:?}", vm_res.stdout);

    let rust_c3 = emit_rust(&prog, &vr);
    assert!(rust_c3.contains("mod color3_rt"), "expected color3_rt in color3 codegen");
    assert!(rust_c3.contains("mod hypersat_rt"), "expected hypersat_rt in color3 codegen");

    let plain_src = r#"
        @mem(8KB); @cache(2KB); @call(1KB);
        fn main() -> i64 { return 42; }
    "#;
    let plain_prog = parse_source(plain_src).expect("parse plain_src");
    let plain_vr = verify_program(&plain_prog, Some(&examples_dir()));
    let rust_plain = emit_rust(&plain_prog, &plain_vr);
    assert!(!rust_plain.contains("mod color3_rt"), "plain program should omit color3_rt");
}

#[test]
fn test_graph_opt_color3_and_interval_sweep() {
    use stackc::graph_opt::{analyze_program_graphs, sat_analyze_program_coloring};

    let src = r#"
        @mem(8KB); @cache(2KB); @call(1KB);
        fn tri(in i_a, in i_b, in i_c) -> i64 {
            i_x = i_a + i_b;
            i_y = i_b + i_c;
            i_z = i_x + i_y + i_c + i_a;
            return i_z;
        }
        fn main() -> i64 {
            return tri(in 1, in 2, in 3);
        }
    "#;
    let prog = parse_source(src).expect("parse tri");
    let gr = analyze_program_graphs(&prog);
    let cr = sat_analyze_program_coloring(&prog);
    assert_eq!(cr.funcs, 2);
    assert_eq!(cr.total_edges, gr.total_interf_edges);
    assert!(cr.max_k_chromatic >= 1 && cr.max_k_chromatic <= 6);
}

#[test]
fn test_chromasat_3sat_via_3color_sat_and_unsat() {
    use stackc::color3::{sc_color3_get, sc_sat_via_color3, solve_3sat_via_color3, solve_3sat_via_color3_with_opts};
    use stackc::hypersat::sc_sat_solve_opt;

    for (preset, expect_verdict, expect_clauses) in [
        ("rand150", "SAT", Some(639)),
        ("rand1500", "SAT", Some(6390)),
        ("xor120", "SAT", None),
        ("php6", "UNSAT", Some(0)),
        ("k4_unsat", "UNSAT", Some(0)),
        ("sym", "SAT", Some(9)),
    ] {
        let spec = format!("preset={preset}");
        let res = solve_3sat_via_color3(&spec);
        assert_eq!(res.verdict, expect_verdict, "preset {preset} verdict mismatch: {res:?}");
        if expect_verdict == "SAT" {
            assert!(res.ok, "preset {preset} ok=false");
            assert_eq!(res.verified_edges, res.graph_m, "preset {preset} edge verify mismatch");
            assert_eq!(res.verified_clauses, res.orig_clauses, "preset {preset} clause verify mismatch");
            if let Some(ec) = expect_clauses {
                assert_eq!(res.verified_clauses, ec);
            }
            assert!(res.graph_n <= res.naive_n, "preset {preset} expected compression: {} vs naive {}", res.graph_n, res.naive_n);
        }
    }

    // Custom formula with 0v XOR pair + binary gate + CSE shared-pair 3-clauses + 4-clause chain
    let custom = "p cnf 6 6\n1 2 0\n-1 -2 0\n1 3 0\n1 3 4 0\n1 3 -5 0\n2 4 5 6 0\n";
    let res_custom = solve_3sat_via_color3_with_opts(custom, false, true);
    assert_eq!(res_custom.verdict, "SAT");
    assert!(res_custom.ok);
    assert_eq!(res_custom.verified_edges, res_custom.graph_m);
    assert_eq!(res_custom.verified_clauses, 6);
    assert!(res_custom.xor_direct >= 1, "expected 0v XOR pair direct edge compression");
    assert!(res_custom.cse_hits >= 1, "expected shared-pair CSE hit on (1,3)");
    assert!(res_custom.graph_n < res_custom.naive_n, "expected graph_n < naive_n");

    let pkt = sc_sat_via_color3("preset=rand150");
    assert_eq!(sc_color3_get(&pkt, "verdict"), "SAT");
    assert_eq!(sc_color3_get(&pkt, "verified_clauses"), "639");
    assert_eq!(sc_color3_get(&pkt, "verified_edges"), sc_color3_get(&pkt, "graph_m"));

    let hs_c3 = sc_sat_solve_opt("preset=rand150", "strategy=color3");
    assert!(hs_c3.starts_with("HSAT1{"));
    assert!(hs_c3.contains("verdict=SAT"));
    assert!(hs_c3.contains("verified=639"));
}

#[test]
fn test_chromasat_stdlib_vm_and_aot_codegen() {
    let src = r#"
        @mem(64KB); @cache(8KB); @call(4KB);
        include "std/sat" as sat;
        include "std/color3" as c3;
        @components {
            sat: +[sat_solve_via_color3, sat_get, sat_get_i64];
            c3: +[color3_solve_3sat, color3_get];
        }
        fn main() -> i64 {
            s_p1 = sat.sat_solve_via_color3(in "preset=rand150");
            if sat.sat_get(in s_p1, in "verdict") != "SAT" { return -1; }
            if c3.color3_get(in s_p1, in "verified_edges") != c3.color3_get(in s_p1, in "graph_m") { return -2; }
            s_p2 = c3.color3_solve_3sat(in "preset=php6");
            print(c3.color3_get(in s_p2, in "verdict"));
            return sat.sat_get_i64(in s_p1, in "verified_clauses");
        }
    "#;
    let prog = parse_source(src).expect("parse chromasat test");
    let vr = verify_program(&prog, Some(&examples_dir()));
    assert!(vr.ok, "verify failed: {:?}", vr.diagnostics);
    let vm_res = run_program(&prog, &vr);
    assert!(vm_res.ok, "vm failed: {:?}", vm_res);
    assert_eq!(vm_res.return_value.as_i64(), 639);
    assert!(vm_res.stdout.lines().any(|l| l.trim() == "UNSAT"));

    let rust_src = emit_rust(&prog, &vr);
    assert!(rust_src.contains("sc_sat_via_color3"), "expected sc_sat_via_color3 in codegen");
    assert!(rust_src.contains("mod color3_rt"), "expected color3_rt in codegen");
    assert!(rust_src.contains("mod hypersat_rt"), "expected hypersat_rt in codegen");
}

#[test]
fn test_curved_graphics_problem_free_audit() {
    let src = r#"
        @mem(128KB); @cache(8KB); @call(4KB);
        include "std/nurbs" as nb;
        include "std/tspline" as ts;
        include "std/sdf" as sdf;
        include "std/cad" as cad;
        include "std/hyperbolic" as hyp;
        include "std/gfx2d" as g2;
        include "std/gfx3d" as g3;

        @components {
            nb: +[nurbs_basis_deg2, nurbs_eval_curve, nurbs_eval_patch_list, nurbs_patch_normal];
            ts: +[tspline_hull_normal, tspline_surface_patch, tspline_surface_normal];
            sdf: +[sd_ellipsoid, sd_round_cone];
            cad: +[cad_cone, cad_pipe_elbow];
            hyp: +[hyp_sin_k, hyp_cos_k, hyp_euclid_to_ball, hyp_ball_to_euclid, hyp_focal_ray];
            g2: +[aa_fill, aa_stroke];
            g3: +[pbr_shade];
        }

        fn main() -> i64 {
            // 1. NURBS basis out-of-range clamp + circle + negative-weight pole guard
            w_b = nb.nurbs_basis_deg2(in -5.0, in 0.0, in 0.0, in 1.0, in 1.0);
            if abs(w_b.x + w_b.y + w_b.z - 1.0) > 1e-6 { return -1; }
            w_neg = nb.nurbs_eval_curve(in vec3(1.0, 0.0, 0.0), in vec3(1.0, 1.0, 0.0), in vec3(0.0, 1.0, 0.0), in -2.0, in 0.0, in 1.0, in 0.5);
            if length(w_neg) > 2.0 { return -2; }

            // 2. Separable rational patch & degenerate pole normal fallback
            l_cps[64] = [];
            l_pole[64] = [];
            for i_j in 0..4 {
                for i_i in 0..4 {
                    f_fx = float(i_i) - 1.5;
                    f_fz = float(i_j) - 1.5;
                    f_fy = 0.6 * cos(f_fx) * cos(f_fz);
                    f_w = 1.0 + 0.35 * float((i_i + i_j) % 3);
                    l_cps.push(f_fx); l_cps.push(f_fy); l_cps.push(f_fz); l_cps.push(f_w);
                    l_pole.push(0.0); l_pole.push(0.0); l_pole.push(0.0); l_pole.push(1.0);
                }
            }
            w_ps = nb.nurbs_eval_patch_list(in l_cps, in 0, in 0.45, in 0.6);
            w_pn = nb.nurbs_patch_normal(in l_cps, in 0, in 0.45, in 0.6);
            w_pole_n = nb.nurbs_patch_normal(in l_pole, in 0, in 0.5, in 0.5);
            if abs(length(w_pn) - 1.0) > 1e-5 { return -3; }
            if abs(w_pole_n.y - 1.0) > 1e-5 { return -4; }

            // 3. T-Spline central-diff boundary normal (u=1, v=1) + T-junction rational surface normal vs finite diff
            w_hn = ts.tspline_hull_normal(in 1.0, in 1.0, in 1.1, in 1.0, in 0.95);
            if abs(length(w_hn) - 1.0) > 1e-5 { return -5; }
            f_u0 = 0.42; f_v0 = 0.55; f_tj = 0.8;
            w_tn = ts.tspline_surface_normal(in l_cps, in 0, in f_u0, in f_v0, in f_tj);
            if abs(length(w_tn) - 1.0) > 1e-5 { return -6; }
            w_tu0 = ts.tspline_surface_patch(in l_cps, in 0, in f_u0 - 0.0002, in f_v0, in f_tj);
            w_tu1 = ts.tspline_surface_patch(in l_cps, in 0, in f_u0 + 0.0002, in f_v0, in f_tj);
            w_tv0 = ts.tspline_surface_patch(in l_cps, in 0, in f_u0, in f_v0 - 0.0002, in f_tj);
            w_tv1 = ts.tspline_surface_patch(in l_cps, in 0, in f_u0, in f_v0 + 0.0002, in f_tj);
            w_fd_n = normalize(cross(w_tu1 - w_tu0, w_tv1 - w_tv0));
            if dot(w_tn, w_fd_n) < 0.999 { return -7; }

            // 4. SDF & CAD singularity / Lipschitz-1 checks
            f_ell0 = sdf.sd_ellipsoid(in vec3(0.0, 0.0, 0.0), in vec3(2.0, 0.5, 1.5));
            if abs(f_ell0 + 0.5) > 1e-5 { return -8; }
            f_rc = sdf.sd_round_cone(in vec3(0.0, 0.25, 0.0), in 2.0, in 0.1, in 0.5);
            if f_rc > 0.0 || f_rc < -3.0 { return -9; }
            f_cc = cad.cad_cone(in vec3(2.0, 0.0, 0.0), in 1.0, in 1.0);
            if f_cc < 0.5 || f_cc > 1.5 { return -10; }
            f_el_wall = cad.cad_pipe_elbow(in vec3(2.25, 0.0, 0.0), in 2.0, in 0.5, in 5.0);
            f_el_bore = cad.cad_pipe_elbow(in vec3(2.0, 0.0, 0.0), in 2.0, in 0.5, in 5.0);
            if f_el_wall > -0.1 || f_el_bore < 0.0 { return -11; }

            // 5. GFX2D / GFX3D & Hyperbolic 3-regime continuity
            f_aa = g2.aa_fill(in -0.1, in 0.0);
            if f_aa < 0.99 { return -12; }
            w_pbr = g3.pbr_shade(in vec3(0.0, 1.0, 0.0), in vec3(0.0, 1.0, 0.0), in vec3(0.0, -1.0, 0.0), in vec3(0.8, 0.2, 0.2), in 0.4, in 0.5);
            if length(w_pbr) > 1.0 { return -13; }
            f_hs = hyp.hyp_sin_k(in 1.0, in -1.0) + hyp.hyp_cos_k(in 1.0, in 0.0) + hyp.hyp_sin_k(in 0.5, in 1.0);
            w_ray = hyp.hyp_focal_ray(in vec2(0.3, -0.2), in 65.0, in 0.8);
            if f_hs < 1.0 || abs(length(w_ray) - 1.0) > 1e-5 { return -14; }
            p_b = hyp.hyp_euclid_to_ball(in vec2(0.4, -0.3), in -1.0, in 1.0);
            p_r = hyp.hyp_ball_to_euclid(in p_b, in -1.0, in 1.0);
            if distance(p_r, vec2(0.4, -0.3)) > 1e-5 { return -15; }
            return 1;
        }
    "#;
    let prog = parse_source(src).expect("parse curved audit");
    let vr = verify_program(&prog, Some(&examples_dir()));
    assert!(vr.ok, "verify failed: {:?}", vr.diagnostics);
    let (opt, _) = optimize_program(&prog);
    let vm_res = run_program(&opt, &vr);
    assert!(vm_res.ok, "vm failed: {:?}", vm_res);
    assert_eq!(vm_res.return_value.as_i64(), 1, "failed subcheck code={}", vm_res.return_value.as_i64());

    let pkt = stackc::sae::sc_hyp_eval("bridge(16,-2.0,0.5,3,3,3,3)");
    assert_eq!(stackc::sae::sc_hyp_get(&pkt, "ok"), "true");
    assert_ne!(stackc::sae::sc_hyp_get(&pkt, "cap_gain"), "nan", "{}", pkt);
}

#[test]
fn test_hyperbolic_focal_poly_numeral_bijection_and_stdlib() {
    for e in [0.5_f64, 1.0, 1.8] {
        for s in [3i64, 4, 6, 10, 18] {
            for n in [1i64, 2, 7, 17, 42, 89, 100] {
                let pkt = stackc::sae::sc_hyp_eval(&format!("poly({},{},{},1.25)", s, n, e));
                assert_eq!(stackc::sae::sc_hyp_get(&pkt, "ok"), "true", "{}", pkt);
                assert_eq!(stackc::sae::sc_hyp_get(&pkt, "roundtrip_ok"), "true", "{}", pkt);
                assert_eq!(stackc::sae::sc_hyp_get(&pkt, "n_inv"), n.to_string(), "{}", pkt);
                let lerr: f64 = stackc::sae::sc_hyp_get(&pkt, "lorentz_err").parse().unwrap_or(1.0);
                assert!(lerr < 1e-11, "lorentz_err={} for s={} n={} e={}", lerr, s, n, e);

                let x = stackc::sae::sc_hyp_get(&pkt, "x");
                let y = stackc::sae::sc_hyp_get(&pkt, "y");
                let inv = stackc::sae::sc_hyp_eval(&format!("poly_inv({},{},{},{},1.25)", s, x, y, e));
                assert_eq!(stackc::sae::sc_hyp_get(&inv, "n"), n.to_string(), "{}", inv);
            }
        }
        let tune = stackc::sae::sc_hyp_eval(&format!("poly_tune(4,64,{},1.0)", e));
        assert_eq!(stackc::sae::sc_hyp_get(&tune, "biject"), "OK", "{}", tune);
        let s_opt: i64 = stackc::sae::sc_hyp_get(&tune, "s_opt").parse().unwrap_or(0);
        assert!(s_opt >= 3, "{}", tune);
    }

    let src = r#"
        @app(name: "HypPolyStdlibTest", version: "1.0", kind: "math");
        @sandbox(offline, strict_files);
        @mem(2MB);
        @cache(16KB);
        @call(16KB);
        include "std/polynum" as pn;
        @components {
          pn: +[poly_hyp_focal_sides, poly_hyp_fwd_conic, poly_hyp_inv_conic, poly_hyp_fwd_confocal, poly_hyp_fwd_poincare, poly_hyp_fwd_lorentz];
        }
        fn check_regime(in f_e, in f_p) -> i64 {
          i_s = pn.poly_hyp_focal_sides(in 4, in 32, in f_e);
          if i_s < 3 { return 0; }
          i_n = 1;
          for i_n in 1..41 {
            p_xy = pn.poly_hyp_fwd_conic(in i_s, in i_n, in f_e, in f_p);
            i_back = pn.poly_hyp_inv_conic(in i_s, in p_xy, in f_e, in f_p);
            if i_back != i_n { return 0; }
            p_cf = pn.poly_hyp_fwd_confocal(in i_s, in i_n, in f_e, in f_p);
            if abs(p_cf.x) > 1e12 || abs(p_cf.y) > 1e12 { return 0; }
            p_po = pn.poly_hyp_fwd_poincare(in i_s, in i_n, in f_e, in f_p);
            if dot(p_po, p_po) >= 1.0 { return 0; }
            w_l = pn.poly_hyp_fwd_lorentz(in i_s, in i_n, in f_e, in f_p);
            if abs((w_l.z * w_l.z - w_l.x * w_l.x - w_l.y * w_l.y) - 1.0) > 1e-6 { return 0; }
          }
          return 1;
        }
        fn main() -> i64 {
          if check_regime(0.5, 1.0) != 1 { return 10; }
          if check_regime(1.0, 1.2) != 1 { return 20; }
          if check_regime(1.6, 1.1) != 1 { return 30; }
          return 1;
        }
    "#;
    let prog = parse_source(src).expect("parse hyp_poly stdlib test");
    let merged = merge_programs(vec![("hyp_poly_test.sc".into(), prog)]).expect("merge hyp_poly");
    let vr = verify_program(&merged, Some(&examples_dir()));
    assert!(vr.ok, "verify hyp_poly failed: {:?}", vr.diagnostics);
    let (opt, _) = optimize_program(&merged);
    let res = run_program(&opt, &vr);
    assert!(res.ok, "vm run hyp_poly failed: {:?}", res.error);
    assert_eq!(res.return_value.as_i64(), 1, "failed code={}", res.return_value.as_i64());
}

#[test]
fn test_sc_top_runs_curved_graphics_tear_clip_auditor_and_hoverkart() {
    let root = examples_dir().parent().unwrap().to_path_buf();
    let rt_src = fs::read_to_string(root.join("selfhost/game_runtime.rs")).expect("read game_runtime.rs");
    assert!(rt_src.contains("GL_CLAMP_TO_EDGE"));
    assert!(rt_src.contains("wglSwapIntervalEXT"));
    assert!(rt_src.contains("u_texel * 0.5"));
    assert!(rt_src.contains("WM_ERASEBKGND => 1"));

    let hk_src = fs::read_to_string(root.join("games/tracer_2035.sc")).expect("read tracer_2035.sc");
    let hk_prog = parse_source(&hk_src).expect("parse tracer_2035.sc");
    let hk_merged = merge_programs(vec![(root.join("games/tracer_2035.sc").display().to_string(), hk_prog)])
        .expect("merge tracer_2035.sc");
    let hk_vr = stackc::verifier::verify_program_with_sae(&hk_merged, Some(&root.join("games")), true);
    assert!(hk_vr.ok, "tracer_2035 verify failed: {:?}", hk_vr.diagnostics);

    let bin = env!("CARGO_BIN_EXE_sc_top_runs");
    let out = std::process::Command::new(bin)
        .current_dir(&root)
        .args([
            "--batch",
            "Y:curved(games);; Y:tear(games/tracer_2035.sc);; Y:clip(games/tracer_2035.sc);; Y:curved(code:@mem(1MB); fn cam()->void{ f_z = 2.0 / f_vz; if f_dla < 0.85 && f_dlb >= 0.85 { f_t = clamp((0.85 - f_dla)/1.0, 0.0, 0.96); } w_n = normalize(w_grad); })",
        ])
        .output()
        .expect("run sc_top_runs curved audit");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "stderr={}\nstdout={}", String::from_utf8_lossy(&out.stderr), stdout);
    assert!(stdout.contains("0|Y|CURVED|OK|target=games|"), "{}", stdout);
    assert!(stdout.contains("1|Y|CURVED|OK|file=tracer_2035.sc|mode=tear|") && stdout.contains("tear_issues=0|clip_issues=0"), "{}", stdout);
    assert!(stdout.contains("2|Y|CURVED|OK|file=tracer_2035.sc|mode=clip|"), "{}", stdout);
    assert!(stdout.contains("3|Y|CURVED|WARN|file=inline.sc|") && stdout.contains("clip_issues="), "{}", stdout);
}

#[test]
fn test_clover_glen_3d_leprechaun_meadow_and_underground_home() {
    let root = examples_dir().parent().unwrap().to_path_buf();
    let sc_path = root.join("games/clover_glen.sc");
    let src = fs::read_to_string(&sc_path).expect("read games/clover_glen.sc");
    let prog = parse_source(&src).expect("parse games/clover_glen.sc");
    let merged = merge_programs(vec![(sc_path.display().to_string(), prog)]).expect("merge clover_glen.sc");
    let vr = stackc::verifier::verify_program_with_sae(&merged, Some(&root.join("games")), true);
    assert!(vr.ok, "clover_glen verify failed: {:?}", vr.diagnostics);
    assert!(vr.locks == 0 && vr.warp_eff >= 0.99);

    let (opt, _stats) = optimize_program(&merged);
    let wgsl = stackc::codegen::emit_wgsl(&opt, &vr);
    assert!(wgsl.contains("fn render_meadow_frame"), "missing WGSL kernel");

    let sae_path = root.join("games/clover_glen.sae");
    let sai_path = root.join("games/clover_glen.sai");
    assert!(fs::metadata(&sae_path).map(|m| m.len() > 1024).unwrap_or(false), "missing clover_glen.sae");
    assert!(fs::metadata(&sai_path).map(|m| m.len() > 1024).unwrap_or(false), "missing clover_glen.sai");

    for bmp in [
        "games/clover_glen_meadow.bmp",
        "games/clover_glen_dance.bmp",
        "games/clover_glen_door_open.bmp",
        "games/clover_glen_home_inside.bmp",
        "games/clover_glen_twilight.bmp",
    ] {
        let sz = fs::metadata(root.join(bmp)).map(|m| m.len()).unwrap_or(0);
        assert!(sz > 380_000, "missing/small rendered preview {}: {} bytes", bmp, sz);
    }

    let bin = env!("CARGO_BIN_EXE_sc_top_runs");
    let out = std::process::Command::new(bin)
        .current_dir(&root)
        .args(["--batch", "B:games/clover_glen.sc;; Y:curved(games/clover_glen.sc)"])
        .output()
        .expect("run sc_top_runs clover_glen");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{}", stdout);
    assert!(stdout.contains("0|B|OK|file=clover_glen.sc|"), "{}", stdout);
    assert!(stdout.contains("1|Y|CURVED|OK|file=clover_glen.sc|") && stdout.contains("tear_issues=0|clip_issues=0"), "{}", stdout);
}

#[test]
fn test_sc_top_runs_curved_fine_tuning_suite() {
    let root = std::path::PathBuf::from(ws_root());
    let bin = env!("CARGO_BIN_EXE_sc_top_runs");
    let out = std::process::Command::new(bin)
        .current_dir(&root)
        .args([
            "--batch",
            "Y:tune(games);; Y:bounds(games);; Y:perf(games);; Y:visual(games);; Y:tune(games/clover_glen.sc);; Y:visual(games/clover_glen_meadow.bmp)",
        ])
        .output()
        .expect("run sc_top_runs curved fine-tuning suite");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{}", stdout);
    assert!(stdout.contains("0|Y|TUNE|OK|target=games|passed="), "{}", stdout);
    assert!(stdout.contains("1|Y|BOUNDS|OK|target=games|passed="), "{}", stdout);
    assert!(stdout.contains("2|Y|PERF|OK|target=games|passed="), "{}", stdout);
    assert!(stdout.contains("3|Y|VISUAL|OK|target=games|") && stdout.contains("tears=0"), "{}", stdout);
    assert!(stdout.contains("4|Y|TUNE|OK|file=clover_glen.sc|"), "{}", stdout);
    assert!(stdout.contains("5|Y|VISUAL|OK|frame=clover_glen_meadow.bmp|") && stdout.contains("verdict=EXCELLENT"), "{}", stdout);
}

#[test]
fn test_big_calc_pro_polygonal_and_exclusive_media_stage() {
    let root = std::path::PathBuf::from(ws_root());
    let html = std::fs::read_to_string(root.join("examples/big_calc_pro.html")).expect("read big_calc_pro.html");
    assert!(!html.contains("fn === \"tri\""), "tri() must be removed");
    assert!(!html.contains("data-insert=\"tri(\""), "tri button must be removed");
    for pat in [
        "polyNumBig",
        "polyInvBig",
        "polyEncBig",
        "polyDecABBig",
        "polyHypConicFwd",
        "polyHypConicInv",
        "setActiveMediaMode",
        "mediaHooks.onGraph",
        "mediaHooks.onPicture",
        "mediaHooks.onSound",
        "data-media-view=\"graph\"",
        "data-media-view=\"picture\"",
        "data-media-view=\"sound\"",
    ] {
        assert!(html.contains(pat), "missing expected feature '{}' in big_calc_pro.html", pat);
    }
}

#[test]
fn test_tux_kart_again_build_smoke_and_curved_audit() {
    let root = std::path::PathBuf::from(ws_root());
    if !root.join("games/tux_kart_again.sc").is_file() {
        return;
    }
    for rel in [
        "games/tux_kart_again.sc",
        "games/tux_kart_again.exe",
        "games/tux_kart_again.sae",
        "games/tux_kart_again.sai",
        "games/tux_kart_again.wgsl",
    ] {
        let sz = std::fs::metadata(root.join(rel)).map(|m| m.len()).unwrap_or(0);
        assert!(sz > 512, "missing/small artifact {}: {} bytes", rel, sz);
    }
    for bmp in [
        "games/tux_kart_again_tollway.bmp",
        "games/tux_kart_again_snow.bmp",
        "games/tux_kart_again_sands.bmp",
        "games/tux_kart_again_cocoa.bmp",
        "games/tux_kart_again_paradiso.bmp",
        "games/tux_kart_again_star.bmp",
    ] {
        let sz = std::fs::metadata(root.join(bmp)).map(|m| m.len()).unwrap_or(0);
        assert!(sz > 380_000, "missing/small rendered preview {}: {} bytes", bmp, sz);
    }

    let bin = env!("CARGO_BIN_EXE_sc_top_runs");
    let out = std::process::Command::new(bin)
        .current_dir(&root)
        .args([
            "--batch",
            "Q:games/tux_kart_again.sc;; B:games/tux_kart_again.sc;; Y:curved(games/tux_kart_again.sc);; Y:tune(games/tux_kart_again.sc);; Y:visual(games/tux_kart_again_star.bmp)",
        ])
        .output()
        .expect("run sc_top_runs tux_kart_again");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{}", stdout);
    assert!(stdout.contains("0|Q|OK|file=tux_kart_again.sc|"), "{}", stdout);
    assert!(stdout.contains("1|B|OK|file=tux_kart_again.sc|"), "{}", stdout);
    assert!(stdout.contains("2|Y|CURVED|OK|file=tux_kart_again.sc|") && stdout.contains("tear_issues=0|clip_issues=0"), "{}", stdout);
    assert!(stdout.contains("3|Y|TUNE|OK|file=tux_kart_again.sc|score=100|grade=S|"), "{}", stdout);
    assert!(stdout.contains("4|Y|VISUAL|OK|frame=tux_kart_again_star.bmp|") && stdout.contains("verdict=EXCELLENT"), "{}", stdout);
}


#[test]
fn test_fractal_hyperfocal_adaptive_compression_suite() {
    let root = std::path::PathBuf::from(ws_root());
    let batch_out = std::process::Command::new(env!("CARGO_BIN_EXE_sc_top_runs"))
        .current_dir(&root)
        .args([
            "--batch",
            "L:fractal;; L:compress;; P:fractal(128,128,8,4);; P:hyperfocal(640,360,1.45,1.0);; P:adaptive(game,512);; P:adaptive(science,256);; P:adaptive(app,128);; P:schemes(sci_wave);; P:schemes(app_records);; P:proc(terrain,1024,1024,6);; P:bench;; P:dws(256,8,4);; P:novelty(64,6,3);; P:file(games);; P:file(examples/26_fractal_hyperfocal_compress.sc);; S:fractal_compress",
        ])
        .output()
        .expect("run sc_top_runs batch");
    assert!(
        batch_out.status.success(),
        "sc_top_runs stderr: {}",
        String::from_utf8_lossy(&batch_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&batch_out.stdout);
    assert!(stdout.contains("mod=std/fractal|count=21"), "{}", stdout);
    assert!(stdout.contains("mod=std/compress|count=38"), "{}", stdout);
    assert!(stdout.contains("|P|fractal|OK|"), "{}", stdout);
    assert!(stdout.contains("|P|hyperfocal|OK|"), "{}", stdout);
    assert!(stdout.contains("|P|adaptive|OK|"), "{}", stdout);
    assert!(stdout.contains("|P|schemes|OK|"), "{}", stdout);
    assert!(stdout.contains("lossless_ok=true"), "{}", stdout);
    assert!(stdout.contains("|P|proc|OK|"), "{}", stdout);
    assert!(stdout.contains("|P|bench|OK|"), "{}", stdout);
    assert!(stdout.contains("|P|dws|OK|"), "{}", stdout);
    assert!(stdout.contains("|P|novelty|OK|"), "{}", stdout);
    assert!(stdout.contains("|P|FILE|OK|"), "{}", stdout);
    assert!(stdout.contains("std/fractal"), "{}", stdout);

    let stackc_out = std::process::Command::new(sibling_bin_exe("stackc"))
        .current_dir(&root)
        .args(["run", "examples/26_fractal_hyperfocal_compress.sc"])
        .output()
        .expect("run stackc example 26");
    assert!(
        stackc_out.status.success(),
        "stackc stderr: {}",
        String::from_utf8_lossy(&stackc_out.stderr)
    );
    let ex_stdout = String::from_utf8_lossy(&stackc_out.stdout);
    assert!(ex_stdout.contains("FRACTAL_HYPERFOCAL_COMPRESS_OK"), "{}", ex_stdout);
    assert!(ex_stdout.contains("app_err=0"), "{}", ex_stdout);
    assert!(ex_stdout.contains("lz_ok=true"), "{}", ex_stdout);
    assert!(ex_stdout.contains("pinv=17"), "{}", ex_stdout);
}

#[test]
fn test_tracer_2035_curved_joypad_and_dws() {
    let root = std::path::PathBuf::from(ws_root());
    let src = std::fs::read_to_string(root.join("games/tracer_2035.sc")).expect("read tracer_2035.sc");
    assert!(src.contains("game_joy_connected(") && src.contains("game_joy_axis(") && src.contains("game_joy_buttons("));
    assert!(src.contains("dws_patch_pack") && src.contains("dws_patch_eval") && src.contains("novelty_amplitude_score"));
    assert!(src.contains("sector_name(") && src.contains("mode_name(") && src.contains("relic_u_at(") && src.contains("game_hud_circle("));

    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sc_top_runs"))
        .current_dir(&root)
        .args([
            "--batch",
            "B:games/tracer_2035.sc;; Y:curved(games/tracer_2035.sc);; Y:tune(games/tracer_2035.sc);; Y:bounds(games/tracer_2035.sc);; Y:perf(games/tracer_2035.sc);; P:file(games/tracer_2035.sc);; Y:visual(games/tracer2035_t0_homes.bmp)",
        ])
        .output()
        .expect("run sc_top_runs on tracer_2035");
    assert!(
        out.status.success(),
        "sc_top_runs stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("0|B|OK|file=tracer_2035.sc|"), "{}", stdout);
    assert!(stdout.contains("1|Y|CURVED|OK|file=tracer_2035.sc|") && stdout.contains("tear_issues=0|clip_issues=0"), "{}", stdout);
    assert!(stdout.contains("2|Y|TUNE|OK|file=tracer_2035.sc|score=100|grade=S|"), "{}", stdout);
    assert!(stdout.contains("3|Y|BOUNDS|OK|file=tracer_2035.sc|"), "{}", stdout);
    assert!(stdout.contains("4|Y|PERF|OK|file=tracer_2035.sc|"), "{}", stdout);
    assert!(stdout.contains("5|P|FILE|OK|score=100|tracer_2035.sc:game(") && stdout.contains("dws_div"), "{}", stdout);
    assert!(stdout.contains("6|Y|VISUAL|OK|frame=tracer2035_t0_homes.bmp|") && stdout.contains("verdict=EXCELLENT"), "{}", stdout);
}

#[test]
fn test_tracer_2035_standalone_sae_and_sai_execution() {
    let root = std::path::PathBuf::from(ws_root());
    let sae_path = root.join("games/tracer_2035.sae");
    let sai_path = root.join("games/tracer_2035.sai");
    let wgsl_path = root.join("games/tracer_2035.wgsl");

    assert!(!root.join("games/tracer_2035.exe").exists(), "unexpected standalone .exe for game");
    assert!(!root.join("games/tracer_2035.pdb").exists(), "unexpected .pdb for game");

    for p in [&sae_path, &sai_path, &wgsl_path] {
        let sz = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        assert!(sz > 1024, "missing or small artifact {:?}: {} bytes", p, sz);
    }

    let sae_str = sae_path.to_str().unwrap();
    let sai_str = sai_path.to_str().unwrap();
    assert!(stackc::sae::sc_sae_verify(sae_str), "SAE verify failed");
    let ins_sae = stackc::sae::sc_sae_inspect(sae_str);
    assert!(ins_sae.contains("\"valid\":true"), "{}", ins_sae);
    assert!(ins_sae.contains("\"version\":\"2.0\""), "{}", ins_sae);
    assert!(ins_sae.contains("\"icon\":\"proc:hover\""), "{}", ins_sae);
    assert!(ins_sae.contains("\"offline\":true"), "{}", ins_sae);
    assert!(ins_sae.contains("\"strict_files\":true"), "{}", ins_sae);

    assert!(stackc::sae::sc_sae_verify_sai(sai_str), "SAI verify failed");
    let ins_sai = stackc::sae::sc_sae_inspect_sai(sai_str);
    assert!(ins_sai.contains("\"valid\":true"), "{}", ins_sai);
    assert!(ins_sai.contains("\"format\":\"SAI1\""), "{}", ins_sai);
    assert!(ins_sai.contains("\"slug\":\"tracer_2035\""), "{}", ins_sai);

    let status_out = stackc::sae::sc_sae_exec_capture_sandboxed(sae_str, "safe_offline", "status", "");
    assert!(
        status_out.contains("\"app\":\"Tracer2035\"")
            && status_out.contains("\"version\":\"2.0\"")
            && status_out.contains("\"hover_wheelless\":true")
            && status_out.contains("\"offroad\":true")
            && status_out.contains("\"f11_fullscreen\":true"),
        "status output: {}",
        status_out
    );

    let inspect_out = stackc::sae::sc_sae_exec_capture_sandboxed(sae_str, "safe_offline", "inspect", "");
    assert!(
        inspect_out.contains("Grand Prix Cup") && inspect_out.contains("\"sae_offline\":true"),
        "inspect output: {}",
        inspect_out
    );

    let smoke_out = stackc::sae::sc_sae_exec_capture_sandboxed(sae_str, "safe_offline", "smoke", "");
    assert!(
        smoke_out.contains("JOURNEY_SELF_TEST=OK")
            && smoke_out.contains("OFFROAD_SELF_TEST=OK")
            && smoke_out.contains("F11_FULLSCREEN_READY=OK")
            && smoke_out.contains("CAMCTRL_SELF_TEST=OK")
            && smoke_out.contains("TRACER2035 SMOKE TEST OK"),
        "smoke output: {}",
        smoke_out
    );

    let uniq = format!(
        "tracer2035_sai_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let tmp_lib_dir = std::env::temp_dir().join(uniq);
    std::fs::create_dir_all(&tmp_lib_dir).expect("create temp lib dir");
    let lib_str = tmp_lib_dir.to_str().unwrap();

    let inst_res = stackc::sae::sc_sae_install_sai(sai_str, lib_str);
    assert!(inst_res.contains("\"ok\":true"), "install res: {}", inst_res);
    let installed_sae = tmp_lib_dir.join("tracer_2035.sae");
    assert!(installed_sae.is_file(), "installed sae missing: {:?}", installed_sae);

    let inst_status = stackc::sae::sc_sae_exec_capture_sandboxed(
        installed_sae.to_str().unwrap(),
        "safe_offline",
        "status",
        "",
    );
    assert!(inst_status.contains("\"version\":\"2.0\""), "installed status: {}", inst_status);

    let cli_out = std::process::Command::new(sibling_bin_exe("stackc"))
        .current_dir(&root)
        .args(["run-sae", "games/tracer_2035.sae", "--ai=status"])
        .output()
        .expect("run stackc run-sae");
    assert!(cli_out.status.success(), "{}", String::from_utf8_lossy(&cli_out.stderr));
    let cli_stdout = String::from_utf8_lossy(&cli_out.stdout);
    assert!(cli_stdout.contains("\"app\":\"Tracer2035\""), "{}", cli_stdout);

    let sc_out = std::process::Command::new(env!("CARGO_BIN_EXE_sc_top_runs"))
        .current_dir(&root)
        .args([
            "--batch",
            "A:audit(games);; A:inspect(games/tracer_2035.sae);; A:inspect(games/tracer_2035.sai);; A:exec(games/tracer_2035.sae,status)",
        ])
        .output()
        .expect("run sc_top_runs A: batch");
    assert!(sc_out.status.success(), "{}", String::from_utf8_lossy(&sc_out.stderr));
    let sc_stdout = String::from_utf8_lossy(&sc_out.stdout);
    assert!(
        sc_stdout.contains("0|A|AUDIT|OK|target=games|sae_ok=6/6|sai_ok=6/6|")
            && sc_stdout.contains("stray_exe_pdb=0") && sc_stdout.contains("bad=[]"),
        "{}",
        sc_stdout
    );
    assert!(sc_stdout.contains("1|A|INSPECT|OK|file=tracer_2035.sae|"), "{}", sc_stdout);
    assert!(sc_stdout.contains("2|A|INSPECT|OK|file=tracer_2035.sai|"), "{}", sc_stdout);
    assert!(sc_stdout.contains("3|A|EXEC|OK|file=tracer_2035.sae|cmd=status|"), "{}", sc_stdout);

    let _ = std::fs::remove_dir_all(&tmp_lib_dir);
}

#[test]
fn test_cafe_natter_3d_standalone_sae_and_sai() {
    let root = std::path::PathBuf::from(ws_root());
    let sae_path = root.join("examples/27_cafe_natter_3d.sae");
    let sai_path = root.join("examples/27_cafe_natter_3d.sai");
    let wgsl_path = root.join("examples/27_cafe_natter_3d.wgsl");

    assert!(!root.join("examples/27_cafe_natter_3d.exe").exists(), "unexpected .exe for cafe demo");
    assert!(!root.join("examples/27_cafe_natter_3d.pdb").exists(), "unexpected .pdb for cafe demo");

    for p in [&sae_path, &sai_path, &wgsl_path] {
        let sz = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        assert!(sz > 1024, "missing/small artifact {:?}: {} bytes", p, sz);
    }

    let sae_str = sae_path.to_str().unwrap();
    let sai_str = sai_path.to_str().unwrap();
    assert!(stackc::sae::sc_sae_verify(sae_str), "cafe SAE verify failed");
    assert!(stackc::sae::sc_sae_verify_sai(sai_str), "cafe SAI verify failed");
    let ins_sai = stackc::sae::sc_sae_inspect_sai(sai_str);
    assert!(ins_sai.contains("\"slug\":\"27_cafe_natter_3d\""), "{}", ins_sai);

    for (cmd, needle) in [
        ("status", "\"app\":\"CafeNatter3D\""),
        ("inspect", "\"Clara\",\"Maeve\""),
        ("smoke", "CAFE_NATTER_3D_SMOKE_OK"),
    ] {
        let out = std::process::Command::new(sibling_bin_exe("stackc"))
            .current_dir(&root)
            .args(["run-sae", "examples/27_cafe_natter_3d.sae", &format!("--ai={}", cmd)])
            .output()
            .expect("run cafe run-sae");
        assert!(out.status.success(), "{} stderr: {}", cmd, String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains(needle), "{} stdout: {}", cmd, stdout);
    }

    let uniq = format!(
        "cafe_sai_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let tmp_lib_dir = std::env::temp_dir().join(uniq);
    std::fs::create_dir_all(&tmp_lib_dir).expect("create temp dir");
    let inst_res = stackc::sae::sc_sae_install_sai(sai_str, tmp_lib_dir.to_str().unwrap());
    assert!(inst_res.contains("\"ok\":true"), "{}", inst_res);
    let installed_sae = tmp_lib_dir.join("27_cafe_natter_3d.sae");
    assert!(installed_sae.is_file(), "missing installed cafe .sae");
    let inst_status = stackc::sae::sc_sae_exec_capture_sandboxed(installed_sae.to_str().unwrap(), "safe_offline", "status", "");
    assert!(inst_status.contains("\"app\":\"CafeNatter3D\""), "{}", inst_status);
    let _ = std::fs::remove_dir_all(&tmp_lib_dir);

    let sc_out = std::process::Command::new(env!("CARGO_BIN_EXE_sc_top_runs"))
        .current_dir(&root)
        .args([
            "--batch",
            "A:inspect(examples/27_cafe_natter_3d.sae);; A:inspect(examples/27_cafe_natter_3d.sai);; Y:curved(examples/27_cafe_natter_3d.sc);; Y:tune(examples/27_cafe_natter_3d.sc);; Y:visual(examples/cafe_natter_f0_wide.bmp)",
        ])
        .output()
        .expect("run sc_top_runs on cafe");
    assert!(sc_out.status.success(), "{}", String::from_utf8_lossy(&sc_out.stderr));
    let sc_stdout = String::from_utf8_lossy(&sc_out.stdout);
    assert!(sc_stdout.contains("0|A|INSPECT|OK|file=27_cafe_natter_3d.sae|"), "{}", sc_stdout);
    assert!(sc_stdout.contains("1|A|INSPECT|OK|file=27_cafe_natter_3d.sai|"), "{}", sc_stdout);
    assert!(sc_stdout.contains("2|Y|CURVED|OK|file=27_cafe_natter_3d.sc|") && sc_stdout.contains("tear_issues=0|clip_issues=0"), "{}", sc_stdout);
    assert!(sc_stdout.contains("3|Y|TUNE|OK|file=27_cafe_natter_3d.sc|score=100|grade=S|"), "{}", sc_stdout);
    assert!(sc_stdout.contains("4|Y|VISUAL|OK|frame=cafe_natter_f0_wide.bmp|") && sc_stdout.contains("verdict=EXCELLENT"), "{}", sc_stdout);
}

#[test]
fn test_hyperfocal_play_3d_standalone_sae_and_sai() {
    let root = std::path::PathBuf::from(ws_root());
    let sae_path = root.join("examples/28_hyperfocal_play_3d.sae");
    let sai_path = root.join("examples/28_hyperfocal_play_3d.sai");
    let wgsl_path = root.join("examples/28_hyperfocal_play_3d.wgsl");

    assert!(!root.join("examples/28_hyperfocal_play_3d.exe").exists(), "unexpected .exe for hyperfocal demo");
    assert!(!root.join("examples/28_hyperfocal_play_3d.pdb").exists(), "unexpected .pdb for hyperfocal demo");

    for p in [&sae_path, &sai_path, &wgsl_path] {
        let sz = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        assert!(sz > 1024, "missing/small artifact {:?}: {} bytes", p, sz);
    }

    let sae_str = sae_path.to_str().unwrap();
    let sai_str = sai_path.to_str().unwrap();
    assert!(stackc::sae::sc_sae_verify(sae_str), "hyperfocal SAE verify failed");
    assert!(stackc::sae::sc_sae_verify_sai(sai_str), "hyperfocal SAI verify failed");
    let ins_sai = stackc::sae::sc_sae_inspect_sai(sai_str);
    assert!(ins_sai.contains("\"slug\":\"28_hyperfocal_play_3d\""), "{}", ins_sai);

    for (cmd, needle) in [
        ("status", "\"app\":\"HyperFocalPlay3D\""),
        ("inspect", "\"polynum_bijection\":true"),
        ("smoke", "HYPERFOCAL_PLAY_3D_SMOKE_OK"),
    ] {
        let out = std::process::Command::new(sibling_bin_exe("stackc"))
            .current_dir(&root)
            .args(["run-sae", "examples/28_hyperfocal_play_3d.sae", &format!("--ai={}", cmd)])
            .output()
            .expect("run hyperfocal run-sae");
        assert!(out.status.success(), "{} stderr: {}", cmd, String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains(needle), "{} stdout: {}", cmd, stdout);
    }

    let uniq = format!(
        "hyperfocal_sai_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let tmp_lib_dir = std::env::temp_dir().join(uniq);
    std::fs::create_dir_all(&tmp_lib_dir).expect("create temp dir");
    let inst_res = stackc::sae::sc_sae_install_sai(sai_str, tmp_lib_dir.to_str().unwrap());
    assert!(inst_res.contains("\"ok\":true"), "{}", inst_res);
    let installed_sae = tmp_lib_dir.join("28_hyperfocal_play_3d.sae");
    assert!(installed_sae.is_file(), "missing installed hyperfocal .sae");
    let inst_status = stackc::sae::sc_sae_exec_capture_sandboxed(installed_sae.to_str().unwrap(), "safe_offline", "status", "");
    assert!(inst_status.contains("\"app\":\"HyperFocalPlay3D\""), "{}", inst_status);
    let _ = std::fs::remove_dir_all(&tmp_lib_dir);

    let sc_out = std::process::Command::new(env!("CARGO_BIN_EXE_sc_top_runs"))
        .current_dir(&root)
        .args([
            "--batch",
            "A:inspect(examples/28_hyperfocal_play_3d.sae);; A:inspect(examples/28_hyperfocal_play_3d.sai);; Y:curved(examples/28_hyperfocal_play_3d.sc);; Y:tune(examples/28_hyperfocal_play_3d.sc);; Y:visual(examples/hyperfocal_play_f0_conic.bmp)",
        ])
        .output()
        .expect("run sc_top_runs on hyperfocal");
    assert!(sc_out.status.success(), "{}", String::from_utf8_lossy(&sc_out.stderr));
    let sc_stdout = String::from_utf8_lossy(&sc_out.stdout);
    assert!(sc_stdout.contains("0|A|INSPECT|OK|file=28_hyperfocal_play_3d.sae|"), "{}", sc_stdout);
    assert!(sc_stdout.contains("1|A|INSPECT|OK|file=28_hyperfocal_play_3d.sai|"), "{}", sc_stdout);
    assert!(sc_stdout.contains("2|Y|CURVED|OK|file=28_hyperfocal_play_3d.sc|") && sc_stdout.contains("tear_issues=0|clip_issues=0"), "{}", sc_stdout);
    assert!(sc_stdout.contains("3|Y|TUNE|OK|file=28_hyperfocal_play_3d.sc|score=100|grade=S|"), "{}", sc_stdout);
    assert!(sc_stdout.contains("4|Y|VISUAL|OK|frame=hyperfocal_play_f0_conic.bmp|") && sc_stdout.contains("verdict=EXCELLENT"), "{}", sc_stdout);
}

#[test]
fn test_glome_hyperfocal_3d_standalone_sae_and_sai() {
    let root = std::path::PathBuf::from(ws_root());
    let sae_path = root.join("examples/29_glome_hyperfocal_3d.sae");
    let sai_path = root.join("examples/29_glome_hyperfocal_3d.sai");
    let wgsl_path = root.join("examples/29_glome_hyperfocal_3d.wgsl");

    assert!(!root.join("examples/29_glome_hyperfocal_3d.exe").exists(), "unexpected .exe for glome demo");
    assert!(!root.join("examples/29_glome_hyperfocal_3d.pdb").exists(), "unexpected .pdb for glome demo");

    for p in [&sae_path, &sai_path, &wgsl_path] {
        let sz = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        assert!(sz > 1024, "missing/small artifact {:?}: {} bytes", p, sz);
    }

    let sae_str = sae_path.to_str().unwrap();
    let sai_str = sai_path.to_str().unwrap();
    assert!(stackc::sae::sc_sae_verify(sae_str), "glome SAE verify failed");
    assert!(stackc::sae::sc_sae_verify_sai(sai_str), "glome SAI verify failed");
    let ins_sai = stackc::sae::sc_sae_inspect_sai(sai_str);
    assert!(ins_sai.contains("\"slug\":\"29_glome_hyperfocal_3d\""), "{}", ins_sai);

    for (cmd, needle) in [
        ("status", "\"s3_glome\":true"),
        ("inspect", "\"s3_stereographic\",\"so4_isoclinic\",\"hopf_fibration\""),
        ("smoke", "GLOME_HYPERFOCAL_3D_SMOKE_OK"),
    ] {
        let out = std::process::Command::new(sibling_bin_exe("stackc"))
            .current_dir(&root)
            .args(["run-sae", "examples/29_glome_hyperfocal_3d.sae", &format!("--ai={}", cmd)])
            .output()
            .expect("run glome run-sae");
        assert!(out.status.success(), "{} stderr: {}", cmd, String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains(needle), "{} stdout: {}", cmd, stdout);
    }

    let uniq = format!(
        "glome_sai_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let tmp_lib_dir = std::env::temp_dir().join(uniq);
    std::fs::create_dir_all(&tmp_lib_dir).expect("create temp dir");
    let inst_res = stackc::sae::sc_sae_install_sai(sai_str, tmp_lib_dir.to_str().unwrap());
    assert!(inst_res.contains("\"ok\":true"), "{}", inst_res);
    let installed_sae = tmp_lib_dir.join("29_glome_hyperfocal_3d.sae");
    assert!(installed_sae.is_file(), "missing installed glome .sae");
    let inst_status = stackc::sae::sc_sae_exec_capture_sandboxed(installed_sae.to_str().unwrap(), "safe_offline", "status", "");
    assert!(inst_status.contains("\"app\":\"GlomeHyperFocal3D\""), "{}", inst_status);
    let _ = std::fs::remove_dir_all(&tmp_lib_dir);

    let sc_out = std::process::Command::new(env!("CARGO_BIN_EXE_sc_top_runs"))
        .current_dir(&root)
        .args([
            "--batch",
            "Y:glome(examples/29_glome_hyperfocal_3d.sc);; Y:glome(e=1.62,a=1.2,b=0.7,r=1.1);; A:inspect(examples/29_glome_hyperfocal_3d.sae);; A:inspect(examples/29_glome_hyperfocal_3d.sai);; Y:curved(examples/29_glome_hyperfocal_3d.sc);; Y:tune(examples/29_glome_hyperfocal_3d.sc);; Y:visual(examples/glome_hf_f0_hopf.bmp)",
        ])
        .output()
        .expect("run sc_top_runs on glome");
    assert!(sc_out.status.success(), "{}", String::from_utf8_lossy(&sc_out.stderr));
    let sc_stdout = String::from_utf8_lossy(&sc_out.stdout);
    assert!(sc_stdout.contains("0|Y|GLOME|OK|file=29_glome_hyperfocal_3d.sc|score=100|"), "{}", sc_stdout);
    assert!(sc_stdout.contains("1|Y|GLOME|OK|e=1.62|"), "{}", sc_stdout);
    assert!(sc_stdout.contains("2|A|INSPECT|OK|file=29_glome_hyperfocal_3d.sae|"), "{}", sc_stdout);
    assert!(sc_stdout.contains("3|A|INSPECT|OK|file=29_glome_hyperfocal_3d.sai|"), "{}", sc_stdout);
    assert!(sc_stdout.contains("4|Y|CURVED|OK|file=29_glome_hyperfocal_3d.sc|") && sc_stdout.contains("tear_issues=0|clip_issues=0"), "{}", sc_stdout);
    assert!(sc_stdout.contains("5|Y|TUNE|OK|file=29_glome_hyperfocal_3d.sc|score=100|grade=S|"), "{}", sc_stdout);
    assert!(sc_stdout.contains("6|Y|VISUAL|OK|frame=glome_hf_f0_hopf.bmp|") && sc_stdout.contains("verdict=EXCELLENT"), "{}", sc_stdout);
}

#[test]
fn test_hyperfocal_3d4d_lighting_and_compiler_optimizations() {
    let root = std::path::PathBuf::from(ws_root());

    // Verify new 3D/4D optimizer strength reductions & Pythagorean fold produce exact results cleanly
    let code = r#"
@mem(2MB); @cache(16KB); @call(16KB, mode: bitframe, stride: 4);
fn main() -> i64 {
  f_x = 0.64;
  f_y = 4.0;
  f_p15 = pow(f_x, 1.5);
  f_p5 = pow(f_x, 5.0);
  f_div = 2.0 / sqrt(f_y);
  f_trig = cos(f_x) * cos(f_x) + sin(f_x) * sin(f_x);
  print(int(floor((f_p15 + f_p5 + f_div + f_trig) * 1000.0 + 0.5)));
  return 0;
}
"#;
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sc_top_runs"))
        .current_dir(&root)
        .args([
            "--batch",
            &format!(
                "R:{};; Y:hf_study(r=2.5,e=1.45);; Y:light_opt(examples/29_glome_hyperfocal_3d.sc);; Y:light_opt(examples/28_hyperfocal_play_3d.sc);; O:examples/29_glome_hyperfocal_3d.sc;; Q:examples/29_glome_hyperfocal_3d.sc",
                code.replace('\n', " ")
            ),
        ])
        .output()
        .expect("run sc_top_runs lighting & opt check");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    // 0.64^1.5 (0.512) + 0.64^5 (0.107374) + 2/sqrt(4) (1.0) + 1.0 = 2.619374 -> 2619
    assert!(stdout.contains("0|R|OK|out=2619|ret=0|"), "{}", stdout);
    assert!(stdout.contains("1|Y|HF_STUDY|OK|r=2.50|e=1.45|gain_h2=2.42x|gain_h3=5.86x|"), "{}", stdout);
    assert!(stdout.contains("2|Y|LIGHT_OPT|OK|score=100|29_glome_hyperfocal_3d.sc"), "{}", stdout);
    assert!(stdout.contains("3|Y|LIGHT_OPT|OK|score=100|28_hyperfocal_play_3d.sc"), "{}", stdout);
    assert!(stdout.contains("4|O|OK|file=29_glome_hyperfocal_3d.sc|"), "{}", stdout);
    assert!(stdout.contains("5|Q|OK|file=29_glome_hyperfocal_3d.sc|") && stdout.contains("errs=0|warns=0|"), "{}", stdout);
}

#[test]
fn test_total_audit_optimizer_identities_and_sae_hygiene() {
    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let root = ws_root();

    let batch = concat!(
        "R:fn main() -> i64 { ",
        "f_a = 3.5; f_b = 4.5; f_c = 0.75; ",
        "v_n = normalize(normalize(vec3(3.0, 0.0, 4.0))); ",
        "f_m = mix(f_a, f_a, 0.35); ",
        "f_ab = abs(-f_b); ",
        "f_cl = clamp(clamp(f_c, 0.0, 1.0), 0.0, 1.0); ",
        "f_f0 = fma(f_a, 0.0, 7.0); ",
        "f_f1 = fma(f_a, 1.0, 2.0); ",
        "f_f2 = fma(f_a, f_b, 0.0); ",
        "f_sum = v_n.x * 100.0 + v_n.z * 100.0 + f_m * 100.0 + f_ab * 100.0 + f_cl * 100.0 + f_f0 * 100.0 + f_f1 * 100.0 + f_f2 * 100.0; ",
        "print(\"ID_SUM=\"); print(int(floor(f_sum + 0.5))); return 0; };; ",
        "A:audit(all);; ",
        "Y:tune(games);; ",
        "Y:camctrl(games);; ",
        "Y:tune(examples/13_orbital_pbr_lab.sc);; ",
        "Q:examples/29_glome_hyperfocal_3d.sc"
    );

    let out = std::process::Command::new(sc_runs_exe)
        .current_dir(root)
        .arg("--batch")
        .arg(batch)
        .output()
        .expect("run sc_top_runs total audit test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr={}\nstdout={}", stderr, stdout);

    assert!(stdout.contains("0|R|OK|out=ID_SUM=\\n3840|"), "{}", stdout);
    assert!(
        stdout.contains("1|A|AUDIT|OK|target=all|")
            && stdout.contains("stray_exe_pdb=0") && stdout.contains("bad=[]"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("2|Y|TUNE|OK|target=games|passed=5/5|avg_score=100.0|min_score=100|"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("3|Y|CAMCTRL|OK|target=games|passed=5/5|avg_score=100.0|"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("4|Y|TUNE|OK|file=13_orbital_pbr_lab.sc|")
            && stdout.contains("|grade=S|"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("5|Q|OK|file=29_glome_hyperfocal_3d.sc|")
            && stdout.contains("errs=0|warns=0|"),
        "{}",
        stdout
    );
}

#[test]
fn test_hyperfocal_tspline_convergence_and_full_codebase_audit() {
    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let root = std::path::Path::new(ws_root());

    let html_path = root.join("examples/hyperfocal_tspline_lab.html");
    let html = std::fs::read_to_string(&html_path).expect("read hyperfocal_tspline_lab.html");
    assert!(
        html.contains("tsplineHyperfocalWeights")
            && html.contains("tsplineHyperfocalPatch")
            && html.contains("data-shape=\"5\"")
            && html.contains("Clifford"),
        "missing required Hyper-Focal T-Spline features in HTML lab"
    );

    let batch = concat!(
        "L:tspline;; ",
        "Y:hftspline(e=1.35,f=1.45,tj=0.5,u=0.35);; ",
        "R:include \"std/tspline\" as ts; fn main() -> i64 { ",
        "v_w = ts.tspline_hyperfocal_weights(in 0.35, in 1.35, in 1.45, in 0.50); ",
        "w_ev = ts.tspline_hyperfocal_eval3(in vec3(-1.0, 0.0, 0.0), in vec3(-0.3, 0.8, 0.5), in vec3(0.4, -0.5, 0.8), in vec3(1.2, 0.2, 0.0), in 0.35, in 1.35, in 1.45, in 0.50); ",
        "w_tn = ts.tspline_hyperfocal_tangent3(in vec3(-1.0, 0.0, 0.0), in vec3(-0.3, 0.8, 0.5), in vec3(0.4, -0.5, 0.8), in vec3(1.2, 0.2, 0.0), in 0.35, in 1.35, in 1.45, in 0.50); ",
        "w_sh = ts.tspline_hyperfocal_shape3(in 0.35, in 0.55, in 3, in 1.35, in 1.45, in 0.50, in 0.45); ",
        "f_sd = ts.tspline_hyperfocal_sdf(in vec3(0.9, 0.0, 0.0), in 1.35, in 1.45, in 0.50, in 1.0); ",
        "i_pou = int(floor((v_w.x + v_w.y + v_w.z + v_w.w) * 10000.0 + 0.5)); ",
        "print(\"HFT_OK=\"); print(i_pou); ",
        "if length(w_ev) <= 0.0 || abs(length(w_tn) - 1.0) > 1e-5 || length(w_sh) <= 0.01 || abs(f_sd) > 10.0 { return 1; } ",
        "return 0; };; ",
        "Y:hftspline(games);; ",
        "Y:hftspline(examples);; ",
        "Y:sync_audit(all);; ",
        "A:audit(all);; ",
        "Q:examples/21_hyperbolic_focal_lab.sc;; ",
        "Y:tune(games);; ",
        "Y:camctrl(games)"
    );

    let out = std::process::Command::new(sc_runs_exe)
        .current_dir(root)
        .arg("--batch")
        .arg(batch)
        .output()
        .expect("run sc_top_runs hftspline audit batch");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr={}\nstdout={}", stderr, stdout);

    assert!(
        stdout.contains("0|L|tspline|mod=std/tspline|count=55|")
            && stdout.contains("tspline_hyperfocal_weights")
            && stdout.contains("tspline_hyperfocal_sdf")
            && stdout.contains("tspline_hyperfocal_collar_blend")
            && stdout.contains("tspline_hyperfocal_join_normal"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("1|Y|HFTSPLINE|OK|") && stdout.contains("pou_err=0.00e0|"),
        "{}",
        stdout
    );
    assert!(stdout.contains("2|R|OK|out=HFT_OK=\\n10000|"), "{}", stdout);
    assert!(
        stdout.contains("3|Y|HFTSPLINE|OK|target=games|clean=5/5|avg_score=100.0|"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("4|Y|HFTSPLINE|OK|target=examples|clean=5/5|avg_score=100.0|"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("5|Y|SYNC_AUDIT|OK|target=all|checked=23|synced=23/23|gaps=[]"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("6|A|AUDIT|OK|target=all|sae_ok=25/25|sai_ok=25/25|")
            && stdout.contains("stray_exe_pdb=0") && stdout.contains("bad=[]"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("7|Q|OK|file=21_hyperbolic_focal_lab.sc|")
            && stdout.contains("errs=0|warns=0|"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("8|Y|TUNE|OK|target=games|passed=5/5|avg_score=100.0|min_score=100|"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("9|Y|CAMCTRL|OK|target=games|passed=5/5|avg_score=100.0|"),
        "{}",
        stdout
    );
}


#[test]
fn test_sc_top_runs_camctrl_and_character_physics_alignment() {
    let root = std::path::PathBuf::from(ws_root());
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sc_top_runs"))
        .current_dir(&root)
        .args([
            "--batch",
            "L:engine3d;; Y:camctrl(games);; Y:cammath(60,60,1,0)",
        ])
        .output()
        .expect("run sc_top_runs camctrl audit");
    assert!(
        out.status.success(),
        "sc_top_runs stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("mod=std/engine3d|count=33"), "{}", stdout);
    assert!(stdout.contains("cam_basis_right") && stdout.contains("cam_relative_move_xz") && stdout.contains("steer_yaw_step"), "{}", stdout);
    assert!(stdout.contains("1|Y|CAMCTRL|OK|target=games|passed=5/5|avg_score=100.0|"), "{}", stdout);
    assert!(stdout.contains("right_dot=1.000") && stdout.contains("steer_dot=1.000") && stdout.contains("nose_dot=1.000"), "{}", stdout);
}

#[test]
fn test_tracer_2036_multifocal_hyperfocal_tspline_racer() {
    let root = std::path::PathBuf::from(ws_root());
    assert!(root.join("games/tracer_2036.sc").exists(), "missing games/tracer_2036.sc");
    assert!(root.join("games/tracer_2036.sae").exists(), "missing games/tracer_2036.sae");
    assert!(root.join("games/tracer_2036.sai").exists(), "missing games/tracer_2036.sai");
    assert!(root.join("games/tracer_2036.wgsl").exists(), "missing games/tracer_2036.wgsl");
    assert!(!root.join("games/tracer_2036.exe").exists(), "must not emit tracer_2036.exe");
    assert!(!root.join("games/tracer_2036.pdb").exists(), "must not emit tracer_2036.pdb");

    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sc_top_runs"))
        .current_dir(&root)
        .args([
            "--batch",
            "Q:games/tracer_2036.sc;; Y:multifocal(e1=0.65,e2=1.00,e3=1.65,k=-0.85,f=1.35);; Y:multifocal(games/tracer_2036.sc);; Y:light_opt(games/tracer_2036.sc);; Y:hftspline(games);; Y:curved(games);; Y:camctrl(games);; Y:tune(games);; A:exec(games/tracer_2036.sae,status);; A:exec(games/tracer_2036.sae,smoke)",
        ])
        .output()
        .expect("run sc_top_runs tracer_2036 audit");
    assert!(
        out.status.success(),
        "sc_top_runs stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("0|Q|OK|file=tracer_2036.sc|") && stdout.contains("errs=0|warns=0|"), "{}", stdout);
    assert!(stdout.contains("1|Y|MULTIFOCAL|OK|") && stdout.contains("pou_err=0.00e0|") && stdout.contains("|regimes=3|"), "{}", stdout);
    assert!(stdout.contains("2|Y|MULTIFOCAL|OK|file=tracer_2036.sc|score=100|poles=Y|geodesic=Y|hft=Y|mobius=Y|lit=Y|cam=Y|phys=Y|sae=Y|notes=clean"), "{}", stdout);
    assert!(stdout.contains("3|Y|LIGHT_OPT|OK|score=100|tracer_2036.sc[100|"), "{}", stdout);
    assert!(stdout.contains("4|Y|HFTSPLINE|OK|target=games|clean=5/5|avg_score=100.0|") && stdout.contains("tracer_2036.sc[100|"), "{}", stdout);
    assert!(stdout.contains("5|Y|CURVED|OK|target=games|mode=curved|files=5|clean=5/5|total_tear=0|total_clip=0|rt_sync=OK|") && stdout.contains("tracer_2036.sc:OK(t=0/c=0)"), "{}", stdout);
    assert!(stdout.contains("6|Y|CAMCTRL|OK|target=games|passed=5/5|avg_score=100.0|") && stdout.contains("tracer_2036.sc[100/OK|"), "{}", stdout);
    assert!(stdout.contains("7|Y|TUNE|OK|target=games|passed=5/5|avg_score=100.0|min_score=100|") && stdout.contains("tracer_2036.sc[100/S|"), "{}", stdout);
    assert!(stdout.contains("8|A|EXEC|OK|file=tracer_2036.sae|cmd=status|"), "{}", stdout);
    assert!(
        stdout.contains("9|A|EXEC|OK|file=tracer_2036.sae|cmd=smoke|")
            && stdout.contains("MULTIFOCAL_AUDIT=OK"),
        "{}",
        stdout
    );

    let sae_out = std::process::Command::new(sibling_bin_exe("stackc"))
        .current_dir(&root)
        .args(["run-sae", "games/tracer_2036.sae", "--ai=smoke"])
        .output()
        .expect("run tracer_2036.sae --ai=smoke");
    assert!(
        sae_out.status.success(),
        "sae smoke stderr: {}",
        String::from_utf8_lossy(&sae_out.stderr)
    );
    let sae_stdout = String::from_utf8_lossy(&sae_out.stdout);
    assert!(
        sae_stdout.contains("MULTIFOCAL_AUDIT=OK")
            && sae_stdout.contains("JOURNEY_SELF_TEST=OK")
            && sae_stdout.contains("CAMCTRL_SELF_TEST=OK")
            && sae_stdout.contains("TRACER2036 SMOKE TEST OK"),
        "{}",
        sae_stdout
    );
}

#[test]
fn test_tracer_2035_html_single_file_port_and_audit() {
    let root = std::path::PathBuf::from(ws_root());
    let html_path = root.join("games/tracer_2035.html");
    assert!(html_path.exists(), "missing games/tracer_2035.html");
    assert!(!root.join("games/tracer_2035.exe").exists(), "must not emit tracer_2035.exe");
    assert!(!root.join("games/tracer_2035.pdb").exists(), "must not emit tracer_2035.pdb");

    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sc_top_runs"))
        .current_dir(&root)
        .args([
            "--batch",
            "Y:html_audit(games/tracer_2035.html);; A:audit(games);; Y:hftspline(games);; Y:sync_audit(all)",
        ])
        .output()
        .expect("run sc_top_runs html audit");
    assert!(
        out.status.success(),
        "sc_top_runs stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("0|Y|HTML_AUDIT|OK|file=tracer_2035.html|score=100|")
            && stdout.contains("|offline=Y|fallback=Y|inputs=Y|a11y=Y|perf=Y|fidelity=Y|syntax=Y|notes=clean"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("1|A|AUDIT|OK|target=games|sae_ok=6/6|sai_ok=6/6|")
            && stdout.contains("stray_exe_pdb=0") && stdout.contains("bad=[]"),
        "{}",
        stdout
    );
    assert!(stdout.contains("2|Y|HFTSPLINE|OK|target=games|clean=5/5|avg_score=100.0|"), "{}", stdout);
    assert!(stdout.contains("3|Y|SYNC_AUDIT|OK|target=all|checked=23|synced=23/23|gaps=[]"), "{}", stdout);
}

#[test]
fn test_hyperfocal_tspline_demoscene_html_audit() {
    let root = std::path::PathBuf::from(ws_root());
    let html_path = root.join("examples/hyperfocal_tspline_demoscene.html");
    assert!(html_path.exists(), "missing examples/hyperfocal_tspline_demoscene.html");

    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sc_top_runs"))
        .current_dir(&root)
        .args([
            "--batch",
            "Y:html_audit(examples/hyperfocal_tspline_demoscene.html);; Y:html_audit(games/tracer_2035.html);; A:audit(all)",
        ])
        .output()
        .expect("run sc_top_runs demoscene html audit");
    assert!(
        out.status.success(),
        "sc_top_runs stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("0|Y|HTML_AUDIT|OK|file=hyperfocal_tspline_demoscene.html|score=100|")
            && stdout.contains("|offline=Y|fallback=Y|inputs=Y|a11y=Y|perf=Y|fidelity=Y|syntax=Y|notes=clean"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("1|Y|HTML_AUDIT|OK|file=tracer_2035.html|score=100|"),
        "{}",
        stdout
    );
    assert!(stdout.contains("2|A|AUDIT|OK|target=all|") && stdout.contains("stray_exe_pdb=0") && stdout.contains("bad=[]"), "{}", stdout);
}

#[test]
fn test_hyperfocal_head_teapot_studio_html_audit() {
    let root = std::path::PathBuf::from(ws_root());
    let html_path = root.join("examples/hyperfocal_head_teapot_studio.html");
    assert!(html_path.exists(), "missing examples/hyperfocal_head_teapot_studio.html");

    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sc_top_runs"))
        .current_dir(&root)
        .args([
            "--batch",
            "Y:html_audit(examples/hyperfocal_head_teapot_studio.html);; Y:html_audit(examples/hyperfocal_tspline_demoscene.html);; Y:html_audit(games/tracer_2035.html);; A:audit(all)",
        ])
        .output()
        .expect("run sc_top_runs head_teapot html audit");
    assert!(
        out.status.success(),
        "sc_top_runs stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("0|Y|HTML_AUDIT|OK|file=hyperfocal_head_teapot_studio.html|score=100|")
            && stdout.contains("|offline=Y|fallback=Y|inputs=Y|a11y=Y|perf=Y|fidelity=Y|syntax=Y|notes=clean"),
        "{}",
        stdout
    );
    assert!(stdout.contains("1|Y|HTML_AUDIT|OK|file=hyperfocal_tspline_demoscene.html|score=100|"), "{}", stdout);
    assert!(stdout.contains("2|Y|HTML_AUDIT|OK|file=tracer_2035.html|score=100|"), "{}", stdout);
    assert!(stdout.contains("3|A|AUDIT|OK|target=all|") && stdout.contains("stray_exe_pdb=0") && stdout.contains("bad=[]"), "{}", stdout);
}

#[test]
fn test_poly_voice_head_anim_and_hyperfocal_audio_audit() {
    let root = std::path::PathBuf::from(ws_root());
    let src = r#"@app(name: "PolyVoiceDspAudit", version: "1.0", kind: "science");
@sandbox(offline, strict_files);
@mem(2MB);
@cache(16KB);
@call(16KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack dsp_buf(256KB, cache: 8KB, pack: bit);

include "std/polynum" as pn;
include "std/dsp" as dsp;

@components {
  pn: +[poly_hyp_focal_sides, poly_hyp_fwd_confocal];
  dsp: +[dsp_poly_voice_pack, dsp_poly_voice_unpack_a, dsp_poly_voice_unpack_b, dsp_hyperfocal_formant_warp, dsp_lf_solve_alpha, dsp_hyperfocal_glottal_sample, dsp_lf_glottal_deriv, dsp_biquad_bandpass_list, dsp_klatt_resonator_list, dsp_klatt_antiresonator_list, dsp_klatt_cascade5_voice, dsp_allpass_phase_disperse_list, dsp_vocal_soft_comp_list, dsp_klatt_dual_nasal_list, dsp_subglottal_chest_list];
}

fn main() -> i64 {
  i_s = pn.poly_hyp_focal_sides(in 64, in 64, in 1.25);
  i_n_glot = dsp.dsp_poly_voice_pack(in i_s, in 124.0, in 16.9, in 80.0, in 200.0, in 13.5, in 20.5, in 64);
  i_n_timb = dsp.dsp_poly_voice_pack(in i_s, in 2520.0, in 7.5, in 1750.0, in 3150.0, in 3.5, in 13.5, in 64);
  f_f0 = dsp.dsp_poly_voice_unpack_a(in i_s, in i_n_glot, in 80.0, in 200.0, in 64);
  f_lvt = dsp.dsp_poly_voice_unpack_b(in i_s, in i_n_glot, in 13.5, in 20.5, in 64);
  f_f3 = dsp.dsp_poly_voice_unpack_a(in i_s, in i_n_timb, in 1750.0, in 3150.0, in 64);
  f_q = dsp.dsp_poly_voice_unpack_b(in i_s, in i_n_timb, in 3.5, in 13.5, in 64);
  i_n_vow = dsp.dsp_poly_voice_pack(in i_s, in 620.0, in 1280.0, in 240.0, in 840.0, in 700.0, in 2350.0, in 64);
  p_warp = dsp.dsp_hyperfocal_formant_warp(in i_s, in i_n_vow, in 1.25, in 1.55);
  p_cf = pn.poly_hyp_fwd_confocal(in i_s, in i_n_glot, in 1.25, in 1.55);

  l_sig[32] @stack(dsp_buf) = [];
  l_out[32] @stack(dsp_buf) = [];
  l_klatt[32] @stack(dsp_buf) = [];
  l_zero[32] @stack(dsp_buf) = [];
  l_casc[32] @stack(dsp_buf) = [];
  l_ap[32] @stack(dsp_buf) = [];
  l_comp[32] @stack(dsp_buf) = [];
  l_nas[32] @stack(dsp_buf) = [];
  l_sg[32] @stack(dsp_buf) = [];
  i_i = 0;
  f_alpha = dsp.dsp_lf_solve_alpha(in 0.58, in 0.026);
  f_lf_sample = dsp.dsp_lf_glottal_deriv(in 0.56, in 0.58, in 0.026, in 1.25);
  f_dc_sum = 0.0;
  for i_i in 0..64 {
    f_dc_sum = f_dc_sum + dsp.dsp_lf_glottal_deriv(in (float(i_i) + 0.5) / 64.0, in 0.58, in 0.026, in 1.25);
  }
  for i_i in 0..32 {
    f_g = dsp.dsp_hyperfocal_glottal_sample(in float(i_i) / 32.0, in 1.25, in 1.55, in 0.72);
    l_sig.push(f_g);
  }
  dsp.dsp_biquad_bandpass_list(in l_sig, in 620.0, in 48000.0, in f_q, out l_out);
  dsp.dsp_klatt_resonator_list(in l_sig, in 740.0, in 85.0, in 48000.0, out l_klatt);
  dsp.dsp_klatt_antiresonator_list(in l_klatt, in 1050.0, in 180.0, in 48000.0, out l_zero);
  dsp.dsp_klatt_cascade5_voice(in l_sig, in 740.0, in 1220.0, in 2520.0, in f_q, in 48000.0, out l_casc);
  dsp.dsp_allpass_phase_disperse_list(in l_sig, in 1350.0, in 650.0, in 48000.0, out l_ap);
  dsp.dsp_vocal_soft_comp_list(in l_casc, in 0.22, in 48000.0, out l_comp);
  dsp.dsp_klatt_dual_nasal_list(in l_sig, in 265.0, in 1120.0, in 48000.0, out l_nas);
  dsp.dsp_subglottal_chest_list(in l_sig, in 1380.0, in 185.0, in 48000.0, out l_sg);

  if i_s == 4 && i_n_glot == 1569 && i_n_timb == 2376 && f_f0 > 120.0 && f_lvt > 16.0 && f_f3 > 2500.0 && p_warp.x > 400.0 && p_warp.y > 900.0 && l_out.len() == 32 && l_klatt.len() == 32 && l_zero.len() == 32 && l_casc.len() == 32 && l_ap.len() == 32 && l_comp.len() == 32 && l_nas.len() == 32 && l_sg.len() == 32 && f_alpha > 1.0 && f_alpha < 2.8 && f_lf_sample < 0.0 && abs(f_dc_sum / 64.0) < 0.03 && p_cf.y > 0.0 {
    print("POLY_VOICE_DSP_OK");
  }
  return 0;
}
"#;
    let out_dir = root.join("target/test_poly_voice_audio");
    std::fs::create_dir_all(&out_dir).expect("create test output dir");
    let sc_path = out_dir.join("poly_voice_test.sc");
    std::fs::write(&sc_path, src).expect("write test .sc");

    let run_out = std::process::Command::new(sibling_bin_exe("stackc"))
        .current_dir(&root)
        .args(["run", sc_path.to_str().unwrap()])
        .output()
        .expect("run stackc on poly_voice_test.sc");
    let stdout_sc = String::from_utf8_lossy(&run_out.stdout);
    assert!(
        run_out.status.success() && stdout_sc.contains("POLY_VOICE_DSP_OK"),
        "stackc run failed: status={:?} stdout={} stderr={}",
        run_out.status,
        stdout_sc,
        String::from_utf8_lossy(&run_out.stderr)
    );

    let sc_runs = std::process::Command::new(env!("CARGO_BIN_EXE_sc_top_runs"))
        .current_dir(&root)
        .args([
            "--batch",
            "Y:poly_voice(all);; Y:poly_voice(e=1.60,f=2.00,f0=112,lvt=18.2);; Y:head_anim(examples/hyperfocal_head_teapot_studio.html);; Y:html_audit(examples/hyperfocal_head_teapot_studio.html)",
        ])
        .output()
        .expect("run sc_top_runs poly_voice + head_anim");
    assert!(sc_runs.status.success(), "sc_top_runs stderr: {}", String::from_utf8_lossy(&sc_runs.stderr));
    let stdout = String::from_utf8_lossy(&sc_runs.stdout);
    assert!(stdout.contains("0|Y|POLY_VOICE|OK|") && stdout.contains("rt_err=0|") && stdout.contains("sync_ms=") && stdout.contains("hnr_db=") && stdout.contains("plosives=4|") && stdout.contains("lf_tilt_db=") && stdout.contains("nasal_zero=Y|f2_bal_db=") && stdout.contains("lf_dc=") && stdout.contains("h1_h2_db="), "{}", stdout);
    assert!(stdout.contains("1|Y|POLY_VOICE|OK|") && stdout.contains("rt_err=0|"), "{}", stdout);
    assert!(stdout.contains("2|Y|HEAD_ANIM|OK|file=hyperfocal_head_teapot_studio.html|score=100|") && stdout.contains("rmb_only=Y|poly2to1=Y|tunable=Y|hf_audio=Y|gpu_rig=Y|voice_sync=Y|mouth_rig=Y|notes=clean"), "{}", stdout);
    assert!(stdout.contains("3|Y|HTML_AUDIT|OK|file=hyperfocal_head_teapot_studio.html|score=100|") && stdout.contains("notes=clean"), "{}", stdout);
}

#[test]
fn test_hyperfocal_tspline_multimesh_join_and_shading_opt() {
    let root = std::path::PathBuf::from(ws_root());
    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let studio_html = root.join("examples/hyperfocal_tspline_join_studio.html");
    assert!(studio_html.exists(), "missing examples/hyperfocal_tspline_join_studio.html");

    let batch = concat!(
        "L:tspline;; ",
        "L:lighting;; ",
        "Y:hfjoin(e=1.35,f=1.45,tj=0.50,flare=0.65,fillet=0.28,r_host=0.85,r_child=0.24,angle=45,rings=24);; ",
        "Y:hfjoin(e=1.80,f=2.00,tj=0.75,flare=0.85,fillet=0.35,r_host=0.75,r_child=0.22,angle=25,rings=32);; ",
        "Y:light_opt(rough=0.35,curv=1.8,focus=1.45,seam=0.5,ecc=1.35);; ",
        "R:include \"std/tspline\" as ts; include \"std/lighting\" as lt; fn main() -> i64 { ",
        "v_cb0 = ts.tspline_hyperfocal_collar_blend(in 0.0, in 1.35, in 1.45); ",
        "v_cb1 = ts.tspline_hyperfocal_collar_blend(in 1.0, in 1.35, in 1.45); ",
        "w_tan = normalize(vec3(1.0, 0.3, 0.4)); ",
        "w_bn = ts.tspline_hyperfocal_frame_transport(in vec3(0.0, 1.0, 0.0), in w_tan); ",
        "w_fp = ts.tspline_hyperfocal_join_foot(in vec3(0.0, 0.0, 0.85), in vec3(1.0, 0.0, 0.0), in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.0, 1.0), in 0.16, in 0.12, in 1.15, in 0.52); ",
        "w_fn = ts.tspline_hyperfocal_join_foot_normal(in vec3(1.0, 0.0, 0.0), in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.0, 1.0), in 0.16, in 0.12, in 1.15, in 0.52); ",
        "w_jp0 = ts.tspline_hyperfocal_join_pos(in w_fp, in vec3(-0.2, 0.0, 0.0), in vec3(0.0, 0.25, 1.22), in vec3(0.0, 0.15, 0.25), in 0.0, in 1.35, in 1.45, in 0.9); ",
        "w_jn0 = ts.tspline_hyperfocal_join_normal(in w_fn, in vec3(0.4, 0.2, 0.9), in 0.0, in 1.35, in 1.45); ",
        "f_raa = lt.pbr_curvature_roughness_aa(in 0.35, in 1.8, in 1.35); ",
        "f_ao = lt.ao_hyperfocal_seam_fillet(in 0.5, in 1.8, in 1.45, in 1.0); ",
        "w_sh = lt.pbr_hyperfocal_join_shade(in w_jn0, in vec3(0.0, 0.3, 0.95), in vec3(0.5, 0.7, 0.5), in vec3(0.7, 0.35, 0.2), in vec3(0.85, 0.8, 0.75), in 0.5, in 0.35, in 1.8, in 1.45, in vec3(2.2, 2.1, 1.9), in vec3(0.5, 0.7, 0.9), in vec3(0.2, 0.18, 0.16)); ",
        "if abs(v_cb0.x) > 1e-9 || abs(v_cb1.x - 1.0) > 1e-9 || abs(dot(w_bn, w_tan)) > 1e-6 || length(w_jp0 - w_fp) > 1e-7 || abs(dot(w_jn0, w_fn) - 1.0) > 1e-7 || f_raa < 0.35 || f_ao <= 0.35 || w_sh.x <= 0.0 { return 1; } ",
        "print(\"HFJOIN_VM_OK\"); return 0; };; ",
        "Y:hfjoin(examples/hyperfocal_tspline_join_studio.html);; ",
        "Y:light_opt(examples/hyperfocal_tspline_join_studio.html);; ",
        "Y:html_audit(examples/hyperfocal_tspline_join_studio.html);; ",
        "S:hfjoin"
    );

    let out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", batch])
        .output()
        .expect("run sc_top_runs hfjoin batch");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr={}\nstdout={}", stderr, stdout);

    assert!(stdout.contains("0|L|tspline|mod=std/tspline|count=55|") && stdout.contains("tspline_hyperfocal_join_pos"), "{}", stdout);
    assert!(stdout.contains("1|L|lighting|mod=std/lighting|count=29|") && stdout.contains("pbr_hyperfocal_join_shade"), "{}", stdout);
    assert!(stdout.contains("2|Y|HFJOIN|OK|g0_gap=0.00e0|g1_deg=0.000|") && stdout.contains("pou_err=0.00e0|") && stdout.contains("energy_ok=Y"), "{}", stdout);
    assert!(stdout.contains("3|Y|HFJOIN|OK|g0_gap=0.00e0|g1_deg=0.000|") && !stdout.contains("min_jac=-"), "{}", stdout);
    assert!(stdout.contains("4|Y|LIGHT_OPT|OK|mode=oracle|") && stdout.contains("branchless=Y|warp_eff=1.00"), "{}", stdout);
    assert!(stdout.contains("5|R|OK|out=HFJOIN_VM_OK|ret=0|"), "{}", stdout);
    assert!(stdout.contains("6|Y|HFJOIN|OK|file=hyperfocal_tspline_join_studio.html|score=100|") && stdout.contains("notes=clean"), "{}", stdout);
    assert!(stdout.contains("7|Y|LIGHT_OPT|OK|score=100|hyperfocal_tspline_join_studio.html["), "{}", stdout);
    assert!(stdout.contains("8|Y|HTML_AUDIT|OK|file=hyperfocal_tspline_join_studio.html|score=100|") && stdout.contains("notes=clean"), "{}", stdout);
    assert!(stdout.contains("9|S|hfjoin|") && stdout.contains("tspline_hyperfocal_join_normal"), "{}", stdout);
}

#[test]
fn test_hyperfocal_tspline_all_joins_fragments_sheets_waves() {
    let root = std::path::PathBuf::from(ws_root());
    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let studio_html = root.join("examples/hyperfocal_tspline_join_studio.html");
    assert!(studio_html.exists(), "missing examples/hyperfocal_tspline_join_studio.html");

    let batch = concat!(
        "L:tspline;; ",
        "L:lighting;; ",
        "Y:hfjoin(mode=all,e=1.35,f=1.45,tj=0.50,flare=0.65,fillet=0.28,r_host=0.85,r_child=0.24,angle=45,rings=24);; ",
        "Y:hfdyn(e=1.35,f=1.45,dt=0.008,stiff=18.0,bend=3.5,damp=0.985,k=6.0,disp=0.08,za=1.0,zb=1.6,sep=0.25,res=24);; ",
        "R:include \"std/tspline\" as ts; include \"std/lighting\" as lt; fn main() -> i64 { ",
        "w_br = ts.tspline_hyperfocal_bridge_eval(in vec3(-1.0, 0.0, 0.0), in vec3(0.5, 0.8, 0.0), in vec3(1.0, 0.0, 0.0), in vec3(0.5, -0.8, 0.0), in 0.0, in 1.35, in 1.45, in 0.3); ",
        "w_st = ts.tspline_hyperfocal_star_blend(in vec3(1.0, 0.0, 0.0), in vec3(0.0, 0.0, 1.0), in vec3(-1.0, 0.0, -1.0), in 0.33, in 0.33, in 1.35, in 1.45, in 5.0); ",
        "w_ss = ts.tspline_hyperfocal_sheet_seam(in vec3(0.0, 0.0, 0.0), in vec3(0.0, 1.0, 0.0), in vec3(0.2, 0.0, 0.0), in vec3(0.0, 1.0, 0.0), in 0.0, in 0.25, in 1.35, in 1.45); ",
        "w_sb = ts.tspline_hyperfocal_sheet_body_root(in vec3(0.0, 0.5, 0.0), in vec3(0.0, 1.0, 0.0), in vec3(1.0, 0.0, 0.0), in vec3(0.4, 0.4, 0.0), in 0.0, in 1.35, in 1.45, in 0.6); ",
        "w_fg = ts.tspline_hyperfocal_fragment_eval(in vec3(0.4, 0.6, 0.2), in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.0, 0.0), in 0.0, in 0.35, in 1.35, in 1.45, in 0.5); ",
        "w_bv = ts.tspline_hyperfocal_fragment_bevel(in vec3(0.4, 0.6, 0.2), in vec3(0.0, 1.0, 0.0), in 1.0, in 0.04, in 0.25); ",
        "w_sd = ts.tspline_hyperfocal_sheet_step(in vec3(0.5, 0.5, 0.0), in vec3(0.49, 0.5, 0.0), in vec3(0.0, -0.02, 0.0), in vec3(1.0, 0.1, 0.0), in vec3(0.0, 1.0, 0.0), in 18.0, in 3.5, in 0.985, in 0.008); ",
        "f_sn = ts.tspline_hyperfocal_sheet_strain(in vec3(0.0, 0.0, 0.0), in vec3(1.0, 0.0, 0.0), in 1.0, in 1.35, in 1.45); ",
        "v_wv = ts.tspline_hyperfocal_wave_eval(in 0.4, in 0.6, in 0.5, in 1.35, in 1.45, in 0.18, in 6.0, in 0.08); ",
        "p_wc = ts.tspline_hyperfocal_wave_couple(in 1.0, in 1.0, in 1.6, in 0.0, in 0.0); ",
        "f_flux = abs(p_wc.y * p_wc.y + (1.6 / 1.0) * p_wc.x * p_wc.x - 1.0); ",
        "w_fb = lt.pbr_fragment_bevel_shade(in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.3, 0.95), in vec3(0.4, 0.8, 0.4), in vec3(0.6, 0.7, 0.8), in vec3(0.95, 0.9, 0.85), in 0.8, in 0.28, in 1.4, in 1.35); ",
        "w_ws = lt.pbr_wave_sheet_sheen(in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.3, 0.95), in vec3(0.4, 0.8, 0.4), in vec3(0.25, 0.55, 0.8), in v_wv.w, in 0.22, in 1.45, in 0.55); ",
        "if length(w_br - vec3(-1.0, 0.0, 0.0)) > 1e-7 || length(w_st) <= 0.0 || length(w_ss) > 1e-7 || length(w_sb - vec3(0.0, 0.5, 0.0)) > 1e-7 || length(w_fg - vec3(0.4, 0.6, 0.2)) > 1e-7 || length(w_bv - vec3(0.4, 0.6, 0.2)) > 1e-7 || length(w_sd) <= 0.0 || f_sn > 1e-9 || f_flux > 1e-12 || w_fb.x <= 0.0 || w_ws.z <= 0.0 { return 1; } ",
        "print(\"HFDYN_VM_OK\"); return 0; };; ",
        "Y:hfdyn(examples/hyperfocal_tspline_join_studio.html);; ",
        "Y:hfjoin(examples/hyperfocal_tspline_join_studio.html);; ",
        "Y:light_opt(examples/hyperfocal_tspline_join_studio.html);; ",
        "Y:html_audit(examples/hyperfocal_tspline_join_studio.html);; ",
        "S:hfdyn"
    );

    let out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", batch])
        .output()
        .expect("run sc_top_runs all-joins & dynamics batch");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr={}\nstdout={}", stderr, stdout);

    assert!(stdout.contains("0|L|tspline|mod=std/tspline|count=55|") && stdout.contains("tspline_hyperfocal_wave_couple"), "{}", stdout);
    assert!(stdout.contains("1|L|lighting|mod=std/lighting|count=29|") && stdout.contains("pbr_wave_sheet_sheen"), "{}", stdout);
    assert!(stdout.contains("2|Y|HFJOIN|OK|mode=all|forms=6/6|max_g0=0.00e0|max_g1=0.000|") && stdout.contains("energy_ok=Y"), "{}", stdout);
    assert!(stdout.contains("3|Y|HFDYN|OK|") && stdout.contains("energy_stable=Y|seal_g0=0.00e0|") && stdout.contains("flux_err=0.00e0|") && stdout.contains("warp_eff=1.00"), "{}", stdout);
    assert!(stdout.contains("4|R|OK|out=HFDYN_VM_OK|ret=0|"), "{}", stdout);
    assert!(stdout.contains("5|Y|HFDYN|OK|file=hyperfocal_tspline_join_studio.html|score=100|") && stdout.contains("notes=clean"), "{}", stdout);
    assert!(stdout.contains("6|Y|HFJOIN|OK|file=hyperfocal_tspline_join_studio.html|score=100|") && stdout.contains("notes=clean"), "{}", stdout);
    assert!(stdout.contains("7|Y|LIGHT_OPT|OK|score=100|hyperfocal_tspline_join_studio.html["), "{}", stdout);
    assert!(stdout.contains("8|Y|HTML_AUDIT|OK|file=hyperfocal_tspline_join_studio.html|score=100|") && stdout.contains("notes=clean"), "{}", stdout);
    assert!(stdout.contains("9|S|hfdyn|") && stdout.contains("tspline_hyperfocal_wave_eval"), "{}", stdout);
}

#[test]
fn test_all_games_upgraded_hfjoin_hfdyn_light_opt() {
    use std::process::{Command, Stdio};
    use std::io::Write;
    let bin = env!("CARGO_BIN_EXE_sc_top_runs");
    let mut child = Command::new(bin)
        .arg("--stdin")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sc_top_runs --stdin");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        writeln!(stdin, "Y:hfjoin(games)").unwrap();
        writeln!(stdin, "Y:hfdyn(games)").unwrap();
        writeln!(stdin, "Y:light_opt(all)").unwrap();
        writeln!(stdin, "Y:hftspline(all)").unwrap();
        writeln!(stdin, "Y:perf(games)").unwrap();
        writeln!(stdin, "Y:html_audit(games/tracer_2035.html)").unwrap();
        writeln!(stdin, "Y:hfjoin(games/tracer_2035.html)").unwrap();
        writeln!(stdin, "Y:hfdyn(games/tracer_2035.html)").unwrap();
        writeln!(stdin, "Y:light_opt(games/tracer_2035.html)").unwrap();
        writeln!(stdin, "Y:sync_audit(all)").unwrap();
        writeln!(stdin, "A:audit(all)").unwrap();
    }
    let out = child.wait_with_output().expect("wait sc_top_runs");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("0|Y|HFJOIN|SUMMARY|scope=games|clean=5/5|avg_score=100.0|overall=PASS"), "{}", stdout);
    assert!(stdout.contains("1|Y|HFDYN|SUMMARY|scope=games|clean=5/5|avg_score=100.0|overall=PASS"), "{}", stdout);
    assert!(stdout.contains("2|Y|LIGHT_OPT|OK|target=all|clean=10/10|avg_score=100.0|"), "{}", stdout);
    assert!(stdout.contains("3|Y|HFTSPLINE|OK|target=all|clean=10/10|avg_score=100.0|"), "{}", stdout);
    assert!(stdout.contains("4|Y|PERF|OK|target=games|passed=5/5|avg_score=100.0|"), "{}", stdout);
    assert!(stdout.contains("5|Y|HTML_AUDIT|OK|file=tracer_2035.html|score=100|") && stdout.contains("notes=clean"), "{}", stdout);
    assert!(stdout.contains("6|Y|HFJOIN|OK|file=tracer_2035.html|score=100|collar=Y|foot=Y|bishop=Y|weld=Y|shade_opt=Y|notes=clean"), "{}", stdout);
    assert!(stdout.contains("7|Y|HFDYN|OK|file=tracer_2035.html|score=100|frag=Y|sheet=Y|wave=Y|joins6=Y|shade=Y|notes=clean"), "{}", stdout);
    assert!(stdout.contains("8|Y|LIGHT_OPT|OK|score=100|tracer_2035.html["), "{}", stdout);
    assert!(stdout.contains("9|Y|SYNC_AUDIT|OK|target=all|checked=23|synced=23/23|gaps=[]"), "{}", stdout);
    assert!(stdout.contains("10|A|AUDIT|OK|target=all|sae_ok=25/25|sai_ok=25/25|") && stdout.contains("stray_exe_pdb=0") && stdout.contains("bad=[]"), "{}", stdout);
}

#[test]
fn test_hyperfocal_tspline_mesh_subdivision_and_body_teapot_studio() {
    let root = std::path::PathBuf::from(ws_root());
    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let studio_html = root.join("examples/hyperfocal_head_teapot_studio.html");
    assert!(studio_html.exists(), "missing examples/hyperfocal_head_teapot_studio.html");

    let batch = concat!(
        "L:tspline;; ",
        "L:lighting;; ",
        "Y:hfsubdiv(e=1.25,f=1.55,levels=2,val=5,crease=0.35);; ",
        "Y:hfsubdiv(games);; ",
        "R:include \"std/tspline\" as ts; include \"std/lighting\" as lt; fn main() -> i64 { ",
        "f_k = ts.tspline_hyperfocal_subdiv_refine_knot(in -0.5, in 0.5, in 1.25, in 1.55); ",
        "w_fp = ts.tspline_hyperfocal_subdiv_face_pt(in vec3(0.0, 0.0, 0.0), in vec3(1.0, 0.0, 0.0), in vec3(1.0, 1.0, 0.0), in vec3(0.0, 1.0, 0.0), in 1.25, in 1.55); ",
        "w_ep = ts.tspline_hyperfocal_subdiv_edge_pt(in vec3(0.0, 0.0, 0.0), in vec3(1.0, 0.0, 0.0), in w_fp, in vec3(0.5, -0.5, 0.0), in 0.35, in 1.25, in 1.55); ",
        "w_vp = ts.tspline_hyperfocal_subdiv_vert_pt(in vec3(0.0, 0.0, 0.0), in w_fp, in w_ep, in 5.0, in 0.35, in 1.25, in 1.55); ",
        "w_lp = ts.tspline_hyperfocal_subdiv_limit_pos(in w_vp, in w_fp, in w_ep, in 5.0, in 1.25, in 1.55); ",
        "w_ln = ts.tspline_hyperfocal_subdiv_limit_normal(in vec3(1.0, 0.0, 0.0), in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.0, 1.0), in 0.25); ",
        "w_tj = ts.tspline_hyperfocal_subdiv_tjunc_stitch(in vec3(0.0, 0.0, 0.0), in vec3(1.0, 0.0, 0.0), in w_ep, in 0.5, in 1.25, in 1.55); ",
        "f_lod = ts.tspline_hyperfocal_subdiv_lod_level(in 1.4, in 2.2, in 1.25, in 1.55, in 2.0); ",
        "f_raa = lt.pbr_subdiv_crease_aa(in 0.28, in 1.4, in f_lod, in 0.35, in 1.25); ",
        "w_sh = lt.pbr_subdiv_limit_shade(in w_ln, in vec3(0.0, 0.2, 0.98), in vec3(0.4, 0.8, 0.4), in vec3(0.75, 0.65, 0.55), in 0.28, in 1.4, in f_lod, in 0.35, in 1.55, in vec3(1.5, 1.4, 1.3), in vec3(0.2, 0.25, 0.35), in vec3(0.08, 0.07, 0.06)); ",
        "if f_k <= -0.5 || f_k >= 0.5 || length(w_fp) <= 0.0 || length(w_lp) <= 0.0 || length(w_tj) <= 0.0 || f_lod < 0.0 || f_raa < 0.04 || w_sh.x <= 0.0 { return 1; } ",
        "print(\"HFSUBDIV_VM_OK\"); return 0; };; ",
        "S:hfsubdiv;; ",
        "Y:html_audit(examples/hyperfocal_head_teapot_studio.html);; ",
        "Y:head_anim(examples/hyperfocal_head_teapot_studio.html);; ",
        "Y:hfsubdiv(examples/hyperfocal_head_teapot_studio.html);; ",
        "Y:hfjoin(examples/hyperfocal_head_teapot_studio.html);; ",
        "Y:light_opt(examples/hyperfocal_head_teapot_studio.html)"
    );

    let out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", batch])
        .output()
        .expect("run sc_top_runs mesh subdivision & studio batch");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr={}\nstdout={}", stderr, stdout);

    assert!(stdout.contains("0|L|tspline|mod=std/tspline|count=55|") && stdout.contains("tspline_hyperfocal_subdiv_face_pt") && stdout.contains("tspline_hyperfocal_subdiv_limit_pos") && stdout.contains("tspline_hyperfocal_subdiv_tjunc_stitch"), "{}", stdout);
    assert!(stdout.contains("1|L|lighting|mod=std/lighting|count=29|") && stdout.contains("pbr_subdiv_crease_aa") && stdout.contains("pbr_subdiv_limit_shade"), "{}", stdout);
    assert!(stdout.contains("2|Y|HFSUBDIV|OK|levels=2|val=5|pou_err=0.00e0|") && stdout.contains("crack_g0=0.00e0|star_g1_deg=0.000|") && stdout.contains("warp_eff=1.00"), "{}", stdout);
    assert!(stdout.contains("3|Y|HFSUBDIV|SUMMARY|scope=games|clean=5/5|avg_score=100.0|overall=PASS"), "{}", stdout);
    assert!(stdout.contains("4|R|OK|out=HFSUBDIV_VM_OK|ret=0|"), "{}", stdout);
    assert!(stdout.contains("5|S|hfsubdiv|") && stdout.contains("tspline_hyperfocal_subdiv_limit_pos"), "{}", stdout);
    assert!(stdout.contains("6|Y|HTML_AUDIT|OK|file=hyperfocal_head_teapot_studio.html|score=100|") && stdout.contains("notes=clean"), "{}", stdout);
    assert!(stdout.contains("7|Y|HEAD_ANIM|OK|file=hyperfocal_head_teapot_studio.html|score=100|") && stdout.contains("notes=clean"), "{}", stdout);
    assert!(stdout.contains("8|Y|HFSUBDIV|OK|file=hyperfocal_head_teapot_studio.html|score=100|cc=Y|limit=Y|tjunc=Y|lod=Y|crease_aa=Y|notes=clean"), "{}", stdout);
    assert!(stdout.contains("9|Y|HFJOIN|OK|file=hyperfocal_head_teapot_studio.html|score=100|collar=Y|foot=Y|bishop=Y|weld=Y|shade_opt=Y|notes=clean"), "{}", stdout);
    assert!(stdout.contains("10|Y|LIGHT_OPT|OK|score=100|hyperfocal_head_teapot_studio.html["), "{}", stdout);
}

#[test]
fn test_hyperfocal_head_teapot_studio_standalone_exe() {
    let root = std::path::PathBuf::from(ws_root());
    assert!(
        root.join("hyperfocal_head_teapot_studio.exe").exists(),
        "missing root hyperfocal_head_teapot_studio.exe"
    );
    let studio_exe = sibling_bin_exe("hyperfocal_head_teapot_studio");
    let out = std::process::Command::new(studio_exe)
        .current_dir(&root)
        .args(["--smoke-test"])
        .output()
        .expect("run hyperfocal_head_teapot_studio --smoke-test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr={}\nstdout={}", stderr, stdout);
    assert!(
        stdout.contains("HYPERFOCAL_STUDIO_EXE_SMOKE_OK|")
            && stdout.contains("|body_tris=198372/256756/325108|teapot_tris=6416/25664/91904|")
            && stdout.contains("|poly_err=0"),
        "unexpected smoke output: {}",
        stdout
    );

    let pou = stackc::hyperfocal::compute_pou_error(1.25, 1.55);
    assert!(pou < 1e-12, "pou_err={:e}", pou);
    let (wav, env) = stackc::hf_voice_audio::synth_klatt_lf_wav(1569, 2376, 1.25, 1.55, 0);
    assert!(wav.len() > 44 && &wav[0..4] == b"RIFF" && &wav[8..12] == b"WAVE", "invalid wav");
    assert!(!env.is_empty() && env.iter().copied().fold(0.0_f32, f32::max) > 0.5, "empty sync env");
}

#[test]
fn test_hyperfocal_head_teapot_studio_sae_container() {
    let root = std::path::PathBuf::from(ws_root());
    let sae_path = root.join("examples/hyperfocal_head_teapot_studio.sae");
    let sai_path = root.join("examples/hyperfocal_head_teapot_studio.sai");
    assert!(sae_path.exists(), "missing examples/hyperfocal_head_teapot_studio.sae");
    assert!(sai_path.exists(), "missing examples/hyperfocal_head_teapot_studio.sai");

    let sae_str = sae_path.to_string_lossy().to_string();
    let sai_str = sai_path.to_string_lossy().to_string();
    assert!(stackc::sae::sc_sae_verify(&sae_str), "SAE verification failed");
    assert!(stackc::sae::sc_sae_verify_sai(&sai_str), "SAI verification failed");

    // Verify SLZ1 round-trip on synthetic RLE/mixed buffers and the real native binary.
    let mut synth = vec![0u8; 4096];
    for (i, b) in synth.iter_mut().enumerate() {
        *b = if i < 1500 {
            0x00
        } else if i < 2200 {
            0xAA
        } else {
            ((i * 37 + (i >> 3)) & 0xFF) as u8
        };
    }
    let synth_comp = stackc::sae::sc_sae_rt::lzss_compress(&synth);
    assert!(synth_comp.len() < synth.len(), "expected synthetic buffer compression");
    let synth_dec = stackc::sae::sc_sae_rt::lzss_decompress(
        &synth_comp,
        stackc::sae::sc_sae_rt::SAE_MAX_PAYLOAD_BYTES,
    )
    .expect("decompress synthetic buffer");
    assert_eq!(synth_dec, synth, "SLZ1 synthetic round-trip mismatch");

    let exe_bytes = std::fs::read(sibling_bin_exe("hyperfocal_head_teapot_studio"))
        .expect("read studio exe bytes");
    let exe_comp = stackc::sae::sc_sae_rt::lzss_compress(&exe_bytes);
    assert!(exe_comp.len() < exe_bytes.len(), "expected exe compression");
    let exe_dec = stackc::sae::sc_sae_rt::lzss_decompress(
        &exe_comp,
        stackc::sae::sc_sae_rt::SAE_MAX_PAYLOAD_BYTES,
    )
    .expect("decompress exe bytes");
    assert_eq!(exe_dec, exe_bytes, "SLZ1 exe binary round-trip mismatch");

    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let batch = concat!(
        "A:inspect(examples/hyperfocal_head_teapot_studio.sae);; ",
        "A:inspect(examples/hyperfocal_head_teapot_studio.sai);; ",
        "A:exec(examples/hyperfocal_head_teapot_studio.sae,status);; ",
        "A:exec(examples/hyperfocal_head_teapot_studio.sae,inspect);; ",
        "A:exec(examples/hyperfocal_head_teapot_studio.sae,smoke);; ",
        "A:exec(examples/hyperfocal_head_teapot_studio.sae,ui_test);; ",
        "A:audit(all)"
    );
    let out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", batch])
        .output()
        .expect("run sc_top_runs SAE studio batch");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr={}\nstdout={}", stderr, stdout);
    assert!(stdout.contains("0|A|INSPECT|OK|file=hyperfocal_head_teapot_studio.sae|fmt=SAE1|valid=true|"), "{}", stdout);
    assert!(stdout.contains("1|A|INSPECT|OK|file=hyperfocal_head_teapot_studio.sai|fmt=SAI1|valid=true|"), "{}", stdout);
    assert!(stdout.contains("2|A|EXEC|OK|file=hyperfocal_head_teapot_studio.sae|cmd=status|") && stdout.contains("\"app\":\"HyperFocalHeadTeapotStudio\""), "{}", stdout);
    assert!(stdout.contains("3|A|EXEC|OK|file=hyperfocal_head_teapot_studio.sae|cmd=inspect|") && stdout.contains("\"teapot_tris\":[6416,25664,91904]"), "{}", stdout);
    assert!(stdout.contains("4|A|EXEC|OK|file=hyperfocal_head_teapot_studio.sae|cmd=smoke|") && stdout.contains("HYPERFOCAL_STUDIO_EXE_SMOKE_OK"), "{}", stdout);
    assert!(stdout.contains("5|A|EXEC|OK|file=hyperfocal_head_teapot_studio.sae|cmd=ui_test|") && stdout.contains("HYPERFOCAL_STUDIO_UI_TEST_OK"), "{}", stdout);
    assert!(stdout.contains("6|A|AUDIT|OK|target=all|sae_ok=25/25|sai_ok=25/25|") && stdout.contains("stray_exe_pdb=0") && stdout.contains("bad=[]"), "{}", stdout);

    let stackc_exe = sibling_bin_exe("stackc");
    let full_inspect = std::process::Command::new(stackc_exe)
        .current_dir(&root)
        .args(["run-sae", "examples/hyperfocal_head_teapot_studio.sae", "--ai=inspect"])
        .output()
        .expect("run stackc run-sae --ai=inspect");
    assert!(full_inspect.status.success(), "stderr={}", String::from_utf8_lossy(&full_inspect.stderr));
    let full_inspect_out = String::from_utf8_lossy(&full_inspect.stdout);
    assert!(
        full_inspect_out.contains("catmull_clark_hyperfocal_cc")
            && full_inspect_out.contains("\"poly_numeral\":true"),
        "{}",
        full_inspect_out
    );
}

#[test]
fn test_solis_drift_ecstatica_hyperfocal_sae() {
    let root = std::path::PathBuf::from(ws_root());
    let sae_path = root.join("games/solis_drift.sae");
    let sai_path = root.join("games/solis_drift.sai");
    assert!(sae_path.exists(), "missing games/solis_drift.sae");
    assert!(sai_path.exists(), "missing games/solis_drift.sai");
    assert!(root.join("games/solis_drift_morning.bmp").exists(), "missing morning preview bmp");
    assert!(root.join("games/solis_drift_twilight.bmp").exists(), "missing twilight preview bmp");

    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let batch = concat!(
        "A:inspect(games/solis_drift.sae);; ",
        "A:inspect(games/solis_drift.sai);; ",
        "A:exec(games/solis_drift.sae,status);; ",
        "A:exec(games/solis_drift.sae,inspect);; ",
        "A:exec(games/solis_drift.sae,smoke);; ",
        "A:exec(games/solis_drift.sae,ui_test);; ",
        "A:exec(games/solis_drift.sae,bench);; ",
        "Y:ecstatica(audit);; ",
        "Y:visual(games/solis_drift_morning.bmp);; ",
        "Y:visual(games/solis_drift_twilight.bmp);; ",
        "A:audit(all);; ",
        "Y:hfpart(audit);; ",
        "Y:ecstatica(deep)"
    );
    let out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", batch])
        .output()
        .expect("run sc_top_runs Solis Drift batch");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr={}\nstdout={}", stderr, stdout);
    assert!(stdout.contains("0|A|INSPECT|OK|file=solis_drift.sae|fmt=SAE1|valid=true|"), "{}", stdout);
    assert!(stdout.contains("1|A|INSPECT|OK|file=solis_drift.sai|fmt=SAI1|valid=true|"), "{}", stdout);
    assert!(stdout.contains("2|A|EXEC|OK|file=solis_drift.sae|cmd=status|") && stdout.contains("\"app\":\"SolisDrift\"") && stdout.contains("\"version\":\"12.0\"") && stdout.contains("\"far_dist\":4800"), "{}", stdout);
    assert!(stdout.contains("3|A|EXEC|OK|file=solis_drift.sae|cmd=inspect|") && stdout.contains("\"engine\":\"EcstaticaHF\"") && stdout.contains("\"hf_suite\":\"v15\"") && stdout.contains("\"far_dist\":4800"), "{}", stdout);
    assert!(stdout.contains("4|A|EXEC|OK|file=solis_drift.sae|cmd=smoke|") && stdout.contains("SOLIS_DRIFT_SMOKE_OK") && stdout.contains("far_dist=4800"), "{}", stdout);
    assert!(stdout.contains("5|A|EXEC|OK|file=solis_drift.sae|cmd=ui_test|") && stdout.contains("SOLIS_DRIFT_UI_TEST_OK"), "{}", stdout);
    assert!(stdout.contains("6|A|EXEC|OK|file=solis_drift.sae|cmd=bench|") && stdout.contains("SOLIS_DRIFT_BENCH_OK") && stdout.contains("far_dist=4800"), "{}", stdout);
    assert!(stdout.contains("Y[7]:ecstatica(audit)|OK|") && stdout.contains("track_ok=true") && stdout.contains("far=4800") && stdout.contains("mountain_ok=true") && stdout.contains("view_ok=true") && stdout.contains("fullview_ok=true") && stdout.contains("swar_bt_ok=true") && stdout.contains("sim_ok=true") && stdout.contains("phys_ok=true") && stdout.contains("clip_ok=true") && stdout.contains("part_ok=true") && stdout.contains("rivals_ok=true") && stdout.contains("plume_ok=true") && stdout.contains("sky_ok=true") && stdout.contains("road_ok=true") && stdout.contains("hair_ok=true") && stdout.contains("exhaust_ok=true") && stdout.contains("hf_opt_ok=true"), "{}", stdout);
    assert!(stdout.contains("8|Y|VISUAL|OK|frame=solis_drift_morning.bmp|") && stdout.contains("verdict=EXCELLENT"), "{}", stdout);
    assert!(stdout.contains("9|Y|VISUAL|OK|frame=solis_drift_twilight.bmp|") && stdout.contains("verdict=EXCELLENT"), "{}", stdout);
    assert!(stdout.contains("10|A|AUDIT|OK|target=all|sae_ok=25/25|sai_ok=25/25|") && stdout.contains("stray_exe_pdb=0") && stdout.contains("bad=[]"), "{}", stdout);
    assert!(stdout.contains("11|Y|HFPART|OK|mode=audit|"), "{}", stdout);
    assert!(stdout.contains("Y[12]:ecstatica(deep)|OK|") && stdout.contains("track_ok=true") && stdout.contains("far=4800") && stdout.contains("mountain_ok=true") && stdout.contains("view_ok=true") && stdout.contains("fullview_ok=true") && stdout.contains("swar_bt_ok=true") && stdout.contains("phys_ok=true") && stdout.contains("clip_ok=true") && stdout.contains("rivals_ok=true") && stdout.contains("plume_ok=true") && stdout.contains("sky_ok=true") && stdout.contains("road_ok=true") && stdout.contains("hair_ok=true") && stdout.contains("exhaust_ok=true") && stdout.contains("hf_opt_ok=true") && stdout.contains("g_lat=") && stdout.contains("downf=") && stdout.contains("mood_scores=["), "{}", stdout);

    // Direct GameState unit assertions for boost pads, slipstream drafting & race ranking
    let mut pad_g = stackc::solis_world::GameState::new(0, 0);
    assert!(pad_g.track.nodes.len() == 384 && pad_g.track.total_len >= 1500.0, "len={}", pad_g.track.total_len);
    pad_g.kart_s = stackc::ecstatica_engine::BOOST_PAD_S[0] - 0.004;
    pad_g.kart_lat = 0.0;
    for _ in 0..16 {
        pad_g.step(0.016, stackc::solis_world::InputState { throttle: 1.0, brake: 0.0, steer: 0.0, boost: false, drift: false });
    }
    assert!(pad_g.pad_boost_timer > 0.0 && (1..=4).contains(&pad_g.race_pos), "pad_boost={} pos={}", pad_g.pad_boost_timer, pad_g.race_pos);

    let mut draft_g = stackc::solis_world::GameState::new(0, 0);
    let d_gap = 12.0 / draft_g.track.total_len.max(100.0);
    draft_g.kart_s = (draft_g.companions[0].0 - d_gap).rem_euclid(1.0);
    draft_g.kart_lat = draft_g.companions[0].1;
    for _ in 0..12 {
        draft_g.step(0.016, stackc::solis_world::InputState { throttle: 1.0, brake: 0.0, steer: 0.0, boost: false, drift: false });
    }
    assert!(draft_g.is_drafting && draft_g.draft_intensity > 0.25, "draft={} intensity={}", draft_g.is_drafting, draft_g.draft_intensity);

    // Direct v6.0 unit assertions: curb bounce collision, kart-to-kart 3D separation, crest hover-jump airtime, camera clip guard & hyper-focal helpers
    let mut curb_g = stackc::solis_world::GameState::new(0, 0);
    let mut hit_curb = false;
    for _ in 0..120 {
        curb_g.step(0.016, stackc::solis_world::InputState { throttle: 1.0, brake: 0.0, steer: 1.0, boost: false, drift: false });
        if curb_g.just_hit_curb {
            hit_curb = true;
            break;
        }
    }
    let (curb_nd, _) = curb_g.track.sample(curb_g.kart_s);
    assert!(hit_curb && curb_g.kart_lat.abs() <= (curb_nd.half_w - 0.68) && curb_g.lat_vel < 0.5, "hit={} lat={} v={}", hit_curb, curb_g.kart_lat, curb_g.lat_vel);

    let mut bump_g = stackc::solis_world::GameState::new(0, 0);
    bump_g.kart_s = bump_g.companions[0].0;
    bump_g.kart_lat = bump_g.companions[0].1 + 0.25;
    let mut saw_bump = false;
    for _ in 0..3 {
        bump_g.step(0.016, stackc::solis_world::InputState::default());
        if bump_g.just_bumped_kart {
            saw_bump = true;
        }
    }
    let (cn0, _) = bump_g.track.sample(bump_g.companions[0].0);
    let cp0 = stackc::ecstatica_engine::add3(
        stackc::ecstatica_engine::add3(cn0.pos, stackc::ecstatica_engine::mul3(cn0.right, bump_g.companions[0].1)),
        stackc::ecstatica_engine::mul3(cn0.up, 0.84),
    );
    let d_kart = stackc::ecstatica_engine::sub3(bump_g.kart_pos, cp0);
    let kart_sep = stackc::ecstatica_engine::dot3(d_kart, d_kart).sqrt();
    assert!(saw_bump && bump_g.kart_bump_timer > 0.0 && kart_sep >= 1.75, "bump={} sep={}", saw_bump, kart_sep);

    for cm in 0..4 {
        let mut cg = stackc::solis_world::GameState::new(0, cm);
        cg.cam_orbit_pitch = -2.5;
        cg.step(0.016, stackc::solis_world::InputState::default());
        let cf = cg.camera_frame(1280, 720);
        assert!(cf.eye[1] >= 0.72, "cam {} eye_y={}", cm, cf.eye[1]);
        assert!(!cf.point_in_frustum(stackc::ecstatica_engine::sub3(cf.eye, cf.fwd), 0.0));
        assert!(!cf.point_in_frustum(stackc::ecstatica_engine::add3(cf.eye, stackc::ecstatica_engine::mul3(cf.fwd, 4860.0)), 0.0));
    }

    let c32 = stackc::hyperfocal::HfFocusCacheF32::new(1.22, 1.55, 0.32);
    let w32 = stackc::hyperfocal::tspline_hyperfocal_weights_f32_cached(0.37, &c32);
    assert!((w32[0] + w32[1] + w32[2] + w32[3] - 1.0).abs() < 1e-6);
    assert!(stackc::hyperfocal::compute_pou_error(1.22, 1.55) <= 1e-15);
    assert!(stackc::hyperfocal::hf_clip_guard_f32(0.01, 0.25, 4800.0, 1.55) >= 0.20);
    assert!(stackc::hyperfocal::hf_frustum_clip_margin(1.5, 8.0, 1.22, 1.55) > 0.04);
    assert!(stackc::hyperfocal::hf_crest_launch_factor(0.018, 62.0, 1.22, 1.55) > 0.65);
    let (lut_pts, lut_len) = stackc::hyperfocal::build_hf_arc_length_lut(&[[0.0, 0.0], [40.0, 0.0], [40.0, 40.0], [0.0, 40.0]], 32, 1.22, 1.55, true);
    assert!(lut_pts.len() == 32 && lut_len > 100.0);

    // Direct v7.0 unit assertions: 6-DOF Pacejka grip curve, 4-corner hover cushion, aero downforce & cornering g-force
    let g_low = stackc::hyperfocal::hf_grip_curve(0.05, 1.0, 1.22, 1.55);
    let g_peak = stackc::hyperfocal::hf_grip_curve(0.18, 1.0, 1.22, 1.55);
    let f_up = stackc::hyperfocal::hf_cushion_force(0.45, -1.0, 0.72, 1.22, 1.55);
    let f_down = stackc::hyperfocal::hf_cushion_force(1.05, 1.0, 0.72, 1.22, 1.55);
    assert!(g_peak > g_low && g_peak > 0.8 && f_up > 0.0 && f_down < 0.0);

    let mut turn_g = stackc::solis_world::GameState::new(0, 0);
    for _ in 0..24 {
        turn_g.step(0.016, stackc::solis_world::InputState { throttle: 1.0, brake: 0.0, steer: 0.8, boost: false, drift: false });
    }
    let load_sum: f32 = turn_g.corner_load.iter().sum();
    assert!(
        turn_g.aero_downforce > 1.01
            && turn_g.g_force_lat > 0.10
            && (load_sum - 4.0).abs() < 0.25
            && (turn_g.corner_load[1] - turn_g.corner_load[0]).abs() > 0.20,
        "downf={} g_lat={} loads={:?}",
        turn_g.aero_downforce,
        turn_g.g_force_lat,
        turn_g.corner_load
    );

    // Direct v8.0 unit assertions: 6-DOF rival karts, converging nozzle plumes, embedded multi-particulates & physical sky scatter
    let (plume_sig, mach_e, sub_g) =
        stackc::hyperfocal::hf_plume_converge_transmittance(0.22, 0.1, 1.5, 1.22, 1.55);
    assert!(plume_sig > 0.4 && mach_e > 0.0 && sub_g > 0.0);
    let inv_af = 1.0 / 1.55_f32.asinh().max(1e-4);
    let (f_sig, f_mach, f_sub) =
        stackc::hyperfocal::hf_plume_converge_fast(0.22, 0.1, 1.5, 1.22, 1.55, inv_af);
    assert!(f_sig > 0.4 && f_mach >= 0.0 && f_sub > 0.0);
    let (ray_lo, _, oz_lo) = stackc::hyperfocal::hf_sky_scatter_transmittance(0.05, 0.5, 1.22, 1.55);
    let (ray_hi, _, oz_hi) = stackc::hyperfocal::hf_sky_scatter_transmittance(0.90, 0.5, 1.22, 1.55);
    assert!(ray_hi > ray_lo && oz_lo > oz_hi);
    let emb_w = stackc::hyperfocal::hf_embedded_particulate_weight(0.5, 0.85, 0.6, 1.22, 1.55);
    assert!(emb_w > 0.0 && emb_w.is_finite());

    let mut race_g = stackc::solis_world::GameState::new(0, 0);
    let init_s: Vec<f32> = race_g.rivals.iter().map(|r| r.s).collect();
    let init_tail = race_g.ponytail_main[7];
    for _ in 0..40 {
        race_g.step(0.016, stackc::solis_world::InputState { throttle: 1.0, brake: 0.0, steer: 0.0, boost: true, drift: false });
    }
    assert!(race_g.rivals.len() == 3 && race_g.exhaust_plumes.len() == 9 && race_g.vol_particulates.len() >= 18);
    assert!(race_g.rivals.iter().enumerate().all(|(i, r)| {
        let ds = (r.s - init_s[i]).rem_euclid(1.0);
        ds > 0.004 && ds < 0.25 && r.speed_mps > 20.0 && r.aero_downforce > 0.2
    }), "rivals={:?}", race_g.rivals.iter().map(|r| (r.s, r.speed_mps, r.aero_downforce)).collect::<Vec<_>>());

    // Direct v9.0 unit assertions: real road micro-relief, anisotropic hair Marschner R/TRT & 3-strand ponytail, real de Laval blackbody exhaust
    let (agg_near, pol_groove, _) = stackc::hyperfocal::hf_road_micro_relief(0.1, 0.28, 6.0, 1.22, 1.55);
    let (agg_far, _, kerb_wave) = stackc::hyperfocal::hf_road_micro_relief(0.0008, 0.96, 150.0, 1.22, 1.55);
    assert!(agg_near > agg_far && pol_groove > 0.7 && kerb_wave.is_finite());
    let (h_r, h_trt) = stackc::hyperfocal::hf_hair_marschner_lobe(0.08, 0.4, 1.22, 1.55);
    assert!(h_r > 0.5 && h_trt > 0.1);
    let (dl_s, dl_m, dl_t, dl_sh) = stackc::hyperfocal::hf_exhaust_de_laval_fast(0.16, 0.05, 1.8, 1.22, 1.55, inv_af);
    let bb_hot = stackc::hyperfocal::hf_exhaust_blackbody_rgb(dl_t);
    let bb_cool = stackc::hyperfocal::hf_exhaust_blackbody_rgb(0.20);
    assert!(dl_s > 0.4 && dl_m > 0.1 && dl_sh > 0.05 && (bb_hot[0] + bb_hot[1] + bb_hot[2]) > (bb_cool[0] + bb_cool[1] + bb_cool[2]));
    let tail_move = (race_g.ponytail_main[7][0] - init_tail[0]).abs() + (race_g.ponytail_main[7][2] - init_tail[2]).abs();
    assert!(tail_move > 0.5 && race_g.ponytail_sub_l.iter().all(|p| p[1] > 0.2) && race_g.ponytail_sub_r.iter().all(|p| p[1] > 0.2));

    // Direct v10.0 unit assertions: fast branchless hf_asinh_fast_f32, hyper-focal full-view LOD, wet asphalt Fresnel & 4x T-spline weights
    for &xv in &[-8.0_f32, -2.5, -0.7, 0.0, 0.4, 1.55, 4.0, 8.0] {
        let err = (stackc::hyperfocal::hf_asinh_fast_f32(xv) - xv.asinh()).abs();
        assert!(err < 1e-4, "hf_asinh_fast_f32({}) err={}", xv, err);
    }
    let vl0 = stackc::hyperfocal::hf_view_lod_f32(0.0, 1.22, 1.55);
    let vl1 = stackc::hyperfocal::hf_view_lod_f32(40.0, 1.22, 1.55);
    let vl2 = stackc::hyperfocal::hf_view_lod_f32(400.0, 1.22, 1.55);
    let vl3 = stackc::hyperfocal::hf_view_lod_f32(4800.0, 1.22, 1.55);
    assert!(vl0 > vl1 && vl1 > vl2 && vl2 > vl3 && vl3 > 0.0);
    let wf_g = stackc::hyperfocal::hf_wet_asphalt_fresnel(0.12, 0.9, 1.22, 1.55);
    let wf_s = stackc::hyperfocal::hf_wet_asphalt_fresnel(0.85, 0.9, 1.22, 1.55);
    assert!(wf_g > wf_s && (0.0..=0.54).contains(&wf_g));
    let w4x = stackc::hyperfocal::tspline_hyperfocal_weights_4x([0.1, 0.35, 0.65, 0.9], &c32);
    for w in &w4x {
        assert!((w[0] + w[1] + w[2] + w[3] - 1.0).abs() < 1e-6);
    }
    assert!(race_g.soa.count >= 550 && race_g.soa.count <= stackc::ecstatica_engine::MAX_ELLIPSOIDS);

    // Direct v11.0 unit assertions: height-stratified hyper-focal aerial perspective & smooth terrain stepping
    let (ap_low_m, _) = stackc::hyperfocal::hf_aerial_perspective_f32(3200.0, 2.0, 0.00046, 1.22, 1.55);
    let (ap_hi_m, ap_hi_a) = stackc::hyperfocal::hf_aerial_perspective_f32(3200.0, 260.0, 0.00046, 1.22, 1.55);
    let inv_ap_f = 1.0 / stackc::hyperfocal::hf_asinh_fast_f32(4800.0 * 0.0014 * 1.55);
    let (ap_fast_m, ap_fast_a) = stackc::hyperfocal::hf_aerial_perspective_fast_f32(3200.0, 260.0, 0.00046, 1.22, 1.55, inv_ap_f);
    assert!(ap_low_m > ap_hi_m * 2.0 && ap_hi_a <= 0.44);
    assert!((ap_hi_m - ap_fast_m).abs() < 1e-6 && (ap_hi_a - ap_fast_a).abs() < 1e-6);
    let ts400 = stackc::hyperfocal::hf_terrain_step_f32(400.0, 0.0, 1.55);
    let ts1600 = stackc::hyperfocal::hf_terrain_step_f32(1600.0, 0.0, 1.55);
    let ts3600 = stackc::hyperfocal::hf_terrain_step_f32(3600.0, 0.0, 1.55);
    assert!(ts400 > 10.0 && ts400 < 65.0 && ts400 < ts1600 && ts1600 < ts3600);
    let mut tm = 40.0_f32;
    for _ in 0..36 {
        tm += stackc::hyperfocal::hf_terrain_step_f32(tm, 0.0, 1.55);
    }
    assert!(tm >= 4800.0, "36-step terrain march reached only {}", tm);
}

#[test]
fn test_hyperfocal_tspline_particulate_field_controllers_and_fluid_accel() {
    use stackc::ecstatica_engine::ParallelPool;
    use stackc::hf_particulate::{
        bench_vs_naive_sph, eval_controller_vel_rho, eval_particulate_grain, FieldController,
        FieldControllerKind, HfParticulateField, ParticleSoA,
    };
    use stackc::hyperfocal::{
        subdiv_catmull_clark, tspline_hyperfocal_weights, tspline_hyperfocal_weights_and_deriv,
        tspline_hyperfocal_weights_cached, HfFocusCache,
    };

    // 1. HfFocusCache + analytical derivative parity + Catmull-Clark fast helper
    let cache = HfFocusCache::new(1.22, 1.55, 0.50);
    let mut cache_err = 0.0_f64;
    let mut deriv_err = 0.0_f64;
    let hu = 1e-5_f64;
    for k in 0..5 {
        let u = 0.14 + 0.18 * (k as f64);
        let w_ref = tspline_hyperfocal_weights(u, 1.22, 1.55, 0.50);
        let w_c = tspline_hyperfocal_weights_cached(u, &cache);
        let (w_d, dw) = tspline_hyperfocal_weights_and_deriv(u, 1.22, 1.55, 0.50);
        let wp = tspline_hyperfocal_weights(u + hu, 1.22, 1.55, 0.50);
        let wm = tspline_hyperfocal_weights(u - hu, 1.22, 1.55, 0.50);
        for j in 0..4 {
            cache_err = cache_err.max((w_ref[j] - w_c[j]).abs()).max((w_ref[j] - w_d[j]).abs());
            deriv_err = deriv_err.max((dw[j] - (wp[j] - wm[j]) / (2.0 * hu)).abs());
        }
    }
    assert!(cache_err < 1e-14, "cache_err={}", cache_err);
    assert!(deriv_err < 1e-5, "deriv_err={}", deriv_err);

    let quad = vec![
        [-1.0_f64, 0.0, -1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
    ];
    let zs = vec![[1.0_f64, 0.0, 0.0, 0.0]; 4];
    let (cc_p, cc_z, nu2, nv2) = subdiv_catmull_clark(&quad, &zs, 1, 1, false, None, 1.22, 1.55);
    assert_eq!((nu2, nv2), (2, 2));
    assert_eq!(cc_p.len(), 9);
    assert_eq!(cc_z.len(), 9);

    // 2. Analytic divergence-free Vortex & CurlTurbulence controllers + Helmholtz SOR projection
    let vortex = FieldController {
        pos: [0.0, 0.0, 0.0],
        dir: [0.0, 1.0, 0.0],
        radius: 6.0,
        strength: 5.0,
        freq: 0.9,
        density_emit: 0.8,
        ecc: 1.22,
        focus: 1.55,
        kind: FieldControllerKind::Vortex,
    };
    let curl = FieldController {
        pos: [0.8, 0.4, -0.5],
        dir: [0.0, 1.0, 0.0],
        radius: 7.0,
        strength: 3.6,
        freq: 1.1,
        density_emit: 0.6,
        ecc: 1.22,
        focus: 1.55,
        kind: FieldControllerKind::CurlTurbulence,
    };
    let fd_div = |c: &FieldController, p: [f32; 3]| -> f32 {
        let h = 0.02_f32;
        let dvx = (eval_controller_vel_rho(c, [p[0] + h, p[1], p[2]], 0.5).0[0]
            - eval_controller_vel_rho(c, [p[0] - h, p[1], p[2]], 0.5).0[0])
            / (2.0 * h);
        let dvy = (eval_controller_vel_rho(c, [p[0], p[1] + h, p[2]], 0.5).0[1]
            - eval_controller_vel_rho(c, [p[0], p[1] - h, p[2]], 0.5).0[1])
            / (2.0 * h);
        let dvz = (eval_controller_vel_rho(c, [p[0], p[1], p[2] + h], 0.5).0[2]
            - eval_controller_vel_rho(c, [p[0], p[1], p[2] - h], 0.5).0[2])
            / (2.0 * h);
        (dvx + dvy + dvz).abs()
    };
    assert!(fd_div(&vortex, [1.4, 0.3, -1.1]) < 1e-3);
    assert!(fd_div(&curl, [1.8, 0.9, 0.6]) < 1e-3);

    let ctrls = [
        vortex,
        FieldController {
            pos: [-2.0, 0.0, 0.0],
            dir: [1.0, 0.0, 0.25],
            radius: 5.5,
            strength: 6.2,
            freq: 1.2,
            density_emit: 0.9,
            ecc: 1.22,
            focus: 1.55,
            kind: FieldControllerKind::JetStream,
        },
        FieldController {
            pos: [2.5, 0.4, 1.5],
            dir: [0.0, 1.0, 0.0],
            radius: 6.5,
            strength: 3.0,
            freq: 1.0,
            density_emit: 0.5,
            ecc: 1.22,
            focus: 1.55,
            kind: FieldControllerKind::Attractor,
        },
        curl,
    ];
    let mut field = HfParticulateField::new([0.0, 0.0, 0.0], [10.0, 5.0, 10.0], 12, 6, 12, 1.22, 1.55);
    let diag = field.update_from_controllers(&ctrls, 0.5, 14, 0.16);
    assert!(diag.div_after < diag.div_before * 0.25, "div_before={} div_after={}", diag.div_before, diag.div_after);
    assert!(diag.pou_err <= 1e-15, "pou_err={}", diag.pou_err);

    let samp = field.sample_field([0.6, 0.2, 0.3], 0.5);
    let grain = eval_particulate_grain([0.6, 0.2, 0.3], samp.vel, samp.density, 0.5, 1.22, 1.55);
    assert!(samp.particulate_grain.is_finite() && grain.is_finite() && (0.0..=1.0).contains(&grain));

    // 3. Parallel O(N) RK2 advection & SPH benchmark acceleration
    let pool = ParallelPool::new(None);
    let mut particles = ParticleSoA::with_capacity(256);
    particles.spawn_ring_or_cloud(256, [0.0, 0.0, 0.0], [2.5, 1.0, 2.5], 3);
    for _ in 0..32 {
        let st = particles.step_parallel(&pool, &field, &[ctrls[0].pos, ctrls[1].pos], 0.016, 0.45);
        assert!(st.cfl.is_finite() && st.cfl < 5.0 && st.kinetic_energy.is_finite());
    }
    let bench = bench_vs_naive_sph(&pool, 8192);
    assert!(bench.energy_stable);
    assert!(bench.pou_err <= 1e-15);
    assert!(bench.div_reduction_pct >= 75.0, "div_red={}", bench.div_reduction_pct);
    let min_accel = if cfg!(debug_assertions) { 0.2 } else { 1.5 };
    assert!(bench.accel_vs_sph >= min_accel, "accel_vs_sph={}", bench.accel_vs_sph);

    // 4. Verify std/tspline particulate components compile, verify & run in StackC VM
    let root = std::path::PathBuf::from(ws_root());
    let tmp_sc = std::env::temp_dir().join(format!("stackc_hf_part_{}.sc", std::process::id()));
    let sc_src = r#"@app(name: "hf_part_test", version: "1.0", kind: "console");
@sandbox(offline, strict_files);
@mem(8KB);
@cache(2KB);
@call(2KB, mode: bitframe);

include "std/tspline" as ts;

@components {
  ts: +[tspline_hyperfocal_field_controller_vortex, tspline_hyperfocal_field_controller_jet, tspline_hyperfocal_field_controller_curl, tspline_hyperfocal_field_blend_controllers, tspline_hyperfocal_particulate_density, tspline_hyperfocal_particle_advect_rk2];
}

@budget(mem: 4KB, cache: 512B, call: 1KB)
functio main() -> f64 {
  w_p = vec3(1.2, 0.4, -0.6);
  w_c = vec3(0.0, 0.0, 0.0);
  w_v0 = ts.tspline_hyperfocal_field_controller_vortex(w_p, w_c, vec3(0.0, 1.0, 0.0), 5.0, 4.0, 1.22, 1.55);
  w_v1 = ts.tspline_hyperfocal_field_controller_jet(w_p, vec3(-2.0, 0.0, 0.0), vec3(1.0, 0.0, 0.0), 5.0, 6.0, 1.22, 1.55);
  w_v2 = ts.tspline_hyperfocal_field_controller_curl(w_p, 1.1, 2.5, 0.5, 1.22, 1.55);
  w_vb = ts.tspline_hyperfocal_field_blend_controllers(w_v0, w_v1 + w_v2, 0.65, 0.35, 1.22, 1.55);
  f_g = ts.tspline_hyperfocal_particulate_density(w_p, w_vb, 0.85, 0.5, 1.22, 1.55);
  w_np = ts.tspline_hyperfocal_particle_advect_rk2(w_p, vec3(0.5, 0.1, 0.2), w_v0, w_vb, 0.016, 0.45);
  return f_g + length(w_np);
}
"#;
    std::fs::write(&tmp_sc, sc_src).expect("write temp hfpart sc");
    let stackc_exe = sibling_bin_exe("stackc");
    let sc_out = std::process::Command::new(&stackc_exe)
        .current_dir(&root)
        .args(["run", tmp_sc.to_str().unwrap()])
        .output()
        .expect("run stackc on temp hfpart sc");
    let _ = std::fs::remove_file(&tmp_sc);
    assert!(
        sc_out.status.success(),
        "stackc std/tspline particulate test failed: stderr={}\nstdout={}",
        String::from_utf8_lossy(&sc_out.stderr),
        String::from_utf8_lossy(&sc_out.stdout)
    );

    // 5. Verify sc_top_runs Y:hfpart(audit) & Y:hfpart(bench)
    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let batch_out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", "Y:hfpart(audit);; Y:hfpart(bench)"])
        .output()
        .expect("run sc_top_runs Y:hfpart");
    let bout = String::from_utf8_lossy(&batch_out.stdout);
    assert!(batch_out.status.success(), "stderr={}\nstdout={}", String::from_utf8_lossy(&batch_out.stderr), bout);
    assert!(bout.contains("0|Y|HFPART|OK|mode=audit|") && bout.contains("div_red=100.0%"), "{}", bout);
    assert!(bout.contains("1|Y|HFPART|OK|mode=bench|") && bout.contains("stable=Y"), "{}", bout);
}

#[test]
fn test_altbt_swar_v12_discoveries_and_sc_top_runs() {
    let root = std::path::PathBuf::from(ws_root());
    let stackc_exe = sibling_bin_exe("stackc");
    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");

    // 1. Run examples/altbt_showcase.sc (covers altbt_*, SWAR-21, Guan Gray, Morton23, bijective depth)
    let sc_out = std::process::Command::new(&stackc_exe)
        .current_dir(&root)
        .args(["run", "examples/altbt_showcase.sc"])
        .output()
        .expect("run examples/altbt_showcase.sc");
    let sc_stdout = String::from_utf8_lossy(&sc_out.stdout);
    assert!(
        sc_out.status.success()
            && sc_stdout.contains("ALTBT SHOWCASE OK bt7=101 btb10=111 pop64=9 tag=42"),
        "stderr={}\nstdout={}",
        String::from_utf8_lossy(&sc_out.stderr),
        sc_stdout
    );

    // 2. Check full-view EcstaticaHF math + stackc check on examples/21_hyperbolic_focal_lab.sc
    let (near_macro, near_far, near_tier) =
        stackc::hyperfocal::hf_fullview_cascade_f32(0.06, 0.05, 4800.0, 1.18, 1.0);
    let (far_macro, far_clarity, far_tier) =
        stackc::hyperfocal::hf_fullview_cascade_f32(3600.0, 0.05, 4800.0, 1.18, 1.0);
    assert!(
        near_macro.is_finite()
            && far_clarity.is_finite()
            && near_macro > 0.9
            && far_macro == 0.0
            && near_far == 0.0
            && far_clarity > 0.5
            && near_tier == -1
            && far_tier == 1
    );
    let chk_out = std::process::Command::new(stackc_exe)
        .current_dir(&root)
        .args(["check", "examples/21_hyperbolic_focal_lab.sc", "--sae", "--diag=line"])
        .output()
        .expect("check examples/21_hyperbolic_focal_lab.sc");
    assert!(
        chk_out.status.success(),
        "stderr={}\nstdout={}",
        String::from_utf8_lossy(&chk_out.stderr),
        String::from_utf8_lossy(&chk_out.stdout)
    );

    // 3. Run sc_top_runs Y:altbt_opt(audit|bench), Y:sync_audit(all), and A:audit(all)
    let batch_out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args([
            "--batch",
            "Y:altbt_opt(audit);; Y:altbt_opt(bench);; Y:sync_audit(all);; A:audit(all)",
        ])
        .output()
        .expect("run sc_top_runs altbt_opt batch");
    let bout = String::from_utf8_lossy(&batch_out.stdout);
    assert!(
        batch_out.status.success(),
        "stderr={}\nstdout={}",
        String::from_utf8_lossy(&batch_out.stderr),
        bout
    );
    assert!(
        bout.contains("Y[0]:altbt_opt(audit)|OK|id_errs=0|bal64_kleene=OK|avizienis_add=OK|swar21_gray_minmax=OK|guan_gray23=OK|morton23=OK"),
        "{}",
        bout
    );
    assert!(
        bout.contains("Y[1]:altbt_opt(bench)|OK|id_errs=0|bal64_kleene=OK|avizienis_add=OK|swar21_gray_minmax=OK|guan_gray23=OK|morton23=OK|"),
        "{}",
        bout
    );
    assert!(
        bout.contains("2|Y|SYNC_AUDIT|OK|target=all|checked=23|synced=23/23|gaps=[]"),
        "{}",
        bout
    );
    assert!(
        bout.contains("3|A|AUDIT|OK|target=all|sae_ok=25/25|sai_ok=25/25|")
            && bout.contains("stray_exe_pdb=0") && bout.contains("bad=[]"),
        "{}",
        bout
    );
}

#[test]
fn test_poly4_swar_lowbit_bijections_optimality_and_html_apps() {
    let root = std::path::PathBuf::from(ws_root());
    let stackc_exe = sibling_bin_exe("stackc");
    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");

    // 1. Verify demos exercising the new 4b<->2x2b SWAR builtins
    let sc_poly = std::process::Command::new(&stackc_exe)
        .current_dir(&root)
        .args(["run", "examples/polynum_showcase.sc"])
        .output()
        .expect("run examples/polynum_showcase.sc");
    let p_out = String::from_utf8_lossy(&sc_poly.stdout);
    assert!(
        sc_poly.status.success()
            && p_out.contains("POLYNUM SHOWCASE OK")
            && p_out.contains("swar_conf=3"),
        "stderr={}\nstdout={}",
        String::from_utf8_lossy(&sc_poly.stderr),
        p_out
    );

    let sc_wb = std::process::Command::new(stackc_exe)
        .current_dir(&root)
        .args(["run", "examples/19_sci_math_workbench.sc", "--smoke"])
        .output()
        .expect("run examples/19_sci_math_workbench.sc --smoke");
    let wb_out = String::from_utf8_lossy(&sc_wb.stdout);
    assert!(
        sc_wb.status.success()
            && wb_out.contains("SCI_MATH_WORKBENCH OK")
            && wb_out.contains("poly4_conf=3"),
        "stderr={}\nstdout={}",
        String::from_utf8_lossy(&sc_wb.stderr),
        wb_out
    );

    // 2. Verify sc_top_runs Y:poly4_opt(audit|bench), N:poly4/snake4/split4, and HTML_AUDIT=100
    let batch = concat!(
        "Y:poly4_opt(audit);; ",
        "Y:poly4_opt(bench);; ",
        "N:poly4(0..15);; ",
        "N:snake4(0..15);; ",
        "N:split4(0x123456789ABCDEF0);; ",
        "Y:html_audit(examples/math_calculators_suite.html);; ",
        "Y:html_audit(examples/big_calc_pro.html)"
    );
    let batch_out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", batch])
        .output()
        .expect("run sc_top_runs poly4 batch");
    let bout = String::from_utf8_lossy(&batch_out.stdout);
    assert!(
        batch_out.status.success(),
        "stderr={}\nstdout={}",
        String::from_utf8_lossy(&batch_out.stderr),
        bout
    );
    assert!(
        bout.contains("Y[0]:poly4_opt(audit)|OK|id_errs=0|cheb4=OK|snake4=OK|split_fuse=OK|tower16=65536|"),
        "{}",
        bout
    );
    assert!(
        bout.contains("Y[1]:poly4_opt(bench)|OK|id_errs=0|")
            && bout.contains("l1_snake4=1.00(max1)")
            && bout.contains("swar16_x=")
            && bout.contains("conflict16_x=")
            && bout.contains("arith_overhead_x="),
        "{}",
        bout
    );
    assert!(
        bout.contains("2|N|poly4|biject=OK|max_l1=5|0:(0,0);1:(0,1);2:(1,1);")
            && bout.contains("15:(3,0)"),
        "{}",
        bout
    );
    assert!(
        bout.contains("3|N|snake4|biject=OK|max_l1=1|0:(0,0);1:(1,0);2:(1,1);3:(0,1);")
            && bout.contains("15:(0,3)"),
        "{}",
        bout
    );
    assert!(
        bout.contains("4|N|split4|word=0x123456789abcdef0|a32=0x0156abfc|b32=0x6c6c6c6c|fuse_ok=OK|conflicts=0x0100010000010000"),
        "{}",
        bout
    );
    assert!(
        bout.contains("5|Y|HTML_AUDIT|OK|file=math_calculators_suite.html|score=100|")
            && bout.contains("notes=clean"),
        "{}",
        bout
    );
    assert!(
        bout.contains("6|Y|HTML_AUDIT|OK|file=big_calc_pro.html|score=100|")
            && bout.contains("notes=clean"),
        "{}",
        bout
    );
}

#[test]
fn test_ecstatica_hf_models_3d_sae_demo() {
    let root = std::path::PathBuf::from(ws_root());
    let sae_path = root.join("examples/ecstatica_hf_models.sae");
    let sai_path = root.join("examples/ecstatica_hf_models.sai");
    assert!(sae_path.exists(), "missing examples/ecstatica_hf_models.sae");
    assert!(sai_path.exists(), "missing examples/ecstatica_hf_models.sai");

    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let batch = concat!(
        "A:inspect(examples/ecstatica_hf_models.sae);; ",
        "A:inspect(examples/ecstatica_hf_models.sai);; ",
        "A:exec(examples/ecstatica_hf_models.sae,status);; ",
        "A:exec(examples/ecstatica_hf_models.sae,inspect);; ",
        "A:exec(examples/ecstatica_hf_models.sae,smoke);; ",
        "A:exec(examples/ecstatica_hf_models.sae,ui_test);; ",
        "A:exec(examples/ecstatica_hf_models.sae,bench);; ",
        "A:audit(all);; ",
        "Y:ecstatica(models)"
    );
    let out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", batch])
        .output()
        .expect("run sc_top_runs ecstatica_hf_models batch");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr={}\nstdout={}", stderr, stdout);
    assert!(stdout.contains("0|A|INSPECT|OK|file=ecstatica_hf_models.sae|fmt=SAE1|valid=true|"), "{}", stdout);
    assert!(stdout.contains("1|A|INSPECT|OK|file=ecstatica_hf_models.sai|fmt=SAI1|valid=true|"), "{}", stdout);
    assert!(stdout.contains("2|A|EXEC|OK|file=ecstatica_hf_models.sae|cmd=status|") && stdout.contains("\"app\":\"EcstaticaHFModels\""), "{}", stdout);
    assert!(stdout.contains("3|A|EXEC|OK|file=ecstatica_hf_models.sae|cmd=inspect|") && stdout.contains("\"renderer\":\"ecstatica_hf_tspline_analytic\"") && stdout.contains("\"zero_triangles\":true") && stdout.contains("\"zero_ellipsoids\":true") && stdout.contains("\"zero_raymarch\":true"), "{}", stdout);
    assert!(stdout.contains("4|A|EXEC|OK|file=ecstatica_hf_models.sae|cmd=smoke|") && stdout.contains("ECSTATICA_HF_MODELS_SMOKE_OK") && stdout.contains("models=3") && stdout.contains("ellips=[0,0,0]") && stdout.contains("tris=[0,0,0]") && stdout.contains("march=0"), "{}", stdout);
    assert!(stdout.contains("5|A|EXEC|OK|file=ecstatica_hf_models.sae|cmd=ui_test|") && stdout.contains("ECSTATICA_HF_MODELS_UI_TEST_OK") && stdout.contains("cycle=3"), "{}", stdout);
    assert!(stdout.contains("6|A|EXEC|OK|file=ecstatica_hf_models.sae|cmd=bench|") && stdout.contains("ECSTATICA_HF_MODELS_BENCH_OK") && stdout.contains("tsplines=true"), "{}", stdout);
    assert!(stdout.contains("7|A|AUDIT|OK|target=all|sae_ok=25/25|sai_ok=25/25|") && stdout.contains("stray_exe_pdb=0") && stdout.contains("bad=[]"), "{}", stdout);
    assert!(stdout.contains("Y[8]:ecstatica(models)|OK|") && stdout.contains("tsplines=[") && stdout.contains("ellips=[0,0,0]") && stdout.contains("tris=[0,0,0]") && stdout.contains("march=0") && stdout.contains("scene_ok=true"), "{}", stdout);

    use stackc::ecstatica_models::{ModelKind, ModelSceneState};
    let mut st = ModelSceneState::new(0, 0);
    assert_eq!(st.model, ModelKind::MaleUpperBody);
    assert_eq!(st.active_tris(), 0);
    assert_eq!(st.active_ellipsoids(), 0);
    assert!(st.active_tsplines() >= 45, "male body tsplines={}", st.active_tsplines());
    st.switch_model(ModelKind::OrganicFractalTree);
    assert_eq!(st.model, ModelKind::OrganicFractalTree);
    assert_eq!(st.active_tris(), 0);
    assert_eq!(st.active_ellipsoids(), 0);
    assert!(st.active_tsplines() >= 60, "fractal tree tsplines={}", st.active_tsplines());
    assert!(!st.motes.is_empty(), "fractal tree must emit drifting pollen motes");
    st.switch_model(ModelKind::SteamingTeapot);
    assert_eq!(st.model, ModelKind::SteamingTeapot);
    assert_eq!(st.active_tris(), 0);
    assert_eq!(st.active_ellipsoids(), 0);
    assert!(st.active_tsplines() >= 40, "steaming teapot tsplines={}", st.active_tsplines());
    assert!(!st.motes.is_empty(), "steaming teapot must emit steam motes");
    assert!(st.motes.iter().all(|m| m.temp < 0.0), "steam motes must use cool steam temp < 0.0");
}

#[test]
fn test_lady_dancing_ecstatica_hf_sae_demo() {
    let root = std::path::PathBuf::from(ws_root());
    let sae_path = root.join("examples/lady_dancing.sae");
    let sai_path = root.join("examples/lady_dancing.sai");
    assert!(sae_path.exists(), "missing examples/lady_dancing.sae");
    assert!(sai_path.exists(), "missing examples/lady_dancing.sai");

    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let batch = concat!(
        "A:inspect(examples/lady_dancing.sae);; ",
        "A:inspect(examples/lady_dancing.sai);; ",
        "A:exec(examples/lady_dancing.sae,status);; ",
        "A:exec(examples/lady_dancing.sae,inspect);; ",
        "A:exec(examples/lady_dancing.sae,smoke);; ",
        "A:exec(examples/lady_dancing.sae,ui_test);; ",
        "A:exec(examples/lady_dancing.sae,bench);; ",
        "A:audit(all)"
    );
    let out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", batch])
        .output()
        .expect("run sc_top_runs lady_dancing batch");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr={}\nstdout={}", stderr, stdout);
    assert!(stdout.contains("0|A|INSPECT|OK|file=lady_dancing.sae|fmt=SAE1|valid=true|"), "{}", stdout);
    assert!(stackc::sae::sc_sae_inspect(sae_path.to_str().unwrap()).contains("\"has_rans\":true"));
    assert!(stdout.contains("1|A|INSPECT|OK|file=lady_dancing.sai|fmt=SAI1|valid=true|"), "{}", stdout);
    assert!(stdout.contains("2|A|EXEC|OK|file=lady_dancing.sae|cmd=status|") && stdout.contains("\"app\":\"LadyDancing\""), "{}", stdout);
    assert!(stdout.contains("3|A|EXEC|OK|file=lady_dancing.sae|cmd=inspect|") && stdout.contains("\"renderer\":\"ecstatica_hf_tspline_analytic\"") && stdout.contains("\"zero_triangles\":true") && stdout.contains("\"zero_ellipsoids\":true") && stdout.contains("\"zero_raymarch\":true"), "{}", stdout);
    assert!(stdout.contains("4|A|EXEC|OK|file=lady_dancing.sae|cmd=smoke|") && stdout.contains("LADY_DANCING_SMOKE_OK") && stdout.contains("ellips=[0,0,0]") && stdout.contains("tris=[0,0,0]") && stdout.contains("march=0") && !stdout.contains("anim_diff=[0,0,0]"), "{}", stdout);
    assert!(stdout.contains("5|A|EXEC|OK|file=lady_dancing.sae|cmd=ui_test|") && stdout.contains("LADY_DANCING_UI_TEST_OK") && stdout.contains("cycle=3"), "{}", stdout);
    assert!(stdout.contains("6|A|EXEC|OK|file=lady_dancing.sae|cmd=bench|") && stdout.contains("LADY_DANCING_BENCH_OK") && stdout.contains("tsplines=true"), "{}", stdout);
    assert!(stdout.contains("7|A|AUDIT|OK|target=all|sae_ok=25/25|sai_ok=25/25|") && stdout.contains("stray_exe_pdb=0") && stdout.contains("bad=[]"), "{}", stdout);
}

#[test]
fn test_real_garden_ecstatica_hf_sae_demo() {
    let root = std::path::PathBuf::from(ws_root());
    let sae_path = root.join("examples/real_garden.sae");
    let sai_path = root.join("examples/real_garden.sai");
    assert!(sae_path.exists(), "missing examples/real_garden.sae");
    assert!(sai_path.exists(), "missing examples/real_garden.sai");

    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let batch = concat!(
        "A:inspect(examples/real_garden.sae);; ",
        "A:inspect(examples/real_garden.sai);; ",
        "A:exec(examples/real_garden.sae,status);; ",
        "A:exec(examples/real_garden.sae,inspect);; ",
        "A:exec(examples/real_garden.sae,smoke);; ",
        "A:exec(examples/real_garden.sae,ui_test);; ",
        "A:exec(examples/real_garden.sae,bench);; ",
        "A:audit(all)"
    );
    let out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", batch])
        .output()
        .expect("run sc_top_runs real_garden batch");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr={}\nstdout={}", stderr, stdout);
    assert!(stdout.contains("0|A|INSPECT|OK|file=real_garden.sae|fmt=SAE1|valid=true|"), "{}", stdout);
    assert!(stackc::sae::sc_sae_inspect(sae_path.to_str().unwrap()).contains("\"has_rans\":true"));
    assert!(stdout.contains("1|A|INSPECT|OK|file=real_garden.sai|fmt=SAI1|valid=true|"), "{}", stdout);
    assert!(stdout.contains("2|A|EXEC|OK|file=real_garden.sae|cmd=status|") && stdout.contains("\"app\":\"RealGarden\""), "{}", stdout);
    assert!(
        stdout.contains("3|A|EXEC|OK|file=real_garden.sae|cmd=inspect|")
            && stdout.contains("\"renderer\":\"ecstatica_hf_tspline_analytic\"")
            && stdout.contains("\"zero_triangles\":true")
            && stdout.contains("\"zero_ellipsoids\":true")
            && stdout.contains("\"zero_raymarch\":true"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("4|A|EXEC|OK|file=real_garden.sae|cmd=smoke|")
            && stdout.contains("REAL_GARDEN_SMOKE_OK")
            && stdout.contains("vistas=4")
            && stdout.contains("ellips=[0,0,0,0]")
            && stdout.contains("tris=[0,0,0,0]")
            && stdout.contains("march=0"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("5|A|EXEC|OK|file=real_garden.sae|cmd=ui_test|")
            && stdout.contains("REAL_GARDEN_UI_TEST_OK")
            && stdout.contains("all_4_kinds=true"),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("6|A|EXEC|OK|file=real_garden.sae|cmd=bench|")
            && stdout.contains("REAL_GARDEN_BENCH_OK")
            && stdout.contains("tris=0"),
        "{}",
        stdout
    );
    assert!(stdout.contains("7|A|AUDIT|OK|target=all|sae_ok=25/25|sai_ok=25/25|") && stdout.contains("stray_exe_pdb=0") && stdout.contains("bad=[]"), "{}", stdout);
}

#[test]
fn test_ecstatica_hf_4d_lighting_bilinear_tspline_and_gpu_hybrid_pack() {
    use stackc::ecstatica_engine::{norm3, CpuEcstaticaRenderer, ParallelPool, TileGrid};
    use stackc::ecstatica_models::{ModelKind, ModelSceneState};
    use stackc::hf_tspline_analytic::{
        intersect_revolution_lathe_analytic, intersect_surface_sheet_analytic,
        intersect_swept_tube_analytic, HfTSplineDesc, HfTSplineSoA, TSplineMatTag, TSplinePatchKind,
    };
    use stackc::hf_tspline_gpu::{audit_tspline_gpu_shaders, TSplineGpuPackedTextures};
    use stackc::hyperfocal::{eval_hf_4d_glome_lighting_f32, hf_4d_glome_lift_f32};
    use stackc::lady_dancing_scene::{DanceStyle, LadyDancingState};

    audit_tspline_gpu_shaders().expect("TSpline GLSL 330 core audit");

    // 1. Non-coplanar skewed closed-form bilinear SurfaceSheet hit + unit normal check
    let mut s_soa = HfTSplineSoA::with_capacity(1);
    s_soa.push(HfTSplineDesc {
        kind: TSplinePatchKind::SurfaceSheet,
        cp0: [-0.6, -0.5, 0.25],
        cp1: [0.7, -0.4, -0.10],
        cp2: [-0.5, 0.6, -0.25],
        cp3: [0.8, 0.5, 0.30],
        radii: [0.02, 0.08, 0.02, 0.0],
        mat: TSplineMatTag::TunicFabric,
        ..Default::default()
    });
    let hit = intersect_surface_sheet_analytic([0.05, 0.05, 3.0], [0.0, 0.0, -1.0], 50.0, &s_soa, 0)
        .expect("bilinear SurfaceSheet must hit center ray");
    let nl = (hit.normal[0] * hit.normal[0] + hit.normal[1] * hit.normal[1] + hit.normal[2] * hit.normal[2]).sqrt();
    assert!((nl - 1.0).abs() < 1e-3 && hit.t > 0.5);

    // 2. Elliptic SweptTube endcap vs open-hem skip
    let mut t_soa = HfTSplineSoA::with_capacity(2);
    let mut cdesc = HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [0.0, -0.4, 0.0],
        cp1: [0.0, -0.1, 0.0],
        cp2: [0.0, 0.2, 0.0],
        cp3: [0.0, 0.5, 0.0],
        radii: [0.22, 0.22, 0.22, 0.22],
        cross_shape: [1.75, 0.55, 0.0, 0.0],
        tjunc: 0.35,
        ..Default::default()
    };
    t_soa.push(cdesc);
    cdesc.tjunc = -0.5;
    t_soa.push(cdesc);
    assert!(intersect_swept_tube_analytic([0.24, 2.0, 0.0], [0.0, -1.0, 0.0], 50.0, &t_soa, 0).is_some());
    assert!(intersect_swept_tube_analytic([0.0, 2.0, 0.0], [0.0, -1.0, 0.0], 50.0, &t_soa, 1).is_none());

    // 3. Helical cloth drape RevolutionLathe hit + 4D S^3 lift norm check
    let mut l_soa = HfTSplineSoA::with_capacity(1);
    l_soa.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.0],
        cp1: [0.0, 0.4, 0.0],
        cp2: [0.0, 0.8, 0.0],
        cp3: [0.0, 1.1, 1.8],
        radii: [0.25, 0.35, 0.52, 0.72],
        mat: TSplineMatTag::TunicFabric,
        detail_amp: 0.075,
        detail_freq: 10.0,
        ..Default::default()
    });
    assert!(intersect_revolution_lathe_analytic([0.0, 0.5, 3.0], [0.0, 0.0, -1.0], 50.0, &l_soa, 0).is_some());

    let p4 = hf_4d_glome_lift_f32([0.6, 1.4, -0.3], [0.0, 1.1, 0.0], 1.4);
    let norm4 = (p4[0] * p4[0] + p4[1] * p4[1] + p4[2] * p4[2] + p4[3] * p4[3]).sqrt();
    assert!((norm4 - 1.0).abs() < 1e-4, "S^3 norm {}", norm4);
    let l4 = eval_hf_4d_glome_lighting_f32(
        [0.6, 1.4, -0.3],
        norm3([0.4, 0.6, 0.7]),
        norm3([-0.2, 0.2, 0.96]),
        norm3([0.5, 0.7, 0.5]),
        [0.0, 1.1, 0.0],
        1.28,
        1.40,
    );
    assert!(l4.geodesic_wrap.is_finite() && l4.conjugate_caustic.is_finite() && l4.hopf_tint[0].is_finite());

    // 4. Hybrid HDR + GPU lossless texture pack parity across all 6 scenes
    let pool = ParallelPool::new(Some(4));
    let mut rend = CpuEcstaticaRenderer::new(320, 180);
    let mut grid = TileGrid::new(320, 180);
    let mut pack = TSplineGpuPackedTextures::new();
    let mut ms = ModelSceneState::new(0, 0);
    for mi in 0..ModelKind::COUNT {
        ms.switch_model(ModelKind::from_index(mi));
        ms.step(0.05);
        let cam = ms.camera_frame(320, 180);
        let rp = ms.render_params(&cam);
        grid.set_volumes(&ms.plumes, &ms.motes);
        let st = rend.render_parallel_hdr_with_tsplines(
            &pool, &cam, &ms.tsplines, &ms.track, &mut grid, &rp, &ms.lanterns,
        );
        assert_eq!(st.dof_ms, 0.0);
        assert_eq!(st.post_ms, 0.0);
        assert_eq!(rend.last_tspline_stats.march_steps, 0);
        pack.pack(&ms.tsplines, rend.tspline_grid());
        let (mm, err) = pack.verify_parity(&ms.tsplines, rend.tspline_grid());
        assert_eq!(mm, 0, "model {} pack mismatches", mi);
        assert!(err < 1e-5, "model {} pack err {}", mi, err);
    }

    let mut ls = LadyDancingState::new(0, 0);
    for si in 0..DanceStyle::COUNT {
        ls.switch_style(DanceStyle::from_index(si));
        ls.step(0.05);
        let cam = ls.camera_frame(320, 180);
        let rp = ls.render_params(&cam);
        grid.set_volumes(&ls.plumes, &ls.motes);
        let st = rend.render_parallel_hdr_with_tsplines(
            &pool, &cam, &ls.tsplines, &ls.track, &mut grid, &rp, &ls.lanterns,
        );
        assert_eq!(st.dof_ms, 0.0);
        assert_eq!(rend.last_tspline_stats.march_steps, 0);
        pack.pack(&ls.tsplines, rend.tspline_grid());
        let (mm, err) = pack.verify_parity(&ls.tsplines, rend.tspline_grid());
        assert_eq!(mm, 0, "dance {} pack mismatches", si);
        assert!(err < 1e-5, "dance {} pack err {}", si, err);
    }
}

#[test]
fn test_hf_tspline_analytic_zero_ellipse_zero_raymarch() {
    use stackc::ecstatica_engine::{CpuEcstaticaRenderer, ParallelPool, TileGrid};
    use stackc::ecstatica_models::{ModelKind, ModelSceneState};

    let pool = ParallelPool::new(Some(4));
    let mut rend = CpuEcstaticaRenderer::new(320, 180);
    let mut grid = TileGrid::new(320, 180);
    let mut st = ModelSceneState::new(0, 0);

    for mi in 0..3 {
        st.switch_model(ModelKind::from_index(mi));
        st.time = 0.25;
        st.step(0.0);
        assert_eq!(st.active_ellipsoids(), 0, "model {} ellips != 0", mi);
        assert_eq!(st.active_tris(), 0, "model {} tris != 0", mi);
        assert!(st.active_tsplines() >= 40, "model {} tsplines too low", mi);

        let cam = st.camera_frame(320, 180);
        let rp = st.render_params(&cam);
        grid.set_volumes(&st.plumes, &st.motes);
        let _ = rend.render_parallel_with_tsplines(
            &pool, &cam, &st.tsplines, &st.track, &mut grid, &rp, &st.lanterns, None,
        );
        let tstats = rend.last_tspline_stats;
        assert_eq!(tstats.march_steps, 0, "model {} must use 0 raymarch steps", mi);
        assert!(tstats.total_patches >= 40 && tstats.visible_patches > 0);
        assert!(tstats.smooth_quads > 0, "model {} smooth_quads == 0", mi);

        let mut luma_sum = 0.0_f64;
        let mut px_cnt = 0usize;
        for chunk in rend.rgba8.chunks_exact(4) {
            luma_sum += (chunk[0] as f64) * 0.299 + (chunk[1] as f64) * 0.587 + (chunk[2] as f64) * 0.114;
            px_cnt += 1;
        }
        let avg_luma = luma_sum / (px_cnt.max(1) as f64);
        assert!(avg_luma > 40.0 && avg_luma < 235.0, "model {} bad avg_luma={}", mi, avg_luma);
    }
}

#[test]
fn test_hyperfocal_particulate_lineiness_hair_fur_and_strands() {
    use stackc::ecstatica_engine::{
        CameraFrame, CpuEcstaticaRenderer, EllipsoidDesc, EllipsoidSoA, ParallelPool, TileGrid, TrackSpline,
        VolParticulate,
    };
    use stackc::ecstatica_models::ModelSceneState;
    use stackc::hf_particulate::{
        bench_strands_vs_naive_pbd, eval_controller_fiber, eval_particulate_fiber_grain, FieldController,
        FieldControllerKind, HfParticulateField, StrandSoA,
    };

    // 1. HairComb / FurGroom / StrandCurl controllers + sample_fiber_field + directional anisotropy
    let ctrls = [
        FieldController {
            pos: [0.0, 0.25, 0.0],
            dir: [0.25, -0.92, 0.28],
            radius: 2.8,
            strength: 3.4,
            freq: 1.4,
            density_emit: 1.0,
            ecc: 1.22,
            focus: 1.55,
            kind: FieldControllerKind::HairComb,
        },
        FieldController {
            pos: [0.0, -0.15, 0.0],
            dir: [0.15, -0.82, 0.55],
            radius: 2.6,
            strength: 2.6,
            freq: 1.3,
            density_emit: 0.9,
            ecc: 1.22,
            focus: 1.55,
            kind: FieldControllerKind::FurGroom,
        },
        FieldController {
            pos: [0.45, 0.15, -0.35],
            dir: [0.10, -0.95, 0.25],
            radius: 2.4,
            strength: 2.2,
            freq: 1.1,
            density_emit: 0.85,
            ecc: 1.22,
            focus: 1.55,
            kind: FieldControllerKind::StrandCurl,
        },
    ];
    let mut field = HfParticulateField::new([0.0, 0.0, 0.0], [3.5, 3.5, 3.5], 10, 8, 10, 1.22, 1.55);
    let _diag = field.update_from_controllers(&ctrls, 0.35, 8, 0.12);
    let probe = [0.45_f32, 0.35, 0.25];
    let (fs, fib) = field.sample_fiber_field(probe, 0.35, 4.0);
    let tan_len = (fs.tangent[0] * fs.tangent[0] + fs.tangent[1] * fs.tangent[1] + fs.tangent[2] * fs.tangent[2]).sqrt();
    assert!((tan_len - 1.0).abs() < 0.02, "tangent must be unit length: {}", tan_len);
    assert!(fs.lineiness >= 0.45, "fiber lineiness too low: {}", fs.lineiness);
    assert!(fib.grain.is_finite() && (0.0..=1.0).contains(&fib.strand_id));
    assert!((0.25..=1.0).contains(&fib.clump_ao));
    let (_, _, c_tan, c_lin) = eval_controller_fiber(&ctrls[0], probe, 0.35);
    let c_len = (c_tan[0] * c_tan[0] + c_tan[1] * c_tan[1] + c_tan[2] * c_tan[2]).sqrt();
    assert!((c_len - 1.0).abs() < 0.02 && c_lin >= 0.40);

    // Measure perpendicular vs parallel grain variation at lineiness=0.95 vs isotropic lineiness=0.0
    let norm_v = |v: [f32; 3]| -> [f32; 3] {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let t_dir = fs.tangent;
    let up = if t_dir[1].abs() < 0.85 { [0.0_f32, 1.0, 0.0] } else { [1.0_f32, 0.0, 0.0] };
    let b1 = norm_v([
        up[1] * t_dir[2] - up[2] * t_dir[1],
        up[2] * t_dir[0] - up[0] * t_dir[2],
        up[0] * t_dir[1] - up[1] * t_dir[0],
    ]);
    let h = 0.025_f32;
    let (mut d_par, mut d_perp, mut iso_par, mut iso_perp) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for si in 0..8 {
        let sp = [0.22 + (si as f32) * 0.07, 0.30 - (si as f32) * 0.05, 0.18 + (si as f32) * 0.04];
        let add_p = |a: [f32; 3], b: [f32; 3], k: f32| [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
        d_par += (eval_particulate_fiber_grain(add_p(sp, t_dir, h), t_dir, 0.95, 0.95, 0.0, 1.22, 1.55, 6.0).grain
            - eval_particulate_fiber_grain(add_p(sp, t_dir, -h), t_dir, 0.95, 0.95, 0.0, 1.22, 1.55, 6.0).grain)
            .abs();
        d_perp += (eval_particulate_fiber_grain(add_p(sp, b1, h), t_dir, 0.95, 0.95, 0.0, 1.22, 1.55, 6.0).grain
            - eval_particulate_fiber_grain(add_p(sp, b1, -h), t_dir, 0.95, 0.95, 0.0, 1.22, 1.55, 6.0).grain)
            .abs();
        iso_par += (eval_particulate_fiber_grain(add_p(sp, t_dir, h), t_dir, 0.95, 0.0, 0.0, 1.22, 1.55, 6.0).grain
            - eval_particulate_fiber_grain(add_p(sp, t_dir, -h), t_dir, 0.95, 0.0, 0.0, 1.22, 1.55, 6.0).grain)
            .abs();
        iso_perp += (eval_particulate_fiber_grain(add_p(sp, b1, h), t_dir, 0.95, 0.0, 0.0, 1.22, 1.55, 6.0).grain
            - eval_particulate_fiber_grain(add_p(sp, b1, -h), t_dir, 0.95, 0.0, 0.0, 1.22, 1.55, 6.0).grain)
            .abs();
    }
    let aniso_ratio = d_perp / d_par.max(1e-5);
    let iso_ratio = iso_perp / iso_par.max(1e-5);
    assert!(aniso_ratio >= 3.0, "expected strong fiber anisotropy >= 3.0, got {}", aniso_ratio);
    assert!(iso_ratio <= 2.4, "expected near-isotropic baseline <= 2.4, got {}", iso_ratio);

    // 2. Parallel O(N) StrandSoA & naive PBD comparison
    let pool = ParallelPool::new(None);
    let mut coat = StrandSoA::spawn_coat(256, 8, [0.0, 0.0, 0.0], 0.95, 0.09, 5);
    let cst = coat.step_parallel(&pool, &field, &[[0.0, 0.0, 0.0]], 0.016, 0.25, 0.35, 3);
    assert!(cst.max_stretch_err < 0.01 && cst.mean_alignment > 0.35);
    let sbench = bench_strands_vs_naive_pbd(&pool, 2048, 8);
    assert!(sbench.stable && sbench.accel_vs_pbd > 1.0, "sbench={:?}", sbench);

    // 3. Oriented VolParticulate filament in EcstaticaHF renderer & hf_zbuf occlusion
    let (w, h_px) = (128usize, 96usize);
    let cam = CameraFrame::build([0.0, 2.2, 6.0], [0.0, 2.2, 0.0], 0.90, w, h_px);
    let mut rp = ModelSceneState::new(0, 0).render_params(&cam);
    rp.bloom_strength = 0.0;
    rp.dof_strength = 0.0;
    let mut rend = CpuEcstaticaRenderer::new(w, h_px);
    let track = TrackSpline::empty();
    let empty_soa = EllipsoidSoA::with_capacity(0);

    let mut grid_bg = TileGrid::new(w, h_px);
    rend.render_parallel(&pool, &cam, &empty_soa, &track, &mut grid_bg, &rp, &[], None);
    let bg_px = rend.rgba8.clone();

    let strand_mote = VolParticulate {
        pos: [0.0, 2.2, 1.5],
        vel: [4.0, 0.0, 0.0],
        radius: 0.14,
        alpha: 0.90,
        temp: 1.0,
        sub_grain: 1.2,
        col: [1.6, 0.85, 0.18],
        lineiness: 0.92,
    };
    let mut grid_fil = TileGrid::new(w, h_px);
    grid_fil.set_volumes(&[], &[strand_mote]);
    rend.render_parallel(&pool, &cam, &empty_soa, &track, &mut grid_fil, &rp, &[], None);
    let mut lit_cols = 0usize;
    for x in 0..w {
        let p_id = (48 * w + x) * 4;
        if (rend.rgba8[p_id] as i32 - bg_px[p_id] as i32).abs() > 8 {
            lit_cols += 1;
        }
    }
    assert!(lit_cols >= 6, "oriented horizontal filament should span >= 6 cols, got {}", lit_cols);

    // Put an opaque ellipsoid IN FRONT of the filament and verify hf_zbuf occludes it completely
    let mut occ_soa = EllipsoidSoA::with_capacity(4);
    occ_soa.push(EllipsoidDesc {
        center: [0.0, 2.2, 3.1],
        radii: [1.2, 1.2, 0.7],
        color: [0.04, 0.04, 0.05],
        rough: 0.9,
        ..Default::default()
    });
    let mut grid_occ_only = TileGrid::new(w, h_px);
    rend.render_parallel(&pool, &cam, &occ_soa, &track, &mut grid_occ_only, &rp, &[], None);
    let occ_only_px = rend.rgba8.clone();

    let mut grid_occ_fil = TileGrid::new(w, h_px);
    grid_occ_fil.set_volumes(&[], &[strand_mote]);
    rend.render_parallel(&pool, &cam, &occ_soa, &track, &mut grid_occ_fil, &rp, &[], None);
    let center_id = (48 * w + 64) * 4;
    let occ_diff = (rend.rgba8[center_id] as i32 - occ_only_px[center_id] as i32).abs()
        + (rend.rgba8[center_id + 1] as i32 - occ_only_px[center_id + 1] as i32).abs()
        + (rend.rgba8[center_id + 2] as i32 - occ_only_px[center_id + 2] as i32).abs();
    assert!(occ_diff <= 2, "filament behind opaque ellipsoid must be Z-occluded, diff={}", occ_diff);

    // 4. Verify std/fiber components execute cleanly in StackC VM
    let root = std::path::PathBuf::from(ws_root());
    let tmp_sc = std::env::temp_dir().join(format!("stackc_hf_fiber_{}.sc", std::process::id()));
    let sc_src = r#"@app(name: "hf_fiber_test", version: "1.0", kind: "console");
@sandbox(offline, strict_files);
@mem(8KB);
@cache(2KB);
@call(2KB, mode: bitframe);

include "std/fiber" as fb;

@components {
  fb: +[hf_fiber_aniso_frame, hf_fiber_comb_tangent, hf_fiber_particulate_grain, hf_fiber_strand_id, hf_fiber_clump_ao, hf_fiber_micro_normal, hf_fiber_fur_coat_shade, hf_fiber_wind_strand_pos];
}

@budget(mem: 4KB, cache: 512B, call: 1KB)
functio main() -> f64 {
  w_p = vec3(0.45, 0.35, 0.25);
  w_n = normalize(vec3(0.25, 0.90, 0.35));
  w_b = fb.hf_fiber_aniso_frame(in w_n, in vec3(0.0, 1.0, 0.0));
  w_t = fb.hf_fiber_comb_tangent(in w_n, in vec3(0.2, -0.85, 0.3), in 0.4, in w_p);
  f_g = fb.hf_fiber_particulate_grain(in w_p, in w_t, in 0.9, in 0.92, in 0.1, in 1.22, in 1.55);
  f_id = fb.hf_fiber_strand_id(in w_p, in w_t, in 36.0, in 0.92);
  f_ao = fb.hf_fiber_clump_ao(in w_p, in w_t, in 28.0, in 0.92);
  w_mn = fb.hf_fiber_micro_normal(in w_n, in w_t, in w_p, in 36.0, in 0.14, in 0.92);
  w_sh = fb.hf_fiber_fur_coat_shade(in w_mn, in w_t, in normalize(vec3(0.1, 0.4, 0.9)), in normalize(vec3(0.5, 0.8, 0.3)), in vec3(0.7, 0.45, 0.22), in w_p, in 0.44, in 0.92, in 1.22, in 1.55);
  w_tip = fb.hf_fiber_wind_strand_pos(in w_p, in w_t, in vec3(0.3, 0.05, 0.1), in 1.4, in 0.25, in 1.0, in 0.5);
  return length(w_b) + f_g + f_id + f_ao + length(w_sh) + length(w_tip);
}
"#;
    std::fs::write(&tmp_sc, sc_src).expect("write temp hf_fiber sc");
    let stackc_exe = sibling_bin_exe("stackc");
    let sc_out = std::process::Command::new(&stackc_exe)
        .current_dir(&root)
        .args(["run", tmp_sc.to_str().unwrap()])
        .output()
        .expect("run stackc on temp hf_fiber sc");
    let _ = std::fs::remove_file(&tmp_sc);
    assert!(
        sc_out.status.success(),
        "stackc std/fiber test failed: stderr={}\nstdout={}",
        String::from_utf8_lossy(&sc_out.stderr),
        String::from_utf8_lossy(&sc_out.stdout)
    );

    // 5. Verify sc_top_runs L:fiber & Y:hfpart(fiber)
    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let batch_out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", "L:fiber;; Y:hfpart(fiber)"])
        .output()
        .expect("run sc_top_runs L:fiber & Y:hfpart(fiber)");
    let stdout = String::from_utf8_lossy(&batch_out.stdout);
    let stderr = String::from_utf8_lossy(&batch_out.stderr);
    assert!(batch_out.status.success(), "stderr={}\nstdout={}", stderr, stdout);
    assert!(stdout.contains("0|L|fiber|mod=std/fiber|count=9|") && stdout.contains("fiber_preset_aniso_lut"), "{}", stdout);
    assert!(
        stdout.contains("1|Y|HFPART|OK|mode=fiber|aniso=")
            && stdout.contains("vs_pbd=")
            && stdout.contains("stable=Y"),
        "{}",
        stdout
    );
}


#[test]
fn test_sc_top_runs_multi_subsystem_opt_planner() {
    use stackc::ecstatica_engine::ParallelPool;
    use stackc_ai::msop_planner::{
        compute_impact, diff_snapshots, generate_opt_plan, load_snapshot, run_msop_scan,
        run_research_sweep, save_snapshot,
    };

    let root = std::path::PathBuf::from(ws_root());
    let pool = ParallelPool::new(Some(4));

    // 1. Coupling graph impact & topological waves
    let imp = compute_impact(&["optimizer".to_string(), "ecstatica_engine".to_string()]);
    assert!(imp.needs_visual_audit);
    assert!(imp.impacted_nodes.contains(&"sc_games".to_string()));
    assert!(imp.impacted_nodes.contains(&"sae_bundles".to_string()));
    assert!(imp.test_filters.contains(&"opt".to_string()));
    assert!(imp.test_filters.contains(&"ecstatica_hf_models".to_string()));
    assert!(!imp.waves.is_empty());

    // 2. Unified 8-subsystem fast scan + ROI plan
    let snap = run_msop_scan(&pool, true, None, None);
    assert_eq!(snap.subsystems.len(), 8, "{:?}", snap.subsystems);
    assert!(snap.overall_health >= 80, "health={} {:?}", snap.overall_health, snap.subsystems);
    assert_eq!(*snap.metrics.get("math_solvers.passed").unwrap_or(&0.0), 5.0);

    let plan = generate_opt_plan(&snap, 6, "all");
    if snap.overall_health < 95 {
        assert!(!plan.is_empty());
    }
    for i in 0..plan.len() {
        assert_eq!(plan[i].rank, i + 1);
        if i + 1 < plan.len() {
            assert!(
                plan[i].roi >= plan[i + 1].roi - 1e-12,
                "unsorted ROI: {} < {}",
                plan[i].roi,
                plan[i + 1].roi
            );
        }
    }

    // 3. Multi-axis research sweeps
    let sw_f = run_research_sweep(&pool, "fiber");
    let sw_h = run_research_sweep(&pool, "hyperfocal");
    let sw_s = run_research_sweep(&pool, "sae");
    assert!(sw_f.contains("MSOP|SWEEP|fiber|") && sw_f.contains("pareto=["), "{}", sw_f);
    assert!(sw_h.contains("MSOP|SWEEP|hyperfocal|") && sw_h.contains("best_gain="), "{}", sw_h);
    assert!(sw_s.contains("MSOP|SWEEP|sae|") && sw_s.contains("avg_ratio="), "{}", sw_s);

    // 4. Snapshot save/load + regression diff detection
    let snap_path = root.join(format!("target/msop_test_{}.txt", std::process::id()));
    let snap_str = snap_path.to_str().unwrap();
    save_snapshot(snap_str, &snap).expect("save snapshot");
    let loaded = load_snapshot(snap_str).expect("load snapshot");
    let _ = std::fs::remove_file(&snap_path);
    assert!(diff_snapshots(&loaded, &snap).contains("verdict=NEUTRAL"));

    let mut reg = snap.clone();
    let cur_ratio = snap.metrics.get("sae.avg_ratio").copied().unwrap_or(1.70);
    let cur_models_ms = snap.metrics.get("engine.models_avg_ms").copied().unwrap_or(15.0);
    reg.metrics.insert("sae.avg_ratio".into(), (cur_ratio - 0.45).max(0.50));
    reg.metrics.insert("engine.models_avg_ms".into(), cur_models_ms + 50.0);
    let reg_plan = generate_opt_plan(&reg, 6, "all");
    assert!(!reg_plan.is_empty(), "regressed snapshot must generate opt plan items");
    for i in 0..reg_plan.len() {
        assert_eq!(reg_plan[i].rank, i + 1);
        if i + 1 < reg_plan.len() {
            assert!(reg_plan[i].roi >= reg_plan[i + 1].roi - 1e-12);
        }
    }
    let diff_reg = diff_snapshots(&snap, &reg);
    assert!(diff_reg.contains("verdict=REGRESSED"), "{}", diff_reg);
    assert!(diff_reg.contains("sae.avg_ratio:") && diff_reg.contains("engine.models_avg_ms:"), "{}", diff_reg);

    // 5. CLI integration via sc_top_runs.exe
    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let batch_out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args([
            "--batch",
            "U:scan(fast);; U:plan(budget=6,mode=fast);; U:graph(impact=optimizer,ecstatica_engine);; U:sweep(sae);; Y:html_audit(all)",
        ])
        .output()
        .expect("run sc_top_runs U: batch");
    let stdout = String::from_utf8_lossy(&batch_out.stdout);
    let stderr = String::from_utf8_lossy(&batch_out.stderr);
    assert!(batch_out.status.success(), "stderr={}\nstdout={}", stderr, stdout);
    assert!(stdout.contains("0|U|SCAN|mode=fast|"), "{}", stdout);
    assert!(stdout.contains("1|U|PLAN|focus=all|"), "{}", stdout);
    assert!(stdout.contains("2|U|GRAPH|seeds=[optimizer,ecstatica_engine]|"), "{}", stdout);
    assert!(stdout.contains("3|U|MSOP|SWEEP|sae|"), "{}", stdout);
    assert!(stdout.contains("4|Y|HTML_AUDIT|SUMMARY|scope=all|"), "{}", stdout);
}

#[test]
fn test_sc_top_runs_deep_calc_and_msi_installer() {
    use stackc_ai::deep_calc::{
        apply_update_atomic, check_update, compute_target_threads, is_sc_top_runs_active,
        load_config, read_deep_calc_kb, BELOW_NORMAL_PRIORITY_CLASS, IDLE_PRIORITY_CLASS,
        ScTopRunsActiveGuard,
    };

    let root = std::path::PathBuf::from(ws_root());

    // 1. High-medium laptop power & CPU scaling policy (12 logical CPUs)
    let (ac_t, ac_duty, ac_prio, ac_pause) =
        compute_target_threads(12, true, 100, 10.0, 70, 35);
    assert_eq!((ac_t, ac_duty, ac_prio, ac_pause), (8, 70, BELOW_NORMAL_PRIORITY_CLASS, false));

    let (ac_busy_t, _, _, _) = compute_target_threads(12, true, 100, 55.0, 70, 35);
    assert_eq!(ac_busy_t, 4);

    let (bat_t, bat_duty, bat_prio, bat_pause) =
        compute_target_threads(12, false, 60, 10.0, 70, 35);
    assert_eq!((bat_t, bat_duty, bat_prio, bat_pause), (4, 40, IDLE_PRIORITY_CLASS, false));

    let (_, _, _, low_pause) = compute_target_threads(12, false, 20, 10.0, 70, 35);
    assert!(low_pause);

    // 2. Foreground sc_top_runs active lock & automatic yield signal
    {
        let _fg = ScTopRunsActiveGuard::acquire(&root);
        assert!(is_sc_top_runs_active(&root));
    }

    // 3. Verify sc_top_runs_deep_calc --self-check (including Win32 tray assets) and --once
    assert!(stackc_bot::deep_calc_tray::verify_tray_assets());
    let deep_exe = env!("CARGO_BIN_EXE_sc_top_runs_deep_calc");
    let sc = std::process::Command::new(deep_exe)
        .current_dir(&root)
        .arg("--self-check")
        .output()
        .expect("run sc_top_runs_deep_calc --self-check");
    let sc_out = String::from_utf8_lossy(&sc.stdout);
    assert!(
        sc.status.success()
            && sc_out.contains("DEEP_CALC_SELF_CHECK_OK|")
            && sc_out.contains("tray_ok=true"),
        "{}",
        sc_out
    );

    let cyc = std::process::Command::new(deep_exe)
        .current_dir(&root)
        .arg("--once")
        .output()
        .expect("run sc_top_runs_deep_calc --once");
    let cyc_out = String::from_utf8_lossy(&cyc.stdout);
    let cyc_err = String::from_utf8_lossy(&cyc.stderr);
    assert!(
        cyc.status.success() && cyc_out.contains("DEEP_CALC_CYCLE_OK|"),
        "status={:?}\nstdout={}\nstderr={}",
        cyc.status,
        cyc_out,
        cyc_err
    );

    let cfg = load_config(None);
    let kb = read_deep_calc_kb(&cfg);
    assert!(kb.exists && kb.cycle_id >= 1 && !kb.msop_line.is_empty(), "{:?}", kb);

    // 4. Offline SHA-256 atomic self-update simulation in temp dir
    let upd_dir = root.join(format!("target/deep_upd_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&upd_dir);
    std::fs::create_dir_all(&upd_dir).expect("mkdir upd_dir");
    let dst_exe = upd_dir.join("sc_top_runs_deep_calc.exe");
    let src_exe = upd_dir.join("new_release.exe");
    std::fs::copy(deep_exe, &dst_exe).expect("copy dst_exe");
    let mut patched = std::fs::read(deep_exe).expect("read deep_exe");
    patched.extend_from_slice(b"\x00STACKC_OFFLINE_UPD_MARKER_v13_10");
    std::fs::write(&src_exe, &patched).expect("write src_exe");

    let chk = check_update(&dst_exe, &src_exe);
    assert!(chk.available && chk.source_valid_pe, "{:?}", chk);
    let (updated, new_sha) =
        apply_update_atomic(&dst_exe, &src_exe, false, None).expect("apply_update_atomic");
    assert!(updated);
    assert_eq!(
        stackc::sae::sc_sha256_file(&dst_exe.to_string_lossy()),
        new_sha
    );
    let _ = std::fs::remove_dir_all(&upd_dir);

    // 5. Verify genuine MSI file + sc_top_runs U:deep(status) & U:deep(verify_msi)
    let msi_path = root.join("installer/sc_top_runs_deep_calc.msi");
    assert!(msi_path.is_file(), "missing {}", msi_path.display());
    let msi_bytes = std::fs::read(&msi_path).expect("read msi");
    assert!(msi_bytes.len() > 100_000);
    assert_eq!(&msi_bytes[..8], &[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]);

    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let batch_out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", "U:deep(status);; U:deep(verify_msi)"])
        .output()
        .expect("run sc_top_runs U:deep");
    let stdout = String::from_utf8_lossy(&batch_out.stdout);
    let stderr = String::from_utf8_lossy(&batch_out.stderr);
    assert!(batch_out.status.success(), "stderr={}\nstdout={}", stderr, stdout);
    assert!(stdout.contains("0|U|DEEP|OK|kb=true|") && stdout.contains("tray="), "{}", stdout);
    assert!(stdout.contains("1|U|DEEP|OK|action=verify_msi|present=Y|") && stdout.contains("ole_magic=true"), "{}", stdout);
}

#[test]
fn test_sc_top_runs_eccentricity_journal_and_4day_campaign() {
    use stackc_ai::eccentricity_journal::{
        advance_campaign_units, append_journal_entry, explore_eccentricities,
        read_journal_summary, read_recent_findings, seed_campaign,
    };
    use stackc::ecstatica_engine::ParallelPool;

    let root = std::path::PathBuf::from(ws_root());

    // 1. Creation & thread eccentricity exploration across real workspace
    let rep = explore_eccentricities(&root);
    assert!(rep.creations_scanned > 50, "creations={}", rep.creations_scanned);
    assert!(rep.threads.neural_notes >= 85, "notes={}", rep.threads.neural_notes);
    assert_eq!(rep.motifs.len(), 8);
    assert!(!rep.productive_eccentricities.is_empty());
    assert!(!rep.philosophy_tensions.is_empty());
    assert!(rep.mean_eccentricity > 0.0 && rep.mean_eccentricity <= 100.0);
    assert!(rep.philosophy_alignment > 0.0 && rep.philosophy_alignment <= 100.0);

    // 2. Journal round-trip & 4-day (12-stage, 28,800-unit) campaign inside isolated temp dir
    let tmp = root.join(format!("target/ecc_camp_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir tmp");

    let (e1, d_ecc1, d_aln1) =
        append_journal_entry(&tmp, &rep, "test_init", "initial test entry", &["u1".into()])
            .expect("append #1");
    assert_eq!(e1, 1);
    assert_eq!(d_ecc1, 0.0);
    assert_eq!(d_aln1, 0.0);
    let (e2, _, _) =
        append_journal_entry(&tmp, &rep, "test_follow", "second test entry", &[])
            .expect("append #2");
    assert_eq!(e2, 2);
    let jsum = read_journal_summary(&tmp);
    assert!(jsum.exists && jsum.entries == 2, "{:?}", jsum);

    let st0 = seed_campaign(&tmp, true).expect("seed_campaign");
    assert_eq!(st0.stages.len(), 12);
    let tot_units: usize = st0.stages.iter().map(|s| s.units_total).sum();
    let tot_hours: f64 = st0.stages.iter().map(|s| s.target_hours).sum();
    assert_eq!(tot_units, 28_800);
    assert!((tot_hours - 96.0).abs() < 1e-6);

    let pool = ParallelPool::new(Some(2));
    let (st1, compact) = advance_campaign_units(&tmp, &pool, 3).expect("advance_campaign_units");
    assert_eq!(st1.total_cycles, 3);
    assert!(st1.stages[0].units_done == 3 && st1.total_discoveries >= 1);
    assert!(compact.contains("day=1/4") && compact.contains("units=3/28800"), "{}", compact);
    let finds = read_recent_findings(&tmp, 10);
    assert!(!finds.is_empty());

    let _ = std::fs::remove_dir_all(&tmp);

    // 3. CLI end-to-end verification on sc_top_runs & sc_top_runs_deep_calc
    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", "U:eccentricity(top=5);; U:campaign(status)"])
        .output()
        .expect("run sc_top_runs U:eccentricity");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("0|U|ECC|OK|creations="), "{}", stdout);
    assert!(stdout.contains("1|U|CAMPAIGN|OK|day="), "{}", stdout);

    let deep_exe = env!("CARGO_BIN_EXE_sc_top_runs_deep_calc");
    let d_out = std::process::Command::new(deep_exe)
        .current_dir(&root)
        .arg("--campaign-status")
        .output()
        .expect("run sc_top_runs_deep_calc --campaign-status");
    let d_stdout = String::from_utf8_lossy(&d_out.stdout);
    assert!(d_out.status.success() && d_stdout.contains("DEEP_CALC_CAMPAIGN_OK|"), "{}", d_stdout);
}

#[test]
fn test_sc_top_runs_multiweek_opt_missions_and_good_results() {
    use stackc_ai::deep_opt_missions::{
        advance_opt_missions, harvest_good_results, read_good_results,
        read_good_results_summary, seed_opt_missions,
    };
    use stackc::ecstatica_engine::ParallelPool;

    let root = std::path::PathBuf::from(ws_root());
    let tmp = root.join(format!("target/opt_miss_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir tmp");

    let st0 = seed_opt_missions(&tmp, true).expect("seed_opt_missions");
    assert_eq!(st0.missions.len(), 9);
    let tot_units: usize = st0.missions.iter().map(|m| m.units_total).sum();
    let tot_hrs: f64 = st0.missions.iter().map(|m| m.target_hours).sum();
    assert_eq!(tot_units, 135_000);
    assert!((tot_hrs - 504.0).abs() < 1e-6);

    let pool = ParallelPool::new(Some(2));
    let (st1, maybe_gr, compact) =
        advance_opt_missions(&tmp, &pool, 9).expect("advance_opt_missions");
    assert_eq!(st1.total_units_run, 9);
    assert!(st1.missions.iter().all(|m| m.units_done == 1));
    assert!(st1.total_good_results >= 1 && maybe_gr.is_some());
    assert!(compact.contains("missions=9/9") && compact.contains("units=9/135000"), "{}", compact);

    let new_rows = read_good_results(&tmp, true, 20);
    assert!(!new_rows.is_empty());
    let harvested = harvest_good_results(&tmp).expect("harvest");
    assert_eq!(harvested, new_rows.len());
    let sum_after = read_good_results_summary(&tmp);
    assert_eq!(sum_after.new_count, 0);
    assert_eq!(sum_after.harvested_count, new_rows.len());

    let _ = std::fs::remove_dir_all(&tmp);

    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", "U:results(status);; U:deep(status)"])
        .output()
        .expect("run sc_top_runs U:results");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("0|U|RESULTS|OK|"), "{}", stdout);
    assert!(stdout.contains("good_results="), "{}", stdout);

    let deep_exe = env!("CARGO_BIN_EXE_sc_top_runs_deep_calc");
    let d_out = std::process::Command::new(deep_exe)
        .current_dir(&root)
        .arg("--results")
        .output()
        .expect("run sc_top_runs_deep_calc --results");
    let d_stdout = String::from_utf8_lossy(&d_out.stdout);
    assert!(d_out.status.success() && d_stdout.contains("DEEP_CALC_RESULTS_OK|"), "{}", d_stdout);
}

#[test]
fn test_sae_installer_and_runner_loads_all_24_demos_and_games() {
    let root = std::path::PathBuf::from(ws_root());
    let sae_inst = root.join("sae_installer.exe");
    assert!(sae_inst.is_file(), "missing {}", sae_inst.display());

    let tmp_lib = root.join(format!("target/sae_full_24_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_lib);
    std::fs::create_dir_all(&tmp_lib).expect("mkdir tmp_lib");

    let inst_out = std::process::Command::new(&sae_inst)
        .current_dir(&root)
        .args([
            "--install",
            "--no-system",
            "--src-dir",
            ".",
            "--lib-dir",
            tmp_lib.to_str().unwrap(),
        ])
        .output()
        .expect("run sae_installer --install");
    let inst_stdout = String::from_utf8_lossy(&inst_out.stdout);
    assert!(
        inst_out.status.success() && inst_stdout.contains("\"ok\":true"),
        "stdout={} stderr={}",
        inst_stdout,
        String::from_utf8_lossy(&inst_out.stderr)
    );

    let inst_runner = tmp_lib.join("medium/base_exs/sae_runner.exe");
    let inst_front = tmp_lib.join("medium/base_exs/sae_runner_front_end.exe");
    assert!(inst_runner.is_file() && inst_front.is_file());

    let mut sai_files = Vec::new();
    for dir in ["games", "examples"] {
        for ent in std::fs::read_dir(root.join(dir)).expect("read_dir").flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) == Some("sai") {
                sai_files.push(p);
            }
        }
    }
    sai_files.sort();
    assert_eq!(sai_files.len(), 25, "expected 25 .sai bundles");

    for sai in &sai_files {
        let out = std::process::Command::new(&inst_runner)
            .current_dir(&root)
            .args([
                "--install-sai",
                sai.to_str().unwrap(),
                "--lib-dir",
                tmp_lib.to_str().unwrap(),
            ])
            .output()
            .expect("install-sai");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("\"ok\":true"),
            "failed {} => {}",
            sai.display(),
            stdout
        );
    }

    let mut installed_saes = Vec::new();
    for ent in std::fs::read_dir(&tmp_lib).expect("read tmp_lib").flatten() {
        let p = ent.path();
        if p.extension().and_then(|e| e.to_str()) == Some("sae") {
            installed_saes.push(p);
        }
    }
    installed_saes.sort();
    assert_eq!(installed_saes.len(), 25, "expected 25 distinct installed .sae slugs");

    for sae in &installed_saes {
        let v = std::process::Command::new(&inst_runner)
            .args(["--verify", sae.to_str().unwrap()])
            .output()
            .expect("verify");
        let v_out = String::from_utf8_lossy(&v.stdout);
        assert!(v.status.success() && v_out.contains("VERIFY SAE OK"), "{} => {}", sae.display(), v_out);

        let st = std::process::Command::new(&inst_runner)
            .args(["--ai-cmd", "status", sae.to_str().unwrap()])
            .output()
            .expect("status");
        let st_out = String::from_utf8_lossy(&st.stdout);
        assert!(
            st.status.success() && (st_out.contains('{') || st_out.contains("ok=true")) && !st_out.contains("invalid SLZ1") && !st_out.contains("ERR:"),
            "{} => {}",
            sae.display(),
            st_out
        );

        let sm = std::process::Command::new(&inst_runner)
            .args(["--ai-cmd", "smoke", sae.to_str().unwrap()])
            .output()
            .expect("smoke");
        let sm_out = String::from_utf8_lossy(&sm.stdout);
        assert!(
            sm.status.success() && !sm_out.contains("invalid SLZ1") && !sm_out.contains("ERR:sae_"),
            "{} => {}",
            sae.display(),
            sm_out
        );
    }

    let fe = std::process::Command::new(&inst_front)
        .args(["--smoke-test", "--lib-dir", tmp_lib.to_str().unwrap()])
        .output()
        .expect("front-end smoke");
    let fe_out = String::from_utf8_lossy(&fe.stdout);
    assert!(fe.status.success() && fe_out.contains("SAE FRONT END SMOKE TEST OK"), "{}", fe_out);

    let _ = std::fs::remove_dir_all(&tmp_lib);
}

#[test]
fn test_ecstatica_hf_unified_hyperfocal_suite() {
    use stackc::ecstatica_engine::{CpuEcstaticaRenderer, ParallelPool, TileGrid};
    use stackc::ecstatica_models::{ModelKind, ModelSceneState};
    use stackc::hf_particulate::FieldControllerKind;
    use stackc::solis_shaders::ECSTATICA_FS;
    use stackc::solis_world::{GameState, InputState};

    let pool = ParallelPool::new(Some(4));
    let mut rend = CpuEcstaticaRenderer::new(320, 180);
    let mut grid = TileGrid::new(320, 180);
    let mut st = ModelSceneState::new(0, 0);

    for mi in 0..3 {
        st.switch_model(ModelKind::from_index(mi));
        st.step(0.016);
        assert_eq!(st.active_tris(), 0);
        assert_eq!(st.active_ellipsoids(), 0);
        assert!(st.last_field_diag.div_after <= st.last_field_diag.div_before);
        assert!(st.last_strand_stats.n_strands >= 12);
        assert!(st.last_strand_stats.max_stretch_err < 1e-3);

        let cam = st.camera_frame(320, 180);
        let rp = st.render_params(&cam);
        grid.set_volumes(&st.plumes, &st.motes);
        let _ = rend.render_parallel_with_tsplines(
            &pool, &cam, &st.tsplines, &st.track, &mut grid, &rp, &st.lanterns, None,
        );
        let ts = rend.last_tspline_stats;
        assert_eq!(ts.march_steps, 0);
        assert!(ts.quant_bits >= 8, "quant_bits={}", ts.quant_bits);
        assert_eq!(
            ts.cascade_near + ts.cascade_mid + ts.cascade_far,
            ts.visible_patches,
            "cascade counts must match visible patches"
        );
        let caps = rend.hf_engine_capabilities(rp.ecc, rp.focus);
        assert!(
            caps.tspline_analytic
                && caps.swar_bt_cull
                && caps.morton23_snake
                && caps.hf_z_unified
                && caps.fullview_cascade
                && caps.macro_relief
                && caps.fiber_aniso_lut
                && caps.confocal_caustics
                && caps.hopf_s3_rim
                && caps.zero_tris
                && caps.zero_ellips
                && caps.zero_march
                && caps.pou_err <= 1e-15
        );
    }

    let mut game = GameState::new(0, 0);
    game.step(0.016, InputState { throttle: 1.0, brake: 0.0, steer: 0.2, boost: true, drift: false });
    assert!(
        game.field_controllers
            .iter()
            .any(|c| c.kind == FieldControllerKind::HairComb),
        "Solis Drift must arm HairComb airflow controller"
    );
    assert!(game.hair_strands.n_strands >= 4);
    assert!(game.last_strand_stats.max_stretch_err < 1e-3);

    for marker in [
        "hfZEncode",
        "hfZToCoc",
        "hfFullviewCascade",
        "hfMacroRelief",
        "hfFiberAnisoGrain",
        "hfConfocalCaustic",
    ] {
        assert!(ECSTATICA_FS.contains(marker), "missing GLSL helper {}", marker);
    }
}

#[test]
fn test_sae_sai_msi_installer_and_auto_updater() {
    use std::fs;
    use std::path::PathBuf;
    use std::process::Command;
    use stackc_bot::deep_calc_tray::encode_ico_32x32;
    use stackc::sae;
    use stackc::sae_updater::{
        check_pending_updates, default_config_for_dir, sync_all,
    };
    use stackc::sae_updater_tray::{
        generate_sae_icon_rgba, verify_updater_tray_assets, SaeTrayState,
    };

    assert!(verify_updater_tray_assets(), "tray asset verification failed");
    let ico = encode_ico_32x32(&generate_sae_icon_rgba(SaeTrayState::Synced));
    assert_eq!(&ico[0..6], &[0, 0, 1, 0, 1, 0]);
    assert!(ico.len() > 4200);

    let root = PathBuf::from(ws_root());
    let pid = std::process::id();
    let scratch_rel = format!("target/sae_msi_upd_test_{}", pid);
    let scratch = root.join(&scratch_rel);
    let _ = fs::remove_dir_all(&scratch);

    // 1. Sync real workspace into isolated temp install_dir & temp sae_lib
    let inst_dir = scratch.join("install_dir");
    let lib_dir = scratch.join("sae_lib");
    let cfg = default_config_for_dir(&inst_dir, &root);
    let mut real_cfg = cfg.clone();
    real_cfg.sae_lib_dir = lib_dir.clone();

    let sum = sync_all(&real_cfg, true, false, false);
    assert!(
        sum.errors.is_empty(),
        "sync_all had errors: {:?}",
        sum.errors
    );
    assert_eq!(sum.apps_total, 25, "expected 25 unique .sai slugs");
    assert_eq!(sum.apps_ready, 25, "expected 25 ready apps");
    assert_eq!(sum.apps_updated, 25, "expected 25 updated apps on clean lib");
    assert!(
        sum.runners_ready >= 3,
        "expected >=3 ready runners, got {}",
        sum.runners_ready
    );

    let base_exs = lib_dir.join("medium").join("base_exs");
    for bin_name in ["sae_runner.exe", "sc_top_runs.exe", "sae_updater.exe"] {
        let p_inst = inst_dir.join(bin_name);
        let p_base = base_exs.join(bin_name);
        assert!(p_inst.is_file(), "missing {}", p_inst.display());
        assert!(p_base.is_file(), "missing {}", p_base.display());
        assert_eq!(
            sae::sc_sha256_file(&p_inst.to_string_lossy()),
            sae::sc_sha256_file(&p_base.to_string_lossy()),
            "runner sha mismatch between install_dir and base_exs for {}",
            bin_name
        );
    }
    fn count_files_rec(dir: &std::path::Path) -> usize {
        let mut n = 0;
        if let Ok(rd) = std::fs::read_dir(dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    n += count_files_rec(&p);
                } else if p.is_file() {
                    n += 1;
                }
            }
        }
        n
    }
    let med_whisker = lib_dir.join("medium").join("whisker_isle");
    assert!(med_whisker.is_dir(), "missing whisker_isle media dir");
    let whisker_sai_info =
        sae::sc_sae_inspect_sai(&root.join("games/whisker_isle.sai").to_string_lossy());
    let expected_media: usize = whisker_sai_info
        .split("\"media_count\":")
        .nth(1)
        .and_then(|rest| {
            let digits: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            digits.parse::<usize>().ok()
        })
        .unwrap_or(0);
    assert_eq!(
        count_files_rec(&med_whisker),
        expected_media,
        "expected {} whisker_isle media files matching games/whisker_isle.sai",
        expected_media
    );

    // Second sync should be idempotent (0 updates)
    let sum2 = sync_all(&real_cfg, false, false, false);
    assert_eq!(sum2.runners_updated, 0);
    assert_eq!(sum2.apps_updated, 0);
    let (pr, pa, _) = check_pending_updates(&real_cfg);
    assert_eq!(pr, 0, "expected 0 pending runner updates");
    assert_eq!(pa, 0, "expected 0 pending app updates");

    // 2. Live mutation test: mock workspace with updated runner binary AND updated .sai game bundle
    let mock_ws = scratch.join("mock_ws");
    let mock_inst = scratch.join("mock_inst");
    let mock_lib = scratch.join("mock_lib");
    fs::create_dir_all(mock_ws.join("games")).expect("mkdir mock games");
    fs::create_dir_all(mock_ws.join("examples")).expect("mkdir mock examples");
    fs::create_dir_all(mock_ws.join("target").join("release")).expect("mkdir mock release");

    fs::copy(root.join("sae_runner.exe"), mock_ws.join("sae_runner.exe")).expect("copy runner");
    fs::copy(
        sibling_bin_exe("sc_top_runs"),
        mock_ws.join("target").join("release").join("sc_top_runs.exe"),
    )
    .expect("copy sc_top_runs");
    if root.join("target").join("release").join("sae_updater.exe").is_file() {
        fs::copy(
            root.join("target").join("release").join("sae_updater.exe"),
            mock_ws.join("target").join("release").join("sae_updater.exe"),
        )
        .expect("copy sae_updater");
    }

    // Pack v1 sample .sai using sae_runner.exe as payload (clean offline PE)
    let v1_sae_rel = format!("{}/sample_v1.sae", scratch_rel);
    let v1_sai_rel = format!("{}/mock_ws/games/sample_upd.sai", scratch_rel);
    assert_eq!(
        sae::sc_sae_pack(
            &mock_ws.join("sae_runner.exe").to_string_lossy(),
            &root.join(&v1_sae_rel).to_string_lossy(),
            "{\"name\":\"sample_upd\",\"version\":\"1.0.0\",\"kind\":\"game\",\"offline\":true}",
            ""
        ),
        1,
        "sae_pack v1 failed"
    );
    let rename_sae = mock_ws.join("sample_upd.sae");
    fs::copy(root.join(&v1_sae_rel), &rename_sae).expect("copy sample_upd.sae");
    assert_eq!(
        sae::sc_sae_pack_sai(
            &rename_sae.to_string_lossy(),
            "",
            &root.join(&v1_sai_rel).to_string_lossy()
        ),
        1,
        "sae_pack_sai v1 failed"
    );

    let mut mock_cfg = default_config_for_dir(&mock_inst, &mock_ws);
    mock_cfg.sae_lib_dir = mock_lib.clone();

    let m1 = sync_all(&mock_cfg, true, false, false);
    assert!(m1.errors.is_empty(), "mock sync 1 errors: {:?}", m1.errors);
    assert_eq!(m1.apps_updated, 1);
    let inst_sae = mock_lib.join("sample_upd.sae");
    assert!(sae::sc_sae_verify(&inst_sae.to_string_lossy()));
    assert!(sae::sc_sae_inspect(&inst_sae.to_string_lossy()).contains("\"version\":\"1.0.0\""));

    // Mutate runner binary (trailing overlay preserves valid PE + --smoke-test)
    let mut runner_bytes = fs::read(mock_ws.join("sae_runner.exe")).expect("read mock runner");
    runner_bytes.extend_from_slice(b"SAE_RUNNER_UPDATE_V2");
    fs::write(mock_ws.join("sae_runner.exe"), &runner_bytes).expect("write mutated runner");
    let new_runner_sha = sae::sc_sha256_file(&mock_ws.join("sae_runner.exe").to_string_lossy());

    // Mutate sample_upd.sai to v2.0.0
    assert_eq!(
        sae::sc_sae_pack(
            &mock_ws.join("sae_runner.exe").to_string_lossy(),
            &rename_sae.to_string_lossy(),
            "{\"name\":\"sample_upd\",\"version\":\"2.0.0\",\"kind\":\"game\",\"offline\":true}",
            ""
        ),
        1,
        "sae_pack v2 failed"
    );
    assert_eq!(
        sae::sc_sae_pack_sai(
            &rename_sae.to_string_lossy(),
            "",
            &root.join(&v1_sai_rel).to_string_lossy()
        ),
        1,
        "sae_pack_sai v2 failed"
    );

    let m2 = sync_all(&mock_cfg, true, false, false);
    assert!(m2.errors.is_empty(), "mock sync 2 errors: {:?}", m2.errors);
    assert_eq!(m2.runners_updated, 1, "expected 1 runner update");
    assert_eq!(m2.apps_updated, 1, "expected 1 app update");
    assert_eq!(
        sae::sc_sha256_file(&mock_inst.join("sae_runner.exe").to_string_lossy()),
        new_runner_sha
    );
    assert_eq!(
        sae::sc_sha256_file(&mock_lib.join("medium/base_exs/sae_runner.exe").to_string_lossy()),
        new_runner_sha
    );
    assert!(sae::sc_sae_inspect(&inst_sae.to_string_lossy()).contains("\"version\":\"2.0.0\""));

    // 3. Verify consolidated sae_updater.exe --self-check + --smoke-test and build MSI
    let upd_exe = root.join("target/release/sae_updater.exe");
    assert!(upd_exe.is_file(), "missing {}", upd_exe.display());
    let sc_out = Command::new(&upd_exe)
        .current_dir(&root)
        .args(["--self-check"])
        .output()
        .expect("run sae_updater --self-check");
    let sc_stdout = String::from_utf8_lossy(&sc_out.stdout);
    assert!(
        sc_out.status.success()
            && sc_stdout.contains("SAE_UPDATER_SELF_CHECK_OK")
            && sc_stdout.contains("ui_ok=true"),
        "stdout={} stderr={}",
        sc_stdout,
        String::from_utf8_lossy(&sc_out.stderr)
    );
    let sm_out = Command::new(&upd_exe)
        .current_dir(&root)
        .args(["--smoke-test", "--lib-dir", lib_dir.to_str().expect("lib_dir str")])
        .output()
        .expect("run sae_updater --smoke-test");
    let sm_stdout = String::from_utf8_lossy(&sm_out.stdout);
    assert!(
        sm_out.status.success() && sm_stdout.contains("SAE FRONT END SMOKE TEST OK"),
        "stdout={} stderr={}",
        sm_stdout,
        String::from_utf8_lossy(&sm_out.stderr)
    );

    let builder_exe = root.join("target/release/build_sae_msi.exe");
    assert!(
        builder_exe.is_file(),
        "missing {} (build release bins first)",
        builder_exe.display()
    );
    let test_msi = scratch.join("test_sae_sai_installer.msi");
    let msi_out = Command::new(&builder_exe)
        .current_dir(&root)
        .args([
            "--workspace",
            root.to_str().unwrap(),
            "--output",
            test_msi.to_str().unwrap(),
            "--version",
            "1.0.1",
        ])
        .output()
        .expect("run build_sae_msi.exe");
    let msi_stdout = String::from_utf8_lossy(&msi_out.stdout);
    assert!(
        msi_out.status.success() && msi_stdout.contains("MSI_BUILD_OK"),
        "stdout={} stderr={}",
        msi_stdout,
        String::from_utf8_lossy(&msi_out.stderr)
    );
    let msi_bytes = fs::read(&test_msi).expect("read generated msi");
    assert!(msi_bytes.len() > 500_000, "unexpected small msi: {}", msi_bytes.len());
    assert_eq!(
        &msi_bytes[..8],
        &[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1],
        "not a valid OLE Compound Document MSI"
    );

    let _ = fs::remove_dir_all(&scratch);
}

#[test]
fn test_deep_calc_live_batch_assessment_and_pruning() {
    use std::fs;
    use std::path::PathBuf;
    use stackc_ai::deep_batch_pruner::{
        assess_and_prune_batch, record_batch_op_outcomes, reset_prune_state,
    };
    use stackc_ai::deep_calc::compute_workspace_fingerprint;
    use stackc_ai::deep_opt_missions::{
        advance_opt_missions, prune_stagnant_missions, save_opt_missions, seed_opt_missions,
        unprune_missions,
    };
    use stackc::ecstatica_engine::ParallelPool;

    let root = PathBuf::from(ws_root());
    let ws = root.join(format!("target/deep_prune_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&ws);
    for d in ["src", "games", "examples", "stdlib"] {
        fs::create_dir_all(ws.join(d)).expect("mkdir");
    }
    fs::write(ws.join("src/sample.rs"), "pub fn v() -> i64 { 42 }\n").expect("write sample.rs");

    let fp = compute_workspace_fingerprint(&ws);
    let kb_txt = format!(
        "DCKB1|cycle=10|ts=1796500000|status=OK|elapsed_ms=10.0|ws_fp={}|deep_sha=a|runs_sha=b\n\
         HW|cpus=12|simd=avx2|power=AC|batt_pct=100|busy_pct=1.0|target_threads=8|duty=70%\n\
         FIBER|pts=80|min=9.80x|mean=12.00x|max=20.15x\n\
         HYPERFOCAL|pts=120|best_gain=4.54x|best_ratio=3.56x|max_rt_err=8.69e-5|bridge_dims=7/7\n\
         MSOP|overall_health=88|subsystems=8|scan_ms=50.0|plan_items=2\n\
         ENGINE|res=640x360|1T=100.0ms|8T=25.0ms\n\
         SAE|sae=24/24|sai=24/24|avg_ratio=1.75|rans=24/24|dup_grp=0|dup_reclaim=0B|stored=100B\n\
         SOLVER|ok=true|d2c=k4+k5|sat=rand150+xor120|altbt64=ok|poly_sides=16/16\n",
        fp
    );
    fs::write(ws.join("DEEP_CALC_KB.txt"), kb_txt).expect("write KB");

    let _ = seed_opt_missions(&ws, true).expect("seed missions");
    let _ = reset_prune_state(&ws);

    // 1. Batch assessment: duplicates + KB-covered ops before mutating op are pruned;
    //    uncached op + mutating op + audit AFTER mutating op are preserved!
    let batch1 = "U:sweep(fiber);; U:sweep(fiber);; A:audit(all);; C3:satbench;; O:src/sample.rs;; A:exec(games/clover_glen.sae, status);; A:audit(all)";
    let a1 = assess_and_prune_batch(&ws, batch1);
    assert!(a1.kb_fresh, "expected fresh KB match");
    assert_eq!(a1.original_count, 7);
    assert_eq!(a1.kept_ops.len(), 3, "kept={:?} pruned={:?}", a1.kept_ops, a1.pruned_ops);
    assert_eq!(a1.kept_ops[0], "O:src/sample.rs");
    assert_eq!(a1.kept_ops[1], "A:exec(games/clover_glen.sae, status)");
    assert_eq!(a1.kept_ops[2], "A:audit(all)");
    assert!(a1.pruned_ops.iter().any(|(op, r)| op == "U:sweep(fiber)" && r.contains("fresh_kb_covered:fiber")));
    assert!(a1.pruned_ops.iter().any(|(_, r)| r == "duplicate_in_batch"));

    // 2. Diminishing-returns zero-gain streak pruning & auto-reactivation on code edit
    for _ in 0..3 {
        record_batch_op_outcomes(
            &ws,
            &[("O:src/sample.rs".to_string(), "0|O|OK|fold=0".to_string())],
        )
        .expect("record outcomes");
    }
    let a2 = assess_and_prune_batch(&ws, "O:src/sample.rs;; U:deep(status)");
    assert_eq!(a2.kept_ops, vec!["U:deep(status)".to_string()]);
    assert!(
        a2.pruned_ops
            .iter()
            .any(|(op, r)| op == "O:src/sample.rs" && r.starts_with("saturated_zero_gain_streak=")),
        "pruned={:?}",
        a2.pruned_ops
    );

    // Mutate workspace source -> fingerprint changes -> O:src/sample.rs automatically unprunes!
    fs::write(
        ws.join("src/sample.rs"),
        "pub fn v() -> i64 { 99 }\npub fn w() -> i64 { 100 }\n",
    )
    .expect("edit sample.rs");
    let a3 = assess_and_prune_batch(&ws, "O:src/sample.rs");
    assert_eq!(a3.kept_ops, vec!["O:src/sample.rs".to_string()]);

    // 3. Stagnant mission pruning & unpruning
    let mut st = seed_opt_missions(&ws, false).expect("load missions");
    for (idx, m) in st.missions.iter_mut().enumerate() {
        m.units_done = 300;
        if idx < 2 {
            m.good_results_found = 12;
            m.last_good_unit = 295;
            m.baseline_score = 50.0;
            m.best_score = 220.0;
        } else {
            m.good_results_found = 1;
            m.last_good_unit = 10;
            m.baseline_score = 100.0;
            m.best_score = 101.0;
        }
    }
    save_opt_missions(&ws, &st).expect("save missions");
    let rep = prune_stagnant_missions(&ws, 120, false).expect("prune stagnant missions");
    assert!(!rep.pruned_now.is_empty(), "expected stagnant missions to prune");
    assert!(rep.active_ids.len() >= 2, "must always protect top 2 active missions");

    let (st_after, _, _) =
        advance_opt_missions(&ws, &ParallelPool::new(Some(2)), 4).expect("advance after prune");
    for m in &st_after.missions {
        if rep.pruned_now.iter().any(|(id, _)| id == &m.id) {
            assert_eq!(m.status, "PRUNED");
            assert_eq!(m.units_done, 300, "PRUNED mission {} must not advance", m.id);
        }
    }
    let restored = unprune_missions(&ws, "all").expect("unprune");
    assert_eq!(restored.len(), rep.pruned_now.len());

    let _ = fs::remove_dir_all(&ws);
}

#[test]
fn test_deep_calc_rolling_3week_opt_and_3day_creative_auto_rollover() {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};
    use stackc_ai::deep_calc::format_rolling_status;
    use stackc_ai::deep_opt_missions::{
        advance_opt_missions, save_opt_missions, seed_opt_missions, OPT_ROLLING_WINDOW_SECS,
        ROLLING_LEDGER_FILE,
    };
    use stackc_ai::eccentricity_journal::{
        advance_campaign_units, save_campaign, seed_campaign, tail_journal_headers,
        CREATIVE_ROLLING_WINDOW_SECS,
    };
    use stackc::ecstatica_engine::ParallelPool;

    let root = PathBuf::from(ws_root());
    let ws = root.join(format!("target/rolling_rollover_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&ws);
    for d in ["src", "games", "examples", "stdlib"] {
        fs::create_dir_all(ws.join(d)).expect("mkdir");
    }
    fs::write(ws.join("src/live.rs"), "pub fn gen1() -> i64 { 1 }\n").expect("write live.rs");

    let pool = ParallelPool::new(Some(2));
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(1_800_000_000);

    // 1. 3-Week Optimization auto-wakeup on code change + 21-day rollover + completion rollover
    let mut st0 = seed_opt_missions(&ws, true).expect("seed opt missions");
    assert!(st0.rolling && st0.epoch_gen == 1);
    for (idx, m) in st0.missions.iter_mut().enumerate() {
        if idx < 6 {
            m.status = "PRUNED".to_string();
        }
    }
    st0.last_ws_fp = "old_fingerprint_placeholder".to_string();
    save_opt_missions(&ws, &st0).expect("save with PRUNED");

    let (st_wake, _, _) = advance_opt_missions(&ws, &pool, 4).expect("wake advance");
    assert!(
        st_wake.missions.iter().all(|m| m.status != "PRUNED"),
        "workspace change must auto-waken PRUNED missions"
    );

    // Simulate 21-day window elapsed -> must automatically roll into Gen #2
    let mut st_exp = st_wake;
    st_exp.epoch_started_ts = now.saturating_sub(OPT_ROLLING_WINDOW_SECS + 15);
    save_opt_missions(&ws, &st_exp).expect("save expired 3w window");
    let (st_gen2, _, c_gen2) = advance_opt_missions(&ws, &pool, 2).expect("3w window rollover");
    assert_eq!(st_gen2.epoch_gen, 2, "expected Gen #2 after 3w window");
    assert_eq!(st_gen2.total_rollovers, 1);
    assert!(c_gen2.contains("|gen=2|roll=3w"), "{}", c_gen2);

    // Simulate all 8 missions completing -> must automatically roll into Gen #3
    let mut st_done = st_gen2;
    for m in &mut st_done.missions {
        m.units_done = m.units_total;
        m.status = "DONE".to_string();
    }
    save_opt_missions(&ws, &st_done).expect("save all DONE");
    let (st_gen3, _, c_gen3) = advance_opt_missions(&ws, &pool, 2).expect("3w completion rollover");
    assert_eq!(st_gen3.epoch_gen, 3, "expected Gen #3 after completion");
    assert_eq!(st_gen3.total_rollovers, 2);
    assert!(c_gen3.contains("|gen=3|roll=3w"), "{}", c_gen3);

    // 2. 3-Day Creative Exploration auto-rollover (72h window + stage completion)
    let mut c0 = seed_campaign(&ws, true).expect("seed campaign");
    assert!(c0.rolling && c0.epoch_gen == 1);
    c0.epoch_started_ts = now.saturating_sub(CREATIVE_ROLLING_WINDOW_SECS + 15);
    save_campaign(&ws, &c0).expect("save expired 3d campaign");

    let (c_gen2, camp_str2) = advance_campaign_units(&ws, &pool, 2).expect("3d window rollover");
    assert_eq!(c_gen2.epoch_gen, 2, "expected creative Gen #2");
    assert_eq!(c_gen2.total_rollovers, 1);
    assert!(camp_str2.contains("|gen=2|roll=3d"), "{}", camp_str2);

    let j_headers = tail_journal_headers(&ws, 5);
    assert!(
        j_headers.iter().any(|h| h.contains("rolling_3d_creative_gen_2")),
        "expected journal rollover entry: {:?}",
        j_headers
    );

    // Simulate all 12 creative stages completing -> must automatically roll into Gen #3
    let mut c_done = c_gen2;
    for s in &mut c_done.stages {
        s.units_done = s.units_total;
        s.status = "DONE".to_string();
    }
    save_campaign(&ws, &c_done).expect("save all creative stages DONE");
    let (c_gen3, camp_str3) = advance_campaign_units(&ws, &pool, 2).expect("3d completion rollover");
    assert_eq!(c_gen3.epoch_gen, 3, "expected creative Gen #3");
    assert_eq!(c_gen3.total_rollovers, 2);
    assert!(camp_str3.contains("|gen=3|roll=3d"), "{}", camp_str3);

    let ledger = fs::read_to_string(ws.join(ROLLING_LEDGER_FILE)).expect("read rolling ledger");
    assert!(ledger.contains("WAKEUP|"));
    assert!(ledger.contains("ROLL3W|"));
    assert!(ledger.contains("ROLL3D|"));

    let rstat = format_rolling_status(&ws);
    assert!(
        rstat.contains("opt_3w(gen=3,rolling=true,rolls=2")
            && rstat.contains("creative_3d(gen=3,rolling=true,rolls=2"),
        "{}",
        rstat
    );

    let _ = fs::remove_dir_all(&ws);
}

#[test]
fn test_deep_calc_progress_log_sync() {
    use stackc_ai::deep_batch_pruner::{
        append_progress_log_entry, is_deep_calc_related_op, is_deep_log_only_op,
        read_progress_log_tail, DEEP_CALC_PROGRESS_LOG_FILE,
    };

    assert!(is_deep_calc_related_op("U:deep(status)"));
    assert!(is_deep_calc_related_op("U:results(harvest)"));
    assert!(!is_deep_calc_related_op("A:audit(all)"));
    assert!(is_deep_log_only_op("U:deep(log, test note)"));
    assert!(is_deep_log_only_op("U:deep(log_tail,5)"));

    let root = std::path::PathBuf::from(ws_root());
    let tmp_ws = root.join(format!("target/deep_progress_log_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_ws);
    std::fs::create_dir_all(&tmp_ws).expect("mkdir tmp_ws");

    std::fs::write(
        tmp_ws.join("DEEP_CALC_KB.txt"),
        "DCKB1|cycle=77|ts=1796500000|status=OK\nMSOP|overall_health=91|subsystems=8\n",
    )
    .expect("write kb");

    let n1 = append_progress_log_entry(&tmp_ws, "sc_top_runs", "MILESTONE", "step one\nline")
        .expect("append entry 1");
    assert_eq!(n1, 1);
    let n2 = append_progress_log_entry(&tmp_ws, "sc_top_runs_deep_calc", "GOOD_RESULT", "best=3.5x")
        .expect("append entry 2");
    assert_eq!(n2, 2);

    let tail = read_progress_log_tail(&tmp_ws, 5);
    assert!(tail.iter().any(|l| l.contains("LIVE PROGRESS LOG (`deep calc.txt`)")));
    assert!(tail.iter().any(|l| l.contains("src=sc_top_runs|event=MILESTONE|kb_cycle=77|health=91|step one line")));
    assert!(tail.iter().any(|l| l.contains("src=sc_top_runs_deep_calc|event=GOOD_RESULT|kb_cycle=77|health=91|best=3.5x")));
    assert!(tmp_ws.join(DEEP_CALC_PROGRESS_LOG_FILE).is_file());

    let _ = std::fs::remove_dir_all(&tmp_ws);
}

#[test]
fn test_deep_calc_neural_quest_pruning() {
    use stackc_ai::deep_neural_quests::{
        apply_neural_quest_pruning, format_neural_status, load_or_init_neural_quests,
        sync_and_score_neural_quests, train_quest_feedback, NEURAL_QUESTS_FILE,
    };
    use stackc_ai::deep_opt_missions::{load_or_seed_opt_missions, save_opt_missions};
    use stackc_ai::eccentricity_journal::{advance_campaign_units, seed_campaign};
    use stackc::ecstatica_engine::ParallelPool;

    let root = std::path::PathBuf::from(ws_root());
    let ws = root.join(format!("target/deep_neural_quests_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ws);
    std::fs::create_dir_all(&ws).expect("mkdir ws");

    std::fs::write(
        ws.join("DEEP_CALC_KB.txt"),
        "DCKB1|cycle=55|ts=1796500000|status=OK\nMSOP|overall_health=99|subsystems=8\nSAE|sae=24/24|sai=24/24|rans=24/24\n",
    )
    .expect("write kb");

    // Seed campaign and opt missions cleanly in isolated test dir
    let _ = seed_campaign(&ws, true).expect("seed campaign");
    let mut opt = load_or_seed_opt_missions(&ws);
    // Make `opt_sae_rans_codec_tune` look stagnant & KB-covered while top missions stay productive
    if let Some(m) = opt.missions.iter_mut().find(|m| m.id == "opt_sae_rans_codec_tune") {
        m.units_done = 480;
        m.last_good_unit = 40;
        m.good_results_found = 0;
        m.best_score = m.baseline_score;
    }
    for (idx, m) in opt.missions.iter_mut().enumerate() {
        if m.id != "opt_sae_rans_codec_tune" {
            m.units_done = 220;
            m.last_good_unit = 215;
            m.good_results_found = 8 - idx.min(5);
            m.best_score = m.baseline_score * 2.5;
        }
    }
    save_opt_missions(&ws, &opt).expect("save opt");

    let st0 = sync_and_score_neural_quests(&ws).expect("sync neural quests");
    assert_eq!(st0.quests.len(), 21, "expected 9 opt + 12 creative quests");
    assert!(ws.join(NEURAL_QUESTS_FILE).is_file());

    let sae_q = st0
        .quests
        .iter()
        .find(|q| q.id == "opt_sae_rans_codec_tune")
        .expect("sae quest");
    assert_eq!(sae_q.verdict, "REDUNDANT", "expected REDUNDANT for covered stagnant quest: {:?}", sae_q);

    // Apply pruning: opt_sae_rans_codec_tune gets pruned, top-2 productive missions remain ACTIVE
    let prep = apply_neural_quest_pruning(&ws, false).expect("apply prune");
    assert!(
        prep.pruned_now.iter().any(|(id, _, _)| id == "opt_sae_rans_codec_tune"),
        "expected opt_sae_rans_codec_tune pruned: {:?}",
        prep
    );
    let opt_after = load_or_seed_opt_missions(&ws);
    let pruned_cnt = opt_after.missions.iter().filter(|m| m.status == "PRUNED").count();
    assert!(pruned_cnt >= 1 && opt_after.missions.iter().filter(|m| m.status != "PRUNED").count() >= 2);

    // Train online feedback: negative redundancy feedback unprunes and lowers p_red
    let train_keep = train_quest_feedback(&ws, "opt_sae_rans_codec_tune", 0.0, "test_keep")
        .expect("train keep");
    assert!(train_keep.unpruned);
    assert!(train_keep.p_after < train_keep.p_before, "{:?}", train_keep);

    let train_red = train_quest_feedback(&ws, "opt_sae_rans_codec_tune", 1.0, "test_red")
        .expect("train red");
    assert!(train_red.p_after > train_red.p_before, "{:?}", train_red);

    // Verify campaign advance skips PRUNED stages cleanly
    let pool = ParallelPool::new(Some(2));
    let (_, _) = advance_campaign_units(&ws, &pool, 1).expect("advance campaign");
    let st_loaded = load_or_init_neural_quests(&ws);
    let status_line = format_neural_status(&st_loaded);
    assert!(status_line.contains("quests=21|"), "{}", status_line);

    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn test_deep_calc_neural_pipe_queue_optimization() {
    use stackc_ai::deep_batch_pruner::DEEP_CALC_PROGRESS_LOG_FILE;
    use stackc_ai::deep_neural_pipe::{
        enqueue_pipe_request, format_pipe_status, load_or_init_neural_pipe, observe_batch_requests,
        promote_pipe_tasks, select_next_pipe_tasks, sync_and_score_neural_pipe,
        train_pipe_feedback, NEURAL_PIPE_FILE,
    };
    use stackc_ai::deep_neural_quests::{apply_neural_quest_pruning, sync_and_score_neural_quests};
    use stackc_ai::deep_opt_missions::{
        advance_opt_missions, load_or_seed_opt_missions, save_opt_missions,
    };
    use stackc_ai::eccentricity_journal::seed_campaign;
    use stackc::ecstatica_engine::ParallelPool;

    let root = std::path::PathBuf::from(ws_root());
    let ws = root.join(format!("target/deep_neural_pipe_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ws);
    std::fs::create_dir_all(&ws).expect("mkdir ws");

    std::fs::write(
        ws.join("DEEP_CALC_KB.txt"),
        concat!(
            "DCKB1|cycle=77|ts=1796500000|status=OK\n",
            "MSOP|overall_health=89|subsystems=8\n",
            "ENGINE|res=640x360|1T=35.0ms|8T=6.5ms|speedup=5.38x|max_tile=0.22ms|models_avg=9.2ms\n",
            "SAE|sae=24/24|sai=24/24|avg_ratio=1.88|rans=24/24|dup_grp=3|dup_reclaim=562066B|stored=5905747B\n",
            "SOLVER|ok=true|d2c=k4+k5|sat=rand150+xor120|altbt64=ok|poly_sides=16/16\n",
            "PLAN|rank=1|w=1|sub=engine|id=simd_sdf_models_tile_tail|roi=4.10|gain=4-wide SIMD SDF ray packet|oracle=Y:ecstatica(models_profile)|test=ecstatica\n",
            "PLAN|rank=2|w=2|sub=compiler|id=compiler_cache_region_inlining|roi=2.85|gain=cache region inlining|oracle=O:all|test=opt\n"
        ),
    )
    .expect("write kb");

    let _ = seed_campaign(&ws, true).expect("seed campaign");
    let mut opt = load_or_seed_opt_missions(&ws);
    if let Some(m) = opt.missions.iter_mut().find(|m| m.id == "opt_sae_rans_codec_tune") {
        m.units_done = 480;
        m.last_good_unit = 40;
        m.good_results_found = 0;
        m.best_score = m.baseline_score;
    }
    for (idx, m) in opt.missions.iter_mut().enumerate() {
        if m.id != "opt_sae_rans_codec_tune" {
            m.units_done = 220;
            m.last_good_unit = 215;
            m.good_results_found = 8 - idx.min(5);
            m.best_score = m.baseline_score * 2.5;
        }
    }
    save_opt_missions(&ws, &opt).expect("save opt");

    let _ = sync_and_score_neural_quests(&ws).expect("sync neural quests");
    let _ = apply_neural_quest_pruning(&ws, false).expect("prune neural quests");

    let st0 = sync_and_score_neural_pipe(&ws).expect("sync neural pipe");
    let pipe_txt = std::fs::read_to_string(ws.join(NEURAL_PIPE_FILE)).expect("read DNPQ1");
    assert!(pipe_txt.starts_with("DNPQ1|"), "{}", pipe_txt);
    assert!(
        st0.tasks.iter().any(|t| t.id == "simd_sdf_models_tile_tail" && t.verdict == "ADMIT"),
        "expected simd_sdf_models_tile_tail ADMIT: {:?}",
        st0.tasks
    );

    // Request targeting pruned SAE quest vs active high-headroom engine request
    let sae_req = enqueue_pipe_request(&ws, "user_req", "sae", "U:sweep(sae)", 1.5, "test_redundant")
        .expect("enqueue sae");
    let eng_req = enqueue_pipe_request(
        &ws,
        "user_req",
        "engine",
        "Y:ecstatica(models_profile)",
        3.8,
        "test_active",
    )
    .expect("enqueue engine");
    assert!(
        sae_req.p_admit < eng_req.p_admit,
        "expected pruned sae request ({:.3}) < active engine ({:.3})",
        sae_req.p_admit,
        eng_req.p_admit
    );

    // Observe repeated batch request increments req_cnt
    let obs_cnt = observe_batch_requests(&ws, &["Y:ecstatica(models_profile)".to_string()])
        .expect("observe batch");
    assert_eq!(obs_cnt, 1);
    let st_after_obs = load_or_init_neural_pipe(&ws);
    let eng_after_obs = st_after_obs
        .tasks
        .iter()
        .find(|t| t.id == eng_req.id)
        .expect("eng task after obs");
    assert!(eng_after_obs.req_cnt >= 2, "expected incremented req_cnt: {:?}", eng_after_obs);

    // Online SGD feedback training
    let tr_pos = train_pipe_feedback(&ws, &sae_req.id, 1.0, "test_pos").expect("train pos");
    assert!(tr_pos.p_after > tr_pos.p_before, "{:?}", tr_pos);
    let tr_neg = train_pipe_feedback(&ws, &sae_req.id, 0.0, "test_neg").expect("train neg");
    assert!(tr_neg.p_after < tr_neg.p_before, "{:?}", tr_neg);
    assert!(tr_neg.updates >= 2);

    // Select & promote top task, logging NEURAL_PIPE_PROMOTE
    let (picked, ready_dsl) = select_next_pipe_tasks(&ws, 3).expect("select next");
    assert!(!picked.is_empty() && !ready_dsl.is_empty());
    let prom = promote_pipe_tasks(&ws, 1).expect("promote");
    assert_eq!(prom.promoted.len(), 1);
    let prom_id = prom.promoted[0].0.clone();
    let log_txt = std::fs::read_to_string(ws.join(DEEP_CALC_PROGRESS_LOG_FILE)).expect("read log");
    assert!(log_txt.contains("NEURAL_PIPE_PROMOTE"), "{}", log_txt);

    // Advancing missions dispatches boosted PROMOTED task and updates dispatch/SGD state
    let updates_before = load_or_init_neural_pipe(&ws).updates;
    let pool = ParallelPool::new(Some(2));
    let _ = advance_opt_missions(&ws, &pool, 2).expect("advance missions");
    let st_final = load_or_init_neural_pipe(&ws);
    let dispatched_task = st_final
        .tasks
        .iter()
        .find(|t| t.id == prom_id)
        .expect("promoted task still present");
    assert!(
        dispatched_task.dispatched_cnt >= 1,
        "expected boosted dispatch count >= 1: {:?}",
        dispatched_task
    );
    assert!(
        st_final.updates > updates_before,
        "expected SGD updates to increase: {} -> {}",
        updates_before,
        st_final.updates
    );
    let status_line = format_pipe_status(&st_final);
    assert!(status_line.contains("file=DEEP_CALC_NEURAL_PIPE_QUEUE.txt|"), "{}", status_line);

    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn test_deep_calc_codebase_bug_hunt_and_fixes() {
    use stackc_ai::deep_bug_hunt::{
        eval_bug_hunt_unit, format_bug_hunt_compact, read_bug_hunt_summary,
        run_codebase_bug_hunt, BUG_FIXES_FILE,
    };
    use stackc_ai::deep_neural_pipe::{sync_and_score_neural_pipe, NEURAL_PIPE_FILE};
    use stackc_ai::deep_opt_missions::seed_opt_missions;
    use stackc_ai::eccentricity_journal::seed_campaign;
    use stackc::ecstatica_engine::ParallelPool;

    let root = std::path::PathBuf::from(ws_root());
    let ws = root.join(format!("target/deep_bug_hunt_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ws);
    for d in ["src", "games", "examples", "stdlib"] {
        std::fs::create_dir_all(ws.join(d)).expect("mkdir");
    }

    std::fs::write(
        ws.join("src/buggy.rs"),
        "pub fn cmp_risk(a: f64, b: f64) -> std::cmp::Ordering {\n\
         \t// FIXME: handle NaN ordering cleanly\n\
         \tlet _ = std::fs::write(\"tmp.txt\", \"x\");\n\
         \ta.partial_cmp(&b).unwrap()\n\
         }\n\
         pub fn stubbed() -> i64 {\n\
         \ttodo!(\"implement later\")\n\
         }\n\
         #[cfg(test)]\n\
         mod tests {\n\
         \t#[test]\n\
         \tfn ignore_test_unwrap() {\n\
         \t\tlet x: Option<i32> = Some(1);\n\
         \t\tassert_eq!(x.unwrap(), 1);\n\
         \t}\n\
         }\n",
    )
    .expect("write buggy.rs");

    std::fs::write(
        ws.join("games/broken.sc"),
        "@mem(64KB);\nfn main( -> i64 { return 1; }\n",
    )
    .expect("write broken.sc");

    std::fs::write(
        ws.join("games/bad_online.html"),
        "<!doctype html><html><head><title>Bad</title><script src=\"https://cdn.example.com/lib.js\"></script></head><body><canvas id=\"c\"></canvas></body></html>\n",
    )
    .expect("write bad_online.html");

    let _ = seed_campaign(&ws, true).expect("seed campaign");
    let _ = seed_opt_missions(&ws, true).expect("seed missions");
    let pool = ParallelPool::new(Some(2));

    let (st1, new_open1, fixed1) =
        run_codebase_bug_hunt(&ws, &pool, true).expect("run_codebase_bug_hunt #1");
    assert_eq!(fixed1, 0);
    assert!(new_open1 >= 5, "expected >=5 new bugs, got {}", new_open1);
    let bh_txt = std::fs::read_to_string(ws.join(BUG_FIXES_FILE)).expect("read BUG_FIXES");
    assert!(bh_txt.starts_with("#") && bh_txt.contains("DCBF1|"), "{}", bh_txt);

    let has_open_cat = |cat: &str| {
        st1.findings
            .iter()
            .any(|f| f.status == "OPEN" && f.category == cat && !f.fix_proposal.is_empty() && !f.verify_oracle.is_empty())
    };
    assert!(has_open_cat("rust_nan_panic"), "{:?}", st1.findings);
    assert!(has_open_cat("rust_todo_stub"), "{:?}", st1.findings);
    assert!(has_open_cat("rust_marker_bug"), "{:?}", st1.findings);
    assert!(has_open_cat("sc_parse_verify"), "{:?}", st1.findings);
    assert!(has_open_cat("html_audit"), "{:?}", st1.findings);

    // Ensure #[cfg(test)] unwrap was NOT flagged
    assert!(
        !st1
            .findings
            .iter()
            .any(|f| f.file == "src/buggy.rs" && f.line >= 9 && f.category == "rust_panic_risk"),
        "test-only unwrap should be ignored: {:?}",
        st1.findings
    );

    // Neural pipeline ingests high/critical OPEN findings automatically
    let pipe_st = sync_and_score_neural_pipe(&ws).expect("sync_and_score_neural_pipe");
    let pipe_txt = std::fs::read_to_string(ws.join(NEURAL_PIPE_FILE)).expect("read DNPQ1");
    assert!(
        pipe_st.tasks.iter().any(|t| t.source == "bug_hunt" && t.subsystem == "bug_hunt")
            && pipe_txt.contains("bug_hunt"),
        "{:?}",
        pipe_st.tasks
    );

    // Fix synthetic bugs -> second run must mark them FIXED automatically!
    std::fs::write(
        ws.join("src/buggy.rs"),
        "pub fn cmp_ok(a: f64, b: f64) -> std::cmp::Ordering {\n\
         \ta.total_cmp(&b)\n\
         }\n\
         pub fn implemented() -> i64 {\n\
         \t42\n\
         }\n",
    )
    .expect("fix buggy.rs");
    std::fs::write(
        ws.join("games/broken.sc"),
        "@mem(64KB);\nfn main() -> i64 { return 1; }\n",
    )
    .expect("fix broken.sc");
    std::fs::write(
        ws.join("games/bad_online.html"),
        "<!doctype html><html><head><title>Ok</title><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"></head><body><label for=\"k\">K</label><input id=\"k\" type=\"number\" value=\"1\"><canvas id=\"c\"></canvas><script>try{console.log(1);}catch(e){}</script></body></html>\n",
    )
    .expect("fix bad_online.html");

    let (st2, _, newly_fixed2) =
        run_codebase_bug_hunt(&ws, &pool, true).expect("run_codebase_bug_hunt #2");
    assert!(newly_fixed2 >= 4, "expected >=4 auto-fixed bugs, got {}", newly_fixed2);
    assert!(st2.fixed_total >= 4 && st2.open_critical == 0, "{:?}", st2);

    let unit_out = eval_bug_hunt_unit(&ws, &pool, 0);
    assert!(unit_out.score > 0.0 && !unit_out.finding.is_empty());
    let summary = read_bug_hunt_summary(&ws);
    assert!(summary.exists && summary.scans_total >= 2);
    let compact = format_bug_hunt_compact(&st2);
    assert!(compact.contains("open=") && compact.contains("fixed="), "{}", compact);

    let _ = std::fs::remove_dir_all(&ws);

    // End-to-end CLI checks against real workspace
    let deep_exe = env!("CARGO_BIN_EXE_sc_top_runs_deep_calc");
    let d_out = std::process::Command::new(deep_exe)
        .current_dir(&root)
        .arg("--bugs")
        .output()
        .expect("run sc_top_runs_deep_calc --bugs");
    let d_stdout = String::from_utf8_lossy(&d_out.stdout);
    assert!(d_out.status.success() && d_stdout.contains("DEEP_CALC_BUGS_OK|"), "{}", d_stdout);

    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let s_out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", "U:deep(bugs)"])
        .output()
        .expect("run sc_top_runs U:deep(bugs)");
    let s_stdout = String::from_utf8_lossy(&s_out.stdout);
    assert!(s_out.status.success() && s_stdout.contains("0|U|DEEP_BUGS|OK|"), "{}", s_stdout);
}

#[test]
fn test_deep_calc_8brain_alphazero_o1_and_coevolution() {
    use stackc_ai::deep_brains::{
        benchmark_o1_and_16mb_brains, evaluate_arena_pair, load_or_init_brain_system,
        read_brains_summary, run_brains_cycle, run_cooperative_inference, Brain16M, BrainRole,
        TrainSample, BRAINS_BIN_FILE, BRAINS_REPORT_FILE, BRAIN_ACTIONS, BRAIN_BANK_BYTES,
        BRAIN_BANK_PARAMS, BRAIN_MSG_DIM, BRAIN_STATE_DIM,
    };
    use stackc_ai::deep_neural_pipe::sync_and_score_neural_pipe;
    use stackc_ai::deep_opt_missions::seed_opt_missions;
    use stackc_ai::eccentricity_journal::seed_campaign;
    use stackc::ecstatica_engine::ParallelPool;

    let pool = ParallelPool::new(Some(2));

    // 1. Exact 16.00 MiB bank geometry, bit-exact O(1) parity before & after full materialization
    assert_eq!(BRAIN_BANK_PARAMS, 4_194_304);
    assert_eq!(BRAIN_BANK_BYTES, 16 * 1024 * 1024);
    let bench = benchmark_o1_and_16mb_brains(&pool);
    assert_eq!(bench.bank_bytes_per_brain, 16 * 1024 * 1024);
    assert_eq!(bench.materialized_bytes, 16 * 1024 * 1024);
    assert!(bench.total_8brain_mb >= 128.0, "total_mb={}", bench.total_8brain_mb);
    assert!(bench.parity_max_diff < 1e-6, "parity_diff={}", bench.parity_max_diff);
    assert!(bench.loss_after < bench.loss_before, "{:?}", bench);
    assert!(bench.train_samples_per_sec > 0.0, "{:?}", bench);

    // 2. Cooperative 4-brain O(1) inference + AlphaZero PUCT + Monotonic Arena Gate
    let working = [
        Brain16M::new(BrainRole::Eccentricity, false),
        Brain16M::new(BrainRole::Optimization, false),
        Brain16M::new(BrainRole::BugHunter, false),
        Brain16M::new(BrainRole::Coordinator, false),
    ];
    let state = [0.25_f32; BRAIN_STATE_DIM];
    let (outs, pucts, _, infer_us) = run_cooperative_inference(&working, &state);
    assert_eq!(outs.len(), 4);
    assert_eq!(pucts.len(), 4);
    assert!(infer_us >= 0.0 && infer_us.is_finite());
    for o in &outs {
        let sum: f32 = o.pi.iter().sum();
        assert!((sum - 1.0).abs() < 1e-3, "pi sum={}", sum);
        assert!(o.value.is_finite() && o.value >= -1.0 && o.value <= 1.0);
    }

    let mut samples = Vec::new();
    for k in 0..32usize {
        let mut s = [0.0_f32; BRAIN_STATE_DIM];
        s[k % BRAIN_STATE_DIM] = 0.8;
        s[8] = 0.9;
        let mut pi = [0.005_f32; BRAIN_ACTIONS];
        pi[2] = 0.925;
        let mut msg = [0.0_f32; BRAIN_MSG_DIM];
        msg[2] = 0.8;
        samples.push(TrainSample {
            state: s,
            target_pi: pi,
            target_v: 0.7,
            target_msg: msg,
            reward: 0.7,
            is_play: k % 2 == 1,
        });
    }

    let fresh_work = Brain16M::new(BrainRole::BugHunter, false);
    let mut trained_conv = Brain16M::new(BrainRole::BugHunter, true);
    let p_before = trained_conv.plasticity;
    trained_conv.notify_demand_shift();
    assert!(trained_conv.plasticity >= p_before);
    for _ in 0..4 {
        trained_conv.train_batch_parallel(&samples, &pool, 0.08, 0.002);
    }
    let accept = evaluate_arena_pair(&fresh_work, &trained_conv, &samples);
    assert!(accept.beneficial, "trained conv should beat fresh work: {:?}", accept);
    let reject = evaluate_arena_pair(&trained_conv, &fresh_work, &samples);
    assert!(!reject.beneficial, "fresh brain must NOT beat trained brain: {:?}", reject);

    // 3. Isolated workspace cycle, persistence, evolution, and neural pipe seeding
    let root = std::path::PathBuf::from(ws_root());
    let ws = root.join(format!("target/deep_8brains_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ws);
    for d in ["src", "games", "examples", "stdlib"] {
        std::fs::create_dir_all(ws.join(d)).expect("mkdir");
    }
    std::fs::write(ws.join("src/live.rs"), "pub fn k() -> i64 { 7 }\n").expect("write live.rs");
    let _ = seed_campaign(&ws, true).expect("seed campaign");
    let _ = seed_opt_missions(&ws, true).expect("seed missions");

    let rep1 = run_brains_cycle(&ws, &pool, 1).expect("run_brains_cycle #1");
    assert!(rep1.total_bank_mb >= 128.0);
    assert!(ws.join(BRAINS_BIN_FILE).is_file());
    assert!(ws.join(BRAINS_REPORT_FILE).is_file());

    // Mutate workspace to trigger demand shift on cycle #2
    std::fs::write(ws.join("src/live.rs"), "pub fn k() -> i64 { 99 }\npub fn m() -> i64 { 1 }\n")
        .expect("mutate live.rs");
    let rep2 = run_brains_cycle(&ws, &pool, 2).expect("run_brains_cycle #2");
    assert_eq!(rep2.cycles_total, 2);
    assert!(rep2.demand_shifted);

    let reloaded = load_or_init_brain_system(&ws);
    assert_eq!(reloaded.cycles_total, 2);
    let bsum = read_brains_summary(&ws);
    assert!(bsum.exists && bsum.directives.len() == 4, "{:?}", bsum);

    let pipe_st = sync_and_score_neural_pipe(&ws).expect("sync pipe with brains");
    assert!(
        pipe_st.tasks.iter().any(|t| t.source == "brain_alpha"),
        "expected brain_alpha tasks seeded: {:?}",
        pipe_st.tasks
    );

    let _ = std::fs::remove_dir_all(&ws);

    // 4. End-to-end CLI checks on real workspace
    let deep_exe = env!("CARGO_BIN_EXE_sc_top_runs_deep_calc");
    let d_out = std::process::Command::new(deep_exe)
        .current_dir(&root)
        .arg("--brains")
        .output()
        .expect("run sc_top_runs_deep_calc --brains");
    let d_stdout = String::from_utf8_lossy(&d_out.stdout);
    assert!(d_out.status.success() && d_stdout.contains("DEEP_CALC_BRAINS_OK|"), "{}", d_stdout);

    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let s_out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", "U:deep(brains);; U:deep(brains_bench)"])
        .output()
        .expect("run sc_top_runs U:deep(brains)");
    let s_stdout = String::from_utf8_lossy(&s_out.stdout);
    assert!(s_out.status.success() && s_stdout.contains("0|U|DEEP_BRAINS|OK|"), "{}", s_stdout);
    assert!(s_stdout.contains("1|U|DEEP_BRAINS_BENCH|OK|"), "{}", s_stdout);
}

#[test]
fn test_deep_calc_arch_audit_and_upgrades() {
    use stackc_ai::deep_arch_audit::{
        eval_arch_audit_unit, format_arch_audit_compact, read_arch_audit_summary,
        run_codebase_arch_audit, ARCH_UPGRADES_FILE,
    };
    use stackc_ai::deep_neural_pipe::sync_and_score_neural_pipe;
    use stackc_ai::deep_opt_missions::seed_opt_missions;
    use stackc_ai::eccentricity_journal::seed_campaign;

    let root = std::path::PathBuf::from(ws_root());
    let ws = root.join(format!("target/deep_arch_audit_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ws);
    for d in ["src", "games", "examples", "stdlib"] {
        std::fs::create_dir_all(ws.join(d)).expect("mkdir");
    }

    // 1. Giant monolith (> 2250 LOC) with ui_* cluster
    let mut giant = String::new();
    for i in 0..460usize {
        giant.push_str(&format!(
            "pub fn ui_panel_{}(x: i64) -> i64 {{\n\tlet a = x + 1;\n\tlet b = a * 2;\n\tlet c = b + 3;\n\ta + b + c\n}}\n",
            i
        ));
    }
    std::fs::write(ws.join("src/giant_mod.rs"), giant).expect("write giant_mod.rs");

    // 2. Circular dependency between cyc_a and cyc_b
    std::fs::write(
        ws.join("src/cyc_a.rs"),
        "use crate::cyc_b;\npub fn ca() -> i64 { 1 }\n",
    )
    .expect("write cyc_a.rs");
    std::fs::write(
        ws.join("src/cyc_b.rs"),
        "use crate::cyc_a;\npub fn cb() -> i64 { 2 }\n",
    )
    .expect("write cyc_b.rs");

    // 3. Cross-file duplicated helper function (>= 6 lines)
    let dup_fn = "pub fn encode_shared_frame(x: i64) -> i64 {\n\
                  \tlet a = x.wrapping_mul(3);\n\
                  \tlet b = a ^ 0x55;\n\
                  \tlet c = b + 17;\n\
                  \tlet d = c.rotate_left(3);\n\
                  \td\n\
                  }\n";
    std::fs::write(ws.join("src/dup_one.rs"), dup_fn).expect("write dup_one.rs");
    std::fs::write(ws.join("src/dup_two.rs"), dup_fn).expect("write dup_two.rs");

    let _ = seed_campaign(&ws, true).expect("seed campaign");
    let _ = seed_opt_missions(&ws, true).expect("seed missions");

    let (st1, new1, upg1) =
        run_codebase_arch_audit(&ws, true).expect("run_codebase_arch_audit #1");
    assert_eq!(upg1, 0);
    assert!(new1 >= 3, "expected >= 3 arch items, got {}", new1);
    assert!(st1.cycles_detected >= 1 && st1.dup_fn_groups >= 1 && st1.monolith_files >= 1);
    assert!(ws.join(ARCH_UPGRADES_FILE).is_file());
    let has_cat = |cat: &str| {
        st1.findings
            .iter()
            .any(|f| f.status == "OPEN" && f.category == cat && !f.blueprint.is_empty() && !f.verify_oracle.is_empty())
    };
    assert!(has_cat("arch_monolith_split"), "{:?}", st1.findings);
    assert!(has_cat("arch_dep_cycle"), "{:?}", st1.findings);
    assert!(has_cat("arch_dup_boilerplate"), "{:?}", st1.findings);

    // Pipe ingestion of arch_audit P0/P1 findings
    let pipe_st = sync_and_score_neural_pipe(&ws).expect("sync pipe with arch");
    assert!(
        pipe_st.tasks.iter().any(|t| t.source == "arch_audit"),
        "expected arch_audit tasks seeded: {:?}",
        pipe_st.tasks
    );

    // Fix cycle and duplicate boilerplate -> auto-transitions to UPGRADED and raises health!
    std::fs::write(ws.join("src/cyc_b.rs"), "pub fn cb() -> i64 { 2 }\n").expect("fix cyc_b.rs");
    std::fs::write(ws.join("src/dup_two.rs"), "pub fn unique_two() -> i64 { 2 }\n")
        .expect("fix dup_two.rs");

    let (st2, _, newly_upgraded) =
        run_codebase_arch_audit(&ws, true).expect("run_codebase_arch_audit #2");
    assert!(newly_upgraded >= 2, "expected >=2 auto-upgraded items, got {}", newly_upgraded);
    assert_eq!(st2.cycles_detected, 0);
    assert_eq!(st2.dup_fn_groups, 0);
    assert!(st2.arch_health > st1.arch_health, "health {} -> {}", st1.arch_health, st2.arch_health);

    let unit = eval_arch_audit_unit(&ws, 0);
    assert!(unit.score > 0.0 && !unit.finding.is_empty());
    let sum = read_arch_audit_summary(&ws);
    assert!(sum.exists && sum.scans_total >= 2);
    let compact = format_arch_audit_compact(&st2);
    assert!(compact.contains("health=") && compact.contains("upgraded="), "{}", compact);

    let _ = std::fs::remove_dir_all(&ws);

    // End-to-end CLI checks on real workspace
    let deep_exe = env!("CARGO_BIN_EXE_sc_top_runs_deep_calc");
    let d_out = std::process::Command::new(deep_exe)
        .current_dir(&root)
        .arg("--arch-audit")
        .output()
        .expect("run sc_top_runs_deep_calc --arch-audit");
    let d_stdout = String::from_utf8_lossy(&d_out.stdout);
    assert!(d_out.status.success() && d_stdout.contains("DEEP_CALC_ARCH_OK|"), "{}", d_stdout);

    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let s_out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", "U:arch(status);; U:deep(arch);; U:deep(status)"])
        .output()
        .expect("run sc_top_runs U:arch");
    let s_stdout = String::from_utf8_lossy(&s_out.stdout);
    assert!(s_out.status.success() && s_stdout.contains("0|U|ARCH|OK|"), "{}", s_stdout);
    assert!(s_stdout.contains("1|U|DEEP_ARCH|OK|"), "{}", s_stdout);
    assert!(s_stdout.contains("2|U|DEEP|OK|") && s_stdout.contains("arch="), "{}", s_stdout);
}


#[test]
fn test_deep_calc_full_log_pruning() {
    use stackc::deep_io::{append_progress_log_entry, read_text_lossy};
    use stackc::deep_log_pruner::{
        prune_all_logs, ALPHA_EVOLVE_PROPOSALS_DIR, ARCH_UPGRADES_FILE, BUG_FIXES_FILE,
        DEEP_CALC_LOG_FILE, FINDINGS_FILE, GOOD_RESULTS_FILE, JOURNAL_FILE, PROGRESS_LOG_FILE,
        ROLLING_LEDGER_FILE, SAE_UPDATER_LOG_FILE,
    };
    use stackc_ai::eccentricity_journal::{
        append_journal_entry, explore_eccentricities, read_journal_summary,
    };

    let root = std::path::PathBuf::from(ws_root());
    let ws = root.join("target").join("test_deep_calc_full_log_pruning");
    let _ = std::fs::remove_dir_all(&ws);
    std::fs::create_dir_all(&ws).unwrap();

    // 1. deep calc.txt: 15 consecutive identical bursts + milestones + >120 total entries
    let mut plog = String::from(
        "================================================================================\n\
         sc_top_runs <-> sc_top_runs_deep_calc — LIVE PROGRESS LOG (`deep calc.txt`)\n\
         Format: LOG|ts=<epoch>|src=<tool>|event=<kind>|kb_cycle=<N>|health=<H>|<detail>\n\
         ================================================================================\n",
    );
    plog.push_str(
        "LOG|ts=100|src=sc_top_runs|event=MILESTONE|kb_cycle=1|health=95|important_initial_milestone\n",
    );
    plog.push_str(
        "LOG|ts=101|src=deep_alpha_evolve|event=ALPHA_EVOLVE_GAIN|kb_cycle=2|health=95|important_evolve_gain\n",
    );
    plog.push_str(
        "LOG|ts=102|src=deep_alpha_evolve|event=EVOLVE_PRUNE|kb_cycle=3|health=95|important_evolve_prune\n",
    );
    for i in 0..140usize {
        plog.push_str(&format!(
            "LOG|ts={}|src=sc_top_runs_deep_calc|event=SNAPSHOT|kb_cycle={}|health=95|snap_detail_{}\n",
            400 + i,
            30 + i,
            i
        ));
    }
    for i in 0..15usize {
        plog.push_str(&format!(
            "LOG|ts={}|src=sc_top_runs|event=BATCH_PRUNE|kb_cycle={}|health=95|repeated_idle_prune_burst\n",
            600 + i,
            180 + i
        ));
    }
    std::fs::write(ws.join(PROGRESS_LOG_FILE), &plog).unwrap();

    // 2. CREATIVITY_ECCENTRICITY_JOURNAL.txt: 60 multi-line entries (> 96 KB)
    let mut jtxt = String::from(
        "================================================================================\n\
         stackC & EcstaticaHF — CREATIVITY & ECCENTRICITY JOURNAL\n\
         ================================================================================\n\n",
    );
    let pad = "  * filler domain telemetry motif conformal hyperfocal alignment\n".repeat(42);
    for id in 1..=60usize {
        jtxt.push_str(&format!(
            "CEJ1|entry={}|ts={}|trigger=sc_top_runs|creations=10|notes=10|mean_ecc=37.50|max_ecc=100.00|diversity=90.0|phil_align=94.0|delta_ecc=+0.00|delta_align=+0.00\n\
             --------------------------------------------------------------------------------\n\
             Note: entry_{}\n{}\n",
            id,
            1000 + id,
            id,
            pad
        ));
    }
    std::fs::write(ws.join(JOURNAL_FILE), &jtxt).unwrap();

    // 3. DEEP_CALC_PHILOSOPHY_FINDINGS.txt: 220 FIND1| lines incl. STAGE_DONE
    let mut ftxt = String::from("== FINDINGS ==\n");
    for i in 0..220usize {
        let reason = if i == 10 { "STAGE_DONE" } else if i % 25 == 0 { "NEW_BEST" } else { "CHECKPOINT" };
        ftxt.push_str(&format!(
            "FIND1|ts={}|day=1|stage=s{}|pillar=Pillar1|unit={}/100|reason={}|score={:.2}|summary_pad_{}\n",
            2000 + i,
            i % 4,
            i,
            reason,
            50.0 + (i as f64) * 0.1,
            "x".repeat(160)
        ));
    }
    std::fs::write(ws.join(FINDINGS_FILE), &ftxt).unwrap();

    // 4. DEEP_CALC_GOOD_RESULTS.txt: 95 rows where ids 5 and 91..=95 are status=NEW
    let mut gtxt = String::from("== GOOD RESULTS ==\n");
    for id in 1..=95usize {
        let status = if id == 5 || id >= 91 { "NEW" } else { "HARVESTED" };
        gtxt.push_str(&format!(
            "GOOD1|id={}|ts={}|mission=m1|sub=sae|status={}|score={:.2}|imp_pct=1.0|target=t|finding=f|action=a|oracle=o\n",
            id,
            3000 + id,
            status,
            10.0 + (id as f64)
        ));
    }
    std::fs::write(ws.join(GOOD_RESULTS_FILE), &gtxt).unwrap();

    // 5. DEEP_CALC_ROLLING_LEDGER.txt: 150 WAKEUP lines
    let mut rtxt = String::from("== ROLLING ==\n");
    for i in 0..150usize {
        rtxt.push_str(&format!("WAKEUP|ts={}|kind=opt_3w|gen=1|unpruned=1|ws_fp=fp\n", 4000 + i));
    }
    std::fs::write(ws.join(ROLLING_LEDGER_FILE), &rtxt).unwrap();

    // 6 & 7. deep_calc.log & sae_updater.log: 250 lines each
    let mut dlog = String::new();
    let mut ulog = String::new();
    for i in 0..250usize {
        dlog.push_str(&format!("ts={}|cycle={}|status=OK|detail={}\n", 5000 + i, i, "d".repeat(80)));
        ulog.push_str(&format!("[{}] sync cycle {} detail {}\n", 6000 + i, i, "u".repeat(80)));
    }
    std::fs::write(ws.join(DEEP_CALC_LOG_FILE), &dlog).unwrap();
    std::fs::write(ws.join(SAE_UPDATER_LOG_FILE), &ulog).unwrap();

    // 8. DEEP_CALC_BUG_FIXES.txt: 10 OPEN + 40 FIXED
    let mut btxt = String::from("# bugs\nDCBF1|ver=1|updated=1|ws_fp=fp|scans=1|files=1|open_crit=0|open_high=0|open_med=10|open_low=0|fixed=40\n");
    for i in 0..10usize {
        btxt.push_str(&format!("BUG|bug_open_{}|OPEN|MEDIUM|cat|f.rs|{}|1|2|1|sym|fix|test\n", i, i));
    }
    for i in 0..40usize {
        btxt.push_str(&format!("BUG|bug_fixed_{}|FIXED|LOW|cat|f.rs|{}|1|2|1|sym|fix|test\n", i, i));
    }
    std::fs::write(ws.join(BUG_FIXES_FILE), &btxt).unwrap();

    // 9. DEEP_CALC_ARCH_UPGRADES.txt: 5 HUB + 10 OPEN + 40 UPGRADED
    let mut atxt = String::from("# arch\nDCAU1|ver=1|updated=1|ws_fp=fp|scans=1|files=1|health=80|p0=10|p1=0|p2=0|upgraded=40|cycles=0|dups=0|monoliths=0\n");
    for i in 0..5usize {
        atxt.push_str(&format!("HUB|src/m{}.rs:loc=100,in=1,out=1,I=0.50\n", i));
    }
    for i in 0..10usize {
        atxt.push_str(&format!("ARCH|arch_open_{}|OPEN|P0|cat|src/m.rs|m|4.0|1|2|1|bp|ora\n", i));
    }
    for i in 0..40usize {
        atxt.push_str(&format!("ARCH|arch_upg_{}|UPGRADED|P2|cat|src/m.rs|m|2.0|1|2|1|bp|ora\n", i));
    }
    std::fs::write(ws.join(ARCH_UPGRADES_FILE), &atxt).unwrap();

    // 10. AlphaEvolve proposals: 12 blueprints on one track (max 3/track, protected entry preserved)
    let prop_dir = ws.join(ALPHA_EVOLVE_PROPOSALS_DIR);
    std::fs::create_dir_all(&prop_dir).unwrap();
    for i in 0..12usize {
        std::fs::write(
            prop_dir.join(format!("evo_ecstatica_real_gfx_phys_w1_c{:02}.md", i)),
            format!("# Proposal {}\n{}\n", i, "detail\n".repeat(40)),
        )
        .unwrap();
    }
    std::fs::write(
        ws.join("DEEP_CALC_ALPHA_EVOLVE.txt"),
        "DCAE1|ver=1|upd_ts=1\nTRACK|id=evo_ecstatica_real_gfx_phys|proposal=target/alpha_evolve/proposals/evo_ecstatica_real_gfx_phys_w1_c00.md\n",
    )
    .unwrap();

    // Dry-run must measure reclaimable bytes without mutating files
    let dry = prune_all_logs(&ws, true);
    assert_eq!(dry.files.len(), 12);
    assert_eq!(dry.files_pruned, 10, "{:?}", dry);
    assert!(dry.total_reclaimed_bytes > 50_000, "{}", dry.summary_line);
    assert_eq!(
        std::fs::metadata(ws.join(JOURNAL_FILE)).unwrap().len(),
        jtxt.len() as u64
    );

    // Real prune across all 10 targets
    let real = prune_all_logs(&ws, false);
    assert_eq!(real.files_pruned, 10);
    assert!(real.total_collapsed_bursts >= 14, "{:?}", real);

    // Protected referenced proposal survives while excess proposals are pruned
    assert!(
        prop_dir
            .join("evo_ecstatica_real_gfx_phys_w1_c00.md")
            .is_file(),
        "protected referenced proposal was deleted"
    );
    let kept_props = std::fs::read_dir(&prop_dir).unwrap().count();
    assert!(kept_props <= 4, "kept_props={}", kept_props);

    // Second prune right after full prune must be idempotent
    let second = prune_all_logs(&ws, true);
    assert_eq!(second.files_pruned, 0, "expected idempotent, got {:?}", second);

    // Verify invariants on every file
    let plog_after = read_text_lossy(&ws.join(PROGRESS_LOG_FILE)).unwrap();
    assert!(plog_after.contains("important_initial_milestone"), "lost MILESTONE");
    assert!(plog_after.contains("important_evolve_gain"), "lost ALPHA_EVOLVE_GAIN");
    assert!(plog_after.contains("important_evolve_prune"), "lost EVOLVE_PRUNE");
    assert!(plog_after.contains(" [x15]"), "missing collapsed burst tag in:\n{}", plog_after);
    assert!(plog_after.lines().filter(|l| l.starts_with("LOG|")).count() <= 120);

    // Write-time consecutive burst collapse in deep_io
    append_progress_log_entry(&ws, "sc_top_runs", "DEEP_SYNC", "same_sync_op").unwrap();
    append_progress_log_entry(&ws, "sc_top_runs", "DEEP_SYNC", "same_sync_op").unwrap();
    let plog_wt = read_text_lossy(&ws.join(PROGRESS_LOG_FILE)).unwrap();
    assert!(plog_wt.contains("same_sync_op [x2]"), "write-time burst collapse failed");

    // Journal: whole CEJ1 blocks, <=16 retained, monotonic #61 ID on append
    let j_after = read_text_lossy(&ws.join(JOURNAL_FILE)).unwrap();
    let cej_cnt = j_after.lines().filter(|l| l.starts_with("CEJ1|")).count();
    assert!(cej_cnt <= 16 && cej_cnt >= 6, "cej_cnt={}", cej_cnt);
    let jsum = read_journal_summary(&ws);
    assert_eq!(jsum.entries, 60, "expected max entry id=60, got {}", jsum.entries);
    let ecc_rep = explore_eccentricities(&root);
    let (next_id, _, _) =
        append_journal_entry(&ws, &ecc_rep, "test", "after_prune", &[]).unwrap();
    assert_eq!(next_id, 61);

    // Findings preserved STAGE_DONE + capped
    let f_after = read_text_lossy(&ws.join(FINDINGS_FILE)).unwrap();
    assert!(f_after.contains("reason=STAGE_DONE"));
    assert!(f_after.lines().filter(|l| l.starts_with("FIND1|")).count() <= 140);

    // Good results preserved ALL status=NEW (id=5 and 91..=95)
    let g_after = read_text_lossy(&ws.join(GOOD_RESULTS_FILE)).unwrap();
    assert!(g_after.contains("GOOD1|id=5|") && g_after.contains("|status=NEW|"));
    for id in 91..=95 {
        assert!(g_after.contains(&format!("GOOD1|id={}|", id)));
    }
    assert!(g_after.lines().filter(|l| l.starts_with("GOOD1|")).count() <= 80);

    // Rolling ledger + plain logs capped
    assert!(read_text_lossy(&ws.join(ROLLING_LEDGER_FILE)).unwrap().lines().filter(|l| l.starts_with("WAKEUP|")).count() <= 80);
    assert!(read_text_lossy(&ws.join(DEEP_CALC_LOG_FILE)).unwrap().lines().count() <= 160);
    assert!(read_text_lossy(&ws.join(SAE_UPDATER_LOG_FILE)).unwrap().lines().count() <= 160);

    // Bug fixes & arch upgrades preserved ALL OPEN + HUB lines
    let b_after = read_text_lossy(&ws.join(BUG_FIXES_FILE)).unwrap();
    assert_eq!(b_after.lines().filter(|l| l.starts_with("BUG|") && l.contains("|OPEN|")).count(), 10);
    assert_eq!(b_after.lines().filter(|l| l.starts_with("BUG|") && l.contains("|FIXED|")).count(), 16);
    let a_after = read_text_lossy(&ws.join(ARCH_UPGRADES_FILE)).unwrap();
    assert_eq!(a_after.lines().filter(|l| l.starts_with("HUB|")).count(), 5);
    assert_eq!(a_after.lines().filter(|l| l.starts_with("ARCH|") && l.contains("|OPEN|")).count(), 10);
    assert_eq!(a_after.lines().filter(|l| l.starts_with("ARCH|") && l.contains("|UPGRADED|")).count(), 16);

    let _ = std::fs::remove_dir_all(&ws);

    // Real workspace read-only status checks via CLI & DSL
    let deep_exe = env!("CARGO_BIN_EXE_sc_top_runs_deep_calc");
    let d_out = std::process::Command::new(deep_exe)
        .current_dir(&root)
        .arg("--log-prune-status")
        .output()
        .expect("run sc_top_runs_deep_calc --log-prune-status");
    let d_stdout = String::from_utf8_lossy(&d_out.stdout);
    assert!(d_out.status.success() && d_stdout.contains("DEEP_CALC_LOG_PRUNE_OK|"), "{}", d_stdout);

    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let s_out = std::process::Command::new(sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", "U:deep(log_prune_status);; U:deep(prune_logs,dry)"])
        .output()
        .expect("run sc_top_runs log_prune_status");
    let s_stdout = String::from_utf8_lossy(&s_out.stdout);
    assert!(s_out.status.success() && s_stdout.contains("0|U|DEEP_LOG_PRUNE|OK|"), "{}", s_stdout);
    assert!(s_stdout.contains("1|U|DEEP_LOG_PRUNE|OK|"), "{}", s_stdout);
}


#[test]
fn test_deep_calc_updatable_periodically_rolling_work() {
    use stackc_ai::deep_calc::{default_config_for_dir, run_deep_cycle};
    use stackc::deep_io::read_text_lossy;
    use stackc_ai::deep_rolling_work::{
        add_or_upsert_custom_work, load_or_seed_rolling_work, roll_work_epochs_if_needed,
        roll_work_now, save_rolling_work, set_work_enabled, update_work_item_kv,
        ROLLING_WORK_FILE,
    };

    let root = std::path::PathBuf::from(ws_root());
    let ws = root.join("target").join("test_deep_calc_rolling_work");
    let _ = std::fs::remove_dir_all(&ws);
    std::fs::create_dir_all(&ws).unwrap();

    // Seed workspace assets so MSOP/SAE/sc_top_runs work cleanly in isolated dir
    let sc_runs_exe = std::path::PathBuf::from(env!("CARGO_BIN_EXE_sc_top_runs"));

    // 1. Auto-seed 20 builtin streams (including continuous weekly AlphaEvolve)
    let st0 = load_or_seed_rolling_work(&ws);
    assert_eq!(st0.items.len(), 20);
    assert_eq!(st0.spec_rev, 1);
    assert!(ws.join(ROLLING_WORK_FILE).is_file());

    // 2. Runtime KV update + ledger log
    let u1 = update_work_item_kv(
        &ws,
        "work_fiber_sweep",
        "cadence=4,window_h=12,units=2,priority=10",
    )
    .unwrap();
    assert_eq!(u1.cadence_cycles, 4);
    assert_eq!(u1.roll_window_secs, 12 * 3600);
    assert_eq!(u1.units_per_run, 2);
    assert_eq!(u1.priority, 10);

    let st1 = load_or_seed_rolling_work(&ws);
    assert_eq!(st1.spec_rev, 2);
    let ledger = read_text_lossy(&ws.join("DEEP_CALC_ROLLING_LEDGER.txt")).unwrap();
    assert!(ledger.contains("WORK_UPDATE|"), "{}", ledger);

    // 3. Hot-reload detection on direct text edit to DEEP_CALC_ROLLING_WORK.txt
    let raw_manifest = read_text_lossy(&ws.join(ROLLING_WORK_FILE)).unwrap();
    let edited_manifest = raw_manifest.replacen("cad_cyc=4|", "cad_cyc=7|", 1);
    assert_ne!(raw_manifest, edited_manifest);
    std::fs::write(ws.join(ROLLING_WORK_FILE), edited_manifest).unwrap();
    let st2 = load_or_seed_rolling_work(&ws);
    assert_eq!(st2.spec_rev, 3, "direct file edit should bump spec_rev");
    assert_eq!(
        st2.items.iter().find(|i| i.id == "work_fiber_sweep").unwrap().cadence_cycles,
        7
    );

    // 4. Recursion guard + custom periodic DSL work
    assert!(add_or_upsert_custom_work(&ws, "bad_rec", "U:deep(run)", "").is_err());
    let custom = add_or_upsert_custom_work(
        &ws,
        "custom_math_check",
        "E:6*7",
        "cadence=1,window_h=6,priority=8",
    )
    .unwrap();
    assert_eq!(custom.kind, "custom_dsl");

    // 5. Run cycle 1 (executes all due streams incl. custom_math_check) & verify cadence skip/pause on cycle 2
    let mut cfg = default_config_for_dir(&ws, &ws);
    cfg.sc_top_runs_bin = sc_runs_exe.clone();
    update_work_item_kv(&ws, "work_hyperfocal_pareto", "cadence=5,cadence_s=3600").unwrap();

    let rep1 = run_deep_cycle(&cfg, false).unwrap();
    assert_eq!(rep1.status, "OK");
    assert!(rep1.rolling_work_summary.contains("custom=1"));

    let st_c1 = load_or_seed_rolling_work(&ws);
    let custom_after_c1 = st_c1
        .items
        .iter()
        .find(|i| i.id == "custom_math_check")
        .unwrap();
    assert_eq!(custom_after_c1.total_runs, 1);
    assert!(custom_after_c1.last_summary.contains("42"), "{}", custom_after_c1.last_summary);

    let hyp_runs_c1 = st_c1
        .items
        .iter()
        .find(|i| i.id == "work_hyperfocal_pareto")
        .unwrap()
        .total_runs;
    assert_eq!(hyp_runs_c1, 1);

    set_work_enabled(&ws, "work_fiber_sweep", false).unwrap();
    let rep2 = run_deep_cycle(&cfg, false).unwrap();
    assert_eq!(rep2.status, "OK");
    let st_c2 = load_or_seed_rolling_work(&ws);
    // work_hyperfocal_pareto (cadence=5) & paused work_fiber_sweep should NOT increment total_runs on cycle 2
    assert_eq!(
        st_c2.items.iter().find(|i| i.id == "work_hyperfocal_pareto").unwrap().total_runs,
        1
    );
    assert_eq!(
        st_c2.items.iter().find(|i| i.id == "work_fiber_sweep").unwrap().total_runs,
        1
    );
    // Non-empty cached summary preserved
    assert!(!rep2.hyperfocal_summary.is_empty());

    // 6. Time-window automatic epoch rollover + manual roll_work_now
    let mut st_roll = load_or_seed_rolling_work(&ws);
    for it in &mut st_roll.items {
        if it.id == "custom_math_check" {
            it.epoch_started_ts = 1;
        }
    }
    st_roll.epoch_started_ts = 1;
    let auto_rolls = roll_work_epochs_if_needed(&ws, &mut st_roll, u64::MAX / 2, "fp_test");
    assert!(auto_rolls >= 2, "expected item + global rollover, got {}", auto_rolls);
    save_rolling_work(&ws, &mut st_roll).unwrap();

    let (man_rolled, _) = roll_work_now(&ws, "all").unwrap();
    assert!(man_rolled >= 10);
    let ledger2 = read_text_lossy(&ws.join("DEEP_CALC_ROLLING_LEDGER.txt")).unwrap();
    assert!(ledger2.contains("ROLLWORK|") && ledger2.contains("ROLLWORK_ALL|"), "{}", ledger2);

    let _ = std::fs::remove_dir_all(&ws);

    // 7. End-to-end read-only CLI & DSL verification on real workspace
    let deep_exe = env!("CARGO_BIN_EXE_sc_top_runs_deep_calc");
    let d_out = std::process::Command::new(deep_exe)
        .current_dir(&root)
        .arg("--work-status")
        .output()
        .expect("run sc_top_runs_deep_calc --work-status");
    let d_stdout = String::from_utf8_lossy(&d_out.stdout);
    assert!(d_out.status.success() && d_stdout.contains("DEEP_CALC_WORK_OK|"), "{}", d_stdout);

    let s_out = std::process::Command::new(&sc_runs_exe)
        .current_dir(&root)
        .args(["--batch", "U:deep(work);; U:deep(rolling)"])
        .output()
        .expect("run sc_top_runs U:deep(work)");
    let s_stdout = String::from_utf8_lossy(&s_out.stdout);
    assert!(s_out.status.success() && s_stdout.contains("0|U|DEEP_WORK|OK|"), "{}", s_stdout);
    assert!(s_stdout.contains("work_rolling("), "{}", s_stdout);
}

#[test]
fn test_deep_calc_alpha_evolve_weekly_load_and_ecstatica_gfx_phys() {
    use stackc_ai::deep_alpha_evolve::{
        extract_tagged_batch_ops, force_roll_alpha_evolve_week, load_or_seed_alpha_evolve,
        prune_alpha_evolve_demand_cmd, read_alpha_evolve_summary, run_alpha_evolve_step,
        run_sc_top_runs_batch, sanitize_sc_batch_ops, save_alpha_evolve,
        unprune_alpha_evolve_tracks, ALPHA_EVOLVE_FILE, ALPHA_EVOLVE_SUBPROC_ENV,
        DEMAND_SATURATION_STREAK,
    };
    use stackc::deep_io::read_text_lossy;
    use stackc::ecstatica_engine::ParallelPool;

    let root = std::path::PathBuf::from(ws_root());
    let ws = root.join("target").join("test_deep_calc_alpha_evolve");
    let _ = std::fs::remove_dir_all(&ws);
    std::fs::create_dir_all(&ws).unwrap();

    // 1. Seed continuous weekly AlphaEvolve state (400 weekly units across 4 tracks, gfx/phys first)
    let st0 = load_or_seed_alpha_evolve(&ws);
    assert!(ws.join(ALPHA_EVOLVE_FILE).is_file());
    assert_eq!(st0.week_gen, 1);
    assert_eq!(st0.tracks.len(), 5);
    assert_eq!(st0.tracks[0].id, "evo_ecstatica_real_gfx_phys");
    let total_share: usize = st0.tracks.iter().map(|t| t.load_share_pct).sum();
    let total_target: usize = st0.tracks.iter().map(|t| t.weekly_target_units).sum();
    assert_eq!(total_share, 100);
    assert_eq!(total_target, 480);

    // 2. First evolution step offline-safe picks evo_ecstatica_real_gfx_phys, grounds via sc_top_runs,
    //    writes enriched proposal markdown, promotions, and neural-pipe enqueue
    let pool = ParallelPool::new(Some(2));
    let (st1, rep1) = run_alpha_evolve_step(&ws, &pool, None, 2, false).unwrap();
    assert_eq!(rep1.track_id, "evo_ecstatica_real_gfx_phys");
    assert!(rep1.new_score > 70.0 && rep1.best_score >= rep1.new_score);
    assert!(rep1.promoted && rep1.safety_ok);
    assert!(rep1.pipe_enqueued);
    assert!(!rep1.sc_verify_batch.is_empty());
    let proposal_abs = ws.join(&rep1.proposal_path);
    assert!(proposal_abs.is_file(), "missing proposal {}", rep1.proposal_path);
    let prop_txt = read_text_lossy(&proposal_abs).unwrap();
    assert!(prop_txt.contains("## Live sc_top_runs Grounding Probe"), "{}", prop_txt);
    assert!(prop_txt.contains("## Verification Batch"), "{}", prop_txt);
    assert_eq!(st1.tracks[0].runs_this_week, 2);
    assert!(ws.join("DEEP_CALC_GOOD_RESULTS.txt").is_file());
    assert!(ws.join("DEEP_CALC_NEURAL_PIPE_QUEUE.txt").is_file());

    // 3. Weekly rollover preserves elite score/genome while resetting weekly load counters
    let (next_week, compact) = force_roll_alpha_evolve_week(&ws).unwrap();
    assert_eq!(next_week, 2);
    assert!(compact.contains("week=2|rolls=1|load=0/480"));
    let sum2 = read_alpha_evolve_summary(&ws);
    assert_eq!(sum2.week_gen, 2);
    assert_eq!(sum2.total_week_rolls, 1);
    assert!(sum2.top_best_score >= rep1.best_score);
    let ledger = read_text_lossy(&ws.join("DEEP_CALC_ROLLING_LEDGER.txt")).unwrap();
    assert!(ledger.contains("ALPHA_EVOLVE_ROLL|"), "{}", ledger);

    // 3b. Work-demand pruning: saturate/quota-prune all tracks -> step cleanly skips (0 evals);
    //     workspace fingerprint change auto-wakes saturated tracks, and manual unprune restores all.
    let mut st_sat = load_or_seed_alpha_evolve(&ws);
    st_sat.tracks[0].runs_this_week = st_sat.tracks[0].weekly_target_units; // -> PRUNED_QUOTA
    for t in st_sat.tracks.iter_mut().skip(1) {
        t.no_gain_streak = DEMAND_SATURATION_STREAK; // -> PRUNED_SATURATED
    }
    save_alpha_evolve(&ws, &mut st_sat).unwrap();

    let dem_rep = prune_alpha_evolve_demand_cmd(&ws, false).unwrap();
    assert_eq!(dem_rep.active_ids.len(), 0, "{:?}", dem_rep);
    assert_eq!(dem_rep.pruned_ids.len(), 5, "{:?}", dem_rep);

    // Simulate code change -> auto-wakes saturated tracks on next demand sync
    std::fs::create_dir_all(ws.join("src")).unwrap();
    std::fs::write(ws.join("src").join("dummy_wake.rs"), "// changed\n").unwrap();
    let wake_rep = prune_alpha_evolve_demand_cmd(&ws, false).unwrap();
    assert!(wake_rep.ws_changed);
    assert_eq!(wake_rep.auto_unpruned.len(), 4, "{:?}", wake_rep);

    let restored = unprune_alpha_evolve_tracks(&ws, "all").unwrap();
    assert_eq!(restored.len(), 1); // evo_ecstatica_real_gfx_phys was PRUNED_QUOTA

    // When all actionable tracks hit quota/saturation, next step auto-rolls to week 3
    let mut st_roll_seed = load_or_seed_alpha_evolve(&ws);
    st_roll_seed.tracks[0].runs_this_week = st_roll_seed.tracks[0].weekly_target_units;
    for t in st_roll_seed.tracks.iter_mut().skip(1) {
        t.no_gain_streak = DEMAND_SATURATION_STREAK;
    }
    save_alpha_evolve(&ws, &mut st_roll_seed).unwrap();
    let _ = prune_alpha_evolve_demand_cmd(&ws, false).unwrap();
    let (st_roll, rep_roll) = run_alpha_evolve_step(&ws, &pool, None, 2, false).unwrap();
    assert_eq!(rep_roll.rolled_weeks, 1);
    assert_eq!(st_roll.week_gen, 3);

    let _ = std::fs::remove_dir_all(&ws);

    // 4. End-to-end U:evolve(...) + U:deep(...) DSL check on real workspace
    let sc_runs_exe = std::path::PathBuf::from(env!("CARGO_BIN_EXE_sc_top_runs"));
    let out = std::process::Command::new(&sc_runs_exe)
        .current_dir(&root)
        .args([
            "--batch",
            "U:deep(evolve_status);; U:deep(ai_status);; U:evolve(status);; U:evolve(tools);; U:evolve(proposals);; U:evolve(demand)",
        ])
        .output()
        .expect("run sc_top_runs evolve_status");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success()
            && stdout.contains("0|U|DEEP_EVOLVE|OK|")
            && stdout.contains("1|U|DEEP_AI|OK|")
            && stdout.contains("2|U|EVOLVE|OK|")
            && stdout.contains("3|U|EVOLVE_TOOLS|OK|")
            && stdout.contains("4|U|EVOLVE_PROPOSALS|OK|")
            && stdout.contains("5|U|EVOLVE_DEMAND|OK|"),
        "{}",
        stdout
    );

    // 5. Verify recursion & active-lock guard inside ALPHA_EVOLVE_SUBPROC_ENV
    let lock_path = root.join("target").join("sc_top_runs.active.lock");
    let lock_existed_before = lock_path.exists();
    let rec = std::process::Command::new(&sc_runs_exe)
        .current_dir(&root)
        .env(ALPHA_EVOLVE_SUBPROC_ENV, "1")
        .args(["--batch", "U:evolve(run)"])
        .output()
        .expect("run guarded U:evolve(run)");
    let rec_out = String::from_utf8_lossy(&rec.stdout);
    assert!(
        rec_out.contains("recursive_alpha_evolve_blocked"),
        "{}",
        rec_out
    );
    if !lock_existed_before {
        assert!(!lock_path.exists(), "active lock should not be created under subproc guard");
    }

    // 6. Verify sanitize_sc_batch_ops + extract_tagged_batch_ops + direct sc_top_runs batch runner
    let raw = vec![
        "E:2+2".to_string(),
        "L:tspline".to_string(),
        "Y:hfpart(oracle)".to_string(),
        "U:arch(monoliths,top=3)".to_string(),
        "U:evolve(status)".to_string(),
        "U:evolve(run)".to_string(),
        "U:deep(evolve)".to_string(),
        "U:deep(run)".to_string(),
        "K:add(x)".to_string(),
        "A:exec(foo.sae)".to_string(),
    ];
    let (allowed, rejected) = sanitize_sc_batch_ops(&raw, 10);
    assert_eq!(allowed.len(), 5, "allowed={:?}", allowed);
    assert_eq!(rejected.len(), 5, "rejected={:?}", rejected);

    let ai_sample = "Plan text\nSC_BATCH: E:19*23;; W:popcnt(255)\nSC_VERIFY_BATCH: Y:hfpart(oracle);; Y:ecstatica(audit)\n";
    let sb = extract_tagged_batch_ops(ai_sample, "SC_BATCH");
    let sv = extract_tagged_batch_ops(ai_sample, "SC_VERIFY_BATCH");
    assert_eq!(sb, vec!["E:19*23", "W:popcnt(255)"]);
    assert_eq!(sv, vec!["Y:hfpart(oracle)", "Y:ecstatica(audit)"]);

    let batch_res = run_sc_top_runs_batch(&root, &sb, false, 10_000);
    assert!(batch_res.executed && batch_res.err_count == 0, "{:?}", batch_res);
    let joined = batch_res.lines.join("\n");
    assert!(joined.contains("437") && joined.contains("dec=8"), "{}", joined);
}

#[test]
fn test_deep_calc_weekly_digest_and_sae_frontend_smoke() {
    use stackc_ai::deep_weekly_digest::{
        generate_weekly_digest, maybe_update_weekly_digest, read_weekly_digest_summary,
        WEEKLY_UPDATE_FILE,
    };

    let root = PathBuf::from(ws_root());
    let tmp_dir = temp_test_dir("weekly_digest_sae_fe");
    let mock_ws = tmp_dir.join("ws");
    let mock_lib = tmp_dir.join("sae_lib");
    std::fs::create_dir_all(&mock_ws).expect("create mock_ws");
    std::fs::create_dir_all(&mock_lib).expect("create mock_lib");

    // Seed workspace state from root snapshot if present so digest reflects rich real metrics
    for name in [
        "DEEP_CALC_ALPHA_EVOLVE.txt",
        "DEEP_CALC_GOOD_RESULTS.txt",
        "DEEP_CALC_KB.txt",
        "DEEP_CALC_CAMPAIGN.txt",
        "DEEP_CALC_BUG_FIXES.txt",
        "DEEP_CALC_ARCH_UPGRADES.txt",
        "DEEP_CALC_BRAINS_REPORT.txt",
    ] {
        let src = root.join(name);
        if src.is_file() {
            let _ = std::fs::copy(&src, mock_ws.join(name));
        }
    }

    // 1. First generation writes clean plain-text message to both mock_ws and mock_lib
    let s1 = generate_weekly_digest(&mock_ws, Some(&mock_lib), 1_796_587_300)
        .expect("generate initial weekly digest");
    assert!(s1.exists && s1.bytes > 200);
    let ws_file = mock_ws.join(WEEKLY_UPDATE_FILE);
    let lib_file = mock_lib.join(WEEKLY_UPDATE_FILE);
    assert!(ws_file.is_file(), "workspace digest missing");
    assert!(lib_file.is_file(), "sae_lib digest missing");

    let txt1 = std::fs::read_to_string(&lib_file).expect("read lib digest");
    for marker in [
        "WEEKLY UPDATE — WEEK",
        "HEADLINE:",
        "[1] THIS WEEK'S KEY ADVANCES",
        "[2] ENGINE, GRAPHICS & SYSTEM SNAPSHOT",
        "[3] NEXT WEEK'S PRIORITY FOCUS",
    ] {
        assert!(txt1.contains(marker), "missing marker `{}` in digest:\n{}", marker, txt1);
    }

    // 2. Second generation atomically replaces the prior message (one file, no stray .tmp files)
    let s2 = generate_weekly_digest(&mock_ws, Some(&mock_lib), 1_796_587_900)
        .expect("replace weekly digest");
    assert_eq!(s2.generated_epoch, 1_796_587_900);
    let txt2 = std::fs::read_to_string(&lib_file).expect("read replaced lib digest");
    assert!(txt2.contains("epoch=1796587900"), "{}", txt2);
    assert!(!txt2.contains("epoch=1796587300"), "old digest still present:\n{}", txt2);

    let stray_tmp = std::fs::read_dir(&mock_lib)
        .expect("read mock_lib")
        .flatten()
        .any(|e| e.file_name().to_string_lossy().contains(".tmp"));
    assert!(!stray_tmp, "stray temporary file left in sae_lib");

    let sum = read_weekly_digest_summary(&mock_ws);
    assert_eq!(sum.generated_epoch, 1_796_587_900);

    // 3. Maybe-update respects 1h debounce within the same week when not forced
    let no_op = maybe_update_weekly_digest(&mock_ws, 1_796_587_960, false)
        .expect("debounced maybe_update");
    assert!(no_op.is_none(), "expected debounce skip within 1h");

    // 4. Verify consolidated sae_updater.exe --smoke-test cleanly loads & renders reader
    let upd_exe = root.join("target/release/sae_updater.exe");
    assert!(upd_exe.is_file(), "missing {}", upd_exe.display());
    let smoke = std::process::Command::new(&upd_exe)
        .args(["--smoke-test", "--lib-dir", &mock_lib.to_string_lossy()])
        .output()
        .expect("run sae_updater --smoke-test");
    let smoke_out = String::from_utf8_lossy(&smoke.stdout);
    assert!(
        smoke.status.success() && smoke_out.contains("SAE FRONT END SMOKE TEST OK"),
        "consolidated library smoke failed: status={:?} stdout={} stderr={}",
        smoke.status.code(),
        smoke_out,
        String::from_utf8_lossy(&smoke.stderr)
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_deep_calc_turbo_checkpoint_sota_and_codebase_guide() {
    use stackc_ai::deep_calc::{
        compute_target_threads_adaptive, BELOW_NORMAL_PRIORITY_CLASS, IDLE_PRIORITY_CLASS,
    };
    use stackc_bot::deep_calc_stats_ui::verify_stats_ui_assets;
    use stackc_bot::deep_calc_tray::verify_tray_assets;
    use stackc_ai::deep_checkpoint::{
        begin_or_resume_cycle, checkpoint_file_path, complete_cycle_checkpoint,
        load_checkpoint, mark_phase_done, DeepCalcCheckpoint, CHECKPOINT_TOTAL_PHASES,
    };
    use stackc_ai::deep_codebase_guide::{generate_codebase_guide, read_codebase_guide_summary};
    use stackc::deep_io::backup_sibling_path;
    use stackc_ai::deep_sota_research::{read_latest_sota_guidance, run_daily_sota_research};

    let root = std::path::PathBuf::from(ws_root());
    let tmp = root.join(format!("target/test_turbo_sota_{}", std::process::id()));
    let ws = tmp.join("ws");
    let lib = tmp.join("sae_lib");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(ws.join("src/bin")).expect("mkdir ws src");
    std::fs::create_dir_all(&lib).expect("mkdir sae_lib");
    std::fs::write(ws.join("src/lib.rs"), "// mock\n").expect("write mock lib");

    // 1. Adaptive AC+Idle Turbo scaling (12 logical CPUs)
    let (act_t, act_duty, _, _, act_boost) =
        compute_target_threads_adaptive(12, true, 100, 12.0, 10, 70, 90, 35, 120);
    assert_eq!((act_t, act_duty, act_boost), (8, 70, false));

    let (turbo_t, turbo_duty, turbo_prio, turbo_pause, turbo_boost) =
        compute_target_threads_adaptive(12, true, 100, 8.0, 240, 70, 90, 35, 120);
    assert_eq!(
        (turbo_t, turbo_duty, turbo_prio, turbo_pause, turbo_boost),
        (11, 90, BELOW_NORMAL_PRIORITY_CLASS, false, true)
    );

    let (bat_t, bat_duty, bat_prio, _, bat_boost) =
        compute_target_threads_adaptive(12, false, 60, 5.0, 240, 70, 90, 35, 120);
    assert_eq!(
        (bat_t, bat_duty, bat_prio, bat_boost),
        (4, 40, IDLE_PRIORITY_CLASS, false)
    );

    // 2. Power-loss durable checkpoint resume + corrupt-primary .bak recovery
    let (mut ckpt, r0) = begin_or_resume_cycle(&ws, 42, 1_796_590_000);
    assert!(!r0 && ckpt.cycle_id == 42);
    mark_phase_done(&ws, &mut ckpt, 8, "eccentricity", "eccentricity", "entries=7");
    // Simulate a second update so .bak captures an earlier valid checkpoint too
    mark_phase_done(&ws, &mut ckpt, 8, "eccentricity", "fiber", "pts=80");
    let ck_path = checkpoint_file_path(&ws);
    assert!(backup_sibling_path(&ck_path).is_file(), "missing .bak mirror");

    // Corrupt primary checkpoint and verify fallback to .bak
    std::fs::write(&ck_path, "CORRUPTED_BY_POWER_CUT\n").expect("corrupt primary");
    let recovered: DeepCalcCheckpoint = load_checkpoint(&ws);
    assert!(recovered.used_backup, "expected .bak fallback recovery");
    assert_eq!(recovered.cycle_id, 42);
    assert_eq!(recovered.last_completed_phase, 8);

    let (mut ckpt2, r1) = begin_or_resume_cycle(&ws, 99, 1_796_590_100);
    assert!(r1, "expected interrupted cycle resume");
    assert_eq!(ckpt2.cycle_id, 42);
    assert_eq!(ckpt2.last_completed_phase, 8);
    assert_eq!(ckpt2.recoveries_total, 1);
    complete_cycle_checkpoint(&ws, &mut ckpt2, 1_796_590_200);
    assert!(!ckpt2.in_progress && ckpt2.last_completed_phase == CHECKPOINT_TOTAL_PHASES);

    // 3. Daily SOTA Research log (offline bounded + idempotent same UTC day)
    let (s1, ran1) = run_daily_sota_research(
        &ws,
        Some(&lib),
        1_796_590_200,
        false,
        false,
        false,
    )
    .expect("daily sota offline");
    assert!(ran1 && s1.exists && s1.bytes <= 20 * 1024);
    assert!(lib.join("DEEP_CALC_SOTA_RESEARCH_LOG.txt").is_file());
    assert!(!read_latest_sota_guidance(&ws).is_empty());

    let (_s2, ran2) = run_daily_sota_research(
        &ws,
        Some(&lib),
        1_796_590_300,
        false,
        false,
        false,
    )
    .expect("daily sota idempotent");
    assert!(!ran2, "same UTC day should skip duplicate daily fetch");

    // 4. Weekly Codebase Guide generation & sae_lib delivery
    let guide_sum = generate_codebase_guide(&ws, Some(&lib), 1_796_590_400)
        .expect("generate codebase guide");
    assert!(guide_sum.exists && guide_sum.rs_files >= 1);
    let guide_txt = std::fs::read_to_string(lib.join("DEEP_CALC_CODEBASE_GUIDE.txt"))
        .expect("read guide in sae_lib");
    for marker in [
        "CODEBASE GUIDE — WEEK",
        "HEADLINE:",
        "[1] ARCHITECTURE MAP",
        "[2] KEY ENTRY POINTS & CORE FILES",
        "[3] THIS WEEK'S EVOLUTION",
        "[4] QUICK COMMANDS",
    ] {
        assert!(guide_txt.contains(marker), "missing guide marker {}", marker);
    }
    assert!(read_codebase_guide_summary(&ws).exists);

    // 5. Snazzy icon, Stats Dashboard & Consolidated SAE Library smoke tests
    assert!(verify_tray_assets());
    assert!(verify_stats_ui_assets());

    let deep_exe = root.join("target/release/sc_top_runs_deep_calc.exe");
    assert!(deep_exe.is_file(), "missing release sc_top_runs_deep_calc.exe");
    let sc = std::process::Command::new(&deep_exe)
        .current_dir(&root)
        .arg("--self-check")
        .output()
        .expect("deep_calc --self-check");
    let sc_out = String::from_utf8_lossy(&sc.stdout);
    assert!(
        sc.status.success()
            && sc_out.contains("tray_ok=true")
            && sc_out.contains("stats_ui_ok=true")
            && sc_out.contains("checkpoint_ok=true"),
        "deep_calc --self-check failed: {}",
        sc_out
    );

    let smoke_ui = std::process::Command::new(&deep_exe)
        .current_dir(&root)
        .arg("--smoke-ui")
        .output()
        .expect("deep_calc --smoke-ui");
    let sui_out = String::from_utf8_lossy(&smoke_ui.stdout);
    assert!(
        smoke_ui.status.success() && sui_out.contains("DEEP_CALC_STATS_UI_SMOKE_OK"),
        "stats ui smoke failed: {}",
        sui_out
    );

    let upd_exe = root.join("target/release/sae_updater.exe");
    assert!(upd_exe.is_file(), "missing release sae_updater.exe");
    let fe_smoke = std::process::Command::new(&upd_exe)
        .args(["--smoke-test", "--lib-dir", &lib.to_string_lossy()])
        .output()
        .expect("sae_updater --smoke-test");
    assert!(
        fe_smoke.status.success()
            && String::from_utf8_lossy(&fe_smoke.stdout).contains("SAE FRONT END SMOKE TEST OK"),
        "sae_updater --smoke-test failed"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_sae_library_delete_program_and_updater_exclusion() {
    use stackc::sae_updater::{
        check_pending_updates, default_config_for_dir, delete_sae_program, load_deleted_app_slugs,
        sync_all, unmark_app_deleted,
    };

    let root = std::path::PathBuf::from(ws_root());
    let tmp = root.join(format!("target/test_sae_delete_{}", std::process::id()));
    let inst = tmp.join("inst");
    let lib = tmp.join("sae_lib");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&inst).expect("mkdir inst");
    std::fs::create_dir_all(&lib).expect("mkdir sae_lib");

    let mut cfg = default_config_for_dir(&inst, &root);
    cfg.sae_lib_dir = lib.clone();
    cfg.auto_update_runners = false;

    // 1. Initial sync installs workspace .sai programs into isolated temp sae_lib
    let s1 = sync_all(&cfg, false, false, false);
    assert!(s1.errors.is_empty(), "sync errors: {:?}", s1.errors);
    assert!(s1.apps_total >= 1 && s1.apps_ready == s1.apps_total);

    let first_sae = std::fs::read_dir(&lib)
        .expect("read lib")
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("sae"))
                    .unwrap_or(false)
        })
        .expect("at least one .sae installed");
    let slug = first_sae
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("sae stem")
        .to_string();

    // 2. Delete program + verify removal and exclusion marker
    let deleted_slug = delete_sae_program(&lib, &first_sae).expect("delete_sae_program");
    assert_eq!(deleted_slug, slug);
    assert!(!first_sae.exists(), "deleted .sae still present");
    assert!(!lib.join("medium").join(&slug).exists(), "deleted media dir still present");
    assert!(load_deleted_app_slugs(&lib).contains(&slug.to_ascii_lowercase()));

    // 3. Auto-updater respects exclusion: pending_apps == 0 and deleted app is not re-installed
    let (_pr, pa, _details) = check_pending_updates(&cfg);
    assert_eq!(pa, 0, "deleted app should not be pending re-install");
    let s2 = sync_all(&cfg, false, false, false);
    assert!(s2.errors.is_empty(), "sync2 errors: {:?}", s2.errors);
    assert_eq!(s2.apps_ready, s2.apps_total);
    assert!(!first_sae.exists(), "sync_all must not re-install deleted app");

    // 4. Unmarking / restoring brings it cleanly back on sync
    unmark_app_deleted(&lib, &slug).expect("unmark_app_deleted");
    assert!(!load_deleted_app_slugs(&lib).contains(&slug.to_ascii_lowercase()));
    let s3 = sync_all(&cfg, false, false, false);
    assert!(s3.errors.is_empty(), "sync3 errors: {:?}", s3.errors);
    assert!(first_sae.is_file(), "restored app should re-install on sync");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_hf_tspline_curved_dynamics_oracle() {
    let sc_runs_exe = env!("CARGO_BIN_EXE_sc_top_runs");
    let root = std::path::Path::new(ws_root());
    let out = std::process::Command::new(sc_runs_exe)
        .current_dir(root)
        .args(["--batch", "Y:hftspline(dyn)"])
        .output()
        .expect("run sc_top_runs Y:hftspline(dyn)");
    assert!(
        out.status.success(),
        "sc_top_runs stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("|Y|HFTSPLINE_DYN|OK|")
            && stdout.contains("bent_lathe_ok=true")
            && stdout.contains("gpu_parity=0"),
        "unexpected curved dynamics oracle output:\n{}",
        stdout
    );
}
