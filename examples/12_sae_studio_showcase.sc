// 12_sae_studio_showcase.sc — Offline Safe Standalone Studio (.sae) Showcase
// Demonstrates AI-dense math, CAD CSG, audio DSP/MIDI, video grading, LZSS + SHA-256,
// strict media allowlist & SVG XSS firewall, local SQLite CRUD + firewall, and AI CLI control.

@app(name: "SAE Offline Studio", version: "1.0", kind: "studio", icon: "proc:studio", ai_actions: "status,math,cad,dsp,sqlite,audit");
@sandbox(offline, strict_files);
@mem(4MB);
@cache(32KB);
@call(32KB);

include "std/extmath" as em;
include "std/cad" as cad;
include "std/dsp" as dsp;
include "std/media" as media;
include "std/compress" as comp;
include "std/engine3d" as e3;

@components {
  em: +[cx_mul, dual_sin, rk4_lorenz_step, solve3_cramer, norm_cdf, gamma_lanczos, bessel_j0];
  cad: +[cad_gear_sdf, cad_fillet_union, cad_tet_volume, cad_box, cad_cylinder];
  dsp: +[midi_to_hz, fm_synth_sample, karplus_pluck, adsr_env];
  media: +[validate_asset, check_svg_safe, load_safe_text, save_safe_text, save_safe_dat, load_safe_dat, db_exec, db_query, color_grade_aces];
  comp: +[lz_pack_str, lz_unpack_str, hash_sha256, proc_lod_scale, compress_ratio_bytes];
  e3: +[ecstatica_hf_fullview_cascade, ecstatica_hf_anim_focus_ease, ecstatica_hf_cantilever_sway, ecstatica_hf_ballistic_drag_pos, ecstatica_hf_pbr_fullview, ecstatica_hf_tile_key, ecstatica_hf_zbuf_encode, ecstatica_hf_zbuf_test, ecstatica_hf_zbuf_smin];
}

fn run_math_check() -> str {
  p_c = em.cx_mul(in vec2(1.0, 2.0), in vec2(3.0, 4.0));
  p_d = em.dual_sin(in vec2(0.0, 1.0));
  w_lz = em.rk4_lorenz_step(in vec3(1.0, 1.0, 1.0), in 10.0, in 28.0, in 2.6666667, in 0.01);
  w_sol = em.solve3_cramer(in vec3(1.0, 0.0, 0.0), in vec3(0.0, 2.0, 0.0), in vec3(0.0, 0.0, 4.0), in vec3(3.0, 8.0, 12.0));
  f_nc = em.norm_cdf(in 0.0);
  f_gm = em.gamma_lanczos(in 5.0);
  f_bj = em.bessel_j0(in 0.0);

  if abs(p_c.x + 5.0) > 0.001 || abs(p_c.y - 10.0) > 0.001 { return "ERR:cx_mul"; }
  if abs(p_d.x) > 0.001 || abs(p_d.y - 1.0) > 0.001 { return "ERR:dual_sin"; }
  if length(w_lz) <= 0.1 { return "ERR:lorenz"; }
  if abs(w_sol.x - 3.0) > 0.001 || abs(w_sol.y - 4.0) > 0.001 || abs(w_sol.z - 3.0) > 0.001 { return "ERR:cramer"; }
  if abs(f_nc - 0.5) > 0.001 || abs(f_gm - 24.0) > 0.01 || abs(f_bj - 1.0) > 0.001 { return "ERR:special_fn"; }

  return "{\"ok\":true,\"cx_re\":" + str(p_c.x) + ",\"gamma5\":" + str(f_gm) + ",\"bessel_j0_0\":" + str(f_bj) + "}";
}

fn run_cad_check() -> str {
  f_gear = cad.cad_gear_sdf(in vec3(0.0, 0.0, 0.0), in 1.0, in 0.25, in 16, in 0.12);
  f_fil = cad.cad_fillet_union(in 0.08, in 0.08, in 0.20);
  f_vol = cad.cad_tet_volume(in vec3(0.0, 0.0, 0.0), in vec3(1.0, 0.0, 0.0), in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.0, 1.0));
  f_bx = cad.cad_box(in vec3(0.2, 0.2, 0.2), in vec3(1.0, 1.0, 1.0));
  f_cy = cad.cad_cylinder(in vec3(0.0, 0.0, 0.0), in 0.5, in 1.0);

  if abs(f_vol - 0.1666667) > 0.01 || f_bx >= 0.0 || f_cy >= 0.0 { return "ERR:cad_geom"; }
  if f_fil >= 0.08 || f_gear >= 1.0 { return "ERR:cad_sdf"; }
  return "{\"ok\":true,\"tet_vol\":" + str(f_vol) + ",\"box_sdf\":" + str(f_bx) + ",\"fillet\":" + str(f_fil) + "}";
}

fn run_dsp_check() -> str {
  f_hz = dsp.midi_to_hz(in 69.0);
  f_fm = dsp.fm_synth_sample(in 0.01, in 440.0, in 220.0, in 1.5);
  f_env = dsp.adsr_env(in 0.05, in 0.02, in 0.05, in 0.7, in 0.1, in 0.4);
  l_pluck[128] = [];
  dsp.karplus_pluck(in 220.0, in 44100.0, in 64, in 0.996, out l_pluck);
  w_col = media.color_grade_aces(in vec3(1.4, 0.9, 0.5), in 1.1);

  if abs(f_hz - 440.0) > 0.01 || f_env <= 0.0 || l_pluck.len() != 64 { return "ERR:dsp"; }
  if w_col.x <= 0.0 || w_col.x > 1.0 { return "ERR:aces"; }
  return "{\"ok\":true,\"a4_hz\":" + str(f_hz) + ",\"fm\":" + str(f_fm) + ",\"pluck_samples\":" + str(l_pluck.len()) + "}";
}

fn run_sqlite_and_safety_check() -> str {
  s_tag = str(pid());
  s_txt = "target/sae_studio_" + s_tag + ".txt";
  s_svg = "target/sae_studio_" + s_tag + ".svg";
  s_dat = "target/sae_studio_" + s_tag + ".dat";
  s_db = "target/sae_studio_" + s_tag + ".sqlite";

  s_raw = "SAE_OFFLINE_STUDIO_REPEAT_PAYLOAD_DATA_FOR_LZSS_RATIO_CHECK_0123456789_0123456789_0123456789";
  s_lz = comp.lz_pack_str(in s_raw);
  s_un = comp.lz_unpack_str(in s_lz);
  s_hash = comp.hash_sha256(in s_raw);
  f_lod = comp.proc_lod_scale(in sae_profile());
  f_ratio = comp.compress_ratio_bytes(in str_len(s_raw), in str_len(s_lz));

  if s_un != s_raw || str_len(s_hash) != 64 || f_lod <= 0.0 { return "ERR:compress_hash"; }

  if media.save_safe_text(in s_txt, in "safe studio text") != 1 { return "ERR:write_txt"; }
  if media.load_safe_text(in s_txt) != "safe studio text" { return "ERR:read_txt"; }
  if !str_starts_with(media.validate_asset(in s_txt), "OK:") { return "ERR:val_txt"; }

  s_good_svg = "<svg width='64' height='64'><circle cx='32' cy='32' r='20'/></svg>";
  if media.check_svg_safe(in s_good_svg) != "OK" { return "ERR:good_svg"; }
  if media.save_safe_text(in s_svg, in s_good_svg) != 1 { return "ERR:write_svg"; }
  if !str_starts_with(media.validate_asset(in s_svg), "OK:") { return "ERR:val_svg"; }

  if media.save_safe_dat(in s_dat, in "studio_scene", in "preset=high;poly=16") != 1 { return "ERR:write_dat"; }
  if media.load_safe_dat(in s_dat) != "preset=high;poly=16" { return "ERR:read_dat"; }
  if !str_starts_with(media.validate_asset(in s_dat), "OK:") { return "ERR:val_dat"; }

  // Negative safety checks
  if !str_starts_with(media.check_svg_safe(in "<svg><script>x()</script></svg>"), "ERR:") { return "ERR:xss_script"; }
  if !str_starts_with(media.check_svg_safe(in "<svg onload='x()'></svg>"), "ERR:") { return "ERR:xss_onload"; }
  if !str_starts_with(media.validate_asset(in "../secret.txt"), "ERR:") { return "ERR:path_escape"; }
  if media.save_safe_text(in "target/bad.exe", in "MZ") != 0 { return "ERR:exe_block"; }
  if media.save_safe_text(in "target/bad.svg", in "<svg><script>1</script></svg>") != 0 { return "ERR:svg_block"; }

  // Local Offline SQLite CRUD + Firewall
  i_r1 = media.db_exec(in s_db, in "CREATE TABLE scenes (id INTEGER PRIMARY KEY, name TEXT, tris INTEGER)");
  i_r2 = media.db_exec(in s_db, in "INSERT INTO scenes (id, name, tris) VALUES (1, 'GearAsm', 2048)");
  i_r3 = media.db_exec(in s_db, in "UPDATE scenes SET tris = 4096 WHERE id = 1");
  s_q = media.db_query(in s_db, in "SELECT name, tris FROM scenes WHERE id = 1");
  i_r4 = media.db_exec(in s_db, in "DELETE FROM scenes WHERE id = 1");
  i_atk = media.db_exec(in s_db, in "ATTACH DATABASE 'x.db' AS x");
  s_q_atk = media.db_query(in s_db, in "SELECT * FROM scenes; DROP TABLE scenes");

  remove_file(s_txt);
  remove_file(s_svg);
  remove_file(s_dat);
  remove_file(s_db);

  if i_r1 < 0 || i_r2 != 1 || i_r3 != 1 || i_r4 != 1 { return "ERR:sqlite_crud"; }
  if !str_contains(s_q, "GearAsm") || !str_contains(s_q, "4096") { return "ERR:sqlite_query"; }
  if i_atk != -1 || !str_starts_with(s_q_atk, "ERR:") { return "ERR:sqlite_fw"; }

  return "{\"ok\":true,\"sha256_prefix\":\"" + str_slice(s_hash, 0, 12) + "\",\"lod\":" + str(f_lod) + ",\"ratio\":" + str(f_ratio) + ",\"sqlite_fw\":true}";
}

fn run_ecstatica_hf_check() -> str {
  v_fv = e3.ecstatica_hf_fullview_cascade(in 2.4, in 0.05, in 4800.0, in 0.55, in 1.25);
  f_ea = e3.ecstatica_hf_anim_focus_ease(in 0.5, in 1.25);
  f_sw = e3.ecstatica_hf_cantilever_sway(in 0.8, in 1.1, in 0.15, in 1.25);
  w_bl = e3.ecstatica_hf_ballistic_drag_pos(in vec3(0.4, 2.2, 0.2), in 0.3, in 0.9, in 2.1, in 1.25);
  w_pb = e3.ecstatica_hf_pbr_fullview(in vec3(0.1, 0.2, 0.0), in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.4, 0.9), in vec3(0.65, 0.72, 0.80), in 0.32, in 0.15, in vec3(0.5, 0.8, 0.4), in 2.4, in 1.25);
  i_tk = e3.ecstatica_hf_tile_key(in 4, in 3, in 0);
  f_za = e3.ecstatica_hf_zbuf_encode(in 2.4, in 0.05, in 4800.0, in 1.25);
  f_zb = e3.ecstatica_hf_zbuf_encode(in 6.0, in 0.05, in 4800.0, in 1.25);
  f_zw = e3.ecstatica_hf_zbuf_test(in f_za, in f_zb);
  f_zs = e3.ecstatica_hf_zbuf_smin(in f_za, in f_zb, in 0.02, in 0.55, in 1.25);
  if v_fv.x < 0.0 || f_ea < 0.45 || f_ea > 0.55 || length(w_bl) <= 0.1 || length(w_pb) <= 0.05 || abs(f_sw) > 0.2 || i_tk < 0 || f_zw < 0.5 || f_zs <= 0.0 {
    return "ERR:ecstatica_hf";
  }
  return "{\"ok\":true,\"tile_key\":" + str(i_tk) + ",\"macro_w\":" + str(v_fv.x) + ",\"zbuf_enc\":" + str(f_za) + "}";
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  s_prof = sae_profile();
  s_m = run_math_check();
  s_c = run_cad_check();
  s_d = run_dsp_check();
  s_s = run_sqlite_and_safety_check();
  s_e = run_ecstatica_hf_check();

  if str_starts_with(s_m, "ERR:") { print(s_m); return 1; }
  if str_starts_with(s_c, "ERR:") { print(s_c); return 1; }
  if str_starts_with(s_d, "ERR:") { print(s_d); return 1; }
  if str_starts_with(s_s, "ERR:") { print(s_s); return 1; }
  if str_starts_with(s_e, "ERR:") { print(s_e); return 1; }

  if s_ai == "math" { print(s_m); return 0; }
  if s_ai == "cad" { print(s_c); return 0; }
  if s_ai == "dsp" { print(s_d); return 0; }
  if s_ai == "sqlite" || s_ai == "audit" { print(s_s); return 0; }
  if s_ai == "status" {
    print("{\"app\":\"SAE Offline Studio\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"profile\":\"" + s_prof + "\",\"offline\":true,\"strict_files\":true,\"sqlite_fw\":true}");
    return 0;
  }

  print("MATH: " + s_m);
  print("CAD: " + s_c);
  print("DSP: " + s_d);
  print("SAFETY_SQLITE: " + s_s);
  print("ECSTATICA_HF: " + s_e);
  print("SAE STUDIO SHOWCASE OK");
  return 0;
}
