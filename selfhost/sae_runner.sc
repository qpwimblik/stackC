// sae_runner.sc — Unified Offline Runner & Installer Handler for .sae AND .sai Files
// Lives in user/sae_lib/medium/base_exs/sae_runner.exe (registered as file handler for .sae & .sai).
// Zero network access. Validates SHA-256 on .sae/.sai packages and enforces strict .json/.zip safety.

@mem(4MB);
@cache(16KB);
@call(16KB);

fn json_str(in s_json, in s_key) -> str {
  s_pat = "\"" + s_key + "\":\"";
  i_pos = str_find(s_json, s_pat, 0);
  if i_pos < 0 { return ""; }
  i_st = i_pos + str_len(s_pat);
  i_end = str_find(s_json, "\"", i_st);
  if i_end <= i_st { return ""; }
  return str_slice(s_json, i_st, i_end);
}

fn json_tok(in s_json, in s_key) -> str {
  s_pat = "\"" + s_key + "\":";
  i_pos = str_find(s_json, s_pat, 0);
  if i_pos < 0 { return ""; }
  i_st = i_pos + str_len(s_pat);
  i_n = str_len(s_json);
  i_end = i_st;
  i_ch = 0;
  if i_st < i_n && str_byte(s_json, i_st) == 34 {
    i_end = str_find(s_json, "\"", i_st + 1);
    if i_end > i_st { return str_slice(s_json, i_st + 1, i_end); }
    return "";
  }
  while @bound(512) (i_end < i_n) {
    i_ch = str_byte(s_json, i_end);
    if i_ch == 44 || i_ch == 125 || i_ch == 93 || i_ch == 32 { break; }
    i_end += 1;
  }
  return str_slice(s_json, i_st, i_end);
}

fn is_sai_path(in s_p) -> bool {
  return str_ends_with(s_p, ".sai") || str_ends_with(s_p, ".SAI");
}

fn launch_front_end(in s_lib_dir) -> i64 {
  s_u1 = exe_dir() + "/sae_updater.exe";
  s_u2 = sae_base_exs_dir(s_lib_dir) + "/sae_updater.exe";
  s_ui = "";
  if file_exists(s_u1) { s_ui = s_u1; }
  else if file_exists(s_u2) { s_ui = s_u2; }
  else if file_exists("sae_updater.exe") { s_ui = "sae_updater.exe"; }
  else if file_exists("target/release/sae_updater.exe") { s_ui = "target/release/sae_updater.exe"; }
  if str_len(s_ui) > 0 {
    return exec_cmd(s_ui, "--open\n--lib-dir\n" + s_lib_dir);
  }
  s_c1 = exe_dir() + "/sae_runner_front_end.exe";
  s_c2 = sae_base_exs_dir(s_lib_dir) + "/sae_runner_front_end.exe";
  s_fe = "";
  if file_exists(s_c1) { s_fe = s_c1; }
  else if file_exists(s_c2) { s_fe = s_c2; }
  else if file_exists("sae_runner_front_end.exe") { s_fe = "sae_runner_front_end.exe"; }
  if str_len(s_fe) > 0 {
    return exec_cmd(s_fe, "--lib-dir\n" + s_lib_dir);
  }
  print("Consolidated sae_updater.exe not found in " + exe_dir() + " or " + sae_base_exs_dir(s_lib_dir));
  return 1;
}

fn run_smoke_test() -> i64 {
  s_stage = temp_dir() + "/sae_runner_smoke_" + str(pid());
  s_bad_sae = s_stage + "_bad.sae";
  s_bad_sai = s_stage + "_bad.sai";
  s_bad_json = s_stage + "_bad.json";
  s_ok_json = s_stage + "_ok.json";

  write_file(s_bad_sae, "INVALID_SAE_BYTES");
  write_file(s_bad_sai, "INVALID_SAI_BYTES");
  write_file(s_bad_json, "{\"bad\":<script>alert(1)</script>}");
  write_file(s_ok_json, "{\"world\":\"Whisker Isle\",\"fps\":40}");

  b_sae = sae_verify(s_bad_sae);
  b_sai = sae_verify_sai(s_bad_sai);
  s_jb = sae_json_validate(s_bad_json);
  s_jo = sae_json_validate(s_ok_json);
  s_jv = sae_json_get(s_ok_json, "world");

  remove_file(s_bad_sae);
  remove_file(s_bad_sai);
  remove_file(s_bad_json);
  remove_file(s_ok_json);

  if b_sae || b_sai {
    print("SAE RUNNER SMOKE FAIL: accepted corrupt .sae or .sai");
    return 1;
  }
  if !str_starts_with(s_jb, "ERR:") || !str_starts_with(s_jo, "OK:") || s_jv != "Whisker Isle" {
    print("SAE RUNNER SMOKE FAIL: json firewall check");
    return 1;
  }
  print("SAE RUNNER SMOKE TEST OK");
  return 0;
}

fn print_usage() -> void {
  print("sae_runner — Safe Offline Runner for .sae Apps and .sai Installers");
  print("Usage:");
  print("  sae_runner.exe                                    Launch sae_runner_front_end.exe");
  print("  sae_runner.exe <app.sae> [--budget|--balanced|--high] [-- <args...>]");
  print("  sae_runner.exe <pkg.sai> [--lib-dir <dir>] [--run]  Verify & install .sai to lib");
  print("  sae_runner.exe --install-sai <pkg.sai> [--lib-dir <dir>]");
  print("  sae_runner.exe --verify <app.sae|pkg.sai>         Verify SHA-256 & safety flags");
  print("  sae_runner.exe --info <app.sae|pkg.sai>           Print JSON inspection metadata");
  print("  sae_runner.exe --json-check <f.json>              Validate safe offline JSON");
  print("  sae_runner.exe --json-get <f.json> <dot.key>      Query key in validated JSON");
  print("  sae_runner.exe --zip-list <f.zip>                 Verify & list safe ZIP entries");
  print("  sae_runner.exe --zip-read <f.zip> <entry>         Read safe text entry from ZIP");
  print("  sae_runner.exe --ai-cmd <cmd> <app.sae>           Run AI bridge command sandboxed");
  print("  sae_runner.exe --smoke-test                       Headless runner & firewall test");
}

fn main() -> i64 {
  i_argc = args_len();
  if i_argc > 1 { win_attach_console(); }

  b_smoke = false;
  b_help = false;
  b_verify = false;
  b_info = false;
  b_front = false;
  b_run_after = false;
  b_json_check = false;
  b_zip_list = false;
  b_after_dash = false;
  s_prof = "balanced";
  s_lib_dir = sae_lib_dir();
  s_ai_cmd = "";
  s_install_sai = "";
  s_json_get_file = "";
  s_json_get_key = "";
  s_zip_read_file = "";
  s_zip_read_entry = "";
  s_target = "";
  s_extra = "";
  s_ag = "";
  i_i = 1;

  while @bound(256) (i_i < i_argc) {
    s_ag = arg_at(i_i);
    if b_after_dash {
      if str_len(s_extra) > 0 { s_extra += "\n"; }
      s_extra += s_ag;
    } else if s_ag == "--" {
      b_after_dash = true;
    } else if s_ag == "--smoke-test" {
      b_smoke = true;
    } else if s_ag == "--help" || s_ag == "-h" {
      b_help = true;
    } else if s_ag == "--verify" {
      b_verify = true;
    } else if s_ag == "--info" {
      b_info = true;
    } else if s_ag == "--menu" || s_ag == "--gui" || s_ag == "--front-end" {
      b_front = true;
    } else if s_ag == "--run" {
      b_run_after = true;
    } else if s_ag == "--json-check" {
      b_json_check = true;
    } else if s_ag == "--zip-list" {
      b_zip_list = true;
    } else if s_ag == "--lib-dir" && (i_i + 1) < i_argc {
      i_i += 1;
      s_lib_dir = arg_at(i_i);
    } else if s_ag == "--install-sai" && (i_i + 1) < i_argc {
      i_i += 1;
      s_install_sai = arg_at(i_i);
    } else if s_ag == "--json-get" && (i_i + 2) < i_argc {
      s_json_get_file = arg_at(i_i + 1);
      s_json_get_key = arg_at(i_i + 2);
      i_i += 2;
    } else if s_ag == "--zip-read" && (i_i + 2) < i_argc {
      s_zip_read_file = arg_at(i_i + 1);
      s_zip_read_entry = arg_at(i_i + 2);
      i_i += 2;
    } else if s_ag == "--budget" {
      s_prof = "budget";
    } else if s_ag == "--balanced" {
      s_prof = "balanced";
    } else if s_ag == "--high" {
      s_prof = "high";
    } else if s_ag == "--ai-cmd" && (i_i + 1) < i_argc {
      i_i += 1;
      s_ai_cmd = arg_at(i_i);
    } else if str_len(s_target) == 0 {
      s_target = s_ag;
    } else {
      if str_len(s_extra) > 0 { s_extra += "\n"; }
      s_extra += s_ag;
    }
    i_i += 1;
  }

  if b_smoke { return run_smoke_test(); }
  if b_help { print_usage(); return 0; }

  s_insp = ""; s_sha = ""; s_res = ""; s_cap = ""; s_main_sae = ""; s_zr = "";
  i_rc = 0;

  if str_len(s_json_get_file) > 0 {
    print(sae_json_get(s_json_get_file, s_json_get_key));
    return 0;
  }
  if str_len(s_zip_read_file) > 0 {
    s_zr = sae_zip_read(s_zip_read_file, s_zip_read_entry);
    if str_len(s_zr) == 0 {
      print("ERR: zip read blocked or entry not found");
      return 2;
    }
    print(s_zr);
    return 0;
  }
  if b_json_check {
    if str_len(s_target) == 0 { print("ERR: missing .json path"); return 2; }
    s_res = sae_json_validate(s_target);
    print(s_res);
    if str_starts_with(s_res, "OK:") { return 0; }
    return 2;
  }
  if b_zip_list {
    if str_len(s_target) == 0 { print("ERR: missing .zip path"); return 2; }
    s_res = sae_file_validate(s_target);
    if !str_starts_with(s_res, "OK:") {
      print(s_res);
      return 2;
    }
    print(sae_zip_list(s_target));
    return 0;
  }

  if b_info {
    if str_len(s_target) == 0 { print("{\"valid\":false,\"error\":\"missing package path\"}"); return 2; }
    if is_sai_path(in s_target) { s_insp = sae_inspect_sai(s_target); }
    else { s_insp = sae_inspect(s_target); }
    print(s_insp);
    if json_tok(in s_insp, "valid") == "true" { return 0; }
    return 2;
  }

  if b_verify {
    if str_len(s_target) == 0 { print("VERIFY FAIL: missing package path"); return 2; }
    if is_sai_path(in s_target) {
      if sae_verify_sai(s_target) {
        s_insp = sae_inspect_sai(s_target);
        s_sha = json_str(in s_insp, "sha256");
        print("VERIFY SAI OK: " + s_target + " (sha256=" + s_sha + ")");
        return 0;
      }
      print("VERIFY SAI FAIL: " + s_target);
      return 2;
    }
    if sae_verify(s_target) {
      s_insp = sae_inspect(s_target);
      s_sha = json_str(in s_insp, "sha256");
      print("VERIFY SAE OK: " + s_target + " (sha256=" + s_sha + ")");
      return 0;
    }
    print("VERIFY SAE FAIL: " + s_target);
    return 2;
  }

  // Handle explicit --install-sai OR direct .sai execution!
  if str_len(s_install_sai) > 0 { s_target = s_install_sai; }
  if str_len(s_target) > 0 && is_sai_path(in s_target) {
    if !sae_verify_sai(s_target) {
      print("BLOCKED .SAI: SHA-256 or media firewall failed on " + s_target);
      return 2;
    }
    s_res = sae_install_sai(s_target, s_lib_dir);
    print(s_res);
    if !str_contains(s_res, "\"ok\":true") { return 2; }
    if b_run_after {
      s_main_sae = json_str(in s_res, "sae");
      if str_len(s_main_sae) > 0 && sae_verify(s_main_sae) {
        return sae_exec_sandboxed(s_main_sae, s_prof, s_ai_cmd, s_extra);
      }
    }
    return 0;
  }

  if str_len(s_ai_cmd) > 0 {
    if str_len(s_target) == 0 { print("ERR: missing .sae path"); return 2; }
    if !sae_verify(s_target) { print("ERR: SAE SHA-256 verification failed: " + s_target); return 2; }
    s_cap = sae_exec_capture_sandboxed(s_target, s_prof, s_ai_cmd, s_extra);
    print(s_cap);
    return 0;
  }

  if !b_front && str_len(s_target) > 0 {
    if !sae_verify(s_target) {
      print("BLOCKED .SAE: SHA-256 verification failed: " + s_target);
      return 2;
    }
    i_rc = sae_exec_sandboxed(s_target, s_prof, "", s_extra);
    return i_rc;
  }

  return launch_front_end(in s_lib_dir);
}
