//! Native CLI executable for stackC (`stackc.exe`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use stackc::ast::Program;
use stackc::codegen::{emit_c11, emit_rust, emit_rust_with_options, emit_sc_ir, emit_sclib, emit_wgsl};
use stackc::components::merge_programs;
use stackc::optimizer::optimize_program;
use stackc::parser::parse_source;
use stackc::telemetry::{escape_json, format_diagnostics, CompileReport, DiagFormat, Diagnostic};
use stackc::verifier::verify_program_with_sae;
use stackc::vm::run_program;

fn empty_error_report(code: &str, sym: String, msg: String, bottleneck: &str) -> CompileReport {
    CompileReport {
        ok: false,
        diagnostics: vec![Diagnostic {
            lvl: "err".into(),
            code: code.into(),
            ln: 0,
            sym,
            msg,
            need: None,
            cap: None,
            fix: None,
        }],
        mem_peak: 0,
        mem_cap: 65536,
        cache_peak: 0,
        cache_cap: 8192,
        call_peak: 0,
        call_cap: 4096,
        icache_b: 0,
        saved_icache_b: 0,
        saved_call_b: 0,
        pruned_fns: 0,
        loaded_fns: 0,
        par_lanes: 0,
        locks: 0,
        pipe_util: 1.0,
        gpu_kernels: 0,
        simd_ops: 0,
        fma_ops: 0,
        warp_eff: 1.0,
        opt_folded: 0,
        opt_fma_fused: 0,
        opt_strength_red: 0,
        opt_dce_stmts: 0,
        bottleneck: bottleneck.into(),
        component_resolution: None,
        par_graphs: Vec::new(),
        mem_slots: Vec::new(),
        cache_slots: Vec::new(),
        stacks: Vec::new(),
        files: 0,
        gc_stacks: 0,
        gc_auto_reclaims: 0,
        gc_saved_bytes: 0,
        stack_gc_modes: Default::default(),
        call_mode: "compact".into(),
        var_stack_saved_b: 0,
        opt_inlined: 0,
        opt_tco: 0,
        opt_switches: 0,
    }
}

pub fn compile_files_with_sae(paths: &[PathBuf], force_sae: bool) -> (Option<Program>, CompileReport, String) {
    let mut units: Vec<(String, Program)> = Vec::new();
    let mut first_source = String::new();
    let mut source_dir: Option<&Path> = None;

    for (idx, path) in paths.iter().enumerate() {
        let source = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                return (
                    None,
                    empty_error_report("E_IO", path.display().to_string(), format!("Failed to read file: {}", e), "io"),
                    String::new(),
                );
            }
        };
        if idx == 0 {
            first_source = source.clone();
            source_dir = path.parent();
        }
        match parse_source(&source) {
            Ok(prog) => units.push((path.display().to_string(), prog)),
            Err(e) => {
                let mut rep = empty_error_report("E_SYNTAX", format!("{}:{}", path.display(), e.col), e.message, "syntax");
                rep.diagnostics[0].ln = e.line;
                rep.diagnostics[0].fix = Some("fix_syntax_at_line".into());
                return (None, rep, source);
            }
        }
    }

    let merged = match merge_programs(units) {
        Ok(p) => p,
        Err(msg) => {
            return (
                None,
                empty_error_report("E_LINK_DUP", "merge".into(), msg, "link"),
                first_source,
            );
        }
    };

    let mut rep = verify_program_with_sae(&merged, source_dir, force_sae);
    if rep.ok {
        let (opt_prog, opt_stats) = optimize_program(&merged);
        rep.apply_opt_stats(&opt_stats);
        (Some(opt_prog), rep, first_source)
    } else {
        (Some(merged), rep, first_source)
    }
}

pub fn compile_files(paths: &[PathBuf]) -> (Option<Program>, CompileReport, String) {
    compile_files_with_sae(paths, false)
}

pub fn compile_file(path: &Path) -> (Option<Program>, CompileReport, String) {
    compile_files(&[path.to_path_buf()])
}

fn parse_diag_fmt(args: &[String], default: DiagFormat) -> DiagFormat {
    for a in args {
        if let Some(v) = a.strip_prefix("--diag=") {
            return match v {
                "jsonl" => DiagFormat::Jsonl,
                "line" => DiagFormat::Line,
                "human" => DiagFormat::Human,
                _ => default,
            };
        }
    }
    default
}

fn parse_out_flag(args: &[String]) -> Option<PathBuf> {
    let mut i = 0;
    while i < args.len() {
        if (args[i] == "-o" || args[i] == "--out") && i + 1 < args.len() {
            return Some(PathBuf::from(&args[i + 1]));
        }
        i += 1;
    }
    None
}

fn parse_flag_val(args: &[String], prefix: &str) -> Option<String> {
    for a in args {
        if let Some(v) = a.strip_prefix(prefix) {
            return Some(v.to_string());
        }
    }
    None
}

fn parse_name_flag(args: &[String]) -> Option<String> {
    parse_flag_val(args, "--name=")
}

fn collect_input_paths(args: &[String]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-o" || a == "--out" {
            i += 2;
            continue;
        }
        if a.starts_with('-') {
            i += 1;
            continue;
        }
        out.push(PathBuf::from(a));
        i += 1;
    }
    out
}

fn print_stackc_usage() {
    println!("stackc.exe v4.0 — stackC Native Compiler, SAE Offline Packager & Dual-Stack VM");
    println!("Usage:");
    println!("  stackc check       <file.sc|file.rc ...> [--sae] [--diag=jsonl|line|human]");
    println!("  stackc run         <file.sc|file.rc ...> [--diag=jsonl|line|human] [--profile]");
    println!("  stackc build       <file.sc|file.rc ...> [-o out.exe]");
    println!("  stackc build-sae   <file.sc|file.rc ...> [-o out.sae] [--icon=...] [--name=...] [--kind=...]");
    println!("  stackc build-sai   <file.sc|file.rc ...> [-o out.sai] [--icon=...] [--media=dir]");
    println!("  stackc pack-sae    <in.exe> [-o out.sae] [--name=...] [--version=...] [--kind=...] [--icon=...] [--ai-actions=...] [--media=dir]");
    println!("  stackc pack-sai    <in.sae> [-o out.sai] [--media=dir]");
    println!("  stackc repack-rans <file.sae ...>");
    println!("  stackc inspect-sae <file.sae>");
    println!("  stackc inspect-sai <file.sai>");
    println!("  stackc run-sae     <file.sae> [--ai=status|smoke|inspect] [--profile=safe_offline]");
    println!("  stackc install-sai <file.sai> [--dir=<lib_dir>]");
    println!("  stackc build-lib   <file.rc|file.sc ...> [--name=mod] [-o out.sclib|out.rc]");
    println!("  stackc emit-ir     <file.sc|file.rc ...> [-o out.scir]");
    println!("  stackc emit-c      <file.sc|file.rc ...> [-o out.c]");
    println!("  stackc emit-rs     <file.sc|file.rc ...> [-o out.rs]");
    println!("  stackc emit-wgsl   <file.sc|file.rc ...> [-o out.wgsl]");
    println!("  stackc ai-pack     <file.sc|file.rc ...>");
    println!("  stackc ide         [file.sc]");
}

fn dispatch_sae_cli(cmd: &str, path: &Path, rest: &[String], all_args: &[String]) -> ExitCode {
    match cmd {
        "inspect-sae" => {
            let info = stackc::sae::sc_sae_inspect(&path.to_string_lossy());
            println!("{}", info);
            if stackc::sae::sc_sae_verify(&path.to_string_lossy()) { ExitCode::SUCCESS } else { ExitCode::from(1) }
        }
        "inspect-sai" => {
            let info = stackc::sae::sc_sae_inspect_sai(&path.to_string_lossy());
            println!("{}", info);
            if stackc::sae::sc_sae_verify_sai(&path.to_string_lossy()) { ExitCode::SUCCESS } else { ExitCode::from(1) }
        }
        "pack-sae" => {
            if !path.is_file() {
                eprintln!("Missing input executable: {}", path.display());
                return ExitCode::from(1);
            }
            let out_sae = parse_out_flag(rest).unwrap_or_else(|| path.with_extension("sae"));
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("app");
            let app_name = parse_flag_val(rest, "--name=").unwrap_or_else(|| stem.to_string());
            let app_ver = parse_flag_val(rest, "--version=").unwrap_or_else(|| "1.0".to_string());
            let app_kind = parse_flag_val(rest, "--kind=").unwrap_or_else(|| "studio".to_string());
            let icon_spec = parse_flag_val(rest, "--icon=").unwrap_or_else(|| "proc:studio".to_string());
            let ai_actions = parse_flag_val(rest, "--ai-actions=").unwrap_or_else(|| "status,inspect,smoke".to_string());
            let media_dir = parse_flag_val(rest, "--media=").unwrap_or_default();
            let manifest = format!(
                "{{\"name\":\"{}\",\"version\":\"{}\",\"kind\":\"{}\",\"icon\":\"{}\",\"ai_actions\":\"{}\",\"offline\":true,\"strict_files\":true,\"native_rust\":true}}",
                escape_json(&app_name), escape_json(&app_ver), escape_json(&app_kind), escape_json(&icon_spec), escape_json(&ai_actions)
            );
            let ok = stackc::sae::sc_sae_pack_bundle(
                &path.to_string_lossy(), &out_sae.to_string_lossy(), &manifest, &icon_spec, &media_dir,
            );
            if ok != 1 {
                eprintln!("Failed to pack .sae container");
                return ExitCode::from(1);
            }
            let info = stackc::sae::sc_sae_inspect(&out_sae.to_string_lossy());
            println!("{{\"ok\":true,\"sae\":\"{}\",\"inspect\":{}}}", escape_json(&out_sae.display().to_string()), info);
            ExitCode::SUCCESS
        }
        "pack-sai" => {
            let out_sai = parse_out_flag(rest).unwrap_or_else(|| path.with_extension("sai"));
            let media_dir = parse_flag_val(rest, "--media=").unwrap_or_default();
            let ok = stackc::sae::sc_sae_pack_sai(&path.to_string_lossy(), &media_dir, &out_sai.to_string_lossy());
            if ok != 1 {
                eprintln!("Failed to pack .sai container");
                return ExitCode::from(1);
            }
            let info = stackc::sae::sc_sae_inspect_sai(&out_sai.to_string_lossy());
            println!("{{\"ok\":true,\"sai\":\"{}\",\"inspect\":{}}}", escape_json(&out_sai.display().to_string()), info);
            ExitCode::SUCCESS
        }
        "repack-rans" => {
            for arg in &all_args[1..] {
                if arg.starts_with("--") { continue; }
                let p = Path::new(arg);
                if !p.is_file() {
                    eprintln!("Missing input .sae: {}", p.display());
                    return ExitCode::from(1);
                }
                if stackc::sae::sc_sae_repack_rans(&p.to_string_lossy()) != 1 {
                    eprintln!("Failed to rANS-repack .sae: {}", p.display());
                    return ExitCode::from(1);
                }
                let info = stackc::sae::sc_sae_inspect(&p.to_string_lossy());
                println!("{{\"ok\":true,\"sae\":\"{}\",\"inspect\":{}}}", escape_json(&p.display().to_string()), info);
            }
            ExitCode::SUCCESS
        }
        "run-sae" => {
            let sae_str = path.to_string_lossy();
            if !stackc::sae::sc_sae_verify(&sae_str) {
                eprintln!("ERR:invalid_sae");
                return ExitCode::from(1);
            }
            let ai_cmd = parse_flag_val(rest, "--ai=").unwrap_or_default();
            let profile = parse_flag_val(rest, "--profile=").unwrap_or_else(|| "safe_offline".into());
            let extra_args = parse_flag_val(rest, "--args=").unwrap_or_default().replace(';', "\n");
            if !ai_cmd.is_empty() {
                let out = stackc::sae::sc_sae_exec_capture_sandboxed(&sae_str, &profile, &ai_cmd, &extra_args);
                if out.ends_with('\n') { print!("{}", out); } else { println!("{}", out); }
                if out.starts_with("ERR:") { ExitCode::from(1) } else { ExitCode::SUCCESS }
            } else {
                let rc = stackc::sae::sc_sae_exec_sandboxed(&sae_str, &profile, "", &extra_args);
                if rc == 0 { ExitCode::SUCCESS } else { ExitCode::from(1) }
            }
        }
        _ => {
            let lib_dir = parse_flag_val(rest, "--dir=").unwrap_or_default();
            let res = stackc::sae::sc_sae_install_sai(&path.to_string_lossy(), &lib_dir);
            println!("{}", res);
            if res.contains("\"ok\":true") { ExitCode::SUCCESS } else { ExitCode::from(1) }
        }
    }
}

fn dispatch_emit_cli(cmd: &str, paths: &[PathBuf], path: &Path, rest: &[String]) -> ExitCode {
    let (prog_opt, rep, src) = compile_files(paths);
    let Some(prog) = prog_opt.filter(|_| rep.ok) else {
        eprintln!("{}", format_diagnostics(&rep, DiagFormat::Jsonl, &src));
        return ExitCode::from(1);
    };
    if matches!(cmd, "emit-ir" | "emit-c" | "emit-rs" | "emit-wgsl") {
        let code = match cmd {
            "emit-ir" => emit_sc_ir(&prog, &rep),
            "emit-c" => emit_c11(&prog, &rep),
            "emit-rs" => emit_rust(&prog, &rep),
            _ => emit_wgsl(&prog, &rep),
        };
        if let Some(out) = parse_out_flag(rest) {
            if let Err(e) = fs::write(&out, code) {
                eprintln!("Write error: {}", e);
                return ExitCode::from(1);
            }
        } else {
            println!("{}", code);
        }
        return ExitCode::SUCCESS;
    }
    let out_lib = parse_out_flag(rest).unwrap_or_else(|| path.with_extension("sclib"));
    if let Some(parent) = out_lib.parent() {
        if !parent.as_os_str().is_empty() { let _ = fs::create_dir_all(parent); }
    }
    let mod_name = parse_name_flag(rest).unwrap_or_else(|| {
        out_lib.file_stem().and_then(|s| s.to_str()).unwrap_or("lib").to_string()
    });
    let lib_src = emit_sclib(&prog, &rep, &mod_name);
    if let Err(e) = fs::write(&out_lib, &lib_src) {
        eprintln!("Write error: {}", e);
        return ExitCode::from(1);
    }
    let comps: Vec<String> = prog
        .functions
        .iter()
        .filter(|f| f.name != "main")
        .map(|f| format!("\"{}\"", escape_json(&f.name)))
        .collect();
    println!(
        "{{\"ok\":true,\"lib\":\"{}\",\"module\":\"{}\",\"files\":{},\"fns\":{},\"components\":[{}],\"opt_folded\":{},\"opt_fma\":{},\"opt_strength\":{}}}",
        escape_json(&out_lib.display().to_string()), escape_json(&mod_name), rep.files, comps.len(),
        comps.join(","), rep.opt_folded, rep.opt_fma_fused, rep.opt_strength_red
    );
    ExitCode::SUCCESS
}

fn dispatch_build_sae_cli(cmd: &str, paths: &[PathBuf], path: &Path, rest: &[String]) -> ExitCode {
    let is_sai_cmd = cmd == "build-sai";
    let (prog_opt, rep, src) = compile_files_with_sae(paths, true);
    let Some(prog) = prog_opt.filter(|_| rep.ok) else {
        eprintln!("{}", format_diagnostics(&rep, DiagFormat::Jsonl, &src));
        return ExitCode::from(1);
    };
    let out_final = parse_out_flag(rest).unwrap_or_else(|| path.with_extension(if is_sai_cmd { "sai" } else { "sae" }));
    let stem_name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("app");
    let pid = std::process::id();
    let tmp_sai_dir = env::temp_dir().join(format!("stackc_sai_{}", pid));
    let out_sae = if is_sai_cmd {
        let _ = fs::create_dir_all(&tmp_sai_dir);
        tmp_sai_dir.join(format!("{}.sae", stem_name))
    } else {
        out_final.clone()
    };
    if let Some(parent) = out_final.parent() {
        if !parent.as_os_str().is_empty() { let _ = fs::create_dir_all(parent); }
    }
    let tmp_rs = env::temp_dir().join(format!("stackc_sae_{}.rs", pid));
    let tmp_exe = env::temp_dir().join(format!("stackc_sae_{}.exe", pid));
    let rs_code = emit_rust_with_options(&prog, &rep, true);
    if let Err(e) = fs::write(&tmp_rs, rs_code) {
        eprintln!("Failed to write temp Rust source: {}", e);
        return ExitCode::from(1);
    }
    let mut rustc_cmd = Command::new("rustc");
    configure_rustc_opt_cmd(&mut rustc_cmd, rest.iter().any(|a| a == "--lto=fat"));
    let status = rustc_cmd.arg(&tmp_rs).arg("-o").arg(&tmp_exe).status();
    let _ = fs::remove_file(&tmp_rs);
    match status {
        Ok(st) if st.success() => {
            let app_name = parse_flag_val(rest, "--name=").unwrap_or_else(|| {
                if prog.app_meta.name.is_empty() { stem_name.to_string() } else { prog.app_meta.name.clone() }
            });
            let app_kind = parse_flag_val(rest, "--kind=").unwrap_or_else(|| prog.app_meta.kind.clone());
            let icon_spec = parse_flag_val(rest, "--icon=").unwrap_or_else(|| prog.app_meta.icon.clone());
            let media_dir = parse_flag_val(rest, "--media=").unwrap_or_default();
            let manifest = format!(
                "{{\"name\":\"{}\",\"version\":\"{}\",\"kind\":\"{}\",\"icon\":\"{}\",\"ai_actions\":\"{}\",\"offline\":true,\"strict_files\":true,\"mem_cap\":{},\"cache_cap\":{},\"call_cap\":{}}}",
                escape_json(&app_name), escape_json(&prog.app_meta.version), escape_json(&app_kind),
                escape_json(&icon_spec), escape_json(&prog.app_meta.ai_actions),
                prog.mem_cap, prog.cache_cap, prog.call_cap
            );
            let ok_pack = if media_dir.is_empty() {
                stackc::sae::sc_sae_pack(&tmp_exe.to_string_lossy(), &out_sae.to_string_lossy(), &manifest, &icon_spec)
            } else {
                stackc::sae::sc_sae_pack_bundle(&tmp_exe.to_string_lossy(), &out_sae.to_string_lossy(), &manifest, &icon_spec, &media_dir)
            };
            let _ = fs::remove_file(&tmp_exe);
            let _ = fs::remove_file(tmp_exe.with_extension("pdb"));
            if ok_pack != 1 {
                if is_sai_cmd { let _ = fs::remove_dir_all(&tmp_sai_dir); }
                eprintln!("Failed to pack .sae container");
                return ExitCode::from(1);
            }
            if is_sai_cmd {
                let ok_sai = stackc::sae::sc_sae_pack_sai(&out_sae.to_string_lossy(), &media_dir, &out_final.to_string_lossy());
                let _ = fs::remove_dir_all(&tmp_sai_dir);
                if ok_sai != 1 {
                    eprintln!("Failed to pack .sai installer archive");
                    return ExitCode::from(1);
                }
                let info = stackc::sae::sc_sae_inspect_sai(&out_final.to_string_lossy());
                println!("{{\"ok\":true,\"sai\":\"{}\",\"offline\":true,\"strict_files\":true,\"inspect\":{}}}", escape_json(&out_final.display().to_string()), info);
            } else {
                let info = stackc::sae::sc_sae_inspect(&out_sae.to_string_lossy());
                println!("{{\"ok\":true,\"sae\":\"{}\",\"offline\":true,\"strict_files\":true,\"inspect\":{}}}", escape_json(&out_sae.display().to_string()), info);
            }
            ExitCode::SUCCESS
        }
        Ok(st) => {
            let _ = fs::remove_file(&tmp_exe);
            eprintln!("rustc failed with exit status {:?}", st.code());
            ExitCode::from(1)
        }
        Err(e) => {
            let _ = fs::remove_file(&tmp_exe);
            eprintln!("Failed to invoke rustc: {}", e);
            ExitCode::from(1)
        }
    }
}

fn find_rust_lld_path() -> Option<PathBuf> {
    let out = Command::new("rustc").args(["--print", "sysroot"]).output().ok()?;
    if !out.status.success() { return None; }
    let sysroot = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let cand = PathBuf::from(sysroot)
        .join("lib/rustlib/x86_64-pc-windows-msvc/bin/rust-lld.exe");
    cand.is_file().then_some(cand)
}

fn configure_rustc_opt_cmd(cmd: &mut Command, fat_lto: bool) {
    cmd.arg("--edition=2021")
        .arg("-C").arg("opt-level=3")
        .arg("-C").arg("target-cpu=native")
        .arg("-C").arg(if fat_lto { "lto=fat" } else { "lto=thin" })
        .arg("-C").arg("codegen-units=1")
        .arg("-C").arg("panic=abort")
        .arg("-C").arg("debuginfo=0")
        .arg("-C").arg("strip=symbols");
    if let Some(lld) = find_rust_lld_path() {
        cmd.arg("-C").arg("linker-flavor=lld-link")
            .arg("-C").arg(format!("linker={}", lld.display()))
            .arg("-C").arg("link-arg=/OPT:REF")
            .arg("-C").arg("link-arg=/OPT:ICF");
    }
}

fn dispatch_run_or_build_cli(cmd: &str, paths: &[PathBuf], path: &Path, rest: &[String]) -> ExitCode {
    if cmd == "run" {
        let fmt = parse_diag_fmt(rest, DiagFormat::Human);
        let profile = rest.iter().any(|a| a == "--profile");
        let (prog_opt, rep, src) = compile_files(paths);
        let Some(prog) = prog_opt.filter(|_| rep.ok) else {
            eprintln!("{}", format_diagnostics(&rep, fmt, &src));
            return ExitCode::from(1);
        };
        let res = run_program(&prog, &rep);
        if !res.stdout.is_empty() { println!("{}", res.stdout); }
        if !res.ok {
            eprintln!("RUNTIME ERROR: {}", res.error.unwrap_or_default());
            return ExitCode::from(1);
        }
        if profile || fmt != DiagFormat::Human { println!("{}", format_diagnostics(&rep, fmt, &src)); }
        if profile {
            let tot_pipe = res.cache_hits + res.cache_misses;
            let hit_pct = if tot_pipe > 0 { 100.0 * res.cache_hits as f64 / tot_pipe as f64 } else { 100.0 };
            println!(
                "{{\"vm_ok\":{},\"ms\":{:.3},\"rt_mem_b\":{},\"rt_cache_b\":{},\"rt_call_b\":{},\"cache_hit_pct\":{:.1},\"clears\":{},\"region_wipes\":{},\"par_lanes\":{}}}",
                res.ok, res.elapsed_ms, res.mem_peak, res.cache_peak, res.call_peak, hit_pct, res.clear_events, res.region_wipes, res.par_lanes_executed
            );
        }
        return ExitCode::SUCCESS;
    }
    if cmd == "build" {
        let (prog_opt, rep, src) = compile_files(paths);
        let Some(prog) = prog_opt.filter(|_| rep.ok) else {
            eprintln!("{}", format_diagnostics(&rep, DiagFormat::Jsonl, &src));
            return ExitCode::from(1);
        };
        let out_exe = parse_out_flag(rest).unwrap_or_else(|| path.with_extension("exe"));
        if let Some(parent) = out_exe.parent() {
            if !parent.as_os_str().is_empty() { let _ = fs::create_dir_all(parent); }
        }
        let tmp_rs = env::temp_dir().join(format!("stackc_build_{}.rs", std::process::id()));
        let rs_code = emit_rust(&prog, &rep);
        if let Err(e) = fs::write(&tmp_rs, rs_code) {
            eprintln!("Failed to write temp Rust source: {}", e);
            return ExitCode::from(1);
        }
        let mut rustc_cmd = Command::new("rustc");
        configure_rustc_opt_cmd(&mut rustc_cmd, rest.iter().any(|a| a == "--lto=fat"));
        let status = rustc_cmd.arg(&tmp_rs).arg("-o").arg(&out_exe).status();
        let _ = fs::remove_file(&tmp_rs);
        return match status {
            Ok(st) if st.success() => {
                println!(
                    "{{\"built\":\"{}\",\"files\":{},\"mem\":[{},{}],\"cache\":[{},{}],\"locks\":0,\"opt_folded\":{},\"opt_fma\":{},\"opt_strength\":{},\"opt_dce\":{}}}",
                    escape_json(&out_exe.display().to_string()), rep.files, rep.mem_peak, rep.mem_cap,
                    rep.cache_peak, rep.cache_cap, rep.opt_folded, rep.opt_fma_fused, rep.opt_strength_red, rep.opt_dce_stmts
                );
                ExitCode::SUCCESS
            }
            Ok(st) => { eprintln!("rustc failed with exit status {:?}", st.code()); ExitCode::from(1) }
            Err(e) => { eprintln!("Failed to invoke rustc: {}", e); ExitCode::from(1) }
        };
    }
    let (_, rep, _) = compile_files(paths);
    let diags: Vec<String> = rep.diagnostics.iter().map(|d| d.to_json_line()).collect();
    let mut comp_entries = Vec::new();
    if let Some(ref res) = rep.component_resolution {
        for alias in &res.module_order {
            if let Some(m) = res.modules.get(alias) {
                let picked: Vec<String> = m.picked.iter().map(|s| format!("\"{}\"", escape_json(s))).collect();
                let pruned: Vec<String> = m.pruned.iter().map(|s| format!("\"{}\"", escape_json(s))).collect();
                let sigs: Vec<String> = m.picked.iter().filter_map(|p| m.signatures.get(p).map(|sig| format!("\"{}\":\"{}\"", escape_json(p), escape_json(sig)))).collect();
                comp_entries.push(format!(
                    "\"{}\":{{\"placement\":\"{}\",\"picked\":[{}],\"pruned\":[{}],\"saved_icache_b\":{},\"signatures\":{{{}}}}}",
                    escape_json(alias), escape_json(&m.manifest_placement), picked.join(","), pruned.join(","), m.icache_saved_b, sigs.join(",")
                ));
            }
        }
    }
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("source.sc");
    println!(
        "{{\"file\":\"{}\",\"telemetry\":{},\"diags\":[{}],\"headroom\":{{\"mem_free_b\":{},\"cache_free_b\":{},\"call_free_b\":{}}},\"components\":{{{}}}}}",
        escape_json(fname), rep.summary_json(), diags.join(","),
        rep.mem_cap.saturating_sub(rep.mem_peak), rep.cache_cap.saturating_sub(rep.cache_peak),
        rep.call_cap.saturating_sub(rep.call_peak), comp_entries.join(",")
    );
    if rep.ok { ExitCode::SUCCESS } else { ExitCode::from(1) }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_stackc_usage();
        return ExitCode::SUCCESS;
    }

    let cmd = args[0].as_str();
    let rest = &args[1..];
    if cmd == "ide" {
        let exe_dir = env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()));
        let ide_exe = exe_dir.map(|d| d.join("stackide.exe")).filter(|p| p.exists()).unwrap_or_else(|| PathBuf::from("stackide.exe"));
        let mut c = Command::new(&ide_exe);
        if let Some(f) = rest.first() { c.arg(f); }
        return match c.spawn() {
            Ok(_) => ExitCode::SUCCESS,
            Err(e) => { eprintln!("Failed to launch {}: {}", ide_exe.display(), e); ExitCode::from(1) }
        };
    }

    let paths = collect_input_paths(rest);
    if paths.is_empty() {
        eprintln!("Missing <file.sc|file.rc> argument.");
        print_stackc_usage();
        return ExitCode::from(1);
    }
    let path = paths[0].clone();

    match cmd {
        "check" => {
            let fmt = parse_diag_fmt(rest, DiagFormat::Jsonl);
            let force_sae = rest.iter().any(|a| a == "--sae");
            let (_, rep, src) = compile_files_with_sae(&paths, force_sae);
            println!("{}", format_diagnostics(&rep, fmt, &src));
            if rep.ok { ExitCode::SUCCESS } else { ExitCode::from(1) }
        }
        "inspect-sae" | "inspect-sai" | "pack-sae" | "pack-sai" | "repack-rans" | "run-sae" | "install-sai" => {
            dispatch_sae_cli(cmd, &path, rest, &args)
        }
        "emit-ir" | "emit-c" | "emit-rs" | "emit-wgsl" | "build-lib" | "lib" => {
            dispatch_emit_cli(cmd, &paths, &path, rest)
        }
        "build-sae" | "build-sai" => dispatch_build_sae_cli(cmd, &paths, &path, rest),
        "run" | "build" | "ai-pack" => dispatch_run_or_build_cli(cmd, &paths, &path, rest),
        _ => {
            eprintln!("Unknown command '{}'", cmd);
            print_stackc_usage();
            ExitCode::from(1)
        }
    }
}
