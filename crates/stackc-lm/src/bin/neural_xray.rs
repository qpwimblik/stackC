//! `neural_xray` — Zero-Dependency Neural X-Ray & Model Auditor CLI.

use std::env;
use std::fs;
use std::path::Path;
use std::process;

use stackc_lm::neural_xray_core::{
    audit_belief_consistency, audit_gguf_file, audit_synthetic_model, diff_gguf_files,
    format_activation_trace_text, format_consistency_text, format_model_audit_text,
    report_to_json, run_activation_xray_trace, sample_belief_clauses, self_test,
};

fn parse_usize_flag(args: &[String], prefix: &str, default: usize) -> usize {
    for a in args {
        if let Some(val) = a.strip_prefix(prefix) {
            if let Ok(n) = val.parse::<usize>() {
                return n;
            }
        }
    }
    default
}

fn parse_opt_str_flag<'a>(args: &'a [String], prefix: &str) -> Option<&'a str> {
    for a in args {
        if let Some(val) = a.strip_prefix(prefix) {
            return Some(val);
        }
    }
    None
}

fn print_usage() {
    println!(
        "neural_xray — Zero-Dependency Neural X-Ray / Model Auditor\n\
         Usage:\n\
           neural_xray self-test\n\
           neural_xray demo-audit [--json-out=PATH]\n\
           neural_xray audit-gguf <file.gguf> [--max-tensors=16] [--max-rows=128] [--json-out=PATH]\n\
           neural_xray diff-gguf <base.gguf> <mod.gguf> [--max-tensors=16] [--max-rows=128]\n\
           neural_xray trace-activations [--steps=16] [--inject-anomaly=9]\n\
           neural_xray check-consistency [--contradiction]"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("help");

    match cmd {
        "self-test" => match self_test() {
            Ok(msg) => println!("{}", msg),
            Err(e) => {
                eprintln!("ERROR: {}", e);
                process::exit(1);
            }
        },
        "demo-audit" => {
            let report = audit_synthetic_model();
            let trace = run_activation_xray_trace(16, Some(9));
            let (nv, cl) = sample_belief_clauses(true);
            let cons = audit_belief_consistency(nv, &cl);
            println!("{}", format_model_audit_text(&report));
            if let Some(out_path) = parse_opt_str_flag(&args, "--json-out=") {
                let json = report_to_json(&report, Some(&trace), Some(&cons));
                if let Err(e) = fs::write(out_path, json) {
                    eprintln!("ERROR writing JSON {}: {}", out_path, e);
                    process::exit(1);
                }
                println!("Wrote JSON report: {}", out_path);
            }
        }
        "audit-gguf" => {
            let Some(path_str) = args.get(1) else {
                eprintln!("ERROR: missing <file.gguf>");
                print_usage();
                process::exit(2);
            };
            let max_t = parse_usize_flag(&args, "--max-tensors=", 16);
            let max_r = parse_usize_flag(&args, "--max-rows=", 128);
            match audit_gguf_file(Path::new(path_str), max_t, max_r) {
                Ok(report) => {
                    println!("{}", format_model_audit_text(&report));
                    if let Some(out_path) = parse_opt_str_flag(&args, "--json-out=") {
                        let json = report_to_json(&report, None, None);
                        if let Err(e) = fs::write(out_path, json) {
                            eprintln!("ERROR writing JSON {}: {}", out_path, e);
                            process::exit(1);
                        }
                        println!("Wrote JSON report: {}", out_path);
                    }
                }
                Err(e) => {
                    eprintln!("ERROR: {}", e);
                    process::exit(1);
                }
            }
        }
        "diff-gguf" => {
            let (Some(base_s), Some(mod_s)) = (args.get(1), args.get(2)) else {
                eprintln!("ERROR: missing <base.gguf> <mod.gguf>");
                print_usage();
                process::exit(2);
            };
            let max_t = parse_usize_flag(&args, "--max-tensors=", 16);
            let max_r = parse_usize_flag(&args, "--max-rows=", 128);
            match diff_gguf_files(Path::new(base_s), Path::new(mod_s), max_t, max_r) {
                Ok(d) => {
                    println!(
                        "Neural X-Ray Model Diff\n  Base: {}\n  Mod:  {}\n  Matched: {} | mean_sign_flip={:.2}% | mean_cos={:.4} | new_outliers={}\n",
                        d.base_source, d.mod_source, d.matched_tensors,
                        d.mean_sign_flip_pct, d.mean_cosine_sim, d.total_new_outliers
                    );
                    println!(
                        "{:<28} {:<10} {:>8} {:>8} {:>9} {:>6} {:<8}",
                        "Tensor", "Shape", "Flip%", "Cos", "RelL2", "NewOut", "Status"
                    );
                    for t in &d.diffs {
                        println!(
                            "{:<28} {:>4}x{:<5} {:>7.2}% {:>8.4} {:>9.4} {:>6} {:<8}",
                            t.name, t.rows, t.cols, t.sign_flip_pct, t.cosine_sim,
                            t.rel_l2_delta, t.new_outliers, t.status
                        );
                    }
                }
                Err(e) => {
                    eprintln!("ERROR: {}", e);
                    process::exit(1);
                }
            }
        }
        "trace-activations" => {
            let steps = parse_usize_flag(&args, "--steps=", 16);
            let anomaly = parse_opt_str_flag(&args, "--inject-anomaly=")
                .and_then(|v| v.parse::<usize>().ok());
            let tr = run_activation_xray_trace(steps, anomaly);
            println!("{}", format_activation_trace_text(&tr));
        }
        "check-consistency" => {
            let inject = args.iter().any(|a| a == "--contradiction");
            let (nv, cl) = sample_belief_clauses(inject);
            let rep = audit_belief_consistency(nv, &cl);
            println!("{}", format_consistency_text(&rep));
        }
        _ => print_usage(),
    }
}
