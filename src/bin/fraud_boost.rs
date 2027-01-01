//! `fraud_boost.exe` v1.0.0 — Offline Fraud Detection & Forensic Investigation Suite.

use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

use stackc::fraud_boost_core::{
    analyze_rings_and_morton, check_fraud_policies, demo_fraud_casebook, detect_duplicate_invoices,
    export_case_queue_csv, export_sample_casebook_csv, format_dup_invoice_report,
    format_full_fraud_report, format_policy_report, format_rings_morton_report,
    format_rls_drift_report, optimize_thresholds_pareto_zcbf, parse_casebook_csv,
    run_full_fraud_audit, run_self_test, score_transactions_rls_s3, seal_evidence_report,
    verify_sealed_report, FraudPolicy, TxnRecord, FRAUD_BOOST_VERSION,
};
use stackc::fraud_boost_gui::{run_fraud_boost_gui, stop_other_fraud_boost_instances};

fn fb_parse_opt<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let eq = format!("{flag}=");
    let mut i = 0usize;
    while i < args.len() {
        if let Some(v) = args[i].strip_prefix(&eq) { return Some(v); }
        if args[i] == flag { return args.get(i + 1).map(String::as_str); }
        i += 1;
    }
    None
}

fn fb_parse_feedback(args: &[String]) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let spec_opt = if let Some(s) = a.strip_prefix("--feedback=") {
            Some(s)
        } else if a == "--feedback" {
            i += 1;
            args.get(i).map(|s| s.as_str())
        } else {
            None
        };
        if let Some(spec) = spec_opt {
            if let Some((tid, lbl)) = spec.split_once('=') {
                let is_fraud = matches!(lbl.trim().to_ascii_uppercase().as_str(), "FRAUD" | "1" | "TRUE");
                out.push((tid.trim().to_string(), is_fraud));
            }
        }
        i += 1;
    }
    out
}

fn fb_positional(args: &[String]) -> Vec<&str> {
    const VALUE_FLAGS: &[&str] = &["--policy", "--out-queue", "--out-sar", "--feedback"];
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if VALUE_FLAGS.contains(&a) { i += 2; continue; }
        if !a.starts_with('-') { out.push(a); }
        i += 1;
    }
    out
}

fn fb_load_txns(path_opt: Option<&str>) -> Result<Vec<TxnRecord>, String> {
    match path_opt {
        Some(p) => {
            let meta = fs::metadata(p).map_err(|e| format!("Failed to stat '{p}': {e}"))?;
    if meta.len() > 64 * 1024 * 1024 {
        return Err(format!("Input '{p}' exceeds 64 MiB safety cap ({} bytes)", meta.len()));
    }
    let text = fs::read_to_string(p).map_err(|e| format!("Failed to read '{p}': {e}"))?;
            parse_casebook_csv(&text)
        }
        None => Ok(demo_fraud_casebook()),
    }
}

fn fb_maybe_pause(pause: bool) {
    if pause {
        println!("\nPress Enter to exit...");
        let mut buf = [0u8; 1];
        let _ = io::stdin().read(&mut buf);
    }
}

fn fb_print_help() {
    println!(
        "FraudBoost v{FRAUD_BOOST_VERSION} — Offline Fraud Detection & Forensic Investigation Suite\n\
         Usage:\n\
           fraud_boost [--gui]                                      Launch investigator workstation\n\
           fraud_boost self-test                                    Run all 6 engine self-tests\n\
           fraud_boost demo [--policy=balanced|zero-fp|aml|audit] [--feedback=TXN-ID=FRAUD|LEGIT]\n\
           fraud_boost audit-csv <in.csv> [--policy=...] [--out-queue=q.csv] [--out-sar=sar.txt]\n\
           fraud_boost export-sample <out.csv>                      Write 36-txn template CSV\n\
           fraud_boost rings [in.csv]                               ChromaSAT K4 + Morton23\n\
           fraud_boost check-policy [in.csv] [--conflict]           HyperSAT CDCL + MUS\n\
           fraud_boost dup-invoices [in.csv]                        BalTrit64 duplicate invoices\n\
           fraud_boost rls-drift [in.csv] [--feedback=TXN=FRAUD]    Bierman RLS + S^3 drift\n\
           fraud_boost verify-seal <sealed_report.txt>              Verify SHA-256 chain of custody\n\
           fraud_boost --stop-gui | --version | --help"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pause = args.iter().any(|a| a == "--pause");
    let quiet = args.iter().any(|a| a == "--quiet");
    let conflict = args.iter().any(|a| a == "--conflict");
    let feedback = fb_parse_feedback(&args);

    if args.iter().any(|a| a == "--stop-gui") {
        stop_other_fraud_boost_instances();
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| matches!(a.as_str(), "--version" | "-V")) {
        println!("FraudBoost {FRAUD_BOOST_VERSION}");
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| matches!(a.as_str(), "--help" | "-h")) {
        fb_print_help();
        return ExitCode::SUCCESS;
    }
    if args.is_empty() || args.iter().any(|a| a == "--gui") {
        return if run_fraud_boost_gui() == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }

    let policy = match fb_parse_opt(&args, "--policy") {
        Some(raw) => match FraudPolicy::parse(raw) {
            Some(p) => p,
            None => {
                eprintln!("Unknown --policy '{raw}'. Use balanced, zero-fp, aml, or audit.");
                return ExitCode::FAILURE;
            }
        },
        None => FraudPolicy::BalancedOps,
    };
    let out_queue = fb_parse_opt(&args, "--out-queue");
    let out_sar = fb_parse_opt(&args, "--out-sar");
    let pos = fb_positional(&args);
    let cmd = pos.first().copied().unwrap_or("demo");

    let exit_ok = match cmd {
        "self-test" => {
            let (ok, msg) = run_self_test();
            if !quiet { println!("{msg}"); }
            ok
        }
        "export-sample" => {
            let Some(out_path) = pos.get(1) else {
                eprintln!("Usage: fraud_boost export-sample <out.csv>");
                return ExitCode::FAILURE;
            };
            match fs::write(out_path, export_sample_casebook_csv(&demo_fraud_casebook())) {
                Ok(()) => {
                    if !quiet { println!("FRAUD_BOOST_SAMPLE_CSV|path={out_path}|txns=36"); }
                    true
                }
                Err(e) => { eprintln!("Failed to write '{out_path}': {e}"); false }
            }
        }
        "verify-seal" => {
            let Some(path) = pos.get(1) else {
                eprintln!("Usage: fraud_boost verify-seal <sealed_report.txt>");
                return ExitCode::FAILURE;
            };
            match fs::read_to_string(path) {
                Ok(content) => {
                    let (ok, msg) = verify_sealed_report(&content);
                    if !quiet { println!("{msg}"); }
                    ok
                }
                Err(e) => { eprintln!("Failed to read '{path}': {e}"); false }
            }
        }
        "demo" | "audit-csv" => {
            let in_path = if cmd == "audit-csv" { pos.get(1).copied() } else { None };
            if cmd == "audit-csv" && in_path.is_none() {
                eprintln!("Usage: fraud_boost audit-csv <in.csv> [--out-queue=q.csv] [--out-sar=sar.txt]");
                return ExitCode::FAILURE;
            }
            match fb_load_txns(in_path) {
                Ok(txns) => {
                    let audit = run_full_fraud_audit(&txns, policy, &feedback);
                    let rep = format_full_fraud_report(&audit);
                    if !quiet { println!("{rep}"); }
                    let mut ok = true;
                    if let Some(p) = out_queue {
                        if let Err(e) = fs::write(p, export_case_queue_csv(&audit.opt)) {
                            eprintln!("Failed to write --out-queue '{p}': {e}");
                            ok = false;
                        } else if !quiet { println!("Wrote fraud queue CSV: {p}"); }
                    }
                    if let Some(p) = out_sar {
                        let (sealed, digest) = seal_evidence_report(&rep);
                        if let Err(e) = fs::write(p, sealed) {
                            eprintln!("Failed to write --out-sar '{p}': {e}");
                            ok = false;
                        } else if !quiet { println!("Wrote SHA-256 sealed SAR report: {p} (SHA256={digest})"); }
                    }
                    ok
                }
                Err(e) => { eprintln!("ERROR: {e}"); false }
            }
        }
        "rings" => match fb_load_txns(pos.get(1).copied()) {
            Ok(txns) => { println!("{}", format_rings_morton_report(&analyze_rings_and_morton(&txns))); true }
            Err(e) => { eprintln!("ERROR: {e}"); false }
        },
        "check-policy" => match fb_load_txns(pos.get(1).copied()) {
            Ok(txns) => {
                let rls = score_transactions_rls_s3(&txns, &feedback);
                let opt = optimize_thresholds_pareto_zcbf(&txns, &rls, policy);
                println!("{}", format_policy_report(&check_fraud_policies(&opt, conflict)));
                true
            }
            Err(e) => { eprintln!("ERROR: {e}"); false }
        },
        "dup-invoices" => match fb_load_txns(pos.get(1).copied()) {
            Ok(txns) => { println!("{}", format_dup_invoice_report(&detect_duplicate_invoices(&txns))); true }
            Err(e) => { eprintln!("ERROR: {e}"); false }
        },
        "rls-drift" => match fb_load_txns(pos.get(1).copied()) {
            Ok(txns) => { println!("{}", format_rls_drift_report(&score_transactions_rls_s3(&txns, &feedback))); true }
            Err(e) => { eprintln!("ERROR: {e}"); false }
        },
        other => { eprintln!("Unknown command: '{other}'"); fb_print_help(); false }
    };

    fb_maybe_pause(pause);
    if exit_ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
