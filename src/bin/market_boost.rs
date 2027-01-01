//! `market_boost.exe` v1.0.0 — Portfolio Risk-Efficiency Suite (Research & Analytics Only).

use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

use stackc::market_boost_core::{
    analyze_correlation_sleeves_s3, check_portfolio_mandates, demo_portfolio_assets,
    detect_overlapping_holdings, export_rebalance_csv, export_sample_portfolio_csv,
    format_full_market_report, format_mandates_report, format_optimization_report,
    format_overlap_report, format_rebalance_report, format_regime_report, format_sleeves_report,
    optimize_portfolio_pareto_conic, parse_portfolio_csv, run_full_market_audit,
    run_regime_zcbf_analysis, run_self_test, AssetRecord, PortfolioStrategy, MARKET_BOOST_VERSION,
};
use stackc::market_boost_gui::{run_market_boost_gui, stop_other_market_boost_instances};

fn mb_parse_opt<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let eq = format!("{flag}=");
    let mut i = 0usize;
    while i < args.len() {
        if let Some(v) = args[i].strip_prefix(&eq) { return Some(v); }
        if args[i] == flag { return args.get(i + 1).map(String::as_str); }
        i += 1;
    }
    None
}

fn mb_positional(args: &[String]) -> Vec<&str> {
    const VALUE_FLAGS: &[&str] = &["--strategy", "--out-trades", "--out-report"];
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

fn mb_load_assets(path_opt: Option<&str>) -> Result<Vec<AssetRecord>, String> {
    match path_opt {
        Some(p) => {
            let meta = fs::metadata(p).map_err(|e| format!("Failed to stat '{p}': {e}"))?;
    if meta.len() > 64 * 1024 * 1024 {
        return Err(format!("Input '{p}' exceeds 64 MiB safety cap ({} bytes)", meta.len()));
    }
    let text = fs::read_to_string(p).map_err(|e| format!("Failed to read '{p}': {e}"))?;
            parse_portfolio_csv(&text)
        }
        None => Ok(demo_portfolio_assets()),
    }
}

fn mb_maybe_pause(pause: bool) {
    if pause {
        println!("\nPress Enter to exit...");
        let mut buf = [0u8; 1];
        let _ = io::stdin().read(&mut buf);
    }
}

fn mb_print_help() {
    println!(
        "MarketBoost v{MARKET_BOOST_VERSION} — Portfolio Risk-Efficiency Suite (Research Only)\n\
         Usage:\n\
           market_boost [--gui]                                       Launch Win32 dashboard\n\
           market_boost self-test                                     Run all engine self-tests\n\
           market_boost demo [--strategy=balanced|defensive|growth|crisis]\n\
           market_boost audit-csv <in.csv> [--strategy=...] [--out-trades=t.csv] [--out-report=r.txt]\n\
           market_boost export-sample <out.csv>                       Write 18-asset template CSV\n\
           market_boost optimize [in.csv] [--strategy=...] [--out-trades=t.csv]\n\
           market_boost risk-forecast [in.csv] [--strategy=...]\n\
           market_boost correlation-sleeves [in.csv]                  ChromaSAT + S^3 twins\n\
           market_boost check-mandates [in.csv] [--conflict]          HyperSAT CDCL + MUS\n\
           market_boost etf-overlap [in.csv]                          BalTrit64 ETF overlap\n\
           market_boost rebalance [in.csv] [--strategy=...] [--out-trades=t.csv]\n\
           market_boost --stop-gui | --version | --help"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pause = args.iter().any(|a| a == "--pause");
    let quiet = args.iter().any(|a| a == "--quiet");
    let conflict = args.iter().any(|a| a == "--conflict");

    if args.iter().any(|a| a == "--stop-gui") {
        stop_other_market_boost_instances();
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| matches!(a.as_str(), "--version" | "-V")) {
        println!("MarketBoost {MARKET_BOOST_VERSION}");
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| matches!(a.as_str(), "--help" | "-h")) {
        mb_print_help();
        return ExitCode::SUCCESS;
    }
    if args.is_empty() || args.iter().any(|a| a == "--gui") {
        return if run_market_boost_gui() == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }

    let strategy = match mb_parse_opt(&args, "--strategy") {
        Some(raw) => match PortfolioStrategy::parse(raw) {
            Some(s) => s,
            None => {
                eprintln!("Unknown --strategy '{raw}'. Use balanced, defensive, growth, or crisis.");
                return ExitCode::FAILURE;
            }
        },
        None => PortfolioStrategy::Balanced,
    };
    let out_trades = mb_parse_opt(&args, "--out-trades");
    let out_report = mb_parse_opt(&args, "--out-report");
    let pos = mb_positional(&args);
    let cmd = pos.first().copied().unwrap_or("demo");

    let exit_ok = match cmd {
        "self-test" => {
            let (ok, msg) = run_self_test();
            if !quiet { println!("{msg}"); }
            ok
        }
        "export-sample" => {
            let Some(out_path) = pos.get(1) else {
                eprintln!("Usage: market_boost export-sample <out.csv>");
                return ExitCode::FAILURE;
            };
            match fs::write(out_path, export_sample_portfolio_csv(&demo_portfolio_assets())) {
                Ok(()) => {
                    if !quiet { println!("MARKET_BOOST_SAMPLE_CSV|path={out_path}|assets=18"); }
                    true
                }
                Err(e) => { eprintln!("Failed to write '{out_path}': {e}"); false }
            }
        }
        "demo" | "audit-csv" => {
            let in_path = if cmd == "audit-csv" { pos.get(1).copied() } else { None };
            if cmd == "audit-csv" && in_path.is_none() {
                eprintln!("Usage: market_boost audit-csv <in.csv> [--out-trades=t.csv]");
                return ExitCode::FAILURE;
            }
            match mb_load_assets(in_path) {
                Ok(assets) => {
                    let audit = run_full_market_audit(&assets, strategy);
                    let rep = format_full_market_report(&audit);
                    if !quiet { println!("{rep}"); }
                    let mut ok = true;
                    if let Some(p) = out_trades {
                        if let Err(e) = fs::write(p, export_rebalance_csv(&audit.opt)) {
                            eprintln!("Failed to write --out-trades '{p}': {e}");
                            ok = false;
                        } else if !quiet { println!("Wrote rebalance trades CSV: {p}"); }
                    }
                    if let Some(p) = out_report {
                        if let Err(e) = fs::write(p, &rep) {
                            eprintln!("Failed to write --out-report '{p}': {e}");
                            ok = false;
                        } else if !quiet { println!("Wrote report: {p}"); }
                    }
                    ok
                }
                Err(e) => { eprintln!("ERROR: {e}"); false }
            }
        }
        "optimize" | "rebalance" => match mb_load_assets(pos.get(1).copied()) {
            Ok(assets) => {
                let reg = run_regime_zcbf_analysis(&assets, strategy);
                let opt = optimize_portfolio_pareto_conic(&assets, strategy, &reg);
                if !quiet {
                    println!("{}", if cmd == "optimize" { format_optimization_report(&opt) } else { format_rebalance_report(&opt) });
                }
                if let Some(p) = out_trades {
                    if let Err(e) = fs::write(p, export_rebalance_csv(&opt)) {
                        eprintln!("Failed to write '{p}': {e}");
                        return ExitCode::FAILURE;
                    }
                    if !quiet { println!("Wrote rebalance trades CSV: {p}"); }
                }
                true
            }
            Err(e) => { eprintln!("ERROR: {e}"); false }
        },
        "risk-forecast" => match mb_load_assets(pos.get(1).copied()) {
            Ok(assets) => { println!("{}", format_regime_report(&run_regime_zcbf_analysis(&assets, strategy))); true }
            Err(e) => { eprintln!("ERROR: {e}"); false }
        },
        "correlation-sleeves" => match mb_load_assets(pos.get(1).copied()) {
            Ok(assets) => {
                let reg = run_regime_zcbf_analysis(&assets, strategy);
                println!("{}", format_sleeves_report(&analyze_correlation_sleeves_s3(&assets, &reg)));
                true
            }
            Err(e) => { eprintln!("ERROR: {e}"); false }
        },
        "check-mandates" => match mb_load_assets(pos.get(1).copied()) {
            Ok(assets) => {
                let reg = run_regime_zcbf_analysis(&assets, strategy);
                let opt = optimize_portfolio_pareto_conic(&assets, strategy, &reg);
                println!("{}", format_mandates_report(&check_portfolio_mandates(&assets, &opt, conflict)));
                true
            }
            Err(e) => { eprintln!("ERROR: {e}"); false }
        },
        "etf-overlap" => match mb_load_assets(pos.get(1).copied()) {
            Ok(assets) => { println!("{}", format_overlap_report(&detect_overlapping_holdings(&assets))); true }
            Err(e) => { eprintln!("ERROR: {e}"); false }
        },
        other => { eprintln!("Unknown command: '{other}'"); mb_print_help(); false }
    };

    mb_maybe_pause(pause);
    if exit_ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
