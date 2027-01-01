//! `stock_boost.exe` v1.0.0 — Warehouse & Supply-Chain Stock Efficiency Suite.

use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

use stackc::stock_boost_core::{
    check_warehouse_constraints, deduplicate_skus, demo_warehouse_skus, export_order_plan_csv,
    export_sample_csv, format_constraints_report, format_deadstock_report, format_dedup_report,
    format_forecast_report, format_full_audit_report, format_pareto_report,
    format_slotting_report, optimize_slotting_and_waves, parse_inventory_csv,
    run_full_stock_audit, run_rls_zcbf_forecast, run_self_test, solve_pareto_reorder_plan,
    SkuRecord, StockPolicy, STOCK_BOOST_VERSION,
};
use stackc::stock_boost_gui::{run_stock_boost_gui, stop_other_stock_boost_instances};

fn sb_parse_opt<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let eq = format!("{flag}=");
    let mut i = 0usize;
    while i < args.len() {
        if let Some(v) = args[i].strip_prefix(&eq) {
            return Some(v);
        }
        if args[i] == flag {
            return args.get(i + 1).map(String::as_str);
        }
        i += 1;
    }
    None
}

fn sb_positional(args: &[String]) -> Vec<&str> {
    const VALUE_FLAGS: &[&str] = &["--policy", "--out-csv", "--out-report"];
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if VALUE_FLAGS.contains(&a) {
            i += 2;
            continue;
        }
        if !a.starts_with('-') {
            out.push(a);
        }
        i += 1;
    }
    out
}

fn sb_load_skus(path_opt: Option<&str>) -> Result<Vec<SkuRecord>, String> {
    match path_opt {
        Some(p) => {
            let meta = fs::metadata(p).map_err(|e| format!("Failed to stat '{p}': {e}"))?;
    if meta.len() > 64 * 1024 * 1024 {
        return Err(format!("Input '{p}' exceeds 64 MiB safety cap ({} bytes)", meta.len()));
    }
    let text = fs::read_to_string(p).map_err(|e| format!("Failed to read '{p}': {e}"))?;
            parse_inventory_csv(&text)
        }
        None => Ok(demo_warehouse_skus()),
    }
}

fn sb_maybe_pause(pause: bool) {
    if pause {
        println!("\nPress Enter to exit...");
        let mut buf = [0u8; 1];
        let _ = io::stdin().read(&mut buf);
    }
}

fn sb_print_help() {
    println!(
        "StockBoost v{STOCK_BOOST_VERSION} — Warehouse & Supply-Chain Stock Efficiency Suite\n\
         Usage:\n\
           stock_boost [--gui]                                      Launch native Win32 dashboard\n\
           stock_boost self-test                                    Run all 5 engine self-tests\n\
           stock_boost demo [--policy=balanced|cash|zero-stockout|peak]\n\
           stock_boost audit-csv <in.csv> [--policy=...] [--out-csv=orders.csv] [--out-report=out.txt]\n\
           stock_boost export-sample <out.csv>                      Write 24-SKU template CSV\n\
           stock_boost plan-orders [in.csv] [--policy=...] [--out-csv=orders.csv]\n\
           stock_boost forecast [in.csv] [--policy=...]\n\
           stock_boost slot-warehouse [in.csv]                      Morton23 + ChromaSAT waves\n\
           stock_boost check-rules [in.csv] [--conflict]            HyperSAT CDCL + MUS debugger\n\
           stock_boost dedup-skus [in.csv]                          BalTrit64 SKU deduplicator\n\
           stock_boost dead-stock [in.csv]                          >120-day working-capital traps\n\
           stock_boost --stop-gui | --version | --help"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pause = args.iter().any(|a| a == "--pause");
    let quiet = args.iter().any(|a| a == "--quiet");
    let conflict = args.iter().any(|a| a == "--conflict");

    if args.iter().any(|a| a == "--stop-gui") {
        stop_other_stock_boost_instances();
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| matches!(a.as_str(), "--version" | "-V")) {
        println!("StockBoost {STOCK_BOOST_VERSION}");
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| matches!(a.as_str(), "--help" | "-h")) {
        sb_print_help();
        return ExitCode::SUCCESS;
    }
    if args.is_empty() || args.iter().any(|a| a == "--gui") {
        return if run_stock_boost_gui() == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    let policy = match sb_parse_opt(&args, "--policy") {
        Some(raw) => match StockPolicy::parse(raw) {
            Some(p) => p,
            None => {
                eprintln!("Unknown --policy '{raw}'. Use balanced, cash, zero-stockout, or peak.");
                return ExitCode::FAILURE;
            }
        },
        None => StockPolicy::Balanced,
    };
    let out_csv = sb_parse_opt(&args, "--out-csv");
    let out_report = sb_parse_opt(&args, "--out-report");
    let pos = sb_positional(&args);
    let cmd = pos.first().copied().unwrap_or("demo");

    let exit_ok = match cmd {
        "self-test" => {
            let (ok, msg) = run_self_test();
            if !quiet {
                println!("{msg}");
            }
            ok
        }
        "export-sample" => {
            let Some(out_path) = pos.get(1) else {
                eprintln!("Usage: stock_boost export-sample <out.csv>");
                return ExitCode::FAILURE;
            };
            match fs::write(out_path, export_sample_csv(&demo_warehouse_skus())) {
                Ok(()) => {
                    if !quiet {
                        println!("STOCK_BOOST_SAMPLE_CSV|path={out_path}|skus=24");
                    }
                    true
                }
                Err(e) => {
                    eprintln!("Failed to write '{out_path}': {e}");
                    false
                }
            }
        }
        "demo" | "audit-csv" => {
            let in_path = if cmd == "audit-csv" { pos.get(1).copied() } else { None };
            if cmd == "audit-csv" && in_path.is_none() {
                eprintln!("Usage: stock_boost audit-csv <in.csv> [--out-csv=orders.csv]");
                return ExitCode::FAILURE;
            }
            match sb_load_skus(in_path) {
                Ok(skus) => {
                    let audit = run_full_stock_audit(&skus, policy);
                    let rep = format_full_audit_report(&audit);
                    if !quiet {
                        println!("{rep}");
                    }
                    let mut ok = true;
                    if let Some(p) = out_csv {
                        if let Err(e) = fs::write(p, export_order_plan_csv(&audit.pareto)) {
                            eprintln!("Failed to write --out-csv '{p}': {e}");
                            ok = false;
                        } else if !quiet {
                            println!("Wrote order plan CSV: {p}");
                        }
                    }
                    if let Some(p) = out_report {
                        if let Err(e) = fs::write(p, &rep) {
                            eprintln!("Failed to write --out-report '{p}': {e}");
                            ok = false;
                        } else if !quiet {
                            println!("Wrote report: {p}");
                        }
                    }
                    ok
                }
                Err(e) => {
                    eprintln!("ERROR: {e}");
                    false
                }
            }
        }
        "plan-orders" => match sb_load_skus(pos.get(1).copied()) {
            Ok(skus) => {
                let fc = run_rls_zcbf_forecast(&skus, policy);
                let plan = solve_pareto_reorder_plan(&skus, policy, &fc);
                if !quiet {
                    println!("{}", format_pareto_report(&plan));
                }
                if let Some(p) = out_csv {
                    if let Err(e) = fs::write(p, export_order_plan_csv(&plan)) {
                        eprintln!("Failed to write '{p}': {e}");
                        return ExitCode::FAILURE;
                    }
                    if !quiet {
                        println!("Wrote order plan CSV: {p}");
                    }
                }
                true
            }
            Err(e) => {
                eprintln!("ERROR: {e}");
                false
            }
        },
        "forecast" => match sb_load_skus(pos.get(1).copied()) {
            Ok(skus) => {
                println!("{}", format_forecast_report(&run_rls_zcbf_forecast(&skus, policy)));
                true
            }
            Err(e) => {
                eprintln!("ERROR: {e}");
                false
            }
        },
        "slot-warehouse" => match sb_load_skus(pos.get(1).copied()) {
            Ok(skus) => {
                println!("{}", format_slotting_report(&optimize_slotting_and_waves(&skus)));
                true
            }
            Err(e) => {
                eprintln!("ERROR: {e}");
                false
            }
        },
        "check-rules" => match sb_load_skus(pos.get(1).copied()) {
            Ok(skus) => {
                let fc = run_rls_zcbf_forecast(&skus, policy);
                let plan = solve_pareto_reorder_plan(&skus, policy, &fc);
                println!("{}", format_constraints_report(&check_warehouse_constraints(&plan, conflict)));
                true
            }
            Err(e) => {
                eprintln!("ERROR: {e}");
                false
            }
        },
        "dedup-skus" => match sb_load_skus(pos.get(1).copied()) {
            Ok(skus) => {
                println!("{}", format_dedup_report(&deduplicate_skus(&skus)));
                true
            }
            Err(e) => {
                eprintln!("ERROR: {e}");
                false
            }
        },
        "dead-stock" => match sb_load_skus(pos.get(1).copied()) {
            Ok(skus) => {
                let fc = run_rls_zcbf_forecast(&skus, policy);
                let plan = solve_pareto_reorder_plan(&skus, policy, &fc);
                println!("{}", format_deadstock_report(&plan));
                true
            }
            Err(e) => {
                eprintln!("ERROR: {e}");
                false
            }
        },
        other => {
            eprintln!("Unknown command: '{other}'");
            sb_print_help();
            false
        }
    };

    sb_maybe_pause(pause);
    if exit_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
