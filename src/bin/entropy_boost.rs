//! `entropy_boost.exe` v1.0.0 — Adaptive Entropy Chaser & Extended Randomness Suite.

use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

use stackc::entropy_boost_core::{
    benchmark_1mb_throughput, chase_noisy_signal, demo_noisy_signal,
    extract_pure_lhl_from_signal, format_bench_1mb_report, format_chase_report,
    format_comparison_report, format_suite_report, generate_hybrid_chacha20_lhl_bytes,
    run_adversarial_comparison, run_full_randomness_suite, run_self_test,
    ENTROPY_BOOST_VERSION,
};
use stackc::entropy_boost_gui::{run_entropy_boost_gui, stop_other_entropy_boost_instances};

fn maybe_pause(pause: bool) {
    if pause { println!("\nPress Enter to exit..."); let mut b = [0u8; 1]; let _ = io::stdin().read(&mut b); }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pause = args.iter().any(|a| a == "--pause");
    if args.iter().any(|a| a == "--stop-gui") { stop_other_entropy_boost_instances(); return ExitCode::SUCCESS; }
    if args.iter().any(|a| matches!(a.as_str(), "--version" | "-V")) { println!("EntropyBoost {ENTROPY_BOOST_VERSION}"); return ExitCode::SUCCESS; }
    if args.iter().any(|a| matches!(a.as_str(), "--help" | "-h")) {
        println!("EntropyBoost v{ENTROPY_BOOST_VERSION}\n  --gui | self-test | chase [file] | bench-1mb | compare | proof-lhl [file] | proof-hybrid [file] | generate-1mb <out.bin> | --stop-gui");
        return ExitCode::SUCCESS;
    }
    if args.is_empty() || args.iter().any(|a| a == "--gui") {
        return if run_entropy_boost_gui() == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    let pos: Vec<&str> = args.iter().map(String::as_str).filter(|a| !a.starts_with('-')).collect();
    let cmd = pos.first().copied().unwrap_or("chase");
    let load = |p: Option<&str>| -> Result<Vec<u8>, String> {
        match p {
            Some(f) => {
                use std::io::Read;
                let mut b = Vec::new();
                fs::File::open(f)
                    .and_then(|file| file.take(262_144).read_to_end(&mut b))
                    .map_err(|e| format!("Failed to read input '{f}': {e}"))?;
                if b.len() < 1024 {
                    return Err(format!("Input file '{f}' too small ({} B; need >= 1024 B)", b.len()));
                }
                Ok(b)
            }
            None => Ok(demo_noisy_signal(65_536)),
        }
    };
    let ok = match cmd {
        "self-test" => { let (ok, m) = run_self_test(); println!("{m}"); ok }
        "chase" => match load(pos.get(1).copied()) {
            Ok(b) => { println!("{}", format_chase_report(&chase_noisy_signal(&b))); true }
            Err(e) => { eprintln!("ENTROPY_BOOST_ERR|{e}"); false }
        },
        "bench-1mb" => { println!("{}", format_bench_1mb_report(&benchmark_1mb_throughput())); true }
        "compare" => { println!("{}", format_comparison_report(&run_adversarial_comparison(32_768))); true }
        "proof-lhl" => match load(pos.get(1).copied()) {
            Ok(b) => {
                let ch = chase_noisy_signal(&b);
                let out = extract_pure_lhl_from_signal(&ch.chased_bytes, 32_768, ch.oversample_ratio);
                println!("{}", format_suite_report(&run_full_randomness_suite("EntropyBoost_Chased_Pure_LHL", &out)));
                true
            }
            Err(e) => { eprintln!("ENTROPY_BOOST_ERR|{e}"); false }
        },
        "proof-hybrid" => match load(pos.get(1).copied()) {
            Ok(b) => {
                let ch = chase_noisy_signal(&b);
                let out = generate_hybrid_chacha20_lhl_bytes(32_768, &ch.chased_bytes);
                println!("{}", format_suite_report(&run_full_randomness_suite("EntropyBoost_Hybrid_ChaCha20_LHL", &out)));
                true
            }
            Err(e) => { eprintln!("ENTROPY_BOOST_ERR|{e}"); false }
        },
        "generate-1mb" => {
            let Some(out_p) = pos.get(1) else { eprintln!("Usage: entropy_boost generate-1mb <out.bin>"); return ExitCode::FAILURE; };
            let ch = chase_noisy_signal(&demo_noisy_signal(65_536));
            let bytes = generate_hybrid_chacha20_lhl_bytes(1_048_576, &ch.chased_bytes);
            match fs::write(out_p, bytes) {
                Ok(()) => { println!("ENTROPY_BOOST_1MB_OK|path={out_p}|bytes=1048576"); true }
                Err(e) => { eprintln!("ERROR: {e}"); false }
            }
        }
        other => { eprintln!("Unknown command: {other}"); false }
    };
    maybe_pause(pause);
    if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
