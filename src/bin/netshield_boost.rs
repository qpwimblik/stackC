//! `netshield_boost.exe` v1.0.0 — Timing Privacy & Stateless LHL DDoS Defender.

use std::io::{self, Read};
use std::process::ExitCode;

use stackc::netshield_boost_core::{
    audit_windows_net_posture, check_network_policies, format_ddos_report, format_mtd_report,
    format_policy_report, format_posture_report, format_timing_report, format_triage_report,
    generate_mtd_epoch_schedule, run_self_test, simulate_adaptive_triage, simulate_ddos_defense,
    simulate_timing_defense, NETSHIELD_BOOST_VERSION,
};
use stackc::netshield_boost_gui::{run_netshield_boost_gui, stop_other_netshield_boost_instances};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pause = args.iter().any(|a| a == "--pause");
    let conflict = args.iter().any(|a| a == "--conflict");
    if args.iter().any(|a| a == "--stop-gui") { stop_other_netshield_boost_instances(); return ExitCode::SUCCESS; }
    if args.iter().any(|a| matches!(a.as_str(), "--version" | "-V")) { println!("NetShieldBoost {NETSHIELD_BOOST_VERSION}"); return ExitCode::SUCCESS; }
    if args.iter().any(|a| matches!(a.as_str(), "--help" | "-h")) {
        println!("NetShieldBoost v{NETSHIELD_BOOST_VERSION}\n  --gui | self-test | audit | sim-ddos | sim-triage | sim-timing | mtd | check-policy [--conflict] | --stop-gui");
        return ExitCode::SUCCESS;
    }
    if args.is_empty() || args.iter().any(|a| a == "--gui") {
        return if run_netshield_boost_gui() == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    let cmd = args.iter().map(String::as_str).find(|a| !a.starts_with('-')).unwrap_or("audit");
    let ok = match cmd {
        "self-test" => { let (ok, m) = run_self_test(); println!("{m}"); ok }
        "audit" => { println!("{}", format_posture_report(&audit_windows_net_posture())); true }
        "sim-ddos" => { println!("{}", format_ddos_report(&simulate_ddos_defense())); true }
        "sim-triage" => { println!("{}", format_triage_report(&simulate_adaptive_triage())); true }
        "sim-timing" => { println!("{}", format_timing_report(&simulate_timing_defense())); true }
        "mtd" => { println!("{}", format_mtd_report(&generate_mtd_epoch_schedule(10))); true }
        "check-policy" => { println!("{}", format_policy_report(&check_network_policies(conflict))); true }
        other => { eprintln!("Unknown command: {other}"); false }
    };
    if pause { println!("\nPress Enter to exit..."); let mut b = [0u8; 1]; let _ = io::stdin().read(&mut b); }
    if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
