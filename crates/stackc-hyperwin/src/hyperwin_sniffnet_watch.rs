//! Shared durable Sniffnet network-issue & suspicious-connection watchlist,
//! `SWAR21` network health scoring, and `HyperSAT` firewall-block safety guard.
//!
//! Pure `std` + `stackc` + sibling crate helpers (zero external crates, zero `.unwrap()`).

use std::fmt::Write as _;
use std::fs;
use std::net::IpAddr;
use std::path::{Path, PathBuf};

use stackc::deep_io::{backup_sibling_path, read_text_lossy, write_durable_with_backup};
use stackc::deep_neuro_math::swar21_pack_objectives;

use crate::hyperwin_core::is_protected_os_process;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetworkIssueItem {
    pub severity: String,
    pub kind: String,
    pub detail: String,
    pub first_seen_s: u64,
    pub last_seen_s: u64,
    pub hits: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SuspiciousConnEntry {
    pub address: String,
    pub port: u16,
    pub protocol: String,
    pub process: String,
    pub exe_path: String,
    pub problem: String,
    pub risk_score: f64,
    pub hits: u32,
    pub first_seen_s: u64,
    pub last_seen_s: u64,
    pub fingerprint_hash: u64,
}

#[derive(Clone, Debug)]
pub struct SniffnetWatchSnapshot {
    pub updated_s: u64,
    pub net_health_score: u32,
    pub best_dns_label: String,
    pub best_dns_ip: String,
    pub best_dns_rtt_ms: f64,
    pub issues: Vec<NetworkIssueItem>,
    pub suspicious: Vec<SuspiciousConnEntry>,
}

impl Default for SniffnetWatchSnapshot {
    fn default() -> Self {
        Self {
            updated_s: 0,
            net_health_score: 100,
            best_dns_label: String::new(),
            best_dns_ip: String::new(),
            best_dns_rtt_ms: 0.0,
            issues: Vec::new(),
            suspicious: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockSafetyVerdict {
    pub allowed: bool,
    pub reason: String,
}

/// Returns `%LOCALAPPDATA%\HyperWinGovernor\sniffnet_watchlist.txt`.
pub fn sniffnet_watchlist_path() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join("HyperWinGovernor").join("sniffnet_watchlist.txt")
}

fn clean_watch_field(s: &str) -> String {
    s.replace(['|', '\r', '\n'], " ").trim().to_string()
}

pub fn serialize_sniffnet_watch(snap: &SniffnetWatchSnapshot) -> String {
    let mut out = String::with_capacity(512 + snap.issues.len() * 80 + snap.suspicious.len() * 140);
    let _ = writeln!(
        out,
        "META|{}|{}|{}|{}|{:.2}",
        snap.updated_s,
        snap.net_health_score.min(100),
        clean_watch_field(&snap.best_dns_label),
        clean_watch_field(&snap.best_dns_ip),
        snap.best_dns_rtt_ms.max(0.0)
    );
    for it in snap.issues.iter().take(12) {
        let _ = writeln!(
            out,
            "ISSUE|{}|{}|{}|{}|{}|{}",
            clean_watch_field(&it.severity),
            clean_watch_field(&it.kind),
            clean_watch_field(&it.detail),
            it.first_seen_s,
            it.last_seen_s,
            it.hits
        );
    }
    for e in snap.suspicious.iter().take(20) {
        let _ = writeln!(
            out,
            "SUSPECT|{}|{}|{}|{}|{}|{}|{:.4}|{}|{}|{}|{:016x}",
            clean_watch_field(&e.address),
            e.port,
            clean_watch_field(&e.protocol),
            clean_watch_field(&e.process),
            clean_watch_field(&e.exe_path),
            clean_watch_field(&e.problem),
            e.risk_score.clamp(0.0, 1.0),
            e.hits,
            e.first_seen_s,
            e.last_seen_s,
            e.fingerprint_hash
        );
    }
    out
}

pub fn parse_sniffnet_watch(raw: &str) -> Option<SniffnetWatchSnapshot> {
    let mut snap = SniffnetWatchSnapshot::default();
    let mut saw_meta = false;
    for line in raw.lines() {
        let parts: Vec<&str> = line.split('|').collect();
        match parts.first().copied() {
            Some("META") if parts.len() >= 6 => {
                snap.updated_s = parts[1].parse::<u64>().unwrap_or(0);
                snap.net_health_score = parts[2].parse::<u32>().unwrap_or(100).min(100);
                snap.best_dns_label = parts[3].to_string();
                snap.best_dns_ip = parts[4].to_string();
                snap.best_dns_rtt_ms = parts[5].parse::<f64>().unwrap_or(0.0).max(0.0);
                saw_meta = true;
            }
            Some("ISSUE") if parts.len() >= 7 => {
                snap.issues.push(NetworkIssueItem {
                    severity: parts[1].to_string(),
                    kind: parts[2].to_string(),
                    detail: parts[3].to_string(),
                    first_seen_s: parts[4].parse::<u64>().unwrap_or(0),
                    last_seen_s: parts[5].parse::<u64>().unwrap_or(0),
                    hits: parts[6].parse::<u32>().unwrap_or(1),
                });
            }
            Some("SUSPECT") if parts.len() >= 12 => {
                snap.suspicious.push(SuspiciousConnEntry {
                    address: parts[1].to_string(),
                    port: parts[2].parse::<u16>().unwrap_or(0),
                    protocol: parts[3].to_string(),
                    process: parts[4].to_string(),
                    exe_path: parts[5].to_string(),
                    problem: parts[6].to_string(),
                    risk_score: parts[7].parse::<f64>().unwrap_or(0.0).clamp(0.0, 1.0),
                    hits: parts[8].parse::<u32>().unwrap_or(1),
                    first_seen_s: parts[9].parse::<u64>().unwrap_or(0),
                    last_seen_s: parts[10].parse::<u64>().unwrap_or(0),
                    fingerprint_hash: u64::from_str_radix(parts[11], 16).unwrap_or(0),
                });
            }
            _ => {}
        }
    }
    if saw_meta { Some(snap) } else { None }
}

pub fn save_sniffnet_watch_to(path: &Path, snap: &SniffnetWatchSnapshot) -> Result<(), String> {
    let txt = serialize_sniffnet_watch(snap);
    write_durable_with_backup(path, txt.as_bytes())
}

pub fn save_sniffnet_watch(snap: &SniffnetWatchSnapshot) -> Result<(), String> {
    save_sniffnet_watch_to(&sniffnet_watchlist_path(), snap)
}

pub fn load_sniffnet_watch_from(path: &Path) -> SniffnetWatchSnapshot {
    if let Some(txt) = read_text_lossy(path) {
        if let Some(s) = parse_sniffnet_watch(&txt) {
            return s;
        }
    }
    let bak = backup_sibling_path(path);
    if let Some(txt) = read_text_lossy(&bak) {
        if let Some(s) = parse_sniffnet_watch(&txt) {
            return s;
        }
    }
    SniffnetWatchSnapshot::default()
}

pub fn load_sniffnet_watch() -> SniffnetWatchSnapshot {
    let p = sniffnet_watchlist_path();
    if fs::metadata(&p).is_err() && fs::metadata(backup_sibling_path(&p)).is_err() {
        return SniffnetWatchSnapshot::default();
    }
    load_sniffnet_watch_from(&p)
}

/// Computes a `0..=100` network health score and its packed `SWAR21` 3-objective word
/// from latency (`rtt_ms`), jitter (`jitter_ms`), packet drop fraction (`drop_rate`),
/// and active suspicious threat count.
pub fn compute_network_health_swar21(
    rtt_ms: f64,
    jitter_ms: f64,
    drop_rate: f64,
    threat_count: usize,
) -> (u32, u64) {
    let lat_obj = (1.0 - (rtt_ms.max(0.0) / 180.0)).clamp(0.0, 1.0);
    let jit_drop_obj =
        (1.0 - (jitter_ms.max(0.0) / 45.0) * 0.55 - drop_rate.clamp(0.0, 1.0) * 0.45)
            .clamp(0.0, 1.0);
    let threat_obj = (1.0 - (threat_count as f64) * 0.16).clamp(0.0, 1.0);
    let packed = swar21_pack_objectives(lat_obj, jit_drop_obj, threat_obj);
    let weighted = (0.28 * lat_obj + 0.30 * jit_drop_obj + 0.42 * threat_obj).clamp(0.0, 1.0);
    ((weighted * 100.0).round() as u32, packed)
}

/// `HyperSAT` safety gate preventing accidental outbound firewall blocks of OS processes,
/// loopback, unspecified, link-local, or the active default gateway.
pub fn verify_block_action_safe(
    exe_path: &str,
    remote_addr: &str,
    gateway_ip: &str,
) -> BlockSafetyVerdict {
    let trimmed_exe = exe_path.trim();
    let exe_name = Path::new(trimmed_exe)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(trimmed_exe);
    let exe_present = !trimmed_exe.is_empty();
    let not_os_proc = !is_protected_os_process(exe_name);

    let parsed_ip = remote_addr.trim().parse::<IpAddr>().ok();
    let not_local_or_special = match parsed_ip {
        Some(IpAddr::V4(v4)) => !v4.is_loopback() && !v4.is_unspecified() && !v4.is_link_local(),
        Some(IpAddr::V6(v6)) => {
            !v6.is_loopback() && !v6.is_unspecified() && !v6.is_unicast_link_local()
        }
        None => true,
    };
    let not_gateway = gateway_ip.trim().is_empty() || remote_addr.trim() != gateway_ip.trim();

    let mut failed = Vec::new();
    if !exe_present {
        failed.push("empty exe path".to_string());
    }
    if !not_os_proc {
        failed.push(format!("protected OS process ({exe_name})"));
    }
    if !not_local_or_special {
        failed.push(format!("special IP ({remote_addr})"));
    }
    if !not_gateway {
        failed.push(format!("active gateway ({gateway_ip})"));
    }
    // Encode the 4 safety invariants as DIMACS unit clauses verified by HyperSAT CDCL.
    let checks = [exe_present, not_os_proc, not_local_or_special, not_gateway];
    let mut cnf = String::from("p cnf 4 8\n");
    for (idx, passed) in checks.iter().enumerate() {
        let var = idx + 1;
        let _ = writeln!(cnf, "{var} 0");
        if *passed {
            let _ = writeln!(cnf, "{var} 0");
        } else {
            let _ = writeln!(cnf, "-{var} 0");
        }
    }
    let sat_res = stackc::hypersat::solve_text(&cnf, "cdcl", false);
    if sat_res.verdict == "SAT" && sat_res.ok {
        BlockSafetyVerdict {
            allowed: true,
            reason: "HyperSAT SAT: safe to block outbound".to_string(),
        }
    } else {
        BlockSafetyVerdict {
            allowed: false,
            reason: format!("HyperSAT BLOCKED: {}", failed.join(", ")),
        }
    }
}

/// Formats compact header + up to `max_rows` alert rows for HyperWin Governor's Security Shield card.
pub fn format_sniffnet_watch_summary_rows(
    snap: &SniffnetWatchSnapshot,
    max_rows: usize,
) -> (String, Vec<(String, bool)>) {
    let hdr = format!(
        "NET HEALTH: {}/100 | ISSUES: {} | WATCHLIST: {}",
        snap.net_health_score,
        snap.issues.len(),
        snap.suspicious.len()
    );
    let mut rows = Vec::with_capacity(max_rows);
    for e in snap.suspicious.iter().take(max_rows) {
        let line = format!(
            "{}:{} | {} | {} [{:.2}]",
            e.address, e.port, e.process, e.problem, e.risk_score
        );
        rows.push((line, true));
    }
    if rows.len() < max_rows {
        for it in snap.issues.iter().take(max_rows - rows.len()) {
            let line = format!("NET [{}] {}: {}", it.severity, it.kind, it.detail);
            rows.push((line, it.severity == "HIGH"));
        }
    }
    (hdr, rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniffnet_watch_durable_roundtrip_and_bak_fallback() {
        let tmp = std::env::temp_dir().join(format!(
            "hyperwin_sniffnet_watch_test_{}.txt",
            std::process::id()
        ));
        let bak = backup_sibling_path(&tmp);
        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(&bak);

        let snap = SniffnetWatchSnapshot {
            updated_s: 1_700_000_042,
            net_health_score: 74,
            best_dns_label: "Cloudflare".to_string(),
            best_dns_ip: "1.1.1.1".to_string(),
            best_dns_rtt_ms: 8.5,
            issues: vec![NetworkIssueItem {
                severity: "WARN".to_string(),
                kind: "Bufferbloat".to_string(),
                detail: "rtt=62ms jitter=21ms".to_string(),
                first_seen_s: 100,
                last_seen_s: 120,
                hits: 3,
            }],
            suspicious: vec![SuspiciousConnEntry {
                address: "198.51.100.7".to_string(),
                port: 4444,
                protocol: "TCP".to_string(),
                process: "weird.exe".to_string(),
                exe_path: r"C:\Temp\weird.exe".to_string(),
                problem: "C2 Periodic Beacon".to_string(),
                risk_score: 0.87,
                hits: 5,
                first_seen_s: 90,
                last_seen_s: 120,
                fingerprint_hash: 0x0123_4567_89AB_CDEF,
            }],
        };

        save_sniffnet_watch_to(&tmp, &snap).expect("save initial");
        // Save a second time so `.bak` is created.
        save_sniffnet_watch_to(&tmp, &snap).expect("save backup");
        let loaded = load_sniffnet_watch_from(&tmp);
        assert_eq!(loaded.net_health_score, 74);
        assert_eq!(loaded.issues.len(), 1);
        assert_eq!(loaded.suspicious.len(), 1);
        assert_eq!(loaded.suspicious[0].fingerprint_hash, 0x0123_4567_89AB_CDEF);

        // Corrupt primary and ensure `.bak` recovers cleanly.
        fs::write(&tmp, b"CORRUPT_DATA").expect("corrupt");
        let recov = load_sniffnet_watch_from(&tmp);
        assert_eq!(recov.suspicious.len(), 1);
        assert_eq!(recov.best_dns_ip, "1.1.1.1");

        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(&bak);
    }

    #[test]
    fn hypersat_block_guard_protects_os_loopback_and_gateway() {
        assert!(!verify_block_action_safe(r"C:\Windows\System32\svchost.exe", "198.51.100.5", "192.168.4.1").allowed);
        assert!(!verify_block_action_safe(r"C:\Temp\bad.exe", "127.0.0.1", "192.168.4.1").allowed);
        assert!(!verify_block_action_safe(r"C:\Temp\bad.exe", "192.168.4.1", "192.168.4.1").allowed);
        assert!(!verify_block_action_safe("", "198.51.100.5", "192.168.4.1").allowed);
        assert!(verify_block_action_safe(r"C:\Users\me\Downloads\bad.exe", "198.51.100.5", "192.168.4.1").allowed);
    }

    #[test]
    fn swar21_network_health_score_is_monotonic() {
        let (good, _) = compute_network_health_swar21(2.0, 0.5, 0.0, 0);
        let (mid, _) = compute_network_health_swar21(45.0, 15.0, 0.05, 1);
        let (bad, _) = compute_network_health_swar21(160.0, 40.0, 0.4, 5);
        assert!(good >= 95, "good={good}");
        assert!(good > mid && mid > bad, "good={good} mid={mid} bad={bad}");
    }
}
