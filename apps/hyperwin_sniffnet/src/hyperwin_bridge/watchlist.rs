//! Continuous suspicious-connection detector & bounded persistent short list.
//! Combines `RlsLinUcb<8>`, `S^3` Glome geodesic drift, C2 periodic beacon cadence,
//! port-sweep detection, asymmetric exfiltration burst, DGA domain entropy,
//! `hyperwin_security` masquerade/LOLBin checks, and `HWS1` sealed incident export.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::net::IpAddr;
use std::path::{Path, PathBuf};

use stackc::deep_io::{now_secs, splitmix64};
use stackc::deep_neuro_math::{hf_glome_geodesic_sim, hf_glome_s3_lift_4x};
use stackc_hyperwin::hyperwin_itsec::{generate_its_random_bytes, secure_zeroize};
use stackc_hyperwin::hyperwin_security::{
    compute_byte_entropy, detect_masquerade_or_dropper, is_lolbin_process_name,
};
use stackc_hyperwin::hyperwin_sniffnet_watch::{SniffnetWatchSnapshot, SuspiciousConnEntry};

use crate::hyperwin_bridge::anomaly::{HyperWinFlowSentinel, extract_flow_feat8};
use crate::hyperwin_bridge::sealed_archive::{SealReport, seal_capture_bytes};

const MAX_TRACKED_IPS: usize = 512;
const MAX_WATCHLIST_ENTRIES: usize = 20;
const MAX_TIMESTAMPS: usize = 8;
const MAX_PORTS_PER_IP: usize = 32;

#[derive(Clone, Debug)]
pub struct LiveFlowSample {
    pub remote_ip: IpAddr,
    pub remote_port: u16,
    pub protocol: String,
    pub process_name: String,
    pub exe_path: String,
    pub rdns: String,
    pub out_bytes: u128,
    pub in_bytes: u128,
    pub packets: u128,
    pub outgoing: bool,
    pub is_unknown_service: bool,
    pub is_blacklisted: bool,
    pub is_bogon: bool,
    pub is_local: bool,
    pub timestamp_s: u64,
}

struct IpTrackState {
    timestamps: VecDeque<u64>,
    ports: Vec<(u16, u64)>,
    out_bytes: u128,
    in_bytes: u128,
    last_seen_s: u64,
}

impl IpTrackState {
    fn new(ts: u64) -> Self {
        Self {
            timestamps: VecDeque::with_capacity(MAX_TIMESTAMPS),
            ports: Vec::new(),
            out_bytes: 0,
            in_bytes: 0,
            last_seen_s: ts,
        }
    }

    fn record(&mut self, port: u16, out_b: u128, in_b: u128, ts: u64) {
        if self.timestamps.back().copied() != Some(ts) {
            if self.timestamps.len() >= MAX_TIMESTAMPS {
                self.timestamps.pop_front();
            }
            self.timestamps.push_back(ts);
        }
        // Keep ports active within the last 60s.
        self.ports.retain(|&(_, seen)| ts.saturating_sub(seen) <= 60);
        if port > 0 {
            if let Some(p) = self.ports.iter_mut().find(|(p, _)| *p == port) {
                p.1 = ts;
            } else if self.ports.len() < MAX_PORTS_PER_IP {
                self.ports.push((port, ts));
            }
        }
        self.out_bytes = self.out_bytes.max(out_b);
        self.in_bytes = self.in_bytes.max(in_b);
        self.last_seen_s = ts;
    }

    #[allow(clippy::cast_precision_loss)]
    fn is_periodic_beacon(&self, avg_bytes_per_pkt: f64) -> bool {
        if self.timestamps.len() < 4 || avg_bytes_per_pkt > 1200.0 {
            return false;
        }
        let mut diffs = [0.0f64; MAX_TIMESTAMPS];
        let mut n = 0usize;
        for w in self.timestamps.iter().collect::<Vec<_>>().windows(2) {
            let dt = w[1].saturating_sub(*w[0]) as f64;
            if dt > 0.0 {
                diffs[n] = dt;
                n += 1;
            }
        }
        if n < 3 {
            return false;
        }
        let mean: f64 = diffs[..n].iter().sum::<f64>() / (n as f64);
        if mean < 2.0 {
            return false;
        }
        let var: f64 = diffs[..n]
            .iter()
            .map(|d| {
                let e = d - mean;
                e * e
            })
            .sum::<f64>()
            / (n as f64);
        let cv = var.sqrt() / mean;
        cv <= 0.15
    }
}

pub struct SuspiciousWatchlist {
    tracked: HashMap<IpAddr, IpTrackState>,
    entries: Vec<SuspiciousConnEntry>,
    dismissed: HashSet<(String, u16)>,
    baseline_s3: [f32; 4],
}

impl Default for SuspiciousWatchlist {
    fn default() -> Self {
        Self::new()
    }
}

fn lift_flow_s3(x8: &[f64; 8]) -> [f32; 4] {
    let pt = [x8[0] as f32, x8[3] as f32, (x8[4] + x8[5] + x8[7]) as f32];
    let lifted = hf_glome_s3_lift_4x(&[pt, pt, pt, pt], 1.15);
    lifted[0]
}

fn is_dga_domain(rdns: &str) -> Option<f64> {
    let first = rdns.split('.').next()?.trim();
    if first.len() < 14 || first.parse::<IpAddr>().is_ok() {
        return None;
    }
    let h = compute_byte_entropy(first.as_bytes());
    if h >= 3.85 { Some(h) } else { None }
}

impl SuspiciousWatchlist {
    #[must_use]
    pub fn new() -> Self {
        let base_x = extract_flow_feat8(4096, 8, true, 443, false, false, false, 2.5);
        Self {
            tracked: HashMap::new(),
            entries: Vec::new(),
            dismissed: HashSet::new(),
            baseline_s3: lift_flow_s3(&base_x),
        }
    }

    pub fn inspect_flow(
        &mut self,
        sentinel: &mut HyperWinFlowSentinel,
        flow: &LiveFlowSample,
    ) -> Option<SuspiciousConnEntry> {
        let ts = if flow.timestamp_s == 0 {
            now_secs()
        } else {
            flow.timestamp_s
        };
        if self.tracked.len() >= MAX_TRACKED_IPS && !self.tracked.contains_key(&flow.remote_ip) {
            if let Some(oldest_ip) = self
                .tracked
                .iter()
                .min_by_key(|(_, st)| st.last_seen_s)
                .map(|(ip, _)| *ip)
            {
                self.tracked.remove(&oldest_ip);
            }
        }
        let st = self
            .tracked
            .entry(flow.remote_ip)
            .or_insert_with(|| IpTrackState::new(ts));
        st.record(flow.remote_port, flow.out_bytes, flow.in_bytes, ts);
        let distinct_ports = st.ports.len();
        let tot_out = st.out_bytes;
        let tot_in = st.in_bytes;
        #[allow(clippy::cast_precision_loss)]
        let avg_bpp = (flow.out_bytes.saturating_add(flow.in_bytes) as f64)
            / (flow.packets.max(1) as f64);
        let is_beacon = !flow.is_local && st.is_periodic_beacon(avg_bpp);

        let name_ent = compute_byte_entropy(flow.process_name.as_bytes());
        let x8 = extract_flow_feat8(
            flow.out_bytes.saturating_add(flow.in_bytes),
            flow.packets.max(1),
            flow.outgoing,
            flow.remote_port,
            flow.is_unknown_service,
            flow.is_blacklisted,
            flow.is_bogon,
            name_ent,
        );
        let cur_s3 = lift_flow_s3(&x8);
        let glome_sim = hf_glome_geodesic_sim(self.baseline_s3, cur_s3);

        let masq = if flow.process_name.is_empty() && flow.exe_path.is_empty() {
            None
        } else {
            detect_masquerade_or_dropper(&flow.process_name, &flow.exe_path)
        };
        let lolbin = !flow.process_name.is_empty() && is_lolbin_process_name(&flow.process_name);
        let dga_ent = is_dga_domain(&flow.rdns);
        let port_sweep = distinct_ports >= 8;
        let exfil_burst = tot_out >= 262_144
            && tot_out > tot_in.saturating_mul(8)
            && (flow.is_unknown_service || flow.remote_port >= 1024);
        let ext_bogon = flow.is_bogon && !flow.is_local;

        let addr_str = flow.remote_ip.to_string();
        let key = (addr_str.clone(), flow.remote_port);
        if self.dismissed.contains(&key) {
            return None;
        }

        let preliminary_alert = flow.is_blacklisted
            || masq.is_some()
            || lolbin
            || is_beacon
            || port_sweep
            || exfil_burst
            || dga_ent.is_some()
            || ext_bogon;
        let risk = sentinel.score_and_adapt(&x8, flow.is_blacklisted, preliminary_alert, &addr_str);

        let problem_opt: Option<(String, f64)> = if flow.is_blacklisted {
            Some(("Blacklisted IP".to_string(), risk.max(0.96)))
        } else if let Some((kind, _)) = masq {
            Some((format!("Masquerade/Dropper ({kind})"), risk.max(0.92)))
        } else if port_sweep {
            Some((
                format!("Port/Service Sweep ({distinct_ports} ports/60s)"),
                risk.max(0.86),
            ))
        } else if exfil_burst {
            Some(("Exfil Burst (out >> in)".to_string(), risk.max(0.84)))
        } else if is_beacon {
            Some(("C2 Periodic Beacon".to_string(), risk.max(0.80)))
        } else if let Some(h) = dga_ent {
            Some((format!("DGA / High-Entropy Domain (H={h:.2})"), risk.max(0.76)))
        } else if lolbin {
            Some(("LOLBin Outbound".to_string(), risk.max(0.70)))
        } else if ext_bogon {
            Some(("External Bogon IP".to_string(), risk.max(0.68)))
        } else if glome_sim < 0.45 && risk >= 0.65 {
            Some((
                format!("S3 Glome Drift + Anomaly (sim={glome_sim:.2})"),
                risk,
            ))
        } else {
            // Smoothly update benign S^3 baseline.
            let mut norm2 = 0.0f32;
            for i in 0..4 {
                self.baseline_s3[i] = 0.98 * self.baseline_s3[i] + 0.02 * cur_s3[i];
                norm2 += self.baseline_s3[i] * self.baseline_s3[i];
            }
            if norm2 > 1e-6 {
                let inv = norm2.sqrt().recip();
                for v in &mut self.baseline_s3 {
                    *v *= inv;
                }
            }
            None
        };

        let (problem, final_risk) = problem_opt?;
        let fp = splitmix64(
            u64::from(flow.remote_port)
                ^ splitmix64(match flow.remote_ip {
                    IpAddr::V4(v4) => u64::from(u32::from(v4)),
                    IpAddr::V6(v6) => u128::from(v6) as u64,
                }),
        );
        let proc_label = if flow.process_name.is_empty() {
            "unknown".to_string()
        } else {
            flow.process_name.clone()
        };

        let entry = if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.address == addr_str && e.port == flow.remote_port)
        {
            existing.hits = existing.hits.saturating_add(1);
            existing.last_seen_s = ts;
            if final_risk >= existing.risk_score {
                existing.risk_score = final_risk;
                existing.problem = problem;
            }
            if existing.exe_path.is_empty() && !flow.exe_path.is_empty() {
                existing.exe_path = flow.exe_path.clone();
                existing.process = proc_label;
            }
            existing.clone()
        } else {
            let new_e = SuspiciousConnEntry {
                address: addr_str,
                port: flow.remote_port,
                protocol: flow.protocol.clone(),
                process: proc_label,
                exe_path: flow.exe_path.clone(),
                problem,
                risk_score: final_risk,
                hits: 1,
                first_seen_s: ts,
                last_seen_s: ts,
                fingerprint_hash: fp,
            };
            self.entries.push(new_e.clone());
            new_e
        };

        self.entries.sort_by(|a, b| {
            b.risk_score
                .total_cmp(&a.risk_score)
                .then_with(|| b.last_seen_s.cmp(&a.last_seen_s))
        });
        self.entries.truncate(MAX_WATCHLIST_ENTRIES);
        Some(entry)
    }

    pub fn dismiss(&mut self, addr: &str, port: u16) {
        self.dismissed.insert((addr.to_string(), port));
        self.entries.retain(|e| !(e.address == addr && e.port == port));
    }

    #[must_use]
    pub fn top_entries(&self) -> Vec<SuspiciousConnEntry> {
        self.entries.clone()
    }
}

/// Bundles network issues, suspicious-connection short list, Wi-Fi/DNS snapshot,
/// and optional `.pcap` tail (up to 2 MB) into an authenticated **`HWS1`** archive.
pub fn export_sealed_incident_bundle(
    snap: &SniffnetWatchSnapshot,
    wifi_summary: &str,
    optional_pcap: Option<&Path>,
) -> Result<SealReport, String> {
    let mut txt = String::with_capacity(2048);
    let _ = writeln!(txt, "HYPERWIN_SNIFFNET_INCIDENT_V1");
    let _ = writeln!(txt, "ts={}", now_secs());
    let _ = writeln!(txt, "net_health_score={}", snap.net_health_score);
    let _ = writeln!(txt, "wifi={wifi_summary}");
    let _ = writeln!(
        txt,
        "best_dns={} ({}) {:.1}ms",
        snap.best_dns_label, snap.best_dns_ip, snap.best_dns_rtt_ms
    );
    let _ = writeln!(txt, "\n[NETWORK_ISSUES count={}]", snap.issues.len());
    for it in &snap.issues {
        let _ = writeln!(
            txt,
            "[{}] {} | {} (hits={} last={})",
            it.severity, it.kind, it.detail, it.hits, it.last_seen_s
        );
    }
    let _ = writeln!(txt, "\n[SUSPICIOUS_SHORTLIST count={}]", snap.suspicious.len());
    for e in &snap.suspicious {
        let _ = writeln!(
            txt,
            "{}:{} ({}) | proc={} ({}) | problem={} | risk={:.2} | hits={} | fp={:016x}",
            e.address,
            e.port,
            e.protocol,
            e.process,
            e.exe_path,
            e.problem,
            e.risk_score,
            e.hits,
            e.fingerprint_hash
        );
    }

    let mut raw = txt.into_bytes();
    if let Some(pp) = optional_pcap
        && let Ok(bytes) = fs::read(pp)
    {
        let start = bytes.len().saturating_sub(2 * 1024 * 1024);
        let tail = &bytes[start..];
        raw.extend_from_slice(b"\n---PCAP_TAIL---\n");
        raw.extend_from_slice(&(tail.len() as u32).to_le_bytes());
        raw.extend_from_slice(tail);
    }

    let secret = generate_its_random_bytes(76)?;
    let sb = secret.as_slice();
    if sb.len() < 76 {
        return Err("TRNG returned insufficient bytes".to_string());
    }
    let mut key = [0u8; 32];
    let mut mac_r = [0u8; 16];
    let mut mac_s = [0u8; 16];
    let mut nonce = [0u8; 12];
    key.copy_from_slice(&sb[0..32]);
    mac_r.copy_from_slice(&sb[32..48]);
    mac_s.copy_from_slice(&sb[48..64]);
    nonce.copy_from_slice(&sb[64..76]);

    let sealed = seal_capture_bytes(&raw, &key, &mac_r, &mac_s, &nonce);

    let base_dir = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("HyperWinGovernor");
    fs::create_dir_all(&base_dir).map_err(|e| format!("mkdir failed: {e}"))?;
    let ts = now_secs();
    let out_path = base_dir.join(format!("incident_{ts}.hws"));
    let key_path = base_dir.join(format!("incident_{ts}.hws.key"));
    let mut key_bundle = [0u8; 64];
    key_bundle[0..32].copy_from_slice(&key);
    key_bundle[32..48].copy_from_slice(&mac_r);
    key_bundle[48..64].copy_from_slice(&mac_s);

    fs::write(&out_path, &sealed).map_err(|e| format!("write incident .hws failed: {e}"))?;
    fs::write(&key_path, key_bundle).map_err(|e| format!("write incident .key failed: {e}"))?;

    secure_zeroize(&mut key_bundle);
    secure_zeroize(&mut key);
    secure_zeroize(&mut mac_r);
    secure_zeroize(&mut mac_s);
    secure_zeroize(&mut nonce);

    #[allow(clippy::cast_precision_loss)]
    let ratio = raw.len() as f64 / sealed.len().max(1) as f64;
    Ok(SealReport {
        raw_bytes: raw.len(),
        comp_bytes: sealed.len().saturating_sub(40),
        sealed_bytes: sealed.len(),
        ratio,
        out_path,
        key_path,
    })
}
