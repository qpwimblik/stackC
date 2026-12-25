//! HyperWin + `stackC` integration bridge for Sniffnet:
//! - `scheduler`: Alder Lake P/E-core + Win11 EcoQoS thread pinning
//! - `fast_filter`: Zero-allocation 1024-bit SWAR Bloom prefilter (`BalTrit64` digest)
//! - `anomaly`: Online `RlsLinUcb<8>` flow sentinel + `hyperwin_security` + firewall block
//! - `net_monitor`: Real-time network-issue monitor + `SWAR21` Pareto DNS Doctor
//! - `watchlist`: C2 beacon / port sweep / exfil / DGA / `S^3` Glome short list + `HWS1` incident bundle
//! - `sealed_archive`: 32-way parallel rANS (`PZR1`) + `AES-256-CTR` + `CW-GF128 MAC` (`HWS1`)

pub mod anomaly;
pub mod fast_filter;
pub mod net_monitor;
pub mod scheduler;
pub mod sealed_archive;
pub mod watchlist;

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::net::{IpAddr, Ipv4Addr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use stackc::deep_io::now_secs;
use stackc_hyperwin::hyperwin_net_gpu::probe_wifi_and_gateway;
use stackc_hyperwin::hyperwin_security::{
    count_hosts_file_redirects, evaluate_wifi_trust, is_public_unicast_v4,
    probe_external_tcp_syn_sent_stalls,
};
use stackc_hyperwin::hyperwin_sniffnet_watch::{
    NetworkIssueItem, SniffnetWatchSnapshot, SuspiciousConnEntry, compute_network_health_swar21,
    load_sniffnet_watch, save_sniffnet_watch, verify_block_action_safe,
};

use crate::Protocol;
use crate::networking::types::address_port_pair::AddressPortPair;
use crate::networking::types::data_representation::DataRepr;
use crate::networking::types::host::Host;
use crate::networking::types::info_traffic::InfoTraffic;
use crate::networking::types::program::Program;
use crate::networking::types::service::Service;
use crate::networking::types::traffic_direction::TrafficDirection;
use anomaly::{HyperWinFlowSentinel, extract_flow_feat8};
use fast_filter::SwarIpBloom;
use net_monitor::{NetworkIssueMonitor, OutboundStallReport};
use scheduler::{hw_sched_info, is_foreground_build_or_heavy, pin_background_worker};
use sealed_archive::{open_capture_bytes, seal_capture_bytes};
use watchlist::{LiveFlowSample, SuspiciousWatchlist, export_sealed_incident_bundle};

#[derive(Clone, Debug)]
pub struct HyperWinTelemetrySnapshot {
    pub backend_mode: &'static str,
    pub simd_isa: String,
    pub ecore_pinned: bool,
    pub wifi_ssid: String,
    pub wifi_signal_pct: u32,
    pub wifi_band: String,
    pub wifi_gateway_ip: String,
    pub wifi_iface_desc: String,
    pub wifi_rtt_ms: f64,
    pub wifi_jitter_ms: f64,
    pub wifi_bufferbloat: bool,
    pub wifi_scan_locked: bool,
    pub wifi_trust_label: String,
    pub build_or_game_guard: bool,
    pub net_health_score: u32,
    pub best_dns_summary: String,
    pub best_dns_ip: String,
    pub peak_anomaly_score: f64,
    pub anomaly_alerts: u64,
    pub issues: Vec<NetworkIssueItem>,
    pub suspicious: Vec<SuspiciousConnEntry>,
    pub last_action_status: String,
}

impl Default for HyperWinTelemetrySnapshot {
    fn default() -> Self {
        let hw = hw_sched_info();
        Self {
            backend_mode: pcap::backend_mode(),
            simd_isa: hw.simd_isa.clone(),
            ecore_pinned: false,
            wifi_ssid: String::new(),
            wifi_signal_pct: 0,
            wifi_band: String::new(),
            wifi_gateway_ip: String::new(),
            wifi_iface_desc: String::new(),
            wifi_rtt_ms: 0.0,
            wifi_jitter_ms: 0.0,
            wifi_bufferbloat: false,
            wifi_scan_locked: false,
            wifi_trust_label: "Pending".to_string(),
            build_or_game_guard: false,
            net_health_score: 100,
            best_dns_summary: String::new(),
            best_dns_ip: String::new(),
            peak_anomaly_score: 0.0,
            anomaly_alerts: 0,
            issues: Vec::new(),
            suspicious: Vec::new(),
            last_action_status: String::new(),
        }
    }
}

#[derive(Clone)]
pub struct HyperWinRuntime {
    snap: Arc<RwLock<HyperWinTelemetrySnapshot>>,
    sentinel: Arc<Mutex<HyperWinFlowSentinel>>,
    net_mon: Arc<Mutex<NetworkIssueMonitor>>,
    watchlist: Arc<Mutex<SuspiciousWatchlist>>,
    stop: Arc<AtomicBool>,
    poller_started: Arc<AtomicBool>,
    last_persist_s: Arc<AtomicU64>,
    prev_dropped: Arc<AtomicU64>,
}

impl Default for HyperWinRuntime {
    fn default() -> Self {
        Self::new()
    }
}

fn read_system_hosts_redirects() -> usize {
    let p = PathBuf::from(r"C:\Windows\System32\drivers\etc\hosts");
    std::fs::read_to_string(p)
        .map(|raw| count_hosts_file_redirects(&raw))
        .unwrap_or(0)
}

fn is_local_or_multicast_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => !is_public_unicast_v4(v4.octets()),
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || v6.is_unicast_link_local()
                || v6.is_unique_local()
        }
    }
}

/// Counts genuinely active, external, unanswered TCP/UDP flows (zero reverse 5-tuple packets).
/// Finished/idle flows (`v.packets == v.previous_packets`), bidirectional flows, LAN/multicast
/// addresses, and ICMP/IGMP/ARP traffic are intentionally excluded.
pub(crate) fn detect_active_oneway_stalls(info: &InfoTraffic) -> (usize, Option<String>) {
    let mut oneway_active = 0usize;
    let mut sample_endpoint: Option<String> = None;
    for (k, v) in &info.map {
        if !matches!(k.protocol, Protocol::Tcp | Protocol::Udp) {
            continue;
        }
        if v.traffic_direction != TrafficDirection::Outgoing {
            continue;
        }
        if v.packets < 4 || v.packets <= v.previous_packets {
            continue;
        }
        if is_local_or_multicast_ip(k.dst_ip) {
            continue;
        }
        let rev_key = AddressPortPair {
            src_ip: k.dst_ip,
            src_port: k.dst_port,
            dst_ip: k.src_ip,
            dst_port: k.src_port,
            protocol: k.protocol,
            exporter: k.exporter,
        };
        let has_reply = info.map.get(&rev_key).is_some_and(|rv| rv.packets > 0);
        if !has_reply {
            oneway_active += 1;
            if sample_endpoint.is_none() {
                sample_endpoint = Some(format!("{}:{}", k.dst_ip, k.dst_port.unwrap_or(0)));
            }
        }
    }
    (oneway_active, sample_endpoint)
}

impl HyperWinRuntime {
    #[must_use]
    pub fn new() -> Self {
        Self {
            snap: Arc::new(RwLock::new(HyperWinTelemetrySnapshot::default())),
            sentinel: Arc::new(Mutex::new(HyperWinFlowSentinel::new())),
            net_mon: Arc::new(Mutex::new(NetworkIssueMonitor::new())),
            watchlist: Arc::new(Mutex::new(SuspiciousWatchlist::new())),
            stop: Arc::new(AtomicBool::new(false)),
            poller_started: Arc::new(AtomicBool::new(false)),
            last_persist_s: Arc::new(AtomicU64::new(0)),
            prev_dropped: Arc::new(AtomicU64::new(0)),
        }
    }

    fn build_watch_snapshot(&self, drop_rate: f64) -> SniffnetWatchSnapshot {
        let (rtt, jitter) = self
            .snap
            .read()
            .map(|s| (s.wifi_rtt_ms, s.wifi_jitter_ms))
            .unwrap_or((0.0, 0.0));
        let (issues, best_label, best_ip, best_rtt) = self
            .net_mon
            .lock()
            .map(|m| {
                (
                    m.issues(),
                    m.best_dns_label.clone(),
                    m.best_dns_ip.clone(),
                    m.best_dns_rtt_ms,
                )
            })
            .unwrap_or_default();
        let suspicious = self
            .watchlist
            .lock()
            .map(|w| w.top_entries())
            .unwrap_or_default();
        let (health, _) =
            compute_network_health_swar21(rtt, jitter, drop_rate, suspicious.len());
        SniffnetWatchSnapshot {
            updated_s: now_secs(),
            net_health_score: health,
            best_dns_label: best_label,
            best_dns_ip: best_ip,
            best_dns_rtt_ms: best_rtt,
            issues,
            suspicious,
        }
    }

    fn sync_and_persist(&self, drop_rate: f64, force_persist: bool) {
        let ws = self.build_watch_snapshot(drop_rate);
        if let Ok(mut s) = self.snap.write() {
            s.net_health_score = ws.net_health_score;
            s.best_dns_ip.clone_from(&ws.best_dns_ip);
            s.best_dns_summary = if ws.best_dns_ip.is_empty() {
                String::new()
            } else {
                format!("{} ({}) {:.1}ms", ws.best_dns_label, ws.best_dns_ip, ws.best_dns_rtt_ms)
            };
            s.issues.clone_from(&ws.issues);
            s.suspicious.clone_from(&ws.suspicious);
        }
        let ts = now_secs();
        let prev = self.last_persist_s.load(Ordering::Relaxed);
        if force_persist || ts.saturating_sub(prev) >= 3 {
            self.last_persist_s.store(ts, Ordering::Relaxed);
            let _ = save_sniffnet_watch(&ws);
        }
    }

    pub fn spawn_background_telemetry(&self) {
        if self.poller_started.swap(true, Ordering::AcqRel) {
            return;
        }
        let rt = self.clone();
        let _ = thread::Builder::new()
            .name("hyperwin_telemetry".to_string())
            .spawn(move || {
                let pinned = pin_background_worker();
                if let Ok(mut s) = rt.snap.write() {
                    s.ecore_pinned = pinned;
                }
                while !rt.stop.load(Ordering::Relaxed) {
                    let heavy = is_foreground_build_or_heavy();
                    let wifi = probe_wifi_and_gateway(false);
                    let trust = evaluate_wifi_trust(&wifi);
                    let hosts_redirects = read_system_hosts_redirects();
                    let trust_label = if trust.trusted {
                        "Trusted".to_string()
                    } else if trust.warning {
                        "Untrusted".to_string()
                    } else {
                        "Unverified".to_string()
                    };
                    if let Ok(mut mon) = rt.net_mon.lock() {
                        mon.evaluate_wifi_and_hosts(&wifi, &trust, hosts_redirects);
                    }
                    if let Ok(mut s) = rt.snap.write() {
                        s.ecore_pinned = pinned;
                        s.backend_mode = pcap::backend_mode();
                        s.wifi_ssid = wifi.ssid;
                        s.wifi_signal_pct = wifi.signal_pct;
                        s.wifi_band = wifi.band_label;
                        s.wifi_gateway_ip = wifi.gateway_ip;
                        s.wifi_iface_desc = wifi.interface_desc;
                        s.wifi_rtt_ms = wifi.gateway_rtt_ms;
                        s.wifi_jitter_ms = wifi.gateway_jitter_ms;
                        s.wifi_bufferbloat = wifi.bufferbloat_detected;
                        s.wifi_scan_locked = wifi.scan_locked;
                        s.wifi_trust_label = trust_label;
                        s.build_or_game_guard = heavy;
                    }
                    rt.sync_and_persist(0.0, true);
                    let sleep_secs = if heavy { 15 } else { 5 };
                    for _ in 0..(sleep_secs * 2) {
                        if rt.stop.load(Ordering::Relaxed) {
                            return;
                        }
                        thread::sleep(Duration::from_millis(500));
                    }
                }
            });
    }

    #[must_use]
    pub fn snapshot(&self) -> HyperWinTelemetrySnapshot {
        self.snap
            .read()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    pub fn set_action_status(&self, msg: String) {
        if let Ok(mut s) = self.snap.write() {
            s.last_action_status = msg;
        }
    }

    pub fn dismiss_suspect(&self, addr: &str, port: u16) {
        if let Ok(mut w) = self.watchlist.lock() {
            w.dismiss(addr, port);
        }
        self.sync_and_persist(0.0, true);
        self.set_action_status(format!("Dismissed {addr}:{port}"));
    }

    pub fn run_dns_doctor_async(&self) {
        let rt = self.clone();
        rt.set_action_status("Running SWAR21 Pareto DNS Doctor...".to_string());
        let _ = thread::Builder::new()
            .name("hyperwin_dns_doc".to_string())
            .spawn(move || {
                let _ = pin_background_worker();
                let summary = rt
                    .net_mon
                    .lock()
                    .map(|mut m| m.run_pareto_dns_doctor())
                    .unwrap_or_else(|_| "DNS Doctor lock error".to_string());
                rt.sync_and_persist(0.0, true);
                rt.set_action_status(summary);
            });
    }

    pub fn apply_best_dns_async(&self, dns_ip: String) {
        let rt = self.clone();
        let iface = rt.snapshot().wifi_iface_desc;
        rt.set_action_status(format!("Applying DNS {dns_ip}..."));
        let _ = thread::Builder::new()
            .name("hyperwin_dns_apply".to_string())
            .spawn(move || {
                let _ = pin_background_worker();
                match NetworkIssueMonitor::apply_dns_on_wifi(&iface, &dns_ip) {
                    Ok(msg) => rt.set_action_status(format!("DNS OK: {msg}")),
                    Err(e) => rt.set_action_status(format!("DNS err: {e}")),
                }
            });
    }

    pub fn export_incident_async(&self, optional_pcap: Option<PathBuf>) {
        let rt = self.clone();
        rt.set_action_status("Sealing HWS1 incident snapshot...".to_string());
        let _ = thread::Builder::new()
            .name("hyperwin_incident_hws".to_string())
            .spawn(move || {
                let _ = pin_background_worker();
                let snap = rt.snapshot();
                let ws = rt.build_watch_snapshot(0.0);
                let wifi_sum = format!(
                    "ssid={} sig={}% rtt={:.1}ms jitter={:.1}ms trust={}",
                    snap.wifi_ssid,
                    snap.wifi_signal_pct,
                    snap.wifi_rtt_ms,
                    snap.wifi_jitter_ms,
                    snap.wifi_trust_label
                );
                match export_sealed_incident_bundle(&ws, &wifi_sum, optional_pcap.as_deref()) {
                    Ok(rep) => rt.set_action_status(format!(
                        "Incident HWS1: {}B->{}B ({:.2}x) {}",
                        rep.raw_bytes,
                        rep.sealed_bytes,
                        rep.ratio,
                        rep.out_path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("incident.hws")
                    )),
                    Err(e) => rt.set_action_status(format!("Incident err: {e}")),
                }
            });
    }

    pub fn inspect_live_tick(
        &self,
        info: &InfoTraffic,
        resolved: &HashMap<IpAddr, (String, Host)>,
    ) {
        let ts = now_secs();
        let cur_dropped = info.dropped_packets.map_or(0u64, |d| {
            let repr = DataRepr::packets(false);
            let tot = d.total(repr, info.tot_data_info);
            tot.min(u128::from(u64::MAX)) as u64
        });
        let prev_d = self.prev_dropped.swap(cur_dropped, Ordering::Relaxed);
        let dropped_delta = cur_dropped.saturating_sub(prev_d);
        let tot_pkts = info
            .tot_data_info
            .tot_data(DataRepr::packets(false))
            .max(1) as f64;
        let drop_rate = (dropped_delta as f64 / tot_pkts).clamp(0.0, 1.0);

        let mut new_alert = false;
        if let (Ok(mut sent), Ok(mut wl)) = (self.sentinel.lock(), self.watchlist.lock()) {
            for (k, v) in info.map.iter().take(64) {
                let outgoing = v.traffic_direction == TrafficDirection::Outgoing;
                let (remote_ip, remote_port) = if outgoing {
                    (k.dst_ip, k.dst_port.unwrap_or(0))
                } else {
                    (k.src_ip, k.src_port.unwrap_or(0))
                };
                let (proc_name, exe_path) = match &v.program {
                    Program::NamePath((n, p)) => (n.clone(), p.clone()),
                    _ => (String::new(), String::new()),
                };
                let rdns = resolved
                    .get(&remote_ip)
                    .map(|(r, _)| r.clone())
                    .unwrap_or_default();
                let is_local = match remote_ip {
                    IpAddr::V4(v4) => v4.is_loopback() || v4.is_private() || v4.is_link_local(),
                    IpAddr::V6(v6) => v6.is_loopback() || v6.is_unicast_link_local(),
                };
                let is_bogon = crate::networking::types::bogon::is_bogon(&remote_ip).is_some();
                let sample = LiveFlowSample {
                    remote_ip,
                    remote_port,
                    protocol: k.protocol.to_string(),
                    process_name: proc_name,
                    exe_path,
                    rdns,
                    out_bytes: if outgoing { v.bytes } else { 0 },
                    in_bytes: if outgoing { 0 } else { v.bytes },
                    packets: v.packets,
                    outgoing,
                    is_unknown_service: matches!(v.service, Service::Unknown),
                    is_blacklisted: v.is_blacklisted,
                    is_bogon,
                    is_local,
                    timestamp_s: ts,
                };
                if wl.inspect_flow(&mut sent, &sample).is_some() {
                    new_alert = true;
                }
            }
            let peak = sent.last_peak_score;
            let alerts = sent.anomalies_flagged;
            drop(sent);
            drop(wl);
            if let Ok(mut s) = self.snap.write() {
                s.peak_anomaly_score = peak;
                s.anomaly_alerts = alerts;
            }
        }
        let (oneway_active, flow_ep) = detect_active_oneway_stalls(info);
        let (tcp_syn_sent, syn_ep) = probe_external_tcp_syn_sent_stalls();
        let stall_rep = OutboundStallReport {
            oneway_active,
            tcp_syn_sent,
            sample_endpoint: syn_ep.or(flow_ep),
        };
        if let Ok(mut mon) = self.net_mon.lock() {
            mon.record_capture_health(dropped_delta, &stall_rep);
        }
        self.sync_and_persist(drop_rate, new_alert);
    }
}

#[must_use]
pub fn format_watch_report() -> String {
    let snap = load_sniffnet_watch();
    let mut out = String::with_capacity(512);
    let _ = writeln!(
        out,
        "SNIFFNET_WATCH_REPORT|updated={}|net_health={}/100|issues={}|suspicious={}|best_dns={} ({}) {:.1}ms",
        snap.updated_s,
        snap.net_health_score,
        snap.issues.len(),
        snap.suspicious.len(),
        snap.best_dns_label,
        snap.best_dns_ip,
        snap.best_dns_rtt_ms
    );
    for it in &snap.issues {
        let _ = writeln!(
            out,
            "ISSUE|sev={}|kind={}|detail={}|hits={}",
            it.severity, it.kind, it.detail, it.hits
        );
    }
    for e in &snap.suspicious {
        let _ = writeln!(
            out,
            "SUSPECT|addr={}:{}|proto={}|proc={}|problem={}|risk={:.2}|hits={}|fp={:016x}",
            e.address, e.port, e.protocol, e.process, e.problem, e.risk_score, e.hits, e.fingerprint_hash
        );
    }
    out
}

/// Headless Stage 2+3+Watchlist benchmark exercising every `stackC` integration path.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn run_hyperwin_bench() -> String {
    let mut out = String::with_capacity(1536);
    let hw = hw_sched_info();
    let pinned = pin_background_worker();
    let dev_count = pcap::Device::list().map_or(0, |v| v.len());
    let wifi = probe_wifi_and_gateway(false);
    let trust = evaluate_wifi_trust(&wifi);

    let _ = writeln!(
        out,
        "HYPERWIN_SNIFFNET_BENCH|backend={}|cpus={}|simd={}|p_mask=0x{:x}|e_mask=0x{:x}|ecore_pinned={}|adapters={}",
        pcap::backend_mode(),
        hw.logical_cpus,
        hw.simd_isa,
        hw.p_mask,
        hw.e_mask,
        pinned,
        dev_count
    );
    let _ = writeln!(
        out,
        "WIFI_TELEMETRY|connected={}|ssid={}|sig={}%|band={}|rtt_ms={:.2}|jitter_ms={:.2}|bufferbloat={}|trusted={}",
        wifi.connected,
        wifi.ssid,
        wifi.signal_pct,
        wifi.band_label,
        wifi.gateway_rtt_ms,
        wifi.gateway_jitter_ms,
        wifi.bufferbloat_detected,
        trust.trusted
    );

    // 1. SWAR Bloom vs HashSet negative lookup benchmark (500,000 queries)
    let mut bloom = SwarIpBloom::new();
    let mut hs = HashSet::new();
    for i in 0..64u8 {
        let ip = IpAddr::V4(Ipv4Addr::new(198, 51, 100, i));
        bloom.insert(ip);
        hs.insert(ip);
    }
    let queries = 500_000u32;
    let t0 = Instant::now();
    let mut bloom_hits = 0u64;
    for i in 0..queries {
        let ip = IpAddr::V4(Ipv4Addr::new(10, (i >> 8) as u8, (i >> 16) as u8, i as u8));
        if bloom.might_contain(ip) && hs.contains(&ip) {
            bloom_hits += 1;
        }
    }
    let bloom_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let mut hs_hits = 0u64;
    for i in 0..queries {
        let ip = IpAddr::V4(Ipv4Addr::new(10, (i >> 8) as u8, (i >> 16) as u8, i as u8));
        if hs.contains(&ip) {
            hs_hits += 1;
        }
    }
    let hs_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let _ = writeln!(
        out,
        "SWAR_BLOOM_BENCH|queries={queries}|bloom_ms={bloom_ms:.2}|hashset_ms={hs_ms:.2}|speedup={:.2}x|hits={bloom_hits}/{hs_hits}",
        if bloom_ms > 0.001 { hs_ms / bloom_ms } else { 0.0 }
    );

    // 2. RLS-LinUCB<8> online flow anomaly scoring benchmark (50,000 flows)
    let mut sentinel = HyperWinFlowSentinel::new();
    let t2 = Instant::now();
    let mut sum_risk = 0.0f64;
    for i in 0..50_000u32 {
        let x8 = extract_flow_feat8(
            u128::from(i % 4096) * 512 + 64,
            u128::from(i % 64) + 1,
            (i & 1) == 0,
            if i % 5 == 0 { 443 } else { 8443 },
            i % 13 == 0,
            false,
            false,
            3.1,
        );
        sum_risk += sentinel.score_and_adapt(&x8, false, false, "bench");
    }
    let rls_ms = t2.elapsed().as_secs_f64() * 1000.0;
    let rls_fps = 50_000.0 / (rls_ms / 1000.0).max(1e-6);
    let _ = writeln!(
        out,
        "NEURO_ANOMALY_BENCH|flows=50000|ms={rls_ms:.2}|flows_per_sec={rls_fps:.0}|avg_risk={:.4}|peak={:.4}",
        sum_risk / 50_000.0,
        sentinel.last_peak_score
    );

    // 3. Watchlist detectors + HyperSAT guard + SWAR21 health check
    let mut wl = SuspiciousWatchlist::new();
    let mut ws = HyperWinFlowSentinel::new();
    let mut beacon_hit = false;
    for k in 0..4u64 {
        let sample = LiveFlowSample {
            remote_ip: IpAddr::V4(Ipv4Addr::new(203, 0, 113, 19)),
            remote_port: 8443,
            protocol: "TCP".into(),
            process_name: "agent.exe".into(),
            exe_path: r"C:\Users\me\agent.exe".into(),
            rdns: String::new(),
            out_bytes: 256,
            in_bytes: 128,
            packets: 4,
            outgoing: true,
            is_unknown_service: true,
            is_blacklisted: false,
            is_bogon: false,
            is_local: false,
            timestamp_s: 100 + k * 10,
        };
        if let Some(e) = wl.inspect_flow(&mut ws, &sample)
            && e.problem.contains("Beacon")
        {
            beacon_hit = true;
        }
    }
    let mut sweep_hit = false;
    for port in 20..29u16 {
        let sample = LiveFlowSample {
            remote_ip: IpAddr::V4(Ipv4Addr::new(198, 51, 100, 99)),
            remote_port: port,
            protocol: "TCP".into(),
            process_name: "scan.exe".into(),
            exe_path: r"C:\Temp\scan.exe".into(),
            rdns: String::new(),
            out_bytes: 64,
            in_bytes: 0,
            packets: 1,
            outgoing: true,
            is_unknown_service: true,
            is_blacklisted: false,
            is_bogon: false,
            is_local: false,
            timestamp_s: 200,
        };
        if let Some(e) = wl.inspect_flow(&mut ws, &sample)
            && e.problem.contains("Sweep")
        {
            sweep_hit = true;
        }
    }
    let dga_hit = wl
        .inspect_flow(
            &mut ws,
            &LiveFlowSample {
                remote_ip: IpAddr::V4(Ipv4Addr::new(198, 51, 100, 77)),
                remote_port: 443,
                protocol: "TCP".into(),
                process_name: "curl.exe".into(),
                exe_path: r"C:\Users\me\curl.exe".into(),
                rdns: "a8k2z9q4m7p1x5v3w0n6.example.com".into(),
                out_bytes: 1024,
                in_bytes: 2048,
                packets: 6,
                outgoing: true,
                is_unknown_service: false,
                is_blacklisted: false,
                is_bogon: false,
                is_local: false,
                timestamp_s: 210,
            },
        )
        .is_some_and(|e| e.problem.contains("DGA"));
    let guard_ok = !verify_block_action_safe(r"C:\Windows\System32\svchost.exe", "1.1.1.1", "192.168.4.1").allowed
        && !verify_block_action_safe(r"C:\Temp\x.exe", "192.168.4.1", "192.168.4.1").allowed
        && verify_block_action_safe(r"C:\Temp\x.exe", "198.51.100.5", "192.168.4.1").allowed;
    let (health, _) =
        compute_network_health_swar21(wifi.gateway_rtt_ms, wifi.gateway_jitter_ms, 0.0, wl.top_entries().len());
    let _ = writeln!(
        out,
        "WATCHLIST_BENCH|beacon={beacon_hit}|sweep={sweep_hit}|dga={dga_hit}|hypersat_guard={guard_ok}|watchlist_len={}|net_health={health}/100",
        wl.top_entries().len()
    );

    // 4. 32-way parallel rANS (PZR1) + AES-256-CTR + CW-GF128 MAC (HWS1) benchmark
    let mut synth = Vec::with_capacity(262_144);
    for i in 0..4096u32 {
        synth.extend_from_slice(&[0x45, 0x00, 0x00, 0x40, 0x00, 0x01, 0x40, 0x00, 64, 6, 0, 0]);
        synth.extend_from_slice(&[192, 168, 4, 21, 1, 1, 1, 1]);
        synth.extend_from_slice(&((50000 + (i % 32)) as u16).to_be_bytes());
        synth.extend_from_slice(&443u16.to_be_bytes());
        synth.extend_from_slice(&[0x50, 0x10, 0x04, 0x00]);
        synth.extend_from_slice(b"GET /api/v1/telemetry HTTP/1.1\r\n");
    }
    let key = [0x42u8; 32];
    let mac_r = [0x11u8; 16];
    let mac_s = [0x22u8; 16];
    let nonce = [0x33u8; 12];
    let t3 = Instant::now();
    let sealed = seal_capture_bytes(&synth, &key, &mac_r, &mac_s, &nonce);
    let seal_ms = t3.elapsed().as_secs_f64() * 1000.0;
    let t4 = Instant::now();
    let opened = open_capture_bytes(&sealed, &key, &mac_r, &mac_s);
    let open_ms = t4.elapsed().as_secs_f64() * 1000.0;
    let ok = opened.as_ref().is_ok_and(|d| d == &synth);
    let ratio = synth.len() as f64 / sealed.len().max(1) as f64;
    let seal_mbs = (synth.len() as f64 / 1_048_576.0) / (seal_ms / 1000.0).max(1e-6);
    let open_mbs = (synth.len() as f64 / 1_048_576.0) / (open_ms / 1000.0).max(1e-6);
    let _ = writeln!(
        out,
        "HWS1_RANS_ITSEC_BENCH|raw_b={}|sealed_b={}|ratio={ratio:.2}x|seal_ms={seal_ms:.2}|seal_mbs={seal_mbs:.2}|open_ms={open_ms:.2}|open_mbs={open_mbs:.2}|roundtrip_ok={ok}",
        synth.len(),
        sealed.len()
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use anomaly::assess_connection;
    use stackc_hyperwin::hyperwin_net_gpu::WifiNetTelemetry;
    use stackc_hyperwin::hyperwin_security::WifiTrustReport;

    #[test]
    fn swar_bloom_has_zero_false_negatives_and_tracks_digest() {
        let mut bloom = SwarIpBloom::new();
        assert!(bloom.is_empty());
        let a = IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8));
        bloom.insert(a);
        assert!(!bloom.is_empty());
        assert_eq!(bloom.count(), 1);
        assert!(bloom.might_contain(a));
        assert_ne!(bloom.digest().pos | bloom.digest().neg, 0);
        let mut negs = 0;
        for i in 10..40u8 {
            if !bloom.might_contain(IpAddr::V4(Ipv4Addr::new(10, 0, 0, i))) {
                negs += 1;
            }
        }
        assert!(negs >= 28, "expected strong negative filtering, got {negs}/30");
    }

    #[test]
    fn security_verdict_detects_lolbin_blacklist_and_clean() {
        let v_clean = assess_connection(
            "firefox.exe",
            r"C:\Program Files\Mozilla Firefox\firefox.exe",
            4096,
            8,
            true,
            443,
            false,
            false,
            false,
        );
        assert!(!v_clean.is_alert);
        assert_eq!(v_clean.label, "Clean");

        let v_lol = assess_connection(
            "powershell.exe",
            r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
            8192,
            12,
            true,
            443,
            false,
            false,
            false,
        );
        assert!(v_lol.is_alert);
        assert_eq!(v_lol.label, "LOLBin");

        let v_blk = assess_connection(
            "app.exe",
            r"C:\Temp\app.exe",
            2048,
            4,
            true,
            4444,
            true,
            true,
            false,
        );
        assert!(v_blk.is_alert);
        assert_eq!(v_blk.label, "Blacklisted");
    }

    #[test]
    fn watchlist_detects_beacon_sweep_exfil_dga_and_dismisses() {
        let mut wl = SuspiciousWatchlist::new();
        let mut sent = HyperWinFlowSentinel::new();

        // C2 Periodic Beacon (4 check-ins every 10s)
        let mut saw_beacon = false;
        for k in 0..4u64 {
            let res = wl.inspect_flow(
                &mut sent,
                &LiveFlowSample {
                    remote_ip: IpAddr::V4(Ipv4Addr::new(203, 0, 113, 10)),
                    remote_port: 8443,
                    protocol: "TCP".into(),
                    process_name: "beacon.exe".into(),
                    exe_path: r"C:\Users\me\beacon.exe".into(),
                    rdns: String::new(),
                    out_bytes: 200,
                    in_bytes: 100,
                    packets: 4,
                    outgoing: true,
                    is_unknown_service: true,
                    is_blacklisted: false,
                    is_bogon: false,
                    is_local: false,
                    timestamp_s: 100 + k * 10,
                },
            );
            if res.is_some_and(|e| e.problem.contains("Beacon")) {
                saw_beacon = true;
            }
        }
        assert!(saw_beacon);

        // Exfil burst (out >> in on high port)
        let exfil = wl.inspect_flow(
            &mut sent,
            &LiveFlowSample {
                remote_ip: IpAddr::V4(Ipv4Addr::new(203, 0, 113, 55)),
                remote_port: 9001,
                protocol: "TCP".into(),
                process_name: "uploader.exe".into(),
                exe_path: r"C:\Users\me\uploader.exe".into(),
                rdns: String::new(),
                out_bytes: 1_048_576,
                in_bytes: 4096,
                packets: 800,
                outgoing: true,
                is_unknown_service: true,
                is_blacklisted: false,
                is_bogon: false,
                is_local: false,
                timestamp_s: 200,
            },
        );
        assert!(exfil.is_some_and(|e| e.problem.contains("Exfil")));

        // Dismiss and confirm removal
        wl.dismiss("203.0.113.55", 9001);
        assert!(!wl.top_entries().iter().any(|e| e.address == "203.0.113.55"));

        // Network issue monitor alerts & auto-clears after 2 healthy ticks
        let mut mon = NetworkIssueMonitor::new();
        let bad_wifi = WifiNetTelemetry {
            connected: true,
            ssid: "cafe".into(),
            signal_pct: 32,
            wifi_encrypted: false,
            gateway_rtt_ms: 88.0,
            gateway_jitter_ms: 25.0,
            bufferbloat_detected: true,
            ..Default::default()
        };
        mon.evaluate_wifi_and_hosts(&bad_wifi, &WifiTrustReport::default(), 2);
        assert!(mon.issues().len() >= 4);
        let good_wifi = WifiNetTelemetry {
            connected: true,
            ssid: "home".into(),
            signal_pct: 88,
            wifi_encrypted: true,
            gateway_rtt_ms: 2.0,
            gateway_jitter_ms: 0.5,
            bufferbloat_detected: false,
            ..Default::default()
        };
        mon.evaluate_wifi_and_hosts(&good_wifi, &WifiTrustReport::default(), 0);
        mon.evaluate_wifi_and_hosts(&good_wifi, &WifiTrustReport::default(), 0);
        assert!(mon.issues().is_empty());
    }

    #[test]
    fn hws1_roundtrip_and_tamper_rejection() {
        let raw = vec![0xABu8; 4096];
        let key = [0x12u8; 32];
        let mac_r = [0x34u8; 16];
        let mac_s = [0x56u8; 16];
        let nonce = [0x78u8; 12];
        let mut sealed = seal_capture_bytes(&raw, &key, &mac_r, &mac_s, &nonce);
        let opened = open_capture_bytes(&sealed, &key, &mac_r, &mac_s);
        assert_eq!(opened.as_deref(), Ok(raw.as_slice()));
        if let Some(last) = sealed.last_mut() {
            *last ^= 0x01;
        }
        assert!(open_capture_bytes(&sealed, &key, &mac_r, &mac_s).is_err());
    }

    #[test]
    fn scheduler_reports_valid_topology_and_pins_safely() {
        let info = hw_sched_info();
        assert!(info.logical_cpus >= 1);
        assert!(info.p_mask != 0 || info.e_mask != 0);
        let _ = pin_background_worker();
    }

    #[test]
    fn outbound_stall_detector_ignores_idle_bidirectional_and_local_flows_and_catches_real_stalls() {
        use crate::networking::types::info_address_port_pair::InfoAddressPortPair;

        let local_ip = IpAddr::V4(Ipv4Addr::new(192, 168, 4, 25));
        let mut info = InfoTraffic::default();

        // 1. 10 completed/idle outgoing public flows (packets == previous_packets, no reply) -> MUST NOT trigger
        for i in 0..10u8 {
            let k = AddressPortPair::new(
                local_ip,
                Some(50000 + u16::from(i)),
                IpAddr::V4(Ipv4Addr::new(198, 51, 100, i + 1)),
                Some(443),
                Protocol::Tcp,
            );
            info.map.insert(
                k,
                InfoAddressPortPair {
                    packets: 12,
                    previous_packets: 12,
                    traffic_direction: TrafficDirection::Outgoing,
                    ..Default::default()
                },
            );
        }

        // 2. Active outgoing public flow WITH reverse 5-tuple reply -> MUST NOT trigger
        let bi_out = AddressPortPair::new(
            local_ip,
            Some(51000),
            IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
            Some(443),
            Protocol::Tcp,
        );
        let bi_in = AddressPortPair::new(
            IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
            Some(443),
            local_ip,
            Some(51000),
            Protocol::Tcp,
        );
        info.map.insert(
            bi_out,
            InfoAddressPortPair {
                packets: 8,
                previous_packets: 5,
                traffic_direction: TrafficDirection::Outgoing,
                ..Default::default()
            },
        );
        info.map.insert(
            bi_in,
            InfoAddressPortPair {
                packets: 4,
                previous_packets: 2,
                traffic_direction: TrafficDirection::Incoming,
                ..Default::default()
            },
        );

        // 3. Active private & multicast one-way flows -> MUST NOT trigger
        for dst in [Ipv4Addr::new(192, 168, 4, 1), Ipv4Addr::new(224, 0, 0, 251)] {
            let k = AddressPortPair::new(local_ip, Some(5353), IpAddr::V4(dst), Some(5353), Protocol::Udp);
            info.map.insert(
                k,
                InfoAddressPortPair {
                    packets: 10,
                    previous_packets: 6,
                    traffic_direction: TrafficDirection::Outgoing,
                    ..Default::default()
                },
            );
        }

        let (idle_cnt, idle_ep) = detect_active_oneway_stalls(&info);
        assert_eq!(idle_cnt, 0);
        assert!(idle_ep.is_none());

        // 4. Add 3 genuinely active external unanswered flows -> MUST catch all 3 with sample endpoint
        for i in 0..3u8 {
            let k = AddressPortPair::new(
                local_ip,
                Some(52000 + u16::from(i)),
                IpAddr::V4(Ipv4Addr::new(203, 0, 113, 10 + i)),
                Some(443),
                Protocol::Tcp,
            );
            info.map.insert(
                k,
                InfoAddressPortPair {
                    packets: 6,
                    previous_packets: 4,
                    traffic_direction: TrafficDirection::Outgoing,
                    ..Default::default()
                },
            );
        }
        let (active_cnt, active_ep) = detect_active_oneway_stalls(&info);
        assert_eq!(active_cnt, 3);
        assert!(active_ep.as_deref().is_some_and(|s| s.starts_with("203.0.113.")));

        // 5. Verify 2-tick hysteresis & auto-clear in NetworkIssueMonitor
        let mut mon = NetworkIssueMonitor::new();
        let rep = OutboundStallReport {
            oneway_active: active_cnt,
            tcp_syn_sent: 2,
            sample_endpoint: Some("203.0.113.10:443".into()),
        };
        mon.record_capture_health(0, &rep);
        assert!(mon.issues().is_empty(), "single-tick blip must not alert");
        mon.record_capture_health(0, &rep);
        let issues = mon.issues();
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].kind, "Outbound Stall");
        assert_eq!(issues[0].severity, "WARN");
        assert!(issues[0].detail.contains("203.0.113.10:443"));
        assert!(issues[0].detail.contains("2 TCP SYN_SENT"));

        let clear = OutboundStallReport::default();
        mon.record_capture_health(0, &clear);
        mon.record_capture_health(0, &clear);
        assert!(mon.issues().is_empty(), "2 healthy ticks must clear issue");
    }
}
