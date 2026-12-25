//! Real-time network-issue monitor + `SWAR21` Pareto DNS Doctor.

use std::collections::HashMap;

use stackc::deep_io::now_secs;
use stackc::deep_neuro_math::swar21_pareto_nondominated;
use stackc_hyperwin::hyperwin_net_gpu::{
    WifiNetTelemetry, apply_dns_server_on_wifi, benchmark_dns_resolvers_pareto,
};
use stackc_hyperwin::hyperwin_security::WifiTrustReport;
use stackc_hyperwin::hyperwin_sniffnet_watch::NetworkIssueItem;

const MAX_ISSUES: usize = 12;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OutboundStallReport {
    pub oneway_active: usize,
    pub tcp_syn_sent: usize,
    pub sample_endpoint: Option<String>,
}

pub struct NetworkIssueMonitor {
    issues: Vec<NetworkIssueItem>,
    healthy_streak: HashMap<String, u8>,
    stall_streak: u8,
    pub best_dns_label: String,
    pub best_dns_ip: String,
    pub best_dns_rtt_ms: f64,
}

impl Default for NetworkIssueMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl NetworkIssueMonitor {
    #[must_use]
    pub fn new() -> Self {
        Self {
            issues: Vec::new(),
            healthy_streak: HashMap::new(),
            stall_streak: 0,
            best_dns_label: String::new(),
            best_dns_ip: String::new(),
            best_dns_rtt_ms: 0.0,
        }
    }

    fn upsert_issue(&mut self, severity: &str, kind: &str, detail: String, ts: u64) {
        self.healthy_streak.remove(kind);
        if let Some(existing) = self.issues.iter_mut().find(|i| i.kind == kind) {
            existing.severity = severity.to_string();
            existing.detail = detail;
            existing.last_seen_s = ts;
            existing.hits = existing.hits.saturating_add(1);
            return;
        }
        self.issues.push(NetworkIssueItem {
            severity: severity.to_string(),
            kind: kind.to_string(),
            detail,
            first_seen_s: ts,
            last_seen_s: ts,
            hits: 1,
        });
        if self.issues.len() > MAX_ISSUES {
            self.issues.sort_by(|a, b| {
                let sa = u8::from(a.severity == "HIGH");
                let sb = u8::from(b.severity == "HIGH");
                sb.cmp(&sa).then_with(|| b.last_seen_s.cmp(&a.last_seen_s))
            });
            self.issues.truncate(MAX_ISSUES);
        }
    }

    fn mark_healthy(&mut self, kind: &str) {
        let entry = self.healthy_streak.entry(kind.to_string()).or_insert(0);
        *entry = entry.saturating_add(1);
        if *entry >= 2 {
            self.issues.retain(|i| i.kind != kind);
            self.healthy_streak.remove(kind);
        }
    }

    pub fn evaluate_wifi_and_hosts(
        &mut self,
        wifi: &WifiNetTelemetry,
        trust: &WifiTrustReport,
        hosts_redirects: usize,
    ) {
        let ts = now_secs();
        if wifi.bufferbloat_detected || wifi.gateway_rtt_ms > 45.0 || wifi.gateway_jitter_ms > 15.0 {
            self.upsert_issue(
                if wifi.bufferbloat_detected || wifi.gateway_rtt_ms > 90.0 {
                    "HIGH"
                } else {
                    "WARN"
                },
                "Bufferbloat / Jitter",
                format!(
                    "rtt={:.1}ms jitter={:.1}ms bloat={}",
                    wifi.gateway_rtt_ms, wifi.gateway_jitter_ms, wifi.bufferbloat_detected
                ),
                ts,
            );
        } else {
            self.mark_healthy("Bufferbloat / Jitter");
        }

        if wifi.connected && wifi.signal_pct > 0 && wifi.signal_pct < 50 {
            self.upsert_issue(
                "WARN",
                "Weak Wi-Fi Signal",
                format!("{} {}% ({})", wifi.ssid, wifi.signal_pct, wifi.band_label),
                ts,
            );
        } else {
            self.mark_healthy("Weak Wi-Fi Signal");
        }

        if wifi.connected && (!wifi.wifi_encrypted || trust.warning) {
            self.upsert_issue(
                "HIGH",
                "Untrusted / Open Wi-Fi",
                format!(
                    "{} ({})",
                    wifi.ssid,
                    if !wifi.wifi_encrypted {
                        "unencrypted"
                    } else {
                        &trust.detail
                    }
                ),
                ts,
            );
        } else {
            self.mark_healthy("Untrusted / Open Wi-Fi");
        }

        if hosts_redirects > 0 {
            self.upsert_issue(
                "WARN",
                "Hosts Redirects",
                format!("{hosts_redirects} non-comment redirect(s) in system hosts"),
                ts,
            );
        } else {
            self.mark_healthy("Hosts Redirects");
        }
    }

    pub fn record_capture_health(&mut self, dropped_delta: u64, stall: &OutboundStallReport) {
        let ts = now_secs();
        if dropped_delta > 0 {
            self.upsert_issue(
                if dropped_delta >= 50 { "HIGH" } else { "WARN" },
                "Packet Drops",
                format!("{dropped_delta} packet(s) dropped in capture interval"),
                ts,
            );
        } else {
            self.mark_healthy("Packet Drops");
        }

        let is_stalled = stall.tcp_syn_sent >= 2 || stall.oneway_active >= 3;
        if is_stalled {
            self.stall_streak = self.stall_streak.saturating_add(1);
            if self.stall_streak >= 2 {
                let sev = if stall.tcp_syn_sent >= 6 || stall.oneway_active >= 10 {
                    "HIGH"
                } else {
                    "WARN"
                };
                let mut parts = Vec::with_capacity(2);
                if stall.oneway_active > 0 {
                    parts.push(format!("{} active unanswered flow(s)", stall.oneway_active));
                }
                if stall.tcp_syn_sent > 0 {
                    parts.push(format!("{} TCP SYN_SENT", stall.tcp_syn_sent));
                }
                let mut detail = parts.join(", ");
                if let Some(ep) = &stall.sample_endpoint {
                    detail.push_str(&format!(" (e.g. {ep})"));
                }
                self.upsert_issue(sev, "Outbound Stall", detail, ts);
            }
        } else {
            self.stall_streak = 0;
            self.mark_healthy("Outbound Stall");
        }
    }

    pub fn run_pareto_dns_doctor(&mut self) -> String {
        let benches = benchmark_dns_resolvers_pareto();
        if benches.is_empty() {
            return "DNS Doctor: no resolver benchmark results".to_string();
        }
        let packed: Vec<u64> = benches.iter().map(|b| b.swar_obj).collect();
        let frontier = swar21_pareto_nondominated(&packed);
        let best_idx = benches
            .iter()
            .enumerate()
            .filter(|(i, b)| b.loss_pct < 100.0 && (*frontier.get(*i).unwrap_or(&false) || b.pareto_optimal))
            .min_by(|(_, a), (_, b)| a.median_ms.total_cmp(&b.median_ms))
            .map(|(i, _)| i)
            .or_else(|| {
                benches
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| a.median_ms.total_cmp(&b.median_ms))
                    .map(|(i, _)| i)
            })
            .unwrap_or(0);
        let best = &benches[best_idx];
        self.best_dns_label = best.name.clone();
        self.best_dns_ip = best.ip.clone();
        self.best_dns_rtt_ms = best.median_ms;

        let ts = now_secs();
        if best.median_ms > 60.0 || best.loss_pct >= 50.0 {
            self.upsert_issue(
                "WARN",
                "Slow DNS",
                format!("best {} ({}) {:.1}ms loss={:.0}%", best.name, best.ip, best.median_ms, best.loss_pct),
                ts,
            );
        } else {
            self.mark_healthy("Slow DNS");
        }
        format!(
            "DNS Doctor best: {} ({}) {:.1}ms / {:.1}ms jitter / {:.0}% loss",
            best.name, best.ip, best.median_ms, best.jitter_ms, best.loss_pct
        )
    }

    pub fn apply_dns_on_wifi(iface_hint: &str, dns_ip: &str) -> Result<String, String> {
        apply_dns_server_on_wifi(iface_hint, dns_ip)
    }

    #[must_use]
    pub fn issues(&self) -> Vec<NetworkIssueItem> {
        self.issues.clone()
    }
}
