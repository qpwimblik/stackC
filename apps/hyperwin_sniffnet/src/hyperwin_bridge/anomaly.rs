//! Real-time flow anomaly scoring (`RlsLinUcb<8>`) and `hyperwin_security`
//! verdict + 1-click outbound firewall blocking.

use stackc::deep_neuro_math::RlsLinUcb;
use stackc_hyperwin::hyperwin_security::{
    block_exe_outbound_firewall, compute_byte_entropy, detect_masquerade_or_dropper,
    is_lolbin_process_name,
};

#[derive(Clone, Debug)]
pub struct ConnectionSecurityVerdict {
    pub risk_score: f64,
    pub label: &'static str,
    pub detail: String,
    #[allow(dead_code)]
    pub is_alert: bool,
    pub exe_path: Option<String>,
}

/// Online RLS-LinUCB anomaly sentinel calibrated on benign flow statistics.
pub struct HyperWinFlowSentinel {
    model: RlsLinUcb<8>,
    pub flows_scored: u64,
    pub anomalies_flagged: u64,
    pub last_peak_score: f64,
    pub last_peak_summary: String,
}

impl Default for HyperWinFlowSentinel {
    fn default() -> Self {
        Self::new()
    }
}

impl HyperWinFlowSentinel {
    #[must_use]
    pub fn new() -> Self {
        let model = RlsLinUcb::new(
            [0.05, 0.04, 0.05, 0.03, 0.08, 0.12, 0.10, 0.45],
            -1.2,
            0.5,
            0.995,
        );
        Self {
            model,
            flows_scored: 0,
            anomalies_flagged: 0,
            last_peak_score: 0.0,
            last_peak_summary: String::new(),
        }
    }

    #[must_use]
    pub fn predict_risk(&self, x8: &[f64; 8]) -> (f64, f64) {
        let (prob, sigma, ucb) = self.model.predict_with_ucb(x8, 0.30);
        let risk = (0.70 * prob + 0.30 * ucb.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        (risk, sigma)
    }

    /// Scores a flow feature vector and adapts the online baseline on normal traffic.
    pub fn score_and_adapt(
        &mut self,
        x8: &[f64; 8],
        is_blacklisted: bool,
        is_known_alert: bool,
        summary: &str,
    ) -> f64 {
        let (risk, _sigma) = self.predict_risk(x8);
        self.flows_scored = self.flows_scored.saturating_add(1);
        let effective = if is_blacklisted || is_known_alert {
            risk.max(0.85)
        } else {
            // Normal traffic gently adapts the online baseline.
            let _ = self.model.update_sherman_morrison(x8, 0.08);
            risk
        };
        if effective >= 0.65 {
            self.anomalies_flagged = self.anomalies_flagged.saturating_add(1);
        }
        if effective >= self.last_peak_score {
            self.last_peak_score = effective;
            self.last_peak_summary = summary.to_string();
        }
        effective
    }
}

#[must_use]
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
pub fn extract_flow_feat8(
    bytes: u128,
    pkts: u128,
    outgoing: bool,
    remote_port: u16,
    is_unknown_service: bool,
    is_blacklisted: bool,
    is_bogon: bool,
    name_entropy: f64,
) -> [f64; 8] {
    let b_norm = ((bytes.min(u128::from(u64::MAX)) as f64) + 1.0).ln() / 20.0;
    let p_norm = ((pkts.min(u128::from(u64::MAX)) as f64) + 1.0).ln() / 12.0;
    let dir = if outgoing { 1.0 } else { 0.0 };
    let port_norm = if remote_port >= 1024 {
        (f64::from(remote_port) / 65535.0).clamp(0.0, 1.0)
    } else {
        0.05
    };
    let unk = if is_unknown_service { 1.0 } else { 0.0 };
    let bog = if is_bogon { 1.0 } else { 0.0 };
    let ent = (name_entropy / 8.0).clamp(0.0, 1.0);
    let blk = if is_blacklisted { 1.0 } else { 0.0 };
    [b_norm.clamp(0.0, 1.0), p_norm.clamp(0.0, 1.0), dir, port_norm, unk, bog, ent, blk]
}

#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn assess_connection(
    name: &str,
    path: &str,
    bytes: u128,
    pkts: u128,
    outgoing: bool,
    remote_port: u16,
    is_unknown_service: bool,
    is_blacklisted: bool,
    is_bogon: bool,
) -> ConnectionSecurityVerdict {
    let name_entropy = compute_byte_entropy(name.as_bytes());
    let x8 = extract_flow_feat8(
        bytes,
        pkts,
        outgoing,
        remote_port,
        is_unknown_service,
        is_blacklisted,
        is_bogon,
        name_entropy,
    );
    let sentinel = HyperWinFlowSentinel::new();
    let (base_risk, _sigma) = sentinel.predict_risk(&x8);

    let masq = if name.is_empty() && path.is_empty() {
        None
    } else {
        detect_masquerade_or_dropper(name, path)
    };
    let lolbin = !name.is_empty() && is_lolbin_process_name(name);

    let exe_path = if path.trim().is_empty() {
        None
    } else {
        Some(path.to_string())
    };

    if is_blacklisted {
        return ConnectionSecurityVerdict {
            risk_score: base_risk.max(0.95),
            label: "Blacklisted",
            detail: "Remote IP matches blacklist".to_string(),
            is_alert: true,
            exe_path,
        };
    }
    if let Some((kind, reason)) = masq {
        return ConnectionSecurityVerdict {
            risk_score: base_risk.max(0.90),
            label: "Masquerade/Dropper",
            detail: format!("{kind}: {reason}"),
            is_alert: true,
            exe_path,
        };
    }
    if lolbin {
        return ConnectionSecurityVerdict {
            risk_score: base_risk.max(0.68),
            label: "LOLBin",
            detail: format!("Living-off-the-land binary '{name}'"),
            is_alert: true,
            exe_path,
        };
    }
    if base_risk >= 0.65 {
        return ConnectionSecurityVerdict {
            risk_score: base_risk,
            label: "High Anomaly",
            detail: format!("RLS-LinUCB score {base_risk:.2} (H={name_entropy:.2})"),
            is_alert: true,
            exe_path,
        };
    }
    ConnectionSecurityVerdict {
        risk_score: base_risk,
        label: "Clean",
        detail: format!("risk={base_risk:.2}, H={name_entropy:.2}"),
        is_alert: false,
        exe_path,
    }
}

/// Blocks outbound connections for `exe_path` via Windows Firewall (`hyperwin_security`).
pub fn block_exe_outbound(exe_path: &str) -> Result<String, String> {
    block_exe_outbound_firewall(exe_path)
}
