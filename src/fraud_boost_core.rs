//! FraudBoost v1.0.0 — Pure-Rust Offline Fraud Detection & Forensic Investigation Engine.
//!
//! Zero external crates, zero cloud/network I/O, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.
//! Strictly acyclic over existing `stackC` engines:
//!   1. Bierman UDUT `SqrtRlsLinUcb<6>` Online Detector + `S^3` Glome Drift + Analyst Feedback Loop
//!   2. `SWAR21` 3-Objective Pareto + `certified_conic_branch_and_bound` + ZCBF False-Decline Barrier
//!   3. `ChromaSAT` (`crate::color3`) K4 Mule-Ring Proof + `Poly4`-Verified Investigator Pods
//!      + `Morton23` (`crate::altbt_swar`) Spatio-Temporal Impossible-Travel & Burst Index
//!   4. `HyperSAT` (`crate::hypersat`) CDCL Policy Conflict & Exact Minimal UNSAT-Core (MUS) Debugger
//!   5. `BalTrit64` (`crate::altbt_swar`) SWAR Duplicate-Invoice & Shell-Vendor Detector
//!   6. `SAE1` SHA-256 (`crate::sae::sc_sae_rt::sha256_hex`) Tamper-Evident Evidence Sealing

use std::collections::{HashMap, HashSet};

use crate::altbt_swar::{baltrit64_text_signature, morton23_dec, morton23_enc, BalTrit64};
use crate::color3::{solve_3color_edges, verify_coloring_edges_poly4_swar};
use crate::deep_neuro_math::{
    certified_conic_branch_and_bound, hf_conformal_warp_feat, hf_glome_geodesic_sim,
    hf_glome_s3_lift_4x, semantic_baltrit_duplicate, should_escalate_to_llm,
    swar21_pack_objectives, swar21_pareto_nondominated, SqrtRlsLinUcb,
};
use crate::hypersat::solve_text;
use crate::sae::sc_sae_rt::sha256_hex;

pub const FRAUD_BOOST_VERSION: &str = "1.0.0";
pub const SEAL_MARKER: &str = "--- FRAUDBOOST SHA-256 EVIDENCE SEAL ---";

/// Operational fraud-defense posture controlling Pareto weights and ZCBF false-decline ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FraudPolicy {
    BalancedOps,
    ZeroFalseDecline,
    HighSecurityAml,
    AuditForensics,
}

impl FraudPolicy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "balanced" | "ops" | "bank" | "default" => Some(Self::BalancedOps),
            "zero-fp" | "zerofp" | "vip" | "retail" | "low-fp" => Some(Self::ZeroFalseDecline),
            "aml" | "high-security" | "wire" | "strict" => Some(Self::HighSecurityAml),
            "audit" | "sar" | "forensics" => Some(Self::AuditForensics),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::BalancedOps => "Balanced (Bank Ops)",
            Self::ZeroFalseDecline => "Zero-False-Decline (VIP / Retail)",
            Self::HighSecurityAml => "High-Security (Wire / AML)",
            Self::AuditForensics => "Audit / SAR Forensics",
        }
    }

    /// Maximum tolerable false-decline fraction on legitimate transactions (ZCBF barrier ceiling).
    pub fn max_fp_budget(self) -> f64 {
        match self {
            Self::BalancedOps => 0.08,
            Self::ZeroFalseDecline => 0.02,
            Self::HighSecurityAml => 0.14,
            Self::AuditForensics => 0.10,
        }
    }

    pub fn queue_budget_pct(self) -> f64 {
        match self {
            Self::BalancedOps => 0.30,
            Self::ZeroFalseDecline => 0.22,
            Self::HighSecurityAml => 0.48,
            Self::AuditForensics => 0.55,
        }
    }

    /// `(w_fraud_caught, w_genuine_kept, w_queue_eff)` summing to 1.0.
    pub fn pareto_weights(self) -> (f64, f64, f64) {
        match self {
            Self::BalancedOps => (0.45, 0.35, 0.20),
            Self::ZeroFalseDecline => (0.25, 0.55, 0.20),
            Self::HighSecurityAml => (0.65, 0.20, 0.15),
            Self::AuditForensics => (0.55, 0.25, 0.20),
        }
    }
}

/// One financial transaction, wire, card auth, or vendor invoice record.
#[derive(Clone, Debug)]
pub struct TxnRecord {
    pub txn_id: String,
    pub timestamp_min: u64,
    pub account_id: String,
    pub customer_name: String,
    pub merchant_or_payee: String,
    pub channel: String,
    pub amount_usd: f64,
    pub customer_avg_usd: f64,
    pub customer_std_usd: f64,
    pub device_id: String,
    pub ip_subnet: String,
    pub payout_dest: String,
    pub geo_x: u32,
    pub geo_y: u32,
    pub prev_geo_x: u32,
    pub prev_geo_y: u32,
    pub minutes_since_prev: f64,
    pub txn_count_1h: u32,
    pub new_device: bool,
    pub vip_customer: bool,
    pub card_present_chip: bool,
    pub sanctioned_corridor: bool,
    pub description: String,
    pub label: String, // "UNKNOWN" | "FRAUD" | "LEGIT"
}

impl TxnRecord {
    /// Grid units -> km (1 grid unit = 25 km).
    pub fn jump_km(&self) -> f64 {
        let dx = (self.geo_x as f64) - (self.prev_geo_x as f64);
        let dy = (self.geo_y as f64) - (self.prev_geo_y as f64);
        (dx * dx + dy * dy).sqrt() * 25.0
    }

    pub fn travel_speed_kmh(&self) -> f64 {
        let km = self.jump_km();
        if km <= 25.0 {
            return 0.0;
        }
        let hrs = (self.minutes_since_prev / 60.0).max(1.0 / 60.0);
        (km / hrs).min(20_000.0)
    }

    pub fn is_micro_probe(&self) -> bool {
        self.amount_usd < 4.0 && self.txn_count_1h >= 8
    }

    pub fn amount_z(&self) -> f64 {
        let std = self.customer_std_usd.max(15.0);
        ((self.amount_usd - self.customer_avg_usd) / std).clamp(-5.0, 20.0)
    }
}

/// Built-in 36-transaction realistic casebook exercising every FraudBoost engine.
pub fn demo_fraud_casebook() -> Vec<TxnRecord> {
    #[allow(clippy::too_many_arguments)]
    let mk = |txn_id: &str, ts: u64, acct: &str, cust: &str, merch: &str, chan: &str,
              amt: f64, avg: f64, std: f64, dev: &str, ip: &str, dest: &str,
              gx: u32, gy: u32, pgx: u32, pgy: u32, mins: f64, cnt1h: u32,
              new_dev: bool, vip: bool, chip: bool, sanc: bool, desc: &str, lbl: &str| -> TxnRecord {
        TxnRecord {
            txn_id: txn_id.to_string(),
            timestamp_min: ts,
            account_id: acct.to_string(),
            customer_name: cust.to_string(),
            merchant_or_payee: merch.to_string(),
            channel: chan.to_string(),
            amount_usd: amt,
            customer_avg_usd: avg,
            customer_std_usd: std,
            device_id: dev.to_string(),
            ip_subnet: ip.to_string(),
            payout_dest: dest.to_string(),
            geo_x: gx, geo_y: gy, prev_geo_x: pgx, prev_geo_y: pgy,
            minutes_since_prev: mins, txn_count_1h: cnt1h,
            new_device: new_dev, vip_customer: vip, card_present_chip: chip,
            sanctioned_corridor: sanc, description: desc.to_string(),
            label: lbl.to_string(),
        }
    };

    vec![
        // --- 3 Impossible-Travel Account Takeovers (FRAUD) ---
        mk("TXN-1001", 10, "ACCT-T1", "Elena Rostova", "Luxury Electronics Direct", "CNP_CARD", 3480.0, 210.0, 95.0, "DEV-X99", "185.220.101", "DEST-LUX1", 82, 44, 12, 18, 18.0, 6, true, false, false, false, "Online high value laptop order overnight", "FRAUD"),
        mk("TXN-1002", 14, "ACCT-T2", "Marcus Vance", "Global Crypto ATM Exchange", "WIRE", 6200.0, 480.0, 180.0, "DEV-X88", "194.165.16", "DEST-CRY1", 95, 70, 15, 16, 22.0, 5, true, false, false, true, "Cross-border instant crypto wire transfer", "FRAUD"),
        mk("TXN-1003", 19, "ACCT-T3", "Priya Nair", "EuroDuty Free Jewelry", "CNP_CARD", 2890.0, 175.0, 60.0, "DEV-X77", "91.214.124", "DEST-JEW1", 75, 22, 18, 25, 16.0, 4, true, false, false, false, "Foreign jewelry express pickup checkout", "FRAUD"),

        // --- 4 Interlocked Mule Collusion Ring (TRUE K4 clique over ACCT-M1..M4!) ---
        // Pairs: (M1,M2)=DEV-MULE-A, (M1,M3)=IP-10.99.4, (M1,M4)=IBAN-RING-99,
        //        (M2,M3)=IBAN-RING-99, (M2,M4)=IP-10.99.8, (M3,M4)=DEV-MULE-B
        mk("TXN-2001", 31, "ACCT-M1", "Shell Holder One", "FastCash Remit", "P2P", 4150.0, 260.0, 80.0, "DEV-MULE-A", "10.99.4", "IBAN-RING-99", 40, 40, 40, 40, 12.0, 7, true, false, false, false, "Mule payout burst hub transfer", "FRAUD"),
        mk("TXN-2002", 33, "ACCT-M2", "Shell Holder Two", "FastCash Remit", "P2P", 3980.0, 240.0, 75.0, "DEV-MULE-A", "10.99.8", "IBAN-RING-99", 40, 40, 40, 40, 9.0, 8, true, false, false, false, "Mule payout burst hub transfer", "FRAUD"),
        mk("TXN-2003", 35, "ACCT-M3", "Shell Holder Three", "QuickWire Hub", "P2P", 4420.0, 220.0, 70.0, "DEV-MULE-B", "10.99.4", "IBAN-RING-99", 40, 40, 40, 40, 8.0, 9, true, false, false, false, "Layered mule consolidation transfer", "FRAUD"),
        mk("TXN-2004", 37, "ACCT-M4", "Shell Holder Four", "QuickWire Hub", "P2P", 4610.0, 250.0, 85.0, "DEV-MULE-B", "10.99.8", "IBAN-RING-99", 40, 40, 40, 40, 7.0, 10, true, false, false, false, "Layered mule consolidation transfer", "FRAUD"),

        // --- 4 Card-Testing Micro-Probes + Checkout (FRAUD) ---
        mk("TXN-3001", 42, "ACCT-P1", "Devon Brooks", "StreamTrial Verify", "CNP_CARD", 1.00, 95.0, 40.0, "DEV-BOT1", "45.142.212", "DEST-STR1", 28, 30, 28, 30, 2.0, 14, true, false, false, false, "Card test micro auth verification", "FRAUD"),
        mk("TXN-3002", 43, "ACCT-P1", "Devon Brooks", "CharityPing One", "CNP_CARD", 1.50, 95.0, 40.0, "DEV-BOT1", "45.142.212", "DEST-CHR1", 28, 30, 28, 30, 1.0, 15, true, false, false, false, "Rapid card test micro donation", "FRAUD"),
        mk("TXN-3003", 44, "ACCT-P2", "Hannah Kim", "CloudTrial Ping", "CNP_CARD", 2.00, 140.0, 55.0, "DEV-BOT2", "45.142.213", "DEST-CLD1", 30, 32, 30, 32, 1.5, 13, true, false, false, false, "Automated BIN probe auth check", "FRAUD"),
        mk("TXN-3004", 46, "ACCT-P2", "Hannah Kim", "Prepaid Gift Vault", "CNP_CARD", 4950.0, 140.0, 55.0, "DEV-BOT2", "45.142.213", "DEST-GFT1", 30, 32, 30, 32, 2.0, 16, true, false, false, false, "Bulk digital gift card liquidation", "FRAUD"),

        // --- 4 Duplicate Shell-Vendor Invoice Scams (2 exact BalTrit64 pairs!) ---
        mk("TXN-4001", 55, "ACCT-V1", "AP Clearing Desk", "Apex Global Supply", "INVOICE", 12800.0, 4200.0, 1500.0, "DEV-AP1", "172.16.10", "IBAN-APX1", 20, 20, 20, 20, 480.0, 1, false, false, false, false, "Industrial Parts Machinery Invoice Maintenance", "FRAUD"),
        mk("TXN-4002", 59, "ACCT-V2", "AP Clearing Desk", "Global Apex Supply", "INVOICE", 12800.0, 4200.0, 1500.0, "DEV-AP2", "172.16.11", "IBAN-APX2", 20, 20, 20, 20, 240.0, 2, true, false, false, false, "Maintenance Invoice Machinery Industrial Parts", "UNKNOWN"),
        mk("TXN-4003", 64, "ACCT-V3", "Vendor Ops Team", "Northstar Cloud Logistics", "INVOICE", 9400.0, 3100.0, 900.0, "DEV-AP3", "172.16.12", "IBAN-NST1", 22, 18, 22, 18, 360.0, 1, false, false, false, false, "Quarterly Consulting Retainer Freight Optimization", "FRAUD"),
        mk("TXN-4004", 68, "ACCT-V4", "Vendor Ops Team", "Cloud Northstar Logistics", "INVOICE", 9400.0, 3100.0, 900.0, "DEV-AP4", "172.16.13", "IBAN-NST2", 22, 18, 22, 18, 180.0, 2, true, false, false, false, "Optimization Freight Retainer Consulting Quarterly", "UNKNOWN"),

        // --- 3 Zero-Day / High-Value Wire Pending Cases (UNKNOWN -> Escalate/Review/Block) ---
        mk("TXN-5001", 80, "ACCT-Z1", "Sterling Holdings", "Offshore Bridge Capital", "WIRE", 48500.0, 6200.0, 2100.0, "DEV-UNK1", "193.32.126", "DEST-OFF1", 88, 65, 14, 22, 35.0, 3, true, true, false, true, "Emergency offshore bridge settlement", "UNKNOWN"),
        mk("TXN-5002", 85, "ACCT-Z2", "Liam O'Connor", "Bespoke Watch Escrow", "WIRE", 18400.0, 1900.0, 750.0, "DEV-UNK2", "82.118.21", "DEST-WTC1", 64, 58, 19, 15, 28.0, 4, true, false, false, false, "Urgent private escrow timepiece wire", "UNKNOWN"),
        mk("TXN-5003", 89, "ACCT-Z3", "Clara Bennett", "Apex Digital Asset OTC", "WIRE", 14200.0, 1250.0, 420.0, "DEV-UNK3", "185.125.190", "DEST-OTC1", 70, 42, 11, 14, 30.0, 5, true, false, false, false, "First time OTC digital settlement", "UNKNOWN"),

        // --- 18 Genuine Normal & High-Value VIP Legitimate Transactions (LEGIT) ---
        mk("TXN-6001", 101, "ACCT-L01", "Alice Chen", "Whole Foods Market", "POS_CHIP", 142.50, 130.0, 45.0, "DEV-L01", "192.168.1", "DEST-WFM", 10, 12, 10, 12, 1440.0, 1, false, false, true, false, "Weekly family grocery checkout", "LEGIT"),
        mk("TXN-6002", 105, "ACCT-L02", "Robert Grant", "Delta Air Lines", "CNP_CARD", 640.00, 520.0, 220.0, "DEV-L02", "192.168.2", "DEST-DAL", 14, 15, 14, 15, 2880.0, 1, false, true, false, false, "Domestic business roundtrip flight", "LEGIT"),
        mk("TXN-6003", 109, "ACCT-L03", "Sophia Patel", "Target Retail Store", "POS_CHIP", 88.20, 92.0, 38.0, "DEV-L03", "192.168.3", "DEST-TGT", 12, 11, 12, 11, 960.0, 1, false, false, true, false, "Household essentials chip purchase", "LEGIT"),
        mk("TXN-6004", 112, "ACCT-L04", "David Miller", "Home Depot Supplies", "POS_CHIP", 315.00, 280.0, 110.0, "DEV-L04", "192.168.4", "DEST-HD", 15, 10, 15, 10, 1800.0, 1, false, false, true, false, "Weekend lumber and hardware purchase", "LEGIT"),
        mk("TXN-6005", 115, "ACCT-L05", "Maya Lin", "Starbucks Coffee", "POS_CHIP", 14.75, 16.0, 6.0, "DEV-L05", "192.168.5", "DEST-SBUX", 11, 13, 11, 13, 720.0, 1, false, false, true, false, "Morning espresso and pastry", "LEGIT"),
        mk("TXN-6006", 118, "ACCT-L06", "Noah Williams", "ConEdison Utilities", "ACH", 192.40, 185.0, 32.0, "DEV-L06", "192.168.6", "DEST-CONED", 10, 10, 10, 10, 43200.0, 1, false, false, false, false, "Monthly residential electric autopay", "LEGIT"),
        mk("TXN-6007", 121, "ACCT-L07", "Olivia Davis", "Costco Wholesale", "POS_CHIP", 268.90, 250.0, 75.0, "DEV-L07", "192.168.7", "DEST-COST", 13, 14, 13, 14, 10080.0, 1, false, false, true, false, "Monthly bulk pantry restock", "LEGIT"),
        mk("TXN-6008", 125, "ACCT-L08", "James Wilson", "Shell Fuel Station", "POS_CHIP", 62.10, 58.0, 18.0, "DEV-L08", "192.168.8", "DEST-SHL", 16, 12, 16, 12, 2400.0, 1, false, false, true, false, "Unleaded commute fuel refill", "LEGIT"),
        mk("TXN-6009", 129, "ACCT-L09", "Isabella Moore", "Four Seasons VIP", "POS_CHIP", 8500.00, 6800.0, 2400.0, "DEV-L09", "192.168.9", "DEST-FS", 14, 16, 14, 16, 1440.0, 1, false, true, true, false, "VIP corporate retreat hotel deposit", "LEGIT"),
        mk("TXN-6010", 133, "ACCT-L10", "Ethan Taylor", "AWS Cloud Billing", "ACH", 1240.00, 1180.0, 210.0, "DEV-L10", "192.168.10", "DEST-AWS", 18, 14, 18, 14, 43200.0, 1, false, false, false, false, "Recurring monthly cloud hosting bill", "LEGIT"),
        mk("TXN-6011", 137, "ACCT-L11", "Ava Anderson", "Apple Store Fifth", "POS_CHIP", 1499.00, 980.0, 420.0, "DEV-L11", "192.168.11", "DEST-APL", 12, 15, 12, 15, 5400.0, 1, false, true, true, false, "In-person chip workstation upgrade", "LEGIT"),
        mk("TXN-6012", 141, "ACCT-L12", "Lucas Thomas", "CVS Pharmacy", "POS_CHIP", 44.60, 48.0, 22.0, "DEV-L12", "192.168.12", "DEST-CVS", 11, 12, 11, 12, 3600.0, 1, false, false, true, false, "Prescription refill and vitamins", "LEGIT"),
        mk("TXN-6013", 145, "ACCT-L13", "Mia Jackson", "Trader Joes Market", "POS_CHIP", 112.80, 108.0, 34.0, "DEV-L13", "192.168.13", "DEST-TJ", 13, 11, 13, 11, 4320.0, 1, false, false, true, false, "Fresh produce grocery basket", "LEGIT"),
        mk("TXN-6014", 149, "ACCT-L14", "Benjamin White", "Marriott Marquis", "POS_CHIP", 780.00, 690.0, 210.0, "DEV-L14", "192.168.14", "DEST-MAR", 15, 15, 15, 15, 7200.0, 1, false, true, true, false, "Conference lodging checkout chip", "LEGIT"),
        mk("TXN-6015", 153, "ACCT-L15", "Charlotte Harris", "Barnes & Noble", "POS_CHIP", 54.90, 49.0, 20.0, "DEV-L15", "192.168.15", "DEST-BN", 14, 13, 14, 13, 8640.0, 1, false, false, true, false, "Technical engineering books purchase", "LEGIT"),
        mk("TXN-6016", 157, "ACCT-L16", "Henry Martin", "Stripe Payroll SaaS", "ACH", 3850.00, 3720.0, 350.0, "DEV-L16", "192.168.16", "DEST-STP", 17, 13, 17, 13, 43200.0, 1, false, false, false, false, "Scheduled biweekly software payroll", "LEGIT"),
        mk("TXN-6017", 161, "ACCT-L17", "Amelia Thompson", "Patek Authorized VIP", "POS_CHIP", 14200.00, 11500.0, 3800.0, "DEV-L17", "192.168.17", "DEST-PAT", 16, 16, 16, 16, 10080.0, 1, false, true, true, false, "VIP client authorized boutique chip", "LEGIT"),
        mk("TXN-6018", 165, "ACCT-L18", "Daniel Garcia", "AT&T Wireless Bill", "ACH", 128.00, 128.00, 12.0, "DEV-L18", "192.168.18", "DEST-ATT", 11, 14, 11, 14, 43200.0, 1, false, false, false, false, "Recurring mobile phone service autopay", "LEGIT"),
    ]
}

// ============================================================================
// RFC-4180 CSV Import / Export
// ============================================================================

#[inline]
fn parse_csv_line(line: &str) -> Vec<String> {
    crate::deep_io::parse_csv_line(line)
        .into_iter()
        .map(|s| s.trim().to_string())
        .collect()
}

#[inline]
fn csv_escape(s: &str) -> String {
    crate::deep_io::csv_escape(s)
}

pub fn export_sample_casebook_csv(txns: &[TxnRecord]) -> String {
    let mut out = String::from(
        "txn_id,timestamp_min,account_id,customer_name,merchant_or_payee,channel,amount_usd,customer_avg_usd,customer_std_usd,device_id,ip_subnet,payout_dest,geo_x,geo_y,prev_geo_x,prev_geo_y,minutes_since_prev,txn_count_1h,new_device,vip_customer,card_present_chip,sanctioned_corridor,description,label\n",
    );
    for t in txns {
        out.push_str(&format!(
            "{},{},{},{},{},{},{:.2},{:.2},{:.2},{},{},{},{},{},{},{},{:.1},{},{},{},{},{},{},{}\n",
            csv_escape(&t.txn_id), t.timestamp_min, csv_escape(&t.account_id),
            csv_escape(&t.customer_name), csv_escape(&t.merchant_or_payee), csv_escape(&t.channel),
            t.amount_usd, t.customer_avg_usd, t.customer_std_usd,
            csv_escape(&t.device_id), csv_escape(&t.ip_subnet), csv_escape(&t.payout_dest),
            t.geo_x, t.geo_y, t.prev_geo_x, t.prev_geo_y, t.minutes_since_prev, t.txn_count_1h,
            t.new_device, t.vip_customer, t.card_present_chip, t.sanctioned_corridor,
            csv_escape(&t.description), csv_escape(&t.label),
        ));
    }
    out
}

pub fn parse_casebook_csv(csv_text: &str) -> Result<Vec<TxnRecord>, String> {
    let clean = csv_text.trim_start_matches('\u{feff}');
    let mut lines = clean.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#'));
    let header = lines.next().ok_or_else(|| "CSV is empty (missing header row)".to_string())?;
    let headers: Vec<String> = parse_csv_line(header)
        .into_iter().map(|h| h.to_ascii_lowercase().replace([' ', '-'], "_")).collect();
    let col = |aliases: &[&str]| headers.iter().position(|h| aliases.contains(&h.as_str()));

    let c_id = col(&["txn_id", "id", "case_id"]).ok_or_else(|| "CSV missing required column: txn_id".to_string())?;
    let c_acct = col(&["account_id", "account", "acct"]).ok_or_else(|| "CSV missing required column: account_id".to_string())?;
    let c_amt = col(&["amount_usd", "amount", "amt"]).ok_or_else(|| "CSV missing required column: amount_usd".to_string())?;

    let c_ts = col(&["timestamp_min", "ts", "minute"]);
    let c_cust = col(&["customer_name", "customer"]);
    let c_merch = col(&["merchant_or_payee", "merchant", "payee"]);
    let c_chan = col(&["channel", "method"]);
    let c_avg = col(&["customer_avg_usd", "avg_usd", "avg"]);
    let c_std = col(&["customer_std_usd", "std_usd", "std"]);
    let c_dev = col(&["device_id", "device"]);
    let c_ip = col(&["ip_subnet", "ip"]);
    let c_dest = col(&["payout_dest", "dest", "iban"]);
    let c_gx = col(&["geo_x", "x"]);
    let c_gy = col(&["geo_y", "y"]);
    let c_pgx = col(&["prev_geo_x", "prev_x"]);
    let c_pgy = col(&["prev_geo_y", "prev_y"]);
    let c_mins = col(&["minutes_since_prev", "mins_prev"]);
    let c_cnt = col(&["txn_count_1h", "vel_1h"]);
    let c_nd = col(&["new_device"]);
    let c_vip = col(&["vip_customer", "vip"]);
    let c_chip = col(&["card_present_chip", "chip"]);
    let c_sanc = col(&["sanctioned_corridor", "sanctioned"]);
    let c_desc = col(&["description", "desc", "memo"]);
    let c_lbl = col(&["label", "disposition", "status"]);

    let gs = |r: &[String], i: Option<usize>, d: &str| -> String {
        i.and_then(|k| r.get(k)).filter(|v| !v.is_empty()).cloned().unwrap_or_else(|| d.to_string())
    };
    let gf = |r: &[String], i: Option<usize>, d: f64| -> f64 {
        i.and_then(|k| r.get(k)).and_then(|v| v.replace('$', "").parse::<f64>().ok()).filter(|v| v.is_finite()).unwrap_or(d)
    };
    let gu = |r: &[String], i: Option<usize>, d: u32| -> u32 {
        i.and_then(|k| r.get(k)).and_then(|v| v.parse::<u32>().ok()).unwrap_or(d)
    };
    let gb = |r: &[String], i: Option<usize>, d: bool| -> bool {
        i.and_then(|k| r.get(k)).map(|v| matches!(v.to_ascii_lowercase().as_str(), "true" | "1" | "yes" | "y")).unwrap_or(d)
    };

    let mut out = Vec::new();
    for (idx, line) in lines.enumerate() {
        let r = parse_csv_line(line);
        let txn_id = gs(&r, Some(c_id), "");
        if txn_id.is_empty() { continue; }
        let amt = gf(&r, Some(c_amt), 0.0).max(0.01);
        let avg = gf(&r, c_avg, amt.max(100.0)).max(1.0);
        let gx = gu(&r, c_gx, 10);
        let gy = gu(&r, c_gy, 10);
        out.push(TxnRecord {
            txn_id: txn_id.clone(),
            timestamp_min: gu(&r, c_ts, (idx as u32) * 5) as u64,
            account_id: gs(&r, Some(c_acct), "ACCT-0"),
            customer_name: gs(&r, c_cust, "Unknown Customer"),
            merchant_or_payee: gs(&r, c_merch, "Unknown Merchant"),
            channel: gs(&r, c_chan, "CNP_CARD").to_ascii_uppercase(),
            amount_usd: amt,
            customer_avg_usd: avg,
            customer_std_usd: gf(&r, c_std, (avg * 0.35).max(15.0)),
            device_id: gs(&r, c_dev, &format!("DEV-{idx}")),
            ip_subnet: gs(&r, c_ip, &format!("192.168.{}", idx % 250)),
            payout_dest: gs(&r, c_dest, &format!("DEST-{idx}")),
            geo_x: gx, geo_y: gy,
            prev_geo_x: gu(&r, c_pgx, gx), prev_geo_y: gu(&r, c_pgy, gy),
            minutes_since_prev: gf(&r, c_mins, 120.0).max(0.5),
            txn_count_1h: gu(&r, c_cnt, 1),
            new_device: gb(&r, c_nd, false),
            vip_customer: gb(&r, c_vip, false),
            card_present_chip: gb(&r, c_chip, false),
            sanctioned_corridor: gb(&r, c_sanc, false),
            description: gs(&r, c_desc, &txn_id),
            label: gs(&r, c_lbl, "UNKNOWN").to_ascii_uppercase(),
        });
    }
    if out.is_empty() {
        return Err("CSV contained header but zero valid transaction rows".to_string());
    }
    Ok(out)
}

// ============================================================================
// Engine 1: Bierman UDUT SqrtRlsLinUcb<6> + S^3 Glome Drift + Feedback Loop
// ============================================================================

#[derive(Clone, Debug)]
pub struct ScoredTxn {
    pub txn_id: String,
    pub account_id: String,
    pub amount_usd: f64,
    pub label: String,
    pub speed_kmh: f64,
    pub s3_drift: f32,
    pub rls_prob: f64,
    pub sigma: f64,
    pub combined_risk: f64,
    pub escalate_zero_day: bool,
    pub decision: String,
    pub reason: String,
}

#[derive(Clone, Debug)]
pub struct RlsScoreReport {
    pub scores: Vec<ScoredTxn>,
    pub online_updates: usize,
    pub feedback_applied: usize,
    pub zero_day_escalations: usize,
    pub final_weights: [f64; 6],
    pub final_bias: f64,
}

pub fn score_transactions_rls_s3(
    txns: &[TxnRecord],
    feedback: &[(String, bool)],
) -> RlsScoreReport {
    let n = txns.len();
    // Lift 3D behavior vector onto 4D S^3 Glome in batches of 4
    let origin = hf_glome_s3_lift_4x(&[[0.0, 0.0, 0.0]; 4], 1.25)[0];
    let mut s3_drift = vec![0.0_f32; n];
    let mut feats = vec![[0.0_f64; 6]; n];
    let mut idx = 0usize;
    while idx < n {
        let mut batch = [[0.0_f32; 3]; 4];
        for lane in 0..4usize {
            let k = (idx + lane).min(n.saturating_sub(1));
            let t = &txns[k];
            let az = hf_conformal_warp_feat(t.amount_z(), 0.0, 1.1) as f32;
            let vel = hf_conformal_warp_feat(t.txn_count_1h as f64 / 8.0, 0.0, 1.1) as f32;
            let spd = hf_conformal_warp_feat(t.travel_speed_kmh() / 900.0, 0.0, 1.1) as f32;
            batch[lane] = [az, vel, spd];
        }
        let lifted = hf_glome_s3_lift_4x(&batch, 1.25);
        for lane in 0..4usize {
            let k = idx + lane;
            if k < n {
                let t = &txns[k];
                let geo_drift = (1.0 - hf_glome_geodesic_sim(lifted[lane], origin)).clamp(0.0, 1.0);
                s3_drift[k] = if t.is_micro_probe() { geo_drift.max(0.72) } else { geo_drift };
                feats[k] = [
                    batch[lane][0] as f64,
                    batch[lane][1] as f64,
                    batch[lane][2] as f64,
                    if t.new_device { 1.0 } else { -0.4 },
                    if t.sanctioned_corridor { 1.2 } else { 0.0 },
                    if t.card_present_chip && !t.new_device { -0.9 } else { 0.2 },
                ];
            }
        }
        idx += 4;
    }

    let fb_map: HashMap<&str, bool> = feedback.iter().map(|(id, fr)| (id.as_str(), *fr)).collect();
    let mut rls = SqrtRlsLinUcb::<6>::new([0.95, 1.05, 1.15, 1.20, 1.35, -1.10], -0.45, 0.45, 0.96);
    let mut online_updates = 0usize;
    let mut feedback_applied = 0usize;

    // Pass 1: online Bierman UDUT training on known historical labels + analyst dispositions
    for (i, t) in txns.iter().enumerate() {
        let target_opt = if let Some(&is_fraud) = fb_map.get(t.txn_id.as_str()) {
            feedback_applied += 1;
            Some(if is_fraud { 1.0 } else { 0.0 })
        } else if t.label == "FRAUD" {
            Some(1.0)
        } else if t.label == "LEGIT" {
            Some(0.0)
        } else {
            None
        };
        if let Some(target) = target_opt {
            rls.update_bierman(&feats[i], target);
            online_updates += 1;
        }
    }

    // Pass 2: score all transactions with calibrated uncertainty sigma & zero-day escalation
    let mut scores = Vec::with_capacity(n);
    let mut zero_day_escalations = 0usize;
    for (i, t) in txns.iter().enumerate() {
        let (prob, sigma, _) = rls.predict_with_ucb(&feats[i], 1.0);
        let speed = t.travel_speed_kmh();
        let probe_flag = if t.is_micro_probe() { 0.35 } else { 0.0 };
        let sanc_flag = if t.sanctioned_corridor { 0.28 } else { 0.0 };
        let speed_flag = if speed > 900.0 { 0.25 } else { 0.0 };
        let chip_damp = if t.card_present_chip && !t.new_device && !t.sanctioned_corridor { -0.22 } else { 0.0 };
        let vip_damp = if t.vip_customer && !t.new_device && !t.sanctioned_corridor && speed <= 900.0 { -0.15 } else { 0.0 };

        let combined = (0.58 * prob + 0.30 * (s3_drift[i] as f64) + probe_flag + sanc_flag + speed_flag + chip_damp + vip_damp)
            .clamp(0.0, 1.0);
        let esc = t.label == "UNKNOWN" && should_escalate_to_llm(sigma.max(0.24 * (s3_drift[i] as f64)), combined, 0.22);
        if esc {
            zero_day_escalations += 1;
        }

        let eff_lbl = if let Some(&is_fr) = fb_map.get(t.txn_id.as_str()) {
            if is_fr { "FRAUD".to_string() } else { "LEGIT".to_string() }
        } else {
            t.label.clone()
        };

        let mut reasons = Vec::new();
        if speed > 900.0 { reasons.push(format!("travel={:.0}km/h", speed)); }
        if t.sanctioned_corridor { reasons.push("sanctioned".to_string()); }
        if t.is_micro_probe() { reasons.push("micro-probe".to_string()); }
        if t.new_device { reasons.push("new-dev".to_string()); }
        if t.txn_count_1h >= 6 { reasons.push(format!("vel={}/h", t.txn_count_1h)); }
        if esc { reasons.push("zero-day-esc".to_string()); }
        if reasons.is_empty() { reasons.push("normal".to_string()); }

        scores.push(ScoredTxn {
            txn_id: t.txn_id.clone(),
            account_id: t.account_id.clone(),
            amount_usd: t.amount_usd,
            label: eff_lbl,
            speed_kmh: speed,
            s3_drift: s3_drift[i],
            rls_prob: prob,
            sigma,
            combined_risk: combined,
            escalate_zero_day: esc,
            decision: "AUTO_APPROVE".to_string(),
            reason: reasons.join(","),
        });
    }

    RlsScoreReport {
        scores,
        online_updates,
        feedback_applied,
        zero_day_escalations,
        final_weights: rls.weights,
        final_bias: rls.bias,
    }
}

// ============================================================================
// Engine 2: SWAR21 Pareto + Certified Conic BnB + ZCBF False-Decline Barrier
// ============================================================================

#[derive(Clone, Debug)]
pub struct FraudOptReport {
    pub policy: FraudPolicy,
    pub block_thr: f64,
    pub review_thr: f64,
    pub mfa_thr: f64,
    pub pareto_candidates: usize,
    pub pareto_front_size: usize,
    pub conic_best_score: f64,
    pub conic_certified_gap: f64,
    pub conic_boxes_eval: usize,
    pub conic_boxes_pruned: usize,
    pub conic_prune_pct: f64,
    pub conic_elapsed_us: f64,
    pub fraud_dollars_total: f64,
    pub fraud_dollars_stopped: f64,
    pub fraud_capture_pct: f64,
    pub legit_count: usize,
    pub false_declines: usize,
    pub false_decline_rate: f64,
    pub zcbf_h_before: f64,
    pub zcbf_h_after: f64,
    pub zcbf_shielded: bool,
    pub analyst_queue_count: usize,
    pub net_economic_saved_usd: f64,
    pub scored: Vec<ScoredTxn>,
}

fn eval_thresholds(
    txns: &[TxnRecord],
    scores: &[ScoredTxn],
    block_thr: f64,
    review_thr: f64,
    mfa_thr: f64,
    vip_damp: f64,
) -> (f64, f64, f64, usize, usize, f64, f64) {
    let mut fraud_total = 0.0;
    let mut fraud_stopped = 0.0;
    let mut legit_cnt = 0usize;
    let mut fp_cnt = 0usize;
    let mut queue_cnt = 0usize;
    let mut fp_dollars = 0.0;

    for (t, s) in txns.iter().zip(scores.iter()) {
        let adj = if t.vip_customer && t.card_present_chip && !t.sanctioned_corridor {
            (s.combined_risk - vip_damp).clamp(0.0, 1.0)
        } else {
            s.combined_risk
        };
        let blocked = adj >= block_thr;
        let review = !blocked && (adj >= review_thr || s.escalate_zero_day);
        let mfa = !blocked && !review && adj >= mfa_thr;
        if review { queue_cnt += 1; }
        if s.label == "FRAUD" {
            fraud_total += t.amount_usd;
            if blocked || review {
                fraud_stopped += t.amount_usd;
            } else if mfa {
                fraud_stopped += t.amount_usd * 0.70;
            }
        } else if s.label == "LEGIT" {
            legit_cnt += 1;
            if blocked {
                fp_cnt += 1;
                fp_dollars += t.amount_usd * 0.15;
            }
        }
    }

    let capture = if fraud_total > 1e-6 { fraud_stopped / fraud_total } else { 1.0 };
    let fp_rate = if legit_cnt > 0 { fp_cnt as f64 / legit_cnt as f64 } else { 0.0 };
    let queue_eff = 1.0 - (queue_cnt as f64 / txns.len().max(1) as f64);
    let net_saved = fraud_stopped - fp_dollars - (queue_cnt as f64 * 35.0);
    (capture, fp_rate, queue_eff, fp_cnt, queue_cnt, fraud_total, net_saved)
}

pub fn optimize_thresholds_pareto_zcbf(
    txns: &[TxnRecord],
    rls: &RlsScoreReport,
    policy: FraudPolicy,
) -> FraudOptReport {
    let ranges: [(f64, f64); 6] = [
        (0.50, 0.88), // block_thr
        (0.28, 0.56), // review_thr
        (0.14, 0.34), // mfa_thr
        (0.00, 0.15), // vel_boost (reserved sensitivity axis)
        (0.00, 0.15), // s3_boost
        (0.00, 0.25), // vip_damp
    ];
    let (w_f, w_g, w_q) = policy.pareto_weights();
    let max_fp = policy.max_fp_budget();

    let mut packed = Vec::new();
    let mut params = Vec::new();
    let mut utils = Vec::new();

    // Calibrated Lipschitz L=0.08 enables real certified Conic BnB pruning
    let bnb = certified_conic_branch_and_bound(&ranges, 0.08, 120, 1e-4, |pt| {
        let bt = pt[0];
        let rt = pt[1].min(bt - 0.06);
        let mt = pt[2].min(rt - 0.04);
        let vd = pt[5];
        let (cap, fpr, qeff, _, _, _, _) = eval_thresholds(txns, &rls.scores, bt, rt, mt, vd);
        let genuine_kept = (1.0 - fpr).clamp(0.0, 1.0);
        let pen = if fpr > max_fp { 0.40 } else { 0.0 };
        let u = w_f * cap + w_g * genuine_kept + w_q * qeff - pen;
        packed.push(swar21_pack_objectives(cap, genuine_kept, qeff));
        params.push((bt, rt, mt, vd));
        utils.push(u);
        u
    });

    let nd = swar21_pareto_nondominated(&packed);
    let front_size = nd.iter().filter(|&&f| f).count().max(1);
    let mut best_i = 0usize;
    let mut best_u = f64::NEG_INFINITY;
    for (i, &keep) in nd.iter().enumerate() {
        if keep && utils[i] > best_u {
            best_u = utils[i];
            best_i = i;
        }
    }

    let (mut block_thr, mut review_thr, mut mfa_thr, vip_damp) =
        params.get(best_i).copied().unwrap_or((0.68, 0.42, 0.24, 0.10));

    // Baseline strict threshold (0.45) to show ZCBF false-decline safety barrier before/after
    let (_, fp_before, _, _, _, _, _) = eval_thresholds(txns, &rls.scores, 0.45, 0.30, 0.18, 0.0);
    let zcbf_h_before = max_fp - fp_before;

    let mut zcbf_shielded = false;
    for _ in 0..30 {
        let (_, fpr, _, _, _, _, _) = eval_thresholds(txns, &rls.scores, block_thr, review_thr, mfa_thr, vip_damp);
        if fpr <= max_fp {
            break;
        }
        zcbf_shielded = true;
        block_thr = (block_thr + 0.03).min(0.96);
        review_thr = review_thr.min(block_thr - 0.05);
        mfa_thr = mfa_thr.min(review_thr - 0.03);
    }

    let (cap, fp_after, _, fp_cnt, q_cnt, fraud_total, net_saved) =
        eval_thresholds(txns, &rls.scores, block_thr, review_thr, mfa_thr, vip_damp);
    let zcbf_h_after = max_fp - fp_after;

    let mut scored = rls.scores.clone();
    let mut fraud_stopped_exact = 0.0;
    let mut legit_cnt = 0usize;
    for (t, s) in txns.iter().zip(scored.iter_mut()) {
        let adj = if t.vip_customer && t.card_present_chip && !t.sanctioned_corridor {
            (s.combined_risk - vip_damp).clamp(0.0, 1.0)
        } else {
            s.combined_risk
        };
        s.decision = if adj >= block_thr {
            if s.label == "FRAUD" { fraud_stopped_exact += t.amount_usd; }
            "HARD_BLOCK".to_string()
        } else if adj >= review_thr || s.escalate_zero_day {
            if s.label == "FRAUD" { fraud_stopped_exact += t.amount_usd; }
            "ANALYST_REVIEW".to_string()
        } else if adj >= mfa_thr {
            if s.label == "FRAUD" { fraud_stopped_exact += t.amount_usd * 0.70; }
            "STEP_UP_MFA".to_string()
        } else {
            "AUTO_APPROVE".to_string()
        };
        if s.label == "LEGIT" { legit_cnt += 1; }
    }

    FraudOptReport {
        policy,
        block_thr,
        review_thr,
        mfa_thr,
        pareto_candidates: packed.len(),
        pareto_front_size: front_size,
        conic_best_score: bnb.best_score,
        conic_certified_gap: bnb.certified_gap,
        conic_boxes_eval: bnb.boxes_evaluated,
        conic_boxes_pruned: bnb.boxes_pruned,
        conic_prune_pct: bnb.prune_pct,
        conic_elapsed_us: bnb.elapsed_us,
        fraud_dollars_total: fraud_total,
        fraud_dollars_stopped: fraud_stopped_exact,
        fraud_capture_pct: cap * 100.0,
        legit_count: legit_cnt,
        false_declines: fp_cnt,
        false_decline_rate: fp_after * 100.0,
        zcbf_h_before,
        zcbf_h_after,
        zcbf_shielded,
        analyst_queue_count: q_cnt,
        net_economic_saved_usd: net_saved,
        scored,
    }
}

pub fn export_case_queue_csv(opt: &FraudOptReport) -> String {
    let mut out = String::from(
        "txn_id,account_id,amount_usd,label,rls_prob,sigma,s3_drift,combined_risk,decision,reason\n",
    );
    for s in &opt.scored {
        out.push_str(&format!(
            "{},{},{:.2},{},{:.3},{:.3},{:.3},{:.3},{},{}\n",
            csv_escape(&s.txn_id), csv_escape(&s.account_id), s.amount_usd,
            csv_escape(&s.label), s.rls_prob, s.sigma, s.s3_drift,
            s.combined_risk, csv_escape(&s.decision), csv_escape(&s.reason),
        ));
    }
    out
}

// ============================================================================
// Engine 3: ChromaSAT K4 Mule-Ring Proof + Poly4 Pods + Morton23 Travel Index
// ============================================================================

#[derive(Clone, Debug)]
pub struct RingMortonReport {
    pub accounts_count: usize,
    pub entity_edges: usize,
    pub full_graph_verdict: String,
    pub k4_ring_found: bool,
    pub ring_accounts: Vec<String>,
    pub ring_exposure_usd: f64,
    pub pod_edges: usize,
    pub pod_verdict: String,
    pub pod_verified_ok: usize,
    pub pod_conflicts: usize,
    pub pod_invalid: usize,
    pub morton_roundtrip_verified: bool,
    pub impossible_travel_hits: Vec<(String, String, f64, u64)>,
    pub burst_drop_zones: Vec<(u64, usize, f64)>,
}

pub fn analyze_rings_and_morton(txns: &[TxnRecord]) -> RingMortonReport {
    let mut acct_idx: HashMap<String, usize> = HashMap::new();
    let mut acct_names: Vec<String> = Vec::new();
    for t in txns {
        if !acct_idx.contains_key(&t.account_id) {
            let id = acct_names.len();
            acct_idx.insert(t.account_id.clone(), id);
            acct_names.push(t.account_id.clone());
        }
    }
    let n_acct = acct_names.len();

    // Link accounts sharing device_id, ip_subnet, or payout_dest
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut deg = vec![0usize; n_acct];
    let mut edge_set: HashSet<(usize, usize)> = HashSet::new();
    let mut add_edge = |u: usize, v: usize| {
        if u == v { return; }
        let e = (u.min(v), u.max(v));
        if edge_set.insert(e) {
            edges.push(e);
            deg[u] += 1;
            deg[v] += 1;
        }
    };
    let mut by_device: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut by_ip: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut by_payout: HashMap<&str, Vec<usize>> = HashMap::new();
    for t in txns {
        if let Some(&u) = acct_idx.get(&t.account_id) {
            if !t.device_id.is_empty() {
                let v = by_device.entry(t.device_id.as_str()).or_default();
                if !v.contains(&u) { v.push(u); }
            }
            if !t.ip_subnet.is_empty() {
                let v = by_ip.entry(t.ip_subnet.as_str()).or_default();
                if !v.contains(&u) { v.push(u); }
            }
            if !t.payout_dest.is_empty() {
                let v = by_payout.entry(t.payout_dest.as_str()).or_default();
                if !v.contains(&u) { v.push(u); }
            }
        }
    }
    for group in by_device.values().chain(by_ip.values()).chain(by_payout.values()) {
        for i in 0..group.len() {
            for j in (i + 1)..group.len() {
                add_edge(group[i], group[j]);
            }
        }
    }

    let full_c3 = solve_3color_edges(n_acct, &edges);

    // Identify K4 mule ring members via 4-clique search (deterministic, exact)
    let mut adj: Vec<HashSet<usize>> = vec![HashSet::new(); n_acct];
    for &(u, v) in &edges {
        adj[u].insert(v);
        adj[v].insert(u);
    }
    let mut ring_set: HashSet<usize> = HashSet::new();
    'outer: for a in 0..n_acct {
        if adj[a].len() < 3 { continue; }
        for b in (a + 1)..n_acct {
            if !adj[a].contains(&b) { continue; }
            for c in (b + 1)..n_acct {
                if !adj[a].contains(&c) || !adj[b].contains(&c) { continue; }
                for d in (c + 1)..n_acct {
                    if adj[a].contains(&d) && adj[b].contains(&d) && adj[c].contains(&d) {
                        ring_set.insert(a);
                        ring_set.insert(b);
                        ring_set.insert(c);
                        ring_set.insert(d);
                        break 'outer;
                    }
                }
            }
        }
    }

    let mut ring_accounts: Vec<String> = ring_set.iter().map(|&i| acct_names[i].clone()).collect();
    ring_accounts.sort();
    let ring_exposure_usd: f64 = txns
        .iter()
        .filter(|t| ring_accounts.contains(&t.account_id))
        .map(|t| t.amount_usd)
        .sum();

    // Non-ring pod routing graph (guaranteed 3-colorable across investigator pods 1/2/3)
    let mut pod_edges: Vec<(usize, usize)> = Vec::new();
    let non_ring: Vec<usize> = (0..n_acct).filter(|i| !ring_set.contains(i)).collect();
    for w in non_ring.windows(2) {
        pod_edges.push((w[0].min(w[1]), w[0].max(w[1])));
    }
    for (k, &u) in non_ring.iter().enumerate() {
        if k + 3 < non_ring.len() && k % 3 == 0 {
            let v = non_ring[k + 3];
            pod_edges.push((u.min(v), u.max(v)));
        }
    }
    let pod_c3 = solve_3color_edges(n_acct, &pod_edges);
    let pod_colors: Vec<u8> = if pod_c3.colors.len() == n_acct {
        pod_c3.colors.clone()
    } else {
        (0..n_acct).map(|i| (i % 3) as u8).collect()
    };
    let (pod_verified_ok, pod_conflicts, pod_invalid) =
        verify_coloring_edges_poly4_swar(n_acct, &pod_edges, &pod_colors);

    // Morton23 spatio-temporal velocity & burst drop-zone indexing
    let mut morton_roundtrip_verified = true;
    let mut impossible_travel_hits = Vec::new();
    let mut cell_stats: HashMap<u64, (usize, f64)> = HashMap::new();
    for t in txns {
        let tier = ((t.timestamp_min / 60) % 3) as u8;
        let code = morton23_enc(t.geo_x, t.geo_y, tier);
        if morton23_dec(code) != (t.geo_x, t.geo_y, tier) {
            morton_roundtrip_verified = false;
        }
        let spd = t.travel_speed_kmh();
        if spd > 900.0 {
            impossible_travel_hits.push((t.txn_id.clone(), t.account_id.clone(), spd, code));
        }
        let e = cell_stats.entry(code).or_insert((0, 0.0));
        e.0 += 1;
        e.1 += t.amount_usd;
    }
    let mut burst_drop_zones: Vec<(u64, usize, f64)> = cell_stats
        .into_iter()
        .filter(|&(_, (cnt, _))| cnt >= 3)
        .map(|(k, (cnt, usd))| (k, cnt, usd))
        .collect();
    burst_drop_zones.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal)));

    RingMortonReport {
        accounts_count: n_acct,
        entity_edges: edges.len(),
        full_graph_verdict: full_c3.verdict,
        k4_ring_found: full_c3.k4_found || !ring_accounts.is_empty(),
        ring_accounts,
        ring_exposure_usd,
        pod_edges: pod_edges.len(),
        pod_verdict: pod_c3.verdict,
        pod_verified_ok,
        pod_conflicts,
        pod_invalid,
        morton_roundtrip_verified,
        impossible_travel_hits,
        burst_drop_zones,
    }
}

// ============================================================================
// Engine 4: HyperSAT CDCL Policy Conflict & Minimal UNSAT-Core (MUS) Debugger
// ============================================================================

#[derive(Clone, Debug)]
pub struct PolicyRule {
    pub id: String,
    pub description: String,
    pub clause: String,
    pub remediation: String,
}

#[derive(Clone, Debug)]
pub struct PolicyAuditReport {
    pub verdict: String,
    pub rules_checked: usize,
    pub conflict_injected: bool,
    pub elapsed_ms: f64,
    pub mus_rules: Vec<PolicyRule>,
    pub mus_verified_minimal: bool,
    pub summary_note: String,
}

fn build_dimacs(num_vars: usize, rules: &[&PolicyRule]) -> String {
    let cls: Vec<&str> = rules.iter().map(|r| r.clause.as_str()).collect();
    crate::hypersat::build_dimacs_cnf(num_vars, &cls)
}

pub fn check_fraud_policies(opt: &FraudOptReport, inject_conflict: bool) -> PolicyAuditReport {
    // Vars (1..=6):
    //   1 = HardBlockTxn
    //   2 = EscalateToSIU
    //   3 = ApplyZcbfSafeGuard
    //   4 = VipOverrideAllow
    //   5 = RequireDualControl
    //   6 = StepUpMfa
    let mut rules = vec![
        PolicyRule {
            id: "F1_ImpossibleTravelBlock".to_string(),
            description: "Impossible travel (>900 km/h) requires block or SIU escalation".to_string(),
            clause: "1 2 0".to_string(),
            remediation: "Require step-up biometric verification + out-of-band callback before clearing.".to_string(),
        },
        PolicyRule {
            id: "F2_SanctionedCorridorStop".to_string(),
            description: "Sanctioned corridor transfers require mandatory HardBlock".to_string(),
            clause: if inject_conflict { "1 0".to_string() } else { "1 5 0".to_string() },
            remediation: "Compliance mandate prohibits bypassing sanctioned-corridor blocks.".to_string(),
        },
        PolicyRule {
            id: "F3_NewDeviceHighWireDualCtrl".to_string(),
            description: "High-value wire from new device triggers dual control".to_string(),
            clause: "-1 5 3 0".to_string(),
            remediation: "Route high-value new-device wires to two-analyst approval.".to_string(),
        },
        PolicyRule {
            id: "F4_CardPresentChipOverride".to_string(),
            description: "Known-device chip transactions favor approval over hard block".to_string(),
            clause: "-4 3 0".to_string(),
            remediation: "Keep chip+known-device dampener enabled for genuine retail spend.".to_string(),
        },
        PolicyRule {
            id: "F5_VipWhitelistRule".to_string(),
            description: if inject_conflict { "Legacy VIP override forbids HardBlock on VIP accounts".to_string() } else { "VIP fast-lane allows step-up MFA instead of hard block".to_string() },
            clause: if inject_conflict { "-1 0".to_string() } else { "4 6 0".to_string() },
            remediation: "Carve out sanctioned corridors & impossible travel from VIP whitelist.".to_string(),
        },
        PolicyRule {
            id: "F6_ZcbfFalseDeclineGuard".to_string(),
            description: format!("ZCBF false-decline rate {:.1}% <= budget {:.1}%", opt.false_decline_rate, opt.policy.max_fp_budget() * 100.0),
            clause: "3 0".to_string(),
            remediation: "Relax aggressive block threshold or require analyst review before decline.".to_string(),
        },
        PolicyRule {
            id: "F7_MuleRingFreezeMandate".to_string(),
            description: "Detected K4 collusion cliques escalate to SIU freeze pod".to_string(),
            clause: "2 6 0".to_string(),
            remediation: "Isolate mule clique accounts into dedicated SIU pod pending SAR filing.".to_string(),
        },
        PolicyRule {
            id: "F8_VelocityBurstStepUp".to_string(),
            description: "High 1h velocity bursts trigger step-up challenge".to_string(),
            clause: "6 1 0".to_string(),
            remediation: "Enforce rate-limiting after 5 failed/rapid authorizations.".to_string(),
        },
    ];

    let refs: Vec<&PolicyRule> = rules.iter().collect();
    let res = solve_text(&build_dimacs(6, &refs), "cdcl", false);
    let mut mus_rules = Vec::new();
    let mut mus_verified_minimal = false;

    if res.verdict == "UNSAT" {
        let mut active: Vec<usize> = (0..rules.len()).collect();
        let mut i = 0usize;
        while i < active.len() {
            let trial: Vec<&PolicyRule> = active
                .iter().enumerate().filter(|&(k, _)| k != i)
                .map(|(_, &idx)| &rules[idx]).collect();
            if solve_text(&build_dimacs(6, &trial), "cdcl", false).verdict == "UNSAT" {
                active.remove(i);
            } else {
                i += 1;
            }
        }
        let full_mus: Vec<&PolicyRule> = active.iter().map(|&idx| &rules[idx]).collect();
        let mut minimal = !active.is_empty()
            && solve_text(&build_dimacs(6, &full_mus), "cdcl", false).verdict == "UNSAT";
        if minimal {
            for drop in 0..active.len() {
                let sub: Vec<&PolicyRule> = active
                    .iter().enumerate().filter(|&(k, _)| k != drop)
                    .map(|(_, &idx)| &rules[idx]).collect();
                if solve_text(&build_dimacs(6, &sub), "cdcl", false).verdict != "SAT" {
                    minimal = false;
                    break;
                }
            }
        }
        mus_verified_minimal = minimal;
        mus_rules = active.into_iter().map(|idx| rules[idx].clone()).collect();
    }

    let summary_note = if res.verdict == "SAT" {
        "All fraud defense policies & VIP exemptions are mutually consistent (SAT).".to_string()
    } else {
        format!(
            "Policy contradiction detected! Exact Minimal UNSAT-Core ({}/{} rules, verified_minimal={}).",
            mus_rules.len(), rules.len(), mus_verified_minimal
        )
    };
    let _ = &mut rules;

    PolicyAuditReport {
        verdict: res.verdict,
        rules_checked: rules.len(),
        conflict_injected: inject_conflict,
        elapsed_ms: res.elapsed_ms,
        mus_rules,
        mus_verified_minimal,
        summary_note,
    }
}

// ============================================================================
// Engine 5: BalTrit64 SWAR Duplicate-Invoice & Shell-Vendor Detector
// ============================================================================

#[derive(Clone, Debug)]
pub struct DupInvoicePair {
    pub txn_a: String,
    pub merchant_a: String,
    pub txn_b: String,
    pub merchant_b: String,
    pub amount_usd: f64,
    pub cosine: f32,
    pub sign_conflicts: u32,
}

#[derive(Clone, Debug)]
pub struct DupInvoiceReport {
    pub scanned: usize,
    pub pairs_checked: usize,
    pub pairs: Vec<DupInvoicePair>,
    pub total_duplicate_usd: f64,
    pub avg_active_trits: f64,
}

fn normalized_payee_text(t: &TxnRecord) -> String {
    let mut toks: Vec<String> = format!("{} {} {}", t.merchant_or_payee, t.description, t.channel)
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty() && !matches!(*s, "the" | "and" | "for" | "llc" | "inc" | "of"))
        .map(str::to_string)
        .collect();
    toks.sort();
    toks.dedup();
    let mut out = String::new();
    for tok in &toks {
        out.push_str(tok);
        out.push(' ');
        out.push_str(tok);
        out.push(' ');
    }
    for tok in &toks {
        let b = tok.as_bytes();
        if b.len() >= 4 {
            for w in b.windows(3) {
                if let Ok(tri) = std::str::from_utf8(w) {
                    out.push_str(tri);
                    out.push(' ');
                }
            }
        }
    }
    out
}

pub fn detect_duplicate_invoices(txns: &[TxnRecord]) -> DupInvoiceReport {
    let n = txns.len();
    let sigs: Vec<BalTrit64> = txns
        .iter()
        .map(|t| baltrit64_text_signature(&normalized_payee_text(t)))
        .collect();
    let avg_active_trits = if n > 0 {
        sigs.iter().map(|s| s.active_count() as f64).sum::<f64>() / n as f64
    } else {
        0.0
    };

    let mut pairs = Vec::new();
    let mut pairs_checked = 0usize;
    let mut total_duplicate_usd = 0.0;

    for i in 0..n {
        for j in (i + 1)..n {
            pairs_checked += 1;
            let sa = sigs[i];
            let sb = sigs[j];
            let cos = sa.cosine_f32(sb);
            let conf = sa.sign_conflict_mask(sb).count_ones();
            let strict = semantic_baltrit_duplicate(sb, &[sa], 0.78).is_some();
            let same_amt = (txns[i].amount_usd - txns[j].amount_usd).abs() <= txns[i].amount_usd * 0.05;
            if (strict || (sa.active_count() >= 14 && sb.active_count() >= 14 && cos >= 0.76 && conf <= 2))
                && same_amt
            {
                let dup_amt = txns[i].amount_usd.min(txns[j].amount_usd);
                total_duplicate_usd += dup_amt;
                pairs.push(DupInvoicePair {
                    txn_a: txns[i].txn_id.clone(),
                    merchant_a: txns[i].merchant_or_payee.clone(),
                    txn_b: txns[j].txn_id.clone(),
                    merchant_b: txns[j].merchant_or_payee.clone(),
                    amount_usd: dup_amt,
                    cosine: cos,
                    sign_conflicts: conf,
                });
            }
        }
    }
    pairs.sort_by(|a, b| b.cosine.partial_cmp(&a.cosine).unwrap_or(std::cmp::Ordering::Equal));
    DupInvoiceReport { scanned: n, pairs_checked, pairs, total_duplicate_usd, avg_active_trits }
}

// ============================================================================
// Engine 6: SAE1 SHA-256 Tamper-Evident Evidence Sealing
// ============================================================================

pub fn seal_evidence_report(body: &str) -> (String, String) {
    let normalized = body.replace("\r\n", "\n");
    let hash = sha256_hex(normalized.as_bytes());
    let sealed = format!("{normalized}\n{SEAL_MARKER}\nSHA256={hash}\n");
    (sealed, hash)
}

pub fn verify_sealed_report(content: &str) -> (bool, String) {
    let normalized = content.replace("\r\n", "\n");
    let marker = format!("\n{SEAL_MARKER}\nSHA256=");
    let Some(pos) = normalized.rfind(&marker) else {
        return (false, "TAMPER_FAIL|Missing FRAUDBOOST SHA-256 seal footer".to_string());
    };
    let body = &normalized[..pos];
    let rest = &normalized[pos + marker.len()..];
    let expected = rest.lines().next().unwrap_or("").trim().to_ascii_lowercase();
    if expected.len() != 64 {
        return (false, "TAMPER_FAIL|Malformed SHA-256 digest length".to_string());
    }
    let actual = sha256_hex(body.as_bytes()).to_ascii_lowercase();
    if actual == expected {
        (true, format!("VERIFIED|SHA256={actual}"))
    } else {
        (false, format!("TAMPER_FAIL|expected={expected}|actual={actual}"))
    }
}

// ============================================================================
// Unified Audit & ASCII-Safe Formatters
// ============================================================================

#[derive(Clone, Debug)]
pub struct FullFraudAudit {
    pub policy: FraudPolicy,
    pub txn_count: usize,
    pub rls: RlsScoreReport,
    pub opt: FraudOptReport,
    pub rings: RingMortonReport,
    pub policies: PolicyAuditReport,
    pub invoices: DupInvoiceReport,
    pub sealed_sha256: String,
}

pub fn run_full_fraud_audit(
    txns: &[TxnRecord],
    policy: FraudPolicy,
    feedback: &[(String, bool)],
) -> FullFraudAudit {
    let rls = score_transactions_rls_s3(txns, feedback);
    let opt = optimize_thresholds_pareto_zcbf(txns, &rls, policy);
    let rings = analyze_rings_and_morton(txns);
    let policies = check_fraud_policies(&opt, false);
    let invoices = detect_duplicate_invoices(txns);
    let digest = sha256_hex(format!("{}|{}|{:.2}|{}|{}", policy.label(), txns.len(), opt.fraud_dollars_stopped, rings.ring_accounts.len(), invoices.pairs.len()).as_bytes());
    FullFraudAudit {
        policy,
        txn_count: txns.len(),
        rls,
        opt,
        rings,
        policies,
        invoices,
        sealed_sha256: digest,
    }
}

pub fn format_full_fraud_report(a: &FullFraudAudit) -> String {
    let o = &a.opt;
    let r = &a.rings;
    let p = &a.policies;
    let d = &a.invoices;

    let mut top = String::new();
    let mut ranked: Vec<&ScoredTxn> = o.scored.iter().collect();
    ranked.sort_by(|x, y| y.combined_risk.partial_cmp(&x.combined_risk).unwrap_or(std::cmp::Ordering::Equal));
    for s in ranked.iter().take(7) {
        top.push_str(&format!(
            "  * {:<8} {:<7} ${:>9.2}  risk={:.2} sig={:.2}  {:<14} [{}]\n",
            s.txn_id, s.account_id, s.amount_usd, s.combined_risk, s.sigma, s.decision, s.reason
        ));
    }

    format!(
        "========================================================================================\n\
         FRAUDBOOST v{FRAUD_BOOST_VERSION} — OFFLINE FRAUD DETECTION & FORENSIC INVESTIGATION AUDIT\n\
         Policy: {}  |  Txns: {}  |  RLS Feedback: {}  |  100% Offline (No Cloud)\n\
         ========================================================================================\n\
         [EXECUTIVE PROTECTION SUMMARY]\n\
           Fraud Dollars Stopped         : ${:>10.2} / ${:.2}  ({:.1}% captured)\n\
           False-Decline Rate (ZCBF)     : {:.2}% ({}/{} legit)  |  h: {:>+.1}% -> {:>+.1}%\n\
           Analyst Review Queue          : {} txns  |  Zero-Day Escalations: {}\n\
           Net Economic Value Saved      : ${:>10.2}\n\
           K4 Collusion Ring (ChromaSAT) : {} (k4_found={}, {} accts, ${:.2} exposure)\n\
           Impossible Travel (Morton23)  : {} jumps >900km/h | {} burst drop-zone clusters\n\
           Duplicate Invoices (BalTrit64): {} pairs (${:.2} duplicate payouts blocked)\n\
           Policy Rules (HyperSAT CDCL)  : {} ({} rules in {:.2} ms)\n\
           Casebook SHA-256 Seal Prefix  : {}...\n\
         ----------------------------------------------------------------------------------------\n\
         [ENGINE HEALTH TELEMETRY]\n\
           Bierman UDUT SqrtRlsLinUcb<6> : {} online updates  |  bias={:+.3}\n\
           SWAR21 Pareto Thresholds      : {} / {} non-dominated  (blk={:.2}, rev={:.2}, mfa={:.2})\n\
           Conic Branch-and-Bound        : gap={:.5} | pruned {}/{} ({:.1}%) in {:.0} us\n\
           Investigator Pods (Poly4)     : {}/{} edges verified ({} conflicts, {})\n\
           Morton23 Round-Trip Bijection : {}\n\
         ----------------------------------------------------------------------------------------\n\
         [HIGHEST-RISK PRIORITY CASES]\n{}\n",
        a.policy.label(), a.txn_count, a.rls.feedback_applied,
        o.fraud_dollars_stopped, o.fraud_dollars_total, o.fraud_capture_pct,
        o.false_decline_rate, o.false_declines, o.legit_count, o.zcbf_h_before * 100.0, o.zcbf_h_after * 100.0,
        o.analyst_queue_count, a.rls.zero_day_escalations,
        o.net_economic_saved_usd,
        r.full_graph_verdict, r.k4_ring_found, r.ring_accounts.len(), r.ring_exposure_usd,
        r.impossible_travel_hits.len(), r.burst_drop_zones.len(),
        d.pairs.len(), d.total_duplicate_usd,
        p.verdict, p.rules_checked, p.elapsed_ms,
        &a.sealed_sha256[..16.min(a.sealed_sha256.len())],
        a.rls.online_updates, a.rls.final_bias,
        o.pareto_front_size, o.pareto_candidates, o.block_thr, o.review_thr, o.mfa_thr,
        o.conic_certified_gap, o.conic_boxes_pruned, o.conic_boxes_eval, o.conic_prune_pct, o.conic_elapsed_us,
        r.pod_verified_ok, r.pod_edges, r.pod_conflicts, r.pod_invalid,
        if r.morton_roundtrip_verified { "PASS (100% exact)" } else { "WARN" },
        top,
    )
}

pub fn format_pareto_opt_report(o: &FraudOptReport) -> String {
    format!(
        "=== SWAR21 PARETO + CERTIFIED CONIC BnB THRESHOLD OPTIMIZER ===\n\
         Policy          : {}\n\
         Thresholds      : HARD_BLOCK>={:.3} | ANALYST_REVIEW>={:.3} | STEP_UP_MFA>={:.3}\n\
         Conic BnB       : score={:.5} | gap={:.5} | pruned {}/{} ({:.1}%) in {:.0} us\n\
         SWAR21 Frontier : {} / {} non-dominated threshold sets\n\
         ZCBF FP Barrier : h_before={:+.2}% -> h_after={:+.2}%  (shielded={})\n\
         Fraud Stopped   : ${:.2} / ${:.2} ({:.1}%)\n\
         False Declines  : {}/{} ({:.2}%)  |  Queue: {}  |  Net Saved: ${:.2}\n",
        o.policy.label(), o.block_thr, o.review_thr, o.mfa_thr,
        o.conic_best_score, o.conic_certified_gap, o.conic_boxes_pruned, o.conic_boxes_eval, o.conic_prune_pct, o.conic_elapsed_us,
        o.pareto_front_size, o.pareto_candidates,
        o.zcbf_h_before * 100.0, o.zcbf_h_after * 100.0, o.zcbf_shielded,
        o.fraud_dollars_stopped, o.fraud_dollars_total, o.fraud_capture_pct,
        o.false_declines, o.legit_count, o.false_decline_rate, o.analyst_queue_count, o.net_economic_saved_usd,
    )
}

pub fn format_rls_drift_report(r: &RlsScoreReport) -> String {
    let mut out = format!(
        "=== BIERMAN UDUT SqrtRlsLinUcb<6> + S^3 GLOME DRIFT MONITOR ===\n\
         Online Updates: {}  |  Analyst Feedback Applied: {}  |  Zero-Day Escalations: {}\n\
         Weights: [{:.2}, {:.2}, {:.2}, {:.2}, {:.2}, {:.2}]  bias={:+.3}\n\n\
         TxnID     Acct      Amount($)  RLS_P  Sigma  S3Drft  Risk  Esc  Label    Reason\n\
         --------  --------  ---------  -----  -----  ------  ----  ---  -------  ------------------\n",
        r.online_updates, r.feedback_applied, r.zero_day_escalations,
        r.final_weights[0], r.final_weights[1], r.final_weights[2],
        r.final_weights[3], r.final_weights[4], r.final_weights[5], r.final_bias,
    );
    let mut sorted = r.scores.clone();
    sorted.sort_by(|a, b| b.combined_risk.partial_cmp(&a.combined_risk).unwrap_or(std::cmp::Ordering::Equal));
    for s in sorted.iter().take(24) {
        out.push_str(&format!(
            "{:<8}  {:<8}  {:>9.2}  {:>5.2}  {:>5.2}  {:>6.2}  {:>4.2}  {:<3}  {:<7}  {}\n",
            s.txn_id, s.account_id, s.amount_usd, s.rls_prob, s.sigma, s.s3_drift,
            s.combined_risk, if s.escalate_zero_day { "YES" } else { "-" }, s.label, s.reason,
        ));
    }
    out
}

pub fn format_rings_morton_report(r: &RingMortonReport) -> String {
    let mut out = format!(
        "=== CHROMASAT K4 MULE-RING PROOF + POLY4 PODS + MORTON23 INDEX ===\n\
         Entity Graph       : {} accounts, {} shared-entity edges, 3-Color Verdict = {}\n\
         K4 Collusion Ring  : found={}  |  Accounts: [{}]  |  Exposure: ${:.2}\n\
         Investigator Pods  : {}  |  Poly4 SWAR Check: {}/{} valid, {} conflicts, {} invalid\n\
         Morton23 Bijection : {}\n\n\
         IMPOSSIBLE-TRAVEL ALERTS (>900 km/h):\n",
        r.accounts_count, r.entity_edges, r.full_graph_verdict,
        r.k4_ring_found, r.ring_accounts.join(", "), r.ring_exposure_usd,
        r.pod_verdict, r.pod_verified_ok, r.pod_edges, r.pod_conflicts, r.pod_invalid,
        if r.morton_roundtrip_verified { "EXACT" } else { "WARN" },
    );
    for (tid, aid, spd, key) in &r.impossible_travel_hits {
        out.push_str(&format!("  [!] {} ({}) — {:.0} km/h  [MortonKey={}]\n", tid, aid, spd, key));
    }
    out.push_str("\nBURST DROP-ZONE CLUSTERS (same Morton23 spatio-temporal cell):\n");
    for (key, cnt, usd) in r.burst_drop_zones.iter().take(6) {
        out.push_str(&format!("  [*] MortonKey={:<8} — {} txns, ${:.2} volume\n", key, cnt, usd));
    }
    out
}

pub fn format_policy_report(p: &PolicyAuditReport) -> String {
    let mut out = format!(
        "=== HYPERSAT CDCL FRAUD-POLICY & CASE-CONFLICT DEBUGGER ===\n\
         Verdict : {}  ({} rules checked in {:.2} ms, conflict_sim={})\n\
         Summary : {}\n",
        p.verdict, p.rules_checked, p.elapsed_ms, p.conflict_injected, p.summary_note,
    );
    if !p.mus_rules.is_empty() {
        out.push_str(&format!("\nEXACT MINIMAL UNSAT-CORE (verified_minimal={}):\n", p.mus_verified_minimal));
        for r in &p.mus_rules {
            out.push_str(&format!("  [!] {} — {}\n      Fix: {}\n", r.id, r.description, r.remediation));
        }
    }
    out
}

pub fn format_dup_invoice_report(d: &DupInvoiceReport) -> String {
    let mut out = format!(
        "=== BALTRIT64 SWAR DUPLICATE-INVOICE & SHELL-VENDOR DETECTOR ===\n\
         Transactions Scanned: {}  |  Pairs Checked: {}  |  Avg Active Trits: {:.1}/64\n\
         Duplicate Pairs Found: {}  |  Total Duplicate Payouts Blocked: ${:.2}\n\n",
        d.scanned, d.pairs_checked, d.avg_active_trits, d.pairs.len(), d.total_duplicate_usd,
    );
    if d.pairs.is_empty() {
        out.push_str("  No duplicate vendor invoices detected.\n");
    } else {
        for p in &d.pairs {
            out.push_str(&format!(
                "  [DUP cos={:.3} conflicts={}] ${:.2}\n    A: {:<8} {}\n    B: {:<8} {}\n\n",
                p.cosine, p.sign_conflicts, p.amount_usd, p.txn_a, p.merchant_a, p.txn_b, p.merchant_b,
            ));
        }
    }
    out
}

pub fn run_self_test() -> (bool, String) {
    let txns = demo_fraud_casebook();
    let csv = export_sample_casebook_csv(&txns);
    let parsed = match parse_casebook_csv(&csv) {
        Ok(v) => v,
        Err(e) => return (false, format!("FRAUD_BOOST_SELF_TEST|FAIL|csv|{e}")),
    };
    let csv_ok = parsed.len() == txns.len();
    let audit = run_full_fraud_audit(&parsed, FraudPolicy::BalancedOps, &[]);
    let conflict = check_fraud_policies(&audit.opt, true);
    let (sealed, _) = seal_evidence_report(&format_full_fraud_report(&audit));
    let (seal_ok, _) = verify_sealed_report(&sealed);
    let (tamper_ok, _) = verify_sealed_report(&sealed.replace("HARD_BLOCK", "AUTO_APPROVE"));

    let rls_ok = audit.rls.online_updates >= 18;
    let opt_ok = audit.opt.pareto_front_size > 0
        && audit.opt.zcbf_h_after >= -1e-6
        && audit.opt.fraud_capture_pct >= 80.0;
    let ring_ok = audit.rings.k4_ring_found
        && audit.rings.full_graph_verdict == "UNSAT"
        && audit.rings.ring_accounts.len() == 4
        && audit.rings.pod_conflicts == 0
        && audit.rings.pod_verified_ok == audit.rings.pod_edges
        && audit.rings.morton_roundtrip_verified
        && audit.rings.impossible_travel_hits.len() >= 3;
    let sat_ok = audit.policies.verdict == "SAT"
        && conflict.verdict == "UNSAT"
        && conflict.mus_verified_minimal
        && !conflict.mus_rules.is_empty();
    let inv_ok = audit.invoices.pairs.len() == 4
        && audit.invoices.pairs.iter().all(|p| p.cosine >= 0.99);
    let crypto_ok = seal_ok && !tamper_ok;

    let all_ok = csv_ok && rls_ok && opt_ok && ring_ok && sat_ok && inv_ok && crypto_ok;
    let msg = format!(
        "FRAUD_BOOST_SELF_TEST|status={}|csv={}({})|rls={}(upd={})|opt={}(cap={:.1}%,fp={:.2}%,pruned={:.1}%)|rings_morton={}(k4={},pods={}/{},jump={})|hypersat={}(sat={},mus={}/{},min={})|inv={}(pairs={})|sha256_seal={}",
        if all_ok { "PASS" } else { "FAIL" },
        csv_ok, parsed.len(),
        rls_ok, audit.rls.online_updates,
        opt_ok, audit.opt.fraud_capture_pct, audit.opt.false_decline_rate, audit.opt.conic_prune_pct,
        ring_ok, audit.rings.k4_ring_found, audit.rings.pod_verified_ok, audit.rings.pod_edges, audit.rings.impossible_travel_hits.len(),
        sat_ok, audit.policies.verdict, conflict.mus_rules.len(), conflict.rules_checked, conflict.mus_verified_minimal,
        inv_ok, audit.invoices.pairs.len(),
        crypto_ok,
    );
    (all_ok, msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_casebook_csv_round_trip_and_minimal_headers() {
        let mut txns = demo_fraud_casebook();
        txns[0].description = "Online, \"high value\" order".to_string();
        let csv = export_sample_casebook_csv(&txns);
        let parsed = parse_casebook_csv(&csv).expect("round-trip CSV must succeed");
        assert_eq!(parsed.len(), txns.len());
        assert_eq!(parsed[0].description, "Online, \"high value\" order");

        let mini = "txn_id,account_id,amount_usd\nT1,A1,250.50\n";
        let mp = parse_casebook_csv(mini).expect("minimal CSV must succeed");
        assert_eq!(mp.len(), 1);
        assert_eq!(mp[0].txn_id, "T1");
    }

    #[test]
    fn test_rls_bierman_s3_geodesic_and_live_disposition_update() {
        let txns = demo_fraud_casebook();
        let r0 = score_transactions_rls_s3(&txns, &[]);
        let r1 = score_transactions_rls_s3(&txns, &[("TXN-5001".to_string(), true), ("TXN-5002".to_string(), false)]);
        assert_eq!(r1.feedback_applied, 2);
        assert_eq!(r1.online_updates, r0.online_updates + 2);
        assert!(r1.final_weights != r0.final_weights);
    }

    #[test]
    fn test_swar21_pareto_conic_bnb_pruning_and_zcbf_fp_barrier() {
        let txns = demo_fraud_casebook();
        let rls = score_transactions_rls_s3(&txns, &[]);
        for pol in [FraudPolicy::BalancedOps, FraudPolicy::ZeroFalseDecline, FraudPolicy::HighSecurityAml, FraudPolicy::AuditForensics] {
            let opt = optimize_thresholds_pareto_zcbf(&txns, &rls, pol);
            assert!(opt.pareto_front_size > 0);
            assert!(opt.zcbf_h_after >= -1e-6, "policy={:?} h_after={}", pol, opt.zcbf_h_after);
            assert!(opt.fraud_capture_pct >= 75.0);
        }
    }

    #[test]
    fn test_chromasat_k4_mule_ring_proof_and_poly4_pods() {
        let txns = demo_fraud_casebook();
        let rm = analyze_rings_and_morton(&txns);
        assert_eq!(rm.full_graph_verdict, "UNSAT");
        assert!(rm.k4_ring_found);
        assert_eq!(rm.ring_accounts.len(), 4);
        assert!(rm.ring_exposure_usd > 15_000.0);
        assert_eq!(rm.pod_verdict, "COLORABLE");
        assert_eq!(rm.pod_verified_ok, rm.pod_edges);
        assert_eq!(rm.pod_conflicts, 0);
        assert_eq!(rm.pod_invalid, 0);
    }

    #[test]
    fn test_morton23_bijection_and_impossible_travel_detection() {
        let txns = demo_fraud_casebook();
        let rm = analyze_rings_and_morton(&txns);
        assert!(rm.morton_roundtrip_verified);
        assert!(rm.impossible_travel_hits.len() >= 3);
        assert!(!rm.burst_drop_zones.is_empty());
    }

    #[test]
    fn test_hypersat_policy_sat_and_mus_exact_minimality() {
        let txns = demo_fraud_casebook();
        let rls = score_transactions_rls_s3(&txns, &[]);
        let opt = optimize_thresholds_pareto_zcbf(&txns, &rls, FraudPolicy::BalancedOps);
        let ok = check_fraud_policies(&opt, false);
        assert_eq!(ok.verdict, "SAT");
        let bad = check_fraud_policies(&opt, true);
        assert_eq!(bad.verdict, "UNSAT");
        assert!(bad.mus_verified_minimal);
        assert!(!bad.mus_rules.is_empty() && bad.mus_rules.len() < bad.rules_checked);
    }

    #[test]
    fn test_baltrit64_duplicate_invoice_precision() {
        let txns = demo_fraud_casebook();
        let d = detect_duplicate_invoices(&txns);
        assert_eq!(d.pairs.len(), 4, "expected exact 4 duplicate fraud pairs (2 shell invoices + 2 mule bursts), got {:?}", d.pairs);
        assert!((d.total_duplicate_usd - 30_600.0).abs() < 1.0, "got {}", d.total_duplicate_usd);
        // Zero false positives on legitimate transactions
        for p in &d.pairs {
            assert!(!p.txn_a.starts_with("TXN-6") && !p.txn_b.starts_with("TXN-6"));
            assert!(p.cosine >= 0.99 && p.sign_conflicts == 0);
        }
    }

    #[test]
    fn test_sha256_evidence_seal_and_tamper_detection() {
        let (sealed, digest) = seal_evidence_report("Case FB-001: HARD_BLOCK $48,500");
        assert_eq!(digest.len(), 64);
        assert!(verify_sealed_report(&sealed).0);
        let tampered = sealed.replace("$48,500", "$485");
        assert!(!verify_sealed_report(&tampered).0);
    }

    #[test]
    fn test_fraud_boost_self_test_passes() {
        let (ok, msg) = run_self_test();
        assert!(ok, "self-test failed: {msg}");
    }

    #[test]
    fn test_csv_utf8_and_k4_ring_hashmap_detector() {
        let row = parse_csv_line("\"José Café\",\"Müller GmbH\",\"a, \"\"b\"\"\"");
        assert_eq!(row, vec!["José Café", "Müller GmbH", "a, \"b\""]);

        let txns = demo_fraud_casebook();
        let rings = analyze_rings_and_morton(&txns);
        assert_eq!(rings.ring_accounts.len(), 4, "expected K4 ring of 4 mule accounts, got {:?}", rings.ring_accounts);
        assert_eq!(rings.pod_verified_ok, rings.pod_edges);
        assert_eq!(rings.pod_conflicts, 0);
    }
}
