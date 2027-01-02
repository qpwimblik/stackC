//! HyperWin Governor Phase 2 Leaf: Polymorphic Honeyfile Canaries, RFC 5452 Hardened DNS,
//! Moving-Target Scan Jitter, Stochastic TOCTOU Authenticode Cache, and TCP Beacon/Port-Scan Detector.
//!
//! Pure Rust `std`-only, zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.
//! Acyclic leaf inside `stackc-hyperwin` (`fan_out = 0` inside `stackc-hyperwin`).

use std::collections::HashMap;
use std::fs;
use std::net::{IpAddr, SocketAddr};
use std::path::Path;

use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::sae::sc_sae_rt::sha256_bytes;
use stackc_lm::deep_mem_lsh::{CountMinSketch4x256, FastBloomFilter, HyperLogLog64};

#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[inline]
fn fnv64_key(exe_path: &str, file_len: u64, mtime_ns: u128) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in exe_path.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= file_len.rotate_left(17);
    h ^= (mtime_ns as u64).rotate_left(31);
    h ^= ((mtime_ns >> 64) as u64).rotate_left(7);
    h
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn parse_hex_32(s: &str) -> Option<[u8; 32]> {
    let t = s.trim();
    if t.len() != 64 {
        return None;
    }
    let bytes = t.as_bytes();
    let nib = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (nib(bytes[i * 2])? << 4) | nib(bytes[i * 2 + 1])?;
    }
    Some(out)
}

fn keyed_mac_canary(key: &[u8; 32], fname: &str, body: &[u8]) -> [u8; 32] {
    let mut msg = Vec::with_capacity(32 + fname.len() + 1 + body.len());
    msg.extend_from_slice(key);
    msg.extend_from_slice(fname.as_bytes());
    msg.push(0x00);
    msg.extend_from_slice(body);
    sha256_bytes(&msg)
}

// ============================================================================
// 1. Polymorphic Keyed-MAC Honeyfile Canaries
// ============================================================================

#[derive(Clone, Debug)]
pub struct PolyCanaryResult {
    pub armed: bool,
    pub intact: bool,
    pub file_count: usize,
    pub detail: String,
}

/// Arms or verifies machine-unique polymorphic honeyfile decoys sealed with keyed SHA-256 MACs.
pub fn arm_or_verify_polymorphic_canaries(
    canary_dir: &Path,
    arm_if_missing: bool,
) -> PolyCanaryResult {
    let manifest_path = canary_dir.join("poly_manifest.dat");
    if !manifest_path.is_file() {
        if !arm_if_missing {
            return PolyCanaryResult {
                armed: false,
                intact: true,
                file_count: 0,
                detail: "poly=unarmed".to_string(),
            };
        }
        if fs::create_dir_all(canary_dir).is_err() {
            return PolyCanaryResult {
                armed: false,
                intact: false,
                file_count: 0,
                detail: "poly=mkdir_err".to_string(),
            };
        }
        let mut stream = DeepEntropyStream::from_hw_lhl("hw_poly_canary");
        let mut key = [0u8; 32];
        stream.fill_bytes(&mut key);
        let mut id1 = [0u8; 2];
        let mut id2 = [0u8; 2];
        stream.fill_bytes(&mut id1);
        stream.fill_bytes(&mut id2);
        let name1 = format!("Q4_Budget_{}.txt", bytes_to_hex(&id1));
        let name2 = format!("Project_Notes_{}.dat", bytes_to_hex(&id2));
        let mut nonce1 = [0u8; 16];
        let mut nonce2 = [0u8; 16];
        stream.fill_bytes(&mut nonce1);
        stream.fill_bytes(&mut nonce2);
        let body1 = format!(
            "Quarterly planning summary — internal reference {}.\nRevenue target confirmed.\n",
            bytes_to_hex(&nonce1)
        );
        let body2 = format!(
            "Project notes and architecture checklist — rev {}.\nAll milestones aligned.\n",
            bytes_to_hex(&nonce2)
        );
        let mac1 = keyed_mac_canary(&key, &name1, body1.as_bytes());
        let mac2 = keyed_mac_canary(&key, &name2, body2.as_bytes());
        if fs::write(canary_dir.join(&name1), body1.as_bytes()).is_err()
            || fs::write(canary_dir.join(&name2), body2.as_bytes()).is_err()
        {
            return PolyCanaryResult {
                armed: false,
                intact: false,
                file_count: 0,
                detail: "poly=write_err".to_string(),
            };
        }
        let manifest = format!(
            "HWPC1|{}\n{}|{}\n{}|{}\n",
            bytes_to_hex(&key),
            name1,
            bytes_to_hex(&mac1),
            name2,
            bytes_to_hex(&mac2)
        );
        if fs::write(&manifest_path, manifest.as_bytes()).is_err() {
            return PolyCanaryResult {
                armed: false,
                intact: false,
                file_count: 0,
                detail: "poly=manifest_err".to_string(),
            };
        }
        return PolyCanaryResult {
            armed: true,
            intact: true,
            file_count: 2,
            detail: "poly=ARMED(2)".to_string(),
        };
    }

    let Ok(raw) = fs::read_to_string(&manifest_path) else {
        return PolyCanaryResult {
            armed: true,
            intact: false,
            file_count: 0,
            detail: "poly=MANIFEST_UNREADABLE".to_string(),
        };
    };
    let mut lines = raw.lines();
    let Some(key_hex) = lines.next().and_then(|l| l.trim().strip_prefix("HWPC1|")) else {
        return PolyCanaryResult {
            armed: true,
            intact: false,
            file_count: 0,
            detail: "poly=MANIFEST_CORRUPT".to_string(),
        };
    };
    let Some(key) = parse_hex_32(key_hex) else {
        return PolyCanaryResult {
            armed: true,
            intact: false,
            file_count: 0,
            detail: "poly=KEY_CORRUPT".to_string(),
        };
    };

    let mut checked = 0usize;
    let mut intact = true;
    for line in lines {
        let Some((fname, mac_hex)) = line.trim().split_once('|') else { continue };
        let Some(expected_mac) = parse_hex_32(mac_hex) else {
            intact = false;
            continue;
        };
        checked += 1;
        let Ok(body) = fs::read(canary_dir.join(fname)) else {
            intact = false;
            continue;
        };
        let actual_mac = keyed_mac_canary(&key, fname, &body);
        if !ct_eq_32(&actual_mac, &expected_mac) {
            intact = false;
        }
    }
    if checked == 0 {
        intact = false;
    }
    PolyCanaryResult {
        armed: true,
        intact,
        file_count: checked,
        detail: if intact {
            format!("poly=INTACT({})", checked)
        } else {
            format!("poly=TAMPERED({})", checked)
        },
    }
}

// ============================================================================
// 2. RFC 5452 Hardened DNS Query Builder & Reply Validator
// ============================================================================

/// Builds an RFC 1035 DNS A query for `example.com` with an LHL-random TXID
/// and 0x20 mixed-case QNAME randomization (RFC 5452 / Kaminsky defense).
pub fn build_hardened_dns_query(stream: &mut DeepEntropyStream) -> (u16, [u8; 29]) {
    let txid = (stream.next_u64() & 0xFFFF) as u16;
    let mut pkt = [0u8; 29];
    pkt[0] = (txid >> 8) as u8;
    pkt[1] = txid as u8;
    pkt[2] = 0x01; // RD=1
    pkt[5] = 0x01; // QDCOUNT=1
    pkt[12] = 7;
    let mut mask = stream.next_u64();
    for (i, &b) in b"example".iter().enumerate() {
        let flip = ((mask & 1) as u8) << 5;
        mask >>= 1;
        pkt[13 + i] = b ^ flip;
    }
    pkt[20] = 3;
    for (i, &b) in b"com".iter().enumerate() {
        let flip = ((mask & 1) as u8) << 5;
        mask >>= 1;
        pkt[21 + i] = b ^ flip;
    }
    pkt[24] = 0;
    pkt[26] = 1; // QTYPE = A
    pkt[28] = 1; // QCLASS = IN
    (txid, pkt)
}

/// Validates a DNS reply for minimum size, `QR == 1`, exact TXID, and source IP match.
/// Returns `(valid, spoof_suspected)`.
pub fn validate_dns_reply(
    resp: &[u8],
    expected_txid: u16,
    expected_ip: IpAddr,
    actual_from: SocketAddr,
) -> (bool, bool) {
    if resp.len() < 12 {
        return (false, false);
    }
    let rx_txid = u16::from_be_bytes([resp[0], resp[1]]);
    let is_response = (resp[2] & 0x80) != 0;
    let ip_match = actual_from.ip() == expected_ip;
    if rx_txid != expected_txid || !ip_match || !is_response {
        return (false, true);
    }
    (true, false)
}

/// Returns a random inter-probe DNS jitter delay in `2..=10` ms.
pub fn dns_probe_jitter_ms(stream: &mut DeepEntropyStream) -> u64 {
    2 + (stream.next_usize(9) as u64)
}

// ============================================================================
// 3. Moving-Target Jitter & Bloom Stochastic TOCTOU Authenticode Cache
// ============================================================================

/// Applies bounded `±25%` LHL jitter to a background security scan interval.
pub fn jittered_scan_interval_ms(base_ms: u64, stream: &mut DeepEntropyStream) -> u64 {
    if base_ms < 20 {
        return base_ms;
    }
    let factor = 0.75 + 0.50 * stream.next_f64_unit();
    ((base_ms as f64) * factor).round().max(1.0) as u64
}

pub struct AuthenticodeTrustCache {
    bloom: FastBloomFilter,
    map: HashMap<u64, u8>,
}

impl Default for AuthenticodeTrustCache {
    fn default() -> Self {
        Self::new()
    }
}

impl AuthenticodeTrustCache {
    pub fn new() -> Self {
        Self {
            bloom: FastBloomFilter::new_kib(8),
            map: HashMap::new(),
        }
    }

    /// Looks up cached trust code; forces stochastic re-verification ~5% of the time (TOCTOU guard).
    pub fn lookup(
        &self,
        exe_path: &str,
        file_len: u64,
        mtime_ns: u128,
        stream: &mut DeepEntropyStream,
    ) -> Option<u8> {
        let key = fnv64_key(exe_path, file_len, mtime_ns);
        if !self.bloom.contains_u64(key) {
            return None;
        }
        let val = self.map.get(&key).copied()?;
        if stream.next_f64_unit() < 0.05 {
            None
        } else {
            Some(val)
        }
    }

    pub fn insert(&mut self, exe_path: &str, file_len: u64, mtime_ns: u128, trust_code: u8) {
        if self.map.len() >= 1024 {
            self.map.clear();
            self.bloom.clear();
        }
        let key = fnv64_key(exe_path, file_len, mtime_ns);
        self.bloom.insert_u64(key);
        self.map.insert(key, trust_code);
    }
}

// ============================================================================
// 4. L1 Count-Min + HLL64 Outbound TCP Beacon & Port-Scan Detector
// ============================================================================

pub struct TcpBeaconDetector {
    flow_cms: CountMinSketch4x256,
    port_hll: HashMap<u32, HyperLogLog64>,
    last_seen: HashMap<u64, (u64, u32, f64, f64)>, // (last_ts, intervals, ema_dt, ema_var)
}

impl Default for TcpBeaconDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl TcpBeaconDetector {
    pub fn new() -> Self {
        Self {
            flow_cms: CountMinSketch4x256::new(),
            port_hll: HashMap::new(),
            last_seen: HashMap::new(),
        }
    }

    /// Observes an outbound flow; returns `Some("PORT_SCAN_HLL")` or `Some("PERIODIC_C2_BEACON")`.
    pub fn observe_flow(
        &mut self,
        pid: u32,
        remote_ip: &str,
        remote_port: u16,
        now_s: u64,
    ) -> Option<&'static str> {
        let mut fk = 0xcbf2_9ce4_8422_2325_u64 ^ (pid as u64);
        for &b in remote_ip.as_bytes() {
            fk ^= b as u64;
            fk = fk.wrapping_mul(0x0100_0000_01b3);
        }
        self.flow_cms.increment(fk);

        if self.port_hll.len() >= 256 && !self.port_hll.contains_key(&pid) {
            self.port_hll.clear();
        }
        let hll = self.port_hll.entry(pid).or_default();
        hll.add(remote_port as u64);
        if hll.estimate_cardinality() >= 24.0 {
            return Some("PORT_SCAN_HLL");
        }

        if self.last_seen.len() >= 1024 && !self.last_seen.contains_key(&fk) {
            self.last_seen.clear();
        }
        let ent = self.last_seen.entry(fk).or_insert((now_s, 0, 0.0, 0.0));
        if now_s > ent.0 {
            let dt = (now_s - ent.0) as f64;
            ent.0 = now_s;
            if ent.1 == 0 {
                ent.2 = dt;
                ent.3 = 0.0;
            } else {
                let diff = dt - ent.2;
                ent.2 = 0.70 * ent.2 + 0.30 * dt;
                ent.3 = 0.70 * ent.3 + 0.30 * (diff * diff);
            }
            ent.1 = ent.1.saturating_add(1);
            if ent.1 >= 4 && ent.2 >= 3.0 {
                let cv = ent.3.max(0.0).sqrt() / ent.2;
                if cv < 0.15 {
                    return Some("PERIODIC_C2_BEACON");
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;

    #[test]
    fn polymorphic_canaries_arm_verify_and_detect_tamper() {
        let dir = std::env::temp_dir().join(format!("hw_poly_canary_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let unarmed = arm_or_verify_polymorphic_canaries(&dir, false);
        assert!(!unarmed.armed && unarmed.intact);

        let armed = arm_or_verify_polymorphic_canaries(&dir, true);
        assert!(armed.armed && armed.intact && armed.file_count == 2);

        let ok = arm_or_verify_polymorphic_canaries(&dir, false);
        assert!(ok.armed && ok.intact);

        // Tamper one decoy file.
        for ent in fs::read_dir(&dir).unwrap().flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) == Some("txt") {
                fs::write(&p, b"ENCRYPTED_PAYLOAD").unwrap();
            }
        }
        let tampered = arm_or_verify_polymorphic_canaries(&dir, false);
        assert!(tampered.armed && !tampered.intact);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hardened_dns_randomizes_txid_qname_and_rejects_spoof() {
        let mut stream = DeepEntropyStream::from_seed_bytes([0x44; 32], "dns_t", false);
        let (tx1, p1) = build_hardened_dns_query(&mut stream);
        let (tx2, p2) = build_hardened_dns_query(&mut stream);
        assert_ne!(tx1, tx2);
        assert_ne!(&p1[13..20], &p2[13..20]);
        assert!(p1[13..20].eq_ignore_ascii_case(b"example"));

        let target_ip = IpAddr::V4(Ipv4Addr::new(1, 1, 1, 1));
        let mut resp = [0u8; 29];
        resp[0] = (tx1 >> 8) as u8;
        resp[1] = tx1 as u8;
        resp[2] = 0x81; // QR=1
        assert_eq!(validate_dns_reply(&resp, tx1, target_ip, SocketAddr::new(target_ip, 53)), (true, false));
        assert_eq!(validate_dns_reply(&resp, tx2, target_ip, SocketAddr::new(target_ip, 53)), (false, true));
        let wrong_ip = IpAddr::V4(Ipv4Addr::new(9, 9, 9, 9));
        assert_eq!(validate_dns_reply(&resp, tx1, target_ip, SocketAddr::new(wrong_ip, 53)), (false, true));
    }

    #[test]
    fn auth_cache_and_tcp_beacon_detector() {
        let mut stream = DeepEntropyStream::from_seed_bytes([0x71; 32], "auth_t", false);
        let mut cache = AuthenticodeTrustCache::new();
        cache.insert("C:\\app.exe", 4096, 1234, 1);
        let mut hits = 0usize;
        for _ in 0..100 {
            if cache.lookup("C:\\app.exe", 4096, 1234, &mut stream) == Some(1) {
                hits += 1;
            }
        }
        assert!((80..=99).contains(&hits), "expected ~95% hit rate, got {}", hits);
        assert_eq!(cache.lookup("C:\\app.exe", 4096, 9999, &mut stream), None);

        let mut det = TcpBeaconDetector::new();
        let mut scan_flag = None;
        for port in 1..=60u16 {
            if let Some(tag) = det.observe_flow(777, "198.51.100.1", port, 100) {
                scan_flag = Some(tag);
                break;
            }
        }
        assert_eq!(scan_flag, Some("PORT_SCAN_HLL"));

        let mut beacon_flag = None;
        for i in 0..8u64 {
            if let Some(tag) = det.observe_flow(888, "203.0.113.5", 443, 1000 + i * 10) {
                beacon_flag = Some(tag);
                break;
            }
        }
        assert_eq!(beacon_flag, Some("PERIODIC_C2_BEACON"));
    }
}
