//! Authenticated compressed capture container (`HWS1`):
//! 32-way parallel chunked rANS (`PZR1`) on E-cores + `AES-256-CTR` + `CW-GF128 MAC`
//! (`PCLMULQDQ` hardware-accelerated on Alder Lake).

use std::fs;
use std::path::{Path, PathBuf};

use stackc::ecstatica_core::ParallelPool;
use stackc::ptz_parallel_rans::{decode_parallel_rans_32way, encode_parallel_rans_32way};
use stackc_hyperwin::hyperwin_itsec::{
    aes256_ctr_xor, cw_gf128_mac, cw_gf128_verify, generate_its_random_bytes, secure_zeroize,
};

use crate::hyperwin_bridge::scheduler::hw_sched_info;

pub const HWS1_MAGIC: [u8; 4] = *b"HWS1";
const HWS1_HEADER_LEN: usize = 4 + 4 + 4 + 12 + 16; // 40 bytes

#[derive(Clone, Debug)]
pub struct SealReport {
    pub raw_bytes: usize,
    pub comp_bytes: usize,
    pub sealed_bytes: usize,
    pub ratio: f64,
    pub out_path: PathBuf,
    pub key_path: PathBuf,
}

fn ecore_pool() -> ParallelPool {
    let e_mask = hw_sched_info().e_mask as u64;
    ParallelPool::new_with_affinity(Some(4), e_mask)
}

#[must_use]
pub fn seal_capture_bytes(
    raw: &[u8],
    key: &[u8; 32],
    mac_r: &[u8; 16],
    mac_s: &[u8; 16],
    nonce: &[u8; 12],
) -> Vec<u8> {
    let pool = ecore_pool();
    let mut payload = encode_parallel_rans_32way(raw, &pool);
    let comp_len = payload.len();

    aes256_ctr_xor(key, nonce, &mut payload);

    let mut aad = [0u8; 24];
    aad[0..4].copy_from_slice(&HWS1_MAGIC);
    aad[4..8].copy_from_slice(&(raw.len() as u32).to_le_bytes());
    aad[8..12].copy_from_slice(&(comp_len as u32).to_le_bytes());
    aad[12..24].copy_from_slice(nonce);

    let tag = cw_gf128_mac(mac_r, mac_s, &aad, &payload);

    let mut out = Vec::with_capacity(HWS1_HEADER_LEN + payload.len());
    out.extend_from_slice(&aad);
    out.extend_from_slice(&tag);
    out.extend_from_slice(&payload);
    out
}

pub fn open_capture_bytes(
    sealed: &[u8],
    key: &[u8; 32],
    mac_r: &[u8; 16],
    mac_s: &[u8; 16],
) -> Result<Vec<u8>, String> {
    if sealed.len() < HWS1_HEADER_LEN {
        return Err("HWS1 container too short".to_string());
    }
    if sealed[0..4] != HWS1_MAGIC {
        return Err("invalid HWS1 magic header".to_string());
    }
    let raw_len = u32::from_le_bytes([sealed[4], sealed[5], sealed[6], sealed[7]]) as usize;
    let comp_len = u32::from_le_bytes([sealed[8], sealed[9], sealed[10], sealed[11]]) as usize;
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&sealed[12..24]);
    let mut tag = [0u8; 16];
    tag.copy_from_slice(&sealed[24..40]);

    let aad = &sealed[0..24];
    let ct = &sealed[40..];
    if ct.len() != comp_len {
        return Err(format!(
            "HWS1 length mismatch: expected {comp_len}, got {}",
            ct.len()
        ));
    }
    if !cw_gf128_verify(mac_r, mac_s, aad, ct, &tag) {
        return Err("HWS1 CW-GF128 authentication failed (tampered or wrong key)".to_string());
    }

    let mut buf = ct.to_vec();
    aes256_ctr_xor(key, &nonce, &mut buf);
    let pool = ecore_pool();
    let decoded = decode_parallel_rans_32way(&buf, &pool)?;
    if decoded.len() != raw_len {
        return Err(format!(
            "HWS1 decoded size mismatch: expected {raw_len}, got {}",
            decoded.len()
        ));
    }
    Ok(decoded)
}

/// Compresses and seals `input_path` into `<input>.hws` + `<input>.hws.key`,
/// verifies the full authenticated roundtrip, and zeroizes key material in memory.
pub fn seal_file_to_hws(input_path: &Path) -> Result<SealReport, String> {
    let raw = fs::read(input_path).map_err(|e| format!("read failed: {e}"))?;
    let secret = generate_its_random_bytes(76)?;
    let sb = secret.as_slice();
    if sb.len() < 76 {
        return Err("TRNG returned insufficient key bytes".to_string());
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
    let verified = open_capture_bytes(&sealed, &key, &mac_r, &mac_s)?;
    if verified.len() != raw.len() || verified != raw {
        secure_zeroize(&mut key);
        secure_zeroize(&mut mac_r);
        secure_zeroize(&mut mac_s);
        secure_zeroize(&mut nonce);
        return Err("HWS1 roundtrip verification mismatch".to_string());
    }

    let out_path = PathBuf::from(format!("{}.hws", input_path.display()));
    let key_path = PathBuf::from(format!("{}.hws.key", input_path.display()));
    let mut key_bundle = [0u8; 64];
    key_bundle[0..32].copy_from_slice(&key);
    key_bundle[32..48].copy_from_slice(&mac_r);
    key_bundle[48..64].copy_from_slice(&mac_s);

    fs::write(&out_path, &sealed).map_err(|e| format!("write .hws failed: {e}"))?;
    fs::write(&key_path, key_bundle).map_err(|e| format!("write .hws.key failed: {e}"))?;

    secure_zeroize(&mut key_bundle);
    secure_zeroize(&mut key);
    secure_zeroize(&mut mac_r);
    secure_zeroize(&mut mac_s);
    secure_zeroize(&mut nonce);

    let comp_bytes = sealed.len().saturating_sub(HWS1_HEADER_LEN);
    #[allow(clippy::cast_precision_loss)]
    let ratio = if sealed.is_empty() {
        1.0
    } else {
        raw.len() as f64 / sealed.len() as f64
    };
    Ok(SealReport {
        raw_bytes: raw.len(),
        comp_bytes,
        sealed_bytes: sealed.len(),
        ratio,
        out_path,
        key_path,
    })
}
