//! HyperWin Governor 2.1 Security Shield Engine (Windows 11 Defense-in-Depth).
//!
//! Pure Rust `std` + Win32 user-mode FFI (`advapi32`, `iphlpapi`, `user32`, dynamic `wintrust.dll`).
//! Zero kernel drivers, zero DLL injection, zero `.unwrap()` outside tests, zero Defender tampering.
//!
//! Capabilities:
//! 1. `HyperSAT` CDCL Formal Security Posture Verifier (Defender, Firewall x3, HVCI, UAC, SmartScreen, SMB1, hosts)
//! 2. Process Masquerade, Dropper-Path, Idle Miner & Offline Authenticode `WinVerifyTrust` Radar
//! 3. `BalTrit64` + FNV-64 Persistence & Startup Baseline Diff (`Run`/`RunOnce`/Startup/`IFEO`)
//! 4. Per-Process External TCP Connection Monitor (`GetExtendedTcpTable`) + Reversible Firewall Block
//! 5. Wi-Fi BSSID / WPA3-WPA2 Encryption Downgrade & Evil-Twin Guard
//! 6. Zero-Kernel Canary Ransomware Early Warning + Safe Clipboard Clear

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use stackc::altbt_swar::baltrit64_text_signature;
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::hypersat::solve_text;
use stackc::netshield_boost_core::{
    audit_windows_net_posture, check_network_policies, format_ddos_report, format_policy_report,
    format_posture_report, format_timing_report, simulate_ddos_defense, simulate_timing_defense,
};
use crate::hyperwin_core::{is_protected_os_process, ProcessClass, ProcessSnapshot};
use crate::hyperwin_net_gpu::WifiNetTelemetry;
use crate::hyperwin_sec_lhl::{
    arm_or_verify_polymorphic_canaries, AuthenticodeTrustCache, TcpBeaconDetector,
};
pub use crate::hyperdroid_bridge::*;
pub use crate::hyperwin_itsec::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryTrustLevel {
    SignedValid,
    Unsigned,
    InvalidOrUntrusted,
    Unknown,
}

impl BinaryTrustLevel {
    pub fn trust_label(self) -> &'static str {
        match self {
            Self::SignedValid => "SIGNED",
            Self::Unsigned => "UNSIGNED",
            Self::InvalidOrUntrusted => "UNTRUSTED",
            Self::Unknown => "UNKNOWN",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SecurityPostureItem {
    pub id: String,
    pub label: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Clone, Debug, Default)]
pub struct SecurityPostureReport {
    pub items: Vec<SecurityPostureItem>,
    pub passed_count: usize,
    pub total_count: usize,
    pub hypersat_sat: bool,
    pub unsat_summary: String,
    pub hosts_redirects: usize,
}

#[derive(Clone, Debug)]
pub struct ProcessSecurityAlert {
    pub pid: u32,
    pub name: String,
    pub exe_path: String,
    pub severity: String,
    pub reason: String,
    pub trust: BinaryTrustLevel,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersistenceEntry {
    pub source: String,
    pub name: String,
    pub command: String,
    pub sig_hex: String,
}

#[derive(Clone, Debug, Default)]
pub struct PersistenceDiffReport {
    pub entries: Vec<PersistenceEntry>,
    pub added: Vec<PersistenceEntry>,
    pub removed: Vec<String>,
    pub ifeo_hijacks: Vec<String>,
    pub baseline_exists: bool,
}

#[derive(Clone, Debug)]
pub struct OutboundTcpConn {
    pub pid: u32,
    pub proc_name: String,
    pub exe_path: String,
    pub remote_ip: String,
    pub remote_port: u16,
    pub state_label: String,
    pub suspicious: bool,
    pub reason: String,
}

#[derive(Clone, Debug, Default)]
pub struct WifiTrustReport {
    pub trusted: bool,
    pub warning: bool,
    pub detail: String,
    pub trusted_count: usize,
}

#[derive(Clone, Debug, Default)]
pub struct CanaryWatchReport {
    pub armed: bool,
    pub intact: bool,
    pub entropy_bits: f64,
    pub detail: String,
}

#[derive(Clone, Debug, Default)]
pub struct NetShieldPostureSummary {
    pub score: u32,
    pub max_score: u32,
    pub rng_passed: usize,
    pub rng_total: usize,
    pub auto_doh_ok: bool,
    pub syn_protect_ok: bool,
    pub tcp_ts_privacy_ok: bool,
}

#[derive(Clone, Debug, Default)]
pub struct SecurityShieldSnapshot {
    pub posture: SecurityPostureReport,
    pub process_alerts: Vec<ProcessSecurityAlert>,
    pub persistence: PersistenceDiffReport,
    pub outbound_tcp: Vec<OutboundTcpConn>,
    pub wifi_trust: WifiTrustReport,
    pub canary: CanaryWatchReport,
    pub netshield: NetShieldPostureSummary,
    pub masquerade_count: usize,
    pub suspect_tcp_count: usize,
}

fn fnv64_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

pub fn count_hosts_file_redirects(raw: &str) -> usize {
    let mut count = 0usize;
    for line in raw.lines() {
        let stripped = line.split('#').next().unwrap_or("").trim();
        if stripped.is_empty() {
            continue;
        }
        let mut parts = stripped.split_whitespace();
        let Some(ip) = parts.next() else {
            continue;
        };
        let Some(host) = parts.next() else {
            continue;
        };
        let hl = host.to_ascii_lowercase();
        if hl == "localhost"
            || hl == "localhost.localdomain"
            || hl == "broadcasthost"
        {
            continue;
        }
        if ip != "127.0.0.1" && ip != "0.0.0.0" && ip != "::1" {
            count += 1;
        } else if !hl.starts_with("localhost") {
            // Flag non-standard loopback redirects (skip localhost aliases)
            count += 1;
        }
    }
    count
}

pub fn compute_byte_entropy(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let n = data.len() as f64;
    let mut ent = 0.0_f64;
    for c in counts {
        if c > 0 {
            let p = (c as f64) / n;
            ent -= p * p.log2();
        }
    }
    ent
}

fn system_root_lower() -> String {
    std::env::var("SystemRoot")
        .or_else(|_| std::env::var("WINDIR"))
        .unwrap_or_else(|_| "C:\\Windows".to_string())
        .trim_end_matches('\\')
        .to_ascii_lowercase()
}

pub fn detect_masquerade_or_dropper(name: &str, exe_path: &str) -> Option<(&'static str, &'static str)> {
    let low_name = name.trim().to_ascii_lowercase();
    let stem = low_name.strip_suffix(".exe").unwrap_or(&low_name);
    let path_low = exe_path.trim().to_ascii_lowercase();
    if path_low.is_empty() {
        return None;
    }
    let is_win_sys_name = matches!(
        stem,
        "svchost"
            | "lsass"
            | "csrss"
            | "services"
            | "smss"
            | "wininit"
            | "winlogon"
            | "dwm"
            | "explorer"
            | "taskhostw"
            | "conhost"
            | "audiodg"
            | "ctfmon"
            | "sihost"
            | "dllhost"
            | "spoolsv"
            | "lsaiso"
            | "runtimebroker"
            | "smartscreen"
            | "wmiprvse"
            | "werfault"
            | "fontdrvhost"
            | "searchindexer"
            | "securityhealthservice"
            | "taskmgr"
    );
    if is_win_sys_name {
        let sr = system_root_lower();
        let sys32 = format!("{sr}\\system32\\");
        let syswow = format!("{sr}\\syswow64\\");
        let valid_dir = path_low.starts_with(&sys32)
            || path_low.starts_with(&syswow)
            || (stem == "explorer" && path_low == format!("{sr}\\explorer.exe"));
        if !valid_dir {
            return Some(("HIGH", "SYSTEM_MASQUERADE"));
        }
    }
    if path_low.contains("\\appdata\\local\\temp\\")
        || path_low.contains("\\appdata\\roaming\\")
        || path_low.contains("\\windows\\temp\\")
        || path_low.contains("\\windows\\tasks\\")
        || path_low.contains("\\perflogs\\")
        || path_low.contains("\\$recycle.bin\\")
        || path_low.contains("\\downloads\\")
        || path_low.contains("\\users\\public\\")
    {
        return Some(("WATCH", "TEMP_OR_DOWNLOAD_EXEC"));
    }
    None
}

pub fn is_lolbin_process_name(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    let stem = low.strip_suffix(".exe").unwrap_or(&low);
    matches!(
        stem,
        "powershell"
            | "pwsh"
            | "cmd"
            | "wscript"
            | "cscript"
            | "mshta"
            | "certutil"
            | "bitsadmin"
            | "regsvr32"
            | "rundll32"
            | "installutil"
    )
}

pub fn evaluate_security_posture_hypersat(mut items: Vec<SecurityPostureItem>, hosts_redirects: usize) -> SecurityPostureReport {
    let total_count = items.len();
    let passed_count = items.iter().filter(|x| x.passed).count();

    // Formulate security posture invariants as DIMACS 3-SAT:
    // Clause 1..N require each security invariant variable i to hold (+i 0), paired with observed polarity.
    let mut failing = Vec::new();
    let n_vars = total_count.max(1);
    let mut cnf = format!("p cnf {} {}\n", n_vars, n_vars * 2);
    for (idx, it) in items.iter().enumerate() {
        let var = idx + 1;
        cnf.push_str(&format!("{} 0\n", var));
        if it.passed {
            cnf.push_str(&format!("{} 0\n", var));
        } else {
            cnf.push_str(&format!("-{} 0\n", var));
            failing.push(it.id.clone());
        }
    }
    if items.is_empty() {
        cnf.push_str("1 0\n-1 0\n");
        failing.push("no_checks".to_string());
    }
    let sat_res = solve_text(&cnf, "cdcl", false);
    let hypersat_sat = sat_res.verdict == "SAT" && sat_res.ok && hosts_redirects <= 64;
    if hosts_redirects > 64 {
        failing.push(format!("hosts_redirects({})", hosts_redirects));
    }
    let unsat_summary = if hypersat_sat {
        format!("HyperSAT PASS ({}/{} security invariants verified)", passed_count, total_count)
    } else {
        format!("UNSAT CORE: [{}]", failing.join(", "))
    };
    items.shrink_to_fit();
    SecurityPostureReport {
        items,
        passed_count,
        total_count,
        hypersat_sat,
        unsat_summary,
        hosts_redirects,
    }
}

pub fn evaluate_wifi_trust_against_records(
    wifi: &WifiNetTelemetry,
    records: &[(String, String, String)],
) -> WifiTrustReport {
    if !wifi.connected || wifi.ssid.is_empty() {
        return WifiTrustReport {
            trusted: true,
            warning: false,
            detail: "Ethernet / Wi-Fi Disconnected (Safe)".to_string(),
            trusted_count: records.len(),
        };
    }
    let auth_up = wifi.wifi_auth_label.to_ascii_uppercase();
    let ciph_up = wifi.wifi_cipher_label.to_ascii_uppercase();
    if !wifi.wifi_encrypted
        || auth_up == "OPEN"
        || ciph_up == "NONE"
        || ciph_up.contains("WEP")
        || ciph_up == "TKIP"
    {
        return WifiTrustReport {
            trusted: false,
            warning: true,
            detail: format!(
                "WEAK/OPEN WIFI WARN: {} ({} / {})",
                wifi.ssid, wifi.wifi_auth_label, wifi.wifi_cipher_label
            ),
            trusted_count: records.len(),
        };
    }

    let matching: Vec<_> = records
        .iter()
        .filter(|(s, _, _)| s.eq_ignore_ascii_case(&wifi.ssid))
        .collect();
    if matching.is_empty() {
        return WifiTrustReport {
            trusted: false,
            warning: false,
            detail: format!(
                "UNPINNED WIFI: {} [{} | {}] ({})",
                wifi.ssid, wifi.wifi_auth_label, wifi.wifi_cipher_label, wifi.bssid
            ),
            trusted_count: records.len(),
        };
    }
    let bssid_match = matching
        .iter()
        .any(|(_, b, _)| b.eq_ignore_ascii_case(&wifi.bssid));
    if !bssid_match && !wifi.bssid.is_empty() {
        return WifiTrustReport {
            trusted: false,
            warning: true,
            detail: format!(
                "EVIL-TWIN BSSID MISMATCH: {} seen on {}",
                wifi.ssid, wifi.bssid
            ),
            trusted_count: records.len(),
        };
    }
    let auth_downgrade = matching
        .iter()
        .any(|(_, b, a)| b.eq_ignore_ascii_case(&wifi.bssid) && a.contains("WPA3") && !auth_up.contains("WPA3"));
    if auth_downgrade {
        return WifiTrustReport {
            trusted: false,
            warning: true,
            detail: format!("WPA3 -> {} DOWNGRADE DETECTED on {}", auth_up, wifi.ssid),
            trusted_count: records.len(),
        };
    }
    WifiTrustReport {
        trusted: true,
        warning: false,
        detail: format!(
            "TRUSTED AP: {} [{} / {}] {}",
            wifi.ssid, wifi.wifi_auth_label, wifi.wifi_cipher_label, wifi.bssid
        ),
        trusted_count: records.len(),
    }
}

#[cfg(windows)]
mod win32_sec {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::process::CommandExt;

    pub type HANDLE = *mut c_void;
    pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const HKEY_CURRENT_USER: HANDLE = 0x8000_0001u32 as usize as HANDLE;
    const HKEY_LOCAL_MACHINE: HANDLE = 0x8000_0002u32 as usize as HANDLE;
    const KEY_READ: u32 = 0x0002_0019;
    const REG_SZ: u32 = 1;
    const REG_EXPAND_SZ: u32 = 2;

    const AF_INET: u32 = 2;
    const AF_INET6: u32 = 23;
    const TCP_TABLE_OWNER_PID_ALL: u32 = 5;

    const WTD_UI_NONE: u32 = 2;
    const WTD_REVOKE_NONE: u32 = 0;
    const WTD_CHOICE_FILE: u32 = 1;
    const WTD_STATEACTION_VERIFY: u32 = 1;
    const WTD_STATEACTION_CLOSE: u32 = 2;
    const WTD_REVOCATION_CHECK_NONE: u32 = 0x0000_0010;
    const WTD_CACHE_ONLY_URL_RETRIEVAL: u32 = 0x0000_1000;
    const TRUST_E_NOSIGNATURE: i32 = -2146762496; // 0x800B_0100

    #[repr(C)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    #[repr(C)]
    struct WintrustFileInfo {
        cb_struct: u32,
        pcwsz_file_path: *const u16,
        h_file: HANDLE,
        pg_known_subject: *const c_void,
    }

    #[repr(C)]
    struct WintrustData {
        cb_struct: u32,
        p_policy_callback_data: *mut c_void,
        p_sip_client_data: *mut c_void,
        dw_ui_choice: u32,
        fdw_revocation_checks: u32,
        dw_union_choice: u32,
        p_file: *mut WintrustFileInfo,
        dw_state_action: u32,
        h_wvt_state_data: HANDLE,
        pwsz_url_reference: *mut u16,
        dw_prov_flags: u32,
        dw_ui_context: u32,
        p_signature_settings: *mut c_void,
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(
            h_key: HANDLE,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut HANDLE,
        ) -> i32;
        fn RegQueryValueExW(
            h_key: HANDLE,
            lp_value_name: *const u16,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> i32;
        fn RegEnumValueW(
            h_key: HANDLE,
            dw_index: u32,
            lp_value_name: *mut u16,
            lpcch_value_name: *mut u32,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> i32;
        fn RegCloseKey(h_key: HANDLE) -> i32;
    }

    #[link(name = "iphlpapi")]
    extern "system" {
        fn GetExtendedTcpTable(
            p_tcp_table: *mut u8,
            pdw_size: *mut u32,
            b_order: i32,
            ul_af: u32,
            table_class: u32,
            reserved: u32,
        ) -> u32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(h_module: isize, lp_proc_name: *const u8) -> *const c_void;
    }

    #[link(name = "user32")]
    extern "system" {
        fn OpenClipboard(h_wnd_new_owner: HANDLE) -> i32;
        fn EmptyClipboard() -> i32;
        fn CloseClipboard() -> i32;
    }

    fn to_wide_z(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    #[inline]
    pub fn reg_read_dword(hklm: bool, subkey: &str, value_name: &str) -> Option<u32> {
        let root = if hklm { 0x8000_0002 } else { 0x8000_0001 };
        stackc::deep_hw::reg_read_dword(root, subkey, value_name)
    }

    pub fn reg_read_sz(hklm: bool, subkey: &str, value_name: &str) -> Option<String> {
        let root = if hklm { HKEY_LOCAL_MACHINE } else { HKEY_CURRENT_USER };
        let sub_w = to_wide_z(subkey);
        let val_w = to_wide_z(value_name);
        let mut hkey: HANDLE = std::ptr::null_mut();
        // SAFETY: Valid UTF-16 registry names and stack byte buffer closed cleanly via `RegCloseKey`.
        unsafe {
            if RegOpenKeyExW(root, sub_w.as_ptr(), 0, KEY_READ, &mut hkey) != 0 || hkey.is_null() {
                return None;
            }
            let mut typ = 0u32;
            let mut buf = [0u8; 512];
            let mut sz = buf.len() as u32;
            let rc = RegQueryValueExW(
                hkey,
                val_w.as_ptr(),
                std::ptr::null_mut(),
                &mut typ,
                buf.as_mut_ptr(),
                &mut sz,
            );
            RegCloseKey(hkey);
            if rc == 0 && (typ == REG_SZ || typ == REG_EXPAND_SZ) && sz >= 2 {
                Some(decode_utf16_bytes(&buf[..(sz as usize)]))
            } else {
                None
            }
        }
    }

    fn decode_utf16_bytes(bytes: &[u8]) -> String {
        let n = bytes.len() / 2;
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            let u = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
            if u == 0 {
                break;
            }
            w.push(u);
        }
        String::from_utf16_lossy(&w)
    }

    pub fn reg_enum_run_values(hklm: bool, subkey: &str, source_lbl: &str, out: &mut Vec<PersistenceEntry>) {
        let root = if hklm { HKEY_LOCAL_MACHINE } else { HKEY_CURRENT_USER };
        let sub_w = to_wide_z(subkey);
        let mut hkey: HANDLE = std::ptr::null_mut();
        // SAFETY: Valid UTF-16 registry key enumerated cleanly with bounded buffers and closed before return.
        unsafe {
            if RegOpenKeyExW(root, sub_w.as_ptr(), 0, KEY_READ, &mut hkey) != 0 || hkey.is_null() {
                return;
            }
            let mut idx = 0u32;
            while idx < 128 {
                let mut name_buf = [0u16; 260];
                let mut name_len = name_buf.len() as u32;
                let mut data_buf = [0u8; 1024];
                let mut data_len = data_buf.len() as u32;
                let mut typ = 0u32;
                let rc = RegEnumValueW(
                    hkey,
                    idx,
                    name_buf.as_mut_ptr(),
                    &mut name_len,
                    std::ptr::null_mut(),
                    &mut typ,
                    data_buf.as_mut_ptr(),
                    &mut data_len,
                );
                if rc != 0 {
                    break;
                }
                if typ == REG_SZ || typ == REG_EXPAND_SZ {
                    let vname = String::from_utf16_lossy(&name_buf[..(name_len as usize)]);
                    let cmd = decode_utf16_bytes(&data_buf[..(data_len as usize)]);
                    let bt = baltrit64_text_signature(&cmd);
                    let sig = format!("{:016x}", (bt.pos ^ bt.neg.rotate_left(17)) ^ fnv64_bytes(cmd.as_bytes()));
                    out.push(PersistenceEntry {
                        source: source_lbl.to_string(),
                        name: vname,
                        command: cmd,
                        sig_hex: sig,
                    });
                }
                idx += 1;
            }
            RegCloseKey(hkey);
        }
    }

    pub fn verify_authenticode_offline(exe_path: &str) -> BinaryTrustLevel {
        type CacheKey = (String, u64, u64);
        type WinVerifyTrustFn = unsafe extern "system" fn(HANDLE, *mut Guid, *mut WintrustData) -> i32;
        static CACHE: OnceLock<Mutex<HashMap<CacheKey, BinaryTrustLevel>>> = OnceLock::new();
        static WVT_FN: OnceLock<usize> = OnceLock::new();

        let p = Path::new(exe_path);
        let Ok(meta) = fs::metadata(p) else {
            return BinaryTrustLevel::Unknown;
        };
        if !meta.is_file() {
            return BinaryTrustLevel::Unknown;
        }
        let mtime_secs = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let key = (exe_path.trim().to_ascii_lowercase(), meta.len(), mtime_secs);

        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(g) = cache.lock() {
            if let Some(&cached) = g.get(&key) {
                return cached;
            }
        }

        let fn_addr = *WVT_FN.get_or_init(|| {
            // SAFETY: Loads `wintrust.dll` once for process lifetime and resolves `WinVerifyTrust`.
            unsafe {
                let hmod = stackc::deep_hw::load_system_dll_a(b"wintrust.dll\0");
                if hmod == 0 {
                    return 0;
                }
                let p_fn = GetProcAddress(hmod, b"WinVerifyTrust\0".as_ptr());
                p_fn as usize
            }
        });
        if fn_addr == 0 {
            return BinaryTrustLevel::Unknown;
        }

        let path_w = to_wide_z(exe_path);
        let mut action = Guid {
            data1: 0x00AA_C56B,
            data2: 0xCD44,
            data3: 0x11D0,
            data4: [0x8C, 0xC2, 0x00, 0xC0, 0x4F, 0xC2, 0x95, 0xEE],
        };
        let mut finfo = WintrustFileInfo {
            cb_struct: std::mem::size_of::<WintrustFileInfo>() as u32,
            pcwsz_file_path: path_w.as_ptr(),
            h_file: std::ptr::null_mut(),
            pg_known_subject: std::ptr::null(),
        };
        let mut wdata = WintrustData {
            cb_struct: std::mem::size_of::<WintrustData>() as u32,
            p_policy_callback_data: std::ptr::null_mut(),
            p_sip_client_data: std::ptr::null_mut(),
            dw_ui_choice: WTD_UI_NONE,
            fdw_revocation_checks: WTD_REVOKE_NONE,
            dw_union_choice: WTD_CHOICE_FILE,
            p_file: &mut finfo as *mut WintrustFileInfo,
            dw_state_action: WTD_STATEACTION_VERIFY,
            h_wvt_state_data: std::ptr::null_mut(),
            pwsz_url_reference: std::ptr::null_mut(),
            dw_prov_flags: WTD_REVOCATION_CHECK_NONE | WTD_CACHE_ONLY_URL_RETRIEVAL,
            dw_ui_context: 0,
            p_signature_settings: std::ptr::null_mut(),
        };

        let res = unsafe {
            // SAFETY: `fn_addr` is non-null cached `WinVerifyTrust` from loaded `wintrust.dll`; verify is paired with close.
            let win_verify: WinVerifyTrustFn = std::mem::transmute(fn_addr);
            let status = win_verify((-1isize) as HANDLE, &mut action, &mut wdata);
            wdata.dw_state_action = WTD_STATEACTION_CLOSE;
            let _ = win_verify((-1isize) as HANDLE, &mut action, &mut wdata);
            if status == 0 {
                BinaryTrustLevel::SignedValid
            } else if status == TRUST_E_NOSIGNATURE {
                BinaryTrustLevel::Unsigned
            } else {
                BinaryTrustLevel::InvalidOrUntrusted
            }
        };
        if let Ok(mut g) = cache.lock() {
            if g.len() < 512 {
                g.insert(key, res);
            }
        }
        res
    }

    fn tcp_state_label(state: u32) -> String {
        match state {
            5 => "ESTAB",
            3 => "SYN_SENT",
            4 => "SYN_RCVD",
            8 => "CLOSE_WAIT",
            11 => "TIME_WAIT",
            _ => "OTHER",
        }
        .to_string()
    }

    fn classify_tcp_conn(proc_name: &str, exe_path: &str) -> (bool, String) {
        if !is_protected_os_process(proc_name) {
            if is_lolbin_process_name(proc_name) {
                return (true, "LOLBIN_EXTERNAL_NET".to_string());
            }
            if let Some((_, why)) = detect_masquerade_or_dropper(proc_name, exe_path) {
                if verify_authenticode_offline(exe_path) != BinaryTrustLevel::SignedValid {
                    return (true, format!("{}+NET", why));
                }
            }
        }
        (false, "normal".to_string())
    }

    fn is_external_ipv6(oct: [u8; 16]) -> bool {
        let addr = Ipv6Addr::from(oct);
        if addr.is_loopback() || addr.is_unspecified() || addr.is_multicast() {
            return false;
        }
        // Exclude link-local fe80::/10
        !(oct[0] == 0xFE && (oct[1] & 0xC0) == 0x80)
    }

    pub fn enumerate_external_tcp(procs: &[ProcessSnapshot]) -> Vec<OutboundTcpConn> {
        let proc_map: HashMap<u32, &ProcessSnapshot> =
            procs.iter().map(|p| (p.pid, p)).collect();
        let mut out = Vec::new();
        // SAFETY: Standard Win32 two-call `GetExtendedTcpTable` sizing + bounds-checked row iteration for IPv4 & IPv6.
        unsafe {
            let mut sz4 = 0u32;
            let _ = GetExtendedTcpTable(
                std::ptr::null_mut(),
                &mut sz4,
                1,
                AF_INET,
                TCP_TABLE_OWNER_PID_ALL,
                0,
            );
            if (4..=(4 * 1024 * 1024)).contains(&sz4) {
                let mut buf = vec![0u8; (sz4 as usize).saturating_add(sz4 as usize / 4).saturating_add(2048)];
                let mut cap = buf.len() as u32;
                let mut rc4 = 122u32;
                for _ in 0..3 {
                    rc4 = GetExtendedTcpTable(
                        buf.as_mut_ptr(),
                        &mut cap,
                        1,
                        AF_INET,
                        TCP_TABLE_OWNER_PID_ALL,
                        0,
                    );
                    if rc4 != 122 {
                        break;
                    }
                    let next_len = (cap as usize).max(buf.len()).saturating_add(buf.len() / 2).saturating_add(2048);
                    buf.resize(next_len.min(8 * 1024 * 1024), 0);
                    cap = buf.len() as u32;
                }
                if rc4 == 0
                {
                    let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
                    let max_rows = buf.len().saturating_sub(4) / 24;
                    for i in 0..n.min(max_rows) {
                        let off = 4 + i * 24;
                        let state = u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
                        let rem_ip_le = u32::from_le_bytes([buf[off + 12], buf[off + 13], buf[off + 14], buf[off + 15]]);
                        let rem_port_be = u16::from_be_bytes([buf[off + 16], buf[off + 17]]);
                        let pid = u32::from_le_bytes([buf[off + 20], buf[off + 21], buf[off + 22], buf[off + 23]]);
                        if state == 2 || rem_ip_le == 0 {
                            continue;
                        }
                        let oct = rem_ip_le.to_le_bytes();
                        if oct[0] == 127 || oct[0] == 0 {
                            continue;
                        }
                        let remote_ip = Ipv4Addr::new(oct[0], oct[1], oct[2], oct[3]).to_string();
                        let pm = proc_map.get(&pid).copied();
                        let proc_name = pm
                            .map(|p| p.name.clone())
                            .unwrap_or_else(|| format!("pid_{}", pid));
                        let exe_path = pm.map(|p| p.exe_path.clone()).unwrap_or_default();
                        let (suspicious, reason) = classify_tcp_conn(&proc_name, &exe_path);
                        out.push(OutboundTcpConn {
                            pid,
                            proc_name,
                            exe_path,
                            remote_ip,
                            remote_port: rem_port_be,
                            state_label: tcp_state_label(state),
                            suspicious,
                            reason,
                        });
                    }
                }
            }

            let mut sz6 = 0u32;
            let _ = GetExtendedTcpTable(
                std::ptr::null_mut(),
                &mut sz6,
                1,
                AF_INET6,
                TCP_TABLE_OWNER_PID_ALL,
                0,
            );
            if (4..=(4 * 1024 * 1024)).contains(&sz6) {
                let mut buf = vec![0u8; (sz6 as usize).saturating_add(sz6 as usize / 4).saturating_add(2048)];
                let mut cap = buf.len() as u32;
                let mut rc6 = 122u32;
                for _ in 0..3 {
                    rc6 = GetExtendedTcpTable(
                        buf.as_mut_ptr(),
                        &mut cap,
                        1,
                        AF_INET6,
                        TCP_TABLE_OWNER_PID_ALL,
                        0,
                    );
                    if rc6 != 122 {
                        break;
                    }
                    let next_len = (cap as usize).max(buf.len()).saturating_add(buf.len() / 2).saturating_add(2048);
                    buf.resize(next_len.min(8 * 1024 * 1024), 0);
                    cap = buf.len() as u32;
                }
                if rc6 == 0
                {
                    let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
                    let max_rows = buf.len().saturating_sub(4) / 56;
                    for i in 0..n.min(max_rows) {
                        let off = 4 + i * 56;
                        let state = u32::from_le_bytes([buf[off + 48], buf[off + 49], buf[off + 50], buf[off + 51]]);
                        if state == 2 {
                            continue;
                        }
                        let mut oct = [0u8; 16];
                        oct.copy_from_slice(&buf[off + 24..off + 40]);
                        if !is_external_ipv6(oct) {
                            continue;
                        }
                        let rem_port_be = u16::from_be_bytes([buf[off + 44], buf[off + 45]]);
                        let pid = u32::from_le_bytes([buf[off + 52], buf[off + 53], buf[off + 54], buf[off + 55]]);
                        let remote_ip = Ipv6Addr::from(oct).to_string();
                        let pm = proc_map.get(&pid).copied();
                        let proc_name = pm
                            .map(|p| p.name.clone())
                            .unwrap_or_else(|| format!("pid_{}", pid));
                        let exe_path = pm.map(|p| p.exe_path.clone()).unwrap_or_default();
                        let (suspicious, reason) = classify_tcp_conn(&proc_name, &exe_path);
                        out.push(OutboundTcpConn {
                            pid,
                            proc_name,
                            exe_path,
                            remote_ip,
                            remote_port: rem_port_be,
                            state_label: tcp_state_label(state),
                            suspicious,
                            reason,
                        });
                    }
                }
            }
        }
        out.sort_by(|a, b| b.suspicious.cmp(&a.suspicious).then_with(|| a.proc_name.cmp(&b.proc_name)));
        out.truncate(64);
        out
    }

    /// Fast ~20 us scan of Windows TCP table for external public IPv4 `SYN_SENT` retries.
    pub fn count_external_tcp_syn_sent() -> (usize, Option<String>) {
        let mut sz = 0u32;
        let mut count = 0usize;
        let mut sample: Option<String> = None;
        // SAFETY: Standard Win32 two-call `GetExtendedTcpTable` sizing + bounds-checked row iteration.
        unsafe {
            let _ = GetExtendedTcpTable(
                std::ptr::null_mut(),
                &mut sz,
                1,
                AF_INET,
                TCP_TABLE_OWNER_PID_ALL,
                0,
            );
            if sz < 4 || sz > 4 * 1024 * 1024 {
                return (0, None);
            }
            let mut buf = vec![0u8; (sz as usize).saturating_add(sz as usize / 4).saturating_add(2048)];
            let mut cap = buf.len() as u32;
            let mut rc = 122u32;
            for _ in 0..3 {
                rc = GetExtendedTcpTable(
                    buf.as_mut_ptr(),
                    &mut cap,
                    1,
                    AF_INET,
                    TCP_TABLE_OWNER_PID_ALL,
                    0,
                );
                if rc != 122 {
                    break;
                }
                let next_len = (cap as usize).max(buf.len()).saturating_add(buf.len() / 2).saturating_add(2048);
                buf.resize(next_len.min(8 * 1024 * 1024), 0);
                cap = buf.len() as u32;
            }
            if rc != 0
            {
                return (0, None);
            }
            let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
            let max_rows = buf.len().saturating_sub(4) / 24;
            let rows = n.min(max_rows);
            for i in 0..rows {
                let off = 4 + i * 24;
                let state = u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
                if state != 3 {
                    continue;
                }
                let rem_ip_le = u32::from_le_bytes([buf[off + 12], buf[off + 13], buf[off + 14], buf[off + 15]]);
                let oct = rem_ip_le.to_le_bytes();
                if !super::is_public_unicast_v4(oct) {
                    continue;
                }
                let rem_port_be = u16::from_be_bytes([buf[off + 16], buf[off + 17]]);
                count += 1;
                if sample.is_none() {
                    sample = Some(format!(
                        "{}.{}.{}.{}:{}",
                        oct[0], oct[1], oct[2], oct[3], rem_port_be
                    ));
                }
            }
        }
        (count, sample)
    }

    pub fn firewall_remove_rule(rule_name: &str) -> Result<String, String> {
        let mut cmd = Command::new("netsh");
        cmd.args([
            "advfirewall",
            "firewall",
            "delete",
            "rule",
            &format!("name={}", rule_name),
        ]);
        cmd.creation_flags(CREATE_NO_WINDOW);
        let out = cmd.output().map_err(|e| format!("netsh: {}", e))?;
        if out.status.success() {
            Ok(format!("Removed Windows Firewall rule: {}", rule_name))
        } else {
            let txt = String::from_utf8_lossy(&out.stdout).trim().to_string();
            Err(format!("Failed to remove rule ({})", txt))
        }
    }

    pub fn firewall_block_exe(rule_name: &str, exe_path: &str) -> Result<String, String> {
        let mut cmd = Command::new("netsh");
        cmd.args([
            "advfirewall",
            "firewall",
            "add",
            "rule",
            &format!("name={}", rule_name),
            "dir=out",
            "action=block",
            &format!("program={}", exe_path),
            "enable=yes",
        ]);
        cmd.creation_flags(CREATE_NO_WINDOW);
        let out = cmd.output().map_err(|e| format!("netsh: {}", e))?;
        if out.status.success() {
            Ok(format!("Windows Firewall blocked outbound: {}", exe_path))
        } else {
            let txt = String::from_utf8_lossy(&out.stdout).trim().to_string();
            Err(format!("Need Administrator for Firewall rule ({})", txt))
        }
    }

    pub fn empty_clipboard() -> Result<String, String> {
        // SAFETY: Standard Win32 clipboard sequence always paired with `CloseClipboard`.
        unsafe {
            if OpenClipboard(std::ptr::null_mut()) == 0 {
                return Err("Clipboard busy (could not open)".to_string());
            }
            let ok = EmptyClipboard() != 0;
            CloseClipboard();
            if ok {
                Ok("Clipboard cleared cleanly (zero history saved)".to_string())
            } else {
                Err("EmptyClipboard failed".to_string())
            }
        }
    }
}

fn hyperwin_data_dir() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA") {
        PathBuf::from(appdata).join("HyperWinGovernor")
    } else {
        PathBuf::from("HyperWinGovernor")
    }
}

pub fn audit_win11_security_posture() -> SecurityPostureReport {
    #[cfg(windows)]
    {
        let def_dis = win32_sec::reg_read_dword(
            true,
            "SOFTWARE\\Microsoft\\Windows Defender\\Real-Time Protection",
            "DisableRealtimeMonitoring",
        )
        .unwrap_or(0);
        let def_pol_as = win32_sec::reg_read_dword(
            true,
            "SOFTWARE\\Policies\\Microsoft\\Windows Defender",
            "DisableAntiSpyware",
        )
        .unwrap_or(0);
        let def_pol_rtp = win32_sec::reg_read_dword(
            true,
            "SOFTWARE\\Policies\\Microsoft\\Windows Defender\\Real-Time Protection",
            "DisableRealtimeMonitoring",
        )
        .unwrap_or(0);
        let def_ok = def_dis == 0 && def_pol_as == 0 && def_pol_rtp == 0;
        let fw_dom = win32_sec::reg_read_dword(
            true,
            "SYSTEM\\CurrentControlSet\\Services\\SharedAccess\\Parameters\\FirewallPolicy\\DomainProfile",
            "EnableFirewall",
        )
        .unwrap_or(1);
        let fw_priv = win32_sec::reg_read_dword(
            true,
            "SYSTEM\\CurrentControlSet\\Services\\SharedAccess\\Parameters\\FirewallPolicy\\StandardProfile",
            "EnableFirewall",
        )
        .unwrap_or(1);
        let fw_pub = win32_sec::reg_read_dword(
            true,
            "SYSTEM\\CurrentControlSet\\Services\\SharedAccess\\Parameters\\FirewallPolicy\\PublicProfile",
            "EnableFirewall",
        )
        .unwrap_or(1);
        let hvci = win32_sec::reg_read_dword(
            true,
            "SYSTEM\\CurrentControlSet\\Control\\DeviceGuard\\Scenarios\\HypervisorEnforcedCodeIntegrity",
            "Enabled",
        )
        .unwrap_or(0);
        let uac = win32_sec::reg_read_dword(
            true,
            "SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Policies\\System",
            "EnableLUA",
        )
        .unwrap_or(1);
        let smartscreen = win32_sec::reg_read_sz(
            true,
            "SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Explorer",
            "SmartScreenEnabled",
        )
        .unwrap_or_else(|| "Warn".to_string());
        let ss_pol = win32_sec::reg_read_dword(
            true,
            "SOFTWARE\\Policies\\Microsoft\\Windows\\System",
            "EnableSmartScreen",
        )
        .unwrap_or(1);
        let ss_ok = !smartscreen.eq_ignore_ascii_case("Off") && ss_pol != 0;
        let smb1 = win32_sec::reg_read_dword(
            true,
            "SYSTEM\\CurrentControlSet\\Services\\LanmanServer\\Parameters",
            "SMB1",
        )
        .unwrap_or(0);
        let secure_boot = win32_sec::reg_read_dword(
            true,
            "SYSTEM\\CurrentControlSet\\Control\\SecureBoot\\State",
            "UEFISecureBootEnabled",
        )
        .unwrap_or(0);
        let lsa_ppl = win32_sec::reg_read_dword(
            true,
            "SYSTEM\\CurrentControlSet\\Control\\Lsa",
            "RunAsPPL",
        )
        .unwrap_or(0);
        let tamper_prot = win32_sec::reg_read_dword(
            true,
            "SOFTWARE\\Microsoft\\Windows Defender\\Features",
            "TamperProtection",
        )
        .unwrap_or(0);
        let wdigest = win32_sec::reg_read_dword(
            true,
            "SYSTEM\\CurrentControlSet\\Control\\SecurityProviders\\WDigest",
            "UseLogonCredential",
        )
        .unwrap_or(0);

        let sr = std::env::var("SystemRoot")
            .or_else(|_| std::env::var("WINDIR"))
            .unwrap_or_else(|_| "C:\\Windows".to_string());
        let hosts_path = PathBuf::from(sr).join("System32\\drivers\\etc\\hosts");
        let hosts_raw = fs::read_to_string(&hosts_path).unwrap_or_default();
        let hosts_redirects = count_hosts_file_redirects(&hosts_raw);

        let items = vec![
            SecurityPostureItem {
                id: "defender_rtp".into(),
                label: "Windows Defender RTP".into(),
                passed: def_ok,
                detail: if def_ok { "Real-Time Active (No Policy Override)".into() } else { "DISABLED OR OVERRIDDEN!".into() },
            },
            SecurityPostureItem {
                id: "firewall_all".into(),
                label: "Windows Firewall (3x)".into(),
                passed: fw_dom == 1 && fw_priv == 1 && fw_pub == 1,
                detail: format!("Dom={} Priv={} Pub={}", fw_dom, fw_priv, fw_pub),
            },
            SecurityPostureItem {
                id: "hvci_core_iso".into(),
                label: "Core Isolation HVCI".into(),
                passed: hvci == 1,
                detail: if hvci == 1 { "Memory Integrity ON".into() } else { "OFF (Windows Security)".into() },
            },
            SecurityPostureItem {
                id: "uac_lua".into(),
                label: "UAC Elevation Guard".into(),
                passed: uac == 1,
                detail: if uac == 1 { "EnableLUA=1".into() } else { "DISABLED!".into() },
            },
            SecurityPostureItem {
                id: "smartscreen".into(),
                label: "Windows SmartScreen".into(),
                passed: ss_ok,
                detail: if ss_pol == 0 { "Policy Disabled!".into() } else { smartscreen },
            },
            SecurityPostureItem {
                id: "smb1_disabled".into(),
                label: "Legacy SMB1 Off".into(),
                passed: smb1 == 0,
                detail: if smb1 == 0 { "SMB1 Blocked".into() } else { "SMB1 ENABLED!".into() },
            },
            SecurityPostureItem {
                id: "secure_boot".into(),
                label: "UEFI Secure Boot".into(),
                passed: secure_boot == 1,
                detail: if secure_boot == 1 { "Enabled".into() } else { "OFF / Unsupported".into() },
            },
            SecurityPostureItem {
                id: "lsa_ppl".into(),
                label: "LSASS RunAsPPL".into(),
                passed: lsa_ppl >= 1,
                detail: if lsa_ppl >= 1 { format!("Protected (RunAsPPL={lsa_ppl})") } else { "Unprotected (0)".into() },
            },
            SecurityPostureItem {
                id: "tamper_prot".into(),
                label: "Defender Tamper Prot".into(),
                passed: tamper_prot == 1 || tamper_prot == 5,
                detail: if tamper_prot == 1 || tamper_prot == 5 { format!("ON (state={tamper_prot})") } else { format!("OFF (state={tamper_prot})") },
            },
            SecurityPostureItem {
                id: "wdigest_off".into(),
                label: "WDigest Cleartext Off".into(),
                passed: wdigest != 1,
                detail: if wdigest != 1 { "Safe (Disabled)".into() } else { "EXPOSED (UseLogonCredential=1)!".into() },
            },
        ];
        evaluate_security_posture_hypersat(items, hosts_redirects)
    }
    #[cfg(not(windows))]
    {
        SecurityPostureReport::default()
    }
}

#[cfg(windows)]
fn verify_authenticode_cached(exe_path: &str) -> BinaryTrustLevel {
    static CACHE: OnceLock<Mutex<AuthenticodeTrustCache>> = OnceLock::new();
    let (file_len, mtime_ns) = match fs::metadata(exe_path) {
        Ok(m) => (
            m.len(),
            m.modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos()),
        ),
        Err(_) => (0, 0),
    };
    let mut stream = DeepEntropyStream::from_hw_lhl("hw_auth_toctou");
    let mu = CACHE.get_or_init(|| Mutex::new(AuthenticodeTrustCache::new()));
    if file_len > 0 {
        let g = match mu.lock() {
            Ok(guard) => guard,
            Err(p) => p.into_inner(),
        };
        if let Some(code) = g.lookup(exe_path, file_len, mtime_ns, &mut stream) {
            return match code {
                1 => BinaryTrustLevel::SignedValid,
                2 => BinaryTrustLevel::Unsigned,
                3 => BinaryTrustLevel::InvalidOrUntrusted,
                _ => BinaryTrustLevel::Unknown,
            };
        }
    }
    let trust = win32_sec::verify_authenticode_offline(exe_path);
    if file_len > 0 {
        let code = match trust {
            BinaryTrustLevel::SignedValid => 1,
            BinaryTrustLevel::Unsigned => 2,
            BinaryTrustLevel::InvalidOrUntrusted => 3,
            BinaryTrustLevel::Unknown => 0,
        };
        let mut g = match mu.lock() {
            Ok(guard) => guard,
            Err(p) => p.into_inner(),
        };
        g.insert(exe_path, file_len, mtime_ns, code);
    }
    trust
}

pub fn scan_process_security(
    procs: &[ProcessSnapshot],
    gpu_util_pct: u32,
    user_idle_secs: u64,
) -> Vec<ProcessSecurityAlert> {
    let mut alerts = Vec::new();
    for p in procs {
        if let Some((sev, reason)) = detect_masquerade_or_dropper(&p.name, &p.exe_path) {
            #[cfg(windows)]
            let trust = verify_authenticode_cached(&p.exe_path);
            #[cfg(not(windows))]
            let trust = BinaryTrustLevel::Unknown;

            if sev == "HIGH" {
                alerts.push(ProcessSecurityAlert {
                    pid: p.pid,
                    name: p.name.clone(),
                    exe_path: p.exe_path.clone(),
                    severity: sev.to_string(),
                    reason: reason.to_string(),
                    trust,
                });
            } else if matches!(trust, BinaryTrustLevel::Unsigned | BinaryTrustLevel::InvalidOrUntrusted) {
                alerts.push(ProcessSecurityAlert {
                    pid: p.pid,
                    name: p.name.clone(),
                    exe_path: p.exe_path.clone(),
                    severity: "MEDIUM".to_string(),
                    reason: format!("{}+{}", reason, trust.trust_label()),
                    trust,
                });
            }
        } else if user_idle_secs >= 60
            && gpu_util_pct >= 65
            && !matches!(
                p.class,
                ProcessClass::ProtectedOs | ProcessClass::GameOrIde | ProcessClass::AiGpuWorkload
            )
            && p.ram_mb >= 350
        {
            #[cfg(windows)]
            let trust = verify_authenticode_cached(&p.exe_path);
            #[cfg(not(windows))]
            let trust = BinaryTrustLevel::Unknown;
            if trust != BinaryTrustLevel::SignedValid {
                alerts.push(ProcessSecurityAlert {
                    pid: p.pid,
                    name: p.name.clone(),
                    exe_path: p.exe_path.clone(),
                    severity: "MEDIUM".to_string(),
                    reason: "IDLE_HIGH_GPU_WATCH".to_string(),
                    trust,
                });
            }
        }
        if alerts.len() >= 16 {
            break;
        }
    }
    alerts
}

pub fn enumerate_persistence_entries() -> (Vec<PersistenceEntry>, Vec<String>) {
    let mut entries = Vec::new();
    let mut ifeo_hijacks = Vec::new();
    #[cfg(windows)]
    {
        win32_sec::reg_enum_run_values(false, "Software\\Microsoft\\Windows\\CurrentVersion\\Run", "HKCU:Run", &mut entries);
        win32_sec::reg_enum_run_values(false, "Software\\Microsoft\\Windows\\CurrentVersion\\RunOnce", "HKCU:RunOnce", &mut entries);
        win32_sec::reg_enum_run_values(true, "SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Run", "HKLM:Run", &mut entries);
        win32_sec::reg_enum_run_values(true, "SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\RunOnce", "HKLM:RunOnce", &mut entries);
        win32_sec::reg_enum_run_values(true, "SOFTWARE\\WOW6432Node\\Microsoft\\Windows\\CurrentVersion\\Run", "HKLM32:Run", &mut entries);
        win32_sec::reg_enum_run_values(true, "SOFTWARE\\WOW6432Node\\Microsoft\\Windows\\CurrentVersion\\RunOnce", "HKLM32:RunOnce", &mut entries);
        for img in [
            "sethc.exe",
            "utilman.exe",
            "osk.exe",
            "taskmgr.exe",
            "cmd.exe",
            "magnify.exe",
            "narrator.exe",
            "displayswitch.exe",
            "atbroker.exe",
            "msmpeng.exe",
            "explorer.exe",
            "powershell.exe",
            "regedit.exe",
        ] {
            let key = format!(
                "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Image File Execution Options\\{}",
                img
            );
            if let Some(dbg) = win32_sec::reg_read_sz(true, &key, "Debugger") {
                if !dbg.trim().is_empty() {
                    ifeo_hijacks.push(format!("IFEO:{} -> {}", img, dbg));
                }
            }
        }
        if let Some(shell) = win32_sec::reg_read_sz(
            true,
            "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Winlogon",
            "Shell",
        ) {
            let sh_low = shell.trim().to_ascii_lowercase();
            if !sh_low.is_empty() && sh_low != "explorer.exe" && !sh_low.ends_with("\\explorer.exe") {
                ifeo_hijacks.push(format!("Winlogon:Shell -> {}", shell));
            }
        }
        if let Some(ui) = win32_sec::reg_read_sz(
            true,
            "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Winlogon",
            "Userinit",
        ) {
            let ui_norm = ui.trim().trim_end_matches(',').trim().to_ascii_lowercase();
            let sr = system_root_lower();
            let exp = format!("{sr}\\system32\\userinit.exe");
            if !ui_norm.is_empty() && ui_norm != exp {
                ifeo_hijacks.push(format!("Winlogon:Userinit -> {}", ui));
            }
        }
    }
    let mut startup_dirs = Vec::new();
    if let Ok(appdata) = std::env::var("APPDATA") {
        startup_dirs.push((
            "StartupDir",
            PathBuf::from(appdata).join("Microsoft\\Windows\\Start Menu\\Programs\\Startup"),
        ));
    }
    if let Ok(progdata) = std::env::var("ProgramData") {
        startup_dirs.push((
            "CommonStartup",
            PathBuf::from(progdata).join("Microsoft\\Windows\\Start Menu\\Programs\\Startup"),
        ));
    }
    for (src_lbl, startup) in startup_dirs {
        if let Ok(rd) = fs::read_dir(&startup) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_file() {
                    let name = ent.file_name().to_string_lossy().into_owned();
                    let cmd = p.to_string_lossy().into_owned();
                    let bt = baltrit64_text_signature(&cmd);
                    let sig = format!("{:016x}", (bt.pos ^ bt.neg.rotate_left(17)) ^ fnv64_bytes(cmd.as_bytes()));
                    entries.push(PersistenceEntry {
                        source: src_lbl.into(),
                        name,
                        command: cmd,
                        sig_hex: sig,
                    });
                }
            }
        }
    }
    (entries, ifeo_hijacks)
}

pub fn save_persistence_baseline(entries: &[PersistenceEntry]) -> Result<String, String> {
    let dir = hyperwin_data_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir: {}", e))?;
    let path = dir.join("persistence_baseline.txt");
    let mut body = String::from("# HyperWin Governor 2.1 Persistence Baseline\n");
    for e in entries {
        body.push_str(&format!(
            "{}|{}|{}|{}\n",
            e.source.replace('|', "_"),
            e.name.replace('|', "_"),
            e.sig_hex,
            e.command.replace('\n', " ")
        ));
    }
    let tmp = path.with_extension("txt.tmp");
    fs::write(&tmp, body.as_bytes()).map_err(|e| format!("write baseline: {}", e))?;
    if path.exists() {
        fs::remove_file(&path).map_err(|e| format!("replace baseline: {}", e))?;
    }
    fs::rename(&tmp, &path).map_err(|e| format!("rename baseline: {}", e))?;
    Ok(format!("Accepted {} persistence entries as trusted baseline", entries.len()))
}

pub fn audit_persistence_diff() -> PersistenceDiffReport {
    let (entries, ifeo_hijacks) = enumerate_persistence_entries();
    let base_path = hyperwin_data_dir().join("persistence_baseline.txt");
    let Ok(raw) = fs::read_to_string(&base_path) else {
        return PersistenceDiffReport {
            entries,
            added: Vec::new(),
            removed: Vec::new(),
            ifeo_hijacks,
            baseline_exists: false,
        };
    };
    let mut base_pairs = Vec::new();
    for line in raw.lines() {
        let tr = line.trim();
        if tr.is_empty() || tr.starts_with('#') {
            continue;
        }
        let mut p = tr.splitn(4, '|');
        if let (Some(src), Some(name), Some(sig), Some(_cmd)) = (p.next(), p.next(), p.next(), p.next()) {
            base_pairs.push((src.to_string(), name.to_string(), sig.to_string()));
        }
    }
    let mut added = Vec::new();
    for e in &entries {
        let known = base_pairs
            .iter()
            .any(|(s, n, sig)| s == &e.source && n == &e.name && sig == &e.sig_hex);
        if !known {
            added.push(e.clone());
        }
    }
    let mut removed = Vec::new();
    for (s, n, _) in &base_pairs {
        if !entries.iter().any(|e| &e.source == s && &e.name == n) {
            removed.push(format!("{}:{}", s, n));
        }
    }
    PersistenceDiffReport {
        entries,
        added,
        removed,
        ifeo_hijacks,
        baseline_exists: true,
    }
}

pub fn load_trusted_wifi_records() -> Vec<(String, String, String)> {
    let path = hyperwin_data_dir().join("trusted_wifi.txt");
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in raw.lines() {
        let tr = line.trim();
        if tr.is_empty() || tr.starts_with('#') {
            continue;
        }
        let mut parts = tr.splitn(3, '|');
        if let (Some(s), Some(b), Some(a)) = (parts.next(), parts.next(), parts.next()) {
            out.push((s.to_string(), b.to_string(), a.to_string()));
        }
    }
    out
}

pub fn trust_current_wifi_network(wifi: &WifiNetTelemetry) -> Result<String, String> {
    if !wifi.connected || wifi.ssid.trim().is_empty() || wifi.bssid.trim().is_empty() {
        return Err("No active Wi-Fi AP BSSID connected to pin".to_string());
    }
    if !wifi.wifi_encrypted || wifi.wifi_auth_label == "OPEN" {
        return Err("Refusing to pin unencrypted/OPEN Wi-Fi network".to_string());
    }
    let dir = hyperwin_data_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir: {}", e))?;
    let path = dir.join("trusted_wifi.txt");
    let mut recs = load_trusted_wifi_records();
    let rec = (
        wifi.ssid.replace('|', "_"),
        wifi.bssid.clone(),
        wifi.wifi_auth_label.clone(),
    );
    recs.retain(|(s, b, _)| !(s.eq_ignore_ascii_case(&rec.0) && b.eq_ignore_ascii_case(&rec.1)));
    recs.push(rec);
    let mut body = String::from("# HyperWin Governor 2.1 Trusted Wi-Fi AP Pins\n");
    for (s, b, a) in &recs {
        body.push_str(&format!("{}|{}|{}\n", s, b, a));
    }
    let tmp = path.with_extension("txt.tmp");
    fs::write(&tmp, body.as_bytes()).map_err(|e| format!("write trusted_wifi: {}", e))?;
    if path.exists() {
        let _ = fs::remove_file(&path);
    }
    fs::rename(&tmp, &path).map_err(|e| format!("rename trusted_wifi: {}", e))?;
    Ok(format!("Pinned trusted AP {} ({} | {})", wifi.ssid, wifi.bssid, wifi.wifi_auth_label))
}

pub fn evaluate_wifi_trust(wifi: &WifiNetTelemetry) -> WifiTrustReport {
    let recs = load_trusted_wifi_records();
    evaluate_wifi_trust_against_records(wifi, &recs)
}

pub fn arm_or_check_canary_watch(arm_if_missing: bool) -> CanaryWatchReport {
    let dir = hyperwin_data_dir().join("canary");
    let p1 = dir.join("_hyperwin_guard_01.txt");
    let p2 = dir.join("_hyperwin_guard_02.dat");
    let expected1 = b"HYPERWIN_CANARY_V21_INTEGRITY_SENTINEL_DOCUMENT_ZERO_MODIFY_0000111122223333";
    let expected2 = b"HW_GUARD_CANARY_02_BINARY_DECOY_INTEGRITY_BLOCK_99887766554433221100AABBCCDD";
    let poly = arm_or_verify_polymorphic_canaries(&dir, arm_if_missing);
    if !p1.is_file() {
        if !arm_if_missing {
            return CanaryWatchReport {
                armed: poly.armed,
                intact: poly.intact,
                entropy_bits: 0.0,
                detail: format!("Canary unarmed ({})", poly.detail),
            };
        }
        if fs::create_dir_all(&dir).is_ok()
            && fs::write(&p1, expected1).is_ok()
            && fs::write(&p2, expected2).is_ok()
        {
            let ent = compute_byte_entropy(expected1);
            return CanaryWatchReport {
                armed: true,
                intact: poly.intact,
                entropy_bits: ent,
                detail: format!("ARMED OK (2 static + {}, {:.2}b)", poly.detail, ent),
            };
        }
        return CanaryWatchReport {
            armed: false,
            intact: false,
            entropy_bits: 0.0,
            detail: "Canary write failed".into(),
        };
    }
    match fs::read(&p1) {
        Ok(bytes) => {
            let ent = compute_byte_entropy(&bytes);
            let p2_ok = p2.is_file()
                && fs::read(&p2)
                    .map(|b2| ct_eq_bytes(&b2, expected2))
                    .unwrap_or(false);
            if ct_eq_bytes(&bytes, expected1) && p2_ok && poly.intact {
                CanaryWatchReport {
                    armed: true,
                    intact: true,
                    entropy_bits: ent,
                    detail: format!("INTACT (H={:.2}b, ct_eq, {})", ent, poly.detail),
                }
            } else {
                CanaryWatchReport {
                    armed: true,
                    intact: false,
                    entropy_bits: ent,
                    detail: format!("RANSOMWARE/TAMPER ALERT! Canary modified (H={:.2}b, {})", ent, poly.detail),
                }
            }
        }
        Err(e) => CanaryWatchReport {
            armed: true,
            intact: false,
            entropy_bits: 0.0,
            detail: format!("Canary read error: {}", e),
        },
    }
}

fn validate_firewall_target_path(clean: &str) -> Result<(String, String), String> {
    if clean.is_empty() {
        return Err("Missing target exe path".to_string());
    }
    if clean
        .chars()
        .any(|c| c.is_control() || matches!(c, '"' | '\'' | '|' | '&' | ';' | '<' | '>'))
    {
        return Err("Refusing firewall rule: path contains invalid shell/control characters".to_string());
    }
    let p = Path::new(clean);
    if !p.is_file() {
        return Err(format!("Refusing firewall rule: file not found ({})", clean));
    }
    let name = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown.exe")
        .to_string();
    if is_protected_os_process(&name) {
        return Err(format!("Refusing to firewall-block protected OS binary {}", name));
    }
    let hash8 = format!("{:08x}", (fnv64_bytes(clean.to_ascii_lowercase().as_bytes()) & 0xFFFF_FFFF) as u32);
    let rule = format!("HyperWin Block {} [{}]", name, hash8);
    Ok((name, rule))
}

pub fn block_exe_outbound_firewall(exe_path: &str) -> Result<String, String> {
    let clean = exe_path.trim();
    let (_name, rule) = validate_firewall_target_path(clean)?;
    #[cfg(windows)]
    {
        win32_sec::firewall_block_exe(&rule, clean)
    }
    #[cfg(not(windows))]
    {
        let _ = rule;
        Err("Windows only".to_string())
    }
}

pub fn unblock_exe_outbound_firewall(exe_path: &str) -> Result<String, String> {
    let clean = exe_path.trim();
    let (_name, rule) = validate_firewall_target_path(clean)?;
    #[cfg(windows)]
    {
        win32_sec::firewall_remove_rule(&rule)
    }
    #[cfg(not(windows))]
    {
        let _ = rule;
        Err("Windows only".to_string())
    }
}

pub fn format_security_shield_cli_report(snap: &SecurityShieldSnapshot) -> String {
    let mut s = String::with_capacity(1024);
    let _ = writeln!(s, "=== HYPERWIN WINDOWS 11 SECURITY SHIELD AUDIT ===");
    let _ = writeln!(
        s,
        "Posture HyperSAT : {} ({}/{}) | hosts_redirects={}",
        snap.posture.unsat_summary,
        snap.posture.passed_count,
        snap.posture.total_count,
        snap.posture.hosts_redirects
    );
    for it in &snap.posture.items {
        let tag = if it.passed { "[PASS]" } else { "[FAIL]" };
        let _ = writeln!(s, "  {tag} {:22} : {}", it.label, it.detail);
    }
    let _ = writeln!(
        s,
        "Process Radar    : {} alert(s) ({} HIGH masquerade)",
        snap.process_alerts.len(),
        snap.masquerade_count
    );
    for a in snap.process_alerts.iter().take(8) {
        let _ = writeln!(s, "  [{}] pid={} {} ({}) {}", a.severity, a.pid, a.name, a.reason, a.exe_path);
    }
    let _ = writeln!(
        s,
        "Persistence      : {} entries | added={} | removed={} | ifeo_winlogon_hijacks={} | baseline={}",
        snap.persistence.entries.len(),
        snap.persistence.added.len(),
        snap.persistence.removed.len(),
        snap.persistence.ifeo_hijacks.len(),
        snap.persistence.baseline_exists
    );
    for h in &snap.persistence.ifeo_hijacks {
        let _ = writeln!(s, "  [HIJACK] {h}");
    }
    let _ = writeln!(
        s,
        "External TCP(4+6): {} conns | {} suspicious",
        snap.outbound_tcp.len(),
        snap.suspect_tcp_count
    );
    for c in snap.outbound_tcp.iter().filter(|c| c.suspicious).take(6) {
        let _ = writeln!(s, "  [SUSPECT] pid={} {} -> {}:{} ({} | {})", c.pid, c.proc_name, c.remote_ip, c.remote_port, c.state_label, c.reason);
    }
    let _ = writeln!(s, "Wi-Fi Trust      : {}", snap.wifi_trust.detail);
    let _ = writeln!(s, "Canary Watch     : {}", snap.canary.detail);
    let ns = &snap.netshield;
    let _ = writeln!(
        s,
        "NetShieldBoost   : {}/{} | HW LHL RNG {}/{} | Auto-DoH={} | SYN={} | TS-Priv={}",
        ns.score,
        ns.max_score,
        ns.rng_passed,
        ns.rng_total,
        if ns.auto_doh_ok { "ON" } else { "WARN" },
        if ns.syn_protect_ok { "OK" } else { "WARN" },
        if ns.tcp_ts_privacy_ok { "OK" } else { "WARN" }
    );
    s
}

pub fn probe_netshield_summary() -> NetShieldPostureSummary {
    let rep = audit_windows_net_posture();
    let mut auto_doh_ok = false;
    let mut syn_protect_ok = false;
    let mut tcp_ts_privacy_ok = false;
    for c in &rep.checks {
        match c.name.as_str() {
            "Encrypted DNS (Auto-DoH)" => auto_doh_ok = c.passed,
            "TCP SYN-Attack Protect" => syn_protect_ok = c.passed,
            "TCP Timestamp Clock-Skew Privacy" => tcp_ts_privacy_ok = c.passed,
            _ => {}
        }
    }
    NetShieldPostureSummary {
        score: rep.score,
        max_score: rep.max_score,
        rng_passed: rep.rng_suite_passed,
        rng_total: rep.rng_suite_total,
        auto_doh_ok,
        syn_protect_ok,
        tcp_ts_privacy_ok,
    }
}

pub fn run_netshield_full_cli_report() -> String {
    let mut out = String::with_capacity(2048);
    out.push_str(&format_posture_report(&audit_windows_net_posture()));
    out.push('\n');
    out.push_str(&format_ddos_report(&simulate_ddos_defense()));
    out.push('\n');
    out.push_str(&format_timing_report(&simulate_timing_defense()));
    out.push('\n');
    out.push_str(&format_policy_report(&check_network_policies(true)));
    out
}

pub fn clear_windows_clipboard_now() -> Result<String, String> {
    #[cfg(windows)]
    {
        win32_sec::empty_clipboard()
    }
    #[cfg(not(windows))]
    {
        Err("Windows only".to_string())
    }
}

pub fn run_full_security_shield_scan(
    procs: &[ProcessSnapshot],
    wifi: &WifiNetTelemetry,
    gpu_util_pct: u32,
    user_idle_secs: u64,
) -> SecurityShieldSnapshot {
    let posture = audit_win11_security_posture();
    let process_alerts = scan_process_security(procs, gpu_util_pct, user_idle_secs);
    let persistence = audit_persistence_diff();
    #[cfg(windows)]
    let mut outbound_tcp = win32_sec::enumerate_external_tcp(procs);
    #[cfg(not(windows))]
    let mut outbound_tcp: Vec<OutboundTcpConn> = Vec::new();
    {
        static BEACON_DET: OnceLock<Mutex<TcpBeaconDetector>> = OnceLock::new();
        let now_s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let mu = BEACON_DET.get_or_init(|| Mutex::new(TcpBeaconDetector::new()));
        let mut det = match mu.lock() {
            Ok(guard) => guard,
            Err(p) => p.into_inner(),
        };
        for conn in &mut outbound_tcp {
            if let Some(tag) = det.observe_flow(conn.pid, &conn.remote_ip, conn.remote_port, now_s) {
                conn.suspicious = true;
                if conn.reason.is_empty() {
                    conn.reason = tag.to_string();
                } else {
                    conn.reason = format!("{}+{}", conn.reason, tag);
                }
            }
        }
    }
    let wifi_trust = evaluate_wifi_trust(wifi);
    let canary = arm_or_check_canary_watch(false);
    let netshield = probe_netshield_summary();
    let masquerade_count = process_alerts.iter().filter(|a| a.severity == "HIGH").count();
    let suspect_tcp_count = outbound_tcp.iter().filter(|c| c.suspicious).count();

    SecurityShieldSnapshot {
        posture,
        process_alerts,
        persistence,
        outbound_tcp,
        wifi_trust,
        canary,
        netshield,
        masquerade_count,
        suspect_tcp_count,
    }
}

/// Returns `true` only for globally routable public unicast IPv4 addresses.
pub fn is_public_unicast_v4(oct: [u8; 4]) -> bool {
    match oct {
        [0, ..] | [10, ..] | [127, ..] => false,
        [100, b, ..] if (64..=127).contains(&b) => false, // CGNAT 100.64.0.0/10
        [169, 254, ..] => false,                           // Link-local
        [172, b, ..] if (16..=31).contains(&b) => false,   // RFC 1918
        [192, 168, ..] => false,                           // RFC 1918
        [a, ..] if a >= 224 => false,                      // Multicast / reserved / broadcast
        _ => true,
    }
}

/// Counts real half-open outbound TCP `SYN_SENT` connections to public unicast IPv4 endpoints.
pub fn probe_external_tcp_syn_sent_stalls() -> (usize, Option<String>) {
    #[cfg(windows)]
    {
        win32_sec::count_external_tcp_syn_sent()
    }
    #[cfg(not(windows))]
    {
        (0, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hyperwin_security_masquerade_and_hosts_detection() {
        assert_eq!(
            detect_masquerade_or_dropper("svchost.exe", "C:\\Windows\\System32\\svchost.exe"),
            None
        );
        assert_eq!(
            detect_masquerade_or_dropper("svchost.exe", "C:\\Users\\me\\AppData\\Local\\Temp\\svchost.exe"),
            Some(("HIGH", "SYSTEM_MASQUERADE"))
        );
        assert_eq!(
            detect_masquerade_or_dropper("payload.exe", "C:\\Users\\me\\Downloads\\payload.exe"),
            Some(("WATCH", "TEMP_OR_DOWNLOAD_EXEC"))
        );

        let hosts = "# comment\n127.0.0.1 localhost\n::1 localhost\n::1 windowsupdate.microsoft.com\n127.0.0.1 windowsdefender.com\n192.168.1.99 update.example\n";
        assert_eq!(count_hosts_file_redirects(hosts), 3);

        // RuntimeBroker case fix + C:\Windows\Temp\svchost.exe must NOT be allowlisted.
        assert_eq!(
            detect_masquerade_or_dropper("RuntimeBroker.exe", "C:\\Windows\\System32\\RuntimeBroker.exe"),
            None
        );
        assert_eq!(
            detect_masquerade_or_dropper("RuntimeBroker.exe", "C:\\Users\\me\\AppData\\Local\\Temp\\RuntimeBroker.exe"),
            Some(("HIGH", "SYSTEM_MASQUERADE"))
        );
        assert_eq!(
            detect_masquerade_or_dropper("svchost.exe", "C:\\Windows\\Temp\\svchost.exe"),
            Some(("HIGH", "SYSTEM_MASQUERADE"))
        );
        assert_eq!(
            detect_masquerade_or_dropper("explorer.exe", "C:\\Windows\\explorer.exe"),
            None
        );

        // Firewall target validator must reject metacharacters and non-existent paths.
        assert!(block_exe_outbound_firewall("C:\\bad.exe\" & calc").is_err());
        assert!(block_exe_outbound_firewall("C:\\does_not_exist_12345.exe").is_err());
        let low_ent = compute_byte_entropy(b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA");
        let hi_ent = compute_byte_entropy(&(0u8..=255u8).collect::<Vec<u8>>());
        assert!(low_ent < 0.1 && hi_ent > 7.9);
    }

    #[test]
    fn hyperwin_security_hypersat_posture_and_wifi_evil_twin() {
        let pass_items = vec![
            SecurityPostureItem { id: "defender".into(), label: "Defender".into(), passed: true, detail: "OK".into() },
            SecurityPostureItem { id: "firewall".into(), label: "Firewall".into(), passed: true, detail: "OK".into() },
        ];
        let sat = evaluate_security_posture_hypersat(pass_items, 0);
        assert!(sat.hypersat_sat);

        let fail_items = vec![
            SecurityPostureItem { id: "defender".into(), label: "Defender".into(), passed: false, detail: "OFF".into() },
            SecurityPostureItem { id: "firewall".into(), label: "Firewall".into(), passed: true, detail: "OK".into() },
        ];
        let unsat = evaluate_security_posture_hypersat(fail_items, 0);
        assert!(!unsat.hypersat_sat);
        assert!(unsat.unsat_summary.contains("defender"));

        let mut wifi = WifiNetTelemetry {
            connected: true,
            ssid: "Home5G".into(),
            bssid: "AA:BB:CC:DD:EE:FF".into(),
            wifi_encrypted: true,
            wifi_auth_label: "WPA3-SAE".into(),
            wifi_cipher_label: "AES-CCMP".into(),
            ..Default::default()
        };
        let pinned = vec![("Home5G".to_string(), "AA:BB:CC:DD:EE:FF".to_string(), "WPA3-SAE".to_string())];
        let ok = evaluate_wifi_trust_against_records(&wifi, &pinned);
        assert!(ok.trusted && !ok.warning);

        wifi.bssid = "11:22:33:44:55:66".into();
        let twin = evaluate_wifi_trust_against_records(&wifi, &pinned);
        assert!(!twin.trusted && twin.warning);
        assert!(twin.detail.contains("EVIL-TWIN"));

        wifi.wifi_encrypted = false;
        wifi.wifi_auth_label = "OPEN".into();
        let open_w = evaluate_wifi_trust_against_records(&wifi, &pinned);
        assert!(open_w.warning);
    }

    #[test]
    fn public_unicast_v4_filter_excludes_private_and_multicast() {
        assert!(is_public_unicast_v4([93, 184, 216, 34]));
        assert!(is_public_unicast_v4([8, 8, 8, 8]));
        assert!(!is_public_unicast_v4([0, 0, 0, 0]));
        assert!(!is_public_unicast_v4([10, 0, 0, 1]));
        assert!(!is_public_unicast_v4([100, 64, 0, 1]));
        assert!(!is_public_unicast_v4([127, 0, 0, 1]));
        assert!(!is_public_unicast_v4([169, 254, 1, 5]));
        assert!(!is_public_unicast_v4([172, 16, 0, 1]));
        assert!(!is_public_unicast_v4([192, 168, 4, 21]));
        assert!(!is_public_unicast_v4([224, 0, 0, 251]));
        assert!(!is_public_unicast_v4([255, 255, 255, 255]));
    }

    #[test]
    fn netshield_summary_populates_score_and_rng_total() {
        let s = probe_netshield_summary();
        assert_eq!(s.max_score, 100);
        assert_eq!(s.rng_total, 20);
        assert!(s.score <= s.max_score);
    }
}
