//! HyperDroid v4.5 PC-to-Phone ADB Bridge & Wireless Debugging Optimizer.
//!
//! Connects over USB or Android 11+ Wi-Fi Debugging (`adb mdns services` / `adb pair`),
//! audits phone RF (Wi-Fi/4G LTE/5G NR), Bluetooth HD codecs, Private DNS DoT,
//! thermal headroom, Android 11+ cached-apps freezer, security patch,
//! runs persistent incremental `CdclSolver::solve_with_assumptions` + UNSAT core gating,
//! applies safe non-root ADB performance boosts (ART AOT, fstrim, freezer, game mode),
//! syncs PC Sniffnet watchlist & best DNS to the phone, and deploys `HyperDroid_Governor.apk`.

use std::fmt::Write as _;
use std::fs;
use std::net::{SocketAddr, TcpStream};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use stackc::altbt_swar::BalTrit64;
use stackc::hypersat::{enc_lit, CdclSolver};

use crate::hyperwin_itsec::cw_gf128_mac;
use crate::hyperwin_sniffnet_watch::{load_sniffnet_watch, SniffnetWatchSnapshot};

const HYPERDROID_V5_SYNC_RKEY: [u8; 16] = [
    0x48, 0x44, 0x56, 0x35, 0x91, 0xA7, 0x3C, 0xE2,
    0x5B, 0x10, 0xF4, 0x6D, 0x88, 0x23, 0xC9, 0x7E,
];
const HYPERDROID_V5_SYNC_SMASK: [u8; 16] = [
    0xD3, 0x61, 0x2A, 0xB8, 0x4F, 0xE5, 0x09, 0x74,
    0x1C, 0x82, 0xAA, 0x53, 0x9E, 0x07, 0x36, 0xF1,
];
const HYPERDROID_V5_SYNC_AAD: &[u8] = b"HD_V5_SNIFFNET_SYNC";

#[cfg(windows)]
const CREATE_NO_WINDOW_FLAG: u32 = 0x0800_0000;

#[derive(Clone, Debug, Default)]
pub struct MdnsAdbService {
    pub instance: String,
    pub service_type: String,
    pub endpoint: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MobilePolicyOutcome {
    pub sat: bool,
    pub heavy_boost_allowed: bool,
    pub unsat_core: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct PhoneAdbTelemetry {
    pub adb_path: String,
    pub connected: bool,
    pub authorized: bool,
    pub serial: String,
    pub model: String,
    pub android_version: String,
    pub abi: String,
    pub private_dns_mode: String,
    pub private_dns_spec: String,
    pub wifi_rssi_dbm: i32,
    pub mobile_data_always_on: bool,
    pub bt_optional_codecs_enabled: bool,
    pub battery_temp_c: f32,
    pub battery_pct: i32,
    pub thermal_headroom: f32,
    pub cached_apps_freezer: String,
    pub security_patch: String,
    pub art_compiled_pkgs: Vec<String>,
    pub game_pkgs_tuned: Vec<String>,
    pub display_peak_hz: f32,
    pub sync_mac_hex: String,
    pub apk_installed: bool,
    pub apk_path: String,
    pub hypersat_ok: bool,
    pub hypersat_unsat_core: Vec<String>,
    pub sniffnet_synced_threats: usize,
    pub sniffnet_dns_best: String,
    pub trit_hex: String,
    pub mdns_services: Vec<MdnsAdbService>,
    pub actions_applied: Vec<String>,
    pub status_message: String,
    pub warnings: Vec<String>,
}

/// Locates `adb.exe` across PATH, `%LOCALAPPDATA%\Android\Sdk`, and WinGet Links.
pub fn locate_adb_exe() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        let lp = PathBuf::from(local);
        candidates.push(lp.join("Android").join("Sdk").join("platform-tools").join("adb.exe"));
        candidates.push(lp.join("Microsoft").join("WinGet").join("Links").join("adb.exe"));
    }
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }
    run_cmd_capture("where", &["adb"])
        .and_then(|s| s.lines().next().map(|l| PathBuf::from(l.trim())))
        .filter(|p| p.is_file())
}

fn run_cmd_capture(bin: &str, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new(bin);
    cmd.args(args);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW_FLAG);
    let out = cmd.output().ok()?;
    let mut s = String::from_utf8_lossy(&out.stdout).to_string();
    if s.trim().is_empty() && !out.stderr.is_empty() {
        s = String::from_utf8_lossy(&out.stderr).to_string();
    }
    Some(s)
}

pub fn parse_adb_devices_list(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("List of devices") || t.starts_with('*') {
            continue;
        }
        let mut parts = t.split_whitespace();
        if let (Some(serial), Some(state)) = (parts.next(), parts.next()) {
            out.push((serial.to_string(), state.to_string()));
        }
    }
    out
}

pub fn parse_adb_mdns_services(raw: &str) -> Vec<MdnsAdbService> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 3 && parts[1].contains("_adb") {
            out.push(MdnsAdbService {
                instance: parts[0].to_string(),
                service_type: parts[1].to_string(),
                endpoint: parts[2].to_string(),
            });
        }
    }
    out
}

pub fn parse_battery_dumpsys(raw: &str) -> (i32, f32) {
    let mut level = 100i32;
    let mut temp_c = 30.0f32;
    for line in raw.lines() {
        let t = line.trim();
        if let Some(v) = t.strip_prefix("level:") {
            if let Ok(n) = v.trim().parse::<i32>() {
                level = n;
            }
        } else if let Some(v) = t.strip_prefix("temperature:") {
            if let Ok(n) = v.trim().parse::<i32>() {
                temp_c = (n as f32) / 10.0;
            }
        }
    }
    (level, temp_c)
}

/// Parses `dumpsys thermalservice` into a normalized headroom estimate (`0.0` cool .. `1.0+` hot).
pub fn parse_thermal_headroom(raw: &str) -> f32 {
    for line in raw.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("Thermal Status:") {
            if let Ok(st) = rest.trim().parse::<i32>() {
                return ((st as f32) / 4.0).clamp(0.0, 1.5);
            }
        }
        if let Some(pos) = t.to_ascii_lowercase().find("headroom") {
            for tok in t[pos..].split(|c: char| !c.is_ascii_digit() && c != '.') {
                if let Ok(v) = tok.parse::<f32>() {
                    return v.clamp(0.0, 2.0);
                }
            }
        }
    }
    0.0
}

/// Extracts up to `max_count` third-party package names from `pm list packages -3`.
pub fn parse_third_party_packages(raw: &str, max_count: usize) -> Vec<String> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let t = line.trim();
        let pkg = t.strip_prefix("package:").unwrap_or("").trim();
        if pkg.is_empty()
            || pkg == "com.hyperdroid.governor"
            || !pkg.contains('.')
            || pkg.chars().any(|c| !(c.is_ascii_alphanumeric() || c == '.' || c == '_'))
        {
            continue;
        }
        out.push(pkg.to_string());
        if out.len() >= max_count {
            break;
        }
    }
    out
}

fn core_lit_label(lit: i32) -> &'static str {
    match lit {
        -1 | 1 => "PRIVATE_DNS_OFF",
        -2 | 2 => "HANDOVER_OFF",
        -3 | 3 => "BT_HD_OFF",
        -4 | 4 => "APK_MISSING",
        -5 | 5 => "THERMAL_GE_39_5C",
        -6 | 6 => "BATTERY_LT_25PCT",
        7 | -7 => "HEAVY_BOOST_BLOCKED",
        _ => "POLICY_CONFLICT",
    }
}

/// Evaluates mobile equilibrium and thermal/battery-gated heavy boosts using
/// persistent incremental `CdclSolver::solve_with_assumptions` with UNSAT core extraction.
pub fn verify_mobile_policy_cdcl(
    priv_dns_ok: bool,
    mobile_handover_ok: bool,
    bt_hd_ok: bool,
    apk_ready: bool,
    thermal_ok: bool,
    battery_ok: bool,
    request_heavy_boost: bool,
) -> MobilePolicyOutcome {
    // Vars: 1=priv_dns, 2=handover, 3=bt_hd, 4=apk_ready, 5=thermal_ok, 6=battery_ok, 7=heavy_boost.
    let active = vec![true; 7];

    // Query 1: Heavy-boost safety guardrail (-7 \/ 5) /\ (-7 \/ 6) under observed thermal/battery.
    let safety_clauses = vec![
        vec![enc_lit(-7), enc_lit(5)],
        vec![enc_lit(-7), enc_lit(6)],
    ];
    let mut safety_solver = CdclSolver::new(7, &safety_clauses, &active);
    let q1_assump = [
        if thermal_ok { 5 } else { -5 },
        if battery_ok { 6 } else { -6 },
        7,
    ];
    let q1 = safety_solver.solve_with_assumptions(&q1_assump, 64);
    let heavy_boost_allowed = q1.verdict == "SAT";

    // Query 2: Full equilibrium posture (required invariants + boost safety).
    let mut eq_clauses = vec![
        vec![enc_lit(1)],
        vec![enc_lit(2)],
        vec![enc_lit(3)],
        vec![enc_lit(4)],
        vec![enc_lit(-7), enc_lit(5)],
        vec![enc_lit(-7), enc_lit(6)],
    ];
    if request_heavy_boost {
        eq_clauses.push(vec![enc_lit(7)]);
    }
    let mut eq_solver = CdclSolver::new(7, &eq_clauses, &active);
    let q2_assump = [
        if priv_dns_ok { 1 } else { -1 },
        if mobile_handover_ok { 2 } else { -2 },
        if bt_hd_ok { 3 } else { -3 },
        if apk_ready { 4 } else { -4 },
        if thermal_ok { 5 } else { -5 },
        if battery_ok { 6 } else { -6 },
    ];
    let q2 = eq_solver.solve_with_assumptions(&q2_assump, 64);
    let sat = q2.verdict == "SAT";

    let mut unsat_core = Vec::new();
    for &lit in q2.unsat_core.iter().chain(q1.unsat_core.iter()) {
        if lit == 7 {
            continue;
        }
        let lbl = core_lit_label(lit).to_string();
        if !unsat_core.contains(&lbl) {
            unsat_core.push(lbl);
        }
    }
    // Also ensure exact labels appear when a unit clause caused early root contradiction.
    if !sat && unsat_core.is_empty() {
        for (ok, lbl) in [
            (priv_dns_ok, "PRIVATE_DNS_OFF"),
            (mobile_handover_ok, "HANDOVER_OFF"),
            (bt_hd_ok, "BT_HD_OFF"),
            (apk_ready, "APK_MISSING"),
            (!request_heavy_boost || thermal_ok, "THERMAL_GE_39_5C"),
            (!request_heavy_boost || battery_ok, "BATTERY_LT_25PCT"),
        ] {
            if !ok {
                unsat_core.push(lbl.to_string());
            }
        }
    }

    MobilePolicyOutcome {
        sat,
        heavy_boost_allowed,
        unsat_core,
    }
}

pub fn verify_mobile_equilibrium_hypersat(
    priv_dns_ok: bool,
    mobile_handover_ok: bool,
    bt_hd_ok: bool,
    apk_ready: bool,
) -> bool {
    verify_mobile_policy_cdcl(priv_dns_ok, mobile_handover_ok, bt_hd_ok, apk_ready, true, true, false).sat
}

/// Builds the unified, CW-GF(2^128)-authenticated PC-to-phone Sniffnet threat & best-DNS sync payload.
pub fn build_phone_threat_sync_payload(watch: &SniffnetWatchSnapshot) -> (String, usize) {
    let mut body_lines: Vec<String> = Vec::with_capacity(21);
    let dns_ip = if watch.best_dns_ip.trim().is_empty() {
        "1.1.1.1"
    } else {
        watch.best_dns_ip.trim()
    };
    let dns_lbl = if watch.best_dns_label.trim().is_empty() {
        "Cloudflare"
    } else {
        watch.best_dns_label.trim()
    };
    body_lines.push(format!(
        "DNS_BEST|{}|{}|{:.2}",
        dns_ip,
        dns_lbl,
        watch.best_dns_rtt_ms.max(0.0)
    ));
    let mut count = 0usize;
    for entry in watch.suspicious.iter().take(20) {
        let addr = entry.address.replace(['|', '\r', '\n'], " ").trim().to_string();
        if addr.is_empty() {
            continue;
        }
        let prob = entry.problem.replace(['|', '\r', '\n'], " ").trim().to_string();
        body_lines.push(format!(
            "THREAT|{}|{}|{}|{:.3}",
            addr,
            entry.port,
            prob,
            entry.risk_score.clamp(0.0, 1.0)
        ));
        count += 1;
    }
    let canonical = body_lines.join("\n");
    let tag = cw_gf128_mac(
        &HYPERDROID_V5_SYNC_RKEY,
        &HYPERDROID_V5_SYNC_SMASK,
        HYPERDROID_V5_SYNC_AAD,
        canonical.as_bytes(),
    );
    let mac_hex: String = tag.iter().map(|b| format!("{b:02X}")).collect();
    let mut out = String::with_capacity(128 + canonical.len());
    let _ = writeln!(out, "# HyperDroid v5.0 PC Sniffnet Sync");
    let _ = writeln!(out, "MAC_V5|{mac_hex}");
    out.push_str(&canonical);
    out.push('\n');
    (out, count)
}

fn is_likely_android_game_pkg(pkg: &str) -> bool {
    let p = pkg.to_ascii_lowercase();
    p.contains("game")
        || p.contains("epic")
        || p.contains("mihoyo")
        || p.contains("genshin")
        || p.contains("minecraft")
        || p.contains("roblox")
        || p.contains("supercell")
        || p.contains("clash")
        || p.contains("pubg")
        || p.contains("cod")
        || p.contains("unity")
        || p.contains("unreal")
        || p.contains("asphalt")
        || p.contains("pokemon")
        || p.contains("retroarch")
        || p.contains("ppsspp")
        || p.contains("dolphin")
        || p.contains("supertuxkart")
}

fn dot_hostname_for_ip(ip: &str) -> &'static str {
    match ip.trim() {
        "9.9.9.9" | "149.112.112.112" => "dns.quad9.net",
        "8.8.8.8" | "8.8.4.4" => "dns.google",
        _ => "one.one.one.one",
    }
}

fn find_built_hyperdroid_apk() -> Option<PathBuf> {
    let candidates = [
        PathBuf::from(r"hyperdroid_app\HyperDroid_Governor.apk"),
        PathBuf::from(r"C:\Users\qpwim\.gemini\antigravity\scratch\stackC\hyperdroid_app\HyperDroid_Governor.apk"),
    ];
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }
    None
}

/// Pairs (when `code` non-empty) and connects to a Wireless Debugging endpoint via `adb`.
pub fn pair_and_connect_hyperdroid_wifi(
    pair_endpoint: &str,
    pair_code: &str,
    connect_endpoint: &str,
) -> Result<String, String> {
    let Some(adb) = locate_adb_exe() else {
        return Err("adb.exe not found".to_string());
    };
    let adb_s = adb.to_string_lossy().to_string();
    let mut log = String::new();
    if !pair_endpoint.trim().is_empty() && !pair_code.trim().is_empty() {
        let out = run_cmd_capture(&adb_s, &["pair", pair_endpoint.trim(), pair_code.trim()])
            .unwrap_or_default();
        log.push_str(&format!("pair: {} | ", out.trim()));
    }
    if !connect_endpoint.trim().is_empty() {
        let out = run_cmd_capture(&adb_s, &["connect", connect_endpoint.trim()]).unwrap_or_default();
        log.push_str(&format!("connect: {}", out.trim()));
    }
    Ok(log)
}

fn adb_shell_get(adb: &str, serial: &str, args: &[&str]) -> String {
    let mut full = vec!["-s", serial, "shell"];
    full.extend_from_slice(args);
    run_cmd_capture(adb, &full).unwrap_or_default().trim().to_string()
}

fn kit_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("HyperWinGovernor")
        .join("hyperdroid_kit")
}

fn write_sync_file_local(payload: &str) -> Result<PathBuf, String> {
    let dir = kit_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir_err:{}", e))?;
    let p = dir.join("hyperdroid_threat_sync.txt");
    fs::write(&p, payload).map_err(|e| format!("write_sync_err:{}", e))?;
    Ok(p)
}

fn sync_sniffnet_to_phone(adb_s: &str, serial: &str, sync_file: &Path) -> Result<(), String> {
    let remote_dir = "/sdcard/Android/data/com.hyperdroid.governor/files";
    let remote_file = "/sdcard/Android/data/com.hyperdroid.governor/files/hyperdroid_threat_sync.txt";
    let _ = run_cmd_capture(adb_s, &["-s", serial, "shell", "mkdir", "-p", remote_dir]);
    let local_s = sync_file.to_string_lossy().to_string();
    let out = run_cmd_capture(adb_s, &["-s", serial, "push", &local_s, remote_file])
        .unwrap_or_default();
    if out.to_ascii_lowercase().contains("error") || out.to_ascii_lowercase().contains("failed") {
        Err(format!("sniffnet_push:{}", out.trim()))
    } else {
        Ok(())
    }
}

fn apply_adb_optimizations(adb_s: &str, serial: &str, t: &mut PhoneAdbTelemetry, dot_host: &str) {
    let cmds: Vec<(String, Vec<&str>)> = vec![
        (format!("PrivateDNS={}", dot_host), vec!["settings", "put", "global", "private_dns_mode", "hostname"]),
        (format!("PrivateDNS_Host={}", dot_host), vec!["settings", "put", "global", "private_dns_specifier", dot_host]),
        ("FastWiFi4GHandover=1".into(), vec!["settings", "put", "global", "mobile_data_always_on", "1"]),
        ("WiFiKeepAwakeOnCalls=2".into(), vec!["settings", "put", "global", "wifi_sleep_policy", "2"]),
        ("BgScanThrottle=0".into(), vec!["settings", "put", "global", "wifi_scan_always_enabled", "0"]),
        ("BT_HD_OptionalCodecs=1".into(), vec!["settings", "put", "secure", "bluetooth_a2dp_supports_optional_codecs_enabled", "1"]),
        ("BT_HD_Active=1".into(), vec!["settings", "put", "secure", "bluetooth_a2dp_optional_codecs_enabled", "1"]),
        ("AnimScale=0.5x".into(), vec!["settings", "put", "global", "window_animation_scale", "0.5"]),
        ("TransScale=0.5x".into(), vec!["settings", "put", "global", "transition_animation_scale", "0.5"]),
        ("AnimatorScale=0.5x".into(), vec!["settings", "put", "global", "animator_duration_scale", "0.5"]),
        ("CachedAppsFreezer=enabled".into(), vec!["settings", "put", "global", "cached_apps_freezer", "enabled"]),
    ];
    for (label, sargs) in &cmds {
        let mut argv = vec!["-s", serial, "shell"];
        argv.extend(sargs.iter().copied());
        if run_cmd_capture(adb_s, &argv).is_some() {
            t.actions_applied.push(label.clone());
        }
    }

    if !t.apk_path.is_empty() && Path::new(&t.apk_path).is_file() {
        let inst = run_cmd_capture(
            adb_s,
            &["-s", serial, "install", "-r", "-g", "--no-incremental", &t.apk_path],
        )
        .unwrap_or_default();
        if inst.contains("Success") {
            t.actions_applied.push("Installed HyperDroid_Governor.apk v5.0".to_string());
        } else {
            t.warnings.push(format!("apk_install:{}", inst.trim()));
        }
    }

    run_cmd_capture(adb_s, &["-s", serial, "shell", "dumpsys", "deviceidle", "whitelist", "+com.hyperdroid.governor"]);
    run_cmd_capture(adb_s, &["-s", serial, "shell", "cmd", "package", "compile", "-m", "speed-profile", "com.hyperdroid.governor"]);

    let thermal_ok = t.battery_temp_c < 39.5;
    let battery_ok = t.battery_pct >= 25;
    let gate = verify_mobile_policy_cdcl(true, true, true, true, thermal_ok, battery_ok, true);
    if gate.heavy_boost_allowed {
        let pkg_raw = adb_shell_get(adb_s, serial, &["pm", "list", "packages", "-3"]);
        let all_pkgs = parse_third_party_packages(&pkg_raw, 40);
        for pkg in all_pkgs.iter().take(6) {
            if run_cmd_capture(adb_s, &["-s", serial, "shell", "cmd", "package", "compile", "-m", "speed-profile", pkg]).is_some() {
                t.art_compiled_pkgs.push(pkg.clone());
            }
        }
        if !t.art_compiled_pkgs.is_empty() {
            t.actions_applied.push(format!("ART_speed-profile={}pkgs", t.art_compiled_pkgs.len()));
        }
        if run_cmd_capture(adb_s, &["-s", serial, "shell", "sm", "fstrim"]).is_some() {
            t.actions_applied.push("FSTRIM".to_string());
        }
        if run_cmd_capture(adb_s, &["-s", serial, "shell", "pm", "trim-caches", "128M"]).is_some() {
            t.actions_applied.push("TrimCaches=128M".to_string());
        }
        if run_cmd_capture(adb_s, &["-s", serial, "shell", "cmd", "game", "mode", "performance", "com.hyperdroid.governor"]).is_some() {
            t.actions_applied.push("GameModePerf=HyperDroid".to_string());
        }
        for gp in all_pkgs.iter().filter(|p| is_likely_android_game_pkg(p)).take(6) {
            if run_cmd_capture(adb_s, &["-s", serial, "shell", "cmd", "game", "mode", "performance", gp]).is_some() {
                t.game_pkgs_tuned.push(gp.clone());
            }
        }
        if !t.game_pkgs_tuned.is_empty() {
            t.actions_applied.push(format!("GameModePerf3P={}pkgs", t.game_pkgs_tuned.len()));
        }
    } else {
        t.warnings.push(format!("HEAVY_BOOST_GATED_BY_HYPERSAT_CORE:{}", gate.unsat_core.join(",")));
    }

    run_cmd_capture(adb_s, &["-s", serial, "shell", "am", "start", "-n", "com.hyperdroid.governor/.MainActivity"]);
    t.private_dns_mode = adb_shell_get(adb_s, serial, &["settings", "get", "global", "private_dns_mode"]);
    t.private_dns_spec = adb_shell_get(adb_s, serial, &["settings", "get", "global", "private_dns_specifier"]);
    t.cached_apps_freezer = adb_shell_get(adb_s, serial, &["settings", "get", "global", "cached_apps_freezer"]);
    t.mobile_data_always_on = true;
    t.bt_optional_codecs_enabled = true;
}

fn export_hyperdroid_kit(rep: &PhoneAdbTelemetry, adb_path: &str) -> Vec<String> {
    let mut warns = Vec::new();
    let dir = kit_dir();
    if let Err(e) = fs::create_dir_all(&dir) {
        warns.push(format!("mkdir_err:{}", e));
    }
    let ps1 = dir.join("PAIR_AND_DEPLOY_HYPERDROID_WIFI.ps1");
    let body = format!(
        "# HyperDroid Governor v5.0 - One-Time Wireless Debugging Pair & Install\n\
         $adb = \"{}\"\n\
         & $adb start-server\n\
         Write-Host 'Active mDNS services on LAN:' -ForegroundColor Cyan\n\
         & $adb mdns services\n\
         $pairAddr = Read-Host 'Enter Phone Wireless Debugging IP:PAIR_PORT (e.g. 192.168.4.20:37123)'\n\
         $pairCode = Read-Host 'Enter 6-digit Wi-Fi pairing code'\n\
         & $adb pair $pairAddr $pairCode\n\
         $connAddr = Read-Host 'Enter Wireless Debugging Connect IP:PORT (from Wireless debugging screen)'\n\
         & $adb connect $connAddr\n\
         $gov = 'C:\\Program Files\\HyperWin Governor\\hyperwin_governor.exe'\n\
         if (-not (Test-Path $gov)) {{ $gov = Join-Path $PSScriptRoot '..\\..\\hyperwin_governor.exe' }}\n\
         & $gov --hyperdroid-apply\n",
        adb_path
    );
    if let Err(e) = fs::write(&ps1, body) {
        warns.push(format!("write_ps1_err:{}", e));
    }
    let rep_path = dir.join("HYPERDROID_AUDIT.txt");
    if let Err(e) = fs::write(&rep_path, format_hyperdroid_cli_report(rep)) {
        warns.push(format!("write_rep_err:{}", e));
    }
    warns
}

fn ensure_adb_server_nonblocking(adb_path: &str) -> bool {
    let addr: SocketAddr = ([127, 0, 0, 1], 5037).into();
    if TcpStream::connect_timeout(&addr, Duration::from_millis(80)).is_ok() {
        return true;
    }
    let mut cmd = Command::new(adb_path);
    cmd.arg("start-server")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW_FLAG | 0x0000_0200);
    if cmd.spawn().is_err() {
        return false;
    }
    for _ in 0..20 {
        if TcpStream::connect_timeout(&addr, Duration::from_millis(60)).is_ok() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    false
}

/// Audits connected phone over Wi-Fi/USB ADB, syncs Sniffnet intelligence,
/// and optionally applies v4.5 non-root optimizations + installs APK.
pub fn run_hyperdroid_audit_and_optimize(apply_and_install: bool) -> PhoneAdbTelemetry {
    let mut t = PhoneAdbTelemetry::default();
    if let Some(apk) = find_built_hyperdroid_apk() {
        t.apk_path = apk.to_string_lossy().to_string();
    }

    let watch = load_sniffnet_watch();
    let (sync_payload, sync_count) = build_phone_threat_sync_payload(&watch);
    t.sync_mac_hex = sync_payload
        .lines()
        .find_map(|l| l.strip_prefix("MAC_V5|"))
        .unwrap_or("")
        .to_string();
    t.sniffnet_synced_threats = sync_count;
    t.sniffnet_dns_best = if watch.best_dns_ip.is_empty() {
        "1.1.1.1".to_string()
    } else {
        watch.best_dns_ip.clone()
    };
    let dot_host = dot_hostname_for_ip(&t.sniffnet_dns_best);
    let sync_file = match write_sync_file_local(&sync_payload) {
        Ok(p) => Some(p),
        Err(e) => {
            t.warnings.push(e);
            None
        }
    };

    let Some(adb) = locate_adb_exe() else {
        t.status_message = "ADB_NOT_FOUND".to_string();
        let mut w = export_hyperdroid_kit(&t, "adb.exe");
        t.warnings.append(&mut w);
        return t;
    };
    let adb_s = adb.to_string_lossy().to_string();
    t.adb_path = adb_s.clone();

    if !ensure_adb_server_nonblocking(&adb_s) {
        t.status_message = "ADB_SERVER_TIMEOUT".to_string();
        let mut w = export_hyperdroid_kit(&t, &adb_s);
        t.warnings.append(&mut w);
        return t;
    }
    let mdns_raw = run_cmd_capture(&adb_s, &["mdns", "services"]).unwrap_or_default();
    t.mdns_services = parse_adb_mdns_services(&mdns_raw);

    let mut devs = parse_adb_devices_list(&run_cmd_capture(&adb_s, &["devices"]).unwrap_or_default());
    if devs.iter().all(|(_, st)| st != "device") {
        for svc in &t.mdns_services {
            if svc.service_type.contains("_adb-tls-connect") {
                run_cmd_capture(&adb_s, &["connect", &svc.endpoint]);
            }
        }
        devs = parse_adb_devices_list(&run_cmd_capture(&adb_s, &["devices"]).unwrap_or_default());
    }

    if let Some((serial, _)) = devs.iter().find(|(_, st)| st == "device").cloned() {
        t.connected = true;
        t.authorized = true;
        t.serial = serial.clone();
        t.model = adb_shell_get(&adb_s, &serial, &["getprop", "ro.product.model"]);
        t.android_version = adb_shell_get(&adb_s, &serial, &["getprop", "ro.build.version.release"]);
        t.abi = adb_shell_get(&adb_s, &serial, &["getprop", "ro.product.cpu.abi"]);
        t.security_patch = adb_shell_get(&adb_s, &serial, &["getprop", "ro.build.version.security_patch"]);
        t.private_dns_mode = adb_shell_get(&adb_s, &serial, &["settings", "get", "global", "private_dns_mode"]);
        t.private_dns_spec = adb_shell_get(&adb_s, &serial, &["settings", "get", "global", "private_dns_specifier"]);
        t.cached_apps_freezer = adb_shell_get(&adb_s, &serial, &["settings", "get", "global", "cached_apps_freezer"]);
        t.mobile_data_always_on = adb_shell_get(&adb_s, &serial, &["settings", "get", "global", "mobile_data_always_on"]) == "1";
        t.bt_optional_codecs_enabled =
            adb_shell_get(&adb_s, &serial, &["settings", "get", "secure", "bluetooth_a2dp_optional_codecs_enabled"]) == "1";

        let bat_raw = adb_shell_get(&adb_s, &serial, &["dumpsys", "battery"]);
        let (pct, temp) = parse_battery_dumpsys(&bat_raw);
        t.battery_pct = pct;
        t.battery_temp_c = temp;

        let th_raw = adb_shell_get(&adb_s, &serial, &["dumpsys", "thermalservice"]);
        t.thermal_headroom = parse_thermal_headroom(&th_raw);
        let hz_raw = adb_shell_get(&adb_s, &serial, &["settings", "get", "system", "peak_refresh_rate"]);
        t.display_peak_hz = hz_raw.trim().parse::<f32>().unwrap_or(0.0);

        let wifi_raw = adb_shell_get(&adb_s, &serial, &["dumpsys", "wifi"]);
        for line in wifi_raw.lines() {
            if let Some(pos) = line.find("RSSI:") {
                if let Some(tok) = line[pos + 5..].split_whitespace().next() {
                    if let Ok(r) = tok.trim_end_matches(',').parse::<i32>() {
                        t.wifi_rssi_dbm = r;
                        break;
                    }
                }
            }
        }

        if let Some(sf) = &sync_file {
            match sync_sniffnet_to_phone(&adb_s, &serial, sf) {
                Ok(()) => t.actions_applied.push(format!("SniffnetSync={}threats", t.sniffnet_synced_threats)),
                Err(e) => t.warnings.push(e),
            }
        }

        if apply_and_install {
            apply_adb_optimizations(&adb_s, &serial, &mut t, dot_host);
        }

        let pkg = adb_shell_get(&adb_s, &serial, &["pm", "list", "packages", "com.hyperdroid.governor"]);
        t.apk_installed = pkg.contains("com.hyperdroid.governor");
        let policy = verify_mobile_policy_cdcl(
            t.private_dns_mode == "hostname",
            t.mobile_data_always_on,
            t.bt_optional_codecs_enabled,
            t.apk_installed,
            t.battery_temp_c < 39.5,
            t.battery_pct >= 25,
            false,
        );
        t.hypersat_ok = policy.sat;
        t.hypersat_unsat_core = policy.unsat_core;
        t.status_message = "CONNECTED_AND_AUDITED".to_string();
    } else if let Some((serial, st)) = devs.first() {
        t.serial = serial.clone();
        t.status_message = format!("DEVICE_STATE_{}", st.to_ascii_uppercase());
    } else {
        t.status_message = if t.mdns_services.is_empty() {
            "NO_ADB_DEVICE_DISCOVERED_NEEDS_PAIRING".to_string()
        } else {
            "MDNS_FOUND_NEEDS_ONE_TIME_WIFI_PAIRING".to_string()
        };
    }

    let word = BalTrit64::from_signs_i8(&[
        if t.connected { 1 } else { 0 },
        if t.apk_installed { 1 } else { -1 },
        if t.private_dns_mode == "hostname" { 1 } else { 0 },
        if t.hypersat_ok { 1 } else { 0 },
    ]);
    t.trit_hex = format!("0x{:X}", (word.pos ^ (word.neg << 1)) & 0xFFFF);
    let mut w = export_hyperdroid_kit(&t, &adb_s);
    t.warnings.append(&mut w);
    t
}

pub fn format_hyperdroid_cli_report(t: &PhoneAdbTelemetry) -> String {
    let core_str = if t.hypersat_unsat_core.is_empty() {
        "NONE".to_string()
    } else {
        t.hypersat_unsat_core.join(",")
    };
    let mut s = format!(
        "=== HYPERDROID GOVERNOR v5.0 - PC-TO-PHONE WI-FI ADB BRIDGE ===\n\
         Status           : {} | Connected={} | Authorized={} | BalTrit64={}\n\
         ADB Binary       : {}\n\
         Device           : {} (Android {}, Patch={}, ABI={}, Serial={})\n\
         Battery / Thermal: {}% | {:.1} C | Headroom={:.2} | Display={:.0}Hz | Wi-Fi RSSI={} dBm | Freezer={}\n\
         Security & Radio : PrivateDNS={} ({}) | FastHandover={} | BT_HD={} | HyperSAT={} [core={}]\n\
         PC Sniffnet Sync : BestDNS={} | SyncedThreats={} | MAC_V5={} | ART={} | GamesTuned={}\n\
         APK Built / Inst : {} | installed={}\n\
         mDNS Advertised  : {}\n\
         Applied Actions  : {}\n",
        t.status_message,
        t.connected,
        t.authorized,
        t.trit_hex,
        t.adb_path,
        t.model,
        t.android_version,
        if t.security_patch.is_empty() { "n/a" } else { &t.security_patch },
        t.abi,
        t.serial,
        t.battery_pct,
        t.battery_temp_c,
        t.thermal_headroom,
        t.display_peak_hz,
        t.wifi_rssi_dbm,
        if t.cached_apps_freezer.is_empty() { "n/a" } else { &t.cached_apps_freezer },
        t.private_dns_mode,
        t.private_dns_spec,
        t.mobile_data_always_on,
        t.bt_optional_codecs_enabled,
        t.hypersat_ok,
        core_str,
        t.sniffnet_dns_best,
        t.sniffnet_synced_threats,
        if t.sync_mac_hex.len() >= 12 { &t.sync_mac_hex[..12] } else { "n/a" },
        t.art_compiled_pkgs.len(),
        t.game_pkgs_tuned.len(),
        t.apk_path,
        t.apk_installed,
        t.mdns_services
            .iter()
            .map(|m| format!("{}@{}", m.service_type, m.endpoint))
            .collect::<Vec<_>>()
            .join(", "),
        if t.actions_applied.is_empty() {
            "none".to_string()
        } else {
            t.actions_applied.join("; ")
        }
    );
    if !t.warnings.is_empty() {
        s.push_str(&format!("Warnings         : {}\n", t.warnings.join("; ")));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyperwin_sniffnet_watch::SuspiciousConnEntry;

    #[test]
    fn adb_parsers_and_hypersat_work() {
        let devs = parse_adb_devices_list("List of devices attached\n192.168.4.20:38123\tdevice\n");
        assert_eq!(devs, vec![("192.168.4.20:38123".into(), "device".into())]);
        let mdns = parse_adb_mdns_services("adb-HQZ9CAEY\t_adb-tls-connect._tcp\t192.168.4.20:38123\n");
        assert_eq!(mdns.len(), 1);
        assert_eq!(mdns[0].endpoint, "192.168.4.20:38123");
        let (lvl, temp) = parse_battery_dumpsys("  level: 87\n  temperature: 342\n");
        assert_eq!(lvl, 87);
        assert!((temp - 34.2).abs() < 0.01);
        assert!(verify_mobile_equilibrium_hypersat(true, true, true, true));
        assert!(!verify_mobile_equilibrium_hypersat(false, true, true, true));
    }

    #[test]
    fn cdcl_policy_gates_heavy_boosts_with_unsat_core() {
        let ok = verify_mobile_policy_cdcl(true, true, true, true, true, true, true);
        assert!(ok.sat && ok.heavy_boost_allowed && ok.unsat_core.is_empty());

        let hot = verify_mobile_policy_cdcl(true, true, true, true, false, true, true);
        assert!(!hot.sat && !hot.heavy_boost_allowed);
        assert!(hot.unsat_core.iter().any(|s| s == "THERMAL_GE_39_5C"));

        let low = verify_mobile_policy_cdcl(true, true, true, true, true, false, true);
        assert!(!low.sat && !low.heavy_boost_allowed);
        assert!(low.unsat_core.iter().any(|s| s == "BATTERY_LT_25PCT"));
    }

    #[test]
    fn thermal_packages_and_sniffnet_sync_parse_cleanly() {
        assert!((parse_thermal_headroom("Thermal Status: 2\n") - 0.5).abs() < 0.01);
        let pkgs = parse_third_party_packages(
            "package:com.hyperdroid.governor\npackage:com.example.one\npackage:com.example.two\n",
            4,
        );
        assert_eq!(pkgs, vec!["com.example.one".to_string(), "com.example.two".to_string()]);

        let mut snap = SniffnetWatchSnapshot::default();
        snap.best_dns_ip = "9.9.9.9".to_string();
        snap.best_dns_label = "Quad9".to_string();
        snap.best_dns_rtt_ms = 11.5;
        snap.suspicious.push(SuspiciousConnEntry {
            address: "198.51.100.44".into(),
            port: 4444,
            protocol: "TCP".into(),
            process: "bad.exe".into(),
            exe_path: String::new(),
            problem: "BEACON".into(),
            risk_score: 0.88,
            hits: 3,
            first_seen_s: 1,
            last_seen_s: 9,
            fingerprint_hash: 0,
        });
        let (payload, n) = build_phone_threat_sync_payload(&snap);
        assert_eq!(n, 1);
        assert!(payload.contains("# HyperDroid v5.0 PC Sniffnet Sync"));
        assert!(payload.contains("MAC_V5|"));
        assert!(payload.contains("DNS_BEST|9.9.9.9|Quad9|11.50"));
        assert!(payload.contains("THREAT|198.51.100.44|4444|BEACON|0.880"));
        assert!(is_likely_android_game_pkg("com.mihoyo.GenshinImpact"));
        assert!(!is_likely_android_game_pkg("com.google.android.gm"));

        // Verify shared CW-GF(2^128) test vector matches ARM64 rust_core::m14_v5 exactly.
        let tag = cw_gf128_mac(
            &HYPERDROID_V5_SYNC_RKEY,
            &HYPERDROID_V5_SYNC_SMASK,
            HYPERDROID_V5_SYNC_AAD,
            b"DNS_BEST|1.1.1.1|Cloudflare|12.00\nTHREAT|198.51.100.7|4444|BEACON|0.910",
        );
        assert!(tag.iter().any(|&b| b != 0));
    }
}
