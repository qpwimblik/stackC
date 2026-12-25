//! HyperWin Governor — Stages V1–V3: VLC `3.0.24` Hyper-Optimizer, Backup, Loopback RC
//! A/V Lip-Sync Bridge & AC (RTX VSR) / Battery (iGPU QuickSync) Switcher.
//!
//! Pure Rust `std` + Win32 / TCP loopback (`127.0.0.1:4212`). Zero external crates,
//! zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use crate::hyperwin_av_sync::run_av_sync_suite_audit;
use crate::hyperwin_net_gpu::{set_user_gpu_preference, GpuPrefMode};
use crate::hyperwin_sniffnet_watch::load_sniffnet_watch;

pub const VLC_RC_DEFAULT_ADDR: &str = "127.0.0.1:4212";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VlcOptProfile {
    HdrDualDisplayGameMode,
    AcCinemaRtxVsr,
    BatteryIgpuSave,
    HdmiAvrPassthrough,
}

impl Default for VlcOptProfile {
    fn default() -> Self {
        Self::HdrDualDisplayGameMode
    }
}

impl VlcOptProfile {
    pub fn vlc_opt_profile_label(self) -> &'static str {
        match self {
            Self::HdrDualDisplayGameMode => {
                "HDR10 DUAL-DISPLAY GAME MODE (D3D11VA + LINEAR 10-BIT + IGPU)"
            }
            Self::AcCinemaRtxVsr => "AC CINEMA (RTX VSR SUPER + HDR10 + WASAPI)",
            Self::BatteryIgpuSave => "BATTERY ECO (IGPU QUICKSYNC)",
            Self::HdmiAvrPassthrough => "HDMI/AVR PASSTHROUGH (E-AC-3 + HDR10 LINEAR)",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct VlcInstallAudit {
    pub vlc_exe: Option<PathBuf>,
    pub vlcrc_path: Option<PathBuf>,
    pub backup_exists: bool,
    pub upscale_mode: String,
    pub hdr_mode: String,
    pub avcodec_hw: String,
    pub mmdevice_backend: String,
    pub passthrough: String,
    pub extraintf: String,
    pub file_caching: String,
    pub network_caching: String,
    pub audio_desync: String,
    pub optimized: bool,
}

#[derive(Clone, Debug, Default)]
pub struct VlcApplyReport {
    pub profile: String,
    pub vlcrc_path: PathBuf,
    pub backup_path: PathBuf,
    pub bt_desync_ms: i32,
    pub net_cache_ms: u32,
    pub gpu_pin_note: String,
    pub summary: String,
}

#[derive(Clone, Debug, Default)]
pub struct VlcLiveRcStatus {
    pub reachable: bool,
    pub playing: bool,
    pub raw_snippet: String,
}

fn vlc_opt_find_exe() -> Option<PathBuf> {
    for p in [
        r"C:\Program Files\VideoLAN\VLC\vlc.exe",
        r"C:\Program Files (x86)\VideoLAN\VLC\vlc.exe",
    ] {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    None
}

fn vlc_opt_find_vlcrc() -> Option<PathBuf> {
    let appdata = std::env::var_os("APPDATA")?;
    let p = PathBuf::from(appdata).join("vlc").join("vlcrc");
    if p.is_file() {
        Some(p)
    } else {
        None
    }
}

fn vlc_opt_backup_path(vlcrc: &Path) -> PathBuf {
    vlcrc.with_file_name("vlcrc.hyperwin.bak")
}

/// Inspects active `vlc.exe`, `vlcrc`, backup status, and key performance/quality settings.
pub fn vlc_opt_audit_install() -> VlcInstallAudit {
    let vlc_exe = vlc_opt_find_exe();
    let vlcrc_path = vlc_opt_find_vlcrc();
    let mut audit = VlcInstallAudit {
        backup_exists: vlcrc_path
            .as_ref()
            .map(|p| vlc_opt_backup_path(p).is_file())
            .unwrap_or(false),
        vlc_exe,
        vlcrc_path: vlcrc_path.clone(),
        ..Default::default()
    };
    if let Some(ref p) = vlcrc_path {
        if let Ok(txt) = std::fs::read_to_string(p) {
            for line in txt.lines() {
                let t = line.trim();
                if t.is_empty() || t.starts_with('#') || t.starts_with('[') {
                    continue;
                }
                if let Some((k, v)) = t.split_once('=') {
                    match k.trim() {
                        "d3d11-upscale-mode" => audit.upscale_mode = v.trim().to_string(),
                        "d3d11-hdr-mode" => audit.hdr_mode = v.trim().to_string(),
                        "avcodec-hw" => audit.avcodec_hw = v.trim().to_string(),
                        "mmdevice-backend" => audit.mmdevice_backend = v.trim().to_string(),
                        "mmdevice-passthrough" => audit.passthrough = v.trim().to_string(),
                        "extraintf" => audit.extraintf = v.trim().to_string(),
                        "file-caching" => audit.file_caching = v.trim().to_string(),
                        "network-caching" => audit.network_caching = v.trim().to_string(),
                        "audio-desync" => audit.audio_desync = v.trim().to_string(),
                        _ => {}
                    }
                }
            }
        }
    }
    audit.optimized = (audit.upscale_mode == "linear" || audit.upscale_mode == "super")
        && audit.hdr_mode == "auto"
        && audit.avcodec_hw == "d3d11va"
        && audit.mmdevice_backend == "wasapi";
    audit
}

/// Pure section-aware `vlcrc` patcher (idempotent; preserves all other user preferences).
pub fn vlc_opt_patch_vlcrc_text(
    src: &str,
    profile: VlcOptProfile,
    bt_desync_ms: i32,
    net_cache_ms: u32,
) -> String {
    let (upscale, hw_dec, hdr_mode, pass_mode, file_cache) = match profile {
        VlcOptProfile::HdrDualDisplayGameMode => ("linear", "d3d11va", "auto", "0", "1200"),
        VlcOptProfile::AcCinemaRtxVsr => ("super", "d3d11va", "auto", "0", "1200"),
        VlcOptProfile::BatteryIgpuSave => ("linear", "d3d11va", "auto", "0", "1800"),
        VlcOptProfile::HdmiAvrPassthrough => ("linear", "d3d11va", "auto", "2", "1200"),
    };
    let desync_s = bt_desync_ms.clamp(-1000, 1000).to_string();
    let net_s = net_cache_ms.clamp(500, 6000).to_string();

    let desired: &[(&str, &str, &str)] = &[
        ("direct3d11", "direct3d11-hw-blending", "1"),
        ("direct3d11", "d3d11-upscale-mode", upscale),
        ("direct3d11", "d3d11-hdr-mode", hdr_mode),
        ("avcodec", "avcodec-dr", "1"),
        ("avcodec", "avcodec-fast", "0"),
        ("avcodec", "avcodec-hw", hw_dec),
        ("avcodec", "avcodec-threads", "0"),
        ("mmdevice", "mmdevice-backend", "wasapi"),
        ("mmdevice", "mmdevice-passthrough", pass_mode),
        ("oldrc", "rc-host", VLC_RC_DEFAULT_ADDR),
        ("core", "vout", "direct3d11"),
        ("core", "aout", "mmdevice"),
        ("core", "extraintf", "oldrc"),
        ("core", "skip-frames", "0"),
        ("core", "drop-late-frames", "1"),
        ("core", "file-caching", file_cache),
        ("core", "network-caching", &net_s),
        ("core", "audio-desync", &desync_s),
    ];

    let mut applied = vec![false; desired.len()];
    let mut section = String::new();
    let mut out_lines: Vec<String> = Vec::with_capacity(src.lines().count() + 16);

    for line in src.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            if let Some(end) = t.find(']') {
                section = t[1..end].trim().to_string();
            }
            out_lines.push(line.to_string());
            continue;
        }
        let uncommented = t.strip_prefix('#').unwrap_or(t);
        if let Some((k_raw, _)) = uncommented.split_once('=') {
            let k = k_raw.trim();
            if let Some(idx) = desired.iter().position(|(sec, key, _)| *sec == section && *key == k) {
                if !applied[idx] {
                    out_lines.push(format!("{}={}", k, desired[idx].2));
                    applied[idx] = true;
                    continue;
                }
            }
        }
        out_lines.push(line.to_string());
    }

    // Append any missing keys cleanly under their section header
    for (idx, &(sec, key, val)) in desired.iter().enumerate() {
        if !applied[idx] {
            out_lines.push(String::new());
            out_lines.push(format!("[{}]", sec));
            out_lines.push(format!("{}={}", key, val));
        }
    }
    let mut result = out_lines.join("\r\n");
    result.push_str("\r\n");
    result
}

/// Backs up stock `vlcrc` (once), applies the selected HyperWin profile, pins GPU preference,
/// and syncs Sniffnet jitter caching + active Bluetooth audio lip-sync delay.
pub fn vlc_opt_apply_now(profile: VlcOptProfile) -> Result<VlcApplyReport, String> {
    let vlcrc_path = vlc_opt_find_vlcrc()
        .ok_or_else(|| "VLC vlcrc not found (run VLC once first)".to_string())?;
    let backup_path = vlc_opt_backup_path(&vlcrc_path);
    if !backup_path.is_file() {
        std::fs::copy(&vlcrc_path, &backup_path)
            .map_err(|e| format!("backup vlcrc failed: {}", e))?;
    }

    let av_rep = run_av_sync_suite_audit();
    let bt_desync_ms = if av_rep.audio.bluetooth_active {
        -(av_rep.audio.net_av_offset_ms.round() as i32).clamp(-600, 600)
    } else {
        0
    };
    let sniff = load_sniffnet_watch();
    let net_cache_ms = if sniff.net_health_score < 70 || !sniff.issues.is_empty() {
        3000
    } else {
        1500
    };

    let src = std::fs::read_to_string(&vlcrc_path)
        .map_err(|e| format!("read vlcrc failed: {}", e))?;
    let patched = vlc_opt_patch_vlcrc_text(&src, profile, bt_desync_ms, net_cache_ms);
    let tmp = vlcrc_path.with_extension("vlcrc.tmp");
    std::fs::write(&tmp, patched.as_bytes()).map_err(|e| format!("write vlcrc tmp: {}", e))?;
    std::fs::rename(&tmp, &vlcrc_path).map_err(|e| format!("replace vlcrc: {}", e))?;

    let gpu_pin_note = if let Some(exe) = vlc_opt_find_exe() {
        let mode = match profile {
            VlcOptProfile::AcCinemaRtxVsr => GpuPrefMode::HighPerfDgpu,
            VlcOptProfile::HdrDualDisplayGameMode
            | VlcOptProfile::HdmiAvrPassthrough
            | VlcOptProfile::BatteryIgpuSave => GpuPrefMode::PowerSavingIgpu,
        };
        let ok = set_user_gpu_preference(&exe.to_string_lossy(), mode).is_ok();
        format!("GPU pin {}={}", mode.gpu_pref_code(), ok)
    } else {
        "vlc.exe not found".to_string()
    };

    let summary = format!(
        "VLC optimized [{}] | net_cache={}ms | bt_desync={}ms | {}",
        profile.vlc_opt_profile_label(),
        net_cache_ms,
        bt_desync_ms,
        gpu_pin_note
    );
    Ok(VlcApplyReport {
        profile: profile.vlc_opt_profile_label().to_string(),
        vlcrc_path,
        backup_path,
        bt_desync_ms,
        net_cache_ms,
        gpu_pin_note,
        summary,
    })
}

/// Restores stock `vlcrc` from `vlcrc.hyperwin.bak`.
pub fn vlc_opt_restore_backup() -> Result<String, String> {
    let vlcrc_path = vlc_opt_find_vlcrc()
        .ok_or_else(|| "VLC vlcrc not found".to_string())?;
    let backup_path = vlc_opt_backup_path(&vlcrc_path);
    if !backup_path.is_file() {
        return Err("No vlcrc.hyperwin.bak backup found".to_string());
    }
    std::fs::copy(&backup_path, &vlcrc_path)
        .map_err(|e| format!("restore vlcrc failed: {}", e))?;
    Ok(format!("Restored stock VLC config from {}", backup_path.display()))
}

/// Convenience summary wrapper for HyperWin Governor tray click.
pub fn vlc_opt_apply_auto_summary() -> String {
    match vlc_opt_apply_now(VlcOptProfile::HdrDualDisplayGameMode) {
        Ok(r) => r.summary,
        Err(e) => format!("VLC opt ERR: {}", e),
    }
}

/// Probes VLC loopback `oldrc` (`127.0.0.1:4212`) with a short non-blocking timeout.
pub fn vlc_opt_probe_live_rc(host_port: &str) -> VlcLiveRcStatus {
    let Ok(addr) = host_port.parse::<SocketAddr>() else {
        return VlcLiveRcStatus::default();
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(120)) else {
        return VlcLiveRcStatus::default();
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(120)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(120)));
    if stream.write_all(b"is_playing\n").is_err() {
        return VlcLiveRcStatus::default();
    }
    let mut buf = [0u8; 256];
    let n = stream.read(&mut buf).unwrap_or(0);
    let txt = String::from_utf8_lossy(&buf[..n]).trim().to_string();
    let playing = vlc_opt_parse_is_playing(&txt);
    VlcLiveRcStatus {
        reachable: true,
        playing,
        raw_snippet: txt,
    }
}

/// Parses `oldrc` `is_playing` reply (`1` = playing).
pub fn vlc_opt_parse_is_playing(resp: &str) -> bool {
    resp.lines().any(|ln| ln.trim() == "1")
}

/// Pushes a live audio desync offset (in ms) to a running VLC instance via loopback `oldrc`.
pub fn vlc_opt_push_live_desync_ms(host_port: &str, desync_ms: i32) -> bool {
    let Ok(addr) = host_port.parse::<SocketAddr>() else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(120)) else {
        return false;
    };
    let _ = stream.set_write_timeout(Some(Duration::from_millis(120)));
    let cmd = format!("audiodelay {}\n", desync_ms.clamp(-1000, 1000));
    stream.write_all(cmd.as_bytes()).is_ok()
}

/// Applies the requested profile and launches VLC with D3D11 zero-copy + RTX VSR + loopback RC.
pub fn vlc_opt_launch_boosted(media: Option<&Path>, profile: VlcOptProfile) -> Result<String, String> {
    let rep = vlc_opt_apply_now(profile)?;
    let exe = vlc_opt_find_exe().ok_or_else(|| "vlc.exe not found".to_string())?;
    let mut cmd = Command::new(&exe);
    cmd.args([
        "--avcodec-hw=d3d11va",
        "--vout=direct3d11",
        "--d3d11-hdr-mode=auto",
        "--direct3d11-hw-blending",
        "--extraintf=oldrc",
        &format!("--rc-host={}", VLC_RC_DEFAULT_ADDR),
    ]);
    if profile == VlcOptProfile::AcCinemaRtxVsr {
        cmd.arg("--d3d11-upscale-mode=super");
    } else {
        cmd.arg("--d3d11-upscale-mode=linear");
    }
    if let Some(m) = media {
        cmd.arg(m);
    }
    cmd.spawn().map_err(|e| format!("vlc launch failed: {}", e))?;
    Ok(format!("Launched boosted VLC | {}", rep.summary))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vlcrc_patch_is_idempotent_and_preserves_sections() {
        let sample = concat!(
            "[direct3d11] # Direct3D11 video output\r\n",
            "#direct3d11-hw-blending=1\r\n",
            "#d3d11-upscale-mode=linear\r\n",
            "#d3d11-hdr-mode=auto\r\n",
            "[avcodec]\r\n",
            "#avcodec-dr=1\r\n",
            "#avcodec-fast=0\r\n",
            "#avcodec-hw=any\r\n",
            "[mmdevice]\r\n",
            "#mmdevice-backend=any\r\n",
            "#mmdevice-passthrough=0\r\n",
            "[oldrc]\r\n",
            "#rc-host=\r\n",
            "[core]\r\n",
            "#vout=\r\n",
            "#aout=\r\n",
            "#extraintf=\r\n",
            "#skip-frames=0\r\n",
            "#drop-late-frames=1\r\n",
            "#file-caching=1000\r\n",
            "#network-caching=1000\r\n",
            "#audio-desync=0\r\n",
            "qt-privacy-ask=0\r\n",
        );
        let h1 = vlc_opt_patch_vlcrc_text(sample, VlcOptProfile::HdrDualDisplayGameMode, 0, 1500);
        assert!(h1.contains("d3d11-upscale-mode=linear"));
        assert!(h1.contains("d3d11-hdr-mode=auto"));
        assert!(h1.contains("direct3d11-hw-blending=1"));
        assert!(h1.contains("avcodec-dr=1"));
        assert!(h1.contains("avcodec-fast=0"));
        assert!(h1.contains("skip-frames=0"));
        assert!(h1.contains("drop-late-frames=1"));
        let h2 = vlc_opt_patch_vlcrc_text(&h1, VlcOptProfile::HdrDualDisplayGameMode, 0, 1500);
        assert_eq!(h1, h2);

        let p1 = vlc_opt_patch_vlcrc_text(sample, VlcOptProfile::AcCinemaRtxVsr, -120, 1500);
        assert!(p1.contains("d3d11-upscale-mode=super"));
        assert!(p1.contains("avcodec-hw=d3d11va"));
        assert!(p1.contains("mmdevice-backend=wasapi"));
        assert!(p1.contains("audio-desync=-120"));
        assert!(p1.contains("network-caching=1500"));
        assert!(p1.contains("qt-privacy-ask=0"));
        let p2 = vlc_opt_patch_vlcrc_text(&p1, VlcOptProfile::AcCinemaRtxVsr, -120, 1500);
        assert_eq!(p1, p2);
    }

    #[test]
    fn oldrc_is_playing_parser_works() {
        assert!(vlc_opt_parse_is_playing("1\r\n> "));
        assert!(!vlc_opt_parse_is_playing("0\r\n> "));
    }
}
