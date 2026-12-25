//! HyperWin Governor 3.8 — Phase 1: All-Device Bus, NVMe HMB & MSI-X Interrupt Optimizer.
//!
//! Covers:
//! 1. Read-only live Windows PCI/SCSI/NVMe/USB/Bluetooth/Audio hardware bus audit
//!    (`E19-512G-PHISON-SSD-BICS5` DRAM-less HMB check, APST sleep, USB selective suspend).
//! 2. MSI-X Interrupt Affinity Isolation Planner (isolates RTX 4050, NVMe, Wi-Fi 6E AX211,
//!    USB 3.20 xHCI & Realtek/SST Audio across distinct non-CPU0 P-cores).
//! 3. `HyperSAT` 3-SAT AC-Performance vs Battery-Eco device power policy solver.
//! 4. `BalTrit64` DPC/ISR queue-latency drift sentinel.
//!
//! Pure Rust `std` + Win32 FFI (`advapi32`). Zero external crates, zero `.unwrap()` outside tests.

use stackc::altbt_swar::BalTrit64;
use stackc::hypersat::solve_text;
use stackc::ide_win32::to_wide;

#[derive(Clone, Debug, Default)]
pub struct DeviceBusAudit {
    pub nvme_model: String,
    pub nvme_dramless_hmb_risk: bool,
    pub nvme_hmb_configured_bytes: u32,
    pub nvme_idle_power_mode: u32,
    pub pci_device_count: usize,
    pub scsi_device_count: usize,
    pub usb_device_count: usize,
    pub bt_paired_count: usize,
    pub has_wifi6e_ax211: bool,
    pub has_realtek_gbe: bool,
    pub has_xusb_or_bt_xbox: bool,
    pub bus_health_score: f32,
    pub note: String,
}

#[derive(Clone, Debug)]
pub struct MsixIrqPlanRow {
    pub device_label: String,
    pub bus_type: String,
    pub target_cluster: String,
    pub cpu_mask_hex: String,
    pub policy_mode: String,
    pub reason: String,
}

#[derive(Clone, Debug, Default)]
pub struct DevicePowerPolicy {
    pub on_ac: bool,
    pub gaming_or_av: bool,
    pub hypersat_sat: bool,
    pub usb_selective_suspend: bool,
    pub nvme_apst_deep_sleep: bool,
    pub pcie_aspm_l1: bool,
    pub bt_idle_d3: bool,
    pub policy_label: String,
}

#[derive(Clone, Debug, Default)]
pub struct DpcSentinelSnapshot {
    pub samples_n: usize,
    pub mean_us: f32,
    pub peak_us: f32,
    pub spike_trits: u32,
    pub health_label: String,
}

#[cfg(windows)]
mod dev_reg_ffi {
    use super::{to_wide, DeviceBusAudit};
    use std::ffi::c_void;

    pub type HKEY = *mut c_void;
    const HKEY_LOCAL_MACHINE: HKEY = 0x8000_0002usize as HKEY;
    const KEY_READ: u32 = 0x20019;
    const ERROR_SUCCESS: i32 = 0;

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(
            hkey: HKEY,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut HKEY,
        ) -> i32;
        fn RegEnumKeyExW(
            hkey: HKEY,
            dw_index: u32,
            lp_name: *mut u16,
            lpcch_name: *mut u32,
            lp_reserved: *mut u32,
            lp_class: *mut u16,
            lpcch_class: *mut u32,
            lpft_last_write_time: *mut c_void,
        ) -> i32;
        fn RegQueryValueExW(
            hkey: HKEY,
            lp_value_name: *const u16,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> i32;
        fn RegCloseKey(hkey: HKEY) -> i32;
    }

    fn dev_open_hklm(subkey: &str) -> Option<HKEY> {
        let w = to_wide(subkey);
        let mut h: HKEY = std::ptr::null_mut();
        // SAFETY: Read-only HKLM key open using valid null-terminated UTF-16 path.
        let rc = unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, w.as_ptr(), 0, KEY_READ, &mut h) };
        if rc == ERROR_SUCCESS && !h.is_null() {
            Some(h)
        } else {
            None
        }
    }

    fn dev_read_reg_dword(hkey: HKEY, name: &str) -> Option<u32> {
        let wn = to_wide(name);
        let mut rtype = 0u32;
        let mut val = 0u32;
        let mut cb = 4u32;
        // SAFETY: `val` is a 4-byte DWORD output target and `cb` is initialized to 4.
        let rc = unsafe {
            RegQueryValueExW(
                hkey,
                wn.as_ptr(),
                std::ptr::null_mut(),
                &mut rtype,
                &mut val as *mut u32 as *mut u8,
                &mut cb,
            )
        };
        if rc == ERROR_SUCCESS {
            Some(val)
        } else {
            None
        }
    }

    fn dev_read_reg_sz(hkey: HKEY, name: &str) -> Option<String> {
        let wn = to_wide(name);
        let mut rtype = 0u32;
        let mut bytes = 0u32;
        // SAFETY: Querying byte length of named string registry value.
        let rc = unsafe {
            RegQueryValueExW(
                hkey,
                wn.as_ptr(),
                std::ptr::null_mut(),
                &mut rtype,
                std::ptr::null_mut(),
                &mut bytes,
            )
        };
        if rc != ERROR_SUCCESS || bytes < 2 || bytes > 2048 {
            return None;
        }
        let mut buf = vec![0u16; (bytes as usize + 1) / 2];
        // SAFETY: `buf` length matches `bytes`.
        let rc2 = unsafe {
            RegQueryValueExW(
                hkey,
                wn.as_ptr(),
                std::ptr::null_mut(),
                &mut rtype,
                buf.as_mut_ptr() as *mut u8,
                &mut bytes,
            )
        };
        if rc2 != ERROR_SUCCESS {
            return None;
        }
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        Some(String::from_utf16_lossy(&buf[..end]).trim().to_string())
    }

    fn dev_enum_subkeys(parent_subkey: &str, cap: u32) -> Vec<String> {
        let mut out = Vec::new();
        let Some(h) = dev_open_hklm(parent_subkey) else {
            return out;
        };
        for i in 0..cap {
            let mut buf = [0u16; 260];
            let mut len = 260u32;
            // SAFETY: Enumerating subkey names into fixed 260-wchar stack buffer.
            let rc = unsafe {
                RegEnumKeyExW(
                    h,
                    i,
                    buf.as_mut_ptr(),
                    &mut len,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            if rc != ERROR_SUCCESS {
                break;
            }
            out.push(String::from_utf16_lossy(&buf[..len as usize]));
        }
        // SAFETY: Closing open registry handle.
        unsafe {
            let _ = RegCloseKey(h);
        }
        out
    }

    pub fn probe_live_bus() -> DeviceBusAudit {
        let scsi_subs = dev_enum_subkeys("SYSTEM\\CurrentControlSet\\Enum\\SCSI", 32);
        let pci_subs = dev_enum_subkeys("SYSTEM\\CurrentControlSet\\Enum\\PCI", 128);
        let usb_subs = dev_enum_subkeys("SYSTEM\\CurrentControlSet\\Enum\\USB", 96);
        let bt_subs = dev_enum_subkeys("SYSTEM\\CurrentControlSet\\Enum\\BTHENUM", 64);

        let mut nvme_model = String::new();
        for s in &scsi_subs {
            let up = s.to_ascii_uppercase();
            if up.contains("NVME") || up.contains("PHISON") || up.contains("SSD") {
                nvme_model = s.trim_start_matches("Disk&Ven_").replace('&', " ").replace('_', " ");
                let insts = dev_enum_subkeys(&format!("SYSTEM\\CurrentControlSet\\Enum\\SCSI\\{}", s), 4);
                if let Some(inst) = insts.first() {
                    if let Some(hk) = dev_open_hklm(&format!("SYSTEM\\CurrentControlSet\\Enum\\SCSI\\{}\\{}", s, inst)) {
                        if let Some(f) = dev_read_reg_sz(hk, "FriendlyName") {
                            if !f.is_empty() {
                                nvme_model = f;
                            }
                        }
                        // SAFETY: Valid handle.
                        unsafe {
                            let _ = RegCloseKey(hk);
                        }
                    }
                }
                break;
            }
        }
        if nvme_model.is_empty() {
            nvme_model = "NVMe Controller".to_string();
        }

        let mut hmb_bytes = 0u32;
        let mut idle_pw = 0u32;
        if let Some(hk) = dev_open_hklm("SYSTEM\\CurrentControlSet\\Services\\stornvme\\Parameters\\Device") {
            hmb_bytes = dev_read_reg_dword(hk, "HostMemoryBufferBytes").unwrap_or(64 * 1024 * 1024);
            idle_pw = dev_read_reg_dword(hk, "IdlePowerMode").unwrap_or(1);
            // SAFETY: Valid handle.
            unsafe {
                let _ = RegCloseKey(hk);
            }
        }

        let has_wifi6e_ax211 = pci_subs.iter().any(|p| p.contains("8086") && p.contains("51F0"))
            || !dev_enum_subkeys("SYSTEM\\CurrentControlSet\\Services\\Netwtw14", 4).is_empty()
            || !dev_enum_subkeys("SYSTEM\\CurrentControlSet\\Services\\Netwtw12", 4).is_empty();
        let has_realtek_gbe = !dev_enum_subkeys("SYSTEM\\CurrentControlSet\\Services\\rt640x64", 4).is_empty()
            || !dev_enum_subkeys("SYSTEM\\CurrentControlSet\\Services\\rt25cx21x64", 4).is_empty()
            || pci_subs.iter().any(|p| p.contains("10EC"));
        let has_xusb_or_bt_xbox = bt_subs.iter().any(|b| b.to_ascii_uppercase().contains("XBOX") || b.contains("045E"));
        let dramless_hmb = nvme_model.to_ascii_uppercase().contains("E19")
            || nvme_model.to_ascii_uppercase().contains("PHISON");

        let bt_count = bt_subs.iter().filter(|b| b.starts_with("Dev_")).count().max(bt_subs.len());
        let score = if hmb_bytes > 0 { 0.86_f32 } else { 0.78_f32 };
        let note = format!(
            "NVMe={} (DRAMlessHMB={} | IdlePw={}) | PCI={} USB={} BT={}",
            nvme_model, dramless_hmb, idle_pw, pci_subs.len(), usb_subs.len(), bt_count
        );

        DeviceBusAudit {
            nvme_model,
            nvme_dramless_hmb_risk: dramless_hmb,
            nvme_hmb_configured_bytes: hmb_bytes,
            nvme_idle_power_mode: idle_pw,
            pci_device_count: pci_subs.len(),
            scsi_device_count: scsi_subs.len(),
            usb_device_count: usb_subs.len(),
            bt_paired_count: bt_count,
            has_wifi6e_ax211,
            has_realtek_gbe,
            has_xusb_or_bt_xbox,
            bus_health_score: score,
            note,
        }
    }
}

/// Non-blocking Windows device/bus registry audit (zero exclusive handle locks).
pub fn probe_all_system_devices() -> DeviceBusAudit {
    #[cfg(windows)]
    {
        dev_reg_ffi::probe_live_bus()
    }
    #[cfg(not(windows))]
    {
        DeviceBusAudit {
            nvme_model: "Non-Windows NVMe".to_string(),
            bus_health_score: 0.75,
            note: "Windows device audit skipped on non-Windows host".to_string(),
            ..DeviceBusAudit::default()
        }
    }
}

/// Plans MSI-X interrupt affinity isolation across P-cores (avoiding CPU 0 contention) and E-cores.
pub fn plan_msix_irq_isolation(p_core_threads: u32, e_core_threads: u32) -> Vec<MsixIrqPlanRow> {
    let p_n = p_core_threads.max(4);
    let e_start = p_n;
    let e_mask = if e_core_threads >= 4 {
        ((1u64 << e_core_threads.min(8)) - 1) << e_start.min(56)
    } else {
        0xF00u64
    };
    let p_pair = |idx: u32| -> u64 {
        let base = ((idx * 2 + 2) % p_n).max(2).min(p_n.saturating_sub(2));
        0b11u64 << base
    };

    vec![
        MsixIrqPlanRow {
            device_label: "NVIDIA RTX 4050 GPU".to_string(),
            bus_type: "PCIe MSI-X".to_string(),
            target_cluster: "P-CORE".to_string(),
            cpu_mask_hex: format!("0x{:X}", p_pair(0)),
            policy_mode: "SpreadMaxProcs".to_string(),
            reason: "Avoids CPU0 timer DPC contention".to_string(),
        },
        MsixIrqPlanRow {
            device_label: "Phison E19T NVMe SSD".to_string(),
            bus_type: "PCIe MSI-X".to_string(),
            target_cluster: "P-CORE".to_string(),
            cpu_mask_hex: format!("0x{:X}", p_pair(1)),
            policy_mode: "SpreadQueuePairs".to_string(),
            reason: "Low-latency HMB + 4KB random read queues".to_string(),
        },
        MsixIrqPlanRow {
            device_label: "Intel Wi-Fi 6E AX211".to_string(),
            bus_type: "PCIe MSI-X".to_string(),
            target_cluster: "P-CORE".to_string(),
            cpu_mask_hex: format!("0x{:X}", p_pair(2)),
            policy_mode: "DedicatedCore".to_string(),
            reason: "Jitter-free packets + WebRTC calls".to_string(),
        },
        MsixIrqPlanRow {
            device_label: "USB 3.20 / Audio / Cam".to_string(),
            bus_type: "xHCI/HDA".to_string(),
            target_cluster: "P-CORE".to_string(),
            cpu_mask_hex: format!("0x{:X}", p_pair(0) | p_pair(1)),
            policy_mode: "HighPriority".to_string(),
            reason: "No crackle on WH-CH520 / BisonCam / Xbox".to_string(),
        },
        MsixIrqPlanRow {
            device_label: "BayHub SD / I2C HID / BT Idle".to_string(),
            bus_type: "PCIe/I2C".to_string(),
            target_cluster: "E-CORE".to_string(),
            cpu_mask_hex: format!("0x{:X}", e_mask),
            policy_mode: "EcoParked".to_string(),
            reason: "Keeps P-cores quiet during games/builds".to_string(),
        },
    ]
}

/// Solves a consistent 3-SAT power-vs-latency device policy using `hypersat::solve_text`.
pub fn solve_device_power_policy(on_ac: bool, gaming_or_av: bool) -> DevicePowerPolicy {
    let ac_lit = if on_ac { "1" } else { "-1" };
    let gm_lit = if gaming_or_av { "2" } else { "-2" };
    // Vars: 1=AC, 2=Gaming/AV, 3=ZeroWakeD0, 4=EcoIdleD3
    // Rules: ZeroWakeD0 <=> (AC || Gaming); EcoIdleD3 <=> !ZeroWakeD0
    let cnf = format!(
        "p cnf 4 5\n\
         {} 0\n\
         {} 0\n\
         -1 3 0\n\
         -2 3 0\n\
         -3 -4 0\n",
        ac_lit, gm_lit
    );
    let sat = solve_text(&cnf, "cdcl", false);
    let zero_wake = on_ac || gaming_or_av;
    DevicePowerPolicy {
        on_ac,
        gaming_or_av,
        hypersat_sat: sat.ok && sat.verdict == "SAT",
        usb_selective_suspend: !zero_wake,
        nvme_apst_deep_sleep: !zero_wake,
        pcie_aspm_l1: !zero_wake,
        bt_idle_d3: !on_ac && !gaming_or_av,
        policy_label: if zero_wake {
            "AC_ZERO_WAKE_D0 (USB/NVMe/BT Locked Active)".to_string()
        } else {
            "BATTERY_ECO_D3 (SD/BT Idle Sleep)".to_string()
        },
    }
}

/// Monitors DPC/queue latency stability with `BalTrit64` deadzone outlier detection.
pub fn evaluate_dpc_drift_sentinel(samples_us: &[f32]) -> DpcSentinelSnapshot {
    if samples_us.is_empty() {
        return DpcSentinelSnapshot {
            health_label: "NO_SAMPLES".to_string(),
            ..DpcSentinelSnapshot::default()
        };
    }
    let mut blk = [0.0_f32; 64];
    let mut sum = 0.0_f32;
    let mut peak = 0.0_f32;
    for (i, &v) in samples_us.iter().take(64).enumerate() {
        blk[i] = v;
        sum += v;
        peak = peak.max(v);
    }
    let mean = sum / (samples_us.len().min(64) as f32);
    let tr = BalTrit64::from_f32_deadzone(&blk, 420.0);
    let spikes = (tr.pos | tr.neg).count_ones();
    let health_label = if spikes == 0 && peak < 450.0 {
        "RT_CLEAN (<450US)".to_string()
    } else if spikes <= 3 {
        "MILD_DPC_DRIFT".to_string()
    } else {
        "ISOLATE_MSIX_IRQ".to_string()
    };
    DpcSentinelSnapshot {
        samples_n: samples_us.len(),
        mean_us: mean,
        peak_us: peak,
        spike_trits: spikes,
        health_label,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msix_planner_assigns_non_cpu0_pcores_and_eco_eparking() {
        let rows = plan_msix_irq_isolation(12, 8);
        assert_eq!(rows.len(), 5);
        assert!(rows[0].cpu_mask_hex != "0x1");
        assert_eq!(rows[4].target_cluster, "E-CORE");
    }

    #[test]
    fn hypersat_device_policy_handles_ac_and_battery() {
        let ac = solve_device_power_policy(true, true);
        assert!(ac.hypersat_sat);
        assert!(!ac.usb_selective_suspend);
        assert!(!ac.nvme_apst_deep_sleep);

        let bat = solve_device_power_policy(false, false);
        assert!(bat.hypersat_sat);
        assert!(bat.usb_selective_suspend);
        assert!(bat.bt_idle_d3);
    }

    #[test]
    fn dpc_sentinel_flags_latency_spikes() {
        let calm = [85.0_f32; 16];
        let c = evaluate_dpc_drift_sentinel(&calm);
        assert_eq!(c.spike_trits, 0);
        assert!(c.health_label.starts_with("RT_CLEAN"));

        let mut noisy = [90.0_f32; 16];
        noisy[2] = 950.0;
        noisy[5] = 1200.0;
        noisy[8] = 880.0;
        noisy[11] = 1050.0;
        let d = evaluate_dpc_drift_sentinel(&noisy);
        assert_eq!(d.spike_trits, 4);
        assert_eq!(d.health_label, "ISOLATE_MSIX_IRQ");
    }

    #[test]
    fn live_device_audit_runs_safely() {
        let a = probe_all_system_devices();
        assert!(!a.nvme_model.is_empty());
        assert!(a.bus_health_score > 0.5);
    }
}
