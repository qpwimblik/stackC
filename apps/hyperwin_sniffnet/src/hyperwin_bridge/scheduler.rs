//! Alder Lake P/E-core topology discovery and Win11 EcoQoS worker pinning.

use std::sync::OnceLock;

use stackc::deep_hw::{detect_foreground_build_tool, probe_hardware};
use stackc_hyperwin::hyperwin_core::compute_pe_masks;

#[derive(Clone, Debug)]
pub struct HwSchedInfo {
    pub p_mask: usize,
    pub e_mask: usize,
    pub logical_cpus: usize,
    pub simd_isa: String,
}

static HW_INFO: OnceLock<HwSchedInfo> = OnceLock::new();

pub fn hw_sched_info() -> &'static HwSchedInfo {
    HW_INFO.get_or_init(|| {
        let hw = probe_hardware(80, 40);
        let (p_mask, e_mask) = compute_pe_masks(&hw);
        HwSchedInfo {
            p_mask,
            e_mask,
            logical_cpus: hw.logical_cpus,
            simd_isa: hw.simd_isa,
        }
    })
}

/// Pins the calling background thread (capture / rDNS / telemetry) onto
/// Alder Lake E-cores and enables Win11 EcoQoS power throttling.
pub fn pin_background_worker() -> bool {
    let info = hw_sched_info();
    pcap::pin_current_thread_ecore_ecoqos(info.e_mask)
}

/// Returns `true` when a heavy compiler/build tool is currently foregrounded.
pub fn is_foreground_build_or_heavy() -> bool {
    detect_foreground_build_tool().is_some()
}
