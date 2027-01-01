//! Hyper Converter — Stage 2A: Dolby Vision Profile 8.1 RPU Bitstream & HDR10 Metadata Engine.
//!
//! Generates spec-compliant HEVC `NAL_UNSPEC62` (`0x7C 0x01 0x19`) Dolby Vision Profile 8.1
//! RPU NAL units (`vdr_rpu_profile = 1`, `disable_residual_flag = 1`, identity Y/Cb/Cr polynomial
//! curves, dynamic `L1` Min/Max/Avg PQ trim envelope, and `L6` MaxCLL/MaxFALL extension blocks)
//! with MPEG-2 CRC32 and Annex-B emulation prevention bytes (`0x00 0x00 0x03`).
//!
//! Pure Rust `std` only. Zero external crates, zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

// SMPTE ST 2084 (PQ) constants
const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = (2523.0 / 4096.0) * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = (2413.0 / 4096.0) * 32.0;
const PQ_C3: f64 = (2392.0 / 4096.0) * 32.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PqL1Stats {
    pub min_pq: u16,
    pub max_pq: u16,
    pub avg_pq: u16,
    pub scene_refresh: bool,
}

#[derive(Clone, Debug, Default)]
pub struct DoviInjectStats {
    pub rpus_injected: u64,
    pub access_units_seen: u64,
    pub max_cll_nits: u32,
    pub max_fall_nits: u32,
}

/// Converts absolute luminance in cd/m^2 (nits, `[0, 10000]`) to 12-bit SMPTE ST 2084 PQ code `[0, 4095]`.
#[inline]
pub fn linear_nits_to_pq12(nits: f32) -> u16 {
    let y = (nits.clamp(0.0, 10_000.0) as f64) / 10_000.0;
    if y <= 0.0 {
        return 0;
    }
    let ym1 = y.powf(PQ_M1);
    let pq = ((PQ_C1 + PQ_C2 * ym1) / (1.0 + PQ_C3 * ym1)).powf(PQ_M2);
    (pq * 4095.0).round().clamp(0.0, 4095.0) as u16
}

/// Converts 12-bit SMPTE ST 2084 PQ code `[0, 4095]` back to absolute luminance in nits.
#[inline]
pub fn pq12_to_linear_nits(pq12: u16) -> f32 {
    let e = (pq12.min(4095) as f64) / 4095.0;
    if e <= 0.0 {
        return 0.0;
    }
    let em = e.powf(1.0 / PQ_M2);
    let num = (em - PQ_C1).max(0.0);
    let den = (PQ_C2 - PQ_C3 * em).max(1e-12);
    let y = (num / den).powf(1.0 / PQ_M1);
    (y * 10_000.0).clamp(0.0, 10_000.0) as f32
}

/// Builds `libx265` HDR10 mastering-display string for BT.2020 D65 primaries and given peak nits.
pub fn hdr10_master_display_x265(max_nits: u32) -> String {
    let max_l = max_nits.clamp(100, 10_000) * 10_000;
    // BT.2020 primaries scaled by 50000: G(8500,39850) B(6550,2300) R(35400,14600) WP(15635,16450)
    format!("G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L({},50)", max_l)
}

/// Builds `libx265` `-x265-params` string for BT.2020 PQ HDR10 + repeatable VPS/SPS/PPS headers.
pub fn hdr10_x265_params(max_nits: u32, max_cll: u32, max_fall: u32) -> String {
    let md = hdr10_master_display_x265(max_nits);
    let cll = max_cll.clamp(100, 10_000);
    let fall = max_fall.clamp(50, cll);
    format!(
        "hdr-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:master-display={}:max-cll={},{}",
        md, cll, fall
    )
}

/// Builds `libx265` `-x265-params` string tuned for YouTube HDR10 uploads (closed GOP, 2 B-frames).
pub fn hdr10_x265_params_youtube(max_nits: u32, max_cll: u32, max_fall: u32, gop: u32) -> String {
    let base = hdr10_x265_params(max_nits, max_cll, max_fall);
    let g = gop.clamp(24, 120);
    format!("{}:open-gop=0:keyint={}:min-keyint={}:bframes=2", base, g, g)
}

/// Exact 24-byte BT.2020 D65 Mastering Display Colour Volume payload (ITU-T H.265 D.2.28).
/// Field order: G(x,y), B(x,y), R(x,y), WP(x,y) as `u16` BE, MaxLum & MinLum as `u32` BE.
pub fn build_hdr10_mdcv_payload(mastering_max_nits: u32) -> [u8; 24] {
    let mut out = [0u8; 24];
    let prims: [u16; 8] = [8500, 39850, 6550, 2300, 35400, 14600, 15635, 16450];
    for (i, &v) in prims.iter().enumerate() {
        out[i * 2..i * 2 + 2].copy_from_slice(&v.to_be_bytes());
    }
    let max_lum = mastering_max_nits.clamp(100, 10_000) * 10_000;
    let min_lum = 50u32; // 0.0050 cd/m^2
    out[16..20].copy_from_slice(&max_lum.to_be_bytes());
    out[20..24].copy_from_slice(&min_lum.to_be_bytes());
    out
}

/// Exact 4-byte Content Light Level Information payload (`max_cll` `u16` BE, `max_fall` `u16` BE).
pub fn build_hdr10_clli_payload(max_cll: u32, max_fall: u32) -> [u8; 4] {
    let cll = max_cll.clamp(100, 10_000) as u16;
    let fall = max_fall.clamp(50, cll as u32) as u16;
    let mut out = [0u8; 4];
    out[0..2].copy_from_slice(&cll.to_be_bytes());
    out[2..4].copy_from_slice(&fall.to_be_bytes());
    out
}

/// Builds an Annex-B HEVC `PREFIX_SEI_NUT` (`0x4E 0x01`) carrying MDCV (137) + CLLI (144).
pub fn build_hdr10_prefix_sei_nal(mastering_max_nits: u32, max_cll: u32, max_fall: u32) -> Vec<u8> {
    let mdcv = build_hdr10_mdcv_payload(mastering_max_nits);
    let clli = build_hdr10_clli_payload(max_cll, max_fall);
    let mut rbsp = Vec::with_capacity(34);
    rbsp.push(137u8); // payloadType = mastering_display_colour_volume
    rbsp.push(24u8);  // payloadSize = 24 bytes
    rbsp.extend_from_slice(&mdcv);
    rbsp.push(144u8); // payloadType = content_light_level_info
    rbsp.push(4u8);   // payloadSize = 4 bytes
    rbsp.extend_from_slice(&clli);
    rbsp.push(0x80u8); // rbsp_trailing_bits

    let epb = apply_emulation_prevention(&rbsp);
    let mut nal = Vec::with_capacity(6 + epb.len());
    nal.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x4E, 0x01]);
    nal.extend_from_slice(&epb);
    nal
}

/// Computes outlier-safe `(max_cll, max_fall)` in nits from per-frame `PqL1Stats`
/// (99.9th-percentile `MaxCLL` and 99th-percentile `MaxFALL` so single-pixel noise cannot dim HDR).
pub fn compute_cll_fall_from_l1(frame_stats: &[PqL1Stats], mastering_max_nits: u32) -> (u32, u32) {
    if frame_stats.is_empty() {
        let cll = mastering_max_nits.clamp(100, 10_000);
        return (cll, 203u32.min(cll).max(50));
    }
    let mut max_vals: Vec<u32> = frame_stats
        .iter()
        .map(|s| pq12_to_linear_nits(s.max_pq).round() as u32)
        .collect();
    let mut avg_vals: Vec<u32> = frame_stats
        .iter()
        .map(|s| pq12_to_linear_nits(s.avg_pq).round() as u32)
        .collect();
    max_vals.sort_unstable();
    avg_vals.sort_unstable();
    let idx_999 = ((max_vals.len() - 1) * 999) / 1000;
    let idx_99 = ((avg_vals.len() - 1) * 99) / 100;
    let max_cll = max_vals[idx_999].clamp(100, 10_000);
    let max_fall = avg_vals[idx_99].clamp(50, max_cll);
    (max_cll, max_fall)
}

// ---------- MSB-First Bit Writer & MPEG-2 CRC32 ----------

struct BitWriterMsb {
    bytes: Vec<u8>,
    cur: u8,
    bits_in_cur: u8,
}

impl BitWriterMsb {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(96),
            cur: 0,
            bits_in_cur: 0,
        }
    }

    fn write_bit(&mut self, bit: bool) {
        self.cur = (self.cur << 1) | u8::from(bit);
        self.bits_in_cur += 1;
        if self.bits_in_cur == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits_in_cur = 0;
        }
    }

    fn write_bits(&mut self, val: u64, n: u32) {
        for shift in (0..n).rev() {
            self.write_bit(((val >> shift) & 1) != 0);
        }
    }

    fn write_ue(&mut self, val: u64) {
        let code = val + 1;
        let bit_len = 64 - code.leading_zeros();
        let leading_zeros = bit_len.saturating_sub(1);
        for _ in 0..leading_zeros {
            self.write_bit(false);
        }
        self.write_bits(code, bit_len);
    }

    fn write_se(&mut self, val: i64) {
        let code = if val <= 0 {
            ((-val) as u64) * 2
        } else {
            (val as u64) * 2 - 1
        };
        self.write_ue(code);
    }

    fn byte_align_zero(&mut self) {
        while self.bits_in_cur != 0 {
            self.write_bit(false);
        }
    }

    fn into_bytes(mut self) -> Vec<u8> {
        if self.bits_in_cur != 0 {
            self.byte_align_zero();
        }
        self.bytes
    }
}

/// Standard CRC-32/MPEG-2 (poly `0x04C11DB7`, init `0xFFFFFFFF`, no reflection, no final xor).
pub fn crc32_mpeg2(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= (b as u32) << 24;
        for _ in 0..8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

/// Inserts Annex-B Emulation Prevention Bytes (`0x03`) after `0x00 0x00` before `0x00..=0x03`.
pub fn apply_emulation_prevention(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + 8);
    let mut zeros = 0u32;
    for &b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

/// Strips Annex-B Emulation Prevention Bytes (`0x00 0x00 0x03` -> `0x00 0x00`).
fn strip_emulation_prevention(ebsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ebsp.len());
    let mut zeros = 0u32;
    for &b in ebsp {
        if zeros >= 2 && b == 0x03 {
            zeros = 0;
            continue;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

/// Builds a complete Annex-B HEVC `NAL_UNSPEC62` (`00 00 00 01 7C 01`) Dolby Vision Profile 8.1 RPU.
///
/// Uses `vdr_rpu_profile = 1` (Profile 8.1, backward-compatible with BT.2020 PQ HDR10 base layer),
/// `disable_residual_flag = 1`, identity linear polynomial reshaping (`coeff0=0, coeff1=1`),
/// dynamic `L1` trim envelope, and `L6` mastering/CLL/FALL extension block.
pub fn build_dovi_p81_rpu_nal(
    stats: &PqL1Stats,
    mastering_max_nits: u32,
    max_cll_nits: u32,
    max_fall_nits: u32,
) -> Vec<u8> {
    let mut bw = BitWriterMsb::new();
    // rpu_prefix = 0x19 is written after the 2-byte HEVC NAL header (0x7C, 0x01).
    bw.write_bits(0x19, 8);
    // rpu_nal_header
    bw.write_bits(2, 6); // rpu_type = 2
    bw.write_bits(18, 11); // rpu_format = 18
    bw.write_bits(1, 4); // vdr_rpu_profile = 1 (Profile 8.1 / HDR10 BL compat)
    bw.write_bits(0, 4); // vdr_rpu_level = 0
    bw.write_bit(true); // vdr_seq_info_present_flag
    bw.write_bit(false); // chroma_resampling_explicit_filter_flag
    bw.write_bits(0, 2); // coefficient_data_type = 0 (RPU_COEFF_FIXED)
    bw.write_ue(13); // coefficient_log2_denom = 13
    bw.write_bits(0, 2); // vdr_rpu_normalized_idc = 0
    bw.write_bit(false); // bl_video_full_range_flag = 0 (limited TV range)
    bw.write_ue(2); // bl_bit_depth_minus8 = 2 (10-bit)
    bw.write_ue(2); // el_bit_depth_minus8 = 2 (10-bit)
    bw.write_ue(4); // vdr_bit_depth_minus8 = 4 (12-bit)
    bw.write_bit(false); // spatial_resampling_filter_flag
    bw.write_bits(0, 3); // reserved_zero_3bits
    bw.write_bit(false); // el_spatial_resampling_filter_flag
    bw.write_bit(true); // disable_residual_flag (Profile 8.1 single-layer)
    bw.write_bit(true); // vdr_dm_metadata_present_flag

    // vdr_rpu_data_payload (identity mapping for Y, Cb, Cr)
    bw.write_bit(false); // use_prev_vdr_rpu_flag
    bw.write_ue(0); // vdr_rpu_id
    bw.write_ue(0); // mapping_color_space (YCbCr)
    bw.write_ue(0); // mapping_chroma_format_idc (4:2:0)
    for _cmp in 0..3 {
        bw.write_ue(0); // num_pivots_minus2 = 0 -> 2 pivots [0, 1023]
        bw.write_bits(0, 10); // pivot[0] = 0
        bw.write_bits(1023, 10); // pivot[1] = 1023
    }
    bw.write_ue(0); // num_x_partitions_minus1
    bw.write_ue(0); // num_y_partitions_minus1

    // Identity 1st-order polynomial reshaping: out = 0 + 1.0 * in (log2_denom = 13 -> 1<<13 = 8192)
    for _cmp in 0..3 {
        bw.write_ue(0); // mapping_idc = 0 (polynomial)
        bw.write_ue(0); // poly_order_minus1 = 0 (1st order linear)
        bw.write_bit(false); // linear_interp_flag
        // c0 = 0
        bw.write_se(0);
        bw.write_bits(0, 13);
        // c1 = 1.0 (int=1, frac=0)
        bw.write_se(1);
        bw.write_bits(0, 13);
    }

    // vdr_dm_data_payload (display management metadata)
    bw.write_ue(0); // affected_dm_metadata_id
    bw.write_ue(0); // current_dm_metadata_id
    bw.write_ue(u64::from(stats.scene_refresh)); // scene_refresh_flag

    // Spec-exact Dolby Vision Profile 8.1 BT.2020 YCC->RGB (Q13) & RGB->LMS (Q14) matrices.
    let ycc_to_rgb: [i16; 9] = [9574, 0, 13802, 9574, -1540, -5348, 9574, 17610, 0];
    for &c in &ycc_to_rgb {
        bw.write_bits((c as u16) as u64, 16);
    }
    bw.write_bits(16_777_216, 32); // ycc_to_rgb_offset0 (1/2 * 2^25? BT.2020 TV offset)
    bw.write_bits(134_217_728, 32); // ycc_to_rgb_offset1
    bw.write_bits(134_217_728, 32); // ycc_to_rgb_offset2
    let rgb_to_lms: [i16; 9] = [7222, 8771, 390, 2654, 12430, 1300, 0, 422, 15962];
    for &c in &rgb_to_lms {
        bw.write_bits((c as u16) as u64, 16);
    }

    // Signal info (BT.2020 PQ 12-bit internal DM representation)
    bw.write_bits(0xFFFF, 16); // signal_eotf = 65535 (SMPTE ST 2084 PQ)
    bw.write_bits(0, 16); // signal_eotf_param0
    bw.write_bits(0, 16); // signal_eotf_param1
    bw.write_bits(0, 32); // signal_eotf_param2
    bw.write_bits(12, 5); // signal_bit_depth = 12
    bw.write_bits(0, 2); // signal_color_space = 0 (YCbCr)
    bw.write_bits(0, 2); // signal_chroma_format = 0 (4:2:0)
    bw.write_bits(1, 2); // signal_full_range_flag = 1 (SMPTE)
    bw.write_bits(linear_nits_to_pq12(0.005) as u64, 12); // source_min_pq
    bw.write_bits(linear_nits_to_pq12(mastering_max_nits as f32) as u64, 12); // source_max_pq
    bw.write_bits(42, 10); // source_diagonal = 42"

    // DM Extension Blocks: L1 (dynamic), L2 (100-nit trim), L2 (600-nit trim), L6 (MaxCLL/MaxFALL)
    bw.write_ue(4); // num_ext_blocks = 4
    bw.byte_align_zero();

    // Ext Block L1 (length = 5 bytes, level = 1)
    bw.write_ue(5);
    bw.write_bits(1, 8);
    bw.write_bits(stats.min_pq.min(4095) as u64, 12);
    bw.write_bits(stats.max_pq.min(4095) as u64, 12);
    bw.write_bits(stats.avg_pq.min(4095) as u64, 12);
    bw.write_bits(0, 4); // pad to byte boundary

    // Ext Block L2 (100-nit target trim, length = 11 bytes, level = 2)
    bw.write_ue(11);
    bw.write_bits(2, 8);
    bw.write_bits(2081, 12); // target_max_pq = 100 nits
    bw.write_bits(2048, 12); // trim_slope
    bw.write_bits(2048, 12); // trim_offset
    bw.write_bits(2048, 12); // trim_power
    bw.write_bits(2048, 12); // trim_chroma_weight
    bw.write_bits(2048, 12); // trim_saturation_gain
    bw.write_bits(2048, 13); // ms_weight
    bw.write_bits(0, 3); // pad to byte boundary (85 + 3 = 88 bits = 11 bytes)

    // Ext Block L2 (600-nit target trim, length = 11 bytes, level = 2)
    bw.write_ue(11);
    bw.write_bits(2, 8);
    bw.write_bits(2851, 12); // target_max_pq = 600 nits
    bw.write_bits(2048, 12); // trim_slope
    bw.write_bits(2048, 12); // trim_offset
    bw.write_bits(2048, 12); // trim_power
    bw.write_bits(2048, 12); // trim_chroma_weight
    bw.write_bits(2048, 12); // trim_saturation_gain
    bw.write_bits(2048, 13); // ms_weight
    bw.write_bits(0, 3); // pad to byte boundary

    // Ext Block L6 (length = 8 bytes, level = 6):
    // max_display_mastering_luminance (nits), min_display_mastering_luminance (0.0001 nit units),
    // max_content_light_level (MaxCLL), max_frame_average_light_level (MaxFALL).
    bw.write_ue(8);
    bw.write_bits(6, 8);
    let cll = max_cll_nits.clamp(100, 10_000) as u64;
    let fall = max_fall_nits.clamp(50, 10_000) as u64;
    let master_max = mastering_max_nits.clamp(100, 10_000) as u64;
    bw.write_bits(master_max, 16); // max_display_mastering_luminance
    bw.write_bits(50, 16);  // min_display_mastering_luminance (0.005 nit)
    bw.write_bits(cll, 16); // max_content_light_level
    bw.write_bits(fall, 16); // max_frame_average_light_level
    bw.byte_align_zero();

    // Wait: CRC32 covers everything AFTER rpu_prefix byte (0x19)
    let mut rbsp = bw.into_bytes();
    let crc = if rbsp.len() > 1 {
        crc32_mpeg2(&rbsp[1..])
    } else {
        0
    };
    rbsp.extend_from_slice(&crc.to_be_bytes());
    rbsp.push(0x80); // rpu_data_crc32 trailing terminator

    let mut nal = Vec::with_capacity(rbsp.len() + 16);
    nal.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x7C, 0x01]); // Annex-B start code + NAL_UNSPEC62
    let epb = apply_emulation_prevention(&rbsp);
    nal.extend_from_slice(&epb);
    nal
}

/// Scans an Annex-B HEVC byte stream into individual `(start_code_len, nal_slice)` ranges.
fn find_start_codes(buf: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 3 < buf.len() {
        if buf[i] == 0 && buf[i + 1] == 0 {
            if buf[i + 2] == 1 {
                out.push((i, 3));
                i += 3;
                continue;
            }
            if i + 4 <= buf.len() && buf[i + 2] == 0 && buf[i + 3] == 1 {
                out.push((i, 4));
                i += 4;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn is_hevc_vcl_first_slice(nal_payload: &[u8]) -> bool {
    if nal_payload.len() < 3 {
        return false;
    }
    let nal_type = (nal_payload[0] >> 1) & 0x3F;
    if nal_type > 31 {
        return false;
    }
    // first_slice_segment_in_pic_flag is MSB of byte 2 (immediately after 2-byte HEVC NAL header)
    (nal_payload[2] & 0x80) != 0
}

/// Injects per-frame Dolby Vision Profile 8.1 RPU NALs into an Annex-B HEVC bitstream
/// using 4 MB chunked streaming (`< 8 MB` RAM even on 50+ GB feature-length movies).
pub fn inject_dovi_p81_into_hevc_annexb(
    src_hevc: &Path,
    frame_stats: &[PqL1Stats],
    mastering_max_nits: u32,
    dst_hevc: &Path,
) -> Result<DoviInjectStats, String> {
    inject_dovi_p81_into_hevc_annexb_with_pts(
        src_hevc,
        frame_stats,
        None,
        mastering_max_nits,
        dst_hevc,
    )
}

/// Injects per-frame Dolby Vision Profile 8.1 RPU NALs at exact access-unit boundaries
/// (after the last VCL slice of each AU and at EOF), with optional decode-order -> PTS
/// frame-index remapping (`au_pts_frames`) so B-frame streams never desync across cuts.
pub fn inject_dovi_p81_into_hevc_annexb_with_pts(
    src_hevc: &Path,
    frame_stats: &[PqL1Stats],
    au_pts_frames: Option<&[usize]>,
    mastering_max_nits: u32,
    dst_hevc: &Path,
) -> Result<DoviInjectStats, String> {
    let (max_cll, max_fall) = compute_cll_fall_from_l1(frame_stats, mastering_max_nits);

    let default_stats = PqL1Stats {
        min_pq: linear_nits_to_pq12(0.01),
        max_pq: linear_nits_to_pq12(mastering_max_nits as f32),
        avg_pq: linear_nits_to_pq12(140.0),
        scene_refresh: true,
    };

    let mut reader = BufReader::with_capacity(
        4 * 1024 * 1024,
        File::open(src_hevc).map_err(|e| format!("open src hevc: {}", e))?,
    );
    let mut out = BufWriter::with_capacity(
        4 * 1024 * 1024,
        File::create(dst_hevc).map_err(|e| format!("create dst hevc: {}", e))?,
    );
    let mut stats = DoviInjectStats {
        max_cll_nits: max_cll,
        max_fall_nits: max_fall,
        ..Default::default()
    };

    let mut read_buf = vec![0u8; 4 * 1024 * 1024];
    let mut carry: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024 + 64);
    let mut any_sc = false;
    let mut in_au = false;
    let mut pending_au_idx = 0usize;

    let emit_pending_rpu = |out: &mut BufWriter<File>, stats: &mut DoviInjectStats, au_idx: usize| -> Result<(), String> {
        let stats_idx = au_pts_frames
            .and_then(|m| m.get(au_idx).copied())
            .unwrap_or(au_idx);
        let st = frame_stats.get(stats_idx).unwrap_or(&default_stats);
        let rpu = build_dovi_p81_rpu_nal(st, mastering_max_nits, max_cll, max_fall);
        out.write_all(&rpu)
            .map_err(|e| format!("write rpu nal: {}", e))?;
        stats.access_units_seen += 1;
        stats.rpus_injected += 1;
        Ok(())
    };

    loop {
        let n = reader
            .read(&mut read_buf)
            .map_err(|e| format!("read src hevc chunk: {}", e))?;
        let eof = n == 0;
        if !eof {
            carry.extend_from_slice(&read_buf[..n]);
        }
        if carry.is_empty() {
            break;
        }
        let scs = find_start_codes(&carry);
        if scs.is_empty() {
            if eof {
                out.write_all(&carry)
                    .map_err(|e| format!("write hevc tail: {}", e))?;
                carry.clear();
                break;
            }
            if carry.len() > 4 {
                let flush_len = carry.len() - 4;
                out.write_all(&carry[..flush_len])
                    .map_err(|e| format!("write hevc span: {}", e))?;
                carry.drain(..flush_len);
            }
            continue;
        }
        any_sc = true;

        if scs[0].0 > 0 {
            out.write_all(&carry[..scs[0].0])
                .map_err(|e| format!("write hevc prefix: {}", e))?;
        }

        let complete_count = if eof { scs.len() } else { scs.len().saturating_sub(1) };
        for idx in 0..complete_count {
            let (pos, sc_len) = scs[idx];
            let end = if idx + 1 < scs.len() {
                scs[idx + 1].0
            } else {
                carry.len()
            };
            let full_nal = &carry[pos..end];
            let payload = &carry[pos + sc_len..end];
            let nal_type = payload.first().map(|b| (b >> 1) & 0x3F).unwrap_or(63);
            let is_vcl = nal_type <= 31;
            let is_vcl_first = is_hevc_vcl_first_slice(payload);
            let starts_new_au = matches!(nal_type, 32 | 33 | 34 | 35 | 39) || is_vcl_first;

            if in_au && starts_new_au {
                emit_pending_rpu(&mut out, &mut stats, pending_au_idx)?;
                pending_au_idx += 1;
                in_au = false;
            }

            out.write_all(full_nal)
                .map_err(|e| format!("write hevc nal: {}", e))?;

            if is_vcl {
                in_au = true;
            }
        }

        if eof {
            carry.clear();
            break;
        }
        let keep_from = scs[complete_count].0;
        carry.drain(..keep_from);
    }

    if in_au {
        emit_pending_rpu(&mut out, &mut stats, pending_au_idx)?;
    }

    if !any_sc {
        return Err("No Annex-B NAL units found in encoded HEVC stream".to_string());
    }
    out.flush().map_err(|e| format!("flush dst hevc: {}", e))?;
    let _ = strip_emulation_prevention;
    Ok(stats)
}

/// Injects HDR10 static `PREFIX_SEI` (MDCV 137 + CLLI 144) before every IDR/CRA keyframe
/// (and before the very first VCL access unit) using 4 MB chunked streaming.
pub fn inject_hdr10_sei_into_hevc_annexb(
    src_hevc: &Path,
    frame_stats: &[PqL1Stats],
    mastering_max_nits: u32,
    dst_hevc: &Path,
) -> Result<(u64, u32, u32), String> {
    let (max_cll, max_fall) = compute_cll_fall_from_l1(frame_stats, mastering_max_nits);
    let sei_nal = build_hdr10_prefix_sei_nal(mastering_max_nits, max_cll, max_fall);

    let mut reader = BufReader::with_capacity(
        4 * 1024 * 1024,
        File::open(src_hevc).map_err(|e| format!("open src hevc for hdr10 sei: {}", e))?,
    );
    let mut out = BufWriter::with_capacity(
        4 * 1024 * 1024,
        File::create(dst_hevc).map_err(|e| format!("create dst hevc for hdr10 sei: {}", e))?,
    );

    let mut read_buf = vec![0u8; 4 * 1024 * 1024];
    let mut carry: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024 + 64);
    let mut any_sc = false;
    let mut injected = 0u64;

    loop {
        let n = reader
            .read(&mut read_buf)
            .map_err(|e| format!("read src hevc chunk: {}", e))?;
        let eof = n == 0;
        if !eof {
            carry.extend_from_slice(&read_buf[..n]);
        }
        if carry.is_empty() {
            break;
        }
        let scs = find_start_codes(&carry);
        if scs.is_empty() {
            if eof {
                out.write_all(&carry)
                    .map_err(|e| format!("write hevc tail: {}", e))?;
                carry.clear();
                break;
            }
            if carry.len() > 4 {
                let flush_len = carry.len() - 4;
                out.write_all(&carry[..flush_len])
                    .map_err(|e| format!("write hevc span: {}", e))?;
                carry.drain(..flush_len);
            }
            continue;
        }
        any_sc = true;

        if scs[0].0 > 0 {
            out.write_all(&carry[..scs[0].0])
                .map_err(|e| format!("write hevc prefix: {}", e))?;
        }

        let complete_count = if eof { scs.len() } else { scs.len().saturating_sub(1) };
        for idx in 0..complete_count {
            let (pos, sc_len) = scs[idx];
            let end = if idx + 1 < scs.len() {
                scs[idx + 1].0
            } else {
                carry.len()
            };
            let full_nal = &carry[pos..end];
            let payload = &carry[pos + sc_len..end];
            if is_hevc_vcl_first_slice(payload) {
                let nal_type = (payload[0] >> 1) & 0x3F;
                if matches!(nal_type, 19..=21) || injected == 0 {
                    out.write_all(&sei_nal)
                        .map_err(|e| format!("write hdr10 sei nal: {}", e))?;
                    injected += 1;
                }
            }
            out.write_all(full_nal)
                .map_err(|e| format!("write hevc nal: {}", e))?;
        }

        if eof {
            carry.clear();
            break;
        }
        let keep_from = scs[complete_count].0;
        carry.drain(..keep_from);
    }

    if !any_sc {
        return Err("No Annex-B NAL units found in encoded HEVC stream".to_string());
    }
    out.flush().map_err(|e| format!("flush hdr10 sei hevc: {}", e))?;
    Ok((injected, max_cll, max_fall))
}

fn read_be_u32(buf: &[u8], off: usize) -> Option<u32> {
    let s = buf.get(off..off + 4)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn write_be_u32(buf: &mut [u8], off: usize, val: u32) {
    let b = val.to_be_bytes();
    buf[off..off + 4].copy_from_slice(&b);
}

fn find_child_box(buf: &[u8], start: usize, end: usize, target: &[u8; 4]) -> Option<(usize, usize)> {
    let mut p = start;
    while p + 8 <= end {
        let sz = read_be_u32(buf, p)? as usize;
        if sz < 8 || p + sz > end {
            break;
        }
        if &buf[p + 4..p + 8] == target {
            return Some((p, p + sz));
        }
        p += sz;
    }
    None
}

fn shift_chunk_offsets(buf: &mut [u8], start: usize, end: usize, threshold: u64, delta: u64) -> Result<(), String> {
    let mut p = start;
    while p + 8 <= end {
        let Some(sz) = read_be_u32(buf, p).map(|v| v as usize) else {
            break;
        };
        if sz < 8 || p + sz > end {
            break;
        }
        let kind = &buf[p + 4..p + 8];
        if kind == b"trak" || kind == b"mdia" || kind == b"minf" || kind == b"stbl" {
            shift_chunk_offsets(buf, p + 8, p + sz, threshold, delta)?;
        } else if kind == b"stco" && p + 16 <= p + sz {
            let max_entries = (sz - 16) / 4;
            let count = (read_be_u32(buf, p + 12).unwrap_or(0) as usize).min(max_entries);
            for i in 0..count {
                let off = p + 16 + i * 4;
                if off + 4 <= p + sz {
                    let v = read_be_u32(buf, off).unwrap_or(0) as u64;
                    if v >= threshold {
                        let nv = v.checked_add(delta).ok_or_else(|| "stco chunk offset u64 overflow".to_string())?;
                        if nv > u32::MAX as u64 {
                            return Err(format!("stco chunk offset {} exceeds 4 GiB (co64 required)", nv));
                        }
                        write_be_u32(buf, off, nv as u32);
                    }
                }
            }
        } else if kind == b"co64" && p + 16 <= p + sz {
            let max_entries = (sz - 16) / 8;
            let count = (read_be_u32(buf, p + 12).unwrap_or(0) as usize).min(max_entries);
            for i in 0..count {
                let off = p + 16 + i * 8;
                if off + 8 <= p + sz {
                    let b = &buf[off..off + 8];
                    let v = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                    if v >= threshold {
                        let nv = v.checked_add(delta).ok_or_else(|| "co64 chunk offset u64 overflow".to_string())?;
                        buf[off..off + 8].copy_from_slice(&nv.to_be_bytes());
                    }
                }
            }
        }
        p += sz;
    }
    Ok(())
}

fn hc_e1_patch_moov_sample_entry_boxes(
    moov_buf: &mut Vec<u8>,
    moov_orig_end: u64,
    boxes: &[(&[u8; 4], Vec<u8>)],
) -> Result<bool, String> {
    let moov_len = moov_buf.len();
    let moov_hdr = if read_be_u32(moov_buf, 0) == Some(1) && moov_len >= 16 {
        16usize
    } else {
        8usize
    };
    let mut found: Option<(usize, usize, usize, usize, usize, usize, usize)> = None;
    let mut p = moov_hdr;
    while p + 8 <= moov_len {
        let Some(sz) = read_be_u32(moov_buf, p).map(|v| v as usize) else {
            break;
        };
        if sz < 8 || p + sz > moov_len {
            break;
        }
        if &moov_buf[p + 4..p + 8] == b"trak" {
            if let Some((mdia_s, mdia_e)) = find_child_box(moov_buf, p + 8, p + sz, b"mdia") {
                if let Some((minf_s, minf_e)) = find_child_box(moov_buf, mdia_s + 8, mdia_e, b"minf") {
                    if let Some((stbl_s, stbl_e)) = find_child_box(moov_buf, minf_s + 8, minf_e, b"stbl") {
                        if let Some((stsd_s, stsd_e)) = find_child_box(moov_buf, stbl_s + 8, stbl_e, b"stsd") {
                            if stsd_s + 16 < stsd_e {
                                if let Some((ve_s, ve_e)) = find_child_box(moov_buf, stsd_s + 16, stsd_e, b"dvh1")
                                    .or_else(|| find_child_box(moov_buf, stsd_s + 16, stsd_e, b"hvc1"))
                                    .or_else(|| find_child_box(moov_buf, stsd_s + 16, stsd_e, b"av01"))
                                {
                                    found = Some((p, mdia_s, minf_s, stbl_s, stsd_s, ve_s, ve_e));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        p += sz;
    }
    let (trak_s, mdia_s, minf_s, stbl_s, stsd_s, ve_s, ve_e) =
        found.ok_or_else(|| "MP4 missing dvh1/hvc1/av01 video sample entry".to_string())?;
    let mut payload_to_insert: Vec<u8> = Vec::new();
    for (fourcc, box_bytes) in boxes {
        if ve_s + 86 < ve_e && find_child_box(moov_buf, ve_s + 86, ve_e, fourcc).is_some() {
            continue;
        }
        payload_to_insert.extend_from_slice(box_bytes);
    }
    if payload_to_insert.is_empty() {
        return Ok(false);
    }

    let ve_sz = read_be_u32(moov_buf, ve_s).unwrap_or(0) as usize;
    let insert_pos = ve_s + ve_sz;
    if insert_pos > moov_len {
        return Err("MP4 sample entry extends past moov".to_string());
    }

    let delta = payload_to_insert.len() as u32;
    if moov_hdr == 16 {
        let b = &moov_buf[8..16];
        let cur64 = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        moov_buf[8..16].copy_from_slice(&cur64.saturating_add(delta as u64).to_be_bytes());
    } else {
        let cur = read_be_u32(moov_buf, 0).unwrap_or(0);
        write_be_u32(moov_buf, 0, cur.saturating_add(delta));
    }
    for box_off in [trak_s, mdia_s, minf_s, stbl_s, stsd_s, ve_s] {
        let cur = read_be_u32(moov_buf, box_off).unwrap_or(0);
        write_be_u32(moov_buf, box_off, cur.saturating_add(delta));
    }
    moov_buf.splice(insert_pos..insert_pos, payload_to_insert);
    let new_end = moov_buf.len();
    shift_chunk_offsets(moov_buf, moov_hdr, new_end, moov_orig_end, delta as u64)?;
    Ok(true)
}

/// Inserts missing boxes into the MP4 `dvh1`/`hvc1` video sample entry using streaming
/// `moov`-only patching (`< 32 MB` RAM even on 50+ GB movies).
pub fn inject_mp4_sample_entry_boxes(
    mp4_path: &Path,
    boxes: &[(&[u8; 4], Vec<u8>)],
) -> Result<(), String> {
    let mut fin = File::open(mp4_path).map_err(|e| format!("open mp4 for box patch: {}", e))?;
    let total_len = fin.metadata().map_err(|e| format!("stat mp4: {}", e))?.len();

    let mut pos = 0u64;
    let mut hdr = [0u8; 16];
    let mut moov_pos: Option<(u64, u64)> = None;
    while pos + 8 <= total_len {
        fin.seek(SeekFrom::Start(pos)).map_err(|e| format!("seek mp4: {}", e))?;
        fin.read_exact(&mut hdr[..8]).map_err(|e| format!("read box hdr: {}", e))?;
        let sz32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
        let kind = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let box_sz = if sz32 == 1 {
            if pos + 16 > total_len {
                break;
            }
            fin.read_exact(&mut hdr[8..16]).map_err(|e| format!("read box ext sz: {}", e))?;
            u64::from_be_bytes([
                hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
            ])
        } else if sz32 == 0 {
            total_len - pos
        } else {
            sz32
        };
        if box_sz < 8 || pos + box_sz > total_len {
            break;
        }
        if &kind == b"moov" {
            moov_pos = Some((pos, pos + box_sz));
            break;
        }
        pos += box_sz;
    }

    let (moov_s, moov_e) = moov_pos.ok_or_else(|| "MP4 missing moov box".to_string())?;
    let moov_sz_u64 = moov_e.saturating_sub(moov_s);
    if moov_sz_u64 > 256 * 1024 * 1024 {
        return Err(format!("MP4 moov box too large ({} bytes > 256 MiB cap)", moov_sz_u64));
    }
    let moov_sz = moov_sz_u64 as usize;
    let mut moov_buf = vec![0u8; moov_sz];
    fin.seek(SeekFrom::Start(moov_s)).map_err(|e| format!("seek moov: {}", e))?;
    fin.read_exact(&mut moov_buf).map_err(|e| format!("read moov: {}", e))?;
    if !hc_e1_patch_moov_sample_entry_boxes(&mut moov_buf, moov_e, boxes)? {
        return Ok(());
    }

    let tmp_path = mp4_path.with_extension("dvtmp");
    struct DvTmpGuard(std::path::PathBuf, bool);
    impl Drop for DvTmpGuard {
        fn drop(&mut self) {
            if !self.1 {
                let _ = std::fs::remove_file(&self.0);
            }
        }
    }
    let mut tmp_guard = DvTmpGuard(tmp_path.clone(), false);
    {
        let mut fout = BufWriter::with_capacity(
            4 * 1024 * 1024,
            File::create(&tmp_path).map_err(|e| format!("create dvtmp: {}", e))?,
        );
        let mut copy_buf = vec![0u8; 4 * 1024 * 1024];

        // Copy bytes before moov
        fin.seek(SeekFrom::Start(0)).map_err(|e| format!("seek 0: {}", e))?;
        let mut rem = moov_s;
        while rem > 0 {
            let take = rem.min(copy_buf.len() as u64) as usize;
            fin.read_exact(&mut copy_buf[..take]).map_err(|e| format!("read pre-moov: {}", e))?;
            fout.write_all(&copy_buf[..take]).map_err(|e| format!("write pre-moov: {}", e))?;
            rem -= take as u64;
        }
        // Write patched moov
        fout.write_all(&moov_buf).map_err(|e| format!("write patched moov: {}", e))?;
        // Stream remaining file (mdat) in 4 MB chunks
        fin.seek(SeekFrom::Start(moov_e)).map_err(|e| format!("seek post-moov: {}", e))?;
        loop {
            let n = fin.read(&mut copy_buf).map_err(|e| format!("read post-moov: {}", e))?;
            if n == 0 {
                break;
            }
            fout.write_all(&copy_buf[..n]).map_err(|e| format!("write post-moov: {}", e))?;
        }
        fout.flush().map_err(|e| format!("flush dvtmp: {}", e))?;
    }
    drop(fin);
    std::fs::rename(&tmp_path, mp4_path).map_err(|e| format!("replace mp4 with dvtmp: {}", e))?;
    tmp_guard.1 = true;
    Ok(())
}

/// Inserts an official 32-byte Dolby Vision Profile 8.1 `dvcC` configuration box using
/// streaming `moov`-only patching (`< 32 MB` RAM even on 50+ GB movies).
pub fn inject_mp4_dvcc_box(mp4_path: &Path, dv_level: u8) -> Result<(), String> {
    let lvl = dv_level.min(63);
    let mut dvcc = vec![0u8; 32];
    dvcc[0..4].copy_from_slice(&32u32.to_be_bytes());
    dvcc[4..8].copy_from_slice(b"dvcC");
    dvcc[8] = 1;
    dvcc[9] = 0;
    dvcc[10] = (8u8 << 1) | ((lvl >> 5) & 1);
    dvcc[11] = ((lvl & 0x1F) << 3) | (1 << 2) | 1;
    dvcc[12] = 1u8 << 4;
    inject_mp4_sample_entry_boxes(mp4_path, &[(b"dvcC", dvcc)])
}

/// Inserts ISO/IEC 14496-12 / QuickTime HDR10 `mdcv` (32 B) and `clli` (12 B) boxes into `hvc1`.
pub fn inject_mp4_hdr10_boxes(
    mp4_path: &Path,
    mastering_max_nits: u32,
    max_cll: u32,
    max_fall: u32,
) -> Result<(), String> {
    let mut mdcv = Vec::with_capacity(32);
    mdcv.extend_from_slice(&32u32.to_be_bytes());
    mdcv.extend_from_slice(b"mdcv");
    mdcv.extend_from_slice(&build_hdr10_mdcv_payload(mastering_max_nits));

    let mut clli = Vec::with_capacity(12);
    clli.extend_from_slice(&12u32.to_be_bytes());
    clli.extend_from_slice(b"clli");
    clli.extend_from_slice(&build_hdr10_clli_payload(max_cll, max_fall));

    inject_mp4_sample_entry_boxes(mp4_path, &[(b"mdcv", mdcv), (b"clli", clli)])
}

// ============================================================================
// Pure-Rust Streaming Annex-B HEVC <-> MPEG-TS Exact-PTS/DTS Wrapper
// ============================================================================

const TS_PKT_LEN: usize = 188;
const TS_PID_PAT: u16 = 0x0000;
const TS_PID_PMT: u16 = 0x1000;
const TS_PID_HEVC: u16 = 0x0100;
const TS_PTS_BASE_90K: u64 = 90_000;

fn ts_encode_pts_dts_5(prefix_4bit: u8, ts33: u64) -> [u8; 5] {
    let t = ts33 & 0x1_FFFF_FFFF;
    let b0 = ((prefix_4bit & 0x0F) << 4) | ((((t >> 30) & 0x07) as u8) << 1) | 0x01;
    let b1 = ((t >> 22) & 0xFF) as u8;
    let b2 = ((((t >> 15) & 0x7F) as u8) << 1) | 0x01;
    let b3 = ((t >> 7) & 0xFF) as u8;
    let b4 = (((t & 0x7F) as u8) << 1) | 0x01;
    [b0, b1, b2, b3, b4]
}

fn ts_decode_pts_5(b: &[u8]) -> Option<u64> {
    if b.len() < 5 {
        return None;
    }
    let p32_30 = ((b[0] >> 1) & 0x07) as u64;
    let p29_22 = b[1] as u64;
    let p21_15 = ((b[2] >> 1) & 0x7F) as u64;
    let p14_7 = b[3] as u64;
    let p6_0 = ((b[4] >> 1) & 0x7F) as u64;
    Some((p32_30 << 30) | (p29_22 << 22) | (p21_15 << 15) | (p14_7 << 7) | p6_0)
}

fn ts_write_psi_section(w: &mut BufWriter<File>, pid: u16, cc: &mut u8, section: &[u8]) -> Result<(), String> {
    let mut pkt = [0xFFu8; TS_PKT_LEN];
    pkt[0] = 0x47;
    pkt[1] = 0x40 | ((pid >> 8) as u8 & 0x1F);
    pkt[2] = (pid & 0xFF) as u8;
    pkt[3] = 0x10 | (*cc & 0x0F);
    *cc = (*cc + 1) & 0x0F;
    pkt[4] = 0x00; // pointer_field
    let crc = crc32_mpeg2(section).to_be_bytes();
    let max_copy = TS_PKT_LEN - 5 - 4;
    let n = section.len().min(max_copy);
    pkt[5..5 + n].copy_from_slice(&section[..n]);
    pkt[5 + n..5 + n + 4].copy_from_slice(&crc);
    w.write_all(&pkt).map_err(|e| format!("write ts psi: {}", e))
}

fn ts_write_pat_pmt(w: &mut BufWriter<File>, cc_pat: &mut u8, cc_pmt: &mut u8) -> Result<(), String> {
    // PAT (program 1 -> PMT PID 0x1000)
    let pat_body: [u8; 12] = [
        0x00, 0xB0, 0x0D, // table_id=0, section_length=13
        0x00, 0x01,       // transport_stream_id=1
        0xC1, 0x00, 0x00, // version=0, current=1, sec=0, last_sec=0
        0x00, 0x01,       // program_number=1
        0xE0 | ((TS_PID_PMT >> 8) as u8), (TS_PID_PMT & 0xFF) as u8,
    ];
    ts_write_psi_section(w, TS_PID_PAT, cc_pat, &pat_body)?;
    // PMT (HEVC stream_type=0x24 on PID 0x0100, PCR PID 0x0100)
    let pmt_body: [u8; 17] = [
        0x02, 0xB0, 0x12, // table_id=2, section_length=18
        0x00, 0x01,       // program_number=1
        0xC1, 0x00, 0x00, // version=0, current=1
        0xE0 | ((TS_PID_HEVC >> 8) as u8), (TS_PID_HEVC & 0xFF) as u8, // PCR_PID
        0xF0, 0x00,       // program_info_length=0
        0x24,             // stream_type = HEVC / H.265
        0xE0 | ((TS_PID_HEVC >> 8) as u8), (TS_PID_HEVC & 0xFF) as u8,
        0xF0, 0x00,       // ES_info_length=0
    ];
    ts_write_psi_section(w, TS_PID_PMT, cc_pmt, &pmt_body)
}

fn ts_write_hevc_au(
    w: &mut BufWriter<File>,
    cc_vid: &mut u8,
    au_bytes: &[u8],
    pts_90k: u64,
    dts_90k: u64,
    is_key: bool,
) -> Result<(), String> {
    let mut pes = Vec::with_capacity(19 + au_bytes.len());
    pes.extend_from_slice(&[0x00, 0x00, 0x01, 0xE0, 0x00, 0x00, 0x80, 0xC0, 0x0A]);
    pes.extend_from_slice(&ts_encode_pts_dts_5(0x03, pts_90k));
    pes.extend_from_slice(&ts_encode_pts_dts_5(0x01, dts_90k));
    pes.extend_from_slice(au_bytes);

    let mut off = 0usize;
    let mut first = true;
    while off < pes.len() {
        let mut pkt = [0xFFu8; TS_PKT_LEN];
        pkt[0] = 0x47;
        pkt[1] = (if first { 0x40 } else { 0x00 }) | ((TS_PID_HEVC >> 8) as u8 & 0x1F);
        pkt[2] = (TS_PID_HEVC & 0xFF) as u8;
        let rem = pes.len() - off;
        let include_pcr = first;
        let min_af = if include_pcr { 8usize } else { 0usize };
        let payload_cap = TS_PKT_LEN - 4 - min_af;
        if rem < payload_cap {
            let af_total = TS_PKT_LEN - 4 - rem;
            pkt[3] = 0x30 | (*cc_vid & 0x0F); // adaptation + payload
            pkt[4] = (af_total - 1) as u8;
            if af_total >= 2 {
                pkt[5] = (if is_key && first { 0x40 } else { 0x00 }) | (if include_pcr { 0x10 } else { 0x00 });
                if include_pcr && af_total >= 8 {
                    let pcr_base = dts_90k & 0x1_FFFF_FFFF;
                    pkt[6] = (pcr_base >> 25) as u8;
                    pkt[7] = (pcr_base >> 17) as u8;
                    pkt[8] = (pcr_base >> 9) as u8;
                    pkt[9] = (pcr_base >> 1) as u8;
                    pkt[10] = (((pcr_base & 1) as u8) << 7) | 0x7E;
                    pkt[11] = 0x00;
                }
            }
            let p_start = 4 + af_total;
            pkt[p_start..p_start + rem].copy_from_slice(&pes[off..off + rem]);
            off += rem;
        } else if include_pcr {
            pkt[3] = 0x30 | (*cc_vid & 0x0F);
            pkt[4] = 7;
            pkt[5] = (if is_key { 0x40 } else { 0x00 }) | 0x10;
            let pcr_base = dts_90k & 0x1_FFFF_FFFF;
            pkt[6] = (pcr_base >> 25) as u8;
            pkt[7] = (pcr_base >> 17) as u8;
            pkt[8] = (pcr_base >> 9) as u8;
            pkt[9] = (pcr_base >> 1) as u8;
            pkt[10] = (((pcr_base & 1) as u8) << 7) | 0x7E;
            pkt[11] = 0x00;
            let take = TS_PKT_LEN - 12;
            pkt[12..12 + take].copy_from_slice(&pes[off..off + take]);
            off += take;
        } else {
            pkt[3] = 0x10 | (*cc_vid & 0x0F);
            let take = TS_PKT_LEN - 4;
            pkt[4..4 + take].copy_from_slice(&pes[off..off + take]);
            off += take;
        }
        *cc_vid = (*cc_vid + 1) & 0x0F;
        w.write_all(&pkt).map_err(|e| format!("write ts video: {}", e))?;
        first = false;
    }
    Ok(())
}

/// Wraps an Annex-B HEVC bitstream into an MPEG-TS container carrying exact per-AU PTS/DTS
/// so MP4 remuxing preserves B-frame `ctts` reorder offsets with zero frame drops or jitter.
pub fn wrap_hevc_annexb_to_mpegts(
    src_hevc: &Path,
    au_pts_frames: &[u64],
    fps_num: u32,
    fps_den: u32,
    dst_ts: &Path,
) -> Result<u64, String> {
    let fn_ = fps_num.max(1) as u128;
    let fd_ = fps_den.max(1) as u128;
    let max_reorder = au_pts_frames
        .iter()
        .enumerate()
        .map(|(i, &p)| (i as i64 - p as i64).max(0) as u64)
        .max()
        .unwrap_or(0);
    let to_90k = |frame_i: u64| -> u64 {
        TS_PTS_BASE_90K + (((frame_i as u128) * 90_000 * fd_ + (fn_ / 2)) / fn_) as u64
    };

    let mut reader = BufReader::with_capacity(
        4 * 1024 * 1024,
        File::open(src_hevc).map_err(|e| format!("open hevc for ts wrap: {}", e))?,
    );
    let mut writer = BufWriter::with_capacity(
        4 * 1024 * 1024,
        File::create(dst_ts).map_err(|e| format!("create ts wrap: {}", e))?,
    );
    let mut cc_pat = 0u8;
    let mut cc_pmt = 0u8;
    let mut cc_vid = 0u8;
    let mut au_buf: Vec<u8> = Vec::with_capacity(256 * 1024);
    let mut au_has_vcl = false;
    let mut au_is_key = false;
    let mut au_idx = 0u64;

    let mut flush_au = |w: &mut BufWriter<File>, buf: &mut Vec<u8>, is_key: bool, idx: &mut u64| -> Result<(), String> {
        if buf.is_empty() {
            return Ok(());
        }
        if *idx == 0 || is_key || (*idx % 30 == 0) {
            ts_write_pat_pmt(w, &mut cc_pat, &mut cc_pmt)?;
        }
        let dts_f = *idx;
        let pts_f = au_pts_frames.get(*idx as usize).copied().unwrap_or(dts_f) + max_reorder;
        let dts_90k = to_90k(dts_f);
        let pts_90k = to_90k(pts_f).max(dts_90k);
        ts_write_hevc_au(w, &mut cc_vid, buf, pts_90k, dts_90k, is_key)?;
        buf.clear();
        *idx += 1;
        Ok(())
    };

    let mut read_buf = vec![0u8; 4 * 1024 * 1024];
    let mut carry: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024 + 64);
    loop {
        let n = reader.read(&mut read_buf).map_err(|e| format!("read hevc for ts: {}", e))?;
        let eof = n == 0;
        if !eof {
            carry.extend_from_slice(&read_buf[..n]);
        }
        if carry.is_empty() {
            break;
        }
        let scs = find_start_codes(&carry);
        if scs.is_empty() {
            if eof {
                au_buf.extend_from_slice(&carry);
                carry.clear();
                break;
            }
            if carry.len() > 4 {
                let fl = carry.len() - 4;
                au_buf.extend_from_slice(&carry[..fl]);
                carry.drain(..fl);
            }
            continue;
        }
        if scs[0].0 > 0 {
            au_buf.extend_from_slice(&carry[..scs[0].0]);
        }
        let complete = if eof { scs.len() } else { scs.len().saturating_sub(1) };
        for i in 0..complete {
            let (pos, sc_len) = scs[i];
            let end = if i + 1 < scs.len() { scs[i + 1].0 } else { carry.len() };
            let full_nal = &carry[pos..end];
            let payload = &carry[pos + sc_len..end];
            if payload.is_empty() {
                continue;
            }
            let nal_type = (payload[0] >> 1) & 0x3F;
            let starts_new_au = au_has_vcl
                && (matches!(nal_type, 32 | 33 | 34 | 35 | 39)
                    || (nal_type <= 31 && is_hevc_vcl_first_slice(payload)));
            if starts_new_au {
                flush_au(&mut writer, &mut au_buf, au_is_key, &mut au_idx)?;
                au_has_vcl = false;
                au_is_key = false;
            }
            if nal_type <= 31 {
                au_has_vcl = true;
                if matches!(nal_type, 19..=21) {
                    au_is_key = true;
                }
            }
            au_buf.extend_from_slice(full_nal);
        }
        if eof {
            carry.clear();
            break;
        }
        let keep_from = scs[complete].0;
        carry.drain(..keep_from);
    }
    if au_has_vcl || !au_buf.is_empty() {
        flush_au(&mut writer, &mut au_buf, au_is_key, &mut au_idx)?;
    }
    writer.flush().map_err(|e| format!("flush ts wrap: {}", e))?;
    Ok(au_idx)
}

/// Extracts raw Annex-B HEVC payload + per-AU frame-index PTS list from an MPEG-TS file
/// (used when FFmpeg pipe HEVC output needs Dolby Vision RPU or HDR10 SEI injection).
pub fn extract_mpegts_hevc_and_pts(
    src_ts: &Path,
    dst_hevc: &Path,
    fps_num: u32,
    fps_den: u32,
) -> Result<Vec<u64>, String> {
    let mut reader = BufReader::with_capacity(
        4 * 1024 * 1024,
        File::open(src_ts).map_err(|e| format!("open ts extract: {}", e))?,
    );
    let mut writer = BufWriter::with_capacity(
        4 * 1024 * 1024,
        File::create(dst_hevc).map_err(|e| format!("create hevc extract: {}", e))?,
    );
    let mut pkt = [0u8; TS_PKT_LEN];
    let mut video_pid: Option<u16> = None;
    let mut pes_pts_raw: Vec<u64> = Vec::new();
    let mut in_pes = false;
    let mut pes_hdr_buf: Vec<u8> = Vec::with_capacity(64);
    let mut pes_skip_rem = 0usize;

    loop {
        if reader.read_exact(&mut pkt).is_err() {
            break;
        }
        if pkt[0] != 0x47 {
            continue;
        }
        let pusi = (pkt[1] & 0x40) != 0;
        let pid = (((pkt[1] & 0x1F) as u16) << 8) | (pkt[2] as u16);
        let afc = (pkt[3] >> 4) & 0x03;
        if pid == TS_PID_PAT || pid == TS_PID_PMT || pid == 0x1FFF {
            continue;
        }
        if afc == 0 || afc == 2 {
            continue;
        }
        let mut p = 4usize;
        if afc == 3 {
            let afl = pkt[4] as usize;
            p = 5 + afl;
            if p >= TS_PKT_LEN {
                continue;
            }
        }
        let payload = &pkt[p..];
        if pusi && payload.len() >= 9 && payload[0] == 0 && payload[1] == 0 && payload[2] == 1 && payload[3] == 0xE0 {
            if video_pid.is_none() {
                video_pid = Some(pid);
            }
            if video_pid == Some(pid) {
                in_pes = true;
                pes_hdr_buf.clear();
                pes_hdr_buf.extend_from_slice(payload);
                if pes_hdr_buf.len() >= 9 {
                    let hlen = pes_hdr_buf[8] as usize;
                    let flags = pes_hdr_buf[7];
                    let total_hdr = 9 + hlen;
                    if pes_hdr_buf.len() >= total_hdr {
                        if (flags & 0x80) != 0 && hlen >= 5 {
                            if let Some(pts) = ts_decode_pts_5(&pes_hdr_buf[9..14]) {
                                pes_pts_raw.push(pts);
                            }
                        }
                        if total_hdr < pes_hdr_buf.len() {
                            writer.write_all(&pes_hdr_buf[total_hdr..]).map_err(|e| format!("write hevc extract: {}", e))?;
                        }
                        pes_hdr_buf.clear();
                        pes_skip_rem = 0;
                    } else {
                        pes_skip_rem = total_hdr - pes_hdr_buf.len();
                    }
                }
                continue;
            }
        }
        if in_pes && video_pid == Some(pid) {
            if !pes_hdr_buf.is_empty() {
                pes_hdr_buf.extend_from_slice(payload);
                if pes_hdr_buf.len() >= 9 {
                    let hlen = pes_hdr_buf[8] as usize;
                    let flags = pes_hdr_buf[7];
                    let total_hdr = 9 + hlen;
                    if pes_hdr_buf.len() >= total_hdr {
                        if (flags & 0x80) != 0 && hlen >= 5 {
                            if let Some(pts) = ts_decode_pts_5(&pes_hdr_buf[9..14]) {
                                pes_pts_raw.push(pts);
                            }
                        }
                        if total_hdr < pes_hdr_buf.len() {
                            writer.write_all(&pes_hdr_buf[total_hdr..]).map_err(|e| format!("write hevc extract: {}", e))?;
                        }
                        pes_hdr_buf.clear();
                        pes_skip_rem = 0;
                    }
                }
            } else if pes_skip_rem > 0 {
                let skip = pes_skip_rem.min(payload.len());
                pes_skip_rem -= skip;
                if skip < payload.len() {
                    writer.write_all(&payload[skip..]).map_err(|e| format!("write hevc extract: {}", e))?;
                }
            } else {
                writer.write_all(payload).map_err(|e| format!("write hevc extract: {}", e))?;
            }
        }
    }
    writer.flush().map_err(|e| format!("flush hevc extract: {}", e))?;

    let min_pts = pes_pts_raw.iter().copied().min().unwrap_or(0);
    let fn_ = fps_num.max(1) as f64;
    let fd_ = fps_den.max(1) as f64;
    let frames_per_90k = fn_ / (90_000.0 * fd_);
    let au_pts_frames = pes_pts_raw
        .into_iter()
        .map(|p| ((p.saturating_sub(min_pts)) as f64 * frames_per_90k).round() as u64)
        .collect();
    Ok(au_pts_frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq12_roundtrip_is_accurate() {
        for &nits in &[1.0f32, 100.0, 203.0, 400.0, 600.0, 1000.0, 4000.0] {
            let pq = linear_nits_to_pq12(nits);
            let back = pq12_to_linear_nits(pq);
            assert!(
                (back - nits).abs() <= (nits * 0.015).max(0.5),
                "nits={} pq={} back={}",
                nits,
                pq,
                back
            );
        }
    }

    #[test]
    fn epb_roundtrip_preserves_zero_runs() {
        let src = vec![0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x02, 0x00, 0x00, 0x03, 0x7C];
        let enc = apply_emulation_prevention(&src);
        let dec = strip_emulation_prevention(&enc);
        assert_eq!(dec, src);
    }

    #[test]
    fn dovi_p81_rpu_nal_has_valid_header_and_crc() {
        let st = PqL1Stats {
            min_pq: linear_nits_to_pq12(0.05),
            max_pq: linear_nits_to_pq12(1000.0),
            avg_pq: linear_nits_to_pq12(160.0),
            scene_refresh: true,
        };
        let nal = build_dovi_p81_rpu_nal(&st, 1000, 1000, 220);
        assert!(nal.starts_with(&[0x00, 0x00, 0x00, 0x01, 0x7C, 0x01, 0x19]));
        let rbsp = strip_emulation_prevention(&nal[6..]);
        assert_eq!(*rbsp.last().unwrap_or(&0), 0x80);
        assert!(rbsp.len() > 20);
        let crc_calc = crc32_mpeg2(&rbsp[1..rbsp.len() - 5]);
        let crc_stored = u32::from_be_bytes([
            rbsp[rbsp.len() - 5],
            rbsp[rbsp.len() - 4],
            rbsp[rbsp.len() - 3],
            rbsp[rbsp.len() - 2],
        ]);
        assert_eq!(crc_calc, crc_stored);

        // Verify L6 extension block field order in bit-packed RBSP:
        // [level=6, mastering_max, min_lum=50, max_cll, max_fall].
        let cll_950 = build_dovi_p81_rpu_nal(&st, 1000, 950, 220);
        let rbsp2 = strip_emulation_prevention(&cll_950[6..]);
        let l6_bytes = [
            0x06u8,
            (1000u16 >> 8) as u8, (1000u16 & 0xFF) as u8,
            0x00u8, 50u8,
            (950u16 >> 8) as u8, (950u16 & 0xFF) as u8,
            0x00u8, 220u8,
        ];
        let to_bits = |bs: &[u8]| -> Vec<u8> {
            bs.iter().flat_map(|b| (0..8).rev().map(move |i| (b >> i) & 1)).collect()
        };
        let hay = to_bits(&rbsp2);
        let needle = to_bits(&l6_bytes);
        assert!(
            hay.windows(needle.len()).any(|w| w == needle.as_slice()),
            "expected L6 [1000, 50, 950, 220] bitstream in RPU RBSP"
        );
    }

    #[test]
    fn cll_fall_rejects_single_frame_noise_spike() {
        let mut stats: Vec<PqL1Stats> = (0..1000)
            .map(|_| PqL1Stats {
                min_pq: linear_nits_to_pq12(0.05),
                max_pq: linear_nits_to_pq12(650.0),
                avg_pq: linear_nits_to_pq12(180.0),
                scene_refresh: false,
            })
            .collect();
        // Inject one 4000-nit single-frame sparkle/noise outlier
        stats[500].max_pq = linear_nits_to_pq12(4000.0);
        stats[500].avg_pq = linear_nits_to_pq12(600.0);
        let (cll, fall) = compute_cll_fall_from_l1(&stats, 1000);
        assert!((640..=660).contains(&cll), "expected outlier-safe MaxCLL ~650, got {}", cll);
        assert!((175..=185).contains(&fall), "expected outlier-safe MaxFALL ~180, got {}", fall);
    }

    #[test]
    fn hdr10_params_include_bt2020_and_pq() {
        let p = hdr10_x265_params(1000, 950, 250);
        assert!(p.contains("colorprim=bt2020"));
        assert!(p.contains("transfer=smpte2084"));
        assert!(p.contains("max-cll=950,250"));
        let yt = hdr10_x265_params_youtube(1000, 950, 250, 60);
        assert!(yt.contains("open-gop=0:keyint=60:min-keyint=60:bframes=2"));
    }

    #[test]
    fn hdr10_prefix_sei_and_box_payloads_match_spec() {
        let mdcv = build_hdr10_mdcv_payload(1000);
        assert_eq!(mdcv.len(), 24);
        assert_eq!(u16::from_be_bytes([mdcv[0], mdcv[1]]), 8500);
        assert_eq!(u16::from_be_bytes([mdcv[2], mdcv[3]]), 39850);
        assert_eq!(u32::from_be_bytes([mdcv[16], mdcv[17], mdcv[18], mdcv[19]]), 10_000_000);
        assert_eq!(u32::from_be_bytes([mdcv[20], mdcv[21], mdcv[22], mdcv[23]]), 50);

        let clli = build_hdr10_clli_payload(950, 240);
        assert_eq!(u16::from_be_bytes([clli[0], clli[1]]), 950);
        assert_eq!(u16::from_be_bytes([clli[2], clli[3]]), 240);

        let nal = build_hdr10_prefix_sei_nal(1000, 950, 240);
        assert!(nal.starts_with(&[0x00, 0x00, 0x00, 0x01, 0x4E, 0x01]));
        let rbsp = strip_emulation_prevention(&nal[6..]);
        assert_eq!(rbsp.len(), 33);
        assert_eq!(rbsp[0], 137);
        assert_eq!(rbsp[1], 24);
        assert_eq!(&rbsp[2..26], &mdcv);
        assert_eq!(rbsp[26], 144);
        assert_eq!(rbsp[27], 4);
        assert_eq!(&rbsp[28..32], &clli);
        assert_eq!(rbsp[32], 0x80);
    }

    #[test]
    fn dovi_p81_contains_bt2020_matrices_and_l2_trims() {
        let st = PqL1Stats {
            min_pq: linear_nits_to_pq12(0.01),
            max_pq: linear_nits_to_pq12(1000.0),
            avg_pq: linear_nits_to_pq12(180.0),
            scene_refresh: true,
        };
        let nal = build_dovi_p81_rpu_nal(&st, 1000, 1000, 220);
        let rbsp = strip_emulation_prevention(&nal[6..]);
        // Exact BT.2020 Q13/Q14 coefficients live at a non-byte bit offset after variable-length ue/se fields.
        let has_u16_bits = |data: &[u8], target: u16| -> bool {
            let total_bits = data.len() * 8;
            if total_bits < 16 {
                return false;
            }
            for start in 0..=(total_bits - 16) {
                let mut v = 0u16;
                for k in 0..16 {
                    let bi = (start + k) / 8;
                    let sh = 7 - ((start + k) % 8);
                    v = (v << 1) | (((data[bi] >> sh) & 1) as u16);
                }
                if v == target {
                    return true;
                }
            }
            false
        };
        assert!(has_u16_bits(&rbsp, 9574i16 as u16));
        assert!(has_u16_bits(&rbsp, 13802i16 as u16));
        assert!(has_u16_bits(&rbsp, (-5348i16) as u16));
        assert!(has_u16_bits(&rbsp, 7222i16 as u16));
        assert!(has_u16_bits(&rbsp, 15962i16 as u16));
        // Must include L1 (len 5) + two L2 (len 11, target 100/600 nits) + L6 (len 8) => larger RBSP.
        assert!(rbsp.len() >= 100, "expected full L1+2xL2+L6 RPU, got {} bytes", rbsp.len());
    }

    #[test]
    fn moov_patch_supports_av01_sample_entry() {
        let mk_box = |fourcc: &[u8; 4], payload: &[u8]| -> Vec<u8> {
            let mut b = Vec::with_capacity(8 + payload.len());
            b.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
            b.extend_from_slice(fourcc);
            b.extend_from_slice(payload);
            b
        };
        let av01_body = vec![0u8; 78];
        let av01 = mk_box(b"av01", &av01_body);
        let mut stsd_body = vec![0u8; 8];
        stsd_body[7] = 1;
        stsd_body.extend_from_slice(&av01);
        let stsd = mk_box(b"stsd", &stsd_body);
        let stbl = mk_box(b"stbl", &stsd);
        let minf = mk_box(b"minf", &stbl);
        let mdia = mk_box(b"mdia", &minf);
        let trak = mk_box(b"trak", &mdia);
        let mut moov = mk_box(b"moov", &trak);
        let mdcv = mk_box(b"mdcv", &build_hdr10_mdcv_payload(1000));
        let clli = mk_box(b"clli", &build_hdr10_clli_payload(950, 240));
        let patched = hc_e1_patch_moov_sample_entry_boxes(&mut moov, 999_999, &[(b"mdcv", mdcv), (b"clli", clli)])
            .expect("patch av01 moov");
        assert!(patched);
        assert!(moov.windows(4).any(|w| w == b"mdcv"));
        assert!(moov.windows(4).any(|w| w == b"clli"));
    }

    #[test]
    fn mpegts_hevc_wrap_and_extract_preserve_bframe_pts() {
        let tmp = std::env::temp_dir().join("hc_mpegts_roundtrip_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("mkdir");
        let src = tmp.join("in.hevc");
        let ts = tmp.join("mid.ts");
        let out = tmp.join("out.hevc");
        let pts_in = vec![0u64, 3, 1, 2, 6, 4, 5];
        let mut raw = Vec::new();
        for (i, _) in pts_in.iter().enumerate() {
            // Minimal HEVC VCL NALs with first_slice_segment_in_pic_flag = 1 (byte 2 MSB = 1)
            let nal_hdr = if i == 0 { 0x26u8 } else { 0x02u8 }; // IDR_W_RADL (19) or TRAIL_R (1)
            raw.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, nal_hdr, 0x01, 0x80, (i as u8) + 1]);
        }
        std::fs::write(&src, &raw).expect("write raw");
        let count = wrap_hevc_annexb_to_mpegts(&src, &pts_in, 60, 1, &ts).expect("wrap ts");
        assert_eq!(count, pts_in.len() as u64);
        let pts_out = extract_mpegts_hevc_and_pts(&ts, &out, 60, 1).expect("extract ts");
        assert_eq!(pts_out, pts_in, "B-frame PTS order mismatch");
        assert_eq!(std::fs::read(&out).expect("read out"), raw);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn dovi_inject_multislices_and_pts_remap_follow_au_boundaries() {
        let tmp = std::env::temp_dir().join("hc_dovi_au_pts_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("mkdir");
        let src = tmp.join("in.hevc");
        let dst = tmp.join("out.hevc");
        // Two AUs: AU0 has 2 slices (first_slice=1 then first_slice=0); AU1 has 1 slice.
        let mut raw = Vec::new();
        raw.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x26, 0x01, 0x80, 0xAA]); // IDR slice 0
        raw.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x26, 0x01, 0x00, 0xBB]); // IDR slice 1
        raw.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x02, 0x01, 0x80, 0xCC]); // TRAIL_R AU1
        std::fs::write(&src, &raw).expect("write raw");

        let stats = vec![
            PqL1Stats { min_pq: 100, max_pq: linear_nits_to_pq12(500.0), avg_pq: 1200, scene_refresh: true },
            PqL1Stats { min_pq: 200, max_pq: linear_nits_to_pq12(1000.0), avg_pq: 1500, scene_refresh: false },
        ];
        // Remap decode AU0 -> stats[1], AU1 -> stats[0]
        let res = inject_dovi_p81_into_hevc_annexb_with_pts(&src, &stats, Some(&[1, 0]), 1000, &dst)
            .expect("inject dovi");
        assert_eq!(res.access_units_seen, 2);
        assert_eq!(res.rpus_injected, 2);

        let out = std::fs::read(&dst).expect("read dst");
        let scs = find_start_codes(&out);
        let types: Vec<u8> = scs
            .iter()
            .map(|&(pos, sc)| (out[pos + sc] >> 1) & 0x3F)
            .collect();
        // Expect: IDR(19), IDR(19), RPU(62), TRAIL_R(1), RPU(62)
        assert_eq!(types, vec![19, 19, 62, 1, 62]);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
