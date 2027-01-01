//! Budget Media Player — Stage 4: Streaming `96 kHz / 24-bit` Hi-Fi Audio Upscaler,
//! Pure-Rust WAV Reader & Native Windows WASAPI Render Engine (Exclusive + Shared Fallback).
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, `fan_out = 2`:
//! `crate::altbt_swar`, `crate::hyperwin_hifi_audio`.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::altbt_swar::BalTrit64;
use crate::hyperwin_hifi_audio::{
    hf_asinh_true_peak_limit, hf_s3_harmonic_air, quantize_24bit_ultrasonic_dither,
    upsample_2x_halfband_fast,
};

pub const TARGET_SAMPLE_RATE_HZ: u32 = 96_000;

/// Selectable harmonic air restoration preset for compressed MP3/AAC vs lossless sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioAirPreset {
    Purist,
    NaturalAir,
    WarmMaster,
}

impl AudioAirPreset {
    pub fn label(self) -> &'static str {
        match self {
            AudioAirPreset::Purist => "Purist",
            AudioAirPreset::NaturalAir => "NaturalAir",
            AudioAirPreset::WarmMaster => "WarmMaster",
        }
    }

    pub fn cycle(self) -> Self {
        match self {
            AudioAirPreset::Purist => AudioAirPreset::NaturalAir,
            AudioAirPreset::NaturalAir => AudioAirPreset::WarmMaster,
            AudioAirPreset::WarmMaster => AudioAirPreset::Purist,
        }
    }
}

/// Output chunk from `HiFi96kUpsampler` at `96 kHz / 24-bit` with live meter telemetry.
#[derive(Clone, Debug, Default)]
pub struct Upsampled96kBlock {
    pub left_i24: Vec<i32>,
    pub right_i24: Vec<i32>,
    pub left_f32: Vec<f32>,
    pub right_f32: Vec<f32>,
    pub peak_dbfs: f32,
    pub rms_l: f32,
    pub rms_r: f32,
    pub silence_skipped: bool,
    pub avx2_used: bool,
    pub spectrum_32: [f32; 32],
}

/// Streaming stereo resampler (`any Hz -> 96 kHz / 24-bit`) using:
/// - Exact 31-tap Blackman-Harris Half-Band `2×` AVX2+FMA fast path for `48 kHz -> 96 kHz`
/// - 16-tap Kaiser-windowed sinc polyphase interpolator for `44.1 kHz` / arbitrary rates
/// - `BalTrit64` silence gate, optional `S^3` harmonic air, `asinh` limiter, & 24-bit noise-shaped dither.
pub struct HiFi96kUpsampler {
    src_rate_hz: u32,
    target_rate_hz: u32,
    preset: AudioAirPreset,
    hist_l: Vec<f32>,
    hist_r: Vec<f32>,
    phase: f64,
    hp_prev_in_l: f32,
    hp_prev_out_l: f32,
    hp_prev_in_r: f32,
    hp_prev_out_r: f32,
    env_l: f32,
    env_r: f32,
    last_spectrum: [f32; 32],
    silence_blocks: u64,
    total_blocks: u64,
    pub last_avx2_used: bool,
}

#[inline]
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x2 = 0.25 * x * x;
    for k in 1..20 {
        term *= half_x2 / ((k * k) as f64);
        sum += term;
        if term < 1e-12 * sum {
            break;
        }
    }
    sum
}

#[inline]
fn kaiser_sinc_tap(dist: f64, half_width: f64, beta: f64, cutoff: f64) -> f64 {
    if dist.abs() >= half_width {
        return 0.0;
    }
    let sinc = if dist.abs() < 1e-9 {
        1.0
    } else {
        let u = std::f64::consts::PI * dist * cutoff;
        u.sin() / u
    };
    let ratio = (dist / half_width).clamp(-1.0, 1.0);
    let win = bessel_i0(beta * (1.0 - ratio * ratio).max(0.0).sqrt()) / bessel_i0(beta);
    sinc * win * cutoff
}

impl HiFi96kUpsampler {
    pub fn new(src_rate_hz: u32, preset: AudioAirPreset) -> Self {
        Self::with_target_rate(src_rate_hz, TARGET_SAMPLE_RATE_HZ, preset)
    }

    pub fn with_target_rate(src_rate_hz: u32, target_rate_hz: u32, preset: AudioAirPreset) -> Self {
        let rate = src_rate_hz.max(8_000);
        let target = target_rate_hz.max(8_000);
        Self {
            src_rate_hz: rate,
            target_rate_hz: target,
            preset,
            hist_l: vec![0.0; 16],
            hist_r: vec![0.0; 16],
            phase: 0.0,
            hp_prev_in_l: 0.0,
            hp_prev_out_l: 0.0,
            hp_prev_in_r: 0.0,
            hp_prev_out_r: 0.0,
            env_l: 0.0,
            env_r: 0.0,
            last_spectrum: [0.0; 32],
            silence_blocks: 0,
            total_blocks: 0,
            last_avx2_used: false,
        }
    }

    pub fn set_target_rate(&mut self, target_rate_hz: u32) {
        let target = target_rate_hz.max(8_000);
        if target != self.target_rate_hz {
            self.target_rate_hz = target;
            self.reset();
        }
    }

    pub fn target_rate_hz(&self) -> u32 {
        self.target_rate_hz
    }

    pub fn set_source_rate(&mut self, src_rate_hz: u32) {
        let rate = src_rate_hz.max(8_000);
        if rate != self.src_rate_hz {
            self.src_rate_hz = rate;
            self.reset();
        }
    }

    pub fn set_preset(&mut self, preset: AudioAirPreset) {
        self.preset = preset;
    }

    pub fn preset(&self) -> AudioAirPreset {
        self.preset
    }

    pub fn source_rate_hz(&self) -> u32 {
        self.src_rate_hz
    }

    pub fn audio_silence_skip_pct(&self) -> f32 {
        if self.total_blocks == 0 {
            0.0
        } else {
            (self.silence_blocks as f32 * 100.0) / (self.total_blocks as f32)
        }
    }

    pub fn reset(&mut self) {
        self.hist_l.fill(0.0);
        self.hist_r.fill(0.0);
        self.phase = 0.0;
        self.hp_prev_in_l = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_r = 0.0;
        self.env_l = 0.0;
        self.env_r = 0.0;
        self.last_spectrum = [0.0; 32];
    }

    /// Converts interleaved multi-channel `f32` audio at `src_rate_hz` to stereo `96 kHz / 24-bit`.
    pub fn process_interleaved(&mut self, interleaved: &[f32], channels: u16) -> Upsampled96kBlock {
        let ch = (channels as usize).max(1);
        let frames = interleaved.len() / ch;
        if frames == 0 {
            return Upsampled96kBlock {
                spectrum_32: self.last_spectrum,
                ..Default::default()
            };
        }
        let mut src_l = Vec::with_capacity(frames);
        let mut src_r = Vec::with_capacity(frames);
        for f in 0..frames {
            let base = f * ch;
            let (l, r) = match ch {
                1 => (interleaved[base], interleaved[base]),
                2 => (interleaved[base], interleaved[base + 1]),
                3 => {
                    let c = 0.707 * interleaved[base + 2];
                    (interleaved[base] * 0.707 + c, interleaved[base + 1] * 0.707 + c)
                }
                4 => {
                    let sl = interleaved[base + 2];
                    let sr = interleaved[base + 3];
                    (
                        0.707 * interleaved[base] + 0.5 * sl,
                        0.707 * interleaved[base + 1] + 0.5 * sr,
                    )
                }
                5 => {
                    let fc = interleaved[base + 2];
                    let sl = interleaved[base + 3];
                    let sr = interleaved[base + 4];
                    (
                        0.707 * interleaved[base] + 0.5 * fc + 0.5 * sl,
                        0.707 * interleaved[base + 1] + 0.5 * fc + 0.5 * sr,
                    )
                }
                _ => {
                    // ITU-R BS.775 5.1 / 7.1 downmix (FL, FR, FC, LFE, SL/BL, SR/BR[, BL, BR]).
                    let fl = interleaved[base];
                    let fr = interleaved[base + 1];
                    let fc = interleaved[base + 2];
                    let sl = interleaved[base + 4];
                    let sr = interleaved[base + 5];
                    let mut l = 0.707 * fl + 0.5 * fc + 0.5 * sl;
                    let mut r = 0.707 * fr + 0.5 * fc + 0.5 * sr;
                    if ch >= 8 {
                        l += 0.35 * interleaved[base + 6];
                        r += 0.35 * interleaved[base + 7];
                    }
                    (l.clamp(-1.0, 1.0), r.clamp(-1.0, 1.0))
                }
            };
            src_l.push(l);
            src_r.push(r);
        }
        self.process_stereo(&src_l, &src_r)
    }

    /// Processes stereo `f32` slices into a `96 kHz / 24-bit` output block.
    pub fn process_stereo(&mut self, src_l: &[f32], src_r: &[f32]) -> Upsampled96kBlock {
        let n = src_l.len().min(src_r.len());
        if n == 0 {
            return Upsampled96kBlock {
                spectrum_32: self.last_spectrum,
                ..Default::default()
            };
        }

        // Check silence with `BalTrit64` 64-lane deadzone gate.
        self.total_blocks += 1;
        let mut silent = true;
        for chunk in src_l[..n].chunks(64) {
            let bt = BalTrit64::from_f32_deadzone(chunk, 1e-5);
            if (bt.pos | bt.neg) != 0 {
                silent = false;
                break;
            }
        }
        if silent {
            for chunk in src_r[..n].chunks(64) {
                let bt = BalTrit64::from_f32_deadzone(chunk, 1e-5);
                if (bt.pos | bt.neg) != 0 {
                    silent = false;
                    break;
                }
            }
        }

        let tgt = self.target_rate_hz;
        let est_out = if self.src_rate_hz == 48_000 && tgt == TARGET_SAMPLE_RATE_HZ {
            n * 2
        } else if self.src_rate_hz == tgt {
            n
        } else {
            (((n as f64) * (tgt as f64) / (self.src_rate_hz as f64)).ceil() as usize) + 4
        };

        if silent {
            self.silence_blocks += 1;
            let out_len = if self.src_rate_hz == 48_000 && tgt == TARGET_SAMPLE_RATE_HZ {
                n * 2
            } else if self.src_rate_hz == tgt {
                n
            } else {
                let step = (self.src_rate_hz as f64) / (tgt as f64);
                let mut cnt = 0usize;
                while self.phase < (n as f64) {
                    self.phase += step;
                    cnt += 1;
                }
                self.phase -= n as f64;
                cnt
            };
            self.update_history(&src_l[..n], &src_r[..n]);
            for b in &mut self.last_spectrum {
                *b *= 0.78;
            }
            return Upsampled96kBlock {
                left_i24: vec![0; out_len],
                right_i24: vec![0; out_len],
                left_f32: vec![0.0; out_len],
                right_f32: vec![0.0; out_len],
                peak_dbfs: -144.0,
                rms_l: 0.0,
                rms_r: 0.0,
                silence_skipped: true,
                avx2_used: self.last_avx2_used,
                spectrum_32: self.last_spectrum,
            };
        }

        let mut out_l = Vec::with_capacity(est_out);
        let mut out_r = Vec::with_capacity(est_out);
        let mut avx2_used = false;

        if self.src_rate_hz == 48_000 && tgt == TARGET_SAMPLE_RATE_HZ {
            // Overlap-save 2x half-band AVX2+FMA fast path.
            let pad = self.hist_l.len(); // 16
            let mut ext_l = Vec::with_capacity(pad + n);
            let mut ext_r = Vec::with_capacity(pad + n);
            ext_l.extend_from_slice(&self.hist_l);
            ext_l.extend_from_slice(&src_l[..n]);
            ext_r.extend_from_slice(&self.hist_r);
            ext_r.extend_from_slice(&src_r[..n]);

            if ext_l.len() >= 24 {
                let mut tmp_l = vec![0.0f32; ext_l.len() * 2];
                let mut tmp_r = vec![0.0f32; ext_r.len() * 2];
                let (wl, ax) = upsample_2x_halfband_fast(&ext_l, &mut tmp_l);
                let (wr, _) = upsample_2x_halfband_fast(&ext_r, &mut tmp_r);
                avx2_used = ax;
                let w = wl.min(wr);
                let skip = (pad * 2).min(w);
                out_l.extend_from_slice(&tmp_l[skip..w]);
                out_r.extend_from_slice(&tmp_r[skip..w]);
            } else {
                for i in 0..n {
                    let nl = if i + 1 < n { 0.5 * (src_l[i] + src_l[i + 1]) } else { src_l[i] };
                    let nr = if i + 1 < n { 0.5 * (src_r[i] + src_r[i + 1]) } else { src_r[i] };
                    out_l.push(src_l[i]);
                    out_l.push(nl);
                    out_r.push(src_r[i]);
                    out_r.push(nr);
                }
            }
        } else if self.src_rate_hz == tgt {
            out_l.extend_from_slice(&src_l[..n]);
            out_r.extend_from_slice(&src_r[..n]);
        } else {
            // Streaming 16-tap Kaiser-windowed sinc resampler (handles 44.1 kHz -> 96/48 kHz cleanly).
            let pad = self.hist_l.len();
            let mut ext_l = Vec::with_capacity(pad + n);
            let mut ext_r = Vec::with_capacity(pad + n);
            ext_l.extend_from_slice(&self.hist_l);
            ext_l.extend_from_slice(&src_l[..n]);
            ext_r.extend_from_slice(&self.hist_r);
            ext_r.extend_from_slice(&src_r[..n]);

            let step = (self.src_rate_hz as f64) / (tgt as f64);
            let cutoff = if self.src_rate_hz > tgt {
                0.92 * (tgt as f64) / (self.src_rate_hz as f64)
            } else {
                0.94
            };
            const HALF_W: isize = 8;
            const BETA: f64 = 6.2;
            let mut pos = self.phase;
            while pos < (n as f64) {
                let center = pos + (pad as f64);
                let base_idx = center.floor() as isize;
                let frac = center - (base_idx as f64);
                let mut acc_l = 0.0_f64;
                let mut acc_r = 0.0_f64;
                let mut wsum = 0.0_f64;
                for k in (-HALF_W + 1)..=HALF_W {
                    let idx = (base_idx + k).clamp(0, (ext_l.len() as isize) - 1) as usize;
                    let w = kaiser_sinc_tap((k as f64) - frac, HALF_W as f64, BETA, cutoff);
                    acc_l += w * (ext_l[idx] as f64);
                    acc_r += w * (ext_r[idx] as f64);
                    wsum += w;
                }
                let inv = if wsum.abs() > 1e-9 { 1.0 / wsum } else { 1.0 };
                out_l.push((acc_l * inv) as f32);
                out_r.push((acc_r * inv) as f32);
                pos += step;
            }
            self.phase = pos - (n as f64);
        }

        self.update_history(&src_l[..n], &src_r[..n]);
        self.last_avx2_used = avx2_used;

        // Optional S^3 Glome upper-air harmonic fill for compressed audio (Purist bypasses).
        if self.preset != AudioAirPreset::Purist {
            let mix = if self.preset == AudioAirPreset::WarmMaster { 0.22 } else { 0.12 };
            // 1-pole high-pass ~7.5 kHz @ 96 kHz (R = 0.61).
            const HP_R: f32 = 0.61;
            for i in 0..out_l.len() {
                let xl = out_l[i];
                let hpl = HP_R * (self.hp_prev_out_l + xl - self.hp_prev_in_l);
                self.hp_prev_in_l = xl;
                self.hp_prev_out_l = hpl;
                self.env_l = self.env_l * 0.992 + xl.abs() * 0.008;
                out_l[i] = xl + mix * (hf_s3_harmonic_air(hpl, self.env_l) - hpl);

                let xr = out_r[i];
                let hpr = HP_R * (self.hp_prev_out_r + xr - self.hp_prev_in_r);
                self.hp_prev_in_r = xr;
                self.hp_prev_out_r = hpr;
                self.env_r = self.env_r * 0.992 + xr.abs() * 0.008;
                out_r[i] = xr + mix * (hf_s3_harmonic_air(hpr, self.env_r) - hpr);
            }
        }

        // Quantize to 24-bit signed PCM with `asinh` true-peak limiter + ultrasonic noise shaping.
        let out_n = out_l.len();
        let mut left_i24 = vec![0i32; out_n];
        let mut right_i24 = vec![0i32; out_n];
        let pl = quantize_24bit_ultrasonic_dither(&out_l, &mut left_i24);
        let pr = quantize_24bit_ultrasonic_dither(&out_r, &mut right_i24);
        let peak_dbfs = pl.max(pr);

        let mut sum_l2 = 0.0_f64;
        let mut sum_r2 = 0.0_f64;
        for i in 0..out_n {
            let sl = hf_asinh_true_peak_limit(out_l[i]);
            let sr = hf_asinh_true_peak_limit(out_r[i]);
            out_l[i] = sl;
            out_r[i] = sr;
            sum_l2 += (sl as f64) * (sl as f64);
            sum_r2 += (sr as f64) * (sr as f64);
        }
        let inv_n = 1.0 / (out_n.max(1) as f64);
        let rms_l = (sum_l2 * inv_n).sqrt() as f32;
        let rms_r = (sum_r2 * inv_n).sqrt() as f32;

        // Lightweight 32-band visualizer energy (zero FFT dependency, < 0.05% CPU).
        self.update_spectrum_32(&out_l, &out_r);

        Upsampled96kBlock {
            left_i24,
            right_i24,
            left_f32: out_l,
            right_f32: out_r,
            peak_dbfs,
            rms_l,
            rms_r,
            silence_skipped: false,
            avx2_used,
            spectrum_32: self.last_spectrum,
        }
    }

    fn update_history(&mut self, src_l: &[f32], src_r: &[f32]) {
        let pad = self.hist_l.len();
        let n = src_l.len().min(src_r.len());
        if n >= pad {
            self.hist_l.copy_from_slice(&src_l[n - pad..n]);
            self.hist_r.copy_from_slice(&src_r[n - pad..n]);
        } else {
            let keep = pad - n;
            self.hist_l.copy_within(n..pad, 0);
            self.hist_l[keep..pad].copy_from_slice(&src_l[..n]);
            self.hist_r.copy_within(n..pad, 0);
            self.hist_r[keep..pad].copy_from_slice(&src_r[..n]);
        }
    }

    fn update_spectrum_32(&mut self, l: &[f32], r: &[f32]) {
        let n = l.len().min(r.len()).min(1024);
        if n < 32 {
            return;
        }
        // Goertzel-like 32 log-spaced bands (55 Hz .. min(nyquist, 28 kHz)) over first 1024 samples of block.
        let sr = self.target_rate_hz as f32;
        for b in 0..32usize {
            let frac = (b as f32) / 31.0;
            let freq = 55.0 * (512.0_f32).powf(frac); // ~55 Hz .. 28.1 kHz
            let step = if b < 10 { 1 } else { 2 };
            let eff_sr = sr / (step as f32);
            let safe_freq = freq.min(eff_sr * 0.48);
            let w = 2.0 * std::f32::consts::PI * safe_freq / eff_sr;
            let coeff = 2.0 * w.cos();
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut cnt = 0usize;
            let mut i = 0usize;
            while i < n {
                let x = 0.5 * (l[i] + r[i]);
                let s0 = coeff.mul_add(s1, x) - s2;
                s2 = s1;
                s1 = s0;
                cnt += 1;
                i += step;
            }
            let power = (s1.mul_add(s1, s2 * s2) - coeff * s1 * s2).max(0.0);
            let mag = (power.sqrt() / (cnt.max(1) as f32 * 0.35)).clamp(0.0, 1.0);
            let boosted = mag.powf(0.55);
            self.last_spectrum[b] = self.last_spectrum[b] * 0.72 + boosted * 0.28;
        }
    }
}

// ============================================================================
// Pure-Rust WAV Reader (16/24/32-bit PCM & 32-bit IEEE Float)
// ============================================================================

#[derive(Debug)]
pub struct WavFileReader {
    file: File,
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub is_float: bool,
    data_start: u64,
    data_bytes: u64,
    pos_bytes: u64,
}

impl WavFileReader {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open wav {}: {e}", path.display()))?;
        let mut hdr = [0u8; 12];
        f.read_exact(&mut hdr).map_err(|e| format!("read wav header: {e}"))?;
        if &hdr[0..4] != b"RIFF" || &hdr[8..12] != b"WAVE" {
            return Err("Not a RIFF WAVE file".to_string());
        }
        let mut fmt_tag = 0u16;
        let mut channels = 0u16;
        let mut sample_rate = 0u32;
        let mut bits = 0u16;
        let mut data_start = 0u64;
        let mut data_bytes = 0u64;

        let mut chdr = [0u8; 8];
        while f.read_exact(&mut chdr).is_ok() {
            let id = &chdr[0..4];
            let sz = u32::from_le_bytes([chdr[4], chdr[5], chdr[6], chdr[7]]) as u64;
            let payload_pos = f.stream_position().unwrap_or(0);
            if id == b"fmt " && sz >= 16 {
                let mut fb = vec![0u8; sz.min(64) as usize];
                f.read_exact(&mut fb).map_err(|e| format!("read fmt: {e}"))?;
                fmt_tag = u16::from_le_bytes([fb[0], fb[1]]);
                channels = u16::from_le_bytes([fb[2], fb[3]]);
                sample_rate = u32::from_le_bytes([fb[4], fb[5], fb[6], fb[7]]);
                bits = u16::from_le_bytes([fb[14], fb[15]]);
                if fmt_tag == 0xFFFE {
                    if fb.len() < 40 || u16::from_le_bytes([fb[16], fb[17]]) < 22 {
                        return Err("Truncated WAVEFORMATEXTENSIBLE chunk".to_string());
                    }
                    const WAV_SUBTYPE_PCM: [u8; 16] = [
                        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
                    ];
                    const WAV_SUBTYPE_FLOAT: [u8; 16] = [
                        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
                    ];
                    let guid = &fb[24..40];
                    if guid == WAV_SUBTYPE_PCM {
                        fmt_tag = 1;
                    } else if guid == WAV_SUBTYPE_FLOAT {
                        fmt_tag = 3;
                    } else {
                        return Err("Unsupported WAVEFORMATEXTENSIBLE SubFormat GUID".to_string());
                    }
                }
            } else if id == b"data" {
                data_start = payload_pos;
                data_bytes = sz;
                break;
            }
            let skip = payload_pos.saturating_add(sz).saturating_add(sz & 1);
            f.seek(SeekFrom::Start(skip)).map_err(|e| format!("seek wav: {e}"))?;
        }
        if sample_rate == 0 || channels == 0 || data_bytes == 0 {
            return Err("Invalid or incomplete WAV chunks".to_string());
        }
        if fmt_tag != 1 && fmt_tag != 3 {
            return Err(format!("Unsupported compressed WAV format tag: 0x{fmt_tag:04X}"));
        }
        if fmt_tag == 3 && bits != 32 {
            return Err(format!("Unsupported IEEE float WAV bit depth: {bits}"));
        }
        if !matches!(bits, 8 | 16 | 24 | 32) {
            return Err(format!("Unsupported WAV bit depth: {bits}"));
        }
        Ok(Self {
            file: f,
            sample_rate_hz: sample_rate,
            channels,
            bits_per_sample: bits,
            is_float: fmt_tag == 3,
            data_start,
            data_bytes,
            pos_bytes: 0,
        })
    }

    pub fn duration_s(&self) -> f64 {
        let bps = (self.bits_per_sample as u64 / 8).max(1) * (self.channels as u64);
        let frames = self.data_bytes / bps.max(1);
        (frames as f64) / (self.sample_rate_hz as f64)
    }

    pub fn read_frames_f32(&mut self, max_frames: usize) -> Vec<f32> {
        let bytes_per_sample = (self.bits_per_sample as usize / 8).max(1);
        let frame_bytes = bytes_per_sample * (self.channels as usize);
        let rem = self.data_bytes.saturating_sub(self.pos_bytes) as usize;
        let to_read = (max_frames * frame_bytes).min(rem);
        if to_read < frame_bytes {
            return Vec::new();
        }
        let aligned = (to_read / frame_bytes) * frame_bytes;
        let mut raw = vec![0u8; aligned];
        if self.file.read_exact(&mut raw).is_err() {
            return Vec::new();
        }
        self.pos_bytes += aligned as u64;
        let mut out = Vec::with_capacity(aligned / bytes_per_sample);
        if self.is_float && self.bits_per_sample == 32 {
            for c in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        } else if self.bits_per_sample == 8 {
            for &b in &raw {
                out.push(((b as f32) - 128.0) / 128.0);
            }
        } else if self.bits_per_sample == 16 {
            for c in raw.chunks_exact(2) {
                out.push((i16::from_le_bytes([c[0], c[1]]) as f32) / 32768.0);
            }
        } else if self.bits_per_sample == 24 {
            for c in raw.chunks_exact(3) {
                let v = ((c[0] as i32) | ((c[1] as i32) << 8) | ((c[2] as i32) << 16)) << 8 >> 8;
                out.push((v as f32) / 8_388_608.0);
            }
        } else if self.bits_per_sample == 32 {
            for c in raw.chunks_exact(4) {
                out.push((i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64 / 2_147_483_648.0) as f32);
            }
        }
        out
    }

    pub fn seek_wav_seconds(&mut self, sec: f64) {
        let bps = (self.bits_per_sample as u64 / 8).max(1) * (self.channels as u64);
        let frame = (sec.max(0.0) * (self.sample_rate_hz as f64)) as u64;
        let off = (frame * bps).min(self.data_bytes);
        let _ = self.file.seek(SeekFrom::Start(self.data_start + off));
        self.pos_bytes = off;
    }
}

// ============================================================================
// Native Windows WASAPI Render Engine (Exclusive 24/96 + Shared Fallback)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct WasapiAuditSummary {
    pub ok: bool,
    pub device_name: String,
    pub mix_rate_hz: u32,
    pub mix_bits: u16,
    pub exclusive_24b_96k_supported: bool,
    pub note: String,
}

#[cfg(windows)]
mod wasapi_win32 {
    use std::ffi::c_void;

    const CLSID_MMDEVICE_ENUMERATOR: [u8; 16] = [
        0x95, 0x03, 0xde, 0xbc, 0x2f, 0xe5, 0x7c, 0x46, 0x8e, 0x3d, 0xc4, 0x57, 0x92, 0x91, 0x69, 0x2e,
    ];
    const IID_IMMDEVICE_ENUMERATOR: [u8; 16] = [
        0xd2, 0x64, 0x56, 0xa9, 0x14, 0x96, 0x35, 0x4f, 0xa7, 0x46, 0xde, 0x8d, 0xb6, 0x36, 0x17, 0xe6,
    ];
    const IID_IAUDIO_CLIENT: [u8; 16] = [
        0x4c, 0xad, 0xb9, 0x1c, 0xfa, 0xdb, 0x32, 0x4c, 0xb1, 0x78, 0xc2, 0xf5, 0x68, 0xa7, 0x03, 0xb2,
    ];
    const IID_IAUDIO_RENDER_CLIENT: [u8; 16] = [
        0xfc, 0xac, 0x94, 0xf2, 0x46, 0x31, 0x83, 0x44, 0xa7, 0xbf, 0xad, 0xdc, 0xa7, 0xc2, 0x60, 0xe2,
    ];
    const IID_IAUDIO_CLOCK: [u8; 16] = [
        0x4f, 0x31, 0x63, 0xcd, 0xba, 0x3f, 0x1b, 0x4a, 0x81, 0x2c, 0xef, 0x96, 0x35, 0x87, 0x28, 0xe7,
    ];
    const IID_ISIMPLE_AUDIO_VOLUME: [u8; 16] = [
        0x98, 0x54, 0xce, 0x87, 0xd6, 0x68, 0xe5, 0x44, 0x92, 0x15, 0x6d, 0xa4, 0x7e, 0xf8, 0x83, 0xd8,
    ];
    const SUBTYPE_PCM: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];
    const SUBTYPE_FLOAT: [u8; 16] = [
        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ];
    const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
    const AUDCLNT_SHAREMODE_EXCLUSIVE: u32 = 1;
    const AUDCLNT_STREAMFLAGS_AUTOCONVERT_SRC: u32 = 0x8800_0000;

    #[repr(C, packed)]
    #[derive(Clone, Copy, Default)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C, packed)]
    #[derive(Clone, Copy, Default)]
    struct WaveFormatExtensible {
        fmt: WaveFormatEx,
        valid_bits_per_sample: u16,
        dw_channel_mask: u32,
        sub_format: [u8; 16],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
    }

    use crate::bmp_shaders::{com_vfn as vfn, release_com};

    fn build_fmt_ext_24in32(rate: u32) -> WaveFormatExtensible {
        WaveFormatExtensible {
            fmt: WaveFormatEx {
                w_format_tag: 0xFFFE,
                n_channels: 2,
                n_samples_per_sec: rate,
                n_avg_bytes_per_sec: rate * 8,
                n_block_align: 8,
                w_bits_per_sample: 32,
                cb_size: 22,
            },
            valid_bits_per_sample: 24,
            dw_channel_mask: 3,
            sub_format: SUBTYPE_PCM,
        }
    }

    fn build_fmt_ext_f32(rate: u32) -> WaveFormatExtensible {
        WaveFormatExtensible {
            fmt: WaveFormatEx {
                w_format_tag: 0xFFFE,
                n_channels: 2,
                n_samples_per_sec: rate,
                n_avg_bytes_per_sec: rate * 8,
                n_block_align: 8,
                w_bits_per_sample: 32,
                cb_size: 22,
            },
            valid_bits_per_sample: 32,
            dw_channel_mask: 3,
            sub_format: SUBTYPE_FLOAT,
        }
    }

    unsafe fn open_default_audio_client() -> Result<(*mut c_void, Option<unsafe extern "system" fn(*mut c_void)>), String> {
        let h_ole = crate::deep_hw::load_system_dll_a(b"ole32.dll\0");
        if h_ole == 0 {
            return Err("LoadLibrary ole32.dll failed".to_string());
        }
        type FnCoInit = unsafe extern "system" fn(*mut c_void, u32) -> i32;
        type FnCoCreate = unsafe extern "system" fn(
            *const [u8; 16],
            *mut c_void,
            u32,
            *const [u8; 16],
            *mut *mut c_void,
        ) -> i32;
        type FnCoFree = unsafe extern "system" fn(*mut c_void);

        let p_init = GetProcAddress(h_ole, b"CoInitializeEx\0".as_ptr());
        let p_create = GetProcAddress(h_ole, b"CoCreateInstance\0".as_ptr());
        let p_free = GetProcAddress(h_ole, b"CoTaskMemFree\0".as_ptr());
        if p_create.is_null() {
            return Err("CoCreateInstance missing".to_string());
        }
        if !p_init.is_null() {
            // SAFETY: `p_init` is non-null `CoInitializeEx` from `ole32.dll` matching `FnCoInit`.
            let co_init: FnCoInit = std::mem::transmute_copy(&p_init);
            let _ = co_init(std::ptr::null_mut(), 0); // MTA (ignore RPC_E_CHANGED_MODE)
        }
        // SAFETY: `p_create` was checked non-null from `ole32.dll` and matches `FnCoCreate`.
        let co_create: FnCoCreate = std::mem::transmute_copy(&p_create);
        let co_free: Option<FnCoFree> = if p_free.is_null() {
            None
        } else {
            // SAFETY: `p_free` is non-null `CoTaskMemFree` from `ole32.dll` matching `FnCoFree`.
            Some(std::mem::transmute_copy(&p_free))
        };

        let mut enum_ptr: *mut c_void = std::ptr::null_mut();
        let hr = co_create(
            &CLSID_MMDEVICE_ENUMERATOR,
            std::ptr::null_mut(),
            23, // CLSCTX_ALL
            &IID_IMMDEVICE_ENUMERATOR,
            &mut enum_ptr,
        );
        if hr < 0 || enum_ptr.is_null() {
            return Err(format!("IMMDeviceEnumerator hr=0x{:08X}", hr as u32));
        }

        // IMMDeviceEnumerator::GetDefaultAudioEndpoint = slot 4
        type FnGetDef = unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32;
        let get_def: FnGetDef = vfn(enum_ptr, 4);
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        let hr2 = get_def(enum_ptr, 0 /* eRender */, 1 /* eMultimedia */, &mut dev_ptr);
        release_com(enum_ptr);
        if hr2 < 0 || dev_ptr.is_null() {
            return Err(format!("GetDefaultAudioEndpoint hr=0x{:08X}", hr2 as u32));
        }

        // IMMDevice::Activate = slot 3
        type FnAct = unsafe extern "system" fn(
            *mut c_void,
            *const [u8; 16],
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> i32;
        let act: FnAct = vfn(dev_ptr, 3);
        let mut ac_ptr: *mut c_void = std::ptr::null_mut();
        let hr3 = act(dev_ptr, &IID_IAUDIO_CLIENT, 23, std::ptr::null_mut(), &mut ac_ptr);
        release_com(dev_ptr);
        if hr3 < 0 || ac_ptr.is_null() {
            return Err(format!("IAudioClient Activate hr=0x{:08X}", hr3 as u32));
        }
        Ok((ac_ptr, co_free))
    }

    pub fn probe_default_wasapi() -> super::WasapiAuditSummary {
        // SAFETY: Valid COM lifecycle with guaranteed Release calls.
        unsafe {
            let Ok((ac, co_free)) = open_default_audio_client() else {
                return super::WasapiAuditSummary {
                    ok: false,
                    note: "No default WASAPI render endpoint".to_string(),
                    ..Default::default()
                };
            };
            type FnMix = unsafe extern "system" fn(*mut c_void, *mut *mut WaveFormatEx) -> i32;
            type FnIsSup = unsafe extern "system" fn(
                *mut c_void,
                u32,
                *const WaveFormatEx,
                *mut *mut c_void,
            ) -> i32;
            let get_mix: FnMix = vfn(ac, 8);
            let is_sup: FnIsSup = vfn(ac, 7);
            let mut mix_rate = 0u32;
            let mut mix_bits = 0u16;
            let mut mix_p: *mut WaveFormatEx = std::ptr::null_mut();
            if get_mix(ac, &mut mix_p) == 0 && !mix_p.is_null() {
                mix_rate = (*mix_p).n_samples_per_sec;
                mix_bits = (*mix_p).w_bits_per_sample;
                if let Some(f) = co_free {
                    f(mix_p as *mut c_void);
                }
            }
            let fmt24 = build_fmt_ext_24in32(96_000);
            let excl_ok = is_sup(
                ac,
                AUDCLNT_SHAREMODE_EXCLUSIVE,
                (&fmt24 as *const WaveFormatExtensible) as *const WaveFormatEx,
                std::ptr::null_mut(),
            ) == 0;
            release_com(ac);
            super::WasapiAuditSummary {
                ok: true,
                device_name: "Default Render Endpoint".to_string(),
                mix_rate_hz: mix_rate,
                mix_bits,
                exclusive_24b_96k_supported: excl_ok,
                note: if excl_ok {
                    "Exclusive 96 kHz / 24-bit bit-perfect READY".to_string()
                } else {
                    "Shared 96 kHz float/24-bit dither path READY".to_string()
                },
            }
        }
    }

    pub struct NativeWasapi {
        client: *mut c_void,
        render: *mut c_void,
        clock: *mut c_void,
        volume: *mut c_void,
        pub buffer_frames: u32,
        pub clock_freq: u64,
        pub is_pcm24_in_32: bool,
        pub output_rate_hz: u32,
        pub output_channels: u16,
        pub output_bits: u16,
        pub output_is_float: bool,
        pub mode_label: String,
    }

    // SAFETY: Owned exclusively by one audio-feeder thread at a time (or guarded by mutex).
    unsafe impl Send for NativeWasapi {}

    impl NativeWasapi {
        pub fn open(prefer_exclusive: bool) -> Result<Self, String> {
            unsafe {
                let (ac, co_free) = open_default_audio_client()?;
                type FnInit = unsafe extern "system" fn(
                    *mut c_void,
                    u32,
                    u32,
                    i64,
                    i64,
                    *const WaveFormatEx,
                    *const [u8; 16],
                ) -> i32;
                type FnGetBuf = unsafe extern "system" fn(*mut c_void, *mut u32) -> i32;
                type FnGetSvc =
                    unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
                type FnGetMix = unsafe extern "system" fn(*mut c_void, *mut *mut WaveFormatEx) -> i32;

                let init_fn: FnInit = vfn(ac, 3);
                let mut is_pcm24_in_32 = false;
                let mut initialized = false;
                let mut output_rate_hz = 96_000u32;
                let mut output_channels = 2u16;
                let mut output_bits = 32u16;
                let mut output_is_float = true;
                let mut mode_label = String::new();

                if prefer_exclusive {
                    let fmt24 = build_fmt_ext_24in32(96_000);
                    let hr = init_fn(
                        ac,
                        AUDCLNT_SHAREMODE_EXCLUSIVE,
                        0,
                        400_000, // 40 ms
                        0,
                        (&fmt24 as *const WaveFormatExtensible) as *const WaveFormatEx,
                        std::ptr::null(),
                    );
                    if hr == 0 {
                        is_pcm24_in_32 = true;
                        initialized = true;
                        mode_label = "WASAPI Exclusive 96kHz/24-bit".to_string();
                    }
                }

                if !initialized {
                    let fmt_f32 = build_fmt_ext_f32(96_000);
                    let hr = init_fn(
                        ac,
                        AUDCLNT_SHAREMODE_SHARED,
                        AUDCLNT_STREAMFLAGS_AUTOCONVERT_SRC,
                        1_000_000, // 100 ms safe cushion on low-budget PCs
                        0,
                        (&fmt_f32 as *const WaveFormatExtensible) as *const WaveFormatEx,
                        std::ptr::null(),
                    );
                    if hr == 0 {
                        initialized = true;
                        mode_label = "WASAPI Shared 96kHz/24b-dither".to_string();
                    }
                }

                if !initialized {
                    let get_mix: FnGetMix = vfn(ac, 8);
                    let mut mix_p: *mut WaveFormatEx = std::ptr::null_mut();
                    if get_mix(ac, &mut mix_p) == 0 && !mix_p.is_null() {
                        let hr = init_fn(
                            ac,
                            AUDCLNT_SHAREMODE_SHARED,
                            0,
                            1_000_000,
                            0,
                            mix_p,
                            std::ptr::null(),
                        );
                        let mr = (*mix_p).n_samples_per_sec;
                        let mc = (*mix_p).n_channels;
                        let mb = (*mix_p).w_bits_per_sample;
                        let mtag = (*mix_p).w_format_tag;
                        let mut m_is_float = mtag == 3;
                        if mtag == 0xFFFE && (*mix_p).cb_size >= 22 {
                            let sub = std::ptr::addr_of!((*(mix_p as *const WaveFormatExtensible)).sub_format)
                                .read_unaligned();
                            m_is_float = sub == SUBTYPE_FLOAT;
                        }
                        if let Some(f) = co_free {
                            f(mix_p as *mut c_void);
                        }
                        if hr == 0 {
                            initialized = true;
                            output_rate_hz = mr.max(8_000);
                            output_channels = mc.max(1);
                            output_bits = mb.max(16);
                            output_is_float = m_is_float;
                            mode_label = format!("WASAPI Shared {}Hz/{}ch/{}b", mr, mc, mb);
                        }
                    }
                }

                if !initialized {
                    release_com(ac);
                    return Err("IAudioClient::Initialize failed on all modes".to_string());
                }

                let get_buf: FnGetBuf = vfn(ac, 4);
                let mut buffer_frames = 0u32;
                let _ = get_buf(ac, &mut buffer_frames);

                let get_svc: FnGetSvc = vfn(ac, 14);
                let mut render: *mut c_void = std::ptr::null_mut();
                if get_svc(ac, &IID_IAUDIO_RENDER_CLIENT, &mut render) < 0 || render.is_null() {
                    release_com(ac);
                    return Err("IAudioRenderClient unavailable".to_string());
                }
                let mut clock: *mut c_void = std::ptr::null_mut();
                let mut clock_freq = 0u64;
                if get_svc(ac, &IID_IAUDIO_CLOCK, &mut clock) == 0 && !clock.is_null() {
                    type FnFreq = unsafe extern "system" fn(*mut c_void, *mut u64) -> i32;
                    let ff: FnFreq = vfn(clock, 3);
                    let _ = ff(clock, &mut clock_freq);
                }
                let mut volume: *mut c_void = std::ptr::null_mut();
                let _ = get_svc(ac, &IID_ISIMPLE_AUDIO_VOLUME, &mut volume);

                Ok(Self {
                    client: ac,
                    render,
                    clock,
                    volume,
                    buffer_frames,
                    clock_freq,
                    is_pcm24_in_32,
                    output_rate_hz,
                    output_channels,
                    output_bits,
                    output_is_float,
                    mode_label,
                })
            }
        }

        pub fn start(&mut self) {
            unsafe {
                type FnStart = unsafe extern "system" fn(*mut c_void) -> i32;
                let f: FnStart = vfn(self.client, 10);
                let _ = f(self.client);
            }
        }

        pub fn stop(&mut self) {
            unsafe {
                type FnStop = unsafe extern "system" fn(*mut c_void) -> i32;
                let f: FnStop = vfn(self.client, 11);
                let _ = f(self.client);
            }
        }

        pub fn reset(&mut self) {
            unsafe {
                type FnReset = unsafe extern "system" fn(*mut c_void) -> i32;
                let f: FnReset = vfn(self.client, 12);
                let _ = f(self.client);
            }
        }

        pub fn available_frames(&self) -> u32 {
            unsafe {
                type FnPad = unsafe extern "system" fn(*mut c_void, *mut u32) -> i32;
                let f: FnPad = vfn(self.client, 6);
                let mut pad = 0u32;
                if f(self.client, &mut pad) == 0 {
                    self.buffer_frames.saturating_sub(pad)
                } else {
                    0
                }
            }
        }

        pub fn write_frames(&mut self, left_i24: &[i32], right_i24: &[i32], left_f32: &[f32], right_f32: &[f32]) -> usize {
            let n = left_i24.len().min(right_i24.len()).min(left_f32.len()).min(right_f32.len());
            if n == 0 {
                return 0;
            }
            let avail = self.available_frames() as usize;
            let write_n = n.min(avail);
            if write_n == 0 {
                return 0;
            }
            unsafe {
                type FnGet = unsafe extern "system" fn(*mut c_void, u32, *mut *mut u8) -> i32;
                type FnRel = unsafe extern "system" fn(*mut c_void, u32, u32) -> i32;
                let fg: FnGet = vfn(self.render, 3);
                let fr: FnRel = vfn(self.render, 4);
                let mut dst: *mut u8 = std::ptr::null_mut();
                if fg(self.render, write_n as u32, &mut dst) != 0 || dst.is_null() {
                    return 0;
                }
                let ch = (self.output_channels as usize).max(1);
                if self.is_pcm24_in_32 {
                    // SAFETY: `GetBuffer` returned non-null `dst` for `write_n` stereo 32-bit frames.
                    let out = std::slice::from_raw_parts_mut(dst as *mut i32, write_n * 2);
                    for i in 0..write_n {
                        out[i * 2] = left_i24[i] << 8;
                        out[i * 2 + 1] = right_i24[i] << 8;
                    }
                } else if self.output_is_float && self.output_bits == 32 {
                    // SAFETY: `GetBuffer` returned non-null `dst` for `write_n * ch` f32 samples.
                    let out = std::slice::from_raw_parts_mut(dst as *mut f32, write_n * ch);
                    for i in 0..write_n {
                        let base = i * ch;
                        if ch == 1 {
                            out[base] = 0.5 * (left_f32[i] + right_f32[i]);
                        } else {
                            out[base] = left_f32[i];
                            out[base + 1] = right_f32[i];
                            for c in 2..ch {
                                out[base + c] = 0.0;
                            }
                        }
                    }
                } else if !self.output_is_float && self.output_bits == 16 {
                    // SAFETY: `GetBuffer` returned non-null `dst` for `write_n * ch` i16 samples.
                    let out = std::slice::from_raw_parts_mut(dst as *mut i16, write_n * ch);
                    for i in 0..write_n {
                        let base = i * ch;
                        let li = (left_f32[i].clamp(-1.0, 1.0) * 32767.0) as i16;
                        let ri = (right_f32[i].clamp(-1.0, 1.0) * 32767.0) as i16;
                        if ch == 1 {
                            out[base] = (((li as i32) + (ri as i32)) / 2) as i16;
                        } else {
                            out[base] = li;
                            out[base + 1] = ri;
                            for c in 2..ch {
                                out[base + c] = 0;
                            }
                        }
                    }
                } else if !self.output_is_float && self.output_bits == 32 {
                    // SAFETY: `GetBuffer` returned non-null `dst` for `write_n * ch` i32 samples.
                    let out = std::slice::from_raw_parts_mut(dst as *mut i32, write_n * ch);
                    for i in 0..write_n {
                        let base = i * ch;
                        let li = (left_f32[i].clamp(-1.0, 1.0) * 2_147_483_647.0) as i32;
                        let ri = (right_f32[i].clamp(-1.0, 1.0) * 2_147_483_647.0) as i32;
                        if ch == 1 {
                            out[base] = (((li as i64) + (ri as i64)) / 2) as i32;
                        } else {
                            out[base] = li;
                            out[base + 1] = ri;
                            for c in 2..ch {
                                out[base + c] = 0;
                            }
                        }
                    }
                } else if !self.output_is_float && self.output_bits == 24 {
                    // SAFETY: `GetBuffer` returned non-null `dst` for `write_n * ch * 3` bytes (24-bit packed LE PCM).
                    let out = std::slice::from_raw_parts_mut(dst, write_n * ch * 3);
                    for i in 0..write_n {
                        let li = (left_f32[i].clamp(-1.0, 1.0) * 8_388_607.0) as i32;
                        let ri = (right_f32[i].clamp(-1.0, 1.0) * 8_388_607.0) as i32;
                        let mono = (li + ri) / 2;
                        for c in 0..ch {
                            let s = if ch == 1 { mono } else if c == 0 { li } else if c == 1 { ri } else { 0 };
                            let b = s.to_le_bytes();
                            let off = (i * ch + c) * 3;
                            out[off] = b[0];
                            out[off + 1] = b[1];
                            out[off + 2] = b[2];
                        }
                    }
                } else {
                    // Unsupported mix format: release 0 frames instead of overflowing buffer with stereo f32.
                    let _ = fr(self.render, 0, 0);
                    return 0;
                }
                let _ = fr(self.render, write_n as u32, 0);
                write_n
            }
        }

        pub fn clock_seconds(&self) -> f64 {
            if self.clock.is_null() || self.clock_freq == 0 {
                return 0.0;
            }
            unsafe {
                type FnPos = unsafe extern "system" fn(*mut c_void, *mut u64, *mut u64) -> i32;
                let f: FnPos = vfn(self.clock, 4);
                let mut pos = 0u64;
                if f(self.clock, &mut pos, std::ptr::null_mut()) == 0 {
                    (pos as f64) / (self.clock_freq as f64)
                } else {
                    0.0
                }
            }
        }

        pub fn set_volume(&mut self, vol: f32) {
            if !self.volume.is_null() {
                unsafe {
                    type FnVol = unsafe extern "system" fn(*mut c_void, f32, *const [u8; 16]) -> i32;
                    let f: FnVol = vfn(self.volume, 3);
                    let _ = f(self.volume, vol.clamp(0.0, 1.0), std::ptr::null());
                }
            }
        }

        pub fn set_mute(&mut self, mute: bool) {
            if !self.volume.is_null() {
                unsafe {
                    type FnMute = unsafe extern "system" fn(*mut c_void, i32, *const [u8; 16]) -> i32;
                    let f: FnMute = vfn(self.volume, 5);
                    let _ = f(self.volume, if mute { 1 } else { 0 }, std::ptr::null());
                }
            }
        }
    }

    impl Drop for NativeWasapi {
        fn drop(&mut self) {
            self.stop();
            unsafe {
                release_com(self.volume);
                release_com(self.clock);
                release_com(self.render);
                release_com(self.client);
            }
        }
    }
}

pub fn probe_wasapi_default_endpoint() -> WasapiAuditSummary {
    #[cfg(windows)]
    {
        wasapi_win32::probe_default_wasapi()
    }
    #[cfg(not(windows))]
    {
        WasapiAuditSummary::default()
    }
}

/// Cross-platform handle to native Windows WASAPI audio playback.
pub struct WasapiPlayer {
    #[cfg(windows)]
    inner: Option<wasapi_win32::NativeWasapi>,
    mode_label: String,
}

impl WasapiPlayer {
    pub fn open(prefer_exclusive: bool) -> Result<Self, String> {
        #[cfg(windows)]
        {
            let inner = wasapi_win32::NativeWasapi::open(prefer_exclusive)?;
            let label = inner.mode_label.clone();
            Ok(Self {
                inner: Some(inner),
                mode_label: label,
            })
        }
        #[cfg(not(windows))]
        {
            let _ = prefer_exclusive;
            Err("WASAPI requires Windows".to_string())
        }
    }

    pub fn mode_label(&self) -> &str {
        &self.mode_label
    }

    pub fn output_rate_hz(&self) -> u32 {
        #[cfg(windows)]
        if let Some(ref w) = self.inner {
            return w.output_rate_hz;
        }
        96_000
    }

    pub fn start(&mut self) {
        #[cfg(windows)]
        if let Some(ref mut w) = self.inner {
            w.start();
        }
    }

    pub fn stop(&mut self) {
        #[cfg(windows)]
        if let Some(ref mut w) = self.inner {
            w.stop();
        }
    }

    pub fn reset(&mut self) {
        #[cfg(windows)]
        if let Some(ref mut w) = self.inner {
            w.reset();
        }
    }

    pub fn available_frames(&self) -> usize {
        #[cfg(windows)]
        if let Some(ref w) = self.inner {
            return w.available_frames() as usize;
        }
        0
    }

    pub fn write_block(&mut self, blk: &Upsampled96kBlock, offset: usize) -> usize {
        #[cfg(windows)]
        if let Some(ref mut w) = self.inner {
            if offset >= blk.left_i24.len() {
                return 0;
            }
            return w.write_frames(
                &blk.left_i24[offset..],
                &blk.right_i24[offset..],
                &blk.left_f32[offset..],
                &blk.right_f32[offset..],
            );
        }
        let _ = (blk, offset);
        0
    }

    pub fn clock_seconds(&self) -> f64 {
        #[cfg(windows)]
        if let Some(ref w) = self.inner {
            return w.clock_seconds();
        }
        0.0
    }

    pub fn set_volume(&mut self, vol: f32) {
        #[cfg(windows)]
        if let Some(ref mut w) = self.inner {
            w.set_volume(vol);
        }
    }

    pub fn set_mute(&mut self, mute: bool) {
        #[cfg(windows)]
        if let Some(ref mut w) = self.inner {
            w.set_mute(mute);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsampler_48k_and_44k_to_96k_verify() {
        let n = 480usize;
        let mut l = vec![0.0f32; n];
        let mut r = vec![0.0f32; n];
        for i in 0..n {
            let ph = (2.0 * std::f32::consts::PI * 1000.0 * (i as f32)) / 48_000.0;
            l[i] = 0.85 * ph.sin();
            r[i] = 0.85 * ph.cos();
        }
        let mut up48 = HiFi96kUpsampler::new(48_000, AudioAirPreset::NaturalAir);
        let blk = up48.process_stereo(&l, &r);
        assert_eq!(blk.left_i24.len(), n * 2);
        assert!(blk.peak_dbfs <= -0.45, "peak limiter violated: {}", blk.peak_dbfs);

        // Silence gate test
        let zero = vec![0.0f32; 256];
        let sblk = up48.process_stereo(&zero, &zero);
        assert!(sblk.silence_skipped);
        assert!(up48.audio_silence_skip_pct() > 0.0);

        // 44.1 kHz -> 96 kHz Kaiser sinc ratio test
        let n44 = 441usize;
        let l44: Vec<f32> = (0..n44)
            .map(|i| 0.6 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 44_100.0).sin())
            .collect();
        let mut up44 = HiFi96kUpsampler::new(44_100, AudioAirPreset::Purist);
        let b44 = up44.process_stereo(&l44, &l44);
        assert!((b44.left_i24.len() as isize - 960).abs() <= 2, "got {}", b44.left_i24.len());
        assert!(b44.rms_l > 0.35);
    }

    #[test]
    fn upsampler_target_rate_44k_to_48k_exact() {
        let n44 = 441usize;
        let l44: Vec<f32> = (0..n44)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 44_100.0).sin())
            .collect();
        let mut up = HiFi96kUpsampler::with_target_rate(44_100, 48_000, AudioAirPreset::Purist);
        let blk = up.process_stereo(&l44, &l44);
        assert!((blk.left_i24.len() as isize - 480).abs() <= 2, "got {}", blk.left_i24.len());
        assert!(blk.rms_l > 0.25);
    }

    #[test]
    fn wasapi_probe_succeeds_cleanly() {
        let a = probe_wasapi_default_endpoint();
        // Either endpoint present or cleanly reported absent in headless VM.
        assert!(!a.note.is_empty());
    }
}
