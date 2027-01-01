//! Hyper Converter — Stage 1: MP3 / Multi-Format Audio -> 24-bit / 96 kHz `.flac` Hi-Fi Upscaler.
//!
//! Reuses `stackc::hyperwin_hifi_audio` (AVX2+FMA 31-tap Blackman-Harris half-band 2x upsampler,
//! `hf_asinh_true_peak_limit`, `hf_s3_harmonic_air`) and `stackc::altbt_swar::BalTrit64`.
//! Pure Rust `std` + `ffmpeg` pipe codec I/O. Zero external crates, zero `.unwrap()` outside tests.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use stackc::hyperwin_hifi_audio::{
    hf_asinh_true_peak_limit, hf_s3_harmonic_air, upsample_2x_halfband_fast,
};
use crate::hyper_conv_media::{discover_media_tools, probe_media};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioAirMode {
    Purist,
    NaturalAir,
    WarmMaster,
}

impl Default for AudioAirMode {
    fn default() -> Self {
        Self::NaturalAir
    }
}

impl AudioAirMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Purist => "PURIST (LINEAR 24/96)",
            Self::NaturalAir => "NATURAL AIR (S3 HARMONICS)",
            Self::WarmMaster => "WARM MASTER (LOW+AIR)",
        }
    }

    pub fn hc_aud_cli_tag(self) -> &'static str {
        match self {
            Self::Purist => "purist",
            Self::NaturalAir => "natural",
            Self::WarmMaster => "warm",
        }
    }

    pub fn next_audio_mode(self) -> Self {
        match self {
            Self::Purist => Self::NaturalAir,
            Self::NaturalAir => Self::WarmMaster,
            Self::WarmMaster => Self::Purist,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mp4AudioProfile {
    Flac2496PlusEac3Compat,
    Flac2496PlusAc3Compat,
    Flac2496Only,
    Alac2496PlusEac3Compat,
    Aac48k384YouTube,
}

impl Default for Mp4AudioProfile {
    fn default() -> Self {
        Self::Flac2496PlusEac3Compat
    }
}

impl Mp4AudioProfile {
    pub fn label(self) -> &'static str {
        match self {
            Self::Flac2496PlusEac3Compat => "FLAC 24/96 + E-AC-3 TV",
            Self::Flac2496PlusAc3Compat => "FLAC 24/96 + AC-3 TV",
            Self::Flac2496Only => "FLAC 24/96 ONLY",
            Self::Alac2496PlusEac3Compat => "ALAC 24/96 + E-AC-3 TV",
            Self::Aac48k384YouTube => "AAC-LC 48K 384K (YOUTUBE)",
        }
    }

    pub fn hc_aud_cli_tag(self) -> &'static str {
        match self {
            Self::Flac2496PlusEac3Compat => "flac2496+eac3",
            Self::Flac2496PlusAc3Compat => "flac2496+ac3",
            Self::Flac2496Only => "flac2496",
            Self::Alac2496PlusEac3Compat => "alac2496+eac3",
            Self::Aac48k384YouTube => "aac48k",
        }
    }

    pub fn next_audio_mode(self) -> Self {
        match self {
            Self::Flac2496PlusEac3Compat => Self::Flac2496PlusAc3Compat,
            Self::Flac2496PlusAc3Compat => Self::Flac2496Only,
            Self::Flac2496Only => Self::Alac2496PlusEac3Compat,
            Self::Alac2496PlusEac3Compat => Self::Aac48k384YouTube,
            Self::Aac48k384YouTube => Self::Flac2496PlusEac3Compat,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AudioConvertConfig {
    pub air_mode: AudioAirMode,
    pub flac_level: u8,
    pub target_rate_hz: u32,
    pub preserve_metadata: bool,
}

impl Default for AudioConvertConfig {
    fn default() -> Self {
        Self {
            air_mode: AudioAirMode::NaturalAir,
            flac_level: 5,
            target_rate_hz: 96_000,
            preserve_metadata: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct AudioConvertReport {
    pub input: PathBuf,
    pub output: PathBuf,
    pub src_rate_hz: u32,
    pub dst_rate_hz: u32,
    pub channels: u32,
    pub bits: u32,
    pub detected_cutoff_khz: f32,
    pub peak_before_dbfs: f32,
    pub peak_after_dbfs: f32,
    pub silence_skip_pct: f32,
    pub avx2_used: bool,
    pub elapsed_s: f64,
    pub realtime_x: f64,
    pub output_bytes: u64,
}

// ---------- Stateful DSP Modules ----------

const SINC_TAPS: usize = 32;
const SINC_HALF: usize = SINC_TAPS / 2;

fn blackman_harris_sinc(x: f64, half: f64) -> f64 {
    let sinc = if x.abs() < 1e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    };
    let u = (x + half) / (2.0 * half);
    if !(0.0..=1.0).contains(&u) {
        return 0.0;
    }
    let a = 2.0 * std::f64::consts::PI * u;
    let w = 0.35875 - 0.48829 * a.cos() + 0.14128 * (2.0 * a).cos() - 0.01168 * (3.0 * a).cos();
    sinc * w
}

fn hc_e2_gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn hc_e2_build_polyphase_lut(src_rate: u32, dst_rate: u32) -> Option<(u32, u32, Vec<[f32; SINC_TAPS]>)> {
    let g = hc_e2_gcd_u32(src_rate, dst_rate);
    let step_num = src_rate / g;
    let num_phases = dst_rate / g;
    if num_phases == 0 || num_phases > 1024 {
        return None;
    }
    let cutoff = (0.94_f64).min(0.94 * (dst_rate as f64 / src_rate as f64));
    let half = SINC_HALF as f64;
    let mut table = Vec::with_capacity(num_phases as usize);
    for p in 0..num_phases {
        let frac = p as f64 / num_phases as f64;
        let mut row = [0.0f32; SINC_TAPS];
        let mut wsum = 0.0f64;
        for t in 0..SINC_TAPS {
            let k = t as isize - (SINC_HALF as isize - 1);
            let x = k as f64 - frac;
            let w = blackman_harris_sinc(x * cutoff, half);
            row[t] = w as f32;
            wsum += w;
        }
        if wsum.abs() > 1e-12 {
            let inv = (1.0 / wsum) as f32;
            for v in &mut row {
                *v *= inv;
            }
        }
        table.push(row);
    }
    Some((step_num, num_phases, table))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn hc_e2_dot32_avx2_inner(samples: *const f32, taps: *const f32) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut acc = _mm256_fmadd_ps(_mm256_loadu_ps(samples), _mm256_loadu_ps(taps), _mm256_setzero_ps());
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(samples.add(8)), _mm256_loadu_ps(taps.add(8)), acc);
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(samples.add(16)), _mm256_loadu_ps(taps.add(16)), acc);
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(samples.add(24)), _mm256_loadu_ps(taps.add(24)), acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let s1 = _mm_add_ss(s2, _mm_movehl_ps(shuf, s2));
    _mm_cvtss_f32(s1)
}

#[inline]
fn hc_e2_dot32_fast(samples: &[f32], taps: &[f32; SINC_TAPS], use_avx2: bool) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 && samples.len() >= SINC_TAPS {
        // SAFETY: Runtime verified AVX2+FMA and slice length >= 32.
        return unsafe { hc_e2_dot32_avx2_inner(samples.as_ptr(), taps.as_ptr()) };
    }
    let _ = use_avx2;
    let mut acc = 0.0f32;
    for i in 0..SINC_TAPS {
        acc += samples[i] * taps[i];
    }
    acc
}

/// Seamless per-channel streaming resampler supporting exact AVX2 2x half-band (`48->96 kHz`),
/// L1-cached precomputed polyphase LUT + AVX2+FMA (`44.1->96 kHz`, 320x32 = 40 KB),
/// and general windowed-sinc fallback.
pub struct PolyphaseResampler {
    src_rate: u32,
    dst_rate: u32,
    exact_2x: bool,
    phase: f64,
    step: f64,
    lut_step_num: u32,
    lut_num_phases: u32,
    lut_phase_idx: u32,
    lut_src_pos: usize,
    lut_table: Option<Vec<[f32; SINC_TAPS]>>,
    use_avx2: bool,
    hist: Vec<f32>,
    avx2_seen: bool,
}

impl PolyphaseResampler {
    pub fn new(src_rate: u32, dst_rate: u32) -> Self {
        let sr = src_rate.max(8_000);
        let dr = dst_rate.max(8_000);
        let exact_2x = dr == sr.saturating_mul(2);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let use_avx2 = false;

        let (lut_step_num, lut_num_phases, lut_table) = if !exact_2x && sr != dr {
            match hc_e2_build_polyphase_lut(sr, dr) {
                Some((sn, np, tbl)) => (sn, np, Some(tbl)),
                None => (0, 0, None),
            }
        } else {
            (0, 0, None)
        };
        Self {
            src_rate: sr,
            dst_rate: dr,
            exact_2x,
            phase: 0.0,
            step: sr as f64 / dr as f64,
            lut_step_num,
            lut_num_phases,
            lut_phase_idx: 0,
            lut_src_pos: 0,
            lut_table,
            use_avx2,
            hist: vec![0.0f32; SINC_TAPS],
            avx2_seen: false,
        }
    }

    pub fn avx2_used(&self) -> bool {
        self.avx2_seen
    }

    pub fn process_chunk(&mut self, input: &[f32], out: &mut Vec<f32>) {
        out.clear();
        if input.is_empty() {
            return;
        }
        if self.src_rate == self.dst_rate {
            out.extend_from_slice(input);
            return;
        }
        if self.exact_2x && input.len() >= 24 {
            let pad = 16usize;
            let mut buf = Vec::with_capacity(pad + input.len());
            buf.extend_from_slice(&self.hist[SINC_TAPS - pad..]);
            buf.extend_from_slice(input);
            let mut doubled = vec![0.0f32; buf.len() * 2];
            let (written, avx2) = upsample_2x_halfband_fast(&buf, &mut doubled);
            if avx2 {
                self.avx2_seen = true;
            }
            if written >= pad * 2 {
                let start = (pad - 8) * 2;
                let end = (written.saturating_sub(16)).min(start + input.len() * 2);
                if end > start {
                    out.extend_from_slice(&doubled[start..end]);
                }
                while out.len() < input.len() * 2 {
                    let last = *out.last().unwrap_or(&0.0);
                    out.push(last);
                }
                out.truncate(input.len() * 2);
            }
            self.update_hist(input);
            return;
        }

        // Fast L1-cached Polyphase LUT + AVX2+FMA path (zero sin/cos calls per sample!)
        let mut work = Vec::with_capacity(self.hist.len() + input.len());
        work.extend_from_slice(&self.hist);
        work.extend_from_slice(input);
        let est = ((input.len() as f64) * (self.dst_rate as f64 / self.src_rate as f64)).ceil() as usize + 8;
        out.reserve(est);

        if let Some(ref table) = self.lut_table {
            let use_avx2 = self.use_avx2;
            if use_avx2 {
                self.avx2_seen = true;
            }
            let num_phases = self.lut_num_phases;
            let step_num = self.lut_step_num;
            let limit = input.len();
            while self.lut_src_pos < limit {
                let win_start = self.lut_src_pos + 1;
                if win_start + SINC_TAPS <= work.len() {
                    let taps = &table[self.lut_phase_idx as usize];
                    out.push(hc_e2_dot32_fast(&work[win_start..win_start + SINC_TAPS], taps, use_avx2));
                } else {
                    out.push(work[self.lut_src_pos + SINC_HALF]);
                }
                let next = self.lut_phase_idx + step_num;
                self.lut_src_pos += (next / num_phases) as usize;
                self.lut_phase_idx = next % num_phases;
            }
            self.lut_src_pos -= limit;
            self.update_hist(input);
            return;
        }

        // Arbitrary-rate fallback
        let cutoff = (0.94_f64).min(0.94 * (self.dst_rate as f64 / self.src_rate as f64));
        let half = SINC_HALF as f64;
        let max_pos = input.len() as f64;

        while self.phase < max_pos {
            let center = SINC_HALF as f64 + self.phase;
            let idx0 = center.floor() as isize;
            let frac = center - idx0 as f64;
            let mut acc = 0.0f64;
            let mut wsum = 0.0f64;
            for k in -(SINC_HALF as isize - 1)..=(SINC_HALF as isize) {
                let si = idx0 + k;
                if si >= 0 && (si as usize) < work.len() {
                    let x = k as f64 - frac;
                    let w = blackman_harris_sinc(x * cutoff, half);
                    acc += work[si as usize] as f64 * w;
                    wsum += w;
                }
            }
            let sample = if wsum.abs() > 1e-9 { acc / wsum } else { 0.0 };
            out.push(sample as f32);
            self.phase += self.step;
        }
        self.phase -= max_pos;
        self.update_hist(input);
    }

    fn update_hist(&mut self, input: &[f32]) {
        if input.len() >= SINC_TAPS {
            self.hist.copy_from_slice(&input[input.len() - SINC_TAPS..]);
        } else {
            let keep = SINC_TAPS - input.len();
            self.hist.copy_within(input.len().., 0);
            self.hist[keep..].copy_from_slice(input);
        }
    }
}

/// Adaptive high-frequency cutoff estimator + `BalTrit64` silence gate + `S^3` harmonic air.
pub struct AdaptiveHarmonicAirState {
    mode: AudioAirMode,
    hp_prev_x: f32,
    hp_prev_y: f32,
    lp_bass: f32,
    env: f32,
    hf_energy_sum: f64,
    mid_energy_sum: f64,
    silent_blocks: u64,
    total_blocks: u64,
    src_rate_hz: u32,
}

impl AdaptiveHarmonicAirState {
    pub fn new(mode: AudioAirMode, src_rate_hz: u32) -> Self {
        Self {
            mode,
            hp_prev_x: 0.0,
            hp_prev_y: 0.0,
            lp_bass: 0.0,
            env: 0.0,
            hf_energy_sum: 0.0,
            mid_energy_sum: 0.0,
            silent_blocks: 0,
            total_blocks: 0,
            src_rate_hz: src_rate_hz.max(8_000),
        }
    }

    pub fn process_in_place(&mut self, samples: &mut [f32], dst_rate_hz: u32) {
        let hp_alpha = (-2.0 * std::f32::consts::PI * 11_000.0 / dst_rate_hz.max(8_000) as f32).exp();
        let bass_alpha = 1.0 - (-2.0 * std::f32::consts::PI * 85.0 / dst_rate_hz.max(8_000) as f32).exp();
        let air_gain = match self.mode {
            AudioAirMode::Purist => 0.0,
            AudioAirMode::NaturalAir => 0.14,
            AudioAirMode::WarmMaster => 0.18,
        };
        let bass_gain = match self.mode {
            AudioAirMode::WarmMaster => 0.06,
            _ => 0.0,
        };

        for chunk in samples.chunks_mut(64) {
            self.total_blocks += 1;
            let bt = BalTrit64::from_f32_deadzone(chunk, 1.5e-4);
            if (bt.pos | bt.neg) == 0 {
                self.silent_blocks += 1;
                continue;
            }
            for s in chunk.iter_mut() {
                let x = *s;
                let hp = hp_alpha * (self.hp_prev_y + x - self.hp_prev_x);
                self.hp_prev_x = x;
                self.hp_prev_y = hp;
                self.hf_energy_sum += (hp * hp) as f64;
                self.mid_energy_sum += (x * x) as f64;
                self.env = 0.995 * self.env + 0.005 * x.abs();

                if air_gain > 0.0 {
                    let air = hf_s3_harmonic_air(hp, self.env) - hp;
                    let mut y = x + air * air_gain;
                    if bass_gain > 0.0 {
                        self.lp_bass += bass_alpha * (x - self.lp_bass);
                        y += self.lp_bass * bass_gain;
                    }
                    *s = y;
                }
            }
        }
    }

    pub fn silence_skip_pct(&self) -> f32 {
        if self.total_blocks == 0 {
            0.0
        } else {
            (self.silent_blocks as f64 * 100.0 / self.total_blocks as f64) as f32
        }
    }

    pub fn detected_cutoff_khz(&self) -> f32 {
        let nyq_khz = (self.src_rate_hz as f32) * 0.0005;
        if self.mid_energy_sum <= 1e-12 {
            return nyq_khz.min(20.0);
        }
        let ratio = (self.hf_energy_sum / self.mid_energy_sum).sqrt() as f32;
        if ratio < 0.025 {
            16.0_f32.min(nyq_khz)
        } else if ratio < 0.06 {
            18.5_f32.min(nyq_khz)
        } else if ratio < 0.12 {
            20.0_f32.min(nyq_khz)
        } else {
            22.0_f32.min(nyq_khz)
        }
    }
}

/// Persistent 24-bit signed quantizer with `asinh` ISP limiter + 2nd-order ultrasonic noise shaping.
pub struct StatefulDither24 {
    err1: f32,
    err2: f32,
    rng: u32,
    max_after: f32,
}

impl StatefulDither24 {
    pub fn new(seed: u32) -> Self {
        Self {
            err1: 0.0,
            err2: 0.0,
            rng: seed.max(1) ^ 0x9E37_79B9,
            max_after: 0.0,
        }
    }

    pub fn quantize_i24(&mut self, x: f32) -> i32 {
        const FULL_24: f32 = 8_388_607.0;
        let limited = hf_asinh_true_peak_limit(x);
        if limited.abs() > self.max_after {
            self.max_after = limited.abs();
        }
        let scaled = limited * FULL_24;
        let shaped = scaled - 1.48 * self.err1 + 0.56 * self.err2;
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        let u1 = (self.rng & 0xFFFF) as f32 / 65536.0;
        let u2 = ((self.rng >> 16) & 0xFFFF) as f32 / 65536.0;
        let tpdf = u1 - u2;
        let q = (shaped + tpdf).round().clamp(-8_388_608.0, FULL_24);
        self.err2 = self.err1;
        self.err1 = shaped - q;
        q as i32
    }

    pub fn peak_dbfs(&self) -> f32 {
        if self.max_after > 1e-9 {
            20.0 * self.max_after.log10()
        } else {
            -144.0
        }
    }
}

fn to_dbfs(amp: f32) -> f32 {
    if amp > 1e-9 {
        20.0 * amp.log10()
    } else {
        -144.0
    }
}

fn run_dsp_stream<R: Read, W: Write>(
    mut reader: R,
    mut writer: W,
    channels: usize,
    src_rate_hz: u32,
    cfg: &AudioConvertConfig,
    est_total_frames: u64,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<(f32, f32, f32, f32, bool, u64), String> {
    let chunk_frames = 4096usize;
    let byte_buf_len = chunk_frames * channels * 4;
    let mut raw_buf = vec![0u8; byte_buf_len];
    let mut carry = Vec::<u8>::new();

    let mut ch_in: Vec<Vec<f32>> = (0..channels).map(|_| Vec::with_capacity(chunk_frames)).collect();
    let mut ch_out: Vec<Vec<f32>> = (0..channels).map(|_| Vec::with_capacity(chunk_frames * 3)).collect();
    let mut resamplers: Vec<PolyphaseResampler> = (0..channels)
        .map(|_| PolyphaseResampler::new(src_rate_hz, cfg.target_rate_hz))
        .collect();
    let mut air_states: Vec<AdaptiveHarmonicAirState> = (0..channels)
        .map(|_| AdaptiveHarmonicAirState::new(cfg.air_mode, src_rate_hz))
        .collect();
    let mut dithers: Vec<StatefulDither24> = (0..channels)
        .map(|c| StatefulDither24::new((c as u32).wrapping_add(1)))
        .collect();

    let mut out_bytes = Vec::<u8>::with_capacity(chunk_frames * channels * 9);
    let mut peak_before = 0.0f32;
    let mut total_in_frames = 0u64;
    let mut total_out_frames = 0u64;
    let frame_stride = channels * 4;

    loop {
        let n = reader.read(&mut raw_buf).map_err(|e| format!("pcm read failed: {}", e))?;
        if n == 0 {
            break;
        }
        carry.extend_from_slice(&raw_buf[..n]);
        let avail_frames = carry.len() / frame_stride;
        if avail_frames == 0 {
            continue;
        }
        let consumed = avail_frames * frame_stride;

        for c in 0..channels {
            ch_in[c].clear();
        }
        for f in 0..avail_frames {
            let base = f * frame_stride;
            for c in 0..channels {
                let off = base + c * 4;
                let s = f32::from_le_bytes([carry[off], carry[off + 1], carry[off + 2], carry[off + 3]]);
                let clean = if s.is_finite() { s } else { 0.0 };
                if clean.abs() > peak_before {
                    peak_before = clean.abs();
                }
                ch_in[c].push(clean);
            }
        }
        carry.drain(..consumed);

        let mut min_out = usize::MAX;
        for c in 0..channels {
            resamplers[c].process_chunk(&ch_in[c], &mut ch_out[c]);
            air_states[c].process_in_place(&mut ch_out[c], cfg.target_rate_hz);
            if ch_out[c].len() < min_out {
                min_out = ch_out[c].len();
            }
        }
        if min_out == usize::MAX || min_out == 0 {
            continue;
        }

        out_bytes.clear();
        for i in 0..min_out {
            for c in 0..channels {
                let q = dithers[c].quantize_i24(ch_out[c][i]);
                let le = q.to_le_bytes();
                out_bytes.extend_from_slice(&le[..3]);
            }
        }
        writer
            .write_all(&out_bytes)
            .map_err(|e| format!("pcm s24le write failed: {}", e))?;

        total_in_frames += avail_frames as u64;
        total_out_frames += min_out as u64;
        if est_total_frames > 0 {
            let frac = (total_in_frames as f64 / est_total_frames as f64).clamp(0.0, 0.99) as f32;
            on_progress(frac, "Upsampling 24-bit / 96 kHz...");
        }
    }

    writer.flush().map_err(|e| format!("pcm flush failed: {}", e))?;
    let peak_after_dbfs = dithers
        .iter()
        .map(|d| d.peak_dbfs())
        .fold(-144.0f32, f32::max);
    let silence_pct = air_states.iter().map(|a| a.silence_skip_pct()).sum::<f32>() / channels.max(1) as f32;
    let cutoff = air_states
        .iter()
        .map(|a| a.detected_cutoff_khz())
        .fold(0.0f32, f32::max);
    let avx2 = resamplers.iter().any(|r| r.avx2_used());
    Ok((to_dbfs(peak_before), peak_after_dbfs, silence_pct, cutoff, avx2, total_out_frames))
}

/// Converts any audio file (MP3, AAC, OGG, Opus, WAV, FLAC, etc.) into true 24-bit / 96 kHz `.flac`.
pub fn convert_audio_to_flac2496(
    input: &Path,
    output: &Path,
    cfg: &AudioConvertConfig,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<AudioConvertReport, String> {
    let t0 = Instant::now();
    let tools = discover_media_tools()?;
    let probe = probe_media(input)?;
    let a0 = probe
        .audio_streams
        .first()
        .ok_or_else(|| format!("No audio stream found in {}", input.display()))?;
    let src_rate = a0.sample_rate_hz.max(8_000);
    let channels = a0.channels.clamp(1, 8) as usize;
    let est_frames = (probe.duration_s * src_rate as f64).round() as u64;

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {}", e))?;
        }
    }

    on_progress(0.02, "Spawning 32-bit float decoder & FLAC 24/96 encoder...");
    let mut dec = hc_cmd_no_window(&tools.ffmpeg)
        .args(["-v", "error", "-copyts", "-start_at_zero", "-i"])
        .arg(input)
        .args([
            "-vn",
            "-af",
            "aresample=async=1:first_pts=0",
            "-ac",
            &channels.to_string(),
            "-ar",
            &src_rate.to_string(),
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ffmpeg decode spawn failed: {}", e))?;

    let mut enc_cmd = hc_cmd_no_window(&tools.ffmpeg);
    enc_cmd.args([
        "-v",
        "error",
        "-y",
        "-f",
        "s24le",
        "-ar",
        &cfg.target_rate_hz.to_string(),
        "-ac",
        &channels.to_string(),
        "-i",
        "pipe:0",
    ]);
    if cfg.preserve_metadata {
        enc_cmd
            .arg("-i")
            .arg(input)
            .args([
                "-map",
                "0:a:0",
                "-map",
                "1:v?",
                "-map_metadata",
                "1",
                "-c:v",
                "copy",
                "-disposition:v",
                "attached_pic",
            ]);
    } else {
        enc_cmd.args(["-map", "0:a:0"]);
    }
    let flac_lvl = cfg.flac_level.min(8).to_string();
    enc_cmd
        .args([
            "-c:a",
            "flac",
            "-sample_fmt",
            "s32",
            "-compression_level",
            &flac_lvl,
        ])
        .arg(output)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped());

    let mut enc = enc_cmd
        .spawn()
        .map_err(|e| format!("ffmpeg flac encode spawn failed: {}", e))?;

    let dec_out = dec.stdout.take().ok_or_else(|| "missing decoder stdout".to_string())?;
    let enc_in = enc.stdin.take().ok_or_else(|| "missing encoder stdin".to_string())?;

    let dec_err_pipe = dec.stderr.take();
    let enc_err_pipe = enc.stderr.take();
    let dec_err_buf = Arc::new(Mutex::new(String::new()));
    let enc_err_buf = Arc::new(Mutex::new(String::new()));
    let de_c = Arc::clone(&dec_err_buf);
    let ee_c = Arc::clone(&enc_err_buf);

    let th_dec_err = thread::spawn(move || {
        if let Some(mut e) = dec_err_pipe {
            let mut s = String::new();
            let _ = e.read_to_string(&mut s);
            if let Ok(mut g) = de_c.lock() {
                *g = s;
            }
        }
    });
    let th_enc_err = thread::spawn(move || {
        if let Some(mut e) = enc_err_pipe {
            let mut s = String::new();
            let _ = e.read_to_string(&mut s);
            if let Ok(mut g) = ee_c.lock() {
                *g = s;
            }
        }
    });

    let dsp_res = run_dsp_stream(dec_out, enc_in, channels, src_rate, cfg, est_frames, on_progress);
    let dec_status = dec.wait().map_err(|e| format!("decoder wait failed: {}", e))?;
    let enc_status = enc.wait().map_err(|e| format!("encoder wait failed: {}", e))?;
    let _ = th_dec_err.join();
    let _ = th_enc_err.join();

    let (peak_before, peak_after, silence_pct, cutoff_khz, avx2_used, _out_frames) = dsp_res?;
    if !dec_status.success() {
        let msg = dec_err_buf.lock().map(|g| g.clone()).unwrap_or_default();
        return Err(format!("ffmpeg decode failed: {}", msg.trim()));
    }
    if !enc_status.success() {
        let msg = enc_err_buf.lock().map(|g| g.clone()).unwrap_or_default();
        return Err(format!("ffmpeg flac encode failed: {}", msg.trim()));
    }

    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-4);
    let output_bytes = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    on_progress(1.0, "FLAC 24-bit / 96 kHz complete.");

    Ok(AudioConvertReport {
        input: input.to_path_buf(),
        output: output.to_path_buf(),
        src_rate_hz: src_rate,
        dst_rate_hz: cfg.target_rate_hz,
        channels: channels as u32,
        bits: 24,
        detected_cutoff_khz: cutoff_khz,
        peak_before_dbfs: peak_before,
        peak_after_dbfs: peak_after,
        silence_skip_pct: silence_pct,
        avx2_used,
        elapsed_s,
        realtime_x: probe.duration_s / elapsed_s,
        output_bytes,
    })
}

/// Renders a mastered 24-bit / 96 kHz `.flac` track from either an external audio file or
/// one/more video inputs (concatenating audio seamlessly, inserting silence for silent clips).
pub fn render_mastered_pcm2496_flac(
    inputs: &[PathBuf],
    external_audio: Option<&Path>,
    out_flac: &Path,
    cfg: &AudioConvertConfig,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<AudioConvertReport, String> {
    if let Some(ext) = external_audio {
        return convert_audio_to_flac2496(ext, out_flac, cfg, on_progress);
    }
    if inputs.is_empty() {
        return Err("No video inputs provided for audio mastering".to_string());
    }
    if inputs.len() == 1 {
        let probe = probe_media(&inputs[0])?;
        if !probe.audio_streams.is_empty() {
            return convert_audio_to_flac2496(&inputs[0], out_flac, cfg, on_progress);
        }
        return synthesize_silent_flac2496(out_flac, probe.duration_s.max(0.1), cfg.target_rate_hz);
    }

    // Multi-clip merge: build a unified 48 kHz stereo PCM intermediate via ffmpeg concat filter,
    // then run our native Rust 24-bit / 96 kHz DSP pipeline to produce the final lossless master.
    let tools = discover_media_tools()?;
    let tmp_wav = out_flac.with_extension("merge_tmp.wav");
    let mut cmd = hc_cmd_no_window(&tools.ffmpeg);
    cmd.args(["-v", "error", "-y"]);
    let mut filter = String::new();
    let mut concat_refs = String::new();
    for (idx, p) in inputs.iter().enumerate() {
        cmd.args(["-copyts", "-start_at_zero", "-i"]).arg(p);
        let probe = probe_media(p)?;
        let clip_dur = probe
            .video
            .as_ref()
            .map(|v| v.duration_s)
            .filter(|&d| d > 0.05)
            .unwrap_or(probe.duration_s)
            .max(0.05);
        if probe.audio_streams.is_empty() {
            filter.push_str(&format!(
                "anullsrc=r=48000:cl=stereo:d={:.6}[a{}];",
                clip_dur, idx
            ));
        } else {
            filter.push_str(&format!(
                "[{}:a:0]aresample=48000:async=1:first_pts=0,aformat=sample_fmts=flt:channel_layouts=stereo,apad,atrim=0:{:.6},asetpts=PTS-STARTPTS[a{}];",
                idx, clip_dur, idx
            ));
        }
        concat_refs.push_str(&format!("[a{}]", idx));
    }
    filter.push_str(&format!("{}concat=n={}:v=0:a=1[aout]", concat_refs, inputs.len()));
    cmd.args([
        "-filter_complex",
        &filter,
        "-map",
        "[aout]",
        "-c:a",
        "pcm_f32le",
    ])
    .arg(&tmp_wav);

    on_progress(0.05, "Concatenating multi-clip audio streams...");
    let status = cmd
        .status()
        .map_err(|e| format!("ffmpeg audio concat failed: {}", e))?;
    if !status.success() {
        let _ = std::fs::remove_file(&tmp_wav);
        return Err("ffmpeg audio concat returned non-zero status".to_string());
    }
    let mut no_meta = cfg.clone();
    no_meta.preserve_metadata = false;
    let res = convert_audio_to_flac2496(&tmp_wav, out_flac, &no_meta, on_progress);
    let _ = std::fs::remove_file(&tmp_wav);
    res
}

fn synthesize_silent_flac2496(out_flac: &Path, duration_s: f64, rate_hz: u32) -> Result<AudioConvertReport, String> {
    let tools = discover_media_tools()?;
    let st = hc_cmd_no_window(&tools.ffmpeg)
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            &format!("anullsrc=r={}:cl=stereo", rate_hz),
            "-t",
            &format!("{:.6}", duration_s),
            "-c:a",
            "flac",
            "-sample_fmt",
            "s32",
        ])
        .arg(out_flac)
        .status()
        .map_err(|e| format!("ffmpeg silent flac failed: {}", e))?;
    if !st.success() {
        return Err("ffmpeg silent flac returned non-zero".to_string());
    }
    let output_bytes = std::fs::metadata(out_flac).map(|m| m.len()).unwrap_or(0);
    Ok(AudioConvertReport {
        input: PathBuf::from("anullsrc"),
        output: out_flac.to_path_buf(),
        src_rate_hz: rate_hz,
        dst_rate_hz: rate_hz,
        channels: 2,
        bits: 24,
        detected_cutoff_khz: 24.0,
        peak_before_dbfs: -144.0,
        peak_after_dbfs: -144.0,
        silence_skip_pct: 100.0,
        avx2_used: false,
        elapsed_s: 0.01,
        realtime_x: 100.0,
        output_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampler_48k_to_96k_exact_length_and_clean_sine() {
        let mut r = PolyphaseResampler::new(48_000, 96_000);
        let n = 4800usize;
        let inp: Vec<f32> = (0..n)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 48_000.0).sin())
            .collect();
        let mut out = Vec::new();
        r.process_chunk(&inp, &mut out);
        assert_eq!(out.len(), n * 2);
        let peak = out.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        assert!(peak > 0.45 && peak < 0.55, "unexpected peak {}", peak);
    }

    #[test]
    fn resampler_44100_to_96k_ratio_matches() {
        let mut r = PolyphaseResampler::new(44_100, 96_000);
        let inp: Vec<f32> = (0..4410)
            .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 44_100.0).sin())
            .collect();
        let mut out = Vec::new();
        r.process_chunk(&inp, &mut out);
        let expected = 9600isize;
        assert!(
            (out.len() as isize - expected).abs() <= 4,
            "got {} expected ~{}",
            out.len(),
            expected
        );
    }

    #[test]
    fn dither_24bit_respects_isp_ceiling() {
        let mut d = StatefulDither24::new(42);
        for i in 0..1024 {
            let hot = 1.65 * (i as f32 * 0.13).sin();
            let q = d.quantize_i24(hot);
            assert!((-8_388_608..=8_388_607).contains(&q));
        }
        assert!(d.peak_dbfs() <= -0.49, "peak_dbfs={}", d.peak_dbfs());
    }

    #[test]
    fn baltrit_silence_gate_detects_quiet_input() {
        let mut air = AdaptiveHarmonicAirState::new(AudioAirMode::NaturalAir, 44_100);
        let mut buf = vec![0.0f32; 640];
        air.process_in_place(&mut buf, 96_000);
        assert!((air.silence_skip_pct() - 100.0).abs() < 0.1);
    }
}

use crate::hyper_conv_media::hc_cmd_no_window;
