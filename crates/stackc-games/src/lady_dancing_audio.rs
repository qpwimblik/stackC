//! Choreography-Synced Stereo 48 kHz Orchestral Accompaniment for `Lady Dancing 2.0`.
//!
//! Pure Rust `std`, zero external crates, mastered through `stackc::hyperwin_hifi_audio`
//! (`hf_s3_harmonic_air` + `hf_asinh_true_peak_limit`). Loopable click-free stereo PCM WAVs.

use std::f32::consts::TAU;

use stackc::hyperwin_hifi_audio::{hf_asinh_true_peak_limit, hf_s3_harmonic_air};

pub const LADY_AUDIO_SR: u32 = 48_000;

fn encode_stereo_wav_i16(left: &[f32], right: &[f32], sr: u32) -> Vec<u8> {
    let frames = left.len().min(right.len());
    let data_bytes = (frames * 4) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity((44 + data_bytes) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&2u16.to_le_bytes()); // Stereo
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..frames {
        let ql = (left[i].clamp(-0.96, 0.96) * 32767.0).round() as i16;
        let qr = (right[i].clamp(-0.96, 0.96) * 32767.0).round() as i16;
        out.extend_from_slice(&ql.to_le_bytes());
        out.extend_from_slice(&qr.to_le_bytes());
    }
    out
}

#[inline]
fn master_stereo_with_hall(l: &mut [f32], r: &mut [f32], sr: u32, reverb_mix: f32) {
    let n = l.len();
    let d1 = (sr as usize * 37) / 1000;
    let d2 = (sr as usize * 67) / 1000;
    let d3 = (sr as usize * 113) / 1000;
    let mut rev_l = vec![0.0_f32; n];
    let mut rev_r = vec![0.0_f32; n];
    for i in 0..n {
        let p1 = if i >= d1 { l[i - d1] } else { l[(n + i - d1) % n] };
        let p2 = if i >= d2 { r[i - d2] } else { r[(n + i - d2) % n] };
        let p3 = if i >= d3 { 0.5 * (l[i - d3] + r[i - d3]) } else { 0.5 * (l[(n + i - d3) % n] + r[(n + i - d3) % n]) };
        rev_l[i] = p2 * 0.48 + p3 * 0.34;
        rev_r[i] = p1 * 0.48 + p3 * 0.34;
    }
    let mut lp_l = 0.0_f32;
    let mut lp_r = 0.0_f32;
    for i in 0..n {
        let dry_l = l[i] * (1.0 - reverb_mix) + rev_l[i] * reverb_mix;
        let dry_r = r[i] * (1.0 - reverb_mix) + rev_r[i] * reverb_mix;
        lp_l += 0.14 * (dry_l - lp_l);
        lp_r += 0.14 * (dry_r - lp_r);
        let hp_l = dry_l - lp_l;
        let hp_r = dry_r - lp_r;
        let air_l = hf_s3_harmonic_air(hp_l, dry_l.abs().min(1.0)) * 0.22;
        let air_r = hf_s3_harmonic_air(hp_r, dry_r.abs().min(1.0)) * 0.22;
        l[i] = hf_asinh_true_peak_limit((dry_l + air_l) * 0.92);
        r[i] = hf_asinh_true_peak_limit((dry_r + air_r) * 0.92);
    }
}

/// Synthesizes one of the 3 seamless loopable stereo 48 kHz orchestral tracks:
/// - `0`: Ballet Pirouette (D-Major 3/4 Music-Box Celesta + Pizzicato + Harp)
/// - `1`: Viennese Waltz (G-Major 3/4 Sweeping Strings + Horn Pad + Harp)
/// - `2`: Silk Ribbon Flow (F-Lydian Ethereal Harp + Glass Strings + Bell Chimes)
pub fn synth_lady_dance_track_wav(style_idx: usize) -> Vec<u8> {
    let sr = LADY_AUDIO_SR as usize;
    let dur_s: usize = 8;
    let n = sr * dur_s;
    let mut left = vec![0.0_f32; n];
    let mut right = vec![0.0_f32; n];

    let quant_f = |f: f32| -> f32 { ((f * (dur_s as f32)).round() / (dur_s as f32)).max(20.0) };

    match style_idx % 3 {
        0 => {
            // Ballet Pirouette: D-Major 3/4 music-box celesta & soft strings
            let chords: [[f32; 4]; 4] = [
                [146.83, 220.00, 293.66, 369.99], // Dmaj
                [123.47, 185.00, 246.94, 293.66], // Bm
                [196.00, 246.94, 293.66, 392.00], // Gmaj
                [220.00, 277.18, 329.63, 440.00], // Amaj
            ];
            let arp = [587.33_f32, 739.99, 880.00, 739.99, 659.25, 587.33, 554.37, 493.88, 587.33, 739.99, 880.00, 1174.66];
            for i in 0..n {
                let t = (i as f32) / (sr as f32);
                let bar = ((t * 0.5) as usize) % 4;
                let bt = (t * 0.5).fract();
                let env_pad = 0.65 + 0.35 * (TAU * 0.25 * t).sin();
                let ch = &chords[bar];
                let mut pad_l = 0.0_f32;
                let mut pad_r = 0.0_f32;
                for (k, &f) in ch.iter().enumerate() {
                    let fq = quant_f(f);
                    let w = (TAU * fq * t).sin() * 0.085 + (TAU * fq * 2.0 * t).sin() * 0.018;
                    if (k & 1) == 0 { pad_l += w; pad_r += w * 0.55; } else { pad_r += w; pad_l += w * 0.55; }
                }
                let beat_pos = (t * 3.0).fract();
                let pizz_env = (beat_pos / 0.015).min(1.0) * (-beat_pos * 9.0).exp();
                let pizz_f = quant_f(if (t * 3.0) as usize % 3 == 0 { ch[0] } else { ch[1] });
                let pizz = (TAU * pizz_f * t).sin() * pizz_env * 0.14;
                let note_idx = ((t * 3.0) as usize) % arp.len();
                let nt = (t * 3.0).fract();
                let cel_env = (nt / 0.008).min(1.0) * (-nt * 4.2).exp();
                let cf = quant_f(arp[note_idx]);
                let cel = ((TAU * cf * t).sin() * 0.13 + (TAU * cf * 3.0 * t).sin() * 0.032) * cel_env;
                let pan = 0.5 + 0.32 * (bt * TAU).sin();
                left[i] = pad_l * env_pad + pizz * 0.72 + cel * pan;
                right[i] = pad_r * env_pad + pizz * 0.72 + cel * (1.0 - pan);
            }
            master_stereo_with_hall(&mut left, &mut right, LADY_AUDIO_SR, 0.28);
        }
        1 => {
            // Viennese Waltz: G-Major sweeping lush 3/4 strings + horn swell
            let chords: [[f32; 4]; 4] = [
                [196.00, 246.94, 293.66, 392.00], // G
                [164.81, 196.00, 246.94, 329.63], // Em
                [130.81, 196.00, 261.63, 329.63], // C
                [146.83, 220.00, 293.66, 369.99], // D
            ];
            let mel = [392.0_f32, 493.88, 587.33, 659.25, 587.33, 493.88, 523.25, 587.33];
            for i in 0..n {
                let t = (i as f32) / (sr as f32);
                let bar = ((t * 0.5) as usize) % 4;
                let waltz_beat = (t * 2.25).fract();
                let accent = if (t * 2.25) as usize % 3 == 0 { 1.0 } else { 0.58 };
                let swell = (0.55 + 0.45 * (TAU * 0.375 * t).sin()) * accent;
                let ch = &chords[bar];
                let mut sl = 0.0_f32;
                let mut sr_v = 0.0_f32;
                for (k, &f) in ch.iter().enumerate() {
                    let fq = quant_f(f);
                    let vib = 1.0 + 0.0022 * (TAU * 5.0 * t).sin();
                    let s = (TAU * fq * vib * t).sin() * 0.095 + (TAU * fq * 2.0 * t).sin() * 0.025;
                    if (k & 1) == 0 { sl += s; sr_v += s * 0.6; } else { sr_v += s; sl += s * 0.6; }
                }
                let mi = ((t * 1.0) as usize) % mel.len();
                let mt = t.fract();
                let m_env = (mt / 0.045).min(1.0) * (1.0 - mt * 0.55);
                let mf = quant_f(mel[mi]);
                let lead = (TAU * mf * t).sin() * 0.14 * m_env * (0.85 + 0.15 * (TAU * 4.5 * t).sin());
                let bass_env = (-waltz_beat * 5.5).exp();
                let bass = (TAU * quant_f(ch[0] * 0.5) * t).sin() * 0.16 * bass_env * accent;
                left[i] = sl * swell + lead * 0.62 + bass;
                right[i] = sr_v * swell + lead * 0.48 + bass;
            }
            master_stereo_with_hall(&mut left, &mut right, LADY_AUDIO_SR, 0.34);
        }
        _ => {
            // Silk Ribbon Flow: F-Lydian ethereal harp & bell shimmer
            let notes = [174.61_f32, 261.63, 329.63, 392.00, 493.88, 523.25, 659.25, 783.99];
            for i in 0..n {
                let t = (i as f32) / (sr as f32);
                let lfo = 0.68 + 0.32 * (TAU * 0.25 * t).sin();
                let mut pl = 0.0_f32;
                let mut pr = 0.0_f32;
                for (k, &f) in notes.iter().take(5).enumerate() {
                    let fq = quant_f(f);
                    let w = (TAU * fq * t).sin() * (0.08 / (1.0 + k as f32 * 0.22));
                    if (k & 1) == 0 { pl += w; pr += w * 0.72; } else { pr += w; pl += w * 0.72; }
                }
                let hi = ((t * 2.0) as usize) % notes.len();
                let ht = (t * 2.0).fract();
                let env_h = (ht / 0.012).min(1.0) * (-ht * 3.1).exp();
                let hf = quant_f(notes[hi] * 2.0);
                let chime = ((TAU * hf * t).sin() * 0.11 + (TAU * hf * 2.0 * t).sin() * 0.025) * env_h;
                let pan = 0.5 + 0.38 * (TAU * 0.125 * t).sin();
                left[i] = pl * lfo + chime * pan;
                right[i] = pr * lfo + chime * (1.0 - pan);
            }
            master_stereo_with_hall(&mut left, &mut right, LADY_AUDIO_SR, 0.38);
        }
    }

    encode_stereo_wav_i16(&left, &right, LADY_AUDIO_SR)
}

#[cfg(windows)]
#[allow(clashing_extern_declarations)]
mod win_audio_ffi {
    pub const SND_SYNC: u32 = 0x0000;
    pub const SND_ASYNC: u32 = 0x0001;
    pub const SND_MEMORY: u32 = 0x0004;
    pub const SND_LOOP: u32 = 0x0008;
    #[link(name = "winmm")]
    extern "system" {
        pub fn PlaySoundW(psz_sound: *const u8, hmod: isize, fdw_sound: u32) -> i32;
    }
}

pub struct LadyAudioPlayer {
    tracks: [Option<Vec<u8>>; 3],
    pub enabled: bool,
    active_style: Option<usize>,
}

impl Default for LadyAudioPlayer {
    fn default() -> Self {
        Self::new()
    }
}

impl LadyAudioPlayer {
    pub fn new() -> Self {
        Self {
            tracks: [None, None, None],
            enabled: false,
            active_style: None,
        }
    }

    pub fn ensure_track(&mut self, style_idx: usize) -> &[u8] {
        let idx = style_idx % 3;
        if self.tracks[idx].is_none() {
            self.tracks[idx] = Some(synth_lady_dance_track_wav(idx));
        }
        self.tracks[idx].as_deref().unwrap_or(&[])
    }

    pub fn start_style(&mut self, style_idx: usize) {
        let idx = style_idx % 3;
        if self.enabled && self.active_style == Some(idx) {
            return;
        }
        self.enabled = true;
        self.active_style = Some(idx);
        let _ = self.ensure_track(idx);
        #[cfg(windows)]
        if let Some(wav) = self.tracks[idx].as_ref() {
            // SAFETY: `wav` lives inside `self.tracks` while playing and is stopped in `stop()` / `Drop`.
            unsafe {
                let _ = win_audio_ffi::PlaySoundW(
                    wav.as_ptr(),
                    0,
                    win_audio_ffi::SND_MEMORY | win_audio_ffi::SND_ASYNC | win_audio_ffi::SND_LOOP,
                );
            }
        }
    }

    pub fn set_enabled(&mut self, enabled: bool, current_style: usize) {
        if enabled {
            self.start_style(current_style);
        } else {
            self.stop_playback();
        }
    }

    pub fn stop_playback(&mut self) {
        self.enabled = false;
        self.active_style = None;
        #[cfg(windows)]
        // SAFETY: Passing null stops active async `PlaySoundW` before releasing memory buffer.
        unsafe {
            let _ = win_audio_ffi::PlaySoundW(std::ptr::null(), 0, win_audio_ffi::SND_SYNC);
        }
    }
}

impl Drop for LadyAudioPlayer {
    fn drop(&mut self) {
        self.stop_playback();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lady_audio_all_3_tracks_valid_48k_stereo_mastered() {
        for s in 0..3usize {
            let wav = synth_lady_dance_track_wav(s);
            assert!(wav.len() > 44 + 48_000 * 4);
            assert_eq!(&wav[0..4], b"RIFF");
            assert_eq!(&wav[8..12], b"WAVE");
            let ch = u16::from_le_bytes([wav[22], wav[23]]);
            let sr = u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]);
            assert_eq!(ch, 2);
            assert_eq!(sr, 48_000);
            let mut sum_sq = 0.0_f64;
            let mut max_abs = 0.0_f32;
            let ns = (wav.len() - 44) / 2;
            for k in (0..ns).step_by(8) {
                let off = 44 + k * 2;
                let smp = (i16::from_le_bytes([wav[off], wav[off + 1]]) as f32) / 32768.0;
                max_abs = max_abs.max(smp.abs());
                sum_sq += (smp as f64) * (smp as f64);
            }
            let rms = (sum_sq / ((ns / 8).max(1) as f64)).sqrt();
            assert!(rms > 0.02, "track {} too quiet rms={}", s, rms);
            assert!(max_abs <= 0.99, "track {} clipped max_abs={}", s, max_abs);
        }
    }
}
