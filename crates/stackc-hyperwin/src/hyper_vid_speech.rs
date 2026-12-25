//! Hyper Video Speech — Stage 3: Audio-First `piper.exe` Synthesis, Exact Millisecond
//! Duration & Wan2.2 `4k+1` Frame Lock, `BalTrit64` Acoustic VAD + Viseme Envelope,
//! 16 kHz Lip-Sync Clip Export (for Stage 4), Smooth `asinh` Sidechain Ducking, and
//! 24-bit / 96 kHz `.flac` Mastering.
//!
//! Compact leaf module (`fan_out = 5` -> `stackc::altbt_swar`, `stackc::hyperfocal`,
//! `crate::hyper_conv_audio`, `crate::hyper_vid_director`, `crate::hyper_vid_runtime`,
//! `cycles = 0`, zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`).

use std::fs;
use std::path::{Path, PathBuf};

use stackc::altbt_swar::BalTrit64;
use stackc::hyperfocal::hf_asinh_fast_f32;

use crate::hyper_conv_audio::{convert_audio_to_flac2496, AudioConvertConfig, AudioConvertReport};
use crate::hyper_vid_director::{hv_dir_align_wan_frames, DirectorStoryboard};
use crate::hyper_vid_runtime::{hv_rt_synthesize_piper_wav_ex, HyperVideoRuntimePaths};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisemeClass {
    Silent,
    Closed,
    Narrow,
    Mid,
    Wide,
}

impl VisemeClass {
    pub fn hv_sp_viseme_tag(self) -> &'static str {
        match self {
            Self::Silent => "silent",
            Self::Closed => "closed",
            Self::Narrow => "narrow",
            Self::Mid => "mid",
            Self::Wide => "wide",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrameViseme {
    pub frame_idx: usize,
    pub active_speech: bool,
    pub rms: f32,
    pub mouth_open: f32,
    pub zcr: f32,
    pub viseme: VisemeClass,
}

#[derive(Clone, Debug)]
pub struct BeatSpeechTrack {
    pub beat_index: usize,
    pub speaker_id: String,
    pub voice_key: String,
    pub spoken_text: String,
    pub raw_wav_path: PathBuf,
    pub lipsync_16k_wav: Option<PathBuf>,
    pub start_s: f32,
    pub speech_dur_s: f32,
    pub locked_beat_dur_s: f32,
    pub active_speech_pct: f32,
    pub visemes: Vec<FrameViseme>,
}

#[derive(Clone, Debug)]
pub struct SpeechMasterConfig {
    pub timeline_sr_hz: u32,
    pub beat_pad_s: f32,
    pub bg_bed_wav: Option<PathBuf>,
    pub bg_bed_gain: f32,
    pub duck_db: f32,
    pub enable_jcut_bridges: bool,
    pub audio_cfg: AudioConvertConfig,
}

impl Default for SpeechMasterConfig {
    fn default() -> Self {
        Self {
            timeline_sr_hz: 48_000,
            beat_pad_s: 0.30,
            bg_bed_wav: None,
            bg_bed_gain: 0.22,
            duck_db: -6.5,
            enable_jcut_bridges: true,
            audio_cfg: AudioConvertConfig::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpeechMasterReport {
    pub tracks: Vec<BeatSpeechTrack>,
    pub master_flac_2496: PathBuf,
    pub mix_wav_48k: PathBuf,
    pub timeline_json: PathBuf,
    pub total_duration_s: f32,
    pub speaking_beats: usize,
    pub lipsync_wavs_written: usize,
    pub audio_report: AudioConvertReport,
    pub summary: String,
}

/// Reads a RIFF/WAVE PCM16 mono or stereo file into `(sample_rate_hz, mono_f32)`.
pub fn hv_sp_read_wav_mono_f32(path: &Path) -> Result<(u32, Vec<f32>), String> {
    let b = fs::read(path).map_err(|e| format!("read wav failed ({}): {}", path.display(), e))?;
    if b.len() < 44 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err(format!("invalid RIFF/WAVE header: {}", path.display()));
    }
    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut bits_per_sample = 0u16;
    let mut audio_format = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let sz = u32::from_le_bytes([b[pos + 4], b[pos + 5], b[pos + 6], b[pos + 7]]) as usize;
        pos += 8;
        let end = pos.saturating_add(sz).min(b.len());
        if id == b"fmt " && end - pos >= 16 {
            audio_format = u16::from_le_bytes([b[pos], b[pos + 1]]);
            channels = u16::from_le_bytes([b[pos + 2], b[pos + 3]]);
            sample_rate = u32::from_le_bytes([b[pos + 4], b[pos + 5], b[pos + 6], b[pos + 7]]);
            bits_per_sample = u16::from_le_bytes([b[pos + 14], b[pos + 15]]);
        } else if id == b"data" {
            data_slice = Some(&b[pos..end]);
            break;
        }
        pos = end + (sz & 1);
    }

    let data = data_slice.ok_or_else(|| format!("missing WAV data chunk: {}", path.display()))?;
    if sample_rate == 0 || channels == 0 {
        return Err("invalid WAV fmt chunk".to_string());
    }
    if audio_format != 1 || bits_per_sample != 16 {
        return Err(format!("expected PCM16 WAV, got fmt={} bits={}", audio_format, bits_per_sample));
    }

    let ch = channels as usize;
    let frame_bytes = ch * 2;
    let frames = data.len() / frame_bytes;
    let mut mono = Vec::with_capacity(frames);
    let inv_i16 = 1.0f32 / 32768.0f32;
    for f in 0..frames {
        let base = f * frame_bytes;
        let mut acc = 0.0f32;
        for c in 0..ch {
            let off = base + c * 2;
            let s = i16::from_le_bytes([data[off], data[off + 1]]) as f32;
            acc += s * inv_i16;
        }
        mono.push(acc / ch as f32);
    }
    Ok((sample_rate, mono))
}

/// Writes a clean PCM16 mono WAV file (used for `16,000 Hz` Stage 4 lip-sync clips).
pub fn hv_sp_write_wav_i16_mono(path: &Path, sr: u32, mono: &[f32]) -> Result<(), String> {
    let data_bytes = (mono.len() * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    hv_sp_push_wav_header(&mut buf, sr, 1, data_bytes);
    for &s in mono {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    hv_sp_write_parent_bytes(path, &buf)
}

/// Writes a clean PCM16 stereo WAV file (`48,000 Hz` timeline master mix prior to 24/96 FLAC).
pub fn hv_sp_write_wav_i16_stereo(
    path: &Path,
    sr: u32,
    left: &[f32],
    right: &[f32],
) -> Result<(), String> {
    let n = left.len().min(right.len());
    let data_bytes = (n * 4) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    hv_sp_push_wav_header(&mut buf, sr, 2, data_bytes);
    for i in 0..n {
        let ql = (left[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let qr = (right[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&ql.to_le_bytes());
        buf.extend_from_slice(&qr.to_le_bytes());
    }
    hv_sp_write_parent_bytes(path, &buf)
}

fn hv_sp_push_wav_header(buf: &mut Vec<u8>, sr: u32, channels: u16, data_bytes: u32) {
    let byte_rate = sr.saturating_mul(channels as u32).saturating_mul(2);
    let block_align = channels.saturating_mul(2);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36u32.saturating_add(data_bytes)).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sr.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
}

fn hv_sp_write_parent_bytes(path: &Path, buf: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(path, buf).map_err(|e| format!("write wav failed ({}): {}", path.display(), e))
}

/// Exact-ratio linear resampler for timeline (`22050 -> 48000`) and lip-sync (`22050 -> 16000`).
pub fn hv_sp_resample_linear(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if input.is_empty() || src_sr == 0 || dst_sr == 0 {
        return Vec::new();
    }
    if src_sr == dst_sr {
        return input.to_vec();
    }
    let out_len = (((input.len() as u64) * (dst_sr as u64)) / (src_sr as u64)).max(1) as usize;
    let ratio = (src_sr as f64) / (dst_sr as f64);
    let max_idx = input.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = (pos as usize).min(max_idx);
        let next = (idx + 1).min(max_idx);
        let frac = (pos - idx as f64) as f32;
        out.push(input[idx] + (input[next] - input[idx]) * frac);
    }
    out
}

/// Extracts per-video-frame `BalTrit64` acoustic VAD + `asinh`-conditioned mouth-open visemes.
pub fn hv_sp_extract_visemes(
    samples: &[f32],
    sr: u32,
    num_frames: usize,
    fps: u32,
) -> Vec<FrameViseme> {
    if num_frames == 0 || fps == 0 || sr == 0 {
        return Vec::new();
    }
    let win = ((sr as f64) / (fps as f64)).round().max(1.0) as usize;
    let asinh_norm = hf_asinh_fast_f32(6.0).max(1e-4);
    let mut out = Vec::with_capacity(num_frames);
    let mut probe = [0.0f32; 64];

    for f in 0..num_frames {
        let st = f * win;
        let end = (st + win).min(samples.len());
        if st >= end {
            out.push(FrameViseme {
                frame_idx: f,
                active_speech: false,
                rms: 0.0,
                mouth_open: 0.0,
                zcr: 0.0,
                viseme: VisemeClass::Silent,
            });
            continue;
        }
        let seg = &samples[st..end];
        let mut sq = 0.0f32;
        let mut zc = 0u32;
        let mut prev = seg[0];
        for &x in seg {
            sq += x * x;
            if (x >= 0.0) != (prev >= 0.0) {
                zc += 1;
            }
            prev = x;
        }
        let rms = (sq / seg.len() as f32).sqrt();
        let zcr = (zc as f32) / (seg.len().max(1) as f32);

        let stride = (seg.len() / 64).max(1);
        for (i, slot) in probe.iter_mut().enumerate() {
            *slot = seg[(i * stride).min(seg.len() - 1)];
        }
        let bt = BalTrit64::from_f32_deadzone(&probe, 0.015);
        let active_bits = bt.pos.count_ones() + bt.neg.count_ones();
        let active_speech = active_bits >= 4 && rms >= 0.012;

        let mouth_open = if active_speech {
            (hf_asinh_fast_f32(rms * 6.0) / asinh_norm).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let viseme = if !active_speech {
            VisemeClass::Silent
        } else if mouth_open < 0.14 {
            VisemeClass::Closed
        } else if zcr >= 0.16 {
            VisemeClass::Narrow
        } else if mouth_open < 0.52 {
            VisemeClass::Mid
        } else {
            VisemeClass::Wide
        };
        out.push(FrameViseme {
            frame_idx: f,
            active_speech,
            rms,
            mouth_open,
            zcr,
            viseme,
        });
    }
    out
}

/// Smooth `C^2` `asinh`-shaped sidechain ducker driven by `BalTrit64` speech VAD (`10 ms` hops).
pub fn hv_sp_apply_asinh_sidechain_duck(
    speech_mono: &[f32],
    bed_l: &mut [f32],
    bed_r: &mut [f32],
    sr: u32,
    duck_db: f32,
) {
    let n = speech_mono.len().min(bed_l.len()).min(bed_r.len());
    if n == 0 || sr == 0 {
        return;
    }
    let duck_lin = 10.0f32.powf(duck_db.min(0.0) / 20.0);
    let hop = (sr as usize / 100).max(1); // 10 ms hop
    let atk = 1.0 - (-1.0f32 / 3.5).exp(); // ~35 ms attack
    let rel = 1.0 - (-1.0f32 / 22.0).exp(); // ~220 ms release
    let asinh_denom = hf_asinh_fast_f32(2.5).max(1e-4);

    let mut env = 0.0f32;
    let mut probe = [0.0f32; 64];
    let mut pos = 0usize;
    while pos < n {
        let end = (pos + hop).min(n);
        let seg = &speech_mono[pos..end];
        let stride = (seg.len() / 64).max(1);
        let mut sq = 0.0f32;
        for (i, slot) in probe.iter_mut().enumerate() {
            let v = seg[(i * stride).min(seg.len() - 1)];
            *slot = v;
            sq += v * v;
        }
        let rms = (sq / 64.0).sqrt();
        let bt = BalTrit64::from_f32_deadzone(&probe, 0.015);
        let target = if (bt.pos.count_ones() + bt.neg.count_ones()) >= 4 && rms >= 0.012 {
            1.0
        } else {
            0.0
        };
        let coeff = if target > env { atk } else { rel };
        env += coeff * (target - env);
        let shaped = (hf_asinh_fast_f32(env * 2.5) / asinh_denom).clamp(0.0, 1.0);
        let gain = 1.0 - shaped * (1.0 - duck_lin);
        for i in pos..end {
            bed_l[i] *= gain;
            bed_r[i] *= gain;
        }
        pos = end;
    }
}

/// Runs the audio-first Stage 3 speech pipeline:
/// 1. Synthesizes every beat's `SpeechCue` via `piper.exe` (CPU, 0 MB VRAM).
/// 2. Locks each speaking beat's `duration_s` and Wan2.2 `4k+1` `wan_frames` to exact speech length.
/// 3. Exports `16,000 Hz` mono WAV clips for every `needs_lipsync` beat (Stage 4 input).
/// 4. Extracts per-frame `BalTrit64` viseme curves.
/// 5. Mixes frame-locked `48,000 Hz` stereo timeline with `asinh` sidechain ducking and masters
///    to genuine **24-bit / 96 kHz `.flac`** via `convert_audio_to_flac2496`.
pub fn hv_sp_build_master_speech_timeline(
    paths: &HyperVideoRuntimePaths,
    storyboard: &mut DirectorStoryboard,
    work_dir: &Path,
    out_flac_2496: &Path,
    cfg: &SpeechMasterConfig,
) -> Result<SpeechMasterReport, String> {
    let speech_dir = work_dir.join("speech");
    fs::create_dir_all(&speech_dir).map_err(|e| format!("mkdir speech dir failed: {}", e))?;
    let tl_sr = cfg.timeline_sr_hz.max(16_000);

    let mut tracks: Vec<BeatSpeechTrack> = Vec::new();
    let mut cached_resampled: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut lipsync_wavs = 0usize;

    // Step 1 + 2: Synthesize every speaking cue and lock beat duration & Wan2.2 4k+1 frames.
    for beat in &mut storyboard.beats {
        let Some(cue) = beat.speech_cue.clone() else {
            continue;
        };
        let raw_wav = speech_dir.join(format!("beat_{:04}.wav", beat.index));
        hv_rt_synthesize_piper_wav_ex(paths, &cue.voice_key, &cue.normalized_text, cue.length_scale, cue.noise_scale, &raw_wav)?;
        let (src_sr, mono_raw) = hv_sp_read_wav_mono_f32(&raw_wav)?;
        let speech_dur_s = (mono_raw.len() as f32) / (src_sr.max(1) as f32);
        let locked_dur = (speech_dur_s + cfg.beat_pad_s.max(0.05)).clamp(1.2, 5.05);
        beat.duration_s = locked_dur;
        beat.wan_frames = hv_dir_align_wan_frames(locked_dur, beat.fps);

        let lipsync_16k_wav = if cue.needs_lipsync {
            let ls_path = speech_dir.join(format!("beat_{:04}_16k.wav", beat.index));
            let mono_16k = hv_sp_resample_linear(&mono_raw, src_sr, 16_000);
            hv_sp_write_wav_i16_mono(&ls_path, 16_000, &mono_16k)?;
            lipsync_wavs += 1;
            Some(ls_path)
        } else {
            None
        };

        let visemes = hv_sp_extract_visemes(&mono_raw, src_sr, beat.wan_frames as usize, beat.fps);
        let active_cnt = visemes.iter().filter(|v| v.active_speech).count();
        let active_pct = (active_cnt as f32 * 100.0) / (visemes.len().max(1) as f32);

        let mono_tl = hv_sp_resample_linear(&mono_raw, src_sr, tl_sr);
        cached_resampled.push((beat.index, mono_tl));

        tracks.push(BeatSpeechTrack {
            beat_index: beat.index,
            speaker_id: cue.speaker_id,
            voice_key: cue.voice_key,
            spoken_text: cue.normalized_text,
            raw_wav_path: raw_wav,
            lipsync_16k_wav,
            start_s: beat.start_s,
            speech_dur_s,
            locked_beat_dur_s: locked_dur,
            active_speech_pct: active_pct,
            visemes,
        });
    }

    // Recompute cumulative frame-locked start times across the entire storyboard.
    let mut cursor_s = 0.0f32;
    for beat in &mut storyboard.beats {
        beat.start_s = cursor_s;
        if let Some(tr) = tracks.iter_mut().find(|t| t.beat_index == beat.index) {
            tr.start_s = cursor_s;
        }
        cursor_s += beat.duration_s;
    }
    storyboard.total_duration_s = cursor_s;

    // Step 3: Place every speech track onto the 48 kHz master timeline (with optional J-cut VO bridges).
    let total_samples = ((cursor_s as f64) * (tl_sr as f64)).ceil().max(tl_sr as f64) as usize;
    let mut speech_bus = vec![0.0f32; total_samples];
    let fade_len = (tl_sr as usize * 8) / 1000; // 8 ms anti-click cosine fade

    for (beat_idx, samples) in cached_resampled {
        let Some(beat) = storyboard.beats.iter().find(|b| b.index == beat_idx) else {
            continue;
        };
        let is_vo = beat.speech_cue.as_ref().map(|c| !c.needs_lipsync).unwrap_or(false);
        let jcut_lead = if cfg.enable_jcut_bridges && beat.hard_scene_cut && beat.index > 0 && is_vo {
            0.30f32
        } else {
            0.0f32
        };
        let start_s = (beat.start_s - jcut_lead).max(0.0);
        if jcut_lead > 0.0 {
            if let Some(tr) = tracks.iter_mut().find(|t| t.beat_index == beat_idx) {
                tr.start_s = start_s;
            }
        }
        let off = ((start_s as f64) * (tl_sr as f64)).round() as usize;
        let len = samples.len();
        for (i, &s) in samples.iter().enumerate() {
            let dst = off + i;
            if dst >= speech_bus.len() {
                break;
            }
            let mut env = 1.0f32;
            if fade_len > 0 && i < fade_len {
                env = 0.5 - 0.5 * (std::f32::consts::PI * (i as f32 / fade_len as f32)).cos();
            } else if fade_len > 0 && i + fade_len > len {
                let rem = len.saturating_sub(i);
                env = 0.5 - 0.5 * (std::f32::consts::PI * (rem as f32 / fade_len as f32)).cos();
            }
            speech_bus[dst] += s * env;
        }
    }

    // Optional background bed with smooth C^2 asinh sidechain ducking.
    let mut bed_l = vec![0.0f32; total_samples];
    let mut bed_r = vec![0.0f32; total_samples];
    if let Some(ref bed_path) = cfg.bg_bed_wav {
        if let Ok((b_sr, b_mono)) = hv_sp_read_wav_mono_f32(bed_path) {
            let b_tl = hv_sp_resample_linear(&b_mono, b_sr, tl_sr);
            if !b_tl.is_empty() {
                let g = cfg.bg_bed_gain.clamp(0.0, 1.0);
                for i in 0..total_samples {
                    let v = b_tl[i % b_tl.len()] * g;
                    bed_l[i] = v;
                    bed_r[i] = v;
                }
                hv_sp_apply_asinh_sidechain_duck(&speech_bus, &mut bed_l, &mut bed_r, tl_sr, cfg.duck_db);
            }
        }
    }
    for i in 0..total_samples {
        bed_l[i] = (bed_l[i] + speech_bus[i]).clamp(-1.0, 1.0);
        bed_r[i] = (bed_r[i] + speech_bus[i]).clamp(-1.0, 1.0);
    }

    let mix_wav_48k = work_dir.join("timeline_mix_48k.wav");
    hv_sp_write_wav_i16_stereo(&mix_wav_48k, tl_sr, &bed_l, &bed_r)?;

    // Step 4: Master the full timeline to genuine 24-bit / 96 kHz FLAC.
    let audio_report = convert_audio_to_flac2496(&mix_wav_48k, out_flac_2496, &cfg.audio_cfg, &mut |_, _| {})?;
    let timeline_json = work_dir.join("speech_timeline.json");
    hv_sp_export_timeline_json(&tracks, cursor_s, &timeline_json)?;

    let speaking_beats = tracks.len();
    let summary = format!(
        "speech={} | lipsync_16k={} | total={:.2}s | flac=24b/{}Hz | peak={:.2} dBFS",
        speaking_beats,
        lipsync_wavs,
        cursor_s,
        audio_report.dst_rate_hz,
        audio_report.peak_after_dbfs
    );
    Ok(SpeechMasterReport {
        tracks,
        master_flac_2496: out_flac_2496.to_path_buf(),
        mix_wav_48k,
        timeline_json,
        total_duration_s: cursor_s,
        speaking_beats,
        lipsync_wavs_written: lipsync_wavs,
        audio_report,
        summary,
    })
}

/// Exports per-beat timings and per-frame viseme envelopes as clean JSON.
pub fn hv_sp_export_timeline_json(
    tracks: &[BeatSpeechTrack],
    total_duration_s: f32,
    path: &Path,
) -> Result<(), String> {
    let mut j = String::with_capacity(tracks.len() * 512 + 128);
    j.push_str("{\n");
    j.push_str(&format!("  \"total_duration_s\": {:.3},\n", total_duration_s));
    j.push_str("  \"tracks\": [\n");
    for (ti, tr) in tracks.iter().enumerate() {
        j.push_str("    {\n");
        j.push_str(&format!(
            "      \"beat_index\": {}, \"speaker\": \"{}\", \"voice\": \"{}\", \"start_s\": {:.3}, \"speech_dur_s\": {:.3}, \"locked_beat_dur_s\": {:.3}, \"active_speech_pct\": {:.1},\n",
            tr.beat_index,
            tr.speaker_id.replace('"', ""),
            tr.voice_key.replace('"', ""),
            tr.start_s,
            tr.speech_dur_s,
            tr.locked_beat_dur_s,
            tr.active_speech_pct
        ));
        let ls_str = tr
            .lipsync_16k_wav
            .as_ref()
            .map(|p| format!("\"{}\"", p.to_string_lossy().replace('\\', "\\\\")))
            .unwrap_or_else(|| "null".to_string());
        j.push_str(&format!("      \"lipsync_16k_wav\": {},\n", ls_str));
        let vis_tags: Vec<String> = tr
            .visemes
            .iter()
            .map(|v| format!("\"{}\"", v.viseme.hv_sp_viseme_tag()))
            .collect();
        j.push_str(&format!("      \"visemes\": [{}]\n", vis_tags.join(",")));
        j.push_str(if ti + 1 < tracks.len() { "    },\n" } else { "    }\n" });
    }
    j.push_str("  ]\n}\n");
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(path, j).map_err(|e| format!("export speech timeline json failed: {}", e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper_conv_media::verify_converted_output;
    use crate::hyper_vid_director::{hv_dir_plan_storyboard, DirectorConfig, FixedVideoRagVault};
    use crate::hyper_vid_runtime::hv_rt_discover_runtime;

    #[test]
    fn hv_sp_wav_roundtrip_and_viseme_vad_envelope() {
        let sr = 16_000u32;
        let mut sig = vec![0.0f32; sr as usize]; // 1.0s
        for i in (sr as usize / 4)..(sr as usize * 3 / 4) {
            sig[i] = 0.45 * (2.0 * std::f32::consts::PI * 240.0 * (i as f32 / sr as f32)).sin();
        }
        let tmp = std::env::temp_dir().join("hv_sp_roundtrip_test.wav");
        hv_sp_write_wav_i16_mono(&tmp, sr, &sig).expect("write mono wav");
        let (r_sr, r_sig) = hv_sp_read_wav_mono_f32(&tmp).expect("read mono wav");
        let _ = fs::remove_file(&tmp);

        assert_eq!(r_sr, sr);
        assert_eq!(r_sig.len(), sig.len());
        let vis = hv_sp_extract_visemes(&r_sig, r_sr, 16, 16);
        assert_eq!(vis.len(), 16);
        assert!(!vis[0].active_speech);
        assert!(vis[8].active_speech);
        assert!(vis[8].mouth_open > 0.25);
        assert!(!vis[15].active_speech);
    }

    #[test]
    fn hv_sp_asinh_sidechain_ducking_attenuates_bed_during_speech() {
        let sr = 16_000u32;
        let n = sr as usize; // 1.0s
        let mut speech = vec![0.0f32; n];
        for i in (n / 2)..n {
            speech[i] = 0.6 * (2.0 * std::f32::consts::PI * 300.0 * (i as f32 / sr as f32)).sin();
        }
        let mut bed_l = vec![0.5f32; n];
        let mut bed_r = vec![0.5f32; n];
        hv_sp_apply_asinh_sidechain_duck(&speech, &mut bed_l, &mut bed_r, sr, -6.5);

        let before = bed_l[n / 4];
        let after = bed_l[n * 7 / 8];
        assert!((before - 0.5).abs() < 0.01, "expected untouched bed before speech, got {}", before);
        assert!(after < 0.30, "expected ducked bed during speech, got {}", after);
    }

    #[test]
    fn hv_sp_live_piper_speech_locks_storyboard_and_masters_2496_flac() {
        let paths = hv_rt_discover_runtime().expect("Stage 1 runtime installed");
        let script = "[STYLE: cinematic sci-fi noir, rainy neon reflections]\
                      [CHAR_A: detective in dark trenchcoat]\
                      [NARRATOR: \"Stage three audio first timeline is active.\"]\
                      [CHAR_A SPEAKS: \"Every single spoken word stays locked to the video frame.\"]";
        let mut vault = FixedVideoRagVault::default();
        let dcfg = DirectorConfig::default();
        let mut sb = hv_dir_plan_storyboard(script, &dcfg, &mut vault).expect("storyboard");

        let work = std::env::temp_dir().join("hv_sp_live_stage3_test");
        let _ = fs::remove_dir_all(&work);
        let out_flac = work.join("master_speech_2496.flac");
        let scfg = SpeechMasterConfig::default();
        let rep = hv_sp_build_master_speech_timeline(&paths, &mut sb, &work, &out_flac, &scfg)
            .expect("stage 3 speech master");

        assert_eq!(rep.speaking_beats, 2);
        assert_eq!(rep.lipsync_wavs_written, 1);
        assert!(rep.total_duration_s > 4.0);
        assert!(rep.tracks.iter().all(|t| t.active_speech_pct > 25.0));
        assert!(sb.beats.iter().all(|b| (b.wan_frames - 1) % 4 == 0 && b.wan_frames >= 17 && b.wan_frames <= 81));

        let ver = verify_converted_output(&out_flac).expect("ffprobe verify flac");
        assert!(ver.all_passed, "24/96 FLAC verify failed: {}", ver.summary);
        let _ = fs::remove_dir_all(&work);
    }

    #[test]
    fn hv_sp_jcut_offsets_narrator_on_scene_cut_keeps_lipsync_locked() {
        let paths = hv_rt_discover_runtime().expect("runtime");
        let script = "[STYLE: cinematic noir]\
                      [CHAR_A: detective]\
                      [CUT] Opening establishing street shot. [NARRATOR: \"Intro narration line.\"]\
                      [CUT] Next scene street. [NARRATOR: \"Scene two J-cut line.\"]\
                      [CUT] Detective close-up. [CHAR_A SPEAKS: \"Locked lip sync line.\"]";
        let mut vault = FixedVideoRagVault::default();
        let dcfg = DirectorConfig::default();
        let mut sb = hv_dir_plan_storyboard(script, &dcfg, &mut vault).expect("sb");
        let work = std::env::temp_dir().join("hv_sp_jcut_test");
        let _ = fs::remove_dir_all(&work);
        let out_flac = work.join("jcut.flac");
        let rep = hv_sp_build_master_speech_timeline(&paths, &mut sb, &work, &out_flac, &SpeechMasterConfig::default())
            .expect("jcut master");
        assert_eq!(rep.tracks.len(), 3);
        let b1 = &sb.beats[1];
        let t1 = rep.tracks.iter().find(|t| t.beat_index == b1.index).expect("t1");
        assert!((t1.start_s - (b1.start_s - 0.30).max(0.0)).abs() < 0.01, "expected 0.30s J-cut lead");
        let b2 = &sb.beats[2];
        let t2 = rep.tracks.iter().find(|t| t.beat_index == b2.index).expect("t2");
        assert!((t2.start_s - b2.start_s).abs() < 0.001, "lip-sync beat must stay frame-locked");
        let _ = fs::remove_dir_all(&work);
    }
}
