//! HyperSing Studio Engine — Autotuned Singing Voice Synthesizer & Formant-Preserving
//! TD-PSOLA Audio Autotuner for `.mid`, sound files (`.wav`/`.mp3`/`.m4a`/`.ogg`), and `.txt` lyrics.
//!
//! Pure Rust `std`, zero external crates, zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::hf_voice_audio::{lf_glottal_deriv, lf_solve_alpha};
use crate::hyperfocal::{clamp_f64, smoothstep_f64, tspline_hyperfocal_weights};
use crate::hyperwin_speech::{
    baltrit64_vad_frame, encode_wav_pcm16_mono, master_speech_pcm_hifi_2x,
    normalize_text_for_speech, parse_wav_pcm16_to_f32,
};

static SING_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub const DEMO_HYPERSING_LYRICS: &str =
    "Hy-per-sing in C ma-jor, lock-ing ev-ry note in time, glide a-cross the T spline curve, clear and bright in for-ty eight K.";

const NOTE_NAMES: [&str; 12] = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SingVoiceMode {
    KlattSinger,
    WinVoiceVocoder,
    AudioAutotune,
}

impl SingVoiceMode {
    pub fn sing_mode_label(self) -> &'static str {
        match self {
            SingVoiceMode::KlattSinger => "Klatt-LF Sing",
            SingVoiceMode::WinVoiceVocoder => "WinVoice Voc",
            SingVoiceMode::AudioAutotune => "Audio Autotune",
        }
    }

    pub fn sing_mode_cycle(self) -> Self {
        match self {
            SingVoiceMode::KlattSinger => SingVoiceMode::WinVoiceVocoder,
            SingVoiceMode::WinVoiceVocoder => SingVoiceMode::AudioAutotune,
            SingVoiceMode::AudioAutotune => SingVoiceMode::KlattSinger,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SingScale {
    Auto,
    Major,
    Minor,
    Pentatonic,
    Chromatic,
}

impl SingScale {
    pub fn sing_scale_label(self) -> &'static str {
        match self {
            SingScale::Auto => "Auto Key",
            SingScale::Major => "Major",
            SingScale::Minor => "Minor",
            SingScale::Pentatonic => "Pentatonic",
            SingScale::Chromatic => "Chromatic",
        }
    }

    pub fn sing_scale_cycle(self) -> Self {
        match self {
            SingScale::Auto => SingScale::Major,
            SingScale::Major => SingScale::Minor,
            SingScale::Minor => SingScale::Pentatonic,
            SingScale::Pentatonic => SingScale::Chromatic,
            SingScale::Chromatic => SingScale::Auto,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SingHarmonyMode {
    Solo,
    TrioChord,
    MidiChoir,
}

impl SingHarmonyMode {
    pub fn sing_harmony_label(self) -> &'static str {
        match self {
            SingHarmonyMode::Solo => "Solo Lead",
            SingHarmonyMode::TrioChord => "3-Pt Trio",
            SingHarmonyMode::MidiChoir => "MIDI Choir",
        }
    }

    pub fn sing_harmony_cycle(self) -> Self {
        match self {
            SingHarmonyMode::Solo => SingHarmonyMode::TrioChord,
            SingHarmonyMode::TrioChord => SingHarmonyMode::MidiChoir,
            SingHarmonyMode::MidiChoir => SingHarmonyMode::Solo,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SingConfig {
    pub voice_mode: SingVoiceMode,
    pub scale: SingScale,
    pub root_pc: u8,
    pub retune_ms: f32,
    pub vibrato_depth: f32,
    pub formant_shift: f32,
    pub harmony: SingHarmonyMode,
    pub backing_mix: f32,
    pub reverb_mix: f32,
    pub hifi_master_48k: bool,
    pub lead_track_override: Option<usize>,
}

impl Default for SingConfig {
    fn default() -> Self {
        Self {
            voice_mode: SingVoiceMode::KlattSinger,
            scale: SingScale::Major,
            root_pc: 0,
            retune_ms: 12.0,
            vibrato_depth: 0.25,
            formant_shift: 1.0,
            harmony: SingHarmonyMode::TrioChord,
            backing_mix: 0.38,
            reverb_mix: 0.22,
            hifi_master_48k: true,
            lead_track_override: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MidiNote {
    pub track_idx: usize,
    pub channel: u8,
    pub note: u8,
    pub velocity: u8,
    pub start_sec: f64,
    pub dur_sec: f64,
}

#[derive(Clone, Debug, Default)]
pub struct MidiSong {
    pub title: String,
    pub ppq: u16,
    pub bpm: f64,
    pub duration_sec: f64,
    pub track_count: usize,
    pub best_lead_track: usize,
    pub notes: Vec<MidiNote>,
}

#[derive(Clone, Debug)]
pub struct SungSyllable {
    pub text: String,
    pub start_sec: f64,
    pub dur_sec: f64,
    pub midi_note: u8,
}

#[derive(Clone, Debug, Default)]
pub struct SingRenderResult {
    pub wav_bytes: Vec<u8>,
    pub sample_rate: u32,
    pub duration_sec: f64,
    pub syllables: Vec<SungSyllable>,
    pub raw_pitch_curve: Vec<f32>,
    pub tuned_pitch_curve: Vec<f32>,
    pub detected_key: String,
    pub avx2_mastered: bool,
    pub render_ms: f64,
    pub summary: String,
}

pub fn sing_midi_to_hz(note: f64) -> f64 {
    440.0 * 2.0_f64.powf((note - 69.0) / 12.0)
}

pub fn sing_hz_to_midi(hz: f64) -> f64 {
    if hz <= 1.0 {
        return 60.0;
    }
    69.0 + 12.0 * (hz / 440.0).log2()
}

pub fn sing_root_name(pc: u8) -> &'static str {
    NOTE_NAMES[(pc % 12) as usize]
}

fn scale_intervals(scale: SingScale) -> &'static [i32] {
    match scale {
        SingScale::Major | SingScale::Auto => &[0, 2, 4, 5, 7, 9, 11],
        SingScale::Minor => &[0, 2, 3, 5, 7, 8, 10],
        SingScale::Pentatonic => &[0, 2, 4, 7, 9],
        SingScale::Chromatic => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    }
}

/// Snaps a continuous MIDI note number to the nearest pitch degree in `root_pc` + `scale`.
pub fn sing_snap_midi_to_scale(note: f64, root_pc: u8, scale: SingScale) -> f64 {
    if scale == SingScale::Chromatic {
        return note.round();
    }
    let ivals = scale_intervals(scale);
    let oct = (note / 12.0).floor() as i32;
    let mut best = note.round();
    let mut best_d = 1e9_f64;
    for o in (oct - 1)..=(oct + 1) {
        for &iv in ivals {
            let cand = (o * 12 + (root_pc as i32) + iv) as f64;
            let d = (cand - note).abs();
            if d < best_d {
                best_d = d;
                best = cand;
            }
        }
    }
    best.clamp(24.0, 108.0)
}

/// Detects the most likely `(root_pc, SingScale::Major | Minor)` from pitch contours (Hz).
pub fn sing_detect_key_from_contour(pitches_hz: &[f32]) -> (u8, SingScale) {
    let mut chroma = [0.0f64; 12];
    let mut hits = 0usize;
    for &hz in pitches_hz {
        if (65.0..=1100.0).contains(&hz) {
            let m = sing_hz_to_midi(hz as f64).round() as i32;
            let pc = m.rem_euclid(12) as usize;
            chroma[pc] += 1.0;
            hits += 1;
        }
    }
    if hits < 4 {
        return (0, SingScale::Major);
    }
    let mut best_root = 0u8;
    let mut best_scale = SingScale::Major;
    let mut best_score = -1.0f64;
    for root in 0..12u8 {
        for sc in [SingScale::Major, SingScale::Minor] {
            let mut s = 0.0f64;
            for &iv in scale_intervals(sc) {
                let idx = ((root as i32 + iv) % 12) as usize;
                s += chroma[idx];
            }
            if s > best_score {
                best_score = s;
                best_root = root;
                best_scale = sc;
            }
        }
    }
    (best_root, best_scale)
}

fn read_be_u16(b: &[u8], off: usize) -> Option<u16> {
    b.get(off..off + 2).map(|s| u16::from_be_bytes([s[0], s[1]]))
}

fn read_be_u32(b: &[u8], off: usize) -> Option<u32> {
    b.get(off..off + 4)
        .map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_vlq(b: &[u8], pos: &mut usize) -> Option<u32> {
    let mut val = 0u32;
    for _ in 0..4 {
        let byte = *b.get(*pos)?;
        *pos += 1;
        val = (val << 7) | u32::from(byte & 0x7F);
        if (byte & 0x80) == 0 {
            return Some(val);
        }
    }
    Some(val)
}

#[derive(Clone, Copy)]
struct RawMidiEv {
    tick: u64,
    track: usize,
    kind: u8, // 0=tempo, 1=note_on, 2=note_off
    ch: u8,
    d1: u8,
    d2: u8,
    tempo_us: u32,
}

/// Pure-Rust Standard MIDI File (`MThd`/`MTrk` Type 0 & Type 1) parser.
pub fn sing_parse_smf_midi(bytes: &[u8], title_hint: &str) -> Result<MidiSong, String> {
    if bytes.len() < 14 || &bytes[0..4] != b"MThd" {
        return Err("invalid_midi_header".to_string());
    }
    let hdr_len = read_be_u32(bytes, 4).unwrap_or(6) as usize;
    let n_tracks = read_be_u16(bytes, 10).unwrap_or(1) as usize;
    let div = read_be_u16(bytes, 12).unwrap_or(480);
    let ppq = if (div & 0x8000) == 0 { div.max(24) } else { 480 };

    let mut pos = 8 + hdr_len;
    let mut raw_evs: Vec<RawMidiEv> = Vec::new();
    let mut track_idx = 0usize;
    while pos + 8 <= bytes.len() && track_idx < n_tracks.max(1) {
        let tag = &bytes[pos..pos + 4];
        let trk_len = read_be_u32(bytes, pos + 4).unwrap_or(0) as usize;
        pos += 8;
        let end = pos.saturating_add(trk_len).min(bytes.len());
        if tag != b"MTrk" {
            pos = end;
            continue;
        }
        let mut p = pos;
        let mut tick = 0u64;
        let mut running = 0u8;
        while p < end {
            let Some(dt) = read_vlq(bytes, &mut p) else { break };
            tick = tick.saturating_add(dt as u64);
            let Some(&peek) = bytes.get(p) else { break };
            let status = if (peek & 0x80) != 0 {
                p += 1;
                if peek < 0xF0 {
                    running = peek;
                }
                peek
            } else {
                running
            };
            if status == 0xFF {
                let meta = *bytes.get(p).unwrap_or(&0);
                p += 1;
                let mlen = read_vlq(bytes, &mut p).unwrap_or(0) as usize;
                if meta == 0x51 && mlen == 3 && p + 3 <= end {
                    let us = (u32::from(bytes[p]) << 16)
                        | (u32::from(bytes[p + 1]) << 8)
                        | u32::from(bytes[p + 2]);
                    raw_evs.push(RawMidiEv {
                        tick,
                        track: track_idx,
                        kind: 0,
                        ch: 0,
                        d1: 0,
                        d2: 0,
                        tempo_us: us.clamp(120_000, 2_000_000),
                    });
                }
                p = p.saturating_add(mlen).min(end);
            } else if status == 0xF0 || status == 0xF7 {
                let slen = read_vlq(bytes, &mut p).unwrap_or(0) as usize;
                p = p.saturating_add(slen).min(end);
            } else {
                let cmd = status & 0xF0;
                let ch = status & 0x0F;
                let d1 = *bytes.get(p).unwrap_or(&0);
                p = p.saturating_add(1).min(end);
                let d2 = if cmd == 0xC0 || cmd == 0xD0 {
                    0
                } else {
                    let v = *bytes.get(p).unwrap_or(&0);
                    p = p.saturating_add(1).min(end);
                    v
                };
                if cmd == 0x90 && d2 > 0 {
                    raw_evs.push(RawMidiEv { tick, track: track_idx, kind: 1, ch, d1, d2, tempo_us: 0 });
                } else if cmd == 0x80 || (cmd == 0x90 && d2 == 0) {
                    raw_evs.push(RawMidiEv { tick, track: track_idx, kind: 2, ch, d1, d2: 0, tempo_us: 0 });
                }
            }
        }
        pos = end;
        track_idx += 1;
    }
    raw_evs.sort_by_key(|e| (e.tick, e.kind));

    let mut cur_tempo_us = 500_000.0_f64;
    let mut last_tick = 0u64;
    let mut cur_sec = 0.0_f64;
    let mut active: Vec<(usize, u8, u8, u8, f64)> = Vec::new();
    let mut notes: Vec<MidiNote> = Vec::new();
    let mut initial_bpm = 120.0_f64;
    let mut got_tempo = false;

    for ev in &raw_evs {
        if ev.tick > last_tick {
            cur_sec += ((ev.tick - last_tick) as f64) * (cur_tempo_us / 1_000_000.0) / (ppq as f64);
            last_tick = ev.tick;
        }
        if ev.kind == 0 {
            cur_tempo_us = ev.tempo_us as f64;
            if !got_tempo {
                initial_bpm = 60_000_000.0 / cur_tempo_us.max(1.0);
                got_tempo = true;
            }
        } else if ev.kind == 1 {
            active.push((ev.track, ev.ch, ev.d1, ev.d2, cur_sec));
        } else if ev.kind == 2 {
            if let Some(pos_a) = active
                .iter()
                .position(|a| a.0 == ev.track && a.1 == ev.ch && a.2 == ev.d1)
            {
                let (tr, ch, nt, vel, st) = active.remove(pos_a);
                let dur = (cur_sec - st).clamp(0.05, 8.0);
                notes.push(MidiNote {
                    track_idx: tr,
                    channel: ch,
                    note: nt,
                    velocity: vel,
                    start_sec: st,
                    dur_sec: dur,
                });
            }
        }
    }
    for (tr, ch, nt, vel, st) in active {
        notes.push(MidiNote {
            track_idx: tr,
            channel: ch,
            note: nt,
            velocity: vel,
            start_sec: st,
            dur_sec: 0.40,
        });
    }
    notes.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec).then(a.note.cmp(&b.note)));
    if notes.is_empty() {
        return Err("midi_has_no_notes".to_string());
    }

    let mut best_track = 0usize;
    let mut best_score = -1.0_f64;
    for t in 0..track_idx.max(1) {
        let t_notes: Vec<&MidiNote> = notes
            .iter()
            .filter(|n| n.track_idx == t && n.channel != 9 && n.note >= 48)
            .collect();
        if t_notes.is_empty() {
            continue;
        }
        let mean_pitch: f64 =
            t_notes.iter().map(|n| n.note as f64).sum::<f64>() / (t_notes.len() as f64);
        let sc = (t_notes.len() as f64).min(64.0) + mean_pitch * 0.45;
        if sc > best_score {
            best_score = sc;
            best_track = t;
        }
    }
    let dur_total = notes
        .iter()
        .map(|n| n.start_sec + n.dur_sec)
        .fold(0.0_f64, f64::max)
        .max(0.5);

    Ok(MidiSong {
        title: title_hint.to_string(),
        ppq,
        bpm: initial_bpm,
        duration_sec: dur_total,
        track_count: track_idx.max(1),
        best_lead_track: best_track,
        notes,
    })
}

fn push_vlq(out: &mut Vec<u8>, mut v: u32) {
    let mut buf = [0u8; 4];
    let mut idx = 3usize;
    buf[3] = (v & 0x7F) as u8;
    while v >= 0x80 && idx > 0 {
        v >>= 7;
        idx -= 1;
        buf[idx] = ((v & 0x7F) as u8) | 0x80;
    }
    out.extend_from_slice(&buf[idx..4]);
}

/// Generates a 2-track C-Major Standard MIDI File (lead melody + warm chord backing) matching `DEMO_HYPERSING_LYRICS`.
pub fn sing_build_demo_midi() -> Vec<u8> {
    let ppq: u16 = 480;
    let mut trk0 = Vec::new();
    // 116 BPM -> 517241 us/quarter = 0x07E479
    trk0.extend_from_slice(&[0x00, 0xFF, 0x51, 0x03, 0x07, 0xE4, 0x79]);
    let lead_melody: &[(u8, u32)] = &[
        (60, 240), (62, 240), (64, 480), (67, 240), (65, 240), (64, 480),
        (62, 240), (64, 240), (65, 480), (64, 240), (62, 240), (60, 720),
        (64, 240), (67, 240), (69, 480), (67, 240), (65, 240), (64, 480),
        (62, 240), (65, 240), (64, 240), (62, 240), (60, 960),
    ];
    for &(nt, dur) in lead_melody {
        trk0.push(0x00);
        trk0.extend_from_slice(&[0x90, nt, 108]);
        push_vlq(&mut trk0, dur);
        trk0.extend_from_slice(&[0x80, nt, 0]);
    }
    trk0.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);

    let mut trk1 = Vec::new();
    let chords: &[([u8; 3], u32)] = &[
        ([48, 52, 55], 1920),
        ([47, 50, 55], 1920),
        ([45, 48, 52], 1920),
        ([43, 47, 50], 960),
        ([48, 52, 55], 960),
    ];
    for &(ch, dur) in chords {
        for &n in &ch {
            trk1.push(0x00);
            trk1.extend_from_slice(&[0x91, n, 72]);
        }
        push_vlq(&mut trk1, dur);
        trk1.extend_from_slice(&[0x81, ch[0], 0]);
        for &n in &ch[1..] {
            trk1.push(0x00);
            trk1.extend_from_slice(&[0x81, n, 0]);
        }
    }
    trk1.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);

    let mut smf = Vec::with_capacity(64 + trk0.len() + trk1.len());
    smf.extend_from_slice(b"MThd");
    smf.extend_from_slice(&6u32.to_be_bytes());
    smf.extend_from_slice(&1u16.to_be_bytes());
    smf.extend_from_slice(&2u16.to_be_bytes());
    smf.extend_from_slice(&ppq.to_be_bytes());
    for t in [trk0, trk1] {
        smf.extend_from_slice(b"MTrk");
        smf.extend_from_slice(&(t.len() as u32).to_be_bytes());
        smf.extend_from_slice(&t);
    }
    smf
}

fn is_vowel_byte(b: u8) -> bool {
    matches!(b.to_ascii_lowercase(), b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

/// Splits lyrics (supporting explicit `-` hyphens or automatic English vowel nuclei) into singable syllables.
pub fn sing_split_syllables(lyrics: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw_w in lyrics.split_whitespace() {
        for part in raw_w.split('-') {
            let clean: String = part
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .collect();
            if clean.is_empty() {
                continue;
            }
            if raw_w.contains('-') || clean.len() <= 4 {
                out.push(clean);
                continue;
            }
            let bs = clean.as_bytes();
            let mut v_runs = 0usize;
            let mut prev_v = false;
            let mut cur = String::new();
            for (idx, &b) in bs.iter().enumerate() {
                let v = is_vowel_byte(b);
                if v && !prev_v {
                    v_runs += 1;
                    if v_runs > 1 && cur.len() >= 2 && idx + 1 < bs.len() {
                        out.push(cur);
                        cur = String::new();
                    }
                }
                cur.push(b as char);
                prev_v = v;
            }
            if !cur.is_empty() {
                out.push(cur);
            }
        }
    }
    if out.is_empty() {
        out.push("la".to_string());
    }
    out
}

/// Selects monophonic lead melody notes (one per onset) and aligns lyrics syllables 1-to-1.
pub fn sing_align_lyrics_to_notes(lyrics: &str, song: &MidiSong, track_sel: usize) -> (Vec<MidiNote>, Vec<SungSyllable>) {
    let mut track_notes: Vec<MidiNote> = song
        .notes
        .iter()
        .filter(|n| n.track_idx == track_sel && n.channel != 9)
        .cloned()
        .collect();
    if track_notes.is_empty() {
        track_notes = song.notes.iter().filter(|n| n.channel != 9).cloned().collect();
    }
    track_notes.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec).then(b.note.cmp(&a.note)));

    let mut mono: Vec<MidiNote> = Vec::new();
    for n in track_notes {
        if let Some(last) = mono.last_mut() {
            if (n.start_sec - last.start_sec).abs() < 0.04 {
                if n.note > last.note {
                    *last = n;
                }
                continue;
            }
        }
        mono.push(n);
    }
    let syls = sing_split_syllables(lyrics);
    let mut aligned = Vec::with_capacity(mono.len());
    for (i, n) in mono.iter().enumerate() {
        let text = syls[i % syls.len()].clone();
        aligned.push(SungSyllable {
            text,
            start_sec: n.start_sec,
            dur_sec: n.dur_sec,
            midi_note: n.note,
        });
    }
    (mono, aligned)
}

/// Decodes `.wav` directly (or `.mp3`/`.m4a`/`.ogg`/`.flac` via hidden `ffmpeg` if installed) to normalized mono `f32`.
pub fn sing_decode_sound_file(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "wav" {
        let bytes = fs::read(path).map_err(|e| format!("wav_read_err:{}", e))?;
        return parse_wav_pcm16_to_f32(&bytes).ok_or_else(|| "unsupported_wav_format_need_pcm16".to_string());
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let seq = SING_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_wav = std::env::temp_dir().join(format!("hypersing_dec_{}_{}.wav", std::process::id(), seq));
        let run = Command::new("ffmpeg")
            .creation_flags(CREATE_NO_WINDOW)
            .args([
                "-y",
                "-i",
                &path.to_string_lossy(),
                "-ac",
                "1",
                "-ar",
                "24000",
                "-sample_fmt",
                "s16",
                &tmp_wav.to_string_lossy(),
            ])
            .output();
        let bytes = fs::read(&tmp_wav).unwrap_or_default();
        let _ = fs::remove_file(&tmp_wav);
        if let Ok(o) = run {
            if o.status.success() && bytes.len() >= 44 {
                if let Some(parsed) = parse_wav_pcm16_to_f32(&bytes) {
                    return Ok(parsed);
                }
            }
        }
        Err(format!("decode_err_need_pcm16_wav_or_ffmpeg_for_.{}", ext))
    }
    #[cfg(not(windows))]
    {
        Err(format!("unsupported_audio_ext_.{}", ext))
    }
}

/// Runs `BalTrit64` silence-gated YIN pitch tracker (`10 ms` hop) and onset detector on mono audio.
pub fn sing_track_pitch_yin(pcm: &[f32], sr: u32) -> (Vec<f32>, Vec<f64>) {
    let hop = ((sr / 100) as usize).max(160);
    let win = (hop * 4).min(pcm.len()).max(512);
    let half = win / 2;
    let tau_min = ((sr / 900) as usize).max(16);
    let tau_max = ((sr / 70) as usize).min(half.saturating_sub(2));
    let mut pitches = Vec::new();
    let mut onsets = Vec::new();
    let mut prev_rms = 0.0_f32;
    let mut last_onset_t = -1.0_f64;

    let mut d = vec![0.0_f32; tau_max + 1];
    let mut cmnd = vec![1.0_f32; tau_max + 1];
    let mut pos = 0usize;
    let mut frame_i = 0usize;
    while pos + win <= pcm.len() {
        let frame = &pcm[pos..pos + win];
        let (active, rms, _) = baltrit64_vad_frame(frame, 0.012);
        let t_now = (frame_i as f64) * (hop as f64) / (sr as f64);
        if active && rms > prev_rms * 1.45 + 0.025 && (t_now - last_onset_t) >= 0.14 {
            onsets.push(t_now);
            last_onset_t = t_now;
        }
        prev_rms = prev_rms * 0.7 + rms * 0.3;

        if !active || tau_max <= tau_min + 2 {
            pitches.push(0.0);
            pos += hop;
            frame_i += 1;
            continue;
        }

        d.fill(0.0);
        for tau in 1..=tau_max {
            let mut sum = 0.0_f32;
            for j in 0..half {
                let diff = frame[j] - frame[j + tau];
                sum += diff * diff;
            }
            d[tau] = sum;
        }
        cmnd.fill(1.0);
        let mut run_sum = 0.0_f32;
        for tau in 1..=tau_max {
            run_sum += d[tau];
            if run_sum > 1e-12 {
                cmnd[tau] = d[tau] * (tau as f32) / run_sum;
            }
        }
        let mut best_tau = 0usize;
        let mut tau = tau_min;
        while tau <= tau_max {
            if cmnd[tau] < 0.24 {
                while tau < tau_max && cmnd[tau + 1] < cmnd[tau] {
                    tau += 1;
                }
                best_tau = tau;
                break;
            }
            tau += 1;
        }
        if best_tau == 0 {
            let mut min_v = 1e9_f32;
            for (t_i, &v) in cmnd.iter().enumerate().take(tau_max + 1).skip(tau_min) {
                if v < min_v {
                    min_v = v;
                    best_tau = t_i;
                }
            }
            if min_v > 0.42 {
                best_tau = 0;
            }
        }
        let hz = if best_tau > 1 && best_tau < tau_max {
            let s0 = cmnd[best_tau - 1];
            let s1 = cmnd[best_tau];
            let s2 = cmnd[best_tau + 1];
            let denom = 2.0 * (2.0 * s1 - s2 - s0);
            let better = if denom.abs() > 1e-6 {
                (best_tau as f32) + ((s2 - s0) / denom).clamp(-0.5, 0.5)
            } else {
                best_tau as f32
            };
            (sr as f32) / better.max(16.0)
        } else if best_tau > 0 {
            (sr as f32) / (best_tau as f32)
        } else {
            0.0
        };
        pitches.push(hz);
        pos += hop;
        frame_i += 1;
    }
    (pitches, onsets)
}

/// Converts a tracked pitch & onset contour into scale-snapped `MidiNote`s so `.txt` lyrics can follow any audio track.
pub fn sing_extract_notes_from_contour(
    pitches: &[f32],
    onsets: &[f64],
    hop_sec: f64,
    total_dur: f64,
    root_pc: u8,
    scale: SingScale,
) -> Vec<MidiNote> {
    let mut bounds = onsets.to_vec();
    if bounds.is_empty() {
        let mut t = 0.0;
        while t + 0.35 < total_dur {
            bounds.push(t);
            t += 0.45;
        }
    }
    let mut out = Vec::new();
    for i in 0..bounds.len() {
        let st = bounds[i];
        let en = bounds.get(i + 1).copied().unwrap_or(total_dur).min(st + 1.8);
        let dur = (en - st).max(0.18);
        let f_s = (st / hop_sec).floor() as usize;
        let f_e = (en / hop_sec).ceil().min(pitches.len() as f64) as usize;
        let mut valid: Vec<f32> = pitches[f_s.min(pitches.len())..f_e.min(pitches.len())]
            .iter()
            .copied()
            .filter(|&hz| (70.0..=900.0).contains(&hz))
            .collect();
        let midi = if !valid.is_empty() {
            valid.sort_by(|a, b| a.total_cmp(b));
            let med_hz = valid[valid.len() / 2] as f64;
            sing_snap_midi_to_scale(sing_hz_to_midi(med_hz), root_pc, scale) as u8
        } else {
            (60 + ((root_pc as i32) % 12)) as u8
        };
        out.push(MidiNote {
            track_idx: 0,
            channel: 0,
            note: midi.clamp(40, 88),
            velocity: 100,
            start_sec: st,
            dur_sec: dur,
        });
    }
    out
}

fn vowel_formants_for_syllable(syl: &str) -> (f64, f64, f64, f64, f64, f64) {
    let lo = syl.to_ascii_lowercase();
    let b = lo.as_bytes();
    let first = b.first().copied().unwrap_or(b'a');
    let last = b.last().copied().unwrap_or(b'a');
    let (v_f1, v_f2, v_f3) = if lo.contains("oo") || lo.contains('u') {
        (360.0, 820.0, 2280.0)
    } else if lo.contains("ee") || lo.contains('i') || lo.contains('y') {
        (320.0, 2180.0, 2860.0)
    } else if lo.contains('o') {
        (490.0, 920.0, 2360.0)
    } else if lo.contains('e') {
        (520.0, 1840.0, 2580.0)
    } else {
        (720.0, 1240.0, 2500.0)
    };
    let onset_fric = match first {
        b's' | b'z' | b'f' | b'h' | b't' | b'k' | b'p' => 0.36,
        _ => 0.06,
    };
    let coda_nasal = match last {
        b'm' | b'n' | b'g' => 0.35,
        _ => 0.0,
    };
    (v_f1, v_f2, v_f3, onset_fric, coda_nasal, if b.len() > 2 { 0.08 } else { 0.04 })
}

#[allow(clippy::too_many_arguments)]
fn sing_klatt_voice_track(
    syllables: &[SungSyllable],
    total_sec: f64,
    sr: u32,
    cfg: &SingConfig,
    pitch_offset_semis: f64,
    formant_mul: f64,
    out_buf: &mut [f32],
    pitch_trace_10ms: Option<&mut Vec<f32>>,
) {
    let n_samp = out_buf.len();
    let sr_f = sr as f64;
    let alpha = lf_solve_alpha(0.54, 0.028);
    let tau = 2.0 * std::f64::consts::PI;

    let mut phase = 0.0_f64;
    let mut vib_ph = 0.0_f64;
    let mut rng: u32 = 0x51A9_23E7 ^ ((pitch_offset_semis.abs() as u32) << 16);
    let mut hp_prev = 0.0_f64;
    let (mut y1_1, mut y2_1) = (0.0_f64, 0.0_f64);
    let (mut y1_2, mut y2_2) = (0.0_f64, 0.0_f64);
    let (mut y1_3, mut y2_3) = (0.0_f64, 0.0_f64);

    let mut cur_midi = syllables.first().map(|s| s.midi_note as f64).unwrap_or(60.0);
    let mut trace = pitch_trace_10ms;
    let hop_trace = (sr / 100) as usize;
    let mut cur_idx = 0usize;
    let f_mul = (cfg.formant_shift as f64 * formant_mul).clamp(0.70, 1.42);
    let r1_c = (-std::f64::consts::PI * 68.0 / sr_f).exp();
    let r2_c = (-std::f64::consts::PI * 88.0 / sr_f).exp();
    let r3_c = (-std::f64::consts::PI * 125.0 / sr_f).exp();
    let (c1, c2, c3) = (-(r1_c * r1_c), -(r2_c * r2_c), -(r3_c * r3_c));
    let mut cached_syl_idx = usize::MAX;
    let mut cached_form = (500.0_f64, 1500.0_f64, 2500.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut cached_b = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut cached_a = (0.0_f64, 0.0_f64, 0.0_f64);

    let mut s_i = 0usize;
    while s_i < n_samp {
        let t = (s_i as f64) / sr_f;
        while cur_idx + 1 < syllables.len() && t >= syllables[cur_idx].start_sec + syllables[cur_idx].dur_sec {
            cur_idx += 1;
        }
        let syl = syllables.get(cur_idx);
        let active = syl.map(|s| t >= s.start_sec && t <= s.start_sec + s.dur_sec).unwrap_or(false);
        if !active {
            if let Some(ref mut tr) = trace {
                if s_i.is_multiple_of(hop_trace) {
                    tr.push(0.0);
                }
            }
            s_i += 1;
            continue;
        }
        let Some(s) = syl else { break };
        let local_t = (t - s.start_sec).max(0.0);
        let u = clamp_f64(local_t / s.dur_sec.max(0.05), 0.0, 1.0);
        let tgt_midi = sing_snap_midi_to_scale(
            (s.midi_note as f64) + pitch_offset_semis,
            cfg.root_pc,
            cfg.scale,
        );

        let retune_s = (cfg.retune_ms as f64 * 0.001).clamp(0.0, 0.12);
        if retune_s <= 0.002 {
            cur_midi = tgt_midi;
        } else {
            let g_u = clamp_f64(local_t / retune_s, 0.0, 1.0);
            let w = tspline_hyperfocal_weights(g_u, 1.25, 1.55, 0.30);
            let rate = 1.0 - (-1.0 / (sr_f * (retune_s * 0.28).max(0.001) * (0.85 + 0.3 * w[1]))).exp();
            cur_midi += (tgt_midi - cur_midi) * rate;
        }

        vib_ph += (5.6 * tau) / sr_f;
        let vib_ramp = smoothstep_f64(0.18, 0.45, u);
        let vib_semis = (cfg.vibrato_depth as f64) * 0.42 * vib_ramp * vib_ph.sin();
        let f0 = clamp_f64(sing_midi_to_hz(cur_midi + vib_semis), 65.0, 960.0);
        if let Some(ref mut tr) = trace {
            if s_i.is_multiple_of(hop_trace) {
                tr.push(f0 as f32);
            }
        }

        phase += f0 / sr_f;
        if phase >= 1.0 {
            phase -= 1.0;
        }
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        let white = ((rng as i32) as f64) / (i32::MAX as f64);
        let hi_n = white - hp_prev * 0.85;
        hp_prev = white;

        if cached_syl_idx != cur_idx {
            cached_syl_idx = cur_idx;
            let fm = vowel_formants_for_syllable(&s.text);
            cached_form = fm;
            let b1 = 2.0 * r1_c * (tau * clamp_f64(fm.0 * f_mul, 90.0, sr_f * 0.44) / sr_f).cos();
            let b2 = 2.0 * r2_c * (tau * clamp_f64(fm.1 * f_mul, 90.0, sr_f * 0.44) / sr_f).cos();
            let b3 = 2.0 * r3_c * (tau * clamp_f64(fm.2 * f_mul, 90.0, sr_f * 0.44) / sr_f).cos();
            cached_b = (b1, b2, b3);
            cached_a = (1.0 - b1 - c1, 1.0 - b2 - c2, 1.0 - b3 - c3);
        }
        let (_vf1, _vf2, _vf3, fric, _nas, breath) = cached_form;
        let onset_env = if local_t < 0.042 { 1.0 - (local_t / 0.042) } else { 0.0 };
        let env = smoothstep_f64(0.0, 0.025, local_t) * (1.0 - smoothstep_f64(0.82, 1.0, u));
        let glot = lf_glottal_deriv(phase, 0.54, 0.028, alpha) * (1.0 - onset_env * 0.55);
        let exc = glot + hi_n * (breath * 0.14 + fric * onset_env * 0.36);

        let r1 = cached_a.0 * exc + cached_b.0 * y1_1 + c1 * y2_1;
        y2_1 = y1_1;
        y1_1 = r1;
        let r2 = cached_a.1 * r1 + cached_b.1 * y1_2 + c2 * y2_2;
        y2_2 = y1_2;
        y1_2 = r2;
        let r3 = cached_a.2 * r2 + cached_b.2 * y1_3 + c3 * y2_3;
        y2_3 = y1_3;
        y1_3 = r3;
        let voice_s = ((r3 * 0.40 + hi_n * fric * onset_env * 0.18).tanh() * env * 0.68) as f32;
        out_buf[s_i] += voice_s;
        s_i += 1;
    }
    let _ = total_sec;
}

fn sing_winvoice_speak_pcm(lyrics: &str) -> Option<(Vec<f32>, u32)> {
    #[cfg(not(windows))]
    {
        let _ = lyrics;
        return None;
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let norm = normalize_text_for_speech(&lyrics.replace('-', ""));
        if norm.is_empty() {
            return None;
        }
        let seq = SING_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_wav = std::env::temp_dir().join(format!("hypersing_wv_{}_{}.wav", std::process::id(), seq));
        let esc_txt = norm.replace('\'', "''").replace(['\r', '\n'], " ");
        let esc_path = tmp_wav.to_string_lossy().replace('\'', "''");
        let ps = format!(
            "$ErrorActionPreference = 'Stop'\n\
             Add-Type -AssemblyName System.Speech\n\
             $s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n\
             $v = $s.GetInstalledVoices() | Where-Object {{ $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'en*' }} | Select-Object -First 1\n\
             if ($v) {{ $s.SelectVoice($v.VoiceInfo.Name) }}\n\
             $s.Rate = 0\n\
             $s.SetOutputToWaveFile('{0}')\n\
             $s.Speak('{1}')\n\
             $s.Dispose()",
            esc_path, esc_txt
        );
        let b64 = crate::hyperwin_speech::hyperwin_encode_ps_b64(&ps);
        let out = Command::new("powershell.exe")
            .creation_flags(CREATE_NO_WINDOW)
            .args(["-NoProfile", "-NonInteractive", "-EncodedCommand", &b64])
            .output()
            .ok()?;
        let bytes = fs::read(&tmp_wav).unwrap_or_default();
        let _ = fs::remove_file(&tmp_wav);
        if !out.status.success() || bytes.len() < 44 {
            return None;
        }
        parse_wav_pcm16_to_f32(&bytes)
    }
}

/// Formant-preserving TD-PSOLA pitch shifter snapping `src_pcm` frames to `target_pitches_10ms`.
pub fn sing_apply_psola_autotune(
    src_pcm: &[f32],
    src_sr: u32,
    raw_pitches_10ms: &[f32],
    target_pitches_10ms: &[f32],
) -> Vec<f32> {
    if src_pcm.is_empty() || raw_pitches_10ms.is_empty() || target_pitches_10ms.is_empty() {
        return src_pcm.to_vec();
    }
    let hop = ((src_sr / 100) as usize).max(160);
    let mut out = vec![0.0_f32; src_pcm.len()];
    let mut norm = vec![0.0_f32; src_pcm.len()];

    let n_frames = raw_pitches_10ms.len().min(target_pitches_10ms.len());
    let mut syn_pos = 0usize;
    let mut ana_pos = 0.0_f64;
    while syn_pos < src_pcm.len() {
        let f_idx = (syn_pos / hop).min(n_frames - 1);
        let f0_src = raw_pitches_10ms[f_idx];
        let f0_dst = target_pitches_10ms[f_idx];
        let period_src = if (70.0..=900.0).contains(&f0_src) {
            ((src_sr as f32) / f0_src).round() as usize
        } else {
            hop / 2
        };
        let period_dst = if (70.0..=900.0).contains(&f0_dst) && f0_src >= 70.0 {
            ((src_sr as f32) / f0_dst).round().clamp(24.0, (src_sr / 65) as f32) as usize
        } else {
            period_src
        };

        // Snap analysis grain center to the source pitch period so `syn_pos` stepping by `period_dst` shifts pitch cleanly.
        let p_src = period_src.max(24);
        let center_ana = ((syn_pos / p_src) * p_src).min(src_pcm.len().saturating_sub(1)) as isize;
        let half_w = period_src.max(period_dst).max(32).min(src_sr as usize / 30);
        for d in -(half_w as isize)..=(half_w as isize) {
            let dst_idx = syn_pos as isize + d;
            let src_idx = center_ana + d;
            if dst_idx < 0 || (dst_idx as usize) >= src_pcm.len() {
                continue;
            }
            if src_idx < 0 || (src_idx as usize) >= src_pcm.len() {
                continue;
            }
            let u = ((d + half_w as isize) as f32) / ((2 * half_w) as f32).max(1.0);
            let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * u).cos();
            out[dst_idx as usize] += src_pcm[src_idx as usize] * w;
            norm[dst_idx as usize] += w;
        }
        syn_pos += period_dst.max(24);
        let _ = &mut ana_pos;
    }
    for (o, &nw) in out.iter_mut().zip(norm.iter()) {
        if nw > 1e-4 {
            *o /= nw;
        }
    }
    out
}

fn sing_apply_studio_reverb(mono: &mut [f32], sr: u32, mix: f32) {
    let m = mix.clamp(0.0, 0.75);
    if m <= 0.01 || mono.is_empty() {
        return;
    }
    let scale = (sr as f32) / 24_000.0;
    let d1 = ((713.0 * scale) as usize).max(64);
    let d2 = ((1097.0 * scale) as usize).max(96);
    let mut b1 = vec![0.0_f32; d1];
    let mut b2 = vec![0.0_f32; d2];
    let (mut p1, mut p2) = (0usize, 0usize);
    for s in mono.iter_mut() {
        let dry = *s;
        let w1 = b1[p1];
        let w2 = b2[p2];
        b1[p1] = dry + w1 * 0.48;
        b2[p2] = dry + w2 * 0.44;
        p1 = (p1 + 1) % d1;
        p2 = (p2 + 1) % d2;
        *s = dry * (1.0 - m * 0.35) + (w1 + w2) * 0.5 * m;
    }
}

fn sing_add_midi_backing(song: &MidiSong, lead_track: usize, sr: u32, out_buf: &mut [f32], mix: f32) {
    if mix <= 0.01 {
        return;
    }
    let items: Vec<(u8, u8, u8, f64, f64)> = song
        .notes
        .iter()
        .filter(|n| n.track_idx != lead_track && n.channel != 9)
        .map(|n| (n.note, n.velocity, ((n.track_idx % 4) * 16) as u8, n.start_sec, n.dur_sec))
        .collect();
    if items.is_empty() {
        return;
    }
    let rendered = crate::hypermidi_engine::hypermidi_render_backing_mono(&items, sr, out_buf.len());
    for (dst, src) in out_buf.iter_mut().zip(rendered) {
        *dst += src * mix * 0.95;
    }
}

/// Renders a complete autotuned singing WAV from a MIDI song + optional backing audio + lyrics text.
pub fn sing_render_project(
    midi_opt: Option<&MidiSong>,
    sound_opt: Option<&(Vec<f32>, u32)>,
    lyrics: &str,
    cfg: &SingConfig,
) -> Result<SingRenderResult, String> {
    let t0 = Instant::now();
    let sr: u32 = sound_opt.map(|(_, r)| *r).unwrap_or(24_000).clamp(16_000, 48_000);

    let (eff_root, eff_scale, raw_pitch, derived_notes, lead_track) = if let Some(song) = midi_opt {
        let trk = cfg.lead_track_override.unwrap_or(song.best_lead_track);
        let midi_pcs: Vec<f32> = song
            .notes
            .iter()
            .filter(|n| n.track_idx == trk && n.channel != 9)
            .map(|n| sing_midi_to_hz(n.note as f64) as f32)
            .collect();
        let (rk, sc) = if cfg.scale == SingScale::Auto {
            sing_detect_key_from_contour(&midi_pcs)
        } else {
            (cfg.root_pc, cfg.scale)
        };
        (rk, sc, midi_pcs, None, trk)
    } else if let Some((ref pcm, a_sr)) = sound_opt {
        let (pitches, onsets) = sing_track_pitch_yin(pcm, *a_sr);
        let (rk, sc) = if cfg.scale == SingScale::Auto {
            sing_detect_key_from_contour(&pitches)
        } else {
            (cfg.root_pc, cfg.scale)
        };
        let dur = (pcm.len() as f64) / (*a_sr as f64);
        let hop_s = ((*a_sr / 100) as f64).max(160.0) / (*a_sr as f64);
        let notes = sing_extract_notes_from_contour(&pitches, &onsets, hop_s, dur, rk, sc);
        (rk, sc, pitches, Some(notes), 0usize)
    } else {
        return Err("need_midi_or_sound_file".to_string());
    };

    let song_owned;
    let song_ref: &MidiSong = if let Some(s) = midi_opt {
        s
    } else {
        let ns = derived_notes.unwrap_or_default();
        let dur = sound_opt.map(|(p, r)| p.len() as f64 / (*r as f64)).unwrap_or(2.0);
        song_owned = MidiSong {
            title: "Tracked Audio".to_string(),
            ppq: 480,
            bpm: 120.0,
            duration_sec: dur,
            track_count: 1,
            best_lead_track: 0,
            notes: ns,
        };
        &song_owned
    };

    let (lead_notes, syllables) = sing_align_lyrics_to_notes(lyrics, song_ref, lead_track);
    let total_sec = song_ref.duration_sec.clamp(0.5, 90.0);
    let n_samp = ((total_sec * (sr as f64)).ceil() as usize).max(sr as usize / 2);
    let mut mix_buf = vec![0.0_f32; n_samp];
    let mut tuned_pitch = Vec::new();
    let mut eff_cfg = cfg.clone();
    eff_cfg.root_pc = eff_root;
    eff_cfg.scale = eff_scale;

    match cfg.voice_mode {
        SingVoiceMode::AudioAutotune => {
            if let Some((ref pcm, a_sr)) = sound_opt {
                let raw_f0 = if raw_pitch.len() > 8 {
                    raw_pitch.clone()
                } else {
                    sing_track_pitch_yin(pcm, *a_sr).0
                };
                let hop_s = 0.01_f64;
                let mut tgt_f0 = Vec::with_capacity(raw_f0.len());
                let mut smooth_m = 60.0_f64;
                for (i, &r_hz) in raw_f0.iter().enumerate() {
                    let t = (i as f64) * hop_s;
                    let snapped = if let Some(mn) = lead_notes.iter().find(|n| t >= n.start_sec && t <= n.start_sec + n.dur_sec) {
                        sing_snap_midi_to_scale(mn.note as f64, eff_root, eff_scale)
                    } else if r_hz >= 70.0 {
                        sing_snap_midi_to_scale(sing_hz_to_midi(r_hz as f64), eff_root, eff_scale)
                    } else {
                        smooth_m
                    };
                    let alpha = (10.0 / cfg.retune_ms.max(4.0)).clamp(0.08, 1.0) as f64;
                    smooth_m += (snapped - smooth_m) * alpha;
                    tgt_f0.push(if r_hz >= 70.0 { sing_midi_to_hz(smooth_m) as f32 } else { 0.0 });
                }
                tuned_pitch = tgt_f0.clone();
                let shifted = sing_apply_psola_autotune(pcm, *a_sr, &raw_f0, &tgt_f0);
                let lim = shifted.len().min(mix_buf.len());
                mix_buf[..lim].copy_from_slice(&shifted[..lim]);
            } else {
                sing_klatt_voice_track(&syllables, total_sec, sr, &eff_cfg, 0.0, 1.0, &mut mix_buf, Some(&mut tuned_pitch));
            }
        }
        SingVoiceMode::WinVoiceVocoder => {
            let win_pcm_opt = sing_winvoice_speak_pcm(lyrics);
            sing_klatt_voice_track(&syllables, total_sec, sr, &eff_cfg, 0.0, 1.0, &mut mix_buf, Some(&mut tuned_pitch));
            if let Some((w_pcm, _w_sr)) = win_pcm_opt {
                if w_pcm.len() >= 64 {
                    let n_m = mix_buf.len().max(1);
                    for (i, m) in mix_buf.iter_mut().enumerate() {
                        let w_idx = (i * w_pcm.len()) / n_m;
                        let env = (w_pcm[w_idx].abs() * 2.2).clamp(0.35, 1.35);
                        *m *= 0.65 + 0.35 * env;
                    }
                }
            }
        }
        SingVoiceMode::KlattSinger => {
            sing_klatt_voice_track(&syllables, total_sec, sr, &eff_cfg, 0.0, 1.0, &mut mix_buf, Some(&mut tuned_pitch));
        }
    }

    if cfg.harmony == SingHarmonyMode::TrioChord || cfg.harmony == SingHarmonyMode::MidiChoir {
        let mut h1 = vec![0.0_f32; n_samp];
        let mut h2 = vec![0.0_f32; n_samp];
        sing_klatt_voice_track(&syllables, total_sec, sr, &eff_cfg, 4.0, 1.06, &mut h1, None);
        sing_klatt_voice_track(&syllables, total_sec, sr, &eff_cfg, 7.0, 0.94, &mut h2, None);
        for i in 0..n_samp {
            mix_buf[i] += (h1[i] + h2[i]) * 0.28;
        }
    }

    if midi_opt.is_some() {
        sing_add_midi_backing(song_ref, lead_track, sr, &mut mix_buf, cfg.backing_mix);
    } else if let Some((ref bg_pcm, _)) = sound_opt {
        if cfg.voice_mode != SingVoiceMode::AudioAutotune && cfg.backing_mix > 0.01 {
            let lim = bg_pcm.len().min(mix_buf.len());
            for i in 0..lim {
                mix_buf[i] += bg_pcm[i] * cfg.backing_mix * 0.65;
            }
        }
    }

    sing_apply_studio_reverb(&mut mix_buf, sr, cfg.reverb_mix);

    let (pcm16, out_sr, avx2) = if cfg.hifi_master_48k {
        master_speech_pcm_hifi_2x(&mix_buf, sr)
    } else {
        let q: Vec<i16> = mix_buf
            .iter()
            .map(|&v| (v.clamp(-0.98, 0.98) * 32767.0).round() as i16)
            .collect();
        (q, sr, false)
    };
    let wav_bytes = encode_wav_pcm16_mono(&pcm16, out_sr);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let key_str = format!("{} {}", sing_root_name(eff_root), eff_scale.sing_scale_label());
    let summary = format!(
        "{} | {} | {} syl | {}Hz | {:.2}s ({:.1}ms)",
        cfg.voice_mode.sing_mode_label(),
        key_str,
        syllables.len(),
        out_sr,
        total_sec,
        elapsed_ms
    );

    Ok(SingRenderResult {
        wav_bytes,
        sample_rate: out_sr,
        duration_sec: total_sec,
        syllables,
        raw_pitch_curve: raw_pitch,
        tuned_pitch_curve: tuned_pitch,
        detected_key: key_str,
        avx2_mastered: avx2,
        render_ms: elapsed_ms,
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smf_demo_midi_and_syllable_alignment_work() {
        let mid = sing_build_demo_midi();
        let song = sing_parse_smf_midi(&mid, "Demo").expect("parse demo mid");
        assert_eq!(song.track_count, 2);
        assert_eq!(song.best_lead_track, 0);
        assert!(song.notes.len() >= 30);

        let syls = sing_split_syllables(DEMO_HYPERSING_LYRICS);
        assert!(syls.len() >= 20, "syls={}", syls.len());
        let (lead, aligned) = sing_align_lyrics_to_notes(DEMO_HYPERSING_LYRICS, &song, song.best_lead_track);
        assert_eq!(lead.len(), aligned.len());
    }

    #[test]
    fn scale_snap_and_yin_pitch_detector_find_a3_220hz() {
        let snapped = sing_snap_midi_to_scale(61.2, 0, SingScale::Major);
        assert!((snapped - 62.0).abs() < 1e-6 || (snapped - 60.0).abs() < 1e-6);

        let sr = 24_000u32;
        let mut tone = vec![0.0_f32; sr as usize / 2];
        for (i, s) in tone.iter_mut().enumerate() {
            *s = 0.55 * ((2.0 * std::f32::consts::PI * 220.0 * (i as f32)) / (sr as f32)).sin();
        }
        let (pitches, _) = sing_track_pitch_yin(&tone, sr);
        let voiced: Vec<f32> = pitches.into_iter().filter(|&hz| hz > 50.0).collect();
        assert!(!voiced.is_empty());
        let avg = voiced.iter().sum::<f32>() / (voiced.len() as f32);
        assert!((avg - 220.0).abs() < 8.0, "avg={}", avg);
    }

    #[test]
    fn render_hypersing_klatt_and_psola_produce_valid_wav() {
        let mid = sing_build_demo_midi();
        let song = sing_parse_smf_midi(&mid, "Demo").expect("midi");
        let cfg = SingConfig::default();
        let res = sing_render_project(Some(&song), None, DEMO_HYPERSING_LYRICS, &cfg).expect("render");
        assert_eq!(res.sample_rate, 48_000);
        let (decoded, d_sr) = parse_wav_pcm16_to_f32(&res.wav_bytes).expect("valid wav");
        assert_eq!(d_sr, 48_000);
        assert!(decoded.len() > 24_000);

        // Also test TD-PSOLA AudioAutotune path
        let sr = 24_000u32;
        let mut tone = vec![0.0_f32; sr as usize];
        for (i, s) in tone.iter_mut().enumerate() {
            *s = 0.45 * ((2.0 * std::f32::consts::PI * 233.0 * (i as f32)) / (sr as f32)).sin();
        }
        let mut cfg_auto = SingConfig::default();
        cfg_auto.voice_mode = SingVoiceMode::AudioAutotune;
        let res_auto = sing_render_project(None, Some(&(tone, sr)), "La la", &cfg_auto).expect("autotune");
        assert_eq!(res_auto.sample_rate, 48_000);
        assert!(res_auto.wav_bytes.len() > 4096);
    }

    #[test]
    fn pass4_psola_empty_target_and_pitch_shift() {
        let sr = 48_000u32;
        let pcm: Vec<f32> = (0..4800).map(|i| (i as f32 * 220.0 * std::f32::consts::TAU / sr as f32).sin()).collect();
        let passthrough = sing_apply_psola_autotune(&pcm, sr, &[220.0; 10], &[]);
        assert_eq!(passthrough.len(), pcm.len());
        assert_eq!(passthrough[100], pcm[100]);
        let shifted = sing_apply_psola_autotune(&pcm, sr, &[220.0; 10], &[330.0; 10]);
        assert_eq!(shifted.len(), pcm.len());
        assert!(shifted.iter().all(|v| v.is_finite()));
        let energy: f32 = shifted.iter().map(|v| v * v).sum();
        assert!(energy > 10.0);
    }
}
