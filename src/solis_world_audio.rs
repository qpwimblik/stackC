//! Procedural Lydian / Maj9 WAV Audio Synthesis for Solis Drift (22050 Hz, 16-bit PCM).

use std::f32::consts::PI;

fn encode_wav_i16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity((44 + data_bytes) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let q = (s.clamp(-0.98, 0.98) * 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

pub fn synth_ambient_pad_wav() -> Vec<u8> {
    let sr = 22050usize;
    let dur = 8.0_f32;
    let n = (sr as f32 * dur) as usize;
    let freqs: [(f32, f32); 6] = [
        (174.625, 0.28),
        (261.625, 0.22),
        (329.625, 0.16),
        (392.000, 0.14),
        (493.875, 0.10),
        (587.375, 0.08),
    ];
    let mut pcm = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f32) / (sr as f32);
        let lfo1 = 0.72 + 0.28 * (2.0 * PI * 0.25 * t).sin();
        let lfo2 = 0.75 + 0.25 * (2.0 * PI * 0.375 * t + 1.1).sin();
        let mut acc = 0.0_f32;
        for (k, &(f, amp)) in freqs.iter().enumerate() {
            let cyc = (f * dur).round() / dur;
            let swell = if k % 2 == 0 { lfo1 } else { lfo2 };
            acc += (2.0 * PI * cyc * t).sin() * amp * swell * 0.42;
            acc += (2.0 * PI * (cyc * 2.0) * t + 0.4).sin() * amp * 0.07 * lfo2;
        }
        let n_h = ((i as f32 * 0.6180339).sin() * 43758.545).fract() - 0.5;
        let breeze = n_h * 0.015 * (0.5 + 0.5 * (2.0 * PI * 0.125 * t).sin());
        pcm.push(acc + breeze);
    }
    encode_wav_i16(&pcm, sr as u32)
}

pub fn synth_harmony_chime_wav() -> Vec<u8> {
    let sr = 22050usize;
    let dur = 1.45_f32;
    let n = (sr as f32 * dur) as usize;
    let mut pcm = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f32) / (sr as f32);
        let att = (t / 0.018).min(1.0);
        let dec = (-t * 2.6).exp();
        let c1 = (2.0 * PI * 523.25 * t).sin() * 0.32;
        let c2 = (2.0 * PI * 783.99 * t).sin() * 0.22 * (-t * 1.4).exp();
        let c3 = (2.0 * PI * 1046.5 * t).sin() * 0.14 * (-t * 3.1).exp();
        pcm.push((c1 + c2 + c3) * att * dec);
    }
    encode_wav_i16(&pcm, sr as u32)
}

pub fn synth_boost_whoosh_wav() -> Vec<u8> {
    let sr = 22050usize;
    let dur = 0.72_f32;
    let n = (sr as f32 * dur) as usize;
    let mut pcm = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f32) / (sr as f32);
        let u = t / dur;
        let env = ((t / 0.04).min(1.0)) * (1.0 - u).powi(2);
        let f = 220.0 + u * 480.0;
        let tone = (2.0 * PI * f * t).sin() * 0.26 + (2.0 * PI * (f * 1.5) * t).sin() * 0.14;
        let air = (((i as f32 * 0.731).sin() * 29713.4).fract() - 0.5) * 0.28;
        pcm.push((tone + air) * env);
    }
    encode_wav_i16(&pcm, sr as u32)
}

pub fn synth_lap_fanfare_wav() -> Vec<u8> {
    let sr = 22050usize;
    let dur = 1.6_f32;
    let n = (sr as f32 * dur) as usize;
    let notes = [(440.0_f32, 0.0_f32), (554.37, 0.18), (659.25, 0.36), (880.0, 0.54)];
    let mut pcm = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f32) / (sr as f32);
        let mut s = 0.0_f32;
        for &(freq, t0) in &notes {
            if t >= t0 {
                let lt = t - t0;
                let a = (lt / 0.015).min(1.0) * (-lt * 2.8).exp();
                s += ((2.0 * PI * freq * lt).sin() * 0.24 + (2.0 * PI * freq * 2.0 * lt).sin() * 0.08) * a;
            }
        }
        pcm.push(s);
    }
    encode_wav_i16(&pcm, sr as u32)
}

pub fn synth_curb_scrape_wav() -> Vec<u8> {
    let sr = 22050usize;
    let dur = 0.26_f32;
    let n = (sr as f32 * dur) as usize;
    let mut pcm = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f32) / (sr as f32);
        let att = (t / 0.008).min(1.0);
        let dec = (-t * 14.0).exp();
        let f = 185.0 - t * 240.0;
        let shield = (2.0 * PI * f.max(70.0) * t).sin() * 0.28 + (2.0 * PI * 370.0 * t).sin() * 0.12;
        let grit = (((i as f32 * 0.917).sin() * 19381.7).fract() - 0.5) * 0.16;
        pcm.push((shield + grit) * att * dec);
    }
    encode_wav_i16(&pcm, sr as u32)
}
