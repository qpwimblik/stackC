//! Klatt-LF 5-Formant Speech Engine & 11-Channel Spring Rig (`hf_voice_audio`).
//!
//! Extracted from `hyperfocal.rs` for zero-cycle modular architecture and decomposed
//! filter / synthesis / WAV-encoding stages.

use std::f64::consts::PI;

use crate::hyperfocal::{
    clamp_f64, mix_f64, pn_hyp_focal_sides, pn_hyp_fwd_confocal, pn_pack_2to1, pn_unpack_2to1,
    smoothstep_f64, tspline_hyperfocal_weights,
};

pub const SPEECH_PHRASE: &str = "Hi, I am made with hyper focal tsplines";
pub const SPEECH_DUR: f64 = 3.3;

#[derive(Clone, Copy)]
pub struct SpeechSeg {
    pub t0: f64,
    pub dur: f64,
    pub vis: &'static str,
    pub jaw: f64,
    pub pucker: f64,
    pub wide: f64,
    pub close: f64,
    pub tongue: f64,
    pub brow: f64,
    pub f1: f64,
    pub f2: f64,
    pub f3: f64,
    pub f4: f64,
    pub amp_v: f64,
    pub amp_fric: f64,
    pub amp_asp: f64,
    pub f0_mul: f64,
}

#[rustfmt::skip]
pub const SPEECH_TIMELINE: [SpeechSeg; 35] = [
    SpeechSeg { t0: 0.000, dur: 0.068, vis: "h",  jaw: 0.42, pucker: 0.04, wide: 0.14, close: 0.00, tongue: 0.10, brow: 0.45, f1: 730.0, f2: 1220.0, f3: 2480.0, f4: 3450.0, amp_v: 0.03, amp_fric: 0.00, amp_asp: 1.15, f0_mul: 1.14 },
    SpeechSeg { t0: 0.068, dur: 0.142, vis: "a",  jaw: 0.78, pucker: 0.04, wide: 0.12, close: 0.00, tongue: 0.06, brow: 0.55, f1: 750.0, f2: 1180.0, f3: 2480.0, f4: 3420.0, amp_v: 0.98, amp_fric: 0.00, amp_asp: 0.05, f0_mul: 1.30 },
    SpeechSeg { t0: 0.210, dur: 0.125, vis: "I",  jaw: 0.44, pucker: 0.00, wide: 0.56, close: 0.00, tongue: 0.30, brow: 0.40, f1: 440.0, f2: 1960.0, f3: 2680.0, f4: 3550.0, amp_v: 0.86, amp_fric: 0.00, amp_asp: 0.03, f0_mul: 1.16 },
    SpeechSeg { t0: 0.335, dur: 0.145, vis: "_",  jaw: 0.12, pucker: 0.00, wide: 0.10, close: 0.00, tongue: 0.10, brow: 0.15, f1: 420.0, f2: 1400.0, f3: 2480.0, f4: 3400.0, amp_v: 0.00, amp_fric: 0.00, amp_asp: 0.00, f0_mul: 1.02 },
    SpeechSeg { t0: 0.480, dur: 0.120, vis: "a",  jaw: 0.80, pucker: 0.05, wide: 0.12, close: 0.00, tongue: 0.06, brow: 0.35, f1: 740.0, f2: 1160.0, f3: 2480.0, f4: 3420.0, amp_v: 0.94, amp_fric: 0.00, amp_asp: 0.04, f0_mul: 1.07 },
    SpeechSeg { t0: 0.600, dur: 0.100, vis: "I",  jaw: 0.38, pucker: 0.00, wide: 0.52, close: 0.00, tongue: 0.25, brow: 0.25, f1: 420.0, f2: 1980.0, f3: 2720.0, f4: 3560.0, amp_v: 0.84, amp_fric: 0.00, amp_asp: 0.02, f0_mul: 1.12 },
    SpeechSeg { t0: 0.700, dur: 0.105, vis: "ae", jaw: 0.65, pucker: 0.00, wide: 0.42, close: 0.00, tongue: 0.10, brow: 0.20, f1: 650.0, f2: 1720.0, f3: 2500.0, f4: 3440.0, amp_v: 0.88, amp_fric: 0.00, amp_asp: 0.02, f0_mul: 1.05 },
    SpeechSeg { t0: 0.805, dur: 0.075, vis: "m",  jaw: 0.00, pucker: 0.10, wide: 0.00, close: 0.92, tongue: 0.15, brow: 0.10, f1: 265.0, f2: 1080.0, f3: 2200.0, f4: 3300.0, amp_v: 0.62, amp_fric: 0.00, amp_asp: 0.00, f0_mul: 1.01 },
    SpeechSeg { t0: 0.880, dur: 0.065, vis: "m2", jaw: 0.02, pucker: 0.12, wide: 0.00, close: 0.88, tongue: 0.20, brow: 0.15, f1: 270.0, f2: 1120.0, f3: 2240.0, f4: 3320.0, amp_v: 0.64, amp_fric: 0.00, amp_asp: 0.00, f0_mul: 1.03 },
    SpeechSeg { t0: 0.945, dur: 0.120, vis: "e",  jaw: 0.50, pucker: 0.00, wide: 0.48, close: 0.00, tongue: 0.22, brow: 0.24, f1: 510.0, f2: 1860.0, f3: 2600.0, f4: 3480.0, amp_v: 0.95, amp_fric: 0.00, amp_asp: 0.02, f0_mul: 1.20 },
    SpeechSeg { t0: 1.065, dur: 0.085, vis: "I2", jaw: 0.36, pucker: 0.00, wide: 0.54, close: 0.00, tongue: 0.28, brow: 0.22, f1: 380.0, f2: 2160.0, f3: 2760.0, f4: 3520.0, amp_v: 0.84, amp_fric: 0.00, amp_asp: 0.02, f0_mul: 1.08 },
    SpeechSeg { t0: 1.150, dur: 0.068, vis: "d",  jaw: 0.24, pucker: 0.00, wide: 0.20, close: 0.12, tongue: 0.92, brow: 0.12, f1: 235.0, f2: 1780.0, f3: 2600.0, f4: 3400.0, amp_v: 0.36, amp_fric: 0.18, amp_asp: 0.04, f0_mul: 0.99 },
    SpeechSeg { t0: 1.218, dur: 0.078, vis: "w",  jaw: 0.16, pucker: 0.88, wide: 0.00, close: 0.28, tongue: 0.08, brow: 0.15, f1: 300.0, f2:  670.0, f3: 2220.0, f4: 3240.0, amp_v: 0.74, amp_fric: 0.00, amp_asp: 0.03, f0_mul: 0.96 },
    SpeechSeg { t0: 1.296, dur: 0.095, vis: "ih", jaw: 0.38, pucker: 0.06, wide: 0.42, close: 0.00, tongue: 0.24, brow: 0.18, f1: 420.0, f2: 1920.0, f3: 2600.0, f4: 3450.0, amp_v: 0.86, amp_fric: 0.00, amp_asp: 0.02, f0_mul: 0.95 },
    SpeechSeg { t0: 1.391, dur: 0.085, vis: "dh", jaw: 0.20, pucker: 0.00, wide: 0.22, close: 0.14, tongue: 0.88, brow: 0.12, f1: 340.0, f2: 1520.0, f3: 2520.0, f4: 3400.0, amp_v: 0.24, amp_fric: 0.52, amp_asp: 0.04, f0_mul: 0.93 },
    SpeechSeg { t0: 1.476, dur: 0.072, vis: "h2", jaw: 0.44, pucker: 0.05, wide: 0.14, close: 0.00, tongue: 0.08, brow: 0.58, f1: 720.0, f2: 1240.0, f3: 2480.0, f4: 3420.0, amp_v: 0.03, amp_fric: 0.00, amp_asp: 1.15, f0_mul: 1.12 },
    SpeechSeg { t0: 1.548, dur: 0.115, vis: "a",  jaw: 0.76, pucker: 0.04, wide: 0.24, close: 0.00, tongue: 0.14, brow: 0.62, f1: 740.0, f2: 1200.0, f3: 2480.0, f4: 3440.0, amp_v: 0.98, amp_fric: 0.00, amp_asp: 0.04, f0_mul: 1.26 },
    SpeechSeg { t0: 1.663, dur: 0.078, vis: "I",  jaw: 0.44, pucker: 0.00, wide: 0.52, close: 0.00, tongue: 0.28, brow: 0.45, f1: 430.0, f2: 1960.0, f3: 2680.0, f4: 3480.0, amp_v: 0.86, amp_fric: 0.00, amp_asp: 0.03, f0_mul: 1.16 },
    SpeechSeg { t0: 1.741, dur: 0.082, vis: "p",  jaw: 0.00, pucker: 0.08, wide: 0.00, close: 0.95, tongue: 0.12, brow: 0.30, f1: 280.0, f2:  960.0, f3: 2180.0, f4: 3300.0, amp_v: 0.00, amp_fric: 0.18, amp_asp: 0.65, f0_mul: 1.06 },
    SpeechSeg { t0: 1.823, dur: 0.115, vis: "er", jaw: 0.34, pucker: 0.52, wide: 0.04, close: 0.08, tongue: 0.48, brow: 0.28, f1: 460.0, f2: 1290.0, f3: 1590.0, f4: 3260.0, amp_v: 0.88, amp_fric: 0.00, amp_asp: 0.02, f0_mul: 0.99 },
    SpeechSeg { t0: 1.938, dur: 0.095, vis: "f",  jaw: 0.10, pucker: 0.06, wide: 0.06, close: 0.88, tongue: 0.12, brow: 0.26, f1: 360.0, f2: 1180.0, f3: 2420.0, f4: 3400.0, amp_v: 0.00, amp_fric: 0.58, amp_asp: 0.14, f0_mul: 1.04 },
    SpeechSeg { t0: 2.033, dur: 0.115, vis: "o",  jaw: 0.44, pucker: 0.92, wide: 0.00, close: 0.06, tongue: 0.08, brow: 0.42, f1: 495.0, f2:  920.0, f3: 2320.0, f4: 3280.0, amp_v: 0.95, amp_fric: 0.00, amp_asp: 0.02, f0_mul: 1.19 },
    SpeechSeg { t0: 2.148, dur: 0.075, vis: "U",  jaw: 0.34, pucker: 0.94, wide: 0.00, close: 0.08, tongue: 0.10, brow: 0.32, f1: 395.0, f2:  760.0, f3: 2300.0, f4: 3260.0, amp_v: 0.86, amp_fric: 0.00, amp_asp: 0.02, f0_mul: 1.09 },
    SpeechSeg { t0: 2.223, dur: 0.078, vis: "k",  jaw: 0.40, pucker: 0.14, wide: 0.12, close: 0.00, tongue: 0.45, brow: 0.25, f1: 320.0, f2: 1680.0, f3: 2180.0, f4: 3380.0, amp_v: 0.00, amp_fric: 0.20, amp_asp: 0.58, f0_mul: 1.01 },
    SpeechSeg { t0: 2.301, dur: 0.045, vis: "@",  jaw: 0.36, pucker: 0.08, wide: 0.12, close: 0.00, tongue: 0.20, brow: 0.20, f1: 470.0, f2: 1220.0, f3: 2480.0, f4: 3400.0, amp_v: 0.74, amp_fric: 0.00, amp_asp: 0.02, f0_mul: 0.96 },
    SpeechSeg { t0: 2.346, dur: 0.078, vis: "l",  jaw: 0.28, pucker: 0.06, wide: 0.16, close: 0.00, tongue: 0.94, brow: 0.16, f1: 400.0, f2:  850.0, f3: 2660.0, f4: 3440.0, amp_v: 0.80, amp_fric: 0.00, amp_asp: 0.00, f0_mul: 0.93 },
    SpeechSeg { t0: 2.424, dur: 0.082, vis: "t",  jaw: 0.16, pucker: 0.00, wide: 0.35, close: 0.15, tongue: 0.90, brow: 0.35, f1: 280.0, f2: 1850.0, f3: 2680.0, f4: 3450.0, amp_v: 0.00, amp_fric: 0.20, amp_asp: 0.72, f0_mul: 1.16 },
    SpeechSeg { t0: 2.506, dur: 0.138, vis: "i",  jaw: 0.26, pucker: 0.00, wide: 0.68, close: 0.00, tongue: 0.78, brow: 0.48, f1: 280.0, f2: 2280.0, f3: 2960.0, f4: 3560.0, amp_v: 0.92, amp_fric: 0.00, amp_asp: 0.02, f0_mul: 1.18 },
    SpeechSeg { t0: 2.644, dur: 0.112, vis: "s",  jaw: 0.14, pucker: 0.00, wide: 0.52, close: 0.10, tongue: 0.88, brow: 0.35, f1: 320.0, f2: 1760.0, f3: 2620.0, f4: 3520.0, amp_v: 0.00, amp_fric: 0.84, amp_asp: 0.08, f0_mul: 1.08 },
    SpeechSeg { t0: 2.756, dur: 0.064, vis: "p2", jaw: 0.02, pucker: 0.08, wide: 0.06, close: 0.92, tongue: 0.18, brow: 0.34, f1: 290.0, f2:  960.0, f3: 2240.0, f4: 3340.0, amp_v: 0.00, amp_fric: 0.14, amp_asp: 0.16, f0_mul: 1.06 },
    SpeechSeg { t0: 2.820, dur: 0.068, vis: "l2", jaw: 0.24, pucker: 0.04, wide: 0.22, close: 0.00, tongue: 0.90, brow: 0.28, f1: 360.0, f2: 1160.0, f3: 2620.0, f4: 3420.0, amp_v: 0.80, amp_fric: 0.00, amp_asp: 0.00, f0_mul: 1.06 },
    SpeechSeg { t0: 2.888, dur: 0.118, vis: "a",  jaw: 0.74, pucker: 0.02, wide: 0.32, close: 0.00, tongue: 0.22, brow: 0.45, f1: 720.0, f2: 1260.0, f3: 2500.0, f4: 3440.0, amp_v: 0.94, amp_fric: 0.00, amp_asp: 0.04, f0_mul: 1.10 },
    SpeechSeg { t0: 3.006, dur: 0.098, vis: "I",  jaw: 0.44, pucker: 0.00, wide: 0.52, close: 0.00, tongue: 0.30, brow: 0.30, f1: 420.0, f2: 1980.0, f3: 2680.0, f4: 3480.0, amp_v: 0.84, amp_fric: 0.00, amp_asp: 0.03, f0_mul: 0.95 },
    SpeechSeg { t0: 3.104, dur: 0.082, vis: "n",  jaw: 0.06, pucker: 0.00, wide: 0.32, close: 0.18, tongue: 0.90, brow: 0.18, f1: 280.0, f2: 1520.0, f3: 2580.0, f4: 3420.0, amp_v: 0.64, amp_fric: 0.00, amp_asp: 0.00, f0_mul: 0.85 },
    SpeechSeg { t0: 3.186, dur: 0.114, vis: "z",  jaw: 0.16, pucker: 0.00, wide: 0.48, close: 0.06, tongue: 0.86, brow: 0.14, f1: 290.0, f2: 1600.0, f3: 2580.0, f4: 3440.0, amp_v: 0.48, amp_fric: 0.66, amp_asp: 0.06, f0_mul: 0.76 },
];

#[rustfmt::skip]
pub const PHONEME_ACOUSTICS: [[f64; 9]; 35] = [
    [0.00, 740.0, 1200.0, 0.00,    0.0, 0.00, 1850.0, 2480.0, 2.20],
    [0.00, 620.0, 1620.0, 0.00,    0.0, 0.00, 2000.0, 2580.0, 2.50],
    [0.00, 380.0, 2160.0, 0.00,    0.0, 0.00, 2600.0, 2780.0, 2.50],
    [0.00, 420.0, 1400.0, 0.00,    0.0, 0.00, 1600.0, 2480.0, 2.50],
    [0.00, 590.0, 1660.0, 0.00,    0.0, 0.00, 2000.0, 2600.0, 2.50],
    [0.00, 380.0, 2160.0, 0.00,    0.0, 0.00, 2600.0, 2780.0, 2.50],
    [0.14, 620.0, 1640.0, 0.00,    0.0, 0.00, 2000.0, 2500.0, 2.50],
    [0.88, 265.0, 1080.0, 0.00,    0.0, 0.00, 1400.0, 2200.0, 2.50],
    [0.82, 310.0, 1300.0, 0.00,    0.0, 0.00, 1400.0, 2360.0, 2.50],
    [0.00, 430.0, 2080.0, 0.00,    0.0, 0.00, 2200.0, 2700.0, 2.50],
    [0.00, 335.0, 2240.0, 0.00,    0.0, 0.00, 2200.0, 2760.0, 2.50],
    [0.00, 310.0, 1640.0, 0.54, 3200.0, 0.52, 3500.0, 2600.0, 1.90],
    [0.00, 360.0, 1280.0, 0.00,    0.0, 0.00, 1600.0, 2380.0, 2.50],
    [0.00, 410.0, 1860.0, 0.00,    0.0, 0.00, 2200.0, 2600.0, 2.50],
    [0.00, 340.0, 1520.0, 0.00,    0.0, 0.00, 4600.0, 2520.0, 1.15],
    [0.00, 740.0, 1220.0, 0.00,    0.0, 0.00, 1850.0, 2480.0, 2.20],
    [0.00, 600.0, 1640.0, 0.00,    0.0, 0.00, 2000.0, 2600.0, 2.50],
    [0.00, 375.0, 2080.0, 0.00,    0.0, 0.00, 2400.0, 2640.0, 2.50],
    [0.00, 360.0, 1120.0, 0.50, 1050.0, 0.85, 1800.0, 1850.0, 1.35],
    [0.00, 490.0, 1340.0, 0.00,    0.0, 0.00, 2100.0, 1540.0, 2.50],
    [0.00, 380.0, 1180.0, 0.00,    0.0, 0.00, 4200.0, 2420.0, 1.10],
    [0.00, 435.0,  810.0, 0.00,    0.0, 0.00, 1600.0, 2320.0, 2.50],
    [0.00, 355.0,  710.0, 0.00,    0.0, 0.00, 1600.0, 2300.0, 2.50],
    [0.00, 440.0, 1520.0, 0.52, 1820.0, 0.78, 2200.0, 2380.0, 2.30],
    [0.00, 420.0,  980.0, 0.00,    0.0, 0.00, 1800.0, 2600.0, 2.50],
    [0.00, 380.0,  820.0, 0.00,    0.0, 0.00, 1800.0, 2680.0, 2.50],
    [0.00, 295.0, 2160.0, 0.44, 3750.0, 0.72, 4400.0, 2920.0, 1.90],
    [0.00, 285.0, 2280.0, 0.00,    0.0, 0.00, 2600.0, 2920.0, 2.50],
    [0.00, 320.0, 1760.0, 0.00,    0.0, 0.00, 5200.0, 2620.0, 1.85],
    [0.00, 340.0, 1060.0, 0.58, 1080.0, 0.74, 1900.0, 2540.0, 1.35],
    [0.00, 430.0, 1260.0, 0.00,    0.0, 0.00, 1800.0, 2540.0, 2.50],
    [0.00, 580.0, 1680.0, 0.00,    0.0, 0.00, 2000.0, 2600.0, 2.50],
    [0.16, 365.0, 2140.0, 0.00,    0.0, 0.00, 2400.0, 2640.0, 2.50],
    [0.85, 280.0, 1520.0, 0.00,    0.0, 0.00, 1800.0, 2580.0, 2.50],
    [0.10, 290.0, 1600.0, 0.00,    0.0, 0.00, 5100.0, 2580.0, 1.85],
];

#[derive(Clone, Copy)]
pub struct VocalTractParams {
    pub l_vt: f64,
    pub scale: f64,
    pub base_f0: f64,
    pub f3_base: f64,
    pub q_res: f64,
    pub cf_x: f64,
    pub cf_y: f64,
    pub s: i64,
}

impl VocalTractParams {
    pub fn from_poly(poly_tone: i64, poly_timbre: i64, ecc: f64, focus: f64) -> Self {
        let s = pn_hyp_focal_sides(64, 64, ecc);
        let (base_f0, l_vt, _, _) = pn_unpack_2to1(s, poly_tone, 80.0, 200.0, 13.5, 20.5, 64);
        let (f3_base, q_factor, _, _) = pn_unpack_2to1(s, poly_timbre, 1750.0, 3150.0, 3.5, 13.5, 64);
        let hf_w = tspline_hyperfocal_weights(0.5, ecc, focus, 0.32);
        let (cf_x, cf_y) = pn_hyp_fwd_confocal(s, poly_tone, ecc, focus);
        let hf_stretch = clamp_f64(1.0 - (ecc - 1.25) * 0.045 + (focus - 1.55) * 0.025, 0.85, 1.18);
        let scale = (16.9 / l_vt) * hf_stretch;
        let q_res = q_factor * clamp_f64(0.92 + 0.14 * (hf_w[1] + hf_w[2]), 0.72, 1.38);
        Self {
            l_vt,
            scale,
            base_f0,
            f3_base,
            q_res,
            cf_x,
            cf_y,
            s,
        }
    }
}

pub fn lf_solve_alpha(oq: f64, ta: f64) -> f64 {
    let open = clamp_f64(oq, 0.38, 0.78);
    let tc = clamp_f64(ta, 0.005, 0.12);
    let rem = (1.0 - open).max(1e-4);
    let e_end = (-clamp_f64(rem / tc, 0.0, 24.0)).exp();
    let tgt = (tc - rem * e_end / (1.0 - e_end).max(1e-4)) / (open * 1.11733172).max(1e-4);
    let mut a = 2.15_f64;
    for _ in 0..5 {
        let ga = (-0.894989358 * a + 1.89587183 + 4.25 * (-a).exp()) / (a * a + 18.0625) - tgt;
        let ah = a + 0.002;
        let dg = ((-0.894989358 * ah + 1.89587183 + 4.25 * (-ah).exp()) / (ah * ah + 18.0625) - tgt - ga) / 0.002;
        let step = clamp_f64(ga / if dg.abs() > 1e-6 { dg } else { -0.05 }, -0.6, 0.6);
        a = clamp_f64(a - step, 0.8, 3.8);
    }
    a
}

#[inline]
pub fn lf_glottal_deriv(phase: f64, oq: f64, ta: f64, alpha: f64) -> f64 {
    let tc = clamp_f64(ta, 0.005, 0.12);
    let a_lf = if alpha == 0.0 { 2.18 } else { alpha };
    if phase < oq {
        let u = phase / oq;
        1.11733172 * (a_lf * (u - 1.0)).exp() * (4.25 * u).sin()
    } else {
        let d = phase - oq;
        let k = 1.0 / tc;
        let e_end = (-clamp_f64(k * (1.0 - oq), 0.0, 24.0)).exp();
        -((-clamp_f64(k * d, 0.0, 24.0)).exp() - e_end) / (1.0 - e_end).max(1e-4)
    }
}

struct BiquadState {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl BiquadState {
    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    fn highpass(sr: f64, freq: f64, q: f64) -> Self {
        let w = 2.0 * PI * freq / sr;
        let c = w.cos();
        let al = w.sin() / (2.0 * q);
        let a0 = 1.0 + al;
        Self {
            b0: (1.0 + c) * 0.5 / a0,
            b1: -(1.0 + c) / a0,
            b2: (1.0 + c) * 0.5 / a0,
            a1: (-2.0 * c) / a0,
            a2: (1.0 - al) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn lowpass(sr: f64, freq: f64, q: f64) -> Self {
        let w = 2.0 * PI * freq / sr;
        let c = w.cos();
        let al = w.sin() / (2.0 * q);
        let a0 = 1.0 + al;
        Self {
            b0: (1.0 - c) * 0.5 / a0,
            b1: (1.0 - c) / a0,
            b2: (1.0 - c) * 0.5 / a0,
            a1: (-2.0 * c) / a0,
            a2: (1.0 - al) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn lowshelf(sr: f64, freq: f64, gain_db: f64) -> Self {
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w = 2.0 * PI * freq / sr;
        let c = w.cos();
        let s2a = a.sqrt() * w.sin() * ((a + 1.0 / a) * (1.0 / std::f64::consts::FRAC_1_SQRT_2 - 1.0) + 2.0).sqrt();
        let a0 = (a + 1.0) + (a - 1.0) * c + s2a;
        Self {
            b0: a * ((a + 1.0) - (a - 1.0) * c + s2a) / a0,
            b1: 2.0 * a * ((a - 1.0) - (a + 1.0) * c) / a0,
            b2: a * ((a + 1.0) - (a - 1.0) * c - s2a) / a0,
            a1: -2.0 * ((a - 1.0) + (a + 1.0) * c) / a0,
            a2: ((a + 1.0) + (a - 1.0) * c - s2a) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn peaking(sr: f64, freq: f64, q: f64, gain_db: f64) -> Self {
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w = 2.0 * PI * freq / sr;
        let c = w.cos();
        let al = w.sin() / (2.0 * q);
        let a0 = 1.0 + al / a;
        Self {
            b0: (1.0 + al * a) / a0,
            b1: (-2.0 * c) / a0,
            b2: (1.0 - al * a) / a0,
            a1: (-2.0 * c) / a0,
            a2: (1.0 - al / a) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }
}

struct KlattVocalState {
    r_y1: [f64; 5],
    r_y2: [f64; 5],
    k_a: [f64; 5],
    k_b: [f64; 5],
    k_c: [f64; 5],
    n_y1: f64,
    n_y2: f64,
    n_a: f64,
    n_b: f64,
    n_c: f64,
    n2_y1: f64,
    n2_y2: f64,
    n2_a: f64,
    n2_b: f64,
    n2_c: f64,
    nz_x1: f64,
    nz_x2: f64,
    nz_y1: f64,
    nz_y2: f64,
    nz_b0: f64,
    nz_b1: f64,
    nz_b2: f64,
    nz_a1: f64,
    nz_a2: f64,
    pf_x1: f64,
    pf_x2: f64,
    pf_y1: f64,
    pf_y2: f64,
    pf_b0: f64,
    pf_b1: f64,
    pf_b2: f64,
    pf_a1: f64,
    pf_a2: f64,
    sh_x1: f64,
    sh_x2: f64,
    sh_y1: f64,
    sh_y2: f64,
    hpc_b0: f64,
    hpc_b1: f64,
    hpc_b2: f64,
    hpc_a1: f64,
    hpc_a2: f64,
    p4_y1: f64,
    p4_y2: f64,
    sg_x1: f64,
    sg_x2: f64,
    sg_y1: f64,
    sg_y2: f64,
    sg_b0: f64,
    sg_b1: f64,
    sg_b2: f64,
    sg_a1: f64,
    sg_a2: f64,
    ch_y1: f64,
    ch_y2: f64,
    ch_a: f64,
    ch_b: f64,
    ch_c: f64,
    ap1_x1: f64,
    ap1_x2: f64,
    ap1_y1: f64,
    ap1_y2: f64,
    ap1_a1: f64,
    ap1_a2: f64,
    ap2_x1: f64,
    ap2_x2: f64,
    ap2_y1: f64,
    ap2_y2: f64,
    ap2_a1: f64,
    ap2_a2: f64,
    fr_y1: f64,
    fr_y2: f64,
    fr_x1: f64,
    fr_x2: f64,
    fr_b0: f64,
    fr_a1: f64,
    fr_a2: f64,
    fr_hi_y1: f64,
    fr_hi_y2: f64,
    fr_hi_x1: f64,
    fr_hi_x2: f64,
    fr_hi_b0: f64,
    fr_hi_a1: f64,
    fr_hi_a2: f64,
    cur_f1: f64,
    cur_f2: f64,
    cur_f3: f64,
}

impl KlattVocalState {
    fn new(sr: f64, vp: &VocalTractParams) -> Self {
        let tau = 2.0 * PI;
        let r_a1 = (-PI * 650.0 / sr).exp();
        let ap1_a1 = -2.0 * r_a1 * (tau * 1350.0 / sr).cos();
        let ap1_a2 = r_a1 * r_a1;
        let r_a2 = (-PI * 900.0 / sr).exp();
        let ap2_a1 = -2.0 * r_a2 * (tau * 2550.0 / sr).cos();
        let ap2_a2 = r_a2 * r_a2;

        let w_sg = tau * clamp_f64(1380.0 * vp.scale, 900.0, sr * 0.44) / sr;
        let al_sg = w_sg.sin() / 4.5;
        let a0_sg = 1.0 + al_sg;
        let sg_b0 = 1.0 / a0_sg;
        let sg_b1 = (-2.0 * w_sg.cos()) / a0_sg;

        let r_ch = (-PI * 110.0 / sr).exp();
        let ch_c = -(r_ch * r_ch);
        let ch_b = 2.0 * r_ch * (tau * clamp_f64(185.0 * vp.scale, 80.0, sr * 0.4) / sr).cos();

        let w_p = tau * clamp_f64(4850.0 * vp.scale, 3200.0, sr * 0.45) / sr;
        let al_p = w_p.sin() / 8.0;
        let a0_p = 1.0 + al_p;
        let pf_b0 = 1.0 / a0_p;
        let pf_b1 = (-2.0 * w_p.cos()) / a0_p;

        let h_a = 10.0_f64.powf(12.0 / 40.0);
        let w_s = tau * clamp_f64(1650.0 * vp.scale, 1100.0, sr * 0.42) / sr;
        let cs_h = w_s.cos();
        let s2a = h_a.sqrt() * w_s.sin() * ((h_a + 1.0 / h_a) * (1.0 / 0.72 - 1.0) + 2.0).sqrt();
        let hpc_a0 = (h_a + 1.0) - (h_a - 1.0) * cs_h + s2a;

        Self {
            r_y1: [0.0; 5],
            r_y2: [0.0; 5],
            k_a: [0.0; 5],
            k_b: [0.0; 5],
            k_c: [0.0; 5],
            n_y1: 0.0,
            n_y2: 0.0,
            n_a: 0.0,
            n_b: 0.0,
            n_c: 0.0,
            n2_y1: 0.0,
            n2_y2: 0.0,
            n2_a: 0.0,
            n2_b: 0.0,
            n2_c: 0.0,
            nz_x1: 0.0,
            nz_x2: 0.0,
            nz_y1: 0.0,
            nz_y2: 0.0,
            nz_b0: 1.0,
            nz_b1: 0.0,
            nz_b2: 0.0,
            nz_a1: 0.0,
            nz_a2: 0.0,
            pf_x1: 0.0,
            pf_x2: 0.0,
            pf_y1: 0.0,
            pf_y2: 0.0,
            pf_b0,
            pf_b1,
            pf_b2: pf_b0,
            pf_a1: pf_b1,
            pf_a2: (1.0 - al_p) / a0_p,
            sh_x1: 0.0,
            sh_x2: 0.0,
            sh_y1: 0.0,
            sh_y2: 0.0,
            hpc_b0: h_a * ((h_a + 1.0) + (h_a - 1.0) * cs_h + s2a) / hpc_a0,
            hpc_b1: -2.0 * h_a * ((h_a - 1.0) + (h_a + 1.0) * cs_h) / hpc_a0,
            hpc_b2: h_a * ((h_a + 1.0) + (h_a - 1.0) * cs_h - s2a) / hpc_a0,
            hpc_a1: 2.0 * ((h_a - 1.0) - (h_a + 1.0) * cs_h) / hpc_a0,
            hpc_a2: ((h_a + 1.0) - (h_a - 1.0) * cs_h - s2a) / hpc_a0,
            p4_y1: 0.0,
            p4_y2: 0.0,
            sg_x1: 0.0,
            sg_x2: 0.0,
            sg_y1: 0.0,
            sg_y2: 0.0,
            sg_b0,
            sg_b1,
            sg_b2: sg_b0,
            sg_a1: sg_b1,
            sg_a2: (1.0 - al_sg) / a0_sg,
            ch_y1: 0.0,
            ch_y2: 0.0,
            ch_a: 1.0 - ch_b - ch_c,
            ch_b,
            ch_c,
            ap1_x1: 0.0,
            ap1_x2: 0.0,
            ap1_y1: 0.0,
            ap1_y2: 0.0,
            ap1_a1,
            ap1_a2,
            ap2_x1: 0.0,
            ap2_x2: 0.0,
            ap2_y1: 0.0,
            ap2_y2: 0.0,
            ap2_a1,
            ap2_a2,
            fr_y1: 0.0,
            fr_y2: 0.0,
            fr_x1: 0.0,
            fr_x2: 0.0,
            fr_b0: 0.0,
            fr_a1: 0.0,
            fr_a2: 0.0,
            fr_hi_y1: 0.0,
            fr_hi_y2: 0.0,
            fr_hi_x1: 0.0,
            fr_hi_x2: 0.0,
            fr_hi_b0: 0.0,
            fr_hi_a1: 0.0,
            fr_hi_a2: 0.0,
            cur_f1: 500.0,
            cur_f2: 1400.0,
            cur_f3: vp.f3_base,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_frame_formants(
        &mut self,
        sr: f64,
        vp: &VocalTractParams,
        p: &SpeechSeg,
        ac: &[f64; 9],
        vow_code: i64,
        p_idx: usize,
        u_loc: f64,
        closure_atten: f64,
        asp_gate: f64,
        burst_ex: f64,
        q_mul: f64,
    ) {
        let tau = 2.0 * PI;
        let (f1_dec, f2_dec, _, _) = pn_unpack_2to1(vp.s, vow_code, 240.0, 840.0, 700.0, 2350.0, 64);
        let glide = smoothstep_f64(0.2, 0.92, u_loc);
        let fm_sm1 = 1.0 - (-32.0 / (sr * if closure_atten < 0.4 { 0.0025 } else { 0.0085 })).exp();
        let fm_sm2 = 1.0 - (-32.0 / (sr * if closure_atten < 0.4 { 0.0025 } else { 0.0115 })).exp();
        let mut f1_tgt = if p_idx == 11 && ac[3] > 0.0 && u_loc < ac[3] {
            225.0
        } else {
            mix_f64(f1_dec, ac[1], glide)
        };
        let mut f2_tgt = mix_f64(f2_dec, ac[2], glide);
        let mut f3_tgt = mix_f64(p.f3, ac[7], glide);
        if ac[3] == 0.0 && p_idx + 1 < SPEECH_TIMELINE.len() {
            let co = smoothstep_f64(0.84, 1.0, u_loc) * 0.35;
            let pn = &SPEECH_TIMELINE[p_idx + 1];
            f1_tgt = mix_f64(f1_tgt, pn.f1, co);
            f2_tgt = mix_f64(f2_tgt, pn.f2, co);
            f3_tgt = mix_f64(f3_tgt, pn.f3, co);
        }
        self.cur_f1 += (f1_tgt * vp.scale - self.cur_f1) * fm_sm1;
        self.cur_f2 += (f2_tgt * vp.scale - self.cur_f2) * fm_sm2;
        self.cur_f3 += (f3_tgt * (vp.f3_base / 2520.0) * vp.scale - self.cur_f3) * fm_sm2;
        let cur_f4 = (3500.0 - 200.0 * p.pucker + 110.0 * p.wide) * vp.scale;
        let cur_f5 = (4380.0 - 160.0 * p.pucker) * vp.scale;
        let b0 = clamp_f64((46.0 + 7500.0 / self.cur_f1.max(220.0) + 0.042 * self.cur_f1 + 110.0 * asp_gate) * q_mul, 56.0, 240.0);
        let b1 = clamp_f64((54.0 + 0.02 * self.cur_f2 + 65.0 * asp_gate) * q_mul, 62.0, 240.0);
        let b2 = clamp_f64((92.0 + 0.015 * self.cur_f3 + 55.0 * asp_gate) * q_mul, 95.0, 290.0);
        let ffs = [self.cur_f1, self.cur_f2, self.cur_f3, cur_f4, cur_f5];
        let bws = [b0, b1, b2, 175.0, 250.0];
        for m in 0..5 {
            let r = (-PI * bws[m] / sr).exp();
            let c = -(r * r);
            let b = 2.0 * r * (tau * clamp_f64(ffs[m], 60.0, sr * 0.44) / sr).cos();
            self.k_c[m] = c;
            self.k_b[m] = b;
            self.k_a[m] = 1.0 - b - c;
        }
        let rn = (-PI * 85.0 / sr).exp();
        self.n_c = -(rn * rn);
        self.n_b = 2.0 * rn * (tau * 265.0 / sr).cos();
        self.n_a = 1.0 - self.n_b - self.n_c;
        let fn2 = (if p_idx >= 33 { 1480.0 } else { 1120.0 }) * vp.scale;
        let rn2 = (-PI * 155.0 / sr).exp();
        self.n2_c = -(rn2 * rn2);
        self.n2_b = 2.0 * rn2 * (tau * clamp_f64(fn2, 200.0, sr * 0.44) / sr).cos();
        self.n2_a = 1.0 - self.n2_b - self.n2_c;

        let w_n = tau * clamp_f64((if p_idx >= 33 { 1650.0 } else { 1050.0 }) * vp.scale, 200.0, sr * 0.44) / sr;
        let c_n = w_n.cos();
        let al_n = w_n.sin() / 6.0;
        let a0_n = 1.0 + al_n;
        self.nz_b0 = 1.0 / a0_n;
        self.nz_b1 = (-2.0 * c_n) / a0_n;
        self.nz_b2 = self.nz_b0;
        self.nz_a1 = self.nz_b1;
        self.nz_a2 = (1.0 - al_n) / a0_n;

        let active_fric_hz = if burst_ex > 0.02 && ac[4] > 0.0 { ac[4] } else { ac[6] };
        let cons_q = ac[8];
        let fr_f = clamp_f64(active_fric_hz * vp.scale, 850.0, sr * 0.44);
        let w0 = tau * fr_f / sr;
        let al = w0.sin() / cons_q;
        let a0 = 1.0 + al;
        self.fr_b0 = al / a0;
        self.fr_a1 = (-2.0 * w0.cos()) / a0;
        self.fr_a2 = (1.0 - al) / a0;

        let fr_hi_f = clamp_f64(active_fric_hz * if active_fric_hz > 4000.0 { 1.38 } else { 1.55 } * vp.scale, 1800.0, sr * 0.45);
        let w_hi = tau * fr_hi_f / sr;
        let al_h = w_hi.sin() / (cons_q * 0.85).max(1.0);
        let a0_h = 1.0 + al_h;
        self.fr_hi_b0 = al_h / a0_h;
        self.fr_hi_a1 = (-2.0 * w_hi.cos()) / a0_h;
        self.fr_hi_a2 = (1.0 - al_h) / a0_h;
    }

    #[inline]
    fn step_tract(
        &mut self,
        glottal_exc: f64,
        ap2: f64,
        asp_hi: f64,
        env_amp_v: f64,
        env_nas: f64,
        env_atten: f64,
        fr_raw: f64,
    ) -> (f64, f64) {
        let mut sig = glottal_exc;
        if env_nas > 0.01 {
            let z_out = self.nz_b0 * sig + self.nz_b1 * self.nz_x1 + self.nz_b2 * self.nz_x2
                - self.nz_a1 * self.nz_y1 - self.nz_a2 * self.nz_y2;
            self.nz_x2 = self.nz_x1;
            self.nz_x1 = sig;
            self.nz_y2 = self.nz_y1;
            self.nz_y1 = z_out;
            sig = mix_f64(sig, z_out, env_nas);
        } else {
            self.nz_x2 = self.nz_x1;
            self.nz_x1 = sig;
            self.nz_y2 = self.nz_y1;
            self.nz_y1 = sig;
        }
        for m in 0..5 {
            let y0 = self.k_a[m] * sig + self.k_b[m] * self.r_y1[m] + self.k_c[m] * self.r_y2[m];
            self.r_y2[m] = self.r_y1[m];
            self.r_y1[m] = y0;
            sig = y0;
        }
        let hpc_out = self.hpc_b0 * sig + self.hpc_b1 * self.sh_x1 + self.hpc_b2 * self.sh_x2
            - self.hpc_a1 * self.sh_y1 - self.hpc_a2 * self.sh_y2;
        self.sh_x2 = self.sh_x1;
        self.sh_x1 = sig;
        self.sh_y2 = self.sh_y1;
        self.sh_y1 = hpc_out;
        let y4 = self.k_a[3] * (ap2 * 0.16 + asp_hi * 0.35) + self.k_b[3] * self.p4_y1 + self.k_c[3] * self.p4_y2;
        self.p4_y2 = self.p4_y1;
        self.p4_y1 = y4;
        let ch_y = self.ch_a * ap2 + self.ch_b * self.ch_y1 + self.ch_c * self.ch_y2;
        self.ch_y2 = self.ch_y1;
        self.ch_y1 = ch_y;
        sig = hpc_out + y4 * 0.24 * env_amp_v + ch_y * 0.16 * env_amp_v;
        let pf_out = self.pf_b0 * sig + self.pf_b1 * self.pf_x1 + self.pf_b2 * self.pf_x2
            - self.pf_a1 * self.pf_y1 - self.pf_a2 * self.pf_y2;
        self.pf_x2 = self.pf_x1;
        self.pf_x1 = sig;
        self.pf_y2 = self.pf_y1;
        self.pf_y1 = pf_out;
        sig = pf_out * env_atten * (1.0 - 0.62 * env_nas);
        if env_nas > 0.01 {
            let ny = self.n_a * glottal_exc + self.n_b * self.n_y1 + self.n_c * self.n_y2;
            self.n_y2 = self.n_y1;
            self.n_y1 = ny;
            let ny2 = self.n2_a * glottal_exc + self.n2_b * self.n2_y1 + self.n2_c * self.n2_y2;
            self.n2_y2 = self.n2_y1;
            self.n2_y1 = ny2;
            sig += (ny * 0.92 + ny2 * 0.26) * env_nas;
        }
        let f_out = self.fr_b0 * (fr_raw - self.fr_x2) - self.fr_a1 * self.fr_y1 - self.fr_a2 * self.fr_y2;
        self.fr_x2 = self.fr_x1;
        self.fr_x1 = fr_raw;
        self.fr_y2 = self.fr_y1;
        self.fr_y1 = f_out;
        let f_hi_out = self.fr_hi_b0 * (fr_raw - self.fr_hi_x2) - self.fr_hi_a1 * self.fr_hi_y1 - self.fr_hi_a2 * self.fr_hi_y2;
        self.fr_hi_x2 = self.fr_hi_x1;
        self.fr_hi_x1 = fr_raw;
        self.fr_hi_y2 = self.fr_hi_y1;
        self.fr_hi_y1 = f_hi_out;
        (sig, f_out * 0.42 + f_hi_out * 0.32)
    }
}

fn encode_pcm16_wav_mono(pcm: &[f64], peak: f64, sr: f64, sr_u32: u32, room_amt: f64) -> Vec<u8> {
    let total_samples = pcm.len();
    let tau = 2.0 * PI;
    let room_lp_alpha = 1.0 - (-tau * 2100.0 / sr).exp();
    let d1 = (0.0048 * sr).floor() as usize;
    let d2 = (0.0097 * sr).floor() as usize;
    let d3 = (0.0163 * sr).floor() as usize;
    let d4 = (0.0238 * sr).floor() as usize;

    let norm = 0.9 / peak.max(0.2);
    let att_a = 1.0 - (-1.0 / (sr * 0.015)).exp();
    let rel_a = 1.0 - (-1.0 / (sr * 0.08)).exp();
    let mut env_rms = 0.0_f64;
    let mut room_lp = 0.0_f64;

    let mut eq_hp = BiquadState::highpass(sr, 72.0, std::f64::consts::FRAC_1_SQRT_2);
    let mut eq_warmth = BiquadState::lowshelf(sr, 155.0, 1.2);
    let mut eq_debox = BiquadState::peaking(sr, 360.0, 1.0, -1.5);
    let mut eq_pres = BiquadState::peaking(sr, 2700.0, 1.0, 1.8);
    let mut eq_lp = BiquadState::lowpass(sr, 8200.0, std::f64::consts::FRAC_1_SQRT_2);

    let data_bytes = (total_samples * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sr_u32.to_le_bytes());
    wav.extend_from_slice(&(sr_u32 * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());

    for i in 0..total_samples {
        let x0 = pcm[i] * norm;
        let ab_x = x0.abs();
        env_rms += (ab_x - env_rms) * if ab_x > env_rms { att_a } else { rel_a };
        let comp_g = if env_rms > 0.22 {
            (0.22 / env_rms).powf(1.0 - 1.0 / 2.2)
        } else {
            1.0
        };
        let mut refl = 0.0_f64;
        if i > d1 { refl += pcm[i - d1] * 0.42; }
        if i > d2 { refl -= pcm[i - d2] * 0.34; }
        if i > d3 { refl += pcm[i - d3] * 0.26; }
        if i > d4 { refl -= pcm[i - d4] * 0.18; }
        room_lp += (refl - room_lp) * room_lp_alpha;
        let drv = x0 * comp_g + room_lp * room_amt * norm;
        let a_drv = drv.abs();
        let sat = if a_drv > 0.85 {
            drv.signum() * (0.85 + 0.14 * ((a_drv - 0.85) / 0.14).tanh())
        } else {
            drv
        };
        let mut y = eq_hp.step(sat);
        y = eq_warmth.step(y);
        y = eq_debox.step(y);
        y = eq_pres.step(y);
        y = eq_lp.step(y);
        let s16 = (clamp_f64(y, -0.99, 0.99) * 32767.0).round() as i16;
        wav.extend_from_slice(&s16.to_le_bytes());
    }
    wav
}

pub fn synth_klatt_lf_wav(
    poly_tone: i64,
    poly_timbre: i64,
    ecc: f64,
    focus: f64,
    head_mat: i32,
) -> (Vec<u8>, Vec<f32>) {
    let vp = VocalTractParams::from_poly(poly_tone, poly_timbre, ecc, focus);
    let sr = 44_100.0_f64;
    let total_samples = ((SPEECH_DUR + 0.14) * sr).ceil() as usize;
    let mut pcm = vec![0.0_f64; total_samples];
    let sync_frames = ((SPEECH_DUR + 0.14) * 60.0).ceil() as usize + 2;
    let mut sync_env = vec![0.0_f32; sync_frames];

    let mut phoneme_vow = [0_i64; 35];
    for (idx, seg) in SPEECH_TIMELINE.iter().enumerate() {
        phoneme_vow[idx] = pn_pack_2to1(vp.s, seg.f1, seg.f2, 240.0, 840.0, 700.0, 2350.0, 64);
    }

    let q_mul = clamp_f64(7.5 / vp.q_res.max(3.0), 0.55, 1.65);
    let oq_base = clamp_f64(0.59 + (focus - 1.55) * 0.035 - (vp.q_res - 7.5) * 0.012, 0.48, 0.68);
    let mut ks = KlattVocalState::new(sr, &vp);

    let (mut asp_hi_lp, mut env_atten, mut env_amp_v, mut env_fric, mut env_nas) = (0.0_f64, 1.0, 0.0, 0.0, 0.0);
    let (mut f0_cyc_jit, mut amp_cyc_shim, mut phase, mut lf_alpha, mut tilt_y) = (0.0_f64, 0.0, 0.0, 2.18, 0.0);
    let (mut asp_lp, mut asp_hp, mut dc_x, mut dc_y, mut p_rad, mut cyc_parity) = (0.0_f64, 0.0, 0.0, 0.0, 0.0, 1.0_f64);

    let tau = 2.0 * PI;
    let asp_lp_a = 1.0 - (-tau * 4600.0 / sr).exp();
    let asp_hp_a = 1.0 - (-tau * 450.0 / sr).exp();
    let asp_hi_lp_a = 1.0 - (-tau * 1950.0 / sr).exp();
    let env_a = 1.0 - (-1.0 / (sr * 0.0025)).exp();

    let mut rng: u32 = 0x517C_C1B7u32 ^ ((poly_tone as u32).wrapping_mul(131).wrapping_add((poly_timbre as u32).wrapping_mul(17)));
    let mut next_rand = || -> f64 {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((rng as f64) / 4_294_967_296.0) * 2.0 - 1.0
    };

    let mut p_idx = 0usize;
    let mut peak = 1e-4_f64;

    for (i, pcm_slot) in pcm.iter_mut().enumerate() {
        let t = (i as f64) / sr;
        while p_idx + 1 < SPEECH_TIMELINE.len() && t >= SPEECH_TIMELINE[p_idx].t0 + SPEECH_TIMELINE[p_idx].dur {
            p_idx += 1;
        }
        let p = &SPEECH_TIMELINE[p_idx];
        let ac = &PHONEME_ACOUSTICS[p_idx];
        let u_loc = clamp_f64((t - p.t0) / p.dur.max(0.02), 0.0, 1.0);
        let u_next = if p_idx + 1 < SPEECH_TIMELINE.len() { SPEECH_TIMELINE[p_idx + 1].f0_mul } else { p.f0_mul };
        let prev_unv = p_idx > 0 && SPEECH_TIMELINE[p_idx - 1].amp_v < 0.1 && p.amp_v > 0.5;
        let f0_pert = if prev_unv { 1.0 + 0.042 * (1.0 - smoothstep_f64(0.0, 0.35, u_loc)) } else { 1.0 };
        let decl = 1.04 - 0.14 * smoothstep_f64(0.15, 0.98, t / SPEECH_DUR);
        let f0_target = vp.base_f0 * decl * f0_pert * mix_f64(p.f0_mul, u_next, smoothstep_f64(0.55, 1.0, u_loc));
        phase += f0_target * (1.0 + f0_cyc_jit + 0.0018 * (tau * 1.7 * t).sin() + 0.0014 * (tau * 4.1 * t + 1.1).sin()) / sr;
        if phase >= 1.0 {
            phase %= 1.0;
            cyc_parity = -cyc_parity;
            let end_fry = smoothstep_f64(0.88, 1.0, t / SPEECH_DUR);
            f0_cyc_jit = f0_cyc_jit * 0.45 + next_rand() * (0.0042 + 0.005 * end_fry);
            amp_cyc_shim = amp_cyc_shim * 0.4 + next_rand() * 0.018 + 0.045 * end_fry * cyc_parity;
        }
        let atk = smoothstep_f64(0.0, 0.14, u_loc);
        let rel = 1.0 - smoothstep_f64(0.86, 1.0, u_loc);
        let mut amp_v = p.amp_v * (0.84 + 0.16 * atk) * (0.86 + 0.14 * rel);
        let mut burst_ex = 0.0_f64;
        let mut closure_atten = 1.0_f64;
        let mut fric_mul = p.amp_fric;
        let mut asp_gate = p.amp_asp;
        if p_idx == 3 && u_loc > 0.12 { closure_atten = 0.01; }
        if p_idx == 6 { amp_v *= smoothstep_f64(0.0, 0.18, u_loc); }
        if p_idx == 28 && u_loc < 0.2 {
            fric_mul *= smoothstep_f64(0.12, 0.26, u_loc);
            closure_atten = 0.01;
        }
        if ac[3] > 0.0 {
            if u_loc < ac[3] {
                fric_mul = 0.0;
                asp_gate = 0.0;
                if p_idx == 11 {
                    closure_atten = 0.42;
                    amp_v = 0.34;
                } else {
                    closure_atten = 0.0;
                    amp_v = 0.0;
                }
            } else {
                let bt = t - (p.t0 + ac[3] * p.dur);
                if (0.0..0.022).contains(&bt) {
                    burst_ex = ac[5] * (-bt / 0.0065).exp();
                }
                let vot_tau = match p_idx { 26 => 0.036, 18 | 23 => 0.028, 29 => 0.010, _ => 0.014 };
                let vot_amp = match p_idx { 26 => 0.92, 18 | 23 => 0.72, 29 => 0.18, _ => 0.20 };
                asp_gate += (-bt.max(0.0) / vot_tau).exp() * vot_amp;
            }
        } else if amp_v == 0.0 && fric_mul > 0.25 {
            closure_atten = 0.02;
        }

        let onset_breath = if prev_unv { 1.0 - smoothstep_f64(0.0, 0.28, u_loc) } else { 0.0 };
        let end_rel = smoothstep_f64(0.84, 1.0, t / SPEECH_DUR);
        let oq_loc = clamp_f64(oq_base + 0.05 * asp_gate + 0.04 * ac[0] + 0.05 * onset_breath + 0.06 * end_rel, 0.46, 0.70);
        let ta_loc = clamp_f64(0.017 + 0.02 * asp_gate + 0.01 * ac[0] + 0.014 * onset_breath + 0.018 * end_rel, 0.01, 0.065);
        if (i & 31) == 0 {
            lf_alpha = lf_solve_alpha(oq_loc, ta_loc);
        }
        let tilt_cut = clamp_f64(4600.0 + (vp.q_res - 7.5) * 160.0 + amp_v * 400.0 - asp_gate * 900.0 - end_rel * 800.0, 2600.0, 5800.0);
        let glot = lf_glottal_deriv(phase, oq_loc, ta_loc, lf_alpha);
        tilt_y += (glot - tilt_y) * (1.0 - (-tau * tilt_cut / sr).exp());
        let ap1 = ks.ap1_a2 * tilt_y + ks.ap1_a1 * ks.ap1_x1 + ks.ap1_x2 - ks.ap1_a1 * ks.ap1_y1 - ks.ap1_a2 * ks.ap1_y2;
        ks.ap1_x2 = ks.ap1_x1;
        ks.ap1_x1 = tilt_y;
        ks.ap1_y2 = ks.ap1_y1;
        ks.ap1_y1 = ap1;
        let ap2 = ks.ap2_a2 * ap1 + ks.ap2_a1 * ks.ap2_x1 + ks.ap2_x2 - ks.ap2_a1 * ks.ap2_y1 - ks.ap2_a2 * ks.ap2_y2;
        ks.ap2_x2 = ks.ap2_x1;
        ks.ap2_x1 = ap1;
        ks.ap2_y2 = ks.ap2_y1;
        ks.ap2_y1 = ap2;
        let sg_out = ks.sg_b0 * ap2 + ks.sg_b1 * ks.sg_x1 + ks.sg_b2 * ks.sg_x2 - ks.sg_a1 * ks.sg_y1 - ks.sg_a2 * ks.sg_y2;
        ks.sg_x2 = ks.sg_x1;
        ks.sg_x1 = ap2;
        ks.sg_y2 = ks.sg_y1;
        ks.sg_y1 = sg_out;
        let glot_sg = ap2 + (sg_out - ap2) * if phase < oq_loc { 0.2 } else { 0.05 };
        let asp_open = if phase < oq_loc { 1.0 } else { 0.22 };
        let raw_asp = next_rand();
        let u_open = phase / oq_loc.max(0.1);
        asp_lp += (raw_asp - asp_lp) * asp_lp_a;
        asp_hp += (asp_lp - asp_hp) * asp_hp_a;
        asp_hi_lp += (raw_asp - asp_hi_lp) * asp_hi_lp_a;
        if p_idx == 34 {
            fric_mul *= (0.75 + 0.25 * asp_open) * rel;
            amp_v *= rel;
        }
        env_atten += (closure_atten - env_atten) * env_a;
        env_amp_v += (amp_v - env_amp_v) * env_a;
        env_fric += (fric_mul - env_fric) * env_a;
        env_nas += (ac[0] - env_nas) * env_a;
        let asp_hi = (raw_asp - asp_hi_lp)
            * if phase < oq_loc { (PI * clamp_f64(u_open, 0.0, 1.0)).sin().powf(1.4) } else { 0.1 }
            * env_amp_v;
        let asp_noise = (asp_lp - asp_hp) * (0.048 * env_amp_v * asp_open + 0.72 * asp_gate);
        let glottal_exc = glot_sg * env_amp_v * (1.0 + amp_cyc_shim) + asp_noise + asp_hi * 0.045 * env_amp_v + burst_ex * 0.18 * next_rand();

        if (i & 31) == 0 {
            ks.update_frame_formants(sr, &vp, p, ac, phoneme_vow[p_idx], p_idx, u_loc, closure_atten, asp_gate, burst_ex, q_mul);
        }

        let voiced_mod = if p_idx == 14 || (p_idx == 34 && u_loc >= 0.35) { 0.45 + 0.55 * asp_open } else { 1.0 };
        let fr_raw = next_rand() * (env_fric * 0.42 * voiced_mod + burst_ex * 0.78);
        let (sig, fric_out) = ks.step_tract(glottal_exc, ap2, asp_hi, env_amp_v, env_nas, env_atten, fr_raw);
        let raw_out = sig + fric_out;
        dc_y = raw_out - dc_x + 0.996 * dc_y;
        dc_x = raw_out;
        let rad = dc_y - 0.88 * p_rad;
        p_rad = dc_y;
        *pcm_slot = rad;
        if rad.abs() > peak {
            peak = rad.abs();
        }
        let sf = (t * 60.0).floor().clamp(0.0, (sync_frames - 1) as f64) as usize;
        sync_env[sf] = sync_env[sf].max((sig.abs() + (fric_out * 1.6).abs()) as f32);
    }

    let room_amt = if head_mat == 3 { 0.085 } else { 0.038 };
    let wav = encode_pcm16_wav_mono(&pcm, peak, sr, 44_100_u32, room_amt);

    let env_peak = sync_env.iter().copied().fold(1e-4_f32, f32::max);
    for v in &mut sync_env {
        *v = (*v / env_peak).clamp(0.0, 1.0);
    }
    (wav, sync_env)
}

pub struct SpeechRig {
    pub speaking: bool,
    pub speech_elapsed: f64,
    pub speech_count: u64,
    pub viseme: &'static str,
    pub cur_sync_env: Vec<f32>,
    pub val: [f64; 11],
    pub vel: [f64; 11],
    pub tgt: [f64; 11],
    pub blink_timer: f64,
    pub blink_phase: f64,
    pub speech_uniform: [f32; 4],
    pub express_uniform: [f32; 4],
    pub head_pose_uniform: [f32; 3],
    pub lip_aux_uniform: [f32; 4],
}

impl Default for SpeechRig {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeechRig {
    pub fn new() -> Self {
        Self {
            speaking: false,
            speech_elapsed: 0.0,
            speech_count: 0,
            viseme: "rest",
            cur_sync_env: Vec::new(),
            val: [0.0; 11],
            vel: [0.0; 11],
            tgt: [0.0; 11],
            blink_timer: 2.6,
            blink_phase: 0.0,
            speech_uniform: [0.0; 4],
            express_uniform: [0.0; 4],
            head_pose_uniform: [0.0; 3],
            lip_aux_uniform: [0.0; 4],
        }
    }

    pub fn trigger(&mut self, sync_env: Vec<f32>) {
        self.speaking = true;
        self.speech_elapsed = 0.0;
        self.speech_count += 1;
        self.blink_phase = 0.001;
        self.cur_sync_env = sync_env;
    }

    pub fn stop(&mut self) {
        self.speaking = false;
        self.viseme = "rest";
        self.vel = [0.0; 11];
    }

    pub fn step(&mut self, dt: f64, t_now: f64) {
        self.blink_timer -= dt;
        if self.blink_timer <= 0.0 {
            self.blink_phase = 0.001;
            self.blink_timer = 3.1 + (t_now * 1.7 + self.speech_count as f64).sin() * 1.1 + 1.1;
        }
        let mut blink_val = 0.0_f64;
        if self.blink_phase > 0.0 {
            self.blink_phase += dt * 5.8;
            if self.blink_phase >= 1.0 {
                self.blink_phase = 0.0;
            } else {
                blink_val = (self.blink_phase * PI).sin();
            }
        }

        let mut energy = 0.0_f64;
        if self.speaking {
            self.speech_elapsed += dt;
            let el = self.speech_elapsed;
            if el >= SPEECH_DUR {
                self.speaking = false;
                self.viseme = "rest";
            } else {
                let t_look = (el + 0.032).min(SPEECH_DUR - 0.001);
                let mut p_idx = SPEECH_TIMELINE.len() - 1;
                for (i, p) in SPEECH_TIMELINE.iter().enumerate() {
                    if t_look >= p.t0 && t_look < p.t0 + p.dur {
                        p_idx = i;
                        break;
                    }
                }
                let cur = &SPEECH_TIMELINE[p_idx];
                let nxt = if p_idx + 1 < SPEECH_TIMELINE.len() { &SPEECH_TIMELINE[p_idx + 1] } else { cur };
                let u_loc = clamp_f64((t_look - cur.t0) / cur.dur.max(0.01), 0.0, 1.0);
                let blend = smoothstep_f64(0.72, 1.0, u_loc);
                let live_env = if !self.cur_sync_env.is_empty() {
                    let sf = ((el * 60.0).floor() as isize).clamp(0, self.cur_sync_env.len() as isize - 1) as usize;
                    self.cur_sync_env[sf] as f64
                } else {
                    1.0
                };
                let jaw_target = mix_f64(cur.jaw, nxt.jaw, blend) * (0.76 + 0.30 * live_env);
                self.viseme = cur.vis;
                self.tgt[0] = clamp_f64(jaw_target, 0.0, 1.0);
                self.tgt[1] = mix_f64(cur.pucker, nxt.pucker, blend);
                self.tgt[2] = mix_f64(cur.wide, nxt.wide, blend);
                self.tgt[3] = mix_f64(cur.close, nxt.close, blend);
                self.tgt[4] = mix_f64(cur.tongue, nxt.tongue, blend);
                self.tgt[5] = mix_f64(cur.brow, nxt.brow, blend);
                self.tgt[6] = self.tgt[5] * 0.065 + (el * 3.8).sin() * 0.015;
                let labio_tuck = mix_f64(if cur.vis == "f" { 0.94 } else { 0.0 }, if nxt.vis == "f" { 0.94 } else { 0.0 }, blend);
                self.tgt[7] = labio_tuck;
                self.tgt[8] = clamp_f64(self.tgt[1] * 0.92 + if cur.vis == "w" { 0.18 } else { 0.0 }, 0.0, 1.0);
                self.tgt[9] = clamp_f64(self.tgt[2] * 0.65 + self.tgt[0] * 0.35, 0.0, 1.0);
                self.tgt[10] = clamp_f64(self.tgt[2] * 0.78 + self.tgt[5] * 0.22, 0.0, 1.0);
                energy = clamp_f64((cur.amp_v + cur.amp_fric * 0.5).max(live_env * 0.9), 0.0, 1.0);
            }
        }
        if !self.speaking {
            self.tgt = [0.0; 11];
        }
        for i in 0..11 {
            let wn = if (1..=3).contains(&i) || i == 7 || i == 8 {
                38.0
            } else if i == 4 || i >= 9 {
                32.0
            } else if i == 0 {
                26.0
            } else {
                11.0
            };
            let dx = self.val[i] - self.tgt[i];
            let c2 = self.vel[i] + wn * dx;
            let e = (-wn * dt).exp();
            let next_dx = (dx + c2 * dt) * e;
            self.val[i] = self.tgt[i] + next_dx;
            self.vel[i] = (c2 - wn * next_dx) * e;
        }
        for k in 0..4 {
            self.speech_uniform[k] = clamp_f64(self.val[k], 0.0, 1.0) as f32;
            self.lip_aux_uniform[k] = clamp_f64(self.val[7 + k], 0.0, 1.0) as f32;
        }
        self.express_uniform[0] = clamp_f64(self.val[5], 0.0, 1.0) as f32;
        self.express_uniform[1] = blink_val as f32;
        self.express_uniform[2] = clamp_f64(self.val[4], 0.0, 1.0) as f32;
        self.express_uniform[3] = clamp_f64(energy, 0.0, 1.0) as f32;
        let speak_mul = if self.speaking { 1.0 } else { 0.0 };
        self.head_pose_uniform[0] = ((t_now * 1.15).sin() * 0.012 + self.val[6] * speak_mul) as f32;
        self.head_pose_uniform[1] = ((t_now * 0.55).sin() * 0.018 + (t_now * 2.1).sin() * 0.032 * speak_mul) as f32;
        self.head_pose_uniform[2] = ((t_now * 0.85).cos() * 0.010 + (t_now * 1.7).sin() * 0.024 * speak_mul) as f32;
    }
}
