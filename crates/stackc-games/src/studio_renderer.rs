//! Head & Teapot Studio state, camera math, Win32 FFI, CPU PBR Z-buffer fallback & HUD overlay.

#![allow(non_snake_case, non_camel_case_types, dead_code, clashing_extern_declarations)]

use std::sync::mpsc::{self, Receiver, Sender};

use stackc::engine_facade::hyperfocal::{
    clamp_f64, compute_pou_error, hf_aerial_perspective_fast_f32, hf_asinh_fast_f32,
    hf_hair_marschner_lobe, hf_macro_relief_f32, hf_z_encode_f32, mix_f64, pn_enc,
    pn_hyp_focal_sides, pn_pack_2to1, pn_unpack_2to1, MeshData,
};
use stackc::hf_voice_audio::{synth_klatt_lf_wav, SpeechRig, SPEECH_PHRASE, SPEECH_TIMELINE};
use crate::studio_meshes::{build_head_mesh, build_teapot_mesh};
use stackc::win_gdi_hud::{draw_text_rgba, fill_rect_rgba, stroke_rect_rgba};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    Head,
    Teapot,
}

impl ModelKind {
    pub fn tag(self) -> &'static str {
        match self {
            ModelKind::Head => "head",
            ModelKind::Teapot => "teapot",
        }
    }
}

pub struct LightRig {
    pub name: &'static str,
    pub az: f64,
    pub el: f64,
    pub key_c: [f32; 3],
    pub fill_c: [f32; 3],
    pub rim_c: [f32; 3],
    pub amb: f32,
}

pub const RIGS: [LightRig; 4] = [
    LightRig {
        name: "Rembrandt",
        az: 38.0,
        el: 36.0,
        key_c: [1.55, 1.44, 1.32],
        fill_c: [0.44, 0.62, 0.92],
        rim_c: [1.15, 0.96, 0.78],
        amb: 1.0,
    },
    LightRig {
        name: "Golden Sun",
        az: -52.0,
        el: 22.0,
        key_c: [1.75, 1.24, 0.82],
        fill_c: [0.36, 0.56, 0.88],
        rim_c: [1.35, 1.05, 0.68],
        amb: 0.95,
    },
    LightRig {
        name: "Gallery Soft",
        az: 16.0,
        el: 48.0,
        key_c: [1.38, 1.40, 1.44],
        fill_c: [0.68, 0.78, 0.94],
        rim_c: [0.95, 1.05, 1.22],
        amb: 1.15,
    },
    LightRig {
        name: "Noir Chiaroscuro",
        az: 68.0,
        el: 26.0,
        key_c: [1.85, 1.68, 1.48],
        fill_c: [0.16, 0.24, 0.42],
        rim_c: [1.35, 1.22, 1.10],
        amb: 0.52,
    },
];

pub const HEAD_PRESETS: [&str; 4] = ["Warm Ivory", "Sunlit Olive", "Deep Umber", "Carrara Marble"];
pub const TEAPOT_PRESETS: [&str; 4] = [
    "Royal Porcelain",
    "Hammered Copper",
    "Kyoto Celadon",
    "Cast-Iron Tetsubin",
];

pub struct StudioState {
    pub model: ModelKind,
    pub ecc: f64,
    pub focus: f64,
    pub rig: usize,
    pub head_mat: usize,
    pub pot_mat: usize,
    pub subdiv: i32,
    pub wire: bool,
    pub turn: bool,
    pub aux: bool,
    pub hidden_hud: bool,
    pub poly_tone: i64,
    pub poly_timbre: i64,
    pub poly_s: i64,
    pub poly_nhf: i64,
    pub poly_rt_err: i64,
    pub key_az: f64,
    pub key_el: f64,
    pub yaw: f64,
    pub pitch: f64,
    pub zoom: f64,
    pub target_yaw: f64,
    pub target_pitch: f64,
    pub target_zoom: f64,
    pub cam_target_y: Option<f64>,
    pub mouse_x: f64,
    pub mouse_y: f64,
    pub mouse_smooth_x: f64,
    pub mouse_smooth_y: f64,
    pub time: f64,
    pub fps: f64,
    pub tris: usize,
    pub pou_err: f64,
    pub renderer_label: &'static str,
    pub dirty_mesh: bool,
    pub hud_dirty: bool,
    pub speech: SpeechRig,
    pub active_wav: Vec<u8>,
    pub wav_cache: Vec<(String, (Vec<u8>, Vec<f32>))>,
    pub audio_tx: Sender<(String, Vec<u8>, Vec<f32>, bool)>,
    pub audio_rx: Receiver<(String, Vec<u8>, Vec<f32>, bool)>,
    pub pending_audio_key: Option<String>,
}

impl StudioState {
    pub fn new(model: ModelKind, subdiv: i32) -> Self {
        let (audio_tx, audio_rx) = mpsc::channel();
        let mut s = Self {
            model,
            ecc: 1.25,
            focus: 1.55,
            rig: 0,
            head_mat: 0,
            pot_mat: 0,
            subdiv: subdiv.clamp(0, 2),
            wire: false,
            turn: true,
            aux: true,
            hidden_hud: false,
            poly_tone: 1569,
            poly_timbre: 2376,
            poly_s: 4,
            poly_nhf: 2674,
            poly_rt_err: 0,
            key_az: RIGS[0].az,
            key_el: RIGS[0].el,
            yaw: if model == ModelKind::Head { 0.16 } else { 0.42 },
            pitch: if model == ModelKind::Head { 0.08 } else { 0.22 },
            zoom: if model == ModelKind::Head { 8.25 } else { 4.55 },
            target_yaw: if model == ModelKind::Head { 0.16 } else { 0.42 },
            target_pitch: if model == ModelKind::Head { 0.08 } else { 0.22 },
            target_zoom: if model == ModelKind::Head { 8.25 } else { 4.55 },
            cam_target_y: None,
            mouse_x: 0.0,
            mouse_y: 0.0,
            mouse_smooth_x: 0.0,
            mouse_smooth_y: 0.0,
            time: 0.0,
            fps: 60.0,
            tris: 0,
            pou_err: 0.0,
            renderer_label: "OpenGL 3.3 HDR16+PBR",
            dirty_mesh: true,
            hud_dirty: true,
            speech: SpeechRig::new(),
            active_wav: Vec::new(),
            wav_cache: Vec::with_capacity(6),
            audio_tx,
            audio_rx,
            pending_audio_key: None,
        };
        s.sync_metrics();
        s
    }

    pub fn sync_metrics(&mut self) {
        self.pou_err = compute_pou_error(self.ecc, self.focus);
        let (s, nhf, rt_err) = verify_poly_voice_tables(self.ecc, self.focus);
        self.poly_s = s;
        self.poly_nhf = nhf;
        self.poly_rt_err = rt_err;
        self.hud_dirty = true;
    }

    pub fn set_model(&mut self, kind: ModelKind) {
        if self.model != kind {
            self.model = kind;
            if kind != ModelKind::Head {
                self.speech.stop();
                win_stop_audio();
            }
            self.target_yaw = if kind == ModelKind::Head { 0.16 } else { 0.42 };
            self.target_pitch = if kind == ModelKind::Head { 0.08 } else { 0.22 };
            self.target_zoom = if kind == ModelKind::Head { 8.25 } else { 4.55 };
            self.yaw = self.target_yaw;
            self.pitch = self.target_pitch;
            self.zoom = self.target_zoom;
            self.dirty_mesh = true;
            self.hud_dirty = true;
        }
    }

    pub fn set_rig(&mut self, idx: usize) {
        self.rig = idx.min(3);
        self.key_az = RIGS[self.rig].az;
        self.key_el = RIGS[self.rig].el;
        self.hud_dirty = true;
    }

    pub fn reset(&mut self) {
        self.ecc = 1.25;
        self.focus = 1.55;
        self.poly_tone = 1569;
        self.poly_timbre = 2376;
        self.speech.stop();
        self.speech.tgt = [0.0; 11];
        self.speech.val = [0.0; 11];
        win_stop_audio();
        self.set_rig(0);
        let m = self.model;
        self.target_yaw = if m == ModelKind::Head { 0.16 } else { 0.42 };
        self.target_pitch = if m == ModelKind::Head { 0.08 } else { 0.22 };
        self.target_zoom = if m == ModelKind::Head { 8.25 } else { 4.55 };
        self.yaw = self.target_yaw;
        self.pitch = self.target_pitch;
        self.zoom = self.target_zoom;
        self.dirty_mesh = true;
        self.sync_metrics();
    }

    pub fn audio_cache_key(&self) -> String {
        format!(
            "{}_{}_{:.2}_{:.2}_{}",
            self.poly_tone, self.poly_timbre, self.ecc, self.focus, self.head_mat
        )
    }

    pub fn trigger_audio_playback(&mut self, wav: Vec<u8>, env: Vec<f32>) {
        win_stop_audio();
        self.active_wav = wav;
        win_play_wav_memory(&self.active_wav);
        self.speech.trigger(env);
        self.hud_dirty = true;
    }

    pub fn spawn_klatt_synth(&mut self, play_now: bool) {
        let key = self.audio_cache_key();
        if self.wav_cache.iter().any(|(k, _)| k == &key)
            || self.pending_audio_key.as_deref() == Some(key.as_str())
        {
            return;
        }
        self.pending_audio_key = Some(key.clone());
        let tx = self.audio_tx.clone();
        let tone = self.poly_tone;
        let timbre = self.poly_timbre;
        let ecc = self.ecc;
        let focus = self.focus;
        let preset = self.head_mat as i32;
        std::thread::spawn(move || {
            let (wav, env) = synth_klatt_lf_wav(tone, timbre, ecc, focus, preset);
            let _ = tx.send((key, wav, env, play_now));
        });
    }

    pub fn prewarm_default_voice(&mut self) {
        if self.model == ModelKind::Head {
            self.spawn_klatt_synth(false);
        }
    }

    pub fn poll_async_audio(&mut self) {
        while let Ok((key, wav, env, play_now)) = self.audio_rx.try_recv() {
            if self.pending_audio_key.as_deref() == Some(key.as_str()) {
                self.pending_audio_key = None;
            }
            if !self.wav_cache.iter().any(|(k, _)| k == &key) {
                if self.wav_cache.len() >= 6 {
                    self.wav_cache.remove(0);
                }
                self.wav_cache.push((key, (wav.clone(), env.clone())));
            }
            if play_now && self.model == ModelKind::Head {
                self.trigger_audio_playback(wav, env);
            }
        }
    }

    pub fn speak(&mut self) {
        if self.model != ModelKind::Head {
            return;
        }
        let key = self.audio_cache_key();
        if let Some(pos) = self.wav_cache.iter().position(|(k, _)| k == &key) {
            let entry = self.wav_cache.remove(pos);
            let (wav, env) = entry.1.clone();
            self.wav_cache.push(entry);
            self.trigger_audio_playback(wav, env);
        } else {
            self.spawn_klatt_synth(true);
        }
    }

    pub fn mesh_key(&self) -> (u8, i32, i32, i32) {
        (
            if self.model == ModelKind::Head { 0 } else { 1 },
            (self.ecc * 100.0).round() as i32,
            (self.focus * 100.0).round() as i32,
            self.subdiv,
        )
    }
}

pub fn verify_poly_voice_tables(ecc: f64, focus: f64) -> (i64, i64, i64) {
    let bins = 64;
    let s = pn_hyp_focal_sides(bins, bins, ecc);
    let nhf = pn_pack_2to1(s, ecc, focus, 0.0, 2.2, 0.25, 3.0, bins);
    let mut rt_err = 0_i64;
    for p in SPEECH_TIMELINE.iter() {
        let n_vow = pn_pack_2to1(s, p.f1, p.f2, 240.0, 840.0, 700.0, 2350.0, bins);
        let (_, _, qa_v, qb_v) = pn_unpack_2to1(s, n_vow, 240.0, 840.0, 700.0, 2350.0, bins);
        if pn_enc(s, qa_v, qb_v) != n_vow {
            rt_err += 1;
        }
        let art_lip = clamp_f64(p.pucker * 0.65 + p.close * 0.35, 0.0, 1.0);
        let n_art = pn_pack_2to1(s, p.jaw, art_lip, 0.0, 1.0, 0.0, 1.0, bins);
        let (_, _, qa_a, qb_a) = pn_unpack_2to1(s, n_art, 0.0, 1.0, 0.0, 1.0, bins);
        if pn_enc(s, qa_a, qb_a) != n_art {
            rt_err += 1;
        }
    }
    (s, nhf, rt_err)
}

// ===========================================================================
// 2. Column-Major Matrix Math & Ray-Ellipsoid Head Picking
// ===========================================================================

pub fn mat4_perspective(fovy: f32, aspect: f32, near: f32, far: f32) -> [f32; 16] {
    let t = 1.0 / (fovy * 0.5).tan();
    let nf = 1.0 / (near - far);
    let mut o = [0.0_f32; 16];
    o[0] = t / aspect.max(1e-4);
    o[5] = t;
    o[10] = (far + near) * nf;
    o[11] = -1.0;
    o[14] = 2.0 * far * near * nf;
    o
}

pub fn mat4_look_at(eye: [f32; 3], tgt: [f32; 3], up: [f32; 3]) -> ([f32; 16], [f32; 3], [f32; 3]) {
    let mut zx = eye[0] - tgt[0];
    let mut zy = eye[1] - tgt[1];
    let mut zz = eye[2] - tgt[2];
    let zl = (zx * zx + zy * zy + zz * zz).sqrt().max(1e-6);
    zx /= zl;
    zy /= zl;
    zz /= zl;
    let mut xx = up[1] * zz - up[2] * zy;
    let mut xy = up[2] * zx - up[0] * zz;
    let mut xz = up[0] * zy - up[1] * zx;
    let xl = (xx * xx + xy * xy + xz * xz).sqrt().max(1e-6);
    xx /= xl;
    xy /= xl;
    xz /= xl;
    let yx = zy * xz - zz * xy;
    let yy = zz * xx - zx * xz;
    let yz = zx * xy - zy * xx;
    let m = [
        xx,
        yx,
        zx,
        0.0,
        xy,
        yy,
        zy,
        0.0,
        xz,
        yz,
        zz,
        0.0,
        -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
        -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
        -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
        1.0,
    ];
    (m, [xx, xy, xz], [yx, yy, yz])
}

pub fn mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0_f32; 16];
    for c in 0..4 {
        let c4 = c * 4;
        for r in 0..4 {
            out[c4 + r] = a[r] * b[c4] + a[4 + r] * b[c4 + 1] + a[8 + r] * b[c4 + 2] + a[12 + r] * b[c4 + 3];
        }
    }
    out
}

pub fn mat4_invert(m: &[f32; 16]) -> [f32; 16] {
    let (a00, a01, a02, a03) = (m[0], m[1], m[2], m[3]);
    let (a10, a11, a12, a13) = (m[4], m[5], m[6], m[7]);
    let (a20, a21, a22, a23) = (m[8], m[9], m[10], m[11]);
    let (a30, a31, a32, a33) = (m[12], m[13], m[14], m[15]);
    let b00 = a00 * a11 - a01 * a10;
    let b01 = a00 * a12 - a02 * a10;
    let b02 = a00 * a13 - a03 * a10;
    let b03 = a01 * a12 - a02 * a11;
    let b04 = a01 * a13 - a03 * a11;
    let b05 = a02 * a13 - a03 * a12;
    let b06 = a20 * a31 - a21 * a30;
    let b07 = a20 * a32 - a22 * a30;
    let b08 = a20 * a33 - a23 * a30;
    let b09 = a21 * a32 - a22 * a31;
    let b10 = a21 * a33 - a23 * a31;
    let b11 = a22 * a33 - a23 * a32;
    let mut det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if det.abs() < 1e-12 {
        return *m;
    }
    det = 1.0 / det;
    [
        (a11 * b11 - a12 * b10 + a13 * b09) * det,
        (a02 * b10 - a01 * b11 - a03 * b09) * det,
        (a31 * b05 - a32 * b04 + a33 * b03) * det,
        (a22 * b04 - a21 * b05 - a23 * b03) * det,
        (a12 * b08 - a10 * b11 - a13 * b07) * det,
        (a00 * b11 - a02 * b08 + a03 * b07) * det,
        (a32 * b02 - a30 * b05 - a33 * b01) * det,
        (a20 * b05 - a22 * b02 + a23 * b01) * det,
        (a10 * b10 - a11 * b08 + a13 * b06) * det,
        (a01 * b08 - a00 * b10 - a03 * b06) * det,
        (a30 * b04 - a31 * b02 + a33 * b00) * det,
        (a21 * b02 - a20 * b04 - a23 * b00) * det,
        (a11 * b07 - a10 * b09 - a12 * b06) * det,
        (a00 * b09 - a01 * b07 + a02 * b06) * det,
        (a31 * b01 - a30 * b03 - a32 * b00) * det,
        (a20 * b03 - a21 * b01 + a22 * b00) * det,
    ]
}

pub fn ray_hit_ellipsoid(ro: [f32; 3], rd: [f32; 3], c: [f32; 3], r: [f32; 3]) -> bool {
    let ox = (ro[0] - c[0]) / r[0];
    let oy = (ro[1] - c[1]) / r[1];
    let oz = (ro[2] - c[2]) / r[2];
    let dx = rd[0] / r[0];
    let dy = rd[1] / r[1];
    let dz = rd[2] / r[2];
    let a = dx * dx + dy * dy + dz * dz;
    let b = 2.0 * (ox * dx + oy * dy + oz * dz);
    let cc = ox * ox + oy * oy + oz * oz - 1.0;
    let disc = b * b - 4.0 * a * cc;
    if disc < 0.0 || a.abs() < 1e-12 {
        return false;
    }
    let sd = disc.sqrt();
    (-b - sd) / (2.0 * a) > 0.0 || (-b + sd) / (2.0 * a) > 0.0
}

pub fn ray_hit_head(ndc_x: f32, ndc_y: f32, inv_vp: &[f32; 16]) -> bool {
    let unproject = |z: f32| -> Option<[f32; 3]> {
        let w = inv_vp[3] * ndc_x + inv_vp[7] * ndc_y + inv_vp[11] * z + inv_vp[15];
        if w.abs() < 1e-6 {
            return None;
        }
        Some([
            (inv_vp[0] * ndc_x + inv_vp[4] * ndc_y + inv_vp[8] * z + inv_vp[12]) / w,
            (inv_vp[1] * ndc_x + inv_vp[5] * ndc_y + inv_vp[9] * z + inv_vp[13]) / w,
            (inv_vp[2] * ndc_x + inv_vp[6] * ndc_y + inv_vp[10] * z + inv_vp[14]) / w,
        ])
    };
    let (Some(near_p), Some(far_p)) = (unproject(-1.0), unproject(1.0)) else {
        return (ndc_x * ndc_x + (ndc_y * 0.9).powi(2)).sqrt() < 0.58;
    };
    let mut rd = [far_p[0] - near_p[0], far_p[1] - near_p[1], far_p[2] - near_p[2]];
    let len = (rd[0] * rd[0] + rd[1] * rd[1] + rd[2] * rd[2]).sqrt().max(1e-6);
    rd[0] /= len;
    rd[1] /= len;
    rd[2] /= len;
    ray_hit_ellipsoid(near_p, rd, [0.0, 0.22, -0.02], [0.76, 0.96, 0.80])
        || ray_hit_ellipsoid(near_p, rd, [0.0, -0.82, -0.02], [0.84, 0.62, 0.52])
        || ray_hit_ellipsoid(near_p, rd, [0.0, -2.35, 0.15], [1.95, 1.65, 1.15])
}

pub fn compute_camera_matrices(st: &StudioState, w: usize, h: usize) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 16], [f32; 16], [f32; 3]) {
    let target_y = st
        .cam_target_y
        .map_or_else(|| if st.model == ModelKind::Head { -1.32_f32 } else { -0.58_f32 }, |v| v as f32);
    let cp = (st.pitch as f32).cos();
    let sp = (st.pitch as f32).sin();
    let sy = (st.yaw as f32).sin();
    let cy = (st.yaw as f32).cos();
    let zoom = st.zoom as f32;
    let eye = [cp * sy * zoom, sp * zoom + target_y + 0.15, cp * cy * zoom];
    let tgt = [0.0_f32, target_y, 0.0];
    let (view, right, look_up) = mat4_look_at(eye, tgt, [0.0, 1.0, 0.0]);
    let proj = mat4_perspective(0.68, (w as f32) / (h.max(1) as f32), 0.05, 4800.0);
    let vp = mat4_mul(&proj, &view);
    let inv_vp = mat4_invert(&vp);
    let az = (((st.key_az + st.mouse_smooth_x * 22.0) * std::f64::consts::PI) / 180.0) as f32;
    let el = ((clamp_f64(st.key_el + st.mouse_smooth_y * 14.0, 4.0, 86.0) * std::f64::consts::PI) / 180.0) as f32;
    let key_dir = [el.cos() * az.sin(), el.sin(), el.cos() * az.cos()];
    (eye, right, look_up, vp, inv_vp, key_dir)
}

// ===========================================================================
// 3. Zero-Crate Win32 + WGL + WinMM FFI
// ===========================================================================

// ===========================================================================
// 5. Multi-Threaded CPU PBR Z-Buffer Fallback Rasterizer
// ===========================================================================

pub struct SoftwareRenderer {
    pub cached_key: (u8, i32, i32, i32),
    pub mesh: Option<MeshData>,
    pub color_buf: Vec<u8>,
    pub w: usize,
    pub h: usize,
    sx: Vec<f32>,
    sy: Vec<f32>,
    sz: Vec<f32>,
    sc_r: Vec<f32>,
    sc_g: Vec<f32>,
    sc_b: Vec<f32>,
    sv_valid: Vec<bool>,
}

impl SoftwareRenderer {
    pub fn new() -> Self {
        Self {
            cached_key: (255, 0, 0, -1),
            mesh: None,
            color_buf: Vec::new(),
            w: 0,
            h: 0,
            sx: Vec::new(),
            sy: Vec::new(),
            sz: Vec::new(),
            sc_r: Vec::new(),
            sc_g: Vec::new(),
            sc_b: Vec::new(),
            sv_valid: Vec::new(),
        }
    }

    pub fn ensure_mesh(&mut self, st: &mut StudioState) {
        self.ensure_mesh_opts(st, true);
    }

    pub fn ensure_mesh_opts(&mut self, st: &mut StudioState, allow_rebuild: bool) {
        let key = st.mesh_key();
        if self.cached_key == key && self.mesh.is_some() {
            if let Some(ref m) = self.mesh {
                if st.tris != m.tris {
                    st.tris = m.tris;
                    st.hud_dirty = true;
                }
            }
            st.dirty_mesh = false;
            return;
        }
        if !allow_rebuild && self.mesh.is_some() {
            return;
        }
        let m = if st.model == ModelKind::Head {
            build_head_mesh(st.ecc, st.focus, st.subdiv)
        } else {
            build_teapot_mesh(st.ecc, st.focus, st.subdiv)
        };
        st.tris = m.tris;
        self.mesh = Some(m);
        self.cached_key = key;
        st.dirty_mesh = false;
        st.hud_dirty = true;
    }

    #[inline]
    pub fn shade_vertex_fallback(
        part: f32,
        z: [f32; 4],
        p: [f32; 3],
        n: [f32; 3],
        uv: [f32; 2],
        eye: [f32; 3],
        key_dir: [f32; 3],
        rig: &LightRig,
        preset: usize,
    ) -> [f32; 3] {
        let vx = eye[0] - p[0];
        let vy = eye[1] - p[1];
        let vz = eye[2] - p[2];
        let vl = (vx * vx + vy * vy + vz * vz).sqrt().max(1e-5);
        let (vx, vy, vz) = (vx / vl, vy / vl, vz / vl);
        let ndv = (n[0] * vx + n[1] * vy + n[2] * vz).clamp(-1.0, 1.0);
        let hx = vx + key_dir[0];
        let hy = vy + key_dir[1];
        let hz = vz + key_dir[2];
        let hl = (hx * hx + hy * hy + hz * hz).sqrt().max(1e-5);
        let ndh = ((n[0] * hx + n[1] * hy + n[2] * hz) / hl).max(0.0);
        let wrap_nl = ((n[0] * key_dir[0] + n[1] * key_dir[1] + n[2] * key_dir[2] + 0.35) / 1.35).max(0.0);

        let (alb, rough, spec_str, ao) = if part < 0.5 || (part > 2.5 && part < 3.5) {
            let skin = match preset {
                1 => [0.65, 0.48, 0.35],
                2 => [0.31, 0.20, 0.14],
                3 => [0.85, 0.84, 0.81],
                _ => [0.77, 0.57, 0.46],
            };
            let blush = [0.82, 0.39, 0.33];
            let lip = [0.62, 0.35, 0.31];
            let cheek_m = if part < 0.5 { z[1] } else { 0.35 };
            let lip_m = if part < 0.5 { z[0] } else { 0.0 };
            let c0 = [
                skin[0] * (1.0 - cheek_m * 0.22) + blush[0] * cheek_m * 0.22,
                skin[1] * (1.0 - cheek_m * 0.22) + blush[1] * cheek_m * 0.22,
                skin[2] * (1.0 - cheek_m * 0.22) + blush[2] * cheek_m * 0.22,
            ];
            let c = [
                c0[0] * (1.0 - lip_m * 0.7) + lip[0] * lip_m * 0.7,
                c0[1] * (1.0 - lip_m * 0.7) + lip[1] * lip_m * 0.7,
                c0[2] * (1.0 - lip_m * 0.7) + lip[2] * lip_m * 0.7,
            ];
            (c, 0.34, 0.22, if part < 0.5 { z[2] } else { z[0] })
        } else if part > 0.5 && part < 1.5 {
            let ang = z[0] * std::f32::consts::PI;
            let iris = if ang < 0.44 {
                if ang < 0.16 { [0.02, 0.02, 0.03] } else { [0.22, 0.44, 0.62] }
            } else {
                [0.90, 0.89, 0.86]
            };
            (iris, 0.06, 0.9, 1.0)
        } else if part > 1.5 && part < 2.5 {
            let (hair_r, hair_trt) = hf_hair_marschner_lobe(
                (n[1] * 0.72 + n[0] * 0.28).clamp(-1.0, 1.0),
                ndv,
                0.65,
                1.35,
            );
            let h_gain = 1.0 + hair_r * 0.45 + hair_trt * 0.35;
            ([0.14 * h_gain, 0.095 * h_gain, 0.072 * h_gain], 0.45, 0.22 + hair_r * 0.12, z[2])
        } else if part > 3.5 && part < 4.5 {
            ([0.10, 0.11, 0.14], 0.36, 0.25, 1.0)
        } else if part > 4.5 && part < 5.5 {
            ([0.78, 0.74, 0.68], 0.18, 0.4, 0.9)
        } else if part > 5.5 && part < 6.5 {
            let g = z[1];
            if g < 0.5 {
                let skin = match preset {
                    1 => [0.65, 0.48, 0.35],
                    2 => [0.31, 0.20, 0.14],
                    3 => [0.85, 0.84, 0.81],
                    _ => [0.77, 0.57, 0.46],
                };
                if g < -0.5 { ([0.88, 0.80, 0.74], 0.16, 0.5, z[0]) } else { (skin, 0.36, 0.18, z[0]) }
            } else if g < 1.5 {
                ([0.26, 0.36, 0.48], 0.84, 0.06, z[0])
            } else if g < 2.5 {
                ([0.76, 0.75, 0.72], 0.86, 0.05, z[0])
            } else {
                let c = if z[2] > 0.85 { [0.76, 0.78, 0.81] } else if z[2] > 0.5 { [0.16, 0.11, 0.08] } else { [0.16, 0.22, 0.34] };
                (c, 0.55, 0.15, z[0])
            }
        } else {
            let body_col = match preset {
                1 => [0.72, 0.36, 0.19],
                2 => [0.46, 0.63, 0.56],
                3 => [0.12, 0.13, 0.14],
                _ => [0.90, 0.88, 0.82],
            };
            let fl = (((uv[0] * 12.0).sin().abs() * (uv[1] * 10.0).cos().abs()).powf(3.0)) * if preset == 0 { 1.0 } else { 0.0 };
            let c = [
                body_col[0] * (1.0 - fl * 0.5) + 0.14 * fl,
                body_col[1] * (1.0 - fl * 0.5) + 0.30 * fl,
                body_col[2] * (1.0 - fl * 0.5) + 0.68 * fl,
            ];
            let c2 = if z[1] > 0.4 { [0.85, 0.68, 0.32] } else { c };
            (c2, 0.14, 0.72, 1.0 - z[3] * 0.5)
        };
        let shine = 64.0 * (1.0 - rough) + 12.0 * rough;
        let spec = ndh.powf(shine) * spec_str;
        let sky = 0.10 + 0.08 * (n[1] * 0.5 + 0.5);
        let dist_cam = ((p[0] - eye[0]).powi(2) + (p[1] - eye[1]).powi(2) + (p[2] - eye[2]).powi(2)).sqrt();
        let macro_r = hf_macro_relief_f32(p, dist_cam, 0.05) * 0.025;
        let (mist_t, aer_t) = hf_aerial_perspective_fast_f32(
            dist_cam,
            p[1] + 2.0,
            0.0005,
            0.65,
            1.35,
            1.0 / hf_asinh_fast_f32(4800.0 * 0.0014 * 1.35).max(1e-4),
        );
        let g = (1.0 + macro_r) * (1.0 - (mist_t + aer_t) * 0.15);
        [
            (alb[0] * g * (wrap_nl * rig.key_c[0] * 0.55 + sky * rig.amb) + rig.key_c[0] * spec * 0.45) * ao,
            (alb[1] * g * (wrap_nl * rig.key_c[1] * 0.55 + sky * rig.amb) + rig.key_c[1] * spec * 0.45) * ao,
            (alb[2] * g * (wrap_nl * rig.key_c[2] * 0.55 + (sky + 0.03) * rig.amb) + rig.key_c[2] * spec * 0.45) * ao,
        ]
    }

    pub fn render(&mut self, st: &mut StudioState, hud: &HudOverlay, w: usize, h: usize) -> &[u8] {
        self.render_opts(st, hud, w, h, true)
    }

    pub fn render_opts(&mut self, st: &mut StudioState, hud: &HudOverlay, w: usize, h: usize, allow_rebuild: bool) -> &[u8] {
        self.ensure_mesh_opts(st, allow_rebuild);
        let Some(mesh) = self.mesh.as_ref() else {
            return &self.color_buf;
        };
        if self.w != w || self.h != h || self.color_buf.len() != w * h * 4 {
            self.color_buf.resize(w * h * 4, 255);
            self.w = w;
            self.h = h;
        }
        let (eye, _right, _up, vp, _inv_vp, key_dir) = compute_camera_matrices(st, w, h);
        let rig = &RIGS[st.rig];
        let preset = if st.model == ModelKind::Head { st.head_mat } else { st.pot_mat };

        let v_count = mesh.verts.len() / 16;
        self.sx.resize(v_count, 0.0);
        self.sy.resize(v_count, 0.0);
        self.sz.resize(v_count, 0.0);
        self.sc_r.resize(v_count, 0.0);
        self.sc_g.resize(v_count, 0.0);
        self.sc_b.resize(v_count, 0.0);
        self.sv_valid.resize(v_count, false);

        let wf = w as f32;
        let hf = h as f32;
        for vi in 0..v_count {
            let b = vi * 16;
            let px = mesh.verts[b];
            let py = mesh.verts[b + 1];
            let pz = mesh.verts[b + 2];
            let cx = vp[0] * px + vp[4] * py + vp[8] * pz + vp[12];
            let cy = vp[1] * px + vp[5] * py + vp[9] * pz + vp[13];
            let _cz = vp[2] * px + vp[6] * py + vp[10] * pz + vp[14];
            let cw = vp[3] * px + vp[7] * py + vp[11] * pz + vp[15];
            if cw <= 0.05 {
                self.sv_valid[vi] = false;
                continue;
            }
            self.sv_valid[vi] = true;
            let iw = 1.0 / cw;
            self.sx[vi] = (cx * iw * 0.5 + 0.5) * wf;
            self.sy[vi] = (0.5 - cy * iw * 0.5) * hf;
            let dx_cam = px - eye[0];
            let dy_cam = py - eye[1];
            let dz_cam = pz - eye[2];
            let dist_v = (dx_cam * dx_cam + dy_cam * dy_cam + dz_cam * dz_cam).sqrt();
            self.sz[vi] = hf_z_encode_f32(dist_v, 0.05, 4800.0, 1.35);
            let col = Self::shade_vertex_fallback(
                mesh.verts[b + 11],
                [mesh.verts[b + 12], mesh.verts[b + 13], mesh.verts[b + 14], mesh.verts[b + 15]],
                [px, py, pz],
                [mesh.verts[b + 3], mesh.verts[b + 4], mesh.verts[b + 5]],
                [mesh.verts[b + 9], mesh.verts[b + 10]],
                eye,
                key_dir,
                rig,
                preset,
            );
            self.sc_r[vi] = col[0];
            self.sc_g[vi] = col[1];
            self.sc_b[vi] = col[2];
        }

        let num_threads = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8));
        let band_h = (h + num_threads - 1) / num_threads;
        let buf_ptr = &mut self.color_buf[..];
        let idx_slice = &mesh.idx[..];
        let tris = mesh.tris;
        let sx_all = &self.sx[..];
        let sy_all = &self.sy[..];
        let sz_all = &self.sz[..];
        let cr_all = &self.sc_r[..];
        let cg_all = &self.sc_g[..];
        let cb_all = &self.sc_b[..];
        let sv_all = &self.sv_valid[..];

        std::thread::scope(|scope| {
            let mut rest = buf_ptr;
            for tid in 0..num_threads {
                let y0 = tid * band_h;
                if y0 >= h {
                    break;
                }
                let y1 = ((tid + 1) * band_h).min(h);
                let bh = y1 - y0;
                let (band_px, tail) = rest.split_at_mut(bh * w * 4);
                rest = tail;
                let sx_r = sx_all;
                let sy_r = sy_all;
                let sz_r = sz_all;
                let cr_r = cr_all;
                let cg_r = cg_all;
                let cb_r = cb_all;
                let sv_r = sv_all;
                scope.spawn(move || {
                    for y in y0..y1 {
                        let gy = (y as f32) / (h.max(1) as f32);
                        let bg_r = (mix_f64(0.11, 0.05, gy as f64) * 255.0) as u8;
                        let bg_g = (mix_f64(0.14, 0.06, gy as f64) * 255.0) as u8;
                        let bg_b = (mix_f64(0.20, 0.09, gy as f64) * 255.0) as u8;
                        let row_off = (y - y0) * w * 4;
                        for x in 0..w {
                            let p = row_off + x * 4;
                            band_px[p] = bg_r;
                            band_px[p + 1] = bg_g;
                            band_px[p + 2] = bg_b;
                            band_px[p + 3] = 255;
                        }
                    }
                    let mut zbuf = vec![1.0_f32; w * bh];
                    for t in 0..tris {
                        let i0 = idx_slice[t * 3] as usize;
                        let i1 = idx_slice[t * 3 + 1] as usize;
                        let i2 = idx_slice[t * 3 + 2] as usize;
                        if !sv_r[i0] || !sv_r[i1] || !sv_r[i2] {
                            continue;
                        }
                        let (x0, y0f, z0) = (sx_r[i0], sy_r[i0], sz_r[i0]);
                        let (x1, y1f, z1) = (sx_r[i1], sy_r[i1], sz_r[i1]);
                        let (x2, y2f, z2) = (sx_r[i2], sy_r[i2], sz_r[i2]);
                        let min_y = (y0f.min(y1f).min(y2f).floor() as isize).max(y0 as isize);
                        let max_y = (y0f.max(y1f).max(y2f).ceil() as isize).min(y1 as isize - 1);
                        if min_y > max_y {
                            continue;
                        }
                        let min_x = (x0.min(x1).min(x2).floor() as isize).max(0);
                        let max_x = (x0.max(x1).max(x2).ceil() as isize).min(w as isize - 1);
                        if min_x > max_x {
                            continue;
                        }
                        let area = (x1 - x0) * (y2f - y0f) - (y1f - y0f) * (x2 - x0);
                        if area.abs() < 1e-4 {
                            continue;
                        }
                        let inv_a = 1.0 / area;
                        for py in min_y..=max_y {
                            let pf_y = py as f32 + 0.5;
                            let by = (py as usize) - y0;
                            for px in min_x..=max_x {
                                let pf_x = px as f32 + 0.5;
                                let w0 = ((x1 - pf_x) * (y2f - pf_y) - (y1f - pf_y) * (x2 - pf_x)) * inv_a;
                                let w1 = ((x2 - pf_x) * (y0f - pf_y) - (y2f - pf_y) * (x0 - pf_x)) * inv_a;
                                let w2 = 1.0 - w0 - w1;
                                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                                    continue;
                                }
                                let z = w0 * z0 + w1 * z1 + w2 * z2;
                                let zi = by * w + (px as usize);
                                if z < zbuf[zi] && z >= -1.0 && z <= 1.0 {
                                    zbuf[zi] = z;
                                    let rr = (w0 * cr_r[i0] + w1 * cr_r[i1] + w2 * cr_r[i2]).clamp(0.0, 1.0).powf(1.0 / 2.2);
                                    let gg = (w0 * cg_r[i0] + w1 * cg_r[i1] + w2 * cg_r[i2]).clamp(0.0, 1.0).powf(1.0 / 2.2);
                                    let bb = (w0 * cb_r[i0] + w1 * cb_r[i1] + w2 * cb_r[i2]).clamp(0.0, 1.0).powf(1.0 / 2.2);
                                    let p = zi * 4;
                                    band_px[p] = (rr * 255.0) as u8;
                                    band_px[p + 1] = (gg * 255.0) as u8;
                                    band_px[p + 2] = (bb * 255.0) as u8;
                                }
                            }
                        }
                    }
                });
            }
        });

        // Alpha-blend HUD overlay onto RGBA color_buf when sizes match
        if hud.w == w && hud.h == h {
            for i in 0..(w * h) {
                let p = i * 4;
                let a = hud.rgba[p + 3] as u32;
                if a > 0 {
                    let inv = 255 - a;
                    self.color_buf[p] = ((hud.rgba[p] as u32 * a + self.color_buf[p] as u32 * inv) / 255) as u8;
                    self.color_buf[p + 1] = ((hud.rgba[p + 1] as u32 * a + self.color_buf[p + 1] as u32 * inv) / 255) as u8;
                    self.color_buf[p + 2] = ((hud.rgba[p + 2] as u32 * a + self.color_buf[p + 2] as u32 * inv) / 255) as u8;
                }
            }
        }
        &self.color_buf
    }
}

// ===========================================================================
// 6. Interactive Studio HUD Overlay & Hit-Testing
// ===========================================================================

#[derive(Clone, Copy)]
pub enum HudAction {
    ModelHead,
    ModelTeapot,
    CycleSubdiv,
    ToggleWire,
    ToggleTurn,
    ToggleHud,
    Reset,
    ToggleAux,
    Speak,
    Preset(usize),
    Rig(usize),
    Slider(usize),
}

pub struct HitRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub act: HudAction,
}

pub struct HudOverlay {
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<u8>,
    pub hits: Vec<HitRect>,
    pub gen: u64,
    pub uploaded_gen: u64,
}

impl HudOverlay {
    pub fn new() -> Self {
        Self {
            w: 0,
            h: 0,
            rgba: Vec::new(),
            hits: Vec::with_capacity(28),
            gen: 1,
            uploaded_gen: 0,
        }
    }

    pub fn fill_rect(&mut self, x: i32, y: i32, rw: i32, rh: i32, c: [u8; 4]) {
        fill_rect_rgba(&mut self.rgba, self.w, self.h, x, y, x + rw, y + rh, c, true);
    }

    pub fn stroke_rect(&mut self, x: i32, y: i32, rw: i32, rh: i32, c: [u8; 4]) {
        stroke_rect_rgba(&mut self.rgba, self.w, self.h, x, y, x + rw, y + rh, 1, c, true);
    }

    pub fn draw_text(&mut self, text: &str, x: i32, y: i32, scale: i32, col: [u8; 4]) {
        draw_text_rgba(&mut self.rgba, self.w, self.h, x, y, scale, text, col, false, false, true);
    }

    pub fn draw_studio_btn(&mut self, x: i32, y: i32, w: i32, h: i32, label: &str, active: bool, act: HudAction) {
        let bg = if active { [34, 72, 102, 215] } else { [17, 23, 38, 200] };
        let bd = if active { [130, 223, 255, 220] } else { [168, 198, 240, 85] };
        self.fill_rect(x, y, w, h, bg);
        self.stroke_rect(x, y, w, h, bd);
        let sc = if (label.len() as i32) * 12 + 8 <= w && h >= 22 { 2 } else { 1 };
        let tw = (label.len() as i32) * 6 * sc;
        let th = 7 * sc;
        self.draw_text(label, x + (w - tw) / 2, y + (h - th) / 2, sc, [238, 243, 252, 255]);
        self.hits.push(HitRect { x, y, w, h, act });
    }

    pub fn rebuild_studio_hud(&mut self, st: &mut StudioState, w: usize, h: usize) {
        if self.w != w || self.h != h {
            self.rgba.resize(w * h * 4, 0);
            self.w = w;
            self.h = h;
            st.hud_dirty = true;
        }
        if !st.hud_dirty {
            return;
        }
        st.hud_dirty = false;
        self.rgba.fill(0);
        self.hits.clear();
        self.gen += 1;

        let wi = w as i32;
        let hi = h as i32;
        if st.hidden_hud {
            self.draw_studio_btn(wi - 140, 14, 126, 28, "Show UI [H]", false, HudAction::ToggleHud);
            return;
        }

        let panel_bg = [11, 15, 25, 190];
        let panel_bd = [168, 198, 240, 64];
        let txt_main = [238, 243, 252, 255];
        let txt_muted = [148, 166, 196, 255];
        let txt_acc = [130, 223, 255, 255];
        let txt_warm = [242, 196, 141, 255];

        // Top-left brand card
        self.fill_rect(14, 14, 514, 68, panel_bg);
        self.stroke_rect(14, 14, 514, 68, panel_bd);
        self.draw_text("HYPER-FOCAL T-SPLINE STUDIO", 24, 22, 2, txt_acc);
        let model_lbl = if st.model == ModelKind::Head { "Upper Body" } else { "Classic Teapot" };
        self.draw_text(model_lbl, 354, 22, 2, txt_warm);
        let pou_str = format!("Sw={:.6}", 1.0 - st.pou_err);
        self.draw_text(&pou_str, 24, 43, 2, txt_warm);
        self.draw_text("RMB speak | Drag orbit | 1/2/S/W/G/R", 164, 46, 1, txt_muted);
        self.draw_text(st.renderer_label, 24, 63, 1, txt_muted);

        // Top-right toolbar
        let tb_w = 696;
        let tb_x = (wi - tb_w - 14).max(14);
        self.fill_rect(tb_x, 14, tb_w, 42, panel_bg);
        self.stroke_rect(tb_x, 14, tb_w, 42, panel_bd);
        let sub_lbl = format!("Subdiv L{} [S]", st.subdiv);
        self.draw_studio_btn(tb_x + 6, 21, 86, 28, "1 Head", st.model == ModelKind::Head, HudAction::ModelHead);
        self.draw_studio_btn(tb_x + 98, 21, 108, 28, "2 Teapot", st.model == ModelKind::Teapot, HudAction::ModelTeapot);
        self.draw_studio_btn(tb_x + 212, 21, 134, 28, &sub_lbl, st.subdiv > 0, HudAction::CycleSubdiv);
        self.draw_studio_btn(tb_x + 352, 21, 86, 28, "Wire [W]", st.wire, HudAction::ToggleWire);
        self.draw_studio_btn(tb_x + 444, 21, 80, 28, "Orb [G]", st.turn, HudAction::ToggleTurn);
        self.draw_studio_btn(tb_x + 530, 21, 78, 28, "HUD [H]", false, HudAction::ToggleHud);
        self.draw_studio_btn(tb_x + 614, 21, 76, 28, "Rst [R]", false, HudAction::Reset);

        // Speech caption pill
        if st.speech.speaking {
            let cap = format!("\"{}\" [{}]", SPEECH_PHRASE, st.speech.viseme);
            let cw = ((cap.len() as i32) * 12 + 28).min(wi - 40);
            let cx = (wi - cw) / 2;
            self.fill_rect(cx, hi - 196, cw, 30, [11, 15, 25, 224]);
            self.stroke_rect(cx, hi - 196, cw, 30, [130, 223, 255, 160]);
            self.draw_text(&cap, cx + 14, hi - 188, 2, txt_main);
        }

        // Bottom-left material & lighting panel
        let pl_w = 528;
        let pl_h = 148;
        let pl_y = hi - pl_h - 14;
        self.fill_rect(14, pl_y, pl_w, pl_h, panel_bg);
        self.stroke_rect(14, pl_y, pl_w, pl_h, panel_bd);
        let mat_hdr = if st.model == ModelKind::Head {
            "SKIN, EYES & MARBLE FINISH"
        } else {
            "CERAMIC, COPPER & GLAZE"
        };
        self.draw_text(mat_hdr, 24, pl_y + 10, 1, txt_acc);
        if st.model == ModelKind::Head {
            self.draw_studio_btn(246, pl_y + 6, 134, 22, "Speak [Spc]", st.speech.speaking, HudAction::Speak);
        }
        let aux_lbl = if st.model == ModelKind::Head {
            if st.aux { "Eye Track: ON" } else { "Eye Track: OFF" }
        } else if st.aux {
            "Steam: ON"
        } else {
            "Steam: OFF"
        };
        self.draw_studio_btn(386, pl_y + 6, 146, 22, aux_lbl, st.aux, HudAction::ToggleAux);

        let cur_mat = if st.model == ModelKind::Head { st.head_mat } else { st.pot_mat };
        let presets = if st.model == ModelKind::Head { &HEAD_PRESETS } else { &TEAPOT_PRESETS };
        for (i, nm) in presets.iter().enumerate() {
            let short = if nm.len() > 18 { &nm[..18] } else { *nm };
            self.draw_studio_btn(24 + (i as i32) * 126, pl_y + 34, 120, 24, short, i == cur_mat, HudAction::Preset(i));
        }
        self.draw_text("STUDIO LIGHTING RIG", 24, pl_y + 66, 1, txt_acc);
        for (i, r) in RIGS.iter().enumerate() {
            let short = if r.name.len() > 18 { &r.name[..18] } else { r.name };
            self.draw_studio_btn(24 + (i as i32) * 126, pl_y + 80, 120, 24, short, i == st.rig, HudAction::Rig(i));
        }
        let tel_l = format!("{} | {} tris | {:.0} FPS", st.renderer_label, st.tris, st.fps);
        self.draw_text(&tel_l, 24, pl_y + 118, 2, [156, 178, 214, 255]);

        // Bottom-right parameter sliders
        let pr_w = 432;
        let pr_h = 152;
        let pr_x = (wi - pr_w - 14).max(14);
        let pr_y = hi - pr_h - 14;
        self.fill_rect(pr_x, pr_y, pr_w, pr_h, panel_bg);
        self.stroke_rect(pr_x, pr_y, pr_w, pr_h, panel_bd);
        self.draw_text("HYPER-FOCAL GEOMETRY & VOICE POLY 2->1", pr_x + 12, pr_y + 10, 1, txt_acc);

        let sliders: [(&str, String, f64); 6] = [
            ("Ecc e", format!("{:.2}", st.ecc), st.ecc / 2.2),
            ("Focus", format!("{:.2}", st.focus), (st.focus - 0.25) / 2.75),
            ("Az", format!("{:.0}", st.key_az), (st.key_az + 180.0) / 360.0),
            ("El", format!("{:.0}", st.key_el), (st.key_el - 5.0) / 77.0),
            ("N1", format!("{}", st.poly_tone), ((st.poly_tone - 1) as f64) / 4095.0),
            ("N2", format!("{}", st.poly_timbre), ((st.poly_timbre - 1) as f64) / 4095.0),
        ];
        for (i, (nm, val, norm)) in sliders.iter().enumerate() {
            let col_i = (i % 2) as i32;
            let row_i = (i / 2) as i32;
            let sx = pr_x + 12 + col_i * 208;
            let sy = pr_y + 28 + row_i * 34;
            let lbl = format!("{}: {}", nm, val);
            self.draw_text(&lbl, sx, sy, 1, txt_main);
            let bar_y = sy + 12;
            let bar_w = 194;
            self.fill_rect(sx, bar_y, bar_w, 8, [30, 40, 62, 220]);
            let fw = ((bar_w as f64) * clamp_f64(*norm, 0.0, 1.0)).round() as i32;
            self.fill_rect(sx, bar_y, fw.max(4), 8, [130, 223, 255, 240]);
            self.hits.push(HitRect {
                x: sx,
                y: bar_y - 4,
                w: bar_w,
                h: 16,
                act: HudAction::Slider(i),
            });
        }
        let vp = stackc::hf_voice_audio::VocalTractParams::from_poly(st.poly_tone, st.poly_timbre, st.ecc, st.focus);
        let det = format!(
            "Klatt-LF5 N1={}({:.0}Hz,{:.1}cm) N2={}({:.0}Hz,Q={:.1}) err={}",
            st.poly_tone, vp.base_f0, vp.l_vt, st.poly_timbre, vp.f3_base, vp.q_res, st.poly_rt_err
        );
        self.draw_text(&det, pr_x + 12, pr_y + 134, 1, txt_muted);
    }

    pub fn hit_test_studio_hud(&self, x: i32, y: i32) -> Option<(HudAction, f64)> {
        for r in self.hits.iter().rev() {
            if x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h {
                let t = clamp_f64(((x - r.x) as f64) / (r.w.max(1) as f64), 0.0, 1.0);
                return Some((r.act, t));
            }
        }
        None
    }
}

pub fn apply_slider(st: &mut StudioState, idx: usize, t: f64) {
    let tt = clamp_f64(t, 0.0, 1.0);
    match idx {
        0 => {
            let next = (tt * 2.2 * 50.0).round() / 50.0;
            if (next - st.ecc).abs() > 1e-9 {
                st.ecc = next;
                st.dirty_mesh = true;
                st.sync_metrics();
            }
        }
        1 => {
            let next = ((0.25 + tt * 2.75) * 50.0).round() / 50.0;
            if (next - st.focus).abs() > 1e-9 {
                st.focus = next;
                st.dirty_mesh = true;
                st.sync_metrics();
            }
        }
        2 => {
            let next = (-180.0 + tt * 360.0).round();
            if (next - st.key_az).abs() > 1e-9 {
                st.key_az = next;
                st.hud_dirty = true;
            }
        }
        3 => {
            let next = (5.0 + tt * 77.0).round();
            if (next - st.key_el).abs() > 1e-9 {
                st.key_el = next;
                st.hud_dirty = true;
            }
        }
        4 => {
            let next = (1.0 + tt * 4095.0).round() as i64;
            if next != st.poly_tone {
                st.poly_tone = next;
                st.hud_dirty = true;
            }
        }
        5 => {
            let next = (1.0 + tt * 4095.0).round() as i64;
            if next != st.poly_timbre {
                st.poly_timbre = next;
                st.hud_dirty = true;
            }
        }
        _ => {}
    }
}


pub mod win_ffi {
    use std::ffi::c_void;

    pub const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    pub const WS_VISIBLE: u32 = 0x1000_0000;
    pub const WS_POPUP: u32 = 0x8000_0000;
    pub const CW_USEDEFAULT: i32 = i32::MIN;
    pub const SW_SHOW: i32 = 5;
    pub const SW_HIDE: i32 = 0;
    pub const PM_REMOVE: u32 = 0x0001;

    pub const WM_DESTROY: u32 = 0x0002;
    pub const WM_SIZE: u32 = 0x0005;
    pub const WM_KILLFOCUS: u32 = 0x0008;
    pub const WM_CLOSE: u32 = 0x0010;
    pub const WM_QUIT: u32 = 0x0012;
    pub const WM_ERASEBKGND: u32 = 0x0014;
    pub const WM_MOUSEACTIVATE: u32 = 0x0021;
    pub const WM_KEYDOWN: u32 = 0x0100;
    pub const WM_MOUSEMOVE: u32 = 0x0200;
    pub const WM_LBUTTONDOWN: u32 = 0x0201;
    pub const WM_LBUTTONUP: u32 = 0x0202;
    pub const WM_RBUTTONDOWN: u32 = 0x0204;
    pub const WM_RBUTTONUP: u32 = 0x0205;
    pub const WM_MOUSEWHEEL: u32 = 0x020A;
    pub const WM_CAPTURECHANGED: u32 = 0x0215;

    pub const PFD_DRAW_TO_WINDOW: u32 = 0x0000_0004;
    pub const PFD_SUPPORT_OPENGL: u32 = 0x0000_0020;
    pub const PFD_DOUBLEBUFFER: u32 = 0x0000_0001;
    pub const PFD_TYPE_RGBA: u8 = 0;
    pub const PFD_MAIN_PLANE: u8 = 0;

    pub const SND_ASYNC: u32 = 0x0001;
    pub const SND_NODEFAULT: u32 = 0x0002;
    pub const SND_MEMORY: u32 = 0x0004;

    pub const DIB_RGB_COLORS: u32 = 0;
    pub const SRCCOPY: u32 = 0x00CC_0020;

    #[repr(C)]
    pub struct Point {
        pub x: i32,
        pub y: i32,
    }

    #[repr(C)]
    pub struct Msg {
        pub hwnd: isize,
        pub message: u32,
        pub w_param: usize,
        pub l_param: isize,
        pub time: u32,
        pub pt: Point,
    }

    #[repr(C)]
    pub struct Rect {
        pub left: i32,
        pub top: i32,
        pub right: i32,
        pub bottom: i32,
    }

    #[repr(C)]
    pub struct WndClassW {
        pub style: u32,
        pub lpfn_wnd_proc: extern "system" fn(isize, u32, usize, isize) -> isize,
        pub cb_cls_extra: i32,
        pub cb_wnd_extra: i32,
        pub h_instance: isize,
        pub h_icon: isize,
        pub h_cursor: isize,
        pub hbr_background: isize,
        pub lpsz_menu_name: *const u16,
        pub lpsz_class_name: *const u16,
    }

    #[repr(C)]
    pub struct PixelFormatDescriptor {
        pub n_size: u16,
        pub n_version: u16,
        pub dw_flags: u32,
        pub i_pixel_type: u8,
        pub c_color_bits: u8,
        pub c_red_bits: u8,
        pub c_red_shift: u8,
        pub c_green_bits: u8,
        pub c_green_shift: u8,
        pub c_blue_bits: u8,
        pub c_blue_shift: u8,
        pub c_alpha_bits: u8,
        pub c_alpha_shift: u8,
        pub c_accum_bits: u8,
        pub c_accum_red_bits: u8,
        pub c_accum_green_bits: u8,
        pub c_accum_blue_bits: u8,
        pub c_accum_alpha_bits: u8,
        pub c_depth_bits: u8,
        pub c_stencil_bits: u8,
        pub c_aux_buffers: u8,
        pub i_layer_type: u8,
        pub b_reserved: u8,
        pub dw_layer_mask: u32,
        pub dw_visible_mask: u32,
        pub dw_damage_mask: u32,
    }

    #[repr(C)]
    pub struct BitmapInfoHeader {
        pub bi_size: u32,
        pub bi_width: i32,
        pub bi_height: i32,
        pub bi_planes: u16,
        pub bi_bit_count: u16,
        pub bi_compression: u32,
        pub bi_size_image: u32,
        pub bi_x_pels_per_meter: i32,
        pub bi_y_pels_per_meter: i32,
        pub bi_clr_used: u32,
        pub bi_clr_important: u32,
    }

    #[repr(C)]
    pub struct BitmapInfo {
        pub bmi_header: BitmapInfoHeader,
        pub bmi_colors: [u32; 1],
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GetModuleHandleW(lpModuleName: *const u16) -> isize;
        pub fn LoadLibraryA(lpLibFileName: *const u8) -> isize;
        pub fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    #[link(name = "user32")]
    extern "system" {
        pub fn SetProcessDPIAware() -> i32;
        pub fn RegisterClassW(lpWndClass: *const WndClassW) -> u16;
        pub fn CreateWindowExW(
            dwExStyle: u32,
            lpClassName: *const u16,
            lpWindowName: *const u16,
            dwStyle: u32,
            x: i32,
            y: i32,
            nWidth: i32,
            nHeight: i32,
            hWndParent: isize,
            hMenu: isize,
            hInstance: isize,
            lpParam: *mut c_void,
        ) -> isize;
        pub fn DestroyWindow(hwnd: isize) -> i32;
        pub fn ShowWindow(hwnd: isize, nCmdShow: i32) -> i32;
        pub fn DefWindowProcW(hwnd: isize, msg: u32, wParam: usize, lParam: isize) -> isize;
        pub fn SendMessageW(hwnd: isize, msg: u32, wParam: usize, lParam: isize) -> isize;
        pub fn PeekMessageW(lpMsg: *mut Msg, hwnd: isize, min: u32, max: u32, remove: u32) -> i32;
        pub fn TranslateMessage(lpMsg: *const Msg) -> i32;
        pub fn DispatchMessageW(lpMsg: *const Msg) -> isize;
        pub fn PostQuitMessage(nExitCode: i32);
        pub fn GetDC(hwnd: isize) -> isize;
        pub fn ReleaseDC(hwnd: isize, hdc: isize) -> i32;
        pub fn GetClientRect(hwnd: isize, lpRect: *mut Rect) -> i32;
        pub fn AdjustWindowRect(lpRect: *mut Rect, dwStyle: u32, bMenu: i32) -> i32;
        pub fn GetSystemMetrics(nIndex: i32) -> i32;
        pub fn LoadCursorW(hInstance: isize, lpCursorName: isize) -> isize;
        pub fn SetCapture(hwnd: isize) -> isize;
        pub fn ReleaseCapture() -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        pub fn ChoosePixelFormat(hdc: isize, ppfd: *const PixelFormatDescriptor) -> i32;
        pub fn SetPixelFormat(hdc: isize, iPixelFormat: i32, ppfd: *const PixelFormatDescriptor) -> i32;
        pub fn SwapBuffers(hdc: isize) -> i32;
        pub fn StretchDIBits(
            hdc: isize,
            xDest: i32,
            yDest: i32,
            DestWidth: i32,
            DestHeight: i32,
            xSrc: i32,
            ySrc: i32,
            SrcWidth: i32,
            SrcHeight: i32,
            lpBits: *const c_void,
            lpbmi: *const BitmapInfo,
            iUsage: u32,
            rop: u32,
        ) -> i32;
    }

    #[link(name = "opengl32")]
    extern "system" {
        pub fn wglCreateContext(hdc: isize) -> isize;
        pub fn wglDeleteContext(hglrc: isize) -> i32;
        pub fn wglMakeCurrent(hdc: isize, hglrc: isize) -> i32;
        pub fn wglGetProcAddress(lpszProc: *const u8) -> *const c_void;

        pub fn glClear(mask: u32);
        pub fn glClearColor(r: f32, g: f32, b: f32, a: f32);
        pub fn glClearDepth(d: f64);
        pub fn glViewport(x: i32, y: i32, w: i32, h: i32);
        pub fn glEnable(cap: u32);
        pub fn glDisable(cap: u32);
        pub fn glDepthMask(flag: u8);
        pub fn glDepthFunc(func: u32);
        pub fn glBlendFunc(sfactor: u32, dfactor: u32);
        pub fn glGenTextures(n: i32, textures: *mut u32);
        pub fn glDeleteTextures(n: i32, textures: *const u32);
        pub fn glBindTexture(target: u32, texture: u32);
        pub fn glTexImage2D(
            target: u32,
            level: i32,
            internalformat: i32,
            width: i32,
            height: i32,
            border: i32,
            format: u32,
            ty: u32,
            pixels: *const c_void,
        );
        pub fn glTexSubImage2D(
            target: u32,
            level: i32,
            xoffset: i32,
            yoffset: i32,
            width: i32,
            height: i32,
            format: u32,
            ty: u32,
            pixels: *const c_void,
        );
        pub fn glTexParameteri(target: u32, pname: u32, param: i32);
        pub fn glDrawArrays(mode: u32, first: i32, count: i32);
        pub fn glDrawElements(mode: u32, count: i32, ty: u32, indices: *const c_void);
        pub fn glReadPixels(
            x: i32,
            y: i32,
            width: i32,
            height: i32,
            format: u32,
            ty: u32,
            pixels: *mut c_void,
        );
        pub fn glGetString(name: u32) -> *const u8;
        pub fn glGetIntegerv(pname: u32, data: *mut i32);
        pub fn glPixelStorei(pname: u32, param: i32);
    }

    #[link(name = "winmm")]
    extern "system" {
        pub fn PlaySoundW(pszSound: *const u16, hmod: isize, fdwSound: u32) -> i32;
    }

    pub fn to_wide(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }
}


#[cfg(windows)]
static ACTIVE_WAV_BUF: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
pub fn win_play_wav_memory(wav: &[u8]) {
    if wav.len() >= 44 {
        let mut guard = ACTIVE_WAV_BUF.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let _ = win_ffi::PlaySoundW(std::ptr::null(), 0, 0);
            guard.clear();
            guard.extend_from_slice(wav);
            let flags = win_ffi::SND_MEMORY | win_ffi::SND_ASYNC | win_ffi::SND_NODEFAULT;
            let _ = win_ffi::PlaySoundW(guard.as_ptr() as *const u16, 0, flags);
        }
    }
}

#[cfg(windows)]
pub fn win_stop_audio() {
    let mut guard = ACTIVE_WAV_BUF.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let _ = win_ffi::PlaySoundW(std::ptr::null(), 0, 0);
    }
    guard.clear();
}

#[cfg(not(windows))]
pub fn win_play_wav_memory(_wav: &[u8]) {}

#[cfg(not(windows))]
pub fn win_stop_audio() {}
