//! DOS Video Adapters (`Text80x25`, `Mode13h`, `ModeX`, `VesaVbe LFB`), Hyper-Focal `asinh`
//! CRT Scaler, `BalTrit64` Dirty-Tile Tracking, and Multi-Core Tiled 3dfx Voodoo2 Rasterizer.

use stackc::altbt_swar::BalTrit64;
use crate::dos_cfg::DosConfig;
pub use crate::dos_crt_upscaler::{
    ega64_color, hercules_phosphor_rgb, resolve_crt_profile, upscale_and_apply_crt_rgba,
    CrtEffectiveProfile, CrtMaskKind, DosVideoModeKind, CGA_BROWN_FIX_PALETTE,
};
use stackc::ecstatica_core::{ParallelPool, SendSlicePtr};
use stackc::hyperfocal::{glyph_row, hf_asinh_fast_f32};
use stackc::poly_swar::poly4_cheb_enc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DosVideoMode {
    Text80x25,
    Hercules,
    Cga4,
    Tandy16,
    Ega16,
    Mode13h,
    ModeX,
    VesaVbe { w: usize, h: usize, bpp: u8 },
    Voodoo3dfx { w: usize, h: usize },
}

const CGA4_PALETTE: [[u8; 3]; 4] = [
    [0, 0, 0],
    [85, 255, 255],
    [255, 85, 255],
    [255, 255, 255],
];

pub const VGA_TEXT_PALETTE: [[u8; 3]; 16] = [
    [0, 0, 0],
    [0, 0, 170],
    [0, 170, 0],
    [0, 170, 170],
    [170, 0, 0],
    [170, 0, 170],
    [170, 85, 0],
    [170, 170, 170],
    [85, 85, 85],
    [85, 85, 255],
    [85, 255, 85],
    [85, 255, 255],
    [255, 85, 85],
    [255, 85, 255],
    [255, 255, 85],
    [255, 255, 255],
];

#[derive(Clone, Copy, Debug)]
pub struct GlideVertex {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub oow: f32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
    pub sow: f32,
    pub tow: f32,
}

#[derive(Clone, Debug)]
pub struct GlideTexture {
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<[u8; 4]>,
}

impl GlideTexture {
    pub fn checker_checker_stone(w: usize, h: usize, warm: bool) -> Self {
        let mut rgba = vec![[0u8; 4]; w * h];
        for y in 0..h {
            for x in 0..w {
                let cx = (x >> 4) & 1;
                let cy = (y >> 4) & 1;
                let p4 = poly4_cheb_enc((x & 3) as u8, (y & 3) as u8) as i32;
                let grain = (p4 - 7) * 3;
                let base = if (cx ^ cy) == 0 {
                    if warm { [178i32, 112, 68] } else { [64, 148, 196] }
                } else if warm {
                    [92, 54, 38]
                } else {
                    [34, 72, 116]
                };
                let rim = if x % 16 == 0 || y % 16 == 0 { -22 } else { 0 };
                rgba[y * w + x] = [
                    (base[0] + grain + rim).clamp(10, 255) as u8,
                    (base[1] + grain + rim).clamp(10, 255) as u8,
                    (base[2] + grain + rim).clamp(10, 255) as u8,
                    255,
                ];
            }
        }
        Self { w, h, rgba }
    }

    pub fn sample_bilinear(&self, u: f32, v: f32) -> [f32; 4] {
        let fu = u.rem_euclid(1.0) * (self.w as f32);
        let fv = v.rem_euclid(1.0) * (self.h as f32);
        let x0 = (fu.floor() as usize) % self.w;
        let y0 = (fv.floor() as usize) % self.h;
        let x1 = (x0 + 1) % self.w;
        let y1 = (y0 + 1) % self.h;
        let tx = fu - fu.floor();
        let ty = fv - fv.floor();
        let c00 = self.rgba[y0 * self.w + x0];
        let c10 = self.rgba[y0 * self.w + x1];
        let c01 = self.rgba[y1 * self.w + x0];
        let c11 = self.rgba[y1 * self.w + x1];
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        let mut out = [0.0_f32; 4];
        for ch in 0..4 {
            out[ch] = ((c00[ch] as f32) * w00
                + (c10[ch] as f32) * w10
                + (c01[ch] as f32) * w01
                + (c11[ch] as f32) * w11)
                * (1.0 / 255.0);
        }
        out
    }

    pub fn sample_nearest(&self, u: f32, v: f32) -> [f32; 4] {
        let x = ((u.rem_euclid(1.0) * (self.w as f32)) as usize) % self.w;
        let y = ((v.rem_euclid(1.0) * (self.h as f32)) as usize) % self.h;
        let c = self.rgba[y * self.w + x];
        [
            c[0] as f32 / 255.0,
            c[1] as f32 / 255.0,
            c[2] as f32 / 255.0,
            c[3] as f32 / 255.0,
        ]
    }
}

#[derive(Clone, Debug)]
pub struct VoodooTri {
    pub v: [GlideVertex; 3],
    pub tex_idx: usize,
    pub alpha_blend: bool,
    pub area2: f32,
    pub min_x: i32,
    pub max_x: i32,
    pub min_y: i32,
    pub max_y: i32,
}

#[derive(Clone, Debug, Default)]
pub struct VoodooStats {
    pub tris: usize,
    pub active_tiles: usize,
    pub pixels_shaded: usize,
    pub render_ms: f64,
}

/// Multi-core 16x16 tiled 3dfx Voodoo2 Glide software rasterizer.
pub struct Voodoo3dfxRasterizer {
    pub w: usize,
    pub h: usize,
    pub color: Vec<[u8; 4]>,
    pub zbuf: Vec<f32>,
    pub textures: Vec<GlideTexture>,
    pub tris: Vec<VoodooTri>,
    pub stats: VoodooStats,
}

const VOODOO_DITHER_4X4: [[f32; 4]; 4] = [
    [-0.50, 0.25, -0.31, 0.44],
    [0.50, -0.25, 0.31, -0.44],
    [-0.19, 0.44, -0.50, 0.19],
    [0.19, -0.44, 0.50, -0.19],
];

impl Voodoo3dfxRasterizer {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            color: vec![[12, 16, 28, 255]; w * h],
            zbuf: vec![1.0_f32; w * h],
            textures: vec![
                GlideTexture::checker_checker_stone(128, 128, true),
                GlideTexture::checker_checker_stone(128, 128, false),
            ],
            tris: Vec::with_capacity(256),
            stats: VoodooStats::default(),
        }
    }

    pub fn resize(&mut self, w: usize, h: usize) {
        if self.w != w || self.h != h {
            self.w = w;
            self.h = h;
            self.color.resize(w * h, [12, 16, 28, 255]);
            self.zbuf.resize(w * h, 1.0);
        }
    }

    pub fn begin_frame(&mut self, clear_rgb: [u8; 3]) {
        self.tris.clear();
        self.color.fill([clear_rgb[0], clear_rgb[1], clear_rgb[2], 255]);
        self.zbuf.fill(1.0);
    }

    pub fn submit_triangle(&mut self, a: GlideVertex, b: GlideVertex, c: GlideVertex, tex_idx: usize, alpha_blend: bool) {
        let area2 = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if area2.abs() < 0.25 {
            return;
        }
        let min_x = a.x.min(b.x).min(c.x).floor().max(0.0) as i32;
        let max_x = a.x.max(b.x).max(c.x).ceil().min((self.w as f32) - 1.0) as i32;
        let min_y = a.y.min(b.y).min(c.y).floor().max(0.0) as i32;
        let max_y = a.y.max(b.y).max(c.y).ceil().min((self.h as f32) - 1.0) as i32;
        if min_x > max_x || min_y > max_y {
            return;
        }
        self.tris.push(VoodooTri {
            v: [a, b, c],
            tex_idx: tex_idx % self.textures.len().max(1),
            alpha_blend,
            area2,
            min_x,
            max_x,
            min_y,
            max_y,
        });
    }

    pub fn flush(&mut self, pool: &ParallelPool, cfg: &DosConfig) {
        let t0 = std::time::Instant::now();
        let w = self.w;
        let h = self.h;
        let tx_n = (w + 15) / 16;
        let ty_n = (h + 15) / 16;
        let total_tiles = tx_n * ty_n;
        let mut tile_tris: Vec<Vec<u32>> = vec![Vec::new(); total_tiles];
        for (ti, tri) in self.tris.iter().enumerate() {
            let x0 = (tri.min_x as usize) / 16;
            let x1 = (tri.max_x as usize) / 16;
            let y0 = (tri.min_y as usize) / 16;
            let y1 = (tri.max_y as usize) / 16;
            for ty in y0..=y1.min(ty_n.saturating_sub(1)) {
                for tx in x0..=x1.min(tx_n.saturating_sub(1)) {
                    tile_tris[ty * tx_n + tx].push(ti as u32);
                }
            }
        }
        let mut active_tiles: Vec<usize> = tile_tris
            .iter()
            .enumerate()
            .filter_map(|(i, v)| if v.is_empty() { None } else { Some(i) })
            .collect();
        if cfg.tdfx_tile_lpt_split {
            active_tiles.sort_unstable_by(|&a, &b| tile_tris[b].len().cmp(&tile_tris[a].len()));
        }

        let bilinear = cfg.tdfx_bilinear;
        let dither = cfg.tdfx_dither;
        let fog = cfg.tdfx_fog;
        let z24 = cfg.tdfx_zbuffer_24bit;
        let tris_ref = &self.tris;
        let texs_ref = &self.textures;
        let tile_tris_ref = &tile_tris;
        let active_ref = &active_tiles;
        let c_ptr = SendSlicePtr::new(&mut self.color);
        let z_ptr = SendSlicePtr::new(&mut self.zbuf);
        let px_count = std::sync::atomic::AtomicUsize::new(0);

        pool.par_for(active_ref.len(), 1, |js, je| {
            let mut local_px = 0usize;
            for ai in js..je {
                let tid = active_ref[ai];
                let tx = tid % tx_n;
                let ty = tid / tx_n;
                let px0 = tx * 16;
                let px1 = (px0 + 16).min(w);
                let py0 = ty * 16;
                let py1 = (py0 + 16).min(h);
                for &ti_u32 in &tile_tris_ref[tid] {
                    let tri = &tris_ref[ti_u32 as usize];
                    let xa = px0.max(tri.min_x as usize);
                    let xb = px1.min(tri.max_x as usize + 1);
                    let ya = py0.max(tri.min_y as usize);
                    let yb = py1.min(tri.max_y as usize + 1);
                    if xa >= xb || ya >= yb {
                        continue;
                    }
                    let inv_a = 1.0 / tri.area2;
                    let tex = &texs_ref[tri.tex_idx];
                    let [v0, v1, v2] = tri.v;
                    for py in ya..yb {
                        let y = (py as f32) + 0.5;
                        for px in xa..xb {
                            let x = (px as f32) + 0.5;
                            let e0 = ((v2.x - v1.x) * (y - v1.y) - (v2.y - v1.y) * (x - v1.x)) * inv_a;
                            let e1 = ((v0.x - v2.x) * (y - v2.y) - (v0.y - v2.y) * (x - v2.x)) * inv_a;
                            let e2 = ((v1.x - v0.x) * (y - v0.y) - (v1.y - v0.y) * (x - v0.x)) * inv_a;
                            if e0 < 0.0 || e1 < 0.0 || e2 < 0.0 {
                                continue;
                            }
                            let z = (v0.z * e0 + v1.z * e1 + v2.z * e2).clamp(0.0, 1.0);
                            let idx = py * w + px;
                            if z24 {
                                // SAFETY: disjoint 16x16 tile pixel ownership in parallel worker.
                                let cur_z = unsafe { *z_ptr.get_mut(idx) };
                                if z >= cur_z {
                                    continue;
                                }
                            }
                            let oow = (v0.oow * e0 + v1.oow * e1 + v2.oow * e2).max(1e-5);
                            let inv_w = 1.0 / oow;
                            let u = (v0.sow * e0 + v1.sow * e1 + v2.sow * e2) * inv_w;
                            let v = (v0.tow * e0 + v1.tow * e1 + v2.tow * e2) * inv_w;
                            let tc = if bilinear { tex.sample_bilinear(u, v) } else { tex.sample_nearest(u, v) };
                            let mut r = tc[0] * (v0.r * e0 + v1.r * e1 + v2.r * e2);
                            let mut g = tc[1] * (v0.g * e0 + v1.g * e1 + v2.g * e2);
                            let mut b = tc[2] * (v0.b * e0 + v1.b * e1 + v2.b * e2);
                            let alpha = (v0.a * e0 + v1.a * e1 + v2.a * e2) * tc[3];
                            if fog {
                                let fog_f = ((z - 0.15) * 1.15).clamp(0.0, 0.72);
                                r = r * (1.0 - fog_f) + 0.08 * fog_f;
                                g = g * (1.0 - fog_f) + 0.12 * fog_f;
                                b = b * (1.0 - fog_f) + 0.22 * fog_f;
                            }
                            if tri.alpha_blend && alpha < 0.99 {
                                // SAFETY: exclusive tile pixel ownership.
                                let dst = unsafe { *c_ptr.get_mut(idx) };
                                r = r * alpha + (dst[0] as f32 / 255.0) * (1.0 - alpha);
                                g = g * alpha + (dst[1] as f32 / 255.0) * (1.0 - alpha);
                                b = b * alpha + (dst[2] as f32 / 255.0) * (1.0 - alpha);
                            } else if z24 {
                                // SAFETY: exclusive tile pixel ownership.
                                unsafe { z_ptr.write(idx, z); }
                            }
                            let d = if dither { VOODOO_DITHER_4X4[py & 3][px & 3] * (2.5 / 255.0) } else { 0.0 };
                            let out_px = [
                                ((r + d) * 255.0).clamp(0.0, 255.0) as u8,
                                ((g + d) * 255.0).clamp(0.0, 255.0) as u8,
                                ((b + d) * 255.0).clamp(0.0, 255.0) as u8,
                                255,
                            ];
                            // SAFETY: exclusive tile pixel ownership.
                            unsafe { c_ptr.write(idx, out_px); }
                            local_px += 1;
                        }
                    }
                }
            }
            px_count.fetch_add(local_px, std::sync::atomic::Ordering::Relaxed);
        });

        self.stats = VoodooStats {
            tris: self.tris.len(),
            active_tiles: active_tiles.len(),
            pixels_shaded: px_count.load(std::sync::atomic::Ordering::Relaxed),
            render_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }
}

pub struct DosVideoState {
    pub mode: DosVideoMode,
    pub text_buf: [u16; 2000],
    pub cursor_x: usize,
    pub cursor_y: usize,
    pub cur_attr: u8,
    pub vram_8bit: Vec<u8>, // 64KB linear Mode 13h / Mode X
    pub palette: [[u8; 3]; 256],
    pub ega_palette: [[u8; 3]; 16],
    pub vbe_lfb: Vec<u32>,
    pub vbe_w: usize,
    pub vbe_h: usize,
    pub dirty_tiles: Vec<BalTrit64>,
    pub hercules_persist: Vec<f32>,
    pub voodoo: Voodoo3dfxRasterizer,
}

impl Default for DosVideoState {
    fn default() -> Self {
        let mut pal = [[0u8; 3]; 256];
        for i in 0..16 {
            pal[i] = VGA_TEXT_PALETTE[i];
        }
        for i in 16..256 {
            let t = ((i - 16) as f32) / 239.0;
            pal[i] = [
                ((0.5 + 0.5 * (t * std::f32::consts::TAU).sin()) * 255.0) as u8,
                ((0.5 + 0.5 * (t * std::f32::consts::TAU + 2.094).sin()) * 255.0) as u8,
                ((0.5 + 0.5 * (t * std::f32::consts::TAU + 4.188).sin()) * 255.0) as u8,
            ];
        }
        let ega_regs: [u8; 16] = [0, 1, 2, 3, 4, 5, 20, 7, 56, 57, 58, 59, 60, 61, 62, 63];
        let mut ega_pal = [[0u8; 3]; 16];
        for (i, &r) in ega_regs.iter().enumerate() {
            ega_pal[i] = ega64_color(r);
        }
        let mut s = Self {
            mode: DosVideoMode::Text80x25,
            text_buf: [0x0720u16; 2000],
            cursor_x: 0,
            cursor_y: 0,
            cur_attr: 0x07,
            vram_8bit: vec![0u8; 64 * 1024],
            palette: pal,
            ega_palette: ega_pal,
            vbe_lfb: vec![0u32; 640 * 480],
            vbe_w: 640,
            vbe_h: 480,
            dirty_tiles: vec![BalTrit64::ZERO; 32],
            hercules_persist: Vec::new(),
            voodoo: Voodoo3dfxRasterizer::new(640, 480),
        };
        s.clear_text();
        s
    }
}

impl DosVideoState {
    pub fn set_mode(&mut self, mode: DosVideoMode) {
        self.mode = mode;
        match mode {
            DosVideoMode::Text80x25 => self.clear_text(),
            DosVideoMode::Hercules
            | DosVideoMode::Cga4
            | DosVideoMode::Tandy16
            | DosVideoMode::Ega16
            | DosVideoMode::Mode13h
            | DosVideoMode::ModeX => self.vram_8bit.fill(0),
            DosVideoMode::VesaVbe { w, h, .. } => {
                self.vbe_w = w.max(320);
                self.vbe_h = h.max(200);
                self.vbe_lfb.resize(self.vbe_w * self.vbe_h, 0);
            }
            DosVideoMode::Voodoo3dfx { w, h } => {
                self.voodoo.resize(w.max(320), h.max(240));
            }
        }
        for d in &mut self.dirty_tiles {
            *d = BalTrit64::new(u64::MAX, 0);
        }
    }

    pub fn clear_text(&mut self) {
        self.text_buf.fill(((self.cur_attr as u16) << 8) | 0x20);
        self.cursor_x = 0;
        self.cursor_y = 0;
    }

    pub fn put_char_tty(&mut self, ch: u8) {
        match ch {
            b'\r' => self.cursor_x = 0,
            b'\n' => {
                self.cursor_x = 0;
                self.cursor_y += 1;
            }
            0x08 => {
                if self.cursor_x > 0 {
                    self.cursor_x -= 1;
                    self.text_buf[self.cursor_y * 80 + self.cursor_x] = ((self.cur_attr as u16) << 8) | 0x20;
                }
            }
            c => {
                if self.cursor_y < 25 {
                    self.text_buf[self.cursor_y * 80 + self.cursor_x] = ((self.cur_attr as u16) << 8) | (c as u16);
                }
                self.cursor_x += 1;
                if self.cursor_x >= 80 {
                    self.cursor_x = 0;
                    self.cursor_y += 1;
                }
            }
        }
        if self.cursor_y >= 25 {
            self.text_buf.copy_within(80..2000, 0);
            let blank = ((self.cur_attr as u16) << 8) | 0x20;
            self.text_buf[1920..2000].fill(blank);
            self.cursor_y = 24;
        }
    }

    pub fn print_str(&mut self, s: &str) {
        for &b in s.as_bytes() {
            if b == b'\n' {
                self.put_char_tty(b'\r');
            }
            self.put_char_tty(b);
        }
    }

    pub fn render_vbe_showcase(&mut self, t: f32, w: usize, h: usize) {
        self.set_mode(DosVideoMode::VesaVbe { w, h, bpp: 32 });
        for py in 0..h {
            let ny = (py as f32) / (h as f32) * 2.0 - 1.0;
            for px in 0..w {
                let nx = (px as f32) / (w as f32) * 2.0 - 1.0;
                let r2 = nx * nx + ny * ny;
                let hyp = hf_asinh_fast_f32(r2.sqrt() * 2.2 + t.sin() * 0.25);
                let wave = (nx * 9.0 + t * 2.0).sin() + (ny * 7.0 - t * 1.5).cos() + (hyp * 8.0).sin();
                let u = ((wave + 3.0) * (1.0 / 6.0)).clamp(0.0, 1.0);
                let r = ((0.5 + 0.5 * (u * std::f32::consts::TAU + 0.0).sin()) * 240.0) as u32;
                let g = ((0.5 + 0.5 * (u * std::f32::consts::TAU + 2.09).sin()) * 240.0) as u32;
                let b = ((0.5 + 0.5 * (u * std::f32::consts::TAU + 4.18).sin()) * 255.0) as u32;
                self.vbe_lfb[py * w + px] = (r << 16) | (g << 8) | b;
            }
        }
    }

    pub fn render_3dfx_voodoo_scene(&mut self, pool: &ParallelPool, t: f32, cfg: &DosConfig, w: usize, h: usize) {
        self.set_mode(DosVideoMode::Voodoo3dfx { w, h });
        self.voodoo.begin_frame([14, 22, 40]);
        let (wf, hf) = (w as f32, h as f32);
        let proj = |p: [f32; 3]| -> Option<GlideVertex> {
            let depth = p[2] + 3.6;
            if depth <= 0.4 {
                return None;
            }
            let oow = 1.0 / depth;
            let sx = wf * 0.5 + p[0] * oow * (wf * 0.65);
            let sy = hf * 0.5 - p[1] * oow * (wf * 0.65);
            let z = ((depth - 0.4) / 14.0).clamp(0.0, 0.99);
            Some(GlideVertex {
                x: sx,
                y: sy,
                z,
                oow,
                r: 1.0,
                g: 1.0,
                b: 1.0,
                a: 1.0,
                sow: 0.0,
                tow: 0.0,
            })
        };
        let rot_y = |p: [f32; 3], a: f32| -> [f32; 3] {
            let (s, c) = (a.sin(), a.cos());
            [p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c]
        };

        // Ground checker corridor
        let g_pts = [[-4.0, -1.2, -1.5], [4.0, -1.2, -1.5], [4.0, -1.2, 8.5], [-4.0, -1.2, 8.5]];
        let uvs = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]];
        let mut gp = Vec::with_capacity(4);
        for (i, &p) in g_pts.iter().enumerate() {
            if let Some(mut v) = proj(p) {
                v.sow = uvs[i][0] * v.oow;
                v.tow = uvs[i][1] * v.oow;
                v.r = 0.85;
                v.g = 0.92;
                v.b = 1.0;
                gp.push(v);
            }
        }
        if gp.len() == 4 {
            self.voodoo.submit_triangle(gp[0], gp[1], gp[2], 1, false);
            self.voodoo.submit_triangle(gp[0], gp[2], gp[3], 1, false);
        }

        // Rotating 3dfx textured cube
        let cube = [
            [-0.75, -0.75, -0.75],
            [0.75, -0.75, -0.75],
            [0.75, 0.75, -0.75],
            [-0.75, 0.75, -0.75],
            [-0.75, -0.75, 0.75],
            [0.75, -0.75, 0.75],
            [0.75, 0.75, 0.75],
            [-0.75, 0.75, 0.75],
        ];
        let faces = [
            ([0, 1, 2, 3], [1.0, 0.95, 0.85]),
            ([5, 4, 7, 6], [0.90, 0.95, 1.0]),
            ([4, 0, 3, 7], [0.95, 0.85, 0.90]),
            ([1, 5, 6, 2], [0.85, 1.0, 0.95]),
            ([3, 2, 6, 7], [1.0, 1.0, 0.92]),
        ];
        let f_uv = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        for (fi, (idx4, tint)) in faces.iter().enumerate() {
            let mut fv = Vec::with_capacity(4);
            for (k, &vi) in idx4.iter().enumerate() {
                let pr = rot_y(cube[vi], t);
                let pt = [pr[0], pr[1] + 0.15 * (t * 2.0).sin(), pr[2] + 0.4];
                if let Some(mut v) = proj(pt) {
                    v.sow = f_uv[k][0] * v.oow;
                    v.tow = f_uv[k][1] * v.oow;
                    v.r = tint[0];
                    v.g = tint[1];
                    v.b = tint[2];
                    fv.push(v);
                }
            }
            if fv.len() == 4 {
                let ti = fi & 1;
                self.voodoo.submit_triangle(fv[0], fv[1], fv[2], ti, false);
                self.voodoo.submit_triangle(fv[0], fv[2], fv[3], ti, false);
            }
        }

        // Alpha-blended stained energy quad in front (Voodoo2 chroma/alpha showcase)
        let q_pts = [[-1.1, -0.45, -0.9], [1.1, -0.45, -0.9], [1.1, 0.65, -0.9], [-1.1, 0.65, -0.9]];
        let mut qv = Vec::with_capacity(4);
        for (k, &p) in q_pts.iter().enumerate() {
            let rp = rot_y(p, -t * 0.65);
            if let Some(mut v) = proj([rp[0] + 0.85, rp[1] + 0.1, rp[2] + 0.8]) {
                v.sow = f_uv[k][0] * v.oow;
                v.tow = f_uv[k][1] * v.oow;
                v.r = 0.4;
                v.g = 1.0;
                v.b = 0.85;
                v.a = 0.42;
                qv.push(v);
            }
        }
        if qv.len() == 4 {
            self.voodoo.submit_triangle(qv[0], qv[1], qv[2], 1, true);
            self.voodoo.submit_triangle(qv[0], qv[2], qv[3], 1, true);
        }

        self.voodoo.flush(pool, cfg);
    }

    /// Populates `vram_8bit` with rich geometric/palette test artwork for any retro video mode.
    pub fn render_crt_showcase(&mut self, mode: DosVideoMode, t: f32) {
        self.set_mode(mode);
        let shift = (t * 28.0) as usize;
        match mode {
            DosVideoMode::Hercules => {
                let n = self.vram_8bit.len();
                for y in 0..348usize {
                    let sy = y / 2;
                    for x in 0..320usize {
                        let ring = ((x as i32 - 160).pow(2) + (sy as i32 - 87).pow(2)) as usize;
                        let checker = ((x / 12) + (sy / 8)) & 1 == 0;
                        let diag = ((x + y + shift) % 24) < 3;
                        let val = if diag || (ring > 1800 && ring < 2500) || (sy > 130 && checker) {
                            1
                        } else {
                            0
                        };
                        self.vram_8bit[(y * 180 + x / 2) % n] = val;
                    }
                }
            }
            DosVideoMode::Cga4 => {
                for y in 0..200usize {
                    for x in 0..320usize {
                        // Top half: 4-color bars; middle: NTSC artifact checker stripes; bottom: horizon wave
                        let val = if y < 60 {
                            (x / 80) as u8 & 3
                        } else if y < 130 {
                            let pat = (x + (y / 20) * 3) % 4;
                            if (x / 16) % 2 == 0 {
                                if pat < 2 { 3 } else { 0 }
                            } else if pat == 0 || pat == 2 {
                                3
                            } else {
                                1
                            }
                        } else {
                            let wave = ((x + shift) / 8 + y / 6) & 3;
                            wave as u8
                        };
                        self.vram_8bit[y * 320 + x] = val;
                    }
                }
            }
            DosVideoMode::Tandy16 | DosVideoMode::Ega16 => {
                for y in 0..200usize {
                    for x in 0..320usize {
                        let val = if y < 50 {
                            ((x * 16) / 320) as u8
                        } else if y < 140 {
                            let dx = x as i32 - 160;
                            let dy = y as i32 - 95;
                            let rad = ((dx * dx + dy * dy) as f32).sqrt() as usize;
                            (((rad / 8) + shift / 4) % 16) as u8
                        } else {
                            (((x + shift) / 16 + (y / 12)) % 16) as u8
                        };
                        self.vram_8bit[y * 320 + x] = val;
                    }
                }
            }
            DosVideoMode::Mode13h | DosVideoMode::ModeX => {
                let h = if matches!(mode, DosVideoMode::ModeX) { 240usize } else { 200usize };
                let n = self.vram_8bit.len();
                for y in 0..h {
                    for x in 0..320usize {
                        let val = if y < 32 {
                            // Top 6-bit->8-bit palette spectrum bar (indices 16..255)
                            (16 + ((x * 239) / 319)) as u8
                        } else if y < h - 36 {
                            let nx = (x as f32 - 160.0) * 0.025;
                            let ny = (y as f32 - (h as f32 * 0.5)) * 0.028;
                            let pl = ((nx * 2.2 + t).sin() + (ny * 2.5 - t * 0.8).cos()
                                + ((nx * nx + ny * ny).sqrt() * 3.0).sin())
                                * 0.333;
                            (16.0 + ((pl + 1.0) * 0.5).clamp(0.0, 1.0) * 239.0) as u8
                        } else {
                            (((x + shift) / 10 + y / 8) % 16) as u8
                        };
                        self.vram_8bit[(y * 320 + x) % n] = val;
                    }
                }
            }
            _ => {}
        }
    }

    pub fn present_source_rgb(&mut self, dst_w: usize, dst_h: usize, out_rgba: &mut [u8], cfg: &DosConfig) {
        self.present_source_rgb_pooled(dst_w, dst_h, out_rgba, cfg, None);
    }

    pub fn present_source_rgb_pooled(
        &mut self,
        dst_w: usize,
        dst_h: usize,
        out_rgba: &mut [u8],
        cfg: &DosConfig,
        pool: Option<&ParallelPool>,
    ) {
        if out_rgba.len() < dst_w * dst_h * 4 || dst_w == 0 || dst_h == 0 {
            return;
        }
        let (src_w, src_h, mode_kind) = match self.mode {
            DosVideoMode::Text80x25 => (640usize, 400usize, DosVideoModeKind::Text80x25),
            DosVideoMode::Hercules => (720usize, 348usize, DosVideoModeKind::Hercules),
            DosVideoMode::Cga4 => (320usize, 200usize, DosVideoModeKind::Cga4),
            DosVideoMode::Tandy16 => (320usize, 200usize, DosVideoModeKind::Tandy16),
            DosVideoMode::Ega16 => (640usize, 350usize, DosVideoModeKind::Ega16),
            DosVideoMode::Mode13h => (320usize, 200usize, DosVideoModeKind::Mode13h),
            DosVideoMode::ModeX => (320usize, 240usize, DosVideoModeKind::ModeX),
            DosVideoMode::VesaVbe { w, h, .. } => (w.max(1), h.max(1), DosVideoModeKind::VesaVbe),
            DosVideoMode::Voodoo3dfx { w, h } => (w.max(1), h.max(1), DosVideoModeKind::Voodoo3dfx),
        };
        let (herc_fg, herc_bg) = hercules_phosphor_rgb(&cfg.hercules_phosphor);

        let mut src_rgb = vec![[0u8; 3]; src_w * src_h];
        match self.mode {
            DosVideoMode::Text80x25 => {
                for sy in 0..400usize {
                    let row = sy / 16;
                    let gy = (sy % 16) * 7 / 16;
                    for sx in 0..640usize {
                        let col = sx / 8;
                        let cell = self.text_buf[row * 80 + col];
                        let ch = (cell & 0xFF) as u8;
                        let attr = (cell >> 8) as u8;
                        let fg = CGA_BROWN_FIX_PALETTE[(attr & 0x0F) as usize];
                        let bg = CGA_BROWN_FIX_PALETTE[((attr >> 4) & 0x0F) as usize];
                        let gx = (sx % 8) * 5 / 8;
                        let bits = glyph_row(ch, gy);
                        let cursor_on = row == self.cursor_y && col == self.cursor_x && (sy % 16) >= 13;
                        let on = cursor_on || (((bits >> (4 - gx)) & 1) != 0);
                        src_rgb[sy * 640 + sx] = if on { fg } else { bg };
                    }
                }
            }
            DosVideoMode::Hercules => {
                let n = self.vram_8bit.len();
                for sy in 0..348usize {
                    for sx in 0..720usize {
                        let idx = self.vram_8bit[(sy * 180 + (sx / 4)) % n];
                        src_rgb[sy * 720 + sx] = if (idx & 1) != 0 { herc_fg } else { herc_bg };
                    }
                }
            }
            DosVideoMode::Cga4 => {
                let n = self.vram_8bit.len();
                for i in 0..(320 * 200) {
                    let idx = self.vram_8bit[i % n];
                    src_rgb[i] = CGA4_PALETTE[(idx & 0x03) as usize];
                }
            }
            DosVideoMode::Tandy16 => {
                let n = self.vram_8bit.len();
                for i in 0..(320 * 200) {
                    let idx = self.vram_8bit[i % n];
                    src_rgb[i] = CGA_BROWN_FIX_PALETTE[(idx & 0x0F) as usize];
                }
            }
            DosVideoMode::Ega16 => {
                let n = self.vram_8bit.len();
                for sy in 0..350usize {
                    let y2 = (sy * 200 / 350).min(199);
                    for sx in 0..640usize {
                        let x2 = sx / 2;
                        let idx = self.vram_8bit[(y2 * 320 + x2) % n];
                        src_rgb[sy * 640 + sx] = self.ega_palette[(idx & 0x0F) as usize];
                    }
                }
            }
            DosVideoMode::Mode13h | DosVideoMode::ModeX => {
                let n = self.vram_8bit.len();
                for i in 0..(src_w * src_h) {
                    let idx = self.vram_8bit[i % n];
                    src_rgb[i] = self.palette[idx as usize];
                }
            }
            DosVideoMode::VesaVbe { w, h, .. } => {
                for i in 0..(w * h) {
                    let c = self.vbe_lfb.get(i).copied().unwrap_or(0);
                    src_rgb[i] = [((c >> 16) & 0xFF) as u8, ((c >> 8) & 0xFF) as u8, (c & 0xFF) as u8];
                }
            }
            DosVideoMode::Voodoo3dfx { w, h } => {
                for i in 0..(w * h) {
                    let c = self.voodoo.color.get(i).copied().unwrap_or([0, 0, 0, 255]);
                    src_rgb[i] = [c[0], c[1], c[2]];
                }
            }
        }

        upscale_and_apply_crt_rgba(
            &src_rgb,
            src_w,
            src_h,
            dst_w,
            dst_h,
            out_rgba,
            mode_kind,
            cfg,
            pool,
            Some(&mut self.hercules_persist),
        );
    }

    /// Renders the active DOS video mode directly at full native monitor aspect-fit resolution.
    pub fn render_fullscreen_aspect_fit(
        &mut self,
        win_w: usize,
        win_h: usize,
        out_rgba: &mut Vec<u8>,
        cfg: &DosConfig,
        pool: &ParallelPool,
    ) -> (usize, usize) {
        let (fs_w, fs_h) = compute_fullscreen_aspect_fit_dims(
            self.mode,
            win_w,
            win_h,
            cfg.aspect_correct,
            &cfg.fullscreen_scale,
        );
        let needed = fs_w.saturating_mul(fs_h).saturating_mul(4);
        if out_rgba.len() != needed {
            out_rgba.resize(needed, 0);
        }
        self.present_source_rgb_pooled(fs_w, fs_h, out_rgba, cfg, Some(pool));
        (fs_w, fs_h)
    }
}

/// Computes full-resolution display dimensions `(dst_w, dst_h)` covering the full monitor
/// aspect-fit rectangle for any `DosVideoMode` without non-native stretch blur.
pub fn compute_fullscreen_aspect_fit_dims(
    mode: DosVideoMode,
    win_w: usize,
    win_h: usize,
    aspect_correct: bool,
    scale_mode: &str,
) -> (usize, usize) {
    let ww = win_w.clamp(320, 3840);
    let wh = win_h.clamp(200, 2160);
    let (src_w, src_h) = match mode {
        DosVideoMode::Text80x25 => (640usize, 400usize),
        DosVideoMode::Hercules => (720usize, 348usize),
        DosVideoMode::Cga4 | DosVideoMode::Tandy16 | DosVideoMode::Mode13h => (320usize, 200usize),
        DosVideoMode::Ega16 => (640usize, 350usize),
        DosVideoMode::ModeX => (320usize, 240usize),
        DosVideoMode::VesaVbe { w, h, .. } => (w.max(320), h.max(200)),
        DosVideoMode::Voodoo3dfx { w, h } => (w.max(320), h.max(240)),
    };
    let (ar_w, ar_h) = if aspect_correct {
        match mode {
            DosVideoMode::VesaVbe { w, h, .. } if w.max(1) * 3 > h.max(1) * 4 => (w.max(1), h.max(1)),
            _ => (4usize, 3usize),
        }
    } else {
        (src_w, src_h)
    };
    match scale_mode.trim().to_ascii_lowercase().as_str() {
        "fill" => (ww, wh),
        "integer" if wh >= src_h => {
            let k = (wh / src_h).max(1);
            let h = (src_h * k).min(wh);
            let w = ((h * ar_w + ar_h / 2) / ar_h).max(1).min(ww);
            (w, h)
        }
        _ => {
            let fit_w = (wh * ar_w + ar_h / 2) / ar_h;
            if fit_w <= ww {
                (fit_w.max(1), wh)
            } else {
                let fit_h = (ww * ar_h + ar_w / 2) / ar_w;
                (ww, fit_h.max(1))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dos_video_modes_crt_and_3dfx_zbuffer_work_cleanly() {
        let mut cfg = DosConfig::default();
        let mut vid = DosVideoState::default();
        vid.print_str("MS-DOS 4.10 READY");
        let mut buf = vec![0u8; 320 * 200 * 4];
        vid.present_source_rgb(320, 200, &mut buf, &cfg);
        assert!(buf.chunks_exact(4).any(|p| p[0] > 100 && p[1] > 100));

        vid.set_mode(DosVideoMode::Cga4);
        for dy in 4..20 {
            for dx in 10..32 {
                vid.vram_8bit[dy * 320 + dx] = 2;
            }
        }
        vid.present_source_rgb(320, 200, &mut buf, &cfg);
        assert!(buf[(10 * 320 + 20) * 4] > 160);
        cfg.scaler = "none".into();
        vid.present_source_rgb(320, 200, &mut buf, &cfg);
        assert!(buf[(10 * 320 + 20) * 4] > 240);
        cfg.scaler = "crt_hyperfocal".into();

        vid.set_mode(DosVideoMode::Mode13h);
        vid.render_crt_showcase(DosVideoMode::Mode13h, 0.2);
        let pool = ParallelPool::new(Some(2));
        vid.present_source_rgb_pooled(640, 400, &mut vec![0u8; 640 * 400 * 4], &cfg, Some(&pool));

        vid.render_vbe_showcase(0.5, 320, 200);
        vid.present_source_rgb(320, 200, &mut buf, &cfg);
        assert!(buf.chunks_exact(4).any(|p| p[2] > 50));

        vid.render_3dfx_voodoo_scene(&pool, 0.7, &cfg, 320, 240);
        assert!(vid.voodoo.stats.tris > 0);
        assert!(vid.voodoo.stats.pixels_shaded > 1000);
        assert!(vid.voodoo.zbuf.iter().any(|&z| z < 0.99));
    }

    #[test]
    fn fullscreen_aspect_fit_dims_cover_full_monitor_resolution() {
        assert_eq!(compute_fullscreen_aspect_fit_dims(DosVideoMode::Mode13h, 1920, 1080, true, "aspect"), (1440, 1080));
        assert_eq!(compute_fullscreen_aspect_fit_dims(DosVideoMode::Voodoo3dfx { w: 640, h: 480 }, 2560, 1440, true, "aspect"), (1920, 1440));
        assert_eq!(compute_fullscreen_aspect_fit_dims(DosVideoMode::Mode13h, 1920, 1080, true, "fill"), (1920, 1080));
        assert_eq!(compute_fullscreen_aspect_fit_dims(DosVideoMode::Mode13h, 1920, 1080, false, "aspect"), (1728, 1080));

        let cfg = DosConfig::default();
        let pool = ParallelPool::new(Some(2));
        let mut vid = DosVideoState::default();
        vid.render_crt_showcase(DosVideoMode::Mode13h, 0.2);
        let mut fs_rgba = Vec::new();
        let (fw, fh) = vid.render_fullscreen_aspect_fit(1920, 1080, &mut fs_rgba, &cfg, &pool);
        assert_eq!((fw, fh), (1440, 1080));
        assert_eq!(fs_rgba.len(), 1440 * 1080 * 4);
        assert!(fs_rgba.chunks_exact(4).any(|p| p[0] > 140 || p[1] > 140));
        assert!(fs_rgba.chunks_exact(4).all(|p| p[3] == 255));
    }
}
