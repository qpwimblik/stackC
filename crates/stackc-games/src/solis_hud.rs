//! Minimal Translucent Zen HUD Overlay for `Solis Drift` (`src/solis_hud.rs`).
//!
//! Pure Rust `std`, zero circular dependencies (`fan_out = 2`).

use stackc::solis_world::{GameState, CAMERA_MODE_NAMES, FOCAL_PRESETS, MOODS};
use stackc::win_gdi_hud::{draw_text_rgba, fill_rect_rgba};

#[derive(Clone, Copy)]
pub enum HudAction {
    NextMood,
    NextFocal,
    NextCam,
    ToggleZen,
    ToggleRenderer,
    ToggleAudio,
    ToggleHud,
}

struct HitRect {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    act: HudAction,
}

pub struct HudOverlay {
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<u8>,
    hits: Vec<HitRect>,
    pub gen: u64,
    pub uploaded_gen: u64,
}

impl Default for HudOverlay {
    fn default() -> Self {
        Self::new()
    }
}

impl HudOverlay {
    pub fn new() -> Self {
        Self {
            w: 0,
            h: 0,
            rgba: Vec::new(),
            hits: Vec::with_capacity(12),
            gen: 1,
            uploaded_gen: 0,
        }
    }

    fn fill_rect(&mut self, x: i32, y: i32, rw: i32, rh: i32, col: [u8; 4]) {
        fill_rect_rgba(&mut self.rgba, self.w, self.h, x, y, x + rw, y + rh, col, false);
    }

    fn fill_rect_glass(&mut self, x: i32, y: i32, rw: i32, rh: i32, col: [u8; 4]) {
        let x0 = x.max(0) as usize;
        let y0 = y.max(0) as usize;
        let x1 = ((x + rw).min(self.w as i32)).max(0) as usize;
        let y1 = ((y + rh).min(self.h as i32)).max(0) as usize;
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let h_span = y1 - y0;
        for py in y0..y1 {
            let dy_top = py - y0;
            let dy_bot = (y1 - 1) - py;
            let edge_d = dy_top.min(dy_bot);
            let ramp = match edge_d {
                0 => 0.22_f32,
                1 => 0.50,
                2 => 0.78,
                3 => 0.92,
                _ => 1.0,
            };
            let a = if h_span >= 8 { ((col[3] as f32) * ramp).round() as u8 } else { col[3] };
            let px_row: [u8; 4] = [col[0], col[1], col[2], a];
            let row = &mut self.rgba[(py * self.w + x0) * 4..(py * self.w + x1) * 4];
            for chunk in row.chunks_exact_mut(4) {
                chunk.copy_from_slice(&px_row);
            }
        }
    }

    fn draw_text(&mut self, x: i32, y: i32, s: &str, col: [u8; 4], scale: i32) {
        draw_text_rgba(&mut self.rgba, self.w, self.h, x, y, scale, s, col, false, false, false);
    }

    fn button(&mut self, x: i32, y: i32, bw: i32, bh: i32, label: &str, active: bool, act: HudAction) {
        let bg = if active { [38, 120, 128, 106] } else { [14, 22, 34, 72] };
        let fg = if active { [230, 252, 248, 240] } else { [228, 236, 244, 230] };
        self.fill_rect_glass(x, y, bw, bh, bg);
        let tw = (label.len() as i32) * 12;
        self.draw_text(x + (bw - tw) / 2, y + (bh - 14) / 2, label, fg, 2);
        self.hits.push(HitRect { x, y, w: bw, h: bh, act });
    }

    pub fn rebuild(&mut self, w: usize, h: usize, game: &GameState, threads: usize) {
        if self.w != w || self.h != h {
            self.w = w;
            self.h = h;
            self.rgba.resize(w * h * 4, 0);
        }
        self.rgba.fill(0);
        self.hits.clear();

        if !game.hud_visible {
            self.gen += 1;
            return;
        }

        // Feathered translucent glass badge (<=348px width avoids scanline tear spikes)
        self.fill_rect_glass(14, 14, 348, 86, [12, 20, 32, 78]);
        self.draw_text(24, 21, "SOLIS DRIFT // ECSTATICA-HF", [170, 235, 222, 240], 2);

        let mood_name = MOODS[game.mood_idx % MOODS.len()].name;
        let cam_name = CAMERA_MODE_NAMES[game.cam_mode % CAMERA_MODE_NAMES.len()];
        let mins = (game.lap_time / 60.0).floor() as usize;
        let secs = game.lap_time - (mins as f32) * 60.0;
        let l1 = format!(
            "P{}/4 | LAP {} | {:02}:{:04.1} | R {}/18",
            game.race_pos, game.lap, mins, secs, game.harmony_rings
        );
        self.draw_text(24, 41, &l1, [238, 242, 246, 235], 1);

        let state_tag = if game.pad_boost_timer > 0.05 {
            "PAD! "
        } else if game.is_airborne {
            "AIR! "
        } else if game.is_drafting {
            "DRAFT "
        } else if game.drift_slip.abs() > 0.08 {
            "DRIFT "
        } else {
            ""
        };
        let l2 = format!(
            "{:.0} KM/H | {:.1}G | BOOST {:.0}% | {}4800u",
            game.speed_kmh,
            game.g_force_lat.abs(),
            game.boost_charge * 100.0,
            state_tag
        );
        self.draw_text(24, 54, &l2, [196, 228, 234, 225], 1);

        let mode_tag = if game.use_cpu_renderer { "CPU" } else { "GL33" };
        let l3 = format!("{} | {} {}T | {}", cam_name, mode_tag, threads, mood_name);
        self.draw_text(24, 67, &l3, [158, 192, 208, 210], 1);

        // Clean feathered boost gauge bar inside badge
        self.fill_rect(24, 82, 220, 4, [24, 38, 52, 130]);
        let bar_w = ((220.0 * game.boost_charge.clamp(0.0, 1.0)).round() as i32).max(2);
        let bar_col = if game.pad_boost_timer > 0.05 {
            [255, 220, 110, 185]
        } else if game.is_drafting {
            [120, 248, 255, 175]
        } else {
            [112, 225, 212, 145]
        };
        self.fill_rect(24, 82, bar_w, 4, bar_col);

        let bx = (w as i32) - 564;
        if bx > 400 {
            self.button(bx, 20, 102, 26, "MOOD[M]", false, HudAction::NextMood);
            self.button(bx + 108, 20, 106, 26, "FOCAL[F]", false, HudAction::NextFocal);
            self.button(bx + 220, 20, 92, 26, "CAM[C]", false, HudAction::NextCam);
            self.button(bx + 318, 20, 90, 26, "ZEN[Z]", game.zen_autopilot, HudAction::ToggleZen);
            self.button(bx + 414, 20, 74, 26, "CPU[R]", game.use_cpu_renderer, HudAction::ToggleRenderer);
            self.button(bx + 494, 20, 58, 26, "MUTE", game.audio_muted, HudAction::ToggleAudio);
        }

        // Compact 84x84 feathered translucent circuit minimap (bottom-right)
        if w >= 640 && h >= 360 {
            let mw = 84_i32;
            let mx = (w as i32) - mw - 16;
            let my = (h as i32) - mw - 16;
            self.fill_rect_glass(mx, my, mw, mw, [12, 20, 32, 72]);
            let nodes = &game.track.nodes;
            if !nodes.is_empty() {
                let mut min_x = f32::MAX;
                let mut max_x = f32::MIN;
                let mut min_z = f32::MAX;
                let mut max_z = f32::MIN;
                for nd in nodes.iter().step_by(4) {
                    min_x = min_x.min(nd.pos[0]);
                    max_x = max_x.max(nd.pos[0]);
                    min_z = min_z.min(nd.pos[2]);
                    max_z = max_z.max(nd.pos[2]);
                }
                let span = (max_x - min_x).max(max_z - min_z).max(1.0);
                let cx0 = mx as f32 + (mw as f32) * 0.5;
                let cy0 = my as f32 + (mw as f32) * 0.5;
                let mid_x = 0.5 * (min_x + max_x);
                let mid_z = 0.5 * (min_z + max_z);
                let map_scale = ((mw - 18) as f32) / span;
                let map_pt = |px: f32, pz: f32| -> (i32, i32) {
                    (
                        (cx0 + (px - mid_x) * map_scale).round() as i32,
                        (cy0 + (pz - mid_z) * map_scale).round() as i32,
                    )
                };
                for nd in nodes.iter().step_by(3) {
                    let (ux, uy) = map_pt(nd.pos[0], nd.pos[2]);
                    self.fill_rect(ux - 1, uy - 1, 2, 2, [215, 225, 232, 165]);
                }
                let comp_c = [[235, 118, 96, 235], [96, 170, 240, 235], [96, 224, 188, 235]];
                for (ci, &(cs, _)) in game.companions.iter().enumerate() {
                    let (cn, _) = game.track.sample(cs);
                    let (cx, cy) = map_pt(cn.pos[0], cn.pos[2]);
                    self.fill_rect(cx - 2, cy - 2, 4, 4, comp_c[ci % comp_c.len()]);
                }
                let (kx, ky) = map_pt(game.kart_pos[0], game.kart_pos[2]);
                self.fill_rect(kx - 3, ky - 3, 6, 6, [120, 252, 236, 250]);
            }
        }
        self.gen += 1;
    }

    pub fn hit_test(&self, x: i32, y: i32) -> Option<HudAction> {
        for r in &self.hits {
            if x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h {
                return Some(r.act);
            }
        }
        None
    }
}

pub fn solis_focal_preset_count() -> usize {
    FOCAL_PRESETS.len()
}
