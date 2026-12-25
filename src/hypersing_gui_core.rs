//! HyperSing Studio 1.0 Software-Rendered Piano-Roll, Karaoke & Autotune Canvas (`1120x720`).
//!
//! Pure Rust `std` + `win_gdi_hud`, zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`, `fan_out = 2`.

use crate::hypersing_engine::{
    sing_align_lyrics_to_notes, sing_build_demo_midi, sing_hz_to_midi, sing_parse_smf_midi,
    sing_render_project, sing_root_name, MidiSong, SingConfig, SingHarmonyMode, SingRenderResult,
    DEMO_HYPERSING_LYRICS,
};
use crate::win_gdi_hud::{
    compute_viewport_rect, draw_text_rgba, fill_rect_rgba, stroke_rect_rgba,
};

pub const SING_W: usize = 1120;
pub const SING_H: usize = 720;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SingRect {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

impl SingRect {
    #[inline]
    pub fn contains_pt(self, x: i32, y: i32) -> bool {
        x >= self.x0 && x <= self.x1 && y >= self.y0 && y <= self.y1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HyperSingAction {
    NoOp,
    LoadMidi,
    LoadSound,
    LoadLyricsTxt,
    LoadDemoSong,
    ExportWav,
    SingAndPlay,
    StopPlayback,
    ToggleLoop,
    CycleVoiceMode,
    CycleScale,
    CycleRootKey,
    CycleRetuneSpeed,
    CycleHarmony,
    CycleFormant,
    CycleVibrato,
    CycleBackingMix,
    ToggleHiFi48k,
    CycleLeadTrack,
}

pub struct HyperSingGuiState {
    pub cfg: SingConfig,
    pub midi: Option<MidiSong>,
    pub sound_pcm: Option<(Vec<f32>, u32)>,
    pub sound_label: String,
    pub lyrics: String,
    pub rendered: Option<SingRenderResult>,
    pub playing: bool,
    pub rendering_busy: bool,
    pub loop_play: bool,
    pub playhead_sec: f64,
    pub status_line: String,
    pub hover_xy: Option<(i32, i32)>,
    pub hit_zones: Vec<(SingRect, HyperSingAction)>,
    pub rgba: Vec<u8>,
}

impl HyperSingGuiState {
    pub fn new_with_demo() -> Self {
        let mid_bytes = sing_build_demo_midi();
        let midi = sing_parse_smf_midi(&mid_bytes, "Demo_C_Major.mid").ok();
        let lyrics = DEMO_HYPERSING_LYRICS.to_string();
        let cfg = SingConfig::default();
        let rendered = midi
            .as_ref()
            .and_then(|s| sing_render_project(Some(s), None, &lyrics, &cfg).ok());
        let mut st = Self {
            cfg,
            midi,
            sound_pcm: None,
            sound_label: "None".to_string(),
            lyrics,
            rendered,
            playing: false,
            rendering_busy: false,
            loop_play: false,
            playhead_sec: 0.0,
            status_line: "Demo loaded (Demo_C_Major.mid) — Type or load .txt lyrics & click SING & PLAY!".to_string(),
            hover_xy: None,
            hit_zones: Vec::with_capacity(24),
            rgba: vec![0u8; SING_W * SING_H * 4],
        };
        st.draw_hypersing_dashboard();
        st
    }

    pub fn sing_hit_test(&self, sx: i32, sy: i32) -> HyperSingAction {
        for (rect, act) in &self.hit_zones {
            if rect.contains_pt(sx, sy) {
                return *act;
            }
        }
        HyperSingAction::NoOp
    }

    fn push_sing_btn(
        &mut self,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        label: &str,
        active: bool,
        accent: [u8; 4],
        act: HyperSingAction,
    ) {
        let hovered = self.hover_xy.map(|(hx, hy)| hx >= x0 && hx <= x1 && hy >= y0 && hy <= y1).unwrap_or(false);
        let bg = if active {
            [accent[0] / 3 + 22, accent[1] / 3 + 28, accent[2] / 3 + 38, 255]
        } else if hovered {
            [36, 52, 76, 255]
        } else {
            [20, 30, 48, 255]
        };
        let border = if active || hovered { accent } else { [54, 74, 102, 255] };
        fill_rect_rgba(&mut self.rgba, SING_W, SING_H, x0, y0, x1, y1, bg, false);
        stroke_rect_rgba(&mut self.rgba, SING_W, SING_H, x0, y0, x1, y1, 1, border, false);
        let tw = (label.len() as i32) * 6;
        let tx = x0 + ((x1 - x0 - tw) / 2).max(4);
        let ty = y0 + ((y1 - y0 - 7) / 2).max(2);
        let fg = if active { [248, 252, 255, 255] } else { [214, 232, 248, 255] };
        draw_text_rgba(&mut self.rgba, SING_W, SING_H, tx, ty, 1, label, fg, true, true, false);
        self.hit_zones.push((SingRect { x0, y0, x1, y1 }, act));
    }

    fn draw_sing_card(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, title: &str, acc: [u8; 4]) {
        fill_rect_rgba(&mut self.rgba, SING_W, SING_H, x0, y0, x1, y1, [14, 21, 34, 255], false);
        stroke_rect_rgba(&mut self.rgba, SING_W, SING_H, x0, y0, x1, y1, 1, [42, 62, 92, 255], false);
        fill_rect_rgba(&mut self.rgba, SING_W, SING_H, x0 + 1, y0 + 1, x1 - 1, y0 + 24, [20, 31, 49, 255], false);
        fill_rect_rgba(&mut self.rgba, SING_W, SING_H, x0 + 1, y0 + 1, x0 + 5, y0 + 24, acc, false);
        draw_text_rgba(&mut self.rgba, SING_W, SING_H, x0 + 12, y0 + 7, 1, title, [225, 240, 255, 255], true, true, false);
    }

    pub fn draw_hypersing_dashboard(&mut self) {
        self.hit_zones.clear();
        fill_rect_rgba(&mut self.rgba, SING_W, SING_H, 0, 0, SING_W as i32, SING_H as i32, [9, 14, 24, 255], false);

        // Header strip
        fill_rect_rgba(&mut self.rgba, SING_W, SING_H, 0, 0, SING_W as i32, 54, [15, 23, 38, 255], false);
        draw_text_rgba(&mut self.rgba, SING_W, SING_H, 18, 12, 2, "HYPERSING STUDIO 1.0", [110, 238, 210, 255], true, true, false);
        let src_info = if let Some(ref m) = self.midi {
            format!("MIDI: {} ({} TRK | {:.0} BPM)", clip_sing(&m.title, 22), m.track_count, m.bpm)
        } else if !self.sound_label.is_empty() && self.sound_label != "None" {
            format!("SOUND: {}", clip_sing(&self.sound_label, 28))
        } else {
            "NO SOURCE".to_string()
        };
        draw_text_rgba(&mut self.rgba, SING_W, SING_H, 18, 34, 1, &src_info, [175, 218, 245, 255], true, true, false);

        self.push_sing_btn(360, 10, 498, 44, "LOAD .MID", self.midi.is_some(), [72, 185, 250, 255], HyperSingAction::LoadMidi);
        self.push_sing_btn(506, 10, 650, 44, "LOAD SOUND", self.sound_pcm.is_some(), [245, 185, 85, 255], HyperSingAction::LoadSound);
        self.push_sing_btn(658, 10, 796, 44, "LOAD .TXT", false, [165, 210, 250, 255], HyperSingAction::LoadLyricsTxt);
        self.push_sing_btn(804, 10, 946, 44, "DEMO SONG", false, [110, 235, 185, 255], HyperSingAction::LoadDemoSong);
        self.push_sing_btn(954, 10, 1104, 44, "EXPORT .WAV", false, [135, 245, 175, 255], HyperSingAction::ExportWav);

        // Piano Roll & Autotune Visualizer
        self.draw_sing_card(16, 62, 1104, 396, "AUTOTUNE PIANO ROLL, PITCH CONTOUR & KARAOKE ALIGNMENT", [64, 175, 230, 255]);
        let (rx0, ry0, rw, rh) = (26i32, 92i32, 1066i32, 252i32);
        fill_rect_rgba(&mut self.rgba, SING_W, SING_H, rx0, ry0, rx0 + rw, ry0 + rh, [10, 16, 28, 255], false);
        for oct_step in 1..6 {
            let gy = ry0 + (oct_step * rh) / 6;
            fill_rect_rgba(&mut self.rgba, SING_W, SING_H, rx0, gy, rx0 + rw, gy + 1, [24, 36, 56, 255], false);
        }

        let total_dur = self
            .rendered
            .as_ref()
            .map(|r| r.duration_sec)
            .or_else(|| self.midi.as_ref().map(|m| m.duration_sec))
            .unwrap_or(6.0)
            .max(1.0);

        if let Some(ref song) = self.midi {
            let lead_t = self.cfg.lead_track_override.unwrap_or(song.best_lead_track);
            for n in &song.notes {
                let nx0 = rx0 + (((n.start_sec / total_dur) * (rw as f64)) as i32).clamp(0, rw - 2);
                let nx1 = rx0 + ((((n.start_sec + n.dur_sec) / total_dur) * (rw as f64)) as i32).clamp(2, rw);
                let norm_p = (((n.note as i32) - 42) as f32 / 42.0).clamp(0.0, 1.0);
                let ny = ry0 + rh - 14 - ((norm_p * ((rh - 24) as f32)) as i32);
                let is_lead = n.track_idx == lead_t && n.channel != 9;
                let col = if is_lead { [48, 212, 168, 255] } else { [54, 88, 138, 255] };
                fill_rect_rgba(&mut self.rgba, SING_W, SING_H, nx0, ny, nx1.max(nx0 + 2), ny + 7, col, false);
            }
        }

        if let Some(ref res) = self.rendered {
            // Draw snapped/autotuned pitch trace
            let n_tr = res.tuned_pitch_curve.len();
            if n_tr > 0 {
                let step = (n_tr / 260).max(1);
                let mut i = 0usize;
                while i < n_tr {
                    let hz = res.tuned_pitch_curve[i];
                    if hz >= 65.0 {
                        let m = sing_hz_to_midi(hz as f64);
                        let norm_p = ((m - 42.0) / 42.0).clamp(0.0, 1.0);
                        let px = rx0 + (((i as f64) / (n_tr as f64)) * (rw as f64)) as i32;
                        let py = ry0 + rh - 12 - ((norm_p * ((rh - 24) as f64)) as i32);
                        fill_rect_rgba(&mut self.rgba, SING_W, SING_H, px, py - 1, (px + 4).min(rx0 + rw), py + 2, [120, 245, 255, 255], false);
                    }
                    i += step;
                }
            }
            // Karaoke syllables bar
            fill_rect_rgba(&mut self.rgba, SING_W, SING_H, 26, 352, 1092, 384, [18, 28, 44, 255], false);
            let mut sx = 34i32;
            for syl in &res.syllables {
                let cur = self.playing && self.playhead_sec >= syl.start_sec && self.playhead_sec <= syl.start_sec + syl.dur_sec;
                let col = if cur { [110, 250, 195, 255] } else { [185, 222, 245, 255] };
                if cur {
                    let w_hl = ((syl.text.len() as i32) * 6 + 6).max(16);
                    fill_rect_rgba(&mut self.rgba, SING_W, SING_H, sx - 2, 356, (sx + w_hl).min(1088), 380, [16, 86, 72, 255], false);
                }
                draw_text_rgba(&mut self.rgba, SING_W, SING_H, sx, 364, 1, &syl.text, col, true, true, false);
                sx += (syl.text.len() as i32) * 6 + 10;
                if sx > 1030 {
                    break;
                }
            }
        } else if let Some(ref song) = self.midi {
            let lead_t = self.cfg.lead_track_override.unwrap_or(song.best_lead_track);
            let (_, syls) = sing_align_lyrics_to_notes(&self.lyrics, song, lead_t);
            let mut sx = 34i32;
            for syl in syls.iter().take(24) {
                draw_text_rgba(&mut self.rgba, SING_W, SING_H, sx, 364, 1, &syl.text, [185, 222, 245, 255], true, true, false);
                sx += (syl.text.len() as i32) * 6 + 10;
                if sx > 1030 { break; }
            }
        }

        if self.playing && total_dur > 0.1 {
            let ph_x = rx0 + (((self.playhead_sec / total_dur) * (rw as f64)) as i32).clamp(0, rw - 2);
            fill_rect_rgba(&mut self.rgba, SING_W, SING_H, ph_x, ry0, ph_x + 2, ry0 + rh, [255, 115, 115, 255], false);
        }

        // Studio Autotune Controls (Row 1 + Row 2)
        self.draw_sing_card(16, 406, 1104, 554, "AUTOTUNE ENGINE, SCALE QUANTIZER, FORMANT, HARMONY & HI-FI MASTER", [110, 145, 220, 255]);
        let r1_y0 = 440;
        let r1_y1 = 486;
        let r2_y0 = 496;
        let r2_y1 = 542;
        let cols = [(28, 232), (242, 446), (456, 660), (670, 874), (884, 1092)];

        let v_lbl = format!("VOICE: {}", self.cfg.voice_mode.sing_mode_label());
        let s_lbl = format!("SCALE: {}", self.cfg.scale.sing_scale_label());
        let k_lbl = format!("ROOT KEY: {}", sing_root_name(self.cfg.root_pc));
        let rt_lbl = format!("RETUNE: {:.0} MS", self.cfg.retune_ms);
        let h_lbl = format!("HARMONY: {}", self.cfg.harmony.sing_harmony_label());

        self.push_sing_btn(cols[0].0, r1_y0, cols[0].1, r1_y1, &v_lbl, true, [95, 215, 245, 255], HyperSingAction::CycleVoiceMode);
        self.push_sing_btn(cols[1].0, r1_y0, cols[1].1, r1_y1, &s_lbl, false, [110, 235, 185, 255], HyperSingAction::CycleScale);
        self.push_sing_btn(cols[2].0, r1_y0, cols[2].1, r1_y1, &k_lbl, false, [110, 235, 185, 255], HyperSingAction::CycleRootKey);
        self.push_sing_btn(cols[3].0, r1_y0, cols[3].1, r1_y1, &rt_lbl, self.cfg.retune_ms <= 2.0, [245, 185, 95, 255], HyperSingAction::CycleRetuneSpeed);
        self.push_sing_btn(cols[4].0, r1_y0, cols[4].1, r1_y1, &h_lbl, self.cfg.harmony != SingHarmonyMode::Solo, [180, 145, 250, 255], HyperSingAction::CycleHarmony);

        let f_lbl = format!("FORMANT: {:.2}X", self.cfg.formant_shift);
        let vib_lbl = format!("VIBRATO: {:.0}%", self.cfg.vibrato_depth * 100.0);
        let bg_lbl = format!("BACKING: {:.0}%", self.cfg.backing_mix * 100.0);
        let hf_lbl = if self.cfg.hifi_master_48k { "48K HIFI: ON" } else { "48K HIFI: OFF" };
        let trk_n = self.midi.as_ref().map(|m| self.cfg.lead_track_override.unwrap_or(m.best_lead_track)).unwrap_or(0);
        let trk_lbl = format!("LEAD TRK: #{}", trk_n);

        self.push_sing_btn(cols[0].0, r2_y0, cols[0].1, r2_y1, &f_lbl, false, [120, 200, 245, 255], HyperSingAction::CycleFormant);
        self.push_sing_btn(cols[1].0, r2_y0, cols[1].1, r2_y1, &vib_lbl, false, [120, 200, 245, 255], HyperSingAction::CycleVibrato);
        self.push_sing_btn(cols[2].0, r2_y0, cols[2].1, r2_y1, &bg_lbl, false, [120, 200, 245, 255], HyperSingAction::CycleBackingMix);
        self.push_sing_btn(cols[3].0, r2_y0, cols[3].1, r2_y1, hf_lbl, self.cfg.hifi_master_48k, [95, 240, 175, 255], HyperSingAction::ToggleHiFi48k);
        self.push_sing_btn(cols[4].0, r2_y0, cols[4].1, r2_y1, &trk_lbl, false, [165, 210, 245, 255], HyperSingAction::CycleLeadTrack);

        // Bottom Lyrics Box Dock + Transport Controls
        self.draw_sing_card(16, 564, 1104, 684, "LYRICS (.TXT OR TYPE ANY WORDS) & TRANSPORT", [85, 195, 160, 255]);
        stroke_rect_rgba(&mut self.rgba, SING_W, SING_H, 20, 594, 784, 674, 1, [64, 96, 138, 255], false);
        draw_text_rgba(&mut self.rgba, SING_W, SING_H, 28, 606, 1, &clip_sing(&self.lyrics, 116), [195, 232, 250, 255], true, true, false);

        let sing_lbl = if self.rendering_busy {
            "RENDERING..."
        } else if self.playing {
            "SINGING..."
        } else {
            "SING & PLAY"
        };
        self.push_sing_btn(796, 594, 976, 674, sing_lbl, self.playing, [52, 225, 168, 255], HyperSingAction::SingAndPlay);
        self.push_sing_btn(984, 594, 1104, 630, "STOP", false, [245, 110, 110, 255], HyperSingAction::StopPlayback);
        self.push_sing_btn(984, 638, 1104, 674, if self.loop_play { "LOOP: ON" } else { "LOOP: OFF" }, self.loop_play, [95, 195, 245, 255], HyperSingAction::ToggleLoop);

        // Bottom status bar
        fill_rect_rgba(&mut self.rgba, SING_W, SING_H, 0, 690, SING_W as i32, SING_H as i32, [14, 21, 34, 255], false);
        draw_text_rgba(&mut self.rgba, SING_W, SING_H, 16, 698, 1, &clip_sing(&self.status_line, 168), [145, 242, 195, 255], true, true, false);
    }
}

pub fn sing_map_client(cx: i32, cy: i32, win_w: i32, win_h: i32) -> Option<(i32, i32)> {
    let (dx, dy, dw, dh) = compute_viewport_rect(win_w, win_h, SING_W, SING_H, "aspect");
    if dw <= 0 || dh <= 0 || cx < dx || cx >= dx + dw || cy < dy || cy >= dy + dh {
        return None;
    }
    let sx = ((cx - dx) * (SING_W as i32)) / dw;
    let sy = ((cy - dy) * (SING_H as i32)) / dh;
    Some((sx.clamp(0, (SING_W as i32) - 1), sy.clamp(0, (SING_H as i32) - 1)))
}

fn clip_sing(s: &str, max_c: usize) -> String {
    if s.chars().count() <= max_c {
        s.to_string()
    } else {
        let mut p: String = s.chars().take(max_c.saturating_sub(3)).collect();
        p.push_str("...");
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hypersing_gui_renders_demo_and_hit_tests_controls() {
        let st = HyperSingGuiState::new_with_demo();
        assert_eq!(st.rgba.len(), SING_W * SING_H * 4);
        let non_bg = st.rgba.chunks_exact(4).filter(|p| p[0] > 20 || p[1] > 25).count();
        assert!(non_bg > 15_000, "non_bg={}", non_bg);
        assert_eq!(st.sing_hit_test(420, 26), HyperSingAction::LoadMidi);
        assert_eq!(st.sing_hit_test(880, 630), HyperSingAction::SingAndPlay);
        assert_eq!(st.sing_hit_test(1040, 610), HyperSingAction::StopPlayback);
        assert_eq!(st.sing_hit_test(130, 460), HyperSingAction::CycleVoiceMode);
        assert!(sing_map_client(560, 360, 1120, 720).is_some());
    }
}
