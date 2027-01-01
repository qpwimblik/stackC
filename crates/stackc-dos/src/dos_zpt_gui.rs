//! Interactive HyperDOS `.ZPT` Studio GUI Core (`960x640` RGBA).
//!
//! Provides a dedicated, self-contained graphical workflow for packing retro DOS
//! game folders into SHA-256 deduplicated `.zpt` archives (`Stored`, `LZSS`, `rANS`,
//! `LZSS+rANS`, `Poly4+Delta+rANS`) and inspecting, verifying, unpacking, or launching
//! existing `.zpt` collections.

use std::fs;
use std::path::{Path, PathBuf};

use crate::dos_cfg::CpuEra;
use stackc::dos_zpt::{
    zpt_inspect, zpt_pack_dir, zpt_unpack, zpt_verify, ZptCodec, ZptInspectReport, ZptMeta,
    ZptPackStats,
};
use stackc::win_gdi_hud::{compute_viewport_rect, draw_text_rgba, fill_rect_rgba, stroke_rect_rgba};

pub const ZPT_GUI_W: usize = 960;
pub const ZPT_GUI_H: usize = 640;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZptStudioTab {
    Pack,
    Unpack,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZptEditField {
    None,
    SrcDir,
    OutZpt,
    Title,
    Year,
    EntryExe,
    InZpt,
    ExtractDir,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZptHostAction {
    BrowseSrcDir,
    SaveOutZpt,
    OpenInZpt,
    BrowseExtractDir,
    LaunchHyperDos(PathBuf),
    ToggleFullscreen,
}

pub fn zpt_map_client_to_canvas(
    cx: i32,
    cy: i32,
    win_w: i32,
    win_h: i32,
    scale_mode: &str,
) -> Option<(i32, i32)> {
    let (dx, dy, dw, dh) = compute_viewport_rect(win_w, win_h, ZPT_GUI_W, ZPT_GUI_H, scale_mode);
    if dw <= 0 || dh <= 0 || cx < dx || cx >= dx + dw || cy < dy || cy >= dy + dh {
        return None;
    }
    let sx = ((cx - dx) * (ZPT_GUI_W as i32)) / dw;
    let sy = ((cy - dy) * (ZPT_GUI_H as i32)) / dh;
    Some((
        sx.clamp(0, (ZPT_GUI_W as i32) - 1),
        sy.clamp(0, (ZPT_GUI_H as i32) - 1),
    ))
}

fn truncate_display(s: &str, max_chars: usize) -> String {
    let total = s.chars().count();
    if total <= max_chars || max_chars < 4 {
        return s.to_string();
    }
    let skip_n = total - (max_chars - 3);
    let tail: String = s.chars().skip(skip_n).collect();
    format!("...{}", tail)
}

fn zpt_cpu_pills() -> [&'static str; 6] {
    ["8086", "286", "386", "486", "pentium", "pentium3"]
}

fn zpt_video_pills() -> [&'static str; 5] {
    ["cga", "ega", "vga", "vesa_vbe", "3dfx_voodoo"]
}

pub struct ZptStudioApp {
    pub tab: ZptStudioTab,
    pub active_field: ZptEditField,
    pub src_dir: String,
    pub out_zpt: String,
    pub meta: ZptMeta,
    pub in_zpt: String,
    pub extract_dir: String,
    pub last_pack: Option<ZptPackStats>,
    pub last_report: Option<ZptInspectReport>,
    pub verified_ok: Option<bool>,
    pub scroll_row: usize,
    pub status_line: String,
    pub status_is_err: bool,
    pub log_lines: Vec<String>,
    pub fullscreen_active: bool,
    pub rgba: Vec<u8>,
}

impl Default for ZptStudioApp {
    fn default() -> Self {
        Self::new()
    }
}

impl ZptStudioApp {
    pub fn new() -> Self {
        Self {
            tab: ZptStudioTab::Pack,
            active_field: ZptEditField::None,
            src_dir: String::new(),
            out_zpt: String::new(),
            meta: ZptMeta {
                title: "Retro DOS Collection".into(),
                year: "1996".into(),
                cpu_profile: "pentium3".into(),
                video_mode: "3dfx_voodoo".into(),
                entry_exe: String::new(),
                dos_ver: "4.10".into(),
                cfg_override: String::new(),
            },
            in_zpt: String::new(),
            extract_dir: String::new(),
            last_pack: None,
            last_report: None,
            verified_ok: None,
            scroll_row: 0,
            status_line: "Ready. Drop a DOS game folder to PACK or a .zpt file to UNPACK/VERIFY.".into(),
            status_is_err: false,
            log_lines: vec![
                "HyperDOS .ZPT Studio ready (5 adaptive codecs + SHA-256 dedup & seal).".into(),
                "Tip: Drag & drop a folder or .zpt archive anywhere into this window.".into(),
            ],
            fullscreen_active: false,
            rgba: vec![0u8; ZPT_GUI_W * ZPT_GUI_H * 4],
        }
    }

    fn push_zpt_log(&mut self, msg: &str, is_err: bool) {
        self.status_line = msg.to_string();
        self.status_is_err = is_err;
        self.log_lines.push(msg.to_string());
        if self.log_lines.len() > 200 {
            let drop_n = self.log_lines.len() - 200;
            self.log_lines.drain(..drop_n);
        }
    }

    pub fn set_pack_source_dir(&mut self, dir: &Path) {
        self.tab = ZptStudioTab::Pack;
        self.src_dir = dir.display().to_string();
        if self.out_zpt.trim().is_empty() {
            let name = dir
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("collection");
            let out_p = match dir.parent() {
                Some(par) if !par.as_os_str().is_empty() => par.join(format!("{}.zpt", name)),
                _ => PathBuf::from(format!("{}.zpt", name)),
            };
            self.out_zpt = out_p.display().to_string();
        }
        if self.meta.title.is_empty() || self.meta.title == "Retro DOS Collection" {
            if let Some(name) = dir.file_name().and_then(|s| s.to_str()) {
                if !name.is_empty() {
                    self.meta.title = name.to_string();
                }
            }
        }
        if self.meta.entry_exe.is_empty() {
            if let Ok(rd) = fs::read_dir(dir) {
                let mut exes: Vec<String> = rd
                    .flatten()
                    .filter(|e| e.path().is_file())
                    .filter_map(|e| e.file_name().into_string().ok())
                    .filter(|n| {
                        let up = n.to_ascii_uppercase();
                        up.ends_with(".EXE") || up.ends_with(".COM") || up.ends_with(".BAT")
                    })
                    .collect();
                exes.sort();
                if let Some(first) = exes.into_iter().next() {
                    self.meta.entry_exe = first;
                }
            }
        }
        self.push_zpt_log(&format!("Source folder selected: {}", dir.display()), false);
    }

    pub fn set_unpack_archive(&mut self, zpt: &Path) {
        self.tab = ZptStudioTab::Unpack;
        self.in_zpt = zpt.display().to_string();
        let stem = zpt
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("unpacked");
        let out_dir = match zpt.parent() {
            Some(par) if !par.as_os_str().is_empty() => par.join(format!("{}_unpacked", stem)),
            _ => PathBuf::from(format!("{}_unpacked", stem)),
        };
        if self.extract_dir.trim().is_empty() {
            self.extract_dir = out_dir.display().to_string();
        }
        let _ = self.zpt_run_inspect();
    }

    pub fn zpt_handle_drop(&mut self, path: &Path) {
        if path.is_dir() {
            self.set_pack_source_dir(path);
        } else if path
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("zpt"))
            .unwrap_or(false)
        {
            self.set_unpack_archive(path);
        } else if let Some(par) = path.parent() {
            self.set_pack_source_dir(par);
        }
    }

    pub fn zpt_run_pack(&mut self) -> Result<ZptPackStats, String> {
        let src = PathBuf::from(self.src_dir.trim());
        let out = PathBuf::from(self.out_zpt.trim());
        if self.src_dir.trim().is_empty() {
            let msg = "Select a source DOS directory first.".to_string();
            self.push_zpt_log(&msg, true);
            return Err(msg);
        }
        if self.out_zpt.trim().is_empty() {
            let msg = "Specify an output .zpt archive path.".to_string();
            self.push_zpt_log(&msg, true);
            return Err(msg);
        }
        match zpt_pack_dir(&src, &out, &self.meta) {
            Ok(st) => {
                self.last_pack = Some(st.clone());
                self.in_zpt = out.display().to_string();
                let stem = out.file_stem().and_then(|s| s.to_str()).unwrap_or("unpacked");
                if self.extract_dir.trim().is_empty() {
                    if let Some(par) = out.parent() {
                        self.extract_dir = par.join(format!("{}_unpacked", stem)).display().to_string();
                    }
                }
                let msg = format!(
                    "Packed {} files ({} unique, dedup={}B, ratio={:.2}x) -> {}",
                    st.file_count,
                    st.unique_blobs,
                    st.dedup_saved_bytes,
                    st.ratio,
                    out.display()
                );
                self.push_zpt_log(&msg, false);
                Ok(st)
            }
            Err(e) => {
                let msg = format!("Pack failed: {}", e);
                self.push_zpt_log(&msg, true);
                Err(msg)
            }
        }
    }

    pub fn zpt_run_inspect(&mut self) -> Result<ZptInspectReport, String> {
        let p = PathBuf::from(self.in_zpt.trim());
        if self.in_zpt.trim().is_empty() {
            let msg = "Select or drop a .zpt archive first.".to_string();
            self.push_zpt_log(&msg, true);
            return Err(msg);
        }
        match zpt_inspect(&p) {
            Ok(rep) => {
                self.verified_ok = None;
                self.scroll_row = 0;
                let msg = format!(
                    "Inspected '{}': {} files | {} unique | dedup={}B | ratio={:.2}x",
                    rep.meta.title, rep.file_count, rep.unique_blobs, rep.dedup_saved_bytes, rep.ratio
                );
                self.last_report = Some(rep.clone());
                self.push_zpt_log(&msg, false);
                Ok(rep)
            }
            Err(e) => {
                self.verified_ok = Some(false);
                self.last_report = None;
                let msg = format!("Inspect failed: {}", e);
                self.push_zpt_log(&msg, true);
                Err(msg)
            }
        }
    }

    pub fn zpt_run_verify(&mut self) -> Result<ZptInspectReport, String> {
        let p = PathBuf::from(self.in_zpt.trim());
        if self.in_zpt.trim().is_empty() {
            let msg = "Select a .zpt archive to verify.".to_string();
            self.push_zpt_log(&msg, true);
            return Err(msg);
        }
        match zpt_verify(&p) {
            Ok(rep) => {
                self.verified_ok = Some(true);
                self.scroll_row = 0;
                let msg = format!(
                    "SHA-256 VERIFIED: '{}' ({} files, {} unique blobs intact)",
                    rep.meta.title, rep.file_count, rep.unique_blobs
                );
                self.last_report = Some(rep.clone());
                self.push_zpt_log(&msg, false);
                Ok(rep)
            }
            Err(e) => {
                self.verified_ok = Some(false);
                let msg = format!("VERIFICATION FAILED: {}", e);
                self.push_zpt_log(&msg, true);
                Err(msg)
            }
        }
    }

    pub fn zpt_run_unpack(&mut self) -> Result<usize, String> {
        let p = PathBuf::from(self.in_zpt.trim());
        let out = PathBuf::from(self.extract_dir.trim());
        if self.in_zpt.trim().is_empty() {
            let msg = "Select a source .zpt archive first.".to_string();
            self.push_zpt_log(&msg, true);
            return Err(msg);
        }
        if self.extract_dir.trim().is_empty() {
            let msg = "Specify an extraction directory first.".to_string();
            self.push_zpt_log(&msg, true);
            return Err(msg);
        }
        match zpt_unpack(&p, &out) {
            Ok(n) => {
                self.verified_ok = Some(true);
                let msg = format!("Unpacked {} files cleanly -> {}", n, out.display());
                self.push_zpt_log(&msg, false);
                Ok(n)
            }
            Err(e) => {
                let msg = format!("Unpack failed: {}", e);
                self.push_zpt_log(&msg, true);
                Err(msg)
            }
        }
    }

    fn active_field_mut(&mut self) -> Option<&mut String> {
        match self.active_field {
            ZptEditField::None => None,
            ZptEditField::SrcDir => Some(&mut self.src_dir),
            ZptEditField::OutZpt => Some(&mut self.out_zpt),
            ZptEditField::Title => Some(&mut self.meta.title),
            ZptEditField::Year => Some(&mut self.meta.year),
            ZptEditField::EntryExe => Some(&mut self.meta.entry_exe),
            ZptEditField::InZpt => Some(&mut self.in_zpt),
            ZptEditField::ExtractDir => Some(&mut self.extract_dir),
        }
    }

    pub fn zpt_char_input(&mut self, ch: char) {
        match ch {
            '\u{001B}' => self.active_field = ZptEditField::None,
            '\r' | '\n' => match self.tab {
                ZptStudioTab::Pack => {
                    let _ = self.zpt_run_pack();
                }
                ZptStudioTab::Unpack => {
                    let _ = self.zpt_run_inspect();
                }
            },
            '\u{0008}' => {
                if let Some(s) = self.active_field_mut() {
                    s.pop();
                }
            }
            c if c.is_ascii() && !c.is_control() => {
                let max_len = match self.active_field {
                    ZptEditField::Year => 10,
                    ZptEditField::EntryExe => 64,
                    ZptEditField::Title => 80,
                    _ => 240,
                };
                if let Some(s) = self.active_field_mut() {
                    if s.len() < max_len {
                        s.push(c);
                    }
                }
            }
            _ => {}
        }
    }

    pub fn zpt_scroll_wheel(&mut self, delta: i32) {
        let max_rows = match self.tab {
            ZptStudioTab::Unpack => self
                .last_report
                .as_ref()
                .map(|r| r.entries.len().saturating_sub(12))
                .unwrap_or(0),
            ZptStudioTab::Pack => self.log_lines.len().saturating_sub(9),
        };
        if delta > 0 {
            self.scroll_row = self.scroll_row.saturating_sub(3);
        } else if delta < 0 {
            self.scroll_row = (self.scroll_row + 3).min(max_rows);
        }
    }

    pub fn zpt_click_canvas(&mut self, sx: i32, sy: i32) -> Option<ZptHostAction> {
        // Header tabs & top actions (y = 8..38)
        if (8..=38).contains(&sy) {
            if (320..=490).contains(&sx) {
                self.tab = ZptStudioTab::Pack;
                self.active_field = ZptEditField::None;
                return None;
            }
            if (500..=676).contains(&sx) {
                self.tab = ZptStudioTab::Unpack;
                self.active_field = ZptEditField::None;
                if self.last_report.is_none() && !self.in_zpt.trim().is_empty() {
                    let _ = self.zpt_run_inspect();
                }
                return None;
            }
            if (690..=842).contains(&sx) {
                let target = if !self.in_zpt.trim().is_empty() {
                    PathBuf::from(self.in_zpt.trim())
                } else {
                    PathBuf::from(self.out_zpt.trim())
                };
                return Some(ZptHostAction::LaunchHyperDos(target));
            }
            if (850..=946).contains(&sx) {
                return Some(ZptHostAction::ToggleFullscreen);
            }
        }

        match self.tab {
            ZptStudioTab::Pack => self.zpt_click_pack_tab(sx, sy),
            ZptStudioTab::Unpack => self.zpt_click_unpack_tab(sx, sy),
        }
    }

    fn zpt_click_pack_tab(&mut self, sx: i32, sy: i32) -> Option<ZptHostAction> {
        if (92..=120).contains(&sy) {
            if (152..=814).contains(&sx) {
                self.active_field = ZptEditField::SrcDir;
            } else if (822..=934).contains(&sx) {
                return Some(ZptHostAction::BrowseSrcDir);
            }
            return None;
        }
        if (128..=156).contains(&sy) {
            if (152..=814).contains(&sx) {
                self.active_field = ZptEditField::OutZpt;
            } else if (822..=934).contains(&sx) {
                return Some(ZptHostAction::SaveOutZpt);
            }
            return None;
        }
        if (164..=192).contains(&sy) {
            if (152..=530).contains(&sx) {
                self.active_field = ZptEditField::Title;
            } else if (594..=676).contains(&sx) {
                self.active_field = ZptEditField::Year;
            } else if (748..=934).contains(&sx) {
                self.active_field = ZptEditField::EntryExe;
            }
            return None;
        }
        if (204..=264).contains(&sy) && (686..=934).contains(&sx) {
            let _ = self.zpt_run_pack();
            return None;
        }
        if (204..=230).contains(&sy) {
            let pills = zpt_cpu_pills();
            for (i, &cpu) in pills.iter().enumerate() {
                let x0 = 152 + (i as i32) * 86;
                if (x0..=x0 + 80).contains(&sx) {
                    self.meta.cpu_profile = cpu.to_string();
                    if let Some(era) = CpuEra::from_str(cpu) {
                        self.meta.video_mode = era.features().default_machine.to_string();
                    }
                    self.push_zpt_log(&format!("Pack CPU preset -> {}", cpu), false);
                    return None;
                }
            }
        }
        if (238..=264).contains(&sy) {
            let vpills = zpt_video_pills();
            for (i, &vid) in vpills.iter().enumerate() {
                let x0 = 152 + (i as i32) * 104;
                if (x0..=x0 + 98).contains(&sx) {
                    self.meta.video_mode = vid.to_string();
                    self.push_zpt_log(&format!("Pack Video preset -> {}", vid), false);
                    return None;
                }
            }
        }
        self.active_field = ZptEditField::None;
        None
    }

    fn zpt_click_unpack_tab(&mut self, sx: i32, sy: i32) -> Option<ZptHostAction> {
        if (66..=94).contains(&sy) {
            if (152..=814).contains(&sx) {
                self.active_field = ZptEditField::InZpt;
            } else if (822..=934).contains(&sx) {
                return Some(ZptHostAction::OpenInZpt);
            }
            return None;
        }
        if (102..=130).contains(&sy) {
            if (152..=814).contains(&sx) {
                self.active_field = ZptEditField::ExtractDir;
            } else if (822..=934).contains(&sx) {
                return Some(ZptHostAction::BrowseExtractDir);
            }
            return None;
        }
        if (140..=172).contains(&sy) {
            if (24..=186).contains(&sx) {
                let _ = self.zpt_run_inspect();
            } else if (196..=364).contains(&sx) {
                let _ = self.zpt_run_verify();
            } else if (374..=542).contains(&sx) {
                let _ = self.zpt_run_unpack();
            } else if (552..=758).contains(&sx) {
                return Some(ZptHostAction::LaunchHyperDos(PathBuf::from(self.in_zpt.trim())));
            }
            return None;
        }
        if (914..=936).contains(&sx) && (274..=586).contains(&sy) {
            if sy < 296 {
                self.zpt_scroll_wheel(120);
            } else if sy > 564 {
                self.zpt_scroll_wheel(-120);
            } else {
                let max_rows = self
                    .last_report
                    .as_ref()
                    .map(|r| r.entries.len().saturating_sub(12))
                    .unwrap_or(0);
                let frac = ((sy - 296) as f32) / ((564 - 296) as f32);
                self.scroll_row = ((frac * (max_rows as f32)).round() as usize).min(max_rows);
            }
        }
        self.active_field = ZptEditField::None;
        None
    }

    fn draw_zpt_box_field(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, val: &str, active: bool) {
        let bg = if active { [26, 40, 68, 255] } else { [14, 22, 38, 255] };
        let br = if active { [255, 224, 96, 255] } else { [62, 94, 146, 255] };
        fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, x0, y0, x1, y1, bg, false);
        stroke_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, x0, y0, x1, y1, 1, br, false);
        let max_c = (((x1 - x0 - 14) / 6).max(6)) as usize;
        let shown = if active {
            format!("{}_", truncate_display(val, max_c.saturating_sub(1)))
        } else {
            truncate_display(val, max_c)
        };
        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, x0 + 8, y0 + 10, 1, &shown, [224, 240, 255, 255], true, true, false);
    }

    fn draw_zpt_btn(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, label: &str, bg: [u8; 4], border: [u8; 4]) {
        fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, x0, y0, x1, y1, bg, false);
        stroke_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, x0, y0, x1, y1, 1, border, false);
        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, x0 + 10, (y0 + y1) / 2 - 4, 1, label, [240, 248, 255, 255], true, true, false);
    }

    fn draw_zpt_header(&mut self) {
        fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 0, 0, ZPT_GUI_W as i32, 46, [18, 26, 44, 255], false);
        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 16, 10, 1, "HYPERDOS .ZPT STUDIO", [128, 244, 212, 255], true, true, false);
        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 16, 26, 1, "ZIP-POLY-TRIT COLLECTION PACKER & UNPACKER", [156, 188, 232, 255], true, true, false);

        let pack_on = self.tab == ZptStudioTab::Pack;
        let unp_on = self.tab == ZptStudioTab::Unpack;
        self.draw_zpt_btn(320, 8, 490, 38, "PACK COLLECTION", if pack_on { [42, 98, 178, 255] } else { [28, 40, 66, 255] }, [92, 148, 224, 255]);
        self.draw_zpt_btn(500, 8, 676, 38, "UNPACK / INSPECT", if unp_on { [42, 98, 178, 255] } else { [28, 40, 66, 255] }, [92, 148, 224, 255]);
        self.draw_zpt_btn(690, 8, 842, 38, "PLAY HYPERDOS 4+", [32, 86, 132, 255], [108, 198, 255, 255]);
        let fs_bg = if self.fullscreen_active { [44, 108, 178, 255] } else { [28, 40, 66, 255] };
        self.draw_zpt_btn(850, 8, 946, 38, "F11 FULL", fs_bg, [92, 148, 224, 255]);
    }

    fn draw_zpt_pack_tab(&mut self) {
        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 66, 1, "DROP ANY DOS GAME FOLDER HERE OR CLICK [BROWSE DIR] -> SET OPTIONS -> CLICK [PACK .ZPT ARCHIVE]", [164, 212, 248, 255], true, true, false);

        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 102, 1, "SOURCE FOLDER:", [206, 224, 248, 255], true, true, false);
        let s = self.src_dir.clone();
        self.draw_zpt_box_field(152, 92, 814, 120, &s, self.active_field == ZptEditField::SrcDir);
        self.draw_zpt_btn(822, 92, 934, 120, "BROWSE DIR", [34, 54, 90, 255], [96, 148, 220, 255]);

        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 138, 1, "OUTPUT .ZPT:", [206, 224, 248, 255], true, true, false);
        let o = self.out_zpt.clone();
        self.draw_zpt_box_field(152, 128, 814, 156, &o, self.active_field == ZptEditField::OutZpt);
        self.draw_zpt_btn(822, 128, 934, 156, "SAVE AS...", [34, 54, 90, 255], [96, 148, 220, 255]);

        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 174, 1, "GAME TITLE:", [206, 224, 248, 255], true, true, false);
        let t = self.meta.title.clone();
        self.draw_zpt_box_field(152, 164, 530, 192, &t, self.active_field == ZptEditField::Title);
        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 544, 174, 1, "YEAR:", [206, 224, 248, 255], true, true, false);
        let yr = self.meta.year.clone();
        self.draw_zpt_box_field(594, 164, 676, 192, &yr, self.active_field == ZptEditField::Year);
        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 690, 174, 1, "ENTRY:", [206, 224, 248, 255], true, true, false);
        let ee = self.meta.entry_exe.clone();
        self.draw_zpt_box_field(748, 164, 934, 192, &ee, self.active_field == ZptEditField::EntryExe);

        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 213, 1, "CPU PROFILE:", [206, 224, 248, 255], true, true, false);
        for (i, &cpu) in zpt_cpu_pills().iter().enumerate() {
            let x0 = 152 + (i as i32) * 86;
            let on = self.meta.cpu_profile.eq_ignore_ascii_case(cpu);
            let bg = if on { [44, 108, 178, 255] } else { [24, 36, 58, 255] };
            self.draw_zpt_btn(x0, 204, x0 + 80, 230, &cpu.to_ascii_uppercase(), bg, [86, 134, 200, 255]);
        }

        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 247, 1, "VIDEO MODE:", [206, 224, 248, 255], true, true, false);
        for (i, &vid) in zpt_video_pills().iter().enumerate() {
            let x0 = 152 + (i as i32) * 104;
            let on = self.meta.video_mode.eq_ignore_ascii_case(vid);
            let bg = if on { [44, 108, 178, 255] } else { [24, 36, 58, 255] };
            self.draw_zpt_btn(x0, 238, x0 + 98, 264, &vid.to_ascii_uppercase(), bg, [86, 134, 200, 255]);
        }

        self.draw_zpt_btn(686, 204, 934, 264, "  PACK .ZPT ARCHIVE", [30, 128, 76, 255], [100, 236, 156, 255]);

        // Compression & Deduplication Stats + 5-Codec Bar
        fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 278, 934, 388, [16, 24, 42, 255], false);
        stroke_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 278, 934, 388, 1, [54, 86, 138, 255], false);
        if let Some(ref st) = self.last_pack {
            let summary = format!(
                "PACK RESULT: {} FILES | {} UNIQUE BLOBS | DEDUP SAVED: {} B | RAW {} B -> {} B ({:.2}x RATIO)",
                st.file_count, st.unique_blobs, st.dedup_saved_bytes, st.total_raw_bytes, st.archive_bytes, st.ratio
            );
            draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 36, 292, 1, &summary, [136, 248, 186, 255], true, true, false);
            let total_c: usize = st.codec_counts.iter().sum::<usize>().max(1);
            let colors = [
                [112, 128, 152, 255],
                [72, 148, 224, 255],
                [64, 196, 168, 255],
                [152, 118, 228, 255],
                [242, 184, 72, 255],
            ];
            let mut bx = 36i32;
            let bar_w = 884i32;
            for (ci, &cnt) in st.codec_counts.iter().enumerate() {
                if cnt == 0 {
                    continue;
                }
                let seg_w = ((cnt * (bar_w as usize)) / total_c).max(8) as i32;
                let bx1 = (bx + seg_w).min(36 + bar_w);
                fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, bx, 316, bx1, 342, colors[ci], false);
                bx = bx1;
            }
            let legend = format!(
                "CODECS: Stored={}  |  LZSS={}  |  rANS={}  |  LZSS+rANS={}  |  Poly4+Delta+rANS={}",
                st.codec_counts[0], st.codec_counts[1], st.codec_counts[2], st.codec_counts[3], st.codec_counts[4]
            );
            draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 36, 358, 1, &legend, [212, 232, 255, 255], true, true, false);
        } else {
            draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 36, 304, 1, "5-CODEC ADAPTIVE ZPT1 ENGINE + SHA-256 DEDUPLICATION", [148, 212, 255, 255], true, true, false);
            draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 36, 330, 1, "Codecs: [0] Stored   [1] LZSS   [2] rANS (SAE)   [3] LZSS+rANS   [4] Poly4+Delta+rANS (Palette/Ramp)", [194, 218, 245, 255], true, true, false);
            draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 36, 354, 1, "Identical extenders (DOS4GW.EXE, drivers) across multi-game folders are stored only once.", [170, 206, 235, 255], true, true, false);
        }

        // Log area (y = 398..598)
        fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 398, 934, 598, [10, 14, 24, 255], false);
        stroke_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 398, 934, 598, 1, [48, 72, 116, 255], false);
        let max_vis = 9usize;
        let end = self.log_lines.len().saturating_sub(self.scroll_row);
        let start = end.saturating_sub(max_vis);
        for (i, line) in self.log_lines[start..end].iter().enumerate() {
            let shown: String = line.chars().take(144).collect();
            draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 34, 412 + (i as i32) * 20, 1, &shown, [186, 228, 198, 255], true, true, false);
        }
    }

    fn draw_zpt_unpack_tab(&mut self) {
        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 76, 1, ".ZPT ARCHIVE:", [206, 224, 248, 255], true, true, false);
        let iz = self.in_zpt.clone();
        self.draw_zpt_box_field(152, 66, 814, 94, &iz, self.active_field == ZptEditField::InZpt);
        self.draw_zpt_btn(822, 66, 934, 94, "OPEN .ZPT", [34, 54, 90, 255], [96, 148, 220, 255]);

        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 112, 1, "EXTRACT TO:", [206, 224, 248, 255], true, true, false);
        let ed = self.extract_dir.clone();
        self.draw_zpt_box_field(152, 102, 814, 130, &ed, self.active_field == ZptEditField::ExtractDir);
        self.draw_zpt_btn(822, 102, 934, 130, "BROWSE DIR", [34, 54, 90, 255], [96, 148, 220, 255]);

        self.draw_zpt_btn(24, 140, 186, 172, "INSPECT ARCHIVE", [34, 58, 96, 255], [96, 148, 220, 255]);
        self.draw_zpt_btn(196, 140, 364, 172, "VERIFY SHA-256", [38, 72, 118, 255], [108, 182, 248, 255]);
        self.draw_zpt_btn(374, 140, 542, 172, "UNPACK FILES", [30, 128, 76, 255], [100, 236, 156, 255]);
        self.draw_zpt_btn(552, 140, 758, 172, "MOUNT & PLAY HYPERDOS", [42, 94, 166, 255], [116, 198, 255, 255]);

        let (v_lbl, v_bg, v_br) = match self.verified_ok {
            Some(true) => ("SHA-256: VERIFIED", [24, 96, 56, 255], [96, 240, 148, 255]),
            Some(false) => ("SHA-256: CORRUPT!", [122, 32, 36, 255], [255, 110, 110, 255]),
            None => ("SHA-256: SEAL OK", [32, 48, 78, 255], [88, 136, 200, 255]),
        };
        self.draw_zpt_btn(768, 140, 934, 172, v_lbl, v_bg, v_br);

        // Metadata Box
        fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 182, 934, 236, [16, 24, 42, 255], false);
        stroke_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 182, 934, 236, 1, [54, 86, 138, 255], false);
        if let Some(ref rep) = self.last_report {
            let l1 = format!(
                "TITLE: {} ({})  |  CPU: {}  |  VIDEO: {}  |  ENTRY: {}",
                rep.meta.title,
                if rep.meta.year.is_empty() { "-" } else { &rep.meta.year },
                if rep.meta.cpu_profile.is_empty() { "auto" } else { &rep.meta.cpu_profile },
                if rep.meta.video_mode.is_empty() { "auto" } else { &rep.meta.video_mode },
                if rep.meta.entry_exe.is_empty() { "-" } else { &rep.meta.entry_exe }
            );
            let l2 = format!(
                "FILES: {}  |  UNIQUE: {}  |  DEDUP: {} B  |  RAW {} B -> {} B ({:.2}x)  |  SealOK={}",
                rep.file_count, rep.unique_blobs, rep.dedup_saved_bytes,
                rep.total_raw_bytes, rep.archive_bytes, rep.ratio, rep.archive_sha256_ok
            );
            let l1_s: String = l1.chars().take(144).collect();
            let l2_s: String = l2.chars().take(144).collect();
            draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 34, 193, 1, &l1_s, [220, 238, 255, 255], true, true, false);
            draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 34, 214, 1, &l2_s, [144, 238, 192, 255], true, true, false);
        } else {
            draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 34, 204, 1, "Drop any .zpt file here or click [OPEN .ZPT] to inspect contents, verify SHA-256, and unpack.", [172, 206, 238, 255], true, true, false);
        }

        // Archive File Table + Scrollbar
        fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 246, 934, 594, [10, 14, 24, 255], false);
        stroke_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 246, 934, 594, 1, [48, 72, 116, 255], false);
        fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 24, 246, 934, 270, [24, 36, 58, 255], false);
        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 34, 254, 1, "ARCHIVE FILE PATH", [148, 212, 255, 255], true, true, false);
        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 540, 254, 1, "BLOB ID", [148, 212, 255, 255], true, true, false);
        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 636, 254, 1, "RAW SIZE", [148, 212, 255, 255], true, true, false);
        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 760, 254, 1, "DOS ATTR", [148, 212, 255, 255], true, true, false);

        if let Some(ref rep) = self.last_report {
            let max_vis = 12usize;
            let total = rep.entries.len();
            let start = self.scroll_row.min(total.saturating_sub(max_vis));
            let end = (start + max_vis).min(total);
            for (row_i, ent) in rep.entries[start..end].iter().enumerate() {
                let y0 = 274 + (row_i as i32) * 26;
                let row_bg = if row_i % 2 == 0 { [14, 20, 34, 255] } else { [18, 26, 44, 255] };
                fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 26, y0, 912, y0 + 24, row_bg, false);
                let ptxt = truncate_display(&ent.rel_path, 78);
                draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 34, y0 + 8, 1, &ptxt, [214, 232, 255, 255], true, true, false);
                draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 548, y0 + 8, 1, &format!("#{}", ent.blob_id), [168, 224, 204, 255], true, true, false);
                draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 636, y0 + 8, 1, &format!("{} B", ent.raw_len), [248, 224, 144, 255], true, true, false);
                draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 766, y0 + 8, 1, &format!("0x{:02X}", ent.dos_attr), [164, 192, 232, 255], true, true, false);
            }
            // Right-edge scrollbar (x=914..932)
            fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 914, 274, 932, 586, [20, 30, 50, 255], false);
            draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 920, 280, 1, "^", [186, 220, 255, 255], true, true, false);
            draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 920, 570, 1, "v", [186, 220, 255, 255], true, true, false);
            let max_scroll = total.saturating_sub(max_vis);
            let track_h = 264i32;
            let thumb_h = if total <= max_vis { track_h } else { ((track_h * (max_vis as i32)) / (total as i32)).max(24) };
            let thumb_y = if max_scroll == 0 {
                296
            } else {
                296 + (((track_h - thumb_h) * (start as i32)) / (max_scroll as i32))
            };
            fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 916, thumb_y, 930, thumb_y + thumb_h, [74, 132, 212, 255], false);
        } else {
            draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 34, 294, 1, "No archive loaded.", [140, 164, 200, 255], true, true, false);
        }
    }

    pub fn render_zpt_studio(&mut self) -> &[u8] {
        fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 0, 0, ZPT_GUI_W as i32, ZPT_GUI_H as i32, [10, 14, 24, 255], false);
        self.draw_zpt_header();
        fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 12, 52, (ZPT_GUI_W as i32) - 12, 604, [12, 18, 32, 255], false);
        stroke_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 12, 52, (ZPT_GUI_W as i32) - 12, 604, 1, [48, 76, 122, 255], false);
        match self.tab {
            ZptStudioTab::Pack => self.draw_zpt_pack_tab(),
            ZptStudioTab::Unpack => self.draw_zpt_unpack_tab(),
        }
        fill_rect_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 0, 612, ZPT_GUI_W as i32, ZPT_GUI_H as i32, [18, 26, 44, 255], false);
        let st_col = if self.status_is_err { [255, 136, 136, 255] } else { [156, 232, 255, 255] };
        let st = truncate_display(&self.status_line, 126);
        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 14, 622, 1, &st, st_col, true, true, false);
        let codec_hint = format!("ZPT1 | CODECS:{}", ZptCodec::Poly4DeltaRans.label().to_ascii_uppercase());
        draw_text_rgba(&mut self.rgba, ZPT_GUI_W, ZPT_GUI_H, 774, 622, 1, &codec_hint, [164, 212, 188, 255], true, true, false);
        &self.rgba
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zpt_studio_gui_pack_inspect_verify_unpack_and_render() {
        let root = std::env::temp_dir().join(format!("stackc_zpt_studio_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let src = root.join("DoomPack");
        fs::create_dir_all(src.join("DATA")).unwrap();
        let extender = vec![0x90u8; 2048];
        fs::write(src.join("DOOM.EXE"), b"MZ\x10\0\x01\0\0\0").unwrap();
        fs::write(src.join("DOS4GW.EXE"), &extender).unwrap();
        fs::write(src.join("DATA/EXT2.EXE"), &extender).unwrap();
        fs::write(src.join("DATA/README.TXT"), b"DOOM RETRO PACK\r\n").unwrap();

        let mut app = ZptStudioApp::new();
        app.zpt_handle_drop(&src);
        assert_eq!(app.tab, ZptStudioTab::Pack);
        assert_eq!(app.meta.title, "DoomPack");
        assert!(!app.meta.entry_exe.is_empty());

        let zpt_out = root.join("DoomPack.zpt");
        app.out_zpt = zpt_out.display().to_string();
        let st = app.zpt_run_pack().expect("pack ok");
        assert_eq!(st.file_count, 4);
        assert_eq!(st.unique_blobs, 3);
        assert_eq!(st.dedup_saved_bytes, 2048);
        assert_eq!(app.render_zpt_studio().len(), ZPT_GUI_W * ZPT_GUI_H * 4);

        app.zpt_handle_drop(&zpt_out);
        assert_eq!(app.tab, ZptStudioTab::Unpack);
        let rep = app.zpt_run_verify().expect("verify ok");
        assert!(rep.archive_sha256_ok);
        assert_eq!(app.verified_ok, Some(true));

        let n = app.zpt_run_unpack().expect("unpack ok");
        assert_eq!(n, 4);
        let unp_dir = PathBuf::from(&app.extract_dir);
        assert_eq!(fs::read(unp_dir.join("DATA/README.TXT")).unwrap(), b"DOOM RETRO PACK\r\n");
        assert_eq!(app.render_zpt_studio().len(), ZPT_GUI_W * ZPT_GUI_H * 4);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn truncate_display_handles_multibyte_utf8() {
        let s = "αβγδεζηθικλμνξοπρστυφχψω";
        let out = truncate_display(s, 8);
        assert!(out.starts_with("..."));
        assert_eq!(out.chars().count(), 8);
    }
}
