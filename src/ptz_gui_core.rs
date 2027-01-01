//! Standalone PTZ Archiver GUI Engine (`1040x680` RGBA).
//!
//! Smooth, everyday ZIP-style compressor & extractor for `.ptz` files:
//! - Welcoming drag-and-drop / click-to-stage target, multi-file/folder staging
//! - 4 presets (`Fast`, `Balanced`, `Ultra`, `Max`) with plain-English tooltips
//! - Hover highlights, draggable scrollbars, live background progress bar overlay
//! - Human-readable sizes (`KB`/`MB`/`GB`), 9-codec bar, `[SHOW IN EXPLORER]`, `[OPEN FOLDER]`,
//!   and double-click row extraction.

use std::path::{Path, PathBuf};

use crate::ecstatica_core::ParallelPool;
use crate::ptz_archive::{
    ptz_compress_inputs, ptz_extract_archive, ptz_inspect_archive, ptz_verify_archive,
    PtzArchiveReport, PtzLevel,
};
use crate::win_gdi_hud::{compute_viewport_rect, draw_text_rgba, fill_rect_rgba, stroke_rect_rgba};

pub const PTZ_W: usize = 1040;
pub const PTZ_H: usize = 680;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtzTab {
    Compress,
    Extract,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtzField {
    None,
    OutPtz,
    Comment,
    InPtz,
    ExtractDir,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtzScrollDrag {
    None,
    Staged,
    Entries,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PtzUiRequest {
    AddFiles,
    AddFolder,
    SaveOutPtz,
    OpenInPtz,
    BrowseExtractDir,
    ToggleFullscreen,
    StartCompress,
    StartVerify,
    StartExtractAll,
    StartExtractSelected,
    RevealOutPtz,
    OpenExtractDir,
}

pub fn ptz_map_client(
    cx: i32,
    cy: i32,
    win_w: i32,
    win_h: i32,
    scale_mode: &str,
) -> Option<(i32, i32)> {
    let (dx, dy, dw, dh) = compute_viewport_rect(win_w, win_h, PTZ_W, PTZ_H, scale_mode);
    if dw <= 0 || dh <= 0 || cx < dx || cx >= dx + dw || cy < dy || cy >= dy + dh {
        return None;
    }
    let sx = ((cx - dx) * (PTZ_W as i32)) / dw;
    let sy = ((cy - dy) * (PTZ_H as i32)) / dh;
    Some((sx.clamp(0, (PTZ_W as i32) - 1), sy.clamp(0, (PTZ_H as i32) - 1)))
}

pub fn ptz_fmt_bytes(n: usize) -> String {
    if n < 1024 {
        format!("{} B", n)
    } else if n < 1024 * 1024 {
        format!("{:.1} KB", (n as f64) / 1024.0)
    } else if n < 1024 * 1024 * 1024 {
        format!("{:.2} MB", (n as f64) / (1024.0 * 1024.0))
    } else {
        format!("{:.2} GB", (n as f64) / (1024.0 * 1024.0 * 1024.0))
    }
}

fn ptz_trim_tail(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars || max_chars < 4 {
        return s.to_string();
    }
    let keep = max_chars - 3;
    let total = s.chars().count();
    let tail: String = s.chars().skip(total.saturating_sub(keep)).collect();
    format!("...{tail}")
}

pub struct PtzGuiState {
    pub tab: PtzTab,
    pub active_field: PtzField,
    pub staged_inputs: Vec<PathBuf>,
    pub selected_staged: Option<usize>,
    pub out_ptz: String,
    pub level: PtzLevel,
    pub comment: String,
    pub last_compress: Option<PtzArchiveReport>,
    pub staged_scroll: usize,
    pub in_ptz: String,
    pub extract_dir: String,
    pub report: Option<PtzArchiveReport>,
    pub selected_entry: Option<usize>,
    pub verified_state: Option<bool>,
    pub entry_scroll: usize,
    pub status_msg: String,
    pub status_err: bool,
    pub fullscreen_active: bool,
    pub hover_pos: Option<(i32, i32)>,
    pub scroll_drag: PtzScrollDrag,
    pub busy_progress: Option<(f32, String)>,
    pub rgba: Vec<u8>,
}

impl Default for PtzGuiState {
    fn default() -> Self {
        Self::new()
    }
}

impl PtzGuiState {
    pub fn new() -> Self {
        Self {
            tab: PtzTab::Compress,
            active_field: PtzField::None,
            staged_inputs: Vec::new(),
            selected_staged: None,
            out_ptz: String::new(),
            level: PtzLevel::Ultra,
            comment: "Created with PTZ Archiver (PTZ2)".into(),
            last_compress: None,
            staged_scroll: 0,
            in_ptz: String::new(),
            extract_dir: String::new(),
            report: None,
            selected_entry: None,
            verified_state: None,
            entry_scroll: 0,
            status_msg: "Ready. Drag & drop files/folders anywhere to create a .ptz archive.".into(),
            status_err: false,
            fullscreen_active: false,
            hover_pos: None,
            scroll_drag: PtzScrollDrag::None,
            busy_progress: None,
            rgba: vec![0u8; PTZ_W * PTZ_H * 4],
        }
    }

    pub fn ptz_set_status(&mut self, msg: String, err: bool) {
        self.status_msg = msg;
        self.status_err = err;
    }

    pub fn ptz_stage_path(&mut self, p: &Path) {
        self.tab = PtzTab::Compress;
        let pb = p.to_path_buf();
        if !self.staged_inputs.contains(&pb) {
            self.staged_inputs.push(pb.clone());
        }
        if self.out_ptz.trim().is_empty() || self.staged_inputs.len() == 1 {
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("archive");
            let name = if self.staged_inputs.len() > 1 {
                "Archive.ptz".to_string()
            } else {
                format!("{}.ptz", stem)
            };
            let target = match p.parent() {
                Some(par) if !par.as_os_str().is_empty() => par.join(&name),
                _ => PathBuf::from(&name),
            };
            self.out_ptz = target.display().to_string();
        }
        let n = self.staged_inputs.len();
        self.ptz_set_status(format!("Staged {} item(s) ready to compress.", n), false);
    }

    pub fn ptz_open_archive(&mut self, p: &Path) {
        self.tab = PtzTab::Extract;
        self.in_ptz = p.display().to_string();
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("extracted");
        let dst = match p.parent() {
            Some(par) if !par.as_os_str().is_empty() => par.join(stem),
            _ => PathBuf::from(stem),
        };
        if self.extract_dir.trim().is_empty() {
            self.extract_dir = dst.display().to_string();
        }
        let _ = self.ptz_do_inspect();
    }

    pub fn ptz_handle_dropped_paths(&mut self, paths: &[PathBuf]) {
        if paths.len() == 1
            && paths[0]
                .extension()
                .and_then(|s| s.to_str())
                .map(|e| e.eq_ignore_ascii_case("ptz"))
                .unwrap_or(false)
        {
            self.ptz_open_archive(&paths[0]);
            return;
        }
        for p in paths {
            self.ptz_stage_path(p);
        }
    }

    pub fn ptz_apply_compress_result(
        &mut self,
        res: Result<PtzArchiveReport, String>,
        out_p: &Path,
    ) -> Result<PtzArchiveReport, String> {
        match res {
            Ok(rep) => {
                self.in_ptz = out_p.display().to_string();
                let m = format!(
                    "Compressed {} files ({} -> {}, {:.2}x | {:.1}% saved) -> {}",
                    rep.file_count,
                    ptz_fmt_bytes(rep.total_raw_bytes),
                    ptz_fmt_bytes(rep.archive_bytes),
                    rep.ratio,
                    rep.saved_pct,
                    out_p.display()
                );
                self.last_compress = Some(rep.clone());
                self.report = Some(rep.clone());
                self.verified_state = Some(true);
                self.ptz_set_status(m, false);
                Ok(rep)
            }
            Err(e) => {
                let m = format!("Compress error: {}", e);
                self.ptz_set_status(m.clone(), true);
                Err(m)
            }
        }
    }

    pub fn ptz_do_compress(&mut self, pool: &ParallelPool) -> Result<PtzArchiveReport, String> {
        if self.staged_inputs.is_empty() {
            let m = "Add files or folders before compressing.".to_string();
            self.ptz_set_status(m.clone(), true);
            return Err(m);
        }
        if self.out_ptz.trim().is_empty() {
            let m = "Specify an output .ptz archive filename.".to_string();
            self.ptz_set_status(m.clone(), true);
            return Err(m);
        }
        let out_p = PathBuf::from(self.out_ptz.trim());
        let res = ptz_compress_inputs(&self.staged_inputs, &out_p, self.level, &self.comment, pool);
        self.ptz_apply_compress_result(res, &out_p)
    }

    pub fn ptz_do_inspect(&mut self) -> Result<PtzArchiveReport, String> {
        let p = PathBuf::from(self.in_ptz.trim());
        if self.in_ptz.trim().is_empty() {
            let m = "Choose a .ptz archive first.".to_string();
            self.ptz_set_status(m.clone(), true);
            return Err(m);
        }
        match ptz_inspect_archive(&p) {
            Ok(rep) => {
                self.selected_entry = None;
                self.entry_scroll = 0;
                self.verified_state = if rep.seal_ok { None } else { Some(false) };
                let m = format!(
                    "Opened '{}': {} files | {} blocks | {:.2}x ({:.1}% saved)",
                    p.file_name().and_then(|s| s.to_str()).unwrap_or("archive"),
                    rep.file_count,
                    rep.solid_blocks,
                    rep.ratio,
                    rep.saved_pct
                );
                self.report = Some(rep.clone());
                self.ptz_set_status(m, !rep.seal_ok);
                Ok(rep)
            }
            Err(e) => {
                self.report = None;
                self.verified_state = Some(false);
                let m = format!("Open error: {}", e);
                self.ptz_set_status(m.clone(), true);
                Err(m)
            }
        }
    }

    pub fn ptz_apply_verify_result(
        &mut self,
        res: Result<PtzArchiveReport, String>,
    ) -> Result<PtzArchiveReport, String> {
        match res {
            Ok(rep) => {
                self.verified_state = Some(true);
                let m = format!(
                    "TEST OK: {} solid block(s) & {} files SHA-256 verified ({:.1}ms)",
                    rep.solid_blocks, rep.file_count, rep.elapsed_ms
                );
                self.report = Some(rep.clone());
                self.ptz_set_status(m, false);
                Ok(rep)
            }
            Err(e) => {
                self.verified_state = Some(false);
                let m = format!("TEST FAILED: {}", e);
                self.ptz_set_status(m.clone(), true);
                Err(m)
            }
        }
    }

    pub fn ptz_do_verify(&mut self, pool: &ParallelPool) -> Result<PtzArchiveReport, String> {
        let p = PathBuf::from(self.in_ptz.trim());
        let res = ptz_verify_archive(&p, pool);
        self.ptz_apply_verify_result(res)
    }

    pub fn ptz_do_extract_all(&mut self, pool: &ParallelPool) -> Result<usize, String> {
        let p = PathBuf::from(self.in_ptz.trim());
        let out = PathBuf::from(self.extract_dir.trim());
        if self.in_ptz.trim().is_empty() || self.extract_dir.trim().is_empty() {
            let m = "Select both source .ptz archive and destination folder.".to_string();
            self.ptz_set_status(m.clone(), true);
            return Err(m);
        }
        match ptz_extract_archive(&p, &out, None, pool) {
            Ok(n) => {
                self.verified_state = Some(true);
                self.ptz_set_status(format!("Extracted {} item(s) -> {}", n, out.display()), false);
                Ok(n)
            }
            Err(e) => {
                let m = format!("Extract error: {}", e);
                self.ptz_set_status(m.clone(), true);
                Err(m)
            }
        }
    }

    pub fn ptz_selected_entry_rel(&self) -> Option<String> {
        let idx = self.selected_entry?;
        self.report.as_ref()?.entries.get(idx).map(|e| e.rel_path.clone())
    }

    pub fn ptz_do_extract_selected(&mut self, pool: &ParallelPool) -> Result<usize, String> {
        let Some(rel) = self.ptz_selected_entry_rel() else {
            return self.ptz_do_extract_all(pool);
        };
        let p = PathBuf::from(self.in_ptz.trim());
        let out = PathBuf::from(self.extract_dir.trim());
        match ptz_extract_archive(&p, &out, Some(&rel), pool) {
            Ok(n) => {
                self.verified_state = Some(true);
                self.ptz_set_status(format!("Extracted '{}' -> {}", rel, out.display()), false);
                Ok(n)
            }
            Err(e) => {
                let m = format!("Selective extract error: {}", e);
                self.ptz_set_status(m.clone(), true);
                Err(m)
            }
        }
    }

    fn ptz_active_mut(&mut self) -> Option<&mut String> {
        match self.active_field {
            PtzField::None => None,
            PtzField::OutPtz => Some(&mut self.out_ptz),
            PtzField::Comment => Some(&mut self.comment),
            PtzField::InPtz => Some(&mut self.in_ptz),
            PtzField::ExtractDir => Some(&mut self.extract_dir),
        }
    }

    pub fn ptz_gui_char(&mut self, ch: char, _pool: &ParallelPool) -> Option<PtzUiRequest> {
        if self.busy_progress.is_some() {
            return None;
        }
        match ch {
            '\u{001B}' => {
                self.active_field = PtzField::None;
                None
            }
            '\r' | '\n' => match self.tab {
                PtzTab::Compress => Some(PtzUiRequest::StartCompress),
                PtzTab::Extract => {
                    let _ = self.ptz_do_inspect();
                    None
                }
            },
            '\u{0008}' => {
                if let Some(s) = self.ptz_active_mut() {
                    s.pop();
                }
                None
            }
            c if c.is_ascii() && !c.is_control() => {
                if let Some(s) = self.ptz_active_mut() {
                    if s.len() < 260 {
                        s.push(c);
                    }
                }
                None
            }
            _ => None,
        }
    }

    pub fn ptz_remove_selected_staged(&mut self) {
        if self.tab != PtzTab::Compress {
            return;
        }
        if let Some(idx) = self.selected_staged.take() {
            if idx < self.staged_inputs.len() {
                self.staged_inputs.remove(idx);
                let n = self.staged_inputs.len();
                self.staged_scroll = self.staged_scroll.min(n.saturating_sub(6));
                self.ptz_set_status(format!("Removed item. {} item(s) staged.", n), false);
            }
        }
    }

    fn ptz_scroll_to_y(&mut self, sy: i32) {
        match self.scroll_drag {
            PtzScrollDrag::Staged => {
                let max_s = self.staged_inputs.len().saturating_sub(6);
                let frac = (((sy - 154) as f32) / 140.0).clamp(0.0, 1.0);
                self.staged_scroll = (frac * (max_s as f32)).round() as usize;
            }
            PtzScrollDrag::Entries => {
                let total = self.report.as_ref().map(|r| r.entries.len()).unwrap_or(0);
                let max_s = total.saturating_sub(13);
                let frac = (((sy - 280) as f32) / 320.0).clamp(0.0, 1.0);
                self.entry_scroll = (frac * (max_s as f32)).round() as usize;
            }
            PtzScrollDrag::None => {}
        }
    }

    pub fn ptz_gui_mouse_move(&mut self, sx: i32, sy: i32) {
        self.hover_pos = Some((sx, sy));
        if self.scroll_drag != PtzScrollDrag::None {
            self.ptz_scroll_to_y(sy);
        }
    }

    pub fn ptz_gui_mouse_up(&mut self) {
        self.scroll_drag = PtzScrollDrag::None;
    }

    pub fn ptz_gui_wheel(&mut self, delta: i32) {
        let max_scroll = match self.tab {
            PtzTab::Compress => self.staged_inputs.len().saturating_sub(6),
            PtzTab::Extract => self
                .report
                .as_ref()
                .map(|r| r.entries.len().saturating_sub(13))
                .unwrap_or(0),
        };
        let target = match self.tab {
            PtzTab::Compress => &mut self.staged_scroll,
            PtzTab::Extract => &mut self.entry_scroll,
        };
        if delta > 0 {
            *target = target.saturating_sub(2);
        } else if delta < 0 {
            *target = (*target + 2).min(max_scroll);
        }
    }

    pub fn ptz_gui_dblclick(&mut self, sx: i32, sy: i32) -> Option<PtzUiRequest> {
        if self.busy_progress.is_some() || self.tab != PtzTab::Extract {
            return None;
        }
        if (278..=616).contains(&sy) && (28..=994).contains(&sx) {
            let row = ((sy - 278) / 26) as usize;
            let idx = self.entry_scroll + row;
            if let Some(ent) = self.report.as_ref().and_then(|r| r.entries.get(idx)) {
                if !ent.is_dir {
                    self.selected_entry = Some(idx);
                    return Some(PtzUiRequest::StartExtractSelected);
                }
            }
        }
        None
    }

    pub fn ptz_gui_click(&mut self, sx: i32, sy: i32, _pool: &ParallelPool) -> Option<PtzUiRequest> {
        if self.busy_progress.is_some() {
            return None;
        }
        if (10..=42).contains(&sy) {
            if (344..=496).contains(&sx) {
                self.tab = PtzTab::Compress;
                self.active_field = PtzField::None;
                return None;
            }
            if (504..=676).contains(&sx) {
                self.tab = PtzTab::Extract;
                self.active_field = PtzField::None;
                if self.report.is_none() && !self.in_ptz.trim().is_empty() {
                    let _ = self.ptz_do_inspect();
                }
                return None;
            }
            if (926..=1022).contains(&sx) {
                return Some(PtzUiRequest::ToggleFullscreen);
            }
        }
        match self.tab {
            PtzTab::Compress => self.ptz_click_compress(sx, sy),
            PtzTab::Extract => self.ptz_click_extract(sx, sy),
        }
    }

    fn ptz_click_compress(&mut self, sx: i32, sy: i32) -> Option<PtzUiRequest> {
        if (68..=100).contains(&sy) {
            if (26..=138).contains(&sx) {
                return Some(PtzUiRequest::AddFiles);
            }
            if (146..=266).contains(&sx) {
                return Some(PtzUiRequest::AddFolder);
            }
            if (274..=364).contains(&sx) {
                self.ptz_remove_selected_staged();
                return None;
            }
            if (372..=452).contains(&sx) {
                self.staged_inputs.clear();
                self.selected_staged = None;
                self.staged_scroll = 0;
                self.last_compress = None;
                self.ptz_set_status("Cleared staged items.".into(), false);
                return None;
            }
            if (490..=556).contains(&sx) {
                self.level = PtzLevel::Fast;
                return None;
            }
            if (562..=646).contains(&sx) {
                self.level = PtzLevel::Balanced;
                return None;
            }
            if (652..=724).contains(&sx) {
                self.level = PtzLevel::Ultra;
                return None;
            }
            if (730..=790).contains(&sx) {
                self.level = PtzLevel::Max;
                return None;
            }
            if (804..=1014).contains(&sx) {
                return Some(PtzUiRequest::StartCompress);
            }
        }
        if (148..=314).contains(&sy) && (26..=1014).contains(&sx) {
            if self.staged_inputs.is_empty() {
                return Some(PtzUiRequest::AddFiles);
            }
            if sx >= 996 {
                self.scroll_drag = PtzScrollDrag::Staged;
                self.ptz_scroll_to_y(sy);
                return None;
            }
            let row = ((sy - 152) / 26) as isize;
            if row >= 0 {
                let idx = self.staged_scroll + (row as usize);
                if idx < self.staged_inputs.len() {
                    self.selected_staged = Some(idx);
                }
            }
            return None;
        }
        if (324..=354).contains(&sy) {
            if (156..=886).contains(&sx) {
                self.active_field = PtzField::OutPtz;
            } else if (894..=1014).contains(&sx) {
                return Some(PtzUiRequest::SaveOutPtz);
            }
            return None;
        }
        if (362..=392).contains(&sy) && (156..=1014).contains(&sx) {
            self.active_field = PtzField::Comment;
            return None;
        }
        if self.last_compress.is_some() && (576..=610).contains(&sy) {
            if (38..=230).contains(&sx) {
                self.tab = PtzTab::Extract;
                return None;
            }
            if (242..=434).contains(&sx) {
                return Some(PtzUiRequest::RevealOutPtz);
            }
        }
        self.active_field = PtzField::None;
        None
    }

    fn ptz_click_extract(&mut self, sx: i32, sy: i32) -> Option<PtzUiRequest> {
        if (68..=98).contains(&sy) {
            if (156..=886).contains(&sx) {
                self.active_field = PtzField::InPtz;
            } else if (894..=1014).contains(&sx) {
                return Some(PtzUiRequest::OpenInPtz);
            }
            return None;
        }
        if (106..=136).contains(&sy) {
            if (156..=886).contains(&sx) {
                self.active_field = PtzField::ExtractDir;
            } else if (894..=1014).contains(&sx) {
                return Some(PtzUiRequest::BrowseExtractDir);
            }
            return None;
        }
        if (146..=178).contains(&sy) {
            if (26..=126).contains(&sx) {
                let _ = self.ptz_do_inspect();
            } else if (134..=258).contains(&sx) {
                return Some(PtzUiRequest::StartVerify);
            } else if (266..=406).contains(&sx) {
                return Some(PtzUiRequest::StartExtractAll);
            } else if (414..=582).contains(&sx) {
                return Some(PtzUiRequest::StartExtractSelected);
            } else if (590..=736).contains(&sx) {
                return Some(PtzUiRequest::OpenExtractDir);
            }
            return None;
        }
        if (278..=620).contains(&sy) && (28..=1014).contains(&sx) {
            if sx >= 996 {
                self.scroll_drag = PtzScrollDrag::Entries;
                self.ptz_scroll_to_y(sy);
                return None;
            }
            let row = ((sy - 278) / 26) as usize;
            let idx = self.entry_scroll + row;
            if self.report.as_ref().map(|r| idx < r.entries.len()).unwrap_or(false) {
                self.selected_entry = Some(idx);
            }
            return None;
        }
        self.active_field = PtzField::None;
        None
    }

    fn ptz_is_hovered(&self, x0: i32, y0: i32, x1: i32, y1: i32) -> bool {
        if self.busy_progress.is_some() {
            return false;
        }
        match self.hover_pos {
            Some((hx, hy)) => hx >= x0 && hx <= x1 && hy >= y0 && hy <= y1,
            None => false,
        }
    }

    fn ptz_paint_btn(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, lbl: &str, bg: [u8; 4], br: [u8; 4]) {
        let hov = self.ptz_is_hovered(x0, y0, x1, y1);
        let c_bg = if hov {
            [bg[0].saturating_add(16), bg[1].saturating_add(18), bg[2].saturating_add(22), 255]
        } else {
            bg
        };
        let c_br = if hov { [164, 224, 255, 255] } else { br };
        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, x0, y0, x1, y1, c_bg, false);
        stroke_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, x0, y0, x1, y1, 1, c_br, false);
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, x0 + 9, (y0 + y1) / 2 - 4, 1, lbl, [242, 250, 255, 255], true, true, false);
    }

    fn ptz_paint_box(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, val: &str, active: bool) {
        let bg = if active { [26, 40, 68, 255] } else { [14, 22, 38, 255] };
        let br = if active { [255, 224, 96, 255] } else { [62, 94, 146, 255] };
        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, x0, y0, x1, y1, bg, false);
        stroke_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, x0, y0, x1, y1, 1, br, false);
        let max_c = (((x1 - x0 - 16) / 6).max(6)) as usize;
        let shown = if active {
            format!("{}_", ptz_trim_tail(val, max_c.saturating_sub(1)))
        } else {
            ptz_trim_tail(val, max_c)
        };
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, x0 + 8, y0 + 11, 1, &shown, [224, 240, 255, 255], true, true, false);
    }

    fn ptz_paint_scrollbar(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, total: usize, vis: usize, scroll: usize) {
        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, x0, y0, x1, y1, [20, 30, 50, 255], false);
        let track_h = (y1 - y0 - 8).max(20);
        let max_s = total.saturating_sub(vis);
        let th = if total <= vis {
            track_h
        } else {
            ((track_h * (vis as i32)) / (total as i32)).max(24)
        };
        let ty = if max_s == 0 {
            y0 + 4
        } else {
            y0 + 4 + (((track_h - th) * (scroll.min(max_s) as i32)) / (max_s as i32))
        };
        let col = if self.ptz_is_hovered(x0, y0, x1, y1) {
            [104, 168, 244, 255]
        } else {
            [74, 132, 212, 255]
        };
        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, x0 + 2, ty, x1 - 2, ty + th, col, false);
    }

    fn ptz_draw_header(&mut self) {
        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 0, 0, PTZ_W as i32, 52, [16, 28, 42, 255], false);
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 18, 12, 1, "PTZ ARCHIVER (.PTZ)", [112, 248, 198, 255], true, true, false);
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 18, 30, 1, "SOLID PTZ2 ENGINE  |  MULTI-CORE  |  SHA-256", [158, 196, 232, 255], true, true, false);
        let c_on = self.tab == PtzTab::Compress;
        let e_on = self.tab == PtzTab::Extract;
        self.ptz_paint_btn(344, 10, 496, 42, "COMPRESS", if c_on { [34, 108, 168, 255] } else { [26, 40, 66, 255] }, [92, 158, 224, 255]);
        self.ptz_paint_btn(504, 10, 676, 42, "OPEN / EXTRACT", if e_on { [34, 108, 168, 255] } else { [26, 40, 66, 255] }, [92, 158, 224, 255]);
        self.ptz_paint_btn(926, 10, 1022, 42, "F11 FULL", if self.fullscreen_active { [44, 112, 184, 255] } else { [26, 40, 66, 255] }, [92, 148, 220, 255]);
    }

    fn ptz_draw_compress_view(&mut self) {
        self.ptz_paint_btn(26, 68, 138, 100, "+ ADD FILES", [34, 58, 96, 255], [96, 148, 220, 255]);
        self.ptz_paint_btn(146, 68, 266, 100, "+ ADD FOLDER", [34, 58, 96, 255], [96, 148, 220, 255]);
        self.ptz_paint_btn(274, 68, 364, 100, "REMOVE", [48, 44, 68, 255], [136, 128, 180, 255]);
        self.ptz_paint_btn(372, 68, 452, 100, "CLEAR", [48, 44, 68, 255], [136, 128, 180, 255]);
        self.ptz_paint_btn(490, 68, 556, 100, "FAST", if self.level == PtzLevel::Fast { [44, 108, 178, 255] } else { [24, 36, 58, 255] }, [88, 138, 206, 255]);
        self.ptz_paint_btn(562, 68, 646, 100, "BALANCED", if self.level == PtzLevel::Balanced { [44, 108, 178, 255] } else { [24, 36, 58, 255] }, [88, 138, 206, 255]);
        self.ptz_paint_btn(652, 68, 724, 100, "ULTRA", if self.level == PtzLevel::Ultra { [44, 108, 178, 255] } else { [24, 36, 58, 255] }, [88, 138, 206, 255]);
        self.ptz_paint_btn(730, 68, 790, 100, "MAX", if self.level == PtzLevel::Max { [126, 76, 182, 255] } else { [24, 36, 58, 255] }, [154, 124, 220, 255]);
        self.ptz_paint_btn(804, 68, 1014, 100, "COMPRESS TO .PTZ", [28, 132, 78, 255], [100, 240, 158, 255]);

        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 28, 108, 1, self.level.hint(), [136, 194, 240, 255], true, true, false);

        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 26, 124, 1014, 314, [10, 15, 26, 255], false);
        stroke_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 26, 124, 1014, 314, 1, [48, 76, 120, 255], false);
        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 26, 124, 1014, 148, [22, 34, 56, 255], false);
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 36, 132, 1, &format!("STAGED ITEMS FOR COMPRESSION ({})", self.staged_inputs.len()), [148, 214, 255, 255], true, true, false);
        if self.staged_inputs.is_empty() {
            let dz_hov = self.ptz_is_hovered(38, 158, 1002, 304);
            let dz_bg = if dz_hov { [20, 32, 54, 255] } else { [14, 22, 38, 255] };
            let dz_br = if dz_hov { [108, 224, 178, 255] } else { [54, 88, 138, 255] };
            fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 38, 158, 1002, 304, dz_bg, false);
            stroke_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 38, 158, 1002, 304, 1, dz_br, false);
            draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 316, 212, 1, "DROP FILES OR FOLDERS HERE TO COMPRESS INTO .PTZ", [148, 232, 206, 255], true, true, false);
            draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 356, 238, 1, "or click inside this box to pick files", [160, 194, 228, 255], true, true, false);
        } else {
            let max_vis = 6usize;
            let total = self.staged_inputs.len();
            let start = self.staged_scroll.min(total.saturating_sub(max_vis));
            let end = (start + max_vis).min(total);
            for ri in 0..(end - start) {
                let idx = start + ri;
                let y0 = 152 + (ri as i32) * 26;
                let sel = self.selected_staged == Some(idx);
                let hov = self.ptz_is_hovered(28, y0, 994, y0 + 24);
                let bg = if sel {
                    [32, 62, 104, 255]
                } else if hov {
                    [24, 40, 68, 255]
                } else if ri % 2 == 0 {
                    [14, 20, 34, 255]
                } else {
                    [18, 26, 44, 255]
                };
                fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 28, y0, 994, y0 + 24, bg, false);
                let item = &self.staged_inputs[idx];
                let kind = if item.is_dir() { "[DIR] " } else { "[FILE]" };
                let kcol = if item.is_dir() { [255, 224, 118, 255] } else { [132, 238, 186, 255] };
                draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 36, y0 + 8, 1, kind, kcol, true, true, false);
                let shown = ptz_trim_tail(&item.display().to_string(), 144);
                draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 90, y0 + 8, 1, &shown, [220, 236, 255, 255], true, true, false);
            }
            self.ptz_paint_scrollbar(996, 152, 1012, 308, total, max_vis, start);
        }

        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 26, 335, 1, "ARCHIVE (.PTZ):", [206, 224, 248, 255], true, true, false);
        let o = self.out_ptz.clone();
        self.ptz_paint_box(156, 324, 886, 354, &o, self.active_field == PtzField::OutPtz);
        self.ptz_paint_btn(894, 324, 1014, 354, "SAVE AS...", [34, 54, 90, 255], [96, 148, 220, 255]);

        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 26, 373, 1, "COMMENT:", [206, 224, 248, 255], true, true, false);
        let cm = self.comment.clone();
        self.ptz_paint_box(156, 362, 1014, 392, &cm, self.active_field == PtzField::Comment);

        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 26, 404, 1014, 632, [15, 23, 40, 255], false);
        stroke_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 26, 404, 1014, 632, 1, [54, 86, 138, 255], false);
        if let Some(ref rep) = self.last_compress.clone() {
            let line1 = format!(
                "PTZ{} ARCHIVE READY | {} FILES | {} DIRS | {} SOLID BLOCKS | DEDUP: {} | TIME: {:.1} MS",
                rep.format_ver, rep.file_count, rep.dir_count, rep.solid_blocks, ptz_fmt_bytes(rep.dedup_saved_bytes), rep.elapsed_ms
            );
            let line2 = format!(
                "SIZE: {} -> {}   |   RATIO: {:.2}X  ({:.1}% SPACE SAVED)   |   SHA-256 SEAL: VERIFIED",
                ptz_fmt_bytes(rep.total_raw_bytes), ptz_fmt_bytes(rep.archive_bytes), rep.ratio, rep.saved_pct
            );
            draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 38, 420, 1, &line1, [144, 244, 188, 255], true, true, false);
            draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 38, 444, 1, &line2, [224, 240, 255, 255], true, true, false);
            let cols = [
                [112, 128, 152, 255], [72, 148, 224, 255], [64, 196, 168, 255],
                [152, 118, 228, 255], [228, 136, 92, 255], [242, 184, 72, 255],
                [56, 208, 128, 255], [232, 108, 178, 255], [255, 198, 86, 255],
            ];
            let tot = rep.codec_counts.iter().sum::<usize>().max(1);
            let mut bx = 38i32;
            for (ci, &cnt) in rep.codec_counts.iter().enumerate() {
                if cnt == 0 { continue; }
                let sw = ((cnt * 960) / tot).max(10) as i32;
                let bx1 = (bx + sw).min(998);
                fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, bx, 472, bx1, 502, cols[ci], false);
                bx = bx1;
            }
            let c_names = ["Stored", "LZSS", "rANS", "LZSS+rANS", "Delta+rANS", "Poly4+rANS", "PTZ-LZ2", "PTZ-BWT", "PTZ-CM"];
            let c_str: Vec<String> = rep.codec_counts.iter().enumerate()
                .filter(|(_, &c)| c > 0)
                .map(|(i, &c)| format!("{}={}", c_names[i], c))
                .collect();
            let leg = format!("ACTIVE ENGINES: {}", c_str.join("   "));
            draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 38, 520, 1, &leg[..leg.len().min(150)], [196, 222, 250, 255], true, true, false);
            self.ptz_paint_btn(38, 576, 230, 610, "OPEN IN EXTRACTOR", [34, 76, 138, 255], [104, 174, 246, 255]);
            self.ptz_paint_btn(242, 576, 434, 610, "SHOW IN EXPLORER", [28, 118, 78, 255], [96, 232, 162, 255]);
        } else {
            draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 38, 432, 1, "PTZ2 SOLID ARCHIVE ENGINE — DESIGNED TO BEAT STANDARD ZIP, ZSTD & BZIP2", [148, 214, 255, 255], true, true, false);
            draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 38, 464, 1, "1. Groups similar files (Code / Executables / BMP Images / Binary) into solid blocks.", [204, 224, 248, 255], true, true, false);
            draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 38, 490, 1, "2. Applies bijective pre-filters (BCJ-x86+Jcc, Paeth-BMP, Poly4-BMP, StrideDelta).", [204, 224, 248, 255], true, true, false);
            draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 38, 516, 1, "3. Races PTZ-LZ2 (4MB win), SA-IS PTZ-BWT, & 5-Model Context Mixing (PTZ-CM).", [204, 224, 248, 255], true, true, false);
        }
    }

    fn ptz_draw_extract_view(&mut self) {
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 26, 79, 1, ".PTZ ARCHIVE:", [206, 224, 248, 255], true, true, false);
        let iz = self.in_ptz.clone();
        self.ptz_paint_box(156, 68, 886, 98, &iz, self.active_field == PtzField::InPtz);
        self.ptz_paint_btn(894, 68, 1014, 98, "OPEN .PTZ", [34, 54, 90, 255], [96, 148, 220, 255]);

        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 26, 117, 1, "EXTRACT TO:", [206, 224, 248, 255], true, true, false);
        let ed = self.extract_dir.clone();
        self.ptz_paint_box(156, 106, 886, 136, &ed, self.active_field == PtzField::ExtractDir);
        self.ptz_paint_btn(894, 106, 1014, 136, "BROWSE DIR", [34, 54, 90, 255], [96, 148, 220, 255]);

        self.ptz_paint_btn(26, 146, 126, 178, "INSPECT", [34, 58, 96, 255], [96, 148, 220, 255]);
        self.ptz_paint_btn(134, 146, 258, 178, "TEST SHA-256", [38, 74, 120, 255], [108, 182, 248, 255]);
        self.ptz_paint_btn(266, 146, 406, 178, "EXTRACT ALL", [28, 132, 78, 255], [100, 240, 158, 255]);
        self.ptz_paint_btn(414, 146, 582, 178, "EXTRACT SELECTED", [38, 86, 152, 255], [112, 194, 255, 255]);
        self.ptz_paint_btn(590, 146, 736, 178, "OPEN FOLDER", [42, 64, 104, 255], [104, 158, 224, 255]);

        let (v_lbl, v_bg, v_br) = match self.verified_state {
            Some(true) => ("SHA-256: VERIFIED", [24, 96, 56, 255], [96, 240, 148, 255]),
            Some(false) => ("SHA-256: CORRUPT!", [122, 32, 36, 255], [255, 110, 110, 255]),
            None => ("SHA-256: SEAL OK", [32, 58, 88, 255], [96, 168, 224, 255]),
        };
        self.ptz_paint_btn(746, 146, 1014, 178, v_lbl, v_bg, v_br);

        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 26, 188, 1014, 238, [16, 24, 42, 255], false);
        stroke_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 26, 188, 1014, 238, 1, [54, 86, 138, 255], false);
        if let Some(ref rep) = self.report {
            let s1 = format!(
                "PTZ{} | FILES: {} | DIRS: {} | BLOCKS: {} | DEDUP: {} | COMMENT: {}",
                rep.format_ver, rep.file_count, rep.dir_count, rep.solid_blocks, ptz_fmt_bytes(rep.dedup_saved_bytes), rep.comment
            );
            let s2 = format!(
                "RAW {} -> {} ({:.2}X RATIO / {:.1}% SAVED) | SEAL_OK={}   (Double-click a row to extract)",
                ptz_fmt_bytes(rep.total_raw_bytes), ptz_fmt_bytes(rep.archive_bytes), rep.ratio, rep.saved_pct, rep.seal_ok
            );
            let s1_tr: String = s1.chars().take(156).collect();
            let s2_tr: String = s2.chars().take(156).collect();
            draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 36, 198, 1, &s1_tr, [220, 238, 255, 255], true, true, false);
            draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 36, 218, 1, &s2_tr, [144, 238, 192, 255], true, true, false);
        } else {
            draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 36, 208, 1, "Drop any .ptz archive onto this window or click [OPEN .PTZ] to inspect and extract.", [172, 206, 238, 255], true, true, false);
        }

        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 26, 248, 1014, 632, [10, 14, 24, 255], false);
        stroke_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 26, 248, 1014, 632, 1, [48, 72, 116, 255], false);
        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 26, 248, 1014, 274, [24, 36, 58, 255], false);
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 36, 256, 1, "PATH", [148, 212, 255, 255], true, true, false);
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 500, 256, 1, "ORIGINAL", [148, 212, 255, 255], true, true, false);
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 594, 256, 1, "PACKED", [148, 212, 255, 255], true, true, false);
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 682, 256, 1, "CODEC", [148, 212, 255, 255], true, true, false);
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 786, 256, 1, "FILTER", [148, 212, 255, 255], true, true, false);
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 896, 256, 1, "BLK", [148, 212, 255, 255], true, true, false);

        if let Some(ref rep) = self.report.clone() {
            let max_vis = 13usize;
            let total = rep.entries.len();
            let start = self.entry_scroll.min(total.saturating_sub(max_vis));
            let end = (start + max_vis).min(total);
            for (ri, ent) in rep.entries[start..end].iter().enumerate() {
                let idx = start + ri;
                let y0 = 278 + (ri as i32) * 26;
                let sel = self.selected_entry == Some(idx);
                let hov = self.ptz_is_hovered(28, y0, 994, y0 + 24);
                let bg = if sel {
                    [32, 66, 112, 255]
                } else if hov {
                    [22, 36, 62, 255]
                } else if ri % 2 == 0 {
                    [14, 20, 34, 255]
                } else {
                    [18, 26, 44, 255]
                };
                fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 28, y0, 994, y0 + 24, bg, false);
                let ptxt = if ent.is_dir { format!("{}/", ent.rel_path) } else { ent.rel_path.clone() };
                draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 36, y0 + 8, 1, &ptz_trim_tail(&ptxt, 72), [214, 232, 255, 255], true, true, false);
                if ent.is_dir {
                    draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 500, y0 + 8, 1, "<DIR>", [255, 224, 128, 255], true, true, false);
                } else {
                    draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 500, y0 + 8, 1, &ptz_fmt_bytes(ent.raw_len), [248, 224, 144, 255], true, true, false);
                    draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 594, y0 + 8, 1, &format!("~{}", ptz_fmt_bytes(ent.comp_len)), [144, 238, 192, 255], true, true, false);
                    draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 682, y0 + 8, 1, ent.codec.label(), [182, 212, 250, 255], true, true, false);
                    draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 786, y0 + 8, 1, ent.filter.ptz_filter_label(), [198, 226, 178, 255], true, true, false);
                    draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 896, y0 + 8, 1, &format!("B{}", ent.blob_id), [164, 212, 204, 255], true, true, false);
                }
            }
            self.ptz_paint_scrollbar(996, 278, 1012, 620, total, max_vis, start);
        }
    }

    fn ptz_draw_progress_overlay(&mut self) {
        let Some((frac, ref phase)) = self.busy_progress.clone() else {
            return;
        };
        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 200, 272, 840, 396, [14, 22, 38, 255], false);
        stroke_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 200, 272, 840, 396, 2, [96, 216, 168, 255], false);
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 224, 294, 1, phase, [224, 246, 255, 255], true, true, false);
        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 224, 326, 816, 354, [24, 36, 58, 255], false);
        stroke_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 224, 326, 816, 354, 1, [64, 102, 158, 255], false);
        let fill_w = ((590.0 * frac.clamp(0.0, 1.0)) as i32).max(4);
        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 225, 327, 225 + fill_w, 353, [38, 168, 104, 255], false);
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 496, 368, 1, &format!("{:.0}%", (frac * 100.0).clamp(0.0, 100.0)), [144, 244, 188, 255], true, true, false);
    }

    pub fn render_ptz_gui(&mut self) -> &[u8] {
        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 0, 0, PTZ_W as i32, PTZ_H as i32, [10, 14, 24, 255], false);
        self.ptz_draw_header();
        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 14, 58, (PTZ_W as i32) - 14, 642, [12, 18, 32, 255], false);
        stroke_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 14, 58, (PTZ_W as i32) - 14, 642, 1, [48, 76, 122, 255], false);
        match self.tab {
            PtzTab::Compress => self.ptz_draw_compress_view(),
            PtzTab::Extract => self.ptz_draw_extract_view(),
        }
        self.ptz_draw_progress_overlay();
        fill_rect_rgba(&mut self.rgba, PTZ_W, PTZ_H, 0, 648, PTZ_W as i32, PTZ_H as i32, [18, 26, 44, 255], false);
        let col = if self.status_err { [255, 136, 136, 255] } else { [156, 236, 255, 255] };
        let st = ptz_trim_tail(&self.status_msg, 134);
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 16, 658, 1, &st, col, true, true, false);
        draw_text_rgba(&mut self.rgba, PTZ_W, PTZ_H, 892, 658, 1, &format!("MODE: {}", self.level.label().to_ascii_uppercase()), [144, 240, 192, 255], true, true, false);
        &self.rgba
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn ptz_gui_core_stage_compress_selective_extract_and_render() {
        let root = std::env::temp_dir().join(format!("stackc_ptz_gui_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("Docs");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a.txt"), b"Hello PTZ World! ".repeat(24)).unwrap();
        let solo = root.join("solo.bin");
        fs::write(&solo, vec![0x77u8; 1024]).unwrap();

        let pool = ParallelPool::new(Some(2));
        let mut gui = PtzGuiState::new();
        assert_eq!(gui.render_ptz_gui().len(), PTZ_W * PTZ_H * 4);
        assert_eq!(gui.ptz_gui_click(300, 220, &pool), Some(PtzUiRequest::AddFiles));

        gui.ptz_handle_dropped_paths(&[dir.clone(), solo.clone()]);
        assert_eq!(gui.tab, PtzTab::Compress);
        assert_eq!(gui.staged_inputs.len(), 2);

        let arch = root.join("my_pack.ptz");
        gui.out_ptz = arch.display().to_string();
        assert_eq!(gui.ptz_gui_click(850, 84, &pool), Some(PtzUiRequest::StartCompress));
        let rep = gui.ptz_do_compress(&pool).expect("compress");
        assert_eq!(rep.file_count, 2);
        assert_eq!(rep.format_ver, 2);
        assert_eq!(gui.render_ptz_gui().len(), PTZ_W * PTZ_H * 4);

        gui.ptz_handle_dropped_paths(std::slice::from_ref(&arch));
        assert_eq!(gui.tab, PtzTab::Extract);
        assert!(gui.ptz_do_verify(&pool).is_ok());

        let out_ext = root.join("out");
        gui.extract_dir = out_ext.display().to_string();
        gui.selected_entry = Some(0);
        let _ = gui.ptz_do_extract_selected(&pool).expect("sel extract");
        assert_eq!(gui.ptz_do_extract_all(&pool).expect("extract all"), 2);
        assert_eq!(fs::read(out_ext.join("solo.bin")).unwrap(), vec![0x77u8; 1024]);
        assert_eq!(gui.render_ptz_gui().len(), PTZ_W * PTZ_H * 4);

        let _ = fs::remove_dir_all(&root);
    }
}
