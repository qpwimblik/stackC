//! Consolidated Native Win32 SAE Library Front-End & Auto-Updater GUI (`sae_library_ui`).
//!
//! Unifies the standalone SAE/SAI Library Browser, Plain-Text Weekly Advances Reader
//! (`DEEP_CALC_WEEKLY_UPDATE.txt`), and Live Auto-Updater Controls (`Sync Now`, `Pause/Resume`)
//! directly inside `sae_updater.exe`. Pure Rust `std` + Win32 FFI (`user32`, `gdi32`, `comdlg32`).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Mutex;

use crate::sae;
use crate::sae_updater::{
    clear_deleted_apps, delete_sae_program, load_deleted_app_slugs, read_status_summary, sync_all,
    unmark_app_deleted, SaeUpdaterConfig,
};

pub use crate::sae_library_data::*;

/// Verifies pure-Rust UI helpers (escape-aware JSON parsing, pagination, text wrapping).
pub fn verify_library_ui_assets() -> bool {
    let sample = r#"{"path":"C:\\sae_lib\\demo.sae","note":"quoted \"ok\"","valid":true}"#;
    let dec = json_str_field(sample, "path");
    let vld = json_tok_field(sample, "valid");
    let wrap = wrap_text_lines("Alpha evolve weekly score improvement summary line", 28);
    dec == r"C:\sae_lib\demo.sae"
        && vld == "true"
        && strip_sae_ext("GAME.SAE") == "GAME"
        && calc_per_page(720) >= 6
        && calc_total_pages(26, 8) == 4
        && wrap.lines().count() >= 2
}

#[cfg(windows)]
mod win_ui {
    use super::*;
    use crate::win_tray_common::ffi::{
        self as wt, to_wide, CreateBitmap, CreateIconIndirect, DeleteObject, DestroyIcon, HBITMAP,
        HICON, HINSTANCE, HWND, LPARAM, LRESULT, WPARAM,
    };
    use std::ffi::c_void;
    use std::process::Command;
    use std::ptr::{null, null_mut};
    use std::sync::OnceLock;
    use std::time::UNIX_EPOCH;

    type HDC = *mut c_void;
    type HBRUSH = *mut c_void;
    type HFONT = *mut c_void;
    type HGDIOBJ = *mut c_void;
    type HGLOBAL = *mut c_void;
    type HMODULE = *mut c_void;

    const ACT_INSTALL: i32 = 1;
    const ACT_AI_STATUS: i32 = 3;
    const ACT_LAUNCH: i32 = 4;
    const ACT_REFRESH: i32 = 5;
    const ACT_UNINSTALL: i32 = 6;
    const ACT_PROF_BUDGET: i32 = 10;
    const ACT_PROF_BALANCED: i32 = 11;
    const ACT_PROF_HIGH: i32 = 12;
    const ACT_PREV_PAGE: i32 = 20;
    const ACT_NEXT_PAGE: i32 = 21;
    const ACT_TOGGLE_WEEKLY: i32 = 30;
    const ACT_WK_TOP: i32 = 31;
    const ACT_WK_UP: i32 = 32;
    const ACT_WK_DOWN: i32 = 33;
    const ACT_WK_RELOAD: i32 = 34;
    const ACT_WK_COPY: i32 = 35;
    const ACT_WK_BACK: i32 = 36;
    const ACT_OPEN_GUIDE: i32 = 37;
    const ACT_DOC_TAB_WEEKLY: i32 = 38;
    const ACT_DOC_TAB_GUIDE: i32 = 39;
    const ACT_DOC_TAB_SOTA: i32 = 42;
    const ACT_RESTORE_DELETED: i32 = 43;
    const ACT_CAT_ALL: i32 = 50;
    const ACT_CAT_GAMES: i32 = 51;
    const ACT_CAT_DEMOS: i32 = 52;
    const ACT_CAT_APPS: i32 = 53;
    const ACT_SYNC_NOW: i32 = 40;
    const ACT_PAUSE_RESUME: i32 = 41;
    const ACT_APP_BASE: i32 = 200;

    pub const WM_SYNC_DONE: u32 = 0x8000 + 7;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct MINMAXINFO {
        pt_reserved: wt::Point,
        pt_max_size: wt::Point,
        pt_max_position: wt::Point,
        pt_min_track_size: wt::Point,
        pt_max_track_size: wt::Point,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct RECT {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PAINTSTRUCT {
        hdc: HDC,
        f_erase: i32,
        rc_paint: RECT,
        f_restore: i32,
        f_inc_update: i32,
        rgb_reserved: [u8; 32],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct RGBQUAD {
        b: u8,
        g: u8,
        r: u8,
        a: u8,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct BITMAPINFO {
        header: wt::BitmapInfoHeader,
        colors: [RGBQUAD; 1],
    }

    #[repr(C)]
    struct WNDCLASSEXW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: HINSTANCE,
        h_icon: HGLOBAL,
        h_cursor: HICON,
        hbr_background: HBRUSH,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: HGLOBAL,
    }

    #[repr(C)]
    struct OPENFILENAMEW {
        l_struct_size: u32,
        hwnd_owner: HWND,
        h_instance: HINSTANCE,
        lpstr_filter: *const u16,
        lpstr_custom_filter: *mut u16,
        n_max_cust_filter: u32,
        n_filter_index: u32,
        lpstr_file: *mut u16,
        n_max_file: u32,
        lpstr_file_title: *mut u16,
        n_max_file_title: u32,
        lpstr_initial_dir: *const u16,
        lpstr_title: *const u16,
        flags: u32,
        n_file_offset: u16,
        n_file_extension: u16,
        lpstr_def_ext: *const u16,
        l_cust_data: LPARAM,
        lpfn_hook: *const c_void,
        lp_template_name: *const u16,
        pv_reserved: *mut c_void,
        dw_reserved: u32,
        flags_ex: u32,
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassExW(wc: *const WNDCLASSEXW) -> u16;
        fn CreateWindowExW(
            dw_ex: u32, cls: *const u16, wnd: *const u16, st: u32, x: i32, y: i32, w: i32,
            h: i32, par: HWND, menu: *mut c_void, hi: HINSTANCE, lp: *mut c_void,
        ) -> HWND;
        fn UpdateWindow(hwnd: HWND) -> i32;
        fn DestroyWindow(hwnd: HWND) -> i32;
        fn InvalidateRect(hwnd: HWND, r: *const RECT, er: i32) -> i32;
        fn BeginPaint(hwnd: HWND, ps: *mut PAINTSTRUCT) -> HDC;
        fn EndPaint(hwnd: HWND, ps: *const PAINTSTRUCT) -> i32;
        fn GetDC(hwnd: isize) -> isize;
        fn ReleaseDC(hwnd: isize, hdc: isize) -> i32;
        fn GetClientRect(hwnd: HWND, r: *mut RECT) -> i32;
        fn LoadCursorW(hi: HINSTANCE, name: *const u16) -> HICON;
        fn SetWindowLongPtrW(hwnd: HWND, idx: i32, val: isize) -> isize;
        fn GetWindowLongPtrW(hwnd: HWND, idx: i32) -> isize;
        fn SetWindowTextW(hwnd: HWND, txt: *const u16) -> i32;
        fn SetProcessDPIAware() -> i32;
        fn FillRect(hdc: HDC, r: *const RECT, hbr: HBRUSH) -> i32;
        fn FrameRect(hdc: HDC, r: *const RECT, hbr: HBRUSH) -> i32;
        fn DrawTextW(hdc: HDC, txt: *const u16, cch: i32, r: *mut RECT, fmt: u32) -> i32;
        fn ScreenToClient(hwnd: HWND, pt: *mut wt::Point) -> i32;
        fn SendMessageW(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn SetCapture(hwnd: HWND) -> HWND;
        fn ReleaseCapture() -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateCompatibleDC(hdc: HDC) -> HDC;
        fn CreateCompatibleBitmap(hdc: HDC, cx: i32, cy: i32) -> HBITMAP;
        fn SelectObject(hdc: HDC, h: HGDIOBJ) -> HGDIOBJ;
        fn BitBlt(
            hdc: HDC, x: i32, y: i32, cx: i32, cy: i32, src: HDC, x1: i32, y1: i32, rop: u32,
        ) -> i32;
        fn DeleteDC(hdc: HDC) -> i32;
        fn CreateSolidBrush(col: u32) -> HBRUSH;
        fn CreateFontW(
            ch: i32, cw: i32, ce: i32, co: i32, cwt: i32, bi: u32, bu: u32, bs: u32, cs: u32,
            op: u32, cp: u32, q: u32, pf: u32, face: *const u16,
        ) -> HFONT;
        fn SetTextColor(hdc: HDC, col: u32) -> u32;
        fn SetBkMode(hdc: HDC, mode: i32) -> i32;
        fn StretchDIBits(
            hdc: HDC, xd: i32, yd: i32, dw: i32, dh: i32, xs: i32, ys: i32, sw: i32, sh: i32,
            bits: *const c_void, bmi: *const BITMAPINFO, usage: u32, rop: u32,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> HMODULE;
    }

    #[link(name = "comdlg32")]
    extern "system" {
        fn GetOpenFileNameW(lpofn: *mut OPENFILENAMEW) -> i32;
    }

    fn rgb(r: i32, g: i32, b: i32) -> u32 {
        (r.clamp(0, 255) as u32)
            | ((g.clamp(0, 255) as u32) << 8)
            | ((b.clamp(0, 255) as u32) << 16)
    }

    struct LibWinState {
        hwnd: HWND,
        hosted_in_tray: bool,
        cfg: SaeUpdaterConfig,
        bridge: UpdaterUiBridge,
        apps: Vec<InstalledApp>,
        category: u8,
        sel_idx: Option<usize>,
        page: usize,
        cur_sae: String,
        insp_json: String,
        profile: String,
        status: String,
        view_mode: u8,
        doc_tab: u8, // 0=Weekly Update, 1=Codebase Guide, 2=SOTA Research
        deleted_count: usize,
        weekly: WeeklyState,
        guide: WeeklyState,
        sota: WeeklyState,
        hits: Vec<HitBox>,
        width: i32,
        height: i32,
        font_bold: HFONT,
        font_mono: HFONT,
        font_small: HFONT,
        cur_hicon: HICON,
        ico_prefix: PathBuf,
        main_icon_cache: PathBuf,
        bmp_cache: HashMap<PathBuf, (u64, u64, usize, usize, Vec<u8>)>,
        sync_in_flight: bool,
        doc_sb: crate::win_tray_common::UiScrollbar,
        sb_drag_active: bool,
        sb_drag_grab_y: i32,
    }

    static HOSTED_HWND: OnceLock<Mutex<usize>> = OnceLock::new();

    fn hosted_slot() -> &'static Mutex<usize> {
        HOSTED_HWND.get_or_init(|| Mutex::new(0))
    }

    fn fill_rect_b(
        dc: HDC, x: i32, y: i32, w: i32, h: i32, r: i32, g: i32, b: i32, br: i32, bg: i32, bb: i32,
    ) {
        let rc = RECT { left: x, top: y, right: x + w, bottom: y + h };
        unsafe {
            let hbr = CreateSolidBrush(rgb(r, g, b));
            FillRect(dc, &rc, hbr);
            DeleteObject(hbr);
            if br >= 0 && bg >= 0 && bb >= 0 {
                let bbr = CreateSolidBrush(rgb(br, bg, bb));
                FrameRect(dc, &rc, bbr);
                DeleteObject(bbr);
            }
        }
    }

    fn draw_text_f(
        st: &LibWinState, dc: HDC, s: &str, x: i32, y: i32, w: i32, h: i32, r: i32, g: i32, b: i32,
        align: i32, font_id: i32,
    ) {
        if s.is_empty() || w <= 0 || h <= 0 {
            return;
        }
        let font = match font_id {
            1 => st.font_bold,
            2 => st.font_mono,
            _ => st.font_small,
        };
        let flags = match align {
            3 => 0x0010 | 0x0800 | 0x2000,
            4 => 0x0020 | 0x8000 | 0x0800,
            _ => {
                let aflag = match align { 1 => 1u32, 2 => 2u32, _ => 0u32 };
                0x0020 | 0x0004 | 0x8000 | 0x0800 | aflag
            }
        };
        let wide = to_wide(s);
        let mut rc = RECT { left: x, top: y, right: x + w, bottom: y + h };
        unsafe {
            SelectObject(dc, font);
            SetTextColor(dc, rgb(r, g, b));
            SetBkMode(dc, 1);
            DrawTextW(dc, wide.as_ptr(), wide.len().saturating_sub(1) as i32, &mut rc, flags);
        }
    }

    fn draw_btn(
        st: &mut LibWinState, dc: HDC, x: i32, y: i32, w: i32, h: i32, lbl: &str,
        r: i32, g: i32, b: i32, br: i32, bg: i32, bb: i32, act: i32,
    ) {
        fill_rect_b(dc, x, y, w, h, r, g, b, br, bg, bb);
        draw_text_f(st, dc, lbl, x + 6, y + 2, w - 12, h - 4, 248, 250, 252, 1, 1);
        st.hits.push(HitBox { x, y, w, h, act });
    }

    fn draw_badge(st: &LibWinState, dc: HDC, x: i32, y: i32, w: i32, txt: &str, r: i32, g: i32, b: i32) {
        fill_rect_b(dc, x, y, w, 26, r, g, b, r, g, b);
        draw_text_f(st, dc, txt, x + 6, y + 4, w - 12, 18, 248, 250, 252, 1, 1);
    }

    fn draw_bmp_cached(st: &mut LibWinState, dc: HDC, path: &Path, x: i32, y: i32, w: i32, h: i32) {
        let Ok(meta) = fs::metadata(path) else { return; };
        let flen = meta.len();
        let mtime = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
        let hit = st.bmp_cache.get(path).and_then(|e| if e.0 == flen && e.1 == mtime { Some((e.2, e.3, e.4.as_ptr())) } else { None });
        let (iw, ih, ptr) = if let Some(h0) = hit {
            h0
        } else {
            let Ok(bytes) = fs::read(path) else { return; };
            if bytes.len() < 54 || &bytes[0..2] != b"BM" { return; }
            let off = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
            let iw = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]).unsigned_abs() as usize;
            let ih_raw = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
            let ih = ih_raw.unsigned_abs() as usize;
            let bpp = u16::from_le_bytes([bytes[28], bytes[29]]) as usize;
            if iw == 0 || ih == 0 || (bpp != 24 && bpp != 32) { return; }
            let ch = bpp / 8;
            let Some(row_b) = iw.checked_mul(ch).and_then(|v| v.checked_add(3)).map(|v| v & !3) else { return; };
            let Some(rgba_len) = iw.checked_mul(ih).and_then(|v| v.checked_mul(4)) else { return; };
            if rgba_len > 64 * 1024 * 1024 { return; }
            let mut bgra = vec![255u8; rgba_len];
            for ry in 0..ih {
                let sy = if ih_raw > 0 { ih - 1 - ry } else { ry };
                let srow = off + sy * row_b;
                if srow + iw * ch > bytes.len() { break; }
                for rx in 0..iw {
                    let s = srow + rx * ch;
                    let d = (ry * iw + rx) * 4;
                    bgra[d] = bytes[s];
                    bgra[d + 1] = bytes[s + 1];
                    bgra[d + 2] = bytes[s + 2];
                    bgra[d + 3] = if ch == 4 { bytes[s + 3] } else { 255 };
                }
            }
            if st.bmp_cache.len() >= 64 { st.bmp_cache.clear(); }
            st.bmp_cache.insert(path.to_path_buf(), (flen, mtime, iw, ih, bgra));
            let Some(e) = st.bmp_cache.get(path) else { return; };
            (e.2, e.3, e.4.as_ptr())
        };
        let scale = ((w.max(16) as f64) / (iw as f64)).min((h.max(16) as f64) / (ih as f64));
        let dw = ((iw as f64) * scale).round() as i32;
        let dh = ((ih as f64) * scale).round() as i32;
        let dx = x + (w - dw) / 2;
        let dy = y + (h - dh) / 2;
        let bmi = BITMAPINFO {
            header: wt::BitmapInfoHeader {
                bi_size: std::mem::size_of::<wt::BitmapInfoHeader>() as u32,
                bi_width: iw as i32, bi_height: -(ih as i32), bi_planes: 1, bi_bit_count: 32,
                bi_compression: 0, bi_size_image: 0, bi_x_pels_per_meter: 0, bi_y_pels_per_meter: 0,
                bi_clr_used: 0, bi_clr_important: 0,
            },
            colors: [RGBQUAD::default()],
        };
        unsafe { StretchDIBits(dc, dx, dy, dw, dh, 0, 0, iw as i32, ih as i32, ptr as *const c_void, &bmi, 0, 0x00CC_0020); }
    }

    fn apply_window_icon_bmp(st: &mut LibWinState, bmp_path: &Path) {
        let Ok(bytes) = fs::read(bmp_path) else { return; };
        if bytes.len() < 54 || &bytes[0..2] != b"BM" { return; }
        let off = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
        let iw = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]).unsigned_abs() as usize;
        let ih_raw = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
        let ih = ih_raw.unsigned_abs() as usize;
        let bpp = u16::from_le_bytes([bytes[28], bytes[29]]) as usize;
        if iw == 0 || ih == 0 || iw > 256 || ih > 256 || (bpp != 24 && bpp != 32) { return; }
        let ch = bpp / 8;
        let row_b = (iw * ch + 3) & !3;
        let mut bgra = vec![255u8; iw * ih * 4];
        for ry in 0..ih {
            let sy = if ih_raw > 0 { ih - 1 - ry } else { ry };
            let srow = off + sy * row_b;
            if srow + iw * ch > bytes.len() { break; }
            for rx in 0..iw {
                let s = srow + rx * ch;
                let d = (ry * iw + rx) * 4;
                bgra[d] = bytes[s];
                bgra[d + 1] = bytes[s + 1];
                bgra[d + 2] = bytes[s + 2];
                bgra[d + 3] = if ch == 4 { bytes[s + 3] } else { 255 };
            }
        }
        unsafe {
            let hbm_c = CreateBitmap(iw as i32, ih as i32, 1, 32, bgra.as_ptr() as *const c_void);
            let mask = vec![0u8; iw.div_ceil(16) * 2 * ih];
            let hbm_m = CreateBitmap(iw as i32, ih as i32, 1, 1, mask.as_ptr() as *const c_void);
            if hbm_c.is_null() || hbm_m.is_null() {
                if !hbm_c.is_null() { DeleteObject(hbm_c); }
                if !hbm_m.is_null() { DeleteObject(hbm_m); }
                return;
            }
            let ii = wt::IconInfo { f_icon: 1, x_hotspot: 0, y_hotspot: 0, hbm_mask: hbm_m, hbm_color: hbm_c };
            let hi = CreateIconIndirect(&ii);
            DeleteObject(hbm_c);
            DeleteObject(hbm_m);
            if hi.is_null() { return; }
            if !st.cur_hicon.is_null() { DestroyIcon(st.cur_hicon); }
            st.cur_hicon = hi;
            SendMessageW(st.hwnd, 0x0080, 0, hi as LPARAM);
            SendMessageW(st.hwnd, 0x0080, 1, hi as LPARAM);
        }
    }

    fn load_sae_selection(st: &mut LibWinState, idx: Option<usize>) {
        st.sel_idx = idx;
        let Some(i) = idx.filter(|&k| k < st.apps.len()) else {
            st.cur_sae.clear();
            st.insp_json.clear();
            unsafe { SetWindowTextW(st.hwnd, to_wide("SAE Library & Auto-Updater").as_ptr()); }
            return;
        };
        let path = st.apps[i].path.clone();
        st.cur_sae = path.clone();
        st.insp_json = sae::sc_sae_inspect(&path);
        if json_tok_field(&st.insp_json, "valid") == "true" {
            if sae::sc_sae_extract_icon(&path, &st.main_icon_cache.to_string_lossy()) == 1 {
                let p = st.main_icon_cache.clone();
                apply_window_icon_bmp(st, &p);
            }
            let mut nm = json_str_field(&st.insp_json, "name");
            if nm.is_empty() { nm = st.apps[i].name.clone(); }
            let ver = json_str_field(&st.insp_json, "version");
            unsafe { SetWindowTextW(st.hwnd, to_wide(&format!("SAE Library — {}", nm)).as_ptr()); }
            st.status = format!("Ready: {} (v{}) verified cleanly for offline sandboxed launch.", nm, ver);
        } else {
            unsafe { SetWindowTextW(st.hwnd, to_wide("SAE Library — INVALID PACKAGE").as_ptr()); }
            st.status = format!("BLOCKED: {} failed SHA-256 verification.", path);
        }
    }

    fn refresh_library_data(st: &mut LibWinState, preferred: Option<&str>, preserve_page: bool) {
        cleanup_icon_caches(&st.ico_prefix, &st.main_icon_cache);
        st.bmp_cache.clear();
        st.apps = collect_installed_apps(&st.cfg.sae_lib_dir, &st.ico_prefix);
        st.deleted_count = load_deleted_app_slugs(&st.cfg.sae_lib_dir).len();
        st.weekly = load_weekly_state(&st.cfg.sae_lib_dir, &st.cfg.workspace, st.weekly.wrap_cols);
        st.guide = load_guide_state(&st.cfg.sae_lib_dir, &st.cfg.workspace, st.weekly.wrap_cols);
        st.sota = load_sota_state(&st.cfg.sae_lib_dir, &st.cfg.workspace, st.weekly.wrap_cols);
        if st.apps.is_empty() {
            st.page = 0;
            load_sae_selection(st, None);
            return;
        }
        let target = preferred
            .and_then(|p| st.apps.iter().position(|a| a.path == p))
            .or_else(|| {
                if !st.cur_sae.is_empty() {
                    st.apps.iter().position(|a| a.path == st.cur_sae)
                } else {
                    None
                }
            })
            .or_else(|| st.sel_idx.map(|i| i.min(st.apps.len() - 1)))
            .unwrap_or(0);
        let vis = filtered_app_indices(&st.apps, st.category);
        let pp = calc_per_page(st.height);
        let pages = calc_total_pages(vis.len(), pp);
        if preserve_page {
            st.page = st.page.min(pages - 1);
        } else {
            let vis_pos = vis.iter().position(|&idx| idx == target).unwrap_or(0);
            st.page = vis_pos / pp;
        }
        load_sae_selection(st, Some(target));
    }

    fn active_doc(st: &LibWinState) -> &WeeklyState {
        match st.doc_tab {
            1 => &st.guide,
            2 => &st.sota,
            _ => &st.weekly,
        }
    }

    fn active_doc_mut(st: &mut LibWinState) -> &mut WeeklyState {
        match st.doc_tab {
            1 => &mut st.guide,
            2 => &mut st.sota,
            _ => &mut st.weekly,
        }
    }

    fn mark_active_doc_seen(st: &mut LibWinState) {
        let marker_name = match st.doc_tab {
            1 => "sae_fe_guide_seen.txt",
            2 => "sae_fe_sota_seen.txt",
            _ => "sae_fe_weekly_seen.txt",
        };
        let stamp = {
            let doc = active_doc_mut(st);
            doc.unread = false;
            doc.stamp.clone()
        };
        if !stamp.is_empty() {
            let marker = doc_seen_marker_path(&st.cfg.sae_lib_dir, marker_name);
            if let Err(e) = fs::write(&marker, &stamp) {
                st.status = format!("Note: could not save seen marker ({})", e);
            }
        }
    }

    fn updater_banner_text(st: &LibWinState) -> (&'static str, i32, i32, i32, String) {
        let code = st.bridge.state_code.load(Ordering::Relaxed);
        let paused = st.bridge.paused.load(Ordering::Relaxed);
        let (lbl, r, g, b) = if paused || code == 3 {
            ("PAUSED", 148, 163, 184)
        } else if st.sync_in_flight || code == 1 {
            ("SYNCING", 56, 189, 248)
        } else if code == 2 {
            ("UPDATED", 16, 185, 129)
        } else if code == 4 {
            ("WARN", 245, 158, 11)
        } else {
            ("SYNCED", 14, 116, 144)
        };
        let tip = st.bridge.tooltip_text.lock().map(|t| t.clone()).unwrap_or_default();
        let detail = if st.hosted_in_tray && !tip.is_empty() {
            tip
        } else {
            let snap = read_status_summary(&st.cfg);
            if snap.exists {
                format!("Runners & Apps: {} tracked | {} packages | Age {}s", snap.tracked_runners, snap.tracked_apps, snap.age_secs)
            } else {
                format!("Linked Workspace: {}", st.cfg.workspace.display())
            }
        };
        (lbl, r, g, b, detail)
    }

    fn paint_weekly_reader(st: &mut LibWinState, dc: HDC, rx: i32, rw: i32, btn_y: i32) {
        let top_y = 72;
        let sel_y = top_y + 62;
        let body_y = sel_y + 38;
        let body_h = (btn_y - 12 - body_y).max(160);
        let (hdr_title, doc_path_opt) = {
            let doc = active_doc(st);
            let ttl = match st.doc_tab {
                1 => "Weekly Codebase Guide (Maintained by AlphaEvolve & sc_top_runs_deep_calc)",
                2 => "Daily SOTA AI Research Log (arXiv + OpenAlex Comparison)",
                _ => "Weekly Advances Message (Generated by sc_top_runs_deep_calc)",
            };
            (ttl, doc.path.clone())
        };
        fill_rect_b(dc, rx, top_y, rw, 54, 17, 29, 49, 56, 189, 248);
        draw_text_f(st, dc, hdr_title, rx + 14, top_y + 7, rw - 134, 22, 56, 189, 248, 0, 1);
        let fallback_nm = match st.doc_tab {
            1 => "File: DEEP_CALC_CODEBASE_GUIDE.txt (pending)",
            2 => "File: DEEP_CALC_SOTA_RESEARCH_LOG.txt (pending)",
            _ => "File: DEEP_CALC_WEEKLY_UPDATE.txt (pending)",
        };
        let sub = if doc_path_opt.is_empty() { fallback_nm.to_string() } else { format!("File: {}", doc_path_opt) };
        draw_text_f(st, dc, &sub, rx + 14, top_y + 29, rw - 134, 18, 148, 163, 184, 0, 0);
        draw_btn(st, dc, rx + rw - 114, top_y + 10, 100, 34, "< Back", 30, 41, 59, 96, 165, 250, ACT_WK_BACK);

        // Selectable 3-Doc Tabs
        let tgap = 8;
        let tw = (rw - 2 * tgap) / 3;
        let tab_specs = [
            (0u8, "Weekly Update", st.weekly.unread, ACT_DOC_TAB_WEEKLY),
            (1u8, "Codebase Guide", st.guide.unread, ACT_DOC_TAB_GUIDE),
            (2u8, "SOTA Research Log", st.sota.unread, ACT_DOC_TAB_SOTA),
        ];
        for (ti, (idx, name, unread, act)) in tab_specs.iter().enumerate() {
            let tx = rx + (ti as i32) * (tw + tgap);
            let cur_w = if ti == 2 { rw - 2 * (tw + tgap) } else { tw };
            let active = st.doc_tab == *idx;
            let (r, g, b, br, bg, bb) = if active {
                (14, 116, 144, 56, 189, 248)
            } else if *unread {
                (15, 58, 48, 52, 211, 153)
            } else {
                (23, 33, 52, 51, 65, 85)
            };
            let lbl = if *unread && !active { format!("{} [NEW]", name) } else { (*name).to_string() };
            draw_btn(st, dc, tx, sel_y, cur_w, 30, &lbl, r, g, b, br, bg, bb, *act);
        }

        fill_rect_b(dc, rx, body_y, rw, body_h, 9, 13, 22, 51, 65, 85);
        let vis = ((body_h - 46) / 19).max(4) as usize;
        let (wrapped_copy, scroll_val) = {
            let doc = active_doc_mut(st);
            let line_cnt = if doc.wrapped.is_empty() { 0 } else { doc.wrapped.lines().count() };
            let max_scr = line_cnt.saturating_sub(vis);
            doc.scroll = doc.scroll.min(max_scr);
            (doc.wrapped.clone(), doc.scroll)
        };
        let lines: Vec<&str> = if wrapped_copy.is_empty() { Vec::new() } else { wrapped_copy.lines().collect() };
        let line_h = 19;
        if lines.is_empty() {
            st.doc_sb = crate::win_tray_common::UiScrollbar::default();
            draw_text_f(st, dc, "No plain-text report found yet. Click Sync Now or run `sc_top_runs_deep_calc.exe --codebase-guide`.", rx + 16, body_y + 18, rw - 36, 70, 226, 232, 240, 3, 0);
        } else {
            let shown = (lines.len() - scroll_val).min(vis);
            for (li, ln) in lines[scroll_val..scroll_val + shown].iter().enumerate() {
                let (r, g, b) = if ln.starts_with("====") || ln.starts_with("----") {
                    (71, 115, 165)
                } else if ln.starts_with("WEEKLY UPDATE")
                    || ln.starts_with("CODEBASE GUIDE")
                    || ln.starts_with("=== DAILY SOTA")
                {
                    (56, 189, 248)
                } else if ln.starts_with("HEADLINE:") || ln.starts_with("GUIDANCE|") || ln.starts_with("ACTION HINT:") {
                    (110, 231, 183)
                } else if ln.starts_with("[1]")
                    || ln.starts_with("[2]")
                    || ln.starts_with("[3]")
                    || ln.starts_with("[4]")
                    || ln.starts_with("COMPARISON:")
                    || ln.starts_with("SOTA PAPERS:")
                {
                    (251, 191, 36)
                } else if ln.starts_with("META:") || ln.starts_with("NOTE:") || ln.starts_with("SOTA1|") {
                    (148, 163, 184)
                } else {
                    (226, 232, 240)
                };
                draw_text_f(st, dc, ln, rx + 14, body_y + 10 + (li as i32) * line_h, rw - 42, line_h, r, g, b, 4, 2);
            }
            st.doc_sb = crate::win_tray_common::UiScrollbar::compute(
                rx + rw - 18,
                body_y + 10,
                12,
                body_h - 46,
                lines.len(),
                vis,
                scroll_val,
                false,
            );
            if st.doc_sb.active {
                let sb = st.doc_sb;
                fill_rect_b(dc, sb.track_x, sb.track_y, sb.track_w, sb.track_h, 20, 30, 48, 40, 56, 82);
                let (tr, tg, tb) = if st.sb_drag_active { (125, 224, 255) } else { (56, 189, 248) };
                fill_rect_b(dc, sb.track_x + 1, sb.thumb_y, sb.track_w - 2, sb.thumb_h, tr, tg, tb, 186, 230, 253);
            }
            let foot = format!("Lines {}-{} of {}  (Mouse Drag / Wheel / Up / Down / PgUp / PgDn)", scroll_val + 1, scroll_val + shown, lines.len());
            draw_text_f(st, dc, &foot, rx + 14, body_y + body_h - 26, rw - 28, 18, 148, 163, 184, 0, 0);
        }

        let gap = 8;
        let bw = (rw - 5 * gap) / 6;
        let lw = rw - 5 * (bw + gap);
        draw_btn(st, dc, rx, btn_y, bw, 40, "Top", 30, 41, 59, 71, 85, 105, ACT_WK_TOP);
        draw_btn(st, dc, rx + (bw + gap), btn_y, bw, 40, "Up", 30, 41, 59, 96, 165, 250, ACT_WK_UP);
        draw_btn(st, dc, rx + 2 * (bw + gap), btn_y, bw, 40, "Down", 30, 41, 59, 96, 165, 250, ACT_WK_DOWN);
        draw_btn(st, dc, rx + 3 * (bw + gap), btn_y, bw, 40, "Reload", 14, 116, 144, 56, 189, 248, ACT_WK_RELOAD);
        draw_btn(st, dc, rx + 4 * (bw + gap), btn_y, bw, 40, "Copy", 51, 65, 85, 100, 116, 139, ACT_WK_COPY);
        draw_btn(st, dc, rx + 5 * (bw + gap), btn_y, lw, 40, "Library", 5, 150, 105, 52, 211, 153, ACT_WK_BACK);
    }

    fn paint_library_right_pane(st: &mut LibWinState, dc: HDC, rx: i32, rw: i32, btn_y: i32) {
        let prof_y = st.height - 118;
        let valid = !st.cur_sae.is_empty() && !st.insp_json.is_empty() && json_tok_field(&st.insp_json, "valid") == "true";

        // 1. Selected App Card
        fill_rect_b(dc, rx, 72, rw, 128, 18, 27, 45, 51, 65, 85);
        fill_rect_b(dc, rx + 14, 90, 76, 76, 15, 23, 42, 71, 85, 105);
        let icon_p = st.main_icon_cache.clone();
        if valid && icon_p.is_file() {
            draw_bmp_cached(st, dc, &icon_p, rx + 20, 96, 64, 64);
        } else {
            draw_text_f(st, dc, "SAE", rx + 20, 116, 64, 24, 56, 189, 248, 1, 1);
        }
        let (title, pkg, codec_ln, med_ln, badge_txt, vr, vg, vb) = if valid {
            let mut nm = json_str_field(&st.insp_json, "name");
            if nm.is_empty() { nm = strip_sae_ext(Path::new(&st.cur_sae).file_name().and_then(|s| s.to_str()).unwrap_or("")).to_string(); }
            let ver = json_str_field(&st.insp_json, "version");
            let kind = json_str_field(&st.insp_json, "kind");
            let mut sha = json_str_field(&st.insp_json, "sha256");
            if sha.len() > 22 { sha.truncate(22); sha.push_str("..."); }
            let codec = if json_tok_field(&st.insp_json, "has_rans") == "true" { "SLZ1+rANS" } else { "SLZ1" };
            let raw = json_tok_field(&st.insp_json, "raw_bytes");
            let stored = json_tok_field(&st.insp_json, "stored_bytes");
            let ratio = json_tok_field(&st.insp_json, "ratio");
            let fname = Path::new(&st.cur_sae).file_name().and_then(|s| s.to_str()).unwrap_or(&st.cur_sae);
            (
                format!("{}  (v{} • {})", nm, ver, kind),
                format!("Package: {}  |  {}", fname, st.cur_sae),
                format!("SHA-256: {}  |  {}: {}/{} B ({}x)", sha, codec, stored, raw, ratio),
                find_medium_summary(&st.cfg.sae_lib_dir, &st.cur_sae),
                "VERIFIED", 16, 185, 129,
            )
        } else {
            (
                "No .sae App Selected (Install a .sai Package)".to_string(),
                format!("Library: {}", st.cfg.sae_lib_dir.display()),
                "SHA-256: -".to_string(),
                "Select an installed app or click Install .SAI".to_string(),
                "UNVERIFIED", 100, 116, 139,
            )
        };
        draw_text_f(st, dc, &title, rx + 104, 82, rw - 238, 22, 248, 250, 252, 0, 1);
        draw_text_f(st, dc, &pkg, rx + 104, 108, rw - 118, 18, 148, 163, 184, 0, 0);
        draw_text_f(st, dc, &codec_ln, rx + 104, 130, rw - 118, 18, 56, 189, 248, 0, 0);
        draw_text_f(st, dc, &med_ln, rx + 104, 152, rw - 118, 18, 167, 243, 208, 0, 0);
        draw_badge(st, dc, rx + rw - 124, 80, 110, badge_txt, vr, vg, vb);

        // 2. Weekly Advances & Codebase Guide Card
        fill_rect_b(dc, rx, 210, rw, 86, 15, 28, 44, 16, 185, 129);
        let wk_lbl = if st.weekly.unread { format!("NEW WEEKLY: {}", st.weekly.stamp) } else { st.weekly.stamp.clone() };
        let (wr, wg, wb) = if st.weekly.unread { (110, 231, 183) } else { (56, 189, 248) };
        draw_text_f(st, dc, &wk_lbl, rx + 14, 217, rw - 294, 20, wr, wg, wb, 0, 1);
        let wk_hl = st.weekly.headline.clone();
        draw_text_f(st, dc, &wk_hl, rx + 14, 239, rw - 294, 26, 226, 232, 240, 0, 0);
        let gd_line = format!("Guide: {}", st.guide.headline);
        draw_text_f(st, dc, &gd_line, rx + 14, 266, rw - 294, 20, 167, 243, 208, 0, 0);
        draw_btn(st, dc, rx + rw - 268, 229, 126, 46, "Weekly Update", 5, 150, 105, 52, 211, 153, ACT_TOGGLE_WEEKLY);
        let gd_btn_lbl = if st.guide.unread { "Guide [NEW]" } else { "Codebase Guide" };
        draw_btn(st, dc, rx + rw - 136, 229, 124, 46, gd_btn_lbl, 14, 116, 144, 56, 189, 248, ACT_OPEN_GUIDE);

        // 3. Integrated Offline Auto-Updater Control Card
        fill_rect_b(dc, rx, 306, rw, 58, 15, 23, 42, 37, 99, 235);
        let (ulbl, ur, ug, ub, udetail) = updater_banner_text(st);
        draw_badge(st, dc, rx + 12, 322, 86, ulbl, ur, ug, ub);
        let right_reserve = if st.deleted_count > 0 { 430 } else { 322 };
        draw_text_f(st, dc, "Offline Auto-Updater (Runners, Games & Weekly Digest)", rx + 108, 314, rw - right_reserve, 18, 248, 250, 252, 0, 1);
        draw_text_f(st, dc, &udetail, rx + 108, 336, rw - right_reserve, 18, 148, 163, 184, 0, 0);
        if st.deleted_count > 0 {
            let rlbl = format!("Restore ({})", st.deleted_count);
            draw_btn(st, dc, rx + rw - 314, 317, 102, 36, &rlbl, 120, 53, 15, 245, 158, 11, ACT_RESTORE_DELETED);
        }
        draw_btn(st, dc, rx + rw - 204, 317, 94, 36, "Sync Now", 30, 64, 175, 59, 130, 246, ACT_SYNC_NOW);
        let paused = st.bridge.paused.load(Ordering::Relaxed);
        let (plbl, pr, pg, pb) = if paused { ("Resume", 5, 150, 105) } else { ("Pause", 51, 65, 85) };
        draw_btn(st, dc, rx + rw - 102, 317, 90, 36, plbl, pr, pg, pb, 100, 116, 139, ACT_PAUSE_RESUME);

        // 4. Word-Wrapped Status Box
        let status_y = 374;
        let status_h = (prof_y - status_y - 10).max(58);
        fill_rect_b(dc, rx, status_y, rw, status_h, 9, 13, 22, 51, 65, 85);
        let st_txt = st.status.clone();
        draw_text_f(st, dc, &st_txt, rx + 14, status_y + 10, rw - 28, status_h - 20, 226, 232, 240, 3, 0);

        // 5. Hardware Profile & Primary Action Bar
        draw_text_f(st, dc, "Profile:", rx, prof_y + 8, 66, 20, 203, 213, 225, 0, 1);
        let pgap = 8;
        let px0 = rx + 72;
        let pw = (rw - 72 - 2 * pgap) / 3;
        let plast_w = (rx + rw) - (px0 + 2 * (pw + pgap));
        let (r0, g0, b0) = if st.profile == "budget" { (14, 116, 144) } else { (30, 41, 59) };
        draw_btn(st, dc, px0, prof_y, pw, 36, "Budget (Eco)", r0, g0, b0, 56, 189, 248, ACT_PROF_BUDGET);
        let (r1, g1, b1) = if st.profile == "balanced" { (37, 99, 235) } else { (30, 41, 59) };
        draw_btn(st, dc, px0 + pw + pgap, prof_y, pw, 36, "Balanced (40/60)", r1, g1, b1, 96, 165, 250, ACT_PROF_BALANCED);
        let (r2, g2, b2) = if st.profile == "high" { (124, 58, 237) } else { (30, 41, 59) };
        draw_btn(st, dc, px0 + 2 * (pw + pgap), prof_y, plast_w, 36, "High Detail", r2, g2, b2, 167, 139, 250, ACT_PROF_HIGH);

        let agap = 8;
        let launch_w = ((rw * 28) / 100).max(136);
        let small_w = (rw - launch_w - 4 * agap) / 4;
        let launch_x = rx + 4 * (small_w + agap);
        let launch_aw = (rx + rw) - launch_x;
        draw_btn(st, dc, rx, btn_y, small_w, 40, "Refresh", 51, 65, 85, 100, 116, 139, ACT_REFRESH);
        draw_btn(st, dc, rx + (small_w + agap), btn_y, small_w, 40, "Install .SAI", 30, 64, 175, 59, 130, 246, ACT_INSTALL);
        draw_btn(st, dc, rx + 2 * (small_w + agap), btn_y, small_w, 40, "AI Status", 180, 83, 9, 245, 158, 11, ACT_AI_STATUS);
        draw_btn(st, dc, rx + 3 * (small_w + agap), btn_y, small_w, 40, "Delete App", 153, 27, 27, 248, 113, 113, ACT_UNINSTALL);
        if valid {
            draw_btn(st, dc, launch_x, btn_y, launch_aw, 40, "Launch App", 5, 150, 105, 52, 211, 153, ACT_LAUNCH);
        } else {
            draw_btn(st, dc, launch_x, btn_y, launch_aw, 40, "Select App", 71, 85, 105, 100, 116, 139, ACT_LAUNCH);
        }
    }

    fn paint_full(st: &mut LibWinState, dc: HDC) {
        st.hits.clear();
        let (w, h) = (st.width.max(860), st.height.max(580));
        let left_w = if w < 1000 { 324 } else { 368 };
        let rx = left_w + 36;
        let rw = w - rx - 20;
        let btn_y = h - 68;

        fill_rect_b(dc, 0, 0, w, h, 11, 15, 25, 11, 15, 25);
        fill_rect_b(dc, 0, 0, w, 60, 17, 24, 39, 30, 41, 59);
        draw_text_f(st, dc, "SAE Library & Auto-Updater  —  Apps, Updates & Weekly Guides", 20, 9, w - 550, 24, 248, 250, 252, 0, 1);
        draw_text_f(st, dc, &format!("Library: {}", st.cfg.sae_lib_dir.display()), 20, 35, w - 550, 18, 148, 163, 184, 0, 0);

        if st.view_mode == 1 {
            draw_btn(st, dc, w - 518, 13, 166, 34, "< Back to Library", 37, 99, 235, 96, 165, 250, ACT_TOGGLE_WEEKLY);
        } else if st.weekly.unread {
            draw_btn(st, dc, w - 518, 13, 166, 34, "Weekly Update [NEW]", 5, 150, 105, 52, 211, 153, ACT_TOGGLE_WEEKLY);
        } else {
            draw_btn(st, dc, w - 518, 13, 166, 34, "Weekly Update", 14, 116, 144, 56, 189, 248, ACT_TOGGLE_WEEKLY);
        }
        let top_gd_lbl = if st.guide.unread { "Codebase Guide [NEW]" } else { "Codebase Guide" };
        let (gr, gg, gb) = if st.view_mode == 1 && st.doc_tab == 1 {
            (37, 99, 235)
        } else if st.guide.unread {
            (5, 150, 105)
        } else {
            (30, 41, 59)
        };
        draw_btn(st, dc, w - 344, 13, 156, 34, top_gd_lbl, gr, gg, gb, 56, 189, 248, ACT_OPEN_GUIDE);
        draw_badge(st, dc, w - 178, 17, 158, "OFFLINE SANDBOX", 30, 41, 59);

        let vis = filtered_app_indices(&st.apps, st.category);
        let counts = category_counts(&st.apps);
        let per_page = calc_per_page(h);
        let pages = calc_total_pages(vis.len(), per_page);
        st.page = st.page.min(pages - 1);
        let start = st.page * per_page;
        let shown = vis.len().saturating_sub(start).min(per_page);

        fill_rect_b(dc, 20, 72, left_w, h - 90, 15, 23, 42, 30, 41, 59);
        let hdr_lbl = match st.category {
            APP_CAT_GAMES => format!("GAMES ({})  •  Page {}/{}", vis.len(), st.page + 1, pages),
            APP_CAT_DEMOS => format!("DEMOS ({})  •  Page {}/{}", vis.len(), st.page + 1, pages),
            APP_CAT_APPS => format!("APPS ({})  •  Page {}/{}", vis.len(), st.page + 1, pages),
            _ => format!("GAMES & DEMOS ({})  •  Page {}/{}", vis.len(), st.page + 1, pages),
        };
        draw_text_f(st, dc, &hdr_lbl, 32, 80, left_w - 24, 20, 56, 189, 248, 0, 1);

        let cat_specs = [
            (APP_CAT_ALL, format!("All ({})", counts[0]), ACT_CAT_ALL),
            (APP_CAT_GAMES, format!("Games ({})", counts[1]), ACT_CAT_GAMES),
            (APP_CAT_DEMOS, format!("Demos ({})", counts[2]), ACT_CAT_DEMOS),
            (APP_CAT_APPS, format!("Apps ({})", counts[3]), ACT_CAT_APPS),
        ];
        let cgap = 4;
        let cw = (left_w - 20 - 3 * cgap) / 4;
        for (ci, (cat_id, clbl, cact)) in cat_specs.iter().enumerate() {
            let cx = 30 + (ci as i32) * (cw + cgap);
            let cur_cw = if ci == 3 { 30 + (left_w - 20) - cx } else { cw };
            let active = st.category == *cat_id;
            let (r, g, b, br, bg, bb) = if active {
                (14, 116, 144, 56, 189, 248)
            } else {
                (23, 33, 52, 51, 65, 85)
            };
            draw_btn(st, dc, cx, 104, cur_cw, 26, clbl, r, g, b, br, bg, bb, *cact);
        }

        if shown > 0 {
            for mi in 0..shown {
                let gidx = vis[start + mi];
                let cy = 138 + (mi as i32) * 58;
                let sel = st.sel_idx == Some(gidx);
                let (cr, cg, cb, br, bg, bb) = if sel { (23, 46, 78, 56, 189, 248) } else { (18, 27, 45, 51, 65, 85) };
                fill_rect_b(dc, 30, cy, left_w - 20, 52, cr, cg, cb, br, bg, bb);
                if sel {
                    fill_rect_b(dc, 30, cy, 4, 52, 56, 189, 248, 56, 189, 248);
                }
                let app = st.apps[gidx].clone();
                let (badge_lbl, bcol) = category_badge_info(classify_app_category(&app));
                if let Some(ref ico) = app.icon_bmp {
                    draw_bmp_cached(st, dc, ico, 38, cy + 5, 42, 42);
                } else {
                    fill_rect_b(dc, 38, cy + 5, 42, 42, 30, 41, 59, 71, 85, 105);
                    draw_text_f(st, dc, "SAE", 40, cy + 15, 38, 20, 56, 189, 248, 1, 1);
                }
                draw_text_f(st, dc, &app.name, 90, cy + 6, left_w - 150, 20, 248, 250, 252, 0, 1);
                draw_text_f(st, dc, &format!("v{}  •  {}", app.version, app.kind), 90, cy + 27, left_w - 150, 18, 148, 163, 184, 0, 0);
                fill_rect_b(dc, 30 + left_w - 74, cy + 15, 48, 20, bcol[0], bcol[1], bcol[2], bcol[0], bcol[1], bcol[2]);
                draw_text_f(st, dc, badge_lbl, 30 + left_w - 74, cy + 16, 48, 18, 248, 250, 252, 1, 1);
                st.hits.push(HitBox { x: 30, y: cy, w: left_w - 20, h: 52, act: ACT_APP_BASE + (mi as i32) });
            }
            if pages > 1 {
                let pg_w = (left_w - 30) / 2;
                draw_btn(st, dc, 30, btn_y, pg_w, 40, "< Prev", 30, 41, 59, 96, 165, 250, ACT_PREV_PAGE);
                draw_btn(st, dc, 40 + pg_w, btn_y, left_w - 20 - pg_w - 10, 40, "Next >", 30, 41, 59, 96, 165, 250, ACT_NEXT_PAGE);
            }
        } else {
            let empty_msg = if st.apps.is_empty() {
                format!("No installed .sae apps found in {}.\n\nClick 'Install .SAI' or 'Sync Now'.", st.cfg.sae_lib_dir.display())
            } else {
                "No items in this category.\nClick 'All' to view all installed packages.".to_string()
            };
            draw_text_f(st, dc, &empty_msg, 36, 148, left_w - 40, 90, 148, 163, 184, 3, 0);
        }

        if st.view_mode == 1 {
            paint_weekly_reader(st, dc, rx, rw, btn_y);
        } else {
            paint_library_right_pane(st, dc, rx, rw, btn_y);
        }

        draw_text_f(st, dc, "Offline Sandbox • Zero Network DLLs • Auto-Updater Integrated • Double-click launches, Delete key deletes selected app", rx, h - 22, rw, 16, 100, 116, 139, 0, 0);
    }

    fn launch_selected(st: &mut LibWinState) {
        if st.cur_sae.is_empty() || !sae::sc_sae_verify(&st.cur_sae) {
            st.status = "Select a verified installed .sae app to launch.".to_string();
            return;
        }
        let stem = strip_sae_ext(Path::new(&st.cur_sae).file_name().and_then(|s| s.to_str()).unwrap_or("")).to_string();
        if let Some(runner) = resolve_runner_exe(&st.cfg.sae_lib_dir) {
            match Command::new(&runner).arg(format!("--{}", st.profile)).arg(&st.cur_sae).spawn() {
                Ok(_) => st.status = format!("Launched {} cleanly (profile={}) via sae_runner.exe.", stem, st.profile),
                Err(e) => st.status = format!("Launch error via sae_runner.exe: {}", e),
            }
        } else {
            let rc = sae::sc_sae_exec_sandboxed(&st.cur_sae, &st.profile, "", "");
            st.status = format!("Completed offline run (profile={}, exit={}).", st.profile, rc);
        }
    }

    pub(super) fn open_sai_dialog(hwnd: HWND) -> Option<String> {
        let mut buf = vec![0u16; 512];
        let filt = to_wide("stackC Packages (*.sai;*.sae)\0*.sai;*.sae\0stackC Installers (*.sai)\0*.sai\0stackC Executables (*.sae)\0*.sae\0All Files (*.*)\0*.*\0\0");
        let init = to_wide(".");
        let mut ofn = OPENFILENAMEW {
            l_struct_size: std::mem::size_of::<OPENFILENAMEW>() as u32,
            hwnd_owner: hwnd, h_instance: null_mut(), lpstr_filter: filt.as_ptr(),
            lpstr_custom_filter: null_mut(), n_max_cust_filter: 0, n_filter_index: 1,
            lpstr_file: buf.as_mut_ptr(), n_max_file: buf.len() as u32,
            lpstr_file_title: null_mut(), n_max_file_title: 0, lpstr_initial_dir: init.as_ptr(),
            lpstr_title: null(), flags: 0x1808, n_file_offset: 0, n_file_extension: 0,
            lpstr_def_ext: null(), l_cust_data: 0, lpfn_hook: null(), lp_template_name: null(),
            pv_reserved: null_mut(), dw_reserved: 0, flags_ex: 0,
        };
        if unsafe { GetOpenFileNameW(&mut ofn) } != 0 {
            let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            Some(String::from_utf16_lossy(&buf[..end]))
        } else {
            None
        }
    }

    pub(super) fn confirm_action_dialog(hwnd: HWND, caption: &str, body: &str) -> bool {
        let wcap = to_wide(caption);
        let wbody = to_wide(body);
        // MB_YESNO (0x4) | MB_ICONWARNING (0x30) | MB_DEFBUTTON2 (0x100) -> IDYES == 6
        unsafe { wt::MessageBoxW(hwnd, wbody.as_ptr(), wcap.as_ptr(), 0x0000_0004 | 0x0000_0030 | 0x0000_0100) == 6 }
    }

    fn delete_selected_app(st: &mut LibWinState) {
        if st.cur_sae.is_empty() {
            st.status = "Select an installed app to delete.".to_string();
            return;
        }
        let fname = Path::new(&st.cur_sae)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&st.cur_sae);
        let stem = strip_sae_ext(fname).to_string();
        let display_name = {
            let nm = json_str_field(&st.insp_json, "name");
            if nm.is_empty() { stem.clone() } else { nm }
        };
        let prompt = format!(
            "Delete '{}' ({}) from the SAE Library?\r\n\r\nThis removes the .sae package and its media folder.\r\nAuto-Updater will remember this deletion until you re-install or click Restore.",
            display_name, fname
        );
        if !confirm_action_dialog(st.hwnd, "Confirm Delete SAE App", &prompt) {
            st.status = format!("Cancelled deleting {}.", stem);
            return;
        }
        let target = PathBuf::from(&st.cur_sae);
        match delete_sae_program(&st.cfg.sae_lib_dir, &target) {
            Ok(removed_stem) => {
                refresh_library_data(st, None, false);
                st.status = format!("Deleted {} cleanly (excluded from auto-reinstall; use Restore or Install .SAI to bring back).", removed_stem);
            }
            Err(e) => {
                st.status = format!("Failed to delete {} (close app if running): {}", stem, e);
            }
        }
    }

    fn restore_deleted_apps(st: &mut LibWinState) {
        let count = st.deleted_count;
        if count == 0 {
            st.status = "No deleted SAE apps waiting to restore.".to_string();
            return;
        }
        let prompt = format!(
            "Restore {} previously deleted SAE app(s) on the next sync?\r\n\r\nThis clears the deletion exclusion list and syncs missing .sai packages from the workspace.",
            count
        );
        if !confirm_action_dialog(st.hwnd, "Restore Deleted SAE Apps", &prompt) {
            return;
        }
        match clear_deleted_apps(&st.cfg.sae_lib_dir) {
            Ok(cleared) => {
                st.deleted_count = 0;
                st.status = format!("Cleared {} excluded app(s); syncing library...", cleared);
                handle_action(st, ACT_SYNC_NOW, false);
            }
            Err(e) => {
                st.status = format!("Failed to clear deleted app list: {}", e);
            }
        }
    }

    fn copy_to_clipboard(hwnd: HWND, s: &str) {
        unsafe {
            let _ = crate::daemon_common::copy_utf16_clipboard(hwnd, s);
        }
    }

    fn handle_action(st: &mut LibWinState, act: i32, double_click: bool) {
        if (ACT_APP_BASE..ACT_APP_BASE + 16).contains(&act) {
            let pp = calc_per_page(st.height);
            let vis = filtered_app_indices(&st.apps, st.category);
            let vpos = st.page * pp + ((act - ACT_APP_BASE) as usize);
            if let Some(&idx) = vis.get(vpos) {
                load_sae_selection(st, Some(idx));
                st.view_mode = 0;
                if double_click { launch_selected(st); }
            }
            return;
        }
        match act {
            ACT_CAT_ALL | ACT_CAT_GAMES | ACT_CAT_DEMOS | ACT_CAT_APPS => {
                st.category = (act - ACT_CAT_ALL) as u8;
                st.page = 0;
                let vis = filtered_app_indices(&st.apps, st.category);
                let keep = st.sel_idx.map(|s| vis.contains(&s)).unwrap_or(false);
                if !keep {
                    if let Some(&first) = vis.first() {
                        load_sae_selection(st, Some(first));
                    }
                }
            }
            ACT_PREV_PAGE => st.page = st.page.saturating_sub(1),
            ACT_NEXT_PAGE => {
                let vis_len = filtered_app_indices(&st.apps, st.category).len();
                let pages = calc_total_pages(vis_len, calc_per_page(st.height));
                if st.page + 1 < pages { st.page += 1; }
            }
            ACT_TOGGLE_WEEKLY => {
                if st.view_mode == 1 {
                    st.view_mode = 0;
                } else {
                    st.doc_tab = 0;
                    st.weekly = load_weekly_state(&st.cfg.sae_lib_dir, &st.cfg.workspace, st.weekly.wrap_cols);
                    mark_active_doc_seen(st);
                    st.weekly.scroll = 0;
                    st.view_mode = 1;
                }
            }
            ACT_OPEN_GUIDE => {
                st.doc_tab = 1;
                st.guide = load_guide_state(&st.cfg.sae_lib_dir, &st.cfg.workspace, st.weekly.wrap_cols);
                mark_active_doc_seen(st);
                st.guide.scroll = 0;
                st.view_mode = 1;
            }
            ACT_DOC_TAB_WEEKLY | ACT_DOC_TAB_GUIDE | ACT_DOC_TAB_SOTA => {
                st.doc_tab = match act {
                    ACT_DOC_TAB_GUIDE => 1,
                    ACT_DOC_TAB_SOTA => 2,
                    _ => 0,
                };
                st.view_mode = 1;
                mark_active_doc_seen(st);
            }
            ACT_WK_TOP => active_doc_mut(st).scroll = 0,
            ACT_WK_UP => {
                let d = active_doc_mut(st);
                d.scroll = d.scroll.saturating_sub(4);
            }
            ACT_WK_DOWN => {
                let d = active_doc_mut(st);
                d.scroll = d.scroll.saturating_add(4);
            }
            ACT_WK_RELOAD => {
                st.weekly = load_weekly_state(&st.cfg.sae_lib_dir, &st.cfg.workspace, st.weekly.wrap_cols);
                st.guide = load_guide_state(&st.cfg.sae_lib_dir, &st.cfg.workspace, st.weekly.wrap_cols);
                st.sota = load_sota_state(&st.cfg.sae_lib_dir, &st.cfg.workspace, st.weekly.wrap_cols);
                mark_active_doc_seen(st);
                active_doc_mut(st).scroll = 0;
            }
            ACT_WK_COPY => {
                let raw = active_doc(st).raw.clone();
                if !raw.is_empty() {
                    copy_to_clipboard(st.hwnd, &raw);
                    st.status = "Copied the plain-text report to clipboard.".to_string();
                }
            }
            ACT_WK_BACK => st.view_mode = 0,
            ACT_REFRESH => {
                let cur = st.cur_sae.clone();
                refresh_library_data(st, if cur.is_empty() { None } else { Some(&cur) }, true);
                st.status = format!("Refreshed library ({} apps) and weekly advances check.", st.apps.len());
            }
            ACT_INSTALL => {
                if let Some(pkg) = open_sai_dialog(st.hwnd) {
                    let lib_s = st.cfg.sae_lib_dir.to_string_lossy().into_owned();
                    let res = if pkg.to_ascii_lowercase().ends_with(".sai") { sae::sc_sae_install_sai(&pkg, &lib_s) } else { sae::sc_sae_install_pkg(&pkg, &lib_s) };
                    if json_tok_field(&res, "ok") == "true" {
                        let picked = json_str_field(&res, "sae");
                        if !picked.is_empty() {
                            let p_stem = strip_sae_ext(Path::new(&picked).file_name().and_then(|s| s.to_str()).unwrap_or(""));
                            let _ = unmark_app_deleted(&st.cfg.sae_lib_dir, p_stem);
                        }
                        refresh_library_data(st, if picked.is_empty() { None } else { Some(&picked) }, false);
                        let nm = Path::new(&st.cur_sae).file_name().and_then(|s| s.to_str()).unwrap_or(&st.cur_sae);
                        st.status = format!("Installed {} into library and verified cleanly.", nm);
                        st.view_mode = 0;
                    } else {
                        let err = json_str_field(&res, "error");
                        st.status = format!("INSTALL BLOCKED: {}", if err.is_empty() { res } else { err });
                    }
                }
            }
            ACT_AI_STATUS => {
                if !st.cur_sae.is_empty() && sae::sc_sae_verify(&st.cur_sae) {
                    let out = if let Some(runner) = resolve_runner_exe(&st.cfg.sae_lib_dir) {
                        let mut cmd = Command::new(runner);
                        #[cfg(windows)]
                        {
                            use std::os::windows::process::CommandExt;
                            cmd.creation_flags(0x0800_0000);
                        }
                        cmd.args([&format!("--{}", st.profile), "--ai-cmd", "status", &st.cur_sae]).output().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_else(|e| e.to_string())
                    } else {
                        sae::sc_sae_exec_capture_sandboxed(&st.cur_sae, &st.profile, "status", "")
                    };
                    st.status = format!("AI Status ({}): {}", st.profile, out);
                } else {
                    st.status = "Select a verified installed .sae app first.".to_string();
                }
            }
            ACT_UNINSTALL => delete_selected_app(st),
            ACT_RESTORE_DELETED => restore_deleted_apps(st),
            ACT_LAUNCH => launch_selected(st),
            ACT_PROF_BUDGET => { st.profile = "budget".into(); st.status = "Hardware profile: BUDGET (Eco 40fps+).".into(); }
            ACT_PROF_BALANCED => { st.profile = "balanced".into(); st.status = "Hardware profile: BALANCED (40fps 600p / 60fps 720p).".into(); }
            ACT_PROF_HIGH => { st.profile = "high".into(); st.status = "Hardware profile: HIGH DETAIL (Max Quality).".into(); }
            ACT_SYNC_NOW => {
                if !st.sync_in_flight {
                    st.sync_in_flight = true;
                    st.bridge.state_code.store(1, Ordering::Relaxed);
                    if st.hosted_in_tray {
                        st.bridge.sync_now.store(true, Ordering::Relaxed);
                        st.status = "Syncing runners, games/demos, and weekly digest in background...".into();
                    } else {
                        let cfg_c = st.cfg.clone();
                        let hwnd_u = st.hwnd as usize;
                        let br = st.bridge.clone();
                        st.status = "Running offline sync across workspace and SAE library...".into();
                        std::thread::spawn(move || {
                            let sum = sync_all(&cfg_c, true, false, false);
                            let nxt = if !sum.errors.is_empty() { 4 } else if sum.runners_updated > 0 || sum.apps_updated > 0 { 2 } else { 0 };
                            br.state_code.store(nxt, Ordering::Relaxed);
                            unsafe { wt::PostMessageW(hwnd_u as HWND, WM_SYNC_DONE, 0, 0); }
                        });
                    }
                }
            }
            ACT_PAUSE_RESUME => {
                let next = !st.bridge.paused.load(Ordering::Relaxed);
                st.bridge.paused.store(next, Ordering::Relaxed);
                if next {
                    st.bridge.state_code.store(3, Ordering::Relaxed);
                    st.status = "Auto-Updater paused (click Resume anytime).".into();
                } else {
                    st.bridge.state_code.store(1, Ordering::Relaxed);
                    st.bridge.sync_now.store(true, Ordering::Relaxed);
                    st.status = "Auto-Updater resumed and queued sync.".into();
                }
            }
            _ => {}
        }
    }

    unsafe extern "system" fn lib_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        let ptr = GetWindowLongPtrW(hwnd, -21) as *mut LibWinState;
        match msg {
            0x0014 => 1,
            0x0024 => {
                if lparam != 0 {
                    let mmi = lparam as *mut MINMAXINFO;
                    (*mmi).pt_min_track_size = wt::Point { x: 860, y: 580 };
                }
                0
            }
            0x0005 => {
                if !ptr.is_null() && wparam != 1 {
                    let st = &mut *ptr;
                    st.width = ((lparam & 0xFFFF) as i16 as i32).max(860);
                    st.height = (((lparam >> 16) & 0xFFFF) as i16 as i32).max(580);
                    let rw_est = if st.width < 1000 { st.width - 380 } else { st.width - 424 };
                    let cols = ((rw_est - 44) / 8).clamp(46, 110) as usize;
                    if cols != st.weekly.wrap_cols {
                        st.weekly.wrap_cols = cols;
                        st.weekly.wrapped = wrap_text_lines(&st.weekly.raw, cols);
                        st.guide.wrap_cols = cols;
                        st.guide.wrapped = wrap_text_lines(&st.guide.raw, cols);
                        st.sota.wrap_cols = cols;
                        st.sota.wrapped = wrap_text_lines(&st.sota.raw, cols);
                    }
                    InvalidateRect(hwnd, null(), 0);
                }
                0
            }
            0x000F => {
                let mut ps: PAINTSTRUCT = std::mem::zeroed();
                let real_dc = BeginPaint(hwnd, &mut ps);
                if !ptr.is_null() && !real_dc.is_null() {
                    let st = &mut *ptr;
                    let mem_dc = CreateCompatibleDC(real_dc);
                    let mem_bmp = CreateCompatibleBitmap(real_dc, st.width.max(1), st.height.max(1));
                    let old = SelectObject(mem_dc, mem_bmp);
                    paint_full(st, mem_dc);
                    BitBlt(real_dc, 0, 0, st.width, st.height, mem_dc, 0, 0, 0x00CC_0020);
                    SelectObject(mem_dc, old);
                    DeleteObject(mem_bmp);
                    DeleteDC(mem_dc);
                }
                EndPaint(hwnd, &ps);
                0
            }
            0x0201 | 0x0203 => {
                if !ptr.is_null() {
                    let st = &mut *ptr;
                    let cx = (lparam & 0xFFFF) as i16 as i32;
                    let cy = ((lparam >> 16) & 0xFFFF) as i16 as i32;
                    if msg == 0x0201 && st.view_mode == 1 && st.doc_sb.track_hit(cx, cy) {
                        st.sb_drag_active = true;
                        st.sb_drag_grab_y = if st.doc_sb.thumb_hit(cx, cy) {
                            cy - st.doc_sb.thumb_y
                        } else {
                            st.doc_sb.thumb_h / 2
                        };
                        let next = st.doc_sb.scroll_for_mouse_y(cy, st.sb_drag_grab_y);
                        active_doc_mut(st).scroll = next;
                        SetCapture(hwnd);
                        InvalidateRect(hwnd, null(), 0);
                        return 0;
                    }
                    if let Some(hb) = st.hits.iter().rev().find(|b| cx >= b.x && cx < b.x + b.w && cy >= b.y && cy < b.y + b.h).cloned() {
                        handle_action(st, hb.act, msg == 0x0203);
                        InvalidateRect(hwnd, null(), 0);
                    }
                }
                0
            }
            0x0200 => {
                if !ptr.is_null() {
                    let st = &mut *ptr;
                    if st.sb_drag_active && st.view_mode == 1 && st.doc_sb.active {
                        let cy = ((lparam >> 16) & 0xFFFF) as i16 as i32;
                        let next = st.doc_sb.scroll_for_mouse_y(cy, st.sb_drag_grab_y);
                        let d = active_doc_mut(st);
                        if d.scroll != next {
                            d.scroll = next;
                            InvalidateRect(hwnd, null(), 0);
                        }
                    }
                }
                0
            }
            0x0202 | 0x0215 => {
                if !ptr.is_null() {
                    let st = &mut *ptr;
                    if st.sb_drag_active {
                        st.sb_drag_active = false;
                        if msg == 0x0202 { ReleaseCapture(); }
                        InvalidateRect(hwnd, null(), 0);
                    }
                }
                0
            }
            0x020A => {
                if !ptr.is_null() {
                    let st = &mut *ptr;
                    let delta = ((wparam >> 16) & 0xFFFF) as u16 as i16;
                    let mut pt = wt::Point { x: ((lparam & 0xFFFF) as u16 as i16) as i32, y: (((lparam >> 16) & 0xFFFF) as u16 as i16) as i32 };
                    ScreenToClient(hwnd, &mut pt);
                    let split = if st.width < 1000 { 360 } else { 404 };
                    if pt.x < split {
                        let vis_len = filtered_app_indices(&st.apps, st.category).len();
                        let pages = calc_total_pages(vis_len, calc_per_page(st.height));
                        if delta > 0 { st.page = st.page.saturating_sub(1); } else if delta < 0 && st.page + 1 < pages { st.page += 1; }
                    } else if st.view_mode == 1 {
                        let max_s = st.doc_sb.max_scroll;
                        let d = active_doc_mut(st);
                        if delta > 0 {
                            d.scroll = d.scroll.saturating_sub(3);
                        } else if delta < 0 && max_s > 0 {
                            d.scroll = d.scroll.saturating_add(3).min(max_s);
                        }
                    }
                    InvalidateRect(hwnd, null(), 0);
                }
                0
            }
            0x0100 => {
                if !ptr.is_null() {
                    let st = &mut *ptr;
                    let pp = calc_per_page(st.height);
                    match wparam {
                        0x26 | 0x28 | 0x21 | 0x22 => {
                            if st.view_mode == 1 {
                                let vis = ((st.height - 300) / 19).max(4) as usize;
                                let d = active_doc_mut(st);
                                match wparam {
                                    0x26 => d.scroll = d.scroll.saturating_sub(1),
                                    0x28 => d.scroll = d.scroll.saturating_add(1),
                                    0x21 => d.scroll = d.scroll.saturating_sub(vis),
                                    _ => d.scroll = d.scroll.saturating_add(vis),
                                }
                            } else {
                                let vis = filtered_app_indices(&st.apps, st.category);
                                if !vis.is_empty() {
                                    let cur_vpos = st.sel_idx.and_then(|s| vis.iter().position(|&v| v == s)).unwrap_or(0);
                                    let nxt_vpos = match wparam {
                                        0x26 => cur_vpos.saturating_sub(1),
                                        0x28 => (cur_vpos + 1).min(vis.len() - 1),
                                        0x21 => cur_vpos.saturating_sub(pp),
                                        _ => (cur_vpos + pp).min(vis.len() - 1),
                                    };
                                    st.page = nxt_vpos / pp;
                                    load_sae_selection(st, Some(vis[nxt_vpos]));
                                }
                            }
                            InvalidateRect(hwnd, null(), 0);
                        }
                        0x0D if st.view_mode == 0 => { launch_selected(st); InvalidateRect(hwnd, null(), 0); }
                        0x2E if st.view_mode == 0 && !st.cur_sae.is_empty() => { delete_selected_app(st); InvalidateRect(hwnd, null(), 0); }
                        0x1B if st.view_mode == 1 => { st.view_mode = 0; InvalidateRect(hwnd, null(), 0); }
                        _ => {}
                    }
                }
                0
            }
            WM_SYNC_DONE => {
                if !ptr.is_null() {
                    let st = &mut *ptr;
                    st.sync_in_flight = false;
                    let cur = st.cur_sae.clone();
                    refresh_library_data(st, if cur.is_empty() { None } else { Some(&cur) }, true);
                    st.status = format!("Offline sync finished ({} apps ready).", st.apps.len());
                    InvalidateRect(hwnd, null(), 0);
                }
                0
            }
            0x0010 => { // WM_CLOSE
                if !ptr.is_null() && (*ptr).hosted_in_tray {
                    wt::ShowWindow(hwnd, wt::SW_HIDE);
                    return 0;
                }
                DestroyWindow(hwnd);
                0
            }
            0x0002 => { // WM_DESTROY
                if !ptr.is_null() {
                    let boxed = Box::from_raw(ptr);
                    SetWindowLongPtrW(hwnd, -21, 0);
                    if let Ok(mut slot) = hosted_slot().lock() {
                        if *slot == hwnd as usize {
                            *slot = 0;
                        }
                    }
                    cleanup_icon_caches(&boxed.ico_prefix, &boxed.main_icon_cache);
                    if !boxed.cur_hicon.is_null() { DestroyIcon(boxed.cur_hicon); }
                    for f in [boxed.font_bold, boxed.font_mono, boxed.font_small] {
                        if !f.is_null() { DeleteObject(f); }
                    }
                    if !boxed.hosted_in_tray { wt::PostQuitMessage(0); }
                }
                0
            }
            _ => wt::DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    fn create_library_window(
        cfg: SaeUpdaterConfig, bridge: UpdaterUiBridge, profile: &str, hosted_in_tray: bool, hidden: bool,
    ) -> Option<HWND> {
        unsafe {
            SetProcessDPIAware();
            let hinst = GetModuleHandleW(null());
            let cls = to_wide("StackCSaeLibraryClass");
            let wc = WNDCLASSEXW {
                cb_size: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0x000B, lpfn_wnd_proc: lib_wnd_proc, cb_cls_extra: 0, cb_wnd_extra: 0,
                h_instance: hinst, h_icon: null_mut(), h_cursor: LoadCursorW(null_mut(), 32512 as *const u16),
                hbr_background: null_mut(), lpsz_menu_name: null(), lpsz_class_name: cls.as_ptr(), h_icon_sm: null_mut(),
            };
            RegisterClassExW(&wc);
            let hwnd = CreateWindowExW(
                0, cls.as_ptr(), to_wide("SAE Library & Auto-Updater").as_ptr(),
                0x00CF_0000 | 0x0200_0000 | 0x0400_0000,
                -2147483648, -2147483648, 1140, 720, null_mut(), null_mut(), hinst, null_mut(),
            );
            if hwnd.is_null() { return None; }
            let segoe = to_wide("Segoe UI");
            let consolas = to_wide("Consolas");
            let font_bold = CreateFontW(-15, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, 5, 0, segoe.as_ptr());
            let font_mono = CreateFontW(-14, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, consolas.as_ptr());
            let font_small = CreateFontW(-13, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, segoe.as_ptr());
            let mut rc = RECT::default();
            GetClientRect(hwnd, &mut rc);
            let pid = std::process::id();
            let mut st = Box::new(LibWinState {
                hwnd, hosted_in_tray,
                ico_prefix: std::env::temp_dir().join(format!("sae_fe_ico_{}", pid)),
                main_icon_cache: std::env::temp_dir().join(format!("sae_fe_main_{}.bmp", pid)),
                cfg, bridge, apps: Vec::new(), category: APP_CAT_ALL, sel_idx: None, page: 0, cur_sae: String::new(),
                insp_json: String::new(), profile: profile.to_string(),
                status: "Ready. Click 'Install .SAI' to add apps or 'Sync Now' to check updates.".to_string(),
                view_mode: 0, doc_tab: 0, deleted_count: 0, weekly: WeeklyState::default(), guide: WeeklyState::default(), sota: WeeklyState::default(), hits: Vec::with_capacity(64),
                width: (rc.right - rc.left).max(860), height: (rc.bottom - rc.top).max(580),
                font_bold, font_mono, font_small, cur_hicon: null_mut(), bmp_cache: HashMap::new(), sync_in_flight: false,
                doc_sb: crate::win_tray_common::UiScrollbar::default(), sb_drag_active: false, sb_drag_grab_y: 0,
            });
            refresh_library_data(&mut st, None, false);
            let raw_ptr = Box::into_raw(st);
            SetWindowLongPtrW(hwnd, -21, raw_ptr as isize);
            if !hidden {
                wt::ShowWindow(hwnd, wt::SW_SHOWNORMAL);
                UpdateWindow(hwnd);
                wt::SetForegroundWindow(hwnd);
            }
            Some(hwnd)
        }
    }

    pub fn open_or_focus_hosted(cfg: SaeUpdaterConfig, bridge: UpdaterUiBridge) {
        let existing = {
            let slot = match hosted_slot().lock() { Ok(g) => g, Err(p) => p.into_inner() };
            (*slot) as HWND
        };
        if !existing.is_null() {
            unsafe {
                let ptr = GetWindowLongPtrW(existing, -21) as *mut LibWinState;
                if !ptr.is_null() {
                    (*ptr).cfg = cfg;
                    (*ptr).bridge = bridge;
                    (*ptr).sync_in_flight = false;
                    let cur = (*ptr).cur_sae.clone();
                    refresh_library_data(&mut *ptr, if cur.is_empty() { None } else { Some(&cur) }, true);
                    let cmd = if wt::IsIconic(existing) != 0 { wt::SW_RESTORE } else { wt::SW_SHOWNORMAL };
                    wt::ShowWindow(existing, cmd);
                    wt::SetForegroundWindow(existing);
                    InvalidateRect(existing, null(), 0);
                    return;
                }
            }
        }
        if let Some(hwnd) = create_library_window(cfg, bridge, "balanced", true, false) {
            let mut slot = match hosted_slot().lock() { Ok(g) => g, Err(p) => p.into_inner() };
            *slot = hwnd as usize;
        }
    }

    pub fn refresh_hosted_if_visible() {
        let existing = match hosted_slot().lock() { Ok(g) => (*g) as HWND, Err(_) => return };
        if existing.is_null() { return; }
        unsafe {
            if wt::IsWindowVisible(existing) == 0 { return; }
            let ptr = GetWindowLongPtrW(existing, -21) as *mut LibWinState;
            if !ptr.is_null() {
                (*ptr).sync_in_flight = false;
                let cur = (*ptr).cur_sae.clone();
                refresh_library_data(&mut *ptr, if cur.is_empty() { None } else { Some(&cur) }, true);
                InvalidateRect(existing, null(), 0);
            }
        }
    }

    pub fn destroy_hosted() {
        let mut slot = match hosted_slot().lock() { Ok(g) => g, Err(p) => p.into_inner() };
        let existing = (*slot) as HWND;
        *slot = 0;
        if !existing.is_null() { unsafe { DestroyWindow(existing); } }
    }

    pub fn run_standalone(cfg: SaeUpdaterConfig, initial_profile: &str) -> i32 {
        if create_library_window(cfg, UpdaterUiBridge::standalone(), initial_profile, false, false).is_none() {
            return 1;
        }
        crate::win_tray_common::run_win32_message_loop()
    }

    pub fn run_smoke(lib_dir: &Path, workspace: &Path) -> Result<(), String> {
        if !verify_library_ui_assets() {
            return Err("verify_library_ui_assets failed".into());
        }
        let mut cfg = crate::sae_updater::default_config_for_dir(lib_dir, workspace);
        cfg.sae_lib_dir = lib_dir.to_path_buf();
        let hwnd = create_library_window(cfg, UpdaterUiBridge::standalone(), "balanced", false, true)
            .ok_or_else(|| "create_library_window returned null".to_string())?;
        unsafe {
            let ptr = GetWindowLongPtrW(hwnd, -21) as *mut LibWinState;
            if ptr.is_null() {
                DestroyWindow(hwnd);
                return Err("missing LibWinState".into());
            }
            let st = &mut *ptr;
            let real_dc = GetDC(hwnd as isize) as HDC;
            if !real_dc.is_null() {
                let mem_dc = CreateCompatibleDC(real_dc);
                let mem_bmp = CreateCompatibleBitmap(real_dc, st.width.max(860), st.height.max(580));
                let old = SelectObject(mem_dc, mem_bmp);
                st.view_mode = 0;
                paint_full(st, mem_dc);
                st.view_mode = 1;
                st.doc_tab = 0;
                paint_full(st, mem_dc);
                st.doc_tab = 1;
                paint_full(st, mem_dc);
                SelectObject(mem_dc, old);
                DeleteObject(mem_bmp);
                DeleteDC(mem_dc);
                ReleaseDC(hwnd as isize, real_dc as isize);
            }
            DestroyWindow(hwnd);
        }
        Ok(())
    }
}

#[cfg(windows)]
pub fn open_or_focus_hosted_window(cfg: SaeUpdaterConfig, bridge: UpdaterUiBridge) {
    win_ui::open_or_focus_hosted(cfg, bridge);
}

#[cfg(windows)]
pub fn refresh_hosted_window_if_visible() {
    win_ui::refresh_hosted_if_visible();
}

#[cfg(windows)]
pub fn destroy_hosted_window() {
    win_ui::destroy_hosted();
}

#[cfg(windows)]
pub fn run_standalone_library(cfg: SaeUpdaterConfig, initial_profile: &str) -> i32 {
    win_ui::run_standalone(cfg, initial_profile)
}

#[cfg(windows)]
pub fn run_library_smoke_test(lib_dir: &Path, workspace: &Path) -> Result<(), String> {
    win_ui::run_smoke(lib_dir, workspace)
}

#[cfg(windows)]
pub fn pick_sae_or_sai_file_dialog(hwnd: crate::win_tray_common::ffi::HWND) -> Option<String> {
    win_ui::open_sai_dialog(hwnd)
}

#[cfg(windows)]
pub fn confirm_sae_dialog(
    hwnd: crate::win_tray_common::ffi::HWND,
    caption: &str,
    body: &str,
) -> bool {
    win_ui::confirm_action_dialog(hwnd, caption, body)
}

#[cfg(not(windows))]
pub(crate) fn pick_sae_or_sai_file_dialog(_hwnd: *mut std::ffi::c_void) -> Option<String> {
    None
}

#[cfg(not(windows))]
pub fn confirm_sae_dialog(
    _hwnd: *mut std::ffi::c_void,
    _caption: &str,
    _body: &str,
) -> bool {
    false
}

#[cfg(not(windows))]
pub fn open_or_focus_hosted_window(_cfg: SaeUpdaterConfig, _bridge: UpdaterUiBridge) {}
#[cfg(not(windows))]
pub fn refresh_hosted_window_if_visible() {}
#[cfg(not(windows))]
pub fn destroy_hosted_window() {}
#[cfg(not(windows))]
pub fn run_standalone_library(_cfg: SaeUpdaterConfig, _initial_profile: &str) -> i32 { 1 }
#[cfg(not(windows))]
pub fn run_library_smoke_test(_lib_dir: &Path, _workspace: &Path) -> Result<(), String> {
    if verify_library_ui_assets() { Ok(()) } else { Err("verify failed".into()) }
}
