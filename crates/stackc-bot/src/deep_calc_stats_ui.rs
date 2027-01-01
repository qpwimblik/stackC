//! Upgraded Native Win32 Live Command Center & Telemetry Dashboard for `sc_top_runs_deep_calc`.
//!
//! Pure Rust (`std`) + Win32 FFI (`user32`, `gdi32`, `kernel32`). Double-buffered custom-painted
//! dark slate UI with AC+Idle Turbo status, hardware gauges, power-loss checkpoint indicator,
//! AlphaEvolve track bars, and interactive plain-text viewers for Daily SOTA Research,
//! Weekly Codebase Guide, and Weekly Advances Digest. Zero circular deps (`deep_calc_tray`
//! imports this module via `DeepCalcUiBridge`).

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use stackc_ai::deep_calc::{load_config, DeepCalcConfig};
use stackc_ai::deep_docs_facade::deep_checkpoint::CHECKPOINT_TOTAL_PHASES;
use stackc_ai::deep_docs_facade::deep_net::{format_data_rate, format_data_subline, snapshot_unified_net};
use crate::sc_bot_chat::verify_bot_chat_assets;
use crate::sc_bot_chat_ui::{handle_chat_tab_action, paint_chat_tab, ChatTabState};
use crate::sc_bot_chores_tab::{handle_chores_tab_action, paint_chores_tab, verify_chores_tab_assets, ChoresTabState};
use crate::sc_bot_sae_tab::{handle_sae_tab_action, paint_sae_tab, SaeTabState, ACT_SAE_DELETE};
pub use crate::sc_bot_stats_telemetry::{
    deep_correspondence::{correspondence_path, verify_correspondence_assets},
    format_concise_stats_text, refresh_correspondence_now, summarize_engine_line,
    ConciseStatsSnapshot, LiveTelemetry,
};
use stackc_ai::deep_calc::deep_lm_facade::{format_tps_rate, format_tps_subline};
use stackc::win_tray_common::{copy_text_to_clipboard, ScBotCanvas, UiScrollbar};
pub use stackc::win_tray_common::{
    format_idle_duration, generate_snazzy_badge_rgba, parse_kv_val, wrap_dashboard_doc,
};

/// Lock-free bridge connecting the `deep_calc_tray` background worker with the SC Bot window.
#[derive(Clone)]
pub struct DeepCalcUiBridge {
    pub user_paused: Arc<AtomicBool>,
    pub shutdown_requested: Arc<AtomicBool>,
    pub trigger_now: Arc<AtomicBool>,
    pub trigger_research: Arc<AtomicBool>,
    pub trigger_guide: Arc<AtomicBool>,
    pub trigger_evolve: Arc<AtomicBool>,
    pub trigger_lm4_evolve: Arc<AtomicBool>,
    pub trigger_lm4_curate: Arc<AtomicBool>,
    pub state_code: Arc<AtomicU64>,
    pub tooltip_text: Arc<Mutex<String>>,
    pub sae_paused: Arc<AtomicBool>,
    pub sae_sync_now: Arc<AtomicBool>,
    pub sae_status_line: Arc<Mutex<String>>,
}

impl DeepCalcUiBridge {
    pub fn standalone_bridge() -> Self {
        Self {
            user_paused: Arc::new(AtomicBool::new(false)),
            shutdown_requested: Arc::new(AtomicBool::new(false)),
            trigger_now: Arc::new(AtomicBool::new(false)),
            trigger_research: Arc::new(AtomicBool::new(false)),
            trigger_guide: Arc::new(AtomicBool::new(false)),
            trigger_evolve: Arc::new(AtomicBool::new(false)),
            trigger_lm4_evolve: Arc::new(AtomicBool::new(false)),
            trigger_lm4_curate: Arc::new(AtomicBool::new(false)),
            state_code: Arc::new(AtomicU64::new(1)),
            tooltip_text: Arc::new(Mutex::new("SC Bot Standalone Mode".to_string())),
            sae_paused: Arc::new(AtomicBool::new(false)),
            sae_sync_now: Arc::new(AtomicBool::new(false)),
            sae_status_line: Arc::new(Mutex::new(String::new())),
        }
    }
}

pub fn verify_stats_ui_assets() -> bool {
    let badge_ok = (0..=5u8).all(|m| {
        let rgba = generate_snazzy_badge_rgba(m);
        rgba.iter().any(|&v| v != 0)
    });
    let wrapped = wrap_dashboard_doc("AlphaEvolve daily research comparison note across tracks.", 28);
    badge_ok
        && format_idle_duration(125) == "2m 05s"
        && parse_kv_val("fps=92.4|rays=1.2M|simd=avx2", "rays") == Some("1.2M")
        && wrapped.lines().count() >= 2
        && verify_bot_chat_assets()
        && verify_chores_tab_assets()
        && verify_correspondence_assets()
}

#[cfg(windows)]
mod win_stats {
    use super::*;
    use stackc::win_tray_common::ffi as wt;
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::OnceLock;

    type HWND = wt::HWND;
    type HICON = wt::HICON;
    type HINSTANCE = wt::HINSTANCE;
    type HBRUSH = wt::HBRUSH;
    type LRESULT = wt::LRESULT;
    type WPARAM = wt::WPARAM;
    type LPARAM = wt::LPARAM;
    type HDC = *mut c_void;
    type HFONT = *mut c_void;
    type HBITMAP = *mut c_void;
    type HGDIOBJ = *mut c_void;
    type HPEN = *mut c_void;

    const WM_TIMER: u32 = 0x0113;
    const WM_SYNC_TICK: usize = 7;
    const STATS_TICK_MS: u32 = 400; // 0.4s live AI Data/s tick
    const TPS_REFRESH_TICKS: u64 = 10; // 10 * 400ms = 4s for 3-model tok/s & telemetry
    const TPS_REFRESH_MS: u64 = 4_000;

    const ACT_TAB_BASE: i32 = 10; // 0=Stats, 1=SAE, 2=Chat, 3=SOTA, 4=Guide, 5=Weekly, 6=Chores, 7=Notes
    const ACT_RUN_NOW: i32 = 20;
    const ACT_TOGGLE_PAUSE: i32 = 21;
    const ACT_RUN_EVOLVE: i32 = 22;
    const ACT_RUN_SOTA: i32 = 23;
    const ACT_REFRESH_GUIDE: i32 = 24;
    const ACT_OPEN_SAE_LIB: i32 = 25;
    const ACT_PRUNE_LOGS: i32 = 26;
    const ACT_HIDE_TRAY: i32 = 27;
    const ACT_RUN_LM4_EVOLVE: i32 = 28;
    const ACT_RUN_LM4_CURATE: i32 = 29;
    const ACT_DOC_TOP: i32 = 30;
    const ACT_DOC_UP: i32 = 31;
    const ACT_DOC_DOWN: i32 = 32;
    const ACT_DOC_RELOAD: i32 = 33;
    const ACT_DOC_COPY: i32 = 34;
    const ACT_COPY_STATS: i32 = 35;
    const ACT_TURN_OFF: i32 = 36;
    const ACT_DOC_REFRESH_CORR: i32 = 37;
    const ACT_DOC_OPEN_CORR: i32 = 38;

    fn doc_slot_for_tab(tab: u8) -> Option<usize> {
        match tab {
            3 => Some(0),
            4 => Some(1),
            5 => Some(2),
            7 => Some(3),
            _ => None,
        }
    }

    #[repr(C)]
    #[derive(Default)]
    struct RECT {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct PAINTSTRUCT {
        hdc: HDC,
        f_erase: i32,
        rc_paint: RECT,
        f_restore: i32,
        f_inc_update: i32,
        rgb_reserved: [u8; 32],
    }

    #[repr(C)]
    struct MINMAXINFO {
        pt_reserved: wt::Point,
        pt_max_size: wt::Point,
        pt_max_position: wt::Point,
        pt_min_track_size: wt::Point,
        pt_max_track_size: wt::Point,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct RGBQUAD {
        b: u8,
        g: u8,
        r: u8,
        res: u8,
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
        h_icon: HICON,
        h_cursor: HICON,
        hbr_background: HBRUSH,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: HICON,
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
        fn SendMessageW(hwnd: HWND, msg: u32, wp: usize, lp: isize) -> isize;
        fn LoadCursorW(hi: HINSTANCE, name: *const u16) -> HICON;
        fn SetWindowLongPtrW(hwnd: HWND, idx: i32, val: isize) -> isize;
        fn GetWindowLongPtrW(hwnd: HWND, idx: i32) -> isize;
        fn SetProcessDPIAware() -> i32;
        fn FillRect(hdc: HDC, r: *const RECT, hbr: HBRUSH) -> i32;
        fn FrameRect(hdc: HDC, r: *const RECT, hbr: HBRUSH) -> i32;
        fn DrawTextW(hdc: HDC, txt: *const u16, cch: i32, r: *mut RECT, fmt: u32) -> i32;
        fn GetSystemMetrics(n_index: i32) -> i32;
        fn SetCursor(h_cur: HICON) -> HICON;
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
        fn CreatePen(style: i32, width: i32, col: u32) -> HPEN;
        fn RoundRect(hdc: HDC, l: i32, t: i32, r: i32, b: i32, rw: i32, rh: i32) -> i32;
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

    #[link(name = "dwmapi")]
    extern "system" {
        fn DwmSetWindowAttribute(hwnd: HWND, attr: u32, pv: *const c_void, cb: u32) -> i32;
    }

    #[derive(Clone, Debug)]
    struct HitRect {
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        act: i32,
    }

    struct StatsWinState {
        hwnd: HWND,
        hosted_in_tray: bool,
        cfg: DeepCalcConfig,
        bridge: DeepCalcUiBridge,
        tab: u8, // 0=Stats, 1=SAE, 2=Chat, 3=SOTA, 4=Guide, 5=Weekly, 6=Chores, 7=Notes (correspondence.txt)
        doc_scroll: [usize; 4],
        wrap_cols: usize,
        status: String,
        hits: Vec<HitRect>,
        hover_act: i32,
        hover_sb: bool,
        doc_sb: UiScrollbar,
        sb_drag_active: bool,
        sb_drag_grab_y: i32,
        cur_arrow: HICON,
        cur_hand: HICON,
        width: i32,
        height: i32,
        font_title: HFONT,
        font_bold: HFONT,
        font_small: HFONT,
        font_mono: HFONT,
        win_icon: HICON,
        tick_count: u64,
        snap: LiveTelemetry,
        sae_tab: SaeTabState,
        chat_tab: ChatTabState,
        chores_tab: ChoresTabState,
    }

    fn tab_body_bounds(w: i32, h: i32) -> (i32, i32, i32, i32) {
        let margin = 16;
        let by = 240;
        let dock_y = h - 78;
        let bh = (dock_y - 10 - by).max(200);
        (margin, by, w - 2 * margin, bh)
    }

    fn sync_chat_edit_for_state(st: &StatsWinState, focus_it: bool) {
        let (bx, by, bw, bh) = tab_body_bounds(st.width.max(920), st.height.max(640));
        st.chat_tab.sync_edit_visibility(st.tab == 2, bx, by, bw, bh, focus_it);
    }

    struct StatsCanvas<'a> {
        st: &'a mut StatsWinState,
        dc: HDC,
    }

    impl ScBotCanvas for StatsCanvas<'_> {
        fn panel(&mut self, x: i32, y: i32, w: i32, h: i32, fill: [i32; 3], border: [i32; 3]) {
            draw_stats_panel(self.dc, x, y, w, h, fill[0], fill[1], fill[2], border[0], border[1], border[2]);
        }
        fn text(&mut self, s: &str, x: i32, y: i32, w: i32, h: i32, col: [i32; 3], align: i32, font_id: i32) {
            draw_stats_text(self.st, self.dc, s, x, y, w, h, col[0], col[1], col[2], align, font_id);
        }
        fn btn(&mut self, x: i32, y: i32, w: i32, h: i32, lbl: &str, fill: [i32; 3], border: [i32; 3], act: i32) {
            draw_stats_btn(self.st, self.dc, x, y, w, h, lbl, fill[0], fill[1], fill[2], border[0], border[1], border[2], act);
        }
        fn hit(&mut self, x: i32, y: i32, w: i32, h: i32, act: i32) {
            self.st.hits.push(HitRect { x, y, w, h, act });
        }
    }

    static HOSTED_STATS_HWND: OnceLock<Mutex<usize>> = OnceLock::new();

    fn stats_slot() -> &'static Mutex<usize> {
        HOSTED_STATS_HWND.get_or_init(|| Mutex::new(0))
    }

    fn rgb(r: i32, g: i32, b: i32) -> u32 {
        (r.clamp(0, 255) as u32)
            | ((g.clamp(0, 255) as u32) << 8)
            | ((b.clamp(0, 255) as u32) << 16)
    }

    fn collect_telemetry(cfg: &DeepCalcConfig, cols: usize) -> LiveTelemetry {
        LiveTelemetry::collect(cfg, cols)
    }

    fn draw_round_rect(
        dc: HDC, x: i32, y: i32, w: i32, h: i32, rad: i32, r: i32, g: i32, b: i32, br: i32, bg: i32,
        bb: i32, pen_w: i32,
    ) {
        if w <= 0 || h <= 0 {
            return;
        }
        unsafe {
            let hbr = CreateSolidBrush(rgb(r, g, b));
            let (pr, pg, pb, pw) = if br >= 0 { (br, bg, bb, pen_w.max(1)) } else { (r, g, b, 1) };
            let hpen = CreatePen(0, pw, rgb(pr, pg, pb));
            let old_br = SelectObject(dc, hbr);
            let old_pen = SelectObject(dc, hpen);
            RoundRect(dc, x, y, x + w, y + h, rad, rad);
            SelectObject(dc, old_br);
            SelectObject(dc, old_pen);
            wt::DeleteObject(hbr);
            wt::DeleteObject(hpen);
        }
    }

    fn draw_accent_card(
        dc: HDC, x: i32, y: i32, w: i32, h: i32, r: i32, g: i32, b: i32, br: i32, bg: i32, bb: i32,
        ar: i32, ag: i32, ab: i32,
    ) {
        draw_round_rect(dc, x, y, w, h, 10, r, g, b, br, bg, bb, 1);
        draw_round_rect(dc, x + 10, y + 1, (w - 20).max(8), 3, 3, ar, ag, ab, ar, ag, ab, 1);
    }

    fn draw_stats_panel(
        dc: HDC, x: i32, y: i32, w: i32, h: i32, r: i32, g: i32, b: i32, br: i32, bg: i32, bb: i32,
    ) {
        if w >= 28 && h >= 22 {
            draw_round_rect(dc, x, y, w, h, 9, r, g, b, br, bg, bb, 1);
            return;
        }
        let rc = RECT { left: x, top: y, right: x + w, bottom: y + h };
        unsafe {
            let hbr = CreateSolidBrush(rgb(r, g, b));
            FillRect(dc, &rc, hbr);
            wt::DeleteObject(hbr);
            if br >= 0 {
                let bbr = CreateSolidBrush(rgb(br, bg, bb));
                FrameRect(dc, &rc, bbr);
                wt::DeleteObject(bbr);
            }
        }
    }

    fn draw_stats_text(
        st: &StatsWinState, dc: HDC, s: &str, x: i32, y: i32, w: i32, h: i32, r: i32, g: i32, b: i32,
        align: i32, font_id: i32,
    ) {
        if s.is_empty() || w <= 0 || h <= 0 {
            return;
        }
        let font = match font_id {
            1 => st.font_bold,
            2 => st.font_title,
            3 => st.font_mono,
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
        let wide = wt::to_wide(s);
        let mut rc = RECT { left: x, top: y, right: x + w, bottom: y + h };
        unsafe {
            SelectObject(dc, font);
            SetTextColor(dc, rgb(r, g, b));
            SetBkMode(dc, 1);
            DrawTextW(dc, wide.as_ptr(), wide.len().saturating_sub(1) as i32, &mut rc, flags);
        }
    }

    fn draw_stats_btn(
        st: &mut StatsWinState, dc: HDC, x: i32, y: i32, w: i32, h: i32, lbl: &str,
        r: i32, g: i32, b: i32, br: i32, bg: i32, bb: i32, act: i32,
    ) {
        let hot = st.hover_act == act;
        let (fr, fg, fb) = if hot { ((r + 22).min(255), (g + 26).min(255), (b + 30).min(255)) } else { (r, g, b) };
        let (ebr, ebg, ebb) = if hot { ((br + 35).min(255), (bg + 35).min(255), (bb + 35).min(255)) } else { (br, bg, bb) };
        draw_round_rect(dc, x, y, w, h, 8, fr, fg, fb, ebr, ebg, ebb, if hot { 2 } else { 1 });
        draw_stats_text(st, dc, lbl, x + 6, y + 2, w - 12, h - 4, 248, 250, 252, 1, 1);
        st.hits.push(HitRect { x, y, w, h, act });
    }

    fn draw_stats_pill(
        st: &StatsWinState, dc: HDC, x: i32, y: i32, w: i32, h: i32, lbl: &str,
        r: i32, g: i32, b: i32, br: i32, bg: i32, bb: i32,
    ) {
        draw_round_rect(dc, x, y, w, h, 14, r, g, b, br, bg, bb, 1);
        draw_stats_text(st, dc, lbl, x + 6, y + 2, w - 12, h - 4, 248, 250, 252, 1, 1);
    }

    fn draw_kpi_gauge(
        st: &StatsWinState, dc: HDC, x: i32, y: i32, w: i32, pct: f64, fr: i32, fg: i32, fb: i32,
        label: &str,
    ) {
        draw_stats_text(st, dc, label, x, y, w, 16, 198, 212, 232, 0, 0);
        let gy = y + 17;
        draw_round_rect(dc, x, gy, w, 8, 6, 17, 25, 42, 42, 58, 84, 1);
        let fill_w = (((w - 2) as f64) * (pct.clamp(0.0, 100.0) / 100.0)).round() as i32;
        if fill_w >= 4 {
            draw_round_rect(dc, x + 1, gy + 1, fill_w, 6, 5, fr, fg, fb, fr, fg, fb, 1);
        }
    }

    fn draw_rgba_emblem(dc: HDC, x: i32, y: i32, size: i32, rgba: &[u8; 32 * 32 * 4]) {
        let mut bgra = [0u8; 32 * 32 * 4];
        for px in 0..(32 * 32) {
            let si = px * 4;
            let a = rgba[si + 3] as f32 / 255.0;
            bgra[si] = ((rgba[si + 2] as f32) * a + 17.0 * (1.0 - a)).round() as u8;
            bgra[si + 1] = ((rgba[si + 1] as f32) * a + 24.0 * (1.0 - a)).round() as u8;
            bgra[si + 2] = ((rgba[si] as f32) * a + 39.0 * (1.0 - a)).round() as u8;
            bgra[si + 3] = 255;
        }
        let bmi = BITMAPINFO {
            header: wt::BitmapInfoHeader { bi_size: std::mem::size_of::<wt::BitmapInfoHeader>() as u32, bi_width: 32, bi_height: -32, bi_planes: 1, bi_bit_count: 32, bi_compression: 0, bi_size_image: 0, bi_x_pels_per_meter: 0, bi_y_pels_per_meter: 0, bi_clr_used: 0, bi_clr_important: 0 },
            colors: [RGBQUAD::default()],
        };
        unsafe { StretchDIBits(dc, x, y, size, size, 0, 0, 32, 32, bgra.as_ptr() as *const c_void, &bmi, 0, 0x00CC_0020); }
    }

    fn paint_overview_body(st: &StatsWinState, dc: HDC, bx: i32, by: i32, bw: i32, bh: i32) {
        let left_w = (bw * 47) / 100;
        let right_x = bx + left_w + 12;
        let right_w = bw - left_w - 12;

        // Left Card: Campaign, 6 AlphaEvolve Tracks & Optimization Missions
        draw_accent_card(dc, bx, by, left_w, bh, 14, 22, 40, 40, 58, 88, 56, 189, 248);
        draw_stats_text(
            st, dc, "CAMPAIGN, 6 ALPHAEVOLVE TRACKS & MISSIONS",
            bx + 14, by + 10, left_w - 28, 20, 56, 189, 248, 0, 1,
        );

        let camp_lbl = format!(
            "4-Day Campaign (Day {}/4): {:.1}% (~{:.1}h left, {} disc)",
            st.snap.camp_day, st.snap.camp_pct, st.snap.camp_rem_h, st.snap.camp_disc
        );
        draw_kpi_gauge(st, dc, bx + 14, by + 34, left_w - 28, st.snap.camp_pct, 16, 185, 129, &camp_lbl);

        let mut ty = by + 66;
        let track_step = if st.snap.ae_tracks.len() > 5 { 24 } else { 29 };
        for (idx, (id, runs, tgt, score, status)) in st.snap.ae_tracks.iter().take(6).enumerate() {
            let pct = if *tgt > 0 { (*runs as f64) * 100.0 / (*tgt as f64) } else { 100.0 };
            let short = match id.as_str() {
                "evo_ecstatica_real_gfx_phys" => "EcstaticaHF Real Gfx & Phys",
                "evo_arch_monolith_decomp" => "Arch Monolith Split",
                "evo_arch_boilerplate_dedup" => "Shared Helper Dedup",
                "evo_ecstatica_simd_tile_sched" => "SIMD Tile & Sched",
                "evo_codebase_hw_conic_opt" => "HW & Conic Kernel Opt",
                "evo_hf_vision_optics" => "HF Vision & Foveal AI",
                _ => id.as_str(),
            };
            let lbl = format!("{} | {}/{} ({:.2}) [{}]", short, runs, tgt, score, status);
            let (cr, cg, cb) = match idx {
                0 => (56, 189, 248),
                1 => (167, 139, 250),
                2 => (52, 211, 153),
                3 => (251, 191, 36),
                4 => (244, 114, 182),
                _ => (34, 211, 238),
            };
            draw_kpi_gauge(st, dc, bx + 14, ty, left_w - 28, pct, cr, cg, cb, &lbl);
            ty += track_step;
        }
        let opt_lbl = format!(
            "Opt Missions: {}/{} active | {} units | {} good findings",
            st.snap.opt_active, st.snap.opt_total, st.snap.opt_units, st.snap.opt_good
        );
        draw_stats_text(st, dc, &opt_lbl, bx + 14, (ty + 2).min(by + bh - 44), left_w - 28, 17, 196, 181, 253, 0, 0);
        let gr_lbl = format!(
            "Good Results: {} total ({} NEW) | {}",
            st.snap.gr_total, st.snap.gr_new, st.snap.gr_latest
        );
        draw_stats_text(st, dc, &gr_lbl, bx + 14, by + bh - 24, left_w - 28, 18, 167, 243, 208, 0, 0);

        // Right Card: Concise Live Scorecard, 3-Model TPS (4s), AI Data/s (0.4s) & SOTA Guidance
        draw_accent_card(dc, right_x, by, right_w, bh, 14, 22, 40, 40, 58, 88, 167, 139, 250);
        draw_stats_text(
            st, dc, "CONCISE LIVE SCORECARD \u{2022} 3-MODEL TOK/S (4s) & AI DATA/S (0.4s)",
            right_x + 14, by + 10, right_w - 28, 20, 167, 139, 250, 0, 1,
        );

        let tps_y = by + 32;
        let tps_gap = 6;
        let tps_w = ((right_w - 28 - 3 * tps_gap) / 4).max(74);
        let ink_sub = if st.snap.lm_tps.inkling.samples > 0 {
            format_tps_subline(&st.snap.lm_tps.inkling)
        } else {
            format!(
                "{} | L={} {}",
                st.snap.inkling_status, st.snap.inkling_loop_depth, st.snap.inkling_effort
            )
        };
        let ink_headline_tps = if st.snap.lm_tps.inkling.ema_tps > 0.0 {
            st.snap.lm_tps.inkling.ema_tps
        } else {
            st.snap.lm_tps.inkling.avg_tps
        };
        let tps_cards = [
            ("INKLING 2M (4s)", format!("{} tok/s", format_tps_rate(ink_headline_tps)), ink_sub, 244, 114, 182),
            ("RWKV-3B (4s)", format!("{} tok/s", format_tps_rate(st.snap.lm_tps.rwkv.avg_tps)), format_tps_subline(&st.snap.lm_tps.rwkv), 52, 211, 153),
            ("4x256M O(1) (4s)", format!("{} tok/s", format_tps_rate(st.snap.lm_tps.lm4.avg_tps)), format_tps_subline(&st.snap.lm_tps.lm4), 167, 139, 250),
            ("AI DATA/S (0.4s)", format_data_rate(st.snap.unified_net.avg_bps), format_data_subline(&st.snap.unified_net), 251, 191, 36),
        ];
        for (ti, (hdr, rate_lbl, sub_lbl, ar, ag, ab)) in tps_cards.iter().enumerate() {
            let tx = right_x + 14 + (ti as i32) * (tps_w + tps_gap);
            let tw = if ti == 3 { (right_x + right_w - 14 - tx).max(tps_w) } else { tps_w };
            draw_accent_card(dc, tx, tps_y, tw, 48, 10, 16, 30, 36, 52, 82, *ar, *ag, *ab);
            draw_stats_text(st, dc, hdr, tx + 8, tps_y + 5, tw - 16, 13, *ar, *ag, *ab, 0, 1);
            draw_stats_text(st, dc, rate_lbl, tx + 8, tps_y + 18, tw - 16, 15, 248, 250, 252, 0, 1);
            draw_stats_text(st, dc, sub_lbl, tx + 8, tps_y + 33, tw - 16, 12, 148, 163, 184, 0, 0);
        }

        let lm4_row = format!(
            "4+4x256M | steps={} | o1={:.1}us | merge={}/{} | h={} ({:.2}) | SAT4x4M {}s ({:.0}%)",
            st.snap.lm4_steps, st.snap.lm4_infer_us, st.snap.lm4_merges_ok, st.snap.lm4_merges_rej,
            st.snap.harness_gen, st.snap.harness_fit, st.snap.aisat_solves, st.snap.aisat_sat_rate_pct
        );
        let inkling_row = if st.snap.inkling_installed {
            format!(
                "{} [{}|{}] | VRAM {}MB (L{}) | eff={} (L={}) | LM4 loop {:.1}us (L={}/3)",
                st.snap.inkling_model, st.snap.inkling_cpu_tag, st.snap.inkling_status,
                st.snap.inkling_vram_mb, st.snap.inkling_gpu_layers,
                st.snap.inkling_effort, st.snap.inkling_loop_depth,
                st.snap.lm4_loop_us, st.snap.lm4_loop_depth
            )
        } else {
            format!(
                "{} [{}|{}] | route={} | eff={} (L={}) | LM4 loop {:.1}us (L={}/3)",
                st.snap.inkling_model, st.snap.inkling_cpu_tag, st.snap.inkling_status,
                st.snap.inkling_route_tier, st.snap.inkling_effort, st.snap.inkling_loop_depth,
                st.snap.lm4_loop_us, st.snap.lm4_loop_depth
            )
        };
        let vault_row = format!(
            "{:.1}/4096 MB ({} sh, {}) | EM:{} ({:.1}x) | RAG2S {} ({:.0}%c) | N:{}({:.1}K)",
            st.snap.vault_mb,
            st.snap.vault_shards,
            if st.snap.vault_net_ok { "NET OK" } else { "IDLE" },
            st.snap.em_engrams,
            st.snap.em_ratio,
            st.snap.rag_indexed,
            st.snap.rag_cull_pct,
            st.snap.neural_notes_count,
            st.snap.neural_notes_kb
        );
        let gpu_ai_row = format!(
            "{} ({}MB) | {} | Cache {} hits",
            if st.snap.hw.gpu.cuda_ready { "RTX 4050 CUDA" } else if st.snap.hw.gpu.nvidia_detected { "RTX Standby" } else { "iGPU" },
            st.snap.hw.gpu.nvidia_vram_total_mb, st.snap.ae_coop_lbl, st.snap.ai_cache_hits
        );
        let eng_row = summarize_engine_line(&st.snap.kb.engine_line);
        let fleet_row = format!(
            "8x16M Elo {:.0} ({}g, O1 {:.1}us) | {}",
            st.snap.brains_elo, st.snap.brains_gens, st.snap.brains_infer, st.snap.cw_line
        );
        let rw_row = format!(
            "{}/{} streams active ({} cycles) | {}",
            st.snap.rw_enabled, st.snap.rw_total, st.snap.rw_cycles, st.snap.rw_compact
        );
        let stor_row = format!(
            "8GB DB {:.1}MB ({}e,{:.1}x) | Root {:.1}KB | Net {} | Wk#{}",
            st.snap.ndb_mb,
            st.snap.ndb_entries,
            st.snap.ndb_ratio,
            st.snap.total_storage_kb,
            format_data_rate(st.snap.unified_net.avg_bps),
            st.snap.weekly.week_gen
        );

        let foundry_row = format!(
            "Mem {}ep/{}lem/{}ng({}cut) | E-Graph -{:.0}% ({}l) | Foundry {}/16 ({}v)",
            st.snap.cm_episodes, st.snap.cm_lemmas, st.snap.cm_nogoods, st.snap.cm_pruned,
            st.snap.eg_save_pct, st.snap.eg_lemmas, st.snap.nf_elites, st.snap.nf_verified
        );
        let rows: [(&str, &str); 10] = [
            ("4+4x256M LM:", &lm4_row),
            ("Inkling 2 Mini:", &inkling_row),
            ("4 GiB Vault:", &vault_row),
            ("Foundry/Mem:", &foundry_row),
            ("GPU & AI:", &gpu_ai_row),
            ("HF Conics:", &st.snap.hf_conic_line),
            ("Ecstatica:", &eng_row),
            ("Neural Fleet:", &fleet_row),
            ("Rolling Work:", &rw_row),
            ("Storage & Net:", &stor_row),
        ];
        // Prominent Inkling Takeover Readiness Banner right under the 4-card TPS strip
        let tk_y = by + 85;
        let (tk_bg, tk_br, tk_fg, tk_txt) = if st.snap.takeover_ready {
            (
                (6, 78, 59),
                (52, 211, 153),
                (167, 243, 208),
                format!(
                    "INKLING TAKEOVER: READY \u{2014} SAFE TO DELETE INKLING ({}/{} gates | {}/3 streak | {} trajs)",
                    st.snap.takeover_gates_passed, st.snap.takeover_gates_total,
                    st.snap.takeover_streak, st.snap.takeover_trajs
                ),
            )
        } else {
            let solo_tag = if st.snap.takeover_solo_mode { " [SOLO]" } else { "" };
            let bg = if st.snap.takeover_gates_passed >= 4 { (69, 34, 6) } else { (76, 20, 36) };
            let br = if st.snap.takeover_gates_passed >= 4 { (251, 191, 36) } else { (244, 114, 182) };
            let fg = if st.snap.takeover_gates_passed >= 4 { (253, 230, 138) } else { (251, 207, 232) };
            (
                bg, br, fg,
                format!(
                    "INKLING TAKEOVER: NOT READY ({}/{} gates | {:.0}% | streak {}/3 | {}/500 trajs{} | next: {})",
                    st.snap.takeover_gates_passed, st.snap.takeover_gates_total, st.snap.takeover_pct,
                    st.snap.takeover_streak, st.snap.takeover_trajs, solo_tag, st.snap.takeover_blocker
                ),
            )
        };
        draw_round_rect(dc, right_x + 14, tk_y, right_w - 28, 22, 6, tk_bg.0, tk_bg.1, tk_bg.2, tk_br.0, tk_br.1, tk_br.2, 1);
        draw_stats_text(st, dc, &tk_txt, right_x + 22, tk_y + 3, right_w - 44, 16, tk_fg.0, tk_fg.1, tk_fg.2, 0, 1);

        let mut ry = by + 111;
        for (k, v) in rows {
            draw_stats_text(st, dc, k, right_x + 14, ry, 102, 14, 56, 189, 248, 0, 1);
            draw_stats_text(st, dc, v, right_x + 118, ry, right_w - 132, 14, 226, 232, 240, 0, 0);
            ry += 15;
        }

        let sota_box_y = ry + 4;
        let sota_box_h = (by + bh - 10 - sota_box_y).max(40);
        draw_round_rect(dc, right_x + 14, sota_box_y, right_w - 28, sota_box_h, 8, 10, 16, 30, 56, 189, 248, 1);
        let gtxt = if st.snap.sota.latest_guidance.is_empty() {
            "Daily SOTA Research: Click 'SOTA Research' tab or wait for Phase 16 sync."
        } else {
            st.snap.sota.latest_guidance.as_str()
        };
        draw_stats_text(
            st, dc, &format!("SOTA Guidance: {}", gtxt),
            right_x + 24, sota_box_y + 7, right_w - 48, sota_box_h - 14, 110, 231, 183, 3, 0,
        );
    }

    fn render_tab_doc_viewer(st: &mut StatsWinState, dc: HDC, bx: i32, by: i32, bw: i32, bh: i32) {
        let idx = doc_slot_for_tab(st.tab).unwrap_or(0);
        let title = match idx {
            0 => "DAILY SOTA AI RESEARCH COMPARISON LOG (DEEP_CALC_SOTA_RESEARCH_LOG.txt)",
            1 => "WEEKLY PLAIN-TEXT CODEBASE GUIDE (DEEP_CALC_CODEBASE_GUIDE.txt)",
            2 => "WEEKLY ADVANCES MESSAGE (DEEP_CALC_WEEKLY_UPDATE.txt)",
            _ => "AI CORRESPONDENCE (correspondence.txt)",
        };
        draw_round_rect(dc, bx, by, bw, bh, 10, 9, 13, 24, 51, 65, 85, 1);
        draw_round_rect(dc, bx + 1, by + 1, bw - 2, 36, 8, 16, 26, 46, 44, 62, 92, 1);
        let title_pad = match idx {
            0 | 1 => 462,
            3 => 524,
            _ => 350,
        };
        draw_stats_text(st, dc, title, bx + 12, by + 9, bw - title_pad, 20, 56, 189, 248, 0, 1);

        if idx == 0 {
            draw_stats_btn(st, dc, bx + bw - 450, by + 5, 110, 26, "Sync SOTA", 14, 116, 144, 56, 189, 248, ACT_RUN_SOTA);
        } else if idx == 1 {
            draw_stats_btn(st, dc, bx + bw - 450, by + 5, 110, 26, "Refresh Guide", 5, 150, 105, 52, 211, 153, ACT_REFRESH_GUIDE);
        } else if idx == 3 {
            draw_stats_btn(st, dc, bx + bw - 512, by + 5, 78, 26, "Open .txt", 30, 64, 128, 96, 165, 250, ACT_DOC_OPEN_CORR);
            draw_stats_btn(st, dc, bx + bw - 428, by + 5, 90, 26, "Refresh AI", 5, 150, 105, 52, 211, 153, ACT_DOC_REFRESH_CORR);
        }
        draw_stats_btn(st, dc, bx + bw - 332, by + 5, 58, 26, "Top", 30, 41, 59, 71, 85, 105, ACT_DOC_TOP);
        draw_stats_btn(st, dc, bx + bw - 268, by + 5, 54, 26, "Up", 30, 41, 59, 96, 165, 250, ACT_DOC_UP);
        draw_stats_btn(st, dc, bx + bw - 208, by + 5, 58, 26, "Down", 30, 41, 59, 96, 165, 250, ACT_DOC_DOWN);
        draw_stats_btn(st, dc, bx + bw - 144, by + 5, 68, 26, "Reload", 14, 116, 144, 56, 189, 248, ACT_DOC_RELOAD);
        draw_stats_btn(st, dc, bx + bw - 70, by + 5, 60, 26, "Copy", 51, 65, 85, 100, 116, 139, ACT_DOC_COPY);

        let raw_doc = &st.snap.doc_wrapped[idx];
        let lines: Vec<&str> = if raw_doc.is_empty() { Vec::new() } else { raw_doc.lines().collect() };
        let line_h = 18;
        let text_y = by + 42;
        let vis = ((bh - 66) / line_h).max(4) as usize;
        let max_scr = lines.len().saturating_sub(vis);
        st.doc_scroll[idx] = st.doc_scroll[idx].min(max_scr);
        let scr = st.doc_scroll[idx];

        if lines.is_empty() {
            draw_stats_text(
                st,
                dc,
                "Document pending first generation. Use the action buttons below (SOTA Research / Refresh Guide / Run Cycle).",
                bx + 16,
                text_y + 12,
                bw - 32,
                44,
                148,
                163,
                184,
                3,
                0,
            );
        } else {
            let shown = (lines.len() - scr).min(vis);
            for (li, ln) in lines[scr..scr + shown].iter().enumerate() {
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
                } else {
                    (226, 232, 240)
                };
                draw_stats_text(st, dc, ln, bx + 14, text_y + (li as i32) * line_h, bw - 42, line_h, r, g, b, 4, 3);
            }
            st.doc_sb = UiScrollbar::compute(
                bx + bw - 18,
                text_y,
                12,
                bh - 66,
                lines.len(),
                vis,
                scr,
                false,
            );
            if st.doc_sb.active {
                draw_stats_panel(dc, st.doc_sb.track_x, st.doc_sb.track_y, st.doc_sb.track_w, st.doc_sb.track_h, 18, 28, 46, 40, 58, 86);
                let (tr, tg, tb) = if st.sb_drag_active { (125, 224, 255) } else { (56, 189, 248) };
                draw_stats_panel(dc, st.doc_sb.track_x + 1, st.doc_sb.thumb_y, st.doc_sb.track_w - 2, st.doc_sb.thumb_h, tr, tg, tb, tr, tg, tb);
            }
            let foot = format!("Lines {}-{} of {}  (Mouse Drag / Wheel / Up / Down / PgUp / PgDn)", scr + 1, scr + shown, lines.len());
            draw_stats_text(st, dc, &foot, bx + 14, by + bh - 20, bw - 28, 16, 148, 163, 184, 0, 0);
        }
    }

    fn paint_hero_header(st: &mut StatsWinState, dc: HDC, w: i32, paused: bool) {
        draw_round_rect(dc, 0, -8, w, 78, 12, 14, 21, 38, 36, 54, 86, 1);
        let code = st.bridge.state_code.load(Ordering::Relaxed).min(5) as u8;
        let badge = generate_snazzy_badge_rgba(code);
        draw_rgba_emblem(dc, 16, 13, 44, &badge);

        draw_stats_text(
            st, dc, "SC Bot  \u{2022}  Deep Calc Command Center",
            72, 10, (w - 570).max(240), 24, 248, 250, 252, 0, 2,
        );
        let bridge_tag = if st.snap.prompt_only { "Prompt-Only Bridge" } else { "Direct Bridge" };
        let sub = format!(
            "Cycle #{} ({}s ago)  \u{2022}  {}/{} Streams  \u{2022}  {} ({} prompts)",
            st.snap.kb.cycle_id,
            st.snap.kb.age_secs,
            st.snap.rw_enabled,
            st.snap.rw_total.max(1),
            bridge_tag,
            st.snap.harness_prompts,
        );
        draw_stats_text(st, dc, &sub, 72, 38, (w - 570).max(240), 18, 148, 163, 184, 0, 0);

        let (glbl, gr, gg, gb, gbr, gbg, gbb) = if st.snap.hw.gpu.cuda_ready {
            ("RTX 4050 CUDA", 6, 95, 70, 52, 211, 153)
        } else if st.snap.hw.gpu.nvidia_detected {
            ("RTX STANDBY", 146, 64, 14, 251, 191, 36)
        } else {
            ("CPU ONLY", 51, 65, 85, 148, 163, 184)
        };
        draw_stats_pill(st, dc, w - 488, 18, 142, 34, glbl, gr, gg, gb, gbr, gbg, gbb);

        let (tier_lbl, tr, tg, tb, tbr, tbg, tbb) = if paused {
            ("USER PAUSED", 51, 65, 85, 148, 163, 184)
        } else if st.snap.hw.paused_low_battery {
            ("LOW BATT", 153, 27, 27, 248, 113, 113)
        } else if !st.snap.hw.on_ac_power {
            ("BATTERY ECO", 146, 64, 14, 251, 191, 36)
        } else if st.snap.hw.ac_idle_boost {
            ("AC + IDLE TURBO", 76, 29, 149, 56, 189, 248)
        } else {
            ("AC ACTIVE", 14, 116, 144, 56, 189, 248)
        };
        draw_stats_pill(st, dc, w - 336, 18, 164, 34, tier_lbl, tr, tg, tb, tbr, tbg, tbb);

        let (ck_lbl, cr, cg, cb) = if st.snap.ckpt.recoveries_total > 0 {
            (
                format!("PH {}/{} REC x{}", st.snap.ckpt.last_completed_phase, CHECKPOINT_TOTAL_PHASES, st.snap.ckpt.recoveries_total),
                180, 83, 9,
            )
        } else {
            (format!("PH {}/{} OK", st.snap.ckpt.last_completed_phase, CHECKPOINT_TOTAL_PHASES), 5, 150, 105)
        };
        draw_stats_pill(st, dc, w - 162, 18, 146, 34, &ck_lbl, cr, cg, cb, 52, 211, 153);
    }

    fn paint_kpi_row(st: &StatsWinState, dc: HDC, w: i32) {
        let margin = 16;
        let gap = 10;
        let cw = (w - 2 * margin - 3 * gap) / 4;
        let cy = 80;
        let ch = 112;

        // Card 1: Compute, RTX 4050 & Memory
        let c1x = margin;
        draw_accent_card(dc, c1x, cy, cw, ch, 14, 22, 40, 40, 62, 94, 56, 189, 248);
        draw_stats_text(st, dc, "COMPUTE & RTX 4050", c1x + 12, cy + 9, cw - 24, 18, 56, 189, 248, 0, 1);
        let gpu_tag = if st.snap.hw.gpu.cuda_ready {
            format!("CUDA {}MB", st.snap.hw.gpu.nvidia_vram_total_mb)
        } else if st.snap.hw.gpu.nvidia_detected {
            "RTX Standby".to_string()
        } else {
            "iGPU".to_string()
        };
        let c1_l1 = format!(
            "{} | {}C ({}P+{}E) | {}/{}T",
            gpu_tag, st.snap.hw.physical_cores, st.snap.hw.p_core_threads, st.snap.hw.e_core_threads,
            st.snap.hw.target_threads, st.snap.hw.logical_cpus
        );
        draw_stats_text(st, dc, &c1_l1, c1x + 12, cy + 28, cw - 24, 18, 248, 250, 252, 0, 0);
        let c1_l2 = format!(
            "{} {}% | Idle {} | Duty {}%",
            if st.snap.hw.on_ac_power { "AC" } else { "BAT" },
            st.snap.hw.battery_pct,
            format_idle_duration(st.snap.hw.user_idle_secs),
            st.snap.hw.duty_cycle_pct
        );
        draw_stats_text(st, dc, &c1_l2, c1x + 12, cy + 47, cw - 24, 16, 148, 163, 184, 0, 0);
        draw_kpi_gauge(
            st, dc, c1x + 12, cy + 68, cw - 24, st.snap.hw.ram_used_pct as f64, 56, 189, 248,
            &format!("CPU {:.0}% | RAM {}% ({}MB free)", st.snap.hw.cpu_busy_pct, st.snap.hw.ram_used_pct, st.snap.hw.ram_avail_mb),
        );

        // Card 2: 4+4x256M O(1) LM & Secondary Harness
        let c2x = margin + cw + gap;
        draw_accent_card(dc, c2x, cy, cw, ch, 14, 22, 40, 40, 62, 94, 167, 139, 250);
        draw_stats_text(st, dc, "4+4x256M LM & HARNESS", c2x + 12, cy + 9, cw - 24, 18, 167, 139, 250, 0, 1);
        let c2_l1 = format!(
            "Steps {} | {:.1}us | M {}/{}",
            st.snap.lm4_steps, st.snap.lm4_infer_us, st.snap.lm4_merges_ok, st.snap.lm4_merges_rej
        );
        draw_stats_text(st, dc, &c2_l1, c2x + 12, cy + 28, cw - 24, 18, 248, 250, 252, 0, 0);
        let c2_l2 = format!(
            "Harness G{} ({:.3}) | {}",
            st.snap.harness_gen,
            st.snap.harness_fit,
            if st.snap.prompt_only { "Prompt-Only" } else { "Direct" }
        );
        draw_stats_text(st, dc, &c2_l2, c2x + 12, cy + 47, cw - 24, 16, 196, 181, 253, 0, 0);
        let merge_tot = (st.snap.lm4_merges_ok + st.snap.lm4_merges_rej).max(1);
        let merge_pct = (st.snap.lm4_merges_ok as f64) * 100.0 / (merge_tot as f64);
        draw_kpi_gauge(
            st, dc, c2x + 12, cy + 68, cw - 24, merge_pct, 167, 139, 250,
            &format!("Val {:.3} | Anchor {:.3}", st.snap.lm4_val_loss, st.snap.lm4_anchor_loss),
        );

        // Card 3: Health, Bugs & 4 GiB Vault Storage
        let c3x = margin + 2 * (cw + gap);
        draw_accent_card(dc, c3x, cy, cw, ch, 14, 22, 40, 40, 62, 94, 52, 211, 153);
        draw_stats_text(st, dc, "HEALTH, BUGS & VAULT", c3x + 12, cy + 9, cw - 24, 18, 52, 211, 153, 0, 1);
        let c3_l1 = format!(
            "Arch {}/100 ({} open) | Bugs {}",
            st.snap.arch_health, st.snap.arch_open, st.snap.bugs_open
        );
        draw_stats_text(st, dc, &c3_l1, c3x + 12, cy + 28, cw - 24, 18, 248, 250, 252, 0, 0);
        let c3_l2 = format!(
            "Vault {:.1}/4096 MB | {} shards",
            st.snap.vault_mb, st.snap.vault_shards
        );
        draw_stats_text(st, dc, &c3_l2, c3x + 12, cy + 47, cw - 24, 16, 167, 243, 208, 0, 0);
        draw_kpi_gauge(
            st, dc, c3x + 12, cy + 68, cw - 24, st.snap.arch_health as f64, 16, 185, 129,
            &format!("Root {:.1} KB / 1536 KB", st.snap.total_storage_kb),
        );

        // Card 4: AlphaEvolve, Neural Fleet & SOTA
        let c4x = margin + 3 * (cw + gap);
        let c4w = w - margin - c4x;
        draw_accent_card(dc, c4x, cy, c4w, ch, 14, 22, 40, 40, 62, 94, 251, 191, 36);
        draw_stats_text(st, dc, "EVOLVE, FLEET & SOTA", c4x + 12, cy + 9, c4w - 24, 18, 251, 191, 36, 0, 1);
        let c4_l1 = format!(
            "AE Wk#{} {}/{} (+{}) | Elo {:.0}",
            st.snap.ae_week, st.snap.ae_done, st.snap.ae_target, st.snap.ae_gains, st.snap.brains_elo
        );
        draw_stats_text(st, dc, &c4_l1, c4x + 12, cy + 28, c4w - 24, 18, 248, 250, 252, 0, 0);
        let sota_day = if st.snap.sota.last_day_utc.is_empty() { "pending" } else { st.snap.sota.last_day_utc.as_str() };
        let c4_l2 = format!(
            "SOTA {} ({}p) | Guide W{}",
            sota_day, st.snap.sota.last_papers_count, st.snap.guide.week_gen
        );
        draw_stats_text(st, dc, &c4_l2, c4x + 12, cy + 47, c4w - 24, 16, 253, 230, 138, 0, 0);
        let ae_pct = if st.snap.ae_target > 0 {
            (st.snap.ae_done as f64) * 100.0 / (st.snap.ae_target as f64)
        } else {
            100.0
        };
        draw_kpi_gauge(
            st, dc, c4x + 12, cy + 68, c4w - 24, ae_pct, 245, 158, 11,
            &format!("Top: {} ({:.1})", st.snap.ae_top, st.snap.ae_top_score),
        );
    }

    fn paint_action_dock(st: &mut StatsWinState, dc: HDC, w: i32, h: i32, paused: bool) {
        let margin = 16;
        let dock_y = h - 78;
        let btns: [(&str, i32, i32, i32, i32, i32, i32, i32); 9] = [
            ("Run Cycle", 30, 64, 175, 59, 130, 246, ACT_RUN_NOW),
            (
                if paused { "Resume" } else { "Pause" },
                if paused { 5 } else { 51 },
                if paused { 150 } else { 65 },
                if paused { 105 } else { 85 },
                100, 116, 139, ACT_TOGGLE_PAUSE,
            ),
            ("LM4 Evolve", 109, 40, 217, 167, 139, 250, ACT_RUN_LM4_EVOLVE),
            ("Curate 4GB", 14, 116, 144, 56, 189, 248, ACT_RUN_LM4_CURATE),
            ("AlphaEvolve", 91, 33, 182, 192, 132, 252, ACT_RUN_EVOLVE),
            ("Copy Stats", 5, 150, 105, 52, 211, 153, ACT_COPY_STATS),
            ("Prune Logs", 51, 65, 85, 100, 116, 139, ACT_PRUNE_LOGS),
            ("Hide to Tray", 30, 41, 59, 96, 165, 250, ACT_HIDE_TRAY),
            ("Turn Off", 153, 27, 27, 248, 113, 113, ACT_TURN_OFF),
        ];
        let bgap = 7;
        let bw = (w - 2 * margin - 8 * bgap) / 9;
        for (bi, (lbl, r, g, b, br, bg, bb, act)) in btns.iter().enumerate() {
            let bx = margin + (bi as i32) * (bw + bgap);
            let cur_w = if bi == 8 { w - margin - bx } else { bw };
            draw_stats_btn(st, dc, bx, dock_y, cur_w, 38, lbl, *r, *g, *b, *br, *bg, *bb, *act);
        }
        draw_stats_text(st, dc, &st.status, margin, h - 31, w - 2 * margin, 22, 167, 243, 208, 0, 0);
    }

    fn paint_stats_dashboard(st: &mut StatsWinState, dc: HDC) {
        st.hits.clear();
        let (w, h) = (st.width.max(960), st.height.max(660));
        let paused = st.bridge.user_paused.load(Ordering::Relaxed);

        draw_stats_panel(dc, 0, 0, w, h, 9, 14, 26, 9, 14, 26);
        paint_hero_header(st, dc, w, paused);
        paint_kpi_row(st, dc, w);

        let tabs = [
            "Stats [1]",
            "SAE [2]",
            "Chat [3]",
            "SOTA [4]",
            "Guide [5]",
            "Weekly [6]",
            "Chores [7]",
            "Notes [8]",
        ];
        let margin = 16;
        let tgap = 6;
        let tw = (w - 2 * margin - 7 * tgap) / 8;
        let ty = 200;
        for (ti, lbl) in tabs.iter().enumerate() {
            let active = st.tab == ti as u8;
            let tx = margin + (ti as i32) * (tw + tgap);
            let cur_w = if ti == 7 { w - margin - tx } else { tw };
            let (r, g, b, br, bg, bb) = if active {
                (23, 52, 92, 56, 189, 248)
            } else {
                (16, 24, 41, 46, 62, 90)
            };
            draw_stats_btn(st, dc, tx, ty, cur_w, 32, lbl, r, g, b, br, bg, bb, ACT_TAB_BASE + (ti as i32));
            if active {
                draw_round_rect(dc, tx + 10, ty + 29, (cur_w - 20).max(8), 3, 2, 56, 189, 248, 56, 189, 248, 1);
            }
        }

        let (bx, by, bw, bh) = tab_body_bounds(w, h);
        if st.tab == 0 {
            paint_overview_body(st, dc, bx, by, bw, bh);
        } else if st.tab == 1 {
            let sae_paused = st.bridge.sae_paused.load(Ordering::Relaxed);
            let live_sync = st.bridge.sae_status_line.lock().map(|g| g.clone()).unwrap_or_default();
            let sb_drag = st.sb_drag_active;
            let mut sae_tab = std::mem::replace(&mut st.sae_tab, SaeTabState::create_empty());
            {
                let mut canvas = StatsCanvas { st, dc };
                paint_sae_tab(&mut sae_tab, &mut canvas, sae_paused, &live_sync, bx, by, bw, bh, sb_drag);
            }
            st.sae_tab = sae_tab;
        } else if st.tab == 2 {
            let sb_drag = st.sb_drag_active;
            let chat_ptr = &mut st.chat_tab as *mut ChatTabState;
            let mut canvas = StatsCanvas { st, dc };
            unsafe {
                paint_chat_tab(&mut *chat_ptr, &mut canvas, bx, by, bw, bh, sb_drag);
            }
        } else if st.tab == 6 {
            let sb_drag = st.sb_drag_active;
            let chores_ptr = &mut st.chores_tab as *mut ChoresTabState;
            let mut canvas = StatsCanvas { st, dc };
            unsafe {
                paint_chores_tab(&mut *chores_ptr, &mut canvas, bx, by, bw, bh, sb_drag);
            }
        } else {
            render_tab_doc_viewer(st, dc, bx, by, bw, bh);
        }
        paint_action_dock(st, dc, w, h, paused);
    }

    fn handle_stats_action(st: &mut StatsWinState, act: i32, double_click: bool) {
        if (ACT_TAB_BASE..ACT_TAB_BASE + 8).contains(&act) {
            st.tab = (act - ACT_TAB_BASE) as u8;
            if st.tab == 1 {
                st.sae_tab.refresh_if_changed();
            } else if doc_slot_for_tab(st.tab).is_some() {
                st.snap = collect_telemetry(&st.cfg, st.wrap_cols);
            } else if st.tab == 6 {
                st.chores_tab.ensure_today();
            }
            sync_chat_edit_for_state(st, st.tab == 2);
            return;
        }
        if handle_chores_tab_action(&mut st.chores_tab, st.hwnd, act) {
            st.status = st.chores_tab.status_note.clone();
            return;
        }
        if handle_sae_tab_action(
            &mut st.sae_tab,
            &st.bridge.sae_paused,
            &st.bridge.sae_sync_now,
            st.hosted_in_tray,
            st.hwnd,
            act,
            double_click,
        ) {
            st.status = st.sae_tab.status_msg.clone();
            return;
        }
        if handle_chat_tab_action(&mut st.chat_tab, &st.cfg.workspace, act) {
            st.status = st.chat_tab.status_note.clone();
            return;
        }
        match act {
            ACT_RUN_NOW => {
                st.bridge.user_paused.store(false, Ordering::Relaxed);
                st.bridge.trigger_now.store(true, Ordering::Relaxed);
                st.status = "Queued immediate deep calculation cycle on worker thread.".into();
            }
            ACT_TOGGLE_PAUSE => {
                let next = !st.bridge.user_paused.load(Ordering::Relaxed);
                st.bridge.user_paused.store(next, Ordering::Relaxed);
                st.status = if next {
                    "Deep Calc paused by user (click Resume anytime).".into()
                } else {
                    st.bridge.trigger_now.store(true, Ordering::Relaxed);
                    "Deep Calc resumed and queued cycle.".into()
                };
            }
            ACT_RUN_EVOLVE => {
                if st.hosted_in_tray {
                    st.bridge.trigger_evolve.store(true, Ordering::Relaxed);
                    st.status = "Queued AlphaEvolve optimization step in background...".into();
                } else {
                    let pool = stackc::engine_facade::ecstatica_engine::ParallelPool::new(Some(st.snap.hw.target_threads));
                    st.status = match stackc_ai::deep_facade::deep_alpha_evolve::run_alpha_evolve_step(
                        &st.cfg.workspace, &pool, None, 2, st.snap.hw.on_ac_power,
                    ) {
                        Ok((_, rep)) => format!("AlphaEvolve {}: {:.2} ({})", rep.track_id, rep.new_score, rep.ai_model),
                        Err(e) => format!("AlphaEvolve err: {}", e),
                    };
                    st.snap = collect_telemetry(&st.cfg, st.wrap_cols);
                }
            }
            ACT_RUN_SOTA => {
                if st.hosted_in_tray {
                    st.bridge.trigger_research.store(true, Ordering::Relaxed);
                    st.status = "Queued Daily SOTA AI Research lookup (arXiv + OpenAlex) in background...".into();
                } else {
                    st.status = match stackc_ai::deep_docs_facade::deep_sota_research::run_daily_sota_research(
                        &st.cfg.workspace,
                        None,
                        stackc_ai::deep_docs_facade::deep_io::now_secs(),
                        st.cfg.daily_research_enabled,
                        st.snap.hw.on_ac_power,
                        true,
                    ) {
                        Ok((sum, _)) => format!("SOTA Research: {} papers={} status={}", sum.last_topic, sum.last_papers_count, sum.last_status),
                        Err(e) => format!("SOTA Research err: {}", e),
                    };
                    st.tab = 3;
                    sync_chat_edit_for_state(st, false);
                    st.snap = collect_telemetry(&st.cfg, st.wrap_cols);
                }
            }
            ACT_REFRESH_GUIDE => {
                if st.hosted_in_tray {
                    st.bridge.trigger_guide.store(true, Ordering::Relaxed);
                    st.status = "Queued Weekly Codebase Guide & Weekly Digest refresh in background...".into();
                } else {
                    let _ = stackc_ai::deep_docs_facade::deep_weekly_digest::refresh_weekly_digest_now(&st.cfg.workspace, None);
                    st.status = match stackc_ai::deep_docs_facade::deep_codebase_guide::refresh_codebase_guide_now(&st.cfg.workspace, None) {
                        Ok(g) => format!("Refreshed Codebase Guide W{} ({} rs files, {} B).", g.week_gen, g.rs_files, g.bytes),
                        Err(e) => format!("Codebase Guide err: {}", e),
                    };
                    st.tab = 4;
                    sync_chat_edit_for_state(st, false);
                    st.snap = collect_telemetry(&st.cfg, st.wrap_cols);
                }
            }
            ACT_RUN_LM4_EVOLVE => {
                if st.hosted_in_tray {
                    st.bridge.trigger_lm4_evolve.store(true, Ordering::Relaxed);
                    st.status = "Queued 4+4x256M LM & Secondary Harness evolution step...".into();
                } else {
                    let pool = stackc::engine_facade::ecstatica_engine::ParallelPool::new(Some(st.snap.hw.target_threads));
                    st.status = match stackc_ai::deep_calc::deep_lm_facade::run_secondary_harness_step(
                        &st.cfg.workspace, st.cfg.unified_net_enabled, st.snap.hw.on_ac_power, &pool,
                    ) {
                        Ok(h) => format!(
                            "4+4x256M Gen={} fit={:.3} merges={}/{} ({:.1}ms)",
                            h.harness_gen, h.fitness, h.merges_accepted_step, h.merges_rejected_step, h.elapsed_ms
                        ),
                        Err(e) => format!("LM4 Evolve err: {}", e),
                    };
                    st.snap = collect_telemetry(&st.cfg, st.wrap_cols);
                }
            }
            ACT_RUN_LM4_CURATE => {
                if st.hosted_in_tray {
                    st.bridge.trigger_lm4_curate.store(true, Ordering::Relaxed);
                    st.status = "Queued Qwen->RWKV 4 GiB training vault curation...".into();
                } else {
                    st.status = match stackc_ai::deep_calc::deep_lm_facade::curate_training_corpus(
                        &st.cfg.workspace, true, st.snap.hw.on_ac_power, None, 2,
                    ) {
                        Ok(c) => format!(
                            "Vault {:.1}/4096 MB (+{} shards) | net={} | RWKV={}",
                            (c.vault_bytes as f64) / (1024.0 * 1024.0), c.added_shards, c.net_online, c.rwkv_distilled
                        ),
                        Err(e) => format!("Vault Curate err: {}", e),
                    };
                    st.snap = collect_telemetry(&st.cfg, st.wrap_cols);
                }
            }
            ACT_COPY_STATS => {
                let paused = st.bridge.user_paused.load(Ordering::Relaxed);
                let txt = format_concise_stats_text(&st.snap.to_concise(paused));
                copy_text_to_clipboard(st.hwnd, &txt);
                st.status = "Copied concise comprehensive stats snapshot to clipboard.".into();
            }
            ACT_OPEN_SAE_LIB => {
                st.tab = 1;
                st.sae_tab.refresh_if_changed();
                sync_chat_edit_for_state(st, false);
                st.status = "Switched to integrated SAE Installs & Updates tab.".into();
            }
            ACT_PRUNE_LOGS => {
                let rep = stackc_ai::deep_docs_facade::deep_log_pruner::prune_all_logs(&st.cfg.workspace, false);
                st.status = stackc_ai::deep_docs_facade::deep_log_pruner::format_log_prune_compact(&rep);
                st.snap = collect_telemetry(&st.cfg, st.wrap_cols);
            }
            ACT_HIDE_TRAY => unsafe {
                sync_chat_edit_for_state(st, false);
                if st.hosted_in_tray {
                    wt::ShowWindow(st.hwnd, wt::SW_HIDE);
                } else {
                    DestroyWindow(st.hwnd);
                }
            },
            ACT_TURN_OFF => {
                st.bridge.shutdown_requested.store(true, Ordering::Relaxed);
                st.status = "Turning off Deep Calc daemon cleanly...".into();
                // SAFETY: `st.hwnd` is our valid top-level window; clean hide/destroy during shutdown.
                unsafe {
                    sync_chat_edit_for_state(st, false);
                    if st.hosted_in_tray {
                        wt::ShowWindow(st.hwnd, wt::SW_HIDE);
                    } else {
                        DestroyWindow(st.hwnd);
                    }
                }
            }
            ACT_DOC_TOP | ACT_DOC_UP | ACT_DOC_DOWN | ACT_DOC_RELOAD | ACT_DOC_COPY => {
                let di = doc_slot_for_tab(st.tab).unwrap_or(0);
                match act {
                    ACT_DOC_TOP => st.doc_scroll[di] = 0,
                    ACT_DOC_UP => st.doc_scroll[di] = st.doc_scroll[di].saturating_sub(5),
                    ACT_DOC_DOWN => st.doc_scroll[di] = st.doc_scroll[di].saturating_add(5),
                    ACT_DOC_RELOAD => {
                        st.snap = collect_telemetry(&st.cfg, st.wrap_cols);
                        st.status = "Reloaded plain-text report from workspace.".into();
                    }
                    ACT_DOC_COPY => {
                        let raw = st.snap.doc_raw[di].clone();
                        if !raw.is_empty() {
                            copy_text_to_clipboard(st.hwnd, &raw);
                            st.status = "Copied plain-text report to clipboard.".into();
                        }
                    }
                    _ => {}
                }
            }
            ACT_DOC_REFRESH_CORR => {
                st.snap = refresh_correspondence_now(&st.cfg, st.wrap_cols);
                st.doc_scroll[3] = 0;
                st.status = "Updated AI correspondence.txt with fresh operational notes & solutions.".into();
            }
            ACT_DOC_OPEN_CORR => {
                let p = correspondence_path(&st.cfg.workspace);
                if !p.is_file() {
                    st.snap = refresh_correspondence_now(&st.cfg, st.wrap_cols);
                }
                let op = wt::to_wide("open");
                let fp = wt::to_wide(&p.to_string_lossy());
                let ret = unsafe { wt::ShellExecuteW(st.hwnd, op.as_ptr(), fp.as_ptr(), null(), null(), 5) };
                st.status = if (ret as usize) > 32 {
                    "Opened correspondence.txt in your default text editor.".into()
                } else {
                    format!("Could not open correspondence.txt (code {}).", ret as usize)
                };
            }
            _ => {}
        }
    }

    fn active_scrollbar(st: &StatsWinState) -> Option<UiScrollbar> {
        if st.tab == 1 && st.sae_tab.scrollbar.active {
            Some(st.sae_tab.scrollbar)
        } else if st.tab == 2 && st.chat_tab.scrollbar.active {
            Some(st.chat_tab.scrollbar)
        } else if st.tab == 6 && st.chores_tab.scrollbar.active {
            Some(st.chores_tab.scrollbar)
        } else if doc_slot_for_tab(st.tab).is_some() && st.doc_sb.active {
            Some(st.doc_sb)
        } else {
            None
        }
    }

    fn apply_scrollbar_drag(st: &mut StatsWinState, my: i32) {
        if let Some(sb) = active_scrollbar(st) {
            let val = sb.scroll_for_mouse_y(my, st.sb_drag_grab_y);
            if st.tab == 1 {
                st.sae_tab.page = val;
            } else if st.tab == 2 {
                st.chat_tab.scroll = val;
            } else if st.tab == 6 {
                st.chores_tab.scroll = val;
            } else if let Some(di) = doc_slot_for_tab(st.tab) {
                st.doc_scroll[di] = val;
            }
        }
    }

    unsafe extern "system" fn stats_wnd_proc(
        hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM,
    ) -> LRESULT {
        let ptr = GetWindowLongPtrW(hwnd, -21) as *mut StatsWinState;
        match msg {
            0x0014 => 1,
            0x0024 => {
                if lparam != 0 {
                    let mmi = lparam as *mut MINMAXINFO;
                    (*mmi).pt_min_track_size = wt::Point { x: 960, y: 660 };
                }
                0
            }
            0x0005 => {
                if !ptr.is_null() && wparam != 1 {
                    let st = &mut *ptr;
                    st.width = ((lparam & 0xFFFF) as i16 as i32).max(960);
                    st.height = (((lparam >> 16) & 0xFFFF) as i16 as i32).max(660);
                    let cols = ((st.width - 76) / 8).clamp(52, 128) as usize;
                    if cols != st.wrap_cols {
                        st.wrap_cols = cols;
                        for di in 0..4 {
                            st.snap.doc_wrapped[di] = wrap_dashboard_doc(&st.snap.doc_raw[di], cols);
                        }
                    }
                    sync_chat_edit_for_state(st, false);
                    InvalidateRect(hwnd, null(), 0);
                }
                0
            }
            0x0111 => {
                if !ptr.is_null() {
                    let st = &mut *ptr;
                    let cmd = (wparam & 0xFFFF) as i32;
                    if handle_chat_tab_action(&mut st.chat_tab, &st.cfg.workspace, cmd) {
                        st.status = st.chat_tab.status_note.clone();
                        InvalidateRect(hwnd, null(), 0);
                    }
                }
                0
            }
            WM_TIMER => {
                if !ptr.is_null() {
                    let st = &mut *ptr;
                    st.tick_count = st.tick_count.wrapping_add(1);
                    let chat_changed = st.chat_tab.poll_pending();
                    let chores_changed = st.chores_tab.sync_chores_rx();
                    if chat_changed {
                        st.status = st.chat_tab.status_note.clone();
                    } else if chores_changed {
                        st.status = st.chores_tab.status_note.clone();
                    }
                    if wt::IsWindowVisible(hwnd) != 0 {
                        if st.tick_count.is_multiple_of(TPS_REFRESH_TICKS) {
                            st.snap = collect_telemetry(&st.cfg, st.wrap_cols);
                        } else {
                            st.snap.unified_net = snapshot_unified_net(&st.cfg.workspace);
                        }
                        if st.tab == 1 && !chat_changed {
                            if st.sae_tab.refresh_if_changed() {
                                InvalidateRect(hwnd, null(), 0);
                            }
                        } else if st.tab == 0
                            || chat_changed
                            || chores_changed
                            || st.chat_tab.voice_speaking
                            || !st.chat_tab.voice_partial.is_empty()
                            || st.tick_count.is_multiple_of(TPS_REFRESH_TICKS)
                        {
                            InvalidateRect(hwnd, null(), 0);
                        }
                    }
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
                    paint_stats_dashboard(st, mem_dc);
                    BitBlt(real_dc, 0, 0, st.width, st.height, mem_dc, 0, 0, 0x00CC_0020);
                    SelectObject(mem_dc, old);
                    wt::DeleteObject(mem_bmp);
                    DeleteDC(mem_dc);
                }
                EndPaint(hwnd, &ps);
                0
            }
            0x020A => {
                if !ptr.is_null() {
                    let st = &mut *ptr;
                    let delta = ((wparam >> 16) & 0xFFFF) as i16;
                    if st.tab == 1 {
                        st.sae_tab.step_page(if delta > 0 { -1 } else { 1 });
                        InvalidateRect(hwnd, null(), 0);
                    } else if st.tab == 2 {
                        let cap = if st.chat_tab.scrollbar.active { st.chat_tab.scrollbar.max_scroll } else { usize::MAX };
                        if delta < 0 {
                            st.chat_tab.scroll = st.chat_tab.scroll.saturating_sub(3);
                        } else if delta > 0 {
                            st.chat_tab.scroll = st.chat_tab.scroll.saturating_add(3).min(cap);
                        }
                        InvalidateRect(hwnd, null(), 0);
                    } else if st.tab == 6 {
                        let cap = if st.chores_tab.scrollbar.active { st.chores_tab.scrollbar.max_scroll } else { usize::MAX };
                        if delta < 0 {
                            st.chores_tab.scroll = st.chores_tab.scroll.saturating_add(57).min(cap);
                        } else if delta > 0 {
                            st.chores_tab.scroll = st.chores_tab.scroll.saturating_sub(57);
                        }
                        InvalidateRect(hwnd, null(), 0);
                    } else if let Some(di) = doc_slot_for_tab(st.tab) {
                        let cap = if st.doc_sb.active { st.doc_sb.max_scroll } else { usize::MAX };
                        if delta < 0 {
                            st.doc_scroll[di] = st.doc_scroll[di].saturating_add(4).min(cap);
                        } else if delta > 0 {
                            st.doc_scroll[di] = st.doc_scroll[di].saturating_sub(4);
                        }
                        InvalidateRect(hwnd, null(), 0);
                    }
                }
                0
            }
            0x0020 => {
                if !ptr.is_null() && ((lparam & 0xFFFF) as u32) == 1 {
                    let st = &*ptr;
                    let cur = if (st.hover_act != 0 || st.hover_sb || st.sb_drag_active) && !st.cur_hand.is_null() {
                        st.cur_hand
                    } else {
                        st.cur_arrow
                    };
                    if !cur.is_null() {
                        SetCursor(cur);
                    }
                    return 1;
                }
                wt::DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            0x0200 => {
                if !ptr.is_null() {
                    let st = &mut *ptr;
                    let mx = (lparam & 0xFFFF) as i16 as i32;
                    let my = ((lparam >> 16) & 0xFFFF) as i16 as i32;
                    if st.sb_drag_active {
                        apply_scrollbar_drag(st, my);
                        InvalidateRect(hwnd, null(), 0);
                        return 0;
                    }
                    let next_sb = active_scrollbar(st).map(|sb| sb.track_hit(mx, my)).unwrap_or(false);
                    let next_hover = st
                        .hits
                        .iter()
                        .rev()
                        .find(|r| mx >= r.x && mx < r.x + r.w && my >= r.y && my < r.y + r.h)
                        .map(|r| r.act)
                        .unwrap_or(0);
                    if next_hover != st.hover_act || next_sb != st.hover_sb {
                        st.hover_act = next_hover;
                        st.hover_sb = next_sb;
                        InvalidateRect(hwnd, null(), 0);
                    }
                }
                0
            }
            0x0100 => {
                if !ptr.is_null() {
                    let st = &mut *ptr;
                    if st.tab != 2 {
                        if (0x31..=0x38).contains(&wparam) {
                            let ti = (wparam - 0x31) as i32;
                            handle_stats_action(st, ACT_TAB_BASE + ti, false);
                            InvalidateRect(hwnd, null(), 0);
                            return 0;
                        }
                        if wparam == 0x74 {
                            st.snap = collect_telemetry(&st.cfg, st.wrap_cols);
                            st.status = "Refreshed live telemetry snapshot.".into();
                            InvalidateRect(hwnd, null(), 0);
                            return 0;
                        }
                        if wparam == 0x1B {
                            handle_stats_action(st, ACT_HIDE_TRAY, false);
                            return 0;
                        }
                    }
                    if st.tab == 1 {
                        let step = st.sae_tab.per_page.max(1) as i32;
                        let changed = match wparam {
                            0x26 => st.sae_tab.step_selection(-1),
                            0x28 => st.sae_tab.step_selection(1),
                            0x21 => st.sae_tab.step_page(-1),
                            0x22 => st.sae_tab.step_page(1),
                            0x0D => st.sae_tab.launch_selected_app(),
                            0x2E => {
                                handle_stats_action(st, ACT_SAE_DELETE, false);
                                true
                            }
                            _ => false,
                        };
                        let _ = step;
                        if changed {
                            st.status = st.sae_tab.status_msg.clone();
                            InvalidateRect(hwnd, null(), 0);
                        }
                    } else if st.tab == 6 {
                        let cap = if st.chores_tab.scrollbar.active { st.chores_tab.scrollbar.max_scroll } else { usize::MAX };
                        match wparam {
                            0x26 => st.chores_tab.scroll = st.chores_tab.scroll.saturating_sub(57),
                            0x28 => st.chores_tab.scroll = st.chores_tab.scroll.saturating_add(57).min(cap),
                            0x21 => st.chores_tab.scroll = st.chores_tab.scroll.saturating_sub(171),
                            0x22 => st.chores_tab.scroll = st.chores_tab.scroll.saturating_add(171).min(cap),
                            0x24 => st.chores_tab.scroll = 0,
                            _ => {}
                        }
                        InvalidateRect(hwnd, null(), 0);
                    } else if let Some(di) = doc_slot_for_tab(st.tab) {
                        match wparam {
                            0x26 => st.doc_scroll[di] = st.doc_scroll[di].saturating_sub(2),
                            0x28 => st.doc_scroll[di] = st.doc_scroll[di].saturating_add(2),
                            0x21 => st.doc_scroll[di] = st.doc_scroll[di].saturating_sub(14),
                            0x22 => st.doc_scroll[di] = st.doc_scroll[di].saturating_add(14),
                            0x24 => st.doc_scroll[di] = 0,
                            _ => {}
                        }
                        InvalidateRect(hwnd, null(), 0);
                    }
                }
                0
            }
            0x0201 | 0x0203 => {
                if !ptr.is_null() {
                    let st = &mut *ptr;
                    let mx = (lparam & 0xFFFF) as i16 as i32;
                    let my = ((lparam >> 16) & 0xFFFF) as i16 as i32;
                    if msg == 0x0201 {
                        if let Some(sb) = active_scrollbar(st) {
                            if sb.track_hit(mx, my) {
                                st.sb_drag_active = true;
                                st.sb_drag_grab_y = if sb.thumb_hit(mx, my) { my - sb.thumb_y } else { sb.thumb_h / 2 };
                                apply_scrollbar_drag(st, my);
                                SetCapture(hwnd);
                                InvalidateRect(hwnd, null(), 0);
                                return 0;
                            }
                        }
                    }
                    if let Some(hit) = st.hits.iter().rev().find(|r| {
                        mx >= r.x && mx < r.x + r.w && my >= r.y && my < r.y + r.h
                    }) {
                        let act = hit.act;
                        handle_stats_action(st, act, msg == 0x0203);
                        InvalidateRect(hwnd, null(), 0);
                    }
                }
                0
            }
            0x0202 | 0x0215 => {
                if !ptr.is_null() && (*ptr).sb_drag_active {
                    (*ptr).sb_drag_active = false;
                    if msg == 0x0202 {
                        ReleaseCapture();
                    }
                    InvalidateRect(hwnd, null(), 0);
                }
                0
            }
            0x0010 => {
                if !ptr.is_null() && (*ptr).hosted_in_tray {
                    (*ptr).chat_tab.shutdown_voice();
                    (*ptr).chat_tab.sync_edit_visibility(false, 0, 0, 120, 28, false);
                    wt::ShowWindow(hwnd, wt::SW_HIDE);
                    return 0;
                }
                DestroyWindow(hwnd);
                0
            }
            0x0002 => {
                wt::KillTimer(hwnd, WM_SYNC_TICK);
                let mut post_quit = true;
                if !ptr.is_null() {
                    let boxed = Box::from_raw(ptr);
                    SetWindowLongPtrW(hwnd, -21, 0);
                    post_quit = !boxed.hosted_in_tray;
                    if boxed.hosted_in_tray {
                        if let Ok(mut g) = stats_slot().lock() {
                            if *g == hwnd as usize {
                                *g = 0;
                            }
                        }
                    }
                    wt::DeleteObject(boxed.font_title);
                    wt::DeleteObject(boxed.font_bold);
                    wt::DeleteObject(boxed.font_small);
                    wt::DeleteObject(boxed.font_mono);
                    if !boxed.win_icon.is_null() {
                        wt::DestroyIcon(boxed.win_icon);
                    }
                }
                if post_quit {
                    wt::PostQuitMessage(0);
                }
                0
            }
            _ => wt::DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    fn apply_dwm_chrome(hwnd: HWND) {
        unsafe {
            let dark: i32 = 1;
            let corner: i32 = 2; // DWMWCP_ROUND
            let border = rgb(44, 68, 108);
            let caption = rgb(14, 21, 38);
            let _ = DwmSetWindowAttribute(hwnd, 20, &dark as *const i32 as *const c_void, 4);
            let _ = DwmSetWindowAttribute(hwnd, 33, &corner as *const i32 as *const c_void, 4);
            let _ = DwmSetWindowAttribute(hwnd, 34, &border as *const u32 as *const c_void, 4);
            let _ = DwmSetWindowAttribute(hwnd, 35, &caption as *const u32 as *const c_void, 4);
        }
    }

    fn create_stats_window(
        cfg: DeepCalcConfig, bridge: DeepCalcUiBridge, hosted_in_tray: bool, hidden: bool,
    ) -> Option<HWND> {
        unsafe {
            let _ = SetProcessDPIAware();
            let hi = wt::GetModuleHandleW(null());
            let cls = wt::to_wide("ScTopRunsDeepCalcStatsWnd");
            let cur = LoadCursorW(null_mut(), 32512usize as *const u16);
            let cur_hand = LoadCursorW(null_mut(), 32649usize as *const u16);
            let win_icon = wt::create_hicon_from_rgba(&generate_snazzy_badge_rgba(
                bridge.state_code.load(Ordering::Relaxed).min(5) as u8,
            ));
            let wc = WNDCLASSEXW {
                cb_size: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0x000B,
                lpfn_wnd_proc: stats_wnd_proc,
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: hi,
                h_icon: null_mut(),
                h_cursor: cur,
                hbr_background: null_mut(),
                lpsz_menu_name: null(),
                lpsz_class_name: cls.as_ptr(),
                h_icon_sm: null_mut(),
            };
            let _ = RegisterClassExW(&wc);
            let wnd_title = wt::to_wide("SC Bot — Deep Calc Command Center, SAE & AI Chat");
            let win_w = 1140;
            let win_h = 760;
            let scr_w = GetSystemMetrics(0).max(win_w);
            let scr_h = GetSystemMetrics(1).max(win_h);
            let wx = ((scr_w - win_w) / 2).max(16);
            let wy = ((scr_h - win_h) / 2).max(12);
            let hwnd = CreateWindowExW(
                0x0000_0100,
                cls.as_ptr(),
                wnd_title.as_ptr(),
                0x00CF_0000,
                wx,
                wy,
                win_w,
                win_h,
                null_mut(),
                null_mut(),
                hi,
                null_mut(),
            );
            if hwnd.is_null() {
                if !win_icon.is_null() {
                    wt::DestroyIcon(win_icon);
                }
                return None;
            }
            apply_dwm_chrome(hwnd);
            if !win_icon.is_null() {
                SendMessageW(hwnd, 0x0080, 0, win_icon as isize);
                SendMessageW(hwnd, 0x0080, 1, win_icon as isize);
            }
            let segoe = wt::to_wide("Segoe UI");
            let mono = wt::to_wide("Consolas");
            let font_title = CreateFontW(-20, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, 5, 0, segoe.as_ptr());
            let font_bold = CreateFontW(-15, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, 5, 0, segoe.as_ptr());
            let font_small = CreateFontW(-14, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, segoe.as_ptr());
            let font_mono = CreateFontW(-14, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, mono.as_ptr());

            let mut rc = RECT::default();
            GetClientRect(hwnd, &mut rc);
            let width = (rc.right - rc.left).max(960);
            let height = (rc.bottom - rc.top).max(660);
            let wrap_cols = ((width - 76) / 8).clamp(52, 128) as usize;
            let snap = collect_telemetry(&cfg, wrap_cols);
            let sae_tab = SaeTabState::new(&cfg.workspace);
            let mut chat_tab = ChatTabState::new(&cfg.workspace);
            chat_tab.ensure_edit_created(hwnd, hi, font_small);
            let chores_tab = ChoresTabState::new(&cfg.workspace);
            let st = Box::new(StatsWinState {
                hwnd,
                hosted_in_tray,
                cfg,
                bridge,
                tab: 0,
                doc_scroll: [0, 0, 0, 0],
                wrap_cols,
                status: "SC Bot Ready \u{2022} Keys [1-8] switch tabs, [F5] refresh, [Esc] hide to tray.".into(),
                hits: Vec::with_capacity(40),
                hover_act: 0,
                hover_sb: false,
                doc_sb: UiScrollbar::default(),
                sb_drag_active: false,
                sb_drag_grab_y: 0,
                cur_arrow: cur,
                cur_hand,
                width,
                height,
                font_title,
                font_bold,
                font_small,
                font_mono,
                win_icon,
                tick_count: 0,
                snap,
                sae_tab,
                chat_tab,
                chores_tab,
            });
            let raw_ptr = Box::into_raw(st);
            SetWindowLongPtrW(hwnd, -21, raw_ptr as isize);
            wt::SetTimer(hwnd, WM_SYNC_TICK, STATS_TICK_MS, null());
            if !hidden {
                wt::ShowWindow(hwnd, wt::SW_SHOWNORMAL);
                UpdateWindow(hwnd);
                wt::SetForegroundWindow(hwnd);
            }
            Some(hwnd)
        }
    }

    pub fn open_or_focus_stats(cfg: DeepCalcConfig, bridge: DeepCalcUiBridge, initial_tab: Option<u8>) {
        let mut slot = match stats_slot().lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let existing = (*slot) as HWND;
        if !existing.is_null() {
            unsafe {
                let ptr = GetWindowLongPtrW(existing, -21) as *mut StatsWinState;
                if !ptr.is_null() {
                    (*ptr).cfg = cfg;
                    (*ptr).bridge = bridge;
                    if let Some(t) = initial_tab {
                        (*ptr).tab = t.min(7);
                        if (*ptr).tab == 1 {
                            (*ptr).sae_tab.refresh_if_changed();
                        } else if (*ptr).tab == 6 {
                            (*ptr).chores_tab.ensure_today();
                        }
                    }
                    sync_chat_edit_for_state(&*ptr, (*ptr).tab == 2);
                    (*ptr).snap = collect_telemetry(&(*ptr).cfg, (*ptr).wrap_cols);
                    let cmd = if wt::IsIconic(existing) != 0 {
                        wt::SW_RESTORE
                    } else {
                        wt::SW_SHOWNORMAL
                    };
                    wt::ShowWindow(existing, cmd);
                    wt::SetForegroundWindow(existing);
                    InvalidateRect(existing, null(), 0);
                    return;
                }
            }
        }
        if let Some(hwnd) = create_stats_window(cfg, bridge, true, false) {
            if let Some(t) = initial_tab {
                unsafe {
                    let ptr = GetWindowLongPtrW(hwnd, -21) as *mut StatsWinState;
                    if !ptr.is_null() {
                        (*ptr).tab = t.min(7);
                        if (*ptr).tab == 1 {
                            (*ptr).sae_tab.refresh_if_changed();
                        } else if (*ptr).tab == 6 {
                            (*ptr).chores_tab.ensure_today();
                        }
                        sync_chat_edit_for_state(&*ptr, (*ptr).tab == 2);
                    }
                }
            }
            *slot = hwnd as usize;
        }
    }

    pub fn refresh_stats_if_visible() {
        let existing = match stats_slot().lock() {
            Ok(g) => (*g) as HWND,
            Err(_) => return,
        };
        if existing.is_null() {
            return;
        }
        unsafe {
            if wt::IsWindowVisible(existing) == 0 {
                return;
            }
            let ptr = GetWindowLongPtrW(existing, -21) as *mut StatsWinState;
            if !ptr.is_null() {
                let prev_tps = (*ptr).snap.lm_tps.clone();
                let mut next_snap = collect_telemetry(&(*ptr).cfg, (*ptr).wrap_cols);
                if next_snap.lm_tps.last_tick_ms.saturating_sub(prev_tps.last_tick_ms) < TPS_REFRESH_MS {
                    next_snap.lm_tps = prev_tps;
                }
                (*ptr).snap = next_snap;
                InvalidateRect(existing, null(), 0);
            }
        }
    }

    pub fn destroy_stats() {
        let existing = {
            let mut slot = match stats_slot().lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let h = (*slot) as HWND;
            *slot = 0;
            h
        };
        if !existing.is_null() {
            // Release mutex BEFORE DestroyWindow so synchronous WM_DESTROY cannot self-deadlock.
            unsafe {
                DestroyWindow(existing);
            }
        }
    }

    pub fn run_standalone_stats(cfg: DeepCalcConfig) -> i32 {
        if create_stats_window(cfg, DeepCalcUiBridge::standalone_bridge(), false, false).is_none() {
            return 1;
        }
        stackc::win_tray_common::run_win32_message_loop()
    }

    pub fn exec_stats_smoke(workspace: &Path) -> Result<(), String> {
        if !verify_stats_ui_assets() {
            return Err("verify_stats_ui_assets failed".into());
        }
        let mut cfg = load_config(None);
        cfg.workspace = workspace.to_path_buf();
        cfg.kb_path = workspace.join("DEEP_CALC_KB.txt");
        let hwnd = create_stats_window(cfg, DeepCalcUiBridge::standalone_bridge(), false, true)
            .ok_or_else(|| "create_stats_window returned null".to_string())?;
        unsafe {
            let ptr = GetWindowLongPtrW(hwnd, -21) as *mut StatsWinState;
            if ptr.is_null() {
                DestroyWindow(hwnd);
                return Err("missing StatsWinState".into());
            }
            let st = &mut *ptr;
            let real_dc = GetDC(hwnd as isize) as HDC;
            if !real_dc.is_null() {
                let mem_dc = CreateCompatibleDC(real_dc);
                let mem_bmp = CreateCompatibleBitmap(real_dc, st.width.max(920), st.height.max(640));
                let old = SelectObject(mem_dc, mem_bmp);
                for t in 0..=6u8 {
                    st.tab = t;
                    paint_stats_dashboard(st, mem_dc);
                }
                SelectObject(mem_dc, old);
                wt::DeleteObject(mem_bmp);
                DeleteDC(mem_dc);
                ReleaseDC(hwnd as isize, real_dc as isize);
            }
            DestroyWindow(hwnd);
        }
        Ok(())
    }
}

#[cfg(windows)]
pub fn open_or_focus_stats_window(
    cfg: DeepCalcConfig,
    bridge: DeepCalcUiBridge,
    initial_tab: Option<u8>,
) {
    win_stats::open_or_focus_stats(cfg, bridge, initial_tab);
}

#[cfg(windows)]
pub fn refresh_stats_window_if_visible() {
    win_stats::refresh_stats_if_visible();
}

#[cfg(windows)]
pub fn destroy_stats_window() {
    win_stats::destroy_stats();
}

#[cfg(windows)]
pub fn run_standalone_stats_dashboard(cfg: DeepCalcConfig) -> i32 {
    win_stats::run_standalone_stats(cfg)
}

#[cfg(windows)]
pub fn run_stats_ui_smoke(workspace: &Path) -> Result<(), String> {
    win_stats::exec_stats_smoke(workspace)
}

#[cfg(not(windows))]
pub fn open_or_focus_stats_window(
    _cfg: DeepCalcConfig,
    _bridge: DeepCalcUiBridge,
    _initial_tab: Option<u8>,
) {
}
#[cfg(not(windows))]
pub fn refresh_stats_window_if_visible() {}
#[cfg(not(windows))]
pub fn destroy_stats_window() {}
#[cfg(not(windows))]
pub fn run_standalone_stats_dashboard(_cfg: DeepCalcConfig) -> i32 {
    1
}
#[cfg(not(windows))]
pub fn run_stats_ui_smoke(_workspace: &Path) -> Result<(), String> {
    if verify_stats_ui_assets() {
        Ok(())
    } else {
        Err("verify failed".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concise_stats_formatter_covers_all_core_metrics() {
        let sample = ConciseStatsSnapshot {
            cycle_id: 42,
            age_secs: 9,
            status: "ACTIVE".into(),
            power_mode: "AC + IDLE TURBO".into(),
            gpu_label: "NVIDIA GeForce RTX 4050 Laptop GPU".into(),
            vram_mb: 6140,
            target_threads: 16,
            logical_cpus: 16,
            duty_pct: 90,
            cpu_pct: 34.0,
            ram_used_pct: 58,
            ram_avail_mb: 13600,
            lm4_steps: 128,
            lm4_infer_us: 19.4,
            lm4_merges_ok: 7,
            lm4_merges_rej: 2,
            lm4_val_loss: 1.421,
            lm4_anchor_loss: 0.884,
            qwen_avg_tps: 28.4,
            rwkv_avg_tps: 64.2,
            inkling_avg_tps: 39.6,
            lm4_avg_tps: 824742.3,
            inkling_model: "inkling-2-mini:iq2".into(),
            inkling_cpu_tag: "P4:0x55|VNNI+GFNI".into(),
            inkling_status: "READY".into(),
            inkling_route_tier: "COOP_INKLING_LOOPED".into(),
            inkling_effort: "high".into(),
            inkling_loop_depth: 3,
            inkling_vram_mb: 5210,
            lm4_loop_us: 14.5,
            lm4_loop_depth: 3,
            ai_data_avg_bps: 42_500.0,
            ai_data_recent_bps: 84_000.0,
            harness_gen: 11,
            harness_fit: 0.912,
            prompt_only: true,
            prompt_calls: 6,
            vault_mb: 184.5,
            vault_net_mb: 12.0,
            vault_shards: 5,
            vault_qwen: 9,
            vault_rwkv: 44,
            rag_indexed: 5,
            rag_queries: 3,
            rag_cull_pct: 97.5,
            neural_notes_count: 14,
            neural_notes_kb: 3.2,
            arch_health: 98,
            arch_open: 0,
            proof_passed: 12,
            proof_total: 12,
            bugs_open: 0,
            bugs_ch: 0,
            root_kb: 1481.2,
            logs_kb: 312.4,
            brains_elo: 1485.0,
            cw_summary: "2+2x32MiB | Glicko 1510".into(),
            ae_week: 2,
            ae_done: 18,
            ae_target: 24,
            ae_gains: 5,
            opt_active: 3,
            opt_total: 4,
            gr_total: 14,
            gr_new: 2,
            rw_enabled: 20,
            rw_total: 20,
            rw_cycles: 42,
            ckpt_phase: 17,
            ckpt_recoveries: 1,
            sota_papers: 12,
            net_state: "READY".into(),
            takeover_ready: false,
            takeover_gates_passed: 2,
            takeover_gates_total: 7,
            takeover_pct: 41.0,
            takeover_streak: 0,
            takeover_trajs: 24,
            takeover_solo_mode: false,
            takeover_blocker: "G1:pending".into(),
            aisat_solves: 12,
            aisat_sat_rate_pct: 75.0,
            aisat_infer_us: 14.2,
            aisat_dpo_pairs: 4,
            cm_episodes: 8,
            cm_lemmas: 5,
            cm_nogoods: 6,
            cm_pruned: 3,
            eg_save_pct: 28.0,
            eg_lemmas: 7,
            nf_elites: 6,
            nf_verified: 12,
            ndb_mb: 18.2,
            ndb_entries: 42,
            ndb_ratio: 2.35,
            em_engrams: 24,
            em_ratio: 2.10,
        };
        let out = format_concise_stats_text(&sample);
        assert!(out.contains("Cycle #42"));
        assert!(out.contains("RTX 4050"));
        assert!(out.contains("4+4x256M O(1) LM: steps=128"));
        assert!(out.contains("Model Speeds (avg tok/s @ 4s): Inkling-2M 39.6 | RWKV-3B 64.2 | 4x256M 824.7k"));
        assert!(out.contains("Inkling 2 Mini: inkling-2-mini:iq2 [P4:0x55|VNNI+GFNI|READY] (VRAM 5210MB) | tier=COOP_INKLING_LOOPED | effort=high (L=3) | LM4 looped=14.5us (L=3/3)"));
        assert!(out.contains("Proof 12/12"));
        assert!(out.contains("AI Net Data (avg @ 0.4s): 42.5 KB/s (now 84.0 KB/s, cap 2 MB/s)"));
        assert!(out.contains("PROMPT-ONLY (6 prompt calls)"));
        assert!(out.contains("4 GiB Vault: 184.5/4096 MB (5 shards, net 12.0 MB) | Inkling 9 -> RWKV 44"));
        assert!(out.contains("Arch 98/100"));
        assert!(out.contains("20/20 streams"));
        assert!(out.contains(&format!("Ckpt Ph 17/{}", CHECKPOINT_TOTAL_PHASES)));
        assert!(verify_stats_ui_assets());
        assert!(!DeepCalcUiBridge::standalone_bridge().shutdown_requested.load(Ordering::Relaxed));
    }
}
