//! stackC HF-LINPACK CPU Benchmark App (`examples/hf_linpack_bench.sae`)
//!
//! Native Win32 Dashboard + CLI CPU Benchmarking Tool combining IEEE-754 `f64` Blocked LU
//! LINPACK (`AVX2 + FMA`, HPL scaled residual check) with `stackC`'s Hyper-Focal 4D Glome `S^3`,
//! `BalTrit64`/`I2_S`/`TL3` Ternary `W1.58A8` GEMV, Poly-Numeral SWAR / AltBT Gray, and SAT Solvers.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::cell::RefCell;
use std::env;
use std::fs;
use std::sync::mpsc::{self, Receiver};
use std::thread;

use stackc::deep_hw::probe_hardware;
use stackc::ecstatica_core::ParallelPool;
use stackc::hf_linpack::{
    bench_hyperfocal_glome_mt, bench_poly_altbt_swar_mt, bench_ternary_w158_mt, format_compact_line,
    format_report_txt, run_classic_linpack_f64, run_full_suite, HfLinpackSuiteReport,
};
use stackc::hyperfocal::write_bmp_rgba;
use stackc::sae::sc_sae_ai_cmd;
#[cfg(windows)]
use stackc::win_gdi_hud::blit_rgba_gdi;
use stackc::win_gdi_hud::{
    draw_text_rgba, fill_rect_rgba, hit_test_hud_button, stroke_rect_rgba, HudButton,
};
use stackc::win_tray_common::{copy_text_to_clipboard, poll_mpsc_slot, UiScrollbar};

const WIN_W: usize = 1280;
const WIN_H: usize = 720;

const ACT_RUN_ALL: u8 = 1;
const ACT_N_512: u8 = 2;
const ACT_N_1024: u8 = 3;
const ACT_N_1536: u8 = 4;
const ACT_ONLY_LP: u8 = 5;
const ACT_ONLY_AI: u8 = 6;
const ACT_ONLY_HFSWAR: u8 = 7;
const ACT_EXPORT: u8 = 8;

const TOOLBAR_BUTTONS: [HudButton; 8] = [
    HudButton { x0: 20, y0: 54, x1: 146, y1: 86, label: "RUN ALL", action: ACT_RUN_ALL },
    HudButton { x0: 158, y0: 54, x1: 256, y1: 86, label: "N=512", action: ACT_N_512 },
    HudButton { x0: 266, y0: 54, x1: 374, y1: 86, label: "N=1024", action: ACT_N_1024 },
    HudButton { x0: 384, y0: 54, x1: 492, y1: 86, label: "N=1536", action: ACT_N_1536 },
    HudButton { x0: 508, y0: 54, x1: 634, y1: 86, label: "LINPACK", action: ACT_ONLY_LP },
    HudButton { x0: 644, y0: 54, x1: 774, y1: 86, label: "W1.58 AI", action: ACT_ONLY_AI },
    HudButton { x0: 784, y0: 54, x1: 924, y1: 86, label: "HF + SWAR", action: ACT_ONLY_HFSWAR },
    HudButton { x0: 940, y0: 54, x1: 1094, y1: 86, label: "EXPORT TXT", action: ACT_EXPORT },
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum BenchJobKind {
    FullSuite,
    LinpackOnly,
    AiOnly,
    HfSwarOnly,
}

struct DashboardApp {
    n_size: usize,
    threads: usize,
    running: bool,
    status_line: String,
    report: Option<HfLinpackSuiteReport>,
    logs: Vec<String>,
    scroll_row: usize,
    last_sb: Option<UiScrollbar>,
    dragging_sb: bool,
    drag_grab_y: i32,
    pending_rx: Option<Receiver<HfLinpackSuiteReport>>,
    rgba: Vec<u8>,
}

impl DashboardApp {
    fn new(n_size: usize, threads: usize) -> Self {
        let hw = probe_hardware(95, 50);
        let initial_logs = vec![
            format!(
                "HOST: {} ({}P/{}E | {}T | ISA={})",
                hw.cpu_brand, hw.physical_cores, hw.e_core_threads, threads, hw.simd_isa
            ),
            format!(
                "MEM : Free {}/{} MB | Power={}",
                hw.ram_avail_mb,
                hw.ram_total_mb,
                if hw.on_ac_power { "AC" } else { "BATTERY" }
            ),
            "READY: Classic LINPACK f64 (AVX2+FMA) + Hyper-Focal S^3 + W1.58A8 + SWAR + SAT".into(),
        ];
        Self {
            n_size,
            threads,
            running: false,
            status_line: "READY".to_string(),
            report: None,
            logs: initial_logs,
            scroll_row: 0,
            last_sb: None,
            dragging_sb: false,
            drag_grab_y: 0,
            pending_rx: None,
            rgba: vec![0u8; WIN_W * WIN_H * 4],
        }
    }

    fn push_report(&mut self, rep: HfLinpackSuiteReport) {
        self.logs.clear();
        for line in format_report_txt(&rep).lines() {
            if !line.trim().is_empty() {
                self.logs.push(line.to_string());
            }
        }
        self.logs.push(format_compact_line(&rep));
        self.status_line = if rep.all_passed {
            format!("VERIFIED PASS | IDX {:.0}", rep.stackc_cpu_index)
        } else {
            "CHECK FAILED".to_string()
        };
        self.scroll_row = 0;
        self.report = Some(rep);
    }

    fn start_async_job(&mut self, kind: BenchJobKind) {
        if self.running {
            return;
        }
        let n = self.n_size;
        let t = self.threads;
        self.running = true;
        self.status_line = match kind {
            BenchJobKind::FullSuite => format!("RUNNING FULL SUITE N={}...", n),
            BenchJobKind::LinpackOnly => format!("RUNNING LINPACK N={}...", n),
            BenchJobKind::AiOnly => "RUNNING W1.58A8 AI...".to_string(),
            BenchJobKind::HfSwarOnly => "RUNNING HF + SWAR...".to_string(),
        };
        let (tx, rx) = mpsc::channel();
        self.pending_rx = Some(rx);
        thread::spawn(move || {
            let pool = ParallelPool::new(Some(t));
            let rep = match kind {
                BenchJobKind::FullSuite => run_full_suite(n, false, &pool),
                BenchJobKind::LinpackOnly => {
                    let mut base = run_full_suite(n.min(256), true, &pool);
                    let lp_1t = run_classic_linpack_f64(n, None);
                    let lp_mt = run_classic_linpack_f64(n, Some(&pool));
                    base.n_size = n;
                    base.scaling_ratio = (lp_mt.gflops / lp_1t.gflops.max(1e-6)).max(0.01);
                    base.cards[0].primary_val = lp_mt.gflops;
                    base.cards[0].elapsed_ms = lp_mt.elapsed_ms;
                    base.cards[0].passed = lp_mt.passed;
                    base.cards[0].secondary = format!(
                        "N={} | {}T | res={:.2e} | err={:.1e}",
                        lp_mt.n, lp_mt.threads, lp_mt.scaled_residual, lp_mt.max_err
                    );
                    base.cards[1].primary_val = lp_1t.gflops;
                    base.cards[1].elapsed_ms = lp_1t.elapsed_ms;
                    base.cards[1].passed = lp_1t.passed;
                    base.cards[1].secondary = format!(
                        "N={} | 1T | scale={:.2}x | res={:.2e}",
                        lp_1t.n, base.scaling_ratio, lp_1t.scaled_residual
                    );
                    base.linpack_1t = lp_1t;
                    base.linpack_mt = lp_mt;
                    base.all_passed = base.cards.iter().all(|c| c.passed);
                    base
                }
                BenchJobKind::AiOnly => {
                    let mut base = run_full_suite(256, true, &pool);
                    base.cards[3] = bench_ternary_w158_mt(false, &pool);
                    base.all_passed = base.cards.iter().all(|c| c.passed);
                    base
                }
                BenchJobKind::HfSwarOnly => {
                    let mut base = run_full_suite(256, true, &pool);
                    base.cards[2] = bench_hyperfocal_glome_mt(false, &pool);
                    base.cards[4] = bench_poly_altbt_swar_mt(false, &pool);
                    base.all_passed = base.cards.iter().all(|c| c.passed);
                    base
                }
            };
            let _ = tx.send(rep);
        });
    }

    fn max_scroll(&self) -> usize {
        let vis_rows = 10usize;
        self.logs.len().saturating_sub(vis_rows)
    }

    fn render_rgba(&mut self) -> &[u8] {
        let w = WIN_W;
        let h = WIN_H;
        // Background
        fill_rect_rgba(&mut self.rgba, w, h, 0, 0, w as i32, h as i32, [10, 14, 24, 255], false);
        // Header banner
        fill_rect_rgba(&mut self.rgba, w, h, 0, 0, w as i32, 46, [17, 24, 39, 255], false);
        fill_rect_rgba(&mut self.rgba, w, h, 0, 45, w as i32, 47, [45, 72, 118, 255], false);
        draw_text_rgba(
            &mut self.rgba, w, h, 20, 15, 2, "STACKC HF-LINPACK CPU BENCHMARK",
            [238, 245, 255, 255], true, false, false,
        );
        let hw_label = if let Some(ref rep) = self.report {
            format!("{}T | N={} | {}", rep.threads, rep.n_size, rep.hw.simd_isa.to_ascii_uppercase())
        } else {
            format!("{}T | N={} | AVX2 FMA", self.threads, self.n_size)
        };
        draw_text_rgba(
            &mut self.rgba, w, h, 430, 16, 2, &trunc_str(&hw_label, 41), [148, 163, 184, 255], true, true, false,
        );
        let pill_col = if self.running {
            [217, 119, 6, 255]
        } else if self.report.as_ref().is_some_and(|r| r.all_passed) {
            [16, 185, 129, 255]
        } else {
            [56, 189, 248, 255]
        };
        fill_rect_rgba(&mut self.rgba, w, h, 940, 10, 1260, 38, pill_col, false);
        draw_text_rgba(
            &mut self.rgba, w, h, 952, 17, 2, &trunc_str(&self.status_line, 25),
            [10, 14, 24, 255], true, true, false,
        );

        // Toolbar buttons
        for b in &TOOLBAR_BUTTONS {
            let active = (b.action == ACT_N_512 && self.n_size == 512)
                || (b.action == ACT_N_1024 && self.n_size == 1024)
                || (b.action == ACT_N_1536 && self.n_size == 1536)
                || (b.action == ACT_RUN_ALL);
            let bg = if b.action == ACT_RUN_ALL {
                [37, 99, 235, 255]
            } else if active {
                [30, 58, 95, 255]
            } else {
                [22, 32, 52, 255]
            };
            let brd = if active { [56, 189, 248, 255] } else { [51, 65, 85, 255] };
            fill_rect_rgba(&mut self.rgba, w, h, b.x0, b.y0, b.x1, b.y1, bg, false);
            stroke_rect_rgba(&mut self.rgba, w, h, b.x0, b.y0, b.x1, b.y1, 1, brd, false);
            draw_text_rgba(
                &mut self.rgba, w, h, b.x0 + 10, b.y0 + 10, 2, b.label, [241, 245, 249, 255], true, true, false,
            );
        }

        // 4 KPI Hero Cards (y = 98..194)
        let kpis: [(&str, String, String, [u8; 4]); 4] = if let Some(ref rep) = self.report {
            [
                (
                    "LINPACK MT (F64)",
                    format!("{:.2} GF", rep.linpack_mt.gflops),
                    format!("{}T | RES {:.1E}", rep.threads, rep.linpack_mt.scaled_residual),
                    [244, 114, 182, 255],
                ),
                (
                    "LINPACK 1T + SCALE",
                    format!("{:.2} GF", rep.linpack_1t.gflops),
                    format!("SCALING {:.2}X (N={})", rep.scaling_ratio, rep.n_size),
                    [251, 146, 60, 255],
                ),
                (
                    "W1.58A8 AI GEMV",
                    format!("{:.0} GOPS", rep.cards[3].primary_val),
                    trunc_str(&rep.cards[3].secondary, 22),
                    [52, 211, 153, 255],
                ),
                (
                    "STACKC CPU INDEX",
                    format!("{:.1}", rep.stackc_cpu_index),
                    format!("TIME {:.0}MS | PASS={}", rep.total_ms, rep.all_passed),
                    [56, 189, 248, 255],
                ),
            ]
        } else {
            [
                ("LINPACK MT (F64)", "---".into(), "WAITING FOR RUN".into(), [244, 114, 182, 255]),
                ("LINPACK 1T + SCALE", "---".into(), "WAITING FOR RUN".into(), [251, 146, 60, 255]),
                ("W1.58A8 AI GEMV", "---".into(), "BALTRIT64 / TL3 / I2S".into(), [52, 211, 153, 255]),
                ("STACKC CPU INDEX", "---".into(), "PRESS RUN ALL".into(), [56, 189, 248, 255]),
            ]
        };
        for (i, (title, val, sub, acc)) in kpis.iter().enumerate() {
            let x0 = 20 + (i as i32) * 314;
            let x1 = x0 + 300;
            fill_rect_rgba(&mut self.rgba, w, h, x0, 98, x1, 194, [18, 26, 44, 255], false);
            fill_rect_rgba(&mut self.rgba, w, h, x0, 98, x1, 102, *acc, false);
            stroke_rect_rgba(&mut self.rgba, w, h, x0, 98, x1, 194, 1, [42, 58, 88, 255], false);
            draw_text_rgba(&mut self.rgba, w, h, x0 + 12, 110, 2, title, [148, 163, 184, 255], true, true, false);
            draw_text_rgba(&mut self.rgba, w, h, x0 + 12, 134, 3, val, [248, 250, 252, 255], true, true, false);
            draw_text_rgba(&mut self.rgba, w, h, x0 + 12, 170, 2, sub, *acc, true, true, false);
        }

        // Kernel Throughput Bar Panel (y = 206..496)
        fill_rect_rgba(&mut self.rgba, w, h, 20, 206, 1260, 496, [15, 22, 38, 255], false);
        stroke_rect_rgba(&mut self.rgba, w, h, 20, 206, 1260, 496, 1, [42, 58, 88, 255], false);
        draw_text_rgba(
            &mut self.rgba, w, h, 34, 216, 2, "CPU BENCHMARK PILLARS (THROUGHPUT & VERIFICATION)",
            [203, 213, 225, 255], true, true, false,
        );
        if let Some(ref rep) = self.report {
            let scales = [100.0_f64, 40.0, 120.0, 300.0, 25.0, 2000.0, 160.0];
            for (idx, c) in rep.cards.iter().enumerate() {
                let ry = 240 + (idx as i32) * 36;
                fill_rect_rgba(&mut self.rgba, w, h, 34, ry, 1246, ry + 30, [21, 30, 50, 255], false);
                draw_text_rgba(
                    &mut self.rgba, w, h, 44, ry + 8, 2, &trunc_str(c.title, 30),
                    [226, 232, 240, 255], true, true, false,
                );
                let norm = (c.primary_val / (*scales.get(idx).unwrap_or(&100.0)).max(1.0)).clamp(0.06, 1.0);
                let bx0 = 414;
                let bw = 240;
                fill_rect_rgba(&mut self.rgba, w, h, bx0, ry + 6, bx0 + bw, ry + 24, [12, 18, 30, 255], false);
                let bfill = bx0 + ((bw as f64) * norm) as i32;
                fill_rect_rgba(&mut self.rgba, w, h, bx0, ry + 6, bfill, ry + 24, c.accent, false);

                let vtxt = format!("{:.2} {}", c.primary_val, c.primary_unit);
                draw_text_rgba(&mut self.rgba, w, h, 666, ry + 8, 2, &trunc_str(&vtxt, 15), [248, 250, 252, 255], true, true, false);
                let stxt = trunc_str(&c.secondary, 26);
                draw_text_rgba(&mut self.rgba, w, h, 862, ry + 8, 2, &stxt, [148, 163, 184, 255], true, true, false);
                let badge_col = if c.passed { [16, 185, 129, 255] } else { [239, 68, 68, 255] };
                fill_rect_rgba(&mut self.rgba, w, h, 1184, ry + 4, 1242, ry + 26, badge_col, false);
                draw_text_rgba(
                    &mut self.rgba, w, h, 1190, ry + 8, 2, if c.passed { "PASS" } else { "FAIL" },
                    [10, 14, 24, 255], true, true, false,
                );
            }
        }

        // Scrollable Verification Log Panel (y = 508..704)
        fill_rect_rgba(&mut self.rgba, w, h, 20, 508, 1260, 704, [13, 19, 32, 255], false);
        stroke_rect_rgba(&mut self.rgba, w, h, 20, 508, 1260, 704, 1, [42, 58, 88, 255], false);
        draw_text_rgba(
            &mut self.rgba, w, h, 34, 516, 2, "VERIFICATION LOG & HPL RESIDUAL TRACE (MOUSE WHEEL / SCROLLBAR)",
            [148, 163, 184, 255], true, true, false,
        );
        let vis_rows = 8usize;
        let max_sc = self.logs.len().saturating_sub(vis_rows);
        if self.scroll_row > max_sc {
            self.scroll_row = max_sc;
        }
        for r in 0..vis_rows {
            if let Some(line) = self.logs.get(self.scroll_row + r) {
                let ly = 540 + (r as i32) * 19;
                let col = if line.contains("PASS") {
                    [110, 231, 183, 255]
                } else if line.contains("FAIL") {
                    [252, 165, 165, 255]
                } else {
                    [203, 213, 225, 255]
                };
                draw_text_rgba(&mut self.rgba, w, h, 34, ly, 2, &trunc_str(line, 98), col, false, true, false);
            }
        }
        let sb = UiScrollbar::compute(1238, 536, 12, 158, self.logs.len(), vis_rows, self.scroll_row, false);
        if sb.active {
            fill_rect_rgba(&mut self.rgba, w, h, sb.track_x, sb.track_y, sb.track_x + sb.track_w, sb.track_y + sb.track_h, [20, 29, 48, 255], false);
            let thumb_col = if self.dragging_sb { [125, 224, 255, 255] } else { [56, 189, 248, 255] };
            fill_rect_rgba(
                &mut self.rgba, w, h, sb.track_x + 1, sb.thumb_y,
                sb.track_x + sb.track_w - 1, sb.thumb_y + sb.thumb_h, thumb_col, false,
            );
        }
        self.last_sb = Some(sb);
        &self.rgba
    }
}

fn trunc_str(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for ch in s.chars().take(max_chars) {
        out.push(ch);
    }
    out
}

fn export_report(app: &mut DashboardApp) -> Option<String> {
    let rep = app.report.as_ref()?;
    let txt = format_report_txt(rep);
    match fs::write("HF_LINPACK_REPORT.txt", &txt) {
        Ok(()) => Some(txt),
        Err(err) => {
            app.logs.push(format!("EXPORT FAILED: {}", err));
            app.status_line = "EXPORT WRITE ERROR".to_string();
            None
        }
    }
}

#[cfg(windows)]
mod win_gui {
    use super::*;
    use stackc::ide_win32::{
        to_wide, BeginPaint, CreateWindowExW, DefWindowProcW, DispatchMessageW, EndPaint,
        GetClientRect, GetMessageW, GetModuleHandleW, InvalidateRect, KillTimer, LoadCursorW,
        PostQuitMessage, RegisterClassExW, SetTimer, ShowWindow, TranslateMessage, HWND, IDC_ARROW,
        LPARAM, LRESULT, MSG, PAINTSTRUCT, RECT, WNDCLASSEXW, WPARAM,
    };

    const WM_DESTROY: u32 = 0x0002;
    const WM_PAINT: u32 = 0x000F;
    const WM_TIMER: u32 = 0x0113;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_LBUTTONUP: u32 = 0x0202;
    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_MOUSEWHEEL: u32 = 0x020A;
    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const SW_SHOW: i32 = 5;

    thread_local! {
        static APP_STATE: RefCell<Option<DashboardApp>> = const { RefCell::new(None) };
    }

    fn client_to_virtual(hwnd: HWND, lx: i32, ly: i32) -> (i32, i32) {
        let mut r = RECT::default();
        // SAFETY: Valid Win32 HWND.
        unsafe { GetClientRect(hwnd, &mut r); }
        let cw = (r.right - r.left).max(1);
        let ch = (r.bottom - r.top).max(1);
        ((lx * (WIN_W as i32)) / cw, (ly * (WIN_H as i32)) / ch)
    }

    fn map_client_xy(lparam: LPARAM) -> (i32, i32) {
        let lx = (lparam & 0xFFFF) as i16 as i32;
        let ly = ((lparam >> 16) & 0xFFFF) as i16 as i32;
        (lx, ly)
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        match msg {
            WM_TIMER => {
                let mut changed = false;
                APP_STATE.with(|cell| {
                    if let Some(ref mut app) = *cell.borrow_mut() {
                        if let Some(rep) = poll_mpsc_slot(&mut app.pending_rx) {
                            app.running = false;
                            app.push_report(rep);
                            changed = true;
                        }
                    }
                });
                if changed {
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
                0
            }
            WM_PAINT => {
                let mut ps = std::mem::zeroed::<PAINTSTRUCT>();
                let _hdc = BeginPaint(hwnd, &mut ps);
                APP_STATE.with(|cell| {
                    if let Some(ref mut app) = *cell.borrow_mut() {
                        let px = app.render_rgba();
                        blit_rgba_gdi(hwnd as isize, WIN_W, WIN_H, px);
                    }
                });
                EndPaint(hwnd, &ps);
                0
            }
            WM_LBUTTONDOWN => {
                let (cx, cy) = map_client_xy(lparam);
                let mut r = RECT::default();
                GetClientRect(hwnd, &mut r);
                let cw = (r.right - r.left).max(1);
                let ch = (r.bottom - r.top).max(1);
                let (vx, vy) = client_to_virtual(hwnd, cx, cy);
                let act = hit_test_hud_button(&TOOLBAR_BUTTONS, cx, cy, cw, ch);
                let mut exported_txt: Option<String> = None;
                APP_STATE.with(|cell| {
                    if let Some(ref mut app) = *cell.borrow_mut() {
                        if let Some(sb) = app.last_sb {
                            if sb.thumb_hit(vx, vy) {
                                app.dragging_sb = true;
                                app.drag_grab_y = vy - sb.thumb_y;
                                return;
                            } else if sb.track_hit(vx, vy) {
                                app.scroll_row = sb.scroll_for_mouse_y(vy, sb.thumb_h / 2);
                                return;
                            }
                        }
                        if let Some(a) = act {
                            match a {
                                ACT_RUN_ALL => app.start_async_job(BenchJobKind::FullSuite),
                                ACT_N_512 => {
                                    app.n_size = 512;
                                    app.start_async_job(BenchJobKind::FullSuite);
                                }
                                ACT_N_1024 => {
                                    app.n_size = 1024;
                                    app.start_async_job(BenchJobKind::FullSuite);
                                }
                                ACT_N_1536 => {
                                    app.n_size = 1536;
                                    app.start_async_job(BenchJobKind::FullSuite);
                                }
                                ACT_ONLY_LP => app.start_async_job(BenchJobKind::LinpackOnly),
                                ACT_ONLY_AI => app.start_async_job(BenchJobKind::AiOnly),
                                ACT_ONLY_HFSWAR => app.start_async_job(BenchJobKind::HfSwarOnly),
                                ACT_EXPORT => {
                                    if let Some(txt) = export_report(app) {
                                        app.status_line = "EXPORTED HF_LINPACK_REPORT.txt".into();
                                        exported_txt = Some(txt);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                });
                if let Some(txt) = exported_txt {
                    copy_text_to_clipboard(hwnd as *mut std::ffi::c_void, &txt);
                }
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_MOUSEMOVE => {
                let (cx, cy) = map_client_xy(lparam);
                let (_vx, vy) = client_to_virtual(hwnd, cx, cy);
                let mut need_redraw = false;
                APP_STATE.with(|cell| {
                    if let Some(ref mut app) = *cell.borrow_mut() {
                        if app.dragging_sb {
                            if let Some(sb) = app.last_sb {
                                app.scroll_row = sb.scroll_for_mouse_y(vy, app.drag_grab_y);
                                need_redraw = true;
                            }
                        }
                    }
                });
                if need_redraw {
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
                0
            }
            WM_LBUTTONUP => {
                APP_STATE.with(|cell| {
                    if let Some(ref mut app) = *cell.borrow_mut() {
                        app.dragging_sb = false;
                    }
                });
                0
            }
            WM_MOUSEWHEEL => {
                let delta = ((wparam >> 16) & 0xFFFF) as u16 as i16;
                APP_STATE.with(|cell| {
                    if let Some(ref mut app) = *cell.borrow_mut() {
                        let max_s = app.logs.len().saturating_sub(8);
                        if delta > 0 {
                            app.scroll_row = app.scroll_row.saturating_sub(2);
                        } else if delta < 0 {
                            app.scroll_row = (app.scroll_row + 2).min(max_s);
                        }
                    }
                });
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_DESTROY => {
                KillTimer(hwnd, 1);
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    pub fn run_gui(n_size: usize, threads: usize) {
        let mut app = DashboardApp::new(n_size, threads);
        app.start_async_job(BenchJobKind::FullSuite);
        APP_STATE.with(|cell| *cell.borrow_mut() = Some(app));

        // SAFETY: Standard Win32 window creation using `ide_win32` bindings.
        unsafe {
            let hinst = GetModuleHandleW(std::ptr::null());
            let cls = to_wide("HfLinpackBenchCls");
            let title = to_wide("stackC HF-LINPACK CPU Benchmark");
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0x0003,
                lpfnWndProc: wnd_proc,
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: std::ptr::null_mut(),
                hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
                hbrBackground: std::ptr::null_mut(),
                lpszMenuName: std::ptr::null(),
                lpszClassName: cls.as_ptr(),
                hIconSm: std::ptr::null_mut(),
            };
            RegisterClassExW(&wc);
            let hwnd = CreateWindowExW(
                0,
                cls.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                60,
                40,
                WIN_W as i32 + 16,
                WIN_H as i32 + 39,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinst,
                std::ptr::null_mut(),
            );
            if !hwnd.is_null() {
                ShowWindow(hwnd, SW_SHOW);
                SetTimer(hwnd, 1, 80, std::ptr::null());
                let mut msg = MSG::default();
                while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
        }
    }
}

fn parse_size_arg(args: &[String], default_n: usize) -> usize {
    for a in args {
        if let Some(v) = a.strip_prefix("--size=") {
            if let Ok(n) = v.parse::<usize>() {
                return n.clamp(64, 3072);
            }
        }
    }
    default_n
}

fn parse_threads_arg(args: &[String]) -> Option<usize> {
    for a in args {
        if let Some(v) = a.strip_prefix("--threads=") {
            if let Ok(t) = v.parse::<usize>() {
                return Some(t.clamp(1, 64));
            }
        }
    }
    None
}

fn exec_linpack_cli_probe(with_hud: bool) -> i32 {
    let n = if with_hud { 192 } else { 128 };
    let pool = ParallelPool::new(Some(4));
    let rep = run_full_suite(n, true, &pool);
    if !with_hud {
        println!("{}", format_compact_line(&rep));
        return if rep.all_passed { 0 } else { 1 };
    }
    let mut app = DashboardApp::new(n, pool.thread_count());
    app.push_report(rep.clone());
    let non_zero = app.render_rgba().iter().any(|&b| b > 16);
    let btn_hit = stackc::win_gdi_hud::hit_test_hud_button(&TOOLBAR_BUTTONS, 60, 70, 1280, 720);
    println!(
        "HF_LINPACK_UI_TEST_OK|pass={}|cards={}|btn_hit={:?}|sb_active={}|px_ok={}",
        rep.all_passed,
        rep.cards.len(),
        btn_hit,
        app.last_sb.map(|s| s.active).unwrap_or(false),
        non_zero
    );
    if rep.all_passed && non_zero && btn_hit == Some(ACT_RUN_ALL) { 0 } else { 1 }
}

fn main() -> std::process::ExitCode {
    let args: Vec<String> = env::args().collect();
    let n_size = parse_size_arg(&args, 768);
    let req_t = parse_threads_arg(&args);
    let ai_cmd = sc_sae_ai_cmd();

    if !ai_cmd.is_empty() {
        let code = match ai_cmd.as_str() {
            "status" | "inspect" => {
                let hw = probe_hardware(95, 50);
                println!(
                    "HF_LINPACK_STATUS|ok=true|cpu={}|threads={}|isa={}",
                    hw.cpu_brand, hw.logical_cpus, hw.simd_isa
                );
                0
            }
            "smoke" => exec_linpack_cli_probe(false),
            "ui_test" => exec_linpack_cli_probe(true),
            "bench" => {
                let pool = ParallelPool::new(req_t);
                let rep = run_full_suite(n_size, false, &pool);
                println!("{}", format_compact_line(&rep));
                if rep.all_passed { 0 } else { 1 }
            }
            _ => exec_linpack_cli_probe(false),
        };
        return std::process::ExitCode::from(code as u8);
    }

    if args.iter().any(|a| a == "--smoke") {
        return std::process::ExitCode::from(exec_linpack_cli_probe(false) as u8);
    }
    if args.iter().any(|a| a == "--bench") {
        let quick = args.iter().any(|a| a == "--quick");
        let pool = ParallelPool::new(req_t);
        let rep = run_full_suite(n_size, quick, &pool);
        print!("{}", format_report_txt(&rep));
        println!("{}", format_compact_line(&rep));
        return std::process::ExitCode::from(if rep.all_passed { 0 } else { 1 });
    }
    let bmp_opt = args.iter().enumerate().find_map(|(idx, a)| {
        if let Some(p) = a.strip_prefix("--render-bmp=") {
            Some(p.to_string())
        } else if a == "--render-bmp" {
            Some(args.get(idx + 1).cloned().unwrap_or_else(|| "hf_linpack_ui.bmp".to_string()))
        } else {
            None
        }
    });
    if let Some(out_path) = bmp_opt {
        let pool = ParallelPool::new(req_t);
        let rep = run_full_suite(n_size, false, &pool);
        let mut app = DashboardApp::new(n_size, pool.thread_count());
        app.push_report(rep.clone());
        let px = app.render_rgba();
        if let Err(e) = write_bmp_rgba(&out_path, WIN_W, WIN_H, px, true) {
            eprintln!("render-bmp error: {}", e);
            return std::process::ExitCode::from(1);
        }
        println!("RENDER_BMP_OK|{}|{}", out_path, format_compact_line(&rep));
        return std::process::ExitCode::SUCCESS;
    }

    #[cfg(windows)]
    {
        let eff_t = req_t.unwrap_or_else(|| probe_hardware(95, 50).logical_cpus.max(1));
        win_gui::run_gui(512, eff_t);
    }
    #[cfg(not(windows))]
    {
        let pool = ParallelPool::new(req_t);
        let rep = run_full_suite(n_size, false, &pool);
        print!("{}", format_report_txt(&rep));
    }
    std::process::ExitCode::SUCCESS
}
