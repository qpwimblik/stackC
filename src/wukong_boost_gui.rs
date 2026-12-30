//! WukongBoost v2.3.0 — Lightweight Console-Free Per-Monitor DPI v2 Win32 Dashboard.
//!
//! Zero external crates, zero `LoadLibrary` leaks, `WM_COMMAND` `BN_CLICKED` filtered,
//! full `WM_DPICHANGED` child re-layout, cached host audit, GPU/Display cycling,
//! CRLF-normalized 512 KiB log, clean `CoUninitialize`.
//! `fan_out = 4`: `crate::ide_win32`, `crate::wukong_boost_core`,
//! `crate::wukong_boost_opt`, `crate::wukong_boost_runtime`.

#[cfg(windows)]
mod win_gui {
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};
    use std::sync::Mutex;

    use crate::ide_win32::{to_wide, UpdateWindow, HWND, LPARAM, LRESULT, MSG, WNDCLASSEXW, WPARAM};
    use crate::wukong_boost_core::{
        default_wukong_boost_data_dir, format_scrubbed_diagnostic_report, format_wukong_audit,
        format_wukong_plan, probe_wukong_host_with_options, set_windows_high_perf_gpu_pref,
        solve_wukong_boost_plan_for, WukongBoostMode, WukongHostAudit, WukongUpscaler,
        WUKONG_BOOST_VERSION,
    };
    use crate::wukong_boost_opt::{
        apply_wb_nvapi_drs_isolated, apply_wukong_boost_to_dir, format_wukong_profile_diff,
        guard_wukong_boost_config, repair_wukong_shader_cache, restore_wukong_configs,
        run_d3d11_roofline_bench, run_wukong_doctor, verify_wb_s3_clarity_d3d11,
    };
    use crate::wukong_boost_runtime::{
        audit_wukong_storage_efficiency, enable_per_monitor_dpi_v2,
        export_wukong_defender_script, format_wukong_storage_audit, govern_wukong_once,
        is_wukong_running, launch_wukong_boosted, prewarm_wukong_caches,
    };

    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_CHILD: u32 = 0x4000_0000;
    const WS_BORDER: u32 = 0x0080_0000;
    const WS_VSCROLL: u32 = 0x0020_0000;
    const ES_MULTILINE: u32 = 0x0004;
    const ES_AUTOVSCROLL: u32 = 0x0040;
    const ES_READONLY: u32 = 0x0800;
    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_DPICHANGED: u32 = 0x02E0;
    const WM_COMMAND: u32 = 0x0111;
    const SPI_GETWORKAREA: u32 = 0x0030;
    const WM_SETFONT: u32 = 0x0030;
    const EM_SETLIMITTEXT: u32 = 0x00C5;
    const BN_CLICKED: usize = 0;
    const CW_USEDEFAULT: i32 = 0x8000_0000u32 as i32;

    const ID_MODE_AUTO: usize = 101;
    const ID_MODE_1TF: usize = 102;
    const ID_MODE_2TF: usize = 103;
    const ID_MODE_BAL: usize = 104;
    const ID_MODE_QUAL: usize = 105;
    const ID_MODE_4K30: usize = 106;

    const ID_APPLY: usize = 201;
    const ID_AUDIT: usize = 202;
    const ID_PREWARM: usize = 203;
    const ID_LAUNCH: usize = 204;
    const ID_GUARD: usize = 205;
    const ID_GOVERN: usize = 206;
    const ID_STORAGE: usize = 207;
    const ID_DEFENDER: usize = 208;
    const ID_RESTORE: usize = 209;
    const ID_ROOFLINE: usize = 210;
    const ID_DGPU: usize = 211;
    const ID_DOCTOR: usize = 212;
    const ID_DIFF: usize = 213;
    const ID_CACHE_REP: usize = 214;
    const ID_NV_DRS: usize = 215;
    const ID_REPORT: usize = 216;
    const ID_LIVE_VER: usize = 217;
    const ID_UPSCALER: usize = 218;
    const ID_GPU_SEL: usize = 219;
    const ID_DISP_SEL: usize = 220;
    const ID_LOG: usize = 300;
    const ID_MODE_LBL: usize = 301;

    /// Logical 96-DPI layout table for all fixed child controls (re-applied on `WM_DPICHANGED`).
    const WB_LAYOUT: &[(usize, i32, i32, i32, i32)] = &[
        (ID_MODE_LBL,  14,  12, 880, 20),
        (ID_MODE_AUTO, 14,  36, 140, 26),
        (ID_MODE_1TF, 162,  36, 140, 26),
        (ID_MODE_2TF, 310,  36, 140, 26),
        (ID_MODE_BAL, 458,  36, 140, 26),
        (ID_MODE_QUAL,606,  36, 140, 26),
        (ID_MODE_4K30,754,  36, 140, 26),
        (ID_APPLY,     14,  70, 288, 26),
        (ID_ROOFLINE, 310,  70, 140, 26),
        (ID_DOCTOR,   458,  70, 140, 26),
        (ID_DIFF,     606,  70, 140, 26),
        (ID_LAUNCH,   754,  70, 140, 26),
        (ID_AUDIT,     14, 104, 140, 26),
        (ID_PREWARM,  162, 104, 140, 26),
        (ID_GUARD,    310, 104, 140, 26),
        (ID_DGPU,     458, 104, 140, 26),
        (ID_NV_DRS,   606, 104, 140, 26),
        (ID_LIVE_VER, 754, 104, 140, 26),
        (ID_GOVERN,    14, 138, 170, 26),
        (ID_STORAGE,  192, 138, 170, 26),
        (ID_CACHE_REP,370, 138, 170, 26),
        (ID_DEFENDER, 548, 138, 170, 26),
        (ID_REPORT,   726, 138, 168, 26),
        (ID_RESTORE,   14, 172, 320, 26),
        (ID_GPU_SEL,  342, 172, 192, 26),
        (ID_DISP_SEL, 542, 172, 192, 26),
        (ID_UPSCALER, 742, 172, 152, 26),
    ];

    #[repr(C)]
    #[derive(Default)]
    struct WbRect { left: i32, top: i32, right: i32, bottom: i32 }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
        fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
        fn FreeConsole() -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassExW(wc: *const WNDCLASSEXW) -> u16;
        fn CreateWindowExW(
            ex: u32, cls: *const u16, name: *const u16, style: u32,
            x: i32, y: i32, w: i32, h: i32, parent: HWND, menu: *mut c_void,
            inst: *mut c_void, param: *mut c_void,
        ) -> HWND;
        fn DefWindowProcW(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT;
        fn GetMessageW(msg: *mut MSG, hwnd: HWND, min: u32, max: u32) -> i32;
        fn TranslateMessage(msg: *const MSG) -> i32;
        fn DispatchMessageW(msg: *const MSG) -> LRESULT;
        fn PostQuitMessage(code: i32);
        fn SetWindowTextW(hwnd: HWND, text: *const u16) -> i32;
        fn SendMessageW(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT;
        fn MoveWindow(hwnd: HWND, x: i32, y: i32, w: i32, h: i32, repaint: i32) -> i32;
        fn GetDlgItem(hwnd: HWND, id: i32) -> HWND;
        fn LoadCursorW(inst: *mut c_void, name: *const u16) -> *mut c_void;
        fn LoadImageW(inst: *mut c_void, name: *const u16, ty: u32, cx: i32, cy: i32, load: u32) -> *mut c_void;
        fn DestroyIcon(hIcon: *mut c_void) -> i32;
        fn GetSystemMetrics(idx: i32) -> i32;
        fn SystemParametersInfoW(action: u32, param: u32, pv: *mut c_void, winini: u32) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateFontW(
            h: i32, w: i32, esc: i32, ori: i32, wt: i32, it: u32, ul: u32, st: u32,
            cs: u32, op: u32, cp: u32, q: u32, pf: u32, face: *const u16,
        ) -> *mut c_void;
        fn DeleteObject(obj: *mut c_void) -> i32;
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(reserved: *mut c_void, coinit: u32) -> i32;
        fn CoUninitialize();
    }

    static H_MAIN: AtomicUsize = AtomicUsize::new(0);
    static H_ICON: AtomicUsize = AtomicUsize::new(0);
    static H_LOG: AtomicUsize = AtomicUsize::new(0);
    static H_MODE_LBL: AtomicUsize = AtomicUsize::new(0);
    static H_UP_BTN: AtomicUsize = AtomicUsize::new(0);
    static H_GPU_BTN: AtomicUsize = AtomicUsize::new(0);
    static H_DISP_BTN: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_UI: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_MONO: AtomicUsize = AtomicUsize::new(0);
    static CUR_DPI: AtomicUsize = AtomicUsize::new(96);
    static CUR_MODE: AtomicUsize = AtomicUsize::new(0);
    static CUR_UPSCALER: AtomicUsize = AtomicUsize::new(0);
    static CUR_GPU_IDX: AtomicIsize = AtomicIsize::new(-1);
    static CUR_DISP_IDX: AtomicIsize = AtomicIsize::new(-1);
    static AUDIT_CACHE: Mutex<Option<WukongHostAudit>> = Mutex::new(None);

    fn wb_get_audit(force_refresh: bool) -> WukongHostAudit {
        if !force_refresh {
            if let Ok(guard) = AUDIT_CACHE.lock() {
                if let Some(a) = guard.as_ref() {
                    return a.clone();
                }
            }
        }
        let g = CUR_GPU_IDX.load(Ordering::Relaxed);
        let d = CUR_DISP_IDX.load(Ordering::Relaxed);
        let gpu_opt = if g >= 0 { Some(g as u32) } else { None };
        let disp_opt = if d >= 0 { Some(d as u32) } else { None };
        let fresh = probe_wukong_host_with_options(gpu_opt, disp_opt, false);
        if let Ok(mut guard) = AUDIT_CACHE.lock() {
            *guard = Some(fresh.clone());
        }
        fresh
    }

    fn wb_short_gpu_label(a: &WukongHostAudit) -> String {
        let sel = CUR_GPU_IDX.load(Ordering::Relaxed);
        if sel < 0 {
            return "GPU: Auto".to_string();
        }
        let name = a.all_gpus.iter().find(|g| g.index == sel as u32)
            .map(|g| g.name.as_str())
            .unwrap_or(a.gpu_name.as_str());
        let cleaned = name
            .replace("NVIDIA GeForce ", "")
            .replace("AMD Radeon ", "")
            .replace("Intel(R) ", "")
            .replace(" Laptop GPU", "");
        let short: String = cleaned.chars().take(16).collect();
        format!("GPU: [{sel}] {short}")
    }

    fn wb_short_disp_label(a: &WukongHostAudit) -> String {
        let sel = CUR_DISP_IDX.load(Ordering::Relaxed);
        if sel < 0 {
            return "Disp: Auto".to_string();
        }
        if let Some(d) = a.all_displays.iter().find(|o| o.index == sel as u32) {
            let hdr = if d.hdr10_active { " HDR" } else { "" };
            format!("Disp: [{sel}] {}x{}@{:.0}{hdr}", d.width, d.height, d.exact_hz)
        } else {
            format!("Disp: [{sel}] {}x{}", a.display_w, a.display_h)
        }
    }

    unsafe fn wb_update_selector_btns(a: &WukongHostAudit) {
        let hg = H_GPU_BTN.load(Ordering::Relaxed) as HWND;
        if !hg.is_null() {
            SetWindowTextW(hg, to_wide(&wb_short_gpu_label(a)).as_ptr());
        }
        let hd = H_DISP_BTN.load(Ordering::Relaxed) as HWND;
        if !hd.is_null() {
            SetWindowTextW(hd, to_wide(&wb_short_disp_label(a)).as_ptr());
        }
    }

    unsafe fn wb_relayout_dpi(hwnd: HWND, dpi: i32) {
        let old_ui = H_FONT_UI.load(Ordering::Relaxed) as *mut c_void;
        let old_mono = H_FONT_MONO.load(Ordering::Relaxed) as *mut c_void;
        let new_ui = CreateFontW(-wb_sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
        let new_mono = CreateFontW(-wb_sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
        let use_ui = if !new_ui.is_null() { new_ui } else { old_ui };
        let use_mono = if !new_mono.is_null() { new_mono } else { old_mono };
        for &(id, x, y, w, h) in WB_LAYOUT {
            let hc = GetDlgItem(hwnd, id as i32);
            if !hc.is_null() {
                MoveWindow(hc, wb_sc(x, dpi), wb_sc(y, dpi), wb_sc(w, dpi), wb_sc(h, dpi), 1);
                if !use_ui.is_null() { SendMessageW(hc, WM_SETFONT, use_ui as usize, 1); }
            }
        }
        let hlog = H_LOG.load(Ordering::Relaxed) as HWND;
        if !hlog.is_null() && !use_mono.is_null() {
            SendMessageW(hlog, WM_SETFONT, use_mono as usize, 1);
        }
        if !new_ui.is_null() {
            H_FONT_UI.store(new_ui as usize, Ordering::Relaxed);
            if !old_ui.is_null() { DeleteObject(old_ui); }
        }
        if !new_mono.is_null() {
            H_FONT_MONO.store(new_mono as usize, Ordering::Relaxed);
            if !old_mono.is_null() { DeleteObject(old_mono); }
        }
    }

    #[inline]
    fn wb_sc(px: i32, dpi: i32) -> i32 { (px * dpi + 48) / 96 }

    fn wb_upscaler_from_idx(idx: usize) -> WukongUpscaler {
        match idx % 4 {
            1 => WukongUpscaler::Fsr,
            2 => WukongUpscaler::Xess,
            3 => WukongUpscaler::Dlss,
            _ => WukongUpscaler::Tsr,
        }
    }

    fn wb_upscaler_short(u: WukongUpscaler) -> &'static str {
        match u {
            WukongUpscaler::Tsr => "TSR",
            WukongUpscaler::Fsr => "FSR",
            WukongUpscaler::Xess => "XeSS",
            WukongUpscaler::Dlss => "DLSS",
        }
    }

    fn wb_mode_from_idx(idx: usize) -> WukongBoostMode {
        match idx {
            1 => WukongBoostMode::Ultra1Tflop,
            2 => WukongBoostMode::Budget2Tflop,
            3 => WukongBoostMode::Balanced,
            4 => WukongBoostMode::Quality,
            5 => WukongBoostMode::Hdr4k30,
            _ => WukongBoostMode::Auto,
        }
    }

    unsafe fn wb_set_log(text: &str) {
        let h = H_LOG.load(Ordering::Relaxed) as HWND;
        if !h.is_null() {
            let crlf = text.replace("\r\n", "\n").replace('\n', "\r\n");
            SetWindowTextW(h, to_wide(&crlf).as_ptr());
        }
    }

    unsafe fn wb_update_mode_lbl() {
        let h = H_MODE_LBL.load(Ordering::Relaxed) as HWND;
        let u = wb_upscaler_from_idx(CUR_UPSCALER.load(Ordering::Relaxed));
        if !h.is_null() {
            let m = wb_mode_from_idx(CUR_MODE.load(Ordering::Relaxed));
            let s = format!("Profile: {}  |  Upscaler: {}  |  Cinematic + AA Low + SW Lumen", m.label(), u.label());
            SetWindowTextW(h, to_wide(&s).as_ptr());
        }
        let hb = H_UP_BTN.load(Ordering::Relaxed) as HWND;
        if !hb.is_null() {
            SetWindowTextW(hb, to_wide(&format!("Upscaler: {}", wb_upscaler_short(u))).as_ptr());
        }
    }

    unsafe fn wb_query_dpi(hwnd: HWND) -> i32 {
        type FnGetDpi = unsafe extern "system" fn(HWND) -> u32;
        let u32_mod = GetModuleHandleW(to_wide("user32.dll").as_ptr());
        if !u32_mod.is_null() {
            let p = GetProcAddress(u32_mod as isize, c"GetDpiForWindow".as_ptr().cast());
            if !p.is_null() {
                // SAFETY: `p` is a verified non-null `GetDpiForWindow` symbol from `user32.dll`.
                let f: FnGetDpi = std::mem::transmute_copy(&p);
                let d = f(hwnd) as i32;
                if (72..=384).contains(&d) { return d; }
            }
        }
        96
    }

    unsafe fn wb_show_working(label: &str) {
        wb_set_log(&format!("Working: {label}..."));
        let hm = H_MAIN.load(Ordering::Relaxed) as HWND;
        if !hm.is_null() { let _ = UpdateWindow(hm); }
    }

    unsafe fn wb_run_action(id: usize) {
        if matches!(id, ID_ROOFLINE | ID_DOCTOR | ID_PREWARM | ID_LIVE_VER) {
            wb_show_working(match id {
                ID_ROOFLINE => "D3D11 Roofline benchmark",
                ID_DOCTOR => "10-signal system doctor",
                ID_PREWARM => "Standby shader cache pre-warm",
                _ => "SM5.0 S^3 GPU clarity verification",
            });
        }
        let mode = wb_mode_from_idx(CUR_MODE.load(Ordering::Relaxed));
        let up = wb_upscaler_from_idx(CUR_UPSCALER.load(Ordering::Relaxed));
        let needs_fresh = matches!(
            id,
            ID_AUDIT | ID_ROOFLINE | ID_DOCTOR | ID_DGPU | ID_APPLY | ID_GUARD
                | ID_RESTORE | ID_LAUNCH | ID_NV_DRS | ID_GPU_SEL | ID_DISP_SEL
        );
        let a = wb_get_audit(needs_fresh);
        let p = solve_wukong_boost_plan_for(&a, mode, up);
        match id {
            ID_MODE_AUTO..=ID_MODE_4K30 => {
                CUR_MODE.store(id - ID_MODE_AUTO, Ordering::Relaxed);
                wb_update_mode_lbl();
                wb_set_log(&format_wukong_plan(&solve_wukong_boost_plan_for(&a, wb_mode_from_idx(id - ID_MODE_AUTO), up)));
            }
            ID_UPSCALER => {
                let nxt = (CUR_UPSCALER.load(Ordering::Relaxed) + 1) % 4;
                CUR_UPSCALER.store(nxt, Ordering::Relaxed);
                wb_update_mode_lbl();
                wb_set_log(&format_wukong_plan(&solve_wukong_boost_plan_for(&a, mode, wb_upscaler_from_idx(nxt))));
            }
            ID_GPU_SEL => {
                let cur = CUR_GPU_IDX.load(Ordering::Relaxed);
                let next = if a.all_gpus.is_empty() {
                    -1
                } else if cur < 0 {
                    a.all_gpus[0].index as isize
                } else if let Some(pos) = a.all_gpus.iter().position(|g| g.index as isize == cur) {
                    if pos + 1 < a.all_gpus.len() { a.all_gpus[pos + 1].index as isize } else { -1 }
                } else {
                    -1
                };
                CUR_GPU_IDX.store(next, Ordering::Relaxed);
                let a2 = wb_get_audit(true);
                wb_update_selector_btns(&a2);
                wb_set_log(&format!("{}\n{}", format_wukong_audit(&a2), format_wukong_plan(&solve_wukong_boost_plan_for(&a2, mode, up))));
            }
            ID_DISP_SEL => {
                let cur = CUR_DISP_IDX.load(Ordering::Relaxed);
                let next = if a.all_displays.is_empty() {
                    -1
                } else if cur < 0 {
                    a.all_displays[0].index as isize
                } else if let Some(pos) = a.all_displays.iter().position(|d| d.index as isize == cur) {
                    if pos + 1 < a.all_displays.len() { a.all_displays[pos + 1].index as isize } else { -1 }
                } else {
                    -1
                };
                CUR_DISP_IDX.store(next, Ordering::Relaxed);
                let a2 = wb_get_audit(true);
                wb_update_selector_btns(&a2);
                wb_set_log(&format!("{}\n{}", format_wukong_audit(&a2), format_wukong_plan(&solve_wukong_boost_plan_for(&a2, mode, up))));
            }
            ID_APPLY => {
                if let Some(pid) = is_wukong_running() {
                    wb_set_log(&format!("LIVE-GAME GUARD: Wukong (PID {pid}) is running. Close game first."));
                    return;
                }
                let msg = match apply_wukong_boost_to_dir(&a.config_dir, &p) {
                    Ok(r) => format!("APPLY OK!\nDir: {}\nBackups: E={} G={} S={} | RO Cleared={} | CVars={}\n\n{}", r.config_dir, r.engine_backup, r.gus_backup, r.scalability_backup, r.readonly_cleared, r.settings_written, format_wukong_plan(&p)),
                    Err(e) => format!("APPLY ERROR: {e}"),
                };
                wb_set_log(&msg);
            }
            ID_AUDIT => {
                wb_update_selector_btns(&a);
                wb_set_log(&format!("{}\n{}", format_wukong_audit(&a), format_wukong_plan(&p)));
            }
            ID_ROOFLINE => {
                let rf = run_d3d11_roofline_bench(a.selected_gpu_idx);
                let a2 = wb_get_audit(true);
                let p2 = solve_wukong_boost_plan_for(&a2, mode, up);
                wb_set_log(&format!("ROOFLINE BENCH (3-Sample Median): {:.2} TFLOPs | {:.1} GB/s | {} | {:.1} ms\nCache: {}\n\n{}", rf.tflops_median, rf.bw_gbs_median, rf.roofline_class.label(), rf.elapsed_ms, rf.cache_path, format_wukong_plan(&p2)));
            }
            ID_DOCTOR => wb_set_log(&run_wukong_doctor(&a, &p)),
            ID_DIFF => wb_set_log(&format_wukong_profile_diff(&a, &p)),
            ID_CACHE_REP => wb_set_log(&repair_wukong_shader_cache(&a, false).unwrap_or_else(|e| format!("ERR: {e}"))),
            ID_NV_DRS => wb_set_log(&apply_wb_nvapi_drs_isolated(&a, &p)),
            ID_LIVE_VER => {
                let v = verify_wb_s3_clarity_d3d11(&a, &p);
                wb_set_log(&format!("S^3 CLARITY VERIFY: ok={} | skipped_low_tflop={} | {:.2} ms\n{}", v.ok, v.skipped_low_tflop, v.compile_ms, v.note));
            }
            ID_DGPU => {
                let msg = if let Some(exe) = &a.game_exe {
                    set_windows_high_perf_gpu_pref(exe)
                        .map(|_| format!("Pinned High-Perf dGPU (Optimus) for:\n{}", exe.display()))
                        .unwrap_or_else(|e| format!("GPU PREF ERROR: {e}"))
                } else { "Wukong exe not found.".to_string() };
                wb_set_log(&msg);
            }
            ID_REPORT => {
                let rep = format_scrubbed_diagnostic_report(&a, &p);
                let d = default_wukong_boost_data_dir();
                let _ = std::fs::create_dir_all(&d);
                let path = d.join("wukong_boost_diag_scrubbed.txt");
                let note = std::fs::write(&path, &rep).map(|_| format!("Saved:\n{}\n\n", path.display())).unwrap_or_else(|e| format!("Save err: {e}\n\n"));
                wb_set_log(&format!("{note}{rep}"));
            }
            ID_PREWARM => {
                let r = prewarm_wukong_caches(&a, None);
                wb_set_log(&format!("PREWARM OK: {}/{} files | {:.1}/{:.0} MB | {:.1} ms ({:.1} MB/s)", r.files_warmed, r.files_found, r.warmed_mb, r.budget_mb as f64, r.elapsed_ms, r.throughput_mb_s));
            }
            ID_LAUNCH => wb_set_log(&launch_wukong_boosted(&a, mode).unwrap_or_else(|e| format!("LAUNCH ERR: {e}"))),
            ID_GUARD => {
                if let Some(pid) = is_wukong_running() { wb_set_log(&format!("Wukong PID {pid} running — close game first.")); return; }
                let msg = guard_wukong_boost_config(&a.config_dir, &p)
                    .map(|(d, rep)| format!("DRIFT GUARD: files={} drifted={} repaired={} reasons={}", d.files_present, d.drifted, rep, if d.reasons.is_empty() { "none".to_string() } else { d.reasons.join(",") }))
                    .unwrap_or_else(|e| format!("GUARD ERR: {e}"));
                wb_set_log(&msg);
            }
            ID_GOVERN => {
                let mut prev = None;
                let (pid, phase, ok) = govern_wukong_once(&a, &mut prev, 1.0);
                wb_set_log(&format!("GOVERNOR TICK: pid={} phase={} ok={ok}", pid.map(|v| v.to_string()).unwrap_or_else(|| "none".to_string()), phase.label()));
            }
            ID_STORAGE => wb_set_log(&format_wukong_storage_audit(&audit_wukong_storage_efficiency(&a))),
            ID_DEFENDER => wb_set_log(&export_wukong_defender_script(&default_wukong_boost_data_dir(), &a).map(|s| format!("Exported:\n{s}")).unwrap_or_else(|e| format!("ERR: {e}"))),
            ID_RESTORE => {
                if let Some(pid) = is_wukong_running() {
                    wb_set_log(&format!("LIVE-GAME GUARD: Wukong (PID {pid}) is running. Close game first."));
                    return;
                }
                wb_set_log(&restore_wukong_configs(&a.config_dir).map(|s| format!("RESTORE OK: {s}")).unwrap_or_else(|e| format!("ERR: {e}")));
            }
            _ => {}
        }
    }

    unsafe extern "system" fn wb_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        match msg {
            WM_COMMAND => {
                let id = wparam & 0xFFFF;
                if ((wparam >> 16) & 0xFFFF) == BN_CLICKED && id != ID_LOG { wb_run_action(id); }
                0
            }
            WM_SIZE => {
                let w = (lparam & 0xFFFF) as i32;
                let h = ((lparam >> 16) & 0xFFFF) as i32;
                let dpi = CUR_DPI.load(Ordering::Relaxed) as i32;
                let log = H_LOG.load(Ordering::Relaxed) as HWND;
                if !log.is_null() && w > wb_sc(60, dpi) && h > wb_sc(240, dpi) {
                    MoveWindow(
                        log,
                        wb_sc(14, dpi),
                        wb_sc(208, dpi),
                        (w - wb_sc(28, dpi)).max(wb_sc(80, dpi)),
                        (h - wb_sc(222, dpi)).max(wb_sc(60, dpi)),
                        1,
                    );
                }
                0
            }
            WM_DPICHANGED => {
                let new_dpi = (wparam & 0xFFFF) as i32;
                let eff_dpi = if (72..=384).contains(&new_dpi) { new_dpi } else { 96 };
                CUR_DPI.store(eff_dpi as usize, Ordering::Relaxed);
                wb_relayout_dpi(hwnd, eff_dpi);
                let pr = lparam as *const WbRect;
                if !pr.is_null() {
                    // SAFETY: `lparam` points to a valid `RECT` provided by Windows for `WM_DPICHANGED`.
                    let r = &*pr;
                    MoveWindow(hwnd, r.left, r.top, (r.right - r.left).max(400), (r.bottom - r.top).max(300), 1);
                }
                0
            }
            WM_DESTROY => {
                let fu = H_FONT_UI.swap(0, Ordering::Relaxed) as *mut c_void;
                let fm = H_FONT_MONO.swap(0, Ordering::Relaxed) as *mut c_void;
                let ic = H_ICON.swap(0, Ordering::Relaxed) as *mut c_void;
                if !fu.is_null() { DeleteObject(fu); }
                if !fm.is_null() { DeleteObject(fm); }
                if !ic.is_null() { DestroyIcon(ic); }
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    pub fn launch_wb_dashboard() -> i32 {
        unsafe {
            let mut pids = [0u32; 4];
            if GetConsoleProcessList(pids.as_mut_ptr(), 4) == 1 {
                let _ = FreeConsole();
            }
        }
        enable_per_monitor_dpi_v2();
        unsafe {
            let co_ok = CoInitializeEx(null_mut(), 2) >= 0;
            let inst = GetModuleHandleW(null());
            let cls = to_wide("WukongBoostDashboard");
            let ico_path = std::env::current_exe().ok()
                .and_then(|p| p.parent().map(|d| d.join("WukongBoost.ico")))
                .filter(|p| p.is_file());
            let hico = ico_path.map(|p| LoadImageW(null_mut(), to_wide(&p.display().to_string()).as_ptr(), 1, 0, 0, 0x0010 | 0x0040))
                .unwrap_or(null_mut());
            H_ICON.store(hico as usize, Ordering::Relaxed);
            let title = to_wide(&format!("WukongBoost v{WUKONG_BOOST_VERSION} — Any-PC 1 TFLOP to Enthusiast (Roofline + Cinematic + AA Low + SW Lumen)"));
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 3, lpfnWndProc: wb_wnd_proc, cbClsExtra: 0, cbWndExtra: 0,
                hInstance: inst, hIcon: hico, hCursor: LoadCursorW(null_mut(), 32512 as *const u16),
                hbrBackground: 16 as *mut c_void, lpszMenuName: null(), lpszClassName: cls.as_ptr(), hIconSm: hico,
            };
            RegisterClassExW(&wc);
            let hwnd = CreateWindowExW(
                0, cls.as_ptr(), title.as_ptr(), WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                CW_USEDEFAULT, CW_USEDEFAULT, 920, 640, null_mut(), null_mut(), inst, null_mut(),
            );
            if hwnd.is_null() { if co_ok { CoUninitialize(); } return 1; }
            H_MAIN.store(hwnd as usize, Ordering::Relaxed);
            let raw_dpi = wb_query_dpi(hwnd);
            let mut wa = WbRect::default();
            let (work_l, work_t, work_w, work_h) = if SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut wa as *mut WbRect).cast(), 0) != 0
                && wa.right > wa.left && wa.bottom > wa.top
            {
                (wa.left, wa.top, wa.right - wa.left, wa.bottom - wa.top)
            } else {
                (0, 0, GetSystemMetrics(0).max(640), GetSystemMetrics(1).max(480))
            };
            // Proportional DPI fit so controls never clip on 1280x720/1280x800/1366x768 or 150-200% DPI.
            let dpi = raw_dpi.min(((work_w - 24) * 96 / 920).max(72)).min(((work_h - 24) * 96 / 640).max(72));
            CUR_DPI.store(dpi as usize, Ordering::Relaxed);
            let win_w = wb_sc(920, dpi).min((work_w - 16).max(600));
            let win_h = wb_sc(640, dpi).min((work_h - 16).max(400));
            let win_x = work_l + ((work_w - win_w) / 2).max(0);
            let win_y = work_t + ((work_h - win_h) / 2).max(0);
            MoveWindow(hwnd, win_x, win_y, win_w, win_h, 0);
            let ui_font = CreateFontW(-wb_sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
            let mono_font = CreateFontW(-wb_sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
            H_FONT_UI.store(ui_font as usize, Ordering::Relaxed);
            H_FONT_MONO.store(mono_font as usize, Ordering::Relaxed);

            let (lbl_cls, btn_cls, edit_cls) = (to_wide("STATIC"), to_wide("BUTTON"), to_wide("EDIT"));
            let hlbl = CreateWindowExW(0, lbl_cls.as_ptr(), to_wide("").as_ptr(), WS_CHILD | WS_VISIBLE, wb_sc(14, dpi), wb_sc(12, dpi), wb_sc(880, dpi), wb_sc(20, dpi), hwnd, ID_MODE_LBL as *mut c_void, inst, null_mut());
            SendMessageW(hlbl, WM_SETFONT, ui_font as usize, 1);
            H_MODE_LBL.store(hlbl as usize, Ordering::Relaxed);
            wb_update_mode_lbl();

            for (id, txt, x) in [(ID_MODE_AUTO, "Auto (Best)", 14), (ID_MODE_1TF, "1 TFLOP Eco", 162), (ID_MODE_2TF, "2 TFLOP", 310), (ID_MODE_BAL, "Balanced", 458), (ID_MODE_QUAL, "Quality", 606), (ID_MODE_4K30, "4K30 HDR TV", 754)] {
                let b = CreateWindowExW(0, btn_cls.as_ptr(), to_wide(txt).as_ptr(), WS_CHILD | WS_VISIBLE, wb_sc(x, dpi), wb_sc(36, dpi), wb_sc(140, dpi), wb_sc(26, dpi), hwnd, id as *mut c_void, inst, null_mut());
                SendMessageW(b, WM_SETFONT, ui_font as usize, 1);
            }
            for (id, txt, x, y, w) in [
                (ID_APPLY,     "Apply Optimal Boost",    14,  70, 288),
                (ID_ROOFLINE,  "Roofline Bench",        310,  70, 140),
                (ID_DOCTOR,    "Doctor (10-Pt)",        458,  70, 140),
                (ID_DIFF,      "Profile Diff (HV)",     606,  70, 140),
                (ID_LAUNCH,    "Launch Wukong",         754,  70, 140),
                (ID_AUDIT,     "Audit PC",               14, 104, 140),
                (ID_PREWARM,   "Pre-Warm Shaders",      162, 104, 140),
                (ID_GUARD,     "Drift Guard",           310, 104, 140),
                (ID_DGPU,      "Pin dGPU",              458, 104, 140),
                (ID_NV_DRS,    "NVIDIA DRS (App)",      606, 104, 140),
                (ID_LIVE_VER,  "Verify S3 Clarity",     754, 104, 140),
                (ID_GOVERN,    "Governor Tick",          14, 138, 170),
                (ID_STORAGE,   "Storage Audit",         192, 138, 170),
                (ID_CACHE_REP, "Cache Repair (Dry)",    370, 138, 170),
                (ID_DEFENDER,  "Defender Script",       548, 138, 170),
                (ID_REPORT,    "Export Report",         726, 138, 168),
                (ID_RESTORE,   "Restore Original Backups", 14, 172, 320),
                (ID_GPU_SEL,   "GPU: Auto",             342, 172, 192),
                (ID_DISP_SEL,  "Disp: Auto",            542, 172, 192),
                (ID_UPSCALER,  "Upscaler: TSR",         742, 172, 152),
            ] {
                let b = CreateWindowExW(0, btn_cls.as_ptr(), to_wide(txt).as_ptr(), WS_CHILD | WS_VISIBLE, wb_sc(x, dpi), wb_sc(y, dpi), wb_sc(w, dpi), wb_sc(26, dpi), hwnd, id as *mut c_void, inst, null_mut());
                SendMessageW(b, WM_SETFONT, ui_font as usize, 1);
                if id == ID_UPSCALER { H_UP_BTN.store(b as usize, Ordering::Relaxed); }
                else if id == ID_GPU_SEL { H_GPU_BTN.store(b as usize, Ordering::Relaxed); }
                else if id == ID_DISP_SEL { H_DISP_BTN.store(b as usize, Ordering::Relaxed); }
            }
            let hlog = CreateWindowExW(0, edit_cls.as_ptr(), to_wide("").as_ptr(), WS_CHILD | WS_VISIBLE | WS_BORDER | WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY, wb_sc(14, dpi), wb_sc(208, dpi), wb_sc(880, dpi), wb_sc(380, dpi), hwnd, ID_LOG as *mut c_void, inst, null_mut());
            SendMessageW(hlog, WM_SETFONT, mono_font as usize, 1);
            SendMessageW(hlog, EM_SETLIMITTEXT, 512 * 1024, 0);
            H_LOG.store(hlog as usize, Ordering::Relaxed);

            let a = wb_get_audit(true);
            wb_update_selector_btns(&a);
            wb_set_log(&format!("{}\n{}", format_wukong_audit(&a), format_wukong_plan(&solve_wukong_boost_plan_for(&a, WukongBoostMode::Auto, WukongUpscaler::Tsr))));
            let mut msg = MSG::default();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 { TranslateMessage(&msg); DispatchMessageW(&msg); }
            if co_ok { CoUninitialize(); }
            0
        }
    }
}

pub fn run_wukong_boost_gui() -> i32 {
    #[cfg(windows)] { win_gui::launch_wb_dashboard() }
    #[cfg(not(windows))] { eprintln!("WukongBoost GUI requires Windows"); 1 }
}
