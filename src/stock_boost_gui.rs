//! StockBoost v1.0.0 — Console-Free Per-Monitor DPI v2 Win32 Warehouse Dashboard.
//!
//! Zero external crates, zero `.unwrap()` / `.expect()`, full `WM_DPICHANGED` re-layout,
//! taskbar-safe sizing, native Open/Save CSV dialogs, CRLF-normalized 512 KiB report viewport.

#[cfg(windows)]
mod win_gui {
    use std::ffi::c_void;
    use std::fs;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use crate::ide_win32::{
        to_wide, GetOpenFileNameW, GetSaveFileNameW, UpdateWindow, HWND, LPARAM, LRESULT, MSG,
        OPENFILENAMEW, WNDCLASSEXW, WPARAM,
    };
    use crate::stock_boost_core::{
        check_warehouse_constraints, deduplicate_skus, demo_warehouse_skus, export_order_plan_csv,
        export_sample_csv, format_constraints_report, format_deadstock_report, format_dedup_report,
        format_forecast_report, format_full_audit_report, format_pareto_report,
        format_slotting_report, optimize_slotting_and_waves, parse_inventory_csv,
        run_full_stock_audit, run_rls_zcbf_forecast, run_self_test, solve_pareto_reorder_plan,
        SkuRecord, StockPolicy, STOCK_BOOST_VERSION,
    };

    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_CHILD: u32 = 0x4000_0000;
    const WS_BORDER: u32 = 0x0080_0000;
    const WS_VSCROLL: u32 = 0x0020_0000;
    const WS_HSCROLL: u32 = 0x0010_0000;
    const ES_MULTILINE: u32 = 0x0004;
    const ES_AUTOVSCROLL: u32 = 0x0040;
    const ES_AUTOHSCROLL: u32 = 0x0080;
    const ES_READONLY: u32 = 0x0800;
    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_CLOSE: u32 = 0x0010;
    const WM_DPICHANGED: u32 = 0x02E0;
    const WM_COMMAND: u32 = 0x0111;
    const WM_SETFONT: u32 = 0x0030;
    const EM_SETLIMITTEXT: u32 = 0x00C5;
    const SPI_GETWORKAREA: u32 = 0x0030;
    const BN_CLICKED: usize = 0;
    const CW_USEDEFAULT: i32 = 0x8000_0000u32 as i32;
    const OFN_OVERWRITEPROMPT: u32 = 0x0002;
    const OFN_NOCHANGEDIR: u32 = 0x0008;
    const OFN_PATHMUSTEXIST: u32 = 0x0800;
    const OFN_FILEMUSTEXIST: u32 = 0x1000;

    // Policy presets (Row 1)
    const ID_POL_BAL: usize = 101;
    const ID_POL_CASH: usize = 102;
    const ID_POL_ZERO: usize = 103;
    const ID_POL_PEAK: usize = 104;

    // Data & Export (Row 2)
    const ID_LOAD_DEMO: usize = 201;
    const ID_OPEN_CSV: usize = 202;
    const ID_EXP_SAMPLE: usize = 203;
    const ID_EXP_ORDERS: usize = 204;
    const ID_EXP_REPORT: usize = 205;

    // stackC Engines (Row 3)
    const ID_FULL_AUDIT: usize = 301;
    const ID_PARETO: usize = 302;
    const ID_FORECAST: usize = 303;
    const ID_SLOTTING: usize = 304;
    const ID_HYPERSAT: usize = 305;
    const ID_DEDUP: usize = 306;

    // Diagnostics (Row 4)
    const ID_DEADSTOCK: usize = 401;
    const ID_CONFLICT_SIM: usize = 402;
    const ID_SELF_TEST: usize = 403;

    const ID_STATUS_LBL: usize = 501;
    const ID_LOG: usize = 502;

    const WIN_CLS_NAME: &str = "StockBoostDashboard";
    const BASE_W: i32 = 940;
    const BASE_H: i32 = 660;

    /// Logical 96-DPI layout table for fixed controls (re-applied on `WM_DPICHANGED`).
    const SB_LAYOUT: &[(usize, i32, i32, i32, i32)] = &[
        (ID_STATUS_LBL,  14,  12, 900, 20),
        // Row 1: Policy presets
        (ID_POL_BAL,     14,  38, 218, 26),
        (ID_POL_CASH,   240,  38, 218, 26),
        (ID_POL_ZERO,   466,  38, 218, 26),
        (ID_POL_PEAK,   692,  38, 222, 26),
        // Row 2: Data & Export
        (ID_LOAD_DEMO,   14,  72, 174, 26),
        (ID_OPEN_CSV,   196,  72, 174, 26),
        (ID_EXP_SAMPLE, 378,  72, 174, 26),
        (ID_EXP_ORDERS, 560,  72, 174, 26),
        (ID_EXP_REPORT, 742,  72, 172, 26),
        // Row 3: Five stackC Engines + Full Audit
        (ID_FULL_AUDIT,  14, 106, 144, 26),
        (ID_PARETO,     166, 106, 144, 26),
        (ID_FORECAST,   318, 106, 144, 26),
        (ID_SLOTTING,   470, 106, 144, 26),
        (ID_HYPERSAT,   622, 106, 144, 26),
        (ID_DEDUP,      774, 106, 140, 26),
        // Row 4: Diagnostics
        (ID_DEADSTOCK,   14, 140, 294, 26),
        (ID_CONFLICT_SIM,316, 140, 300, 26),
        (ID_SELF_TEST,  624, 140, 290, 26),
    ];

    #[repr(C)]
    #[derive(Default)]
    struct SbRect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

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
        fn PostMessageW(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> i32;
        fn FindWindowW(cls: *const u16, title: *const u16) -> HWND;
        fn SetWindowTextW(hwnd: HWND, text: *const u16) -> i32;
        fn SendMessageW(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT;
        fn MoveWindow(hwnd: HWND, x: i32, y: i32, w: i32, h: i32, repaint: i32) -> i32;
        fn GetDlgItem(hwnd: HWND, id: i32) -> HWND;
        fn LoadCursorW(inst: *mut c_void, name: *const u16) -> *mut c_void;
        fn LoadImageW(inst: *mut c_void, name: *const u16, ty: u32, cx: i32, cy: i32, load: u32) -> *mut c_void;
        fn DestroyIcon(h_icon: *mut c_void) -> i32;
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

    struct SbState {
        skus: Vec<SkuRecord>,
        dataset_label: String,
        policy: StockPolicy,
        last_report: String,
    }

    static STATE: Mutex<Option<SbState>> = Mutex::new(None);
    static H_ICON: AtomicUsize = AtomicUsize::new(0);
    static H_LOG: AtomicUsize = AtomicUsize::new(0);
    static H_STATUS: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_UI: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_MONO: AtomicUsize = AtomicUsize::new(0);
    static CUR_DPI: AtomicUsize = AtomicUsize::new(96);

    #[inline]
    fn sb_sc(px: i32, dpi: i32) -> i32 {
        (px * dpi + 48) / 96
    }

    unsafe fn enable_per_monitor_dpi_v2() {
        let u32_mod = GetModuleHandleW(to_wide("user32.dll").as_ptr()) as isize;
        if u32_mod != 0 {
            let sym = GetProcAddress(u32_mod, b"SetProcessDpiAwarenessContext\0".as_ptr());
            if !sym.is_null() {
                let f: extern "system" fn(isize) -> i32 = std::mem::transmute(sym);
                let _ = f(-4); // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            }
        }
    }

    unsafe fn sb_query_dpi(hwnd: HWND) -> i32 {
        let u32_mod = GetModuleHandleW(to_wide("user32.dll").as_ptr()) as isize;
        if u32_mod != 0 {
            let sym = GetProcAddress(u32_mod, b"GetDpiForWindow\0".as_ptr());
            if !sym.is_null() {
                let f: extern "system" fn(HWND) -> u32 = std::mem::transmute(sym);
                let d = f(hwnd) as i32;
                if (72..=384).contains(&d) {
                    return d;
                }
            }
        }
        96
    }

    unsafe fn sb_set_log(text: &str) {
        if let Ok(mut guard) = STATE.lock() {
            if let Some(st) = guard.as_mut() {
                st.last_report = text.to_string();
            }
        }
        let h = H_LOG.load(Ordering::Relaxed) as HWND;
        if !h.is_null() {
            let crlf = text.replace("\r\n", "\n").replace('\n', "\r\n");
            SetWindowTextW(h, to_wide(&crlf).as_ptr());
        }
    }

    unsafe fn sb_update_status() {
        let h = H_STATUS.load(Ordering::Relaxed) as HWND;
        if h.is_null() {
            return;
        }
        let text = if let Ok(guard) = STATE.lock() {
            if let Some(st) = guard.as_ref() {
                format!(
                    "Dataset: {} ({} SKUs)   |   Policy: {}   |   StockBoost v{STOCK_BOOST_VERSION}",
                    st.dataset_label,
                    st.skus.len(),
                    st.policy.label()
                )
            } else {
                format!("StockBoost v{STOCK_BOOST_VERSION}")
            }
        } else {
            format!("StockBoost v{STOCK_BOOST_VERSION}")
        };
        SetWindowTextW(h, to_wide(&text).as_ptr());
    }

    fn with_state<F, R>(f: F) -> Option<R>
    where
        F: FnOnce(&mut SbState) -> R,
    {
        if let Ok(mut guard) = STATE.lock() {
            if let Some(st) = guard.as_mut() {
                return Some(f(st));
            }
        }
        None
    }

    unsafe fn sb_open_csv_dialog(hwnd: HWND) -> Option<String> {
        let mut file_buf = vec![0u16; 512];
        let filter = to_wide("CSV Inventory Files (*.csv)\0*.csv\0All Files (*.*)\0*.*\0\0");
        let title = to_wide("Open Warehouse Inventory CSV");
        let mut ofn = OPENFILENAMEW {
            lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
            hwndOwner: hwnd,
            hInstance: null_mut(),
            lpstrFilter: filter.as_ptr(),
            lpstrCustomFilter: null_mut(),
            nMaxCustFilter: 0,
            nFilterIndex: 1,
            lpstrFile: file_buf.as_mut_ptr(),
            nMaxFile: file_buf.len() as u32,
            lpstrFileTitle: null_mut(),
            nMaxFileTitle: 0,
            lpstrInitialDir: null(),
            lpstrTitle: title.as_ptr(),
            Flags: OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
            nFileOffset: 0,
            nFileExtension: 0,
            lpstrDefExt: null(),
            lCustData: 0,
            lpfnHook: null(),
            lpTemplateName: null(),
            pvReserved: null_mut(),
            dwReserved: 0,
            FlagsEx: 0,
        };
        if GetOpenFileNameW(&mut ofn) != 0 {
            let end = file_buf.iter().position(|&c| c == 0).unwrap_or(file_buf.len());
            Some(String::from_utf16_lossy(&file_buf[..end]))
        } else {
            None
        }
    }

    unsafe fn sb_save_dialog(hwnd: HWND, default_name: &str, filter_spec: &str, def_ext: &str, dlg_title: &str) -> Option<String> {
        let mut file_buf = vec![0u16; 512];
        let init_w = to_wide(default_name);
        let copy_len = init_w.len().min(file_buf.len());
        file_buf[..copy_len].copy_from_slice(&init_w[..copy_len]);
        let filter = to_wide(filter_spec);
        let ext = to_wide(def_ext);
        let title = to_wide(dlg_title);
        let mut ofn = OPENFILENAMEW {
            lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
            hwndOwner: hwnd,
            hInstance: null_mut(),
            lpstrFilter: filter.as_ptr(),
            lpstrCustomFilter: null_mut(),
            nMaxCustFilter: 0,
            nFilterIndex: 1,
            lpstrFile: file_buf.as_mut_ptr(),
            nMaxFile: file_buf.len() as u32,
            lpstrFileTitle: null_mut(),
            nMaxFileTitle: 0,
            lpstrInitialDir: null(),
            lpstrTitle: title.as_ptr(),
            Flags: OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
            nFileOffset: 0,
            nFileExtension: 0,
            lpstrDefExt: ext.as_ptr(),
            lCustData: 0,
            lpfnHook: null(),
            lpTemplateName: null(),
            pvReserved: null_mut(),
            dwReserved: 0,
            FlagsEx: 0,
        };
        if GetSaveFileNameW(&mut ofn) != 0 {
            let end = file_buf.iter().position(|&c| c == 0).unwrap_or(file_buf.len());
            Some(String::from_utf16_lossy(&file_buf[..end]))
        } else {
            None
        }
    }

    unsafe fn sb_relayout_dpi(hwnd: HWND, dpi: i32) {
        let old_ui = H_FONT_UI.load(Ordering::Relaxed) as *mut c_void;
        let old_mono = H_FONT_MONO.load(Ordering::Relaxed) as *mut c_void;
        let new_ui = CreateFontW(-sb_sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
        let new_mono = CreateFontW(-sb_sc(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
        let use_ui = if !new_ui.is_null() { new_ui } else { old_ui };
        let use_mono = if !new_mono.is_null() { new_mono } else { old_mono };
        for &(id, x, y, w, h) in SB_LAYOUT {
            let hc = GetDlgItem(hwnd, id as i32);
            if !hc.is_null() {
                MoveWindow(hc, sb_sc(x, dpi), sb_sc(y, dpi), sb_sc(w, dpi), sb_sc(h, dpi), 1);
                if !use_ui.is_null() {
                    SendMessageW(hc, WM_SETFONT, use_ui as usize, 1);
                }
            }
        }
        let hlog = H_LOG.load(Ordering::Relaxed) as HWND;
        if !hlog.is_null() && !use_mono.is_null() {
            SendMessageW(hlog, WM_SETFONT, use_mono as usize, 1);
        }
        if !new_ui.is_null() {
            H_FONT_UI.store(new_ui as usize, Ordering::Relaxed);
            if !old_ui.is_null() {
                DeleteObject(old_ui);
            }
        }
        if !new_mono.is_null() {
            H_FONT_MONO.store(new_mono as usize, Ordering::Relaxed);
            if !old_mono.is_null() {
                DeleteObject(old_mono);
            }
        }
    }

    unsafe fn sb_handle_command(hwnd: HWND, id: usize) {
        let refresh_audit = || {
            with_state(|st| format_full_audit_report(&run_full_stock_audit(&st.skus, st.policy)))
                .unwrap_or_default()
        };

        match id {
            ID_POL_BAL | ID_POL_CASH | ID_POL_ZERO | ID_POL_PEAK => {
                let pol = match id {
                    ID_POL_CASH => StockPolicy::CashSaver,
                    ID_POL_ZERO => StockPolicy::ZeroStockout,
                    ID_POL_PEAK => StockPolicy::PeakSeason,
                    _ => StockPolicy::Balanced,
                };
                with_state(|st| st.policy = pol);
                sb_update_status();
                sb_set_log(&refresh_audit());
            }
            ID_LOAD_DEMO => {
                with_state(|st| {
                    st.skus = demo_warehouse_skus();
                    st.dataset_label = "Demo Warehouse".to_string();
                });
                sb_update_status();
                sb_set_log(&refresh_audit());
            }
            ID_OPEN_CSV => {
                if let Some(path) = sb_open_csv_dialog(hwnd) {
                    match fs::read_to_string(&path) {
                        Ok(raw) => match parse_inventory_csv(&raw) {
                            Ok(skus) => {
                                let name = std::path::Path::new(&path)
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or(&path)
                                    .to_string();
                                with_state(|st| {
                                    st.skus = skus;
                                    st.dataset_label = name;
                                });
                                sb_update_status();
                                sb_set_log(&refresh_audit());
                            }
                            Err(e) => sb_set_log(&format!("CSV PARSE ERROR: {e}")),
                        },
                        Err(e) => sb_set_log(&format!("FILE READ ERROR: {path}\n{e}")),
                    }
                }
            }
            ID_EXP_SAMPLE => {
                if let Some(path) = sb_save_dialog(
                    hwnd,
                    "sample_warehouse_inventory.csv",
                    "CSV Files (*.csv)\0*.csv\0All Files (*.*)\0*.*\0\0",
                    "csv",
                    "Export Sample Warehouse Inventory CSV",
                ) {
                    let csv = export_sample_csv(&demo_warehouse_skus());
                    match fs::write(&path, csv) {
                        Ok(()) => sb_set_log(&format!("Exported 24-SKU sample inventory template to:\n  {path}\n\nOpen this file in Excel, replace rows with your SKUs, and click 'Open CSV...'.")),
                        Err(e) => sb_set_log(&format!("EXPORT ERROR: {e}")),
                    }
                }
            }
            ID_EXP_ORDERS => {
                if let Some(path) = sb_save_dialog(
                    hwnd,
                    "stock_boost_order_plan.csv",
                    "CSV Files (*.csv)\0*.csv\0All Files (*.*)\0*.*\0\0",
                    "csv",
                    "Export Optimized Purchase Order Plan CSV",
                ) {
                    let csv = with_state(|st| {
                        let fc = run_rls_zcbf_forecast(&st.skus, st.policy);
                        let plan = solve_pareto_reorder_plan(&st.skus, st.policy, &fc);
                        export_order_plan_csv(&plan)
                    })
                    .unwrap_or_default();
                    match fs::write(&path, csv) {
                        Ok(()) => sb_set_log(&format!("Exported Pareto PO order plan CSV to:\n  {path}")),
                        Err(e) => sb_set_log(&format!("EXPORT ERROR: {e}")),
                    }
                }
            }
            ID_EXP_REPORT => {
                if let Some(path) = sb_save_dialog(
                    hwnd,
                    "stock_boost_report.txt",
                    "Text Reports (*.txt)\0*.txt\0All Files (*.*)\0*.*\0\0",
                    "txt",
                    "Export StockBoost Report",
                ) {
                    let rep = with_state(|st| st.last_report.clone()).unwrap_or_default();
                    match fs::write(&path, &rep) {
                        Ok(()) => sb_set_log(&format!("Saved report to:\n  {path}\n\n{rep}")),
                        Err(e) => sb_set_log(&format!("EXPORT ERROR: {e}")),
                    }
                }
            }
            ID_FULL_AUDIT => sb_set_log(&refresh_audit()),
            ID_PARETO => {
                let txt = with_state(|st| {
                    let fc = run_rls_zcbf_forecast(&st.skus, st.policy);
                    let p = solve_pareto_reorder_plan(&st.skus, st.policy, &fc);
                    format_pareto_report(&p)
                })
                .unwrap_or_default();
                sb_set_log(&txt);
            }
            ID_FORECAST => {
                let txt = with_state(|st| {
                    format_forecast_report(&run_rls_zcbf_forecast(&st.skus, st.policy))
                })
                .unwrap_or_default();
                sb_set_log(&txt);
            }
            ID_SLOTTING => {
                let txt = with_state(|st| {
                    format_slotting_report(&optimize_slotting_and_waves(&st.skus))
                })
                .unwrap_or_default();
                sb_set_log(&txt);
            }
            ID_HYPERSAT => {
                let txt = with_state(|st| {
                    let fc = run_rls_zcbf_forecast(&st.skus, st.policy);
                    let p = solve_pareto_reorder_plan(&st.skus, st.policy, &fc);
                    format_constraints_report(&check_warehouse_constraints(&p, false))
                })
                .unwrap_or_default();
                sb_set_log(&txt);
            }
            ID_DEDUP => {
                let txt = with_state(|st| format_dedup_report(&deduplicate_skus(&st.skus)))
                    .unwrap_or_default();
                sb_set_log(&txt);
            }
            ID_DEADSTOCK => {
                let txt = with_state(|st| {
                    let fc = run_rls_zcbf_forecast(&st.skus, st.policy);
                    let p = solve_pareto_reorder_plan(&st.skus, st.policy, &fc);
                    format_deadstock_report(&p)
                })
                .unwrap_or_default();
                sb_set_log(&txt);
            }
            ID_CONFLICT_SIM => {
                let txt = with_state(|st| {
                    let fc = run_rls_zcbf_forecast(&st.skus, st.policy);
                    let p = solve_pareto_reorder_plan(&st.skus, st.policy, &fc);
                    format_constraints_report(&check_warehouse_constraints(&p, true))
                })
                .unwrap_or_default();
                sb_set_log(&txt);
            }
            ID_SELF_TEST => {
                let (ok, summary) = run_self_test();
                sb_set_log(&format!(
                    "=== STOCKBOOST v{STOCK_BOOST_VERSION} SELF-TEST ===\n\
                     Result: {}\n\n{}\n\n\
                     Verified engines:\n  1. CSV RFC-4180 round-trip importer/exporter\n  2. SWAR21 3-objective Pareto reorder solver\n  3. Bierman UDUT SqrtRlsLinUcb<4> + ZCBF safety barrier\n  4. ChromaSAT (color3) Poly4-verified waves + Morton23 spatial slotting\n  5. HyperSAT CDCL rule verifier + exact Minimal UNSAT-Core (MUS)\n  6. BalTrit64 SWAR SKU catalog deduplicator",
                    if ok { "ALL PASS" } else { "FAILED" },
                    summary
                ));
            }
            _ => {}
        }
    }

    unsafe extern "system" fn sb_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_SIZE => {
                let cw = (lparam & 0xFFFF) as i32;
                let ch = ((lparam >> 16) & 0xFFFF) as i32;
                let dpi = CUR_DPI.load(Ordering::Relaxed) as i32;
                let hlog = H_LOG.load(Ordering::Relaxed) as HWND;
                if !hlog.is_null() {
                    let pad = sb_sc(14, dpi);
                    let top = sb_sc(178, dpi);
                    MoveWindow(hlog, pad, top, (cw - 2 * pad).max(160), (ch - top - pad).max(120), 1);
                }
                0
            }
            WM_DPICHANGED => {
                let new_dpi = (wparam & 0xFFFF) as i32;
                if (72..=384).contains(&new_dpi) {
                    CUR_DPI.store(new_dpi as usize, Ordering::Relaxed);
                    sb_relayout_dpi(hwnd, new_dpi);
                    if lparam != 0 {
                        let r = &*(lparam as *const SbRect);
                        MoveWindow(hwnd, r.left, r.top, (r.right - r.left).max(480), (r.bottom - r.top).max(360), 1);
                    }
                    UpdateWindow(hwnd);
                }
                0
            }
            WM_COMMAND => {
                let code = (wparam >> 16) & 0xFFFF;
                let id = wparam & 0xFFFF;
                if code == BN_CLICKED {
                    sb_handle_command(hwnd, id);
                }
                0
            }
            WM_DESTROY => {
                let hi = H_ICON.swap(0, Ordering::Relaxed) as *mut c_void;
                if !hi.is_null() {
                    DestroyIcon(hi);
                }
                let fu = H_FONT_UI.swap(0, Ordering::Relaxed) as *mut c_void;
                if !fu.is_null() {
                    DeleteObject(fu);
                }
                let fm = H_FONT_MONO.swap(0, Ordering::Relaxed) as *mut c_void;
                if !fm.is_null() {
                    DeleteObject(fm);
                }
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    pub fn stop_other_instances() {
        unsafe {
            let cls = to_wide(WIN_CLS_NAME);
            let h = FindWindowW(cls.as_ptr(), null());
            if !h.is_null() {
                PostMessageW(h, WM_CLOSE, 0, 0);
            }
        }
    }

    pub fn launch_sb_dashboard() -> i32 {
        unsafe {
            let mut pids = [0u32; 4];
            if GetConsoleProcessList(pids.as_mut_ptr(), pids.len() as u32) == 1 {
                FreeConsole();
            }
            enable_per_monitor_dpi_v2();
            let co_ok = CoInitializeEx(null_mut(), 2) >= 0;

            if let Ok(mut guard) = STATE.lock() {
                *guard = Some(SbState {
                    skus: demo_warehouse_skus(),
                    dataset_label: "Demo Warehouse".to_string(),
                    policy: StockPolicy::Balanced,
                    last_report: String::new(),
                });
            }

            let inst = GetModuleHandleW(null());
            let cls = to_wide(WIN_CLS_NAME);
            let ico_path = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|d| d.join("StockBoost.ico")))
                .filter(|p| p.is_file());
            let hico = ico_path
                .map(|p| LoadImageW(null_mut(), to_wide(&p.display().to_string()).as_ptr(), 1, 0, 0, 0x0010 | 0x0040))
                .unwrap_or(null_mut());
            H_ICON.store(hico as usize, Ordering::Relaxed);

            let title = to_wide(&format!(
                "StockBoost v{STOCK_BOOST_VERSION} — Warehouse & Supply-Chain Stock Efficiency Suite"
            ));
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 3,
                lpfnWndProc: sb_wnd_proc,
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: inst,
                hIcon: hico,
                hCursor: LoadCursorW(null_mut(), 32512 as *const u16),
                hbrBackground: 16 as *mut c_void,
                lpszMenuName: null(),
                lpszClassName: cls.as_ptr(),
                hIconSm: hico,
            };
            RegisterClassExW(&wc);

            let hwnd = CreateWindowExW(
                0,
                cls.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                BASE_W,
                BASE_H,
                null_mut(),
                null_mut(),
                inst,
                null_mut(),
            );
            if hwnd.is_null() {
                if co_ok {
                    CoUninitialize();
                }
                return 1;
            }

            let raw_dpi = sb_query_dpi(hwnd);
            let mut wa = SbRect::default();
            let (work_l, work_t, work_w, work_h) = if SystemParametersInfoW(
                SPI_GETWORKAREA,
                0,
                (&mut wa as *mut SbRect).cast(),
                0,
            ) != 0
                && wa.right > wa.left
                && wa.bottom > wa.top
            {
                (wa.left, wa.top, wa.right - wa.left, wa.bottom - wa.top)
            } else {
                (0, 0, GetSystemMetrics(0).max(640), GetSystemMetrics(1).max(480))
            };
            let dpi = raw_dpi
                .min(((work_w - 24) * 96 / BASE_W).max(72))
                .min(((work_h - 24) * 96 / BASE_H).max(72));
            CUR_DPI.store(dpi as usize, Ordering::Relaxed);
            let win_w = sb_sc(BASE_W, dpi).min((work_w - 16).max(600));
            let win_h = sb_sc(BASE_H, dpi).min((work_h - 16).max(420));
            MoveWindow(
                hwnd,
                work_l + ((work_w - win_w) / 2).max(0),
                work_t + ((work_h - win_h) / 2).max(0),
                win_w,
                win_h,
                0,
            );

            let ui_font = CreateFontW(-sb_sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
            let mono_font = CreateFontW(-sb_sc(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
            H_FONT_UI.store(ui_font as usize, Ordering::Relaxed);
            H_FONT_MONO.store(mono_font as usize, Ordering::Relaxed);

            let (lbl_cls, btn_cls, edit_cls) = (to_wide("STATIC"), to_wide("BUTTON"), to_wide("EDIT"));
            let hlbl = CreateWindowExW(
                0, lbl_cls.as_ptr(), to_wide("").as_ptr(),
                WS_CHILD | WS_VISIBLE,
                sb_sc(14, dpi), sb_sc(12, dpi), sb_sc(900, dpi), sb_sc(20, dpi),
                hwnd, ID_STATUS_LBL as *mut c_void, inst, null_mut(),
            );
            SendMessageW(hlbl, WM_SETFONT, ui_font as usize, 1);
            H_STATUS.store(hlbl as usize, Ordering::Relaxed);

            let buttons: &[(usize, &str, i32, i32, i32)] = &[
                (ID_POL_BAL,     "Balanced (EOQ+SLA)",          14,  38, 218),
                (ID_POL_CASH,    "Cash-Saver (Lean)",          240,  38, 218),
                (ID_POL_ZERO,    "Zero-Stockout (99.5%)",      466,  38, 218),
                (ID_POL_PEAK,    "Peak Season (+40%)",         692,  38, 222),
                (ID_LOAD_DEMO,   "Load Demo (24 SKUs)",         14,  72, 174),
                (ID_OPEN_CSV,    "Open CSV...",                196,  72, 174),
                (ID_EXP_SAMPLE,  "Export Sample CSV...",       378,  72, 174),
                (ID_EXP_ORDERS,  "Export Orders CSV...",       560,  72, 174),
                (ID_EXP_REPORT,  "Export Report...",           742,  72, 172),
                (ID_FULL_AUDIT,  "Full Efficiency Audit",       14, 106, 144),
                (ID_PARETO,      "SWAR21 Pareto",              166, 106, 144),
                (ID_FORECAST,    "RLS + ZCBF Forecast",        318, 106, 144),
                (ID_SLOTTING,    "Morton Slot+Waves",          470, 106, 144),
                (ID_HYPERSAT,    "HyperSAT Rules",             622, 106, 144),
                (ID_DEDUP,       "BalTrit64 Dedup",            774, 106, 140),
                (ID_DEADSTOCK,   "Dead-Stock Cash Trap",        14, 140, 294),
                (ID_CONFLICT_SIM,"Simulate Rule Conflict (MUS)",316,140, 300),
                (ID_SELF_TEST,   "Run Self-Test",              624, 140, 290),
            ];
            for &(id, text, x, y, w) in buttons {
                let b = CreateWindowExW(
                    0, btn_cls.as_ptr(), to_wide(text).as_ptr(),
                    WS_CHILD | WS_VISIBLE,
                    sb_sc(x, dpi), sb_sc(y, dpi), sb_sc(w, dpi), sb_sc(26, dpi),
                    hwnd, id as *mut c_void, inst, null_mut(),
                );
                SendMessageW(b, WM_SETFONT, ui_font as usize, 1);
            }

            let hlog = CreateWindowExW(
                0, edit_cls.as_ptr(), to_wide("").as_ptr(),
                WS_CHILD | WS_VISIBLE | WS_BORDER | WS_VSCROLL | WS_HSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_AUTOHSCROLL | ES_READONLY,
                sb_sc(14, dpi), sb_sc(178, dpi), sb_sc(BASE_W - 28, dpi), sb_sc(BASE_H - 220, dpi),
                hwnd, ID_LOG as *mut c_void, inst, null_mut(),
            );
            SendMessageW(hlog, WM_SETFONT, mono_font as usize, 1);
            SendMessageW(hlog, EM_SETLIMITTEXT, 512 * 1024, 0);
            H_LOG.store(hlog as usize, Ordering::Relaxed);

            sb_update_status();
            let initial = with_state(|st| {
                format_full_audit_report(&run_full_stock_audit(&st.skus, st.policy))
            })
            .unwrap_or_default();
            sb_set_log(&initial);

            let mut msg = MSG::default();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            if co_ok {
                CoUninitialize();
            }
            0
        }
    }
}

pub fn stop_other_stock_boost_instances() {
    #[cfg(windows)]
    win_gui::stop_other_instances();
}

pub fn run_stock_boost_gui() -> i32 {
    #[cfg(windows)]
    {
        win_gui::launch_sb_dashboard()
    }
    #[cfg(not(windows))]
    {
        eprintln!("StockBoost GUI requires Windows");
        1
    }
}
