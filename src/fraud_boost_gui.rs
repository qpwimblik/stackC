//! FraudBoost v1.0.0 — Console-Free Per-Monitor DPI v2 Win32 Fraud Investigator Workstation.
//!
//! Zero external crates, zero `.unwrap()` / `.expect()`, full `WM_DPICHANGED` re-layout,
//! taskbar-safe sizing, live Bierman RLS disposition feedback loop, SHA-256 sealed SAR export.

#[cfg(windows)]
mod win_gui {
    use std::ffi::c_void;
    use std::fs;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use crate::fraud_boost_core::{
        analyze_rings_and_morton, check_fraud_policies, demo_fraud_casebook,
        detect_duplicate_invoices, export_case_queue_csv, export_sample_casebook_csv,
        format_dup_invoice_report, format_full_fraud_report, format_pareto_opt_report,
        format_policy_report, format_rings_morton_report, format_rls_drift_report,
        optimize_thresholds_pareto_zcbf, parse_casebook_csv, run_full_fraud_audit, run_self_test,
        score_transactions_rls_s3, seal_evidence_report, FraudPolicy, TxnRecord,
        FRAUD_BOOST_VERSION,
    };
    use crate::ide_win32::{
        to_wide, GetOpenFileNameW, GetSaveFileNameW, UpdateWindow, HWND, LPARAM, LRESULT, MSG,
        OPENFILENAMEW, WNDCLASSEXW, WPARAM,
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

    // Row 1: Policies
    const ID_POL_BAL: usize = 101;
    const ID_POL_ZFP: usize = 102;
    const ID_POL_AML: usize = 103;
    const ID_POL_SAR: usize = 104;

    // Row 2: Data & Sealed Exports
    const ID_LOAD_DEMO: usize = 201;
    const ID_OPEN_CSV: usize = 202;
    const ID_EXP_SAMPLE: usize = 203;
    const ID_EXP_QUEUE: usize = 204;
    const ID_EXP_SAR: usize = 205;

    // Row 3: stackC Engines
    const ID_FULL_AUDIT: usize = 301;
    const ID_OPT_BNB: usize = 302;
    const ID_RLS_S3: usize = 303;
    const ID_RINGS: usize = 304;
    const ID_POLICY: usize = 305;
    const ID_INVOICES: usize = 306;

    // Row 4: Live Analyst Feedback & Forensics
    const ID_MARK_FRAUD: usize = 401;
    const ID_MARK_LEGIT: usize = 402;
    const ID_CONFLICT_SIM: usize = 403;
    const ID_SELF_TEST: usize = 404;

    const ID_STATUS_LBL: usize = 501;
    const ID_LOG: usize = 502;

    const WIN_CLS_NAME: &str = "FraudBoostDashboard";
    const BASE_W: i32 = 960;
    const BASE_H: i32 = 680;

    const FB_LAYOUT: &[(usize, i32, i32, i32, i32)] = &[
        (ID_STATUS_LBL,  14,  12, 920, 20),
        (ID_POL_BAL,     14,  38, 224, 26),
        (ID_POL_ZFP,    246,  38, 224, 26),
        (ID_POL_AML,    478,  38, 224, 26),
        (ID_POL_SAR,    710,  38, 224, 26),
        (ID_LOAD_DEMO,   14,  72, 178, 26),
        (ID_OPEN_CSV,   200,  72, 178, 26),
        (ID_EXP_SAMPLE, 386,  72, 178, 26),
        (ID_EXP_QUEUE,  572,  72, 178, 26),
        (ID_EXP_SAR,    758,  72, 176, 26),
        (ID_FULL_AUDIT,  14, 106, 148, 26),
        (ID_OPT_BNB,    170, 106, 148, 26),
        (ID_RLS_S3,     326, 106, 148, 26),
        (ID_RINGS,      482, 106, 148, 26),
        (ID_POLICY,     638, 106, 148, 26),
        (ID_INVOICES,   794, 106, 140, 26),
        (ID_MARK_FRAUD,  14, 140, 224, 26),
        (ID_MARK_LEGIT, 246, 140, 224, 26),
        (ID_CONFLICT_SIM,478,140, 246, 26),
        (ID_SELF_TEST,  732, 140, 202, 26),
    ];

    #[repr(C)]
    #[derive(Default)]
    struct FbRect { left: i32, top: i32, right: i32, bottom: i32 }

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

    struct FbState {
        txns: Vec<TxnRecord>,
        dataset_label: String,
        policy: FraudPolicy,
        feedback: Vec<(String, bool)>,
        last_report: String,
        last_sha_prefix: String,
    }

    static STATE: Mutex<Option<FbState>> = Mutex::new(None);
    static H_ICON: AtomicUsize = AtomicUsize::new(0);
    static H_LOG: AtomicUsize = AtomicUsize::new(0);
    static H_STATUS: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_UI: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_MONO: AtomicUsize = AtomicUsize::new(0);
    static CUR_DPI: AtomicUsize = AtomicUsize::new(96);

    #[inline]
    fn fb_sc(px: i32, dpi: i32) -> i32 { (px * dpi + 48) / 96 }

    unsafe fn enable_per_monitor_dpi_v2() {
        let u32_mod = GetModuleHandleW(to_wide("user32.dll").as_ptr()) as isize;
        if u32_mod != 0 {
            let sym = GetProcAddress(u32_mod, b"SetProcessDpiAwarenessContext\0".as_ptr());
            if !sym.is_null() {
                let f: extern "system" fn(isize) -> i32 = std::mem::transmute(sym);
                let _ = f(-4);
            }
        }
    }

    unsafe fn fb_query_dpi(hwnd: HWND) -> i32 {
        let u32_mod = GetModuleHandleW(to_wide("user32.dll").as_ptr()) as isize;
        if u32_mod != 0 {
            let sym = GetProcAddress(u32_mod, b"GetDpiForWindow\0".as_ptr());
            if !sym.is_null() {
                let f: extern "system" fn(HWND) -> u32 = std::mem::transmute(sym);
                let d = f(hwnd) as i32;
                if (72..=384).contains(&d) { return d; }
            }
        }
        96
    }

    fn with_state<F, R>(f: F) -> Option<R> where F: FnOnce(&mut FbState) -> R {
        if let Ok(mut guard) = STATE.lock() {
            if let Some(st) = guard.as_mut() { return Some(f(st)); }
        }
        None
    }

    unsafe fn fb_set_log(text: &str) {
        with_state(|st| st.last_report = text.to_string());
        let h = H_LOG.load(Ordering::Relaxed) as HWND;
        if !h.is_null() {
            let crlf = text.replace("\r\n", "\n").replace('\n', "\r\n");
            SetWindowTextW(h, to_wide(&crlf).as_ptr());
        }
    }

    unsafe fn fb_update_status() {
        let h = H_STATUS.load(Ordering::Relaxed) as HWND;
        if h.is_null() { return; }
        let text = with_state(|st| {
            format!(
                "Casebook: {} ({} txns)  |  Policy: {}  |  RLS Feedback: {}  |  Seal: {}...",
                st.dataset_label, st.txns.len(), st.policy.label(), st.feedback.len(), st.last_sha_prefix
            )
        }).unwrap_or_else(|| format!("FraudBoost v{FRAUD_BOOST_VERSION}"));
        SetWindowTextW(h, to_wide(&text).as_ptr());
    }

    unsafe fn fb_open_csv(hwnd: HWND) -> Option<String> {
        let mut buf = vec![0u16; 512];
        let filter = to_wide("CSV Casebook Files (*.csv)\0*.csv\0All Files (*.*)\0*.*\0\0");
        let title = to_wide("Open Fraud Transaction Casebook CSV");
        let mut ofn = OPENFILENAMEW {
            lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
            hwndOwner: hwnd, hInstance: null_mut(), lpstrFilter: filter.as_ptr(),
            lpstrCustomFilter: null_mut(), nMaxCustFilter: 0, nFilterIndex: 1,
            lpstrFile: buf.as_mut_ptr(), nMaxFile: buf.len() as u32,
            lpstrFileTitle: null_mut(), nMaxFileTitle: 0, lpstrInitialDir: null(),
            lpstrTitle: title.as_ptr(), Flags: OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
            nFileOffset: 0, nFileExtension: 0, lpstrDefExt: null(), lCustData: 0,
            lpfnHook: null(), lpTemplateName: null(), pvReserved: null_mut(), dwReserved: 0, FlagsEx: 0,
        };
        if GetOpenFileNameW(&mut ofn) != 0 {
            let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            Some(String::from_utf16_lossy(&buf[..end]))
        } else { None }
    }

    unsafe fn fb_save_dlg(hwnd: HWND, def_name: &str, filter_spec: &str, def_ext: &str, dlg_title: &str) -> Option<String> {
        let mut buf = vec![0u16; 512];
        let w = to_wide(def_name);
        let n = w.len().min(buf.len());
        buf[..n].copy_from_slice(&w[..n]);
        let filter = to_wide(filter_spec);
        let ext = to_wide(def_ext);
        let title = to_wide(dlg_title);
        let mut ofn = OPENFILENAMEW {
            lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
            hwndOwner: hwnd, hInstance: null_mut(), lpstrFilter: filter.as_ptr(),
            lpstrCustomFilter: null_mut(), nMaxCustFilter: 0, nFilterIndex: 1,
            lpstrFile: buf.as_mut_ptr(), nMaxFile: buf.len() as u32,
            lpstrFileTitle: null_mut(), nMaxFileTitle: 0, lpstrInitialDir: null(),
            lpstrTitle: title.as_ptr(), Flags: OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
            nFileOffset: 0, nFileExtension: 0, lpstrDefExt: ext.as_ptr(), lCustData: 0,
            lpfnHook: null(), lpTemplateName: null(), pvReserved: null_mut(), dwReserved: 0, FlagsEx: 0,
        };
        if GetSaveFileNameW(&mut ofn) != 0 {
            let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            Some(String::from_utf16_lossy(&buf[..end]))
        } else { None }
    }

    unsafe fn fb_relayout_dpi(hwnd: HWND, dpi: i32) {
        let old_ui = H_FONT_UI.load(Ordering::Relaxed) as *mut c_void;
        let old_mono = H_FONT_MONO.load(Ordering::Relaxed) as *mut c_void;
        let new_ui = CreateFontW(-fb_sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
        let new_mono = CreateFontW(-fb_sc(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
        let use_ui = if !new_ui.is_null() { new_ui } else { old_ui };
        let use_mono = if !new_mono.is_null() { new_mono } else { old_mono };
        for &(id, x, y, w, h) in FB_LAYOUT {
            let hc = GetDlgItem(hwnd, id as i32);
            if !hc.is_null() {
                MoveWindow(hc, fb_sc(x, dpi), fb_sc(y, dpi), fb_sc(w, dpi), fb_sc(h, dpi), 1);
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

    fn apply_top_pending_disposition(mark_fraud: bool) -> String {
        with_state(|st| {
            let rls_before = score_transactions_rls_s3(&st.txns, &st.feedback);
            let mut candidates: Vec<_> = rls_before.scores.iter()
                .filter(|s| s.label == "UNKNOWN")
                .collect();
            candidates.sort_by(|a, b| b.combined_risk.partial_cmp(&a.combined_risk).unwrap_or(std::cmp::Ordering::Equal));
            let Some(top) = candidates.first() else {
                return "All UNKNOWN pending cases have already been dispositioned!\nClick 'Load Demo (36 Txns)' to reset feedback.".to_string();
            };
            let tid = top.txn_id.clone();
            let amt = top.amount_usd;
            let w_before = rls_before.final_weights;
            st.feedback.push((tid.clone(), mark_fraud));
            let audit = run_full_fraud_audit(&st.txns, st.policy, &st.feedback);
            st.last_sha_prefix = audit.sealed_sha256[..12.min(audit.sealed_sha256.len())].to_string();
            let w_after = audit.rls.final_weights;
            format!(
                "=== LIVE ANALYST DISPOSITION RECORDED ===\n\
                 Case Marked  : {tid} (${amt:.2}) -> {}\n\
                 RLS Updates  : {} -> {}  (total analyst overrides: {})\n\
                 Weights Δ    : [{:+.3}, {:+.3}, {:+.3}, {:+.3}, {:+.3}, {:+.3}]\n\n{}",
                if mark_fraud { "CONFIRMED_FRAUD" } else { "LEGITIMATE" },
                rls_before.online_updates, audit.rls.online_updates, st.feedback.len(),
                w_after[0] - w_before[0], w_after[1] - w_before[1], w_after[2] - w_before[2],
                w_after[3] - w_before[3], w_after[4] - w_before[4], w_after[5] - w_before[5],
                format_full_fraud_report(&audit)
            )
        }).unwrap_or_default()
    }

    unsafe fn fb_handle_command(hwnd: HWND, id: usize) {
        let refresh = || {
            with_state(|st| {
                let audit = run_full_fraud_audit(&st.txns, st.policy, &st.feedback);
                st.last_sha_prefix = audit.sealed_sha256[..12.min(audit.sealed_sha256.len())].to_string();
                format_full_fraud_report(&audit)
            }).unwrap_or_default()
        };
        match id {
            ID_POL_BAL | ID_POL_ZFP | ID_POL_AML | ID_POL_SAR => {
                let pol = match id {
                    ID_POL_ZFP => FraudPolicy::ZeroFalseDecline,
                    ID_POL_AML => FraudPolicy::HighSecurityAml,
                    ID_POL_SAR => FraudPolicy::AuditForensics,
                    _ => FraudPolicy::BalancedOps,
                };
                with_state(|st| st.policy = pol);
                let txt = refresh();
                fb_update_status();
                fb_set_log(&txt);
            }
            ID_LOAD_DEMO => {
                with_state(|st| {
                    st.txns = demo_fraud_casebook();
                    st.dataset_label = "Demo 36-Txn Casebook".to_string();
                    st.feedback.clear();
                });
                let txt = refresh();
                fb_update_status();
                fb_set_log(&txt);
            }
            ID_OPEN_CSV => {
                if let Some(path) = fb_open_csv(hwnd) {
                    match fs::read_to_string(&path) {
                        Ok(raw) => match parse_casebook_csv(&raw) {
                            Ok(txns) => {
                                let name = std::path::Path::new(&path)
                                    .file_name().and_then(|n| n.to_str()).unwrap_or(&path).to_string();
                                with_state(|st| {
                                    st.txns = txns;
                                    st.dataset_label = name;
                                    st.feedback.clear();
                                });
                                let txt = refresh();
                                fb_update_status();
                                fb_set_log(&txt);
                            }
                            Err(e) => fb_set_log(&format!("CSV PARSE ERROR: {e}")),
                        },
                        Err(e) => fb_set_log(&format!("FILE READ ERROR: {path}\n{e}")),
                    }
                }
            }
            ID_EXP_SAMPLE => {
                if let Some(path) = fb_save_dlg(hwnd, "sample_fraud_casebook.csv", "CSV Files (*.csv)\0*.csv\0All Files (*.*)\0*.*\0\0", "csv", "Export Sample Fraud Casebook CSV") {
                    match fs::write(&path, export_sample_casebook_csv(&demo_fraud_casebook())) {
                        Ok(()) => fb_set_log(&format!("Exported 36-transaction sample casebook CSV to:\n  {path}")),
                        Err(e) => fb_set_log(&format!("EXPORT ERROR: {e}")),
                    }
                }
            }
            ID_EXP_QUEUE => {
                if let Some(path) = fb_save_dlg(hwnd, "fraud_boost_queue.csv", "CSV Files (*.csv)\0*.csv\0All Files (*.*)\0*.*\0\0", "csv", "Export Prioritized Investigation Queue CSV") {
                    let csv = with_state(|st| {
                        let rls = score_transactions_rls_s3(&st.txns, &st.feedback);
                        let opt = optimize_thresholds_pareto_zcbf(&st.txns, &rls, st.policy);
                        export_case_queue_csv(&opt)
                    }).unwrap_or_default();
                    match fs::write(&path, csv) {
                        Ok(()) => fb_set_log(&format!("Exported prioritized fraud queue CSV to:\n  {path}")),
                        Err(e) => fb_set_log(&format!("EXPORT ERROR: {e}")),
                    }
                }
            }
            ID_EXP_SAR => {
                if let Some(path) = fb_save_dlg(hwnd, "fraud_boost_sar_sealed.txt", "Text Reports (*.txt)\0*.txt\0All Files (*.*)\0*.*\0\0", "txt", "Export SHA-256 Sealed SAR Report") {
                    let rep = with_state(|st| st.last_report.clone()).unwrap_or_default();
                    let (sealed, digest) = seal_evidence_report(&rep);
                    match fs::write(&path, &sealed) {
                        Ok(()) => fb_set_log(&format!("Exported SHA-256 tamper-sealed SAR evidence packet:\n  {path}\n  SHA-256: {digest}\n\nVerify offline with: fraud_boost verify-seal \"{path}\"")),
                        Err(e) => fb_set_log(&format!("EXPORT ERROR: {e}")),
                    }
                }
            }
            ID_FULL_AUDIT => {
                let txt = refresh();
                fb_update_status();
                fb_set_log(&txt);
            }
            ID_OPT_BNB => {
                let txt = with_state(|st| {
                    let rls = score_transactions_rls_s3(&st.txns, &st.feedback);
                    format_pareto_opt_report(&optimize_thresholds_pareto_zcbf(&st.txns, &rls, st.policy))
                }).unwrap_or_default();
                fb_set_log(&txt);
            }
            ID_RLS_S3 => {
                let txt = with_state(|st| format_rls_drift_report(&score_transactions_rls_s3(&st.txns, &st.feedback))).unwrap_or_default();
                fb_set_log(&txt);
            }
            ID_RINGS => {
                let txt = with_state(|st| format_rings_morton_report(&analyze_rings_and_morton(&st.txns))).unwrap_or_default();
                fb_set_log(&txt);
            }
            ID_POLICY => {
                let txt = with_state(|st| {
                    let rls = score_transactions_rls_s3(&st.txns, &st.feedback);
                    let opt = optimize_thresholds_pareto_zcbf(&st.txns, &rls, st.policy);
                    format_policy_report(&check_fraud_policies(&opt, false))
                }).unwrap_or_default();
                fb_set_log(&txt);
            }
            ID_INVOICES => {
                let txt = with_state(|st| format_dup_invoice_report(&detect_duplicate_invoices(&st.txns))).unwrap_or_default();
                fb_set_log(&txt);
            }
            ID_MARK_FRAUD => {
                let txt = apply_top_pending_disposition(true);
                fb_update_status();
                fb_set_log(&txt);
            }
            ID_MARK_LEGIT => {
                let txt = apply_top_pending_disposition(false);
                fb_update_status();
                fb_set_log(&txt);
            }
            ID_CONFLICT_SIM => {
                let txt = with_state(|st| {
                    let rls = score_transactions_rls_s3(&st.txns, &st.feedback);
                    let opt = optimize_thresholds_pareto_zcbf(&st.txns, &rls, st.policy);
                    format_policy_report(&check_fraud_policies(&opt, true))
                }).unwrap_or_default();
                fb_set_log(&txt);
            }
            ID_SELF_TEST => {
                let (ok, summary) = run_self_test();
                fb_set_log(&format!(
                    "=== FRAUDBOOST v{FRAUD_BOOST_VERSION} SELF-TEST ===\nResult: {}\n\n{summary}",
                    if ok { "ALL PASS" } else { "FAILED" }
                ));
            }
            _ => {}
        }
    }

    unsafe extern "system" fn fb_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        match msg {
            WM_SIZE => {
                let cw = (lparam & 0xFFFF) as i32;
                let ch = ((lparam >> 16) & 0xFFFF) as i32;
                let dpi = CUR_DPI.load(Ordering::Relaxed) as i32;
                let hlog = H_LOG.load(Ordering::Relaxed) as HWND;
                if !hlog.is_null() {
                    let pad = fb_sc(14, dpi);
                    let top = fb_sc(178, dpi);
                    MoveWindow(hlog, pad, top, (cw - 2 * pad).max(160), (ch - top - pad).max(120), 1);
                }
                0
            }
            WM_DPICHANGED => {
                let new_dpi = (wparam & 0xFFFF) as i32;
                if (72..=384).contains(&new_dpi) {
                    CUR_DPI.store(new_dpi as usize, Ordering::Relaxed);
                    fb_relayout_dpi(hwnd, new_dpi);
                    if lparam != 0 {
                        let r = &*(lparam as *const FbRect);
                        MoveWindow(hwnd, r.left, r.top, (r.right - r.left).max(480), (r.bottom - r.top).max(360), 1);
                    }
                    UpdateWindow(hwnd);
                }
                0
            }
            WM_COMMAND => {
                if ((wparam >> 16) & 0xFFFF) == BN_CLICKED {
                    fb_handle_command(hwnd, wparam & 0xFFFF);
                }
                0
            }
            WM_DESTROY => {
                let hi = H_ICON.swap(0, Ordering::Relaxed) as *mut c_void;
                if !hi.is_null() { DestroyIcon(hi); }
                let fu = H_FONT_UI.swap(0, Ordering::Relaxed) as *mut c_void;
                if !fu.is_null() { DeleteObject(fu); }
                let fm = H_FONT_MONO.swap(0, Ordering::Relaxed) as *mut c_void;
                if !fm.is_null() { DeleteObject(fm); }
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
            if !h.is_null() { PostMessageW(h, WM_CLOSE, 0, 0); }
        }
    }

    pub fn launch_fb_dashboard() -> i32 {
        unsafe {
            let mut pids = [0u32; 4];
            if GetConsoleProcessList(pids.as_mut_ptr(), pids.len() as u32) == 1 {
                FreeConsole();
            }
            enable_per_monitor_dpi_v2();
            let co_ok = CoInitializeEx(null_mut(), 2) >= 0;

            if let Ok(mut guard) = STATE.lock() {
                *guard = Some(FbState {
                    txns: demo_fraud_casebook(),
                    dataset_label: "Demo 36-Txn Casebook".to_string(),
                    policy: FraudPolicy::BalancedOps,
                    feedback: Vec::new(),
                    last_report: String::new(),
                    last_sha_prefix: "pending".to_string(),
                });
            }

            let inst = GetModuleHandleW(null());
            let cls = to_wide(WIN_CLS_NAME);
            let ico_path = std::env::current_exe().ok()
                .and_then(|p| p.parent().map(|d| d.join("FraudBoost.ico")))
                .filter(|p| p.is_file());
            let hico = ico_path
                .map(|p| LoadImageW(null_mut(), to_wide(&p.display().to_string()).as_ptr(), 1, 0, 0, 0x0010 | 0x0040))
                .unwrap_or(null_mut());
            H_ICON.store(hico as usize, Ordering::Relaxed);

            let title = to_wide(&format!(
                "FraudBoost v{FRAUD_BOOST_VERSION} — Offline Fraud Detection & Forensic Workstation"
            ));
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 3, lpfnWndProc: fb_wnd_proc, cbClsExtra: 0, cbWndExtra: 0,
                hInstance: inst, hIcon: hico, hCursor: LoadCursorW(null_mut(), 32512 as *const u16),
                hbrBackground: 16 as *mut c_void, lpszMenuName: null(), lpszClassName: cls.as_ptr(), hIconSm: hico,
            };
            RegisterClassExW(&wc);

            let hwnd = CreateWindowExW(
                0, cls.as_ptr(), title.as_ptr(), WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                CW_USEDEFAULT, CW_USEDEFAULT, BASE_W, BASE_H, null_mut(), null_mut(), inst, null_mut(),
            );
            if hwnd.is_null() { if co_ok { CoUninitialize(); } return 1; }

            let raw_dpi = fb_query_dpi(hwnd);
            let mut wa = FbRect::default();
            let (work_l, work_t, work_w, work_h) = if SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut wa as *mut FbRect).cast(), 0) != 0
                && wa.right > wa.left && wa.bottom > wa.top
            { (wa.left, wa.top, wa.right - wa.left, wa.bottom - wa.top) }
            else { (0, 0, GetSystemMetrics(0).max(640), GetSystemMetrics(1).max(480)) };
            let dpi = raw_dpi.min(((work_w - 24) * 96 / BASE_W).max(72)).min(((work_h - 24) * 96 / BASE_H).max(72));
            CUR_DPI.store(dpi as usize, Ordering::Relaxed);
            let win_w = fb_sc(BASE_W, dpi).min((work_w - 16).max(600));
            let win_h = fb_sc(BASE_H, dpi).min((work_h - 16).max(420));
            MoveWindow(hwnd, work_l + ((work_w - win_w) / 2).max(0), work_t + ((work_h - win_h) / 2).max(0), win_w, win_h, 0);

            let ui_font = CreateFontW(-fb_sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
            let mono_font = CreateFontW(-fb_sc(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
            H_FONT_UI.store(ui_font as usize, Ordering::Relaxed);
            H_FONT_MONO.store(mono_font as usize, Ordering::Relaxed);

            let (lbl_cls, btn_cls, edit_cls) = (to_wide("STATIC"), to_wide("BUTTON"), to_wide("EDIT"));
            let hlbl = CreateWindowExW(0, lbl_cls.as_ptr(), to_wide("").as_ptr(), WS_CHILD | WS_VISIBLE,
                fb_sc(14, dpi), fb_sc(12, dpi), fb_sc(920, dpi), fb_sc(20, dpi), hwnd, ID_STATUS_LBL as *mut c_void, inst, null_mut());
            SendMessageW(hlbl, WM_SETFONT, ui_font as usize, 1);
            H_STATUS.store(hlbl as usize, Ordering::Relaxed);

            let buttons: &[(usize, &str, i32, i32, i32)] = &[
                (ID_POL_BAL,      "Balanced Ops",                 14,  38, 224),
                (ID_POL_ZFP,      "Zero False-Decline (VIP)",    246,  38, 224),
                (ID_POL_AML,      "High-Security AML",           478,  38, 224),
                (ID_POL_SAR,      "Audit / SAR Forensics",       710,  38, 224),
                (ID_LOAD_DEMO,    "Load Demo (36 Txns)",          14,  72, 178),
                (ID_OPEN_CSV,     "Open CSV...",                 200,  72, 178),
                (ID_EXP_SAMPLE,   "Export Sample CSV...",        386,  72, 178),
                (ID_EXP_QUEUE,    "Export Queue CSV...",         572,  72, 178),
                (ID_EXP_SAR,      "Export Sealed SAR...",        758,  72, 176),
                (ID_FULL_AUDIT,   "Full Fraud Audit",             14, 106, 148),
                (ID_OPT_BNB,      "SWAR21 + Conic BnB",          170, 106, 148),
                (ID_RLS_S3,       "RLS + S3 Drift",              326, 106, 148),
                (ID_RINGS,        "Rings + Morton23",            482, 106, 148),
                (ID_POLICY,       "HyperSAT Policy",             638, 106, 148),
                (ID_INVOICES,     "BalTrit64 Invoices",          794, 106, 140),
                (ID_MARK_FRAUD,   "Mark Top Case FRAUD (+RLS)",   14, 140, 224),
                (ID_MARK_LEGIT,   "Mark Top Case LEGIT (+RLS)",  246, 140, 224),
                (ID_CONFLICT_SIM, "Simulate VIP Conflict (MUS)", 478, 140, 246),
                (ID_SELF_TEST,    "Run Self-Test",               732, 140, 202),
            ];
            for &(id, text, x, y, w) in buttons {
                let b = CreateWindowExW(0, btn_cls.as_ptr(), to_wide(text).as_ptr(), WS_CHILD | WS_VISIBLE,
                    fb_sc(x, dpi), fb_sc(y, dpi), fb_sc(w, dpi), fb_sc(26, dpi), hwnd, id as *mut c_void, inst, null_mut());
                SendMessageW(b, WM_SETFONT, ui_font as usize, 1);
            }

            let hlog = CreateWindowExW(0, edit_cls.as_ptr(), to_wide("").as_ptr(),
                WS_CHILD | WS_VISIBLE | WS_BORDER | WS_VSCROLL | WS_HSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_AUTOHSCROLL | ES_READONLY,
                fb_sc(14, dpi), fb_sc(178, dpi), fb_sc(BASE_W - 28, dpi), fb_sc(BASE_H - 220, dpi), hwnd, ID_LOG as *mut c_void, inst, null_mut());
            SendMessageW(hlog, WM_SETFONT, mono_font as usize, 1);
            SendMessageW(hlog, EM_SETLIMITTEXT, 512 * 1024, 0);
            H_LOG.store(hlog as usize, Ordering::Relaxed);

            let initial = with_state(|st| {
                let audit = run_full_fraud_audit(&st.txns, st.policy, &st.feedback);
                st.last_sha_prefix = audit.sealed_sha256[..12.min(audit.sealed_sha256.len())].to_string();
                format_full_fraud_report(&audit)
            }).unwrap_or_default();
            fb_update_status();
            fb_set_log(&initial);

            let mut msg = MSG::default();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 { TranslateMessage(&msg); DispatchMessageW(&msg); }
            if co_ok { CoUninitialize(); }
            0
        }
    }
}

pub fn stop_other_fraud_boost_instances() {
    #[cfg(windows)]
    win_gui::stop_other_instances();
}

pub fn run_fraud_boost_gui() -> i32 {
    #[cfg(windows)] { win_gui::launch_fb_dashboard() }
    #[cfg(not(windows))] { eprintln!("FraudBoost GUI requires Windows"); 1 }
}
