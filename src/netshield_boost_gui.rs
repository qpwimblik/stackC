//! NetShieldBoost v1.0.0 — Console-Free Per-Monitor DPI v2 Win32 Dashboard.

#[cfg(windows)]
mod win_gui {
    use std::ffi::c_void;
    use std::fs;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use crate::ide_win32::{
        to_wide, GetSaveFileNameW, UpdateWindow, HWND, LPARAM, LRESULT, MSG, OPENFILENAMEW,
        WNDCLASSEXW, WPARAM,
    };
    use crate::netshield_boost_core::{
        audit_windows_net_posture, check_network_policies, export_hardening_script,
        format_ddos_report, format_mtd_report, format_policy_report, format_posture_report,
        format_timing_report, format_triage_report, generate_mtd_epoch_schedule, run_self_test,
        seal_netshield_report, simulate_adaptive_triage, simulate_ddos_defense,
        simulate_timing_defense, NETSHIELD_BOOST_VERSION,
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

    const ID_AUDIT: usize = 101;
    const ID_DDOS: usize = 102;
    const ID_TRIAGE: usize = 103;
    const ID_TIMING: usize = 104;
    const ID_MTD: usize = 105;
    const ID_POLICY: usize = 201;
    const ID_SCRIPT: usize = 202;
    const ID_CERT: usize = 203;
    const ID_SELF_TEST: usize = 204;
    const ID_STATUS_LBL: usize = 501;
    const ID_LOG: usize = 502;

    const WIN_CLS_NAME: &str = "NetShieldBoostDashboard";
    const BASE_W: i32 = 960;
    const BASE_H: i32 = 660;
    const NS_LAYOUT: &[(usize, i32, i32, i32, i32)] = &[
        (ID_STATUS_LBL, 14, 12, 920, 20),
        (ID_AUDIT,      14, 40, 178, 28),
        (ID_DDOS,      200, 40, 178, 28),
        (ID_TRIAGE,    386, 40, 178, 28),
        (ID_TIMING,    572, 40, 178, 28),
        (ID_MTD,       758, 40, 176, 28),
        (ID_POLICY,     14, 76, 224, 28),
        (ID_SCRIPT,    246, 76, 224, 28),
        (ID_CERT,      478, 76, 224, 28),
        (ID_SELF_TEST, 710, 76, 224, 28),
    ];

    #[repr(C)] #[derive(Default)] struct NsRect { left: i32, top: i32, right: i32, bottom: i32 }
    #[link(name = "kernel32")] extern "system" { fn GetModuleHandleW(n: *const u16) -> *mut c_void; fn GetProcAddress(h: isize, s: *const u8) -> *const c_void; fn GetConsoleProcessList(l: *mut u32, c: u32) -> u32; fn FreeConsole() -> i32; }
    #[link(name = "user32")] extern "system" {
        fn RegisterClassExW(wc: *const WNDCLASSEXW) -> u16;
        fn CreateWindowExW(ex: u32, cls: *const u16, n: *const u16, st: u32, x: i32, y: i32, w: i32, h: i32, p: HWND, m: *mut c_void, i: *mut c_void, pr: *mut c_void) -> HWND;
        fn DefWindowProcW(h: HWND, m: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn GetMessageW(m: *mut MSG, h: HWND, a: u32, b: u32) -> i32;
        fn TranslateMessage(m: *const MSG) -> i32;
        fn DispatchMessageW(m: *const MSG) -> LRESULT;
        fn PostQuitMessage(c: i32);
        fn PostMessageW(h: HWND, m: u32, wp: WPARAM, lp: LPARAM) -> i32;
        fn FindWindowW(cls: *const u16, t: *const u16) -> HWND;
        fn SetWindowTextW(h: HWND, t: *const u16) -> i32;
        fn SendMessageW(h: HWND, m: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn MoveWindow(h: HWND, x: i32, y: i32, w: i32, hh: i32, r: i32) -> i32;
        fn GetDlgItem(h: HWND, id: i32) -> HWND;
        fn LoadCursorW(i: *mut c_void, n: *const u16) -> *mut c_void;
        fn LoadImageW(i: *mut c_void, n: *const u16, ty: u32, cx: i32, cy: i32, l: u32) -> *mut c_void;
        fn DestroyIcon(h: *mut c_void) -> i32;
        fn GetSystemMetrics(i: i32) -> i32;
        fn SystemParametersInfoW(a: u32, p: u32, pv: *mut c_void, wi: u32) -> i32;
    }
    #[link(name = "gdi32")] extern "system" { fn CreateFontW(h: i32, w: i32, e: i32, o: i32, wt: i32, it: u32, ul: u32, st: u32, cs: u32, op: u32, cp: u32, q: u32, pf: u32, f: *const u16) -> *mut c_void; fn DeleteObject(o: *mut c_void) -> i32; }
    #[link(name = "ole32")] extern "system" { fn CoInitializeEx(r: *mut c_void, c: u32) -> i32; fn CoUninitialize(); }

    static LAST_REPORT: Mutex<String> = Mutex::new(String::new());
    static H_ICON: AtomicUsize = AtomicUsize::new(0);
    static H_LOG: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_UI: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_MONO: AtomicUsize = AtomicUsize::new(0);
    static CUR_DPI: AtomicUsize = AtomicUsize::new(96);

    #[inline] fn sc(px: i32, dpi: i32) -> i32 { (px * dpi + 48) / 96 }
    unsafe fn enable_dpi_v2() { let m = GetModuleHandleW(to_wide("user32.dll").as_ptr()) as isize; if m != 0 { let p = GetProcAddress(m, b"SetProcessDpiAwarenessContext\0".as_ptr()); if !p.is_null() { let f: extern "system" fn(isize) -> i32 = std::mem::transmute(p); let _ = f(-4); } } }
    unsafe fn query_dpi(h: HWND) -> i32 { let m = GetModuleHandleW(to_wide("user32.dll").as_ptr()) as isize; if m != 0 { let p = GetProcAddress(m, b"GetDpiForWindow\0".as_ptr()); if !p.is_null() { let f: extern "system" fn(HWND) -> u32 = std::mem::transmute(p); let d = f(h) as i32; if (72..=384).contains(&d) { return d; } } } 96 }
    unsafe fn set_log(text: &str) { if let Ok(mut g) = LAST_REPORT.lock() { *g = text.to_string(); } let h = H_LOG.load(Ordering::Relaxed) as HWND; if !h.is_null() { SetWindowTextW(h, to_wide(&text.replace("\r\n", "\n").replace('\n', "\r\n")).as_ptr()); } }

    unsafe fn save_dlg(hwnd: HWND, def: &str, filter_s: &str, ext_s: &str, title_s: &str) -> Option<String> {
        let mut buf = vec![0u16; 512]; let w = to_wide(def); buf[..w.len().min(512)].copy_from_slice(&w[..w.len().min(512)]);
        let filter = to_wide(filter_s); let ext = to_wide(ext_s); let title = to_wide(title_s);
        let mut ofn = OPENFILENAMEW {
            lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32, hwndOwner: hwnd, hInstance: null_mut(),
            lpstrFilter: filter.as_ptr(), lpstrCustomFilter: null_mut(), nMaxCustFilter: 0, nFilterIndex: 1,
            lpstrFile: buf.as_mut_ptr(), nMaxFile: buf.len() as u32, lpstrFileTitle: null_mut(), nMaxFileTitle: 0,
            lpstrInitialDir: null(), lpstrTitle: title.as_ptr(), Flags: OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
            nFileOffset: 0, nFileExtension: 0, lpstrDefExt: ext.as_ptr(), lCustData: 0, lpfnHook: null(), lpTemplateName: null(),
            pvReserved: null_mut(), dwReserved: 0, FlagsEx: 0,
        };
        if GetSaveFileNameW(&mut ofn) != 0 { let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len()); Some(String::from_utf16_lossy(&buf[..end])) } else { None }
    }

    unsafe fn relayout(hwnd: HWND, dpi: i32) {
        let ou = H_FONT_UI.load(Ordering::Relaxed) as *mut c_void; let om = H_FONT_MONO.load(Ordering::Relaxed) as *mut c_void;
        let nu = CreateFontW(-sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
        let nm = CreateFontW(-sc(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
        let uu = if !nu.is_null() { nu } else { ou }; let um = if !nm.is_null() { nm } else { om };
        for &(id, x, y, w, h) in NS_LAYOUT { let hc = GetDlgItem(hwnd, id as i32); if !hc.is_null() { MoveWindow(hc, sc(x, dpi), sc(y, dpi), sc(w, dpi), sc(h, dpi), 1); if !uu.is_null() { SendMessageW(hc, WM_SETFONT, uu as usize, 1); } } }
        let hl = H_LOG.load(Ordering::Relaxed) as HWND; if !hl.is_null() && !um.is_null() { SendMessageW(hl, WM_SETFONT, um as usize, 1); }
        if !nu.is_null() { H_FONT_UI.store(nu as usize, Ordering::Relaxed); if !ou.is_null() { DeleteObject(ou); } }
        if !nm.is_null() { H_FONT_MONO.store(nm as usize, Ordering::Relaxed); if !om.is_null() { DeleteObject(om); } }
    }

    unsafe fn handle_cmd(hwnd: HWND, id: usize) {
        match id {
            ID_AUDIT => set_log(&format_posture_report(&audit_windows_net_posture())),
            ID_DDOS => set_log(&format_ddos_report(&simulate_ddos_defense())),
            ID_TRIAGE => set_log(&format_triage_report(&simulate_adaptive_triage())),
            ID_TIMING => set_log(&format_timing_report(&simulate_timing_defense())),
            ID_MTD => set_log(&format_mtd_report(&generate_mtd_epoch_schedule(10))),
            ID_POLICY => set_log(&format_policy_report(&check_network_policies(true))),
            ID_SCRIPT => if let Some(p) = save_dlg(hwnd, "netshield_harden.ps1", "PowerShell (*.ps1)\0*.ps1\0All (*.*)\0*.*\0\0", "ps1", "Export Reversible Hardening Script") {
                match fs::write(&p, export_hardening_script()) { Ok(()) => set_log(&format!("Exported reversible hardening script to:\n  {p}\n\nReview and run with -Revert anytime to undo.")), Err(e) => set_log(&format!("ERROR: {e}")) }
            },
            ID_CERT => if let Some(p) = save_dlg(hwnd, "netshield_cert.txt", "Text (*.txt)\0*.txt\0All (*.*)\0*.*\0\0", "txt", "Export SHA-256 Posture Certificate") {
                let body = LAST_REPORT.lock().map(|g| g.clone()).unwrap_or_default();
                let (sealed, h) = seal_netshield_report(&body);
                match fs::write(&p, sealed) { Ok(()) => set_log(&format!("Saved SHA-256 posture certificate:\n  {p}\n  SHA-256: {h}")), Err(e) => set_log(&format!("ERROR: {e}")) }
            },
            ID_SELF_TEST => { let (ok, m) = run_self_test(); set_log(&format!("=== NETSHIELDBOOST v{NETSHIELD_BOOST_VERSION} SELF-TEST ===\nResult: {}\n\n{m}", if ok { "ALL PASS" } else { "FAILED" })); }
            _ => {}
        }
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            WM_SIZE => { let cw = (lp & 0xFFFF) as i32; let ch = ((lp >> 16) & 0xFFFF) as i32; let d = CUR_DPI.load(Ordering::Relaxed) as i32; let hl = H_LOG.load(Ordering::Relaxed) as HWND; if !hl.is_null() { MoveWindow(hl, sc(14, d), sc(118, d), (cw - 2 * sc(14, d)).max(160), (ch - sc(118, d) - sc(14, d)).max(120), 1); } 0 }
            WM_DPICHANGED => { let d = (wp & 0xFFFF) as i32; if (72..=384).contains(&d) { CUR_DPI.store(d as usize, Ordering::Relaxed); relayout(hwnd, d); if lp != 0 { let r = &*(lp as *const NsRect); MoveWindow(hwnd, r.left, r.top, (r.right - r.left).max(480), (r.bottom - r.top).max(360), 1); } UpdateWindow(hwnd); } 0 }
            WM_COMMAND => { if ((wp >> 16) & 0xFFFF) == BN_CLICKED { handle_cmd(hwnd, wp & 0xFFFF); } 0 }
            WM_DESTROY => { let hi = H_ICON.swap(0, Ordering::Relaxed) as *mut c_void; if !hi.is_null() { DestroyIcon(hi); } let fu = H_FONT_UI.swap(0, Ordering::Relaxed) as *mut c_void; if !fu.is_null() { DeleteObject(fu); } let fm = H_FONT_MONO.swap(0, Ordering::Relaxed) as *mut c_void; if !fm.is_null() { DeleteObject(fm); } PostQuitMessage(0); 0 }
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
    }

    pub fn stop_other_instances() { unsafe { let h = FindWindowW(to_wide(WIN_CLS_NAME).as_ptr(), null()); if !h.is_null() { PostMessageW(h, WM_CLOSE, 0, 0); } } }

    pub fn launch_ns_dashboard() -> i32 {
        unsafe {
            let mut pids = [0u32; 4]; if GetConsoleProcessList(pids.as_mut_ptr(), 4) == 1 { FreeConsole(); }
            enable_dpi_v2(); let co_ok = CoInitializeEx(null_mut(), 2) >= 0;
            let inst = GetModuleHandleW(null()); let cls = to_wide(WIN_CLS_NAME);
            let hico = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("NetShieldBoost.ico"))).filter(|p| p.is_file())
                .map(|p| LoadImageW(null_mut(), to_wide(&p.display().to_string()).as_ptr(), 1, 0, 0, 0x10 | 0x40)).unwrap_or(null_mut());
            H_ICON.store(hico as usize, Ordering::Relaxed);
            let wc = WNDCLASSEXW { cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32, style: 3, lpfnWndProc: wnd_proc, cbClsExtra: 0, cbWndExtra: 0, hInstance: inst, hIcon: hico, hCursor: LoadCursorW(null_mut(), 32512 as *const u16), hbrBackground: 16 as *mut c_void, lpszMenuName: null(), lpszClassName: cls.as_ptr(), hIconSm: hico };
            RegisterClassExW(&wc);
            let hwnd = CreateWindowExW(0, cls.as_ptr(), to_wide(&format!("NetShieldBoost v{NETSHIELD_BOOST_VERSION} — Timing Privacy & Stateless LHL DDoS Defender")).as_ptr(), WS_OVERLAPPEDWINDOW | WS_VISIBLE, CW_USEDEFAULT, CW_USEDEFAULT, BASE_W, BASE_H, null_mut(), null_mut(), inst, null_mut());
            if hwnd.is_null() { if co_ok { CoUninitialize(); } return 1; }
            let raw_dpi = query_dpi(hwnd); let mut wa = NsRect::default();
            let (wl, wt, ww, wh) = if SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut wa as *mut NsRect).cast(), 0) != 0 && wa.right > wa.left { (wa.left, wa.top, wa.right - wa.left, wa.bottom - wa.top) } else { (0, 0, GetSystemMetrics(0).max(640), GetSystemMetrics(1).max(480)) };
            let dpi = raw_dpi.min(((ww - 24) * 96 / BASE_W).max(72)).min(((wh - 24) * 96 / BASE_H).max(72));
            CUR_DPI.store(dpi as usize, Ordering::Relaxed);
            let w_px = sc(BASE_W, dpi).min((ww - 16).max(600)); let h_px = sc(BASE_H, dpi).min((wh - 16).max(420));
            MoveWindow(hwnd, wl + ((ww - w_px) / 2).max(0), wt + ((wh - h_px) / 2).max(0), w_px, h_px, 0);
            let ui_f = CreateFontW(-sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
            let mo_f = CreateFontW(-sc(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
            H_FONT_UI.store(ui_f as usize, Ordering::Relaxed); H_FONT_MONO.store(mo_f as usize, Ordering::Relaxed);
            let hl = CreateWindowExW(0, to_wide("STATIC").as_ptr(), to_wide(&format!("NetShieldBoost v{NETSHIELD_BOOST_VERSION}  |  Read-Only Windows Audit + Stateless LHL DDoS && Timing Privacy")).as_ptr(), WS_CHILD | WS_VISIBLE, sc(14, dpi), sc(12, dpi), sc(920, dpi), sc(20, dpi), hwnd, ID_STATUS_LBL as *mut c_void, inst, null_mut());
            SendMessageW(hl, WM_SETFONT, ui_f as usize, 1);
            for &(id, txt, x, y, w) in &[
                (ID_AUDIT, "Audit Windows Posture", 14, 40, 178), (ID_DDOS, "DDoS Cookie+Hash Sim", 200, 40, 178),
                (ID_TRIAGE, "Adaptive RLS Triage", 386, 40, 178), (ID_TIMING, "Timing Side-Channel", 572, 40, 178),
                (ID_MTD, "MTD Rotating Ports", 758, 40, 176), (ID_POLICY, "Firewall MUS Conflict", 14, 76, 224),
                (ID_SCRIPT, "Export Hardening .ps1...", 246, 76, 224), (ID_CERT, "Export SHA-256 Cert...", 478, 76, 224),
                (ID_SELF_TEST, "Run Self-Test", 710, 76, 224),
            ] {
                let b = CreateWindowExW(0, to_wide("BUTTON").as_ptr(), to_wide(txt).as_ptr(), WS_CHILD | WS_VISIBLE, sc(x, dpi), sc(y, dpi), sc(w, dpi), sc(28, dpi), hwnd, id as *mut c_void, inst, null_mut());
                SendMessageW(b, WM_SETFONT, ui_f as usize, 1);
            }
            let hlog = CreateWindowExW(0, to_wide("EDIT").as_ptr(), to_wide("").as_ptr(), WS_CHILD | WS_VISIBLE | WS_BORDER | WS_VSCROLL | WS_HSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_AUTOHSCROLL | ES_READONLY, sc(14, dpi), sc(118, dpi), sc(BASE_W - 28, dpi), sc(BASE_H - 160, dpi), hwnd, ID_LOG as *mut c_void, inst, null_mut());
            SendMessageW(hlog, WM_SETFONT, mo_f as usize, 1); SendMessageW(hlog, EM_SETLIMITTEXT, 512 * 1024, 0);
            H_LOG.store(hlog as usize, Ordering::Relaxed);
            set_log(&format!("{}\n{}", format_posture_report(&audit_windows_net_posture()), format_ddos_report(&simulate_ddos_defense())));
            let mut msg = MSG::default(); while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 { TranslateMessage(&msg); DispatchMessageW(&msg); }
            if co_ok { CoUninitialize(); }
            0
        }
    }
}

pub fn stop_other_netshield_boost_instances() { #[cfg(windows)] win_gui::stop_other_instances(); }
pub fn run_netshield_boost_gui() -> i32 { #[cfg(windows)] { win_gui::launch_ns_dashboard() } #[cfg(not(windows))] { 1 } }
