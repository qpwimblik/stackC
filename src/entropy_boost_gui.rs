//! EntropyBoost v1.0.0 — Console-Free Per-Monitor DPI v2 Win32 Entropy & Proofing Suite.

#[cfg(windows)]
mod win_gui {
    use std::ffi::c_void;
    use std::fs;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use crate::entropy_boost_core::{
        benchmark_1mb_throughput, chase_noisy_signal, demo_noisy_signal,
        extract_pure_lhl_from_signal, format_bench_1mb_report, format_chase_report,
        format_comparison_report, format_suite_report, generate_hybrid_chacha20_lhl_bytes,
        run_adversarial_comparison, run_full_randomness_suite, run_self_test,
        seal_entropy_report, ENTROPY_BOOST_VERSION,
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

    const ID_CHASE: usize = 101;
    const ID_BENCH_1MB: usize = 102;
    const ID_COMPARE: usize = 103;
    const ID_PROOF_LHL: usize = 104;
    const ID_PROOF_HYB: usize = 105;
    const ID_OPEN_NOISY: usize = 201;
    const ID_SAVE_1MB: usize = 202;
    const ID_SAVE_CERT: usize = 203;
    const ID_SELF_TEST: usize = 204;
    const ID_STATUS_LBL: usize = 501;
    const ID_LOG: usize = 502;

    const WIN_CLS_NAME: &str = "EntropyBoostDashboard";
    const BASE_W: i32 = 960;
    const BASE_H: i32 = 660;

    const EB_LAYOUT: &[(usize, i32, i32, i32, i32)] = &[
        (ID_STATUS_LBL, 14,  12, 920, 20),
        (ID_CHASE,      14,  40, 178, 28),
        (ID_BENCH_1MB, 200,  40, 178, 28),
        (ID_COMPARE,   386,  40, 178, 28),
        (ID_PROOF_LHL, 572,  40, 178, 28),
        (ID_PROOF_HYB, 758,  40, 176, 28),
        (ID_OPEN_NOISY, 14,  76, 224, 28),
        (ID_SAVE_1MB,  246,  76, 224, 28),
        (ID_SAVE_CERT, 478,  76, 224, 28),
        (ID_SELF_TEST, 710,  76, 224, 28),
    ];

    #[repr(C)]
    #[derive(Default)]
    struct EbRect { left: i32, top: i32, right: i32, bottom: i32 }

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
        fn CreateWindowExW(ex: u32, cls: *const u16, name: *const u16, style: u32, x: i32, y: i32, w: i32, h: i32, parent: HWND, menu: *mut c_void, inst: *mut c_void, param: *mut c_void) -> HWND;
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
        fn CreateFontW(h: i32, w: i32, esc: i32, ori: i32, wt: i32, it: u32, ul: u32, st: u32, cs: u32, op: u32, cp: u32, q: u32, pf: u32, face: *const u16) -> *mut c_void;
        fn DeleteObject(obj: *mut c_void) -> i32;
    }

    #[link(name = "ole32")]
    extern "system" { fn CoInitializeEx(reserved: *mut c_void, coinit: u32) -> i32; fn CoUninitialize(); }

    struct EbState { signal: Vec<u8>, label: String, last_report: String }
    static STATE: Mutex<Option<EbState>> = Mutex::new(None);
    static H_ICON: AtomicUsize = AtomicUsize::new(0);
    static H_LOG: AtomicUsize = AtomicUsize::new(0);
    static H_STATUS: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_UI: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_MONO: AtomicUsize = AtomicUsize::new(0);
    static CUR_DPI: AtomicUsize = AtomicUsize::new(96);

    #[inline] fn eb_sc(px: i32, dpi: i32) -> i32 { (px * dpi + 48) / 96 }

    unsafe fn enable_dpi_v2() {
        let m = GetModuleHandleW(to_wide("user32.dll").as_ptr()) as isize;
        if m != 0 {
            let p = GetProcAddress(m, b"SetProcessDpiAwarenessContext\0".as_ptr());
            if !p.is_null() { let f: extern "system" fn(isize) -> i32 = std::mem::transmute(p); let _ = f(-4); }
        }
    }

    unsafe fn query_dpi(hwnd: HWND) -> i32 {
        let m = GetModuleHandleW(to_wide("user32.dll").as_ptr()) as isize;
        if m != 0 {
            let p = GetProcAddress(m, b"GetDpiForWindow\0".as_ptr());
            if !p.is_null() {
                let f: extern "system" fn(HWND) -> u32 = std::mem::transmute(p);
                let d = f(hwnd) as i32;
                if (72..=384).contains(&d) { return d; }
            }
        }
        96
    }

    fn with_state<F, R>(f: F) -> Option<R> where F: FnOnce(&mut EbState) -> R {
        STATE.lock().ok().and_then(|mut g| g.as_mut().map(f))
    }

    unsafe fn set_log(text: &str) {
        with_state(|s| s.last_report = text.to_string());
        let h = H_LOG.load(Ordering::Relaxed) as HWND;
        if !h.is_null() {
            SetWindowTextW(h, to_wide(&text.replace("\r\n", "\n").replace('\n', "\r\n")).as_ptr());
        }
    }

    unsafe fn update_status() {
        let h = H_STATUS.load(Ordering::Relaxed) as HWND;
        if h.is_null() { return; }
        let s = with_state(|st| format!("Source: {} ({} bytes)  |  Lean 4.37.1 ZCBF-LHL Proof  |  EntropyBoost v{ENTROPY_BOOST_VERSION}", st.label, st.signal.len()))
            .unwrap_or_else(|| format!("EntropyBoost v{ENTROPY_BOOST_VERSION}"));
        SetWindowTextW(h, to_wide(&s).as_ptr());
    }

    unsafe fn open_file(hwnd: HWND) -> Option<String> {
        let mut buf = vec![0u16; 512];
        let filter = to_wide("All Signal Files (*.*)\0*.*\0Binary (*.bin)\0*.bin\0\0");
        let title = to_wide("Open Noisy Input Signal File");
        let mut ofn = OPENFILENAMEW {
            lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32, hwndOwner: hwnd, hInstance: null_mut(),
            lpstrFilter: filter.as_ptr(), lpstrCustomFilter: null_mut(), nMaxCustFilter: 0, nFilterIndex: 1,
            lpstrFile: buf.as_mut_ptr(), nMaxFile: buf.len() as u32, lpstrFileTitle: null_mut(), nMaxFileTitle: 0,
            lpstrInitialDir: null(), lpstrTitle: title.as_ptr(), Flags: OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
            nFileOffset: 0, nFileExtension: 0, lpstrDefExt: null(), lCustData: 0, lpfnHook: null(), lpTemplateName: null(),
            pvReserved: null_mut(), dwReserved: 0, FlagsEx: 0,
        };
        if GetOpenFileNameW(&mut ofn) != 0 {
            let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            Some(String::from_utf16_lossy(&buf[..end]))
        } else { None }
    }

    unsafe fn save_file(hwnd: HWND, def: &str, filter_s: &str, ext_s: &str, title_s: &str) -> Option<String> {
        let mut buf = vec![0u16; 512];
        let w = to_wide(def);
        let n = w.len().min(buf.len());
        buf[..n].copy_from_slice(&w[..n]);
        let filter = to_wide(filter_s); let ext = to_wide(ext_s); let title = to_wide(title_s);
        let mut ofn = OPENFILENAMEW {
            lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32, hwndOwner: hwnd, hInstance: null_mut(),
            lpstrFilter: filter.as_ptr(), lpstrCustomFilter: null_mut(), nMaxCustFilter: 0, nFilterIndex: 1,
            lpstrFile: buf.as_mut_ptr(), nMaxFile: buf.len() as u32, lpstrFileTitle: null_mut(), nMaxFileTitle: 0,
            lpstrInitialDir: null(), lpstrTitle: title.as_ptr(), Flags: OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
            nFileOffset: 0, nFileExtension: 0, lpstrDefExt: ext.as_ptr(), lCustData: 0, lpfnHook: null(), lpTemplateName: null(),
            pvReserved: null_mut(), dwReserved: 0, FlagsEx: 0,
        };
        if GetSaveFileNameW(&mut ofn) != 0 {
            let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            Some(String::from_utf16_lossy(&buf[..end]))
        } else { None }
    }

    unsafe fn relayout(hwnd: HWND, dpi: i32) {
        let old_ui = H_FONT_UI.load(Ordering::Relaxed) as *mut c_void;
        let old_mono = H_FONT_MONO.load(Ordering::Relaxed) as *mut c_void;
        let new_ui = CreateFontW(-eb_sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
        let new_mono = CreateFontW(-eb_sc(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
        let use_ui = if !new_ui.is_null() { new_ui } else { old_ui };
        let use_mono = if !new_mono.is_null() { new_mono } else { old_mono };
        for &(id, x, y, w, h) in EB_LAYOUT {
            let hc = GetDlgItem(hwnd, id as i32);
            if !hc.is_null() {
                MoveWindow(hc, eb_sc(x, dpi), eb_sc(y, dpi), eb_sc(w, dpi), eb_sc(h, dpi), 1);
                if !use_ui.is_null() { SendMessageW(hc, WM_SETFONT, use_ui as usize, 1); }
            }
        }
        let hlog = H_LOG.load(Ordering::Relaxed) as HWND;
        if !hlog.is_null() && !use_mono.is_null() { SendMessageW(hlog, WM_SETFONT, use_mono as usize, 1); }
        if !new_ui.is_null() { H_FONT_UI.store(new_ui as usize, Ordering::Relaxed); if !old_ui.is_null() { DeleteObject(old_ui); } }
        if !new_mono.is_null() { H_FONT_MONO.store(new_mono as usize, Ordering::Relaxed); if !old_mono.is_null() { DeleteObject(old_mono); } }
    }

    unsafe fn handle_cmd(hwnd: HWND, id: usize) {
        match id {
            ID_CHASE => {
                let txt = with_state(|s| format_chase_report(&chase_noisy_signal(&s.signal))).unwrap_or_default();
                set_log(&txt);
            }
            ID_BENCH_1MB => set_log(&format_bench_1mb_report(&benchmark_1mb_throughput())),
            ID_COMPARE => set_log(&format_comparison_report(&run_adversarial_comparison(32_768))),
            ID_PROOF_LHL => {
                let txt = with_state(|s| {
                    let ch = chase_noisy_signal(&s.signal);
                    let out = extract_pure_lhl_from_signal(&ch.chased_bytes, 32_768, ch.oversample_ratio);
                    format_suite_report(&run_full_randomness_suite("EntropyBoost_Chased_Pure_LHL", &out))
                }).unwrap_or_default();
                set_log(&txt);
            }
            ID_PROOF_HYB => {
                let txt = with_state(|s| {
                    let ch = chase_noisy_signal(&s.signal);
                    let out = generate_hybrid_chacha20_lhl_bytes(32_768, &ch.chased_bytes);
                    format_suite_report(&run_full_randomness_suite("EntropyBoost_Hybrid_ChaCha20_LHL", &out))
                }).unwrap_or_default();
                set_log(&txt);
            }
            ID_OPEN_NOISY => {
                if let Some(path) = open_file(hwnd) {
                    use std::io::Read;
                    let read_res = fs::File::open(&path).and_then(|f| {
                        let mut buf = Vec::new();
                        f.take(262_144).read_to_end(&mut buf)?;
                        Ok(buf)
                    });
                    match read_res {
                        Ok(bytes) if bytes.len() >= 1024 => {
                            let name = std::path::Path::new(&path).file_name().and_then(|n| n.to_str()).unwrap_or(&path).to_string();
                            with_state(|s| { s.signal = bytes; s.label = name; });
                            update_status();
                            let txt = with_state(|s| format_chase_report(&chase_noisy_signal(&s.signal))).unwrap_or_default();
                            set_log(&txt);
                        }
                        Ok(_) => set_log("ERROR: Signal file must be at least 1024 bytes."),
                        Err(e) => set_log(&format!("READ ERROR: {e}")),
                    }
                }
            }
            ID_SAVE_1MB => {
                if let Some(path) = save_file(hwnd, "entropy_1mb_chacha_lhl.bin", "Binary (*.bin)\0*.bin\0All Files (*.*)\0*.*\0\0", "bin", "Save 1 MB Provable Random Stream") {
                    let bytes = with_state(|s| {
                        let ch = chase_noisy_signal(&s.signal);
                        generate_hybrid_chacha20_lhl_bytes(1_048_576, &ch.chased_bytes)
                    }).unwrap_or_default();
                    match fs::write(&path, &bytes) {
                        Ok(()) => set_log(&format!("Wrote 1,048,576 bytes of reseeded Hybrid ChaCha20-LHL randomness to:\n  {path}")),
                        Err(e) => set_log(&format!("WRITE ERROR: {e}")),
                    }
                }
            }
            ID_SAVE_CERT => {
                if let Some(path) = save_file(hwnd, "entropy_proof_cert.txt", "Text (*.txt)\0*.txt\0All Files (*.*)\0*.*\0\0", "txt", "Export SHA-256 Proof Certificate") {
                    let rep = with_state(|s| s.last_report.clone()).unwrap_or_default();
                    let (sealed, digest) = seal_entropy_report(&rep);
                    match fs::write(&path, &sealed) {
                        Ok(()) => set_log(&format!("Saved SHA-256 sealed proof certificate:\n  {path}\n  SHA-256: {digest}")),
                        Err(e) => set_log(&format!("WRITE ERROR: {e}")),
                    }
                }
            }
            ID_SELF_TEST => {
                let (ok, msg) = run_self_test();
                set_log(&format!("=== ENTROPYBOOST v{ENTROPY_BOOST_VERSION} SELF-TEST ===\nResult: {}\n\n{msg}", if ok { "ALL PASS" } else { "FAILED" }));
            }
            _ => {}
        }
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            WM_SIZE => {
                let cw = (lp & 0xFFFF) as i32; let ch = ((lp >> 16) & 0xFFFF) as i32;
                let dpi = CUR_DPI.load(Ordering::Relaxed) as i32;
                let hlog = H_LOG.load(Ordering::Relaxed) as HWND;
                if !hlog.is_null() {
                    let pad = eb_sc(14, dpi); let top = eb_sc(118, dpi);
                    MoveWindow(hlog, pad, top, (cw - 2 * pad).max(160), (ch - top - pad).max(120), 1);
                }
                0
            }
            WM_DPICHANGED => {
                let d = (wp & 0xFFFF) as i32;
                if (72..=384).contains(&d) {
                    CUR_DPI.store(d as usize, Ordering::Relaxed); relayout(hwnd, d);
                    if lp != 0 { let r = &*(lp as *const EbRect); MoveWindow(hwnd, r.left, r.top, (r.right - r.left).max(480), (r.bottom - r.top).max(360), 1); }
                    UpdateWindow(hwnd);
                }
                0
            }
            WM_COMMAND => { if ((wp >> 16) & 0xFFFF) == BN_CLICKED { handle_cmd(hwnd, wp & 0xFFFF); } 0 }
            WM_DESTROY => {
                let hi = H_ICON.swap(0, Ordering::Relaxed) as *mut c_void; if !hi.is_null() { DestroyIcon(hi); }
                let fu = H_FONT_UI.swap(0, Ordering::Relaxed) as *mut c_void; if !fu.is_null() { DeleteObject(fu); }
                let fm = H_FONT_MONO.swap(0, Ordering::Relaxed) as *mut c_void; if !fm.is_null() { DeleteObject(fm); }
                PostQuitMessage(0); 0
            }
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
    }

    pub fn stop_other_instances() {
        unsafe {
            let h = FindWindowW(to_wide(WIN_CLS_NAME).as_ptr(), null());
            if !h.is_null() { PostMessageW(h, WM_CLOSE, 0, 0); }
        }
    }

    pub fn launch_eb_dashboard() -> i32 {
        unsafe {
            let mut pids = [0u32; 4];
            if GetConsoleProcessList(pids.as_mut_ptr(), 4) == 1 { FreeConsole(); }
            enable_dpi_v2();
            let co_ok = CoInitializeEx(null_mut(), 2) >= 0;
            if let Ok(mut g) = STATE.lock() {
                *g = Some(EbState { signal: demo_noisy_signal(65_536), label: "Demo 60Hz+Jitter Sensor".to_string(), last_report: String::new() });
            }
            let inst = GetModuleHandleW(null());
            let cls = to_wide(WIN_CLS_NAME);
            let hico = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("EntropyBoost.ico"))).filter(|p| p.is_file())
                .map(|p| LoadImageW(null_mut(), to_wide(&p.display().to_string()).as_ptr(), 1, 0, 0, 0x10 | 0x40)).unwrap_or(null_mut());
            H_ICON.store(hico as usize, Ordering::Relaxed);
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32, style: 3, lpfnWndProc: wnd_proc, cbClsExtra: 0, cbWndExtra: 0,
                hInstance: inst, hIcon: hico, hCursor: LoadCursorW(null_mut(), 32512 as *const u16), hbrBackground: 16 as *mut c_void,
                lpszMenuName: null(), lpszClassName: cls.as_ptr(), hIconSm: hico,
            };
            RegisterClassExW(&wc);
            let hwnd = CreateWindowExW(0, cls.as_ptr(), to_wide(&format!("EntropyBoost v{ENTROPY_BOOST_VERSION} — Noisy-Signal Chaser & 20-Test Randomness Suite")).as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE, CW_USEDEFAULT, CW_USEDEFAULT, BASE_W, BASE_H, null_mut(), null_mut(), inst, null_mut());
            if hwnd.is_null() { if co_ok { CoUninitialize(); } return 1; }
            let raw_dpi = query_dpi(hwnd);
            let mut wa = EbRect::default();
            let (wl, wt, ww, wh) = if SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut wa as *mut EbRect).cast(), 0) != 0 && wa.right > wa.left {
                (wa.left, wa.top, wa.right - wa.left, wa.bottom - wa.top)
            } else { (0, 0, GetSystemMetrics(0).max(640), GetSystemMetrics(1).max(480)) };
            let dpi = raw_dpi.min(((ww - 24) * 96 / BASE_W).max(72)).min(((wh - 24) * 96 / BASE_H).max(72));
            CUR_DPI.store(dpi as usize, Ordering::Relaxed);
            let w_px = eb_sc(BASE_W, dpi).min((ww - 16).max(600)); let h_px = eb_sc(BASE_H, dpi).min((wh - 16).max(420));
            MoveWindow(hwnd, wl + ((ww - w_px) / 2).max(0), wt + ((wh - h_px) / 2).max(0), w_px, h_px, 0);

            let ui_f = CreateFontW(-eb_sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
            let mo_f = CreateFontW(-eb_sc(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
            H_FONT_UI.store(ui_f as usize, Ordering::Relaxed); H_FONT_MONO.store(mo_f as usize, Ordering::Relaxed);

            let hlbl = CreateWindowExW(0, to_wide("STATIC").as_ptr(), to_wide("").as_ptr(), WS_CHILD | WS_VISIBLE,
                eb_sc(14, dpi), eb_sc(12, dpi), eb_sc(920, dpi), eb_sc(20, dpi), hwnd, ID_STATUS_LBL as *mut c_void, inst, null_mut());
            SendMessageW(hlbl, WM_SETFONT, ui_f as usize, 1); H_STATUS.store(hlbl as usize, Ordering::Relaxed);
            for &(id, txt, x, y, w) in &[
                (ID_CHASE, "Chase Noisy Signal", 14, 40, 178), (ID_BENCH_1MB, "Benchmark 1 MB Speed", 200, 40, 178),
                (ID_COMPARE, "Compare 5 Generators", 386, 40, 178), (ID_PROOF_LHL, "Proof Pure LHL", 572, 40, 178),
                (ID_PROOF_HYB, "Proof Hybrid ChaCha", 758, 40, 176), (ID_OPEN_NOISY, "Open Noisy File...", 14, 76, 224),
                (ID_SAVE_1MB, "Save 1 MB Random .bin...", 246, 76, 224), (ID_SAVE_CERT, "Export SHA-256 Cert...", 478, 76, 224),
                (ID_SELF_TEST, "Run Self-Test", 710, 76, 224),
            ] {
                let b = CreateWindowExW(0, to_wide("BUTTON").as_ptr(), to_wide(txt).as_ptr(), WS_CHILD | WS_VISIBLE,
                    eb_sc(x, dpi), eb_sc(y, dpi), eb_sc(w, dpi), eb_sc(28, dpi), hwnd, id as *mut c_void, inst, null_mut());
                SendMessageW(b, WM_SETFONT, ui_f as usize, 1);
            }
            let hlog = CreateWindowExW(0, to_wide("EDIT").as_ptr(), to_wide("").as_ptr(),
                WS_CHILD | WS_VISIBLE | WS_BORDER | WS_VSCROLL | WS_HSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_AUTOHSCROLL | ES_READONLY,
                eb_sc(14, dpi), eb_sc(118, dpi), eb_sc(BASE_W - 28, dpi), eb_sc(BASE_H - 160, dpi), hwnd, ID_LOG as *mut c_void, inst, null_mut());
            SendMessageW(hlog, WM_SETFONT, mo_f as usize, 1); SendMessageW(hlog, EM_SETLIMITTEXT, 512 * 1024, 0);
            H_LOG.store(hlog as usize, Ordering::Relaxed);

            update_status();
            let init = with_state(|s| format!("{}\n{}", format_chase_report(&chase_noisy_signal(&s.signal)), format_comparison_report(&run_adversarial_comparison(32_768)))).unwrap_or_default();
            set_log(&init);

            let mut msg = MSG::default();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 { TranslateMessage(&msg); DispatchMessageW(&msg); }
            if co_ok { CoUninitialize(); }
            0
        }
    }
}

pub fn stop_other_entropy_boost_instances() {
    #[cfg(windows)] win_gui::stop_other_instances();
}

pub fn run_entropy_boost_gui() -> i32 {
    #[cfg(windows)] { win_gui::launch_eb_dashboard() }
    #[cfg(not(windows))] { eprintln!("EntropyBoost GUI requires Windows"); 1 }
}
