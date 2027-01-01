// Pure-std Win32 GUI runtime for self-hosted stackide.exe (zero external crates).
mod sc_win32 {
    #![allow(non_snake_case, non_camel_case_types, dead_code)]
    use std::collections::{HashMap, VecDeque};
    use std::ffi::c_void;
    use std::fs;
    use std::ptr::{null, null_mut};
    use std::time::UNIX_EPOCH;

    pub type HWND = *mut c_void;
    pub type HINSTANCE = *mut c_void;
    pub type HMODULE = *mut c_void;
    pub type HDC = *mut c_void;
    pub type HBRUSH = *mut c_void;
    pub type HFONT = *mut c_void;
    pub type HBITMAP = *mut c_void;
    pub type HGDIOBJ = *mut c_void;
    pub type HMENU = *mut c_void;
    pub type HCURSOR = *mut c_void;
    pub type HGLOBAL = *mut c_void;
    pub type ATOM = u16;
    pub type BOOL = i32;
    pub type WPARAM = usize;
    pub type LPARAM = isize;
    pub type LRESULT = isize;
    pub type COLORREF = u32;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct POINT { pub x: i32, pub y: i32 }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct RECT { pub left: i32, pub top: i32, pub right: i32, pub bottom: i32 }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct MINMAXINFO {
        pub ptReserved: POINT,
        pub ptMaxSize: POINT,
        pub ptMaxPosition: POINT,
        pub ptMinTrackSize: POINT,
        pub ptMaxTrackSize: POINT,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct MSG {
        pub hwnd: HWND, pub message: u32, pub wParam: WPARAM,
        pub lParam: LPARAM, pub time: u32, pub pt: POINT,
    }

    #[repr(C)]
    pub struct WNDCLASSEXW {
        pub cbSize: u32, pub style: u32,
        pub lpfnWndProc: unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT,
        pub cbClsExtra: i32, pub cbWndExtra: i32, pub hInstance: HINSTANCE,
        pub hIcon: HGLOBAL, pub hCursor: HCURSOR, pub hbrBackground: HBRUSH,
        pub lpszMenuName: *const u16, pub lpszClassName: *const u16, pub hIconSm: HGLOBAL,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct PAINTSTRUCT {
        pub hdc: HDC, pub fErase: BOOL, pub rcPaint: RECT,
        pub fRestore: BOOL, pub fIncUpdate: BOOL, pub rgbReserved: [u8; 32],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CHARFORMAT2W {
        pub cbSize: u32, pub dwMask: u32, pub dwEffects: u32, pub yHeight: i32,
        pub yOffset: i32, pub crTextColor: COLORREF, pub bCharSet: u8,
        pub bPitchAndFamily: u8, pub szFaceName: [u16; 32], pub wWeight: u16,
        pub sSpacing: i16, pub crBackColor: COLORREF, pub lcid: u32,
        pub dwReserved: u32, pub sStyle: i16, pub wKerning: u16,
        pub bUnderlineType: u8, pub bAnimation: u8, pub bRevAuthor: u8, pub bUnderlineColor: u8,
    }
    impl Default for CHARFORMAT2W {
        fn default() -> Self { unsafe { std::mem::zeroed() } }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct BITMAPINFOHEADER {
        pub biSize: u32, pub biWidth: i32, pub biHeight: i32, pub biPlanes: u16,
        pub biBitCount: u16, pub biCompression: u32, pub biSizeImage: u32,
        pub biXPelsPerMeter: i32, pub biYPelsPerMeter: i32, pub biClrUsed: u32, pub biClrImportant: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct RGBQUAD { pub rgbBlue: u8, pub rgbGreen: u8, pub rgbRed: u8, pub rgbReserved: u8 }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct BITMAPINFO { pub bmiHeader: BITMAPINFOHEADER, pub bmiColors: [RGBQUAD; 1] }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct ICONINFO {
        pub fIcon: BOOL,
        pub xHotspot: u32,
        pub yHotspot: u32,
        pub hbmMask: HBITMAP,
        pub hbmColor: HBITMAP,
    }

    #[repr(C)]
    pub struct OPENFILENAMEW {
        pub lStructSize: u32, pub hwndOwner: HWND, pub hInstance: HINSTANCE,
        pub lpstrFilter: *const u16, pub lpstrCustomFilter: *mut u16, pub nMaxCustFilter: u32,
        pub nFilterIndex: u32, pub lpstrFile: *mut u16, pub nMaxFile: u32,
        pub lpstrFileTitle: *mut u16, pub nMaxFileTitle: u32, pub lpstrInitialDir: *const u16,
        pub lpstrTitle: *const u16, pub Flags: u32, pub nFileOffset: u16, pub nFileExtension: u16,
        pub lpstrDefExt: *const u16, pub lCustData: LPARAM, pub lpfnHook: *const c_void,
        pub lpTemplateName: *const u16, pub pvReserved: *mut c_void, pub dwReserved: u32, pub FlagsEx: u32,
    }

    pub fn rgb(r: i64, g: i64, b: i64) -> COLORREF {
        ((r.clamp(0, 255) as u32)) | ((g.clamp(0, 255) as u32) << 8) | ((b.clamp(0, 255) as u32) << 16)
    }
    pub fn to_wide(s: &str) -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() }

    const ID_COMBO_EX: usize = 101;
    const ID_COMBO_FMT: usize = 102;
    const ID_EDITOR: usize = 103;
    const ID_OUTPUT: usize = 104;
    const ID_CODEGEN: usize = 105;

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassExW(lpwcx: *const WNDCLASSEXW) -> ATOM;
        fn CreateWindowExW(dwEx: u32, cls: *const u16, wnd: *const u16, st: u32, x: i32, y: i32, w: i32, h: i32, par: HWND, menu: HMENU, hi: HINSTANCE, lp: *mut c_void) -> HWND;
        fn ShowWindow(hwnd: HWND, cmd: i32) -> BOOL;
        fn UpdateWindow(hwnd: HWND) -> BOOL;
        fn DestroyWindow(hwnd: HWND) -> BOOL;
        fn GetMessageW(msg: *mut MSG, hwnd: HWND, min: u32, max: u32) -> BOOL;
        fn PeekMessageW(msg: *mut MSG, hwnd: HWND, min: u32, max: u32, rem: u32) -> BOOL;
        fn TranslateMessage(msg: *const MSG) -> BOOL;
        fn DispatchMessageW(msg: *const MSG) -> LRESULT;
        fn PostQuitMessage(code: i32);
        fn DefWindowProcW(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn SendMessageW(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn InvalidateRect(hwnd: HWND, r: *const RECT, er: BOOL) -> BOOL;
        fn BeginPaint(hwnd: HWND, ps: *mut PAINTSTRUCT) -> HDC;
        fn EndPaint(hwnd: HWND, ps: *const PAINTSTRUCT) -> BOOL;
        fn GetDC(hwnd: HWND) -> HDC;
        fn ReleaseDC(hwnd: HWND, hdc: HDC) -> i32;
        fn GetClientRect(hwnd: HWND, r: *mut RECT) -> BOOL;
        fn MoveWindow(hwnd: HWND, x: i32, y: i32, w: i32, h: i32, rep: BOOL) -> BOOL;
        fn LoadCursorW(hi: HINSTANCE, name: *const u16) -> HCURSOR;
        fn SetWindowLongPtrW(hwnd: HWND, idx: i32, val: isize) -> isize;
        fn GetWindowLongPtrW(hwnd: HWND, idx: i32) -> isize;
        fn GetKeyState(vk: i32) -> i16;
        fn SetTimer(hwnd: HWND, id: usize, elapse: u32, func: *const c_void) -> usize;
        fn KillTimer(hwnd: HWND, id: usize) -> BOOL;
        fn SetProcessDPIAware() -> BOOL;
        fn FillRect(hdc: HDC, r: *const RECT, hbr: HBRUSH) -> i32;
        fn FrameRect(hdc: HDC, r: *const RECT, hbr: HBRUSH) -> i32;
        fn DrawTextW(hdc: HDC, txt: *const u16, cch: i32, r: *mut RECT, fmt: u32) -> i32;
        fn OpenClipboard(hwnd: HWND) -> BOOL;
        fn EmptyClipboard() -> BOOL;
        fn SetClipboardData(fmt: u32, hm: HGLOBAL) -> HGLOBAL;
        fn CloseClipboard() -> BOOL;
        fn CreateIconIndirect(piconinfo: *const ICONINFO) -> HGLOBAL;
        fn DestroyIcon(hIcon: HGLOBAL) -> BOOL;
        fn ScreenToClient(hwnd: HWND, pt: *mut POINT) -> BOOL;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateCompatibleDC(hdc: HDC) -> HDC;
        fn CreateCompatibleBitmap(hdc: HDC, cx: i32, cy: i32) -> HBITMAP;
        fn CreateBitmap(nWidth: i32, nHeight: i32, nPlanes: u32, nBitCount: u32, lpBits: *const c_void) -> HBITMAP;
        fn SelectObject(hdc: HDC, h: HGDIOBJ) -> HGDIOBJ;
        fn BitBlt(hdc: HDC, x: i32, y: i32, cx: i32, cy: i32, src: HDC, x1: i32, y1: i32, rop: u32) -> BOOL;
        fn DeleteObject(ho: HGDIOBJ) -> BOOL;
        fn DeleteDC(hdc: HDC) -> BOOL;
        fn CreateSolidBrush(col: COLORREF) -> HBRUSH;
        fn CreateFontW(ch: i32, cw: i32, ce: i32, co: i32, cwt: i32, bi: u32, bu: u32, bs: u32, cs: u32, op: u32, cp: u32, q: u32, pf: u32, face: *const u16) -> HFONT;
        fn SetTextColor(hdc: HDC, col: COLORREF) -> COLORREF;
        fn SetBkMode(hdc: HDC, mode: i32) -> i32;
        fn StretchDIBits(hdc: HDC, xd: i32, yd: i32, dw: i32, dh: i32, xs: i32, ys: i32, sw: i32, sh: i32, bits: *const c_void, bmi: *const BITMAPINFO, usage: u32, rop: u32) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> HMODULE;
        fn LoadLibraryExW(name: *const u16, hfile: *mut c_void, flags: u32) -> HMODULE;
        fn GlobalAlloc(flags: u32, bytes: usize) -> HGLOBAL;
        fn GlobalFree(hmem: HGLOBAL) -> HGLOBAL;
        fn GlobalLock(hm: HGLOBAL) -> *mut c_void;
        fn GlobalUnlock(hm: HGLOBAL) -> BOOL;
        fn GetStdHandle(nStdHandle: u32) -> *mut c_void;
        fn GetFileType(hFile: *mut c_void) -> u32;
        fn AttachConsole(pid: u32) -> BOOL;
    }

    #[link(name = "comdlg32")]
    extern "system" {
        fn GetOpenFileNameW(lpofn: *mut OPENFILENAMEW) -> BOOL;
        fn GetSaveFileNameW(lpofn: *mut OPENFILENAMEW) -> BOOL;
    }

    struct WinState {
        hwnd: HWND,
        hwnd_combo_ex: HWND,
        hwnd_combo_fmt: HWND,
        hwnd_editor: HWND,
        hwnd_output: HWND,
        hwnd_codegen: HWND,
        font_ui_bold: HFONT,
        font_mono: HFONT,
        font_small: HFONT,
        font_mono_out: HFONT,
        cur_hicon: HGLOBAL,
        bmp_cache: HashMap<String, (u64, u64, usize, usize, Vec<u8>)>,
        is_richedit: bool,
        canvas_mode: bool,
        suppress_change: bool,
        width: i32,
        height: i32,
        gutter_top: i32,
        last_first_line: i64,
        ev_queue: VecDeque<i64>,
        last_x: i64,
        last_y: i64,
        paint_ps: PAINTSTRUCT,
        real_hdc: HDC,
        mem_dc: HDC,
        mem_bmp: HBITMAP,
        old_bmp: HGDIOBJ,
        hl_sel_start: u32,
        hl_sel_end: u32,
        hl_scroll: POINT,
        hl_line_starts: Vec<isize>,
    }

    static mut WIN_PTR: *mut WinState = null_mut();

    fn push_ev_unique(q: &mut VecDeque<i64>, ev: i64) {
        if matches!(ev, 1 | 8 | 9) && q.iter().any(|&x| x == ev) {
            return;
        }
        q.push_back(ev);
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        let ptr = GetWindowLongPtrW(hwnd, -21) as *mut WinState;
        match msg {
            0x0014 => 1, // WM_ERASEBKGND
            0x0024 => { // WM_GETMINMAXINFO
                if !ptr.is_null() && (*ptr).canvas_mode && lparam != 0 {
                    let mmi = lparam as *mut MINMAXINFO;
                    (*mmi).ptMinTrackSize = POINT { x: 860, y: 580 };
                    return 0;
                }
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            0x0005 => { // WM_SIZE
                if !ptr.is_null() && wparam != 1 {
                    let (min_w, min_h) = if (*ptr).canvas_mode { (860, 580) } else { (640, 420) };
                    (*ptr).width = ((lparam & 0xFFFF) as i16 as i32).max(min_w);
                    (*ptr).height = (((lparam >> 16) & 0xFFFF) as i16 as i32).max(min_h);
                    push_ev_unique(&mut (*ptr).ev_queue, 9);
                }
                0
            }
            0x000F => { // WM_PAINT
                if !ptr.is_null() {
                    let mut ps: PAINTSTRUCT = std::mem::zeroed();
                    let hdc = BeginPaint(hwnd, &mut ps);
                    EndPaint(hwnd, &ps);
                    let _ = hdc;
                    push_ev_unique(&mut (*ptr).ev_queue, 1);
                }
                0
            }
            0x0113 => { // WM_TIMER (debounced syntax highlight)
                if !ptr.is_null() && wparam == 1 {
                    KillTimer(hwnd, 1);
                    push_ev_unique(&mut (*ptr).ev_queue, 8);
                }
                0
            }
            0x0201 => { // WM_LBUTTONDOWN
                if !ptr.is_null() {
                    (*ptr).last_x = ((lparam & 0xFFFF) as i16) as i64;
                    (*ptr).last_y = (((lparam >> 16) & 0xFFFF) as i16) as i64;
                    (*ptr).ev_queue.push_back(2);
                }
                0
            }
            0x0203 => { // WM_LBUTTONDBLCLK
                if !ptr.is_null() && (*ptr).canvas_mode {
                    (*ptr).last_x = ((lparam & 0xFFFF) as i16) as i64;
                    (*ptr).last_y = (((lparam >> 16) & 0xFFFF) as i16) as i64;
                    (*ptr).ev_queue.push_back(22);
                }
                0
            }
            0x020A => { // WM_MOUSEWHEEL
                if !ptr.is_null() && (*ptr).canvas_mode {
                    let delta = ((wparam >> 16) & 0xFFFF) as u16 as i16;
                    let mut pt = POINT {
                        x: ((lparam & 0xFFFF) as u16 as i16) as i32,
                        y: (((lparam >> 16) & 0xFFFF) as u16 as i16) as i32,
                    };
                    ScreenToClient(hwnd, &mut pt);
                    (*ptr).last_x = pt.x as i64;
                    (*ptr).last_y = pt.y as i64;
                    if delta > 0 {
                        (*ptr).ev_queue.push_back(20);
                    } else if delta < 0 {
                        (*ptr).ev_queue.push_back(21);
                    }
                }
                0
            }
            0x0111 => { // WM_COMMAND
                if !ptr.is_null() {
                    let id = wparam & 0xFFFF;
                    let code = ((wparam >> 16) & 0xFFFF) as u16;
                    if id == ID_EDITOR && code == 0x0300 && !(*ptr).suppress_change {
                        SetTimer(hwnd, 1, 180, null());
                    } else if id == ID_EDITOR && (code == 0x0602 || code == 0x0400) && !(*ptr).suppress_change {
                        let first_ln = SendMessageW((*ptr).hwnd_editor, 0x00CE, 0, 0) as i64;
                        if first_ln != (*ptr).last_first_line {
                            (*ptr).last_first_line = first_ln;
                            let rc = RECT { left: 4, top: (*ptr).gutter_top, right: 44, bottom: (*ptr).height };
                            InvalidateRect(hwnd, &rc, 0);
                        }
                    } else if id == ID_COMBO_EX && code == 1 {
                        (*ptr).ev_queue.push_back(3);
                    } else if id == ID_COMBO_FMT && code == 1 {
                        (*ptr).ev_queue.push_back(4);
                    }
                }
                0
            }
            0x0002 => { // WM_DESTROY
                KillTimer(hwnd, 1);
                if !ptr.is_null() {
                    if !(*ptr).mem_dc.is_null() {
                        if !(*ptr).old_bmp.is_null() { SelectObject((*ptr).mem_dc, (*ptr).old_bmp); }
                        if !(*ptr).mem_bmp.is_null() { DeleteObject((*ptr).mem_bmp); }
                        DeleteDC((*ptr).mem_dc);
                        (*ptr).mem_dc = null_mut();
                        (*ptr).mem_bmp = null_mut();
                        (*ptr).old_bmp = null_mut();
                    }
                    if !(*ptr).real_hdc.is_null() {
                        ReleaseDC(hwnd, (*ptr).real_hdc);
                        (*ptr).real_hdc = null_mut();
                    }
                    if !(*ptr).cur_hicon.is_null() {
                        DestroyIcon((*ptr).cur_hicon);
                        (*ptr).cur_hicon = null_mut();
                    }
                    (*ptr).bmp_cache.clear();
                    (*ptr).ev_queue.push_back(0);
                }
                PostQuitMessage(0);
                0
            }
            0x0082 => { // WM_NCDESTROY
                SetWindowLongPtrW(hwnd, -21, 0);
                if WIN_PTR == ptr { WIN_PTR = null_mut(); }
                if !ptr.is_null() {
                    let boxed = Box::from_raw(ptr);
                    for hf in [boxed.font_ui_bold, boxed.font_mono, boxed.font_small, boxed.font_mono_out] {
                        if !hf.is_null() { DeleteObject(hf as HGDIOBJ); }
                    }
                }
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    unsafe fn set_text(hwnd: HWND, txt: &str) {
        let crlf = txt.replace("\r\n", "\n").replace('\n', "\r\n");
        let w = to_wide(&crlf);
        SendMessageW(hwnd, 0x000C, 0, w.as_ptr() as LPARAM);
    }

    unsafe fn apply_default_charformat(hwnd: HWND) {
        let mut cf = CHARFORMAT2W::default();
        cf.cbSize = std::mem::size_of::<CHARFORMAT2W>() as u32;
        cf.dwMask = 0x4000_0000 | 0x0000_0001;
        cf.crTextColor = rgb(226, 232, 240);
        SendMessageW(hwnd, 0x0444, 4, &cf as *const _ as LPARAM);
    }

    unsafe fn get_text(hwnd: HWND) -> String {
        let len_s = SendMessageW(hwnd, 0x000E, 0, 0);
        if len_s <= 0 { return String::new(); }
        let len = (len_s as usize).min(16 * 1024 * 1024);
        let mut buf = vec![0u16; len + 2];
        let copied_s = SendMessageW(hwnd, 0x000D, buf.len(), buf.as_mut_ptr() as LPARAM);
        if copied_s <= 0 { return String::new(); }
        let copied = (copied_s as usize).min(buf.len());
        String::from_utf16_lossy(&buf[..copied]).replace("\r\n", "\n")
    }

    pub fn win_create(title: &str, w: i64, h: i64, hidden: bool) -> i64 {
        unsafe {
            SetProcessDPIAware();
            if hidden { win_attach_console(); }
            let hinst = GetModuleHandleW(null());
            let rich = LoadLibraryExW(to_wide("msftedit.dll").as_ptr(), null_mut(), 0x0000_0800);
            let is_richedit = !rich.is_null();
            let edit_cls = to_wide(if is_richedit { "RICHEDIT50W" } else { "EDIT" });
            let combo_cls = to_wide("COMBOBOX");
            let cls = to_wide("StackCSelfHostedIDE");
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0x000B, lpfnWndProc: wnd_proc, cbClsExtra: 0, cbWndExtra: 0,
                hInstance: hinst, hIcon: null_mut(), hCursor: LoadCursorW(null_mut(), 32512 as *const u16),
                hbrBackground: null_mut(), lpszMenuName: null(), lpszClassName: cls.as_ptr(), hIconSm: null_mut(),
            };
            RegisterClassExW(&wc);
            let tw = to_wide(title);
            let main_style = 0x00CF_0000 | 0x0200_0000 | 0x0400_0000; // WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN | WS_CLIPSIBLINGS
            let hwnd = CreateWindowExW(0, cls.as_ptr(), tw.as_ptr(), main_style, -2147483648, -2147483648, w as i32, h as i32, null_mut(), null_mut(), hinst, null_mut());
            if hwnd.is_null() { return 0; }
            let hwnd_combo_ex = CreateWindowExW(0, combo_cls.as_ptr(), null(), 0x4000_0000 | 0x0400_0000 | 0x1000_0000 | 0x0003 | 0x0020_0000, 112, 9, 210, 260, hwnd, ID_COMBO_EX as HMENU, hinst, null_mut());
            let hwnd_combo_fmt = CreateWindowExW(0, combo_cls.as_ptr(), null(), 0x4000_0000 | 0x0400_0000 | 0x1000_0000 | 0x0003, (w as i32) - 96, 9, 84, 150, hwnd, ID_COMBO_FMT as HMENU, hinst, null_mut());
            let ed_base = 0x4000_0000 | 0x0400_0000 | 0x0020_0000 | 0x0010_0000 | 0x0004 | 0x0040 | 0x0080 | 0x1000 | 0x0001_0000;
            let hwnd_editor = CreateWindowExW(0, edit_cls.as_ptr(), null(), ed_base | 0x1000_0000, 44, 70, 600, 660, hwnd, ID_EDITOR as HMENU, hinst, null_mut());
            let ro_base = 0x4000_0000 | 0x0400_0000 | 0x0020_0000 | 0x0010_0000 | 0x0004 | 0x0040 | 0x0080 | 0x0800;
            let hwnd_output = CreateWindowExW(0, edit_cls.as_ptr(), null(), ro_base | 0x1000_0000, 700, 320, 620, 440, hwnd, ID_OUTPUT as HMENU, hinst, null_mut());
            let hwnd_codegen = CreateWindowExW(0, edit_cls.as_ptr(), null(), ro_base, 700, 320, 620, 440, hwnd, ID_CODEGEN as HMENU, hinst, null_mut());

            let segoe = to_wide("Segoe UI");
            let consolas = to_wide("Consolas");
            let font_ui_bold = CreateFontW(-15, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, 5, 0, segoe.as_ptr());
            let font_mono = CreateFontW(-15, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, consolas.as_ptr());
            let font_small = CreateFontW(-13, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, segoe.as_ptr());
            let font_mono_out = CreateFontW(-14, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, consolas.as_ptr());

            SendMessageW(hwnd_combo_ex, 0x0030, font_small as WPARAM, 1);
            SendMessageW(hwnd_combo_fmt, 0x0030, font_small as WPARAM, 1);
            SendMessageW(hwnd_editor, 0x0030, font_mono as WPARAM, 1);
            SendMessageW(hwnd_output, 0x0030, font_mono_out as WPARAM, 1);
            SendMessageW(hwnd_codegen, 0x0030, font_mono_out as WPARAM, 1);

            for lbl in ["jsonl", "line", "human"] {
                let lw = to_wide(lbl);
                SendMessageW(hwnd_combo_fmt, 0x0143, 0, lw.as_ptr() as LPARAM);
            }
            SendMessageW(hwnd_combo_fmt, 0x014E, 0, 0);

            if is_richedit {
                for &hed in &[hwnd_editor, hwnd_output, hwnd_codegen] {
                    SendMessageW(hed, 0x0443, 0, rgb(9, 15, 29) as LPARAM); // EM_SETBKGNDCOLOR
                    apply_default_charformat(hed);
                    SendMessageW(hed, 0x0435, 0, 0x7FFF_FFFF as LPARAM); // EM_EXLIMITTEXT
                    SendMessageW(hed, 0x00D3, 3, ((8 << 16) | 8) as LPARAM); // EM_SETMARGINS
                }
                SendMessageW(hwnd_editor, 0x0445, 0, 0x0001 | 0x0002 | 0x0004); // ENM_CHANGE | ENM_UPDATE | ENM_SCROLL
                let tabs: i32 = 16;
                SendMessageW(hwnd_editor, 0x00CB, 1, &tabs as *const i32 as LPARAM);
            }

            let st = Box::new(WinState {
                hwnd, hwnd_combo_ex, hwnd_combo_fmt, hwnd_editor, hwnd_output, hwnd_codegen,
                font_ui_bold, font_mono, font_small, font_mono_out, cur_hicon: null_mut(),
                bmp_cache: HashMap::new(), is_richedit, canvas_mode: false, suppress_change: false,
                width: w as i32, height: h as i32, gutter_top: 70, last_first_line: 0,
                ev_queue: VecDeque::new(), last_x: 0, last_y: 0,
                paint_ps: std::mem::zeroed(), real_hdc: null_mut(), mem_dc: null_mut(),
                mem_bmp: null_mut(), old_bmp: null_mut(), hl_sel_start: 0, hl_sel_end: 0,
                hl_scroll: POINT::default(), hl_line_starts: Vec::new(),
            });
            let ptr = Box::into_raw(st);
            WIN_PTR = ptr;
            SetWindowLongPtrW(hwnd, -21, ptr as isize);
            let mut rc = RECT::default();
            GetClientRect(hwnd, &mut rc);
            (*ptr).width = (rc.right - rc.left).max(640);
            (*ptr).height = (rc.bottom - rc.top).max(420);
            if !hidden { ShowWindow(hwnd, 5); UpdateWindow(hwnd); }
            1
        }
    }

    pub fn win_poll_event(_id: i64) -> i64 {
        unsafe {
            if WIN_PTR.is_null() { return 0; }
            if let Some(ev) = (*WIN_PTR).ev_queue.pop_front() { return ev; }
            let mut msg = MSG::default();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                if msg.message == 0x0100 { // WM_KEYDOWN
                    let ctrl = (GetKeyState(0x11) as u16 & 0x8000) != 0;
                    if msg.wParam == 0x74 { return 5; } // F5 Check
                    if msg.wParam == 0x75 { return 6; } // F6 Run
                    if msg.wParam == 0x76 { return 10; } // F7 Build .exe
                    if msg.wParam == 0x77 { return 13; } // F8 Build .sae
                    if ctrl && msg.wParam == ('S' as usize) { return 7; } // Ctrl+S Save
                    if ctrl && msg.wParam == ('O' as usize) { return 11; } // Ctrl+O Open
                    if ctrl && msg.wParam == ('N' as usize) { return 12; } // Ctrl+N New
                    if !WIN_PTR.is_null() && (*WIN_PTR).canvas_mode {
                        match msg.wParam {
                            0x26 => return 23, // Up
                            0x28 => return 24, // Down
                            0x21 => return 25, // PgUp
                            0x22 => return 26, // PgDn
                            0x0D => return 27, // Enter
                            0x1B => return 28, // Esc
                            _ => {}
                        }
                    }
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
                if WIN_PTR.is_null() { return 0; }
                if let Some(ev) = (*WIN_PTR).ev_queue.pop_front() { return ev; }
            }
            0
        }
    }

    pub fn win_ev_x(_id: i64) -> i64 { unsafe { if WIN_PTR.is_null() { 0 } else { (*WIN_PTR).last_x } } }
    pub fn win_ev_y(_id: i64) -> i64 { unsafe { if WIN_PTR.is_null() { 0 } else { (*WIN_PTR).last_y } } }
    pub fn win_width(_id: i64) -> i64 { unsafe { if WIN_PTR.is_null() { 1360 } else { (*WIN_PTR).width as i64 } } }
    pub fn win_height(_id: i64) -> i64 { unsafe { if WIN_PTR.is_null() { 850 } else { (*WIN_PTR).height as i64 } } }
    pub fn win_first_vis_line(_id: i64) -> i64 {
        unsafe { if WIN_PTR.is_null() { 0 } else { SendMessageW((*WIN_PTR).hwnd_editor, 0x00CE, 0, 0) as i64 } }
    }
    pub fn win_get_editor(_id: i64) -> String { unsafe { if WIN_PTR.is_null() { String::new() } else { get_text((*WIN_PTR).hwnd_editor) } } }
    pub fn win_set_editor(_id: i64, s: &str) {
        unsafe {
            if WIN_PTR.is_null() { return; }
            (*WIN_PTR).suppress_change = true;
            set_text((*WIN_PTR).hwnd_editor, s);
            (*WIN_PTR).last_first_line = 0;
            (*WIN_PTR).suppress_change = false;
        }
    }
    pub fn win_set_output(_id: i64, s: &str) {
        unsafe {
            if WIN_PTR.is_null() { return; }
            let st = &*WIN_PTR;
            set_text(st.hwnd_output, s);
            if st.is_richedit { apply_default_charformat(st.hwnd_output); }
            UpdateWindow(st.hwnd_output);
        }
    }
    pub fn win_set_codegen(_id: i64, s: &str) {
        unsafe {
            if WIN_PTR.is_null() { return; }
            let st = &*WIN_PTR;
            set_text(st.hwnd_codegen, s);
            if st.is_richedit { apply_default_charformat(st.hwnd_codegen); }
            UpdateWindow(st.hwnd_codegen);
        }
    }
    pub fn win_set_title(_id: i64, s: &str) {
        unsafe { if !WIN_PTR.is_null() { let w = to_wide(s); SendMessageW((*WIN_PTR).hwnd, 0x000C, 0, w.as_ptr() as LPARAM); } }
    }
    pub fn win_set_tab(_id: i64, tab: i64) {
        unsafe {
            if WIN_PTR.is_null() { return; }
            ShowWindow((*WIN_PTR).hwnd_output, if tab == 0 { 5 } else { 0 });
            ShowWindow((*WIN_PTR).hwnd_codegen, if tab == 3 { 5 } else { 0 });
            InvalidateRect((*WIN_PTR).hwnd, null(), 0);
        }
    }
    pub fn win_layout(_id: i64, split: i64, toolbar_h: i64, tab_y: i64) {
        unsafe {
            if WIN_PTR.is_null() { return; }
            let (hwnd, h_ce, h_cf, h_ed, h_out, h_cg, w, h, gtop) = {
                let p = WIN_PTR;
                let gtop = (toolbar_h as i32) + 26;
                (*p).gutter_top = gtop;
                ((*p).hwnd, (*p).hwnd_combo_ex, (*p).hwnd_combo_fmt, (*p).hwnd_editor, (*p).hwnd_output, (*p).hwnd_codegen, (*p).width, (*p).height, gtop)
            };
            MoveWindow(h_ce, 112, 9, 206, 260, 1);
            MoveWindow(h_cf, w - 94, 9, 84, 150, 1);
            MoveWindow(h_ed, 44, gtop, (split as i32) - 48, h - gtop - 6, 1);
            let rx = (split as i32) + 6; let rw = w - rx - 10;
            let mut ty = tab_y as i32;
            if ty + 180 > h { ty = h - 180; }
            let by = ty + 30; let bh = (h - by - 10).max(120);
            MoveWindow(h_out, rx + 2, by, rw - 4, bh, 1);
            MoveWindow(h_cg, rx + 2, by, rw - 4, bh, 1);
            InvalidateRect(hwnd, null(), 0);
        }
    }
    pub fn win_combo_add_ex(_id: i64, s: &str) {
        unsafe { if !WIN_PTR.is_null() { let w = to_wide(s); SendMessageW((*WIN_PTR).hwnd_combo_ex, 0x0143, 0, w.as_ptr() as LPARAM); } }
    }
    pub fn win_combo_sel_ex(_id: i64, idx: i64) {
        unsafe { if !WIN_PTR.is_null() { SendMessageW((*WIN_PTR).hwnd_combo_ex, 0x014E, idx as WPARAM, 0); } }
    }
    pub fn win_combo_get_ex(_id: i64) -> i64 {
        unsafe { if WIN_PTR.is_null() { -1 } else { SendMessageW((*WIN_PTR).hwnd_combo_ex, 0x0147, 0, 0) as i64 } }
    }
    pub fn win_combo_get_fmt(_id: i64) -> i64 {
        unsafe { if WIN_PTR.is_null() { 0 } else { SendMessageW((*WIN_PTR).hwnd_combo_fmt, 0x0147, 0, 0) as i64 } }
    }
    pub fn win_invalidate(_id: i64) { unsafe { if !WIN_PTR.is_null() { InvalidateRect((*WIN_PTR).hwnd, null(), 0); } } }
    pub fn win_begin_paint(_id: i64) {
        unsafe {
            if WIN_PTR.is_null() { return; }
            let p = WIN_PTR;
            if !(*p).mem_dc.is_null() {
                if !(*p).old_bmp.is_null() { SelectObject((*p).mem_dc, (*p).old_bmp); }
                if !(*p).mem_bmp.is_null() { DeleteObject((*p).mem_bmp); }
                DeleteDC((*p).mem_dc);
                (*p).mem_dc = null_mut();
                (*p).mem_bmp = null_mut();
                (*p).old_bmp = null_mut();
            }
            if !(*p).real_hdc.is_null() {
                ReleaseDC((*p).hwnd, (*p).real_hdc);
                (*p).real_hdc = null_mut();
            }
            let hwnd = (*p).hwnd;
            let w = (*p).width.max(1);
            let h = (*p).height.max(1);
            let dc = GetDC(hwnd);
            if dc.is_null() { return; }
            let mem_dc = CreateCompatibleDC(dc);
            if mem_dc.is_null() { ReleaseDC(hwnd, dc); return; }
            let mem_bmp = CreateCompatibleBitmap(dc, w, h);
            if mem_bmp.is_null() { DeleteDC(mem_dc); ReleaseDC(hwnd, dc); return; }
            let old_bmp = SelectObject(mem_dc, mem_bmp);
            if WIN_PTR.is_null() {
                SelectObject(mem_dc, old_bmp);
                DeleteObject(mem_bmp);
                DeleteDC(mem_dc);
                ReleaseDC(hwnd, dc);
                return;
            }
            (*WIN_PTR).real_hdc = dc;
            (*WIN_PTR).mem_dc = mem_dc;
            (*WIN_PTR).mem_bmp = mem_bmp;
            (*WIN_PTR).old_bmp = old_bmp;
        }
    }
    pub fn win_end_paint(_id: i64) {
        unsafe {
            if WIN_PTR.is_null() { return; }
            let (hwnd, real_hdc, mem_dc, mem_bmp, old_bmp, canvas_mode, gtop, width, height, h_ed, font_mono, is_re) = {
                let p = WIN_PTR;
                ((*p).hwnd, (*p).real_hdc, (*p).mem_dc, (*p).mem_bmp, (*p).old_bmp, (*p).canvas_mode, (*p).gutter_top, (*p).width, (*p).height, (*p).hwnd_editor, (*p).font_mono, (*p).is_richedit)
            };
            if !mem_dc.is_null() && !real_hdc.is_null() {
                if !canvas_mode {
                    let gbot = height - 8;
                    if gbot > gtop + 16 {
                        let first_vis = (SendMessageW(h_ed, 0x00CE, 0, 0) as i64).max(0);
                        let total_lines = (SendMessageW(h_ed, 0x00BA, 0, 0) as i64).max(1);
                        let caret_line = SendMessageW(h_ed, 0x00C9, (-1isize) as WPARAM, 0) as i64;
                        let prev_font = SelectObject(mem_dc, font_mono);
                        SetBkMode(mem_dc, 1);
                        let mut ln = first_vis;
                        while ln < total_lines {
                            let gy = if is_re {
                                let cidx = SendMessageW(h_ed, 0x00BB, ln as WPARAM, 0);
                                if cidx < 0 { break; }
                                let mut pt = POINT::default();
                                SendMessageW(h_ed, 0x00D6, &mut pt as *mut POINT as WPARAM, cidx as LPARAM);
                                gtop + pt.y
                            } else {
                                gtop + 2 + ((ln - first_vis) as i32) * 16
                            };
                            if gy + 16 > gbot { break; }
                            if gy >= gtop - 2 {
                                let active = ln == caret_line;
                                SetTextColor(mem_dc, if active { rgb(56, 189, 248) } else { rgb(100, 116, 139) });
                                let s = (ln + 1).to_string();
                                let w = to_wide(&s);
                                let mut rc = RECT { left: 6, top: gy.max(gtop), right: 41, bottom: (gy + 16).min(gbot) };
                                DrawTextW(mem_dc, w.as_ptr(), (w.len() - 1) as i32, &mut rc, 0x0020 | 0x0002);
                            }
                            ln += 1;
                        }
                        if !prev_font.is_null() { SelectObject(mem_dc, prev_font); }
                    }
                }
                BitBlt(real_hdc, 0, 0, width, height, mem_dc, 0, 0, 0x00CC_0020);
                if !old_bmp.is_null() { SelectObject(mem_dc, old_bmp); }
                if !mem_bmp.is_null() { DeleteObject(mem_bmp); }
                DeleteDC(mem_dc);
                ReleaseDC(hwnd, real_hdc);
                if !WIN_PTR.is_null() {
                    (*WIN_PTR).mem_dc = null_mut();
                    (*WIN_PTR).mem_bmp = null_mut();
                    (*WIN_PTR).old_bmp = null_mut();
                    (*WIN_PTR).real_hdc = null_mut();
                }
            }
        }
    }
    pub fn win_fill_rect(_id: i64, x: i64, y: i64, w: i64, h: i64, r: i64, g: i64, b: i64, br: i64, bg: i64, bb: i64) {
        unsafe {
            if WIN_PTR.is_null() || (*WIN_PTR).mem_dc.is_null() { return; }
            let dc = (*WIN_PTR).mem_dc;
            let rc = RECT { left: x as i32, top: y as i32, right: (x + w) as i32, bottom: (y + h) as i32 };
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
    pub fn win_draw_text(_id: i64, s: &str, x: i64, y: i64, w: i64, h: i64, r: i64, g: i64, b: i64, align: i64, font_id: i64) {
        unsafe {
            if s.is_empty() || WIN_PTR.is_null() || (*WIN_PTR).mem_dc.is_null() { return; }
            let st = &*WIN_PTR;
            let f = match font_id {
                1 => st.font_ui_bold,
                2 => st.font_mono,
                3 => st.font_mono_out,
                _ => st.font_small,
            };
            let prev_font = SelectObject(st.mem_dc, f);
            SetTextColor(st.mem_dc, rgb(r, g, b));
            SetBkMode(st.mem_dc, 1);
            let flags = match align {
                3 => 0x0010 | 0x0800 | 0x2000, // DT_WORDBREAK | DT_NOPREFIX | DT_EDITCONTROL
                4 => 0x0020 | 0x8000 | 0x0800, // DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX
                _ => {
                    let aflag = match align { 1 => 1u32, 2 => 2u32, _ => 0u32 };
                    0x0020 | 0x0004 | 0x8000 | 0x0800 | aflag
                }
            };
            let wide = to_wide(s);
            let mut rc = RECT { left: x as i32, top: y as i32, right: (x + w) as i32, bottom: (y + h) as i32 };
            DrawTextW(st.mem_dc, wide.as_ptr(), wide.len().saturating_sub(1) as i32, &mut rc, flags);
            if !prev_font.is_null() { SelectObject(st.mem_dc, prev_font); }
        }
    }
    pub fn win_draw_bmp(_id: i64, path: &str, x: i64, y: i64, w: i64, h: i64) -> i64 {
        unsafe {
            if WIN_PTR.is_null() || (*WIN_PTR).mem_dc.is_null() || path.is_empty() { return 0; }
            let Ok(meta) = fs::metadata(path) else { return 0; };
            let file_len = meta.len();
            let mtime_secs = meta.modified().ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let st = &mut *WIN_PTR;
            let cached = st.bmp_cache.get(path).and_then(|(clen, cmt, iw, ih, buf)| {
                if *clen == file_len && *cmt == mtime_secs { Some((*iw, *ih, buf.as_ptr())) } else { None }
            });
            let (iw, ih, bits_ptr) = if let Some((cw, ch, cptr)) = cached {
                (cw, ch, cptr)
            } else {
                let Ok(bytes) = fs::read(path) else { return 0; };
                if bytes.len() < 54 || &bytes[0..2] != b"BM" { return 0; }
                let off = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
                let iw_raw = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
                let ih_raw = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
                if iw_raw == i32::MIN || ih_raw == i32::MIN { return 0; }
                let iw = iw_raw.unsigned_abs() as usize;
                let ih = ih_raw.unsigned_abs() as usize;
                let bpp = u16::from_le_bytes([bytes[28], bytes[29]]) as usize;
                if iw == 0 || ih == 0 || iw > 8192 || ih > 8192 || (bpp != 24 && bpp != 32) { return 0; }
                let ch = bpp / 8;
                let Some(row_raw) = iw.checked_mul(ch).and_then(|v| v.checked_add(3)) else { return 0; };
                let row_bytes = row_raw & !3;
                let Some(buf_bytes) = iw.checked_mul(ih).and_then(|v| v.checked_mul(4)) else { return 0; };
                let mut bgra = vec![255u8; buf_bytes];
                for ry in 0..ih {
                    let src_y = if ih_raw > 0 { ih - 1 - ry } else { ry };
                    let src_row = off + src_y * row_bytes;
                    if src_row + iw * ch > bytes.len() { break; }
                    for rx in 0..iw {
                        let s = src_row + rx * ch;
                        let d = (ry * iw + rx) * 4;
                        bgra[d] = bytes[s];
                        bgra[d + 1] = bytes[s + 1];
                        bgra[d + 2] = bytes[s + 2];
                        bgra[d + 3] = if ch == 4 { bytes[s + 3] } else { 255 };
                    }
                }
                if st.bmp_cache.len() >= 64 { st.bmp_cache.clear(); }
                st.bmp_cache.insert(path.to_string(), (file_len, mtime_secs, iw, ih, bgra));
                let Some(entry) = st.bmp_cache.get(path) else { return 0; };
                (entry.2, entry.3, entry.4.as_ptr())
            };
            let scale = ((w.max(16) as f64) / (iw as f64)).min((h.max(16) as f64) / (ih as f64));
            let dw = ((iw as f64) * scale).round() as i32;
            let dh = ((ih as f64) * scale).round() as i32;
            let dx = (x as i32) + ((w as i32 - dw) / 2);
            let dy = (y as i32) + ((h as i32 - dh) / 2);
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: iw as i32, biHeight: -(ih as i32), biPlanes: 1, biBitCount: 32,
                    biCompression: 0, biSizeImage: 0, biXPelsPerMeter: 0, biYPelsPerMeter: 0, biClrUsed: 0, biClrImportant: 0,
                },
                bmiColors: [RGBQUAD::default()],
            };
            StretchDIBits(st.mem_dc, dx, dy, dw, dh, 0, 0, iw as i32, ih as i32, bits_ptr as *const c_void, &bmi, 0, 0x00CC_0020);
            1
        }
    }
    pub fn win_hl_begin(_id: i64) {
        unsafe {
            if WIN_PTR.is_null() { return; }
            let h_ed = {
                let p = WIN_PTR;
                if !(*p).is_richedit { return; }
                (*p).suppress_change = true;
                (*p).hwnd_editor
            };
            SendMessageW(h_ed, 0x0445, 0, 0);
            SendMessageW(h_ed, 0x000B, 0, 0);
            let mut sel_s = 0u32;
            let mut sel_e = 0u32;
            let mut scr = POINT::default();
            SendMessageW(h_ed, 0x00B0, &mut sel_s as *mut u32 as WPARAM, &mut sel_e as *mut u32 as LPARAM);
            SendMessageW(h_ed, 0x04DD, 0, &mut scr as *mut POINT as LPARAM);
            if !WIN_PTR.is_null() {
                (*WIN_PTR).hl_sel_start = sel_s;
                (*WIN_PTR).hl_sel_end = sel_e;
                (*WIN_PTR).hl_scroll = scr;
            }
            apply_default_charformat(h_ed);
        }
    }
    pub fn win_hl_span(_id: i64, s: i64, e: i64, r: i64, g: i64, b: i64, bold: bool) {
        unsafe {
            if WIN_PTR.is_null() { return; }
            let st = &*WIN_PTR;
            if !st.is_richedit { return; }
            let mut cf = CHARFORMAT2W::default();
            cf.cbSize = std::mem::size_of::<CHARFORMAT2W>() as u32;
            cf.dwMask = 0x4000_0000 | 0x0000_0001;
            cf.crTextColor = rgb(r, g, b);
            cf.dwEffects = if bold { 1 } else { 0 };
            SendMessageW(st.hwnd_editor, 0x00B1, s.max(0) as WPARAM, e.max(s) as LPARAM);
            SendMessageW(st.hwnd_editor, 0x0444, 1, &cf as *const _ as LPARAM);
        }
    }
    pub fn win_hl_end(_id: i64) {
        unsafe {
            if WIN_PTR.is_null() { return; }
            let (is_re, h_ed, sel_s, sel_e, scr) = {
                let p = WIN_PTR;
                ((*p).is_richedit, (*p).hwnd_editor, (*p).hl_sel_start, (*p).hl_sel_end, (*p).hl_scroll)
            };
            if is_re {
                SendMessageW(h_ed, 0x00B1, sel_s as WPARAM, sel_e as LPARAM);
                SendMessageW(h_ed, 0x04DE, 0, &scr as *const POINT as LPARAM);
                SendMessageW(h_ed, 0x0445, 0, 0x0001 | 0x0002 | 0x0004);
                SendMessageW(h_ed, 0x000B, 1, 0);
                InvalidateRect(h_ed, null(), 0);
            }
            if !WIN_PTR.is_null() { (*WIN_PTR).suppress_change = false; }
        }
    }
    pub fn win_copy_clip(_id: i64, s: &str) {
        unsafe {
            if WIN_PTR.is_null() { return; }
            if OpenClipboard((*WIN_PTR).hwnd) == 0 { return; }
            EmptyClipboard();
            let w = to_wide(s);
            let hm = GlobalAlloc(0x0002, w.len() * 2);
            if !hm.is_null() {
                let p = GlobalLock(hm) as *mut u16;
                if !p.is_null() {
                    std::ptr::copy_nonoverlapping(w.as_ptr(), p, w.len());
                    GlobalUnlock(hm);
                    if SetClipboardData(13, hm).is_null() {
                        GlobalFree(hm);
                    }
                } else {
                    GlobalFree(hm);
                }
            }
            CloseClipboard();
        }
    }
    pub fn win_open_dlg(_id: i64, dir: &str) -> String {
        unsafe {
            let mut buf = vec![0u16; 512];
            let filt = to_wide("stackC Files (*.sc)\0*.sc\0All Files (*.*)\0*.*\0\0");
            let init = to_wide(dir);
            let mut ofn = OPENFILENAMEW {
                lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
                hwndOwner: if WIN_PTR.is_null() { null_mut() } else { (*WIN_PTR).hwnd },
                hInstance: null_mut(), lpstrFilter: filt.as_ptr(), lpstrCustomFilter: null_mut(), nMaxCustFilter: 0,
                nFilterIndex: 1, lpstrFile: buf.as_mut_ptr(), nMaxFile: buf.len() as u32,
                lpstrFileTitle: null_mut(), nMaxFileTitle: 0, lpstrInitialDir: init.as_ptr(),
                lpstrTitle: null(), Flags: 0x1808, nFileOffset: 0, nFileExtension: 0,
                lpstrDefExt: null(), lCustData: 0, lpfnHook: null(), lpTemplateName: null(),
                pvReserved: null_mut(), dwReserved: 0, FlagsEx: 0,
            };
            if GetOpenFileNameW(&mut ofn) != 0 {
                let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
                String::from_utf16_lossy(&buf[..end])
            } else { String::new() }
        }
    }
    pub fn win_save_dlg(_id: i64) -> String {
        unsafe {
            let mut buf = vec![0u16; 512];
            let filt = to_wide("stackC Files (*.sc)\0*.sc\0All Files (*.*)\0*.*\0\0");
            let ext = to_wide("sc");
            let mut ofn = OPENFILENAMEW {
                lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
                hwndOwner: if WIN_PTR.is_null() { null_mut() } else { (*WIN_PTR).hwnd },
                hInstance: null_mut(), lpstrFilter: filt.as_ptr(), lpstrCustomFilter: null_mut(), nMaxCustFilter: 0,
                nFilterIndex: 1, lpstrFile: buf.as_mut_ptr(), nMaxFile: buf.len() as u32,
                lpstrFileTitle: null_mut(), nMaxFileTitle: 0, lpstrInitialDir: null(),
                lpstrTitle: null(), Flags: 0x080A, nFileOffset: 0, nFileExtension: 0,
                lpstrDefExt: ext.as_ptr(), lCustData: 0, lpfnHook: null(), lpTemplateName: null(),
                pvReserved: null_mut(), dwReserved: 0, FlagsEx: 0,
            };
            if GetSaveFileNameW(&mut ofn) != 0 {
                let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
                String::from_utf16_lossy(&buf[..end])
            } else { String::new() }
        }
    }
    pub fn win_destroy(_id: i64) { unsafe { if !WIN_PTR.is_null() { DestroyWindow((*WIN_PTR).hwnd); } } }
    pub fn win_attach_console() {
        unsafe {
            let h = GetStdHandle(0xFFFF_FFF5u32);
            if h.is_null() || h == (-1isize as *mut c_void) || GetFileType(h) == 0 {
                AttachConsole(u32::MAX);
            }
        }
    }
    pub fn win_set_canvas_mode(_id: i64) {
        unsafe {
            if WIN_PTR.is_null() { return; }
            let (hwnd, hs) = {
                let p = WIN_PTR;
                (*p).canvas_mode = true;
                ((*p).hwnd, [(*p).hwnd_combo_ex, (*p).hwnd_combo_fmt, (*p).hwnd_editor, (*p).hwnd_output, (*p).hwnd_codegen])
            };
            for h in hs {
                if !h.is_null() { ShowWindow(h, 0); }
            }
            InvalidateRect(hwnd, null(), 0);
        }
    }
    pub fn win_open_sae_dlg(_id: i64, dir: &str) -> String {
        unsafe {
            let mut buf = vec![0u16; 512];
            let filt = to_wide("stackC Packages (*.sai;*.sae)\0*.sai;*.sae\0stackC Installers (*.sai)\0*.sai\0stackC Executables (*.sae)\0*.sae\0All Files (*.*)\0*.*\0\0");
            let init = to_wide(dir);
            let mut ofn = OPENFILENAMEW {
                lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
                hwndOwner: if WIN_PTR.is_null() { null_mut() } else { (*WIN_PTR).hwnd },
                hInstance: null_mut(), lpstrFilter: filt.as_ptr(), lpstrCustomFilter: null_mut(), nMaxCustFilter: 0,
                nFilterIndex: 1, lpstrFile: buf.as_mut_ptr(), nMaxFile: buf.len() as u32,
                lpstrFileTitle: null_mut(), nMaxFileTitle: 0, lpstrInitialDir: init.as_ptr(),
                lpstrTitle: null(), Flags: 0x1808, nFileOffset: 0, nFileExtension: 0,
                lpstrDefExt: null(), lCustData: 0, lpfnHook: null(), lpTemplateName: null(),
                pvReserved: null_mut(), dwReserved: 0, FlagsEx: 0,
            };
            if GetOpenFileNameW(&mut ofn) != 0 {
                let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
                String::from_utf16_lossy(&buf[..end])
            } else { String::new() }
        }
    }
    pub fn win_set_icon_bmp(_id: i64, bmp_path: &str) -> i64 {
        unsafe {
            if WIN_PTR.is_null() || bmp_path.is_empty() { return 0; }
            let Ok(bytes) = fs::read(bmp_path) else { return 0; };
            if bytes.len() < 54 || &bytes[0..2] != b"BM" { return 0; }
            let off = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
            let iw = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]).unsigned_abs() as usize;
            let ih_raw = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
            let ih = ih_raw.unsigned_abs() as usize;
            let bpp = u16::from_le_bytes([bytes[28], bytes[29]]) as usize;
            if iw == 0 || ih == 0 || iw > 256 || ih > 256 || (bpp != 24 && bpp != 32) { return 0; }
            let ch = bpp / 8;
            let row_bytes = (iw * ch + 3) & !3;
            let mut bgra = vec![255u8; iw * ih * 4];
            for ry in 0..ih {
                let src_y = if ih_raw > 0 { ih - 1 - ry } else { ry };
                let src_row = off + src_y * row_bytes;
                if src_row + iw * ch > bytes.len() { break; }
                for rx in 0..iw {
                    let s = src_row + rx * ch;
                    let d = (ry * iw + rx) * 4;
                    bgra[d] = bytes[s];
                    bgra[d + 1] = bytes[s + 1];
                    bgra[d + 2] = bytes[s + 2];
                    bgra[d + 3] = if ch == 4 { bytes[s + 3] } else { 255 };
                }
            }
            let hbm_color = CreateBitmap(iw as i32, ih as i32, 1, 32, bgra.as_ptr() as *const c_void);
            let mask_stride = ((iw + 15) / 16) * 2;
            let mask_bits = vec![0u8; mask_stride * ih];
            let hbm_mask = CreateBitmap(iw as i32, ih as i32, 1, 1, mask_bits.as_ptr() as *const c_void);
            if hbm_color.is_null() || hbm_mask.is_null() {
                if !hbm_color.is_null() { DeleteObject(hbm_color); }
                if !hbm_mask.is_null() { DeleteObject(hbm_mask); }
                return 0;
            }
            let ii = ICONINFO { fIcon: 1, xHotspot: 0, yHotspot: 0, hbmMask: hbm_mask, hbmColor: hbm_color };
            let hicon = CreateIconIndirect(&ii);
            DeleteObject(hbm_color);
            DeleteObject(hbm_mask);
            if hicon.is_null() { return 0; }
            if !(*WIN_PTR).cur_hicon.is_null() {
                DestroyIcon((*WIN_PTR).cur_hicon);
            }
            (*WIN_PTR).cur_hicon = hicon;
            SendMessageW((*WIN_PTR).hwnd, 0x0080, 0, hicon as LPARAM);
            SendMessageW((*WIN_PTR).hwnd, 0x0080, 1, hicon as LPARAM);
            1
        }
    }
}
use sc_win32::*;
