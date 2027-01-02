//! Pure-Rust Win32 FFI bindings and GDI/RichEdit helpers for stackide.exe (zero external crates).
#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::c_void;
use std::ptr::{null, null_mut};

pub use crate::deep_hw::enable_per_monitor_dpi_v2;
#[cfg(windows)]
pub use crate::deep_hw::load_system_dll_w;

pub type HWND = *mut c_void;
pub type HINSTANCE = *mut c_void;
pub type HMODULE = *mut c_void;
pub type HDC = *mut c_void;
pub type HBITMAP = *mut c_void;
pub type HBRUSH = *mut c_void;
pub type HPEN = *mut c_void;
pub type HFONT = *mut c_void;
pub type HGDIOBJ = *mut c_void;
pub type HICON = *mut c_void;
pub type HCURSOR = *mut c_void;
pub type HMENU = *mut c_void;
pub type HGLOBAL = *mut c_void;
pub type WPARAM = usize;
pub type LPARAM = isize;
pub type LRESULT = isize;
pub type ATOM = u16;
pub type BOOL = i32;
pub type COLORREF = u32;

pub type WNDPROC = unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct POINT {
    pub x: i32,
    pub y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RECT {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
pub struct WNDCLASSEXW {
    pub cbSize: u32,
    pub style: u32,
    pub lpfnWndProc: WNDPROC,
    pub cbClsExtra: i32,
    pub cbWndExtra: i32,
    pub hInstance: HINSTANCE,
    pub hIcon: HICON,
    pub hCursor: HCURSOR,
    pub hbrBackground: HBRUSH,
    pub lpszMenuName: *const u16,
    pub lpszClassName: *const u16,
    pub hIconSm: HICON,
}

#[repr(C)]
#[derive(Default)]
pub struct MSG {
    pub hwnd: HWND,
    pub message: u32,
    pub wParam: WPARAM,
    pub lParam: LPARAM,
    pub time: u32,
    pub pt: POINT,
    pub lPrivate: u32,
}

#[repr(C)]
pub struct PAINTSTRUCT {
    pub hdc: HDC,
    pub fErase: BOOL,
    pub rcPaint: RECT,
    pub fRestore: BOOL,
    pub fIncUpdate: BOOL,
    pub rgbReserved: [u8; 32],
}

#[repr(C)]
pub struct CHARFORMAT2W {
    pub cbSize: u32,
    pub dwMask: u32,
    pub dwEffects: u32,
    pub yHeight: i32,
    pub yOffset: i32,
    pub crTextColor: COLORREF,
    pub bCharSet: u8,
    pub bPitchAndFamily: u8,
    pub szFaceName: [u16; 32],
    pub _wPad2: u16, // Matches C++ CHARFORMAT2W : _charformatw pshpack4 tail padding (offset 90..92).
    pub wWeight: u16,
    pub sSpacing: i16,
    pub crBackColor: COLORREF,
    pub lcid: u32,
    pub dwReserved: u32,
    pub sStyle: i16,
    pub wKerning: u16,
    pub bUnderlineType: u8,
    pub bAnimation: u8,
    pub bRevAuthor: u8,
    pub bReserved1: u8,
}

impl Default for CHARFORMAT2W {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BITMAPINFOHEADER {
    pub biSize: u32,
    pub biWidth: i32,
    pub biHeight: i32,
    pub biPlanes: u16,
    pub biBitCount: u16,
    pub biCompression: u32,
    pub biSizeImage: u32,
    pub biXPelsPerMeter: i32,
    pub biYPelsPerMeter: i32,
    pub biClrUsed: u32,
    pub biClrImportant: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RGBQUAD {
    pub rgbBlue: u8,
    pub rgbGreen: u8,
    pub rgbRed: u8,
    pub rgbReserved: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BITMAPINFO {
    pub bmiHeader: BITMAPINFOHEADER,
    pub bmiColors: [RGBQUAD; 1],
}

pub const DIB_RGB_COLORS: u32 = 0;
pub const BI_RGB: u32 = 0;

#[repr(C)]
pub struct OPENFILENAMEW {
    pub lStructSize: u32,
    pub hwndOwner: HWND,
    pub hInstance: HINSTANCE,
    pub lpstrFilter: *const u16,
    pub lpstrCustomFilter: *mut u16,
    pub nMaxCustFilter: u32,
    pub nFilterIndex: u32,
    pub lpstrFile: *mut u16,
    pub nMaxFile: u32,
    pub lpstrFileTitle: *mut u16,
    pub nMaxFileTitle: u32,
    pub lpstrInitialDir: *const u16,
    pub lpstrTitle: *const u16,
    pub Flags: u32,
    pub nFileOffset: u16,
    pub nFileExtension: u16,
    pub lpstrDefExt: *const u16,
    pub lCustData: LPARAM,
    pub lpfnHook: *const c_void,
    pub lpTemplateName: *const u16,
    pub pvReserved: *mut c_void,
    pub dwReserved: u32,
    pub FlagsEx: u32,
}

// Constants
pub const CS_HREDRAW: u32 = 0x0002;
pub const CS_VREDRAW: u32 = 0x0001;
pub const CW_USEDEFAULT: i32 = 0x8000_0000u32 as i32;
pub const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
pub const WS_CLIPCHILDREN: u32 = 0x0200_0000;
pub const WS_CLIPSIBLINGS: u32 = 0x0400_0000;
pub const WS_CHILD: u32 = 0x4000_0000;
pub const WS_VISIBLE: u32 = 0x1000_0000;
pub const WS_VSCROLL: u32 = 0x0020_0000;
pub const WS_HSCROLL: u32 = 0x0010_0000;
pub const WS_TABSTOP: u32 = 0x0001_0000;
pub const ES_MULTILINE: u32 = 0x0004;
pub const ES_AUTOVSCROLL: u32 = 0x0040;
pub const ES_AUTOHSCROLL: u32 = 0x0080;
pub const ES_READONLY: u32 = 0x0800;
pub const ES_WANTRETURN: u32 = 0x1000;
pub const CBS_DROPDOWNLIST: u32 = 0x0003;
pub const SW_SHOW: i32 = 5;
pub const SW_HIDE: i32 = 0;

pub const WM_CREATE: u32 = 0x0001;
pub const WM_DESTROY: u32 = 0x0002;
pub const WM_SIZE: u32 = 0x0005;
pub const WM_SETTEXT: u32 = 0x000C;
pub const WM_SETREDRAW: u32 = 0x000B;
pub const WM_GETTEXT: u32 = 0x000D;
pub const WM_GETTEXTLENGTH: u32 = 0x000E;
pub const WM_PAINT: u32 = 0x000F;
pub const WM_ERASEBKGND: u32 = 0x0014;
pub const WM_SETFONT: u32 = 0x0030;
pub const WM_KEYDOWN: u32 = 0x0100;
pub const WM_COMMAND: u32 = 0x0111;
pub const WM_LBUTTONDOWN: u32 = 0x0201;
pub const WM_MOUSEMOVE: u32 = 0x0200;
pub const WM_TIMER: u32 = 0x0113;

pub const EN_CHANGE: u16 = 0x0300;
pub const EN_VSCROLL: u16 = 0x0602;
pub const CBN_SELCHANGE: u16 = 1;

pub const CB_ADDSTRING: u32 = 0x0143;
pub const CB_SETCURSEL: u32 = 0x014E;
pub const CB_GETCURSEL: u32 = 0x0147;
pub const CB_GETLBTEXT: u32 = 0x0148;
pub const CB_GETLBTEXTLEN: u32 = 0x0149;

pub const EM_SETSEL: u32 = 0x00B1;
pub const EM_GETFIRSTVISIBLELINE: u32 = 0x00CE;
pub const EM_EXLIMITTEXT: u32 = 0x0435;
pub const EM_SETBKGNDCOLOR: u32 = 0x0443;
pub const EM_SETCHARFORMAT: u32 = 0x0444;
pub const EM_SETEVENTMASK: u32 = 0x0445;
pub const EM_GETSCROLLPOS: u32 = 0x04DD;
pub const EM_SETSCROLLPOS: u32 = 0x04DE;
pub const EM_SETTABSTOPS: u32 = 0x00CB;
pub const SCF_SELECTION: WPARAM = 0x0001;
pub const SCF_ALL: WPARAM = 0x0004;
pub const CFM_COLOR: u32 = 0x4000_0000;
pub const CFM_BOLD: u32 = 0x0000_0001;
pub const CFE_BOLD: u32 = 0x0000_0001;
pub const ENM_CHANGE: isize = 0x0001;
pub const ENM_SCROLL: isize = 0x0004;

pub const VK_F5: usize = 0x74;
pub const VK_F6: usize = 0x75;
pub const VK_CONTROL: i32 = 0x11;

pub const IDC_ARROW: *const u16 = 32512 as *const u16;
pub const GWLP_USERDATA: i32 = -21;
pub const TRANSPARENT: i32 = 1;
pub const SRCCOPY: u32 = 0x00CC_0020;
pub const PS_SOLID: i32 = 0;
pub const DT_LEFT: u32 = 0x0000;
pub const DT_CENTER: u32 = 0x0001;
pub const DT_RIGHT: u32 = 0x0002;
pub const DT_VCENTER: u32 = 0x0004;
pub const DT_SINGLELINE: u32 = 0x0020;
pub const DT_END_ELLIPSIS: u32 = 0x8000;
pub const FW_NORMAL: i32 = 400;
pub const FW_BOLD: i32 = 700;
pub const DEFAULT_CHARSET: u32 = 1;
pub const CF_UNICODETEXT: u32 = 13;
pub const GMEM_MOVEABLE: u32 = 0x0002;
pub const OFN_FILEMUSTEXIST: u32 = 0x0000_1000;
pub const OFN_PATHMUSTEXIST: u32 = 0x0000_0800;
pub const OFN_NOCHANGEDIR: u32 = 0x0000_0008;
pub const OFN_OVERWRITEPROMPT: u32 = 0x0000_0002;
pub const ATTACH_PARENT_PROCESS: u32 = u32::MAX;

#[link(name = "user32")]
extern "system" {
    pub fn SetProcessDPIAware() -> BOOL;
    pub fn RegisterClassExW(lpwcx: *const WNDCLASSEXW) -> ATOM;
    pub fn CreateWindowExW(
        dwExStyle: u32,
        lpClassName: *const u16,
        lpWindowName: *const u16,
        dwStyle: u32,
        X: i32,
        Y: i32,
        nWidth: i32,
        nHeight: i32,
        hWndParent: HWND,
        hMenu: HMENU,
        hInstance: HINSTANCE,
        lpParam: *mut c_void,
    ) -> HWND;
    pub fn ShowWindow(hWnd: HWND, nCmdShow: i32) -> BOOL;
    pub fn UpdateWindow(hWnd: HWND) -> BOOL;
    pub fn FindWindowW(lpClassName: *const u16, lpWindowName: *const u16) -> HWND;
    pub fn PostMessageW(hWnd: HWND, Msg: u32, wParam: WPARAM, lParam: LPARAM) -> BOOL;
    pub fn DestroyWindow(hWnd: HWND) -> BOOL;
    pub fn GetMessageW(lpMsg: *mut MSG, hWnd: HWND, wMsgFilterMin: u32, wMsgFilterMax: u32) -> BOOL;
    pub fn TranslateMessage(lpMsg: *const MSG) -> BOOL;
    pub fn DispatchMessageW(lpMsg: *const MSG) -> LRESULT;
    pub fn PostQuitMessage(nExitCode: i32);
    pub fn DefWindowProcW(hWnd: HWND, Msg: u32, wParam: WPARAM, lParam: LPARAM) -> LRESULT;
    pub fn SendMessageW(hWnd: HWND, Msg: u32, wParam: WPARAM, lParam: LPARAM) -> LRESULT;
    pub fn InvalidateRect(hWnd: HWND, lpRect: *const RECT, bErase: BOOL) -> BOOL;
    pub fn BeginPaint(hWnd: HWND, lpPaint: *mut PAINTSTRUCT) -> HDC;
    pub fn EndPaint(hWnd: HWND, lpPaint: *const PAINTSTRUCT) -> BOOL;
    pub fn GetClientRect(hWnd: HWND, lpRect: *mut RECT) -> BOOL;
    pub fn MoveWindow(hWnd: HWND, X: i32, Y: i32, nWidth: i32, nHeight: i32, bRepaint: BOOL) -> BOOL;
    pub fn LoadCursorW(hInstance: HINSTANCE, lpCursorName: *const u16) -> HCURSOR;
    pub fn SetWindowLongPtrW(hWnd: HWND, nIndex: i32, dwNewLong: isize) -> isize;
    pub fn GetWindowLongPtrW(hWnd: HWND, nIndex: i32) -> isize;
    pub fn GetKeyState(nVirtKey: i32) -> i16;
    pub fn FillRect(hDC: HDC, lprc: *const RECT, hbr: HBRUSH) -> i32;
    pub fn FrameRect(hDC: HDC, lprc: *const RECT, hbr: HBRUSH) -> i32;
    pub fn DrawTextW(hdc: HDC, lpchText: *const u16, cchText: i32, lprc: *mut RECT, format: u32) -> i32;
    pub fn SetTimer(hWnd: HWND, nIDEvent: usize, uElapse: u32, lpTimerFunc: *const c_void) -> usize;
    pub fn KillTimer(hWnd: HWND, uIDEvent: usize) -> BOOL;
    pub fn OpenClipboard(hWndNewOwner: HWND) -> BOOL;
    pub fn EmptyClipboard() -> BOOL;
    pub fn SetClipboardData(uFormat: u32, hMem: HGLOBAL) -> HGLOBAL;
    pub fn CloseClipboard() -> BOOL;
}

#[link(name = "gdi32")]
extern "system" {
    pub fn CreateCompatibleDC(hdc: HDC) -> HDC;
    pub fn CreateCompatibleBitmap(hdc: HDC, cx: i32, cy: i32) -> HBITMAP;
    pub fn SelectObject(hdc: HDC, h: HGDIOBJ) -> HGDIOBJ;
    pub fn BitBlt(hdc: HDC, x: i32, y: i32, cx: i32, cy: i32, hdcSrc: HDC, x1: i32, y1: i32, rop: u32) -> BOOL;
    pub fn DeleteObject(ho: HGDIOBJ) -> BOOL;
    pub fn DeleteDC(hdc: HDC) -> BOOL;
    pub fn CreateSolidBrush(color: COLORREF) -> HBRUSH;
    pub fn CreatePen(iStyle: i32, cWidth: i32, color: COLORREF) -> HPEN;
    pub fn CreateFontW(
        cHeight: i32,
        cWidth: i32,
        cEscapement: i32,
        cOrientation: i32,
        cWeight: i32,
        bItalic: u32,
        bUnderline: u32,
        bStrikeOut: u32,
        iCharSet: u32,
        iOutPrecision: u32,
        iClipPrecision: u32,
        iQuality: u32,
        iPitchAndFamily: u32,
        pszFaceName: *const u16,
    ) -> HFONT;
    pub fn SetTextColor(hdc: HDC, color: COLORREF) -> COLORREF;
    pub fn SetBkMode(hdc: HDC, mode: i32) -> i32;
    pub fn Rectangle(hdc: HDC, left: i32, top: i32, right: i32, bottom: i32) -> BOOL;
    pub fn RoundRect(hdc: HDC, left: i32, top: i32, right: i32, bottom: i32, width: i32, height: i32) -> BOOL;
    pub fn MoveToEx(hdc: HDC, x: i32, y: i32, lppt: *mut POINT) -> BOOL;
    pub fn LineTo(hdc: HDC, x: i32, y: i32) -> BOOL;
    pub fn StretchDIBits(
        hdc: HDC,
        xDest: i32,
        yDest: i32,
        DestWidth: i32,
        DestHeight: i32,
        xSrc: i32,
        ySrc: i32,
        SrcWidth: i32,
        SrcHeight: i32,
        lpBits: *const c_void,
        lpbmi: *const BITMAPINFO,
        iUsage: u32,
        rop: u32,
    ) -> i32;
}

#[link(name = "kernel32")]
extern "system" {
    pub fn GetModuleHandleW(lpModuleName: *const u16) -> HMODULE;
    pub fn LoadLibraryW(lpLibFileName: *const u16) -> HMODULE;
    pub fn GlobalAlloc(uFlags: u32, dwBytes: usize) -> HGLOBAL;
    pub fn GlobalLock(hMem: HGLOBAL) -> *mut c_void;
    pub fn GlobalUnlock(hMem: HGLOBAL) -> BOOL;
    pub fn GlobalFree(hMem: HGLOBAL) -> HGLOBAL;
    pub fn AttachConsole(dwProcessId: u32) -> BOOL;
}

#[link(name = "comdlg32")]
extern "system" {
    pub fn GetOpenFileNameW(lpofn: *mut OPENFILENAMEW) -> BOOL;
    pub fn GetSaveFileNameW(lpofn: *mut OPENFILENAMEW) -> BOOL;
}

pub const fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16)
}

pub fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Copies a UTF-8 string into the Windows clipboard as `CF_UNICODETEXT` (`13`).
/// Sanitizes embedded NULs, allocates/copies before opening the clipboard, retries
/// transiently locked clipboards, and frees global memory cleanly on any failure path.
pub fn set_clipboard_utf16(hwnd: HWND, text: &str) -> bool {
    const GMEM_MOVEABLE: u32 = 0x0002;
    const CF_UNICODETEXT: u32 = 13;
    let clean = if text.contains('\0') {
        std::borrow::Cow::Owned(text.replace('\0', ""))
    } else {
        std::borrow::Cow::Borrowed(text)
    };
    let wide = to_wide(&clean);
    let Some(byte_len) = wide.len().checked_mul(2) else {
        return false;
    };
    // SAFETY: allocates & initializes HGLOBAL before opening clipboard; GlobalFree only if
    // SetClipboardData does not take ownership.
    unsafe {
        let hmem = GlobalAlloc(GMEM_MOVEABLE, byte_len);
        if hmem.is_null() {
            return false;
        }
        let dst = GlobalLock(hmem) as *mut u16;
        if dst.is_null() {
            let _ = GlobalFree(hmem);
            return false;
        }
        std::ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
        let _ = GlobalUnlock(hmem);

        let mut opened = false;
        for attempt in 0..8u32 {
            if OpenClipboard(hwnd) != 0 {
                opened = true;
                break;
            }
            if attempt < 7 {
                std::thread::sleep(std::time::Duration::from_millis(6));
            }
        }
        if !opened {
            let _ = GlobalFree(hmem);
            return false;
        }
        if EmptyClipboard() == 0 {
            let _ = GlobalFree(hmem);
            let _ = CloseClipboard();
            return false;
        }
        let ok = !SetClipboardData(CF_UNICODETEXT, hmem).is_null();
        if !ok {
            let _ = GlobalFree(hmem);
        }
        let _ = CloseClipboard();
        ok
    }
}

pub unsafe fn get_window_text(hwnd: HWND) -> String {
    let raw_len = SendMessageW(hwnd, WM_GETTEXTLENGTH, 0, 0);
    if raw_len <= 0 {
        return String::new();
    }
    let len = (raw_len as usize).min(64 * 1024 * 1024);
    let mut buf = vec![0u16; len + 2];
    let raw_copied = SendMessageW(hwnd, WM_GETTEXT, buf.len(), buf.as_mut_ptr() as LPARAM);
    if raw_copied <= 0 {
        return String::new();
    }
    let copied = (raw_copied as usize).min(buf.len());
    String::from_utf16_lossy(&buf[..copied]).replace("\r\n", "\n")
}

pub unsafe fn set_window_text(hwnd: HWND, text: &str) {
    let crlf = text.replace("\r\n", "\n").replace('\n', "\r\n");
    let w = to_wide(&crlf);
    SendMessageW(hwnd, WM_SETTEXT, 0, w.as_ptr() as LPARAM);
}

pub unsafe fn create_font(face: &str, height: i32, bold: bool) -> HFONT {
    let wf = to_wide(face);
    CreateFontW(
        -height,
        0,
        0,
        0,
        if bold { FW_BOLD } else { FW_NORMAL },
        0,
        0,
        0,
        DEFAULT_CHARSET,
        0,
        0,
        5, // CLEARTYPE_QUALITY
        0,
        wf.as_ptr(),
    )
}

pub unsafe fn draw_filled_rect(hdc: HDC, r: RECT, fill: COLORREF, border: Option<COLORREF>) {
    let br = CreateSolidBrush(fill);
    FillRect(hdc, &r, br);
    DeleteObject(br);
    if let Some(bc) = border {
        let b_br = CreateSolidBrush(bc);
        FrameRect(hdc, &r, b_br);
        DeleteObject(b_br);
    }
}

pub unsafe fn draw_text_line(hdc: HDC, text: &str, mut r: RECT, color: COLORREF, align: u32) {
    let w: Vec<u16> = text.encode_utf16().collect();
    SetTextColor(hdc, color);
    SetBkMode(hdc, TRANSPARENT);
    DrawTextW(hdc, w.as_ptr(), w.len() as i32, &mut r, DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS | align);
}

pub unsafe fn draw_rgba_framebuffer(
    hdc: HDC,
    dest: RECT,
    img_w: usize,
    img_h: usize,
    rgba_pixels: &[u8],
) {
    let Some(need) = img_w.checked_mul(img_h).and_then(|p| p.checked_mul(4)) else {
        return;
    };
    if img_w == 0 || img_h == 0 || rgba_pixels.len() < need {
        return;
    }
    let dw = (dest.right - dest.left).max(1);
    let dh = (dest.bottom - dest.top).max(1);
    // Win32 top-down BGRA DIB (biHeight negative)
    let mut bgra = Vec::with_capacity(img_w * img_h * 4);
    for px in rgba_pixels.chunks_exact(4).take(img_w * img_h) {
        bgra.push(px[2]);
        bgra.push(px[1]);
        bgra.push(px[0]);
        bgra.push(px[3]);
    }
    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: img_w as i32,
            biHeight: -(img_h as i32),
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB,
            biSizeImage: 0,
            biXPelsPerMeter: 0,
            biYPelsPerMeter: 0,
            biClrUsed: 0,
            biClrImportant: 0,
        },
        bmiColors: [RGBQUAD::default()],
    };
    StretchDIBits(
        hdc,
        dest.left,
        dest.top,
        dw,
        dh,
        0,
        0,
        img_w as i32,
        img_h as i32,
        bgra.as_ptr() as *const c_void,
        &bmi,
        DIB_RGB_COLORS,
        SRCCOPY,
    );
}

pub unsafe fn copy_to_clipboard(hwnd: HWND, text: &str) {
    let _ = set_clipboard_utf16(hwnd, text);
}

pub unsafe fn open_file_dialog(hwnd: HWND, initial_dir: Option<&str>) -> Option<String> {
    let mut file_buf = vec![0u16; 512];
    let filter = to_wide("stackC Files (*.sc)\0*.sc\0All Files (*.*)\0*.*\0\0");
    let init = initial_dir.map(to_wide);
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
        lpstrInitialDir: init.as_ref().map(|v| v.as_ptr()).unwrap_or(null()),
        lpstrTitle: null(),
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

/// Sends `WM_CLOSE` to an existing top-level window matching `class_name` (if found).
pub fn close_window_by_class(class_name: &str) -> bool {
    let cls = to_wide(class_name);
    // SAFETY: NUL-terminated UTF-16 class name; posts asynchronous WM_CLOSE to matching HWND.
    unsafe {
        let hwnd = FindWindowW(cls.as_ptr(), null());
        if !hwnd.is_null() {
            let _ = PostMessageW(hwnd, 0x0010, 0, 0);
            true
        } else {
            false
        }
    }
}

pub unsafe fn save_file_dialog(hwnd: HWND) -> Option<String> {
    let mut file_buf = vec![0u16; 512];
    let filter = to_wide("stackC Files (*.sc)\0*.sc\0All Files (*.*)\0*.*\0\0");
    let def_ext = to_wide("sc");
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
        lpstrTitle: null(),
        Flags: OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
        nFileOffset: 0,
        nFileExtension: 0,
        lpstrDefExt: def_ext.as_ptr(),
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
