//! Shared software HUD rasterization primitives and zero-crate Win32 GDI DIB blitter.
//!
//! Consolidates the 4-way duplicated HUD canvas (`fill_rect`, `stroke_rect`, `draw_text`)
//! and `blit_rgba_gdi` FFI helper used across the interactive EcstaticaHF / Hyperfocal
//! showcase binaries.

use crate::hyperfocal::glyph_row;

#[cfg(windows)]
mod gdi_ffi {
    #[link(name = "user32")]
    extern "system" {
        pub fn GetDC(hwnd: isize) -> isize;
        pub fn ReleaseDC(hwnd: isize, hdc: isize) -> i32;
    }
    #[link(name = "gdi32")]
    extern "system" {
        pub fn SetStretchBltMode(hdc: isize, mode: i32) -> i32;
        pub fn GetStockObject(i: i32) -> *mut std::ffi::c_void;
        pub fn PatBlt(hdc: isize, x: i32, y: i32, w: i32, h: i32, rop: u32) -> i32;
    }
}

/// Computes `(dst_x, dst_y, dst_w, dst_h)` for scaling `src_w x src_h` into `win_w x win_h`.
pub fn compute_viewport_rect(
    win_w: i32,
    win_h: i32,
    src_w: usize,
    src_h: usize,
    scale_mode: &str,
) -> (i32, i32, i32, i32) {
    let ww = win_w.max(1);
    let wh = win_h.max(1);
    let sw = (src_w as i32).max(1);
    let sh = (src_h as i32).max(1);
    match scale_mode.trim().to_ascii_lowercase().as_str() {
        "fill" => (0, 0, ww, wh),
        "integer" => {
            let kx = ww / sw;
            let ky = wh / sh;
            let k = kx.min(ky);
            if k >= 1 {
                let dw = sw * k;
                let dh = sh * k;
                return ((ww - dw) / 2, (wh - dh) / 2, dw, dh);
            }
            // Fall back to aspect fit when window is smaller than 1x
            let dw_by_h = ((sw as i64 * wh as i64) / (sh as i64)) as i32;
            if dw_by_h <= ww {
                ((ww - dw_by_h) / 2, 0, dw_by_h.max(1), wh)
            } else {
                let dh_by_w = ((sh as i64 * ww as i64) / (sw as i64)) as i32;
                (0, (wh - dh_by_w) / 2, ww, dh_by_w.max(1))
            }
        }
        _ => {
            let dw_by_h = ((sw as i64 * wh as i64) / (sh as i64)) as i32;
            if dw_by_h <= ww {
                ((ww - dw_by_h) / 2, 0, dw_by_h.max(1), wh)
            } else {
                let dh_by_w = ((sh as i64 * ww as i64) / (sw as i64)) as i32;
                (0, (wh - dh_by_w) / 2, ww, dh_by_w.max(1))
            }
        }
    }
}

/// Blits a top-down RGBA8 buffer into a Win32 HWND using `aspect`, `fill`, or `integer` scaling,
/// painting pure black letterbox/pillarbox margins cleanly for fullscreen borderless windows.
#[cfg(windows)]
pub fn blit_rgba_gdi_scaled(
    hwnd: isize,
    w: usize,
    h: usize,
    rgba: &[u8],
    scale_mode: &str,
) {
    use crate::ide_win32::{
        GetClientRect, SelectObject, StretchDIBits, BITMAPINFO, BITMAPINFOHEADER, DIB_RGB_COLORS,
        HDC, HGDIOBJ, HWND, RECT, RGBQUAD, SRCCOPY,
    };
    use gdi_ffi::{GetDC, GetStockObject, PatBlt, ReleaseDC, SetStretchBltMode};
    let needed = w.saturating_mul(h).saturating_mul(4);
    if hwnd == 0 || w == 0 || h == 0 || rgba.len() < needed {
        return;
    }
    let mut bgra = vec![0u8; needed];
    for i in 0..(w * h) {
        let p = i * 4;
        bgra[p] = rgba[p + 2];
        bgra[p + 1] = rgba[p + 1];
        bgra[p + 2] = rgba[p];
        bgra[p + 3] = 255;
    }
    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: w as i32,
            biHeight: -(h as i32),
            biPlanes: 1,
            biBitCount: 32,
            biCompression: 0,
            biSizeImage: 0,
            biXPelsPerMeter: 0,
            biYPelsPerMeter: 0,
            biClrUsed: 0,
            biClrImportant: 0,
        },
        bmiColors: [RGBQUAD::default()],
    };
    let hwnd_ptr = hwnd as HWND;
    // SAFETY: Caller passes valid HWND; GetDC is checked and paired with ReleaseDC; black brush &
    // PatBlt stay strictly within GetClientRect bounds while `bgra`/`bmi` stay live for StretchDIBits.
    unsafe {
        let hdc = GetDC(hwnd);
        if hdc != 0 {
            let mut rect = RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 };
            GetClientRect(hwnd_ptr, &mut rect);
            let win_w = (rect.right - rect.left).max(1);
            let win_h = (rect.bottom - rect.top).max(1);
            let (dx, dy, dw, dh) = compute_viewport_rect(win_w, win_h, w, h, scale_mode);
            if dx > 0 || dy > 0 || dw < win_w || dh < win_h {
                let black_brush = GetStockObject(4); // BLACK_BRUSH
                let old_br = SelectObject(hdc as HDC, black_brush as HGDIOBJ);
                if dx > 0 {
                    PatBlt(hdc, 0, 0, dx, win_h, 0x00F0_0021);
                    PatBlt(hdc, dx + dw, 0, (win_w - (dx + dw)).max(0), win_h, 0x00F0_0021);
                }
                if dy > 0 {
                    PatBlt(hdc, 0, 0, win_w, dy, 0x00F0_0021);
                    PatBlt(hdc, 0, dy + dh, win_w, (win_h - (dy + dh)).max(0), 0x00F0_0021);
                }
                SelectObject(hdc as HDC, old_br);
            }
            SetStretchBltMode(hdc, 3); // COLORONCOLOR
            StretchDIBits(
                hdc as HDC,
                dx,
                dy,
                dw,
                dh,
                0,
                0,
                w as i32,
                h as i32,
                bgra.as_ptr() as *const std::ffi::c_void,
                &bmi,
                DIB_RGB_COLORS,
                SRCCOPY,
            );
            ReleaseDC(hwnd, hdc);
        }
    }
}

/// Blits a top-down RGBA8 pixel buffer into a Win32 HWND client area via `StretchDIBits`.
#[cfg(windows)]
pub fn blit_rgba_gdi(hwnd: isize, w: usize, h: usize, rgba: &[u8]) {
    use crate::ide_win32::{
        GetClientRect, StretchDIBits, BITMAPINFO, BITMAPINFOHEADER, DIB_RGB_COLORS, HDC, HWND, RECT,
        RGBQUAD, SRCCOPY,
    };
    use gdi_ffi::{GetDC, ReleaseDC};
    let needed = w.saturating_mul(h).saturating_mul(4);
    if hwnd == 0 || w == 0 || h == 0 || rgba.len() < needed {
        return;
    }
    let mut bgra = vec![0u8; needed];
    for i in 0..(w * h) {
        let p = i * 4;
        bgra[p] = rgba[p + 2];
        bgra[p + 1] = rgba[p + 1];
        bgra[p + 2] = rgba[p];
        bgra[p + 3] = 255;
    }
    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: w as i32,
            biHeight: -(h as i32),
            biPlanes: 1,
            biBitCount: 32,
            biCompression: 0,
            biSizeImage: 0,
            biXPelsPerMeter: 0,
            biYPelsPerMeter: 0,
            biClrUsed: 0,
            biClrImportant: 0,
        },
        bmiColors: [RGBQUAD::default()],
    };
    let hwnd_ptr = hwnd as HWND;
    // SAFETY: Caller supplies a valid Win32 HWND; GetDC is checked non-zero and paired with ReleaseDC,
    // `rect` is stack-allocated and initialized, and `bgra`/`bmi` remain live during StretchDIBits.
    unsafe {
        let hdc = GetDC(hwnd);
        if hdc != 0 {
            let mut rect = RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 };
            GetClientRect(hwnd_ptr, &mut rect);
            StretchDIBits(
                hdc as HDC,
                0,
                0,
                rect.right - rect.left,
                rect.bottom - rect.top,
                0,
                0,
                w as i32,
                h as i32,
                bgra.as_ptr() as *const std::ffi::c_void,
                &bmi,
                DIB_RGB_COLORS,
                SRCCOPY,
            );
            ReleaseDC(hwnd, hdc);
        }
    }
}

/// Fills an inclusive-exclusive rectangle `[x0..x1, y0..y1]` in an RGBA8 buffer.
/// When `blend` is true and `col[3] < 255`, alpha-blends over existing non-transparent pixels.
pub fn fill_rect_rgba(
    rgba: &mut [u8],
    w: usize,
    h: usize,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    col: [u8; 4],
    blend: bool,
) {
    let xa = x0.clamp(0, w as i32) as usize;
    let xb = x1.clamp(0, w as i32) as usize;
    let ya = y0.clamp(0, h as i32) as usize;
    let yb = y1.clamp(0, h as i32) as usize;
    if xb <= xa || yb <= ya || rgba.len() < w.saturating_mul(h).saturating_mul(4) {
        return;
    }
    let a = col[3] as u32;
    let x0u = xa * 4;
    let x1u = xb * 4;
    for py in ya..yb {
        let row = py * w * 4;
        let row_slice = &mut rgba[row + x0u..row + x1u];
        if !blend || a == 255 {
            for px in row_slice.chunks_exact_mut(4) {
                px.copy_from_slice(&col);
            }
        } else {
            let inv = 255 - a;
            for px in row_slice.chunks_exact_mut(4) {
                if px[3] == 0 {
                    px.copy_from_slice(&col);
                } else {
                    px[0] = ((col[0] as u32 * a + px[0] as u32 * inv) / 255) as u8;
                    px[1] = ((col[1] as u32 * a + px[1] as u32 * inv) / 255) as u8;
                    px[2] = ((col[2] as u32 * a + px[2] as u32 * inv) / 255) as u8;
                    px[3] = px[3].max(col[3]);
                }
            }
        }
    }
}

/// Strokes the border of `[x0..x1, y0..y1]` in an RGBA8 buffer with pixel `thickness`.
pub fn stroke_rect_rgba(
    rgba: &mut [u8],
    w: usize,
    h: usize,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    thickness: i32,
    col: [u8; 4],
    blend: bool,
) {
    let t = thickness.max(1);
    fill_rect_rgba(rgba, w, h, x0, y0, x1, y0 + t, col, blend);
    fill_rect_rgba(rgba, w, h, x0, y1 - t, x1, y1, col, blend);
    fill_rect_rgba(rgba, w, h, x0, y0, x0 + t, y1, col, blend);
    fill_rect_rgba(rgba, w, h, x1 - t, y0, x1, y1, col, blend);
}

/// Draws 5x7 bitmap HUD text using `hyperfocal::glyph_row` into an RGBA8 buffer.
pub fn draw_text_rgba(
    rgba: &mut [u8],
    w: usize,
    h: usize,
    x: i32,
    y: i32,
    scale: i32,
    text: &str,
    col: [u8; 4],
    uppercase: bool,
    compact_space: bool,
    blend: bool,
) {
    let s = scale.max(1);
    let mut cur_x = x;
    for &ch in text.as_bytes() {
        let b = if uppercase { ch.to_ascii_uppercase() } else { ch };
        if b == b' ' {
            cur_x += if compact_space { 5 * s } else { 6 * s };
            continue;
        }
        for row_i in 0..7usize {
            let bits = glyph_row(b, row_i);
            if bits == 0 {
                continue;
            }
            for col_i in 0..5usize {
                if (bits >> (4 - col_i)) & 1 != 0 {
                    let px = cur_x + (col_i as i32) * s;
                    let py = y + (row_i as i32) * s;
                    fill_rect_rgba(rgba, w, h, px, py, px + s, py + s, col, blend);
                }
            }
        }
        cur_x += 6 * s;
    }
}

/// Clickable top-bar HUD button rectangle in virtual 1280x720 coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HudButton {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
    pub label: &'static str,
    pub action: u8,
}

/// Hit-tests window client coordinates `(x, y)` against virtual 1280x720 `HudButton` rects.
pub fn hit_test_hud_button(
    buttons: &[HudButton],
    x: i32,
    y: i32,
    win_w: i32,
    win_h: i32,
) -> Option<u8> {
    if win_w <= 0 || win_h <= 0 {
        return None;
    }
    let sx = (x * 1280) / win_w;
    let sy = (y * 720) / win_h;
    for btn in buttons {
        if sx >= btn.x0 && sx <= btn.x1 && sy >= btn.y0 && sy <= btn.y1 {
            return Some(btn.action);
        }
    }
    None
}

/// Shared CLI options for `--render-bmp` offline showcase frame exporters.
#[derive(Clone, Debug)]
pub struct RenderBmpCliOpts {
    pub prefix: String,
    pub selector: Option<usize>,
    pub mood_idx: usize,
    pub no_hud: bool,
    pub extra_fx: bool,
    pub hover_norm: Option<(f32, f32)>,
    pub yaw_deg: Option<f32>,
    pub pitch_deg: Option<f32>,
    pub dist: Option<f32>,
    pub target_y: Option<f32>,
    pub time_opt: Option<f32>,
    pub width: usize,
    pub height: usize,
}

/// Parses shared `--render-bmp` arguments across interactive showcase binaries.
pub fn parse_render_bmp_cli_opts(args: &[String], default_prefix: &str) -> RenderBmpCliOpts {
    let mut opts = RenderBmpCliOpts {
        prefix: default_prefix.to_string(),
        selector: None,
        mood_idx: 0,
        no_hud: false,
        extra_fx: false,
        hover_norm: None,
        yaw_deg: None,
        pitch_deg: None,
        dist: None,
        target_y: None,
        time_opt: None,
        width: 1280,
        height: 720,
    };
    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--render-bmp" && i + 1 < args.len() {
            opts.prefix = args[i + 1].clone();
            i += 2;
            continue;
        }
        if let Some(v) = a
            .strip_prefix("--model=")
            .or_else(|| a.strip_prefix("--style="))
            .or_else(|| a.strip_prefix("--vista="))
        {
            if v != "all" {
                opts.selector = v.parse::<usize>().ok();
            }
        } else if let Some(v) = a.strip_prefix("--mood=") {
            opts.mood_idx = v.parse::<usize>().unwrap_or(0);
        } else if a == "--no-hud" {
            opts.no_hud = true;
        } else if a == "--fireworks" || a == "--sparkles" {
            opts.extra_fx = true;
        } else if let Some(v) = a.strip_prefix("--hover=") {
            if let Some((sx, sy)) = v.split_once(',') {
                if let (Ok(hx), Ok(hy)) = (sx.parse::<f32>(), sy.parse::<f32>()) {
                    opts.hover_norm = Some((hx.clamp(0.0, 1.0), hy.clamp(0.0, 1.0)));
                }
            }
        } else if let Some(v) = a.strip_prefix("--yaw=") {
            opts.yaw_deg = v.parse::<f32>().ok();
        } else if let Some(v) = a.strip_prefix("--pitch=") {
            opts.pitch_deg = v.parse::<f32>().ok();
        } else if let Some(v) = a.strip_prefix("--dist=") {
            opts.dist = v.parse::<f32>().ok();
        } else if let Some(v) = a.strip_prefix("--target-y=") {
            opts.target_y = v.parse::<f32>().ok();
        } else if let Some(v) = a.strip_prefix("--time=") {
            opts.time_opt = v.parse::<f32>().ok();
        } else if let Some(v) = a.strip_prefix("--res=") {
            if let Some((sw, sh)) = v.split_once('x') {
                opts.width = sw.parse::<usize>().unwrap_or(1280).clamp(160, 1920);
                opts.height = sh.parse::<usize>().unwrap_or(720).clamp(90, 1080);
            }
        }
        i += 1;
    }
    opts
}

/// Computes Rec.601 mean luminance `[0..255]` of an RGBA8 framebuffer (`len >= npx * 4`).
pub fn mean_rgba_luma(rgba: &[u8], npx: usize) -> f32 {
    if npx == 0 || rgba.len() < npx * 4 {
        return 0.0;
    }
    let mut luma = 0.0f64;
    for i in 0..npx {
        let p = i * 4;
        luma += 0.299 * (rgba[p] as f64)
            + 0.587 * (rgba[p + 1] as f64)
            + 0.114 * (rgba[p + 2] as f64);
    }
    (luma / (npx as f64)) as f32
}
