//! Pure zero-dependency mesh builder, Halton/glyph/BMP helpers, and 4D Hyper-Focal Glome (S^3)
//! lighting extracted from `src/hyperfocal.rs` (an_out = 0, cycles = 0).

pub struct MeshData {
    pub verts: Vec<f32>,
    pub idx: Vec<u32>,
    pub tris: usize,
}

pub struct MeshBuilder {
    pub verts: Vec<f32>,
    pub idx: Vec<u32>,
    pub vert_count: u32,
}

impl Default for MeshBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl MeshBuilder {
    pub fn new() -> Self {
        Self {
            verts: Vec::with_capacity(140_000 * 16),
            idx: Vec::with_capacity(250_000 * 3),
            vert_count: 0,
        }
    }

    pub fn add_surface_grid(
        &mut self,
        nu: usize,
        nv: usize,
        wrap_u: bool,
        mut eval_fn: impl FnMut(f64, f64, usize) -> ([f64; 3], [f64; 4]),
        part_id: f32,
        split_row: isize,
        split_mask_fn: Option<&dyn Fn([f64; 3]) -> bool>,
    ) {
        let base = self.vert_count;
        let cols = nu + 1;
        let count = cols * (nv + 1);
        let mut grid_p = vec![[0.0; 3]; count];
        let mut grid_z = vec![[0.0; 4]; count];
        for j in 0..=nv {
            let v = (j as f64) / (nv as f64);
            for i in 0..=nu {
                let u = if wrap_u && i == nu { 1.0 } else { (i as f64) / (nu as f64) };
                let (p, z) = eval_fn(u, v, j);
                let k = j * cols + i;
                grid_p[k] = p;
                grid_z[k] = z;
            }
        }
        self.verts.reserve(count * 16);
        for j in 0..=nv {
            let v = (j as f64) / (nv as f64);
            for i in 0..=nu {
                let k = j * cols + i;
                let p0 = grid_p[k];
                let il = if i > 0 { i - 1 } else if wrap_u { nu - 1 } else { 0 };
                let ir = if i < nu { i + 1 } else if wrap_u { 1 } else { nu };
                let mut jd = j.saturating_sub(1);
                let mut ju = if j < nv { j + 1 } else { nv };
                if split_row >= 0 {
                    if let Some(mask_fn) = split_mask_fn {
                        if mask_fn(p0) {
                            if j as isize == split_row {
                                ju = j;
                            } else if j as isize == split_row + 1 {
                                jd = j;
                            }
                        }
                    }
                }
                let p_l = grid_p[j * cols + il];
                let p_r = grid_p[j * cols + ir];
                let p_d = grid_p[jd * cols + i];
                let p_u = grid_p[ju * cols + i];
                let mut tx = p_r[0] - p_l[0];
                let mut ty = p_r[1] - p_l[1];
                let mut tz = p_r[2] - p_l[2];
                let mut tl = (tx * tx + ty * ty + tz * tz).sqrt();
                if tl < 1e-6 {
                    tx = 1.0;
                    ty = 0.0;
                    tz = 0.0;
                    tl = 1.0;
                }
                tx /= tl;
                ty /= tl;
                tz /= tl;
                let bx = p_u[0] - p_d[0];
                let by = p_u[1] - p_d[1];
                let bz = p_u[2] - p_d[2];
                let bl = (bx * bx + by * by + bz * bz).sqrt();
                let (mut nx, mut ny, mut nz);
                if bl < 1e-6 {
                    let ny_fb = if j == nv { 1.0 } else { -1.0 };
                    let nl = (p0[0] * p0[0] + ny_fb * ny_fb + p0[2] * p0[2]).sqrt().max(1e-9);
                    nx = p0[0] / nl;
                    ny = ny_fb / nl;
                    nz = p0[2] / nl;
                } else {
                    nx = ty * bz - tz * by;
                    ny = tz * bx - tx * bz;
                    nz = tx * by - ty * bx;
                    let nl = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-9);
                    nx /= nl;
                    ny /= nl;
                    nz /= nl;
                }
                let zz = grid_z[k];
                self.verts.extend_from_slice(&[
                    p0[0] as f32,
                    p0[1] as f32,
                    p0[2] as f32,
                    nx as f32,
                    ny as f32,
                    nz as f32,
                    tx as f32,
                    ty as f32,
                    tz as f32,
                    ((i as f64) / (nu as f64)) as f32,
                    v as f32,
                    part_id,
                    zz[0] as f32,
                    zz[1] as f32,
                    zz[2] as f32,
                    zz[3] as f32,
                ]);
            }
        }
        self.vert_count += count as u32;
        self.idx.reserve(nu * nv * 6);
        for j in 0..nv {
            for i in 0..nu {
                if split_row >= 0 && j as isize == split_row {
                    if let Some(mask_fn) = split_mask_fn {
                        let pa = grid_p[j * cols + i];
                        let pb = grid_p[j * cols + i + 1];
                        if mask_fn([
                            (pa[0] + pb[0]) * 0.5,
                            (pa[1] + pb[1]) * 0.5,
                            (pa[2] + pb[2]) * 0.5,
                        ]) {
                            continue;
                        }
                    }
                }
                let a = base + (j * cols + i) as u32;
                let b = a + 1;
                let c = a + cols as u32;
                let d = c + 1;
                self.idx.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }
    }

    pub fn finalize(self) -> MeshData {
        let tris = self.idx.len() / 3;
        MeshData {
            verts: self.verts,
            idx: self.idx,
            tris,
        }
    }
}

/// Low-discrepancy Halton quasi-random sequence in `(0, 1)`.
#[inline]
pub fn halton(mut idx: usize, base: usize) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let base_u = base.max(2);
    let b = base_u as f64;
    while idx > 0 {
        f /= b;
        r += f * ((idx % base_u) as f64);
        idx /= base_u;
    }
    r
}

/// Crisp 5x7 ASCII bitmap glyphs (packed 5 cols * 7 rows as 7 rows of 5-bit masks).
#[inline]
pub fn glyph_row(ch: u8, row: usize) -> u8 {
    match ch {
        b'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11][row],
        b'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E][row],
        b'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E][row],
        b'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C][row],
        b'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F][row],
        b'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10][row],
        b'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F][row],
        b'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11][row],
        b'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E][row],
        b'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C][row],
        b'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11][row],
        b'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F][row],
        b'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11][row],
        b'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11][row],
        b'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E][row],
        b'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10][row],
        b'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D][row],
        b'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11][row],
        b'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E][row],
        b'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04][row],
        b'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E][row],
        b'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04][row],
        b'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11][row],
        b'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11][row],
        b'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04][row],
        b'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F][row],
        b'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F][row],
        b'b' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E][row],
        b'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E][row],
        b'd' => [0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F][row],
        b'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E][row],
        b'f' => [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08][row],
        b'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E][row],
        b'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11][row],
        b'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E][row],
        b'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C][row],
        b'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12][row],
        b'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E][row],
        b'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11][row],
        b'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11][row],
        b'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E][row],
        b'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10][row],
        b'q' => [0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01][row],
        b'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10][row],
        b's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E][row],
        b't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06][row],
        b'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D][row],
        b'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04][row],
        b'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A][row],
        b'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11][row],
        b'y' => [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E][row],
        b'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F][row],
        b'0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E][row],
        b'1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E][row],
        b'2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F][row],
        b'3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E][row],
        b'4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02][row],
        b'5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E][row],
        b'6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E][row],
        b'7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08][row],
        b'8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E][row],
        b'9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C][row],
        b':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00][row],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C][row],
        b',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08][row],
        b'-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00][row],
        b'+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00][row],
        b'/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10][row],
        b'|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04][row],
        b'[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E][row],
        b']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E][row],
        b'(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02][row],
        b')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08][row],
        b'%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03][row],
        b'!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04][row],
        b'>' => [0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10][row],
        b'<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02][row],
        b'=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00][row],
        b'_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F][row],
        b'*' => [0x00, 0x15, 0x0E, 0x1F, 0x0E, 0x15, 0x00][row],
        b'^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00][row],
        b'?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04][row],
        b'@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E][row],
        b'#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00][row],
        b'$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04][row],
        b'&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D][row],
        b';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08][row],
        b'\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00][row],
        b'"' => [0x0A, 0x0A, 0x14, 0x00, 0x00, 0x00, 0x00][row],
        b'\\' => [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01][row],
        b'~' => [0x00, 0x00, 0x0D, 0x12, 0x00, 0x00, 0x00][row],
        b'{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02][row],
        b'}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08][row],
        b'`' => [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00][row],
        _ => 0,
    }
}

/// Write a bottom-up or top-down RGBA buffer (`top_down=true` means row 0 is top of image) to a 24-bit BMP file.
pub fn write_bmp_rgba(path: &str, w: usize, h: usize, rgba: &[u8], top_down: bool) -> std::io::Result<()> {
    let row_stride = (w * 3 + 3) & !3;
    let img_size = (row_stride * h) as u32;
    let file_size = 54 + img_size;
    let mut out = Vec::with_capacity(file_size as usize);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(h as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&img_size.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let pad = row_stride - w * 3;
    for y_bmp in 0..h {
        let src_y = if top_down { h - 1 - y_bmp } else { y_bmp };
        let row_off = src_y * w * 4;
        for x in 0..w {
            let p = row_off + x * 4;
            out.push(rgba[p + 2]);
            out.push(rgba[p + 1]);
            out.push(rgba[p]);
        }
        for _ in 0..pad {
            out.push(0);
        }
    }
    std::fs::write(path, out)
}

/// Sample returned by 4D Hyper-Focal Glome (`S^3`) lighting evaluation.
#[derive(Clone, Copy, Debug)]
pub struct Hf4DLightingSample {
    pub q_surf: [f32; 4],
    pub geodesic_wrap: f32,
    pub conjugate_caustic: f32,
    pub hopf_tint: [f32; 3],
    pub w4_elevation: f32,
}

/// Exact inverse-stereographic `R^3 -> S^3` conformal lift (0 `sqrt`, 0 `ln`).
#[inline(always)]
pub fn hf_4d_glome_lift_f32(p: [f32; 3], focal_origin: [f32; 3], focus: f32) -> [f32; 4] {
    let dx = p[0] - focal_origin[0];
    let dy = p[1] - focal_origin[1];
    let dz = p[2] - focal_origin[2];
    let f = focus.abs().max(0.25);
    let f2 = f * f;
    let r2 = dx * dx + dy * dy + dz * dz;
    let inv_d = 1.0 / (f2 + r2).max(1e-6);
    let k = 2.0 * f * inv_d;
    [
        dx * k,
        dy * k,
        dz * k,
        (f2 - r2) * inv_d,
    ]
}

/// Evaluates 4D Hyper-Focal Glome (`S^3`) geodesic bounce wrap, conjugate-focus caustic,
/// and optional Hopf-fibration `pi: S^3 -> S^2` quaternion thin-film dispersion.
#[inline(always)]
pub fn eval_hf_4d_glome_lighting_fast_f32(
    p: [f32; 3],
    n: [f32; 3],
    v: [f32; 3],
    l: [f32; 3],
    focal_origin: [f32; 3],
    ecc: f32,
    focus: f32,
    compute_hopf: bool,
) -> Hf4DLightingSample {
    let q_surf = hf_4d_glome_lift_f32(p, focal_origin, focus);
    let w_n = q_surf[3].clamp(-0.92, 0.92);
    let sin_n = (1.0 - w_n * w_n).max(0.0).sqrt();
    let n4 = [n[0] * sin_n, n[1] * sin_n, n[2] * sin_n, w_n];

    let w_l = (0.32 * ecc.clamp(0.5, 2.2) / (1.0 + focus.abs())).clamp(-0.65, 0.65);
    let w_l2 = w_l * w_l;
    let sin_l = 1.0 - w_l2 * (0.5 + 0.125 * w_l2);
    let l4 = [l[0] * sin_l, l[1] * sin_l, l[2] * sin_l, w_l];

    let dot4 = (n4[0] * l4[0] + n4[1] * l4[1] + n4[2] * l4[2] + n4[3] * l4[3]).clamp(-1.0, 1.0);
    let geodesic_wrap = ((dot4 + 0.52) / 1.52).clamp(0.0, 1.0);

    let ndv = (n[0] * v[0] + n[1] * v[1] + n[2] * v[2]).clamp(0.0, 1.0);
    let v_back = (-(v[0] * l[0] + v[1] * l[1] + v[2] * l[2]) + 0.25).clamp(0.0, 1.0);
    let so4_shell = 1.0 / (1.0 + (q_surf[3] + w_l) * (q_surf[3] + w_l) * 3.5);
    let conjugate_caustic = ((1.0 - ndv) * (1.0 - ndv) * (0.35 + 0.65 * v_back) * so4_shell).clamp(0.0, 1.0);

    #[inline(always)]
    fn fast_sin_pi(z: f32) -> f32 {
        const INV_TAU: f32 = 0.15915494;
        const TAU: f32 = 6.2831855;
        let q = z * INV_TAU + 0.5;
        let qi = q as i32;
        let fl = (qi - ((q < (qi as f32)) as i32)) as f32;
        let x = z - fl * TAU;
        let y = 1.2732395_f32 * x - 0.40528473_f32 * x * x.abs();
        0.225_f32 * (y * y.abs() - y) + y
    }

    let hopf_tint = if compute_hopf {
        let hx = 2.0 * (q_surf[0] * q_surf[2] + q_surf[3] * q_surf[1]);
        let hy = 2.0 * (q_surf[1] * q_surf[2] - q_surf[3] * q_surf[0]);
        let phi = (1.0 - ndv) * 4.0 + (hx + hy) * 1.85 + 0.65 * ecc;
        let s_p = fast_sin_pi(phi);
        let c_p = fast_sin_pi(phi + 1.5707964_f32);
        let c0 = c_p;
        let c1 = -0.5_f32 * c_p - 0.8660254_f32 * s_p;
        let c2 = -0.5_f32 * c_p + 0.8660254_f32 * s_p;
        [0.58 + 0.42 * c0, 0.58 + 0.42 * c1, 0.58 + 0.42 * c2]
    } else {
        [0.58; 3]
    };

    Hf4DLightingSample {
        q_surf,
        geodesic_wrap,
        conjugate_caustic,
        hopf_tint,
        w4_elevation: q_surf[3],
    }
}

/// Evaluates full 4D Hyper-Focal Glome (`S^3`) lighting including Hopf-fibration dispersion.
#[inline(always)]
pub fn eval_hf_4d_glome_lighting_f32(
    p: [f32; 3],
    n: [f32; 3],
    v: [f32; 3],
    l: [f32; 3],
    focal_origin: [f32; 3],
    ecc: f32,
    focus: f32,
) -> Hf4DLightingSample {
    eval_hf_4d_glome_lighting_fast_f32(p, n, v, l, focal_origin, ecc, focus, true)
}
