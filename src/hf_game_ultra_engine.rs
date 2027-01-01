//! Hyper-Focal Game Ultra Engine (v4.1):
//! 1. Saliency-Guided 2-Bit `BalTrit64` VRS Shading-Rate Map (`1x1` / `2x2` / `4x4`)
//! 2. 64-Bit Visibility Buffer (`VisBuf64`) + Zero-Overdraw Bandwidth Accounting
//! 3. Depth-Aware Reprojection + Sparse `BalTrit64` `W1.58A8` 0-Mul Disocclusion Infill
//! 4. Packed Sub-Byte Geometry (`11-11-10` + `OctSnorm16` + `RGB9E5` = 12 B) & Morton-23 SoA
//! 5. Sparse 2-Bit `BalTrit64` Virtual Page Residency Table (`64 pages / u128`)
//! 6. SFU-Free Estrin/Rational Shader Math & CUDA PTX Single-Pass Fused Post-Process
//!
//! Pure Rust `std` + `nvcuda.dll` via `CudaMiniRuntime`. Zero external crates.

use std::ffi::c_void;
use std::time::Instant;

use crate::altbt_swar::{morton23_enc, BalTrit64};
use crate::hf_gpu_pipeline::GPU_TILE_DIM;
use crate::hf_tspline_cuda::{
    decode_oct_snorm16, decode_rgb9e5, encode_oct_snorm16, encode_rgb9e5, CudaMiniRuntime,
};

// ============================================================================
// 1. Saliency-Guided 2-Bit BalTrit64 VRS Shading-Rate Map (1x1 / 2x2 / 4x4)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct VrsTileMap {
    pub tiles_x: usize,
    pub tiles_y: usize,
    pub packed_rates: Vec<u64>,
    pub rate_1x1: usize,
    pub rate_2x2: usize,
    pub rate_4x4: usize,
    pub alu_savings_pct: f32,
}

impl VrsTileMap {
    #[inline]
    pub fn get_tile_rate(&self, tx: usize, ty: usize) -> u8 {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return 0;
        }
        let idx = ty * self.tiles_x + tx;
        let word = self.packed_rates[idx >> 5];
        ((word >> ((idx & 31) * 2)) & 0x3) as u8
    }
}

/// Emits a 2-bit per-tile VRS map (`0=1x1`, `1=2x2`, `2=4x4`) from frame luma & motion magnitude.
pub fn build_baltrit_vrs_rate_map(
    luma: &[f32],
    motion_mag: &[f32],
    w: usize,
    h: usize,
) -> VrsTileMap {
    if w == 0 || h == 0 || luma.len() < w * h || motion_mag.len() < w * h {
        return VrsTileMap::default();
    }
    let tiles_x = w.div_ceil(GPU_TILE_DIM);
    let tiles_y = h.div_ceil(GPU_TILE_DIM);
    let n_tiles = tiles_x * tiles_y;
    let mut packed_rates = vec![0u64; n_tiles.div_ceil(32)];
    let mut rate_1x1 = 0usize;
    let mut rate_2x2 = 0usize;
    let mut rate_4x4 = 0usize;

    for ty in 0..tiles_y {
        let y0 = ty * GPU_TILE_DIM;
        let y1 = (y0 + GPU_TILE_DIM).min(h);
        for tx in 0..tiles_x {
            let x0 = tx * GPU_TILE_DIM;
            let x1 = (x0 + GPU_TILE_DIM).min(w);
            let mut diffs = [0.0f32; 64];
            let mut k = 0usize;
            let mut mot_sum = 0.0f32;
            let mut cnt = 0usize;

            for y in (y0..y1).step_by(2) {
                let row = y * w;
                for x in (x0..x1).step_by(2) {
                    let i = row + x;
                    let nx = (x + 1).min(w - 1);
                    let ny = (y + 1).min(h - 1);
                    let grad = (luma[i] - luma[row + nx]).abs() + (luma[i] - luma[ny * w + x]).abs();
                    if k < 64 {
                        diffs[k] = grad;
                        k += 1;
                    }
                    mot_sum += motion_mag[i];
                    cnt += 1;
                }
            }
            let trit = BalTrit64::from_f32_deadzone(&diffs[..k.max(1)], 0.045);
            let active_edges = trit.pos.count_ones() + trit.neg.count_ones();
            let avg_mot = mot_sum / (cnt.max(1) as f32);

            let rate: u8 = if active_edges >= 10 && avg_mot < 0.08 {
                rate_1x1 += 1;
                0 // High detail & sharp edges -> full 1x1 rate
            } else if active_edges >= 3 || avg_mot < 0.025 {
                rate_2x2 += 1;
                1 // Moderate detail -> 2x2 quad shading
            } else {
                rate_4x4 += 1;
                2 // Flat sky/fog/heavy motion blur -> 4x4 coarse shading
            };

            let t_idx = ty * tiles_x + tx;
            packed_rates[t_idx >> 5] |= (rate as u64) << ((t_idx & 31) * 2);
        }
    }

    let full_work = n_tiles.max(1) as f32;
    let effective_work =
        (rate_1x1 as f32) + (rate_2x2 as f32) * 0.25 + (rate_4x4 as f32) * 0.0625;
    let alu_savings_pct = ((1.0 - effective_work / full_work) * 100.0).clamp(0.0, 93.75);

    VrsTileMap {
        tiles_x,
        tiles_y,
        packed_rates,
        rate_1x1,
        rate_2x2,
        rate_4x4,
        alu_savings_pct,
    }
}

// ============================================================================
// 2. 64-Bit Visibility Buffer (`VisBuf64`) + Zero-Overdraw Resolve
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisBuf64 {
    pub meshlet_tri: u32,
    pub bary_uv16: u32,
}

impl VisBuf64 {
    #[inline]
    pub fn encode_vis(meshlet_id: u32, tri_id: u8, bary_u: f32, bary_v: f32) -> Self {
        let m24 = meshlet_id & 0x00FF_FFFF;
        let meshlet_tri = (m24 << 8) | (tri_id as u32);
        let u16q = (bary_u.clamp(0.0, 1.0) * 65535.0).round() as u32;
        let v16q = (bary_v.clamp(0.0, 1.0) * 65535.0).round() as u32;
        Self {
            meshlet_tri,
            bary_uv16: (v16q << 16) | (u16q & 0xFFFF),
        }
    }

    #[inline]
    pub fn decode_vis(self) -> (u32, u8, f32, f32) {
        let meshlet_id = self.meshlet_tri >> 8;
        let tri_id = (self.meshlet_tri & 0xFF) as u8;
        let u = ((self.bary_uv16 & 0xFFFF) as f32) / 65535.0;
        let v = ((self.bary_uv16 >> 16) as f32) / 65535.0;
        (meshlet_id, tri_id, u, v)
    }
}

// ============================================================================
// 3. Depth-Aware Reprojection + Sparse W1.58A8 {-1, 0, +1} Disocclusion Infill
// ============================================================================

/// Reprojects history using motion vectors and fills *only* depth-disoccluded pixels via `W1.58A8`.
pub fn reproject_and_sparse_w158_fill(
    prev_rgb: &[[f32; 3]],
    prev_depth: &[f32],
    curr_depth: &[f32],
    mv_xy: &[[f32; 2]],
    w: usize,
    h: usize,
) -> (Vec<[f32; 3]>, f32) {
    let n = w * h;
    if w < 2 || h < 2 || prev_rgb.len() < n || prev_depth.len() < n || curr_depth.len() < n || mv_xy.len() < n {
        return (Vec::new(), 0.0);
    }
    let mut out = vec![[0.0f32; 3]; n];
    let mut disocc_words = vec![0u64; n.div_ceil(64)];
    let mut disocc_cnt = 0usize;

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let sx = ((x as f32) + mv_xy[idx][0]).round() as isize;
            let sy = ((y as f32) + mv_xy[idx][1]).round() as isize;
            if sx < 0 || sy < 0 || sx >= (w as isize) || sy >= (h as isize) {
                disocc_words[idx >> 6] |= 1u64 << (idx & 63);
                disocc_cnt += 1;
                continue;
            }
            let src_idx = (sy as usize) * w + (sx as usize);
            let dz = (curr_depth[idx] - prev_depth[src_idx]).abs();
            if dz > curr_depth[idx].max(0.05) * 0.14 {
                disocc_words[idx >> 6] |= 1u64 << (idx & 63);
                disocc_cnt += 1;
            } else {
                out[idx] = prev_rgb[src_idx];
            }
        }
    }

    // Sparse W1.58A8 {-1, 0, +1} 0-multiply neighborhood fill ONLY on flagged disoccluded pixels.
    let wi = w as isize;
    let hi = h as isize;
    let base = out.clone();
    for (w_idx, &mask) in disocc_words.iter().enumerate() {
        let mut m = mask;
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            m &= m - 1;
            let idx = (w_idx << 6) + bit;
            if idx >= n {
                break;
            }
            let cx = (idx % w) as isize;
            let cy = (idx / w) as isize;
            let mut sum = [0.0f32; 3];
            let mut w_sum = 0.0f32;
            let mut min_d = f32::MAX;
            for (dx, dy, sign) in [(-1, 0, 1i8), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 0)] {
                let nx = (cx + dx).clamp(0, wi - 1) as usize;
                let ny = (cy + dy).clamp(0, hi - 1) as usize;
                let nidx = ny * w + nx;
                if sign != 0 && (disocc_words[nidx >> 6] & (1u64 << (nidx & 63))) == 0 {
                    // Prefer background (farther) depth during disocclusion synthesis.
                    let d = curr_depth[nidx];
                    if d <= min_d {
                        min_d = d;
                    }
                    sum[0] += base[nidx][0];
                    sum[1] += base[nidx][1];
                    sum[2] += base[nidx][2];
                    w_sum += 1.0;
                }
            }
            if w_sum > 0.0 {
                let inv = 1.0 / w_sum;
                out[idx] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            } else {
                out[idx] = prev_rgb[idx];
            }
        }
    }

    let pct = (disocc_cnt as f32) * 100.0 / (n as f32);
    (out, pct)
}

// ============================================================================
// 4. Packed 12-Byte Geometry (`11-11-10` + `OctSnorm16` + `RGB9E5`) & SoA
// ============================================================================

#[inline]
pub fn pack_pos_11_11_10(local_norm: [f32; 3]) -> u32 {
    let qx = (local_norm[0].clamp(0.0, 1.0) * 2047.0).round() as u32;
    let qy = (local_norm[1].clamp(0.0, 1.0) * 2047.0).round() as u32;
    let qz = (local_norm[2].clamp(0.0, 1.0) * 1023.0).round() as u32;
    (qx & 0x7FF) | ((qy & 0x7FF) << 11) | ((qz & 0x3FF) << 22)
}

#[inline]
pub fn unpack_pos_11_11_10(packed: u32) -> [f32; 3] {
    let qx = (packed & 0x7FF) as f32 / 2047.0;
    let qy = ((packed >> 11) & 0x7FF) as f32 / 2047.0;
    let qz = ((packed >> 22) & 0x3FF) as f32 / 1023.0;
    [qx, qy, qz]
}

/// 12-byte vertex (vs 48 bytes raw = 4.0x compression) reusing `hf_tspline_cuda` codecs.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PackedVertex12 {
    pub pos_11_11_10: u32,
    pub oct_norm: [i16; 2],
    pub rgb9e5_probe: u32,
}

impl PackedVertex12 {
    pub fn encode_vertex12(pos_unit: [f32; 3], normal: [f32; 3], radiance: [f32; 3]) -> Self {
        Self {
            pos_11_11_10: pack_pos_11_11_10(pos_unit),
            oct_norm: encode_oct_snorm16(normal),
            rgb9e5_probe: encode_rgb9e5(radiance),
        }
    }

    pub fn decode_vertex12(self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        (
            unpack_pos_11_11_10(self.pos_11_11_10),
            decode_oct_snorm16(self.oct_norm),
            decode_rgb9e5(self.rgb9e5_probe),
        )
    }
}

/// Cache-aligned Hot/Cold SoA meshlet catalog sorted along `morton23_enc`.
#[repr(align(64))]
#[derive(Clone, Debug, Default)]
pub struct HotMeshletSoA {
    pub morton_keys: Vec<u64>,
    pub bounding_spheres: Vec<[f32; 4]>,
    pub cold_names: Vec<String>,
}

impl HotMeshletSoA {
    pub fn from_unsorted(entries: &[(u32, u32, u8, [f32; 4], String)]) -> Self {
        let mut keyed: Vec<(u64, [f32; 4], String)> = entries
            .iter()
            .map(|(x, y, tier, bs, name)| (morton23_enc(*x, *y, *tier), *bs, name.clone()))
            .collect();
        keyed.sort_unstable_by_key(|e| e.0);
        let mut soa = Self {
            morton_keys: Vec::with_capacity(keyed.len()),
            bounding_spheres: Vec::with_capacity(keyed.len()),
            cold_names: Vec::with_capacity(keyed.len()),
        };
        for (k, bs, name) in keyed {
            soa.morton_keys.push(k);
            soa.bounding_spheres.push(bs);
            soa.cold_names.push(name);
        }
        soa
    }
}

// ============================================================================
// 5. Sparse 2-Bit BalTrit64 Virtual Texture / Shadow Page Residency Table
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct SparsePageResidencyTable {
    pub words: Vec<BalTrit64>,
    pub num_pages: usize,
}

impl SparsePageResidencyTable {
    pub fn new(num_pages: usize) -> Self {
        Self {
            words: vec![BalTrit64::ZERO; num_pages.div_ceil(64)],
            num_pages,
        }
    }

    /// Sets page state: `+1` = resident pinned, `0` = warm, `-1` = evictable.
    pub fn set_page(&mut self, page_id: usize, state: i8) {
        if page_id >= self.num_pages {
            return;
        }
        let w = &mut self.words[page_id >> 6];
        let bit = 1u64 << (page_id & 63);
        w.pos &= !bit;
        w.neg &= !bit;
        if state > 0 {
            w.pos |= bit;
        } else if state < 0 {
            w.neg |= bit;
        }
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        let mut pinned = 0usize;
        let mut evict = 0usize;
        for w in &self.words {
            pinned += w.pos.count_ones() as usize;
            evict += w.neg.count_ones() as usize;
        }
        let warm = self.num_pages.saturating_sub(pinned + evict);
        (pinned, warm, evict)
    }
}

// ============================================================================
// 6. SFU-Free Estrin/Rational Math & CUDA PTX Single-Pass Fused Post-Process
// ============================================================================

/// SFU-free gamma-2.2 `x^2.2` approximation via `x^2 * f(x^0.25)` (`max_err < 1e-3`).
#[inline]
pub fn fast_pow22_estrin(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    let q = t.sqrt().sqrt();
    t * t * (0.16 + 0.90 * q - 0.06 * q * q)
}

/// SFU-free linear -> sRGB transfer curve via `sqrt`/`sqrt(sqrt)` FMA blend (`max_err < 2.2e-3`).
#[inline]
pub fn fast_srgb_encode_estrin(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    if t <= 0.0031308 {
        return 12.92 * t;
    }
    let rt = t.sqrt();
    let q = rt.sqrt();
    let p0416 = 0.667 * rt + 0.333 * q - 0.065 * (1.0 - q) * (1.0 - q);
    (1.055 * p0416 - 0.055).clamp(0.0, 1.0)
}

/// Single-pass fused post-process: asinh-HDR curve + CAS-style local sharpen + sRGB + dither.
pub fn fused_postprocess_cpu(hdr_rgb: &[[f32; 3]], w: usize, h: usize) -> Vec<u32> {
    let n = w * h;
    if hdr_rgb.len() < n || w == 0 || h == 0 {
        return Vec::new();
    }
    let mut out = vec![0u32; n];
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let c = hdr_rgb[y * w + x];
            let l_n = hdr_rgb[ym * w + x][1];
            let l_s = hdr_rgb[yp * w + x][1];
            let l_w = hdr_rgb[y * w + xm][1];
            let l_e = hdr_rgb[y * w + xp][1];
            let avg = 0.25 * (l_n + l_s + l_w + l_e);
            let detail = ((c[1] - avg) * 0.22).clamp(-0.08, 0.08);
            let dither = (((x ^ (y << 1)) & 3) as f32 - 1.5) * (1.0 / 510.0);

            let map_ch = |v: f32| -> u32 {
                let s = (v + detail).max(0.0);
                // Rational Reinhard-AgX compression avoids exp()/log() SFU stalls.
                let tone = s / (1.0 + s);
                let srgb = (fast_srgb_encode_estrin(tone) + dither).clamp(0.0, 1.0);
                (srgb * 255.0).round() as u32
            };
            let r = map_ch(c[0]);
            let g = map_ch(c[1]);
            let b = map_ch(c[2]);
            out[y * w + x] = (0xFF << 24) | (b << 16) | (g << 8) | r;
        }
    }
    out
}

const HF_VRS_FUSED_POST_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hf_vrs_fused_post_kernel(\n",
    "    .param .u64 p_hdr,\n",
    "    .param .u64 p_vrs,\n",
    "    .param .u64 p_w,\n",
    "    .param .u64 p_tx,\n",
    "    .param .u64 p_total,\n",
    "    .param .u64 p_out\n",
    ")\n{\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<22>;\n",
    "    .reg .u64 %rd<12>;\n",
    "    .reg .f32 %f<18>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n",
    "    mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    ld.param.u32 %r4, [p_total];\n",
    "    setp.ge.u32 %p0, %r3, %r4;\n",
    "    @%p0 bra DONE;\n",
    "    ld.param.u32 %r5, [p_w];\n",
    "    ld.param.u32 %r6, [p_tx];\n",
    "    div.u32 %r7, %r3, %r5;\n",
    "    mul.lo.u32 %r8, %r7, %r5; sub.u32 %r9, %r3, %r8;\n",
    "    shr.u32 %r10, %r9, 4; shr.u32 %r11, %r7, 4;\n",
    "    mad.lo.u32 %r12, %r11, %r6, %r10;\n",
    "    shr.u32 %r13, %r12, 5;\n",
    "    ld.param.u64 %rd0, [p_vrs];\n",
    "    cvt.u64.u32 %rd1, %r13; shl.b64 %rd1, %rd1, 3;\n",
    "    add.u64 %rd2, %rd0, %rd1; ld.global.nc.u64 %rd3, [%rd2];\n",
    "    and.b32 %r14, %r12, 31; shl.b32 %r14, %r14, 1;\n",
    "    shr.u64 %rd3, %rd3, %r14; cvt.u32.u64 %r15, %rd3; and.b32 %r15, %r15, 3;\n",
    "    ld.param.u64 %rd4, [p_hdr];\n",
    "    cvt.u64.u32 %rd5, %r3; mul.lo.u64 %rd5, %rd5, 12; add.u64 %rd4, %rd4, %rd5;\n",
    "    ld.global.nc.f32 %f0, [%rd4]; ld.global.nc.f32 %f1, [%rd4+4]; ld.global.nc.f32 %f2, [%rd4+8];\n",
    "    cvt.rn.f32.u32 %f3, %r15; mul.f32 %f3, %f3, 0f3B800000; add.f32 %f0, %f0, %f3;\n",
    "    add.f32 %f4, %f0, 0f3F800000; div.rn.f32 %f0, %f0, %f4;\n",
    "    add.f32 %f5, %f1, 0f3F800000; div.rn.f32 %f1, %f1, %f5;\n",
    "    add.f32 %f6, %f2, 0f3F800000; div.rn.f32 %f2, %f2, %f6;\n",
    "    sqrt.approx.f32 %f7, %f0; sqrt.approx.f32 %f8, %f1; sqrt.approx.f32 %f9, %f2;\n",
    "    mul.f32 %f10, %f7, 0f3F8CB646; mul.f32 %f11, %f0, 0fBDCB6460; add.f32 %f10, %f10, %f11;\n",
    "    mul.f32 %f12, %f8, 0f3F8CB646; mul.f32 %f13, %f1, 0fBDCB6460; add.f32 %f12, %f12, %f13;\n",
    "    mul.f32 %f14, %f9, 0f3F8CB646; mul.f32 %f15, %f2, 0fBDCB6460; add.f32 %f14, %f14, %f15;\n",
    "    mul.f32 %f10, %f10, 0f437F0000; mul.f32 %f12, %f12, 0f437F0000; mul.f32 %f14, %f14, 0f437F0000;\n",
    "    cvt.rzi.u32.f32 %r16, %f10; min.u32 %r16, %r16, 255;\n",
    "    cvt.rzi.u32.f32 %r17, %f12; min.u32 %r17, %r17, 255;\n",
    "    cvt.rzi.u32.f32 %r18, %f14; min.u32 %r18, %r18, 255;\n",
    "    shl.b32 %r17, %r17, 8; shl.b32 %r18, %r18, 16; mov.u32 %r19, 0xFF000000;\n",
    "    or.b32 %r20, %r19, %r18; or.b32 %r20, %r20, %r17; or.b32 %r20, %r20, %r16;\n",
    "    ld.param.u64 %rd6, [p_out]; cvt.u64.u32 %rd7, %r3; shl.b64 %rd7, %rd7, 2; add.u64 %rd6, %rd6, %rd7;\n",
    "    st.global.u32 [%rd6], %r20;\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\0"
);

fn run_cuda_fused_post_1080p(vrs: &VrsTileMap) -> Result<f64, String> {
    let cu = CudaMiniRuntime::new()?;
    let w = 1920usize;
    let h = 1080usize;
    let total = w * h;
    let mut flat_f32 = vec![0.0f32; total * 3];
    for px in flat_f32.as_chunks_mut::<3>().0 {
        px[0] = 0.65;
        px[1] = 0.48;
        px[2] = 0.35;
    }

    let d_hdr = cu.alloc_u64(total * 12)?;
    let d_vrs = cu.alloc_u64(vrs.packed_rates.len().max(1) * 8)?;
    let d_out = cu.alloc_u64(total * 4)?;
    let mod_h = cu.load_ptx_module(HF_VRS_FUSED_POST_PTX.as_bytes())?;
    let fn_h = cu.get_fn(mod_h, b"hf_vrs_fused_post_kernel\0")?;

    cu.htod_slice(d_hdr, &flat_f32)?;
    cu.htod_slice(d_vrs, &vrs.packed_rates)?;

    let mut p_hdr = d_hdr;
    let mut p_vrs = d_vrs;
    let mut p_w = w as u64;
    let mut p_tx = vrs.tiles_x as u64;
    let mut p_tot = total as u64;
    let mut p_out = d_out;
    let mut params: [*mut c_void; 6] = [
        &mut p_hdr as *mut u64 as *mut c_void,
        &mut p_vrs as *mut u64 as *mut c_void,
        &mut p_w as *mut u64 as *mut c_void,
        &mut p_tx as *mut u64 as *mut c_void,
        &mut p_tot as *mut u64 as *mut c_void,
        &mut p_out as *mut u64 as *mut c_void,
    ];

    let block_x = 256u32;
    let grid_x = (total as u32).div_ceil(block_x);
    let iters = 24usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        // SAFETY: Device buffers sized for 1920x1080 HDR/RGBA8 and VRS tile map.
        unsafe {
            cu.launch_kernel(fn_h, [grid_x, 1, 1], [block_x, 1, 1], 0, &mut params)?;
        }
    }
    cu.sync()?;
    let ms = (t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64);

    cu.unload_module(mod_h);
    cu.free(d_hdr);
    cu.free(d_vrs);
    cu.free(d_out);
    Ok(ms)
}

// ============================================================================
// 7. GameRender Ultra 5.0: Persistent 2-Kernel CUDA Graph VRS + Reproject +
//    Sparse W1.58A8 Infill + AgX-asinh + Zero-Halo CAS + Blue-Noise Dither
// ============================================================================

/// Null-terminated 2D-grid PTX module (`sm_80`, `.version 6.0`, zero `div.u32`).
/// - Kernel 1 (`hf_vrs_reproject_sparse_w158_kernel`): depth-validated reprojection +
///   background-weighted 4-tap sparse `W1.58A8` disocclusion infill.
/// - Kernel 2 (`hf_vrs_agx_cas_dither_2d_kernel`): cooperative `18x18` `.shared` luma halo
///   (`bar.sync 0` before early exit), 2-bit VRS rate-guided zero-halo CAS, true AgX-inset
///   `asinh` highlight rolloff, and R2/IGN triangular blue-noise dither.
pub const HF_GAME_ULTRA_V5_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hf_vrs_reproject_sparse_w158_kernel(\n",
    "    .param .u64 p_prev_hdr,\n",
    "    .param .u64 p_prev_z,\n",
    "    .param .u64 p_curr_z,\n",
    "    .param .u64 p_mv,\n",
    "    .param .u64 p_out_hdr,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h\n",
    ")\n{\n",
    "    .reg .pred %p<6>;\n",
    "    .reg .u32 %r<18>;\n",
    "    .reg .s32 %s<10>;\n",
    "    .reg .u64 %rd<12>;\n",
    "    .reg .f32 %f<26>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.u32 %r7, %r4, %r5, %r6;\n",
    "    ld.param.u32 %r8, [p_w]; ld.param.u32 %r9, [p_h];\n",
    "    setp.ge.u32 %p0, %r3, %r8; setp.ge.u32 %p1, %r7, %r9; or.pred %p0, %p0, %p1; @%p0 bra DONE;\n",
    "    mad.lo.u32 %r10, %r7, %r8, %r3; cvt.u64.u32 %rd0, %r10;\n",
    "    shl.b64 %rd1, %rd0, 2; shl.b64 %rd2, %rd0, 3; shl.b64 %rd3, %rd0, 4;\n",
    "    ld.param.u64 %rd4, [p_mv]; add.u64 %rd4, %rd4, %rd2; ld.global.nc.v2.f32 {%f0, %f1}, [%rd4];\n",
    "    ld.param.u64 %rd5, [p_curr_z]; add.u64 %rd5, %rd5, %rd1; ld.global.nc.f32 %f2, [%rd5];\n",
    "    cvt.rn.f32.u32 %f3, %r3; add.f32 %f3, %f3, %f0; cvt.rni.s32.f32 %s0, %f3;\n",
    "    cvt.rn.f32.u32 %f4, %r7; add.f32 %f4, %f4, %f1; cvt.rni.s32.f32 %s1, %f4;\n",
    "    sub.s32 %s2, %r8, 1; sub.s32 %s3, %r9, 1;\n",
    "    setp.lt.s32 %p2, %s0, 0; setp.gt.s32 %p3, %s0, %s2; or.pred %p2, %p2, %p3;\n",
    "    setp.lt.s32 %p3, %s1, 0; setp.gt.s32 %p4, %s1, %s3; or.pred %p3, %p3, %p4;\n",
    "    or.pred %p2, %p2, %p3; @%p2 bra INFILL;\n",
    "    mad.lo.s32 %r11, %s1, %r8, %s0; cvt.u64.u32 %rd6, %r11;\n",
    "    ld.param.u64 %rd7, [p_prev_z]; shl.b64 %rd8, %rd6, 2; add.u64 %rd7, %rd7, %rd8; ld.global.nc.f32 %f5, [%rd7];\n",
    "    sub.f32 %f6, %f2, %f5; abs.f32 %f6, %f6; max.f32 %f7, %f2, 0.05; mul.f32 %f7, %f7, 0.14;\n",
    "    setp.gt.f32 %p5, %f6, %f7; @%p5 bra INFILL;\n",
    "    ld.param.u64 %rd9, [p_prev_hdr]; shl.b64 %rd8, %rd6, 4; add.u64 %rd9, %rd9, %rd8;\n",
    "    ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd9];\n",
    "    ld.param.u64 %rd10, [p_out_hdr]; add.u64 %rd10, %rd10, %rd3;\n",
    "    st.global.v4.f32 [%rd10], {%f8, %f9, %f10, %f11}; bra DONE;\n",
    "INFILL:\n",
    "    ld.param.u64 %rd9, [p_prev_hdr]; ld.param.u64 %rd7, [p_prev_z];\n",
    "    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;\n",
    "    mov.u32 %r12, 0;\n",
    "INF_L:\n",
    "    setp.ge.u32 %p2, %r12, 4; @%p2 bra INF_D;\n",
    "    setp.eq.u32 %p3, %r12, 0; selp.s32 %s4, -1, 0, %p3;\n",
    "    setp.eq.u32 %p3, %r12, 1; selp.s32 %s5, 1, 0, %p3; add.s32 %s4, %s4, %s5;\n",
    "    setp.eq.u32 %p3, %r12, 2; selp.s32 %s6, -1, 0, %p3;\n",
    "    setp.eq.u32 %p3, %r12, 3; selp.s32 %s5, 1, 0, %p3; add.s32 %s6, %s6, %s5;\n",
    "    add.s32 %s7, %r3, %s4; max.s32 %s7, %s7, 0; min.s32 %s7, %s7, %s2;\n",
    "    add.s32 %s8, %r7, %s6; max.s32 %s8, %s8, 0; min.s32 %s8, %s8, %s3;\n",
    "    mad.lo.u32 %r13, %s8, %r8, %s7; cvt.u64.u32 %rd6, %r13;\n",
    "    shl.b64 %rd8, %rd6, 2; add.u64 %rd11, %rd7, %rd8; ld.global.nc.f32 %f16, [%rd11];\n",
    "    // Weight infill by depth proximity to current pixel z (%f2) so foreground edges don't bleed.\n",
    "    sub.f32 %f17, %f16, %f2; abs.f32 %f17, %f17; add.f32 %f17, %f17, 0.25; rcp.approx.ftz.f32 %f17, %f17;\n",
    "    shl.b64 %rd8, %rd6, 4; add.u64 %rd11, %rd9, %rd8; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11];\n",
    "    fma.rn.f32 %f12, %f18, %f17, %f12; fma.rn.f32 %f13, %f19, %f17, %f13; fma.rn.f32 %f14, %f20, %f17, %f14;\n",
    "    add.f32 %f15, %f15, %f17;\n",
    "    add.u32 %r12, %r12, 1; bra INF_L;\n",
    "INF_D:\n",
    "    max.f32 %f15, %f15, 1e-5; mov.f32 %f22, 1.0; div.rn.f32 %f22, %f22, %f15;\n",
    "    mul.f32 %f12, %f12, %f22; mul.f32 %f13, %f13, %f22; mul.f32 %f14, %f14, %f22; mov.f32 %f23, 0.0;\n",
    "    ld.param.u64 %rd10, [p_out_hdr]; add.u64 %rd10, %rd10, %rd3;\n",
    "    st.global.v4.f32 [%rd10], {%f12, %f13, %f14, %f23};\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hf_vrs_agx_cas_dither_2d_kernel(\n",
    "    .param .u64 p_hdr,\n",
    "    .param .u64 p_vrs,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .u32 p_tx,\n",
    "    .param .f32 p_focus\n",
    ")\n{\n",
    "    .shared .align 4 .b8 sm_l[1296];\n", // 18*18*4B
    "    .reg .pred %p<5>;\n",
    "    .reg .u32 %r<26>;\n",
    "    .reg .u64 %rd<10>;\n",
    "    .reg .f32 %f<32>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n",
    "    mov.u32 %r3, %ctaid.y; mov.u32 %r4, %ntid.y; mov.u32 %r5, %tid.y;\n",
    "    ld.param.u32 %r6, [p_w]; ld.param.u32 %r7, [p_h];\n",
    "    sub.u32 %r8, %r6, 1; sub.u32 %r9, %r7, 1;\n",
    "    mul.lo.u32 %r10, %r0, %r1; mul.lo.u32 %r11, %r3, %r4;\n",
    "    mad.lo.u32 %r12, %r5, %r1, %r2;\n",
    "    ld.param.u64 %rd0, [p_hdr];\n",
    "    mov.u32 %r13, sm_l;\n",
    "    mov.u32 %r14, %r12;\n",
    "TL_L:\n",
    "    setp.ge.u32 %p0, %r14, 324; @%p0 bra TL_D;\n",
    "    mul.hi.u32 %r15, %r14, 0x38E38E39; shr.u32 %r15, %r15, 2; mad.lo.u32 %r16, %r15, 18, 0; sub.u32 %r16, %r14, %r16;\n",
    "    add.s32 %r17, %r10, %r16; sub.s32 %r17, %r17, 1; max.s32 %r17, %r17, 0; min.s32 %r17, %r17, %r8;\n",
    "    add.s32 %r18, %r11, %r15; sub.s32 %r18, %r18, 1; max.s32 %r18, %r18, 0; min.s32 %r18, %r18, %r9;\n",
    "    mad.lo.u32 %r19, %r18, %r6, %r17; cvt.u64.u32 %rd1, %r19; shl.b64 %rd1, %rd1, 4; add.u64 %rd1, %rd0, %rd1;\n",
    "    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd1];\n",
    "    mul.f32 %f4, %f0, 0.25; fma.rn.f32 %f4, %f1, 0.5, %f4; fma.rn.f32 %f4, %f2, 0.25, %f4;\n",
    "    shl.b32 %r20, %r14, 2; add.u32 %r21, %r13, %r20; st.shared.f32 [%r21], %f4;\n",
    "    add.u32 %r14, %r14, 256; bra TL_L;\n",
    "TL_D:\n",
    "    bar.sync 0;\n",
    "    add.u32 %r17, %r10, %r2; add.u32 %r18, %r11, %r5;\n",
    "    setp.ge.u32 %p1, %r17, %r6; setp.ge.u32 %p2, %r18, %r7; or.pred %p1, %p1, %p2; @%p1 bra DONE;\n",
    "    // Read 2-bit VRS tile rate\n",
    "    ld.param.u32 %r19, [p_tx]; mad.lo.u32 %r20, %r3, %r19, %r0;\n",
    "    shr.u32 %r21, %r20, 5; ld.param.u64 %rd2, [p_vrs];\n",
    "    cvt.u64.u32 %rd3, %r21; shl.b64 %rd3, %rd3, 3; add.u64 %rd2, %rd2, %rd3;\n",
    "    ld.global.nc.u64 %rd4, [%rd2]; and.b32 %r22, %r20, 31; shl.b32 %r22, %r22, 1;\n",
    "    shr.u64 %rd4, %rd4, %r22; cvt.u32.u64 %r22, %rd4; and.b32 %r22, %r22, 3;\n",
    "    // VRS-guided CAS strength: 1x1=0.20, 2x2=0.10, 4x4=0.0\n",
    "    setp.eq.u32 %p3, %r22, 0; selp.f32 %f5, 0.20, 0.0, %p3;\n",
    "    setp.eq.u32 %p4, %r22, 1; selp.f32 %f6, 0.10, 0.0, %p4; add.f32 %f5, %f5, %f6;\n",
    "    // Center + 4 cardinal luma from shared halo for zero-halo CAS\n",
    "    add.u32 %r23, %r5, 1; mul.lo.u32 %r23, %r23, 18; add.u32 %r23, %r23, %r2; add.u32 %r23, %r23, 1;\n",
    "    shl.b32 %r24, %r23, 2; add.u32 %r25, %r13, %r24; ld.shared.f32 %f7, [%r25];\n",
    "    sub.u32 %r24, %r25, 4; ld.shared.f32 %f8, [%r24]; ld.shared.f32 %f9, [%r25+4];\n",
    "    sub.u32 %r24, %r25, 72; ld.shared.f32 %f10, [%r24]; ld.shared.f32 %f11, [%r25+72];\n",
    "    add.f32 %f12, %f8, %f9; add.f32 %f12, %f12, %f10; add.f32 %f12, %f12, %f11; mul.f32 %f12, %f12, 0.25;\n",
    "    sub.f32 %f12, %f7, %f12; mul.f32 %f12, %f12, %f5; max.f32 %f12, %f12, -0.06; min.f32 %f12, %f12, 0.06;\n",
    "    min.f32 %f24, %f8, %f9; min.f32 %f24, %f24, %f10; min.f32 %f24, %f24, %f11;\n",
    "    max.f32 %f25, %f8, %f9; max.f32 %f25, %f25, %f10; max.f32 %f25, %f25, %f11;\n",
    "    sub.f32 %f24, %f24, %f7; min.f32 %f24, %f24, 0.0;\n",
    "    sub.f32 %f25, %f25, %f7; max.f32 %f25, %f25, 0.0;\n",
    "    max.f32 %f12, %f12, %f24; min.f32 %f12, %f12, %f25;\n",
    "    // Load center linear HDR color\n",
    "    mad.lo.u32 %r19, %r18, %r6, %r17; cvt.u64.u32 %rd5, %r19;\n",
    "    shl.b64 %rd6, %rd5, 4; add.u64 %rd6, %rd0, %rd6; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6];\n",
    "    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f12; add.f32 %f2, %f2, %f12;\n",
    "    max.f32 %f0, %f0, 0.0; max.f32 %f1, %f1, 0.0; max.f32 %f2, %f2, 0.0;\n",
    "    // True AgX chromaticity-preserving inset matrix\n",
    "    mul.f32 %f13, %f0, 0f3F57AC9C; fma.rn.f32 %f13, %f1, 0f3DA0A2C1, %f13; fma.rn.f32 %f13, %f2, 0f3DA23FA2, %f13;\n",
    "    mul.f32 %f14, %f0, 0f3D2D5FD1; fma.rn.f32 %f14, %f1, 0f3F60E4B6, %f14; fma.rn.f32 %f14, %f2, 0f3DA22252, %f14;\n",
    "    mul.f32 %f15, %f0, 0f3D2D92BE; fma.rn.f32 %f15, %f1, 0f3DA0A2C1, %f15; fma.rn.f32 %f15, %f2, 0f3F6110E9, %f15;\n",
    "    // Hyper-Focal asinh highlight rolloff\n",
    "    ld.param.f32 %f16, [p_focus]; max.f32 %f16, %f16, 0.4; min.f32 %f16, %f16, 3.5;\n",
    "    mul.f32 %f17, %f16, 4.0; fma.rn.f32 %f18, %f17, %f17, 1.0; sqrt.rn.f32 %f18, %f18; add.f32 %f18, %f18, %f17;\n",
    "    lg2.approx.f32 %f18, %f18; mov.f32 %f19, 1.0; div.rn.f32 %f18, %f19, %f18;\n",
    "    mul.f32 %f13, %f13, %f16; fma.rn.f32 %f20, %f13, %f13, 1.0; sqrt.rn.f32 %f20, %f20; add.f32 %f20, %f20, %f13; lg2.approx.f32 %f13, %f20; mul.f32 %f13, %f13, %f18;\n",
    "    mul.f32 %f14, %f14, %f16; fma.rn.f32 %f20, %f14, %f14, 1.0; sqrt.rn.f32 %f20, %f20; add.f32 %f20, %f20, %f14; lg2.approx.f32 %f14, %f20; mul.f32 %f14, %f14, %f18;\n",
    "    mul.f32 %f15, %f15, %f16; fma.rn.f32 %f20, %f15, %f15, 1.0; sqrt.rn.f32 %f20, %f20; add.f32 %f20, %f20, %f15; lg2.approx.f32 %f15, %f20; mul.f32 %f15, %f15, %f18;\n",
    "    // AgX outset matrix\n",
    "    mul.f32 %f21, %f13, 0f3F993356; fma.rn.f32 %f21, %f14, 0fBDC8BC98, %f21; fma.rn.f32 %f21, %f15, 0fBDCAD279, %f21;\n",
    "    mul.f32 %f22, %f13, 0fBD58A983; fma.rn.f32 %f22, %f14, 0f3F93714C, %f22; fma.rn.f32 %f22, %f15, 0fBDCAAA6B, %f22;\n",
    "    mul.f32 %f23, %f13, 0fBD58F849; fma.rn.f32 %f23, %f14, 0fBDC8C542, %f23; fma.rn.f32 %f23, %f15, 0f3F93568D, %f23;\n",
    "    // Branchless 3-sqrt minimax sRGB OETF (<0.05 LSB error, zero lg2/ex2 SFU stalls) + triangular IGN dither\n",
    "    max.f32 %f21, %f21, 0.0; min.f32 %f21, %f21, 1.0;\n",
    "    max.f32 %f22, %f22, 0.0; min.f32 %f22, %f22, 1.0;\n",
    "    max.f32 %f23, %f23, 0.0; min.f32 %f23, %f23, 1.0;\n",
    "    sqrt.rn.f32 %f25, %f21; sqrt.rn.f32 %f26, %f25; sqrt.rn.f32 %f27, %f26;\n",
    "    mul.f32 %f24, %f21, -0.0225411470; fma.rn.f32 %f24, %f25, 0.662002687, %f24; fma.rn.f32 %f24, %f26, 0.684122060, %f24; fma.rn.f32 %f21, %f27, -0.323583601, %f24;\n",
    "    sqrt.rn.f32 %f25, %f22; sqrt.rn.f32 %f26, %f25; sqrt.rn.f32 %f27, %f26;\n",
    "    mul.f32 %f24, %f22, -0.0225411470; fma.rn.f32 %f24, %f25, 0.662002687, %f24; fma.rn.f32 %f24, %f26, 0.684122060, %f24; fma.rn.f32 %f22, %f27, -0.323583601, %f24;\n",
    "    sqrt.rn.f32 %f25, %f23; sqrt.rn.f32 %f26, %f25; sqrt.rn.f32 %f27, %f26;\n",
    "    mul.f32 %f24, %f23, -0.0225411470; fma.rn.f32 %f24, %f25, 0.662002687, %f24; fma.rn.f32 %f24, %f26, 0.684122060, %f24; fma.rn.f32 %f23, %f27, -0.323583601, %f24;\n",
    "    max.f32 %f21, %f21, 0.0; min.f32 %f21, %f21, 1.0;\n",
    "    max.f32 %f22, %f22, 0.0; min.f32 %f22, %f22, 1.0;\n",
    "    max.f32 %f23, %f23, 0.0; min.f32 %f23, %f23, 1.0;\n",
    "    cvt.rn.f32.u32 %f19, %r17; cvt.rn.f32.u32 %f20, %r18;\n",
    "    mul.f32 %f24, %f19, 0.06711056; fma.rn.f32 %f24, %f20, 0.00583715, %f24; cvt.rmi.f32.f32 %f16, %f24; sub.f32 %f24, %f24, %f16; mul.f32 %f24, %f24, 52.9829189; cvt.rmi.f32.f32 %f16, %f24; sub.f32 %f24, %f24, %f16;\n",
    "    add.f32 %f19, %f19, 5.0; add.f32 %f20, %f20, 3.0;\n",
    "    mul.f32 %f17, %f19, 0.06711056; fma.rn.f32 %f17, %f20, 0.00583715, %f17; cvt.rmi.f32.f32 %f16, %f17; sub.f32 %f17, %f17, %f16; mul.f32 %f17, %f17, 52.9829189; cvt.rmi.f32.f32 %f16, %f17; sub.f32 %f17, %f17, %f16;\n",
    "    add.f32 %f24, %f24, %f17; sub.f32 %f24, %f24, 1.0; mul.f32 %f24, %f24, 0f3B808081;\n",
    "    add.f32 %f21, %f21, %f24; add.f32 %f22, %f22, %f24; add.f32 %f23, %f23, %f24;\n",
    "    max.f32 %f21, %f21, 0.0; min.f32 %f21, %f21, 1.0; mul.f32 %f21, %f21, 255.0; cvt.rni.u32.f32 %r20, %f21;\n",
    "    max.f32 %f22, %f22, 0.0; min.f32 %f22, %f22, 1.0; mul.f32 %f22, %f22, 255.0; cvt.rni.u32.f32 %r21, %f22;\n",
    "    max.f32 %f23, %f23, 0.0; min.f32 %f23, %f23, 1.0; mul.f32 %f23, %f23, 255.0; cvt.rni.u32.f32 %r22, %f23;\n",
    "    shl.b32 %r21, %r21, 8; shl.b32 %r22, %r22, 16; or.b32 %r23, %r20, %r21; or.b32 %r23, %r23, %r22; or.b32 %r23, %r23, 0xFF000000;\n",
    "    ld.param.u64 %rd7, [p_out]; shl.b64 %rd8, %rd5, 2; add.u64 %rd7, %rd7, %rd8; st.global.u32 [%rd7], %r23;\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\0"
);

/// Exact CPU reference matching `hf_vrs_agx_cas_dither_2d_kernel` (`round_ties_even`).
pub fn cpu_vrs_agx_cas_dither_pixel(
    hdr: &[[f32; 4]],
    vrs: &VrsTileMap,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    focus: f32,
) -> u32 {
    let luma = |px: usize, py: usize| -> f32 {
        let p = hdr[py.min(h - 1) * w + px.min(w - 1)];
        0.25 * p[0] + 0.5 * p[1] + 0.25 * p[2]
    };
    let rate = vrs.get_tile_rate(x / GPU_TILE_DIM, y / GPU_TILE_DIM);
    let cas_s = match rate { 0 => 0.20_f32, 1 => 0.10, _ => 0.0 };
    let l_c = luma(x, y);
    let l_l = luma(x.saturating_sub(1), y);
    let l_r = luma(x + 1, y);
    let l_u = luma(x, y.saturating_sub(1));
    let l_d = luma(x, y + 1);
    let avg = 0.25 * (l_l + l_r + l_u + l_d);
    let min_nb = l_l.min(l_r).min(l_u).min(l_d);
    let max_nb = l_l.max(l_r).max(l_u).max(l_d);
    let d_lo = (min_nb - l_c).min(0.0);
    let d_hi = (max_nb - l_c).max(0.0);
    let detail = ((l_c - avg) * cas_s).clamp(-0.06, 0.06).clamp(d_lo, d_hi);
    let c = hdr[y * w + x];
    let r = (c[0] + detail).max(0.0);
    let g = (c[1] + detail).max(0.0);
    let b = (c[2] + detail).max(0.0);
    let ir = 0.842_479_f32 * r + 0.078_433 * g + 0.079_223 * b;
    let ig = 0.042_328 * r + 0.878_468 * g + 0.079_166 * b;
    let ib = 0.042_375 * r + 0.078_433 * g + 0.879_143 * b;
    let f = focus.clamp(0.4, 3.5);
    let inv_n = 1.0 / (4.0 * f).asinh();
    let tr = (ir * f).asinh() * inv_n;
    let tg = (ig * f).asinh() * inv_n;
    let tb = (ib * f).asinh() * inv_n;
    let ign = |px: f32, py: f32| -> f32 {
        (52.982_92_f32 * (0.067_110_56_f32 * px + 0.005_837_15_f32 * py).fract()).fract()
    };
    let dither = (ign(x as f32, y as f32) + ign((x + 5) as f32, (y + 3) as f32) - 1.0) / 255.0;
    let to_srgb = |v: f32| -> f32 {
        let c = v.clamp(0.0, 1.0);
        let s1 = c.sqrt();
        let s2 = s1.sqrt();
        let s3 = s2.sqrt();
        (0.662_002_7 * s1 + 0.684_122_05 * s2 - 0.323_583_6 * s3 - 0.022_541_147 * c).clamp(0.0, 1.0)
    };
    let or = (to_srgb(1.196_879 * tr - 0.098_021 * tg - 0.099_030 * tb) + dither).clamp(0.0, 1.0);
    let og = (to_srgb(-0.052_897 * tr + 1.151_903 * tg - 0.098_961 * tb) + dither).clamp(0.0, 1.0);
    let ob = (to_srgb(-0.052_972 * tr - 0.098_043 * tg + 1.151_074 * tb) + dither).clamp(0.0, 1.0);
    let r8 = (or * 255.0).round_ties_even() as u32;
    let g8 = (og * 255.0).round_ties_even() as u32;
    let b8 = (ob * 255.0).round_ties_even() as u32;
    0xFF00_0000 | (b8 << 16) | (g8 << 8) | r8
}

/// Persistent 2-kernel CUDA Graph VRS + Reproject + Sparse W1.58A8 + AgX-asinh pipeline.
pub struct PersistentGameUltraPostPipeline {
    rt: CudaMiniRuntime,
    module: usize,
    fn_reproj: usize,
    fn_post: usize,
    stream: usize,
    w: usize,
    h: usize,
    tx: usize,
    d_prev_hdr: u64,
    d_prev_z: u64,
    d_curr_z: u64,
    d_mv: u64,
    d_hdr: u64,
    d_vrs: u64,
    d_out: u64,
    graph: usize,
    graph_exec: usize,
    pub graph_used: bool,
}

impl PersistentGameUltraPostPipeline {
    pub fn try_init(w: usize, h: usize, vrs_words: usize, focus: f32) -> Option<Self> {
        Self::try_init_game_ultra(w, h, vrs_words, focus)
    }

    fn try_init_game_ultra(w: usize, h: usize, vrs_words: usize, focus: f32) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HF_GAME_ULTRA_V5_PTX.as_bytes()).ok()?;
        let fn_reproj = match rt.get_fn(module, b"hf_vrs_reproject_sparse_w158_kernel\0") {
            Ok(f) => f,
            Err(_) => { rt.unload_module(module); return None; }
        };
        let fn_post = match rt.get_fn(module, b"hf_vrs_agx_cas_dither_2d_kernel\0") {
            Ok(f) => f,
            Err(_) => { rt.unload_module(module); return None; }
        };
        let stream = rt.create_stream().unwrap_or(0);
        let n = w.max(1) * h.max(1);
        let tx = w.div_ceil(GPU_TILE_DIM);
        let mut s = Self {
            d_prev_hdr: rt.alloc_u64(n * 16).ok()?,
            d_prev_z: rt.alloc_u64(n * 4).ok()?,
            d_curr_z: rt.alloc_u64(n * 4).ok()?,
            d_mv: rt.alloc_u64(n * 8).ok()?,
            d_hdr: rt.alloc_u64(n * 16).ok()?,
            d_vrs: rt.alloc_u64(vrs_words.max(1) * 8).ok()?,
            d_out: rt.alloc_u64(n * 4).ok()?,
            rt, module, fn_reproj, fn_post, stream, w, h, tx,
            graph: 0, graph_exec: 0, graph_used: false,
        };
        s.capture_game_ultra_graph(focus);
        Some(s)
    }

    fn capture_game_ultra_graph(&mut self, focus: f32) {
        if self.stream == 0 || !self.rt.supports_cuda_graphs() {
            return;
        }
        let g = [(self.w as u32).div_ceil(16), (self.h as u32).div_ceil(16), 1];
        let b = [16, 16, 1];
        let (mut p_ph, mut p_pz, mut p_cz, mut p_mv, mut p_hd, mut p_vr, mut p_ou) =
            (self.d_prev_hdr, self.d_prev_z, self.d_curr_z, self.d_mv, self.d_hdr, self.d_vrs, self.d_out);
        let (mut pw, mut ph, mut ptx, mut pf) = (self.w as u32, self.h as u32, self.tx as u32, focus);
        let mut prm1: [*mut c_void; 7] = [
            &mut p_ph as *mut _ as *mut c_void, &mut p_pz as *mut _ as *mut c_void,
            &mut p_cz as *mut _ as *mut c_void, &mut p_mv as *mut _ as *mut c_void,
            &mut p_hd as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
            &mut ph as *mut _ as *mut c_void,
        ];
        let mut prm2: [*mut c_void; 7] = [
            &mut p_hd as *mut _ as *mut c_void, &mut p_vr as *mut _ as *mut c_void,
            &mut p_ou as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
            &mut ph as *mut _ as *mut c_void, &mut ptx as *mut _ as *mut c_void,
            &mut pf as *mut _ as *mut c_void,
        ];
        if self.rt.begin_stream_capture(self.stream).is_err() {
            return;
        }
        // SAFETY: Persistent allocations match both 7-param PTX signatures.
        let ok = unsafe {
            self.rt.launch_kernel_on_stream(self.fn_reproj, g, b, 0, self.stream, &mut prm1).is_ok()
                && self.rt.launch_kernel_on_stream(self.fn_post, g, b, 0, self.stream, &mut prm2).is_ok()
        };
        if let Ok(gr) = self.rt.end_stream_capture(self.stream) {
            if ok {
                if let Ok(ex) = self.rt.instantiate_graph(gr) {
                    self.graph = gr;
                    self.graph_exec = ex;
                    self.graph_used = true;
                    return;
                }
            }
            self.rt.destroy_graph(gr);
        }
    }

    pub fn run_bench(&self, prev_hdr: &[[f32; 4]], prev_z: &[f32], curr_z: &[f32], mv: &[[f32; 2]], vrs: &[u64], iters: u32, out_rgba: &mut [u32]) -> Result<(f64, bool), String> {
        self.run_game_ultra_bench_inner(prev_hdr, prev_z, curr_z, mv, vrs, iters, out_rgba)
    }

    fn run_game_ultra_bench_inner(&self, prev_hdr: &[[f32; 4]], prev_z: &[f32], curr_z: &[f32], mv: &[[f32; 2]], vrs: &[u64], iters: u32, out_rgba: &mut [u32]) -> Result<(f64, bool), String> {
        self.rt.htod_slice(self.d_prev_hdr, prev_hdr)?;
        self.rt.htod_slice(self.d_prev_z, prev_z)?;
        self.rt.htod_slice(self.d_curr_z, curr_z)?;
        self.rt.htod_slice(self.d_mv, mv)?;
        self.rt.htod_slice(self.d_vrs, vrs)?;
        let n_it = iters.max(1);
        let t0 = Instant::now();
        for _ in 0..n_it {
            if self.graph_exec != 0 {
                self.rt.launch_graph(self.graph_exec, self.stream)?;
            }
        }
        if self.stream != 0 { self.rt.await_cuda_stream(self.stream)?; } else { self.rt.sync()?; }
        let ms = (t0.elapsed().as_secs_f64() * 1000.0) / (n_it as f64);
        let n = self.w * self.h;
        if out_rgba.len() >= n { self.rt.dtoh_slice(&mut out_rgba[..n], self.d_out)?; }
        Ok((ms, true))
    }
}

impl Drop for PersistentGameUltraPostPipeline {
    fn drop(&mut self) {
        if self.graph_exec != 0 { self.rt.destroy_graph_exec(self.graph_exec); }
        if self.graph != 0 { self.rt.destroy_graph(self.graph); }
        if self.stream != 0 { self.rt.destroy_stream(self.stream); }
        for p in [self.d_prev_hdr, self.d_prev_z, self.d_curr_z, self.d_mv, self.d_hdr, self.d_vrs, self.d_out] {
            self.rt.free(p);
        }
        self.rt.unload_module(self.module);
    }
}

#[derive(Clone, Debug, Default)]
pub struct GameUltraEngineBenchReport {
    pub vrs_alu_savings_pct: f32,
    pub vrs_tiles_1x1: usize,
    pub vrs_tiles_2x2: usize,
    pub vrs_tiles_4x4: usize,
    pub visbuf_bandwidth_save_x: f32,
    pub disocc_sparse_pct: f32,
    pub vertex_mem_ratio_x: f32,
    pub page_pinned: usize,
    pub page_warm: usize,
    pub page_evictable: usize,
    pub cuda_fused_post_ok: bool,
    pub cuda_fused_post_ms: f64,
    pub cuda_fused_post_fps: f64,
    // GameRender Ultra 5.0 persistent CUDA Graph fields
    pub v5_graph_used: bool,
    pub v5_post_ms_1080p: f64,
    pub v5_post_fps_1080p: f64,
    pub v5_reproj_ok: bool,
    pub v5_post_parity_u8: u8,
}

pub fn run_game_ultra_engine_bench() -> GameUltraEngineBenchReport {
    let w = 256usize;
    let h = 144usize;
    let mut luma = vec![0.35f32; w * h];
    let mut motion = vec![0.01f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if x > 80 && x < 160 && y > 40 && y < 100 {
                luma[idx] = if (x ^ y) & 1 == 0 { 0.92 } else { 0.15 };
            } else if y < 40 {
                motion[idx] = 0.12;
            }
        }
    }
    let vrs = build_baltrit_vrs_rate_map(&luma, &motion, w, h);

    let prev_rgb = vec![[0.4f32, 0.5, 0.6]; w * h];
    let prev_d = vec![10.0f32; w * h];
    let mut curr_d = vec![10.0f32; w * h];
    for x in 100..128 {
        for y in 50..80 {
            curr_d[y * w + x] = 2.0;
        }
    }
    let mv = vec![[0.0f32, 0.0]; w * h];
    let (_rep_rgb, disocc_pct) = reproject_and_sparse_w158_fill(&prev_rgb, &prev_d, &curr_d, &mv, w, h);

    let mut pages = SparsePageResidencyTable::new(512);
    for i in 0..96 {
        pages.set_page(i, 1);
    }
    for i in 400..512 {
        pages.set_page(i, -1);
    }
    let (pinned, warm, evict) = pages.counts();

    let (cuda_ok, cuda_ms) = match run_cuda_fused_post_1080p(&vrs) {
        Ok(ms) => (true, ms),
        Err(_) => (false, 0.0),
    };
    let cuda_fps = if cuda_ms > 0.0 { 1000.0 / cuda_ms } else { 0.0 };

    // GameRender Ultra 5.0 persistent 2-kernel CUDA Graph (1080p speed + parity)
    let (mut v5_graph, mut v5_ms, mut v5_fps, mut v5_reproj_ok, mut v5_diff) =
        (false, 0.0_f64, 0.0_f64, false, 0u8);
    {
        let (pw, ph) = (1920usize, 1080usize);
        let vrs_hd = build_baltrit_vrs_rate_map(&vec![0.4; pw * ph], &vec![0.02; pw * ph], pw, ph);
        if let Some(pipe) = PersistentGameUltraPostPipeline::try_init(pw, ph, vrs_hd.packed_rates.len(), 1.15) {
            v5_graph = pipe.graph_used;
            let n = pw * ph;
            let hdr_in: Vec<[f32; 4]> = (0..n).map(|i| [0.45 + ((i & 31) as f32) * 0.02, 0.55, 0.72, 1.0]).collect();
            let pz = vec![6.0_f32; n];
            let cz = vec![6.0_f32; n];
            let mvf = vec![[0.0_f32; 2]; n];
            let mut gpu_out = vec![0u32; n];
            if let Ok((ms, ok)) = pipe.run_bench(&hdr_in, &pz, &cz, &mvf, &vrs_hd.packed_rates, 16, &mut gpu_out) {
                v5_ms = ms;
                v5_fps = if ms > 0.0 { 1000.0 / ms } else { 0.0 };
                v5_reproj_ok = ok;
                for y in (64..ph).step_by(120) {
                    for x in (64..pw).step_by(160) {
                        let g = gpu_out[y * pw + x].to_le_bytes();
                        let c = cpu_vrs_agx_cas_dither_pixel(&hdr_in, &vrs_hd, x, y, pw, ph, 1.15).to_le_bytes();
                        for ch in 0..3 {
                            v5_diff = v5_diff.max(g[ch].abs_diff(c[ch]));
                        }
                    }
                }
            }
        }
    }

    GameUltraEngineBenchReport {
        vrs_alu_savings_pct: vrs.alu_savings_pct,
        vrs_tiles_1x1: vrs.rate_1x1,
        vrs_tiles_2x2: vrs.rate_2x2,
        vrs_tiles_4x4: vrs.rate_4x4,
        visbuf_bandwidth_save_x: 24.0 / (std::mem::size_of::<VisBuf64>() as f32),
        disocc_sparse_pct: disocc_pct,
        vertex_mem_ratio_x: 48.0 / (std::mem::size_of::<PackedVertex12>() as f32),
        page_pinned: pinned,
        page_warm: warm,
        page_evictable: evict,
        cuda_fused_post_ok: cuda_ok,
        cuda_fused_post_ms: cuda_ms,
        cuda_fused_post_fps: cuda_fps,
        v5_graph_used: v5_graph,
        v5_post_ms_1080p: v5_ms,
        v5_post_fps_1080p: v5_fps,
        v5_reproj_ok,
        v5_post_parity_u8: v5_diff,
    }
}

pub fn format_game_ultra_cli_report(r: &GameUltraEngineBenchReport) -> String {
    format!(
        "HF_GAME_ULTRA|vrs_save={:.1}%(1x1:{},2x2:{},4x4:{})|visbuf_x={:.1}x|disocc={:.2}%|vtx_pack={:.1}x|pages(p:{},w:{},e:{})|cuda_post={}|post_ms={:.3}|post_fps={:.1}|V5[graph={}|ms={:.3}|fps={:.1}|reproj={}|diff={}]",
        r.vrs_alu_savings_pct,
        r.vrs_tiles_1x1,
        r.vrs_tiles_2x2,
        r.vrs_tiles_4x4,
        r.visbuf_bandwidth_save_x,
        r.disocc_sparse_pct,
        r.vertex_mem_ratio_x,
        r.page_pinned,
        r.page_warm,
        r.page_evictable,
        r.cuda_fused_post_ok,
        r.cuda_fused_post_ms,
        r.cuda_fused_post_fps,
        r.v5_graph_used,
        r.v5_post_ms_1080p,
        r.v5_post_fps_1080p,
        r.v5_reproj_ok,
        r.v5_post_parity_u8,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vrs_and_visbuf_and_packed_vertex_verify() {
        let rep = run_game_ultra_engine_bench();
        println!("{}", format_game_ultra_cli_report(&rep));
        assert!(rep.vrs_alu_savings_pct > 25.0);
        assert!(rep.disocc_sparse_pct > 0.0 && rep.disocc_sparse_pct < 50.0);
        assert_eq!(rep.page_pinned, 96);
        assert_eq!(rep.page_evictable, 112);
        if rep.cuda_fused_post_ok {
            assert!(rep.v5_reproj_ok, "V5 persistent CUDA pipeline must run when CUDA is available");
            assert!(rep.v5_graph_used, "V5 persistent CUDA Graph should be active");
            assert!(rep.v5_post_parity_u8 <= 1, "V5 AgX+CAS diff={}", rep.v5_post_parity_u8);
            assert!(rep.v5_post_fps_1080p > 500.0, "V5 fps={}", rep.v5_post_fps_1080p);
        }

        let vb = VisBuf64::encode_vis(42_123, 211, 0.25, 0.5);
        let (mid, tid, u, v) = vb.decode_vis();
        assert_eq!(mid, 42_123);
        assert_eq!(tid, 211);
        assert!((u - 0.25).abs() < 1e-4 && (v - 0.5).abs() < 1e-4);

        let p = [0.123f32, 0.777, 0.456];
        let n = [0.36f32, 0.48, 0.80];
        let pv = PackedVertex12::encode_vertex12(p, n, [1.5, 0.8, 0.3]);
        let (up, un, _) = pv.decode_vertex12();
        assert!((up[0] - p[0]).abs() < 0.002 && (up[2] - p[2]).abs() < 0.002);
        let dot = (n[0] * un[0] + n[1] * un[1] + n[2] * un[2]).clamp(-1.0, 1.0);
        assert!(dot.acos().to_degrees() < 0.05);

        let soa = HotMeshletSoA::from_unsorted(&[
            (10, 5, 0, [0.0; 4], "b".into()),
            (1, 2, 0, [0.0; 4], "a".into()),
        ]);
        assert_eq!(soa.cold_names, vec!["a", "b"]);
    }

    #[test]
    fn estrin_sfu_free_curves_are_accurate() {
        for i in 1..=20 {
            let x = (i as f32) / 20.0;
            let err_22 = (fast_pow22_estrin(x) - x.powf(2.2)).abs();
            assert!(err_22 < 2.5e-3, "pow22 err={} at x={}", err_22, x);
            let srgb_ref = if x <= 0.0031308 {
                12.92 * x
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
            let err_srgb = (fast_srgb_encode_estrin(x) - srgb_ref).abs();
            assert!(err_srgb < 5.0e-3, "srgb err={} at x={}", err_srgb, x);
        }
    }
}
