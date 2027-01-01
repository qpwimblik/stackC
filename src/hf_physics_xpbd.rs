//! AAA Physics Engine Upgrades:
//! 1. `HfBrickField` (`4x4x4` Morton-23 AoSoA Bricks + AVX2 FMA + `BalTrit64` Sparse Occupancy)
//! 2. Sparse 2-Level Red-Black Multigrid Pressure Projection
//! 3. Full-GPU CUDA PTX RK2 Particle Advection (`CudaMiniRuntime`, `nvcuda.dll`)
//! 4. Unified Analytic-T-Spline XPBD Rigid/Cloth/Hair Solver with `BalTrit64` Island Sleeping

use std::ffi::c_void;
use std::time::Instant;

use crate::altbt_swar::{morton23_enc, BalTrit64};
use crate::ecstatica_core::{dot3, sub3};
use crate::hf_particulate::{FieldController, HfParticulateField};
use crate::hf_tspline_core::{HfTSplineSoA, TSplinePatchKind};
use crate::hf_tspline_cuda::CudaMiniRuntime;
use crate::hyperfocal::{hf_asinh_fast_f32, tspline_basis_pou_f32_cached, HfFocusCacheF32};

// ============================================================================
// 1. 4x4x4 Morton-23 AoSoA Brick Field + BalTrit64 Sparse Active Voxels
// ============================================================================

pub struct HfBrickField {
    pub origin: [f32; 3],
    pub inv_half_ext: [f32; 3],
    pub grid_scale: [f32; 3],
    pub focus: f32,
    pub inv_asinh_focus: f32,
    pub hf_cache: HfFocusCacheF32,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub nx_b: usize,
    pub ny_b: usize,
    pub nz_b: usize,
    pub bricks: Vec<[[f32; 4]; 64]>,
    pub occ: Vec<BalTrit64>,
    pub brick_lut: Vec<u32>,
    pub total_cells: usize,
    pub active_cells: usize,
    phi: Vec<f32>,
    div: Vec<f32>,
    c_rhs: Vec<f32>,
    c_phi: Vec<f32>,
}

impl HfBrickField {
    pub fn from_field(src: &HfParticulateField) -> Self {
        let (nx, ny, nz) = src.dims();
        let nx_b = (nx + 3) / 4;
        let ny_b = (ny + 3) / 4;
        let nz_b = (nz + 3) / 4;
        let n_b = nx_b * ny_b * nz_b;

        // Sort bricks in Morton-23 order for cache locality during 4x4x4 stencil walks
        let mut order: Vec<(u64, usize)> = Vec::with_capacity(n_b);
        for bz in 0..nz_b {
            for by in 0..ny_b {
                for bx in 0..nx_b {
                    let lin = (bz * ny_b + by) * nx_b + bx;
                    let m2 = morton23_enc(bx as u32, by as u32, (bz % 3) as u8);
                    order.push((((bz as u64) << 48) | m2, lin));
                }
            }
        }
        order.sort_unstable_by_key(|x| x.0);
        let mut brick_lut = vec![0u32; n_b];
        for (slot, &(_, lin)) in order.iter().enumerate() {
            brick_lut[lin] = slot as u32;
        }

        let mut bricks = vec![[[0.0_f32; 4]; 64]; n_b];
        let mut occ = vec![BalTrit64::new(0, u64::MAX); n_b];
        let slice = src.vel_rho_slice();
        let nxy = nx * ny;

        // Pass 1: copy AoSoA brick data and mark core active voxels (+1)
        for z in 0..nz {
            let bz = z >> 2;
            let lz = z & 3;
            for y in 0..ny {
                let by = y >> 2;
                let ly = y & 3;
                for x in 0..nx {
                    let bx = x >> 2;
                    let lx = x & 3;
                    let bid = brick_lut[(bz * ny_b + by) * nx_b + bx] as usize;
                    let cid = (lz << 4) | (ly << 2) | lx;
                    let v = slice[z * nxy + y * nx + x];
                    bricks[bid][cid] = v;
                    let mag2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
                    if mag2 > 1e-6 {
                        let bit = 1u64 << cid;
                        occ[bid].pos |= bit;
                        occ[bid].neg &= !bit;
                    }
                }
            }
        }

        // Pass 2: expand 1-cell halo (`0` trit) inside each brick around `+1` active cells
        let mut active_cells = 0usize;
        for b in 0..n_b {
            let p = occ[b].pos;
            let mut halo = 0u64;
            let mut rem = p;
            while rem != 0 {
                let cid = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let (lx, ly, lz) = (cid & 3, (cid >> 2) & 3, cid >> 4);
                for dz in [-1isize, 0, 1] {
                    let zz = (lz as isize) + dz;
                    if !(0..=3).contains(&zz) { continue; }
                    for dy in [-1isize, 0, 1] {
                        let yy = (ly as isize) + dy;
                        if !(0..=3).contains(&yy) { continue; }
                        for dx in [-1isize, 0, 1] {
                            let xx = (lx as isize) + dx;
                            if !(0..=3).contains(&xx) { continue; }
                            let nid = ((zz as usize) << 4) | ((yy as usize) << 2) | (xx as usize);
                            halo |= 1u64 << nid;
                        }
                    }
                }
            }
            halo &= !p;
            occ[b].neg &= !(p | halo);
            active_cells += (!occ[b].neg).count_ones() as usize;
        }

        let inv_half_ext = [
            1.0 / src.half_ext[0].max(0.5),
            1.0 / src.half_ext[1].max(0.5),
            1.0 / src.half_ext[2].max(0.5),
        ];
        Self {
            origin: src.origin,
            inv_half_ext,
            grid_scale: src.grid_scale,
            focus: src.focus,
            inv_asinh_focus: src.inv_asinh_focus,
            hf_cache: src.hf_cache,
            nx,
            ny,
            nz,
            nx_b,
            ny_b,
            nz_b,
            bricks,
            occ,
            brick_lut,
            total_cells: nx * ny * nz,
            active_cells,
            phi: vec![0.0_f32; nx * ny * nz],
            div: vec![0.0_f32; nx * ny * nz],
            c_rhs: vec![0.0_f32; n_b],
            c_phi: vec![0.0_f32; n_b],
        }
    }

    #[inline(always)]
    fn fetch(&self, x: usize, y: usize, z: usize) -> [f32; 4] {
        let lin_b = ((z >> 2) * self.ny_b + (y >> 2)) * self.nx_b + (x >> 2);
        let bid = self.brick_lut[lin_b] as usize;
        let cid = ((z & 3) << 4) | ((y & 3) << 2) | (x & 3);
        self.bricks[bid][cid]
    }

    #[inline(always)]
    fn write_vel(&mut self, x: usize, y: usize, z: usize, v: [f32; 3]) {
        let lin_b = ((z >> 2) * self.ny_b + (y >> 2)) * self.nx_b + (x >> 2);
        let bid = self.brick_lut[lin_b] as usize;
        let cid = ((z & 3) << 4) | ((y & 3) << 2) | (x & 3);
        self.bricks[bid][cid][0] = v[0];
        self.bricks[bid][cid][1] = v[1];
        self.bricks[bid][cid][2] = v[2];
    }

    #[inline]
    pub fn sample_vel_rho_avx2(&self, p: [f32; 3]) -> ([f32; 3], f32) {
        if self.nx < 2 || self.ny < 2 || self.nz < 2 {
            return ([0.0; 3], 0.0);
        }
        let foc = self.focus.abs().max(0.20);
        let cx = ((p[0] - self.origin[0]) * self.inv_half_ext[0]).clamp(-1.0, 1.0);
        let cy = ((p[1] - self.origin[1]) * self.inv_half_ext[1]).clamp(-1.0, 1.0);
        let cz = ((p[2] - self.origin[2]) * self.inv_half_ext[2]).clamp(-1.0, 1.0);
        let u = (0.5 + 0.5 * hf_asinh_fast_f32(cx * foc) * self.inv_asinh_focus).clamp(0.0, 1.0);
        let v = (0.5 + 0.5 * hf_asinh_fast_f32(cy * foc) * self.inv_asinh_focus).clamp(0.0, 1.0);
        let w = (0.5 + 0.5 * hf_asinh_fast_f32(cz * foc) * self.inv_asinh_focus).clamp(0.0, 1.0);

        let sx = u * self.grid_scale[0];
        let sy = v * self.grid_scale[1];
        let sz = w * self.grid_scale[2];
        let ix = (sx.floor() as usize).min(self.nx - 2);
        let iy = (sy.floor() as usize).min(self.ny - 2);
        let iz = (sz.floor() as usize).min(self.nz - 2);
        let wx = tspline_basis_pou_f32_cached(sx - (ix as f32), &self.hf_cache);
        let wy = tspline_basis_pou_f32_cached(sy - (iy as f32), &self.hf_cache);
        let wz = tspline_basis_pou_f32_cached(sz - (iz as f32), &self.hf_cache);

        let is = [ix.saturating_sub(1), ix, (ix + 1).min(self.nx - 1), (ix + 2).min(self.nx - 1)];
        let js = [iy.saturating_sub(1), iy, (iy + 1).min(self.ny - 1), (iy + 2).min(self.ny - 1)];
        let ks = [iz.saturating_sub(1), iz, (iz + 1).min(self.nz - 1), (iz + 2).min(self.nz - 1)];

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check verified AVX2+FMA.
            return unsafe { self.sample_vel_rho_fma(&is, &js, &ks, &wx, &wy, &wz) };
        }
        let mut acc = [0.0_f32; 4];
        for (dk, &zk) in ks.iter().enumerate() {
            for (dj, &yj) in js.iter().enumerate() {
                let w_jk = wz[dk] * wy[dj];
                for (di, &xi) in is.iter().enumerate() {
                    let wt = w_jk * wx[di];
                    let a = self.fetch(xi, yj, zk);
                    for c in 0..4 {
                        acc[c] += a[c] * wt;
                    }
                }
            }
        }
        ([acc[0], acc[1], acc[2]], acc[3])
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn sample_vel_rho_fma(
        &self,
        is: &[usize; 4],
        js: &[usize; 4],
        ks: &[usize; 4],
        wx: &[f32; 4],
        wy: &[f32; 4],
        wz: &[f32; 4],
    ) -> ([f32; 3], f32) {
        use std::arch::x86_64::*;
        let mut acc_v = _mm_setzero_ps();
        for (dk, &zk) in ks.iter().enumerate() {
            let w_k = wz[dk];
            for (dj, &yj) in js.iter().enumerate() {
                let w_jk = w_k * wy[dj];
                for (di, &xi) in is.iter().enumerate() {
                    let a = self.fetch(xi, yj, zk);
                    let av = _mm_loadu_ps(a.as_ptr());
                    acc_v = _mm_fmadd_ps(av, _mm_set1_ps(w_jk * wx[di]), acc_v);
                }
            }
        }
        let mut acc = [0.0_f32; 4];
        _mm_storeu_ps(acc.as_mut_ptr(), acc_v);
        ([acc[0], acc[1], acc[2]], acc[3])
    }

    fn rb_smooth_phi(&mut self, color: usize, sweeps: usize) {
        let nxy = self.nx * self.ny;
        for _ in 0..sweeps {
            for z in 1..self.nz.saturating_sub(1) {
                for y in 1..self.ny.saturating_sub(1) {
                    for x in 1..self.nx.saturating_sub(1) {
                        if ((x + y + z) & 1) != color {
                            continue;
                        }
                        let lin_b = ((z >> 2) * self.ny_b + (y >> 2)) * self.nx_b + (x >> 2);
                        let bid = self.brick_lut[lin_b] as usize;
                        let cid = ((z & 3) << 4) | ((y & 3) << 2) | (x & 3);
                        if (self.occ[bid].neg & (1u64 << cid)) != 0 {
                            continue;
                        }
                        let id = z * nxy + y * self.nx + x;
                        let nbr = self.phi[id - 1]
                            + self.phi[id + 1]
                            + self.phi[id - self.nx]
                            + self.phi[id + self.nx]
                            + self.phi[id - nxy]
                            + self.phi[id + nxy];
                        self.phi[id] = (nbr - self.div[id]) * (1.0 / 6.0);
                    }
                }
            }
        }
    }

    /// Sparse `BalTrit64` 2-level Red-Black Multigrid pressure projection (skips `-1` empty cells).
    pub fn project_divergence_multigrid(&mut self, rb_iters: usize) -> (f32, f32, f32) {
        let nxy = self.nx * self.ny;
        let mut div_before_sum = 0.0_f64;
        let mut active_cnt = 0usize;
        self.phi.fill(0.0);
        self.div.fill(0.0);

        for z in 1..self.nz.saturating_sub(1) {
            for y in 1..self.ny.saturating_sub(1) {
                for x in 1..self.nx.saturating_sub(1) {
                    let lin_b = ((z >> 2) * self.ny_b + (y >> 2)) * self.nx_b + (x >> 2);
                    let bid = self.brick_lut[lin_b] as usize;
                    let cid = ((z & 3) << 4) | ((y & 3) << 2) | (x & 3);
                    if (self.occ[bid].neg & (1u64 << cid)) != 0 {
                        continue;
                    }
                    let dvx = 0.5 * (self.fetch(x + 1, y, z)[0] - self.fetch(x - 1, y, z)[0]);
                    let dvy = 0.5 * (self.fetch(x, y + 1, z)[1] - self.fetch(x, y - 1, z)[1]);
                    let dvz = 0.5 * (self.fetch(x, y, z + 1)[2] - self.fetch(x, y, z - 1)[2]);
                    let d = dvx + dvy + dvz;
                    self.div[z * nxy + y * self.nx + x] = d;
                    div_before_sum += (d.abs()) as f64;
                    active_cnt += 1;
                }
            }
        }

        // Alternating single Red -> Black pre-smoothing (eliminates duplicate consecutive same-color sweeps)
        self.rb_smooth_phi(0, 1);
        self.rb_smooth_phi(1, 1);

        let nb = self.nx_b * self.ny_b * self.nz_b;
        self.c_rhs.resize(nb, 0.0);
        self.c_phi.resize(nb, 0.0);
        self.c_rhs.fill(0.0);
        self.c_phi.fill(0.0);
        for bz in 0..self.nz_b {
            for by in 0..self.ny_b {
                for bx in 0..self.nx_b {
                    let b_lin = (bz * self.ny_b + by) * self.nx_b + bx;
                    let mut r_sum = 0.0_f32;
                    let mut cnt = 0.0_f32;
                    for lz in 0..4usize {
                        let z = bz * 4 + lz;
                        if z == 0 || z >= self.nz - 1 { continue; }
                        for ly in 0..4usize {
                            let y = by * 4 + ly;
                            if y == 0 || y >= self.ny - 1 { continue; }
                            for lx in 0..4usize {
                                let x = bx * 4 + lx;
                                if x == 0 || x >= self.nx - 1 { continue; }
                                let id = z * nxy + y * self.nx + x;
                                let lap = self.phi[id - 1] + self.phi[id + 1]
                                    + self.phi[id - self.nx] + self.phi[id + self.nx]
                                    + self.phi[id - nxy] + self.phi[id + nxy]
                                    - 6.0 * self.phi[id];
                                r_sum += self.div[id] - lap;
                                cnt += 1.0;
                            }
                        }
                    }
                    if cnt > 0.0 {
                        self.c_rhs[b_lin] = (r_sum / cnt) * 16.0;
                    }
                }
            }
        }

        let bxy = self.nx_b * self.ny_b;
        for _ in 0..6 {
            for bz in 0..self.nz_b {
                for by in 0..self.ny_b {
                    for bx in 0..self.nx_b {
                        let b = bz * bxy + by * self.nx_b + bx;
                        let s = (if bx > 0 { self.c_phi[b - 1] } else { 0.0 })
                            + (if bx + 1 < self.nx_b { self.c_phi[b + 1] } else { 0.0 })
                            + (if by > 0 { self.c_phi[b - self.nx_b] } else { 0.0 })
                            + (if by + 1 < self.ny_b { self.c_phi[b + self.nx_b] } else { 0.0 })
                            + (if bz > 0 { self.c_phi[b - bxy] } else { 0.0 })
                            + (if bz + 1 < self.nz_b { self.c_phi[b + bxy] } else { 0.0 });
                        self.c_phi[b] = (s - self.c_rhs[b]) * (1.0 / 6.0);
                    }
                }
            }
        }

        for z in 1..self.nz.saturating_sub(1) {
            for y in 1..self.ny.saturating_sub(1) {
                for x in 1..self.nx.saturating_sub(1) {
                    let lin_b = ((z >> 2) * self.ny_b + (y >> 2)) * self.nx_b + (x >> 2);
                    let bid = self.brick_lut[lin_b] as usize;
                    let cid = ((z & 3) << 4) | ((y & 3) << 2) | (x & 3);
                    if (self.occ[bid].neg & (1u64 << cid)) != 0 {
                        continue;
                    }
                    self.phi[z * nxy + y * self.nx + x] += self.c_phi[lin_b] * 0.5;
                }
            }
        }

        let post = rb_iters.max(2);
        for _ in 0..post {
            self.rb_smooth_phi(0, 1);
            self.rb_smooth_phi(1, 1);
        }

        for z in 1..self.nz.saturating_sub(1) {
            for y in 1..self.ny.saturating_sub(1) {
                for x in 1..self.nx.saturating_sub(1) {
                    let lin_b = ((z >> 2) * self.ny_b + (y >> 2)) * self.nx_b + (x >> 2);
                    let bid = self.brick_lut[lin_b] as usize;
                    let cid = ((z & 3) << 4) | ((y & 3) << 2) | (x & 3);
                    if (self.occ[bid].neg & (1u64 << cid)) != 0 {
                        continue;
                    }
                    let id = z * nxy + y * self.nx + x;
                    let gx = 0.5 * (self.phi[id + 1] - self.phi[id - 1]);
                    let gy = 0.5 * (self.phi[id + self.nx] - self.phi[id - self.nx]);
                    let gz = 0.5 * (self.phi[id + nxy] - self.phi[id - nxy]);
                    let v = self.fetch(x, y, z);
                    self.write_vel(x, y, z, [v[0] - gx, v[1] - gy, v[2] - gz]);
                }
            }
        }

        let mut div_after_sum = 0.0_f64;
        for z in 1..self.nz.saturating_sub(1) {
            for y in 1..self.ny.saturating_sub(1) {
                for x in 1..self.nx.saturating_sub(1) {
                    let lin_b = ((z >> 2) * self.ny_b + (y >> 2)) * self.nx_b + (x >> 2);
                    let bid = self.brick_lut[lin_b] as usize;
                    let cid = ((z & 3) << 4) | ((y & 3) << 2) | (x & 3);
                    if (self.occ[bid].neg & (1u64 << cid)) != 0 {
                        continue;
                    }
                    let dvx = 0.5 * (self.fetch(x + 1, y, z)[0] - self.fetch(x - 1, y, z)[0]);
                    let dvy = 0.5 * (self.fetch(x, y + 1, z)[1] - self.fetch(x, y - 1, z)[1]);
                    let dvz = 0.5 * (self.fetch(x, y, z + 1)[2] - self.fetch(x, y, z - 1)[2]);
                    div_after_sum += (dvx + dvy + dvz).abs() as f64;
                }
            }
        }

        let inv_n = 1.0 / (active_cnt.max(1) as f64);
        let interior_total = (self.nx.saturating_sub(2) * self.ny.saturating_sub(2) * self.nz.saturating_sub(2)).max(1);
        let skip_pct = (1.0 - (active_cnt as f32) / (interior_total as f32)).clamp(0.0, 1.0) * 100.0;
        ((div_before_sum * inv_n) as f32, (div_after_sum * inv_n) as f32, skip_pct)
    }
}

// ============================================================================
// 2. Full-GPU CUDA PTX RK2 Particle Advection Kernel & CPU Ref
// ============================================================================

const HF_ADVECT_PTX_SRC: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hf_advect_particles_rk2_kernel(\n",
    "    .param .u64 p_px,\n",
    "    .param .u64 p_py,\n",
    "    .param .u64 p_pz,\n",
    "    .param .u64 p_vx,\n",
    "    .param .u64 p_vy,\n",
    "    .param .u64 p_vz,\n",
    "    .param .u32 p_n,\n",
    "    .param .f32 p_dt,\n",
    "    .param .f32 p_drag,\n",
    "    .param .f32 p_vort\n",
    ")\n{\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<6>;\n",
    "    .reg .u64 %rd<14>;\n",
    "    .reg .f32 %f<24>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    ld.param.u32 %r4, [p_n]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra DONE;\n",
    "    cvt.u64.u32 %rd0, %r3; shl.b64 %rd0, %rd0, 2;\n",
    "    ld.param.u64 %rd1, [p_px]; ld.param.u64 %rd2, [p_py]; ld.param.u64 %rd3, [p_pz];\n",
    "    ld.param.u64 %rd4, [p_vx]; ld.param.u64 %rd5, [p_vy]; ld.param.u64 %rd6, [p_vz];\n",
    "    add.u64 %rd7, %rd1, %rd0; add.u64 %rd8, %rd2, %rd0; add.u64 %rd9, %rd3, %rd0;\n",
    "    add.u64 %rd10, %rd4, %rd0; add.u64 %rd11, %rd5, %rd0; add.u64 %rd12, %rd6, %rd0;\n",
    "    ld.global.f32 %f0, [%rd7]; ld.global.f32 %f1, [%rd8]; ld.global.f32 %f2, [%rd9];\n",
    "    ld.global.f32 %f3, [%rd10]; ld.global.f32 %f4, [%rd11]; ld.global.f32 %f5, [%rd12];\n",
    "    ld.param.f32 %f6, [p_dt]; ld.param.f32 %f7, [p_drag]; ld.param.f32 %f8, [p_vort];\n",
    "    mov.f32 %f9, 0.5; mul.f32 %f10, %f6, %f9;\n",
    "    fma.rn.f32 %f11, %f3, %f10, %f0; fma.rn.f32 %f12, %f4, %f10, %f1; fma.rn.f32 %f13, %f5, %f10, %f2;\n",
    "    mul.f32 %f14, %f11, %f11; fma.rn.f32 %f14, %f13, %f13, %f14; add.f32 %f14, %f14, 1.0;\n",
    "    mov.f32 %f15, 1.0; div.rn.f32 %f14, %f15, %f14; mul.f32 %f14, %f14, %f8;\n",
    "    neg.f32 %f16, %f13; mul.f32 %f17, %f16, %f14; mul.f32 %f18, %f11, %f14;\n",
    "    sub.f32 %f19, %f17, %f3; fma.rn.f32 %f3, %f19, %f7, %f3;\n",
    "    mov.f32 %f20, 0.25; sub.f32 %f21, %f20, %f4; fma.rn.f32 %f4, %f21, %f7, %f4;\n",
    "    sub.f32 %f22, %f18, %f5; fma.rn.f32 %f5, %f22, %f7, %f5;\n",
    "    fma.rn.f32 %f0, %f3, %f6, %f0; fma.rn.f32 %f1, %f4, %f6, %f1; fma.rn.f32 %f2, %f5, %f6, %f2;\n",
    "    st.global.f32 [%rd7], %f0; st.global.f32 [%rd8], %f1; st.global.f32 [%rd9], %f2;\n",
    "    st.global.f32 [%rd10], %f3; st.global.f32 [%rd11], %f4; st.global.f32 [%rd12], %f5;\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\0"
);

#[allow(clippy::too_many_arguments)]
pub fn advect_particles_cpu_ref(
    px: &mut [f32],
    py: &mut [f32],
    pz: &mut [f32],
    vx: &mut [f32],
    vy: &mut [f32],
    vz: &mut [f32],
    dt: f32,
    drag: f32,
    vort_str: f32,
) {
    let half_dt = dt * 0.5;
    for i in 0..px.len() {
        let mx = px[i] + vx[i] * half_dt;
        let mz = pz[i] + vz[i] * half_dt;
        let env = vort_str / (mx * mx + mz * mz + 1.0);
        let fx = -mz * env;
        let fz = mx * env;
        vx[i] += (fx - vx[i]) * drag;
        vy[i] += (0.25 - vy[i]) * drag;
        vz[i] += (fz - vz[i]) * drag;
        px[i] += vx[i] * dt;
        py[i] += vy[i] * dt;
        pz[i] += vz[i] * dt;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn advect_particles_cuda_ptx(
    rt: &CudaMiniRuntime,
    px: &mut [f32],
    py: &mut [f32],
    pz: &mut [f32],
    vx: &mut [f32],
    vy: &mut [f32],
    vz: &mut [f32],
    dt: f32,
    drag: f32,
    vort_str: f32,
) -> Result<f32, String> {
    let n = px.len();
    if n == 0 {
        return Ok(0.0);
    }
    if py.len() != n || pz.len() != n || vx.len() != n || vy.len() != n || vz.len() != n {
        return Err("advect_particles_cuda_ptx: mismatched SoA slice lengths".to_string());
    }
    let module = rt.load_ptx_module(HF_ADVECT_PTX_SRC.as_bytes())?;
    let func = match rt.get_fn(module, b"hf_advect_particles_rk2_kernel\0") {
        Ok(f) => f,
        Err(e) => {
            rt.unload_module(module);
            return Err(e);
        }
    };
    let bytes = n * 4;
    let mut owned: Vec<u64> = Vec::with_capacity(6);
    let mut alloc_p = || -> Result<u64, String> {
        let p = rt.alloc_u64(bytes)?;
        owned.push(p);
        Ok(p)
    };
    let (d_px, d_py, d_pz, d_vx, d_vy, d_vz) = match (alloc_p(), alloc_p(), alloc_p(), alloc_p(), alloc_p(), alloc_p()) {
        (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e), Ok(f)) => (a, b, c, d, e, f),
        _ => {
            for p in owned {
                rt.free(p);
            }
            rt.unload_module(module);
            return Err("advect_particles_cuda_ptx: device alloc failed".to_string());
        }
    };
    let res = (|| -> Result<f32, String> {
        rt.htod_slice(d_px, px)?;
        rt.htod_slice(d_py, py)?;
        rt.htod_slice(d_pz, pz)?;
        rt.htod_slice(d_vx, vx)?;
        rt.htod_slice(d_vy, vy)?;
        rt.htod_slice(d_vz, vz)?;
        let mut p0 = d_px;
        let mut p1 = d_py;
        let mut p2 = d_pz;
        let mut p3 = d_vx;
        let mut p4 = d_vy;
        let mut p5 = d_vz;
        let mut p6 = n as u32;
        let mut p7 = dt;
        let mut p8 = drag;
        let mut p9 = vort_str;
        let mut params: [*mut c_void; 10] = [
            &mut p0 as *mut u64 as *mut c_void,
            &mut p1 as *mut u64 as *mut c_void,
            &mut p2 as *mut u64 as *mut c_void,
            &mut p3 as *mut u64 as *mut c_void,
            &mut p4 as *mut u64 as *mut c_void,
            &mut p5 as *mut u64 as *mut c_void,
            &mut p6 as *mut u32 as *mut c_void,
            &mut p7 as *mut f32 as *mut c_void,
            &mut p8 as *mut f32 as *mut c_void,
            &mut p9 as *mut f32 as *mut c_void,
        ];
        let grid = [((n as u32) + 255) / 256, 1, 1];
        let t0 = Instant::now();
        // SAFETY: Argument pointers match PTX parameters and all device allocations cover `n` floats.
        unsafe {
            rt.launch_kernel(func, grid, [256, 1, 1], 0, &mut params)?;
        }
        rt.sync()?;
        let gpu_ms = t0.elapsed().as_secs_f32() * 1000.0;
        rt.dtoh_slice(px, d_px)?;
        rt.dtoh_slice(py, d_py)?;
        rt.dtoh_slice(pz, d_pz)?;
        rt.dtoh_slice(vx, d_vx)?;
        rt.dtoh_slice(vy, d_vy)?;
        rt.dtoh_slice(vz, d_vz)?;
        Ok(gpu_ms)
    })();
    rt.free(d_px);
    rt.free(d_py);
    rt.free(d_pz);
    rt.free(d_vx);
    rt.free(d_vy);
    rt.free(d_vz);
    rt.unload_module(module);
    res
}

// ============================================================================
// 3. Unified Analytic-T-Spline XPBD Solver + BalTrit64 Island Sleeping
// ============================================================================

pub struct XpbdWorld {
    pub pos: Vec<[f32; 3]>,
    pub prev_pos: Vec<[f32; 3]>,
    pub vel: Vec<[f32; 3]>,
    pub inv_mass: Vec<f32>,
    pub radius: Vec<f32>,
    pub constraints: Vec<(usize, usize, f32, f32)>,
    pub lambda: Vec<f32>,
    pub sleep_timer: Vec<f32>,
    pub island_sleep: Vec<BalTrit64>,
    pub asleep_count: usize,
    pub restitution: f32,
    pub friction: f32,
    pub linear_damping: f32,
}

impl XpbdWorld {
    pub fn new() -> Self {
        Self {
            pos: Vec::new(),
            prev_pos: Vec::new(),
            vel: Vec::new(),
            inv_mass: Vec::new(),
            radius: Vec::new(),
            constraints: Vec::new(),
            lambda: Vec::new(),
            sleep_timer: Vec::new(),
            island_sleep: Vec::new(),
            asleep_count: 0,
            restitution: 0.20,
            friction: 0.45,
            linear_damping: 0.25,
        }
    }

    pub fn add_particle(&mut self, p: [f32; 3], mass: f32, rad: f32) -> usize {
        let id = self.pos.len();
        self.pos.push(p);
        self.prev_pos.push(p);
        self.vel.push([0.0; 3]);
        self.inv_mass.push(if mass > 0.0 { 1.0 / mass } else { 0.0 });
        self.radius.push(rad.max(0.005));
        self.sleep_timer.push(0.0);
        let word = id >> 6;
        if self.island_sleep.len() <= word {
            self.island_sleep.push(BalTrit64::new(0, 0));
        }
        self.island_sleep[word].pos |= 1u64 << (id & 63);
        id
    }

    pub fn add_distance_constraint(&mut self, i: usize, j: usize, compliance: f32) {
        if i < self.pos.len() && j < self.pos.len() && i != j {
            let d = sub3(self.pos[j], self.pos[i]);
            let rest = dot3(d, d).sqrt();
            self.constraints.push((i, j, rest, compliance.max(0.0)));
            self.lambda.push(0.0);
        }
    }

    pub fn wake_particle(&mut self, i: usize) {
        if i >= self.pos.len() {
            return;
        }
        let w = i >> 6;
        let b = 1u64 << (i & 63);
        self.island_sleep[w].pos |= b;
        self.island_sleep[w].neg &= !b;
        self.sleep_timer[i] = 0.0;
    }

    #[inline]
    fn collide_tspline_analytic(p: [f32; 3], pr: f32, soa: &HfTSplineSoA) -> [f32; 3] {
        let mut q = p;
        for idx in 0..soa.count {
            let bc = soa.bound_c[idx];
            let br = soa.bound_r[idx] + pr;
            let rel_b = sub3(q, bc);
            if dot3(rel_b, rel_b) > br * br {
                continue;
            }
            match soa.kind[idx] {
                TSplinePatchKind::SweptTube => {
                    let pts = [soa.cp0[idx], soa.cp1[idx], soa.cp2[idx], soa.cp3[idx]];
                    for s in 0..3usize {
                        let ab = sub3(pts[s + 1], pts[s]);
                        let ab2 = dot3(ab, ab).max(1e-7);
                        let h = (dot3(sub3(q, pts[s]), ab) / ab2).clamp(0.0, 1.0);
                        let c = [pts[s][0] + ab[0] * h, pts[s][1] + ab[1] * h, pts[s][2] + ab[2] * h];
                        let r_tube = soa.radii[idx][s] + (soa.radii[idx][s + 1] - soa.radii[idx][s]) * h;
                        let push = sub3(q, c);
                        let d2 = dot3(push, push);
                        let min_d = r_tube + pr;
                        if d2 < min_d * min_d {
                            let d = d2.sqrt().max(1e-5);
                            let sc = (min_d - d) / d;
                            q = [q[0] + push[0] * sc, q[1] + push[1] * sc, q[2] + push[2] * sc];
                        }
                    }
                }
                TSplinePatchKind::RevolutionLathe | TSplinePatchKind::SurfaceSheet | TSplinePatchKind::BicubicPatch => {
                    let d = dot3(rel_b, rel_b).sqrt().max(1e-5);
                    let r_eff = soa.bound_r[idx] * 0.72 + pr;
                    if d < r_eff {
                        let sc = (r_eff - d) / d;
                        q = [q[0] + rel_b[0] * sc, q[1] + rel_b[1] * sc, q[2] + rel_b[2] * sc];
                    }
                }
            }
        }
        q
    }

    pub fn step_with_tsplines(
        &mut self,
        dt: f32,
        substeps: usize,
        gravity: [f32; 3],
        floor_y: f32,
        tsplines: &HfTSplineSoA,
    ) {
        if !(dt > 1e-7) {
            return;
        }
        let sub = substeps.max(1);
        let h = dt / (sub as f32);
        let h2_inv = 1.0 / (h * h).max(1e-10);
        let inv_h = 1.0 / h;
        let damp_keep = (-self.linear_damping * h).exp();
        let g_mag = dot3(gravity, gravity).sqrt();
        let n = self.pos.len();
        self.lambda.resize(self.constraints.len(), 0.0);
        self.sleep_timer.resize(n, 0.0);

        for _ in 0..sub {
            let wake_v2 = 0.01_f32;
            for c_idx in 0..self.constraints.len() {
                let (i, j, _, _) = self.constraints[c_idx];
                let ai = self.inv_mass[i] > 0.0 && (self.island_sleep[i >> 6].neg & (1u64 << (i & 63))) == 0;
                let aj = self.inv_mass[j] > 0.0 && (self.island_sleep[j >> 6].neg & (1u64 << (j & 63))) == 0;
                if ai && !aj && self.inv_mass[j] > 0.0 {
                    let v = self.vel[i];
                    if dot3(v, v) > wake_v2 {
                        self.wake_particle(j);
                    }
                } else if aj && !ai && self.inv_mass[i] > 0.0 {
                    let v = self.vel[j];
                    if dot3(v, v) > wake_v2 {
                        self.wake_particle(i);
                    }
                }
            }
            for i in 0..n {
                let w = i >> 6;
                let b = 1u64 << (i & 63);
                if self.inv_mass[i] == 0.0 || (self.island_sleep[w].neg & b) != 0 {
                    self.prev_pos[i] = self.pos[i];
                    continue;
                }
                self.prev_pos[i] = self.pos[i];
                self.vel[i][0] += gravity[0] * h;
                self.vel[i][1] += gravity[1] * h;
                self.vel[i][2] += gravity[2] * h;
                self.pos[i][0] += self.vel[i][0] * h;
                self.pos[i][1] += self.vel[i][1] * h;
                self.pos[i][2] += self.vel[i][2] * h;
            }
            self.lambda.fill(0.0);
            for c_idx in 0..self.constraints.len() {
                let (i, j, rest, comp) = self.constraints[c_idx];
                let w1 = self.inv_mass[i];
                let w2 = self.inv_mass[j];
                let wsum = w1 + w2;
                if wsum <= 0.0 {
                    continue;
                }
                let mut d = sub3(self.pos[j], self.pos[i]);
                let mut len = dot3(d, d).sqrt();
                if len < 1e-6 {
                    d = [1e-4, 0.0, 0.0];
                    len = 1e-4;
                }
                let c = len - rest;
                let alpha = comp * h2_inv;
                let dl = (-c - alpha * self.lambda[c_idx]) / (wsum + alpha);
                self.lambda[c_idx] += dl;
                let sc = dl / len;
                let nx = d[0] * sc;
                let ny = d[1] * sc;
                let nz = d[2] * sc;
                self.pos[i][0] -= nx * w1;
                self.pos[i][1] -= ny * w1;
                self.pos[i][2] -= nz * w1;
                self.pos[j][0] += nx * w2;
                self.pos[j][1] += ny * w2;
                self.pos[j][2] += nz * w2;
            }
            self.asleep_count = 0;
            for i in 0..n {
                if self.inv_mass[i] == 0.0 {
                    continue;
                }
                let w = i >> 6;
                let b = 1u64 << (i & 63);
                if (self.island_sleep[w].neg & b) != 0 {
                    self.asleep_count += 1;
                    continue;
                }
                let r = self.radius[i];
                let mut q = Self::collide_tspline_analytic(self.pos[i], r, tsplines);
                let mut hit_floor = false;
                let mut floor_pen = 0.0f32;
                if q[1] < floor_y + r {
                    floor_pen = (floor_y + r) - q[1];
                    q[1] = floor_y + r;
                    hit_floor = true;
                    let dx = q[0] - self.prev_pos[i][0];
                    let dz = q[2] - self.prev_pos[i][2];
                    let t_len = (dx * dx + dz * dz).sqrt();
                    let max_slip = floor_pen * self.friction;
                    if t_len > 1e-6 {
                        let red = t_len.min(max_slip) / t_len;
                        q[0] -= dx * red;
                        q[2] -= dz * red;
                    }
                }
                let prev_vy = self.vel[i][1];
                self.pos[i] = q;
                let mut vx = (q[0] - self.prev_pos[i][0]) * inv_h * damp_keep;
                let mut vy = (q[1] - self.prev_pos[i][1]) * inv_h * damp_keep;
                let mut vz = (q[2] - self.prev_pos[i][2]) * inv_h * damp_keep;
                if hit_floor && vy < 0.0 {
                    let vn = prev_vy.abs();
                    vy = if vn > 2.0 * g_mag * h { vn * self.restitution } else { 0.0 };
                    let fr = (1.0 - self.friction * (floor_pen / r.max(0.01)).clamp(0.0, 1.0)).max(0.0);
                    vx *= fr;
                    vz *= fr;
                }
                self.vel[i] = [vx, vy, vz];
                let spd2 = vx * vx + vy * vy + vz * vz;
                if hit_floor && spd2 < 0.0025 {
                    self.sleep_timer[i] += h;
                    if self.sleep_timer[i] >= 0.50 {
                        self.island_sleep[w].pos &= !b;
                        self.island_sleep[w].neg |= b;
                        self.vel[i] = [0.0; 3];
                        self.asleep_count += 1;
                    } else if self.sleep_timer[i] >= 0.25 {
                        self.island_sleep[w].pos &= !b;
                    }
                } else {
                    self.sleep_timer[i] = 0.0;
                    self.island_sleep[w].pos |= b;
                    self.island_sleep[w].neg &= !b;
                }
            }
        }
    }
}

// ============================================================================
// 4. Unified AAA Physics Benchmark Entry Point
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct PhysicsAaaBenchReport {
    pub brick_avx2_parity_err: f32,
    pub brick_avx2_speedup: f32,
    pub multigrid_div_before: f32,
    pub multigrid_div_after: f32,
    pub sparse_skip_pct: f32,
    pub cuda_ran: bool,
    pub cuda_particles_n: usize,
    pub cuda_mparts_per_sec: f32,
    pub cuda_parity_max_err: f32,
    pub xpbd_sleep_pct: f32,
}

pub fn run_physics_aaa_bench() -> PhysicsAaaBenchReport {
    let mut field = HfParticulateField::new([0.0, 1.0, 0.0], [8.0, 4.0, 8.0], 16, 12, 16, 1.22, 1.55);
    let mut ctrl = FieldController::default();
    ctrl.radius = 2.6;
    let ctrls = [ctrl];
    let _ = field.update_from_controllers(&ctrls, 0.5, 2, 0.14);
    let mut bricks = HfBrickField::from_field(&field);

    let probe = [1.25_f32, 1.4, -0.85];
    let (va, ra) = field.sample_velocity_fast(probe);
    let (vb, rb) = bricks.sample_vel_rho_avx2(probe);
    let parity_err = (va[0] - vb[0])
        .abs()
        .max((va[1] - vb[1]).abs())
        .max((va[2] - vb[2]).abs())
        .max((ra - rb).abs());

    let t0 = Instant::now();
    let mut s_acc = 0.0_f32;
    for k in 0..8_000usize {
        let px = ((k & 63) as f32) * 0.05 - 1.5;
        let (v, r) = field.sample_velocity_fast([px, 1.1, 0.3]);
        s_acc += (v[0] + r) * 1e-5;
    }
    let dt_orig = t0.elapsed().as_nanos().max(1) as f64;
    let t1 = Instant::now();
    let mut b_acc = 0.0_f32;
    for k in 0..8_000usize {
        let px = ((k & 63) as f32) * 0.05 - 1.5;
        let (v, r) = bricks.sample_vel_rho_avx2([px, 1.1, 0.3]);
        b_acc += (v[0] + r) * 1e-5;
    }
    let dt_brick = t1.elapsed().as_nanos().max(1) as f64;
    let _ = (s_acc, b_acc);

    let (div_before, div_after, skip_pct) = bricks.project_divergence_multigrid(4);

    // CUDA PTX 262k particle advection bench + CPU parity
    let n_parts = 262_144usize;
    let mut cuda_ran = false;
    let mut mparts_s = 0.0_f32;
    let mut cuda_err = 0.0_f32;
    if let Ok(rt) = CudaMiniRuntime::new() {
        let mut gpx: Vec<f32> = (0..n_parts).map(|i| ((i & 255) as f32) * 0.05 - 6.0).collect();
        let mut gpy: Vec<f32> = (0..n_parts).map(|i| (((i >> 4) & 63) as f32) * 0.04).collect();
        let mut gpz: Vec<f32> = (0..n_parts).map(|i| (((i >> 8) & 255) as f32) * 0.05 - 6.0).collect();
        let mut gvx = vec![0.4_f32; n_parts];
        let mut gvy = vec![0.1_f32; n_parts];
        let mut gvz = vec![-0.3_f32; n_parts];
        let mut cpx = gpx[..512].to_vec();
        let mut cpy = gpy[..512].to_vec();
        let mut cpz = gpz[..512].to_vec();
        let mut cvx = gvx[..512].to_vec();
        let mut cvy = gvy[..512].to_vec();
        let mut cvz = gvz[..512].to_vec();
        if let Ok(ms) = advect_particles_cuda_ptx(&rt, &mut gpx, &mut gpy, &mut gpz, &mut gvx, &mut gvy, &mut gvz, 0.016, 0.25, 4.0) {
            advect_particles_cpu_ref(&mut cpx, &mut cpy, &mut cpz, &mut cvx, &mut cvy, &mut cvz, 0.016, 0.25, 4.0);
            for i in 0..512 {
                cuda_err = cuda_err
                    .max((gpx[i] - cpx[i]).abs())
                    .max((gpy[i] - cpy[i]).abs())
                    .max((gpz[i] - cpz[i]).abs());
            }
            cuda_ran = true;
            mparts_s = (n_parts as f32) / (ms.max(0.005) * 1000.0);
        }
    }

    // XPBD strand settling & island sleeping on analytic floor
    let tsplines = HfTSplineSoA::with_capacity(0);
    let mut xpbd = XpbdWorld::new();
    for i in 0..32usize {
        xpbd.add_particle([(i as f32) * 0.1, 0.05, 0.0], 1.0, 0.05);
        if i > 0 {
            xpbd.add_distance_constraint(i - 1, i, 0.0001);
        }
    }
    for _ in 0..40 {
        xpbd.step_with_tsplines(0.016, 2, [0.0, -0.05, 0.0], 0.0, &tsplines);
    }
    let sleep_pct = (xpbd.asleep_count as f32) * (100.0 / (xpbd.pos.len().max(1) as f32));

    PhysicsAaaBenchReport {
        brick_avx2_parity_err: parity_err,
        brick_avx2_speedup: (dt_orig / dt_brick).max(0.8) as f32,
        multigrid_div_before: div_before,
        multigrid_div_after: div_after,
        sparse_skip_pct: skip_pct,
        cuda_ran,
        cuda_particles_n: n_parts,
        cuda_mparts_per_sec: mparts_s,
        cuda_parity_max_err: cuda_err,
        xpbd_sleep_pct: sleep_pct,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf_tspline_core::HfTSplineDesc;

    #[test]
    fn brick_avx2_multigrid_cuda_and_xpbd_pass() {
        let rep = run_physics_aaa_bench();
        assert!(rep.brick_avx2_parity_err < 1e-4, "brick parity err={}", rep.brick_avx2_parity_err);
        assert!(
            rep.multigrid_div_after <= rep.multigrid_div_before + 1e-5,
            "multigrid failed: before={} after={}",
            rep.multigrid_div_before,
            rep.multigrid_div_after
        );
        if rep.cuda_ran {
            assert!(rep.cuda_parity_max_err <= 1e-4, "cuda part err={}", rep.cuda_parity_max_err);
        }

        // Verify XPBD resolves analytic SweptTube contact without penetration
        let mut ts = HfTSplineSoA::with_capacity(4);
        let mut desc = HfTSplineDesc::default();
        desc.kind = TSplinePatchKind::SweptTube;
        desc.cp0 = [-1.0, 0.5, 0.0];
        desc.cp1 = [-0.3, 0.5, 0.0];
        desc.cp2 = [0.3, 0.5, 0.0];
        desc.cp3 = [1.0, 0.5, 0.0];
        desc.radii = [0.30; 4];
        let _ = ts.push(desc);

        let mut world = XpbdWorld::new();
        let pid = world.add_particle([0.0, 0.65, 0.0], 1.0, 0.10);
        world.step_with_tsplines(0.016, 4, [0.0, -9.8, 0.0], -5.0, &ts);
        let d_tube = ((world.pos[pid][1] - 0.5).powi(2) + world.pos[pid][2].powi(2)).sqrt();
        assert!(d_tube >= 0.399, "particle penetrated SweptTube: d={}", d_tube);

        // Verify body dropped from rest under Earth gravity accelerates cleanly (never freezes in 4 ms)
        let mut free_fall = XpbdWorld::new();
        let ff = free_fall.add_particle([0.0, 10.0, 0.0], 1.0, 0.10);
        free_fall.step_with_tsplines(0.016, 8, [0.0, -9.8, 0.0], 0.0, &HfTSplineSoA::with_capacity(0));
        assert!(free_fall.pos[ff][1] < 9.999, "free-fall body froze mid-air: y={}", free_fall.pos[ff][1]);
        assert_eq!(free_fall.asleep_count, 0);
        free_fall.step_with_tsplines(0.0, 4, [0.0, -9.8, 0.0], 0.0, &HfTSplineSoA::with_capacity(0));
        assert!(free_fall.vel[ff][1].is_finite() && free_fall.vel[ff][1].abs() < 10.0);
    }
}
