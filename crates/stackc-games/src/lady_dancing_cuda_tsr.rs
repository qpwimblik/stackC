//! Persistent CUDA PTX `sm_80` 2x HyperTSR + AgX-`asinh` + Bloom + Zero-Halo CAS + HUD Composite
//! for `Lady Dancing 2.0` (`EcstaticaHF`).
//!
//! Pure Rust `std` + `stackc`'s `CudaMiniRuntime` (`nvcuda.dll`). Zero external crates, zero `.unwrap()`
//! outside `#[cfg(test)]`. Exact CPU reference parity (`<= 1 u8`).

use std::ffi::c_void;
use std::time::Instant;

use stackc::deep_neuro_math::RlsLinUcb;
use stackc::hf_game_ultra_engine::build_baltrit_vrs_rate_map;
use stackc::hf_hypertsr::tonemap_agx_asinh;
use stackc::hf_tspline_cuda::CudaMiniRuntime;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LadyRenderMode {
    CudaTsr2x,
    NativeCudaPost,
    HybridGl4d,
}

impl LadyRenderMode {
    pub fn next_mode(self) -> Self {
        match self {
            Self::CudaTsr2x => Self::NativeCudaPost,
            Self::NativeCudaPost => Self::HybridGl4d,
            Self::HybridGl4d => Self::CudaTsr2x,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::CudaTsr2x => "CUDA TSR 2X",
            Self::NativeCudaPost => "NATIVE 720P",
            Self::HybridGl4d => "GL4D HYBRID",
        }
    }

    pub fn uses_half_res(self) -> bool {
        matches!(self, Self::CudaTsr2x)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LadyTsrStats {
    pub cuda_active: bool,
    pub gpu_ms: f32,
    pub total_upscale_ms: f32,
    pub vrs_save_pct: f32,
    pub vrs_1x1: usize,
    pub vrs_2x2: usize,
    pub vrs_4x4: usize,
    pub parity_max_u8: u8,
    pub frame_idx: u32,
    pub rls_predicted_ms: f32,
}

const HF_LADY_TSR_AGX_PTX: &str = concat!(
    ".version 7.8\n",
    ".target sm_80\n",
    ".address_size 64\n\n",
    ".visible .entry hf_lady_tsr_agx_2x_kernel(\n",
    "    .param .u64 p_lr_hdr,\n",
    "    .param .u64 p_lr_z,\n",
    "    .param .u64 p_hr_hist,\n",
    "    .param .u64 p_hr_next,\n",
    "    .param .u64 p_out_rgba,\n",
    "    .param .u64 p_hud_rgba,\n",
    "    .param .u32 p_lr_w,\n",
    "    .param .u32 p_lr_h,\n",
    "    .param .u32 p_hr_w,\n",
    "    .param .u32 p_hr_h,\n",
    "    .param .u32 p_has_hist,\n",
    "    .param .u32 p_has_hud,\n",
    "    .param .f32 p_exposure,\n",
    "    .param .f32 p_focus,\n",
    "    .param .f32 p_bloom,\n",
    "    .param .f32 p_cas\n",
    ")\n{\n",
    "    .reg .pred %p<8>;\n",
    "    .reg .u32 %r<28>;\n",
    "    .reg .s32 %s<10>;\n",
    "    .reg .u64 %rd<16>;\n",
    "    .reg .f32 %f<80>;\n",
    "    mov.u32 %r0, %ctaid.x;\n",
    "    mov.u32 %r1, %ntid.x;\n",
    "    mov.u32 %r2, %tid.x;\n",
    "    mad.lo.u32 %r3, %r0, %r1, %r2;\n", // hx
    "    mov.u32 %r0, %ctaid.y;\n",
    "    mov.u32 %r1, %ntid.y;\n",
    "    mov.u32 %r2, %tid.y;\n",
    "    mad.lo.u32 %r4, %r0, %r1, %r2;\n", // hy
    "    ld.param.u32 %r5, [p_hr_w];\n",
    "    ld.param.u32 %r6, [p_hr_h];\n",
    "    setp.ge.u32 %p0, %r3, %r5;\n",
    "    setp.ge.u32 %p1, %r4, %r6;\n",
    "    or.pred %p0, %p0, %p1;\n",
    "    @%p0 bra L_EXIT;\n",
    "    ld.param.u32 %r7, [p_lr_w];\n",
    "    ld.param.u32 %r8, [p_lr_h];\n",
    "    sub.u32 %r9, %r7, 1;\n",
    "    sub.u32 %r10, %r8, 1;\n",
    "    cvt.rn.f32.u32 %f0, %r3;\n",
    "    add.f32 %f0, %f0, 0.5;\n",
    "    cvt.rn.f32.u32 %f1, %r5;\n",
    "    div.rn.f32 %f2, %f0, %f1;\n", // u
    "    cvt.rn.f32.u32 %f0, %r4;\n",
    "    add.f32 %f0, %f0, 0.5;\n",
    "    cvt.rn.f32.u32 %f1, %r6;\n",
    "    div.rn.f32 %f3, %f0, %f1;\n", // v
    "    cvt.rn.f32.u32 %f4, %r7;\n",
    "    cvt.rn.f32.u32 %f5, %r8;\n",
    "    fma.rn.f32 %f6, %f2, %f4, -0.5;\n", // fx
    "    fma.rn.f32 %f7, %f3, %f5, -0.5;\n", // fy
    "    cvt.rn.f32.u32 %f8, %r9;\n",
    "    cvt.rn.f32.u32 %f9, %r10;\n",
    "    max.f32 %f6, %f6, 0.0;\n",
    "    min.f32 %f6, %f6, %f8;\n",
    "    max.f32 %f7, %f7, 0.0;\n",
    "    min.f32 %f7, %f7, %f9;\n",
    "    cvt.rmi.f32.f32 %f10, %f6;\n",
    "    cvt.rmi.f32.f32 %f11, %f7;\n",
    "    sub.f32 %f12, %f6, %f10;\n", // tx
    "    sub.f32 %f13, %f7, %f11;\n", // ty
    "    cvt.rzi.u32.f32 %r11, %f10;\n", // x0
    "    cvt.rzi.u32.f32 %r12, %f11;\n", // y0
    "    add.u32 %r13, %r11, 1;\n",
    "    min.u32 %r13, %r13, %r9;\n", // x1
    "    add.u32 %r14, %r12, 1;\n",
    "    min.u32 %r14, %r14, %r10;\n", // y1
    "    cvt.rni.u32.f32 %r15, %f6;\n", // xc
    "    min.u32 %r15, %r15, %r9;\n",
    "    cvt.rni.u32.f32 %r16, %f7;\n", // yc
    "    min.u32 %r16, %r16, %r10;\n",
    "    ld.param.u64 %rd0, [p_lr_hdr];\n",
    "    ld.param.u64 %rd1, [p_lr_z];\n",
    // Load 4 bilinear taps + center + depths
    "    mad.lo.u32 %r17, %r12, %r7, %r11;\n",
    "    mul.wide.u32 %rd2, %r17, 16;\n",
    "    add.u64 %rd3, %rd0, %rd2;\n",
    "    ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd3];\n", // c00
    "    mul.wide.u32 %rd2, %r17, 4;\n",
    "    add.u64 %rd3, %rd1, %rd2;\n",
    "    ld.global.nc.f32 %f18, [%rd3];\n", // z00
    "    mad.lo.u32 %r17, %r12, %r7, %r13;\n",
    "    mul.wide.u32 %rd2, %r17, 16;\n",
    "    add.u64 %rd3, %rd0, %rd2;\n",
    "    ld.global.nc.v4.f32 {%f19, %f20, %f21, %f17}, [%rd3];\n", // c10
    "    mul.wide.u32 %rd2, %r17, 4;\n",
    "    add.u64 %rd3, %rd1, %rd2;\n",
    "    ld.global.nc.f32 %f22, [%rd3];\n", // z10
    "    mad.lo.u32 %r17, %r14, %r7, %r11;\n",
    "    mul.wide.u32 %rd2, %r17, 16;\n",
    "    add.u64 %rd3, %rd0, %rd2;\n",
    "    ld.global.nc.v4.f32 {%f23, %f24, %f25, %f17}, [%rd3];\n", // c01
    "    mul.wide.u32 %rd2, %r17, 4;\n",
    "    add.u64 %rd3, %rd1, %rd2;\n",
    "    ld.global.nc.f32 %f26, [%rd3];\n", // z01
    "    mad.lo.u32 %r17, %r14, %r7, %r13;\n",
    "    mul.wide.u32 %rd2, %r17, 16;\n",
    "    add.u64 %rd3, %rd0, %rd2;\n",
    "    ld.global.nc.v4.f32 {%f27, %f28, %f29, %f17}, [%rd3];\n", // c11
    "    mul.wide.u32 %rd2, %r17, 4;\n",
    "    add.u64 %rd3, %rd1, %rd2;\n",
    "    ld.global.nc.f32 %f30, [%rd3];\n", // z11
    // Center reference depth zc
    "    mad.lo.u32 %r17, %r16, %r7, %r15;\n",
    "    mul.wide.u32 %rd2, %r17, 4;\n",
    "    add.u64 %rd3, %rd1, %rd2;\n",
    "    ld.global.nc.f32 %f31, [%rd3];\n", // zc
    "    max.f32 %f31, %f31, 0.05;\n",
    // Bilateral weights w_ij = bil_w * (1.0 / (1.0 + 18.0 * |z_ij - zc| / zc))
    "    sub.f32 %f32, 1.0, %f12;\n", // 1-tx
    "    sub.f32 %f33, 1.0, %f13;\n", // 1-ty
    "    sub.f32 %f34, %f18, %f31; abs.f32 %f34, %f34; div.rn.f32 %f34, %f34, %f31; fma.rn.f32 %f34, %f34, 18.0, 1.0;\n",
    "    mul.f32 %f35, %f32, %f33; div.rn.f32 %f34, %f35, %f34;\n", // w00
    "    sub.f32 %f35, %f22, %f31; abs.f32 %f35, %f35; div.rn.f32 %f35, %f35, %f31; fma.rn.f32 %f35, %f35, 18.0, 1.0;\n",
    "    mul.f32 %f36, %f12, %f33; div.rn.f32 %f35, %f36, %f35;\n", // w10
    "    sub.f32 %f36, %f26, %f31; abs.f32 %f36, %f36; div.rn.f32 %f36, %f36, %f31; fma.rn.f32 %f36, %f36, 18.0, 1.0;\n",
    "    mul.f32 %f37, %f32, %f13; div.rn.f32 %f36, %f37, %f36;\n", // w01
    "    sub.f32 %f37, %f30, %f31; abs.f32 %f37, %f37; div.rn.f32 %f37, %f37, %f31; fma.rn.f32 %f37, %f37, 18.0, 1.0;\n",
    "    mul.f32 %f38, %f12, %f13; div.rn.f32 %f37, %f38, %f37;\n", // w11
    "    add.f32 %f38, %f34, %f35; add.f32 %f38, %f38, %f36; add.f32 %f38, %f38, %f37;\n",
    "    max.f32 %f38, %f38, 0.0001; mov.f32 %f39, 1.0; div.rn.f32 %f38, %f39, %f38;\n", // inv_wsum
    // Bilateral HDR RGB (f40, f41, f42)
    "    mul.f32 %f40, %f14, %f34; fma.rn.f32 %f40, %f19, %f35, %f40; fma.rn.f32 %f40, %f23, %f36, %f40; fma.rn.f32 %f40, %f27, %f37, %f40; mul.f32 %f40, %f40, %f38;\n",
    "    mul.f32 %f41, %f15, %f34; fma.rn.f32 %f41, %f20, %f35, %f41; fma.rn.f32 %f41, %f24, %f36, %f41; fma.rn.f32 %f41, %f28, %f37, %f41; mul.f32 %f41, %f41, %f38;\n",
    "    mul.f32 %f42, %f16, %f34; fma.rn.f32 %f42, %f21, %f35, %f42; fma.rn.f32 %f42, %f25, %f36, %f42; fma.rn.f32 %f42, %f29, %f37, %f42; mul.f32 %f42, %f42, %f38;\n",
    // Local 4-tap mean (f43, f44, f45), min (f46, f47, f48), max (f49, f50, f51)
    "    add.f32 %f43, %f14, %f19; add.f32 %f43, %f43, %f23; add.f32 %f43, %f43, %f27; mul.f32 %f43, %f43, 0.25;\n",
    "    add.f32 %f44, %f15, %f20; add.f32 %f44, %f44, %f24; add.f32 %f44, %f44, %f28; mul.f32 %f44, %f44, 0.25;\n",
    "    add.f32 %f45, %f16, %f21; add.f32 %f45, %f45, %f25; add.f32 %f45, %f45, %f29; mul.f32 %f45, %f45, 0.25;\n",
    "    min.f32 %f46, %f14, %f19; min.f32 %f52, %f23, %f27; min.f32 %f46, %f46, %f52;\n",
    "    min.f32 %f47, %f15, %f20; min.f32 %f52, %f24, %f28; min.f32 %f47, %f47, %f52;\n",
    "    min.f32 %f48, %f16, %f21; min.f32 %f52, %f25, %f29; min.f32 %f48, %f48, %f52;\n",
    "    max.f32 %f49, %f14, %f19; max.f32 %f52, %f23, %f27; max.f32 %f49, %f49, %f52;\n",
    "    max.f32 %f50, %f15, %f20; max.f32 %f52, %f24, %f28; max.f32 %f50, %f50, %f52;\n",
    "    max.f32 %f51, %f16, %f21; max.f32 %f52, %f25, %f29; max.f32 %f51, %f51, %f52;\n",
    // Zero-halo CAS clamped to [lmin, lmax]
    "    ld.param.f32 %f53, [p_cas];\n",
    "    sub.f32 %f54, %f40, %f43; fma.rn.f32 %f40, %f53, %f54, %f40; max.f32 %f40, %f40, %f46; min.f32 %f40, %f40, %f49;\n",
    "    sub.f32 %f54, %f41, %f44; fma.rn.f32 %f41, %f53, %f54, %f41; max.f32 %f41, %f41, %f47; min.f32 %f41, %f41, %f50;\n",
    "    sub.f32 %f54, %f42, %f45; fma.rn.f32 %f42, %f53, %f54, %f42; max.f32 %f42, %f42, %f48; min.f32 %f42, %f42, %f51;\n",
    // Temporal HyperTSR variance-clipped history blend
    "    mad.lo.u32 %r18, %r4, %r5, %r3;\n", // hr pixel idx
    "    ld.param.u32 %r19, [p_has_hist];\n",
    "    setp.ne.u32 %p2, %r19, 0;\n",
    "    @!%p2 bra L_STORE_HIST;\n",
    "    mul.wide.u32 %rd4, %r18, 16;\n",
    "    ld.param.u64 %rd5, [p_hr_hist];\n",
    "    add.u64 %rd5, %rd5, %rd4;\n",
    "    ld.global.nc.v4.f32 {%f55, %f56, %f57, %f17}, [%rd5];\n",
    "    mul.f32 %f58, %f46, 0.90; mul.f32 %f59, %f49, 1.12; max.f32 %f55, %f55, %f58; min.f32 %f55, %f55, %f59;\n",
    "    mul.f32 %f58, %f47, 0.90; mul.f32 %f59, %f50, 1.12; max.f32 %f56, %f56, %f58; min.f32 %f56, %f56, %f59;\n",
    "    mul.f32 %f58, %f48, 0.90; mul.f32 %f59, %f51, 1.12; max.f32 %f57, %f57, %f58; min.f32 %f57, %f57, %f59;\n",
    "    sub.f32 %f60, %f55, %f40; abs.f32 %f60, %f60;\n",
    "    sub.f32 %f61, %f56, %f41; abs.f32 %f61, %f61; max.f32 %f60, %f60, %f61;\n",
    "    sub.f32 %f61, %f57, %f42; abs.f32 %f61, %f61; max.f32 %f60, %f60, %f61;\n",
    "    setp.lt.f32 %p3, %f60, 0.045;\n",
    "    selp.f32 %f62, 0.58, 0.22, %p3;\n", // hist weight
    "    sub.f32 %f63, 1.0, %f62;\n",
    "    mul.f32 %f40, %f40, %f63; fma.rn.f32 %f40, %f55, %f62, %f40;\n",
    "    mul.f32 %f41, %f41, %f63; fma.rn.f32 %f41, %f56, %f62, %f41;\n",
    "    mul.f32 %f42, %f42, %f63; fma.rn.f32 %f42, %f57, %f62, %f42;\n",
    "L_STORE_HIST:\n",
    "    mul.wide.u32 %rd4, %r18, 16;\n",
    "    ld.param.u64 %rd6, [p_hr_next];\n",
    "    add.u64 %rd6, %rd6, %rd4;\n",
    "    mov.f32 %f17, 1.0;\n",
    "    st.global.v4.f32 [%rd6], {%f40, %f41, %f42, %f17};\n",
    // Highlight bloom (from 4-tap mean excess over 0.85) + exposure + warm vignette
    "    ld.param.f32 %f64, [p_bloom];\n",
    "    max.f32 %f65, %f43, %f44; max.f32 %f65, %f65, %f45;\n",
    "    sub.f32 %f65, %f65, 0.85; max.f32 %f65, %f65, 0.0; mul.f32 %f65, %f65, %f64; mul.f32 %f65, %f65, 0.42;\n",
    "    fma.rn.f32 %f40, %f43, %f65, %f40;\n",
    "    fma.rn.f32 %f41, %f44, %f65, %f41;\n",
    "    fma.rn.f32 %f42, %f45, %f65, %f42;\n",
    "    sub.f32 %f66, %f2, 0.5; sub.f32 %f67, %f3, 0.5;\n",
    "    mul.f32 %f66, %f66, %f66; fma.rn.f32 %f66, %f67, %f67, %f66;\n",
    "    fma.rn.f32 %f66, %f66, -0.34, 1.0; max.f32 %f66, %f66, 0.65;\n",
    "    ld.param.f32 %f68, [p_exposure];\n",
    "    mul.f32 %f68, %f68, %f66;\n",
    "    mul.f32 %f40, %f40, %f68; max.f32 %f40, %f40, 0.0;\n",
    "    mul.f32 %f41, %f41, %f68; max.f32 %f41, %f41, 0.0;\n",
    "    mul.f32 %f42, %f42, %f68; max.f32 %f42, %f42, 0.0;\n",
    // Exact AgX inset matrix + Hyper-Focal asinh rolloff + AgX outset
    "    mul.f32 %f69, %f40, 0.842479; fma.rn.f32 %f69, %f41, 0.078433, %f69; fma.rn.f32 %f69, %f42, 0.079223, %f69;\n",
    "    mul.f32 %f70, %f40, 0.042328; fma.rn.f32 %f70, %f41, 0.878468, %f70; fma.rn.f32 %f70, %f42, 0.079166, %f70;\n",
    "    mul.f32 %f71, %f40, 0.042375; fma.rn.f32 %f71, %f41, 0.078433, %f71; fma.rn.f32 %f71, %f42, 0.879143, %f71;\n",
    "    ld.param.f32 %f72, [p_focus]; max.f32 %f72, %f72, 0.4; min.f32 %f72, %f72, 3.5;\n",
    "    mul.f32 %f73, %f72, 4.0; fma.rn.f32 %f74, %f73, %f73, 1.0; sqrt.rn.f32 %f74, %f74; add.f32 %f74, %f74, %f73;\n",
    "    lg2.approx.f32 %f74, %f74; mul.f32 %f74, %f74, 0.69314718; div.rn.f32 %f74, 1.0, %f74;\n", // inv_norm
    "    mul.f32 %f75, %f69, %f72; fma.rn.f32 %f76, %f75, %f75, 1.0; sqrt.rn.f32 %f76, %f76; add.f32 %f76, %f76, %f75;\n",
    "    lg2.approx.f32 %f76, %f76; mul.f32 %f69, %f76, 0.69314718; mul.f32 %f69, %f69, %f74; max.f32 %f69, %f69, 0.0; min.f32 %f69, %f69, 1.0;\n",
    "    mul.f32 %f75, %f70, %f72; fma.rn.f32 %f76, %f75, %f75, 1.0; sqrt.rn.f32 %f76, %f76; add.f32 %f76, %f76, %f75;\n",
    "    lg2.approx.f32 %f76, %f76; mul.f32 %f70, %f76, 0.69314718; mul.f32 %f70, %f70, %f74; max.f32 %f70, %f70, 0.0; min.f32 %f70, %f70, 1.0;\n",
    "    mul.f32 %f75, %f71, %f72; fma.rn.f32 %f76, %f75, %f75, 1.0; sqrt.rn.f32 %f76, %f76; add.f32 %f76, %f76, %f75;\n",
    "    lg2.approx.f32 %f76, %f76; mul.f32 %f71, %f76, 0.69314718; mul.f32 %f71, %f71, %f74; max.f32 %f71, %f71, 0.0; min.f32 %f71, %f71, 1.0;\n",
    "    mul.f32 %f40, %f69, 1.196879; fma.rn.f32 %f40, %f70, -0.098021, %f40; fma.rn.f32 %f40, %f71, -0.099030, %f40;\n",
    "    mul.f32 %f41, %f69, -0.052897; fma.rn.f32 %f41, %f70, 1.151903, %f41; fma.rn.f32 %f41, %f71, -0.098961, %f41;\n",
    "    mul.f32 %f42, %f69, -0.052972; fma.rn.f32 %f42, %f70, -0.098043, %f42; fma.rn.f32 %f42, %f71, 1.151074, %f42;\n",
    "    max.f32 %f40, %f40, 0.0; min.f32 %f40, %f40, 1.0;\n",
    "    max.f32 %f41, %f41, 0.0; min.f32 %f41, %f41, 1.0;\n",
    "    max.f32 %f42, %f42, 0.0; min.f32 %f42, %f42, 1.0;\n",
    // Gamma 1/2.2
    "    max.f32 %f40, %f40, 0.00001; lg2.approx.f32 %f40, %f40; mul.f32 %f40, %f40, 0.45454545; ex2.approx.f32 %f40, %f40;\n",
    "    max.f32 %f41, %f41, 0.00001; lg2.approx.f32 %f41, %f41; mul.f32 %f41, %f41, 0.45454545; ex2.approx.f32 %f41, %f41;\n",
    "    max.f32 %f42, %f42, 0.00001; lg2.approx.f32 %f42, %f42; mul.f32 %f42, %f42, 0.45454545; ex2.approx.f32 %f42, %f42;\n",
    "    mul.f32 %f40, %f40, 255.0; mul.f32 %f41, %f41, 255.0; mul.f32 %f42, %f42, 255.0;\n",
    // Optional GPU HUD alpha composite
    "    ld.param.u32 %r20, [p_has_hud];\n",
    "    setp.ne.u32 %p4, %r20, 0;\n",
    "    @!%p4 bra L_PACK;\n",
    "    mul.wide.u32 %rd7, %r18, 4;\n",
    "    ld.param.u64 %rd8, [p_hud_rgba];\n",
    "    add.u64 %rd8, %rd8, %rd7;\n",
    "    ld.global.nc.u32 %r21, [%rd8];\n",
    "    shr.u32 %r22, %r21, 24;\n",
    "    setp.eq.u32 %p5, %r22, 0;\n",
    "    @%p5 bra L_PACK;\n",
    "    cvt.rn.f32.u32 %f77, %r22; mul.f32 %f77, %f77, 0.0039215686;\n", // alpha
    "    sub.f32 %f78, 1.0, %f77;\n",
    "    and.b32 %r23, %r21, 255; cvt.rn.f32.u32 %f79, %r23; mul.f32 %f40, %f40, %f78; fma.rn.f32 %f40, %f79, %f77, %f40;\n",
    "    shr.u32 %r23, %r21, 8; and.b32 %r23, %r23, 255; cvt.rn.f32.u32 %f79, %r23; mul.f32 %f41, %f41, %f78; fma.rn.f32 %f41, %f79, %f77, %f41;\n",
    "    shr.u32 %r23, %r21, 16; and.b32 %r23, %r23, 255; cvt.rn.f32.u32 %f79, %r23; mul.f32 %f42, %f42, %f78; fma.rn.f32 %f42, %f79, %f77, %f42;\n",
    "L_PACK:\n",
    "    max.f32 %f40, %f40, 0.0; min.f32 %f40, %f40, 255.0; cvt.rni.u32.f32 %r24, %f40;\n",
    "    max.f32 %f41, %f41, 0.0; min.f32 %f41, %f41, 255.0; cvt.rni.u32.f32 %r25, %f41;\n",
    "    max.f32 %f42, %f42, 0.0; min.f32 %f42, %f42, 255.0; cvt.rni.u32.f32 %r26, %f42;\n",
    "    shl.b32 %r25, %r25, 8; shl.b32 %r26, %r26, 16;\n",
    "    or.b32 %r27, %r24, %r25; or.b32 %r27, %r27, %r26; or.b32 %r27, %r27, 0xFF000000;\n",
    "    mul.wide.u32 %rd7, %r18, 4;\n",
    "    ld.param.u64 %rd9, [p_out_rgba];\n",
    "    add.u64 %rd9, %rd9, %rd7;\n",
    "    st.global.u32 [%rd9], %r27;\n",
    "L_EXIT:\n",
    "    ret;\n",
    "}\n\0"
);

/// Exact CPU reference matching `hf_lady_tsr_agx_2x_kernel`.
#[allow(clippy::too_many_arguments)]
pub fn lady_tsr_agx_cpu_ref(
    lr_hdr: &[[f32; 4]],
    lr_z: &[f32],
    hr_hist: Option<&[[f32; 4]]>,
    hr_next: &mut [[f32; 4]],
    hud_rgba: Option<&[u8]>,
    lr_w: usize,
    lr_h: usize,
    hr_w: usize,
    hr_h: usize,
    exposure: f32,
    focus: f32,
    bloom: f32,
    cas: f32,
    out_rgba8: &mut [u8],
) {
    if lr_w == 0 || lr_h == 0 || hr_w == 0 || hr_h == 0 {
        return;
    }
    let mw = (lr_w - 1) as f32;
    let mh = (lr_h - 1) as f32;
    let inv_hr_w = 1.0 / (hr_w as f32);
    let inv_hr_h = 1.0 / (hr_h as f32);
    for hy in 0..hr_h {
        let v = (hy as f32 + 0.5) * inv_hr_h;
        let fy = (v * (lr_h as f32) - 0.5).clamp(0.0, mh);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(lr_h - 1);
        let ty = fy - (y0 as f32);
        let yc = (fy.round() as usize).min(lr_h - 1);
        for hx in 0..hr_w {
            let u = (hx as f32 + 0.5) * inv_hr_w;
            let fx = (u * (lr_w as f32) - 0.5).clamp(0.0, mw);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(lr_w - 1);
            let tx = fx - (x0 as f32);
            let xc = (fx.round() as usize).min(lr_w - 1);

            let i00 = y0 * lr_w + x0;
            let i10 = y0 * lr_w + x1;
            let i01 = y1 * lr_w + x0;
            let i11 = y1 * lr_w + x1;
            let zc = lr_z[yc * lr_w + xc].max(0.05);

            let c00 = lr_hdr[i00];
            let c10 = lr_hdr[i10];
            let c01 = lr_hdr[i01];
            let c11 = lr_hdr[i11];
            let w00 = ((1.0 - tx) * (1.0 - ty)) / (1.0 + 18.0 * (lr_z[i00] - zc).abs() / zc);
            let w10 = (tx * (1.0 - ty)) / (1.0 + 18.0 * (lr_z[i10] - zc).abs() / zc);
            let w01 = ((1.0 - tx) * ty) / (1.0 + 18.0 * (lr_z[i01] - zc).abs() / zc);
            let w11 = (tx * ty) / (1.0 + 18.0 * (lr_z[i11] - zc).abs() / zc);
            let inv_ws = 1.0 / (w00 + w10 + w01 + w11).max(1e-4);

            let mut rgb = [0.0_f32; 3];
            let mut mean = [0.0_f32; 3];
            for ch in 0..3 {
                let bil = (c00[ch] * w00 + c10[ch] * w10 + c01[ch] * w01 + c11[ch] * w11) * inv_ws;
                let mu = 0.25 * (c00[ch] + c10[ch] + c01[ch] + c11[ch]);
                let lmin = c00[ch].min(c10[ch]).min(c01[ch].min(c11[ch]));
                let lmax = c00[ch].max(c10[ch]).max(c01[ch].max(c11[ch]));
                mean[ch] = mu;
                rgb[ch] = (bil + cas * (bil - mu)).clamp(lmin, lmax);
            }

            let hidx = hy * hr_w + hx;
            if let Some(hist) = hr_hist {
                let hp = hist[hidx];
                let mut cl = [0.0_f32; 3];
                let mut max_d = 0.0_f32;
                for ch in 0..3 {
                    let lmin = c00[ch].min(c10[ch]).min(c01[ch].min(c11[ch])) * 0.90;
                    let lmax = c00[ch].max(c10[ch]).max(c01[ch].max(c11[ch])) * 1.12;
                    cl[ch] = hp[ch].clamp(lmin, lmax);
                    max_d = max_d.max((cl[ch] - rgb[ch]).abs());
                }
                let hw = if max_d < 0.045 { 0.58 } else { 0.22 };
                for ch in 0..3 {
                    rgb[ch] = rgb[ch] * (1.0 - hw) + cl[ch] * hw;
                }
            }
            hr_next[hidx] = [rgb[0], rgb[1], rgb[2], 1.0];

            let max_m = mean[0].max(mean[1]).max(mean[2]);
            let bl = (max_m - 0.85).max(0.0) * bloom * 0.42;
            let dx = u - 0.5;
            let dy = v - 0.5;
            let vig = (1.0 - (dx * dx + dy * dy) * 0.34).max(0.65);
            let exp_v = exposure * vig;
            let hdr_in = [
                ((rgb[0] + mean[0] * bl) * exp_v).max(0.0),
                ((rgb[1] + mean[1] * bl) * exp_v).max(0.0),
                ((rgb[2] + mean[2] * bl) * exp_v).max(0.0),
            ];
            let agx = tonemap_agx_asinh(hdr_in, focus);
            let mut r = agx[0].max(1e-5).powf(1.0 / 2.2) * 255.0;
            let mut g = agx[1].max(1e-5).powf(1.0 / 2.2) * 255.0;
            let mut b = agx[2].max(1e-5).powf(1.0 / 2.2) * 255.0;
            let o = hidx * 4;
            if let Some(hud) = hud_rgba {
                let a8 = hud[o + 3];
                if a8 > 0 {
                    let a = (a8 as f32) / 255.0;
                    let ia = 1.0 - a;
                    r = r * ia + (hud[o] as f32) * a;
                    g = g * ia + (hud[o + 1] as f32) * a;
                    b = b * ia + (hud[o + 2] as f32) * a;
                }
            }
            out_rgba8[o] = r.clamp(0.0, 255.0).round() as u8;
            out_rgba8[o + 1] = g.clamp(0.0, 255.0).round() as u8;
            out_rgba8[o + 2] = b.clamp(0.0, 255.0).round() as u8;
            out_rgba8[o + 3] = 255;
        }
    }
}

pub struct LadyCudaTsrPipeline {
    rt: Option<CudaMiniRuntime>,
    module: usize,
    func: usize,
    lr_cap: usize,
    hr_cap: usize,
    hr_w: usize,
    hr_h: usize,
    d_lr_hdr: u64,
    d_lr_z: u64,
    d_hist_a: u64,
    d_hist_b: u64,
    d_out: u64,
    d_hud: u64,
    cpu_hist_a: Vec<[f32; 4]>,
    cpu_hist_b: Vec<[f32; 4]>,
    prev_luma: Vec<f32>,
    has_hist: bool,
    ping: bool,
    frame_idx: u32,
    vrs_cache: (f32, usize, usize, usize),
    rls: RlsLinUcb<8>,
    pub last_stats: LadyTsrStats,
}

impl LadyCudaTsrPipeline {
    pub fn new(lr_w: usize, lr_h: usize, hr_w: usize, hr_h: usize) -> Self {
        let mut s = Self {
            rt: None,
            module: 0,
            func: 0,
            lr_cap: 0,
            hr_cap: 0,
            hr_w,
            hr_h,
            d_lr_hdr: 0,
            d_lr_z: 0,
            d_hist_a: 0,
            d_hist_b: 0,
            d_out: 0,
            d_hud: 0,
            cpu_hist_a: Vec::new(),
            cpu_hist_b: Vec::new(),
            prev_luma: Vec::new(),
            has_hist: false,
            ping: false,
            frame_idx: 0,
            vrs_cache: (0.0, 0, 0, 0),
            rls: RlsLinUcb::new([0.0; 8], 0.35, 1.0, 0.96),
            last_stats: LadyTsrStats::default(),
        };
        if let Ok(rt) = CudaMiniRuntime::new() {
            if let Ok(m) = rt.load_ptx_module(HF_LADY_TSR_AGX_PTX.as_bytes()) {
                if let Ok(f) = rt.get_fn(m, b"hf_lady_tsr_agx_2x_kernel\0") {
                    s.rt = Some(rt);
                    s.module = m;
                    s.func = f;
                } else {
                    rt.unload_module(m);
                }
            }
        }
        s.ensure_capacity(lr_w * lr_h, hr_w, hr_h);
        s
    }

    pub fn cuda_active(&self) -> bool {
        self.rt.is_some() && self.func != 0
    }

    pub fn reset_history(&mut self) {
        self.has_hist = false;
        self.frame_idx = 0;
        self.prev_luma.clear();
    }

    fn free_device_buffers(&mut self) {
        if let Some(rt) = self.rt.as_ref() {
            for ptr in [self.d_lr_hdr, self.d_lr_z, self.d_hist_a, self.d_hist_b, self.d_out, self.d_hud] {
                rt.free(ptr);
            }
        }
        self.d_lr_hdr = 0;
        self.d_lr_z = 0;
        self.d_hist_a = 0;
        self.d_hist_b = 0;
        self.d_out = 0;
        self.d_hud = 0;
    }

    fn ensure_capacity(&mut self, lr_n: usize, hr_w: usize, hr_h: usize) {
        let hr_n = hr_w * hr_h;
        if hr_w != self.hr_w || hr_h != self.hr_h {
            self.has_hist = false;
            self.hr_w = hr_w;
            self.hr_h = hr_h;
        }
        if lr_n <= self.lr_cap && hr_n <= self.hr_cap {
            return;
        }
        let new_lr = lr_n.max(self.lr_cap).max(64);
        let new_hr = hr_n.max(self.hr_cap).max(64);
        self.free_device_buffers();
        let mut alloc_failed = false;
        if let Some(rt) = self.rt.as_ref() {
            let ok = (|| -> Result<(), String> {
                self.d_lr_hdr = rt.alloc_u64(new_lr * 16)?;
                self.d_lr_z = rt.alloc_u64(new_lr * 4)?;
                self.d_hist_a = rt.alloc_u64(new_hr * 16)?;
                self.d_hist_b = rt.alloc_u64(new_hr * 16)?;
                self.d_out = rt.alloc_u64(new_hr * 4)?;
                self.d_hud = rt.alloc_u64(new_hr * 4)?;
                Ok(())
            })();
            if ok.is_err() {
                alloc_failed = true;
            }
        }
        if alloc_failed {
            self.free_device_buffers();
            if let Some(rt) = self.rt.take() {
                if self.module != 0 {
                    rt.unload_module(self.module);
                    self.module = 0;
                    self.func = 0;
                }
            }
        }
        self.cpu_hist_a.resize(new_hr, [0.0; 4]);
        self.cpu_hist_b.resize(new_hr, [0.0; 4]);
        self.lr_cap = new_lr;
        self.hr_cap = new_hr;
        self.has_hist = false;
    }

    fn update_vrs_telemetry(&mut self, lr_hdr: &[[f32; 4]], lr_w: usize, lr_h: usize) {
        if (self.frame_idx & 3) != 0 && self.vrs_cache.1 + self.vrs_cache.2 + self.vrs_cache.3 > 0 {
            return;
        }
        let vw = (lr_w / 2).max(16);
        let vh = (lr_h / 2).max(16);
        let n = vw * vh;
        let mut luma = vec![0.0_f32; n];
        let mut mot = vec![0.0_f32; n];
        for y in 0..vh {
            let sy = (y * lr_h) / vh;
            for x in 0..vw {
                let sx = (x * lr_w) / vw;
                let p = lr_hdr[sy * lr_w + sx];
                let l = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).clamp(0.0, 2.0);
                let idx = y * vw + x;
                luma[idx] = l;
                if self.prev_luma.len() == n {
                    mot[idx] = (l - self.prev_luma[idx]).abs();
                }
            }
        }
        self.prev_luma = luma.clone();
        let vm = build_baltrit_vrs_rate_map(&luma, &mot, vw, vh);
        self.vrs_cache = (vm.alu_savings_pct, vm.rate_1x1, vm.rate_2x2, vm.rate_4x4);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve_frame(
        &mut self,
        lr_hdr: &[[f32; 4]],
        lr_z: &[f32],
        lr_w: usize,
        lr_h: usize,
        hud_rgba: Option<&[u8]>,
        exposure: f32,
        focus: f32,
        bloom: f32,
        cas: f32,
        out_rgba8: &mut [u8],
    ) -> LadyTsrStats {
        let t_all = Instant::now();
        let hr_w = self.hr_w;
        let hr_h = self.hr_h;
        let hr_n = hr_w * hr_h;
        let lr_n = lr_w * lr_h;
        self.ensure_capacity(lr_n, hr_w, hr_h);
        if lr_hdr.len() < lr_n || lr_z.len() < lr_n || out_rgba8.len() < hr_n * 4 {
            return self.last_stats;
        }
        self.update_vrs_telemetry(lr_hdr, lr_w, lr_h);

        let (hist_in_d, hist_out_d) = if self.ping {
            (self.d_hist_b, self.d_hist_a)
        } else {
            (self.d_hist_a, self.d_hist_b)
        };
        let mut cuda_ok = false;
        let mut gpu_ms = 0.0_f32;

        if let Some(rt) = self.rt.as_ref() {
            if self.func != 0 && self.d_out != 0 {
                let run = (|| -> Result<f32, String> {
                    rt.htod_slice(self.d_lr_hdr, &lr_hdr[..lr_n])?;
                    rt.htod_slice(self.d_lr_z, &lr_z[..lr_n])?;
                    let has_hud = if let Some(hbuf) = hud_rgba {
                        if hbuf.len() >= hr_n * 4 {
                            rt.htod_slice(self.d_hud, &hbuf[..hr_n * 4])?;
                            1u32
                        } else {
                            0u32
                        }
                    } else {
                        0u32
                    };
                    let mut p_lr = self.d_lr_hdr;
                    let mut p_lz = self.d_lr_z;
                    let mut p_hi = hist_in_d;
                    let mut p_ho = hist_out_d;
                    let mut p_out = self.d_out;
                    let mut p_hud = self.d_hud;
                    let mut p_lw = lr_w as u32;
                    let mut p_lh = lr_h as u32;
                    let mut p_hw = hr_w as u32;
                    let mut p_hh = hr_h as u32;
                    let mut p_has_h = u32::from(self.has_hist);
                    let mut p_has_hud = has_hud;
                    let mut p_exp = exposure;
                    let mut p_foc = focus;
                    let mut p_blm = bloom;
                    let mut p_cas = cas;
                    let mut params: [*mut c_void; 16] = [
                        &mut p_lr as *mut u64 as *mut c_void,
                        &mut p_lz as *mut u64 as *mut c_void,
                        &mut p_hi as *mut u64 as *mut c_void,
                        &mut p_ho as *mut u64 as *mut c_void,
                        &mut p_out as *mut u64 as *mut c_void,
                        &mut p_hud as *mut u64 as *mut c_void,
                        &mut p_lw as *mut u32 as *mut c_void,
                        &mut p_lh as *mut u32 as *mut c_void,
                        &mut p_hw as *mut u32 as *mut c_void,
                        &mut p_hh as *mut u32 as *mut c_void,
                        &mut p_has_h as *mut u32 as *mut c_void,
                        &mut p_has_hud as *mut u32 as *mut c_void,
                        &mut p_exp as *mut f32 as *mut c_void,
                        &mut p_foc as *mut f32 as *mut c_void,
                        &mut p_blm as *mut f32 as *mut c_void,
                        &mut p_cas as *mut f32 as *mut c_void,
                    ];
                    let grid = [((hr_w as u32) + 15) / 16, ((hr_h as u32) + 15) / 16, 1];
                    let tg = Instant::now();
                    // SAFETY: All device pointers are allocated for lr_n/hr_n and match PTX param layout.
                    unsafe {
                        rt.launch_kernel(self.func, grid, [16, 16, 1], 0, &mut params)?;
                    }
                    rt.sync()?;
                    let ms = tg.elapsed().as_secs_f32() * 1000.0;
                    rt.dtoh_slice(&mut out_rgba8[..hr_n * 4], self.d_out)?;
                    Ok(ms)
                })();
                if let Ok(ms) = run {
                    cuda_ok = true;
                    gpu_ms = ms;
                }
            }
        }

        if !cuda_ok {
            if self.ping {
                let hist_in = if self.has_hist { Some(&self.cpu_hist_b[..hr_n]) } else { None };
                lady_tsr_agx_cpu_ref(
                    lr_hdr, lr_z, hist_in, &mut self.cpu_hist_a[..hr_n], hud_rgba,
                    lr_w, lr_h, hr_w, hr_h, exposure, focus, bloom, cas, out_rgba8,
                );
            } else {
                let hist_in = if self.has_hist { Some(&self.cpu_hist_a[..hr_n]) } else { None };
                lady_tsr_agx_cpu_ref(
                    lr_hdr, lr_z, hist_in, &mut self.cpu_hist_b[..hr_n], hud_rgba,
                    lr_w, lr_h, hr_w, hr_h, exposure, focus, bloom, cas, out_rgba8,
                );
            }
        }

        self.has_hist = true;
        self.ping = !self.ping;
        self.frame_idx = self.frame_idx.wrapping_add(1);
        let tot_ms = t_all.elapsed().as_secs_f32() * 1000.0;
        let ctx = [
            1.0_f64,
            (tot_ms as f64) / 16.67,
            (self.vrs_cache.0 as f64) / 100.0,
            if cuda_ok { 1.0 } else { 0.0 },
            (lr_w as f64) / (hr_w.max(1) as f64),
            exposure as f64,
            bloom as f64,
            cas as f64,
        ];
        let _ = self.rls.update_sherman_morrison(&ctx, (1.0 - (tot_ms / 16.67).min(1.0)) as f64);
        self.last_stats = LadyTsrStats {
            cuda_active: cuda_ok,
            gpu_ms,
            total_upscale_ms: tot_ms,
            vrs_save_pct: self.vrs_cache.0,
            vrs_1x1: self.vrs_cache.1,
            vrs_2x2: self.vrs_cache.2,
            vrs_4x4: self.vrs_cache.3,
            parity_max_u8: self.last_stats.parity_max_u8,
            frame_idx: self.frame_idx,
            rls_predicted_ms: tot_ms,
        };
        self.last_stats
    }
}

impl Drop for LadyCudaTsrPipeline {
    fn drop(&mut self) {
        self.free_device_buffers();
        if let Some(rt) = self.rt.take() {
            if self.module != 0 {
                rt.unload_module(self.module);
                self.module = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lady_cuda_tsr_2x_parity_and_vrs_pass() {
        let (lw, lh) = (160usize, 90usize);
        let (hw, hh) = (lw * 2, lh * 2);
        let mut hdr = vec![[0.2_f32, 0.14, 0.18, 1.0]; lw * lh];
        let mut z = vec![4.0_f32; lw * lh];
        for y in 0..lh {
            for x in 0..lw {
                let i = y * lw + x;
                if x > 50 && x < 110 && y > 18 && y < 74 {
                    let stripe = ((x ^ y) & 3) as f32 * 0.25;
                    hdr[i] = [0.65 + stripe, 0.12 + 0.18 * stripe, 0.22 + 0.2 * stripe, 1.0];
                    z[i] = 2.6;
                } else if x < 16 || x > 144 {
                    hdr[i] = [1.4, 0.95, 0.45, 1.0];
                    z[i] = 3.2;
                }
            }
        }
        let mut gpu_out = vec![0u8; hw * hh * 4];
        let mut cpu_out = vec![0u8; hw * hh * 4];
        let mut cpu_hist = vec![[0.0_f32; 4]; hw * hh];

        let mut pipe = LadyCudaTsrPipeline::new(lw, lh, hw, hh);
        let st = pipe.resolve_frame(&hdr, &z, lw, lh, None, 1.06, 1.32, 0.22, 0.26, &mut gpu_out);
        #[cfg(windows)]
        assert!(st.cuda_active, "Expected live CUDA TSR kernel on Windows RTX 4050");
        assert!(st.vrs_save_pct > 10.0, "vrs_save_pct={}", st.vrs_save_pct);

        lady_tsr_agx_cpu_ref(
            &hdr, &z, None, &mut cpu_hist, None, lw, lh, hw, hh, 1.06, 1.32, 0.22, 0.26, &mut cpu_out,
        );
        let mut max_d = 0u8;
        for i in 0..cpu_out.len() {
            max_d = max_d.max(cpu_out[i].abs_diff(gpu_out[i]));
        }
        assert!(max_d <= 1, "CUDA TSR vs CPU ref max_diff={}", max_d);
        assert!(gpu_out.iter().any(|&b| b > 0 && b < 255));
    }
}
