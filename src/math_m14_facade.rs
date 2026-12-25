//! Acyclic Layer-1 Facade over Stages M1-M4 math, algebra, geometry, e-graph,
//! Pseudo-Boolean/LRAT SAT, and numerical linear algebra modules (`fan_out = 10`, `cycles = 0`).

pub use crate::deep_egraph;
pub use crate::deep_egraph_opt;
pub use crate::hf_aaa_render_ultra;
pub use crate::hf_algebra_core;
pub use crate::hf_fg_ultra;
pub use crate::hf_hypertsr_v2;
pub use crate::hf_linalg_ext;
pub use crate::hf_pga3d;
pub use crate::hf_rt_ultra;
pub use crate::sat_maxsat_ext;

/// Runs live self-proof checks across Stages M1-M4 for `U:deep(proof)` Gate 12.
pub fn verify_m14_math_stack() -> bool {
    // M1: Barrett u32 div-free + Goldilocks NTT convolution + GF(2^8) Reed-Solomon MDS recovery
    let (bq, br) = hf_algebra_core::BarrettDivU32::new(13).div_rem(98_765);
    let m1_barrett = bq == 98_765 / 13 && br == 98_765 % 13;
    let conv = hf_algebra_core::ntt_convolve_u64(&[1, 2, 3], &[4, 5]);
    let m1_ntt = conv.len() >= 4 && conv[0] == 4 && conv[1] == 13 && conv[2] == 22 && conv[3] == 15;
    let d0 = vec![10u8, 20, 30, 40];
    let d1 = vec![50u8, 60, 70, 80];
    let par = hf_algebra_core::rs_encode_parity_shards(&[d0.as_slice(), d1.as_slice()], 2);
    let mut rec = vec![None, Some(d1.clone()), Some(par[0].clone()), Some(par[1].clone())];
    let m1_rs = hf_algebra_core::rs_recover_shards(&mut rec, 2).is_ok()
        && rec[0].as_deref() == Some(d0.as_slice());

    // M2: PGA3D Motor reverse roundtrip + branch-free parabolic ProjConic2D residual
    let motor = hf_pga3d::PgaMotor3D::from_axis_angle_trans([0.0, 1.0, 0.0], 0.7, [1.5, -0.5, 2.0]);
    let pt = [0.25_f32, 1.25, -0.75];
    let rt = motor.reverse().transform_point(motor.transform_point(pt));
    let m2_pga = (rt[0] - pt[0]).abs() < 1e-4 && (rt[1] - pt[1]).abs() < 1e-4 && (rt[2] - pt[2]).abs() < 1e-4;
    let q = hf_pga3d::ProjConic2D::from_focal_ecc(1.5, 1.0);
    let (s, c) = 0.6_f32.sin_cos();
    let r = 1.5 / (1.0 + c);
    let m2_conic = q.eval(r * c, r * s).abs() < 1e-4;

    // M3: Certified Schwartz-Zippel Fp E-Graph verifier + linear-time LRAT verifier
    let m3_eg = match (
        deep_egraph::eg_parse_expr("a * x + b * x"),
        deep_egraph::eg_parse_expr("(a + b) * x"),
    ) {
        (Ok(ea), Ok(eb)) => deep_egraph_opt::eg_verify_certified(&ea, &eb).1,
        _ => false,
    };
    let lrat_init = vec![vec![1, 2], vec![-1], vec![-2]];
    let lrat_steps = vec![
        sat_maxsat_ext::LratStep::Add { id: 4, clause: vec![2], hints: vec![2, 1] },
        sat_maxsat_ext::LratStep::Add { id: 5, clause: vec![], hints: vec![4, 3] },
    ];
    let m3_lrat = sat_maxsat_ext::hsat_mx_verify_lrat(&lrat_init, &lrat_steps);

    // M4: Mixed-precision f32/f64 iterative-refinement LU (dimensionless O(1) HPL scaled residual)
    let ir = hf_linalg_ext::run_mixed_precision_ir_lu(32, None);
    let m4_ir = ir.passed && ir.scaled_residual < 2.0 && ir.max_err < 1e-10;

    // RT-4, DLSS-4 & GR-2/3/4 self-proofs
    let (_, culled, frej) = hf_rt_ultra::cull_quadric_tiles_affine(
        &[hf_pga3d::ProjQuadric3D::from_sphere([0.2, 0.0, 5.0], 0.9)],
        [0.0, 0.0, 0.0],
        8,
        6,
    );
    let rt4_ok = culled > 0 && frej == 0 && hf_rt_ultra::superopt_rt_bsdf_expr_certified().2;
    let (_, w_gh) = hf_hypertsr_v2::s3_glome_rectify_history_rgb(
        [0.92, 0.12, 0.08],
        [0.05, 0.85, 0.90],
        [0.80, 0.05, 0.05],
        [0.98, 0.20, 0.18],
    );
    let dlss4_ok = w_gh < 0.25 && hf_hypertsr_v2::superopt_catmull_rom_weight_certified().2;
    let rg = hf_aaa_render_ultra::compile_render_graph_aliasing();
    let gr_ok = rg.coloring_conflicts == 0
        && rg.alias_vram_save_pct >= 40.0
        && hf_aaa_render_ultra::verify_rs_gf256_asset_integrity(&[
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        ])
        && hf_aaa_render_ultra::superopt_pbr_ggx_fresnel_certified().2;
    let (fg_lin, fg_curv, _) = hf_fg_ultra::eval_curved_pga_trajectory_vs_linear();
    let fg_tp = hf_fg_ultra::solve_fg_tropical_half_period_pacing(48.0, 144, 1.35);
    let fg_ok = fg_curv < fg_lin
        && fg_tp.jitter_after_ms < fg_tp.jitter_before_ms
        && hf_fg_ultra::superopt_fg_linear_blend_certified().2;

    m1_barrett && m1_ntt && m1_rs && m2_pga && m2_conic && m3_eg && m3_lrat && m4_ir && rt4_ok && dlss4_ok && gr_ok && fg_ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_m14_math_stack_self_proof_passes() {
        assert!(verify_m14_math_stack());
    }
}
