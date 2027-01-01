//! Hyper-Focal T-Spline Particulate Field (`HfParticulateField`), Field Controllers,
//! Helmholtz Divergence-Free Pressure Projection, Vorticity Confinement,
//! and Parallel `O(N)` RK2 Particle Advection Engine.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use crate::ecstatica_core::{
    add3, cross3, dot3, fast_cos, fast_sin, noise3, norm3, smoothstep_f32, sub3, ParallelPool,
    SendSlicePtr,
};
use crate::hyperfocal::{
    hf_asinh_fast_f32, hf_embedded_particulate_weight, tspline_basis_pou_f32_cached, HfFocusCacheF32,
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FieldControllerKind {
    Vortex = 0,
    JetStream = 1,
    Attractor = 2,
    Repulsor = 3,
    WaveGuide = 4,
    CurlTurbulence = 5,
    BoundaryDeflector = 6,
    ConvergingNozzle = 7,
    HairComb = 8,
    FurGroom = 9,
    StrandCurl = 10,
}

#[derive(Clone, Copy, Debug)]
pub struct FieldController {
    pub pos: [f32; 3],
    pub dir: [f32; 3],
    pub radius: f32,
    pub strength: f32,
    pub freq: f32,
    pub density_emit: f32,
    pub ecc: f32,
    pub focus: f32,
    pub kind: FieldControllerKind,
}

impl Default for FieldController {
    fn default() -> Self {
        Self {
            pos: [0.0, 1.0, 0.0],
            dir: [0.0, 1.0, 0.0],
            radius: 4.5,
            strength: 6.0,
            freq: 1.2,
            density_emit: 1.0,
            ecc: 1.22,
            focus: 1.55,
            kind: FieldControllerKind::Vortex,
        }
    }
}

#[inline]
pub fn hf_radial_falloff(r2: f32, rad: f32, ecc: f32, focus: f32) -> f32 {
    let rr = (rad * rad).max(1e-4);
    let u = r2 / rr;
    let ee = ecc.clamp(0.0, 3.0);
    let foc = focus.abs().max(0.20);
    let warp = hf_asinh_fast_f32(u * foc * 0.5) / foc;
    (-warp * (1.0 + 0.18 * ee)).exp()
}

/// Evaluate analytical controller velocity and particulate density contribution at world point `p`.
/// `Vortex` and `CurlTurbulence` are analytically divergence-free (`div(v) == 0`).
#[inline]
pub fn eval_controller_vel_rho(ctrl: &FieldController, p: [f32; 3], time: f32) -> ([f32; 3], f32) {
    let rel = sub3(p, ctrl.pos);
    let rad = ctrl.radius.max(0.15);
    let rad2 = rad * rad;
    let r2 = dot3(rel, rel);

    match ctrl.kind {
        FieldControllerKind::Vortex => {
            let axis = norm3(ctrl.dir);
            let axial = dot3(rel, axis);
            let r_perp = sub3(rel, mul3_v(axis, axial));
            let rp2 = dot3(r_perp, r_perp);
            let axial_env = (-axial * axial / (rad2 * 1.4)).exp();
            let env = axial_env * (1.0 - (-rp2 / rad2).exp()) / (rp2 / rad2 + 0.08);
            let tan = cross3(axis, r_perp);
            let v = mul3_v(tan, (ctrl.strength / rad) * env);
            let rho = ctrl.density_emit * axial_env * (-rp2 / (rad2 * 0.85)).exp();
            (v, rho)
        }
        FieldControllerKind::JetStream => {
            let axis = norm3(ctrl.dir);
            let axial = dot3(rel, axis);
            if axial < -rad * 0.5 {
                return ([0.0, 0.0, 0.0], 0.0);
            }
            let r_perp = sub3(rel, mul3_v(axis, axial));
            let rp2 = dot3(r_perp, r_perp);
            let plume_r2 = rad2 * (0.28 + 0.22 * (axial.max(0.0) / rad));
            let radial_env = (-rp2 / plume_r2.max(1e-4)).exp();
            let ax_env = smoothstep_f32(-rad * 0.45, rad * 0.25, axial)
                * (-axial.max(0.0) / (rad * 2.4)).exp();
            let entrain = radial_env * ax_env;
            let swirl = cross3(axis, r_perp);
            let v = add3(
                mul3_v(axis, ctrl.strength * entrain),
                mul3_v(swirl, (ctrl.strength * 0.22 / rad) * entrain),
            );
            (v, ctrl.density_emit * entrain)
        }
        FieldControllerKind::Attractor => {
            let env = hf_radial_falloff(r2, rad, ctrl.ecc, ctrl.focus);
            let inv_r = 1.0 / (r2 + 0.16).sqrt();
            let v = mul3_v(rel, -ctrl.strength * env * inv_r);
            (v, ctrl.density_emit * env)
        }
        FieldControllerKind::Repulsor => {
            let env = hf_radial_falloff(r2, rad, ctrl.ecc, ctrl.focus);
            let inv_r = 1.0 / (r2 + 0.16).sqrt();
            let v = mul3_v(rel, ctrl.strength * env * inv_r);
            (v, ctrl.density_emit * env * 0.5)
        }
        FieldControllerKind::WaveGuide => {
            let dir = norm3(ctrl.dir);
            let env = hf_radial_falloff(r2, rad * 1.4, ctrl.ecc, ctrl.focus);
            let phase = dot3(rel, dir) * ctrl.freq - time * 2.8;
            let (s, c) = phase.sin_cos();
            let up = [0.0, 1.0, 0.0];
            let v = [
                (dir[0] * c * 0.65 + up[0] * s * 0.55) * ctrl.strength * env,
                (dir[1] * c * 0.65 + up[1] * s * 0.55) * ctrl.strength * env,
                (dir[2] * c * 0.65 + up[2] * s * 0.55) * ctrl.strength * env,
            ];
            (v, ctrl.density_emit * env * (0.5 + 0.5 * c.max(0.0)))
        }
        FieldControllerKind::CurlTurbulence => {
            let r_eff = rad * 1.6;
            let rr = (r_eff * r_eff).max(1e-4);
            let u = r2 / rr;
            let ee = ctrl.ecc.clamp(0.0, 3.0);
            let foc = ctrl.focus.abs().max(0.20);
            let arg = u * foc * 0.5;
            let warp = arg.asinh() / foc;
            let decay = 1.0 + 0.18 * ee;
            let env = (-warp * decay).exp();
            // Exact analytical gradient grad(env) = (2 * d_env/d_r2) * rel
            let d_env_dr2 = -env * decay * 0.5 / (rr * (arg * arg + 1.0).sqrt());
            let gx = 2.0 * d_env_dr2 * rel[0];
            let gy = 2.0 * d_env_dr2 * rel[1];
            let gz = 2.0 * d_env_dr2 * rel[2];

            let k = ctrl.freq.max(0.15);
            let inv_k = 1.0 / k;
            let qx = p[0] * k + time * 0.55;
            let qy = p[1] * k - time * 0.35;
            let qz = p[2] * k + time * 0.45;
            // Divergence-free modulated field v = curl(env * Psi) = env * curl(Psi) + grad(env) x Psi
            let psi_x = (qz.sin() + qy.cos()) * inv_k;
            let psi_y = (qx.sin() + qz.cos()) * inv_k;
            let psi_z = (qy.sin() + qx.cos()) * inv_k;
            let curl_x = qy.cos() + qz.sin();
            let curl_y = qz.cos() + qx.sin();
            let curl_z = qx.cos() + qy.sin();
            let amp = ctrl.strength / k.max(0.2);
            let vx = (env * curl_x + (gy * psi_z - gz * psi_y)) * amp;
            let vy = (env * curl_y + (gz * psi_x - gx * psi_z)) * amp;
            let vz = (env * curl_z + (gx * psi_y - gy * psi_x)) * amp;
            ([vx, vy, vz], ctrl.density_emit * env * 0.45)
        }
        FieldControllerKind::BoundaryDeflector => {
            let n = norm3(ctrl.dir);
            let dn = dot3(rel, n);
            let rp2 = dot3(rel, rel) - dn * dn;
            if rp2 > rad2 * 1.5 || dn.abs() > rad * 0.65 {
                return ([0.0, 0.0, 0.0], 0.0);
            }
            let env = (1.0 - dn.abs() / (rad * 0.65)).clamp(0.0, 1.0)
                * (-rp2 / rad2.max(1e-4)).exp();
            // Smooth C1 push eliminates infinite divergence and chatter across dn = 0.
            let eps = (0.08 * rad).max(0.02);
            let push = dn / (dn.abs() + eps);
            (mul3_v(n, push * ctrl.strength * env), 0.0)
        }
        FieldControllerKind::ConvergingNozzle => {
            let axis = norm3(ctrl.dir);
            let axial = dot3(rel, axis);
            if axial < -rad * 0.35 || axial > rad * 3.2 {
                return ([0.0, 0.0, 0.0], 0.0);
            }
            let r_perp = sub3(rel, mul3_v(axis, axial));
            let rp2 = dot3(r_perp, r_perp);
            let u_ax = (axial / (rad * 2.4).max(0.25)).clamp(0.0, 1.0);
            let pinch = 1.0 - 0.52 * (-((u_ax - 0.22) * 3.8).powi(2)).exp();
            let plume_r2 = (rad2 * (0.24 * pinch + 0.24 * u_ax)).max(1e-4);
            let radial_env = (-rp2 / plume_r2).exp();
            let ax_env = smoothstep_f32(-rad * 0.30, rad * 0.22, axial) * (-axial.max(0.0) / (rad * 2.2)).exp();
            let entrain = radial_env * ax_env;

            // Venturi inward convergence before throat (`axial < 0.45 * rad`), mild expansion downstream
            let suction_coef = if axial < rad * 0.45 {
                -0.48 * (1.0 - axial.max(0.0) / (rad * 0.45).max(0.05))
            } else {
                0.18 * (u_ax - 0.22)
            };
            let mach_wave = 1.0 + 0.28 * ((u_ax * 14.0 - time * 8.0).cos());
            let swirl = cross3(axis, r_perp);
            let v = add3(
                add3(
                    mul3_v(axis, ctrl.strength * entrain * mach_wave),
                    mul3_v(r_perp, (ctrl.strength * suction_coef / rad) * entrain),
                ),
                mul3_v(swirl, (ctrl.strength * (0.34 + 0.16 * u_ax) / rad) * entrain),
            );
            (v, ctrl.density_emit * entrain * (1.15 - 0.30 * u_ax))
        }
        FieldControllerKind::HairComb
        | FieldControllerKind::FurGroom
        | FieldControllerKind::StrandCurl => {
            let (v, rho, _tan, _lin) = eval_controller_fiber(ctrl, p, time);
            (v, rho)
        }
    }
}

/// Evaluate a controller's `(velocity, density, unit_tangent, lineiness)` at world position `p`.
#[inline]
pub fn eval_controller_fiber(ctrl: &FieldController, p: [f32; 3], time: f32) -> ([f32; 3], f32, [f32; 3], f32) {
    let rel = sub3(p, ctrl.pos);
    let r2 = dot3(rel, rel);
    let rad = ctrl.radius.max(0.25);
    let rad2 = rad * rad;
    match ctrl.kind {
        FieldControllerKind::HairComb => {
            if r2 > rad2 * 4.5 {
                return ([0.0, 0.0, 0.0], 0.0, [0.0, -1.0, 0.0], 0.0);
            }
            let r = r2.sqrt().max(1e-4);
            let n = mul3_v(rel, 1.0 / r);
            let env = hf_radial_falloff(r2, rad, ctrl.ecc, ctrl.focus);
            let comb = norm3(ctrl.dir);
            let dot_cn = dot3(comb, n);
            let mut t_proj = sub3(comb, mul3_v(n, dot_cn));
            if dot3(t_proj, t_proj) < 1e-5 {
                let aux = if n[1].abs() < 0.85 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                t_proj = cross3(aux, n);
            }
            let mut tang = norm3(t_proj);
            let droop = sub3([0.0, -0.32, 0.0], mul3_v(n, -0.32 * n[1]));
            let sway = cross3(n, tang);
            let wave = fast_sin(dot3(rel, tang) * (3.2 / rad) + time * 1.4) * 0.09;
            tang = norm3(add3(tang, add3(mul3_v(droop, 0.45), mul3_v(sway, wave))));
            let vel = mul3_v(tang, ctrl.strength * env);
            (vel, ctrl.density_emit * env, tang, (0.94 * env.sqrt()).clamp(0.0, 1.0))
        }
        FieldControllerKind::FurGroom => {
            if r2 > rad2 * 4.5 {
                return ([0.0, 0.0, 0.0], 0.0, norm3(ctrl.dir), 0.0);
            }
            let r = r2.sqrt().max(1e-4);
            let n = mul3_v(rel, 1.0 / r);
            let env = hf_radial_falloff(r2, rad, ctrl.ecc, ctrl.focus);
            let lay = norm3(ctrl.dir);
            let side = norm3(cross3(lay, n));
            let tuft = 0.14 * fast_sin(dot3(rel, side) * (8.5 / rad) + time * 0.9);
            let tang = norm3(add3(
                mul3_v(lay, 0.78),
                add3(mul3_v(n, 0.28 + tuft), mul3_v(side, tuft * 0.45)),
            ));
            let vel = mul3_v(tang, ctrl.strength * env);
            (vel, ctrl.density_emit * env, tang, (0.88 * env.sqrt()).clamp(0.0, 1.0))
        }
        FieldControllerKind::StrandCurl => {
            if r2 > rad2 * 4.5 {
                return ([0.0, 0.0, 0.0], 0.0, norm3(ctrl.dir), 0.0);
            }
            let env = hf_radial_falloff(r2, rad, ctrl.ecc, ctrl.focus);
            let axis = norm3(ctrl.dir);
            let ax = dot3(rel, axis);
            let r_perp = sub3(rel, mul3_v(axis, ax));
            let rp = dot3(r_perp, r_perp).sqrt().max(1e-4);
            let rad_out = mul3_v(r_perp, 1.0 / rp);
            let mut swirl = cross3(axis, rad_out);
            if dot3(swirl, swirl) < 1e-5 {
                let aux = if axis[1].abs() < 0.85 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                swirl = norm3(cross3(aux, axis));
            } else {
                swirl = norm3(swirl);
            }
            let phase = ax * (4.6 / rad) - time * 1.6;
            let tang = norm3(add3(
                mul3_v(axis, 0.66),
                add3(
                    mul3_v(swirl, 0.64 + 0.16 * fast_cos(phase)),
                    mul3_v(rad_out, 0.22 * fast_sin(phase)),
                ),
            ));
            let vel = mul3_v(tang, ctrl.strength * env);
            (vel, ctrl.density_emit * env, tang, (0.95 * env.sqrt()).clamp(0.0, 1.0))
        }
        _ => {
            let (vel, rho) = eval_controller_vel_rho(ctrl, p, time);
            let spd2 = dot3(vel, vel);
            let tan = if spd2 > 1e-6 { norm3(vel) } else { [0.0, 1.0, 0.0] };
            let wake_lin = (spd2.sqrt() / (ctrl.strength.abs().max(1.0) * 1.8)).clamp(0.0, 0.22);
            (vel, rho, tan, wake_lin)
        }
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct HfFiberSample {
    pub grain: f32,
    pub strand_id: f32,
    pub tangent: [f32; 3],
    pub radial_offset: f32,
    pub clump_ao: f32,
    pub lineiness: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct HfFiberPreset {
    pub name: &'static str,
    pub ecc: f32,
    pub focus: f32,
    pub aniso: f32,
    pub lineiness: f32,
    pub grain: f32,
}

/// Verified `sc_top_runs_deep_calc` optimal fiber anisotropy LUT anchors (`7.29x .. 35.15x`,
/// integrating `DEEP_CALC_GOOD_RESULTS` #39-#41 & harvested #56/#62/#69).
pub const HF_FIBER_ANISO_LUT: [HfFiberPreset; 12] = [
    HfFiberPreset {
        name: "FIBER_HYPER_35X",
        ecc: 0.454,
        focus: 1.733,
        aniso: 35.15,
        lineiness: 0.92,
        grain: 0.5023,
    },
    HfFiberPreset {
        name: "FIBER_HYPER_35B",
        ecc: 0.459,
        focus: 1.779,
        aniso: 34.95,
        lineiness: 0.92,
        grain: 0.5037,
    },
    HfFiberPreset {
        name: "FIBER_HYPER_35C",
        ecc: 0.466,
        focus: 1.748,
        aniso: 34.92,
        lineiness: 0.92,
        grain: 0.5053,
    },
    HfFiberPreset {
        name: "FIBER_HYPER_34D",
        ecc: 0.450,
        focus: 1.813,
        aniso: 34.62,
        lineiness: 0.92,
        grain: 0.5017,
    },
    HfFiberPreset {
        name: "FIBER_HYPER_27X",
        ecc: 0.542,
        focus: 1.599,
        aniso: 26.73,
        lineiness: 0.92,
        grain: 0.5232,
    },
    HfFiberPreset {
        name: "FIBER_HYPER_22X",
        ecc: 1.416,
        focus: 2.869,
        aniso: 21.92,
        lineiness: 0.92,
        grain: 0.7413,
    },
    HfFiberPreset {
        name: "FIBER_SILK_ULTRA",
        ecc: 2.197,
        focus: 2.274,
        aniso: 21.20,
        lineiness: 0.91,
        grain: 0.8820,
    },
    HfFiberPreset {
        name: "FIBER_FINE_HAIR",
        ecc: 0.584,
        focus: 2.728,
        aniso: 16.12,
        lineiness: 0.92,
        grain: 0.5372,
    },
    HfFiberPreset {
        name: "FIBER_VELVET_FUR",
        ecc: 1.794,
        focus: 2.456,
        aniso: 13.80,
        lineiness: 0.92,
        grain: 0.8324,
    },
    HfFiberPreset {
        name: "FIBER_COAT_SHEEN",
        ecc: 0.719,
        focus: 1.639,
        aniso: 10.15,
        lineiness: 0.92,
        grain: 0.5663,
    },
    HfFiberPreset {
        name: "FIBER_SOFT_DOWN",
        ecc: 0.988,
        focus: 2.183,
        aniso: 9.39,
        lineiness: 0.92,
        grain: 0.6342,
    },
    HfFiberPreset {
        name: "FIBER_BASE_STRAND",
        ecc: 1.525,
        focus: 1.367,
        aniso: 7.29,
        lineiness: 0.91,
        grain: 0.7606,
    },
];

/// Returns the calibrated `sc_top_runs_deep_calc` fiber preset for a given `lineiness` (`0..1`).
#[inline]
pub fn hf_fiber_preset_by_lineiness(lineiness: f32) -> &'static HfFiberPreset {
    let lin = lineiness.clamp(0.0, 1.0);
    if lin >= 0.95 {
        &HF_FIBER_ANISO_LUT[0]
    } else if lin >= 0.94 {
        &HF_FIBER_ANISO_LUT[1]
    } else if lin >= 0.93 {
        &HF_FIBER_ANISO_LUT[2]
    } else if lin >= 0.92 {
        &HF_FIBER_ANISO_LUT[3]
    } else if lin >= 0.90 {
        &HF_FIBER_ANISO_LUT[4]
    } else if lin >= 0.85 {
        &HF_FIBER_ANISO_LUT[5]
    } else if lin >= 0.78 {
        &HF_FIBER_ANISO_LUT[6]
    } else if lin >= 0.68 {
        &HF_FIBER_ANISO_LUT[7]
    } else if lin >= 0.56 {
        &HF_FIBER_ANISO_LUT[8]
    } else if lin >= 0.42 {
        &HF_FIBER_ANISO_LUT[9]
    } else if lin >= 0.25 {
        &HF_FIBER_ANISO_LUT[10]
    } else {
        &HF_FIBER_ANISO_LUT[11]
    }
}

/// Anisotropic particulate-to-fiber grain estimator controlled by `lineiness` (`0.0` isotropic puff .. `1.0` aligned hair/fur strands).
#[inline]
pub fn eval_particulate_fiber_grain(
    p: [f32; 3],
    tangent: [f32; 3],
    rho: f32,
    lineiness: f32,
    time: f32,
    ecc: f32,
    focus: f32,
    freq: f32,
) -> HfFiberSample {
    let lin = lineiness.clamp(0.0, 1.0);
    let mut t = if dot3(tangent, tangent) > 1e-8 { norm3(tangent) } else { [0.0, 1.0, 0.0] };
    if rho <= 1e-4 {
        return HfFiberSample {
            grain: 0.0,
            strand_id: 0.5,
            tangent: t,
            radial_offset: 0.0,
            clump_ao: 1.0,
            lineiness: lin,
        };
    }
    let preset = hf_fiber_preset_by_lineiness(lin);
    let up = if t[1].abs() < 0.85 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let b1 = norm3(cross3(up, t));
    let b2 = cross3(t, b1);
    let u_along = dot3(p, t) - time * 0.08 * (1.0 - 0.65 * lin);
    let v1 = dot3(p, b1);
    let v2 = dot3(p, b2);
    let f = freq.max(0.25);
    let aniso_gain = (preset.aniso * (1.0 / 35.15)).clamp(0.28, 1.0);
    let f_along = f * (1.0 - (0.82 + 0.08 * aniso_gain) * lin);
    let f_perp = f * (1.0 + (1.35 + 0.45 * aniso_gain) * lin);
    let q = add3(
        mul3_v(t, u_along * f_along),
        add3(mul3_v(b1, v1 * f_perp), mul3_v(b2, v2 * f_perp)),
    );
    let n_clump = noise3([q[0], q[1], q[2]]);
    let n_strand = noise3([q[0] * 1.92 + 2.3, q[1] * 1.92 - 4.1, q[2] * 1.92 + 1.7]);
    let ridge = 0.5 + 0.5 * fast_sin(v1 * f_perp * 2.25 + v2 * f_perp * 1.55 + n_clump * 4.2);
    let foc = focus.abs().max(0.20);
    let hf_rho = (hf_asinh_fast_f32(rho * foc) / hf_asinh_fast_f32(foc).max(1e-4)).clamp(0.0, 1.5);
    let iso_mix = n_clump * 0.62 + n_strand * 0.38;
    let aniso_mix = n_clump * 0.42 + n_strand * 0.34 + ridge * 0.24;
    let mix = iso_mix * (1.0 - lin) + aniso_mix * lin;
    let thresh = 0.32 - 0.12 * ecc.clamp(0.0, 2.35) - 0.08 * lin;
    let raw = (hf_rho * (mix - thresh).max(0.0) * (1.60 + 0.14 * preset.grain)).max(0.0);
    const INV_ASINH_3_6: f32 = 1.0 / 1.9928358;
    let grain = (hf_asinh_fast_f32(raw * 1.35) * INV_ASINH_3_6).clamp(0.0, 1.0);
    let strand_id = (n_strand * 0.68 + ridge * 0.32).clamp(0.0, 1.0);
    let radial_offset = ((ridge * 2.0 - 1.0) * 0.65 + (n_strand * 2.0 - 1.0) * 0.35).clamp(-1.0, 1.0);
    let clump_ao = (0.48 + 0.52 * n_clump).clamp(0.25, 1.0);
    if lin > 0.05 {
        let j1 = (n_strand - 0.5) * 0.08 * lin;
        let j2 = (ridge - 0.5) * 0.05 * lin;
        t = norm3(add3(t, add3(mul3_v(b1, j1), mul3_v(b2, j2))));
    }
    HfFiberSample {
        grain,
        strand_id,
        tangent: t,
        radial_offset,
        clump_ao,
        lineiness: lin,
    }
}

#[inline]
fn mul3_v(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

/// Analytical micro-particulation density estimator modulated by Hyper-Focal `asinh` contrast.
/// Evaluates in `O(1)` inside advected flow coordinates to mimic dense particulate filaments.
#[inline]
pub fn eval_particulate_grain(p: [f32; 3], vel: [f32; 3], rho: f32, time: f32, ecc: f32, focus: f32) -> f32 {
    if rho <= 1e-4 {
        return 0.0;
    }
    let adv_p = [
        p[0] - vel[0] * (time * 0.14),
        p[1] - vel[1] * (time * 0.14),
        p[2] - vel[2] * (time * 0.14),
    ];
    let n0 = noise3([adv_p[0] * 1.85, adv_p[1] * 1.85, adv_p[2] * 1.85]);
    let n1 = noise3([adv_p[0] * 4.2 + 3.1, adv_p[1] * 4.2 - 1.7, adv_p[2] * 4.2 + 5.3]);
    let foc = focus.abs().max(0.20);
    let hf_rho = (hf_asinh_fast_f32(rho * foc) / hf_asinh_fast_f32(foc).max(1e-4)).clamp(0.0, 1.5);
    let filament = (n0 * 0.62 + n1 * 0.38 - (0.34 - 0.12 * ecc.clamp(0.0, 2.0))).clamp(0.0, 1.0);
    (hf_rho * filament * 2.1).clamp(0.0, 1.0)
}

#[derive(Clone, Copy, Default, Debug)]
pub struct HfFieldSample {
    pub vel: [f32; 3],
    pub vorticity: [f32; 3],
    pub density: f32,
    pub particulate_grain: f32,
    pub tangent: [f32; 3],
    pub lineiness: f32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct FieldDiagnostics {
    pub div_before: f32,
    pub div_after: f32,
    pub mean_vorticity: f32,
    pub max_speed: f32,
    pub pou_err: f64,
    pub update_ms: f32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct ParticleStepStats {
    pub count: usize,
    pub active: usize,
    pub max_speed: f32,
    pub cfl: f32,
    pub kinetic_energy: f64,
    pub step_ms: f32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct ParticulateBenchResult {
    pub n_particles: usize,
    pub hf_1t_ms: f32,
    pub hf_nt_ms: f32,
    pub sph_grid_ms: f32,
    pub speedup_mt: f32,
    pub accel_vs_sph: f32,
    pub mparts_per_sec: f32,
    pub div_before: f32,
    pub div_after: f32,
    pub div_reduction_pct: f32,
    pub pou_err: f64,
    pub energy_stable: bool,
}

#[inline]
pub fn tspline_basis_pou_f32(u: f32, ecc: f32, focus: f32) -> [f32; 4] {
    let t = u.clamp(0.0, 1.0);
    let om = 1.0 - t;
    let u2 = t * t;
    let u3 = u2 * t;
    let inv6 = 1.0 / 6.0;
    let b0 = om * om * om * inv6;
    let b1 = (3.0 * u3 - 6.0 * u2 + 4.0) * inv6;
    let b2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * t + 1.0) * inv6;
    let b3 = u3 * inv6;
    let ee = ecc.clamp(0.0, 3.0);
    let foc_w = 1.0 / (1.0 + 0.08 * focus.abs().min(3.0));
    let k0 = 1.0 / (1.0 - ee * 0.28 * foc_w).max(0.20);
    let k1 = 1.12 / (1.0 + ee * 0.26 * foc_w).max(0.20);
    let w0 = b0 * k0;
    let w1 = b1 * k1;
    let w2 = b2 * k1;
    let w3 = b3 * k0;
    let inv = 1.0 / (w0 + w1 + w2 + w3).max(1e-7);
    [w0 * inv, w1 * inv, w2 * inv, w3 * inv]
}

pub struct HfParticulateField {
    pub origin: [f32; 3],
    pub half_ext: [f32; 3],
    pub inv_half_ext: [f32; 3],
    pub grid_scale: [f32; 3],
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub ecc: f32,
    pub focus: f32,
    pub inv_asinh_focus: f32,
    pub hf_cache: HfFocusCacheF32,
    pub knot_x: Vec<f32>,
    pub knot_y: Vec<f32>,
    pub knot_z: Vec<f32>,
    inv_dx: Vec<f32>,
    inv_dy: Vec<f32>,
    inv_dz: Vec<f32>,
    pub vx: Vec<f32>,
    pub vy: Vec<f32>,
    pub vz: Vec<f32>,
    pub rho: Vec<f32>,
    vel_rho: Vec<[f32; 4]>,
    pub curl_x: Vec<f32>,
    pub curl_y: Vec<f32>,
    pub curl_z: Vec<f32>,
    pub tx: Vec<f32>,
    pub ty: Vec<f32>,
    pub tz: Vec<f32>,
    pub lineiness_grid: Vec<f32>,
    div_buf: Vec<f32>,
    phi: Vec<f32>,
}

impl HfParticulateField {
    pub fn new(origin: [f32; 3], half_ext: [f32; 3], nx: usize, ny: usize, nz: usize, ecc: f32, focus: f32) -> Self {
        let nx = nx.max(6);
        let ny = ny.max(4);
        let nz = nz.max(6);
        let foc = focus.abs().max(0.20);
        let asinh_f = foc.asinh().max(1e-5);
        let mut knot_x = vec![0.0_f32; nx];
        let mut knot_y = vec![0.0_f32; ny];
        let mut knot_z = vec![0.0_f32; nz];
        for i in 0..nx {
            let u = (i as f32) / ((nx - 1) as f32);
            let s = ((2.0 * u - 1.0) * asinh_f).sinh() / foc;
            knot_x[i] = s.clamp(-1.0, 1.0) * half_ext[0];
        }
        for j in 0..ny {
            let v = (j as f32) / ((ny - 1) as f32);
            let s = ((2.0 * v - 1.0) * asinh_f).sinh() / foc;
            knot_y[j] = s.clamp(-1.0, 1.0) * half_ext[1];
        }
        for k in 0..nz {
            let w = (k as f32) / ((nz - 1) as f32);
            let s = ((2.0 * w - 1.0) * asinh_f).sinh() / foc;
            knot_z[k] = s.clamp(-1.0, 1.0) * half_ext[2];
        }
        let n_tot = nx * ny * nz;
        let he = [half_ext[0].max(0.5), half_ext[1].max(0.5), half_ext[2].max(0.5)];
        let mk_inv_d = |knots: &[f32]| -> Vec<f32> {
            let m = knots.len();
            let mut inv_d = vec![0.0_f32; m];
            for i in 1..(m - 1) {
                let d = (knots[i + 1] - knots[i - 1]).abs().max(0.05);
                inv_d[i] = 1.0 / d;
            }
            inv_d
        };
        let inv_dx = mk_inv_d(&knot_x);
        let inv_dy = mk_inv_d(&knot_y);
        let inv_dz = mk_inv_d(&knot_z);
        Self {
            origin,
            half_ext: he,
            inv_half_ext: [1.0 / he[0], 1.0 / he[1], 1.0 / he[2]],
            grid_scale: [(nx - 1) as f32, (ny - 1) as f32, (nz - 1) as f32],
            nx,
            ny,
            nz,
            ecc: ecc.clamp(0.0, 3.0),
            focus: foc,
            inv_asinh_focus: 1.0 / asinh_f,
            hf_cache: HfFocusCacheF32::new(ecc, focus, 0.32),
            knot_x,
            knot_y,
            knot_z,
            inv_dx,
            inv_dy,
            inv_dz,
            vx: vec![0.0; n_tot],
            vy: vec![0.0; n_tot],
            vz: vec![0.0; n_tot],
            rho: vec![0.0; n_tot],
            vel_rho: vec![[0.0; 4]; n_tot],
            curl_x: vec![0.0; n_tot],
            curl_y: vec![0.0; n_tot],
            curl_z: vec![0.0; n_tot],
            tx: vec![0.0; n_tot],
            ty: vec![1.0; n_tot],
            tz: vec![0.0; n_tot],
            lineiness_grid: vec![0.0; n_tot],
            div_buf: vec![0.0; n_tot],
            phi: vec![0.0; n_tot],
        }
    }

    #[inline]
    pub fn recenter(&mut self, new_origin: [f32; 3]) {
        let d2 = (new_origin[0] - self.origin[0]).powi(2)
            + (new_origin[1] - self.origin[1]).powi(2)
            + (new_origin[2] - self.origin[2]).powi(2);
        if d2 > 0.0025 {
            // Clear stale grid-local pressure warm-start when the origin shifts.
            self.phi.fill(0.0);
        }
        self.origin = new_origin;
    }

    #[inline]
    pub fn vel_rho_slice(&self) -> &[[f32; 4]] {
        &self.vel_rho
    }

    #[inline]
    pub fn dims(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    #[inline]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.ny + y) * self.nx + x
    }

    #[inline]
    pub fn world_to_hf_uvw(&self, p: [f32; 3]) -> [f32; 3] {
        let foc = self.focus;
        let inv = self.inv_asinh_focus;
        let cx = ((p[0] - self.origin[0]) * self.inv_half_ext[0]).clamp(-1.0, 1.0);
        let cy = ((p[1] - self.origin[1]) * self.inv_half_ext[1]).clamp(-1.0, 1.0);
        let cz = ((p[2] - self.origin[2]) * self.inv_half_ext[2]).clamp(-1.0, 1.0);
        [
            (0.5 + 0.5 * hf_asinh_fast_f32(cx * foc) * inv).clamp(0.0, 1.0),
            (0.5 + 0.5 * hf_asinh_fast_f32(cy * foc) * inv).clamp(0.0, 1.0),
            (0.5 + 0.5 * hf_asinh_fast_f32(cz * foc) * inv).clamp(0.0, 1.0),
        ]
    }

    fn compute_divergence_rms(&mut self) -> f32 {
        let mut sum_sq = 0.0_f64;
        let mut cnt = 0usize;
        let nxy = self.nx * self.ny;
        let nx = self.nx;
        for z in 1..(self.nz - 1) {
            let inv_dz = self.inv_dz[z];
            let z_off = z * nxy;
            for y in 1..(self.ny - 1) {
                let inv_dy = self.inv_dy[y];
                let row = z_off + y * nx;
                for x in 1..(nx - 1) {
                    let id = row + x;
                    let dvx = (self.vx[id + 1] - self.vx[id - 1]) * self.inv_dx[x];
                    let dvy = (self.vy[id + nx] - self.vy[id - nx]) * inv_dy;
                    let dvz = (self.vz[id + nxy] - self.vz[id - nxy]) * inv_dz;
                    let div = dvx + dvy + dvz;
                    self.div_buf[id] = div;
                    sum_sq += (div as f64) * (div as f64);
                    cnt += 1;
                }
            }
        }
        (sum_sq / (cnt.max(1) as f64)).sqrt() as f32
    }

    pub fn update_from_controllers(
        &mut self,
        controllers: &[FieldController],
        time: f32,
        proj_iters: usize,
        vort_eps: f32,
    ) -> FieldDiagnostics {
        let t0 = Instant::now();
        for z in 0..self.nz {
            let wz = self.origin[2] + self.knot_z[z];
            for y in 0..self.ny {
                let wy = self.origin[1] + self.knot_y[y];
                for x in 0..self.nx {
                    let wx = self.origin[0] + self.knot_x[x];
                    let p = [wx, wy, wz];
                    let mut vx = 0.0_f32;
                    let mut vy = 0.0_f32;
                    let mut vz = 0.0_f32;
                    let mut rho = 0.0_f32;
                    let mut tx_acc = 0.0_f32;
                    let mut ty_acc = 0.0_f32;
                    let mut tz_acc = 0.0_f32;
                    let mut lin_acc = 0.0_f32;
                    for c in controllers {
                        let (cv, cr, ct, cl) = eval_controller_fiber(c, p, time);
                        vx += cv[0];
                        vy += cv[1];
                        vz += cv[2];
                        rho += cr;
                        let w = cl.max(0.01) * (cr.abs() + cv[0].abs() + cv[1].abs() + cv[2].abs() + 0.05);
                        tx_acc += ct[0] * w;
                        ty_acc += ct[1] * w;
                        tz_acc += ct[2] * w;
                        lin_acc = lin_acc.max(cl);
                    }
                    let id = self.idx(x, y, z);
                    self.vx[id] = vx;
                    self.vy[id] = vy;
                    self.vz[id] = vz;
                    self.rho[id] = rho;
                    let t_mag2 = tx_acc * tx_acc + ty_acc * ty_acc + tz_acc * tz_acc;
                    let tan = if t_mag2 > 1e-8 {
                        let inv = 1.0 / t_mag2.sqrt();
                        [tx_acc * inv, ty_acc * inv, tz_acc * inv]
                    } else if vx * vx + vy * vy + vz * vz > 1e-8 {
                        norm3([vx, vy, vz])
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    self.tx[id] = tan[0];
                    self.ty[id] = tan[1];
                    self.tz[id] = tan[2];
                    self.lineiness_grid[id] = lin_acc.clamp(0.0, 1.0);
                    // Temporally warm-start pressure potential phi (damped 0.85) instead of zeroing every frame.
                    self.phi[id] *= 0.85;
                }
            }
        }

        let div_before = self.compute_divergence_rms();

        // Vorticity curl & confined eddy preservation BEFORE Helmholtz projection
        // so the resulting velocity field stays divergence-reduced after forcing.
        let mut vort_sum = 0.0_f64;
        let mut vort_cnt = 0usize;
        for z in 1..(self.nz - 1) {
            let dz = (self.knot_z[z + 1] - self.knot_z[z - 1]).abs().max(0.05);
            for y in 1..(self.ny - 1) {
                let dy = (self.knot_y[y + 1] - self.knot_y[y - 1]).abs().max(0.05);
                for x in 1..(self.nx - 1) {
                    let dx = (self.knot_x[x + 1] - self.knot_x[x - 1]).abs().max(0.05);
                    let id = self.idx(x, y, z);
                    let cx = (self.vz[self.idx(x, y + 1, z)] - self.vz[self.idx(x, y - 1, z)]) / dy
                        - (self.vy[self.idx(x, y, z + 1)] - self.vy[self.idx(x, y, z - 1)]) / dz;
                    let cy = (self.vx[self.idx(x, y, z + 1)] - self.vx[self.idx(x, y, z - 1)]) / dz
                        - (self.vz[self.idx(x + 1, y, z)] - self.vz[self.idx(x - 1, y, z)]) / dx;
                    let cz = (self.vy[self.idx(x + 1, y, z)] - self.vy[self.idx(x - 1, y, z)]) / dx
                        - (self.vx[self.idx(x, y + 1, z)] - self.vx[self.idx(x, y - 1, z)]) / dy;
                    self.curl_x[id] = cx;
                    self.curl_y[id] = cy;
                    self.curl_z[id] = cz;
                    vort_sum += ((cx * cx + cy * cy + cz * cz) as f64).sqrt();
                    vort_cnt += 1;
                }
            }
        }

        if vort_eps > 1e-4 && self.nx >= 4 && self.ny >= 4 && self.nz >= 4 {
            for z in 1..(self.nz - 1) {
                let dz = (self.knot_z[z + 1] - self.knot_z[z - 1]).abs().max(0.05);
                for y in 1..(self.ny - 1) {
                    let dy = (self.knot_y[y + 1] - self.knot_y[y - 1]).abs().max(0.05);
                    for x in 1..(self.nx - 1) {
                        let dx = (self.knot_x[x + 1] - self.knot_x[x - 1]).abs().max(0.05);
                        let m_xp = dot3_at(&self.curl_x, &self.curl_y, &self.curl_z, self.idx(x + 1, y, z));
                        let m_xm = dot3_at(&self.curl_x, &self.curl_y, &self.curl_z, self.idx(x - 1, y, z));
                        let m_yp = dot3_at(&self.curl_x, &self.curl_y, &self.curl_z, self.idx(x, y + 1, z));
                        let m_ym = dot3_at(&self.curl_x, &self.curl_y, &self.curl_z, self.idx(x, y - 1, z));
                        let m_zp = dot3_at(&self.curl_x, &self.curl_y, &self.curl_z, self.idx(x, y, z + 1));
                        let m_zm = dot3_at(&self.curl_x, &self.curl_y, &self.curl_z, self.idx(x, y, z - 1));
                        let g = norm3([(m_xp - m_xm) / dx, (m_yp - m_ym) / dy, (m_zp - m_zm) / dz]);
                        let id = self.idx(x, y, z);
                        let f = cross3(g, [self.curl_x[id], self.curl_y[id], self.curl_z[id]]);
                        // Cell-size * reference-dt scaling keeps confinement uniform across stretched knots
                        let h_loc = (dx * dy * dz).cbrt() * 0.5;
                        let s_vc = vort_eps * h_loc * 0.08;
                        self.vx[id] += f[0] * s_vc;
                        self.vy[id] += f[1] * s_vc;
                        self.vz[id] += f[2] * s_vc;
                    }
                }
            }
            let _ = self.compute_divergence_rms();
        }

        // Compact 7-point Red-Black Gauss-Seidel SOR on stretched grid (true race-free coloring,
        // eliminates 8-subgrid ±2 checkerboard nullspace).
        if proj_iters > 0 && self.nx >= 4 && self.ny >= 4 && self.nz >= 4 {
            let omega = 1.42_f32;
            let om1 = 1.0 - omega;
            let nx = self.nx;
            let nxy = self.nx * self.ny;
            for _ in 0..proj_iters {
                for color in 0..2usize {
                    for z in 1..(self.nz - 1) {
                        let dz_p = (self.knot_z[z + 1] - self.knot_z[z]).abs().max(0.025);
                        let dz_m = (self.knot_z[z] - self.knot_z[z - 1]).abs().max(0.025);
                        let dz_c = 0.5 * (dz_p + dz_m);
                        let czp = 1.0 / (dz_p * dz_c);
                        let czm = 1.0 / (dz_m * dz_c);
                        let z_off = z * nxy;
                        for y in 1..(self.ny - 1) {
                            let dy_p = (self.knot_y[y + 1] - self.knot_y[y]).abs().max(0.025);
                            let dy_m = (self.knot_y[y] - self.knot_y[y - 1]).abs().max(0.025);
                            let dy_c = 0.5 * (dy_p + dy_m);
                            let cyp = 1.0 / (dy_p * dy_c);
                            let cym = 1.0 / (dy_m * dy_c);
                            let row = z_off + y * nx;
                            let mut x = 1 + ((y + z + color) & 1);
                            while x < nx - 1 {
                                let dx_p = (self.knot_x[x + 1] - self.knot_x[x]).abs().max(0.025);
                                let dx_m = (self.knot_x[x] - self.knot_x[x - 1]).abs().max(0.025);
                                let dx_c = 0.5 * (dx_p + dx_m);
                                let cxp = 1.0 / (dx_p * dx_c);
                                let cxm = 1.0 / (dx_m * dx_c);
                                let id = row + x;
                                let diag = (cxp + cxm + cyp + cym + czp + czm).max(1e-5);
                                let rhs = -self.div_buf[id]
                                    + cxp * self.phi[id + 1]
                                    + cxm * self.phi[id - 1]
                                    + cyp * self.phi[id + nx]
                                    + cym * self.phi[id - nx]
                                    + czp * self.phi[id + nxy]
                                    + czm * self.phi[id - nxy];
                                self.phi[id] = self.phi[id] * om1 + (rhs / diag) * omega;
                                x += 2;
                            }
                        }
                    }
                }
            }

            // Subtract pressure gradient grad(phi) to project velocity onto div(v) -> 0
            for z in 1..(self.nz - 1) {
                let inv_dz = self.inv_dz[z];
                let z_off = z * nxy;
                for y in 1..(self.ny - 1) {
                    let inv_dy = self.inv_dy[y];
                    let row = z_off + y * nx;
                    for x in 1..(nx - 1) {
                        let id = row + x;
                        self.vx[id] -= (self.phi[id + 1] - self.phi[id - 1]) * self.inv_dx[x];
                        self.vy[id] -= (self.phi[id + nx] - self.phi[id - nx]) * inv_dy;
                        self.vz[id] -= (self.phi[id + nxy] - self.phi[id - nxy]) * inv_dz;
                    }
                }
            }
        }

        let div_after = self.compute_divergence_rms();
        let mut max_speed = 0.0_f32;
        for i in 0..self.vx.len() {
            let vx = self.vx[i];
            let vy = self.vy[i];
            let vz = self.vz[i];
            self.vel_rho[i] = [vx, vy, vz, self.rho[i]];
            let s = (vx * vx + vy * vy + vz * vz).sqrt();
            if s > max_speed {
                max_speed = s;
            }
        }

        let pou_err = crate::hyperfocal::compute_pou_error(self.ecc as f64, self.focus as f64);
        FieldDiagnostics {
            div_before,
            div_after,
            mean_vorticity: (vort_sum / (vort_cnt.max(1) as f64)) as f32,
            max_speed,
            pou_err,
            update_ms: t0.elapsed().as_secs_f32() * 1000.0,
        }
    }

    #[inline]
    pub fn sample_velocity_linear_fast(&self, p: [f32; 3]) -> [f32; 3] {
        let uvw = self.world_to_hf_uvw(p);
        let sx = uvw[0] * self.grid_scale[0];
        let sy = uvw[1] * self.grid_scale[1];
        let sz = uvw[2] * self.grid_scale[2];
        let ix = (sx.floor() as usize).min(self.nx - 2);
        let iy = (sy.floor() as usize).min(self.ny - 2);
        let iz = (sz.floor() as usize).min(self.nz - 2);
        let fx = (sx - (ix as f32)).clamp(0.0, 1.0);
        let fy = (sy - (iy as f32)).clamp(0.0, 1.0);
        let fz = (sz - (iz as f32)).clamp(0.0, 1.0);
        let ox = 1.0 - fx;
        let oy = 1.0 - fy;
        let oz = 1.0 - fz;
        let nxy = self.nx * self.ny;
        let id0 = (iz * self.ny + iy) * self.nx + ix;
        unsafe {
            let p000 = *self.vel_rho.get_unchecked(id0);
            let p100 = *self.vel_rho.get_unchecked(id0 + 1);
            let p010 = *self.vel_rho.get_unchecked(id0 + self.nx);
            let p110 = *self.vel_rho.get_unchecked(id0 + self.nx + 1);
            let p001 = *self.vel_rho.get_unchecked(id0 + nxy);
            let p101 = *self.vel_rho.get_unchecked(id0 + nxy + 1);
            let p011 = *self.vel_rho.get_unchecked(id0 + nxy + self.nx);
            let p111 = *self.vel_rho.get_unchecked(id0 + nxy + self.nx + 1);
            let w000 = ox * oy * oz;
            let w100 = fx * oy * oz;
            let w010 = ox * fy * oz;
            let w110 = fx * fy * oz;
            let w001 = ox * oy * fz;
            let w101 = fx * oy * fz;
            let w011 = ox * fy * fz;
            let w111 = fx * fy * fz;
            [
                p000[0] * w000 + p100[0] * w100 + p010[0] * w010 + p110[0] * w110
                    + p001[0] * w001 + p101[0] * w101 + p011[0] * w011 + p111[0] * w111,
                p000[1] * w000 + p100[1] * w100 + p010[1] * w010 + p110[1] * w110
                    + p001[1] * w001 + p101[1] * w101 + p011[1] * w011 + p111[1] * w111,
                p000[2] * w000 + p100[2] * w100 + p010[2] * w010 + p110[2] * w110
                    + p001[2] * w001 + p101[2] * w101 + p011[2] * w011 + p111[2] * w111,
            ]
        }
    }

    #[inline]
    pub fn sample_velocity_fast(&self, p: [f32; 3]) -> ([f32; 3], f32) {
        let uvw = self.world_to_hf_uvw(p);
        let sx = uvw[0] * self.grid_scale[0];
        let sy = uvw[1] * self.grid_scale[1];
        let sz = uvw[2] * self.grid_scale[2];
        let ix = (sx.floor() as usize).min(self.nx - 2);
        let iy = (sy.floor() as usize).min(self.ny - 2);
        let iz = (sz.floor() as usize).min(self.nz - 2);
        let wx = tspline_basis_pou_f32_cached(sx - (ix as f32), &self.hf_cache);
        let wy = tspline_basis_pou_f32_cached(sy - (iy as f32), &self.hf_cache);
        let wz = tspline_basis_pou_f32_cached(sz - (iz as f32), &self.hf_cache);

        let is = [
            ix.saturating_sub(1),
            ix,
            (ix + 1).min(self.nx - 1),
            (ix + 2).min(self.nx - 1),
        ];
        let js = [
            iy.saturating_sub(1),
            iy,
            (iy + 1).min(self.ny - 1),
            (iy + 2).min(self.ny - 1),
        ];
        let ks = [
            iz.saturating_sub(1),
            iz,
            (iz + 1).min(self.nz - 1),
            (iz + 2).min(self.nz - 1),
        ];

        let nxy = self.nx * self.ny;
        let [i0, i1, i2, i3] = is;
        let [j0, j1, j2, j3] = js;
        let [k0, k1, k2, k3] = ks;
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2,fma")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn sample_vel_avx2(
                vel_rho: &[[f32; 4]],
                nx: usize,
                nxy: usize,
                i0: usize, i1: usize, i2: usize, i3: usize,
                j0: usize, j1: usize, j2: usize, j3: usize,
                k0: usize, k1: usize, k2: usize, k3: usize,
                wx: &[f32; 4], wy: &[f32; 4], wz: &[f32; 4],
            ) -> ([f32; 3], f32) {
                use std::arch::x86_64::*;
                let mut acc_v = _mm_setzero_ps();
                for dk in 0..4usize {
                    let zk = *[k0, k1, k2, k3].get_unchecked(dk);
                    let z_off = zk * nxy;
                    let w_k = wz[dk];
                    for dj in 0..4usize {
                        let yj = *[j0, j1, j2, j3].get_unchecked(dj);
                        let row = z_off + yj * nx;
                        let w_jk = w_k * wy[dj];
                        acc_v = _mm_fmadd_ps(_mm_loadu_ps(vel_rho.get_unchecked(row + i0).as_ptr()), _mm_set1_ps(w_jk * wx[0]), acc_v);
                        acc_v = _mm_fmadd_ps(_mm_loadu_ps(vel_rho.get_unchecked(row + i1).as_ptr()), _mm_set1_ps(w_jk * wx[1]), acc_v);
                        acc_v = _mm_fmadd_ps(_mm_loadu_ps(vel_rho.get_unchecked(row + i2).as_ptr()), _mm_set1_ps(w_jk * wx[2]), acc_v);
                        acc_v = _mm_fmadd_ps(_mm_loadu_ps(vel_rho.get_unchecked(row + i3).as_ptr()), _mm_set1_ps(w_jk * wx[3]), acc_v);
                    }
                }
                let mut acc = [0.0_f32; 4];
                _mm_storeu_ps(acc.as_mut_ptr(), acc_v);
                ([acc[0], acc[1], acc[2]], acc[3])
            }
            if crate::ecstatica_core::cpu_has_avx2_fma() {
                return unsafe {
                    sample_vel_avx2(
                        &self.vel_rho, self.nx, nxy, i0, i1, i2, i3, j0, j1, j2, j3, k0, k1, k2, k3,
                        &wx, &wy, &wz,
                    )
                };
            }
        }
        {
        let mut acc = [0.0_f32; 4];
        unsafe {
            for dk in 0..4usize {
                let zk = *[k0, k1, k2, k3].get_unchecked(dk);
                let z_off = zk * nxy;
                let w_k = wz[dk];
                for dj in 0..4usize {
                    let yj = *[j0, j1, j2, j3].get_unchecked(dj);
                    let row = z_off + yj * self.nx;
                    let w_jk = w_k * wy[dj];
                    let w0 = w_jk * wx[0];
                    let w1 = w_jk * wx[1];
                    let w2 = w_jk * wx[2];
                    let w3 = w_jk * wx[3];
                    let a0 = *self.vel_rho.get_unchecked(row + i0);
                    let a1 = *self.vel_rho.get_unchecked(row + i1);
                    let a2 = *self.vel_rho.get_unchecked(row + i2);
                    let a3 = *self.vel_rho.get_unchecked(row + i3);
                    acc[0] += a0[0] * w0 + a1[0] * w1 + a2[0] * w2 + a3[0] * w3;
                    acc[1] += a0[1] * w0 + a1[1] * w1 + a2[1] * w2 + a3[1] * w3;
                    acc[2] += a0[2] * w0 + a1[2] * w1 + a2[2] * w2 + a3[2] * w3;
                    acc[3] += a0[3] * w0 + a1[3] * w1 + a2[3] * w2 + a3[3] * w3;
                }
            }
        }
        ([acc[0], acc[1], acc[2]], acc[3])
        }
    }

    #[inline]
    pub fn sample_velocity_vort_fast(&self, p: [f32; 3]) -> ([f32; 3], f32, f32) {
        let uvw = self.world_to_hf_uvw(p);
        let sx = uvw[0] * self.grid_scale[0];
        let sy = uvw[1] * self.grid_scale[1];
        let sz = uvw[2] * self.grid_scale[2];
        let ix = (sx.floor() as usize).min(self.nx - 2);
        let iy = (sy.floor() as usize).min(self.ny - 2);
        let iz = (sz.floor() as usize).min(self.nz - 2);
        let wx = tspline_basis_pou_f32_cached(sx - (ix as f32), &self.hf_cache);
        let wy = tspline_basis_pou_f32_cached(sy - (iy as f32), &self.hf_cache);
        let wz = tspline_basis_pou_f32_cached(sz - (iz as f32), &self.hf_cache);

        let is = [
            ix.saturating_sub(1),
            ix,
            (ix + 1).min(self.nx - 1),
            (ix + 2).min(self.nx - 1),
        ];
        let js = [
            iy.saturating_sub(1),
            iy,
            (iy + 1).min(self.ny - 1),
            (iy + 2).min(self.ny - 1),
        ];
        let ks = [
            iz.saturating_sub(1),
            iz,
            (iz + 1).min(self.nz - 1),
            (iz + 2).min(self.nz - 1),
        ];

        let mut vx = 0.0_f32;
        let mut vy = 0.0_f32;
        let mut vz = 0.0_f32;
        let mut cx = 0.0_f32;
        let mut cy = 0.0_f32;
        let mut cz = 0.0_f32;
        let mut rho = 0.0_f32;
        let nxy = self.nx * self.ny;
        unsafe {
            for (dk, &zk) in ks.iter().enumerate() {
                let z_off = zk * nxy;
                let w_k = wz[dk];
                for (dj, &yj) in js.iter().enumerate() {
                    let y_off = z_off + yj * self.nx;
                    let w_jk = w_k * wy[dj];
                    for (di, &xi) in is.iter().enumerate() {
                        let w = w_jk * wx[di];
                        let id = y_off + xi;
                        vx += *self.vx.get_unchecked(id) * w;
                        vy += *self.vy.get_unchecked(id) * w;
                        vz += *self.vz.get_unchecked(id) * w;
                        cx += *self.curl_x.get_unchecked(id) * w;
                        cy += *self.curl_y.get_unchecked(id) * w;
                        cz += *self.curl_z.get_unchecked(id) * w;
                        rho += *self.rho.get_unchecked(id) * w;
                    }
                }
            }
        }
        let vort_mag = (cx * cx + cy * cy + cz * cz).sqrt();
        ([vx, vy, vz], rho, vort_mag)
    }

    #[inline]
    pub fn sample_field(&self, p: [f32; 3], time: f32) -> HfFieldSample {
        let uvw = self.world_to_hf_uvw(p);
        let sx = uvw[0] * self.grid_scale[0];
        let sy = uvw[1] * self.grid_scale[1];
        let sz = uvw[2] * self.grid_scale[2];
        let ix = (sx.floor() as usize).min(self.nx - 2);
        let iy = (sy.floor() as usize).min(self.ny - 2);
        let iz = (sz.floor() as usize).min(self.nz - 2);
        let wx = tspline_basis_pou_f32_cached(sx - (ix as f32), &self.hf_cache);
        let wy = tspline_basis_pou_f32_cached(sy - (iy as f32), &self.hf_cache);
        let wz = tspline_basis_pou_f32_cached(sz - (iz as f32), &self.hf_cache);

        let is = [
            ix.saturating_sub(1),
            ix,
            (ix + 1).min(self.nx - 1),
            (ix + 2).min(self.nx - 1),
        ];
        let js = [
            iy.saturating_sub(1),
            iy,
            (iy + 1).min(self.ny - 1),
            (iy + 2).min(self.ny - 1),
        ];
        let ks = [
            iz.saturating_sub(1),
            iz,
            (iz + 1).min(self.nz - 1),
            (iz + 2).min(self.nz - 1),
        ];

        let mut vx = 0.0_f32;
        let mut vy = 0.0_f32;
        let mut vz = 0.0_f32;
        let mut cx = 0.0_f32;
        let mut cy = 0.0_f32;
        let mut cz = 0.0_f32;
        let mut rho = 0.0_f32;
        let mut tx = 0.0_f32;
        let mut ty = 0.0_f32;
        let mut tz = 0.0_f32;
        let mut lin = 0.0_f32;
        let nxy = self.nx * self.ny;
        for (dk, &zk) in ks.iter().enumerate() {
            let z_off = zk * nxy;
            let w_k = wz[dk];
            for (dj, &yj) in js.iter().enumerate() {
                let y_off = z_off + yj * self.nx;
                let w_jk = w_k * wy[dj];
                for (di, &xi) in is.iter().enumerate() {
                    let w = w_jk * wx[di];
                    let id = y_off + xi;
                    vx += self.vx[id] * w;
                    vy += self.vy[id] * w;
                    vz += self.vz[id] * w;
                    cx += self.curl_x[id] * w;
                    cy += self.curl_y[id] * w;
                    cz += self.curl_z[id] * w;
                    rho += self.rho[id] * w;
                    tx += self.tx[id] * w;
                    ty += self.ty[id] * w;
                    tz += self.tz[id] * w;
                    lin += self.lineiness_grid[id] * w;
                }
            }
        }
        let vel = [vx, vy, vz];
        let lin_clamped = lin.clamp(0.0, 1.0);
        let tangent = if tx * tx + ty * ty + tz * tz > 1e-8 {
            norm3([tx, ty, tz])
        } else if vx * vx + vy * vy + vz * vz > 1e-8 {
            norm3(vel)
        } else {
            [0.0, 1.0, 0.0]
        };
        let grain = if lin_clamped > 0.05 {
            eval_particulate_fiber_grain(p, tangent, rho, lin_clamped, time, self.ecc, self.focus, 2.2).grain
        } else {
            eval_particulate_grain(p, vel, rho, time, self.ecc, self.focus)
        };
        HfFieldSample {
            vel,
            vorticity: [cx, cy, cz],
            density: rho,
            particulate_grain: grain,
            tangent,
            lineiness: lin_clamped,
        }
    }

    #[inline]
    pub fn sample_fiber_field(&self, p: [f32; 3], time: f32, freq: f32) -> (HfFieldSample, HfFiberSample) {
        let base = self.sample_field(p, time);
        let fib = eval_particulate_fiber_grain(
            p,
            base.tangent,
            base.density,
            base.lineiness,
            time,
            self.ecc,
            self.focus,
            freq,
        );
        (base, fib)
    }
}

#[inline]
fn dot3_at(cx: &[f32], cy: &[f32], cz: &[f32], idx: usize) -> f32 {
    let x = cx[idx];
    let y = cy[idx];
    let z = cz[idx];
    (x * x + y * y + z * z).sqrt()
}

pub struct ParticleSoA {
    pub count: usize,
    pub px: Vec<f32>,
    pub py: Vec<f32>,
    pub pz: Vec<f32>,
    pub vx: Vec<f32>,
    pub vy: Vec<f32>,
    pub vz: Vec<f32>,
    pub rho: Vec<f32>,
    pub size: Vec<f32>,
    pub age: Vec<f32>,
    pub max_age: Vec<f32>,
    pub temp: Vec<f32>,
    pub alpha: Vec<f32>,
    pub sub_density: Vec<f32>,
    pub kind: Vec<u8>,
}

impl ParticleSoA {
    pub fn with_capacity(cap: usize) -> Self {
        Self::alloc_particle_soa(cap)
    }

    fn alloc_particle_soa(cap: usize) -> Self {
        Self {
            count: 0,
            px: Vec::with_capacity(cap),
            py: Vec::with_capacity(cap),
            pz: Vec::with_capacity(cap),
            vx: Vec::with_capacity(cap),
            vy: Vec::with_capacity(cap),
            vz: Vec::with_capacity(cap),
            rho: Vec::with_capacity(cap),
            size: Vec::with_capacity(cap),
            age: Vec::with_capacity(cap),
            max_age: Vec::with_capacity(cap),
            temp: Vec::with_capacity(cap),
            alpha: Vec::with_capacity(cap),
            sub_density: Vec::with_capacity(cap),
            kind: Vec::with_capacity(cap),
        }
    }

    pub fn spawn_ring_or_cloud(&mut self, n: usize, center: [f32; 3], spread: [f32; 3], kind_mod: u8) {
        self.px.clear();
        self.py.clear();
        self.pz.clear();
        self.vx.clear();
        self.vy.clear();
        self.vz.clear();
        self.rho.clear();
        self.size.clear();
        self.age.clear();
        self.max_age.clear();
        self.temp.clear();
        self.alpha.clear();
        self.sub_density.clear();
        self.kind.clear();

        for i in 0..n {
            let fi = i as f32;
            let a = (fi * 1.6180339_f32).fract() * std::f32::consts::TAU;
            let b = (fi * 0.7548776_f32).fract() * 2.0 - 1.0;
            let r = (fi * 0.5698403_f32).fract().sqrt();
            self.px.push(center[0] + a.cos() * r * spread[0]);
            self.py.push(center[1] + b * spread[1]);
            self.pz.push(center[2] + a.sin() * r * spread[2]);
            self.vx.push(0.0);
            self.vy.push(0.0);
            self.vz.push(0.0);
            self.rho.push(0.5);
            self.size.push(0.08 + 0.08 * (fi * 0.31).fract());
            let max_a = 1.2 + 1.4 * (fi * 0.43).fract();
            self.max_age.push(max_a);
            self.age.push(max_a * (fi / (n.max(1) as f32)));
            self.temp.push(0.85);
            self.alpha.push(0.65);
            self.sub_density.push(0.5);
            self.kind.push((i as u8) % kind_mod.max(1));
        }
        self.count = n;
    }

    #[inline]
    fn advect_index(
        i: usize,
        x_in: f32,
        y_in: f32,
        z_in: f32,
        ovx: f32,
        ovy: f32,
        ovz: f32,
        age_in: f32,
        m_age: f32,
        field: &HfParticulateField,
        emit_anchors: &[[f32; 3]],
        dt: f32,
        d_half: f32,
        drag_k: f32,
    ) -> ([f32; 3], [f32; 3], f32, f32) {
        let mut x = x_in;
        let mut y = y_in;
        let mut z = z_in;
        let mut pvx = ovx;
        let mut pvy = ovy;
        let mut pvz = ovz;
        let mut age = age_in + dt;
        if age >= m_age {
            age -= m_age;
            let fi = i as f32;
            let ang = (fi * 2.399963_f32 + age * 3.1).rem_euclid(std::f32::consts::TAU);
            let rr = 0.25 + 0.45 * (fi * 0.37).fract();
            let anchor = if !emit_anchors.is_empty() {
                emit_anchors[i % emit_anchors.len()]
            } else {
                field.origin
            };
            x = anchor[0] + ang.cos() * rr;
            y = anchor[1] + ((fi * 0.61).fract() - 0.5) * 0.35;
            z = anchor[2] + ang.sin() * rr;
            // Reset stale downstream velocity on respawn to prevent teleport streak artifacts.
            let v_emit = field.sample_velocity_linear_fast([x, y, z]);
            pvx = v_emit[0];
            pvy = v_emit[1];
            pvz = v_emit[2];
        }
        let mid = [x + pvx * d_half, y + pvy * d_half, z + pvz * d_half];
        let (v1, rho1) = field.sample_velocity_fast(mid);
        let nvx = pvx + (v1[0] - pvx) * drag_k;
        let nvy = pvy + (v1[1] - pvy) * drag_k;
        let nvz = pvz + (v1[2] - pvz) * drag_k;
        ([x + nvx * dt, y + nvy * dt, z + nvz * dt], [nvx, nvy, nvz], rho1, age)
    }

    pub fn step_serial(
        &mut self,
        field: &HfParticulateField,
        emit_anchors: &[[f32; 3]],
        dt: f32,
        drag: f32,
    ) {
        let drag_k = (1.0 - (-drag.max(0.0) * 12.0 * dt.max(0.0)).exp()).clamp(0.02, 1.0);
        let d_half = dt * 0.5;
        for i in 0..self.count {
            let (p_next, v_next, rho1, age) = Self::advect_index(
                i,
                self.px[i],
                self.py[i],
                self.pz[i],
                self.vx[i],
                self.vy[i],
                self.vz[i],
                self.age[i],
                self.max_age[i],
                field,
                emit_anchors,
                dt,
                d_half,
                drag_k,
            );
            let (_vf, rho_v, vort_mag) = field.sample_velocity_vort_fast(p_next);
            let life = (age / self.max_age[i].max(0.05)).clamp(0.0, 1.0);
            let env = (life * std::f32::consts::PI).sin().clamp(0.0, 1.0);
            let spd = (v_next[0] * v_next[0] + v_next[1] * v_next[1] + v_next[2] * v_next[2]).sqrt();
            let sub_w = hf_embedded_particulate_weight(life, rho_v.max(rho1), vort_mag, field.ecc, field.focus);
            self.px[i] = p_next[0];
            self.py[i] = p_next[1];
            self.pz[i] = p_next[2];
            self.vx[i] = v_next[0];
            self.vy[i] = v_next[1];
            self.vz[i] = v_next[2];
            self.rho[i] = rho1;
            self.age[i] = age;
            self.temp[i] = ((1.75 - life * 1.42) + spd * 0.024 + sub_w * 0.16).clamp(0.18, 2.35);
            self.alpha[i] = (env * (0.45 + 0.45 * rho1.clamp(0.0, 1.2))).clamp(0.08, 0.92);
            self.sub_density[i] = sub_w;
        }
    }

    /// Prevent wake particles from clipping beneath the track deck or lagoon water surface.
    #[inline]
    pub fn clamp_above_floor(&mut self, min_y: f32, restitution: f32) {
        let bounce = restitution.clamp(0.0, 0.9);
        for i in 0..self.count {
            if self.py[i] < min_y {
                self.py[i] = min_y;
                if self.vy[i] < 0.0 {
                    self.vy[i] = -self.vy[i] * bounce;
                }
            }
        }
    }

    pub fn step_parallel(
        &mut self,
        pool: &ParallelPool,
        field: &HfParticulateField,
        emit_anchors: &[[f32; 3]],
        dt: f32,
        drag: f32,
    ) -> ParticleStepStats {
        let t0 = Instant::now();
        let n = self.count;
        let drag_k = (1.0 - (-drag.max(0.0) * 12.0 * dt.max(0.0)).exp()).clamp(0.02, 1.0);
        let d_half = dt * 0.5;

        let px_ptr = SendSlicePtr::new(&mut self.px);
        let py_ptr = SendSlicePtr::new(&mut self.py);
        let pz_ptr = SendSlicePtr::new(&mut self.pz);
        let vx_ptr = SendSlicePtr::new(&mut self.vx);
        let vy_ptr = SendSlicePtr::new(&mut self.vy);
        let vz_ptr = SendSlicePtr::new(&mut self.vz);
        let rho_ptr = SendSlicePtr::new(&mut self.rho);
        let age_ptr = SendSlicePtr::new(&mut self.age);
        let temp_ptr = SendSlicePtr::new(&mut self.temp);
        let alpha_ptr = SendSlicePtr::new(&mut self.alpha);
        let sub_ptr = SendSlicePtr::new(&mut self.sub_density);
        let max_age = &self.max_age;
        let field_ecc = field.ecc;
        let max_s2_bits = AtomicU32::new(0);
        let ke_fixed = AtomicU64::new(0);

        pool.par_for(n, 256, |s, e| {
            let mut local_max_s2 = 0.0_f32;
            let mut local_ke = 0.0_f64;
            for i in s..e {
                unsafe {
                    let (p_next, v_next, rho1, age) = Self::advect_index(
                        i,
                        *px_ptr.get_mut(i),
                        *py_ptr.get_mut(i),
                        *pz_ptr.get_mut(i),
                        *vx_ptr.get_mut(i),
                        *vy_ptr.get_mut(i),
                        *vz_ptr.get_mut(i),
                        *age_ptr.get_mut(i),
                        *max_age.get_unchecked(i),
                        field,
                        emit_anchors,
                        dt,
                        d_half,
                        drag_k,
                    );
                    let life = (age / max_age.get_unchecked(i).max(0.05)).clamp(0.0, 1.0);
                    let env = (4.0 * life * (1.0 - life)).clamp(0.0, 1.0);
                    let spd2 = v_next[0] * v_next[0] + v_next[1] * v_next[1] + v_next[2] * v_next[2];
                    if spd2 > local_max_s2 {
                        local_max_s2 = spd2;
                    }
                    local_ke += 0.5 * (spd2 as f64);
                    let rho_pos = rho1.max(0.0);
                    let sub_w = ((0.45 * (rho_pos / (1.0 + 0.35 * rho_pos)) + 0.35 * (spd2 / (spd2 + 16.0)))
                        * (0.65 + 0.35 * env)
                        * (1.0 + 0.14 * field_ecc))
                        .clamp(0.0, 2.5);
                    let rho_alpha = if rho1 < 0.0 { 0.0 } else if rho1 > 1.2 { 1.2 } else { rho1 };
                    px_ptr.write(i, p_next[0]);
                    py_ptr.write(i, p_next[1]);
                    pz_ptr.write(i, p_next[2]);
                    vx_ptr.write(i, v_next[0]);
                    vy_ptr.write(i, v_next[1]);
                    vz_ptr.write(i, v_next[2]);
                    rho_ptr.write(i, rho1);
                    age_ptr.write(i, age);
                    temp_ptr.write(i, ((1.75 - life * 1.42) + spd2 * 0.0018 + sub_w * 0.16).clamp(0.18, 2.35));
                    alpha_ptr.write(i, (env * (0.45 + 0.45 * rho_alpha)).clamp(0.08, 0.92));
                    sub_ptr.write(i, sub_w);
                }
            }
            let bits = local_max_s2.to_bits();
            let _ = max_s2_bits.fetch_max(bits, Ordering::Relaxed);
            ke_fixed.fetch_add((local_ke * 1024.0) as u64, Ordering::Relaxed);
        });

        let max_speed = f32::from_bits(max_s2_bits.load(Ordering::Relaxed)).sqrt();
        let ke = (ke_fixed.load(Ordering::Relaxed) as f64) * (1.0 / 1024.0);
        let min_dx = ((2.0 * field.half_ext[0]) / (field.nx as f32)).max(0.1);
        ParticleStepStats {
            count: n,
            active: n,
            max_speed,
            cfl: max_speed * dt / min_dx,
            kinetic_energy: ke / (n.max(1) as f64),
            step_ms: t0.elapsed().as_secs_f32() * 1000.0,
        }
    }
}

/// Benchmarks `HfParticulateField` (1T & multi-thread) against a spatial-hash neighborhood SPH pass.
pub fn bench_vs_naive_sph(pool: &ParallelPool, n_particles: usize) -> ParticulateBenchResult {
    let ctrls = [
        FieldController {
            pos: [0.0, 2.0, 0.0],
            dir: [0.0, 1.0, 0.0],
            radius: 5.5,
            strength: 8.5,
            kind: FieldControllerKind::Vortex,
            ..Default::default()
        },
        FieldController {
            pos: [-2.0, 1.5, -3.5],
            dir: [0.4, 0.2, 0.9],
            radius: 4.0,
            strength: 9.0,
            kind: FieldControllerKind::JetStream,
            ..Default::default()
        },
        FieldController {
            pos: [1.5, 2.5, 2.0],
            dir: [0.0, 1.0, 0.0],
            radius: 6.0,
            strength: 3.5,
            freq: 1.4,
            kind: FieldControllerKind::CurlTurbulence,
            ..Default::default()
        },
    ];
    let mut field = HfParticulateField::new([0.0, 2.0, 0.0], [10.0, 5.0, 10.0], 12, 6, 12, 1.22, 1.55);
    let diag = field.update_from_controllers(&ctrls, 0.5, 16, 0.16);
    let anchors = [ctrls[0].pos, ctrls[1].pos];

    let mut p_1t = ParticleSoA::with_capacity(n_particles);
    p_1t.spawn_ring_or_cloud(n_particles, [0.0, 2.0, 0.0], [4.0, 1.5, 4.0], 3);
    let pool1 = ParallelPool::new(Some(1));
    let st1 = p_1t.step_parallel(&pool1, &field, &anchors, 0.016, 0.45);

    let mut p_mt = ParticleSoA::with_capacity(n_particles);
    p_mt.spawn_ring_or_cloud(n_particles, [0.0, 2.0, 0.0], [4.0, 1.5, 4.0], 3);
    let st_mt = p_mt.step_parallel(pool, &field, &anchors, 0.016, 0.45);
    for step in 1..6 {
        let t = (step as f32) * 0.016;
        field.update_from_controllers(&ctrls, 0.5 + t, 4, 0.16);
        let _ = p_mt.step_parallel(pool, &field, &anchors, 0.016, 0.45);
    }

    // Spatial-hash neighborhood SPH baseline (`O(N * K)` pairwise interaction)
    let t_sph = Instant::now();
    let grid_n = 16usize;
    let h_rad = 1.25_f32;
    let h2 = h_rad * h_rad;
    let inv_cell = 1.0 / h_rad;
    let mut heads = vec![-1_i32; grid_n * grid_n * grid_n];
    let mut next = vec![-1_i32; n_particles];
    for i in 0..n_particles {
        let gx = (((p_1t.px[i] + 10.0) * inv_cell).floor() as isize).clamp(0, (grid_n - 1) as isize) as usize;
        let gy = (((p_1t.py[i] + 2.0) * inv_cell).floor() as isize).clamp(0, (grid_n - 1) as isize) as usize;
        let gz = (((p_1t.pz[i] + 10.0) * inv_cell).floor() as isize).clamp(0, (grid_n - 1) as isize) as usize;
        let cid = (gz * grid_n + gy) * grid_n + gx;
        next[i] = heads[cid];
        heads[cid] = i as i32;
    }
    let mut sph_acc_sum = 0.0_f32;
    let max_sph = n_particles.min(4096);
    for i in 0..max_sph {
        let xi = p_1t.px[i];
        let yi = p_1t.py[i];
        let zi = p_1t.pz[i];
        let cx = (((xi + 10.0) * inv_cell).floor() as isize).clamp(0, (grid_n - 1) as isize);
        let cy = (((yi + 2.0) * inv_cell).floor() as isize).clamp(0, (grid_n - 1) as isize);
        let cz = (((zi + 10.0) * inv_cell).floor() as isize).clamp(0, (grid_n - 1) as isize);
        let mut rho_i = 0.0_f32;
        for dz in -1..=1 {
            let gz = (cz + dz).clamp(0, (grid_n - 1) as isize) as usize;
            for dy in -1..=1 {
                let gy = (cy + dy).clamp(0, (grid_n - 1) as isize) as usize;
                for dx in -1..=1 {
                    let gx = (cx + dx).clamp(0, (grid_n - 1) as isize) as usize;
                    let mut j = heads[(gz * grid_n + gy) * grid_n + gx];
                    let mut lim = 0usize;
                    while j >= 0 && lim < 32 {
                        let ju = j as usize;
                        let rdx = xi - p_1t.px[ju];
                        let rdy = yi - p_1t.py[ju];
                        let rdz = zi - p_1t.pz[ju];
                        let d2 = rdx * rdx + rdy * rdy + rdz * rdz;
                        if d2 < h2 {
                            let w = h2 - d2;
                            rho_i += w * w * w;
                        }
                        j = next[ju];
                        lim += 1;
                    }
                }
            }
        }
        sph_acc_sum += rho_i;
    }
    let _ = sph_acc_sum;
    let sph_scaled_ms = (t_sph.elapsed().as_secs_f32() * 1000.0) * ((n_particles as f32) / (max_sph.max(1) as f32));

    let hf_total_mt = diag.update_ms + st_mt.step_ms;
    let hf_1t = st1.step_ms;
    let div_red = if diag.div_before > 1e-6 {
        ((diag.div_before - diag.div_after) / diag.div_before) * 100.0
    } else {
        100.0
    };
    ParticulateBenchResult {
        n_particles,
        hf_1t_ms: hf_1t,
        hf_nt_ms: hf_total_mt,
        sph_grid_ms: sph_scaled_ms,
        speedup_mt: hf_1t / st_mt.step_ms.max(0.005),
        accel_vs_sph: sph_scaled_ms / hf_total_mt.max(0.005),
        mparts_per_sec: (n_particles as f32) / (hf_total_mt.max(0.005) * 1000.0),
        div_before: diag.div_before,
        div_after: diag.div_after,
        div_reduction_pct: div_red,
        pou_err: diag.pou_err,
        energy_stable: st_mt.kinetic_energy.is_finite() && st_mt.kinetic_energy < 500.0 && diag.div_after <= diag.div_before,
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct StrandStepStats {
    pub n_strands: usize,
    pub n_vertices: usize,
    pub max_stretch_err: f32,
    pub mean_alignment: f32,
    pub step_ms: f32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct StrandBenchResult {
    pub n_strands: usize,
    pub n_vertices: usize,
    pub hf_1t_ms: f32,
    pub hf_nt_ms: f32,
    pub naive_pbd_ms: f32,
    pub speedup_mt: f32,
    pub accel_vs_pbd: f32,
    pub max_stretch_err: f32,
    pub mean_alignment: f32,
    pub stable: bool,
}

/// Structure-of-Arrays fur/hair/whisker strand coat advected analytically in `O(N)` by `HfParticulateField`.
pub struct StrandSoA {
    pub n_strands: usize,
    pub segs_per_strand: usize,
    pub rest_len: f32,
    pub px: Vec<f32>,
    pub py: Vec<f32>,
    pub pz: Vec<f32>,
    pub prev_x: Vec<f32>,
    pub prev_y: Vec<f32>,
    pub prev_z: Vec<f32>,
    pub rx: Vec<f32>,
    pub ry: Vec<f32>,
    pub rz: Vec<f32>,
    pub tx: Vec<f32>,
    pub ty: Vec<f32>,
    pub tz: Vec<f32>,
    pub stiffness: Vec<f32>,
}

impl StrandSoA {
    pub fn spawn_coat(
        n_strands: usize,
        segs_per_strand: usize,
        origin: [f32; 3],
        radius: f32,
        rest_len: f32,
        seed: u32,
    ) -> Self {
        let ns = n_strands.max(1);
        let segs = segs_per_strand.max(3);
        let n_tot = ns * segs;
        let rl = rest_len.max(0.02);
        let rad = radius.max(0.15);
        let mut px = vec![0.0_f32; n_tot];
        let mut py = vec![0.0_f32; n_tot];
        let mut pz = vec![0.0_f32; n_tot];
        let mut prev_x = vec![0.0_f32; n_tot];
        let mut prev_y = vec![0.0_f32; n_tot];
        let mut prev_z = vec![0.0_f32; n_tot];
        let mut rx = vec![0.0_f32; ns];
        let mut ry = vec![0.0_f32; ns];
        let mut rz = vec![0.0_f32; ns];
        let mut tx = vec![0.0_f32; n_tot];
        let mut ty = vec![0.0_f32; n_tot];
        let mut tz = vec![0.0_f32; n_tot];
        let mut stiffness = vec![0.75_f32; ns];

        let golden = 2.39996323_f32;
        for s in 0..ns {
            let fi = s as f32 + 0.5;
            let y_u = 1.0 - 2.0 * (fi / (ns as f32));
            let r_u = (1.0 - y_u * y_u).max(0.0).sqrt();
            let theta = golden * fi + ((seed as f32) * 0.13);
            let nx = r_u * theta.cos();
            let ny = y_u;
            let nz = r_u * theta.sin();
            let root = [origin[0] + nx * rad, origin[1] + ny * rad, origin[2] + nz * rad];
            let dir = norm3([nx * 0.65, ny * 0.55 - 0.35, nz * 0.65]);
            rx[s] = dir[0];
            ry[s] = dir[1];
            rz[s] = dir[2];
            stiffness[s] = 0.68 + 0.24 * (((s.wrapping_mul(2654435761) ^ (seed as usize)) & 255) as f32 / 255.0);
            for k in 0..segs {
                let id = s * segs + k;
                let dist = (k as f32) * rl;
                let p = [root[0] + dir[0] * dist, root[1] + dir[1] * dist, root[2] + dir[2] * dist];
                px[id] = p[0];
                py[id] = p[1];
                pz[id] = p[2];
                prev_x[id] = p[0];
                prev_y[id] = p[1];
                prev_z[id] = p[2];
                tx[id] = dir[0];
                ty[id] = dir[1];
                tz[id] = dir[2];
            }
        }
        Self {
            n_strands: ns,
            segs_per_strand: segs,
            rest_len: rl,
            px,
            py,
            pz,
            prev_x,
            prev_y,
            prev_z,
            rx,
            ry,
            rz,
            tx,
            ty,
            tz,
            stiffness,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_range_slices(
        px: &mut [f32],
        py: &mut [f32],
        pz: &mut [f32],
        prx: &mut [f32],
        pry: &mut [f32],
        prz: &mut [f32],
        rx: &[f32],
        ry: &[f32],
        rz: &[f32],
        tx: &mut [f32],
        ty: &mut [f32],
        tz: &mut [f32],
        stiff: &[f32],
        segs: usize,
        rl: f32,
        field: &HfParticulateField,
        anchors: &[[f32; 3]],
        dt: f32,
        gravity: f32,
        wind_gain: f32,
        solve_iters: usize,
        lo: usize,
        hi: usize,
    ) -> (f32, f32, usize) {
        let iters = solve_iters.clamp(1, 6);
        let damp = (-3.5_f32 * dt.max(0.0)).exp();
        let mut local_max_err = 0.0_f32;
        let mut local_align_sum = 0.0_f32;
        let mut local_cnt = 0usize;

        for s in lo..hi {
            let base = s * segs;
            let rdir = [rx[s], ry[s], rz[s]];
            let k_stiff = stiff[s];
            let root = [px[base], py[base], pz[base]];
            for k in 1..segs {
                let id = base + k;
                let pos = [px[id], py[id], pz[id]];
                let vel_f = field.sample_velocity_linear_fast(pos);
                let dt2 = dt * dt;
                // Consistent Verlet units: displacement * exp(-c*dt) + (wind + stiffness - g) * dt^2
                let dx_v = (pos[0] - prx[id]) * damp + (vel_f[0] * wind_gain + rdir[0] * k_stiff * 1.4) * dt2;
                let dy_v = (pos[1] - pry[id]) * damp + (vel_f[1] * wind_gain + rdir[1] * k_stiff * 1.4 - gravity * 9.8) * dt2;
                let dz_v = (pos[2] - prz[id]) * damp + (vel_f[2] * wind_gain + rdir[2] * k_stiff * 1.4) * dt2;
                prx[id] = pos[0];
                pry[id] = pos[1];
                prz[id] = pos[2];
                px[id] = pos[0] + dx_v;
                py[id] = pos[1] + dy_v;
                pz[id] = pos[2] + dz_v;
            }
            px[base] = root[0];
            py[base] = root[1];
            pz[base] = root[2];
            // Follow-the-leader distance projection + post-projection collider push-out
            // (so distance constraints never pull hair/scarf back inside colliders).
            for _ in 0..iters {
                for k in 1..segs {
                    let id = base + k;
                    let prev_id = id - 1;
                    let dx = px[id] - px[prev_id];
                    let dy = py[id] - py[prev_id];
                    let dz = pz[id] - pz[prev_id];
                    let d = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                    let scale = rl / d;
                    px[id] = px[prev_id] + dx * scale;
                    py[id] = py[prev_id] + dy * scale;
                    pz[id] = pz[prev_id] + dz * scale;
                    for anc in anchors {
                        let cx = px[id] - anc[0];
                        let cy = py[id] - anc[1];
                        let cz = pz[id] - anc[2];
                        let d2 = cx * cx + cy * cy + cz * cz;
                        if d2 < 0.16 && d2 > 1e-8 {
                            let inv = 0.40 / d2.sqrt();
                            px[id] = anc[0] + cx * inv;
                            py[id] = anc[1] + cy * inv;
                            pz[id] = anc[2] + cz * inv;
                        }
                    }
                }
            }
            for k in 1..segs {
                let id = base + k;
                let dx = px[id] - px[id - 1];
                let dy = py[id] - py[id - 1];
                let dz = pz[id] - pz[id - 1];
                let d = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                let err = (d - rl).abs() / rl;
                if err > local_max_err {
                    local_max_err = err;
                }
                let inv = 1.0 / d;
                let u = [dx * inv, dy * inv, dz * inv];
                tx[id] = u[0];
                ty[id] = u[1];
                tz[id] = u[2];
                local_align_sum += dot3(u, rdir).max(0.0);
                local_cnt += 1;
            }
            tx[base] = tx[base + 1];
            ty[base] = ty[base + 1];
            tz[base] = tz[base + 1];
        }
        (local_max_err, local_align_sum, local_cnt)
    }

    pub fn step_serial(
        &mut self,
        field: &HfParticulateField,
        anchors: &[[f32; 3]],
        dt: f32,
        gravity: f32,
        wind_gain: f32,
        solve_iters: usize,
    ) -> StrandStepStats {
        let t0 = Instant::now();
        let ns = self.n_strands;
        let segs = self.segs_per_strand;
        let (max_err, align_sum, cnt) = Self::step_range_slices(
            &mut self.px,
            &mut self.py,
            &mut self.pz,
            &mut self.prev_x,
            &mut self.prev_y,
            &mut self.prev_z,
            &self.rx,
            &self.ry,
            &self.rz,
            &mut self.tx,
            &mut self.ty,
            &mut self.tz,
            &self.stiffness,
            segs,
            self.rest_len,
            field,
            anchors,
            dt,
            gravity,
            wind_gain,
            solve_iters,
            0,
            ns,
        );
        StrandStepStats {
            n_strands: ns,
            n_vertices: ns * segs,
            max_stretch_err: max_err,
            mean_alignment: align_sum / (cnt.max(1) as f32),
            step_ms: t0.elapsed().as_secs_f32() * 1000.0,
        }
    }

    pub fn step_parallel(
        &mut self,
        pool: &ParallelPool,
        field: &HfParticulateField,
        anchors: &[[f32; 3]],
        dt: f32,
        gravity: f32,
        wind_gain: f32,
        solve_iters: usize,
    ) -> StrandStepStats {
        if self.n_strands < 256 {
            return self.step_serial(field, anchors, dt, gravity, wind_gain, solve_iters);
        }
        let t0 = Instant::now();
        let ns = self.n_strands;
        let segs = self.segs_per_strand;
        let rl = self.rest_len;

        let px_ptr = SendSlicePtr::new(&mut self.px);
        let py_ptr = SendSlicePtr::new(&mut self.py);
        let pz_ptr = SendSlicePtr::new(&mut self.pz);
        let prx_ptr = SendSlicePtr::new(&mut self.prev_x);
        let pry_ptr = SendSlicePtr::new(&mut self.prev_y);
        let prz_ptr = SendSlicePtr::new(&mut self.prev_z);
        let tx_ptr = SendSlicePtr::new(&mut self.tx);
        let ty_ptr = SendSlicePtr::new(&mut self.ty);
        let tz_ptr = SendSlicePtr::new(&mut self.tz);
        let rx_s = &self.rx;
        let ry_s = &self.ry;
        let rz_s = &self.rz;
        let stiff_s = &self.stiffness;

        let max_err_bits = std::sync::atomic::AtomicU32::new(0.0_f32.to_bits());
        let align_bits = std::sync::atomic::AtomicU64::new(0.0_f64.to_bits());
        let cnt_total = std::sync::atomic::AtomicUsize::new(0);
        let step_range = |lo: usize, hi: usize| -> (f32, f32, usize) {
            let count = hi - lo;
            let off = lo * segs;
            let len = count * segs;
            // SAFETY: exclusive SendSlicePtr chunks per worker range `[off..off + len]` within `0..ns * segs`.
            unsafe {
                let px = std::slice::from_raw_parts_mut(px_ptr.add_ptr(off), len);
                let py = std::slice::from_raw_parts_mut(py_ptr.add_ptr(off), len);
                let pz = std::slice::from_raw_parts_mut(pz_ptr.add_ptr(off), len);
                let prx = std::slice::from_raw_parts_mut(prx_ptr.add_ptr(off), len);
                let pry = std::slice::from_raw_parts_mut(pry_ptr.add_ptr(off), len);
                let prz = std::slice::from_raw_parts_mut(prz_ptr.add_ptr(off), len);
                let tx = std::slice::from_raw_parts_mut(tx_ptr.add_ptr(off), len);
                let ty = std::slice::from_raw_parts_mut(ty_ptr.add_ptr(off), len);
                let tz = std::slice::from_raw_parts_mut(tz_ptr.add_ptr(off), len);
                Self::step_range_slices(
                    px,
                    py,
                    pz,
                    prx,
                    pry,
                    prz,
                    &rx_s[lo..hi],
                    &ry_s[lo..hi],
                    &rz_s[lo..hi],
                    tx,
                    ty,
                    tz,
                    &stiff_s[lo..hi],
                    segs,
                    rl,
                    field,
                    anchors,
                    dt,
                    gravity,
                    wind_gain,
                    solve_iters,
                    0,
                    count,
                )
            }
        };

        if ns < 256 {
            let (max_err, align_sum, cnt) = step_range(0, ns);
            return StrandStepStats {
                n_strands: ns,
                n_vertices: ns * segs,
                max_stretch_err: max_err,
                mean_alignment: align_sum / (cnt.max(1) as f32),
                step_ms: t0.elapsed().as_secs_f32() * 1000.0,
            };
        }

        pool.par_for(ns, 64, |lo, hi| {
            let (me, al, c) = step_range(lo, hi);
            let mut cur_me = max_err_bits.load(std::sync::atomic::Ordering::Relaxed);
            while me > f32::from_bits(cur_me) {
                match max_err_bits.compare_exchange_weak(
                    cur_me,
                    me.to_bits(),
                    std::sync::atomic::Ordering::Relaxed,
                    std::sync::atomic::Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(v) => cur_me = v,
                }
            }
            let al64 = al as f64;
            let mut cur_al = align_bits.load(std::sync::atomic::Ordering::Relaxed);
            loop {
                let next_al = (f64::from_bits(cur_al) + al64).to_bits();
                match align_bits.compare_exchange_weak(
                    cur_al,
                    next_al,
                    std::sync::atomic::Ordering::Relaxed,
                    std::sync::atomic::Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(v) => cur_al = v,
                }
            }
            cnt_total.fetch_add(c, std::sync::atomic::Ordering::Relaxed);
        });

        let max_err = f32::from_bits(max_err_bits.load(std::sync::atomic::Ordering::Relaxed));
        let align_sum = f64::from_bits(align_bits.load(std::sync::atomic::Ordering::Relaxed)) as f32;
        let cnt = cnt_total.load(std::sync::atomic::Ordering::Relaxed);
        StrandStepStats {
            n_strands: ns,
            n_vertices: ns * segs,
            max_stretch_err: max_err,
            mean_alignment: align_sum / (cnt.max(1) as f32),
            step_ms: t0.elapsed().as_secs_f32() * 1000.0,
        }
    }
}

pub fn bench_strands_vs_naive_pbd(
    pool: &ParallelPool,
    n_strands: usize,
    segs_per_strand: usize,
) -> StrandBenchResult {
    let ctrls = [
        FieldController {
            kind: FieldControllerKind::HairComb,
            pos: [0.0, 0.25, 0.0],
            dir: [0.25, -0.92, 0.28],
            radius: 2.8,
            strength: 3.4,
            density_emit: 1.0,
            freq: 1.6,
            ecc: 1.18,
            focus: 1.45,
        },
        FieldController {
            kind: FieldControllerKind::FurGroom,
            pos: [0.0, -0.15, 0.0],
            dir: [0.15, -0.82, 0.55],
            radius: 2.6,
            strength: 2.6,
            density_emit: 0.9,
            freq: 1.3,
            ecc: 1.18,
            focus: 1.45,
        },
        FieldController {
            kind: FieldControllerKind::StrandCurl,
            pos: [0.45, 0.15, -0.35],
            dir: [0.10, -0.95, 0.25],
            radius: 2.4,
            strength: 2.2,
            density_emit: 0.85,
            freq: 1.1,
            ecc: 1.18,
            focus: 1.45,
        },
    ];
    let mut field = HfParticulateField::new([0.0, 0.0, 0.0], [3.5, 3.5, 3.5], 10, 8, 10, 1.18, 1.45);
    let _diag = field.update_from_controllers(&ctrls, 0.25, 8, 0.12);
    let anchors = [[0.0_f32, 0.0, 0.0]];

    let mut s_1t = StrandSoA::spawn_coat(n_strands, segs_per_strand, [0.0, 0.0, 0.0], 0.95, 0.09, 7);
    let pool1 = ParallelPool::new(Some(1));
    let st1 = s_1t.step_parallel(&pool1, &field, &anchors, 0.016, 0.25, 0.35, 3);

    let mut s_mt = StrandSoA::spawn_coat(n_strands, segs_per_strand, [0.0, 0.0, 0.0], 0.95, 0.09, 7);
    let st_mt = s_mt.step_parallel(pool, &field, &anchors, 0.016, 0.25, 0.35, 3);

    // Classic scalar Vec<Vec<[f32;3]>> PBD + pairwise clump repulsion baseline
    let t_pbd = Instant::now();
    let max_naive = n_strands.min(512);
    let segs = segs_per_strand.max(3);
    let mut strands: Vec<Vec<[f32; 3]>> = (0..max_naive)
        .map(|s| {
            (0..segs)
                .map(|k| [s_1t.px[s * segs + k], s_1t.py[s * segs + k], s_1t.pz[s * segs + k]])
                .collect()
        })
        .collect();
    for s in 0..max_naive {
        for k in 1..segs {
            let mut sum = [0.0_f32; 3];
            let p = strands[s][k];
            for o in 0..max_naive.min(64) {
                let q = strands[o][k];
                let d = sub3(p, q);
                let d2 = dot3(d, d);
                if d2 < 0.08 && d2 > 1e-6 {
                    let inv = 1.0 / d2.sqrt();
                    sum[0] += d[0] * inv * 0.004;
                    sum[1] += d[1] * inv * 0.004;
                    sum[2] += d[2] * inv * 0.004;
                }
            }
            strands[s][k] = [p[0] + sum[0], p[1] + sum[1] - 0.002, p[2] + sum[2]];
        }
        for _ in 0..3 {
            for k in 1..segs {
                let a = strands[s][k - 1];
                let b = strands[s][k];
                let d = sub3(b, a);
                let l = dot3(d, d).sqrt().max(1e-6);
                let sc = 0.09 / l;
                strands[s][k] = [a[0] + d[0] * sc, a[1] + d[1] * sc, a[2] + d[2] * sc];
            }
        }
    }
    let naive_scaled_ms = (t_pbd.elapsed().as_secs_f32() * 1000.0) * ((n_strands as f32) / (max_naive.max(1) as f32));
    StrandBenchResult {
        n_strands,
        n_vertices: st_mt.n_vertices,
        hf_1t_ms: st1.step_ms,
        hf_nt_ms: st_mt.step_ms,
        naive_pbd_ms: naive_scaled_ms,
        speedup_mt: st1.step_ms / st_mt.step_ms.max(0.005),
        accel_vs_pbd: naive_scaled_ms / st_mt.step_ms.max(0.005),
        max_stretch_err: st_mt.max_stretch_err,
        mean_alignment: st_mt.mean_alignment,
        stable: st_mt.max_stretch_err < 0.01 && st_mt.mean_alignment > 0.35,
    }
}
