//! Hyper-focal T-spline body/head and teapot mesh generators ported 1:1 from
//! `examples/hyperfocal_head_teapot_studio.html`.

use std::f64::consts::PI;

use stackc::hyperfocal::{
    bishop_transport, clamp_f64, cross_vec, eval_hf_chain3, eval_host_frame, gb_f64,
    join_hyper_focal_mesh, mix_f64, smoothstep_f64, subdiv_adaptive_level,
    MeshBuilder, MeshData,
};

#[rustfmt::skip]
const HEAD_LATHE: [[f64; 4]; 18] = [
    [-1.28, 0.001, 0.001, -0.05],
    [-1.24, 0.36,  0.34,  -0.06],
    [-1.06, 0.35,  0.33,  -0.07],
    [-0.90, 0.33,  0.32,  -0.08],
    [-0.78, 0.315, 0.31,  -0.085],
    [-0.62, 0.305, 0.305, -0.08],
    [-0.45, 0.305, 0.36,  -0.055],
    [-0.34, 0.345, 0.475,  0.005],
    [-0.20, 0.408, 0.548,  0.025],
    [-0.08, 0.448, 0.588,  0.018],
    [ 0.05, 0.492, 0.632,  0.00],
    [ 0.19, 0.534, 0.665, -0.02],
    [ 0.30, 0.556, 0.695, -0.04],
    [ 0.44, 0.570, 0.728, -0.06],
    [ 0.66, 0.585, 0.765, -0.09],
    [ 0.86, 0.500, 0.670, -0.10],
    [ 1.01, 0.285, 0.390, -0.11],
    [ 1.055,0.0005,0.0005,-0.11],
];

#[rustfmt::skip]
const TORSO_LATHE: [[f64; 4]; 10] = [
    [-3.74, 0.001, 0.001, -0.05],
    [-3.68, 1.08,  0.52,  -0.05],
    [-3.38, 1.06,  0.51,  -0.05],
    [-2.84, 1.04,  0.50,  -0.04],
    [-2.18, 1.13,  0.54,  -0.025],
    [-1.58, 1.26,  0.60,  -0.01],
    [-1.18, 1.32,  0.54,  -0.03],
    [-0.92, 0.86,  0.44,  -0.055],
    [-0.68, 0.38,  0.33,  -0.075],
    [-0.72, 0.31,  0.30,  -0.08],
];

#[rustfmt::skip]
const PLINTH: [[f64; 2]; 7] = [
    [-4.02, 0.001],
    [-4.02, 1.32],
    [-3.90, 1.32],
    [-3.81, 1.18],
    [-3.76, 1.08],
    [-3.68, 1.06],
    [-3.68, 0.001],
];

#[rustfmt::skip]
const TEAPOT_BODY: [[f64; 2]; 15] = [
    [0.001, -1.58], [0.72, -1.58], [0.76, -1.54], [0.74, -1.46],
    [1.14,  -1.24], [1.34, -0.86], [1.26, -0.44], [1.02, -0.14],
    [0.84,   0.00], [0.91,  0.08], [0.85,  0.11], [0.79,  0.06],
    [0.78,  -0.40], [0.76, -0.88], [0.001,-0.92],
];

#[rustfmt::skip]
const TEAPOT_LID: [[f64; 2]; 11] = [
    [0.001, 0.02], [0.80, 0.03], [0.83, 0.09], [0.88, 0.12],
    [0.72,  0.22], [0.46, 0.34], [0.16, 0.40], [0.10, 0.45],
    [0.24,  0.54], [0.22, 0.64], [0.001,0.68],
];

#[inline]
fn nrm3(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let il = if l > 0.0 { 1.0 / l } else { 1.0 };
    [v[0] * il, v[1] * il, v[2] * il]
}


struct TorsoSample {
    p: [f64; 3],
    c_th: f64,
    s_th: f64,
    drape: f64,
    ax_cr: f64,
    cav_ao: f64,
    belt_m: f64,
    buckle_m: f64,
    t_loop: f64,
}

#[inline]
fn eval_torso(u: f64, v: f64, ecc: f64, focus: f64) -> TorsoSample {
    let th = (u - 0.5) * PI * 2.0;
    let c_th = th.cos();
    let s_th = th.sin();
    let lat = eval_hf_chain3(&TORSO_LATHE, v, ecc * 0.72, focus, 0.3, false);
    let mut y = lat[0];
    let rx = lat[1];
    let rz = lat[2];
    let z_off = lat[3];
    let front_m = smoothstep_f64(-0.1, 0.85, c_th);
    let back_m = smoothstep_f64(0.1, -0.85, c_th);
    let ax = (s_th * rx).abs();
    y -= 0.13 * clamp_f64((ax - 0.38) / 0.98, 0.0, 1.0) * smoothstep_f64(0.56, 0.88, v)
        + 0.26 * smoothstep_f64(0.74, 0.94, v) * smoothstep_f64(0.18, 0.95, c_th).powf(1.4);
    let pec = gb_f64(ax - 0.44, 0.34) * gb_f64(y + 1.62, 0.30) * front_m * (1.0 - 0.24 * smoothstep_f64(0.25, 0.75, front_m));
    let stern = gb_f64(ax, 0.11) * gb_f64(y + 1.60, 0.30) * front_m;
    let scap = gb_f64(ax - 0.44, 0.26) * gb_f64(y + 1.62, 0.30) * back_m;
    let spine = gb_f64(ax, 0.08) * smoothstep_f64(-3.6, -2.4, y) * smoothstep_f64(-1.0, -1.45, y) * back_m;
    let trap = gb_f64(ax - 0.48, 0.30) * gb_f64(y + 0.96, 0.18) * 0.044;
    let armscye = -0.014 * smoothstep_f64(0.96, 1.24, ax) * gb_f64(y + 1.72, 0.28);
    let ax_cr = ((ax * 6.5 + (y + 1.60) * 8.0) * 1.1).sin() * gb_f64(ax - 0.82, 0.36) * gb_f64(y + 1.76, 0.40) * front_m * 0.026;
    let drape = ((th * 4.0 + 0.5 + y * 0.9).cos() * 0.018 + (th * 7.0 - y * 3.8 + 0.4).sin() * 0.008)
        * smoothstep_f64(-1.6, -3.25, y)
        * smoothstep_f64(-3.7, -3.35, y);
    let pinch = ((y * 8.0 + th * 1.4).sin()) * 0.006 * front_m * smoothstep_f64(-1.45, -3.20, y);
    let tuck = 0.006 * (u * PI * 2.0 * 7.0 + 0.6).sin() * gb_f64(v - 0.245, 0.045) * front_m;
    let waist_f = (y * 22.0 + (th * 3.0).cos()).sin() * 0.008 * gb_f64(y + 3.36, 0.18);
    let belt_m = smoothstep_f64(0.162, 0.172, v) * (1.0 - smoothstep_f64(0.204, 0.214, v));
    let keeper_m = if (0.456..=0.47).contains(&u) && (0.158..=0.218).contains(&v) { 1.0_f64 } else { 0.0_f64 };
    let t_loop = if (((u - 0.426).abs() < 0.006) || ((u - 0.574).abs() < 0.006)) && (0.155..=0.216).contains(&v) {
        1.0_f64
    } else {
        0.0_f64
    };
    let in_bbox = (u - 0.5).abs() < 0.025 && (0.16..=0.214).contains(&v);
    let buckle_m = if in_bbox
        && (((u - 0.5).abs() - 0.02).abs() > 0.005 || (v - 0.187).abs() > 0.016 || (u - 0.5).abs() < 0.003)
    {
        1.0_f64
    } else {
        0.0_f64
    };
    let belt_off = 0.014 * belt_m + 0.018 * keeper_m.max(t_loop) + 0.02 * buckle_m;
    let disp = (pec * 0.054 - stern * 0.016 + scap * 0.048 - spine * 0.04
        + trap + armscye + ax_cr + drape + pinch + tuck + waist_f)
        * smoothstep_f64(0.02, 0.12, v)
        + belt_off;
    let open_sh_ao = (smoothstep_f64(0.024, 0.064, (u - 0.5).abs()) * smoothstep_f64(0.87, 0.78, v) * front_m) * 0.36;
    let j_fly = gb_f64(u - 0.516, 0.004) * smoothstep_f64(0.155, 0.14, v) * smoothstep_f64(0.05, 0.09, v) * 0.32;
    let cav_ao = clamp_f64(
        1.0 - stern * 0.14
            - spine * 0.28
            - gb_f64(y + 3.64, 0.05) * 0.25
            - gb_f64(v - 0.21, 0.012) * 0.3
            - smoothstep_f64(0.92, 1.0, v) * 0.36
            - open_sh_ao
            - j_fly,
        0.2,
        1.0,
    );
    TorsoSample {
        p: [s_th * (rx + disp * 0.55), y + trap * 0.35, z_off + c_th * (rz + disp)],
        c_th,
        s_th,
        drape,
        ax_cr,
        cav_ao,
        belt_m: belt_m.max(keeper_m),
        buckle_m,
        t_loop,
    }
}

#[inline]
fn ear_relief(s: f64, cs: f64, sn: f64) -> [f64; 5] {
    let meatus_pit = (-(s * s) / 0.048).exp() * 0.042;
    let concha_bowl = (1.0 - smoothstep_f64(0.12, 0.5, s)) * 0.03;
    let antihelix = gb_f64(s - 0.53, 0.074) * smoothstep_f64(-0.44, 0.18, cs) * 0.04;
    let anti_crura = (gb_f64(s - 0.62, 0.056) * gb_f64(sn - 0.26, 0.32)
        + gb_f64(s - 0.58, 0.056) * gb_f64(sn + 0.18, 0.3))
        * smoothstep_f64(0.24, 0.72, cs)
        * 0.024;
    let tri_fossa = gb_f64(s - 0.61, 0.052) * smoothstep_f64(0.32, 0.78, cs) * smoothstep_f64(0.48, -0.08, (sn - 0.08).abs()) * 0.022;
    let scapha_valley = gb_f64(s - 0.76, 0.056) * smoothstep_f64(-0.32, 0.4, cs) * smoothstep_f64(0.72, 0.08, sn) * 0.026;
    let ant_open = 1.0 - smoothstep_f64(0.44, 0.88, sn) * smoothstep_f64(0.24, -0.52, cs);
    let helix_roll = gb_f64(s - 0.9, 0.072) * smoothstep_f64(-0.6, -0.1, cs) * ant_open * 0.046;
    let crus_helix = gb_f64(s - 0.3, 0.07) * smoothstep_f64(0.14, 0.78, sn) * gb_f64(cs - 0.16, 0.22) * 0.022;
    let tragus = gb_f64(s - 0.44, 0.085) * smoothstep_f64(0.36, 0.94, sn) * gb_f64(cs + 0.14, 0.24) * 0.036;
    let inter_trag = gb_f64(s - 0.42, 0.07) * gb_f64(cs + 0.34, 0.14) * gb_f64(sn - 0.36, 0.28) * 0.02;
    let antitragus = gb_f64(s - 0.46, 0.07) * gb_f64(cs + 0.48, 0.18) * gb_f64(sn - 0.08, 0.28) * 0.026;
    let lobule_pad = smoothstep_f64(-0.24, -0.8, cs) * smoothstep_f64(1.0, 0.32, s) * 0.028;
    [
        antihelix + anti_crura + helix_roll + crus_helix + tragus + antitragus + lobule_pad
            - meatus_pit - concha_bowl - tri_fossa - scapha_valley - inter_trag,
        tri_fossa,
        scapha_valley,
        meatus_pit + concha_bowl,
        helix_roll + lobule_pad,
    ]
}

struct LimbFrame {
    p: [f64; 3],
    t: [f64; 3],
    n: [f64; 3],
    b: [f64; 3],
}

#[allow(clippy::too_many_arguments)]
fn add_limb(
    mb: &mut MeshBuilder,
    pts: &[[f64; 3]],
    n_c: usize,
    n_s: usize,
    ecc: f64,
    focus: f64,
    lim_lvl: i32,
    align_ref: Option<[f64; 3]>,
    a_start: f64,
    a_end: f64,
    t_warp: Option<&dyn Fn(f64) -> f64>,
    join_torso: bool,
    mut rad_fn: impl FnMut(f64, f64, f64, f64) -> [f64; 3],
    mut zone_fn: impl FnMut(f64, f64, f64, f64) -> [f64; 4],
) -> LimbFrame {
    let torso_host = eval_host_frame(0.0, -1.55, 0.0, 1.18, 1.25, 0.56);
    let ad_lvl = lim_lvl.min(subdiv_adaptive_level(1.8, 2.2, ecc, focus, lim_lvl as f64));
    let div = if ad_lvl > 0 { 1.8 } else { 1.0 };
    let c_base = ((n_c as f64 / div).round() as usize).max(10);
    let s_base = ((n_s as f64 / div).round() as usize).max(12);

    let mut cs = Vec::with_capacity(s_base + 1);
    let mut ts = Vec::with_capacity(s_base + 1);
    let mut fn_v = Vec::with_capacity(s_base + 1);
    let mut fb_v = Vec::with_capacity(s_base + 1);
    let mut tv = Vec::with_capacity(s_base + 1);

    for i in 0..=s_base {
        let u = (i as f64) / (s_base as f64);
        let t = t_warp.map_or(u, |f| f(u));
        tv.push(t);
        cs.push(eval_hf_chain3(pts, t, ecc * 0.65, focus, 0.3, false));
    }
    for i in 0..=s_base {
        let a = cs[i.saturating_sub(1)];
        let b = cs[(i + 1).min(s_base)];
        ts.push(nrm3([b[0] - a[0], b[1] - a[1], b[2] - a[2]]));
    }
    let t0 = ts[0];
    let rf = align_ref.unwrap_or(if t0[0].abs() < 0.85 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] });
    let d0 = rf[0] * t0[0] + rf[1] * t0[1] + rf[2] * t0[2];
    let mut n_v = nrm3([rf[0] - t0[0] * d0, rf[1] - t0[1] * d0, rf[2] - t0[2] * d0]);
    if (n_v[0] * n_v[0] + n_v[1] * n_v[1] + n_v[2] * n_v[2]).sqrt() < 0.1 {
        let alt = if t0[0].abs() < 0.85 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        n_v = nrm3(cross_vec(alt, t0));
    }
    fn_v.push(n_v);
    fb_v.push(nrm3(cross_vec(t0, n_v)));

    for i in 1..=s_base {
        let ti = ts[i];
        n_v = bishop_transport(fn_v[i - 1], ti);
        if let Some(ar_ref) = align_ref {
            let dr = ar_ref[0] * ti[0] + ar_ref[1] * ti[1] + ar_ref[2] * ti[2];
            let ar = [ar_ref[0] - ti[0] * dr, ar_ref[1] - ti[1] * dr, ar_ref[2] - ti[2] * dr];
            let al = (ar[0] * ar[0] + ar[1] * ar[1] + ar[2] * ar[2]).sqrt();
            if al > 0.1 {
                let w = if a_start <= 0.0 { 1.0 } else { smoothstep_f64(a_start, a_end, tv[i]) };
                let sg = (n_v[0] * ar[0] + n_v[1] * ar[1] + n_v[2] * ar[2]) / al;
                if sg > 0.0 {
                    n_v = nrm3([
                        mix_f64(n_v[0], ar[0] / al, w),
                        mix_f64(n_v[1], ar[1] / al, w),
                        mix_f64(n_v[2], ar[2] / al, w),
                    ]);
                }
            }
        }
        fn_v.push(n_v);
        fb_v.push(nrm3(cross_vec(ti, n_v)));
    }

    let crease_fn = |_u: f64, v: f64, _t: u8| -> f64 { gb_f64(v - 0.47, 0.04) * 0.55 };
    mb.add_subdiv_grid(
        c_base,
        s_base,
        true,
        |u, v, _j| {
            let s = v * (s_base as f64);
            let i0 = (s.floor() as usize).min(s_base - 1);
            let ft = s - (i0 as f64);
            let ca = cs[i0];
            let cb = cs[i0 + 1];
            let na = fn_v[i0];
            let nb = fn_v[i0 + 1];
            let ba = fb_v[i0];
            let bb = fb_v[i0 + 1];
            let ta = ts[i0];
            let tb = ts[i0 + 1];
            let t_val = mix_f64(tv[i0], tv[i0 + 1], ft);
            let cx = mix_f64(ca[0], cb[0], ft);
            let cy = mix_f64(ca[1], cb[1], ft);
            let cz = mix_f64(ca[2], cb[2], ft);
            let nx = mix_f64(na[0], nb[0], ft);
            let ny = mix_f64(na[1], nb[1], ft);
            let nz = mix_f64(na[2], nb[2], ft);
            let bx = mix_f64(ba[0], bb[0], ft);
            let by = mix_f64(ba[1], bb[1], ft);
            let bz = mix_f64(ba[2], bb[2], ft);
            let tx = mix_f64(ta[0], tb[0], ft);
            let ty = mix_f64(ta[1], tb[1], ft);
            let tz = mix_f64(ta[2], tb[2], ft);
            let ph = u * PI * 2.0;
            let cs_p = ph.cos();
            let sn_p = ph.sin();
            let r_o = rad_fn(t_val, ph, cs_p, sn_p);
            let rx = r_o[0];
            let rz = r_o[1];
            let d_a = r_o[2];
            let mut pt = [
                cx + nx * rx * cs_p + bx * rz * sn_p + tx * d_a,
                cy + ny * rx * cs_p + by * rz * sn_p + ty * d_a,
                cz + nz * rx * cs_p + bz * rz * sn_p + tz * d_a,
            ];
            if join_torso && t_val < 0.08 {
                let (j_pos, _) = join_hyper_focal_mesh(
                    &torso_host,
                    pt,
                    [nx * cs_p + bx * sn_p, ny * cs_p + by * sn_p, nz * cs_p + bz * sn_p],
                    t_val / 0.08,
                    ecc,
                    focus,
                );
                if pt[0] * pt[0] < 2.2 {
                    pt[0] = mix_f64(pt[0], j_pos[0], 0.25);
                    pt[1] = mix_f64(pt[1], j_pos[1], 0.25);
                    pt[2] = mix_f64(pt[2], j_pos[2], 0.25);
                }
            }
            (pt, zone_fn(t_val, ph, cs_p, sn_p))
        },
        6.0,
        ad_lvl,
        Some(&crease_fn),
        ecc,
        focus,
    );

    LimbFrame {
        p: cs[s_base],
        t: ts[s_base],
        n: fn_v[s_base],
        b: fb_v[s_base],
    }
}

fn add_head_cranium_and_neck(mb: &mut MeshBuilder, ecc: f64, focus: f64) {
    let nu = 164usize;
    let nv = 128usize;
    let split_row = 58isize;

    let mut v_lo_b = 0.0_f64;
    let mut v_hi_b = 1.0_f64;
    for _ in 0..16 {
        let mid = 0.5 * (v_lo_b + v_hi_b);
        if eval_hf_chain3(&HEAD_LATHE, mid, ecc * 0.75, focus, 0.32, false)[0] < -0.132 {
            v_lo_b = mid;
        } else {
            v_hi_b = mid;
        }
    }
    let vv_split = 0.5 * (v_lo_b + v_hi_b);
    let split_mask_fn = |p: [f64; 3]| -> bool { p[0].abs() < 0.148 && p[2] > 0.42 };

    // 0: Portrait Head + Neck
    mb.add_surface_grid(
        nu,
        nv,
        true,
        |u, _v, j| {
            let s_u = 2.0 * u - 1.0;
            let foc_u = clamp_f64(focus * 0.72, 0.1, 2.0);
            let u_focused = 0.5 + 0.5 * ((s_u * foc_u.asinh()).sinh() / foc_u.max(1e-4));
            let th = (u_focused - 0.5) * PI * 2.0;
            let c_th = th.cos();
            let s_th = th.sin();
            let cheek_sep = smoothstep_f64(0.3, 0.5, s_th.abs());
            let v_gap = 0.0016 * cheek_sep;
            let vv = if j <= 58 {
                let s = ((58 - j) as f64) / 58.0;
                let s_c = 0.22 * s + 0.78 * s.max(0.0).powf(1.55);
                (vv_split - v_gap) * (1.0 - s_c)
            } else {
                let s = ((j - 59) as f64) / ((nv - 59) as f64);
                let s_c = 0.22 * s + 0.78 * s.max(0.0).powf(1.55);
                (vv_split + v_gap) + (1.0 - vv_split - v_gap) * s_c
            };
            let lat = eval_hf_chain3(&HEAD_LATHE, vv, ecc * 0.75, focus, 0.32, false);
            let y = lat[0];
            let rx = lat[1];
            let rz = lat[2];
            let z_off = lat[3];
            let front_mask = smoothstep_f64(-0.28, 0.88, c_th);
            let side_flat = 1.0 - 0.105 * (s_th * s_th) * smoothstep_f64(-0.32, 0.76, y);
            let jaw_taper = mix_f64(
                1.0,
                0.91,
                smoothstep_f64(0.16, 0.94, c_th) * smoothstep_f64(-0.08, -0.46, y) * (1.0 - smoothstep_f64(-0.48, -0.78, y)),
            );
            let occiput = smoothstep_f64(0.15, -0.95, c_th) * smoothstep_f64(-0.18, 0.42, y) * (1.0 - smoothstep_f64(0.58, 0.96, y));
            let mut px = s_th * rx * side_flat * jaw_taper;
            let mut py = y;
            let mut pz = z_off + c_th * rz - occiput * 0.11;
            pz -= gb_f64(px.abs() - 0.42, 0.082) * gb_f64(py - 0.45, 0.11) * front_mask * 0.020;
            let ear_seat = gb_f64(py - 0.18, 0.115) * gb_f64(pz + 0.048, 0.078) * smoothstep_f64(0.6, 0.9, s_th.abs());
            px *= 1.0 - 0.105 * ear_seat;
            let under_chin_mask = gb_f64(px, 0.28) * smoothstep_f64(-0.38, -0.50, py) * (1.0 - smoothstep_f64(-0.52, -0.68, py)) * front_mask;
            pz -= under_chin_mask * 0.092;

            let mut lip_mask = 0.0;
            let mut cheek_warmth = 0.0;
            let mut cav_ao;
            let mut brow_hair_m = 0.0;

            if c_th > -0.15 {
                let ax = px.abs();
                let asym_side = if px >= 0.0 { 1.0 } else { -1.0 };
                let brow_arc_y = 0.402 + 0.003 * asym_side - 0.022 * ((ax - 0.15) / 0.22) * ((ax - 0.15) / 0.22);
                let brow_gauss = gb_f64(py - brow_arc_y, 0.036) * smoothstep_f64(0.02, 0.12, ax) * smoothstep_f64(0.42, 0.12, ax) * front_mask;
                pz += brow_gauss * 0.064 + gb_f64(ax - 0.14, 0.14) * gb_f64(py - 0.54, 0.08) * front_mask * 0.016;
                pz -= gb_f64(ax, 0.056) * gb_f64(py - 0.355, 0.046) * front_mask * 0.016;
                let ex = ax - 0.205;
                let canthus_tilt = -ex * 0.055 + 0.008 * smoothstep_f64(-0.02, 0.10, ex);
                let ey = py - (0.268 - ex * 0.055);
                let orb_dist2 = (ex * ex) / (0.158 * 0.158) + (ey * ey) / (0.094 * 0.094);
                let orb_recess = (-orb_dist2 * 1.15).exp() * front_mask;
                pz -= orb_recess * 0.118;
                let half_eye_w = 0.112;
                let w_eye = clamp_f64(ex / half_eye_w, -1.0, 1.0);
                let w_sq = (1.0 - w_eye * w_eye).max(0.0);
                let med_bias = 1.0 + 0.16 * smoothstep_f64(0.06, -0.05, ex);
                let upper_edge = 0.268 + canthus_tilt + 0.027 * w_sq.sqrt() * med_bias;
                let lower_edge = 0.268 + canthus_tilt - 0.022 * w_sq.sqrt();
                let open_h = (upper_edge - lower_edge).max(0.002);
                let eye_mid_y = 0.5 * (upper_edge + lower_edge);
                let norm_eye_y = (py - eye_mid_y).abs() / (0.5 * open_h);
                let inside_fissure = smoothstep_f64(1.08, 0.42, norm_eye_y) * smoothstep_f64(1.05, 0.55, ex.abs() / half_eye_w) * front_mask;
                let r_sph2 = (0.106 * 0.106 - ex * ex - ey * ey).max(0.0);
                let eye_front_z = 0.436 + r_sph2.sqrt();
                let eye_dome_shield = smoothstep_f64(0.0, 0.036, r_sph2.sqrt()) * (1.0 - inside_fissure) * front_mask;
                pz = mix_f64(pz, 0.396, inside_fissure * 0.98);
                let u_rim_mask = gb_f64(py - (upper_edge + 0.008), 0.012) * smoothstep_f64(1.12, 0.50, ex.abs() / 0.116) * front_mask;
                let l_rim_mask = gb_f64(py - (lower_edge - 0.008), 0.014) * smoothstep_f64(1.08, 0.46, ex.abs() / 0.110) * front_mask;
                let target_rim_z = eye_front_z + 0.014;
                pz = pz.max(mix_f64(pz, target_rim_z, clamp_f64(u_rim_mask + l_rim_mask * 0.38, 0.0, 1.0)));
                let crease_y = upper_edge + 0.026;
                let lid_crease = gb_f64(py - crease_y, 0.0085) * smoothstep_f64(1.06, 0.50, ex.abs() / 0.112) * front_mask;
                let tear_trough = gb_f64(py - (lower_edge - 0.036), 0.020) * gb_f64(ex + 0.01, 0.082) * front_mask;
                pz -= lid_crease * 0.022 + tear_trough * 0.005;
                pz = pz.max(mix_f64(pz, eye_front_z + 0.006, eye_dome_shield));

                let nose_span_y = smoothstep_f64(0.35, 0.24, py) * smoothstep_f64(-0.02, 0.064, py);
                let nasion_dip = gb_f64(ax, 0.052) * gb_f64(py - 0.305, 0.038) * front_mask;
                let bridge_w = mix_f64(0.032, 0.048, smoothstep_f64(0.29, 0.064, py));
                let nose_slope = mix_f64(0.022, 0.112, smoothstep_f64(0.3, 0.075, py));
                let nose_ridge = gb_f64(ax, bridge_w) * nose_span_y * front_mask;
                let supra_dip = gb_f64(ax, 0.044) * gb_f64(py - 0.115, 0.022) * front_mask;
                let nose_tip = gb_f64(ax, 0.062) * gb_f64(py - 0.064, 0.044) * front_mask;
                let columella = gb_f64(ax, 0.032) * gb_f64(py - 0.022, 0.024) * front_mask;
                let alae = gb_f64(ax - 0.084, 0.038) * gb_f64(py - 0.028, 0.028) * front_mask;
                let alar_crease = gb_f64(ax - 0.114, 0.016) * gb_f64(py - 0.034, 0.028) * front_mask;
                let nostril_pit = gb_f64(ax - 0.048, 0.018) * gb_f64(py - 0.012, 0.014) * front_mask;
                let nasolab = gb_f64(ax - (0.135 + (0.02 - py) * 0.34), 0.018) * smoothstep_f64(0.04, -0.02, py) * smoothstep_f64(-0.17, -0.06, py) * front_mask;
                pz += nose_ridge * nose_slope
                    + nose_tip * 0.056
                    + columella * 0.025
                    + alae * 0.054
                    - nasion_dip * 0.038
                    - supra_dip * 0.005
                    - alar_crease * 0.024
                    - nostril_pit * 0.054
                    - nasolab * 0.006;
                py -= nose_tip * 0.005;

                let cheek = gb_f64(ax - 0.245, 0.125) * gb_f64(py - 0.160, 0.095) * front_mask;
                let sub_malar = gb_f64(ax - 0.275, 0.095) * gb_f64(py + 0.095, 0.085) * front_mask;
                let jaw_angle = gb_f64(ax - 0.340, 0.078) * gb_f64(py + 0.265, 0.082) * front_mask;
                pz += cheek * 0.060 - sub_malar * 0.028 + jaw_angle * 0.052;
                cheek_warmth = clamp_f64(cheek * 0.42 + nose_tip * 0.45 + alae * 0.30, 0.0, 0.80);

                let muzzle = gb_f64(ax, 0.218) * gb_f64(py + 0.135, 0.11) * front_mask;
                let philt_y = smoothstep_f64(-0.006, -0.044, py) * smoothstep_f64(-0.104, -0.060, py) * front_mask;
                pz += muzzle * 0.054 - gb_f64(ax, 0.023) * philt_y * 0.014 + gb_f64(ax - 0.034, 0.019) * philt_y * 0.010;

                let s_lip = clamp_f64(px / 0.158, -1.0, 1.0);
                let as_lip = s_lip.abs();
                let edge_fade = smoothstep_f64(0.28, 0.75, c_th);
                let arch = (1.0 - s_lip * s_lip).max(0.0).powf(0.68);
                let w_z = arch * edge_fade;
                let corner_asym = 0.002 * smoothstep_f64(0.2, 0.9, s_lip);
                let y_seam = -0.132 + corner_asym - 0.0022 * gb_f64(as_lip, 0.18) + 0.003 * gb_f64(as_lip - 0.42, 0.24) + 0.003 * smoothstep_f64(0.72, 1.0, as_lip);
                let cyl_wrap = -0.015 * as_lip * as_lip;
                let mut mouth_part = 0.0;
                if c_th > 0.28 && w_z > 0.0003 && py > -0.235 && py < -0.040 {
                    let is_lo = j <= 58;
                    if is_lo {
                        let h_lo = (0.049 * arch).max(0.004);
                        let u_lo = ((y_seam - py) / h_lo).max(0.0);
                        let lo_pillow = (clamp_f64(u_lo, 0.0, 1.0) * PI).sin() * (0.024 + 0.005 * gb_f64(as_lip - 0.24, 0.24));
                        let mento_dip = -0.009 * gb_f64(u_lo - 1.30, 0.36);
                        let mut z_lip = (lo_pillow + mento_dip + cyl_wrap * smoothstep_f64(1.4, 0.2, u_lo)) * w_z;
                        if j == 58 {
                            py = mix_f64(py, y_seam - 0.002 * arch, w_z);
                            z_lip = (-0.014 * smoothstep_f64(0.92, 0.50, as_lip) + cyl_wrap) * w_z;
                        } else if j == 57 {
                            py += 0.0046 * w_z;
                            z_lip += 0.005 * w_z;
                        }
                        lip_mask = smoothstep_f64(1.14, 0.54, u_lo) * smoothstep_f64(0.03, 0.22, arch) * edge_fade;
                        mouth_part = (if j == 58 { 1.0 } else if j == 57 { 0.35 } else { 0.0 }) * w_z;
                        pz += z_lip;
                    } else {
                        let h_up = ((0.036 + 0.007 * gb_f64(as_lip - 0.26, 0.16) - 0.005 * gb_f64(as_lip, 0.12)) * arch).max(0.004);
                        let u_up = ((py - y_seam) / h_up).max(0.0);
                        let bow_ridge = (0.007 + 0.002 * gb_f64(as_lip - 0.26, 0.18)) * gb_f64(u_up - 0.85, 0.42);
                        let up_slope = mix_f64(0.004, 0.009, clamp_f64(u_up, 0.0, 1.0)) * smoothstep_f64(1.35, 0.85, u_up);
                        let tub = 0.006 * gb_f64(as_lip, 0.16) * smoothstep_f64(0.9, 0.1, u_up);
                        let mut z_lip = (bow_ridge.max(up_slope) + tub + cyl_wrap * smoothstep_f64(1.4, 0.2, u_up)) * w_z;
                        if j == 59 {
                            py = mix_f64(py, y_seam + 0.002 * arch, w_z);
                            z_lip = (-0.014 * smoothstep_f64(0.92, 0.50, as_lip) + cyl_wrap) * w_z;
                        } else if j == 60 {
                            py -= 0.0046 * w_z;
                            z_lip += 0.006 * w_z;
                        }
                        lip_mask = smoothstep_f64(1.14, 0.54, u_up) * smoothstep_f64(0.03, 0.22, arch) * edge_fade;
                        mouth_part = (if j == 59 { 1.0 } else if j == 60 { 0.35 } else { 0.0 }) * w_z;
                        pz += z_lip;
                    }
                }
                let corner_dimple = gb_f64(ax - 0.184, 0.024) * gb_f64(py + 0.132, 0.022) * front_mask;
                let mentum = gb_f64(ax, 0.125) * gb_f64(py + 0.315, 0.056) * front_mask;
                pz += -corner_dimple * 0.004 - gb_f64(py + 0.228, 0.026) * gb_f64(ax, 0.135) * front_mask * 0.020 + mentum * 0.068;
                py -= mentum * 0.008;
                let brow_y = 0.392 + 0.003 * asym_side - 0.022 * ((ax - 0.19) / 0.20) * ((ax - 0.19) / 0.20) + 0.020 * gb_f64(ax - 0.24, 0.068);
                let brow_h = mix_f64(0.019, 0.0095, smoothstep_f64(0.09, 0.37, ax));
                brow_hair_m = clamp_f64(gb_f64(py - brow_y, brow_h) * smoothstep_f64(0.075, 0.140, ax) * smoothstep_f64(0.40, 0.26, ax) * front_mask * 0.98, 0.0, 1.0);
                let lash_ao = gb_f64(py - upper_edge, 0.010).max(gb_f64(py - lower_edge, 0.007) * 0.22) * smoothstep_f64(1.08, 0.62, ex.abs() / 0.112) * front_mask;
                cav_ao = clamp_f64(
                    1.0 - orb_recess * 0.16
                        - lid_crease * 0.24
                        - lash_ao * 0.68
                        - inside_fissure * 0.42
                        - nostril_pit * 0.90
                        - alar_crease * 0.24
                        - mouth_part * 0.22
                        - corner_dimple * 0.08
                        - under_chin_mask * 0.24,
                    0.18,
                    1.0,
                );
            } else {
                cav_ao = clamp_f64(1.0 - occiput * 0.12, 0.72, 1.0);
            }

            if py < -0.42 {
                let ax = px.abs();
                let scm_x = mix_f64(0.055, 0.245, smoothstep_f64(-0.98, -0.48, py));
                let scm = gb_f64(ax - scm_x, 0.042) * smoothstep_f64(-1.02, -0.8, py) * (1.0 - smoothstep_f64(-0.58, -0.44, py)) * smoothstep_f64(-0.1, 0.7, c_th);
                let adams_apple = gb_f64(ax, 0.042) * gb_f64(py + 0.56, 0.044) * front_mask;
                let pit = gb_f64(ax, 0.052) * gb_f64(py + 0.97, 0.054) * front_mask;
                let clav = gb_f64(py + 1.02 - 0.042 * smoothstep_f64(0.1, 0.55, ax), 0.036)
                    * smoothstep_f64(0.06, 0.16, ax)
                    * (1.0 - smoothstep_f64(0.45, 0.64, ax))
                    * front_mask;
                pz += scm * 0.044 + adams_apple * 0.024 + clav * 0.050 - pit * 0.052;
                cav_ao *= 1.0 - pit * 0.34;
            }
            let widow_peak = 0.005 * (-((s_th / 0.16).powi(2))).exp() * smoothstep_f64(0.5, 0.95, c_th);
            let rec = 0.009 * (-((s_th.abs() - 0.46) * 3.0).powi(2)).exp() * smoothstep_f64(0.22, 0.88, c_th);
            let sb = 0.070 * (-((c_th - 0.26) * 3.6).powi(2)).exp() * smoothstep_f64(0.75, 0.98, s_th.abs());
            let hairline_y = 0.655 - widow_peak + rec - sb - 0.20 * smoothstep_f64(0.38, -0.65, c_th);
            let scalp_mask = smoothstep_f64(hairline_y - 0.024, hairline_y + 0.08, py) * 0.12;
            brow_hair_m = brow_hair_m.max(scalp_mask);
            cav_ao *= 1.0 - smoothstep_f64(hairline_y - 0.015, hairline_y + 0.075, py) * 0.10;
            ([px, py, pz], [lip_mask, cheek_warmth, cav_ao, brow_hair_m])
        },
        0.0,
        split_row,
        Some(&split_mask_fn),
    );
}

fn add_head_eyes_hair_ears_oral(mb: &mut MeshBuilder, ecc: f64, focus: f64) {
    // 1: Eyes
    for side in [-1.0_f64, 1.0_f64] {
        let eye_cx = side * 0.205;
        let eye_cy = 0.268;
        let eye_cz = 0.436;
        mb.add_surface_grid(
            36,
            28,
            true,
            |u, v, _| {
                let phi = u * PI * 2.0;
                let theta = v * PI;
                let cornea_bulge = 0.012 * smoothstep_f64(0.46, 0.0, theta);
                let rad = 0.104 + cornea_bulge;
                (
                    [
                        eye_cx + rad * theta.sin() * phi.cos(),
                        eye_cy + rad * theta.sin() * phi.sin(),
                        eye_cz + rad * theta.cos(),
                    ],
                    [theta / PI, side * 0.5 + 0.5, cornea_bulge / 0.012, 0.0],
                )
            },
            1.0,
            -1,
            None,
        );
    }

    // 2: Layered 3D Swept Hair Cap + Soft Crown Locks + Upper Eyelashes
    let hair_eval = |th: f64, v: f64| -> ([f64; 3], f64, f64, f64, f64) {
        let c_th = th.cos();
        let s_th = th.sin();
        let widow_dip = 0.004 * (-((s_th / 0.16).powi(2))).exp() * smoothstep_f64(0.5, 0.95, c_th);
        let part_dip = 0.005 * (-((s_th - 0.26) * 3.2).powi(2)).exp() * smoothstep_f64(0.05, 0.92, c_th);
        let asym_sweep = 0.004 * smoothstep_f64(-0.4, 0.5, s_th) * smoothstep_f64(0.3, 0.9, c_th);
        let temple_recede = 0.009 * (-((s_th.abs() - 0.46) * 3.0).powi(2)).exp() * smoothstep_f64(0.22, 0.88, c_th);
        let temple_sideburn = 0.072 * (-((c_th - 0.26) * 3.6).powi(2)).exp() * smoothstep_f64(0.75, 0.98, s_th.abs());
        let ear_arch = 0.044 * (-((c_th + 0.02) * 3.0).powi(2)).exp() * smoothstep_f64(0.62, 0.98, s_th.abs());
        let tuft = (-0.003 * (th * 3.0).cos() + 0.002 * (th * 7.0).sin()) * smoothstep_f64(0.35, 0.95, c_th) * smoothstep_f64(0.24, 0.0, v);
        let v_start = 0.792 - widow_dip - part_dip + asym_sweep + temple_recede - temple_sideburn + ear_arch - 0.185 * smoothstep_f64(0.38, -0.65, c_th) + tuft;
        let v_spl = mix_f64(clamp_f64(v_start, 0.50, 0.87), 1.0, smoothstep_f64(0.0, 1.0, v));
        let prof = eval_hf_chain3(&HEAD_LATHE, v_spl, ecc * 0.75, focus, 0.32, false);
        let y = prof[0];
        let side_flat = 1.0 - 0.105 * (s_th * s_th) * smoothstep_f64(-0.32, 0.76, y);
        let occiput = smoothstep_f64(0.15, -0.95, c_th) * smoothstep_f64(-0.18, 0.42, y) * (1.0 - smoothstep_f64(0.58, 0.96, y));
        let front_sweep = smoothstep_f64(-0.25, 0.72, c_th) * smoothstep_f64(0.14, 0.62, v) * (1.0 - smoothstep_f64(0.84, 1.0, v));
        let side_taper = mix_f64(0.36, 1.0, smoothstep_f64(0.18, 0.64, v) * smoothstep_f64(-0.35, 0.55, c_th));
        let lock = (0.005 * (th * 14.0 + v * 6.5).sin()
            + 0.003 * (th * 26.0 - v * 11.0).cos()
            + 0.0015 * (th * 42.0 + v * 15.0).sin())
            * smoothstep_f64(0.14, 0.44, v)
            * (v * PI * 0.90).sin();
        let part_groove = 0.007
            * (-((s_th - 0.26) * 5.2).powi(2)).exp()
            * smoothstep_f64(0.0, 0.72, c_th)
            * smoothstep_f64(0.14, 0.42, v)
            * smoothstep_f64(0.94, 0.52, v);
        let base_vol = (0.072 + 0.014 * front_sweep) * side_taper * smoothstep_f64(0.01, 0.88, v) * (1.0 - 0.14 * smoothstep_f64(0.74, 1.0, v));
        let front_bump = gb_f64((s_th * prof[1]).abs() - 0.14, 0.14)
            * gb_f64(y - 0.54, 0.08)
            * smoothstep_f64(-0.28, 0.88, c_th)
            * 0.016;
        let offset = mix_f64(-0.008, base_vol, smoothstep_f64(0.0, 0.24, v)) + 0.003 * smoothstep_f64(0.08, 0.30, v) + lock * 0.60 - part_groove;
        let rx = prof[1] * side_flat + offset * smoothstep_f64(0.002, 0.14, prof[1]);
        let rz = prof[2] + offset * smoothstep_f64(0.002, 0.14, prof[2]) + front_bump;
        let root_ao = mix_f64(0.86, 1.0, smoothstep_f64(0.0, 0.26, v))
            * (1.0 - smoothstep_f64(0.025, 0.0, (s_th - 0.26).abs()) * smoothstep_f64(0.14, 0.45, v) * 0.18);
        (
            [
                s_th * rx,
                y + 0.022 * smoothstep_f64(0.08, 0.95, v) + 0.008 * (v * PI).sin(),
                prof[3] + c_th * rz - occiput * 0.118,
            ],
            root_ao,
            part_groove / 0.007,
            s_th,
            c_th,
        )
    };
    mb.add_surface_grid(
        136,
        72,
        true,
        |u, v, _| {
            let th = (u - 0.5) * PI * 2.0;
            let (p, root_ao, p_grv, _sth, _cth) = hair_eval(th, v);
            (p, [u, v, root_ao, p_grv])
        },
        2.0,
        -1,
        None,
    );

    // Delicate 3D Upper Eyelashes rooted directly inside the upper lid margin (Part 2.0, w=0.80 flag)
    for side in [-1.0_f64, 1.0_f64] {
        mb.add_surface_grid(
            24,
            4,
            false,
            |u, v, _| {
                let ex = mix_f64(-0.094, 0.104, u);
                let w_eye = clamp_f64(ex / 0.112, -1.0, 1.0);
                let w_sq = (1.0 - w_eye * w_eye).max(0.0);
                let canthus_tilt = -ex * 0.055 + 0.008 * smoothstep_f64(-0.02, 0.10, ex);
                let med_bias = 1.0 + 0.16 * smoothstep_f64(0.06, -0.05, ex);
                let y_edge = 0.268 + canthus_tilt + 0.027 * w_sq.sqrt() * med_bias;
                let ey_rel = y_edge - (0.268 - ex * 0.055);
                let r_sph = (0.106 * 0.106 - ex * ex - ey_rel * ey_rel).max(0.0).sqrt();
                let z_rim = 0.436 + r_sph + 0.004;
                let clump = 0.72 + 0.28 * (u * PI * 22.0).sin().abs();
                let env = smoothstep_f64(0.0, 0.22, u) * smoothstep_f64(1.0, 0.86, u);
                let lash_len = mix_f64(0.008, 0.015, smoothstep_f64(-0.07, 0.08, ex)) * env * clump;
                let curl = v * v;
                let x = side * (0.205 + ex + 0.004 * v * smoothstep_f64(-0.02, 0.10, ex));
                let y = y_edge - 0.001 + lash_len * (0.34 * v + 0.36 * curl);
                let z = z_rim + lash_len * (0.94 * v - 0.14 * curl);
                ([x, y, z], [u, v, 0.15, 0.80])
            },
            2.0,
            -1,
            None,
        );
    }

    // 3: Ears
    for side in [-1.0_f64, 1.0_f64] {
        mb.add_surface_grid(
            64,
            44,
            true,
            |u, v, _| {
                let ang = -side * u * PI * 2.0;
                let cs = ang.cos();
                let sn = ang.sin();
                let rad_scale = mix_f64(0.62, 1.06, smoothstep_f64(-0.88, 0.5, cs))
                    - 0.12 * (-((sn - 0.85) * 2.4).powi(2)).exp() * smoothstep_f64(-0.5, 0.4, cs);
                let (r_norm, d_x, cav_sh, rel4) = if v <= 0.64 {
                    let s = v / 0.64;
                    let rel = ear_relief(s, cs, sn);
                    (
                        s.max(0.0).powf(0.9),
                        rel[0],
                        clamp_f64(0.1 + 0.9 * smoothstep_f64(0.06, 0.56, s) - rel[1] * 8.5 - rel[2] * 7.5 - rel[3] * 6.0, 0.1, 1.0),
                        rel[4],
                    )
                } else {
                    let t = (v - 0.64) / 0.36;
                    let r0 = ear_relief(1.0, cs, sn);
                    let rim_x = r0[0];
                    let rear_m = smoothstep_f64(0.35, -0.45, sn);
                    (
                        mix_f64(1.0, 0.48, smoothstep_f64(0.18, 1.0, t)) + 0.014 * ((t * 2.2).min(1.0) * PI).sin() * rear_m,
                        mix_f64(rim_x, -0.024, smoothstep_f64(0.0, 1.0, t)),
                        mix_f64(1.0, 0.54, smoothstep_f64(0.15, 0.85, t) * rear_m),
                        r0[4],
                    )
                };
                let r_local = r_norm * rad_scale;
                let loc_y = r_local * 0.192 * cs;
                let loc_z = r_local * 0.126 * sn - loc_y * 0.27;
                let posterior_flare = (0.088 * smoothstep_f64(0.32, -0.84, sn)
                    + 0.018 * smoothstep_f64(-0.3, 0.58, cs) * smoothstep_f64(0.32, -0.62, sn))
                    * r_norm.max(0.0).powf(0.85);
                let front_s = if v <= 0.64 { v / 0.64 } else { 1.0 };
                let ant_feather = smoothstep_f64(0.3, 0.96, sn) * smoothstep_f64(0.62, 1.0, front_s);
                let skull_base_x = 0.482 - 0.01 * smoothstep_f64(-0.2, 0.92, cs) - 0.022 * ant_feather;
                let skull_seat_x = if v <= 0.64 {
                    skull_base_x
                } else {
                    mix_f64(skull_base_x, 0.402, smoothstep_f64(0.05, 1.0, (v - 0.64) / 0.36))
                };
                let ex = side * (skull_seat_x + posterior_flare + d_x);
                let ey = 0.18 + loc_y;
                let ez = -0.042 + loc_z;
                let ear_thinness = clamp_f64(
                    smoothstep_f64(0.55, 0.94, if v <= 0.64 { front_s } else { 0.72 }) * 0.65
                        + smoothstep_f64(-0.2, -0.82, cs) * 0.35,
                    0.0,
                    1.0,
                );
                ([ex, ey, ez], [cav_sh, ear_thinness, clamp_f64(rel4 * 16.0, 0.0, 1.0), smoothstep_f64(-0.25, -0.82, cs)])
            },
            3.0,
            -1,
            None,
        );
    }

    // 5: Oral interior (upper/lower teeth, tongue, oral vault)
    mb.add_surface_grid(
        56,
        16,
        false,
        |u, v, _| {
            let a = (u - 0.5) * 1.72;
            let tooth_u = a * 3.85;
            let tooth_phase = tooth_u.rem_euclid(1.0) - 0.5;
            let gum_mask = smoothstep_f64(0.66, 0.86, v);
            let central_mul = 1.0 + 0.22 * gb_f64(a, 0.22);
            let tooth_convex = (0.0046 * (1.0 - 4.0 * tooth_phase * tooth_phase)
                - 0.0048 * (-((tooth_phase.abs() - 0.5).powi(2) * 90.0)).exp())
                * (1.0 - gum_mask);
            let tooth_scallop = (1.0 - 3.6 * tooth_phase * tooth_phase).max(0.0).powf(0.65) * 0.0038 * central_mul * (1.0 - v);
            let tx = 0.136 * a.sin();
            let tz = 0.584 - 0.072 * (1.0 - a.cos()) + tooth_convex + gum_mask * 0.004;
            let ty = mix_f64(-0.144 - tooth_scallop, -0.088, v);
            ([tx, ty, tz], [0.0, u, v, tooth_phase])
        },
        5.0,
        -1,
        None,
    );
    mb.add_surface_grid(
        56,
        16,
        false,
        |u, v, _| {
            let a = (u - 0.5) * 1.66;
            let tooth_u = a * 4.10;
            let tooth_phase = tooth_u.rem_euclid(1.0) - 0.5;
            let gum_mask = smoothstep_f64(0.32, 0.12, v);
            let tooth_convex = (0.0040 * (1.0 - 4.0 * tooth_phase * tooth_phase)
                - 0.0042 * (-((tooth_phase.abs() - 0.5).powi(2) * 90.0)).exp())
                * (1.0 - gum_mask);
            let tooth_scallop = (1.0 - 3.6 * tooth_phase * tooth_phase).max(0.0).powf(0.65) * 0.0032 * v;
            let tx = 0.130 * a.sin();
            let tz = 0.568 - 0.068 * (1.0 - a.cos()) + tooth_convex + gum_mask * 0.004;
            let ty = mix_f64(-0.184, -0.143 + tooth_scallop, v);
            ([tx, ty, tz], [1.0, u, v, tooth_phase])
        },
        5.0,
        -1,
        None,
    );
    mb.add_surface_grid(
        28,
        22,
        false,
        |u, v, _| {
            let s = u * 2.0 - 1.0;
            let tip_taper = smoothstep_f64(0.0, 0.24, v) * 0.35 + 0.65;
            let tx = s * 0.118 * tip_taper * (1.0 - (1.0 - v) * 0.45).max(0.05).sqrt();
            let tz = mix_f64(0.564, 0.435, v);
            let arch = (1.0 - s * s * 0.70).max(0.0).sqrt();
            let sulcus = -0.0055 * gb_f64(s, 0.22) * smoothstep_f64(0.10, 0.65, v);
            let ty = -0.168 + 0.025 * arch * (v * PI * 0.90).sin() + sulcus;
            ([tx, ty, tz], [2.0, u, v, s])
        },
        5.0,
        -1,
        None,
    );
    mb.add_surface_grid(
        32,
        20,
        false,
        |u, v, _| {
            let a = (u - 0.5) * 2.18;
            ([0.218 * a.sin(), mix_f64(-0.195, -0.088, v), 0.432 + 0.072 * (1.0 - a.cos())], [3.0, u, v, 0.0])
        },
        5.0,
        -1,
        None,
    );
}

fn add_torso_core_and_tee(mb: &mut MeshBuilder, ecc: f64, focus: f64, s_lvl: i32, lim_lvl: i32) {
    // 6: Torso, belt, buckle, tee collar, overshirt panels, pockets, folded collar, buttons, sleeves & hands
    let torso_crease_exact = |u: f64, v: f64, _t: u8| -> f64 {
        let b_edge = gb_f64(v - 0.166, 0.008) + gb_f64(v - 0.208, 0.008);
        let b_box = if (u - 0.5).abs() < 0.028 && (0.155..=0.218).contains(&v) { 0.75 } else { 0.0 };
        clamp_f64((b_edge * 0.72).max(b_box), 0.0, 0.85)
    };
    mb.add_subdiv_grid(
        44,
        32,
        true,
        |u, v, _| {
            let t = eval_torso(u, v, ecc, focus);
            let z2 = if t.buckle_m > 0.5 {
                0.95
            } else if t.belt_m > 0.3 {
                0.65
            } else if t.t_loop > 0.5 {
                0.2
            } else {
                0.0
            };
            let z3 = if (v - 0.168).abs() < 0.004 || (v - 0.206).abs() < 0.004 {
                t.belt_m * 0.28
            } else {
                0.0
            };
            (t.p, [t.cav_ao, mix_f64(3.0, 2.0, smoothstep_f64(0.202, 0.218, v)), z2, z3])
        },
        6.0,
        s_lvl,
        Some(&torso_crease_exact),
        ecc,
        focus,
    );

    let tee_crease = |_u: f64, v: f64, _t: u8| -> f64 { gb_f64(v - 0.5, 0.08) * 0.45 };
    mb.add_subdiv_grid(
        28,
        6,
        true,
        |u, v, _| {
            let th_u = (u - 0.5) * PI * 2.0;
            let v_tee = 0.854 - 0.022 * th_u.cos().max(0.0);
            let base = eval_torso(u, v_tee, ecc, focus);
            let ang = (v - 0.30) * PI * 1.12;
            let rib = (u * PI * 2.0 * 44.0).cos() * 0.0012 * ang.max(0.0).sin();
            let out = 0.002 + 0.0085 * ang.cos() + rib;
            let dy = -0.003 + 0.018 * ang.sin();
            (
                [base.p[0] + base.s_th * out, base.p[1] + dy, base.p[2] + base.c_th * out],
                [0.76 + 0.22 * ang.max(0.0).sin(), 2.0, 1.0, 0.0],
            )
        },
        6.0,
        lim_lvl,
        Some(&tee_crease),
        ecc,
        focus,
    );
}

fn eval_shirt_panel(side: f64, u2: f64, v2: f64, ecc: f64, focus: f64) -> ([f64; 3], f64, f64, f64, f64, f64, f64, f64, f64) {
    let v = mix_f64(0.17, 0.854, v2);
    let flare = smoothstep_f64(0.60, 0.854, v) * 0.022;
    let u = if side < 0.0 {
        mix_f64(0.0, 0.454 - flare, u2)
    } else {
        mix_f64(0.546 + flare, 1.0, u2)
    };
    let base = eval_torso(u, v, ecc, focus);
    let open_dist = if side < 0.0 { 1.0 - u2 } else { u2 };
    let hem_dist = v2;
    let edge_roll = smoothstep_f64(0.0, 0.048, open_dist);
    let hem_roll = smoothstep_f64(0.0, 0.04, hem_dist);
    let lapel_roll = smoothstep_f64(0.64, 0.854, v) * smoothstep_f64(0.16, 0.0, open_dist) * 0.010;
    let diag_pull = 0.011 * ((u * 16.0 + v * 13.0) * 1.1).sin() * smoothstep_f64(0.5, 0.80, v) * smoothstep_f64(0.08, 0.3, open_dist);
    let asym_hang = 0.015 * (u * 13.0 + side * 1.3).sin() * smoothstep_f64(0.38, 0.0, v2);
    let pucker = (v * 110.0 + side).sin() * 0.0020 * smoothstep_f64(0.14, 0.0, open_dist);
    let extra = (base.drape * 0.85 + base.ax_cr * 0.65) * smoothstep_f64(0.08, 0.35, open_dist)
        + 0.022 * smoothstep_f64(0.42, 0.0, v2)
        + diag_pull
        + asym_hang
        + lapel_roll
        + pucker;
    let out = (0.012 + 0.042 * edge_roll) * hem_roll + extra;
    let pos = [base.p[0] + base.s_th * out, base.p[1] + out * 0.06, base.p[2] + base.c_th * out];
    (pos, u, v, open_dist, hem_dist, edge_roll, hem_roll, out, diag_pull)
}

fn eval_shirt_at_uv(side: f64, u: f64, v: f64, ecc: f64, focus: f64) -> ([f64; 3], [f64; 3]) {
    let to_u2v2 = |uu: f64, vv: f64| -> (f64, f64) {
        let v2 = clamp_f64((vv - 0.17) / 0.684, 0.0, 1.0);
        let flare = smoothstep_f64(0.60, 0.854, vv) * 0.022;
        let u2 = if side < 0.0 {
            uu / (0.454 - flare).max(0.05)
        } else {
            let u_min = 0.546 + flare;
            (uu - u_min) / (1.0 - u_min).max(0.05)
        };
        (clamp_f64(u2, 0.0, 1.0), v2)
    };
    let (u2, v2) = to_u2v2(u, v);
    let p = eval_shirt_panel(side, u2, v2, ecc, focus).0;
    let du = 0.0018 * if side < 0.0 { 1.0 } else { -1.0 };
    let dv = 0.0022;
    let (u2u, v2u) = to_u2v2(u + du, v);
    let (u2v, v2v) = to_u2v2(u, v + dv);
    let pu = eval_shirt_panel(side, u2u, v2u, ecc, focus).0;
    let pv = eval_shirt_panel(side, u2v, v2v, ecc, focus).0;
    let tu = [pu[0] - p[0], pu[1] - p[1], pu[2] - p[2]];
    let tv = [pv[0] - p[0], pv[1] - p[1], pv[2] - p[2]];
    // Check outward sign (+z on torso front)
    let mut n = nrm3(if side < 0.0 { cross_vec(tv, tu) } else { cross_vec(tu, tv) });
    if n[2] < 0.0 {
        n = [-n[0], -n[1], -n[2]];
    }
    (p, n)
}

fn add_btn(mb: &mut MeshBuilder, p0: [f64; 3], b_n: [f64; 3], r_b: f64, bo: f64) {
    let b_u = nrm3(cross_vec([0.0, 1.0, 0.0], b_n));
    let b_v = cross_vec(b_n, b_u);
    mb.add_surface_grid(
        14,
        7,
        true,
        |u2, v2, _| {
            let th = u2 * PI * 2.0;
            let cs = th.cos();
            let sn = th.sin();
            let (r, h) = if v2 < 0.35 {
                (r_b, mix_f64(bo - 0.008, bo + 0.004, v2 / 0.35))
            } else if v2 < 0.6 {
                let k = (v2 - 0.35) / 0.25;
                (mix_f64(r_b, 0.74 * r_b, k), mix_f64(bo + 0.004, bo + 0.009, k))
            } else {
                let k = (v2 - 0.6) / 0.4;
                (mix_f64(0.74 * r_b, 0.001, k), mix_f64(bo + 0.009, bo + 0.001, k))
            };
            (
                [
                    p0[0] + (b_u[0] * cs + b_v[0] * sn) * r + b_n[0] * h,
                    p0[1] + (b_u[1] * cs + b_v[1] * sn) * r + b_n[1] * h,
                    p0[2] + (b_u[2] * cs + b_v[2] * sn) * r + b_n[2] * h,
                ],
                [0.78 + 0.22 * smoothstep_f64(0.05, 0.35, v2), 1.0, 0.0, 1.0],
            )
        },
        6.0,
        -1,
        None,
    );
}

fn add_torso_overshirt_and_pockets(mb: &mut MeshBuilder, ecc: f64, focus: f64, s_lvl: i32, lim_lvl: i32) {
    for side in [-1.0_f64, 1.0_f64] {
        let sh_crease = |u: f64, v: f64, _t: u8| -> f64 {
            clamp_f64(gb_f64(if side < 0.0 { 1.0 - u } else { u }, 0.04).max(gb_f64(v - 0.86, 0.04)) * 0.75, 0.0, 0.8)
        };
        mb.add_subdiv_grid(
            18,
            26,
            false,
            |u2, v2, _| {
                let (pos, _u, v, open_dist, hem_dist, edge_roll, hem_roll, _out, _dp) =
                    eval_shirt_panel(side, u2, v2, ecc, focus);
                let yoke_seam = gb_f64(v - 0.76, 0.011) * 0.72 * edge_roll;
                let mut hole = 0.0_f64;
                let mut h_lip = 0.0_f64;
                if side < 0.0 {
                    for bv in [0.7, 0.56, 0.42, 0.28] {
                        hole = hole.max(gb_f64(v - bv, 0.0034) * smoothstep_f64(0.058, 0.044, open_dist) * smoothstep_f64(0.016, 0.028, open_dist));
                        h_lip = h_lip.max(gb_f64(v - bv, 0.0075) * smoothstep_f64(0.062, 0.046, open_dist) * smoothstep_f64(0.014, 0.026, open_dist));
                    }
                }
                let st = clamp_f64(
                    (gb_f64(open_dist - 0.014, 0.008) + gb_f64(open_dist - 0.068, 0.009)) * hem_roll
                        + gb_f64(hem_dist - 0.038, 0.009) * edge_roll
                        + yoke_seam
                        + h_lip * 0.55,
                    0.0,
                    1.0,
                );
                let w_val = mix_f64(st * 0.30, 0.5, smoothstep_f64(0.16, 0.58, hole));
                let ao = clamp_f64(
                    0.64 + 0.36 * edge_roll - 0.22 * gb_f64(open_dist - 0.048, 0.038) - 0.16 * yoke_seam - 0.46 * hole,
                    0.18,
                    1.0,
                );
                (pos, [ao, 1.0, 0.25, w_val])
            },
            6.0,
            s_lvl,
            Some(&sh_crease),
            ecc,
            focus,
        );

        let u_cp = 0.5 + side * 0.104;
        // Chest pocket 1: Dark recessed interior cavity
        mb.add_subdiv_grid(
            12,
            8,
            false,
            |u2, v2, _| {
                let u = u_cp + (u2 - 0.5) * 0.060;
                let v = mix_f64(0.618, 0.684, v2);
                let (p, n) = eval_shirt_at_uv(side, u, v, ecc, focus);
                let h = 0.0022 + 0.0018 * (u2 * PI).sin();
                (
                    [p[0] + n[0] * h, p[1] + n[1] * h, p[2] + n[2] * h],
                    [0.12 + 0.10 * smoothstep_f64(0.0, 1.0, v2), 1.0, 0.35, 0.0],
                )
            },
            6.0,
            lim_lvl,
            None,
            ecc,
            focus,
        );

        // Chest pocket 2: 3D sewn mitered pouch with box pleat & double-turned top lip
        let pouch_crease = |u2: f64, v2: f64, _t: u8| -> f64 {
            let seam = u2.min(1.0 - u2).min(v2);
            clamp_f64(gb_f64(seam, 0.05).max(gb_f64(v2 - 0.91, 0.04)) * 0.72, 0.0, 0.8)
        };
        mb.add_subdiv_grid(
            24,
            24,
            false,
            |u2, v2, _| {
                let cut = if v2 < 0.17 { (1.0 - v2 / 0.17) * 0.19 } else { 0.0 };
                let u_eff = mix_f64(cut, 1.0 - cut, u2);
                let u = u_cp + (u_eff - 0.5) * 0.070;
                let seam_d = u2.min(1.0 - u2).min(v2);
                let wall_lift = smoothstep_f64(0.0, 0.11, seam_d);
                let (v, h_raw) = if v2 <= 0.91 {
                    let vv = mix_f64(0.486, 0.668, v2 / 0.91);
                    let vr = v2 / 0.91;
                    let pleat = 0.0046 * gb_f64((u_eff - 0.5).abs() - 0.11, 0.065) - 0.0026 * gb_f64(u_eff - 0.5, 0.036);
                    let puff = 0.0085 * (u2 * PI).sin() * smoothstep_f64(0.0, 0.52, vr) * (1.0 - smoothstep_f64(0.84, 1.0, vr));
                    (vv, 0.022 + puff + pleat)
                } else {
                    let kt = (v2 - 0.91) / 0.09;
                    let vv = mix_f64(0.668, 0.663, smoothstep_f64(0.0, 1.0, kt));
                    (vv, mix_f64(0.024, 0.006, smoothstep_f64(0.15, 1.0, kt)))
                };
                let h = mix_f64(0.0014, h_raw, wall_lift);
                let (p, n) = eval_shirt_at_uv(side, u, v, ecc, focus);
                let seam_ao = smoothstep_f64(0.0, 0.10, seam_d);
                let under_flap = smoothstep_f64(0.64, 0.90, v2) * 0.44;
                let rim_tuck_ao = smoothstep_f64(0.92, 1.0, v2) * 0.48;
                let bar_tack = (gb_f64(u2 - 0.11, 0.022) + gb_f64(u2 - 0.89, 0.022)) * gb_f64(v2 - 0.87, 0.020);
                let st = clamp_f64(
                    (gb_f64(seam_d - 0.135, 0.012) * smoothstep_f64(0.08, 0.12, seam_d)) * (1.0 - smoothstep_f64(0.89, 0.95, v2))
                        + gb_f64(v2 - 0.855, 0.012) * smoothstep_f64(0.09, 0.14, u2.min(1.0 - u2))
                        + bar_tack,
                    0.0,
                    1.0,
                );
                let ao = clamp_f64(0.32 + 0.68 * seam_ao - under_flap - rim_tuck_ao, 0.14, 1.0);
                (
                    [p[0] + n[0] * h, p[1] + n[1] * h, p[2] + n[2] * h],
                    [ao, 1.0, 0.35, st * 0.30],
                )
            },
            6.0,
            lim_lvl,
            Some(&pouch_crease),
            ecc,
            focus,
        );

        // Chest pocket 3: Physically overhanging 3D pointed workwear flap
        let eval_chest_flap = |u2: f64, v2: f64| -> ([f64; 3], [f64; 3], f64) {
            let ue = (u2 - 0.5).abs() * 2.0;
            let v_bot = 0.630 - 0.035 * (1.0 - ue.powf(1.35));
            let v = mix_f64(v_bot, 0.692, v2);
            let u = u_cp + (u2 - 0.5) * 0.073;
            let edge = u2.min(1.0 - u2).min(v2);
            let edge_bevel = smoothstep_f64(0.0, 0.12, edge);
            let hinge_tuck = smoothstep_f64(0.84, 1.0, v2);
            let h_body = 0.033 + 0.005 * (u2 * PI).sin() + 0.003 * (1.0 - ue);
            let h_lip = mix_f64(0.024, h_body, edge_bevel);
            let h = mix_f64(h_lip, 0.0022, hinge_tuck);
            let (p, n) = eval_shirt_at_uv(side, u, v, ecc, focus);
            ([p[0] + n[0] * h, p[1] + n[1] * h, p[2] + n[2] * h], n, edge)
        };
        let flap_crease = |u2: f64, v2: f64, _t: u8| -> f64 {
            let edge = u2.min(1.0 - u2).min(v2);
            clamp_f64(gb_f64(edge, 0.06).max(gb_f64(v2 - 0.96, 0.04)) * 0.78, 0.0, 0.85)
        };
        mb.add_subdiv_grid(
            24,
            16,
            false,
            |u2, v2, _| {
                let (pos, _n, edge) = eval_chest_flap(u2, v2);
                let rim_ao = mix_f64(0.44, 1.0, smoothstep_f64(0.0, 0.11, edge));
                let bhole = gb_f64(u2 - 0.5, 0.028) * gb_f64(v2 - 0.34, 0.038);
                let st = clamp_f64(
                    gb_f64(edge - 0.115, 0.014) * smoothstep_f64(0.07, 0.10, edge)
                        + gb_f64(v2 - 0.91, 0.016) * smoothstep_f64(0.06, 0.11, u2.min(1.0 - u2)),
                    0.0,
                    1.0,
                );
                let w_val = mix_f64(st * 0.30, 0.5, smoothstep_f64(0.35, 0.72, bhole));
                (
                    pos,
                    [clamp_f64(rim_ao * (1.0 - 0.14 * smoothstep_f64(0.86, 1.0, v2) - 0.42 * bhole), 0.18, 1.0), 1.0, 0.35, w_val],
                )
            },
            6.0,
            lim_lvl,
            Some(&flap_crease),
            ecc,
            focus,
        );

        // Chest pocket flap button seated cleanly on the evaluated 3D flap surface
        let (btn_f_p, btn_f_n, _) = eval_chest_flap(0.5, 0.36);
        add_btn(mb, btn_f_p, btn_f_n, 0.028, 0.007);

        // Lower hip workwear patch pocket: dark recessed mouth + 3D sewn mitered pouch
        let u_hip = 0.5 + side * 0.120;
        mb.add_subdiv_grid(
            12,
            8,
            false,
            |u2, v2, _| {
                let u = u_hip + (u2 - 0.5) * 0.072;
                let v = mix_f64(0.320, 0.368, v2);
                let (p, n) = eval_shirt_at_uv(side, u, v, ecc, focus);
                let h = 0.0022 + 0.0015 * (u2 * PI).sin();
                (
                    [p[0] + n[0] * h, p[1] + n[1] * h, p[2] + n[2] * h],
                    [0.12 + 0.10 * v2, 1.0, 0.35, 0.0],
                )
            },
            6.0,
            lim_lvl,
            None,
            ecc,
            focus,
        );
        mb.add_subdiv_grid(
            24,
            20,
            false,
            |u2, v2, _| {
                let cut = if v2 < 0.18 { (1.0 - v2 / 0.18) * 0.20 } else { 0.0 };
                let u_eff = mix_f64(cut, 1.0 - cut, u2);
                let u = u_hip + (u_eff - 0.5) * 0.080;
                let seam_d = u2.min(1.0 - u2).min(v2);
                let wall_lift = smoothstep_f64(0.0, 0.10, seam_d);
                let (v, h_raw) = if v2 <= 0.89 {
                    let vv = mix_f64(0.214, 0.366, v2 / 0.89);
                    let vr = v2 / 0.89;
                    let puff = 0.009 * (u2 * PI).sin() * smoothstep_f64(0.0, 0.5, vr) * (1.0 - smoothstep_f64(0.84, 1.0, vr));
                    let drape = 0.003 * ((u2 * 5.0 + vr * 4.0).sin()) * smoothstep_f64(0.15, 0.85, vr);
                    (vv, 0.020 + puff + drape)
                } else {
                    let kt = (v2 - 0.89) / 0.11;
                    let vv = mix_f64(0.366, 0.361, smoothstep_f64(0.0, 1.0, kt));
                    (vv, mix_f64(0.023, 0.0055, smoothstep_f64(0.15, 1.0, kt)))
                };
                let h = mix_f64(0.0014, h_raw, wall_lift);
                let (p, n) = eval_shirt_at_uv(side, u, v, ecc, focus);
                let seam_ao = smoothstep_f64(0.0, 0.10, seam_d);
                let lip_ao = smoothstep_f64(0.90, 1.0, v2) * 0.45;
                let bar_tack = (gb_f64(u2 - 0.11, 0.022) + gb_f64(u2 - 0.89, 0.022)) * gb_f64(v2 - 0.84, 0.018);
                let st = clamp_f64(
                    gb_f64(seam_d - 0.135, 0.012) * smoothstep_f64(0.08, 0.12, seam_d) * (1.0 - smoothstep_f64(0.88, 0.94, v2))
                        + gb_f64(v2 - 0.825, 0.012) * smoothstep_f64(0.09, 0.14, u2.min(1.0 - u2))
                        + bar_tack,
                    0.0,
                    1.0,
                );
                let ao = clamp_f64(0.32 + 0.68 * seam_ao - lip_ao - gb_f64(v2 - 0.86, 0.03) * 0.18, 0.14, 1.0);
                (
                    [p[0] + n[0] * h, p[1] + n[1] * h, p[2] + n[2] * h],
                    [ao, 1.0, 0.35, st * 0.30],
                )
            },
            6.0,
            lim_lvl,
            Some(&pouch_crease),
            ecc,
            focus,
        );
    }
}

fn add_torso_collar_and_front_buttons(mb: &mut MeshBuilder, ecc: f64, focus: f64, s_lvl: i32, lim_lvl: i32) {
    // Two-part tailored workwear collar: (A) snug collar stand + (B) crisp turned-down pointed collar leaf
    let stand_crease = |_u: f64, v: f64, _t: u8| -> f64 { gb_f64(v - 0.88, 0.06) * 0.65 };
    mb.add_subdiv_grid(
        32,
        8,
        false,
        |u2, v2, _| {
            let u_t = 0.562 + u2 * 0.876;
            let end_dist = u2.min(1.0 - u2);
            let tip_taper = smoothstep_f64(0.0, 0.20, end_dist);
            let v_surf = mix_f64(0.854, 0.872, v2);
            let base = eval_torso(u_t, v_surf, ecc, focus);
            let out = mix_f64(0.016, 0.030, (v2 * PI).sin()) * tip_taper;
            let dy = mix_f64(-0.004, 0.044 * tip_taper, v2);
            let ao = clamp_f64(0.62 + 0.34 * v2 - 0.18 * smoothstep_f64(0.75, 1.0, v2), 0.38, 1.0);
            ([base.p[0] + base.s_th * out, base.p[1] + dy, base.p[2] + base.c_th * out], [ao, 1.0, 0.88, 0.0])
        },
        6.0,
        lim_lvl,
        Some(&stand_crease),
        ecc,
        focus,
    );

    let col_crease = |_u: f64, v: f64, _t: u8| -> f64 { gb_f64(v - 0.35, 0.06).max(gb_f64(v - 0.96, 0.04)) * 0.72 };
    mb.add_subdiv_grid(
        36,
        14,
        false,
        |u2, v2, _| {
            let end_dist = u2.min(1.0 - u2);
            let tip_m = smoothstep_f64(0.20, 0.0, end_dist);
            let tip_pinch = smoothstep_f64(0.10, 0.0, end_dist);
            let spread_u = 0.018 * tip_m * v2 * if u2 < 0.5 { -1.0 } else { 1.0 };
            let u_t = 0.562 + u2 * 0.876 + spread_u;
            let v_surf = if v2 <= 0.35 {
                mix_f64(0.870, 0.862, v2 / 0.35)
            } else {
                let k = (v2 - 0.35) / 0.65;
                mix_f64(0.862, mix_f64(0.818, 0.795, tip_m), k.powf(1.06))
            };
            let base = eval_torso(u_t, v_surf, ecc, focus);
            let out = if v2 <= 0.35 {
                let k = v2 / 0.35;
                mix_f64(0.018 * smoothstep_f64(0.0, 0.16, end_dist), 0.078, smoothstep_f64(0.0, 1.0, k))
            } else {
                let k = (v2 - 0.35) / 0.65;
                mix_f64(0.078, mix_f64(0.068, 0.024, tip_m), k)
            } * mix_f64(1.0, 0.90, tip_pinch * (1.0 - v2));
            let dy = if v2 <= 0.35 {
                let k = v2 / 0.35;
                mix_f64(0.044 * smoothstep_f64(0.0, 0.20, end_dist), 0.072 * mix_f64(0.60, 1.0, tip_m), k)
            } else {
                let k = (v2 - 0.35) / 0.65;
                mix_f64(0.072 * mix_f64(0.60, 1.0, tip_m), mix_f64(0.026, 0.016, tip_m), k)
            };
            let roll_fold = gb_f64(v2 - 0.35, 0.04);
            let edge_st = gb_f64(v2 - 0.90, 0.022).max(gb_f64(end_dist - 0.022, 0.012) * smoothstep_f64(0.28, 0.45, v2));
            let st = clamp_f64(edge_st, 0.0, 1.0);
            let under_sh = smoothstep_f64(0.32, 0.0, v2) * 0.24 + smoothstep_f64(0.86, 1.0, v2) * 0.18;
            let ao = clamp_f64(0.96 - under_sh - roll_fold * 0.10, 0.42, 1.0);
            ([base.p[0] + base.s_th * out, base.p[1] + dy, base.p[2] + base.c_th * out], [ao, 1.0, 0.92, st * 0.30])
        },
        6.0,
        s_lvl,
        Some(&col_crease),
        ecc,
        focus,
    );

    for bv in [0.70, 0.56, 0.42, 0.28] {
        let (p0, n0) = eval_shirt_at_uv(1.0, 0.562, bv, ecc, focus);
        add_btn(mb, p0, n0, 0.026, 0.006);
    }
}

fn add_sleeve_for_side(mb: &mut MeshBuilder, ecc: f64, focus: f64, lim_lvl: i32, side: f64) {
        let is_r = side > 0.0;
        let s_pts = if is_r {
            [[0.86, -1.24, -0.04], [1.18, -1.34, -0.05], [1.40, -1.98, -0.06], [1.42, -2.56, 0.04], [1.30, -2.62, 0.20], [1.18, -2.58, 0.34]]
        } else {
            [[-0.86, -1.24, -0.04], [-1.18, -1.36, -0.05], [-1.40, -2.00, -0.05], [-1.40, -2.60, 0.03], [-1.28, -2.66, 0.18], [-1.16, -2.64, 0.32]]
        };
        let sleeve_rad = |v: f64, ph: f64, cs: f64, sn: f64| -> [f64; 3] {
            let t_sp = if v <= 0.91 { v / 0.91 } else { 1.0 - ((v - 0.91) / 0.09) * 0.14 };
            let in_fold = if v > 0.91 { (v - 0.91) / 0.09 } else { 0.0 };
            let in_elbow = smoothstep_f64(-0.1, 0.75, cs) * gb_f64(t_sp - 0.64, 0.11);
            let elbow_fold = (0.016 * (t_sp * 48.0 + cs * 1.4).sin() + 0.007 * (t_sp * 96.0).sin()) * in_elbow;
            let sag = (-sn).max(0.0) * 0.012 * smoothstep_f64(0.22, 0.65, t_sp);
            let cuff_slit = -0.004 * gb_f64(cs + 0.95, 0.12) * smoothstep_f64(0.66, 0.88, v);
            let cuff_crease = gb_f64(v - 0.71, 0.012) * -0.006;
            let band = smoothstep_f64(0.715, 0.75, v) * (1.0 - smoothstep_f64(0.905, 0.925, v));
            let mid_fold = gb_f64(v - 0.815, 0.01) * 0.005;
            let crumple = 0.0045 * (ph * 5.0 + v * 9.0).cos() * band;
            let hem_lip = 0.0055 * gb_f64(v - 0.904, 0.012);
            let delt = 0.012 * gb_f64(t_sp - 0.18, 0.12);
            let r_base = mix_f64(0.15, 0.250, smoothstep_f64(0.0, 0.22, t_sp)) - 0.042 * smoothstep_f64(0.30, 1.0, t_sp);
            let r_out = r_base + delt + sag + elbow_fold + cuff_crease + cuff_slit + band * 0.028 + mid_fold + crumple + hem_lip;
            let r = mix_f64(r_out, 0.166, smoothstep_f64(0.2, 0.95, in_fold));
            let z_scale = mix_f64(0.92, 0.93, smoothstep_f64(0.0, 0.28, t_sp));
            [r, r * z_scale, 0.0]
        };
        let slv = add_limb(
            mb,
            &s_pts,
            38,
            44,
            ecc,
            focus,
            lim_lvl,
            None,
            0.45,
            0.85,
            None,
            true,
            sleeve_rad,
            |v, _ph, cs, _sn| {
                let t_sp = if v <= 0.91 { v / 0.91 } else { 1.0 - ((v - 0.91) / 0.09) * 0.14 };
                let in_elbow = smoothstep_f64(-0.1, 0.75, cs) * gb_f64(t_sp - 0.64, 0.11);
                let elbow_ao = 0.24 * in_elbow * (-(t_sp * 48.0).sin()).max(0.0);
                let tier1 = gb_f64(v - 0.715, 0.015) * 0.45;
                let tier2 = gb_f64(v - 0.805, 0.012) * 0.3;
                let rev_band = smoothstep_f64(0.77, 0.8, v) * (1.0 - smoothstep_f64(0.905, 0.925, v));
                [
                    clamp_f64(mix_f64(0.95, 0.08, smoothstep_f64(0.89, 0.97, v)) - tier1 - tier2 - elbow_ao, 0.08, 1.0),
                    1.0,
                    mix_f64(0.4, 0.62, rev_band),
                    clamp_f64(gb_f64(v - 0.745, 0.012) * 0.32 + gb_f64(v - 0.89, 0.008) * 0.22, 0.0, 0.4),
                ]
            },
        );
        // Evaluate flush cuff button position & normal directly on the outer cuff frame
        let cuff_p = eval_hf_chain3(&s_pts, 0.84 / 0.91, ecc * 0.65, focus, 0.3, false);
        let cuff_p2 = eval_hf_chain3(&s_pts, (0.84_f64 / 0.91 + 0.015).min(1.0), ecc * 0.65, focus, 0.3, false);
        let c_t = nrm3([cuff_p2[0] - cuff_p[0], cuff_p2[1] - cuff_p[1], cuff_p2[2] - cuff_p[2]]);
        let c_b = nrm3(cross_vec(c_t, slv.n));
        let ph_btn = if is_r { 0.48 } else { PI - 0.48 };
        let cs_b = ph_btn.cos();
        let sn_b = ph_btn.sin();
        let rad_b = sleeve_rad(0.84, ph_btn, cs_b, sn_b);
        let b_pos = [
            cuff_p[0] + slv.n[0] * rad_b[0] * cs_b + c_b[0] * rad_b[1] * sn_b,
            cuff_p[1] + slv.n[1] * rad_b[0] * cs_b + c_b[1] * rad_b[1] * sn_b,
            cuff_p[2] + slv.n[2] * rad_b[0] * cs_b + c_b[2] * rad_b[1] * sn_b,
        ];
        let b_nrm = nrm3([b_pos[0] - cuff_p[0], b_pos[1] - cuff_p[1], b_pos[2] - cuff_p[2]]);
        add_btn(mb, b_pos, b_nrm, 0.025, 0.0045);
}

fn add_arm_for_side(mb: &mut MeshBuilder, ecc: f64, focus: f64, lim_lvl: i32, side: f64) -> LimbFrame {
    let is_r = side > 0.0;
    let knk_cs = [0.66, 0.22, -0.21, -0.62];
        let a0 = if is_r {
            [[0.86, -1.24, -0.04], [1.18, -1.34, -0.05], [1.40, -1.98, -0.06], [1.42, -2.56, 0.04], [1.30, -2.62, 0.20], [1.10, -2.50, 0.50], [0.84, -2.38, 0.82]]
        } else {
            [[-0.86, -1.24, -0.04], [-1.18, -1.36, -0.05], [-1.40, -2.00, -0.05], [-1.40, -2.60, 0.03], [-1.28, -2.66, 0.18], [-1.06, -2.54, 0.48], [-0.80, -2.44, 0.78]]
        };
        let w_dir = nrm3([a0[6][0] - a0[5][0], a0[6][1] - a0[5][1], a0[6][2] - a0[5][2]]);
        let a_pts = [
            a0[0],
            a0[1],
            a0[2],
            a0[3],
            a0[4],
            a0[5],
            a0[6],
            [a0[6][0] + w_dir[0] * 0.22, a0[6][1] + w_dir[1] * 0.22 - 0.003, a0[6][2] + w_dir[2] * 0.22],
            [a0[6][0] + w_dir[0] * 0.44, a0[6][1] + w_dir[1] * 0.44 - 0.010, a0[6][2] + w_dir[2] * 0.44],
        ];
        let a_align = if is_r { [0.56, 0.75, 0.35] } else { [-0.24, 0.90, 0.36] };
        let g_val = if is_r { 1.2 } else { 0.75 };

        let p_crease = |tp: f64, cs: f64, back_s: f64| -> f64 {
            let pm = smoothstep_f64(-0.18, -0.72, back_s) * smoothstep_f64(0.08, 0.18, tp) * (1.0 - smoothstep_f64(0.84, 0.94, tp));
            let hr = gb_f64(tp - (0.68 + cs * 0.04), 0.015) * smoothstep_f64(0.45, -0.78, cs);
            let hd = gb_f64(tp - (0.55 - cs * 0.06), 0.014) * smoothstep_f64(-0.62, 0.62, cs);
            let lf = gb_f64(cs - (0.16 + (0.62 - tp) * 0.72), 0.072) * smoothstep_f64(0.64, 0.52, tp) * smoothstep_f64(0.12, 0.22, tp);
            let ft = 0.55 * gb_f64(cs, 0.045) * smoothstep_f64(0.16, 0.28, tp) * smoothstep_f64(0.7, 0.56, tp);
            let rasc = (gb_f64(tp - 0.03, 0.014) + 0.8 * gb_f64(tp - 0.09, 0.014))
                * smoothstep_f64(-0.1, -0.65, back_s)
                * smoothstep_f64(-0.02, 0.03, tp)
                * (1.0 - smoothstep_f64(0.16, 0.24, tp));
            ((hr + hd * 0.90 + lf + ft) * pm + rasc * 0.75).min(1.0)
        };
        let arm_warp = |v: f64| -> f64 {
            if v <= 0.34 { (v / 0.34) * 0.56 } else { 0.56 + ((v - 0.34) / 0.66) * 0.44 }
        };
        add_limb(
            mb,
            &a_pts,
            60,
            116,
            ecc,
            focus,
            lim_lvl,
            Some(a_align),
            0.3,
            0.62,
            Some(&arm_warp),
            true,
            |t, ph, cs, sn| {
                let back_s = -side * sn;
                let tp = clamp_f64((t - 0.72) / 0.28, 0.0, 1.0);
                let in_slv = mix_f64(0.54, 1.0, smoothstep_f64(0.32, 0.51, t));
                let cuff_neck = 1.0 - 0.02 * gb_f64(t - 0.465, 0.06);
                let br_rd = 0.012 * gb_f64(t - 0.54, 0.078) * smoothstep_f64(0.15, 0.85, cs) * smoothstep_f64(-0.3, 0.45, back_s);
                let fore = 0.024 * gb_f64(t - 0.555, 0.095) * (1.0 + 0.10 * cs) + br_rd;
                let wr_grv = -0.002 * gb_f64(t - 0.685, 0.042) * smoothstep_f64(-0.2, -0.8, back_s) * smoothstep_f64(0.45, 0.0, cs.abs());
                let ulnar = 0.002 * gb_f64(t - 0.69, 0.032) * smoothstep_f64(0.18, 0.75, back_s) * smoothstep_f64(0.05, 0.72, -cs);
                let rad_st = 0.002 * gb_f64(t - 0.69, 0.032) * smoothstep_f64(0.1, 0.65, back_s) * smoothstep_f64(0.1, 0.7, cs);
                let r_base = (mix_f64(0.19, 0.122, smoothstep_f64(0.26, 0.70, t)) * cuff_neck + fore + wr_grv + ulnar + rad_st) * in_slv;
                let w_flat = smoothstep_f64(0.56, 0.76, t);
                let rx_w = r_base * mix_f64(1.0, 1.06, w_flat);
                let rz_w = r_base * (1.0 - 0.34 * w_flat);
                let pm_o = smoothstep_f64(0.06, 0.34, tp);
                let t_flare = smoothstep_f64(0.0, 0.74, tp);
                let u_cap_x = clamp_f64((tp - 0.80) / 0.20, 0.0, 1.0);
                let end_cap_x = (1.0 - u_cap_x * u_cap_x).max(0.0).sqrt();
                let u_cap_z = clamp_f64((tp - 0.80) / 0.20, 0.0, 1.0);
                let end_cap_z = (1.0 - u_cap_z * u_cap_z).max(0.0).powf(0.65);
                let sq_palm = 1.0 + 0.03 * (0.5 - 0.5 * (ph * 4.0).cos()) * smoothstep_f64(0.28, 0.74, tp) * smoothstep_f64(0.98, 0.88, tp);
                let heel = 0.004 * gb_f64(tp - 0.16, 0.075) * smoothstep_f64(0.0, -0.65, back_s) * pm_o;
                let thenar = 0.015 * gb_f64(tp - 0.40, 0.24) * smoothstep_f64(-0.08, 0.74, cs) * smoothstep_f64(0.32, -0.72, back_s) * pm_o;
                let hypo = 0.004 * gb_f64(tp - 0.38, 0.19) * smoothstep_f64(-0.08, -0.78, cs) * smoothstep_f64(-0.05, -0.72, back_s) * pm_o * (1.0 - smoothstep_f64(0.55, 0.78, tp));
                let palm_cup = -0.007 * gb_f64(tp - 0.50, 0.18) * smoothstep_f64(0.55, 0.0, cs.abs()) * smoothstep_f64(-0.18, -0.78, back_s) * pm_o;
                let d_int = 0.004 * gb_f64(tp - 0.46, 0.16) * smoothstep_f64(0.24, 0.78, cs) * smoothstep_f64(0.1, 0.65, back_s) * pm_o;
                let mut ext_ten = 0.0;
                let mut knk = 0.0;
                let d_s = smoothstep_f64(0.16, 0.74, back_s);
                for j in 0..4 {
                    let c_k = knk_cs[j];
                    let c_t = c_k * mix_f64(0.44, 1.0, smoothstep_f64(0.04, 0.76, tp));
                    let t_o = if j == 3 { 0.065 } else if j == 2 { 0.020 } else { 0.0 };
                    ext_ten += gb_f64(cs - c_t, 0.095);
                    knk += gb_f64(cs - c_k, 0.130) * gb_f64(tp - (0.86 - t_o), 0.075);
                }
                let tendon = (ext_ten * 0.0040 - 0.0005) * gb_f64(tp - 0.46, 0.24) * d_s * pm_o;
                let knk_m = knk * 0.0050 * d_s;
                let root_seal = smoothstep_f64(0.0, 0.06, t);
                let rx_taper = 1.0 - 0.08 * smoothstep_f64(-0.25, -0.95, cs) * smoothstep_f64(0.55, 0.94, tp);
                let rz_palm = mix_f64(0.046, 0.039, smoothstep_f64(0.62, 0.88, tp));
                let rx = (mix_f64(rx_w, 0.162, t_flare) * sq_palm * rx_taper * root_seal * end_cap_x).max(0.0003);
                let rz = ((mix_f64(rz_w, rz_palm, t_flare) * sq_palm + heel + thenar + hypo + palm_cup + d_int + tendon + knk_m) * root_seal * end_cap_z).max(0.0003);
                let dist_reach = (-0.014 * (cs - 0.14) * (cs - 0.14) - 0.026 * smoothstep_f64(-0.18, -0.88, cs))
                    * smoothstep_f64(0.45, 0.95, tp)
                    * (0.35 + 0.65 * end_cap_x);
                [rx, rz, dist_reach]
            },
            |t, _ph, cs, sn| {
                let back_s = -side * sn;
                let tp = clamp_f64((t - 0.72) / 0.28, 0.0, 1.0);
                let mut t_val = 0.0;
                for vc in [0.44, 0.005, -0.415] {
                    t_val += gb_f64(cs - vc * mix_f64(0.46, 1.0, smoothstep_f64(0.04, 0.78, tp)), 0.075);
                }
                t_val = clamp_f64(t_val, 0.0, 1.0) * gb_f64(tp - 0.50, 0.22) * smoothstep_f64(0.15, 0.7, back_s) * 0.08;
                let p_cr = p_crease(tp, cs, back_s) * 0.34 + gb_f64(tp - 0.88, 0.022) * smoothstep_f64(-0.15, -0.75, back_s) * 0.03;
                let cup_ao = 0.11 * gb_f64(tp - 0.52, 0.22) * smoothstep_f64(0.65, 0.0, cs.abs()) * smoothstep_f64(-0.12, -0.75, back_s);
                let sub_knk = 0.02 * smoothstep_f64(0.70, 0.90, tp) * smoothstep_f64(-0.12, -0.75, back_s);
                let cuff_ao = gb_f64(t - 0.472, 0.038) * 0.52 + gb_f64(t - 0.165, 0.04) * 0.06;
                [
                    clamp_f64(1.0 - cuff_ao - t_val - p_cr - cup_ao - sub_knk, 0.54, 1.0),
                    0.0,
                    smoothstep_f64(0.45, 0.72, t) * g_val,
                    clamp_f64(0.12 * gb_f64(t - 0.52, 0.06) + 0.22 * smoothstep_f64(0.18, 0.86, tp), 0.0, 0.44),
                ]
            },
        )
}

fn add_hand_fingers_and_thumb(mb: &mut MeshBuilder, ecc: f64, focus: f64, lim_lvl: i32, side: f64, arm: &LimbFrame) {
    let is_r = side > 0.0;
    let g_val = if is_r { 1.2 } else { 0.75 };
    let f_lens = [0.465, 0.515, 0.480, 0.380];
    let f_rads = [0.038, 0.040, 0.037, 0.031];
    let f_lats = [0.114, 0.039, -0.036, -0.104];
    let f_a0 = [-0.015, -0.002, -0.015, -0.038];
    let f_arch = [0.003, 0.007, 0.003, -0.006];
    let f_conv = [0.012, 0.003, -0.012, -0.026];
    let f_roll: [f64; 4] = [0.09, 0.01, -0.08, -0.16];
        let h_f = arm.t;
        let h_u = arm.n;
        let h_d = [-side * arm.b[0], -side * arm.b[1], -side * arm.b[2]];
        let h_pt = |a: f64, b: f64, c: f64| -> [f64; 3] {
            [
                arm.p[0] + h_f[0] * a + h_u[0] * b + h_d[0] * c,
                arm.p[1] + h_f[1] * a + h_u[1] * b + h_d[1] * c,
                arm.p[2] + h_f[2] * a + h_u[2] * b + h_d[2] * c,
            ]
        };

        let mut add_web = |pa: [f64; 3], pb: [f64; 3], pc: [f64; 3], pd: [f64; 3], n_u: usize, n_v: usize, gw: f64, sag: f64| {
            let qa = if is_r { pb } else { pa };
            let qb = if is_r { pa } else { pb };
            let qc = if is_r { pd } else { pc };
            let qd = if is_r { pc } else { pd };
            mb.add_surface_grid(
                n_u,
                n_v,
                false,
                |u, v, _| {
                    let p0 = mix_f64(qa[0], qb[0], u);
                    let p1 = mix_f64(qa[1], qb[1], u);
                    let p2 = mix_f64(qa[2], qb[2], u);
                    let r0 = mix_f64(qc[0], qd[0], u);
                    let r1 = mix_f64(qc[1], qd[1], u);
                    let r2 = mix_f64(qc[2], qd[2], u);
                    let sm = smoothstep_f64(0.0, 0.25, u) * smoothstep_f64(1.0, 0.75, u);
                    let crest = (v * PI).sin();
                    let f_out = crest * (0.009 - (u * PI).sin() * sag);
                    (
                        [mix_f64(p0, r0, v) + h_f[0] * f_out, mix_f64(p1, r1, v) + h_f[1] * f_out, mix_f64(p2, r2, v) + h_f[2] * f_out],
                        [clamp_f64(0.86 + 0.12 * sm + 0.04 * crest - 0.05 * (1.0 - crest), 0.74, 1.0), 0.0, gw, 0.30 + 0.20 * crest],
                    )
                },
                6.0,
                -1,
                None,
            );
        };

        let add_nail = |mb: &mut MeshBuilder, ctrl: &[[f64; 3]], s_a: f64, s_b: f64, rad: f64, n_ref: [f64; 3], d_ref: [f64; 3], gw: f64, lun_w: f64, w_arc: f64| {
            let pa = eval_hf_chain3(ctrl, s_a, ecc * 0.45, focus, 0.35, false);
            let pb = eval_hf_chain3(ctrl, s_b, ecc * 0.45, focus, 0.35, false);
            let t0 = nrm3([pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]]);
            let dt = n_ref[0] * t0[0] + n_ref[1] * t0[1] + n_ref[2] * t0[2];
            let n_x = nrm3([n_ref[0] - t0[0] * dt, n_ref[1] - t0[1] * dt, n_ref[2] - t0[2] * dt]);
            let d_z = cross_vec(n_x, t0);
            let sgn_d = if d_z[0] * d_ref[0] + d_z[1] * d_ref[1] + d_z[2] * d_ref[2] >= 0.0 { 1.0 } else { -1.0 };
            let n_z = [d_z[0] * sgn_d, d_z[1] * sgn_d, d_z[2] * sgn_d];
            let ls = if d_z[0] * n_z[0] + d_z[1] * n_z[1] + d_z[2] * n_z[2] >= 0.0 { 1.0 } else { -1.0 };
            mb.add_surface_grid(
                20,
                22,
                false,
                |u, v, _| {
                    let th = ls * (u - 0.5) * w_arc;
                    let u_e = u * 2.0 - 1.0;
                    let u4 = u_e * u_e * u_e * u_e;
                    let v_curve = mix_f64(0.03 + 0.14 * u_e * u_e, 0.96 - 0.08 * u_e * u_e, v);
                    let s_t = mix_f64(s_a, s_b, v_curve);
                    let c0 = eval_hf_chain3(ctrl, s_t, ecc * 0.45, focus, 0.35, false);
                    let tu = clamp_f64((s_t - 0.85) / 0.15, 0.0, 1.0);
                    let tip_f = (tu * PI * 0.5).cos().max(0.45).powf(0.55);
                    let r_s = rad * (1.0 - 0.16 * s_t) * 0.94 * mix_f64(1.0, tip_f, 0.45);
                    let l_r = r_s * 0.78 * th.sin();
                    let d_r = r_s * 0.97 * th.cos()
                        + 0.0012 * (v * PI).sin()
                        - 0.0028 * smoothstep_f64(0.18, 0.0, v)
                        + 0.0008 * smoothstep_f64(0.84, 1.0, v)
                        - 0.0012 * smoothstep_f64(0.92, 1.0, v)
                        - 0.0036 * u4;
                    (
                        [c0[0] + n_x[0] * l_r + n_z[0] * d_r, c0[1] + n_x[1] * l_r + n_z[1] * d_r, c0[2] + n_x[2] * l_r + n_z[2] * d_r],
                        [clamp_f64(0.97 - 0.12 * u4 - 0.10 * smoothstep_f64(0.16, 0.0, v), 0.78, 1.0), -1.0, gw, lun_w],
                    )
                },
                6.0,
                -1,
                None,
            );
        };

        for k in 0..3 {
            let a1 = f_a0[k] - 0.042;
            let a2 = f_a0[k + 1] - 0.042;
            let l1 = f_lats[k] - f_rads[k] * 0.58;
            let l2 = f_lats[k + 1] + f_rads[k + 1] * 0.58;
            let ar1 = f_arch[k];
            let ar2 = f_arch[k + 1];
            add_web(
                h_pt(a1, l1, ar1 + 0.004 + f_rads[k] * 0.56),
                h_pt(a2, l2, ar2 + 0.004 + f_rads[k + 1] * 0.56),
                h_pt(a1 + 0.072, l1, ar1 + 0.004 - f_rads[k] * 0.56),
                h_pt(a2 + 0.072, l2, ar2 + 0.004 - f_rads[k + 1] * 0.56),
                16,
                16,
                g_val,
                0.006,
            );
        }
        // Full sculpted first webspace (purlicue) anchoring thumb proximal seamlessly into index MCP
        add_web(
            h_pt(-0.22, 0.105, -0.014),
            h_pt(-0.075, 0.128, -0.004),
            h_pt(-0.20, 0.125, -0.036),
            h_pt(-0.02, 0.186, -0.078),
            22,
            22,
            g_val,
            0.007,
        );

        let f_warp = |v: f64| -> f64 {
            if v <= 0.56 {
                (v / 0.56) * 0.72
            } else {
                let u = (v - 0.56) / 0.44;
                0.72 + (1.0 - (1.0 - u).powf(1.65)) * 0.28
            }
        };
        let f_lun = [0.76, 0.68, 0.34, 0.14];
        let f_arc = [1.24, 1.22, 1.18, 1.14];

        for k in 0..4 {
            let l0 = f_lats[k];
            let fl = f_lens[k];
            let fr = f_rads[k];
            let a0_k = f_a0[k];
            let ar = f_arch[k];
            let cv = f_conv[k];
            let sp = (1.5 - k as f64) * 0.012 - (k as f64) * 0.004;
            let a1 = (if is_r { 0.115 } else { 0.195 }) + (if is_r { 0.088 } else { 0.092 }) * (k as f64);
            let a2 = (if is_r { 0.220 } else { 0.365 }) + (if is_r { 0.130 } else { 0.125 }) * (k as f64);
            let a3 = 0.65 * a2;
            let l1 = fl * 0.44;
            let l2 = fl * 0.30;
            let l3 = fl * 0.24;
            let cr = f_roll[k].cos();
            let sr = f_roll[k].sin();
            let f_u = [h_u[0] * cr - h_d[0] * sr, h_u[1] * cr - h_d[1] * sr, h_u[2] * cr - h_d[2] * sr];
            let f_d = [h_d[0] * cr + h_u[0] * sr, h_d[1] * cr + h_u[1] * sr, h_d[2] * cr + h_u[2] * sr];
            let p_mcp = [a0_k, l0, ar];
            let d1 = p_mcp[0] + l1 * a1.cos();
            let y1 = l0 + cv * 0.42;
            let z1 = ar - l1 * a1.sin();
            let d2 = d1 + l2 * (a1 + a2).cos();
            let y2 = l0 + cv * 0.76;
            let z2 = z1 - l2 * (a1 + a2).sin();
            let d3 = d2 + l3 * (a1 + a2 + a3).cos();
            let y3 = l0 + sp + cv;
            let z3 = z2 - l3 * (a1 + a2 + a3).sin();
            let p0 = h_pt(a0_k - 0.140, l0 * 0.92, ar * 0.65);
            let p_mcp_pt = h_pt(a0_k, l0, ar + 0.005);
            let p1 = h_pt(d1, y1, z1);
            let p2 = h_pt(d2, y2, z2);
            let p3 = h_pt(d3, y3, z3);
            let f_ctrl = [p0, p_mcp_pt, p1, p2, p3];
            let mut f_pts = Vec::with_capacity(26);
            for m in 0..=25 {
                let s = (m as f64) / 25.0;
                f_pts.push(eval_hf_chain3(&f_ctrl, s, ecc * 0.45, focus, 0.35, false));
            }
            add_limb(
                mb,
                &f_pts,
                32,
                76,
                ecc,
                focus,
                lim_lvl,
                Some(f_u),
                0.0,
                1.0,
                Some(&f_warp),
                false,
                |t, ph, cs, sn| {
                    let back_s = -side * sn;
                    let sq = 1.0 + 0.028 * (ph * 4.0).cos() * smoothstep_f64(0.18, 0.36, t);
                    let d_tap = 1.0 - 0.062 * smoothstep_f64(0.0, 0.72, back_s) * smoothstep_f64(0.18, 0.38, t);
                    let waist = -0.0014 * gb_f64(t - 0.34, 0.075) - 0.0011 * gb_f64(t - 0.64, 0.058);
                    let web = 0.0042 * gb_f64(t - 0.20, 0.055) * (1.0 + 0.20 * smoothstep_f64(-0.1, -0.7, back_s));
                    let ext_slip = 0.0016 * gb_f64(cs, 0.30) * smoothstep_f64(0.14, 0.26, t) * (1.0 - smoothstep_f64(0.42, 0.52, t)) * smoothstep_f64(0.35, 0.85, back_s);
                    let mcp_rx_flare = 0.009 * smoothstep_f64(0.34, 0.06, t);
                    let mcp_rz_flare = 0.006 * smoothstep_f64(0.34, 0.06, t);
                    let root_seal = smoothstep_f64(0.0, 0.05, t);
                    let cond_w = 0.0028 * gb_f64(t - 0.50, 0.045) + 0.0022 * gb_f64(t - 0.78, 0.038);
                    let knk = 0.0034 * gb_f64(t - 0.50, 0.048) + 0.0026 * gb_f64(t - 0.78, 0.042);
                    let pulp = (0.0040 * gb_f64(t - 0.32, 0.082) + 0.0040 * gb_f64(t - 0.64, 0.058) + 0.0080 * gb_f64(t - 0.895, 0.052))
                        * smoothstep_f64(-0.05, -0.75, back_s);
                    let v_cr = -(0.0022 * (gb_f64(t - 0.485, 0.012) + 0.85 * gb_f64(t - 0.520, 0.012))
                        + 0.0022 * gb_f64(t - 0.78, 0.012)
                        + 0.0016 * gb_f64(t - 0.20, 0.014))
                        * smoothstep_f64(-0.1, -0.75, back_s);
                    let k_fold = (0.0013 * ((t - 0.50) * 230.0).cos() * gb_f64(t - 0.50, 0.036)
                        + 0.0010 * ((t - 0.78) * 195.0).cos() * gb_f64(t - 0.78, 0.028))
                        * smoothstep_f64(0.2, 0.75, back_s);
                    let nail_arc = smoothstep_f64(0.54, 0.78, back_s);
                    let d_roof = -0.0018 * smoothstep_f64(0.81, 0.96, t) * smoothstep_f64(0.42, 0.85, back_s);
                    let paro = 0.0024 * gb_f64((back_s - 0.52).abs(), 0.085) * smoothstep_f64(0.81, 0.86, t) * (1.0 - smoothstep_f64(0.95, 0.99, t));
                    let t_cut = 0.805 + 0.032 * (1.0 - back_s * back_s);
                    let epon = 0.0020 * gb_f64(t - t_cut, 0.013) * smoothstep_f64(0.42, 0.76, back_s);
                    let nail_bed = -0.0022 * smoothstep_f64(0.82, 0.86, t) * (1.0 - smoothstep_f64(0.95, 0.99, t)) * nail_arc;
                    let tip_u = clamp_f64((t - 0.86) / 0.14, 0.0, 1.0);
                    let tip_dome = (tip_u * PI * 0.5).cos().max(0.0).powf(0.85);
                    let d_ax = (0.0022 * (gb_f64(t - 0.50, 0.036) + 0.75 * gb_f64(t - 0.78, 0.030)) * smoothstep_f64(0.18, 0.75, back_s)
                        - 0.0014 * (gb_f64(t - 0.50, 0.016) + 0.85 * gb_f64(t - 0.78, 0.014)) * smoothstep_f64(-0.12, -0.75, back_s)
                        + (0.0040 * smoothstep_f64(-0.05, -0.75, back_s) - 0.0020 * smoothstep_f64(0.35, 0.85, back_s))
                            * smoothstep_f64(0.79, 0.93, t))
                        * tip_dome
                        + 0.014 * (tip_u * PI * 0.5).sin();
                    let r = (fr * (1.0 - 0.15 * t) + web + knk + waist) * tip_dome * root_seal;
                    let rz_raw = (r * 0.94 + mcp_rz_flare * tip_dome) * sq + (ext_slip + pulp + v_cr + k_fold + d_roof + paro + epon + nail_bed) * tip_dome * root_seal;
                    [
                        ((r + (cond_w + mcp_rx_flare) * tip_dome) * sq * d_tap).max(0.0002),
                        rz_raw.max(0.0002),
                        d_ax,
                    ]
                },
                |t, _ph, cs, sn| {
                    let back_s = -side * sn;
                    let rad_adj = if k > 0 { smoothstep_f64(0.25, 0.92, cs) } else { 0.45 * smoothstep_f64(0.35, 0.95, cs) };
                    let uln_adj = if k < 3 { smoothstep_f64(0.25, 0.92, -cs) } else { 0.0 };
                    let adj_ao = 0.09 * (rad_adj + uln_adj) * (1.0 - smoothstep_f64(0.35, 0.90, t));
                    let knk_c = (gb_f64(t - 0.50, 0.018) + gb_f64(t - 0.78, 0.016)) * smoothstep_f64(0.2, 0.65, back_s);
                    let volar_cr = (gb_f64(t - 0.485, 0.012) + 0.9 * gb_f64(t - 0.520, 0.012) + gb_f64(t - 0.78, 0.013) + 0.6 * gb_f64(t - 0.18, 0.015))
                        * smoothstep_f64(-0.15, -0.75, back_s);
                    [
                        clamp_f64((1.0 - adj_ao) * (1.0 - 0.045 * knk_c - 0.055 * volar_cr), 0.78, 1.0),
                        0.0,
                        g_val,
                        clamp_f64(0.26 * smoothstep_f64(0.24, 0.78, t) + 0.18 * knk_c + 0.14 * smoothstep_f64(0.79, 0.96, t), 0.0, 0.62),
                    ]
                },
            );
            add_nail(mb, &f_ctrl, 0.815, 0.968, fr, f_u, f_d, g_val, f_lun[k], f_arc[k]);
        }

        // Thumb + Thumbnail (deeply anchored inside thenar belly + smooth spline + oppositional pronation)
        let tp0 = h_pt(-0.34, 0.072, -0.006);
        let tp1 = h_pt(-0.13, 0.155, -0.028);
        let tp2 = h_pt(0.01, 0.196, -0.085);
        let tp3 = h_pt(0.145, 0.175, -0.130);
        let t_ctrl = [tp0, tp1, tp2, tp3];
        let mut t_pts = Vec::with_capacity(26);
        for m in 0..=25 {
            let s = (m as f64) / 25.0;
            t_pts.push(eval_hf_chain3(&t_ctrl, s, ecc * 0.45, focus, 0.35, false));
        }
        let t_al = nrm3([
            h_u[0] * 0.58 - h_f[0] * 0.46 - h_d[0] * 0.67,
            h_u[1] * 0.58 - h_f[1] * 0.46 - h_d[1] * 0.67,
            h_u[2] * 0.58 - h_f[2] * 0.46 - h_d[2] * 0.67,
        ]);
        let t_d_ref = nrm3([h_d[0] * 0.74 + h_u[0] * 0.67, h_d[1] * 0.74 + h_u[1] * 0.67, h_d[2] * 0.74 + h_u[2] * 0.67]);
        add_limb(
            mb,
            &t_pts,
            32,
            76,
            ecc,
            focus,
            lim_lvl,
            Some(t_al),
            0.0,
            1.0,
            Some(&f_warp),
            false,
            |t, _ph, cs, sn| {
                let back_s = -side * sn;
                let d_tap = 1.0 - 0.062 * smoothstep_f64(0.0, 0.7, back_s) * smoothstep_f64(0.16, 0.38, t);
                let sp_flat = 1.0 + 0.14 * smoothstep_f64(0.66, 0.91, t);
                let nail_arc = smoothstep_f64(0.54, 0.78, back_s);
                let mcp_c = 0.0032 * gb_f64(t - 0.36, 0.06) * smoothstep_f64(0.15, 0.75, back_s);
                let p_waist = -0.0018 * gb_f64(t - 0.51, 0.065);
                let ip_f = 0.0012 * ((t - 0.66) * 195.0).cos() * gb_f64(t - 0.66, 0.035) * smoothstep_f64(0.2, 0.75, back_s);
                let sesa = 0.0034 * gb_f64(t - 0.36, 0.055) * smoothstep_f64(-0.05, -0.75, back_s) * smoothstep_f64(0.1, -0.65, cs);
                let epl_cord = 0.0016 * gb_f64(cs, 0.28) * smoothstep_f64(0.12, 0.24, t) * (1.0 - smoothstep_f64(0.58, 0.68, t)) * smoothstep_f64(0.35, 0.85, back_s);
                let t_basal = -0.0016 * (gb_f64(t - 0.35, 0.012) + 0.8 * gb_f64(t - 0.40, 0.012)) * smoothstep_f64(-0.1, -0.75, back_s);
                let t_cut = 0.755 + 0.036 * (1.0 - back_s * back_s);
                let paro = 0.0024 * gb_f64((back_s - 0.52).abs(), 0.085) * smoothstep_f64(0.76, 0.82, t) * (1.0 - smoothstep_f64(0.94, 0.98, t));
                let cut = 0.0020 * gb_f64(t - t_cut, 0.013) * smoothstep_f64(0.42, 0.76, back_s);
                let pad = 0.0082 * gb_f64(t - 0.87, 0.06) * smoothstep_f64(-0.1, -0.75, back_s);
                let ip_hyp = -0.0018 * gb_f64(t - 0.68, 0.06) * smoothstep_f64(0.2, 0.8, back_s);
                let v_cr = -0.0022 * gb_f64(t - 0.66, 0.015) * smoothstep_f64(-0.15, -0.75, back_s);
                let n_pl = -0.0022 * smoothstep_f64(0.77, 0.82, t) * (1.0 - smoothstep_f64(0.94, 0.98, t)) * nail_arc;
                let root_seal = clamp_f64(t / 0.12, 0.0, 1.0).sqrt();
                let tip_u = clamp_f64((t - 0.86) / 0.14, 0.0, 1.0);
                let tip_dome = (tip_u * PI * 0.5).cos().max(0.0).powf(0.85);
                let d_ax = (0.0022 * (gb_f64(t - 0.35, 0.045) + 0.9 * gb_f64(t - 0.66, 0.038)) * smoothstep_f64(0.18, 0.75, back_s)
                    - 0.0014 * gb_f64(t - 0.66, 0.016) * smoothstep_f64(-0.12, -0.75, back_s)
                    + (0.0042 * smoothstep_f64(-0.05, -0.75, back_s) - 0.0020 * smoothstep_f64(0.35, 0.85, back_s))
                        * smoothstep_f64(0.74, 0.90, t))
                    * tip_dome
                    * root_seal
                    + 0.015 * (tip_u * PI * 0.5).sin();
                let r = (0.020 * smoothstep_f64(0.46, 0.12, t) + 0.050 * (1.0 - 0.14 * t) + p_waist + 0.0036 * gb_f64(t - 0.66, 0.052)) * tip_dome * root_seal;
                let rz_raw = r * 0.92 + (mcp_c + sesa + epl_cord + ip_f + t_basal + v_cr + cut + pad + ip_hyp + paro + n_pl) * tip_dome * root_seal;
                [
                    (r * sp_flat * d_tap).max(0.0002),
                    rz_raw.max(0.0002),
                    d_ax,
                ]
            },
            |t, _ph, cs, sn| {
                let back_s = -side * sn;
                let med_ao = 0.10 * smoothstep_f64(0.25, 0.92, -cs) * (1.0 - smoothstep_f64(0.45, 0.88, t));
                let volar_cr = (gb_f64(t - 0.66, 0.015) + 0.7 * gb_f64(t - 0.35, 0.012) + 0.55 * gb_f64(t - 0.40, 0.012)) * smoothstep_f64(-0.15, -0.75, back_s);
                [
                    clamp_f64((0.94 + 0.06 * smoothstep_f64(0.08, 0.28, t)) * (1.0 - med_ao) * (1.0 - 0.065 * volar_cr), 0.76, 1.0),
                    0.0,
                    g_val,
                    clamp_f64(0.26 * smoothstep_f64(0.22, 0.75, t) + 0.16 * smoothstep_f64(0.76, 0.95, t), 0.0, 0.58),
                ]
            },
        );
        add_nail(mb, &t_ctrl, 0.760, 0.940, 0.049, t_al, t_d_ref, g_val, 1.0, 1.32);
}

pub fn build_head_mesh(ecc: f64, focus: f64, subdiv_lvl: i32) -> MeshData {
    let s_lvl = clamp_f64(subdiv_lvl as f64, 0.0, 2.0).round() as i32;
    let lim_lvl = s_lvl.min(1);
    let mut mb = MeshBuilder::new();
    add_head_cranium_and_neck(&mut mb, ecc, focus);
    add_head_eyes_hair_ears_oral(&mut mb, ecc, focus);
    add_torso_core_and_tee(&mut mb, ecc, focus, s_lvl, lim_lvl);
    add_torso_overshirt_and_pockets(&mut mb, ecc, focus, s_lvl, lim_lvl);
    add_torso_collar_and_front_buttons(&mut mb, ecc, focus, s_lvl, lim_lvl);
    for side in [-1.0_f64, 1.0_f64] {
        add_sleeve_for_side(&mut mb, ecc, focus, lim_lvl, side);
        let arm = add_arm_for_side(&mut mb, ecc, focus, lim_lvl, side);
        add_hand_fingers_and_thumb(&mut mb, ecc, focus, lim_lvl, side, &arm);
    }

    // 4: Plinth
    mb.add_surface_grid(
        72,
        24,
        true,
        |u, v, _| {
            let th = u * PI * 2.0;
            let s = v * ((PLINTH.len() - 1) as f64);
            let i0 = (s.floor() as usize).min(PLINTH.len() - 2);
            let f = s - (i0 as f64);
            let y = mix_f64(PLINTH[i0][0], PLINTH[i0 + 1][0], f);
            let r = mix_f64(PLINTH[i0][1], PLINTH[i0 + 1][1], f);
            ([r * th.cos(), y, r * th.sin()], [v, 0.0, 0.0, 0.0])
        },
        4.0,
        -1,
        None,
    );

    mb.finalize()
}

pub fn build_teapot_mesh(ecc: f64, focus: f64, subdiv_lvl: i32) -> MeshData {
    let mut mb = MeshBuilder::new();
    let p_lvl = clamp_f64(subdiv_lvl as f64, 0.0, 2.0).round() as i32;
    let pot_host = eval_host_frame(0.0, -0.82, 0.0, 1.26, 0.76, 1.26);

    // 10: Vessel body
    let body_crease = |_u: f64, v: f64, _t: u8| -> f64 { clamp_f64(gb_f64(v - 0.09, 0.035).max(gb_f64(v - 0.64, 0.032)) * 0.82, 0.0, 0.85) };
    mb.add_subdiv_grid(
        48,
        32,
        true,
        |u, v, _| {
            let th = -u * PI * 2.0;
            let pt = eval_hf_chain3(&TEAPOT_BODY, v, ecc * 0.6, focus, 0.28, false);
            let r = pt[0].max(5e-4);
            let y = pt[1];
            let px = r * th.cos();
            let pz = r * th.sin();
            let band_gold = gb_f64(v - 0.62, 0.015) + gb_f64(v - 0.14, 0.015) + gb_f64(v - 0.68, 0.012);
            let is_interior = smoothstep_f64(0.73, 0.8, v);
            let spout_prox = (-(((px - 1.18).powi(2) + (y + 0.86).powi(2) + pz * pz) * 9.5)).exp() * 0.34;
            let h_top_prox = (-(((px + 1.02).powi(2) + (y + 0.18).powi(2) + pz * pz) * 14.0)).exp() * 0.36;
            let h_bot_prox = (-(((px + 1.14).powi(2) + (y + 1.14).powi(2) + pz * pz) * 12.0)).exp() * 0.36;
            (
                [px, y, pz],
                [v, clamp_f64(band_gold, 0.0, 1.0), is_interior, clamp_f64(spout_prox + h_top_prox + h_bot_prox + gb_f64(v - 0.64, 0.025) * 0.26, 0.0, 0.48)],
            )
        },
        10.0,
        p_lvl,
        Some(&body_crease),
        ecc,
        focus,
    );

    // 11: Lid
    let lid_crease = |_u: f64, v: f64, _t: u8| -> f64 { clamp_f64(gb_f64(v - 0.24, 0.04).max(gb_f64(v - 0.72, 0.045)) * 0.78, 0.0, 0.85) };
    mb.add_subdiv_grid(
        36,
        20,
        true,
        |u, v, _| {
            let th = -u * PI * 2.0;
            let pt = eval_hf_chain3(&TEAPOT_LID, v, ecc * 0.55, focus, 0.26, false);
            let r = pt[0].max(5e-4);
            ([r * th.cos(), pt[1], r * th.sin()], [v, clamp_f64(gb_f64(v - 0.26, 0.025) + gb_f64(v - 0.86, 0.08), 0.0, 1.0), 0.0, 0.0])
        },
        11.0,
        p_lvl,
        Some(&lid_crease),
        ecc,
        focus,
    );

    // 12: Spout with hyper-focal collar join to vessel body
    const SPOUT_SPINE: [[f64; 3]; 5] = [
        [0.80, -0.94, 0.0],
        [1.26, -0.82, 0.0],
        [1.56, -0.44, 0.0],
        [1.74, -0.06, 0.0],
        [1.98,  0.08, 0.0],
    ];
    let spout_n = 32usize;
    let mut sp_centers = Vec::with_capacity(spout_n + 1);
    let mut sp_tangents = Vec::with_capacity(spout_n + 1);
    for i in 0..=spout_n {
        sp_centers.push(eval_hf_chain3(&SPOUT_SPINE, (i as f64) / (spout_n as f64), ecc * 0.65, focus, 0.3, false));
    }
    for i in 0..=spout_n {
        let a = sp_centers[i.saturating_sub(1)];
        let b = sp_centers[(i + 1).min(spout_n)];
        sp_tangents.push(nrm3([b[0] - a[0], b[1] - a[1], b[2] - a[2]]));
    }
    let spout_crease = |_u: f64, v: f64, _t: u8| -> f64 { gb_f64(v - 0.78, 0.04) * 0.75 };
    mb.add_subdiv_grid(
        18,
        28,
        true,
        |u_circ, v, _| {
            let (s, r_obj, lip_off, gold_tip, is_int) = if v <= 0.78 {
                let ss = v / 0.78;
                (
                    ss,
                    mix_f64(0.25, 0.118, smoothstep_f64(0.0, 0.94, ss)) + 0.012 * gb_f64(ss - 0.98, 0.04),
                    0.0,
                    gb_f64(ss - 0.97, 0.032),
                    0.0,
                )
            } else if v <= 0.85 {
                let k = (v - 0.78) / 0.07;
                (
                    1.0,
                    mix_f64(0.118, 0.088, 0.5 - 0.5 * (k * PI).cos()),
                    0.018 * (k * PI).sin(),
                    gb_f64(k - 0.25, 0.35),
                    smoothstep_f64(0.55, 1.0, k),
                )
            } else {
                let k = (v - 0.85) / 0.15;
                (mix_f64(1.0, 0.45, k), mix_f64(0.088, 0.065, k), 0.0, 0.0, 1.0)
            };
            let sp_idx = clamp_f64(s, 0.0, 1.0) * (spout_n as f64);
            let i0 = (sp_idx.floor() as usize).min(spout_n - 1);
            let ft = sp_idx - (i0 as f64);
            let ca = sp_centers[i0];
            let cb = sp_centers[i0 + 1];
            let ta = sp_tangents[i0];
            let tb = sp_tangents[i0 + 1];
            let cx = mix_f64(ca[0], cb[0], ft);
            let cy = mix_f64(ca[1], cb[1], ft);
            let cz = mix_f64(ca[2], cb[2], ft);
            let [tx, ty, tz] = nrm3([mix_f64(ta[0], tb[0], ft), mix_f64(ta[1], tb[1], ft), mix_f64(ta[2], tb[2], ft)]);
            let [nx, ny, nz] = nrm3([ty, -tx, 0.0]);
            let ph = -u_circ * PI * 2.0;
            let cs = ph.cos();
            let sn = ph.sin();
            let rx = r_obj * (0.94 + 0.08 * (s * PI).sin());
            let rz = r_obj * 0.86;
            let mut pt = [
                cx + tx * lip_off + nx * rx * cs,
                cy + ty * lip_off + ny * rx * cs,
                cz + tz * lip_off + nz * rx * cs + rz * sn,
            ];
            if s < 0.2 {
                let (j_pos, _) = join_hyper_focal_mesh(&pot_host, pt, [nx * cs, ny * cs, nz * cs + sn], s / 0.2, ecc, focus);
                pt[0] = mix_f64(pt[0], j_pos[0], 0.12);
                pt[1] = mix_f64(pt[1], j_pos[1], 0.12);
                pt[2] = mix_f64(pt[2], j_pos[2], 0.12);
            }
            (pt, [s, clamp_f64(gold_tip, 0.0, 1.0), is_int, 0.0])
        },
        12.0,
        p_lvl,
        Some(&spout_crease),
        ecc,
        focus,
    );

    // 13: Handle sweep
    const HANDLE_SPINE: [[f64; 3]; 6] = [
        [-0.82, -0.18, 0.0],
        [-1.42,  0.08, 0.0],
        [-1.92, -0.10, 0.0],
        [-2.02, -0.58, 0.0],
        [-1.74, -1.02, 0.0],
        [-0.90, -1.08, 0.0],
    ];
    let mul = 1usize << p_lvl.min(1) as usize;
    let nu_h = 28 * mul;
    let nv_h = 16 * mul;
    let mut h_centers = Vec::with_capacity(nu_h + 1);
    let mut h_tangents = Vec::with_capacity(nu_h + 1);
    for i in 0..=nu_h {
        h_centers.push(eval_hf_chain3(&HANDLE_SPINE, (i as f64) / (nu_h as f64), ecc * 0.65, focus, 0.30, false));
    }
    for i in 0..=nu_h {
        let a = h_centers[i.saturating_sub(1)];
        let b = h_centers[(i + 1).min(nu_h)];
        h_tangents.push(nrm3([b[0] - a[0], b[1] - a[1], b[2] - a[2]]));
    }
    mb.add_surface_grid(
        nv_h,
        nu_h,
        true,
        |u_circ, v_spine, _| {
            let s = v_spine * (nu_h as f64);
            let i0 = (s.floor() as usize).min(nu_h - 1);
            let ft = s - (i0 as f64);
            let ca = h_centers[i0];
            let cb = h_centers[i0 + 1];
            let ta = h_tangents[i0];
            let tb = h_tangents[i0 + 1];
            let cx = mix_f64(ca[0], cb[0], ft);
            let cy = mix_f64(ca[1], cb[1], ft);
            let cz = mix_f64(ca[2], cb[2], ft);
            let [tx, ty, _tz] = nrm3([mix_f64(ta[0], tb[0], ft), mix_f64(ta[1], tb[1], ft), mix_f64(ta[2], tb[2], ft)]);
            let [nx, ny, nz] = nrm3([ty, -tx, 0.0]);
            let ph = -u_circ * PI * 2.0;
            let cs = ph.cos();
            let sn = ph.sin();
            let r_obj = 0.108
                + 0.072 * (gb_f64(v_spine - 0.04, 0.055) + gb_f64(v_spine - 0.96, 0.055))
                + 0.022 * gb_f64(v_spine - 0.24, 0.12)
                + 0.014 * (gb_f64(v_spine - 0.12, 0.02) + gb_f64(v_spine - 0.88, 0.02));
            let mid_grip = smoothstep_f64(0.1, 0.22, v_spine) * smoothstep_f64(0.9, 0.78, v_spine);
            let thumb_spur = 0.068 * gb_f64(v_spine - 0.24, 0.052) * cs.max(0.0).powf(2.5);
            let rx = r_obj * 1.24 * (1.0 - 0.1 * mid_grip * (ph * 2.0).cos() + 0.045 * mid_grip * (ph * 4.0).cos()) + thumb_spur;
            let rz = r_obj * 0.82 * (1.0 - 0.06 * mid_grip * (ph * 2.0).cos() + 0.03 * mid_grip * (ph * 4.0).cos());
            let z1 = clamp_f64(
                gb_f64(v_spine - 0.12, 0.018)
                    + gb_f64(v_spine - 0.88, 0.018)
                    + 0.82 * (-((1.0 - cs) * 4.2).powi(2)).exp() * mid_grip,
                0.0,
                1.0,
            );
            let z3 = mid_grip * (-(ph * 4.0).cos()).max(0.0) * 0.16;
            ([cx + nx * rx * cs, cy + ny * rx * cs, cz + nz * rx * cs + rz * sn], [v_spine, z1, 0.0, z3])
        },
        13.0,
        -1,
        None,
    );

    mb.finalize()
}
