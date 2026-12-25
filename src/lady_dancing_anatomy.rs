//! Anatomical Sculptor, Couture Gown, Head/Eyes, Hair & Baroque Candelabra Builders
//! for `lady_dancing_scene` (`EcstaticaHF` pure closed-form `HfTSplineSoA`).

use crate::ecstatica_engine::{
    add3, cross3, dot3, fast_sin, mix3, mul3, norm3, sub3, HfTSplineDesc, HfTSplineSoA,
    TSplineMatTag, TSplinePatchKind,
};
use crate::hf_particulate::StrandSoA;
use crate::hyperfocal::hf_impulse_falloff_f32;

#[repr(usize)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DanceStyle {
    BalletPirouette = 0,
    VienneseWaltz = 1,
    SilkRibbonFlow = 2,
}

impl DanceStyle {
    pub const COUNT: usize = 3;

    pub fn from_index(idx: usize) -> Self {
        [Self::BalletPirouette, Self::VienneseWaltz, Self::SilkRibbonFlow][idx % Self::COUNT]
    }

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::BalletPirouette => "Ballet Pirouette",
            Self::VienneseWaltz => "Viennese Waltz",
            Self::SilkRibbonFlow => "Silk Ribbon Flow",
        }
    }

    pub fn slug(self) -> &'static str {
        ["ballet", "waltz", "ribbon"][self as usize]
    }
}

pub const DANCE_STYLE_NAMES: [&str; 3] = [
    "Ballet Pirouette",
    "Viennese Waltz",
    "Silk Ribbon Flow",
];

#[derive(Clone, Copy)]
pub struct BallroomMood {
    pub name: &'static str,
    pub sun_dir: [f32; 3],
    pub sun_col: [f32; 3],
    pub sky_zenith: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub sun_glow_col: [f32; 3],
    pub fog_col: [f32; 3],
    pub dress_dark: [f32; 3],
    pub dress_light: [f32; 3],
    pub ribbon_col: [f32; 3],
    pub exposure: f32,
}

pub struct LimbPoints {
    pub shoulder_l: [f32; 3],
    pub elbow_l: [f32; 3],
    pub wrist_l: [f32; 3],
    pub hand_tip_l: [f32; 3],
    pub shoulder_r: [f32; 3],
    pub elbow_r: [f32; 3],
    pub wrist_r: [f32; 3],
    pub hand_tip_r: [f32; 3],
    pub hip_l: [f32; 3],
    pub knee_l: [f32; 3],
    pub ankle_l: [f32; 3],
    pub toe_l: [f32; 3],
    pub hip_r: [f32; 3],
    pub knee_r: [f32; 3],
    pub ankle_r: [f32; 3],
    pub toe_r: [f32; 3],
}

pub struct LadyPoseCtx<'a> {
    pub style: DanceStyle,
    pub mood: &'a BallroomMood,
    pub time: f32,
    pub hover_world: [f32; 3],
    pub hover_vel: [f32; 3],
    pub hover_strength: f32,
    pub focus: f32,
    pub blink: f32,
    pub body_yaw: f32,
    pub spin_rate: f32,
    pub torso_yaw_off: f32,
    pub torso_pitch: f32,
    pub torso_roll: f32,
    pub total_head_yaw: f32,
    pub head_pitch: f32,
    pub head_roll: f32,
    pub skirt_flare: f32,
    pub thigh_yaw_l: f32,
    pub pelvis_world: [f32; 3],
    pub neck_b_w: [f32; 3],
    pub neck_t_w: [f32; 3],
    pub head_piv_w: [f32; 3],
    pub skin_a: [f32; 3],
    pub skin_b: [f32; 3],
    pub limbs: LimbPoints,
    pub strands: &'a StrandSoA,
    pub xpbd_skirt_pts: [[f32; 3]; 16],
    pub xpbd_ribbon_l: [[f32; 3]; 7],
    pub xpbd_ribbon_r: [[f32; 3]; 7],
    pub gi_bounce_col: [f32; 3],
}

#[inline(always)]
pub fn rot_y(v: [f32; 3], yaw: f32) -> [f32; 3] {
    let (s, c) = yaw.sin_cos();
    [v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c]
}

#[inline(always)]
pub fn rot_yxz(v: [f32; 3], yaw: f32, pitch: f32, roll: f32) -> [f32; 3] {
    let (sr, cr) = roll.sin_cos();
    let v1 = [v[0] * cr - v[1] * sr, v[0] * sr + v[1] * cr, v[2]];
    let (sp, cp) = pitch.sin_cos();
    let v2 = [v1[0], v1[1] * cp - v1[2] * sp, v1[1] * sp + v1[2] * cp];
    rot_y(v2, yaw)
}

#[inline(always)]
fn linear_cp(a: [f32; 3], b: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    (mix3(a, b, 0.3333), mix3(a, b, 0.6667))
}

#[inline(always)]
fn mid_cp(a: [f32; 3], b: [f32; 3], bend: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    (add3(mix3(a, b, 0.34), mul3(bend, 0.72)), add3(mix3(a, b, 0.68), mul3(bend, 0.72)))
}

fn push_pointe_shoe_and_ribbons(
    ts: &mut HfTSplineSoA,
    ankle: [f32; 3],
    toe: [f32; 3],
    fwd_hint: [f32; 3],
    focus: f32,
) {
    let dir = norm3(sub3(toe, ankle));
    let arch = norm3(add3(fwd_hint, [0.0, 0.35, 0.0]));
    let mid = add3(mix3(ankle, toe, 0.45), mul3(arch, 0.015));
    let c1 = mix3(ankle, mid, 0.55);
    let c2 = mix3(mid, toe, 0.50);
    let shoe_a = [0.84, 0.68, 0.65];
    let shoe_b = [0.94, 0.81, 0.77];
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: ankle,
        cp1: c1,
        cp2: c2,
        cp3: toe,
        radii: [0.024, 0.026, 0.020, 0.009],
        cross_shape: [0.78, 1.14, 0.0, 0.0],
        focus,
        color_a: shoe_a,
        color_b: shoe_b,
        rough: 0.44,
        sss: 0.22,
        clearcoat: 0.0,
        lineiness: 0.80,
        blend_group: 2,
        blend_k: 0.014,
        mat: TSplineMatTag::TunicFabric,
        cast_shadow: true,
        ..Default::default()
    });
    // Delicate crisscrossed blush-satin ankle ribbons wrapped softly above shoe collar
    let rib_b = add3(ankle, [0.0, 0.080, 0.0]);
    for &tw in &[3.4_f32, -3.4_f32] {
        let rib_m = add3(mix3(ankle, rib_b, 0.5), mul3(dir, if tw > 0.0 { -0.006 } else { 0.005 }));
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: ankle,
            cp1: rib_m,
            cp2: rib_m,
            cp3: rib_b,
            radii: [0.022, 0.024, 0.022, 0.019],
            cross_shape: [1.22, 0.36, 0.0, 0.0],
            focus,
            color_a: [0.82, 0.65, 0.63],
            color_b: shoe_b,
            rough: 0.44,
            sss: 0.24,
            clearcoat: 0.0,
            lineiness: 0.85,
            twist: tw,
            mat: TSplineMatTag::TunicFabric,
            cast_shadow: false,
            ..Default::default()
        });
    }
}

fn push_feminine_arm_and_hand(
    ts: &mut HfTSplineSoA,
    neck_b: [f32; 3],
    shoulder: [f32; 3],
    elbow: [f32; 3],
    wrist: [f32; 3],
    hand_tip: [f32; 3],
    _side: f32,
    skin_a: [f32; 3],
    skin_b: [f32; 3],
    focus: f32,
) {
    // Unified arm skin tone so shoulder -> arm -> hand share seamless shading
    let skin_arm = mix3(skin_a, skin_b, 0.78);

    // Tucked trapezius/clavicle bridge integrating into upper torso & shoulder (`blend_k = 0.024`)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: mix3(neck_b, shoulder, 0.18),
        cp1: mix3(neck_b, shoulder, 0.42),
        cp2: mix3(neck_b, shoulder, 0.66),
        cp3: mix3(neck_b, shoulder, 0.88),
        radii: [0.022, 0.026, 0.027, 0.026],
        focus,
        color_a: skin_arm,
        color_b: skin_arm,
        rough: 0.42,
        sss: 0.58,
        blend_group: 1,
        blend_k: 0.024,
        spine_tension: 0.46,
        mat: TSplineMatTag::SkinSss,
        cast_shadow: false,
        ..Default::default()
    });

    // Two smin_hf-fused anatomical segments: sculpted deltoid/bicep upper arm + contoured forearm + bracelet
    let ua_start = mix3(neck_b, shoulder, 0.72);
    let (u1, u2) = mid_cp(ua_start, elbow, mul3(sub3(elbow, mix3(ua_start, elbow, 0.5)), 0.15));
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: ua_start,
        cp1: u1,
        cp2: u2,
        cp3: elbow,
        radii: [0.036, 0.030, 0.025, 0.022],
        cross_shape: [0.95, 1.05, 0.0, 0.0],
        focus,
        color_a: skin_arm,
        color_b: skin_b,
        rough: 0.39,
        sss: 0.62,
        blend_group: 1,
        blend_k: 0.024,
        spine_tension: 0.44,
        mat: TSplineMatTag::SkinSss,
        cast_shadow: true,
        ..Default::default()
    });
    let (fa1, fa2) = mid_cp(elbow, wrist, [0.0, 0.004, 0.003]);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: elbow,
        cp1: fa1,
        cp2: fa2,
        cp3: wrist,
        radii: [0.022, 0.022, 0.017, 0.013],
        cross_shape: [0.94, 1.06, 0.0, 0.0],
        focus,
        color_a: skin_arm,
        color_b: skin_b,
        rough: 0.38,
        sss: 0.62,
        blend_group: 1,
        blend_k: 0.024,
        spine_tension: 0.46,
        mat: TSplineMatTag::SkinSss,
        cast_shadow: true,
        ..Default::default()
    });
    // Delicate gilded wrist bracelet
    let br0 = mix3(elbow, wrist, 0.90);
    let br3 = mix3(elbow, wrist, 0.96);
    let (br1, br2) = linear_cp(br0, br3);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: br0,
        cp1: br1,
        cp2: br2,
        cp3: br3,
        radii: [0.0165, 0.0175, 0.0175, 0.0165],
        focus,
        color_a: [0.88, 0.70, 0.30],
        color_b: [0.99, 0.90, 0.56],
        rough: 0.16,
        metal: 0.92,
        clearcoat: 0.55,
        mat: TSplineMatTag::BrassRim,
        cast_shadow: false,
        ..Default::default()
    });

    // Articulated ballet hand: true arm-derived palm frame + slender palm + 4 arched fingers + thumb
    let hand_dir = norm3(sub3(hand_tip, wrist));
    let arm_out = norm3(sub3(wrist, shoulder));
    let back_hint = norm3(add3([0.0, 0.85, 0.0], mul3(arm_out, 0.25)));
    let back_proj = sub3(back_hint, mul3(hand_dir, dot3(back_hint, hand_dir)));
    let hand_up = if dot3(back_proj, back_proj) > 1e-4 {
        norm3(back_proj)
    } else {
        [0.0, 1.0, 0.0]
    };
    let lat_ax = norm3(cross3(hand_dir, hand_up));
    let lat_front = if dot3(lat_ax, [0.0, 0.0, 1.0]) >= 0.0 { 1.0_f32 } else { -1.0_f32 };

    let palm_end = mix3(wrist, hand_tip, 0.52);
    let palm_mid = add3(mix3(wrist, palm_end, 0.52), mul3(hand_up, 0.004));
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: wrist,
        cp1: mix3(wrist, palm_mid, 0.55),
        cp2: palm_mid,
        cp3: palm_end,
        radii: [0.012, 0.0145, 0.0135, 0.006],
        cross_shape: [1.32, 0.48, 0.0, 0.0],
        focus,
        color_a: skin_b,
        color_b: skin_b,
        rough: 0.42,
        sss: 0.54,
        blend_group: 1,
        blend_k: 0.010,
        spine_tension: 0.45,
        mat: TSplineMatTag::SkinSss,
        cast_shadow: false,
        ..Default::default()
    });
    for &(f_lat, f_reach, f_arch) in &[
        (-1.12_f32, 0.88_f32, 0.007_f32),
        (-0.36, 1.04, 0.009),
        (0.38, 0.98, 0.008),
        (1.06, 0.80, 0.005),
    ] {
        let knuckle = add3(palm_end, mul3(lat_ax, f_lat * 0.0095));
        let f_end = add3(
            mix3(wrist, hand_tip, f_reach),
            add3(mul3(lat_ax, f_lat * 0.013), mul3(hand_up, -f_arch)),
        );
        let (fc1, fc2) = mid_cp(knuckle, f_end, mul3(hand_up, 0.006));
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: knuckle,
            cp1: fc1,
            cp2: fc2,
            cp3: f_end,
            radii: [0.0036, 0.0030, 0.0022, 0.0012],
            focus,
            color_a: skin_b,
            color_b: skin_b,
            rough: 0.42,
            sss: 0.54,
            blend_group: 1,
            blend_k: 0.005,
            spine_tension: 0.45,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: false,
            ..Default::default()
        });
    }
    let th0 = add3(mix3(wrist, palm_end, 0.38), mul3(lat_ax, -lat_front * 0.011));
    let th_end = add3(
        mix3(wrist, palm_end, 0.86),
        add3(mul3(lat_ax, -lat_front * 0.022), mul3(hand_up, -0.008)),
    );
    let (th1, th2) = mid_cp(th0, th_end, mul3(hand_up, -0.004));
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: th0,
        cp1: th1,
        cp2: th2,
        cp3: th_end,
        radii: [0.0040, 0.0033, 0.0024, 0.0014],
        focus,
        color_a: skin_b,
        color_b: skin_b,
        rough: 0.42,
        sss: 0.54,
        blend_group: 1,
        blend_k: 0.005,
        mat: TSplineMatTag::SkinSss,
        cast_shadow: false,
        ..Default::default()
    });
}

fn build_lady_stage_and_legs(ts: &mut HfTSplineSoA, p: &LadyPoseCtx<'_>) {
    let focus = p.focus;
    let skin_a = p.skin_a;
    let skin_b = p.skin_b;
    let limbs = &p.limbs;
    let body_yaw = p.body_yaw;
    let thigh_yaw_l = p.thigh_yaw_l;

    // Slender Baroque Gilded Standing Stage Candelabra (`x = +/-2.35, z = -2.15`)
    for &cx in &[-2.35_f32, 2.35] {
        let cz = -2.15_f32;
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [cx, 0.0, cz],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.0, 0.24, 0.0],
            radii: [0.18, 0.14, 0.095, 0.052],
            focus,
            color_a: [0.22, 0.16, 0.11],
            color_b: [0.74, 0.56, 0.25],
            rough: 0.28,
            metal: 0.80,
            mat: TSplineMatTag::BrassRim,
            cast_shadow: false,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [cx, 0.0, cz],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.22, 1.98, 0.0],
            radii: [0.044, 0.032, 0.026, 0.034],
            focus,
            color_a: [0.60, 0.45, 0.20],
            color_b: [0.90, 0.72, 0.36],
            rough: 0.22,
            metal: 0.88,
            mat: TSplineMatTag::BrassRim,
            cast_shadow: false,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [cx, 0.0, cz],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [0.96, 1.14, 0.0],
            radii: [0.028, 0.052, 0.052, 0.028],
            focus,
            color_a: [0.66, 0.50, 0.22],
            color_b: [0.92, 0.74, 0.38],
            rough: 0.20,
            metal: 0.90,
            mat: TSplineMatTag::BrassRim,
            cast_shadow: false,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [cx, 0.0, cz],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [1.96, 2.12, 0.0],
            radii: [0.034, 0.095, 0.110, 0.038],
            focus,
            color_a: [0.66, 0.50, 0.22],
            color_b: [0.92, 0.74, 0.38],
            rough: 0.20,
            metal: 0.90,
            mat: TSplineMatTag::BrassRim,
            cast_shadow: false,
            ..Default::default()
        });
        for &dx in &[-0.16_f32, 0.16] {
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: [cx, 2.04, cz],
                cp1: [cx + dx * 0.55, 1.98, cz],
                cp2: [cx + dx, 2.08, cz],
                cp3: [cx + dx, 2.26, cz],
                radii: [0.013, 0.011, 0.011, 0.019],
                focus,
                color_a: [0.66, 0.50, 0.22],
                color_b: [0.92, 0.74, 0.38],
                rough: 0.22,
                metal: 0.88,
                spine_tension: 0.7,
                mat: TSplineMatTag::BrassRim,
                cast_shadow: false,
                ..Default::default()
            });
        }
        for &(dx, y0) in &[(-0.16_f32, 2.26_f32), (0.0, 2.18), (0.16, 2.26)] {
            // Ornate gilded bobeche drip-pan beneath each wax taper
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::RevolutionLathe,
                cp0: [cx + dx, y0 - 0.010, cz],
                cp1: [0.0, 1.0, 0.0],
                cp2: [1.0, 0.0, 0.0],
                cp3: [0.0, 0.024, 0.0],
                radii: [0.010, 0.030, 0.024, 0.013],
                focus,
                color_a: [0.64, 0.48, 0.20],
                color_b: [0.94, 0.76, 0.38],
                rough: 0.20,
                metal: 0.90,
                mat: TSplineMatTag::BrassRim,
                cast_shadow: false,
                ..Default::default()
            });
            // Cut-crystal prism drop hanging cleanly beneath brass bobeche
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::RevolutionLathe,
                cp0: [cx + dx, 0.0, cz],
                cp1: [0.0, 1.0, 0.0],
                cp2: [1.0, 0.0, 0.0],
                cp3: [y0 - 0.068, y0 - 0.012, 0.0],
                radii: [0.002, 0.011, 0.014, 0.002],
                focus,
                color_a: [0.84, 0.90, 0.98],
                color_b: [0.98, 0.97, 0.94],
                rough: 0.04,
                sss: 0.30,
                clearcoat: 0.95,
                mat: TSplineMatTag::CanopyGlass,
                cast_shadow: false,
                ..Default::default()
            });
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: [cx + dx, y0, cz],
                cp1: [cx + dx, y0 + 0.06, cz],
                cp2: [cx + dx, y0 + 0.12, cz],
                cp3: [cx + dx, y0 + 0.18, cz],
                radii: [0.012, 0.012, 0.011, 0.010],
                focus,
                color_a: [0.93, 0.89, 0.80],
                color_b: [0.98, 0.95, 0.88],
                rough: 0.34,
                sss: 0.45,
                mat: TSplineMatTag::PorcelainGlaze,
                cast_shadow: false,
                ..Default::default()
            });
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: [cx + dx, y0 + 0.18, cz],
                cp1: [cx + dx, y0 + 0.22, cz],
                cp2: [cx + dx, y0 + 0.26, cz],
                cp3: [cx + dx, y0 + 0.295, cz],
                radii: [0.004, 0.015, 0.010, 0.001],
                focus,
                color_a: [1.0, 0.78, 0.36],
                color_b: [1.0, 0.95, 0.76],
                rough: 0.10,
                emissive: 1.35,
                mat: TSplineMatTag::LanternGlow,
                cast_shadow: false,
                ..Default::default()
            });
        }
    }

    // Overhead Grand Opera Gilded Brass & Cut-Crystal Chandelier (`y = 2.58..3.06, z = -2.10`, cleanly above tiara)
    let ch_z = -2.10_f32;
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, ch_z],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [2.74, 3.06, 0.0],
        radii: [0.024, 0.075, 0.155, 0.032],
        focus,
        color_a: [0.64, 0.48, 0.20],
        color_b: [0.95, 0.78, 0.38],
        rough: 0.18,
        metal: 0.90,
        clearcoat: 0.35,
        mat: TSplineMatTag::BrassRim,
        cast_shadow: false,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [0.0, 3.03, ch_z],
        cp1: [0.0, 3.30, ch_z],
        cp2: [0.0, 3.55, ch_z],
        cp3: [0.0, 3.80, ch_z],
        radii: [0.010, 0.010, 0.010, 0.010],
        focus,
        color_a: [0.66, 0.50, 0.22],
        color_b: [0.92, 0.74, 0.38],
        rough: 0.20,
        metal: 0.90,
        mat: TSplineMatTag::BrassRim,
        cast_shadow: false,
        ..Default::default()
    });
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, ch_z],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [2.58, 2.76, 0.0],
        radii: [0.004, 0.028, 0.034, 0.008],
        focus,
        color_a: [0.85, 0.92, 0.99],
        color_b: [0.99, 0.97, 0.92],
        rough: 0.03,
        sss: 0.28,
        clearcoat: 0.95,
        mat: TSplineMatTag::CanopyGlass,
        cast_shadow: false,
        ..Default::default()
    });
    for ai in 0..6usize {
        let ang = std::f32::consts::FRAC_PI_6 + (ai as f32) * (std::f32::consts::TAU / 6.0);
        let (sa, ca) = ang.sin_cos();
        let ax = ca * 0.48;
        let az = ch_z + sa * 0.48;
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: [0.0, 2.78, ch_z],
            cp1: [ca * 0.18, 2.72, ch_z + sa * 0.18],
            cp2: [ca * 0.38, 2.76, ch_z + sa * 0.38],
            cp3: [ax, 2.86, az],
            radii: [0.011, 0.009, 0.009, 0.016],
            focus,
            color_a: [0.66, 0.50, 0.22],
            color_b: [0.94, 0.76, 0.38],
            rough: 0.18,
            metal: 0.90,
            spine_tension: 0.65,
            mat: TSplineMatTag::BrassRim,
            cast_shadow: false,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: [ax, 0.0, az],
            cp1: [0.0, 1.0, 0.0],
            cp2: [1.0, 0.0, 0.0],
            cp3: [2.72, 2.85, 0.0],
            radii: [0.003, 0.016, 0.020, 0.004],
            focus,
            color_a: [0.85, 0.92, 0.99],
            color_b: [0.99, 0.97, 0.94],
            rough: 0.03,
            sss: 0.28,
            clearcoat: 0.95,
            mat: TSplineMatTag::CanopyGlass,
            cast_shadow: false,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: [ax, 2.86, az],
            cp1: [ax, 2.89, az],
            cp2: [ax, 2.93, az],
            cp3: [ax, 2.96, az],
            radii: [0.004, 0.014, 0.010, 0.001],
            focus,
            color_a: [1.0, 0.80, 0.38],
            color_b: [1.0, 0.96, 0.78],
            rough: 0.10,
            emissive: 1.55,
            mat: TSplineMatTag::LanternGlow,
            cast_shadow: false,
            ..Default::default()
        });
    }

    let leg_mid = mix3(skin_a, skin_b, 0.55);
    // Articulated Legs (thigh -> knee -> gastrocnemius calf -> slender ankle -> satin pointe shoe)
    for &(hip, knee, ankle, toe, knee_fwd) in &[
        (limbs.hip_r, limbs.knee_r, limbs.ankle_r, limbs.toe_r, rot_y([0.0, 0.0, 1.0], body_yaw)),
        (limbs.hip_l, limbs.knee_l, limbs.ankle_l, limbs.toe_l, rot_y([0.0, 0.0, 1.0], thigh_yaw_l)),
    ] {
        let (th1, th2) = mid_cp(hip, knee, mul3(knee_fwd, 0.014));
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: hip,
            cp1: th1,
            cp2: th2,
            cp3: knee,
            radii: [0.056, 0.052, 0.044, 0.037],
            focus,
            color_a: skin_a,
            color_b: leg_mid,
            rough: 0.44,
            sss: 0.50,
            blend_group: 2,
            blend_k: 0.026,
            spine_tension: 0.4,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: true,
            ..Default::default()
        });
        let ca0 = mix3(hip, knee, 0.93);
        let calf_bend = mul3(knee_fwd, -0.020);
        let (ca1, ca2) = mid_cp(ca0, ankle, calf_bend);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: ca0,
            cp1: ca1,
            cp2: ca2,
            cp3: ankle,
            radii: [0.040, 0.048, 0.032, 0.021],
            focus,
            color_a: leg_mid,
            color_b: skin_b,
            rough: 0.42,
            sss: 0.54,
            blend_group: 2,
            blend_k: 0.026,
            spine_tension: 0.45,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: true,
            ..Default::default()
        });
        push_pointe_shoe_and_ribbons(ts, ankle, toe, knee_fwd, focus);
    }
}

fn build_lady_bodice_and_arms(ts: &mut HfTSplineSoA, p: &LadyPoseCtx<'_>) {
    let focus = p.focus;
    let mood = p.mood;
    let skin_a = p.skin_a;
    let skin_b = p.skin_b;
    let limbs = &p.limbs;
    let pelvis_world = p.pelvis_world;
    let neck_b_w = p.neck_b_w;
    let body_yaw = p.body_yaw;
    let torso_yaw_off = p.torso_yaw_off;
    let torso_pitch = p.torso_pitch;
    let torso_roll = p.torso_roll;

    let torso_ax = norm3(sub3(neck_b_w, pelvis_world));
    let torso_fwd = norm3(rot_yxz([0.0, 0.0, 1.0], body_yaw + torso_yaw_off, torso_pitch, torso_roll));
    let torso_right = norm3(rot_yxz([1.0, 0.0, 0.0], body_yaw + torso_yaw_off, torso_pitch, torso_roll));
    let torso_h = dot3(sub3(neck_b_w, pelvis_world), torso_ax).max(0.32);

    let t_pt = |rx: f32, uy: f32, fz: f32| -> [f32; 3] {
        add3(
            pelvis_world,
            add3(add3(mul3(torso_right, rx), mul3(torso_ax, uy * torso_h)), mul3(torso_fwd, fz)),
        )
    };

    // Sculpted Anatomical Upper Torso (`uy = 0.44..0.99`, clean continuous skin tone)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: pelvis_world,
        cp1: torso_ax,
        cp2: torso_fwd,
        cp3: [torso_h * 0.44, torso_h * 0.99, 0.0],
        radii: [0.082, 0.105, 0.100, 0.048],
        cross_shape: [0.74, 1.22, 0.0, 0.0],
        focus,
        color_a: mix3(skin_a, skin_b, 0.35),
        color_b: mix3(skin_a, skin_b, 0.78),
        rough: 0.41,
        sss: 0.60,
        blend_group: 1,
        blend_k: 0.030,
        mat: TSplineMatTag::SkinSss,
        cast_shadow: true,
        ..Default::default()
    });

    // Sculpted Hourglass Velvet-Satin Sweetheart Corset Bodice (`blend_group = 11`) + Off-Shoulder Silk Drapes
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: pelvis_world,
        cp1: torso_ax,
        cp2: torso_fwd,
        cp3: [-0.02, torso_h * 0.68, 0.0],
        radii: [0.098, 0.075, 0.106, 0.104],
        cross_shape: [0.76, 1.24, 0.0, 0.0],
        focus,
        color_a: mood.dress_dark,
        color_b: mood.dress_light,
        rough: 0.40,
        sss: 0.24,
        clearcoat: 0.18,
        lineiness: 0.88,
        blend_group: 11,
        blend_k: 0.026,
        mat: TSplineMatTag::TunicFabric,
        cast_shadow: true,
        ..Default::default()
    });
    for &side in &[-1.0_f32, 1.0_f32] {
        // Snug draped off-shoulder silk velvet cap hugging upper bodice rim (rich mood color, zero gap)
        let sh_pt = if side < 0.0 { limbs.shoulder_l } else { limbs.shoulder_r };
        let dr0 = t_pt(side * 0.088, 0.672, 0.072);
        let dr1 = mix3(t_pt(side * 0.132, 0.676, 0.036), sh_pt, 0.30);
        let dr2 = mix3(t_pt(side * 0.136, 0.666, -0.028), sh_pt, 0.24);
        let dr3 = t_pt(side * 0.092, 0.660, -0.068);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: dr0,
            cp1: dr1,
            cp2: dr2,
            cp3: dr3,
            radii: [0.012, 0.020, 0.019, 0.012],
            cross_shape: [1.35, 0.58, 0.0, 0.0],
            focus,
            color_a: mood.dress_dark,
            color_b: mood.dress_light,
            rough: 0.38,
            sss: 0.24,
            clearcoat: 0.18,
            lineiness: 0.90,
            blend_group: 11,
            blend_k: 0.016,
            mat: TSplineMatTag::TunicFabric,
            cast_shadow: false,
            ..Default::default()
        });
        // Delicate gilded shoulder strap piping connecting sweetheart bodice trim cleanly over collarbone
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: t_pt(side * 0.068, 0.688, 0.078),
            cp1: mix3(t_pt(side * 0.084, 0.85, 0.032), sh_pt, 0.32),
            cp2: mix3(t_pt(side * 0.086, 0.85, -0.028), sh_pt, 0.32),
            cp3: t_pt(side * 0.072, 0.682, -0.074),
            radii: [0.0028, 0.0032, 0.0032, 0.0028],
            focus,
            color_a: [0.78, 0.58, 0.24],
            color_b: [0.98, 0.82, 0.44],
            rough: 0.18,
            metal: 0.92,
            clearcoat: 0.45,
            mat: TSplineMatTag::BrassRim,
            cast_shadow: false,
            ..Default::default()
        });
        // Subtle gilded V-chevron corset brocade ribbing
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: t_pt(side * 0.056, 0.67, 0.088),
            cp1: t_pt(side * 0.044, 0.50, 0.086),
            cp2: t_pt(side * 0.028, 0.34, 0.072),
            cp3: t_pt(side * 0.012, 0.20, 0.068),
            radii: [0.0022, 0.0024, 0.0022, 0.0020],
            focus,
            color_a: [0.78, 0.58, 0.24],
            color_b: [0.98, 0.82, 0.44],
            rough: 0.18,
            metal: 0.92,
            clearcoat: 0.45,
            mat: TSplineMatTag::BrassRim,
            cast_shadow: false,
            ..Default::default()
        });
    }
    // Continuous Gilded Sweetheart Neckline Embroidery Trim (`kappa = 0.5523` ellipse around corset rim)
    for &side in &[-1.0_f32, 1.0_f32] {
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: t_pt(0.0, 0.672, 0.087),
            cp1: t_pt(side * 0.075, 0.708, 0.087),
            cp2: t_pt(side * 0.135, 0.702, 0.048),
            cp3: t_pt(side * 0.135, 0.695, 0.0),
            radii: [0.0040, 0.0050, 0.0046, 0.0036],
            focus,
            color_a: [0.76, 0.56, 0.22],
            color_b: [0.96, 0.78, 0.40],
            rough: 0.20,
            metal: 0.90,
            clearcoat: 0.40,
            mat: TSplineMatTag::BrassRim,
            cast_shadow: false,
            ..Default::default()
        });
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: t_pt(side * 0.135, 0.695, 0.0),
            cp1: t_pt(side * 0.135, 0.688, -0.048),
            cp2: t_pt(side * 0.075, 0.682, -0.087),
            cp3: t_pt(0.0, 0.678, -0.087),
            radii: [0.0036, 0.0042, 0.0042, 0.0036],
            focus,
            color_a: [0.76, 0.56, 0.22],
            color_b: [0.96, 0.78, 0.40],
            rough: 0.20,
            metal: 0.90,
            clearcoat: 0.40,
            mat: TSplineMatTag::BrassRim,
            cast_shadow: false,
            ..Default::default()
        });
    }

    // Fine Gilded Waist Basque Embroidery Belt tightly hugging corset waist with zero gap
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: pelvis_world,
        cp1: torso_ax,
        cp2: torso_fwd,
        cp3: [torso_h * 0.17, torso_h * 0.24, 0.0],
        radii: [0.089, 0.084, 0.084, 0.089],
        cross_shape: [0.77, 1.23, 0.0, 0.0],
        focus,
        color_a: [0.76, 0.56, 0.22],
        color_b: [0.96, 0.78, 0.40],
        rough: 0.20,
        metal: 0.90,
        clearcoat: 0.40,
        mat: TSplineMatTag::BrassRim,
        cast_shadow: false,
        ..Default::default()
    });

    // Delicate Gold Collarbone Chain + Centered Pearl Drop seated cleanly flush on upper chest
    let nl_l = t_pt(-0.042, 0.94, 0.048);
    let nl_c = t_pt(0.0, 0.85, 0.069);
    let nl_r = t_pt(0.042, 0.94, 0.048);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: nl_l,
        cp1: mix3(nl_l, nl_c, 0.58),
        cp2: mix3(nl_r, nl_c, 0.58),
        cp3: nl_r,
        radii: [0.0022, 0.0024, 0.0024, 0.0022],
        focus,
        color_a: [0.84, 0.66, 0.28],
        color_b: [0.98, 0.86, 0.48],
        rough: 0.18,
        metal: 0.90,
        mat: TSplineMatTag::BrassRim,
        cast_shadow: false,
        ..Default::default()
    });
    let ped_top = t_pt(0.0, 0.844, 0.070);
    let ped_end = add3(ped_top, mul3(torso_ax, -0.012));
    let (pd1, pd2) = linear_cp(ped_top, ped_end);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: ped_top,
        cp1: pd1,
        cp2: pd2,
        cp3: ped_end,
        radii: [0.0016, 0.0028, 0.0046, 0.0044],
        focus,
        color_a: [0.95, 0.92, 0.88],
        color_b: [0.99, 0.97, 0.93],
        rough: 0.12,
        clearcoat: 0.85,
        mat: TSplineMatTag::PorcelainGlaze,
        cast_shadow: false,
        ..Default::default()
    });

    push_feminine_arm_and_hand(
        ts,
        neck_b_w,
        limbs.shoulder_l,
        limbs.elbow_l,
        limbs.wrist_l,
        limbs.hand_tip_l,
        -1.0,
        skin_a,
        skin_b,
        focus,
    );
    push_feminine_arm_and_hand(
        ts,
        neck_b_w,
        limbs.shoulder_r,
        limbs.elbow_r,
        limbs.wrist_r,
        limbs.hand_tip_r,
        1.0,
        skin_a,
        skin_b,
        focus,
    );
}

fn build_lady_fluted_skirt(ts: &mut HfTSplineSoA, p: &LadyPoseCtx<'_>) {
    let focus = p.focus;
    let mood = p.mood;
    let limbs = &p.limbs;
    let pelvis_world = p.pelvis_world;
    let neck_b_w = p.neck_b_w;
    let style = p.style;
    let time = p.time;
    let body_yaw = p.body_yaw;
    let spin_rate = p.spin_rate;
    let torso_yaw_off = p.torso_yaw_off;
    let torso_pitch = p.torso_pitch;
    let torso_roll = p.torso_roll;
    let skirt_flare = p.skirt_flare;
    let hover_world = p.hover_world;
    let hover_vel = p.hover_vel;
    let hover_strength = p.hover_strength;
    let torso_ax = norm3(sub3(neck_b_w, pelvis_world));
    let torso_fwd = norm3(rot_yxz([0.0, 0.0, 1.0], body_yaw + torso_yaw_off, torso_pitch, torso_roll));
    let torso_h = dot3(sub3(neck_b_w, pelvis_world), torso_ax).max(0.32);

    // Multi-Layer Deeply Pleated Couture Silk & Tulle Gown + Billowing SurfaceSheet Overskirt Flounces
    let skirt_dir = norm3(add3(mul3(torso_ax, 0.94), [0.0, 0.06, 0.0]));
    let waist_ring = add3(pelvis_world, mul3(torso_ax, torso_h * 0.20));
    let (skirt_len, bell_r1, bell_r2, bell_r3) = match style {
        DanceStyle::BalletPirouette => (
            0.46_f32,
            0.18 + skirt_flare * 0.09,
            0.34 + skirt_flare * 0.14,
            0.44 + skirt_flare * 0.17,
        ),
        DanceStyle::VienneseWaltz => (
            0.90_f32,
            0.18 + skirt_flare * 0.08,
            0.40 + skirt_flare * 0.16,
            0.66 + skirt_flare * 0.24,
        ),
        DanceStyle::SilkRibbonFlow => (
            0.68_f32,
            0.19 + skirt_flare * 0.09,
            0.38 + skirt_flare * 0.16,
            0.54 + skirt_flare * 0.20,
        ),
    };
    let overskirt_fwd = norm3(rot_y(torso_fwd, -0.35 * spin_rate));
    let mut skirt_bend = [0.0_f32, -0.045 * spin_rate];
    if hover_strength > 0.01 {
        let dv = sub3(waist_ring, hover_world);
        let imp = hf_impulse_falloff_f32(dot3(dv, dv), 2.5, focus) * hover_strength;
        let dir_n = norm3(dv);
        skirt_bend[0] = (skirt_bend[0] + dir_n[0] * imp * 0.09 + hover_vel[0] * imp * 0.016).clamp(-0.18, 0.18);
        skirt_bend[1] = (skirt_bend[1] + dir_n[2] * imp * 0.09 + hover_vel[2] * imp * 0.016).clamp(-0.18, 0.18);
    }
    let outer_twist = -spin_rate * 1.65 + 0.24 * fast_sin(time * 2.2);
    let gi_tint_dark = add3(mix3(mood.dress_dark, mood.dress_light, 0.20), mul3(p.gi_bounce_col, 0.12));
    // Tier 1: Graceful Gravity-Cascading Deeply Pleated Couture Silk Gown Bell (`detail_amp = 0.118`)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: waist_ring,
        cp1: mul3(skirt_dir, -1.0),
        cp2: overskirt_fwd,
        cp3: [0.0, skirt_len, outer_twist],
        radii: [0.088, bell_r1, bell_r2, bell_r3],
        cross_shape: [0.96, 1.04, 0.0, 0.0],
        axis_bend: skirt_bend,
        focus,
        color_a: gi_tint_dark,
        color_b: mood.dress_light,
        rough: 0.40,
        sss: 0.28,
        clearcoat: 0.14,
        lineiness: 0.90,
        detail_amp: 0.118 + 0.018 * skirt_flare,
        mat: TSplineMatTag::TunicFabric,
        cast_shadow: true,
        ..Default::default()
    });
    // Tier 2: Sheer pleated blush-ivory tulle petticoat peeking gracefully beneath the silk hem
    let tulle_a = add3(mix3(mood.dress_light, [0.94, 0.88, 0.86], 0.58), mul3(p.gi_bounce_col, 0.10));
    let tulle_b = mix3(mood.ribbon_col, [0.98, 0.95, 0.92], 0.65);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: waist_ring,
        cp1: mul3(skirt_dir, -1.0),
        cp2: overskirt_fwd,
        cp3: [skirt_len * 0.48, skirt_len + 0.042, outer_twist * 0.88],
        radii: [0.078, bell_r1 * 0.70, bell_r2 * 0.76, bell_r3 * 0.84],
        cross_shape: [0.95, 1.03, 0.0, 0.0],
        axis_bend: skirt_bend,
        focus,
        color_a: tulle_a,
        color_b: tulle_b,
        rough: 0.52,
        sss: 0.48,
        clearcoat: 0.0,
        lineiness: 0.90,
        detail_amp: 0.078,
        mat: TSplineMatTag::TunicFabric,
        cast_shadow: false,
        ..Default::default()
    });

    // Tier 3: Seamless Full-360 Live `XpbdWorld`-Driven Cascading Silk Chiffon Overskirt (`RevolutionLathe`)
    let mut xpbd_dx = 0.0_f32;
    let mut xpbd_dz = 0.0_f32;
    for pi in 0..8usize {
        let hem_p = p.xpbd_skirt_pts[pi * 2 + 1];
        xpbd_dx += hem_p[0] - waist_ring[0];
        xpbd_dz += hem_p[2] - waist_ring[2];
    }
    xpbd_dx *= 0.125;
    xpbd_dz *= 0.125;
    let xpbd_bend = [
        (skirt_bend[0] + xpbd_dx * 0.55).clamp(-0.22, 0.22),
        (skirt_bend[1] + xpbd_dz * 0.55).clamp(-0.22, 0.22),
    ];
    let xpbd_twist = outer_twist + (xpbd_dx - xpbd_dz) * 1.15;
    let over_dark = add3(mood.dress_dark, mul3(p.gi_bounce_col, 0.05));
    let over_light = add3(mix3(mood.dress_light, mood.ribbon_col, 0.12), mul3(p.gi_bounce_col, 0.06));
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: waist_ring,
        cp1: mul3(skirt_dir, -1.0),
        cp2: overskirt_fwd,
        cp3: [0.0, skirt_len * 0.86, xpbd_twist],
        radii: [0.092, bell_r1 * 1.06, bell_r2 * 1.04, bell_r3 * 0.96],
        cross_shape: [0.97, 1.03, 0.0, 0.0],
        axis_bend: xpbd_bend,
        focus,
        color_a: over_dark,
        color_b: over_light,
        rough: 0.34,
        sss: 0.32,
        clearcoat: 0.20,
        lineiness: 0.92,
        detail_amp: 0.132 + 0.018 * skirt_flare,
        mat: TSplineMatTag::TunicFabric,
        cast_shadow: true,
        ..Default::default()
    });

    // 10 Delicate Crimson & Blush-Champagne Stage Rose Petals (`SurfaceSheet` BlossomPetal) around dancer
    for pi in 0..10usize {
        let fp = pi as f32;
        let ang = fp * 2.39996 + 0.45;
        let dist = 0.74 + ((pi * 3) % 10) as f32 * 0.135;
        let (sa, ca) = ang.sin_cos();
        let px = pelvis_world[0] + ca * dist;
        let pz = pelvis_world[2] + sa * dist;
        let py = 0.014 + ((pi % 3) as f32) * 0.004;
        let yaw_p = ang + 0.7 * fp;
        let (sp, cp) = yaw_p.sin_cos();
        let dir_u = [cp * 0.024, 0.002, sp * 0.024];
        let dir_v = [-sp * 0.042, 0.004, cp * 0.042];
        let base_p = [px - dir_u[0] * 0.5, py, pz - dir_u[2] * 0.5];
        let (ca_p, cb_p) = if (pi & 1) == 0 {
            (mood.dress_dark, mood.dress_light)
        } else {
            ([0.86, 0.52, 0.56], [0.96, 0.84, 0.80])
        };
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SurfaceSheet,
            cp0: base_p,
            cp1: add3(base_p, dir_u),
            cp2: add3(base_p, dir_v),
            cp3: add3(add3(base_p, dir_u), dir_v),
            radii: [0.006, 0.005, 0.0, 3.0],
            focus,
            color_a: ca_p,
            color_b: cb_p,
            rough: 0.36,
            sss: 0.50,
            clearcoat: 0.20,
            mat: TSplineMatTag::BlossomPetal,
            cast_shadow: false,
            ..Default::default()
        });
    }

    // Continuous Cambered Wide Silk Dance Ribbons (`6` chained `SurfaceSheet` panels per wand) in `SilkRibbonFlow`
    if style == DanceStyle::SilkRibbonFlow {
        for &(wr, el, s_sgn) in &[
            (limbs.hand_tip_l, limbs.elbow_l, -1.0_f32),
            (limbs.hand_tip_r, limbs.elbow_r, 1.0_f32),
        ] {
            let wand_dir = norm3(add3(sub3(wr, el), [s_sgn * 0.20, 0.24, 0.05]));
            let wand_tip = add3(wr, mul3(wand_dir, 0.19));
            let (w_c1, w_c2) = linear_cp(wr, wand_tip);
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: wr,
                cp1: w_c1,
                cp2: w_c2,
                cp3: wand_tip,
                radii: [0.0052, 0.0044, 0.0036, 0.0030],
                focus,
                color_a: [0.88, 0.76, 0.44],
                color_b: [0.96, 0.90, 0.72],
                rough: 0.20,
                metal: 0.80,
                clearcoat: 0.35,
                mat: TSplineMatTag::BrassRim,
                cast_shadow: false,
                ..Default::default()
            });
            let mut knots = if s_sgn < 0.0 { p.xpbd_ribbon_l } else { p.xpbd_ribbon_r };
            knots[0] = wand_tip;
            let mut hws = [[0.0_f32; 3]; 7];
            for ki in 0..7usize {
                let u = (ki as f32) / 6.0;
                let tan_s = if ki == 0 {
                    sub3(knots[1], knots[0])
                } else if ki == 6 {
                    sub3(knots[6], knots[5])
                } else {
                    sub3(knots[ki + 1], knots[ki - 1])
                };
                let side_v = cross3(tan_s, [0.0, 0.0, 1.0]);
                let raw_hw = if dot3(side_v, side_v) > 1e-5 {
                    add3(mul3(norm3(side_v), 0.78), [0.0, 0.28, 0.0])
                } else {
                    [0.0, 1.0, 0.0]
                };
                let width = 0.044 * (1.0 - 0.38 * u);
                hws[ki] = mul3(norm3(raw_hw), width);
            }
            for ki in 0..6usize {
                let u0 = (ki as f32) / 6.0;
                let u1 = ((ki + 1) as f32) / 6.0;
                let ca = mix3(mood.dress_light, mood.ribbon_col, u0);
                let cb = mix3(mood.dress_light, mood.ribbon_col, u1);
                ts.push(HfTSplineDesc {
                    kind: TSplinePatchKind::SurfaceSheet,
                    cp0: sub3(knots[ki], hws[ki]),
                    cp1: add3(knots[ki], hws[ki]),
                    cp2: sub3(knots[ki + 1], hws[ki + 1]),
                    cp3: add3(knots[ki + 1], hws[ki + 1]),
                    radii: [0.008, 0.004, 0.0, 0.0],
                    wave_amp: 0.003,
                    wave_freq: 1.1,
                    wave_phase: -time * 4.4 + (ki as f32) * 0.8 + s_sgn,
                    focus,
                    color_a: ca,
                    color_b: cb,
                    rough: 0.26,
                    sss: 0.45,
                    clearcoat: 0.38,
                    lineiness: 0.92,
                    mat: TSplineMatTag::TunicFabric,
                    cast_shadow: false,
                    ..Default::default()
                });
            }
        }
    }
}

fn build_lady_head_and_face(ts: &mut HfTSplineSoA, p: &LadyPoseCtx<'_>) {
    let focus = p.focus;
    let skin_a = p.skin_a;
    let skin_b = p.skin_b;
    let neck_b_w = p.neck_b_w;
    let neck_t_w = p.neck_t_w;
    let head_piv_w = p.head_piv_w;
    let total_head_yaw = p.total_head_yaw;
    let head_pitch = p.head_pitch;
    let head_roll = p.head_roll;
    let blink = p.blink;
    let time = p.time;

    // Proportional cervical neck widening smoothly into upper torso (`blend_group = 1`)
    let neck_deep_b = mix3(p.pelvis_world, neck_b_w, 0.84);
    let neck_deep_t = add3(neck_t_w, [0.0, 0.014, 0.0]);
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: neck_deep_b,
        cp1: mix3(neck_deep_b, neck_deep_t, 0.35),
        cp2: mix3(neck_deep_b, neck_deep_t, 0.70),
        cp3: neck_deep_t,
        radii: [0.044, 0.033, 0.030, 0.031],
        cross_shape: [0.88, 1.04, 0.0, 0.0],
        focus,
        color_a: mix3(skin_a, skin_b, 0.45),
        color_b: mix3(skin_a, skin_b, 0.78),
        rough: 0.43,
        sss: 0.56,
        blend_group: 1,
        blend_k: 0.020,
        mat: TSplineMatTag::SkinSss,
        cast_shadow: true,
        ..Default::default()
    });

    let h_pt = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
        add3(head_piv_w, rot_yxz([lx, ly, lz], total_head_yaw, head_pitch, head_roll))
    };
    let ax_head_u = norm3(rot_yxz([0.0, 1.0, 0.0], total_head_yaw, head_pitch, head_roll));
    let ax_head_f = norm3(rot_yxz([0.0, 0.0, 1.0], total_head_yaw, head_pitch, head_roll));

    // Classical Feminine Oval Cranium activating soft FEM_LOBE_SOA craniofacial relief (`detail_amp = 0.42`)
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: h_pt(0.0, 0.0, 0.0),
        cp1: ax_head_u,
        cp2: ax_head_f,
        cp3: [0.0, 0.194, 0.012],
        radii: [0.024, 0.073, 0.090, 0.020],
        cross_shape: [1.02, 0.94, 0.0, 0.0],
        focus,
        color_a: mix3(skin_a, skin_b, 0.55),
        color_b: skin_b,
        rough: 0.37,
        sss: 0.64,
        blend_group: 1,
        blend_k: 0.022,
        mat: TSplineMatTag::SkinSss,
        detail_amp: 0.42,
        detail_freq: 12.0,
        cast_shadow: true,
        ..Default::default()
    });

    // Delicate Classical Feminine Nose Bridge + Tip
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: h_pt(0.0, 0.114, 0.075),
        cp1: h_pt(0.0, 0.097, 0.084),
        cp2: h_pt(0.0, 0.081, 0.090),
        cp3: h_pt(0.0, 0.076, 0.082),
        radii: [0.0044, 0.0038, 0.0056, 0.0040],
        focus,
        color_a: skin_a,
        color_b: skin_b,
        rough: 0.35,
        sss: 0.60,
        blend_group: 1,
        blend_k: 0.012,
        mat: TSplineMatTag::SkinSss,
        cast_shadow: false,
        ..Default::default()
    });

    // Soft Cupid's Bow Upper + Lower Lips over seamless FEM_LOBE_SOA cheekbones
    for &side in &[-1.0_f32, 1.0_f32] {
        // Sculpted Soft Rose-Terracotta Upper Lip Cupid's Bow Arch
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: h_pt(0.0, 0.0550, 0.0748),
            cp1: h_pt(side * 0.0052, 0.0574, 0.0738),
            cp2: h_pt(side * 0.0122, 0.0552, 0.0700),
            cp3: h_pt(side * 0.0185, 0.0528, 0.0660),
            radii: [0.0028, 0.0036, 0.0028, 0.0012],
            focus,
            color_a: [0.64, 0.28, 0.28],
            color_b: [0.76, 0.38, 0.37],
            rough: 0.24,
            sss: 0.50,
            clearcoat: 0.22,
            blend_group: 14,
            blend_k: 0.005,
            mat: TSplineMatTag::Lips,
            cast_shadow: false,
            ..Default::default()
        });
    }
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: h_pt(-0.017, 0.0512, 0.0660),
        cp1: h_pt(-0.0065, 0.0472, 0.0744),
        cp2: h_pt(0.0065, 0.0472, 0.0744),
        cp3: h_pt(0.017, 0.0512, 0.0660),
        radii: [0.0014, 0.0044, 0.0044, 0.0014],
        focus,
        color_a: [0.68, 0.31, 0.31],
        color_b: [0.78, 0.40, 0.39],
        rough: 0.22,
        sss: 0.52,
        clearcoat: 0.25,
        blend_group: 14,
        blend_k: 0.005,
        mat: TSplineMatTag::Lips,
        cast_shadow: false,
        ..Default::default()
    });

    // Properly Recessed Warm-Hazel Almond Eyes + Natural Relaxed Upper/Lower Lids & Fine Lashes
    for &side in &[-1.0_f32, 1.0_f32] {
        let (al1, al2) = linear_cp(h_pt(side * 0.0046, 0.0785, 0.0835), h_pt(side * 0.0118, 0.0768, 0.0770));
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: h_pt(side * 0.0046, 0.0785, 0.0835),
            cp1: al1,
            cp2: al2,
            cp3: h_pt(side * 0.0118, 0.0768, 0.0770),
            radii: [0.0030, 0.0034, 0.0030, 0.0022],
            focus,
            color_a: skin_a,
            color_b: skin_b,
            rough: 0.38,
            sss: 0.54,
            blend_group: 1,
            blend_k: 0.009,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: false,
            ..Default::default()
        });
        let ec0 = h_pt(side * 0.0265, 0.112, 0.052);
        let ec3 = h_pt(side * 0.0265, 0.112, 0.0680);
        let (ec1, ec2) = linear_cp(ec0, ec3);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: ec0,
            cp1: ec1,
            cp2: ec2,
            cp3: ec3,
            radii: [0.0086, 0.0104, 0.0102, 0.0088 * (1.0 - blink * 0.78)],
            focus,
            color_a: [0.93, 0.91, 0.88],
            color_b: [0.30, 0.42, 0.24],
            rough: 0.018,
            clearcoat: 0.99,
            mat: TSplineMatTag::EyeIris,
            cast_shadow: false,
            ..Default::default()
        });
        let lid_in = h_pt(side * 0.0150, 0.1108, 0.0708);
        let lid_out = h_pt(side * 0.0380, 0.1120, 0.0668);
        let hood_top = h_pt(side * 0.0265, 0.1168 - blink * 0.005, 0.0752);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: lid_in,
            cp1: mix3(lid_in, hood_top, 0.65),
            cp2: mix3(lid_out, hood_top, 0.65),
            cp3: lid_out,
            radii: [0.0020, 0.0036, 0.0036, 0.0020],
            focus,
            color_a: [0.68, 0.45, 0.36],
            color_b: skin_b,
            rough: 0.40,
            sss: 0.54,
            blend_group: 1,
            blend_k: 0.006,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: false,
            ..Default::default()
        });
        let lash_top = h_pt(side * 0.0265, 0.1148 - blink * 0.005, 0.0764);
        let lash_wing = h_pt(side * 0.0395, 0.1125, 0.0678);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: h_pt(side * 0.0150, 0.1108, 0.0716),
            cp1: mix3(h_pt(side * 0.0150, 0.1108, 0.0716), lash_top, 0.65),
            cp2: mix3(lash_wing, lash_top, 0.65),
            cp3: lash_wing,
            radii: [0.0009, 0.0014, 0.0014, 0.0009],
            focus,
            color_a: [0.06, 0.038, 0.028],
            color_b: [0.10, 0.062, 0.044],
            rough: 0.36,
            lineiness: 0.90,
            mat: TSplineMatTag::HairMarschner,
            cast_shadow: false,
            ..Default::default()
        });
        let lid_bot = h_pt(side * 0.0265, 0.1068 + blink * 0.004, 0.0736);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: lid_in,
            cp1: mix3(lid_in, lid_bot, 0.65),
            cp2: mix3(lid_out, lid_bot, 0.65),
            cp3: lid_out,
            radii: [0.0014, 0.0020, 0.0020, 0.0014],
            focus,
            color_a: skin_a,
            color_b: skin_b,
            rough: 0.42,
            sss: 0.54,
            blend_group: 1,
            blend_k: 0.006,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: false,
            ..Default::default()
        });
        // Delicate arched natural eyebrow seated gently on supraorbital ridge
        let b_in = h_pt(side * 0.0145, 0.1255, 0.0772);
        let b_pk = h_pt(side * 0.0285, 0.1295, 0.0762);
        let b_out = h_pt(side * 0.0420, 0.1235, 0.0695);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: b_in,
            cp1: mix3(b_in, b_pk, 0.65),
            cp2: mix3(b_out, b_pk, 0.65),
            cp3: b_out,
            radii: [0.0016, 0.0020, 0.0016, 0.0008],
            cross_shape: [1.0, 0.88, 0.0, 0.0],
            focus,
            color_a: [0.12, 0.058, 0.034],
            color_b: [0.22, 0.115, 0.068],
            rough: 0.44,
            lineiness: 0.92,
            mat: TSplineMatTag::HairMarschner,
            cast_shadow: false,
            ..Default::default()
        });
        // Anatomically seated Ear + Swinging Pearl Drop Earring
        let ear_t = h_pt(side * 0.074, 0.120, -0.006);
        let ear_m = h_pt(side * 0.078, 0.100, -0.010);
        let ear_b = h_pt(side * 0.072, 0.080, -0.005);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: ear_t,
            cp1: ear_m,
            cp2: ear_m,
            cp3: ear_b,
            radii: [0.0072, 0.0094, 0.0078, 0.0060],
            cross_shape: [0.65, 1.18, 0.0, 0.0],
            focus,
            color_a: skin_a,
            color_b: skin_b,
            rough: 0.42,
            sss: 0.50,
            blend_group: 1,
            blend_k: 0.010,
            mat: TSplineMatTag::SkinSss,
            cast_shadow: false,
            ..Default::default()
        });
        let pearl_c = add3(ear_b, [side * 0.003 * fast_sin(time * 3.0 + side), -0.013, 0.0]);
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: ear_b,
            cp1: mix3(ear_b, pearl_c, 0.35),
            cp2: mix3(ear_b, pearl_c, 0.70),
            cp3: pearl_c,
            radii: [0.0016, 0.0016, 0.0048, 0.0052],
            focus,
            color_a: [0.95, 0.92, 0.87],
            color_b: [0.98, 0.96, 0.92],
            rough: 0.13,
            clearcoat: 0.80,
            mat: TSplineMatTag::PorcelainGlaze,
            cast_shadow: false,
            ..Default::default()
        });
    }
}

fn build_lady_hair_tresses(ts: &mut HfTSplineSoA, p: &LadyPoseCtx<'_>) {
    let focus = p.focus;
    let skirt_flare = p.skirt_flare;
    let total_head_yaw = p.total_head_yaw;
    let head_pitch = p.head_pitch;
    let head_roll = p.head_roll;
    let head_piv_w = p.head_piv_w;
    let hover_world = p.hover_world;
    let hover_vel = p.hover_vel;
    let hover_strength = p.hover_strength;
    let h_pt = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
        add3(head_piv_w, rot_yxz([lx, ly, lz], total_head_yaw, head_pitch, head_roll))
    };
    let ax_head_u = norm3(rot_yxz([0.0, 1.0, 0.0], total_head_yaw, head_pitch, head_roll));
    let ax_head_f = norm3(rot_yxz([0.0, 0.0, 1.0], total_head_yaw, head_pitch, head_roll));

    // Smooth Rounded Chestnut Marschner Hair Crown covering scalp top completely (`tjunc = 0.35`, zero cone poke)
    let hair_dark = [0.075, 0.032, 0.018];
    let hair_light = [0.34, 0.165, 0.082];
    ts.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: h_pt(0.0, 0.128, -0.018),
        cp1: norm3(add3(mul3(ax_head_u, 0.94), mul3(ax_head_f, -0.34))),
        cp2: ax_head_f,
        cp3: [0.004, 0.094, 0.0],
        radii: [0.080, 0.096, 0.084, 0.020],
        cross_shape: [0.98, 0.96, 0.0, 0.0],
        focus,
        tjunc: 0.35,
        color_a: hair_dark,
        color_b: hair_light,
        rough: 0.28,
        lineiness: 0.96,
        blend_group: 10,
        blend_k: 0.022,
        mat: TSplineMatTag::HairMarschner,
        cast_shadow: true,
        ..Default::default()
    });
    // Swept Overlapping Parted Temple & Hairline Waves closing center part cleanly above forehead & around ears
    for &side in &[-1.0_f32, 1.0_f32] {
        for &(y_top, dz, x_tem, y_ear, z_nape) in &[
            (0.178_f32, 0.044_f32, 0.048_f32, 0.148_f32, -0.044_f32),
            (0.188, 0.028, 0.056, 0.138, -0.054),
            (0.198, 0.012, 0.064, 0.126, -0.062),
            (0.204, -0.006, 0.068, 0.114, -0.068),
            (0.200, -0.024, 0.069, 0.102, -0.074),
            (0.190, -0.040, 0.066, 0.090, -0.078),
        ] {
            let w0 = h_pt(side * 0.002, y_top, dz + 0.002);
            let w1 = h_pt(side * (x_tem + 0.006), y_top - 0.016, dz - 0.010);
            let w2 = h_pt(side * 0.074, y_ear, -0.018);
            let w3 = h_pt(side * 0.028, 0.076, z_nape - 0.010);
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: w0,
                cp1: w1,
                cp2: w2,
                cp3: w3,
                radii: [0.0135, 0.0175, 0.0155, 0.0095],
                cross_shape: [1.18, 0.68, 0.0, 0.0],
                focus,
                color_a: hair_dark,
                color_b: hair_light,
                rough: 0.28,
                lineiness: 0.96,
                blend_group: 10,
                blend_k: 0.022,
                spine_tension: 0.70,
                twist: side * 0.8,
                mat: TSplineMatTag::HairMarschner,
                cast_shadow: false,
                ..Default::default()
            });
        }
    }
    // Soft face-framing chestnut side tendrils sweeping gracefully behind cheek contour
    for &side in &[-1.0_f32, 1.0_f32] {
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: h_pt(side * 0.056, 0.146, 0.018),
            cp1: h_pt(side * 0.072, 0.118, 0.012),
            cp2: h_pt(side * 0.068, 0.088, 0.006 + 0.002 * fast_sin(p.time * 2.1 + side)),
            cp3: h_pt(side * 0.058, 0.064, -0.004),
            radii: [0.0088, 0.0076, 0.0052, 0.0026],
            cross_shape: [1.15, 0.72, 0.0, 0.0],
            focus,
            color_a: hair_dark,
            color_b: hair_light,
            rough: 0.27,
            lineiness: 0.96,
            blend_group: 10,
            blend_k: 0.018,
            mat: TSplineMatTag::HairMarschner,
            cast_shadow: false,
            ..Default::default()
        });
    }
    if p.style == DanceStyle::BalletPirouette {
        // High Classical Braided Ballerina Chignon + Coils + Snugly Seated Pearl/Crystal Tiara
        let bun_c = h_pt(0.0, 0.148, -0.082);
        let bun_ax = norm3(add3(mul3(ax_head_f, -0.82), mul3(ax_head_u, -0.57)));
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::RevolutionLathe,
            cp0: bun_c,
            cp1: bun_ax,
            cp2: ax_head_u,
            cp3: [-0.015, 0.056, 0.0],
            radii: [0.020, 0.048, 0.046, 0.018],
            cross_shape: [1.04, 0.96, 0.0, 0.0],
            focus,
            color_a: hair_dark,
            color_b: hair_light,
            rough: 0.27,
            lineiness: 0.96,
            blend_group: 10,
            blend_k: 0.022,
            mat: TSplineMatTag::HairMarschner,
            cast_shadow: true,
            ..Default::default()
        });
        for &r_coil in &[-1.0_f32, 1.0_f32] {
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: h_pt(r_coil * 0.036, 0.148, -0.072),
                cp1: h_pt(0.0, 0.175 + r_coil * 0.008, -0.102),
                cp2: h_pt(-r_coil * 0.036, 0.146, -0.108),
                cp3: h_pt(0.0, 0.118, -0.090),
                radii: [0.0095, 0.0125, 0.0115, 0.0085],
                focus,
                color_a: hair_dark,
                color_b: hair_light,
                rough: 0.27,
                lineiness: 0.96,
                blend_group: 10,
                blend_k: 0.018,
                mat: TSplineMatTag::HairMarschner,
                cast_shadow: false,
                ..Default::default()
            });
        }
        // Seated Gilded Tiara Band + Center Gem nestled flush onto hair crown (`y = 0.194`)
        ts.push(HfTSplineDesc {
            kind: TSplinePatchKind::SweptTube,
            cp0: h_pt(-0.062, 0.162, 0.014),
            cp1: h_pt(-0.030, 0.194, 0.024),
            cp2: h_pt(0.030, 0.194, 0.024),
            cp3: h_pt(0.062, 0.162, 0.014),
            radii: [0.0022, 0.0040, 0.0040, 0.0022],
            focus,
            color_a: [0.92, 0.80, 0.44],
            color_b: [0.98, 0.95, 0.88],
            rough: 0.14,
            metal: 0.72,
            clearcoat: 0.85,
            mat: TSplineMatTag::BrassRim,
            cast_shadow: false,
            ..Default::default()
        });
        for &(jx, jy, jz, jr, is_crys) in &[
            (0.0_f32, 0.200_f32, 0.026_f32, 0.0046_f32, true),
            (-0.024, 0.192, 0.024, 0.0036, false),
            (0.024, 0.192, 0.024, 0.0036, false),
        ] {
            let jp0 = h_pt(jx, jy - jr, jz);
            let jp3 = h_pt(jx, jy + jr, jz);
            let (jp1, jp2) = linear_cp(jp0, jp3);
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: jp0,
                cp1: jp1,
                cp2: jp2,
                cp3: jp3,
                radii: [jr * 0.45, jr, jr, jr * 0.45],
                focus,
                color_a: if is_crys { [0.88, 0.94, 1.0] } else { [0.96, 0.93, 0.88] },
                color_b: [0.99, 0.98, 0.95],
                rough: if is_crys { 0.03 } else { 0.12 },
                clearcoat: 0.95,
                mat: if is_crys { TSplineMatTag::CanopyGlass } else { TSplineMatTag::PorcelainGlaze },
                cast_shadow: false,
                ..Default::default()
            });
        }
    } else if p.strands.n_strands >= 16 && p.strands.segs_per_strand >= 6 {
        // 16 Live `StrandSoA` + `HfParticulateField` Physics-Driven Flowing Chestnut Marschner Tresses
        let segs = p.strands.segs_per_strand;
        let step_s = p.strands.n_strands.min(18);
        for hi in 0..16usize {
            let s_idx = (hi * step_s) / 16;
            let b = s_idx * segs;
            let pt = |k: usize| -> [f32; 3] {
                [p.strands.px[b + k], p.strands.py[b + k], p.strands.pz[b + k]]
            };
            let root = pt(0);
            let mut p1 = pt(2);
            let mut p2 = pt(4);
            let mut p3 = pt(5);
            if skirt_flare > 0.25 {
                let lift = (skirt_flare - 0.25) * 0.032;
                p1[1] += lift * 0.4;
                p2[1] += lift * 0.7;
                p3[1] += lift;
            }
            if hover_strength > 0.01 {
                let dv = sub3(p3, hover_world);
                let imp = hf_impulse_falloff_f32(dot3(dv, dv), 2.5, focus) * hover_strength;
                let nudge = add3(mul3(norm3(dv), imp * 0.08), mul3(hover_vel, imp * 0.018));
                p2 = add3(p2, mul3(nudge, 0.5));
                p3 = add3(p3, nudge);
            }
            p1[1] = p1[1].min(root[1] - 0.04);
            p2[1] = p2[1].min(root[1] - 0.10);
            p3[1] = p3[1].min(root[1] - 0.16);
            ts.push(HfTSplineDesc {
                kind: TSplinePatchKind::SweptTube,
                cp0: root,
                cp1: p1,
                cp2: p2,
                cp3: p3,
                radii: [0.017, 0.020, 0.014, 0.0045],
                cross_shape: [1.22, 0.68, 0.0, 0.0],
                focus,
                color_a: hair_dark,
                color_b: hair_light,
                rough: 0.28,
                lineiness: 0.96,
                blend_group: 10,
                blend_k: 0.028,
                spine_tension: 0.72,
                twist: 1.6,
                mat: TSplineMatTag::HairMarschner,
                cast_shadow: (hi & 3) == 0,
                ..Default::default()
            });
        }
    }
}

pub fn build_lady_anatomy_tsplines(ts: &mut HfTSplineSoA, p: &LadyPoseCtx<'_>) {
    build_lady_stage_and_legs(ts, p);
    build_lady_bodice_and_arms(ts, p);
    build_lady_fluted_skirt(ts, p);
    build_lady_head_and_face(ts, p);
    build_lady_hair_tresses(ts, p);
}
