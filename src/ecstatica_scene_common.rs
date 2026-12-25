//! Shared Orbit Camera, Screen-Ray Hover Cursor, and Showcase RenderParams Helpers.
//!
//! Leaf scene-utility module consolidating the camera framing, cursor-breeze physics,
//! and render-parameter assembly across interactive EcstaticaHF showcases (`ecstatica_models`,
//! `lady_dancing_scene`, `real_garden_scene`). Imports only `ecstatica_core`, `ecstatica_engine`,
//! and `hyperfocal` (`cycles=0`, zero external crates, zero unchecked unwrap calls).

use crate::ecstatica_core::{add3, dot3, mul3, norm3, sub3};
use crate::ecstatica_engine::{CameraFrame, RenderParams};
use crate::hyperfocal::hf_asinh_fast_f32;

/// Casts a normalized `[0..1]` screen coordinate through `cam` into a normalized world ray.
#[inline]
pub fn screen_ray_dir(norm_x: f32, norm_y: f32, cam: &CameraFrame) -> [f32; 3] {
    let sx = (norm_x.clamp(0.0, 1.0) * 2.0 - 1.0) * cam.aspect * cam.tan_half_fov;
    let sy = (1.0 - norm_y.clamp(0.0, 1.0) * 2.0) * cam.tan_half_fov;
    norm3([
        cam.fwd[0] + cam.right[0] * sx + cam.up[0] * sy,
        cam.fwd[1] + cam.right[1] * sx + cam.up[1] * sy,
        cam.fwd[2] + cam.right[2] * sx + cam.up[2] * sy,
    ])
}

/// Configuration parameters for interactive cursor hover breeze/impulse updates.
#[derive(Clone, Copy, Debug)]
pub struct HoverCursorSpec {
    pub target_pos: [f32; 3],
    pub min_denom: f32,
    pub min_depth: f32,
    pub t_min: f32,
    pub t_max: f32,
    pub max_speed: f32,
    pub boost_max: f32,
    pub min_floor_strength: f32,
    pub strength_gain: f32,
    pub max_strength: f32,
    pub init_vel: [f32; 3],
    pub init_strength: f32,
}

/// Projects screen cursor onto a camera-facing plane at `spec.target_pos` and updates smoothed
/// hover world position, velocity, and field strength.
pub fn update_hover_cursor(
    norm_x: f32,
    norm_y: f32,
    cam: &CameraFrame,
    dt: f32,
    spec: HoverCursorSpec,
    hover_active: &mut bool,
    hover_world: &mut [f32; 3],
    hover_vel: &mut [f32; 3],
    hover_strength: &mut f32,
) -> [f32; 3] {
    let rd = screen_ray_dir(norm_x, norm_y, cam);
    let denom = dot3(rd, cam.fwd).max(spec.min_denom);
    let tgt_depth = dot3(sub3(spec.target_pos, cam.eye), cam.fwd).max(spec.min_depth);
    let t_hit = (tgt_depth / denom).clamp(spec.t_min, spec.t_max);
    let next_pos = add3(cam.eye, mul3(rd, t_hit));
    let inv_dt = 1.0 / dt.clamp(0.008, 0.05);
    if *hover_active {
        let dv = mul3(sub3(next_pos, *hover_world), inv_dt);
        let mag = dot3(dv, dv).sqrt();
        let capped = if mag > spec.max_speed {
            mul3(dv, spec.max_speed / mag)
        } else {
            dv
        };
        *hover_vel = [
            hover_vel[0] * 0.45 + capped[0] * 0.55,
            hover_vel[1] * 0.45 + capped[1] * 0.55,
            hover_vel[2] * 0.45 + capped[2] * 0.55,
        ];
        let boost = (mag * 0.14).clamp(0.45, spec.boost_max);
        *hover_strength =
            (hover_strength.max(spec.min_floor_strength) + boost * spec.strength_gain)
                .clamp(0.0, spec.max_strength);
    } else {
        *hover_vel = spec.init_vel;
        *hover_strength = spec.init_strength;
        *hover_active = true;
    }
    *hover_world = next_pos;
    next_pos
}

/// Computes an orbit/pan `CameraFrame` clamped to floor/ceiling safety bounds.
#[allow(clippy::too_many_arguments)]
pub fn compute_orbit_camera_frame(
    target_base: [f32; 3],
    pan_x: f32,
    pan_y: f32,
    yaw: f32,
    pitch: f32,
    dist: f32,
    pitch_min: f32,
    pitch_max: f32,
    min_tgt_y: f32,
    min_eye_y: f32,
    fov_deg: f32,
    w: usize,
    h: usize,
) -> CameraFrame {
    let (sy, cy) = yaw.sin_cos();
    let p_clamp = pitch.clamp(pitch_min, pitch_max);
    let (sp, cp) = p_clamp.sin_cos();
    let tgt = [
        target_base[0] + pan_x * cy,
        (target_base[1] + pan_y).max(min_tgt_y),
        target_base[2] - pan_x * sy,
    ];
    let mut eye = add3(tgt, [dist * cp * sy, dist * sp, dist * cp * cy]);
    if eye[1] < min_eye_y {
        eye[1] = min_eye_y;
    }
    CameraFrame::build(eye, tgt, fov_deg, w, h)
}

/// Resets orbit camera pan offsets and applies the scene's target/angle/distance pose.
#[allow(clippy::too_many_arguments)]
pub fn apply_orbit_reset(
    pan_x: &mut f32,
    pan_y: &mut f32,
    target_base: &mut [f32; 3],
    yaw: &mut f32,
    pitch: &mut f32,
    dist: &mut f32,
    pose: ([f32; 3], f32, f32, f32),
) {
    *pan_x = 0.0;
    *pan_y = 0.0;
    *target_base = pose.0;
    *yaw = pose.1;
    *pitch = pose.2;
    *dist = pose.3;
}

/// Parameter descriptor used to assemble showcase `RenderParams` uniformly.
#[derive(Clone, Copy, Debug)]
pub struct ShowcaseRenderSpec {
    pub mood_id: usize,
    pub sun_dir: [f32; 3],
    pub sun_col: [f32; 3],
    pub sky_zenith: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub sun_glow_col: [f32; 3],
    pub fog_col: [f32; 3],
    pub water_shallow: [f32; 3],
    pub water_deep: [f32; 3],
    pub star_intensity: f32,
    pub fog_density: f32,
    pub mist_shafts: f32,
    pub ecc: f32,
    pub focus: f32,
    pub smin_scale: f32,
    pub focal_dist: f32,
    pub aperture_fstop: f32,
    pub dof_strength: f32,
    pub bloom_strength: f32,
    pub exposure: f32,
    pub time: f32,
    pub kart_pos: [f32; 3],
    pub harmony_pulse: f32,
    pub showcase_env: u8,
}

/// Builds a normalized `RenderParams` from a `ShowcaseRenderSpec`.
pub fn build_showcase_render_params(s: ShowcaseRenderSpec) -> RenderParams {
    RenderParams {
        mood_id: s.mood_id,
        sun_dir: norm3(s.sun_dir),
        sun_col: s.sun_col,
        sky_zenith: s.sky_zenith,
        sky_horizon: s.sky_horizon,
        sun_glow_col: s.sun_glow_col,
        fog_col: s.fog_col,
        water_shallow: s.water_shallow,
        water_deep: s.water_deep,
        star_intensity: s.star_intensity,
        fog_density: s.fog_density,
        mist_shafts: s.mist_shafts,
        ecc: s.ecc,
        focus: s.focus,
        inv_asinh_focus: 1.0 / hf_asinh_fast_f32(s.focus).max(1e-4),
        smin_scale: s.smin_scale,
        focal_dist: s.focal_dist,
        aperture_fstop: s.aperture_fstop,
        dof_strength: s.dof_strength,
        bloom_strength: s.bloom_strength,
        exposure: s.exposure,
        time: s.time,
        track_s_kart: 0.0,
        kart_pos: s.kart_pos,
        harmony_pulse: s.harmony_pulse,
        showcase_env: s.showcase_env,
    }
}
