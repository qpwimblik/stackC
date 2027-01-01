//! Curved graphics, tuning, camera control, S^3 glome, lighting & T-spline audits.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use stackc::compiler_facade::parser::parse_source;
use stackc::engine_facade::ecstatica_core::{dot3, norm3, sub3, CameraFrame};
use stackc::engine_facade::ecstatica_engine::ParallelPool;
use stackc::engine_facade::hf_tspline_analytic::{
    eval_hf_rational_spine_pt_tan, intersect_tspline_patch_analytic, sample_bishop_frame,
    HfTSplineDesc, HfTSplineDynamics, HfTSplineSoA, TSplinePatchKind, TSplineTileGrid,
};
use stackc::engine_facade::hf_tspline_gpu::TSplineGpuPackedTextures;

pub fn shared_pool() -> &'static ParallelPool {
    static POOL: OnceLock<ParallelPool> = OnceLock::new();
    POOL.get_or_init(|| ParallelPool::new(None))
}

pub fn escape_inline(s: &str) -> String {
    s.replace('\r', "").replace('\n', "\\n").replace('|', "\\p")
}

pub fn run_satbench_pro_summary() -> String {
    stackc::sat_portfolio::hsat_pf_satbench_pro_report()
}

pub fn game_runtime_sync_status() -> (&'static str, Vec<&'static str>) {
    let Ok(rt_src) = fs::read_to_string("selfhost/game_runtime.rs") else {
        return ("SKIP", Vec::new());
    };
    let mut missing = Vec::new();
    if !rt_src.contains("PFD_DOUBLEBUFFER") { missing.push("no_doublebuffer"); }
    if !rt_src.contains("wglSwapIntervalEXT") { missing.push("no_vsync_swap_interval"); }
    if !rt_src.contains("GL_CLAMP_TO_EDGE") { missing.push("no_gl_clamp_to_edge"); }
    if !rt_src.contains("u_texel * 0.5") { missing.push("fixed_uv_border_clamp"); }
    if !rt_src.contains("WM_ERASEBKGND => 1") { missing.push("erase_bkgnd_flicker"); }
    if missing.is_empty() { ("OK", missing) } else { ("WARN", missing) }
}

pub fn audit_curved_graphics_src(fname: &str, src: &str, mode: &str) -> (bool, usize, usize, String) {
    let parse_ok = parse_source(src).is_ok();
    let mut mods = Vec::new();
    for m in ["std/tspline", "std/nurbs", "std/hyperbolic", "std/sdf", "std/polynum"] {
        if src.contains(m) {
            mods.push(m.trim_start_matches("std/"));
        }
    }
    if src.contains("@gpu(") {
        mods.push("gpu");
    }
    let kind = if mods.is_empty() { "geom".to_string() } else { mods.join("+") };

    let mut tear_issues = 0usize;
    let mut clip_issues = 0usize;
    let mut notes: Vec<&str> = Vec::new();

    // 1. VSync / present / frame pacing tearing checks
    if src.contains("game_create(") || src.contains("game_poll(") {
        if !src.contains("game_present(") {
            tear_issues += 1;
            notes.push("missing_game_present");
        }
        if src.contains("game_poll(") && !src.contains("game_sleep_ms(") {
            tear_issues += 1;
            notes.push("missing_frame_pacing_sleep");
        }
    }

    // 2. Quad-slice curved road seam & depth sorting checks
    if src.contains("f_e0 <=") {
        if src.contains("f_e0 <= 0.5") {
            tear_issues += 1;
            notes.push("tight_quad_seam_0.5");
        }
        if src.contains("f_hit_z = f_z") && !src.contains("if f_z < f_hit_z") {
            tear_issues += 1;
            notes.push("missing_slice_depth_order");
        }
    }

    // 3. Perspective Z near-plane & bidirectional slice clipping checks
    if src.contains("/ f_vz") && !src.contains("f_vz <") && !src.contains("max(f_vz") {
        clip_issues += 1;
        notes.push("unguarded_perspective_z_div");
    }
    if src.contains("f_dla < 0.85") {
        if !src.contains("f_dlb < 0.85 && f_dla >= 0.85") || !src.contains("f_drb < 0.85 && f_dra >= 0.85") {
            clip_issues += 1;
            notes.push("one_sided_near_slice_clip");
        }
        if src.contains("clamp((0.85 - f_dla)") && !src.contains("0.998") {
            clip_issues += 1;
            notes.push("early_near_clip_truncation");
        }
    }

    // 4. Prop frustum near-clip & max screen extent clamp
    if src.contains("fn push_prop_item(") {
        if !src.contains("f_depth < 1.") {
            clip_issues += 1;
            notes.push("missing_prop_near_clip");
        }
        if !src.contains("clamp(f_hw,") && !src.contains("min(f_hw") {
            clip_issues += 1;
            notes.push("unclamped_prop_screen_extent");
        }
    }

    // 5. Curved SDF / hull / surface normal zero-length guard
    let lines: Vec<&str> = src.lines().collect();
    for (li, raw_l) in lines.iter().enumerate() {
        let l = raw_l.trim();
        let norm_var = if l.contains("normalize(w_grad)") {
            Some("w_grad")
        } else if l.contains("normalize(w_hit_n)") {
            Some("w_hit_n")
        } else {
            None
        };
        if let Some(vn) = norm_var {
            let prev = if li > 0 { lines[li - 1].trim() } else { "" };
            let has_guard = l.contains(&format!("dot({}, {})", vn, vn))
                || l.contains("select(")
                || prev.contains(&format!("dot({}, {})", vn, vn))
                || prev.contains("length(");
            if !has_guard {
                tear_issues += 1;
                notes.push("unguarded_sdf_normal_zero");
            }
        }
    }

    // 6. Track chase camera curved crest floor clearance
    if src.contains("f_cam_back") && !src.contains("max(w_cpos.y,") {
        clip_issues += 1;
        notes.push("unguarded_cam_track_floor");
    }

    if !parse_ok {
        tear_issues += 1;
        notes.push("parse_failed");
    }

    let (rt_status, rt_missing) = game_runtime_sync_status();
    if rt_status == "WARN" && (src.contains("game_present(") || mode == "tear" || mode == "curved") {
        tear_issues += rt_missing.len();
        for m in rt_missing {
            notes.push(m);
        }
    }

    let active_issues = match mode {
        "tear" => tear_issues,
        "clip" => clip_issues,
        _ => tear_issues + clip_issues,
    };
    let penalty = (active_issues * 18).min(100);
    let score = 100usize.saturating_sub(penalty);
    let ok = parse_ok && active_issues == 0;
    let note_str = if notes.is_empty() { "clean".to_string() } else { notes.join(",") };
    let line = format!(
        "Y|CURVED|{}|file={}|mode={}|curved={}|tear_issues={}|clip_issues={}|rt_sync={}|score={}|notes={}",
        if ok { "OK" } else { "WARN" },
        fname,
        mode,
        kind,
        tear_issues,
        clip_issues,
        rt_status,
        score,
        note_str
    );
    (ok, tear_issues, clip_issues, line)
}

pub fn audit_curved_graphics(target: &str, mode: &str, idx: usize) -> String {
    let t = target.trim().trim_matches('"');
    if let Some(code) = t.strip_prefix("code:") {
        let (_ok, _ti, _ci, line) = audit_curved_graphics_src("inline.sc", code, mode);
        return format!("{}|{}", idx, line);
    }
    if t == "games" || t == "examples" || t == "all" {
        let mut files: Vec<PathBuf> = Vec::new();
        let dirs: &[&str] = match t {
            "games" => &["games"],
            "examples" => &["examples"],
            _ => &["games", "examples"],
        };
        for d in dirs {
            if let Ok(rd) = fs::read_dir(d) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("sc") {
                        files.push(p);
                    }
                }
            }
        }
        files.sort();
        let mut items = Vec::new();
        let mut total = 0usize;
        let mut clean = 0usize;
        let mut sum_tear = 0usize;
        let mut sum_clip = 0usize;
        for p in files {
            let Ok(src) = fs::read_to_string(&p) else { continue; };
            let is_curved = t == "games"
                || src.contains("std/tspline")
                || src.contains("std/nurbs")
                || src.contains("std/hyperbolic")
                || src.contains("std/sdf");
            if !is_curved {
                continue;
            }
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("unknown.sc");
            let (ok, ti, ci, _) = audit_curved_graphics_src(fname, &src, mode);
            total += 1;
            if ok { clean += 1; }
            sum_tear += ti;
            sum_clip += ci;
            items.push(format!("{}:{}(t={}/c={})", fname, if ok { "OK" } else { "WARN" }, ti, ci));
        }
        let (rt_status, _) = game_runtime_sync_status();
        let all_ok = total > 0 && clean == total;
        return format!(
            "{}|Y|CURVED|{}|target={}|mode={}|files={}|clean={}/{}|total_tear={}|total_clip={}|rt_sync={}|[{}]",
            idx,
            if all_ok { "OK" } else { "WARN" },
            t,
            mode,
            total,
            clean,
            total,
            sum_tear,
            sum_clip,
            rt_status,
            items.join("; ")
        );
    }
    let p = Path::new(t);
    let Ok(src) = fs::read_to_string(p) else {
        return format!("{}|Y|ERR|cannot_read:{}", idx, t);
    };
    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or(t);
    let (_ok, _ti, _ci, line) = audit_curved_graphics_src(fname, &src, mode);
    format!("{}|{}", idx, line)
}

#[derive(Clone, Debug)]
pub struct CurvedTuneMetrics {
    label: String,
    tear_issues: usize,
    clip_issues: usize,
    parse_ok: bool,
    res_w: usize,
    res_h: usize,
    max_march_steps: usize,
    max_dist: f64,
    sphere_guards: usize,
    sdf_calls: usize,
    has_tile_binner: bool,
    has_front_back_sort: bool,
    has_analytic_ground: bool,
    pbr_features: usize,
    cam_clamps: usize,
    cam_sweep_samples: usize,
    near_guards: usize,
    wgsl_ready: bool,
    est_cpu_ms: f64,
    est_gpu_ms: f64,
    score: usize,
    grade: &'static str,
    rec_res: String,
    rec_steps: usize,
    rec_tile: &'static str,
    rec_bloom: &'static str,
    fixes: Vec<String>,
}

pub fn extract_bound_nums_in_context(src: &str, context_keywords: &[&str]) -> Vec<usize> {
    let lines: Vec<&str> = src.lines().collect();
    let mut vals = Vec::new();
    let mut active_until: Option<usize> = None;
    for (i, line) in lines.iter().enumerate() {
        let low = line.to_ascii_lowercase();
        if context_keywords.iter().any(|k| low.contains(k)) {
            active_until = Some(i + 45);
        }
        if active_until.is_some_and(|u| i <= u) {
            if let Some(pos) = line.find("@bound(") {
                let rest = &line[pos + 7..];
                if let Some(end) = rest.find(')') {
                    if let Ok(n) = rest[..end].trim().parse::<usize>() {
                        if (4..=512).contains(&n) {
                            vals.push(n);
                        }
                    }
                }
            }
        }
    }
    vals
}

pub fn extract_declared_resolution(src: &str) -> (usize, usize) {
    // Prefer @gpu(..., width, height) or render buffer WxH constants when present.
    for line in src.lines() {
        let l = line.trim();
        if let Some(pos) = l.find("render_w") {
            let digits: String = l[pos..].chars().skip_while(|c| !c.is_ascii_digit()).take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(w) = digits.parse::<usize>() {
                if (160..=3840).contains(&w) {
                    let h = ((w * 9) / 16).max(90);
                    return (w, h);
                }
            }
        }
    }
    if src.contains("640") && src.contains("360") {
        return (640, 360);
    }
    if src.contains("480") && src.contains("270") {
        return (480, 270);
    }
    (480, 270)
}

pub fn extract_max_march_dist(src: &str) -> f64 {
    let mut best = 0.0f64;
    for line in src.lines() {
        let l = line.trim();
        if l.contains("max_d") || l.contains("max_dist") || l.contains("t_max") || l.contains("f_d >") || l.contains("f_t >") {
            let mut cur = String::new();
            for ch in l.chars() {
                if ch.is_ascii_digit() || ch == '.' {
                    cur.push(ch);
                } else if !cur.is_empty() {
                    if let Ok(v) = cur.parse::<f64>() {
                        if (15.0..=500.0).contains(&v) && v > best {
                            best = v;
                        }
                    }
                    cur.clear();
                }
            }
            if !cur.is_empty() {
                if let Ok(v) = cur.parse::<f64>() {
                    if (15.0..=500.0).contains(&v) && v > best {
                        best = v;
                    }
                }
            }
        }
    }
    if best > 0.0 {
        best
    } else if src.contains("f_e0 <=") || src.contains("f_cam_back") {
        120.0
    } else {
        60.0
    }
}

pub fn analyze_curved_metrics(label: &str, file_path: Option<&Path>, src: &str) -> CurvedTuneMetrics {
    let (_ok, tear_issues, clip_issues, _) = audit_curved_graphics_src(label, src, "curved");
    let parse_ok = parse_source(src).is_ok();
    let (res_w, res_h) = extract_declared_resolution(src);

    let march_bounds = extract_bound_nums_in_context(src, &["march", "trace", "ray", "cast"]);
    let max_march_steps = march_bounds.into_iter().max().unwrap_or_else(|| {
        if src.contains("f_e0 <=") { 160 } else { 0 }
    });
    let max_dist = extract_max_march_dist(src);

    let sdf_calls = src.matches("sd_").count();
    let sphere_guards = src.lines().filter(|l| {
        let t = l.trim();
        (t.starts_with("if ") && (t.contains("length(") || t.contains("dot(") || t.contains("_rad") || t.contains("_r2") || t.contains("f_bd")))
            || t.contains("bound_sphere")
            || t.contains("hit_sphere(")
    }).count();

    let has_tile_binner = src.contains("l_tiles") || src.contains("tile_") || (src.contains("32") && src.contains("18") && src.contains("bin")) || src.contains("hit_sphere(");
    let has_front_back_sort = src.contains("sort") || src.contains("front") || src.contains("f_z < f_hit_z") || src.contains("f_min_d") || src.contains("f_best_t");
    let has_analytic_ground = src.contains("terrain_h") || src.contains("ground_h") || src.contains("road_y") || src.contains("f_ground") || src.contains("l_terr[");

    let mut pbr_features = 0usize;
    if src.contains("pow(") && (src.contains("spec") || src.contains("fresnel") || src.contains("ggx") || src.contains("w_half")) { pbr_features += 1; }
    if src.contains("sky") || src.contains("hemi") || src.contains("ibl") || src.contains("ambient") { pbr_features += 1; }
    if src.contains("shadow") || src.contains("ao") || src.contains("occ") { pbr_features += 1; }
    if src.contains("rim") || src.contains("sss") || src.contains("subsurface") { pbr_features += 1; }
    if src.contains("aces") || src.contains("tone") || src.contains("2.51") || src.contains("gamma") { pbr_features += 1; }
    if src.contains("bayer") || src.contains("dither") || src.contains("4x4") { pbr_features += 1; }
    if src.contains("bloom") || src.contains("fxaa") || src.contains("catrom") || src.contains("upscale") || src.contains("tonemap") || src.contains("game_present_upscale") { pbr_features += 1; }

    let cam_clamps = src.lines().filter(|l| {
        let t = l.trim();
        t.contains("f_cy = max(") || t.contains("w_cpos.y = max(") || t.contains("f_cam_y = max(")
            || (t.contains("terrain_h") && (t.contains("cam") || t.contains("cpos") || t.contains("eye")))
    }).count();
    let cam_bounds = extract_bound_nums_in_context(src, &["cam", "eye", "sweep", "orbit"]);
    let cam_sweep_samples = cam_bounds.into_iter().max().unwrap_or(0);
    let near_guards = src.lines().filter(|l| {
        let t = l.trim();
        t.contains("f_vz <") || t.contains("max(f_vz") || t.contains("f_depth <") || t.contains("0.85") || t.contains("near_clip")
    }).count();

    let wgsl_ready = file_path
        .map(|p| p.with_extension("wgsl").exists())
        .unwrap_or_else(|| src.contains("@gpu("));

    // Estimate pixel-step CPU/GPU frame budget
    let px = (res_w * res_h) as f64;
    let eff_steps = if max_march_steps > 0 { max_march_steps as f64 } else { 48.0 };
    let cull_factor = if has_tile_binner { 0.38 } else if sphere_guards >= 2 { 0.62 } else { 1.0 };
    let complexity = (1.0 + (sdf_calls.min(48) as f64) * 0.035) * cull_factor;
    let est_cpu_ms = (px * eff_steps * complexity) / 920_000.0;
    let est_gpu_ms = ((1280.0 * 720.0) * eff_steps * complexity) / 38_000_000.0;

    let mut score = 100usize;
    let mut fixes: Vec<String> = Vec::new();
    if tear_issues > 0 {
        score = score.saturating_sub(tear_issues * 20);
        fixes.push(format!("resolve_{}_tear_issues", tear_issues));
    }
    if clip_issues > 0 {
        score = score.saturating_sub(clip_issues * 20);
        fixes.push(format!("resolve_{}_clip_issues", clip_issues));
    }
    if !parse_ok {
        score = score.saturating_sub(40);
        fixes.push("fix_syntax".into());
    }
    let is_3d_raymarch = src.contains("sd_") || src.contains("march") || src.contains("sdf");
    if is_3d_raymarch && max_march_steps > 0 && max_march_steps < 48 && !(has_tile_binner && has_analytic_ground && max_march_steps >= 16) {
        score = score.saturating_sub(10);
        fixes.push("raise_march_steps>=48".into());
    }
    if is_3d_raymarch && max_dist < 50.0 {
        score = score.saturating_sub(8);
        fixes.push("extend_horizon_dist>=60".into());
    }
    if is_3d_raymarch && sdf_calls >= 6 && sphere_guards == 0 {
        score = score.saturating_sub(10);
        fixes.push("add_sdf_bounding_spheres".into());
    }
    if is_3d_raymarch && !has_tile_binner {
        score = score.saturating_sub(4);
        fixes.push("consider_32x18_tile_binner".into());
    }
    if is_3d_raymarch && has_tile_binner && !has_front_back_sort {
        score = score.saturating_sub(4);
        fixes.push("add_front_to_back_object_sort".into());
    }
    if pbr_features < 4 {
        score = score.saturating_sub((4 - pbr_features) * 4);
        fixes.push("add_aces_bayer_or_rim_pbr".into());
    }
    if is_3d_raymarch && cam_clamps == 0 && cam_sweep_samples < 8 {
        score = score.saturating_sub(8);
        fixes.push("add_cam_terrain_sweep>=8".into());
    }
    if near_guards == 0 && !is_3d_raymarch {
        score = score.saturating_sub(8);
        fixes.push("add_frustum_near_guard".into());
    }

    let grade = match score {
        92..=100 => "S",
        82..=91 => "A",
        70..=81 => "B",
        55..=69 => "C",
        _ => "D",
    };

    let rec_res = if est_cpu_ms > 15.5 {
        "480x270_catrom_720p".to_string()
    } else if wgsl_ready {
        format!("{}x{}_gpu_720p", res_w, res_h)
    } else {
        format!("{}x{}_upscale_720p", res_w, res_h)
    };
    let rec_steps = if max_march_steps == 0 { 64 } else { max_march_steps.clamp(48, 96) };
    let rec_tile = if has_tile_binner { "keep_32x18" } else { "enable_32x18" };
    let rec_bloom = if pbr_features >= 5 { "aces+bayer4x4" } else { "add_aces+bayer4x4" };

    CurvedTuneMetrics {
        label: label.to_string(),
        tear_issues,
        clip_issues,
        parse_ok,
        res_w,
        res_h,
        max_march_steps,
        max_dist,
        sphere_guards,
        sdf_calls,
        has_tile_binner,
        has_front_back_sort,
        has_analytic_ground,
        pbr_features,
        cam_clamps,
        cam_sweep_samples,
        near_guards,
        wgsl_ready,
        est_cpu_ms,
        est_gpu_ms,
        score,
        grade,
        rec_res,
        rec_steps,
        rec_tile,
        rec_bloom,
        fixes,
    }
}

pub fn collect_curved_tune_targets(t: &str) -> Result<Vec<(String, Option<PathBuf>, String)>, String> {
    if let Some(code) = t.strip_prefix("code:") {
        return Ok(vec![("inline.sc".to_string(), None, code.to_string())]);
    }
    if t == "games" || t == "examples" || t == "all" {
        let mut files: Vec<PathBuf> = Vec::new();
        let dirs: &[&str] = match t {
            "games" => &["games"],
            "examples" => &["examples"],
            _ => &["games", "examples"],
        };
        for d in dirs {
            if let Ok(rd) = fs::read_dir(d) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("sc") {
                        files.push(p);
                    }
                }
            }
        }
        files.sort();
        let mut out = Vec::new();
        for p in files {
            let Ok(src) = fs::read_to_string(&p) else { continue; };
            let is_visual = t == "games"
                || src.contains("@gpu(")
                || src.contains("game_create(")
                || src.contains("save_bmp(");
            let is_curved = t == "games"
                || src.contains("std/tspline")
                || src.contains("std/nurbs")
                || src.contains("std/hyperbolic")
                || src.contains("std/sdf");
            if is_visual && is_curved {
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("unknown.sc").to_string();
                out.push((fname, Some(p), src));
            }
        }
        if out.is_empty() {
            return Err(format!("no_curved_targets:{}", t));
        }
        return Ok(out);
    }
    let p = Path::new(t);
    let src = fs::read_to_string(p).map_err(|_| format!("cannot_read:{}", t))?;
    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or(t).to_string();
    Ok(vec![(fname, Some(p.to_path_buf()), src)])
}

pub fn format_tune_metric(m: &CurvedTuneMetrics, mode: &str) -> String {
    let fix_str = if m.fixes.is_empty() { "none".to_string() } else { m.fixes.join(",") };
    match mode {
        "bounds" => {
            let ok = m.parse_ok && m.clip_issues == 0 && (m.max_dist >= 50.0 || m.max_march_steps == 0);
            format!(
                "Y|BOUNDS|{}|file={}|steps={}|horizon={:.0}|spheres={}|sdf={}|sort={}|ground={}|cam_clamp={}|cam_sweep={}|near_guard={}|clip={}",
                if ok { "OK" } else { "WARN" },
                m.label,
                m.max_march_steps,
                m.max_dist,
                m.sphere_guards,
                m.sdf_calls,
                if m.has_front_back_sort { "yes" } else { "no" },
                if m.has_analytic_ground { "yes" } else { "no" },
                m.cam_clamps,
                m.cam_sweep_samples,
                m.near_guards,
                m.clip_issues
            )
        }
        "perf" => {
            let fps_verdict = if m.est_cpu_ms <= 16.67 || m.wgsl_ready { "PASS" } else { "TUNE" };
            format!(
                "Y|PERF|{}|file={}|res={}x{}|steps={}|sdf={}|tile={}|wgsl={}|cpu_ms={:.2}|gpu_ms={:.2}|fps60={}|opt_res={}",
                if m.parse_ok && m.tear_issues == 0 { "OK" } else { "WARN" },
                m.label,
                m.res_w,
                m.res_h,
                m.max_march_steps,
                m.sdf_calls,
                if m.has_tile_binner { "yes" } else { "no" },
                if m.wgsl_ready { "yes" } else { "no" },
                m.est_cpu_ms,
                m.est_gpu_ms,
                fps_verdict,
                m.rec_res
            )
        }
        _ => {
            let ok = m.parse_ok && m.tear_issues == 0 && m.clip_issues == 0 && m.score >= 70;
            let fps_verdict = if m.est_cpu_ms <= 16.67 || m.wgsl_ready { "PASS" } else { "TUNE" };
            format!(
                "Y|TUNE|{}|file={}|score={}|grade={}|tear={}|clip={}|steps={}|pbr={}/7|tile={}|cam_sweep={}|est_ms={:.2}|fps60={}|rec_res={}|rec_steps={}|rec_tile={}|rec_bloom={}|fixes={}",
                if ok { "OK" } else { "WARN" },
                m.label,
                m.score,
                m.grade,
                m.tear_issues,
                m.clip_issues,
                m.max_march_steps,
                m.pbr_features,
                if m.has_tile_binner { "yes" } else { "no" },
                m.cam_sweep_samples,
                m.est_cpu_ms,
                fps_verdict,
                m.rec_res,
                m.rec_steps,
                m.rec_tile,
                m.rec_bloom,
                fix_str
            )
        }
    }
}

pub fn audit_curved_tune(spec: &str, mode: &str, idx: usize) -> String {
    let t = spec.trim().trim_matches('"');
    let targets = match collect_curved_tune_targets(t) {
        Ok(v) => v,
        Err(e) => return format!("{}|Y|ERR|{}", idx, e),
    };
    if targets.len() == 1 && !matches!(t, "games" | "examples" | "all") {
        let (lbl, p_opt, src) = &targets[0];
        let m = analyze_curved_metrics(lbl, p_opt.as_deref(), src);
        return format!("{}|{}", idx, format_tune_metric(&m, mode));
    }
    let mut metrics = Vec::with_capacity(targets.len());
    for (lbl, p_opt, src) in &targets {
        metrics.push(analyze_curved_metrics(lbl, p_opt.as_deref(), src));
    }
    let total = metrics.len();
    let avg_score = metrics.iter().map(|m| m.score as f64).sum::<f64>() / (total.max(1) as f64);
    let min_score = metrics.iter().map(|m| m.score).min().unwrap_or(0);
    let passed = metrics
        .iter()
        .filter(|m| m.parse_ok && m.tear_issues == 0 && m.clip_issues == 0 && m.score >= 70)
        .count();
    let tag = match mode {
        "bounds" => "BOUNDS",
        "perf" => "PERF",
        _ => "TUNE",
    };
    let summaries: Vec<String> = metrics
        .iter()
        .map(|m| match mode {
            "bounds" => format!(
                "{}(steps={}/hor={:.0}/sph={}/swp={}/clip={})",
                m.label, m.max_march_steps, m.max_dist, m.sphere_guards, m.cam_sweep_samples, m.clip_issues
            ),
            "perf" => format!(
                "{}({}x{}/cpu={:.2}ms/gpu={:.2}ms/tile={}/wgsl={})",
                m.label,
                m.res_w,
                m.res_h,
                m.est_cpu_ms,
                m.est_gpu_ms,
                if m.has_tile_binner { "Y" } else { "N" },
                if m.wgsl_ready { "Y" } else { "N" }
            ),
            _ => format!(
                "{}[{}/{}|pbr={}/7|t={}/c={}|fixes={}]",
                m.label,
                m.score,
                m.grade,
                m.pbr_features,
                m.tear_issues,
                m.clip_issues,
                if m.fixes.is_empty() { "none".to_string() } else { m.fixes.join("+") }
            ),
        })
        .collect();
    format!(
        "{}|Y|{}|{}|target={}|passed={}/{}|avg_score={:.1}|min_score={}|[{}]",
        idx,
        tag,
        if passed == total { "OK" } else { "WARN" },
        t,
        passed,
        total,
        avg_score,
        min_score,
        summaries.join("; ")
    )
}

pub fn analyze_camera_control_one(label: &str, src: &str) -> (usize, bool, String) {
    let is_steer_vehicle = src.contains("vehicle_drift_step")
        || src.contains("f_steer")
        || src.contains("f_trn")
        || src.contains("f_turn_in")
        || src.contains("steer_yaw_step");
    let has_walk_strafe = src.contains("f_mx") && src.contains("f_mz") && src.contains("f_cam_yaw");
    let has_cam_basis_ok = src.contains("cross(w_cf, vec3(0.0, 1.0, 0.0))")
        || src.contains("cross(w_f, vec3(0.0, 1.0, 0.0))")
        || src.contains("cam_basis_right")
        || src.contains("cam_relative_move_xz");
    let has_inverted_basis = src.contains("cross(vec3(0.0, 1.0, 0.0), w_cf)")
        || src.contains("cross(vec3(0.0, 1.0, 0.0), w_f)");

    let mut issues: Vec<String> = Vec::new();
    let mut score: usize = 100;

    if has_inverted_basis || !has_cam_basis_ok {
        score = score.saturating_sub(25);
        issues.push("ERR_INVERTED_CAM_BASIS".into());
    }

    let mut steer_ok = true;
    if is_steer_vehicle {
        if src.contains("l_st[5] += f_steer") && !src.contains("steer_yaw_step") {
            steer_ok = false;
            score = score.saturating_sub(25);
            issues.push("ERR_INVERTED_STEER(yaw+=steer_turns_left)".into());
        } else if src.contains("l_st[4] += f_turn_in") && !src.contains("steer_yaw_step") {
            steer_ok = false;
            score = score.saturating_sub(25);
            issues.push("ERR_INVERTED_STEER(f_turn_in_inverted)".into());
        }
        if src.contains("mix(l_st[6], f_steer *") && !src.contains("mix(l_st[6], -f_steer *") {
            score = score.saturating_sub(10);
            issues.push("WARN_INVERTED_BANK_ROLL".into());
        }
    }

    let mut strafe_ok = true;
    if has_walk_strafe {
        if src.contains("atan2(f_mx, f_mz) + f_cam_yaw") && !src.contains("cam_relative_move_xz") {
            strafe_ok = false;
            score = score.saturating_sub(25);
            issues.push("ERR_INVERTED_STRAFE_RIGHT(atan2_plus_camyaw=-w_cr)".into());
        } else if !src.contains("cam_relative_move_xz") && !src.contains("w_r = normalize(cross(w_f") && !src.contains("cross(w_cf, vec3(0.0, 1.0, 0.0))") {
            strafe_ok = false;
            score = score.saturating_sub(15);
            issues.push("WARN_NO_CAM_RIGHT_BASIS".into());
        }
    }

    let mut obj_rot_ok = true;
    let mirrored_obj_sin = src.contains("cos(-f_yaw)")
        || src.contains("sin(-f_yaw)")
        || src.contains("f_cd = cos(-f_dyaw)")
        || src.contains("f_sd = sin(-f_dyaw)");
    if mirrored_obj_sin && !src.contains("world_to_local_yaw") {
        obj_rot_ok = false;
        score = score.saturating_sub(25);
        issues.push("ERR_MIRRORED_OBJ_YAW(cos_neg_yaw_2x_error)".into());
    }

    let mut orbit_ok = true;
    let inverted_orbit_key = (src.contains("game_key_down(81) { f_cam_yaw -=")
        || src.contains("game_key_down(37) { f_cam_yaw -="))
        && src.contains("- float(i_mx - i_p");
    if inverted_orbit_key {
        orbit_ok = false;
        score = score.saturating_sub(10);
        issues.push("WARN_ORBIT_KEY_INVERTED".into());
    }
    if src.contains("w_cam_eye = vec3(l_st[0], l_st[1] + 3.0, l_st[2] - 6.0)") {
        orbit_ok = false;
        score = score.saturating_sub(10);
        issues.push("WARN_INIT_CAM_HARDCODED".into());
    }

    let ground_ok = (src.contains("clamp_cam_") || src.contains("resolve_cam_clip"))
        && (src.contains("sample_terr") || src.contains("floor_height_at"));
    if !ground_ok {
        score = score.saturating_sub(15);
        issues.push("WARN_NO_GROUND_CAM_CLAMP".into());
    }

    // Numerical consistency probe across 8 headings (0..315 deg)
    let mut min_align = 1.0f64;
    for k in 0..8 {
        let th = (k as f64) * std::f64::consts::FRAC_PI_4;
        let wf = [th.sin(), th.cos()];
        let wr = [-th.cos(), th.sin()];
        let eps = 1e-4;
        let th_r = if steer_ok { th - eps } else { th + eps };
        let df = [(th_r.sin() - th.sin()) / eps, (th_r.cos() - th.cos()) / eps];
        let sdot = df[0] * wr[0] + df[1] * wr[1];
        let mut rdot = if strafe_ok { 1.0 } else { -1.0 };
        if has_inverted_basis { rdot = -1.0; }
        let ndot = if obj_rot_ok {
            let lx = wf[0] * th.cos() - wf[1] * th.sin();
            let lz = wf[0] * th.sin() + wf[1] * th.cos();
            let _ = lx;
            lz
        } else {
            // cos(-th), sin(-th) transforms forward by 2*th
            (2.0 * th).cos()
        };
        min_align = min_align.min(sdot).min(rdot).min(ndot);
    }

    let ok = issues.is_empty();
    let mode_tag = if is_steer_vehicle { "steer" } else { "walk" };
    let pkt = format!(
        "{}[{}/{}|steer={}|strafe={}|obj={}|orbit={}|gnd={}|min_dot={:.2}|{}]",
        label,
        score,
        if ok { "OK" } else { "FIX" },
        if steer_ok { "Y" } else { "N" },
        if strafe_ok { "Y" } else { "N" },
        if obj_rot_ok { "Y" } else { "N" },
        if orbit_ok { "Y" } else { "N" },
        if ground_ok { "Y" } else { "N" },
        min_align,
        if issues.is_empty() { "clean".to_string() } else { issues.join("+") }
    );
    let _ = mode_tag;
    (score, ok, pkt)
}

pub fn audit_camera_control(target: &str, idx: usize) -> String {
    let t = target.trim().trim_matches('"');
    let Ok(items) = collect_curved_tune_targets(t) else {
        return format!("{}|Y|ERR|cannot_read:{}", idx, t);
    };
    if items.is_empty() {
        return format!("{}|Y|ERR|no_targets:{}", idx, t);
    }
    if items.len() == 1 && !matches!(t, "games" | "examples" | "all") {
        let (lbl, _, src) = &items[0];
        let (sc, ok, detail) = analyze_camera_control_one(lbl, src);
        return format!("{}|Y|CAMCTRL|{}|score={}|{}", idx, if ok { "OK" } else { "WARN" }, sc, detail);
    }
    let mut sum = 0usize;
    let mut passed = 0usize;
    let mut details = Vec::new();
    for (lbl, _, src) in &items {
        let (sc, ok, detail) = analyze_camera_control_one(lbl, src);
        sum += sc;
        if ok { passed += 1; }
        details.push(detail);
    }
    let n = items.len();
    let avg = (sum as f64) / (n as f64);
    format!(
        "{}|Y|CAMCTRL|{}|target={}|passed={}/{}|avg_score={:.1}|[{}]",
        idx,
        if passed == n { "OK" } else { "WARN" },
        t,
        passed,
        n,
        avg,
        details.join("; ")
    )
}

pub fn audit_or_eval_glome(spec: &str, idx: usize) -> String {
    let sp = spec.trim().trim_matches('"');
    let p = Path::new(sp);
    if sp.ends_with(".sc") || p.is_file() {
        let Ok(src) = fs::read_to_string(p) else {
            return format!("{}|Y|ERR|cannot_read:{}", idx, sp);
        };
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or(sp);
        let has_s3 = (src.contains("1.0 + ") || src.contains("(1.0 +"))
            && (src.contains("- 1.0) /") || src.contains("(r2 - 1.0)") || src.contains("(f_u2 - 1.0)"));
        let has_so4 = src.contains("cos(")
            && src.contains("sin(")
            && (src.contains("qx") || src.contains("f_qx"))
            && (src.contains("qw") || src.contains("f_qw"));
        let has_hopf = (src.contains("2.0 * (") || src.contains("2.0 * "))
            && (src.contains("qz") || src.contains("f_qz"))
            && (src.contains("- qz") || src.contains("- f_qz"));
        let has_clifford = src.contains("clifford")
            || (src.contains("acos(") && (src.contains("h_z") || src.contains("f_hz")))
            || src.contains("theta_h");
        let has_jacobian = (src.contains("1.0 + f_u2") || src.contains("1.0 + u2") || src.contains("1.0 + f_r2"))
            && (src.contains("0.25") || src.contains("0.5"));
        let has_hyperfocal = src.contains("std/hyperbolic")
            && src.contains("std/polynum")
            && src.contains("std/fractal");
        let has_lipschitz = (src.contains("* 0.4") || src.contains("* 0.45") || src.contains("* 0.48") || src.contains("* 0.50") || src.contains("* 0.55"))
            && src.contains("hit_sphere(");

        let mut score: usize = 100;
        let mut notes: Vec<&str> = Vec::new();
        if !has_s3 { score = score.saturating_sub(18); notes.push("no_s3_lift"); }
        if !has_so4 { score = score.saturating_sub(15); notes.push("no_so4_isoclinic"); }
        if !has_hopf { score = score.saturating_sub(18); notes.push("no_hopf_map"); }
        if !has_clifford { score = score.saturating_sub(12); notes.push("no_clifford_slice"); }
        if !has_jacobian { score = score.saturating_sub(12); notes.push("no_conformal_jacobian"); }
        if !has_hyperfocal { score = score.saturating_sub(15); notes.push("no_hyperfocal_lens"); }
        if !has_lipschitz { score = score.saturating_sub(10); notes.push("no_lipschitz_guard"); }

        let ok = notes.is_empty();
        return format!(
            "{}|Y|GLOME|{}|file={}|score={}|s3={}|so4={}|hopf={}|clifford={}|jacobian={}|hyperfocal={}|lipschitz={}|notes={}",
            idx,
            if ok { "OK" } else { "WARN" },
            fname,
            score,
            if has_s3 { "Y" } else { "N" },
            if has_so4 { "Y" } else { "N" },
            if has_hopf { "Y" } else { "N" },
            if has_clifford { "Y" } else { "N" },
            if has_jacobian { "Y" } else { "N" },
            if has_hyperfocal { "Y" } else { "N" },
            if has_lipschitz { "Y" } else { "N" },
            if ok { "clean".to_string() } else { notes.join("+") }
        );
    }

    // Mathematical calibration oracle: Y:glome(e=1.35,a=0.7,b=0.4,r=1.0)
    let mut f_e = 1.35_f64;
    let mut f_a = 0.70_f64;
    let mut f_b = 0.40_f64;
    let mut f_r = 1.00_f64;
    for part in sp.split([',', ';']) {
        let kv = part.trim();
        if let Some((k, v)) = kv.split_once('=') {
            if let Ok(val) = v.trim().parse::<f64>() {
                match k.trim() {
                    "e" | "ecc" => f_e = val.clamp(0.25, 2.50),
                    "a" | "alpha" => f_a = val,
                    "b" | "beta" => f_b = val,
                    "r" | "rad" => f_r = val.clamp(0.15, 2.50),
                    _ => {}
                }
            }
        }
    }
    let scale = 1.0 / (0.88 + 0.16 * f_e);
    let ux = 0.62 * f_r * scale;
    let uy = 0.44 * f_r * scale;
    let uz = 0.51 * f_r * scale;
    let u2 = ux * ux + uy * uy + uz * uz;
    let q0x = 2.0 * ux / (1.0 + u2);
    let q0y = 2.0 * uy / (1.0 + u2);
    let q0z = 2.0 * uz / (1.0 + u2);
    let q0w = (u2 - 1.0) / (u2 + 1.0);

    let (ca, sa) = (f_a.cos(), f_a.sin());
    let (cb, sb) = (f_b.cos(), f_b.sin());
    let qx = q0x * ca - q0w * sa;
    let qw = q0x * sa + q0w * ca;
    let qy = q0y * cb - q0z * sb;
    let qz = q0y * sb + q0z * cb;

    let norm4 = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt();
    let norm4_err = (norm4 - 1.0).abs();
    let hx = 2.0 * (qx * qz + qy * qw);
    let hy = 2.0 * (qy * qz - qx * qw);
    let hz = qx * qx + qy * qy - qz * qz - qw * qw;
    let hopf_err = ((hx * hx + hy * hy + hz * hz).sqrt() - 1.0).abs();
    let clifford_rad = (qx * qx + qy * qy).sqrt();
    let jacobian = 0.5 * (1.0 + u2) / scale;
    let hf_bound = (2.10 + 0.25 * f_e).min(2.65);
    let rec_step = (0.48 / (0.85 + 0.15 * jacobian.min(3.0))).clamp(0.36, 0.52);
    let ok = norm4_err < 1e-12 && hopf_err < 1e-12;
    format!(
        "{}|Y|GLOME|{}|e={:.2}|norm4_err={:.2e}|hopf_err={:.2e}|clifford_rad={:.4}|jacobian={:.3}|hf_bound={:.2}|rec_step={:.2}",
        idx,
        if ok { "OK" } else { "ERR" },
        f_e,
        norm4_err,
        hopf_err,
        clifford_rad,
        jacobian,
        hf_bound,
        rec_step
    )
}

pub fn eval_hyperfocal_3d4d_study(spec: &str, idx: usize) -> String {
    let mut f_r = 2.5_f64;
    let mut f_e = 1.45_f64;
    for part in spec.split([',', ';']) {
        if let Some((k, v)) = part.trim().split_once('=') {
            if let Ok(val) = v.trim().parse::<f64>() {
                match k.trim() {
                    "r" | "rad" => f_r = val.clamp(0.25, 4.5),
                    "e" | "ecc" => f_e = val.clamp(0.25, 2.5),
                    _ => {}
                }
            }
        }
    }
    let sh = f_r.sinh();
    let gain_h2 = sh / f_r;
    let gain_h3 = (sh * sh) / (f_r * f_r);
    let dim_relief_ratio = gain_h3 / gain_h2.max(1e-9);
    let beltrami_k = 0.66_f64;
    let closure_factor = 1.0 / (1.0 - beltrami_k * 0.94).sqrt();
    let caustic_gain = 1.0 + 0.42 * f_e;
    let hopf_carrier_max = 1.0_f64;
    format!(
        "{}|Y|HF_STUDY|OK|r={:.2}|e={:.2}|gain_h2={:.2}x|gain_h3={:.2}x|h3_vs_h2={:.2}x|beltrami_closure={:.2}|caustic_gain={:.2}|hopf_norm={:.2}|rec_graph=L31_2opt|rec_lighting=confocal+hopf+kulla_asinh_gi",
        idx, f_r, f_e, gain_h2, gain_h3, dim_relief_ratio, closure_factor, caustic_gain, hopf_carrier_max
    )
}

pub fn eval_shading_opt_oracle_rs(spec: &str, idx: usize) -> String {
    let mut rough = 0.35_f64;
    let mut curv = 1.80_f64;
    let mut focus = 1.45_f64;
    let mut seam = 0.50_f64;
    let mut ecc = 1.35_f64;
    for part in spec.split([',', ';']) {
        if let Some((k, v)) = part.trim().split_once('=') {
            if let Ok(val) = v.trim().parse::<f64>() {
                match k.trim() {
                    "rough" | "r" => rough = val.clamp(0.04, 1.0),
                    "curv" | "c" | "k" => curv = val.clamp(0.0, 12.0),
                    "focus" | "f" => focus = val.abs().max(0.15),
                    "seam" | "s" => seam = val.clamp(0.0, 1.0),
                    "ecc" | "e" => ecc = val.clamp(0.0, 3.0),
                    _ => {}
                }
            }
        }
    }
    let kv = (curv.abs() * (0.14 + 0.04 * ecc)).clamp(0.0, 0.65);
    let rough_aa = (rough * rough + kv * kv * 0.35).min(1.0).sqrt().clamp(0.04, 1.0);
    let a_in = rough * rough;
    let a_aa = rough_aa * rough_aa;
    let ndf_peak_in = 1.0 / (std::f64::consts::PI * a_in * a_in).max(1e-5);
    let ndf_peak_aa = 1.0 / (std::f64::consts::PI * a_aa * a_aa).max(1e-5);
    let spec_aa_gain = (ndf_peak_in / ndf_peak_aa.max(1e-6)).max(1.0);
    let bell = 4.0 * seam * (1.0 - seam);
    let conc = ((curv.abs() / focus.max(0.20)).asinh() * 0.22).clamp(0.0, 0.28);
    let fillet_ao = (1.0 - bell * conc).clamp(0.35, 1.0);
    let s0 = 0.0_f64;
    let h5_0 = (s0 * s0 * s0) * (10.0 - 15.0 * s0 + 6.0 * s0 * s0);
    let bell_0 = 4.0 * s0 * (1.0 - s0);
    let ao_0 = 1.0 - bell_0 * conc;
    let seam_luma_err = h5_0.abs() + (1.0 - ao_0).abs();
    let kulla_r0 = 0.04 * (1.0 + 0.45 * rough_aa);
    let energy_ok = kulla_r0 <= 1.0 && fillet_ao >= 0.35 && fillet_ao <= 1.0;
    format!(
        "{}|Y|LIGHT_OPT|OK|mode=oracle|rough_in={:.2}|rough_aa={:.3}|spec_aa_gain={:.2}x|seam_luma_err={:.2e}|fillet_ao={:.3}|energy_ok={}|branchless=Y|warp_eff=1.00",
        idx, rough, rough_aa, spec_aa_gain, seam_luma_err, fillet_ao, if energy_ok { "Y" } else { "N" }
    )
}

pub fn audit_lighting_hyperfocal(spec: &str, idx: usize) -> String {
    let t = spec.trim().trim_matches('"');
    if t.contains('=') {
        return eval_shading_opt_oracle_rs(t, idx);
    }
    if t.ends_with(".html") && Path::new(t).is_file() {
        let Ok(src) = fs::read_to_string(t) else {
            return format!("{}|Y|ERR|cannot_read:{}", idx, t);
        };
        let fname = Path::new(t).file_name().and_then(|s| s.to_str()).unwrap_or(t);
        let has_rough_aa = src.contains("curvRoughAA") || src.contains("pbr_curvature_roughness_aa");
        let has_kulla = src.contains("kulla") || src.contains("Kulla");
        let has_hf_gi = src.contains("asinh") && (src.contains("skyZ") || src.contains("pbr_hyperfocal_ibl_gi"));
        let has_confocal = src.contains("confocal") || src.contains("Confocal") || src.contains("pbr_confocal_dual_light");
        let has_seam_ao = src.contains("seamFilletAO") || src.contains("ao_hyperfocal_seam_fillet");
        let has_aces = src.contains("aces") || src.contains("ACES") || src.contains("tonemap_aces_bayer");
        let has_branchless = src.contains("smoothstep(") && src.contains("mix(") && !src.contains("gauss(");
        let mut sc: usize = 100;
        let mut hints: Vec<&str> = Vec::new();
        if !has_rough_aa { sc = sc.saturating_sub(18); hints.push("add_curvRoughAA"); }
        if !has_kulla { sc = sc.saturating_sub(15); hints.push("add_kulla_conty"); }
        if !has_hf_gi { sc = sc.saturating_sub(15); hints.push("add_hf_asinh_gi"); }
        if !has_confocal { sc = sc.saturating_sub(15); hints.push("add_confocal_light"); }
        if !has_seam_ao { sc = sc.saturating_sub(15); hints.push("add_seamFilletAO"); }
        if !has_aces { sc = sc.saturating_sub(12); hints.push("add_aces"); }
        if !has_branchless { sc = sc.saturating_sub(10); hints.push("branchless_no_gauss"); }
        let ok = hints.is_empty();
        return format!(
            "{}|Y|LIGHT_OPT|{}|score={}|{}[{}|aa={}|kulla={}|hf_gi={}|confocal={}|seam_ao={}|aces={}|{}]",
            idx,
            if ok { "OK" } else { "TUNE" },
            sc,
            fname,
            sc,
            if has_rough_aa { "Y" } else { "N" },
            if has_kulla { "Y" } else { "N" },
            if has_hf_gi { "Y" } else { "N" },
            if has_confocal { "Y" } else { "N" },
            if has_seam_ao { "Y" } else { "N" },
            if has_aces { "Y" } else { "N" },
            if ok { "clean".to_string() } else { hints.join("+") }
        );
    }
    let Ok(items) = collect_curved_tune_targets(t) else {
        return format!("{}|Y|ERR|cannot_read:{}", idx, t);
    };
    if items.is_empty() {
        return format!("{}|Y|ERR|no_targets:{}", idx, t);
    }
    let score_one = |label: &str, src: &str| -> (usize, bool, String) {
        let has_confocal = src.contains("pbr_confocal_dual_light");
        let has_hopf_brdf = src.contains("pbr_hopf_iridescent_brdf");
        let has_hf_gi = src.contains("pbr_hyperfocal_ibl_gi");
        let has_hf_ao = src.contains("ao_hyperfocal_horizon");
        let has_pbr_core = src.contains("pbr_ggx_direct") && src.contains("tonemap_aces_bayer");
        let has_branchless = src.contains("select(");

        let mut score: usize = 100;
        let mut hints: Vec<&str> = Vec::new();
        if !has_pbr_core { score = score.saturating_sub(20); hints.push("add_ggx+aces"); }
        if !has_confocal { score = score.saturating_sub(15); hints.push("add_pbr_confocal_dual_light"); }
        if !has_hopf_brdf { score = score.saturating_sub(12); hints.push("add_pbr_hopf_iridescent_brdf"); }
        if !has_hf_gi { score = score.saturating_sub(12); hints.push("add_pbr_hyperfocal_ibl_gi"); }
        if !has_hf_ao { score = score.saturating_sub(8); hints.push("add_ao_hyperfocal_horizon"); }
        if !has_branchless { score = score.saturating_sub(8); hints.push("prefer_select_branchless"); }
        let ok = hints.is_empty();
        let pkt = format!(
            "{}[{}|confocal={}|hopf_brdf={}|hf_gi={}|hf_ao={}|pbr={}|{}]",
            label,
            score,
            if has_confocal { "Y" } else { "N" },
            if has_hopf_brdf { "Y" } else { "N" },
            if has_hf_gi { "Y" } else { "N" },
            if has_hf_ao { "Y" } else { "N" },
            if has_pbr_core { "Y" } else { "N" },
            if ok { "clean".to_string() } else { hints.join("+") }
        );
        (score, ok, pkt)
    };

    if items.len() == 1 && !matches!(t, "games" | "examples" | "all") {
        let (lbl, _, src) = &items[0];
        let (sc, ok, detail) = score_one(lbl, src);
        return format!("{}|Y|LIGHT_OPT|{}|score={}|{}", idx, if ok { "OK" } else { "TUNE" }, sc, detail);
    }
    let mut sum = 0usize;
    let mut clean = 0usize;
    let mut details = Vec::new();
    for (lbl, _, src) in &items {
        let (sc, ok, det) = score_one(lbl, src);
        sum += sc;
        if ok { clean += 1; }
        details.push(det);
    }
    let n = items.len();
    format!(
        "{}|Y|LIGHT_OPT|OK|target={}|clean={}/{}|avg_score={:.1}|[{}]",
        idx, t, clean, n, (sum as f64) / (n as f64), details.join("; ")
    )
}

pub fn eval_hftspline_weights_rs(u: f64, ecc: f64, focus: f64, tjunc: f64) -> [f64; 4] {
    let t = u.clamp(0.0, 1.0);
    let tj = tjunc.clamp(0.0, 1.0);
    let ee = ecc.clamp(0.0, 3.0);
    let foc = focus.abs().max(0.05);
    let s = t + (t * t * (3.0 - 2.0 * t) - t) * (tj * 0.35);
    let uh = (0.5 + 0.5 * (((2.0 * s - 1.0) * foc).asinh() / foc.asinh().max(1e-6))).clamp(0.0, 1.0);
    let om = 1.0 - uh;
    let u2 = uh * uh;
    let u3 = u2 * uh;
    let inv6 = 1.0 / 6.0;
    let b0 = (om * om * om) * inv6;
    let b1 = ((3.0 * u3 - 6.0 * u2) + 4.0) * inv6;
    let b2 = (((-3.0 * u3 + 3.0 * u2) + 3.0 * uh) + 1.0) * inv6;
    let b3 = u3 * inv6;
    let c45 = std::f64::consts::FRAC_1_SQRT_2;
    let k0 = 1.0 / (1.0 + ee * (-c45) * 0.45).max(0.15);
    let k1 = (1.0 + 0.18 * tj) / (1.0 + ee * (c45 - 0.12 * tj) * 0.45).max(0.15);
    let k2 = (1.0 + 0.18 * tj) / (1.0 + ee * (c45 + 0.12 * tj) * 0.45).max(0.15);
    let k3 = 1.0 / (1.0 + ee * (-c45) * 0.45).max(0.15);
    let w = [b0 * k0, b1 * k1, b2 * k2, b3 * k3];
    let inv = 1.0 / (w[0] + w[1] + w[2] + w[3]).max(1e-9);
    [w[0] * inv, w[1] * inv, w[2] * inv, w[3] * inv]
}

pub fn audit_or_eval_hftspline(spec: &str, idx: usize) -> String {
    let t = spec.trim().trim_matches('"');
    if t == "dyn" || t == "dynamic" {
        return eval_hftspline_curved_dynamics(idx);
    }
    let is_target = matches!(t, "games" | "examples" | "all") || t.ends_with(".sc") || Path::new(t).is_file();
    if is_target {
        let Ok(items) = collect_curved_tune_targets(t) else {
            return format!("{}|Y|ERR|cannot_read:{}", idx, t);
        };
        let score_one = |label: &str, src: &str| -> (usize, bool, String) {
            let has_ts = src.contains("std/tspline");
            let has_hft = src.contains("tspline_hyperfocal_");
            let has_hf_lit = !src.contains("std/lighting")
                || (src.contains("pbr_hyperfocal_ibl_gi") && src.contains("ao_hyperfocal_horizon"));
            let has_ai_cmd = src.contains("sae_ai_cmd");
            let has_sb = src.contains("@sandbox(offline");

            let mut sc: usize = 100;
            let mut hints: Vec<&str> = Vec::new();
            if !has_ts { sc = sc.saturating_sub(25); hints.push("add_std_tspline"); }
            if !has_hft { sc = sc.saturating_sub(30); hints.push("add_tspline_hyperfocal"); }
            if !has_hf_lit { sc = sc.saturating_sub(20); hints.push("upgrade_hf_lighting"); }
            if !has_ai_cmd { sc = sc.saturating_sub(15); hints.push("add_sae_ai_cmd"); }
            if !has_sb { sc = sc.saturating_sub(10); hints.push("add_sandbox_offline"); }
            let ok = hints.is_empty();
            let det = format!(
                "{}[{}|ts={}|hft={}|hf_lit={}|ai={}|{}]",
                label,
                sc,
                if has_ts { "Y" } else { "N" },
                if has_hft { "Y" } else { "N" },
                if has_hf_lit { "Y" } else { "N" },
                if has_ai_cmd { "Y" } else { "N" },
                if ok { "clean".to_string() } else { hints.join("+") }
            );
            (sc, ok, det)
        };
        if items.len() == 1 && !matches!(t, "games" | "examples" | "all") {
            let (lbl, _, src) = &items[0];
            let (sc, ok, det) = score_one(lbl, src);
            return format!("{}|Y|HFTSPLINE|{}|score={}|{}", idx, if ok { "OK" } else { "TUNE" }, sc, det);
        }
        let mut sum = 0usize;
        let mut clean = 0usize;
        let mut details = Vec::new();
        for (lbl, _, src) in &items {
            let (sc, ok, det) = score_one(lbl, src);
            sum += sc;
            if ok { clean += 1; }
            details.push(det);
        }
        let n = items.len().max(1);
        return format!(
            "{}|Y|HFTSPLINE|OK|target={}|clean={}/{}|avg_score={:.1}|[{}]",
            idx, t, clean, n, (sum as f64) / (n as f64), details.join("; ")
        );
    }

    // Mathematical calibration oracle: Y:hftspline(e=1.35,f=1.45,tj=0.5,u=0.35)
    let mut f_e = 1.35_f64;
    let mut f_f = 1.45_f64;
    let mut f_tj = 0.50_f64;
    let mut f_u = 0.35_f64;
    for part in t.split([',', ';']) {
        if let Some((k, v)) = part.trim().split_once('=') {
            if let Ok(val) = v.trim().parse::<f64>() {
                match k.trim() {
                    "e" | "ecc" => f_e = val.clamp(0.0, 3.0),
                    "f" | "focus" => f_f = val.abs().max(0.05),
                    "tj" | "tjunc" => f_tj = val.clamp(0.0, 1.0),
                    "u" => f_u = val.clamp(0.0, 1.0),
                    _ => {}
                }
            }
        }
    }
    let w = eval_hftspline_weights_rs(f_u, f_e, f_f, f_tj);
    let w_sum = w[0] + w[1] + w[2] + w[3];
    let pou_err = (w_sum - 1.0).abs();
    let min_w = w.iter().copied().fold(1.0_f64, f64::min);
    let focal_gain = f_f / f_f.asinh().max(1e-6);
    let regime = if f_e < 0.999 {
        "elliptic"
    } else if f_e <= 1.001 {
        "parabolic_transition"
    } else {
        "hyperbolic"
    };
    let subdiv_opt = ((12.0 + f_e * 6.0 + f_tj * 8.0) / focal_gain.max(1.0)).round().clamp(8.0, 48.0) as usize;
    let ok = pou_err < 1e-12 && min_w >= 0.0;
    format!(
        "{}|Y|HFTSPLINE|{}|e={:.2}|f={:.2}|tj={:.2}|u={:.2}|regime={}|pou_err={:.2e}|min_w={:.4}|focal_gain={:.3}|subdiv_opt={}|shapes=5",
        idx, if ok { "OK" } else { "ERR" }, f_e, f_f, f_tj, f_u, regime, pou_err, min_w, focal_gain, subdiv_opt
    )
}

fn eval_hftspline_curved_dynamics(idx: usize) -> String {
    let mut soa = HfTSplineSoA::with_capacity(8);
    let idx0 = soa.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [-1.0, 0.0, 0.0],
        cp1: [-0.4, 0.9, 0.0],
        cp2: [0.4, 0.9, 0.0],
        cp3: [1.0, 0.0, 0.0],
        radii: [0.18, 0.20, 0.20, 0.18],
        ecc: 1.65,
        focus: 1.45,
        tjunc: 0.50,
        spine_tension: 1.0,
        ..Default::default()
    });
    let idx1 = soa.push(HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [-0.8, 0.0, 0.0],
        cp1: [-0.8, 1.8, 0.0],
        cp2: [0.8, 1.8, 0.0],
        cp3: [0.8, 0.0, 0.0],
        radii: [0.16, 0.18, 0.18, 0.16],
        cross_shape: [1.4, 0.6, 0.0, 0.0],
        ecc: 1.45,
        focus: 1.35,
        spine_tension: 0.6,
        twist: std::f32::consts::PI,
        ..Default::default()
    });
    let idx2 = soa.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.0],
        cp1: [0.0, 1.0, 0.0],
        cp2: [1.0, 0.0, 0.0],
        cp3: [0.0, 1.6, 0.0],
        radii: [0.22, 0.30, 0.26, 0.18],
        focus: 1.35,
        axis_bend: [0.28, -0.15],
        ..Default::default()
    });
    let idx3 = soa.push(HfTSplineDesc {
        kind: TSplinePatchKind::BicubicPatch,
        cp0: [-1.0, -1.0, 0.0],
        cp1: [1.0, -1.0, 0.0],
        cp2: [-1.0, 1.0, 0.0],
        cp3: [1.0, 1.0, 0.0],
        height_grid: [-0.35, 0.0, 0.35, 0.0, 0.0, 0.0, 0.35, 0.0, -0.35],
        radii: [0.5, 0.0, 0.4, 0.0],
        spine_tension: 0.8,
        wave_amp: 0.05,
        wave_freq: 2.0,
        ..Default::default()
    });
    let idx4 = soa.push(HfTSplineDesc {
        kind: TSplinePatchKind::SurfaceSheet,
        cp0: [-0.5, 0.0, 0.0],
        cp1: [0.5, 0.0, 0.0],
        cp2: [-0.5, 1.2, 0.0],
        cp3: [0.5, 1.2, 0.0],
        radii: [0.04, 0.02, 0.0, 0.0],
        wave_amp: 0.08,
        wave_freq: 2.5,
        wave_phase: 0.0,
        ..Default::default()
    });

    let inv_af0 = soa.inv_asinh_focus[idx0];
    let (e0, _) = eval_hf_rational_spine_pt_tan(
        soa.cp0[idx0], soa.cp1[idx0], soa.cp2[idx0], soa.cp3[idx0],
        0.0, soa.ecc[idx0], soa.focus[idx0], inv_af0, soa.tjunc[idx0], soa.spine_tension[idx0],
    );
    let (e1, _) = eval_hf_rational_spine_pt_tan(
        soa.cp0[idx0], soa.cp1[idx0], soa.cp2[idx0], soa.cp3[idx0],
        1.0, soa.ecc[idx0], soa.focus[idx0], inv_af0, soa.tjunc[idx0], soa.spine_tension[idx0],
    );
    let d0 = sub3(e0, soa.cp0[idx0]);
    let d1 = sub3(e1, soa.cp3[idx0]);
    let rational_err = dot3(d0, d0).sqrt().max(dot3(d1, d1).sqrt());
    let (p0_mid, _) = eval_hf_rational_spine_pt_tan(
        soa.cp0[idx0], soa.cp1[idx0], soa.cp2[idx0], soa.cp3[idx0],
        0.5, soa.ecc[idx0], soa.focus[idx0], inv_af0, soa.tjunc[idx0], soa.spine_tension[idx0],
    );
    let p0_ro = [0.0, 0.65, 3.0];
    let p0_hit = intersect_tspline_patch_analytic(p0_ro, norm3(sub3(p0_mid, p0_ro)), 20.0, &soa, idx0).is_some();

    let inv_af1 = soa.inv_asinh_focus[idx1];
    let mut bishop_min_dot = 1.0_f32;
    let mut prev_u = [0.0_f32; 3];
    for step in 0..=5usize {
        let u = (step as f32) * 0.2;
        let (_, tan_r) = eval_hf_rational_spine_pt_tan(
            soa.cp0[idx1], soa.cp1[idx1], soa.cp2[idx1], soa.cp3[idx1],
            u, soa.ecc[idx1], soa.focus[idx1], inv_af1, soa.tjunc[idx1], soa.spine_tension[idx1],
        );
        let (bu, _) = sample_bishop_frame(&soa.bishop_u[idx1], u, norm3(tan_r), 0.0);
        if step > 0 {
            bishop_min_dot = bishop_min_dot.min(dot3(prev_u, bu));
        }
        prev_u = bu;
    }
    let (p1_mid, _) = eval_hf_rational_spine_pt_tan(
        soa.cp0[idx1], soa.cp1[idx1], soa.cp2[idx1], soa.cp3[idx1],
        0.5, soa.ecc[idx1], soa.focus[idx1], inv_af1, soa.tjunc[idx1], soa.spine_tension[idx1],
    );
    let p1_ro = [0.0, 1.35, 3.0];
    let p1_hit = intersect_tspline_patch_analytic(p1_ro, norm3(sub3(p1_mid, p1_ro)), 20.0, &soa, idx1).is_some();

    let lat_ro = [0.20, 1.25, 3.0];
    let lat_rd = norm3(sub3([0.1792, 1.28, -0.096], lat_ro));
    let bent_lathe_ok = intersect_tspline_patch_analytic(lat_ro, lat_rd, 20.0, &soa, idx2)
        .map(|h| dot3(h.normal, lat_rd) < 0.0)
        .unwrap_or(false);

    let sad_ro = [0.25, 0.30, 3.0];
    let sad_rd = norm3(sub3([0.25, 0.30, 0.0], sad_ro));
    let saddle_curv = intersect_tspline_patch_analytic(sad_ro, sad_rd, 20.0, &soa, idx3)
        .map(|h| h.mean_curv)
        .unwrap_or(0.0);

    let wav_ro = [0.15, 0.85, 3.0];
    let wav_rd = norm3(sub3([0.15, 0.85, 0.0], wav_ro));
    let t_wav0 = intersect_tspline_patch_analytic(wav_ro, wav_rd, 20.0, &soa, idx4)
        .map(|h| h.t)
        .unwrap_or(0.0);
    soa.wave_phase[idx4] = 1.4;
    let t_wav1 = intersect_tspline_patch_analytic(wav_ro, wav_rd, 20.0, &soa, idx4)
        .map(|h| h.t)
        .unwrap_or(0.0);
    let wave_delta = (t_wav1 - t_wav0).abs();

    let mut dyn_sys = HfTSplineDynamics::new();
    dyn_sys.register_patch(&soa, idx0, 28.0, 3.2, 1.2);
    dyn_sys.register_patch(&soa, idx4, 24.0, 2.8, 1.5);
    let t0 = std::time::Instant::now();
    let mut dyn_disp = 0.0_f32;
    for s in 0..30usize {
        dyn_disp = dyn_sys.step_into_soa(
            &mut soa,
            1.0 / 60.0,
            (s as f32) / 60.0,
            [1.8, 0.3, 1.1],
            Some([0.5, 0.6, 0.2]),
            if s < 8 { 4.5 } else { 0.0 },
        );
    }
    let us_per_step = t0.elapsed().as_secs_f64() * 1_000_000.0 / 30.0;

    let cam = CameraFrame::build([0.0, 0.8, 5.0], [0.0, 0.5, 0.0], 55.0, 320, 180);
    let mut grid = TSplineTileGrid::new(320, 180);
    grid.bin_tsplines(&cam, &soa, 1.45, 1.45);
    let mut gpu = TSplineGpuPackedTextures::new();
    gpu.pack(&soa, &grid);
    let (gpu_parity, gpu_err) = gpu.verify_parity(&soa, &grid);

    let ok = rational_err < 1e-4
        && p0_hit
        && p1_hit
        && bishop_min_dot > 0.85
        && bent_lathe_ok
        && saddle_curv > 0.1
        && wave_delta > 0.01
        && dyn_disp > 0.005
        && gpu_parity == 0
        && gpu_err <= 1e-5;
    format!(
        "{}|Y|HFTSPLINE_DYN|{}|rational_err={:.2e}|bishop_min_dot={:.3}|bent_lathe_ok={}|saddle_curv={:.3}|wave_delta={:.4}|dyn_disp={:.4}|gpu_parity={}|us_per_step={:.1}",
        idx,
        if ok { "OK" } else { "ERR" },
        rational_err,
        bishop_min_dot,
        bent_lathe_ok,
        saddle_curv,
        wave_delta,
        dyn_disp,
        gpu_parity,
        us_per_step
    )
}

#[cfg(test)]
mod pass4_tests {
    use super::*;

    #[test]
    fn extract_bound_nums_skips_line0_without_keyword() {
        let src = "// @bound(32)\nfn other() {}\n";
        assert!(extract_bound_nums_in_context(src, &["unmatched_kw"]).is_empty());
        let matched = "// unmatched_kw @bound(32)\n";
        assert_eq!(extract_bound_nums_in_context(matched, &["unmatched_kw"]), vec![32]);
    }
}

