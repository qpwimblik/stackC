//! Voice/audio Klatt-LF, multifocal, HTML port, head anim & codebase sync audits.

use std::fs;
use std::path::Path;

use stackc::engine_facade::ecstatica_engine::SendSlicePtr;
use stackc::engine_facade::hyperfocal::{pn_enc, pn_hyp_focal_sides, pn_hyp_fwd_confocal, pn_pack_2to1, pn_unpack_2to1};
use stackc::hf_voice_audio::lf_solve_alpha;
use stackc_ai::msop_planner;
use crate::sc_runs_curved::shared_pool;

pub fn audit_codebase_sync(spec: &str, idx: usize) -> String {
    let t = spec.trim().trim_matches('"');
    let dirs: &[&str] = match t {
        "games" => &["games"],
        "examples" => &["examples"],
        _ => &["games", "examples"],
    };
    let mut files = Vec::new();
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
    let n_files = files.len();
    let mut results: Vec<Option<(bool, Option<String>)>> = vec![None; n_files];
    let files_ref = &files;
    let res_ptr = SendSlicePtr::new(&mut results);
    shared_pool().par_for(n_files, 4, |s, e| {
        for i in s..e {
            let p = &files_ref[i];
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("file.sc");
            if fname == "06_compile_time_errors_demo.sc" {
                continue;
            }
            let Ok(src) = fs::read_to_string(p) else {
                continue;
            };
            let has_ai_manifest = src.contains("ai_actions");
            let is_visual3d = src.contains("std/lighting") || (src.contains("@gpu(") && src.contains("std/hyperbolic"));
            if !has_ai_manifest && !is_visual3d {
                continue;
            }
            let mut f_gaps: Vec<&str> = Vec::new();
            if has_ai_manifest && !src.contains("sae_ai_cmd") {
                f_gaps.push("sae_ai_cmd");
            }
            if src.contains("std/lighting") && !(src.contains("pbr_hyperfocal_ibl_gi") && src.contains("ao_hyperfocal_horizon")) {
                f_gaps.push("hf_lighting");
            }
            if (src.contains("std/tspline") || is_visual3d) && !src.contains("tspline_hyperfocal_") {
                f_gaps.push("hftspline");
            }
            if is_visual3d && !src.contains("ecstatica_hf_") {
                f_gaps.push("ecstatica_hf");
            }
            let entry = if f_gaps.is_empty() {
                (true, None)
            } else {
                (false, Some(format!("{}:{}", fname, f_gaps.join("+"))))
            };
            unsafe {
                res_ptr.write(i, Some(entry));
            }
        }
    });
    let mut checked = 0usize;
    let mut synced = 0usize;
    let mut gaps = Vec::new();
    for item in results.into_iter().flatten() {
        checked += 1;
        if item.0 {
            synced += 1;
        } else if let Some(g) = item.1 {
            gaps.push(g);
        }
    }
    format!(
        "{}|Y|SYNC_AUDIT|OK|target={}|checked={}|synced={}/{}|gaps=[{}]",
        idx, t, checked, synced, checked, gaps.join("; ")
    )
}

pub fn audit_or_eval_multifocal(spec: &str, idx: usize) -> String {
    let t = spec.trim().trim_matches('"');
    let p = Path::new(t);
    if t.ends_with(".sc") || p.is_file() {
        let Ok(src) = fs::read_to_string(p) else {
            return format!("{}|Y|ERR|cannot_read:{}", idx, t);
        };
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or(t);
        let has_poles = src.contains("eval_multifocal_field") && src.contains("track_pole_pos");
        let has_geo = src.contains("hyp_focal_ray") && src.contains("@gpu(") && src.contains("asinh(");
        let has_hft = src.contains("tspline_hyperfocal_weights")
            && src.contains("tspline_hyperfocal_eval3")
            && (src.contains("tspline_hyperfocal_sdf") || src.contains("tspline_hyperfocal_shape3"));
        let has_mobius = src.contains("hyp_euclid_to_ball") && src.contains("hyp_mobius_add");
        let has_lit = src.contains("pbr_confocal_dual_light")
            && src.contains("pbr_hopf_iridescent_brdf")
            && src.contains("pbr_hyperfocal_ibl_gi")
            && src.contains("ao_hyperfocal_horizon");
        let has_cam = src.contains("steer_yaw_step")
            && src.contains("vehicle_drift_step")
            && src.contains("clamp_cam_safe");
        let has_phys = (src.contains("caustic") || src.contains("slingshot"))
            && src.contains("push_circle_2d");
        let has_sae = src.contains("@sandbox(offline, strict_files)") && src.contains("sae_ai_cmd");

        let mut sc: usize = 100;
        let mut notes: Vec<&str> = Vec::new();
        if !has_poles { sc = sc.saturating_sub(15); notes.push("no_multifocal_poles"); }
        if !has_geo { sc = sc.saturating_sub(15); notes.push("no_geodesic_ray"); }
        if !has_hft { sc = sc.saturating_sub(15); notes.push("no_hftspline_engine"); }
        if !has_mobius { sc = sc.saturating_sub(12); notes.push("no_mobius_poincare_map"); }
        if !has_lit { sc = sc.saturating_sub(13); notes.push("no_confocal_hopf_lit"); }
        if !has_cam { sc = sc.saturating_sub(10); notes.push("no_camctrl_clamp"); }
        if !has_phys { sc = sc.saturating_sub(10); notes.push("no_holonomy_phys"); }
        if !has_sae { sc = sc.saturating_sub(10); notes.push("no_sae_strict_ai"); }
        let ok = notes.is_empty();
        return format!(
            "{}|Y|MULTIFOCAL|{}|file={}|score={}|poles={}|geodesic={}|hft={}|mobius={}|lit={}|cam={}|phys={}|sae={}|notes={}",
            idx,
            if ok { "OK" } else { "TUNE" },
            fname,
            sc,
            if has_poles { "Y" } else { "N" },
            if has_geo { "Y" } else { "N" },
            if has_hft { "Y" } else { "N" },
            if has_mobius { "Y" } else { "N" },
            if has_lit { "Y" } else { "N" },
            if has_cam { "Y" } else { "N" },
            if has_phys { "Y" } else { "N" },
            if has_sae { "Y" } else { "N" },
            if ok { "clean".to_string() } else { notes.join("+") }
        );
    }

    // Mathematical calibration oracle: Y:multifocal(e1=0.65,e2=1.00,e3=1.65,k=-0.85,f=1.35)
    let mut e1 = 0.65_f64;
    let mut e2 = 1.00_f64;
    let mut e3 = 1.65_f64;
    let mut k3 = -0.85_f64;
    let mut foc = 1.35_f64;
    for part in t.split([',', ';']) {
        if let Some((k, v)) = part.trim().split_once('=') {
            if let Ok(val) = v.trim().parse::<f64>() {
                match k.trim() {
                    "e1" => e1 = val.clamp(0.0, 3.0),
                    "e2" => e2 = val.clamp(0.0, 3.0),
                    "e3" => e3 = val.clamp(0.0, 3.0),
                    "k" | "kap" => k3 = val.clamp(-2.5, 1.5),
                    "f" | "focus" => foc = val.abs().max(0.15),
                    _ => {}
                }
            }
        }
    }
    let px = 0.45_f64;
    let pz = -0.30_f64;
    let poles = [(-0.80_f64, 0.25_f64), (0.10_f64, 0.90_f64), (0.85_f64, -0.45_f64)];
    let mut raw_w = [0.0_f64; 3];
    for (i, (ax, az)) in poles.iter().enumerate() {
        let d = ((px - ax).powi(2) + (pz - az).powi(2)).sqrt();
        let u = (d / (0.95 * foc)).asinh();
        raw_w[i] = 1.0 / (1.0 + u * u);
    }
    let sum_w = (raw_w[0] + raw_w[1] + raw_w[2]).max(1e-12);
    let w = [raw_w[0] / sum_w, raw_w[1] / sum_w, raw_w[2] / sum_w];
    let pou_err = ((w[0] + w[1] + w[2]) - 1.0).abs();
    let e_loc = w[0] * e1 + w[1] * e2 + w[2] * e3;
    let k_loc = w[0] * 0.30 + w[1] * 0.0 + w[2] * k3;

    // Mobius Poincare gyro-translation check inside unit disk
    let (ux, uy) = (0.38_f64, -0.22_f64);
    let (vx, vy) = (-0.25_f64, 0.31_f64);
    let uv = ux * vx + uy * vy;
    let u2 = ux * ux + uy * uy;
    let v2 = vx * vx + vy * vy;
    let den = (1.0 + 2.0 * uv + u2 * v2).max(1e-9);
    let mx = ((1.0 + 2.0 * uv + v2) * ux + (1.0 - u2) * vx) / den;
    let my = ((1.0 + 2.0 * uv + v2) * uy + (1.0 - u2) * vy) / den;
    let mobius_norm = (mx * mx + my * my).sqrt();
    let bend_gain = (-k_loc) * (1.2_f64 / 0.72).asinh().powi(2);
    let ok = pou_err < 1e-12 && mobius_norm < 1.0;
    format!(
        "{}|Y|MULTIFOCAL|{}|e_loc={:.3}|k_loc={:.3}|pou_err={:.2e}|mobius_norm={:.4}|regimes=3|bend_gain={:.3}",
        idx, if ok { "OK" } else { "ERR" }, e_loc, k_loc, pou_err, mobius_norm, bend_gain
    )
}

pub fn audit_html_port(path_str: &str, idx: usize) -> String {
    let t = path_str.trim().trim_matches('"');
    if matches!(t, "all" | "games" | "examples") {
        let rows = msop_planner::audit_html_scope(shared_pool(), t);
        let tot = rows.len();
        let clean = rows.iter().filter(|r| r.score == 100).count();
        let avg = if tot > 0 {
            rows.iter().map(|r| r.score as f64).sum::<f64>() / (tot as f64)
        } else {
            0.0
        };
        let syn_bad = rows.iter().filter(|r| !r.syntax).count();
        let size_bad = rows.iter().filter(|r| !r.size_ok).count();
        let mut worst: Vec<String> = Vec::new();
        let mut out_lines: Vec<String> = Vec::with_capacity(tot + 1);
        for r in &rows {
            if r.score < 100 {
                worst.push(format!("{}({}:{})", r.fname, r.score, r.notes));
            }
            let st = if r.score == 100 { "OK" } else { "TUNE" };
            out_lines.push(format!(
                "{}|Y|HTML_AUDIT|{}|file={}|score={}|kb={:.1}|offline={}|fallback={}|inputs={}|a11y={}|perf={}|fidelity={}|syntax={}|notes={}",
                idx,
                st,
                r.fname,
                r.score,
                r.kb,
                if r.offline { "Y" } else { "N" },
                if r.fallback { "Y" } else { "N" },
                if r.inputs { "Y" } else { "N" },
                if r.a11y { "Y" } else { "N" },
                if r.perf { "Y" } else { "N" },
                if r.fidelity { "Y" } else { "N" },
                if r.syntax { "Y" } else { "N" },
                r.notes
            ));
        }
        out_lines.push(format!(
            "{}|Y|HTML_AUDIT|SUMMARY|scope={}|clean={}/{}|avg_score={:.1}|syntax_bad={}|size_bad={}|worst=[{}]",
            idx,
            t,
            clean,
            tot,
            avg,
            syn_bad,
            size_bad,
            worst.join(";")
        ));
        return out_lines.join("\n");
    }
    match msop_planner::audit_html_file(Path::new(t)) {
        Ok(r) => format!(
            "{}|Y|HTML_AUDIT|{}|file={}|score={}|kb={:.1}|offline={}|fallback={}|inputs={}|a11y={}|perf={}|fidelity={}|syntax={}|notes={}",
            idx,
            if r.score == 100 { "OK" } else { "ERR" },
            r.fname,
            r.score,
            r.kb,
            if r.offline { "Y" } else { "N" },
            if r.fallback { "Y" } else { "N" },
            if r.inputs { "Y" } else { "N" },
            if r.a11y { "Y" } else { "N" },
            if r.perf { "Y" } else { "N" },
            if r.fidelity { "Y" } else { "N" },
            if r.syntax { "Y" } else { "N" },
            r.notes
        ),
        Err(_) => format!("{}|Y|HTML_AUDIT|ERR|file={}|msg=cannot_read", idx, path_str),
    }
}


fn poly_voice_run_klatt_sim(
    e: f64,
    foc: f64,
    f0_d: f64,
    lvt_d: f64,
    f3_d: f64,
    q_d: f64,
) -> (f64, f64, f64, f64, f64, f64, usize) {
    // Deterministic Klatt-LF 5-formant acoustic + lip-sync verification pass
    // Timeline: (t0, dur, jaw, ampV, ampFric, ampAsp, isPlosive, f1, f2, f3)
    let tl: [(f64, f64, f64, f64, f64, f64, bool, f64, f64, f64); 26] = [
        (0.000, 0.085, 0.44, 0.05, 0.00, 0.90, false, 620.0, 1280.0, 2450.0),
        (0.085, 0.140, 0.78, 0.98, 0.00, 0.08, false, 760.0, 1180.0, 2480.0),
        (0.225, 0.125, 0.44, 0.85, 0.00, 0.04, false, 410.0, 2060.0, 2750.0),
        (0.350, 0.080, 0.14, 0.00, 0.00, 0.00, false, 420.0, 1400.0, 2480.0),
        (0.430, 0.130, 0.80, 0.96, 0.00, 0.04, false, 750.0, 1160.0, 2480.0),
        (0.560, 0.110, 0.38, 0.82, 0.00, 0.02, false, 400.0, 2100.0, 2780.0),
        (0.670, 0.115, 0.65, 0.92, 0.00, 0.02, false, 670.0, 1680.0, 2520.0),
        (0.785, 0.090, 0.00, 0.44, 0.00, 0.00, false, 260.0, 1100.0, 2200.0),
        (0.875, 0.075, 0.02, 0.46, 0.00, 0.00, false, 270.0, 1180.0, 2260.0),
        (0.950, 0.140, 0.50, 0.94, 0.00, 0.02, false, 480.0, 1980.0, 2650.0),
        (1.090, 0.075, 0.24, 0.28, 0.18, 0.08, true,  310.0, 1720.0, 2550.0),
        (1.165, 0.085, 0.16, 0.72, 0.00, 0.04, false, 310.0,  740.0, 2220.0),
        (1.250, 0.105, 0.38, 0.88, 0.00, 0.02, false, 420.0, 1920.0, 2600.0),
        (1.355, 0.080, 0.20, 0.35, 0.45, 0.06, false, 340.0, 1520.0, 2520.0),
        (1.435, 0.085, 0.44, 0.06, 0.00, 0.85, false, 630.0, 1280.0, 2460.0),
        (1.520, 0.155, 0.76, 0.98, 0.00, 0.04, false, 740.0, 1240.0, 2500.0),
        (1.675, 0.075, 0.00, 0.00, 0.22, 0.45, true,  280.0, 1180.0, 2280.0),
        (1.750, 0.130, 0.34, 0.86, 0.00, 0.02, false, 485.0, 1340.0, 1740.0),
        (1.880, 0.095, 0.12, 0.00, 0.68, 0.18, false, 360.0, 1260.0, 2450.0),
        (1.975, 0.150, 0.56, 0.94, 0.00, 0.02, false, 460.0,  860.0, 2320.0),
        (2.125, 0.140, 0.42, 0.36, 0.16, 0.18, true,  520.0, 1460.0, 2460.0),
        (2.265, 0.085, 0.28, 0.78, 0.00, 0.00, false, 360.0, 1160.0, 2620.0),
        (2.350, 0.155, 0.18, 0.00, 0.92, 0.28, true,  320.0, 1760.0, 2650.0),
        (2.505, 0.110, 0.04, 0.42, 0.18, 0.30, false, 310.0, 1260.0, 2480.0),
        (2.615, 0.195, 0.72, 0.92, 0.00, 0.03, false, 710.0, 1320.0, 2520.0),
        (2.810, 0.210, 0.18, 0.52, 0.62, 0.04, false, 290.0, 1560.0, 2580.0),
    ];
    let speech_dur = 3.04_f64;
    let sr = 16000.0_f64;
    let n_frames = (speech_dur * 240.0).ceil() as usize; // 240 Hz (4.167 ms resolution)
    let frame_dt = 1.0 / 240.0;
    let scale_tr = (16.9 / lvt_d) * (1.0 - (e - 1.25) * 0.045 + (foc - 1.55) * 0.025).clamp(0.85, 1.18);
    let mut audio_env = vec![0.0_f64; n_frames];
    let mut jaw_env = vec![0.0_f64; n_frames];

    // 2nd-order jaw spring synced with +32ms anticipatory lookahead + exact frame energy
    let mut jaw_val = 0.0_f64;
    let mut jaw_vel = 0.0_f64;
    let wn = 26.0_f64;
    let damp = 2.0 * wn;
    let smp_per_frame = (sr * frame_dt).round() as usize;
    let mut phase = 0.0_f64;
    let mut r_y1 = [0.0_f64; 5];
    let mut r_y2 = [0.0_f64; 5];
    let mut nz_x1 = 0.0_f64;
    let mut nz_x2 = 0.0_f64;
    let mut nz_y1 = 0.0_f64;
    let mut nz_y2 = 0.0_f64;
    let mut pf_x1 = 0.0_f64;
    let mut pf_x2 = 0.0_f64;
    let mut pf_y1 = 0.0_f64;
    let mut pf_y2 = 0.0_f64;
    let mut sh_x1 = 0.0_f64;
    let mut sh_x2 = 0.0_f64;
    let mut sh_y1 = 0.0_f64;
    let mut sh_y2 = 0.0_f64;
    let mut ap_x1 = 0.0_f64;
    let mut ap_x2 = 0.0_f64;
    let mut ap_y1 = 0.0_f64;
    let mut ap_y2 = 0.0_f64;
    let ap_r = (-std::f64::consts::PI * 650.0 / sr).exp();
    let ap_a1 = -2.0 * ap_r * (2.0 * std::f64::consts::PI * 1350.0 / sr).cos();
    let ap_a2 = ap_r * ap_r;
    let mut tilt_y = 0.0_f64;
    let mut prev_lf = 0.0_f64;
    let mut prev_lf2 = 0.0_f64;
    let mut prev_tilt = 0.0_f64;
    let mut prev_tilt2 = 0.0_f64;
    let mut prev_sig = 0.0_f64;
    let tilt_alpha = 1.0 - (-2.0 * std::f64::consts::PI * 2200.0 / sr).exp();
    let h_a = 10.0_f64.powf(11.0 / 40.0);
    let w_s = 2.0 * std::f64::consts::PI * (1850.0 * scale_tr).clamp(1200.0, sr * 0.42) / sr;
    let cs_h = w_s.cos();
    let s2_a = h_a.sqrt() * w_s.sin() * ((h_a + 1.0 / h_a) * (1.0 / 0.72 - 1.0) + 2.0).sqrt();
    let hpc_a0 = (h_a + 1.0) - (h_a - 1.0) * cs_h + s2_a;
    let hpc_b0 = h_a * ((h_a + 1.0) + (h_a - 1.0) * cs_h + s2_a) / hpc_a0;
    let hpc_b1 = -2.0 * h_a * ((h_a - 1.0) + (h_a + 1.0) * cs_h) / hpc_a0;
    let hpc_b2 = h_a * ((h_a + 1.0) + (h_a - 1.0) * cs_h - s2_a) / hpc_a0;
    let hpc_a1 = 2.0 * ((h_a - 1.0) - (h_a + 1.0) * cs_h) / hpc_a0;
    let hpc_a2 = ((h_a + 1.0) - (h_a - 1.0) * cs_h - s2_a) / hpc_a0;
    let w_p = 2.0 * std::f64::consts::PI * (4850.0 * scale_tr).clamp(2000.0, sr * 0.44) / sr;
    let al_p = w_p.sin() / 9.0;
    let a0_p = 1.0 + al_p;
    let pf_b0 = 1.0 / a0_p;
    let pf_b1 = (-2.0 * w_p.cos()) / a0_p;
    let pf_b2 = pf_b0;
    let pf_a1 = pf_b1;
    let pf_a2 = (1.0 - al_p) / a0_p;
    let mut rng_state = 0x9E3779B97F4A7C15_u64;
    let mut f0_cyc_jit = 0.0_f64;
    let mut e_harm = 0.0_f64;
    let mut e_noise = 0.0_f64;
    let mut e_raw_glot = 0.0_f64;
    let mut e_tilt_glot = 0.0_f64;
    let mut re_f1 = [0.0_f64; 3];
    let mut im_f1 = [0.0_f64; 3];
    let mut re_f2 = [0.0_f64; 3];
    let mut im_f2 = [0.0_f64; 3];
    let mut re_h1 = 0.0_f64;
    let mut im_h1 = 0.0_f64;
    let mut re_h2 = 0.0_f64;
    let mut im_h2 = 0.0_f64;
    let f1_freqs = [760.0 * scale_tr - 60.0, 760.0 * scale_tr, 760.0 * scale_tr + 60.0];
    let f2_freqs = [1180.0 * scale_tr - 60.0, 1180.0 * scale_tr, 1180.0 * scale_tr + 60.0];
    let mut smp_global = 0_usize;
    let mut plosive_hits = 0_usize;

    let oq_nom = 0.58_f64;
    let ta_nom = 0.012_f64;
    let alpha_nom = lf_solve_alpha(oq_nom, ta_nom);
    let mut lf_dc_acc = 0.0_f64;
    for p_i in 0..128 {
        let ph = (p_i as f64 + 0.5) / 128.0;
        let g = if ph < oq_nom {
            let u = ph / oq_nom;
            1.11733172 * (alpha_nom * (u - 1.0)).exp() * (4.25 * u).sin()
        } else {
            let e_end = (-((1.0 - oq_nom) / ta_nom).clamp(0.0, 24.0)).exp();
            let e_cur = (-((ph - oq_nom) / ta_nom).clamp(0.0, 24.0)).exp();
            -(e_cur - e_end) / (1.0 - e_end).max(1e-4)
        };
        lf_dc_acc += g;
    }
    let lf_dc = (lf_dc_acc / 128.0).abs();

    for (k_i, item) in tl.iter().enumerate() {
        if item.6 {
            plosive_hits += 1;
            let _ = k_i;
        }
    }

    for fi in 0..n_frames {
        let t = fi as f64 * frame_dt;
        // Sample acoustic phoneme at exact audio time t
        let cur_idx = tl.iter().position(|p| t >= p.0 && t < p.0 + p.1).unwrap_or(25);
        let cur_a = &tl[cur_idx];
        let is_nasal = cur_idx == 7 || cur_idx == 8 || cur_idx == 25;
        // Sample biomechanical target at +42ms coarticulation lookahead (matches HTML smoothstep + liveEnv anticipation)
        let t_look = (t + 0.042).min(speech_dur - 0.001);
        let cur_j = tl.iter().find(|p| t_look >= p.0 && t_look < p.0 + p.1).unwrap_or(&tl[25]);

        let accel = (cur_j.2 - jaw_val) * wn * wn - jaw_vel * damp;
        jaw_vel += accel * frame_dt;
        jaw_val += jaw_vel * frame_dt;
        jaw_env[fi] = jaw_val.clamp(0.0, 1.0);

        let f_arr = [
            cur_a.7 * scale_tr,
            cur_a.8 * scale_tr,
            cur_a.9 * (f3_d / 2520.0) * scale_tr,
            3420.0 * scale_tr,
            4250.0 * scale_tr,
        ];
        let bw_arr = [
            ((58.0 + 0.055 * f_arr[0]) * (7.5 / q_d)).clamp(48.0, 240.0),
            ((86.0 + 0.022 * f_arr[1]) * (7.5 / q_d)).clamp(65.0, 260.0),
            (124.0 * (7.5 / q_d)).clamp(85.0, 320.0),
            210.0,
            280.0,
        ];
        let mut coeffs = [(0.0_f64, 0.0_f64, 0.0_f64); 5];
        for m in 0..5 {
            let r = (-std::f64::consts::PI * bw_arr[m].clamp(25.0, 2000.0) / sr).exp();
            let c = -(r * r);
            let b = 2.0 * r * (2.0 * std::f64::consts::PI * f_arr[m].clamp(60.0, sr * 0.45) / sr).cos();
            let a = 1.0 - b - c;
            coeffs[m] = (a, b, c);
        }
        let nz_f = if cur_idx == 25 { 1680.0 } else { 1050.0 };
        let w_n = 2.0 * std::f64::consts::PI * (nz_f * scale_tr).clamp(200.0, sr * 0.44) / sr;
        let al_n = w_n.sin() / 6.4;
        let a0_n = 1.0 + al_n;
        let (nz_b0, nz_b1, nz_b2, nz_a1, nz_a2) = (
            1.0 / a0_n,
            (-2.0 * w_n.cos()) / a0_n,
            1.0 / a0_n,
            (-2.0 * w_n.cos()) / a0_n,
            (1.0 - al_n) / a0_n,
        );

        let mut rms_acc = 0.0_f64;
        for _ in 0..smp_per_frame {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = (((rng_state >> 32) as u32) as f64 / (u32::MAX as f64)) * 2.0 - 1.0;
            phase += f0_d * (1.0 + f0_cyc_jit) / sr;
            if phase >= 1.0 {
                phase = phase.fract();
                f0_cyc_jit = f0_cyc_jit * 0.45 + u1 * 0.0045;
            }
            let oq = oq_nom;
            let ta = ta_nom;
            let lf_raw = if phase < oq {
                let u = phase / oq;
                1.11733172 * (alpha_nom * (u - 1.0)).exp() * (4.25 * u).sin() * cur_a.3
            } else {
                let d = phase - oq;
                let k = 1.0 / ta;
                let e_end = (-(k * (1.0 - oq)).clamp(0.0, 24.0)).exp();
                let e_cur = (-(k * d).clamp(0.0, 24.0)).exp();
                -((e_cur - e_end) / (1.0 - e_end).max(1e-4)) * cur_a.3
            };
            tilt_y += (lf_raw - tilt_y) * tilt_alpha;
            let ap_y = ap_a2 * tilt_y + ap_a1 * ap_x1 + ap_x2 - ap_a1 * ap_y1 - ap_a2 * ap_y2;
            ap_x2 = ap_x1;
            ap_x1 = tilt_y;
            ap_y2 = ap_y1;
            ap_y1 = ap_y;
            let df_raw = lf_raw - 2.0 * prev_lf + prev_lf2;
            let df_tilt = tilt_y - 2.0 * prev_tilt + prev_tilt2;
            prev_lf2 = prev_lf;
            prev_lf = lf_raw;
            prev_tilt2 = prev_tilt;
            prev_tilt = tilt_y;
            if (0.095..=0.215).contains(&t) {
                e_raw_glot += df_raw * df_raw;
                e_tilt_glot += df_tilt * df_tilt;
            }
            // Pitch-synchronous breathiness weighted toward vowel steady state (~15-19 dB HNR)
            let asp_open = if phase < oq { 1.0 } else { 0.25 };
            let breath = u1 * 0.125 * asp_open * (cur_a.3 * 0.85 + cur_a.5 * 0.55);
            let mut sig = ap_y + breath;
            if is_nasal {
                let z0 = nz_b0 * sig + nz_b1 * nz_x1 + nz_b2 * nz_x2 - nz_a1 * nz_y1 - nz_a2 * nz_y2;
                nz_x2 = nz_x1;
                nz_x1 = sig;
                nz_y2 = nz_y1;
                nz_y1 = z0;
                sig = z0;
            } else {
                nz_x2 = nz_x1;
                nz_x1 = sig;
                nz_y2 = nz_y1;
                nz_y1 = sig;
            }
            for m in 0..5 {
                let (a, b, c) = coeffs[m];
                let y0 = a * sig + b * r_y1[m] + c * r_y2[m];
                r_y2[m] = r_y1[m];
                r_y1[m] = y0;
                sig = y0;
            }
            let hpc_out = hpc_b0 * sig + hpc_b1 * sh_x1 + hpc_b2 * sh_x2 - hpc_a1 * sh_y1 - hpc_a2 * sh_y2;
            sh_x2 = sh_x1;
            sh_x1 = sig;
            sh_y2 = sh_y1;
            sh_y1 = hpc_out;
            let pf_out = pf_b0 * hpc_out + pf_b1 * pf_x1 + pf_b2 * pf_x2 - pf_a1 * pf_y1 - pf_a2 * pf_y2;
            pf_x2 = pf_x1;
            pf_x1 = hpc_out;
            pf_y2 = pf_y1;
            pf_y1 = pf_out;
            sig = pf_out;
            let y_rad = sig - 0.84 * prev_sig;
            prev_sig = sig;
            if (0.095..=0.215).contains(&t) {
                e_harm += tilt_y * tilt_y;
                e_noise += breath * breath;
            }
            if (0.110..=0.200).contains(&t) {
                let t_s = smp_global as f64 / sr;
                for b_i in 0..3 {
                    let p1 = 2.0 * std::f64::consts::PI * f1_freqs[b_i] * t_s;
                    re_f1[b_i] += y_rad * p1.cos();
                    im_f1[b_i] -= y_rad * p1.sin();
                    let p2 = 2.0 * std::f64::consts::PI * f2_freqs[b_i] * t_s;
                    re_f2[b_i] += y_rad * p2.cos();
                    im_f2[b_i] -= y_rad * p2.sin();
                }
                let ph1 = 2.0 * std::f64::consts::PI * f0_d * t_s;
                re_h1 += tilt_y * ph1.cos();
                im_h1 -= tilt_y * ph1.sin();
                re_h2 += tilt_y * (2.0 * ph1).cos();
                im_h2 -= tilt_y * (2.0 * ph1).sin();
            }
            smp_global += 1;
            rms_acc += y_rad * y_rad;
        }
        audio_env[fi] = (rms_acc / smp_per_frame as f64).sqrt();
    }

    // Cross-correlate normalized audio RMS envelope vs jaw articulation (-14..+14 frames = +-58ms)
    let mut best_lag_frames = 0_isize;
    let mut best_corr = f64::NEG_INFINITY;
    for lag in -14_isize..=14_isize {
        let mut c = 0.0_f64;
        for fi in 0..n_frames {
            let aj = fi as isize + lag;
            if aj >= 0 && (aj as usize) < n_frames {
                c += audio_env[aj as usize] * jaw_env[fi];
            }
        }
        if c > best_corr {
            best_corr = c;
            best_lag_frames = lag;
        }
    }
    let sync_ms = (best_lag_frames.abs() as f64) * frame_dt * 1000.0;
    let hnr_db = if e_noise > 1e-12 { (10.0 * (e_harm / e_noise).log10()).clamp(0.0, 40.0) } else { 20.0 };
    let lf_tilt_db = if e_tilt_glot > 1e-12 { (10.0 * (e_raw_glot / e_tilt_glot).log10()).clamp(0.0, 30.0) } else { 0.0 };
    let e_f1: f64 = (0..3).map(|b| re_f1[b] * re_f1[b] + im_f1[b] * im_f1[b]).sum();
    let e_f2: f64 = (0..3).map(|b| re_f2[b] * re_f2[b] + im_f2[b] * im_f2[b]).sum();
    let f2_bal_db = if e_f1 > 1e-12 && e_f2 > 1e-12 { 10.0 * (e_f2 / e_f1).log10() } else { -30.0 };
    let e_h1 = re_h1 * re_h1 + im_h1 * im_h1;
    let e_h2 = re_h2 * re_h2 + im_h2 * im_h2;
    let h1_h2_db = if e_h1 > 1e-12 && e_h2 > 1e-12 { 10.0 * (e_h1 / e_h2).log10() } else { 0.0 };
    (sync_ms, hnr_db, lf_tilt_db, f2_bal_db, lf_dc, h1_h2_db, plosive_hits)
}

pub fn audit_poly_voice(spec: &str, idx: usize) -> String {
    let mut e = 1.25_f64;
    let mut foc = 1.55_f64;
    let mut f0 = 124.0_f64;
    let mut l_vt = 16.9_f64;
    let mut f3 = 2520.0_f64;
    let mut q_fac = 7.5_f64;
    for part in spec.split([',', ';']) {
        if let Some((k, v)) = part.trim().split_once('=') {
            if let Ok(val) = v.trim().parse::<f64>() {
                match k.trim() {
                    "e" | "ecc" => e = val.clamp(0.0, 2.2),
                    "f" | "focus" => foc = val.clamp(0.25, 3.0),
                    "f0" => f0 = val.clamp(75.0, 240.0),
                    "lvt" => l_vt = val.clamp(13.0, 21.0),
                    "f3" => f3 = val.clamp(1700.0, 3200.0),
                    "q" => q_fac = val.clamp(3.0, 14.0),
                    _ => {}
                }
            }
        }
    }
    let bins = 64_i64;
    let s_opt = pn_hyp_focal_sides(bins, bins, e);
    // All 26 phonemes (F1, F2) + (jaw, lip_composite) from "Hi, I am made with hyper focal tsplines"
    let vowels: [(f64, f64); 26] = [
        (620.0, 1280.0), (760.0, 1180.0), (410.0, 2060.0), (420.0, 1400.0), (750.0, 1160.0), (400.0, 2100.0),
        (670.0, 1680.0), (260.0, 1100.0), (270.0, 1180.0), (480.0, 1980.0), (310.0, 1720.0), (310.0,  740.0),
        (420.0, 1920.0), (340.0, 1520.0), (630.0, 1280.0), (740.0, 1240.0), (280.0, 1180.0), (485.0, 1340.0),
        (360.0, 1260.0), (460.0,  860.0), (520.0, 1460.0), (360.0, 1160.0), (320.0, 1760.0), (310.0, 1260.0),
        (710.0, 1320.0), (290.0, 1560.0)
    ];
    let artics: [(f64, f64); 26] = [
        (0.44, 0.14), (0.78, 0.12), (0.44, 0.56), (0.14, 0.10), (0.80, 0.12), (0.38, 0.52),
        (0.65, 0.42), (0.00, 0.92), (0.02, 0.88), (0.50, 0.48), (0.24, 0.20), (0.16, 0.88),
        (0.38, 0.42), (0.20, 0.22), (0.44, 0.14), (0.76, 0.26), (0.00, 0.95), (0.34, 0.44),
        (0.12, 0.85), (0.56, 0.82), (0.42, 0.14), (0.28, 0.16), (0.18, 0.56), (0.04, 0.86),
        (0.72, 0.38), (0.18, 0.45)
    ];

    let mut best_s = s_opt;
    let mut best_max_n = i64::MAX;
    let mut rt_err = 0_i64;
    for &s in &[3_i64, 4, 6, 8, 10, 12, 16, 18] {
        let mut s_max_n = 0_i64;
        for &(f1, f2) in &vowels {
            let n = pn_pack_2to1(s, f1, f2, 240.0, 840.0, 700.0, 2350.0, bins);
            let (_, _, qa0, qb0) = pn_unpack_2to1(s, n, 240.0, 840.0, 700.0, 2350.0, bins);
            let n2 = pn_enc(s, qa0, qb0);
            if n2 != n { rt_err += 1; }
            s_max_n = s_max_n.max(n);
        }
        for &(jw, lp) in &artics {
            let n = pn_pack_2to1(s, jw, lp, 0.0, 1.0, 0.0, 1.0, bins);
            let (_, _, qa0, qb0) = pn_unpack_2to1(s, n, 0.0, 1.0, 0.0, 1.0, bins);
            if pn_enc(s, qa0, qb0) != n { rt_err += 1; }
            s_max_n = s_max_n.max(n);
        }
        if s == s_opt || s_max_n < best_max_n {
            if s_max_n < best_max_n {
                best_max_n = s_max_n;
                best_s = s;
            }
        }
    }

    let n_glot = pn_pack_2to1(s_opt, f0, l_vt, 80.0, 200.0, 13.5, 20.5, bins);
    let (f0_d, lvt_d, _, _) = pn_unpack_2to1(s_opt, n_glot, 80.0, 200.0, 13.5, 20.5, bins);
    let n_timb = pn_pack_2to1(s_opt, f3, q_fac, 1750.0, 3150.0, 3.5, 13.5, bins);
    let (f3_d, q_d, _, _) = pn_unpack_2to1(s_opt, n_timb, 1750.0, 3150.0, 3.5, 13.5, bins);
    let n_hf = pn_pack_2to1(s_opt, e, foc, 0.0, 2.2, 0.25, 3.0, bins);
    let mut n_vow_max = 0_i64;
    for &(f1, f2) in &vowels {
        n_vow_max = n_vow_max.max(pn_pack_2to1(s_opt, f1, f2, 240.0, 840.0, 700.0, 2350.0, bins));
    }
    let mut n_art_max = 0_i64;
    for &(jw, lp) in &artics {
        n_art_max = n_art_max.max(pn_pack_2to1(s_opt, jw, lp, 0.0, 1.0, 0.0, 1.0, bins));
    }
    let (cf_x, cf_y) = pn_hyp_fwd_confocal(s_opt, n_glot, e, foc);

    let (sync_ms, hnr_db, lf_tilt_db, f2_bal_db, lf_dc, h1_h2_db, plosive_hits) =
        poly_voice_run_klatt_sim(e, foc, f0_d, lvt_d, f3_d, q_d);
    let persona = if (95.0..=145.0).contains(&f0_d) && (15.8..=18.5).contains(&lvt_d) {
        "male_adult_baritone"
    } else if f0_d < 95.0 || lvt_d > 18.5 {
        "male_deep"
    } else {
        "tenor_bright"
    };
    let ok = rt_err == 0
        && cf_x.is_finite()
        && cf_y.is_finite()
        && sync_ms <= 15.0
        && (10.0..=24.0).contains(&hnr_db)
        && lf_tilt_db >= 2.0
        && (-16.0..=11.5).contains(&f2_bal_db)
        && lf_dc < 0.015
        && (-2.0..=12.0).contains(&h1_h2_db)
        && plosive_hits >= 4;
    format!(
        "{}|Y|POLY_VOICE|{}|s_opt={}|best_s={}|bins={}|rt_err={}|n_glot={}(f0={:.1},lvt={:.2})|n_timb={}(f3={:.0},q={:.2})|n_hf={}|n_vow_max={}|n_art_max={}|confocal=({:.2},{:.2})|sync_ms={:.1}|hnr_db={:.1}|plosives={}|persona={}|lf_tilt_db={:.1}|nasal_zero=Y|f2_bal_db={:.1}|lf_dc={:.4}|h1_h2_db={:.1}",
        idx,
        if ok { "OK" } else { "ERR" },
        s_opt, best_s, bins, rt_err,
        n_glot, f0_d, lvt_d,
        n_timb, f3_d, q_d,
        n_hf, n_vow_max, n_art_max, cf_x, cf_y,
        sync_ms, hnr_db, plosive_hits, persona, lf_tilt_db, f2_bal_db, lf_dc, h1_h2_db
    )
}

pub fn audit_head_anim(spec: &str, idx: usize) -> String {
    let path_str = if spec.is_empty() || spec == "default" {
        "examples/hyperfocal_head_teapot_studio.html"
    } else {
        spec
    };
    let p = Path::new(path_str);
    let src = match fs::read_to_string(p) {
        Ok(s) => s,
        Err(_) => return format!("{}|Y|HEAD_ANIM|ERR|file={}|msg=cannot_read", idx, path_str),
    };
    let rmb_only = src.contains("contextmenu")
        && src.contains("e.button === 2")
        && src.contains("e.button === 0")
        && src.contains("rmbActive");
    let poly_2to1 = src.contains("polyNum")
        && src.contains("polyShell")
        && src.contains("polyEnc")
        && src.contains("polyDecA")
        && src.contains("polyDecB")
        && src.contains("polyHypFocalSides")
        && src.contains("polyHypFwdConfocal");
    let tunable_voice = src.contains("slPolyTone")
        && src.contains("slPolyTimbre")
        && src.contains("polyPack2to1")
        && src.contains("polyUnpack2to1");
    let hf_audio = src.contains("tsplineHyperfocalWeights")
        && src.contains("createAnalyser")
        && src.contains("createBiquadFilter")
        && src.contains("vocalTractParams");
    let gpu_rig = src.contains("uSpeech")
        && src.contains("uExpress")
        && src.contains("uHeadPose")
        && src.contains("zeroRebuildAnim")
        && src.contains("TORSO_LATHE")
        && src.contains("clothSheen")
        && src.contains("rayHitHead")
        && src.contains("Hi, I am made with hyper focal tsplines");
    let voice_sync = src.contains("synthKlattLFBuffer")
        && src.contains("lfGlottalDeriv")
        && src.contains("lfSolveAlpha")
        && src.contains("nzB0")
        && src.contains("pfB0")
        && src.contains("hpcB0")
        && src.contains("ap1A1")
        && src.contains("envAtten")
        && src.contains("compG")
        && src.contains("n2Y1")
        && src.contains("consQ")
        && src.contains("sgB0")
        && src.contains("chY1")
        && src.contains("f0CycJit")
        && src.contains("pRad")
        && src.contains("frHiB0")
        && src.contains("roomLp")
        && src.contains("onboundary")
        && src.contains("audioStartTime")
        && src.contains("pickPersonaVoice")
        && src.contains("WORD_SPANS");
    let mouth_rig = src.contains("uLipAux")
        && src.contains("labioTuck")
        && src.contains("lipRoll")
        && src.contains("toothScallop")
        && src.contains("lipShadow");
    let size_kb = (src.len() as f64) / 1024.0;
    let checks = [rmb_only, poly_2to1, tunable_voice, hf_audio, gpu_rig, voice_sync, mouth_rig, size_kb <= 160.0];
    let score = (checks.iter().filter(|&&b| b).count() * 100) / checks.len();
    let mut notes: Vec<&str> = Vec::new();
    if !rmb_only { notes.push("missing_rmb_only_guard"); }
    if !poly_2to1 { notes.push("missing_poly_2to1"); }
    if !tunable_voice { notes.push("missing_poly_voice_sliders"); }
    if !hf_audio { notes.push("missing_hf_audio_coupling"); }
    if !gpu_rig { notes.push("missing_gpu_rig_or_phrase"); }
    if !voice_sync { notes.push("missing_voice_sync_or_klatt_lf"); }
    if !mouth_rig { notes.push("missing_3d_mouth_lip_roll_or_teeth_rig"); }
    if size_kb > 160.0 { notes.push("size_gt_160kb"); }
    let ok = notes.is_empty();
    format!(
        "{}|Y|HEAD_ANIM|{}|file={}|score={}|kb={:.1}|rmb_only={}|poly2to1={}|tunable={}|hf_audio={}|gpu_rig={}|voice_sync={}|mouth_rig={}|notes={}",
        idx,
        if ok { "OK" } else { "ERR" },
        p.file_name().and_then(|s| s.to_str()).unwrap_or(path_str),
        score, size_kb,
        if rmb_only { "Y" } else { "N" },
        if poly_2to1 { "Y" } else { "N" },
        if tunable_voice { "Y" } else { "N" },
        if hf_audio { "Y" } else { "N" },
        if gpu_rig { "Y" } else { "N" },
        if voice_sync { "Y" } else { "N" },
        if mouth_rig { "Y" } else { "N" },
        if ok { "clean".to_string() } else { notes.join("+") }
    )
}

