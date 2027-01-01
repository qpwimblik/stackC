//! Multi-Subsystem Optimization Planner & Research Engine (`U:` opcode backend).
//! Unifies cross-repo scanning (`engine`, `particulate`, `compiler`, `sae`,
//! `sc_scenes`, `html`, `math_solvers`, `knowledge`), coupling graph blast-radius
//! & wave scheduling, ROI-ranked optimization planning, multi-axis Pareto sweeps,
//! and snapshot regression diffs.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use stackc::compiler_facade::altbt_swar::frustum_cull_spheres_64;
use stackc::compiler_facade::components::merge_programs;
use stackc::compiler_facade::graph_opt::{analyze_program_graphs, analyze_program_hyperbolic_focal};
use stackc::compiler_facade::optimizer::optimize_program;
use stackc::compiler_facade::parser::{parse_library_or_unit_source, parse_source};
use stackc::compiler_facade::verifier::verify_program_with_sae;
use stackc::engine_facade::ecstatica_engine::{
    add3, mul3, norm3, sub3, CpuEcstaticaRenderer, ParallelPool, SendSlicePtr, TileGrid,
};
use stackc::engine_facade::ecstatica_models::{ModelKind, ModelSceneState};
use stackc::engine_facade::hf_particulate::{
    bench_strands_vs_naive_pbd, eval_particulate_fiber_grain, eval_particulate_grain,
    FieldController, FieldControllerKind, HfParticulateField,
};
use stackc::engine_facade::hyperfocal::{pn_pack_2to1, pn_unpack_2to1};
use stackc::engine_facade::solis_world::{GameState, InputState};
use stackc::sae;

#[derive(Clone, Debug)]
pub struct ScFileMetrics {
    pub fname: String,
    pub path: String,
    pub is_game: bool,
    pub ok: bool,
    pub err_cnt: usize,
    pub warn_cnt: usize,
    pub locks: usize,
    pub warp_eff: f64,
    pub hotspot_fn: String,
    pub hotspot_vars: usize,
    pub hotspot_edges: usize,
    pub fold: usize,
    pub fma: usize,
    pub str_red: usize,
    pub dse: usize,
    pub dse_eliminated: usize,
    pub inl: usize,
    pub sw: usize,
    pub tco: usize,
    pub sat_pruned: usize,
    pub icache_gain_pct: f64,
    pub bank_eff: f64,
    pub saved_call_b: usize,
    pub mem_peak: usize,
    pub mem_cap: usize,
    pub cache_peak: usize,
    pub cache_cap: usize,
    pub has_hfpart: bool,
    pub is_hf_scene: bool,
    pub has_fiber: bool,
    pub has_camctrl: bool,
    pub ms: f64,
    pub err_msg: Option<String>,
}

#[derive(Clone, Debug)]
pub struct HtmlAuditOne {
    pub fname: String,
    pub path: String,
    pub kb: f64,
    pub score: usize,
    pub offline: bool,
    pub size_ok: bool,
    pub fallback: bool,
    pub inputs: bool,
    pub a11y: bool,
    pub perf: bool,
    pub fidelity: bool,
    pub syntax: bool,
    pub notes: String,
}

#[derive(Clone, Debug)]
pub struct SaeBundleMetrics {
    pub fname: String,
    pub path: String,
    pub is_game: bool,
    pub valid: bool,
    pub has_rans: bool,
    pub raw_bytes: usize,
    pub stored_bytes: usize,
    pub ratio: f64,
    pub sha256: String,
}

#[derive(Clone, Debug)]
pub struct DupGroup {
    pub sha256: String,
    pub files: Vec<String>,
    pub unit_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct SaeScanSummary {
    pub sae_ok: usize,
    pub sae_tot: usize,
    pub sai_ok: usize,
    pub sai_tot: usize,
    pub stray_exe_pdb: usize,
    pub total_raw_bytes: usize,
    pub total_stored_bytes: usize,
    pub avg_ratio: f64,
    pub rans_count: usize,
    pub non_rans_bundles: Vec<String>,
    pub non_rans_stored_bytes: usize,
    pub dup_sha256_groups: Vec<DupGroup>,
    pub dup_reclaim_bytes: usize,
    pub bundles: Vec<SaeBundleMetrics>,
}

#[derive(Clone, Debug)]
pub struct SubsystemStatus {
    pub id: String,
    pub health: usize,
    pub status: String,
    pub headline: String,
    pub headroom: String,
    pub ms: f64,
}

#[derive(Clone, Debug)]
pub struct MsopSnapshot {
    pub mode: String,
    pub overall_health: usize,
    pub scan_ms: f64,
    pub subsystems: Vec<SubsystemStatus>,
    pub metrics: BTreeMap<String, f64>,
    pub tags: BTreeMap<String, String>,
}

pub use crate::msop_graph::*;

#[derive(Clone, Debug)]
pub struct PlanItem {
    pub rank: usize,
    pub id: String,
    pub wave: usize,
    pub subsystem: String,
    pub roi: f64,
    pub impact: f64,
    pub effort: f64,
    pub urgency: f64,
    pub confidence: f64,
    pub blast_radius: usize,
    pub files: String,
    pub gain: String,
    pub oracle: String,
    pub test_filter: String,
    pub guard: String,
}

fn escape_inline_str(s: &str) -> String {
    s.replace('\r', "").replace('\n', "\\n").replace('|', "\\p")
}

pub fn extract_json_str_field(json: &str, key: &str) -> String {
    let needle = format!("\"{}\":\"", key);
    let Some(pos) = json.find(&needle) else { return String::new(); };
    let rest = &json[pos + needle.len()..];
    let mut out = String::new();
    let mut esc = false;
    for ch in rest.chars() {
        if esc {
            out.push(ch);
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '"' {
            break;
        } else {
            out.push(ch);
        }
    }
    out
}

pub fn extract_json_val_field(json: &str, key: &str) -> String {
    let needle = format!("\"{}\":", key);
    let Some(pos) = json.find(&needle) else { return String::new(); };
    let rest = &json[pos + needle.len()..];
    rest.trim_start()
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '.' || *c == '-')
        .collect()
}

/// Single-pass parallel `.sc` audit collecting parser, verifier, optimizer, graph, and budget metrics.
pub fn collect_sc_cache(pool: &ParallelPool) -> (Vec<ScFileMetrics>, usize) {
    collect_sc_cache_for_dirs(pool, &["games", "examples", "selfhost"])
}

fn resolve_msop_workspace_root() -> PathBuf {
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = cwd.as_path();
        for _ in 0..=4 {
            if cur.join("stdlib").is_dir() && cur.join("games").is_dir() {
                return cur.to_path_buf();
            }
            let Some(parent) = cur.parent() else { break };
            cur = parent;
        }
    }
    PathBuf::from(".")
}

pub fn collect_sc_cache_for_dirs(pool: &ParallelPool, dirs: &[&str]) -> (Vec<ScFileMetrics>, usize) {
    let ws = resolve_msop_workspace_root();
    let mut expected_neg = 0usize;
    let mut target_files: Vec<(bool, PathBuf)> = Vec::new();
    for d in dirs {
        let dir_path = if Path::new(d).is_dir() { PathBuf::from(d) } else { ws.join(d) };
        if let Ok(rd) = fs::read_dir(&dir_path) {
            let mut files: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("sc"))
                .collect();
            files.sort();
            let is_game = *d == "games";
            for fp in files {
                let fname = fp.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if fname == "06_compile_time_errors_demo.sc" {
                    expected_neg += 1;
                    continue;
                }
                target_files.push((is_game, fp));
            }
        }
    }
    let n = target_files.len();
    let mut slots: Vec<Option<ScFileMetrics>> = vec![None; n];
    let sp_ptr = SendSlicePtr::new(&mut slots);
    let tf_ref = &target_files;
    pool.par_for(n, 1, |s, e| {
        for i in s..e {
            let (is_game, ref fp) = tf_ref[i];
            let m = collect_one_sc(fp, is_game);
            unsafe {
                sp_ptr.write(i, Some(m));
            }
        }
    });
    let out = slots.into_iter().flatten().collect();
    (out, expected_neg)
}

fn collect_one_sc(p: &Path, is_game: bool) -> ScFileMetrics {
    let t0 = Instant::now();
    let path_str = p.display().to_string();
    let fname = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown.sc")
        .to_string();
    let make_err = |msg: String| ScFileMetrics {
        fname: fname.clone(),
        path: path_str.clone(),
        is_game,
        ok: false,
        err_cnt: 1,
        warn_cnt: 0,
        locks: 0,
        warp_eff: 0.0,
        hotspot_fn: String::new(),
        hotspot_vars: 0,
        hotspot_edges: 0,
        fold: 0,
        fma: 0,
        str_red: 0,
        dse: 0,
        dse_eliminated: 0,
        inl: 0,
        sw: 0,
        tco: 0,
        sat_pruned: 0,
        icache_gain_pct: 0.0,
        bank_eff: 0.0,
        saved_call_b: 0,
        mem_peak: 0,
        mem_cap: 0,
        cache_peak: 0,
        cache_cap: 0,
        has_hfpart: false,
        is_hf_scene: false,
        has_fiber: false,
        has_camctrl: false,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
        err_msg: Some(msg),
    };
    let src = match fs::read_to_string(p) {
        Ok(s) => s,
        Err(_) => return make_err(format!("cannot_read:{}", path_str)),
    };
    let prog = match parse_source(&src) {
        Ok(pr) => pr,
        Err(e) => return make_err(format!("{}:E_SYNTAX@L{}", fname, e.line)),
    };
    let merged = match merge_programs(vec![(path_str.clone(), prog)]) {
        Ok(m) => m,
        Err(e) => return make_err(format!("{}:link:{}", fname, escape_inline_str(&e))),
    };
    let force_sae = merged.sandbox.offline || merged.sandbox.strict_files;
    let mut rep = verify_program_with_sae(&merged, p.parent(), force_sae);
    let (opt, stats) = optimize_program(&merged);
    rep.apply_opt_stats(&stats);
    let hr = analyze_program_hyperbolic_focal(&opt);
    let gr = analyze_program_graphs(&opt);
    let err_cnt = rep.diagnostics.iter().filter(|d| d.lvl == "err").count();
    let warn_cnt = rep.diagnostics.len().saturating_sub(err_cnt);
    let has_hfpart = src.contains("tspline_hyperfocal_field_controller_")
        && src.contains("tspline_hyperfocal_field_blend_controllers")
        && src.contains("tspline_hyperfocal_particulate_density")
        && src.contains("tspline_hyperfocal_particle_advect_rk2");
    let is_hf_scene = is_game
        || src.contains("std/hyperfocal")
        || src.contains("tspline_hyperfocal_")
        || src.contains("hf_fiber_");
    let has_fiber = src.contains("std/fiber") || src.contains("hf_fiber_");
    let has_camctrl = src.contains("cam_basis_right")
        || src.contains("clamp_cam_")
        || src.contains("resolve_cam_clip")
        || src.contains("cam_relative_move_xz")
        || src.contains("orbit_cam_pos");
    ScFileMetrics {
        fname,
        path: path_str,
        is_game,
        ok: rep.ok && err_cnt == 0,
        err_cnt,
        warn_cnt,
        locks: rep.locks,
        warp_eff: rep.warp_eff,
        hotspot_fn: gr.hotspot_fn,
        hotspot_vars: gr.hotspot_vars,
        hotspot_edges: gr.hotspot_edges,
        fold: stats.folded_exprs,
        fma: stats.fma_fused,
        str_red: stats.strength_reduced,
        dse: stats.dse_eliminated,
        dse_eliminated: stats.dse_eliminated,
        inl: rep.opt_inlined,
        sw: rep.opt_switches,
        tco: rep.opt_tco,
        sat_pruned: stats.sat_pruned,
        icache_gain_pct: hr.icache_gain_pct,
        bank_eff: gr.bank_eff,
        saved_call_b: rep.saved_call_b,
        mem_peak: rep.mem_peak,
        mem_cap: rep.mem_cap,
        cache_peak: rep.cache_peak,
        cache_cap: rep.cache_cap,
        has_hfpart,
        is_hf_scene,
        has_fiber,
        has_camctrl,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
        err_msg: None,
    }
}

/// Audits a single standalone offline HTML file cleanly.
pub fn audit_html_file(p: &Path) -> Result<HtmlAuditOne, String> {
    let src = fs::read_to_string(p).map_err(|_| p.display().to_string())?;
    let fname = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown.html")
        .to_string();
    let is_math_app = fname == "math_calculators_suite.html" || fname == "big_calc_pro.html";
    let is_solver_puzzle = fname == "hypersat_3sat_solver.html"
        || fname == "chromatix_3color_nonplanar.html"
        || fname == "sudoku_bs9_hyper.html"
        || fname == "sudoku_bs9_omega.html";
    let is_2d_canvas_app = fname == "fractal_geometries_2d.html";
    let kb = (src.len() as f64) / 1024.0;
    let offline = !src.contains("http://")
        && !src.contains("https://")
        && !src.contains("fetch(")
        && !src.contains("url(http");
    let size_ok = kb <= 160.0 && !src.is_empty();
    let fallback = if is_math_app || is_solver_puzzle {
        src.contains("getContext(\"2d\")")
            || src.contains("getContext('2d')")
            || src.contains("role=\"grid\"")
    } else {
        (src.contains("webgl2") || src.contains("webgl"))
            && src.contains("webglcontextlost")
            && (src.contains("Canvas2DRenderer")
                || src.contains("getContext('2d')")
                || src.contains("getContext(\"2d\")"))
    };
    let inputs = if is_math_app {
        src.contains("addEventListener")
            && (src.contains("keydown") || src.contains("click") || src.contains("mouseup"))
    } else if is_solver_puzzle || is_2d_canvas_app {
        src.contains("keydown")
            && (src.contains("mousedown") || src.contains("pointerdown") || src.contains("click"))
            && src.contains("visibilitychange")
            && src.contains("blur")
    } else {
        src.contains("keydown")
            && src.contains("keyup")
            && src.contains("getGamepads")
            && (src.contains("touch") || src.contains("pointerdown"))
            && src.contains("visibilitychange")
            && src.contains("blur")
    };
    let a11y = if is_math_app {
        src.contains("<!DOCTYPE html>")
            && src.contains("lang=")
            && src.contains("viewport")
            && src.contains("try")
            && (src.contains("aria-label") || src.contains("<label"))
    } else if is_solver_puzzle || is_2d_canvas_app {
        src.contains("<!DOCTYPE html>")
            && src.contains("lang=")
            && src.contains("viewport")
            && (src.contains("aria-label") || src.contains("<label"))
            && src.contains("localStorage")
            && src.contains("try")
    } else {
        src.contains("<!DOCTYPE html>")
            && src.contains("lang=")
            && src.contains("viewport")
            && src.contains("aria-label")
            && src.contains("localStorage")
            && src.contains("try")
    };
    let perf = if is_math_app {
        src.contains("performance.now") && src.contains("BigInt")
    } else if is_solver_puzzle {
        src.contains("performance.now") && src.contains("devicePixelRatio")
    } else {
        src.contains("requestAnimationFrame")
            && src.contains("devicePixelRatio")
            && (src.contains("resScale") || src.contains("clamp(") || src.contains("Math.min("))
    };
    let fidelity = if is_math_app {
        src.contains("poly4ChebEnc16Big")
            && src.contains("poly4SnakeEnc16Big")
            && src.contains("poly4ConflictMask16Big")
            && src.contains("poly4Fuse16Big")
    } else if fname == "hypersat_3sat_solver.html" {
        src.contains("createSolverCore") && src.contains("solveFormula") && src.contains("chromasat")
    } else if fname == "chromatix_3color_nonplanar.html" {
        src.contains("runChromatixOmega") && src.contains("runClassicDsatur") && src.contains("Edge")
    } else if fname == "sudoku_bs9_hyper.html" || fname == "sudoku_bs9_omega.html" {
        (src.contains("bs9Assign") || src.contains("solveBs9Omega"))
            && src.contains("validateSudokuSolution")
            && src.contains("81")
    } else if fname == "tracer_2035.html" {
        src.contains("tsplineHyperfocalWeights")
            && src.contains("Solstice Home-Canyon")
            && src.contains("Quantum Fold Rift")
            && src.contains("Tux-35")
            && src.contains("AudioContext")
            && src.contains("__TRACER2035_AUDIT__")
    } else if src.contains("__HF_DEMO_AUDIT__") {
        src.contains("tsplineHyperfocalWeights")
            && src.contains("AudioContext")
            && src.contains("createAnalyser")
            && src.contains("pointermove")
            && src.contains("URL.createObjectURL")
    } else if src.contains("__HF_JOIN_AUDIT__") {
        src.contains("tsplineHyperfocalWeights")
            && src.contains("webgl2")
            && src.contains("Canvas2DRenderer")
            && src.contains("hfCollarBlend")
            && src.contains("projectToHostSurface")
            && src.contains("bishopTransport")
            && src.contains("weldSeamNormal")
            && src.contains("curvRoughAA")
            && src.contains("seamFilletAO")
            && src.contains("buildFragmentShell")
            && src.contains("stepSheetDynamics")
            && src.contains("evalHyperFocalWave")
            && src.contains("Tail-Body")
            && src.contains("Zebra")
    } else if src.contains("__HF_STUDIO_AUDIT__") {
        src.contains("tsplineHyperfocalWeights")
            && src.contains("webgl2")
            && src.contains("Canvas2DRenderer")
            && src.contains("pointermove")
            && src.contains("Head")
            && src.contains("Teapot")
            && src.contains("uSpeech")
            && src.contains("uHeadPose")
            && src.contains("AudioContext")
            && src.contains("Hi, I am made with hyper focal tsplines")
            && src.contains("polyEnc")
            && src.contains("polyDecA")
            && src.contains("polyDecB")
            && src.contains("polyHypFwdConfocal")
            && src.contains("contextmenu")
            && src.contains("button === 2")
            && src.contains("createAnalyser")
            && src.contains("synthKlattLFBuffer")
            && src.contains("onboundary")
            && src.contains("pickPersonaVoice")
    } else {
        src.contains("tsplineHyperfocalWeights") || src.contains("<canvas")
    };
    let syntax = src.matches("<script").count() == src.matches("</script>").count()
        && src.matches("<style").count() == src.matches("</style>").count()
        && !src.contains("document.write")
        && !src.contains("eval(");

    let checks = [offline, size_ok, fallback, inputs, a11y, perf, fidelity, syntax];
    let passed = checks.iter().filter(|&&b| b).count();
    let score = (passed * 100) / checks.len();
    let mut issues: Vec<&str> = Vec::new();
    if !offline { issues.push("external_url"); }
    if !size_ok { issues.push("size_gt_160kb"); }
    if !fallback { issues.push("no_webgl_or_2d_fallback"); }
    if !inputs { issues.push("missing_input_or_blur_guard"); }
    if !a11y { issues.push("missing_a11y_or_safe_storage"); }
    if !perf { issues.push("missing_raf_or_dpr"); }
    if !fidelity { issues.push("missing_game_parity"); }
    if !syntax { issues.push("html_balance_or_eval"); }
    let notes = if issues.is_empty() {
        "clean".to_string()
    } else {
        issues.join("+")
    };
    Ok(HtmlAuditOne {
        fname,
        path: p.display().to_string(),
        kb,
        score,
        offline,
        size_ok,
        fallback,
        inputs,
        a11y,
        perf,
        fidelity,
        syntax,
        notes,
    })
}

pub fn audit_html_scope(pool: &ParallelPool, target: &str) -> Vec<HtmlAuditOne> {
    let ws = resolve_msop_workspace_root();
    let dirs: &[&str] = match target {
        "games" => &["games"],
        "examples" => &["examples"],
        _ => &["games", "examples"],
    };
    let mut paths: Vec<PathBuf> = Vec::new();
    for d in dirs {
        let dir_path = if Path::new(d).is_dir() { PathBuf::from(d) } else { ws.join(d) };
        if let Ok(rd) = fs::read_dir(&dir_path) {
            let mut sub: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("html"))
                        .unwrap_or(false)
                })
                .collect();
            sub.sort();
            paths.extend(sub);
        }
    }
    let n = paths.len();
    let mut slots: Vec<Option<HtmlAuditOne>> = vec![None; n];
    let sp_ptr = SendSlicePtr::new(&mut slots);
    let p_ref = &paths;
    pool.par_for(n, 1, |s, e| {
        for i in s..e {
            if let Ok(item) = audit_html_file(&p_ref[i]) {
                unsafe {
                    sp_ptr.write(i, Some(item));
                }
            }
        }
    });
    slots.into_iter().flatten().collect()
}

pub fn scan_sae_bundles(pool: &ParallelPool, full_verify: bool) -> SaeScanSummary {
    let ws = resolve_msop_workspace_root();
    let mut all_paths: Vec<(bool, PathBuf)> = Vec::new();
    for d in ["games", "examples"] {
        let dir_path = if Path::new(d).is_dir() { PathBuf::from(d) } else { ws.join(d) };
        if let Ok(rd) = fs::read_dir(&dir_path) {
            let mut sub: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            sub.sort();
            for p in sub {
                all_paths.push((d == "games", p));
            }
        }
    }
    #[derive(Clone)]
    enum Entry {
        Skip,
        Stray,
        Sae(SaeBundleMetrics),
        Sai(bool),
    }
    let n = all_paths.len();
    let mut slots: Vec<Entry> = vec![Entry::Skip; n];
    let sp_ptr = SendSlicePtr::new(&mut slots);
    let ap_ref = &all_paths;
    pool.par_for(n, 1, |s, e| {
        for i in s..e {
            let (is_game, ref p) = ap_ref[i];
            let Some(ext) = p.extension().and_then(|x| x.to_str()) else { continue; };
            let ext_l = ext.to_ascii_lowercase();
            let p_str = p.to_string_lossy().to_string();
            let fname = p
                .file_name()
                .and_then(|x| x.to_str())
                .unwrap_or(&p_str)
                .to_string();
            let res = if ext_l == "sae" {
                let info = sae::sc_sae_inspect(&p_str);
                let valid = info.contains("\"valid\":true")
                    && (!full_verify
                        || (info.contains("\"offline\":true")
                            && info.contains("\"strict_files\":true")));
                let has_rans = extract_json_val_field(&info, "has_rans") == "true";
                let raw_bytes = extract_json_val_field(&info, "raw_bytes")
                    .parse::<usize>()
                    .unwrap_or(0);
                let stored_bytes = extract_json_val_field(&info, "stored_bytes")
                    .parse::<usize>()
                    .unwrap_or(0);
                let ratio = extract_json_val_field(&info, "ratio")
                    .parse::<f64>()
                    .unwrap_or(1.0);
                let sha256 = extract_json_str_field(&info, "sha256");
                Entry::Sae(SaeBundleMetrics {
                    fname,
                    path: p_str,
                    is_game,
                    valid,
                    has_rans,
                    raw_bytes,
                    stored_bytes,
                    ratio,
                    sha256,
                })
            } else if ext_l == "sai" {
                let info = sae::sc_sae_inspect_sai(&p_str);
                Entry::Sai(info.contains("\"valid\":true"))
            } else if ext_l == "exe" || ext_l == "pdb" {
                Entry::Stray
            } else {
                Entry::Skip
            };
            unsafe {
                sp_ptr.write(i, res);
            }
        }
    });

    let mut sae_ok = 0usize;
    let mut sae_tot = 0usize;
    let mut sai_ok = 0usize;
    let mut sai_tot = 0usize;
    let mut stray_exe_pdb = 0usize;
    let mut total_raw_bytes = 0usize;
    let mut total_stored_bytes = 0usize;
    let mut ratio_sum = 0.0f64;
    let mut ratio_cnt = 0usize;
    let mut rans_count = 0usize;
    let mut non_rans_bundles = Vec::new();
    let mut non_rans_stored_bytes = 0usize;
    let mut bundles = Vec::new();
    let mut by_sha: BTreeMap<String, Vec<(String, usize)>> = BTreeMap::new();

    for e in slots {
        match e {
            Entry::Skip => {}
            Entry::Stray => stray_exe_pdb += 1,
            Entry::Sai(v) => {
                sai_tot += 1;
                if v {
                    sai_ok += 1;
                }
            }
            Entry::Sae(b) => {
                sae_tot += 1;
                if b.valid {
                    sae_ok += 1;
                    ratio_sum += b.ratio;
                    ratio_cnt += 1;
                }
                total_raw_bytes += b.raw_bytes;
                total_stored_bytes += b.stored_bytes;
                if b.has_rans {
                    rans_count += 1;
                } else {
                    non_rans_bundles.push(b.fname.clone());
                    non_rans_stored_bytes += b.stored_bytes;
                }
                if !b.sha256.is_empty() {
                    by_sha
                        .entry(b.sha256.clone())
                        .or_default()
                        .push((b.fname.clone(), b.stored_bytes));
                }
                bundles.push(b);
            }
        }
    }

    let mut dup_sha256_groups = Vec::new();
    let mut dup_reclaim_bytes = 0usize;
    for (sha, items) in by_sha {
        if items.len() > 1 {
            let unit_bytes = items[0].1;
            dup_reclaim_bytes += unit_bytes * (items.len() - 1);
            let files = items.into_iter().map(|(f, _)| f).collect();
            dup_sha256_groups.push(DupGroup {
                sha256: sha,
                files,
                unit_bytes,
            });
        }
    }

    let avg_ratio = if ratio_cnt > 0 {
        ratio_sum / (ratio_cnt as f64)
    } else {
        0.0
    };
    SaeScanSummary {
        sae_ok,
        sae_tot,
        sai_ok,
        sai_tot,
        stray_exe_pdb,
        total_raw_bytes,
        total_stored_bytes,
        avg_ratio,
        rans_count,
        non_rans_bundles,
        non_rans_stored_bytes,
        dup_sha256_groups,
        dup_reclaim_bytes,
        bundles,
    }
}

pub fn eval_fiber_anisotropy_point(ecc: f64, focus: f64) -> (f64, f32, f32) {
    let ctrls = [
        FieldController {
            pos: [0.0, 0.25, 0.0],
            dir: [0.25, -0.92, 0.28],
            radius: 2.8,
            strength: 3.4,
            freq: 1.4,
            density_emit: 1.0,
            ecc: ecc as f32,
            focus: focus as f32,
            kind: FieldControllerKind::HairComb,
        },
        FieldController {
            pos: [0.0, -0.15, 0.0],
            dir: [0.15, -0.82, 0.55],
            radius: 2.6,
            strength: 2.6,
            freq: 1.3,
            density_emit: 0.9,
            ecc: ecc as f32,
            focus: focus as f32,
            kind: FieldControllerKind::FurGroom,
        },
        FieldController {
            pos: [0.45, 0.15, -0.35],
            dir: [0.10, -0.95, 0.25],
            radius: 2.4,
            strength: 2.2,
            freq: 1.1,
            density_emit: 0.85,
            ecc: ecc as f32,
            focus: focus as f32,
            kind: FieldControllerKind::StrandCurl,
        },
    ];
    let mut field = HfParticulateField::new(
        [0.0, 0.0, 0.0],
        [3.5, 3.5, 3.5],
        10,
        8,
        10,
        ecc as f32,
        focus as f32,
    );
    let _ = field.update_from_controllers(&ctrls, 0.35, 8, 0.12);
    let probe_p = [0.45_f32, 0.35, 0.25];
    let (fs, _) = field.sample_fiber_field(probe_p, 0.35, 4.0);
    let up = if fs.tangent[1].abs() < 0.85 {
        [0.0_f32, 1.0, 0.0]
    } else {
        [1.0_f32, 0.0, 0.0]
    };
    let b1 = norm3([
        up[1] * fs.tangent[2] - up[2] * fs.tangent[1],
        up[2] * fs.tangent[0] - up[0] * fs.tangent[2],
        up[0] * fs.tangent[1] - up[1] * fs.tangent[0],
    ]);
    let h = 0.025_f32;
    let mut d_par = 0.0_f32;
    let mut d_perp = 0.0_f32;
    for si in 0..8 {
        let sp = [
            0.22 + (si as f32) * 0.07,
            0.30 - (si as f32) * 0.05,
            0.18 + (si as f32) * 0.04,
        ];
        let g_pa_p = eval_particulate_fiber_grain(
            add3(sp, mul3(fs.tangent, h)),
            fs.tangent,
            0.95,
            0.95,
            0.0,
            ecc as f32,
            focus as f32,
            6.0,
        )
        .grain;
        let g_pa_m = eval_particulate_fiber_grain(
            sub3(sp, mul3(fs.tangent, h)),
            fs.tangent,
            0.95,
            0.95,
            0.0,
            ecc as f32,
            focus as f32,
            6.0,
        )
        .grain;
        let g_pe_p = eval_particulate_fiber_grain(
            add3(sp, mul3(b1, h)),
            fs.tangent,
            0.95,
            0.95,
            0.0,
            ecc as f32,
            focus as f32,
            6.0,
        )
        .grain;
        let g_pe_m = eval_particulate_fiber_grain(
            sub3(sp, mul3(b1, h)),
            fs.tangent,
            0.95,
            0.95,
            0.0,
            ecc as f32,
            focus as f32,
            6.0,
        )
        .grain;
        d_par += (g_pa_p - g_pa_m).abs();
        d_perp += (g_pe_p - g_pe_m).abs();
    }
    let aniso = (d_perp as f64) / (d_par.max(1e-5) as f64);
    (aniso, fs.lineiness, eval_particulate_grain(probe_p, [0.0, 1.0, 0.0], 0.95, 0.35, ecc as f32, focus as f32))
}

fn want_sub(filter: Option<&[String]>, name: &str) -> bool {
    match filter {
        None => true,
        Some(list) if list.is_empty() => true,
        Some(list) => list.iter().any(|s| s.eq_ignore_ascii_case(name)),
    }
}

fn scan_engine_subsystem(
    pool: &ParallelPool,
    fast: bool,
    metrics: &mut BTreeMap<String, f64>,
    subsystems: &mut Vec<SubsystemStatus>,
) {
    let t0 = Instant::now();
    let (w, h) = if fast { (640, 360) } else { (1280, 720) };
    let mut game = GameState::new(0, 0);
    game.step(0.016, InputState::default());
    let cam = game.camera_frame(w, h);
    let rp = game.render_params(&cam);
    let mut r_g = CpuEcstaticaRenderer::new(w, h);
    let mut g_g = TileGrid::new(w, h);
    g_g.set_volumes(&game.exhaust_plumes, &game.vol_particulates);
    g_g.set_lanterns(&game.lanterns);
    let _ = r_g.render_parallel_with_tsplines(pool, &cam, &game.tsplines, &game.track, &mut g_g, &rp, &game.lanterns, None);
    let st_g = r_g.render_parallel_with_tsplines(pool, &cam, &game.tsplines, &game.track, &mut g_g, &rp, &game.lanterns, None);
    let solis_ms = st_g.total_ms as f64;
    let solis_max_tile = st_g.max_tile_ms as f64;
    let cull_save = g_g.stats.cull_save_pct as f64;

    let mut r_m = CpuEcstaticaRenderer::new(w, h);
    let mut g_m = TileGrid::new(w, h);
    let mut mst = ModelSceneState::new(0, 0);
    let mut sum_m = 0.0f64;
    let mut max_m_tile = 0.0f64;
    for mi in 0..3 {
        mst.switch_model(ModelKind::from_index(mi));
        mst.time = 0.05;
        mst.step(0.0);
        let mc = mst.camera_frame(w, h);
        let mrp = mst.render_params(&mc);
        g_m.set_volumes(&mst.plumes, &mst.motes);
        let _ = r_m.render_parallel_with_tsplines(
            pool, &mc, &mst.tsplines, &mst.track, &mut g_m, &mrp, &mst.lanterns, None,
        );
        let n_timed = if fast { 3usize } else { 2usize };
        let mut best_ms = f64::MAX;
        let mut best_mt = f64::MAX;
        for _ in 0..n_timed {
            let st_m = r_m.render_parallel_with_tsplines(
                pool, &mc, &mst.tsplines, &mst.track, &mut g_m, &mrp, &mst.lanterns, None,
            );
            best_ms = best_ms.min(st_m.total_ms as f64);
            best_mt = best_mt.min(r_m.last_tspline_stats.max_tile_ms);
        }
        sum_m += best_ms;
        if best_mt > max_m_tile {
            max_m_tile = best_mt;
        }
    }
    let models_avg_ms = sum_m / 3.0;
    let budget_ok = solis_ms <= if fast { 16.6 } else { 24.0 } && models_avg_ms <= if fast { 24.0 } else { 48.0 };
    let health = if budget_ok && solis_max_tile <= 3.5 && max_m_tile <= 4.0 {
        if !fast && (models_avg_ms > 28.0 || max_m_tile > 2.5) { 88 } else { 96 }
    } else {
        78
    };
    metrics.insert("engine.solis_ms".into(), solis_ms);
    metrics.insert("engine.solis_max_tile_ms".into(), solis_max_tile);
    metrics.insert("engine.models_avg_ms".into(), models_avg_ms);
    metrics.insert("engine.models_max_tile_ms".into(), max_m_tile);
    metrics.insert("engine.cull_save_pct".into(), cull_save);
    subsystems.push(SubsystemStatus {
        id: "engine".into(),
        health,
        status: if health >= 90 { "OK" } else { "TUNE" }.into(),
        headline: format!("solis={:.1}ms,models={:.1}ms,max_tile={:.2}/{:.2}ms", solis_ms, models_avg_ms, solis_max_tile, max_m_tile),
        headroom: if models_avg_ms > 24.0 || max_m_tile > 2.0 { "simd_sdf_models_tile_tail".into() } else { "optimal".into() },
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    });
}

fn scan_math_solvers_subsystem(
    metrics: &mut BTreeMap<String, f64>,
    subsystems: &mut Vec<SubsystemStatus>,
) {
    let t0 = Instant::now();
    let hb = sae::sc_hyp_eval("bridge(4,-1.0,1.0,1.2,-0.6,0.4,0.8)");
    let hyp_ok = sae::sc_hyp_get(&hb, "ok") == "true";
    let g4 = sae::sc_graph_solve("preset=k4_bridge");
    let graph_ok = sae::sc_graph_get(&g4, "ok") == "true";
    let c3 = sae::sc_sat_via_color3("preset=rand150");
    let sat_ok = !c3.contains("err=");
    let planes = [
        [1.0_f32, 0.0, 0.0, 4.0],
        [-1.0, 0.0, 0.0, 4.0],
        [0.0, 1.0, 0.0, 4.0],
        [0.0, -1.0, 0.0, 4.0],
        [0.0, 0.0, 1.0, 4.0],
        [0.0, 0.0, -1.0, 4.0],
    ];
    let mut cx = [0.0_f32; 64];
    let mut cz = [0.0_f32; 64];
    cx[0] = 0.2;
    cx[63] = 25.0;
    cz[0] = 0.1;
    let bt = frustum_cull_spheres_64(&planes, &cx, &[0.0; 64], &cz, &[0.5; 64]);
    let bt_ok = (bt.pos & 1) != 0 && (bt.neg & (1u64 << 63)) != 0;
    let pn = pn_pack_2to1(6, 0.35, 0.65, 0.0, 1.0, 0.0, 1.0, 64);
    let (x_r, y_r, _, _) = pn_unpack_2to1(6, pn, 0.0, 1.0, 0.0, 1.0, 64);
    let pn_ok = (x_r - 0.35).abs() < 0.03 && (y_r - 0.65).abs() < 0.03;
    let passed = [hyp_ok, graph_ok, sat_ok, bt_ok, pn_ok]
        .iter()
        .filter(|&&b| b)
        .count();
    let health = (passed * 100) / 5;
    metrics.insert("math_solvers.passed".into(), passed as f64);
    subsystems.push(SubsystemStatus {
        id: "math_solvers".into(),
        health,
        status: if passed == 5 { "OK" } else { "ERR" }.into(),
        headline: format!("oracles={}/5(hyp={},d2c={},sat={},altbt={},poly={})", passed, hyp_ok, graph_ok, sat_ok, bt_ok, pn_ok),
        headroom: if passed == 5 { "optimal".into() } else { "solver_regression".into() },
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    });
}

fn scan_knowledge_subsystem(
    metrics: &mut BTreeMap<String, f64>,
    subsystems: &mut Vec<SubsystemStatus>,
) {
    let t0 = Instant::now();
    let ws = resolve_msop_workspace_root();
    let note_cnt = fs::read_to_string(ws.join("DYNAVEN_NEURAL_NOTES.txt"))
        .map(|s| s.lines().filter(|l| l.starts_with("N|")).count())
        .unwrap_or(0);
    let sclib_cnt = fs::read_dir(ws.join("stdlib"))
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("sclib"))
                .count()
        })
        .unwrap_or(0);
    let fiber_exports = fs::read_to_string(ws.join("stdlib/fiber.sclib"))
        .ok()
        .and_then(|s| parse_library_or_unit_source(&s, "fiber").ok())
        .map(|lib| lib.component_order.len())
        .unwrap_or(0);
    let ok = note_cnt >= 88 && sclib_cnt >= 9 && fiber_exports >= 8;
    let health = if ok { 100 } else { 75 };
    metrics.insert("knowledge.notes".into(), note_cnt as f64);
    metrics.insert("knowledge.sclibs".into(), sclib_cnt as f64);
    metrics.insert("knowledge.fiber_exports".into(), fiber_exports as f64);
    subsystems.push(SubsystemStatus {
        id: "knowledge".into(),
        health,
        status: if ok { "OK" } else { "WARN" }.into(),
        headline: format!("notes={},sclibs={},fiber_exports={}", note_cnt, sclib_cnt, fiber_exports),
        headroom: if ok { "optimal".into() } else { "sync_notes_or_sclib".into() },
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    });
}

pub fn run_msop_scan(
    pool: &ParallelPool,
    fast: bool,
    filter: Option<&[String]>,
    sc_cache: Option<&[ScFileMetrics]>,
) -> MsopSnapshot {
    let t_total = Instant::now();
    let owned_sc;
    let sc_list: &[ScFileMetrics] = if let Some(c) = sc_cache {
        c
    } else if want_sub(filter, "compiler")
        || want_sub(filter, "particulate")
        || want_sub(filter, "sc_scenes")
    {
        owned_sc = collect_sc_cache(pool).0;
        &owned_sc
    } else {
        owned_sc = Vec::new();
        &owned_sc
    };

    let mut subsystems = Vec::new();
    let mut metrics: BTreeMap<String, f64> = BTreeMap::new();
    let mut tags: BTreeMap<String, String> = BTreeMap::new();

    // 1. Engine probe
    if want_sub(filter, "engine") {
        scan_engine_subsystem(pool, fast, &mut metrics, &mut subsystems);
    }

    // 2. Particulate & Fiber probe
    if want_sub(filter, "particulate") {
        let t0 = Instant::now();
        let (aniso_a, lin_a, _) = eval_fiber_anisotropy_point(1.22, 1.55);
        let (aniso_b, _, _) = eval_fiber_anisotropy_point(1.35, 1.45);
        let n_strands = if fast { 1024 } else { 4096 };
        let sb = bench_strands_vs_naive_pbd(pool, n_strands, 8);
        let games_tot = sc_list.iter().filter(|m| m.is_game).count();
        let games_hfpart = sc_list.iter().filter(|m| m.is_game && m.has_hfpart).count();
        let all_tot = sc_list.len();
        let all_hfpart = sc_list.iter().filter(|m| m.has_hfpart).count();
        let hf_tot = sc_list.iter().filter(|m| m.is_hf_scene).count();
        let hf_cov = sc_list.iter().filter(|m| m.is_hf_scene && m.has_hfpart).count();
        let games_ok = games_tot == 0 || games_hfpart == games_tot;
        let health = if games_ok && sb.stable && aniso_a >= 7.5 && aniso_b >= 7.5 {
            if hf_cov < hf_tot { 92 } else { 98 }
        } else {
            72
        };
        metrics.insert("particulate.aniso_122".into(), aniso_a);
        metrics.insert("particulate.aniso_135".into(), aniso_b);
        metrics.insert("particulate.vs_pbd".into(), sb.accel_vs_pbd as f64);
        metrics.insert("particulate.lineiness".into(), lin_a as f64);
        metrics.insert("particulate.games_cov".into(), games_hfpart as f64);
        metrics.insert("particulate.all_cov".into(), all_hfpart as f64);
        metrics.insert("particulate.all_tot".into(), all_tot as f64);
        metrics.insert("particulate.hf_cov".into(), hf_cov as f64);
        metrics.insert("particulate.hf_tot".into(), hf_tot as f64);
        subsystems.push(SubsystemStatus {
            id: "particulate".into(),
            health,
            status: if games_ok && sb.stable { "OK" } else { "TUNE" }.into(),
            headline: format!("aniso=({:.2}x,{:.2}x),vs_pbd={:.2}x,games={}/{},hf3d={}/{},all={}/{}", aniso_a, aniso_b, sb.accel_vs_pbd, games_hfpart, games_tot, hf_cov, hf_tot, all_hfpart, all_tot),
            headroom: if hf_cov < hf_tot { "examples_hfpart_optional".into() } else { "optimal".into() },
            ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // 3. Compiler & Optimizer probe
    if want_sub(filter, "compiler") {
        let t0 = Instant::now();
        let tot = sc_list.len();
        let clean = sc_list.iter().filter(|m| m.ok).count();
        let t_fold: usize = sc_list.iter().map(|m| m.fold).sum();
        let t_fma: usize = sc_list.iter().map(|m| m.fma).sum();
        let t_str: usize = sc_list.iter().map(|m| m.str_red).sum();
        let t_dse: usize = sc_list.iter().map(|m| m.dse).sum();
        let t_inl: usize = sc_list.iter().map(|m| m.inl).sum();
        let t_sw: usize = sc_list.iter().map(|m| m.sw).sum();
        let t_sat: usize = sc_list.iter().map(|m| m.sat_pruned).sum();
        let t_sc: usize = sc_list.iter().map(|m| m.saved_call_b).sum();
        let mean_ic = if tot > 0 {
            sc_list.iter().map(|m| m.icache_gain_pct).sum::<f64>() / (tot as f64)
        } else {
            0.0
        };
        let zero_cache = sc_list.iter().filter(|m| m.cache_peak == 0 && m.is_game).count();
        let zero_inl_games = sc_list.iter().filter(|m| m.is_game && m.inl == 0).count();
        let health = if clean == tot && tot > 0 {
            if zero_inl_games > 0 || zero_cache > 0 { 91 } else { 98 }
        } else {
            60
        };
        metrics.insert("compiler.clean".into(), clean as f64);
        metrics.insert("compiler.total".into(), tot as f64);
        metrics.insert("compiler.fold".into(), t_fold as f64);
        metrics.insert("compiler.fma".into(), t_fma as f64);
        metrics.insert("compiler.str".into(), t_str as f64);
        metrics.insert("compiler.dse".into(), t_dse as f64);
        metrics.insert("compiler.inl".into(), t_inl as f64);
        metrics.insert("compiler.sw".into(), t_sw as f64);
        metrics.insert("compiler.sat_pruned".into(), t_sat as f64);
        metrics.insert("compiler.mean_icache".into(), mean_ic);
        metrics.insert("compiler.saved_call_b".into(), t_sc as f64);
        metrics.insert("compiler.zero_cache_games".into(), zero_cache as f64);
        metrics.insert("compiler.zero_inl_games".into(), zero_inl_games as f64);
        subsystems.push(SubsystemStatus {
            id: "compiler".into(),
            health,
            status: if clean == tot { "OK" } else { "ERR" }.into(),
            headline: format!("clean={}/{},fold={},fma={},inl={},sw={},sat={},ic={:.1}%", clean, tot, t_fold, t_fma, t_inl, t_sw, t_sat, mean_ic),
            headroom: if zero_inl_games > 0 || zero_cache > 0 {
                format!("zero_inl_games={},zero_cache_games={}", zero_inl_games, zero_cache)
            } else {
                "optimal".into()
            },
            ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // 4. SAE / SAI bundle probe
    if want_sub(filter, "sae") {
        let t0 = Instant::now();
        let ss = scan_sae_bundles(pool, !fast);
        let non_rans_n = ss.non_rans_bundles.len();
        let dup_groups_n = ss.dup_sha256_groups.len();
        let health = if ss.sae_ok != ss.sae_tot || ss.sai_ok != ss.sai_tot || ss.stray_exe_pdb > 0 {
            55
        } else if non_rans_n > 0 || dup_groups_n > 0 {
            86
        } else {
            99
        };
        metrics.insert("sae.ok".into(), ss.sae_ok as f64);
        metrics.insert("sae.tot".into(), ss.sae_tot as f64);
        metrics.insert("sae.sai_ok".into(), ss.sai_ok as f64);
        metrics.insert("sae.stray".into(), ss.stray_exe_pdb as f64);
        metrics.insert("sae.avg_ratio".into(), ss.avg_ratio);
        metrics.insert("sae.stored_kb".into(), (ss.total_stored_bytes as f64) / 1024.0);
        metrics.insert("sae.rans_cnt".into(), ss.rans_count as f64);
        metrics.insert("sae.non_rans_cnt".into(), non_rans_n as f64);
        metrics.insert("sae.dup_groups".into(), dup_groups_n as f64);
        metrics.insert("sae.dup_reclaim_kb".into(), (ss.dup_reclaim_bytes as f64) / 1024.0);
        tags.insert("sae.non_rans".into(), ss.non_rans_bundles.join(","));
        tags.insert(
            "sae.dup_files".into(),
            ss.dup_sha256_groups
                .iter()
                .map(|g| g.files.join("="))
                .collect::<Vec<_>>()
                .join(";"),
        );
        subsystems.push(SubsystemStatus {
            id: "sae".into(),
            health,
            status: if ss.sae_ok == ss.sae_tot && ss.sai_ok == ss.sai_tot && ss.stray_exe_pdb == 0 {
                if non_rans_n > 0 || dup_groups_n > 0 { "TUNE" } else { "OK" }
            } else {
                "ERR"
            }
            .into(),
            headline: format!("{}/{} OK,avg_ratio={:.2},rans={}/{},dup_grp={}", ss.sae_ok, ss.sae_tot, ss.avg_ratio, ss.rans_count, ss.sae_tot, dup_groups_n),
            headroom: format!("non_rans={},dup_reclaim={:.1}KB", non_rans_n, (ss.dup_reclaim_bytes as f64) / 1024.0),
            ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // 5. .sc Games & Scenes probe
    if want_sub(filter, "sc_scenes") {
        let t0 = Instant::now();
        let games: Vec<&ScFileMetrics> = sc_list.iter().filter(|m| m.is_game).collect();
        let cam_tot = games.len();
        let cam_ok = games.iter().filter(|m| m.has_camctrl).count();
        let fiber_games = games.iter().filter(|m| m.has_fiber).count();
        let games_clean = games.iter().filter(|m| m.ok).count();
        let health = if games_clean == cam_tot && cam_ok == cam_tot {
            if fiber_games >= 3 { 97 } else { 91 }
        } else {
            70
        };
        metrics.insert("sc_scenes.games_tot".into(), cam_tot as f64);
        metrics.insert("sc_scenes.games_clean".into(), games_clean as f64);
        metrics.insert("sc_scenes.camctrl".into(), cam_ok as f64);
        metrics.insert("sc_scenes.fiber".into(), fiber_games as f64);
        subsystems.push(SubsystemStatus {
            id: "sc_scenes".into(),
            health,
            status: if games_clean == cam_tot { "OK" } else { "ERR" }.into(),
            headline: format!("games={}/{},camctrl={}/{},fiber={}/{}", games_clean, cam_tot, cam_ok, cam_tot, fiber_games, cam_tot),
            headroom: if fiber_games < cam_tot { format!("wire_fiber_remaining={}", cam_tot - fiber_games) } else { "optimal".into() },
            ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // 6. HTML Offline Apps probe
    if want_sub(filter, "html") {
        let t0 = Instant::now();
        let htmls = audit_html_scope(pool, "all");
        let tot = htmls.len();
        let clean = htmls.iter().filter(|h| h.score == 100).count();
        let avg_sc = if tot > 0 {
            htmls.iter().map(|h| h.score as f64).sum::<f64>() / (tot as f64)
        } else {
            0.0
        };
        let syn_bad = htmls.iter().filter(|h| !h.syntax).count();
        let size_bad = htmls.iter().filter(|h| !h.size_ok).count();
        let mut worst: Vec<String> = htmls
            .iter()
            .filter(|h| h.score < 100)
            .map(|h| format!("{}({}:{})", h.fname, h.score, h.notes))
            .collect();
        worst.sort();
        tags.insert("html.worst".into(), worst.join(";"));
        metrics.insert("html.clean".into(), clean as f64);
        metrics.insert("html.tot".into(), tot as f64);
        metrics.insert("html.avg_score".into(), avg_sc);
        metrics.insert("html.syntax_bad".into(), syn_bad as f64);
        metrics.insert("html.size_bad".into(), size_bad as f64);
        let health = ((avg_sc.round() as usize).min(100)).saturating_sub(syn_bad * 10);
        subsystems.push(SubsystemStatus {
            id: "html".into(),
            health,
            status: if syn_bad == 0 && clean == tot { "OK" } else { "TUNE" }.into(),
            headline: format!("clean={}/{},avg={:.1},syn_bad={},size_gt160kb={}", clean, tot, avg_sc, syn_bad, size_bad),
            headroom: if tot > clean { format!("gaps={}", tot - clean) } else { "optimal".into() },
            ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // 7. Math & Solvers probe
    if want_sub(filter, "math_solvers") {
        scan_math_solvers_subsystem(&mut metrics, &mut subsystems);
    }

    // 8. Knowledge & Stdlib Sync probe
    if want_sub(filter, "knowledge") {
        scan_knowledge_subsystem(&mut metrics, &mut subsystems);
    }

    let overall_health = if subsystems.is_empty() {
        0
    } else {
        subsystems.iter().map(|s| s.health).sum::<usize>() / subsystems.len()
    };
    metrics.insert("overall.health".into(), overall_health as f64);

    MsopSnapshot {
        mode: if fast { "fast".into() } else { "full".into() },
        overall_health,
        scan_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        subsystems,
        metrics,
        tags,
    }
}


pub fn generate_opt_plan(snap: &MsopSnapshot, budget: usize, focus: &str) -> Vec<PlanItem> {
    let focus_l = focus.trim().to_ascii_lowercase();
    let m = &snap.metrics;
    let mut items: Vec<PlanItem> = Vec::new();

    let mut push_item = |id: &str,
                         sub: &str,
                         seed_node: &str,
                         impact: f64,
                         effort: f64,
                         urgency: f64,
                         confidence: f64,
                         files: String,
                         gain: String,
                         oracle: &str,
                         test_filter: &str,
                         guard: &str| {
        let imp = compute_impact(&[seed_node.to_string()]);
        let blast = imp.impacted_nodes.len().max(1);
        let focus_mult = if focus_l == "all" || focus_l.is_empty() || focus_l == sub {
            1.0
        } else {
            0.35
        };
        let roi = (impact * urgency * confidence * focus_mult) / (effort * (1.0 + 0.15 * (blast as f64)));
        items.push(PlanItem {
            rank: 0,
            id: id.into(),
            wave: imp.waves.len(),
            subsystem: sub.into(),
            roi,
            impact,
            effort,
            urgency,
            confidence,
            blast_radius: blast,
            files,
            gain,
            oracle: oracle.into(),
            test_filter: test_filter.into(),
            guard: guard.into(),
        });
    };

    // 1. SAE non-rANS bundles
    let non_rans_cnt = *m.get("sae.non_rans_cnt").unwrap_or(&0.0);
    if non_rans_cnt > 0.0 {
        let nr_list = snap.tags.get("sae.non_rans").cloned().unwrap_or_default();
        push_item(
            "sae_rans_remaining_repack",
            "sae",
            "sae_bundles",
            8.4,
            1.2,
            1.4,
            0.95,
            nr_list,
            format!("repack {} legacy SLZ1 bundles with SAE_FLAG_RANS (est avg_ratio -> ~1.82)", non_rans_cnt as usize),
            "A:audit(all)",
            "ecstatica_hf_models",
            "abort if any sha256 or A:audit(all) fails",
        );
    }

    // 2. Duplicate SHA-256 alias bundles
    let dup_cnt = *m.get("sae.dup_groups").unwrap_or(&0.0);
    if dup_cnt > 0.0 {
        let dup_kb = *m.get("sae.dup_reclaim_kb").unwrap_or(&0.0);
        let dup_list = snap.tags.get("sae.dup_files").cloned().unwrap_or_default();
        push_item(
            "sae_dedup_aliases",
            "sae",
            "sae_bundles",
            7.2,
            1.5,
            1.2,
            0.90,
            dup_list,
            format!("reclaim ~{:.1}KB across {} exact SHA-256 alias bundle pairs", dup_kb, dup_cnt as usize),
            "A:audit(all)",
            "cafe_natter",
            "preserve integration_tests path expectations before removing aliases",
        );
    }

    // 3. HTML apps syntax / >160KB / <100 gaps
    let html_clean = *m.get("html.clean").unwrap_or(&0.0);
    let html_tot = *m.get("html.tot").unwrap_or(&0.0);
    if html_tot > html_clean {
        let gap = (html_tot - html_clean) as usize;
        let worst = snap.tags.get("html.worst").cloned().unwrap_or_default();
        push_item(
            "html_offline_parity_sweep",
            "html",
            "html_apps",
            7.8,
            2.0,
            1.3,
            0.92,
            worst,
            format!("fix {} HTML apps below 100/size<=160KB to reach {}/{}", gap, html_tot as usize, html_tot as usize),
            "Y:html_audit(all)",
            "poly4",
            "preserve WebGL2/Canvas2D + AudioContext browser test hooks",
        );
    }

    // 4. Engine SIMD SDF & tile-tail headroom
    if let Some(&m_ms) = m.get("engine.models_avg_ms") {
        let max_t = *m.get("engine.models_max_tile_ms").unwrap_or(&0.0);
        if m_ms > 20.0 || max_t > 2.0 {
            push_item(
                "engine_avx2_sdf_4wide",
                "engine",
                "ecstatica_engine",
                9.2,
                3.2,
                1.35,
                0.85,
                "src/ecstatica_engine.rs,src/hf_implicit_models.rs".into(),
                format!("4-wide SIMD ray packet eval to drop models_avg {:.1}ms -> <=20ms & tile_tail {:.2}ms -> <1.5ms", m_ms, max_t),
                "Y:ecstatica(models_profile); Y:ecstatica(deep)",
                "ecstatica_hf_models",
                "visual PNG diff across 6 frames must show zero seams",
            );
        }
    }

    // 5. .sc 3D hyperfocal examples hfpart headroom
    let all_hfp = *m.get("particulate.hf_cov").or_else(|| m.get("particulate.all_cov")).unwrap_or(&0.0);
    let all_tot = *m.get("particulate.hf_tot").or_else(|| m.get("particulate.all_tot")).unwrap_or(&0.0);
    if all_tot > all_hfp {
        let rem = (all_tot - all_hfp) as usize;
        push_item(
            "examples_hfpart_parity",
            "particulate",
            "sc_examples",
            5.8,
            1.6,
            1.0,
            0.95,
            "examples/13_orbital_pbr_lab.sc..examples/29_glome_hyperfocal_3d.sc".into(),
            format!("wire tspline particulate fields into {} example scenes (Y:hfpart(all) -> 10/10)", rem),
            "Y:hfpart(all); Y:tune(all)",
            "orbital_pbr_lab",
            "stackc check must report bottleneck=none and tune=100",
        );
    }

    // 6. Compiler zero-cache games & zero-inl games
    let zc = *m.get("compiler.zero_cache_games").unwrap_or(&0.0);
    let zi = *m.get("compiler.zero_inl_games").unwrap_or(&0.0);
    if zc > 0.0 || zi > 0.0 {
        push_item(
            "compiler_cache_region_inlining",
            "compiler",
            "optimizer",
            8.0,
            2.8,
            1.2,
            0.88,
            "src/optimizer.rs,games/*.sc".into(),
            format!("route hyperfocal LUTs to @cache & widen cross-module inlining (zero_cache={},zero_inl={})", zc as usize, zi as usize),
            "O:all; B:games/whisker_isle.sc",
            "opt",
            "preserve test_v59/all_games bitframe call stack caps",
        );
    }

    // 7. Fiber anisotropy headroom
    if let Some(&aniso) = m.get("particulate.aniso_122") {
        if aniso < 10.0 {
            push_item(
                "fiber_aniso_lut_10x",
                "particulate",
                "hf_particulate",
                6.5,
                2.0,
                1.05,
                0.85,
                "src/hf_particulate.rs,stdlib/fiber.sclib".into(),
                format!("raise C1 soft-knee fiber anisotropy {:.2}x -> >=10.0x across (e,f) sweep", aniso),
                "U:sweep(fiber); Y:hfpart(fiber)",
                "lineiness",
                "maintain lineiness >= 0.85 and tan_len err < 0.02",
            );
        }
    }

    // 8. Sc scenes remaining std/fiber adoption
    let f_games = *m.get("sc_scenes.fiber").unwrap_or(&0.0);
    let g_tot = *m.get("sc_scenes.games_tot").unwrap_or(&0.0);
    if g_tot > f_games {
        push_item(
            "games_remaining_std_fiber",
            "sc_scenes",
            "sc_games",
            5.6,
            1.5,
            1.0,
            0.94,
            "games/tracer_2035.sc,games/tracer_2036.sc".into(),
            format!("wire std/fiber hair/wake coat helpers into remaining {} games", (g_tot - f_games) as usize),
            "Y:tune(all); Y:camctrl(all)",
            "all_games",
            "std/fiber export count must remain 8",
        );
    }

    items.sort_by(|a, b| {
        b.roi
            .partial_cmp(&a.roi)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    items.truncate(budget.max(1));
    for (idx, it) in items.iter_mut().enumerate() {
        it.rank = idx + 1;
        it.wave = if it.blast_radius <= 2 { 1 } else { 2 };
    }
    items
}

pub fn run_research_sweep(pool: &ParallelPool, spec: &str) -> String {
    let sp = spec.trim();
    let kind = sp
        .split([',', ' ', ';'])
        .next()
        .unwrap_or("fiber")
        .trim()
        .to_ascii_lowercase();

    match kind.as_str() {
        "fiber" => {
            let mut e_vals = [0.80_f64, 1.00, 1.22, 1.40, 1.60, 1.80];
            let f_vals = [0.90_f64, 1.20, 1.55, 1.80, 2.10];
            for part in sp.split(',') {
                if let Some((k, v)) = part.trim().split_once('=') {
                    if k.trim() == "e" {
                        if let Ok(val) = v.trim().parse::<f64>() {
                            e_vals[2] = val.clamp(0.1, 2.5);
                        }
                    }
                }
            }
            let mut min_a = f64::MAX;
            let mut max_a = 0.0_f64;
            let mut sum_a = 0.0_f64;
            let mut cnt = 0usize;
            let mut min_pt = (0.0, 0.0);
            let mut max_pt = (0.0, 0.0);
            let mut rows: Vec<(f64, f64, f64, f32)> = Vec::new();
            for &e in &e_vals {
                for &f in &f_vals {
                    let (aniso, lin, _) = eval_fiber_anisotropy_point(e, f);
                    if aniso < min_a {
                        min_a = aniso;
                        min_pt = (e, f);
                    }
                    if aniso > max_a {
                        max_a = aniso;
                        max_pt = (e, f);
                    }
                    sum_a += aniso;
                    cnt += 1;
                    rows.push((e, f, aniso, lin));
                }
            }
            let mean_a = sum_a / (cnt.max(1) as f64);
            // Non-dominated points maximizing anisotropy and lineiness
            let pareto: Vec<String> = rows
                .iter()
                .filter(|&&(e_i, f_i, a_i, l_i)| {
                    !rows.iter().any(|&(e_j, f_j, a_j, l_j)| {
                        (e_j != e_i || f_j != f_i) && a_j >= a_i && l_j >= l_i && (a_j > a_i || l_j > l_i)
                    })
                })
                .take(4)
                .map(|&(e, f, a, l)| format!("({:.2},{:.2}):{:.2}x@{:.3}", e, f, a, l))
                .collect();
            format!(
                "MSOP|SWEEP|fiber|pts={}|min={:.2}x@({:.2},{:.2})|mean={:.2}x|max={:.2}x@({:.2},{:.2})|pareto=[{}]",
                cnt, min_a, min_pt.0, min_pt.1, mean_a, max_a, max_pt.0, max_pt.1, pareto.join(";")
            )
        }
        "hyperfocal" => {
            let e_vals = [0.80_f64, 1.10, 1.35, 1.60, 1.85, 2.20];
            let f_vals = [0.70_f64, 1.00, 1.35, 1.70, 2.00];
            let mut pts: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
            for &ecc in &e_vals {
                for &focus in &f_vals {
                    let test_pt = (0.15_f64, -0.08_f64);
                    let r0 = test_pt.0.hypot(test_pt.1);
                    let rho = (r0 * focus / (1.0 + 0.5 * ecc)).asinh();
                    let u_mag = (rho * 0.5).tanh();
                    let theta = test_pt.1.atan2(test_pt.0);
                    let qx = ((u_mag * theta.cos()) * 32767.0).round() / 32767.0;
                    let qy = ((u_mag * theta.sin()) * 32767.0).round() / 32767.0;
                    let u_rec = qx.hypot(qy).clamp(-0.999999, 0.999999);
                    let r_rec = (2.0 * u_rec.clamp(-0.999999, 0.999999).atanh()).sinh() * (1.0 + 0.5 * ecc) / focus;
                    let ang = qy.atan2(qx);
                    let err = (test_pt.0 - r_rec * ang.cos()).hypot(test_pt.1 - r_rec * ang.sin());
                    let avg_bpp = 0.25 * 16.0 + 0.35 * 10.0 + 0.40 * (5.0 / (1.0 + 0.15 * ecc));
                    let ratio = 32.0 / avg_bpp;
                    let fgain = ratio * (1.0 + 0.12 * ecc);
                    pts.push((ecc, focus, ratio, fgain, err));
                }
            }
            let pareto: Vec<String> = pts
                .iter()
                .filter(|&&(ei, fi, ri, gi, erri)| {
                    !pts.iter().any(|&(ej, fj, rj, gj, errj)| {
                        (ej != ei || fj != fi)
                            && gj >= gi
                            && errj <= erri
                            && rj >= ri
                            && (gj > gi || errj < erri)
                    })
                })
                .take(4)
                .map(|&(e, f, r, g, err)| format!("({:.2},{:.2}):r={:.2}x/g={:.2}x/e={:.2e}", e, f, r, g, err))
                .collect();
            let best = pts
                .iter()
                .max_by(|a, b| a.3.partial_cmp(&b.3).unwrap_or(std::cmp::Ordering::Equal))
                .copied()
                .unwrap_or((1.45, 1.0, 3.0, 3.5, 1e-5));
            format!(
                "MSOP|SWEEP|hyperfocal|pts={}|best_gain={:.2}x@({:.2},{:.2})|best_ratio={:.2}x|pareto=[{}]",
                pts.len(), best.3, best.0, best.1, best.2, pareto.join(";")
            )
        }
        "tile" => {
            let mut game = GameState::new(0, 0);
            game.step(0.016, InputState::default());
            let cam = game.camera_frame(1280, 720);
            let rp = game.render_params(&cam);
            let mut r1 = CpuEcstaticaRenderer::new(1280, 720);
            let mut g1 = TileGrid::new(1280, 720);
            g1.set_volumes(&game.exhaust_plumes, &game.vol_particulates);
            g1.set_lanterns(&game.lanterns);
            let p1 = ParallelPool::new(Some(1));
            let s1 = r1.render_parallel_with_tsplines(&p1, &cam, &game.tsplines, &game.track, &mut g1, &rp, &game.lanterns, None);
            let p4 = ParallelPool::new(Some(4));
            let s4 = r1.render_parallel_with_tsplines(&p4, &cam, &game.tsplines, &game.track, &mut g1, &rp, &game.lanterns, None);
            let sn = r1.render_parallel_with_tsplines(pool, &cam, &game.tsplines, &game.track, &mut g1, &rp, &game.lanterns, None);
            let nt = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 32) as f64;
            let sp_n = (s1.total_ms as f64) / (sn.total_ms.max(0.01) as f64);
            let eta_n = (sp_n / nt) * 100.0;
            let s_eff = if nt > 1.0 {
                ((1.0 / sp_n) - (1.0 / nt)) / (1.0 - (1.0 / nt))
            } else {
                1.0
            };
            format!(
                "MSOP|SWEEP|tile|res=1280x720|1T={:.1}ms|4T={:.1}ms|{}T={:.1}ms|speedup={:.2}x|eta={:.1}%|s_eff={:.3}|max_tile={:.2}ms|60fps_headroom={:.2}ms",
                s1.total_ms, s4.total_ms, nt as usize, sn.total_ms, sp_n, eta_n, s_eff.max(0.0), sn.max_tile_ms, 16.67 - (sn.total_ms as f64)
            )
        }
        "sae" => {
            let ss = scan_sae_bundles(pool, false);
            let mut top = ss.bundles.clone();
            top.sort_by(|a, b| {
                a.has_rans
                    .cmp(&b.has_rans)
                    .then_with(|| b.stored_bytes.cmp(&a.stored_bytes))
            });
            let top_str: Vec<String> = top
                .iter()
                .take(6)
                .map(|b| {
                    format!(
                        "{}:{}b(r={:.2},rans={})",
                        b.fname,
                        b.stored_bytes,
                        b.ratio,
                        if b.has_rans { "Y" } else { "N" }
                    )
                })
                .collect();
            format!(
                "MSOP|SWEEP|sae|bundles={}|raw={}B|stored={}B|avg_ratio={:.2}|rans={}/{}|dup_groups={}|dup_reclaim={}B|top=[{}]",
                ss.sae_tot,
                ss.total_raw_bytes,
                ss.total_stored_bytes,
                ss.avg_ratio,
                ss.rans_count,
                ss.sae_tot,
                ss.dup_sha256_groups.len(),
                ss.dup_reclaim_bytes,
                top_str.join(";")
            )
        }
        _ => format!("MSOP|SWEEP|ERR|unknown_axis:{}", kind),
    }
}

pub fn save_snapshot(path: &str, snap: &MsopSnapshot) -> Result<(), String> {
    if path.contains("..") || Path::new(path).is_absolute() {
        return Err("sandbox_path_denied".into());
    }
    let p = Path::new(path);
    if let Some(par) = p.parent() {
        if !par.as_os_str().is_empty() {
            let _ = fs::create_dir_all(par);
        }
    }
    let mut lines = Vec::new();
    lines.push(format!("MSOP1|mode={}|health={}", snap.mode, snap.overall_health));
    for s in &snap.subsystems {
        lines.push(format!("S|{}|{}|{}|{}", s.id, s.health, s.status, escape_inline_str(&s.headline)));
    }
    for (k, v) in &snap.metrics {
        lines.push(format!("M|{}|{:.6}", k, v));
    }
    let tmp = p.with_extension("msop.tmp");
    let bak = p.with_extension("msop.bak");
    fs::write(&tmp, lines.join("\n") + "\n").map_err(|e| format!("write_err:{}", e))?;
    if p.exists() {
        let _ = fs::remove_file(&bak);
        fs::rename(p, &bak).map_err(|e| format!("backup_err:{}", e))?;
        if let Err(e) = fs::rename(&tmp, p) {
            let _ = fs::rename(&bak, p);
            return Err(format!("rename_err:{}", e));
        }
        let _ = fs::remove_file(&bak);
        Ok(())
    } else {
        fs::rename(&tmp, p).map_err(|e| format!("rename_err:{}", e))
    }
}

pub fn load_snapshot(path: &str) -> Result<MsopSnapshot, String> {
    if path.contains("..") || Path::new(path).is_absolute() {
        return Err("sandbox_path_denied".into());
    }
    let txt = fs::read_to_string(path).map_err(|e| format!("read_err:{}", e))?;
    let mut mode = "fast".to_string();
    let mut overall_health = 0usize;
    let mut subsystems = Vec::new();
    let mut metrics = BTreeMap::new();
    for line in txt.lines() {
        let parts: Vec<&str> = line.split('|').collect();
        if parts.is_empty() {
            continue;
        }
        if parts[0] == "MSOP1" {
            for p in &parts[1..] {
                if let Some((k, v)) = p.split_once('=') {
                    if k == "mode" { mode = v.to_string(); }
                    if k == "health" { overall_health = v.parse().unwrap_or(0); }
                }
            }
        } else if parts[0] == "S" && parts.len() >= 5 {
            subsystems.push(SubsystemStatus {
                id: parts[1].to_string(),
                health: parts[2].parse().unwrap_or(0),
                status: parts[3].to_string(),
                headline: parts[4].to_string(),
                headroom: String::new(),
                ms: 0.0,
            });
        } else if parts[0] == "M" && parts.len() >= 3 {
            if let Ok(v) = parts[2].parse::<f64>() {
                metrics.insert(parts[1].to_string(), v);
            }
        }
    }
    Ok(MsopSnapshot {
        mode,
        overall_health,
        scan_ms: 0.0,
        subsystems,
        metrics,
        tags: BTreeMap::new(),
    })
}

pub fn diff_snapshots(base: &MsopSnapshot, target: &MsopSnapshot) -> String {
    let mut improvements = Vec::new();
    let mut regressions = Vec::new();
    let higher_is_better = [
        "overall.health",
        "engine.cull_save_pct",
        "particulate.aniso_122",
        "particulate.aniso_135",
        "particulate.vs_pbd",
        "compiler.clean",
        "compiler.inl",
        "compiler.sw",
        "compiler.sat_pruned",
        "compiler.mean_icache",
        "sae.avg_ratio",
        "sae.rans_cnt",
        "sae.ok",
        "sc_scenes.fiber",
        "html.clean",
        "html.avg_score",
        "math_solvers.passed",
        "knowledge.notes",
    ];
    let lower_is_better = [
        "engine.solis_ms",
        "engine.solis_max_tile_ms",
        "engine.models_avg_ms",
        "engine.models_max_tile_ms",
        "sae.stored_kb",
        "sae.non_rans_cnt",
        "sae.dup_groups",
        "sae.stray",
        "html.syntax_bad",
        "html.size_bad",
        "compiler.zero_inl_games",
    ];

    for (k, &v_new) in &target.metrics {
        let Some(&v_old) = base.metrics.get(k) else { continue; };
        let delta = v_new - v_old;
        let eps = (v_old.abs() * 0.005).max(0.005);
        if delta.abs() <= eps {
            continue;
        }
        if higher_is_better.contains(&k.as_str()) {
            let entry = format!("{}:{:+.2}", k, delta);
            if delta > 0.0 { improvements.push(entry); } else { regressions.push(entry); }
        } else if lower_is_better.contains(&k.as_str()) {
            let entry = format!("{}:{:+.2}", k, delta);
            if delta < 0.0 { improvements.push(entry); } else { regressions.push(entry); }
        }
    }
    let verdict = if !regressions.is_empty() && improvements.is_empty() {
        "REGRESSED"
    } else if !regressions.is_empty() {
        "MIXED"
    } else if !improvements.is_empty() {
        "IMPROVED"
    } else {
        "NEUTRAL"
    };
    format!(
        "MSOP|DIFF|verdict={}|health={}->{}|IMPROVEMENTS=[{}]|REGRESSIONS=[{}]",
        verdict,
        base.overall_health,
        target.overall_health,
        improvements.join(";"),
        regressions.join(";")
    )
}

pub fn format_scan_output(snap: &MsopSnapshot, idx: usize) -> String {
    let mut lines = Vec::new();
    lines.push(format!(
        "{}|U|SCAN|mode={}|overall_health={}|subsystems={}|scan_ms={:.1}",
        idx,
        snap.mode,
        snap.overall_health,
        snap.subsystems.len(),
        snap.scan_ms
    ));
    for s in &snap.subsystems {
        lines.push(format!(
            "{}|U|SUB|{}|health={}|status={}|{}|headroom={}|ms={:.1}",
            idx, s.id, s.health, s.status, s.headline, s.headroom, s.ms
        ));
    }
    lines.join("\n")
}

pub fn format_plan_output(items: &[PlanItem], focus: &str, idx: usize) -> String {
    let mut lines = Vec::new();
    let max_wave = items.iter().map(|i| i.wave).max().unwrap_or(0);
    lines.push(format!(
        "{}|U|PLAN|focus={}|items={}|waves={}",
        idx,
        focus,
        items.len(),
        max_wave
    ));
    for it in items {
        lines.push(format!(
            "{}|U|PLAN|rank={}|w={}|sub={}|id={}|roi={:.2}|imp={:.1}|eff={:.1}|blast={}|files={}|gain={}|oracle={}|test={}|guard={}",
            idx, it.rank, it.wave, it.subsystem, it.id, it.roi, it.impact, it.effort, it.blast_radius, it.files, it.gain, it.oracle, it.test_filter, it.guard
        ));
    }
    lines.join("\n")
}
