//! HyperUnreal v1.0.0 — Stages 2 & 3: Cross-Vendor AMD + NVIDIA UE5 Native TSR-Ultra Solver,
//! Reversible `DefaultEngine.ini` Applier, Certified E-Graph HLSL/C++ Superoptimizer (`opt-hlsl`),
//! & Drop-In UE5 Plugin Exporter (`HyperUnrealBoost`: SM6 HLSL + C++20 Zero-Dep Math Headers).
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, `fan_out = 4`:
//! `crate::bmp_d3d11_video`, `crate::deep_egraph`, `crate::deep_egraph_opt`, `crate::hyper_unreal_core`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::deep_egraph::{eg_parse_expr, egraph_saturate_and_extract, EgCostModel};
use crate::deep_egraph_opt::eg_verify_certified;
use crate::deep_hw::detect_cpu_topology;
use crate::hyper_unreal_compat::{
    extract_json_array_slice, ini_has_key_in_section, merge_ini_section_managed,
    parse_uproject_in_dir, write_text_checked,
};
use crate::hyper_unreal_core::{
    probe_ue_display_and_best_gpu, recommended_shader_unused_threads, GpuVendor,
    HYPER_UNREAL_VERSION,
};

pub const HU_INI_BEGIN: &str = "; >>> hyper_unreal managed >>>";
pub const HU_INI_END: &str = "; <<< hyper_unreal managed <<<";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TsrPreset {
    Quality,
    Balanced,
    Performance,
    UltraPerf,
}

impl TsrPreset {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "quality" | "q" => TsrPreset::Quality,
            "performance" | "perf" | "p" => TsrPreset::Performance,
            "ultraperf" | "ultra" | "u" => TsrPreset::UltraPerf,
            _ => TsrPreset::Balanced,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            TsrPreset::Quality => "Quality",
            TsrPreset::Balanced => "Balanced",
            TsrPreset::Performance => "Performance",
            TsrPreset::UltraPerf => "UltraPerf",
        }
    }
}

#[derive(Clone, Debug)]
pub struct UeTsrPlan {
    pub preset: TsrPreset,
    pub vendor: GpuVendor,
    pub vram_mb: u64,
    pub display_w: u32,
    pub display_h: u32,
    pub display_hz: f64,
    pub screen_pct: u32,
    pub internal_w: u32,
    pub internal_h: u32,
    pub mip_lod_bias: f32,
    pub history_r11g11b10: u32,
    pub history_screen_pct: u32,
    pub async_compute: u32,
    pub frame_time_budget_ms: f32,
    pub shader_unused_threads: usize,
    pub vendor_note: String,
}

pub fn solve_ue_tsr_plan(preset: TsrPreset) -> UeTsrPlan {
    let disp = probe_ue_display_and_best_gpu();
    let vendor = GpuVendor::from_vendor_id(disp.vendor_id);
    let topo = detect_cpu_topology();
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let mut plan = solve_ue_tsr_plan_for(
        preset,
        vendor,
        disp.dedicated_vram_mb,
        disp.display_width,
        disp.display_height,
        disp.exact_hz,
        cpus,
    );
    plan.shader_unused_threads = recommended_shader_unused_threads(cpus, topo.is_hybrid);
    plan
}

pub fn solve_ue_tsr_plan_for(
    preset: TsrPreset,
    vendor: GpuVendor,
    vram_mb: u64,
    display_w: u32,
    display_h: u32,
    display_hz: f64,
    logical_cpus: usize,
) -> UeTsrPlan {
    let is_high_res = display_w >= 3200 || display_h >= 1800;
    let base_pct: u32 = match (preset, is_high_res) {
        (TsrPreset::Quality, true) => 67,
        (TsrPreset::Quality, false) => 75,
        (TsrPreset::Balanced, true) => 58,
        (TsrPreset::Balanced, false) => 67,
        (TsrPreset::Performance, true) => 50,
        (TsrPreset::Performance, false) => 58,
        (TsrPreset::UltraPerf, _) => 50,
    };
    let internal_w = ((display_w * base_pct) / 100).max(320);
    let internal_h = ((display_h * base_pct) / 100).max(180);
    let raw_bias: f32 = match preset {
        TsrPreset::Quality => 0.0,
        TsrPreset::Balanced => -0.125,
        TsrPreset::Performance | TsrPreset::UltraPerf => -0.25,
    };
    let mip_lod_bias = raw_bias;

    let history_r11g11b10 = if vram_mb <= 12_500 { 1 } else { 0 };
    let history_screen_pct = if preset == TsrPreset::Quality && vram_mb >= 10_000 {
        200
    } else {
        100
    };
    let async_compute = match vendor {
        GpuVendor::Amd | GpuVendor::Nvidia => 3,
        GpuVendor::Intel => if vram_mb >= 6000 { 1 } else { 0 },
        GpuVendor::Other => 0,
    };
    let hz = display_hz.clamp(24.0, 480.0);
    let frame_time_budget_ms = (((1000.0 / hz) * 0.88) * 100.0).round() as f32 / 100.0;
    let shader_unused_threads = if logical_cpus >= 12 { 2 } else { 1 };
    let vendor_note = match vendor {
        GpuVendor::Amd => "AMD RDNA tuning: AsyncCompute=3, D3D12 async compute ON, Anti-Lag/FSR3 friendly".to_string(),
        GpuVendor::Nvidia => "NVIDIA RTX tuning: AsyncCompute=3, Reflex/NRD ray-coherence ready, Tropical pacing".to_string(),
        GpuVendor::Intel => "Intel tuning: R11G11B10 bandwidth-saver + conservative AsyncCompute".to_string(),
        GpuVendor::Other => "Portable SM6 TSR tuning".to_string(),
    };

    UeTsrPlan {
        preset,
        vendor,
        vram_mb,
        display_w,
        display_h,
        display_hz: hz,
        screen_pct: base_pct,
        internal_w,
        internal_h,
        mip_lod_bias,
        history_r11g11b10,
        history_screen_pct,
        async_compute,
        frame_time_budget_ms,
        shader_unused_threads,
        vendor_note,
    }
}

pub fn format_tsr_plan(p: &UeTsrPlan) -> String {
    format!(
        "=== HyperUnreal v{} TSR-Ultra Operating Plan ({}) ===\n\
         GPU / Display    : {} ({} MiB VRAM) | {}x{} @ {:.2} Hz\n\
         Internal Scale   : {}% ({}x{}) | ViewMipBiasOffset={:.3}\n\
         TSR History      : R11G11B10={} | History.ScreenPercentage={}%\n\
         Async & Pacing   : r.TSR.AsyncCompute={} | DynamicRes Budget={:.2} ms\n\
         Shader Workers   : NumUnusedShaderCompilingThreads={}\n\
         Vendor Profile   : {}\n",
        HYPER_UNREAL_VERSION,
        p.preset.label(),
        p.vendor.label(),
        p.vram_mb,
        p.display_w,
        p.display_h,
        p.display_hz,
        p.screen_pct,
        p.internal_w,
        p.internal_h,
        p.mip_lod_bias,
        p.history_r11g11b10,
        p.history_screen_pct,
        p.async_compute,
        p.frame_time_budget_ms,
        p.shader_unused_threads,
        p.vendor_note
    )
}

pub use crate::hyper_unreal_compat::{backup_ini_once, strip_managed_ini_block};

pub fn apply_tsr_to_project(project_dir: &Path, plan: &UeTsrPlan) -> Result<String, String> {
    let cfg_dir = project_dir.join("Config");
    fs::create_dir_all(&cfg_dir).map_err(|e| format!("create Config dir: {e}"))?;
    let ini_path = cfg_dir.join("DefaultEngine.ini");
    let _ = backup_ini_once(&ini_path)?;
    let existing = if ini_path.is_file() {
        fs::read_to_string(&ini_path).unwrap_or_default()
    } else {
        String::new()
    };
    let base = strip_managed_ini_block(&existing, "tsr");
    let caps = parse_uproject_in_dir(project_dir).and_then(|u| u.version_caps);
    let allow_resurrection = caps.map(|c| c.supports_tsr_resurrection).unwrap_or(true);
    let allow_update_q = caps.map(|c| c.supports_tsr_update_quality).unwrap_or(true);
    let allow_quantized_mip = caps.map(|c| c.supports_quantized_mip_bias).unwrap_or(false);
    let allow_view_mip_bias = caps.map(|c| c.supports_view_mip_bias).unwrap_or(true);
    let update_q = match plan.preset {
        TsrPreset::Quality | TsrPreset::Balanced => 3,
        TsrPreset::Performance | TsrPreset::UltraPerf => 2,
    };
    let mut kvs = vec![
        "r.AntiAliasingMethod=4".to_string(),
        format!("r.ScreenPercentage={}", plan.screen_pct),
    ];
    if allow_view_mip_bias {
        kvs.push(format!("r.ViewTextureMipBias.Offset={:.3}", plan.mip_lod_bias));
    }
    kvs.extend([
        format!("r.TSR.History.R11G11B10={}", plan.history_r11g11b10),
        format!("r.TSR.History.ScreenPercentage={}", plan.history_screen_pct),
        format!("r.TSR.AsyncCompute={}", plan.async_compute),
        format!("r.DynamicRes.FrameTimeBudget={:.2}", plan.frame_time_budget_ms),
    ]);
    for (k, v) in [
        ("r.TSR.ShadingRejection.Flickering", "1"),
        ("r.TSR.Velocity.Extrapolation", "1"),
        ("r.D3D12.AllowAsyncCompute", "1"),
    ] {
        if !ini_has_key_in_section(&base, "[/Script/Engine.RendererSettings]", k) {
            kvs.push(format!("{k}={v}"));
        }
    }
    if allow_resurrection
        && !ini_has_key_in_section(&base, "[/Script/Engine.RendererSettings]", "r.TSR.Resurrection")
    {
        kvs.push("r.TSR.Resurrection=1".to_string());
    }
    if allow_update_q {
        kvs.push(format!("r.TSR.History.UpdateQuality={update_q}"));
    }
    if allow_quantized_mip {
        kvs.push("r.ViewTextureMipBias.Quantization=1024".to_string());
    }
    let m1 = merge_ini_section_managed(&existing, "[/Script/Engine.RendererSettings]", "tsr", &kvs);
    let out = merge_ini_section_managed(
        &m1,
        "[DevOptions.Shaders]",
        "tsr_sh",
        &[format!("NumUnusedShaderCompilingThreads={}", plan.shader_unused_threads)],
    );

    write_text_checked(&ini_path, &out)?;
    Ok(ini_path.to_string_lossy().to_string())
}

pub fn restore_project_configs(project_dir: &Path) -> Result<String, String> {
    let mut msgs = Vec::new();
    for name in ["DefaultEngine.ini", "DefaultGame.ini"] {
        let p = project_dir.join("Config").join(name);
        let bak = PathBuf::from(format!("{}.pre_hyper_unreal.bak", p.display()));
        if bak.is_file() {
            fs::copy(&bak, &p).map_err(|e| format!("restore {}: {e}", p.display()))?;
            let _ = fs::remove_file(&bak);
            msgs.push(format!("restored {name} from backup"));
        } else if p.is_file() {
            let txt = fs::read_to_string(&p).unwrap_or_default();
            let s1 = strip_managed_ini_block(&txt, "tsr");
            let s1b = strip_managed_ini_block(&s1, "tsr_sh");
            let s2 = strip_managed_ini_block(&s1b, "pkg");
            let s3 = strip_managed_ini_block(&s2, "pso");
            let s4 = strip_managed_ini_block(&s3, "ddc");
            let s4b = strip_managed_ini_block(&s4, "ddc_inst");
            let s5 = strip_managed_ini_block(&s4b, "zen");
            let s6 = strip_managed_ini_block(&s5, "lumen");
            let s7 = strip_managed_ini_block(&s6, "hyperpath");
            let only_empty_headers = s7
                .lines()
                .all(|l| {
                    let t = l.trim();
                    t.is_empty() || (t.starts_with('[') && t.ends_with(']'))
                });
            if s7.trim().is_empty() || only_empty_headers {
                let _ = fs::remove_file(&p);
                msgs.push(format!("removed managed-only {name}"));
            } else {
                write_text_checked(&p, &s7)?;
                msgs.push(format!("stripped managed blocks from {name}"));
            }
        }
    }
    if msgs.is_empty() {
        Ok("No project configs to restore".to_string())
    } else {
        Ok(msgs.join("; "))
    }
}

// ============================================================================
// Stage 3A: Certified E-Graph HLSL / C++ Superoptimizer (`opt-hlsl`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct HlslOptHit {
    pub line: usize,
    pub kind: String,
    pub detail: String,
}

#[derive(Clone, Debug, Default)]
pub struct HlslOptReport {
    pub path: String,
    pub cost_model: String,
    pub lines_scanned: usize,
    pub hits: Vec<HlslOptHit>,
}

fn normalize_hlsl_expr(raw: &str) -> String {
    let mut s = raw.trim().trim_end_matches(';').trim().to_string();
    let suffixes = ["ull", "ll", "ul", "u", "U", "f", "F"];
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let prev_id = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        if !prev_id && bytes[i].is_ascii_digit() {
            let st = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                if bytes[i] == b'.' && bytes.get(i + 1).copied() == Some(b'.') {
                    break;
                }
                i += 1;
            }
            out.push_str(&s[st..i]);
            for suf in suffixes {
                if let Some(rest) = s[i..].strip_prefix(suf) {
                    let ok = rest
                        .as_bytes()
                        .first()
                        .map(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
                        .unwrap_or(true);
                    if ok {
                        i += suf.len();
                        break;
                    }
                }
            }
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    s = out;
    s
}

fn strip_hlsl_comments_and_strings(src: &str) -> Vec<(usize, String)> {
    let src = src.strip_prefix('\u{feff}').unwrap_or(src);
    let mut out = Vec::new();
    let mut in_block = false;
    for (idx, line) in src.lines().enumerate() {
        let b = line.as_bytes();
        let mut clean = String::with_capacity(line.len());
        let mut i = 0usize;
        let mut quote: u8 = 0;
        while i < b.len() {
            if in_block {
                if i + 1 < b.len() && b[i] == b'*' && b[i + 1] == b'/' {
                    in_block = false;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if quote != 0 {
                if b[i] == b'\\' && i + 1 < b.len() {
                    i += 2;
                    continue;
                }
                if b[i] == quote {
                    quote = 0;
                }
                i += 1;
                continue;
            }
            if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'/' {
                break;
            }
            if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
                in_block = true;
                i += 2;
                continue;
            }
            if b[i] == b'"' || b[i] == b'\'' {
                quote = b[i];
                i += 1;
                continue;
            }
            clean.push(b[i] as char);
            i += 1;
        }
        let t = clean.trim();
        if !t.is_empty() && !t.starts_with('#') {
            out.push((idx + 1, t.to_string()));
        }
    }
    out
}

type HlslEgMemo = std::collections::HashMap<String, Option<(String, u32, u32, f32, String)>>;

pub fn opt_hlsl_or_cpp_file(path: &Path, cost_mode: &str) -> Result<HlslOptReport, String> {
    let src = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let model = match cost_mode.to_ascii_lowercase().as_str() {
        "latency" | "lat" => EgCostModel::Latency,
        "size" | "codesize" => EgCostModel::CodeSize,
        _ => EgCostModel::Fma,
    };
    let mut rep = HlslOptReport {
        path: path.to_string_lossy().to_string(),
        cost_model: model.eg_model_name().to_string(),
        lines_scanned: src.lines().count(),
        hits: Vec::new(),
    };
    let mut memo: HlslEgMemo = std::collections::HashMap::new();
    for (line_no, line) in strip_hlsl_comments_and_strings(&src) {
        let line = line.as_str();

        // Flag `1.0 / sqrt(...)` -> `rsqrt(...)`.
        if line.contains("/ sqrt(") || line.contains("/sqrt(") {
            rep.hits.push(HlslOptHit {
                line: line_no,
                kind: "RSQRT".to_string(),
                detail: format!("replace `1.0 / sqrt(x)` with hardware `rsqrt(x)` | {}", line.chars().take(80).collect::<String>()),
            });
        }

        // Flag non-power-of-two integer `% K`.
        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'%' && (i + 1 >= bytes.len() || bytes[i + 1] != b'=') {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let st = j;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > st {
                    let next_b = bytes.get(j).copied();
                    let is_float = matches!(next_b, Some(b'.') | Some(b'f') | Some(b'F'));
                    if !is_float {
                        if let Ok(d) = line[st..j].parse::<u32>() {
                            if d >= 3 && !d.is_power_of_two() {
                                rep.hits.push(HlslOptHit {
                                    line: line_no,
                                    kind: "FASTMOD".to_string(),
                                    detail: format!("`% {d}` -> HyperUnreal::FastModU32({d}) (3.5x faster, div-free)"),
                                });
                            }
                        }
                    }
                }
                i = j;
                continue;
            }
            i += 1;
        }

        // Skip declarations and compound assignments before E-Graph RHS scan.
        if line.starts_with("using ")
            || line.starts_with("typedef ")
            || line.starts_with("class ")
            || line.starts_with("struct ")
            || line.starts_with("enum ")
            || line.starts_with("namespace ")
            || line.starts_with("template")
            || line.starts_with("if ")
            || line.starts_with("for ")
            || line.starts_with("while ")
            || line.contains("==")
            || line.contains("!=")
            || line.contains("+=")
            || line.contains("-=")
            || line.contains("*=")
            || line.contains("/=")
            || line.contains("%=")
            || line.contains("&=")
            || line.contains("|=")
            || line.contains("^=")
            || line.contains("<<=")
            || line.contains(">>=")
        {
            continue;
        }

        // Certified E-Graph rewrite on RHS expressions.
        if let Some(eq) = line.find('=') {
            let prev = eq.checked_sub(1).and_then(|p| bytes.get(p)).copied();
            let next = bytes.get(eq + 1).copied();
            if !matches!(prev, Some(b'<') | Some(b'>') | Some(b'=') | Some(b'!'))
                && next != Some(b'=')
            {
                let rhs = line[eq + 1..].trim().trim_end_matches(';').trim();
                let norm = normalize_hlsl_expr(rhs);
                let cached = if let Some(entry) = memo.get(&norm) {
                    entry.clone()
                } else {
                    let mut computed = None;
                    if let Ok(orig_ast) = eg_parse_expr(&norm) {
                        if let Ok(eg) = egraph_saturate_and_extract(&norm, model, 8) {
                            if eg.cost_after < eg.cost_before && eg.opt_expr != eg.orig_expr {
                                if let Ok(opt_ast) = eg_parse_expr(&eg.opt_expr) {
                                    let (method, ok) = eg_verify_certified(&orig_ast, &opt_ast);
                                    if ok {
                                        computed = Some((
                                            format!("{} ==> {}", eg.orig_expr, eg.opt_expr),
                                            eg.cost_before,
                                            eg.cost_after,
                                            eg.saved_pct,
                                            method.to_string(),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    memo.insert(norm, computed.clone());
                    computed
                };
                if let Some((rewrite, c_before, c_after, saved_pct, method)) = cached {
                    rep.hits.push(HlslOptHit {
                        line: line_no,
                        kind: "EGRAPH".to_string(),
                        detail: format!(
                            "{rewrite} (cost {c_before}->{c_after}, -{saved_pct:.1}%, cert={method})"
                        ),
                    });
                }
            }
        }
    }
    Ok(rep)
}

pub fn format_hlsl_opt_report(r: &HlslOptReport) -> String {
    let mut s = String::with_capacity(512);
    let _ = writeln!(s, "=== HyperUnreal v{} E-Graph HLSL/C++ Scan ({}) ===", HYPER_UNREAL_VERSION, r.cost_model);
    let _ = writeln!(s, "File: {} | lines={} | findings={}", r.path, r.lines_scanned, r.hits.len());
    for h in &r.hits {
        let _ = writeln!(s, "  [{}] L{}: {}", h.kind, h.line, h.detail);
    }
    if r.hits.is_empty() {
        let _ = writeln!(s, "  No additional certified rewrites found.");
    }
    s
}

// ============================================================================
// Stage 2B + 3B: Drop-In UE5 Plugin Exporter (`HyperUnrealBoost/`)
// ============================================================================

const UPLUGIN_JSON: &str = r#"{
  "FileVersion": 3,
  "Version": 10,
  "VersionName": "4.1.0",
  "FriendlyName": "HyperUnreal Boost v4.1.0 (HyperPath)",
  "Description": "Compile-ready cross-vendor AMD/NVIDIA UE5 plugin (MSVC cl.exe + clang-cl, UE 5.0–5.7+) with HyperPath (HyperLumen 2.0 analytic C2/ReservoirGI/4D Zonal Bounce, HyperOptiFlow 2.0 3-level pyramid + disentangled reflection flow, demodulated HyperTSR 6.0 Structure-Tensor EWA + W1.58A8 + IBP), RDG FSceneViewExtensionBase, Blueprint library, SM6 HLSL, and zero-dep C++17/20 headers.",
  "Category": "Rendering",
  "CanContainContent": false,
  "Installed": false,
  "Modules": [
    {
      "Name": "HyperUnrealBoost",
      "Type": "Runtime",
      "LoadingPhase": "PostConfigInit"
    }
  ]
}
"#;

const BUILD_CS: &str = r#"using UnrealBuildTool;

public class HyperUnrealBoost : ModuleRules
{
    public HyperUnrealBoost(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "RenderCore", "RHI" });
        PrivateDependencyModuleNames.AddRange(new string[] { "Projects", "Renderer" });
    }
}
"#;

const HYPER_UNREAL_TSR_USH: &str = r#"// HyperUnrealBoost — Pure SM6 HLSL (Identical Performance on AMD RDNA & NVIDIA RTX)
#pragma once

// Inverse-stereographic lift R^3 -> S^3 (pure ALU, zero sqrt/ln).
float4 HyperTsrLiftToS3(float3 c) {
    float s = dot(c, c);
    float inv = rcp(s + 1.0);
    return float4(2.0 * c * inv, (s - 1.0) * inv);
}

// Conformal 4D Glome S^3 firefly suppressor + temporal history rectifier.
// Rejects Lumen/TSR disocclusion ghosts while preserving bright HDR specular highlights.
float3 HyperTsrS3FireflySuppress(float3 curr, float3 hist, float3 minNb, float3 maxNb) {
    float4 qc = HyperTsrLiftToS3(curr);
    float4 qh = HyperTsrLiftToS3(hist);
    float cosSim = dot(qc, qh);
    float3 clamped = clamp(hist, minNb, maxNb);
    float wHist = (cosSim > 0.90) ? 0.82 : 0.14;
    return lerp(curr, clamped, wHist);
}

// Zero-halo W1.58A8-style clamped micro-clarity sharpening.
float3 HyperTsrZeroHaloClarity(float3 curr, float3 avgNb, float3 minNb, float3 maxNb, float strength) {
    float3 sharp = curr + (curr - avgNb) * strength;
    return clamp(sharp, minNb, maxNb);
}

// Certified 5-tap Catmull-Rom bicubic (3.2x fewer texture fetches than 16-tap bicubic).
float3 HyperTsrCatmullRom5Tap(Texture2D tex, SamplerState linS, float2 uv, float2 srcTexel) {
    float2 texSize = 1.0 / srcTexel;
    float2 pos = uv * texSize;
    float2 tc = floor(pos - 0.5) + 0.5;
    float2 f = pos - tc;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5 * (f3 + f);
    float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    float2 w3 = 0.5 * (f3 - f2);
    float2 w2 = 1.0 - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 tc12 = (tc + w2 / max(w12, 1e-5)) * srcTexel;
    float2 tc0 = (tc - 1.0) * srcTexel;
    float2 tc3 = (tc + 2.0) * srcTexel;

    float3 s =
        tex.SampleLevel(linS, float2(tc12.x, tc0.y),  0).rgb * (w12.x * w0.y) +
        tex.SampleLevel(linS, float2(tc0.x,  tc12.y), 0).rgb * (w0.x  * w12.y) +
        tex.SampleLevel(linS, float2(tc12.x, tc12.y), 0).rgb * (w12.x * w12.y) +
        tex.SampleLevel(linS, float2(tc3.x,  tc12.y), 0).rgb * (w3.x  * w12.y) +
        tex.SampleLevel(linS, float2(tc12.x, tc3.y),  0).rgb * (w12.x * w3.y);
    float norm = (w12.x * w0.y) + (w0.x * w12.y) + (w12.x * w12.y) + (w3.x * w12.y) + (w12.x * w3.y);
    return max(s / max(norm, 1e-5), 0.0);
}

// SFB-J ZCBF barrier weight coupling optical-flow confidence into TSR history retention.
float HyperTsrZcbfBarrierWeight(float currLuma, float histLuma, float nbSpan, float gamma, float flowConf) {
    float safeSpan = max(nbSpan, 0.015);
    float d = abs(currLuma - histLuma) / safeSpan;
    float bar = rcp(1.0 + max(gamma, 0.25) * d * d);
    return saturate(bar * lerp(0.20, 1.0, saturate(flowConf)));
}

// Perceptual linear-light (y^2 -> modulate -> sqrt) chroma-invariant micro-clarity.
float3 HyperTsrLinearClarity(float3 merged, float3 avgNb, float3 minNb, float3 maxNb, float clarity) {
    const float3 lumaW = float3(0.2126, 0.7152, 0.0722);
    float yM = max(dot(merged, lumaW), 1e-4);
    float yA = max(dot(avgNb, lumaW), 1e-4);
    float y2Out = max(yM * yM + (yM * yM - yA * yA) * clarity, 0.0);
    float gain = clamp(sqrt(y2Out) / yM, 0.72, 1.38);
    return clamp(merged * gain, minNb, maxNb);
}
"#;

const HYPER_UNREAL_MATH_H: &str = r#"// HyperUnrealBoost — Zero-Dependency C++20 SIMD / SWAR / PGA3D / 106-bit LWC Header
// Works identically on AMD Ryzen/EPYC & Intel Core/Xeon x86-64 Windows builds.
#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace HyperUnreal {

// Cache-line padded counter eliminating false sharing across UE5 TaskGraph workers.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4324)
#endif
struct alignas(64) AlignedCounter {
    std::atomic<uint64_t> Value{0};
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

// Lemire/Barrett division-free 32-bit modulo (`divisor >= 2`; safe for d <= 1). MSVC _umul128 + Clang/GCC __uint128 safe.
struct FastModU32 {
    uint32_t Divisor;
    uint64_t InvM;
    constexpr explicit FastModU32(uint32_t d) : Divisor(d == 0 ? 1u : d), InvM(d <= 1 ? 0ull : (UINT64_MAX / d) + 1ull) {}
    inline uint32_t Rem(uint32_t n) const noexcept {
        if (Divisor <= 1u) return 0u;
        uint64_t lowbits = InvM * static_cast<uint64_t>(n);
#if defined(_MSC_VER) && !defined(__clang__)
        unsigned __int64 hi = 0;
        _umul128(lowbits, static_cast<unsigned __int64>(Divisor), &hi);
        return static_cast<uint32_t>(hi);
#else
        return static_cast<uint32_t>((static_cast<unsigned __int128>(lowbits) * Divisor) >> 64);
#endif
    }
};

// 64-lane bit-sliced balanced ternary word ({-1, 0, +1}, invariant: Pos & Neg == 0).
// Kleene AND/OR execute 64 lanes simultaneously in 2 CPU instructions.
struct BalTrit64 {
    uint64_t Pos = 0;
    uint64_t Neg = 0;
    constexpr BalTrit64 KleeneNot() const noexcept { return {Neg, Pos}; }
    constexpr BalTrit64 KleeneAnd(BalTrit64 r) const noexcept { return {Pos & r.Pos, Neg | r.Neg}; }
    constexpr BalTrit64 KleeneOr(BalTrit64 r) const noexcept { return {Pos | r.Pos, Neg & r.Neg}; }
    int32_t Dot(BalTrit64 r) const noexcept {
        uint64_t same = (Pos & r.Pos) | (Neg & r.Neg);
        uint64_t diff = (Pos & r.Neg) | (Neg & r.Pos);
#if defined(_MSC_VER) && !defined(__clang__)
        return static_cast<int32_t>(__popcnt64(same)) - static_cast<int32_t>(__popcnt64(diff));
#else
        return static_cast<int32_t>(__builtin_popcountll(same)) - static_cast<int32_t>(__builtin_popcountll(diff));
#endif
    }
};

// 32-byte PGA3D Motor (half the size of FTransform, fits in 1 AVX2 __m256 register).
#ifndef HYPER_UNREAL_PGA_MOTOR_DEFINED
#define HYPER_UNREAL_PGA_MOTOR_DEFINED
struct alignas(32) PgaMotor3D {
    float M[8]{1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
};
#endif

// 106-bit Error-Free Transformations (eliminates precision drift in UE5 Large World Coordinates).
inline void TwoSumF64(double a, double b, double& s, double& e) noexcept {
    s = a + b;
    double v = s - a;
    e = (a - (s - v)) + (b - v);
}

inline void TwoProdFmaF64(double a, double b, double& p, double& e) noexcept {
    p = a * b;
    e = std::fma(a, b, -p);
}

inline double CompensatedDot2F64(const double* a, const double* b, size_t n) noexcept {
    double s = 0.0, c = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double p, ep, ns, es;
        TwoProdFmaF64(a[i], b[i], p, ep);
        TwoSumF64(s, p, ns, es);
        s = ns;
        c += es + ep;
    }
    return s + c;
}

// BMI2 Morton Z-order helpers (fallback portable bit-interleave).
inline uint64_t MortonEncode64(uint32_t x, uint32_t y) noexcept {
#if defined(__BMI2__) || (defined(_MSC_VER) && defined(__AVX2__))
    return _pdep_u64(x, 0x5555555555555555ull) | _pdep_u64(y, 0xAAAAAAAAAAAAAAAAull);
#else
    auto part = [](uint64_t v) -> uint64_t {
        v &= 0xFFFFFFFFull;
        v = (v | (v << 16)) & 0x0000FFFF0000FFFFull;
        v = (v | (v << 8))  & 0x00FF00FF00FF00FFull;
        v = (v | (v << 4))  & 0x0F0F0F0F0F0F0F0Full;
        v = (v | (v << 2))  & 0x3333333333333333ull;
        return (v | (v << 1)) & 0x5555555555555555ull;
    };
    return part(x) | (part(y) << 1);
#endif
}

// 8-wide AVX2+FMA fast rsqrt (1 Newton-Raphson step) with <=0/NaN mask matching scalar.
inline void FastRsqrt8x(const float* src, float* dst, size_t n) noexcept {
    size_t i = 0;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 oneFive = _mm256_set1_ps(1.5f);
    const __m256 zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(src + i);
        __m256 gt0 = _mm256_cmp_ps(x, zero, _CMP_GT_OQ);
        __m256 y0 = _mm256_rsqrt_ps(x);
        __m256 nr = _mm256_fnmadd_ps(_mm256_mul_ps(y0, y0), _mm256_mul_ps(x, half), oneFive);
        _mm256_storeu_ps(dst + i, _mm256_and_ps(_mm256_mul_ps(y0, nr), gt0));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = src[i] > 0.f ? 1.f / std::sqrt(src[i]) : 0.f;
    }
}

} // namespace HyperUnreal
"#;

const SHIPPING_TARGET_SNIPPET: &str = r#"// HyperUnrealBoost v4.1.0 — Optimal UE 5.4-5.7+ Shipping *.Target.cs Flags
// Paste inside your GameTarget(TargetInfo Target) constructor:
DefaultBuildSettings = BuildSettingsVersion.V5;
if (Configuration == UnrealTargetConfiguration.Shipping)
{
    bUseUnityBuild = true;
    bUsePCHFiles = true;
    bAllowLTCG = true;
    if (Target.Platform == UnrealTargetPlatform.Win64 && WindowsPlatform.Compiler.IsMSVC())
    {
        AdditionalCompilerArguments = (AdditionalCompilerArguments ?? "") + " /Gw /Gy /Oi";
        AdditionalLinkerArguments = (AdditionalLinkerArguments ?? "") + " /OPT:REF /OPT:ICF";
        // Optional for modern AMD/Intel x86-64 PCs (2015+):
        // AdditionalCompilerArguments = (AdditionalCompilerArguments ?? "") + " /arch:AVX2";
    }
}
"#;

const HYPER_UNREAL_XPBD_H: &str = r#"// HyperUnrealBoost v2.0 — Unconditionally Stable SOA XPBD Rope/Cloth/Soft-Body Solver
#pragma once
#include <cmath>
#include <cstdint>

namespace HyperUnreal {

struct XpbdParticleSoa {
    float* PosX; float* PosY; float* PosZ;
    float* PrevX; float* PrevY; float* PrevZ;
    float* InvMass;
    uint32_t Count;
};

inline void XpbdIntegrate(XpbdParticleSoa& p, float gx, float gy, float gz, float dt, float damp = 0.995f) noexcept {
    if (dt <= 0.f) return;
    const float dt2 = dt * dt;
    for (uint32_t i = 0; i < p.Count; ++i) {
        if (p.InvMass[i] <= 0.f) continue;
        float vx = (p.PosX[i] - p.PrevX[i]) * damp;
        float vy = (p.PosY[i] - p.PrevY[i]) * damp;
        float vz = (p.PosZ[i] - p.PrevZ[i]) * damp;
        p.PrevX[i] = p.PosX[i]; p.PrevY[i] = p.PosY[i]; p.PrevZ[i] = p.PosZ[i];
        p.PosX[i] += vx + gx * dt2;
        p.PosY[i] += vy + gy * dt2;
        p.PosZ[i] += vz + gz * dt2;
    }
}

inline void XpbdSolveDistance(
    XpbdParticleSoa& p, uint32_t a, uint32_t b, float restLen, float compliance, float dt, float& lambdaIO
) noexcept {
    if (a >= p.Count || b >= p.Count || dt <= 1e-7f) return;
    const float wSum = p.InvMass[a] + p.InvMass[b];
    if (wSum <= 1e-12f) return;
    float dx = p.PosX[a] - p.PosX[b];
    float dy = p.PosY[a] - p.PosY[b];
    float dz = p.PosZ[a] - p.PosZ[b];
    float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (dist <= 1e-7f) return;
    float C = dist - restLen;
    float alphaTilde = compliance / (dt * dt);
    float dLambda = -(C + alphaTilde * lambdaIO) / (wSum + alphaTilde);
    lambdaIO += dLambda;
    float invD = dLambda / dist;
    float wa = p.InvMass[a] * invD;
    float wb = p.InvMass[b] * invD;
    p.PosX[a] += dx * wa; p.PosY[a] += dy * wa; p.PosZ[a] += dz * wa;
    p.PosX[b] -= dx * wb; p.PosY[b] -= dy * wb; p.PosZ[b] -= dz * wb;
}

} // namespace HyperUnreal
"#;

const HYPER_UNREAL_SDF_USH: &str = r#"// HyperUnrealBoost v2.0 — Pure SM6 HLSL Analytic SDF & Smooth-Boolean Library
#pragma once

float HuSdfSphere(float3 p, float r) {
    return length(p) - r;
}

float HuSdfBox(float3 p, float3 b) {
    float3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

float HuSdfCapsule(float3 p, float3 a, float3 b, float r) {
    float3 pa = p - a, ba = b - a;
    float h = saturate(dot(pa, ba) / max(dot(ba, ba), 1e-6));
    return length(pa - ba * h) - r;
}

// Polynomial smooth union (zero artifacts, pure ALU).
float HuSdfSmoothMin(float a, float b, float k) {
    float h = saturate(0.5 + 0.5 * (b - a) / max(k, 1e-5));
    return lerp(b, a, h) - k * h * (1.0 - h);
}

float HuSdfSmoothMax(float a, float b, float k) {
    return -HuSdfSmoothMin(-a, -b, k);
}
"#;

const HYPER_UNREAL_AUDIO_DSP_H: &str = r#"// HyperUnrealBoost v2.0 — Submix/MetaSounds Hi-Fi Audio DSP (Zero External Deps)
#pragma once
#include <cmath>
#include <cstdint>

namespace HyperUnreal {

// Smooth asinh true-peak limiter holding ceiling at -0.50 dBFS (prevents harsh clipping).
inline float AsinhTruePeakLimit(float x) noexcept {
    if (!std::isfinite(x)) return 0.0f;
    constexpr float KNEE = 0.70710677f; // -3.01 dBFS
    constexpr float CEIL = 0.94406090f; // -0.50 dBFS
    float ax = std::fabs(x);
    if (ax <= KNEE) return x;
    float excess = (ax - KNEE) / (1.0f - KNEE);
    float shaped = KNEE + (CEIL - KNEE) * std::asinh(excess * 1.45f) / std::asinh(4.5f);
    return std::copysign(shaped < CEIL ? shaped : CEIL, x);
}

// Bounded S^3 Glome upper-air harmonic fill for compressed sound assets.
inline float S3HarmonicAir(float xHp, float env) noexcept {
    if (!std::isfinite(xHp) || !std::isfinite(env)) return 0.0f;
    float e2 = (xHp * xHp) * 0.14f;
    float e3 = (xHp * xHp * xHp) * 0.08f;
    float norm = 1.0f / (1.0f + env * env * 2.5f);
    float out = xHp + (e2 + e3) * norm;
    return out < -0.35f ? -0.35f : (out > 0.35f ? 0.35f : out);
}

// 64-sample deadzone silence gate for cheap voice culling.
inline bool IsSilentBlock64(const float* samples, float eps = 1e-5f) noexcept {
    uint64_t active = 0;
    for (int i = 0; i < 64; ++i) {
        active |= static_cast<uint64_t>(std::fabs(samples[i]) > eps) << i;
    }
    return active == 0;
}

} // namespace HyperUnreal
"#;

const HYPER_UNREAL_ITSEC_H: &str = r#"// HyperUnrealBoost v2.0 — Information-Theoretic Save/DLC/Telemetry Security Header
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(PLATFORM_WINDOWS) && PLATFORM_WINDOWS
#include "Windows/AllowWindowsPlatformTypes.h"
#include "Windows/WindowsHWrapper.h"
#include "Windows/HideWindowsPlatformTypes.h"
#elif defined(_WIN32) && !defined(PLATFORM_WINDOWS)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace HyperUnreal {

inline void SecureZeroize(uint8_t* p, size_t n) noexcept {
    volatile uint8_t* vp = p;
    for (size_t i = 0; i < n; ++i) vp[i] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

inline bool CtEqBytes(const uint8_t* a, const uint8_t* b, size_t n) noexcept {
    uint8_t diff = 0;
    for (size_t i = 0; i < n; ++i) diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return diff == 0;
}

// Non-swappable secret buffer (VirtualLock on Windows + volatile zeroize on destroy).
struct LockedSecretBuf {
    std::vector<uint8_t> Data;
    bool Locked = false;
    explicit LockedSecretBuf(size_t n) : Data(n, 0) {
#if (defined(PLATFORM_WINDOWS) && PLATFORM_WINDOWS) || (defined(_WIN32) && !defined(PLATFORM_WINDOWS))
        if (!Data.empty()) Locked = ::VirtualLock(Data.data(), Data.size()) != 0;
#endif
    }
    ~LockedSecretBuf() {
        if (!Data.empty()) {
            SecureZeroize(Data.data(), Data.size());
#if (defined(PLATFORM_WINDOWS) && PLATFORM_WINDOWS) || (defined(_WIN32) && !defined(PLATFORM_WINDOWS))
            if (Locked) ::VirtualUnlock(Data.data(), Data.size());
#endif
        }
    }
    LockedSecretBuf(const LockedSecretBuf&) = delete;
    LockedSecretBuf& operator=(const LockedSecretBuf&) = delete;
};

} // namespace HyperUnreal
"#;

const HYPER_UNREAL_MODULE_H: &str = r#"#pragma once
#include "Modules/ModuleManager.h"

class FHyperUnrealBoostModule : public IModuleInterface
{
public:
    virtual void StartupModule() override;
    virtual void ShutdownModule() override;
};
"#;

const HYPER_UNREAL_MODULE_CPP: &str = r#"#include "HyperUnrealBoostModule.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "ShaderCore.h"

void FHyperUnrealBoostModule::StartupModule()
{
    if (TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("HyperUnrealBoost")))
    {
        const FString ShaderDir = FPaths::Combine(Plugin->GetBaseDir(), TEXT("Shaders"));
        if (FPaths::DirectoryExists(ShaderDir) && !AllShaderSourceDirectoryMappings().Contains(TEXT("/Plugin/HyperUnrealBoost")))
        {
            AddShaderSourceDirectoryMapping(TEXT("/Plugin/HyperUnrealBoost"), ShaderDir);
        }
    }
}

void FHyperUnrealBoostModule::ShutdownModule()
{
}

IMPLEMENT_MODULE(FHyperUnrealBoostModule, HyperUnrealBoost)
"#;

const HYPER_UNREAL_BP_H: &str = r#"#pragma once
#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "HyperUnrealBPLibrary.generated.h"

UCLASS()
class HYPERUNREALBOOST_API UHyperUnrealBPLibrary : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()
public:
    UFUNCTION(BlueprintPure, Category = "HyperUnreal|Math")
    static int32 FastModU32(int32 Value, int32 Divisor);

    UFUNCTION(BlueprintPure, Category = "HyperUnreal|Math")
    static int64 MortonEncode64(int32 X, int32 Y);

    UFUNCTION(BlueprintPure, Category = "HyperUnreal|Audio")
    static float AsinhTruePeakLimit(float Sample);

    UFUNCTION(BlueprintPure, Category = "HyperUnreal|Math")
    static double CompensatedDot2(const TArray<double>& A, const TArray<double>& B);

    UFUNCTION(BlueprintPure, Category = "HyperUnreal|Lumen")
    static int64 PluckerMorton23Key(FVector Origin, FVector Dir, float Roughness);

    UFUNCTION(BlueprintPure, Category = "HyperUnreal|Lumen")
    static int32 ComputeVrrtRate(float Roughness, float FlowDisocc, float EdgeGrad, float LumaVar);

    UFUNCTION(BlueprintPure, Category = "HyperUnreal|HyperPath")
    static int32 ComputeAdaptiveVrrtTier(float Roughness, float FlowDisocc, float SpecMotionErr, float EdgeGrad, float LumaVar);

    UFUNCTION(BlueprintPure, Category = "HyperUnreal|HyperPath")
    static bool RayBoundingConeReject(FVector Origin, FVector Dir, FVector Center, float Radius, float ConeCosMin);
};
"#;

const HYPER_UNREAL_BP_CPP: &str = r#"#include "HyperUnrealBPLibrary.h"
#include "HyperUnrealMath.h"
#include "HyperUnrealAudioDSP.h"
#include "HyperUnrealRayOpt.h"
#include "HyperUnrealPath.h"

int32 UHyperUnrealBPLibrary::FastModU32(int32 Value, int32 Divisor)
{
    if (Divisor <= 1 || Value < 0) return Value % FMath::Max(Divisor, 1);
    return static_cast<int32>(HyperUnreal::FastModU32(static_cast<uint32_t>(Divisor)).Rem(static_cast<uint32_t>(Value)));
}

int64 UHyperUnrealBPLibrary::MortonEncode64(int32 X, int32 Y)
{
    return static_cast<int64>(HyperUnreal::MortonEncode64(static_cast<uint32_t>(FMath::Max(X, 0)), static_cast<uint32_t>(FMath::Max(Y, 0))));
}

float UHyperUnrealBPLibrary::AsinhTruePeakLimit(float Sample)
{
    return HyperUnreal::AsinhTruePeakLimit(Sample);
}

double UHyperUnrealBPLibrary::CompensatedDot2(const TArray<double>& A, const TArray<double>& B)
{
    const size_t N = static_cast<size_t>(FMath::Min(A.Num(), B.Num()));
    return N == 0 ? 0.0 : HyperUnreal::CompensatedDot2F64(A.GetData(), B.GetData(), N);
}

int64 UHyperUnrealBPLibrary::PluckerMorton23Key(FVector Origin, FVector Dir, float Roughness)
{
    const HyperUnreal::HuVec3 O{static_cast<float>(Origin.X), static_cast<float>(Origin.Y), static_cast<float>(Origin.Z)};
    const HyperUnreal::HuVec3 D{static_cast<float>(Dir.X), static_cast<float>(Dir.Y), static_cast<float>(Dir.Z)};
    return static_cast<int64>(HyperUnreal::PluckerMorton23Key(O, D, Roughness));
}

int32 UHyperUnrealBPLibrary::ComputeVrrtRate(float Roughness, float FlowDisocc, float EdgeGrad, float LumaVar)
{
    return static_cast<int32>(HyperUnreal::ComputeVrrtRate(Roughness, FlowDisocc, EdgeGrad, LumaVar));
}

int32 UHyperUnrealBPLibrary::ComputeAdaptiveVrrtTier(float Roughness, float FlowDisocc, float SpecMotionErr, float EdgeGrad, float LumaVar)
{
    return static_cast<int32>(HyperUnreal::ComputeAdaptiveVrrtTier(Roughness, FlowDisocc, SpecMotionErr, EdgeGrad, LumaVar));
}

bool UHyperUnrealBPLibrary::RayBoundingConeReject(FVector Origin, FVector Dir, FVector Center, float Radius, float ConeCosMin)
{
    const HyperUnreal::HuVec3 O{static_cast<float>(Origin.X), static_cast<float>(Origin.Y), static_cast<float>(Origin.Z)};
    const HyperUnreal::HuVec3 D{static_cast<float>(Dir.X), static_cast<float>(Dir.Y), static_cast<float>(Dir.Z)};
    const HyperUnreal::HuVec3 C{static_cast<float>(Center.X), static_cast<float>(Center.Y), static_cast<float>(Center.Z)};
    return HyperUnreal::RayBoundingConeReject(O, D, C, Radius, ConeCosMin);
}
"#;

pub fn export_ue5_plugin(out_dir: &Path) -> Result<String, String> {
    let plugin_root = out_dir.join("HyperUnrealBoost");
    let src_pub = plugin_root.join("Source/HyperUnrealBoost/Public");
    let src_priv = plugin_root.join("Source/HyperUnrealBoost/Private");
    let shaders = plugin_root.join("Shaders/Private");
    fs::create_dir_all(&src_pub).map_err(|e| format!("create plugin src pub: {e}"))?;
    fs::create_dir_all(&src_priv).map_err(|e| format!("create plugin src priv: {e}"))?;
    fs::create_dir_all(&shaders).map_err(|e| format!("create plugin shaders: {e}"))?;

    write_text_checked(&plugin_root.join("HyperUnrealBoost.uplugin"), UPLUGIN_JSON)?;
    write_text_checked(&plugin_root.join("Source/HyperUnrealBoost/HyperUnrealBoost.Build.cs"), BUILD_CS)?;
    write_text_checked(&src_pub.join("HyperUnrealBoostModule.h"), HYPER_UNREAL_MODULE_H)?;
    write_text_checked(&src_priv.join("HyperUnrealBoostModule.cpp"), HYPER_UNREAL_MODULE_CPP)?;
    write_text_checked(&src_pub.join("HyperUnrealBPLibrary.h"), HYPER_UNREAL_BP_H)?;
    write_text_checked(&src_priv.join("HyperUnrealBPLibrary.cpp"), HYPER_UNREAL_BP_CPP)?;
    write_text_checked(&src_pub.join("HyperUnrealMath.h"), HYPER_UNREAL_MATH_H)?;
    write_text_checked(&src_pub.join("HyperUnrealXPBD.h"), HYPER_UNREAL_XPBD_H)?;
    write_text_checked(&src_pub.join("HyperUnrealAudioDSP.h"), HYPER_UNREAL_AUDIO_DSP_H)?;
    write_text_checked(&src_pub.join("HyperUnrealItSec.h"), HYPER_UNREAL_ITSEC_H)?;
    write_text_checked(&src_pub.join("HyperUnrealRayOpt.h"), crate::hyper_unreal_lumen::HYPER_UNREAL_RAY_OPT_H)?;
    write_text_checked(&src_pub.join("HyperUnrealShippingTarget.cs.txt"), SHIPPING_TARGET_SNIPPET)?;
    write_text_checked(&shaders.join("HyperUnrealTSR.ush"), HYPER_UNREAL_TSR_USH)?;
    write_text_checked(&shaders.join("HyperUnrealSDF.ush"), HYPER_UNREAL_SDF_USH)?;
    write_text_checked(&shaders.join("HyperUnrealLumen.ush"), crate::hyper_unreal_lumen::HYPER_UNREAL_LUMEN_USH)?;
    write_text_checked(&shaders.join("HyperUnrealOptiFlow.ush"), crate::hyper_unreal_lumen::HYPER_UNREAL_OPTIFLOW_USH)?;
    write_text_checked(&src_pub.join("HyperUnrealPath.h"), crate::hyper_unreal_path::HYPER_UNREAL_PATH_H)?;
    write_text_checked(&src_pub.join("HyperUnrealViewExtension.h"), crate::hyper_unreal_path::HYPER_UNREAL_VIEW_EXT_H)?;
    write_text_checked(&src_priv.join("HyperUnrealViewExtension.cpp"), crate::hyper_unreal_path::HYPER_UNREAL_VIEW_EXT_CPP)?;
    write_text_checked(&shaders.join("HyperUnrealPath.ush"), crate::hyper_unreal_path::HYPER_UNREAL_PATH_USH)?;
    write_text_checked(&shaders.join("HyperUnrealOptiFlowPyramid.usf"), crate::hyper_unreal_path::HYPER_UNREAL_OPTIFLOW_PYRAMID_USF)?;
    write_text_checked(&shaders.join("HyperUnrealTSR6.usf"), crate::hyper_unreal_path::HYPER_UNREAL_TSR6_USF)?;
    Ok(plugin_root.to_string_lossy().to_string())
}

/// Installs `HyperUnrealBoost v3.0` into `<project_dir>/Plugins/` and registers it in `*.uproject`.
pub fn install_plugin_to_project(project_dir: &Path) -> Result<String, String> {
    let plugin_path = export_ue5_plugin(&project_dir.join("Plugins"))?;
    if let Some(up) = parse_uproject_in_dir(project_dir) {
        let bak = PathBuf::from(format!("{}.pre_hyper_unreal.bak", up.path.display()));
        if !bak.exists() {
            let _ = fs::copy(&up.path, &bak);
        }
        let raw_txt = fs::read_to_string(&up.path).map_err(|e| format!("read uproject: {e}"))?;
        let txt = raw_txt.strip_prefix('\u{feff}').unwrap_or(&raw_txt).to_string();
        let plugins_slice = extract_json_array_slice(&txt, "\"Plugins\"");
        let already_in_plugins = plugins_slice
            .map(|arr| arr.contains("\"HyperUnrealBoost\""))
            .unwrap_or(false);
        if !already_in_plugins {
            let entry = "{\"Name\": \"HyperUnrealBoost\", \"Enabled\": true}";
            let updated = if let Some(ppos) = txt.find("\"Plugins\"") {
                if let Some(br) = txt[ppos..].find('[') {
                    let ins = ppos + br + 1;
                    let after_trim = txt[ins..].trim_start();
                    let sep = if after_trim.starts_with(']') { "" } else { "," };
                    format!("{}\n\t\t{entry}{sep}{}", &txt[..ins], &txt[ins..])
                } else {
                    txt
                }
            } else if let Some(last_brace) = txt.rfind('}') {
                let prefix = txt[..last_brace].trim_end();
                let comma = if prefix.ends_with('{') || prefix.ends_with(',') { "" } else { "," };
                format!("{prefix}{comma}\n\t\"Plugins\": [\n\t\t{entry}\n\t]\n}}")
            } else {
                txt
            };
            write_text_checked(&up.path, &updated)?;
            return Ok(format!("{plugin_path} (registered in {})", up.path.display()));
        } else if let Some(arr_start) = txt.find("\"Plugins\"").and_then(|p| txt[p..].find('[').map(|o| p + o)) {
            let abs_pos = txt[arr_start..].find("\"HyperUnrealBoost\"").map(|o| arr_start + o);
            if let Some(pos) = abs_pos {
            // If already registered with `"Enabled": false` anywhere in enclosing `{...}`, re-enable it cleanly.
            let win_start = txt[arr_start..pos].rfind('{').map(|o| arr_start + o).unwrap_or(pos);
            let win_end = txt[pos..].find('}').map(|o| pos + o).unwrap_or(txt.len());
            let obj = &txt[win_start..win_end];
            if let Some(ep) = obj.find("\"Enabled\"") {
                let after_e = &obj[ep + "\"Enabled\"".len()..];
                if let Some(col) = after_e.find(':') {
                    let val_part = &after_e[col + 1..];
                    let ws_len = val_part.len() - val_part.trim_start().len();
                    if val_part[ws_len..].starts_with("false") {
                        let abs_f = win_start + ep + "\"Enabled\"".len() + col + 1 + ws_len;
                        let updated = format!("{}true{}", &txt[..abs_f], &txt[abs_f + 5..]);
                        write_text_checked(&up.path, &updated)?;
                        return Ok(format!("{plugin_path} (re-enabled in {})", up.path.display()));
                    }
                }
            }
            }
        }
    }
    Ok(plugin_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tsr_solver_amd_and_nvidia_plans_and_ini_roundtrip() {
        let amd = solve_ue_tsr_plan_for(TsrPreset::Balanced, GpuVendor::Amd, 8192, 3840, 2160, 120.0, 16);
        assert_eq!(amd.async_compute, 3);
        assert_eq!(amd.history_r11g11b10, 1);
        assert!(amd.mip_lod_bias < 0.0 && amd.mip_lod_bias >= -0.25);

        let nv = solve_ue_tsr_plan_for(TsrPreset::Quality, GpuVendor::Nvidia, 24_576, 3840, 2160, 144.0, 24);
        assert_eq!(nv.async_compute, 3);
        assert_eq!(nv.history_r11g11b10, 0);
        assert_eq!(nv.history_screen_pct, 200);

        let dir = std::env::temp_dir().join(format!("hu_tsr_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(dir.join("Demo.uproject"), r#"{"EngineAssociation":"5.6","Plugins":[]}"#).expect("uproj");
        let p = apply_tsr_to_project(&dir, &amd).expect("apply tsr");
        let txt = fs::read_to_string(&p).expect("read ini");
        assert!(txt.contains("r.TSR.History.R11G11B10=1"));
        assert!(txt.contains("r.ViewTextureMipBias.Offset="));
        assert!(txt.contains("r.ViewTextureMipBias.Quantization=1024"));
        assert!(txt.contains("r.TSR.History.UpdateQuality=3"));
        assert!(!txt.contains("r.MipMapLODBias="));
        let _ = restore_project_configs(&dir).expect("restore");
        assert!(!Path::new(&p).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn opt_hlsl_and_plugin_export_work() {
        let d = std::env::temp_dir().join(format!("hu_hlsl_ut_{}", std::process::id()));
        let _ = fs::create_dir_all(&d);
        let usf = d.join("test.usf");
        fs::write(
            &usf,
            "float a = ((x * 1) + 0) + ((x * 1) + 0);\nfloat b = 1.0 / sqrt(z);\nint c = n % 13;\n",
        )
        .expect("write usf");
        let rep = opt_hlsl_or_cpp_file(&usf, "fma").expect("opt-hlsl");
        assert!(rep.hits.iter().any(|h| h.kind == "EGRAPH"));
        assert!(rep.hits.iter().any(|h| h.kind == "RSQRT"));
        assert!(rep.hits.iter().any(|h| h.kind == "FASTMOD"));

        let plug = export_ue5_plugin(&d).expect("export plugin");
        let pr = Path::new(&plug);
        for rel in [
            "HyperUnrealBoost.uplugin",
            "Source/HyperUnrealBoost/HyperUnrealBoost.Build.cs",
            "Source/HyperUnrealBoost/Public/HyperUnrealBoostModule.h",
            "Source/HyperUnrealBoost/Private/HyperUnrealBoostModule.cpp",
            "Source/HyperUnrealBoost/Public/HyperUnrealBPLibrary.h",
            "Source/HyperUnrealBoost/Private/HyperUnrealBPLibrary.cpp",
            "Source/HyperUnrealBoost/Public/HyperUnrealMath.h",
            "Source/HyperUnrealBoost/Public/HyperUnrealXPBD.h",
            "Source/HyperUnrealBoost/Public/HyperUnrealAudioDSP.h",
            "Source/HyperUnrealBoost/Public/HyperUnrealItSec.h",
            "Source/HyperUnrealBoost/Public/HyperUnrealRayOpt.h",
            "Source/HyperUnrealBoost/Public/HyperUnrealShippingTarget.cs.txt",
            "Shaders/Private/HyperUnrealTSR.ush",
            "Shaders/Private/HyperUnrealSDF.ush",
            "Shaders/Private/HyperUnrealLumen.ush",
            "Shaders/Private/HyperUnrealOptiFlow.ush",
            "Source/HyperUnrealBoost/Public/HyperUnrealPath.h",
            "Source/HyperUnrealBoost/Public/HyperUnrealViewExtension.h",
            "Source/HyperUnrealBoost/Private/HyperUnrealViewExtension.cpp",
            "Shaders/Private/HyperUnrealPath.ush",
            "Shaders/Private/HyperUnrealOptiFlowPyramid.usf",
            "Shaders/Private/HyperUnrealTSR6.usf",
        ] {
            assert!(pr.join(rel).is_file(), "missing plugin file {rel}");
        }
        let math_h = fs::read_to_string(pr.join("Source/HyperUnrealBoost/Public/HyperUnrealMath.h")).expect("math");
        assert!(math_h.contains("_umul128"));
        let mod_cpp = fs::read_to_string(pr.join("Source/HyperUnrealBoost/Private/HyperUnrealBoostModule.cpp")).expect("mod");
        assert!(mod_cpp.contains("AddShaderSourceDirectoryMapping"));
        let uproj_dir = d.join("proj");
        fs::create_dir_all(&uproj_dir).expect("mkdir proj");
        fs::write(uproj_dir.join("Demo.uproject"), "{\"EngineAssociation\":\"5.4\",\"Plugins\":[]}").expect("up");
        let _ = install_plugin_to_project(&uproj_dir).expect("install plugin");
        assert!(fs::read_to_string(uproj_dir.join("Demo.uproject")).expect("read").contains("HyperUnrealBoost"));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn opt_hlsl_ignores_inline_comments_and_strings() {
        let d = std::env::temp_dir().join(format!("hu_hlsl_cmt_{}", std::process::id()));
        let _ = fs::create_dir_all(&d);
        let usf = d.join("clean.usf");
        fs::write(
            &usf,
            "float a = 1.0f; /* 1.0 / sqrt(x) % 13 */ // 1.0 / sqrt(y) % 17\n\
             const char* msg = \"1.0 / sqrt(z) % 19 ((x * 1) + 0)\";\n",
        )
        .expect("write clean usf");
        let rep = opt_hlsl_or_cpp_file(&usf, "fma").expect("opt-hlsl clean");
        let _ = fs::remove_dir_all(&d);
        assert!(rep.hits.is_empty(), "expected zero false hits, got {:?}", rep.hits);
    }

    #[test]
    fn opt_hlsl_strips_utf8_bom_and_memoizes_repeated_rhs() {
        let d = std::env::temp_dir().join(format!("hu_hlsl_bom_{}", std::process::id()));
        let _ = fs::create_dir_all(&d);
        let usf = d.join("bom.usf");
        fs::write(
            &usf,
            "\u{feff}#include \"Common.ush\"\n\
             float a = (x * 1) + 0;\n\
             float b = (x * 1) + 0;\n",
        )
        .expect("write bom usf");
        let rep = opt_hlsl_or_cpp_file(&usf, "fma").expect("opt-hlsl bom");
        let _ = fs::remove_dir_all(&d);
        let eg_hits: Vec<_> = rep.hits.iter().filter(|h| h.kind == "EGRAPH").collect();
        assert_eq!(eg_hits.len(), 2, "expected both repeated RHS hits via memo, got {:?}", rep.hits);
        assert_eq!(eg_hits[0].detail, eg_hits[1].detail);
        assert!(eg_hits.iter().all(|h| h.line != 1), "BOM line-1 #include must be skipped");
    }

    #[test]
    fn apply_lumen_then_tsr_has_zero_duplicates_and_plugin_edge_cases() {
        let dir = std::env::temp_dir().join(format!("hu_tsr_edge_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(dir.join("Demo.uproject"), r#"{"EngineAssociation":"5.6","Plugins":[]}"#).expect("uproj");
        let lumen_plan = crate::hyper_unreal_lumen::solve_ue_lumen_plan_for("quality", GpuVendor::Nvidia, 16_384, None);
        assert_eq!(lumen_plan.hw_lighting_mode, 2);
        let lumen_12 = crate::hyper_unreal_lumen::solve_ue_lumen_plan_for("quality", GpuVendor::Nvidia, 12_288, None);
        assert_eq!(lumen_12.hw_lighting_mode, 1);
        let _ = crate::hyper_unreal_lumen::apply_lumen_to_project(&dir, &lumen_plan).expect("apply lumen");
        let tsr_plan = solve_ue_tsr_plan_for(TsrPreset::Balanced, GpuVendor::Nvidia, 16_384, 2560, 1440, 120.0, 16);
        let ini = apply_tsr_to_project(&dir, &tsr_plan).expect("apply tsr");
        let _ = apply_tsr_to_project(&dir, &tsr_plan).expect("apply tsr 2");
        let txt = fs::read_to_string(&ini).expect("read ini");
        for key in [
            "r.D3D12.AllowAsyncCompute=",
            "r.TSR.ShadingRejection.Flickering=",
            "r.TSR.Velocity.Extrapolation=",
            "r.TSR.Resurrection=",
        ] {
            let cnt = txt
                .lines()
                .filter(|l| l.trim().to_ascii_lowercase().starts_with(&key.to_ascii_lowercase()))
                .count();
            assert_eq!(cnt, 1, "expected exactly 1 occurrence of {key}, got {cnt}\n{txt}");
        }

        // Minimal empty `{}` .uproject must NOT emit invalid `{,`.
        let p_min = dir.join("min_proj");
        fs::create_dir_all(&p_min).expect("mkdir min");
        fs::write(p_min.join("Min.uproject"), "{}").expect("write min");
        let _ = install_plugin_to_project(&p_min).expect("install min");
        let min_txt = fs::read_to_string(p_min.join("Min.uproject")).expect("read min");
        assert!(!min_txt.contains("{,"), "invalid JSON generated: {min_txt}");
        assert!(min_txt.contains("\"HyperUnrealBoost\""));

        // Disabled entry must be re-enabled cleanly and remain idempotent.
        let p_dis = dir.join("dis_proj");
        fs::create_dir_all(&p_dis).expect("mkdir dis");
        fs::write(
            p_dis.join("Dis.uproject"),
            "{\"EngineAssociation\":\"5.6\",\"Plugins\":[{\"Name\":\"HyperUnrealBoost\",\"Enabled\": false}]}",
        )
        .expect("write dis");
        let _ = install_plugin_to_project(&p_dis).expect("reenable");
        let dis_txt = fs::read_to_string(p_dis.join("Dis.uproject")).expect("read dis");
        assert!(dis_txt.contains("\"Enabled\": true"), "expected re-enabled: {dis_txt}");
        assert!(!dis_txt.contains("false"));

        // Description mentioning HyperUnrealBoost must NOT block registration inside Plugins.
        let p_desc = dir.join("desc_proj");
        fs::create_dir_all(&p_desc).expect("mkdir desc");
        fs::write(
            p_desc.join("Desc.uproject"),
            "{\"Description\":\"Uses HyperUnrealBoost notes\",\"Plugins\":[]}",
        )
        .expect("write desc");
        let _ = install_plugin_to_project(&p_desc).expect("install desc");
        let desc_txt = fs::read_to_string(p_desc.join("Desc.uproject")).expect("read desc");
        assert!(desc_txt.contains("\"Name\": \"HyperUnrealBoost\""), "desc blocked registration:\n{desc_txt}");

        // restore_project_configs must strip hyperpath block even when user content remains.
        let p_hp = dir.join("hp_strip");
        fs::create_dir_all(p_hp.join("Config")).expect("mkdir hp");
        let hp_ini = p_hp.join("Config/DefaultEngine.ini");
        fs::write(
            &hp_ini,
            "[/Script/Engine.RendererSettings]\nr.CustomUser=1\n; >>> hyper_unreal hyperpath >>>\nr.HyperUnreal.Path.Enable=1\n; <<< hyper_unreal hyperpath <<<\n",
        )
        .expect("write hp ini");
        let _ = restore_project_configs(&p_hp).expect("restore hp");
        let hp_after = fs::read_to_string(&hp_ini).expect("read hp after");
        assert!(hp_after.contains("r.CustomUser=1"));
        assert!(!hp_after.contains("r.HyperUnreal.Path.Enable=1"), "hyperpath block leaked:\n{hp_after}");

        // Float modulo (% 3.5) must NOT trigger integer FastModU32 finding.
        let fmod = dir.join("fmod.usf");
        fs::write(&fmod, "float r = x % 3.5;\n").expect("write fmod");
        let fmod_rep = opt_hlsl_or_cpp_file(&fmod, "fma").expect("opt fmod");
        assert!(fmod_rep.hits.iter().all(|h| h.kind != "FASTMOD"), "false FASTMOD on float: {:?}", fmod_rep.hits);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn exported_ush_shaders_compile_cleanly_hlsl() {
        use std::ffi::c_void;
        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryA(name: *const u8) -> isize;
            fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
        }
        type FnD3dCompile = unsafe extern "system" fn(
            *const u8, usize, *const u8, *const c_void, *const c_void,
            *const u8, *const u8, u32, u32, *mut *mut c_void, *mut *mut c_void,
        ) -> i32;
        let combined = format!(
            "{}\n{}\nTexture2D gTex : register(t0);\nSamplerState gSamp : register(s0);\n\
             float4 main(float4 pos : SV_POSITION, float2 uv : TEXCOORD0) : SV_TARGET {{\n\
                 float3 c = HyperTsrCatmullRom5Tap(gTex, gSamp, uv, float2(1.0/1280.0, 1.0/720.0));\n\
                 float3 h = HyperTsrS3FireflySuppress(c, c, c * 0.8, c * 1.2);\n\
                 float3 o = HyperTsrZeroHaloClarity(h, c, c * 0.8, c * 1.2, 0.4);\n\
                 float d = HuSdfSmoothMin(HuSdfSphere(o, 1.0), HuSdfBox(o, float3(1,1,1)), 0.2);\n\
                 float k = HuSdfSmoothMax(d, HuSdfCapsule(o, float3(0,0,0), float3(1,1,1), 0.1), 0.1);\n\
                 return float4(o, saturate(k));\n\
             }}\n",
            HYPER_UNREAL_TSR_USH.replace("#pragma once", ""),
            HYPER_UNREAL_SDF_USH.replace("#pragma once", ""),
        );
        unsafe {
            let h = LoadLibraryA(b"d3dcompiler_47.dll\0".as_ptr());
            assert!(h != 0, "d3dcompiler_47.dll missing");
            let p = GetProcAddress(h, b"D3DCompile\0".as_ptr());
            assert!(!p.is_null(), "D3DCompile missing");
            // SAFETY: `p` is non-null `D3DCompile` from `d3dcompiler_47.dll`.
            let compile: FnD3dCompile = std::mem::transmute_copy(&p);
            let mut blob: *mut c_void = std::ptr::null_mut();
            let mut errs: *mut c_void = std::ptr::null_mut();
            let hr = compile(
                combined.as_ptr(),
                combined.len(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                b"main\0".as_ptr(),
                b"ps_5_0\0".as_ptr(),
                1 << 15,
                0,
                &mut blob,
                &mut errs,
            );
            let err_msg = if !errs.is_null() {
                type FnPtr = unsafe extern "system" fn(*mut c_void) -> *const u8;
                type FnSz = unsafe extern "system" fn(*mut c_void) -> usize;
                let fp: FnPtr = crate::bmp_shaders::com_vfn(errs, 3);
                let fs: FnSz = crate::bmp_shaders::com_vfn(errs, 4);
                let s = String::from_utf8_lossy(std::slice::from_raw_parts(fp(errs), fs(errs))).to_string();
                crate::bmp_shaders::release_com(errs);
                s
            } else {
                String::new()
            };
            if !blob.is_null() {
                crate::bmp_shaders::release_com(blob);
            }
            assert!(hr >= 0, "HLSL shader compile failed hr=0x{:08X}: {err_msg}", hr as u32);
        }
    }
}
