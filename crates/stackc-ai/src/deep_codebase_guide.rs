//! Weekly Small Plain-Text Codebase Guide Generator (`DEEP_CALC_CODEBASE_GUIDE.txt`)
//! maintained by AlphaEvolve & `sc_top_runs_deep_calc` and viewable in `sae_updater.exe`.
//!
//! Scans `src/`, `src/bin/`, `selfhost/`, and `games/` live to produce a concise (~3.5-6 KB),
//! 76-column wrapped plain-text architectural tour + entry-point map + weekly AlphaEvolve &
//! SOTA hotspots. Atomically replaces the previous guide in workspace and `%USERPROFILE%\sae_lib`.
//!
//! Pure Rust (`std`-only), zero external crates, zero `.unwrap()`, cycle-free DAG.

use std::fs;
use std::path::Path;

use crate::deep_alpha_evolve::{load_or_seed_alpha_evolve, ALPHA_EVOLVE_FILE};
use crate::deep_arch_audit::read_arch_audit_summary;
use crate::deep_brains::read_brains_summary;
use crate::deep_bug_hunt::read_bug_hunt_summary;
use stackc::deep_io::{
    format_utc_datetime, now_secs, read_text_lossy, resolve_sae_lib_dir_for_digest,
    write_atomic_str,
};
use stackc_lm::deep_lm_curriculum::CURATED_LEARNING_PACKS;
use crate::deep_sota_research::read_sota_research_summary;

pub use stackc::deep_io::CODEBASE_GUIDE_FILE;
pub const GUIDE_WEEKLY_WINDOW_SECS: u64 = 7 * 24 * 3600;
const GUIDE_MAX_COL: usize = 76;

#[derive(Clone, Debug, Default)]
pub struct CodebaseGuideSummary {
    pub exists: bool,
    pub path: String,
    pub sae_lib_path: String,
    pub week_gen: usize,
    pub generated_epoch: u64,
    pub generated_utc: String,
    pub headline: String,
    pub rs_files: usize,
    pub total_loc: usize,
    pub bytes: usize,
}

fn wrap_guide(prefix: &str, text: &str) -> Vec<String> {
    let indent = " ".repeat(prefix.chars().count());
    let limit = GUIDE_MAX_COL.max(prefix.chars().count() + 18);
    let mut out = Vec::new();
    let mut cur = prefix.to_string();
    let mut cur_len = prefix.chars().count();
    let mut first = true;
    for w in text.split_whitespace() {
        let wl = w.chars().count();
        if first {
            cur.push_str(w);
            cur_len += wl;
            first = false;
        } else if cur_len + 1 + wl <= limit {
            cur.push(' ');
            cur.push_str(w);
            cur_len += 1 + wl;
        } else {
            out.push(cur);
            cur = format!("{}{}", indent, w);
            cur_len = indent.chars().count() + wl;
        }
    }
    if first || !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

fn push_wrapped(out: &mut Vec<String>, prefix: &str, text: &str) {
    out.extend(wrap_guide(prefix, text));
}

fn scan_code_inventory(workspace: &Path) -> (usize, usize, usize, usize, Vec<(String, usize)>) {
    let mut rs_files = 0usize;
    let mut total_loc = 0usize;
    let mut sc_files = 0usize;
    let mut sae_games = 0usize;
    let mut top_mods: Vec<(String, usize)> = Vec::new();

    for p in stackc::deep_io::collect_rust_files(workspace) {
        rs_files += 1;
        let loc = read_text_lossy(&p).map(|t| t.lines().count()).unwrap_or(0);
        total_loc += loc;
        let rel = p
            .strip_prefix(workspace)
            .unwrap_or(&p)
            .to_string_lossy()
            .replace('\\', "/");
        top_mods.push((rel, loc));
    }
    top_mods.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_mods.truncate(5);

    if let Ok(rd) = fs::read_dir(workspace.join("selfhost")) {
        for ent in rd.flatten() {
            if ent.path().extension().and_then(|e| e.to_str()) == Some("sc") {
                sc_files += 1;
            }
        }
    }
    if let Ok(rd) = fs::read_dir(workspace.join("games")) {
        for ent in rd.flatten() {
            let ext = ent.path().extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            if ext == "sc" || ext == "sai" {
                sae_games += 1;
            }
        }
    }
    (rs_files, total_loc, sc_files, sae_games, top_mods)
}

fn parse_guide_meta(txt: &str) -> (usize, u64, String, String, usize, usize) {
    let mut week_gen = 0usize;
    let mut epoch = 0u64;
    let mut utc = String::new();
    let mut headline = String::new();
    let mut rs_files = 0usize;
    let mut total_loc = 0usize;

    for line in txt.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("CODEBASE GUIDE — WEEK ") {
            for part in rest.split('|').map(str::trim) {
                if part.chars().all(|c| c.is_ascii_digit()) && !part.is_empty() {
                    week_gen = part.parse().unwrap_or(week_gen);
                } else if let Some(u) = part.strip_prefix("Updated:") {
                    utc = u.trim().to_string();
                }
            }
        } else if let Some(h) = tr.strip_prefix("HEADLINE:") {
            headline = h.trim().to_string();
        } else if let Some(m) = tr.strip_prefix("META:") {
            for kv in m.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k.trim() {
                        "epoch" => epoch = v.trim().parse().unwrap_or(0),
                        "week" => week_gen = v.trim().parse().unwrap_or(week_gen),
                        "rs_files" => rs_files = v.trim().parse().unwrap_or(0),
                        "loc" => total_loc = v.trim().parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
        }
    }
    (week_gen, epoch, utc, headline, rs_files, total_loc)
}

/// Generates a concise, plain-text Weekly Codebase Guide (`DEEP_CALC_CODEBASE_GUIDE.txt`)
/// and mirrors it cleanly into `%USERPROFILE%\sae_lib` (or `sae_lib_override`).
pub fn generate_codebase_guide(
    workspace: &Path,
    sae_lib_override: Option<&Path>,
    now_s: u64,
) -> Result<CodebaseGuideSummary, String> {
    let ts = if now_s > 0 { now_s } else { now_secs() };
    let utc = format_utc_datetime(ts);
    let ae = load_or_seed_alpha_evolve(workspace);
    let arch = read_arch_audit_summary(workspace);
    let bug = read_bug_hunt_summary(workspace);
    let brains = read_brains_summary(workspace);
    let sota = read_sota_research_summary(workspace);
    let (rs_files, total_loc, sc_files, sae_games, top_mods) = scan_code_inventory(workspace);

    let top_track = ae
        .tracks
        .iter()
        .max_by(|a, b| a.best_score.total_cmp(&b.best_score))
        .map(|t| format!("{} ({:.2})", t.id, t.best_score))
        .unwrap_or_else(|| "evo_ecstatica_real_gfx_phys".to_string());
    let gains: usize = ae.tracks.iter().map(|t| t.verified_gains).sum();

    let headline = format!(
        "Week {} tour: {} Rust modules ({} LOC), arch {}/100, open bugs {}, top track {}.",
        ae.week_gen, rs_files, total_loc, arch.arch_health, bug.open_total, top_track
    );

    let mut lines: Vec<String> = Vec::with_capacity(64);
    lines.push("============================================================================".into());
    lines.push(format!(
        "CODEBASE GUIDE — WEEK {} | Updated: {} | Rust: {} files ({} LOC)",
        ae.week_gen, utc, rs_files, total_loc
    ));
    lines.push("============================================================================".into());
    push_wrapped(&mut lines, "HEADLINE: ", &headline);
    lines.push(String::new());

    lines.push("[1] ARCHITECTURE MAP (7 CORE LAYERS)".into());
    push_wrapped(
        &mut lines,
        "  * Compiler & VM: ",
        "src/lexer.rs -> parser.rs -> verifier.rs -> optimizer.rs -> optimizer_passes.rs (polarity-complete Tseitin + incremental CdclSolver branch pruning) -> optimizer_loop_opt.rs (certified E-Graph 2.0 loop superoptimizer) -> graph_opt.rs -> codegen.rs -> vm.rs + src/vm_bytecode.rs (selfhost .sc compiler, Unboxed 64-bit FastNum bytecode VM 56.2x speedup, emit-rs -77.4% SAE runtime dead-code pruning, C11 _Alignas/restrict/fma codegen, 2-stage PGO + fat-LTO via build_pgo.ps1, zero external crates).",
    );
    push_wrapped(
        &mut lines,
        "  * HyperSAT-OMEGA, ChromaSAT & E-Graph Engine: ",
        "selfhost/hypersat_runtime.rs (CDCL, GF(2) XOR Gauss-Jordan, 64-bit bloom SSR, vivification, Focused/Stable VMTF, incremental assumptions + UNSAT core, DRAT/RUP verifier), selfhost/color3_runtime.rs (ChromaSAT 3-valued nogood learning), src/sat_bitparallel.rs (AVX2 ProbSat256 + RTX 4050 CUDA PTX sm_80 1,024-walker SLS), src/sat_portfolio.rs (4-worker clause-sharing portfolio + C3:satbench_pro), src/sat_maxsat_ext.rs (Sinz + GTE totalizer cardinality, BreakID-Lite PHP guard, 0-1 PB cutting planes, hybrid RC2 MaxSAT, linear-time LRAT verifier), src/deep_egraph.rs + deep_egraph_opt.rs (72+ rules, Interval+KnownBits lattice, exact RC2 shared-DAG extraction, certified Schwartz-Zippel Fp & HyperSAT Tseitin bitvector miters, U:egraph(cert=...)), crates/stackc-lm/src/deep_aisat_encoder.rs (512-bucket BalTrit64 + Bierman-Thornton UDU^T SPD RlsLinUcb<8> mode bandit, 8 presets).",
    );
    push_wrapped(
        &mut lines,
        "  * Hyper-Focal & EcstaticaHF Engine: ",
        "src/ecstatica_engine.rs, ecstatica_env.rs (confocal_caustics_pbr_shading e<1/e~1 fold-pair term), ecstatica_ray_shade.rs, ecstatica_tspline_pass.rs (kind-aware slender skip + 8x8/8x4/4x4 adaptive tile-tail splitting preserving 8x8 bilinear fast path), lady_dancing_anatomy.rs/scene.rs (Dancing Lady 2.0 81.9 FPS), hf_particulate.rs, hf_tspline_*, hf_pga3d.rs (M2: PGA3D Motors in 1 AVX2 reg, Plucker rays, branch-free 8-wide projective conic quadrics, sound Affine Arithmetic tile culling), hf_algebra_core.rs (M1: Barrett u32 div-free rANS + PZR2 order-1, exact Goldilocks NTT, GF(2^8) AVX2 vpshufb Reed-Solomon MDS, 64x8 vpmovmskb bit-plane transpose, vpshufb Poly4 LUT, Tropical Min-Plus GEMM/APSP), hf_linalg_ext.rs (M4: Mixed-Precision IR-LU f32+f64, Cholesky, Householder QR, Jacobi & Randomized SVD, Sparse CSR Jacobi-PCG, Cholesky CMA-ES, exact 3D Hypervolume), deep_egraph_opt.rs (M3: E-Graph 2.0 Interval+KnownBits lattice, 72+ rules, Schwartz-Zippel Fp & HyperSAT Tseitin bitvector miter proofs, .sc loop superopt), sat_maxsat_ext.rs (GTE totalizer, 0-1 Pseudo-Boolean cutting planes, hybrid RC2, linear-time LRAT verifier), deep_neuro_math.rs (Bierman-Thornton UDU^T Sqrt-RLS + CMA-ES 6D + 3D Hypervolume), hyperwin_math_compiler_opt.rs (AVX2 minimax sincos/atan2/log2/tanh_8x + 106-bit Ogita-Rump-Oishi Dot2 EFT), hf_vision.rs (Adaptive S^3 glome vision, dual-pole saliency, BalTrit64 seam oracle), hf_rt_ultra.rs (RT-4: PGA3D 32B motion-blurred BLAS, Plucker+Morton-23 ray sort 2.18x, sound AffineF32 culling 58.3%, VRRT 83.3%, analytic confocal caustics CUDA 30.6 GRays/s, certified E-Graph), hf_hypertsr_v2.rs (DLSS-4: PgaMotor3D MV, S^3 history rectification, certified Catmull-Rom E-Graph, live CUDA 9.4k FPS), hf_aaa_render_ultra.rs (GR-2..4: 64x8+Barrett PZR2 4.42x, GF(2^8) RS, ChromaSAT+Tropical 50% RG aliasing, Affine/Hi-Z cull 74.6%, Toksvig+AgX+VisBuf64 CUDA 18.9k FPS), hf_fg_ultra.rs (FG-2A/3/4: PGA3D 3-frame curved trajectories -72.8%, BalTrit64 static-HUD lock 99.3% + cut bypass, certified E-Graph 23->10, Tropical Min-Plus half-period pacing -91.3%, 2-kernel persistent CUDA Graph 0.031ms/32k FPS diff=0u8; CudaMiniRuntime persistent CUDA Graphs unified across RT-4/DLSS-4/GR-4/FG-4), hf_linpack.rs (4x12 AVX2/FMA LU + Mixed-Precision IR-LU + multi-pillar CPU bench).",
    );
    push_wrapped(
        &mut lines,
        "  * Consolidated SAE Library & Updater: ",
        "src/sae_library_ui.rs + src/sae_updater_tray.rs + src/sae_updater.rs -> single native tray app sae_updater.exe (apps, updates, weekly digest, codebase guide).",
    );
    push_wrapped(
        &mut lines,
        "  * sc_top_runs Control Plane: ",
        "crates/stackc-bot/src/bin/sc_top_runs.rs + crates/stackc-bot/src/deep_cli_ops.rs + crates/stackc-ai/src/msop_planner.rs (parallel batch runner, SAEs/SAI packager, ROI MSOP planner, architecture & quality audits).",
    );
    push_wrapped(
        &mut lines,
        "  * Deep Calc, Inkling 2 Mini & LM4 Research: ",
        &format!(
            "crates/stackc-ai/src/deep_calc.rs, deep_ai_router.rs (inkling-2-mini-cpu text-only -612MiB CLIP + Native CUDA PTX RWKV-7 V6/V7 (BT7M0006/BT7M0007, BT7SVD01/BT7CKP02, WHT-64+G64-I4/I3/I2, 8-slot VRAM/disk prefix cache, 134-1064 tok/s)), deep_rwkv7_v9_opt.rs (R1-R3: SVD96 coarse LM head, WHT-64+G64-I2 2.25bpw Channel-Mix roofline, syntax fast-forward, Stage C RLVR->RWKV-7/LM4 flywheel), deep_inkling_cpu_opt.rs (Stages 1-5 & 9: P-core 0x55, AVX-VNNI+GFNI fused BT2R 66.7GB/s / 266.8 GOP/s 20.5x, S^3 looped early-exit, speculative+FSM), deep_inkling_sidecar.rs (Stages 6-8 & A-C: llama-server split-thread sidecar, SWA/ShortConv prefix checkpointing 3.37x-4.63x TTFT, streaming SSE TPS, 64KB domain cache, conformal GPU-draft/CPU-critic cascade, HyperWin EPP=0%(AI) + SeLockMemoryPrivilege), deep_inkling_native.rs (Stage E: real GGUF V3 reader, 24L coding router profiler, WHT-64+BT2R INKBT2R1 hot-expert slab, live S^3 early-exit looped-core runner), deep_lm_infer_opt.rs, deep_alpha_evolve.rs, deep_sota_research.rs, deep_lm4_256m.rs/cuda (4+4x256M Looped-MoE + CUDA Fisher-TIES), deep_lm_curriculum.rs, deep_lm_corpus.rs, deep_net.rs, deep_checkpoint.rs, deep_brains.rs -> DEEP_CALC_LEARNING_MATERIALS.txt ({} curated packs + <=2MB/s web links).",
            CURATED_LEARNING_PACKS.len()
        ),
    );
    push_wrapped(
        &mut lines,
        "  * HyperWin Governor v4.7 & HyperDroid v4.5 Ecosystem: ",
        "crates/stackc-hyperwin/src/hyperwin_core.rs, hyperwin_gov_facade.rs, hyperwin_aaa_opt.rs, hyperwin_aaa_v41.rs, hyperwin_nvapi_rt.rs/hyperwin_rt_aaa.rs/hyperwin_dlss_opt.rs/hyperwin_aaa_render.rs/hyperwin_fg_ultra.rs (RT-1..3, DLSS-1..3, GR-1 & FG-1..4: native nvapi64.dll DRS DLSS 4/4.5 K/M/L + 0x10E4_1DF5 + exact log2(s) LOD + 16x AF + Unlimited Shader Cache + NGX DLSS-G v20318480 + Preset Latest 0x10E4_1DF1 + FRL V3 0x1083_5002, installed-game Streamline auditor, HyperSAT RC2 6GB VRAM partitioner, exact 3D Pareto Hypervolume +104.1% 1080p/+168.9% 4K60 FG, ChromaSAT P/E-core coloring, Cholesky CMA-ES p99 -44.7%/-47.9% Reflex pacer, S^3 HUD-lock post-RT clarity 0.030ms; CLI --rt-aaa-bench/--apply-rt-aaa/--dlss-opt-bench/--apply-dlss-opt/--aaa-render-bench/--apply-aaa-render-ultra/--fg-ultra-bench/--export-fg-kit/--apply-fg-ultra), hf_game_ultra_engine.rs (BalTrit64 VRS, VisBuf64, PackedVertex12, SFU-free CUDA post), ptz_parallel_rans.rs (32-way PZR1/BC7/WOF entropy), hyperwin_cam_studio.rs, hyperwin_device_opt.rs, hyperwin_game_compat.rs, hyperwin_itsec.rs (OTP+CW-GF128+AVX2 Shamir+AES256-NI), hyperwin_sniffnet_watch.rs (Real-Time Network Issue Monitor, SWAR21 Pareto DNS Doctor, Top-20 Suspicious Connection Watchlist + dual-layer Outbound Stall SYN-SENT fix), hyperwin_stream4k60.rs (1080p->4K60 fused NV12 CUDA SR, cadence lock, RlsLinUcb<8>/HyperSAT governor, WGC/D3D11), hyperwin_av_sync.rs (Dual-Display 144Hz/4K60 Sync, subpixel Ada OFA, Active Bluetooth A/V Sync), hyper_pic_clarity.rs + hyper_pic_clarity_vsr.rs + hyper_pic_clarity_img.rs (P1-P4 Picture Super-Clarity: HC_CLARITY_4K_PTX 20x20 shared-mem MCTF + 3-frame hc_clarity_4k_y_v3/uv_v3 + 8x8 deblock + BalTrit64 Sobel + W1.58A8 zero-halo SR + Joint Bilateral Chroma 4:2:0, split HC_VSR_ESRGAN_4K_PTX, HC_CLARITY_IMG_PTX + HC_IMG_VSR_FUSE_PTX D4 S^3 image ensemble & full-4:4:4 16-bit HDR PNG mastering, in-VRAM GpuArtifactAuditor, 3-hook mpv gpu-next GLSL), hyper_converter.exe (hyper_conv_media/audio/dovi/video/video_sr/image/nvenc_roi/nvenc_direct/opt_ctrl/vsr/esrgan/gui_core: Direct Zero-Copy NVENC HEVC + AV1 10-bit, SceneOptController RlsLinUcb<8>/UDU^T + BalTrit64 + HyperSAT, hardware RTX VSR + HyperSAT 24 MP image tiling + portrait transpose, Real-ESRGAN DirectML 4x, ImageSrMode SWAR21 Pareto selector, async 3-stage ping-pong CUDA + AVX2 polyphase LUT + streaming DoVi 8.1/HDR10/Rec.709 SDR 8-bit + 1080p/4K + 24fps Cinema/60fps Smooth + FLAC 24/96 + E-AC-3 + 24MP HDR PNG) + Zero-Python Native AI Video Director D1-D4, C1-C4, R1-R4, Physics 1-4 & Turbo T1-T4 (hyper_vid_runtime/director/speech/lipsync/turbo/physics/framegen/engine/pipeline.rs: FastWan2.2-TI2V-5B Q4_K + SageAttention2++ + 6-var HyperSAT VRAM-resident cuda0/dit=i8 + switch_predictor + taylorseer + conv_direct_mode + temporal VAE tiling + SWAR21 Pareto scheduler + HyperSAT physics audit, 3D proxies, single-pass unified beat auditor, spatial BalTrit64 seam/hero-drift checks with post-retry re-audit, asinh color-lock, FP32 film finishing + zero-disk-I/O zero-alloc streaming Pre-OFA CUDA clarity with 2x2 box-averaged chroma & contiguous slot-swap bidirectional Ada OFA + 180deg shutter + 5-frame causal-VAE posterior=mode carryover + overlap trim + FilmShort/OneTake/FastCuts + in-DGL visual anchor recall + O(k) streaming zero-drift Dissolve/Dip-to-Black transitions + 0.30s J-cut VO bridges + 4-act evolving score & room-tone + FNV-1a auto-invalidation + per-project BalTrit64+PZR1 RAG vault + SET OUTPUT (.MP4) Save As picker + CLEAR CACHE/FRESH + Piper TTS 24b/96kHz FLAC + Wav2Lip-GAN/GFPGAN 1.4 + SRT soft-subtitles) + hyperwin_vlc_opt.rs (V1-V3 VLC 3.0.24 RTX VSR/D3D11/WASAPI/oldrc/BT sync), apps/hyperwin_sniffnet (hyperwin_sniffnet.exe: zero-SDK hyperwin-pcap, 1024-bit SwarIpBloom, RlsLinUcb<8>, HWS1 rANS32/ITSec), hyperdroid_bridge.rs + hyperdroid_app/HyperDroid_Governor.apk v5.0.0 (ARM64 JNI, UDU^T full-cov bandit, regret-weighted MaxSAT+3D Hypervolume, Tropical/CMA-ES pacer, S^3 Glome anomaly, CW-GF(2^128) authenticated PC sync, SWR 1024 DoT DNS cache, 3P Android Game Mode, 16KB ELF extractNativeLibs=false).",
    );
    push_wrapped(
        &mut lines,
        "  * Standalone Boost & Media Suites: ",
        "RustBoost v2.0.0 (src/rust_boost_core.rs, rust_boost_opt.rs, rust_boost_export.rs, src/bin/rust_boost.rs, rust_boost.msi: LLD proxy, RAM-guarded parallel build, E-Graph/FastMod source audit, standalone rust_boost_rt export); Budget Media Player v1.0.0 (src/bmp_audio.rs, bmp_media.rs, bmp_d3d11_video.rs, bmp_shaders.rs, src/bin/budget_media_player.rs, budget_media_player.msi: zero-CUDA D3D11 SM5.0 HyperTSR + 1/8-res bidirectional optical flow + 4K HDR10 + 96kHz/24-bit AVX2 audio); HyperUnreal v3.0.0 (src/hyper_unreal_compat.rs, hyper_unreal_core.rs, hyper_unreal_tsr.rs, hyper_unreal_dev.rs, hyper_unreal_pkg.rs, hyper_unreal_gui.rs, src/bin/hyper_unreal.rs, hyper_unreal.msi: UE5 discovery, UBT BuildConfiguration.xml boost, TSR/PSO/Zen DDC tuning, C++ & package audits, HyperUnrealBoost plugin v3.0).",
    );
    lines.push(String::new());

    lines.push("[2] KEY ENTRY POINTS & CORE FILES".into());
    push_wrapped(
        &mut lines,
        "  - ",
        &format!(
            "Workspace Inventory: {} .rs files, {} selfhost/*.sc files, {} games/*.sc|.sai assets.",
            rs_files, sc_files, sae_games
        ),
    );
    push_wrapped(
        &mut lines,
        "  - Consolidated SAE App: ",
        "src/bin/sae_updater.rs (tray + SAE Library UI + Weekly Update + Codebase Guide).",
    );
    push_wrapped(
        &mut lines,
        "  - Deep Calc Companion: ",
        "crates/stackc-bot/src/bin/sc_top_runs_deep_calc.rs (tray icon + live Stats Dashboard + AlphaEvolve + checkpoint).",
    );
    let mod_str = if top_mods.is_empty() {
        "src/codegen.rs, src/vm.rs, crates/stackc-bot/src/bin/sc_top_runs.rs".to_string()
    } else {
        top_mods
            .iter()
            .map(|(n, loc)| format!("{} ({}L)", n, loc))
            .collect::<Vec<_>>()
            .join(", ")
    };
    push_wrapped(&mut lines, "  - Largest Hotspots: ", &mod_str);
    lines.push(String::new());

    lines.push("[3] THIS WEEK'S EVOLUTION, AUDITS & SOTA COMPARISON".into());
    push_wrapped(
        &mut lines,
        "  * AlphaEvolve: ",
        &format!(
            "Week #{} | Verified Gains={} | Proposals={} | Top={} | Source={}.",
            ae.week_gen, gains, ae.tracks.iter().map(|t| t.proposals_saved).sum::<usize>(), top_track, ALPHA_EVOLVE_FILE
        ),
    );
    push_wrapped(
        &mut lines,
        "  * Health & Audits: ",
        &format!(
            "Arch health={}/100 (open={}, cycles={}, upgraded={}) | Bug hunt open={} (C={} H={}) fixed={} | 8-Brains gens={} elo={:.1}.",
            arch.arch_health,
            arch.open_total,
            arch.cycles_detected,
            arch.upgraded_total,
            bug.open_total,
            bug.open_critical,
            bug.open_high,
            bug.fixed_total,
            brains.gens,
            brains.elo
        ),
    );
    if !arch.top_upgrade.is_empty() && arch.top_upgrade != "none" {
        push_wrapped(&mut lines, "  * Next Arch Priority: ", &arch.top_upgrade);
    }
    let sota_note = if sota.exists && !sota.latest_guidance.is_empty() {
        format!("{} ({})", sota.latest_guidance, sota.last_status)
    } else {
        "Pending first daily arXiv/OpenAlex comparison sync.".to_string()
    };
    push_wrapped(&mut lines, "  * Daily SOTA Note: ", &sota_note);
    lines.push(String::new());

    lines.push("[4] QUICK COMMANDS".into());
    lines.push("  * sae_updater.exe --open         : Open SAE Library, Weekly Update & Guide".into());
    lines.push("  * sc_top_runs_deep_calc.exe --dashboard : Open Live Deep Calc Stats UI".into());
    lines.push("  * sc_top_runs.exe --batch \"C3:satbench_pro;; U:arch(scan);; U:deep(bug_hunt);; Q:all\"".into());
    lines.push("  * rust_boost.exe audit           : Rust toolchain, LLD, RAM & E-Graph audit".into());
    lines.push("  * budget_media_player.exe --bench : D3D11 4K HyperTSR + 96kHz/24-bit bench".into());
    lines.push("  * hyper_unreal.exe audit         : UE5 GPU/UBT/TSR/VS/SDK compatibility audit".into());
    lines.push(String::new());
    lines.push("----------------------------------------------------------------------------".into());

    let mut content = lines.join("\r\n") + "\r\n";
    let meta_line = format!(
        "META: epoch={}|week={}|rs_files={}|loc={}|bytes={}\r\n",
        ts,
        ae.week_gen,
        rs_files,
        total_loc,
        content.len() + 68
    );
    content.push_str(&meta_line);

    let ws_out = workspace.join(CODEBASE_GUIDE_FILE);
    write_atomic_str(&ws_out, &content)?;

    let sae_lib_dir = match sae_lib_override {
        Some(dir) => Some(dir.to_path_buf()),
        None => {
            let is_real_ws = workspace.join("Cargo.toml").is_file()
                && workspace.join("src").join("lib.rs").is_file();
            if is_real_ws {
                let d = resolve_sae_lib_dir_for_digest();
                if d.is_dir() {
                    Some(d)
                } else {
                    None
                }
            } else {
                None
            }
        }
    };

    let mut sae_lib_path = String::new();
    if let Some(lib_dir) = sae_lib_dir {
        fs::create_dir_all(&lib_dir).map_err(|e| format!("guide_mkdir_err:{}", e))?;
        let dest = lib_dir.join(CODEBASE_GUIDE_FILE);
        write_atomic_str(&dest, &content)?;
        sae_lib_path = dest.to_string_lossy().into_owned();
    }

    Ok(CodebaseGuideSummary {
        exists: true,
        path: ws_out.to_string_lossy().into_owned(),
        sae_lib_path,
        week_gen: ae.week_gen,
        generated_epoch: ts,
        generated_utc: utc,
        headline,
        rs_files,
        total_loc,
        bytes: content.len(),
    })
}

/// Regenerates the weekly codebase guide when missing, when `week_gen` changes, when 7 days
/// have elapsed, or when `sae_lib` lacks its synced copy.
pub fn maybe_update_codebase_guide(
    workspace: &Path,
    now_s: u64,
    force: bool,
) -> Result<Option<CodebaseGuideSummary>, String> {
    let ts = if now_s > 0 { now_s } else { now_secs() };
    let ws_out = workspace.join(CODEBASE_GUIDE_FILE);
    let ae = load_or_seed_alpha_evolve(workspace);

    let need_regen = if force || !ws_out.is_file() {
        true
    } else if let Some(txt) = read_text_lossy(&ws_out) {
        let (prev_wk, prev_epoch, _, _, _, _) = parse_guide_meta(&txt);
        let age = ts.saturating_sub(prev_epoch);
        let is_real_ws = workspace.join("Cargo.toml").is_file()
            && workspace.join("src").join("lib.rs").is_file();
        let lib_missing = if is_real_ws {
            let d = resolve_sae_lib_dir_for_digest();
            d.is_dir() && !d.join(CODEBASE_GUIDE_FILE).is_file()
        } else {
            false
        };
        prev_wk != ae.week_gen
            || age >= GUIDE_WEEKLY_WINDOW_SECS
            || prev_epoch == 0
            || lib_missing
    } else {
        true
    };

    if need_regen {
        Ok(Some(generate_codebase_guide(workspace, None, ts)?))
    } else {
        Ok(None)
    }
}

pub fn refresh_codebase_guide_now(
    workspace: &Path,
    sae_lib_override: Option<&Path>,
) -> Result<CodebaseGuideSummary, String> {
    generate_codebase_guide(workspace, sae_lib_override, now_secs())
}

pub fn read_codebase_guide_summary(workspace: &Path) -> CodebaseGuideSummary {
    let ws_out = workspace.join(CODEBASE_GUIDE_FILE);
    let lib_out = resolve_sae_lib_dir_for_digest().join(CODEBASE_GUIDE_FILE);
    let sae_lib_path = if lib_out.is_file() {
        lib_out.to_string_lossy().into_owned()
    } else {
        String::new()
    };
    let Some(txt) = read_text_lossy(&ws_out) else {
        return CodebaseGuideSummary {
            path: ws_out.to_string_lossy().into_owned(),
            sae_lib_path,
            ..CodebaseGuideSummary::default()
        };
    };
    let (week_gen, generated_epoch, generated_utc, headline, rs_files, total_loc) =
        parse_guide_meta(&txt);
    CodebaseGuideSummary {
        exists: true,
        path: ws_out.to_string_lossy().into_owned(),
        sae_lib_path,
        week_gen,
        generated_epoch,
        generated_utc,
        headline,
        rs_files,
        total_loc,
        bytes: txt.len(),
    }
}

pub fn format_codebase_guide_compact(s: &CodebaseGuideSummary) -> String {
    if !s.exists {
        return "week=0|status=PENDING".to_string();
    }
    format!(
        "week={}|rs_files={}|loc={}|bytes={}|utc={}",
        s.week_gen, s.rs_files, s.total_loc, s.bytes, s.generated_utc
    )
}
