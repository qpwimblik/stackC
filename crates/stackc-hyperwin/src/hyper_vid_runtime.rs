//! Hyper Video Runtime — Stage 1 Native Zero-Python CUDA12 (`FastWan2.2 TI2V 5B`) &
//! `piper.exe` Neural TTS Discovery, `HyperSAT` 6 GB VRAM Planner, and Arg Builders.
//!
//! Compact leaf module (`fan_out = 2` -> `stackc::deep_lm4_cuda`, `stackc::hypersat`,
//! `cycles = 0`, zero external crates, zero `.unwrap()` outside `#[cfg(test)]`).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use stackc::deep_lm4_cuda::probe_lm4_gpu_status;
use stackc::hypersat::{enc_lit, CdclSolver};

pub const HV_RT_DEFAULT_DIT: &str = "FastWan2.2-TI2V-5B-Q6_K.gguf";
pub const HV_RT_DEFAULT_DIT_Q4K: &str = "FastWan2.2-TI2V-5B-Q4_K.gguf";
pub const HV_RT_DEFAULT_VAE: &str = "wan2.2_vae.safetensors";
pub const HV_RT_DEFAULT_TAE: &str = "taew2_2.safetensors";
pub const HV_RT_DEFAULT_T5: &str = "umt5-xxl-encoder-Q4_K_M.gguf";
pub const HV_RT_DEFAULT_ATTN: &str = "sage2++";
pub const HV_RT_FASTWAN_SIGMAS: &str = "1,0.757,0.522,0";
pub const HV_RT_FASTWAN_SIGMAS_4: &str = "1,0.85,0.60,0.30,0";

#[cfg(windows)]
const HV_RT_CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Clone, Debug)]
pub struct HyperVideoRuntimePaths {
    pub root_dir: PathBuf,
    pub sd_cli: PathBuf,
    pub sd_server: PathBuf,
    pub piper_exe: PathBuf,
    pub onnxruntime_dll: PathBuf,
    pub diffusion_model: PathBuf,
    pub dit_q4k_model: Option<PathBuf>,
    pub video_vae: PathBuf,
    pub tae_model: Option<PathBuf>,
    pub gfpgan_model: Option<PathBuf>,
    pub text_encoder: PathBuf,
    pub voices: Vec<(String, PathBuf)>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NativeDiffusionRes {
    #[default]
    Std640x384,
    Balanced768x448,
    High832x480,
}

impl NativeDiffusionRes {
    pub fn hv_rt_res_next(self) -> Self {
        match self {
            Self::Std640x384 => Self::Balanced768x448,
            Self::Balanced768x448 => Self::High832x480,
            Self::High832x480 => Self::Std640x384,
        }
    }

    pub fn hv_rt_res_label(self) -> &'static str {
        match self {
            Self::Std640x384 => "640X384",
            Self::Balanced768x448 => "768X448",
            Self::High832x480 => "832X480",
        }
    }

    pub fn hv_rt_res_dims(self) -> (u32, u32) {
        match self {
            Self::Std640x384 => (640, 384),
            Self::Balanced768x448 => (768, 448),
            Self::High832x480 => (832, 480),
        }
    }
}

impl HyperVideoRuntimePaths {
    pub fn hv_rt_best_dit_path(&self) -> &Path {
        self.dit_q4k_model
            .as_deref()
            .filter(|p| p.is_file())
            .unwrap_or(self.diffusion_model.as_path())
    }

    /// Selects near-FP16 `Q6_K` when `prefer_q6k` is requested and present; else fastest `Q4_K`.
    pub fn hv_rt_select_dit_path(&self, prefer_q6k: bool) -> &Path {
        if prefer_q6k && self.diffusion_model.is_file() {
            self.diffusion_model.as_path()
        } else {
            self.hv_rt_best_dit_path()
        }
    }

    pub fn hv_rt_winning_attn(&self) -> &'static str {
        HV_RT_DEFAULT_ATTN
    }

    pub fn hv_rt_voice_path(&self, voice_key: &str) -> Option<&Path> {
        let key_low = voice_key.to_ascii_lowercase();
        if let Some((_, p)) = self.voices.iter().find(|(k, _)| k.eq_ignore_ascii_case(&key_low)) {
            return Some(p.as_path());
        }
        self.voices.first().map(|(_, p)| p.as_path())
    }

    pub fn hv_rt_is_ready(&self) -> bool {
        self.sd_cli.is_file()
            && self.piper_exe.is_file()
            && self.diffusion_model.is_file()
            && self.video_vae.is_file()
            && self.text_encoder.is_file()
            && !self.voices.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HyperVideoVramPlan {
    pub can_run_video: bool,
    pub gpu_name: String,
    pub free_vram_mb: u64,
    pub total_vram_mb: u64,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub max_vram_gb: u32,
    pub attn_flag: String,
    pub vae_tile_size: String,
    pub dit_vram_resident: bool,
    pub linear_type: String,
    pub offload_to_cpu: bool,
    pub sat_verdict: String,
    pub reason: String,
}

/// Discovers the installed zero-Python `HyperVideo` runtime under `%LOCALAPPDATA%\Programs\HyperVideo`.
pub fn hv_rt_discover_runtime() -> Result<HyperVideoRuntimePaths, String> {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .ok_or_else(|| "LOCALAPPDATA environment variable not set".to_string())?;
    let root_dir = base.join("Programs").join("HyperVideo");
    hv_rt_discover_at(&root_dir)
}

pub fn hv_rt_discover_at(root_dir: &Path) -> Result<HyperVideoRuntimePaths, String> {
    let sd_dir = root_dir.join("bin").join("sd");
    let pi_dir = root_dir.join("bin").join("piper");
    let models = root_dir.join("models");
    let voices_dir = models.join("voices");

    let sd_cli = sd_dir.join("sd-cli.exe");
    let sd_server = sd_dir.join("sd-server.exe");
    let piper_exe = pi_dir.join("piper.exe");
    let onnxruntime_dll = pi_dir.join("onnxruntime.dll");
    let diffusion_model = models.join("diffusion").join(HV_RT_DEFAULT_DIT);
    let q4_cand = models.join("diffusion").join(HV_RT_DEFAULT_DIT_Q4K);
    let dit_q4k_model = q4_cand.is_file().then_some(q4_cand);
    let video_vae = models.join("vae").join(HV_RT_DEFAULT_VAE);
    let tae_cand = models.join("vae").join(HV_RT_DEFAULT_TAE);
    let tae_model = tae_cand.is_file().then_some(tae_cand);
    let gfp_cand = models.join("lipsync").join("gfpgan_1.4.onnx");
    let gfpgan_model = gfp_cand.is_file().then_some(gfp_cand);
    let text_encoder = models.join("text_encoders").join(HV_RT_DEFAULT_T5);

    if !sd_cli.is_file() {
        return Err(format!("Missing sd-cli.exe at {}", sd_cli.display()));
    }
    if !piper_exe.is_file() {
        return Err(format!("Missing piper.exe at {}", piper_exe.display()));
    }
    if !diffusion_model.is_file() || !video_vae.is_file() || !text_encoder.is_file() {
        return Err(format!("Missing FastWan2.2 model weights under {}", models.display()));
    }

    let voice_specs = [
        ("narrator", "en_US-lessac-medium.onnx"),
        ("speaker_a", "en_US-ryan-medium.onnx"),
        ("speaker_b", "en_GB-alba-medium.onnx"),
    ];
    let mut voices = Vec::new();
    for (key, fname) in voice_specs {
        let p = voices_dir.join(fname);
        if p.is_file() {
            voices.push((key.to_string(), p));
        }
    }
    if voices.is_empty() {
        return Err(format!("No Piper voice models found in {}", voices_dir.display()));
    }

    Ok(HyperVideoRuntimePaths {
        root_dir: root_dir.to_path_buf(),
        sd_cli,
        sd_server,
        piper_exe,
        onnxruntime_dll,
        diffusion_model,
        dit_q4k_model,
        video_vae,
        tae_model,
        gfpgan_model,
        text_encoder,
        voices,
    })
}

/// Solves a `HyperSAT` CDCL feasibility gate for RTX 4050 6 GB VRAM co-residency with explicit
/// native diffusion resolution (`640x384`, `768x448`, `832x480`) and precision (`Q4_K` vs `Q6_K`).
pub fn hv_rt_plan_vram_with_sat_ex(
    gpu_available: bool,
    gpu_name: &str,
    free_vram_mb: u64,
    total_vram_mb: u64,
    native_res: NativeDiffusionRes,
    cinema_q6k: bool,
) -> HyperVideoVramPlan {
    // Vars: 1=cuda_ok, 2=min_free_ok (>=3000MB), 3=high_res_ok (>=4800MB), 4=run_video, 5=use_hi_res, 6=vram_resident_dit (>=4000MB)
    let want_high_res = native_res == NativeDiffusionRes::High832x480;
    let active = vec![true; 6];
    let clauses = vec![
        vec![enc_lit(-4), enc_lit(1)],
        vec![enc_lit(-4), enc_lit(2)],
        vec![enc_lit(-5), enc_lit(4)],
        vec![enc_lit(-5), enc_lit(3)],
        vec![enc_lit(-6), enc_lit(1)],
        vec![enc_lit(-6), enc_lit(2)],
    ];
    let base_ok = gpu_available && free_vram_mb >= 3000;
    let hi_ok = free_vram_mb >= 4800;
    let bal_ok = free_vram_mb >= 3800;
    let res_ok = !cinema_q6k && gpu_available && free_vram_mb >= 4000;

    let mut solver_hi = CdclSolver::new(6, &clauses, &active);
    let q_hi = solver_hi.solve_with_assumptions(
        &[
            if gpu_available { 1 } else { -1 },
            if free_vram_mb >= 3000 { 2 } else { -2 },
            if hi_ok { 3 } else { -3 },
            4,
            if want_high_res { 5 } else { -5 },
            if res_ok { 6 } else { -6 },
        ],
        64,
    );
    let mut solver_base = CdclSolver::new(6, &clauses, &active);
    let q_base = solver_base.solve_with_assumptions(
        &[
            if gpu_available { 1 } else { -1 },
            if free_vram_mb >= 3000 { 2 } else { -2 },
            if hi_ok { 3 } else { -3 },
            4,
            if res_ok { 6 } else { -6 },
        ],
        64,
    );

    let hi_granted = want_high_res && q_hi.verdict == "SAT";
    let bal_granted = native_res == NativeDiffusionRes::Balanced768x448 && base_ok && bal_ok;
    let can_run = base_ok && q_base.verdict == "SAT";
    let dit_vram_resident = can_run && res_ok;
    let linear_type = if dit_vram_resident { "dit=i8" } else { "auto" }.to_string();
    let max_vram_gb = if free_vram_mb >= 5100 {
        5
    } else if free_vram_mb >= 4000 {
        4
    } else {
        3
    };
    let (width, height, frames) = if hi_granted {
        (832, 480, 49)
    } else if bal_granted {
        (768, 448, 41)
    } else if can_run {
        (640, 384, 33)
    } else {
        (512, 320, 17)
    };
    let sat_verdict = if can_run { "SAT" } else { "UNSAT" }.to_string();
    let reason = if hi_granted {
        if cinema_q6k { "HyperSAT SAT: cinema Q6_K 832x480 CPU-offload budget".to_string() }
        else { "HyperSAT SAT: full 832x480 49f SageAttention budget".to_string() }
    } else if bal_granted {
        "HyperSAT SAT: balanced 768x448 41f cinema budget".to_string()
    } else if can_run {
        if cinema_q6k { "HyperSAT SAT: cinema Q6_K 640x384 CPU-offload budget".to_string() }
        else { "HyperSAT SAT: safe 640x384 33f CPU-offload + tiled VAE budget".to_string() }
    } else if !gpu_available {
        "HyperSAT UNSAT: CUDA GPU unavailable".to_string()
    } else {
        format!("HyperSAT UNSAT: only {} MiB free VRAM (need >=3000 MiB)", free_vram_mb)
    };

    HyperVideoVramPlan {
        can_run_video: can_run,
        gpu_name: gpu_name.to_string(),
        free_vram_mb,
        total_vram_mb,
        width,
        height,
        frames,
        max_vram_gb,
        attn_flag: format!("off,diffusion={}", HV_RT_DEFAULT_ATTN),
        vae_tile_size: "256x256".to_string(),
        dit_vram_resident,
        linear_type,
        offload_to_cpu: !dit_vram_resident,
        sat_verdict,
        reason,
    }
}

/// Solves a `HyperSAT` CDCL feasibility gate for RTX 4050 6 GB VRAM co-residency and produces
/// safe `sd-cli.exe` settings (`width`, `height`, `frames`, `--max-vram`, `--attn-type`).
pub fn hv_rt_plan_vram_with_sat(
    gpu_available: bool,
    gpu_name: &str,
    free_vram_mb: u64,
    total_vram_mb: u64,
    want_high_res: bool,
) -> HyperVideoVramPlan {
    let nr = if want_high_res { NativeDiffusionRes::High832x480 } else { NativeDiffusionRes::Std640x384 };
    hv_rt_plan_vram_with_sat_ex(gpu_available, gpu_name, free_vram_mb, total_vram_mb, nr, false)
}

/// Probes the live RTX GPU via `nvcuda.dll` with explicit native resolution & `Q6_K` precision mode.
pub fn hv_rt_probe_live_vram_plan_ex(native_res: NativeDiffusionRes, cinema_q6k: bool) -> HyperVideoVramPlan {
    let st = probe_lm4_gpu_status();
    hv_rt_plan_vram_with_sat_ex(
        st.available,
        &st.device_name,
        st.free_vram_mb,
        st.total_vram_mb,
        native_res,
        cinema_q6k,
    )
}

/// Probes the live RTX GPU via `nvcuda.dll` and computes a `HyperSAT`-verified `HyperVideoVramPlan`.
pub fn hv_rt_probe_live_vram_plan(want_high_res: bool) -> HyperVideoVramPlan {
    let nr = if want_high_res { NativeDiffusionRes::High832x480 } else { NativeDiffusionRes::Std640x384 };
    hv_rt_probe_live_vram_plan_ex(nr, false)
}

/// Builds `FastWan2.2 TI2V 5B` CLI args with optional `Q6_K` cinema precision, negative prompt,
/// and `--flow-shift 8.0` physics-aware macro motion weighting.
#[allow(clippy::too_many_arguments)]
pub fn hv_rt_build_fastwan_args_cinema(
    paths: &HyperVideoRuntimePaths,
    plan: &HyperVideoVramPlan,
    prompt: &str,
    negative_prompt: Option<&str>,
    init_img: Option<&Path>,
    out_path: &Path,
    seed: i64,
    draft_tae: bool,
    cinema_q6k: bool,
    flow_shift: f32,
    fps: u32,
    frames: u32,
) -> Vec<String> {
    let mut args = hv_rt_build_fastwan_args_full(paths, plan, prompt, init_img, out_path, seed, draft_tae, fps, frames);
    if cinema_q6k {
        if let Some(pos) = args.iter().position(|a| a == "--diffusion-model") {
            if pos + 1 < args.len() {
                args[pos + 1] = paths.hv_rt_select_dit_path(true).to_string_lossy().into_owned();
            }
        }
    }
    if let Some(neg) = negative_prompt.filter(|n| !n.trim().is_empty()) {
        args.push("-n".to_string());
        args.push(neg.to_string());
    }
    if flow_shift > 0.0 && !draft_tae {
        args.push("--flow-shift".to_string());
        args.push(format!("{:.1}", flow_shift));
    }
    args
}

/// Builds `FastWan2.2 TI2V 5B` CLI arguments with explicit FPS/frames, VRAM-resident DiT,
/// INT8 Tensor Cores (`dit=i8`), lossless AVI output, and 4-step clarity sigmas.
#[allow(clippy::too_many_arguments)]
pub fn hv_rt_build_fastwan_args_full(
    paths: &HyperVideoRuntimePaths,
    plan: &HyperVideoVramPlan,
    prompt: &str,
    init_img: Option<&Path>,
    out_path: &Path,
    seed: i64,
    draft_tae: bool,
    fps: u32,
    frames: u32,
) -> Vec<String> {
    let mut args = vec![
        "-M".to_string(),
        "vid_gen".to_string(),
        "--diffusion-model".to_string(),
        paths.hv_rt_best_dit_path().to_string_lossy().into_owned(),
    ];
    if draft_tae {
        if let Some(ref tae) = paths.tae_model {
            args.push("--tae".to_string());
            args.push(tae.to_string_lossy().into_owned());
        } else {
            args.push("--vae".to_string());
            args.push(paths.video_vae.to_string_lossy().into_owned());
        }
    } else {
        args.push("--vae".to_string());
        args.push(paths.video_vae.to_string_lossy().into_owned());
    }
    let (steps, sigmas) = if draft_tae {
        ("3", HV_RT_FASTWAN_SIGMAS)
    } else {
        ("4", HV_RT_FASTWAN_SIGMAS_4)
    };
    args.extend([
        "--t5xxl".to_string(),
        paths.text_encoder.to_string_lossy().into_owned(),
        "-p".to_string(),
        prompt.to_string(),
        "--sampling-method".to_string(),
        "lcm".to_string(),
        "--steps".to_string(),
        steps.to_string(),
        "--cfg-scale".to_string(),
        "1".to_string(),
        "--sigmas".to_string(),
        sigmas.to_string(),
        "-W".to_string(),
        plan.width.to_string(),
        "-H".to_string(),
        plan.height.to_string(),
        "--video-frames".to_string(),
        frames.to_string(),
        "--fps".to_string(),
        fps.max(1).to_string(),
        "--vae-tiling".to_string(),
        "--vae-tile-size".to_string(),
        plan.vae_tile_size.clone(),
        "--temporal-tiling".to_string(),
        "--max-vram".to_string(),
        plan.max_vram_gb.to_string(),
        "--attn-type".to_string(),
        plan.attn_flag.clone(),
        "--linear-type".to_string(),
        plan.linear_type.clone(),
        "--conv-direct".to_string(),
        "auto,vae=on".to_string(),
        "--conditioning-cache-size".to_string(),
        "16".to_string(),
        "--compression-quality".to_string(),
        "100".to_string(),
        "-s".to_string(),
        seed.to_string(),
        "-o".to_string(),
        out_path.to_string_lossy().into_owned(),
    ]);
    if !draft_tae {
        args.push("--extra-sample-args".to_string());
        args.push("noise_clip_std=1.5".to_string());
    }
    if plan.dit_vram_resident {
        args.push("--params-backend".to_string());
        args.push("te=cpu,diffusion=cuda0,vae=cpu".to_string());
    } else if plan.offload_to_cpu {
        args.push("--offload-to-cpu".to_string());
    }
    if let Some(img) = init_img {
        args.push("-i".to_string());
        args.push(img.to_string_lossy().into_owned());
    }
    args
}

/// Builds `FastWan2.2 TI2V 5B` CLI arguments with optional `TAEW2.2` draft VAE.
pub fn hv_rt_build_fastwan_args_ex(
    paths: &HyperVideoRuntimePaths,
    plan: &HyperVideoVramPlan,
    prompt: &str,
    init_img: Option<&Path>,
    out_path: &Path,
    seed: i64,
    draft_tae: bool,
) -> Vec<String> {
    hv_rt_build_fastwan_args_full(paths, plan, prompt, init_img, out_path, seed, draft_tae, 16, plan.frames)
}

/// Builds exact 3-step `FastWan2.2 TI2V 5B` CLI arguments for either T2V or I2V first-frame chaining.
pub fn hv_rt_build_fastwan_args(
    paths: &HyperVideoRuntimePaths,
    plan: &HyperVideoVramPlan,
    prompt: &str,
    init_img: Option<&Path>,
    out_path: &Path,
    seed: i64,
) -> Vec<String> {
    hv_rt_build_fastwan_args_ex(paths, plan, prompt, init_img, out_path, seed, false)
}

/// Synthesizes expressive neural speech on CPU (`0 MB` GPU VRAM) via standalone `piper.exe`.
pub fn hv_rt_synthesize_piper_wav_ex(
    paths: &HyperVideoRuntimePaths,
    voice_key: &str,
    text: &str,
    length_scale: f32,
    noise_scale: f32,
    out_wav: &Path,
) -> Result<f64, String> {
    let voice = paths
        .hv_rt_voice_path(voice_key)
        .ok_or_else(|| format!("No Piper voice available for '{}'", voice_key))?;
    let t0 = Instant::now();
    let ls_s = format!("{:.3}", length_scale.clamp(0.65, 1.50));
    let ns_s = format!("{:.3}", noise_scale.clamp(0.20, 1.20));
    let mut cmd = Command::new(&paths.piper_exe);
    if let Some(parent) = paths.piper_exe.parent() {
        cmd.current_dir(parent);
    }
    cmd.args(["--model"])
        .arg(voice)
        .args(["--length_scale", &ls_s, "--noise_scale", &ns_s, "--output_file"])
        .arg(out_wav)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(HV_RT_CREATE_NO_WINDOW);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("piper.exe spawn failed: {}", e))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(text.as_bytes())
            .and_then(|_| stdin.write_all(b"\n"))
            .map_err(|e| format!("piper stdin write failed: {}", e))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("piper wait failed: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "piper.exe failed ({:?}): {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(t0.elapsed().as_secs_f64() * 1000.0)
}

/// Synthesizes accurate neural speech on CPU (`0 MB` GPU VRAM) via standalone `piper.exe`.
/// Returns elapsed wall-clock milliseconds.
pub fn hv_rt_synthesize_piper_wav(
    paths: &HyperVideoRuntimePaths,
    voice_key: &str,
    text: &str,
    out_wav: &Path,
) -> Result<f64, String> {
    hv_rt_synthesize_piper_wav_ex(paths, voice_key, text, 1.0, 0.667, out_wav)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hv_rt_hypersat_plan_guards_6gb_vram_and_low_vram() {
        let hi = hv_rt_plan_vram_with_sat(true, "RTX 4050", 5200, 6140, true);
        assert!(hi.can_run_video);
        assert_eq!(hi.sat_verdict, "SAT");
        assert_eq!((hi.width, hi.height, hi.frames), (832, 480, 49));
        assert_eq!(hi.max_vram_gb, 5);

        let safe = hv_rt_plan_vram_with_sat(true, "RTX 4050", 3900, 6140, true);
        assert!(safe.can_run_video);
        assert_eq!(safe.sat_verdict, "SAT");
        assert_eq!((safe.width, safe.height, safe.frames), (640, 384, 33));
        assert_eq!(safe.max_vram_gb, 3);

        let low = hv_rt_plan_vram_with_sat(true, "RTX 4050", 1200, 6140, true);
        assert!(!low.can_run_video);
        assert_eq!(low.sat_verdict, "UNSAT");
    }

    #[test]
    fn hv_rt_fastwan_args_cover_t2v_and_i2v() {
        let paths = HyperVideoRuntimePaths {
            root_dir: PathBuf::from("C:\\HV"),
            sd_cli: PathBuf::from("C:\\HV\\bin\\sd\\sd-cli.exe"),
            sd_server: PathBuf::from("C:\\HV\\bin\\sd\\sd-server.exe"),
            piper_exe: PathBuf::from("C:\\HV\\bin\\piper\\piper.exe"),
            onnxruntime_dll: PathBuf::from("C:\\HV\\bin\\piper\\onnxruntime.dll"),
            diffusion_model: PathBuf::from("C:\\HV\\models\\diffusion\\FastWan2.2-TI2V-5B-Q6_K.gguf"),
            dit_q4k_model: None,
            video_vae: PathBuf::from("C:\\HV\\models\\vae\\wan2.2_vae.safetensors"),
            tae_model: None,
            gfpgan_model: None,
            text_encoder: PathBuf::from("C:\\HV\\models\\text_encoders\\umt5-xxl-encoder-Q4_K_M.gguf"),
            voices: vec![("narrator".to_string(), PathBuf::from("C:\\HV\\models\\voices\\n.onnx"))],
        };
        let plan = hv_rt_plan_vram_with_sat(true, "RTX 4050", 5200, 6140, false);
        assert!(plan.dit_vram_resident);
        assert_eq!(plan.linear_type, "dit=i8");
        let t2v = hv_rt_build_fastwan_args(&paths, &plan, "rainy street", None, Path::new("out.avi"), 42);
        assert!(t2v.contains(&"off,diffusion=sage2++".to_string()));
        assert!(t2v.contains(&"lcm".to_string()));
        assert!(t2v.contains(&"auto,vae=on".to_string()));
        assert!(t2v.contains(&"--conditioning-cache-size".to_string()));
        assert!(t2v.contains(&"--compression-quality".to_string()));
        assert!(t2v.contains(&"100".to_string()));
        assert!(t2v.contains(&"te=cpu,diffusion=cuda0,vae=cpu".to_string()));
        assert!(t2v.contains(&"dit=i8".to_string()));
        assert!(t2v.contains(&HV_RT_FASTWAN_SIGMAS_4.to_string()));
        assert!(!t2v.contains(&"--offload-to-cpu".to_string()));
        assert!(!t2v.contains(&"-i".to_string()));

        let i2v = hv_rt_build_fastwan_args(
            &paths,
            &plan,
            "rainy street",
            Some(Path::new("first.png")),
            Path::new("out2.avi"),
            43,
        );
        assert!(i2v.contains(&"-i".to_string()));
        assert!(i2v.contains(&"first.png".to_string()));
    }

    #[test]
    fn hv_rt_discovers_installed_runtime_on_host() {
        let paths = hv_rt_discover_runtime().expect("Stage 1 HyperVideo runtime installed");
        assert!(paths.hv_rt_is_ready());
        assert_eq!(paths.voices.len(), 3);
        let plan = hv_rt_probe_live_vram_plan(false);
        assert!(plan.total_vram_mb >= 4000);
    }
}
