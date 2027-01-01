//! `hyper_converter.exe` — All-in-One MP3 -> 24-bit/96 kHz `.flac` Upscaler & Multi-Input
//! Video -> 4K 60 FPS Dolby Vision Profile 8.1 / HDR10 + FLAC 24/96 + E-AC-3 TV-Compat `.mp4`.
//!
//! Dual-mode binary:
//! - CLI: `audio`, `video`, `inspect`, `self-test`
//! - GUI: Native Win32 drag-and-drop dark HUD when launched without a CLI subcommand.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc::{self, Receiver};
use std::thread;

use stackc_hyperwin::hyper_conv_audio::{
    convert_audio_to_flac2496, AudioAirMode, AudioConvertConfig, Mp4AudioProfile,
};
use stackc_hyperwin::hyper_conv_gui_core::{
    hv_pipe_clear_director_cache, hv_pipe_plan_and_preview_speech, hv_pipe_run_full_director,
    hv_pipe_runtime_ready, hv_pipe_write_sample_script, CinemaLookPreset, ContinuityMode,
    DirectorPipelineConfig, HyperConvAction, HyperConvGuiState, PhysicsMode, SceneTransitionMode,
    HC_H, HC_W,
};
use stackc_hyperwin::hyper_conv_image::{
    convert_image_to_hdr_png, hc_img_verify_png_output, ImageConvertConfig, ImageHdrMode,
    ImageScaleTarget, ImageSrMode,
};
use stackc_hyperwin::hyper_conv_media::{
    discover_media_tools, verify_converted_output, ConversionVerifyReport,
};
use stackc_hyperwin::hyper_conv_video::{
    convert_videos_to_4k60_mp4, hc_append_gpu_audit_check, hc_audit_video_file_gpu,
    hc_cuda_runtime_ready, hc_esr_runtime_ready, hc_vsr_probe_live_support,
    hc_vsr_runtime_active_cached, VideoConvertConfig, VideoEncoderMode, VideoFaceRestoreMode,
    VideoFpsMode, VideoHdrMode, VideoJobMode, VideoPreSrMode, VideoResolutionMode, VideoSrMode,
};
use stackc_hyperwin::hyperwin_vlc_opt::{
    vlc_opt_apply_now, vlc_opt_audit_install, vlc_opt_launch_boosted, vlc_opt_probe_live_rc,
    vlc_opt_restore_backup, VlcOptProfile, VLC_RC_DEFAULT_ADDR,
};

fn parse_air_mode(s: &str) -> AudioAirMode {
    match s.to_ascii_lowercase().as_str() {
        "purist" => AudioAirMode::Purist,
        "warm" => AudioAirMode::WarmMaster,
        _ => AudioAirMode::NaturalAir,
    }
}

fn parse_hdr_mode(s: &str) -> VideoHdrMode {
    match s.to_ascii_lowercase().as_str() {
        "youtube" | "yt" | "ythdr10" | "yt_hdr10" => VideoHdrMode::YouTubeHdr10,
        "hdr10" | "samsung" => VideoHdrMode::SamsungHdr10,
        "sdr" | "standard" | "rec709" | "sdr10" | "standard10" => VideoHdrMode::SdrRec709HighQ,
        "sdr8" | "standard8" | "rec709-8" | "8bit" => VideoHdrMode::StandardSdr8Bit,
        _ => VideoHdrMode::DolbyVision81Hdr10,
    }
}

fn parse_fps_mode(s: &str) -> VideoFpsMode {
    match s.to_ascii_lowercase().as_str() {
        "native" | "purist" | "source" | "src" | "orig" | "original" => VideoFpsMode::PuristNativeFps,
        "24" | "24p" | "24hz" | "cinema24" => VideoFpsMode::Cinema24Shutter,
        "blend" | "blend60" => VideoFpsMode::Cinema60Blend,
        "60" | "60hz" | "60fps" | "smooth" | "ofa" => VideoFpsMode::Smooth60AdaOfa,
        _ => VideoFpsMode::Smooth60AdaOfa,
    }
}

fn parse_enc_mode(s: &str) -> VideoEncoderMode {
    match s.to_ascii_lowercase().as_str() {
        "av1" | "av1-10b" | "nvenc-av1" => VideoEncoderMode::AdaNvencAv1_10,
        "x265" | "archival" => VideoEncoderMode::ArchivalX26510,
        _ => VideoEncoderMode::AdaNvencHevc10,
    }
}

fn parse_sr_mode(s: &str) -> VideoSrMode {
    match s.to_ascii_lowercase().as_str() {
        "cascade" | "ultra" | "esr+vsr" => VideoSrMode::CascadedUltra,
        "vsr" | "rtxvsr" | "rtx" => VideoSrMode::RtxVsrGpu,
        "esrgan" | "neural" | "ai" | "dml" => VideoSrMode::RealEsrganGpu,
        "cuda" | "analytic" | "fast" => VideoSrMode::AnalyticCuda,
        _ => VideoSrMode::AutoSmart,
    }
}

fn parse_face_mode(s: &str) -> VideoFaceRestoreMode {
    match s.to_ascii_lowercase().as_str() {
        "on" | "force" | "1" | "true" => VideoFaceRestoreMode::ForceOn,
        "off" | "0" | "false" | "no" => VideoFaceRestoreMode::Off,
        _ => VideoFaceRestoreMode::AutoLowRes,
    }
}

fn parse_presr_mode(s: &str) -> VideoPreSrMode {
    match s.to_ascii_lowercase().as_str() {
        "on" | "force" | "1" | "true" => VideoPreSrMode::ForceOn,
        "off" | "0" | "false" | "no" => VideoPreSrMode::Off,
        _ => VideoPreSrMode::AutoLowRes,
    }
}

fn parse_res_mode(s: &str) -> VideoResolutionMode {
    match s.to_ascii_lowercase().as_str() {
        "1080p" | "1080" | "fhd" => VideoResolutionMode::Res1080p,
        _ => VideoResolutionMode::Res4K,
    }
}

fn parse_audio_profile(s: &str) -> Mp4AudioProfile {
    match s.to_ascii_lowercase().as_str() {
        "flac2496+ac3" => Mp4AudioProfile::Flac2496PlusAc3Compat,
        "flac2496" => Mp4AudioProfile::Flac2496Only,
        "alac2496+eac3" => Mp4AudioProfile::Alac2496PlusEac3Compat,
        "aac48k" | "youtube" | "yt" | "aac" => Mp4AudioProfile::Aac48k384YouTube,
        _ => Mp4AudioProfile::Flac2496PlusEac3Compat,
    }
}

fn default_flac_out(inp: &Path, out_dir: Option<&Path>) -> PathBuf {
    let stem = inp.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
    let base = out_dir
        .map(Path::to_path_buf)
        .or_else(|| inp.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join(format!("{}_24b96k.flac", stem))
}

fn parse_img_hdr(s: &str) -> ImageHdrMode {
    match s.to_ascii_lowercase().as_str() {
        "hlg" => ImageHdrMode::HdrHlgBt2020_16,
        "sdr" | "sdr16" | "srgb" => ImageHdrMode::SdrRgb16,
        _ => ImageHdrMode::HdrPqBt2020_16,
    }
}

fn parse_img_sr(s: &str) -> ImageSrMode {
    match s.to_ascii_lowercase().as_str() {
        "vsr" | "rtxvsr" | "vsr1x" | "vsr-fast" => ImageSrMode::RtxVsrFast,
        "vsr-ensemble" | "vsr_d4" | "vsr-d4" | "d4" | "ensemble" => ImageSrMode::RtxVsrEnsemble,
        "esrgan" | "dml" | "neural" | "ai" => ImageSrMode::RealEsrganGpu,
        "hybrid" | "vsr+esrgan" | "both" => ImageSrMode::HybridVsrEsrgan,
        "cuda" | "analytic" | "fast" => ImageSrMode::AnalyticCuda,
        _ => ImageSrMode::AutoSmart,
    }
}

fn parse_img_scale(s: &str) -> ImageScaleTarget {
    let low = s.to_ascii_lowercase();
    if low == "orig" || low == "original" {
        ImageScaleTarget::Original
    } else if let Ok(mp) = low.trim_end_matches("mp").parse::<f32>() {
        ImageScaleTarget::Megapixels(mp.clamp(0.25, 24.0))
    } else {
        ImageScaleTarget::Megapixels(24.0)
    }
}

fn default_png_out(inp: &Path, out_dir: Option<&Path>, tag: &str) -> PathBuf {
    let stem = inp.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
    let base = out_dir
        .map(Path::to_path_buf)
        .or_else(|| inp.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join(format!("{}_{}.png", stem, tag))
}

/// Parses a Win32 `OPENFILENAMEW` UTF-16 buffer (single file or `OFN_ALLOWMULTISELECT` dir + names).
fn hc_parse_ofn_multi_buf(buf: &[u16]) -> Vec<PathBuf> {
    let mut segs: Vec<String> = Vec::new();
    let mut start = 0usize;
    while start < buf.len() {
        let rel_end = buf[start..].iter().position(|&c| c == 0).unwrap_or(buf.len() - start);
        if rel_end == 0 {
            break;
        }
        segs.push(String::from_utf16_lossy(&buf[start..start + rel_end]));
        start += rel_end + 1;
    }
    match segs.len() {
        0 => Vec::new(),
        1 => vec![PathBuf::from(&segs[0])],
        _ => {
            let dir = PathBuf::from(&segs[0]);
            segs[1..].iter().map(|name| dir.join(name)).collect()
        }
    }
}

fn hc_inspect_any(path: &Path) -> Result<ConversionVerifyReport, String> {
    let is_png = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("png"))
        .unwrap_or(false);
    if is_png {
        hc_img_verify_png_output(path)
    } else {
        let mut rep = verify_converted_output(path)?;
        if rep.is_video {
            hc_append_gpu_audit_check(&mut rep, path, 4);
        }
        Ok(rep)
    }
}

fn default_mp4_out_for_cfg(
    inp: &Path,
    out_dir: Option<&Path>,
    merged: bool,
    cfg: &VideoConvertConfig,
) -> PathBuf {
    let stem = inp.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
    let base = out_dir
        .map(Path::to_path_buf)
        .or_else(|| inp.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let prefix = if merged { "_merged_" } else { "_" };
    base.join(format!(
        "{}{}{}{}_{}.mp4",
        stem,
        prefix,
        cfg.resolution.cli_tag(),
        cfg.fps_mode.file_suffix_tag(),
        cfg.hdr_mode.hc_vid_cli_tag()
    ))
}

fn default_mp4_out(inp: &Path, out_dir: Option<&Path>, merged: bool, mode: VideoHdrMode) -> PathBuf {
    let cfg = VideoConvertConfig {
        hdr_mode: mode,
        ..Default::default()
    };
    default_mp4_out_for_cfg(inp, out_dir, merged, &cfg)
}

fn run_self_test(on_log: &mut dyn FnMut(&str)) -> Result<ConversionVerifyReport, String> {
    let tools = discover_media_tools()?;
    let dir = env::temp_dir().join("hyper_converter_selftest");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir selftest: {}", e))?;

    let mp3_in = dir.join("test_src.mp3");
    let flac_out = dir.join("test_out_24b96k.flac");
    let clip1 = dir.join("clip1_720p24.mp4");
    let clip2 = dir.join("clip2_1080p30.mp4");
    let mp4_out = dir.join("merged_4k60_dovi_flac2496_eac3.mp4");

    on_log("[self-test] Synthesizing test MP3 (44.1 kHz, 192 kbps)...");
    let ok_mp3 = hc_cmd_no_window(&tools.ffmpeg)
        .args([
            "-v", "error", "-y", "-f", "lavfi",
            "-i", "sine=frequency=1000:sample_rate=44100:duration=2",
            "-c:a", "libmp3lame", "-b:a", "192k",
        ])
        .arg(&mp3_in)
        .status()
        .map_err(|e| format!("synth mp3: {}", e))?;
    if !ok_mp3.success() {
        return Err("Failed to synthesize test MP3".to_string());
    }

    on_log("[self-test] Converting MP3 -> 24-bit/96 kHz FLAC...");
    let acfg = AudioConvertConfig::default();
    let arep = convert_audio_to_flac2496(&mp3_in, &flac_out, &acfg, &mut |_, _| {})?;
    let aver = verify_converted_output(&flac_out)?;
    on_log(&format!(
        "[self-test] Audio: {} | peak_after={:.2} dBFS | cutoff={:.1} kHz | speed={:.1}x",
        aver.summary, arep.peak_after_dbfs, arep.detected_cutoff_khz, arep.realtime_x
    ));
    if !aver.all_passed {
        return Err(format!("FLAC verification failed: {}", aver.summary));
    }

    on_log("[self-test] Synthesizing multi-input clips (720p24 + 1080p30)...");
    let ok_c1 = hc_cmd_no_window(&tools.ffmpeg)
        .args([
            "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:duration=0.4",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=0.4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest",
        ])
        .arg(&clip1)
        .status()
        .map_err(|e| format!("synth clip1: {}", e))?;
    let ok_c2 = hc_cmd_no_window(&tools.ffmpeg)
        .args([
            "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=0.4",
            "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=0.4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest",
        ])
        .arg(&clip2)
        .status()
        .map_err(|e| format!("synth clip2: {}", e))?;
    if !ok_c1.success() || !ok_c2.success() {
        return Err("Failed to synthesize test video clips".to_string());
    }

    on_log("[self-test] Merging 2 clips -> 4K60 DoVi 8.1 + HDR10 + FLAC 24/96 + E-AC-3 MP4...");
    let vcfg = VideoConvertConfig::default();
    let vrep = convert_videos_to_4k60_mp4(
        &[clip1.clone(), clip2],
        None,
        &mp4_out,
        &vcfg,
        &mut |p, msg| {
            if (p * 100.0) as u32 % 25 == 0 {
                on_log(&format!("[{:3.0}%] {}", p * 100.0, msg));
            }
        },
    )?;
    on_log(&format!(
        "[self-test] Video: PASS | {} | cuda={} | roi_gain={:.1}% | ada={} | frames={}->{} | rpus={} | maxCLL={} | avg={:.1}fps | size={} KB",
        vrep.verify.summary,
        vrep.cuda_used,
        vrep.est_roi_gain_pct,
        vrep.ada_nvenc_ready,
        vrep.frames_in,
        vrep.frames_out,
        vrep.dovi_rpus_injected,
        vrep.max_cll_nits,
        vrep.avg_fps,
        vrep.output_bytes / 1024
    ));
    for c in &vrep.verify.checks {
        on_log(&format!(
            "  {} {:24} -> {}",
            if c.passed { "[PASS]" } else { "[FAIL]" },
            c.label,
            c.detail
        ));
    }
    if !vrep.verify.all_passed {
        return Ok(vrep.verify);
    }

    // Standard Color SDR 8-bit Rec.709 video self-test at 1080p60 (verifies both 4K60 & 1080p60!)
    let sdr_out = dir.join("clip1_1080p60_sdr8.mp4");
    on_log("[self-test] Converting clip1 -> 1080p60 Standard SDR (Rec.709 8-bit) + FLAC 24/96 + E-AC-3 MP4...");
    let sdr_cfg = VideoConvertConfig {
        resolution: VideoResolutionMode::Res1080p,
        hdr_mode: VideoHdrMode::StandardSdr8Bit,
        ..Default::default()
    };
    let sdr_rep = convert_videos_to_4k60_mp4(std::slice::from_ref(&clip1), None, &sdr_out, &sdr_cfg, &mut |_, _| {})?;
    on_log(&format!(
        "[self-test] Video 1080p SDR: {} | cuda={} | rpus={} | maxCLL={} | avg={:.1}fps | size={} KB",
        sdr_rep.verify.summary,
        sdr_rep.cuda_used,
        sdr_rep.dovi_rpus_injected,
        sdr_rep.max_cll_nits,
        sdr_rep.avg_fps,
        sdr_rep.output_bytes / 1024
    ));
    for c in &sdr_rep.verify.checks {
        on_log(&format!(
            "  {} {:24} -> {}",
            if c.passed { "[PASS]" } else { "[FAIL]" },
            c.label,
            c.detail
        ));
    }
    if !sdr_rep.verify.all_passed || sdr_rep.dovi_rpus_injected != 0 || sdr_rep.out_w != 1920 || sdr_rep.out_h != 1080 {
        return Err(format!("1080p60 Standard SDR verification failed: {}", sdr_rep.verify.summary));
    }

    // YouTube 4K60 HDR10 GPU NVENC self-test (MDCV/CLLI PREFIX_SEI + hvc1 + mdcv/clli boxes + AAC-LC 48k 384k)
    let yt_out = dir.join("clip1_4k60_yt_hdr10.mp4");
    on_log("[self-test] Converting clip1 -> YouTube 4K60 HDR10 (GPU NVENC + MDCV/CLLI + AAC-LC 48k)...");
    let yt_cfg = VideoConvertConfig::youtube_4k60_hdr10_preset();
    let yt_rep = convert_videos_to_4k60_mp4(std::slice::from_ref(&clip1), None, &yt_out, &yt_cfg, &mut |_, _| {})?;
    let yt_probe = stackc_hyperwin::hyper_conv_media::probe_media(&yt_out)?;
    let yt_v = yt_probe.video.as_ref().ok_or_else(|| "missing video in YouTube HDR10 self-test".to_string())?;
    on_log(&format!(
        "[self-test] YouTube HDR10: {} | tag={} | zc_nvenc={} qp_roi={} | MDCV={} CLLI={} DoVi={} | audio={}@{}Hz | avg={:.1}fps",
        yt_rep.verify.summary,
        yt_v.codec_tag,
        yt_rep.direct_nvenc_zero_copy,
        yt_rep.qp_roi_frames,
        yt_v.has_hdr10_mastering,
        yt_v.has_hdr10_cll,
        yt_v.has_dovi,
        yt_probe.audio_streams.first().map(|a| a.codec_name.as_str()).unwrap_or("none"),
        yt_probe.audio_streams.first().map(|a| a.sample_rate_hz).unwrap_or(0),
        yt_rep.avg_fps,
    ));
    for c in &yt_rep.verify.checks {
        on_log(&format!(
            "  {} {:24} -> {}",
            if c.passed { "[PASS]" } else { "[FAIL]" },
            c.label,
            c.detail
        ));
    }
    if !yt_rep.verify.all_passed
        || yt_v.has_dovi
        || !yt_v.has_hdr10_mastering
        || !yt_v.has_hdr10_cll
        || yt_probe.audio_streams.len() != 1
        || yt_probe.audio_streams[0].codec_name != "aac"
        || yt_probe.audio_streams[0].sample_rate_hz != 48_000
    {
        return Err(format!("YouTube 4K60 HDR10 verification failed: {}", yt_rep.verify.summary));
    }

    // 4K60 AV1 10-bit HDR10 Direct Zero-Copy NVENC self-test
    let av1_out = dir.join("clip1_4k60_av1_hdr10.mp4");
    on_log("[self-test] Converting clip1 -> 4K60 AV1 10-bit HDR10 (Direct Zero-Copy NVENC)...");
    let mut av1_cfg = VideoConvertConfig::youtube_4k60_hdr10_preset();
    av1_cfg.encoder_mode = VideoEncoderMode::AdaNvencAv1_10;
    av1_cfg.sr_mode = VideoSrMode::AnalyticCuda;
    let av1_rep = convert_videos_to_4k60_mp4(&[clip1], None, &av1_out, &av1_cfg, &mut |_, _| {})?;
    let av1_probe = stackc_hyperwin::hyper_conv_media::probe_media(&av1_out)?;
    let av1_v = av1_probe.video.as_ref().ok_or_else(|| "missing video in AV1 HDR10 self-test".to_string())?;
    let av1_ga = hc_audit_video_file_gpu(&av1_out, 4)?;
    on_log(&format!(
        "[self-test] AV1 10b HDR10: {} | codec={} zc_nvenc={} qp_roi={} | MDCV={} CLLI={} | avg={:.1}fps | {}",
        av1_rep.verify.summary,
        av1_rep.codec_name,
        av1_rep.direct_nvenc_zero_copy,
        av1_rep.qp_roi_frames,
        av1_v.has_hdr10_mastering,
        av1_v.has_hdr10_cll,
        av1_rep.avg_fps,
        av1_ga.summary,
    ));
    if !av1_rep.verify.all_passed
        || !av1_rep.direct_nvenc_zero_copy
        || av1_rep.codec_name != "av1"
        || av1_v.codec_name != "av1"
        || !av1_v.has_hdr10_mastering
        || !av1_v.has_hdr10_cll
        || !av1_ga.passed
    {
        return Err(format!(
            "AV1 10-bit HDR10 Direct NVENC verification failed: zc={} codec={}/{} mdcv={} clli={} | {} | {}",
            av1_rep.direct_nvenc_zero_copy,
            av1_rep.codec_name,
            av1_v.codec_name,
            av1_v.has_hdr10_mastering,
            av1_v.has_hdr10_cll,
            av1_rep.verify.summary,
            av1_ga.summary
        ));
    }

    run_self_test_sr_and_lowres(&tools, &dir, on_log)?;

    // Image self-test: 1500x1000 JPG -> 24 MP (6000x4000) upscale + 1.0 MP downscale HDR PNG
    let jpg_in = dir.join("test_src_3x2.jpg");
    let png_24mp = dir.join("test_out_24mp_hdr16.png");
    let png_1mp = dir.join("test_out_1mp_hdr16.png");
    on_log("[self-test] Synthesizing test JPG (1500x1000, 3:2)...");
    let ok_jpg = hc_cmd_no_window(&tools.ffmpeg)
        .args([
            "-v", "error", "-y", "-f", "lavfi",
            "-i", "mandelbrot=size=1500x1000:rate=1",
            "-frames:v", "1", "-q:v", "3",
        ])
        .arg(&jpg_in)
        .status()
        .map_err(|e| format!("synth jpg: {}", e))?;
    if !ok_jpg.success() {
        return Err("Failed to synthesize test JPG".to_string());
    }
    let icfg_up = ImageConvertConfig {
        scale_target: ImageScaleTarget::Megapixels(24.0),
        ..Default::default()
    };
    let irep_up = convert_image_to_hdr_png(&jpg_in, &png_24mp, &icfg_up, &mut |_, _| {})?;
    let iver_up = hc_img_verify_png_output(&png_24mp)?;
    on_log(&format!(
        "[self-test] Image UP: {} | engine={} | d4={} tiles={} | cuda={} | ar_err={:.4}% | audit=seam:{:.3}/isl:{:.3}%/ok={} | size={} KB",
        iver_up.summary, irep_up.sr_engine_used, irep_up.d4_views, irep_up.tiles_used,
        irep_up.cuda_used, irep_up.aspect_err_pct,
        irep_up.audit_seam_ratio, irep_up.audit_island_pct, irep_up.audit_passed,
        irep_up.output_bytes / 1024
    ));
    if !iver_up.all_passed || !irep_up.audit_passed || irep_up.dst_w != 6000 || irep_up.dst_h != 4000 {
        return Err(format!("24 MP HDR PNG check failed: {} | audit_ok={}", iver_up.summary, irep_up.audit_passed));
    }

    let icfg_dn = ImageConvertConfig {
        scale_target: ImageScaleTarget::Megapixels(1.0),
        ..Default::default()
    };
    let irep_dn = convert_image_to_hdr_png(&jpg_in, &png_1mp, &icfg_dn, &mut |_, _| {})?;
    let iver_dn = hc_img_verify_png_output(&png_1mp)?;
    on_log(&format!(
        "[self-test] Image DN: {} | engine={} | ar_err={:.4}% | size={} KB",
        iver_dn.summary, irep_dn.sr_engine_used, irep_dn.aspect_err_pct, irep_dn.output_bytes / 1024
    ));
    if !iver_dn.all_passed || irep_dn.aspect_err_pct >= 0.2 || !irep_dn.sr_engine_used.contains("Downscale") {
        return Err(format!("1 MP downscale HDR PNG check failed: {} | engine={}", iver_dn.summary, irep_dn.sr_engine_used));
    }

    // AI Video Director Stages 2+3 self-test (fixed-memory RAG + Piper 24/96 FLAC speech)
    if hv_pipe_runtime_ready() {
        on_log("[self-test] Running AI Video Director Stages 2+3 (RAG storyboard + 24/96 speech)...");
        let dwork = dir.join("director_selftest");
        let dscript = "[STYLE: cinematic sci-fi noir]\
                       [CHAR_A: detective in dark trenchcoat]\
                       [NARRATOR: \"Self test AI Video Director timeline verified.\"]\
                       [CHAR_A SPEAKS: \"Speech and lip sync audio are locked.\"]";
        let dcfg = DirectorPipelineConfig {
            target_duration_s: 10.0,
            hdr_mode: VideoHdrMode::StandardSdr8Bit,
            ..Default::default()
        };
        let (sb, sp, _) = hv_pipe_plan_and_preview_speech(dscript, &dwork, &dcfg)?;
        let dver = verify_converted_output(&sp.master_flac_2496)?;
        on_log(&format!(
            "[self-test] AI Director: {} | {} | speech={} lipsync_16k={}",
            dver.summary, sb.summary, sp.speaking_beats, sp.lipsync_wavs_written
        ));
        if !dver.all_passed || sp.speaking_beats != 2 || sp.lipsync_wavs_written != 1 || sb.max_beat_tokens > 256 {
            return Err(format!("AI Director self-test failed: {}", dver.summary));
        }
    }
    Ok(vrep.verify)
}

fn run_self_test_sr_and_lowres(
    tools: &stackc_hyperwin::hyper_conv_media::ToolPaths,
    dir: &Path,
    on_log: &mut dyn FnMut(&str),
) -> Result<(), String> {
    // Stage A4 stress test: 360p -> 4K60 HDR10 with FORCED Ada OFA + GPU Visual Artifact Audit
    let clip360 = dir.join("clip_360p24_motion.mp4");
    let ofa_stress_out = dir.join("clip_360p_4k60_forced_ofa.mp4");
    on_log("[self-test] Running 360p -> 4K60 HDR10 forced-OFA GPU artifact stress test...");
    let ok_360 = hc_cmd_no_window(&tools.ffmpeg)
        .args([
            "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=0.6",
            "-f", "lavfi", "-i", "sine=frequency=520:sample_rate=48000:duration=0.6",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-b:v", "500k",
            "-c:a", "aac", "-b:a", "128k", "-shortest",
        ])
        .arg(&clip360)
        .status()
        .map_err(|e| format!("synth clip360: {}", e))?;
    if !ok_360.success() {
        return Err("Failed to synthesize 360p OFA stress clip".to_string());
    }
    let mut ofa_stress_cfg = VideoConvertConfig::youtube_4k60_hdr10_preset();
    ofa_stress_cfg.force_ada_ofa = true;
    ofa_stress_cfg.sr_mode = VideoSrMode::AnalyticCuda;
    let ofa_rep = convert_videos_to_4k60_mp4(std::slice::from_ref(&clip360), None, &ofa_stress_out, &ofa_stress_cfg, &mut |_, _| {})?;
    let ga = hc_audit_video_file_gpu(&ofa_stress_out, 6)?;
    on_log(&format!(
        "[self-test] 360p Forced-OFA GPU Audit: {} | {}",
        if ga.passed { "PASS" } else { "FAIL" },
        ga.summary
    ));
    if !ofa_rep.cuda_used || !ga.passed {
        return Err(format!("360p Forced-OFA GPU audit failed: cuda={} | {}", ofa_rep.cuda_used, ga.summary));
    }

    if hc_vsr_runtime_active_cached() {
        let vsr_out = dir.join("clip_360p_4k60_rtx_vsr_hdr10.mp4");
        on_log("[self-test] Running 360p -> 4K60 HDR10 Hardware RTX VSR (zero-copy D3D11->CUDA) check...");
        let mut vsr_cfg = VideoConvertConfig::youtube_4k60_hdr10_preset();
        vsr_cfg.sr_mode = VideoSrMode::RtxVsrGpu;
        vsr_cfg.fps_mode = VideoFpsMode::PuristNativeFps;
        let vsr_rep = convert_videos_to_4k60_mp4(std::slice::from_ref(&clip360), None, &vsr_out, &vsr_cfg, &mut |_, _| {})?;
        let vga = hc_audit_video_file_gpu(&vsr_out, 6)?;
        on_log(&format!(
            "[self-test] Hardware RTX VSR HDR10: {} | vsr={} active={} cuda={} | {:.1}fps | {}",
            if vga.passed { "PASS" } else { "FAIL" },
            vsr_rep.vsr_used,
            vsr_rep.vsr_confirmed_active,
            vsr_rep.cuda_used,
            vsr_rep.avg_fps,
            vga.summary
        ));
        if !vsr_rep.vsr_used || !vsr_rep.vsr_confirmed_active || !vsr_rep.cuda_used || !vga.passed {
            return Err(format!(
                "Hardware RTX VSR self-test failed: vsr={} active={} cuda={} | {}",
                vsr_rep.vsr_used, vsr_rep.vsr_confirmed_active, vsr_rep.cuda_used, vga.summary
            ));
        }
    }

    if hc_esr_runtime_ready() {
        let esr_out = dir.join("clip_360p_4k60_esrgan_hdr10.mp4");
        on_log("[self-test] Running 360p -> 4K60 HDR10 Real-ESRGAN DirectML GPU check...");
        let mut esr_cfg = VideoConvertConfig::youtube_4k60_hdr10_preset();
        esr_cfg.sr_mode = VideoSrMode::RealEsrganGpu;
        esr_cfg.fps_mode = VideoFpsMode::PuristNativeFps;
        let esr_rep = convert_videos_to_4k60_mp4(&[clip360], None, &esr_out, &esr_cfg, &mut |_, _| {})?;
        let ega = hc_audit_video_file_gpu(&esr_out, 6)?;
        on_log(&format!(
            "[self-test] Real-ESRGAN DML HDR10: {} | esrgan={} cuda={} presr={} | {:.1}fps | {}",
            if ega.passed { "PASS" } else { "FAIL" },
            esr_rep.esrgan_used,
            esr_rep.cuda_used,
            esr_rep.presr_frames_cleaned,
            esr_rep.avg_fps,
            ega.summary
        ));
        if !esr_rep.esrgan_used || !esr_rep.cuda_used || !ega.passed {
            return Err(format!(
                "Real-ESRGAN DML self-test failed: esrgan={} cuda={} | {}",
                esr_rep.esrgan_used, esr_rep.cuda_used, ega.summary
            ));
        }

        // 240p -> 4K60 HDR10 Cascaded Pre-SR + Real-ESRGAN + Stage-2 VSR/Catmull-Rom + Curved OFA + HyperTSR 2.0
        let clip240 = dir.join("clip_240p24_lowres.mp4");
        let out240 = dir.join("clip_240p_4k60_cascade_hdr10.mp4");
        on_log("[self-test] Running 240p -> 4K60 HDR10 low-res music-video upgrade check...");
        let ok_240 = hc_cmd_no_window(&tools.ffmpeg)
            .args([
                "-v", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=426x240:rate=24:duration=0.35",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.35",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-b:v", "220k",
                "-c:a", "aac", "-b:a", "96k", "-shortest",
            ])
            .arg(&clip240)
            .status()
            .map_err(|e| format!("synth clip240: {}", e))?;
        if !ok_240.success() {
            return Err("Failed to synthesize 240p low-res test clip".to_string());
        }
        let mut cfg240 = VideoConvertConfig::youtube_4k60_hdr10_preset();
        cfg240.sr_mode = VideoSrMode::AutoSmart;
        cfg240.face_restore_mode = VideoFaceRestoreMode::Off;
        let rep240 = convert_videos_to_4k60_mp4(&[clip240], None, &out240, &cfg240, &mut |_, _| {})?;
        let ga240 = hc_audit_video_file_gpu(&out240, 6)?;
        on_log(&format!(
            "[self-test] 240p->4K60 HDR10: {} | esrgan={} cascade={} cuda={} presr={} ofa10={} tsr={} | {:.1}fps | {}",
            if ga240.passed { "PASS" } else { "FAIL" },
            rep240.esrgan_used,
            rep240.cascaded_vsr_used,
            rep240.cuda_used,
            rep240.presr_frames_cleaned,
            rep240.ofa_10bit_frames,
            rep240.hypertsr_frames,
            rep240.avg_fps,
            ga240.summary
        ));
        if !rep240.esrgan_used || !rep240.cuda_used || rep240.presr_frames_cleaned == 0 || !ga240.passed {
            return Err(format!(
                "240p->4K60 HDR10 check failed: esr={} cuda={} presr={} ofa10={} tsr={} | {}",
                rep240.esrgan_used, rep240.cuda_used, rep240.presr_frames_cleaned,
                rep240.ofa_10bit_frames, rep240.hypertsr_frames, ga240.summary
            ));
        }
    }

    // Native 29.97 fps (30000/1001) -> 4K Native HDR10 exact cadence & frame-count check
    let clip_ntsc = dir.join("clip_360p_2997.mp4");
    let out_ntsc = dir.join("clip_360p_4k_native_hdr10.mp4");
    on_log("[self-test] Running 29.97fps (30000/1001) -> 4K Native HDR10 cadence check...");
    let ok_ntsc = hc_cmd_no_window(&tools.ffmpeg)
        .args([
            "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30000/1001:duration=0.5",
            "-f", "lavfi", "-i", "sine=frequency=523:sample_rate=48000:duration=0.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest",
        ])
        .arg(&clip_ntsc)
        .status()
        .map_err(|e| format!("synth clip_ntsc: {}", e))?;
    if !ok_ntsc.success() {
        return Err("Failed to synthesize 29.97fps test clip".to_string());
    }
    let mut nat_cfg = VideoConvertConfig::youtube_4k60_hdr10_preset();
    nat_cfg.fps_mode = VideoFpsMode::PuristNativeFps;
    let nat_rep = convert_videos_to_4k60_mp4(&[clip_ntsc], None, &out_ntsc, &nat_cfg, &mut |_, _| {})?;
    on_log(&format!(
        "[self-test] Native 29.97fps HDR10: {} | frames={}->{} | out_fps={:.3} | size={} KB",
        nat_rep.verify.summary, nat_rep.frames_in, nat_rep.frames_out, nat_rep.out_fps, nat_rep.output_bytes / 1024
    ));
    if !nat_rep.verify.all_passed
        || (nat_rep.out_fps - 29.970).abs() >= 0.05
        || nat_rep.frames_out != nat_rep.frames_in
    {
        return Err(format!(
            "Native 29.97fps HDR10 check failed: passed={} fps={:.3} frames={}->{} | {}",
            nat_rep.verify.all_passed, nat_rep.out_fps, nat_rep.frames_in, nat_rep.frames_out, nat_rep.verify.summary
        ));
    }
    Ok(())
}

fn hc_run_director_cli(args: &[String]) -> ExitCode {
    let mut prompt_text = String::new();
    let mut out: Option<PathBuf> = None;
    let mut preview_only = false;
    let mut clear_cache = false;
    let mut cfg = DirectorPipelineConfig::default();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" if i + 1 < args.len() => { prompt_text = args[i + 1].clone(); i += 2; }
            "--prompt-file" if i + 1 < args.len() => {
                match std::fs::read_to_string(&args[i + 1]) {
                    Ok(t) => prompt_text = t,
                    Err(e) => { eprintln!("ERROR reading prompt file: {}", e); return ExitCode::from(1); }
                }
                i += 2;
            }
            "-o" | "--out" if i + 1 < args.len() => { out = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--duration" if i + 1 < args.len() => { cfg.target_duration_s = args[i + 1].parse::<f32>().unwrap_or(120.0).clamp(5.0, 300.0); i += 2; }
            "--res" if i + 1 < args.len() => { cfg.resolution = parse_res_mode(&args[i + 1]); i += 2; }
            "--continuity" if i + 1 < args.len() => { cfg.continuity_mode = ContinuityMode::hv_dir_continuity_from_str(&args[i + 1]); i += 2; }
            "--transition" if i + 1 < args.len() => { cfg.transition_mode = SceneTransitionMode::hv_pipe_transition_from_str(&args[i + 1]); i += 2; }
            "--quality" if i + 1 < args.len() => { cfg.cinema_q6k = args[i + 1].eq_ignore_ascii_case("cinema") || args[i + 1].eq_ignore_ascii_case("q6k"); i += 2; }
            "--look" if i + 1 < args.len() => { cfg.look_preset = CinemaLookPreset::hv_phys_look_from_str(&args[i + 1]); i += 2; }
            "--physics" if i + 1 < args.len() => { cfg.physics_mode = PhysicsMode::hv_phys_mode_from_str(&args[i + 1]); i += 2; }
            "--ref-image" if i + 1 < args.len() => { cfg.hero_ref_image = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--color" | "--hdr" if i + 1 < args.len() => { cfg.hdr_mode = parse_hdr_mode(&args[i + 1]); i += 2; }
            "--fps" | "--cadence" if i + 1 < args.len() => { cfg.fps_mode = parse_fps_mode(&args[i + 1]); i += 2; }
            "--no-turbo" => { cfg.enable_turbo_diffusion = false; i += 1; }
            "--no-pareto" => { cfg.enable_pareto_scheduler = false; i += 1; }
            "--bg-audio" if i + 1 < args.len() => { cfg.bg_bed_wav = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--seed" if i + 1 < args.len() => { cfg.base_seed = args[i + 1].parse::<i64>().unwrap_or(1024); i += 2; }
            "--fresh" => { cfg.resume_existing = false; i += 1; }
            "--clear-cache" => { clear_cache = true; i += 1; }
            "--no-lipsync" => { cfg.enable_lipsync = false; i += 1; }
            "--draft" => { cfg.draft_tae_mode = true; i += 1; }
            "--hires-polish" => { cfg.hires_polish = true; i += 1; }
            "--no-hires-polish" => { cfg.hires_polish = false; i += 1; }
            "--no-dgl" => { cfg.use_dgl_batch = false; i += 1; }
            "--no-gfpgan" => { cfg.enable_gfpgan = false; i += 1; }
            "--no-ofa" => { cfg.enable_ofa_60fps = false; i += 1; }
            "--no-score" => { cfg.enable_auto_score = false; i += 1; }
            "--no-subs" => { cfg.enable_subtitles = false; i += 1; }
            "--llm-expand" => { cfg.use_local_llm_writer = true; i += 1; }
            "--hires" => { cfg.want_high_res = true; i += 1; }
            "--preview-only" => { preview_only = true; i += 1; }
            _ => i += 1,
        }
    }
    let work_dir = env::temp_dir().join("hyper_video_director_cli");
    if clear_cache {
        if let Ok((n, b)) = hv_pipe_clear_director_cache(&work_dir) {
            println!("CLEARED {} cache files ({:.1} MB); output .mp4 files preserved.", n, b as f64 / 1_048_576.0);
        }
        if prompt_text.trim().is_empty() { return ExitCode::SUCCESS; }
    }
    if prompt_text.trim().is_empty() {
        eprintln!("Usage: hyper_converter director (--prompt \"...\" | --prompt-file script.txt) [--duration 120] [--res 1080p|4k] [--fps 60|24] [--quality fast|cinema] [--look film35|raw|noir|oil|anime|natural] [--physics verify|sim3d|off] [--ref-image img.png] [--continuity film|onetake|fast] [--transition dissolve|cut|dip] [--color dovi81|hdr10|sdr10|sdr8] [--hires-polish] [--no-turbo] [--no-pareto] [--fresh] [--seed N] [--clear-cache] [--preview-only] [-o out.mp4]");
        return ExitCode::from(2);
    }
    if preview_only {
        match hv_pipe_plan_and_preview_speech(&prompt_text, &work_dir, &cfg) {
            Ok((sb, sp, sb_json)) => {
                println!("OK PREVIEW | {} | {} | storyboard={}", sb.summary, sp.summary, sb_json.display());
                ExitCode::SUCCESS
            }
            Err(e) => { eprintln!("ERROR: {}", e); ExitCode::from(1) }
        }
    } else {
        let fps_tag = if cfg.fps_mode == VideoFpsMode::Cinema24Shutter { "24" } else { "60" };
        let dst = out.unwrap_or_else(|| PathBuf::from(format!("director_{}{}_{}.mp4", cfg.resolution.cli_tag(), fps_tag, cfg.hdr_mode.hc_vid_cli_tag())));
        match hv_pipe_run_full_director(&prompt_text, &dst, &work_dir, &cfg, &mut |p, m| {
            eprintln!("[{:3.0}%] {}", p * 100.0, m);
        }) {
            Ok(r) => { println!("OK {} | {}", r.output_mp4.display(), r.summary); ExitCode::SUCCESS }
            Err(e) => { eprintln!("ERROR: {}", e); ExitCode::from(1) }
        }
    }
}

fn hc_cli_run_audio(args: &[String]) -> ExitCode {
    if args.len() < 2 {
        eprintln!("Usage: hyper_converter audio <in> [-o out.flac] [--air purist|natural|warm] [--level 0..8]");
        return ExitCode::from(2);
    }
    let inp = PathBuf::from(&args[1]);
    let mut out: Option<PathBuf> = None;
    let mut cfg = AudioConvertConfig::default();
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" if i + 1 < args.len() => {
                out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--air" if i + 1 < args.len() => {
                cfg.air_mode = parse_air_mode(&args[i + 1]);
                i += 2;
            }
            "--level" if i + 1 < args.len() => {
                cfg.flac_level = args[i + 1].parse::<u8>().unwrap_or(5).min(8);
                i += 2;
            }
            _ => i += 1,
        }
    }
    let dst = out.unwrap_or_else(|| default_flac_out(&inp, None));
    match convert_audio_to_flac2496(&inp, &dst, &cfg, &mut |_, _| {}) {
        Ok(r) => {
            println!(
                "OK {} -> {} | {}Hz->{}Hz 24-bit | cutoff={:.1}kHz | peak {:.1}->{:.1} dBFS | avx2={} | {:.2}x",
                r.input.display(), r.output.display(), r.src_rate_hz, r.dst_rate_hz,
                r.detected_cutoff_khz, r.peak_before_dbfs, r.peak_after_dbfs, r.avx2_used, r.realtime_x
            );
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("ERROR: {}", e); ExitCode::from(1) }
    }
}

fn hc_cli_run_video(args: &[String]) -> ExitCode {
    let mut inputs = Vec::new();
    let mut out: Option<PathBuf> = None;
    let mut ext_audio: Option<PathBuf> = None;
    let mut cfg = VideoConvertConfig::default();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" if i + 1 < args.len() => { out = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--audio" if i + 1 < args.len() => { ext_audio = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--merge" => { cfg.job_mode = VideoJobMode::MergeMultiInputs; i += 1; }
            "--no-ofa" => { cfg.stream_ada_ofa = false; cfg.force_ada_ofa = false; i += 1; }
            "--ofa" => { cfg.stream_ada_ofa = true; cfg.force_ada_ofa = true; i += 1; }
            "--ofa-auto" => { cfg.stream_ada_ofa = true; cfg.force_ada_ofa = false; i += 1; }
            "--sr" if i + 1 < args.len() => { cfg.sr_mode = parse_sr_mode(&args[i + 1]); i += 2; }
            "--cascade" => { cfg.sr_mode = VideoSrMode::CascadedUltra; i += 1; }
            "--vsr" => { cfg.sr_mode = VideoSrMode::RtxVsrGpu; i += 1; }
            "--esrgan" => { cfg.sr_mode = VideoSrMode::RealEsrganGpu; i += 1; }
            "--no-esrgan" => { cfg.sr_mode = VideoSrMode::AnalyticCuda; i += 1; }
            "--face-restore" if i + 1 < args.len() => { cfg.face_restore_mode = parse_face_mode(&args[i + 1]); i += 2; }
            "--face" => { cfg.face_restore_mode = VideoFaceRestoreMode::ForceOn; i += 1; }
            "--no-face" => { cfg.face_restore_mode = VideoFaceRestoreMode::Off; i += 1; }
            "--presr" if i + 1 < args.len() => { cfg.presr_mode = parse_presr_mode(&args[i + 1]); i += 2; }
            "--no-presr" => { cfg.presr_mode = VideoPreSrMode::Off; i += 1; }
            "--hdr" | "--color" if i + 1 < args.len() => { cfg.hdr_mode = parse_hdr_mode(&args[i + 1]); i += 2; }
            "--res" if i + 1 < args.len() => { cfg.resolution = parse_res_mode(&args[i + 1]); i += 2; }
            "--fps" if i + 1 < args.len() => { cfg.fps_mode = parse_fps_mode(&args[i + 1]); i += 2; }
            "--native-fps" => { cfg.fps_mode = VideoFpsMode::PuristNativeFps; i += 1; }
            "--enc" if i + 1 < args.len() => { cfg.encoder_mode = parse_enc_mode(&args[i + 1]); i += 2; }
            "--nits" if i + 1 < args.len() => { cfg.peak_nits = args[i + 1].parse::<u32>().unwrap_or(1000).clamp(203, 4000); i += 2; }
            "--cq" if i + 1 < args.len() => { cfg.cq = args[i + 1].parse::<u8>().unwrap_or(18).clamp(10, 35); i += 2; }
            "--preset" if i + 1 < args.len() => {
                match args[i + 1].to_ascii_lowercase().as_str() {
                    "vlc4k60" => {
                        cfg.hdr_mode = VideoHdrMode::DolbyVision81Hdr10;
                        cfg.fps_mode = VideoFpsMode::Smooth60AdaOfa;
                        cfg.encoder_mode = VideoEncoderMode::AdaNvencHevc10;
                        cfg.audio_profile = Mp4AudioProfile::Flac2496PlusEac3Compat;
                        cfg.cq = 18;
                    }
                    "youtube4k60hdr" | "youtube" | "yt" | "yt4k60hdr" => cfg.apply_youtube_4k60_hdr10_preset(),
                    _ => {}
                }
                i += 2;
            }
            "--audio-profile" if i + 1 < args.len() => { cfg.audio_profile = parse_audio_profile(&args[i + 1]); i += 2; }
            a if !a.starts_with('-') => { inputs.push(PathBuf::from(a)); i += 1; }
            _ => i += 1,
        }
    }
    if inputs.is_empty() {
        eprintln!("Usage: hyper_converter video <in1> [in2...] [-o out.mp4] [--merge] [--preset youtube4k60hdr|vlc4k60] [--enc nvenc|av1|x265] [--sr auto|cascade|vsr|esrgan|cuda] [--face-restore auto|on|off] [--presr auto|on|off] [--res 1080p|4k] [--fps 60|native|24|blend] [--native-fps] [--color dovi81|youtube|hdr10|sdr10|sdr8] [--audio-profile flac2496+eac3|flac2496+ac3|flac2496|alac2496+eac3|aac48k]");
        return ExitCode::from(2);
    }
    let dst = out.unwrap_or_else(|| default_mp4_out_for_cfg(&inputs[0], None, inputs.len() > 1, &cfg));
    match convert_videos_to_4k60_mp4(&inputs, ext_audio.as_deref(), &dst, &cfg, &mut |p, m| {
        eprintln!("[{:3.0}%] {}", p * 100.0, m);
    }) {
        Ok(r) => {
            println!(
                "OK {} | {}x{} {:.2}fps {} | codec={} | zc_nvenc={} | qp_roi={} | tsr={} | ofa10={} | faces={} | presr={} | cascade={} | strobes={} | deint={} | audit_fixes={} | avg={:.1}fps | cuda={} | vsr={} (active={}) | esrgan={} | rpus={} | {}",
                r.output.display(), r.out_w, r.out_h, r.out_fps, r.hdr_mode,
                r.codec_name, r.direct_nvenc_zero_copy, r.qp_roi_frames, r.hypertsr_frames,
                r.ofa_10bit_frames, r.faces_restored, r.presr_frames_cleaned, r.cascaded_vsr_used,
                r.strobe_flashes_guarded, r.deinterlaced, r.online_audit_fixes, r.avg_fps,
                r.cuda_used, r.vsr_used, r.vsr_confirmed_active, r.esrgan_used,
                r.dovi_rpus_injected, r.verify.summary
            );
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("ERROR: {}", e); ExitCode::from(1) }
    }
}

fn hc_cli_run_image(args: &[String]) -> ExitCode {
    let mut inputs = Vec::new();
    let mut out: Option<PathBuf> = None;
    let mut cfg = ImageConvertConfig::default();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" if i + 1 < args.len() => { out = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--mp" if i + 1 < args.len() => { cfg.scale_target = parse_img_scale(&args[i + 1]); i += 2; }
            "--sr" if i + 1 < args.len() => { cfg.sr_mode = parse_img_sr(&args[i + 1]); i += 2; }
            "--vsr" => { cfg.sr_mode = ImageSrMode::RtxVsrEnsemble; i += 1; }
            "--esrgan" => { cfg.sr_mode = ImageSrMode::RealEsrganGpu; i += 1; }
            "--hybrid" => { cfg.sr_mode = ImageSrMode::HybridVsrEsrgan; i += 1; }
            "--hdr" if i + 1 < args.len() => { cfg.hdr_mode = parse_img_hdr(&args[i + 1]); i += 2; }
            "--nits" if i + 1 < args.len() => { cfg.peak_nits = args[i + 1].parse::<u32>().unwrap_or(1000).clamp(203, 4000); i += 2; }
            "--no-deblock" => { cfg.deblock_jpeg = false; i += 1; }
            a if !a.starts_with('-') => { inputs.push(PathBuf::from(a)); i += 1; }
            _ => i += 1,
        }
    }
    if inputs.is_empty() {
        eprintln!("Usage: hyper_converter image <in1> [in2...] [-o out.png] [--sr auto|vsr|vsr-ensemble|esrgan|hybrid|cuda] [--vsr|--esrgan|--hybrid] [--mp 24|16|12|8|4|2|1|orig] [--hdr pq|hlg|sdr16] [--nits 400|600|1000]");
        return ExitCode::from(2);
    }
    for (idx, inp) in inputs.iter().enumerate() {
        let dst = if idx == 0 && out.is_some() {
            out.clone().unwrap_or_else(|| default_png_out(inp, None, "hdr16"))
        } else {
            default_png_out(inp, None, "hdr16")
        };
        match convert_image_to_hdr_png(inp, &dst, &cfg, &mut |_, _| {}) {
            Ok(r) => println!(
                "OK {} -> {} | {}x{} ({:.2} MP, ar_err={:.3}%) | {} | engine={} vsr_active={} d4={} tiles={} | cuda={} | audit=seam:{:.3}/isl:{:.3}%/ok={} | {:.2}s",
                r.input.display(), r.output.display(), r.dst_w, r.dst_h, r.megapixels,
                r.aspect_err_pct, r.hdr_mode, r.sr_engine_used, r.vsr_confirmed_active,
                r.d4_views, r.tiles_used, r.cuda_used,
                r.audit_seam_ratio, r.audit_island_pct, r.audit_passed, r.elapsed_s
            ),
            Err(e) => { eprintln!("ERROR: {}", e); return ExitCode::from(1); }
        }
    }
    ExitCode::SUCCESS
}

fn hc_cli_run_vlc_opt(args: &[String]) -> ExitCode {
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("--status");
    let res = match mode {
        "--apply" | "--hdr" | "--hdr-tv" => vlc_opt_apply_now(VlcOptProfile::HdrDualDisplayGameMode).map(|r| r.summary),
        "--vsr" => vlc_opt_apply_now(VlcOptProfile::AcCinemaRtxVsr).map(|r| r.summary),
        "--battery" => vlc_opt_apply_now(VlcOptProfile::BatteryIgpuSave).map(|r| r.summary),
        "--hdmi" => vlc_opt_apply_now(VlcOptProfile::HdmiAvrPassthrough).map(|r| r.summary),
        "--restore" => vlc_opt_restore_backup(),
        "--launch" => vlc_opt_launch_boosted(args.get(2).map(PathBuf::from).as_deref(), VlcOptProfile::HdrDualDisplayGameMode),
        _ => {
            let a = vlc_opt_audit_install();
            let rc = vlc_opt_probe_live_rc(VLC_RC_DEFAULT_ADDR);
            println!(
                "VLC optimized={} | backup={} | hw={} | upscale={} | hdr={} | aout={} | net_cache={} | desync={} | rc_live={} playing={}",
                a.optimized, a.backup_exists, a.avcodec_hw, a.upscale_mode, a.hdr_mode,
                a.mmdevice_backend, a.network_caching, a.audio_desync, rc.reachable, rc.playing
            );
            return ExitCode::SUCCESS;
        }
    };
    match res {
        Ok(m) => { println!("OK {}", m); ExitCode::SUCCESS }
        Err(e) => { eprintln!("ERROR: {}", e); ExitCode::from(1) }
    }
}

fn hc_cli_run_audit_gpu(args: &[String]) -> ExitCode {
    if args.len() < 2 {
        eprintln!("Usage: hyper_converter audit-gpu <video.mp4> [--frames 8]");
        return ExitCode::from(2);
    }
    let target = PathBuf::from(&args[1]);
    let mut frames = 8usize;
    let mut i = 2usize;
    while i < args.len() {
        if args[i] == "--frames" && i + 1 < args.len() {
            frames = args[i + 1].parse::<usize>().unwrap_or(8).clamp(1, 16);
            i += 2;
        } else {
            i += 1;
        }
    }
    match hc_audit_video_file_gpu(&target, frames) {
        Ok(ga) => {
            println!("GPU_AUDIT {} | {} | {}x{} | {}", if ga.passed { "PASS" } else { "FAIL" }, ga.path.display(), ga.width, ga.height, ga.summary);
            if ga.passed { ExitCode::SUCCESS } else { ExitCode::from(1) }
        }
        Err(e) => { eprintln!("ERROR: {}", e); ExitCode::from(1) }
    }
}

fn run_cli(args: &[String]) -> ExitCode {
    match args[0].as_str() {
        "audio" => hc_cli_run_audio(args),
        "video" => hc_cli_run_video(args),
        "image" => hc_cli_run_image(args),
        "vlc-opt" => hc_cli_run_vlc_opt(args),
        "vsr-probe" => {
            let p = hc_vsr_probe_live_support(true);
            println!(
                "VSR_PROBE {} | adapter={} | active={} | zero_copy={} | mad_10bit={:.2} ({:.1}% px) | 4k_fps={:.1} | {}",
                if p.vsr_confirmed_active { "PASS" } else { "INACTIVE" },
                p.adapter_name, p.vsr_confirmed_active, p.zero_copy_cuda,
                p.mad_10bit, p.changed_pct, p.bench_4k_fps, p.detail
            );
            if p.available { ExitCode::SUCCESS } else { ExitCode::from(1) }
        }
        "audit-gpu" => hc_cli_run_audit_gpu(args),
        "inspect" => {
            if args.len() < 2 {
                eprintln!("Usage: hyper_converter inspect <file>");
                return ExitCode::from(2);
            }
            match hc_inspect_any(Path::new(&args[1])) {
                Ok(rep) => {
                    println!("{}", rep.summary);
                    for c in &rep.checks {
                        println!("  {} {:24} -> {}", if c.passed { "[PASS]" } else { "[FAIL]" }, c.label, c.detail);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => { eprintln!("ERROR: {}", e); ExitCode::from(1) }
            }
        }
        "director" => hc_run_director_cli(args),
        "self-test" => {
            match run_self_test(&mut |line| println!("{}", line)) {
                Ok(rep) if rep.all_passed => ExitCode::SUCCESS,
                Ok(rep) => { eprintln!("SELF-TEST CHECKS INCOMPLETE: {}", rep.summary); ExitCode::from(1) }
                Err(e) => { eprintln!("SELF-TEST ERROR: {}", e); ExitCode::from(1) }
            }
        }
        _ => ExitCode::from(2),
    }
}

#[cfg(windows)]
mod win32_gui {
    use super::*;
    use std::cell::RefCell;
    use stackc::ide_win32::{
        to_wide, BeginPaint, CreateWindowExW, DefWindowProcW, DispatchMessageW, EndPaint,
        GetClientRect, GetMessageW, GetModuleHandleW, GetOpenFileNameW, GetSaveFileNameW,
        InvalidateRect, LoadCursorW, PostQuitMessage, RegisterClassExW, ShowWindow,
        TranslateMessage, HWND, IDC_ARROW, LPARAM, LRESULT, MSG, OFN_NOCHANGEDIR,
        OFN_OVERWRITEPROMPT, OFN_PATHMUSTEXIST, OPENFILENAMEW, PAINTSTRUCT, RECT, WNDCLASSEXW,
        WPARAM,
    };
    use stackc::win_gdi_hud::blit_rgba_gdi_scaled;

    #[link(name = "shell32")]
    extern "system" {
        fn DragAcceptFiles(hwnd: HWND, f_accept: i32);
        fn DragQueryFileW(h_drop: *mut std::ffi::c_void, i_file: u32, lpsz: *mut u16, cch: u32) -> u32;
        fn DragFinish(h_drop: *mut std::ffi::c_void);
        fn ShellExecuteW(
            hwnd: HWND,
            op: *const u16,
            file: *const u16,
            params: *const u16,
            dir: *const u16,
            n_show: i32,
        ) -> isize;
    }

    #[link(name = "user32")]
    extern "system" {
        fn SetTimer(hwnd: HWND, id: usize, elapse: u32, f: usize) -> usize;
        fn KillTimer(hwnd: HWND, id: usize) -> i32;
    }

    const WM_DESTROY: u32 = 0x0002;
    const WM_PAINT: u32 = 0x000F;
    const WM_TIMER: u32 = 0x0113;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_DROPFILES: u32 = 0x0233;
    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const SW_SHOWNORMAL: i32 = 1;
    const TIMER_POLL: usize = 501;

    enum WorkerMsg {
        Progress(f32, String),
        Log(String),
        Done(String, Option<PathBuf>, Option<ConversionVerifyReport>),
    }

    struct AppShell {
        gui: HyperConvGuiState,
        rgba: Vec<u8>,
        rx: Option<Receiver<WorkerMsg>>,
    }

    thread_local! {
        static SHELL: RefCell<Option<AppShell>> = const { RefCell::new(None) };
    }

    enum PostDialogOp {
        None,
        PickAudio,
        PickVideo,
        PickExtAudio,
        PickImage,
        PickDirectorScript,
        PickDirectorOutput { initial_dir: PathBuf, default_name: String },
        PickDirectorRefImage,
        PickInspect,
        OpenDir(PathBuf),
    }

    fn hc_pick_files(hwnd: HWND, title: &str, filter: &[u16], allow_multi: bool) -> Vec<PathBuf> {
        let mut buf = vec![0u16; 32_768];
        let title_w = to_wide(title);
        let mut ofn: OPENFILENAMEW = unsafe { std::mem::zeroed() };
        ofn.lStructSize = std::mem::size_of::<OPENFILENAMEW>() as u32;
        ofn.hwndOwner = hwnd;
        ofn.lpstrFilter = filter.as_ptr();
        ofn.lpstrFile = buf.as_mut_ptr();
        ofn.nMaxFile = buf.len() as u32;
        ofn.lpstrTitle = title_w.as_ptr();
        // OFN_EXPLORER | OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR
        ofn.Flags = 0x0008_1808 | if allow_multi { 0x0000_0200 } else { 0 };
        let ok = unsafe { GetOpenFileNameW(&mut ofn) };
        if ok != 0 {
            hc_parse_ofn_multi_buf(&buf)
        } else {
            Vec::new()
        }
    }

    fn hc_save_file(hwnd: HWND, title: &str, filter: &[u16], initial_dir: &Path, default_name: &str, def_ext: &str) -> Option<PathBuf> {
        let mut buf = vec![0u16; 4096];
        let def_w: Vec<u16> = default_name.encode_utf16().collect();
        let ncopy = def_w.len().min(buf.len().saturating_sub(1));
        buf[..ncopy].copy_from_slice(&def_w[..ncopy]);
        let (title_w, init_w, ext_w) = (to_wide(title), to_wide(&initial_dir.to_string_lossy()), to_wide(def_ext));
        let mut ofn: OPENFILENAMEW = unsafe { std::mem::zeroed() };
        ofn.lStructSize = std::mem::size_of::<OPENFILENAMEW>() as u32;
        ofn.hwndOwner = hwnd;
        ofn.lpstrFilter = filter.as_ptr();
        ofn.lpstrFile = buf.as_mut_ptr();
        ofn.nMaxFile = buf.len() as u32;
        ofn.lpstrInitialDir = init_w.as_ptr();
        ofn.lpstrTitle = title_w.as_ptr();
        ofn.lpstrDefExt = ext_w.as_ptr();
        ofn.Flags = 0x0008_0000 | OFN_PATHMUSTEXIST | OFN_OVERWRITEPROMPT | OFN_NOCHANGEDIR;
        if unsafe { GetSaveFileNameW(&mut ofn) } == 0 { return None; }
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        let mut p = PathBuf::from(String::from_utf16_lossy(&buf[..end]));
        if p.extension().is_none() { p.set_extension(def_ext); }
        Some(p)
    }

    fn hc_map_client_xy(hwnd: HWND, raw_x: i32, raw_y: i32) -> (i32, i32) {
        let mut rc = RECT { left: 0, top: 0, right: HC_W as i32, bottom: HC_H as i32 };
        unsafe { GetClientRect(hwnd, &mut rc) };
        let cw = (rc.right - rc.left).max(1);
        let ch = (rc.bottom - rc.top).max(1);
        (
            ((raw_x as i64 * HC_W as i64) / cw as i64) as i32,
            ((raw_y as i64 * HC_H as i64) / ch as i64) as i32,
        )
    }

    fn wide_filter(pairs: &[(&str, &str)]) -> Vec<u16> {
        let mut out = Vec::new();
        for &(k, v) in pairs {
            out.extend(k.encode_utf16());
            out.push(0);
            out.extend(v.encode_utf16());
            out.push(0);
        }
        out.push(0);
        out
    }

    fn spawn_audio_job(sh: &mut AppShell) {
        if sh.busy_check() || sh.gui.audio_queue.is_empty() {
            return;
        }
        let queue = sh.gui.audio_queue.clone();
        let cfg = sh.gui.audio_cfg.clone();
        let out_dir = sh.gui.output_dir.clone();
        let (tx, rx) = mpsc::channel();
        sh.gui.busy = true;
        sh.rx = Some(rx);
        thread::spawn(move || {
            let mut last_out = None;
            let mut last_ver = None;
            let total = queue.len();
            for (i, inp) in queue.iter().enumerate() {
                let dst = default_flac_out(inp, Some(&out_dir));
                let _ = tx.send(WorkerMsg::Log(format!("[{}/{}] {}", i + 1, total, inp.display())));
                match convert_audio_to_flac2496(inp, &dst, &cfg, &mut |p, msg| {
                    let frac = (i as f32 + p) / total.max(1) as f32;
                    let _ = tx.send(WorkerMsg::Progress(frac, msg.to_string()));
                }) {
                    Ok(rep) => {
                        let ver = verify_converted_output(&dst).ok();
                        let _ = tx.send(WorkerMsg::Log(format!(
                            "OK {} | {:.1}x | peak {:.1} dBFS",
                            dst.display(),
                            rep.realtime_x,
                            rep.peak_after_dbfs
                        )));
                        last_out = Some(dst);
                        last_ver = ver;
                    }
                    Err(e) => {
                        let _ = tx.send(WorkerMsg::Log(format!("ERR: {}", e)));
                    }
                }
            }
            let _ = tx.send(WorkerMsg::Done("Audio 24/96 FLAC queue complete.".to_string(), last_out, last_ver));
        });
    }

    fn spawn_video_job(sh: &mut AppShell) {
        if sh.busy_check() || sh.gui.video_queue.is_empty() {
            return;
        }
        let queue = sh.gui.video_queue.clone();
        let ext = sh.gui.ext_audio.clone();
        let cfg = sh.gui.video_cfg.clone();
        let out_dir = sh.gui.output_dir.clone();
        let (tx, rx) = mpsc::channel();
        sh.gui.busy = true;
        sh.rx = Some(rx);
        thread::spawn(move || {
            let merge = cfg.job_mode == VideoJobMode::MergeMultiInputs && queue.len() > 1;
            if merge || queue.len() == 1 {
                let dst = default_mp4_out_for_cfg(&queue[0], Some(&out_dir), merge, &cfg);
                match convert_videos_to_4k60_mp4(&queue, ext.as_deref(), &dst, &cfg, &mut |p, msg| {
                    let _ = tx.send(WorkerMsg::Progress(p, msg.to_string()));
                }) {
                    Ok(r) => {
                        let msg = format!("DONE: {} ({} frames, rpus={})", r.verify.summary, r.frames_out, r.dovi_rpus_injected);
                        let _ = tx.send(WorkerMsg::Done(msg, Some(dst), Some(r.verify)));
                    }
                    Err(e) => {
                        let _ = tx.send(WorkerMsg::Done(format!("ERR: {}", e), None, None));
                    }
                }
            } else {
                let mut last_out = None;
                let mut last_ver = None;
                for (i, inp) in queue.iter().enumerate() {
                    let dst = default_mp4_out_for_cfg(inp, Some(&out_dir), false, &cfg);
                    match convert_videos_to_4k60_mp4(std::slice::from_ref(inp), ext.as_deref(), &dst, &cfg, &mut |p, msg| {
                        let frac = (i as f32 + p) / queue.len() as f32;
                        let _ = tx.send(WorkerMsg::Progress(frac, msg.to_string()));
                    }) {
                        Ok(r) => {
                            let _ = tx.send(WorkerMsg::Log(r.verify.summary.clone()));
                            last_out = Some(dst);
                            last_ver = Some(r.verify);
                        }
                        Err(e) => {
                            let _ = tx.send(WorkerMsg::Log(format!("ERR: {}", e)));
                        }
                    }
                }
                let _ = tx.send(WorkerMsg::Done("Batch 4K60 conversion complete.".to_string(), last_out, last_ver));
            }
        });
    }

    fn hc_img_spawn_job(sh: &mut AppShell) {
        if sh.busy_check() || sh.gui.image_queue.is_empty() {
            return;
        }
        let queue = sh.gui.image_queue.clone();
        let cfg = sh.gui.image_cfg.clone();
        let out_dir = sh.gui.output_dir.clone();
        let (tx, rx) = mpsc::channel();
        sh.gui.busy = true;
        sh.rx = Some(rx);
        thread::spawn(move || {
            let mut last_out = None;
            let mut last_ver = None;
            let total = queue.len();
            for (i, inp) in queue.iter().enumerate() {
                let dst = default_png_out(inp, Some(&out_dir), "hdr16");
                let _ = tx.send(WorkerMsg::Log(format!("[{}/{}] {}", i + 1, total, inp.display())));
                match convert_image_to_hdr_png(inp, &dst, &cfg, &mut |p, msg| {
                    let frac = (i as f32 + p) / total.max(1) as f32;
                    let _ = tx.send(WorkerMsg::Progress(frac, msg.to_string()));
                }) {
                    Ok(rep) => {
                        let ver = hc_img_verify_png_output(&dst).ok();
                        let _ = tx.send(WorkerMsg::Log(format!(
                            "OK {}x{} ({:.2} MP, ar_err={:.3}%) | {} | audit seam={:.3} cuda={}",
                            rep.dst_w, rep.dst_h, rep.megapixels, rep.aspect_err_pct,
                            rep.sr_engine_used, rep.audit_seam_ratio, rep.cuda_used
                        )));
                        last_out = Some(dst);
                        last_ver = ver;
                    }
                    Err(e) => {
                        let _ = tx.send(WorkerMsg::Log(format!("ERR: {}", e)));
                    }
                }
            }
            let _ = tx.send(WorkerMsg::Done("Image HDR PNG queue complete.".to_string(), last_out, last_ver));
        });
    }

    impl AppShell {
        fn busy_check(&self) -> bool {
            self.gui.busy
        }
    }

    fn handle_click(hwnd: HWND, raw_x: i32, raw_y: i32) {
        let (x, y) = hc_map_client_xy(hwnd, raw_x, raw_y);

        // Phase 1: short borrow, immediately released BEFORE any modal Win32 dialog or ShellExecuteW
        let op = SHELL.with(|cell| {
            let Ok(mut opt) = cell.try_borrow_mut() else {
                return PostDialogOp::None;
            };
            let Some(sh) = opt.as_mut() else {
                return PostDialogOp::None;
            };
            let act = sh.gui.route_hc_click(x, y);
            if sh.gui.apply_ui_only_action(&act) {
                return PostDialogOp::None;
            }
            match act {
                HyperConvAction::AddAudioFiles => PostDialogOp::PickAudio,
                HyperConvAction::AddVideoFiles => PostDialogOp::PickVideo,
                HyperConvAction::AttachExternalAudio => PostDialogOp::PickExtAudio,
                HyperConvAction::AddImageFiles => PostDialogOp::PickImage,
                HyperConvAction::PickDirectorScript => PostDialogOp::PickDirectorScript,
                HyperConvAction::PickDirectorRefImage if !sh.gui.busy => PostDialogOp::PickDirectorRefImage,
                HyperConvAction::PickDirectorOutput if !sh.gui.busy => {
                    let cur = sh.gui.resolved_director_output_path();
                    let initial_dir = cur.parent().map(Path::to_path_buf).unwrap_or_else(|| sh.gui.output_dir.clone());
                    let default_name = cur.file_name().and_then(|s| s.to_str()).unwrap_or("ai_director.mp4").to_string();
                    PostDialogOp::PickDirectorOutput { initial_dir, default_name }
                }
                HyperConvAction::ClearDirectorCache if !sh.gui.busy => {
                    let work = sh.gui.output_dir.join("director_work");
                    let old_seed = sh.gui.director_cfg.base_seed;
                    let mut new_seed = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| (d.as_secs() % 899_999 + 100_000) as i64)
                        .unwrap_or(old_seed + 1);
                    if new_seed == old_seed { new_seed += 1; }
                    sh.gui.director_cfg.base_seed = new_seed;
                    match hv_pipe_clear_director_cache(&work) {
                        Ok((n, b)) => {
                            let msg = format!("Cleared {} cache files ({:.1} MB) | new seed={} | .mp4 outputs kept.", n, b as f64 / 1_048_576.0, new_seed);
                            sh.gui.status_line = msg.clone();
                            sh.gui.push_log(msg);
                        }
                        Err(e) => sh.gui.status_line = format!("Cache clear ERR: {}", e),
                    }
                    PostDialogOp::None
                }
                HyperConvAction::CreateSampleDirectorScript => {
                    let sample_path = sh.gui.output_dir.join("sample_director_script.txt");
                    if hv_pipe_write_sample_script(&sample_path).is_ok() {
                        if let Ok(txt) = std::fs::read_to_string(&sample_path) {
                            sh.gui.director_prompt_text = txt;
                            sh.gui.director_script_path = Some(sample_path.clone());
                            sh.gui.status_line = format!("Created sample script: {}", sample_path.display());
                        }
                    }
                    PostDialogOp::None
                }
                HyperConvAction::PreviewDirectorSpeech if !sh.gui.busy => {
                    let prompt = sh.gui.director_prompt_text.clone();
                    let cfg = sh.gui.director_cfg.clone();
                    let work = sh.gui.output_dir.join("director_work");
                    let (tx, rx) = mpsc::channel();
                    sh.gui.busy = true;
                    sh.rx = Some(rx);
                    thread::spawn(move || {
                        let _ = tx.send(WorkerMsg::Progress(0.3, "Planning RAG storyboard & synthesizing Piper 24/96 speech...".to_string()));
                        match hv_pipe_plan_and_preview_speech(&prompt, &work, &cfg) {
                            Ok((sb, sp, _)) => {
                                let ver = verify_converted_output(&sp.master_flac_2496).ok();
                                let msg = format!("PREVIEW OK: {} | {}", sb.summary, sp.summary);
                                let _ = tx.send(WorkerMsg::Done(msg, Some(sp.master_flac_2496), ver));
                            }
                            Err(e) => {
                                let _ = tx.send(WorkerMsg::Done(format!("Director preview ERR: {}", e), None, None));
                            }
                        }
                    });
                    PostDialogOp::None
                }
                HyperConvAction::StartDirectorRender if !sh.gui.busy => {
                    let prompt = sh.gui.director_prompt_text.clone();
                    let cfg = sh.gui.director_cfg.clone();
                    let work = sh.gui.output_dir.join("director_work");
                    let out_mp4 = sh.gui.resolved_director_output_path();
                    if let Some(parent) = out_mp4.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let (tx, rx) = mpsc::channel();
                    sh.gui.busy = true;
                    sh.rx = Some(rx);
                    thread::spawn(move || {
                        match hv_pipe_run_full_director(&prompt, &out_mp4, &work, &cfg, &mut |p, m| {
                            let _ = tx.send(WorkerMsg::Progress(p, m.to_string()));
                        }) {
                            Ok(rep) => {
                                let _ = tx.send(WorkerMsg::Done(rep.summary, Some(rep.output_mp4), Some(rep.video_report.verify)));
                            }
                            Err(e) => {
                                let _ = tx.send(WorkerMsg::Done(format!("Director render ERR: {}", e), None, None));
                            }
                        }
                    });
                    PostDialogOp::None
                }
                HyperConvAction::InspectFile => PostDialogOp::PickInspect,
                HyperConvAction::OpenOutputDir => PostDialogOp::OpenDir(sh.gui.output_dir.clone()),
                HyperConvAction::StartAudioConvert => {
                    spawn_audio_job(sh);
                    PostDialogOp::None
                }
                HyperConvAction::StartVideoConvert => {
                    spawn_video_job(sh);
                    PostDialogOp::None
                }
                HyperConvAction::StartImageConvert => {
                    hc_img_spawn_job(sh);
                    PostDialogOp::None
                }
                HyperConvAction::RunSelfTest if !sh.gui.busy => {
                    let (tx, rx) = mpsc::channel();
                    sh.gui.busy = true;
                    sh.rx = Some(rx);
                    thread::spawn(move || {
                        let res = run_self_test(&mut |line| {
                            let _ = tx.send(WorkerMsg::Log(line.to_string()));
                        });
                        match res {
                            Ok(rep) => {
                                let _ = tx.send(WorkerMsg::Done(rep.summary.clone(), Some(rep.path.clone()), Some(rep)));
                            }
                            Err(e) => {
                                let _ = tx.send(WorkerMsg::Done(format!("Self-test ERR: {}", e), None, None));
                            }
                        }
                    });
                    PostDialogOp::None
                }
                _ => PostDialogOp::None,
            }
        });

        // Phase 2: ZERO RefCell borrow held while modal dialog pumps WM_PAINT / WM_TIMER
        match op {
            PostDialogOp::None => {}
            PostDialogOp::PickAudio => {
                let filt = wide_filter(&[("Audio Files", "*.mp3;*.wav;*.flac;*.aac;*.m4a;*.ogg;*.opus"), ("All Files", "*.*")]);
                let picked = hc_pick_files(hwnd, "Select Audio File(s)", &filt, true);
                if !picked.is_empty() {
                    SHELL.with(|cell| {
                        if let Ok(mut opt) = cell.try_borrow_mut() {
                            if let Some(sh) = opt.as_mut() {
                                let n = picked.len();
                                sh.gui.audio_queue.extend(picked);
                                sh.gui.status_line = format!("Added {} audio file(s) to queue.", n);
                            }
                        }
                    });
                }
            }
            PostDialogOp::PickVideo => {
                let filt = wide_filter(&[("Video Files", "*.mp4;*.mkv;*.mov;*.avi;*.webm;*.ts;*.wmv"), ("All Files", "*.*")]);
                let picked = hc_pick_files(hwnd, "Select Video File(s)", &filt, true);
                if !picked.is_empty() {
                    SHELL.with(|cell| {
                        if let Ok(mut opt) = cell.try_borrow_mut() {
                            if let Some(sh) = opt.as_mut() {
                                let n = picked.len();
                                sh.gui.video_queue.extend(picked);
                                sh.gui.status_line = format!("Added {} video file(s) to queue.", n);
                            }
                        }
                    });
                }
            }
            PostDialogOp::PickExtAudio => {
                let filt = wide_filter(&[("Audio Files", "*.flac;*.wav;*.mp3;*.m4a;*.aac"), ("All Files", "*.*")]);
                let picked = hc_pick_files(hwnd, "Attach External Audio Track", &filt, false);
                if let Some(p) = picked.into_iter().next() {
                    SHELL.with(|cell| {
                        if let Ok(mut opt) = cell.try_borrow_mut() {
                            if let Some(sh) = opt.as_mut() {
                                sh.gui.status_line = format!("Attached external audio: {}", p.display());
                                sh.gui.ext_audio = Some(p);
                            }
                        }
                    });
                }
            }
            PostDialogOp::PickImage => {
                let filt = wide_filter(&[("Image Files", "*.jpg;*.jpeg;*.png;*.webp;*.bmp;*.tif;*.tiff;*.avif"), ("All Files", "*.*")]);
                let picked = hc_pick_files(hwnd, "Select Image File(s)", &filt, true);
                if !picked.is_empty() {
                    SHELL.with(|cell| {
                        if let Ok(mut opt) = cell.try_borrow_mut() {
                            if let Some(sh) = opt.as_mut() {
                                let n = picked.len();
                                sh.gui.image_queue.extend(picked);
                                sh.gui.status_line = format!("Added {} image file(s) to queue.", n);
                            }
                        }
                    });
                }
            }
            PostDialogOp::PickDirectorScript => {
                let filt = wide_filter(&[("Script Files", "*.txt;*.md"), ("All Files", "*.*")]);
                let picked = hc_pick_files(hwnd, "Select AI Director Script (.txt)", &filt, false);
                if let Some(p) = picked.into_iter().next() {
                    if let Ok(txt) = std::fs::read_to_string(&p) {
                        SHELL.with(|cell| {
                            if let Ok(mut opt) = cell.try_borrow_mut() {
                                if let Some(sh) = opt.as_mut() {
                                    sh.gui.director_prompt_text = txt.chars().take(16_384).collect();
                                    sh.gui.director_script_path = Some(p);
                                    sh.gui.status_line = format!("Loaded script ({} chars).", sh.gui.director_prompt_text.chars().count());
                                }
                            }
                        });
                    }
                }
            }
            PostDialogOp::PickDirectorOutput { initial_dir, default_name } => {
                let filt = wide_filter(&[("MP4 Video (*.mp4)", "*.mp4"), ("All Files", "*.*")]);
                let _ = std::fs::create_dir_all(&initial_dir);
                if let Some(p) = hc_save_file(hwnd, "Save AI Director Video As", &filt, &initial_dir, &default_name, "mp4") {
                    SHELL.with(|cell| {
                        if let Ok(mut opt) = cell.try_borrow_mut() {
                            if let Some(sh) = opt.as_mut() {
                                let msg = format!("Output set: {}", p.display());
                                sh.gui.director_output_path = Some(p);
                                sh.gui.status_line = msg.clone();
                                sh.gui.push_log(msg);
                            }
                        }
                    });
                }
            }
            PostDialogOp::PickDirectorRefImage => {
                let filt = wide_filter(&[("Image Files", "*.png;*.jpg;*.jpeg;*.webp;*.bmp"), ("All Files", "*.*")]);
                if let Some(p) = hc_pick_files(hwnd, "Select Hero Reference Image", &filt, false).into_iter().next() {
                    SHELL.with(|cell| {
                        if let Ok(mut opt) = cell.try_borrow_mut() {
                            if let Some(sh) = opt.as_mut() {
                                let msg = format!("Hero ref set: {}", p.display());
                                sh.gui.director_cfg.hero_ref_image = Some(p);
                                sh.gui.status_line = msg.clone();
                                sh.gui.push_log(msg);
                            }
                        }
                    });
                }
            }
            PostDialogOp::PickInspect => {
                let filt = wide_filter(&[("Media Files", "*.mp4;*.flac;*.png;*.jpg;*.jpeg;*.mkv;*.mov;*.mp3"), ("All Files", "*.*")]);
                let picked = hc_pick_files(hwnd, "Inspect Converted File", &filt, false);
                if let Some(p) = picked.into_iter().next() {
                    let (tx, rx) = mpsc::channel();
                    SHELL.with(|cell| {
                        if let Ok(mut opt) = cell.try_borrow_mut() {
                            if let Some(sh) = opt.as_mut() {
                                sh.gui.busy = true;
                                sh.gui.progress = 0.25;
                                sh.gui.status_line = format!("Inspecting {}...", p.file_name().and_then(|s| s.to_str()).unwrap_or("file"));
                                sh.rx = Some(rx);
                            }
                        }
                    });
                    thread::spawn(move || {
                        let res = hc_inspect_any(&p);
                        match res {
                            Ok(rep) => {
                                let _ = tx.send(WorkerMsg::Done(rep.summary.clone(), None, Some(rep)));
                            }
                            Err(e) => {
                                let _ = tx.send(WorkerMsg::Done(format!("Inspect ERR: {}", e), None, None));
                            }
                        }
                    });
                }
            }
            PostDialogOp::OpenDir(dir_path) => {
                let _ = std::fs::create_dir_all(&dir_path);
                let op_w = to_wide("open");
                let d_w = to_wide(&dir_path.to_string_lossy());
                unsafe { ShellExecuteW(hwnd, op_w.as_ptr(), d_w.as_ptr(), std::ptr::null(), std::ptr::null(), SW_SHOWNORMAL) };
            }
        }
        unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            WM_PAINT => {
                let mut ps: PAINTSTRUCT = unsafe { std::mem::zeroed() };
                unsafe { BeginPaint(hwnd, &mut ps) };
                SHELL.with(|cell| {
                    if let Ok(mut opt) = cell.try_borrow_mut() {
                        if let Some(sh) = opt.as_mut() {
                            sh.gui.draw_hc_canvas_rgba(&mut sh.rgba);
                            blit_rgba_gdi_scaled(hwnd as isize, HC_W, HC_H, &sh.rgba, "fill");
                        }
                    }
                });
                unsafe { EndPaint(hwnd, &ps) };
                0
            }
            WM_LBUTTONDOWN => {
                let x = (lp & 0xFFFF) as i16 as i32;
                let y = ((lp >> 16) & 0xFFFF) as i16 as i32;
                handle_click(hwnd, x, y);
                0
            }
            WM_DROPFILES => {
                let hdrop = wp as *mut std::ffi::c_void;
                let count = unsafe { DragQueryFileW(hdrop, u32::MAX, std::ptr::null_mut(), 0) };
                let mut files = Vec::new();
                for i in 0..count {
                    let len = unsafe { DragQueryFileW(hdrop, i, std::ptr::null_mut(), 0) } as usize;
                    let mut buf = vec![0u16; len + 1];
                    unsafe { DragQueryFileW(hdrop, i, buf.as_mut_ptr(), (len + 1) as u32) };
                    files.push(PathBuf::from(String::from_utf16_lossy(&buf[..len])));
                }
                unsafe { DragFinish(hdrop) };
                SHELL.with(|cell| {
                    if let Ok(mut opt) = cell.try_borrow_mut() {
                        if let Some(sh) = opt.as_mut() {
                            sh.gui.add_dropped_files(files);
                        }
                    }
                });
                unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
                0
            }
            WM_TIMER => {
                let mut dirty = false;
                SHELL.with(|cell| {
                    if let Ok(mut opt) = cell.try_borrow_mut() {
                        if let Some(sh) = opt.as_mut() {
                            let mut finished = false;
                            if let Some(ref rx) = sh.rx {
                                while let Ok(m) = rx.try_recv() {
                                    dirty = true;
                                    match m {
                                        WorkerMsg::Progress(p, s) => {
                                            sh.gui.progress = p;
                                            sh.gui.status_line = s;
                                        }
                                        WorkerMsg::Log(l) => sh.gui.push_log(l),
                                        WorkerMsg::Done(s, out, ver) => {
                                            sh.gui.busy = false;
                                            sh.gui.progress = 1.0;
                                            sh.gui.status_line = s.clone();
                                            sh.gui.push_log(s);
                                            if out.is_some() {
                                                sh.gui.last_output = out;
                                            }
                                            if ver.is_some() {
                                                sh.gui.last_verify = ver;
                                            }
                                            finished = true;
                                        }
                                    }
                                }
                            }
                            if finished {
                                sh.rx = None;
                            }
                        }
                    }
                });
                if dirty {
                    unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
                }
                0
            }
            WM_DESTROY => {
                unsafe {
                    KillTimer(hwnd, TIMER_POLL);
                    PostQuitMessage(0);
                }
                0
            }
            0x0014 => 1, // WM_ERASEBKGND: suppress GDI flicker on 120ms timer repaint
            _ => unsafe { DefWindowProcW(hwnd, msg, wp, lp) },
        }
    }

    pub fn launch_hc_win32_gui(initial_files: Vec<PathBuf>) -> ExitCode {
        let mut gui = HyperConvGuiState::default();
        gui.ffmpeg_ready = discover_media_tools().is_ok();
        gui.cuda_ready = hc_cuda_runtime_ready();
        gui.director_ready = hv_pipe_runtime_ready();
        if !initial_files.is_empty() {
            gui.add_dropped_files(initial_files);
        }
        SHELL.with(|cell| {
            *cell.borrow_mut() = Some(AppShell {
                gui,
                rgba: vec![0u8; HC_W * HC_H * 4],
                rx: None,
            });
        });

        let hinst = unsafe { GetModuleHandleW(std::ptr::null()) };
        let cls_name = to_wide("HyperConverterWin32");
        let title = to_wide("Hyper Converter 1.0 — 24/96 FLAC + 4K60 HEVC (DoVi / HDR10 / Standard SDR) + 24MP PNG");
        let wc = WNDCLASSEXW { cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32, style: 0, lpfnWndProc: wnd_proc, cbClsExtra: 0, cbWndExtra: 0, hInstance: hinst, hIcon: std::ptr::null_mut(), hCursor: unsafe { LoadCursorW(std::ptr::null_mut(), IDC_ARROW) }, hbrBackground: std::ptr::null_mut(), lpszMenuName: std::ptr::null(), lpszClassName: cls_name.as_ptr(), hIconSm: std::ptr::null_mut() };
        unsafe { RegisterClassExW(&wc) };
        let hwnd = unsafe { CreateWindowExW(0, cls_name.as_ptr(), title.as_ptr(), WS_OVERLAPPEDWINDOW, 120, 80, (HC_W + 16) as i32, (HC_H + 39) as i32, std::ptr::null_mut(), std::ptr::null_mut(), hinst, std::ptr::null_mut()) };
        if hwnd.is_null() {
            return ExitCode::from(1);
        }
        unsafe {
            DragAcceptFiles(hwnd, 1);
            SetTimer(hwnd, TIMER_POLL, 120, 0);
            ShowWindow(hwnd, SW_SHOWNORMAL);
        }
        let mut msg = MSG::default();
        while unsafe { GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) } > 0 {
            unsafe {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        ExitCode::SUCCESS
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Some(first) = args.first() {
        if matches!(first.as_str(), "audio" | "video" | "image" | "director" | "inspect" | "audit-gpu" | "vsr-probe" | "vlc-opt" | "self-test") {
            return run_cli(&args);
        }
    }
    #[cfg(windows)]
    {
        let initial_files: Vec<PathBuf> = args.into_iter().map(PathBuf::from).filter(|p| p.is_file()).collect();
        win32_gui::launch_hc_win32_gui(initial_files)
    }
    #[cfg(not(windows))]
    {
        eprintln!("GUI requires Windows; use CLI subcommands: audio | video | inspect | self-test");
        ExitCode::from(2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ofn_multi_buf_parses_single_and_multi_selection() {
        let single: Vec<u16> = "C:\\Media\\clip.mp4\0\0".encode_utf16().collect();
        assert_eq!(hc_parse_ofn_multi_buf(&single), vec![PathBuf::from("C:\\Media\\clip.mp4")]);

        let multi: Vec<u16> = "C:\\Media\0a.jpg\0b.png\0\0".encode_utf16().collect();
        assert_eq!(
            hc_parse_ofn_multi_buf(&multi),
            vec![PathBuf::from("C:\\Media").join("a.jpg"), PathBuf::from("C:\\Media").join("b.png")]
        );
    }

    #[test]
    fn parse_color_and_default_mp4_out_cover_hdr_and_sdr() {
        assert_eq!(parse_hdr_mode("dovi81"), VideoHdrMode::DolbyVision81Hdr10);
        assert_eq!(parse_hdr_mode("youtube"), VideoHdrMode::YouTubeHdr10);
        assert_eq!(parse_hdr_mode("yt_hdr10"), VideoHdrMode::YouTubeHdr10);
        assert_eq!(parse_hdr_mode("hdr10"), VideoHdrMode::SamsungHdr10);
        assert_eq!(parse_hdr_mode("standard"), VideoHdrMode::SdrRec709HighQ);
        assert_eq!(parse_hdr_mode("sdr"), VideoHdrMode::SdrRec709HighQ);
        assert_eq!(parse_hdr_mode("sdr10"), VideoHdrMode::SdrRec709HighQ);
        assert_eq!(parse_hdr_mode("sdr8"), VideoHdrMode::StandardSdr8Bit);
        assert_eq!(parse_hdr_mode("standard8"), VideoHdrMode::StandardSdr8Bit);
        assert_eq!(parse_audio_profile("aac48k"), Mp4AudioProfile::Aac48k384YouTube);
        assert_eq!(parse_audio_profile("youtube"), Mp4AudioProfile::Aac48k384YouTube);

        let inp = Path::new("C:\\Videos\\sample.mkv");
        assert!(default_mp4_out(inp, None, false, VideoHdrMode::DolbyVision81Hdr10)
            .to_string_lossy()
            .ends_with("sample_4k60_dovi81.mp4"));
        assert!(default_mp4_out(inp, None, false, VideoHdrMode::YouTubeHdr10)
            .to_string_lossy()
            .ends_with("sample_4k60_yt_hdr10.mp4"));
        assert!(default_mp4_out(inp, None, true, VideoHdrMode::SamsungHdr10)
            .to_string_lossy()
            .ends_with("sample_merged_4k60_hdr10.mp4"));
        assert!(default_mp4_out(inp, None, false, VideoHdrMode::SdrRec709HighQ)
            .to_string_lossy()
            .ends_with("sample_4k60_sdr10.mp4"));
        assert!(default_mp4_out(inp, None, false, VideoHdrMode::StandardSdr8Bit)
            .to_string_lossy()
            .ends_with("sample_4k60_sdr8.mp4"));

        assert_eq!(parse_fps_mode("60"), VideoFpsMode::Smooth60AdaOfa);
        assert_eq!(parse_fps_mode("60hz"), VideoFpsMode::Smooth60AdaOfa);
        assert_eq!(parse_fps_mode("native"), VideoFpsMode::PuristNativeFps);
        assert_eq!(parse_fps_mode("source"), VideoFpsMode::PuristNativeFps);
        assert_eq!(parse_fps_mode("src"), VideoFpsMode::PuristNativeFps);
        assert_eq!(parse_fps_mode("orig"), VideoFpsMode::PuristNativeFps);
        assert_eq!(parse_fps_mode("24hz"), VideoFpsMode::Cinema24Shutter);
        assert_eq!(parse_fps_mode("blend60"), VideoFpsMode::Cinema60Blend);

        let mut nat_4k = VideoConvertConfig::default();
        nat_4k.fps_mode = VideoFpsMode::PuristNativeFps;
        assert!(default_mp4_out_for_cfg(inp, None, false, &nat_4k)
            .to_string_lossy()
            .ends_with("sample_4k_native_dovi81.mp4"));

        let mut nat_1080 = VideoConvertConfig::youtube_4k60_hdr10_preset();
        nat_1080.resolution = VideoResolutionMode::Res1080p;
        nat_1080.fps_mode = VideoFpsMode::PuristNativeFps;
        assert!(default_mp4_out_for_cfg(inp, None, false, &nat_1080)
            .to_string_lossy()
            .ends_with("sample_1080p_native_yt_hdr10.mp4"));

        let mut c24 = VideoConvertConfig::default();
        c24.hdr_mode = VideoHdrMode::SamsungHdr10;
        c24.fps_mode = VideoFpsMode::Cinema24Shutter;
        assert!(default_mp4_out_for_cfg(inp, None, true, &c24)
            .to_string_lossy()
            .ends_with("sample_merged_4k24_hdr10.mp4"));
    }
}

use stackc_hyperwin::hyper_conv_media::hc_cmd_no_window;
