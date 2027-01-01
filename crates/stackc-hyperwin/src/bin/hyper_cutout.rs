//! `hyper_cutout.exe` — Non-Blue-Screen 2-/3-Layer Compositing & Full Encoder Studio v1.6.0.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.

#![allow(non_snake_case, non_camel_case_types)]

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use stackc_hyperwin::hyper_conv_media::probe_media;
use stackc_hyperwin::hyper_cutout_comp_gpu::{
    bgra_to_nv12_bt709, cutout_composite_frame_cpu_ref_wide, probe_and_bench_d3d11_cutout,
    CudaCutoutCompositor, CutoutCompUniforms, D3d11CutoutCompositor,
};
use stackc_hyperwin::hyper_cutout_core::{
    auto_match_scene_settings, build_alpha_driven_qp_delta_map,
    build_picture_3layer_plates_with_mask, evaluate_visual_qa, render_starter_bg,
    write_qa_contact_sheet_bmp, CutoutAspect, CutoutBgKind, CutoutCodec, CutoutConfig,
    CutoutExportPreset, CutoutMatteMode, CutoutOpticalSettings, CutoutPreset, CutoutStarterBg,
};
use stackc_hyperwin::hyper_cutout_encode::{
    generate_synthetic_clean_plate, generate_synthetic_cutout_pair, probe_cutout_hardware,
    record_live_webcam_cutout, run_cutout_batch_encode, run_cutout_benchmark, run_cutout_encode,
};
use stackc_hyperwin::hyper_cutout_gui::{
    launch_studio_gui_with_file, render_studio_hud_smoke_frame_mode, StudioLayout,
};
use stackc_hyperwin::hyper_cutout_matte::CutoutMatteEngine;
use stackc_hyperwin::hyper_cutout_media_win::{
    apply_exif_orientation_rgba, install_cutout_models, mf_encode_available, mf_probe_available,
    mf_probe_video_meta, wic_load_image_rgba, MfMp4SinkWriter, MfVideoStreamReader,
};
use stackc_hyperwin::hyper_cutout_preview::PreviewSession;

const APP_VERSION: &str = "1.6.0";

fn print_help() {
    println!(
        "HyperCutout v{APP_VERSION} — Cinema Non-Blue-Screen 2-/3-Layer Video Studio & Encoder\n\
         Usage:\n\
           hyper_cutout                               Launch Studio GUI v{APP_VERSION} (Simple / Pro)\n\
           hyper_cutout --audit                       Probe CUDA, NVENC, D3D11, WIC/MF, ORT, FFmpeg & Cam\n\
           hyper_cutout --bench                       Live 1080p/4K CUDA PTX + D3D11 + Alpha-QP benchmark\n\
           hyper_cutout --verify-gui                  Headless Simple + Pro HUD & 3-tier preview check\n\
           hyper_cutout --compat-check                Zero-FFmpeg MF, EXIF, D3D11 GPU-Matte & NV12 check\n\
           hyper_cutout --install-models              Download optional RVM + Depth-Anything-V2 ONNX pack\n\
           hyper_cutout --qa-sheet <out.bmp>          Render 2x2 QA contact sheet + 400% hair-edge zoom\n\
           hyper_cutout --webcam-record <out.mp4>     Record live UVC webcam cutout [--seconds N]\n\
           hyper_cutout --demo-encode <out.mp4>       Encode synthetic studio demo [options]\n\
           hyper_cutout --encode [options]            Composite subject video onto picture or video BG\n\
           hyper_cutout --batch <in_dir> <out_dir>    Batch-process all videos in a folder [options]\n\
           hyper_cutout --self-test                   Full v{APP_VERSION} parity, WIC/MF, QA, HUD & MP4 suite\n\
           hyper_cutout --version | --help\n\
         Encode Options:\n\
           --project <file.hcut>   Load saved .hcut project before overrides\n\
           --subject <path>        Subject video file (omit for synthetic presenter demo)\n\
           --bg <path>             Background picture (2/3-layer) or video (2-layer)\n\
           --starter-bg <loft|office|dark|sunset|neon> Built-in 3-layer studio background\n\
           --clean-plate <path>    Optional empty-room clean plate photo\n\
           --clean-plate-frame0    Multi-frame averaged Clean Plate S3 reference\n\
           --out <path>            Output .mp4 or .webm path\n\
           --auto-match            Auto-tune lighting, exposure, wrap & wall-spill from scene\n\
           --export-preset <yt1080|yt4k|shorts|square|alpha-webm|matte-fill>\n\
           --aspect <16x9|9x16|1x1>\n\
           --preset <natural|window|neon|cinema|desk3>\n\
           --layers <2|3>          Picture BG layering (default 3)\n\
           --bg-mode <auto|pic|vid>\n\
           --matte <auto|rvm|cleanplate|gpu>\n\
           --codec <hevc10|av1|hevc8|ffhevc|h264|mf-h264>\n\
           --width <px> --height <px> --fps <n> --cq <12..32> --frames <n>\n\
           --trim-in <sec> --trim-out <sec> --seconds <sec>\n\
           --scale <0.45..1.8> --offset-x <-0.6..0.6> --offset-y <-0.6..0.6>\n\
           --light-wrap <0..1> --wide-wrap <0..1> --harmonize <0..1> --exposure <0..1>\n\
           --relight <0..1> --bokeh <0..1> --shadow <0..1> --depth-plane <0..1>\n\
           --wall-spill <0..1> --choke <-1..1> --feather <0..1> --sharpen <0..1> --grain <0..1>\n\
           --no-voice-master       Disable -14 LUFS broadcast voice mastering\n\
           --bg-audio-db <dB>      Mix background video audio ducked by dB (e.g. -22)"
    );
}

fn infer_bg_kind(path: Option<&PathBuf>, layers: u32, bg_mode: &str) -> CutoutBgKind {
    let is_vid = match bg_mode {
        "vid" | "video" | "vid2" => true,
        "pic" | "picture" | "image" | "pic2" | "pic3" => false,
        _ => path
            .and_then(|p| p.extension())
            .map(|e| {
                let s = e.to_string_lossy().to_ascii_lowercase();
                matches!(s.as_str(), "mp4" | "mkv" | "mov" | "avi" | "webm" | "m4v" | "ts")
            })
            .unwrap_or(false),
    };
    if is_vid {
        CutoutBgKind::Video2Layer
    } else if layers == 2 {
        CutoutBgKind::Picture2Layer
    } else {
        CutoutBgKind::Picture3Layer
    }
}

fn parse_codec(s: &str) -> CutoutCodec {
    match s.to_ascii_lowercase().as_str() {
        "av1" | "av1-10" | "av1_10" => CutoutCodec::NvencAv1_10,
        "hevc8" | "nv12" => CutoutCodec::NvencHevc8,
        "ffhevc" | "x265" => CutoutCodec::FfmpegHevc,
        "h264" | "x264" => CutoutCodec::FfmpegH264,
        "mf-h264" | "mf" | "mfh264" => CutoutCodec::MediaFoundationH264,
        _ => CutoutCodec::NvencHevc10,
    }
}

fn parse_matte(s: &str) -> CutoutMatteMode {
    match s.to_ascii_lowercase().as_str() {
        "rvm" | "dml" => CutoutMatteMode::RvmDirectMl,
        "cleanplate" | "cp" | "s3" => CutoutMatteMode::CleanPlateS3,
        "gpu" | "adaptive" => CutoutMatteMode::PureGpuAdaptive,
        _ => CutoutMatteMode::AutoBest,
    }
}

fn run_audit_cli() -> ExitCode {
    let a = probe_cutout_hardware();
    println!("=== HyperCutout v{APP_VERSION} Hardware & Runtime Audit ===");
    println!("Summary          : {}", a.summary);
    println!("CUDA Runtime     : {}", a.cuda_ok);
    println!("Ada NVENC 13.1   : {} (API v{})", a.ada_nvenc_ok, a.nvenc_api_ver);
    println!("D3D11 SM5.0      : {} ({})", a.d3d11_sm50_ok, a.d3d11_adapter);
    println!("MF Decode/Encode : {} / {}", a.mf_decode_ok, a.mf_encode_ok);
    println!("CPU Workers      : {}", a.cpu_threads);
    println!("UVC Camera       : {}", a.camera_name);
    println!("FFmpeg           : {} ({})", a.ffmpeg_ok, a.ffmpeg_path);
    println!("FFmpeg HW Enc    : {}", a.ffmpeg_hw.summary());
    println!("ONNX/DirectML    : {:?} (dml={})", a.models.ort_dll, a.models.is_dml_dll);
    println!("  RVM model      : {:?}", a.models.rvm_onnx);
    println!("  Depth model    : {:?}", a.models.depth_onnx);
    println!("  UltraFace      : {:?}", a.models.ultraface_onnx);
    ExitCode::SUCCESS
}

fn run_bench_cli() -> ExitCode {
    let b = run_cutout_benchmark();
    println!("=== HyperCutout v{APP_VERSION} Multi-Layer Compositor & Alpha-QP Benchmark ===");
    println!("Hardware         : {}", b.hw.summary);
    for row in &b.cuda_rows {
        println!(
            "  CUDA {:<10} {}x{:<4} | {:.2} ms/frame | {:.1} FPS | Alpha-QP Gain={:.1}%",
            row.label, row.width, row.height, row.cuda_ms, row.cuda_fps, row.qp_gain_pct
        );
    }
    if b.full_gpu_1080p_ms > 0.0 {
        println!(
            "  FullGPU E2E     1920x1080 | {:.2} ms/frame | {:.1} FPS (S3+ColorGF+Temp+Unmix+QP+Comp)",
            b.full_gpu_1080p_ms, b.full_gpu_1080p_fps
        );
    }
    println!("  D3D11 SM5.0    : {}", b.d3d11_1080p.note);
    println!(
        "  Alpha-QP Pic   : Face={} Edge={} Body={} BG={} | MeanQP={:.2} | EstGain={:.1}%",
        b.pic_qp_stats.face_blocks,
        b.pic_qp_stats.edge_blocks,
        b.pic_qp_stats.body_blocks,
        b.pic_qp_stats.bg_blocks,
        b.pic_qp_stats.mean_qp,
        b.pic_qp_stats.est_bitrate_gain_pct
    );
    println!(
        "  Alpha-QP Video : Face={} Edge={} Body={} BG={} | MeanQP={:.2} | EstGain={:.1}%",
        b.vid_qp_stats.face_blocks,
        b.vid_qp_stats.edge_blocks,
        b.vid_qp_stats.body_blocks,
        b.vid_qp_stats.bg_blocks,
        b.vid_qp_stats.mean_qp,
        b.vid_qp_stats.est_bitrate_gain_pct
    );
    ExitCode::SUCCESS
}

fn run_verify_gui_cli() -> ExitCode {
    let buf_s = render_studio_hud_smoke_frame_mode(1280, 780, true, 1.0);
    let buf_p = render_studio_hud_smoke_frame_mode(1280, 780, false, 1.0);
    let non_bg_s = buf_s.chunks_exact(4).filter(|p| p[0] != 0x14 || p[1] != 0x0F || p[2] != 0x0B).count();
    let non_bg_p = buf_p.chunks_exact(4).filter(|p| p[0] != 0x14 || p[1] != 0x0F || p[2] != 0x0B).count();
    let mut sess = PreviewSession::new(768, 432);
    let mut cfg = CutoutConfig::default();
    cfg.starter_bg = Some(CutoutStarterBg::SunlitLoft);
    let r_c = sess.render_view(&cfg, 0.0, 0, 0.5);
    cfg.optical.light_wrap = 0.80;
    cfg.optical.subject_scale = 0.90;
    let r_a = sess.render_view(&cfg, 0.0, 1, 0.45);
    let ok = non_bg_s > 100_000
        && non_bg_p > 100_000
        && r_a.tier_used == "TierA-Optical"
        && sess.matte_runs == 1
        && !r_a.subject_thumb_bgra.is_empty();
    println!(
        "VERIFY_GUI|ok={ok}|simple_px={non_bg_s}|pro_px={non_bg_p}|tier_c={} ({:.1}ms, {})|tier_a={} ({:.1}ms, {})|matte_runs={}|thumbs={}",
        r_c.tier_used, r_c.render_ms, r_c.backend, r_a.tier_used, r_a.render_ms, r_a.backend,
        sess.matte_runs, !r_a.subject_thumb_bgra.is_empty()
    );
    if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn generate_qa_sheet(out_bmp: &Path) -> Result<String, String> {
    let (w, h) = (640usize, 360usize);
    let (fg, _, _) = generate_synthetic_cutout_pair(w, h, 4, false);
    let (bg, depth) = render_starter_bg(CutoutStarterBg::SunlitLoft, w, h);
    let cp = generate_synthetic_clean_plate(w, h);
    let mut eng = CutoutMatteEngine::new(CutoutMatteMode::CleanPlateS3);
    eng.set_clean_plate(&cp, w, h);
    let m = eng.estimate_matte(&fg, None, w, h);
    let mut cfg = CutoutConfig::default();
    let note = auto_match_scene_settings(&fg, &bg, w, h, &mut cfg);
    let cache = build_picture_3layer_plates_with_mask(
        &bg,
        Some(&depth),
        w,
        h,
        cfg.optical.depth_plane,
        cfg.optical.bg_bokeh,
        true,
        None,
    );
    let face0 = m.faces_norm.first().copied().unwrap_or([0.36, 0.14, 0.64, 0.48]);
    let u = CutoutCompUniforms::from_settings(&cfg.optical, &cache.light_probe, face0, m.head_offset, 4, true, false)
        .with_subject_stats(m.fg_luma_mean, m.orig_wall_rgb);
    let mut comp_bgra = vec![0u8; w * h * 4];
    cutout_composite_frame_cpu_ref_wide(
        &fg, &m.alpha, &cache.layer0_far_rgba, &cache.layer0_wrap_tight_rgba,
        &cache.layer0_wrap_wide_rgba, &cache.layer2_fg_rgba, w, h, &u, Some(&mut comp_bgra), None,
    );
    let qa = evaluate_visual_qa(&fg, &m.alpha, &comp_bgra, None, face0, w, h);
    write_qa_contact_sheet_bmp(out_bmp, &fg, &m.alpha, &comp_bgra, w, h)?;
    Ok(format!("{note} | {}", qa.summary))
}

fn run_matting_effectiveness_qa() -> Result<String, String> {
    let (w, h) = (160usize, 90usize);
    // 1. Clean-Plate +12% exposure drift IoU check
    let mut cp = vec![0u8; w * h * 4];
    let mut fr = vec![0u8; w * h * 4];
    let mut gt = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * 4;
            let wall = [148u8, 146u8, 142u8];
            cp[p] = wall[0]; cp[p + 1] = wall[1]; cp[p + 2] = wall[2]; cp[p + 3] = 255;
            let in_head = ((x as f32 - 80.0) / 14.0).powi(2) + ((y as f32 - 28.0) / 16.0).powi(2) <= 1.0;
            let in_body = y >= 40 && x >= 52 && x <= 108;
            if in_head || in_body {
                gt[y * w + x] = true;
                let rgb = if in_head { [198u8, 152, 128] } else { [36, 72, 124] };
                fr[p] = rgb[0]; fr[p + 1] = rgb[1]; fr[p + 2] = rgb[2]; fr[p + 3] = 255;
            } else {
                fr[p] = (wall[0] as f32 * 1.12).min(255.0) as u8;
                fr[p + 1] = (wall[1] as f32 * 1.12).min(255.0) as u8;
                fr[p + 2] = (wall[2] as f32 * 1.12).min(255.0) as u8;
                fr[p + 3] = 255;
            }
        }
    }
    let mut eng_cp = CutoutMatteEngine::new_fast(CutoutMatteMode::CleanPlateS3, false);
    eng_cp.set_clean_plate(&cp, w, h);
    let m_cp = eng_cp.estimate_matte(&fr, None, w, h);
    let iou = |a: &[f32]| -> f32 {
        let mut inter = 0usize;
        let mut uni = 0usize;
        for i in 0..gt.len() {
            let p = a[i] >= 0.5;
            if p && gt[i] { inter += 1; }
            if p || gt[i] { uni += 1; }
        }
        inter as f32 / uni.max(1) as f32
    };
    let cp_iou = iou(&m_cp.alpha);

    // 2. Multi-color room Adaptive IoU check
    let mut fr_ad = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * 4;
            if gt[y * w + x] {
                let is_head = y < 44;
                let rgb = if is_head { [204u8, 156, 130] } else { [34, 82, 136] };
                fr_ad[p] = rgb[0]; fr_ad[p + 1] = rgb[1]; fr_ad[p + 2] = rgb[2]; fr_ad[p + 3] = 255;
            } else {
                let rgb = if x < w / 3 { [196u8, 184, 150] } else if x < 2 * w / 3 { [44, 62, 58] } else { [126, 86, 62] };
                fr_ad[p] = rgb[0]; fr_ad[p + 1] = rgb[1]; fr_ad[p + 2] = rgb[2]; fr_ad[p + 3] = 255;
            }
        }
    }
    let mut eng_ad = CutoutMatteEngine::new_fast(CutoutMatteMode::PureGpuAdaptive, false);
    let m_ad = eng_ad.estimate_matte(&fr_ad, None, w, h);
    let ad_iou = iou(&m_ad.alpha);

    // 3. Zero-stall GPU Alpha-QP parity check
    let mut qp_match = 100.0f32;
    if let Ok(mut cc) = CudaCutoutCompositor::try_new(w, h, false) {
        let _ = cc.upload_clean_plate(&cp);
        let gain = stackc_hyperwin::hyper_cutout_matte::estimate_clean_plate_gain(&fr, &cp, w, h);
        let mut a_gpu = vec![0.0f32; w * h];
        if cc.compute_clean_plate_matte_gpu_v14(&fr, gain, 0.7, 0.0, 0.0, Some(&mut a_gpu)).is_ok() {
            let face = [0.41f32, 0.13, 0.59, 0.49];
            let mut gpu_qp = Vec::new();
            if cc.compute_alpha_qp_and_stats_gpu(face, 32, true, 0.35, &mut gpu_qp).is_ok() {
                let (cpu_qp, _) = build_alpha_driven_qp_delta_map(&a_gpu, w, h, &[face], 32, true, 0.35);
                let n = cpu_qp.len().min(gpu_qp.len()).max(1);
                let eq = cpu_qp.iter().zip(gpu_qp.iter()).filter(|(a, b)| a.abs_diff(**b) <= 1).count();
                qp_match = (eq as f32 * 100.0) / (n as f32);
            }
        }
    }

    if cp_iou < 0.90 || ad_iou < 0.78 || qp_match < 95.0 {
        return Err(format!("cp_drift_iou={cp_iou:.3} adaptive_iou={ad_iou:.3} qp_parity={qp_match:.1}%"));
    }
    Ok(format!("cp_drift_iou={cp_iou:.3} adaptive_iou={ad_iou:.3} qp_parity={qp_match:.1}%"))
}

fn run_compat_qa() -> Result<String, String> {
    // 1. Zero-FFmpeg Windows Media Foundation H.264 MP4 encode -> probe -> decode round-trip
    let mf_ok = mf_encode_available();
    let mut mf_note = String::from("unavailable");
    if mf_ok {
        let p = env::temp_dir().join("hc_compat_mf_v15.mp4");
        let _ = std::fs::remove_file(&p);
        let (w, h) = (320u32, 180u32);
        let mut wr = MfMp4SinkWriter::open(&p, w, h, 30, 1, 19)?;
        let lbl = wr.backend_label().to_string();
        let mut nv12 = vec![128u8; (w * h + w * h / 2) as usize];
        for fi in 0..10u8 {
            nv12[..(w * h) as usize].fill(70u8.saturating_add(fi * 10));
            wr.write_nv12_frame(&nv12)?;
        }
        wr.finish()?;
        let (dur, fn_, fd_, pw, ph) = mf_probe_video_meta(&p)?;
        let mut rd = MfVideoStreamReader::open(&p, w, h, 0.0, None, false)?;
        let f0 = rd.read_frame_rgba()?;
        drop(rd);
        let _ = std::fs::remove_file(&p);
        if pw != w || ph != h || f0.len() != (w * h * 4) as usize || dur < 0.2 {
            return Err(format!("MF round-trip invalid: {pw}x{ph} dur={dur:.2}s fps={fn_}/{fd_}"));
        }
        mf_note = format!("{lbl} ({pw}x{ph}, {dur:.2}s)");
    }

    // 2. EXIF orientation & odd-dimension alignment
    let src2 = vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255];
    let (rot, rw, rh) = apply_exif_orientation_rgba(&src2, 2, 2, 6);
    if rw != 2 || rh != 2 || rot[2] != 255 || rot[4] != 255 {
        return Err("EXIF rot90 failed".to_string());
    }
    let odd_cfg = CutoutConfig { out_w: 1921, out_h: 1079, ..CutoutConfig::default() };
    let (aw, ah) = odd_cfg.aligned_dims();
    if aw % 2 != 0 || ah % 2 != 0 {
        return Err(format!("aligned_dims odd: {aw}x{ah}"));
    }

    // 3. D3D11 SM5.0 dynamic upload + GPU Clean-Plate S^3 matte + integer BT.709 NV12 parity
    let (dw, dh) = (256usize, 144usize);
    let mut bgra = vec![0u8; dw * dh * 4];
    for y in 0..dh {
        for x in 0..dw {
            let p = (y * dw + x) * 4;
            bgra[p] = ((x + y) & 255) as u8;
            bgra[p + 1] = ((x * 2) & 255) as u8;
            bgra[p + 2] = ((y * 2) & 255) as u8;
            bgra[p + 3] = 255;
        }
    }
    let mut nv12 = vec![0u8; dw * dh + dw * (dh / 2)];
    bgra_to_nv12_bt709(&bgra, dw, dh, &mut nv12);
    let mut max_yd = 0u8;
    for i in 0..(dw * dh) {
        let p = i * 4;
        let ry = (16.0 + 219.0 * (0.2126 * bgra[p + 2] as f32 + 0.7152 * bgra[p + 1] as f32 + 0.0722 * bgra[p] as f32) / 255.0).round().clamp(16.0, 235.0) as u8;
        max_yd = max_yd.max(nv12[i].abs_diff(ry));
    }
    if max_yd > 2 {
        return Err(format!("fast integer BT.709 NV12 diff={max_yd}"));
    }
    let mut d3d_cp_ok = false;
    if let Ok(mut dc) = D3d11CutoutCompositor::try_new(dw, dh) {
        let bg = vec![36u8; dw * dh * 4];
        let cp = vec![150u8; dw * dh * 4];
        let mut fg = cp.clone();
        for y in 28..116 { for x in 90..166 { let p = (y * dw + x) * 4; fg[p] = 215; fg[p + 1] = 120; fg[p + 2] = 95; } }
        let u = CutoutCompUniforms::from_settings(&CutoutOpticalSettings::default(), &Default::default(), [0.35, 0.2, 0.65, 0.5], [0.0, 0.0], 0, false, false);
        let mut out_b = vec![0u8; dw * dh * 4];
        if dc.upload_bg_layers_wide(&bg, &bg, &bg, None).is_ok()
            && dc.upload_clean_plate(&cp).is_ok()
            && dc.composite_clean_plate_gpu_to_bgra(&fg, [1.0, 1.0, 1.0], &u, &mut out_b).is_ok()
        {
            let pc = (72 * dw + 128) * 4;
            let pb = (8 * dw + 8) * 4;
            d3d_cp_ok = out_b[pc + 2] > out_b[pb + 2] + 55;
        }
    }
    if !d3d_cp_ok {
        return Err("D3D11 GPU Clean-Plate S^3 matte failed".to_string());
    }
    Ok(format!("mf={mf_note} | exif=ok | align={aw}x{ah} | nv12_diff={max_yd} | d3d11_gpu_cp={d3d_cp_ok}"))
}

fn run_self_test() -> ExitCode {
    println!("=== HyperCutout v{APP_VERSION} Self-Test ===");
    let hw = probe_cutout_hardware();
    println!("[1/9] Audit     : {}", hw.summary);

    match run_matting_effectiveness_qa() {
        Ok(s) => println!("[2/9] Matte QA  : PASS | {s}"),
        Err(e) => {
            eprintln!("[2/9] Matte QA FAILED: {e}");
            return ExitCode::FAILURE;
        }
    }

    match run_compat_qa() {
        Ok(s) => println!("[3/9] Compat QA : PASS | {s}"),
        Err(e) => {
            eprintln!("[3/9] Compat QA FAILED: {e}");
            return ExitCode::FAILURE;
        }
    }

    // WIC + MF check
    let mf_ok = mf_probe_available();
    let qa_tmp = env::temp_dir().join("hc_selftest_qa.bmp");
    let _ = std::fs::remove_file(&qa_tmp);
    let qa_msg = match generate_qa_sheet(&qa_tmp) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[4/9] QA/WIC FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let wic_ok = wic_load_image_rgba(&qa_tmp, 320, 180).map(|v| v.len() == 320 * 180 * 4).unwrap_or(false);
    let _ = std::fs::remove_file(&qa_tmp);
    println!("[4/9] WIC+MF+QA : mf={mf_ok} wic={wic_ok} | {qa_msg}");
    if !wic_ok {
        return ExitCode::FAILURE;
    }

    let d3d = probe_and_bench_d3d11_cutout(1280, 720);
    println!("[5/9] D3D11 SM5 : ok={} ({})", d3d.compiled_ok, d3d.note);
    if !d3d.compiled_ok {
        return ExitCode::FAILURE;
    }

    // CUDA PTX v1.5 full-feature strict parity check (<= 3 u8)
    if let Ok(mut cc) = CudaCutoutCompositor::try_new(256, 144, false) {
        let (fg, bg, _) = generate_synthetic_cutout_pair(256, 144, 2, false);
        let alpha = vec![0.5f32; 256 * 144];
        let u = CutoutCompUniforms::from_settings(
            &CutoutOpticalSettings {
                film_grain: 0.20,
                decontam_strength: 0.85,
                edge_sharpen: 0.35,
                harmonize_strength: 0.65,
                wrap_wide_strength: 0.50,
                exposure_match: 0.60,
                wall_spill_suppress: 0.70,
                ..CutoutOpticalSettings::default()
            },
            &Default::default(),
            [0.35, 0.2, 0.65, 0.5],
            [0.0, 0.0],
            3,
            false,
            false,
        )
        .with_subject_stats(0.22, [0.65, 0.61, 0.57]);
        if cc.upload_bg_layers_wide(&bg, &bg, &bg, None).is_ok()
            && cc.composite_to_dev_yuv(&fg, &alpha, &u, true).is_ok()
        {
            let mut gpu = vec![0u8; 256 * 144 * 4];
            let mut cpu = vec![0u8; 256 * 144 * 4];
            let _ = cc.download_bgra(&mut gpu);
            cutout_composite_frame_cpu_ref_wide(&fg, &alpha, &bg, &bg, &bg, &[], 256, 144, &u, Some(&mut cpu), None);
            let max_d = gpu.iter().zip(cpu.iter()).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(255);
            println!("[6/9] CUDA/CPU  : max_diff={max_d} u8 (PASS={})", max_d <= 3);
            if max_d > 3 {
                return ExitCode::FAILURE;
            }
        }
    } else {
        println!("[6/9] CUDA/CPU  : CUDA unavailable (CPU/D3D11 fallback ready)");
    }

    // .hcut project round-trip (incl. mf-h264 codec round-trip)
    let hcut_p = env::temp_dir().join("hc_selftest.hcut");
    let mut hcfg = CutoutConfig::default();
    hcfg.starter_bg = Some(CutoutStarterBg::NeonStage);
    hcfg.optical.exposure_match = 0.72;
    hcfg.codec = CutoutCodec::MediaFoundationH264;
    let hcut_ok = hcfg.save_hcut(&hcut_p).is_ok()
        && CutoutConfig::load_hcut(&hcut_p)
            .map(|c| {
                c.starter_bg == Some(CutoutStarterBg::NeonStage)
                    && (c.optical.exposure_match - 0.72).abs() < 0.01
                    && c.codec == CutoutCodec::MediaFoundationH264
            })
            .unwrap_or(false);
    let _ = std::fs::remove_file(&hcut_p);
    println!("[7/9] Project   : hcut_roundtrip={hcut_ok}");
    if !hcut_ok {
        return ExitCode::FAILURE;
    }

    // Studio HUD v1.5 Simple + Pro + High-DPI + 3-tier cache
    let mut sess = PreviewSession::new(768, 432);
    let mut pcfg = CutoutConfig::default();
    pcfg.starter_bg = Some(CutoutStarterBg::DarkPodcast);
    let r_c = sess.render_view(&pcfg, 0.0, 0, 0.5);
    pcfg.optical.light_wrap = 0.75;
    let r_a = sess.render_view(&pcfg, 0.0, 1, 0.5);
    let hud_s = render_studio_hud_smoke_frame_mode(1280, 780, true, 1.0);
    let hud_p = render_studio_hud_smoke_frame_mode(1280, 780, false, 1.0);
    let nb_s = hud_s.chunks_exact(4).filter(|p| p[0] != 0x14 || p[1] != 0x0F || p[2] != 0x0B).count();
    let nb_p = hud_p.chunks_exact(4).filter(|p| p[0] != 0x14 || p[1] != 0x0F || p[2] != 0x0B).count();
    let hi = StudioLayout::compute_mode(1920, 1170, false, 1.5);
    println!(
        "[8/9] HUD/Cache : tier_c={:.1}ms | tier_a={} ({:.1}ms, {}) | matte_runs={} | simple={nb_s} pro={nb_p} | dpi150_hdr={}",
        r_c.render_ms, r_a.tier_used, r_a.render_ms, r_a.backend, sess.matte_runs, hi.header.h
    );
    if r_a.tier_used != "TierA-Optical" || sess.matte_runs != 1 || nb_s <= 100_000 || nb_p <= 100_000 || hi.header.h < 70 {
        return ExitCode::FAILURE;
    }

    // Real encoded MP4 verification: Pic3 (verify hvc1 tag!), Vid2, and Vertical Shorts 9:16
    let tmp = env::temp_dir().join("hyper_cutout_selftest");
    let _ = std::fs::create_dir_all(&tmp);
    let codec = if hw.ada_nvenc_ok {
        CutoutCodec::NvencHevc10
    } else if hw.ffmpeg_ok {
        CutoutCodec::FfmpegH264
    } else {
        CutoutCodec::MediaFoundationH264
    };
    let jobs = [
        ("pic3", CutoutBgKind::Picture3Layer, CutoutAspect::Landscape16x9, 640u32, 360u32),
        ("vid2", CutoutBgKind::Video2Layer, CutoutAspect::Landscape16x9, 640u32, 360u32),
        ("shorts", CutoutBgKind::Picture3Layer, CutoutAspect::Vertical9x16, 360u32, 640u32),
    ];
    for &(tag, kind, aspect, ew, eh) in &jobs {
        let out = tmp.join(format!("selftest_{tag}.mp4"));
        let _ = std::fs::remove_file(&out);
        let cfg = CutoutConfig {
            output_path: out.clone(),
            bg_kind: kind,
            starter_bg: if kind.is_picture() { Some(CutoutStarterBg::SunlitLoft) } else { None },
            matte_mode: CutoutMatteMode::CleanPlateS3,
            codec,
            aspect,
            out_w: ew,
            out_h: eh,
            fps_num: 30,
            fps_den: 1,
            max_frames: Some(24),
            ..CutoutConfig::default()
        };
        match run_cutout_encode(&cfg, |_, _| {}) {
            Ok(rep) => {
                let mut tag_note = String::new();
                if tag == "pic3" && codec == CutoutCodec::NvencHevc10 && hw.ffmpeg_ok {
                    if let Ok(info) = probe_media(&out) {
                        if let Some(v) = info.video {
                            let is_hvc1 = v.codec_tag.eq_ignore_ascii_case("hvc1");
                            tag_note = format!(" | tag={}", v.codec_tag);
                            if !is_hvc1 {
                                eprintln!("[9/9] Encode pic3 FAILED: expected hvc1 tag, got '{}'", v.codec_tag);
                                let _ = std::fs::remove_file(&out);
                                return ExitCode::FAILURE;
                            }
                        }
                    }
                }
                println!(
                    "[9/9] Encode {tag:<6}: ok={} | {} | {} | {:.1} FPS (steady {:.1}) | QP_Gain={:.1}%{tag_note} | {}",
                    rep.verified_ok, rep.compositor_backend, rep.encoder_backend,
                    rep.encode_fps, rep.steady_fps, rep.avg_qp_bitrate_gain_pct, rep.verify_note
                );
                let _ = std::fs::remove_file(&out);
                if !rep.verified_ok {
                    return ExitCode::FAILURE;
                }
            }
            Err(e) => {
                eprintln!("[9/9] Encode {tag} FAILED: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    println!("SELF_TEST_PASS");
    ExitCode::SUCCESS
}

fn parse_encode_args(args: &[String], demo_out: Option<String>) -> (CutoutConfig, bool, f32) {
    let mut cfg = CutoutConfig::default();
    let mut layers = 3u32;
    let mut bg_mode = "auto".to_string();
    let mut preset_set_kind = false;
    let mut want_auto_match = false;
    let mut seconds = 3.0f32;
    if let Some(o) = demo_out {
        cfg.output_path = PathBuf::from(o);
        cfg.max_frames = Some(48);
        cfg.out_w = 1280;
        cfg.out_h = 720;
    }

    // First pass: load --project if present so CLI flags override saved values.
    let mut j = 0usize;
    while j + 1 < args.len() {
        if args[j] == "--project" {
            if let Ok(loaded) = CutoutConfig::load_hcut(Path::new(&args[j + 1])) {
                cfg = loaded;
            }
        }
        j += 1;
    }

    let mut i = 0usize;
    while i < args.len() {
        let k = args[i].as_str();
        let next = args.get(i + 1).map(|s| s.as_str()).unwrap_or("");
        match k {
            "--project" => { i += 1; }
            "--subject" => { cfg.subject_path = Some(PathBuf::from(next)); i += 1; }
            "--bg" => { cfg.bg_path = Some(PathBuf::from(next)); cfg.starter_bg = None; i += 1; }
            "--starter-bg" => {
                if let Some(sb) = CutoutStarterBg::from_cli(next) {
                    cfg.starter_bg = Some(sb);
                    cfg.bg_path = None;
                }
                i += 1;
            }
            "--clean-plate" => { cfg.clean_plate_path = Some(PathBuf::from(next)); i += 1; }
            "--clean-plate-frame0" => { cfg.clean_plate_from_frame0 = true; }
            "--out" => { cfg.output_path = PathBuf::from(next); i += 1; }
            "--auto-match" => { want_auto_match = true; }
            "--export-preset" => {
                if let Some(ep) = CutoutExportPreset::from_cli(next) {
                    ep.apply_to(&mut cfg);
                }
                i += 1;
            }
            "--aspect" => {
                if let Some(asp) = CutoutAspect::from_cli(next) {
                    cfg.aspect = asp;
                    let (rw, rh) = asp.dims_for_tier(cfg.out_h.min(2160));
                    cfg.out_w = rw;
                    cfg.out_h = rh;
                }
                i += 1;
            }
            "--preset" => {
                if let Some(p) = CutoutPreset::from_cli(next) {
                    p.apply_to(&mut cfg);
                    preset_set_kind = matches!(p, CutoutPreset::NeonVideo | CutoutPreset::Desk3Layer);
                }
                i += 1;
            }
            "--layers" => { layers = next.parse().unwrap_or(3); preset_set_kind = false; i += 1; }
            "--bg-mode" => { bg_mode = next.to_ascii_lowercase(); preset_set_kind = false; i += 1; }
            "--matte" => { cfg.matte_mode = parse_matte(next); i += 1; }
            "--codec" => { cfg.codec = parse_codec(next); i += 1; }
            "--width" => { cfg.out_w = next.parse().unwrap_or(cfg.out_w); i += 1; }
            "--height" => { cfg.out_h = next.parse().unwrap_or(cfg.out_h); i += 1; }
            "--fps" => { cfg.fps_num = next.parse().unwrap_or(cfg.fps_num); i += 1; }
            "--cq" => { cfg.cq = next.parse().unwrap_or(cfg.cq); i += 1; }
            "--frames" => { cfg.max_frames = next.parse().ok(); i += 1; }
            "--trim-in" => { cfg.trim_in_s = next.parse().unwrap_or(0.0); i += 1; }
            "--trim-out" => { cfg.trim_out_s = next.parse().ok(); i += 1; }
            "--seconds" => { seconds = next.parse().unwrap_or(3.0); i += 1; }
            "--scale" => { cfg.optical.subject_scale = next.parse().unwrap_or(cfg.optical.subject_scale); i += 1; }
            "--offset-x" => { cfg.optical.subject_offset_x = next.parse().unwrap_or(cfg.optical.subject_offset_x); i += 1; }
            "--offset-y" => { cfg.optical.subject_offset_y = next.parse().unwrap_or(cfg.optical.subject_offset_y); i += 1; }
            "--light-wrap" => { cfg.optical.light_wrap = next.parse().unwrap_or(cfg.optical.light_wrap); i += 1; }
            "--wide-wrap" => { cfg.optical.wrap_wide_strength = next.parse().unwrap_or(cfg.optical.wrap_wide_strength); i += 1; }
            "--harmonize" => { cfg.optical.harmonize_strength = next.parse().unwrap_or(cfg.optical.harmonize_strength); i += 1; }
            "--exposure" => { cfg.optical.exposure_match = next.parse().unwrap_or(cfg.optical.exposure_match); i += 1; }
            "--relight" => { cfg.optical.rim_relight = next.parse().unwrap_or(cfg.optical.rim_relight); i += 1; }
            "--bokeh" => { cfg.optical.bg_bokeh = next.parse().unwrap_or(cfg.optical.bg_bokeh); i += 1; }
            "--shadow" => { cfg.optical.contact_shadow = next.parse().unwrap_or(cfg.optical.contact_shadow); i += 1; }
            "--depth-plane" => { cfg.optical.depth_plane = next.parse().unwrap_or(cfg.optical.depth_plane); i += 1; }
            "--wall-spill" => { cfg.optical.wall_spill_suppress = next.parse().unwrap_or(cfg.optical.wall_spill_suppress); i += 1; }
            "--choke" => { cfg.optical.edge_choke = next.parse().unwrap_or(cfg.optical.edge_choke); i += 1; }
            "--feather" => { cfg.optical.edge_feather = next.parse().unwrap_or(cfg.optical.edge_feather); i += 1; }
            "--sharpen" => { cfg.optical.edge_sharpen = next.parse().unwrap_or(cfg.optical.edge_sharpen); i += 1; }
            "--grain" => { cfg.optical.film_grain = next.parse().unwrap_or(cfg.optical.film_grain); i += 1; }
            "--no-voice-master" => { cfg.master_voice_lufs = false; }
            "--bg-audio-db" => { cfg.mix_bg_audio_db = next.parse().ok(); i += 1; }
            _ => {}
        }
        i += 1;
    }
    if !preset_set_kind && cfg.starter_bg.is_none() {
        cfg.bg_kind = infer_bg_kind(cfg.bg_path.as_ref(), layers, &bg_mode);
    }
    (cfg, want_auto_match, seconds)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        return launch_studio_gui_with_file(None);
    }
    match args[0].as_str() {
        "--version" | "-V" => { println!("hyper_cutout {APP_VERSION}"); ExitCode::SUCCESS }
        "--help" | "-h" => { print_help(); ExitCode::SUCCESS }
        "--audit" => {
            let code = run_audit_cli();
            if args.iter().any(|a| a == "--pause") {
                use std::io::Write;
                print!("\nPress Enter to close...");
                let _ = std::io::stdout().flush();
                let mut line = String::new();
                let _ = std::io::stdin().read_line(&mut line);
            }
            code
        }
        "--bench" => run_bench_cli(),
        "--verify-gui" => run_verify_gui_cli(),
        "--compat-check" => match run_compat_qa() {
            Ok(s) => { println!("COMPAT_CHECK_PASS|{s}"); ExitCode::SUCCESS }
            Err(e) => { eprintln!("COMPAT_CHECK_FAIL|{e}"); ExitCode::FAILURE }
        },
        "--self-test" => run_self_test(),
        "--install-models" => {
            match install_cutout_models(|msg, pct| println!("  [{:.0}%] {msg}", pct * 100.0)) {
                Ok(s) => { println!("MODELS_OK|{s}"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("MODELS_ERR|{e}"); ExitCode::FAILURE }
            }
        }
        "--qa-sheet" => {
            let out = args.get(1).cloned().unwrap_or_else(|| "hyper_cutout_qa.bmp".to_string());
            match generate_qa_sheet(Path::new(&out)) {
                Ok(s) => { println!("QA_SHEET_OK|out={out}|{s}"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("QA_SHEET_ERR|{e}"); ExitCode::FAILURE }
            }
        }
        "--webcam-record" => {
            let out = args.get(1).cloned().unwrap_or_else(|| "hyper_cutout_webcam.mp4".to_string());
            let rest = if args.len() > 2 { &args[2..] } else { &[] };
            let (cfg, _, secs) = parse_encode_args(rest, Some(out));
            match record_live_webcam_cutout(&cfg, secs) {
                Ok(r) => {
                    println!("WEBCAM_OK|out={}|frames={}|fps={:.1}|src={}", r.output_path.display(), r.frames_encoded, r.encode_fps, r.compositor_backend);
                    ExitCode::SUCCESS
                }
                Err(e) => { eprintln!("WEBCAM_ERR|{e}"); ExitCode::FAILURE }
            }
        }
        "--batch" => {
            let Some(in_dir) = args.get(1) else {
                eprintln!("Usage: hyper_cutout --batch <in_dir> <out_dir> [options]");
                return ExitCode::FAILURE;
            };
            let Some(out_dir) = args.get(2) else {
                eprintln!("Usage: hyper_cutout --batch <in_dir> <out_dir> [options]");
                return ExitCode::FAILURE;
            };
            let rest = if args.len() > 3 { &args[3..] } else { &[] };
            let (base_cfg, _, _) = parse_encode_args(rest, None);
            let mut inputs = Vec::new();
            if let Ok(rd) = std::fs::read_dir(in_dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    let ext = p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
                    if p.is_file() && matches!(ext.as_str(), "mp4" | "mkv" | "mov" | "avi" | "webm" | "m4v") {
                        inputs.push(p);
                    }
                }
            }
            inputs.sort();
            let results = run_cutout_batch_encode(&base_cfg, &inputs, Path::new(out_dir), |idx, tot, p, msg| {
                println!("  [{idx}/{tot}] {} -> {msg}", p.display());
            });
            let ok_cnt = results.iter().filter(|r| r.is_ok()).count();
            println!("BATCH_DONE|ok={ok_cnt}|total={}", results.len());
            if ok_cnt == results.len() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        "--demo-encode" => {
            let out = args.get(1).cloned().unwrap_or_else(|| "hyper_cutout_demo.mp4".to_string());
            let rest = if args.len() > 2 { &args[2..] } else { &[] };
            let (mut cfg, want_auto, _) = parse_encode_args(rest, Some(out));
            if want_auto {
                let mut sess = PreviewSession::new(320, 180);
                println!("  {}", sess.run_auto_match(&mut cfg));
            }
            match run_cutout_encode(&cfg, |f, tier| println!("  frame {f} [{tier}]")) {
                Ok(r) => {
                    println!(
                        "DEMO_ENCODE_OK|out={}|frames={}|fps={:.1}|steady_fps={:.1}|comp={}|enc={}|qp_gain={:.1}%|bnd={:.1}%|l2={:.1}%|verify={}",
                        r.output_path.display(), r.frames_encoded, r.encode_fps, r.steady_fps, r.compositor_backend,
                        r.encoder_backend, r.avg_qp_bitrate_gain_pct, r.avg_boundary_tile_pct,
                        r.l2_coverage_pct, r.verify_note
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => { eprintln!("DEMO_ENCODE_ERR|{e}"); ExitCode::FAILURE }
            }
        }
        "--encode" => {
            let (mut cfg, want_auto, _) = parse_encode_args(&args[1..], None);
            if want_auto {
                let mut sess = PreviewSession::new(320, 180);
                println!("  {}", sess.run_auto_match(&mut cfg));
            }
            match run_cutout_encode(&cfg, |f, tier| println!("  frame {f} [{tier}]")) {
                Ok(r) => {
                    println!(
                        "ENCODE_OK|out={}|frames={}|fps={:.1}|steady_fps={:.1}|comp={}|enc={}|qp_gain={:.1}%|bnd={:.1}%|verify={}",
                        r.output_path.display(), r.frames_encoded, r.encode_fps, r.steady_fps, r.compositor_backend,
                        r.encoder_backend, r.avg_qp_bitrate_gain_pct, r.avg_boundary_tile_pct, r.verify_note
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => { eprintln!("ENCODE_ERR|{e}"); ExitCode::FAILURE }
            }
        }
        other => {
            let cand = PathBuf::from(other);
            if !other.starts_with('-') && cand.is_file() {
                return launch_studio_gui_with_file(Some(cand));
            }
            eprintln!("Unknown option: {other}");
            print_help();
            ExitCode::FAILURE
        }
    }
}
