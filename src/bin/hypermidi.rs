//! `hypermidi.exe` — HyperMIDI Hi-Fi System-Wide MIDI Engine, Studio Renderer & Listener.
//!
//! Commands:
//!   hypermidi.exe --audit
//!   hypermidi.exe --render-demo <out.wav> [--24bit] [--96khz] [--reverb hall|plate|sc55|dry]
//!   hypermidi.exe --render <in.mid> --out <out.wav> [--sf2 <bank.sf2>] [--24bit] [--96khz] [--reverb ...]
//!   hypermidi.exe --play <in.mid> [--sf2 <bank.sf2>]
//!   hypermidi.exe --listen [port_idx] [--sf2 <bank.sf2>]
//!   hypermidi.exe --export-bridge

#![allow(non_snake_case, non_camel_case_types, dead_code, clashing_extern_declarations)]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::thread;
use std::time::Duration;

use stackc::hypermidi_engine::{
    format_hypermidi_cli_report, hypermidi_build_demo_showcase_smf, hypermidi_export_bridge_kit,
    hypermidi_find_default_soundfont, hypermidi_load_sf2, hypermidi_render_smf_stereo,
    run_hypermidi_audit_and_bench, HyperMidiRenderConfig, HyperMidiRoomPreset, Sf2Bank,
};

#[cfg(windows)]
mod hypermidi_cli_win {
    #[link(name = "winmm")]
    extern "system" {
        pub fn PlaySoundW(psz_sound: *const u16, hmod: *mut std::ffi::c_void, fdw_sound: u32) -> i32;
        pub fn midiInGetNumDevs() -> u32;
        pub fn midiInOpen(
            lph_mi: *mut usize,
            u_device_id: u32,
            dw_callback: usize,
            dw_instance: usize,
            dw_flags: u32,
        ) -> u32;
        pub fn midiInStart(h_mi: usize) -> u32;
        pub fn midiInStop(h_mi: usize) -> u32;
        pub fn midiInClose(h_mi: usize) -> u32;
    }

    pub fn hypermidi_play_wav_sync(wav: &[u8]) {
        if wav.len() >= 44 {
            // SAFETY: `wav` remains valid on stack during synchronous `PlaySoundW` (`SND_MEMORY | SND_NODEFAULT`).
            unsafe {
                let _ = PlaySoundW(wav.as_ptr() as *const u16, std::ptr::null_mut(), 0x0004 | 0x0002);
            }
        }
    }

    static MIDI_RING: [std::sync::atomic::AtomicU64; 256] =
        [const { std::sync::atomic::AtomicU64::new(0) }; 256];
    static MIDI_HEAD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static MIDI_TAIL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    pub fn hypermidi_drain_rx() {
        use std::sync::atomic::Ordering;
        loop {
            let tail = MIDI_TAIL.load(Ordering::Relaxed);
            let head = MIDI_HEAD.load(Ordering::Acquire);
            if tail == head {
                break;
            }
            let packed = MIDI_RING[tail & 255].load(Ordering::Relaxed);
            MIDI_TAIL.store(tail.wrapping_add(1), Ordering::Release);
            let status = (packed & 0xFF) as u8;
            let d1 = ((packed >> 8) & 0xFF) as u8;
            let d2 = ((packed >> 16) & 0xFF) as u8;
            println!("HYPERMIDI_LIVE_RX|st=0x{:02X}|d1={}|d2={}", status, d1, d2);
        }
    }

    pub unsafe extern "system" fn hypermidi_in_callback(
        _h_mi: usize,
        w_msg: u32,
        _dw_instance: usize,
        dw_param1: usize,
        _dw_param2: usize,
    ) {
        if w_msg == 0x3C3 {
            // MIM_DATA: enqueue lock-free so driver callback never blocks on stdout or unwinds.
            use std::sync::atomic::Ordering;
            let head = MIDI_HEAD.load(Ordering::Relaxed);
            let tail = MIDI_TAIL.load(Ordering::Acquire);
            if head.wrapping_sub(tail) < 256 {
                MIDI_RING[head & 255].store(dw_param1 as u64, Ordering::Relaxed);
                MIDI_HEAD.store(head.wrapping_add(1), Ordering::Release);
            }
        }
    }
}

fn hypermidi_cli_arg(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|p| args.get(p + 1).cloned())
}

fn hypermidi_parse_cli_cfg(args: &[String]) -> HyperMidiRenderConfig {
    let mut cfg = HyperMidiRenderConfig::default();
    if args.iter().any(|a| a == "--16bit") {
        cfg.bit_depth_24 = false;
    }
    if args.iter().any(|a| a == "--48khz") {
        cfg.master_96khz = false;
    }
    if args.iter().any(|a| a == "--24bit") {
        cfg.bit_depth_24 = true;
    }
    if args.iter().any(|a| a == "--96khz") {
        cfg.master_96khz = true;
    }
    if let Some(rm) = hypermidi_cli_arg(args, "--reverb") {
        cfg.room = match rm.to_ascii_lowercase().as_str() {
            "plate" | "studio" => HyperMidiRoomPreset::StudioPlate,
            "sc55" | "roland" => HyperMidiRoomPreset::RolandSc55,
            "dry" | "none" => HyperMidiRoomPreset::Dry,
            _ => HyperMidiRoomPreset::ConcertHall,
        };
    }
    cfg
}

fn hypermidi_resolve_cli_sf2(args: &[String]) -> Option<Sf2Bank> {
    if let Some(p) = hypermidi_cli_arg(args, "--sf2").map(PathBuf::from) {
        return hypermidi_load_sf2(&p).ok();
    }
    hypermidi_find_default_soundfont().and_then(|p| hypermidi_load_sf2(&p).ok())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();

    if args.len() <= 1 || args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "HyperMIDI Hi-Fi 1.0 — System-Wide 24-bit/96kHz MIDI Optimizer & Synth\n\
             Usage:\n\
               hypermidi.exe --audit\n\
               hypermidi.exe --render-demo <out.wav> [--24bit|--16bit] [--96khz|--48khz] [--reverb hall|plate|sc55|dry]\n\
               hypermidi.exe --render <in.mid> --out <out.wav> [--sf2 <bank.sf2>] [--24bit|--16bit] [--96khz|--48khz]\n\
               hypermidi.exe --play <in.mid> [--sf2 <bank.sf2>]\n\
               hypermidi.exe --listen [in_port_idx]\n\
               hypermidi.exe --export-bridge"
        );
        return ExitCode::SUCCESS;
    }

    if args.iter().any(|a| a == "--audit") {
        let rep = run_hypermidi_audit_and_bench();
        println!("{}", format_hypermidi_cli_report(&rep));
        return ExitCode::SUCCESS;
    }

    if args.iter().any(|a| a == "--export-bridge") {
        return match hypermidi_export_bridge_kit() {
            Ok(msg) => {
                println!("HYPERMIDI_BRIDGE_OK|{}", msg);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("HYPERMIDI_BRIDGE_ERR|{}", e);
                ExitCode::FAILURE
            }
        };
    }

    if let Some(out_path) = hypermidi_cli_arg(&args, "--render-demo") {
        let smf = hypermidi_build_demo_showcase_smf();
        let cfg = hypermidi_parse_cli_cfg(&args);
        let sf2 = hypermidi_resolve_cli_sf2(&args);
        return match hypermidi_render_smf_stereo(&smf, &cfg, sf2.as_ref()) {
            Ok(res) => {
                if let Err(e) = fs::write(&out_path, &res.wav_bytes) {
                    eprintln!("HYPERMIDI_WRITE_ERR|{}", e);
                    return ExitCode::FAILURE;
                }
                println!("HYPERMIDI_DEMO_OK|path={}|bytes={}|{}", out_path, res.wav_bytes.len(), res.summary);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("HYPERMIDI_RENDER_ERR|{}", e);
                ExitCode::FAILURE
            }
        };
    }

    if let Some(in_mid) = hypermidi_cli_arg(&args, "--render") {
        let out_wav = hypermidi_cli_arg(&args, "--out").unwrap_or_else(|| "hypermidi_out.wav".to_string());
        let Ok(smf) = fs::read(&in_mid) else {
            eprintln!("HYPERMIDI_ERR|cannot_read:{}", in_mid);
            return ExitCode::FAILURE;
        };
        let cfg = hypermidi_parse_cli_cfg(&args);
        let sf2 = hypermidi_resolve_cli_sf2(&args);
        return match hypermidi_render_smf_stereo(&smf, &cfg, sf2.as_ref()) {
            Ok(res) => {
                if let Err(e) = fs::write(&out_wav, &res.wav_bytes) {
                    eprintln!("HYPERMIDI_WRITE_ERR|{}", e);
                    return ExitCode::FAILURE;
                }
                println!("HYPERMIDI_RENDER_OK|out={}|bytes={}|{}", out_wav, res.wav_bytes.len(), res.summary);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("HYPERMIDI_ERR|{}", e);
                return ExitCode::FAILURE;
            }
        };
    }

    if let Some(in_mid) = hypermidi_cli_arg(&args, "--play") {
        let Ok(smf) = fs::read(&in_mid) else {
            eprintln!("HYPERMIDI_ERR|cannot_read:{}", in_mid);
            return ExitCode::FAILURE;
        };
        let mut cfg = hypermidi_parse_cli_cfg(&args);
        // PlaySoundW prefers 16-bit PCM WAV directly on all WinMM audio drivers cleanly
        cfg.bit_depth_24 = false;
        let sf2 = hypermidi_resolve_cli_sf2(&args);
        return match hypermidi_render_smf_stereo(&smf, &cfg, sf2.as_ref()) {
            Ok(res) => {
                println!("HYPERMIDI_PLAY|{}", res.summary);
                #[cfg(windows)]
                hypermidi_cli_win::hypermidi_play_wav_sync(&res.wav_bytes);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("HYPERMIDI_ERR|{}", e);
                ExitCode::FAILURE
            }
        };
    }

    if args.iter().any(|a| a == "--listen") {
        #[cfg(windows)]
        {
            let port_id: u32 = hypermidi_cli_arg(&args, "--listen")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let n_in = unsafe { hypermidi_cli_win::midiInGetNumDevs() };
            if n_in == 0 {
                println!("HYPERMIDI_LISTEN|midi_in_devs=0 (attach a virtual MIDI cable like loopMIDI or MIDI Services endpoint to route live streams)");
                return ExitCode::SUCCESS;
            }
            let mut h_mi: usize = 0;
            let rc = unsafe {
                hypermidi_cli_win::midiInOpen(
                    &mut h_mi,
                    port_id.min(n_in.saturating_sub(1)),
                    hypermidi_cli_win::hypermidi_in_callback as *const () as usize,
                    0,
                    0x0003_0000, // CALLBACK_FUNCTION
                )
            };
            if rc != 0 {
                eprintln!("HYPERMIDI_LISTEN_ERR|midiInOpen_rc={}", rc);
                return ExitCode::FAILURE;
            }
            unsafe {
                let _ = hypermidi_cli_win::midiInStart(h_mi);
            }
            println!("HYPERMIDI_LISTEN_OK|port={}|listening=10s", port_id);
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while std::time::Instant::now() < deadline {
                hypermidi_cli_win::hypermidi_drain_rx();
                thread::sleep(Duration::from_millis(20));
            }
            hypermidi_cli_win::hypermidi_drain_rx();
            unsafe {
                let _ = hypermidi_cli_win::midiInStop(h_mi);
                let _ = hypermidi_cli_win::midiInClose(h_mi);
            }
            return ExitCode::SUCCESS;
        }
    }

    ExitCode::SUCCESS
}
