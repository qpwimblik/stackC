//! `zpt_tool.exe` — Dedicated CLI Utility for `.zpt` Retro DOS Collections,
//! `hyperdos4.cfg` Generation, and `HYPERDOS4_EXPERT_GUIDE.pdf` Generation.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use stackc_dos::dos_cfg::{save_cfg, DosConfig};
use stackc_dos::dos_pdf_guide::generate_expert_pdf_guide;
use stackc::dos_zpt::{
    compress_blob_best, zpt_inspect, zpt_pack_dir, zpt_unpack, zpt_verify, ZptMeta,
};

fn usage() {
    eprintln!(
        "zpt_tool - HyperDOS 4+ .ZPT Collection Archiver\n\
         Commands:\n\
         \tzpt_tool pack <src_dir> <out.zpt> [--title T] [--cpu 8086|..|pentium3] [--video vga|vesa_vbe|3dfx_voodoo] [--entry EXE]\n\
         \tzpt_tool unpack <in.zpt> <out_dir>\n\
         \tzpt_tool inspect <in.zpt>\n\
         \tzpt_tool verify <in.zpt>\n\
         \tzpt_tool bench <dir>\n\
         \tzpt_tool gen-cfg <out.cfg>\n\
         \tzpt_tool gen-guide <out.pdf>"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        return ExitCode::from(1);
    }
    match args[1].as_str() {
        "pack" => {
            if args.len() < 4 {
                usage();
                return ExitCode::from(1);
            }
            let src = PathBuf::from(&args[2]);
            let out = PathBuf::from(&args[3]);
            let mut meta = ZptMeta {
                dos_ver: "4.10".into(),
                ..ZptMeta::default()
            };
            let mut i = 4usize;
            while i + 1 < args.len() {
                match args[i].as_str() {
                    "--title" => meta.title = args[i + 1].clone(),
                    "--year" => meta.year = args[i + 1].clone(),
                    "--cpu" => meta.cpu_profile = args[i + 1].clone(),
                    "--video" => meta.video_mode = args[i + 1].clone(),
                    "--entry" => meta.entry_exe = args[i + 1].clone(),
                    "--cfg" => meta.cfg_override = std::fs::read_to_string(&args[i + 1]).unwrap_or_default(),
                    _ => {}
                }
                i += 2;
            }
            match zpt_pack_dir(&src, &out, &meta) {
                Ok(st) => {
                    println!(
                        "ZPT_PACK|OK|files={}|unique_blobs={}|dedup_saved={}B|raw={}B|archive={}B|ratio={:.2}x|codecs={:?}",
                        st.file_count, st.unique_blobs, st.dedup_saved_bytes, st.total_raw_bytes, st.archive_bytes, st.ratio, st.codec_counts
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("ZPT_PACK|ERR|{}", e);
                    ExitCode::from(1)
                }
            }
        }
        "unpack" => {
            if args.len() < 4 {
                usage();
                return ExitCode::from(1);
            }
            match zpt_unpack(&PathBuf::from(&args[2]), &PathBuf::from(&args[3])) {
                Ok(n) => {
                    println!("ZPT_UNPACK|OK|files={}|out={}", n, args[3]);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("ZPT_UNPACK|ERR|{}", e);
                    ExitCode::from(1)
                }
            }
        }
        "inspect" | "verify" => {
            if args.len() < 3 {
                usage();
                return ExitCode::from(1);
            }
            let p = PathBuf::from(&args[2]);
            let res = if args[1] == "verify" { zpt_verify(&p) } else { zpt_inspect(&p) };
            match res {
                Ok(rep) => {
                    println!(
                        "ZPT_{}|OK|title={}|cpu={}|video={}|files={}|unique={}|dedup={}B|raw={}B|archive={}B|ratio={:.2}x|sha256_ok={}|codecs={:?}",
                        args[1].to_ascii_uppercase(),
                        rep.meta.title,
                        rep.meta.cpu_profile,
                        rep.meta.video_mode,
                        rep.file_count,
                        rep.unique_blobs,
                        rep.dedup_saved_bytes,
                        rep.total_raw_bytes,
                        rep.archive_bytes,
                        rep.ratio,
                        rep.archive_sha256_ok,
                        rep.codec_counts
                    );
                    for e in &rep.entries {
                        println!("  entry|blob={}|bytes={}|path={}", e.blob_id, e.raw_len, e.rel_path);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("ZPT|ERR|{}", e);
                    ExitCode::from(1)
                }
            }
        }
        "bench" => {
            if args.len() < 3 {
                usage();
                return ExitCode::from(1);
            }
            let dir = PathBuf::from(&args[2]);
            let mut raw_tot = 0usize;
            let mut comp_tot = 0usize;
            let mut counts = [0usize; 5];
            if let Ok(rd) = std::fs::read_dir(&dir) {
                for ent in rd.flatten() {
                    if let Ok(bytes) = std::fs::read(ent.path()) {
                        raw_tot += bytes.len();
                        let (c, out) = compress_blob_best(&bytes);
                        comp_tot += out.len();
                        counts[c as usize] += 1;
                    }
                }
            }
            let ratio = if comp_tot > 0 { (raw_tot as f64) / (comp_tot as f64) } else { 1.0 };
            println!("ZPT_BENCH|OK|raw={}B|comp={}B|ratio={:.2}x|codecs={:?}", raw_tot, comp_tot, ratio, counts);
            ExitCode::SUCCESS
        }
        "gen-cfg" => {
            if args.len() < 3 {
                usage();
                return ExitCode::from(1);
            }
            let p = PathBuf::from(&args[2]);
            match save_cfg(&p, &DosConfig::default()) {
                Ok(()) => {
                    println!("ZPT_GEN_CFG|OK|path={}", p.display());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("ZPT_GEN_CFG|ERR|{}", e);
                    ExitCode::from(1)
                }
            }
        }
        "gen-guide" => {
            if args.len() < 3 {
                usage();
                return ExitCode::from(1);
            }
            let p = PathBuf::from(&args[2]);
            match generate_expert_pdf_guide(&p) {
                Ok(n) => {
                    println!("ZPT_GEN_GUIDE|OK|bytes={}|path={}", n, p.display());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("ZPT_GEN_GUIDE|ERR|{}", e);
                    ExitCode::from(1)
                }
            }
        }
        _ => {
            usage();
            ExitCode::from(1)
        }
    }
}
