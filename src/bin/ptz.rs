//! `ptz.exe`: Standalone General-Purpose `.ptz` ("Poly-Trit-Zip") CLI Archiver.
//!
//! Everyday high-ratio archive engine powered by `PTZ2` solid blocks, SHA-256 dedup,
//! bijective domain filters (`BCJ-x86`, `Paeth-BMP`, `Poly4-BMP`, `StrideDelta`),
//! `PTZ-LZ2`, `SA-IS` `PTZ-BWT`, and 5-Model `PTZ-CM` context mixing.
//!
//! Usage:
//!   ptz a|compress <archive.ptz> <files_or_dirs...> [--level fast|balanced|ultra|max] [--comment "..."]
//!   ptz x|extract  <archive.ptz> [out_dir] [--filter <rel_path>]
//!   ptz l|list     <archive.ptz>
//!   ptz t|test     <archive.ptz>
//!   ptz bench      <file_or_dir>

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use stackc::ecstatica_core::ParallelPool;
use stackc::ptz_archive::{
    ptz_compress_inputs, ptz_extract_archive, ptz_inspect_archive, ptz_verify_archive, PtzLevel,
};

fn print_ptz_usage() {
    println!("PTZ Archiver CLI (ptz.exe) - PTZ2 Solid High-Ratio Compressor & Unpacker");
    println!("  ptz a|compress <out.ptz> <inputs...> [--level fast|balanced|ultra|max] [--comment \"...\"]");
    println!("  ptz x|extract  <in.ptz> [out_dir] [--filter <entry_path>]");
    println!("  ptz l|list     <in.ptz>");
    println!("  ptz t|test     <in.ptz>");
    println!("  ptz bench      <input_file_or_dir>");
    println!("  ptz rans32-bench");
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_ptz_usage();
        return ExitCode::SUCCESS;
    }
    let pool = ParallelPool::new(None);
    let cmd = args[1].to_ascii_lowercase();
    match cmd.as_str() {
        "a" | "compress" | "pack" => {
            if args.len() < 4 {
                eprintln!("Usage: ptz a <out.ptz> <files_or_dirs...> [--level fast|balanced|ultra|max]");
                return ExitCode::from(2);
            }
            let out_ptz = PathBuf::from(&args[2]);
            let mut inputs: Vec<PathBuf> = Vec::new();
            let mut level = PtzLevel::Ultra;
            let mut comment = String::new();
            let mut i = 3usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--level" | "-l" if i + 1 < args.len() => {
                        i += 1;
                        level = PtzLevel::level_from_name(&args[i]);
                    }
                    "--comment" | "-m" if i + 1 < args.len() => {
                        i += 1;
                        comment = args[i].clone();
                    }
                    other => inputs.push(PathBuf::from(other)),
                }
                i += 1;
            }
            match ptz_compress_inputs(&inputs, &out_ptz, level, &comment, &pool) {
                Ok(rep) => {
                    println!(
                        "PTZ_COMPRESS|OK|ver=PTZ{}|level={}|files={}|dirs={}|unique={}|blocks={}|dedup={}B|raw={}B|ptz={}B|ratio={:.2}x|saved={:.1}%|ms={:.2}|codecs={:?}|filters={:?}|out={}",
                        rep.format_ver, level.label(), rep.file_count, rep.dir_count, rep.unique_blobs,
                        rep.solid_blocks, rep.dedup_saved_bytes, rep.total_raw_bytes, rep.archive_bytes,
                        rep.ratio, rep.saved_pct, rep.elapsed_ms, rep.codec_counts, rep.filter_counts,
                        out_ptz.display()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("PTZ_COMPRESS|ERR|{}", e);
                    ExitCode::from(1)
                }
            }
        }
        "x" | "extract" | "unpack" => {
            if args.len() < 3 {
                eprintln!("Usage: ptz x <in.ptz> [out_dir] [--filter <entry>]");
                return ExitCode::from(2);
            }
            let in_ptz = PathBuf::from(&args[2]);
            let mut out_dir: Option<PathBuf> = None;
            let mut filter: Option<String> = None;
            let mut i = 3usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--filter" | "-f" if i + 1 < args.len() => {
                        i += 1;
                        filter = Some(args[i].clone());
                    }
                    other if out_dir.is_none() && !other.starts_with('-') => {
                        out_dir = Some(PathBuf::from(other));
                    }
                    _ => {}
                }
                i += 1;
            }
            let dst = out_dir.unwrap_or_else(|| {
                let stem = in_ptz.file_stem().and_then(|s| s.to_str()).unwrap_or("extracted");
                in_ptz
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(|p| p.join(stem))
                    .unwrap_or_else(|| PathBuf::from(stem))
            });
            match ptz_extract_archive(&in_ptz, &dst, filter.as_deref(), &pool) {
                Ok(n) => {
                    println!("PTZ_EXTRACT|OK|items={}|out={}", n, dst.display());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("PTZ_EXTRACT|ERR|{}", e);
                    ExitCode::from(1)
                }
            }
        }
        "l" | "list" | "t" | "test" => {
            if args.len() < 3 {
                eprintln!("Usage: ptz {} <in.ptz>", cmd);
                return ExitCode::from(2);
            }
            let in_ptz = PathBuf::from(&args[2]);
            let full = cmd == "t" || cmd == "test";
            let res = if full {
                ptz_verify_archive(&in_ptz, &pool)
            } else {
                ptz_inspect_archive(&in_ptz)
            };
            match res {
                Ok(rep) => {
                    println!(
                        "PTZ_{}|OK|ver=PTZ{}|files={}|dirs={}|unique={}|blocks={}|dedup={}B|raw={}B|ptz={}B|ratio={:.2}x|saved={:.1}%|seal_ok={}|ms={:.2}|codecs={:?}|filters={:?}",
                        if full { "TEST" } else { "LIST" },
                        rep.format_ver,
                        rep.file_count, rep.dir_count, rep.unique_blobs, rep.solid_blocks,
                        rep.dedup_saved_bytes, rep.total_raw_bytes, rep.archive_bytes,
                        rep.ratio, rep.saved_pct, rep.seal_ok, rep.elapsed_ms,
                        rep.codec_counts, rep.filter_counts
                    );
                    for ent in &rep.entries {
                        if ent.is_dir {
                            println!("  <DIR>        {}/", ent.rel_path);
                        } else {
                            println!(
                                "  {:>9} B -> ~{:>8} B  [{:<11} / {:<10}]  B{}  {}",
                                ent.raw_len,
                                ent.comp_len,
                                ent.codec.label(),
                                ent.filter.ptz_filter_label(),
                                ent.blob_id,
                                ent.rel_path
                            );
                        }
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("PTZ|ERR|{}", e);
                    ExitCode::from(1)
                }
            }
        }
        "bench" => {
            if args.len() < 3 {
                eprintln!("Usage: ptz bench <file_or_dir>");
                return ExitCode::from(2);
            }
            let src = PathBuf::from(&args[2]);
            let tmp = env::temp_dir().join(format!("ptz_bench_{}.ptz", std::process::id()));
            for lvl in [PtzLevel::Fast, PtzLevel::Balanced, PtzLevel::Ultra, PtzLevel::Max] {
                if let Ok(rep) = ptz_compress_inputs(std::slice::from_ref(&src), &tmp, lvl, "bench", &pool) {
                    println!(
                        "PTZ_BENCH|level={}|ver=PTZ{}|blocks={}|raw={}B|ptz={}B|ratio={:.2}x|saved={:.1}%|ms={:.2}|codecs={:?}|filters={:?}",
                        lvl.label(), rep.format_ver, rep.solid_blocks, rep.total_raw_bytes,
                        rep.archive_bytes, rep.ratio, rep.saved_pct, rep.elapsed_ms,
                        rep.codec_counts, rep.filter_counts
                    );
                }
            }
            let _ = std::fs::remove_file(&tmp);
            ExitCode::SUCCESS
        }
        "rans32-bench" => {
            let rep = stackc::ptz_parallel_rans::run_parallel_rans_bench();
            println!("{}", stackc::ptz_parallel_rans::format_parallel_rans_cli_report(&rep));
            ExitCode::SUCCESS
        }
        _ => {
            print_ptz_usage();
            ExitCode::SUCCESS
        }
    }
}
