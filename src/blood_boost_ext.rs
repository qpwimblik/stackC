//! BloodBooster v1.3.0 — Extended Native Engines Facade (`fan_out = 6`).
//!
//! Decouples `src/bin/blood_booster.rs` from heavy `stackC` engines:
//! - 32-way parallel rANS (`PZR1`) artifact/cache `pack` & `unpack`
//! - 4-worker clause-sharing `HyperSAT` portfolio + CDCL/ProbSAT runner
//! - `BalTrit64` `W1.58A8` GEMV, `Poly4` Snake-Chebyshev SWAR & `PZR1` native micro-benchmarks.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.

use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::altbt_swar::{baltrit64_gemv_w158a8_rows, ActBitPlanes64, BalTrit64Matrix};
use crate::ecstatica_core::ParallelPool;
use crate::hypersat::{generate_preset, parse_formula, solve_text};
use crate::poly_swar::{poly4_snake_dec16, poly4_snake_enc16};
use crate::ptz_parallel_rans::{decode_parallel_rans_32way, encode_parallel_rans_32way};
use crate::sat_portfolio::hsat_pf_solve_portfolio;

#[derive(Clone, Debug, Default)]
pub struct BloodPackStats {
    pub raw_bytes: usize,
    pub packed_bytes: usize,
    pub ratio: f64,
    pub elapsed_ms: f64,
    pub throughput_mb_s: f64,
}

#[derive(Clone, Debug, Default)]
pub struct BloodSatReport {
    pub strategy: String,
    pub verdict: String,
    pub ok: bool,
    pub verified: usize,
    pub num_clauses: usize,
    pub conflicts: usize,
    pub winner_worker: String,
    pub workers_used: usize,
    pub shared_clauses: usize,
    pub elapsed_ms: f64,
}

pub fn pack_pzr1_file(
    in_path: &Path,
    out_path: &Path,
    p_core_mask: u64,
) -> Result<BloodPackStats, String> {
    let raw = fs::read(in_path).map_err(|e| format!("read {}: {e}", in_path.display()))?;
    let pool = ParallelPool::new_with_affinity(None, p_core_mask);
    let t0 = Instant::now();
    let enc = encode_parallel_rans_32way(&raw, &pool);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    fs::write(out_path, &enc).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    let ratio = (raw.len() as f64) / (enc.len().max(1) as f64);
    let throughput_mb_s = (raw.len() as f64) / (1024.0 * 1024.0) / (elapsed_ms / 1000.0).max(1e-6);
    Ok(BloodPackStats {
        raw_bytes: raw.len(),
        packed_bytes: enc.len(),
        ratio,
        elapsed_ms,
        throughput_mb_s,
    })
}

pub fn unpack_pzr1_file(
    in_path: &Path,
    out_path: &Path,
    p_core_mask: u64,
) -> Result<BloodPackStats, String> {
    let enc = fs::read(in_path).map_err(|e| format!("read {}: {e}", in_path.display()))?;
    let pool = ParallelPool::new_with_affinity(None, p_core_mask);
    let t0 = Instant::now();
    let raw = decode_parallel_rans_32way(&enc, &pool)
        .map_err(|e| format!("decode {}: {e}", in_path.display()))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    fs::write(out_path, &raw).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    let ratio = (raw.len() as f64) / (enc.len().max(1) as f64);
    let throughput_mb_s = (raw.len() as f64) / (1024.0 * 1024.0) / (elapsed_ms / 1000.0).max(1e-6);
    Ok(BloodPackStats {
        raw_bytes: raw.len(),
        packed_bytes: enc.len(),
        ratio,
        elapsed_ms,
        throughput_mb_s,
    })
}

pub fn run_blood_verify_sat(spec_txt: &str, strat: &str) -> BloodSatReport {
    if strat.eq_ignore_ascii_case("portfolio") {
        let raw = match spec_txt.trim().strip_prefix("preset=") {
            Some(p) => generate_preset(p.trim()),
            None => spec_txt.to_string(),
        };
        let cnf = parse_formula(&raw);
        let pf = hsat_pf_solve_portfolio(cnf.num_vars, &cnf.clauses, true, 50_000, None, false);
        let r = pf.outcome;
        return BloodSatReport {
            strategy: "portfolio".to_string(),
            verdict: r.verdict,
            ok: r.ok,
            verified: r.verified,
            num_clauses: r.num_clauses,
            conflicts: r.conflicts,
            winner_worker: pf.winner_worker,
            workers_used: pf.workers_used,
            shared_clauses: pf.shared_clauses,
            elapsed_ms: r.elapsed_ms,
        };
    }
    let r = solve_text(spec_txt, strat, true);
    BloodSatReport {
        strategy: strat.to_string(),
        verdict: r.verdict,
        ok: r.ok,
        verified: r.verified,
        num_clauses: r.num_clauses,
        conflicts: r.conflicts,
        winner_worker: String::new(),
        workers_used: 1,
        shared_clauses: 0,
        elapsed_ms: r.elapsed_ms,
    }
}

/// Benchmarks `BalTrit64` `W1.58A8` GEMV, `Poly4` Snake-Chebyshev SWAR, and 32-way `PZR1` rANS.
pub fn run_blood_ext_bench(p_core_mask: u64) -> (f64, f64, f64, f64) {
    let rows = 64usize;
    let cols = 256usize;
    let trits: Vec<i8> = (0..rows * cols).map(|i| (((i * 7 + 3) % 3) as i8) - 1).collect();
    let act: Vec<i8> = (0..cols).map(|i| (((i * 13) % 251) as i16 - 125) as i8).collect();
    let w = BalTrit64Matrix::from_trits_i8(rows, cols, &trits);
    let planes = ActBitPlanes64::from_i8(&act);
    let mut out = vec![0i32; rows];
    let t0 = Instant::now();
    let iters = 400usize;
    for _ in 0..iters {
        baltrit64_gemv_w158a8_rows(&w, 0, rows, &planes, &mut out);
    }
    let bal_s = t0.elapsed().as_secs_f64().max(1e-9);
    let bal_gops = ((rows * cols * iters) as f64) / bal_s / 1e9;
    std::hint::black_box(&out);

    let t1 = Instant::now();
    let mut acc = 0x0123_4567_89AB_CDEFu64;
    let piters = 100_000usize;
    for i in 0..piters {
        let e = poly4_snake_enc16(acc.wrapping_add(i as u64));
        acc ^= poly4_snake_dec16(e);
    }
    let p_s = t1.elapsed().as_secs_f64().max(1e-9);
    let poly_mops = ((piters * 16) as f64) / p_s / 1e6;
    std::hint::black_box(acc);

    let sample: Vec<u8> = (0..(128 * 1024))
        .map(|i| b"fn blood_effect(x: u32) -> u32 needs { Fs } { return x * 3 + 1; }\n"[i % 64])
        .collect();
    let pool = ParallelPool::new_with_affinity(None, p_core_mask);
    let t2 = Instant::now();
    let enc = encode_parallel_rans_32way(&sample, &pool);
    let dec = decode_parallel_rans_32way(&enc, &pool).unwrap_or_default();
    let r_s = t2.elapsed().as_secs_f64().max(1e-9);
    let pzr_mb_s = ((sample.len() * 2) as f64) / (1024.0 * 1024.0) / r_s;
    let pzr_ratio = (sample.len() as f64) / (enc.len().max(1) as f64);
    std::hint::black_box(&dec);
    (bal_gops, poly_mops, pzr_mb_s, pzr_ratio)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ext_pack_sat_portfolio_and_bench_work() {
        let base = std::env::temp_dir().join(format!("bb_ext_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).expect("mkdir");
        let src = base.join("in.bin");
        let pzr = base.join("in.pzr1");
        let dst = base.join("out.bin");
        let data: Vec<u8> = (0..16_384).map(|i| (i % 19) as u8).collect();
        fs::write(&src, &data).expect("write");
        let pk = pack_pzr1_file(&src, &pzr, 0).expect("pack");
        let up = unpack_pzr1_file(&pzr, &dst, 0).expect("unpack");
        assert_eq!(pk.raw_bytes, data.len());
        assert_eq!(up.raw_bytes, data.len());
        assert_eq!(fs::read(&dst).expect("read dst"), data);
        let _ = fs::remove_dir_all(&base);

        let sat = run_blood_verify_sat("preset=rand150", "portfolio");
        assert_eq!(sat.verdict, "SAT");
        assert!(sat.ok && sat.workers_used >= 2);

        let (bal, poly, pzr_mb, ratio) = run_blood_ext_bench(0);
        assert!(bal > 0.0 && poly > 0.0 && pzr_mb > 0.0 && ratio > 1.0);
    }
}
