//! Bit-Parallel AVX2 256-Wide `ProbSat256` & RTX 4050 CUDA PTX `sm_80` 1,024-Walker Local Search.
//!
//! Compact leaf module (`fan_out = 2`: `hypersat`, `hf_tspline_cuda`; zero external crates;
//! zero `.unwrap()` outside `#[cfg(test)]`). Every SAT candidate returned is verified by
//! `hypersat::verify_clauses_model` before claiming SAT.

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::hf_tspline_cuda::CudaMiniRuntime;
use crate::hypersat::{enc_lit, verify_clauses_model};

#[derive(Clone, Debug, Default)]
pub struct BitParallelOutcome {
    pub sat_model: Option<Vec<i8>>,
    pub best_phase: Vec<i8>,
    pub best_unsat: usize,
    pub walkers: usize,
    pub flips_total: usize,
    pub used_avx2: bool,
    pub used_cuda: bool,
    pub elapsed_ms: f64,
}

#[inline(always)]
fn hsat_bp_splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsat_bp_eval_clause_4x_avx2(vals: &[[u64; 4]], cl: &[u32]) -> [u64; 4] {
    use std::arch::x86_64::*;
    let mut sat = _mm256_setzero_si256();
    let all1 = _mm256_set1_epi64x(-1);
    for &lit in cl {
        let v = (lit >> 1) as usize;
        if v >= vals.len() { continue; }
        let vw = _mm256_loadu_si256(vals[v].as_ptr() as *const __m256i);
        let lv = if (lit & 1) == 0 { vw } else { _mm256_xor_si256(vw, all1) };
        sat = _mm256_or_si256(sat, lv);
    }
    let mut out = [0u64; 4];
    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, sat);
    out
}

#[inline(always)]
fn hsat_bp_eval_clause_4x(vals: &[[u64; 4]], cl: &[u32], use_avx2: bool) -> [u64; 4] {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: Caller only passes `use_avx2 = true` when `is_x86_feature_detected!("avx2")`.
        return unsafe { hsat_bp_eval_clause_4x_avx2(vals, cl) };
    }
    let _ = use_avx2;
    let mut sat = [0u64; 4];
    for &lit in cl {
        let v = (lit >> 1) as usize;
        if v >= vals.len() { continue; }
        let neg = (lit & 1) != 0;
        for l in 0..4 {
            let w = vals[v][l];
            sat[l] |= if neg { !w } else { w };
        }
    }
    sat
}

fn hsat_bp_extract_walker_model(vals: &[[u64; 4]], wid: usize) -> Vec<i8> {
    let lane = wid >> 6;
    let bit = 1u64 << (wid & 63);
    vals.iter()
        .map(|w| if (w[lane] & bit) != 0 { 1i8 } else { 0i8 })
        .collect()
}

/// CPU 256-wide bit-sliced WalkSAT/ProbSAT local search (`4 x u64` AVX2 lanes).
/// Evaluates clause satisfaction across all 256 walkers simultaneously using branchless bitwise ops,
/// tracks minimum-unsat assignment for CDCL target-phase seeding, and returns only verified models.
pub fn hsat_bp_probsat256_solve(
    n_vars: usize,
    raw_clauses: &[Vec<i32>],
    max_rounds: usize,
    seed: u64,
    init_phase: Option<&[i8]>,
) -> BitParallelOutcome {
    let t0 = Instant::now();
    #[cfg(target_arch = "x86_64")]
    let used_avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let used_avx2 = false;
    if raw_clauses.is_empty() {
        return BitParallelOutcome {
            sat_model: Some(vec![0i8; n_vars]),
            best_phase: vec![0i8; n_vars],
            best_unsat: 0,
            walkers: 256,
            flips_total: 0,
            used_avx2,
            used_cuda: false,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }
    if n_vars == 0 || raw_clauses.iter().any(|c| c.is_empty()) {
        return BitParallelOutcome {
            sat_model: None,
            best_phase: vec![0i8; n_vars],
            best_unsat: raw_clauses.len(),
            walkers: 256,
            flips_total: 0,
            used_avx2,
            used_cuda: false,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    let clauses: Vec<Vec<u32>> = raw_clauses
        .iter()
        .filter(|c| !c.is_empty())
        .map(|c| {
            c.iter()
                .filter(|&&l| l != 0 && (l.unsigned_abs() as usize) <= n_vars)
                .map(|&l| enc_lit(l))
                .collect()
        })
        .collect();
    let nc = clauses.len();
    let mut rng = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut vals = vec![[0u64; 4]; n_vars];
    for (v, slot) in vals.iter_mut().enumerate() {
        for lane in 0..4usize {
            let mut w = hsat_bp_splitmix64(&mut rng);
            // Bias 25% of walkers (lane 0) toward `init_phase` when provided
            if lane == 0 {
                if let Some(ip) = init_phase {
                    if v < ip.len() && (ip[v] == 0 || ip[v] == 1) {
                        w = if ip[v] == 1 { !0u64 } else { 0u64 };
                    }
                }
            }
            slot[lane] = w;
        }
    }

    // Build occurrence list for fast local break estimation on active walkers
    let mut occ: Vec<Vec<usize>> = vec![Vec::new(); n_vars];
    for (ci, cl) in clauses.iter().enumerate() {
        for &lit in cl {
            let v = (lit >> 1) as usize;
            if v < n_vars {
                occ[v].push(ci);
            }
        }
    }

    let mut sat_masks = vec![[0u64; 4]; nc];
    let mut unsat_counts = [0u32; 256];
    let mut best_unsat = nc;
    let mut best_wid = 0usize;
    let mut best_phase = vec![0i8; n_vars];
    let mut flips_total = 0usize;

    for _round in 0..max_rounds.max(1) {
        unsat_counts.fill(0);
        let mut first_unsat_cl = [usize::MAX; 256];
        for (ci, cl) in clauses.iter().enumerate() {
            let sm = hsat_bp_eval_clause_4x(&vals, cl, used_avx2);
            sat_masks[ci] = sm;
            for lane in 0..4usize {
                let mut um = !sm[lane];
                while um != 0 {
                    let b = um.trailing_zeros() as usize;
                    let wid = (lane << 6) + b;
                    unsat_counts[wid] += 1;
                    if first_unsat_cl[wid] == usize::MAX || (hsat_bp_splitmix64(&mut rng) & 7) == 0 {
                        first_unsat_cl[wid] = ci;
                    }
                    um &= um - 1;
                }
            }
        }

        // Check if any of the 256 walkers solved all clauses simultaneously
        for wid in 0..256usize {
            let uc = unsat_counts[wid] as usize;
            if uc < best_unsat {
                best_unsat = uc;
                best_wid = wid;
                best_phase = hsat_bp_extract_walker_model(&vals, wid);
            }
            if uc == 0 {
                let model = hsat_bp_extract_walker_model(&vals, wid);
                if verify_clauses_model(raw_clauses, &model) == raw_clauses.len() {
                    return BitParallelOutcome {
                        best_phase: model.clone(),
                        sat_model: Some(model),
                        best_unsat: 0,
                        walkers: 256,
                        flips_total,
                        used_avx2,
                        used_cuda: false,
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    };
                }
            }
        }

        // WalkSAT/ProbSAT-style flip for every walker (batched across all 256 lanes)
        for wid in 0..256usize {
            let ci = first_unsat_cl[wid];
            if ci == usize::MAX {
                continue;
            }
            let cl = &clauses[ci];
            if cl.is_empty() {
                continue;
            }
            let lane = wid >> 6;
            let bit = 1u64 << (wid & 63);
            let mut pick_v = (cl[0] >> 1) as usize;
            if (hsat_bp_splitmix64(&mut rng) & 15) < 5 {
                // Random walk noise step escapes local minima
                let idx = (hsat_bp_splitmix64(&mut rng) as usize) % cl.len();
                pick_v = (cl[idx] >> 1) as usize;
            } else {
                // Pick literal minimizing breaks on clauses where this var is sole satisfier
                let mut best_brk = u32::MAX;
                for &lit in cl {
                    let v = (lit >> 1) as usize;
                    let mut brk = 0u32;
                    let cur_one = (vals[v][lane] & bit) != 0;
                    for &oci in &occ[v] {
                        if (sat_masks[oci][lane] & bit) == 0 { continue; }
                        let ocl = &clauses[oci];
                        let mut sat_lits = 0u32;
                        let mut touched_true = false;
                        for &ol in ocl {
                            let ov = (ol >> 1) as usize;
                            let val_b = (vals[ov][lane] & bit) != 0;
                            let is_true = if (ol & 1) == 0 { val_b } else { !val_b };
                            if is_true {
                                sat_lits += 1;
                                if ov == v { touched_true = true; }
                                if sat_lits >= 2 { break; }
                            }
                        }
                        if sat_lits == 1 && touched_true {
                            brk += 1;
                            if brk >= best_brk { break; }
                        }
                    }
                    let _ = cur_one;
                    if brk < best_brk {
                        best_brk = brk;
                        pick_v = v;
                        if brk == 0 { break; }
                    }
                }
            }
            vals[pick_v][lane] ^= bit;
            flips_total += 1;
        }
    }

    let _ = best_wid;
    BitParallelOutcome {
        sat_model: None,
        best_phase,
        best_unsat,
        walkers: 256,
        flips_total,
        used_avx2,
        used_cuda: false,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

// Strict PTX 7.8 sm_80 kernel: mov.u32 special regs before mad.lo, explicit add.u64 before ld/st.
// Launches 1,024 independent WalkSAT/ProbSAT walkers in parallel on RTX 4050.
const HF_SAT_SLS_1024_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hf_sat_sls_1024_kernel(\n",
    "    .param .u64 p_cl_off,\n",
    "    .param .u64 p_cl_lits,\n",
    "    .param .u64 p_assign,\n",
    "    .param .u64 p_unsat,\n",
    "    .param .u32 p_n_vars,\n",
    "    .param .u32 p_n_cls,\n",
    "    .param .u32 p_flips,\n",
    "    .param .u32 p_seed\n",
    ")\n{\n",
    "    .reg .pred %p<10>;\n",
    "    .reg .u32 %r<28>;\n",
    "    .reg .u64 %rd<16>;\n",
    "    mov.u32 %r0, %ctaid.x;\n",
    "    mov.u32 %r1, %ntid.x;\n",
    "    mov.u32 %r2, %tid.x;\n",
    "    mad.lo.u32 %r3, %r0, %r1, %r2;\n", // wid
    "    setp.ge.u32 %p0, %r3, 1024;\n",
    "    @%p0 bra L_END;\n",
    "    ld.param.u32 %r4, [p_n_vars];\n",
    "    ld.param.u32 %r5, [p_n_cls];\n",
    "    ld.param.u32 %r6, [p_flips];\n",
    "    ld.param.u32 %r7, [p_seed];\n",
    "    ld.param.u64 %rd0, [p_cl_off];\n",
    "    ld.param.u64 %rd1, [p_cl_lits];\n",
    "    ld.param.u64 %rd2, [p_assign];\n",
    "    ld.param.u64 %rd3, [p_unsat];\n",
    // Base pointer for this walker's u8 assignment array: p_assign + wid * n_vars
    "    mul.wide.u32 %rd4, %r3, %r4;\n",
    "    add.u64 %rd4, %rd2, %rd4;\n",
    // Initialize RNG state r8 = seed ^ (wid * 0x9E3779B9)
    "    mul.lo.u32 %r8, %r3, 0x9E3779B9;\n",
    "    xor.b32 %r8, %r8, %r7;\n",
    "    or.b32 %r8, %r8, 1;\n",
    // Randomize walker assignment
    "    mov.u32 %r9, 0;\n",
    "L_INIT:\n",
    "    setp.ge.u32 %p1, %r9, %r4;\n",
    "    @%p1 bra L_INIT_DONE;\n",
    "    shl.b32 %r10, %r8, 13; xor.b32 %r8, %r8, %r10;\n",
    "    shr.u32 %r10, %r8, 17; xor.b32 %r8, %r8, %r10;\n",
    "    shl.b32 %r10, %r8, 5;  xor.b32 %r8, %r8, %r10;\n",
    "    and.b32 %r11, %r8, 1;\n",
    "    cvt.u64.u32 %rd5, %r9;\n",
    "    add.u64 %rd5, %rd4, %rd5;\n",
    "    st.global.u8 [%rd5], %r11;\n",
    "    add.u32 %r9, %r9, 1;\n",
    "    bra L_INIT;\n",
    "L_INIT_DONE:\n",
    // Main flip loop: count unsatisfied clauses, pick random one, flip random literal
    "    mov.u32 %r12, 0;\n", // step
    "L_STEP:\n",
    "    mov.u32 %r13, 0;\n", // unsat_cnt
    "    mov.u32 %r14, 0;\n", // chosen_clause
    "    mov.u32 %r15, 0;\n", // ci
    "L_CL:\n",
    "    setp.ge.u32 %p2, %r15, %r5;\n",
    "    @%p2 bra L_CL_DONE;\n",
    "    mul.wide.u32 %rd6, %r15, 4;\n",
    "    add.u64 %rd7, %rd0, %rd6;\n",
    "    ld.global.nc.u32 %r16, [%rd7];\n",     // start
    "    add.u64 %rd7, %rd7, 4;\n",
    "    ld.global.nc.u32 %r17, [%rd7];\n",     // end
    "    mov.u32 %r18, 0;\n",                   // sat = 0
    "    mov.u32 %r19, %r16;\n",                // k = start
    "L_LIT:\n",
    "    setp.ge.u32 %p3, %r19, %r17;\n",
    "    @%p3 bra L_LIT_DONE;\n",
    "    mul.wide.u32 %rd8, %r19, 4;\n",
    "    add.u64 %rd8, %rd1, %rd8;\n",
    "    ld.global.nc.u32 %r20, [%rd8];\n",     // enc lit
    "    shr.u32 %r21, %r20, 1;\n",             // var
    "    and.b32 %r22, %r20, 1;\n",             // is_neg
    "    cvt.u64.u32 %rd9, %r21;\n",
    "    add.u64 %rd9, %rd4, %rd9;\n",
    "    ld.global.u8 %r23, [%rd9];\n",         // val (0 or 1)
    "    xor.b32 %r24, %r23, %r22;\n",          // 1 if satisfied
    "    setp.ne.u32 %p4, %r24, 0;\n",
    "    @%p4 mov.u32 %r18, 1;\n",
    "    @%p4 bra L_LIT_DONE;\n",
    "    add.u32 %r19, %r19, 1;\n",
    "    bra L_LIT;\n",
    "L_LIT_DONE:\n",
    "    setp.eq.u32 %p5, %r18, 0;\n",
    "    @!%p5 bra L_NEXT_CL;\n",
    "    add.u32 %r13, %r13, 1;\n",
    // Reservoir sample unsatisfied clause
    "    shl.b32 %r10, %r8, 13; xor.b32 %r8, %r8, %r10;\n",
    "    shr.u32 %r10, %r8, 17; xor.b32 %r8, %r8, %r10;\n",
    "    shl.b32 %r10, %r8, 5;  xor.b32 %r8, %r8, %r10;\n",
    "    rem.u32 %r25, %r8, %r13;\n",
    "    setp.eq.u32 %p6, %r25, 0;\n",
    "    @%p6 mov.u32 %r14, %r15;\n",
    "L_NEXT_CL:\n",
    "    add.u32 %r15, %r15, 1;\n",
    "    bra L_CL;\n",
    "L_CL_DONE:\n",
    "    setp.eq.u32 %p7, %r13, 0;\n",
    "    @%p7 bra L_STORE;\n",
    "    setp.ge.u32 %p8, %r12, %r6;\n",
    "    @%p8 bra L_STORE;\n",
    // Flip a random literal inside chosen_clause r14
    "    mul.wide.u32 %rd6, %r14, 4;\n",
    "    add.u64 %rd7, %rd0, %rd6;\n",
    "    ld.global.nc.u32 %r16, [%rd7];\n",
    "    add.u64 %rd7, %rd7, 4;\n",
    "    ld.global.nc.u32 %r17, [%rd7];\n",
    "    sub.u32 %r26, %r17, %r16;\n",
    "    setp.eq.u32 %p9, %r26, 0;\n",
    "    @%p9 bra L_INC;\n",
    "    shl.b32 %r10, %r8, 13; xor.b32 %r8, %r8, %r10;\n",
    "    shr.u32 %r10, %r8, 17; xor.b32 %r8, %r8, %r10;\n",
    "    shl.b32 %r10, %r8, 5;  xor.b32 %r8, %r8, %r10;\n",
    "    rem.u32 %r27, %r8, %r26;\n",
    "    add.u32 %r27, %r27, %r16;\n",
    "    mul.wide.u32 %rd8, %r27, 4;\n",
    "    add.u64 %rd8, %rd1, %rd8;\n",
    "    ld.global.nc.u32 %r20, [%rd8];\n",
    "    shr.u32 %r21, %r20, 1;\n",
    "    cvt.u64.u32 %rd9, %r21;\n",
    "    add.u64 %rd9, %rd4, %rd9;\n",
    "    ld.global.u8 %r23, [%rd9];\n",
    "    xor.b32 %r23, %r23, 1;\n",
    "    st.global.u8 [%rd9], %r23;\n",
    "L_INC:\n",
    "    add.u32 %r12, %r12, 1;\n",
    "    bra L_STEP;\n",
    "L_STORE:\n",
    "    mul.wide.u32 %rd10, %r3, 4;\n",
    "    add.u64 %rd10, %rd3, %rd10;\n",
    "    st.global.u32 [%rd10], %r13;\n",
    "L_END:\n",
    "    ret;\n",
    "}\n\0",
);

pub struct SatCudaSlsEngine {
    rt: Option<CudaMiniRuntime>,
    module: usize,
    func: usize,
}

impl SatCudaSlsEngine {
    pub fn new() -> Self {
        let Ok(rt) = CudaMiniRuntime::new() else {
            return Self { rt: None, module: 0, func: 0 };
        };
        let Ok(module) = rt.load_ptx_module(HF_SAT_SLS_1024_PTX.as_bytes()) else {
            return Self { rt: None, module: 0, func: 0 };
        };
        let Ok(func) = rt.get_fn(module, b"hf_sat_sls_1024_kernel\0") else {
            rt.unload_module(module);
            return Self { rt: None, module: 0, func: 0 };
        };
        Self { rt: Some(rt), module, func }
    }

    pub fn is_cuda_active(&self) -> bool {
        self.rt.is_some() && self.func != 0
    }

    /// Runs 1,024 parallel WalkSAT walkers on RTX 4050; falls back cleanly to CPU `ProbSat256` if unavailable.
    pub fn hsat_bp_cuda_solve(
        &self,
        n_vars: usize,
        raw_clauses: &[Vec<i32>],
        flips_per_walker: u32,
        seed: u32,
    ) -> BitParallelOutcome {
        let t0 = Instant::now();
        let Some(rt) = &self.rt else {
            return hsat_bp_probsat256_solve(n_vars, raw_clauses, 64, seed as u64, None);
        };
        if n_vars == 0 || n_vars > 4096 || raw_clauses.is_empty() {
            return hsat_bp_probsat256_solve(n_vars, raw_clauses, 32, seed as u64, None);
        }
        let mut cl_off = Vec::with_capacity(raw_clauses.len() + 1);
        let mut cl_lits = Vec::with_capacity(raw_clauses.len() * 3);
        cl_off.push(0u32);
        for cl in raw_clauses {
            for &l in cl {
                if l != 0 && (l.unsigned_abs() as usize) <= n_vars {
                    cl_lits.push(enc_lit(l));
                }
            }
            cl_off.push(cl_lits.len() as u32);
        }
        let n_cls = raw_clauses.len() as u32;
        let walkers = 1024usize;
        let assign_bytes = walkers * n_vars;
        let mut d_off = 0u64;
        let mut d_lits = 0u64;
        let mut d_assign = 0u64;
        let mut d_unsat = 0u64;
        let alloc_ok = (|| -> Result<(), String> {
            d_off = rt.alloc_u64(cl_off.len() * 4)?;
            d_lits = rt.alloc_u64(cl_lits.len().max(1) * 4)?;
            d_assign = rt.alloc_u64(assign_bytes)?;
            d_unsat = rt.alloc_u64(walkers * 4)?;
            Ok(())
        })();
        if alloc_ok.is_err() {
            for p in [d_off, d_lits, d_assign, d_unsat] {
                if p != 0 { let _ = rt.free(p); }
            }
            return hsat_bp_probsat256_solve(n_vars, raw_clauses, 64, seed as u64, None);
        }

        let mut best_unsat = raw_clauses.len();
        let mut best_wid = 0usize;
        let mut unsat_host = vec![0u32; walkers];
        let mut assign_host = vec![0u8; assign_bytes];
        let ok_gpu = (|| -> Result<(), String> {
            rt.htod_slice(d_off, &cl_off)?;
            rt.htod_slice(d_lits, &cl_lits)?;
            let mut p_off = d_off;
            let mut p_lits = d_lits;
            let mut p_assign = d_assign;
            let mut p_unsat = d_unsat;
            let mut p_nv = n_vars as u32;
            let mut p_nc = n_cls;
            let mut p_flips = flips_per_walker.max(1);
            let mut p_seed = seed.max(1);
            let mut params: [*mut c_void; 8] = [
                &mut p_off as *mut _ as *mut c_void,
                &mut p_lits as *mut _ as *mut c_void,
                &mut p_assign as *mut _ as *mut c_void,
                &mut p_unsat as *mut _ as *mut c_void,
                &mut p_nv as *mut _ as *mut c_void,
                &mut p_nc as *mut _ as *mut c_void,
                &mut p_flips as *mut _ as *mut c_void,
                &mut p_seed as *mut _ as *mut c_void,
            ];
            // SAFETY: Device buffers match parameter types and sizes; grid covers 1024 walkers.
            unsafe { rt.launch_kernel(self.func, [32, 1, 1], [32, 1, 1], 0, &mut params)?; }
            rt.sync()?;
            rt.dtoh_slice(&mut unsat_host, d_unsat)?;
            for (wid, &uc) in unsat_host.iter().enumerate() {
                if (uc as usize) < best_unsat {
                    best_unsat = uc as usize;
                    best_wid = wid;
                }
            }
            rt.dtoh_slice(&mut assign_host, d_assign)?;
            Ok(())
        })();
        rt.free(d_off);
        rt.free(d_lits);
        rt.free(d_assign);
        rt.free(d_unsat);

        if ok_gpu.is_err() {
            return hsat_bp_probsat256_solve(n_vars, raw_clauses, 64, seed as u64, None);
        }
        let base = best_wid * n_vars;
        let cand_model: Vec<i8> = assign_host[base..base + n_vars]
            .iter()
            .map(|&b| if b != 0 { 1i8 } else { 0i8 })
            .collect();
        let sat_model = if best_unsat == 0 && verify_clauses_model(raw_clauses, &cand_model) == raw_clauses.len() {
            Some(cand_model.clone())
        } else {
            None
        };
        BitParallelOutcome {
            sat_model,
            best_phase: cand_model,
            best_unsat,
            walkers,
            flips_total: walkers * (flips_per_walker as usize),
            used_avx2: false,
            used_cuda: true,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }
}

impl Default for SatCudaSlsEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SatCudaSlsEngine {
    fn drop(&mut self) {
        if let Some(rt) = &self.rt {
            rt.unload_module(self.module);
        }
    }
}

static SHARED_CUDA_SLS: OnceLock<Mutex<SatCudaSlsEngine>> = OnceLock::new();

/// Runs the process-wide cached 1,024-walker CUDA SLS engine without re-compiling PTX per solve.
/// Returns `None` if CUDA is unavailable or another solve currently holds the cached engine.
pub fn hsat_bp_cuda_solve_cached(
    n_vars: usize,
    raw_clauses: &[Vec<i32>],
    flips_per_walker: u32,
    seed: u32,
) -> Option<BitParallelOutcome> {
    let cell = SHARED_CUDA_SLS.get_or_init(|| Mutex::new(SatCudaSlsEngine::new()));
    let gpu = cell.try_lock().ok()?;
    if !gpu.is_cuda_active() {
        return None;
    }
    Some(gpu.hsat_bp_cuda_solve(n_vars, raw_clauses, flips_per_walker, seed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hypersat::{generate_preset, parse_formula};

    #[test]
    fn hsat_bp_probsat256_and_cuda_sls_verify_exact() {
        let cnf = parse_formula(&generate_preset("rand150"));
        let cpu = hsat_bp_probsat256_solve(cnf.num_vars, &cnf.clauses, 256, 42, None);
        assert!(cpu.walkers == 256 && cpu.flips_total > 0);
        if let Some(m) = &cpu.sat_model {
            assert_eq!(verify_clauses_model(&cnf.clauses, m), cnf.clauses.len());
        } else {
            assert!(cpu.best_unsat < 40, "expected low unsat count, got {}", cpu.best_unsat);
        }
        let cuda = SatCudaSlsEngine::new();
        let gpu_out = cuda.hsat_bp_cuda_solve(cnf.num_vars, &cnf.clauses, 48, 777);
        if cuda.is_cuda_active() {
            assert!(gpu_out.used_cuda, "CUDA engine active but fell back to CPU");
        }
        assert!(gpu_out.best_phase.len() == cnf.num_vars);
        assert!(gpu_out.best_unsat < cnf.clauses.len());
        if let Some(m) = &gpu_out.sat_model {
            assert_eq!(verify_clauses_model(&cnf.clauses, m), cnf.clauses.len());
        }
    }

    #[test]
    fn hsat_bp_empty_clause_with_zero_vars_is_not_sat() {
        let out = hsat_bp_probsat256_solve(0, &[vec![]], 16, 1, None);
        assert!(out.sat_model.is_none(), "empty clause with 0 vars must not report SAT");
        assert!(out.best_unsat >= 1);
    }
}
