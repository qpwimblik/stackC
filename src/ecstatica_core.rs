//! Pure-leaf Ecstatica Core primitives: persistent lock-free `ParallelPool`,
//! `SendSlicePtr`, camera/light/render parameters, fast vector math, and value noise.
//!
//! Zero internal crate dependencies so `ecstatica_engine`, `hf_implicit_models`,
//! `hf_tspline_analytic`, and `hf_particulate` share these types cleanly with zero cycles.

use std::cell::UnsafeCell;
use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub const TILE_SIZE: usize = 16;
pub const NEAR_CLIP: f32 = 0.05;
pub const FAR_VIEW_DIST: f32 = 4800.0;

// ===========================================================================
// 1. Persistent Lock-Free Worker Thread Pool
// ===========================================================================

type ErasedJobFn = fn(*const (), usize, usize);

struct PoolShared {
    lock: Mutex<PoolState>,
    cv_work: Condvar,
    cv_done: Condvar,
    next_chunk: AtomicUsize,
    num_chunks: AtomicUsize,
    total_items: AtomicUsize,
    chunk_size: AtomicUsize,
    active_workers: AtomicUsize,
    sleeping_workers: AtomicUsize,
    generation: AtomicU64,
    shutdown: AtomicBool,
    job_ptr: UnsafeCell<*const ()>,
    job_fn: UnsafeCell<Option<ErasedJobFn>>,
}

struct PoolState {
    generation: u64,
    in_flight: bool,
}

unsafe impl Sync for PoolShared {}
unsafe impl Send for PoolShared {}

fn trampoline<F: Fn(usize, usize) + Sync>(ptr: *const (), start: usize, end: usize) {
    // SAFETY: `ptr` points to a stack-pinned `&F` whose lifetime outlives all workers in `par_for`.
    let f = unsafe { &*(ptr as *const F) };
    f(start, end);
}

#[derive(Clone, Copy)]
pub struct SendSlicePtr<T>(*mut T);
unsafe impl<T: Send> Send for SendSlicePtr<T> {}
unsafe impl<T: Send> Sync for SendSlicePtr<T> {}

impl<T> SendSlicePtr<T> {
    #[inline]
    pub fn new(slice: &mut [T]) -> Self {
        Self(slice.as_mut_ptr())
    }

    #[inline]
    pub unsafe fn write(&self, idx: usize, val: T) {
        *self.0.add(idx) = val;
    }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut T {
        self.0
    }

    /// # Safety
    /// Caller must ensure `idx` is within the backing slice allocation.
    #[inline]
    pub unsafe fn add_ptr(&self, idx: usize) -> *mut T {
        self.0.add(idx)
    }

    /// # Safety
    /// Caller must guarantee disjoint `idx` access across parallel threads.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn get_mut(&self, idx: usize) -> &mut T {
        &mut *self.0.add(idx)
    }
}

impl SendSlicePtr<u8> {
    #[inline]
    pub unsafe fn write_u32_unaligned(&self, byte_idx: usize, val: u32) {
        (self.0.add(byte_idx) as *mut u32).write_unaligned(val);
    }
}

pub struct ParallelPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
    num_threads: usize,
}

impl ParallelPool {
    pub fn new(requested_threads: Option<usize>) -> Self {
        Self::new_with_affinity(requested_threads, 0)
    }

    pub fn new_with_affinity(requested_threads: Option<usize>, affinity_mask: u64) -> Self {
        let hw = thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 32);
        let num_threads = requested_threads.unwrap_or(hw).clamp(1, 32);
        let shared = Arc::new(PoolShared {
            lock: Mutex::new(PoolState {
                generation: 0,
                in_flight: false,
            }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            next_chunk: AtomicUsize::new(0),
            num_chunks: AtomicUsize::new(0),
            total_items: AtomicUsize::new(0),
            chunk_size: AtomicUsize::new(1),
            active_workers: AtomicUsize::new(0),
            sleeping_workers: AtomicUsize::new(0),
            generation: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            job_ptr: UnsafeCell::new(std::ptr::null()),
            job_fn: UnsafeCell::new(None),
        });

        let use_pin = affinity_mask != 0 && (affinity_mask.count_ones() as usize) >= num_threads;
        let pin_bits: Vec<u64> = if use_pin {
            (0..64)
                .filter(|b| (affinity_mask & (1u64 << b)) != 0)
                .map(|b| 1u64 << b)
                .collect()
        } else {
            Vec::new()
        };

        let mut workers = Vec::with_capacity(num_threads.saturating_sub(1));
        for w_idx in 1..num_threads {
            let sh = Arc::clone(&shared);
            let worker_mask = pin_bits.get(w_idx).copied().unwrap_or(0);
            workers.push(thread::spawn(move || {
                #[cfg(windows)]
                if worker_mask != 0 {
                    extern "system" {
                        fn GetCurrentThread() -> *mut std::ffi::c_void;
                        fn SetThreadAffinityMask(h: *mut std::ffi::c_void, mask: usize) -> usize;
                    }
                    unsafe {
                        let _ = SetThreadAffinityMask(GetCurrentThread(), worker_mask as usize);
                    }
                }
                let mut seen_gen = 0u64;
                loop {
                    for _ in 0..400 {
                        if sh.shutdown.load(Ordering::Acquire) || sh.generation.load(Ordering::Acquire) != seen_gen {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    if sh.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    if sh.generation.load(Ordering::Acquire) == seen_gen {
                        let mut st = sh.lock.lock().unwrap_or_else(|e| e.into_inner());
                        sh.sleeping_workers.fetch_add(1, Ordering::AcqRel);
                        while !sh.shutdown.load(Ordering::Acquire) && st.generation == seen_gen {
                            st = sh.cv_work.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                        sh.sleeping_workers.fetch_sub(1, Ordering::AcqRel);
                        if sh.shutdown.load(Ordering::Acquire) {
                            break;
                        }
                    }
                    let cur_gen = sh.generation.load(Ordering::Acquire);
                    if cur_gen == seen_gen {
                        continue;
                    }
                    seen_gen = cur_gen;
                    // SAFETY: `job_ptr`/`job_fn` are published with `generation` release before wakeup.
                    let (fn_ptr, fn_call) = unsafe { (*sh.job_ptr.get(), *sh.job_fn.get()) };

                    if let Some(call) = fn_call {
                        struct WorkerActiveGuard<'a> {
                            sh: &'a PoolShared,
                        }
                        impl Drop for WorkerActiveGuard<'_> {
                            fn drop(&mut self) {
                                if self.sh.active_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
                                    let _st = self.sh.lock.lock().unwrap_or_else(|e| e.into_inner());
                                    self.sh.cv_done.notify_all();
                                }
                            }
                        }
                        let _wg = WorkerActiveGuard { sh: &sh };
                        let total = sh.total_items.load(Ordering::Acquire);
                        let chunk = sh.chunk_size.load(Ordering::Acquire);
                        let nchunks = sh.num_chunks.load(Ordering::Acquire);
                        loop {
                            let c = sh.next_chunk.fetch_add(1, Ordering::Relaxed);
                            if c >= nchunks {
                                break;
                            }
                            let s = c * chunk;
                            let e = (s + chunk).min(total);
                            if s < e {
                                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    call(fn_ptr, s, e);
                                }));
                            }
                        }
                    } else if sh.active_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
                        let _st = sh.lock.lock().unwrap_or_else(|e| e.into_inner());
                        sh.cv_done.notify_all();
                    }
                }
            }));
        }

        Self {
            shared,
            workers,
            num_threads,
        }
    }

    #[inline]
    pub fn thread_count(&self) -> usize {
        self.num_threads
    }

    pub fn par_for<F: Fn(usize, usize) + Sync>(&self, total: usize, chunk: usize, f: F) {
        if total == 0 {
            return;
        }
        let ch = chunk.max(1);
        if self.workers.is_empty() || total <= ch {
            let mut s = 0;
            while s < total {
                let e = (s + ch).min(total);
                f(s, e);
                s = e;
            }
            return;
        }

        let nchunks = total.div_ceil(ch);
        let sh = &self.shared;
        struct ParForGuard<'a> {
            sh: &'a PoolShared,
        }
        impl Drop for ParForGuard<'_> {
            fn drop(&mut self) {
                for _ in 0..200 {
                    if self.sh.active_workers.load(Ordering::Acquire) == 0 {
                        break;
                    }
                    std::hint::spin_loop();
                }
                let mut st = self.sh.lock.lock().unwrap_or_else(|e| e.into_inner());
                while self.sh.active_workers.load(Ordering::Acquire) > 0 {
                    st = self.sh.cv_done.wait(st).unwrap_or_else(|e| e.into_inner());
                }
                // SAFETY: `active_workers == 0`, so no worker can dereference `job_ptr` again.
                unsafe {
                    *self.sh.job_ptr.get() = std::ptr::null();
                    *self.sh.job_fn.get() = None;
                }
                st.in_flight = false;
                self.sh.cv_done.notify_all();
            }
        }
        {
            let mut st = sh.lock.lock().unwrap_or_else(|e| e.into_inner());
            while st.in_flight {
                st = sh.cv_done.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.in_flight = true;
            sh.total_items.store(total, Ordering::Release);
            sh.chunk_size.store(ch, Ordering::Release);
            sh.num_chunks.store(nchunks, Ordering::Release);
            sh.next_chunk.store(0, Ordering::Release);
            sh.active_workers.store(self.workers.len(), Ordering::Release);
            // SAFETY: mutex `st` held; all workers are idle until `generation` increments below.
            unsafe {
                *sh.job_ptr.get() = (&f as *const F) as *const ();
                *sh.job_fn.get() = Some(trampoline::<F>);
            }
            st.generation = st.generation.wrapping_add(1);
            sh.generation.store(st.generation, Ordering::Release);
            if sh.sleeping_workers.load(Ordering::Acquire) > 0 {
                sh.cv_work.notify_all();
            }
        }
        let _guard = ParForGuard { sh };

        loop {
            let c = sh.next_chunk.fetch_add(1, Ordering::Relaxed);
            if c >= nchunks {
                break;
            }
            let s = c * ch;
            let e = (s + ch).min(total);
            if s < e {
                f(s, e);
            }
        }
    }
}

impl Drop for ParallelPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let _st = self.shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.cv_work.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

// ===========================================================================
// 2. Vector Math & Procedural Noise Primitives
// ===========================================================================

#[inline]
pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l2 = dot3(v, v);
    if l2 > 1e-12 {
        let inv = 1.0 / l2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
pub fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn mul3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
pub fn smoothstep_f32(e0: f32, e1: f32, x: f32) -> f32 {
    let denom = e1 - e0;
    if denom.abs() < 1e-12 {
        return if x >= e1 { 1.0 } else { 0.0 };
    }
    let t = ((x - e0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn fast_exp_neg(x: f32) -> f32 {
    if x <= 0.0 {
        return 1.0;
    }
    if x >= 16.0 {
        return 0.0;
    }
    let t = x * 0.125;
    let p = 1.0 + t * (1.0 + t * (0.5 + t * (0.16666667 + t * 0.04166667)));
    let r = 1.0 / p;
    let r2 = r * r;
    let r4 = r2 * r2;
    r4 * r4
}

#[inline]
pub fn fast_atan2(y: f32, x: f32) -> f32 {
    let ax = x.abs();
    let ay = y.abs();
    let mx = ax.max(ay);
    if mx < 1e-12 {
        return 0.0;
    }
    let mn = ax.min(ay);
    let a = mn / mx;
    let s = a * a;
    let mut r = ((-0.046496474_f32 * s + 0.15931422) * s - 0.32762276) * s * a + a;
    if ay > ax {
        r = 1.5707964 - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    if y < 0.0 { -r } else { r }
}

#[inline(always)]
fn fast_floor_i32(x: f32) -> i32 {
    if !x.is_finite() {
        return 0;
    }
    let xc = x.clamp((i32::MIN + 1) as f32, (i32::MAX - 128) as f32);
    let i = xc as i32;
    i - ((xc < (i as f32)) as i32)
}

#[inline]
pub fn fast_sin(x: f32) -> f32 {
    const INV_TAU: f32 = 1.0 / (2.0 * PI);
    const TAU: f32 = 2.0 * PI;
    let mut t = x - (fast_floor_i32(x * INV_TAU + 0.5) as f32) * TAU;
    if t > PI {
        t -= TAU;
    }
    let y = (4.0 / PI) * t - (4.0 / (PI * PI)) * t * t.abs();
    0.225 * (y * y.abs() - y) + y
}

#[inline]
pub fn fast_cos(x: f32) -> f32 {
    fast_sin(x + 1.5707964)
}

#[inline(always)]
fn hash21_u32(hx: u32, hy: u32) -> f32 {
    let mut n = hx ^ hy;
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    ((n ^ (n >> 16)) & 0x00ff_ffff) as f32 * (1.0 / 16777216.0)
}

#[inline(always)]
fn hash31_u32(hx: u32, hy: u32, hz: u32) -> f32 {
    let mut n = hx ^ hy ^ hz;
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    ((n ^ (n >> 16)) & 0x00ff_ffff) as f32 * (1.0 / 16777216.0)
}

#[inline]
pub fn hash21(x: f32, y: f32) -> f32 {
    let ix = fast_floor_i32(x) as u32;
    let iy = fast_floor_i32(y) as u32;
    hash21_u32(ix.wrapping_mul(374761393), iy.wrapping_mul(668265263))
}

#[inline]
pub fn hash31(x: f32, y: f32, z: f32) -> f32 {
    let ix = fast_floor_i32(x) as u32;
    let iy = fast_floor_i32(y) as u32;
    let iz = fast_floor_i32(z) as u32;
    hash31_u32(
        ix.wrapping_mul(374761393),
        iy.wrapping_mul(668265263),
        iz.wrapping_mul(2147483647),
    )
}

#[inline]
pub fn cpu_has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS.get_or_init(|| {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Evaluates 8 independent 3D value-noise samples using true 8-lane AVX2+FMA when available.
pub fn noise3_8x(xs: &[f32; 8], ys: &[f32; 8], zs: &[f32; 8]) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn noise3_8x_avx2(xs: &[f32; 8], ys: &[f32; 8], zs: &[f32; 8]) -> [f32; 8] {
            use std::arch::x86_64::*;
            let vx = _mm256_loadu_ps(xs.as_ptr());
            let vy = _mm256_loadu_ps(ys.as_ptr());
            let vz = _mm256_loadu_ps(zs.as_ptr());
            let fx0 = _mm256_floor_ps(vx);
            let fy0 = _mm256_floor_ps(vy);
            let fz0 = _mm256_floor_ps(vz);
            let ix = _mm256_cvttps_epi32(fx0);
            let iy = _mm256_cvttps_epi32(fy0);
            let iz = _mm256_cvttps_epi32(fz0);
            let fx = _mm256_sub_ps(vx, fx0);
            let fy = _mm256_sub_ps(vy, fy0);
            let fz = _mm256_sub_ps(vz, fz0);
            let three = _mm256_set1_ps(3.0);
            let neg_two = _mm256_set1_ps(-2.0);
            let ux = _mm256_mul_ps(_mm256_mul_ps(fx, fx), _mm256_fmadd_ps(neg_two, fx, three));
            let uy = _mm256_mul_ps(_mm256_mul_ps(fy, fy), _mm256_fmadd_ps(neg_two, fy, three));
            let uz = _mm256_mul_ps(_mm256_mul_ps(fz, fz), _mm256_fmadd_ps(neg_two, fz, three));

            let px_c = _mm256_set1_epi32(374761393u32 as i32);
            let py_c = _mm256_set1_epi32(668265263u32 as i32);
            let pz_c = _mm256_set1_epi32(2147483647u32 as i32);
            let one_i = _mm256_set1_epi32(1);
            let x0 = _mm256_mullo_epi32(ix, px_c);
            let x1 = _mm256_mullo_epi32(_mm256_add_epi32(ix, one_i), px_c);
            let y0 = _mm256_mullo_epi32(iy, py_c);
            let y1 = _mm256_mullo_epi32(_mm256_add_epi32(iy, one_i), py_c);
            let z0 = _mm256_mullo_epi32(iz, pz_c);
            let z1 = _mm256_mullo_epi32(_mm256_add_epi32(iz, one_i), pz_c);

            let hash_c = _mm256_set1_epi32(1274126177u32 as i32);
            let mask_c = _mm256_set1_epi32(0x00ff_ffff);
            let scale_f = _mm256_set1_ps(1.0 / 16777216.0);
            let hash8 = |hx: __m256i, hy: __m256i, hz: __m256i| -> __m256 {
                let h = _mm256_xor_si256(_mm256_xor_si256(hx, hy), hz);
                let s13 = _mm256_xor_si256(h, _mm256_srli_epi32::<13>(h));
                let mul = _mm256_mullo_epi32(s13, hash_c);
                let m = _mm256_and_si256(_mm256_xor_si256(mul, _mm256_srli_epi32::<16>(mul)), mask_c);
                _mm256_mul_ps(_mm256_cvtepi32_ps(m), scale_f)
            };
            let lerp = |a: __m256, b: __m256, t: __m256| -> __m256 {
                _mm256_fmadd_ps(_mm256_sub_ps(b, a), t, a)
            };
            let c000 = hash8(x0, y0, z0);
            let c100 = hash8(x1, y0, z0);
            let c010 = hash8(x0, y1, z0);
            let c110 = hash8(x1, y1, z0);
            let c001 = hash8(x0, y0, z1);
            let c101 = hash8(x1, y0, z1);
            let c011 = hash8(x0, y1, z1);
            let c111 = hash8(x1, y1, z1);
            let r0 = lerp(c000, c100, ux);
            let r1 = lerp(c010, c110, ux);
            let r2 = lerp(c001, c101, ux);
            let r3 = lerp(c011, c111, ux);
            let ry0 = lerp(r0, r1, uy);
            let ry1 = lerp(r2, r3, uy);
            let res = lerp(ry0, ry1, uz);
            let mut out = [0.0_f32; 8];
            _mm256_storeu_ps(out.as_mut_ptr(), res);
            out
        }
        if cpu_has_avx2_fma() {
            return unsafe { noise3_8x_avx2(xs, ys, zs) };
        }
    }
    let mut out = [0.0_f32; 8];
    for i in 0..8 {
        out[i] = noise3([xs[i], ys[i], zs[i]]);
    }
    out
}

#[inline]
pub fn noise2(x: f32, y: f32) -> f32 {
    let ix = fast_floor_i32(x);
    let iy = fast_floor_i32(y);
    let fx = x - (ix as f32);
    let fy = y - (iy as f32);
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let x0 = (ix as u32).wrapping_mul(374761393);
    let x1 = (ix.wrapping_add(1) as u32).wrapping_mul(374761393);
    let y0 = (iy as u32).wrapping_mul(668265263);
    let y1 = (iy.wrapping_add(1) as u32).wrapping_mul(668265263);
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn noise2_avx2(x0: u32, x1: u32, y0: u32, y1: u32, ux: f32, uy: f32) -> f32 {
            use std::arch::x86_64::*;
            let h_v = _mm_setr_epi32(
                (x0 ^ y0) as i32,
                (x1 ^ y0) as i32,
                (x0 ^ y1) as i32,
                (x1 ^ y1) as i32,
            );
            let s13 = _mm_xor_si128(h_v, _mm_srli_epi32::<13>(h_v));
            let mul = _mm_mullo_epi32(s13, _mm_set1_epi32(1274126177u32 as i32));
            let masked = _mm_and_si128(
                _mm_xor_si128(mul, _mm_srli_epi32::<16>(mul)),
                _mm_set1_epi32(0x00ff_ffff),
            );
            let vals = _mm_mul_ps(_mm_cvtepi32_ps(masked), _mm_set1_ps(1.0 / 16777216.0));
            let mut arr = [0.0_f32; 4];
            _mm_storeu_ps(arr.as_mut_ptr(), vals);
            let top = arr[0] + (arr[1] - arr[0]) * ux;
            let bot = arr[2] + (arr[3] - arr[2]) * ux;
            top + (bot - top) * uy
        }
        if cpu_has_avx2_fma() {
            return unsafe { noise2_avx2(x0, x1, y0, y1, ux, uy) };
        }
    }
    let a = hash21_u32(x0, y0);
    let b = hash21_u32(x1, y0);
    let c = hash21_u32(x0, y1);
    let d = hash21_u32(x1, y1);
    (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy
}

#[inline]
pub fn noise3(p: [f32; 3]) -> f32 {
    let ix = fast_floor_i32(p[0]);
    let iy = fast_floor_i32(p[1]);
    let iz = fast_floor_i32(p[2]);
    let fx = p[0] - (ix as f32);
    let fy = p[1] - (iy as f32);
    let fz = p[2] - (iz as f32);
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let x0 = (ix as u32).wrapping_mul(374761393);
    let x1 = (ix.wrapping_add(1) as u32).wrapping_mul(374761393);
    let y0 = (iy as u32).wrapping_mul(668265263);
    let y1 = (iy.wrapping_add(1) as u32).wrapping_mul(668265263);
    let z0 = (iz as u32).wrapping_mul(2147483647);
    let z1 = (iz.wrapping_add(1) as u32).wrapping_mul(2147483647);

    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn noise3_avx2(
            x0: u32, x1: u32, y0: u32, y1: u32, z0: u32, z1: u32, ux: f32, uy: f32, uz: f32,
        ) -> f32 {
            use std::arch::x86_64::*;
            let h_v = _mm256_setr_epi32(
                (x0 ^ y0 ^ z0) as i32,
                (x1 ^ y0 ^ z0) as i32,
                (x0 ^ y1 ^ z0) as i32,
                (x1 ^ y1 ^ z0) as i32,
                (x0 ^ y0 ^ z1) as i32,
                (x1 ^ y0 ^ z1) as i32,
                (x0 ^ y1 ^ z1) as i32,
                (x1 ^ y1 ^ z1) as i32,
            );
            let s13 = _mm256_xor_si256(h_v, _mm256_srli_epi32::<13>(h_v));
            let mul = _mm256_mullo_epi32(s13, _mm256_set1_epi32(1274126177u32 as i32));
            let masked = _mm256_and_si256(
                _mm256_xor_si256(mul, _mm256_srli_epi32::<16>(mul)),
                _mm256_set1_epi32(0x00ff_ffff),
            );
            let vals = _mm256_mul_ps(
                _mm256_cvtepi32_ps(masked),
                _mm256_set1_ps(1.0 / 16777216.0),
            );
            let lo = _mm256_castps256_ps128(vals);
            let hi = _mm256_extractf128_ps::<1>(vals);
            let evens = _mm_shuffle_ps::<0x88>(lo, hi);
            let odds = _mm_shuffle_ps::<0xDD>(lo, hi);
            let rx = _mm_fmadd_ps(_mm_sub_ps(odds, evens), _mm_set1_ps(ux), evens);
            let mut r = [0.0_f32; 4];
            _mm_storeu_ps(r.as_mut_ptr(), rx);
            let ry0 = r[0] + (r[1] - r[0]) * uy;
            let ry1 = r[2] + (r[3] - r[2]) * uy;
            ry0 + (ry1 - ry0) * uz
        }
        if cpu_has_avx2_fma() {
            return unsafe { noise3_avx2(x0, x1, y0, y1, z0, z1, ux, uy, uz) };
        }
    }

    let n000 = hash31_u32(x0, y0, z0);
    let n100 = hash31_u32(x1, y0, z0);
    let n010 = hash31_u32(x0, y1, z0);
    let n110 = hash31_u32(x1, y1, z0);
    let n001 = hash31_u32(x0, y0, z1);
    let n101 = hash31_u32(x1, y0, z1);
    let n011 = hash31_u32(x0, y1, z1);
    let n111 = hash31_u32(x1, y1, z1);

    let rx0 = n000 + (n100 - n000) * ux;
    let rx1 = n010 + (n110 - n010) * ux;
    let rx2 = n001 + (n101 - n001) * ux;
    let rx3 = n011 + (n111 - n011) * ux;
    let ry0 = rx0 + (rx1 - rx0) * uy;
    let ry1 = rx2 + (rx3 - rx2) * uy;
    ry0 + (ry1 - ry0) * uz
}

#[inline]
pub fn fbm2(x: f32, y: f32) -> f32 {
    noise2(x, y) * 0.65 + noise2(x * 2.07 + 13.1, y * 2.07 - 7.3) * 0.35
}

#[inline]
pub fn fbm3(p: [f32; 3]) -> f32 {
    noise3(p) * 0.65 + noise3([p[0] * 2.13 + 7.1, p[1] * 2.13 - 3.7, p[2] * 2.13 + 11.4]) * 0.35
}

// ===========================================================================
// 3. Camera, LanternLight & RenderParams
// ===========================================================================

#[derive(Clone, Copy)]
pub struct CameraFrame {
    pub eye: [f32; 3],
    pub eye_r_xz: f32,
    pub fwd: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub tan_half_fov: f32,
    pub aspect: f32,
    pub w: usize,
    pub h: usize,
    pub ray_origin: [f32; 3],
    pub ray_dx: [f32; 3],
    pub ray_dy: [f32; 3],
}

impl CameraFrame {
    pub fn build(eye: [f32; 3], target: [f32; 3], fov_deg: f32, w: usize, h: usize) -> Self {
        let eye_r_xz = (eye[0] * eye[0] + eye[2] * eye[2]).sqrt();
        let fwd = norm3(sub3(target, eye));
        let world_up = if fwd[1].abs() > 0.999 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
        let right = norm3(cross3(fwd, world_up));
        let up = cross3(right, fwd);
        let tan_half_fov = (fov_deg.to_radians() * 0.5).tan();
        let aspect = (w as f32) / (h.max(1) as f32);
        let inv_w = 1.0 / (w.max(1) as f32);
        let inv_h = 1.0 / (h.max(1) as f32);
        let sx_span = aspect * tan_half_fov;
        let sy_span = tan_half_fov;
        let ray_dx = mul3(right, 2.0 * inv_w * sx_span);
        let ray_dy = mul3(up, -2.0 * inv_h * sy_span);
        let sx0 = (inv_w - 1.0) * sx_span;
        let sy0 = (1.0 - inv_h) * sy_span;
        let ray_origin = add3(fwd, add3(mul3(right, sx0), mul3(up, sy0)));
        Self {
            eye,
            eye_r_xz,
            fwd,
            right,
            up,
            tan_half_fov,
            aspect,
            w,
            h,
            ray_origin,
            ray_dx,
            ray_dy,
        }
    }

    #[inline]
    pub fn ray_dir(&self, ndc_x: f32, ndc_y: f32) -> [f32; 3] {
        let sx = ndc_x * self.aspect * self.tan_half_fov;
        let sy = ndc_y * self.tan_half_fov;
        norm3([
            self.fwd[0] + self.right[0] * sx + self.up[0] * sy,
            self.fwd[1] + self.right[1] * sx + self.up[1] * sy,
            self.fwd[2] + self.right[2] * sx + self.up[2] * sy,
        ])
    }

    #[inline]
    pub fn ray_dir_px(&self, px: usize, py: usize) -> [f32; 3] {
        let fx = px as f32;
        let fy = py as f32;
        norm3([
            self.ray_origin[0] + self.ray_dx[0] * fx + self.ray_dy[0] * fy,
            self.ray_origin[1] + self.ray_dx[1] * fx + self.ray_dy[1] * fy,
            self.ray_origin[2] + self.ray_dx[2] * fx + self.ray_dy[2] * fy,
        ])
    }

    #[inline]
    pub fn ray_dir_px_8x_soa(&self, pxs: &[f32; 8], pys: &[f32; 8]) -> ([f32; 8], [f32; 8], [f32; 8]) {
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2,fma")]
            unsafe fn ray_8x_avx2(
                ro: [f32; 3],
                dx: [f32; 3],
                dy: [f32; 3],
                pxs: &[f32; 8],
                pys: &[f32; 8],
            ) -> ([f32; 8], [f32; 8], [f32; 8]) {
                use std::arch::x86_64::*;
                let fx = _mm256_loadu_ps(pxs.as_ptr());
                let fy = _mm256_loadu_ps(pys.as_ptr());
                let vx = _mm256_fmadd_ps(_mm256_set1_ps(dy[0]), fy, _mm256_fmadd_ps(_mm256_set1_ps(dx[0]), fx, _mm256_set1_ps(ro[0])));
                let vy = _mm256_fmadd_ps(_mm256_set1_ps(dy[1]), fy, _mm256_fmadd_ps(_mm256_set1_ps(dx[1]), fx, _mm256_set1_ps(ro[1])));
                let vz = _mm256_fmadd_ps(_mm256_set1_ps(dy[2]), fy, _mm256_fmadd_ps(_mm256_set1_ps(dx[2]), fx, _mm256_set1_ps(ro[2])));
                let len2 = _mm256_fmadd_ps(vz, vz, _mm256_fmadd_ps(vy, vy, _mm256_mul_ps(vx, vx)));
                let inv_l = _mm256_div_ps(_mm256_set1_ps(1.0), _mm256_sqrt_ps(_mm256_max_ps(len2, _mm256_set1_ps(1e-12))));
                let mut ox = [0.0_f32; 8];
                let mut oy = [0.0_f32; 8];
                let mut oz = [0.0_f32; 8];
                _mm256_storeu_ps(ox.as_mut_ptr(), _mm256_mul_ps(vx, inv_l));
                _mm256_storeu_ps(oy.as_mut_ptr(), _mm256_mul_ps(vy, inv_l));
                _mm256_storeu_ps(oz.as_mut_ptr(), _mm256_mul_ps(vz, inv_l));
                (ox, oy, oz)
            }
            if cpu_has_avx2_fma() {
                // SAFETY: runtime check confirmed AVX2+FMA.
                return unsafe { ray_8x_avx2(self.ray_origin, self.ray_dx, self.ray_dy, pxs, pys) };
            }
        }
        let (mut ox, mut oy, mut oz) = ([0.0_f32; 8], [0.0_f32; 8], [0.0_f32; 8]);
        for i in 0..8 {
            let d = norm3([
                self.ray_origin[0] + self.ray_dx[0] * pxs[i] + self.ray_dy[0] * pys[i],
                self.ray_origin[1] + self.ray_dx[1] * pxs[i] + self.ray_dy[1] * pys[i],
                self.ray_origin[2] + self.ray_dx[2] * pxs[i] + self.ray_dy[2] * pys[i],
            ]);
            ox[i] = d[0];
            oy[i] = d[1];
            oz[i] = d[2];
        }
        (ox, oy, oz)
    }

    #[inline]
    pub fn frustum_planes(&self) -> [[f32; 4]; 6] {
        let x_tan = self.aspect * self.tan_half_fov;
        let y_tan = self.tan_half_fov;
        let n_near = self.fwd;
        let n_far = mul3(self.fwd, -1.0);
        let n_left = norm3(add3(mul3(self.fwd, x_tan), self.right));
        let n_right = norm3(sub3(mul3(self.fwd, x_tan), self.right));
        let n_bot = norm3(add3(mul3(self.fwd, y_tan), self.up));
        let n_top = norm3(sub3(mul3(self.fwd, y_tan), self.up));
        [
            [n_near[0], n_near[1], n_near[2], -dot3(n_near, self.eye) - NEAR_CLIP],
            [n_far[0], n_far[1], n_far[2], -dot3(n_far, self.eye) + FAR_VIEW_DIST],
            [n_left[0], n_left[1], n_left[2], -dot3(n_left, self.eye)],
            [n_right[0], n_right[1], n_right[2], -dot3(n_right, self.eye)],
            [n_bot[0], n_bot[1], n_bot[2], -dot3(n_bot, self.eye)],
            [n_top[0], n_top[1], n_top[2], -dot3(n_top, self.eye)],
        ]
    }

    #[inline]
    pub fn point_in_frustum(&self, p: [f32; 3], pad: f32) -> bool {
        let d = sub3(p, self.eye);
        let cz = dot3(d, self.fwd);
        if cz + pad < NEAR_CLIP || cz - pad > FAR_VIEW_DIST {
            return false;
        }
        let z_abs = cz.abs().max(NEAR_CLIP);
        let nx = dot3(d, self.right).abs();
        let ny = dot3(d, self.up).abs();
        nx <= z_abs * self.aspect * self.tan_half_fov + pad && ny <= z_abs * self.tan_half_fov + pad
    }
}

#[derive(Clone, Copy)]
pub struct LanternLight {
    pub pos: [f32; 3],
    pub radius: f32,
    pub col: [f32; 3],
    pub intensity: f32,
}

#[derive(Clone, Copy)]
pub struct RenderParams {
    pub mood_id: usize,
    pub sun_dir: [f32; 3],
    pub sun_col: [f32; 3],
    pub sky_zenith: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub sun_glow_col: [f32; 3],
    pub fog_col: [f32; 3],
    pub water_shallow: [f32; 3],
    pub water_deep: [f32; 3],
    pub star_intensity: f32,
    pub fog_density: f32,
    pub mist_shafts: f32,
    pub ecc: f32,
    pub focus: f32,
    pub inv_asinh_focus: f32,
    pub smin_scale: f32,
    pub focal_dist: f32,
    pub aperture_fstop: f32,
    pub dof_strength: f32,
    pub bloom_strength: f32,
    pub exposure: f32,
    pub time: f32,
    pub track_s_kart: f32,
    pub kart_pos: [f32; 3],
    pub harmony_pulse: f32,
    pub showcase_env: u8,
}

// ===========================================================================
// Explicit 8-Wide AVX2 + FMA SIMD Vector Kernels + Live Parity Benchmark
// ===========================================================================

/// Computes dot product `sum_i a[i] * b[i]` using dual 8-wide AVX2+FMA accumulators.
#[inline]
pub fn simd_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn dot_avx2(a: &[f32], b: &[f32], n: usize) -> f32 {
            use std::arch::x86_64::*;
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut i = 0usize;
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            while i + 16 <= n {
                let va0 = _mm256_loadu_ps(ap.add(i));
                let vb0 = _mm256_loadu_ps(bp.add(i));
                acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
                let va1 = _mm256_loadu_ps(ap.add(i + 8));
                let vb1 = _mm256_loadu_ps(bp.add(i + 8));
                acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
                i += 16;
            }
            if i + 8 <= n {
                let va0 = _mm256_loadu_ps(ap.add(i));
                let vb0 = _mm256_loadu_ps(bp.add(i));
                acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
                i += 8;
            }
            let sum256 = _mm256_add_ps(acc0, acc1);
            let hi128 = _mm256_extractf128_ps::<1>(sum256);
            let lo128 = _mm256_castps256_ps128(sum256);
            let s128 = _mm_add_ps(lo128, hi128);
            let shuf = _mm_movehdup_ps(s128);
            let s64 = _mm_add_ps(s128, shuf);
            let s32 = _mm_add_ss(s64, _mm_movehl_ps(s64, s64));
            let mut tot = _mm_cvtss_f32(s32);
            while i < n {
                tot += a[i] * b[i];
                i += 1;
            }
            tot
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_avx2(a, b, n) };
        }
    }
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut i = 0usize;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut tot = (s0 + s1) + (s2 + s3);
    while i < n {
        tot += a[i] * b[i];
        i += 1;
    }
    tot
}

/// Computes `dst[i] += alpha * src[i]` using 8-wide AVX2+FMA with runtime dispatch.
#[inline]
pub fn simd_axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
    let n = dst.len().min(src.len());
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn axpy_avx2(dst: &mut [f32], src: &[f32], alpha: f32, n: usize) {
            use std::arch::x86_64::*;
            let va = _mm256_set1_ps(alpha);
            let mut i = 0usize;
            let dp = dst.as_mut_ptr();
            let sp = src.as_ptr();
            while i + 16 <= n {
                let vd0 = _mm256_loadu_ps(dp.add(i));
                let vs0 = _mm256_loadu_ps(sp.add(i));
                _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(va, vs0, vd0));
                let vd1 = _mm256_loadu_ps(dp.add(i + 8));
                let vs1 = _mm256_loadu_ps(sp.add(i + 8));
                _mm256_storeu_ps(dp.add(i + 8), _mm256_fmadd_ps(va, vs1, vd1));
                i += 16;
            }
            if i + 8 <= n {
                let vd0 = _mm256_loadu_ps(dp.add(i));
                let vs0 = _mm256_loadu_ps(sp.add(i));
                _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(va, vs0, vd0));
                i += 8;
            }
            while i < n {
                dst[i] += alpha * src[i];
                i += 1;
            }
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { axpy_avx2(dst, src, alpha, n) };
            return;
        }
    }
    for i in 0..n {
        dst[i] += alpha * src[i];
    }
}

/// Computes `dst[i] = (1.0 - tau) * dst[i] + tau * src[i]` using 8-wide AVX2+FMA with runtime dispatch.
#[inline]
pub fn simd_lerp_inplace_f32(dst: &mut [f32], src: &[f32], tau: f32) {
    let n = dst.len().min(src.len());
    let omt = 1.0_f32 - tau;
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn lerp_avx2(dst: &mut [f32], src: &[f32], tau: f32, omt: f32, n: usize) {
            use std::arch::x86_64::*;
            let vt = _mm256_set1_ps(tau);
            let vomt = _mm256_set1_ps(omt);
            let mut i = 0usize;
            let dp = dst.as_mut_ptr();
            let sp = src.as_ptr();
            while i + 8 <= n {
                let vd = _mm256_loadu_ps(dp.add(i));
                let vs = _mm256_loadu_ps(sp.add(i));
                let out = _mm256_fmadd_ps(vt, vs, _mm256_mul_ps(vomt, vd));
                _mm256_storeu_ps(dp.add(i), out);
                i += 8;
            }
            while i < n {
                dst[i] = omt * dst[i] + tau * src[i];
                i += 1;
            }
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { lerp_avx2(dst, src, tau, omt, n) };
            return;
        }
    }
    for i in 0..n {
        dst[i] = omt * dst[i] + tau * src[i];
    }
}

#[inline(never)]
fn scalar_dot_ref(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s = 0.0_f32;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}

/// Benchmarks 8-wide AVX2+FMA `simd_dot_f32` against naive scalar dot over `len` floats x `iters`,
/// returning `(simd_gflops, scalar_gflops, speedup, max_abs_diff)`.
pub fn benchmark_simd_dot_vs_scalar(len: usize, iters: usize) -> (f64, f64, f64, f32) {
    let n = len.max(16);
    let its = iters.max(100);
    let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013 + 0.1).sin()).collect();
    let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017 + 0.3).cos()).collect();

    let t0 = std::time::Instant::now();
    let mut acc_simd = 0.0_f32;
    for _ in 0..its {
        acc_simd += std::hint::black_box(simd_dot_f32(
            std::hint::black_box(&a),
            std::hint::black_box(&b),
        ));
    }
    let dt_simd = t0.elapsed().as_secs_f64().max(1e-9);

    let t1 = std::time::Instant::now();
    let mut acc_scalar = 0.0_f32;
    for _ in 0..its {
        acc_scalar += std::hint::black_box(scalar_dot_ref(
            std::hint::black_box(&a),
            std::hint::black_box(&b),
        ));
    }
    let dt_scalar = t1.elapsed().as_secs_f64().max(1e-9);

    let flops = (n as f64) * 2.0 * (its as f64);
    let simd_gf = flops / (dt_simd * 1e9);
    let scalar_gf = flops / (dt_scalar * 1e9);
    let speedup = dt_scalar / dt_simd;
    let diff = ((acc_simd - acc_scalar) / (its as f32)).abs();
    (simd_gf, scalar_gf, speedup, diff)
}

#[cfg(test)]
mod simd_tests {
    use super::{scalar_dot_ref, simd_axpy_f32, simd_dot_f32, simd_lerp_inplace_f32};

    #[test]
    fn simd_kernels_match_scalar_across_tail_lengths() {
        for len in [0usize, 1, 7, 8, 15, 16, 17, 64, 256, 257] {
            let a: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.07) - 0.5).collect();
            let b: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.05) + 0.25).collect();
            let got = simd_dot_f32(&a, &b);
            let exp = scalar_dot_ref(&a, &b);
            let tol = 1e-4 + 1e-5 * exp.abs();
            assert!((got - exp).abs() <= tol, "dot mismatch len={}: {} vs {}", len, got, exp);

            let mut dst1 = a.clone();
            let mut dst1_ref = a.clone();
            simd_axpy_f32(&mut dst1, &b, 0.37);
            for i in 0..len {
                dst1_ref[i] += 0.37 * b[i];
                assert!((dst1[i] - dst1_ref[i]).abs() < 1e-5);
            }

            let mut dst2 = a.clone();
            let mut dst2_ref = a.clone();
            simd_lerp_inplace_f32(&mut dst2, &b, 0.22);
            for i in 0..len {
                dst2_ref[i] = 0.78 * dst2_ref[i] + 0.22 * b[i];
                assert!((dst2[i] - dst2_ref[i]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn avx2_noise2_and_noise3_match_scalar_hash() {
        use super::{fast_floor_i32, hash21_u32, hash31_u32, noise2, noise3};
        for &(x, y, z) in &[
            (-7.35_f32, -2.18_f32, 4.91_f32),
            (0.0, 0.0, 0.0),
            (13.72, -19.44, -0.63),
            (42.19, 8.81, 15.27),
        ] {
            let ix = fast_floor_i32(x);
            let iy = fast_floor_i32(y);
            let iz = fast_floor_i32(z);
            let fx = x - (ix as f32);
            let fy = y - (iy as f32);
            let fz = z - (iz as f32);
            let ux = fx * fx * (3.0 - 2.0 * fx);
            let uy = fy * fy * (3.0 - 2.0 * fy);
            let uz = fz * fz * (3.0 - 2.0 * fz);
            let x0 = (ix as u32).wrapping_mul(374761393);
            let x1 = (ix.wrapping_add(1) as u32).wrapping_mul(374761393);
            let y0 = (iy as u32).wrapping_mul(668265263);
            let y1 = (iy.wrapping_add(1) as u32).wrapping_mul(668265263);
            let z0 = (iz as u32).wrapping_mul(2147483647);
            let z1 = (iz.wrapping_add(1) as u32).wrapping_mul(2147483647);

            let a = hash21_u32(x0, y0);
            let b = hash21_u32(x1, y0);
            let c = hash21_u32(x0, y1);
            let d = hash21_u32(x1, y1);
            let exp2 = (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy;
            assert!((noise2(x, y) - exp2).abs() < 1e-6);

            let n000 = hash31_u32(x0, y0, z0);
            let n100 = hash31_u32(x1, y0, z0);
            let n010 = hash31_u32(x0, y1, z0);
            let n110 = hash31_u32(x1, y1, z0);
            let n001 = hash31_u32(x0, y0, z1);
            let n101 = hash31_u32(x1, y0, z1);
            let n011 = hash31_u32(x0, y1, z1);
            let n111 = hash31_u32(x1, y1, z1);
            let rx0 = n000 + (n100 - n000) * ux;
            let rx1 = n010 + (n110 - n010) * ux;
            let rx2 = n001 + (n101 - n001) * ux;
            let rx3 = n011 + (n111 - n011) * ux;
            let exp3 = (rx0 + (rx1 - rx0) * uy) + ((rx2 + (rx3 - rx2) * uy) - (rx0 + (rx1 - rx0) * uy)) * uz;
            assert!((noise3([x, y, z]) - exp3).abs() < 1e-6);
        }
    }

    #[test]
    fn runtime_avx2_fma_and_noise3_8x_parity() {
        use super::{cpu_has_avx2_fma, noise3, noise3_8x};
        let _has_avx2 = cpu_has_avx2_fma();
        let xs = [-3.2_f32, -1.1, 0.0, 0.45, 2.7, 8.15, 13.3, 27.9];
        let ys = [1.5_f32, -4.8, 0.0, 3.25, -2.1, 5.5, 9.75, -11.4];
        let zs = [0.2_f32, 2.9, 0.0, -6.3, 4.4, -1.75, 12.1, 18.6];
        let got = noise3_8x(&xs, &ys, &zs);
        for i in 0..8 {
            let exp = noise3([xs[i], ys[i], zs[i]]);
            assert!((got[i] - exp).abs() < 1e-5, "lane {i}: {} vs {}", got[i], exp);
        }
    }

    #[test]
    fn par_for_survives_worker_panic_without_deadlock() {
        let pool = super::ParallelPool::new(Some(2));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.par_for(4, 1, |start, end| {
                for i in start..end {
                    if i == 1 {
                        panic!("simulated worker panic");
                    }
                }
            });
        }));
        let ok = std::sync::atomic::AtomicUsize::new(0);
        pool.par_for(16, 1, |start, end| {
            for _ in start..end {
                ok.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        });
        assert_eq!(ok.load(std::sync::atomic::Ordering::Relaxed), 16);
    }
}
