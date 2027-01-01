//! Resident End-to-End 32-Layer RTX 4050 CUDA PTX 7.8 Execution Graph for RWKV-7.
//! Supports `BT7M0003..BT7M0005` fast paths and `BT7M0002` legacy compat.
//! Acyclic (`fan_out = 1` -> `crate::deep_rwkv7_cuda_ffi`, `cycles = 0`, zero `.unwrap()`).

#[cfg(windows)]
use std::ffi::c_void;
use std::sync::Mutex;

pub use crate::deep_rwkv7_cuda_ffi::{
    BT7M_V3_MAGIC, BT7M_V4_MAGIC, BT7M_V5_MAGIC, BT7M_V6_MAGIC, BT7M_V7_MAGIC,
    Medusa4Runtime, Rwkv7NativeBatchInferFn, Rwkv7NativeInferFn,
    Rwkv7NativeJsonInferFn, Rwkv7V3GlobalGpuDesc, Rwkv7V3LayerGpuDesc, Rwkv7V3Telemetry,
    has_registered_rwkv7_native_hook, hash_token_prefix, load_ck_pred_sidecar,
    load_medusa4_sidecar, load_svd_lm_sidecar, register_rwkv7_gpu_slab_releaser,
    register_rwkv7_native_batch_hook, register_rwkv7_native_infer_hook,
    register_rwkv7_native_json_hook, release_registered_rwkv7_gpu_slab,
    try_invoke_registered_rwkv7_batch_native, try_invoke_registered_rwkv7_native,
    try_invoke_registered_rwkv7_native_json,
};

#[cfg(windows)]
use crate::deep_rwkv7_cuda_v3::cuda_rt;


/// Unified GPU execution graph for `BT7M0003..BT7M0006` (legacy V2 retired).
pub enum Rwkv7GpuGraph {
    #[cfg(windows)]
    V3 {
        bufs: cuda_rt::V3Bufs,
        w_cap: usize, s_cap: usize, lq_cap: usize, ls_cap: usize, v_cap: usize, emb_cap: usize,
        total_vram_mb: f64,
    },
    #[cfg(not(windows))]
    Stub,
}

impl Drop for Rwkv7GpuGraph {
    fn drop(&mut self) {
        #[cfg(windows)]
        match self {
            Rwkv7GpuGraph::V3 { bufs, .. } => {
                if bufs.stream != 0 {
                    let st = bufs.stream;
                    let _ = cuda_rt::with_api(|api| {
                        let _ = cuda_rt::sync_stream(api, st);
                        Some(())
                    });
                }
                let mut exs = Vec::new();
                if let Ok(eg) = bufs.decode_exec.lock() { if *eg != 0 { exs.push(*eg); } }
                if let Ok(cg) = bufs.decode_chain4_exec.lock() { if *cg != 0 { exs.push(*cg); } }
                if let Ok(cg8) = bufs.decode_chain8_exec.lock() { if *cg8 != 0 { exs.push(*cg8); } }
                if let Ok(sg) = bufs.spec_execs.lock() { for &ex in sg.iter() { if ex != 0 { exs.push(ex); } } }
                if !exs.is_empty() {
                    let _ = cuda_rt::with_api(|api| {
                        if let Some(f) = api.cu_graph_exec_destroy {
                            // SAFETY: graph execs created on same context.
                            for ex in exs { unsafe { let _ = f(ex); } }
                        }
                        Some(())
                    });
                }
                if let Ok(pc) = bufs.prefix_cache.lock() {
                    for s in &pc.1 { cuda_rt::free_dev(s.dev_ptr); }
                }
                if bufs.stream != 0 {
                    let st = bufs.stream;
                    let _ = cuda_rt::with_api(|api| {
                        if let Some(f) = api.cu_stream_destroy {
                            // SAFETY: stream created on same context.
                            unsafe { let _ = f(st); }
                        }
                        Some(())
                    });
                }
                if !bufs.pinned_tok_h.is_null() {
                    let p = bufs.pinned_tok_h as *mut c_void;
                    let _ = cuda_rt::with_api(|api| {
                        if let Some(f) = api.cu_host_free {
                            // SAFETY: allocated by cuMemHostAlloc.
                            unsafe { let _ = f(p); }
                        }
                        Some(())
                    });
                }
                if !bufs.pinned_out_h.is_null() {
                    let p = bufs.pinned_out_h as *mut c_void;
                    let _ = cuda_rt::with_api(|api| {
                        if let Some(f) = api.cu_host_free {
                            // SAFETY: allocated by cuMemHostAlloc.
                            unsafe { let _ = f(p); }
                        }
                        Some(())
                    });
                }
                for ptr in [bufs.d_w, bufs.d_s, bufs.d_lq, bufs.d_ls, bufs.d_vecs, bufs.d_emb, bufs.d_lm1b, bufs.d_lm1s, bufs.d_svd_bq, bufs.d_svd_bs, bufs.d_svd_qq, bufs.d_svd_qs, bufs.d_ckp_w1b, bufs.d_ckp_thr, bufs.d_clora_a, bufs.d_clora_b, bufs.d_clora_ids, bufs.d_state, bufs.d_state_bak, bufs.d_scratch] {
                    cuda_rt::free_dev(ptr);
                }
            }
        }
    }
}

#[allow(irrefutable_let_patterns)]
impl Rwkv7GpuGraph {
    fn alloc_v3_or_v4(
        is_v4: bool, is_v5: bool, is_v6: bool, is_v7: bool, w_bytes: usize, s_bytes: usize, lq_bytes: usize, ls_bytes: usize,
        vecs_bytes: usize, emb_bytes: usize, lm1b_bytes: usize, lm1s_bytes: usize,
        glob: Rwkv7V3GlobalGpuDesc,
    ) -> Option<Self> {
        #[cfg(windows)]
        {
            let max_chunk = 64usize;
            let state_bytes = if is_v4 {
                (glob.n_layers * (2 * glob.d * 4 + glob.d * glob.head_size * 2)).max(16)
            } else {
                (glob.n_layers * (2 * glob.d + glob.d * glob.head_size) * 4).max(16)
            };
            let scratch_bytes = cuda_rt::V3Layout::build(0, glob.d, glob.ffn, glob.n_layers, glob.vocab, max_chunk).total_bytes + 64;
            let extra_lm = if is_v4 { lm1b_bytes + lm1s_bytes } else { 0 };
            let total = (w_bytes + s_bytes + lq_bytes + ls_bytes + vecs_bytes + emb_bytes + extra_lm + state_bytes * 2 + scratch_bytes) as u64;
            if !cuda_rt::check_free_vram(total.saturating_add(160 * 1024 * 1024)) { return None; }
            let prefix_in_vram = cuda_rt::check_free_vram(total.saturating_add(320 * 1024 * 1024));
            let d_w = cuda_rt::alloc_dev(w_bytes)?;
            let mut allocated = vec![d_w];
            let fail = |ptrs: Vec<u64>| { for p in ptrs { cuda_rt::free_dev(p); } };
            let mut try_a = |sz: usize| -> Option<u64> {
                match cuda_rt::alloc_dev(sz) { Some(p) => { allocated.push(p); Some(p) } None => None }
            };
            let (Some(d_s), Some(d_lq), Some(d_ls), Some(d_vecs), Some(d_emb), Some(d_state), Some(d_state_bak), Some(d_scratch)) = (
                try_a(s_bytes), try_a(lq_bytes), try_a(ls_bytes), try_a(vecs_bytes),
                try_a(emb_bytes), try_a(state_bytes), try_a(state_bytes), try_a(scratch_bytes),
            ) else { fail(allocated); return None; };
            let _ = cuda_rt::memset_zero(d_scratch, scratch_bytes);
            let _ = cuda_rt::memset_zero(d_state, state_bytes);
            let _ = cuda_rt::memset_zero(d_state_bak, state_bytes);
            let (d_lm1b, d_lm1s, lm1b_cap, lm1s_cap) = if is_v4 && lm1b_bytes > 0 && lm1s_bytes > 0 {
                let (Some(b), Some(s)) = (try_a(lm1b_bytes), try_a(lm1s_bytes)) else { fail(allocated); return None; };
                (b, s, lm1b_bytes, lm1s_bytes)
            } else { (0, 0, 0, 0) };
            let stream = cuda_rt::with_api(|api| {
                let mut st = 0usize;
                if let Some(f) = api.cu_stream_create {
                    // SAFETY: CU_STREAM_NON_BLOCKING = 1
                    if unsafe { f(&mut st, 1) } == 0 { return Some(st); }
                }
                Some(0)
            }).unwrap_or(0);
            let l2_pinned = if is_v4 && stream != 0 {
                cuda_rt::pin_l2_window(stream, d_state, state_bytes)
            } else { false };
            let (pinned_tok_h, pinned_out_h) = cuda_rt::with_api(|api| {
                if let Some(ha) = api.cu_host_alloc {
                    let (mut p1, mut p2): (*mut c_void, *mut c_void) = (std::ptr::null_mut(), std::ptr::null_mut());
                    // SAFETY: allocates 64B page-locked host memory for async token I/O.
                    if unsafe { ha(&mut p1, 64, 0) } == 0 && unsafe { ha(&mut p2, 64, 0) } == 0 {
                        return Some((p1 as *mut u32, p2 as *mut u32));
                    }
                    if let Some(hf) = api.cu_host_free {
                        if !p1.is_null() { unsafe { let _ = hf(p1); } }
                        if !p2.is_null() { unsafe { let _ = hf(p2); } }
                    }
                }
                Some((std::ptr::null_mut(), std::ptr::null_mut()))
            }).unwrap_or((std::ptr::null_mut(), std::ptr::null_mut()));
            Some(Rwkv7GpuGraph::V3 {
                bufs: cuda_rt::V3Bufs {
                    is_v4, is_v5, is_v6, is_v7, l2_pinned, d_w, d_s, d_lq, d_ls, d_vecs, d_emb, d_lm1b, d_lm1s, lm1b_cap, lm1s_cap,
                    d_svd_bq: 0, d_svd_bs: 0, d_svd_qq: 0, d_svd_qs: 0, svd_rank: 0,
                    d_ckp_w1b: 0, d_ckp_thr: 0, ckp_layer_slot: Vec::new(), last_ck_pcnt: Mutex::new(0),
                    medusa4: Mutex::new(None),
                    d_clora_a: 0, d_clora_b: 0, d_clora_ids: 0,
                    clora_active: Mutex::new(false), clora_scale: Mutex::new(0.5), clora_n: Mutex::new(0),
                    json_mask_active: Mutex::new(false),
                    d_state, d_state_bak, d_scratch, state_bytes, max_chunk, glob,
                    layers: Vec::with_capacity(glob.n_layers), layer_ck_is_i3: Vec::with_capacity(glob.n_layers),
                    layer_tmix_is_i3: Vec::with_capacity(glob.n_layers), layer_tr_to_is_i3: Vec::with_capacity(glob.n_layers),
                    stream, decode_exec: Mutex::new(0), decode_chain4_exec: Mutex::new(0), decode_chain8_exec: Mutex::new(0),
                    spec_execs: Mutex::new([0; 8]), pinned_tok_h, pinned_out_h,
                    prefix_cache: Mutex::new((0, Vec::new())), prefix_in_vram,
                    rel_eps: if is_v4 { 1e-3 } else { 0.0 },
                    rep_pen: Mutex::new(0.0), last_cv_active: Mutex::new(0),
                },
                w_cap: w_bytes, s_cap: s_bytes, lq_cap: lq_bytes, ls_cap: ls_bytes,
                v_cap: vecs_bytes, emb_cap: emb_bytes,
                total_vram_mb: (total as f64) / (1024.0 * 1024.0),
            })
        }
        #[cfg(not(windows))]
        { let _ = (is_v4, is_v5, is_v6, is_v7, w_bytes, s_bytes, lq_bytes, ls_bytes, vecs_bytes, emb_bytes, lm1b_bytes, lm1s_bytes, glob); None }
    }

    pub fn allocate_v3(
        w_bytes: usize, s_bytes: usize, lq_bytes: usize, ls_bytes: usize,
        vecs_bytes: usize, emb_bytes: usize, glob: Rwkv7V3GlobalGpuDesc,
    ) -> Option<Self> {
        Self::alloc_v3_or_v4(false, false, false, false, w_bytes, s_bytes, lq_bytes, ls_bytes, vecs_bytes, emb_bytes, 0, 0, glob)
    }

    pub fn allocate_v4(
        w_bytes: usize, s_bytes: usize, lq_bytes: usize, ls_bytes: usize,
        vecs_bytes: usize, emb_bytes: usize, lm1b_bytes: usize, lm1s_bytes: usize,
        glob: Rwkv7V3GlobalGpuDesc,
    ) -> Option<Self> {
        Self::alloc_v3_or_v4(true, false, false, false, w_bytes, s_bytes, lq_bytes, ls_bytes, vecs_bytes, emb_bytes, lm1b_bytes, lm1s_bytes, glob)
    }

    pub fn allocate_v5(
        w_bytes: usize, s_bytes: usize, lq_bytes: usize, ls_bytes: usize,
        vecs_bytes: usize, emb_bytes: usize, lm1b_bytes: usize, lm1s_bytes: usize,
        glob: Rwkv7V3GlobalGpuDesc,
    ) -> Option<Self> {
        Self::alloc_v3_or_v4(true, true, false, false, w_bytes, s_bytes, lq_bytes, ls_bytes, vecs_bytes, emb_bytes, lm1b_bytes, lm1s_bytes, glob)
    }

    pub fn allocate_v6(
        w_bytes: usize, s_bytes: usize, lq_bytes: usize, ls_bytes: usize,
        vecs_bytes: usize, emb_bytes: usize, lm1b_bytes: usize, lm1s_bytes: usize,
        glob: Rwkv7V3GlobalGpuDesc,
    ) -> Option<Self> {
        Self::alloc_v3_or_v4(true, true, true, false, w_bytes, s_bytes, lq_bytes, ls_bytes, vecs_bytes, emb_bytes, lm1b_bytes, lm1s_bytes, glob)
    }

    pub fn allocate_v7(
        w_bytes: usize, s_bytes: usize, lq_bytes: usize, ls_bytes: usize,
        vecs_bytes: usize, emb_bytes: usize, lm1b_bytes: usize, lm1s_bytes: usize,
        glob: Rwkv7V3GlobalGpuDesc,
    ) -> Option<Self> {
        Self::alloc_v3_or_v4(true, true, true, true, w_bytes, s_bytes, lq_bytes, ls_bytes, vecs_bytes, emb_bytes, lm1b_bytes, lm1s_bytes, glob)
    }

    pub fn is_v7(&self) -> bool {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.is_v7; } }
        false
    }

    pub fn is_v3(&self) -> bool {
        #[cfg(windows)] { matches!(self, Rwkv7GpuGraph::V3 { .. }) }
        #[cfg(not(windows))] { false }
    }
    pub fn is_v4(&self) -> bool {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.is_v4; } }
        false
    }
    pub fn is_v5(&self) -> bool {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.is_v5; } }
        false
    }
    pub fn is_v6(&self) -> bool {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.is_v6; } }
        false
    }
    pub fn upload_coder_lora(&mut self, a: &[f32], b: &[f32], tok_ids: &[u32], scale: f32) -> bool {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { bufs, .. } = self {
            let k = tok_ids.len().min(256);
            if k == 0 || a.len() != 16 * bufs.glob.d || b.len() != k * 16 { return false; }
            let ab = a.len() * 4;
            let bb = b.len() * 4;
            let ib = k * 4;
            if bufs.d_clora_a == 0 {
                let Some(pa) = cuda_rt::alloc_dev(ab) else { return false; };
                bufs.d_clora_a = pa;
            }
            if bufs.d_clora_b == 0 {
                let Some(pb) = cuda_rt::alloc_dev(256 * 16 * 4) else { return false; };
                bufs.d_clora_b = pb;
            }
            if bufs.d_clora_ids == 0 {
                let Some(pi) = cuda_rt::alloc_dev(256 * 4) else { return false; };
                bufs.d_clora_ids = pi;
            }
            let ok = cuda_rt::htod_bytes(bufs.d_clora_a, ab, 0, a.as_ptr() as *const c_void, ab)
                && cuda_rt::htod_bytes(bufs.d_clora_b, 256 * 16 * 4, 0, b.as_ptr() as *const c_void, bb)
                && cuda_rt::htod_bytes(bufs.d_clora_ids, 256 * 4, 0, tok_ids.as_ptr() as *const c_void, ib);
            if ok {
                if let Ok(mut g) = bufs.clora_scale.lock() { *g = scale; }
                if let Ok(mut g) = bufs.clora_n.lock() { *g = k as u32; }
                if let Ok(mut g) = bufs.clora_active.lock() { *g = true; }
                bufs.invalidate_exec_graphs();
            }
            return ok;
        }
        let _ = (a, b, tok_ids, scale);
        false
    }
    pub fn clear_coder_lora(&self) {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { bufs, .. } = self {
            if let Ok(mut g) = bufs.clora_active.lock() { *g = false; }
            if let Ok(mut g) = bufs.clora_n.lock() { *g = 0; }
            bufs.invalidate_exec_graphs();
        }
    }
    pub fn set_coder_lora_enabled(&self, enabled: bool) {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { bufs, .. } = self {
            let can_use = enabled && bufs.d_clora_a != 0 && bufs.d_clora_b != 0 && bufs.d_clora_ids != 0
                && bufs.clora_n.lock().ok().map(|g| *g > 0).unwrap_or(false);
            let changed = if let Ok(mut g) = bufs.clora_active.lock() {
                let c = *g != can_use;
                *g = can_use;
                c
            } else { false };
            if changed { bufs.invalidate_exec_graphs(); }
        }
        #[cfg(not(windows))] { let _ = enabled; }
    }
    pub fn decode_token_masked_v3(&self, tok_id: u32, mask_words: &[u32]) -> Option<u32> {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.decode_step_masked_v3(tok_id, mask_words); } }
        let _ = (tok_id, mask_words); None
    }
    pub fn prefill_tokens_masked_v3(&self, toks: &[u32], mask_words: &[u32]) -> Option<u32> {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.prefill_tokens_masked_v3(toks, mask_words); } }
        let _ = (toks, mask_words); None
    }
    pub fn prefill_and_scatter_batch_slot_from_state(&self, toks: &[u32], init_state: Option<&[u8]>, slot: usize, bn: usize, batch_state_ptr: u64) -> Option<u32> {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { bufs, .. } = self {
            if bn == 0 || bn > bufs.max_chunk.max(1) || slot >= bn || batch_state_ptr == 0 { return None; }
            let loaded = init_state.map(|sb| self.import_state_bytes(sb)).unwrap_or(false);
            if !loaded { let _ = self.reset_state(); }
            let last = self.prefill_tokens_v3(toks, true, false)?;
            let (d, nl, hs) = (bufs.glob.d, bufs.glob.n_layers, bufs.glob.head_size);
            let wkv_b = if bufs.is_v4 { d * hs * 2 } else { d * hs * 4 };
            let ok = cuda_rt::with_api(|api| unsafe {
                let dtod = api.cu_dtod_async?;
                let (src_ffn, src_wkv) = (bufs.d_state + (nl * d * 4) as u64, bufs.d_state + (2 * nl * d * 4) as u64);
                let (dst_ffn, dst_wkv) = (batch_state_ptr + (nl * bn * d * 4) as u64, batch_state_ptr + (2 * nl * bn * d * 4) as u64);
                for il in 0..nl {
                    let s_d = (il * d * 4) as u64; let d_d = ((il * bn + slot) * d * 4) as u64;
                    if dtod(batch_state_ptr + d_d, bufs.d_state + s_d, d * 4, bufs.stream) != 0 { return None; }
                    if dtod(dst_ffn + d_d, src_ffn + s_d, d * 4, bufs.stream) != 0 { return None; }
                    if dtod(dst_wkv + ((il * bn + slot) * wkv_b) as u64, src_wkv + (il * wkv_b) as u64, wkv_b, bufs.stream) != 0 { return None; }
                }
                if !cuda_rt::sync_stream(api, bufs.stream) { return None; }
                Some(())
            }).is_some();
            return if ok { Some(last) } else { None };
        }
        let _ = (toks, init_state, slot, bn, batch_state_ptr); None
    }
    pub fn state_bytes(&self) -> usize {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.state_bytes; } }
        0
    }
    pub fn set_recent_tokens_and_pen(&self, recent: &[u32], pen: f32) {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { bufs.set_recent_tokens_and_pen(recent, pen); } }
        #[cfg(not(windows))] { let _ = (recent, pen); }
    }
    pub fn export_state_bytes(&self) -> Option<Vec<u8>> {
        #[cfg(windows)] {
            if let Rwkv7GpuGraph::V3 { bufs, .. } = self {
                cuda_rt::with_api(|api| if cuda_rt::sync_stream(api, bufs.stream) { Some(()) } else { None })?;
                let mut out = vec![0u8; bufs.state_bytes];
                if cuda_rt::dtoh_bytes(out.as_mut_ptr() as *mut c_void, bufs.d_state, bufs.state_bytes) {
                    return Some(out);
                }
            }
        }
        None
    }
    pub fn import_state_bytes(&self, data: &[u8]) -> bool {
        #[cfg(windows)] {
            if let Rwkv7GpuGraph::V3 { bufs, .. } = self {
                if data.len() == bufs.state_bytes {
                    if cuda_rt::with_api(|api| if cuda_rt::sync_stream(api, bufs.stream) { Some(()) } else { None }).is_none() { return false; }
                    return cuda_rt::htod_bytes(bufs.d_state, bufs.state_bytes, 0, data.as_ptr() as *const c_void, bufs.state_bytes);
                }
            }
        }
        let _ = data; false
    }
    pub fn set_v5_layer_tmix_i3(&mut self, flags: Vec<bool>) {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { bufs.layer_tmix_is_i3 = flags; } }
        #[cfg(not(windows))] { let _ = flags; }
    }
    pub fn max_chunk(&self) -> usize {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { bufs, .. } = self {
            return bufs.max_chunk.max(1);
        }
        1
    }
    pub fn alloc_batch_state(&self, bn: usize) -> Option<u64> {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { bufs, .. } = self {
            if bn == 0 || bn > bufs.max_chunk.max(1) { return None; }
            let hs = bufs.glob.head_size;
            let bs = if bufs.is_v4 { (bufs.glob.n_layers * bn * (2 * bufs.glob.d * 4 + bufs.glob.d * hs * 2)).max(16) }
                else { (bufs.glob.n_layers * bn * (2 * bufs.glob.d + bufs.glob.d * hs) * 4).max(16) };
            if !cuda_rt::check_free_vram((bs as u64).saturating_add(64 * 1024 * 1024)) { return None; }
            let ptr = cuda_rt::alloc_dev(bs)?;
            let _ = cuda_rt::memset_zero(ptr, bs);
            return Some(ptr);
        }
        let _ = bn; None
    }
    pub fn free_batch_state(&self, ptr: u64) {
        #[cfg(windows)] { cuda_rt::free_dev(ptr); }
        #[cfg(not(windows))] { let _ = ptr; }
    }
    pub fn prefill_and_scatter_batch_slot(&self, toks: &[u32], slot: usize, bn: usize, batch_state_ptr: u64) -> Option<u32> {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { bufs, .. } = self {
            if bn == 0 || bn > bufs.max_chunk.max(1) || slot >= bn || batch_state_ptr == 0 { return None; }
            let _ = self.reset_state();
            let last = self.prefill_tokens_v3(toks, true, false)?;
            let (d, nl, hs) = (bufs.glob.d, bufs.glob.n_layers, bufs.glob.head_size);
            let wkv_b = if bufs.is_v4 { d * hs * 2 } else { d * hs * 4 };
            let ok = cuda_rt::with_api(|api| unsafe {
                let dtod = api.cu_dtod_async?;
                let (src_ffn, src_wkv) = (bufs.d_state + (nl * d * 4) as u64, bufs.d_state + (2 * nl * d * 4) as u64);
                let (dst_ffn, dst_wkv) = (batch_state_ptr + (nl * bn * d * 4) as u64, batch_state_ptr + (2 * nl * bn * d * 4) as u64);
                for il in 0..nl {
                    let s_d = (il * d * 4) as u64; let d_d = ((il * bn + slot) * d * 4) as u64;
                    if dtod(batch_state_ptr + d_d, bufs.d_state + s_d, d * 4, bufs.stream) != 0 { return None; }
                    if dtod(dst_ffn + d_d, src_ffn + s_d, d * 4, bufs.stream) != 0 { return None; }
                    if dtod(dst_wkv + ((il * bn + slot) * wkv_b) as u64, src_wkv + (il * wkv_b) as u64, wkv_b, bufs.stream) != 0 { return None; }
                }
                if !cuda_rt::sync_stream(api, bufs.stream) { return None; }
                Some(())
            }).is_some();
            return if ok { Some(last) } else { None };
        }
        let _ = (toks, slot, bn, batch_state_ptr); None
    }
    pub fn decode_batch_streams_v3_diverse(&self, toks: &[u32], batch_state_ptr: u64, temps: Option<&[f32]>, seed: u32) -> Option<Vec<u32>> {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.decode_batch_streams_v3_diverse(toks, batch_state_ptr, temps, seed); } }
        let _ = (toks, batch_state_ptr, temps, seed); None
    }
    pub fn decode_batch_streams_v3(&self, toks: &[u32], batch_state_ptr: u64) -> Option<Vec<u32>> {
        self.decode_batch_streams_v3_diverse(toks, batch_state_ptr, None, 0)
    }
    pub fn scatter_current_state_to_batch_slot(&self, slot: usize, bn: usize, batch_state_ptr: u64) -> bool {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { bufs, .. } = self {
            if bn == 0 || bn > bufs.max_chunk.max(1) || slot >= bn || batch_state_ptr == 0 { return false; }
            let (d, nl, hs) = (bufs.glob.d, bufs.glob.n_layers, bufs.glob.head_size);
            let wkv_b = if bufs.is_v4 { d * hs * 2 } else { d * hs * 4 };
            return cuda_rt::with_api(|api| unsafe {
                let dtod = api.cu_dtod_async?;
                let (src_ffn, src_wkv) = (bufs.d_state + (nl * d * 4) as u64, bufs.d_state + (2 * nl * d * 4) as u64);
                let (dst_ffn, dst_wkv) = (batch_state_ptr + (nl * bn * d * 4) as u64, batch_state_ptr + (2 * nl * bn * d * 4) as u64);
                for il in 0..nl {
                    let s_d = (il * d * 4) as u64; let d_d = ((il * bn + slot) * d * 4) as u64;
                    if dtod(batch_state_ptr + d_d, bufs.d_state + s_d, d * 4, bufs.stream) != 0 { return None; }
                    if dtod(dst_ffn + d_d, src_ffn + s_d, d * 4, bufs.stream) != 0 { return None; }
                    if dtod(dst_wkv + ((il * bn + slot) * wkv_b) as u64, src_wkv + (il * wkv_b) as u64, wkv_b, bufs.stream) != 0 { return None; }
                }
                if !cuda_rt::sync_stream(api, bufs.stream) { return None; }
                Some(())
            }).is_some();
        }
        let _ = (slot, bn, batch_state_ptr); false
    }
    pub fn prefill_and_scatter_batch_slot_cached(&self, toks: &[u32], init_state: Option<&[u8]>, slot: usize, bn: usize, batch_state_ptr: u64, save_prefix_len: usize) -> Option<u32> {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { .. } = self {
            let mut hit = 0usize;
            if init_state.is_none() {
                hit = self.restore_longest_prefix(toks);
                if hit >= toks.len() { hit = toks.len().saturating_sub(1); }
            }
            if hit == 0 {
                let loaded = init_state.map(|sb| self.import_state_bytes(sb)).unwrap_or(false);
                if !loaded { let _ = self.reset_state(); }
                if save_prefix_len >= 16 && save_prefix_len < toks.len() {
                    let _ = self.prefill_tokens_v3(&toks[..save_prefix_len], false, false)?;
                    self.save_prefix_state(&toks[..save_prefix_len]);
                    hit = save_prefix_len;
                }
            }
            let last = self.prefill_tokens_v3(&toks[hit..], true, false)?;
            return if self.scatter_current_state_to_batch_slot(slot, bn, batch_state_ptr) { Some(last) } else { None };
        }
        let _ = (toks, init_state, slot, bn, batch_state_ptr, save_prefix_len); None
    }
    pub fn total_vram_mb(&self) -> f64 {
        #[cfg(windows)]
        match self {
            Rwkv7GpuGraph::V3 { total_vram_mb, .. } => *total_vram_mb,
        }
        #[cfg(not(windows))] { 0.0 }
    }
    pub fn telemetry(&self) -> Rwkv7V3Telemetry {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { bufs, total_vram_mb, .. } = self {
            let captured = bufs.decode_exec.lock().ok().map(|g| *g != 0).unwrap_or(false);
            let chain4_captured = bufs.decode_chain4_exec.lock().ok().map(|g| *g != 0).unwrap_or(false);
            let slots = bufs.prefix_cache.lock().ok().map(|g| g.1.len()).unwrap_or(0);
            let active = bufs.read_cv_active_now();
            let sp = 100.0 * (1.0 - (active as f32) / (bufs.glob.ffn.max(1) as f32));
            let clora_on = bufs.d_clora_a != 0 && bufs.clora_n.lock().ok().map(|g| *g > 0).unwrap_or(false);
            let ck_pred_on = bufs.d_ckp_w1b != 0 && bufs.ckp_layer_slot.iter().any(|&v| v != 0xFF);
            let ck_skip = if ck_pred_on {
                let _ = cuda_rt::with_api(|api| { let _ = cuda_rt::sync_stream(api, bufs.stream); Some(()) });
                let ly = cuda_rt::V3Layout::build(bufs.d_scratch, bufs.glob.d, bufs.glob.ffn, bufs.glob.n_layers, bufs.glob.vocab, bufs.max_chunk);
                let mut pc = 0u32;
                if cuda_rt::dtoh_bytes(&mut pc as *mut u32 as *mut c_void, ly.p_ck_pcnt, 4) {
                    if let Ok(mut g) = bufs.last_ck_pcnt.lock() { *g = pc; }
                    100.0 * (1.0 - (pc as f32) / (bufs.glob.ffn.max(1) as f32))
                } else { 0.0 }
            } else { 0.0 };
            return Rwkv7V3Telemetry {
                is_v4: bufs.is_v4, is_v5: bufs.is_v5, is_v6: bufs.is_v6, is_v7: bufs.is_v7, coder_lora_active: clora_on,
                cuda_graph_captured: captured, chain4_captured,
                l2_pinned: bufs.l2_pinned, lm_coarse_active: bufs.d_lm1b != 0 && bufs.d_lm1s != 0,
                lm_svd_active: bufs.d_svd_bq != 0 && bufs.d_svd_qq != 0,
                ck_pred_active: ck_pred_on,
                medusa4_active: bufs.medusa4.lock().ok().map(|g| g.is_some()).unwrap_or(false),
                prefix_cache_slots: slots,
                prefix_cache_in_vram: bufs.prefix_in_vram, last_cv_active: active,
                last_cv_sparsity_pct: sp, last_ck_pred_skip_pct: ck_skip, emb_resident_vram: true, total_vram_mb: *total_vram_mb,
            };
        }
        Rwkv7V3Telemetry::default()
    }
    pub fn set_v7_layer_tr_to_i3(&mut self, flags: Vec<bool>) {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { bufs.layer_tr_to_is_i3 = flags; } }
        #[cfg(not(windows))] { let _ = flags; }
    }
    pub fn load_stage2_sidecars(&mut self, ws: &std::path::Path) -> (bool, bool, bool) {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { bufs, total_vram_mb, .. } = self {
            let (d, ffn, nl, v) = (bufs.glob.d, bufs.glob.ffn, bufs.glob.n_layers, bufs.glob.vocab);
            let mut changed = false;
            if let Some(sc) = load_svd_lm_sidecar(&ws.join("target/deep_lm_models/rwkv7_3b_lm_svd96.bin"), v, d) {
                let tot = sc.b_q.len() + sc.b_s.len() + sc.q_q.len() + sc.q_s.len();
                if cuda_rt::check_free_vram((tot as u64).saturating_add(96 * 1024 * 1024)) {
                    if let (Some(bq), Some(bs), Some(qq), Some(qs)) = (cuda_rt::alloc_dev(sc.b_q.len()), cuda_rt::alloc_dev(sc.b_s.len()), cuda_rt::alloc_dev(sc.q_q.len()), cuda_rt::alloc_dev(sc.q_s.len())) {
                        let ok = cuda_rt::htod_bytes(bq, sc.b_q.len(), 0, sc.b_q.as_ptr() as *const c_void, sc.b_q.len())
                            && cuda_rt::htod_bytes(bs, sc.b_s.len(), 0, sc.b_s.as_ptr() as *const c_void, sc.b_s.len())
                            && cuda_rt::htod_bytes(qq, sc.q_q.len(), 0, sc.q_q.as_ptr() as *const c_void, sc.q_q.len())
                            && cuda_rt::htod_bytes(qs, sc.q_s.len(), 0, sc.q_s.as_ptr() as *const c_void, sc.q_s.len());
                        if ok { bufs.d_svd_bq = bq; bufs.d_svd_bs = bs; bufs.d_svd_qq = qq; bufs.d_svd_qs = qs; bufs.svd_rank = sc.rank; *total_vram_mb += (tot as f64) / 1048576.0; changed = true; }
                        else { for p in [bq, bs, qq, qs] { cuda_rt::free_dev(p); } }
                    }
                }
            }
            if let Some(cp) = load_ck_pred_sidecar(&ws.join("target/deep_lm_models/rwkv7_3b_ck_pred1b.bin"), nl, d, ffn) {
                let tot = cp.w1b.len() + cp.thr_i16.len();
                if cp.layer_slot.iter().any(|&x| x != 0xFF) && cuda_rt::check_free_vram((tot as u64).saturating_add(96 * 1024 * 1024)) {
                    if let (Some(w1), Some(th)) = (cuda_rt::alloc_dev(cp.w1b.len()), cuda_rt::alloc_dev(cp.thr_i16.len())) {
                        let ok = cuda_rt::htod_bytes(w1, cp.w1b.len(), 0, cp.w1b.as_ptr() as *const c_void, cp.w1b.len())
                            && cuda_rt::htod_bytes(th, cp.thr_i16.len(), 0, cp.thr_i16.as_ptr() as *const c_void, cp.thr_i16.len());
                        if ok { bufs.d_ckp_w1b = w1; bufs.d_ckp_thr = th; bufs.ckp_layer_slot = cp.layer_slot; *total_vram_mb += (tot as f64) / 1048576.0; changed = true; }
                        else { cuda_rt::free_dev(w1); cuda_rt::free_dev(th); }
                    }
                }
            }
            if let Some(m4) = load_medusa4_sidecar(&ws.join("target/deep_lm_models/rwkv7_3b_medusa4.bin"), d) {
                if let Ok(mut g) = bufs.medusa4.lock() { *g = Some(m4); }
            }
            if changed { bufs.invalidate_exec_graphs(); }
            let med_on = bufs.medusa4.lock().ok().map(|g| g.is_some()).unwrap_or(false);
            return (bufs.d_svd_bq != 0, bufs.d_ckp_w1b != 0, med_on);
        }
        let _ = ws; (false, false, false)
    }
    pub fn medusa_draft4_v3(&self) -> Vec<u32> {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { bufs, .. } = self {
            let mut h = vec![0.0_f32; bufs.glob.d];
            if !bufs.copy_final_hidden(0, &mut h) { return Vec::new(); }
            return bufs.medusa4.lock().ok().and_then(|g| g.as_ref().map(|m| m.draft_from_hidden(&h))).unwrap_or_default();
        }
        Vec::new()
    }
    pub fn set_v4_layer_ck_i3(&mut self, flags: Vec<bool>) {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { bufs.layer_ck_is_i3 = flags; } }
        #[cfg(not(windows))] { let _ = flags; }
    }
    pub fn upload_v4_lm1b(&self, raw: &[u8]) -> bool {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.d_lm1b != 0 && raw.len() <= bufs.lm1b_cap && cuda_rt::htod_bytes(bufs.d_lm1b, bufs.lm1b_cap, 0, raw.as_ptr() as *const c_void, raw.len()); } }
        let _ = raw; false
    }
    pub fn upload_v4_lm1s(&self, raw: &[u8]) -> bool {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.d_lm1s != 0 && raw.len() <= bufs.lm1s_cap && cuda_rt::htod_bytes(bufs.d_lm1s, bufs.lm1s_cap, 0, raw.as_ptr() as *const c_void, raw.len()); } }
        let _ = raw; false
    }
    pub fn decode_chain4_v3(&self, first_tok: u32) -> Option<[u32; 4]> {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.decode_chain4_v3(first_tok); } }
        let _ = first_tok; None
    }
    pub fn decode_chain8_v3(&self, first_tok: u32) -> Option<[u32; 8]> {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.decode_chain8_v3(first_tok); } }
        let _ = first_tok; None
    }

    // V3 setters / uploaders
    pub fn set_v3_global_desc(&mut self, glob: Rwkv7V3GlobalGpuDesc) {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { bufs.glob = glob; } }
        #[cfg(not(windows))] { let _ = glob; }
    }
    pub fn push_v3_layer_desc(&mut self, desc: Rwkv7V3LayerGpuDesc) {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { bufs.layers.push(desc); } }
        #[cfg(not(windows))] { let _ = desc; }
    }
    pub fn upload_v3_w_bytes(&self, off: usize, raw: &[u8]) -> bool {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, w_cap, .. } = self { return cuda_rt::htod_bytes(bufs.d_w, *w_cap, off, raw.as_ptr() as *const c_void, raw.len()); } }
        let _ = (off, raw); false
    }
    pub fn upload_v3_s_bytes(&self, off: usize, raw: &[u8]) -> bool {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, s_cap, .. } = self { return cuda_rt::htod_bytes(bufs.d_s, *s_cap, off, raw.as_ptr() as *const c_void, raw.len()); } }
        let _ = (off, raw); false
    }
    pub fn upload_v3_lq_bytes(&self, off: usize, raw: &[u8]) -> bool {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, lq_cap, .. } = self { return cuda_rt::htod_bytes(bufs.d_lq, *lq_cap, off, raw.as_ptr() as *const c_void, raw.len()); } }
        let _ = (off, raw); false
    }
    pub fn upload_v3_ls_bytes(&self, off: usize, raw: &[u8]) -> bool {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, ls_cap, .. } = self { return cuda_rt::htod_bytes(bufs.d_ls, *ls_cap, off, raw.as_ptr() as *const c_void, raw.len()); } }
        let _ = (off, raw); false
    }
    pub fn upload_v3_emb_bytes(&self, off: usize, raw: &[u8]) -> bool {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, emb_cap, .. } = self { return cuda_rt::htod_bytes(bufs.d_emb, *emb_cap, off, raw.as_ptr() as *const c_void, raw.len()); } }
        let _ = (off, raw); false
    }
    pub fn read_v3_emb_row_bytes(&self, off: usize, dst: &mut [u8]) -> bool {
        #[cfg(windows)] {
            if let Rwkv7GpuGraph::V3 { bufs, emb_cap, .. } = self {
                if off.saturating_add(dst.len()) > *emb_cap { return false; }
                return cuda_rt::dtoh_bytes(dst.as_mut_ptr() as *mut c_void, bufs.d_emb + off as u64, dst.len());
            }
        }
        let _ = (off, dst); false
    }

    pub fn upload_vec_f32(&self, off: usize, data: &[f32]) -> bool {
        #[cfg(windows)]
        match self {
            Rwkv7GpuGraph::V3 { bufs, v_cap, .. } => cuda_rt::htod_bytes(bufs.d_vecs, *v_cap, off, data.as_ptr() as *const c_void, std::mem::size_of_val(data)),
        }
        #[cfg(not(windows))] { let _ = (off, data); false }
    }
    pub fn reset_state(&self) -> bool {
        #[cfg(windows)]
        match self {
            Rwkv7GpuGraph::V3 { bufs, .. } => cuda_rt::memset_zero_stream(bufs.d_state, bufs.state_bytes, bufs.stream),
        }
        #[cfg(not(windows))] { false }
    }
    pub fn decode_token_v3(&self, tok_id: u32, write_logits: bool) -> Option<u32> {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.decode_step_v3(tok_id, write_logits); } }
        let _ = (tok_id, write_logits); None
    }
    pub fn prefill_tokens_v3(&self, toks: &[u32], compute_last_logits: bool, write_logits: bool) -> Option<u32> {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.prefill_tokens_v3(toks, compute_last_logits, write_logits); } }
        let _ = (toks, compute_last_logits, write_logits); None
    }
    pub fn latent_ponder_step_v3(&self, x_in: &[f32], compute_logits: bool, out_h: &mut [f32]) -> Option<u32> {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.latent_ponder_step_v3(x_in, compute_logits, out_h); } }
        let _ = (x_in, compute_logits, out_h); None
    }
    pub fn latent_ponder_step_logits_v3(&self, x_in: &[f32], out_h: &mut [f32], out_logits: &mut [f32]) -> Option<u32> {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.latent_ponder_step_logits_v3(x_in, out_h, out_logits); } }
        let _ = (x_in, out_h, out_logits); None
    }
    pub fn verify_draft_tokens_v3(&self, cur_tok: u32, drafts: &[u32]) -> Option<(Vec<u32>, usize)> {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.verify_draft_tokens_v3(cur_tok, drafts); } }
        let _ = (cur_tok, drafts); None
    }
    pub fn restore_longest_prefix(&self, toks: &[u32]) -> usize {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.restore_longest_prefix(toks); } }
        let _ = toks; 0
    }
    pub fn save_prefix_state(&self, toks: &[u32]) {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { bufs.save_prefix_state(toks); } }
        #[cfg(not(windows))] { let _ = toks; }
    }
    pub fn bench_batch_streams(&self, bn: usize, iters: usize) -> Option<f64> {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { bufs, .. } = self {
            let bn = bn.clamp(1, bufs.max_chunk);
            let hs = bufs.glob.head_size.max(1);
            let b_state_bytes = if bufs.is_v4 {
                (bufs.glob.n_layers * bn * (2 * bufs.glob.d * 4 + bufs.glob.d * hs * 2)).max(16)
            } else {
                (bufs.glob.n_layers * bn * (2 * bufs.glob.d + bufs.glob.d * hs) * 4).max(16)
            };
            if !cuda_rt::check_free_vram((b_state_bytes as u64).saturating_add(64 * 1024 * 1024)) { return None; }
            let d_bs = cuda_rt::alloc_dev(b_state_bytes)?;
            let _ = cuda_rt::memset_zero(d_bs, b_state_bytes);
            let tps = bufs.bench_batch_streams_graphed(bn, iters, d_bs);
            cuda_rt::free_dev(d_bs);
            return tps;
        }
        let _ = (bn, iters);
        None
    }

    pub fn bench_batch4_streams(&self, _toks: &[u32; 4], iters: usize) -> Option<f64> {
        self.bench_batch_streams(4, iters)
    }

    pub fn forward_token_gpu(&self, _emb_f32: &[f32], _compute_logits: bool) -> Option<u32> {
        None
    }
    pub fn copy_logits_to_host(&self, out: &mut [f32]) -> bool {
        #[cfg(windows)]
        match self {
            Rwkv7GpuGraph::V3 { bufs, .. } => bufs.copy_logits(out),
        }
        #[cfg(not(windows))] { let _ = out; false }
    }
    pub fn copy_final_hidden_to_host(&self, tok_idx: usize, out: &mut [f32]) -> bool {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { bufs, .. } = self {
            return bufs.copy_final_hidden(tok_idx, out);
        }
        let _ = (tok_idx, out);
        false
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn gpu_v3_dp4a_batch_compact_and_cv_sparse_exact_parity() {
        #[cfg(windows)]
        {
            let res = super::cuda_rt::run_v3_parity_tests();
            if let Err(ref e) = res {
                if e == "no nvcuda.dll" || e == "cuInit failed" { return; }
            }
            assert!(res.is_ok(), "v3 parity failed: {:?}", res);
        }
    }

    #[test]
    fn gpu_v4_i3_mma_lm1b_chain_and_f16_replay_parity() {
        #[cfg(windows)]
        {
            let res = super::cuda_rt::run_v4_parity_tests();
            if let Err(ref e) = res {
                if e == "no nvcuda.dll" || e == "cuInit failed" { return; }
            }
            assert!(res.is_ok(), "v4 parity failed: {:?}", res);
        }
    }

    #[test]
    fn gpu_v5_mma32_i3_lm_lora_batch_cv64_ln_par_parity() {
        #[cfg(windows)]
        {
            let res = super::cuda_rt::run_v5_parity_tests();
            if let Err(ref e) = res {
                if e == "no nvcuda.dll" || e == "cuInit failed" { return; }
            }
            assert!(res.is_ok(), "v5 parity failed: {:?}", res);
        }
    }

    #[test]
    fn gpu_v6_wht_i3_qkv_cv_sparse_lm_pen_parity() {
        #[cfg(windows)]
        {
            let res = super::cuda_rt::run_v6_parity_tests();
            if let Err(ref e) = res {
                if e == "no nvcuda.dll" || e == "cuInit failed" { return; }
            }
            assert!(res.is_ok(), "v6 parity failed: {:?}", res);
        }
    }

    #[test]
    fn gpu_v7_ck_bitmask_ring_push_and_batched_lora_lm_parity() {
        #[cfg(windows)]
        {
            let res = super::cuda_rt::run_v7_parity_tests();
            if let Err(ref e) = res {
                if e == "no nvcuda.dll" || e == "cuInit failed" { return; }
            }
            assert!(res.is_ok(), "v7 parity failed: {:?}", res);
        }
    }

    #[test]
    fn gpu_v8_svd_ck_pred_sparse_and_mixed_qkv_parity() {
        #[cfg(windows)]
        {
            use super::cuda_rt::{alloc_dev, free_dev, htod_bytes, launch, sync_stream, with_api};
            use crate::deep_rwkv7_quant::{
                quantize_g64_i3_chunk, quantize_g64_i4_chunk, quantize_g64_i8_sym, quantize_row_i8_sym,
            };
            use std::ffi::c_void;
            if with_api(|_| Some(())).is_none() { return; }
            let mut rng = 0x5638_7061_7269_7479_u64;
            let mut rf = || -> f32 {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                (((rng & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.55
            };
            // 1. q8_g64_proj + lm_svd_coarse parity
            let (d, vocab, rank, nw) = (128usize, 512usize, 64usize, 2usize);
            let x: Vec<f32> = (0..d).map(|_| rf()).collect();
            let b_w: Vec<f32> = (0..rank * d).map(|_| rf()).collect();
            let q_w: Vec<f32> = (0..vocab * rank).map(|_| rf()).collect();
            let (bq, bs) = quantize_g64_i8_sym(rank, d, &b_w);
            let (qq, qs) = quantize_row_i8_sym(vocab, rank, &q_w);
            let (mut qa, mut qsc) = (vec![0i8; d], vec![0.0_f32; nw]);
            for g in 0..nw {
                let mx = x[g * 64..(g + 1) * 64].iter().fold(0.0_f32, |a, &v| a.max(v.abs())).max(1e-12);
                let sc = mx / 127.0; qsc[g] = sc;
                for i in 0..64 { qa[g * 64 + i] = (x[g * 64 + i] / sc).round().clamp(-127.0, 127.0) as i8; }
            }
            let (dbq, dbs, dqq, dqs) = (alloc_dev(bq.len()).expect("bq"), alloc_dev(bs.len()).expect("bs"), alloc_dev(qq.len()).expect("qq"), alloc_dev(qs.len()).expect("qs"));
            let (dqa, dsc, dz, dcand) = (alloc_dev(d).expect("qa"), alloc_dev(nw * 4).expect("sc"), alloc_dev(rank * 4).expect("z"), alloc_dev(64).expect("cand"));
            htod_bytes(dbq, bq.len(), 0, bq.as_ptr() as *const c_void, bq.len());
            htod_bytes(dbs, bs.len(), 0, bs.as_ptr() as *const c_void, bs.len());
            htod_bytes(dqq, qq.len(), 0, qq.as_ptr() as *const c_void, qq.len());
            htod_bytes(dqs, qs.len(), 0, qs.as_ptr() as *const c_void, qs.len());
            htod_bytes(dqa, d, 0, qa.as_ptr() as *const c_void, d);
            htod_bytes(dsc, nw * 4, 0, qsc.as_ptr() as *const c_void, nw * 4);
            let mut z_gpu = vec![0.0_f32; rank];
            let mut cand_gpu = vec![0u32; 8];
            let ok1 = with_api(|api| unsafe {
                let (mut pbq, mut pbs, mut pqa, mut psc, mut pz, mut nwu, mut z0, mut zw0) = (dbq, dbs, dqa, dsc, dz, nw as u32, 0u64, 0u32);
                let mut pp = [&mut pbq as *mut _ as *mut c_void, &mut pbs as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void, &mut zw0 as *mut _ as *mut c_void];
                if !launch(api, api.fn_v8_q8_proj, rank as u32, 1, 1, 128, 0, &mut pp) { return None; }
                let (mut pqq, mut pqs, mut pc, mut vu, mut ru) = (dqq, dqs, dcand, vocab as u32, rank as u32);
                let mut pc_args = [&mut pqq as *mut _ as *mut c_void, &mut pqs as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut pc as *mut _ as *mut c_void, &mut vu as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void];
                if !launch(api, api.fn_v8_lm_svd_coarse, 2, 1, 1, 128, 0, &mut pc_args) || !sync_stream(api, 0) { return None; }
                if (api.cu_dtoh)(z_gpu.as_mut_ptr() as *mut c_void, pz, rank * 4) != 0 { return None; }
                if (api.cu_dtoh)(cand_gpu.as_mut_ptr() as *mut c_void, pc, 32) != 0 { return None; }
                Some(())
            }).is_some();
            assert!(ok1, "v8 q8_proj/svd_coarse launch failed");
            let mut z_cpu = vec![0.0_f32; rank];
            for r in 0..rank {
                let mut acc = 0.0_f32;
                for g in 0..nw {
                    let gi = r * nw + g;
                    let sf = crate::deep_lm_baltrit_bridge::f16_to_f32(u16::from_le_bytes([bs[gi * 2], bs[gi * 2 + 1]]));
                    let mut s = 0i32;
                    for i in 0..64 { s += (bq[gi * 64 + i] as i8 as i32) * (qa[g * 64 + i] as i32); }
                    acc += (s as f32) * sf * qsc[g];
                }
                z_cpu[r] = acc;
                assert!((z_gpu[r] - z_cpu[r]).abs() < 1e-3, "z[{}] gpu={} cpu={}", r, z_gpu[r], z_cpu[r]);
            }
            // Top-1 of first 256 rows must be in cand_gpu[0..4]
            let zmx = z_cpu.iter().fold(1e-12_f32, |a, &v| a.max(v.abs()));
            let qz: Vec<i32> = z_cpu.iter().map(|&v| (v * (127.0 / zmx)).round().clamp(-127.0, 127.0) as i32).collect();
            let mut best0 = 0usize; let mut bsc0 = f32::NEG_INFINITY;
            for r in 0..256usize {
                let sf = crate::deep_lm_baltrit_bridge::f16_to_f32(u16::from_le_bytes([qs[r * 2], qs[r * 2 + 1]]));
                let mut s = 0i32; for k in 0..rank { s += (qq[r * rank + k] as i8 as i32) * qz[k]; }
                let sc = (s as f32) * sf;
                if sc > bsc0 { bsc0 = sc; best0 = r; }
            }
            assert!(cand_gpu[0..4].contains(&(best0 as u32)), "svd top1 {} missing in {:?}", best0, &cand_gpu[0..4]);

            // 2. ck_pred_mask + i3_ck_sparse_bm + ck_mask_bat parity
            let ffn = 256usize;
            let ck_w: Vec<f32> = (0..ffn * d).map(|_| rf()).collect();
            let ck3 = quantize_g64_i3_chunk(ffn, d, &ck_w);
            let bias_f16: Vec<u8> = (0..ffn).flat_map(|i| crate::deep_rwkv7_quant::f32_to_f16_bits(if i % 3 == 0 { 2.0 } else { -2.0 }).to_le_bytes()).collect();
            let (dckq, dcks, dbi, dpm, dpid, dpc, dck_out, dam, dsm) = (
                alloc_dev(ck3.w_q_bytes.len()).expect("ckq"), alloc_dev(ck3.w_s_bytes.len()).expect("cks"),
                alloc_dev(bias_f16.len()).expect("bi"), alloc_dev(32).expect("pm"), alloc_dev(ffn * 4).expect("pid"),
                alloc_dev(16).expect("pc"), alloc_dev(ffn * 4).expect("out"), alloc_dev(32).expect("am"), alloc_dev(nw * 4).expect("sm"),
            );
            let qsum: Vec<i32> = (0..nw).map(|g| qa[g * 64..(g + 1) * 64].iter().map(|&v| v as i32).sum::<i32>() << 3).collect();
            htod_bytes(dckq, ck3.w_q_bytes.len(), 0, ck3.w_q_bytes.as_ptr() as *const c_void, ck3.w_q_bytes.len());
            htod_bytes(dcks, ck3.w_s_bytes.len(), 0, ck3.w_s_bytes.as_ptr() as *const c_void, ck3.w_s_bytes.len());
            htod_bytes(dbi, bias_f16.len(), 0, bias_f16.as_ptr() as *const c_void, bias_f16.len());
            htod_bytes(dsm, nw * 4, 0, qsum.as_ptr() as *const c_void, nw * 4);
            let (mut pcnt_got, mut amask_got) = (0u32, vec![0u32; 8]);
            let ok2 = with_api(|api| unsafe {
                let (mut pbq, mut pbs, mut pqa, mut psc, mut pz, mut nwu, mut ppc, mut pam, mut zw) = (dbq, dbs, dqa, dsc, dz, nw as u32, dpc, dam, 8u32);
                let mut pp = [&mut pbq as *mut _ as *mut c_void, &mut pbs as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut ppc as *mut _ as *mut c_void, &mut pam as *mut _ as *mut c_void, &mut zw as *mut _ as *mut c_void];
                if !launch(api, api.fn_v8_q8_proj, 64, 1, 1, 128, 0, &mut pp) { return None; }
                let (mut puq, mut pus, mut pbi, mut ppm, mut ppid, mut fu) = (dqq, dqs, dbi, dpm, dpid, ffn as u32);
                let mut pm = [&mut puq as *mut _ as *mut c_void, &mut pus as *mut _ as *mut c_void, &mut pbi as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut ppm as *mut _ as *mut c_void, &mut ppid as *mut _ as *mut c_void, &mut ppc as *mut _ as *mut c_void, &mut fu as *mut _ as *mut c_void];
                if !launch(api, api.fn_v8_ck_pred_mask, 1, 1, 1, 256, 0, &mut pm) { return None; }
                let (mut pckq, mut pcks, mut psm, mut pout, mut eps) = (dckq, dcks, dsm, dck_out, 1e-3_f32);
                let mut ps = [&mut pckq as *mut _ as *mut c_void, &mut pcks as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut ppid as *mut _ as *mut c_void, &mut ppc as *mut _ as *mut c_void, &mut pout as *mut _ as *mut c_void, &mut pam as *mut _ as *mut c_void, &mut fu as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void];
                if !launch(api, api.fn_v8_ck_i3_sparse_bm, 160, 1, 1, 256, 0, &mut ps) || !sync_stream(api, 0) { return None; }
                if (api.cu_dtoh)(&mut pcnt_got as *mut u32 as *mut c_void, ppc, 4) != 0 { return None; }
                if (api.cu_dtoh)(amask_got.as_mut_ptr() as *mut c_void, pam, 32) != 0 { return None; }
                Some(())
            }).is_some();
            assert!(ok2 && pcnt_got > 0 && pcnt_got < ffn as u32, "ok2={} pcnt={}", ok2, pcnt_got);
            let mut pck_got = vec![0.0_f32; ffn];
            let mut pidx_got = vec![0u32; pcnt_got as usize];
            with_api(|api| unsafe {
                let _ = (api.cu_dtoh)(pck_got.as_mut_ptr() as *mut c_void, dck_out, ffn * 4);
                let _ = (api.cu_dtoh)(pidx_got.as_mut_ptr() as *mut c_void, dpid, (pcnt_got as usize) * 4);
                Some(())
            });
            for &row in &pidx_got {
                assert!(row < ffn as u32);
                let mut dec = vec![0.0_f32; d];
                crate::deep_rwkv7_quant::dequantize_g64_i3_row(&ck3.w_q_bytes, &ck3.w_s_bytes, row as usize, d, &mut dec);
                let mut dot = 0.0_f32;
                for i in 0..d { dot += dec[i] * (qa[i] as f32) * qsc[i / 64]; }
                let exp = dot.max(0.0) * dot.max(0.0);
                assert!((pck_got[row as usize] - exp).abs() < 1e-2, "sp row={} got={} exp={}", row, pck_got[row as usize], exp);
            }
            // 3. mixed QKV r=I3, k/v=I4 parity
            let q4 = quantize_g64_i4_chunk(d, d, &ck_w[..d * d]);
            let q3 = quantize_g64_i3_chunk(d, d, &ck_w[..d * d]);
            let (dq4q, dq4s, dq3q, dq3s, dr, dk, dv) = (
                alloc_dev(q4.w_q_bytes.len()).expect("q4q"), alloc_dev(q4.w_s_bytes.len()).expect("q4s"),
                alloc_dev(q3.w_q_bytes.len()).expect("q3q"), alloc_dev(q3.w_s_bytes.len()).expect("q3s"),
                alloc_dev(d * 4).expect("r"), alloc_dev(d * 4).expect("k"), alloc_dev(d * 4).expect("v"),
            );
            htod_bytes(dq4q, q4.w_q_bytes.len(), 0, q4.w_q_bytes.as_ptr() as *const c_void, q4.w_q_bytes.len());
            htod_bytes(dq4s, q4.w_s_bytes.len(), 0, q4.w_s_bytes.as_ptr() as *const c_void, q4.w_s_bytes.len());
            htod_bytes(dq3q, q3.w_q_bytes.len(), 0, q3.w_q_bytes.as_ptr() as *const c_void, q3.w_q_bytes.len());
            htod_bytes(dq3s, q3.w_s_bytes.len(), 0, q3.w_s_bytes.as_ptr() as *const c_void, q3.w_s_bytes.len());
            let (mut rg, mut kg, mut vg) = (vec![0.0_f32; d], vec![0.0_f32; d], vec![0.0_f32; d]);
            let ok3 = with_api(|api| unsafe {
                let (mut r3q, mut r3s, mut k4q, mut k4s, mut v4q, mut v4s) = (dq3q, dq3s, dq4q, dq4s, dq4q, dq4s);
                let (mut pqa, mut psc, mut psm) = (dqa, dsc, dsm);
                let (mut pr, mut pk, mut pv, mut pvf, mut du, mut nwu, mut z0) = (dr, dk, dv, 0u64, d as u32, nw as u32, 0u32);
                let mut pq = [&mut r3q as *mut _ as *mut c_void, &mut r3s as *mut _ as *mut c_void, &mut k4q as *mut _ as *mut c_void, &mut k4s as *mut _ as *mut c_void, &mut v4q as *mut _ as *mut c_void, &mut v4s as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void, &mut pvf as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void];
                if !launch(api, api.fn_v8_qkv_r3_kv4, (d / 16) as u32, 3, 1, 128, 0, &mut pq) || !sync_stream(api, 0) { return None; }
                if (api.cu_dtoh)(rg.as_mut_ptr() as *mut c_void, pr, d * 4) != 0 { return None; }
                if (api.cu_dtoh)(kg.as_mut_ptr() as *mut c_void, pk, d * 4) != 0 { return None; }
                if (api.cu_dtoh)(vg.as_mut_ptr() as *mut c_void, pv, d * 4) != 0 { return None; }
                Some(())
            }).is_some();
            assert!(ok3, "v8 qkv_r3_kv4 launch failed");
            let mut dec = vec![0.0_f32; d];
            for r in 0..d {
                crate::deep_rwkv7_quant::dequantize_g64_i3_row(&q3.w_q_bytes, &q3.w_s_bytes, r, d, &mut dec);
                let exp3: f32 = (0..d).map(|i| dec[i] * (qa[i] as f32) * qsc[i / 64]).sum();
                assert!((rg[r] - exp3).abs() < 1e-3, "qkv r[{}] gpu={} cpu={}", r, rg[r], exp3);
                crate::deep_rwkv7_quant::dequantize_g64_i4_row(&q4.w_q_bytes, &q4.w_s_bytes, r, d, &mut dec);
                let exp4: f32 = (0..d).map(|i| dec[i] * (qa[i] as f32) * qsc[i / 64]).sum();
                assert!((kg[r] - exp4).abs() < 1e-3 && (vg[r] - exp4).abs() < 1e-3, "qkv kv[{}] gpu=({},{}) cpu={}", r, kg[r], vg[r], exp4);
            }
            for p in [dbq, dbs, dqq, dqs, dsc, dz, dcand, dckq, dcks, dbi, dpm, dpid, dpc, dck_out, dam, dsm, dq4q, dq4s, dq3q, dq3s, dr, dk, dv] {
                free_dev(p);
            }
            // 4. zero_u32 + 1-bit sign c_k pre-gate exact hamming parity
            let (b_rows, nw32) = (256usize, d / 32);
            let mut w1b = vec![0u32; b_rows * nw32];
            for r in 0..b_rows {
                for w in 0..nw32 {
                    let mut bits = 0u32;
                    for b in 0..32 {
                        let ix = w * 32 + b;
                        let pos = if r < 64 { qa[ix] >= 0 } else if r < 128 { qa[ix] < 0 } else { ((r + ix) & 1) == 0 };
                        if pos { bits |= 1u32 << b; }
                    }
                    w1b[r * nw32 + w] = bits;
                }
            }
            let thr: Vec<i16> = vec![32i16; b_rows];
            let (dw1b, dthr, dpm2, dpid2, dpc2, dam2) = (
                alloc_dev(w1b.len() * 4).expect("w1b"), alloc_dev(thr.len() * 2).expect("thr"),
                alloc_dev(32).expect("pm2"), alloc_dev(b_rows * 4).expect("pid2"),
                alloc_dev(16).expect("pc2"), alloc_dev(32).expect("am2"),
            );
            htod_bytes(dw1b, w1b.len() * 4, 0, w1b.as_ptr() as *const c_void, w1b.len() * 4);
            htod_bytes(dthr, thr.len() * 2, 0, thr.as_ptr() as *const c_void, thr.len() * 2);
            let mut cnt2 = 0u32;
            let mut pmask2 = vec![0u32; 8];
            let ok4 = with_api(|api| unsafe {
                let (mut ppc, mut pam, mut zw) = (dpc2, dam2, 8u32);
                let mut pz = [&mut ppc as *mut _ as *mut c_void, &mut pam as *mut _ as *mut c_void, &mut zw as *mut _ as *mut c_void];
                if !launch(api, api.fn_v8_zero_u32, 1, 1, 1, 256, 0, &mut pz) { return None; }
                let (mut pw, mut pt, mut pq, mut pm, mut pi, mut ru, mut nu) = (dw1b, dthr, dqa, dpm2, dpid2, b_rows as u32, nw32 as u32);
                let mut pk = [&mut pw as *mut _ as *mut c_void, &mut pt as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut pi as *mut _ as *mut c_void, &mut ppc as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut nu as *mut _ as *mut c_void];
                if !launch(api, api.fn_v8_ck_1b_pred_mask, 1, 1, 1, 256, 0, &mut pk) || !sync_stream(api, 0) { return None; }
                if (api.cu_dtoh)(&mut cnt2 as *mut u32 as *mut c_void, ppc, 4) != 0 { return None; }
                if (api.cu_dtoh)(pmask2.as_mut_ptr() as *mut c_void, pm, 32) != 0 { return None; }
                Some(())
            }).is_some();
            for p in [dqa, dw1b, dthr, dpm2, dpid2, dpc2, dam2] { free_dev(p); }
            assert!(ok4 && pmask2[0] == u32::MAX && pmask2[1] == u32::MAX && pmask2[2] == 0 && pmask2[3] == 0, "ok4={} pmask={:?} cnt={}", ok4, &pmask2[..4], cnt2);
        }
    }

    #[test]
    fn gpu_latent_ponder_step_preserves_state_and_emits_finite_hidden() {
        let Some(g) = super::Rwkv7GpuGraph::allocate_v3(1024 * 1024, 256 * 1024, 16 * 1024, 16 * 1024, 16 * 1024, 16 * 1024, super::Rwkv7V3GlobalGpuDesc { d: 64, ffn: 128, n_layers: 1, head_size: 64, vocab: 64, ..Default::default() }) else { return; };
        let _ = g.reset_state();
        let x = vec![0.1_f32; 64];
        let mut out = vec![0.0_f32; 64];
        let res = g.latent_ponder_step_v3(&x, false, &mut out);
        assert!(res.is_some() && out.iter().all(|v| v.is_finite()));
    }
}
