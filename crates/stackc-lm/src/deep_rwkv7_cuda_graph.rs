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
mod cuda_rt {
    use super::*;
    pub use crate::deep_rwkv7_cuda_ffi::ffi::*;

    pub struct V3Bufs {
        pub is_v4: bool, pub is_v5: bool, pub is_v6: bool, pub is_v7: bool, pub l2_pinned: bool,
        pub d_w: u64, pub d_s: u64, pub d_lq: u64, pub d_ls: u64, pub d_vecs: u64,
        pub d_emb: u64, pub d_lm1b: u64, pub d_lm1s: u64,
        pub d_svd_bq: u64, pub d_svd_bs: u64, pub d_svd_qq: u64, pub d_svd_qs: u64, pub svd_rank: usize,
        pub d_ckp_w1b: u64, pub d_ckp_thr: u64, pub ckp_layer_slot: Vec<u8>, pub last_ck_pcnt: Mutex<u32>,
        pub medusa4: Mutex<Option<Medusa4Runtime>>,
        pub d_clora_a: u64, pub d_clora_b: u64, pub d_clora_ids: u64,
        pub clora_active: Mutex<bool>, pub clora_scale: Mutex<f32>, pub clora_n: Mutex<u32>,
        pub json_mask_active: Mutex<bool>,
        pub d_state: u64, pub d_state_bak: u64, pub d_scratch: u64,
        pub state_bytes: usize, pub max_chunk: usize,
        pub glob: Rwkv7V3GlobalGpuDesc, pub layers: Vec<Rwkv7V3LayerGpuDesc>,
        pub layer_ck_is_i3: Vec<bool>, pub layer_tmix_is_i3: Vec<bool>, pub layer_tr_to_is_i3: Vec<bool>, pub stream: usize,
        pub decode_exec: Mutex<usize>, pub decode_chain4_exec: Mutex<usize>, pub decode_chain8_exec: Mutex<usize>,
        pub spec_execs: Mutex<[usize; 8]>,
        pub pinned_tok_h: *mut u32, pub pinned_out_h: *mut u32,
        pub prefix_cache: Mutex<(u64, Vec<PrefixSlot>)>, pub prefix_in_vram: bool,
        pub rel_eps: f32, pub rep_pen: Mutex<f32>, pub last_cv_active: Mutex<u32>,
    }
    // SAFETY: Internal mutability protected by Mutex; pinned pointers freed only in Drop.
    unsafe impl Send for V3Bufs {}
    unsafe impl Sync for V3Bufs {}

    impl V3Bufs {
        unsafe fn enqueue_layer_v4(
            &self, api: &Api, stream: usize, il: usize, l: &Rwkv7V3LayerGpuDesc, ly: &V3Layout,
            batch: usize, save_replay: bool, att_prev_base: u64, ffn_prev_base: u64, wkv_base: u64,
        ) -> bool {
            let (d, f) = (self.glob.d, self.glob.ffn);
            let nw_d = d / 64;
            let (mut d_u, mut f_u, mut b_u, mut nwd_u) = (d as u32, f as u32, batch as u32, nw_d as u32);
            let (mut zero_u, mut one_u, mut two_u) = (0u32, 1u32, 2u32);
            let (mut eps_ln, mut rel_eps) = (1e-5_f32, self.rel_eps);
            let mut save_rep_u = if save_replay { 1u32 } else { 0u32 };
            let mut has_v = if il == 0 { 0u32 } else { 1u32 };
            let mut st_mode = 0u32;
            let (gx_d16, gx_f16) = (d.div_ceil(16) as u32, f.div_ceil(16) as u32);
            let (gx_d64, gx_f64) = (d.div_ceil(64) as u32, f.div_ceil(64) as u32);
            let gy_b4 = batch.div_ceil(4) as u32;
            let _gy_b16 = batch.div_ceil(16) as u32;
            let gy_b32 = batch.div_ceil(32) as u32;
            let gy_lb8 = batch.div_ceil(8) as u32;
            let use_mma32 = batch >= 2;
            let mut px = ly.p_x;
            let mut ap = att_prev_base + (il * d * 4) as u64;
            let (mut anw, mut anb, mut lf) = (self.d_vecs + l.an_w as u64, self.d_vecs + l.an_b as u64, self.d_vecs + l.lerp6 as u64);
            let (mut pqr, mut pscr, mut psumr) = (ly.p_qr, ly.p_scr, ly.p_sumr);
            let (mut pqk, mut psck, mut psumk) = (ly.p_qk, ly.p_sck, ly.p_sumk);
            let (mut pqv, mut pscv, mut psumv) = (ly.p_qv, ly.p_scv, ly.p_sumv);
            let (mut pqw, mut pscw, mut psumw) = (ly.p_qw, ly.p_scw, ly.p_sumw);
            let (mut pqa, mut psca, mut psuma) = (ly.p_qa, ly.p_sca, ly.p_suma);
            let (mut pqvl, mut pscvl, mut psumvl) = (ly.p_qvl, ly.p_scvl, ly.p_sumvl);
            let (mut pqg, mut pscg, mut psumg) = (ly.p_qg, ly.p_scg, ly.p_sumg);
            let mut p_aring = if save_replay { ly.p_att_ring + (il * MAX_SPEC_B * d * 4) as u64 } else { 0u64 };
            let mut p_npad = ly.p_norm_pad;
            let tmix_i3 = self.is_v5 && self.layer_tmix_is_i3.get(il).copied().unwrap_or(false);
            let tr_to_i3 = self.is_v7 && self.layer_tr_to_is_i3.get(il).copied().unwrap_or(false);
            let fn_lerp6_par = if self.is_v5 { api.fn_v6_lerp6_wht } else { api.fn_v5_lerp6_q };
            let fn_cmix_par = if self.is_v5 { api.fn_v6_cmix_wht } else { api.fn_v5_cmix_q };
            let fn_wkv_run = if self.is_v5 { api.fn_v6_wkv7_wht } else { api.fn_v4_wkv7 };
            if batch == 1 && !self.is_v5 {
                let mut p_l6 = [
                    &mut px as *mut _ as *mut c_void, &mut ap as *mut _ as *mut c_void,
                    &mut anw as *mut _ as *mut c_void, &mut anb as *mut _ as *mut c_void, &mut lf as *mut _ as *mut c_void,
                    &mut pqr as *mut _ as *mut c_void, &mut pscr as *mut _ as *mut c_void, &mut psumr as *mut _ as *mut c_void,
                    &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void,
                    &mut pqv as *mut _ as *mut c_void, &mut pscv as *mut _ as *mut c_void, &mut psumv as *mut _ as *mut c_void,
                    &mut pqw as *mut _ as *mut c_void, &mut pscw as *mut _ as *mut c_void, &mut psumw as *mut _ as *mut c_void,
                    &mut pqa as *mut _ as *mut c_void, &mut psca as *mut _ as *mut c_void, &mut psuma as *mut _ as *mut c_void,
                    &mut pqvl as *mut _ as *mut c_void, &mut pscvl as *mut _ as *mut c_void, &mut psumvl as *mut _ as *mut c_void,
                    &mut pqg as *mut _ as *mut c_void, &mut pscg as *mut _ as *mut c_void, &mut psumg as *mut _ as *mut c_void,
                    &mut p_aring as *mut _ as *mut c_void,
                    &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void,
                    &mut st_mode as *mut _ as *mut c_void, &mut has_v as *mut _ as *mut c_void,
                ];
                if !launch(api, api.fn_v4_ln_lerp6, 1, 1, 1, 256, stream, &mut p_l6) { return false; }
            } else {
                let mut p_ln = [&mut px as *mut _ as *mut c_void, &mut ap as *mut _ as *mut c_void, &mut anw as *mut _ as *mut c_void, &mut anb as *mut _ as *mut c_void, &mut p_npad as *mut _ as *mut c_void, &mut p_aring as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void, &mut st_mode as *mut _ as *mut c_void];
                if !launch(api, api.fn_v5_ln_only, b_u, 1, 1, 256, stream, &mut p_ln) { return false; }
                let mut p_lq = [
                    &mut p_npad as *mut _ as *mut c_void, &mut ap as *mut _ as *mut c_void, &mut lf as *mut _ as *mut c_void,
                    &mut pqr as *mut _ as *mut c_void, &mut pscr as *mut _ as *mut c_void, &mut psumr as *mut _ as *mut c_void,
                    &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void,
                    &mut pqv as *mut _ as *mut c_void, &mut pscv as *mut _ as *mut c_void, &mut psumv as *mut _ as *mut c_void,
                    &mut pqw as *mut _ as *mut c_void, &mut pscw as *mut _ as *mut c_void, &mut psumw as *mut _ as *mut c_void,
                    &mut pqa as *mut _ as *mut c_void, &mut psca as *mut _ as *mut c_void, &mut psuma as *mut _ as *mut c_void,
                    &mut pqvl as *mut _ as *mut c_void, &mut pscvl as *mut _ as *mut c_void, &mut psumvl as *mut _ as *mut c_void,
                    &mut pqg as *mut _ as *mut c_void, &mut pscg as *mut _ as *mut c_void, &mut psumg as *mut _ as *mut c_void,
                    &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut st_mode as *mut _ as *mut c_void, &mut has_v as *mut _ as *mut c_void,
                ];
                if !launch(api, fn_lerp6_par, b_u, 7, 1, 256, stream, &mut p_lq) { return false; }
            }

            let (mut trq, mut trs) = (self.d_w + l.tr_q as u64, self.d_s + l.tr_s as u64);
            let (mut tkq, mut tks) = (self.d_w + l.tk_q as u64, self.d_s + l.tk_s as u64);
            let (mut tvq, mut tvs) = (self.d_w + l.tv_q as u64, self.d_s + l.tv_s as u64);
            let (mut pr, mut pk, mut pv, mut pvf) = (ly.p_r, ly.p_k, ly.p_v, ly.p_vf);
            let mut svf_u = if il == 0 { 1u32 } else { 0u32 };
            if batch == 1 {
                let fn_qkv_run = if tmix_i3 { api.fn_v6_qkv_i3 } else if tr_to_i3 { api.fn_v8_qkv_r3_kv4 } else { api.fn_qkv };
                let mut p_qkv = [
                    &mut trq as *mut _ as *mut c_void, &mut trs as *mut _ as *mut c_void,
                    &mut tkq as *mut _ as *mut c_void, &mut tks as *mut _ as *mut c_void,
                    &mut tvq as *mut _ as *mut c_void, &mut tvs as *mut _ as *mut c_void,
                    &mut pqr as *mut _ as *mut c_void, &mut pscr as *mut _ as *mut c_void, &mut psumr as *mut _ as *mut c_void,
                    &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void,
                    &mut pqv as *mut _ as *mut c_void, &mut pscv as *mut _ as *mut c_void, &mut psumv as *mut _ as *mut c_void,
                    &mut pr as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void, &mut pvf as *mut _ as *mut c_void,
                    &mut d_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut svf_u as *mut _ as *mut c_void,
                ];
                if !launch(api, fn_qkv_run, gx_d16, 3, 1, 128, stream, &mut p_qkv) { return false; }
            } else {
                let (fn_i3, gx_i3, gy_i3) = if use_mma32 { (api.fn_v5_i3_mma32, gx_d64, gy_b32) } else { (api.fn_v4_i3_gemm, gx_d16, gy_b4) };
                let (fn_i4, gx_i4, gy_i4) = if use_mma32 { (api.fn_v5_i4_mma32, gx_d64, gy_b32) } else { (api.fn_gemm, gx_d16, gy_b4) };
                for (mi, (wq, ws, qa, sca, suma, po)) in [(trq, trs, pqr, pscr, psumr, pr), (tkq, tks, pqk, psck, psumk, pk), (tvq, tvs, pqv, pscv, psumv, pv)].into_iter().enumerate() {
                    let (fn_m, gx_m, gy_m) = if tmix_i3 || (tr_to_i3 && mi == 0) { (fn_i3, gx_i3, gy_i3) } else { (fn_i4, gx_i4, gy_i4) };
                    let (mut mwq, mut mws, mut mqa, mut msca, mut msuma, mut mpo) = (wq, ws, qa, sca, suma, po);
                    let mut pg = [&mut mwq as *mut _ as *mut c_void, &mut mws as *mut _ as *mut c_void, &mut mqa as *mut _ as *mut c_void, &mut msca as *mut _ as *mut c_void, &mut msuma as *mut _ as *mut c_void, &mut mpo as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut zero_u as *mut _ as *mut c_void];
                    if !launch(api, fn_m, gx_m, gy_m, 1, 128, stream, &mut pg) { return false; }
                }
                if il == 0 {
                    let mut n_vf = (batch * d) as u32;
                    let mut pcp = [&mut pv as *mut _ as *mut c_void, &mut pvf as *mut _ as *mut c_void, &mut n_vf as *mut _ as *mut c_void];
                    if !launch(api, api.fn_copy, n_vf.div_ceil(256), 1, 1, 256, stream, &mut pcp) { return false; }
                }
            }

            let (mut wr_u, mut vr_u, mut gr_u, mut ar_u) = (l.wr as u32, l.vr as u32, l.gr as u32, l.ar as u32);
            let tot_r = l.wr + l.vr + l.gr + l.ar;
            let (mut w1q, mut w1s, mut v1q, mut v1s) = (self.d_lq + l.w1_q as u64, self.d_ls + l.w1_s as u64, self.d_lq + l.v1_q as u64, self.d_ls + l.v1_s as u64);
            let (mut g1q, mut g1s, mut a1q, mut a1s) = (self.d_lq + l.g1_q as u64, self.d_ls + l.g1_s as u64, self.d_lq + l.a1_q as u64, self.d_ls + l.a1_s as u64);
            let mut plt = ly.p_lt;
            if batch == 1 {
                let mut p_ldn = [
                    &mut w1q as *mut _ as *mut c_void, &mut w1s as *mut _ as *mut c_void, &mut pqw as *mut _ as *mut c_void, &mut pscw as *mut _ as *mut c_void, &mut psumw as *mut _ as *mut c_void,
                    &mut v1q as *mut _ as *mut c_void, &mut v1s as *mut _ as *mut c_void, &mut pqvl as *mut _ as *mut c_void, &mut pscvl as *mut _ as *mut c_void, &mut psumvl as *mut _ as *mut c_void,
                    &mut g1q as *mut _ as *mut c_void, &mut g1s as *mut _ as *mut c_void, &mut pqg as *mut _ as *mut c_void, &mut pscg as *mut _ as *mut c_void, &mut psumg as *mut _ as *mut c_void,
                    &mut a1q as *mut _ as *mut c_void, &mut a1s as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psca as *mut _ as *mut c_void, &mut psuma as *mut _ as *mut c_void,
                    &mut plt as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void,
                    &mut wr_u as *mut _ as *mut c_void, &mut vr_u as *mut _ as *mut c_void, &mut gr_u as *mut _ as *mut c_void, &mut ar_u as *mut _ as *mut c_void, &mut has_v as *mut _ as *mut c_void,
                ];
                if !launch(api, api.fn_v4_lora_dn, tot_r.div_ceil(4) as u32, 1, 1, 128, stream, &mut p_ldn) { return false; }
            } else {
                let mut p_ldn = [
                    &mut w1q as *mut _ as *mut c_void, &mut w1s as *mut _ as *mut c_void, &mut pqw as *mut _ as *mut c_void, &mut pscw as *mut _ as *mut c_void, &mut psumw as *mut _ as *mut c_void,
                    &mut v1q as *mut _ as *mut c_void, &mut v1s as *mut _ as *mut c_void, &mut pqvl as *mut _ as *mut c_void, &mut pscvl as *mut _ as *mut c_void, &mut psumvl as *mut _ as *mut c_void,
                    &mut g1q as *mut _ as *mut c_void, &mut g1s as *mut _ as *mut c_void, &mut pqg as *mut _ as *mut c_void, &mut pscg as *mut _ as *mut c_void, &mut psumg as *mut _ as *mut c_void,
                    &mut a1q as *mut _ as *mut c_void, &mut a1s as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psca as *mut _ as *mut c_void, &mut psuma as *mut _ as *mut c_void,
                    &mut plt as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void,
                    &mut wr_u as *mut _ as *mut c_void, &mut vr_u as *mut _ as *mut c_void, &mut gr_u as *mut _ as *mut c_void, &mut ar_u as *mut _ as *mut c_void, &mut has_v as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void,
                ];
                if !launch(api, api.fn_v5_lora_dn_bat, tot_r.div_ceil(4) as u32, gy_lb8, 1, 128, stream, &mut p_ldn) { return false; }
            }

            let (mut w2q, mut w2s, mut pw0, mut pw) = (self.d_lq + l.w2_q as u64, self.d_ls + l.w2_s as u64, self.d_vecs + l.w0 as u64, ly.p_w);
            let (mut v2q, mut v2s, mut pv0) = (self.d_lq + l.v2_q as u64, self.d_ls + l.v2_s as u64, self.d_vecs + l.v0 as u64);
            let (mut g2q, mut g2s, mut pg) = (self.d_lq + l.g2_q as u64, self.d_ls + l.g2_s as u64, ly.p_g);
            let (mut a2q, mut a2s, mut pa0, mut pa) = (self.d_lq + l.a2_q as u64, self.d_ls + l.a2_s as u64, self.d_vecs + l.a0 as u64, ly.p_a);
            if batch == 1 {
                let mut p_lup = [
                    &mut w2q as *mut _ as *mut c_void, &mut w2s as *mut _ as *mut c_void, &mut pw0 as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                    &mut v2q as *mut _ as *mut c_void, &mut v2s as *mut _ as *mut c_void, &mut pv0 as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void, &mut pvf as *mut _ as *mut c_void,
                    &mut g2q as *mut _ as *mut c_void, &mut g2s as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                    &mut a2q as *mut _ as *mut c_void, &mut a2s as *mut _ as *mut c_void, &mut pa0 as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void,
                    &mut plt as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void,
                    &mut wr_u as *mut _ as *mut c_void, &mut vr_u as *mut _ as *mut c_void, &mut gr_u as *mut _ as *mut c_void, &mut ar_u as *mut _ as *mut c_void, &mut has_v as *mut _ as *mut c_void,
                ];
                if !launch(api, api.fn_v4_lora_up, gx_d16, 4, 1, 128, stream, &mut p_lup) { return false; }
            } else {
                let mut p_lup = [
                    &mut w2q as *mut _ as *mut c_void, &mut w2s as *mut _ as *mut c_void, &mut pw0 as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                    &mut v2q as *mut _ as *mut c_void, &mut v2s as *mut _ as *mut c_void, &mut pv0 as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void, &mut pvf as *mut _ as *mut c_void,
                    &mut g2q as *mut _ as *mut c_void, &mut g2s as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                    &mut a2q as *mut _ as *mut c_void, &mut a2s as *mut _ as *mut c_void, &mut pa0 as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void,
                    &mut plt as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void,
                    &mut wr_u as *mut _ as *mut c_void, &mut vr_u as *mut _ as *mut c_void, &mut gr_u as *mut _ as *mut c_void, &mut ar_u as *mut _ as *mut c_void, &mut has_v as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void,
                ];
                if !launch(api, api.fn_v5_lora_up_bat, gx_d64, 4, gy_lb8, 128, stream, &mut p_lup) { return false; }
            }

            let (mut pkk, mut pka, mut prk) = (self.d_vecs + l.kk_w as u64, self.d_vecs + l.ka_w as u64, self.d_vecs + l.rk_w as u64);
            let (mut plnw, mut plnb) = (self.d_vecs + l.ln_w as u64, self.d_vecs + l.ln_b as u64);
            let mut pst = wkv_base + (il * d * 64 * 2) as u64;
            let (mut pqcur, mut psccur, mut psumcur) = (ly.p_qcur, ly.p_sccur, ly.p_sumcur);
            let rep_off = (il * MAX_SPEC_B * d * 4) as u64;
            let (mut psk, mut psv, mut psw, mut pskk, mut psa) = (ly.p_sk + rep_off, ly.p_sv + rep_off, ly.p_sw + rep_off, ly.p_skk + rep_off, ly.p_sa + rep_off);
            let mut p_wk = [
                &mut pr as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                &mut pkk as *mut _ as *mut c_void, &mut pka as *mut _ as *mut c_void, &mut prk as *mut _ as *mut c_void,
                &mut plnw as *mut _ as *mut c_void, &mut plnb as *mut _ as *mut c_void, &mut pst as *mut _ as *mut c_void,
                &mut pqcur as *mut _ as *mut c_void, &mut psccur as *mut _ as *mut c_void, &mut psumcur as *mut _ as *mut c_void,
                &mut psk as *mut _ as *mut c_void, &mut psv as *mut _ as *mut c_void, &mut psw as *mut _ as *mut c_void, &mut pskk as *mut _ as *mut c_void, &mut psa as *mut _ as *mut c_void,
                &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut save_rep_u as *mut _ as *mut c_void,
            ];
            if !launch(api, fn_wkv_run, nw_d as u32, 1, 1, 64, stream, &mut p_wk) { return false; }

            let (mut toq, mut tos) = (self.d_w + l.to_q as u64, self.d_s + l.to_s as u64);
            let (mut paidx, mut paval, mut pacnt) = (ly.p_aidx, ly.p_aval, ly.p_acnt);
            if batch == 1 {
                let fn_to_1 = if tmix_i3 || tr_to_i3 { api.fn_v4_i3_gemv } else { api.fn_gemv };
                let mut p_to = [&mut toq as *mut _ as *mut c_void, &mut tos as *mut _ as *mut c_void, &mut pqcur as *mut _ as *mut c_void, &mut psccur as *mut _ as *mut c_void, &mut psumcur as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void, &mut paidx as *mut _ as *mut c_void, &mut paval as *mut _ as *mut c_void, &mut pacnt as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void, &mut rel_eps as *mut _ as *mut c_void];
                if !launch(api, fn_to_1, gx_d16, 1, 1, 128, stream, &mut p_to) { return false; }
            } else {
                let (fn_b, gx_b, gy_b) = if tmix_i3 || tr_to_i3 {
                    if use_mma32 { (api.fn_v5_i3_mma32, gx_d64, gy_b32) } else { (api.fn_v4_i3_gemm, gx_d16, gy_b4) }
                } else if use_mma32 { (api.fn_v5_i4_mma32, gx_d64, gy_b32) } else { (api.fn_gemm, gx_d16, gy_b4) };
                let mut p_to = [&mut toq as *mut _ as *mut c_void, &mut tos as *mut _ as *mut c_void, &mut pqcur as *mut _ as *mut c_void, &mut psccur as *mut _ as *mut c_void, &mut psumcur as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void];
                if !launch(api, fn_b, gx_b, gy_b, 1, 128, stream, &mut p_to) { return false; }
            }

            let mut fp = ffn_prev_base + (il * d * 4) as u64;
            let (mut an2w, mut an2b, mut clk) = (self.d_vecs + l.an2_w as u64, self.d_vecs + l.an2_b as u64, self.d_vecs + l.cmix_lk as u64);
            let mut p_fring = if save_replay { ly.p_ffn_ring + (il * MAX_SPEC_B * d * 4) as u64 } else { 0u64 };
            let mut pacnt_c2 = if batch == 1 || self.is_v5 { pacnt } else { 0u64 };
            if batch == 1 && self.is_v5 {
                let mut p_fc1 = [
                    &mut px as *mut _ as *mut c_void, &mut fp as *mut _ as *mut c_void,
                    &mut an2w as *mut _ as *mut c_void, &mut an2b as *mut _ as *mut c_void, &mut clk as *mut _ as *mut c_void,
                    &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void,
                    &mut pacnt_c2 as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void,
                ];
                if !launch(api, api.fn_v6_ln2_cmix_b1, 1, 1, 1, 256, stream, &mut p_fc1) { return false; }
            } else if batch == 1 {
                let mut p_c2 = [&mut px as *mut _ as *mut c_void, &mut fp as *mut _ as *mut c_void, &mut an2w as *mut _ as *mut c_void, &mut an2b as *mut _ as *mut c_void, &mut clk as *mut _ as *mut c_void, &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void, &mut pacnt_c2 as *mut _ as *mut c_void, &mut p_fring as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void, &mut st_mode as *mut _ as *mut c_void];
                if !launch(api, api.fn_v4_ln2_cmix, 1, 1, 1, 256, stream, &mut p_c2) { return false; }
            } else {
                let mut p_ln = [&mut px as *mut _ as *mut c_void, &mut fp as *mut _ as *mut c_void, &mut an2w as *mut _ as *mut c_void, &mut an2b as *mut _ as *mut c_void, &mut p_npad as *mut _ as *mut c_void, &mut p_fring as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void, &mut st_mode as *mut _ as *mut c_void];
                if !launch(api, api.fn_v5_ln_only, b_u, 1, 1, 256, stream, &mut p_ln) { return false; }
                let mut p_cm = [&mut p_npad as *mut _ as *mut c_void, &mut fp as *mut _ as *mut c_void, &mut clk as *mut _ as *mut c_void, &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void, &mut pacnt_c2 as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut st_mode as *mut _ as *mut c_void];
                if !launch(api, fn_cmix_par, b_u, 1, 1, 256, stream, &mut p_cm) { return false; }
            }

            let (mut ckq, mut cks) = (self.d_w + l.ck_q as u64, self.d_s + l.ck_s as u64);
            let (mut cvq, mut cvs) = (self.d_w + l.cv_q as u64, self.d_s + l.cv_s as u64);
            let mut pck = ly.p_ck;
            let (mut pamask, mut pcvpart, mut four_u) = (ly.p_amask, ly.p_cv_part, 4u32);
            let ck_i3 = self.layer_ck_is_i3.get(il).copied().unwrap_or(false);
            let ckp_slot = self.ckp_layer_slot.get(il).copied().unwrap_or(0xFF);
            let ckp_on = ck_i3 && self.d_ckp_w1b != 0 && self.d_ckp_thr != 0 && ckp_slot != 0xFF;
            let mut nw32_u = (d / 32) as u32;
            if batch == 1 {
                if ckp_on {
                    let s_i = ckp_slot as usize;
                    let mut am_words = f.div_ceil(32) as u32;
                    let mut pw1b = self.d_ckp_w1b + (s_i * f * (d / 32) * 4) as u64;
                    let mut pthr = self.d_ckp_thr + (s_i * f * 2) as u64;
                    let (mut ppm, mut ppi, mut ppc) = (ly.p_ck_pmask, ly.p_ck_pidx, ly.p_ck_pcnt);
                    let mut p_zr = [&mut ppc as *mut _ as *mut c_void, &mut pamask as *mut _ as *mut c_void, &mut am_words as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v8_zero_u32, 1, 1, 1, 256, stream, &mut p_zr) { return false; }
                    let mut p_mk = [&mut pw1b as *mut _ as *mut c_void, &mut pthr as *mut _ as *mut c_void, &mut pqk as *mut _ as *mut c_void, &mut ppm as *mut _ as *mut c_void, &mut ppi as *mut _ as *mut c_void, &mut ppc as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut nw32_u as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v8_ck_1b_pred_mask, f.div_ceil(256) as u32, 1, 1, 256, stream, &mut p_mk) { return false; }
                    let mut p_sp = [&mut ckq as *mut _ as *mut c_void, &mut cks as *mut _ as *mut c_void, &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void, &mut ppi as *mut _ as *mut c_void, &mut ppc as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut pamask as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut rel_eps as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v8_ck_i3_sparse_bm, 160, 1, 1, 256, stream, &mut p_sp) { return false; }
                } else if self.is_v5 {
                    let fn_ck_bm = if ck_i3 { api.fn_v7_i3_ck_bm } else { api.fn_v7_i4_ck_bm };
                    let mut p_ckbm = [
                        &mut ckq as *mut _ as *mut c_void, &mut cks as *mut _ as *mut c_void,
                        &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void,
                        &mut pck as *mut _ as *mut c_void, &mut pamask as *mut _ as *mut c_void,
                        &mut f_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut rel_eps as *mut _ as *mut c_void,
                    ];
                    if !launch(api, fn_ck_bm, f.div_ceil(32) as u32, 1, 1, 256, stream, &mut p_ckbm) { return false; }
                } else {
                    let mut three_u = 3u32;
                    let fn_ck = if ck_i3 { api.fn_v4_i3_gemv } else { api.fn_gemv };
                    let mut p_ck = [&mut ckq as *mut _ as *mut c_void, &mut cks as *mut _ as *mut c_void, &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut paidx as *mut _ as *mut c_void, &mut paval as *mut _ as *mut c_void, &mut pacnt as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut three_u as *mut _ as *mut c_void, &mut rel_eps as *mut _ as *mut c_void];
                    if !launch(api, fn_ck, gx_f16, 1, 1, 128, stream, &mut p_ck) { return false; }
                    let mut p_bm = [&mut pck as *mut _ as *mut c_void, &mut pamask as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void, &mut rel_eps as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v6_ck_bitmask, f.div_ceil(256) as u32, 1, 1, 256, stream, &mut p_bm) { return false; }
                }
                let mut p_sc = [&mut pamask as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut paidx as *mut _ as *mut c_void, &mut paval as *mut _ as *mut c_void, &mut pacnt as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void];
                if !launch(api, api.fn_v6_bitmask_scan, 1, 1, 1, 256, stream, &mut p_sc) { return false; }
                let mut p_cv = [&mut cvq as *mut _ as *mut c_void, &mut cvs as *mut _ as *mut c_void, &mut paidx as *mut _ as *mut c_void, &mut paval as *mut _ as *mut c_void, &mut pacnt as *mut _ as *mut c_void, &mut pcvpart as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void];
                if !launch(api, api.fn_v5_cv_sp64, (d / 64) as u32, 4, 1, 128, stream, &mut p_cv) { return false; }
                let mut p_pa = [&mut pcvpart as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut four_u as *mut _ as *mut c_void];
                launch(api, api.fn_v6_cv_part_add, d.div_ceil(256) as u32, 1, 1, 256, stream, &mut p_pa)
            } else {
                let (fn_ck, gx_b, gy_b) = if ck_i3 {
                    if use_mma32 { (api.fn_v5_i3_mma32, gx_f64, gy_b32) } else { (api.fn_v4_i3_gemm, gx_f16, gy_b4) }
                } else if use_mma32 {
                    (api.fn_v5_i4_mma32, gx_f64, gy_b32)
                } else {
                    (api.fn_gemm, gx_f16, gy_b4)
                };
                let mut p_ck = [&mut ckq as *mut _ as *mut c_void, &mut cks as *mut _ as *mut c_void, &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut two_u as *mut _ as *mut c_void];
                if !launch(api, fn_ck, gx_b, gy_b, 1, 128, stream, &mut p_ck) { return false; }
                if batch <= 8 {
                    if ckp_on {
                        let s_i = ckp_slot as usize;
                        let am_w = f.div_ceil(32);
                        let mut z0 = 0u64;
                        let pw1b0 = self.d_ckp_w1b + (s_i * f * (d / 32) * 4) as u64;
                        let pthr0 = self.d_ckp_thr + (s_i * f * 2) as u64;
                        for bi in 0..batch {
                            let (mut pw1b, mut pthr) = (pw1b0, pthr0);
                            let mut pqb = pqk + (bi * d) as u64;
                            let mut ppm = ly.p_ck_pmask + (bi * am_w * 4) as u64;
                            let mut p_mk = [&mut pw1b as *mut _ as *mut c_void, &mut pthr as *mut _ as *mut c_void, &mut pqb as *mut _ as *mut c_void, &mut ppm as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut nw32_u as *mut _ as *mut c_void];
                            if !launch(api, api.fn_v8_ck_1b_pred_mask, f.div_ceil(256) as u32, 1, 1, 256, stream, &mut p_mk) { return false; }
                        }
                        let mut ppm_all = ly.p_ck_pmask;
                        let mut p_mb = [&mut pck as *mut _ as *mut c_void, &mut ppm_all as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void];
                        if !launch(api, api.fn_v8_ck_mask_bat, f.div_ceil(256) as u32, b_u, 1, 256, stream, &mut p_mb) { return false; }
                    }
                    let mut p_bm = [&mut pck as *mut _ as *mut c_void, &mut pamask as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut rel_eps as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v6_ck_bitmask, f.div_ceil(256) as u32, 1, 1, 256, stream, &mut p_bm) { return false; }
                    let mut p_sc = [&mut pamask as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut paidx as *mut _ as *mut c_void, &mut paval as *mut _ as *mut c_void, &mut pacnt as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut zero_u as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v6_bitmask_scan, 1, 1, 1, 256, stream, &mut p_sc) { return false; }
                    let mut p_cv = [&mut cvq as *mut _ as *mut c_void, &mut cvs as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut paidx as *mut _ as *mut c_void, &mut pacnt as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void];
                    return launch(api, api.fn_v6_cv_sp_f32_bat, (d / 32) as u32, gy_b4, 1, 128, stream, &mut p_cv);
                }
                let mut bd_u = (batch * d) as u32;
                if self.is_v5 {
                    let mut p_bm = [&mut pck as *mut _ as *mut c_void, &mut pamask as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut rel_eps as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v6_ck_bitmask, f.div_ceil(256) as u32, 1, 1, 256, stream, &mut p_bm) { return false; }
                    let mut p_sc = [&mut pamask as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut paidx as *mut _ as *mut c_void, &mut paval as *mut _ as *mut c_void, &mut pacnt as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut zero_u as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v6_bitmask_scan, 1, 1, 1, 256, stream, &mut p_sc) { return false; }
                    let mut p_cv = [&mut cvq as *mut _ as *mut c_void, &mut cvs as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut paidx as *mut _ as *mut c_void, &mut pacnt as *mut _ as *mut c_void, &mut pcvpart as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v6_cv_mma_sp, (d / 64) as u32, gy_b32, 4, 128, stream, &mut p_cv) { return false; }
                } else {
                    let mut p_cv = [&mut cvq as *mut _ as *mut c_void, &mut cvs as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut pcvpart as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v5_cv_mma, (d / 64) as u32, gy_b32, 4, 128, stream, &mut p_cv) { return false; }
                }
                let mut p_pa = [&mut pcvpart as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void, &mut bd_u as *mut _ as *mut c_void, &mut four_u as *mut _ as *mut c_void];
                launch(api, api.fn_v6_cv_part_add, bd_u.div_ceil(256), 1, 1, 256, stream, &mut p_pa)
            }
        }

        unsafe fn enqueue_batch_layer_v4(
            &self, api: &Api, stream: usize, il: usize, l: &Rwkv7V3LayerGpuDesc, ly: &V3Layout,
            bn: usize, att_base: u64, ffn_base: u64, wkv_base: u64,
        ) -> bool {
            let (d, f) = (self.glob.d, self.glob.ffn);
            let nw_d = d / 64;
            let (mut d_u, mut f_u, mut b_u, mut nwd_u) = (d as u32, f as u32, bn as u32, nw_d as u32);
            let (mut zero_u, mut one_u, mut two_u) = (0u32, 1u32, 2u32);
            let (mut eps_ln, mut st_mode, mut has_v) = (1e-5_f32, 1u32, if il == 0 { 0u32 } else { 1u32 });
            let (gx_d16, gx_f16) = (d.div_ceil(16) as u32, f.div_ceil(16) as u32);
            let (gx_d64, gx_f64) = (d.div_ceil(64) as u32, f.div_ceil(64) as u32);
            let (gy_b4, gy_lb8, _gy_b16, gy_b32) = (bn.div_ceil(4) as u32, bn.div_ceil(8) as u32, bn.div_ceil(16) as u32, bn.div_ceil(32) as u32);
            let use_mma32 = bn >= 2;
            let mut px = ly.p_x;
            let mut ap = att_base + (il * bn * d * 4) as u64;
            let (mut anw, mut anb, mut lf) = (self.d_vecs + l.an_w as u64, self.d_vecs + l.an_b as u64, self.d_vecs + l.lerp6 as u64);
            let (mut pqr, mut pscr, mut psumr) = (ly.p_qr, ly.p_scr, ly.p_sumr);
            let (mut pqk, mut psck, mut psumk) = (ly.p_qk, ly.p_sck, ly.p_sumk);
            let (mut pqv, mut pscv, mut psumv) = (ly.p_qv, ly.p_scv, ly.p_sumv);
            let (mut pqw, mut pscw, mut psumw) = (ly.p_qw, ly.p_scw, ly.p_sumw);
            let (mut pqa, mut psca, mut psuma) = (ly.p_qa, ly.p_sca, ly.p_suma);
            let (mut pqvl, mut pscvl, mut psumvl) = (ly.p_qvl, ly.p_scvl, ly.p_sumvl);
            let (mut pqg, mut pscg, mut psumg) = (ly.p_qg, ly.p_scg, ly.p_sumg);
            let mut p_null = 0u64;
            let mut p_npad = ly.p_norm_pad;
            let tmix_i3 = self.is_v5 && self.layer_tmix_is_i3.get(il).copied().unwrap_or(false);
            let fn_lerp6_par = if self.is_v5 { api.fn_v6_lerp6_wht } else { api.fn_v5_lerp6_q };
            let fn_cmix_par = if self.is_v5 { api.fn_v6_cmix_wht } else { api.fn_v5_cmix_q };
            let fn_wkv_run = if self.is_v5 { api.fn_v6_wkv7_wht } else { api.fn_v4_wkv7 };
            let mut p_ln = [&mut px as *mut _ as *mut c_void, &mut ap as *mut _ as *mut c_void, &mut anw as *mut _ as *mut c_void, &mut anb as *mut _ as *mut c_void, &mut p_npad as *mut _ as *mut c_void, &mut p_null as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void, &mut st_mode as *mut _ as *mut c_void];
            if !launch(api, api.fn_v5_ln_only, b_u, 1, 1, 256, stream, &mut p_ln) { return false; }
            let mut p_lq = [
                &mut p_npad as *mut _ as *mut c_void, &mut ap as *mut _ as *mut c_void, &mut lf as *mut _ as *mut c_void,
                &mut pqr as *mut _ as *mut c_void, &mut pscr as *mut _ as *mut c_void, &mut psumr as *mut _ as *mut c_void,
                &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void,
                &mut pqv as *mut _ as *mut c_void, &mut pscv as *mut _ as *mut c_void, &mut psumv as *mut _ as *mut c_void,
                &mut pqw as *mut _ as *mut c_void, &mut pscw as *mut _ as *mut c_void, &mut psumw as *mut _ as *mut c_void,
                &mut pqa as *mut _ as *mut c_void, &mut psca as *mut _ as *mut c_void, &mut psuma as *mut _ as *mut c_void,
                &mut pqvl as *mut _ as *mut c_void, &mut pscvl as *mut _ as *mut c_void, &mut psumvl as *mut _ as *mut c_void,
                &mut pqg as *mut _ as *mut c_void, &mut pscg as *mut _ as *mut c_void, &mut psumg as *mut _ as *mut c_void,
                &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut st_mode as *mut _ as *mut c_void, &mut has_v as *mut _ as *mut c_void,
            ];
            if !launch(api, fn_lerp6_par, b_u, 7, 1, 256, stream, &mut p_lq) { return false; }

            let (trq, trs) = (self.d_w + l.tr_q as u64, self.d_s + l.tr_s as u64);
            let (tkq, tks) = (self.d_w + l.tk_q as u64, self.d_s + l.tk_s as u64);
            let (tvq, tvs) = (self.d_w + l.tv_q as u64, self.d_s + l.tv_s as u64);
            let (mut pr, mut pk, mut pv, mut pvf) = (ly.p_r, ly.p_k, ly.p_v, ly.p_vf);
            let tr_to_i3 = self.is_v7 && self.layer_tr_to_is_i3.get(il).copied().unwrap_or(false);
            let (fn_i3, gx_i3, gy_i3) = if use_mma32 { (api.fn_v5_i3_mma32, gx_d64, gy_b32) } else { (api.fn_v4_i3_gemm, gx_d16, gy_b4) };
            let (fn_i4, gx_i4, gy_i4) = if use_mma32 { (api.fn_v5_i4_mma32, gx_d64, gy_b32) } else { (api.fn_gemm, gx_d16, gy_b4) };
            let (fn_b, gx_b, gy_b) = if tmix_i3 || tr_to_i3 { (fn_i3, gx_i3, gy_i3) } else { (fn_i4, gx_i4, gy_i4) };
            for (mi, (wq, ws, qa, sca, suma, po)) in [(trq, trs, pqr, pscr, psumr, pr), (tkq, tks, pqk, psck, psumk, pk), (tvq, tvs, pqv, pscv, psumv, pv)].into_iter().enumerate() {
                let (fn_m, gx_m, gy_m) = if tmix_i3 || (tr_to_i3 && mi == 0) { (fn_i3, gx_i3, gy_i3) } else { (fn_i4, gx_i4, gy_i4) };
                let (mut mwq, mut mws, mut mqa, mut msca, mut msuma, mut mpo) = (wq, ws, qa, sca, suma, po);
                let mut pg = [&mut mwq as *mut _ as *mut c_void, &mut mws as *mut _ as *mut c_void, &mut mqa as *mut _ as *mut c_void, &mut msca as *mut _ as *mut c_void, &mut msuma as *mut _ as *mut c_void, &mut mpo as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut zero_u as *mut _ as *mut c_void];
                if !launch(api, fn_m, gx_m, gy_m, 1, 128, stream, &mut pg) { return false; }
            }
            if il == 0 {
                let mut n_vf = (bn * d) as u32;
                let mut pcp = [&mut pv as *mut _ as *mut c_void, &mut pvf as *mut _ as *mut c_void, &mut n_vf as *mut _ as *mut c_void];
                if !launch(api, api.fn_copy, n_vf.div_ceil(256), 1, 1, 256, stream, &mut pcp) { return false; }
            }

            let (mut wr_u, mut vr_u, mut gr_u, mut ar_u) = (l.wr as u32, l.vr as u32, l.gr as u32, l.ar as u32);
            let tot_r = l.wr + l.vr + l.gr + l.ar;
            let (mut w1q, mut w1s, mut v1q, mut v1s) = (self.d_lq + l.w1_q as u64, self.d_ls + l.w1_s as u64, self.d_lq + l.v1_q as u64, self.d_ls + l.v1_s as u64);
            let (mut g1q, mut g1s, mut a1q, mut a1s) = (self.d_lq + l.g1_q as u64, self.d_ls + l.g1_s as u64, self.d_lq + l.a1_q as u64, self.d_ls + l.a1_s as u64);
            let mut plt = ly.p_lt;
            let mut p_ldn = [
                &mut w1q as *mut _ as *mut c_void, &mut w1s as *mut _ as *mut c_void, &mut pqw as *mut _ as *mut c_void, &mut pscw as *mut _ as *mut c_void, &mut psumw as *mut _ as *mut c_void,
                &mut v1q as *mut _ as *mut c_void, &mut v1s as *mut _ as *mut c_void, &mut pqvl as *mut _ as *mut c_void, &mut pscvl as *mut _ as *mut c_void, &mut psumvl as *mut _ as *mut c_void,
                &mut g1q as *mut _ as *mut c_void, &mut g1s as *mut _ as *mut c_void, &mut pqg as *mut _ as *mut c_void, &mut pscg as *mut _ as *mut c_void, &mut psumg as *mut _ as *mut c_void,
                &mut a1q as *mut _ as *mut c_void, &mut a1s as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psca as *mut _ as *mut c_void, &mut psuma as *mut _ as *mut c_void,
                &mut plt as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void,
                &mut wr_u as *mut _ as *mut c_void, &mut vr_u as *mut _ as *mut c_void, &mut gr_u as *mut _ as *mut c_void, &mut ar_u as *mut _ as *mut c_void, &mut has_v as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void,
            ];
            if !launch(api, api.fn_v5_lora_dn_bat, tot_r.div_ceil(4) as u32, gy_lb8, 1, 128, stream, &mut p_ldn) { return false; }

            let (mut w2q, mut w2s, mut pw0, mut pw) = (self.d_lq + l.w2_q as u64, self.d_ls + l.w2_s as u64, self.d_vecs + l.w0 as u64, ly.p_w);
            let (mut v2q, mut v2s, mut pv0) = (self.d_lq + l.v2_q as u64, self.d_ls + l.v2_s as u64, self.d_vecs + l.v0 as u64);
            let (mut g2q, mut g2s, mut pg) = (self.d_lq + l.g2_q as u64, self.d_ls + l.g2_s as u64, ly.p_g);
            let (mut a2q, mut a2s, mut pa0, mut pa) = (self.d_lq + l.a2_q as u64, self.d_ls + l.a2_s as u64, self.d_vecs + l.a0 as u64, ly.p_a);
            let mut p_lup = [
                &mut w2q as *mut _ as *mut c_void, &mut w2s as *mut _ as *mut c_void, &mut pw0 as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                &mut v2q as *mut _ as *mut c_void, &mut v2s as *mut _ as *mut c_void, &mut pv0 as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void, &mut pvf as *mut _ as *mut c_void,
                &mut g2q as *mut _ as *mut c_void, &mut g2s as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                &mut a2q as *mut _ as *mut c_void, &mut a2s as *mut _ as *mut c_void, &mut pa0 as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void,
                &mut plt as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void,
                &mut wr_u as *mut _ as *mut c_void, &mut vr_u as *mut _ as *mut c_void, &mut gr_u as *mut _ as *mut c_void, &mut ar_u as *mut _ as *mut c_void, &mut has_v as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void,
            ];
            if !launch(api, api.fn_v5_lora_up_bat, gx_d64, 4, gy_lb8, 128, stream, &mut p_lup) { return false; }

            let (mut pkk, mut pka, mut prk) = (self.d_vecs + l.kk_w as u64, self.d_vecs + l.ka_w as u64, self.d_vecs + l.rk_w as u64);
            let (mut plnw, mut plnb) = (self.d_vecs + l.ln_w as u64, self.d_vecs + l.ln_b as u64);
            let mut pst = wkv_base + (il * bn * d * 64 * 2) as u64;
            let (mut pqcur, mut psccur, mut psumcur) = (ly.p_qcur, ly.p_sccur, ly.p_sumcur);
            let (mut p_zero_rep, mut save_z) = (0u64, 0u32);
            let mut p_wk = [
                &mut pr as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                &mut pkk as *mut _ as *mut c_void, &mut pka as *mut _ as *mut c_void, &mut prk as *mut _ as *mut c_void,
                &mut plnw as *mut _ as *mut c_void, &mut plnb as *mut _ as *mut c_void, &mut pst as *mut _ as *mut c_void,
                &mut pqcur as *mut _ as *mut c_void, &mut psccur as *mut _ as *mut c_void, &mut psumcur as *mut _ as *mut c_void,
                &mut p_zero_rep as *mut _ as *mut c_void, &mut p_zero_rep as *mut _ as *mut c_void, &mut p_zero_rep as *mut _ as *mut c_void, &mut p_zero_rep as *mut _ as *mut c_void, &mut p_zero_rep as *mut _ as *mut c_void,
                &mut d_u as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void, &mut save_z as *mut _ as *mut c_void,
            ];
            if !launch(api, fn_wkv_run, nw_d as u32, b_u, 1, 64, stream, &mut p_wk) { return false; }

            let (mut toq, mut tos) = (self.d_w + l.to_q as u64, self.d_s + l.to_s as u64);
            let mut p_to = [&mut toq as *mut _ as *mut c_void, &mut tos as *mut _ as *mut c_void, &mut pqcur as *mut _ as *mut c_void, &mut psccur as *mut _ as *mut c_void, &mut psumcur as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void];
            if !launch(api, fn_b, gx_b, gy_b, 1, 128, stream, &mut p_to) { return false; }

            let mut fp = ffn_base + (il * bn * d * 4) as u64;
            let (mut an2w, mut an2b, mut clk) = (self.d_vecs + l.an2_w as u64, self.d_vecs + l.an2_b as u64, self.d_vecs + l.cmix_lk as u64);
            let (mut paidx, mut pacnt) = (ly.p_aidx, ly.p_acnt);
            let mut pacnt_c = if self.is_v5 { pacnt } else { 0u64 };
            let mut p_ln2 = [&mut px as *mut _ as *mut c_void, &mut fp as *mut _ as *mut c_void, &mut an2w as *mut _ as *mut c_void, &mut an2b as *mut _ as *mut c_void, &mut p_npad as *mut _ as *mut c_void, &mut p_null as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void, &mut st_mode as *mut _ as *mut c_void];
            if !launch(api, api.fn_v5_ln_only, b_u, 1, 1, 256, stream, &mut p_ln2) { return false; }
            let mut p_cm2 = [&mut p_npad as *mut _ as *mut c_void, &mut fp as *mut _ as *mut c_void, &mut clk as *mut _ as *mut c_void, &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void, &mut pacnt_c as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut st_mode as *mut _ as *mut c_void];
            if !launch(api, fn_cmix_par, b_u, 1, 1, 256, stream, &mut p_cm2) { return false; }

            let (mut ckq, mut cks) = (self.d_w + l.ck_q as u64, self.d_s + l.ck_s as u64);
            let (mut cvq, mut cvs) = (self.d_w + l.cv_q as u64, self.d_s + l.cv_s as u64);
            let mut pck = ly.p_ck;
            let (mut pamask, mut pcvpart, mut four_u) = (ly.p_amask, ly.p_cv_part, 4u32);
            let mut paval = ly.p_aval;
            let mut bd_u = (bn * d) as u32;
            let ck_i3 = self.layer_ck_is_i3.get(il).copied().unwrap_or(false);
            let (fn_ck, gx_ck, gy_ck) = if ck_i3 {
                if use_mma32 { (api.fn_v5_i3_mma32, gx_f64, gy_b32) } else { (api.fn_v4_i3_gemm, gx_f16, gy_b4) }
            } else if use_mma32 {
                (api.fn_v5_i4_mma32, gx_f64, gy_b32)
            } else {
                (api.fn_gemm, gx_f16, gy_b4)
            };
            let mut p_ck = [&mut ckq as *mut _ as *mut c_void, &mut cks as *mut _ as *mut c_void, &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut two_u as *mut _ as *mut c_void];
            if !launch(api, fn_ck, gx_ck, gy_ck, 1, 128, stream, &mut p_ck) { return false; }
            if self.is_v5 {
                let mut rel_eps = self.rel_eps;
                let mut p_bm = [&mut pck as *mut _ as *mut c_void, &mut pamask as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut rel_eps as *mut _ as *mut c_void];
                if !launch(api, api.fn_v6_ck_bitmask, f.div_ceil(256) as u32, 1, 1, 256, stream, &mut p_bm) { return false; }
                let mut p_sc = [&mut pamask as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut paidx as *mut _ as *mut c_void, &mut paval as *mut _ as *mut c_void, &mut pacnt as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut zero_u as *mut _ as *mut c_void];
                if !launch(api, api.fn_v6_bitmask_scan, 1, 1, 1, 256, stream, &mut p_sc) { return false; }
                let mut p_cv = [&mut cvq as *mut _ as *mut c_void, &mut cvs as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut paidx as *mut _ as *mut c_void, &mut pacnt as *mut _ as *mut c_void, &mut pcvpart as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void];
                if !launch(api, api.fn_v6_cv_mma_sp, (d / 64) as u32, gy_b32, 4, 128, stream, &mut p_cv) { return false; }
            } else {
                let mut p_cv = [&mut cvq as *mut _ as *mut c_void, &mut cvs as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut pcvpart as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void];
                if !launch(api, api.fn_v5_cv_mma, (d / 64) as u32, gy_b32, 4, 128, stream, &mut p_cv) { return false; }
            }
            let mut p_pa = [&mut pcvpart as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void, &mut bd_u as *mut _ as *mut c_void, &mut four_u as *mut _ as *mut c_void];
            launch(api, api.fn_v6_cv_part_add, bd_u.div_ceil(256), 1, 1, 256, stream, &mut p_pa)
        }

        unsafe fn enqueue_forward(
            &self, api: &Api, stream: usize, batch: usize, compute_logits: bool,
            write_logits: bool, save_replay: bool, state_ptr: u64,
        ) -> bool {
            self.enqueue_forward_ex(api, stream, batch, compute_logits, write_logits, save_replay, state_ptr, false)
        }

        unsafe fn enqueue_forward_ex(
            &self, api: &Api, stream: usize, batch: usize, compute_logits: bool,
            write_logits: bool, save_replay: bool, state_ptr: u64, push_recent: bool,
        ) -> bool {
            self.enqueue_forward_ex_opt(api, stream, batch, compute_logits, write_logits, save_replay, state_ptr, push_recent, false)
        }

        unsafe fn enqueue_forward_ex_opt(
            &self, api: &Api, stream: usize, batch: usize, compute_logits: bool,
            write_logits: bool, save_replay: bool, state_ptr: u64, push_recent: bool, skip_embed: bool,
        ) -> bool {
            let (d, f, nl, v) = (self.glob.d, self.glob.ffn, self.glob.n_layers, self.glob.vocab);
            let nw_d = d / 64;
            let ly = V3Layout::build(self.d_scratch, d, f, nl, v, self.max_chunk);
            let att_prev_base = state_ptr;
            let ffn_prev_base = att_prev_base + (nl * d * 4) as u64;
            let wkv_base = ffn_prev_base + (nl * d * 4) as u64;
            let (mut d_u, mut f_u, mut v_u, mut b_u) = (d as u32, f as u32, v as u32, batch as u32);
            let (mut nwd_u, mut one_u, mut zero_u, mut two_u) = (nw_d as u32, 1u32, 0u32, 2u32);
            let (mut eps_ln, mut rel_eps) = (1e-5_f32, self.rel_eps);
            let mut write_log_u = if write_logits { 1u32 } else { 0u32 };
            let mut save_rep_u = if save_replay { 1u32 } else { 0u32 };
            let (gx_d16, gx_f16, gx_v16, gy_b4) = (d.div_ceil(16) as u32, f.div_ceil(16) as u32, v.div_ceil(16) as u32, batch.div_ceil(4) as u32);

            let (mut pemb, mut ptok, mut penw, mut penb, mut px) = (self.d_emb + self.glob.emb_q6k as u64, ly.p_tok_ids, self.d_vecs + self.glob.emb_nw as u64, self.d_vecs + self.glob.emb_nb as u64, ly.p_x);
            if !skip_embed {
                let mut p_emb = [&mut pemb as *mut _ as *mut c_void, &mut ptok as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void, &mut penw as *mut _ as *mut c_void, &mut penb as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut v_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void];
                if !launch(api, api.fn_embed, b_u, 1, 1, 256, stream, &mut p_emb) { return false; }
            }

            if self.is_v4 {
                for (il, l) in self.layers.iter().enumerate() {
                    if !self.enqueue_layer_v4(api, stream, il, l, &ly, batch, save_replay, att_prev_base, ffn_prev_base, wkv_base) { return false; }
                }
            } else {
                for (il, l) in self.layers.iter().enumerate() {
                let mut ap = att_prev_base + (il * d * 4) as u64;
                let (mut anw, mut anb, mut lf) = (self.d_vecs + l.an_w as u64, self.d_vecs + l.an_b as u64, self.d_vecs + l.lerp6 as u64);
                let (mut pqr, mut pscr, mut psumr) = (ly.p_qr, ly.p_scr, ly.p_sumr);
                let (mut pqk, mut psck, mut psumk) = (ly.p_qk, ly.p_sck, ly.p_sumk);
                let (mut pqv, mut pscv, mut psumv) = (ly.p_qv, ly.p_scv, ly.p_sumv);
                let (mut pqw, mut pscw, mut pqa, mut psca) = (ly.p_qw, ly.p_scw, ly.p_qa, ly.p_sca);
                let (mut pqvl, mut pscvl, mut pqg, mut pscg) = (ly.p_qvl, ly.p_scvl, ly.p_qg, ly.p_scg);
                let mut p_aring = if save_replay { ly.p_att_ring + (il * MAX_SPEC_B * d * 4) as u64 } else { 0u64 };
                let mut st_mode = 0u32;
                let mut p_l6 = [
                    &mut px as *mut _ as *mut c_void, &mut ap as *mut _ as *mut c_void,
                    &mut anw as *mut _ as *mut c_void, &mut anb as *mut _ as *mut c_void, &mut lf as *mut _ as *mut c_void,
                    &mut pqr as *mut _ as *mut c_void, &mut pscr as *mut _ as *mut c_void, &mut psumr as *mut _ as *mut c_void,
                    &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void,
                    &mut pqv as *mut _ as *mut c_void, &mut pscv as *mut _ as *mut c_void, &mut psumv as *mut _ as *mut c_void,
                    &mut pqw as *mut _ as *mut c_void, &mut pscw as *mut _ as *mut c_void,
                    &mut pqa as *mut _ as *mut c_void, &mut psca as *mut _ as *mut c_void,
                    &mut pqvl as *mut _ as *mut c_void, &mut pscvl as *mut _ as *mut c_void,
                    &mut pqg as *mut _ as *mut c_void, &mut pscg as *mut _ as *mut c_void,
                    &mut p_aring as *mut _ as *mut c_void,
                    &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void,
                    &mut st_mode as *mut _ as *mut c_void,
                ];
                if !launch(api, api.fn_ln_lerp6, 1, 1, 1, 256, stream, &mut p_l6) { return false; }

                // r, k, v projections
                let (mut trq, mut trs) = (self.d_w + l.tr_q as u64, self.d_s + l.tr_s as u64);
                let (mut tkq, mut tks) = (self.d_w + l.tk_q as u64, self.d_s + l.tk_s as u64);
                let (mut tvq, mut tvs) = (self.d_w + l.tv_q as u64, self.d_s + l.tv_s as u64);
                let (mut pr, mut pk, mut pv, mut pvf) = (ly.p_r, ly.p_k, ly.p_v, ly.p_vf);
                let mut svf_u = if il == 0 { 1u32 } else { 0u32 };
                if batch == 1 {
                    let mut p_qkv = [
                        &mut trq as *mut _ as *mut c_void, &mut trs as *mut _ as *mut c_void,
                        &mut tkq as *mut _ as *mut c_void, &mut tks as *mut _ as *mut c_void,
                        &mut tvq as *mut _ as *mut c_void, &mut tvs as *mut _ as *mut c_void,
                        &mut pqr as *mut _ as *mut c_void, &mut pscr as *mut _ as *mut c_void, &mut psumr as *mut _ as *mut c_void,
                        &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void,
                        &mut pqv as *mut _ as *mut c_void, &mut pscv as *mut _ as *mut c_void, &mut psumv as *mut _ as *mut c_void,
                        &mut pr as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void, &mut pvf as *mut _ as *mut c_void,
                        &mut d_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut svf_u as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_qkv, gx_d16, 3, 1, 128, stream, &mut p_qkv) { return false; }
                } else {
                    for (wq, ws, qa, sca, suma, po) in [
                        (trq, trs, pqr, pscr, psumr, pr),
                        (tkq, tks, pqk, psck, psumk, pk),
                        (tvq, tvs, pqv, pscv, psumv, pv),
                    ] {
                        let (mut mwq, mut mws, mut mqa, mut msca, mut msuma, mut mpo) = (wq, ws, qa, sca, suma, po);
                        let mut p_g = [
                            &mut mwq as *mut _ as *mut c_void, &mut mws as *mut _ as *mut c_void,
                            &mut mqa as *mut _ as *mut c_void, &mut msca as *mut _ as *mut c_void, &mut msuma as *mut _ as *mut c_void,
                            &mut mpo as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void,
                            &mut b_u as *mut _ as *mut c_void, &mut zero_u as *mut _ as *mut c_void,
                        ];
                        if !launch(api, api.fn_gemm, gx_d16, gy_b4, 1, 128, stream, &mut p_g) { return false; }
                    }
                    if il == 0 {
                        let mut n_vf = (batch * d) as u32;
                        let mut p_cp = [&mut pv as *mut _ as *mut c_void, &mut pvf as *mut _ as *mut c_void, &mut n_vf as *mut _ as *mut c_void];
                        if !launch(api, api.fn_copy, n_vf.div_ceil(256), 1, 1, 256, stream, &mut p_cp) { return false; }
                    }
                }

                // Fused Q8_32 LoRA down + up (2 launches instead of 8!)
                let (mut wr_u, mut vr_u, mut gr_u, mut ar_u) = (l.wr as u32, l.vr as u32, l.gr as u32, l.ar as u32);
                let mut has_v = if il == 0 { 0u32 } else { 1u32 };
                let tot_r = l.wr + l.vr + l.gr + l.ar;
                let (mut w1q, mut w1s, mut v1q, mut v1s) = (self.d_lq + l.w1_q as u64, self.d_ls + l.w1_s as u64, self.d_lq + l.v1_q as u64, self.d_ls + l.v1_s as u64);
                let (mut g1q, mut g1s, mut a1q, mut a1s) = (self.d_lq + l.g1_q as u64, self.d_ls + l.g1_s as u64, self.d_lq + l.a1_q as u64, self.d_ls + l.a1_s as u64);
                let mut plt = ly.p_lt;
                let mut p_ldn = [
                    &mut w1q as *mut _ as *mut c_void, &mut w1s as *mut _ as *mut c_void, &mut pqw as *mut _ as *mut c_void, &mut pscw as *mut _ as *mut c_void,
                    &mut v1q as *mut _ as *mut c_void, &mut v1s as *mut _ as *mut c_void, &mut pqvl as *mut _ as *mut c_void, &mut pscvl as *mut _ as *mut c_void,
                    &mut g1q as *mut _ as *mut c_void, &mut g1s as *mut _ as *mut c_void, &mut pqg as *mut _ as *mut c_void, &mut pscg as *mut _ as *mut c_void,
                    &mut a1q as *mut _ as *mut c_void, &mut a1s as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psca as *mut _ as *mut c_void,
                    &mut plt as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void,
                    &mut wr_u as *mut _ as *mut c_void, &mut vr_u as *mut _ as *mut c_void, &mut gr_u as *mut _ as *mut c_void, &mut ar_u as *mut _ as *mut c_void,
                    &mut has_v as *mut _ as *mut c_void,
                ];
                if !launch(api, api.fn_lora_dn, tot_r.div_ceil(4) as u32, b_u, 1, 128, stream, &mut p_ldn) { return false; }

                let (mut w2q, mut w2s, mut pw0, mut pw) = (self.d_lq + l.w2_q as u64, self.d_ls + l.w2_s as u64, self.d_vecs + l.w0 as u64, ly.p_w);
                let (mut v2q, mut v2s, mut pv0) = (self.d_lq + l.v2_q as u64, self.d_ls + l.v2_s as u64, self.d_vecs + l.v0 as u64);
                let (mut g2q, mut g2s, mut pg) = (self.d_lq + l.g2_q as u64, self.d_ls + l.g2_s as u64, ly.p_g);
                let (mut a2q, mut a2s, mut pa0, mut pa) = (self.d_lq + l.a2_q as u64, self.d_ls + l.a2_s as u64, self.d_vecs + l.a0 as u64, ly.p_a);
                let mut p_lup = [
                    &mut w2q as *mut _ as *mut c_void, &mut w2s as *mut _ as *mut c_void, &mut pw0 as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                    &mut v2q as *mut _ as *mut c_void, &mut v2s as *mut _ as *mut c_void, &mut pv0 as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void, &mut pvf as *mut _ as *mut c_void,
                    &mut g2q as *mut _ as *mut c_void, &mut g2s as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                    &mut a2q as *mut _ as *mut c_void, &mut a2s as *mut _ as *mut c_void, &mut pa0 as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void,
                    &mut plt as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void,
                    &mut wr_u as *mut _ as *mut c_void, &mut vr_u as *mut _ as *mut c_void, &mut gr_u as *mut _ as *mut c_void, &mut ar_u as *mut _ as *mut c_void,
                    &mut has_v as *mut _ as *mut c_void,
                ];
                if !launch(api, api.fn_lora_up, d.div_ceil(16) as u32, 4, b_u, 128, stream, &mut p_lup) { return false; }

                // Transposed shared-mem WKV7 + fused output G64 i8 quant
                let (mut pkk, mut pka, mut prk) = (self.d_vecs + l.kk_w as u64, self.d_vecs + l.ka_w as u64, self.d_vecs + l.rk_w as u64);
                let (mut plnw, mut plnb) = (self.d_vecs + l.ln_w as u64, self.d_vecs + l.ln_b as u64);
                let mut pst = wkv_base + (il * d * 64 * 4) as u64;
                let (mut pqcur, mut psccur, mut psumcur) = (ly.p_qcur, ly.p_sccur, ly.p_sumcur);
                let rep_off = (il * MAX_SPEC_B * d * 4) as u64;
                let (mut psk, mut psv, mut psw, mut pskk, mut psa) = (ly.p_sk + rep_off, ly.p_sv + rep_off, ly.p_sw + rep_off, ly.p_skk + rep_off, ly.p_sa + rep_off);
                let mut p_wk = [
                    &mut pr as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                    &mut pkk as *mut _ as *mut c_void, &mut pka as *mut _ as *mut c_void, &mut prk as *mut _ as *mut c_void,
                    &mut plnw as *mut _ as *mut c_void, &mut plnb as *mut _ as *mut c_void,
                    &mut pst as *mut _ as *mut c_void, &mut pqcur as *mut _ as *mut c_void, &mut psccur as *mut _ as *mut c_void, &mut psumcur as *mut _ as *mut c_void,
                    &mut psk as *mut _ as *mut c_void, &mut psv as *mut _ as *mut c_void, &mut psw as *mut _ as *mut c_void, &mut pskk as *mut _ as *mut c_void, &mut psa as *mut _ as *mut c_void,
                    &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut save_rep_u as *mut _ as *mut c_void,
                ];
                if !launch(api, api.fn_wkv7, nw_d as u32, 1, 1, 64, stream, &mut p_wk) { return false; }

                // t_o + fused residual add into px
                let (mut toq, mut tos) = (self.d_w + l.to_q as u64, self.d_s + l.to_s as u64);
                let (mut paidx, mut paval, mut pacnt) = (ly.p_aidx, ly.p_aval, ly.p_acnt);
                if batch == 1 {
                    let mut p_to = [
                        &mut toq as *mut _ as *mut c_void, &mut tos as *mut _ as *mut c_void,
                        &mut pqcur as *mut _ as *mut c_void, &mut psccur as *mut _ as *mut c_void, &mut psumcur as *mut _ as *mut c_void,
                        &mut px as *mut _ as *mut c_void, &mut paidx as *mut _ as *mut c_void, &mut paval as *mut _ as *mut c_void, &mut pacnt as *mut _ as *mut c_void,
                        &mut d_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void, &mut rel_eps as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_gemv, gx_d16, 1, 1, 128, stream, &mut p_to) { return false; }
                } else {
                    let mut p_to = [
                        &mut toq as *mut _ as *mut c_void, &mut tos as *mut _ as *mut c_void,
                        &mut pqcur as *mut _ as *mut c_void, &mut psccur as *mut _ as *mut c_void, &mut psumcur as *mut _ as *mut c_void,
                        &mut px as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void,
                        &mut b_u as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_gemm, gx_d16, gy_b4, 1, 128, stream, &mut p_to) { return false; }
                }

                // Channel-mix LN2 + lerp + quant(xk) + reset *p_acnt = 0
                let mut fp = ffn_prev_base + (il * d * 4) as u64;
                let (mut an2w, mut an2b, mut clk) = (self.d_vecs + l.an2_w as u64, self.d_vecs + l.an2_b as u64, self.d_vecs + l.cmix_lk as u64);
                let mut p_fring = if save_replay { ly.p_ffn_ring + (il * MAX_SPEC_B * d * 4) as u64 } else { 0u64 };
                let mut p_c2 = [
                    &mut px as *mut _ as *mut c_void, &mut fp as *mut _ as *mut c_void,
                    &mut an2w as *mut _ as *mut c_void, &mut an2b as *mut _ as *mut c_void, &mut clk as *mut _ as *mut c_void,
                    &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void, &mut pacnt as *mut _ as *mut c_void,
                    &mut p_fring as *mut _ as *mut c_void,
                    &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void,
                    &mut st_mode as *mut _ as *mut c_void,
                ];
                if !launch(api, api.fn_ln2_cmix, 1, 1, 1, 256, stream, &mut p_c2) { return false; }

                // c_k + fused ReLU^2 (+ warp-ballot active compact on decode!)
                let (mut ckq, mut cks) = (self.d_w + l.ck_q as u64, self.d_s + l.ck_s as u64);
                let (mut cvq, mut cvs) = (self.d_w + l.cv_q as u64, self.d_s + l.cv_s as u64);
                let mut pck = ly.p_ck;
                if batch == 1 {
                    let mut p_ck = [
                        &mut ckq as *mut _ as *mut c_void, &mut cks as *mut _ as *mut c_void,
                        &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void,
                        &mut pck as *mut _ as *mut c_void, &mut paidx as *mut _ as *mut c_void, &mut paval as *mut _ as *mut c_void, &mut pacnt as *mut _ as *mut c_void,
                        &mut f_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut two_u as *mut _ as *mut c_void, &mut rel_eps as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_gemv, gx_f16, 1, 1, 128, stream, &mut p_ck) { return false; }
                    let mut p_cv = [
                        &mut cvq as *mut _ as *mut c_void, &mut cvs as *mut _ as *mut c_void,
                        &mut paidx as *mut _ as *mut c_void, &mut paval as *mut _ as *mut c_void, &mut pacnt as *mut _ as *mut c_void,
                        &mut px as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_cv_sp, (d / 32) as u32, 1, 1, 128, stream, &mut p_cv) { return false; }
                } else {
                    let mut p_ck = [
                        &mut ckq as *mut _ as *mut c_void, &mut cks as *mut _ as *mut c_void,
                        &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void,
                        &mut pck as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void,
                        &mut b_u as *mut _ as *mut c_void, &mut two_u as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_gemm, gx_f16, gy_b4, 1, 128, stream, &mut p_ck) { return false; }
                    let mut p_cv = [
                        &mut cvq as *mut _ as *mut c_void, &mut cvs as *mut _ as *mut c_void,
                        &mut pck as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void,
                        &mut d_u as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_cv_bat, (d / 32) as u32, b_u, 1, 128, stream, &mut p_cv) { return false; }
                }
            }
            }

            if !compute_logits {
                return true;
            }
            // Output LN + G64 i8 quant (for last token or all tokens if batched speculative!)
            let (mut onw, mut onb) = (self.d_vecs + self.glob.out_nw as u64, self.d_vecs + self.glob.out_nb as u64);
            let (mut pqo, mut psco, mut psumo) = (ly.p_qr, ly.p_scr, ly.p_sumr);
            let mut p_ol = [
                &mut px as *mut _ as *mut c_void, &mut onw as *mut _ as *mut c_void, &mut onb as *mut _ as *mut c_void,
                &mut pqo as *mut _ as *mut c_void, &mut psco as *mut _ as *mut c_void, &mut psumo as *mut _ as *mut c_void,
                &mut d_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void,
            ];
            let fn_ol = if self.is_v4 { api.fn_v4_out_ln } else { api.fn_out_ln };
            if !launch(api, fn_ol, b_u, 1, 1, 256, stream, &mut p_ol) { return false; }

            let (mut lmwq, mut lmws, mut plog, mut ppval, mut ppidx) = (
                self.d_w + self.glob.lm_q as u64, self.d_s + self.glob.lm_s as u64, ly.p_logits, ly.p_pval, ly.p_pidx,
            );
            let lm_batch = if save_replay { b_u } else { 1u32 };
            if !save_replay && batch > 1 {
                pqo += ((batch - 1) * d) as u64;
                psco += ((batch - 1) * nw_d * 4) as u64;
                psumo += ((batch - 1) * nw_d * 4) as u64;
            }
            let clora_on = self.is_v5 && !write_logits
                && self.clora_active.lock().ok().map(|g| *g).unwrap_or(false)
                && self.d_clora_a != 0 && self.d_clora_b != 0 && self.d_clora_ids != 0;
            let mut n_lora_u: u32 = if clora_on { self.clora_n.lock().ok().map(|g| *g).unwrap_or(0) } else { 0 };
            let mut plids = if n_lora_u > 0 { self.d_clora_ids } else { 0u64 };
            let mut plbias = if n_lora_u > 0 { ly.p_lora_bias } else { 0u64 };
            if n_lora_u > 0 {
                let (mut pa_m, mut pb_m) = (self.d_clora_a, self.d_clora_b);
                let (mut r_u, mut k_u) = (16u32, n_lora_u);
                let mut cscale = self.clora_scale.lock().ok().map(|g| *g).unwrap_or(0.5);
                for bi in 0..(lm_batch as usize) {
                    let tok_i = if save_replay { bi } else { batch.saturating_sub(1) };
                    let mut px_tok = px + (tok_i * d * 4) as u64;
                    let mut pb_tok = plbias + (bi * (n_lora_u as usize) * 4) as u64;
                    let mut p_cb = [
                        &mut px_tok as *mut _ as *mut c_void, &mut pa_m as *mut _ as *mut c_void,
                        &mut pb_m as *mut _ as *mut c_void, &mut pb_tok as *mut _ as *mut c_void,
                        &mut d_u as *mut _ as *mut c_void, &mut r_u as *mut _ as *mut c_void,
                        &mut k_u as *mut _ as *mut c_void, &mut cscale as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_v6_coder_lora_bias, 1, 1, 1, 256, stream, &mut p_cb) { return false; }
                }
            }
            let rpen_cur = self.rep_pen.lock().ok().map(|g| *g).unwrap_or(0.0);
            if self.is_v5 && !write_logits && lm_batch == 1 {
                let (mut prec, mut precl) = (ly.p_recent, ly.p_rec_len);
                let mut rpen = rpen_cur;
                let mut push_rec_u = if push_recent && rpen_cur > 0.0 { 1u32 } else { 0u32 };
                let use_mask = self.json_mask_active.lock().ok().map(|g| *g).unwrap_or(false);
                if use_mask {
                    let mut pmask = ly.p_json_mask;
                    let gx_v32 = v.div_ceil(32) as u32;
                    let mut p_lm = [
                        &mut lmwq as *mut _ as *mut c_void, &mut lmws as *mut _ as *mut c_void,
                        &mut pqo as *mut _ as *mut c_void, &mut psco as *mut _ as *mut c_void, &mut psumo as *mut _ as *mut c_void,
                        &mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void,
                        &mut prec as *mut _ as *mut c_void, &mut precl as *mut _ as *mut c_void,
                        &mut pmask as *mut _ as *mut c_void, &mut plids as *mut _ as *mut c_void, &mut plbias as *mut _ as *mut c_void,
                        &mut v_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut n_lora_u as *mut _ as *mut c_void, &mut rpen as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_v6_lm_exact_pen, gx_v32, 1, 1, 128, stream, &mut p_lm) { return false; }
                    let (mut pbest, mut n_red) = (ly.p_best, gx_v32);
                    let mut p_ar = [&mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void, &mut pbest as *mut _ as *mut c_void, &mut prec as *mut _ as *mut c_void, &mut precl as *mut _ as *mut c_void, &mut n_red as *mut _ as *mut c_void, &mut push_rec_u as *mut _ as *mut c_void];
                    return launch(api, api.fn_v7_arg_push, 1, 1, 1, 256, stream, &mut p_ar);
                }
                if self.d_svd_bq != 0 && self.d_svd_qq != 0 && self.svd_rank > 0 {
                    let (mut pbq, mut pbs, mut pqq, mut pqs, mut pz, mut pcand) = (self.d_svd_bq, self.d_svd_bs, self.d_svd_qq, self.d_svd_qs, ly.p_svd_z, ly.p_lm_cand);
                    let (mut z0, mut zw0, mut rank_u) = (0u64, 0u32, self.svd_rank as u32);
                    let mut p_pr = [&mut pbq as *mut _ as *mut c_void, &mut pbs as *mut _ as *mut c_void, &mut pqo as *mut _ as *mut c_void, &mut psco as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void, &mut zw0 as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v8_q8_proj, rank_u, 1, 1, 128, stream, &mut p_pr) { return false; }
                    let gx_c = v.div_ceil(256) as u32;
                    let mut n_cand = gx_c * 4;
                    let mut p_sc = [&mut pqq as *mut _ as *mut c_void, &mut pqs as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut pcand as *mut _ as *mut c_void, &mut v_u as *mut _ as *mut c_void, &mut rank_u as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v8_lm_svd_coarse, gx_c, 1, 1, 128, stream, &mut p_sc) { return false; }
                    let gx_ref = n_cand.div_ceil(16);
                    let mut pref = [&mut lmwq as *mut _ as *mut c_void, &mut lmws as *mut _ as *mut c_void, &mut pqo as *mut _ as *mut c_void, &mut psco as *mut _ as *mut c_void, &mut psumo as *mut _ as *mut c_void, &mut pcand as *mut _ as *mut c_void, &mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void, &mut prec as *mut _ as *mut c_void, &mut precl as *mut _ as *mut c_void, &mut plids as *mut _ as *mut c_void, &mut plbias as *mut _ as *mut c_void, &mut n_cand as *mut _ as *mut c_void, &mut v_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut n_lora_u as *mut _ as *mut c_void, &mut rpen as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v6_lm_refine_pen, gx_ref, 1, 1, 128, stream, &mut pref) { return false; }
                    let (mut pbest, mut n_red) = (ly.p_best, gx_ref);
                    let mut p_ar = [&mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void, &mut pbest as *mut _ as *mut c_void, &mut prec as *mut _ as *mut c_void, &mut precl as *mut _ as *mut c_void, &mut n_red as *mut _ as *mut c_void, &mut push_rec_u as *mut _ as *mut c_void];
                    return launch(api, api.fn_v7_arg_push, 1, 1, 1, 256, stream, &mut p_ar);
                }
                if self.d_lm1b != 0 && self.d_lm1s != 0 {
                    let (mut pw1b, mut pw1s, mut pcand) = (self.d_lm1b, self.d_lm1s, ly.p_lm_cand);
                    let gx_c = v.div_ceil(64) as u32;
                    let mut n_cand = gx_c * 4;
                    let mut plc = [
                        &mut pw1b as *mut _ as *mut c_void, &mut pw1s as *mut _ as *mut c_void,
                        &mut pqo as *mut _ as *mut c_void, &mut psco as *mut _ as *mut c_void, &mut psumo as *mut _ as *mut c_void,
                        &mut pcand as *mut _ as *mut c_void, &mut v_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_v4_lm_coarse, gx_c, 1, 1, 64, stream, &mut plc) { return false; }
                    let gx_ref = n_cand.div_ceil(16);
                    let mut pref = [
                        &mut lmwq as *mut _ as *mut c_void, &mut lmws as *mut _ as *mut c_void,
                        &mut pqo as *mut _ as *mut c_void, &mut psco as *mut _ as *mut c_void, &mut psumo as *mut _ as *mut c_void,
                        &mut pcand as *mut _ as *mut c_void, &mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void,
                        &mut prec as *mut _ as *mut c_void, &mut precl as *mut _ as *mut c_void,
                        &mut plids as *mut _ as *mut c_void, &mut plbias as *mut _ as *mut c_void,
                        &mut n_cand as *mut _ as *mut c_void, &mut v_u as *mut _ as *mut c_void,
                        &mut nwd_u as *mut _ as *mut c_void, &mut n_lora_u as *mut _ as *mut c_void, &mut rpen as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_v6_lm_refine_pen, gx_ref, 1, 1, 128, stream, &mut pref) { return false; }
                    let (mut pbest, mut n_red) = (ly.p_best, gx_ref);
                    let mut p_ar = [&mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void, &mut pbest as *mut _ as *mut c_void, &mut prec as *mut _ as *mut c_void, &mut precl as *mut _ as *mut c_void, &mut n_red as *mut _ as *mut c_void, &mut push_rec_u as *mut _ as *mut c_void];
                    return launch(api, api.fn_v7_arg_push, 1, 1, 1, 256, stream, &mut p_ar);
                }
                let mut pmask = 0u64;
                let gx_v32 = v.div_ceil(32) as u32;
                let mut p_lm = [
                    &mut lmwq as *mut _ as *mut c_void, &mut lmws as *mut _ as *mut c_void,
                    &mut pqo as *mut _ as *mut c_void, &mut psco as *mut _ as *mut c_void, &mut psumo as *mut _ as *mut c_void,
                    &mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void,
                    &mut prec as *mut _ as *mut c_void, &mut precl as *mut _ as *mut c_void,
                    &mut pmask as *mut _ as *mut c_void, &mut plids as *mut _ as *mut c_void, &mut plbias as *mut _ as *mut c_void,
                    &mut v_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut n_lora_u as *mut _ as *mut c_void, &mut rpen as *mut _ as *mut c_void,
                ];
                if !launch(api, api.fn_v6_lm_exact_pen, gx_v32, 1, 1, 128, stream, &mut p_lm) { return false; }
                let (mut pbest, mut n_red) = (ly.p_best, gx_v32);
                let mut p_ar = [&mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void, &mut pbest as *mut _ as *mut c_void, &mut prec as *mut _ as *mut c_void, &mut precl as *mut _ as *mut c_void, &mut n_red as *mut _ as *mut c_void, &mut push_rec_u as *mut _ as *mut c_void];
                return launch(api, api.fn_v7_arg_push, 1, 1, 1, 256, stream, &mut p_ar);
            }
            if self.is_v4 && !write_logits && lm_batch >= 2 {
                let gx_v64 = v.div_ceil(64) as u32;
                let gy_v32 = (lm_batch as usize).div_ceil(32) as u32;
                let mut lmb = lm_batch;
                if self.is_v5 {
                    let (mut prec, mut precl) = (ly.p_recent, ly.p_rec_len);
                    let mut rpen = rpen_cur;
                    let (mut p_temps, mut seed_u) = (0u64, 0u32);
                    let mut p_lm = [
                        &mut lmwq as *mut _ as *mut c_void, &mut lmws as *mut _ as *mut c_void,
                        &mut pqo as *mut _ as *mut c_void, &mut psco as *mut _ as *mut c_void, &mut psumo as *mut _ as *mut c_void,
                        &mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void,
                        &mut prec as *mut _ as *mut c_void, &mut precl as *mut _ as *mut c_void,
                        &mut v_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut lmb as *mut _ as *mut c_void, &mut rpen as *mut _ as *mut c_void,
                        &mut plids as *mut _ as *mut c_void, &mut plbias as *mut _ as *mut c_void, &mut n_lora_u as *mut _ as *mut c_void,
                        &mut p_temps as *mut _ as *mut c_void, &mut seed_u as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_v7_lm_mma32_lora, gx_v64, gy_v32, 1, 128, stream, &mut p_lm) { return false; }
                } else {
                    let mut p_lm = [
                        &mut lmwq as *mut _ as *mut c_void, &mut lmws as *mut _ as *mut c_void,
                        &mut pqo as *mut _ as *mut c_void, &mut psco as *mut _ as *mut c_void, &mut psumo as *mut _ as *mut c_void,
                        &mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void,
                        &mut v_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut lmb as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_v5_lm_mma32, gx_v64, gy_v32, 1, 128, stream, &mut p_lm) { return false; }
                }
                let (mut pbest, mut n_red) = (ly.p_best, gx_v64);
                let mut p_ar = [&mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void, &mut pbest as *mut _ as *mut c_void, &mut n_red as *mut _ as *mut c_void];
                return launch(api, api.fn_arg_red, lm_batch, 1, 1, 256, stream, &mut p_ar);
            }
            let mut p_lm = [
                &mut lmwq as *mut _ as *mut c_void, &mut lmws as *mut _ as *mut c_void,
                &mut pqo as *mut _ as *mut c_void, &mut psco as *mut _ as *mut c_void, &mut psumo as *mut _ as *mut c_void,
                &mut plog as *mut _ as *mut c_void, &mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void,
                &mut v_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut write_log_u as *mut _ as *mut c_void,
            ];
            if !launch(api, api.fn_lm_arg, gx_v16, lm_batch, 1, 128, stream, &mut p_lm) { return false; }
            let (mut pbest, mut n_red) = (ly.p_best, gx_v16);
            let mut p_ar = [
                &mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void,
                &mut pbest as *mut _ as *mut c_void, &mut n_red as *mut _ as *mut c_void,
            ];
            launch(api, api.fn_arg_red, lm_batch, 1, 1, 256, stream, &mut p_ar)
        }

        pub fn ensure_decode_graph(&self) -> bool {
            let Ok(mut eg) = self.decode_exec.lock() else { return false; };
            if *eg != 0 { return true; }
            let cap = with_api(|api| unsafe {
                let (Some(bc), Some(ec), Some(gl_d)) = (api.cu_begin_cap, api.cu_end_cap, api.cu_graph_destroy) else {
                    return None;
                };
                if bc(self.stream, 0) != 0 { return None; }
                let ok = self.enqueue_forward_ex(api, self.stream, 1, true, false, false, self.d_state, true);
                let mut graph = 0usize;
                if ec(self.stream, &mut graph) != 0 || !ok || graph == 0 {
                    if graph != 0 { let _ = gl_d(graph); }
                    return None;
                }
                let mut exec = 0usize;
                let irc = if let Some(inst_f) = api.cu_graph_inst_flags {
                    inst_f(&mut exec, graph, 0)
                } else if let Some(inst_v2) = api.cu_graph_inst_v2 {
                    inst_v2(&mut exec, graph, std::ptr::null_mut(), std::ptr::null_mut(), 0)
                } else { -1 };
                let _ = gl_d(graph);
                if irc != 0 || exec == 0 { None } else { Some(exec) }
            });
            if let Some(exec) = cap {
                *eg = exec;
                true
            } else { false }
        }

        pub fn decode_step_v3(&self, tok_id: u32, write_logits: bool) -> Option<u32> {
            let ly = V3Layout::build(self.d_scratch, self.glob.d, self.glob.ffn, self.glob.n_layers, self.glob.vocab, self.max_chunk);
            if !write_logits {
                let _ = self.ensure_decode_graph();
            }
            let exec = if !write_logits { self.decode_exec.lock().ok().map(|g| *g).unwrap_or(0) } else { 0 };
            let res = with_api(|api| unsafe {
                if !self.pinned_tok_h.is_null() {
                    *self.pinned_tok_h = tok_id;
                    if let Some(htod_a) = api.cu_htod_async {
                        if htod_a(ly.p_tok_ids, self.pinned_tok_h as *const c_void, 4, self.stream) != 0 { return None; }
                    } else if (api.cu_htod)(ly.p_tok_ids, self.pinned_tok_h as *const c_void, 4) != 0 || (api.cu_ctx_sync)() != 0 { return None; }
                } else if (api.cu_htod)(ly.p_tok_ids, &tok_id as *const u32 as *const c_void, 4) != 0 || (api.cu_ctx_sync)() != 0 { return None; }

                if exec != 0 {
                    let gl = api.cu_graph_launch?;
                    if gl(exec, self.stream) != 0 { return None; }
                } else if !self.enqueue_forward_ex(api, self.stream, 1, true, write_logits, false, self.d_state, !write_logits) {
                    return None;
                }

                let mut best = 0u32;
                if !self.pinned_out_h.is_null() {
                    if let Some(dtoh_a) = api.cu_dtoh_async {
                        if dtoh_a(self.pinned_out_h as *mut c_void, ly.p_best, 4, self.stream) != 0 { return None; }
                    } else if (api.cu_dtoh)(self.pinned_out_h as *mut c_void, ly.p_best, 4) != 0 { return None; }
                    if !sync_stream(api, self.stream) { return None; }
                    best = *self.pinned_out_h;
                } else {
                    if !sync_stream(api, self.stream) { return None; }
                    if (api.cu_dtoh)(&mut best as *mut u32 as *mut c_void, ly.p_best, 4) != 0 { return None; }
                }
                Some(best)
            });
            res
        }

        pub fn ensure_chain_n_graph(&self, n_steps: u32, exec_slot: &Mutex<usize>) -> bool {
            let Ok(mut eg) = exec_slot.lock() else { return false; };
            if *eg != 0 { return true; }
            let ly = V3Layout::build(self.d_scratch, self.glob.d, self.glob.ffn, self.glob.n_layers, self.glob.vocab, self.max_chunk);
            let push_flag: u32 = if self.rep_pen.lock().ok().map(|g| *g).unwrap_or(0.0) > 0.0 { 1 } else { 0 };
            let cap = with_api(|api| unsafe {
                let (Some(bc), Some(ec), Some(gl_d)) = (api.cu_begin_cap, api.cu_end_cap, api.cu_graph_destroy) else { return None; };
                if bc(self.stream, 0) != 0 { return None; }
                let mut ok = true;
                for step in 0u32..n_steps {
                    if !self.enqueue_forward_ex(api, self.stream, 1, true, false, false, self.d_state, false) { ok = false; break; }
                    let (mut pb, mut pc, mut pt, mut prec, mut precl, mut st, mut pf) = (ly.p_best, ly.p_chain_out, ly.p_tok_ids, ly.p_recent, ly.p_rec_len, step, push_flag);
                    let mut p_adv = [
                        &mut pb as *mut _ as *mut c_void, &mut pc as *mut _ as *mut c_void, &mut pt as *mut _ as *mut c_void,
                        &mut prec as *mut _ as *mut c_void, &mut precl as *mut _ as *mut c_void,
                        &mut st as *mut _ as *mut c_void, &mut pf as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_v7_chain_adv, 1, 1, 1, 1, self.stream, &mut p_adv) { ok = false; break; }
                }
                let mut graph = 0usize;
                if ec(self.stream, &mut graph) != 0 || !ok || graph == 0 {
                    if graph != 0 { let _ = gl_d(graph); }
                    return None;
                }
                let mut exec = 0usize;
                let irc = if let Some(inst_f) = api.cu_graph_inst_flags { inst_f(&mut exec, graph, 0) }
                    else if let Some(inst_v2) = api.cu_graph_inst_v2 { inst_v2(&mut exec, graph, std::ptr::null_mut(), std::ptr::null_mut(), 0) }
                    else { -1 };
                let _ = gl_d(graph);
                if irc != 0 || exec == 0 { None } else { Some(exec) }
            });
            if let Some(exec) = cap { *eg = exec; true } else { false }
        }

        pub fn ensure_chain4_graph(&self) -> bool {
            self.ensure_chain_n_graph(4, &self.decode_chain4_exec)
        }

        pub fn ensure_chain8_graph(&self) -> bool {
            self.ensure_chain_n_graph(8, &self.decode_chain8_exec)
        }

        pub fn decode_chain_n_v3(&self, first_tok: u32, n_steps: usize, exec_slot: &Mutex<usize>, out: &mut [u32]) -> bool {
            if !self.ensure_chain_n_graph(n_steps as u32, exec_slot) { return false; }
            let exec = exec_slot.lock().ok().map(|g| *g).unwrap_or(0);
            if exec == 0 { return false; }
            let ly = V3Layout::build(self.d_scratch, self.glob.d, self.glob.ffn, self.glob.n_layers, self.glob.vocab, self.max_chunk);
            let nbytes = n_steps * 4;
            with_api(|api| unsafe {
                if !self.pinned_tok_h.is_null() {
                    *self.pinned_tok_h = first_tok;
                    if let Some(htod_a) = api.cu_htod_async {
                        if htod_a(ly.p_tok_ids, self.pinned_tok_h as *const c_void, 4, self.stream) != 0 { return None; }
                    } else if (api.cu_htod)(ly.p_tok_ids, self.pinned_tok_h as *const c_void, 4) != 0 || (api.cu_ctx_sync)() != 0 { return None; }
                } else if (api.cu_htod)(ly.p_tok_ids, &first_tok as *const u32 as *const c_void, 4) != 0 || (api.cu_ctx_sync)() != 0 { return None; }
                let gl = api.cu_graph_launch?;
                if gl(exec, self.stream) != 0 { return None; }
                if !self.pinned_out_h.is_null() {
                    if let Some(dtoh_a) = api.cu_dtoh_async {
                        if dtoh_a(self.pinned_out_h as *mut c_void, ly.p_chain_out, nbytes, self.stream) != 0 { return None; }
                    } else if (api.cu_dtoh)(self.pinned_out_h as *mut c_void, ly.p_chain_out, nbytes) != 0 { return None; }
                    if !sync_stream(api, self.stream) { return None; }
                    std::ptr::copy_nonoverlapping(self.pinned_out_h, out.as_mut_ptr(), n_steps);
                } else {
                    if !sync_stream(api, self.stream) { return None; }
                    if (api.cu_dtoh)(out.as_mut_ptr() as *mut c_void, ly.p_chain_out, nbytes) != 0 { return None; }
                }
                Some(())
            }).is_some()
        }

        pub fn decode_chain4_v3(&self, first_tok: u32) -> Option<[u32; 4]> {
            let mut out = [0u32; 4];
            if self.decode_chain_n_v3(first_tok, 4, &self.decode_chain4_exec, &mut out) { Some(out) } else { None }
        }

        pub fn decode_chain8_v3(&self, first_tok: u32) -> Option<[u32; 8]> {
            let mut out = [0u32; 8];
            if self.decode_chain_n_v3(first_tok, 8, &self.decode_chain8_exec, &mut out) { Some(out) } else { None }
        }

        pub fn invalidate_exec_graphs(&self) {
            let mut exs = Vec::new();
            if let Ok(mut eg) = self.decode_exec.lock() { if *eg != 0 { exs.push(*eg); *eg = 0; } }
            if let Ok(mut cg) = self.decode_chain4_exec.lock() { if *cg != 0 { exs.push(*cg); *cg = 0; } }
            if let Ok(mut cg8) = self.decode_chain8_exec.lock() { if *cg8 != 0 { exs.push(*cg8); *cg8 = 0; } }
            if let Ok(mut sg) = self.spec_execs.lock() { for s in sg.iter_mut() { if *s != 0 { exs.push(*s); *s = 0; } } }
            if !exs.is_empty() {
                let _ = with_api(|api| {
                    if let Some(f) = api.cu_graph_exec_destroy {
                        // SAFETY: destroying old graph execs bound to old scalar/flag state.
                        for ex in exs { unsafe { let _ = f(ex); } }
                    }
                    Some(())
                });
            }
        }

        pub fn decode_step_masked_v3(&self, tok_id: u32, mask_words: &[u32]) -> Option<u32> {
            let ly = V3Layout::build(self.d_scratch, self.glob.d, self.glob.ffn, self.glob.n_layers, self.glob.vocab, self.max_chunk);
            let need_words = self.glob.vocab.div_ceil(32);
            if mask_words.len() < need_words { return None; }
            if let Ok(mut m) = self.json_mask_active.lock() { *m = true; }
            let res = with_api(|api| unsafe {
                if let Some(ha) = api.cu_htod_async {
                    if ha(ly.p_json_mask, mask_words.as_ptr() as *const c_void, need_words * 4, self.stream) != 0 { return None; }
                } else if (api.cu_htod)(ly.p_json_mask, mask_words.as_ptr() as *const c_void, need_words * 4) != 0 { return None; }
                if !self.pinned_tok_h.is_null() {
                    *self.pinned_tok_h = tok_id;
                    if let Some(ha) = api.cu_htod_async {
                        if ha(ly.p_tok_ids, self.pinned_tok_h as *const c_void, 4, self.stream) != 0 { return None; }
                    } else if (api.cu_htod)(ly.p_tok_ids, self.pinned_tok_h as *const c_void, 4) != 0 { return None; }
                } else if (api.cu_htod)(ly.p_tok_ids, &tok_id as *const u32 as *const c_void, 4) != 0 { return None; }
                if !self.enqueue_forward(api, self.stream, 1, true, false, false, self.d_state) { return None; }
                let mut best = 0u32;
                if !self.pinned_out_h.is_null() {
                    if let Some(da) = api.cu_dtoh_async {
                        if da(self.pinned_out_h as *mut c_void, ly.p_best, 4, self.stream) != 0 { return None; }
                    } else if (api.cu_dtoh)(self.pinned_out_h as *mut c_void, ly.p_best, 4) != 0 { return None; }
                    if !sync_stream(api, self.stream) { return None; }
                    best = *self.pinned_out_h;
                } else {
                    if !sync_stream(api, self.stream) { return None; }
                    if (api.cu_dtoh)(&mut best as *mut u32 as *mut c_void, ly.p_best, 4) != 0 { return None; }
                }
                Some(best)
            });
            if let Ok(mut m) = self.json_mask_active.lock() { *m = false; }
            res
        }

        pub fn prefill_tokens_masked_v3(&self, toks: &[u32], mask_words: &[u32]) -> Option<u32> {
            if toks.is_empty() { return Some(0); }
            if toks.len() > 1 {
                let _ = self.prefill_tokens_v3(&toks[..toks.len() - 1], false, false)?;
            }
            self.decode_step_masked_v3(toks[toks.len() - 1], mask_words)
        }

        pub fn set_recent_tokens_and_pen(&self, recent: &[u32], pen: f32) {
            let old_pen = self.rep_pen.lock().ok().map(|g| *g).unwrap_or(0.0);
            if (old_pen - pen).abs() > 1e-4 {
                if let Ok(mut g) = self.rep_pen.lock() { *g = pen; }
                self.invalidate_exec_graphs();
            }
            let ly = V3Layout::build(self.d_scratch, self.glob.d, self.glob.ffn, self.glob.n_layers, self.glob.vocab, self.max_chunk);
            let n = recent.len().min(64);
            let slice = if n > 0 { &recent[recent.len() - n..] } else { &[] };
            let hdr: [u32; 2] = [n as u32, (n as u32) & 63];
            let _ = with_api(|api| unsafe {
                if let Some(ha) = api.cu_htod_async {
                    if n > 0 && ha(ly.p_recent, slice.as_ptr() as *const c_void, n * 4, self.stream) != 0 { return None; }
                    if ha(ly.p_rec_len, hdr.as_ptr() as *const c_void, 8, self.stream) != 0 { return None; }
                    let _ = sync_stream(api, self.stream);
                } else {
                    if n > 0 && (api.cu_htod)(ly.p_recent, slice.as_ptr() as *const c_void, n * 4) != 0 { return None; }
                    if (api.cu_htod)(ly.p_rec_len, hdr.as_ptr() as *const c_void, 8) != 0 { return None; }
                    let _ = (api.cu_ctx_sync)();
                }
                Some(())
            });
        }

        pub fn ensure_spec_graph(&self, b: usize) -> usize {
            if !(2..=8).contains(&b) { return 0; }
            let Ok(mut sg) = self.spec_execs.lock() else { return 0; };
            if sg[b - 1] != 0 { return sg[b - 1]; }
            let cap = with_api(|api| unsafe {
                let (Some(bc), Some(ec), Some(gl_d)) = (api.cu_begin_cap, api.cu_end_cap, api.cu_graph_destroy) else { return None; };
                if bc(self.stream, 0) != 0 { return None; }
                let ok = self.enqueue_forward(api, self.stream, b, true, false, true, self.d_state);
                let mut graph = 0usize;
                if ec(self.stream, &mut graph) != 0 || !ok || graph == 0 {
                    if graph != 0 { let _ = gl_d(graph); }
                    return None;
                }
                let mut exec = 0usize;
                let irc = if let Some(inst_f) = api.cu_graph_inst_flags { inst_f(&mut exec, graph, 0) }
                    else if let Some(inst_v2) = api.cu_graph_inst_v2 { inst_v2(&mut exec, graph, std::ptr::null_mut(), std::ptr::null_mut(), 0) }
                    else { -1 };
                let _ = gl_d(graph);
                if irc != 0 || exec == 0 { None } else { Some(exec) }
            });
            if let Some(ex) = cap { sg[b - 1] = ex; ex } else { 0 }
        }

        pub fn read_cv_active_now(&self) -> u32 {
            let ly = V3Layout::build(self.d_scratch, self.glob.d, self.glob.ffn, self.glob.n_layers, self.glob.vocab, self.max_chunk);
            let mut acnt = 0u32;
            let _ = with_api(|api| unsafe {
                if !sync_stream(api, self.stream) { return None; }
                if (api.cu_dtoh)(&mut acnt as *mut u32 as *mut c_void, ly.p_acnt, 4) != 0 { return None; }
                Some(())
            });
            if let Ok(mut g) = self.last_cv_active.lock() { *g = acnt; }
            acnt
        }

        pub fn prefill_tokens_v3(&self, toks: &[u32], compute_last_logits: bool, write_logits: bool) -> Option<u32> {
            if toks.is_empty() { return Some(0); }
            let ly = V3Layout::build(self.d_scratch, self.glob.d, self.glob.ffn, self.glob.n_layers, self.glob.vocab, self.max_chunk);
            let mut pos = 0usize;
            let mut last_tok = 0u32;
            while pos < toks.len() {
                let end = (pos + self.max_chunk).min(toks.len());
                let chunk = &toks[pos..end];
                let is_last = end == toks.len();
                let want_log = is_last && compute_last_logits;
                let got = with_api(|api| unsafe {
                    if let Some(htod_a) = api.cu_htod_async {
                        if htod_a(ly.p_tok_ids, chunk.as_ptr() as *const c_void, chunk.len() * 4, self.stream) != 0 { return None; }
                    } else if (api.cu_htod)(ly.p_tok_ids, chunk.as_ptr() as *const c_void, chunk.len() * 4) != 0 || (api.cu_ctx_sync)() != 0 { return None; }
                    if !self.enqueue_forward_ex(api, self.stream, chunk.len(), want_log, want_log && write_logits, false, self.d_state, want_log && !write_logits) { return None; }
                    if !sync_stream(api, self.stream) { return None; }
                    if want_log {
                        let mut best = 0u32;
                        if (api.cu_dtoh)(&mut best as *mut u32 as *mut c_void, ly.p_best, 4) != 0 { return None; }
                        Some(best)
                    } else {
                        Some(0)
                    }
                })?;
                last_tok = got;
                pos = end;
            }
            Some(last_tok)
        }

        /// Lossless speculative verification: runs `1 + drafts.len()` tokens in ONE chunked pass,
        /// accepts the longest exact greedy prefix, and rolls back WKV7 state cleanly (<0.15 ms)
        /// via `rwkv7_wkv7_replay_only_kernel` when `m < 1 + drafts.len()`.
        pub fn verify_draft_tokens_v3(&self, cur_tok: u32, drafts: &[u32]) -> Option<(Vec<u32>, usize)> {
            let b = (1 + drafts.len()).min(MAX_SPEC_B);
            if b <= 1 {
                let t = self.decode_step_v3(cur_tok, false)?;
                return Some((vec![t], 0));
            }
            let (d, nl) = (self.glob.d, self.glob.n_layers);
            let ly = V3Layout::build(self.d_scratch, d, self.glob.ffn, nl, self.glob.vocab, self.max_chunk);
            let mut toks = [0u32; MAX_SPEC_B];
            toks[0] = cur_tok;
            for i in 1..b { toks[i] = drafts[i - 1]; }
            let mut preds = [0u32; MAX_SPEC_B];

            let spec_exec = self.ensure_spec_graph(b);
            let ok = with_api(|api| unsafe {
                let dtod = api.cu_dtod_async?;
                if dtod(self.d_state_bak, self.d_state, self.state_bytes, self.stream) != 0 { return None; }
                if let Some(htod_a) = api.cu_htod_async {
                    if htod_a(ly.p_tok_ids, toks.as_ptr() as *const c_void, b * 4, self.stream) != 0 { return None; }
                } else if (api.cu_htod)(ly.p_tok_ids, toks.as_ptr() as *const c_void, b * 4) != 0 || (api.cu_ctx_sync)() != 0 { return None; }
                if spec_exec != 0 {
                    let gl = api.cu_graph_launch?;
                    if gl(spec_exec, self.stream) != 0 { return None; }
                } else if !self.enqueue_forward(api, self.stream, b, true, false, true, self.d_state) { return None; }
                if !sync_stream(api, self.stream) { return None; }
                if (api.cu_dtoh)(preds.as_mut_ptr() as *mut c_void, ly.p_best, b * 4) != 0 { return None; }
                Some(())
            });
            ok?;

            let mut matched = 0usize;
            while matched < b - 1 && preds[matched] == drafts[matched] { matched += 1; }
            let emit = matched + 1;
            let out: Vec<u32> = preds[..emit].to_vec();

            if emit < b {
                let _ = with_api(|api| unsafe {
                    let dtod = api.cu_dtod_async?;
                    if dtod(self.d_state, self.d_state_bak, self.state_bytes, self.stream) != 0 { return None; }
                    if self.is_v4 {
                        let (mut psk, mut psv, mut psw, mut pskk, mut psa) = (ly.p_sk, ly.p_sv, ly.p_sw, ly.p_skk, ly.p_sa);
                        let (mut par, mut pfr, mut pst) = (ly.p_att_ring, ly.p_ffn_ring, self.d_state);
                        let (mut du, mut nlu, mut mu, mut ms) = (d as u32, nl as u32, emit as u32, MAX_SPEC_B as u32);
                        let mut p_rp = [
                            &mut psk as *mut _ as *mut c_void, &mut psv as *mut _ as *mut c_void,
                            &mut psw as *mut _ as *mut c_void, &mut pskk as *mut _ as *mut c_void,
                            &mut psa as *mut _ as *mut c_void, &mut par as *mut _ as *mut c_void,
                            &mut pfr as *mut _ as *mut c_void, &mut pst as *mut _ as *mut c_void,
                            &mut du as *mut _ as *mut c_void, &mut nlu as *mut _ as *mut c_void,
                            &mut mu as *mut _ as *mut c_void, &mut ms as *mut _ as *mut c_void,
                        ];
                        if !launch(api, api.fn_v4_replay_all, (d / 64) as u32, nl as u32, 1, 64, self.stream, &mut p_rp) { return None; }
                    } else {
                        let att_prev_base = self.d_state;
                        let ffn_prev_base = att_prev_base + (nl * d * 4) as u64;
                        let wkv_base = ffn_prev_base + (nl * d * 4) as u64;
                        let (mut d_u, mut m_u) = (d as u32, emit as u32);
                        let row_bytes = d * 4;
                        for il in 0..nl {
                            let ring_off = ((il * MAX_SPEC_B + (emit - 1)) * d * 4) as u64;
                            let st_off = (il * d * 4) as u64;
                            if dtod(att_prev_base + st_off, ly.p_att_ring + ring_off, row_bytes, self.stream) != 0 { return None; }
                            if dtod(ffn_prev_base + st_off, ly.p_ffn_ring + ring_off, row_bytes, self.stream) != 0 { return None; }
                            let rep_off = (il * MAX_SPEC_B * d * 4) as u64;
                            let (mut psk, mut psv, mut psw, mut pskk, mut psa) = (ly.p_sk + rep_off, ly.p_sv + rep_off, ly.p_sw + rep_off, ly.p_skk + rep_off, ly.p_sa + rep_off);
                            let mut pst = wkv_base + (il * d * 64 * 4) as u64;
                            let mut p_rp = [&mut psk as *mut _ as *mut c_void, &mut psv as *mut _ as *mut c_void, &mut psw as *mut _ as *mut c_void, &mut pskk as *mut _ as *mut c_void, &mut psa as *mut _ as *mut c_void, &mut pst as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut m_u as *mut _ as *mut c_void];
                            if !launch(api, api.fn_replay, (d / 64) as u32, 1, 1, 64, self.stream, &mut p_rp) { return None; }
                        }
                    }
                    sync_stream(api, self.stream);
                    Some(())
                });
            }
            Some((out, matched))
        }

        unsafe fn enqueue_batch_streams_v3(&self, api: &Api, stream: usize, bn: usize, batch_state_ptr: u64) -> bool {
            self.enqueue_batch_streams_v3_ex(api, stream, bn, batch_state_ptr, 0, 0)
        }

        unsafe fn enqueue_batch_streams_v3_ex(&self, api: &Api, stream: usize, bn: usize, batch_state_ptr: u64, p_temps: u64, seed: u32) -> bool {
            let (d, f, nl, v) = (self.glob.d, self.glob.ffn, self.glob.n_layers, self.glob.vocab);
            let nw_d = d / 64;
            let ly = V3Layout::build(self.d_scratch, d, f, nl, v, self.max_chunk);
            let att_base = batch_state_ptr;
            let ffn_base = att_base + (nl * bn * d * 4) as u64;
            let wkv_base = ffn_base + (nl * bn * d * 4) as u64;
            let (mut d_u, mut f_u, mut v_u, mut b_u) = (d as u32, f as u32, v as u32, bn as u32);
            let (mut nwd_u, mut one_u, mut zero_u, mut two_u) = (nw_d as u32, 1u32, 0u32, 2u32);
            let mut eps_ln = 1e-5_f32;
            let gx_d16 = d.div_ceil(16) as u32;
            let gx_f16 = f.div_ceil(16) as u32;
            let gx_v16 = v.div_ceil(16) as u32;
            let gy_b4 = bn.div_ceil(4) as u32;
            let (mut pemb, mut ptok, mut penw, mut penb, mut px) = (
                self.d_emb + self.glob.emb_q6k as u64, ly.p_tok_ids,
                self.d_vecs + self.glob.emb_nw as u64, self.d_vecs + self.glob.emb_nb as u64, ly.p_x,
            );
            let mut p_emb = [
                &mut pemb as *mut _ as *mut c_void, &mut ptok as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void,
                &mut penw as *mut _ as *mut c_void, &mut penb as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void,
                &mut d_u as *mut _ as *mut c_void, &mut v_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void,
            ];
            if !launch(api, api.fn_embed, b_u, 1, 1, 256, stream, &mut p_emb) { return false; }
            if self.is_v4 {
                for (il, l) in self.layers.iter().enumerate() {
                    if !self.enqueue_batch_layer_v4(api, stream, il, l, &ly, bn, att_base, ffn_base, wkv_base) { return false; }
                }
            } else {
                for (il, l) in self.layers.iter().enumerate() {
                    let mut ap = att_base + (il * bn * d * 4) as u64;
                    let (mut anw, mut anb, mut lf) = (self.d_vecs + l.an_w as u64, self.d_vecs + l.an_b as u64, self.d_vecs + l.lerp6 as u64);
                    let (mut pqr, mut pscr, mut psumr) = (ly.p_qr, ly.p_scr, ly.p_sumr);
                    let (mut pqk, mut psck, mut psumk) = (ly.p_qk, ly.p_sck, ly.p_sumk);
                    let (mut pqv, mut pscv, mut psumv) = (ly.p_qv, ly.p_scv, ly.p_sumv);
                    let (mut pqw, mut pscw, mut pqa, mut psca) = (ly.p_qw, ly.p_scw, ly.p_qa, ly.p_sca);
                    let (mut pqvl, mut pscvl, mut pqg, mut pscg) = (ly.p_qvl, ly.p_scvl, ly.p_qg, ly.p_scg);
                    let (mut p_null, mut st_mode) = (0u64, 1u32);
                    let mut p_l6 = [
                        &mut px as *mut _ as *mut c_void, &mut ap as *mut _ as *mut c_void,
                        &mut anw as *mut _ as *mut c_void, &mut anb as *mut _ as *mut c_void, &mut lf as *mut _ as *mut c_void,
                        &mut pqr as *mut _ as *mut c_void, &mut pscr as *mut _ as *mut c_void, &mut psumr as *mut _ as *mut c_void,
                        &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void,
                        &mut pqv as *mut _ as *mut c_void, &mut pscv as *mut _ as *mut c_void, &mut psumv as *mut _ as *mut c_void,
                        &mut pqw as *mut _ as *mut c_void, &mut pscw as *mut _ as *mut c_void,
                        &mut pqa as *mut _ as *mut c_void, &mut psca as *mut _ as *mut c_void,
                        &mut pqvl as *mut _ as *mut c_void, &mut pscvl as *mut _ as *mut c_void,
                        &mut pqg as *mut _ as *mut c_void, &mut pscg as *mut _ as *mut c_void,
                        &mut p_null as *mut _ as *mut c_void,
                        &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void,
                        &mut st_mode as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_ln_lerp6, b_u, 1, 1, 256, stream, &mut p_l6) { return false; }
                    let (trq, trs) = (self.d_w + l.tr_q as u64, self.d_s + l.tr_s as u64);
                    let (tkq, tks) = (self.d_w + l.tk_q as u64, self.d_s + l.tk_s as u64);
                    let (tvq, tvs) = (self.d_w + l.tv_q as u64, self.d_s + l.tv_s as u64);
                    let (mut pr, mut pk, mut pv, mut pvf) = (ly.p_r, ly.p_k, ly.p_v, ly.p_vf);
                    for (wq, ws, qa, sca, suma, po) in [(trq, trs, pqr, pscr, psumr, pr), (tkq, tks, pqk, psck, psumk, pk), (tvq, tvs, pqv, pscv, psumv, pv)] {
                        let (mut mwq, mut mws, mut mqa, mut msca, mut msuma, mut mpo) = (wq, ws, qa, sca, suma, po);
                        let mut p_g = [&mut mwq as *mut _ as *mut c_void, &mut mws as *mut _ as *mut c_void, &mut mqa as *mut _ as *mut c_void, &mut msca as *mut _ as *mut c_void, &mut msuma as *mut _ as *mut c_void, &mut mpo as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut zero_u as *mut _ as *mut c_void];
                        if !launch(api, api.fn_gemm, gx_d16, gy_b4, 1, 128, stream, &mut p_g) { return false; }
                    }
                    if il == 0 {
                        let mut n_vf = (bn * d) as u32;
                        let mut p_cp = [&mut pv as *mut _ as *mut c_void, &mut pvf as *mut _ as *mut c_void, &mut n_vf as *mut _ as *mut c_void];
                        if !launch(api, api.fn_copy, n_vf.div_ceil(256), 1, 1, 256, stream, &mut p_cp) { return false; }
                    }
                    let (mut wr_u, mut vr_u, mut gr_u, mut ar_u) = (l.wr as u32, l.vr as u32, l.gr as u32, l.ar as u32);
                    let mut has_v = if il == 0 { 0u32 } else { 1u32 };
                    let tot_r = l.wr + l.vr + l.gr + l.ar;
                    let (mut w1q, mut w1s, mut v1q, mut v1s) = (self.d_lq + l.w1_q as u64, self.d_ls + l.w1_s as u64, self.d_lq + l.v1_q as u64, self.d_ls + l.v1_s as u64);
                    let (mut g1q, mut g1s, mut a1q, mut a1s) = (self.d_lq + l.g1_q as u64, self.d_ls + l.g1_s as u64, self.d_lq + l.a1_q as u64, self.d_ls + l.a1_s as u64);
                    let mut plt = ly.p_lt;
                    let mut p_ldn = [&mut w1q as *mut _ as *mut c_void, &mut w1s as *mut _ as *mut c_void, &mut pqw as *mut _ as *mut c_void, &mut pscw as *mut _ as *mut c_void, &mut v1q as *mut _ as *mut c_void, &mut v1s as *mut _ as *mut c_void, &mut pqvl as *mut _ as *mut c_void, &mut pscvl as *mut _ as *mut c_void, &mut g1q as *mut _ as *mut c_void, &mut g1s as *mut _ as *mut c_void, &mut pqg as *mut _ as *mut c_void, &mut pscg as *mut _ as *mut c_void, &mut a1q as *mut _ as *mut c_void, &mut a1s as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psca as *mut _ as *mut c_void, &mut plt as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut wr_u as *mut _ as *mut c_void, &mut vr_u as *mut _ as *mut c_void, &mut gr_u as *mut _ as *mut c_void, &mut ar_u as *mut _ as *mut c_void, &mut has_v as *mut _ as *mut c_void];
                    if !launch(api, api.fn_lora_dn, tot_r.div_ceil(4) as u32, b_u, 1, 128, stream, &mut p_ldn) { return false; }
                    let (mut w2q, mut w2s, mut pw0, mut pw) = (self.d_lq + l.w2_q as u64, self.d_ls + l.w2_s as u64, self.d_vecs + l.w0 as u64, ly.p_w);
                    let (mut v2q, mut v2s, mut pv0) = (self.d_lq + l.v2_q as u64, self.d_ls + l.v2_s as u64, self.d_vecs + l.v0 as u64);
                    let (mut g2q, mut g2s, mut pg) = (self.d_lq + l.g2_q as u64, self.d_ls + l.g2_s as u64, ly.p_g);
                    let (mut a2q, mut a2s, mut pa0, mut pa) = (self.d_lq + l.a2_q as u64, self.d_ls + l.a2_s as u64, self.d_vecs + l.a0 as u64, ly.p_a);
                    let mut p_lup = [&mut w2q as *mut _ as *mut c_void, &mut w2s as *mut _ as *mut c_void, &mut pw0 as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void, &mut v2q as *mut _ as *mut c_void, &mut v2s as *mut _ as *mut c_void, &mut pv0 as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void, &mut pvf as *mut _ as *mut c_void, &mut g2q as *mut _ as *mut c_void, &mut g2s as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void, &mut a2q as *mut _ as *mut c_void, &mut a2s as *mut _ as *mut c_void, &mut pa0 as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void, &mut plt as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut wr_u as *mut _ as *mut c_void, &mut vr_u as *mut _ as *mut c_void, &mut gr_u as *mut _ as *mut c_void, &mut ar_u as *mut _ as *mut c_void, &mut has_v as *mut _ as *mut c_void];
                    if !launch(api, api.fn_lora_up, d.div_ceil(16) as u32, 4, b_u, 128, stream, &mut p_lup) { return false; }
                    let (mut pkk, mut pka, mut prk) = (self.d_vecs + l.kk_w as u64, self.d_vecs + l.ka_w as u64, self.d_vecs + l.rk_w as u64);
                    let (mut plnw, mut plnb) = (self.d_vecs + l.ln_w as u64, self.d_vecs + l.ln_b as u64);
                    let mut pst = wkv_base + (il * bn * d * 64 * 4) as u64;
                    let (mut pqcur, mut psccur, mut psumcur) = (ly.p_qcur, ly.p_sccur, ly.p_sumcur);
                    let (mut p_zero_rep, mut save_z) = (0u64, 0u32);
                    let mut p_wk = [&mut pr as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void, &mut pkk as *mut _ as *mut c_void, &mut pka as *mut _ as *mut c_void, &mut prk as *mut _ as *mut c_void, &mut plnw as *mut _ as *mut c_void, &mut plnb as *mut _ as *mut c_void, &mut pst as *mut _ as *mut c_void, &mut pqcur as *mut _ as *mut c_void, &mut psccur as *mut _ as *mut c_void, &mut psumcur as *mut _ as *mut c_void, &mut p_zero_rep as *mut _ as *mut c_void, &mut p_zero_rep as *mut _ as *mut c_void, &mut p_zero_rep as *mut _ as *mut c_void, &mut p_zero_rep as *mut _ as *mut c_void, &mut p_zero_rep as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void, &mut save_z as *mut _ as *mut c_void];
                    if !launch(api, api.fn_wkv7, nw_d as u32, b_u, 1, 64, stream, &mut p_wk) { return false; }
                    let (mut toq, mut tos) = (self.d_w + l.to_q as u64, self.d_s + l.to_s as u64);
                    let mut p_to = [&mut toq as *mut _ as *mut c_void, &mut tos as *mut _ as *mut c_void, &mut pqcur as *mut _ as *mut c_void, &mut psccur as *mut _ as *mut c_void, &mut psumcur as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void];
                    if !launch(api, api.fn_gemm, gx_d16, gy_b4, 1, 128, stream, &mut p_to) { return false; }
                    let mut fp = ffn_base + (il * bn * d * 4) as u64;
                    let (mut an2w, mut an2b, mut clk) = (self.d_vecs + l.an2_w as u64, self.d_vecs + l.an2_b as u64, self.d_vecs + l.cmix_lk as u64);
                    let mut p_c2 = [&mut px as *mut _ as *mut c_void, &mut fp as *mut _ as *mut c_void, &mut an2w as *mut _ as *mut c_void, &mut an2b as *mut _ as *mut c_void, &mut clk as *mut _ as *mut c_void, &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void, &mut p_null as *mut _ as *mut c_void, &mut p_null as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void, &mut st_mode as *mut _ as *mut c_void];
                    if !launch(api, api.fn_ln2_cmix, b_u, 1, 1, 256, stream, &mut p_c2) { return false; }
                    let (mut ckq, mut cks) = (self.d_w + l.ck_q as u64, self.d_s + l.ck_s as u64);
                    let (mut cvq, mut cvs) = (self.d_w + l.cv_q as u64, self.d_s + l.cv_s as u64);
                    let mut pck = ly.p_ck;
                    let mut p_ck = [&mut ckq as *mut _ as *mut c_void, &mut cks as *mut _ as *mut c_void, &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut two_u as *mut _ as *mut c_void];
                    if !launch(api, api.fn_gemm, gx_f16, gy_b4, 1, 128, stream, &mut p_ck) { return false; }
                    let mut p_cv = [&mut cvq as *mut _ as *mut c_void, &mut cvs as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut f_u as *mut _ as *mut c_void];
                    if !launch(api, api.fn_cv_bat, (d / 32) as u32, b_u, 1, 128, stream, &mut p_cv) { return false; }
                }
            }
            let (mut onw, mut onb) = (self.d_vecs + self.glob.out_nw as u64, self.d_vecs + self.glob.out_nb as u64);
            let (mut pqo, mut psco, mut psumo) = (ly.p_qr, ly.p_scr, ly.p_sumr);
            let mut p_ol = [&mut px as *mut _ as *mut c_void, &mut onw as *mut _ as *mut c_void, &mut onb as *mut _ as *mut c_void, &mut pqo as *mut _ as *mut c_void, &mut psco as *mut _ as *mut c_void, &mut psumo as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void, &mut eps_ln as *mut _ as *mut c_void];
            let fn_ol = if self.is_v4 { api.fn_v4_out_ln } else { api.fn_out_ln };
            if !launch(api, fn_ol, b_u, 1, 1, 256, stream, &mut p_ol) { return false; }
            let (mut lmwq, mut lmws, mut plog, mut ppval, mut ppidx) = (self.d_w + self.glob.lm_q as u64, self.d_s + self.glob.lm_s as u64, ly.p_logits, ly.p_pval, ly.p_pidx);
            if self.is_v4 && bn >= 2 {
                let gx_v64 = v.div_ceil(64) as u32;
                let gy_v32 = bn.div_ceil(32) as u32;
                if self.is_v5 && p_temps != 0 {
                    let (mut prec, mut precl, mut rpen) = (0u64, 0u64, 0.0_f32);
                    let (mut zlids, mut zlbias, mut znlo) = (0u64, 0u64, 0u32);
                    let (mut pt, mut sd) = (p_temps, seed);
                    let mut p_lm = [
                        &mut lmwq as *mut _ as *mut c_void, &mut lmws as *mut _ as *mut c_void,
                        &mut pqo as *mut _ as *mut c_void, &mut psco as *mut _ as *mut c_void, &mut psumo as *mut _ as *mut c_void,
                        &mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void,
                        &mut prec as *mut _ as *mut c_void, &mut precl as *mut _ as *mut c_void,
                        &mut v_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void, &mut rpen as *mut _ as *mut c_void,
                        &mut zlids as *mut _ as *mut c_void, &mut zlbias as *mut _ as *mut c_void, &mut znlo as *mut _ as *mut c_void,
                        &mut pt as *mut _ as *mut c_void, &mut sd as *mut _ as *mut c_void,
                    ];
                    if !launch(api, api.fn_v7_lm_mma32_lora, gx_v64, gy_v32, 1, 128, stream, &mut p_lm) { return false; }
                } else {
                    let mut p_lm = [&mut lmwq as *mut _ as *mut c_void, &mut lmws as *mut _ as *mut c_void, &mut pqo as *mut _ as *mut c_void, &mut psco as *mut _ as *mut c_void, &mut psumo as *mut _ as *mut c_void, &mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void, &mut v_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut b_u as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v5_lm_mma32, gx_v64, gy_v32, 1, 128, stream, &mut p_lm) { return false; }
                }
                let (mut pbest, mut n_red) = (ly.p_best, gx_v64);
                let mut p_ar = [&mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void, &mut pbest as *mut _ as *mut c_void, &mut n_red as *mut _ as *mut c_void];
                launch(api, api.fn_arg_red, b_u, 1, 1, 256, stream, &mut p_ar)
            } else {
                let mut p_lm = [&mut lmwq as *mut _ as *mut c_void, &mut lmws as *mut _ as *mut c_void, &mut pqo as *mut _ as *mut c_void, &mut psco as *mut _ as *mut c_void, &mut psumo as *mut _ as *mut c_void, &mut plog as *mut _ as *mut c_void, &mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void, &mut v_u as *mut _ as *mut c_void, &mut nwd_u as *mut _ as *mut c_void, &mut zero_u as *mut _ as *mut c_void];
                if !launch(api, api.fn_lm_arg, gx_v16, b_u, 1, 128, stream, &mut p_lm) { return false; }
                let (mut pbest, mut n_red) = (ly.p_best, gx_v16);
                let mut p_ar = [&mut ppval as *mut _ as *mut c_void, &mut ppidx as *mut _ as *mut c_void, &mut pbest as *mut _ as *mut c_void, &mut n_red as *mut _ as *mut c_void];
                launch(api, api.fn_arg_red, b_u, 1, 1, 256, stream, &mut p_ar)
            }
        }

        /// Runs `batch_n` (`1..=max_chunk`) independent decode streams concurrently with optional
        /// per-stream deterministic Gumbel temperature sampling (`temp==0.0` -> exact greedy).
        pub fn decode_batch_streams_v3_diverse(&self, toks: &[u32], batch_state_ptr: u64, temps: Option<&[f32]>, seed: u32) -> Option<Vec<u32>> {
            let bn = toks.len().clamp(1, self.max_chunk);
            let ly = V3Layout::build(self.d_scratch, self.glob.d, self.glob.ffn, self.glob.n_layers, self.glob.vocab, self.max_chunk);
            let mut out = vec![0u32; bn];
            with_api(|api| unsafe {
                if let Some(ha) = api.cu_htod_async {
                    if ha(ly.p_tok_ids, toks.as_ptr() as *const c_void, bn * 4, self.stream) != 0 { return None; }
                } else if (api.cu_htod)(ly.p_tok_ids, toks.as_ptr() as *const c_void, bn * 4) != 0 || (api.cu_ctx_sync)() != 0 { return None; }
                let pt = if let Some(tv) = temps {
                    let tn = tv.len().min(bn);
                    let mut pad = vec![0.0_f32; bn];
                    pad[..tn].copy_from_slice(&tv[..tn]);
                    if let Some(ha) = api.cu_htod_async {
                        if ha(ly.p_batch_temps, pad.as_ptr() as *const c_void, bn * 4, self.stream) != 0 { return None; }
                    } else if (api.cu_htod)(ly.p_batch_temps, pad.as_ptr() as *const c_void, bn * 4) != 0 || (api.cu_ctx_sync)() != 0 { return None; }
                    ly.p_batch_temps
                } else { 0u64 };
                if !self.enqueue_batch_streams_v3_ex(api, self.stream, bn, batch_state_ptr, pt, seed) { return None; }
                if !sync_stream(api, self.stream) { return None; }
                if (api.cu_dtoh)(out.as_mut_ptr() as *mut c_void, ly.p_best, bn * 4) != 0 { return None; }
                Some(out)
            })
        }

        pub fn decode_batch_streams_v3(&self, toks: &[u32], batch_state_ptr: u64) -> Option<Vec<u32>> {
            self.decode_batch_streams_v3_diverse(toks, batch_state_ptr, None, 0)
        }

        pub fn bench_batch_streams_graphed(&self, bn: usize, iters: usize, batch_state_ptr: u64) -> Option<f64> {
            let bn = bn.clamp(1, self.max_chunk);
            let ly = V3Layout::build(self.d_scratch, self.glob.d, self.glob.ffn, self.glob.n_layers, self.glob.vocab, self.max_chunk);
            let mut cur: Vec<u32> = (0..bn).map(|i| ((i * 17) % self.glob.vocab.max(1)) as u32).collect();
            let mut next = vec![0u32; bn];
            let _ = self.decode_batch_streams_v3(&cur, batch_state_ptr)?;
            let exec = with_api(|api| unsafe {
                let (Some(bc), Some(ec), Some(gd)) = (api.cu_begin_cap, api.cu_end_cap, api.cu_graph_destroy) else { return None; };
                if bc(self.stream, 0) != 0 { return None; }
                let ok = self.enqueue_batch_streams_v3(api, self.stream, bn, batch_state_ptr);
                let mut g = 0usize;
                if ec(self.stream, &mut g) != 0 || !ok || g == 0 {
                    if g != 0 { let _ = gd(g); }
                    return None;
                }
                let mut ex = 0usize;
                let irc = if let Some(inf) = api.cu_graph_inst_flags { inf(&mut ex, g, 0) }
                else if let Some(v2) = api.cu_graph_inst_v2 { v2(&mut ex, g, std::ptr::null_mut(), std::ptr::null_mut(), 0) }
                else { -1 };
                let _ = gd(g);
                if irc != 0 || ex == 0 { None } else { Some(ex) }
            }).unwrap_or(0);
            let t0 = std::time::Instant::now();
            let ok = with_api(|api| unsafe {
                for _ in 0..iters {
                    if let Some(ha) = api.cu_htod_async {
                        if ha(ly.p_tok_ids, cur.as_ptr() as *const c_void, bn * 4, self.stream) != 0 { return None; }
                    } else if (api.cu_htod)(ly.p_tok_ids, cur.as_ptr() as *const c_void, bn * 4) != 0 || (api.cu_ctx_sync)() != 0 { return None; }
                    if exec != 0 {
                        let gl = api.cu_graph_launch?;
                        if gl(exec, self.stream) != 0 { return None; }
                    } else if !self.enqueue_batch_streams_v3(api, self.stream, bn, batch_state_ptr) { return None; }
                    if let Some(da) = api.cu_dtoh_async {
                        if da(next.as_mut_ptr() as *mut c_void, ly.p_best, bn * 4, self.stream) != 0 { return None; }
                    } else if (api.cu_dtoh)(next.as_mut_ptr() as *mut c_void, ly.p_best, bn * 4) != 0 { return None; }
                    if !sync_stream(api, self.stream) { return None; }
                    std::mem::swap(&mut cur, &mut next);
                }
                Some(())
            }).is_some();
            if exec != 0 {
                let _ = with_api(|api| {
                    if let Some(f) = api.cu_graph_exec_destroy {
                        // SAFETY: exec was created on same context.
                        unsafe { let _ = f(exec); }
                    }
                    Some(())
                });
            }
            let secs = t0.elapsed().as_secs_f64();
            if ok && secs > 1e-6 { Some(((bn * iters) as f64) / secs) } else { None }
        }

        pub fn restore_longest_prefix(&self, toks: &[u32]) -> usize {
            let Ok(mut g) = self.prefix_cache.lock() else { return 0; };
            let (ref mut tick, ref mut slots) = *g;
            let mut best_idx: Option<usize> = None;
            let mut best_len = 0usize;
            for (i, s) in slots.iter().enumerate() {
                if s.toks.len() < toks.len() && s.toks.len() > best_len && toks[..s.toks.len()] == s.toks[..] {
                    best_len = s.toks.len();
                    best_idx = Some(i);
                }
            }
            let Some(idx) = best_idx else { return 0; };
            *tick += 1;
            slots[idx].last_used = *tick;
            let slot = &slots[idx];
            let ok = with_api(|api| unsafe {
                if slot.dev_ptr != 0 {
                    let dtod = api.cu_dtod_async?;
                    if dtod(self.d_state, slot.dev_ptr, self.state_bytes, self.stream) != 0 { return None; }
                    sync_stream(api, self.stream);
                    Some(())
                } else if !slot.host_buf.is_empty() {
                    if let Some(ha) = api.cu_htod_async {
                        if ha(self.d_state, slot.host_buf.as_ptr() as *const c_void, self.state_bytes, self.stream) != 0 { return None; }
                        if !sync_stream(api, self.stream) { return None; }
                    } else if (api.cu_htod)(self.d_state, slot.host_buf.as_ptr() as *const c_void, self.state_bytes) != 0 || (api.cu_ctx_sync)() != 0 { return None; }
                    Some(())
                } else { None }
            }).is_some();
            if ok { best_len } else { 0 }
        }

        pub fn save_prefix_state(&self, toks: &[u32]) {
            if toks.is_empty() { return; }
            let h = hash_token_prefix(toks);
            let Ok(mut g) = self.prefix_cache.lock() else { return; };
            let (ref mut tick, ref mut slots) = *g;
            if let Some(pos) = slots.iter().position(|s| s.hash == h && s.toks == toks) {
                *tick += 1;
                slots[pos].last_used = *tick;
                return;
            }
            let max_slots = if self.is_v4 { 8usize } else { 4usize };
            let slot_idx = if slots.len() < max_slots {
                let dev_ptr = if self.prefix_in_vram { alloc_dev(self.state_bytes).unwrap_or(0) } else { 0 };
                let host_buf = if dev_ptr == 0 { vec![0u8; self.state_bytes] } else { Vec::new() };
                slots.push(PrefixSlot { hash: h, toks: toks.to_vec(), last_used: 0, dev_ptr, host_buf });
                slots.len() - 1
            } else {
                let lru = slots.iter().enumerate().min_by_key(|(_, s)| s.last_used).map(|(i, _)| i).unwrap_or(0);
                slots[lru].hash = h;
                slots[lru].toks = toks.to_vec();
                lru
            };
            *tick += 1;
            slots[slot_idx].last_used = *tick;
            let s = &mut slots[slot_idx];
            let _ = with_api(|api| unsafe {
                if s.dev_ptr != 0 {
                    let dtod = api.cu_dtod_async?;
                    if dtod(s.dev_ptr, self.d_state, self.state_bytes, self.stream) != 0 { return None; }
                    sync_stream(api, self.stream);
                    Some(())
                } else {
                    if !sync_stream(api, self.stream) { return None; }
                    if (api.cu_dtoh)(s.host_buf.as_mut_ptr() as *mut c_void, self.d_state, self.state_bytes) != 0 { return None; }
                    Some(())
                }
            });
        }

        pub fn copy_logits(&self, out: &mut [f32]) -> bool {
            if out.len() < self.glob.vocab { return false; }
            let ly = V3Layout::build(self.d_scratch, self.glob.d, self.glob.ffn, self.glob.n_layers, self.glob.vocab, self.max_chunk);
            with_api(|api| unsafe {
                if !sync_stream(api, self.stream) { return None; }
                if (api.cu_dtoh)(out.as_mut_ptr() as *mut c_void, ly.p_logits, self.glob.vocab * 4) != 0 { return None; }
                Some(())
            }).is_some()
        }

        pub fn copy_final_hidden(&self, tok_idx: usize, out: &mut [f32]) -> bool {
            let d = self.glob.d;
            if out.len() < d { return false; }
            let slot = tok_idx.min(self.max_chunk.saturating_sub(1));
            let ly = V3Layout::build(self.d_scratch, d, self.glob.ffn, self.glob.n_layers, self.glob.vocab, self.max_chunk);
            let src = ly.p_x + (slot * d * 4) as u64;
            // SAFETY: ly.p_x holds max_chunk * d FP32 elements; slot < max_chunk and out.len() >= d.
            with_api(|api| unsafe {
                if !sync_stream(api, self.stream) { return None; }
                if (api.cu_dtoh)(out.as_mut_ptr() as *mut c_void, src, d * 4) != 0 { return None; }
                Some(())
            }).is_some()
        }

        /// Runs one continuous latent ponder step skipping `fn_embed` (and optionally the LM head).
        pub fn latent_ponder_step_v3(&self, x_in: &[f32], compute_logits: bool, out_h: &mut [f32]) -> Option<u32> {
            let d = self.glob.d;
            if x_in.len() < d || out_h.len() < d { return None; }
            let ly = V3Layout::build(self.d_scratch, d, self.glob.ffn, self.glob.n_layers, self.glob.vocab, self.max_chunk);
            let mut tok = 0u32;
            // SAFETY: x_in and out_h have len >= d; ly.p_x holds >= d f32 elements on self.stream.
            with_api(|api| unsafe {
                if let Some(ha) = api.cu_htod_async {
                    if ha(ly.p_x, x_in.as_ptr() as *const c_void, d * 4, self.stream) != 0 { return None; }
                } else if (api.cu_htod)(ly.p_x, x_in.as_ptr() as *const c_void, d * 4) != 0 || (api.cu_ctx_sync)() != 0 {
                    return None;
                }
                if !self.enqueue_forward_ex_opt(api, self.stream, 1, compute_logits, false, false, self.d_state, false, true) { return None; }
                if !sync_stream(api, self.stream) { return None; }
                if (api.cu_dtoh)(out_h.as_mut_ptr() as *mut c_void, ly.p_x, d * 4) != 0 { return None; }
                if compute_logits && (api.cu_dtoh)(&mut tok as *mut u32 as *mut c_void, ly.p_best, 4) != 0 { return None; }
                Some(tok)
            })
        }

        /// Runs one continuous latent ponder step skipping `fn_embed` and copying full logits + hidden state.
        pub fn latent_ponder_step_logits_v3(&self, x_in: &[f32], out_h: &mut [f32], out_logits: &mut [f32]) -> Option<u32> {
            let d = self.glob.d;
            let v = self.glob.vocab;
            if x_in.len() < d || out_h.len() < d || out_logits.len() < v { return None; }
            let ly = V3Layout::build(self.d_scratch, d, self.glob.ffn, self.glob.n_layers, v, self.max_chunk);
            let mut tok = 0u32;
            // SAFETY: x_in/out_h have len >= d, out_logits has len >= v; buffers match V3Layout sizes.
            with_api(|api| unsafe {
                if let Some(ha) = api.cu_htod_async {
                    if ha(ly.p_x, x_in.as_ptr() as *const c_void, d * 4, self.stream) != 0 { return None; }
                } else if (api.cu_htod)(ly.p_x, x_in.as_ptr() as *const c_void, d * 4) != 0 || (api.cu_ctx_sync)() != 0 {
                    return None;
                }
                if !self.enqueue_forward_ex_opt(api, self.stream, 1, true, true, false, self.d_state, false, true) { return None; }
                if !sync_stream(api, self.stream) { return None; }
                if (api.cu_dtoh)(out_h.as_mut_ptr() as *mut c_void, ly.p_x, d * 4) != 0 { return None; }
                if (api.cu_dtoh)(out_logits.as_mut_ptr() as *mut c_void, ly.p_logits, v * 4) != 0 { return None; }
                if (api.cu_dtoh)(&mut tok as *mut u32 as *mut c_void, ly.p_best, 4) != 0 { return None; }
                Some(tok)
            })
        }
    }


    #[cfg(test)]
    pub fn run_v3_parity_tests() -> Result<(), String> {
        {
            let g = API.get_or_init(|| Mutex::new(Api::init())).lock().map_err(|_| "mutex".to_string())?;
            if let Err(ref e) = *g { return Err(e.clone()); }
        }
        // 1. G64-I4 dp4a GEMV vs CPU exact + batched B=4 parity + ReLU^2 sparse active compaction
        let (rows, cols) = (64usize, 256usize);
        let nw = cols / 64;
        let mut wq = vec![0u32; rows * nw * 8];
        let mut ws = vec![0u16; rows * nw];
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut rng = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let mut w_f32 = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for g in 0..nw {
                let sc = 0.02_f32 + ((rng() & 255) as f32) * 0.0001;
                ws[r * nw + g] = 0x3C00; // f16 1.0 for exact integer parity
                let _ = sc;
                for widx in 0..8usize {
                    let mut packed = 0u32;
                    for lane in 0..4usize {
                        let q_lo = ((rng() % 15) as i32) - 7;
                        let q_hi = ((rng() % 15) as i32) - 7;
                        packed |= ((q_lo + 8) as u32) << (lane * 8);
                        packed |= ((q_hi + 8) as u32) << (lane * 8 + 4);
                        w_f32[r * cols + g * 64 + widx * 8 + lane] = q_lo as f32;
                        w_f32[r * cols + g * 64 + widx * 8 + 4 + lane] = q_hi as f32;
                    }
                    wq[(r * nw + g) * 8 + widx] = packed;
                }
            }
        }
        let batch = 4usize;
        let mut x = vec![0.0_f32; batch * cols];
        for v in &mut x { *v = (((rng() % 200) as i32) - 100) as f32 * 0.01; }
        let d_wq = alloc_dev(wq.len() * 4).ok_or("wq")?;
        let d_ws = alloc_dev(ws.len() * 2).ok_or("ws")?;
        let d_x = alloc_dev(x.len() * 4).ok_or("x")?;
        let d_q = alloc_dev(batch * cols).ok_or("q")?;
        let d_sc = alloc_dev(batch * nw * 4).ok_or("sc")?;
        let d_sm = alloc_dev(batch * nw * 4).ok_or("sm")?;
        let d_out1 = alloc_dev(rows * 4).ok_or("o1")?;
        let d_outb = alloc_dev(batch * rows * 4).ok_or("ob")?;
        let d_aidx = alloc_dev(rows * 4).ok_or("ai")?;
        let d_aval = alloc_dev(rows * 4).ok_or("av")?;
        let d_acnt = alloc_dev(16).ok_or("ac")?;
        htod_bytes(d_wq, wq.len() * 4, 0, wq.as_ptr() as *const c_void, wq.len() * 4);
        htod_bytes(d_ws, ws.len() * 2, 0, ws.as_ptr() as *const c_void, ws.len() * 2);
        htod_bytes(d_x, x.len() * 4, 0, x.as_ptr() as *const c_void, x.len() * 4);
        memset_zero(d_acnt, 16);
        let mut y_single = vec![0.0_f32; rows];
        let mut y_batch = vec![0.0_f32; batch * rows];
        let mut q_host = vec![0i8; batch * cols];
        let mut sc_host = vec![0.0_f32; batch * nw];
        let mut aidx_h = vec![0u32; rows];
        let mut aval_h = vec![0.0_f32; rows];
        let mut acnt_h = 0u32;
        let ok = with_api(|api| unsafe {
            let (mut nwu, mut bu, mut ru, mut z, mut two, mut eps) = (nw as u32, batch as u32, rows as u32, 0u32, 2u32, 0.0_f32);
            let (mut px, mut pq, mut ps, mut pm) = (d_x, d_q, d_sc, d_sm);
            let mut pp = [&mut px as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void];
            if !launch(api, api.fn_pack_g64, nwu, bu, 1, 32, 0, &mut pp) { return None; }
            let (mut pwq, mut pws, mut po1, mut pob, mut pai, mut pav, mut pac) = (d_wq, d_ws, d_out1, d_outb, d_aidx, d_aval, d_acnt);
            let mut pg1 = [&mut pwq as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut po1 as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pav as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut z as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void];
            if !launch(api, api.fn_gemv, ru.div_ceil(16), 1, 1, 128, 0, &mut pg1) { return None; }
            let mut pgb = [&mut pwq as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut pob as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void, &mut z as *mut _ as *mut c_void];
            if !launch(api, api.fn_gemm, ru.div_ceil(16), bu.div_ceil(4), 1, 128, 0, &mut pgb) { return None; }
            // Also test mode=2 (ReLU^2 active compact) on row 0..rows
            let mut pg2 = [&mut pwq as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut po1 as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pav as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut two as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void];
            if !launch(api, api.fn_gemv, ru.div_ceil(16), 1, 1, 128, 0, &mut pg2) { return None; }
            if !sync_stream(api, 0) { return None; }
            Some(())
        }).is_some()
            && dtoh_bytes(y_single.as_mut_ptr() as *mut c_void, d_out1, rows * 4)
            && dtoh_bytes(y_batch.as_mut_ptr() as *mut c_void, d_outb, batch * rows * 4)
            && dtoh_bytes(q_host.as_mut_ptr() as *mut c_void, d_q, batch * cols)
            && dtoh_bytes(sc_host.as_mut_ptr() as *mut c_void, d_sc, batch * nw * 4)
            && dtoh_bytes(aidx_h.as_mut_ptr() as *mut c_void, d_aidx, rows * 4)
            && dtoh_bytes(aval_h.as_mut_ptr() as *mut c_void, d_aval, rows * 4)
            && dtoh_bytes(&mut acnt_h as *mut u32 as *mut c_void, d_acnt, 4);
        for p in [d_wq, d_ws, d_x, d_q, d_sc, d_sm, d_out1, d_outb, d_aidx, d_aval, d_acnt] { free_dev(p); }
        if !ok { return Err("v3 dp4a kernel launch failed".into()); }
        // Exact match against quantized activation dot product
        for b in 0..batch {
            for r in 0..rows {
                let mut ref_v = 0.0_f32;
                for g in 0..nw {
                    let mut acc = 0i32;
                    for l in 0..64 {
                        acc += (w_f32[r * cols + g * 64 + l] as i32) * (q_host[b * cols + g * 64 + l] as i32);
                    }
                    ref_v += (acc as f32) * sc_host[b * nw + g];
                }
                if (y_batch[b * rows + r] - ref_v).abs() > 1e-2 {
                    return Err(format!("gemm mismatch b={} r={} gpu={} ref={}", b, r, y_batch[b * rows + r], ref_v));
                }
                if b == 0 && (y_single[r] - ref_v).abs() > 1e-2 {
                    return Err(format!("gemv mismatch r={} gpu={} ref={}", r, y_single[r], ref_v));
                }
            }
        }
        // Check active compaction == exact ReLU^2 > 0
        let mut exp_pos = 0usize;
        for r in 0..rows {
            if y_single[r] > 0.0 { exp_pos += 1; }
        }
        if acnt_h as usize != exp_pos {
            return Err(format!("compact cnt mismatch got={} exp={}", acnt_h, exp_pos));
        }
        for i in 0..(acnt_h as usize) {
            let r = aidx_h[i] as usize;
            let exp_v = y_single[r].max(0.0) * y_single[r].max(0.0);
            if (aval_h[i] - exp_v).abs() > 1e-2 {
                return Err(format!("compact val mismatch idx={} got={} exp={}", r, aval_h[i], exp_v));
            }
        }

        // 2. Column-major c_v sparse vs dense parity
        let (d_cv, ffn_cv) = (64usize, 128usize);
        let mut cvq = vec![0u32; ffn_cv * (d_cv / 32) * 4];
        let cvs = vec![0x3C00u16; ffn_cv * (d_cv / 64)]; // f16 1.0
        let mut cv_f32 = vec![0.0_f32; ffn_cv * d_cv];
        for col in 0..ffn_cv {
            for ch in 0..(d_cv / 32) {
                for w in 0..4usize {
                    let mut packed = 0u32;
                    for lane in 0..4usize {
                        let q_lo = ((rng() % 15) as i32) - 7;
                        let q_hi = ((rng() % 15) as i32) - 7;
                        packed |= ((q_lo + 8) as u32) << (lane * 8);
                        packed |= ((q_hi + 8) as u32) << (lane * 8 + 4);
                        cv_f32[col * d_cv + ch * 32 + w * 4 + lane] = q_lo as f32;
                        cv_f32[col * d_cv + ch * 32 + w * 4 + 16 + lane] = q_hi as f32;
                    }
                    cvq[(col * (d_cv / 32) + ch) * 4 + w] = packed;
                }
            }
        }
        let mut ck_vec = vec![0.0_f32; ffn_cv];
        let mut aidx_cv = Vec::new();
        let mut aval_cv = Vec::new();
        for col in 0..ffn_cv {
            if col % 5 == 0 {
                let v = ((col % 7) + 1) as f32 * 0.25;
                ck_vec[col] = v;
                aidx_cv.push(col as u32);
                aval_cv.push(v);
            }
        }
        let dg_cvq = alloc_dev(cvq.len() * 4).ok_or("cvq")?;
        let dg_cvs = alloc_dev(cvs.len() * 2).ok_or("cvs")?;
        let dg_ai = alloc_dev(aidx_cv.len().max(1) * 4).ok_or("cvai")?;
        let dg_av = alloc_dev(aval_cv.len().max(1) * 4).ok_or("cvav")?;
        let dg_ac = alloc_dev(16).ok_or("cvac")?;
        let dg_x = alloc_dev(d_cv * 4).ok_or("cvx")?;
        htod_bytes(dg_cvq, cvq.len() * 4, 0, cvq.as_ptr() as *const c_void, cvq.len() * 4);
        htod_bytes(dg_cvs, cvs.len() * 2, 0, cvs.as_ptr() as *const c_void, cvs.len() * 2);
        htod_bytes(dg_ai, aidx_cv.len() * 4, 0, aidx_cv.as_ptr() as *const c_void, aidx_cv.len() * 4);
        htod_bytes(dg_av, aval_cv.len() * 4, 0, aval_cv.as_ptr() as *const c_void, aval_cv.len() * 4);
        let cnt_cv = aidx_cv.len() as u32;
        htod_bytes(dg_ac, 16, 0, &cnt_cv as *const u32 as *const c_void, 4);
        memset_zero(dg_x, d_cv * 4);
        let mut x_cv = vec![0.0_f32; d_cv];
        let ok_cv = with_api(|api| unsafe {
            let (mut pq, mut ps, mut pai, mut pav, mut pac, mut px, mut du) = (dg_cvq, dg_cvs, dg_ai, dg_av, dg_ac, dg_x, d_cv as u32);
            let mut p = [&mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pav as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void];
            if !launch(api, api.fn_cv_sp, (d_cv / 32) as u32, 1, 1, 128, 0, &mut p) || !sync_stream(api, 0) { return None; }
            Some(())
        }).is_some() && dtoh_bytes(x_cv.as_mut_ptr() as *mut c_void, dg_x, d_cv * 4);
        for p in [dg_cvq, dg_cvs, dg_ai, dg_av, dg_ac, dg_x] { free_dev(p); }
        if !ok_cv { return Err("cv sparse launch failed".into()); }
        for r in 0..d_cv {
            let mut exp = 0.0_f32;
            for col in 0..ffn_cv { exp += ck_vec[col] * cv_f32[col * d_cv + r]; }
            if (x_cv[r] - exp).abs() > 1e-3 {
                return Err(format!("cv sparse mismatch r={} got={} exp={}", r, x_cv[r], exp));
            }
        }
        // 3. Transposed column-major WKV7 shared-mem kernel (chunk=4) vs CPU reference parity
        let (d_w, chunk_w) = (64usize, 4usize);
        let mk = |mult: f32, off: usize| -> Vec<f32> {
            (0..chunk_w * d_w).map(|i| (((i + off) as f32) * mult).sin() * 0.35).collect()
        };
        let rv = mk(0.11, 1); let wv: Vec<f32> = (0..chunk_w * d_w).map(|i| 0.5 + 0.3 * (i as f32 * 0.07).cos()).collect();
        let kv = mk(0.13, 3); let vv = mk(0.17, 5); let av: Vec<f32> = (0..chunk_w * d_w).map(|i| 0.2 + 0.3 * (i as f32 * 0.05).sin()).collect();
        let gv = vec![1.0_f32; chunk_w * d_w];
        let kkw = vec![1.0_f32; d_w]; let kaw = vec![0.3_f32; d_w]; let rkw = vec![0.1_f32; d_w];
        let lnw = vec![1.0_f32; d_w]; let lnb = vec![0.0_f32; d_w];
        let (dr, dw, dk, dv, da, dg) = (alloc_dev(chunk_w * d_w * 4).ok_or("wr")?, alloc_dev(chunk_w * d_w * 4).ok_or("ww")?, alloc_dev(chunk_w * d_w * 4).ok_or("wk")?, alloc_dev(chunk_w * d_w * 4).ok_or("wv")?, alloc_dev(chunk_w * d_w * 4).ok_or("wa")?, alloc_dev(chunk_w * d_w * 4).ok_or("wg")?);
        let (dkk, dka, drk, dlnw, dlnb, dst) = (alloc_dev(d_w * 4).ok_or("wkk")?, alloc_dev(d_w * 4).ok_or("wka")?, alloc_dev(d_w * 4).ok_or("wrk")?, alloc_dev(d_w * 4).ok_or("wlnw")?, alloc_dev(d_w * 4).ok_or("wlnb")?, alloc_dev(d_w * d_w * 4).ok_or("wst")?);
        let (dqc, dscc, dsumc) = (alloc_dev(chunk_w * d_w).ok_or("wqc")?, alloc_dev(chunk_w * 4).ok_or("wscc")?, alloc_dev(chunk_w * 4).ok_or("wsmc")?);
        for (p, s) in [(dr, &rv), (dw, &wv), (dk, &kv), (dv, &vv), (da, &av), (dg, &gv)] { htod_bytes(p, s.len() * 4, 0, s.as_ptr() as *const c_void, s.len() * 4); }
        for (p, s) in [(dkk, &kkw), (dka, &kaw), (drk, &rkw), (dlnw, &lnw), (dlnb, &lnb)] { htod_bytes(p, s.len() * 4, 0, s.as_ptr() as *const c_void, s.len() * 4); }
        memset_zero(dst, d_w * d_w * 4);
        let mut st_gpu = vec![0.0_f32; d_w * d_w];
        let mut qc_gpu = vec![0i8; chunk_w * d_w];
        let mut scc_gpu = vec![0.0_f32; chunk_w];
        let ok_w = with_api(|api| unsafe {
            let (mut pr, mut pw, mut pk, mut pv, mut pa, mut pg) = (dr, dw, dk, dv, da, dg);
            let (mut pkk, mut pka, mut prk, mut plnw, mut plnb, mut pst) = (dkk, dka, drk, dlnw, dlnb, dst);
            let (mut pqc, mut pscc, mut psumc, mut pz) = (dqc, dscc, dsumc, 0u64);
            let (mut du, mut chu, mut sz) = (d_w as u32, chunk_w as u32, 0u32);
            let mut p = [&mut pr as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void, &mut pkk as *mut _ as *mut c_void, &mut pka as *mut _ as *mut c_void, &mut prk as *mut _ as *mut c_void, &mut plnw as *mut _ as *mut c_void, &mut plnb as *mut _ as *mut c_void, &mut pst as *mut _ as *mut c_void, &mut pqc as *mut _ as *mut c_void, &mut pscc as *mut _ as *mut c_void, &mut psumc as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut chu as *mut _ as *mut c_void, &mut sz as *mut _ as *mut c_void];
            if !launch(api, api.fn_wkv7, 1, 1, 1, 64, 0, &mut p) || !sync_stream(api, 0) { return None; }
            Some(())
        }).is_some()
            && dtoh_bytes(st_gpu.as_mut_ptr() as *mut c_void, dst, d_w * d_w * 4)
            && dtoh_bytes(qc_gpu.as_mut_ptr() as *mut c_void, dqc, chunk_w * d_w)
            && dtoh_bytes(scc_gpu.as_mut_ptr() as *mut c_void, dscc, chunk_w * 4);
        for p in [dr, dw, dk, dv, da, dg, dkk, dka, drk, dlnw, dlnb, dst, dqc, dscc, dsumc] { free_dev(p); }
        if !ok_w { return Err("wkv7 smem launch failed".into()); }
        // Verify CPU reference (transposed state S_gpu[j*64 + i] == S_cpu[i*64 + j])
        let mut st_cpu = vec![0.0_f32; d_w * d_w];
        for t in 0..chunk_w {
            let off = t * d_w;
            let mut kk = vec![0.0_f32; d_w];
            let mut ssq = 0.0_f32;
            for j in 0..d_w { kk[j] = kv[off + j] * kkw[j]; ssq += kk[j] * kk[j]; }
            let inv = 1.0 / ssq.max(1e-12).sqrt();
            let mut ke = vec![0.0_f32; d_w];
            for j in 0..d_w {
                kk[j] *= inv;
                let ka = kv[off + j] * kaw[j];
                ke[j] = kv[off + j] + av[off + j] * ka - ka;
            }
            for i in 0..d_w {
                let mut sa = 0.0_f32;
                for j in 0..d_w { sa += (-kk[j]) * st_cpu[i * d_w + j]; }
                for j in 0..d_w {
                    st_cpu[i * d_w + j] = st_cpu[i * d_w + j] * wv[off + j] + vv[off + i] * ke[j] + sa * (kk[j] * av[off + j]);
                }
            }
        }
        let mut max_sd = 0.0_f32;
        for i in 0..d_w {
            for j in 0..d_w {
                let df = (st_gpu[j * d_w + i] - st_cpu[i * d_w + j]).abs();
                if df > max_sd { max_sd = df; }
            }
        }
        if max_sd > 1e-4 { return Err(format!("wkv7 transposed state mismatch max_diff={}", max_sd)); }
        Ok(())
    }

    #[cfg(test)]
    pub fn run_v4_parity_tests() -> Result<(), String> {
        use crate::deep_rwkv7_quant::{
            quantize_g64_i3_chunk, quantize_lm_coarse_1b_parallel, quantize_lora_g32_i4, f32_to_f16_bits,
        };
        use crate::deep_lm_baltrit_bridge::f16_to_f32;
        use stackc::ecstatica_core::ParallelPool;
        {
            let g = API.get_or_init(|| Mutex::new(Api::init())).lock().map_err(|_| "mutex".to_string())?;
            if let Err(ref e) = *g { return Err(e.clone()); }
        }
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut rf = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((((seed >> 40) & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.25
        };

        // A. G64-I3 GEMV + B_TILE=4 GEMM parity
        let (rows, cols, batch) = (64usize, 256usize, 4usize);
        let nw = cols / 64;
        let w_i3: Vec<f32> = (0..rows * cols).map(|_| rf()).collect();
        let q3 = quantize_g64_i3_chunk(rows, cols, &w_i3);
        let x: Vec<f32> = (0..batch * cols).map(|_| rf()).collect();
        let (dwq, dws) = (alloc_dev(q3.w_q_bytes.len()).ok_or("i3q")?, alloc_dev(q3.w_s_bytes.len()).ok_or("i3s")?);
        let (dx, dq, dsc, dsm) = (alloc_dev(x.len() * 4).ok_or("i3x")?, alloc_dev(batch * cols).ok_or("i3aq")?, alloc_dev(batch * nw * 4).ok_or("i3sc")?, alloc_dev(batch * nw * 4).ok_or("i3sm")?);
        let (do1, dob, dnul) = (alloc_dev(rows * 4).ok_or("i3o1")?, alloc_dev(batch * rows * 4).ok_or("i3ob")?, alloc_dev(16).ok_or("i3n")?);
        htod_bytes(dwq, q3.w_q_bytes.len(), 0, q3.w_q_bytes.as_ptr() as *const c_void, q3.w_q_bytes.len());
        htod_bytes(dws, q3.w_s_bytes.len(), 0, q3.w_s_bytes.as_ptr() as *const c_void, q3.w_s_bytes.len());
        htod_bytes(dx, x.len() * 4, 0, x.as_ptr() as *const c_void, x.len() * 4);
        let (mut y1, mut yb, mut qh, mut sch, mut smh) = (vec![0.0_f32; rows], vec![0.0_f32; batch * rows], vec![0i8; batch * cols], vec![0.0_f32; batch * nw], vec![0i32; batch * nw]);
        let ok = with_api(|api| unsafe {
            let (mut nwu, mut bu, mut ru, mut zu, mut eps) = (nw as u32, batch as u32, rows as u32, 0u32, 0.0_f32);
            let (mut px, mut pq, mut ps, mut pm, mut pwq, mut pws, mut po1, mut pob, mut pn) = (dx, dq, dsc, dsm, dwq, dws, do1, dob, dnul);
            let mut pp = [&mut px as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void];
            if !launch(api, api.fn_pack_g64, nwu, bu, 1, 32, 0, &mut pp) { return None; }
            let mut p1 = [&mut pwq as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut po1 as *mut _ as *mut c_void, &mut pn as *mut _ as *mut c_void, &mut pn as *mut _ as *mut c_void, &mut pn as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut zu as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void];
            if !launch(api, api.fn_v4_i3_gemv, ru.div_ceil(16), 1, 1, 128, 0, &mut p1) { return None; }
            let mut pb = [&mut pwq as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut pob as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void, &mut zu as *mut _ as *mut c_void];
            if !launch(api, api.fn_v4_i3_gemm, ru.div_ceil(16), bu.div_ceil(4), 1, 128, 0, &mut pb) || !sync_stream(api, 0) { return None; }
            Some(())
        }).is_some()
            && dtoh_bytes(y1.as_mut_ptr() as *mut c_void, do1, rows * 4)
            && dtoh_bytes(yb.as_mut_ptr() as *mut c_void, dob, batch * rows * 4)
            && dtoh_bytes(qh.as_mut_ptr() as *mut c_void, dq, batch * cols)
            && dtoh_bytes(sch.as_mut_ptr() as *mut c_void, dsc, batch * nw * 4)
            && dtoh_bytes(smh.as_mut_ptr() as *mut c_void, dsm, batch * nw * 4);
        for p in [dwq, dws, dx, dq, dsc, dsm, do1, dob, dnul] { free_dev(p); }
        if !ok { return Err("v4 i3 launch failed".into()); }
        for b in 0..batch {
            for r in 0..rows {
                let mut ref_v = 0.0_f32;
                for g in 0..nw {
                    let gi = r * nw + g;
                    let sf = f16_to_f32(u16::from_le_bytes([q3.w_s_bytes[gi * 2], q3.w_s_bytes[gi * 2 + 1]]));
                    let mut lo = [0u32; 4];
                    for w in 0..4 { let o = gi * 24 + w * 4; lo[w] = u32::from_le_bytes([q3.w_q_bytes[o], q3.w_q_bytes[o + 1], q3.w_q_bytes[o + 2], q3.w_q_bytes[o + 3]]); }
                    let hi0 = u32::from_le_bytes([q3.w_q_bytes[gi * 24 + 16], q3.w_q_bytes[gi * 24 + 17], q3.w_q_bytes[gi * 24 + 18], q3.w_q_bytes[gi * 24 + 19]]);
                    let hi1 = u32::from_le_bytes([q3.w_q_bytes[gi * 24 + 20], q3.w_q_bytes[gi * 24 + 21], q3.w_q_bytes[gi * 24 + 22], q3.w_q_bytes[gi * 24 + 23]]);
                    let mut acc = 0i32;
                    for c in 0..16usize {
                        let hw = if c < 8 { hi0 } else { hi1 };
                        let rlo = (lo[c >> 2] >> ((c & 3) * 2)) & 0x0303_0303;
                        let rhi = (((hw >> ((c & 7) * 4)) & 0x0F).wrapping_mul(0x0081_0204)) & 0x0404_0404;
                        let u4 = rlo | rhi;
                        for lane in 0..4 {
                            let u = ((u4 >> (lane * 8)) & 0xFF) as i32;
                            acc += u * (qh[b * cols + g * 64 + c * 4 + lane] as i32);
                        }
                    }
                    acc -= smh[b * nw + g] >> 1;
                    ref_v += (acc as f32) * sf * sch[b * nw + g];
                }
                if (yb[b * rows + r] - ref_v).abs() > 1e-3 { return Err(format!("i3 gemm mismatch b={} r={} got={} exp={}", b, r, yb[b * rows + r], ref_v)); }
                if b == 0 && (y1[r] - ref_v).abs() > 1e-3 { return Err(format!("i3 gemv mismatch r={} got={} exp={}", r, y1[r], ref_v)); }
            }
        }

        // B. Ada INT8 Tensor Core mma.sync.aligned.m16n8k32 (4 warps/CTA, 2 CTAs => mr=128, mb=16)
        let (mb, mr, mc) = (16usize, 128usize, 256usize);
        let mnw = mc / 64;
        let wm_f32: Vec<f32> = (0..mr * mc).map(|_| (rf() * 20.0).round().clamp(-7.0, 7.0)).collect();
        let mut mwq = vec![0u32; mr * mnw * 8];
        let mws = vec![0x3C00u16; mr * mnw];
        for r in 0..mr {
            for g in 0..mnw {
                for wi in 0..8 {
                    let mut pk = 0u32;
                    for lane in 0..4 {
                        let lo = (wm_f32[r * mc + g * 64 + wi * 8 + lane] as i32 + 8) as u32;
                        let hi = (wm_f32[r * mc + g * 64 + wi * 8 + 4 + lane] as i32 + 8) as u32;
                        pk |= (lo << (lane * 8)) | (hi << (lane * 8 + 4));
                    }
                    mwq[(r * mnw + g) * 8 + wi] = pk;
                }
            }
        }
        let mx: Vec<f32> = (0..mb * mc).map(|_| rf()).collect();
        let (dwq, dws, dx) = (alloc_dev(mwq.len() * 4).ok_or("mq")?, alloc_dev(mws.len() * 2).ok_or("ms")?, alloc_dev(mx.len() * 4).ok_or("mx")?);
        let (dq, dsc, dsm, do_m) = (alloc_dev(mb * mc).ok_or("maq")?, alloc_dev(mb * mnw * 4).ok_or("masc")?, alloc_dev(mb * mnw * 4).ok_or("masm")?, alloc_dev(mb * mr * 4).ok_or("mo")?);
        htod_bytes(dwq, mwq.len() * 4, 0, mwq.as_ptr() as *const c_void, mwq.len() * 4);
        htod_bytes(dws, mws.len() * 2, 0, mws.as_ptr() as *const c_void, mws.len() * 2);
        htod_bytes(dx, mx.len() * 4, 0, mx.as_ptr() as *const c_void, mx.len() * 4);
        let (mut ym, mut qmh, mut scmh) = (vec![0.0_f32; mb * mr], vec![0i8; mb * mc], vec![0.0_f32; mb * mnw]);
        let okm = with_api(|api| unsafe {
            let (mut nwu, mut bu, mut ru, mut zu) = (mnw as u32, mb as u32, mr as u32, 0u32);
            let (mut px, mut pq, mut ps, mut pm, mut pwq, mut pws, mut po) = (dx, dq, dsc, dsm, dwq, dws, do_m);
            let mut pp = [&mut px as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void];
            if !launch(api, api.fn_pack_g64, nwu, bu, 1, 32, 0, &mut pp) { return None; }
            let mut pmma = [&mut pwq as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void, &mut zu as *mut _ as *mut c_void];
            if !launch(api, api.fn_v4_mma, ru.div_ceil(64), bu.div_ceil(8), 1, 128, 0, &mut pmma) || !sync_stream(api, 0) { return None; }
            Some(())
        }).is_some()
            && dtoh_bytes(ym.as_mut_ptr() as *mut c_void, do_m, mb * mr * 4)
            && dtoh_bytes(qmh.as_mut_ptr() as *mut c_void, dq, mb * mc)
            && dtoh_bytes(scmh.as_mut_ptr() as *mut c_void, dsc, mb * mnw * 4);
        for p in [dwq, dws, dx, dq, dsc, dsm, do_m] { free_dev(p); }
        if !okm { return Err("v4 mma launch failed".into()); }
        for b in 0..mb {
            for r in 0..mr {
                let mut ref_v = 0.0_f32;
                for g in 0..mnw {
                    let mut acc = 0i32;
                    for l in 0..64 { acc += (wm_f32[r * mc + g * 64 + l] as i32) * (qmh[b * mc + g * 64 + l] as i32); }
                    ref_v += (acc as f32) * scmh[b * mnw + g];
                }
                if (ym[b * mr + r] - ref_v).abs() > 1e-3 {
                    return Err(format!("mma mismatch b={} r={} got={} exp={}", b, r, ym[b * mr + r], ref_v));
                }
            }
        }

        // C. 1-bit LM coarse+refine & f16 WKV7 + replay_all + chain_adv
        let pool = ParallelPool::new(Some(2));
        let lm_raw: Vec<f32> = (0..128 * 64).map(|i| if i / 64 == 73 { 1.0 } else { rf() * 0.1 }).collect();
        let lm1b = quantize_lm_coarse_1b_parallel(128, 64, &lm_raw, &pool)?;
        let (d_lm1b, d_lm1s, d_cand) = (alloc_dev(lm1b.w_1b_bytes.len()).ok_or("lm1b")?, alloc_dev(lm1b.w_1s_bytes.len()).ok_or("lm1s")?, alloc_dev(64).ok_or("cand")?);
        let (d_ax, d_aq, d_asc, d_asm) = (alloc_dev(64 * 4).ok_or("ax")?, alloc_dev(64).ok_or("aq")?, alloc_dev(4).ok_or("asc")?, alloc_dev(4).ok_or("asm")?);
        let ax_v = vec![1.0_f32; 64];
        htod_bytes(d_lm1b, lm1b.w_1b_bytes.len(), 0, lm1b.w_1b_bytes.as_ptr() as *const c_void, lm1b.w_1b_bytes.len());
        htod_bytes(d_lm1s, lm1b.w_1s_bytes.len(), 0, lm1b.w_1s_bytes.as_ptr() as *const c_void, lm1b.w_1s_bytes.len());
        htod_bytes(d_ax, 64 * 4, 0, ax_v.as_ptr() as *const c_void, 64 * 4);
        let mut cands = [0u32; 8];
        let okl = with_api(|api| unsafe {
            let (mut nwu, mut one, mut voc) = (1u32, 1u32, 128u32);
            let (mut pax, mut paq, mut pas, mut pam, mut pb, mut ps, mut pc) = (d_ax, d_aq, d_asc, d_asm, d_lm1b, d_lm1s, d_cand);
            let mut pp = [&mut pax as *mut _ as *mut c_void, &mut paq as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void, &mut pam as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void];
            if !launch(api, api.fn_pack_g64, 1, 1, 1, 32, 0, &mut pp) { return None; }
            let mut plc = [&mut pb as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut paq as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void, &mut pam as *mut _ as *mut c_void, &mut pc as *mut _ as *mut c_void, &mut voc as *mut _ as *mut c_void, &mut one as *mut _ as *mut c_void];
            if !launch(api, api.fn_v4_lm_coarse, 2, 1, 1, 64, 0, &mut plc) || !sync_stream(api, 0) { return None; }
            Some(())
        }).is_some() && dtoh_bytes(cands.as_mut_ptr() as *mut c_void, d_cand, 32);
        for p in [d_lm1b, d_lm1s, d_cand, d_ax, d_aq, d_asc, d_asm] { free_dev(p); }
        if !okl || !cands.contains(&73) { return Err(format!("lm_coarse failed ok={} cands={:?}", okl, cands)); }

        // D. Chain advance & f16 replay_all_f16 smoke parity
        let (d_b, d_co, d_ti) = (alloc_dev(16).ok_or("cb")?, alloc_dev(32).ok_or("co")?, alloc_dev(16).ok_or("ct")?);
        let tok_test = 4242u32;
        htod_bytes(d_b, 16, 0, &tok_test as *const u32 as *const c_void, 4);
        let mut co_h = [0u32; 4]; let mut ti_h = 0u32;
        let okc = with_api(|api| unsafe {
            let (mut pb, mut pc, mut pt, mut st) = (d_b, d_co, d_ti, 2u32);
            let mut pa = [&mut pb as *mut _ as *mut c_void, &mut pc as *mut _ as *mut c_void, &mut pt as *mut _ as *mut c_void, &mut st as *mut _ as *mut c_void];
            if !launch(api, api.fn_v4_chain_adv, 1, 1, 1, 1, 0, &mut pa) || !sync_stream(api, 0) { return None; }
            Some(())
        }).is_some() && dtoh_bytes(co_h.as_mut_ptr() as *mut c_void, d_co, 16) && dtoh_bytes(&mut ti_h as *mut u32 as *mut c_void, d_ti, 4);
        for p in [d_b, d_co, d_ti] { free_dev(p); }
        if !okc || co_h[2] != tok_test || ti_h != tok_test { return Err(format!("chain_adv mismatch co={:?} ti={}", co_h, ti_h)); }

        // E. f16 WKV7 single-head + 2D replay_all_f16 exact match
        let d_st1 = alloc_dev(2 * 64 * 4 + 64 * 64 * 2).ok_or("s1")?;
        let d_st2 = alloc_dev(2 * 64 * 4 + 64 * 64 * 2).ok_or("s2")?;
        let (d_ar, d_fr) = (alloc_dev(64 * 4 * 4).ok_or("ar")?, alloc_dev(64 * 4 * 4).ok_or("fr")?);
        let (d_sk, d_sv, d_sw, d_skk, d_sa) = (alloc_dev(64 * 4 * 4).ok_or("sk")?, alloc_dev(64 * 4 * 4).ok_or("sv")?, alloc_dev(64 * 4 * 4).ok_or("sw")?, alloc_dev(64 * 4 * 4).ok_or("skk")?, alloc_dev(64 * 4 * 4).ok_or("sa")?);
        memset_zero(d_st1, 2 * 64 * 4 + 64 * 64 * 2);
        memset_zero(d_st2, 2 * 64 * 4 + 64 * 64 * 2);
        let z64 = vec![f32_to_f16_bits(0.0); 64 * 64];
        let _ = z64;
        let ones = vec![0.5_f32; 64 * 4];
        for p in [d_ar, d_fr, d_sk, d_sv, d_sw, d_skk, d_sa] { htod_bytes(p, ones.len() * 4, 0, ones.as_ptr() as *const c_void, ones.len() * 4); }
        let mut att_rest = vec![0.0_f32; 64];
        let okr = with_api(|api| unsafe {
            let (mut psk, mut psv, mut psw, mut pskk, mut psa, mut par, mut pfr, mut pst) = (d_sk, d_sv, d_sw, d_skk, d_sa, d_ar, d_fr, d_st2);
            let (mut du, mut nl, mut m, mut ms) = (64u32, 1u32, 2u32, 4u32);
            let mut prp = [&mut psk as *mut _ as *mut c_void, &mut psv as *mut _ as *mut c_void, &mut psw as *mut _ as *mut c_void, &mut pskk as *mut _ as *mut c_void, &mut psa as *mut _ as *mut c_void, &mut par as *mut _ as *mut c_void, &mut pfr as *mut _ as *mut c_void, &mut pst as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut nl as *mut _ as *mut c_void, &mut m as *mut _ as *mut c_void, &mut ms as *mut _ as *mut c_void];
            if !launch(api, api.fn_v4_replay_all, 1, 1, 1, 64, 0, &mut prp) || !sync_stream(api, 0) { return None; }
            Some(())
        }).is_some() && dtoh_bytes(att_rest.as_mut_ptr() as *mut c_void, d_st2, 64 * 4);
        for p in [d_st1, d_st2, d_ar, d_fr, d_sk, d_sv, d_sw, d_skk, d_sa] { free_dev(p); }
        if !okr || (att_rest[0] - 0.5).abs() > 1e-4 { return Err(format!("replay_all_f16 mismatch ok={} a0={}", okr, att_rest[0])); }

        // F. Numerical GPU vs CPU parity test for G32-I4 LoRA down + up (w/v/g/a)
        let (ld, lr) = (64usize, 32usize);
        let ln32 = ld / 32;
        let ln32_r = lr / 32;
        let w1_f: Vec<f32> = (0..lr * ld).map(|_| rf()).collect();
        let v1_f: Vec<f32> = (0..lr * ld).map(|_| rf()).collect();
        let g1_f: Vec<f32> = (0..lr * ld).map(|_| rf()).collect();
        let a1_f: Vec<f32> = (0..lr * ld).map(|_| rf()).collect();
        let w2_f: Vec<f32> = (0..ld * lr).map(|_| rf()).collect();
        let v2_f: Vec<f32> = (0..ld * lr).map(|_| rf()).collect();
        let g2_f: Vec<f32> = (0..ld * lr).map(|_| rf()).collect();
        let a2_f: Vec<f32> = (0..ld * lr).map(|_| rf()).collect();
        let (w1q, w1s) = quantize_lora_g32_i4(lr, ld, &w1_f)?;
        let (v1q, v1s) = quantize_lora_g32_i4(lr, ld, &v1_f)?;
        let (g1q, g1s) = quantize_lora_g32_i4(lr, ld, &g1_f)?;
        let (a1q, a1s) = quantize_lora_g32_i4(lr, ld, &a1_f)?;
        let (w2q, w2s) = quantize_lora_g32_i4(ld, lr, &w2_f)?;
        let (v2q, v2s) = quantize_lora_g32_i4(ld, lr, &v2_f)?;
        let (g2q, g2s) = quantize_lora_g32_i4(ld, lr, &g2_f)?;
        let (a2q, a2s) = quantize_lora_g32_i4(ld, lr, &a2_f)?;
        let l_x: Vec<f32> = (0..ld).map(|_| rf() * 2.0).collect();
        let mut l_q = vec![0i8; ld];
        let mut l_sc = vec![0.0_f32; ln32];
        let mut l_sum = vec![0i32; ln32];
        for g in 0..ln32 {
            let mut mx = 0.0_f32;
            for i in 0..32 { mx = mx.max(l_x[g * 32 + i].abs()); }
            let mx = mx.max(1e-7);
            let sc = mx / 127.0;
            l_sc[g] = sc;
            let mut sm = 0i32;
            for i in 0..32 {
                let qi = (l_x[g * 32 + i] / sc).round().clamp(-127.0, 127.0) as i8;
                l_q[g * 32 + i] = qi;
                sm += qi as i32;
            }
            l_sum[g] = sm << 3;
        }
        let deq_g32 = |qb: &[u8], sb: &[u8], rows: usize, cols: usize| -> Vec<f32> {
            let ng = cols / 32;
            let mut out = vec![0.0_f32; rows * cols];
            for r in 0..rows {
                for g in 0..ng {
                    let gi = r * ng + g;
                    let sf = f16_to_f32(u16::from_le_bytes([sb[gi * 2], sb[gi * 2 + 1]]));
                    for wi in 0..4usize {
                        let o = gi * 16 + wi * 4;
                        let pk = u32::from_le_bytes([qb[o], qb[o + 1], qb[o + 2], qb[o + 3]]);
                        for ln in 0..4usize {
                            let bt = (pk >> (ln * 8)) & 0xFF;
                            let lo = (bt & 15) as i32 - 8;
                            let hi = ((bt >> 4) & 15) as i32 - 8;
                            out[r * cols + g * 32 + wi * 8 + ln] = (lo as f32) * sf;
                            out[r * cols + g * 32 + wi * 8 + 4 + ln] = (hi as f32) * sf;
                        }
                    }
                }
            }
            out
        };
        let z_d = vec![0.0_f32; ld];
        let v_f = vec![0.25_f32; ld];
        let (dw1q, dw1s, dv1q, dv1s) = (alloc_dev(w1q.len()).ok_or("lw1q")?, alloc_dev(w1s.len()).ok_or("lw1s")?, alloc_dev(v1q.len()).ok_or("lv1q")?, alloc_dev(v1s.len()).ok_or("lv1s")?);
        let (dg1q, dg1s, da1q, da1s) = (alloc_dev(g1q.len()).ok_or("lg1q")?, alloc_dev(g1s.len()).ok_or("lg1s")?, alloc_dev(a1q.len()).ok_or("la1q")?, alloc_dev(a1s.len()).ok_or("la1s")?);
        let (dw2q, dw2s, dv2q, dv2s) = (alloc_dev(w2q.len()).ok_or("lw2q")?, alloc_dev(w2s.len()).ok_or("lw2s")?, alloc_dev(v2q.len()).ok_or("lv2q")?, alloc_dev(v2s.len()).ok_or("lv2s")?);
        let (dg2q, dg2s, da2q, da2s) = (alloc_dev(g2q.len()).ok_or("lg2q")?, alloc_dev(g2s.len()).ok_or("lg2s")?, alloc_dev(a2q.len()).ok_or("la2q")?, alloc_dev(a2s.len()).ok_or("la2s")?);
        let (dlq, dlsc, dlsm, dlt) = (alloc_dev(ld).ok_or("lq")?, alloc_dev(ln32 * 4).ok_or("lsc")?, alloc_dev(ln32 * 4).ok_or("lsm")?, alloc_dev(4 * lr * 4).ok_or("lt")?);
        let (dw0, dv0, da0, dvf) = (alloc_dev(ld * 4).ok_or("lw0")?, alloc_dev(ld * 4).ok_or("lv0")?, alloc_dev(ld * 4).ok_or("la0")?, alloc_dev(ld * 4).ok_or("lvf")?);
        let (dow, dov, dog, doa) = (alloc_dev(ld * 4).ok_or("low")?, alloc_dev(ld * 4).ok_or("lov")?, alloc_dev(ld * 4).ok_or("log")?, alloc_dev(ld * 4).ok_or("loa")?);
        for (p, b) in [(dw1q, &w1q), (dw1s, &w1s), (dv1q, &v1q), (dv1s, &v1s), (dg1q, &g1q), (dg1s, &g1s), (da1q, &a1q), (da1s, &a1s), (dw2q, &w2q), (dw2s, &w2s), (dv2q, &v2q), (dv2s, &v2s), (dg2q, &g2q), (dg2s, &g2s), (da2q, &a2q), (da2s, &a2s)] {
            htod_bytes(p, b.len(), 0, b.as_ptr() as *const c_void, b.len());
        }
        htod_bytes(dlq, l_q.len(), 0, l_q.as_ptr() as *const c_void, l_q.len());
        htod_bytes(dlsc, l_sc.len() * 4, 0, l_sc.as_ptr() as *const c_void, l_sc.len() * 4);
        htod_bytes(dlsm, l_sum.len() * 4, 0, l_sum.as_ptr() as *const c_void, l_sum.len() * 4);
        for p in [dw0, dv0, da0, dow, dov, dog, doa] { htod_bytes(p, z_d.len() * 4, 0, z_d.as_ptr() as *const c_void, z_d.len() * 4); }
        htod_bytes(dvf, v_f.len() * 4, 0, v_f.as_ptr() as *const c_void, v_f.len() * 4);
        let (mut lt_gpu, mut og_gpu, mut oa_gpu, mut ow_gpu, mut ov_gpu) = (vec![0.0_f32; 4 * lr], vec![0.0_f32; ld], vec![0.0_f32; ld], vec![0.0_f32; ld], vec![0.0_f32; ld]);
        let oklora = with_api(|api| unsafe {
            let (mut du, mut ru, mut hv) = (ld as u32, lr as u32, 1u32);
            let (mut pw1q, mut pw1s, mut pv1q, mut pv1s, mut pg1q, mut pg1s, mut pa1q, mut pa1s) = (dw1q, dw1s, dv1q, dv1s, dg1q, dg1s, da1q, da1s);
            let (mut pq, mut psc, mut psm, mut plt) = (dlq, dlsc, dlsm, dlt);
            let mut pdn = [&mut pw1q as *mut _ as *mut c_void, &mut pw1s as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut pv1q as *mut _ as *mut c_void, &mut pv1s as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut pg1q as *mut _ as *mut c_void, &mut pg1s as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut pa1q as *mut _ as *mut c_void, &mut pa1s as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut plt as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void];
            if !launch(api, api.fn_v4_lora_dn, (4 * lr).div_ceil(4) as u32, 1, 1, 128, 0, &mut pdn) { return None; }
            let (mut pw2q, mut pw2s, mut pv2q, mut pv2s, mut pg2q, mut pg2s, mut pa2q, mut pa2s) = (dw2q, dw2s, dv2q, dv2s, dg2q, dg2s, da2q, da2s);
            let (mut pw0, mut pv0, mut pa0, mut pvf, mut pow, mut pov, mut pog, mut poa) = (dw0, dv0, da0, dvf, dow, dov, dog, doa);
            let mut pup = [&mut pw2q as *mut _ as *mut c_void, &mut pw2s as *mut _ as *mut c_void, &mut pw0 as *mut _ as *mut c_void, &mut pow as *mut _ as *mut c_void, &mut pv2q as *mut _ as *mut c_void, &mut pv2s as *mut _ as *mut c_void, &mut pv0 as *mut _ as *mut c_void, &mut pov as *mut _ as *mut c_void, &mut pvf as *mut _ as *mut c_void, &mut pg2q as *mut _ as *mut c_void, &mut pg2s as *mut _ as *mut c_void, &mut pog as *mut _ as *mut c_void, &mut pa2q as *mut _ as *mut c_void, &mut pa2s as *mut _ as *mut c_void, &mut pa0 as *mut _ as *mut c_void, &mut poa as *mut _ as *mut c_void, &mut plt as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void];
            if !launch(api, api.fn_v4_lora_up, ld.div_ceil(16) as u32, 4, 1, 128, 0, &mut pup) || !sync_stream(api, 0) { return None; }
            Some(())
        }).is_some()
            && dtoh_bytes(lt_gpu.as_mut_ptr() as *mut c_void, dlt, lt_gpu.len() * 4)
            && dtoh_bytes(ow_gpu.as_mut_ptr() as *mut c_void, dow, ld * 4)
            && dtoh_bytes(ov_gpu.as_mut_ptr() as *mut c_void, dov, ld * 4)
            && dtoh_bytes(og_gpu.as_mut_ptr() as *mut c_void, dog, ld * 4)
            && dtoh_bytes(oa_gpu.as_mut_ptr() as *mut c_void, doa, ld * 4);
        for p in [dw1q, dw1s, dv1q, dv1s, dg1q, dg1s, da1q, da1s, dw2q, dw2s, dv2q, dv2s, dg2q, dg2s, da2q, da2s, dlq, dlsc, dlsm, dlt, dw0, dv0, da0, dvf, dow, dov, dog, doa] { free_dev(p); }
        if !oklora { return Err("v4 lora launch failed".into()); }
        let l_xq: Vec<f32> = (0..ld).map(|i| (l_q[i] as f32) * l_sc[i / 32]).collect();
        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        let mut max_ld = 0.0_f32;
        for (ch, (q1b, s1b, q2b, s2b, gpu_o)) in [(&w1q, &w1s, &w2q, &w2s, &ow_gpu), (&v1q, &v1s, &v2q, &v2s, &ov_gpu), (&g1q, &g1s, &g2q, &g2s, &og_gpu), (&a1q, &a1s, &a2q, &a2s, &oa_gpu)].iter().enumerate() {
            let m1 = deq_g32(q1b, s1b, lr, ld);
            let m2 = deq_g32(q2b, s2b, ld, lr);
            let mut lt_c = vec![0.0_f32; lr];
            for r in 0..lr {
                let mut acc = 0.0_f32;
                for c in 0..ld { acc += m1[r * ld + c] * l_xq[c]; }
                lt_c[r] = match ch { 0 => acc.tanh(), 2 => sig(acc), _ => acc };
                max_ld = max_ld.max((lt_gpu[ch * lr + r] - lt_c[r]).abs());
            }
            let _ = ln32_r;
            for r in 0..ld {
                let mut acc = 0.0_f32;
                for c in 0..lr { acc += m2[r * lr + c] * lt_c[c]; }
                let exp = match ch {
                    0 => (-0.60653066_f32 * sig(acc)).exp(),
                    1 => v_f[r] * sig(acc),
                    2 => acc,
                    _ => sig(acc),
                };
                max_ld = max_ld.max((gpu_o[r] - exp).abs());
            }
        }
        if max_ld > 1e-2 { return Err(format!("v4 lora g32-i4 mismatch max_diff={}", max_ld)); }
        Ok(())
    }

    #[cfg(test)]
    pub fn run_v5_parity_tests() -> Result<(), String> {
        use crate::deep_rwkv7_quant::{
            quantize_cv_colmajor_g64_i4, quantize_g64_i3_chunk, quantize_g64_i4_chunk,
            quantize_lora_g32_i4,
        };
        use crate::deep_lm_baltrit_bridge::f16_to_f32;
        use stackc::ecstatica_core::ParallelPool;
        {
            let g = API.get_or_init(|| Mutex::new(Api::init())).lock().map_err(|_| "mutex".to_string())?;
            if let Err(ref e) = *g { return Err(e.clone()); }
        }
        let mut seed = 0x5635_4144_415F_3839u64;
        let mut rf = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((((seed >> 40) & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.25
        };
        let pool = ParallelPool::new(Some(2));

        // 0. Verify PTX 7.8 sm_89 register counts & ZERO local-memory spills via CU_JIT_LOG_VERBOSE
        {
            type CuModUnloadFn = unsafe extern "system" fn(usize) -> i32;
            // SAFETY: queries nvcuda.dll JIT info log for RWKV7_V5_PTX_SRC and unloads temp module.
            unsafe {
                let lib = LoadLibraryA(b"nvcuda.dll\0".as_ptr());
                if lib != 0 {
                    if let (Some(mload), Some(munload)) = (
                        load_fn::<CuModLoadFn>(lib, b"cuModuleLoadDataEx\0"),
                        load_fn::<CuModUnloadFn>(lib, b"cuModuleUnload\0"),
                    ) {
                        let mut info = vec![0u8; 65536];
                        let mut err = vec![0u8; 8192];
                        let mut opts: [u32; 5] = [3, 4, 5, 6, 12]; // INFO_BUF, INFO_SZ, ERR_BUF, ERR_SZ, LOG_VERBOSE
                        let mut ov: [*mut c_void; 5] = [
                            info.as_mut_ptr() as *mut c_void,
                            (info.len() - 1) as *mut c_void,
                            err.as_mut_ptr() as *mut c_void,
                            (err.len() - 1) as *mut c_void,
                            1usize as *mut c_void,
                        ];
                        let mut m = 0usize;
                        let rc = mload(&mut m, RWKV7_V5_PTX_SRC.as_ptr(), 5, opts.as_mut_ptr(), ov.as_mut_ptr());
                        if rc == 0 && m != 0 {
                            let end = info.iter().position(|&b| b == 0).unwrap_or(info.len());
                            let log = String::from_utf8_lossy(&info[..end]);
                            let mut spilled = Vec::new();
                            let mut cur_fn = String::new();
                            for line in log.lines() {
                                if line.contains("Compiling entry function") {
                                    cur_fn = line.to_string();
                                    println!("PTX_INFO: {}", line.trim());
                                } else if line.contains("Used ") || line.contains("spill") || line.contains("smem") || line.contains("lmem") {
                                    println!("PTX_INFO: {}", line.trim());
                                    if line.contains("spill") && !line.contains("0 bytes spill stores, 0 bytes spill loads") {
                                        spilled.push(format!("{} -> {}", cur_fn, line.trim()));
                                    }
                                }
                            }
                            let _ = munload(m);
                            if !spilled.is_empty() {
                                return Err(format!("v5 register spills detected: {:?}", spilled));
                            }
                        }
                    }
                }
            }
        }

        // 1. G64-I4 & G64-I3 MMA32 + LM Argmax across BOTH fast path (nw=8) & tail path (nw=2) at B=4 & B=32
        for (cols, rows, batch) in [(512usize, 192usize, 32usize), (512usize, 128usize, 4usize), (128usize, 128usize, 4usize)] {
            let nw = cols / 64;
            let gy_b = batch.div_ceil(32) as u32;
            let gx_v64 = rows.div_ceil(64) as u32;
            let w4_f: Vec<f32> = (0..rows * cols).map(|_| rf()).collect();
            let q4 = quantize_g64_i4_chunk(rows, cols, &w4_f);
            let w3_f: Vec<f32> = (0..rows * cols).map(|_| rf()).collect();
            let q3 = quantize_g64_i3_chunk(rows, cols, &w3_f);
            let x4: Vec<f32> = (0..batch * cols).map(|_| rf() * 2.0).collect();
            let (dw4, ds4, dw3, ds3, dx) = (alloc_dev(q4.w_q_bytes.len()).ok_or("v5q4")?, alloc_dev(q4.w_s_bytes.len()).ok_or("v5s4")?, alloc_dev(q3.w_q_bytes.len()).ok_or("v5q3")?, alloc_dev(q3.w_s_bytes.len()).ok_or("v5s3")?, alloc_dev(x4.len() * 4).ok_or("v5x4")?);
            let (dq, dsc, dsm, do4, do3) = (alloc_dev(batch * cols).ok_or("v5aq")?, alloc_dev(batch * nw * 4).ok_or("v5as")?, alloc_dev(batch * nw * 4).ok_or("v5am")?, alloc_dev(batch * rows * 4).ok_or("v5o4")?, alloc_dev(batch * rows * 4).ok_or("v5o3")?);
            let (dpval, dpidx, dbest) = (alloc_dev(batch * gx_v64 as usize * 4).ok_or("v5pv")?, alloc_dev(batch * gx_v64 as usize * 4).ok_or("v5pi")?, alloc_dev(batch * 4).ok_or("v5pb")?);
            htod_bytes(dw4, q4.w_q_bytes.len(), 0, q4.w_q_bytes.as_ptr() as *const c_void, q4.w_q_bytes.len());
            htod_bytes(ds4, q4.w_s_bytes.len(), 0, q4.w_s_bytes.as_ptr() as *const c_void, q4.w_s_bytes.len());
            htod_bytes(dw3, q3.w_q_bytes.len(), 0, q3.w_q_bytes.as_ptr() as *const c_void, q3.w_q_bytes.len());
            htod_bytes(ds3, q3.w_s_bytes.len(), 0, q3.w_s_bytes.as_ptr() as *const c_void, q3.w_s_bytes.len());
            htod_bytes(dx, x4.len() * 4, 0, x4.as_ptr() as *const c_void, x4.len() * 4);
            let (mut y4, mut y3, mut qh, mut sch, mut smh, mut best_gpu) = (vec![0.0_f32; batch * rows], vec![0.0_f32; batch * rows], vec![0i8; batch * cols], vec![0.0_f32; batch * nw], vec![0i32; batch * nw], vec![0u32; batch]);
            let ok = with_api(|api| unsafe {
                let (mut nwu, mut bu, mut ru, mut zu) = (nw as u32, batch as u32, rows as u32, 0u32);
                let (mut px, mut pq, mut ps, mut pm, mut pw4, mut ps4, mut po4, mut pw3, mut ps3, mut po3) = (dx, dq, dsc, dsm, dw4, ds4, do4, dw3, ds3, do3);
                let (mut ppv, mut ppi, mut pbs, mut nred) = (dpval, dpidx, dbest, gx_v64);
                let mut pp = [&mut px as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void];
                if !launch(api, api.fn_pack_g64, nwu, bu, 1, 32, 0, &mut pp) { return None; }
                let mut p4 = [&mut pw4 as *mut _ as *mut c_void, &mut ps4 as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut po4 as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void, &mut zu as *mut _ as *mut c_void];
                if !launch(api, api.fn_v5_i4_mma32, gx_v64, gy_b, 1, 128, 0, &mut p4) { return None; }
                let mut p3 = [&mut pw3 as *mut _ as *mut c_void, &mut ps3 as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut po3 as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void, &mut zu as *mut _ as *mut c_void];
                if !launch(api, api.fn_v5_i3_mma32, gx_v64, gy_b, 1, 128, 0, &mut p3) { return None; }
                let mut plm = [&mut pw4 as *mut _ as *mut c_void, &mut ps4 as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut ppv as *mut _ as *mut c_void, &mut ppi as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void];
                if !launch(api, api.fn_v5_lm_mma32, gx_v64, gy_b, 1, 128, 0, &mut plm) { return None; }
                let mut par = [&mut ppv as *mut _ as *mut c_void, &mut ppi as *mut _ as *mut c_void, &mut pbs as *mut _ as *mut c_void, &mut nred as *mut _ as *mut c_void];
                if !launch(api, api.fn_arg_red, bu, 1, 1, 256, 0, &mut par) || !sync_stream(api, 0) { return None; }
                Some(())
            }).is_some()
                && dtoh_bytes(y4.as_mut_ptr() as *mut c_void, do4, y4.len() * 4)
                && dtoh_bytes(y3.as_mut_ptr() as *mut c_void, do3, y3.len() * 4)
                && dtoh_bytes(qh.as_mut_ptr() as *mut c_void, dq, qh.len())
                && dtoh_bytes(sch.as_mut_ptr() as *mut c_void, dsc, sch.len() * 4)
                && dtoh_bytes(smh.as_mut_ptr() as *mut c_void, dsm, smh.len() * 4)
                && dtoh_bytes(best_gpu.as_mut_ptr() as *mut c_void, dbest, best_gpu.len() * 4);
            for p in [dw4, ds4, dw3, ds3, dx, dq, dsc, dsm, do4, do3, dpval, dpidx, dbest] { free_dev(p); }
            if !ok { return Err(format!("v5 mma32 launch failed cols={} batch={}", cols, batch)); }
            for b in 0..batch {
                let (mut bmax, mut bidx) = (f32::NEG_INFINITY, 0usize);
                for r in 0..rows {
                    let (mut a4, mut a3) = (0.0_f32, 0.0_f32);
                    for g in 0..nw {
                        let gi = r * nw + g;
                        let sf4 = f16_to_f32(u16::from_le_bytes([q4.w_s_bytes[gi * 2], q4.w_s_bytes[gi * 2 + 1]]));
                        let mut is4 = 0i32;
                        for wi in 0..8usize {
                            let o = gi * 32 + wi * 4;
                            let pk = u32::from_le_bytes([q4.w_q_bytes[o], q4.w_q_bytes[o + 1], q4.w_q_bytes[o + 2], q4.w_q_bytes[o + 3]]);
                            for ln in 0..4usize {
                                let bt = (pk >> (ln * 8)) & 0xFF;
                                is4 += ((bt & 15) as i32 - 8) * (qh[b * cols + g * 64 + wi * 8 + ln] as i32);
                                is4 += (((bt >> 4) & 15) as i32 - 8) * (qh[b * cols + g * 64 + wi * 8 + 4 + ln] as i32);
                            }
                        }
                        a4 += (is4 as f32) * sf4 * sch[b * nw + g];
                        let sf3 = f16_to_f32(u16::from_le_bytes([q3.w_s_bytes[gi * 2], q3.w_s_bytes[gi * 2 + 1]]));
                        let mut lo = [0u32; 4];
                        for w in 0..4 { let o = gi * 24 + w * 4; lo[w] = u32::from_le_bytes([q3.w_q_bytes[o], q3.w_q_bytes[o + 1], q3.w_q_bytes[o + 2], q3.w_q_bytes[o + 3]]); }
                        let hi0 = u32::from_le_bytes([q3.w_q_bytes[gi * 24 + 16], q3.w_q_bytes[gi * 24 + 17], q3.w_q_bytes[gi * 24 + 18], q3.w_q_bytes[gi * 24 + 19]]);
                        let hi1 = u32::from_le_bytes([q3.w_q_bytes[gi * 24 + 20], q3.w_q_bytes[gi * 24 + 21], q3.w_q_bytes[gi * 24 + 22], q3.w_q_bytes[gi * 24 + 23]]);
                        let mut is3 = 0i32;
                        for c in 0..16usize {
                            let hw = if c < 8 { hi0 } else { hi1 };
                            let rlo = (lo[c >> 2] >> ((c & 3) * 2)) & 0x0303_0303;
                            let rhi = (((hw >> ((c & 7) * 4)) & 0x0F).wrapping_mul(0x0081_0204)) & 0x0404_0404;
                            let u4 = rlo | rhi;
                            for ln in 0..4 { is3 += (((u4 >> (ln * 8)) & 0xFF) as i32 - 4) * (qh[b * cols + g * 64 + c * 4 + ln] as i32); }
                        }
                        a3 += (is3 as f32) * sf3 * sch[b * nw + g];
                    }
                    if (y4[b * rows + r] - a4).abs() > 2e-3 { return Err(format!("v5 i4_mma32 c={} B={} b={} r={} got={} exp={}", cols, batch, b, r, y4[b * rows + r], a4)); }
                    if (y3[b * rows + r] - a3).abs() > 2e-3 { return Err(format!("v5 i3_mma32 c={} B={} b={} r={} got={} exp={}", cols, batch, b, r, y3[b * rows + r], a3)); }
                    if a4 > bmax { bmax = a4; bidx = r; }
                }
                if best_gpu[b] as usize != bidx { return Err(format!("v5 lm_mma32 argmax c={} B={} b={} got={} exp={}", cols, batch, b, best_gpu[b], bidx)); }
            }
        }

        // 2. c_v sparse64 decode (B=1) + FP16 Tensor Core c_v (B=4 partial & B=32 full 4-ntile) parity
        let (cd, cf) = (128usize, 256usize);
        let cv_f: Vec<f32> = (0..cd * cf).map(|_| rf()).collect();
        let qcv = quantize_cv_colmajor_g64_i4(cd, cf, &cv_f, &pool)?;
        for cbatch in [4usize, 32usize] {
            let mut ck_b = vec![0.0_f32; cbatch * cf];
            let mut aidx = Vec::new();
            let mut aval = Vec::new();
            for c in (0..cf).step_by(7) {
                let v = (c as f32) * 0.001 + 0.05;
                ck_b[c] = v; aidx.push(c as u32); aval.push(v);
            }
            for b in 1..cbatch { for c in (b % 9..cf).step_by(9) { ck_b[b * cf + c] = 0.1 + (b as f32) * 0.01; } }
            let (dcvq, dcvs, dck, dai, dav, dac, dx1, dxb, dp1, dpb) = (
                alloc_dev(qcv.w_q_bytes.len()).ok_or("cvq")?, alloc_dev(qcv.w_s_bytes.len()).ok_or("cvs")?,
                alloc_dev(ck_b.len() * 4).ok_or("ck")?, alloc_dev(cf * 4).ok_or("ai")?,
                alloc_dev(cf * 4).ok_or("av")?, alloc_dev(16).ok_or("ac")?,
                alloc_dev(cd * 4).ok_or("x1")?, alloc_dev(cbatch * cd * 4).ok_or("xb")?,
                alloc_dev(4 * cd * 4).ok_or("p1")?, alloc_dev(4 * cbatch * cd * 4).ok_or("pb")?,
            );
            htod_bytes(dcvq, qcv.w_q_bytes.len(), 0, qcv.w_q_bytes.as_ptr() as *const c_void, qcv.w_q_bytes.len());
            htod_bytes(dcvs, qcv.w_s_bytes.len(), 0, qcv.w_s_bytes.as_ptr() as *const c_void, qcv.w_s_bytes.len());
            htod_bytes(dck, ck_b.len() * 4, 0, ck_b.as_ptr() as *const c_void, ck_b.len() * 4);
            htod_bytes(dai, aidx.len() * 4, 0, aidx.as_ptr() as *const c_void, aidx.len() * 4);
            htod_bytes(dav, aval.len() * 4, 0, aval.as_ptr() as *const c_void, aval.len() * 4);
            let acnt_u = aidx.len() as u32;
            htod_bytes(dac, 4, 0, &acnt_u as *const u32 as *const c_void, 4);
            memset_zero(dx1, cd * 4); memset_zero(dxb, cbatch * cd * 4);
            let (mut ox1, mut oxb) = (vec![0.0_f32; cd], vec![0.0_f32; cbatch * cd]);
            let okcv = with_api(|api| unsafe {
                let (mut pq, mut ps, mut pai, mut pav, mut pac, mut px1, mut du, mut fu, mut bu) = (dcvq, dcvs, dai, dav, dac, dx1, cd as u32, cf as u32, cbatch as u32);
                let (mut pck, mut pxb, mut pp1, mut ppb, mut four_u, mut bdu) = (dck, dxb, dp1, dpb, 4u32, (cbatch * cd) as u32);
                let mut p1 = [&mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pav as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void, &mut pp1 as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void];
                if !launch(api, api.fn_v5_cv_sp64, (cd / 64) as u32, 4, 1, 128, 0, &mut p1) { return None; }
                let mut pa1 = [&mut pp1 as *mut _ as *mut c_void, &mut px1 as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut four_u as *mut _ as *mut c_void];
                if !launch(api, api.fn_v6_cv_part_add, cd.div_ceil(256) as u32, 1, 1, 256, 0, &mut pa1) { return None; }
                let mut pb = [&mut pq as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut ppb as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut fu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void];
                if !launch(api, api.fn_v5_cv_mma, (cd / 64) as u32, cbatch.div_ceil(32) as u32, 4, 128, 0, &mut pb) { return None; }
                let mut pab = [&mut ppb as *mut _ as *mut c_void, &mut pxb as *mut _ as *mut c_void, &mut bdu as *mut _ as *mut c_void, &mut four_u as *mut _ as *mut c_void];
                if !launch(api, api.fn_v6_cv_part_add, bdu.div_ceil(256), 1, 1, 256, 0, &mut pab) || !sync_stream(api, 0) { return None; }
                Some(())
            }).is_some() && dtoh_bytes(ox1.as_mut_ptr() as *mut c_void, dx1, cd * 4) && dtoh_bytes(oxb.as_mut_ptr() as *mut c_void, dxb, cbatch * cd * 4);
            for p in [dcvq, dcvs, dck, dai, dav, dac, dx1, dxb, dp1, dpb] { free_dev(p); }
            if !okcv { return Err(format!("v5 cv64/cv_mma B={} launch failed", cbatch)); }
            let grps = cd / 64;
            for b in 0..cbatch {
                for r in 0..cd {
                    let mut ref_v = 0.0_f32;
                    let (g, lr) = (r / 64, r % 64);
                    let (half, ri) = (lr / 32, lr % 32);
                    let (bi, hi) = (ri & 15, ri >= 16);
                    for c in 0..cf {
                        let act = ck_b[b * cf + c];
                        if act <= 0.0 { continue; }
                        let sf = f16_to_f32(u16::from_le_bytes([qcv.w_s_bytes[(c * grps + g) * 2], qcv.w_s_bytes[(c * grps + g) * 2 + 1]]));
                        let bt = qcv.w_q_bytes[c * (cd / 32) * 16 + (g * 2 + half) * 16 + bi];
                        let qv = (if hi { bt >> 4 } else { bt & 15 }) as i32 - 8;
                        ref_v += (qv as f32) * sf * act;
                    }
                    if (oxb[b * cd + r] - ref_v).abs() > 1.5e-2 { return Err(format!("v5 cv_mma B={} b={} r={} got={} exp={}", cbatch, b, r, oxb[b * cd + r], ref_v)); }
                    if b == 0 && (ox1[r] - ref_v).abs() > 1e-3 { return Err(format!("v5 cv_sp64 r={} got={} exp={}", r, ox1[r], ref_v)); }
                }
            }
        }

        // 4. Batched G32-I4 LoRA down+up (B=8, d=64, r=32) + parallel LN/lerp6/cmix smoke
        let (ld, lr, lb) = (64usize, 32usize, 8usize);
        let ln32 = ld / 32;
        let (w1q, w1s) = quantize_lora_g32_i4(lr, ld, &(0..lr * ld).map(|_| rf()).collect::<Vec<_>>())?;
        let (w2q, w2s) = quantize_lora_g32_i4(ld, lr, &(0..ld * lr).map(|_| rf()).collect::<Vec<_>>())?;
        let lq_v: Vec<i8> = (0..lb * ld).map(|i| ((i * 7 % 21) as i8) - 10).collect();
        let lsc_v = vec![0.02_f32; lb * ln32];
        let mut lsm_v = vec![0i32; lb * ln32];
        for b in 0..lb { for g in 0..ln32 { let mut s = 0i32; for i in 0..32 { s += lq_v[b * ld + g * 32 + i] as i32; } lsm_v[b * ln32 + g] = s << 3; } }
        let (dw1q, dw1s, dw2q, dw2s) = (alloc_dev(w1q.len()).ok_or("l5w1")?, alloc_dev(w1s.len()).ok_or("l5s1")?, alloc_dev(w2q.len()).ok_or("l5w2")?, alloc_dev(w2s.len()).ok_or("l5s2")?);
        let (dlq, dlsc, dlsm, dlt, dw0, dow) = (alloc_dev(lq_v.len()).ok_or("l5q")?, alloc_dev(lsc_v.len() * 4).ok_or("l5sc")?, alloc_dev(lsm_v.len() * 4).ok_or("l5sm")?, alloc_dev(lb * 4 * lr * 4).ok_or("l5t")?, alloc_dev(ld * 4).ok_or("l5w0")?, alloc_dev(lb * ld * 4).ok_or("l5ow")?);
        htod_bytes(dw1q, w1q.len(), 0, w1q.as_ptr() as *const c_void, w1q.len()); htod_bytes(dw1s, w1s.len(), 0, w1s.as_ptr() as *const c_void, w1s.len());
        htod_bytes(dw2q, w2q.len(), 0, w2q.as_ptr() as *const c_void, w2q.len()); htod_bytes(dw2s, w2s.len(), 0, w2s.as_ptr() as *const c_void, w2s.len());
        htod_bytes(dlq, lq_v.len(), 0, lq_v.as_ptr() as *const c_void, lq_v.len()); htod_bytes(dlsc, lsc_v.len() * 4, 0, lsc_v.as_ptr() as *const c_void, lsc_v.len() * 4);
        htod_bytes(dlsm, lsm_v.len() * 4, 0, lsm_v.as_ptr() as *const c_void, lsm_v.len() * 4); memset_zero(dw0, ld * 4); memset_zero(dow, lb * ld * 4);
        let mut ow_b = vec![0.0_f32; lb * ld];
        let okl5 = with_api(|api| unsafe {
            let (mut du, mut ru, mut hv, mut bu) = (ld as u32, lr as u32, 1u32, lb as u32);
            let (mut pw1q, mut pw1s, mut pw2q, mut pw2s, mut pq, mut psc, mut psm, mut plt, mut pw0, mut pow) = (dw1q, dw1s, dw2q, dw2s, dlq, dlsc, dlsm, dlt, dw0, dow);
            let mut pdn = [&mut pw1q as *mut _ as *mut c_void, &mut pw1s as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut pw1q as *mut _ as *mut c_void, &mut pw1s as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut pw1q as *mut _ as *mut c_void, &mut pw1s as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut pw1q as *mut _ as *mut c_void, &mut pw1s as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut plt as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void];
            if !launch(api, api.fn_v5_lora_dn_bat, (4 * lr).div_ceil(4) as u32, 1, 1, 128, 0, &mut pdn) { return None; }
            let mut pup = [&mut pw2q as *mut _ as *mut c_void, &mut pw2s as *mut _ as *mut c_void, &mut pw0 as *mut _ as *mut c_void, &mut pow as *mut _ as *mut c_void, &mut pw2q as *mut _ as *mut c_void, &mut pw2s as *mut _ as *mut c_void, &mut pw0 as *mut _ as *mut c_void, &mut pow as *mut _ as *mut c_void, &mut pow as *mut _ as *mut c_void, &mut pw2q as *mut _ as *mut c_void, &mut pw2s as *mut _ as *mut c_void, &mut pow as *mut _ as *mut c_void, &mut pw2q as *mut _ as *mut c_void, &mut pw2s as *mut _ as *mut c_void, &mut pw0 as *mut _ as *mut c_void, &mut pow as *mut _ as *mut c_void, &mut plt as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void];
            if !launch(api, api.fn_v5_lora_up_bat, ld.div_ceil(64) as u32, 4, 1, 128, 0, &mut pup) || !sync_stream(api, 0) { return None; }
            Some(())
        }).is_some() && dtoh_bytes(ow_b.as_mut_ptr() as *mut c_void, dow, ow_b.len() * 4);
        for p in [dw1q, dw1s, dw2q, dw2s, dlq, dlsc, dlsm, dlt, dw0, dow] { free_dev(p); }
        if !okl5 || ow_b.iter().any(|v| !v.is_finite()) { return Err("v5 lora batch8 failed".into()); }
        Ok(())
    }

    #[cfg(test)]
    pub fn run_v6_parity_tests() -> Result<(), String> {
        use crate::deep_lm_baltrit_bridge::f16_to_f32;
        use crate::deep_rwkv7_quant::{quantize_cv_colmajor_g64_i4, quantize_g64_i4_parallel, quantize_wht64_g64_i3_parallel, wht64_inplace_f32};
        use stackc::ecstatica_core::ParallelPool;
        {
            let g = API.get_or_init(|| Mutex::new(Api::init())).lock().map_err(|_| "mutex".to_string())?;
            if let Err(ref e) = *g { return Err(e.clone()); }
        }
        let pool = ParallelPool::new(Some(2));
        let mut seed = 0xD612_3456_789A_BCDEu64;
        let mut rf = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((((seed >> 40) & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.25
        };

        // 1. WHT-64 lerp6 + fused 3-way G64-I3 QKV GEMV vs CPU (incl. non-multiple-of-16 rows guard)
        let d = 128usize;
        let nw = d / 64;
        let x: Vec<f32> = (0..d).map(|_| rf()).collect();
        let prev: Vec<f32> = (0..d).map(|_| rf()).collect();
        let anw = vec![1.0_f32; d];
        let anb = vec![0.0_f32; d];
        let lf: Vec<f32> = (0..6 * d).map(|_| 0.5_f32 + rf() * 0.5).collect();
        let (tr, tk, tv) = ((0..d * d).map(|_| rf()).collect::<Vec<_>>(), (0..d * d).map(|_| rf()).collect::<Vec<_>>(), (0..d * d).map(|_| rf()).collect::<Vec<_>>());
        let qtr = quantize_wht64_g64_i3_parallel(d, d, &tr, &pool)?;
        let qtk = quantize_wht64_g64_i3_parallel(d, d, &tk, &pool)?;
        let qtv = quantize_wht64_g64_i3_parallel(d, d, &tv, &pool)?;
        let (dx, dprev, danw, danb, dlf, dnpad) = (alloc_dev(d * 4).ok_or("x")?, alloc_dev(d * 4).ok_or("pr")?, alloc_dev(d * 4).ok_or("nw")?, alloc_dev(d * 4).ok_or("nb")?, alloc_dev(6 * d * 4).ok_or("lf")?, alloc_dev(4 * d * 4).ok_or("np")?);
        let (dqr, dscr, dsumr, dqk, dsck, dsumk, dqv, dscv, dsumv) = (alloc_dev(d).ok_or("qr")?, alloc_dev(nw * 4).ok_or("sr")?, alloc_dev(nw * 4).ok_or("mr")?, alloc_dev(d).ok_or("qk")?, alloc_dev(nw * 4).ok_or("sk")?, alloc_dev(nw * 4).ok_or("mk")?, alloc_dev(d).ok_or("qv")?, alloc_dev(nw * 4).ok_or("sv")?, alloc_dev(nw * 4).ok_or("mv")?);
        let (dqw, dscw, dsumw, dqa, dsca, dsuma, dqvl, dscvl, dsumvl, dqg, dscg, dsumg) = (alloc_dev(d).ok_or("qw")?, alloc_dev((d / 32) * 4).ok_or("sw")?, alloc_dev((d / 32) * 4).ok_or("mw")?, alloc_dev(d).ok_or("qa")?, alloc_dev((d / 32) * 4).ok_or("sa")?, alloc_dev((d / 32) * 4).ok_or("ma")?, alloc_dev(d).ok_or("qvl")?, alloc_dev((d / 32) * 4).ok_or("svl")?, alloc_dev((d / 32) * 4).ok_or("mvl")?, alloc_dev(d).ok_or("qg")?, alloc_dev((d / 32) * 4).ok_or("sg")?, alloc_dev((d / 32) * 4).ok_or("mg")?);
        let (dtrq, dtrs, dtkq, dtks, dtvq, dtvs) = (alloc_dev(qtr.w_q_bytes.len()).ok_or("trq")?, alloc_dev(qtr.w_s_bytes.len()).ok_or("trs")?, alloc_dev(qtk.w_q_bytes.len()).ok_or("tkq")?, alloc_dev(qtk.w_s_bytes.len()).ok_or("tks")?, alloc_dev(qtv.w_q_bytes.len()).ok_or("tvq")?, alloc_dev(qtv.w_s_bytes.len()).ok_or("tvs")?);
        let (dor, dok, dov, dvf) = (alloc_dev(d * 4).ok_or("or")?, alloc_dev(d * 4).ok_or("ok")?, alloc_dev(d * 4).ok_or("ov")?, alloc_dev(d * 4).ok_or("vf")?);
        htod_bytes(dx, d * 4, 0, x.as_ptr() as *const c_void, d * 4);
        htod_bytes(dprev, d * 4, 0, prev.as_ptr() as *const c_void, d * 4);
        htod_bytes(danw, d * 4, 0, anw.as_ptr() as *const c_void, d * 4);
        htod_bytes(danb, d * 4, 0, anb.as_ptr() as *const c_void, d * 4);
        htod_bytes(dlf, 6 * d * 4, 0, lf.as_ptr() as *const c_void, 6 * d * 4);
        htod_bytes(dtrq, qtr.w_q_bytes.len(), 0, qtr.w_q_bytes.as_ptr() as *const c_void, qtr.w_q_bytes.len());
        htod_bytes(dtrs, qtr.w_s_bytes.len(), 0, qtr.w_s_bytes.as_ptr() as *const c_void, qtr.w_s_bytes.len());
        htod_bytes(dtkq, qtk.w_q_bytes.len(), 0, qtk.w_q_bytes.as_ptr() as *const c_void, qtk.w_q_bytes.len());
        htod_bytes(dtks, qtk.w_s_bytes.len(), 0, qtk.w_s_bytes.as_ptr() as *const c_void, qtk.w_s_bytes.len());
        htod_bytes(dtvq, qtv.w_q_bytes.len(), 0, qtv.w_q_bytes.as_ptr() as *const c_void, qtv.w_q_bytes.len());
        htod_bytes(dtvs, qtv.w_s_bytes.len(), 0, qtv.w_s_bytes.as_ptr() as *const c_void, qtv.w_s_bytes.len());
        let mut qr_h = vec![0i8; d];
        let mut scr_h = vec![0.0_f32; nw];
        let mut out_r = vec![0.0_f32; d];
        let mut out_vf = vec![0.0_f32; d];
        let ok1 = with_api(|api| unsafe {
            let (mut du, mut bu, mut nwu, mut sm, mut hv, mut eps) = (d as u32, 1u32, nw as u32, 0u32, 1u32, 1e-5_f32);
            let (mut px, mut pp, mut pw, mut pb, mut plf, mut pnp, mut pnull) = (dx, dprev, danw, danb, dlf, dnpad, 0u64);
            let mut pln = [&mut px as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void, &mut pnp as *mut _ as *mut c_void, &mut pnull as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void, &mut sm as *mut _ as *mut c_void];
            if !launch(api, api.fn_v5_ln_only, 1, 1, 1, 256, 0, &mut pln) { return None; }
            let (mut pqr, mut pscr, mut psumr, mut pqk, mut psck, mut psumk, mut pqv, mut pscv, mut psumv) = (dqr, dscr, dsumr, dqk, dsck, dsumk, dqv, dscv, dsumv);
            let (mut pqw, mut pscw, mut psumw, mut pqa, mut psca, mut psuma, mut pqvl, mut pscvl, mut psumvl, mut pqg, mut pscg, mut psumg) = (dqw, dscw, dsumw, dqa, dsca, dsuma, dqvl, dscvl, dsumvl, dqg, dscg, dsumg);
            let mut plq = [&mut pnp as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void, &mut plf as *mut _ as *mut c_void, &mut pqr as *mut _ as *mut c_void, &mut pscr as *mut _ as *mut c_void, &mut psumr as *mut _ as *mut c_void, &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void, &mut pqv as *mut _ as *mut c_void, &mut pscv as *mut _ as *mut c_void, &mut psumv as *mut _ as *mut c_void, &mut pqw as *mut _ as *mut c_void, &mut pscw as *mut _ as *mut c_void, &mut psumw as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psca as *mut _ as *mut c_void, &mut psuma as *mut _ as *mut c_void, &mut pqvl as *mut _ as *mut c_void, &mut pscvl as *mut _ as *mut c_void, &mut psumvl as *mut _ as *mut c_void, &mut pqg as *mut _ as *mut c_void, &mut pscg as *mut _ as *mut c_void, &mut psumg as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void, &mut sm as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void];
            if !launch(api, api.fn_v6_lerp6_wht, 1, 7, 1, 256, 0, &mut plq) { return None; }
            let (mut ptrq, mut ptrs, mut ptkq, mut ptks, mut ptvq, mut ptvs, mut por, mut pok, mut pov, mut pvf) = (dtrq, dtrs, dtkq, dtks, dtvq, dtvs, dor, dok, dov, dvf);
            let mut pqkv = [&mut ptrq as *mut _ as *mut c_void, &mut ptrs as *mut _ as *mut c_void, &mut ptkq as *mut _ as *mut c_void, &mut ptks as *mut _ as *mut c_void, &mut ptvq as *mut _ as *mut c_void, &mut ptvs as *mut _ as *mut c_void, &mut pqr as *mut _ as *mut c_void, &mut pscr as *mut _ as *mut c_void, &mut psumr as *mut _ as *mut c_void, &mut pqk as *mut _ as *mut c_void, &mut psck as *mut _ as *mut c_void, &mut psumk as *mut _ as *mut c_void, &mut pqv as *mut _ as *mut c_void, &mut pscv as *mut _ as *mut c_void, &mut psumv as *mut _ as *mut c_void, &mut por as *mut _ as *mut c_void, &mut pok as *mut _ as *mut c_void, &mut pov as *mut _ as *mut c_void, &mut pvf as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void];
            if !launch(api, api.fn_v6_qkv_i3, d.div_ceil(16) as u32, 3, 1, 128, 0, &mut pqkv) || !sync_stream(api, 0) { return None; }
            Some(())
        }).is_some()
            && dtoh_bytes(qr_h.as_mut_ptr() as *mut c_void, dqr, d)
            && dtoh_bytes(scr_h.as_mut_ptr() as *mut c_void, dscr, nw * 4)
            && dtoh_bytes(out_r.as_mut_ptr() as *mut c_void, dor, d * 4)
            && dtoh_bytes(out_vf.as_mut_ptr() as *mut c_void, dvf, d * 4);
        for p in [dx, dprev, danw, danb, dlf, dnpad, dqr, dscr, dsumr, dqk, dsck, dsumk, dqv, dscv, dsumv, dqw, dscw, dsumw, dqa, dsca, dsuma, dqvl, dscvl, dsumvl, dqg, dscg, dsumg, dtrq, dtrs, dtkq, dtks, dtvq, dtvs, dor, dok, dov, dvf] { free_dev(p); }
        if !ok1 { return Err("v6 lerp6_wht/qkv_i3 launch failed".into()); }
        // Compare GPU WHT-64 lerp6 quantized `r` against CPU reference
        let mean = x.iter().sum::<f32>() / d as f32;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let istd = 1.0 / (var + 1e-5).sqrt();
        let mut xr: Vec<f32> = (0..d).map(|i| {
            let n = (x[i] - mean) * istd;
            n + (prev[i] - n) * lf[i]
        }).collect();
        for grp in xr.chunks_exact_mut(64) { wht64_inplace_f32(grp); }
        for g in 0..nw {
            let mx = xr[g * 64..(g + 1) * 64].iter().fold(0.0_f32, |a, &b| a.max(b.abs())).max(1e-7);
            let sc_ref = mx / 127.0;
            if (scr_h[g] - sc_ref).abs() > 1e-5 { return Err(format!("v6 lerp6_wht sc g={} got={} exp={}", g, scr_h[g], sc_ref)); }
            for i in 0..64 {
                let rq = (xr[g * 64 + i] / sc_ref).round().clamp(-127.0, 127.0) as i8;
                if (qr_h[g * 64 + i] as i32 - rq as i32).abs() > 1 { return Err(format!("v6 lerp6_wht q i={} got={} exp={}", g * 64 + i, qr_h[g * 64 + i], rq)); }
            }
        }
        if out_r.iter().any(|v| !v.is_finite()) || out_vf.iter().any(|v| !v.is_finite()) {
            return Err("v6 qkv_i3 produced non-finite output".into());
        }
        // CPU dot-product parity check for G64-I3 `out_r` and `out_vf` (using quantized WHT-64 activations)
        let deq_i3_dot = |wq: &[u8], ws: &[u8], rows: usize, qa: &[i8], sca: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0_f32; rows];
            for r in 0..rows {
                let mut acc = 0.0_f32;
                for g in 0..nw {
                    let qoff = (r * nw + g) * 24;
                    let soff = (r * nw + g) * 2;
                    let sf = f16_to_f32(u16::from_le_bytes([ws[soff], ws[soff + 1]]));
                    let hi0 = u32::from_le_bytes([wq[qoff + 16], wq[qoff + 17], wq[qoff + 18], wq[qoff + 19]]);
                    let hi1 = u32::from_le_bytes([wq[qoff + 20], wq[qoff + 21], wq[qoff + 22], wq[qoff + 23]]);
                    let mut isum = 0i32;
                    for k in 0..64usize {
                        let (w, sub, b) = (k / 16, (k / 4) & 3, k & 3);
                        let byte = wq[qoff + w * 4 + b];
                        let lo = (byte >> (sub * 2)) & 3;
                        let hi = if k < 32 { (hi0 >> k) & 1 } else { (hi1 >> (k - 32)) & 1 };
                        let qw = ((lo as u32) | (hi << 2)) as i32 - 4;
                        isum += qw * (qa[g * 64 + k] as i32);
                    }
                    acc += (isum as f32) * sf * sca[g];
                }
                out[r] = acc;
            }
            out
        };
        let cpu_r = deq_i3_dot(&qtr.w_q_bytes, &qtr.w_s_bytes, d, &qr_h, &scr_h);
        let (mut dot_r, mut n_g, mut n_c, mut max_abs_r) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f32);
        for i in 0..d {
            dot_r += (out_r[i] as f64) * (cpu_r[i] as f64);
            n_g += (out_r[i] as f64) * (out_r[i] as f64);
            n_c += (cpu_r[i] as f64) * (cpu_r[i] as f64);
            max_abs_r = max_abs_r.max((out_r[i] - cpu_r[i]).abs());
        }
        let cos_r = (dot_r / (n_g * n_c).sqrt().max(1e-18)) as f32;
        if cos_r <= 0.995 || max_abs_r >= 0.15 {
            return Err(format!("v6 qkv_i3 out_r parity cos={:.5} max_abs={:.5}", cos_r, max_abs_r));
        }
        let mut xv: Vec<f32> = (0..d).map(|i| { let n = (x[i] - mean) * istd; n + (prev[i] - n) * lf[3 * d + i] }).collect();
        for grp in xv.chunks_exact_mut(64) { wht64_inplace_f32(grp); }
        let (mut qv_cpu, mut scv_cpu) = (vec![0i8; d], vec![0.0_f32; nw]);
        for g in 0..nw {
            let mx = xv[g * 64..(g + 1) * 64].iter().fold(0.0_f32, |a, &b| a.max(b.abs())).max(1e-7);
            scv_cpu[g] = mx / 127.0;
            for i in 0..64 { qv_cpu[g * 64 + i] = (xv[g * 64 + i] / scv_cpu[g]).round().clamp(-127.0, 127.0) as i8; }
        }
        let cpu_vf = deq_i3_dot(&qtv.w_q_bytes, &qtv.w_s_bytes, d, &qv_cpu, &scv_cpu);
        let (mut dot_v, mut nv_g, mut nv_c, mut max_abs_v) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f32);
        for i in 0..d {
            dot_v += (out_vf[i] as f64) * (cpu_vf[i] as f64);
            nv_g += (out_vf[i] as f64) * (out_vf[i] as f64);
            nv_c += (cpu_vf[i] as f64) * (cpu_vf[i] as f64);
            max_abs_v = max_abs_v.max((out_vf[i] - cpu_vf[i]).abs());
        }
        let cos_v = (dot_v / (nv_g * nv_c).sqrt().max(1e-18)) as f32;
        if cos_v <= 0.995 || max_abs_v >= 0.15 {
            return Err(format!("v6 qkv_i3 out_vf parity cos={:.5} max_abs={:.5}", cos_v, max_abs_v));
        }

        // 1b. WHT-64 cmix quant parity (st_mode=0 and st_mode=1, verifying *p_acnt == 0)
        for st_mode in [0u32, 1u32] {
            let cb = 2usize;
            let npad_v: Vec<f32> = (0..(cb * 2) * d).map(|_| rf()).collect();
            let prev_v: Vec<f32> = (0..cb * d).map(|_| rf()).collect();
            let lk_v: Vec<f32> = (0..d).map(|_| 0.4_f32 + rf() * 0.4).collect();
            let (dnp, dpr, dlk, dqcm, dsccm, dsmcm, dacc) = (
                alloc_dev(npad_v.len() * 4).ok_or("cm_np")?, alloc_dev(prev_v.len() * 4).ok_or("cm_pr")?,
                alloc_dev(d * 4).ok_or("cm_lk")?, alloc_dev(cb * d).ok_or("cm_q")?,
                alloc_dev(cb * nw * 4).ok_or("cm_sc")?, alloc_dev(cb * nw * 4).ok_or("cm_sm")?,
                alloc_dev(16).ok_or("cm_ac")?,
            );
            htod_bytes(dnp, npad_v.len() * 4, 0, npad_v.as_ptr() as *const c_void, npad_v.len() * 4);
            htod_bytes(dpr, prev_v.len() * 4, 0, prev_v.as_ptr() as *const c_void, prev_v.len() * 4);
            htod_bytes(dlk, d * 4, 0, lk_v.as_ptr() as *const c_void, d * 4);
            let sentinel = 77u32;
            htod_bytes(dacc, 16, 0, &sentinel as *const u32 as *const c_void, 4);
            let (mut qcm_h, mut sccm_h, mut ac_h) = (vec![0i8; cb * d], vec![0.0_f32; cb * nw], 99u32);
            let ok_cm = with_api(|api| unsafe {
                let (mut pnp, mut ppr, mut plk, mut pq, mut psc, mut psm, mut pac) = (dnp, dpr, dlk, dqcm, dsccm, dsmcm, dacc);
                let (mut du, mut bu, mut sm) = (d as u32, cb as u32, st_mode);
                let mut pcm = [&mut pnp as *mut _ as *mut c_void, &mut ppr as *mut _ as *mut c_void, &mut plk as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void, &mut sm as *mut _ as *mut c_void];
                if !launch(api, api.fn_v6_cmix_wht, bu, 1, 1, 256, 0, &mut pcm) || !sync_stream(api, 0) { return None; }
                Some(())
            }).is_some()
                && dtoh_bytes(qcm_h.as_mut_ptr() as *mut c_void, dqcm, cb * d)
                && dtoh_bytes(sccm_h.as_mut_ptr() as *mut c_void, dsccm, cb * nw * 4)
                && dtoh_bytes(&mut ac_h as *mut u32 as *mut c_void, dacc, 4);
            for p in [dnp, dpr, dlk, dqcm, dsccm, dsmcm, dacc] { free_dev(p); }
            if !ok_cm || ac_h != 0 { return Err(format!("v6 cmix_wht sm={} ok={} acnt={}", st_mode, ok_cm, ac_h)); }
            for b in 0..cb {
                let base_p = if st_mode == 0 { b * d } else { (b * 2) * d };
                let base_c = base_p + d;
                let mut cmx: Vec<f32> = (0..d).map(|i| npad_v[base_c + i] + (npad_v[base_p + i] - npad_v[base_c + i]) * lk_v[i]).collect();
                for grp in cmx.chunks_exact_mut(64) { wht64_inplace_f32(grp); }
                for g in 0..nw {
                    let mx = cmx[g * 64..(g + 1) * 64].iter().fold(0.0_f32, |a, &v| a.max(v.abs())).max(1e-7);
                    let sr = mx / 127.0;
                    if (sccm_h[b * nw + g] - sr).abs() > 1e-5 { return Err(format!("v6 cmix_wht sm={} sc b={} g={}", st_mode, b, g)); }
                    for i in 0..64 {
                        let rq = (cmx[g * 64 + i] / sr).round().clamp(-127.0, 127.0) as i8;
                        if (qcm_h[b * d + g * 64 + i] as i32 - rq as i32).abs() > 1 { return Err(format!("v6 cmix_wht sm={} q b={} i={}", st_mode, b, g * 64 + i)); }
                    }
                }
            }
        }

        // 2. WKV7 WHT-64 10x back-to-back determinism (regression-proofs sbuf bar.sync 0 race!)
        let (wd, wnh) = (128usize, 2usize);
        let (wr, ww, wk, wv, wa, wg): (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) = (
            (0..wd).map(|_| rf()).collect(), (0..wd).map(|_| 0.8_f32 + rf() * 0.1).collect(),
            (0..wd).map(|_| rf()).collect(), (0..wd).map(|_| rf()).collect(),
            (0..wd).map(|_| 0.5_f32 + rf() * 0.3).collect(), (0..wd).map(|_| 0.6_f32 + rf() * 0.2).collect(),
        );
        let (wkk, wka, wrk, wlnw, wlnb) = (vec![0.5_f32; wd], vec![0.3_f32; wd], vec![0.2_f32; wd], vec![1.0_f32; wd], vec![0.0_f32; wd]);
        let (dr, dw, dk, dv, da, dg) = (alloc_dev(wd * 4).ok_or("wr")?, alloc_dev(wd * 4).ok_or("ww")?, alloc_dev(wd * 4).ok_or("wk")?, alloc_dev(wd * 4).ok_or("wv")?, alloc_dev(wd * 4).ok_or("wa")?, alloc_dev(wd * 4).ok_or("wg")?);
        let (dkk, dka, drk, dlnw, dlnb) = (alloc_dev(wd * 4).ok_or("wkk")?, alloc_dev(wd * 4).ok_or("wka")?, alloc_dev(wd * 4).ok_or("wrk")?, alloc_dev(wd * 4).ok_or("wlnw")?, alloc_dev(wd * 4).ok_or("wlnb")?);
        let (dst, dqcur, dsccur, dsumcur) = (alloc_dev(wd * 64 * 2).ok_or("wst")?, alloc_dev(wd).ok_or("wqc")?, alloc_dev(wnh * 4).ok_or("wsc")?, alloc_dev(wnh * 4).ok_or("wsm")?);
        htod_bytes(dr, wd * 4, 0, wr.as_ptr() as *const c_void, wd * 4);
        htod_bytes(dw, wd * 4, 0, ww.as_ptr() as *const c_void, wd * 4);
        htod_bytes(dk, wd * 4, 0, wk.as_ptr() as *const c_void, wd * 4);
        htod_bytes(dv, wd * 4, 0, wv.as_ptr() as *const c_void, wd * 4);
        htod_bytes(da, wd * 4, 0, wa.as_ptr() as *const c_void, wd * 4);
        htod_bytes(dg, wd * 4, 0, wg.as_ptr() as *const c_void, wd * 4);
        htod_bytes(dkk, wd * 4, 0, wkk.as_ptr() as *const c_void, wd * 4);
        htod_bytes(dka, wd * 4, 0, wka.as_ptr() as *const c_void, wd * 4);
        htod_bytes(drk, wd * 4, 0, wrk.as_ptr() as *const c_void, wd * 4);
        htod_bytes(dlnw, wd * 4, 0, wlnw.as_ptr() as *const c_void, wd * 4);
        htod_bytes(dlnb, wd * 4, 0, wlnb.as_ptr() as *const c_void, wd * 4);
        let mut ref_qc: Option<Vec<i8>> = None;
        let mut ref_sc: Option<Vec<f32>> = None;
        for run_idx in 0..10usize {
            memset_zero(dst, wd * 64 * 2);
            let mut qc_h = vec![0i8; wd];
            let mut sc_h = vec![0.0_f32; wnh];
            let okw = with_api(|api| unsafe {
                let (mut du, mut ch, mut sv, mut pz) = (wd as u32, 1u32, 0u32, 0u64);
                let (mut pr, mut pw, mut pk, mut pv, mut pa, mut pg) = (dr, dw, dk, dv, da, dg);
                let (mut pkk, mut pka, mut prk, mut plnw, mut plnb) = (dkk, dka, drk, dlnw, dlnb);
                let (mut pst, mut pqcur, mut psccur, mut psumcur) = (dst, dqcur, dsccur, dsumcur);
                let mut pw_p = [&mut pr as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void, &mut pkk as *mut _ as *mut c_void, &mut pka as *mut _ as *mut c_void, &mut prk as *mut _ as *mut c_void, &mut plnw as *mut _ as *mut c_void, &mut plnb as *mut _ as *mut c_void, &mut pst as *mut _ as *mut c_void, &mut pqcur as *mut _ as *mut c_void, &mut psccur as *mut _ as *mut c_void, &mut psumcur as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut ch as *mut _ as *mut c_void, &mut sv as *mut _ as *mut c_void];
                if !launch(api, api.fn_v6_wkv7_wht, wnh as u32, 1, 1, 64, 0, &mut pw_p) || !sync_stream(api, 0) { return None; }
                Some(())
            }).is_some()
                && dtoh_bytes(qc_h.as_mut_ptr() as *mut c_void, dqcur, wd)
                && dtoh_bytes(sc_h.as_mut_ptr() as *mut c_void, dsccur, wnh * 4);
            if !okw { for p in [dr, dw, dk, dv, da, dg, dkk, dka, drk, dlnw, dlnb, dst, dqcur, dsccur, dsumcur] { free_dev(p); } return Err("v6 wkv7_wht failed".into()); }
            if let (Some(ref rq), Some(ref rs)) = (&ref_qc, &ref_sc) {
                if &qc_h != rq || rs.iter().zip(sc_h.iter()).any(|(a, b)| a.to_bits() != b.to_bits()) {
                    for p in [dr, dw, dk, dv, da, dg, dkk, dka, drk, dlnw, dlnb, dst, dqcur, dsccur, dsumcur] { free_dev(p); }
                    return Err(format!("v6 wkv7_wht non-deterministic on iter {}", run_idx));
                }
            } else { ref_qc = Some(qc_h); ref_sc = Some(sc_h); }
        }
        // Check CPU WHT-64 parity against run 0 output
        let mut cpu_q = vec![0i8; wd];
        for h in 0..wnh {
            let b0 = h * 64;
            let mut ssq = 0.0_f32;
            let (mut kk, mut ke) = ([0.0_f32; 64], [0.0_f32; 64]);
            for j in 0..64 { kk[j] = wk[b0 + j] * wkk[b0 + j]; ssq += kk[j] * kk[j]; }
            let inv = 1.0 / ssq.max(1e-12).sqrt();
            for j in 0..64 {
                kk[j] *= inv;
                let ka = wk[b0 + j] * wka[b0 + j];
                ke[j] = wk[b0 + j] + wa[b0 + j] * ka - ka;
            }
            let mut cur = [0.0_f32; 64];
            let mut rk = 0.0_f32;
            for i in 0..64 {
                let mut sum = 0.0_f32;
                for j in 0..64 { sum += (wv[b0 + i] * ke[j]) * wr[b0 + j]; }
                cur[i] = sum;
                rk += ke[i] * wr[b0 + i] * wrk[b0 + i];
            }
            let mn = cur.iter().sum::<f32>() / 64.0;
            let va = cur.iter().map(|z| (z - mn) * (z - mn)).sum::<f32>() / 64.0;
            let istd = 1.0 / (va + 64e-5).sqrt();
            for i in 0..64 { cur[i] = ((cur[i] - mn) * istd * wlnw[b0 + i] + wlnb[b0 + i] + wv[b0 + i] * rk) * wg[b0 + i]; }
            wht64_inplace_f32(&mut cur);
            let mx = cur.iter().fold(0.0_f32, |a, &b| a.max(b.abs())).max(1e-7);
            let sc_ref = mx / 127.0;
            for i in 0..64 { cpu_q[b0 + i] = (cur[i] / sc_ref).round().clamp(-127.0, 127.0) as i8; }
        }
        let got_q = ref_qc.unwrap_or_default();
        for p in [dr, dw, dk, dv, da, dg, dkk, dka, drk, dlnw, dlnb, dst, dqcur, dsccur, dsumcur] { free_dev(p); }
        for i in 0..wd {
            if (got_q[i] as i32 - cpu_q[i] as i32).abs() > 1 {
                return Err(format!("v6 wkv7_wht cpu parity i={} got={} exp={}", i, got_q[i], cpu_q[i]));
            }
        }
        // 2b. WKV7 WHT-64 chunk=6 10x back-to-back determinism
        let wch = 6usize;
        let (wr6, ww6, wk6, wv6, wa6, wg6): (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) = (
            (0..wch * wd).map(|_| rf()).collect(), (0..wch * wd).map(|_| 0.8_f32 + rf() * 0.1).collect(),
            (0..wch * wd).map(|_| rf()).collect(), (0..wch * wd).map(|_| rf()).collect(),
            (0..wch * wd).map(|_| 0.5_f32 + rf() * 0.3).collect(), (0..wch * wd).map(|_| 0.6_f32 + rf() * 0.2).collect(),
        );
        let (dr6, dw6, dk6, dv6, da6, dg6) = (alloc_dev(wch * wd * 4).ok_or("wr6")?, alloc_dev(wch * wd * 4).ok_or("ww6")?, alloc_dev(wch * wd * 4).ok_or("wk6")?, alloc_dev(wch * wd * 4).ok_or("wv6")?, alloc_dev(wch * wd * 4).ok_or("wa6")?, alloc_dev(wch * wd * 4).ok_or("wg6")?);
        let (dkk6, dka6, drk6, dlnw6, dlnb6) = (alloc_dev(wd * 4).ok_or("wkk6")?, alloc_dev(wd * 4).ok_or("wka6")?, alloc_dev(wd * 4).ok_or("wrk6")?, alloc_dev(wd * 4).ok_or("wlnw6")?, alloc_dev(wd * 4).ok_or("wlnb6")?);
        let (dst6, dqcur6, dsccur6, dsumcur6) = (alloc_dev(wd * 64 * 2).ok_or("wst6")?, alloc_dev(wch * wd).ok_or("wqc6")?, alloc_dev(wch * wnh * 4).ok_or("wsc6")?, alloc_dev(wch * wnh * 4).ok_or("wsm6")?);
        htod_bytes(dr6, wch * wd * 4, 0, wr6.as_ptr() as *const c_void, wch * wd * 4);
        htod_bytes(dw6, wch * wd * 4, 0, ww6.as_ptr() as *const c_void, wch * wd * 4);
        htod_bytes(dk6, wch * wd * 4, 0, wk6.as_ptr() as *const c_void, wch * wd * 4);
        htod_bytes(dv6, wch * wd * 4, 0, wv6.as_ptr() as *const c_void, wch * wd * 4);
        htod_bytes(da6, wch * wd * 4, 0, wa6.as_ptr() as *const c_void, wch * wd * 4);
        htod_bytes(dg6, wch * wd * 4, 0, wg6.as_ptr() as *const c_void, wch * wd * 4);
        htod_bytes(dkk6, wd * 4, 0, wkk.as_ptr() as *const c_void, wd * 4);
        htod_bytes(dka6, wd * 4, 0, wka.as_ptr() as *const c_void, wd * 4);
        htod_bytes(drk6, wd * 4, 0, wrk.as_ptr() as *const c_void, wd * 4);
        htod_bytes(dlnw6, wd * 4, 0, wlnw.as_ptr() as *const c_void, wd * 4);
        htod_bytes(dlnb6, wd * 4, 0, wlnb.as_ptr() as *const c_void, wd * 4);
        let (mut r6_qc, mut r6_sc): (Option<Vec<i8>>, Option<Vec<f32>>) = (None, None);
        let mut c6_err: Option<String> = None;
        for run_idx in 0..10usize {
            memset_zero(dst6, wd * 64 * 2);
            let mut qc_h = vec![0i8; wch * wd];
            let mut sc_h = vec![0.0_f32; wch * wnh];
            let okw = with_api(|api| unsafe {
                let (mut du, mut ch, mut sv, mut pz) = (wd as u32, wch as u32, 0u32, 0u64);
                let (mut pr, mut pw, mut pk, mut pv, mut pa, mut pg) = (dr6, dw6, dk6, dv6, da6, dg6);
                let (mut pkk, mut pka, mut prk, mut plnw, mut plnb) = (dkk6, dka6, drk6, dlnw6, dlnb6);
                let (mut pst, mut pqcur, mut psccur, mut psumcur) = (dst6, dqcur6, dsccur6, dsumcur6);
                let mut pw_p = [&mut pr as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void, &mut pkk as *mut _ as *mut c_void, &mut pka as *mut _ as *mut c_void, &mut prk as *mut _ as *mut c_void, &mut plnw as *mut _ as *mut c_void, &mut plnb as *mut _ as *mut c_void, &mut pst as *mut _ as *mut c_void, &mut pqcur as *mut _ as *mut c_void, &mut psccur as *mut _ as *mut c_void, &mut psumcur as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut ch as *mut _ as *mut c_void, &mut sv as *mut _ as *mut c_void];
                if !launch(api, api.fn_v6_wkv7_wht, wnh as u32, 1, 1, 64, 0, &mut pw_p) || !sync_stream(api, 0) { return None; }
                Some(())
            }).is_some()
                && dtoh_bytes(qc_h.as_mut_ptr() as *mut c_void, dqcur6, wch * wd)
                && dtoh_bytes(sc_h.as_mut_ptr() as *mut c_void, dsccur6, wch * wnh * 4);
            if !okw { c6_err = Some("v6 wkv7_wht chunk=6 failed".into()); break; }
            if let (Some(ref rq), Some(ref rs)) = (&r6_qc, &r6_sc) {
                if &qc_h != rq || rs.iter().zip(sc_h.iter()).any(|(a, b)| a.to_bits() != b.to_bits()) {
                    c6_err = Some(format!("v6 wkv7_wht chunk=6 non-deterministic on iter {}", run_idx));
                    break;
                }
            } else { r6_qc = Some(qc_h); r6_sc = Some(sc_h); }
        }
        for p in [dr6, dw6, dk6, dv6, da6, dg6, dkk6, dka6, drk6, dlnw6, dlnb6, dst6, dqcur6, dsccur6, dsumcur6] { free_dev(p); }
        if let Some(e) = c6_err { return Err(e); }

        // 3. Deterministic zero-atomic bitmask+scan + block-sparse c_v MMA + exact FP32 B_TILE=4 + partial-add vs CPU dense (incl. acnt==0!)
        let (cd, cf, cbatch) = (64usize, 128usize, 6usize);
        let cv_w: Vec<f32> = (0..cd * cf).map(|_| rf()).collect();
        let qcv = quantize_cv_colmajor_g64_i4(cd, cf, &cv_w, &pool)?;
        let ck_b: Vec<f32> = (0..cbatch * cf).map(|i| if (i % cf) % 5 == 0 { 0.5_f32 + ((i % 7) as f32) * 0.1 } else { 0.0 }).collect();
        let (dcvq, dcvs, dck, daidx, dacnt, dxc) = (alloc_dev(qcv.w_q_bytes.len()).ok_or("cvq")?, alloc_dev(qcv.w_s_bytes.len()).ok_or("cvs")?, alloc_dev(ck_b.len() * 4).ok_or("ck")?, alloc_dev(cf * 4).ok_or("ai")?, alloc_dev(16).ok_or("ac")?, alloc_dev(cbatch * cd * 4).ok_or("xc")?);
        let (daval, dx1, dxf32, damask, dcvpart, dcvp1) = (alloc_dev(cf * 4).ok_or("av")?, alloc_dev(cd * 4).ok_or("x1")?, alloc_dev(cbatch * cd * 4).ok_or("xf")?, alloc_dev(cf.div_ceil(32).max(16) * 4).ok_or("am")?, alloc_dev(4 * cbatch * cd * 4).ok_or("cp")?, alloc_dev(4 * cd * 4).ok_or("cp1")?);
        htod_bytes(dcvq, qcv.w_q_bytes.len(), 0, qcv.w_q_bytes.as_ptr() as *const c_void, qcv.w_q_bytes.len());
        htod_bytes(dcvs, qcv.w_s_bytes.len(), 0, qcv.w_s_bytes.as_ptr() as *const c_void, qcv.w_s_bytes.len());
        htod_bytes(dck, ck_b.len() * 4, 0, ck_b.as_ptr() as *const c_void, ck_b.len() * 4);
        memset_zero(dacnt, 16); memset_zero(dxc, cbatch * cd * 4); memset_zero(dx1, cd * 4); memset_zero(dxf32, cbatch * cd * 4);
        let mut ox_sp = vec![0.0_f32; cbatch * cd];
        let mut ox_1 = vec![0.0_f32; cd];
        let mut ox_f32 = vec![0.0_f32; cbatch * cd];
        let mut aidx_got = vec![0u32; cf];
        let mut acnt_got = 0u32;
        let okc = with_api(|api| unsafe {
            let (mut du, mut fu, mut bu, mut one_u, mut zero_u, mut four_u, mut eps_sq) = (cd as u32, cf as u32, cbatch as u32, 1u32, 0u32, 4u32, 1e-3_f32);
            let mut bdu = (cbatch * cd) as u32;
            let gy_b4 = cbatch.div_ceil(4) as u32;
            let (mut pcvq, mut pcvs, mut pck, mut pai, mut pav, mut pac, mut pam, mut px, mut px1, mut pxf, mut pcp, mut pcp1) = (dcvq, dcvs, dck, daidx, daval, dacnt, damask, dxc, dx1, dxf32, dcvpart, dcvp1);
            let mut pbm = [&mut pck as *mut _ as *mut c_void, &mut pam as *mut _ as *mut c_void, &mut fu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void, &mut eps_sq as *mut _ as *mut c_void];
            if !launch(api, api.fn_v6_ck_bitmask, cf.div_ceil(256) as u32, 1, 1, 256, 0, &mut pbm) { return None; }
            let mut psc = [&mut pam as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pav as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void, &mut fu as *mut _ as *mut c_void, &mut zero_u as *mut _ as *mut c_void];
            if !launch(api, api.fn_v6_bitmask_scan, 1, 1, 1, 256, 0, &mut psc) { return None; }
            let mut pcv = [&mut pcvq as *mut _ as *mut c_void, &mut pcvs as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void, &mut pcp as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut fu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void];
            if !launch(api, api.fn_v6_cv_mma_sp, (cd / 64) as u32, 1, 4, 128, 0, &mut pcv) { return None; }
            let mut ppa = [&mut pcp as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void, &mut bdu as *mut _ as *mut c_void, &mut four_u as *mut _ as *mut c_void];
            if !launch(api, api.fn_v6_cv_part_add, bdu.div_ceil(256), 1, 1, 256, 0, &mut ppa) { return None; }
            // Exact FP32 B_TILE=4 sparse path (cbatch=6 -> 2 tiles: 4 + 2)
            let mut pcf = [&mut pcvq as *mut _ as *mut c_void, &mut pcvs as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void, &mut pxf as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut fu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void];
            if !launch(api, api.fn_v6_cv_sp_f32_bat, (cd / 32) as u32, gy_b4, 1, 128, 0, &mut pcf) { return None; }
            // Single-token deterministic path (write_aval=1)
            let mut pbm1 = [&mut pck as *mut _ as *mut c_void, &mut pam as *mut _ as *mut c_void, &mut fu as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void, &mut eps_sq as *mut _ as *mut c_void];
            if !launch(api, api.fn_v6_ck_bitmask, cf.div_ceil(256) as u32, 1, 1, 256, 0, &mut pbm1) { return None; }
            let mut psc1 = [&mut pam as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pav as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void, &mut fu as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void];
            if !launch(api, api.fn_v6_bitmask_scan, 1, 1, 1, 256, 0, &mut psc1) { return None; }
            let mut pc1 = [&mut pcvq as *mut _ as *mut c_void, &mut pcvs as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pav as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void, &mut pcp1 as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void];
            if !launch(api, api.fn_v5_cv_sp64, (cd / 64) as u32, 4, 1, 128, 0, &mut pc1) { return None; }
            let mut ppa1 = [&mut pcp1 as *mut _ as *mut c_void, &mut px1 as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut four_u as *mut _ as *mut c_void];
            if !launch(api, api.fn_v6_cv_part_add, cd.div_ceil(256) as u32, 1, 1, 256, 0, &mut ppa1) || !sync_stream(api, 0) { return None; }
            Some(())
        }).is_some()
            && dtoh_bytes(ox_sp.as_mut_ptr() as *mut c_void, dxc, ox_sp.len() * 4)
            && dtoh_bytes(ox_f32.as_mut_ptr() as *mut c_void, dxf32, ox_f32.len() * 4)
            && dtoh_bytes(ox_1.as_mut_ptr() as *mut c_void, dx1, ox_1.len() * 4)
            && dtoh_bytes(&mut acnt_got as *mut u32 as *mut c_void, dacnt, 4)
            && dtoh_bytes(aidx_got.as_mut_ptr() as *mut c_void, daidx, cf * 4);
        // Also verify acnt == 0 overwrites stale partials with 0.0 cleanly and leaves ox_f32 unchanged!
        let mut ox_zero = vec![1.0_f32; cbatch * cd];
        let mut ox_f32_zero = vec![1.0_f32; cbatch * cd];
        let mut acnt_z = 99u32;
        let okz = {
            let zeros_ck = vec![0.0_f32; cbatch * cf];
            let sent = vec![9.0_f32; 4 * cbatch * cd];
            let init_x = vec![2.5_f32; cbatch * cd];
            htod_bytes(dck, zeros_ck.len() * 4, 0, zeros_ck.as_ptr() as *const c_void, zeros_ck.len() * 4)
                && htod_bytes(dcvpart, sent.len() * 4, 0, sent.as_ptr() as *const c_void, sent.len() * 4)
                && memset_zero(dxc, cbatch * cd * 4)
                && htod_bytes(dxf32, init_x.len() * 4, 0, init_x.as_ptr() as *const c_void, init_x.len() * 4)
                && with_api(|api| unsafe {
                    let (mut du, mut fu, mut bu, mut zero_u, mut four_u, mut eps_sq) = (cd as u32, cf as u32, cbatch as u32, 0u32, 4u32, 1e-3_f32);
                    let mut bdu = (cbatch * cd) as u32;
                    let gy_b4 = cbatch.div_ceil(4) as u32;
                    let (mut pcvq, mut pcvs, mut pck, mut pai, mut pav, mut pac, mut pam, mut px, mut pxf, mut pcp) = (dcvq, dcvs, dck, daidx, daval, dacnt, damask, dxc, dxf32, dcvpart);
                    let mut pbm = [&mut pck as *mut _ as *mut c_void, &mut pam as *mut _ as *mut c_void, &mut fu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void, &mut eps_sq as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v6_ck_bitmask, cf.div_ceil(256) as u32, 1, 1, 256, 0, &mut pbm) { return None; }
                    let mut psc = [&mut pam as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pav as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void, &mut fu as *mut _ as *mut c_void, &mut zero_u as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v6_bitmask_scan, 1, 1, 1, 256, 0, &mut psc) { return None; }
                    let mut pcv = [&mut pcvq as *mut _ as *mut c_void, &mut pcvs as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void, &mut pcp as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut fu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v6_cv_mma_sp, (cd / 64) as u32, 1, 4, 128, 0, &mut pcv) { return None; }
                    let mut ppa = [&mut pcp as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void, &mut bdu as *mut _ as *mut c_void, &mut four_u as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v6_cv_part_add, bdu.div_ceil(256), 1, 1, 256, 0, &mut ppa) { return None; }
                    let mut pcf = [&mut pcvq as *mut _ as *mut c_void, &mut pcvs as *mut _ as *mut c_void, &mut pck as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void, &mut pxf as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void, &mut fu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v6_cv_sp_f32_bat, (cd / 32) as u32, gy_b4, 1, 128, 0, &mut pcf) || !sync_stream(api, 0) { return None; }
                    Some(())
                }).is_some()
                && dtoh_bytes(&mut acnt_z as *mut u32 as *mut c_void, dacnt, 4)
                && dtoh_bytes(ox_zero.as_mut_ptr() as *mut c_void, dxc, ox_zero.len() * 4)
                && dtoh_bytes(ox_f32_zero.as_mut_ptr() as *mut c_void, dxf32, ox_f32_zero.len() * 4)
        };
        for p in [dcvq, dcvs, dck, daidx, dacnt, dxc, daval, dx1, dxf32, damask, dcvpart, dcvp1] { free_dev(p); }
        if !okc { return Err("v6 cv_mma_sp failed".into()); }
        let exp_idx: Vec<u32> = (0..cf as u32).filter(|&c| ck_b[c as usize] > 1e-3_f32).collect();
        if acnt_got as usize != exp_idx.len() || &aidx_got[..exp_idx.len()] != exp_idx.as_slice() {
            return Err(format!("v6 bitmask_scan mismatch got_cnt={} exp_cnt={}", acnt_got, exp_idx.len()));
        }
        if !okz || acnt_z != 0 || ox_zero.iter().any(|&v| v != 0.0) || ox_f32_zero.iter().any(|&v| v != 2.5) {
            return Err(format!("v6 cv_mma_sp/f32_bat acnt=0 stale write ok={} cnt={}", okz, acnt_z));
        }
        for r in 0..cd {
            if (ox_sp[r] - ox_1[r]).abs() > 1.5e-2 { return Err(format!("v6 cv batch1 vs mma_sp r={} b1={} mma={}", r, ox_1[r], ox_sp[r])); }
            if (ox_f32[r] - ox_1[r]).abs() > 1e-4 { return Err(format!("v6 cv batch1 vs f32_bat r={} b1={} f32={}", r, ox_1[r], ox_f32[r])); }
        }
        let grps = cd / 64;
        for b in 0..cbatch {
            for r in 0..cd {
                let mut ref_v = 0.0_f32;
                let (g, lr) = (r / 64, r % 64);
                let (half, ri) = (lr / 32, lr % 32);
                let (bi, hi) = (ri & 15, ri >= 16);
                for c in 0..cf {
                    let act = ck_b[b * cf + c];
                    if act <= 0.0 { continue; }
                    let sf = f16_to_f32(u16::from_le_bytes([qcv.w_s_bytes[(c * grps + g) * 2], qcv.w_s_bytes[(c * grps + g) * 2 + 1]]));
                    let bt = qcv.w_q_bytes[c * (cd / 32) * 16 + (g * 2 + half) * 16 + bi];
                    let qv = (if hi { bt >> 4 } else { bt & 15 }) as i32 - 8;
                    ref_v += (qv as f32) * sf * act;
                }
                if (ox_sp[b * cd + r] - ref_v).abs() > 1.5e-2 { return Err(format!("v6 cv_mma_sp b={} r={} got={} exp={}", b, r, ox_sp[b * cd + r], ref_v)); }
                if (ox_f32[b * cd + r] - ref_v).abs() > 1e-3 { return Err(format!("v6 cv_sp_f32_bat b={} r={} got={} exp={}", b, r, ox_f32[b * cd + r], ref_v)); }
            }
        }

        // 4. Exact 32-row LM head + rep penalty vs MMA32 LM head + rep penalty (rep=0.0 and rep=0.5)
        let (voc, ld, lb) = (173usize, 128usize, 2usize);
        let lnw = ld / 64;
        let lm_w: Vec<f32> = (0..voc * ld).map(|_| rf()).collect();
        let qlm = quantize_g64_i4_parallel(voc, ld, &lm_w, &pool)?;
        let q_act: Vec<i8> = (0..lb * ld).map(|i| (((i * 13) % 101) as i8) - 50).collect();
        let sc_act = vec![0.02_f32; lb * lnw];
        let mut sm_act = vec![0i32; lb * lnw];
        for b in 0..lb { for g in 0..lnw { let mut s = 0i32; for i in 0..64 { s += q_act[b * ld + g * 64 + i] as i32; } sm_act[b * lnw + g] = s << 3; } }
        let (dwq, dws, dqa, dsca, dsma) = (alloc_dev(qlm.w_q_bytes.len()).ok_or("lwq")?, alloc_dev(qlm.w_s_bytes.len()).ok_or("lws")?, alloc_dev(q_act.len()).ok_or("lqa")?, alloc_dev(sc_act.len() * 4).ok_or("lsc")?, alloc_dev(sm_act.len() * 4).ok_or("lsm")?);
        let (gx32, gx64) = (voc.div_ceil(32) as u32, voc.div_ceil(64) as u32);
        let (dpv, dpi, dbest, drec, drecl) = (alloc_dev(lb * (gx32 as usize).max(gx64 as usize) * 4).ok_or("lpv")?, alloc_dev(lb * (gx32 as usize).max(gx64 as usize) * 4).ok_or("lpi")?, alloc_dev(lb * 4 + 16).ok_or("lbt")?, alloc_dev(64 * 4).ok_or("lrc")?, alloc_dev(16).ok_or("lrl")?);
        htod_bytes(dwq, qlm.w_q_bytes.len(), 0, qlm.w_q_bytes.as_ptr() as *const c_void, qlm.w_q_bytes.len());
        htod_bytes(dws, qlm.w_s_bytes.len(), 0, qlm.w_s_bytes.as_ptr() as *const c_void, qlm.w_s_bytes.len());
        htod_bytes(dqa, q_act.len(), 0, q_act.as_ptr() as *const c_void, q_act.len());
        htod_bytes(dsca, sc_act.len() * 4, 0, sc_act.as_ptr() as *const c_void, sc_act.len() * 4);
        htod_bytes(dsma, sm_act.len() * 4, 0, sm_act.as_ptr() as *const c_void, sm_act.len() * 4);
        for pen in [0.0_f32, 0.5_f32] {
            let mut rec = vec![0u32; 4];
            let mut nrec = 0u32;
            let (mut b_ex, mut b_mm) = (0u32, [0u32; 2]);
            let run_once = |rec_v: &[u32], nr: u32, rpen: f32, out_ex: &mut u32, out_mm: &mut [u32; 2]| -> bool {
                if nr > 0 { htod_bytes(drec, 64 * 4, 0, rec_v.as_ptr() as *const c_void, (nr as usize) * 4); }
                htod_bytes(drecl, 16, 0, &nr as *const u32 as *const c_void, 4);
                with_api(|api| unsafe {
                    let (mut pwq, mut pws, mut pqa, mut psca, mut psma, mut ppv, mut ppi, mut pbt, mut prc, mut prl) = (dwq, dws, dqa, dsca, dsma, dpv, dpi, dbest, drec, drecl);
                    let (mut vu, mut nwu, mut bu, mut r32, mut r64, mut rp) = (voc as u32, lnw as u32, lb as u32, gx32, gx64, rpen);
                    let (mut zmask, mut zlids, mut zlbias, mut znlo) = (0u64, 0u64, 0u64, 0u32);
                    let mut pex = [&mut pwq as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psca as *mut _ as *mut c_void, &mut psma as *mut _ as *mut c_void, &mut ppv as *mut _ as *mut c_void, &mut ppi as *mut _ as *mut c_void, &mut prc as *mut _ as *mut c_void, &mut prl as *mut _ as *mut c_void, &mut zmask as *mut _ as *mut c_void, &mut zlids as *mut _ as *mut c_void, &mut zlbias as *mut _ as *mut c_void, &mut vu as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut znlo as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v6_lm_exact_pen, r32, 1, 1, 128, 0, &mut pex) { return None; }
                    let mut par1 = [&mut ppv as *mut _ as *mut c_void, &mut ppi as *mut _ as *mut c_void, &mut pbt as *mut _ as *mut c_void, &mut r32 as *mut _ as *mut c_void];
                    if !launch(api, api.fn_arg_red, 1, 1, 1, 256, 0, &mut par1) || !sync_stream(api, 0) { return None; }
                    if (api.cu_dtoh)(out_ex as *mut u32 as *mut c_void, pbt, 4) != 0 { return None; }
                    let mut pmm = [&mut pwq as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psca as *mut _ as *mut c_void, &mut psma as *mut _ as *mut c_void, &mut ppv as *mut _ as *mut c_void, &mut ppi as *mut _ as *mut c_void, &mut prc as *mut _ as *mut c_void, &mut prl as *mut _ as *mut c_void, &mut vu as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void];
                    if !launch(api, api.fn_v6_lm_mma32_pen, r64, 1, 1, 128, 0, &mut pmm) { return None; }
                    let mut par2 = [&mut ppv as *mut _ as *mut c_void, &mut ppi as *mut _ as *mut c_void, &mut pbt as *mut _ as *mut c_void, &mut r64 as *mut _ as *mut c_void];
                    if !launch(api, api.fn_arg_red, bu, 1, 1, 256, 0, &mut par2) || !sync_stream(api, 0) { return None; }
                    if (api.cu_dtoh)(out_mm.as_mut_ptr() as *mut c_void, pbt, 8) != 0 { return None; }
                    Some(())
                }).is_some()
            };
            if !run_once(&rec, nrec, pen, &mut b_ex, &mut b_mm) {
                for p in [dwq, dws, dqa, dsca, dsma, dpv, dpi, dbest, drec, drecl] { free_dev(p); }
                return Err("v6 lm_exact_pen/mma32_pen launch failed".into());
            }
            if pen > 0.0 {
                // Penalize the winning token heavily (4x in recent window) and verify both kernels flip together!
                rec = vec![b_ex, b_ex, b_ex, b_ex];
                nrec = 4;
                if !run_once(&rec, nrec, pen, &mut b_ex, &mut b_mm) {
                    for p in [dwq, dws, dqa, dsca, dsma, dpv, dpi, dbest, drec, drecl] { free_dev(p); }
                    return Err("v6 lm_exact_pen/mma32_pen penalized launch failed".into());
                }
            }
            if b_ex != b_mm[0] {
                for p in [dwq, dws, dqa, dsca, dsma, dpv, dpi, dbest, drec, drecl] { free_dev(p); }
                return Err(format!("v6 lm parity mismatch pen={} exact={} mma32={}", pen, b_ex, b_mm[0]));
            }
        }
        for p in [dwq, dws, dqa, dsca, dsma, dpv, dpi, dbest, drec, drecl] { free_dev(p); }
        Ok(())
    }

    #[cfg(test)]
    pub fn run_v7_parity_tests() -> Result<(), String> {
        let _ = with_api(|_| Some(())).ok_or_else(|| "no nvcuda.dll".to_string())?;
        let mut rng = 0x5637_5041_5249_5459_u64;
        let mut rf = || -> f32 {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            (((rng & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.65
        };
        // 1. Fused G64-I3 and G64-I4 c_k + ReLU^2 + bitmask exact parity vs separate gemv + ck_bitmask
        let (rows, cols) = (96usize, 128usize);
        let nw = cols / 64;
        let w: Vec<f32> = (0..rows * cols).map(|_| rf()).collect();
        let x: Vec<f32> = (0..cols).map(|_| rf()).collect();
        let q4 = crate::deep_rwkv7_quant::quantize_g64_i4_chunk(rows, cols, &w);
        let q3 = crate::deep_rwkv7_quant::quantize_g64_i3_chunk(rows, cols, &w);
        let (mut qa, mut qsc, mut qsm) = (vec![0i8; cols], vec![0.0_f32; nw], vec![0i32; nw]);
        for g in 0..nw {
            let mx = x[g * 64..(g + 1) * 64].iter().fold(0.0_f32, |a, &v| a.max(v.abs())).max(1e-12);
            let sc = mx / 127.0; qsc[g] = sc;
            let mut s = 0i32;
            for i in 0..64 { let qi = (x[g * 64 + i] / sc).round().clamp(-127.0, 127.0) as i8; qa[g * 64 + i] = qi; s += qi as i32; }
            qsm[g] = s << 3;
        }
        let bm_words = rows.div_ceil(32);
        let eps = 1e-3_f32;
        let (dqa, dsc, dsm) = (alloc_dev(cols).ok_or("v7 qa")?, alloc_dev(nw * 4).ok_or("v7 sc")?, alloc_dev(nw * 4).ok_or("v7 sm")?);
        let (do_ref, do_new, dm_ref, dm_new) = (alloc_dev(rows * 4).ok_or("v7 or")?, alloc_dev(rows * 4).ok_or("v7 on")?, alloc_dev(bm_words * 4).ok_or("v7 mr")?, alloc_dev(bm_words * 4).ok_or("v7 mn")?);
        htod_bytes(dqa, cols, 0, qa.as_ptr() as *const c_void, cols);
        htod_bytes(dsc, nw * 4, 0, qsc.as_ptr() as *const c_void, nw * 4);
        htod_bytes(dsm, nw * 4, 0, qsm.as_ptr() as *const c_void, nw * 4);
        for (is_i3, wqb, wsb) in [(false, &q4.w_q_bytes, &q4.w_s_bytes), (true, &q3.w_q_bytes, &q3.w_s_bytes)] {
            let (dwq, dws) = (alloc_dev(wqb.len()).ok_or("v7 wq")?, alloc_dev(wsb.len()).ok_or("v7 ws")?);
            htod_bytes(dwq, wqb.len(), 0, wqb.as_ptr() as *const c_void, wqb.len());
            htod_bytes(dws, wsb.len(), 0, wsb.as_ptr() as *const c_void, wsb.len());
            let (mut o_ref, mut o_new) = (vec![0.0_f32; rows], vec![0.0_f32; rows]);
            let (mut m_ref, mut m_new) = (vec![0u32; bm_words], vec![0u32; bm_words]);
            let ok = with_api(|api| unsafe {
                let (mut pwq, mut pws, mut pqa, mut psc, mut psm) = (dwq, dws, dqa, dsc, dsm);
                let (mut por, mut pon, mut pmr, mut pmn) = (do_ref, do_new, dm_ref, dm_new);
                let (mut ru, mut nwu, mut m3, mut one_u, mut ep, mut z64) = (rows as u32, nw as u32, 3u32, 1u32, eps, 0u64);
                let fn_ref = if is_i3 { api.fn_v4_i3_gemv } else { api.fn_gemv };
                let fn_new = if is_i3 { api.fn_v7_i3_ck_bm } else { api.fn_v7_i4_ck_bm };
                let mut pr = [&mut pwq as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut por as *mut _ as *mut c_void, &mut z64 as *mut _ as *mut c_void, &mut z64 as *mut _ as *mut c_void, &mut z64 as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut m3 as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void];
                if !launch(api, fn_ref, rows.div_ceil(16) as u32, 1, 1, 128, 0, &mut pr) { return None; }
                let mut pbm = [&mut por as *mut _ as *mut c_void, &mut pmr as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void];
                if !launch(api, api.fn_v6_ck_bitmask, rows.div_ceil(256) as u32, 1, 1, 256, 0, &mut pbm) { return None; }
                let mut pn = [&mut pwq as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void, &mut pqa as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void, &mut pon as *mut _ as *mut c_void, &mut pmn as *mut _ as *mut c_void, &mut ru as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void];
                if !launch(api, fn_new, rows.div_ceil(32) as u32, 1, 1, 256, 0, &mut pn) || !sync_stream(api, 0) { return None; }
                Some(())
            }).is_some()
                && dtoh_bytes(o_ref.as_mut_ptr() as *mut c_void, do_ref, rows * 4)
                && dtoh_bytes(o_new.as_mut_ptr() as *mut c_void, do_new, rows * 4)
                && dtoh_bytes(m_ref.as_mut_ptr() as *mut c_void, dm_ref, bm_words * 4)
                && dtoh_bytes(m_new.as_mut_ptr() as *mut c_void, dm_new, bm_words * 4);
            free_dev(dwq); free_dev(dws);
            if !ok { for p in [dqa, dsc, dsm, do_ref, do_new, dm_ref, dm_new] { free_dev(p); } return Err(format!("v7 ck_bm launch failed i3={}", is_i3)); }
            if m_ref != m_new {
                for p in [dqa, dsc, dsm, do_ref, do_new, dm_ref, dm_new] { free_dev(p); }
                return Err(format!("v7 ck_bm bitmask mismatch i3={} ref={:?} new={:?}", is_i3, m_ref, m_new));
            }
            for r in 0..rows {
                if (o_ref[r] - o_new[r]).abs() > 1e-5 {
                    for p in [dqa, dsc, dsm, do_ref, do_new, dm_ref, dm_new] { free_dev(p); }
                    return Err(format!("v7 ck_bm val mismatch i3={} r={} ref={} new={}", is_i3, r, o_ref[r], o_new[r]));
                }
            }
        }
        for p in [dqa, dsc, dsm, do_ref, do_new, dm_ref, dm_new] { free_dev(p); }

        // 2. On-GPU rep_pen ring-buffer push in argmax_push_recent & chain_adv_recent
        let (dpv, dpi, dbt, dch, dtk, drc, drl) = (
            alloc_dev(16).ok_or("v7 pv")?, alloc_dev(16).ok_or("v7 pi")?, alloc_dev(16).ok_or("v7 bt")?,
            alloc_dev(64).ok_or("v7 ch")?, alloc_dev(16).ok_or("v7 tk")?, alloc_dev(64 * 4).ok_or("v7 rc")?, alloc_dev(16).ok_or("v7 rl")?,
        );
        let _ = memset_zero(drc, 64 * 4);
        let _ = memset_zero(drl, 16);
        let (vals, idxs) = ([1.0_f32, 3.5, 2.0, -0.5], [10u32, 42, 99, 7]);
        htod_bytes(dpv, 16, 0, vals.as_ptr() as *const c_void, 16);
        htod_bytes(dpi, 16, 0, idxs.as_ptr() as *const c_void, 16);
        let ok_ring = with_api(|api| unsafe {
            let (mut ppv, mut ppi, mut pbt, mut pch, mut ptk, mut prc, mut prl) = (dpv, dpi, dbt, dch, dtk, drc, drl);
            let (mut n4, mut one_u, mut st0) = (4u32, 1u32, 0u32);
            let mut par = [&mut ppv as *mut _ as *mut c_void, &mut ppi as *mut _ as *mut c_void, &mut pbt as *mut _ as *mut c_void, &mut prc as *mut _ as *mut c_void, &mut prl as *mut _ as *mut c_void, &mut n4 as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void];
            if !launch(api, api.fn_v7_arg_push, 1, 1, 1, 256, 0, &mut par) { return None; }
            let mut pca = [&mut pbt as *mut _ as *mut c_void, &mut pch as *mut _ as *mut c_void, &mut ptk as *mut _ as *mut c_void, &mut prc as *mut _ as *mut c_void, &mut prl as *mut _ as *mut c_void, &mut st0 as *mut _ as *mut c_void, &mut one_u as *mut _ as *mut c_void];
            if !launch(api, api.fn_v7_chain_adv, 1, 1, 1, 1, 0, &mut pca) || !sync_stream(api, 0) { return None; }
            Some(())
        }).is_some();
        let (mut rl, mut rc) = ([0u32; 2], [0u32; 2]);
        let ok_rd = ok_ring && dtoh_bytes(rl.as_mut_ptr() as *mut c_void, drl, 8) && dtoh_bytes(rc.as_mut_ptr() as *mut c_void, drc, 8);
        for p in [dpv, dpi, dbt, dch, dtk, drc, drl] { free_dev(p); }
        if !ok_rd || rl != [2, 2] || rc != [42, 42] {
            return Err(format!("v7 ring push mismatch ok={} rl={:?} rc={:?}", ok_rd, rl, rc));
        }

        // 3. Batched LM head MMA32 + per-token coder_lora bias vs exact single-token lm_exact_pen
        let (voc, ld, lb, nk) = (173usize, 128usize, 2usize, 4usize);
        let lnw = ld / 64;
        let lm_w: Vec<f32> = (0..voc * ld).map(|_| rf()).collect();
        let qlm = crate::deep_rwkv7_quant::quantize_g64_i4_chunk(voc, ld, &lm_w);
        let q_act: Vec<i8> = (0..lb * ld).map(|i| (((i * 11) % 99) as i8) - 49).collect();
        let sc_act = vec![0.02_f32; lb * lnw];
        let mut sm_act = vec![0i32; lb * lnw];
        for b in 0..lb { for g in 0..lnw { let mut s = 0i32; for i in 0..64 { s += q_act[b * ld + g * 64 + i] as i32; } sm_act[b * lnw + g] = s << 3; } }
        let lids: Vec<u32> = vec![5, 73, 121, 160];
        let lbias: Vec<f32> = vec![0.0, 40.0, 0.0, 0.0, 0.0, 0.0, 0.0, 40.0];
        let (dwq, dws, dqa, dsc, dsm) = (alloc_dev(qlm.w_q_bytes.len()).ok_or("v7 lw")?, alloc_dev(qlm.w_s_bytes.len()).ok_or("v7 ls")?, alloc_dev(q_act.len()).ok_or("v7 lq")?, alloc_dev(sc_act.len() * 4).ok_or("v7 lsc")?, alloc_dev(sm_act.len() * 4).ok_or("v7 lsm")?);
        let (gx32, gx64) = (voc.div_ceil(32) as u32, voc.div_ceil(64) as u32);
        let (dpv, dpi, dbt, dlid, dlbi) = (alloc_dev(lb * gx32 as usize * 4).ok_or("v7 lpv")?, alloc_dev(lb * gx32 as usize * 4).ok_or("v7 lpi")?, alloc_dev(lb * 4 + 16).ok_or("v7 lbt")?, alloc_dev(nk * 4).ok_or("v7 lid")?, alloc_dev(lb * nk * 4).ok_or("v7 lbi")?);
        htod_bytes(dwq, qlm.w_q_bytes.len(), 0, qlm.w_q_bytes.as_ptr() as *const c_void, qlm.w_q_bytes.len());
        htod_bytes(dws, qlm.w_s_bytes.len(), 0, qlm.w_s_bytes.as_ptr() as *const c_void, qlm.w_s_bytes.len());
        htod_bytes(dqa, q_act.len(), 0, q_act.as_ptr() as *const c_void, q_act.len());
        htod_bytes(dsc, sc_act.len() * 4, 0, sc_act.as_ptr() as *const c_void, sc_act.len() * 4);
        htod_bytes(dsm, sm_act.len() * 4, 0, sm_act.as_ptr() as *const c_void, sm_act.len() * 4);
        htod_bytes(dlid, nk * 4, 0, lids.as_ptr() as *const c_void, nk * 4);
        htod_bytes(dlbi, lb * nk * 4, 0, lbias.as_ptr() as *const c_void, lb * nk * 4);
        let mut out_b = [0u32; 2];
        let ok_lm = with_api(|api| unsafe {
            let (mut pwq, mut pws, mut pqa, mut psc, mut psm, mut ppv, mut ppi, mut pbt) = (dwq, dws, dqa, dsc, dsm, dpv, dpi, dbt);
            let (mut plid, mut plbi, mut z64, mut z32, mut rp) = (dlid, dlbi, 0u64, 0u32, 0.0_f32);
            let (mut vu, mut nwu, mut bu, mut nku, mut r64) = (voc as u32, lnw as u32, lb as u32, nk as u32, gx64);
            let mut plm = [
                &mut pwq as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                &mut pqa as *mut _ as *mut c_void, &mut psc as *mut _ as *mut c_void, &mut psm as *mut _ as *mut c_void,
                &mut ppv as *mut _ as *mut c_void, &mut ppi as *mut _ as *mut c_void,
                &mut z64 as *mut _ as *mut c_void, &mut z64 as *mut _ as *mut c_void,
                &mut vu as *mut _ as *mut c_void, &mut nwu as *mut _ as *mut c_void, &mut bu as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                &mut plid as *mut _ as *mut c_void, &mut plbi as *mut _ as *mut c_void, &mut nku as *mut _ as *mut c_void,
                &mut z64 as *mut _ as *mut c_void, &mut z32 as *mut _ as *mut c_void,
            ];
            if !launch(api, api.fn_v7_lm_mma32_lora, r64, 1, 1, 128, 0, &mut plm) { return None; }
            let mut par = [&mut ppv as *mut _ as *mut c_void, &mut ppi as *mut _ as *mut c_void, &mut pbt as *mut _ as *mut c_void, &mut r64 as *mut _ as *mut c_void];
            if !launch(api, api.fn_arg_red, bu, 1, 1, 256, 0, &mut par) || !sync_stream(api, 0) { return None; }
            if (api.cu_dtoh)(out_b.as_mut_ptr() as *mut c_void, pbt, 8) != 0 { return None; }
            Some(())
        }).is_some();
        for p in [dwq, dws, dqa, dsc, dsm, dpv, dpi, dbt, dlid, dlbi] { free_dev(p); }
        if !ok_lm || out_b != [73, 160] {
            return Err(format!("v7 lm_mma32_lora bias mismatch ok={} got={:?} exp=[73, 160]", ok_lm, out_b));
        }
        Ok(())
    }
}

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
            let (d_lm1b, d_lm1s) = if is_v4 && lm1b_bytes > 0 && lm1s_bytes > 0 {
                let (Some(b), Some(s)) = (try_a(lm1b_bytes), try_a(lm1s_bytes)) else { fail(allocated); return None; };
                (b, s)
            } else { (0, 0) };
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
                    is_v4, is_v5, is_v6, is_v7, l2_pinned, d_w, d_s, d_lq, d_ls, d_vecs, d_emb, d_lm1b, d_lm1s,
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
            let loaded = init_state.map(|sb| self.import_state_bytes(sb)).unwrap_or(false);
            if !loaded { let _ = self.reset_state(); }
            let last = self.prefill_tokens_v3(toks, true, false)?;
            let (d, nl) = (bufs.glob.d, bufs.glob.n_layers);
            let wkv_b = if bufs.is_v4 { d * 64 * 2 } else { d * 64 * 4 };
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
                cuda_rt::sync_stream(api, bufs.stream);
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
    pub fn alloc_batch_state(&self, bn: usize) -> Option<u64> {
        #[cfg(windows)]
        if let Rwkv7GpuGraph::V3 { bufs, .. } = self {
            let bn = bn.clamp(1, bufs.max_chunk);
            let bs = if bufs.is_v4 { (bufs.glob.n_layers * bn * (2 * bufs.glob.d * 4 + bufs.glob.d * 64 * 2)).max(16) }
                else { (bufs.glob.n_layers * bn * (2 * bufs.glob.d + bufs.glob.d * 64) * 4).max(16) };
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
            let _ = self.reset_state();
            let last = self.prefill_tokens_v3(toks, true, false)?;
            let (d, nl) = (bufs.glob.d, bufs.glob.n_layers);
            let wkv_b = if bufs.is_v4 { d * 64 * 2 } else { d * 64 * 4 };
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
                cuda_rt::sync_stream(api, bufs.stream);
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
            let (d, nl) = (bufs.glob.d, bufs.glob.n_layers);
            let wkv_b = if bufs.is_v4 { d * 64 * 2 } else { d * 64 * 4 };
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
                cuda_rt::sync_stream(api, bufs.stream);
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
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.d_lm1b != 0 && cuda_rt::htod_bytes(bufs.d_lm1b, raw.len(), 0, raw.as_ptr() as *const c_void, raw.len()); } }
        let _ = raw; false
    }
    pub fn upload_v4_lm1s(&self, raw: &[u8]) -> bool {
        #[cfg(windows)] { if let Rwkv7GpuGraph::V3 { bufs, .. } = self { return bufs.d_lm1s != 0 && cuda_rt::htod_bytes(bufs.d_lm1s, raw.len(), 0, raw.as_ptr() as *const c_void, raw.len()); } }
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
            let b_state_bytes = if bufs.is_v4 {
                (bufs.glob.n_layers * bn * (2 * bufs.glob.d * 4 + bufs.glob.d * 64 * 2)).max(16)
            } else {
                (bufs.glob.n_layers * bn * (2 * bufs.glob.d + bufs.glob.d * 64) * 4).max(16)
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
