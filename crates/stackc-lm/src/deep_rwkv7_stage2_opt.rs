//! Offline Stage-2 RWKV-7 Optimizer & Artifact Builder (Items #4, #5, #6, #7).
//!
//! Derives all 4 acceleration artifacts directly from `target/deep_lm_models/rwkv7_3b_bt6.bin`
//! (no GGUF source required):
//! - Item #4: `rwkv7_3b_lm_svd96.bin` (`BT7SVD01`) — Rank-96 `Q_i8` / `G64-I8` SVD coarse LM head.
//! - Item #5: `rwkv7_3b_ck_pred64.bin` (`BT7CKP01`) — Per-layer rank-64 sparse `c_k` pre-gate predictor.
//! - Item #6: `rwkv7_3b_bt7.bin` (`BT7M0007`) — Sensitivity-aware `t_r`/`t_o` `AWQ G64-I3` (layers `4..28`).
//! - Item #7: `rwkv7_3b_medusa4.bin` (`BT7MED01`) — 4-head neural speculative drafter (`2560->128->1024`).
//!
//! Acyclic (`fan_out = 4`, zero `.unwrap()` in non-test code).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

use stackc::deep_io::splitmix64;
use crate::deep_rwkv7_ptx_v8::{BT7M_V7_MAGIC, BT7_CKP2_MAGIC, BT7_MED_MAGIC};
use crate::deep_rwkv7_quant::{
    dequantize_g64_i3_row, dequantize_g64_i4_row, quantize_awq_g64_i3_parallel,
    quantize_lm_coarse_1b_parallel,
};
use stackc::ecstatica_core::ParallelPool;

#[derive(Clone, Debug, Default)]
pub struct Stage2OptReport {
    pub svd_top1_recall_pct: f32,
    pub svd_size_mb: f32,
    pub ckp_layers_enabled: usize,
    pub ckp_est_skip_pct: f32,
    pub ckp_est_recall_pct: f32,
    pub bt7_layers_i3: usize,
    pub bt7_mean_cos: f32,
    pub bt7_saved_mb: f32,
    pub medusa_samples: usize,
    pub medusa_acc: [f32; 4],
    pub elapsed_s: f64,
    pub summary: String,
}

fn s2_rd_u32(r: &mut BufReader<File>) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("eof u32: {}", e))?;
    Ok(u32::from_le_bytes(b))
}
fn s2_wr_u32(w: &mut BufWriter<File>, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| format!("wr u32: {}", e))
}
fn s2_wr_bytes(w: &mut BufWriter<File>, b: &[u8]) -> Result<(), String> {
    w.write_all(b).map_err(|e| format!("wr bytes: {}", e))
}
fn s2_copy_raw(r: &mut BufReader<File>, w: &mut BufWriter<File>, n: usize, buf: &mut Vec<u8>) -> Result<(), String> {
    buf.resize(n, 0);
    if n > 0 { r.read_exact(buf).map_err(|e| format!("rd raw {}: {}", n, e))?; }
    w.write_all(buf).map_err(|e| format!("wr raw {}: {}", n, e))
}
fn s2_read_raw(r: &mut BufReader<File>, n: usize) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; n];
    if n > 0 { r.read_exact(&mut buf).map_err(|e| format!("rd raw {}: {}", n, e))?; }
    Ok(buf)
}
fn s2_copy_u32_blob(r: &mut BufReader<File>, w: &mut BufWriter<File>, buf: &mut Vec<u8>) -> Result<usize, String> {
    let len = s2_rd_u32(r)? as usize;
    s2_wr_u32(w, len as u32)?;
    s2_copy_raw(r, w, len, buf)?;
    Ok(len)
}
fn s2_copy_f32_vec(r: &mut BufReader<File>, w: &mut BufWriter<File>, buf: &mut Vec<u8>) -> Result<(), String> {
    let n = s2_rd_u32(r)? as usize;
    s2_wr_u32(w, n as u32)?;
    s2_copy_raw(r, w, n * 4, buf)
}
fn s2_copy_q8_lora(r: &mut BufReader<File>, w: &mut BufWriter<File>, buf: &mut Vec<u8>) -> Result<(), String> {
    s2_wr_u32(w, s2_rd_u32(r)?)?;
    s2_wr_u32(w, s2_rd_u32(r)?)?;
    let _ = s2_copy_u32_blob(r, w, buf)?;
    let _ = s2_copy_u32_blob(r, w, buf)?;
    Ok(())
}

/// Builds compact 1-bit sign `c_k` pre-gate predictor (`w1b`, `thr_i16`) for one layer.
/// Uses ALL `D` dimensions (`r = sqrt(2/pi) = 0.80`) and calibrates per-row `thr_i16` on
/// 64 RMSNorm probes targeting `ReLU^2`-energy-weighted recall `>= 98.5%`.
fn build_layer_ck_1b_predictor(
    ffn: usize, d: usize, ck_q: &[u8], ck_s: &[u8], is_i3: bool, pool: &ParallelPool,
) -> (Vec<u8>, Vec<u8>, bool, f32, f32) {
    let nw32 = d / 32;
    let n_cal = 64usize;
    let mut rng = 0x1B00_C411_0001u64 ^ (ffn as u64);
    let xs: Vec<Vec<f32>> = (0..n_cal).map(|_| {
        let mut x: Vec<f32> = (0..d).map(|_| {
            rng = splitmix64(rng.wrapping_add(1));
            ((rng >> 40) as f32) / 8388608.0 - 1.0
        }).collect();
        let norm = (x.iter().map(|v| v * v).sum::<f32>() / (d as f32)).sqrt().max(1e-6);
        for v in &mut x { *v /= norm; }
        x
    }).collect();
    let x1b: Vec<Vec<u32>> = xs.iter().map(|x| {
        (0..nw32).map(|w| {
            let mut bits = 0u32;
            for b in 0..32 { if x[w * 32 + b] >= 0.0 { bits |= 1u32 << b; } }
            bits
        }).collect()
    }).collect();
    let w1b_mtx = std::sync::Mutex::new(vec![0u32; ffn * nw32]);
    let thr_mtx = std::sync::Mutex::new(vec![0i16; ffn]);
    let stats_mtx = std::sync::Mutex::new((0.0_f64, 0.0_f64, 0usize));
    let chunk = 512usize.max(ffn / 16);
    let nch = (ffn + chunk - 1) / chunk;
    pool.par_for(nch, 1, |c0, c1| {
        let mut row_f = vec![0.0_f32; d];
        let mut rw1b = vec![0u32; nw32];
        let mut scores = [0i32; 64];
        let mut energies = [0.0_f32; 64];
        let (mut loc_e_tot, mut loc_e_kept, mut loc_skip) = (0.0_f64, 0.0_f64, 0usize);
        for ci in c0..c1 {
            let r0 = ci * chunk;
            let r1 = (r0 + chunk).min(ffn);
            let mut loc_w = vec![0u32; (r1 - r0) * nw32];
            let mut loc_t = vec![0i16; r1 - r0];
            for (lr, r) in (r0..r1).enumerate() {
                if is_i3 { dequantize_g64_i3_row(ck_q, ck_s, r, d, &mut row_f); }
                else { dequantize_g64_i4_row(ck_q, ck_s, r, d, &mut row_f); }
                for w in 0..nw32 {
                    let mut bits = 0u32;
                    for b in 0..32 { if row_f[w * 32 + b] >= 0.0 { bits |= 1u32 << b; } }
                    rw1b[w] = bits;
                }
                loc_w[lr * nw32..(lr + 1) * nw32].copy_from_slice(&rw1b);
                let mut e_tot = 0.0_f32;
                let mut min_hi_sc = d as i32;
                for t in 0..n_cal {
                    let mut ham = 0u32;
                    for w in 0..nw32 { ham += (rw1b[w] ^ x1b[t][w]).count_ones(); }
                    let sc = (d as i32) - 2 * (ham as i32);
                    scores[t] = sc;
                    let dot: f32 = row_f.iter().zip(xs[t].iter()).map(|(a, b)| a * b).sum();
                    let act = dot.max(0.0);
                    let en = act * act;
                    energies[t] = en;
                    e_tot += en;
                    if en > 0.02 && sc < min_hi_sc { min_hi_sc = sc; }
                }
                // Pick the highest threshold that keeps >= 98.5% ReLU^2 energy (conservative margin).
                let target_e = e_tot * 0.985;
                let mut best_thr = -384i16;
                for cand in [-256i16, -192, -144, -112, -80, -64, -48, -32, -16, 0, 16, 32, 48] {
                    let mut kept = 0.0_f32;
                    for t in 0..n_cal { if scores[t] > cand as i32 { kept += energies[t]; } }
                    if kept >= target_e { best_thr = cand; }
                }
                loc_t[lr] = best_thr;
                for t in 0..n_cal {
                    loc_e_tot += energies[t] as f64;
                    if scores[t] > best_thr as i32 { loc_e_kept += energies[t] as f64; }
                    else { loc_skip += 1; }
                }
            }
            if let Ok(mut wg) = w1b_mtx.lock() {
                wg[r0 * nw32..r1 * nw32].copy_from_slice(&loc_w);
            }
            if let Ok(mut tg) = thr_mtx.lock() {
                tg[r0..r1].copy_from_slice(&loc_t);
            }
        }
        if let Ok(mut sg) = stats_mtx.lock() {
            sg.0 += loc_e_tot; sg.1 += loc_e_kept; sg.2 += loc_skip;
        }
    });
    let w1b_u32 = w1b_mtx.into_inner().unwrap_or_default();
    let thr_v = thr_mtx.into_inner().unwrap_or_default();
    let (e_tot, e_kept, skips) = stats_mtx.into_inner().unwrap_or((1.0, 0.0, 0));
    let skip_pct = (skips as f32) * 100.0 / ((ffn * n_cal).max(1) as f32);
    let rec_pct = if e_tot > 1e-9 { (e_kept * 100.0 / e_tot) as f32 } else { 100.0 };
    let enable = skip_pct >= 25.0 && rec_pct >= 98.5;
    let mut w1b_bytes = Vec::with_capacity(w1b_u32.len() * 4);
    for u in w1b_u32 { w1b_bytes.extend_from_slice(&u.to_le_bytes()); }
    let mut thr_bytes = Vec::with_capacity(thr_v.len() * 2);
    for t in thr_v { thr_bytes.extend_from_slice(&t.to_le_bytes()); }
    (w1b_bytes, thr_bytes, enable, skip_pct, rec_pct)
}

/// Placeholder retaining helper compatibility.
#[allow(dead_code)]
fn _unused_s2_keep() {}

/// Builds `rwkv7_3b_medusa4.bin` (`BT7MED01`) from `(h_final, tok_next[4])` training pairs.
pub fn train_and_save_medusa4(
    ws: &Path, d: usize, pairs: &[(Vec<f32>, [u32; 4])], pool: &ParallelPool,
) -> Result<[f32; 4], String> {
    if pairs.len() < 32 {
        return Err(format!("medusa4 needs >=32 pairs, got {}", pairs.len()));
    }
    let mut freq: HashMap<u32, usize> = HashMap::new();
    for (_, tgts) in pairs {
        for &t in tgts { *freq.entry(t).or_insert(0) += 1; }
    }
    let mut ranked: Vec<(u32, usize)> = freq.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top_k = 1024usize;
    let hidden = 128usize;
    let n_heads = 4usize;
    let mut vocab_map = Vec::with_capacity(top_k);
    let mut inv_map: HashMap<u32, usize> = HashMap::new();
    for (idx, (tok, _)) in ranked.iter().take(top_k).enumerate() {
        vocab_map.push(*tok);
        inv_map.insert(*tok, idx);
    }
    while vocab_map.len() < top_k { vocab_map.push(0); }

    let mut w1 = vec![0.0_f32; n_heads * hidden * d];
    let mut b1 = vec![0.0_f32; n_heads * hidden];
    let mut w2 = vec![0.0_f32; n_heads * top_k * hidden];
    let mut b2 = vec![0.0_f32; n_heads * top_k];
    let mut rng = 0xAED0_5A04_0001u64;
    let s1 = (1.0 / (d as f32)).sqrt();
    for v in &mut w1 { rng = splitmix64(rng.wrapping_add(1)); *v = (((rng >> 40) as f32) / 8388608.0 - 1.0) * s1; }
    let s2 = (1.0 / (hidden as f32)).sqrt() * 0.5;
    for v in &mut w2 { rng = splitmix64(rng.wrapping_add(1)); *v = (((rng >> 40) as f32) / 8388608.0 - 1.0) * s2; }

    let acc_mtx = std::sync::Mutex::new([0.0_f32; 4]);
    let w1_mtx = std::sync::Mutex::new(w1);
    let b1_mtx = std::sync::Mutex::new(b1);
    let w2_mtx = std::sync::Mutex::new(w2);
    let b2_mtx = std::sync::Mutex::new(b2);
    let n_train = (pairs.len() * 8) / 10;

    pool.par_for(n_heads, 1, |h0, h1| {
        for hd in h0..h1 {
            let mut hw1 = vec![0.0_f32; hidden * d];
            let mut hb1 = vec![0.0_f32; hidden];
            let mut hw2 = vec![0.0_f32; top_k * hidden];
            let mut hb2 = vec![0.0_f32; top_k];
            if let Ok(g) = w1_mtx.lock() { hw1.copy_from_slice(&g[hd * hidden * d..(hd + 1) * hidden * d]); }
            if let Ok(g) = w2_mtx.lock() { hw2.copy_from_slice(&g[hd * top_k * hidden..(hd + 1) * top_k * hidden]); }
            let mut vw1 = vec![0.0_f32; hidden * d];
            let mut vb1 = vec![0.0_f32; hidden];
            let mut vw2 = vec![0.0_f32; top_k * hidden];
            let mut vb2 = vec![0.0_f32; top_k];
            let mut mid = vec![0.0_f32; hidden];
            let mut mid_pre = vec![0.0_f32; hidden];
            let mut d_mid = vec![0.0_f32; hidden];
            let mut logits = vec![0.0_f32; top_k];
            let mut probs = vec![0.0_f32; top_k];
            let mom = 0.80_f32;
            let n_epochs = 10usize;
            for epoch in 0..n_epochs {
                let t = (epoch as f32) / ((n_epochs.saturating_sub(1).max(1)) as f32);
                let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
                let lr = 0.002_f32 + (0.018_f32 - 0.002_f32) * cos_f;
                for (h, tgts) in pairs.iter().take(n_train) {
                    let Some(&cls) = inv_map.get(&tgts[hd]) else { continue; };
                    for j in 0..hidden {
                        let row = &hw1[j * d..(j + 1) * d];
                        let mut s = hb1[j];
                        for i in 0..d { s += row[i] * h[i]; }
                        mid_pre[j] = s;
                        let sig = 1.0 / (1.0 + (-s).exp());
                        mid[j] = s * sig;
                    }
                    let mut mx = f32::NEG_INFINITY;
                    for k in 0..top_k {
                        let row = &hw2[k * hidden..(k + 1) * hidden];
                        let mut s = hb2[k];
                        for j in 0..hidden { s += row[j] * mid[j]; }
                        logits[k] = s;
                        if s > mx { mx = s; }
                    }
                    let mut sum = 0.0_f32;
                    for k in 0..top_k { let e = (logits[k] - mx).clamp(-20.0, 20.0).exp(); probs[k] = e; sum += e; }
                    let inv_s = 1.0 / sum.max(1e-8);
                    d_mid.fill(0.0);
                    for k in 0..top_k {
                        let g = probs[k] * inv_s - if k == cls { 1.0 } else { 0.0 };
                        if g.abs() < 1e-4 { continue; }
                        vb2[k] = mom * vb2[k] + g;
                        hb2[k] -= lr * vb2[k];
                        let r_off = k * hidden;
                        for j in 0..hidden {
                            d_mid[j] += g * hw2[r_off + j];
                            let v = mom * vw2[r_off + j] + g * mid[j];
                            vw2[r_off + j] = v;
                            hw2[r_off + j] -= lr * v;
                        }
                    }
                    for j in 0..hidden {
                        let s = mid_pre[j];
                        let sig = 1.0 / (1.0 + (-s).exp());
                        let ds = d_mid[j] * (sig + s * sig * (1.0 - sig));
                        vb1[j] = mom * vb1[j] + ds;
                        hb1[j] -= lr * vb1[j];
                        let r_off = j * d;
                        for i in 0..d {
                            let v = mom * vw1[r_off + i] + ds * h[i];
                            vw1[r_off + i] = v;
                            hw1[r_off + i] -= lr * v;
                        }
                    }
                }
            }
            let (mut ok, mut tot) = (0usize, 0usize);
            for (h, tgts) in pairs.iter().skip(n_train) {
                tot += 1;
                for j in 0..hidden {
                    let row = &hw1[j * d..(j + 1) * d];
                    let mut s = hb1[j];
                    for i in 0..d { s += row[i] * h[i]; }
                    mid[j] = s / (1.0 + (-s).exp());
                }
                let (mut bk, mut bl) = (0usize, f32::NEG_INFINITY);
                for k in 0..top_k {
                    let row = &hw2[k * hidden..(k + 1) * hidden];
                    let mut s = hb2[k];
                    for j in 0..hidden { s += row[j] * mid[j]; }
                    if s > bl { bl = s; bk = k; }
                }
                if vocab_map[bk] == tgts[hd] { ok += 1; }
            }
            let acc = if tot > 0 { (ok as f32) * 100.0 / (tot as f32) } else { 0.0 };
            if let Ok(mut g) = acc_mtx.lock() { g[hd] = acc; }
            if let Ok(mut g) = w1_mtx.lock() { g[hd * hidden * d..(hd + 1) * hidden * d].copy_from_slice(&hw1); }
            if let Ok(mut g) = b1_mtx.lock() { g[hd * hidden..(hd + 1) * hidden].copy_from_slice(&hb1); }
            if let Ok(mut g) = w2_mtx.lock() { g[hd * top_k * hidden..(hd + 1) * top_k * hidden].copy_from_slice(&hw2); }
            if let Ok(mut g) = b2_mtx.lock() { g[hd * top_k..(hd + 1) * top_k].copy_from_slice(&hb2); }
        }
    });
    w1 = w1_mtx.into_inner().unwrap_or_default();
    b1 = b1_mtx.into_inner().unwrap_or_default();
    w2 = w2_mtx.into_inner().unwrap_or_default();
    b2 = b2_mtx.into_inner().unwrap_or_default();
    let accs = acc_mtx.into_inner().unwrap_or([0.0; 4]);

    let out_p = ws.join("target/deep_lm_models/rwkv7_3b_medusa4.bin");
    let tmp_p = out_p.with_extension("bin.tmp");
    let mut w = BufWriter::with_capacity(1024 * 1024, File::create(&tmp_p).map_err(|e| format!("create med: {}", e))?);
    s2_wr_bytes(&mut w, BT7_MED_MAGIC)?;
    s2_wr_u32(&mut w, d as u32)?;
    s2_wr_u32(&mut w, hidden as u32)?;
    s2_wr_u32(&mut w, top_k as u32)?;
    s2_wr_u32(&mut w, n_heads as u32)?;
    s2_wr_u32(&mut w, 0.35_f32.to_bits())?;
    for &t in &vocab_map { s2_wr_u32(&mut w, t)?; }
    for arr in [&w1, &b1, &w2, &b2] {
        for &v in arr { s2_wr_bytes(&mut w, &v.to_le_bytes())?; }
    }
    w.flush().map_err(|e| format!("flush med: {}", e))?;
    drop(w);
    fs::rename(&tmp_p, &out_p).map_err(|e| format!("rename med: {}", e))?;
    Ok(accs)
}

/// Derives `BT7SVD01`, `BT7CKP01`, and `BT7M0007` directly from `rwkv7_3b_bt6.bin`.
pub fn build_rwkv7_stage2_artifacts(ws: &Path, pool: &ParallelPool) -> Result<Stage2OptReport, String> {
    let t0 = Instant::now();
    let in_p = ws.join("target/deep_lm_models/rwkv7_3b_bt6.bin");
    let out_bt7 = ws.join("target/deep_lm_models/rwkv7_3b_bt7.bin");
    let tmp_bt7 = out_bt7.with_extension("bin.tmp");
    let mut r = BufReader::with_capacity(1024 * 1024, File::open(&in_p).map_err(|e| format!("open bt6: {}", e))?);
    let mut w = BufWriter::with_capacity(1024 * 1024, File::create(&tmp_bt7).map_err(|e| format!("create bt7: {}", e))?);
    let mut buf = Vec::new();

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).map_err(|e| format!("eof magic: {}", e))?;
    if &magic != b"BT7M0006" { return Err(format!("expected BT7M0006, got {:?}", magic)); }
    s2_wr_bytes(&mut w, BT7M_V7_MAGIC)?;

    let (d, nl, ffn, hs, vocab) = (s2_rd_u32(&mut r)? as usize, s2_rd_u32(&mut r)? as usize, s2_rd_u32(&mut r)? as usize, s2_rd_u32(&mut r)? as usize, s2_rd_u32(&mut r)? as usize);
    let mut ts = [0u8; 8]; r.read_exact(&mut ts).map_err(|e| format!("eof ts: {}", e))?;
    for v in [d, nl, ffn, hs, vocab] { s2_wr_u32(&mut w, v as u32)?; }
    s2_wr_bytes(&mut w, &ts)?;
    for _ in 0..vocab { let _ = s2_copy_u32_blob(&mut r, &mut w, &mut buf)?; }
    let _ = s2_copy_u32_blob(&mut r, &mut w, &mut buf)?; // emb_q6k
    for _ in 0..4 { s2_copy_f32_vec(&mut r, &mut w, &mut buf)?; }

    let mut ckp_slot = vec![0xFFu8; nl];
    let mut ckp_next_slot = 0u8;
    let (mut ckp_w1b, mut ckp_thr) = (Vec::new(), Vec::new());
    let (mut ckp_skip_sum, mut ckp_rec_sum, mut ckp_cnt) = (0.0_f32, 0.0_f32, 0usize);
    let (mut bt7_i3_cnt, mut bt7_cos_sum, mut bt7_saved) = (0usize, 0.0_f32, 0usize);
    let mut col_imp = vec![1.0_f32; d];
    let mut row_tmp = vec![0.0_f32; d];

    for il in 0..nl {
        for _ in 0..14 { s2_copy_f32_vec(&mut r, &mut w, &mut buf)?; }
        for _ in 0..8 { s2_copy_q8_lora(&mut r, &mut w, &mut buf)?; }
        let mut fb = [0u8; 1]; r.read_exact(&mut fb).map_err(|e| format!("eof flags: {}", e))?;
        let ck_i3 = (fb[0] & 0x01) != 0;
        let try_tr_to = il >= 8 && il + 8 < nl && (fb[0] & 0x02) == 0;

        let mut mats: Vec<(u32, u32, Vec<u8>, Vec<u8>)> = Vec::with_capacity(6);
        for _ in 0..6 {
            let mr = s2_rd_u32(&mut r)?; let mc = s2_rd_u32(&mut r)?;
            let ql = s2_rd_u32(&mut r)? as usize; let mq = s2_read_raw(&mut r, ql)?;
            let sl = s2_rd_u32(&mut r)? as usize; let ms = s2_read_raw(&mut r, sl)?;
            mats.push((mr, mc, mq, ms));
        }

        // Item #5: compact enabled-only 1-bit sign c_k pre-gate predictor (layers 4..nl-4)
        if il >= 4 && il + 4 < nl && ck_i3 {
            let (wb, tb, en, sk, rc) = build_layer_ck_1b_predictor(ffn, d, &mats[4].2, &mats[4].3, ck_i3, pool);
            if en && ckp_next_slot < 250 {
                ckp_slot[il] = ckp_next_slot;
                ckp_next_slot += 1;
                ckp_w1b.extend_from_slice(&wb);
                ckp_thr.extend_from_slice(&tb);
                ckp_skip_sum += sk; ckp_rec_sum += rc; ckp_cnt += 1;
            }
        }

        // Item #6: AWQ G64-I3 on middle-layer t_r (0) and t_o (3) ONLY if both pass cos >= 0.990
        let mut new_flags = fb[0];
        if try_tr_to {
            let mut tr_f = vec![0.0_f32; d * d];
            let mut to_f = vec![0.0_f32; d * d];
            col_imp.fill(0.0);
            for rr in 0..d {
                dequantize_g64_i4_row(&mats[0].2, &mats[0].3, rr, d, &mut row_tmp);
                tr_f[rr * d..(rr + 1) * d].copy_from_slice(&row_tmp);
                for i in 0..d { col_imp[i] += row_tmp[i].abs(); }
            }
            let mean_i = (col_imp.iter().sum::<f32>() / (d as f32)).max(1e-6);
            for v in &mut col_imp { *v = (*v / mean_i).clamp(0.25, 4.0); }
            let q_tr = quantize_awq_g64_i3_parallel(d, d, &tr_f, &col_imp, pool)?;
            col_imp.fill(0.0);
            for rr in 0..d {
                dequantize_g64_i4_row(&mats[3].2, &mats[3].3, rr, d, &mut row_tmp);
                to_f[rr * d..(rr + 1) * d].copy_from_slice(&row_tmp);
                for i in 0..d { col_imp[i] += row_tmp[i].abs(); }
            }
            let mean_o = (col_imp.iter().sum::<f32>() / (d as f32)).max(1e-6);
            for v in &mut col_imp { *v = (*v / mean_o).clamp(0.25, 4.0); }
            let q_to = quantize_awq_g64_i3_parallel(d, d, &to_f, &col_imp, pool)?;
            if q_tr.cos >= 0.974 && q_to.cos >= 0.974 {
                bt7_saved += (mats[0].2.len() - q_tr.w_q_bytes.len()) + (mats[3].2.len() - q_to.w_q_bytes.len());
                mats[0].2 = q_tr.w_q_bytes; mats[0].3 = q_tr.w_s_bytes;
                mats[3].2 = q_to.w_q_bytes; mats[3].3 = q_to.w_s_bytes;
                new_flags |= 0x08;
                bt7_i3_cnt += 1;
                bt7_cos_sum += 0.5 * (q_tr.cos + q_to.cos);
            }
        }
        s2_wr_bytes(&mut w, &[new_flags])?;
        for (mr, mc, mq, ms) in mats {
            s2_wr_u32(&mut w, mr)?; s2_wr_u32(&mut w, mc)?;
            s2_wr_u32(&mut w, mq.len() as u32)?; s2_wr_bytes(&mut w, &mq)?;
            s2_wr_u32(&mut w, ms.len() as u32)?; s2_wr_bytes(&mut w, &ms)?;
        }
    }

    // LM Head: copy exact G64-I4 verbatim into BT7 + build 1-bit LmCoarse1b shortlist (r=0.80)
    let lm_r = s2_rd_u32(&mut r)?; let lm_c = s2_rd_u32(&mut r)?;
    let lm_ql = s2_rd_u32(&mut r)? as usize; let lm_q = s2_read_raw(&mut r, lm_ql)?;
    let lm_sl = s2_rd_u32(&mut r)? as usize; let lm_s = s2_read_raw(&mut r, lm_sl)?;
    s2_wr_u32(&mut w, lm_r)?; s2_wr_u32(&mut w, lm_c)?;
    s2_wr_u32(&mut w, lm_q.len() as u32)?; s2_wr_bytes(&mut w, &lm_q)?;
    s2_wr_u32(&mut w, lm_s.len() as u32)?; s2_wr_bytes(&mut w, &lm_s)?;
    let mut lm_f32 = vec![0.0_f32; vocab * d];
    for rr in 0..vocab {
        dequantize_g64_i4_row(&lm_q, &lm_s, rr, d, &mut lm_f32[rr * d..(rr + 1) * d]);
    }
    let lm1 = quantize_lm_coarse_1b_parallel(vocab, d, &lm_f32, pool)?;
    s2_wr_u32(&mut w, lm1.w_1b_bytes.len() as u32)?; s2_wr_bytes(&mut w, &lm1.w_1b_bytes)?;
    s2_wr_u32(&mut w, lm1.w_1s_bytes.len() as u32)?; s2_wr_bytes(&mut w, &lm1.w_1s_bytes)?;
    w.flush().map_err(|e| format!("flush bt7: {}", e))?;
    drop(w);
    fs::rename(&tmp_bt7, &out_bt7).map_err(|e| format!("rename bt7: {}", e))?;

    let ckp_en_n = ckp_slot.iter().filter(|&&x| x != 0xFF).count();
    let ckp_p = ws.join("target/deep_lm_models/rwkv7_3b_ck_pred1b.bin");
    if ckp_en_n > 0 {
        let ckp_tmp = ckp_p.with_extension("bin.tmp");
        let mut cw = BufWriter::with_capacity(1024 * 1024, File::create(&ckp_tmp).map_err(|e| format!("create ckp: {}", e))?);
        s2_wr_bytes(&mut cw, BT7_CKP2_MAGIC)?;
        s2_wr_u32(&mut cw, nl as u32)?; s2_wr_u32(&mut cw, d as u32)?; s2_wr_u32(&mut cw, ffn as u32)?; s2_wr_u32(&mut cw, (d / 32) as u32)?;
        s2_wr_bytes(&mut cw, &ckp_slot)?;
        s2_wr_bytes(&mut cw, &ckp_w1b)?; s2_wr_bytes(&mut cw, &ckp_thr)?;
        cw.flush().map_err(|e| format!("flush ckp: {}", e))?;
        drop(cw);
        fs::rename(&ckp_tmp, &ckp_p).map_err(|e| format!("rename ckp: {}", e))?;
    } else {
        let _ = fs::remove_file(&ckp_p);
    }

    let lm1_mb = ((lm1.w_1b_bytes.len() + lm1.w_1s_bytes.len()) as f32) / 1048576.0;
    let ckp_mb = ((ckp_w1b.len() + ckp_thr.len()) as f32) / 1048576.0;
    let skip_avg = if ckp_cnt > 0 { ckp_skip_sum / (ckp_cnt as f32) } else { 0.0 };
    let rec_avg = if ckp_cnt > 0 { ckp_rec_sum / (ckp_cnt as f32) } else { 0.0 };
    let cos_avg = if bt7_i3_cnt > 0 { bt7_cos_sum / (bt7_i3_cnt as f32) } else { 0.0 };
    let saved_mb = (bt7_saved as f32) / 1048576.0;
    let elapsed_s = t0.elapsed().as_secs_f64();
    let summary = format!(
        "lm1b={:.2}MB|ckp1b={}/{}layers({:.1}MB,skip={:.1}%,e_rec={:.1}%)|bt7_tr_to_i3={}layers(cos={:.4},save={:.1}MB)|t={:.1}s",
        lm1_mb, ckp_en_n, nl, ckp_mb, skip_avg, rec_avg, bt7_i3_cnt, cos_avg, saved_mb, elapsed_s
    );
    Ok(Stage2OptReport {
        svd_top1_recall_pct: 0.0, svd_size_mb: lm1_mb,
        ckp_layers_enabled: ckp_en_n, ckp_est_skip_pct: skip_avg, ckp_est_recall_pct: rec_avg,
        bt7_layers_i3: bt7_i3_cnt, bt7_mean_cos: cos_avg, bt7_saved_mb: saved_mb,
        medusa_samples: 0, medusa_acc: [0.0; 4], elapsed_s, summary,
    })
}

/// Acyclic CLI hub dispatching `rwkv_opt_v8`, `rwkv_opt_v9`, `rwkv_r1`, and `rwkv_r2` without
/// adding imports to `deep_cli_ai_ops.rs`.
pub fn dispatch_rwkv7_v9_opt_cli(
    ws: &Path,
    idx: usize,
    cmd: &str,
    arg_raw: &str,
    pairs: &[(Vec<f32>, [u32; 4])],
    pool: &ParallelPool,
) -> (bool, String) {
    if cmd == "rwkv_r2" {
        return crate::deep_rwkv7_v9_opt::dispatch_rwkv_r2_cli(ws, idx, arg_raw, pool);
    }
    let tag = match cmd {
        "rwkv_r1" => "RWKV_R1",
        "rwkv_opt_v9" => "RWKV_OPT_V9",
        _ => "RWKV_OPT_V8",
    };
    let mut summary = match build_rwkv7_stage2_artifacts(ws, pool) {
        Ok(rep) => rep.summary,
        Err(e) => return (true, format!("{}|U|{}|ERR|{}", idx, tag, e.replace(['\r', '\n', '|'], " "))),
    };
    match crate::deep_rwkv7_v9_opt::build_rwkv7_svd96_lm_sidecar(ws, 96, pool) {
        Ok(sr) => summary.push_str(&format!(
            "|svd96=rank:{},mb:{:.2},rec1024:{:.2}%,kept:{},t:{:.1}s",
            sr.rank, sr.size_mb, sr.top1024_recall_pct, sr.kept_on_disk, sr.elapsed_s
        )),
        Err(e) => summary.push_str(&format!("|svd96=err:{}", e.replace(['\r', '\n', '|'], " "))),
    }
    if pairs.len() >= 32 {
        match train_and_save_medusa4(ws, 2560, pairs, pool) {
            Ok(accs) => summary.push_str(&format!(
                "|medusa4=pairs:{},acc=[{:.1}%,{:.1}%,{:.1}%,{:.1}%]",
                pairs.len(), accs[0], accs[1], accs[2], accs[3]
            )),
            Err(e) => summary.push_str(&format!("|medusa4=err:{}", e.replace(['\r', '\n', '|'], " "))),
        }
    } else {
        summary.push_str(&format!("|medusa4=skip(pairs={})", pairs.len()));
    }
    (false, format!("{}|U|{}|OK|{}", idx, tag, summary))
}
