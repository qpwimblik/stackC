//! Unified Process-Wide Internet Access Gateway (`<= 2 MB/s` = `2,000,000 B/s` = `16 Mbit/s`)
//! for all `sc_top_runs_deep_calc` work & AI subsystems (`sota_research`, `lm4_corpus`,
//! `sc_bot_chat`, `ai_router`, `alpha_evolve`, and all rolling work streams).
//!
//! Pure `std` + Win32 `winhttp.dll` (`fan_out = 0`, `cycles = 0`, zero `.unwrap()`):
//! - Global shared monotonic token-bucket rate limiter capped at `2.00 MB/s` (`16 Mbit/s`).
//! - Transport-only 8-second recheck backoff (`winhttp_http_*` never blocks access).
//! - 10-minute in-memory TTL cache + OpenAlex/Wikipedia fallback + per-work-stream sync.
//! - Atomic telemetry persistence (`target/deep_lm_vault/net_telemetry.txt`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const UNIFIED_NET_MAX_MB_PER_SEC: u64 = 2;
pub const UNIFIED_NET_MAX_BYTES_PER_SEC: u64 = 2_000_000; // 2.00 MB/s = 16 Mbit/s
pub const UNIFIED_NET_MAX_MBPS: u64 = 16;
pub const UNIFIED_NET_BURST_BYTES: f64 = 524_288.0; // 512 KiB burst cap
pub const UNIFIED_NET_OFFLINE_RECHECK_SECS: u64 = 8;
pub const UNIFIED_NET_HOST_429_BASE_SECS: u64 = 180;
pub const UNIFIED_NET_HOST_429_MAX_SECS: u64 = 1800;
pub const UNIFIED_NET_QUERY_CACHE_TTL_SECS: u64 = 600;
pub const UNIFIED_NET_QUERY_CACHE_MAX: usize = 32;
pub const UNIFIED_NET_TELEMETRY_REL: &str = "target/deep_lm_vault/net_telemetry.txt";
pub const WORK_WEB_CONTEXT_REL: &str = "target/deep_lm_vault/work_web_context.txt";

pub const WORK_WEB_CONTEXT_MAX_BYTES: usize = 16_384;

const WORK_WEB_DOMAINS: [(&str, &str, &str); 16] = [
    ("hf_conic", "hyperbolic conic ray casting bounding volume", "Conic_section"),
    ("ecstatica_engine", "AVX2 SIMD SDF raymarching physically based rendering", "Signed_distance_function"),
    ("sae_compression", "rANS asymmetric numeral systems entropy coding", "Asymmetric_numeral_systems"),
    ("sat_solver", "CDCL SAT solver conflict driven clause learning", "Conflict-driven_clause_learning"),
    ("bug_hunt", "Rust static analysis bug detection safe concurrency", "Static_program_analysis"),
    ("arch_audit", "software architecture modularity dependency cycles", "Modular_programming"),
    ("brains_8x16m", "AlphaZero self play neural network policy value", "AlphaZero"),
    ("coworkers_32b", "ternary quantized neural network continual plasticity", "Quantization_(signal_processing)"),
    ("eccentricity_creativity", "novelty search MAP-Elites quality diversity", "Evolutionary_algorithm"),
    ("opt_missions", "Pareto multi objective optimization scheduling", "Multi-objective_optimization"),
    ("alpha_evolve", "evolutionary code synthesis LLM program search", "Genetic_programming"),
    ("lm4_256m", "Fisher information partial model merging EWC", "Fisher_information"),
    ("rwkv7_goose", "RWKV generalized delta rule linear attention state", "Recurrent_neural_network"),
    ("bitnet_ternary", "BitNet 1.58-bit ternary weight quantization LLM", "Quantized_neural_network"),
    ("corpus_curation", "MinHash SimHash FineWeb-Edu deduplication curation", "MinHash"),
    ("analytic_splines", "T-spline NURBS analytic ray surface intersection", "T-spline"),
];

#[derive(Clone, Debug, Default)]
pub struct UnifiedNetSnapshot {
    pub enabled: bool,
    pub cap_mbps: u64,
    pub cap_bps: u64,
    pub offline_cooldown_secs: u64,
    pub total_requests: u64,
    pub ok_requests: u64,
    pub err_requests: u64,
    pub total_bytes: u64,
    pub started_ms: u64,
    pub last_rx_ms: u64,
    pub avg_bps: f64,
    pub recent_bps: f64,
    pub last_ok_ts: u64,
    pub last_caller: String,
    pub last_host: String,
    pub last_err: String,
}

#[derive(Clone, Debug)]
pub struct UnifiedWebSnippet {
    pub source: String,
    pub title: String,
    pub url: String,
}

#[derive(Clone, Debug)]
pub struct RichWebDoc {
    pub source: String,
    pub title: String,
    pub url: String,
    pub summary: String,
}

#[derive(Clone, Debug)]
struct CachedQueryEntry {
    key: String,
    stored_at: Instant,
    results: Vec<UnifiedWebSnippet>,
}

struct UnifiedNetState {
    enabled: bool,
    cap_mbps: u64,
    cap_bps: u64,
    tokens: f64,
    last_refill: Instant,
    offline_until: Option<Instant>,
    consecutive_transport_errs: u32,
    total_requests: u64,
    ok_requests: u64,
    err_requests: u64,
    total_bytes: u64,
    started_ms: u64,
    last_rx_ms: u64,
    avg_bps: f64,
    recent_bps: f64,
    rx_ring: Vec<(u64, u64)>,
    last_persist_ms: u64,
    last_ok_ts: u64,
    last_caller: String,
    last_host: String,
    last_err: String,
    workspace: Option<PathBuf>,
    last_file_mtime: Option<SystemTime>,
    query_cache: Vec<CachedQueryEntry>,
    host_429_until: BTreeMap<String, (Instant, u32)>,
}

impl UnifiedNetState {
    fn new() -> Self {
        Self {
            enabled: true,
            cap_mbps: UNIFIED_NET_MAX_MBPS,
            cap_bps: UNIFIED_NET_MAX_BYTES_PER_SEC,
            tokens: UNIFIED_NET_BURST_BYTES,
            last_refill: Instant::now(),
            offline_until: None,
            consecutive_transport_errs: 0,
            total_requests: 0,
            ok_requests: 0,
            err_requests: 0,
            total_bytes: 0,
            started_ms: 0,
            last_rx_ms: 0,
            avg_bps: 0.0,
            recent_bps: 0.0,
            rx_ring: Vec::new(),
            last_persist_ms: 0,
            last_ok_ts: 0,
            last_caller: String::new(),
            last_host: String::new(),
            last_err: String::new(),
            workspace: None,
            last_file_mtime: None,
            query_cache: Vec::new(),
            host_429_until: BTreeMap::new(),
        }
    }

    fn snapshot(&self, now: Instant) -> UnifiedNetSnapshot {
        let offline_cooldown_secs = self
            .offline_until
            .and_then(|u| u.checked_duration_since(now))
            .map(|d| d.as_secs())
            .unwrap_or(0);
        UnifiedNetSnapshot {
            enabled: self.enabled,
            cap_mbps: self.cap_mbps,
            cap_bps: self.cap_bps,
            offline_cooldown_secs,
            total_requests: self.total_requests,
            ok_requests: self.ok_requests,
            err_requests: self.err_requests,
            total_bytes: self.total_bytes,
            started_ms: self.started_ms,
            last_rx_ms: self.last_rx_ms,
            avg_bps: self.avg_bps,
            recent_bps: self.recent_bps,
            last_ok_ts: self.last_ok_ts,
            last_caller: self.last_caller.clone(),
            last_host: self.last_host.clone(),
            last_err: self.last_err.clone(),
        }
    }

    fn recompute_rates(&mut self, now_ms: u64) {
        self.rx_ring
            .retain(|(ts, _)| now_ms.saturating_sub(*ts) <= 10_000);
        if self.started_ms > 0 && self.total_bytes > 0 {
            let elapsed_s = (now_ms.saturating_sub(self.started_ms).max(400) as f64) / 1000.0;
            self.avg_bps = (self.total_bytes as f64) / elapsed_s;
        }
        if !self.rx_ring.is_empty() {
            let sum: u64 = self.rx_ring.iter().map(|(_, b)| *b).sum();
            let win_s =
                ((now_ms.saturating_sub(self.started_ms).max(400) as f64) / 1000.0).min(10.0);
            self.recent_bps = (sum as f64) / win_s;
        } else if self.last_rx_ms > 0 && now_ms.saturating_sub(self.last_rx_ms) > 10_000 {
            self.recent_bps = 0.0;
        }
    }

    fn refresh_telemetry_from_disk(&mut self, ws: &Path) {
        let path = telemetry_file_path(ws);
        let mtime = fs::metadata(&path).and_then(|m| m.modified()).ok();
        if mtime.is_some() && mtime == self.last_file_mtime {
            return;
        }
        if let Ok(txt) = fs::read_to_string(&path) {
            let mut snap = self.snapshot(Instant::now());
            parse_telemetry_into(txt.trim(), &mut snap);
            if snap.total_bytes > self.total_bytes
                || snap.total_requests > self.total_requests
                || snap.last_rx_ms > self.last_rx_ms
            {
                self.total_requests = snap.total_requests;
                self.ok_requests = snap.ok_requests;
                self.err_requests = snap.err_requests;
                self.total_bytes = snap.total_bytes;
                if snap.started_ms > 0 && (self.started_ms == 0 || snap.started_ms < self.started_ms)
                {
                    self.started_ms = snap.started_ms;
                }
                self.last_rx_ms = snap.last_rx_ms.max(self.last_rx_ms);
                self.avg_bps = snap.avg_bps;
                self.recent_bps = snap.recent_bps;
                self.last_ok_ts = snap.last_ok_ts;
                self.last_caller = snap.last_caller;
                self.last_host = snap.last_host;
                self.last_err = snap.last_err;
            }
            self.last_file_mtime = mtime;
        }
    }
}

fn unified_net_clock_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

static NET_STATE: OnceLock<Mutex<UnifiedNetState>> = OnceLock::new();

fn state_mutex() -> &'static Mutex<UnifiedNetState> {
    NET_STATE.get_or_init(|| Mutex::new(UnifiedNetState::new()))
}

fn sanitize_net_field(raw: &str, max_len: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_len));
    for ch in raw.chars() {
        if out.len() >= max_len {
            break;
        }
        match ch {
            '|' | '\r' | '\n' => out.push(' '),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out.trim().to_string()
}

fn telemetry_file_path(ws: &Path) -> PathBuf {
    ws.join(UNIFIED_NET_TELEMETRY_REL)
}

fn serialize_telemetry(st: &UnifiedNetState) -> String {
    format!(
        "UNet1|enabled={}|cap_mbps={}|cap_bps={}|req={}|ok={}|err={}|bytes={}|start_ms={}|last_rx_ms={}|avg_bps={:.2}|recent_bps={:.2}|last_ok={}|caller={}|host={}|last_err={}\n",
        st.enabled,
        st.cap_mbps,
        st.cap_bps,
        st.total_requests,
        st.ok_requests,
        st.err_requests,
        st.total_bytes,
        st.started_ms,
        st.last_rx_ms,
        st.avg_bps,
        st.recent_bps,
        st.last_ok_ts,
        sanitize_net_field(&st.last_caller, 24),
        sanitize_net_field(&st.last_host, 40),
        sanitize_net_field(&st.last_err, 64),
    )
}

fn parse_telemetry_into(line: &str, snap: &mut UnifiedNetSnapshot) {
    let Some(rest) = line.strip_prefix("UNet1|") else {
        return;
    };
    for kv in rest.split('|') {
        let Some((k, v)) = kv.split_once('=') else {
            continue;
        };
        match k {
            "enabled" => snap.enabled = v != "false" && v != "0",
            "cap_mbps" => {
                snap.cap_mbps = v
                    .parse()
                    .unwrap_or(UNIFIED_NET_MAX_MBPS)
                    .clamp(1, UNIFIED_NET_MAX_MBPS)
            }
            "cap_bps" => {
                snap.cap_bps = v
                    .parse()
                    .unwrap_or(UNIFIED_NET_MAX_BYTES_PER_SEC)
                    .min(UNIFIED_NET_MAX_BYTES_PER_SEC)
            }
            "req" => snap.total_requests = v.parse().unwrap_or(0),
            "ok" => snap.ok_requests = v.parse().unwrap_or(0),
            "err" => snap.err_requests = v.parse().unwrap_or(0),
            "bytes" => snap.total_bytes = v.parse().unwrap_or(0),
            "start_ms" => snap.started_ms = v.parse().unwrap_or(0),
            "last_rx_ms" => snap.last_rx_ms = v.parse().unwrap_or(0),
            "avg_bps" => snap.avg_bps = v.parse().unwrap_or(0.0),
            "recent_bps" => snap.recent_bps = v.parse().unwrap_or(0.0),
            "last_ok" => snap.last_ok_ts = v.parse().unwrap_or(0),
            "caller" => snap.last_caller = v.to_string(),
            "host" => snap.last_host = v.to_string(),
            "last_err" => snap.last_err = v.to_string(),
            _ => {}
        }
    }
}

fn write_vault_atomic(ws: &Path, rel: &str, tmp_prefix: &str, payload: &str) -> Option<SystemTime> {
    let path = ws.join(rel);
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = ws.join(format!(
        "target/deep_lm_vault/.{}_{}.tmp",
        tmp_prefix,
        std::process::id()
    ));
    if fs::write(&tmp, payload).is_ok() {
        if fs::rename(&tmp, &path).is_err() {
            let write_err = fs::write(&path, payload).is_err();
            let _ = fs::remove_file(&tmp);
            if write_err {
                return None;
            }
        }
        return fs::metadata(&path).and_then(|m| m.modified()).ok();
    }
    None
}

fn persist_telemetry_atomic(ws: &Path, st: &UnifiedNetState) -> Option<SystemTime> {
    let payload = serialize_telemetry(st);
    write_vault_atomic(ws, UNIFIED_NET_TELEMETRY_REL, "net_tel", &payload)
}

/// Pure token-bucket consumption step used by the global `10 Mbit/s` pacer and unit tests.
pub fn consume_tokens_wait_with(
    tokens: &mut f64,
    last_refill: &mut Instant,
    bytes: usize,
    now: Instant,
    cap_bps: u64,
) -> Duration {
    if cap_bps == 0 {
        return Duration::ZERO;
    }
    let dt = now.saturating_duration_since(*last_refill).as_secs_f64();
    *last_refill = now;
    let rate = cap_bps as f64;
    *tokens = (*tokens + dt * rate).min(UNIFIED_NET_BURST_BYTES);
    *tokens -= bytes as f64;
    if *tokens >= 0.0 {
        Duration::ZERO
    } else {
        Duration::from_secs_f64((-*tokens) / rate)
    }
}

fn pace_global_bandwidth(bytes: usize, local_cap_bps: u64) {
    if bytes == 0 {
        return;
    }
    let now_ms = unified_net_clock_ms();
    let (wait_dur, persist_job) = {
        let mut st = match state_mutex().lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let eff_bps = if local_cap_bps > 0 {
            local_cap_bps.min(st.cap_bps)
        } else {
            st.cap_bps
        };
        let s = &mut *st;
        if s.started_ms == 0 {
            s.started_ms = now_ms.saturating_sub(400);
        }
        s.total_bytes = s.total_bytes.saturating_add(bytes as u64);
        s.last_rx_ms = now_ms;
        s.rx_ring.push((now_ms, bytes as u64));
        s.recompute_rates(now_ms);
        let job = if now_ms.saturating_sub(s.last_persist_ms) >= 300 {
            if let Some(ref ws) = s.workspace {
                s.last_persist_ms = now_ms;
                Some((ws.clone(), serialize_telemetry(s)))
            } else {
                None
            }
        } else {
            None
        };
        let wait = consume_tokens_wait_with(
            &mut s.tokens,
            &mut s.last_refill,
            bytes,
            Instant::now(),
            eff_bps,
        );
        (wait, job)
    };
    if let Some((ws, payload)) = persist_job {
        if let Some(mt) = write_vault_atomic(&ws, UNIFIED_NET_TELEMETRY_REL, "net_tel", &payload) {
            if let Ok(mut st) = state_mutex().lock() {
                st.last_file_mtime = Some(mt);
            }
        }
    }
    if !wait_dur.is_zero() {
        std::thread::sleep(wait_dur);
    }
}

/// Registers the workspace path used to persist unified network telemetry.
pub fn set_unified_net_workspace(ws: &Path) {
    if ws.as_os_str().is_empty() {
        return;
    }
    let mut st = match state_mutex().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    st.workspace = Some(ws.to_path_buf());
    st.refresh_telemetry_from_disk(ws);
}

/// Enables or disables unified background network access cleanly.
pub fn set_unified_net_enabled(enabled: bool) {
    let mut st = match state_mutex().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    st.enabled = enabled;
}

/// Configures the global unified bandwidth ceiling in Mbit/s (clamped `1..=16`).
pub fn set_unified_net_cap_mbps(mbps: u64) {
    let clamped = mbps.clamp(1, UNIFIED_NET_MAX_MBPS);
    let mut st = match state_mutex().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    st.cap_mbps = clamped;
    st.cap_bps = clamped.saturating_mul(125_000).min(UNIFIED_NET_MAX_BYTES_PER_SEC);
}

/// Configures the global unified bandwidth ceiling in bytes/sec (clamped `64_000..=2_000_000`).
pub fn set_unified_net_cap_bytes_per_sec(bps: u64) {
    let clamped_bps = bps.clamp(64_000, UNIFIED_NET_MAX_BYTES_PER_SEC);
    let mut st = match state_mutex().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    st.cap_bps = clamped_bps;
    st.cap_mbps = (clamped_bps / 125_000).clamp(1, UNIFIED_NET_MAX_MBPS);
}

pub fn effective_net_cap_mbps() -> u64 {
    state_mutex()
        .lock()
        .map(|st| st.cap_mbps)
        .unwrap_or(UNIFIED_NET_MAX_MBPS)
}

pub fn effective_net_cap_bps() -> u64 {
    state_mutex()
        .lock()
        .map(|st| st.cap_bps)
        .unwrap_or(UNIFIED_NET_MAX_BYTES_PER_SEC)
}

#[cfg(windows)]
mod winhttp_ffi {
    use std::ffi::c_void;

    pub type HINTERNET = *mut c_void;
    pub const WINHTTP_ACCESS_TYPE_DEFAULT_PROXY: u32 = 0;
    pub const INTERNET_DEFAULT_HTTPS_PORT: u16 = 443;
    pub const WINHTTP_FLAG_SECURE: u32 = 0x0080_0000;
    pub const WINHTTP_QUERY_STATUS_CODE: u32 = 19;
    pub const WINHTTP_QUERY_FLAG_NUMBER: u32 = 0x2000_0000;

    #[link(name = "winhttp")]
    extern "system" {
        pub fn WinHttpOpen(
            pszAgentW: *const u16,
            dwAccessType: u32,
            pszProxyW: *const u16,
            pszProxyBypassW: *const u16,
            dwFlags: u32,
        ) -> HINTERNET;
        pub fn WinHttpSetTimeouts(
            hInternet: HINTERNET,
            nResolveTimeout: i32,
            nConnectTimeout: i32,
            nSendTimeout: i32,
            nReceiveTimeout: i32,
        ) -> i32;
        pub fn WinHttpConnect(
            hSession: HINTERNET,
            pswzServerName: *const u16,
            nServerPort: u16,
            dwReserved: u32,
        ) -> HINTERNET;
        pub fn WinHttpOpenRequest(
            hConnect: HINTERNET,
            pwszVerb: *const u16,
            pwszObjectName: *const u16,
            pwszVersion: *const u16,
            pwszReferrer: *const u16,
            ppwszAcceptTypes: *const *const u16,
            dwFlags: u32,
        ) -> HINTERNET;
        pub fn WinHttpSendRequest(
            hRequest: HINTERNET,
            lpszHeaders: *const u16,
            dwHeadersLength: u32,
            lpOptional: *mut c_void,
            dwOptionalLength: u32,
            dwTotalLength: u32,
            dwContext: usize,
        ) -> i32;
        pub fn WinHttpReceiveResponse(hRequest: HINTERNET, lpReserved: *mut c_void) -> i32;
        pub fn WinHttpQueryHeaders(
            hRequest: HINTERNET,
            dwInfoLevel: u32,
            pwszName: *const u16,
            lpBuffer: *mut c_void,
            lpdwBufferLength: *mut u32,
            lpdwIndex: *mut u32,
        ) -> i32;
        pub fn WinHttpQueryDataAvailable(
            hRequest: HINTERNET,
            lpdwNumberOfBytesAvailable: *mut u32,
        ) -> i32;
        pub fn WinHttpReadData(
            hRequest: HINTERNET,
            lpBuffer: *mut c_void,
            dwNumberOfBytesToRead: u32,
            lpdwNumberOfBytesRead: *mut u32,
        ) -> i32;
        pub fn WinHttpCloseHandle(hInternet: HINTERNET) -> i32;
    }

    pub fn to_wide(s: &str) -> Vec<u16> {
        let mut w: Vec<u16> = s.encode_utf16().collect();
        w.push(0);
        w
    }

    pub fn https_get_paced(
        host: &str,
        path: &str,
        max_bytes: usize,
        local_cap_bps: u64,
    ) -> Result<String, String> {
        let agent = to_wide("stackC-DeepCalc/1.0 (contact: stackc-research@users.noreply.github.com)");
        let whost = to_wide(host);
        let wverb = to_wide("GET");
        let wpath = to_wide(path);
        let waccept = to_wide("*/*");
        let accept_arr = [waccept.as_ptr(), std::ptr::null()];

        unsafe {
            let session = WinHttpOpen(
                agent.as_ptr(),
                WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                std::ptr::null(),
                std::ptr::null(),
                0,
            );
            if session.is_null() {
                return Err(format!("winhttp_open_err:{}", std::io::Error::last_os_error()));
            }
            let _ = WinHttpSetTimeouts(session, 4000, 5000, 5000, 8000);

            let connect = WinHttpConnect(session, whost.as_ptr(), INTERNET_DEFAULT_HTTPS_PORT, 0);
            if connect.is_null() {
                let err = format!("winhttp_connect_err:{}", std::io::Error::last_os_error());
                WinHttpCloseHandle(session);
                return Err(err);
            }

            let req = WinHttpOpenRequest(
                connect,
                wverb.as_ptr(),
                wpath.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                accept_arr.as_ptr(),
                WINHTTP_FLAG_SECURE,
            );
            if req.is_null() {
                let err = format!("winhttp_openreq_err:{}", std::io::Error::last_os_error());
                WinHttpCloseHandle(connect);
                WinHttpCloseHandle(session);
                return Err(err);
            }

            let mut status_code: u32 = 0;
            let mut status_len: u32 = std::mem::size_of::<u32>() as u32;
            let send_ok = WinHttpSendRequest(
                req,
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                0,
                0,
                0,
            ) != 0
                && WinHttpReceiveResponse(req, std::ptr::null_mut()) != 0;

            let result = if !send_ok {
                Err(format!("winhttp_net_err:{}", std::io::Error::last_os_error()))
            } else {
                let _ = WinHttpQueryHeaders(
                    req,
                    WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                    std::ptr::null(),
                    (&mut status_code as *mut u32).cast(),
                    &mut status_len,
                    std::ptr::null_mut(),
                );
                if status_code != 200 {
                    Err(format!("winhttp_http_{}", status_code))
                } else {
                    let mut body = Vec::with_capacity(16 * 1024);
                    while body.len() < max_bytes {
                        let mut avail: u32 = 0;
                        if WinHttpQueryDataAvailable(req, &mut avail) == 0 || avail == 0 {
                            break;
                        }
                        let to_read = (avail as usize).min(max_bytes - body.len()).min(16384);
                        if to_read == 0 {
                            break;
                        }
                        let mut chunk = vec![0u8; to_read];
                        let mut read_n: u32 = 0;
                        if WinHttpReadData(req, chunk.as_mut_ptr().cast(), to_read as u32, &mut read_n)
                            == 0
                            || read_n == 0
                        {
                            break;
                        }
                        let got = read_n as usize;
                        body.extend_from_slice(&chunk[..got]);
                        super::pace_global_bandwidth(got, local_cap_bps);
                    }
                    Ok(String::from_utf8_lossy(&body).into_owned())
                }
            };

            WinHttpCloseHandle(req);
            WinHttpCloseHandle(connect);
            WinHttpCloseHandle(session);
            result
        }
    }
}

#[cfg(not(windows))]
mod winhttp_ffi {
    pub fn https_get_paced(
        _host: &str,
        _path: &str,
        _max_bytes: usize,
        _local_cap_bps: u64,
    ) -> Result<String, String> {
        Err("winhttp_windows_only".to_string())
    }
}

fn is_transport_offline_error(err: &str) -> bool {
    err.starts_with("winhttp_net_err:") || err.starts_with("winhttp_connect_err:")
}

fn record_host_http_outcome(
    map: &mut BTreeMap<String, (Instant, u32)>,
    host: &str,
    ok: bool,
    err: &str,
    now: Instant,
) {
    let key = host.trim().to_ascii_lowercase();
    if key.is_empty() {
        return;
    }
    if ok {
        map.remove(&key);
    } else if matches!(
        err,
        "winhttp_http_429" | "winhttp_http_403" | "winhttp_http_401"
    ) {
        let prev = map.get(&key).map(|(_, s)| *s).unwrap_or(0);
        let strikes = prev.saturating_add(1).min(4);
        let wait_secs = UNIFIED_NET_HOST_429_BASE_SECS
            .checked_shl(strikes.saturating_sub(1))
            .unwrap_or(UNIFIED_NET_HOST_429_MAX_SECS)
            .min(UNIFIED_NET_HOST_429_MAX_SECS);
        map.insert(key, (now + Duration::from_secs(wait_secs), strikes));
    }
}

/// Returns `true` while `host` is in per-host HTTP 429 exponential cooldown.
pub fn is_host_rate_limited(host: &str) -> bool {
    let key = host.trim().to_ascii_lowercase();
    if key.is_empty() {
        return false;
    }
    let now = Instant::now();
    state_mutex()
        .lock()
        .map(|st| st.host_429_until.get(&key).is_some_and(|(until, _)| now < *until))
        .unwrap_or(false)
}

/// Shared HTTPS GET gateway enforcing the process-wide `<= 2 MB/s` (`16 Mbit/s`) cap.
pub fn unified_https_get(
    caller: &str,
    host: &str,
    path: &str,
    max_bytes: usize,
) -> Result<String, String> {
    unified_https_get_with_cap(caller, host, path, max_bytes, 0)
}

/// Shared HTTPS GET gateway bounded by both `max_bps` (if non-zero) and the global `2 MB/s` (`16 Mbit/s`) cap.
pub fn unified_https_get_with_cap(
    caller: &str,
    host: &str,
    path: &str,
    max_bytes: usize,
    max_bps: u64,
) -> Result<String, String> {
    let offline_env = std::env::var("STACKC_DEEP_OFFLINE_RESEARCH")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if offline_env {
        return Err("offline_env_policy".to_string());
    }

    let forced_caller = caller == "sc_bot_chat";
    let now = Instant::now();
    {
        let st = match state_mutex().lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if !st.enabled {
            return Err("unified_net_disabled".to_string());
        }
        if !forced_caller {
            if let Some(until) = st.offline_until {
                if now < until {
                    return Err("net_offline_cooldown".to_string());
                }
            }
            let host_key = host.trim().to_ascii_lowercase();
            if let Some((until, _)) = st.host_429_until.get(&host_key) {
                if now < *until {
                    return Err("host_429_cooldown".to_string());
                }
            }
        }
    }

    let res = winhttp_ffi::https_get_paced(host, path, max_bytes, max_bps);

    let mut st = match state_mutex().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    st.total_requests = st.total_requests.saturating_add(1);
    st.last_caller = caller.to_string();
    st.last_host = host.to_string();
    let outcome_now = Instant::now();
    match &res {
        Ok(_body) => {
            record_host_http_outcome(&mut st.host_429_until, host, true, "", outcome_now);
            let now_ms = unified_net_clock_ms();
            st.ok_requests = st.ok_requests.saturating_add(1);
            if st.started_ms == 0 {
                st.started_ms = now_ms.saturating_sub(400);
            }
            st.recompute_rates(now_ms);
            st.last_ok_ts = stackc::deep_io::now_secs();
            st.last_err.clear();
            st.consecutive_transport_errs = 0;
            st.offline_until = None;
        }
        Err(err) => {
            record_host_http_outcome(&mut st.host_429_until, host, false, err, outcome_now);
            st.err_requests = st.err_requests.saturating_add(1);
            st.last_err = sanitize_net_field(err, 64);
            if is_transport_offline_error(err) {
                st.consecutive_transport_errs = st.consecutive_transport_errs.saturating_add(1);
                if st.consecutive_transport_errs >= 2 {
                    st.offline_until =
                        Some(Instant::now() + Duration::from_secs(UNIFIED_NET_OFFLINE_RECHECK_SECS));
                }
            } else {
                st.consecutive_transport_errs = 0;
                st.offline_until = None;
            }
        }
    }
    if let Some(ws) = st.workspace.clone() {
        st.last_file_mtime = persist_telemetry_atomic(&ws, &st);
    }
    res
}

fn url_encode_compact(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' => out.push(b as char),
            b' ' => out.push_str("%20"),
            other => {
                use std::fmt::Write as _;
                let _ = write!(out, "%{:02X}", other);
            }
        }
    }
    out
}

fn extract_json_str_compact(slice: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\"", key);
    let idx = slice.find(&pat)?;
    let after = &slice[idx + pat.len()..];
    let colon = after.find(':')?;
    let val_area = after[colon + 1..].trim_start();
    if !val_area.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut esc = false;
    for ch in val_area[1..].chars() {
        if esc {
            match ch {
                'n' | 'r' | 't' => out.push(' '),
                other => out.push(other),
            }
            esc = false;
            continue;
        }
        if ch == '\\' {
            esc = true;
            continue;
        }
        if ch == '"' {
            return Some(out);
        }
        out.push(ch);
        if out.len() >= 180 {
            break;
        }
    }
    None
}

fn extract_titles_from_json(
    json: &str,
    title_key: &str,
    url_key: Option<&str>,
    source: &str,
    max_items: usize,
) -> Vec<UnifiedWebSnippet> {
    let needle = format!("\"{}\"", title_key);
    let mut out = Vec::new();
    let mut rest = json;
    while out.len() < max_items {
        let Some(pos) = rest.find(&needle) else {
            break;
        };
        let slice = &rest[pos..];
        let title = extract_json_str_compact(slice, title_key).unwrap_or_default();
        let url = match url_key {
            Some(uk) => extract_json_str_compact(slice, uk).unwrap_or_default(),
            None => format!("https://en.wikipedia.org/wiki/{}", title.replace(' ', "_")),
        };
        if title.len() >= 4 && !out.iter().any(|s: &UnifiedWebSnippet| s.title == title) {
            out.push(UnifiedWebSnippet {
                source: source.to_string(),
                title: sanitize_net_field(&title, 120),
                url: sanitize_net_field(&url, 120),
            });
        }
        rest = &rest[pos + needle.len()..];
    }
    out
}

fn strip_xml_html_tags(raw: &str, max_chars: usize) -> String {
    let mut plain = String::with_capacity(raw.len().min(max_chars.saturating_mul(2)));
    let mut in_tag = false;
    for ch in raw.chars() {
        if ch == '<' {
            in_tag = true;
            plain.push(' ');
            continue;
        }
        if ch == '>' {
            in_tag = false;
            continue;
        }
        if !in_tag {
            plain.push(ch);
        }
    }
    let decoded = plain
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"");
    let collapsed: String = decoded.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed.chars().take(max_chars).collect()
}

fn json_quoted_text(slice: &str, key: &str, max_chars: usize) -> Option<String> {
    let pat = format!("\"{}\"", key);
    let idx = slice.find(&pat)?;
    let after = &slice[idx + pat.len()..];
    let colon = after.find(':')?;
    let val_area = after[colon + 1..].trim_start();
    let val_start = if let Some(rest) = val_area.strip_prefix('[') {
        rest.trim_start()
    } else {
        val_area
    };
    if !val_start.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut esc = false;
    for ch in val_start[1..].chars() {
        if esc {
            match ch {
                'n' | 'r' | 't' => out.push(' '),
                other => out.push(other),
            }
            esc = false;
            continue;
        }
        if ch == '\\' {
            esc = true;
            continue;
        }
        if ch == '"' {
            return Some(sanitize_net_field(&out, max_chars));
        }
        out.push(ch);
        if out.len() >= max_chars {
            return Some(sanitize_net_field(&out, max_chars));
        }
    }
    None
}

/// Reconstructs plain-text abstract from an OpenAlex `abstract_inverted_index` JSON object.
pub fn reconstruct_openalex_abstract(json: &str) -> String {
    let Some(pos) = json.find("\"abstract_inverted_index\"") else {
        return String::new();
    };
    let tail = &json[pos..];
    let Some(brace) = tail.find('{') else {
        return String::new();
    };
    let body = &tail[brace + 1..];
    let mut words: Vec<(usize, String)> = Vec::new();
    let mut rest = body;
    let mut guard = 0usize;
    while guard < 512 {
        guard += 1;
        let trimmed = rest.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('}') {
            break;
        }
        let Some(q0) = trimmed.find('"') else {
            break;
        };
        let after_q = &trimmed[q0 + 1..];
        let Some(q1) = after_q.find('"') else {
            break;
        };
        let word = &after_q[..q1];
        let after_word = &after_q[q1 + 1..];
        let Some(br_open) = after_word.find('[') else {
            break;
        };
        let in_arr = &after_word[br_open + 1..];
        let Some(br_close) = in_arr.find(']') else {
            break;
        };
        for num_s in in_arr[..br_close].split(',') {
            if let Ok(idx) = num_s.trim().parse::<usize>() {
                if !word.is_empty() {
                    words.push((idx, word.to_string()));
                }
            }
        }
        rest = &in_arr[br_close + 1..];
        if let Some(comma_or_end) = rest.find([',', '}']) {
            if rest.as_bytes()[comma_or_end] == b'}' {
                break;
            }
            rest = &rest[comma_or_end + 1..];
        } else {
            break;
        }
    }
    words.sort_by_key(|(idx, _)| *idx);
    let mut out = String::new();
    for (i, (_, w)) in words.into_iter().take(120).enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&w);
    }
    sanitize_net_field(&out, 420)
}

pub fn parse_crossref_works(json: &str, max_items: usize) -> Vec<RichWebDoc> {
    let mut out = Vec::new();
    let mut rest = json;
    while out.len() < max_items {
        let Some(pos) = rest.find("\"DOI\"") else {
            break;
        };
        let block = &rest[pos..];
        let doi = json_quoted_text(block, "DOI", 96).unwrap_or_default();
        let next_doi = block[5..].find("\"DOI\"").map(|p| p + 5).unwrap_or(block.len());
        let item_slice = &block[..next_doi.min(block.len())];
        let title = json_quoted_text(item_slice, "title", 140).unwrap_or_default();
        let abs_raw = json_quoted_text(item_slice, "abstract", 380).unwrap_or_default();
        let summary = if abs_raw.is_empty() {
            title.clone()
        } else {
            strip_xml_html_tags(&abs_raw, 340)
        };
        if !title.is_empty() && !doi.is_empty() && !out.iter().any(|d: &RichWebDoc| d.title == title)
        {
            out.push(RichWebDoc {
                source: "Crossref".to_string(),
                title,
                url: format!("https://doi.org/{}", doi),
                summary,
            });
        }
        rest = &block[next_doi.min(block.len())..];
    }
    out
}

pub fn parse_arxiv_entries(xml: &str, max_items: usize) -> Vec<RichWebDoc> {
    fn tag_inner(block: &str, tag: &str, max_chars: usize) -> String {
        let open = format!("<{}", tag);
        let close = format!("</{}>", tag);
        let Some(s0) = block.find(&open) else {
            return String::new();
        };
        let Some(gt) = block[s0..].find('>') else {
            return String::new();
        };
        let start = s0 + gt + 1;
        let Some(end) = block[start..].find(&close) else {
            return String::new();
        };
        sanitize_net_field(
            &block[start..start + end]
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" "),
            max_chars,
        )
    }
    let mut out = Vec::new();
    let mut rest = xml;
    while out.len() < max_items {
        let Some(pos) = rest.find("<entry>") else {
            break;
        };
        let after = &rest[pos + 7..];
        let Some(end) = after.find("</entry>") else {
            break;
        };
        let entry = &after[..end];
        let title = tag_inner(entry, "title", 140);
        let summ = tag_inner(entry, "summary", 340);
        let id_url = tag_inner(entry, "id", 120);
        if !title.is_empty() {
            out.push(RichWebDoc {
                source: "arXiv".to_string(),
                title: title.clone(),
                url: if id_url.is_empty() {
                    "https://arxiv.org/".to_string()
                } else {
                    id_url
                },
                summary: if summ.is_empty() { title } else { summ },
            });
        }
        rest = &after[end + 8..];
    }
    out
}

pub fn parse_wiki_rest_summary(json: &str) -> Option<RichWebDoc> {
    let title = json_quoted_text(json, "title", 120)?;
    let extract = json_quoted_text(json, "extract", 360).unwrap_or_default();
    if title.is_empty() || extract.is_empty() {
        return None;
    }
    let url = json_quoted_text(json, "page", 140)
        .filter(|u| u.starts_with("http"))
        .unwrap_or_else(|| format!("https://en.wikipedia.org/wiki/{}", title.replace(' ', "_")));
    Some(RichWebDoc {
        source: "Wikipedia".to_string(),
        title,
        url,
        summary: extract,
    })
}

pub fn parse_oeis_json(json: &str, max_items: usize) -> Vec<RichWebDoc> {
    let mut out = Vec::new();
    let mut rest = json;
    while out.len() < max_items {
        let Some(pos) = rest.find("\"number\"") else {
            break;
        };
        let tail = &rest[pos + 8..];
        let Some(colon) = tail.find(':') else {
            break;
        };
        let num_str: String = tail[colon + 1..]
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        let block = &rest[pos..];
        let next_pos = block[8..].find("\"number\"").map(|p| p + 8).unwrap_or(block.len());
        let item = &block[..next_pos];
        let name = json_quoted_text(item, "name", 150).unwrap_or_default();
        let data = json_quoted_text(item, "data", 160).unwrap_or_default();
        if let Ok(n) = num_str.parse::<u64>() {
            if !name.is_empty() {
                let anum = format!("A{:06}", n);
                out.push(RichWebDoc {
                    source: "OEIS".to_string(),
                    title: format!("{} {}", anum, name),
                    url: format!("https://oeis.org/{}", anum),
                    summary: if data.is_empty() {
                        name
                    } else {
                        format!("{} | seq: {}", name, data)
                    },
                });
            }
        }
        rest = &block[next_pos..];
    }
    out
}

/// Fetches a concise OEIS integer sequence / combinatorial reference via `oeis.org/search?fmt=json`.
pub fn unified_fetch_oeis_snippet(caller: &str, query: &str) -> Option<RichWebDoc> {
    if is_host_rate_limited("oeis.org") || query.trim().len() < 3 {
        return None;
    }
    let path = format!("/search?q={}&fmt=json", url_encode_compact(query.trim()));
    let json = unified_https_get(caller, "oeis.org", &path, 64 * 1024).ok()?;
    parse_oeis_json(&json, 1).into_iter().next()
}

/// Fetches dense, zero-key SOTA research abstracts & encyclopedic extracts through the unified
/// `<= 2 MB/s` gateway (`Crossref Polite Pool`, `arXiv Atom API`, `Wikipedia REST summary`, optional `OpenAlex`).
pub fn unified_fetch_rich_knowledge(
    caller: &str,
    query: &str,
    wiki_slug: Option<&str>,
    max_items: usize,
) -> Vec<RichWebDoc> {
    let clean: String = query.split_whitespace().take(6).collect::<Vec<_>>().join(" ");
    if clean.len() < 3 || max_items == 0 {
        return Vec::new();
    }
    let enc = url_encode_compact(&clean);
    let mut docs: Vec<RichWebDoc> = Vec::new();

    if !is_host_rate_limited("api.crossref.org") {
        let cr_path = format!(
            "/works?query={}&rows={}&select=DOI,title,abstract&mailto=stackc-research@users.noreply.github.com",
            enc,
            max_items.clamp(1, 3)
        );
        if let Ok(js) = unified_https_get(caller, "api.crossref.org", &cr_path, 64 * 1024) {
            docs.extend(parse_crossref_works(&js, max_items));
        }
    }

    if docs.len() < max_items && !is_host_rate_limited("export.arxiv.org") {
        let ax_path = format!(
            "/api/query?search_query=all:{}&sortBy=relevance&max_results={}",
            enc,
            max_items.clamp(1, 3)
        );
        if let Ok(xml) = unified_https_get(caller, "export.arxiv.org", &ax_path, 64 * 1024) {
            for d in parse_arxiv_entries(&xml, max_items) {
                if !docs.iter().any(|x| x.title == d.title) && docs.len() < max_items {
                    docs.push(d);
                }
            }
        }
    }

    if let Some(slug) = wiki_slug.filter(|s| !s.is_empty()) {
        if docs.len() < max_items && !is_host_rate_limited("en.wikipedia.org") {
            let wk_path = format!("/api/rest_v1/page/summary/{}", url_encode_compact(slug));
            if let Ok(js) = unified_https_get(caller, "en.wikipedia.org", &wk_path, 48 * 1024) {
                if let Some(d) = parse_wiki_rest_summary(&js) {
                    if !docs.iter().any(|x| x.title == d.title) {
                        docs.push(d);
                    }
                }
            }
        }
    }

    if let Ok(oa_key) = std::env::var("STACKC_OPENALEX_API_KEY") {
        let oa_trim = oa_key.trim();
        if !oa_trim.is_empty() && docs.len() < max_items && !is_host_rate_limited("api.openalex.org") {
            let oa_path = format!(
                "/works?search={}&per-page=2&select=id,display_name,abstract_inverted_index&api_key={}",
                enc,
                url_encode_compact(oa_trim)
            );
            if let Ok(js) = unified_https_get(caller, "api.openalex.org", &oa_path, 64 * 1024) {
                let title = json_quoted_text(&js, "display_name", 130).unwrap_or_default();
                let url = json_quoted_text(&js, "id", 120).unwrap_or_default();
                let abs = reconstruct_openalex_abstract(&js);
                if !title.is_empty() {
                    docs.push(RichWebDoc {
                        source: "OpenAlex".to_string(),
                        title: title.clone(),
                        url,
                        summary: if abs.is_empty() { title } else { abs },
                    });
                }
            }
        }
    }

    docs.truncate(max_items);
    docs
}

/// Parses a MediaWiki `prop=extracts&explaintext=1` JSON payload into a dense `RichWebDoc`.
pub fn parse_wiki_full_extract_json(json: &str) -> Option<RichWebDoc> {
    let title = json_quoted_text(json, "title", 140)?;
    let extract = json_quoted_text(json, "extract", 3600).unwrap_or_default();
    if title.is_empty() || extract.len() < 120 {
        return None;
    }
    let slug = title.replace(' ', "_");
    Some(RichWebDoc {
        source: "WikipediaFull".to_string(),
        title,
        url: format!("https://en.wikipedia.org/wiki/{}", slug),
        summary: extract,
    })
}

/// Fetches a dense plain-text Wikipedia article extract (`<= 4 KiB`) through the unified `<= 2 MB/s` gateway.
pub fn unified_fetch_wikipedia_full_extract(caller: &str, slug: &str) -> Option<RichWebDoc> {
    let clean = slug.trim();
    if clean.len() < 2 || is_host_rate_limited("en.wikipedia.org") {
        return None;
    }
    let path = format!(
        "/w/api.php?action=query&prop=extracts&explaintext=1&exchars=4096&redirects=1&titles={}&format=json&utf8=1",
        url_encode_compact(clean)
    );
    let js = unified_https_get(caller, "en.wikipedia.org", &path, 64 * 1024).ok()?;
    parse_wiki_full_extract_json(&js)
}

/// Fetches dense coding, systems, web, and codebase-research knowledge through the unified `<= 2 MB/s`
/// gateway (`WikipediaFull` -> `Crossref` + `arXiv` + `Wikipedia` summary -> fallback Wikipedia search).
pub fn unified_fetch_coding_knowledge(
    caller: &str,
    query: &str,
    wiki_slug: Option<&str>,
    max_items: usize,
) -> Vec<RichWebDoc> {
    let clean: String = query.split_whitespace().take(6).collect::<Vec<_>>().join(" ");
    if clean.len() < 3 || max_items == 0 {
        return Vec::new();
    }
    let mut docs: Vec<RichWebDoc> = Vec::new();
    if let Some(slug) = wiki_slug.filter(|s| !s.is_empty()) {
        if let Some(full_doc) = unified_fetch_wikipedia_full_extract(caller, slug) {
            docs.push(full_doc);
        }
    }
    if docs.len() < max_items {
        let rich = unified_fetch_rich_knowledge(caller, &clean, wiki_slug, max_items);
        for d in rich {
            if !docs
                .iter()
                .any(|x| x.title.eq_ignore_ascii_case(&d.title))
                && docs.len() < max_items
            {
                docs.push(d);
            }
        }
    }
    if docs.len() < max_items && !is_host_rate_limited("en.wikipedia.org") {
        let sr_path = format!(
            "/w/api.php?action=query&list=search&srsearch={}&srlimit=2&format=json&utf8=1",
            url_encode_compact(&clean)
        );
        if let Ok(js) = unified_https_get(caller, "en.wikipedia.org", &sr_path, 48 * 1024) {
            if let Some(top) = extract_titles_from_json(&js, "title", None, "Wikipedia", 1)
                .into_iter()
                .next()
            {
                let slug = top.title.replace(' ', "_");
                if let Some(full_doc) = unified_fetch_wikipedia_full_extract(caller, &slug) {
                    if !docs
                        .iter()
                        .any(|x| x.title.eq_ignore_ascii_case(&full_doc.title))
                    {
                        docs.push(full_doc);
                    }
                }
            }
        }
    }
    docs.truncate(max_items);
    docs
}

/// Fetches up to `max_items` public knowledge titles for `query` through the unified `<= 2 MB/s`
/// gateway (`Crossref Polite Pool` -> `Wikipedia` -> `arXiv` -> keyed `OpenAlex`), backed by a 10-minute TTL cache.
pub fn unified_search_public_knowledge(
    caller: &str,
    query: &str,
    max_items: usize,
) -> Vec<UnifiedWebSnippet> {
    let clean: String = query.split_whitespace().take(6).collect::<Vec<_>>().join(" ");
    if clean.len() < 3 || max_items == 0 {
        return Vec::new();
    }
    let key = clean.to_ascii_lowercase();
    let now = Instant::now();
    {
        let mut st = match state_mutex().lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        st.query_cache.retain(|e| {
            now.saturating_duration_since(e.stored_at).as_secs() < UNIFIED_NET_QUERY_CACHE_TTL_SECS
        });
        if let Some(hit) = st.query_cache.iter().find(|e| e.key == key) {
            return hit.results.iter().take(max_items).cloned().collect();
        }
    }

    let enc = url_encode_compact(&clean);
    let n_req = max_items.clamp(1, 4);
    let mut results: Vec<UnifiedWebSnippet> = unified_fetch_rich_knowledge(caller, &clean, None, n_req)
        .into_iter()
        .map(|d| UnifiedWebSnippet {
            source: d.source,
            title: d.title,
            url: d.url,
        })
        .collect();

    if results.is_empty() && !is_host_rate_limited("en.wikipedia.org") {
        let wiki_path = format!(
            "/w/api.php?action=query&list=search&srsearch={}&srlimit={}&format=json&utf8=1",
            enc, n_req
        );
        if let Ok(js) = unified_https_get(caller, "en.wikipedia.org", &wiki_path, 48 * 1024) {
            results = extract_titles_from_json(&js, "title", None, "Wikipedia", max_items);
        }
    }

    let mut st = match state_mutex().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if st.query_cache.len() >= UNIFIED_NET_QUERY_CACHE_MAX {
        st.query_cache.remove(0);
    }
    st.query_cache.push(CachedQueryEntry {
        key,
        stored_at: Instant::now(),
        results: results.clone(),
    });
    results
}

/// Refreshes one rotating rolling-work web context entry per cycle into
/// `target/deep_lm_vault/work_web_context.txt` (`<= 16 KiB`) whenever internet is online.
pub fn sync_work_stream_web_brief(ws: &Path, cycle_id: usize) -> Option<String> {
    if cfg!(test) || ws.as_os_str().is_empty() {
        return None;
    }
    let (domain, query, wiki_slug) = WORK_WEB_DOMAINS[cycle_id % WORK_WEB_DOMAINS.len()];
    let docs = unified_fetch_rich_knowledge(domain, query, Some(wiki_slug), 2);
    if docs.is_empty() {
        return None;
    }
    let summary = docs
        .iter()
        .map(|d| {
            let short_sum: String = d.summary.chars().take(120).collect();
            format!("[{}] {} — {} ({})", d.source, d.title, short_sum, d.url)
        })
        .collect::<Vec<_>>()
        .join("; ");
    let summary_clean = sanitize_net_field(&summary, 360);
    let path = ws.join(WORK_WEB_CONTEXT_REL);
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    if let Ok(existing) = fs::read_to_string(&path) {
        for line in existing.lines() {
            if let Some(rest) = line.strip_prefix("WORKWEB1|") {
                let dom = rest
                    .split('|')
                    .find_map(|p| p.strip_prefix("domain="))
                    .unwrap_or("");
                if !dom.is_empty() {
                    map.insert(dom.to_string(), line.to_string());
                }
            }
        }
    }
    let entry = format!(
        "WORKWEB1|domain={}|ts={}|summary={}",
        domain,
        stackc::deep_io::now_secs(),
        summary_clean
    );
    map.insert(domain.to_string(), entry);
    let mut payload = String::from("# sc_top_runs Unified All-Work Web Knowledge Cache (<= 2 MB/s)\n");
    for line in map.values() {
        if payload.len() + line.len() + 2 <= WORK_WEB_CONTEXT_MAX_BYTES {
            payload.push_str(line);
            payload.push('\n');
        }
    }
    let _ = write_vault_atomic(ws, WORK_WEB_CONTEXT_REL, "work_web", &payload);
    Some(summary_clean)
}

/// Reads the cached web knowledge summary line matching `focus_hint` (if any).
pub fn read_work_stream_web_brief(ws: &Path, focus_hint: &str) -> Option<String> {
    let txt = fs::read_to_string(ws.join(WORK_WEB_CONTEXT_REL)).ok()?;
    let hint = focus_hint.trim().to_ascii_lowercase();
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("WORKWEB1|") {
            let dom = rest
                .split('|')
                .find_map(|p| p.strip_prefix("domain="))
                .unwrap_or("")
                .to_ascii_lowercase();
            let sum = rest
                .split('|')
                .find_map(|p| p.strip_prefix("summary="))
                .unwrap_or("");
            if !sum.is_empty() && (hint.is_empty() || dom.contains(&hint) || hint.contains(&dom)) {
                return Some(sum.to_string());
            }
        }
    }
    None
}

/// Returns a lock-free/mtime-gated snapshot of unified network usage and cap state.
pub fn snapshot_unified_net(ws: &Path) -> UnifiedNetSnapshot {
    let mut st = match state_mutex().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if !ws.as_os_str().is_empty() {
        st.workspace = Some(ws.to_path_buf());
        st.refresh_telemetry_from_disk(ws);
    }
    st.recompute_rates(unified_net_clock_ms());
    st.snapshot(Instant::now())
}

pub fn format_data_rate(bps: f64) -> String {
    if !bps.is_finite() || bps <= 0.0 {
        "0 B/s".to_string()
    } else if bps >= 1_000_000.0 {
        format!("{:.2} MB/s", bps / 1_000_000.0)
    } else if bps >= 1_000.0 {
        format!("{:.1} KB/s", bps / 1_000.0)
    } else {
        format!("{:.0} B/s", bps)
    }
}

pub fn format_data_subline(s: &UnifiedNetSnapshot) -> String {
    let now_s = format_data_rate(s.recent_bps);
    if s.total_bytes >= 1_048_576 {
        format!(
            "now {} | {:.2} MB",
            now_s,
            (s.total_bytes as f64) / 1_048_576.0
        )
    } else {
        format!(
            "now {} | {:.1} KB",
            now_s,
            (s.total_bytes as f64) / 1024.0
        )
    }
}

pub fn format_unified_net_compact(s: &UnifiedNetSnapshot) -> String {
    let mode = if !s.enabled {
        "DISABLED"
    } else if s.offline_cooldown_secs > 0 {
        "OFFLINE_RECHECK"
    } else {
        "UNIFIED_ALWAYS_ONLINE"
    };
    format!(
        "cap={:.2}MB/s({}Mbps)|mode={}|avg={}|now={}|req={}(ok={},err={})|kb={:.1}|cool={}s|caller={}",
        (s.cap_bps as f64) / 1_000_000.0,
        s.cap_mbps,
        mode,
        format_data_rate(s.avg_bps),
        format_data_rate(s.recent_bps),
        s.total_requests,
        s.ok_requests,
        s.err_requests,
        (s.total_bytes as f64) / 1024.0,
        s.offline_cooldown_secs,
        if s.last_caller.is_empty() { "ready" } else { &s.last_caller }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_net_cap_is_2mb_per_sec_exact() {
        assert_eq!(UNIFIED_NET_MAX_MB_PER_SEC, 2);
        assert_eq!(UNIFIED_NET_MAX_BYTES_PER_SEC, 2_000_000);
        assert_eq!(UNIFIED_NET_MAX_MBPS, 16);
        set_unified_net_cap_bytes_per_sec(10_000_000);
        assert_eq!(effective_net_cap_bps(), 2_000_000);
        assert_eq!(effective_net_cap_mbps(), 16);
    }

    #[test]
    fn token_bucket_enforces_2mb_per_sec_ceiling() {
        let t0 = Instant::now();
        let mut last = t0;
        let mut tokens = UNIFIED_NET_BURST_BYTES;
        // First 512 KiB consumes the burst allowance with zero wait.
        let w1 = consume_tokens_wait_with(&mut tokens, &mut last, 524_288, t0, 2_000_000);
        assert_eq!(w1, Duration::ZERO);
        // Next 2,000,000 B (2 MB) immediately must wait ~1.0 second.
        let w2 = consume_tokens_wait_with(&mut tokens, &mut last, 2_000_000, t0, 2_000_000);
        assert!((w2.as_secs_f64() - 1.0).abs() < 1e-6, "wait={:?}", w2);
        let t1 = t0 + Duration::from_secs(1);
        let w3 = consume_tokens_wait_with(&mut tokens, &mut last, 0, t1, 2_000_000);
        assert_eq!(w3, Duration::ZERO);
        assert!((tokens - 0.0).abs() < 1e-3);
    }

    #[test]
    fn http_status_err_does_not_trip_offline_breaker() {
        assert!(!is_transport_offline_error("winhttp_http_429"));
        assert!(!is_transport_offline_error("winhttp_http_404"));
        assert!(is_transport_offline_error("winhttp_net_err:12007"));
        assert!(is_transport_offline_error("winhttp_connect_err:12029"));
    }

    #[test]
    fn live_data_rate_average_and_formatter_exact() {
        let mut st = UnifiedNetState::new();
        st.started_ms = 1_000;
        st.total_bytes = 250_000;
        st.last_rx_ms = 3_000;
        st.rx_ring.push((2_500, 100_000));
        st.rx_ring.push((3_000, 150_000));
        st.recompute_rates(3_000);
        assert!((st.avg_bps - 125_000.0).abs() < 1e-6);
        assert!((st.recent_bps - 125_000.0).abs() < 1e-6);
        assert_eq!(format_data_rate(125_000.0), "125.0 KB/s");
        assert_eq!(format_data_rate(1_750_000.0), "1.75 MB/s");
    }

    #[test]
    fn unified_net_telemetry_roundtrip() {
        let tmp_ws = std::env::temp_dir().join(format!("stackc_net_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_ws);
        let mut st = UnifiedNetState::new();
        st.total_requests = 12;
        st.ok_requests = 10;
        st.err_requests = 2;
        st.total_bytes = 512_000;
        st.last_ok_ts = 1_796_600_000;
        st.last_caller = "lm4_corpus".into();
        st.last_host = "export.arxiv.org".into();
        let _ = persist_telemetry_atomic(&tmp_ws, &st);

        let mut loaded = UnifiedNetState::new();
        loaded.refresh_telemetry_from_disk(&tmp_ws);
        assert_eq!(loaded.total_requests, 12);
        assert_eq!(loaded.ok_requests, 10);
        assert_eq!(loaded.total_bytes, 512_000);
        assert_eq!(loaded.last_caller, "lm4_corpus");
        let _ = fs::remove_dir_all(&tmp_ws);
    }

    #[test]
    fn host_429_backoff_isolates_host_without_global_offline() {
        let mut map = BTreeMap::new();
        let t0 = Instant::now();
        record_host_http_outcome(&mut map, "api.openalex.org", false, "winhttp_http_429", t0);
        let (until1, s1) = map["api.openalex.org"];
        assert_eq!(s1, 1);
        assert_eq!(until1.duration_since(t0).as_secs(), UNIFIED_NET_HOST_429_BASE_SECS);
        assert!(!map.contains_key("en.wikipedia.org"));

        record_host_http_outcome(&mut map, "api.openalex.org", false, "winhttp_http_429", t0);
        let (until2, s2) = map["api.openalex.org"];
        assert_eq!(s2, 2);
        assert_eq!(until2.duration_since(t0).as_secs(), UNIFIED_NET_HOST_429_BASE_SECS * 2);

        record_host_http_outcome(&mut map, "api.openalex.org", true, "", t0);
        assert!(!map.contains_key("api.openalex.org"));
    }

    #[test]
    fn crossref_and_wiki_summary_parsers_extract_clean_text() {
        let cr = r#"{"message":{"items":[{"DOI":"10.1145/1234","title":["Analytic T-Spline Ray Casting"],"abstract":"<jats:p>Fast <b>Newton</b> convergence for spline patches.</jats:p>"}]}}"#;
        let parsed = parse_crossref_works(cr, 3);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].title, "Analytic T-Spline Ray Casting");
        assert_eq!(parsed[0].url, "https://doi.org/10.1145/1234");
        assert!(parsed[0].summary.contains("Fast Newton convergence"));

        let wk = r#"{"title":"MinHash","extract":"MinHash is a locality sensitive hashing technique for estimating set similarity.","content_urls":{"desktop":{"page":"https://en.wikipedia.org/wiki/MinHash"}}}"#;
        let wdoc = parse_wiki_rest_summary(wk).expect("wiki summary");
        assert_eq!(wdoc.title, "MinHash");
        assert!(wdoc.summary.contains("locality sensitive hashing"));
    }

    #[test]
    fn openalex_inverted_index_reconstructs_abstract_in_order() {
        let js = r#"{"display_name":"RWKV-7 Goose","abstract_inverted_index":{"state":[2],"generalized":[0],"delta":[1],"rule":[3]}}"#;
        assert_eq!(reconstruct_openalex_abstract(js), "generalized delta state rule");
    }

    #[test]
    fn host_403_and_429_cooldown_isolates_host() {
        let mut map = BTreeMap::new();
        let t0 = Instant::now();
        record_host_http_outcome(&mut map, "api.openalex.org", false, "winhttp_http_403", t0);
        assert!(map.contains_key("api.openalex.org"));
        assert!(!map.contains_key("api.crossref.org"));
    }

    #[test]
    fn wiki_full_extract_parser_reads_dense_technical_text() {
        let js = r#"{"batchcomplete":"","query":{"pages":{"42":{"pageid":42,"title":"Rust (programming language)","extract":"Rust is a general-purpose systems programming language emphasizing performance, type safety, and concurrency. Rust enforces memory safety without garbage collection via its borrow checker and ownership model across threads."}}}}"#;
        let doc = parse_wiki_full_extract_json(js).expect("wiki full extract");
        assert_eq!(doc.source, "WikipediaFull");
        assert_eq!(doc.title, "Rust (programming language)");
        assert!(doc.url.contains("Rust_(programming_language)"));
        assert!(doc.summary.contains("borrow checker"));
        assert!(parse_wiki_full_extract_json(r#"{"title":"Tiny","extract":"short"}"#).is_none());
    }
}
