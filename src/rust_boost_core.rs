//! RustBoost v2.0.0 — Portable Rust Compile-Speed, Hybrid Topology, Dynamic LLD Proxy,
//! E-Graph Superoptimizer & Diagnostics Core.
//!
//! Zero external crates, zero hardcoded user paths, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! Module `fan_out = 4`: `crate::deep_egraph`, `crate::deep_egraph_opt`, `crate::deep_hw`,
//! `crate::hyperwin_math_compiler_opt`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::deep_egraph::{eg_parse_expr, egraph_saturate_and_extract, EgCostModel};
use crate::deep_egraph_opt::eg_verify_certified;
use crate::deep_hw::{detect_cpu_topology, CpuTopologyInfo};
use crate::hyperwin_math_compiler_opt::{
    detect_host_cpu_isa_caps, run_extreme_math_bench, ExtremeMathBench, HostCpuIsaCaps,
};

pub const RUST_BOOST_VERSION: &str = "2.1.0";
const MANAGED_BEGIN: &str = "# >>> rust_boost managed >>>";
const MANAGED_END: &str = "# <<< rust_boost managed <<<";
const MANAGED_TAG: &str = "# rust_boost managed";

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Clone, Debug, Default)]
pub struct RustBoostAudit {
    pub rustc_version: String,
    pub rustc_present: bool,
    pub host_triple: String,
    pub sysroot: String,
    pub rust_lld_available: bool,
    pub rust_lld_path: String,
    pub llvm_profdata_available: bool,
    pub llvm_profdata_path: String,
    pub llvm_objdump_available: bool,
    pub llvm_objdump_path: String,
    pub sccache_available: bool,
    pub nextest_available: bool,
    pub isa: HostCpuIsaCaps,
    pub avx512: bool,
    pub isa_tier: String,
    pub topology: CpuTopologyInfo,
    pub logical_cpus: usize,
    pub total_ram_gb: usize,
    pub recommended_jobs: usize,
    pub cargo_config_path: String,
    pub cargo_config_exists: bool,
    pub rust_boost_active: bool,
    pub defender_excluded: bool,
}

#[derive(Clone, Debug)]
pub struct RustBoostApplyOpts {
    pub use_lld: bool,
    pub native_cpu: bool,
    pub x86_64_v3: bool,
    pub x86_64_v4: bool,
    pub jobs: Option<usize>,
    pub quiet: bool,
}

impl Default for RustBoostApplyOpts {
    fn default() -> Self {
        Self {
            use_lld: true,
            native_cpu: false,
            x86_64_v3: false,
            x86_64_v4: false,
            jobs: None,
            quiet: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct RustBoostApplyReport {
    pub config_path: String,
    pub host_triple: String,
    pub backup_created: bool,
    pub backup_path: String,
    pub lld_requested: bool,
    pub lld_verified: bool,
    pub lld_mode: String,
    pub smoke_link_ms: u128,
    pub jobs_applied: usize,
    pub target_cpu_mode: String,
    pub fallback_note: String,
}

#[derive(Clone, Debug, Default)]
pub struct RustBoostEgraphResult {
    pub cost_model: String,
    pub orig_expr: String,
    pub opt_expr: String,
    pub cost_before: u32,
    pub cost_after: u32,
    pub saved_pct: f32,
    pub eclasses: usize,
    pub enodes: usize,
    pub equiv_space_log2: f64,
    pub iters: usize,
    pub cert_method: String,
    pub cert_ok: bool,
}

/// Computes a safe parallel Cargo build job count from logical CPUs and physical RAM (GiB).
pub fn recommended_jobs_for_host(logical_cpus: usize, total_ram_gb: usize) -> usize {
    let cpus = logical_cpus.max(1);
    let ram_cap = if total_ram_gb > 0 {
        (total_ram_gb / 2).max(2)
    } else {
        cpus
    };
    ram_cap.min(cpus).clamp(2, 16)
}

pub fn default_cargo_config_path() -> PathBuf {
    if let Ok(cargo_home) = std::env::var("CARGO_HOME") {
        if !cargo_home.trim().is_empty() {
            return PathBuf::from(cargo_home).join("config.toml");
        }
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        if !profile.trim().is_empty() {
            return PathBuf::from(profile).join(".cargo").join("config.toml");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".cargo").join("config.toml");
        }
    }
    PathBuf::from(".cargo").join("config.toml")
}

pub fn default_rust_boost_data_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            return PathBuf::from(local).join("RustBoost");
        }
    }
    std::env::temp_dir().join("RustBoost")
}

pub(crate) use crate::deep_hw::run_quiet_stdout;
use crate::deep_hw::read_defender_exclusions_lower;

pub fn active_rustc_bin() -> String {
    std::env::var("RUSTC")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "rustc".to_string())
}

pub fn parse_host_triple_from_vv(vv: &str) -> Option<String> {
    vv.lines().find_map(|line| {
        line.trim()
            .strip_prefix("host:")
            .map(|h| h.trim().to_string())
            .filter(|h| !h.is_empty())
    })
}

pub fn active_rustc_sysroot_and_host() -> (String, String) {
    let rustc = active_rustc_bin();
    let sysroot = run_quiet_stdout(&rustc, &["--print", "sysroot"]).unwrap_or_default();
    let vv = run_quiet_stdout(&rustc, &["-vV"]).unwrap_or_default();
    let host = parse_host_triple_from_vv(&vv)
        .unwrap_or_else(|| "x86_64-pc-windows-msvc".to_string());
    (sysroot, host)
}

fn strip_verbatim_prefix(p: &Path) -> String {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        s.to_string()
    }
}

fn find_exe_on_path(name: &str) -> Option<PathBuf> {
    let path_os = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_os) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn resolve_lld_from_path_toolchains() -> Option<(PathBuf, String)> {
    let path_os = std::env::var_os("PATH")?;
    let triples = [
        "x86_64-pc-windows-msvc",
        "x86_64-pc-windows-gnu",
        "aarch64-pc-windows-msvc",
    ];
    for dir in std::env::split_paths(&path_os) {
        let is_bin = dir
            .file_name()
            .map(|n| n.to_string_lossy().eq_ignore_ascii_case("bin"))
            .unwrap_or(false);
        if !is_bin {
            continue;
        }
        let Some(parent) = dir.parent() else {
            continue;
        };
        let rustlib = parent.join("lib").join("rustlib");
        if !rustlib.is_dir() {
            continue;
        }
        for triple in triples {
            let cand = rustlib.join(triple).join("bin").join("rust-lld.exe");
            if cand.is_file() {
                return Some((cand, triple.to_string()));
            }
        }
    }
    None
}

/// Dynamically resolves the active toolchain's `rust-lld.exe` (or `lld-link.exe` on `PATH`).
pub fn resolve_active_rust_lld() -> Option<(PathBuf, String)> {
    if let Some(hit) = resolve_lld_from_path_toolchains() {
        return Some(hit);
    }
    let (sysroot, host) = active_rustc_sysroot_and_host();
    if !sysroot.is_empty() {
        let mut candidates = vec![host.clone()];
        for alt in [
            "x86_64-pc-windows-msvc",
            "x86_64-pc-windows-gnu",
            "aarch64-pc-windows-msvc",
        ] {
            if alt != host {
                candidates.push(alt.to_string());
            }
        }
        for triple in candidates {
            let p = PathBuf::from(&sysroot)
                .join("lib")
                .join("rustlib")
                .join(&triple)
                .join("bin")
                .join("rust-lld.exe");
            if p.is_file() {
                return Some((p, triple));
            }
        }
    }
    if let Some(p) = find_exe_on_path("lld-link.exe") {
        return Some((p, host));
    }
    let llvm_def = PathBuf::from(r"C:\Program Files\LLVM\bin\lld-link.exe");
    if llvm_def.is_file() {
        return Some((llvm_def, host));
    }
    None
}

fn is_known_cli_arg(arg: &str) -> bool {
    matches!(
        arg,
        "audit"
            | "doctor"
            | "project-init"
            | "apply"
            | "restore"
            | "bench"
            | "egraph"
            | "opt-rs"
            | "prewarm"
            | "measure"
            | "export-crate"
            | "pgo"
            | "defender-script"
            | "help"
            | "-h"
            | "--help"
            | "-V"
            | "--version"
            | "--from-installer"
            | "--pause"
            | "--config"
            | "--jobs"
            | "--cost"
            | "--budget-mb"
    ) || arg.starts_with("--config=")
        || arg.starts_with("--jobs=")
        || arg.starts_with("--cost=")
        || arg.starts_with("--budget-mb=")
}

fn looks_like_linker_arg(first: &str) -> bool {
    if first == "--lld-proxy" || first == "-flavor" || first == "-o" {
        return true;
    }
    if first.starts_with('@')
        || (first.starts_with('/') && first.len() > 1)
        || first.starts_with("-Wl,")
        || first.starts_with("-L")
        || first.starts_with("-l")
        || first.starts_with("-m")
        || first.starts_with("--rsp-quoting=")
        || first == "--gc-sections"
        || first.starts_with("--entry")
    {
        return true;
    }
    let low = first.to_ascii_lowercase();
    [".o", ".obj", ".lib", ".a", ".rlib", ".def", ".res"]
        .iter()
        .any(|ext| low.ends_with(ext))
}

/// Returns true when `rust_boost` is being invoked as a dynamic `rust-lld` linker proxy.
pub fn is_lld_proxy_invocation(exe_arg: Option<&str>, args: &[String]) -> bool {
    if let Some(first) = args.first() {
        if is_known_cli_arg(first) {
            return false;
        }
        if looks_like_linker_arg(first) {
            return true;
        }
    }
    if let Some(exe) = exe_arg {
        let file = Path::new(exe)
            .file_name()
            .map(|n| n.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if file.contains("lld") {
            return true;
        }
    }
    false
}

/// Forwards linker invocations transparently to the active toolchain's `rust-lld.exe`.
pub fn run_lld_proxy(args: &[String]) -> i32 {
    let fwd: &[String] = match args.first().map(|s| s.as_str()) {
        Some("--lld-proxy") => &args[1..],
        _ => args,
    };
    let Some((lld_path, host)) = resolve_active_rust_lld() else {
        eprintln!("rust_boost --lld-proxy: could not locate rust-lld.exe or lld-link.exe for active toolchain");
        return 1;
    };
    let mut cmd = Command::new(&lld_path);
    let fname = lld_path
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let needs_flavor = fname.starts_with("rust-lld")
        && fwd.first().map(|s| s.as_str()) != Some("-flavor");
    if needs_flavor {
        let is_gnu = host.contains("windows-gnu")
            || fwd
                .iter()
                .any(|a| a.starts_with("-Wl,") || a.starts_with("-m") || a == "-o");
        cmd.arg("-flavor");
        cmd.arg(if is_gnu { "gnu" } else { "link" });
    }
    cmd.args(fwd)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    match cmd.status() {
        Ok(st) => st.code().unwrap_or(1),
        Err(e) => {
            eprintln!("rust_boost --lld-proxy: failed to spawn {}: {e}", lld_path.display());
            1
        }
    }
}

fn probe_total_ram_gb() -> usize {
    let mb = crate::deep_hw::query_total_ram_mb();
    if mb > 0 {
        ((mb + 512) / 1024) as usize
    } else {
        crate::deep_hw::query_total_ram_gb()
    }
}


fn probe_defender_excluded(cargo_cfg: &Path) -> bool {
    let out = read_defender_exclusions_lower();
    let needle = cargo_cfg
        .parent()
        .map(|p| p.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    !needle.is_empty() && out.contains(&needle)
}

fn detect_avx512_v4() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn classify_isa_tier(isa: &HostCpuIsaCaps, avx512: bool) -> &'static str {
    if avx512 && isa.avx2 && isa.fma && isa.bmi2 && isa.popcnt {
        "x86-64-v4"
    } else if isa.avx2 && isa.fma && isa.bmi2 && isa.popcnt {
        "x86-64-v3"
    } else if isa.popcnt {
        "x86-64-v2"
    } else {
        "x86-64"
    }
}

/// Probes the current Windows/x86_64 PC without hardcoding any user path.
pub fn probe_rust_boost_host(config_path: Option<&Path>) -> RustBoostAudit {
    let rustc = active_rustc_bin();
    let rustc_v = run_quiet_stdout(&rustc, &["--version"]).unwrap_or_default();
    let rustc_present = !rustc_v.is_empty();
    let (sysroot, host_triple) = if rustc_present {
        active_rustc_sysroot_and_host()
    } else {
        (String::new(), "x86_64-pc-windows-msvc".to_string())
    };
    let bin_dir = if sysroot.is_empty() {
        PathBuf::new()
    } else {
        PathBuf::from(&sysroot)
            .join("lib")
            .join("rustlib")
            .join(&host_triple)
            .join("bin")
    };
    let sysroot_lld = bin_dir.join("rust-lld.exe");
    let resolved_lld = if !sysroot.is_empty() && sysroot_lld.is_file() {
        Some(sysroot_lld)
    } else {
        find_exe_on_path("lld-link.exe")
    };
    let rust_lld_available = resolved_lld.is_some();
    let rust_lld_path = resolved_lld
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();

    let prof_path = bin_dir.join("llvm-profdata.exe");
    let llvm_profdata_available = !sysroot.is_empty() && prof_path.is_file();
    let objdump_path = bin_dir.join("llvm-objdump.exe");
    let llvm_objdump_available = !sysroot.is_empty() && objdump_path.is_file();

    let sccache_available = run_quiet_stdout("sccache", &["--version"]).is_some();
    let nextest_available = run_quiet_stdout("cargo", &["nextest", "--version"]).is_some();

    let isa = detect_host_cpu_isa_caps();
    let avx512 = detect_avx512_v4();
    let isa_tier = classify_isa_tier(&isa, avx512).to_string();
    let topology = detect_cpu_topology();
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let total_ram_gb = probe_total_ram_gb();
    let recommended_jobs = recommended_jobs_for_host(logical_cpus, total_ram_gb);

    let cfg_path = config_path
        .map(PathBuf::from)
        .unwrap_or_else(default_cargo_config_path);
    let cargo_config_exists = cfg_path.is_file();
    let rust_boost_active = if cargo_config_exists {
        fs::read_to_string(&cfg_path)
            .map(|s| s.contains(MANAGED_BEGIN) || s.contains(MANAGED_TAG))
            .unwrap_or(false)
    } else {
        false
    };
    let defender_excluded = probe_defender_excluded(&cfg_path);

    RustBoostAudit {
        rustc_version: if rustc_present {
            rustc_v
        } else {
            "not found".to_string()
        },
        rustc_present,
        host_triple,
        sysroot,
        rust_lld_available,
        rust_lld_path,
        llvm_profdata_available,
        llvm_profdata_path: if llvm_profdata_available {
            prof_path.to_string_lossy().to_string()
        } else {
            String::new()
        },
        llvm_objdump_available,
        llvm_objdump_path: if llvm_objdump_available {
            objdump_path.to_string_lossy().to_string()
        } else {
            String::new()
        },
        sccache_available,
        nextest_available,
        isa,
        avx512,
        isa_tier,
        topology,
        logical_cpus,
        total_ram_gb,
        recommended_jobs,
        cargo_config_path: cfg_path.to_string_lossy().to_string(),
        cargo_config_exists,
        rust_boost_active,
        defender_excluded,
    }
}

pub fn format_audit_report(a: &RustBoostAudit) -> String {
    let mut s = String::with_capacity(768);
    let _ = writeln!(s, "=== RustBoost v{} Host Audit ===", RUST_BOOST_VERSION);
    let _ = writeln!(s, "rustc            : {} (host={})", a.rustc_version, a.host_triple);
    let _ = writeln!(
        s,
        "rust-lld         : {} ({})",
        a.rust_lld_available,
        if a.rust_lld_path.is_empty() { "missing" } else { &a.rust_lld_path }
    );
    let _ = writeln!(
        s,
        "LLVM tools       : llvm-profdata={} | llvm-objdump={}",
        a.llvm_profdata_available, a.llvm_objdump_available
    );
    let _ = writeln!(
        s,
        "Companions       : sccache={} | cargo-nextest={}",
        a.sccache_available, a.nextest_available
    );
    let topo_kind = if a.topology.is_hybrid {
        "hybrid"
    } else {
        "uniform"
    };
    let _ = writeln!(
        s,
        "CPU Topology     : {} ({}, {} phys, {}P/{}E threads)",
        a.topology.cpu_brand.trim(),
        topo_kind,
        a.topology.physical_cores,
        a.topology.p_core_threads,
        a.topology.e_core_threads
    );
    let _ = writeln!(
        s,
        "CPU ISA          : tier={} | avx2={} fma={} bmi2={} avx512={} popcnt={} adx={} aes={} sha={} avxvnni={} gfni={}",
        a.isa_tier, a.isa.avx2, a.isa.fma, a.isa.bmi2, a.avx512, a.isa.popcnt, a.isa.adx, a.isa.aes, a.isa.sha, a.isa.avxvnni, a.isa.gfni
    );
    let _ = writeln!(
        s,
        "Host Capacity    : {} logical CPUs | {} GiB RAM | recommended build jobs={}",
        a.logical_cpus, a.total_ram_gb, a.recommended_jobs
    );
    let _ = writeln!(
        s,
        "Cargo Config     : {} (exists={}, rust_boost_active={})",
        a.cargo_config_path, a.cargo_config_exists, a.rust_boost_active
    );
    let _ = writeln!(s, "Defender Excl.   : {}", a.defender_excluded);
    s
}

/// Runs a tiny `fn main() {}` compile+link probe with `extra_args` to verify flags on the live PC.
pub fn verify_rustc_flags_smoke_link(extra_args: &[String]) -> Result<u128, String> {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let dir = std::env::temp_dir();
    let rs = dir.join(format!("rust_boost_probe_{pid}_{stamp}.rs"));
    let exe = dir.join(format!("rust_boost_probe_{pid}_{stamp}.exe"));
    let pdb = dir.join(format!("rust_boost_probe_{pid}_{stamp}.pdb"));

    fs::write(&rs, "fn main() {}\n").map_err(|e| format!("write probe: {e}"))?;
    let t0 = Instant::now();
    let mut cmd = Command::new(active_rustc_bin());
    cmd.arg("--edition=2021")
        .arg("--crate-type")
        .arg("bin")
        .arg("-o")
        .arg(&exe)
        .arg(&rs);
    for a in extra_args {
        cmd.arg(a);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let res = cmd.output();
    let elapsed_ms = t0.elapsed().as_millis();

    let run_res = match res {
        Ok(out) if out.status.success() => {
            let mut exec = Command::new(&exe);
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                exec.creation_flags(CREATE_NO_WINDOW);
            }
            match exec.status() {
                Ok(st) if st.success() => Ok(elapsed_ms),
                Ok(st) => Err(format!(
                    "smoke-link binary failed to execute ({st})"
                )),
                Err(e) => Err(format!("smoke-link binary spawn failed: {e}")),
            }
        }
        Ok(out) => Err(format!(
            "rustc smoke-link failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        )),
        Err(e) => Err(format!("spawn rustc failed: {e}")),
    };

    let _ = fs::remove_file(&rs);
    let _ = fs::remove_file(&exe);
    let _ = fs::remove_file(&pdb);
    run_res
}

/// Removes all `rust_boost`-managed blocks/lines while preserving every user setting verbatim.
pub fn strip_rust_boost_managed_toml(src: &str) -> String {
    let mut out = Vec::new();
    let mut in_block = false;
    let src = src.strip_prefix('\u{feff}').unwrap_or(src);
    let norm = src.replace("\r\n", "\n");
    for raw in norm.lines() {
        let trimmed = raw.trim();
        if trimmed == MANAGED_BEGIN {
            in_block = true;
            continue;
        }
        if trimmed == MANAGED_END {
            in_block = false;
            continue;
        }
        if in_block || trimmed.ends_with(MANAGED_TAG) {
            continue;
        }
        out.push(raw);
    }
    while out.last().map(|l| l.trim().is_empty()).unwrap_or(false) {
        out.pop();
    }
    if out.is_empty() {
        String::new()
    } else {
        let mut s = out.join("\n");
        s.push('\n');
        s
    }
}

fn toml_string_array(items: &[String]) -> String {
    let quoted: Vec<String> = items
        .iter()
        .map(|s| format!("\"{}\"", s.replace('\\', "/").replace('"', "\\\"")))
        .collect();
    format!("[{}]", quoted.join(", "))
}

fn normalize_target_section_header(line: &str) -> Option<String> {
    let t = line.trim();
    let inner = t.strip_prefix("[target.")?.strip_suffix(']')?.trim();
    let unquoted = inner
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| inner.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
        .unwrap_or(inner);
    if unquoted.is_empty() {
        None
    } else {
        Some(unquoted.to_string())
    }
}

fn merge_cargo_config_toml_ex(
    existing: &str,
    target_triple: &str,
    jobs: usize,
    lld_path: Option<&str>,
    rustflags: &[String],
) -> (String, Vec<&'static str>) {
    let clean = strip_rust_boost_managed_toml(existing);
    let target_header = format!("[target.{target_triple}]");
    let jobs_line = format!("jobs = {}  {}", jobs, MANAGED_TAG);
    let linker_line = lld_path.map(|p| {
        format!(
            "linker = \"{}\"  {}",
            p.replace('\\', "/"),
            MANAGED_TAG
        )
    });
    let flags_line = if rustflags.is_empty() {
        None
    } else {
        Some(format!(
            "rustflags = {}  {}",
            toml_string_array(rustflags),
            MANAGED_TAG
        ))
    };

    let mut lines: Vec<String> = if clean.is_empty() {
        Vec::new()
    } else {
        clean.lines().map(|l| l.to_string()).collect()
    };

    let mut has_build = false;
    let mut build_has_jobs = false;
    let mut has_target = false;
    let mut target_pos: Option<usize> = None;
    let mut target_has_linker = false;
    let mut target_has_flags = false;
    let mut in_build = false;
    let mut in_target = false;
    for (idx, line) in lines.iter().enumerate() {
        let t = line.trim();
        if t.starts_with('[') && t.ends_with(']') {
            in_build = t == "[build]";
            in_target = normalize_target_section_header(t).as_deref() == Some(target_triple);
            if in_build {
                has_build = true;
            }
            if in_target {
                has_target = true;
                target_pos = Some(idx);
            }
            continue;
        }
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if in_build && t.starts_with("jobs") && t.contains('=') {
            build_has_jobs = true;
        }
        if in_target {
            if t.starts_with("linker") && t.contains('=') {
                target_has_linker = true;
            }
            if t.starts_with("rustflags") && t.contains('=') {
                target_has_flags = true;
            }
        }
    }

    let mut preserved = Vec::new();
    if build_has_jobs {
        preserved.push("jobs");
    }
    if target_has_linker && linker_line.is_some() {
        preserved.push("linker");
    }
    if target_has_flags && flags_line.is_some() {
        preserved.push("rustflags");
    }

    if has_build && !build_has_jobs {
        if let Some(pos) = lines.iter().position(|l| l.trim() == "[build]") {
            lines.insert(pos + 1, jobs_line.clone());
            if let Some(tp) = target_pos.as_mut() {
                if *tp > pos {
                    *tp += 1;
                }
            }
        }
    }
    if has_target {
        if let Some(pos) = target_pos {
            let mut ins = pos + 1;
            if let Some(ref ll) = linker_line {
                if !target_has_linker {
                    lines.insert(ins, ll.clone());
                    ins += 1;
                }
            }
            if let Some(ref fl) = flags_line {
                if !target_has_flags {
                    lines.insert(ins, fl.clone());
                }
            }
        }
    }

    let mut out = if lines.is_empty() {
        String::new()
    } else {
        let mut s = lines.join("\n");
        s.push('\n');
        s
    };

    if !has_build || !has_target {
        if !out.is_empty() {
            out.push('\n');
        }
        let _ = writeln!(out, "{MANAGED_BEGIN}");
        if !has_build {
            let _ = writeln!(out, "[build]");
            let _ = writeln!(out, "{jobs_line}");
            if !has_target {
                out.push('\n');
            }
        }
        if !has_target {
            let _ = writeln!(out, "{target_header}");
            if let Some(ll) = linker_line {
                let _ = writeln!(out, "{ll}");
            }
            if let Some(fl) = flags_line {
                let _ = writeln!(out, "{fl}");
            }
        }
        let _ = writeln!(out, "{MANAGED_END}");
    }
    (out, preserved)
}

/// Merges `rust_boost` settings into an existing Cargo `config.toml` under `[target.<triple>]`.
pub fn merge_cargo_config_toml(
    existing: &str,
    target_triple: &str,
    jobs: usize,
    lld_path: Option<&str>,
    rustflags: &[String],
) -> String {
    merge_cargo_config_toml_ex(existing, target_triple, jobs, lld_path, rustflags).0
}

fn backup_cargo_config_once(path: &Path) -> Result<(bool, String), String> {
    let bak = PathBuf::from(format!("{}.pre_rust_boost.bak", path.display()));
    if !path.is_file() || bak.exists() {
        return Ok((false, bak.to_string_lossy().to_string()));
    }
    fs::copy(path, &bak).map_err(|e| format!("backup {}: {e}", bak.display()))?;
    Ok((true, bak.to_string_lossy().to_string()))
}

fn base_gc_flags_for_host(host_triple: &str) -> Vec<String> {
    if host_triple.contains("windows-gnu") {
        vec!["-C".to_string(), "link-arg=-Wl,--gc-sections".to_string()]
    } else {
        vec![
            "-C".to_string(),
            "link-arg=/OPT:REF".to_string(),
            "-C".to_string(),
            "link-arg=/OPT:ICF".to_string(),
        ]
    }
}

fn lld_flavor_for_host(host_triple: &str) -> &'static str {
    if host_triple.contains("windows-gnu") {
        "linker-flavor=gnu-lld"
    } else {
        "linker-flavor=lld-link"
    }
}

/// Applies verified, reversible RustBoost v2 optimizations to `config_path` using the 4-tier LLD ladder.
pub fn apply_rust_boost_to_config(
    config_path: &Path,
    opts: &RustBoostApplyOpts,
) -> Result<RustBoostApplyReport, String> {
    let audit = probe_rust_boost_host(Some(config_path));
    if !audit.rustc_present {
        return Err("rustc not found in PATH — install Rust via rustup first".to_string());
    }
    let host = audit.host_triple.clone();
    let jobs = opts
        .jobs
        .map(|j| j.clamp(1, 64))
        .unwrap_or(audit.recommended_jobs);

    if opts.x86_64_v3 || opts.x86_64_v4 {
        if !host.starts_with("x86_64") {
            return Err(format!(
                "--v3/--v4 require an x86_64 host triple (got {host}); use portable mode or --native-cpu"
            ));
        }
    }
    if opts.x86_64_v4 && !audit.avx512 {
        return Err(
            "Host CPU does not support x86-64-v4 (AVX-512); use --v3 or portable mode".to_string(),
        );
    }
    if opts.x86_64_v3 && !(audit.isa.avx2 && audit.isa.fma && audit.isa.bmi2 && audit.isa.popcnt) {
        return Err(format!(
            "Host CPU does not support x86-64-v3 (tier={}); use portable mode",
            audit.isa_tier
        ));
    }

    let mut base_flags = base_gc_flags_for_host(&host);
    let target_cpu_mode = if opts.native_cpu {
        base_flags.push("-C".to_string());
        base_flags.push("target-cpu=native".to_string());
        "native".to_string()
    } else if opts.x86_64_v4 {
        base_flags.push("-C".to_string());
        base_flags.push("target-cpu=x86-64-v4".to_string());
        "x86-64-v4".to_string()
    } else if opts.x86_64_v3 {
        base_flags.push("-C".to_string());
        base_flags.push("target-cpu=x86-64-v3".to_string());
        "x86-64-v3".to_string()
    } else {
        "portable".to_string()
    };

    let mut lld_selected: Option<String> = None;
    let mut lld_verified = false;
    let mut lld_mode = if host.contains("windows-gnu") {
        "gnu-baseline".to_string()
    } else {
        "msvc-baseline".to_string()
    };
    let mut smoke_ms = 0u128;
    let mut fallback_note = String::new();
    let flavor_flag = lld_flavor_for_host(&host);

    if opts.use_lld {
        // Tier 1: Zero-path `-C linker-features=+lld` (succeeds automatically on future stable Rust).
        let mut t1_args = vec!["-C".to_string(), "linker-features=+lld".to_string()];
        t1_args.extend(base_flags.iter().cloned());
        if let Ok(ms) = verify_rustc_flags_smoke_link(&t1_args) {
            lld_verified = true;
            lld_mode = "linker-features".to_string();
            smoke_ms = ms;
            base_flags.insert(0, "linker-features=+lld".to_string());
            base_flags.insert(0, "-C".to_string());
        }

        // Tier 2: Dynamic zero-toolchain-path `rust_boost` LLD proxy (survives rustup update & channel switches).
        if !lld_verified {
            let mut proxy_candidates = Vec::new();
            if find_exe_on_path("rust_boost.exe").is_some() {
                proxy_candidates.push("rust_boost.exe".to_string());
            }
            if let Ok(cur) = std::env::current_exe() {
                let s = cur.to_string_lossy().to_string();
                if !proxy_candidates.iter().any(|c| c.eq_ignore_ascii_case(&s)) {
                    proxy_candidates.push(s);
                }
            }
            for cand in proxy_candidates {
                let mut t2_args = vec![
                    "-C".to_string(),
                    format!("linker={}", cand.replace('\\', "/")),
                    "-C".to_string(),
                    flavor_flag.to_string(),
                ];
                t2_args.extend(base_flags.iter().cloned());
                if let Ok(ms) = verify_rustc_flags_smoke_link(&t2_args) {
                    lld_selected = Some(cand);
                    lld_verified = true;
                    lld_mode = "lld-proxy".to_string();
                    smoke_ms = ms;
                    base_flags.insert(0, flavor_flag.to_string());
                    base_flags.insert(0, "-C".to_string());
                    break;
                }
            }
        }

        // Tier 3: Direct sysroot `rust-lld.exe`.
        if !lld_verified && audit.rust_lld_available {
            let mut t3_args = vec![
                "-C".to_string(),
                format!("linker={}", audit.rust_lld_path.replace('\\', "/")),
                "-C".to_string(),
                flavor_flag.to_string(),
            ];
            t3_args.extend(base_flags.iter().cloned());
            match verify_rustc_flags_smoke_link(&t3_args) {
                Ok(ms) => {
                    lld_selected = Some(audit.rust_lld_path.clone());
                    lld_verified = true;
                    lld_mode = "direct-lld".to_string();
                    smoke_ms = ms;
                    base_flags.insert(0, flavor_flag.to_string());
                    base_flags.insert(0, "-C".to_string());
                }
                Err(e) => {
                    fallback_note = format!("rust-lld fallback to host linker ({e})");
                }
            }
        } else if !lld_verified {
            fallback_note = "rust-lld.exe not bundled in sysroot; using host linker".to_string();
        }
    }

    // Tier 4: Host default linker baseline verification.
    if !lld_verified {
        match verify_rustc_flags_smoke_link(&base_flags) {
            Ok(ms) => smoke_ms = ms,
            Err(e) => return Err(format!("baseline smoke-link failed: {e}")),
        }
    }

    if let Some(parent) = config_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
    }
    let (backup_created, backup_path) = backup_cargo_config_once(config_path)?;
    let existing = if config_path.is_file() {
        fs::read_to_string(config_path)
            .map_err(|e| format!("read {}: {e}", config_path.display()))?
    } else {
        String::new()
    };
    let (merged, preserved) = merge_cargo_config_toml_ex(&existing, &host, jobs, lld_selected.as_deref(), &base_flags);
    if !preserved.is_empty() {
        let pnote = format!("preserved existing unmanaged keys: {}", preserved.join(", "));
        if fallback_note.is_empty() {
            fallback_note = pnote;
        } else {
            fallback_note.push_str("; ");
            fallback_note.push_str(&pnote);
        }
    }
    fs::write(config_path, merged).map_err(|e| format!("write {}: {e}", config_path.display()))?;

    Ok(RustBoostApplyReport {
        config_path: config_path.to_string_lossy().to_string(),
        host_triple: host,
        backup_created,
        backup_path,
        lld_requested: opts.use_lld,
        lld_verified,
        lld_mode,
        smoke_link_ms: smoke_ms,
        jobs_applied: jobs,
        target_cpu_mode,
        fallback_note,
    })
}

/// Restores `<config>.pre_rust_boost.bak` if present, or strips managed RustBoost lines.
pub fn restore_rust_boost_config(config_path: &Path) -> Result<String, String> {
    let bak = PathBuf::from(format!("{}.pre_rust_boost.bak", config_path.display()));
    if bak.is_file() {
        fs::copy(&bak, config_path)
            .map_err(|e| format!("restore {}: {e}", config_path.display()))?;
        let _ = fs::remove_file(&bak);
        return Ok(format!("Restored {} from backup", config_path.display()));
    }
    if !config_path.is_file() {
        return Ok("No Cargo config present; nothing to restore".to_string());
    }
    let existing = fs::read_to_string(config_path)
        .map_err(|e| format!("read {}: {e}", config_path.display()))?;
    let stripped = strip_rust_boost_managed_toml(&existing);
    if stripped.trim().is_empty() {
        let _ = fs::remove_file(config_path);
        Ok(format!("Removed managed-only {}", config_path.display()))
    } else {
        fs::write(config_path, stripped)
            .map_err(|e| format!("write {}: {e}", config_path.display()))?;
        Ok(format!("Stripped RustBoost lines from {}", config_path.display()))
    }
}

fn find_shadowing_project_cargo_configs(project_dir: &Path, global_cfg: &Path) -> Vec<PathBuf> {
    let mut hits = Vec::new();
    let global_canon = fs::canonicalize(global_cfg).ok();
    let mut cur = fs::canonicalize(project_dir).ok();
    while let Some(dir) = cur {
        for rel in [".cargo/config.toml", ".cargo/config"] {
            let cand = dir.join(rel);
            if cand.is_file() {
                let same_as_global = match (&global_canon, fs::canonicalize(&cand).ok()) {
                    (Some(g), Some(c)) => g == &c,
                    _ => false,
                };
                if !same_as_global {
                    if let Ok(txt) = fs::read_to_string(&cand) {
                        if txt.lines().any(|l| {
                            let t = l.trim();
                            !t.starts_with('#') && t.starts_with("rustflags") && t.contains('=')
                        }) {
                            hits.push(cand);
                        }
                    }
                }
            }
        }
        cur = dir.parent().map(PathBuf::from);
    }
    hits
}

/// Runs a comprehensive developer environment diagnostic (`rust_boost doctor`).
pub fn run_rust_boost_doctor(project_dir: &Path, config_path: Option<&Path>) -> String {
    let audit = probe_rust_boost_host(config_path);
    let global_cfg = PathBuf::from(&audit.cargo_config_path);
    let mut s = String::with_capacity(1024);
    let _ = writeln!(s, "=== RustBoost v{} Doctor ===", RUST_BOOST_VERSION);
    if audit.rustc_present {
        let _ = writeln!(s, "[OK]   rustc: {} ({})", audit.rustc_version, audit.host_triple);
    } else {
        let _ = writeln!(s, "[WARN] rustc not found in PATH — install Rust via rustup.rs");
    }
    if audit.rust_lld_available {
        let _ = writeln!(s, "[OK]   LLD linker available: {}", audit.rust_lld_path);
    } else {
        let _ = writeln!(s, "[WARN] rust-lld.exe missing — MSVC/GNU fallback linker will be used");
    }
    if audit.llvm_objdump_available && audit.llvm_profdata_available {
        let _ = writeln!(s, "[OK]   llvm-tools present (llvm-objdump + llvm-profdata)");
    } else {
        let _ = writeln!(s, "[TIP]  Install llvm-tools for PGO & measure disassembly: rustup component add llvm-tools");
    }
    if audit.rust_boost_active {
        let _ = writeln!(s, "[OK]   RustBoost active in {}", audit.cargo_config_path);
    } else {
        let _ = writeln!(s, "[TIP]  RustBoost not yet applied — run: rust_boost apply");
    }

    let shadows = find_shadowing_project_cargo_configs(project_dir, &global_cfg);
    if shadows.is_empty() {
        let _ = writeln!(s, "[OK]   No project .cargo/config.toml shadowing global rustflags");
    } else {
        for p in shadows {
            let _ = writeln!(
                s,
                "[WARN] Local config shadows global rustflags: {}",
                strip_verbatim_prefix(&p)
            );
        }
    }

    for env_key in ["RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS"] {
        if let Ok(val) = std::env::var(env_key) {
            if !val.trim().is_empty() {
                let _ = writeln!(
                    s,
                    "[WARN] Environment variable {env_key} is set and overrides config.toml rustflags"
                );
            }
        }
    }

    let def_list = read_defender_exclusions_lower();
    if audit.defender_excluded {
        let _ = writeln!(s, "[OK]   Windows Defender excludes .cargo directory");
    } else {
        let _ = writeln!(s, "[TIP]  Defender may scan .cargo — generate script: rust_boost defender-script .");
    }
    let tgt = project_dir.join("target");
    if tgt.is_dir() {
        let tgt_resolved = fs::canonicalize(&tgt).unwrap_or(tgt);
        let tgt_low = strip_verbatim_prefix(&tgt_resolved).to_ascii_lowercase();
        if !def_list.is_empty() && def_list.contains(&tgt_low) {
            let _ = writeln!(s, "[OK]   Windows Defender excludes project target\\");
        } else {
            let _ = writeln!(s, "[TIP]  Project target\\ not excluded from Defender scans");
        }
    }

    if audit.topology.is_hybrid {
        let _ = writeln!(
            s,
            "[OK]   Hybrid CPU detected: {} ({}P / {}E threads) | safe jobs={}",
            audit.topology.cpu_brand.trim(),
            audit.topology.p_core_threads,
            audit.topology.e_core_threads,
            audit.recommended_jobs
        );
    } else {
        let _ = writeln!(
            s,
            "[OK]   Uniform CPU detected: {} ({} phys / {} logical) | safe jobs={}",
            audit.topology.cpu_brand.trim(),
            audit.topology.physical_cores,
            audit.logical_cpus,
            audit.recommended_jobs
        );
    }
    let _ = writeln!(s, "[OK]   Host ISA tier: {} (avx512={})", audit.isa_tier, audit.avx512);

    if audit.total_ram_gb > 0 && audit.total_ram_gb < 12 && audit.logical_cpus >= 8 {
        let _ = writeln!(
            s,
            "[WARN] Low RAM ({} GiB) relative to {} CPUs — keep jobs={} to avoid link OOM thrashing",
            audit.total_ram_gb, audit.logical_cpus, audit.recommended_jobs
        );
    }
    if audit.sccache_available {
        let _ = writeln!(s, "[OK]   sccache detected (cross-project build cache available)");
    } else {
        let _ = writeln!(s, "[TIP]  Optional: install sccache for shared rustc artifact caching");
    }
    if audit.nextest_available {
        let _ = writeln!(s, "[OK]   cargo-nextest detected");
    } else {
        let _ = writeln!(s, "[TIP]  Optional: install cargo-nextest for faster parallel test runs");
    }
    s
}

/// Writes a CI-safe, zero-absolute-path `<project_dir>/.cargo/config.toml` and returns a profile snippet.
pub fn init_project_cargo_config(project_dir: &Path, v3: bool) -> Result<String, String> {
    let cfg_dir = project_dir.join(".cargo");
    fs::create_dir_all(&cfg_dir)
        .map_err(|e| format!("create dir {}: {e}", cfg_dir.display()))?;
    let cfg_path = cfg_dir.join("config.toml");
    let existing = if cfg_path.is_file() {
        fs::read_to_string(&cfg_path)
            .map_err(|e| format!("read {}: {e}", cfg_path.display()))?
    } else {
        String::new()
    };
    let clean = strip_rust_boost_managed_toml(&existing);

    let mut msvc_flags = vec![
        "-C".to_string(),
        "link-arg=/OPT:REF".to_string(),
        "-C".to_string(),
        "link-arg=/OPT:ICF".to_string(),
    ];
    let mut gnu_flags = vec!["-C".to_string(), "link-arg=-Wl,--gc-sections".to_string()];
    if v3 {
        msvc_flags.push("-C".to_string());
        msvc_flags.push("target-cpu=x86-64-v3".to_string());
        gnu_flags.push("-C".to_string());
        gnu_flags.push("target-cpu=x86-64-v3".to_string());
    }

    let mut out = clean;
    if !out.is_empty() {
        out.push('\n');
    }
    let _ = writeln!(out, "{MANAGED_BEGIN}");
    let _ = writeln!(out, "# CI-safe portable Windows settings (zero absolute paths)");
    let _ = writeln!(out, "[target.x86_64-pc-windows-msvc]");
    let _ = writeln!(out, "rustflags = {}  {}", toml_string_array(&msvc_flags), MANAGED_TAG);
    let _ = writeln!(out);
    let _ = writeln!(out, "[target.x86_64-pc-windows-gnu]");
    let _ = writeln!(out, "rustflags = {}  {}", toml_string_array(&gnu_flags), MANAGED_TAG);
    let _ = writeln!(out, "{MANAGED_END}");

    fs::write(&cfg_path, out).map_err(|e| format!("write {}: {e}", cfg_path.display()))?;

    Ok(format!(
        "Wrote {}\n\nOptional Cargo.toml profiles:\n\
         [profile.fast-rel]\n\
         inherits = \"release\"\n\
         lto = \"thin\"\n\
         codegen-units = 16\n\n\
         [profile.release-max]\n\
         inherits = \"release\"\n\
         lto = \"fat\"\n\
         codegen-units = 1\n\
         strip = \"symbols\"\n",
        cfg_path.display()
    ))
}

pub fn run_rust_boost_bench() -> ExtremeMathBench {
    run_extreme_math_bench()
}

pub fn format_bench_report(b: &ExtremeMathBench) -> String {
    format!(
        "=== RustBoost v{} SIMD / Bit-Op / Barrier Benchmark ===\n\
         rsqrt 8x    : {:.2}x speedup | max rel err={:.2e}\n\
         asinh 8x    : {:.2}x speedup | max abs err={:.2e}\n\
         exp   8x    : {:.2}x speedup | max rel err={:.2e}\n\
         BMI2 Morton : {:.2}x speedup\n\
         FastModU32  : {:.2}x speedup | exact={}\n\
         align(64)   : {} ({} threads, {:.2} ms, {:.1} Mops/s)\n",
        RUST_BOOST_VERSION,
        b.rsqrt_8x_speedup_x,
        b.rsqrt_max_rel_err,
        b.asinh_8x_speedup_x,
        b.asinh_max_abs_err,
        b.exp_8x_speedup_x,
        b.exp_max_rel_err,
        b.bmi2_morton_speedup_x,
        b.fastmod_div_free_speedup_x,
        b.fastmod_exact_ok,
        b.zero_false_sharing_align64,
        b.pcore_threads_used,
        b.pcore_pool_ms,
        b.math_throughput_mops
    )
}

/// Runs equality-saturation E-Graph optimization and formal equivalence certification.
pub fn run_egraph_superopt(expr: &str, cost_mode: &str) -> Result<RustBoostEgraphResult, String> {
    let model = match cost_mode.to_ascii_lowercase().as_str() {
        "latency" | "lat" => EgCostModel::Latency,
        "size" | "codesize" => EgCostModel::CodeSize,
        _ => EgCostModel::Fma,
    };
    let rep = egraph_saturate_and_extract(expr, model, 8)?;
    let orig_ast = eg_parse_expr(&rep.orig_expr)?;
    let opt_ast = eg_parse_expr(&rep.opt_expr)?;
    let (cert_method, cert_ok) = eg_verify_certified(&orig_ast, &opt_ast);
    Ok(RustBoostEgraphResult {
        cost_model: model.eg_model_name().to_string(),
        orig_expr: rep.orig_expr,
        opt_expr: rep.opt_expr,
        cost_before: rep.cost_before,
        cost_after: rep.cost_after,
        saved_pct: rep.saved_pct,
        eclasses: rep.eclasses,
        enodes: rep.enodes,
        equiv_space_log2: rep.equiv_space_log2 as f64,
        iters: rep.iters,
        cert_method: cert_method.to_string(),
        cert_ok,
    })
}

pub fn format_egraph_report(r: &RustBoostEgraphResult) -> String {
    format!(
        "=== RustBoost E-Graph Superoptimizer ({}) ===\n\
         Before  : {} (cost={})\n\
         After   : {} (cost={}, saved={:.1}%)\n\
         Graph   : eclasses={} enodes={} space~2^{:.1} iters={}\n\
         Certify : {} -> {}\n",
        r.cost_model,
        r.orig_expr,
        r.cost_before,
        r.opt_expr,
        r.cost_after,
        r.saved_pct,
        r.eclasses,
        r.enodes,
        r.equiv_space_log2,
        r.iters,
        r.cert_method,
        if r.cert_ok { "PASS" } else { "FAIL" }
    )
}

/// Writes a portable 2-step PGO PowerShell script using dynamic `rustc --print sysroot` and host triple.
pub fn export_pgo_script(project_dir: &Path) -> Result<String, String> {
    fs::create_dir_all(project_dir)
        .map_err(|e| format!("create dir {}: {e}", project_dir.display()))?;
    let out = project_dir.join("run_rust_boost_pgo.ps1");
    let script = r#"# RustBoost v2.1.0 Portable PGO Script (Windows x64)
# Locates llvm-profdata.exe dynamically from rustc --print sysroot & host triple.
param(
    [string]$BinName = ""
)
$ErrorActionPreference = 'Stop'
$sysroot = (rustc --print sysroot).Trim()
$vv = rustc -vV
$hostLine = ($vv | Where-Object { $_ -match '^host:\s*' } | Select-Object -First 1)
$triple = if ($hostLine) { ($hostLine -replace '^host:\s*', '').Trim() } else { 'x86_64-pc-windows-msvc' }
$profdata = Join-Path $sysroot "lib\rustlib\$triple\bin\llvm-profdata.exe"
if (-not (Test-Path $profdata)) {
    throw "llvm-profdata.exe not found at $profdata. Run: rustup component add llvm-tools"
}
$pgoDir = Join-Path (Get-Location) 'target\pgo-data'
if (Test-Path $pgoDir) { Remove-Item -Recurse -Force $pgoDir }
New-Item -ItemType Directory -Force -Path $pgoDir | Out-Null

$sep = [string][char]0x1f
$env:CARGO_ENCODED_RUSTFLAGS = (@('-C', 'target-cpu=native', '-C', "profile-generate=$pgoDir") -join $sep)
if ($BinName) {
    cargo build --release --bin $BinName
    $exe = Join-Path (Get-Location) "target\release\$BinName.exe"
    Write-Host "Run your representative workload with: `"$exe`" <args>" -ForegroundColor Cyan
} else {
    cargo build --release
    Write-Host "Run your representative workload binaries now to emit .profraw files in $pgoDir" -ForegroundColor Cyan
}
Read-Host "Press Enter after completing your workload run"
$merged = Join-Path $pgoDir 'merged.profdata'
& $profdata merge -o $merged $pgoDir
$env:CARGO_ENCODED_RUSTFLAGS = (@('-C', 'target-cpu=native', '-C', "profile-use=$merged") -join $sep)
if ($BinName) {
    cargo build --release --bin $BinName
} else {
    cargo build --release
}
Write-Host "PGO rebuild complete using $merged" -ForegroundColor Green
"#;
    fs::write(&out, script).map_err(|e| format!("write {}: {e}", out.display()))?;
    Ok(out.to_string_lossy().to_string())
}

/// Writes an auditable Windows Defender exclusion script (never silently modifies Defender).
pub fn export_defender_script(project_dir: &Path) -> Result<String, String> {
    fs::create_dir_all(project_dir)
        .map_err(|e| format!("create dir {}: {e}", project_dir.display()))?;
    let out = project_dir.join("add_rust_defender_exclusions.ps1");
    let script = r#"# RustBoost v2.1.0 Auditable Windows Defender Exclusion Script
# Run in an elevated PowerShell prompt ONLY if you trust the excluded Rust directories.
$ErrorActionPreference = 'Stop'
$cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
$rustupHome = if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME } else { Join-Path $env:USERPROFILE '.rustup' }
$paths = @(
    $cargoHome,
    $rustupHome,
    (Join-Path (Get-Location) 'target')
)
foreach ($p in $paths) {
    if (Test-Path $p) {
        Write-Host "Adding Defender exclusion: $p" -ForegroundColor Cyan
        Add-MpPreference -ExclusionPath $p
    }
}
Write-Host "Done. Verify with: (Get-MpPreference).ExclusionPath" -ForegroundColor Green
"#;
    fs::write(&out, script).map_err(|e| format!("write {}: {e}", out.display()))?;
    Ok(out.to_string_lossy().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommended_jobs_scales_with_cpus_and_ram() {
        assert_eq!(recommended_jobs_for_host(12, 16), 8);
        assert_eq!(recommended_jobs_for_host(4, 32), 4);
        assert_eq!(recommended_jobs_for_host(32, 64), 16);
        assert_eq!(recommended_jobs_for_host(2, 4), 2);
        assert_eq!(recommended_jobs_for_host(8, 0), 8);
    }

    #[test]
    fn host_triple_and_proxy_detection_work() {
        let sample = "rustc 1.98.1\nhost: x86_64-pc-windows-gnu\nLLVM version: 22.1.8\n";
        assert_eq!(
            parse_host_triple_from_vv(sample).as_deref(),
            Some("x86_64-pc-windows-gnu")
        );
        assert!(is_lld_proxy_invocation(
            Some("rust_boost.exe"),
            &["--lld-proxy".to_string(), "@args.txt".to_string()]
        ));
        assert!(is_lld_proxy_invocation(
            Some("rust_boost.exe"),
            &["-flavor".to_string(), "link".to_string()]
        ));
        assert!(is_lld_proxy_invocation(
            Some("rust_boost.exe"),
            &["/OUT:foo.exe".to_string()]
        ));
        assert!(!is_lld_proxy_invocation(
            Some("rust_boost.exe"),
            &["audit".to_string()]
        ));
    }

    #[test]
    fn toml_merge_supports_msvc_and_gnu_idempotently() {
        let flags = vec![
            "-C".to_string(),
            "linker-flavor=gnu-lld".to_string(),
            "-C".to_string(),
            "link-arg=-Wl,--gc-sections".to_string(),
        ];
        let m1 = merge_cargo_config_toml("", "x86_64-pc-windows-gnu", 8, None, &flags);
        assert_eq!(m1.matches("[build]").count(), 1);
        assert_eq!(m1.matches("[target.x86_64-pc-windows-gnu]").count(), 1);
        assert!(!m1.contains("linker ="));
        let m2 = merge_cargo_config_toml(&m1, "x86_64-pc-windows-gnu", 8, None, &flags);
        assert_eq!(m1, m2);
        assert_eq!(strip_rust_boost_managed_toml(&m1), "");
    }

    #[test]
    fn egraph_and_project_init_work() {
        let eg = run_egraph_superopt("((x * 1) + 0) + ((x * 1) + 0)", "fma").expect("egraph ok");
        assert!(eg.cert_ok);
        assert!(eg.cost_after <= eg.cost_before);

        let dir = std::env::temp_dir().join(format!("rb_proj_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let msg = init_project_cargo_config(&dir, true).expect("project init");
        assert!(msg.contains("fast-rel"));
        let cfg = fs::read_to_string(dir.join(".cargo/config.toml")).expect("read cfg");
        assert!(cfg.contains("[target.x86_64-pc-windows-msvc]"));
        assert!(cfg.contains("[target.x86_64-pc-windows-gnu]"));
        assert!(cfg.contains("x86-64-v3"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn quoted_target_table_merges_without_duplicates() {
        let existing = "[target.\"x86_64-pc-windows-msvc\"]\nlinker = \"my-link.exe\"\n";
        let flags = vec!["-C".to_string(), "link-arg=/OPT:REF".to_string()];
        let (merged, preserved) = merge_cargo_config_toml_ex(
            existing,
            "x86_64-pc-windows-msvc",
            8,
            Some("rust_boost.exe"),
            &flags,
        );
        assert_eq!(
            merged.matches("[target.").count(),
            1,
            "must not emit duplicate target table:\n{merged}"
        );
        assert!(merged.contains("linker = \"my-link.exe\""));
        assert!(merged.contains("rustflags ="));
        assert!(preserved.contains(&"linker"));

        let sq_existing = "[target.'x86_64-pc-windows-msvc']\nrustflags = [\"-C\", \"opt-level=2\"]\n";
        let (sq_merged, sq_preserved) = merge_cargo_config_toml_ex(
            sq_existing,
            "x86_64-pc-windows-msvc",
            8,
            Some("rust_boost.exe"),
            &flags,
        );
        assert_eq!(sq_merged.matches("[target.").count(), 1);
        assert!(sq_preserved.contains(&"rustflags"));

        // Windows PowerShell 5.1 / Notepad UTF-8 BOM prefix must not hide [target.*].
        let bom_existing = "\u{feff}[target.\"x86_64-pc-windows-msvc\"]\nlinker = \"custom-link.exe\"\n";
        let (bom_merged, bom_preserved) = merge_cargo_config_toml_ex(
            bom_existing,
            "x86_64-pc-windows-msvc",
            8,
            Some("rust_boost.exe"),
            &flags,
        );
        assert_eq!(
            bom_merged.matches("[target.").count(),
            1,
            "BOM must not cause duplicate target table:\n{bom_merged}"
        );
        assert!(bom_preserved.contains(&"linker"));
    }

    #[test]
    fn gnu_linker_proxy_and_verbatim_strip_work() {
        for arg in ["-m64", "-Wl,--gc-sections", "foo.o", "-LC:/mingw/lib", "-o"] {
            assert!(
                is_lld_proxy_invocation(Some("rust_boost.exe"), &[arg.to_string()]),
                "expected proxy detection for {arg}"
            );
        }
        assert!(!is_lld_proxy_invocation(
            Some("rust_boost.exe"),
            &["--config=foo.toml".to_string()]
        ));
        assert!(!is_lld_proxy_invocation(
            Some("rust_boost.exe"),
            &["doctor".to_string()]
        ));
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"\\?\C:\src\stackC\.cargo\config.toml")),
            r"C:\src\stackC\.cargo\config.toml"
        );
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"\\?\UNC\srv\share\file.toml")),
            r"\\srv\share\file.toml"
        );
    }
}
