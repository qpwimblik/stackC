//! RustBoost v2.2.0 — Portable Rust Compile-Speed, Hybrid Topology, Dynamic LLD Proxy,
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

pub const RUST_BOOST_VERSION: &str = "2.2.0";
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
    pub dry_run: bool,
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
            dry_run: false,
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
    pub dry_run: bool,
    pub preview_toml: String,
}

#[derive(Clone, Debug)]
pub struct DoctorItem {
    pub level: &'static str,
    pub code: &'static str,
    pub message: String,
}

#[derive(Clone, Debug, Default)]
pub struct RustBoostDoctorReport {
    pub audit: RustBoostAudit,
    pub checks: Vec<DoctorItem>,
}

/// Escapes a string for safe embedding inside a JSON double-quoted literal.
#[inline]
pub fn json_escape(s: &str) -> String {
    crate::deep_io::json_escape(s)
}

pub fn exe_name(stem: &str) -> String {
    format!("{stem}{}", std::env::consts::EXE_SUFFIX)
}

pub fn default_host_triple_for_target() -> &'static str {
    if cfg!(all(target_os = "windows", target_arch = "aarch64")) {
        "aarch64-pc-windows-msvc"
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        "x86_64-pc-windows-msvc"
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "aarch64-apple-darwin"
    } else if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        "x86_64-apple-darwin"
    } else if cfg!(target_arch = "aarch64") {
        "aarch64-unknown-linux-gnu"
    } else {
        "x86_64-unknown-linux-gnu"
    }
}

/// Computes a safe parallel Cargo build job count from logical CPUs and physical RAM (GiB).
pub fn recommended_jobs_for_host(logical_cpus: usize, total_ram_gb: usize) -> usize {
    let cpus = logical_cpus.max(1);
    if cpus == 1 {
        return 1;
    }
    let ram_cap = if total_ram_gb > 0 {
        (total_ram_gb / 2).max(2)
    } else {
        cpus
    };
    ram_cap.min(cpus).clamp(2, 32)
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

pub fn default_rust_boost_data_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            return PathBuf::from(local).join("RustBoost");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("RustBoost");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".local").join("share").join("RustBoost");
        }
    }
    std::env::temp_dir().join("RustBoost")
}

pub(crate) use crate::deep_hw::run_quiet_stdout;
use crate::deep_hw::read_defender_exclusions_status;

fn find_in_cargo_bin(stem: &str) -> Option<PathBuf> {
    let bin_name = exe_name(stem);
    let mut dirs = Vec::new();
    if let Ok(ch) = std::env::var("CARGO_HOME") {
        if !ch.trim().is_empty() {
            dirs.push(PathBuf::from(ch).join("bin"));
        }
    }
    for env_k in ["USERPROFILE", "HOME"] {
        if let Ok(h) = std::env::var(env_k) {
            if !h.trim().is_empty() {
                dirs.push(PathBuf::from(h).join(".cargo").join("bin"));
            }
        }
    }
    dirs.into_iter().map(|d| d.join(&bin_name)).find(|p| p.is_file())
}

pub fn active_rustc_bin() -> String {
    if let Ok(v) = std::env::var("RUSTC") {
        if !v.trim().is_empty() {
            return v;
        }
    }
    if find_exe_on_path(&exe_name("rustc")).is_some() {
        return "rustc".to_string();
    }
    find_in_cargo_bin("rustc")
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| "rustc".to_string())
}

pub fn active_cargo_bin() -> String {
    if let Ok(v) = std::env::var("CARGO") {
        if !v.trim().is_empty() {
            return v;
        }
    }
    if find_exe_on_path(&exe_name("cargo")).is_some() {
        return "cargo".to_string();
    }
    find_in_cargo_bin("cargo")
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| "cargo".to_string())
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
        .unwrap_or_else(|| default_host_triple_for_target().to_string());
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
    let lld_bin = exe_name("rust-lld");
    let preferred = default_host_triple_for_target();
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
        let pref_cand = rustlib.join(preferred).join("bin").join(&lld_bin);
        if pref_cand.is_file() {
            return Some((pref_cand, preferred.to_string()));
        }
        if let Ok(rd) = fs::read_dir(&rustlib) {
            let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            dirs.sort();
            for tdir in dirs {
                let cand = tdir.join("bin").join(&lld_bin);
                if cand.is_file() {
                    let triple = tdir
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| preferred.to_string());
                    return Some((cand, triple));
                }
            }
        }
    }
    None
}

fn find_system_lld_on_path() -> Option<PathBuf> {
    if cfg!(windows) {
        find_exe_on_path("lld-link.exe").or_else(|| find_exe_on_path("ld.lld.exe"))
    } else {
        find_exe_on_path("ld.lld").or_else(|| find_exe_on_path("lld"))
    }
}

/// Dynamically resolves the active toolchain's `rust-lld(.exe)` (or system `lld` on `PATH`).
pub fn resolve_active_rust_lld() -> Option<(PathBuf, String)> {
    if let Some(hit) = resolve_lld_from_path_toolchains() {
        return Some(hit);
    }
    let (sysroot, host) = active_rustc_sysroot_and_host();
    let lld_bin = exe_name("rust-lld");
    if !sysroot.is_empty() {
        let p = PathBuf::from(&sysroot)
            .join("lib")
            .join("rustlib")
            .join(&host)
            .join("bin")
            .join(&lld_bin);
        if p.is_file() {
            return Some((p, host));
        }
        let rustlib = PathBuf::from(&sysroot).join("lib").join("rustlib");
        if let Ok(rd) = fs::read_dir(&rustlib) {
            let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|d| d.is_dir()).collect();
            dirs.sort();
            for tdir in dirs {
                let cand = tdir.join("bin").join(&lld_bin);
                if cand.is_file() {
                    let triple = tdir
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| host.clone());
                    return Some((cand, triple));
                }
            }
        }
    }
    if let Some(p) = find_system_lld_on_path() {
        return Some((p, host));
    }
    #[cfg(windows)]
    {
        let llvm_def = PathBuf::from(r"C:\Program Files\LLVM\bin\lld-link.exe");
        if llvm_def.is_file() {
            return Some((llvm_def, host));
        }
    }
    None
}

pub fn is_known_cli_arg(arg: &str) -> bool {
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
            | "/?"
            | "/help"
            | "-V"
            | "--version"
            | "--from-installer"
            | "--pause"
            | "--no-lld"
            | "--v3"
            | "--v4"
            | "--native-cpu"
            | "--quiet"
            | "--with-itsec"
            | "--json"
            | "--dry-run"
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
    if first == "/?" || first == "/help" {
        return false;
    }
    if first == "--lld-proxy" || first == "-flavor" || first == "-o" {
        return true;
    }
    if first.starts_with('@')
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
    if cfg!(windows) && first.starts_with('/') && first.len() > 1 {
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

/// Forwards linker invocations transparently to the active toolchain's `rust-lld(.exe)`.
pub fn run_lld_proxy(args: &[String]) -> i32 {
    let fwd: &[String] = match args.first().map(|s| s.as_str()) {
        Some("--lld-proxy") => &args[1..],
        _ => args,
    };
    let Some((lld_path, host)) = resolve_active_rust_lld() else {
        eprintln!("rust_boost --lld-proxy: could not locate rust-lld or system lld for active toolchain");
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
        let flavor = if host.contains("apple-darwin") {
            "darwin"
        } else if host.contains("windows-gnu")
            || host.contains("windows-gnullvm")
            || host.contains("linux")
            || host.contains("freebsd")
            || host.contains("netbsd")
            || fwd
                .iter()
                .any(|a| a.starts_with("-Wl,") || a.starts_with("-m") || a == "-o")
        {
            "gnu"
        } else {
            "link"
        };
        cmd.arg("-flavor").arg(flavor);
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


fn path_in_defender_exclusions(path: &Path, excls: &[String]) -> bool {
    let target = path.to_string_lossy().replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase();
    if target.is_empty() { return false; }
    excls.iter().any(|e| {
        let ex = e.trim().strip_prefix(r"\\?\").unwrap_or(e.trim())
            .replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase();
        !ex.is_empty() && target.strip_prefix(&ex).is_some_and(|r| r.is_empty() || r.starts_with('\\'))
    })
}

fn probe_defender_excluded(cargo_cfg: &Path) -> bool {
    cargo_cfg.parent()
        .is_some_and(|par| read_defender_exclusions_status().is_ok_and(|excls| path_in_defender_exclusions(par, &excls)))
}

pub fn detect_avx512_v4() -> bool {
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
    #[cfg(target_arch = "x86_64")]
    {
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
    #[cfg(target_arch = "aarch64")]
    {
        let _ = (isa, avx512);
        if std::arch::is_aarch64_feature_detected!("aes")
            && std::arch::is_aarch64_feature_detected!("sha2")
        {
            "aarch64-crypto"
        } else {
            "aarch64-neon"
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (isa, avx512);
        std::env::consts::ARCH
    }
}

/// Probes the current 64-bit PC without hardcoding any user path or host triple.
pub fn probe_rust_boost_host(config_path: Option<&Path>) -> RustBoostAudit {
    let rustc = active_rustc_bin();
    let rustc_v = run_quiet_stdout(&rustc, &["--version"]).unwrap_or_default();
    let rustc_present = !rustc_v.is_empty();
    let (sysroot, host_triple) = if rustc_present {
        active_rustc_sysroot_and_host()
    } else {
        (String::new(), default_host_triple_for_target().to_string())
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
    let sysroot_lld = bin_dir.join(exe_name("rust-lld"));
    let resolved_lld = if !sysroot.is_empty() && sysroot_lld.is_file() {
        Some(sysroot_lld)
    } else {
        find_system_lld_on_path()
    };
    let rust_lld_available = resolved_lld.is_some();
    let rust_lld_path = resolved_lld
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();

    let prof_path = bin_dir.join(exe_name("llvm-profdata"));
    let llvm_profdata_available = !sysroot.is_empty() && prof_path.is_file();
    let objdump_path = bin_dir.join(exe_name("llvm-objdump"));
    let llvm_objdump_available = !sysroot.is_empty() && objdump_path.is_file();

    let sccache_bin = if find_exe_on_path(&exe_name("sccache")).is_some() {
        "sccache".to_string()
    } else {
        find_in_cargo_bin("sccache")
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| "sccache".to_string())
    };
    let sccache_available = run_quiet_stdout(&sccache_bin, &["--version"]).is_some();
    let cargo_bin = active_cargo_bin();
    let nextest_available = run_quiet_stdout(&cargo_bin, &["nextest", "--version"]).is_some();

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

pub fn print_cli_err(json: bool, tag: &str, msg: &str) {
    if json {
        println!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(msg));
    } else {
        eprintln!("{tag}|{msg}");
    }
}

pub fn maybe_pause(should_pause: bool) {
    if should_pause {
        use std::io::Write as _;
        print!("\nPress Enter to exit...");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
    }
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
    let exe = dir.join(format!("rust_boost_probe_{pid}_{stamp}{}", std::env::consts::EXE_SUFFIX));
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
                Ok(st) => Err(format!("smoke-link binary failed to execute ({st})")),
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
    if cfg!(windows) {
        let _ = fs::remove_file(&pdb);
    }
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

fn strip_toml_inline_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_dq = false;
    let mut in_sq = false;
    let mut esc = false;
    for i in 0..bytes.len() {
        let b = bytes[i];
        if in_dq {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_dq = false;
            }
        } else if in_sq {
            if b == b'\'' {
                in_sq = false;
            }
        } else if b == b'"' {
            in_dq = true;
        } else if b == b'\'' {
            in_sq = true;
        } else if b == b'#' {
            return line[..i].trim();
        }
    }
    line.trim()
}

fn toml_key_name(line: &str) -> Option<&str> {
    let stripped = strip_toml_inline_comment(line);
    if stripped.is_empty() || stripped.starts_with('[') {
        return None;
    }
    let eq = stripped.find('=')?;
    let raw = stripped[..eq].trim();
    let unq = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| raw.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
        .unwrap_or(raw);
    if unq.is_empty() { None } else { Some(unq) }
}

fn normalize_target_section_header(line: &str) -> Option<String> {
    let t = strip_toml_inline_comment(line);
    if t.starts_with("[[") {
        return None;
    }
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

fn strip_lld_specific_flags(flags: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(flags.len());
    let mut i = 0usize;
    while i < flags.len() {
        if flags[i] == "-C" {
            if let Some(next) = flags.get(i + 1) {
                if next.starts_with("linker-flavor=") || next.starts_with("linker-features=") {
                    i += 2;
                    continue;
                }
            }
        }
        out.push(flags[i].clone());
        i += 1;
    }
    out
}

fn is_ephemeral_exe_path(p: &Path) -> bool {
    let norm = p.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    let tmp = std::env::temp_dir()
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase();
    norm.contains("/target/debug/")
        || norm.contains("/target/release/")
        || norm.contains("/target/fast-rel/")
        || (!tmp.is_empty() && norm.starts_with(&tmp))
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
            p.replace('\\', "/").replace('"', "\\\""),
            MANAGED_TAG
        )
    });

    let mut lines: Vec<String> = if clean.is_empty() {
        Vec::new()
    } else {
        clean.lines().map(|l| l.to_string()).collect()
    };

    let mut build_pos: Option<usize> = None;
    let mut build_has_jobs = false;
    let mut target_pos: Option<usize> = None;
    let mut target_has_linker = false;
    let mut target_has_flags = false;
    let mut in_build = false;
    let mut in_target = false;
    for (idx, line) in lines.iter().enumerate() {
        let t = strip_toml_inline_comment(line);
        if t.starts_with('[') && t.ends_with(']') {
            in_build = t == "[build]";
            in_target = normalize_target_section_header(t).as_deref() == Some(target_triple);
            if in_build {
                build_pos = Some(idx);
            }
            if in_target {
                target_pos = Some(idx);
            }
            continue;
        }
        let Some(key) = toml_key_name(line) else {
            continue;
        };
        if in_build && key == "jobs" {
            build_has_jobs = true;
        }
        if in_target {
            if key == "linker" {
                target_has_linker = true;
            }
            if key == "rustflags" {
                target_has_flags = true;
            }
        }
    }

    let safe_flags = if target_has_linker && !target_has_flags {
        strip_lld_specific_flags(rustflags)
    } else {
        rustflags.to_vec()
    };
    let flags_line = if safe_flags.is_empty() {
        None
    } else {
        Some(format!(
            "rustflags = {}  {}",
            toml_string_array(&safe_flags),
            MANAGED_TAG
        ))
    };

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

    let has_build = build_pos.is_some();
    let has_target = target_pos.is_some();

    if let Some(pos) = build_pos {
        if !build_has_jobs {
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

pub fn base_gc_flags_for_host(host_triple: &str) -> Vec<String> {
    if host_triple.contains("windows-msvc") {
        vec![
            "-C".to_string(),
            "link-arg=/OPT:REF".to_string(),
            "-C".to_string(),
            "link-arg=/OPT:ICF".to_string(),
        ]
    } else if host_triple.contains("apple-darwin") {
        vec!["-C".to_string(), "link-arg=-Wl,-dead_strip".to_string()]
    } else {
        vec!["-C".to_string(), "link-arg=-Wl,--gc-sections".to_string()]
    }
}

pub fn lld_flavor_for_host(host_triple: &str) -> &'static str {
    if host_triple.contains("windows-msvc") {
        "linker-flavor=lld-link"
    } else if host_triple.contains("apple-darwin") {
        "linker-flavor=ld64.lld"
    } else {
        "linker-flavor=gnu-lld"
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
    let mut lld_mode = if host.contains("windows-msvc") {
        "msvc-baseline".to_string()
    } else if host.contains("apple-darwin") {
        "darwin-baseline".to_string()
    } else {
        "gnu-baseline".to_string()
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

        // Tier 2: Dynamic zero-toolchain-path `rust_boost` LLD proxy (skip ephemeral target/ or temp binaries).
        if !lld_verified {
            let mut proxy_candidates = Vec::new();
            let rb_bin = exe_name("rust_boost");
            if find_exe_on_path(&rb_bin).is_some() {
                proxy_candidates.push(rb_bin);
            }
            if let Ok(cur) = std::env::current_exe() {
                if !is_ephemeral_exe_path(&cur) {
                    let s = cur.to_string_lossy().to_string();
                    if !proxy_candidates.iter().any(|c| c.eq_ignore_ascii_case(&s)) {
                        proxy_candidates.push(s);
                    }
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

        // Tier 3: Direct sysroot `rust-lld(.exe)`.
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
            fallback_note = "rust-lld not bundled in sysroot; using host linker".to_string();
        }
    }

    // Tier 4: Host default linker baseline verification.
    if !lld_verified {
        match verify_rustc_flags_smoke_link(&base_flags) {
            Ok(ms) => smoke_ms = ms,
            Err(e) => return Err(format!("baseline smoke-link failed: {e}")),
        }
    }

    let existing = if config_path.is_file() {
        fs::read_to_string(config_path)
            .map_err(|e| format!("read {}: {e}", config_path.display()))?
    } else {
        String::new()
    };
    let (merged, preserved) =
        merge_cargo_config_toml_ex(&existing, &host, jobs, lld_selected.as_deref(), &base_flags);
    if !preserved.is_empty() {
        let pnote = format!("preserved existing unmanaged keys: {}", preserved.join(", "));
        if fallback_note.is_empty() {
            fallback_note = pnote;
        } else {
            fallback_note.push_str("; ");
            fallback_note.push_str(&pnote);
        }
    }
    if opts.dry_run {
        return Ok(RustBoostApplyReport {
            config_path: config_path.to_string_lossy().to_string(),
            host_triple: host,
            backup_created: false,
            backup_path: String::new(),
            lld_requested: opts.use_lld,
            lld_verified,
            lld_mode,
            smoke_link_ms: smoke_ms,
            jobs_applied: jobs,
            target_cpu_mode,
            fallback_note,
            dry_run: true,
            preview_toml: merged,
        });
    }

    if let Some(parent) = config_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
    }
    let (backup_created, backup_path) = backup_cargo_config_once(config_path)?;
    fs::write(config_path, &merged).map_err(|e| {
        format!(
            "write {} (check file permissions / read-only flag): {e}",
            config_path.display()
        )
    })?;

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
        dry_run: false,
        preview_toml: String::new(),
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
                        if txt.lines().any(|l| toml_key_name(l) == Some("rustflags")) {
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

fn push_check(checks: &mut Vec<DoctorItem>, level: &'static str, code: &'static str, msg: String) {
    checks.push(DoctorItem { level, code, message: msg });
}

fn inspect_project_cargo_toml(project_dir: &Path, checks: &mut Vec<DoctorItem>) {
    let manifest = project_dir.join("Cargo.toml");
    let Ok(txt) = fs::read_to_string(&manifest) else {
        return;
    };
    let mut section = String::new();
    let mut edition = String::new();
    let mut dev_debug = false;
    let mut rel_lto = false;
    for raw in txt.lines() {
        let t = strip_toml_inline_comment(raw);
        if t.starts_with('[') && t.ends_with(']') {
            section = t.to_string();
            continue;
        }
        let Some(k) = toml_key_name(raw) else { continue };
        if (section == "[package]" || section == "[workspace.package]") && k == "edition" {
            if let Some(eq) = t.find('=') {
                edition = t[eq + 1..].trim().trim_matches('"').to_string();
            }
        } else if section == "[profile.dev]" && (k == "debug" || k == "split-debuginfo") {
            dev_debug = true;
        } else if section == "[profile.release]" && k == "lto" {
            rel_lto = true;
        }
    }
    if !edition.is_empty() {
        push_check(checks, "OK", "cargo_edition", format!("Cargo.toml edition={edition}"));
    }
    if dev_debug {
        push_check(checks, "OK", "profile_dev_debug", "Cargo.toml configures [profile.dev] debug/split-debuginfo".to_string());
    } else {
        push_check(checks, "TIP", "profile_dev_debug", "Consider debug=\"line-tables-only\" in [profile.dev] for faster incremental links".to_string());
    }
    if rel_lto {
        push_check(checks, "OK", "profile_release_lto", "Cargo.toml configures [profile.release] lto".to_string());
    } else {
        push_check(checks, "TIP", "profile_release_lto", "Consider lto=\"thin\" in [profile.release] for better release speed/size".to_string());
    }
    if project_dir.join("rust-toolchain.toml").is_file() || project_dir.join("rust-toolchain").is_file() {
        push_check(checks, "OK", "rust_toolchain_pin", "rust-toolchain pin detected".to_string());
    }
}

/// Runs structured environment diagnostics for humans, CI scripts, and AI coding agents.
pub fn inspect_rust_boost_doctor(project_dir: &Path, config_path: Option<&Path>) -> RustBoostDoctorReport {
    let audit = probe_rust_boost_host(config_path);
    let global_cfg = PathBuf::from(&audit.cargo_config_path);
    let mut checks = Vec::new();
    if audit.rustc_present {
        push_check(&mut checks, "OK", "rustc", format!("rustc: {} ({})", audit.rustc_version, audit.host_triple));
    } else {
        push_check(&mut checks, "WARN", "rustc", "rustc not found in PATH — install Rust via rustup.rs".to_string());
    }
    if audit.rust_lld_available {
        push_check(&mut checks, "OK", "lld", format!("LLD linker available: {}", audit.rust_lld_path));
    } else {
        push_check(&mut checks, "WARN", "lld", "rust-lld missing — host fallback linker will be used".to_string());
    }
    if audit.llvm_objdump_available && audit.llvm_profdata_available {
        push_check(&mut checks, "OK", "llvm_tools", "llvm-tools present (llvm-objdump + llvm-profdata)".to_string());
    } else {
        push_check(&mut checks, "TIP", "llvm_tools", "Install llvm-tools for PGO & measure disassembly: rustup component add llvm-tools".to_string());
    }
    if audit.rust_boost_active {
        push_check(&mut checks, "OK", "config_active", format!("RustBoost active in {}", audit.cargo_config_path));
    } else {
        push_check(&mut checks, "TIP", "config_active", "RustBoost not yet applied — run: rust_boost apply".to_string());
    }
    let shadows = find_shadowing_project_cargo_configs(project_dir, &global_cfg);
    if shadows.is_empty() {
        push_check(&mut checks, "OK", "shadow_config", "No project .cargo/config.toml shadowing global rustflags".to_string());
    } else {
        for p in shadows {
            push_check(&mut checks, "WARN", "shadow_config", format!("Local config shadows global rustflags: {}", strip_verbatim_prefix(&p)));
        }
    }
    let target_env = format!("CARGO_TARGET_{}_RUSTFLAGS", audit.host_triple.to_ascii_uppercase().replace('-', "_"));
    for env_key in ["RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", target_env.as_str(), "RUSTC_WRAPPER", "CARGO_BUILD_JOBS"] {
        if let Ok(val) = std::env::var(env_key) {
            if !val.trim().is_empty() {
                let (lvl, msg) = if env_key == "RUSTC_WRAPPER" || env_key == "CARGO_BUILD_JOBS" {
                    ("OK", format!("Environment variable {env_key} is active"))
                } else {
                    ("WARN", format!("Environment variable {env_key} is set and overrides config.toml rustflags"))
                };
                push_check(&mut checks, lvl, "env_override", msg);
            }
        }
    }
    if audit.cargo_config_path.contains(' ') {
        push_check(&mut checks, "TIP", "cargo_home_spaces", format!("Cargo config path contains spaces ({}); RustBoost quotes paths safely", audit.cargo_config_path));
    }
    if let Some(cfg_dir) = global_cfg.parent() {
        if cfg_dir.is_dir() && fs::metadata(cfg_dir).map(|m| m.permissions().readonly()).unwrap_or(false) {
            push_check(&mut checks, "WARN", "cargo_home_readonly", format!("{} appears read-only", cfg_dir.display()));
        }
    }
    if cfg!(windows) {
        let def_excls = read_defender_exclusions_status().unwrap_or_default();
        if audit.defender_excluded {
            push_check(&mut checks, "OK", "defender_cargo", "Windows Defender excludes .cargo directory".to_string());
        } else {
            push_check(&mut checks, "TIP", "defender_cargo", "Defender may scan .cargo — generate script: rust_boost defender-script .".to_string());
        }
        let tgt = project_dir.join("target");
        if tgt.is_dir() {
            let tgt_resolved = fs::canonicalize(&tgt).unwrap_or(tgt);
            if path_in_defender_exclusions(&tgt_resolved, &def_excls) {
                push_check(&mut checks, "OK", "defender_target", "Windows Defender excludes project target\\".to_string());
            } else {
                push_check(&mut checks, "TIP", "defender_target", "Project target\\ not excluded from Defender scans".to_string());
            }
        }
    }
    let topo_msg = if audit.topology.is_hybrid {
        format!("Hybrid CPU: {} ({}P / {}E threads) | safe jobs={}", audit.topology.cpu_brand.trim(), audit.topology.p_core_threads, audit.topology.e_core_threads, audit.recommended_jobs)
    } else {
        format!("Uniform CPU: {} ({} phys / {} logical) | safe jobs={}", audit.topology.cpu_brand.trim(), audit.topology.physical_cores, audit.logical_cpus, audit.recommended_jobs)
    };
    push_check(&mut checks, "OK", "cpu_topology", topo_msg);
    push_check(&mut checks, "OK", "isa_tier", format!("Host ISA tier: {} (avx512={})", audit.isa_tier, audit.avx512));
    if audit.total_ram_gb > 0 && audit.total_ram_gb < 12 && audit.logical_cpus >= 8 {
        push_check(&mut checks, "WARN", "low_ram", format!("Low RAM ({} GiB) for {} CPUs — keep jobs={} to avoid link OOM thrashing", audit.total_ram_gb, audit.logical_cpus, audit.recommended_jobs));
    }
    inspect_project_cargo_toml(project_dir, &mut checks);
    if audit.sccache_available {
        push_check(&mut checks, "OK", "sccache", "sccache detected (cross-project build cache available)".to_string());
    } else {
        push_check(&mut checks, "TIP", "sccache", "Optional: install sccache for shared rustc artifact caching".to_string());
    }
    if audit.nextest_available {
        push_check(&mut checks, "OK", "nextest", "cargo-nextest detected".to_string());
    } else {
        push_check(&mut checks, "TIP", "nextest", "Optional: install cargo-nextest for faster parallel test runs".to_string());
    }
    RustBoostDoctorReport { audit, checks }
}

/// Runs a comprehensive developer environment diagnostic (`rust_boost doctor`).
pub fn run_rust_boost_doctor(project_dir: &Path, config_path: Option<&Path>) -> String {
    let rep = inspect_rust_boost_doctor(project_dir, config_path);
    let mut s = String::with_capacity(1024);
    let _ = writeln!(s, "=== RustBoost v{} Doctor ===", RUST_BOOST_VERSION);
    for c in &rep.checks {
        let _ = writeln!(s, "[{:<4}] {}", c.level, c.message);
    }
    s
}

/// Writes a CI-safe, zero-absolute-path `<project_dir>/.cargo/config.toml` for all 64-bit PC targets.
pub fn init_project_cargo_config_ex(project_dir: &Path, v3: bool, dry_run: bool) -> Result<String, String> {
    let cfg_dir = project_dir.join(".cargo");
    let cfg_path = cfg_dir.join("config.toml");
    let existing = if cfg_path.is_file() {
        fs::read_to_string(&cfg_path)
            .map_err(|e| format!("read {}: {e}", cfg_path.display()))?
    } else {
        String::new()
    };
    let clean = strip_rust_boost_managed_toml(&existing);
    let mut existing_targets = Vec::new();
    for line in clean.lines() {
        if let Some(t) = normalize_target_section_header(line) {
            existing_targets.push(t);
        }
    }
    let targets = [
        "x86_64-pc-windows-msvc",
        "x86_64-pc-windows-gnu",
        "aarch64-pc-windows-msvc",
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
        "x86_64-apple-darwin",
    ];
    let mut block = String::new();
    for tr in targets {
        if existing_targets.iter().any(|e| e == tr) {
            continue;
        }
        let mut flags = base_gc_flags_for_host(tr);
        if v3 && tr.starts_with("x86_64-") {
            flags.push("-C".to_string());
            flags.push("target-cpu=x86-64-v3".to_string());
        }
        if !block.is_empty() {
            block.push('\n');
        }
        let _ = writeln!(block, "[target.{tr}]");
        let _ = writeln!(block, "rustflags = {}  {}", toml_string_array(&flags), MANAGED_TAG);
    }

    let mut out = clean;
    if !block.is_empty() {
        if !out.is_empty() {
            out.push('\n');
        }
        let _ = writeln!(out, "{MANAGED_BEGIN}");
        let _ = writeln!(out, "# CI-safe portable 64-bit PC settings (zero absolute paths)");
        out.push_str(&block);
        let _ = writeln!(out, "{MANAGED_END}");
    }
    if dry_run {
        return Ok(format!("DRY_RUN {}\n\n{out}", cfg_path.display()));
    }
    fs::create_dir_all(&cfg_dir)
        .map_err(|e| format!("create dir {}: {e}", cfg_dir.display()))?;
    fs::write(&cfg_path, &out).map_err(|e| format!("write {}: {e}", cfg_path.display()))?;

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

pub fn init_project_cargo_config(project_dir: &Path, v3: bool) -> Result<String, String> {
    init_project_cargo_config_ex(project_dir, v3, false)
}

pub fn format_audit_json(a: &RustBoostAudit) -> String {
    format!(
        "{{\"version\":\"{}\",\"rustc_present\":{},\"rustc_version\":\"{}\",\"host_triple\":\"{}\",\"sysroot\":\"{}\",\"rust_lld_available\":{},\"rust_lld_path\":\"{}\",\"llvm_profdata_available\":{},\"llvm_objdump_available\":{},\"sccache_available\":{},\"nextest_available\":{},\"is_hybrid\":{},\"cpu_brand\":\"{}\",\"physical_cores\":{},\"p_core_threads\":{},\"e_core_threads\":{},\"isa_tier\":\"{}\",\"avx2\":{},\"fma\":{},\"bmi2\":{},\"avx512\":{},\"popcnt\":{},\"logical_cpus\":{},\"total_ram_gb\":{},\"recommended_jobs\":{},\"cargo_config_path\":\"{}\",\"cargo_config_exists\":{},\"rust_boost_active\":{},\"defender_excluded\":{}}}\n",
        json_escape(RUST_BOOST_VERSION), a.rustc_present, json_escape(&a.rustc_version),
        json_escape(&a.host_triple), json_escape(&a.sysroot), a.rust_lld_available,
        json_escape(&a.rust_lld_path), a.llvm_profdata_available, a.llvm_objdump_available,
        a.sccache_available, a.nextest_available, a.topology.is_hybrid,
        json_escape(a.topology.cpu_brand.trim()), a.topology.physical_cores,
        a.topology.p_core_threads, a.topology.e_core_threads, json_escape(&a.isa_tier),
        a.isa.avx2, a.isa.fma, a.isa.bmi2, a.avx512, a.isa.popcnt, a.logical_cpus,
        a.total_ram_gb, a.recommended_jobs, json_escape(&a.cargo_config_path),
        a.cargo_config_exists, a.rust_boost_active, a.defender_excluded
    )
}

pub fn format_doctor_json(d: &RustBoostDoctorReport) -> String {
    let mut items = String::new();
    for (i, c) in d.checks.iter().enumerate() {
        if i > 0 { items.push(','); }
        let _ = write!(
            items,
            "{{\"level\":\"{}\",\"code\":\"{}\",\"message\":\"{}\"}}",
            json_escape(c.level), json_escape(c.code), json_escape(&c.message)
        );
    }
    format!(
        "{{\"version\":\"{}\",\"host_triple\":\"{}\",\"isa_tier\":\"{}\",\"recommended_jobs\":{},\"checks\":[{}]}}\n",
        json_escape(RUST_BOOST_VERSION), json_escape(&d.audit.host_triple),
        json_escape(&d.audit.isa_tier), d.audit.recommended_jobs, items
    )
}

pub fn format_apply_json(r: &RustBoostApplyReport) -> String {
    format!(
        "{{\"version\":\"{}\",\"dry_run\":{},\"config_path\":\"{}\",\"host_triple\":\"{}\",\"backup_created\":{},\"backup_path\":\"{}\",\"lld_requested\":{},\"lld_verified\":{},\"lld_mode\":\"{}\",\"smoke_link_ms\":{},\"jobs_applied\":{},\"target_cpu_mode\":\"{}\",\"fallback_note\":\"{}\",\"preview_toml\":\"{}\"}}\n",
        json_escape(RUST_BOOST_VERSION), r.dry_run, json_escape(&r.config_path),
        json_escape(&r.host_triple), r.backup_created, json_escape(&r.backup_path),
        r.lld_requested, r.lld_verified, json_escape(&r.lld_mode), r.smoke_link_ms,
        r.jobs_applied, json_escape(&r.target_cpu_mode), json_escape(&r.fallback_note),
        json_escape(&r.preview_toml)
    )
}

pub fn format_egraph_json(r: &RustBoostEgraphResult) -> String {
    format!(
        "{{\"version\":\"{}\",\"cost_model\":\"{}\",\"orig_expr\":\"{}\",\"opt_expr\":\"{}\",\"cost_before\":{},\"cost_after\":{},\"saved_pct\":{:.2},\"eclasses\":{},\"enodes\":{},\"equiv_space_log2\":{:.2},\"iters\":{},\"cert_method\":\"{}\",\"cert_ok\":{}}}\n",
        json_escape(RUST_BOOST_VERSION), json_escape(&r.cost_model), json_escape(&r.orig_expr),
        json_escape(&r.opt_expr), r.cost_before, r.cost_after, r.saved_pct, r.eclasses,
        r.enodes, r.equiv_space_log2, r.iters, json_escape(&r.cert_method), r.cert_ok
    )
}

pub fn format_bench_json(b: &ExtremeMathBench) -> String {
    format!(
        "{{\"version\":\"{}\",\"rsqrt_8x_speedup_x\":{:.4},\"rsqrt_max_rel_err\":{:.6e},\"asinh_8x_speedup_x\":{:.4},\"asinh_max_abs_err\":{:.6e},\"exp_8x_speedup_x\":{:.4},\"exp_max_rel_err\":{:.6e},\"bmi2_morton_speedup_x\":{:.4},\"fastmod_div_free_speedup_x\":{:.4},\"fastmod_exact_ok\":{},\"zero_false_sharing_align64\":{},\"pcore_threads_used\":{},\"pcore_pool_ms\":{:.3},\"math_throughput_mops\":{:.2}}}\n",
        json_escape(RUST_BOOST_VERSION), b.rsqrt_8x_speedup_x, b.rsqrt_max_rel_err,
        b.asinh_8x_speedup_x, b.asinh_max_abs_err, b.exp_8x_speedup_x, b.exp_max_rel_err,
        b.bmi2_morton_speedup_x, b.fastmod_div_free_speedup_x, b.fastmod_exact_ok,
        b.zero_false_sharing_align64, b.pcore_threads_used, b.pcore_pool_ms, b.math_throughput_mops
    )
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

/// Writes a portable 2-step PGO script (`.ps1` on Windows, `.sh` on POSIX).
pub fn export_pgo_script(project_dir: &Path) -> Result<String, String> {
    fs::create_dir_all(project_dir)
        .map_err(|e| format!("create dir {}: {e}", project_dir.display()))?;
    #[cfg(windows)]
    {
        let out = project_dir.join("run_rust_boost_pgo.ps1");
        let script = format!(
            "# RustBoost v{ver} Portable PGO Script (Windows x64/ARM64)\n\
             param([string]$BinName = \"\")\n\
             $ErrorActionPreference = 'Stop'\n\
             $rustc = if ($env:RUSTC) {{ $env:RUSTC }} else {{ 'rustc' }}\n\
             $sysroot = (& $rustc --print sysroot).Trim()\n\
             $vv = & $rustc -vV\n\
             $hostLine = ($vv | Where-Object {{ $_ -match '^host:\\s*' }} | Select-Object -First 1)\n\
             $triple = if ($hostLine) {{ ($hostLine -replace '^host:\\s*', '').Trim() }} else {{ 'x86_64-pc-windows-msvc' }}\n\
             $profdata = Join-Path $sysroot \"lib\\rustlib\\$triple\\bin\\llvm-profdata.exe\"\n\
             if (-not (Test-Path $profdata)) {{\n\
                 throw \"llvm-profdata.exe not found at $profdata. Run: rustup component add llvm-tools\"\n\
             }}\n\
             $pgoDir = Join-Path (Get-Location) 'target\\pgo-data'\n\
             if (Test-Path $pgoDir) {{ Remove-Item -Recurse -Force $pgoDir }}\n\
             New-Item -ItemType Directory -Force -Path $pgoDir | Out-Null\n\
             $sep = [string][char]0x1f\n\
             $env:CARGO_ENCODED_RUSTFLAGS = (@('-C', 'target-cpu=native', '-C', \"profile-generate=$pgoDir\") -join $sep)\n\
             if ($BinName) {{\n\
                 cargo build --release --bin $BinName\n\
                 Write-Host \"Run your representative workload with: target\\release\\$BinName.exe <args>\" -ForegroundColor Cyan\n\
             }} else {{\n\
                 cargo build --release\n\
                 Write-Host \"Run your representative workload binaries now to emit .profraw files in $pgoDir\" -ForegroundColor Cyan\n\
             }}\n\
             Read-Host \"Press Enter after completing your workload run\"\n\
             $raws = Get-ChildItem -Path $pgoDir -Filter '*.profraw' -Recurse -ErrorAction SilentlyContinue\n\
             if (-not $raws) {{\n\
                 throw \"No .profraw files found in $pgoDir — run your instrumented binary before merging.\"\n\
             }}\n\
             $merged = Join-Path $pgoDir 'merged.profdata'\n\
             & $profdata merge -o $merged $pgoDir\n\
             $env:CARGO_ENCODED_RUSTFLAGS = (@('-C', 'target-cpu=native', '-C', \"profile-use=$merged\") -join $sep)\n\
             if ($BinName) {{ cargo build --release --bin $BinName }} else {{ cargo build --release }}\n\
             Write-Host \"PGO rebuild complete using $merged\" -ForegroundColor Green\n",
            ver = RUST_BOOST_VERSION
        );
        fs::write(&out, script).map_err(|e| format!("write {}: {e}", out.display()))?;
        Ok(out.to_string_lossy().to_string())
    }
    #[cfg(not(windows))]
    {
        let out = project_dir.join("run_rust_boost_pgo.sh");
        let script = format!(
            "#!/usr/bin/env bash\n\
             # RustBoost v{ver} Portable PGO Script (Linux/macOS 64-bit)\n\
             set -euo pipefail\n\
             BIN_NAME=\"${{1:-}}\"\n\
             RUSTC_BIN=\"${{RUSTC:-rustc}}\"\n\
             SYSROOT=\"$(\"$RUSTC_BIN\" --print sysroot)\"\n\
             TRIPLE=\"$(\"$RUSTC_BIN\" -vV | awk '/^host:/ {{print $2}}')\"\n\
             PROFDATA=\"$SYSROOT/lib/rustlib/$TRIPLE/bin/llvm-profdata\"\n\
             if [[ ! -x \"$PROFDATA\" ]]; then\n\
               echo \"llvm-profdata not found at $PROFDATA. Run: rustup component add llvm-tools\" >&2\n\
               exit 1\n\
             fi\n\
             PGO_DIR=\"$(pwd)/target/pgo-data\"\n\
             rm -rf \"$PGO_DIR\" && mkdir -p \"$PGO_DIR\"\n\
             SEP=$'\\x1f'\n\
             export CARGO_ENCODED_RUSTFLAGS=\"-C${{SEP}}target-cpu=native${{SEP}}-C${{SEP}}profile-generate=$PGO_DIR\"\n\
             if [[ -n \"$BIN_NAME\" ]]; then cargo build --release --bin \"$BIN_NAME\"; else cargo build --release; fi\n\
             read -r -p \"Run your representative workload, then press Enter...\" _\n\
             if ! find \"$PGO_DIR\" -name '*.profraw' | grep -q .; then\n\
               echo \"No .profraw files found in $PGO_DIR\" >&2\n\
               exit 1\n\
             fi\n\
             MERGED=\"$PGO_DIR/merged.profdata\"\n\
             \"$PROFDATA\" merge -o \"$MERGED\" \"$PGO_DIR\"\n\
             export CARGO_ENCODED_RUSTFLAGS=\"-C${{SEP}}target-cpu=native${{SEP}}-C${{SEP}}profile-use=$MERGED\"\n\
             if [[ -n \"$BIN_NAME\" ]]; then cargo build --release --bin \"$BIN_NAME\"; else cargo build --release; fi\n\
             echo \"PGO rebuild complete using $MERGED\"\n",
            ver = RUST_BOOST_VERSION
        );
        fs::write(&out, script).map_err(|e| format!("write {}: {e}", out.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(meta) = fs::metadata(&out) {
                let mut perms = meta.permissions();
                perms.set_mode(0o755);
                let _ = fs::set_permissions(&out, perms);
            }
        }
        Ok(out.to_string_lossy().to_string())
    }
}

/// Writes an auditable Windows Defender exclusion script (never silently modifies Defender).
pub fn export_defender_script(project_dir: &Path) -> Result<String, String> {
    fs::create_dir_all(project_dir)
        .map_err(|e| format!("create dir {}: {e}", project_dir.display()))?;
    let out = project_dir.join("add_rust_defender_exclusions.ps1");
    let script = format!(
        "\u{FEFF}# RustBoost v{ver} Auditable Windows Defender Exclusion Script\n\
         # Run in an elevated PowerShell prompt ONLY if you trust the excluded Rust directories.\n\
         param([switch]$Revert)\n\
         $ErrorActionPreference = 'Stop'\n\
         $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)\n\
         if (-not $isAdmin) {{ throw 'Run this script in an elevated (Administrator) PowerShell prompt.' }}\n\
         if (-not (Get-Command Add-MpPreference -ErrorAction SilentlyContinue)) {{ throw 'Windows Defender cmdlets unavailable.' }}\n\
         $cargoHome = if ($env:CARGO_HOME) {{ $env:CARGO_HOME }} else {{ Join-Path $env:USERPROFILE '.cargo' }}\n\
         $rustupHome = if ($env:RUSTUP_HOME) {{ $env:RUSTUP_HOME }} else {{ Join-Path $env:USERPROFILE '.rustup' }}\n\
         $paths = @(\n\
             $cargoHome,\n\
             $rustupHome,\n\
             (Join-Path (Get-Location) 'target')\n\
         )\n\
         foreach ($p in $paths) {{\n\
             if ($p -and (Test-Path -LiteralPath $p)) {{\n\
                 try {{\n\
                     if ($Revert) {{\n\
                         Write-Host \"Removing Defender exclusion: $p\" -ForegroundColor Yellow\n\
                         Remove-MpPreference -ExclusionPath $p\n\
                     }} else {{\n\
                         Write-Host \"Adding Defender exclusion: $p\" -ForegroundColor Cyan\n\
                         Add-MpPreference -ExclusionPath $p\n\
                     }}\n\
                 }} catch {{ Write-Warning \"Defender update failed for $p : $_\" }}\n\
             }}\n\
         }}\n\
         Write-Host \"Done. Verify with: (Get-MpPreference).ExclusionPath\" -ForegroundColor Green\n",
        ver = RUST_BOOST_VERSION
    );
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
        assert_eq!(recommended_jobs_for_host(32, 64), 32);
        assert_eq!(recommended_jobs_for_host(64, 128), 32);
        assert_eq!(recommended_jobs_for_host(1, 8), 1);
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

    #[test]
    fn toml_inline_comments_exact_keys_and_custom_linker_safety() {
        let existing = "\
[build] # user comment
jobs_custom = 1
[target.\"x86_64-pc-windows-msvc\"] # win target
linker = \"my-ld.exe\"
linker-flavor = \"msvc\"
";
        let flags = vec![
            "-C".to_string(),
            "linker-features=+lld".to_string(),
            "-C".to_string(),
            "linker-flavor=lld-link".to_string(),
            "-C".to_string(),
            "link-arg=/OPT:REF".to_string(),
        ];
        let (merged, preserved) = merge_cargo_config_toml_ex(
            existing,
            "x86_64-pc-windows-msvc",
            8,
            Some("rust_boost.exe"),
            &flags,
        );
        assert_eq!(merged.matches("[build]").count(), 1, "dup [build]:\n{merged}");
        assert_eq!(merged.matches("[target.").count(), 1, "dup [target]:\n{merged}");
        assert!(merged.contains("jobs = 8"), "jobs_custom must not block jobs:\n{merged}");
        assert!(merged.contains("linker = \"my-ld.exe\""));
        assert!(preserved.contains(&"linker"));
        assert!(!merged.contains("linker-flavor=lld-link"), "must strip LLD flavor when custom linker exists:\n{merged}");
        assert!(!merged.contains("linker-features=+lld"), "must strip LLD feature when custom linker exists:\n{merged}");
        assert!(merged.contains("/OPT:REF"));
    }

    #[test]
    fn cli_flags_cross_platform_helpers_ephemeral_and_json_work() {
        for flag in ["--json", "--dry-run", "--no-lld", "--v3", "--v4", "--native-cpu", "--quiet", "--with-itsec", "/?", "/help"] {
            assert!(is_known_cli_arg(flag), "missing known cli arg: {flag}");
            assert!(!is_lld_proxy_invocation(Some("rust_boost.exe"), &[flag.to_string()]));
        }
        assert!(base_gc_flags_for_host("x86_64-pc-windows-msvc").iter().any(|s| s.contains("/OPT:REF")));
        assert!(base_gc_flags_for_host("x86_64-unknown-linux-gnu").iter().any(|s| s.contains("--gc-sections")));
        assert!(base_gc_flags_for_host("aarch64-apple-darwin").iter().any(|s| s.contains("-dead_strip")));
        assert_eq!(lld_flavor_for_host("x86_64-pc-windows-msvc"), "linker-flavor=lld-link");
        assert_eq!(lld_flavor_for_host("aarch64-unknown-linux-gnu"), "linker-flavor=gnu-lld");
        assert_eq!(lld_flavor_for_host("aarch64-apple-darwin"), "linker-flavor=ld64.lld");

        assert!(is_ephemeral_exe_path(Path::new(r"C:\repo\target\debug\rust_boost.exe")));
        assert!(is_ephemeral_exe_path(Path::new("/repo/target/release/rust_boost")));
        assert!(!is_ephemeral_exe_path(Path::new(r"C:\Program Files\RustBoost\rust_boost.exe")));

        let dir = std::env::temp_dir().join(format!("rb_proj_dup_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join(".cargo")).expect("mkdir");
        fs::write(
            dir.join(".cargo/config.toml"),
            "[target.x86_64-pc-windows-msvc]\nrustflags = [\"-C\", \"opt-level=2\"]\n",
        ).expect("seed");
        init_project_cargo_config(&dir, true).expect("project init");
        let cfg = fs::read_to_string(dir.join(".cargo/config.toml")).expect("read");
        assert_eq!(cfg.matches("[target.x86_64-pc-windows-msvc]").count(), 1, "dup target:\n{cfg}");
        assert!(cfg.contains("[target.aarch64-apple-darwin]"));
        assert!(cfg.contains("[target.x86_64-unknown-linux-gnu]"));
        let _ = fs::remove_dir_all(&dir);

        let a = RustBoostAudit {
            rustc_present: true,
            rustc_version: "rustc 1.98.1 \"test\"".to_string(),
            host_triple: "x86_64-pc-windows-msvc".to_string(),
            cargo_config_path: r"C:\Users\me\.cargo\config.toml".to_string(),
            ..Default::default()
        };
        let aj = format_audit_json(&a);
        assert!(aj.starts_with('{') && aj.trim_end().ends_with('}'));
        assert!(aj.contains(r#"\"test\""#) && aj.contains(r#"C:\\Users\\me\\.cargo\\config.toml"#));
        let eg = run_egraph_superopt("((x * 1) + 0) + ((x * 1) + 0)", "fma").expect("eg");
        let ej = format_egraph_json(&eg);
        assert!(ej.contains("\"cert_ok\":true"));
    }
}
