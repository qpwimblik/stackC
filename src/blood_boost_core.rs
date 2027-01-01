//! BloodBooster v1.3.0 — Portable Blood Language Compatibility, `BLOOD_CPU` `SIGILL` Guard,
//! Dual-Blood (`anomalyco/blood` + `jkindrix/blood`) Discovery, Diagnostics & AI-Agent Core.
//!
//! Zero external crates, zero hardcoded user paths, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! Module `fan_out = 4`: `crate::deep_hw`, `crate::hyper_unreal_compat`,
//! `crate::hyperwin_math_compiler_opt`, `crate::rust_boost_core`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::deep_hw::{
    detect_cpu_topology, dir_size_bytes_bounded, query_total_ram_gb, query_total_ram_mb,
    read_defender_exclusions_status, run_quiet_stdout, CpuTopologyInfo,
};
use crate::hyper_unreal_compat::{probe_vs_and_sdk, VsToolchainInfo};
use crate::hyperwin_math_compiler_opt::{detect_host_cpu_isa_caps, HostCpuIsaCaps};
pub use crate::rust_boost_core::{
    active_rustc_bin, default_host_triple_for_target, detect_avx512_v4, exe_name, json_escape,
    maybe_pause, print_cli_err, recommended_jobs_for_host, resolve_active_rust_lld,
    verify_rustc_flags_smoke_link, DoctorItem,
};

pub const BLOOD_BOOSTER_VERSION: &str = "1.3.0";
const ENV_BACKUP_FILE: &str = "prev_env.txt";

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Clone, Debug, Default)]
pub struct BloodBoostAudit {
    pub blood_present: bool,
    pub blood_version: String,
    pub blood_path: String,
    pub bloodc_present: bool,
    pub bloodc_version: String,
    pub bloodc_path: String,
    pub clang_present: bool,
    pub clang_version: String,
    pub clang_major: u32,
    pub clang_path: String,
    pub lld_present: bool,
    pub lld_path: String,
    pub wasm_ld_present: bool,
    pub wasm_ld_path: String,
    pub llvm_objdump_present: bool,
    pub llvm_objdump_path: String,
    pub vs: VsToolchainInfo,
    pub host_triple: String,
    pub isa: HostCpuIsaCaps,
    pub avx512: bool,
    pub isa_tier: String,
    pub topology: CpuTopologyInfo,
    pub logical_cpus: usize,
    pub total_ram_gb: usize,
    pub recommended_jobs: usize,
    pub recommended_blood_cpu: String,
    pub sigill_risk_without_guard: bool,
    pub current_blood_cpu: String,
    pub current_blood_toolchain: String,
    pub cache_dir: String,
    pub cache_exists: bool,
    pub defender_excluded: bool,
    pub blood_booster_active: bool,
}

#[derive(Clone, Debug)]
pub struct BloodApplyOpts {
    pub cpu_mode: String,
    pub dry_run: bool,
    pub quiet: bool,
}

impl Default for BloodApplyOpts {
    fn default() -> Self {
        Self {
            cpu_mode: "auto".to_string(),
            dry_run: false,
            quiet: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct BloodApplyReport {
    pub blood_cpu_selected: String,
    pub cpu_mode: String,
    pub smoke_verified: bool,
    pub smoke_backend: String,
    pub smoke_ms: u128,
    pub env_file_path: String,
    pub user_env_updated: bool,
    pub dry_run: bool,
    pub preview_text: String,
    pub note: String,
}

#[derive(Clone, Debug, Default)]
pub struct BloodDoctorReport {
    pub audit: BloodBoostAudit,
    pub checks: Vec<DoctorItem>,
}

fn find_on_path(name: &str) -> Option<PathBuf> {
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

fn blood_home_bins() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(tc) = std::env::var("BLOOD_TOOLCHAIN") {
        let p = PathBuf::from(tc.trim());
        if !tc.trim().is_empty() {
            dirs.push(p.join("bin"));
            dirs.push(p);
        }
    }
    for k in ["USERPROFILE", "HOME"] {
        if let Ok(h) = std::env::var(k) {
            if !h.trim().is_empty() {
                dirs.push(PathBuf::from(h).join(".blood").join("bin"));
            }
        }
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            dirs.push(PathBuf::from(local).join("blood").join("bin"));
        }
    }
    dirs
}

fn llvm_candidate_bins(vs_path: &str) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if cfg!(windows) {
        dirs.push(PathBuf::from(r"C:\Program Files\LLVM\bin"));
        if !vs_path.trim().is_empty() {
            let vp = PathBuf::from(vs_path.trim());
            dirs.push(vp.join("VC").join("Tools").join("Llvm").join("x64").join("bin"));
            dirs.push(vp.join("VC").join("Tools").join("Llvm").join("bin"));
        }
    } else {
        dirs.push(PathBuf::from("/opt/homebrew/opt/llvm/bin"));
        dirs.push(PathBuf::from("/usr/local/opt/llvm/bin"));
        dirs.push(PathBuf::from("/usr/bin"));
    }
    dirs
}

fn find_in_dirs(dirs: &[PathBuf], names: &[String]) -> Option<PathBuf> {
    for d in dirs {
        for n in names {
            let cand = d.join(n);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

pub fn default_blood_cache_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            return PathBuf::from(local).join("blood").join("cache");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("blood");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".cache").join("blood");
        }
    }
    std::env::temp_dir().join("blood_cache")
}

pub fn default_blood_booster_data_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            return PathBuf::from(local).join("BloodBooster");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("BloodBooster");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".local").join("share").join("BloodBooster");
        }
    }
    std::env::temp_dir().join("BloodBooster")
}

pub fn parse_clang_major(version_text: &str) -> u32 {
    let low = version_text.to_ascii_lowercase();
    let idx = low.find("clang version ").map(|p| p + "clang version ".len());
    let Some(start) = idx else {
        return 0;
    };
    let rest = &version_text[start..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u32>().unwrap_or(0)
}

pub fn resolve_blood_binary() -> Option<PathBuf> {
    let name = exe_name("blood");
    find_on_path(&name).or_else(|| find_in_dirs(&blood_home_bins(), &[name]))
}

pub fn resolve_bloodc_binary() -> Option<PathBuf> {
    let name = exe_name("bloodc");
    find_on_path(&name).or_else(|| find_in_dirs(&blood_home_bins(), &[name]))
}

pub fn resolve_clang_binary(vs_path: &str) -> Option<PathBuf> {
    let name = exe_name("clang");
    find_on_path(&name).or_else(|| find_in_dirs(&llvm_candidate_bins(vs_path), &[name]))
}

pub fn resolve_blood_lld_binary(vs_path: &str) -> Option<PathBuf> {
    let names = if cfg!(windows) {
        vec!["lld-link.exe".to_string(), "ld.lld.exe".to_string(), "rust-lld.exe".to_string()]
    } else {
        vec!["ld.lld".to_string(), "lld".to_string()]
    };
    for n in &names {
        if let Some(p) = find_on_path(n) {
            return Some(p);
        }
    }
    find_in_dirs(&llvm_candidate_bins(vs_path), &names)
        .or_else(|| resolve_active_rust_lld().map(|(p, _)| p))
}

pub fn resolve_wasm_ld_binary(vs_path: &str) -> Option<PathBuf> {
    let name = exe_name("wasm-ld");
    find_on_path(&name).or_else(|| find_in_dirs(&llvm_candidate_bins(vs_path), &[name]))
}

pub fn resolve_llvm_objdump_binary(vs_path: &str) -> Option<PathBuf> {
    let name = exe_name("llvm-objdump");
    if let Some(p) = find_on_path(&name) {
        return Some(p);
    }
    if let Some(p) = find_in_dirs(&llvm_candidate_bins(vs_path), std::slice::from_ref(&name)) {
        return Some(p);
    }
    let rustc = active_rustc_bin();
    let sysroot = run_quiet_stdout(&rustc, &["--print", "sysroot"])?;
    let vv = run_quiet_stdout(&rustc, &["-vV"])?;
    let host = vv
        .lines()
        .find_map(|l| l.trim().strip_prefix("host:").map(|s| s.trim().to_string()))
        .unwrap_or_else(|| default_host_triple_for_target().to_string());
    let cand = PathBuf::from(sysroot.trim())
        .join("lib")
        .join("rustlib")
        .join(host)
        .join("bin")
        .join(name);
    if cand.is_file() { Some(cand) } else { None }
}

/// Returns `(isa_tier, recommended_blood_cpu, sigill_risk_without_guard)`.
/// Blood's LLVM backend defaults to Haswell/Zen (`x86-64-v3`) on x86_64, which can crash
/// with `STATUS_ILLEGAL_INSTRUCTION` (`SIGILL`) on older CPUs unless `BLOOD_CPU=generic`.
pub fn classify_blood_cpu_recommendation(
    isa: &HostCpuIsaCaps,
    avx512: bool,
) -> (&'static str, &'static str, bool) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512 && isa.avx2 && isa.fma && isa.bmi2 && isa.popcnt {
            ("x86-64-v4", "x86-64-v3", false)
        } else if isa.avx2 && isa.fma && isa.bmi2 && isa.popcnt {
            ("x86-64-v3", "x86-64-v3", false)
        } else if isa.popcnt {
            ("x86-64-v2", "generic", true)
        } else {
            ("x86-64", "generic", true)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = (isa, avx512);
        if std::arch::is_aarch64_feature_detected!("aes")
            && std::arch::is_aarch64_feature_detected!("sha2")
        {
            ("aarch64-crypto", "generic", false)
        } else {
            ("aarch64-neon", "generic", false)
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (isa, avx512);
        (std::env::consts::ARCH, "generic", false)
    }
}

fn first_line_stdout(bin: &Path, args: &[&str]) -> String {
    let s = bin.to_string_lossy();
    run_quiet_stdout(&s, args)
        .and_then(|out| out.lines().next().map(|l| l.trim().to_string()))
        .unwrap_or_default()
}

fn host_ram_gb() -> usize {
    let mb = query_total_ram_mb();
    if mb > 0 { ((mb + 512) / 1024) as usize } else { query_total_ram_gb() }
}

/// Probes the current 64-bit PC for Blood (`anomalyco/blood` & `jkindrix/blood`), LLVM, MSVC & CPU ISA.
pub fn probe_blood_host() -> BloodBoostAudit {
    let vs = if cfg!(windows) { probe_vs_and_sdk() } else { VsToolchainInfo::default() };
    let blood = resolve_blood_binary();
    let bloodc = resolve_bloodc_binary();
    let clang = resolve_clang_binary(&vs.vs_path);
    let lld = resolve_blood_lld_binary(&vs.vs_path);
    let wasm_ld = resolve_wasm_ld_binary(&vs.vs_path);
    let objdump = resolve_llvm_objdump_binary(&vs.vs_path);

    let blood_version = blood.as_deref().map(|p| first_line_stdout(p, &["--version"])).unwrap_or_default();
    let bloodc_version = bloodc.as_deref().map(|p| first_line_stdout(p, &["--version"])).unwrap_or_default();
    let clang_version = clang.as_deref().map(|p| first_line_stdout(p, &["--version"])).unwrap_or_default();
    let clang_major = parse_clang_major(&clang_version);

    let isa = detect_host_cpu_isa_caps();
    let avx512 = detect_avx512_v4();
    let (isa_tier, rec_cpu, sigill_risk) = classify_blood_cpu_recommendation(&isa, avx512);
    let topology = detect_cpu_topology();
    let logical_cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let total_ram_gb = host_ram_gb();
    let recommended_jobs = recommended_jobs_for_host(logical_cpus, total_ram_gb);

    let cache_dir = default_blood_cache_dir();
    let cache_exists = cache_dir.is_dir();
    let cache_low = cache_dir.to_string_lossy().replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase();
    let defender_excluded = !cache_low.is_empty()
        && read_defender_exclusions_status().is_ok_and(|excls| {
            excls.iter().any(|e| {
                let ex = e.trim().strip_prefix(r"\\?\").unwrap_or(e.trim())
                    .replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase();
                !ex.is_empty() && cache_low.strip_prefix(&ex).is_some_and(|r| r.is_empty() || r.starts_with('\\'))
            })
        });
    let data_dir = default_blood_booster_data_dir();
    let blood_booster_active = data_dir.join("blood_env.toml").is_file();

    BloodBoostAudit {
        blood_present: blood.is_some(),
        blood_version,
        blood_path: blood.map(|p| p.to_string_lossy().to_string()).unwrap_or_default(),
        bloodc_present: bloodc.is_some(),
        bloodc_version,
        bloodc_path: bloodc.map(|p| p.to_string_lossy().to_string()).unwrap_or_default(),
        clang_present: clang.is_some(),
        clang_version,
        clang_major,
        clang_path: clang.map(|p| p.to_string_lossy().to_string()).unwrap_or_default(),
        lld_present: lld.is_some(),
        lld_path: lld.map(|p| p.to_string_lossy().to_string()).unwrap_or_default(),
        wasm_ld_present: wasm_ld.is_some(),
        wasm_ld_path: wasm_ld.map(|p| p.to_string_lossy().to_string()).unwrap_or_default(),
        llvm_objdump_present: objdump.is_some(),
        llvm_objdump_path: objdump.map(|p| p.to_string_lossy().to_string()).unwrap_or_default(),
        vs,
        host_triple: default_host_triple_for_target().to_string(),
        isa,
        avx512,
        isa_tier: isa_tier.to_string(),
        topology,
        logical_cpus,
        total_ram_gb,
        recommended_jobs,
        recommended_blood_cpu: rec_cpu.to_string(),
        sigill_risk_without_guard: sigill_risk,
        current_blood_cpu: std::env::var("BLOOD_CPU").unwrap_or_default(),
        current_blood_toolchain: std::env::var("BLOOD_TOOLCHAIN").unwrap_or_default(),
        cache_dir: cache_dir.to_string_lossy().to_string(),
        cache_exists,
        defender_excluded,
        blood_booster_active,
    }
}

pub fn format_blood_audit(a: &BloodBoostAudit) -> String {
    let mut s = String::with_capacity(1024);
    let _ = writeln!(s, "=== BloodBooster v{} Host Audit ===", BLOOD_BOOSTER_VERSION);
    let _ = writeln!(s, "Host             : {} | {} logical CPUs | {} GiB RAM | safe jobs={}", a.host_triple, a.logical_cpus, a.total_ram_gb, a.recommended_jobs);
    let _ = writeln!(s, "blood (anomaly)  : {} ({})", a.blood_present, if a.blood_path.is_empty() { "not installed" } else { &a.blood_path });
    let _ = writeln!(s, "bloodc (jkindrix): {} ({})", a.bloodc_present, if a.bloodc_path.is_empty() { "not installed" } else { &a.bloodc_path });
    let _ = writeln!(s, "clang (>=16 req) : {} (major={}) {}", a.clang_present, a.clang_major, if a.clang_path.is_empty() { "missing" } else { &a.clang_path });
    let _ = writeln!(s, "LLVM link/tools  : lld={} | wasm-ld={} | llvm-objdump={}", a.lld_present, a.wasm_ld_present, a.llvm_objdump_present);
    if cfg!(windows) {
        let _ = writeln!(s, "MSVC / WinSDK    : found={} | MSVC={} | SDK={}", a.vs.vs_found, a.vs.msvc_toolset_version, a.vs.win_sdk_version);
    }
    let topo = if a.topology.is_hybrid { "hybrid" } else { "uniform" };
    let _ = writeln!(s, "CPU Topology     : {} ({}, {} phys, {}P/{}E, p_core_mask=0x{:X})", a.topology.cpu_brand.trim(), topo, a.topology.physical_cores, a.topology.p_core_threads, a.topology.e_core_threads, a.topology.p_core_mask);
    let _ = writeln!(s, "CPU ISA & Guard  : tier={} | avx2={} fma={} bmi2={} avx512={} avxvnni={} gfni={} aes={} sha={} | BLOOD_CPU rec={} | sigill_risk={}", a.isa_tier, a.isa.avx2, a.isa.fma, a.isa.bmi2, a.avx512, a.isa.avxvnni, a.isa.gfni, a.isa.aes, a.isa.sha, a.recommended_blood_cpu, a.sigill_risk_without_guard);
    let _ = writeln!(s, "Blood Cache      : {} (exists={}, defender_excl={})", a.cache_dir, a.cache_exists, a.defender_excluded);
    let _ = writeln!(s, "BloodBooster Env : active={} | current BLOOD_CPU={}", a.blood_booster_active, if a.current_blood_cpu.is_empty() { "<unset>" } else { &a.current_blood_cpu });
    s
}

pub fn format_blood_audit_json(a: &BloodBoostAudit) -> String {
    format!(
        "{{\"version\":\"{}\",\"host_triple\":\"{}\",\"blood_present\":{},\"blood_version\":\"{}\",\"blood_path\":\"{}\",\"bloodc_present\":{},\"bloodc_version\":\"{}\",\"bloodc_path\":\"{}\",\"clang_present\":{},\"clang_major\":{},\"clang_path\":\"{}\",\"lld_present\":{},\"lld_path\":\"{}\",\"wasm_ld_present\":{},\"wasm_ld_path\":\"{}\",\"llvm_objdump_present\":{},\"llvm_objdump_path\":\"{}\",\"vs_found\":{},\"msvc_version\":\"{}\",\"win_sdk_version\":\"{}\",\"isa_tier\":\"{}\",\"avx2\":{},\"fma\":{},\"bmi2\":{},\"avx512\":{},\"avxvnni\":{},\"gfni\":{},\"aes\":{},\"sha\":{},\"is_hybrid\":{},\"cpu_brand\":\"{}\",\"p_core_threads\":{},\"e_core_threads\":{},\"p_core_mask\":{},\"logical_cpus\":{},\"total_ram_gb\":{},\"recommended_jobs\":{},\"recommended_blood_cpu\":\"{}\",\"sigill_risk_without_guard\":{},\"current_blood_cpu\":\"{}\",\"cache_dir\":\"{}\",\"cache_exists\":{},\"defender_excluded\":{},\"blood_booster_active\":{}}}\n",
        json_escape(BLOOD_BOOSTER_VERSION), json_escape(&a.host_triple), a.blood_present,
        json_escape(&a.blood_version), json_escape(&a.blood_path), a.bloodc_present,
        json_escape(&a.bloodc_version), json_escape(&a.bloodc_path), a.clang_present,
        a.clang_major, json_escape(&a.clang_path), a.lld_present, json_escape(&a.lld_path),
        a.wasm_ld_present, json_escape(&a.wasm_ld_path), a.llvm_objdump_present,
        json_escape(&a.llvm_objdump_path), a.vs.vs_found, json_escape(&a.vs.msvc_toolset_version),
        json_escape(&a.vs.win_sdk_version), json_escape(&a.isa_tier), a.isa.avx2, a.isa.fma,
        a.isa.bmi2, a.avx512, a.isa.avxvnni, a.isa.gfni, a.isa.aes, a.isa.sha,
        a.topology.is_hybrid, json_escape(a.topology.cpu_brand.trim()),
        a.topology.p_core_threads, a.topology.e_core_threads, a.topology.p_core_mask,
        a.logical_cpus, a.total_ram_gb,
        a.recommended_jobs, json_escape(&a.recommended_blood_cpu), a.sigill_risk_without_guard,
        json_escape(&a.current_blood_cpu), json_escape(&a.cache_dir), a.cache_exists,
        a.defender_excluded, a.blood_booster_active
    )
}

/// Returns whether an explicit `BLOOD_CPU` value is safe to execute on the current host ISA.
pub fn is_blood_cpu_compatible(blood_cpu: &str, isa: &HostCpuIsaCaps, avx512: bool) -> bool {
    let low = blood_cpu.trim().to_ascii_lowercase();
    if low.is_empty() || matches!(low.as_str(), "generic" | "native" | "x86-64") {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    {
        match low.as_str() {
            "x86-64-v2" => isa.popcnt,
            "x86-64-v3" | "haswell" | "broadwell" | "skylake" | "znver1" | "znver2" | "znver3" => {
                isa.avx2 && isa.fma && isa.bmi2 && isa.popcnt
            }
            "x86-64-v4" | "skylake-avx512" | "icelake-client" | "icelake-server" | "znver4" | "znver5" => {
                avx512 && isa.avx2 && isa.fma && isa.bmi2 && isa.popcnt
            }
            _ => true,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (isa, avx512);
        !low.starts_with("x86-64-v")
    }
}

fn push_check(checks: &mut Vec<DoctorItem>, level: &'static str, code: &'static str, message: String) {
    checks.push(DoctorItem { level, code, message });
}

fn scan_blood_project_recursive(
    dir: &Path,
    depth: usize,
    blood_files: &mut usize,
    uses_unaudited_crypto: &mut bool,
) {
    if depth > 16 || *blood_files >= 1000 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        if *blood_files >= 1000 {
            break;
        }
        let Ok(ft) = ent.file_type() else { continue };
        if ft.is_symlink() { continue; }
        let p = ent.path();
        let name = p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
        if ft.is_dir() {
            if matches!(name.as_str(), ".git" | "target" | "build" | "node_modules" | ".blood" | "vendor") {
                continue;
            }
            scan_blood_project_recursive(&p, depth + 1, blood_files, uses_unaudited_crypto);
        } else if ft.is_file() && matches!(p.extension().and_then(|e| e.to_str()), Some("blood") | Some("bl")) {
            *blood_files += 1;
            if !*uses_unaudited_crypto {
                if let Ok(txt) = fs::read_to_string(&p) {
                    if ["std.crypto", "pkg/crypto", "pkg/tls", "pkg/jwt", "pkg/bls", "pkg/secp256k1"]
                        .iter()
                        .any(|pat| txt.contains(pat))
                    {
                        *uses_unaudited_crypto = true;
                    }
                }
            }
        }
    }
}

fn inspect_blood_project_dir(dir: &Path, checks: &mut Vec<DoctorItem>) {
    let has_pkg = dir.join("package.blood").is_file();
    let has_ws = dir.join("workspace.blood").is_file();
    let has_skill = dir.join("skill.copy").is_file();
    if has_pkg || has_ws {
        push_check(checks, "OK", "blood_manifest", format!("Detected Blood project manifest (package.blood={has_pkg}, workspace.blood={has_ws})"));
    }
    if has_skill {
        push_check(checks, "OK", "blood_skill", "skill.copy agent onboarding file present".to_string());
    }
    if has_pkg {
        if let Ok(txt) = fs::read_to_string(dir.join("package.blood")) {
            if txt.contains("allow_ffi") && txt.contains("true") {
                push_check(checks, "OK", "allow_ffi", "Local package enables allow_ffi: true (compatible with blood_boost_rt C-ABI)".to_string());
            }
        }
    }
    let mut blood_files = 0usize;
    let mut uses_unaudited_crypto = false;
    scan_blood_project_recursive(dir, 0, &mut blood_files, &mut uses_unaudited_crypto);
    if blood_files > 0 {
        push_check(checks, "OK", "blood_sources", format!("Found {blood_files} .blood/.bl source file(s)"));
    }
    if uses_unaudited_crypto {
        push_check(checks, "WARN", "unaudited_crypto", "Source imports Blood crypto/TLS modules marked unaudited — consider blood_booster export-ffi --with-itsec".to_string());
    }
}

pub fn inspect_blood_doctor(project_dir: &Path) -> BloodDoctorReport {
    let a = probe_blood_host();
    let mut checks = Vec::new();
    if a.blood_present {
        push_check(&mut checks, "OK", "blood", format!("blood detected: {}", a.blood_path));
    } else {
        push_check(&mut checks, "TIP", "blood", "blood CLI not yet installed — grab blood-windows-x86_64.zip or run blood-lang.org installer".to_string());
    }
    if a.bloodc_present {
        push_check(&mut checks, "OK", "bloodc", format!("bloodc (jkindrix/blood) detected: {}", a.bloodc_path));
    }
    if a.clang_present && a.clang_major >= 16 {
        push_check(&mut checks, "OK", "clang", format!("clang {} detected: {}", a.clang_major, a.clang_path));
    } else if a.clang_present {
        push_check(&mut checks, "WARN", "clang", format!("clang major={} < 16 required by Blood (run: blood_booster toolchain-script .)", a.clang_major));
    } else {
        push_check(&mut checks, "WARN", "clang", "clang 16+ not found — generate install script: blood_booster toolchain-script .".to_string());
    }
    if a.lld_present {
        push_check(&mut checks, "OK", "lld", format!("LLD linker available: {}", a.lld_path));
    } else {
        push_check(&mut checks, "WARN", "lld", "lld-link/ld.lld missing — install LLVM or Rustup".to_string());
    }
    if a.wasm_ld_present {
        push_check(&mut checks, "OK", "wasm_ld", format!("wasm-ld available for wasm32-freestanding: {}", a.wasm_ld_path));
    } else {
        push_check(&mut checks, "TIP", "wasm_ld", "wasm-ld not found (needed only for --target wasm32-freestanding)".to_string());
    }
    if cfg!(windows) {
        if a.vs.vs_found {
            push_check(&mut checks, "OK", "msvc", format!("MSVC {} + WinSDK {} detected", a.vs.msvc_toolset_version, a.vs.win_sdk_version));
        } else {
            push_check(&mut checks, "WARN", "msvc", "MSVC Build Tools missing — run: blood_booster toolchain-script .".to_string());
        }
    }
    if !a.current_blood_cpu.trim().is_empty() && !is_blood_cpu_compatible(&a.current_blood_cpu, &a.isa, a.avx512) {
        push_check(&mut checks, "WARN", "blood_cpu_sigill", format!("Current BLOOD_CPU='{}' exceeds host ISA tier '{}' — risk of SIGILL crash! Run: blood_booster apply", a.current_blood_cpu.trim(), a.isa_tier));
    } else if a.sigill_risk_without_guard && a.current_blood_cpu.trim().is_empty() {
        push_check(&mut checks, "WARN", "blood_cpu_sigill", "CPU lacks AVX2/FMA/BMI2 — set BLOOD_CPU=generic (run: blood_booster apply) to prevent SIGILL crashes".to_string());
    } else {
        push_check(&mut checks, "OK", "blood_cpu", format!("ISA tier={} | recommended BLOOD_CPU={}", a.isa_tier, a.recommended_blood_cpu));
    }
    if !a.current_blood_toolchain.trim().is_empty() && !Path::new(a.current_blood_toolchain.trim()).exists() {
        push_check(&mut checks, "WARN", "blood_toolchain", format!("BLOOD_TOOLCHAIN path does not exist: {}", a.current_blood_toolchain.trim()));
    }
    if a.cache_exists {
        let mut budget = 4096usize;
        let (cache_bytes, _) = dir_size_bytes_bounded(Path::new(&a.cache_dir), 0, 6, &mut budget);
        if cache_bytes > 4u64 * 1024 * 1024 * 1024 {
            let gib = (cache_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            push_check(&mut checks, "TIP", "blood_cache_size", format!("Blood cache is {:.1} GiB ({}) — consider pruning stale artifacts", gib, a.cache_dir));
        }
    }
    if cfg!(windows) {
        if a.defender_excluded {
            push_check(&mut checks, "OK", "defender", "Windows Defender excludes Blood cache directory".to_string());
        } else {
            push_check(&mut checks, "TIP", "defender", "Defender may scan Blood cache — generate script: blood_booster defender-script .".to_string());
        }
    }
    push_check(&mut checks, "OK", "cpu_topology", format!("CPU {} | {} GiB RAM | safe jobs={}", a.topology.cpu_brand.trim(), a.total_ram_gb, a.recommended_jobs));
    inspect_blood_project_dir(project_dir, &mut checks);
    BloodDoctorReport { audit: a, checks }
}

pub fn format_blood_doctor(d: &BloodDoctorReport) -> String {
    let mut s = String::with_capacity(1024);
    let _ = writeln!(s, "=== BloodBooster v{} Doctor ===", BLOOD_BOOSTER_VERSION);
    for c in &d.checks {
        let _ = writeln!(s, "[{:<4}] {}", c.level, c.message);
    }
    s
}

pub fn format_blood_doctor_json(d: &BloodDoctorReport) -> String {
    let mut items = String::new();
    for (i, c) in d.checks.iter().enumerate() {
        if i > 0 { items.push(','); }
        let _ = write!(items, "{{\"level\":\"{}\",\"code\":\"{}\",\"message\":\"{}\"}}", json_escape(c.level), json_escape(c.code), json_escape(&c.message));
    }
    format!(
        "{{\"version\":\"{}\",\"host_triple\":\"{}\",\"isa_tier\":\"{}\",\"recommended_blood_cpu\":\"{}\",\"checks\":[{}]}}\n",
        json_escape(BLOOD_BOOSTER_VERSION), json_escape(&d.audit.host_triple),
        json_escape(&d.audit.isa_tier), json_escape(&d.audit.recommended_blood_cpu), items
    )
}

fn verify_blood_cpu_smoke(clang_path: Option<&Path>, target_cpu: &str) -> (bool, String, u128) {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let pid = std::process::id();
    if let Some(clang) = clang_path {
        let dir = std::env::temp_dir();
        let c_file = dir.join(format!("bb_smoke_{pid}_{stamp}.c"));
        let exe = dir.join(format!("bb_smoke_{pid}_{stamp}{}", std::env::consts::EXE_SUFFIX));
        let pdb = dir.join(format!("bb_smoke_{pid}_{stamp}.pdb"));
        let ilk = dir.join(format!("bb_smoke_{pid}_{stamp}.ilk"));
        let smoke_c = "#include <stdint.h>\n\
            #if defined(__BMI2__) && (defined(_M_X64) || defined(__x86_64__))\n\
            #include <immintrin.h>\n\
            #endif\n\
            static volatile float g_bb_smoke_sink = 0.0f;\n\
            static volatile uint64_t g_bb_smoke_bmi2 = 0ull;\n\
            int main(void){\n\
                float a[16], b[16], c[16], o[16];\n\
                volatile int vn = 16; int n = vn;\n\
                for(int i=0;i<n;++i){ a[i]=(float)(i+1); b[i]=(float)(i+2); c[i]=1.0f; }\n\
                for(int i=0;i<n;++i){ o[i]=a[i]*b[i]+c[i]; }\n\
                float s=0.0f; for(int i=0;i<n;++i){ s+=o[i]; }\n\
                g_bb_smoke_sink = s;\n\
            #if defined(__BMI2__) && (defined(_M_X64) || defined(__x86_64__))\n\
                g_bb_smoke_bmi2 = _pdep_u64(0x1234ull, 0x5555555555555555ull);\n\
            #else\n\
                g_bb_smoke_bmi2 = 1ull;\n\
            #endif\n\
                return (g_bb_smoke_sink > 100.0f && g_bb_smoke_bmi2 != 0ull)?0:1;\n\
            }\n";
        if fs::write(&c_file, smoke_c).is_ok() {
            let t0 = Instant::now();
            let mut cmd = Command::new(clang);
            if cfg!(target_arch = "x86_64") && target_cpu != "generic" {
                cmd.arg(format!("-march={target_cpu}"));
            }
            cmd.arg("-O2").arg("-o").arg(&exe).arg(&c_file);
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }
            let compiled = cmd.output().map(|o| o.status.success()).unwrap_or(false);
            let ran = if compiled {
                let mut rcmd = Command::new(&exe);
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    rcmd.creation_flags(CREATE_NO_WINDOW);
                }
                rcmd.status().map(|s| s.success()).unwrap_or(false)
            } else {
                false
            };
            let ok = compiled && ran;
            let ms = t0.elapsed().as_millis();
            let _ = fs::remove_file(&c_file);
            let _ = fs::remove_file(&exe);
            let _ = fs::remove_file(&pdb);
            let _ = fs::remove_file(&ilk);
            if ok {
                return (true, "clang".to_string(), ms);
            }
        }
    }
    let mapped = if target_cpu == "generic" {
        if cfg!(target_arch = "x86_64") { "x86-64" } else { "generic" }
    } else {
        target_cpu
    };
    let args = vec!["-C".to_string(), format!("target-cpu={mapped}")];
    match verify_rustc_flags_smoke_link(&args) {
        Ok(ms) => (true, "rustc-llvm-fallback".to_string(), ms),
        Err(_) => (false, "none".to_string(), 0),
    }
}

fn select_cpu_for_mode(a: &BloodBoostAudit, mode: &str) -> Result<String, String> {
    match mode.to_ascii_lowercase().as_str() {
        "auto" => Ok(a.recommended_blood_cpu.clone()),
        "generic" => Ok("generic".to_string()),
        "v3" | "x86-64-v3" => {
            if !a.host_triple.starts_with("x86_64") || !(a.isa.avx2 && a.isa.fma && a.isa.bmi2 && a.isa.popcnt) {
                return Err(format!("CPU does not support x86-64-v3 (tier={}); use --cpu=generic or --cpu=auto", a.isa_tier));
            }
            Ok("x86-64-v3".to_string())
        }
        "v4" | "x86-64-v4" => {
            if !a.host_triple.starts_with("x86_64") || !a.avx512 {
                return Err("CPU does not support x86-64-v4 (AVX-512); use --cpu=v3 or --cpu=auto".to_string());
            }
            Ok("x86-64-v4".to_string())
        }
        "native" => Ok("native".to_string()),
        other => Err(format!("Invalid --cpu mode '{other}' (expected auto|generic|v3|v4|native)")),
    }
}

#[cfg(windows)]
fn broadcast_env_change_win32() {
    #[link(name = "user32")]
    extern "system" {
        fn SendMessageTimeoutW(
            hwnd: isize,
            msg: u32,
            wparam: usize,
            lparam: *const u16,
            flags: u32,
            timeout: u32,
            result: *mut usize,
        ) -> isize;
    }
    let env_w: Vec<u16> = "Environment\0".encode_utf16().collect();
    let mut res = 0usize;
    // SAFETY: `HWND_BROADCAST` (0xFFFF), `WM_SETTINGCHANGE` (0x1A), `SMTO_ABORTIFHUNG` (2),
    // and `env_w` is NUL-terminated for the duration of the call.
    let _ = unsafe { SendMessageTimeoutW(0xFFFF, 0x001A, 0, env_w.as_ptr(), 2, 250, &mut res) };
}

#[cfg(windows)]
fn read_hkcu_blood_cpu() -> Option<String> {
    use std::os::windows::process::CommandExt;
    let out = Command::new("reg.exe")
        .args(["query", r"HKCU\Environment", "/v", "BLOOD_CPU"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let txt = String::from_utf8_lossy(&out.stdout);
    for line in txt.lines() {
        for rtype in ["REG_EXPAND_SZ", "REG_SZ"] {
            if let Some(pos) = line.find(rtype) {
                let val = line[pos + rtype.len()..].trim();
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
        }
    }
    None
}

#[cfg(windows)]
fn set_hkcu_blood_cpu(val: &str) -> bool {
    use std::os::windows::process::CommandExt;
    let ok = Command::new("reg.exe")
        .args(["add", r"HKCU\Environment", "/v", "BLOOD_CPU", "/t", "REG_SZ", "/d", val, "/f"])
        .creation_flags(CREATE_NO_WINDOW)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if ok {
        broadcast_env_change_win32();
    }
    ok
}

#[cfg(windows)]
fn delete_hkcu_blood_cpu() {
    use std::os::windows::process::CommandExt;
    let ok = Command::new("reg.exe")
        .args(["delete", r"HKCU\Environment", "/v", "BLOOD_CPU", "/f"])
        .creation_flags(CREATE_NO_WINDOW)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if ok {
        broadcast_env_change_win32();
    }
}

fn collect_unique_tool_bins(a: &BloodBoostAudit) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    for p in [&a.blood_path, &a.bloodc_path, &a.clang_path, &a.lld_path, &a.wasm_ld_path] {
        if !p.is_empty() {
            if let Some(parent) = Path::new(p).parent() {
                if parent.is_dir() && !dirs.iter().any(|d| d == parent) {
                    dirs.push(parent.to_path_buf());
                }
            }
        }
    }
    dirs
}

pub fn read_saved_blood_cpu(state_dir: &Path) -> Option<String> {
    let txt = fs::read_to_string(state_dir.join("blood_env.toml")).ok()?;
    for line in txt.lines() {
        if let Some(rest) = line.trim().strip_prefix("blood_cpu") {
            let v = rest.trim().strip_prefix('=')?.trim().trim_matches('"');
            if !v.is_empty() {
                return Some(v.to_string());
            }
        }
    }
    None
}

pub fn lld_proxy_flavor_for_host(host_triple: &str) -> &'static str {
    if host_triple.contains("apple-darwin") {
        "darwin"
    } else if host_triple.contains("windows-gnu")
        || host_triple.contains("windows-gnullvm")
        || host_triple.contains("linux")
        || host_triple.contains("freebsd")
        || host_triple.contains("netbsd")
    {
        "gnu"
    } else {
        "link"
    }
}

pub fn lld_proxy_flavor_for_args(host_triple: &str, args: &[String]) -> &'static str {
    if args.iter().any(|a| a.starts_with("-Wl,") || a.starts_with("-m") || a == "-o") {
        "gnu"
    } else {
        lld_proxy_flavor_for_host(host_triple)
    }
}

pub fn apply_blood_boost(
    opts: &BloodApplyOpts,
    state_dir_override: Option<&Path>,
    persist_user_env: bool,
) -> Result<BloodApplyReport, String> {
    let a = probe_blood_host();
    let selected = select_cpu_for_mode(&a, &opts.cpu_mode)?;
    let clang_pb = if a.clang_path.is_empty() { None } else { Some(Path::new(a.clang_path.as_str())) };
    let (smoke_ok, smoke_backend, smoke_ms) = verify_blood_cpu_smoke(clang_pb, &selected);
    let final_cpu = if smoke_ok { selected } else { "generic".to_string() };
    let note = if smoke_ok {
        String::new()
    } else {
        "Live CPU smoke check fell back to safe BLOOD_CPU=generic".to_string()
    };

    let state_dir = state_dir_override
        .map(PathBuf::from)
        .unwrap_or_else(default_blood_booster_data_dir);
    let toml_path = state_dir.join("blood_env.toml");
    let clang_esc = a.clang_path.replace('\\', "/");
    let lld_esc = a.lld_path.replace('\\', "/");
    let env_toml = format!(
        "# BloodBooster v{BLOOD_BOOSTER_VERSION} managed environment profile\n\
         blood_cpu = \"{final_cpu}\"\n\
         recommended_jobs = {}\n\
         clang_path = \"{clang_esc}\"\n\
         lld_path = \"{lld_esc}\"\n\
         smoke_verified = {smoke_ok}\n\
         smoke_backend = \"{smoke_backend}\"\n",
        a.recommended_jobs
    );
    if opts.dry_run {
        return Ok(BloodApplyReport {
            blood_cpu_selected: final_cpu,
            cpu_mode: opts.cpu_mode.clone(),
            smoke_verified: smoke_ok,
            smoke_backend,
            smoke_ms,
            env_file_path: toml_path.to_string_lossy().to_string(),
            user_env_updated: false,
            dry_run: true,
            preview_text: env_toml,
            note,
        });
    }

    fs::create_dir_all(&state_dir).map_err(|e| format!("create dir {}: {e}", state_dir.display()))?;
    let bak = state_dir.join(ENV_BACKUP_FILE);
    if !bak.exists() {
        #[cfg(windows)]
        let prev = if persist_user_env { read_hkcu_blood_cpu() } else { None }
            .or_else(|| std::env::var("BLOOD_CPU").ok().filter(|s| !s.is_empty()))
            .unwrap_or_else(|| "<UNSET>".to_string());
        #[cfg(not(windows))]
        let prev = std::env::var("BLOOD_CPU")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "<UNSET>".to_string());
        fs::write(&bak, format!("{prev}\n")).map_err(|e| format!("write backup: {e}"))?;
    }
    fs::write(&toml_path, &env_toml).map_err(|e| format!("write {}: {e}", toml_path.display()))?;
    let tool_bins = collect_unique_tool_bins(&a);
    let mut ps1 = format!(
        "# BloodBooster v{BLOOD_BOOSTER_VERSION} shell env\n$env:BLOOD_CPU = '{final_cpu}'\nif (-not $env:BLOOD_JOBS) {{ $env:BLOOD_JOBS = '{}' }}\n",
        a.recommended_jobs
    );
    let mut sh = format!(
        "# BloodBooster v{BLOOD_BOOSTER_VERSION} shell env\nexport BLOOD_CPU='{final_cpu}'\nexport BLOOD_JOBS=\"${{BLOOD_JOBS:-{}}}\"\n",
        a.recommended_jobs
    );
    for d in &tool_bins {
        let ds = d.to_string_lossy();
        let ps_esc = ds.replace('\'', "''");
        let sh_esc = ds
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('$', "\\$")
            .replace('`', "\\`");
        let _ = writeln!(ps1, "if (($env:PATH -split ';') -notcontains '{ps_esc}') {{ $env:PATH = '{ps_esc};' + $env:PATH }}");
        let _ = writeln!(sh, "case \":$PATH:\" in *\":{sh_esc}:\"*) ;; *) export PATH=\"{sh_esc}:$PATH\";; esac");
    }
    fs::write(state_dir.join("blood_env.ps1"), ps1)
        .map_err(|e| format!("write blood_env.ps1: {e}"))?;
    fs::write(state_dir.join("blood_env.sh"), sh)
        .map_err(|e| format!("write blood_env.sh: {e}"))?;

    #[cfg(windows)]
    let user_env_updated = if persist_user_env { set_hkcu_blood_cpu(&final_cpu) } else { false };
    #[cfg(not(windows))]
    let user_env_updated = { let _ = persist_user_env; false };

    Ok(BloodApplyReport {
        blood_cpu_selected: final_cpu,
        cpu_mode: opts.cpu_mode.clone(),
        smoke_verified: smoke_ok,
        smoke_backend,
        smoke_ms,
        env_file_path: toml_path.to_string_lossy().to_string(),
        user_env_updated,
        dry_run: false,
        preview_text: String::new(),
        note,
    })
}

pub fn format_blood_apply_json(r: &BloodApplyReport) -> String {
    format!(
        "{{\"version\":\"{}\",\"dry_run\":{},\"blood_cpu\":\"{}\",\"cpu_mode\":\"{}\",\"smoke_verified\":{},\"smoke_backend\":\"{}\",\"smoke_ms\":{},\"env_file_path\":\"{}\",\"user_env_updated\":{},\"note\":\"{}\",\"preview_text\":\"{}\"}}\n",
        json_escape(BLOOD_BOOSTER_VERSION), r.dry_run, json_escape(&r.blood_cpu_selected),
        json_escape(&r.cpu_mode), r.smoke_verified, json_escape(&r.smoke_backend),
        r.smoke_ms, json_escape(&r.env_file_path), r.user_env_updated,
        json_escape(&r.note), json_escape(&r.preview_text)
    )
}

pub fn restore_blood_boost(state_dir_override: Option<&Path>, restore_user_env: bool) -> Result<String, String> {
    let state_dir = state_dir_override
        .map(PathBuf::from)
        .unwrap_or_else(default_blood_booster_data_dir);
    let bak = state_dir.join(ENV_BACKUP_FILE);
    #[cfg(windows)]
    if restore_user_env {
        if let Ok(prev) = fs::read_to_string(&bak) {
            let p = prev.trim();
            if p.is_empty() || p == "<UNSET>" {
                delete_hkcu_blood_cpu();
            } else {
                let _ = set_hkcu_blood_cpu(p);
            }
        } else {
            delete_hkcu_blood_cpu();
        }
    }
    #[cfg(not(windows))]
    let _ = restore_user_env;
    for f in ["blood_env.toml", "blood_env.ps1", "blood_env.sh", ENV_BACKUP_FILE] {
        let p = state_dir.join(f);
        if p.exists() {
            let _ = fs::remove_file(p);
        }
    }
    Ok(format!("Restored BloodBooster environment state in {}", state_dir.display()))
}

pub fn run_blood_proxy(mode: &str, args: &[String]) -> i32 {
    let vs = if cfg!(windows) { probe_vs_and_sdk() } else { VsToolchainInfo::default() };
    let target = if mode == "clang" {
        resolve_clang_binary(&vs.vs_path)
    } else {
        resolve_blood_lld_binary(&vs.vs_path)
    };
    let Some(bin) = target else {
        eprintln!("blood_booster --{mode}-proxy: could not locate {mode} binary on this host");
        return 1;
    };
    let mut cmd = Command::new(&bin);
    if mode == "lld" {
        let fname = bin.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
        if fname.starts_with("rust-lld") && args.first().map(|s| s.as_str()) != Some("-flavor") {
            cmd.arg("-flavor").arg(lld_proxy_flavor_for_args(default_host_triple_for_target(), args));
        }
    }
    cmd.args(args).stdin(Stdio::inherit()).stdout(Stdio::inherit()).stderr(Stdio::inherit());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.status().ok().and_then(|s| s.code()).unwrap_or(1)
}

#[cfg(windows)]
fn with_pcore_affinity_win32(mask: u64, f: impl FnOnce() -> i32) -> i32 {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetProcessAffinityMask(
            h_process: *mut std::ffi::c_void,
            proc_mask: *mut usize,
            sys_mask: *mut usize,
        ) -> i32;
        fn SetProcessAffinityMask(h_process: *mut std::ffi::c_void, mask: usize) -> i32;
    }
    if mask == 0 {
        return f();
    }
    // SAFETY: `GetCurrentProcess` returns the pseudo-handle for the current process.
    let hp = unsafe { GetCurrentProcess() };
    let mut proc_mask = 0usize;
    let mut sys_mask = 0usize;
    // SAFETY: `hp` is valid and both out-pointers reference initialized stack variables.
    let got = unsafe { GetProcessAffinityMask(hp, &mut proc_mask, &mut sys_mask) != 0 };
    let target = (mask as usize) & proc_mask;
    if !got || target == 0 || target == proc_mask {
        return f();
    }
    // SAFETY: `target` is a non-empty subset of the process's current allowed affinity mask.
    let pinned = unsafe { SetProcessAffinityMask(hp, target) != 0 };
    let code = f();
    if pinned {
        // SAFETY: Restores the exact original process affinity mask captured before pinning.
        let _ = unsafe { SetProcessAffinityMask(hp, proc_mask) };
    }
    code
}

pub fn run_blood_boosted(use_bloodc: bool, pin_pcores: bool, args: &[String]) -> i32 {
    let a = probe_blood_host();
    let bin = if use_bloodc { resolve_bloodc_binary() } else { resolve_blood_binary() };
    let Some(exe) = bin else {
        eprintln!("blood_booster run-boosted: {} binary not found", if use_bloodc { "bloodc" } else { "blood" });
        return 1;
    };
    let mut cmd = Command::new(&exe);
    cmd.args(args).stdin(Stdio::inherit()).stdout(Stdio::inherit()).stderr(Stdio::inherit());
    if std::env::var("BLOOD_CPU").map(|s| s.trim().is_empty()).unwrap_or(true) {
        let cpu = read_saved_blood_cpu(&default_blood_booster_data_dir())
            .unwrap_or_else(|| a.recommended_blood_cpu.clone());
        cmd.env("BLOOD_CPU", cpu);
    }
    if std::env::var("BLOOD_JOBS").map(|s| s.trim().is_empty()).unwrap_or(true) {
        cmd.env("BLOOD_JOBS", a.recommended_jobs.to_string());
    }
    let extra_paths = collect_unique_tool_bins(&a);
    if !extra_paths.is_empty() {
        let mut all = extra_paths;
        if let Some(cur) = std::env::var_os("PATH") {
            all.extend(std::env::split_paths(&cur));
        }
        if let Ok(joined) = std::env::join_paths(all) {
            cmd.env("PATH", joined);
        }
    }
    let mut exec = || cmd.status().ok().and_then(|s| s.code()).unwrap_or(1);
    #[cfg(windows)]
    if pin_pcores && a.topology.is_hybrid && a.topology.p_core_mask != 0 {
        return with_pcore_affinity_win32(a.topology.p_core_mask, exec);
    }
    let _ = pin_pcores;
    exec()
}

pub fn init_blood_project(project_dir: &Path, dry_run: bool) -> Result<String, String> {
    let out_dir = project_dir.join(".blood_booster");
    let ps1 = "# Portable BloodBooster environment helper (Windows PowerShell)\n\
               param([string]$Cpu = 'auto')\n\
               if (Get-Command blood_booster -ErrorAction SilentlyContinue) {\n\
                   $a = blood_booster audit --json | ConvertFrom-Json\n\
                   $env:BLOOD_CPU = if ($Cpu -eq 'auto') { $a.recommended_blood_cpu } else { $Cpu }\n\
                   Write-Host \"BLOOD_CPU=$($env:BLOOD_CPU) (tier=$($a.isa_tier), jobs=$($a.recommended_jobs))\"\n\
               } else {\n\
                   $env:BLOOD_CPU = if ($Cpu -eq 'auto') { 'generic' } else { $Cpu }\n\
               }\n";
    let sh = "#!/usr/bin/env bash\n\
              # Portable BloodBooster environment helper (Linux/macOS)\n\
              CPU=\"${1:-auto}\"\n\
              if command -v blood_booster >/dev/null 2>&1; then\n\
                REC=\"$(blood_booster audit --json | sed -n 's/.*\"recommended_blood_cpu\":\"\\([^\"]*\\)\".*/\\1/p')\"\n\
                export BLOOD_CPU=\"$( [[ \"$CPU\" == \"auto\" ]] && echo \"${REC:-generic}\" || echo \"$CPU\" )\"\n\
              else\n\
                export BLOOD_CPU=\"$( [[ \"$CPU\" == \"auto\" ]] && echo \"generic\" || echo \"$CPU\" )\"\n\
              fi\n\
              echo \"BLOOD_CPU=$BLOOD_CPU\"\n";
    if dry_run {
        return Ok(format!("DRY_RUN {}\n\n{ps1}", out_dir.display()));
    }
    fs::create_dir_all(&out_dir).map_err(|e| format!("create dir {}: {e}", out_dir.display()))?;
    fs::write(out_dir.join("env.ps1"), ps1).map_err(|e| format!("write env.ps1: {e}"))?;
    fs::write(out_dir.join("env.sh"), sh).map_err(|e| format!("write env.sh: {e}"))?;
    Ok(format!("Initialized {}", out_dir.display()))
}

pub fn export_blood_agent_skill(project_dir: &Path) -> Result<String, String> {
    let a = probe_blood_host();
    fs::create_dir_all(project_dir).map_err(|e| format!("create dir {}: {e}", project_dir.display()))?;
    let out = project_dir.join("BLOOD_BOOST_SKILL.md");
    let md = format!(
        "# BloodBooster v{BLOOD_BOOSTER_VERSION} — AI Agent Skill Guide\n\n\
         Host triple: `{}` | ISA tier: `{}` | Recommended `BLOOD_CPU`: `{}` | Safe jobs: `{}`\n\
         SIGILL risk without guard: `{}`\n\n\
         ## Recommended Agent Loop (JSON-first)\n\
         1. `blood_booster audit --json` — inspect `blood`, `bloodc`, `clang>=16`, `lld`, `wasm-ld`, MSVC, ISA.\n\
         2. `blood_booster doctor . --json` — check `BLOOD_CPU`, Defender, `allow_ffi`, unaudited crypto imports.\n\
         3. `blood_booster opt-blood . --cost=fma --json` — certified E-Graph rewrites & `FastModU32` hints.\n\
         4. `blood_booster verify-sat \"<dimacs_or_preset>\" --strategy=portfolio --json` — 4-worker clause-sharing SAT portfolio.\n\
         5. `blood_booster pack <in> <out.pzr1> --json` / `unpack <in.pzr1> <out> --json` — 32-way parallel rANS cache/artifact packing.\n\
         6. `blood_booster run-boosted [--bloodc] [--pin-pcores] [--prewarm] -- <args...>` — hybrid P-core affinity + RAM prewarm.\n\
         7. `blood_booster measure . --json` — real LLVM/Clang/LLD A/B link & `llvm-objdump` counts.\n\
         8. `blood_booster export-ffi ./blood_boost_rt --with-itsec --json` — portable C-ABI SIMD + 4-wide EFT + AI/RMSNorm/Softmax/W1.58A8 + Goldilocks/Poly4 + IT-sec FFI\n\
            (replaces unaudited `std.crypto`/`pkg/crypto` in local packages with `allow_ffi: true`).\n",
        a.host_triple, a.isa_tier, a.recommended_blood_cpu, a.recommended_jobs, a.sigill_risk_without_guard
    );
    fs::write(&out, md).map_err(|e| format!("write {}: {e}", out.display()))?;
    Ok(out.to_string_lossy().to_string())
}

pub fn export_blood_defender_script(project_dir: &Path) -> Result<String, String> {
    fs::create_dir_all(project_dir).map_err(|e| format!("create dir {}: {e}", project_dir.display()))?;
    let out = project_dir.join("add_blood_defender_exclusions.ps1");
    let script = format!(
        "\u{FEFF}# BloodBooster v{BLOOD_BOOSTER_VERSION} Auditable Windows Defender Exclusion Script\n\
         # Run elevated ONLY if you trust these Blood/LLVM build directories.\n\
         param([switch]$Revert)\n\
         $ErrorActionPreference = 'Stop'\n\
         $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)\n\
         if (-not $isAdmin) {{ throw 'Run this script in an elevated (Administrator) PowerShell prompt.' }}\n\
         if (-not (Get-Command Add-MpPreference -ErrorAction SilentlyContinue)) {{ throw 'Windows Defender cmdlets unavailable.' }}\n\
         $paths = @(\n\
             (Join-Path $env:USERPROFILE '.blood'),\n\
             (Join-Path $env:LOCALAPPDATA 'blood\\cache'),\n\
             'C:\\Program Files\\LLVM\\bin',\n\
             (Join-Path (Get-Location) 'build'),\n\
             (Join-Path (Get-Location) 'target')\n\
         )\n\
         foreach ($p in $paths) {{\n\
             if ($p -and (Test-Path -LiteralPath $p)) {{\n\
                 try {{\n\
                     if ($Revert) {{ Remove-MpPreference -ExclusionPath $p }} else {{ Add-MpPreference -ExclusionPath $p }}\n\
                 }} catch {{ Write-Warning \"Defender update failed for $p : $_\" }}\n\
             }}\n\
         }}\n\
         Write-Host 'Done. Verify with: (Get-MpPreference).ExclusionPath' -ForegroundColor Green\n"
    );
    fs::write(&out, script).map_err(|e| format!("write {}: {e}", out.display()))?;
    Ok(out.to_string_lossy().to_string())
}

pub fn export_blood_toolchain_script(project_dir: &Path) -> Result<String, String> {
    fs::create_dir_all(project_dir).map_err(|e| format!("create dir {}: {e}", project_dir.display()))?;
    let out = project_dir.join("install_blood_toolchains.ps1");
    let script = format!(
        "# BloodBooster v{BLOOD_BOOSTER_VERSION} Opt-In Windows Toolchain Installer\n\
         $ErrorActionPreference = 'Stop'\n\
         if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {{ throw 'winget not found' }}\n\
         Write-Host 'Installing LLVM/Clang (16+)...' -ForegroundColor Cyan\n\
         winget install --id LLVM.LLVM -e --accept-source-agreements --accept-package-agreements\n\
         Write-Host 'Installing MSVC Build Tools (VCTools workload)...' -ForegroundColor Cyan\n\
         winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override \"--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended\"\n\
         Write-Host 'Done. Re-run: blood_booster audit' -ForegroundColor Green\n"
    );
    fs::write(&out, script).map_err(|e| format!("write {}: {e}", out.display()))?;
    Ok(out.to_string_lossy().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clang_major_and_cpu_sigill_guard_work() {
        assert_eq!(parse_clang_major("clang version 18.1.8 (https://llvm.org)"), 18);
        assert_eq!(parse_clang_major("Apple clang version 16.0.0 (clang-1600)"), 16);
        assert_eq!(parse_clang_major("unknown"), 0);

        let old_cpu = HostCpuIsaCaps { popcnt: true, ..Default::default() };
        let (_, rec_old, risk_old) = classify_blood_cpu_recommendation(&old_cpu, false);
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(rec_old, "generic");
            assert!(risk_old);
        }
        let v3_cpu = HostCpuIsaCaps { avx2: true, fma: true, bmi2: true, popcnt: true, ..Default::default() };
        let (tier_v3, rec_v3, risk_v3) = classify_blood_cpu_recommendation(&v3_cpu, false);
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(tier_v3, "x86-64-v3");
            assert_eq!(rec_v3, "x86-64-v3");
            assert!(!risk_v3);
        }
        let _ = (tier_v3, rec_v3, risk_v3, rec_old, risk_old);
    }

    #[test]
    fn apply_dry_run_restore_project_and_skill_work() {
        let dir = std::env::temp_dir().join(format!("bb_core_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let dry = apply_blood_boost(&BloodApplyOpts { dry_run: true, ..Default::default() }, Some(&dir), false)
            .expect("dry run");
        assert!(dry.dry_run && !dir.exists() && dry.preview_text.contains("blood_cpu ="));

        let app = apply_blood_boost(&BloodApplyOpts { cpu_mode: "generic".to_string(), ..Default::default() }, Some(&dir), false)
            .expect("apply");
        assert_eq!(app.blood_cpu_selected, "generic");
        assert!(dir.join("blood_env.toml").is_file());
        let ps1_txt = fs::read_to_string(dir.join("blood_env.ps1")).expect("ps1");
        assert!(!ps1_txt.contains("-notlike"), "blood_env.ps1 must avoid wildcard -notlike");
        if ps1_txt.contains("$env:PATH =") {
            assert!(ps1_txt.contains("-notcontains"));
        }
        assert_eq!(read_saved_blood_cpu(&dir).as_deref(), Some("generic"));
        restore_blood_boost(Some(&dir), false).expect("restore");
        assert!(!dir.join("blood_env.toml").exists());

        init_blood_project(&dir, false).expect("proj init");
        assert!(dir.join(".blood_booster/env.ps1").is_file());
        let skill = export_blood_agent_skill(&dir).expect("skill");
        assert!(Path::new(&skill).is_file());
        // Recursive doctor check must detect nested std.crypto import.
        let nested = dir.join("src/auth");
        fs::create_dir_all(&nested).expect("mkdir nested");
        fs::write(nested.join("crypto.blood"), "import std.crypto;\n").expect("write nested");
        let doc = inspect_blood_doctor(&dir);
        assert!(doc.checks.iter().any(|c| c.code == "unaudited_crypto"));
        assert_eq!(lld_proxy_flavor_for_host("x86_64-pc-windows-msvc"), "link");
        assert_eq!(lld_proxy_flavor_for_host("x86_64-unknown-linux-gnu"), "gnu");
        assert_eq!(lld_proxy_flavor_for_host("aarch64-apple-darwin"), "darwin");
        assert_eq!(lld_proxy_flavor_for_args("x86_64-pc-windows-msvc", &["-o".to_string(), "out.elf".to_string()]), "gnu");
        assert_eq!(lld_proxy_flavor_for_args("x86_64-pc-windows-msvc", &["/OUT:a.exe".to_string()]), "link");
        let v3_isa = HostCpuIsaCaps { avx2: true, fma: true, bmi2: true, popcnt: true, ..Default::default() };
        let old_isa = HostCpuIsaCaps { popcnt: true, ..Default::default() };
        assert!(is_blood_cpu_compatible("generic", &old_isa, false));
        #[cfg(target_arch = "x86_64")]
        {
            assert!(!is_blood_cpu_compatible("x86-64-v4", &v3_isa, false));
            assert!(!is_blood_cpu_compatible("x86-64-v3", &old_isa, false));
            assert!(is_blood_cpu_compatible("x86-64-v3", &v3_isa, false));
        }
        let _ = (&v3_isa, &old_isa);
        let a = probe_blood_host();
        let aj = format_blood_audit_json(&a);
        assert!(aj.starts_with('{') && aj.contains("\"blood_present\":"));
        let _ = fs::remove_dir_all(&dir);
    }
}
