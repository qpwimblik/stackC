//! HyperUnreal v2.0.0 — Stages 1 & 2 Engine:
//! - Stage 1A (`watch`): Live 2-phase Compile-vs-PIE Hybrid Process Governor (Toolhelp32 + EcoQoS).
//! - Stage 1B (`pso-kit`): Automated UE5 PSO Precaching & Pipeline Cache Stutter Kit.
//! - Stage 2A (`audit-cpp`): Whole-project C++ include/IWYU, unaligned atomic & `.Build.cs` cycle auditor.
//! - Stage 2B (`opt-tree`): Parallel multi-file certified E-Graph HLSL/C++ superoptimizer.
//! - Stage 2C (`analyze-perf`): UE5 `CsvProfiler` frame-time percentile & stutter classifier.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, `fan_out = 4`:
//! `crate::deep_hw`, `crate::hyper_unreal_core`, `crate::hyper_unreal_tsr`, `crate::ide_win32`.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use crate::deep_hw::detect_cpu_topology;
use crate::hyper_unreal_compat::{
    merge_ini_section_managed, parse_uproject_in_dir, write_text_checked,
};
use crate::hyper_unreal_core::HYPER_UNREAL_VERSION;
use crate::hyper_unreal_tsr::{backup_ini_once, opt_hlsl_or_cpp_file, HlslOptReport};

// ============================================================================
// Stage 1A: Live 2-Phase Compile-vs-PIE Hybrid Process Governor (`watch`)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct UeGovernorTickReport {
    pub phase: String,
    pub editor_pids: Vec<u32>,
    pub build_pids: Vec<u32>,
    pub shader_worker_pids: Vec<u32>,
    pub tuned_count: usize,
    pub summary: String,
}

#[cfg(windows)]
mod gov_win32 {
    use std::ffi::c_void;

    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const PROCESS_SET_INFORMATION: u32 = 0x0200;
    const PROCESS_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
    const PROCESS_POWER_THROTTLING_EXECUTION_SPEED: u32 = 1;
    const PROCESS_INFO_POWER_THROTTLING: u32 = 4;
    pub const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x0000_8000;
    pub const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
    pub const NORMAL_PRIORITY_CLASS: u32 = 0x0000_0020;

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; 260],
    }

    #[repr(C)]
    struct PowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> *mut c_void;
        fn Process32FirstW(snap: *mut c_void, pe: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(snap: *mut c_void, pe: *mut ProcessEntry32W) -> i32;
        fn OpenProcess(acc: u32, inh: i32, pid: u32) -> *mut c_void;
        fn CloseHandle(h: *mut c_void) -> i32;
        fn SetProcessAffinityMask(h: *mut c_void, mask: usize) -> i32;
        fn SetPriorityClass(h: *mut c_void, pri: u32) -> i32;
        fn GetModuleHandleA(name: *const u8) -> isize;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
    }

    type FnSpi = unsafe extern "system" fn(*mut c_void, u32, *const c_void, u32) -> i32;

    fn cached_set_process_information() -> Option<FnSpi> {
        static FN_SPI: std::sync::OnceLock<Option<FnSpi>> = std::sync::OnceLock::new();
        *FN_SPI.get_or_init(|| unsafe {
            let h_k32 = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
            if h_k32 == 0 {
                return None;
            }
            let p = GetProcAddress(h_k32, c"SetProcessInformation".as_ptr().cast());
            if p.is_null() {
                return None;
            }
            // SAFETY: `p` is non-null `SetProcessInformation` from `kernel32.dll` matching `FnSpi`.
            Some(std::mem::transmute_copy(&p))
        })
    }

    pub fn list_processes_lower() -> Vec<(u32, String)> {
        let mut out = Vec::new();
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap.is_null() || (snap as isize) == -1 {
                return out;
            }
            let mut pe = std::mem::zeroed::<ProcessEntry32W>();
            pe.dw_size = std::mem::size_of::<ProcessEntry32W>() as u32;
            if Process32FirstW(snap, &mut pe) != 0 {
                loop {
                    let end = pe.sz_exe_file.iter().position(|&c| c == 0).unwrap_or(260);
                    let name = String::from_utf16_lossy(&pe.sz_exe_file[..end]).to_ascii_lowercase();
                    out.push((pe.th32_process_id, name));
                    if Process32NextW(snap, &mut pe) == 0 {
                        break;
                    }
                }
            }
            let _ = CloseHandle(snap);
        }
        out
    }

    pub fn tune_process(pid: u32, affinity_mask: u64, priority_class: u32, disable_eco_qos: bool) -> bool {
        if pid == 0 {
            return false;
        }
        unsafe {
            let h = OpenProcess(PROCESS_SET_INFORMATION, 0, pid);
            if h.is_null() || (h as isize) == -1 {
                return false;
            }
            let mut ok = false;
            if affinity_mask != 0 && SetProcessAffinityMask(h, affinity_mask as usize) != 0 {
                ok = true;
            }
            if SetPriorityClass(h, priority_class) != 0 {
                ok = true;
            }
            if let Some(f) = cached_set_process_information() {
                let st = PowerThrottlingState {
                    version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                    control_mask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
                    state_mask: if disable_eco_qos { 0 } else { PROCESS_POWER_THROTTLING_EXECUTION_SPEED },
                };
                if f(h, PROCESS_INFO_POWER_THROTTLING, (&st as *const PowerThrottlingState).cast(), std::mem::size_of::<PowerThrottlingState>() as u32) != 0 {
                    ok = true;
                }
            }
            let _ = CloseHandle(h);
            ok
        }
    }
}

pub fn govern_ue_processes_once() -> UeGovernorTickReport {
    let topo = detect_cpu_topology();
    let logical_total = std::thread::available_parallelism().map_or(4, |n| n.get());
    let allow_affinity = topo.is_hybrid && logical_total <= 64 && topo.p_core_mask != 0;
    let full_mask = if allow_affinity { topo.p_core_mask | topo.e_core_mask } else { 0 };
    let mut editor_pids = Vec::new();
    let mut build_pids = Vec::new();
    let mut shader_worker_pids = Vec::new();

    let mut zen_pids = Vec::new();
    #[cfg(windows)]
    {
        for (pid, name) in gov_win32::list_processes_lower() {
            match name.as_str() {
                "unrealeditor.exe" | "unrealeditor-cmd.exe" | "ue4editor.exe" => editor_pids.push(pid),
                "zenserver.exe" => zen_pids.push(pid),
                "shadercompileworker.exe" | "unreallightmass.exe" | "dxc.exe" | "swarmagent.exe" => {
                    shader_worker_pids.push(pid)
                }
                "unrealbuildtool.exe"
                | "unrealheadertool.exe"
                | "ubaagent.exe"
                | "ubahost.exe"
                | "ubacacheservice.exe"
                | "cl.exe"
                | "clang-cl.exe"
                | "lld-link.exe"
                | "link.exe"
                | "unrealpak.exe" => build_pids.push(pid),
                _ => {}
            }
        }
    }

    let mut tuned_count = 0usize;
    let phase = if !editor_pids.is_empty() && (!shader_worker_pids.is_empty() || !build_pids.is_empty()) {
        #[cfg(windows)]
        {
            let editor_mask = if topo.is_hybrid && topo.p_core_mask != 0 {
                topo.p_core_mask
            } else {
                full_mask
            };
            for &pid in editor_pids.iter().chain(zen_pids.iter()) {
                if gov_win32::tune_process(pid, editor_mask, gov_win32::ABOVE_NORMAL_PRIORITY_CLASS, true) {
                    tuned_count += 1;
                }
            }
            let worker_mask = if topo.is_hybrid && topo.e_core_mask != 0 {
                topo.e_core_mask
            } else {
                full_mask
            };
            for &pid in shader_worker_pids.iter().chain(build_pids.iter()) {
                if gov_win32::tune_process(pid, worker_mask, gov_win32::BELOW_NORMAL_PRIORITY_CLASS, false) {
                    tuned_count += 1;
                }
            }
        }
        "EditorBackgroundCompile".to_string()
    } else if !build_pids.is_empty() || !shader_worker_pids.is_empty() {
        #[cfg(windows)]
        {
            for &pid in build_pids.iter().chain(shader_worker_pids.iter()) {
                if gov_win32::tune_process(pid, full_mask, gov_win32::NORMAL_PRIORITY_CLASS, true) {
                    tuned_count += 1;
                }
            }
        }
        "CompileBurst".to_string()
    } else if !editor_pids.is_empty() {
        // Restore Editor & ZenServer to full CPU mask once background compilation completes.
        #[cfg(windows)]
        {
            for &pid in editor_pids.iter().chain(zen_pids.iter()) {
                if gov_win32::tune_process(pid, full_mask, gov_win32::NORMAL_PRIORITY_CLASS, true) {
                    tuned_count += 1;
                }
            }
        }
        "EditorActive".to_string()
    } else {
        "Idle".to_string()
    };

    let summary = format!(
        "phase={phase} | hybrid={} | editor={} | zen={} | build={} | shader_workers={} | tuned={tuned_count}",
        topo.is_hybrid,
        editor_pids.len(),
        zen_pids.len(),
        build_pids.len(),
        shader_worker_pids.len()
    );
    UeGovernorTickReport {
        phase,
        editor_pids,
        build_pids,
        shader_worker_pids,
        tuned_count,
        summary,
    }
}

pub fn watch_ue_processes(max_ticks: Option<u32>, interval_ms: u64) -> String {
    let mut out = String::new();
    let step = Duration::from_millis(interval_ms.clamp(50, 10_000));
    let mut tick = 0u32;
    loop {
        let rep = govern_ue_processes_once();
        let line = format!("[tick {}] {}\n", tick + 1, rep.summary);
        print!("{line}");
        out.push_str(&line);
        tick += 1;
        if let Some(lim) = max_ticks {
            if tick >= lim {
                break;
            }
        }
        thread::sleep(step);
    }
    out
}

// ============================================================================
// Stage 1B: Automated PSO Stutter Kit (`pso-kit`)
// ============================================================================

pub fn apply_pso_kit(project_dir: &Path) -> Result<(String, String), String> {
    let cfg_dir = project_dir.join("Config");
    fs::create_dir_all(&cfg_dir).map_err(|e| format!("create Config: {e}"))?;
    let ini_path = cfg_dir.join("DefaultEngine.ini");
    let _ = backup_ini_once(&ini_path)?;
    let existing = if ini_path.is_file() {
        fs::read_to_string(&ini_path).unwrap_or_default()
    } else {
        String::new()
    };
    let uproj = parse_uproject_in_dir(project_dir);
    let caps = uproj.as_ref().and_then(|u| u.version_caps);
    let allow_precaching = caps.map(|c| c.supports_pso_precaching).unwrap_or(true);
    let allow_proxy_delay = caps.map(|c| c.supports_pso_proxy_delay).unwrap_or(true);
    let mut kvs = Vec::new();
    if allow_precaching {
        kvs.push("r.PSOPrecaching=1".to_string());
    }
    if allow_proxy_delay {
        kvs.push("r.PSOPrecache.Components=1".to_string());
        kvs.push("r.PSOPrecache.ProxyCreationWhenPSOReady=1".to_string());
        kvs.push("r.PSOPrecache.ProxyCreationDelayStrategy=1".to_string());
        kvs.push("r.PSOPrecache.GlobalShaders=1".to_string());
        kvs.push("r.SkipDrawOnPSOPrecaching=0".to_string());
    }
    kvs.extend([
        "r.ShaderPipelineCache.Enabled=1".to_string(),
        "r.ShaderPipelineCache.AutoSaveTime=30".to_string(),
        "r.ShaderPipelineCache.BatchTime=16.0".to_string(),
        "r.ShaderPipelineCache.PrecompileBatchTime=0".to_string(),
        "r.ShaderPipelineCache.StartupMode=3".to_string(),
        "r.D3D12.PSO.DriverOptimizedDiskCache=1".to_string(),
    ]);
    let out = merge_ini_section_managed(&existing, "[/Script/Engine.RendererSettings]", "pso", &kvs);
    write_text_checked(&ini_path, &out)?;

    let default_proj = uproj
        .as_ref()
        .map(|u| u.path.to_string_lossy().replace('\'', "''"))
        .unwrap_or_default();
    let default_name = uproj
        .as_ref()
        .map(|u| u.name.replace('\'', "''"))
        .unwrap_or_else(|| "MyGame".to_string());
    let default_eng = uproj
        .and_then(|u| u.matched_engine)
        .map(|p| p.to_string_lossy().replace('\'', "''"))
        .unwrap_or_default();
    let ps1_path = project_dir.join("build_ue5_pso_cache.ps1");
    let ps1 = format!(
        "# HyperUnreal v{HYPER_UNREAL_VERSION} — Automated UE5 PSO Pipeline Cache Bundler\n\
         param(\n\
             [string]$EngineDir = '{default_eng}',\n\
             [string]$UProjectPath = '{default_proj}',\n\
             [string]$ProjectName = '{default_name}'\n\
         )\n\
         $ErrorActionPreference = 'Stop'\n\
         if (-not $EngineDir -or -not (Test-Path $EngineDir)) {{ throw 'Pass -EngineDir pointing to your UE5 installation.' }}\n\
         if (-not $UProjectPath -or -not (Test-Path $UProjectPath)) {{ throw 'Pass -UProjectPath pointing to your .uproject file.' }}\n\
         $cmd = Join-Path $EngineDir 'Engine\\Binaries\\Win64\\UnrealEditor-Cmd.exe'\n\
         if (-not (Test-Path $cmd)) {{ throw \"UnrealEditor-Cmd.exe not found at $cmd\" }}\n\
         $projDir = Split-Path -Parent $UProjectPath\n\
         if (-not $projDir) {{ $projDir = (Get-Location).Path }}\n\
         $outDir = Join-Path $projDir 'Content\\PipelineCaches\\Windows'\n\
         New-Item -ItemType Directory -Force -Path $outDir | Out-Null\n\
         $recFiles = @(Get-ChildItem -Path (Join-Path $projDir 'Saved\\CollectedPSOs') -Filter '*.rec.upipelinecache' -Recurse -ErrorAction SilentlyContinue)\n\
         if ($recFiles.Count -eq 0) {{\n\
             Write-Host 'No .rec.upipelinecache files found in Saved\\CollectedPSOs yet. Run a capture session with -logpso first.' -ForegroundColor Yellow\n\
             exit 0\n\
         }}\n\
         $shk = Get-ChildItem -Path (Join-Path $projDir 'Saved\\Cooked') -Filter '*.shk' -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1\n\
         if (-not $shk) {{ throw 'No .shk shader hash key file found in Saved\\Cooked.' }}\n\
         $recArgs = @($recFiles | ForEach-Object {{ $_.FullName }})\n\
         & $cmd $UProjectPath -run=ShaderPipelineCacheTools expand @recArgs $shk.FullName (Join-Path $outDir \"${{ProjectName}}_PCD3D_SM6.spc\")\n\
         if ($LASTEXITCODE -ne 0) {{ throw \"ShaderPipelineCacheTools failed ($LASTEXITCODE)\" }}\n\
         Write-Host \"PSO cache bundle written to $outDir\" -ForegroundColor Green\n"
    );
    write_text_checked(&ps1_path, &ps1)?;
    Ok((
        ini_path.to_string_lossy().to_string(),
        ps1_path.to_string_lossy().to_string(),
    ))
}

// ============================================================================
// Stage 2A: Whole-Project C++ Include / Module Cycle / Atomic Auditor
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct CppAuditReport {
    pub root: String,
    pub files_scanned: usize,
    pub heavy_header_includes: Vec<String>,
    pub unaligned_atomics: Vec<String>,
    pub module_cycles: Vec<String>,
    pub legacy_target_warnings: Vec<String>,
}

fn strip_c_comments_lines(src: &str) -> Vec<(usize, String)> {
    let src = src.strip_prefix('\u{feff}').unwrap_or(src);
    let mut out = Vec::new();
    let mut in_block = false;
    for (idx, line) in src.lines().enumerate() {
        let b = line.as_bytes();
        let mut clean = String::with_capacity(line.len());
        let mut i = 0usize;
        let mut quote: u8 = 0;
        while i < b.len() {
            if in_block {
                if i + 1 < b.len() && b[i] == b'*' && b[i + 1] == b'/' {
                    in_block = false;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if quote != 0 {
                clean.push(b[i] as char);
                if b[i] == b'\\' && i + 1 < b.len() {
                    clean.push(b[i + 1] as char);
                    i += 2;
                    continue;
                }
                if b[i] == quote {
                    quote = 0;
                }
                i += 1;
                continue;
            }
            if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'/' {
                break;
            }
            if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
                in_block = true;
                i += 2;
                continue;
            }
            if b[i] == b'"' || b[i] == b'\'' {
                quote = b[i];
            }
            clean.push(b[i] as char);
            i += 1;
        }
        let t = clean.trim();
        if !t.is_empty() {
            out.push((idx + 1, t.to_string()));
        }
    }
    out
}

fn extract_quoted_items(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(q1) = rest.find('"') {
        let after = &rest[q1 + 1..];
        let Some(q2) = after.find('"') else {
            break;
        };
        let item = after[..q2].trim();
        if !item.is_empty() {
            out.push(item.to_string());
        }
        rest = &after[q2 + 1..];
    }
    out
}

fn find_cycles_dfs(
    node: &str,
    graph: &HashMap<String, Vec<String>>,
    visiting: &mut HashSet<String>,
    visited: &mut HashSet<String>,
    stack: &mut Vec<String>,
    cycles: &mut Vec<String>,
) {
    if visited.contains(node) {
        return;
    }
    visiting.insert(node.to_string());
    stack.push(node.to_string());
    if let Some(deps) = graph.get(node) {
        for dep in deps {
            if !graph.contains_key(dep) {
                continue;
            }
            if visiting.contains(dep) {
                if let Some(pos) = stack.iter().position(|n| n == dep) {
                    let mut c: Vec<String> = stack[pos..].to_vec();
                    c.push(dep.clone());
                    let desc = c.join(" -> ");
                    if !cycles.contains(&desc) {
                        cycles.push(desc);
                    }
                }
            } else {
                find_cycles_dfs(dep, graph, visiting, visited, stack, cycles);
            }
        }
    }
    stack.pop();
    visiting.remove(node);
    visited.insert(node.to_string());
}

pub fn audit_cpp_project(project_dir: &Path) -> Result<CppAuditReport, String> {
    if !project_dir.is_dir() {
        return Err(format!("Directory not found: {}", project_dir.display()));
    }
    let heavy_names = [
        "Engine.h",
        "EngineMinimal.h",
        "KismetSystemLibrary.h",
        "GameplayStatics.h",
    ];
    let mut rep = CppAuditReport {
        root: project_dir.to_string_lossy().to_string(),
        ..Default::default()
    };
    let mut dep_graph: HashMap<String, Vec<String>> = HashMap::new();
    let mut stack = vec![project_dir.to_path_buf()];

    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for ent in rd.flatten() {
            let Ok(ft) = ent.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let p = ent.path();
            if ft.is_dir() {
                let nm = ent.file_name().to_string_lossy().to_ascii_lowercase();
                if matches!(nm.as_str(), ".git" | "node_modules" | "intermediate" | "saved" | "binaries" | "deriveddatacache" | "target") {
                    continue;
                }
                stack.push(p);
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            let fname = p
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            let flow = fname.to_ascii_lowercase();
            let is_header = flow.ends_with(".h") || flow.ends_with(".hpp");
            let is_cpp = flow.ends_with(".cpp");
            let is_build_cs = flow.ends_with(".build.cs");
            let is_target_cs = flow.ends_with(".target.cs");
            if !is_header && !is_cpp && !is_build_cs && !is_target_cs {
                continue;
            }
            let Ok(txt) = fs::read_to_string(&p) else {
                continue;
            };
            rep.files_scanned += 1;
            let rel = p
                .strip_prefix(project_dir)
                .map(|r| r.to_string_lossy().to_string())
                .unwrap_or_else(|_| fname.clone());
            let clean_lines = strip_c_comments_lines(&txt);

            if is_target_cs {
                for (ln, line) in &clean_lines {
                    if line.contains("BuildSettingsVersion.V2")
                        || line.contains("BuildSettingsVersion.V3")
                        || line.contains("BuildSettingsVersion.V4")
                    {
                        rep.legacy_target_warnings.push(format!(
                            "{rel}:{ln}: {line} (consider BuildSettingsVersion.V5+ for UE 5.4-5.7)"
                        ));
                    }
                }
                continue;
            }

            if is_build_cs {
                let mod_name = fname
                    .strip_suffix(".Build.cs")
                    .or_else(|| fname.strip_suffix(".build.cs"))
                    .unwrap_or(&fname)
                    .to_string();
                let mut deps = Vec::new();
                let mut in_dep = false;
                for (_ln, line) in &clean_lines {
                    if line.contains("PublicDependencyModuleNames") || line.contains("PrivateDependencyModuleNames") {
                        in_dep = true;
                    }
                    if in_dep {
                        deps.extend(extract_quoted_items(line));
                        if line.contains(';') {
                            in_dep = false;
                        }
                    }
                }
                dep_graph.insert(mod_name, deps);
                continue;
            }

            let mut prev_line = "";
            for (ln, t) in &clean_lines {
                if is_header && t.starts_with("#include") {
                    let is_heavy = heavy_names.iter().any(|h| {
                        let q = format!("\"{h}\"");
                        let s = format!("/{h}\"");
                        let a = format!("<{h}>");
                        let as_ = format!("/{h}>");
                        t.contains(&q) || t.contains(&s) || t.contains(&a) || t.contains(&as_)
                    }) || (t.contains("Components/") && t.ends_with(".h\""));
                    if is_heavy {
                        rep.heavy_header_includes.push(format!("{rel}:{ln}: {t}"));
                    }
                }
                if (t.contains("std::atomic<") || t.contains("TAtomic<"))
                    && !t.contains("alignas(64)")
                    && !prev_line.contains("alignas(64)")
                {
                    rep.unaligned_atomics.push(format!("{rel}:{ln}: {t}"));
                }
                prev_line = t.as_str();
            }
        }
    }

    let mut visiting = HashSet::new();
    let mut visited = HashSet::new();
    let mut dfs_stack = Vec::new();
    let keys: Vec<String> = dep_graph.keys().cloned().collect();
    for k in keys {
        find_cycles_dfs(&k, &dep_graph, &mut visiting, &mut visited, &mut dfs_stack, &mut rep.module_cycles);
    }
    Ok(rep)
}

pub fn format_cpp_audit(r: &CppAuditReport) -> String {
    let mut s = String::with_capacity(768);
    let _ = writeln!(s, "=== HyperUnreal v{} C++ Include / Module Audit ===", HYPER_UNREAL_VERSION);
    let _ = writeln!(
        s,
        "Root: {} | files={} | heavy_headers={} | unaligned_atomics={} | module_cycles={} | legacy_targets={}",
        r.root,
        r.files_scanned,
        r.heavy_header_includes.len(),
        r.unaligned_atomics.len(),
        r.module_cycles.len(),
        r.legacy_target_warnings.len()
    );
    for t in &r.legacy_target_warnings {
        let _ = writeln!(s, "  [TARGET] {t}");
    }
    for c in &r.module_cycles {
        let _ = writeln!(s, "  [CYCLE] {c}");
    }
    for h in r.heavy_header_includes.iter().take(20) {
        let _ = writeln!(s, "  [HEADER] {h}  (prefer forward declaration + .cpp include)");
    }
    for a in r.unaligned_atomics.iter().take(15) {
        let _ = writeln!(s, "  [ATOMIC] {a}  (consider alignas(64) to prevent false sharing)");
    }
    s
}

// ============================================================================
// Stage 2B: Parallel Multi-File Shader/C++ Superoptimizer (`opt-tree`)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct TreeOptReport {
    pub root: String,
    pub cost_model: String,
    pub files_scanned: usize,
    pub total_findings: usize,
    pub reports: Vec<HlslOptReport>,
}

pub fn opt_project_tree(root: &Path, cost_mode: &str) -> Result<TreeOptReport, String> {
    if !root.is_dir() {
        return Err(format!("Directory not found: {}", root.display()));
    }
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for ent in rd.flatten() {
            let Ok(ft) = ent.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let p = ent.path();
            if ft.is_dir() {
                let nm = ent.file_name().to_string_lossy().to_ascii_lowercase();
                if !matches!(nm.as_str(), ".git" | "node_modules" | "intermediate" | "saved" | "binaries" | "deriveddatacache" | "target") {
                    stack.push(p);
                }
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            let ext = p
                .extension()
                .map(|e| e.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            if matches!(ext.as_str(), "usf" | "ush" | "hlsl" | "cpp" | "h" | "hpp") {
                files.push(p);
            }
        }
    }

    let next_idx = AtomicUsize::new(0);
    let workers = 6usize.min(files.len().max(1));
    let mut bucket: Vec<Vec<HlslOptReport>> = (0..workers).map(|_| Vec::new()).collect();
    std::thread::scope(|sc| {
        for slot in &mut bucket {
            let files_ref = &files;
            let idx_ref = &next_idx;
            sc.spawn(move || loop {
                let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                if i >= files_ref.len() {
                    break;
                }
                if let Ok(r) = opt_hlsl_or_cpp_file(&files_ref[i], cost_mode) {
                    if !r.hits.is_empty() {
                        slot.push(r);
                    }
                }
            });
        }
    });

    let mut reports = Vec::new();
    let mut total_findings = 0usize;
    for b in bucket {
        for r in b {
            total_findings += r.hits.len();
            reports.push(r);
        }
    }
    reports.sort_by(|a, b| b.hits.len().cmp(&a.hits.len()).then_with(|| a.path.cmp(&b.path)));

    Ok(TreeOptReport {
        root: root.to_string_lossy().to_string(),
        cost_model: cost_mode.to_string(),
        files_scanned: files.len(),
        total_findings,
        reports,
    })
}

pub fn format_tree_opt(r: &TreeOptReport) -> String {
    let mut s = String::with_capacity(768);
    let _ = writeln!(s, "=== HyperUnreal v{} Parallel Shader/C++ Superopt ({}) ===", HYPER_UNREAL_VERSION, r.cost_model);
    let _ = writeln!(
        s,
        "Root: {} | files_scanned={} | files_with_wins={} | total_findings={}",
        r.root, r.files_scanned, r.reports.len(), r.total_findings
    );
    for fr in r.reports.iter().take(20) {
        let _ = writeln!(s, "  {} ({} findings):", fr.path, fr.hits.len());
        for h in fr.hits.iter().take(5) {
            let _ = writeln!(s, "    [{}] L{}: {}", h.kind, h.line, h.detail);
        }
    }
    s
}

// ============================================================================
// Stage 2C: UE5 CsvProfiler Frame-Time & Stutter Classifier (`analyze-perf`)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct UePerfCsvReport {
    pub path: String,
    pub samples: usize,
    pub avg_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub low_1pct_fps: f64,
    pub low_01pct_fps: f64,
    pub hitches_25ms: usize,
    pub hitches_50ms: usize,
    pub primary_bottleneck: String,
    pub recommendation: String,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn split_csv_row(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"' {
            in_quotes = true;
        } else if ch == ',' {
            fields.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    fields.push(cur.trim().to_string());
    fields
}

pub fn analyze_ue_perf_csv(csv_path: &Path) -> Result<UePerfCsvReport, String> {
    let raw_txt = fs::read_to_string(csv_path)
        .map_err(|e| format!("read csv {}: {e}", csv_path.display()))?;
    let txt = raw_txt.strip_prefix('\u{feff}').unwrap_or(&raw_txt);
    let mut lines = txt.lines();
    let Some(header_line) = lines.next() else {
        return Err("Empty CSV file".to_string());
    };
    let headers: Vec<String> = split_csv_row(header_line)
        .into_iter()
        .map(|h| h.to_ascii_lowercase())
        .collect();
    // Priority-ordered search: earlier keys always win over broader fallbacks (e.g. "frametime" before "total").
    let find_col = |keys: &[&str]| -> Option<usize> {
        for k in keys {
            if let Some(pos) = headers.iter().position(|h| h.contains(k)) {
                return Some(pos);
            }
        }
        None
    };

    let c_frame = find_col(&["frametime", "frame_ms", "frame ms", "total", "frame"])
        .ok_or_else(|| "CSV missing FrameTime column".to_string())?;
    let c_gt = find_col(&["gamethread", "game thread"]);
    let c_rt = find_col(&["renderthread", "render thread"]);
    let c_rhi = find_col(&["rhithread", "rhi thread", "rhit"]);
    let c_gpu = find_col(&["gpuframetime", "gputime", "gpu time", "gpu/total"]);
    let c_gc = find_col(&["gctime", "gc time", "gc/mark", "gc/sweep", "garbage"]);
    let c_pso = find_col(&["shadercompile", "pso", "pipeline"]);

    let mut frames = Vec::new();
    let (mut gt_sum, mut rt_sum, mut rhi_sum, mut gpu_sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut gt_n, mut rt_n, mut rhi_n, mut gpu_n) = (0usize, 0usize, 0usize, 0usize);
    let (mut gc_spikes, mut pso_spikes) = (0usize, 0usize);
    let (mut h25, mut h50) = (0usize, 0usize);

    for line in lines {
        let cols = split_csv_row(line);
        let Some(ft) = cols.get(c_frame).and_then(|v| v.parse::<f64>().ok()) else {
            continue;
        };
        if !ft.is_finite() || ft <= 0.0 {
            continue;
        }
        frames.push(ft);
        if ft >= 25.0 {
            h25 += 1;
        }
        if ft >= 50.0 {
            h50 += 1;
        }
        if let Some(i) = c_gt {
            if let Some(v) = cols.get(i).and_then(|s| s.trim().parse::<f64>().ok()) {
                gt_sum += v;
                gt_n += 1;
            }
        }
        if let Some(i) = c_rt {
            if let Some(v) = cols.get(i).and_then(|s| s.trim().parse::<f64>().ok()) {
                rt_sum += v;
                rt_n += 1;
            }
        }
        if let Some(i) = c_rhi {
            if let Some(v) = cols.get(i).and_then(|s| s.trim().parse::<f64>().ok()) {
                rhi_sum += v;
                rhi_n += 1;
            }
        }
        if let Some(i) = c_gpu {
            if let Some(v) = cols.get(i).and_then(|s| s.trim().parse::<f64>().ok()) {
                gpu_sum += v;
                gpu_n += 1;
            }
        }
        if let Some(i) = c_gc {
            if let Some(v) = cols.get(i).and_then(|s| s.trim().parse::<f64>().ok()) {
                if v >= 10.0 {
                    gc_spikes += 1;
                }
            }
        }
        if let Some(i) = c_pso {
            if let Some(v) = cols.get(i).and_then(|s| s.trim().parse::<f64>().ok()) {
                if v >= 5.0 {
                    pso_spikes += 1;
                }
            }
        }
    }
    if frames.is_empty() {
        return Err("No valid FrameTime rows found in CSV".to_string());
    }
    let avg_ms = frames.iter().sum::<f64>() / (frames.len() as f64);
    frames.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50_ms = percentile_sorted(&frames, 0.50);
    let p95_ms = percentile_sorted(&frames, 0.95);
    let p99_ms = percentile_sorted(&frames, 0.99);
    let p999_ms = percentile_sorted(&frames, 0.999);
    let low_1pct_fps = if p99_ms > 0.01 { 1000.0 / p99_ms } else { 0.0 };
    let low_01pct_fps = if p999_ms > 0.01 { 1000.0 / p999_ms } else { 0.0 };

    let gt_avg = if gt_n > 0 { gt_sum / gt_n as f64 } else { 0.0 };
    let rt_avg = if rt_n > 0 { rt_sum / rt_n as f64 } else { 0.0 };
    let rhi_avg = if rhi_n > 0 { rhi_sum / rhi_n as f64 } else { 0.0 };
    let gpu_avg = if gpu_n > 0 { gpu_sum / gpu_n as f64 } else { 0.0 };

    let (bottleneck, rec) = if pso_spikes > 0 {
        ("Shader/PSO Spike", "Run `hyper_unreal pso-kit <project>` and bundle .spc via ShaderPipelineCacheTools")
    } else if gc_spikes > 0 {
        ("GC Hitch", "Reduce UObject allocations in Tick(), pool actors, or tune incremental GC budget")
    } else if gpu_avg > 0.0 && gpu_avg >= gt_avg * 1.15 && gpu_avg >= rt_avg * 1.15 && gpu_avg >= rhi_avg * 1.15 {
        ("GPU Bound", "Lower TSR ScreenPercentage (`apply-tsr --preset=perf`), enable r.TSR.History.R11G11B10=1")
    } else if rhi_avg > 0.0 && rhi_avg >= gt_avg * 1.15 && rhi_avg >= rt_avg * 1.15 && rhi_avg >= gpu_avg * 1.15 {
        ("RHIThread Bound", "Reduce state/draw-call churn, enable PSO precaching & bindless/ISM batching")
    } else if rt_avg > 0.0 && rt_avg >= gt_avg * 1.15 && rt_avg >= gpu_avg * 1.15 {
        ("RenderThread Bound", "Audit draw calls/materials, enable Instanced Static Meshes & BalTrit64 culling")
    } else if gt_avg > 0.0 && gt_avg >= gpu_avg * 1.15 && gt_avg >= rt_avg * 1.15 {
        ("GameThread CPU Bound", "Run `hyper_unreal audit-cpp`, avoid Blueprint Tick(), adopt HyperUnrealMath.h SIMD")
    } else {
        ("Balanced", "Pipeline balanced; inspect P99 spikes or run `hyper_unreal watch` during profiling")
    };

    Ok(UePerfCsvReport {
        path: csv_path.to_string_lossy().to_string(),
        samples: frames.len(),
        avg_ms,
        p50_ms,
        p95_ms,
        p99_ms,
        low_1pct_fps,
        low_01pct_fps,
        hitches_25ms: h25,
        hitches_50ms: h50,
        primary_bottleneck: bottleneck.to_string(),
        recommendation: rec.to_string(),
    })
}

pub fn format_perf_csv(r: &UePerfCsvReport) -> String {
    format!(
        "=== HyperUnreal v{} UE5 CsvProfiler Analysis ===\n\
         File             : {} ({} frames)\n\
         Frame Time       : avg={:.2} ms | P50={:.2} | P95={:.2} | P99={:.2} ms\n\
         Lows             : 1% Low={:.1} FPS | 0.1% Low={:.1} FPS\n\
         Hitches          : >=25ms={} | >=50ms={}\n\
         Bottleneck       : {}\n\
         Action           : {}\n",
        HYPER_UNREAL_VERSION,
        r.path, r.samples, r.avg_ms, r.p50_ms, r.p95_ms, r.p99_ms,
        r.low_1pct_fps, r.low_01pct_fps, r.hitches_25ms, r.hitches_50ms,
        r.primary_bottleneck, r.recommendation
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pso_kit_cpp_audit_tree_opt_and_csv_classifier_work() {
        let base = std::env::temp_dir().join(format!("hu_dev_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let mod_a = base.join("Source/ModA");
        let mod_b = base.join("Source/ModB");
        fs::create_dir_all(&mod_a).expect("mkdir a");
        fs::create_dir_all(&mod_b).expect("mkdir b");

        let (ini, ps1) = apply_pso_kit(&base).expect("pso kit");
        let ini_txt = fs::read_to_string(&ini).expect("ini");
        assert!(ini_txt.contains("r.PSOPrecaching=1"));
        assert!(ini_txt.contains("r.PSOPrecache.ProxyCreationWhenPSOReady=1"));
        assert!(ini_txt.contains("r.SkipDrawOnPSOPrecaching=0"));
        assert!(Path::new(&ps1).is_file());

        fs::write(mod_a.join("ModA.Build.cs"), "PublicDependencyModuleNames.AddRange(new string[] { \"ModB\" });\n").expect("a");
        fs::write(mod_b.join("ModB.Build.cs"), "PublicDependencyModuleNames.AddRange(new string[] { \"ModA\" });\n").expect("b");
        fs::write(
            mod_a.join("Foo.h"),
            "/* #include \"Engine.h\"\nstd::atomic<int> CommentedOut; */\n#include \"MyEngine.h\"\n#include \"Engine.h\"\nstd::atomic<int> Counter;\n",
        )
        .expect("h");
        fs::write(
            base.join("Source/Demo.Target.cs"),
            "public class DemoTarget : TargetRules { public DemoTarget(TargetInfo T) : base(T) { DefaultBuildSettings = BuildSettingsVersion.V2; } }\n",
        )
        .expect("target");
        fs::write(mod_a.join("Math.usf"), "float r = ((x * 1) + 0) + ((x * 1) + 0);\nfloat k = 1.0 / sqrt(y);\n").expect("usf");

        let cpp = audit_cpp_project(&base).expect("audit cpp");
        assert_eq!(cpp.heavy_header_includes.len(), 1);
        assert_eq!(cpp.unaligned_atomics.len(), 1);
        assert!(!cpp.module_cycles.is_empty());
        assert_eq!(cpp.legacy_target_warnings.len(), 1);

        let to = opt_project_tree(&base, "fma").expect("opt tree");
        assert!(to.total_findings >= 2);

        let csv = base.join("perf.csv");
        // Put "TotalMemory" BEFORE "FrameTime" to verify priority-ordered column matching.
        fs::write(
            &csv,
            "\"TotalMemory\",\"FrameTime\",\"GameThreadTime\",\"RenderThreadTime\",\"RHIThreadTime\",\"GPUFrameTime\",\"GCTime\",\"ShaderCompile\"\n\
             4096,16.5,8.0,7.0,6.0,15.5,0,0\n\
             4100,18.2,8.5,7.5,6.2,17.0,0,0\n\
             4200,28.0,9.0,8.0,7.0,26.5,0,0\n",
        )
        .expect("csv");
        let pr = analyze_ue_perf_csv(&csv).expect("analyze csv");
        assert_eq!(pr.samples, 3);
        assert_eq!(pr.primary_bottleneck, "GPU Bound");
        assert_eq!(pr.hitches_25ms, 1);

        let g = govern_ue_processes_once();
        assert!(!g.phase.is_empty());

        // Quote-aware CSV rows with commas inside "events" + GPU/Total header.
        let csv_q = base.join("perf_quoted.csv");
        fs::write(
            &csv_q,
            "\"events\",\"FrameTime\",\"GameThreadTime\",\"RenderThreadTime\",\"GPU/Total\"\n\
             \"Spawn,Boss\",16.0,5.0,6.0,15.0\n\
             \"Cutscene,End\",20.0,6.0,7.0,19.0\n",
        )
        .expect("csv_q");
        let pq = analyze_ue_perf_csv(&csv_q).expect("analyze csv_q");
        assert_eq!(pq.samples, 2);
        assert_eq!(pq.primary_bottleneck, "GPU Bound");
        let _ = fs::remove_dir_all(&base);
    }
}
