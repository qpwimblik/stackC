//! Comprehensive MS-DOS 4.10–6.22 Shell Commands, Environment, Wildcard File Tools,
//! Redirection, Compatibility Presets, and Batch Control for HyperDOS 4+.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::dos_cfg::{solve_dos_resources_sat, user_appdata_root, CpuEra, DosConfig, DosResourcePlan};
use crate::dos_compat_engine::audit_dos_library;
use crate::dos_cpu::{wildcard_match, DosMount, DosVfs};
use crate::dos_exodos_vpc::{
    all_vpc_archetypes, apply_vpc_to_cfg, audit_exodos_collection, diagnose_and_self_heal_launch,
    import_exodos_game_dir, lookup_vpc_archetype_by_name, VpcCompatLedger,
};

#[derive(Clone, Debug)]
pub struct DosShellEnv {
    pub vars: BTreeMap<String, String>,
    pub last_errorlevel: u8,
    pub echo_on: bool,
    pub keyb_layout: String,
    pub compat_profile: String,
}

impl Default for DosShellEnv {
    fn default() -> Self {
        let mut vars = BTreeMap::new();
        vars.insert("COMSPEC".into(), "Z:\\COMMAND.COM".into());
        vars.insert("PATH".into(), "Z:\\".into());
        vars.insert("PROMPT".into(), "$P$G".into());
        vars.insert("TEMP".into(), "C:\\TEMP".into());
        vars.insert("TMP".into(), "C:\\TEMP".into());
        vars.insert("DOSVER".into(), "4.10".into());
        Self {
            vars,
            last_errorlevel: 0,
            echo_on: true,
            keyb_layout: "us".into(),
            compat_profile: "auto".into(),
        }
    }
}

impl DosShellEnv {
    pub fn get_var_ci(&self, key: &str) -> Option<&str> {
        let up = key.trim().to_ascii_uppercase();
        if up == "ERRORLEVEL" {
            return None;
        }
        self.vars.get(&up).map(|s| s.as_str())
    }

    pub fn set_var_ci(&mut self, key: &str, val: &str) {
        let up = key.trim().to_ascii_uppercase();
        if up.is_empty() {
            return;
        }
        if val.is_empty() {
            self.vars.remove(&up);
        } else {
            self.vars.insert(up, val.to_string());
        }
    }

    /// Expands `%VAR%` and `%ERRORLEVEL%` in a DOS command line.
    pub fn expand_vars(&self, line: &str) -> String {
        let mut out = String::with_capacity(line.len());
        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'%' {
                if let Some(rel_end) = bytes[i + 1..].iter().position(|&b| b == b'%') {
                    let name = &line[i + 1..i + 1 + rel_end];
                    if name.is_empty() {
                        out.push('%');
                        i += 2;
                        continue;
                    }
                    if name.eq_ignore_ascii_case("ERRORLEVEL") {
                        out.push_str(&self.last_errorlevel.to_string());
                        i += 2 + rel_end;
                        continue;
                    }
                    if let Some(val) = self.get_var_ci(name) {
                        out.push_str(val);
                        i += 2 + rel_end;
                        continue;
                    }
                    if name.chars().all(|c| c.is_ascii_digit()) {
                        out.push_str(&line[i..i + 2 + rel_end]);
                        i += 2 + rel_end;
                        continue;
                    }
                    i += 2 + rel_end;
                    continue;
                }
            }
            let ch = line[i..].chars().next().unwrap_or('\0');
            out.push(ch);
            i += ch.len_utf8();
        }
        out
    }

    /// Splits trailing `> file` (append=false) or `>> file` (append=true) redirection outside quotes/parens.
    pub fn split_redirection(line: &str) -> (String, Option<(String, bool)>) {
        let mut in_quotes = false;
        let mut paren_depth = 0usize;
        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'"' => in_quotes = !in_quotes,
                b'(' if !in_quotes => paren_depth += 1,
                b')' if !in_quotes => paren_depth = paren_depth.saturating_sub(1),
                b'>' if !in_quotes && paren_depth == 0 && (i == 0 || bytes[i - 1] != b'-') => {
                    let append = i + 1 < bytes.len() && bytes[i + 1] == b'>';
                    let target_start = if append { i + 2 } else { i + 1 };
                    let cmd_part = line[..i].trim().to_string();
                    let file_part = line[target_start..].trim().trim_matches('"').to_string();
                    if !file_part.is_empty() {
                        return (cmd_part, Some((file_part, append)));
                    }
                }
                _ => {}
            }
            i += 1;
        }
        (line.to_string(), None)
    }
}

fn dos_civil_ymd_hms() -> (i32, u32, u32, u32, u32, u32) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86400) as i64;
    let sod = (secs % 86400) as u32;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = (y + if m <= 2 { 1 } else { 0 }) as i32;
    (yr, m as u32, d as u32, sod / 3600, (sod % 3600) / 60, sod % 60)
}

fn cmd_dos_dir(rest: &str, vfs: &DosVfs) -> String {
    let mut wide = false;
    let mut bare = false;
    let mut sub = false;
    let mut target = String::new();
    for tok in rest.split_whitespace() {
        let up = tok.to_ascii_uppercase();
        if up == "/W" { wide = true; }
        else if up == "/B" { bare = true; }
        else if up == "/S" { sub = true; }
        else if !up.starts_with('/') && target.is_empty() {
            target = tok.trim_matches('"').to_string();
        }
    }
    let (dir_spec, pat) = if target.is_empty() {
        (String::new(), "*.*".to_string())
    } else if target.contains('*') || target.contains('?') {
        match target.rsplit_once(['\\', '/']) {
            Some((d, p)) => (if d.is_empty() { "\\".into() } else { d.into() }, p.into()),
            None => (String::new(), target),
        }
    } else if vfs.is_dir(&target) {
        (target, "*.*".to_string())
    } else {
        match target.rsplit_once(['\\', '/']) {
            Some((d, p)) => (if d.is_empty() { "\\".into() } else { d.into() }, p.into()),
            None => (String::new(), target),
        }
    };

    if sub {
        let tree = match vfs.list_tree_recursive(&dir_spec, 5) {
            Ok(t) => t,
            Err(e) => return format!("DIR error: {}", e),
        };
        let mut lines = Vec::new();
        for (_, it, full) in tree {
            if wildcard_match(&pat, &it.name) {
                if bare { lines.push(full); } else { lines.push(format!("  {:<10} {}", if it.is_dir { "<DIR>".into() } else { format!("{}", it.size) }, full)); }
            }
        }
        return if lines.is_empty() { "File Not Found".into() } else { lines.join("\n") };
    }

    let items = match vfs.list_dir(&dir_spec) {
        Ok(it) => it,
        Err(e) => return format!("DIR error: {}", e),
    };
    let filtered: Vec<_> = items.into_iter().filter(|it| wildcard_match(&pat, &it.name)).collect();
    if filtered.is_empty() {
        return "File Not Found".to_string();
    }
    let mut lines = Vec::new();
    let mut total_bytes = 0usize;
    let mut file_cnt = 0usize;
    let mut dir_cnt = 0usize;
    if wide && !bare {
        let mut row = String::new();
        for (idx, it) in filtered.iter().enumerate() {
            if it.is_dir { dir_cnt += 1; } else { file_cnt += 1; total_bytes += it.size; }
            let cell = if it.is_dir { format!("[{}]", it.name) } else { it.name.clone() };
            let truncated: String = cell.chars().take(15).collect();
            row.push_str(&format!("{:<16}", truncated));
            if idx % 4 == 3 {
                lines.push(row.trim_end().to_string());
                row.clear();
            }
        }
        if !row.is_empty() { lines.push(row.trim_end().to_string()); }
    } else {
        for it in &filtered {
            if it.is_dir { dir_cnt += 1; } else { file_cnt += 1; total_bytes += it.size; }
            if bare {
                lines.push(it.name.clone());
            } else {
                let kind = if it.is_dir { "<DIR>    ".to_string() } else { format!("{:>9}", it.size) };
                lines.push(format!("  {}  {}", kind, it.name));
            }
        }
    }
    if !bare {
        lines.push(format!("  {} file(s) ({} bytes), {} dir(s)", file_cnt, total_bytes, dir_cnt));
    }
    lines.join("\n")
}

fn expand_src_pattern(spec: &str, vfs: &DosVfs) -> Vec<String> {
    if !spec.contains('*') && !spec.contains('?') {
        return vec![spec.to_string()];
    }
    let (dir_spec, pat) = match spec.rsplit_once(['\\', '/']) {
        Some((d, p)) => (if d.is_empty() { "\\" } else { d }, p),
        None => ("", spec),
    };
    let Ok(items) = vfs.list_dir(dir_spec) else { return Vec::new(); };
    let prefix = if dir_spec.is_empty() {
        String::new()
    } else {
        format!("{}\\", dir_spec.trim_end_matches(['\\', '/']))
    };
    items
        .into_iter()
        .filter(|it| !it.is_dir && wildcard_match(pat, &it.name))
        .map(|it| format!("{}{}", prefix, it.name))
        .collect()
}

fn cmd_dos_copy_xcopy_move(verb: &str, rest: &str, vfs: &mut DosVfs, env: &mut DosShellEnv) -> String {
    let args: Vec<&str> = rest
        .split_whitespace()
        .filter(|t| !t.starts_with('/'))
        .map(|t| t.trim_matches('"'))
        .collect();
    if args.is_empty() {
        env.last_errorlevel = 1;
        return format!("Usage: {} <source> [dest]", verb);
    }
    let src = args[0];
    let dst = args.get(1).copied().unwrap_or(".");
    if verb == "XCOPY" {
        if let Ok(tree) = vfs.list_tree_recursive(src, 6) {
            let mut copied = 0usize;
            for (_, it, full_src) in tree {
                let rel = full_src.trim_start_matches(src).trim_start_matches(['\\', '/']);
                let tgt = format!("{}\\{}", dst.trim_end_matches(['\\', '/']), rel);
                if it.is_dir {
                    let _ = vfs.mkdir(&tgt);
                } else if vfs.copy_file(&full_src, &tgt).is_ok() {
                    copied += 1;
                }
            }
            env.last_errorlevel = 0;
            return format!("{} file(s) copied", copied);
        }
    }
    let sources = expand_src_pattern(src, vfs);
    if sources.is_empty() {
        env.last_errorlevel = 1;
        return format!("File not found - {}", src);
    }
    let mut copied = 0usize;
    let mut last_err = None;
    for s in sources {
        match vfs.copy_file(&s, dst) {
            Ok(_) => {
                copied += 1;
                if verb == "MOVE" {
                    let _ = vfs.delete_file(&s);
                }
            }
            Err(e) => last_err = Some(e),
        }
    }
    if copied == 0 {
        env.last_errorlevel = 1;
        return last_err.unwrap_or_else(|| "Copy failed".into());
    }
    env.last_errorlevel = 0;
    format!("  {} file(s) {}", copied, if verb == "MOVE" { "moved" } else { "copied" })
}

fn cmd_dos_find(rest: &str, vfs: &DosVfs) -> String {
    let mut ci = false;
    let mut num = false;
    let mut count_only = false;
    let mut invert = false;
    let mut needle: Option<String> = None;
    let mut files: Vec<String> = Vec::new();

    let mut cur = rest.trim();
    while !cur.is_empty() {
        if let Some(after_q) = cur.strip_prefix('"') {
            if let Some(end_q) = after_q.find('"') {
                needle = Some(after_q[..end_q].to_string());
                cur = after_q[end_q + 1..].trim();
                continue;
            }
        }
        let (tok, tail) = cur.split_once(char::is_whitespace).unwrap_or((cur, ""));
        cur = tail.trim();
        match tok.to_ascii_uppercase().as_str() {
            "/I" => ci = true,
            "/N" => num = true,
            "/C" => count_only = true,
            "/V" => invert = true,
            _ if needle.is_none() => needle = Some(tok.to_string()),
            _ => files.push(tok.trim_matches('"').to_string()),
        }
    }
    let Some(pat) = needle else {
        return "FIND: Parameter format not correct (Usage: FIND [/I][/N][/C][/V] \"text\" file)".into();
    };
    if files.is_empty() {
        return "FIND: Missing filename".into();
    }
    let mut out = Vec::new();
    for f in files {
        let Ok(bytes) = vfs.read_file(&f) else {
            out.push(format!("File not found - {}", f));
            continue;
        };
        let text = String::from_utf8_lossy(&bytes);
        out.push(format!("---------- {}", f));
        let mut hits = 0usize;
        for (idx, line) in text.lines().enumerate() {
            let m = if ci {
                line.to_ascii_lowercase().contains(&pat.to_ascii_lowercase())
            } else {
                line.contains(&pat)
            };
            if m != invert {
                hits += 1;
                if !count_only {
                    out.push(if num { format!("[{}]{}", idx + 1, line) } else { line.to_string() });
                }
            }
        }
        if count_only {
            out.push(format!("{}", hits));
        }
    }
    out.join("\n")
}

fn cmd_dos_sort_fc(verb: &str, rest: &str, vfs: &DosVfs, env: &mut DosShellEnv) -> String {
    let toks: Vec<&str> = rest.split_whitespace().collect();
    if verb == "SORT" {
        let rev = toks.iter().any(|t| t.eq_ignore_ascii_case("/R"));
        let Some(fname) = toks.iter().find(|t| !t.starts_with('/')) else {
            return "SORT: Missing file path".into();
        };
        return match vfs.read_file(fname.trim_matches('"')) {
            Ok(bytes) => {
                let mut lines: Vec<String> = String::from_utf8_lossy(&bytes).lines().map(|l| l.to_string()).collect();
                lines.sort_by(|a, b| a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase()));
                if rev {
                    lines.reverse();
                }
                lines.join("\n")
            }
            Err(e) => format!("SORT error: {}", e),
        };
    }
    // FC / COMP
    let files: Vec<&str> = toks.into_iter().filter(|t| !t.starts_with('/')).map(|t| t.trim_matches('"')).collect();
    if files.len() < 2 {
        env.last_errorlevel = 2;
        return format!("Usage: {} <file1> <file2>", verb);
    }
    let Ok(a) = vfs.read_file(files[0]) else { env.last_errorlevel = 2; return format!("Cannot open {}", files[0]); };
    let Ok(b) = vfs.read_file(files[1]) else { env.last_errorlevel = 2; return format!("Cannot open {}", files[1]); };
    if a == b {
        env.last_errorlevel = 0;
        return format!("{}: no differences encountered ({} bytes identical)", verb, a.len());
    }
    env.last_errorlevel = 1;
    let first_diff = a.iter().zip(b.iter()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
    format!("{} mismatch at offset 0x{:X} (len1={}, len2={})", verb, first_diff, a.len(), b.len())
}

fn cmd_dos_attrib(rest: &str, vfs: &DosVfs) -> String {
    let mut set_ro: Option<bool> = None;
    let mut target: Option<&str> = None;
    for tok in rest.split_whitespace() {
        match tok.to_ascii_uppercase().as_str() {
            "+R" => set_ro = Some(true),
            "-R" => set_ro = Some(false),
            "+H" | "-H" | "+A" | "-A" | "+S" | "-S" => {}
            _ => target = Some(tok.trim_matches('"')),
        }
    }
    let Some(t) = target else {
        return "Usage: ATTRIB [+R|-R] <file>".into();
    };
    let Some(host) = vfs.resolve_host_path(t) else {
        return format!("File not found or non-writable mount: {}", t);
    };
    let Ok(meta) = fs::metadata(&host) else {
        return format!("File not found: {}", t);
    };
    let mut perms = meta.permissions();
    if let Some(ro) = set_ro {
        perms.set_readonly(ro);
        if let Err(e) = fs::set_permissions(&host, perms) {
            return format!("ATTRIB error: {}", e);
        }
    }
    let ro_flag = fs::metadata(&host).map(|m| if m.permissions().readonly() { "R" } else { " " }).unwrap_or(" ");
    format!("A {}       {}", ro_flag, t)
}

fn cmd_dos_compat(
    rest: &str,
    cfg: &mut DosConfig,
    plan: &mut DosResourcePlan,
    env: &mut DosShellEnv,
    vfs: &DosVfs,
) -> String {
    let trimmed = rest.trim();
    let tok = trimmed.to_ascii_lowercase();
    if tok.is_empty() {
        return format!(
            "Compatibility profile = {} | CPU={} | DOS={} | SB=A{:X} I{} D{} | Video={}",
            env.compat_profile, cfg.cpu_profile.features().name, cfg.dos_version, cfg.sb_base, plan.sb_irq, plan.sb_dma, cfg.machine
        );
    }
    if tok == "list" {
        return "Profiles: auto | xt80s | cga | tandy | hercules | ega | tp200 | exepack | ultima7 | gus | wing | doom | blood | hexen | quake | duke3d | keen | wolf3d | tomb3dfx | win9x_dos | AUDIT [dir]".into();
    }
    if tok == "audit" || tok.starts_with("audit ") || tok == "scan" || tok.starts_with("scan ") || tok == "doctor" || tok.starts_with("doctor ") {
        let arg = trimmed.splitn(2, char::is_whitespace).nth(1).unwrap_or("").trim().trim_matches('"');
        let root_opt = if !arg.is_empty() {
            vfs.resolve_host_path(arg).or_else(|| Some(PathBuf::from(arg)))
        } else {
            vfs.resolve_host_path("").or_else(|| match vfs.mounts.get(&'C') {
                Some(DosMount::HostDir(p)) => Some(p.clone()),
                _ => None,
            })
        };
        let Some(root) = root_opt else {
            return "COMPAT AUDIT: mount a host folder first (e.g. MOUNT C C:\\dosgames) or pass AUDIT <path>.".into();
        };
        if tok.starts_with("doctor") {
            return audit_exodos_collection(&root, false);
        }
        return match audit_dos_library(&root, 8) {
            Ok(rep) => {
                let mut lines = vec![format!(
                    "SAT+BalTrit64 Library Audit [{}] -> {} executables: 80s={} early90s={} mid90s={} late90s={} WinPE/NE={} GUS={} CD={} RT200={} EXEPACK={}",
                    root.display(), rep.total_files, rep.count_80s, rep.count_early90s, rep.count_mid90s,
                    rep.count_late90s, rep.count_win_pe_ne, rep.count_ultramid, rep.count_cdrom,
                    rep.count_rt200, rep.count_exepack
                )];
                for e in &rep.entries {
                    lines.push(format!("  [{} | {}] {} -> {}", e.era.label(), e.exec_kind.tag(), e.rel_path, e.summary));
                }
                lines.join("\n")
            }
            Err(e) => format!("COMPAT AUDIT error: {}", e),
        };
    }
    env.compat_profile = tok.clone();
    match tok.as_str() {
        "xt80s" | "8086" | "cga" => {
            cfg.apply_era_preset(CpuEra::Cpu8086);
            cfg.machine = "cga".into();
            cfg.dos_version = "4.10".into();
            cfg.ems_mb = 0;
        }
        "tandy" => {
            cfg.apply_era_preset(CpuEra::Cpu8086);
            cfg.machine = "tandy".into();
            cfg.dos_version = "4.10".into();
        }
        "hercules" => {
            cfg.apply_era_preset(CpuEra::Cpu8086);
            cfg.machine = "hercules".into();
            cfg.dos_version = "4.10".into();
        }
        "ega" => {
            cfg.apply_era_preset(CpuEra::Cpu286);
            cfg.machine = "ega".into();
            cfg.dos_version = "5.00".into();
        }
        "tp200" | "exepack" => {
            cfg.apply_era_preset(CpuEra::Cpu386);
            cfg.machine = "vga".into();
            cfg.dos_version = "5.00".into();
        }
        "ultima7" => {
            cfg.apply_era_preset(CpuEra::Cpu486);
            cfg.machine = "vga".into();
            cfg.ems_mb = 0;
            cfg.xms_mb = 16;
            cfg.dos_version = "5.00".into();
        }
        "gus" => {
            cfg.gus = true;
            cfg.sb_irq = 7;
        }
        "wing" => {
            cfg.apply_era_preset(CpuEra::Cpu386);
            cfg.machine = "vga".into();
            cfg.dos_version = "6.22".into();
        }
        "doom" | "heretic" | "hexen" => {
            cfg.apply_era_preset(CpuEra::Pentium);
            cfg.machine = "vesa_vbe".into();
            cfg.tdfx_enabled = false;
            cfg.dos_version = "6.22".into();
            cfg.sb_irq = 7;
            cfg.sb_dma = 1;
        }
        "quake" | "blood" | "duke3d" => {
            cfg.apply_era_preset(CpuEra::Pentium);
            cfg.machine = "vesa_vbe".into();
            cfg.dos_version = "6.22".into();
            cfg.sb_irq = 7;
            cfg.sb_dma = 1;
        }
        "tomb3dfx" | "glide" => {
            cfg.apply_era_preset(CpuEra::Pentium3);
            cfg.machine = "3dfx_voodoo".into();
            cfg.tdfx_enabled = true;
            cfg.dos_version = "6.22".into();
        }
        "keen" | "wolf3d" => {
            cfg.apply_era_preset(CpuEra::Cpu386);
            cfg.machine = "vga".into();
            cfg.dos_version = "5.00".into();
        }
        "win9x_dos" => {
            cfg.apply_era_preset(CpuEra::Pentium3);
            cfg.dos_version = "7.10".into();
        }
        _ => {
            env.compat_profile = "auto".into();
        }
    }
    *plan = solve_dos_resources_sat(cfg);
    env.set_var_ci("DOSVER", &cfg.dos_version);
    env.set_var_ci("BLASTER", &plan.blaster_env);
    format!(
        "COMPAT -> {} (CPU={}, Video={}, DOS={}, SB_IRQ={}, Voodoo2={})",
        env.compat_profile, cfg.cpu_profile.features().name, cfg.machine, cfg.dos_version, plan.sb_irq, cfg.tdfx_enabled
    )
}

fn cmd_dos_imgmount(rest: &str, vfs: &mut DosVfs) -> String {
    let mut drive_ch: Option<char> = None;
    let mut img_path: Option<String> = None;
    let mut drive_type = "iso".to_string();
    let mut expect_t = false;
    for raw in rest.split_whitespace() {
        let tok = raw.trim_matches('"');
        if expect_t {
            drive_type = tok.to_ascii_lowercase();
            expect_t = false;
        } else if tok.eq_ignore_ascii_case("-t") {
            expect_t = true;
        } else if drive_ch.is_none() && tok.trim_end_matches(':').len() == 1 && tok.chars().next().map(|c| c.is_ascii_alphabetic()).unwrap_or(false) {
            drive_ch = tok.chars().next().map(|c| c.to_ascii_uppercase());
        } else if img_path.is_none() {
            img_path = Some(tok.to_string());
        }
    }
    let (Some(d), Some(p)) = (drive_ch, img_path) else {
        return "Usage: IMGMOUNT <D> <image.iso|cue|img> [-t iso|floppy]".into();
    };
    match vfs.mount_disk_image(d, PathBuf::from(&p), drive_type.clone()) {
        Ok(()) => format!("Mounted disk image {} on {}:\\ (type={})", p, d, drive_type),
        Err(e) => format!("IMGMOUNT error: {}", e),
    }
}

/// Dispatches all comprehensive MS-DOS 4.10–6.22 built-in shell commands.
pub fn dispatch_dos_builtin(
    verb: &str,
    rest: &str,
    vfs: &mut DosVfs,
    env: &mut DosShellEnv,
    cfg: &mut DosConfig,
    plan: &mut DosResourcePlan,
) -> Option<String> {
    match verb {
        "DIR" | "LS" => Some(cmd_dos_dir(rest, vfs)),
        "MD" | "MKDIR" => Some(match vfs.mkdir(rest.trim_matches('"')) {
            Ok(()) => { env.last_errorlevel = 0; format!("Created directory {}", rest.trim()) }
            Err(e) => { env.last_errorlevel = 1; format!("MKDIR error: {}", e) }
        }),
        "RD" | "RMDIR" => {
            let rec = rest.split_whitespace().any(|t| t.eq_ignore_ascii_case("/S"));
            let target = rest.split_whitespace().find(|t| !t.eq_ignore_ascii_case("/S")).unwrap_or("").trim_matches('"');
            Some(match vfs.rmdir(target, rec) {
                Ok(()) => { env.last_errorlevel = 0; format!("Removed directory {}", target) }
                Err(e) => { env.last_errorlevel = 1; format!("RMDIR error: {}", e) }
            })
        }
        "DEL" | "ERASE" => {
            let targets = expand_src_pattern(rest.trim_matches('"'), vfs);
            if targets.is_empty() {
                env.last_errorlevel = 1;
                Some(format!("Could not find {}", rest.trim()))
            } else {
                let mut n = 0usize;
                for t in targets { if vfs.delete_file(&t).is_ok() { n += 1; } }
                env.last_errorlevel = 0;
                Some(format!("Deleted {} file(s)", n))
            }
        }
        "COPY" | "XCOPY" | "MOVE" => Some(cmd_dos_copy_xcopy_move(verb, rest, vfs, env)),
        "REN" | "RENAME" => {
            let toks: Vec<&str> = rest.split_whitespace().map(|s| s.trim_matches('"')).collect();
            if toks.len() < 2 {
                Some("Usage: REN <old> <new>".into())
            } else {
                Some(match vfs.rename_file(toks[0], toks[1]) {
                    Ok(()) => format!("Renamed {} -> {}", toks[0], toks[1]),
                    Err(e) => format!("REN error: {}", e),
                })
            }
        }
        "ATTRIB" => Some(cmd_dos_attrib(rest, vfs)),
        "TREE" => Some(match vfs.list_tree_recursive(rest.trim_matches('"'), 4) {
            Ok(items) => items.into_iter().map(|(d, it, _)| {
                let pad = "  ".repeat(d);
                format!("{}|-- {}{}", pad, it.name, if it.is_dir { "\\" } else { "" })
            }).collect::<Vec<_>>().join("\n"),
            Err(e) => format!("TREE error: {}", e),
        }),
        "VOL" => {
            let drv = rest.trim().chars().next().filter(|c| c.is_ascii_alphabetic()).map(|c| c.to_ascii_uppercase()).unwrap_or(vfs.cur_drive);
            let lbl = vfs.volume_labels.get(&drv).map(|s| s.as_str()).unwrap_or("HYPERDOS");
            Some(format!(" Volume in drive {} is {}\n Volume Serial Number is 4100-DOOM", drv, lbl))
        }
        "LABEL" => {
            let mut toks = rest.split_whitespace();
            let first = toks.next().unwrap_or("");
            if first.len() == 2 && first.ends_with(':') {
                let drv = first.chars().next().unwrap_or(vfs.cur_drive).to_ascii_uppercase();
                let lbl = toks.next().unwrap_or("HYPERDOS").to_ascii_uppercase();
                vfs.volume_labels.insert(drv, lbl.clone());
                Some(format!("Volume label of {}: set to {}", drv, lbl))
            } else if !first.is_empty() {
                let lbl = first.to_ascii_uppercase();
                vfs.volume_labels.insert(vfs.cur_drive, lbl.clone());
                Some(format!("Volume label of {}: set to {}", vfs.cur_drive, lbl))
            } else {
                Some("Usage: LABEL [C:] <NEW_LABEL>".into())
            }
        }
        "CHKDSK" => {
            let drv = rest.trim().chars().next().filter(|c| c.is_ascii_alphabetic()).map(|c| c.to_ascii_uppercase()).unwrap_or(vfs.cur_drive);
            let spec = format!("{}:\\", drv);
            let items = vfs.list_tree_recursive(&spec, 5).unwrap_or_default();
            let files = items.iter().filter(|(_, it, _)| !it.is_dir).count();
            let used: usize = items.iter().map(|(_, it, _)| it.size).sum();
            let free = vfs.free_space_bytes(drv);
            Some(format!("CHKDSK {}:\\ -> {} files, {} bytes used, {} bytes free, 655,360 bytes total memory ({},000 KB XMS)", drv, files, used, free, cfg.xms_mb))
        }
        "MORE" => Some(match vfs.read_file(rest.trim_matches('"')) {
            Ok(b) => String::from_utf8_lossy(&b[..b.len().min(3072)]).into_owned(),
            Err(e) => format!("MORE error: {}", e),
        }),
        "FIND" => Some(cmd_dos_find(rest, vfs)),
        "SORT" | "FC" | "COMP" => Some(cmd_dos_sort_fc(verb, rest, vfs, env)),
        "UNMOUNT" => {
            let ch = rest.trim().trim_end_matches(':').chars().next().unwrap_or(' ');
            Some(match vfs.unmount(ch) {
                Ok(()) => format!("Unmounted drive {}:", ch.to_ascii_uppercase()),
                Err(e) => format!("UNMOUNT error: {}", e),
            })
        }
        "IMGMOUNT" => Some(cmd_dos_imgmount(rest, vfs)),
        "SUBST" => {
            let toks: Vec<&str> = rest.split_whitespace().map(|s| s.trim_matches('"')).collect();
            if toks.len() >= 2 {
                let d = toks[0].chars().next().unwrap_or('E').to_ascii_uppercase();
                let resolved = vfs.resolve_host_path(toks[1]).unwrap_or_else(|| PathBuf::from(toks[1]));
                Some(match vfs.mount_host_dir(d, resolved) {
                    Ok(()) => format!("SUBST {}:\\ -> {}", d, toks[1]),
                    Err(e) => format!("SUBST error: {}", e),
                })
            } else {
                Some("Usage: SUBST E: C:\\GAMES\\DOOM".into())
            }
        }
        "RESCAN" => {
            let list: Vec<String> = vfs.mounts.iter().map(|(d, m)| match m {
                DosMount::HostDir(p) => format!("{}:={}", d, p.display()),
                DosMount::ZptArchive(z) => format!("{}:=ZPT({})", d, z.archive_path.display()),
                DosMount::InternalRom(_) => format!("{}:=ROM", d),
                DosMount::DiskImage { path, .. } => format!("{}:=IMG({})", d, path.display()),
            }).collect();
            Some(format!("Rescanned {} drive(s): {}", list.len(), list.join(" | ")))
        }
        "SET" => {
            if rest.is_empty() {
                let lines: Vec<String> = env.vars.iter().map(|(k, v)| format!("{}={}", k, v)).collect();
                Some(lines.join("\n"))
            } else if let Some((k, v)) = rest.split_once('=') {
                env.set_var_ci(k, v);
                Some(if v.trim().is_empty() { format!("Unset {}", k.trim()) } else { format!("{}={}", k.trim().to_ascii_uppercase(), v) })
            } else {
                let val = env.get_var_ci(rest).unwrap_or("(not defined)");
                Some(format!("{}={}", rest.trim().to_ascii_uppercase(), val))
            }
        }
        "PATH" => {
            if rest.is_empty() {
                Some(format!("PATH={}", env.get_var_ci("PATH").unwrap_or("Z:\\")))
            } else {
                env.set_var_ci("PATH", rest);
                Some(format!("PATH={}", rest))
            }
        }
        "PROMPT" => {
            env.set_var_ci("PROMPT", if rest.is_empty() { "$P$G" } else { rest });
            Some(format!("PROMPT={}", env.get_var_ci("PROMPT").unwrap_or("$P$G")))
        }
        "DATE" => {
            let (y, m, d, _, _, _) = dos_civil_ymd_hms();
            Some(format!("Current date is {:04}-{:02}-{:02}", y, m, d))
        }
        "TIME" => {
            let (_, _, _, hh, mm, ss) = dos_civil_ymd_hms();
            Some(format!("Current time is {:02}:{:02}:{:02}", hh, mm, ss))
        }
        "SETVER" => {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            if toks.is_empty() {
                if vfs.setver_map.is_empty() {
                    Some("SETVER table empty (using global DOS version)".into())
                } else {
                    Some(vfs.setver_map.iter().map(|(k, (a, b))| format!("{} -> {}.{:02}", k, a, b)).collect::<Vec<_>>().join("\n"))
                }
            } else if toks.len() >= 2 && toks[1].eq_ignore_ascii_case("/D") {
                vfs.setver_map.remove(&toks[0].to_ascii_uppercase());
                Some(format!("Removed SETVER entry for {}", toks[0]))
            } else if toks.len() >= 2 {
                let (maj, min) = toks[1].split_once('.').map(|(a, b)| (a.parse().unwrap_or(6), b.parse().unwrap_or(22))).unwrap_or((6, 22));
                vfs.setver_map.insert(toks[0].to_ascii_uppercase(), (maj, min));
                Some(format!("SETVER: {} will see MS-DOS {}.{:02}", toks[0].to_ascii_uppercase(), maj, min))
            } else {
                Some("Usage: SETVER [prog.exe 6.22 | /D]".into())
            }
        }
        "LOADFIX" => {
            let v = rest.trim();
            if v.eq_ignore_ascii_case("-f") {
                vfs.loadfix_kb = 0;
                Some("LOADFIX disabled (conventional memory freed)".into())
            } else {
                let kb = v.trim_start_matches('-').parse::<u32>().unwrap_or(64).clamp(1, 128);
                vfs.loadfix_kb = kb;
                Some(format!("LOADFIX active ({} KB lower conventional pad for legacy games)", kb))
            }
        }
        "KEYB" => {
            if !rest.is_empty() { env.keyb_layout = rest.trim().to_ascii_lowercase(); }
            Some(format!("Keyboard layout: {} (Codepage 437)", env.keyb_layout.to_ascii_uppercase()))
        }
        "MODE" => Some(format!("MODE CON: cols=80 lines=25 video={} ({}x{})", cfg.machine, cfg.vbe_width, cfg.vbe_height)),
        "MIXER" => Some(format!("Sound Mixer: SB={} IRQ={} DMA={} HDMA={} OPL={} GUS={} MPU401={}", cfg.sb_type, plan.sb_irq, plan.sb_dma, plan.sb_hdma, cfg.opl_mode, cfg.gus, cfg.mpu401)),
        "PAUSE" => Some("Press any key to continue . . .".into()),
        "CHOICE" => { env.last_errorlevel = 1; Some(format!("{} [Y,N]? Y", rest.trim())) }
        "COMPAT" => Some(cmd_dos_compat(rest, cfg, plan, env, vfs)),
        "AUDIT" | "SCAN" => Some(cmd_dos_compat(&format!("AUDIT {}", rest), cfg, plan, env, vfs)),
        "VPC" => Some(cmd_dos_vpc(rest, cfg, plan, env, vfs)),
        "EXODOS" => Some(cmd_dos_exodos(rest, cfg, plan, vfs)),
        "HEAL" => Some(cmd_dos_heal(rest, vfs)),
        "INTRO" => Some("HyperDOS 4+ Full Workstation: MOUNT C <dir> | ZPTMOUNT D <pack.zpt> | VPC LIST | EXODOS IMPORT | HEAL LAST | F11".into()),
        _ => None,
    }
}

fn resolve_target_host_dir(arg: &str, vfs: &DosVfs) -> PathBuf {
    let t = arg.trim().trim_matches('"');
    if t.is_empty() {
        vfs.resolve_host_path("").unwrap_or_else(|| PathBuf::from("."))
    } else if Path::new(t).exists() {
        PathBuf::from(t)
    } else {
        vfs.resolve_host_path(t).unwrap_or_else(|| PathBuf::from(t))
    }
}

fn cmd_dos_vpc(
    rest: &str,
    cfg: &mut DosConfig,
    plan: &mut DosResourcePlan,
    env: &mut DosShellEnv,
    vfs: &DosVfs,
) -> String {
    let toks: Vec<&str> = rest.split_whitespace().collect();
    if toks.is_empty() || toks[0].eq_ignore_ascii_case("LIST") {
        let lines: Vec<String> = all_vpc_archetypes()
            .iter()
            .enumerate()
            .map(|(i, a)| {
                format!(
                    "{:2}. {:22} | {:9} | {:10} | {:6} | midi={:<10} | {}",
                    i + 1,
                    a.id,
                    a.era_years,
                    a.machine,
                    a.cputype,
                    a.midi_device,
                    a.display_name
                )
            })
            .collect();
        return format!(
            "HyperDOS Virtual PC Archetypes (18 eXoDOS Hardware Profiles):\n{}",
            lines.join("\n")
        );
    }
    let sub = toks[0].to_ascii_uppercase();
    let arg = toks.get(1).copied().unwrap_or("");
    match sub.as_str() {
        "INFO" => {
            if let Some(a) = lookup_vpc_archetype_by_name(arg) {
                format!(
                    "{} [{}] ({}): machine={} cpu={} core={} cyc={}/{} mem={}MB ems={} xms={} sb={} midi={} joy={} crt={} voodoo={} ipx={}",
                    a.display_name, a.id, a.era_years, a.machine, a.cputype, a.core,
                    a.cycles_real, a.cycles_prot, a.memsize_mb, a.ems, a.xms, a.sb_type,
                    a.midi_device, a.joystick_type, a.crt_preset, a.voodoo, a.ipx
                )
            } else {
                format!("Unknown VPC archetype '{}'. Run VPC LIST.", arg)
            }
        }
        "SET" => {
            if let Some(a) = lookup_vpc_archetype_by_name(arg) {
                env.compat_profile = a.id.to_string();
                cfg.machine = match a.machine {
                    "svga_s3" => if a.voodoo { "3dfx_voodoo".into() } else { "vesa_vbe".into() },
                    other => other.to_string(),
                };
                cfg.crt_preset = a.crt_preset.to_string();
                cfg.cga_composite = a.cga_composite;
                cfg.tdfx_enabled = a.voodoo;
                cfg.ems_mb = if a.ems { cfg.ems_mb.max(32) } else { 0 };
                *plan = solve_dos_resources_sat(cfg);
                format!(
                    "VPC switched -> {} ({}, {}, midi={}, crt={}, SAT={})",
                    a.id, a.machine, a.cputype, a.midi_device, a.crt_preset, plan.sat_ok
                )
            } else {
                format!("Unknown VPC archetype '{}'. Run VPC LIST.", arg)
            }
        }
        "SOLVE" => {
            let dir = resolve_target_host_dir(arg, vfs);
            let rep = import_exodos_game_dir(&dir, None, false);
            apply_vpc_to_cfg(&rep.solved, cfg);
            *plan = solve_dos_resources_sat(cfg);
            rep.summary
        }
        _ => "Usage: VPC [LIST | INFO <id> | SET <id> | SOLVE [dir]]".into(),
    }
}

fn cmd_dos_exodos(
    rest: &str,
    cfg: &mut DosConfig,
    plan: &mut DosResourcePlan,
    vfs: &DosVfs,
) -> String {
    let toks: Vec<&str> = rest.split_whitespace().collect();
    let sub = toks.first().copied().unwrap_or("IMPORT").to_ascii_uppercase();
    let arg = if toks.len() > 1 { toks[1..].join(" ") } else { String::new() };
    match sub.as_str() {
        "IMPORT" => {
            let dir = resolve_target_host_dir(&arg, vfs);
            let rep = import_exodos_game_dir(&dir, None, false);
            apply_vpc_to_cfg(&rep.solved, cfg);
            *plan = solve_dos_resources_sat(cfg);
            rep.summary
        }
        "AUDIT" => {
            let dir = resolve_target_host_dir(&arg, vfs);
            audit_exodos_collection(&dir, false)
        }
        "LEDGER" => {
            let path = VpcCompatLedger::default_path();
            let ledger = VpcCompatLedger::load_from(&path);
            format!(
                "eXoDOS VPC Ledger ({}): {} verified profile(s)",
                path.display(),
                ledger.entries.len()
            )
        }
        _ => "Usage: EXODOS [IMPORT [dir] | AUDIT [dir] | LEDGER]".into(),
    }
}

fn cmd_dos_heal(rest: &str, _vfs: &DosVfs) -> String {
    let toks: Vec<&str> = rest.split_whitespace().collect();
    if toks.first().copied().unwrap_or("").eq_ignore_ascii_case("TEST") {
        let symptom = if toks.len() > 1 { toks[1..].join(" ") } else { "Runtime error 200".into() };
        let diag = diagnose_and_self_heal_launch(
            &symptom,
            Default::default(),
            crate::dos_compat_engine::GameEra::EraEarly90s286_386,
            crate::dos_compat_engine::CompatExecKind::MzReal16,
            false,
        );
        return diag.summary;
    }
    let log_path = user_appdata_root().join("session").join("dosbox_last.log");
    match fs::read_to_string(&log_path) {
        Ok(txt) => {
            let diag = diagnose_and_self_heal_launch(
                &txt,
                Default::default(),
                crate::dos_compat_engine::GameEra::EraMid90s486,
                crate::dos_compat_engine::CompatExecKind::MzReal16,
                false,
            );
            diag.summary
        }
        Err(_) => format!("No recent Beast log at {} (try: HEAL TEST Runtime error 200)", log_path.display()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dos_cfg::solve_dos_resources_sat;

    #[test]
    fn dos_shell_cmds_cover_filesystem_env_compat_imgmount_and_redirection() {
        let mut cfg = DosConfig::default();
        let mut plan = solve_dos_resources_sat(&cfg);
        let mut env = DosShellEnv::default();
        let mut vfs = DosVfs::default();

        env.set_var_ci("FOO", "BAR");
        assert_eq!(env.expand_vars("ECHO %FOO%_%ERRORLEVEL%"), "ECHO BAR_0");
        assert_eq!(
            DosShellEnv::split_redirection("DIR C:\\ > OUT.TXT"),
            ("DIR C:\\".to_string(), Some(("OUT.TXT".to_string(), false)))
        );
        assert_eq!(
            DosShellEnv::split_redirection("ECHO \"a>b\" >> LOG.TXT"),
            ("ECHO \"a>b\"".to_string(), Some(("LOG.TXT".to_string(), true)))
        );

        let dir = std::env::temp_dir().join(format!("stackc_cmds_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        vfs.mount_host_dir('C', dir.clone()).expect("mount");
        vfs.cur_drive = 'C';

        assert!(dispatch_dos_builtin("MD", "SUB", &mut vfs, &mut env, &mut cfg, &mut plan).expect("md").contains("Created"));
        vfs.write_file("C:\\SUB\\HELLO.TXT", b"gamma\nalpha DOOM\nbeta\n").expect("write");
        assert!(dispatch_dos_builtin("COPY", "SUB\\HELLO.TXT SUB\\DUP.TXT", &mut vfs, &mut env, &mut cfg, &mut plan).expect("copy").contains("copied"));
        assert!(dispatch_dos_builtin("FIND", "/I \"doom\" SUB\\DUP.TXT", &mut vfs, &mut env, &mut cfg, &mut plan).expect("find").contains("alpha DOOM"));
        assert!(dispatch_dos_builtin("SORT", "SUB\\DUP.TXT", &mut vfs, &mut env, &mut cfg, &mut plan).expect("sort").starts_with("alpha DOOM"));
        assert!(dispatch_dos_builtin("FC", "SUB\\HELLO.TXT SUB\\DUP.TXT", &mut vfs, &mut env, &mut cfg, &mut plan).expect("fc").contains("identical"));
        assert!(dispatch_dos_builtin("TREE", "C:\\", &mut vfs, &mut env, &mut cfg, &mut plan).expect("tree").contains("HELLO.TXT"));
        assert!(dispatch_dos_builtin("CHKDSK", "C:", &mut vfs, &mut env, &mut cfg, &mut plan).expect("chkdsk").contains("files"));
        assert!(dispatch_dos_builtin("COMPAT", "doom", &mut vfs, &mut env, &mut cfg, &mut plan).expect("compat").contains("SB_IRQ=7"));
        let vpc_list = dispatch_dos_builtin("VPC", "LIST", &mut vfs, &mut env, &mut cfg, &mut plan).expect("vpc list");
        assert!(vpc_list.contains("486_mt32"));
        assert!(vpc_list.contains("ipx_modem_lan"));
        let vpc_set = dispatch_dos_builtin("VPC", "SET 486_mt32", &mut vfs, &mut env, &mut cfg, &mut plan).expect("vpc set");
        assert!(vpc_set.contains("midi=mt32"));
        let heal_out = dispatch_dos_builtin("HEAL", "TEST Runtime error 200", &mut vfs, &mut env, &mut cfg, &mut plan).expect("heal test");
        assert!(heal_out.contains("tp_rt200_throttle"));
        let exo_led = dispatch_dos_builtin("EXODOS", "LEDGER", &mut vfs, &mut env, &mut cfg, &mut plan).expect("exodos ledger");
        assert!(exo_led.contains("verified profile(s)"));
        assert!(dispatch_dos_builtin("LOADFIX", "-64", &mut vfs, &mut env, &mut cfg, &mut plan).expect("loadfix").contains("64 KB"));
        assert!(dispatch_dos_builtin("DEL", "SUB\\DUP.TXT", &mut vfs, &mut env, &mut cfg, &mut plan).expect("del").contains("Deleted 1"));
        let _ = fs::remove_dir_all(&dir);
    }
}
