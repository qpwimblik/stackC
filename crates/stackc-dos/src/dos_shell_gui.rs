//! Easy-to-Use GUI & MS-DOS 4.10+ Interactive Prompt (`HyperDosMachine`, `960x640` RGBA).
//!
//! Combines a DOSBox-style command prompt + clickable toolbar (`MOUNT DIR`, `MOUNT .ZPT`,
//! `CPU ERA`, `VIDEO/3DFX`, `VBE DEMO`, `3DFX DEMO`, `CFG`, `HELP`), live graphics/3dfx viewport,
//! and interactive host directory / `.zpt` archive game launching.

use std::path::{Path, PathBuf};

use crate::dos_beast_engine::{
    audit_dos_library, batch_needs_beast, classify_dos_executable, find_beast_runtime,
    fingerprint_dos_binary, install_beast_engine_windows, launch_in_beast_engine, DosExecProfile,
};
use crate::dos_cfg::{
    load_or_create_cfg, resolve_user_cfg_path, resolve_user_cow_dir, save_cfg,
    solve_dos_resources_sat, user_appdata_root, CpuEra, DosConfig, DosResourcePlan,
};
use crate::dos_cpu::{normalize_host_path, DosCpu, DosMount, DosVfs};
use crate::dos_joypad::{lookup_dos_key, vk_to_dos_key_name, DosJoypadManager, JoyInput};
use crate::dos_pdf_guide::generate_expert_pdf_guide;
use crate::dos_shell_cmds::{dispatch_dos_builtin, DosShellEnv};
use crate::dos_video_3dfx::{resolve_crt_profile, DosVideoMode, DosVideoModeKind, DosVideoState};
use stackc::dos_zpt::{zpt_inspect, zpt_pack_dir, zpt_verify, ZptMeta};
use stackc::ecstatica_core::ParallelPool;
use stackc::win_gdi_hud::{compute_viewport_rect, draw_text_rgba, fill_rect_rgba, stroke_rect_rgba};

pub const GUI_W: usize = 960;
pub const GUI_H: usize = 640;
pub const TOOLBAR_H: i32 = 34;
pub const STATUS_H: i32 = 26;

pub const ACT_MOUNT_DIR: u8 = 1;
pub const ACT_MOUNT_ZPT: u8 = 2;
pub const ACT_CYCLE_CPU: u8 = 3;
pub const ACT_CYCLE_VIDEO: u8 = 4;
pub const ACT_VBE_DEMO: u8 = 5;
pub const ACT_3DFX_DEMO: u8 = 6;
pub const ACT_SHOW_CFG: u8 = 7;
pub const ACT_SHOW_HELP: u8 = 8;
pub const ACT_PROMPT_VIEW: u8 = 9;
pub const ACT_JOYPAD_SETUP: u8 = 10;
pub const ACT_FULLSCREEN: u8 = 11;
pub const ACT_ZPT_STUDIO: u8 = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HyperViewMode {
    Prompt,
    Graphics,
    VbeDemo,
    Glide3dfxDemo,
    ConfigOverlay,
    HelpOverlay,
    JoypadSetup,
}

#[derive(Clone, Copy)]
pub struct GuiButton {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
    pub label: &'static str,
    pub action: u8,
}

pub const TOP_BUTTONS: [GuiButton; 12] = [
    GuiButton { x0: 6, y0: 5, x1: 88, y1: 29, label: "MOUNT DIR", action: ACT_MOUNT_DIR },
    GuiButton { x0: 93, y0: 5, x1: 181, y1: 29, label: "MOUNT .ZPT", action: ACT_MOUNT_ZPT },
    GuiButton { x0: 186, y0: 5, x1: 256, y1: 29, label: "CPU ERA", action: ACT_CYCLE_CPU },
    GuiButton { x0: 261, y0: 5, x1: 325, y1: 29, label: "VIDEO", action: ACT_CYCLE_VIDEO },
    GuiButton { x0: 330, y0: 5, x1: 380, y1: 29, label: "VBE", action: ACT_VBE_DEMO },
    GuiButton { x0: 385, y0: 5, x1: 441, y1: 29, label: "3DFX", action: ACT_3DFX_DEMO },
    GuiButton { x0: 446, y0: 5, x1: 518, y1: 29, label: "JOYPAD", action: ACT_JOYPAD_SETUP },
    GuiButton { x0: 523, y0: 5, x1: 603, y1: 29, label: "FULLSCR", action: ACT_FULLSCREEN },
    GuiButton { x0: 608, y0: 5, x1: 680, y1: 29, label: "PROMPT", action: ACT_PROMPT_VIEW },
    GuiButton { x0: 685, y0: 5, x1: 761, y1: 29, label: "CFG/SAT", action: ACT_SHOW_CFG },
    GuiButton { x0: 766, y0: 5, x1: 826, y1: 29, label: "HELP", action: ACT_SHOW_HELP },
    GuiButton { x0: 831, y0: 5, x1: 881, y1: 29, label: "ZPT", action: ACT_ZPT_STUDIO },
];

pub fn map_client_to_canvas(
    cx: i32,
    cy: i32,
    win_w: i32,
    win_h: i32,
    scale_mode: &str,
) -> Option<(i32, i32)> {
    let (dx, dy, dw, dh) = compute_viewport_rect(win_w, win_h, GUI_W, GUI_H, scale_mode);
    if dw <= 0 || dh <= 0 || cx < dx || cx >= dx + dw || cy < dy || cy >= dy + dh {
        return None;
    }
    let sx = ((cx - dx) * (GUI_W as i32)) / dw;
    let sy = ((cy - dy) * (GUI_H as i32)) / dh;
    Some((sx.clamp(0, (GUI_W as i32) - 1), sy.clamp(0, (GUI_H as i32) - 1)))
}

pub fn hit_test_toolbar(
    cx: i32,
    cy: i32,
    win_w: i32,
    win_h: i32,
    scale_mode: &str,
) -> Option<u8> {
    let (sx, sy) = map_client_to_canvas(cx, cy, win_w, win_h, scale_mode)?;
    for b in &TOP_BUTTONS {
        if sx >= b.x0 && sx <= b.x1 && sy >= b.y0 && sy <= b.y1 {
            return Some(b.action);
        }
    }
    None
}

pub struct HyperDosMachine {
    pub cfg: DosConfig,
    pub cfg_path: Option<PathBuf>,
    pub plan: DosResourcePlan,
    pub vfs: DosVfs,
    pub env: DosShellEnv,
    pub cpu: DosCpu,
    pub vid: DosVideoState,
    pub joy: DosJoypadManager,
    pub view: HyperViewMode,
    pub lines: Vec<String>,
    pub input_line: String,
    pub history: Vec<String>,
    pub hist_pos: Option<usize>,
    pub scroll_back: usize,
    pub time_s: f32,
    pub should_exit: bool,
    pub fullscreen_active: bool,
    pub pending_fullscreen_set: Option<bool>,
    pub rgba: Vec<u8>,
}

impl HyperDosMachine {
    pub fn new(cfg_path: Option<PathBuf>) -> Self {
        let resolved_path = resolve_user_cfg_path(cfg_path);
        let cfg = load_or_create_cfg(&resolved_path).unwrap_or_default();
        let cfg_path = Some(resolved_path);
        let plan = solve_dos_resources_sat(&cfg);
        let fs_start = cfg.fullscreen;
        let mut joy = DosJoypadManager::new();
        let (joy_notice, _) = joy.poll_joypad_frame(&cfg.joy_poll_cfg(), 1.0);
        let mut env = DosShellEnv::default();
        env.set_var_ci("BLASTER", &plan.blaster_env);
        env.set_var_ci("DOSVER", &cfg.dos_version);
        let mut m = Self {
            cfg,
            cfg_path,
            plan,
            vfs: DosVfs::default(),
            env,
            cpu: DosCpu::new(),
            vid: DosVideoState::default(),
            joy,
            view: HyperViewMode::Prompt,
            lines: Vec::with_capacity(256),
            input_line: String::new(),
            history: Vec::new(),
            hist_pos: None,
            scroll_back: 0,
            time_s: 0.0,
            should_exit: false,
            fullscreen_active: fs_start,
            pending_fullscreen_set: None,
            rgba: vec![0u8; GUI_W * GUI_H * 4],
        };
        m.boot_banner();
        if let Some(note) = joy_notice {
            m.push_line(&format!(" {}", note));
        }
        let auto = m.cfg.autoexec.clone();
        for cmd in auto {
            let _ = m.exec_command(&cmd, None);
        }
        #[cfg(not(test))]
        if !m.vfs.mounts.contains_key(&'C') {
            let mut candidates = vec![
                PathBuf::from(r"C:\dosgames"),
                PathBuf::from(r"C:\DOSGames"),
                PathBuf::from(r"C:\Games\DOS"),
                PathBuf::from(r"D:\dosgames"),
            ];
            if let Ok(up) = std::env::var("USERPROFILE") {
                if !up.trim().is_empty() {
                    candidates.push(PathBuf::from(up).join("DOSGames"));
                }
            }
            if let Some(found) = candidates.into_iter().find(|p| p.is_dir()) {
                let norm = normalize_host_path(&found);
                if m.vfs.mount_host_dir('C', norm.clone()).is_ok() {
                    m.vfs.cur_drive = 'C';
                    m.push_line(&format!(
                        "Auto-mounted C:\\ -> {} | Type GAMES to list, or type a game name like DOOM to play.",
                        norm.display()
                    ));
                }
            }
        }
        m
    }

    pub fn remember_mount_dir(&mut self, drv: char, host_path: &Path) {
        let d = drv.to_ascii_uppercase();
        let prefix = format!("MOUNT {} ", d);
        self.cfg
            .autoexec
            .retain(|line| !line.trim().to_ascii_uppercase().starts_with(&prefix));
        let norm = normalize_host_path(host_path);
        self.cfg
            .autoexec
            .push(format!("MOUNT {} \"{}\"", d, norm.display()));
        if let Some(ref p) = self.cfg_path {
            let _ = save_cfg(p, &self.cfg);
        }
    }

    fn boot_banner(&mut self) {
        let f = self.cfg.cpu_profile.features();
        self.push_line("========================================================================");
        self.push_line(" HyperDOS 4.10+  |  MS-DOS 4+ Workstation (8086 -> Pentium III + 3dfx)");
        self.push_line("========================================================================");
        self.push_line(&format!(
            " CPU: {} [{} cycles]  |  Video: {} ({}x{}x{})  |  Scaler: {}",
            f.brand,
            self.cfg.effective_cycles(),
            self.cfg.machine,
            self.cfg.vbe_width,
            self.cfg.vbe_height,
            self.cfg.vbe_bpp,
            self.cfg.scaler
        ));
        self.push_line(&format!(
            " DOS: {}  ConvFree: {} KB  XMS: {} MB  EMS: {} MB  HyperSAT: {} ({:.2} ms)",
            self.cfg.dos_version,
            self.plan.conventional_free_kb,
            self.cfg.xms_mb,
            self.cfg.ems_mb,
            if self.plan.sat_ok { "SAT-OK" } else { "FALLBACK" },
            self.plan.solve_ms
        ));
        self.push_line(&format!(" SET BLASTER={}  |  System ROM Drive: Z:\\", self.plan.blaster_env));
        let beast_tag = if find_beast_runtime(&self.cfg).is_some() {
            "READY (DOS/4GW+LE+3dfx)"
        } else if self.cfg.engine_auto_download {
            "AUTO-FETCH ON DEMAND"
        } else {
            "NOT INSTALLED (type BEAST SETUP)"
        };
        self.push_line(&format!(" Engine Backend: {}  |  Beast Protected-Mode: {}", self.cfg.engine_backend, beast_tag));
        self.push_line(" Press F11 / ALT+ENTER for Fullscreen | Click [JOYPAD] to configure gamepads.");
        self.push_line(" Click [MOUNT DIR] or [MOUNT .ZPT], or type HELP / GAMES / 3DFX / VBE.");
        self.push_line("");
    }

    pub fn push_line(&mut self, line: &str) {
        for sub in line.replace('\r', "").split('\n') {
            self.lines.push(sub.to_string());
        }
        if self.lines.len() > 800 {
            let drop_n = self.lines.len() - 800;
            self.lines.drain(..drop_n);
        }
    }

    pub fn prompt_prefix(&self) -> String {
        let sub = self.vfs.cur_dirs.get(&self.vfs.cur_drive).map(|s| s.as_str()).unwrap_or("");
        if sub.is_empty() {
            format!("{}:\\>", self.vfs.cur_drive)
        } else {
            format!("{}:\\{}>", self.vfs.cur_drive, sub.replace('/', "\\"))
        }
    }

    pub fn next_free_drive(&self, preferred: char) -> char {
        let p = preferred.to_ascii_uppercase();
        if !self.vfs.mounts.contains_key(&p) {
            return p;
        }
        for c in b'C'..=b'Y' {
            let ch = c as char;
            if !self.vfs.mounts.contains_key(&ch) {
                return ch;
            }
        }
        p
    }

    pub fn mount_host_directory(&mut self, drive_opt: Option<char>, host_path: &Path) -> String {
        let norm = normalize_host_path(host_path);
        let d = drive_opt.unwrap_or_else(|| self.next_free_drive('C')).to_ascii_uppercase();
        match self.vfs.mount_host_dir(d, norm.clone()) {
            Ok(()) => {
                self.vfs.cur_drive = d;
                let msg = format!("Drive {}: is mounted as local directory {}", d, norm.display());
                self.push_line(&msg);
                msg
            }
            Err(e) => {
                let msg = format!("MOUNT error: {}", e);
                self.push_line(&msg);
                msg
            }
        }
    }

    pub fn mount_zpt_file(&mut self, drive_opt: Option<char>, zpt_path: &Path) -> String {
        let d = drive_opt.unwrap_or_else(|| self.next_free_drive('D')).to_ascii_uppercase();
        let cow = if self.cfg.zpt_cow_overlay {
            Some(resolve_user_cow_dir(zpt_path))
        } else {
            None
        };
        match self.vfs.mount_zpt(d, zpt_path, cow.clone(), self.cfg.zpt_verify_sha256) {
            Ok(()) => {
                self.vfs.cur_drive = d;
                let title = match self.vfs.mounts.get(&d) {
                    Some(DosMount::ZptArchive(z)) => {
                        if let Some(era) = CpuEra::from_str(&z.meta.cpu_profile) {
                            self.cfg.apply_era_preset(era);
                            self.plan = solve_dos_resources_sat(&self.cfg);
                        }
                        if z.meta.title.is_empty() { "Untitled".to_string() } else { z.meta.title.clone() }
                    }
                    _ => "Collection".to_string(),
                };
                let msg = format!(
                    "Drive {}: mounted .ZPT '{}' ({}){}",
                    d,
                    zpt_path.display(),
                    title,
                    cow.map(|c| format!(" [CoW overlay: {}]", c.display())).unwrap_or_default()
                );
                self.push_line(&msg);
                msg
            }
            Err(e) => {
                let msg = format!("ZPTMOUNT error: {}", e);
                self.push_line(&msg);
                msg
            }
        }
    }

    pub fn cycle_cpu_era(&mut self) {
        let cur = CpuEra::ALL.iter().position(|&e| e == self.cfg.cpu_profile).unwrap_or(5);
        let next = CpuEra::ALL[(cur + 1) % CpuEra::ALL.len()];
        self.cfg.apply_era_preset(next);
        self.plan = solve_dos_resources_sat(&self.cfg);
        let f = next.features();
        self.push_line(&format!("CPU era switched -> {} ({} cycles, 3dfx={})", f.brand, self.cfg.effective_cycles(), self.cfg.tdfx_enabled));
    }

    pub fn cycle_video_mode(&mut self, pool: &ParallelPool) {
        let next = match self.cfg.machine.as_str() {
            "vga" => "vesa_vbe",
            "vesa_vbe" => "3dfx_voodoo",
            _ => "vga",
        };
        self.cfg.machine = next.to_string();
        match next {
            "vesa_vbe" => {
                self.vid.render_vbe_showcase(self.time_s, 640, 480);
                self.view = HyperViewMode::VbeDemo;
            }
            "3dfx_voodoo" => {
                self.cfg.tdfx_enabled = true;
                self.vid.render_3dfx_voodoo_scene(pool, self.time_s, &self.cfg, 640, 480);
                self.view = HyperViewMode::Glide3dfxDemo;
            }
            _ => {
                self.vid.set_mode(DosVideoMode::Text80x25);
                self.view = HyperViewMode::Prompt;
            }
        }
        self.push_line(&format!("Video adapter -> {} (scaler={})", self.cfg.machine, self.cfg.scaler));
    }

    pub fn exec_command(&mut self, raw_cmd: &str, pool_opt: Option<&ParallelPool>) -> String {
        let trimmed = raw_cmd.trim().trim_start_matches('@').trim();
        if trimmed.is_empty() || trimmed.starts_with("::") || trimmed.starts_with(':') {
            return String::new();
        }
        let local_pool;
        let pool = match pool_opt {
            Some(p) => p,
            None => {
                local_pool = ParallelPool::new(Some(4));
                &local_pool
            }
        };
        let prompt = self.prompt_prefix();
        if self.env.echo_on && !raw_cmd.trim_start().starts_with('@') {
            self.push_line(&format!("{} {}", prompt, trimmed));
        }

        let expanded = self.env.expand_vars(trimmed);
        let (cmd, redir) = DosShellEnv::split_redirection(&expanded);
        let out = self.exec_command_core(cmd.trim(), pool);

        if let Some((redir_file, append)) = redir {
            let mut payload = if append {
                self.vfs.read_file(&redir_file).unwrap_or_default()
            } else {
                Vec::new()
            };
            payload.extend_from_slice(out.as_bytes());
            if !out.ends_with('\n') {
                payload.extend_from_slice(b"\r\n");
            }
            if let Err(e) = self.vfs.write_file(&redir_file, &payload) {
                let msg = format!("Redirection error ({}): {}", redir_file, e);
                self.push_line(&msg);
                return msg;
            }
            return String::new();
        }
        out
    }

    fn exec_command_core(&mut self, cmd: &str, pool: &ParallelPool) -> String {
        if cmd.is_empty() {
            return String::new();
        }

        // Drive letter switch e.g. "C:" or "Z:"
        if cmd.len() == 2 && cmd.as_bytes()[1] == b':' && cmd.as_bytes()[0].is_ascii_alphabetic() {
            let d = (cmd.as_bytes()[0] as char).to_ascii_uppercase();
            if self.vfs.mounts.contains_key(&d) {
                self.vfs.cur_drive = d;
                return format!("Switched to {}:", d);
            }
            let e = format!("Drive {}: is not mounted.", d);
            self.push_line(&e);
            return e;
        }

        let mut parts = cmd.splitn(2, char::is_whitespace);
        let verb = parts.next().unwrap_or("").to_ascii_uppercase();
        let rest = parts.next().unwrap_or("").trim();

        match verb.as_str() {
            "REM" => String::new(),
            "ECHO" | "ECHO." => {
                if rest.eq_ignore_ascii_case("OFF") {
                    self.env.echo_on = false;
                    return String::new();
                } else if rest.eq_ignore_ascii_case("ON") {
                    self.env.echo_on = true;
                    return String::new();
                } else if verb == "ECHO" && rest.is_empty() {
                    let s = format!("ECHO is {}", if self.env.echo_on { "on" } else { "off" });
                    self.push_line(&s);
                    return s;
                }
                self.push_line(rest);
                rest.to_string()
            }
            "CLS" => {
                self.lines.clear();
                self.view = HyperViewMode::Prompt;
                String::new()
            }
            "EXIT" | "QUIT" => {
                self.should_exit = true;
                "EXIT".to_string()
            }
            "VER" => {
                let toks: Vec<&str> = rest.split_whitespace().collect();
                if toks.len() >= 3 && toks[0].eq_ignore_ascii_case("SET") {
                    let maj = toks[1].parse::<u8>().unwrap_or(6);
                    let min = toks[2].parse::<u8>().unwrap_or(22);
                    self.cfg.dos_version = format!("{}.{:02}", maj, min);
                    self.env.set_var_ci("DOSVER", &self.cfg.dos_version);
                }
                let s = format!(
                    "HyperDOS Version {} (MS-DOS 4.10–6.22 Compatible) | CPU={} | 3dfx={}",
                    self.cfg.dos_version,
                    self.cfg.cpu_profile.features().name,
                    self.cfg.tdfx_enabled
                );
                self.push_line(&s);
                s
            }
            "MEM" | "CONFIG" => self.cmd_mem_config(rest),
            "CPU" => self.cmd_cpu(rest),
            "JOYPAD" | "PAD" => self.cmd_joypad(rest),
            "FULLSCREEN" | "FULLSCR" | "FS" => self.cmd_fullscreen(rest),
            "CYCLES" => {
                if !rest.is_empty() {
                    self.cfg.cycles = rest.to_string();
                }
                let s = format!("CPU cycles = {} (effective={})", self.cfg.cycles, self.cfg.effective_cycles());
                self.push_line(&s);
                s
            }
            "VIDEO" => self.cmd_video(rest, pool),
            "CRT" => self.cmd_crt(rest, pool),
            "VBE" => {
                self.vid.render_vbe_showcase(self.time_s, 640, 480);
                self.view = HyperViewMode::VbeDemo;
                let s = format!("VESA VBE {}x{}x{} LFB showcase active", self.cfg.vbe_width, self.cfg.vbe_height, self.cfg.vbe_bpp);
                self.push_line(&s);
                s
            }
            "3DFX" | "GLIDE" => {
                self.cfg.apply_era_preset(CpuEra::Pentium3);
                self.plan = solve_dos_resources_sat(&self.cfg);
                self.vid.render_3dfx_voodoo_scene(pool, self.time_s, &self.cfg, 640, 480);
                self.view = HyperViewMode::Glide3dfxDemo;
                let st = &self.vid.voodoo.stats;
                let s = format!("Pentium III 3dfx Voodoo2 active: {} tris, {} tiles, {:.2}ms", st.tris, st.active_tiles, st.render_ms);
                self.push_line(&s);
                s
            }
            "MOUNT" => self.cmd_mount(rest),
            "ZPTMOUNT" => self.cmd_zptmount(rest),
            "ZPTPACK" => self.cmd_zptpack(rest),
            "ZPTINFO" => self.cmd_zptinfo(rest, false),
            "ZPTVERIFY" => self.cmd_zptinfo(rest, true),
            "CD" | "CHDIR" => self.cmd_cd(rest),
            "TYPE" | "CAT" => self.cmd_type(rest),
            "GAMES" => self.cmd_games(),
            "LOADHIGH" | "LH" => {
                if rest.is_empty() {
                    "Usage: LH <program>".into()
                } else {
                    self.exec_command_core(rest, pool)
                }
            }
            "PDFGUIDE" => {
                let target = if rest.is_empty() {
                    PathBuf::from("HYPERDOS4_EXPERT_GUIDE.pdf")
                } else {
                    PathBuf::from(rest)
                };
                match generate_expert_pdf_guide(&target) {
                    Ok(n) => {
                        let s = format!("Wrote {} ({} bytes)", target.display(), n);
                        self.push_line(&s);
                        s
                    }
                    Err(_) if rest.is_empty() => {
                        let fallback = user_appdata_root().join("HYPERDOS4_EXPERT_GUIDE.pdf");
                        match generate_expert_pdf_guide(&fallback) {
                            Ok(n) => {
                                let s = format!("Wrote {} ({} bytes)", fallback.display(), n);
                                self.push_line(&s);
                                s
                            }
                            Err(e) => {
                                let s = format!("PDF error: {}", e);
                                self.push_line(&s);
                                s
                            }
                        }
                    }
                    Err(e) => {
                        let s = format!("PDF error: {}", e);
                        self.push_line(&s);
                        s
                    }
                }
            }
            "ZPTGUI" | "ZPTSTUDIO" => self.launch_zpt_studio_gui(),
            "BEAST" | "ENGINE" => self.cmd_beast(rest),
            "HELP" => {
                self.view = HyperViewMode::HelpOverlay;
                let s = "Commands: MOUNT UNMOUNT IMGMOUNT ZPTMOUNT BEAST COMPAT DIR MD RD DEL COPY XCOPY REN MOVE ATTRIB TREE FIND SORT FC SET PATH VER SETVER LOADFIX JOYPAD FS CPU VIDEO VBE 3DFX MEM CLS EXIT";
                self.push_line(s);
                s.to_string()
            }
            _ => {
                if let Some(res) = dispatch_dos_builtin(
                    &verb,
                    rest,
                    &mut self.vfs,
                    &mut self.env,
                    &mut self.cfg,
                    &mut self.plan,
                ) {
                    if !res.is_empty() {
                        self.push_line(&res);
                    }
                    return res;
                }
                self.cmd_run_program(cmd, pool)
            }
        }
    }

    fn cmd_mem_config(&mut self, rest: &str) -> String {
        if rest.trim().eq_ignore_ascii_case("SAVE") {
            return self.save_cfg_now();
        }
        if rest.to_ascii_uppercase().starts_with("SET ") {
            let kv = rest[4..].trim();
            if let Some((k, v)) = kv.split_once(['=', ' ']) {
                match self.cfg.set_key(k.trim(), v.trim()) {
                    Ok(()) => {
                        self.plan = solve_dos_resources_sat(&self.cfg);
                        if let Some(ref p) = self.cfg_path {
                            let _ = save_cfg(p, &self.cfg);
                        }
                        let s = format!("Updated {} = {} (HyperSAT sat_ok={})", k.trim(), v.trim(), self.plan.sat_ok);
                        self.push_line(&s);
                        return s;
                    }
                    Err(e) => {
                        self.push_line(&e);
                        return e;
                    }
                }
            }
        }
        let s = format!(
            "ConvFree={}KB | XMS={}MB | EMS={}MB | DPMI={} | SAT={}({:.2}ms) | {} | UMB={:?}",
            self.plan.conventional_free_kb,
            self.cfg.xms_mb,
            self.cfg.ems_mb,
            self.cfg.dpmi,
            self.plan.sat_ok,
            self.plan.solve_ms,
            self.plan.blaster_env,
            self.plan.umb_map
        );
        self.push_line(&s);
        s
    }

    fn cmd_cpu(&mut self, rest: &str) -> String {
        if rest.is_empty() {
            let f = self.cfg.cpu_profile.features();
            let s = format!("CPU={} ({}) cycles={} FPU={} MMX={} SSE={} 3dfx={}", f.name, f.brand, self.cfg.effective_cycles(), self.cfg.fpu, self.cfg.mmx, self.cfg.sse, self.cfg.tdfx_enabled);
            self.push_line(&s);
            return s;
        }
        match CpuEra::from_str(rest) {
            Some(era) => {
                self.cfg.apply_era_preset(era);
                self.plan = solve_dos_resources_sat(&self.cfg);
                let f = era.features();
                let s = format!("CPU profile -> {} ({}, cycles={}, SSE={}, 3dfx={})", f.name, f.brand, self.cfg.effective_cycles(), self.cfg.sse, self.cfg.tdfx_enabled);
                self.push_line(&s);
                s
            }
            None => {
                let s = format!("Unknown CPU era '{}'. Use: 8086 | 286 | 386 | 486 | pentium | pentium3", rest);
                self.push_line(&s);
                s
            }
        }
    }

    fn cmd_video(&mut self, rest: &str, pool: &ParallelPool) -> String {
        let toks: Vec<&str> = rest.split_whitespace().collect();
        if toks.is_empty() {
            let s = format!("Video machine={} vbe={}x{}x{} scaler={}", self.cfg.machine, self.cfg.vbe_width, self.cfg.vbe_height, self.cfg.vbe_bpp, self.cfg.scaler);
            self.push_line(&s);
            return s;
        }
        self.cfg.machine = match toks[0].to_ascii_lowercase().as_str() {
            "hercules" | "mda" => {
                self.vid.render_crt_showcase(DosVideoMode::Hercules, self.time_s);
                self.view = HyperViewMode::Graphics;
                "hercules".to_string()
            }
            "cga" => {
                self.vid.render_crt_showcase(DosVideoMode::Cga4, self.time_s);
                self.view = HyperViewMode::Graphics;
                "cga".to_string()
            }
            "tandy" => {
                self.vid.render_crt_showcase(DosVideoMode::Tandy16, self.time_s);
                self.view = HyperViewMode::Graphics;
                "tandy".to_string()
            }
            "ega" => {
                self.vid.render_crt_showcase(DosVideoMode::Ega16, self.time_s);
                self.view = HyperViewMode::Graphics;
                "ega".to_string()
            }
            "mode13h" | "13h" => {
                self.vid.render_crt_showcase(DosVideoMode::Mode13h, self.time_s);
                self.view = HyperViewMode::Graphics;
                "vga".to_string()
            }
            "modex" => {
                self.vid.render_crt_showcase(DosVideoMode::ModeX, self.time_s);
                self.view = HyperViewMode::Graphics;
                "vga".to_string()
            }
            other => other.to_string(),
        };
        if let Some(w) = toks.get(1).and_then(|s| s.parse::<u32>().ok()) {
            self.cfg.vbe_width = w.clamp(320, 1920);
        }
        if let Some(h) = toks.get(2).and_then(|s| s.parse::<u32>().ok()) {
            self.cfg.vbe_height = h.clamp(200, 1200);
        }
        if self.cfg.machine == "3dfx_voodoo" {
            self.cfg.tdfx_enabled = true;
            self.vid.render_3dfx_voodoo_scene(pool, self.time_s, &self.cfg, 640, 480);
            self.view = HyperViewMode::Glide3dfxDemo;
        } else if self.cfg.machine == "vesa_vbe" {
            self.vid.render_vbe_showcase(self.time_s, 640, 480);
            self.view = HyperViewMode::VbeDemo;
        } else if matches!(self.cfg.machine.as_str(), "vgaonly" | "text") || (self.cfg.machine == "vga" && self.view != HyperViewMode::Graphics) {
            self.vid.set_mode(DosVideoMode::Text80x25);
            self.view = HyperViewMode::Prompt;
        }
        let s = format!("Video set to {} ({}x{})", self.cfg.machine, self.cfg.vbe_width, self.cfg.vbe_height);
        self.push_line(&s);
        s
    }

    fn cmd_crt(&mut self, rest: &str, pool: &ParallelPool) -> String {
        let toks: Vec<&str> = rest.split_whitespace().collect();
        let kind = match self.vid.mode {
            DosVideoMode::Text80x25 => DosVideoModeKind::Text80x25,
            DosVideoMode::Hercules => DosVideoModeKind::Hercules,
            DosVideoMode::Cga4 => DosVideoModeKind::Cga4,
            DosVideoMode::Tandy16 => DosVideoModeKind::Tandy16,
            DosVideoMode::Ega16 => DosVideoModeKind::Ega16,
            DosVideoMode::Mode13h => DosVideoModeKind::Mode13h,
            DosVideoMode::ModeX => DosVideoModeKind::ModeX,
            DosVideoMode::VesaVbe { .. } => DosVideoModeKind::VesaVbe,
            DosVideoMode::Voodoo3dfx { .. } => DosVideoModeKind::Voodoo3dfx,
        };
        if toks.is_empty() || toks[0].eq_ignore_ascii_case("STATUS") {
            let p = resolve_crt_profile(kind, &self.cfg);
            let s = format!(
                "CRT preset={} gamut={} scaler={} mask={:?}({:.2}) scan={:.2} bloom={:.2} vib={:.2} hal={:.2} det={:.2} cga_comp={} herc={} v22={}",
                self.cfg.crt_preset,
                self.cfg.crt_phosphor_gamut,
                self.cfg.scaler,
                p.mask,
                p.mask_strength,
                p.scanline_strength,
                p.asinh_bloom,
                p.vibrance,
                p.halation,
                p.detail_w158,
                self.cfg.cga_composite,
                self.cfg.hercules_phosphor,
                self.cfg.voodoo_22bit_filter
            );
            self.push_line(&s);
            return s;
        }
        let sub = toks[0].to_ascii_uppercase();
        let arg = toks.get(1).copied().unwrap_or("");
        if sub == "DEMO" {
            let arg_lo = arg.to_ascii_lowercase();
            match arg_lo.as_str() {
                "hercules" => return self.cmd_video("hercules", pool),
                "cga" => return self.cmd_video("cga", pool),
                "tandy" => return self.cmd_video("tandy", pool),
                "ega" => return self.cmd_video("ega", pool),
                "modex" => return self.cmd_video("modex", pool),
                "vbe" => {
                    self.vid.render_vbe_showcase(self.time_s, 640, 480);
                    self.view = HyperViewMode::VbeDemo;
                    let s = "CRT showcase: VESA VBE LFB".to_string();
                    self.push_line(&s);
                    return s;
                }
                "3dfx" => {
                    self.vid.render_3dfx_voodoo_scene(pool, self.time_s, &self.cfg, 640, 480);
                    self.view = HyperViewMode::Glide3dfxDemo;
                    let s = "CRT showcase: 3dfx Voodoo2 22-bit".to_string();
                    self.push_line(&s);
                    return s;
                }
                _ => return self.cmd_video("mode13h", pool),
            }
        }
        let key_opt = match sub.as_str() {
            "PRESET" => Some("video.crt_preset"),
            "GAMUT" => Some("video.crt_phosphor_gamut"),
            "SCALER" => Some("video.scaler"),
            "SCAN" | "SCANLINES" => Some("video.crt_scanlines"),
            "BLOOM" => Some("video.crt_asinh_bloom"),
            "VIBRANCE" | "VIB" => Some("video.crt_vibrance"),
            "HALATION" | "HAL" => Some("video.crt_halation"),
            "MASK" => Some("video.crt_mask_strength"),
            "CURV" | "CURVATURE" => Some("video.crt_curvature"),
            "CONV" | "CONVERGENCE" => Some("video.crt_convergence"),
            "DETAIL" | "W158" => Some("video.upscaler_detail_w158"),
            "COMPOSITE" => Some("video.cga_composite"),
            "HERC" | "HERCULES" => Some("video.hercules_phosphor"),
            "DOUBLESCAN" => Some("video.vga_doublescan"),
            "VOODOO22" => Some("video.voodoo_22bit_filter"),
            _ => None,
        };
        let msg = if let Some(key) = key_opt {
            if arg.is_empty() {
                format!("Usage: CRT {} <value>", sub)
            } else {
                match self.cfg.set_key(key, arg) {
                    Ok(()) => {
                        if let Some(ref p) = self.cfg_path {
                            let _ = save_cfg(p, &self.cfg);
                        }
                        if matches!(self.vid.mode, DosVideoMode::Voodoo3dfx { .. }) {
                            self.vid.render_3dfx_voodoo_scene(pool, self.time_s, &self.cfg, 640, 480);
                        }
                        format!("CRT updated {} = {}", key, arg)
                    }
                    Err(e) => format!("CRT error: {}", e),
                }
            }
        } else {
            "Usage: CRT [STATUS|PRESET|GAMUT|SCALER|SCAN|BLOOM|VIBRANCE|HALATION|MASK|DETAIL|COMPOSITE|HERC|DOUBLESCAN|VOODOO22|DEMO]".to_string()
        };
        self.push_line(&msg);
        msg
    }

    fn parse_drive_and_arg(rest: &str) -> (Option<char>, &str) {
        let mut p = rest.splitn(2, char::is_whitespace);
        let first = p.next().unwrap_or("");
        let second = p.next().unwrap_or("").trim();
        let fc = first.trim_end_matches(':');
        if fc.len() == 1 && !second.is_empty() {
            let ch = fc.as_bytes()[0] as char;
            if ch.is_ascii_alphabetic() {
                return (Some(ch.to_ascii_uppercase()), second);
            }
        }
        (None, rest.trim())
    }

    fn cmd_mount(&mut self, rest: &str) -> String {
        if rest.is_empty() {
            let mut out = Vec::new();
            for (d, m) in &self.vfs.mounts {
                let desc = match m {
                    DosMount::HostDir(p) => format!("{}: -> HostDir({})", d, p.display()),
                    DosMount::ZptArchive(z) => format!("{}: -> ZPT({})", d, z.archive_path.display()),
                    DosMount::InternalRom(_) => format!("{}: -> HyperDOS 4.10 System ROM", d),
                    DosMount::DiskImage { path, drive_type } => format!("{}: -> IMG({}, {})", d, path.display(), drive_type),
                };
                out.push(desc);
            }
            for l in &out {
                self.push_line(l);
            }
            return out.join(" | ");
        }
        let toks: Vec<&str> = rest.split_whitespace().collect();
        if toks.len() >= 2 && toks[0].eq_ignore_ascii_case("-u") {
            let ch = toks[1].trim_end_matches(':').chars().next().unwrap_or(' ');
            return match self.vfs.unmount(ch) {
                Ok(()) => { let s = format!("Unmounted drive {}:", ch.to_ascii_uppercase()); self.push_line(&s); s }
                Err(e) => { let s = format!("MOUNT -U error: {}", e); self.push_line(&s); s }
            };
        }
        let (d_opt, path_s) = Self::parse_drive_and_arg(rest);
        let norm = normalize_host_path(Path::new(path_s.trim_matches('"')));
        self.mount_host_directory(d_opt, &norm)
    }

    fn cmd_zptmount(&mut self, rest: &str) -> String {
        if rest.is_empty() {
            let s = "Usage: ZPTMOUNT [D] <archive.zpt>";
            self.push_line(s);
            return s.to_string();
        }
        let (d_opt, path_s) = Self::parse_drive_and_arg(rest);
        self.mount_zpt_file(d_opt, Path::new(path_s.trim_matches('"')))
    }

    fn cmd_zptpack(&mut self, rest: &str) -> String {
        let toks: Vec<&str> = rest.split_whitespace().collect();
        if toks.len() < 2 {
            let s = "Usage: ZPTPACK <src_dir> <out.zpt> [title]";
            self.push_line(s);
            return s.to_string();
        }
        let src_dir = Path::new(toks[0]);
        let mut cpu_prof = self.cfg.cpu_profile.features().name.to_string();
        let mut vid_mode = self.cfg.machine.clone();
        let mut dos_ver = self.cfg.dos_version.clone();
        if let Ok(rep) = audit_dos_library(src_dir, 4) {
            if rep.count_80s > 0 && rep.count_mid90s == 0 && rep.count_late90s == 0 {
                cpu_prof = "8086/286".into();
                vid_mode = "cga/ega".into();
                dos_ver = "4.10".into();
            } else if rep.count_late90s > 0 {
                cpu_prof = "Pentium/3dfx".into();
                vid_mode = "vesa_vbe".into();
                dos_ver = "6.22".into();
            }
        }
        let meta = ZptMeta {
            title: toks.get(2).copied().unwrap_or("Retro DOS Collection").to_string(),
            cpu_profile: cpu_prof,
            video_mode: vid_mode,
            dos_ver,
            ..ZptMeta::default()
        };
        match zpt_pack_dir(Path::new(toks[0]), Path::new(toks[1]), &meta) {
            Ok(st) => {
                let s = format!(
                    "Packed {} files ({} unique blobs, dedup_saved={}B, ratio={:.2}x) -> {}",
                    st.file_count, st.unique_blobs, st.dedup_saved_bytes, st.ratio, toks[1]
                );
                self.push_line(&s);
                s
            }
            Err(e) => {
                let s = format!("ZPTPACK error: {}", e);
                self.push_line(&s);
                s
            }
        }
    }

    fn cmd_zptinfo(&mut self, rest: &str, verify_full: bool) -> String {
        let p = Path::new(rest.trim_matches('"'));
        let res = if verify_full { zpt_verify(p) } else { zpt_inspect(p) };
        match res {
            Ok(rep) => {
                let s = format!(
                    "ZPT '{}' files={} unique={} dedup={}B raw={}B arch={}B ratio={:.2}x sha256_ok={}",
                    rep.meta.title, rep.file_count, rep.unique_blobs, rep.dedup_saved_bytes,
                    rep.total_raw_bytes, rep.archive_bytes, rep.ratio, rep.archive_sha256_ok
                );
                self.push_line(&s);
                s
            }
            Err(e) => {
                let s = format!("ZPT error: {}", e);
                self.push_line(&s);
                s
            }
        }
    }

    fn cmd_cd(&mut self, rest: &str) -> String {
        let clean = rest.trim().trim_matches('"');
        match self.vfs.resolve_dos_path(clean) {
            Ok((d, rel)) => {
                self.vfs.cur_drive = d;
                self.vfs.cur_dirs.insert(d, rel.clone());
                format!("{}:\\{}", d, rel)
            }
            Err(e) => {
                self.push_line(&e);
                e
            }
        }
    }

    fn cmd_type(&mut self, rest: &str) -> String {
        match self.vfs.read_file(rest) {
            Ok(bytes) => {
                let text = String::from_utf8_lossy(&bytes[..bytes.len().min(4096)]).into_owned();
                self.push_line(&text);
                text
            }
            Err(e) => {
                self.push_line(&e);
                e
            }
        }
    }

    fn is_utility_dos_name(up: &str) -> bool {
        matches!(
            up,
            "SETUP.EXE"
                | "INSTALL.EXE"
                | "INSTALL.COM"
                | "INSTDOS.EXE"
                | "DOS4GW.EXE"
                | "CWSDPMI.EXE"
                | "PMODEW.EXE"
                | "DOS32A.EXE"
                | "ULTRAMID.EXE"
                | "ULTRASND.EXE"
                | "SETSOUND.EXE"
                | "SOUNDSET.EXE"
                | "CONFIG.EXE"
                | "README.EXE"
                | "README.BAT"
                | "INSTALL.BAT"
                | "COMMIT.EXE"
                | "DWANGO.EXE"
                | "IPXSETUP.EXE"
                | "SERSETUP.EXE"
                | "MODEM.EXE"
                | "HELPME.EXE"
                | "DOCSHELL.EXE"
                | "DETECT.EXE"
                | "AUTORUN.EXE"
                | "PKG2ZIP.EXE"
                | "LHA.EXE"
        )
    }

    fn is_runnable_dos_game(&self, dos_path: &str, file_name: &str) -> bool {
        let up = file_name.to_ascii_uppercase();
        if !(up.ends_with(".COM") || up.ends_with(".EXE") || up.ends_with(".BAT")) {
            return false;
        }
        if Self::is_utility_dos_name(&up) {
            return false;
        }
        if up.ends_with(".EXE") {
            if let Ok(bytes) = self.vfs.read_file(dos_path) {
                let prof = classify_dos_executable(&bytes, &up);
                if matches!(prof.extender, "WIN-PE" | "WIN-NE") {
                    return false;
                }
            }
        }
        true
    }

    fn pick_best_game_entry(&self, drv: char, sub: &str, match_stem: Option<&str>) -> Option<String> {
        let dir_dos = format!("{}:\\{}", drv, sub);
        let items = self.vfs.list_dir(&dir_dos).ok()?;
        let sub_norm = sub.to_ascii_lowercase().replace(' ', "");
        let mut candidates: Vec<(i32, String)> = Vec::new();
        for it in items {
            if it.is_dir {
                continue;
            }
            let full = format!("{}\\{}", dir_dos, it.name);
            if !self.is_runnable_dos_game(&full, &it.name) {
                continue;
            }
            let up = it.name.to_ascii_uppercase();
            let stem_low = Path::new(&it.name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let mut score = 10i32;
            if let Some(ms) = match_stem {
                if stem_low == ms {
                    score += 100;
                }
            }
            if stem_low == sub_norm {
                score += 50;
            }
            if up.ends_with(".EXE") {
                score += 15;
            } else if up.ends_with(".COM") {
                score += 10;
            }
            candidates.push((score, it.name));
        }
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        candidates.into_iter().next().map(|(_, n)| n)
    }

    fn try_resolve_subfolder_game(&self, prog: &str) -> Option<(String, String)> {
        if prog.is_empty() || prog.contains(['\\', '/', ':', ' ']) {
            return None;
        }
        let target = prog
            .trim_end_matches(".exe")
            .trim_end_matches(".EXE")
            .trim_end_matches(".com")
            .trim_end_matches(".COM")
            .trim_end_matches(".bat")
            .trim_end_matches(".BAT")
            .to_ascii_lowercase();
        let drv = self.vfs.cur_drive;
        let root = format!("{}:\\", drv);
        let items = self.vfs.list_dir(&root).ok()?;
        for it in &items {
            if it.is_dir && it.name.to_ascii_lowercase().replace(' ', "") == target {
                if let Some(best) = self.pick_best_game_entry(drv, &it.name, Some(&target)) {
                    return Some((it.name.clone(), best));
                }
            }
        }
        for it in &items {
            if !it.is_dir {
                continue;
            }
            let dir_dos = format!("{}:\\{}", drv, it.name);
            if let Ok(sub_items) = self.vfs.list_dir(&dir_dos) {
                for sit in sub_items {
                    if sit.is_dir {
                        continue;
                    }
                    let stem_low = Path::new(&sit.name)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if stem_low == target && self.is_runnable_dos_game(&format!("{}\\{}", dir_dos, sit.name), &sit.name) {
                        return Some((it.name.clone(), sit.name));
                    }
                }
            }
        }
        None
    }

    fn cmd_games(&mut self) -> String {
        let mut found = Vec::new();
        let drives: Vec<char> = self.vfs.mounts.keys().copied().filter(|&d| d != 'Z').collect();
        for d in drives {
            if let Ok(items) = self.vfs.list_dir(&format!("{}:\\", d)) {
                for it in items {
                    if !it.is_dir {
                        let full = format!("{}:\\{}", d, it.name);
                        if self.is_runnable_dos_game(&full, &it.name) {
                            found.push(full);
                        }
                    } else if let Some(best) = self.pick_best_game_entry(d, &it.name, None) {
                        let tag = it.name.to_ascii_lowercase().replace(' ', "");
                        found.push(format!("{} ({}:\\{}\\{})", tag, d, it.name, best));
                    }
                }
            }
        }
        if found.is_empty() {
            let s = "No runnable DOS games found. Use MOUNT C <games_folder>.".to_string();
            self.push_line(&s);
            return s;
        }
        self.push_line(&format!("Runnable DOS games ({}):", found.len()));
        let mut cur_line = String::from("  ");
        for (i, item) in found.iter().enumerate() {
            let sep = if i + 1 < found.len() { ", " } else { "" };
            let piece = format!("{}{}", item, sep);
            if cur_line.len() > 2 && cur_line.len() + piece.len() > 82 {
                self.push_line(cur_line.trim_end());
                cur_line = String::from("  ");
            }
            cur_line.push_str(&piece);
        }
        if cur_line.len() > 2 {
            self.push_line(cur_line.trim_end());
        }
        self.push_line("Tip: Type a game name (e.g. DOOM, HIOCTANE, CHESS, KEEN1) to launch.");
        format!("Runnable DOS games ({}): {}", found.len(), found.join(", "))
    }

    pub fn handle_dropped_path(&mut self, path: &Path, pool: &ParallelPool) -> String {
        if path.is_dir() {
            return self.mount_host_directory(None, path);
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "zpt" {
            return self.mount_zpt_file(None, path);
        }
        if matches!(ext.as_str(), "com" | "exe" | "bat") {
            if let (Some(par), Some(fname)) = (path.parent(), path.file_name().and_then(|s| s.to_str())) {
                let existing = self.vfs.mounts.iter().find_map(|(&d, m)| match m {
                    DosMount::HostDir(p) if p == par => Some(d),
                    _ => None,
                });
                let drv = match existing {
                    Some(d) => {
                        self.vfs.cur_drive = d;
                        d
                    }
                    None => {
                        let _ = self.mount_host_directory(None, par);
                        self.vfs.cur_drive
                    }
                };
                self.push_line(&format!("Launching {}:\\{}", drv, fname));
                return self.exec_command(fname, Some(pool));
            }
        }
        let msg = format!("Unsupported dropped file: {}", path.display());
        self.push_line(&msg);
        msg
    }

    fn eval_bat_if_cond(&self, rest_after_if: &str) -> Option<(bool, String)> {
        let mut s = rest_after_if.trim();
        let negate = if s.to_ascii_uppercase().starts_with("NOT ") {
            s = s[4..].trim();
            true
        } else {
            false
        };
        let up = s.to_ascii_uppercase();
        if up.starts_with("EXIST ") {
            let tail = s[6..].trim();
            let (target, cmd_part) = tail.split_once(char::is_whitespace)?;
            let cond = self.vfs.exists(target.trim_matches('"'));
            return Some((cond ^ negate, cmd_part.trim().to_string()));
        }
        if up.starts_with("ERRORLEVEL ") {
            let tail = s[11..].trim();
            let (num_s, cmd_part) = tail.split_once(char::is_whitespace)?;
            let lvl = num_s.parse::<u8>().unwrap_or(0);
            let cond = self.env.last_errorlevel >= lvl;
            return Some((cond ^ negate, cmd_part.trim().to_string()));
        }
        if let Some(eq_idx) = s.find("==") {
            let lhs = s[..eq_idx].trim().trim_matches('"');
            let rhs_and_cmd = s[eq_idx + 2..].trim();
            let (rhs, cmd_part) = rhs_and_cmd.split_once(char::is_whitespace)?;
            let cond = lhs.eq_ignore_ascii_case(rhs.trim_matches('"'));
            return Some((cond ^ negate, cmd_part.trim().to_string()));
        }
        None
    }

    fn cmd_run_bat(&mut self, bytes: &[u8], args: &str, pool: &ParallelPool) -> String {
        let text = String::from_utf8_lossy(bytes);
        let lines: Vec<String> = text.lines().map(|l| l.trim().to_string()).collect();
        let mut labels = std::collections::BTreeMap::new();
        for (idx, l) in lines.iter().enumerate() {
            if let Some(lbl) = l.strip_prefix(':') {
                let clean_lbl = lbl.split_whitespace().next().unwrap_or("").to_ascii_uppercase();
                if !clean_lbl.is_empty() && !clean_lbl.starts_with(':') {
                    labels.insert(clean_lbl, idx + 1);
                }
            }
        }
        let mut arg_toks: Vec<String> = args.split_whitespace().map(|s| s.to_string()).collect();
        let mut pc = 0usize;
        let mut steps = 0usize;
        let mut last = String::new();
        while pc < lines.len() && steps < 10_000 {
            steps += 1;
            let raw = lines[pc].as_str();
            pc += 1;
            let no_at = raw.trim().trim_start_matches('@').trim();
            if no_at.is_empty() || no_at.starts_with(':') || no_at.to_ascii_uppercase().starts_with("REM ") {
                continue;
            }
            let mut l = no_at.to_string();
            for (idx, val) in arg_toks.iter().take(9).enumerate() {
                l = l.replace(&format!("%{}", idx + 1), val);
            }
            l = self.env.expand_vars(&l);
            let up = l.to_ascii_uppercase();
            if up == "SHIFT" {
                if !arg_toks.is_empty() {
                    arg_toks.remove(0);
                }
                continue;
            }
            if up.starts_with("GOTO ") {
                let lbl = l[5..].trim().trim_start_matches(':').to_ascii_uppercase();
                if lbl == "EOF" {
                    break;
                }
                if let Some(&target_pc) = labels.get(&lbl) {
                    pc = target_pc;
                    continue;
                }
            }
            if up.starts_with("IF ") {
                if let Some((cond_ok, then_cmd)) = self.eval_bat_if_cond(&l[3..]) {
                    if cond_ok {
                        let tu = then_cmd.to_ascii_uppercase();
                        if tu.starts_with("GOTO ") {
                            let lbl = then_cmd[5..].trim().trim_start_matches(':').to_ascii_uppercase();
                            if lbl == "EOF" { break; }
                            if let Some(&tpc) = labels.get(&lbl) { pc = tpc; }
                        } else {
                            last = self.exec_command(&then_cmd, Some(pool));
                        }
                    }
                    continue;
                }
            }
            if up.starts_with("CALL ") {
                last = self.exec_command(l[5..].trim(), Some(pool));
                continue;
            }
            if up.starts_with("FOR ") && up.contains(" IN ") && up.contains(" DO ") {
                if let (Some(lp), Some(rp)) = (l.find('('), l.find(')')) {
                    if rp > lp {
                        if let Some(do_idx) = l.to_ascii_uppercase().find(" DO ") {
                            let var_tok = l[4..].split_whitespace().next().unwrap_or("%%f");
                            let list_str = &l[lp + 1..rp];
                            let body = l[do_idx + 4..].trim();
                            for item in list_str.split([',', ' ']).filter(|s| !s.is_empty()) {
                                let expanded_cmd = body.replace(var_tok, item);
                                last = self.exec_command(&expanded_cmd, Some(pool));
                            }
                            continue;
                        }
                    }
                }
            }
            last = self.exec_command(&l, Some(pool));
        }
        last
    }

    fn run_via_beast(&mut self, cand: &str, args: &str, profile: &DosExecProfile, stay_in_shell: bool) -> String {
        let notice = format!(
            "[BEAST] Detected {} ({}) -> launching {}...",
            profile.extender,
            profile.reason,
            if cand.is_empty() { "DOS-SHELL" } else { cand }
        );
        self.push_line(&notice);
        let prog_cmd = if cand.trim().is_empty() {
            String::new()
        } else if args.trim().is_empty() {
            cand.to_string()
        } else {
            format!("{} {}", cand, args.trim())
        };
        match launch_in_beast_engine(
            &self.cfg,
            &self.plan,
            &self.vfs,
            &prog_cmd,
            self.fullscreen_active,
            self.cfg.engine_auto_download,
            self.joy.connected,
            &self.env.vars,
            &self.env.compat_profile,
            stay_in_shell,
        ) {
            Ok(msg) => {
                self.env.last_errorlevel = 0;
                self.push_line(&msg);
                msg
            }
            Err(e) => {
                self.env.last_errorlevel = 1;
                let err = format!("Beast launch note: {}", e);
                self.push_line(&err);
                err
            }
        }
    }

    fn cmd_beast(&mut self, rest: &str) -> String {
        let toks: Vec<&str> = rest.split_whitespace().collect();
        if toks.is_empty() || toks[0].eq_ignore_ascii_case("STATUS") {
            let rt = find_beast_runtime(&self.cfg)
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "not installed (type BEAST SETUP)".to_string());
            let s = format!(
                "Beast Engine: backend={} compat={} auto_download={} shader={} runtime={}",
                self.cfg.engine_backend, self.env.compat_profile, self.cfg.engine_auto_download, self.cfg.engine_shader, rt
            );
            self.push_line(&s);
            return s;
        }
        match toks[0].to_ascii_lowercase().as_str() {
            "setup" | "install" => {
                self.push_line("[BEAST] Downloading official DOSBox-Staging x64 runtime...");
                match install_beast_engine_windows() {
                    Ok(p) => {
                        let s = format!("Beast Engine installed ready at {}", p.display());
                        self.push_line(&s);
                        s
                    }
                    Err(e) => {
                        self.push_line(&e);
                        e
                    }
                }
            }
            "auto" | "native" | "beast" | "force" => {
                let lower = toks[0].to_ascii_lowercase();
                let mode = if lower == "force" { "beast" } else { lower.as_str() };
                let _ = self.cfg.set_key("engine.backend", mode);
                let _ = self.save_cfg_now();
                let s = format!("engine.backend = {}", self.cfg.engine_backend);
                self.push_line(&s);
                s
            }
            "shell" => {
                let prof = DosExecProfile {
                    mode: crate::dos_beast_engine::DosExecMode::ProtectedMode32,
                    extender: "Beast-Shell",
                    needs_beast: true,
                    reason: "interactive BEAST SHELL".to_string(),
                };
                self.run_via_beast("", "", &prof, true)
            }
            "run" if toks.len() >= 2 => {
                let rest_cmd = toks[1..].join(" ");
                let prof = DosExecProfile {
                    mode: crate::dos_beast_engine::DosExecMode::ProtectedMode32,
                    extender: "Beast-Direct",
                    needs_beast: true,
                    reason: "explicit BEAST RUN command".to_string(),
                };
                self.run_via_beast(&rest_cmd, "", &prof, false)
            }
            _ => {
                let s = "Usage: BEAST [STATUS | SETUP | AUTO | NATIVE | FORCE | SHELL | RUN <exe>]".to_string();
                self.push_line(&s);
                s
            }
        }
    }

    fn cmd_run_program(&mut self, cmd: &str, pool: &ParallelPool) -> String {
        let mut parts = cmd.splitn(2, char::is_whitespace);
        let prog = parts.next().unwrap_or("");
        let args = parts.next().unwrap_or("");
        let candidates = [
            prog.to_string(),
            format!("{}.COM", prog),
            format!("{}.EXE", prog),
            format!("{}.BAT", prog),
        ];
        for cand in &candidates {
            if let Ok(bytes) = self.vfs.read_file(cand) {
                if cand.to_ascii_uppercase().ends_with(".BAT") {
                    let bat_needs = self
                        .vfs
                        .resolve_host_path(cand)
                        .map(|p| batch_needs_beast(&p))
                        .unwrap_or(false);
                    if (self.cfg.engine_backend == "beast")
                        || (self.cfg.engine_backend == "auto" && bat_needs)
                    {
                        let bat_prof = DosExecProfile {
                            mode: crate::dos_beast_engine::DosExecMode::HeavyGameExe,
                            extender: "BAT-GameLauncher",
                            needs_beast: true,
                            reason: "Batch launches protected-mode/TSR DOS game".to_string(),
                        };
                        return self.run_via_beast(cand, args, &bat_prof, false);
                    }
                    return self.cmd_run_bat(&bytes, args, pool);
                }
                let mut profile = classify_dos_executable(&bytes, cand);
                if matches!(profile.extender, "WIN-PE" | "WIN-NE") {
                    self.env.last_errorlevel = 1;
                    let msg = format!(
                        "[HyperDOS4] {} is a {} executable ({}). Run it natively on Windows rather than MS-DOS.",
                        cand, profile.extender, profile.reason
                    );
                    self.push_line(&msg);
                    return msg;
                }
                if !profile.needs_beast {
                    if let Some(host_p) = self.vfs.resolve_host_path(cand) {
                        if fingerprint_dos_binary(&host_p).needs_beast {
                            profile.needs_beast = true;
                        }
                    }
                }
                let want_beast = self.cfg.engine_backend == "beast"
                    || (self.cfg.engine_backend == "auto" && profile.needs_beast);
                if want_beast {
                    return self.run_via_beast(cand, args, &profile, false);
                }
                if let Err(e) = self.cpu.load_program(&bytes, args) {
                    if self.cfg.engine_backend == "auto" {
                        return self.run_via_beast(cand, args, &profile, false);
                    }
                    self.push_line(&e);
                    return e;
                }
                self.cpu.step_budget(200_000, &mut self.vfs, &mut self.vid, &self.cfg, &self.plan, pool);
                if (self.cpu.pmode_requested || self.cpu.fault_msg.is_some()) && self.cfg.engine_backend == "auto" {
                    let reason = self.cpu.fault_msg.clone().unwrap_or_else(|| "protected mode".to_string());
                    self.push_line(&format!("[BEAST] Native CPU escalation ({}) -> switching to Beast Engine...", reason));
                    let fallback_prof = DosExecProfile {
                        mode: crate::dos_beast_engine::DosExecMode::ProtectedMode32,
                        extender: "Auto-Escalated",
                        needs_beast: true,
                        reason,
                    };
                    return self.run_via_beast(cand, args, &fallback_prof, false);
                }
                let cap = self.cpu.stdout_capture.clone();
                if !cap.is_empty() {
                    self.push_line(&cap);
                }
                if !matches!(self.vid.mode, DosVideoMode::Text80x25) || !self.cpu.halted {
                    self.view = HyperViewMode::Graphics;
                }
                if !self.cpu.halted {
                    return "Running interactively (press ESC or Exit key in DOS program to return)".to_string();
                }
                let s = if let Some(ref f) = self.cpu.fault_msg {
                    self.env.last_errorlevel = 1;
                    format!("CPU Fault: {}", f)
                } else {
                    self.env.last_errorlevel = self.cpu.exit_code.unwrap_or(0);
                    format!(
                        "Program {} exited code={:?} (cycles={}, smc_inv={})",
                        cand, self.cpu.exit_code, self.cpu.cycles_exec, self.cpu.smc_invalidations
                    )
                };
                self.push_line(&s);
                return if cap.is_empty() { s } else { format!("{}{}", cap, s) };
            }
        }
        if let Some((sub_dir, entry_cmd)) = self.try_resolve_subfolder_game(prog) {
            let drv = self.vfs.cur_drive;
            self.vfs.cur_dirs.insert(drv, sub_dir.clone());
            self.push_line(&format!("[AUTO-CD] {}:\\{} -> {}", drv, sub_dir, entry_cmd));
            let full_cmd = if args.trim().is_empty() {
                entry_cmd
            } else {
                format!("{} {}", entry_cmd, args.trim())
            };
            return self.cmd_run_program(&full_cmd, pool);
        }
        self.env.last_errorlevel = 1;
        let msg = format!("Bad command or file name: {}", prog);
        self.push_line(&msg);
        msg
    }

    fn save_cfg_now(&mut self) -> String {
        if let Some(ref p) = self.cfg_path {
            match save_cfg(p, &self.cfg) {
                Ok(()) => {
                    let s = format!("Saved configuration to {}", p.display());
                    self.push_line(&s);
                    s
                }
                Err(e) => {
                    self.push_line(&e);
                    e
                }
            }
        } else {
            let s = "Updated runtime configuration (no cfg_path bound)".to_string();
            self.push_line(&s);
            s
        }
    }

    fn cmd_joypad(&mut self, rest: &str) -> String {
        let toks: Vec<&str> = rest.split_whitespace().collect();
        if toks.is_empty() {
            self.view = HyperViewMode::JoypadSetup;
            let s = format!(
                "Joypad GUI open: connected={} [{}] auto_map={} preset={}",
                self.joy.connected, self.joy.device_name, self.cfg.joypad_auto_map, self.cfg.joypad_preset
            );
            self.push_line(&s);
            return s;
        }
        match toks[0].to_ascii_lowercase().as_str() {
            "setup" | "gui" => {
                self.view = HyperViewMode::JoypadSetup;
                "Joypad setup overlay opened".to_string()
            }
            "save" => self.save_cfg_now(),
            "auto" => {
                if let Some(arg) = toks.get(1) {
                    let _ = self.cfg.set_key("joypad.auto_map", arg);
                    self.joy.auto_mapped_active = self.joy.connected && self.cfg.joypad_enabled && self.cfg.joypad_auto_map;
                    let _ = self.save_cfg_now();
                }
                let s = format!("joypad.auto_map = {}", self.cfg.joypad_auto_map);
                self.push_line(&s);
                s
            }
            "preset" => {
                let p = toks.get(1).copied().unwrap_or("arcade");
                self.cfg.apply_joypad_preset(p);
                let _ = self.save_cfg_now();
                let s = format!("Joypad preset -> {} (A={} B={} UP={})", self.cfg.joypad_preset, self.cfg.joypad_map[JoyInput::BtnA.index()], self.cfg.joypad_map[JoyInput::BtnB.index()], self.cfg.joypad_map[JoyInput::Up.index()]);
                self.push_line(&s);
                s
            }
            "bind" if toks.len() >= 3 => {
                let key = format!("joypad.{}", toks[1]);
                match self.cfg.set_key(&key, toks[2]) {
                    Ok(()) => {
                        self.cfg.joypad_preset = "custom".into();
                        let _ = self.save_cfg_now();
                        let s = format!("Bound joypad {} -> {}", toks[1].to_ascii_uppercase(), toks[2].to_ascii_uppercase());
                        self.push_line(&s);
                        s
                    }
                    Err(e) => {
                        self.push_line(&e);
                        e
                    }
                }
            }
            "deadzone" if toks.len() >= 2 => {
                let _ = self.cfg.set_key("joypad.deadzone", toks[1]);
                let _ = self.save_cfg_now();
                let s = format!("joypad.deadzone = {:.2}", self.cfg.joypad_deadzone);
                self.push_line(&s);
                s
            }
            _ => {
                let s = format!(
                    "Joypad={} [{}] pads={} auto_map={} preset={} (A={},B={},Start={})",
                    self.joy.connected,
                    self.joy.backend,
                    self.joy.pad_count,
                    self.cfg.joypad_auto_map,
                    self.cfg.joypad_preset,
                    self.cfg.joypad_map[JoyInput::BtnA.index()],
                    self.cfg.joypad_map[JoyInput::BtnB.index()],
                    self.cfg.joypad_map[JoyInput::BtnStart.index()],
                );
                self.push_line(&s);
                s
            }
        }
    }

    fn cmd_fullscreen(&mut self, rest: &str) -> String {
        let toks: Vec<&str> = rest.split_whitespace().collect();
        if toks.is_empty() || toks[0].eq_ignore_ascii_case("toggle") {
            let next = !self.fullscreen_active;
            self.pending_fullscreen_set = Some(next);
            let s = format!("Fullscreen -> {} (scale={}, hide_chrome={})", next, self.cfg.fullscreen_scale, self.cfg.fullscreen_hide_chrome);
            self.push_line(&s);
            return s;
        }
        match toks[0].to_ascii_lowercase().as_str() {
            "on" | "true" | "1" => {
                self.pending_fullscreen_set = Some(true);
            }
            "off" | "false" | "0" => {
                self.pending_fullscreen_set = Some(false);
            }
            "auto" if toks.len() >= 2 => {
                let _ = self.cfg.set_key("video.fullscreen", toks[1]);
                let _ = self.save_cfg_now();
            }
            "scale" if toks.len() >= 2 => {
                if let Err(e) = self.cfg.set_key("video.fullscreen_scale", toks[1]) {
                    self.push_line(&e);
                    return e;
                }
                let _ = self.save_cfg_now();
            }
            "hide" if toks.len() >= 2 => {
                let _ = self.cfg.set_key("video.fullscreen_hide_chrome", toks[1]);
                let _ = self.save_cfg_now();
            }
            _ => {}
        }
        let s = format!(
            "Fullscreen={} auto_start={} scale={} hide_chrome={}",
            self.fullscreen_active, self.cfg.fullscreen, self.cfg.fullscreen_scale, self.cfg.fullscreen_hide_chrome
        );
        self.push_line(&s);
        s
    }

    pub fn poll_joypad_tick(&mut self, pool: &ParallelPool, dt_s: f32) {
        let (notice, evs) = self.joy.poll_joypad_frame(&self.cfg.joy_poll_cfg(), dt_s);
        if let Some(msg) = notice {
            self.push_line(&msg);
        }
        self.cpu.joy_buttons = ((self.joy.cur_mask >> 4) & 0x0F) as u8;
        for ev in evs {
            self.cpu.inject_dos_key(
                ev.key_spec.bios_word,
                ev.key_spec.scancode,
                ev.key_spec.shift_bit,
                ev.pressed,
            );
        }
        if self.view == HyperViewMode::Graphics && !self.cpu.halted && !self.cpu.waiting_for_key {
            let budget = self.cfg.effective_cycles().min(40_000) as usize;
            self.cpu.step_budget(budget, &mut self.vfs, &mut self.vid, &self.cfg, &self.plan, pool);
            if self.cpu.halted {
                self.view = HyperViewMode::Prompt;
                let s = format!(
                    "Program exited code={:?} (cycles={}, smc_inv={})",
                    self.cpu.exit_code, self.cpu.cycles_exec, self.cpu.smc_invalidations
                );
                self.push_line(&s);
            }
        }
    }

    pub fn on_key_event(&mut self, vk: u32, pressed: bool, _pool: &ParallelPool) -> bool {
        if self.view == HyperViewMode::JoypadSetup && self.joy.setup.awaiting_key && pressed {
            if vk == 0x1B {
                self.joy.setup.awaiting_key = false;
                self.joy.setup.status_hint = "Rebind cancelled.".into();
                return true;
            }
            if let Some(kname) = vk_to_dos_key_name(vk) {
                let slot = self.joy.setup.selected_slot.min(JoyInput::ALL.len() - 1);
                let inp = JoyInput::ALL[slot];
                self.cfg.joypad_map[slot] = kname.to_string();
                self.cfg.joypad_preset = "custom".into();
                self.joy.setup.awaiting_key = false;
                self.joy.setup.status_hint = format!("Mapped {} -> [{}] (saved)", inp.label(), kname);
                let _ = self.save_cfg_now();
                return true;
            }
        }
        if self.view == HyperViewMode::Prompt && pressed && (vk == 0x26 || vk == 0x28) && !self.history.is_empty() {
            let len = self.history.len();
            let next_pos = match (vk, self.hist_pos) {
                (0x26, None) => Some(len - 1),
                (0x26, Some(i)) => Some(i.saturating_sub(1)),
                (0x28, Some(i)) if i + 1 < len => Some(i + 1),
                _ => None,
            };
            self.hist_pos = next_pos;
            self.input_line = next_pos.map(|i| self.history[i].clone()).unwrap_or_default();
        }
        if let Some(kname) = vk_to_dos_key_name(vk) {
            if let Some(spec) = lookup_dos_key(kname) {
                self.cpu.inject_dos_key(
                    if self.view == HyperViewMode::Prompt { 0 } else { spec.bios_word },
                    spec.scancode,
                    spec.shift_bit,
                    pressed,
                );
            }
        }
        false
    }

    pub fn on_canvas_click(&mut self, sx: i32, sy: i32, _pool: &ParallelPool) {
        if self.view != HyperViewMode::JoypadSetup {
            return;
        }
        let body_y0 = TOOLBAR_H + 6;
        let btn_y0 = body_y0 + 86;
        let btn_y1 = body_y0 + 114;
        if sy >= btn_y0 && sy <= btn_y1 {
            if (24..=108).contains(&sx) {
                self.cfg.apply_joypad_preset("arcade");
                self.joy.setup.status_hint = "Loaded ARCADE preset (auto-mapped).".into();
                let _ = self.save_cfg_now();
            } else if (116..=182).contains(&sx) {
                self.cfg.apply_joypad_preset("fps");
                self.joy.setup.status_hint = "Loaded FPS preset (WASD + Mouse-style arrows).".into();
                let _ = self.save_cfg_now();
            } else if (190..=286).contains(&sx) {
                self.cfg.apply_joypad_preset("platformer");
                self.joy.setup.status_hint = "Loaded PLATFORMER preset.".into();
                let _ = self.save_cfg_now();
            } else if (294..=360).contains(&sx) {
                self.cfg.apply_joypad_preset("rpg");
                self.joy.setup.status_hint = "Loaded RPG preset.".into();
                let _ = self.save_cfg_now();
            } else if (376..=514).contains(&sx) {
                self.cfg.joypad_auto_map = !self.cfg.joypad_auto_map;
                self.joy.auto_mapped_active = self.joy.connected && self.cfg.joypad_enabled && self.cfg.joypad_auto_map;
                self.joy.setup.status_hint = format!("Live Auto-Map -> {}", self.cfg.joypad_auto_map);
                let _ = self.save_cfg_now();
            } else if (524..=632).contains(&sx) {
                self.joy.setup.learn_mode = !self.joy.setup.learn_mode;
                self.joy.setup.awaiting_key = false;
                self.joy.setup.status_hint = if self.joy.setup.learn_mode {
                    "LEARN PAD ON: Press a button or direction on your gamepad now...".into()
                } else {
                    "Learn mode cancelled.".into()
                };
            } else if (642..=740).contains(&sx) {
                let msg = self.save_cfg_now();
                self.joy.setup.status_hint = msg;
            } else if (750..=890).contains(&sx) {
                self.pending_fullscreen_set = Some(!self.fullscreen_active);
            }
            return;
        }
        let table_y0 = body_y0 + 128;
        let row_h = 50;
        if sy >= table_y0 && sy < table_y0 + 7 * row_h {
            let row = ((sy - table_y0) / row_h) as usize;
            let col = if (24..=468).contains(&sx) {
                Some(0usize)
            } else if (488..=932).contains(&sx) {
                Some(1usize)
            } else {
                None
            };
            if let Some(c) = col {
                let idx = c * 7 + row;
                if idx < JoyInput::ALL.len() {
                    self.joy.setup.selected_slot = idx;
                    self.joy.setup.awaiting_key = true;
                    self.joy.setup.learn_mode = false;
                    self.joy.setup.status_hint = format!(
                        "Rebinding [{}] -> press any keyboard key (ESC cancels)",
                        JoyInput::ALL[idx].label()
                    );
                }
            }
        }
    }

    fn launch_zpt_studio_gui(&mut self) -> String {
        let exe = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("zpt_studio.exe")))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| PathBuf::from("zpt_studio.exe"));
        let msg = match std::process::Command::new(&exe).spawn() {
            Ok(_) => format!("Launched HyperDOS .ZPT Studio ({})", exe.display()),
            Err(e) => format!("Could not start {}: {}", exe.display(), e),
        };
        self.push_line(&msg);
        msg
    }

    pub fn handle_toolbar_action(&mut self, act: u8, pool: &ParallelPool) {
        match act {
            ACT_CYCLE_CPU => self.cycle_cpu_era(),
            ACT_CYCLE_VIDEO => self.cycle_video_mode(pool),
            ACT_VBE_DEMO => {
                self.vid.render_vbe_showcase(self.time_s, 640, 480);
                self.view = HyperViewMode::VbeDemo;
            }
            ACT_3DFX_DEMO => {
                self.cfg.apply_era_preset(CpuEra::Pentium3);
                self.plan = solve_dos_resources_sat(&self.cfg);
                self.vid.render_3dfx_voodoo_scene(pool, self.time_s, &self.cfg, 640, 480);
                self.view = HyperViewMode::Glide3dfxDemo;
            }
            ACT_JOYPAD_SETUP => {
                self.view = if self.view == HyperViewMode::JoypadSetup {
                    HyperViewMode::Prompt
                } else {
                    HyperViewMode::JoypadSetup
                };
            }
            ACT_FULLSCREEN => {
                self.pending_fullscreen_set = Some(!self.fullscreen_active);
            }
            ACT_ZPT_STUDIO => {
                let _ = self.launch_zpt_studio_gui();
            }
            ACT_SHOW_CFG => self.view = HyperViewMode::ConfigOverlay,
            ACT_SHOW_HELP => self.view = HyperViewMode::HelpOverlay,
            ACT_PROMPT_VIEW => self.view = HyperViewMode::Prompt,
            _ => {}
        }
    }

    pub fn on_char(&mut self, ch: char, pool: &ParallelPool) {
        match ch {
            '\r' | '\n' => {
                let line = std::mem::take(&mut self.input_line);
                if !line.trim().is_empty() {
                    self.history.push(line.clone());
                }
                self.hist_pos = None;
                self.scroll_back = 0;
                let _ = self.exec_command(&line, Some(pool));
            }
            '\u{0008}' => {
                self.input_line.pop();
            }
            c if c.is_ascii() && !c.is_control() => {
                if self.input_line.len() < 96 {
                    self.input_line.push(c);
                }
            }
            _ => {}
        }
    }

    pub fn on_wheel(&mut self, delta: i32) {
        if delta > 0 {
            self.scroll_back = (self.scroll_back + 3).min(self.lines.len().saturating_sub(1));
        } else {
            self.scroll_back = self.scroll_back.saturating_sub(3);
        }
    }

    fn render_joypad_overlay(&mut self, body_y0: i32, body_y1: i32) {
        fill_rect_rgba(&mut self.rgba, GUI_W, GUI_H, 12, body_y0, (GUI_W as i32) - 12, body_y1, [12, 18, 30, 255], false);
        stroke_rect_rgba(&mut self.rgba, GUI_W, GUI_H, 12, body_y0, (GUI_W as i32) - 12, body_y1, 1, [60, 100, 160, 255], false);

        fill_rect_rgba(&mut self.rgba, GUI_W, GUI_H, 24, body_y0 + 10, (GUI_W as i32) - 24, body_y0 + 78, [18, 28, 46, 255], false);
        draw_text_rgba(&mut self.rgba, GUI_W, GUI_H, 34, body_y0 + 18, 1, "JOYPAD -> DOS KEYBOARD LIVE AUTO-MAPPER & SETUP", [140, 224, 255, 255], true, true, false);
        let dev_line = format!(
            "DEVICE: {} [{}] | PADS={} | AUTO-MAP={} | PRESET={} | DZ={:.2}",
            self.joy.device_name,
            self.joy.backend,
            self.joy.pad_count,
            if self.cfg.joypad_auto_map { "ON" } else { "OFF" },
            self.cfg.joypad_preset.to_ascii_uppercase(),
            self.cfg.joypad_deadzone
        );
        let dev_shown: String = dev_line.chars().take(142).collect();
        draw_text_rgba(&mut self.rgba, GUI_W, GUI_H, 34, body_y0 + 38, 1, &dev_shown, [210, 232, 255, 255], true, true, false);
        let hint_col = if self.joy.setup.awaiting_key || self.joy.setup.learn_mode {
            [255, 232, 100, 255]
        } else {
            [168, 228, 188, 255]
        };
        let hint_shown: String = self.joy.setup.status_hint.chars().take(142).collect();
        draw_text_rgba(&mut self.rgba, GUI_W, GUI_H, 34, body_y0 + 56, 1, &hint_shown, hint_col, true, true, false);

        let btn_y0 = body_y0 + 86;
        let btn_y1 = body_y0 + 114;
        let auto_lbl = if self.cfg.joypad_auto_map { "AUTO-MAP: ON" } else { "AUTO-MAP: OFF" };
        let btns = [
            (24, 108, "ARCADE", self.cfg.joypad_preset == "arcade"),
            (116, 182, "FPS", self.cfg.joypad_preset == "fps"),
            (190, 286, "PLATFORM", self.cfg.joypad_preset == "platformer"),
            (294, 360, "RPG", self.cfg.joypad_preset == "rpg"),
            (376, 514, auto_lbl, self.cfg.joypad_auto_map),
            (524, 632, "LEARN PAD", self.joy.setup.learn_mode),
            (642, 740, "SAVE CFG", false),
            (750, 890, "FULLSCR (F11)", self.fullscreen_active),
        ];
        for (x0, x1, lbl, on) in btns {
            let bg = if on { [44, 108, 178, 255] } else { [28, 42, 68, 255] };
            fill_rect_rgba(&mut self.rgba, GUI_W, GUI_H, x0, btn_y0, x1, btn_y1, bg, false);
            stroke_rect_rgba(&mut self.rgba, GUI_W, GUI_H, x0, btn_y0, x1, btn_y1, 1, [92, 148, 218, 255], false);
            draw_text_rgba(&mut self.rgba, GUI_W, GUI_H, x0 + 8, btn_y0 + 9, 1, lbl, [238, 245, 255, 255], true, true, false);
        }

        let table_y0 = body_y0 + 128;
        let row_h = 50;
        for (i, inp) in JoyInput::ALL.iter().enumerate() {
            let col = i / 7;
            let row = i % 7;
            let x0 = if col == 0 { 24 } else { 488 };
            let x1 = if col == 0 { 468 } else { 932 };
            let y0 = table_y0 + (row as i32) * row_h;
            let y1 = y0 + row_h - 6;
            let pressed = (self.joy.cur_mask & (1u16 << i)) != 0;
            let selected = self.joy.setup.selected_slot == i;
            let bg = if pressed {
                [30, 102, 62, 255]
            } else if selected && self.joy.setup.awaiting_key {
                [98, 78, 24, 255]
            } else if selected {
                [32, 54, 88, 255]
            } else {
                [20, 30, 48, 255]
            };
            let border = if pressed {
                [96, 245, 145, 255]
            } else if selected {
                [255, 224, 96, 255]
            } else {
                [54, 82, 124, 255]
            };
            fill_rect_rgba(&mut self.rgba, GUI_W, GUI_H, x0, y0, x1, y1, bg, false);
            stroke_rect_rgba(&mut self.rgba, GUI_W, GUI_H, x0, y0, x1, y1, 1, border, false);
            let left_lbl = if pressed {
                format!("{} [LIVE]", inp.label())
            } else {
                inp.label().to_string()
            };
            draw_text_rgba(&mut self.rgba, GUI_W, GUI_H, x0 + 12, y0 + 15, 1, &left_lbl, [218, 232, 255, 255], true, true, false);
            let key_str = if selected && self.joy.setup.awaiting_key {
                "[ PRESS KEY... ]".to_string()
            } else {
                format!("[ {} ]", self.cfg.joypad_map[i])
            };
            draw_text_rgba(&mut self.rgba, GUI_W, GUI_H, x1 - 122, y0 + 15, 1, &key_str, [255, 232, 128, 255], true, true, false);
        }

        draw_text_rgba(
            &mut self.rgba,
            GUI_W,
            GUI_H,
            28,
            body_y1 - 24,
            1,
            "Click any row + press key to rebind | Plug XInput/WinMM controller to auto-map live | F11 = Fullscreen",
            [148, 198, 240, 255],
            true,
            true,
            false,
        );
    }

    pub fn render_dos_desktop(&mut self, pool: &ParallelPool, dt_s: f32) -> &[u8] {
        self.time_s += dt_s;
        if self.view == HyperViewMode::Glide3dfxDemo && dt_s > 0.0 {
            self.vid.render_3dfx_voodoo_scene(pool, self.time_s, &self.cfg, 640, 480);
        } else if self.view == HyperViewMode::VbeDemo && dt_s > 0.0 {
            self.vid.render_vbe_showcase(self.time_s, 640, 480);
        }

        let hide_chrome = self.fullscreen_active
            && self.cfg.fullscreen_hide_chrome
            && matches!(
                self.view,
                HyperViewMode::Graphics | HyperViewMode::VbeDemo | HyperViewMode::Glide3dfxDemo
            );

        fill_rect_rgba(&mut self.rgba, GUI_W, GUI_H, 0, 0, GUI_W as i32, GUI_H as i32, [10, 14, 24, 255], false);
        if hide_chrome {
            let vw = GUI_W;
            let vh = GUI_H;
            let mut tmp = vec![0u8; vw * vh * 4];
            self.vid.present_source_rgb_pooled(vw, vh, &mut tmp, &self.cfg, Some(pool));
            self.rgba.copy_from_slice(&tmp);
            return &self.rgba;
        }

        // Toolbar background + buttons
        fill_rect_rgba(&mut self.rgba, GUI_W, GUI_H, 0, 0, GUI_W as i32, TOOLBAR_H, [20, 28, 46, 255], false);
        for b in &TOP_BUTTONS {
            let active = (b.action == ACT_VBE_DEMO && self.view == HyperViewMode::VbeDemo)
                || (b.action == ACT_3DFX_DEMO && self.view == HyperViewMode::Glide3dfxDemo)
                || (b.action == ACT_JOYPAD_SETUP && self.view == HyperViewMode::JoypadSetup)
                || (b.action == ACT_FULLSCREEN && self.fullscreen_active)
                || (b.action == ACT_SHOW_CFG && self.view == HyperViewMode::ConfigOverlay)
                || (b.action == ACT_SHOW_HELP && self.view == HyperViewMode::HelpOverlay)
                || (b.action == ACT_PROMPT_VIEW && self.view == HyperViewMode::Prompt);
            let bg = if active { [42, 92, 168, 255] } else { [30, 42, 68, 255] };
            fill_rect_rgba(&mut self.rgba, GUI_W, GUI_H, b.x0, b.y0, b.x1, b.y1, bg, false);
            stroke_rect_rgba(&mut self.rgba, GUI_W, GUI_H, b.x0, b.y0, b.x1, b.y1, 1, [82, 128, 198, 255], false);
            draw_text_rgba(&mut self.rgba, GUI_W, GUI_H, b.x0 + 7, b.y0 + 8, 1, b.label, [232, 240, 255, 255], true, true, false);
        }
        let badge = format!("PAD:{}", if self.joy.connected { "ON" } else { "--" });
        let badge_col = if self.joy.connected { [120, 255, 165, 255] } else { [150, 170, 200, 255] };
        draw_text_rgba(&mut self.rgba, GUI_W, GUI_H, 890, 13, 1, &badge, badge_col, true, true, false);

        let body_y0 = TOOLBAR_H + 6;
        let body_y1 = (GUI_H as i32) - STATUS_H - 6;
        let body_h = (body_y1 - body_y0) as usize;
        match self.view {
            HyperViewMode::Prompt => {
                fill_rect_rgba(&mut self.rgba, GUI_W, GUI_H, 12, body_y0, (GUI_W as i32) - 12, body_y1, [8, 10, 14, 255], false);
                stroke_rect_rgba(&mut self.rgba, GUI_W, GUI_H, 12, body_y0, (GUI_W as i32) - 12, body_y1, 1, [48, 72, 112, 255], false);
                let max_vis = (body_h / 18).saturating_sub(2);
                let end = self.lines.len().saturating_sub(self.scroll_back);
                let start = end.saturating_sub(max_vis);
                for (i, line) in self.lines[start..end].iter().enumerate() {
                    let y = body_y0 + 10 + (i as i32) * 18;
                    let shown: String = line.chars().take(76).collect();
                    draw_text_rgba(&mut self.rgba, GUI_W, GUI_H, 22, y, 2, &shown, [186, 228, 196, 255], false, false, false);
                }
                let py = body_y0 + 10 + (end.saturating_sub(start) as i32) * 18;
                let pline = format!("{}{}_", self.prompt_prefix(), self.input_line);
                let pshown: String = pline.chars().take(76).collect();
                draw_text_rgba(&mut self.rgba, GUI_W, GUI_H, 22, py, 2, &pshown, [255, 232, 120, 255], false, false, false);
            }
            HyperViewMode::Graphics | HyperViewMode::VbeDemo | HyperViewMode::Glide3dfxDemo => {
                let vw = 768usize;
                let vh = 540usize;
                let mut tmp = vec![0u8; vw * vh * 4];
                self.vid.present_source_rgb_pooled(vw, vh, &mut tmp, &self.cfg, Some(pool));
                let ox = (GUI_W - vw) / 2;
                let oy = (TOOLBAR_H as usize) + (body_h.saturating_sub(vh)) / 2 + 6;
                for row in 0..vh {
                    let dst_off = ((oy + row) * GUI_W + ox) * 4;
                    let src_off = row * vw * 4;
                    self.rgba[dst_off..dst_off + vw * 4].copy_from_slice(&tmp[src_off..src_off + vw * 4]);
                }
                if self.view == HyperViewMode::Glide3dfxDemo {
                    let banner = format!(
                        "PENTIUM III 3DFX VOODOO2 ({}MB) | {} TRIS | {} TILES | {:.2}MS",
                        self.cfg.tdfx_vram_mb,
                        self.vid.voodoo.stats.tris,
                        self.vid.voodoo.stats.active_tiles,
                        self.vid.voodoo.stats.render_ms
                    );
                    draw_text_rgba(&mut self.rgba, GUI_W, GUI_H, (ox as i32) + 12, (oy as i32) + 12, 1, &banner, [120, 255, 210, 255], true, true, true);
                }
            }
            HyperViewMode::ConfigOverlay => {
                fill_rect_rgba(&mut self.rgba, GUI_W, GUI_H, 12, body_y0, (GUI_W as i32) - 12, body_y1, [12, 18, 30, 255], false);
                let cfg_txt = self.cfg.to_ini_string();
                for (i, l) in cfg_txt.lines().take(29).enumerate() {
                    let shown: String = l.chars().take(76).collect();
                    draw_text_rgba(&mut self.rgba, GUI_W, GUI_H, 24, body_y0 + 12 + (i as i32) * 18, 2, &shown, [196, 224, 255, 255], false, true, false);
                }
            }
            HyperViewMode::HelpOverlay => {
                fill_rect_rgba(&mut self.rgba, GUI_W, GUI_H, 12, body_y0, (GUI_W as i32) - 12, body_y1, [12, 18, 30, 255], false);
                let help_lines = [
                    "HYPERDOS 4.10+ FULL MS-DOS & BEAST GAMING QUICK REFERENCE",
                    "---------------------------------------------------------------------",
                    "MOUNT C C:\\MyDosGames   | UNMOUNT C  | IMGMOUNT E cd.iso -t iso",
                    "ZPTMOUNT D pack.zpt     | ZPTPACK <dir> <out.zpt> (CoW saves)",
                    "BEAST [SETUP|STATUS|AUTO|SHELL]   Protected-mode DOOM/DOS4GW Engine",
                    "COMPAT [LIST|AUTO|doom|quake|duke3d|blood|keen|tomb3dfx]",
                    "DIR[/W/B/S] MD RD DEL COPY XCOPY REN MOVE ATTRIB TREE FIND SORT FC",
                    "SET PATH DATE TIME VER SETVER LOADFIX CHKDSK VOL LABEL KEYB MIXER",
                    "CPU 8086..pentium3 | VIDEO cga|ega|vga|vesa_vbe|3dfx_voodoo | F11",
                    "CRT [STATUS|PRESET|GAMUT|VIBRANCE|HALATION|COMPOSITE|DEMO cga..3dfx]",
                    "CONFIG SET <section.key> <val> / SAVE | PDFGUIDE | GAMES | CLS",
                ];
                for (i, l) in help_lines.iter().enumerate() {
                    draw_text_rgba(&mut self.rgba, GUI_W, GUI_H, 28, body_y0 + 18 + (i as i32) * 24, 2, l, [220, 236, 255, 255], false, true, false);
                }
            }
            HyperViewMode::JoypadSetup => self.render_joypad_overlay(body_y0, body_y1),
        }

        // Bottom status bar
        let sy0 = (GUI_H as i32) - STATUS_H;
        fill_rect_rgba(&mut self.rgba, GUI_W, GUI_H, 0, sy0, GUI_W as i32, GUI_H as i32, [18, 26, 42, 255], false);
        let pad_tag = if self.joy.connected {
            format!("ON({})", self.cfg.joypad_preset)
        } else if self.cfg.joypad_auto_map {
            format!("WAIT({})", self.cfg.joypad_preset)
        } else {
            "OFF".to_string()
        };
        let beast_rdy = if find_beast_runtime(&self.cfg).is_some() { "RDY" } else { "AUTO" };
        let st = format!(
            "CPU:{} | VID:{} | BEAST:{} | FS:{} | PAD:{} | DOS:{} | DRV:{}",
            self.cfg.cpu_profile.features().name,
            self.cfg.machine,
            beast_rdy,
            if self.fullscreen_active { "ON" } else { "OFF" },
            pad_tag,
            self.cfg.dos_version,
            self.vfs.mounts.keys().map(|c| format!("{}:", c)).collect::<Vec<_>>().join(" ")
        );
        draw_text_rgba(&mut self.rgba, GUI_W, GUI_H, 12, sy0 + 7, 1, &st, [156, 224, 255, 255], true, true, false);
        &self.rgba
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hyperdos_machine_commands_mount_zpt_cpu_eras_and_3dfx() {
        let dir = std::env::temp_dir().join(format!("stackc_hdos_gui_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let game_dir = dir.join("mygame");
        let _ = std::fs::create_dir_all(&game_dir);
        std::fs::write(game_dir.join("RUNME.COM"), crate::dos_cpu::build_hello_com()).unwrap();

        let pool = ParallelPool::new(Some(2));
        let mut mach = HyperDosMachine::new(Some(dir.join("hyperdos4.cfg")));
        assert!(mach.exec_command("VER", Some(&pool)).contains("HyperDOS Version 4.10"));
        assert!(mach.exec_command("CPU 8086", Some(&pool)).contains("8086"));
        assert!(mach.exec_command("CPU pentium3", Some(&pool)).contains("pentium3"));
        assert!(mach.exec_command(&format!("MOUNT C {}", game_dir.display()), Some(&pool)).contains("Drive C:"));
        assert!(mach.exec_command("RUNME", Some(&pool)).contains("HyperDOS 4.10 INT 21h OK!"));

        let zpt_p = dir.join("pack.zpt");
        assert!(mach.exec_command(&format!("ZPTPACK {} {}", game_dir.display(), zpt_p.display()), Some(&pool)).contains("Packed 1 files"));
        assert!(mach.exec_command(&format!("ZPTMOUNT D {}", zpt_p.display()), Some(&pool)).contains("Drive D:"));
        assert!(mach.exec_command("3DFX", Some(&pool)).contains("3dfx Voodoo2"));
        assert!(mach.exec_command("JOYPAD PRESET fps", Some(&pool)).contains("fps"));
        assert!(mach.exec_command("JOYPAD BIND btn_a SPACE", Some(&pool)).contains("SPACE"));
        mach.exec_command("JOYPAD", Some(&pool));
        assert_eq!(mach.view, HyperViewMode::JoypadSetup);
        mach.on_canvas_click(60, 180, &pool);
        assert!(mach.joy.setup.awaiting_key);
        assert!(mach.on_key_event(0x4A, true, &pool)); // 'J'
        assert_eq!(mach.cfg.joypad_map[0], "J");
        let _ = mach.exec_command("FULLSCREEN on", Some(&pool));
        assert_eq!(mach.pending_fullscreen_set, Some(true));
        let px = mach.render_dos_desktop(&pool, 0.016);
        assert_eq!(px.len(), GUI_W * GUI_H * 4);
        let (ax, ay, aw, ah) = compute_viewport_rect(1920, 1080, GUI_W, GUI_H, "aspect");
        assert!(ax > 0 && ay == 0 && aw < 1920 && ah == 1080);

        // Verify BEAST commands & DOOM DOS/4GW routing (never throws CPU Fault: unsupported opcode!)
        assert!(mach.exec_command("BEAST STATUS", Some(&pool)).contains("Beast Engine:"));
        assert!(mach.exec_command("BEAST NATIVE", Some(&pool)).contains("engine.backend = native"));
        assert!(mach.exec_command("BEAST AUTO", Some(&pool)).contains("engine.backend = auto"));
        let mut fake_doom = vec![0u8; 256];
        fake_doom[0] = b'M'; fake_doom[1] = b'Z';
        fake_doom[0x3C] = 0x80; fake_doom[0x80] = b'L'; fake_doom[0x81] = b'E';
        fake_doom[0xA0..0xA7].copy_from_slice(b"DOS/4GW");
        std::fs::write(game_dir.join("DOOM.EXE"), &fake_doom).unwrap();
        let mut cfg_nodl = mach.cfg.clone();
        cfg_nodl.engine_auto_download = false;
        mach.cfg = cfg_nodl;
        let doom_out = mach.exec_command("DOOM", Some(&pool));
        assert!(!doom_out.contains("CPU Fault"), "DOOM should route to Beast Engine: {}", doom_out);

        // Verify MS-DOS shell commands, %VAR% expansion, redirection, and full .BAT scripting
        mach.exec_command("C:", Some(&pool));
        assert!(mach.exec_command("MD BATTEST", Some(&pool)).contains("Created"));
        std::fs::write(
            game_dir.join("TEST.BAT"),
            "@ECHO OFF\r\nSET MYTAG=DOOMOK\r\nIF EXIST RUNME.COM GOTO HIT\r\nECHO MISSED\r\nGOTO END\r\n:HIT\r\nECHO %MYTAG% > C:\\BATTEST\\OUT.TXT\r\n:END\r\n",
        ).unwrap();
        let _ = mach.exec_command("TEST.BAT", Some(&pool));
        assert!(String::from_utf8_lossy(&mach.vfs.read_file("C:\\BATTEST\\OUT.TXT").expect("redir out")).contains("DOOMOK"));
        assert!(mach.exec_command("COMPAT LIST", Some(&pool)).contains("doom"));

        // Verify quoted CD, subfolder GAMES discovery, and 1-word direct launching
        let sub_game = game_dir.join("battle chess");
        let _ = std::fs::create_dir_all(&sub_game);
        std::fs::write(sub_game.join("CHESS.COM"), crate::dos_cpu::build_hello_com()).unwrap();
        mach.exec_command("CD C:\\", Some(&pool));
        assert!(mach.exec_command("GAMES", Some(&pool)).contains("battlechess"));
        assert!(mach.exec_command("CD \"battle chess\"", Some(&pool)).contains("C:\\battle chess"));
        mach.exec_command("CD C:\\", Some(&pool));
        let chess_out = mach.exec_command("CHESS", Some(&pool));
        assert!(chess_out.contains("INT 21h OK!"), "1-word subfolder launch failed: {}", chess_out);
        mach.remember_mount_dir('C', &game_dir);
        assert!(mach.cfg.autoexec.iter().any(|l| l.starts_with("MOUNT C ")));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
