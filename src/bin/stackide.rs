//! Native Win32 Rust Desktop IDE executable (`stackide.exe`).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#![allow(non_snake_case)]

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::ptr::{null, null_mut};

use stackc::codegen::{emit_c11, emit_rust, emit_sc_ir, emit_wgsl};
use stackc::ide_win32::*;
use stackc::lexer::tokenize;
use stackc::optimizer::optimize_program;
use stackc::parser::parse_source;
use stackc::telemetry::{format_diagnostics, CompileReport, DiagFormat, Diagnostic};
use stackc::tokens::{infer_preset_type, is_tmp_var, TokenKind};
use stackc::verifier::verify_program;
use stackc::vm::{run_program, RunResult};

// Dark Theme Palette
const C_BG: COLORREF = rgb(15, 23, 42);
const C_PANEL: COLORREF = rgb(30, 41, 59);
const C_PANEL2: COLORREF = rgb(22, 32, 50);
const C_EDITOR: COLORREF = rgb(9, 15, 29);
const C_GUTTER: COLORREF = rgb(17, 24, 39);
const C_BORDER: COLORREF = rgb(51, 65, 85);
const C_FG: COLORREF = rgb(226, 232, 240);
const C_MUTED: COLORREF = rgb(148, 163, 184);
const C_ACCENT: COLORREF = rgb(56, 189, 248);
const C_OK: COLORREF = rgb(16, 185, 129);
const C_WARN: COLORREF = rgb(245, 158, 11);
const C_ERR: COLORREF = rgb(239, 68, 68);
const C_PURPLE: COLORREF = rgb(139, 92, 246);

const ID_COMBO_EX: usize = 101;
const ID_COMBO_FMT: usize = 102;
const ID_EDITOR: usize = 103;
const ID_OUTPUT: usize = 104;
const ID_CODEGEN: usize = 105;
const TIMER_HIGHLIGHT: usize = 1;

#[derive(Clone)]
enum HitAction {
    Open,
    Save,
    Check,
    Run,
    BuildExe,
    EmitIr,
    EmitC,
    EmitRs,
    EmitWgsl,
    CopyAiPack,
    SelectTab(usize),
    ToggleComp(String, String),
    ApplyComponents,
}

#[derive(Clone)]
struct HitRect {
    rect: RECT,
    action: HitAction,
}

struct IdeState {
    hwnd_main: HWND,
    hwnd_combo_ex: HWND,
    hwnd_combo_fmt: HWND,
    hwnd_editor: HWND,
    hwnd_output: HWND,
    hwnd_codegen: HWND,
    #[allow(dead_code)]
    font_ui: HFONT,
    font_ui_bold: HFONT,
    font_mono: HFONT,
    font_small: HFONT,
    examples_dir: PathBuf,
    example_files: Vec<PathBuf>,
    current_file: Option<PathBuf>,
    diag_fmt: DiagFormat,
    active_tab: usize, // 0=Output, 1=@components, 2=DAG, 3=Codegen, 4=Framebuffer
    last_report: Option<CompileReport>,
    last_run: Option<RunResult>,
    comp_picks: BTreeMap<(String, String), bool>,
    hits: Vec<HitRect>,
    is_richedit: bool,
    suppress_change: bool,
    width: i32,
    height: i32,
}

fn find_examples_dir() -> PathBuf {
    let mut cands = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(d) = exe.parent() {
            cands.push(d.join("examples"));
            if let Some(p1) = d.parent() {
                cands.push(p1.join("examples"));
                if let Some(p2) = p1.parent() {
                    cands.push(p2.join("examples"));
                }
            }
        }
    }
    cands.push(PathBuf::from("examples"));
    cands.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples"));
    for c in cands {
        if c.join("01_preset_types_and_stack.sc").exists() {
            return c;
        }
    }
    PathBuf::from("examples")
}

impl IdeState {
    unsafe fn load_file(&mut self, path: &Path) {
        if let Ok(text) = fs::read_to_string(path) {
            self.current_file = Some(path.to_path_buf());
            self.suppress_change = true;
            set_window_text(self.hwnd_editor, &text);
            self.suppress_change = false;
            self.highlight_editor();
            let title = to_wide(&format!("stackC Native Rust IDE — {}", path.file_name().and_then(|s| s.to_str()).unwrap_or("")));
            SendMessageW(self.hwnd_main, WM_SETTEXT, 0, title.as_ptr() as LPARAM);
            InvalidateRect(self.hwnd_main, null(), 0);
        }
    }

    unsafe fn highlight_editor(&mut self) {
        if !self.is_richedit {
            return;
        }
        self.suppress_change = true;
        SendMessageW(self.hwnd_editor, EM_SETEVENTMASK, 0, 0);
        SendMessageW(self.hwnd_editor, WM_SETREDRAW, 0, 0);
        let src = get_window_text(self.hwnd_editor);
        // Save selection & scroll position
        let mut sel_start: u32 = 0;
        let mut sel_end: u32 = 0;
        SendMessageW(
            self.hwnd_editor,
            0x00B0, // EM_GETSEL
            &mut sel_start as *mut u32 as WPARAM,
            &mut sel_end as *mut u32 as LPARAM,
        );
        let mut scroll_pt = POINT::default();
        SendMessageW(self.hwnd_editor, EM_GETSCROLLPOS, 0, &mut scroll_pt as *mut POINT as LPARAM);

        // Reset all to default color
        let mut cf = CHARFORMAT2W::default();
        cf.cbSize = std::mem::size_of::<CHARFORMAT2W>() as u32;
        cf.dwMask = CFM_COLOR | CFM_BOLD;
        cf.crTextColor = C_FG;
        cf.dwEffects = 0;
        SendMessageW(self.hwnd_editor, EM_SETCHARFORMAT, SCF_ALL, &cf as *const _ as LPARAM);

        // Build line start offsets in RichEdit UTF-16 character coordinates (strip trailing `\r`).
        let lines: Vec<&str> = src.split('\n').map(|s| s.strip_suffix('\r').unwrap_or(s)).collect();
        let mut line_starts = Vec::with_capacity(lines.len() + 1);
        let mut acc = 0isize;
        for ln in &lines {
            line_starts.push(acc);
            acc += ln.encode_utf16().count() as isize + 1;
        }

        // Color comments first by scanning lines
        for (idx, ln) in lines.iter().enumerate() {
            if let Some(pos) = ln.find("//") {
                let start = line_starts[idx] + ln[..pos].encode_utf16().count() as isize;
                let end = line_starts[idx] + ln.encode_utf16().count() as isize;
                let mut cfc = CHARFORMAT2W::default();
                cfc.cbSize = std::mem::size_of::<CHARFORMAT2W>() as u32;
                cfc.dwMask = CFM_COLOR;
                cfc.crTextColor = rgb(100, 116, 139);
                SendMessageW(self.hwnd_editor, EM_SETSEL, start as WPARAM, end);
                SendMessageW(self.hwnd_editor, EM_SETCHARFORMAT, SCF_SELECTION, &cfc as *const _ as LPARAM);
            }
        }

        if let Ok(toks) = tokenize(&src) {
            for t in toks {
                let color_bold = match t.kind {
                    TokenKind::Kw => Some((rgb(125, 211, 252), true)),
                    TokenKind::Directive => Some((rgb(192, 132, 252), true)),
                    TokenKind::Str => Some((rgb(252, 165, 165), false)),
                    TokenKind::Int | TokenKind::Float | TokenKind::Size => Some((rgb(244, 114, 182), false)),
                    TokenKind::Ident if is_tmp_var(&t.value) => Some((rgb(251, 191, 36), true)),
                    TokenKind::Ident if infer_preset_type(&t.value).is_some() => Some((rgb(52, 211, 153), false)),
                    _ => None,
                };
                if let Some((col, bold)) = color_bold {
                    if t.line >= 1 && t.line <= line_starts.len() {
                        let extra = if t.kind == TokenKind::Str { 2 } else { 0 };
                        let s = line_starts[t.line - 1] + (t.col.saturating_sub(1)) as isize;
                        let e = s + t.value.chars().count() as isize + extra;
                        let mut cft = CHARFORMAT2W::default();
                        cft.cbSize = std::mem::size_of::<CHARFORMAT2W>() as u32;
                        cft.dwMask = CFM_COLOR | CFM_BOLD;
                        cft.crTextColor = col;
                        cft.dwEffects = if bold { CFE_BOLD } else { 0 };
                        SendMessageW(self.hwnd_editor, EM_SETSEL, s as WPARAM, e);
                        SendMessageW(self.hwnd_editor, EM_SETCHARFORMAT, SCF_SELECTION, &cft as *const _ as LPARAM);
                    }
                }
            }
        }

        SendMessageW(self.hwnd_editor, EM_SETSEL, sel_start as WPARAM, sel_end as LPARAM);
        SendMessageW(self.hwnd_editor, EM_SETSCROLLPOS, 0, &scroll_pt as *const POINT as LPARAM);
        SendMessageW(self.hwnd_editor, EM_SETEVENTMASK, 0, ENM_CHANGE | ENM_SCROLL);
        SendMessageW(self.hwnd_editor, WM_SETREDRAW, 1, 0);
        InvalidateRect(self.hwnd_editor, null(), 0);
        self.suppress_change = false;
    }

    unsafe fn compile_current(&self) -> (Option<stackc::ast::Program>, CompileReport, String) {
        let src = get_window_text(self.hwnd_editor);
        let src_dir = self
            .current_file
            .as_ref()
            .and_then(|p| p.parent())
            .unwrap_or(&self.examples_dir);
        match parse_source(&src) {
            Ok(prog) => {
                let mut rep = verify_program(&prog, Some(src_dir));
                if rep.ok {
                    let (opt_prog, opt_stats) = optimize_program(&prog);
                    rep.apply_opt_stats(&opt_stats);
                    (Some(opt_prog), rep, src)
                } else {
                    (Some(prog), rep, src)
                }
            }
            Err(e) => {
                let rep = CompileReport {
                    ok: false,
                    diagnostics: vec![Diagnostic {
                        lvl: "err".into(),
                        code: "E_SYNTAX".into(),
                        ln: e.line,
                        sym: format!("col:{}", e.col),
                        msg: e.message,
                        need: None,
                        cap: None,
                        fix: Some("fix_syntax".into()),
                    }],
                    mem_peak: 0,
                    mem_cap: 65536,
                    cache_peak: 0,
                    cache_cap: 8192,
                    call_peak: 0,
                    call_cap: 4096,
                    icache_b: 0,
                    saved_icache_b: 0,
                    saved_call_b: 0,
                    pruned_fns: 0,
                    loaded_fns: 0,
                    par_lanes: 0,
                    locks: 0,
                    pipe_util: 1.0,
                    gpu_kernels: 0,
                    simd_ops: 0,
                    fma_ops: 0,
                    warp_eff: 1.0,
                    opt_folded: 0,
                    opt_fma_fused: 0,
                    opt_strength_red: 0,
                    opt_dce_stmts: 0,
                    bottleneck: "syntax".into(),
                    component_resolution: None,
                    par_graphs: Vec::new(),
                    mem_slots: Vec::new(),
                    cache_slots: Vec::new(),
                    stacks: Vec::new(),
                    files: 1,
                    gc_stacks: 0,
                    gc_auto_reclaims: 0,
                    gc_saved_bytes: 0,
                    stack_gc_modes: Default::default(),
                    call_mode: "compact".into(),
                    var_stack_saved_b: 0,
                    opt_inlined: 0,
                    opt_tco: 0,
                    opt_switches: 0,
                };
                (None, rep, src)
            }
        }
    }

    fn sync_comp_picks(&mut self, rep: &CompileReport) {
        self.comp_picks.clear();
        if let Some(ref res) = rep.component_resolution {
            for alias in &res.module_order {
                if let Some(m) = res.modules.get(alias) {
                    for cname in &m.all_components {
                        self.comp_picks
                            .insert((alias.clone(), cname.clone()), m.picked.contains(cname));
                    }
                }
            }
        }
    }

    unsafe fn action_check(&mut self) {
        let (_, rep, src) = self.compile_current();
        self.sync_comp_picks(&rep);
        let text = format_diagnostics(&rep, self.diag_fmt, &src);
        set_window_text(self.hwnd_output, &text);
        self.last_report = Some(rep);
        InvalidateRect(self.hwnd_main, null(), 0);
    }

    unsafe fn action_run(&mut self) {
        let (prog_opt, rep, src) = self.compile_current();
        self.sync_comp_picks(&rep);
        let diag_text = format_diagnostics(&rep, self.diag_fmt, &src);
        if !rep.ok || prog_opt.is_none() {
            set_window_text(self.hwnd_output, &format!("--- COMPILE FAILED ---\n{}", diag_text));
            self.last_report = Some(rep);
            self.set_tab(0);
            InvalidateRect(self.hwnd_main, null(), 0);
            return;
        }
        let Some(prog) = prog_opt else {
            return;
        };
        let res = run_program(&prog, &rep);
        let tot_pipe = res.cache_hits + res.cache_misses;
        let hit_pct = if tot_pipe > 0 {
            100.0 * res.cache_hits as f64 / tot_pipe as f64
        } else {
            100.0
        };
        let out_msg = format!(
            "=== PROGRAM OUTPUT ===\n{}\n\n=== RUNTIME PROFILE ===\ntime={:.2}ms  rt_mem={}B  rt_cache={}B  rt_call={}B  cache_hit={:.1}%  clears={}  region_wipes={}  par_lanes={}\n\n=== TELEMETRY ===\n{}",
            if res.stdout.is_empty() { "(no stdout)" } else { &res.stdout },
            res.elapsed_ms,
            res.mem_peak,
            res.cache_peak,
            res.call_peak,
            hit_pct,
            res.clear_events,
            res.region_wipes,
            res.par_lanes_executed,
            diag_text
        );
        set_window_text(self.hwnd_output, &out_msg);
        self.last_report = Some(rep);
        self.last_run = Some(res);
        self.set_tab(0);
        InvalidateRect(self.hwnd_main, null(), 0);
    }

    unsafe fn action_emit(&mut self, kind: &str) {
        let (prog_opt, rep, src) = self.compile_current();
        let code = if let Some(prog) = prog_opt.filter(|_| rep.ok) {
            match kind {
                "ir" => emit_sc_ir(&prog, &rep),
                "c" => emit_c11(&prog, &rep),
                "wgsl" => emit_wgsl(&prog, &rep),
                _ => emit_rust(&prog, &rep),
            }
        } else {
            format_diagnostics(&rep, DiagFormat::Jsonl, &src)
        };
        set_window_text(self.hwnd_codegen, &code);
        self.last_report = Some(rep);
        self.set_tab(3);
        InvalidateRect(self.hwnd_main, null(), 0);
    }

    unsafe fn action_build_exe(&mut self) {
        let (prog_opt, rep, src) = self.compile_current();
        let Some(prog) = prog_opt.filter(|_| rep.ok) else {
            set_window_text(self.hwnd_output, &format_diagnostics(&rep, DiagFormat::Jsonl, &src));
            self.last_report = Some(rep);
            self.set_tab(0);
            return;
        };
        let out_exe = self
            .current_file
            .as_ref()
            .map(|p| p.with_extension("exe"))
            .unwrap_or_else(|| PathBuf::from("stackc_out.exe"));
        let tmp_rs = env::temp_dir().join(format!("stackide_build_{}.rs", std::process::id()));
        if let Err(e) = fs::write(&tmp_rs, emit_rust(&prog, &rep)) {
            set_window_text(self.hwnd_output, &format!("=== BUILD FAILED ===\nwrite {}: {}", tmp_rs.display(), e));
            self.last_report = Some(rep);
            self.set_tab(0);
            InvalidateRect(self.hwnd_main, null(), 0);
            return;
        }
        let mut cmd = Command::new("rustc");
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let status = cmd
            .arg("--edition=2021")
            .arg("-C")
            .arg("opt-level=3")
            .arg("-C")
            .arg("target-cpu=native")
            .arg("-C")
            .arg("lto=thin")
            .arg("-C")
            .arg("codegen-units=1")
            .arg(&tmp_rs)
            .arg("-o")
            .arg(&out_exe)
            .output();
        let _ = fs::remove_file(&tmp_rs);
        let msg = match status {
            Ok(out) if out.status.success() => format!(
                "=== NATIVE BUILD SUCCEEDED ===\nExecutable: {}\nVerified: @mem {}/{}B | @cache {}/{}B | @call {}/{}B | 0 locks",
                out_exe.display(),
                rep.mem_peak,
                rep.mem_cap,
                rep.cache_peak,
                rep.cache_cap,
                rep.call_peak,
                rep.call_cap
            ),
            Ok(out) => format!(
                "=== BUILD FAILED ===\n{}",
                String::from_utf8_lossy(&out.stderr)
            ),
            Err(e) => format!("Failed to invoke rustc: {}", e),
        };
        set_window_text(self.hwnd_output, &msg);
        self.last_report = Some(rep);
        self.set_tab(0);
        InvalidateRect(self.hwnd_main, null(), 0);
    }

    unsafe fn action_apply_components(&mut self) {
        if self.comp_picks.is_empty() {
            return;
        }
        let mut by_alias: BTreeMap<String, (Vec<String>, Vec<String>)> = BTreeMap::new();
        for ((alias, cname), &picked) in &self.comp_picks {
            let entry = by_alias.entry(alias.clone()).or_default();
            if picked {
                entry.0.push(cname.clone());
            } else {
                entry.1.push(cname.clone());
            }
        }
        let mut block = String::from("@components {\n");
        for (alias, (picks, drops)) in by_alias {
            let p_str = format!("+[{}]", picks.join(", "));
            let d_str = if drops.is_empty() {
                String::new()
            } else {
                format!(", -[{}]", drops.join(", "))
            };
            block.push_str(&format!("  {}: {}{};\n", alias, p_str, d_str));
        }
        block.push('}');

        let src = get_window_text(self.hwnd_editor);
        // Strip existing @components { ... }
        let stripped = if let Some(idx) = src.find("@components") {
            if let Some(rel_end) = src[idx..].find('}') {
                let mut end = idx + rel_end + 1;
                if src[end..].starts_with(';') {
                    end += 1;
                }
                format!("{}{}", src[..idx].trim_end(), &src[end..])
            } else {
                src
            }
        } else {
            src
        };
        let updated = format!("{}\n\n{}\n", stripped.trim_end(), block);
        self.suppress_change = true;
        set_window_text(self.hwnd_editor, &updated);
        self.suppress_change = false;
        self.highlight_editor();
        self.action_check();
    }

    unsafe fn action_copy_ai_pack(&mut self) {
        let (_, rep, _) = self.compile_current();
        let diags: Vec<String> = rep.diagnostics.iter().map(|d| d.to_json_line()).collect();
        let pack = format!(
            "{{\"telemetry\":{},\"diags\":[{}]}}",
            rep.summary_json(),
            diags.join(",")
        );
        copy_to_clipboard(self.hwnd_main, &pack);
        set_window_text(
            self.hwnd_output,
            &format!("Copied compact AI telemetry pack to clipboard:\n{}", pack),
        );
        self.last_report = Some(rep);
        self.set_tab(0);
    }

    unsafe fn action_open(&mut self) {
        let init_dir = self.examples_dir.to_string_lossy().to_string();
        if let Some(p) = open_file_dialog(self.hwnd_main, Some(&init_dir)) {
            self.load_file(Path::new(&p));
            self.action_check();
        }
    }

    unsafe fn action_save(&mut self) {
        if self.current_file.is_none() {
            if let Some(p) = save_file_dialog(self.hwnd_main) {
                self.current_file = Some(PathBuf::from(p));
            } else {
                return;
            }
        }
        if let Some(ref p) = self.current_file {
            let text = get_window_text(self.hwnd_editor);
            let msg = match fs::write(p, text) {
                Ok(()) => format!("Saved {}", p.display()),
                Err(e) => format!("Save failed {}: {}", p.display(), e),
            };
            set_window_text(self.hwnd_output, &msg);
        }
    }

    unsafe fn set_tab(&mut self, tab: usize) {
        self.active_tab = tab;
        ShowWindow(self.hwnd_output, if tab == 0 { SW_SHOW } else { SW_HIDE });
        ShowWindow(self.hwnd_codegen, if tab == 3 { SW_SHOW } else { SW_HIDE });
        InvalidateRect(self.hwnd_main, null(), 0);
    }

    unsafe fn relayout(&mut self, w: i32, h: i32) {
        self.width = w.max(920);
        self.height = h.max(600);
        let split = (self.width * 48) / 100;
        let toolbar_h = 46;

        MoveWindow(self.hwnd_combo_ex, 112, 10, 210, 240, 1);
        MoveWindow(self.hwnd_combo_fmt, self.width - 96, 10, 84, 150, 1);

        let gutter_w = 46;
        let ed_h = self.height - toolbar_h - 32;
        MoveWindow(self.hwnd_editor, gutter_w, toolbar_h + 26, split - gutter_w - 6, ed_h, 1);

        let rx = split + 6;
        let rw = self.width - rx - 10;
        let tab_y = toolbar_h + 244;
        let body_y = tab_y + 30;
        let body_h = (self.height - body_y - 10).max(120);
        MoveWindow(self.hwnd_output, rx + 2, body_y, rw - 4, body_h, 1);
        MoveWindow(self.hwnd_codegen, rx + 2, body_y, rw - 4, body_h, 1);
        InvalidateRect(self.hwnd_main, null(), 0);
    }

    unsafe fn paint(&mut self, hdc: HDC) {
        let w = self.width;
        let h = self.height;
        if w <= 0 || h <= 0 {
            return;
        }
        let mem_dc = CreateCompatibleDC(hdc);
        let bmp = CreateCompatibleBitmap(hdc, w, h);
        let old_bmp = SelectObject(mem_dc, bmp);

        self.hits.clear();
        let split = (w * 48) / 100;
        let toolbar_h = 46;

        // Background
        draw_filled_rect(mem_dc, RECT { left: 0, top: 0, right: w, bottom: h }, C_BG, None);

        // Top toolbar
        draw_filled_rect(
            mem_dc,
            RECT { left: 0, top: 0, right: w, bottom: toolbar_h },
            C_PANEL,
            Some(C_BORDER),
        );
        SelectObject(mem_dc, self.font_ui_bold);
        draw_text_line(
            mem_dc,
            "stackC IDE",
            RECT { left: 12, top: 0, right: 108, bottom: toolbar_h },
            C_ACCENT,
            DT_LEFT,
        );

        let btns: &[(&str, COLORREF, HitAction)] = &[
            ("Open", C_PANEL2, HitAction::Open),
            ("Save", C_PANEL2, HitAction::Save),
            ("Check F5", rgb(3, 105, 161), HitAction::Check),
            ("Run F6", rgb(4, 120, 87), HitAction::Run),
            ("Build .exe", rgb(180, 83, 9), HitAction::BuildExe),
            ("SC-IR", C_PANEL2, HitAction::EmitIr),
            ("C11", C_PANEL2, HitAction::EmitC),
            ("Rust", C_PANEL2, HitAction::EmitRs),
            ("WGSL", rgb(91, 33, 182), HitAction::EmitWgsl),
            ("Copy AI", C_PURPLE, HitAction::CopyAiPack),
        ];
        let mut bx = 332;
        SelectObject(mem_dc, self.font_ui_bold);
        for (lbl, col, act) in btns {
            let bw = if lbl.len() >= 8 { 72 } else if lbl.len() >= 6 { 62 } else { 46 };
            if bx + bw > w - 160 {
                break;
            }
            let r = RECT { left: bx, top: 9, right: bx + bw, bottom: 37 };
            draw_filled_rect(mem_dc, r, *col, Some(C_BORDER));
            draw_text_line(mem_dc, lbl, r, rgb(255, 255, 255), DT_CENTER);
            self.hits.push(HitRect { rect: r, action: act.clone() });
            bx += bw + 5;
        }
        SelectObject(mem_dc, self.font_small);
        draw_text_line(
            mem_dc,
            "Diag:",
            RECT { left: w - 140, top: 0, right: w - 100, bottom: toolbar_h },
            C_MUTED,
            DT_RIGHT,
        );

        // Left header bar & line-number gutter
        let fname = self
            .current_file
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("untitled.sc");
        draw_filled_rect(
            mem_dc,
            RECT { left: 0, top: toolbar_h, right: split - 6, bottom: toolbar_h + 26 },
            C_PANEL2,
            Some(C_BORDER),
        );
        SelectObject(mem_dc, self.font_small);
        draw_text_line(
            mem_dc,
            &format!("Editor: {}", fname),
            RECT { left: 10, top: toolbar_h, right: split - 10, bottom: toolbar_h + 26 },
            C_MUTED,
            DT_LEFT,
        );
        draw_filled_rect(
            mem_dc,
            RECT { left: 0, top: toolbar_h + 26, right: 46, bottom: h - 6 },
            C_GUTTER,
            Some(C_BORDER),
        );
        let first_vis = (SendMessageW(self.hwnd_editor, EM_GETFIRSTVISIBLELINE, 0, 0) as usize).max(0);
        let mut gy = toolbar_h + 28;
        let line_h = 16;
        let mut ln = first_vis + 1;
        SelectObject(mem_dc, self.font_mono);
        while gy + line_h < h - 8 {
            draw_text_line(
                mem_dc,
                &ln.to_string(),
                RECT { left: 2, top: gy, right: 42, bottom: gy + line_h },
                C_MUTED,
                DT_RIGHT,
            );
            ln += 1;
            gy += line_h;
        }

        // Right Hardware Dashboard
        let rx = split + 6;
        let rw = w - rx - 10;
        let dash_rect = RECT { left: rx, top: toolbar_h + 6, right: rx + rw, bottom: toolbar_h + 124 };
        draw_filled_rect(mem_dc, dash_rect, C_PANEL, Some(C_BORDER));
        SelectObject(mem_dc, self.font_ui_bold);
        draw_text_line(
            mem_dc,
            "Dual-Stack & Lower @cache Telemetry",
            RECT { left: rx + 10, top: toolbar_h + 10, right: rx + rw - 150, bottom: toolbar_h + 30 },
            C_ACCENT,
            DT_LEFT,
        );

        let (ok, mem_p, mem_c, cache_p, cache_c, call_p, call_c, icache_b, pruned, par_lanes, locks, pipe_u, gpu_k, simd_o, fma_o, warp_e) =
            if let Some(ref rep) = self.last_report {
                (
                    rep.ok,
                    rep.mem_peak,
                    rep.mem_cap,
                    rep.cache_peak,
                    rep.cache_cap,
                    rep.call_peak,
                    rep.call_cap,
                    rep.icache_b,
                    rep.pruned_fns,
                    rep.par_lanes,
                    rep.locks,
                    rep.pipe_util,
                    rep.gpu_kernels,
                    rep.simd_ops,
                    rep.fma_ops,
                    rep.warp_eff,
                )
            } else {
                (true, 0, 65536, 0, 8192, 0, 4096, 0, 0, 0, 0, 1.0, 0, 0, 0, 1.0)
            };

        let badge_r = RECT { left: rx + rw - 146, top: toolbar_h + 10, right: rx + rw - 8, bottom: toolbar_h + 30 };
        draw_filled_rect(mem_dc, badge_r, if ok { rgb(6, 95, 70) } else { rgb(153, 27, 27) }, None);
        SelectObject(mem_dc, self.font_small);
        draw_text_line(
            mem_dc,
            if ok { "VERIFIED • 0 LOCKS" } else { "COMPILE ERROR" },
            badge_r,
            rgb(255, 255, 255),
            DT_CENTER,
        );

        let bars = [
            ("@mem (Stack 1)", mem_p, mem_c, C_ACCENT),
            ("@cache (Window)", cache_p, cache_c, C_OK),
            ("@call (Stack 2)", call_p, call_c, rgb(167, 139, 250)),
        ];
        let mut by = toolbar_h + 34;
        for (lbl, used, cap, base_col) in bars {
            SelectObject(mem_dc, self.font_small);
            draw_text_line(mem_dc, lbl, RECT { left: rx + 10, top: by, right: rx + 126, bottom: by + 18 }, C_FG, DT_LEFT);
            let bx0 = rx + 130;
            let bx1 = rx + rw - 115;
            let bar_rect = RECT { left: bx0, top: by + 3, right: bx1, bottom: by + 15 };
            draw_filled_rect(mem_dc, bar_rect, C_EDITOR, Some(C_BORDER));
            let ratio = (used as f64 / (cap.max(1) as f64)).min(1.0);
            let fill_col = if used > cap { C_ERR } else if ratio > 0.85 { C_WARN } else { base_col };
            let fill_w = ((bx1 - bx0) as f64 * ratio) as i32;
            if fill_w > 0 {
                draw_filled_rect(mem_dc, RECT { left: bx0, top: by + 3, right: bx0 + fill_w, bottom: by + 15 }, fill_col, None);
            }
            draw_text_line(
                mem_dc,
                &format!("{}/{}B", used, cap),
                RECT { left: bx1 + 6, top: by, right: rx + rw - 8, bottom: by + 18 },
                C_FG,
                DT_RIGHT,
            );
            by += 22;
        }
        draw_text_line(
            mem_dc,
            &format!(
                "I-Cache: {}B (-{} fns) | Par:{} | Locks:{} | Pipe:{:.2} | GPU:{} SIMD:{} FMA:{} Warp:{:.2}",
                icache_b, pruned, par_lanes, locks, pipe_u, gpu_k, simd_o, fma_o, warp_e
            ),
            RECT { left: rx + 10, top: toolbar_h + 102, right: rx + rw - 10, bottom: toolbar_h + 120 },
            C_MUTED,
            DT_LEFT,
        );

        // Memory Map Card
        let map_rect = RECT { left: rx, top: toolbar_h + 130, right: rx + rw, bottom: toolbar_h + 238 };
        draw_filled_rect(mem_dc, map_rect, C_PANEL, Some(C_BORDER));
        SelectObject(mem_dc, self.font_small);
        draw_text_line(mem_dc, "Upper @mem:", RECT { left: rx + 10, top: toolbar_h + 138, right: rx + 96, bottom: toolbar_h + 178 }, C_ACCENT, DT_LEFT);
        draw_text_line(mem_dc, "Lower @cache:", RECT { left: rx + 10, top: toolbar_h + 188, right: rx + 96, bottom: toolbar_h + 228 }, C_OK, DT_LEFT);

        if let Some(ref rep) = self.last_report {
            let mut mx = rx + 100;
            for slot in rep.mem_slots.iter().take(7) {
                let sw = (54 + (slot.bytes / 64) as i32).clamp(58, 108);
                if mx + sw > rx + rw - 10 {
                    break;
                }
                let sr = RECT { left: mx, top: toolbar_h + 138, right: mx + sw, bottom: toolbar_h + 178 };
                draw_filled_rect(mem_dc, sr, if slot.in_cache { rgb(30, 58, 95) } else { C_PANEL2 }, Some(C_ACCENT));
                draw_text_line(mem_dc, &slot.name, RECT { left: mx + 2, top: toolbar_h + 140, right: mx + sw - 2, bottom: toolbar_h + 158 }, C_FG, DT_CENTER);
                draw_text_line(mem_dc, &format!("{}B", slot.bytes), RECT { left: mx + 2, top: toolbar_h + 158, right: mx + sw - 2, bottom: toolbar_h + 175 }, C_MUTED, DT_CENTER);
                mx += sw + 6;
            }
            let mut cx = rx + 100;
            for cs in rep.cache_slots.iter().take(7) {
                let sw = (66 + (cs.bytes / 64) as i32).clamp(68, 120);
                if cx + sw > rx + rw - 10 {
                    break;
                }
                let sr = RECT { left: cx, top: toolbar_h + 188, right: cx + sw, bottom: toolbar_h + 228 };
                draw_filled_rect(mem_dc, sr, rgb(6, 78, 59), Some(C_OK));
                draw_text_line(mem_dc, &cs.name, RECT { left: cx + 2, top: toolbar_h + 190, right: cx + sw - 2, bottom: toolbar_h + 208 }, rgb(236, 253, 245), DT_CENTER);
                draw_text_line(mem_dc, &format!("s{} {}B", cs.slot.unwrap_or(0), cs.bytes), RECT { left: cx + 2, top: toolbar_h + 208, right: cx + sw - 2, bottom: toolbar_h + 225 }, rgb(110, 231, 183), DT_CENTER);
                cx += sw + 6;
            }
            if rep.cache_slots.is_empty() {
                draw_text_line(mem_dc, "(no pinned @cache window slots at peak)", RECT { left: rx + 100, top: toolbar_h + 195, right: rx + rw - 10, bottom: toolbar_h + 220 }, C_MUTED, DT_LEFT);
            }
        }

        // 5-Tab Bar
        let tab_y = toolbar_h + 244;
        let tab_titles = ["Output & Telemetry", "@components Picker", "Parallel DAG", "IR / C11 / RS / WGSL", "Framebuffer"];
        let mut tx = rx;
        let tw = (rw - 16) / 5;
        SelectObject(mem_dc, self.font_ui_bold);
        for (idx, title) in tab_titles.iter().enumerate() {
            let tr = RECT { left: tx, top: tab_y, right: tx + tw, bottom: tab_y + 26 };
            let active = self.active_tab == idx;
            draw_filled_rect(mem_dc, tr, if active { C_PANEL } else { C_PANEL2 }, Some(if active { C_ACCENT } else { C_BORDER }));
            draw_text_line(mem_dc, title, tr, if active { C_ACCENT } else { C_MUTED }, DT_CENTER);
            self.hits.push(HitRect { rect: tr, action: HitAction::SelectTab(idx) });
            tx += tw + 4;
        }

        // Custom-painted Tab Bodies (1 = @components Picker, 2 = DAG, 4 = Framebuffer)
        let body_rect = RECT { left: rx, top: tab_y + 28, right: rx + rw, bottom: h - 10 };
        draw_filled_rect(mem_dc, body_rect, C_EDITOR, Some(C_BORDER));

        if self.active_tab == 1 {
            self.paint_components_tab(mem_dc, body_rect);
        } else if self.active_tab == 2 {
            self.paint_dag_tab(mem_dc, body_rect);
        } else if self.active_tab == 4 {
            self.paint_framebuffer_tab(mem_dc, body_rect);
        }

        BitBlt(hdc, 0, 0, w, h, mem_dc, 0, 0, SRCCOPY);
        SelectObject(mem_dc, old_bmp);
        DeleteObject(bmp);
        DeleteDC(mem_dc);
    }

    unsafe fn paint_components_tab(&mut self, hdc: HDC, area: RECT) {
        SelectObject(hdc, self.font_small);
        let apply_rect = RECT {
            left: area.right - 220,
            top: area.top + 8,
            right: area.right - 10,
            bottom: area.top + 32,
        };
        draw_filled_rect(hdc, apply_rect, rgb(3, 105, 161), Some(C_ACCENT));
        draw_text_line(hdc, "Apply Bottom @components", apply_rect, rgb(255, 255, 255), DT_CENTER);
        self.hits.push(HitRect { rect: apply_rect, action: HitAction::ApplyComponents });

        let Some(ref rep) = self.last_report else {
            draw_text_line(hdc, "Run Check (F5) to inspect @components.", RECT { left: area.left + 14, top: area.top + 12, right: area.right - 230, bottom: area.top + 32 }, C_MUTED, DT_LEFT);
            return;
        };
        let Some(ref res) = rep.component_resolution else {
            return;
        };
        draw_text_line(
            hdc,
            &format!("Loaded {} fns ({}B) | Pruned {} fns (Saved {}B I-Cache, {}B @call)", res.loaded_fns, res.total_icache_b, res.pruned_fns, res.saved_icache_b, res.saved_call_b),
            RECT { left: area.left + 12, top: area.top + 10, right: area.right - 230, bottom: area.top + 30 },
            C_FG,
            DT_LEFT,
        );

        let mut y = area.top + 42;
        for alias in &res.module_order {
            if let Some(m) = res.modules.get(alias) {
                if y + 26 > area.bottom {
                    break;
                }
                let hdr = RECT { left: area.left + 10, top: y, right: area.right - 10, bottom: y + 22 };
                draw_filled_rect(hdc, hdr, C_PANEL2, None);
                draw_text_line(
                    hdc,
                    &format!("include \"{}\" as {}  [manifest: {}]  saved {}B", m.path, alias, m.manifest_placement, m.icache_saved_b),
                    hdr,
                    C_ACCENT,
                    DT_LEFT,
                );
                y += 28;
                let mut x = area.left + 14;
                for cname in &m.all_components {
                    let picked = self.comp_picks.get(&(alias.clone(), cname.clone())).copied().unwrap_or(false);
                    let pw = (cname.len() as i32 * 8 + 30).max(82);
                    if x + pw > area.right - 12 {
                        x = area.left + 14;
                        y += 28;
                    }
                    if y + 26 > area.bottom {
                        break;
                    }
                    let pr = RECT { left: x, top: y, right: x + pw, bottom: y + 22 };
                    draw_filled_rect(hdc, pr, if picked { rgb(6, 78, 59) } else { C_PANEL }, Some(if picked { C_OK } else { C_BORDER }));
                    let mark = if picked { "+" } else { "-" };
                    draw_text_line(hdc, &format!("{} {}", mark, cname), pr, if picked { rgb(236, 253, 245) } else { C_MUTED }, DT_CENTER);
                    self.hits.push(HitRect {
                        rect: pr,
                        action: HitAction::ToggleComp(alias.clone(), cname.clone()),
                    });
                    x += pw + 8;
                }
                y += 32;
            }
        }
    }

    unsafe fn paint_dag_tab(&self, hdc: HDC, area: RECT) {
        SelectObject(hdc, self.font_small);
        let Some(ref rep) = self.last_report else {
            return;
        };
        if rep.par_graphs.is_empty() {
            draw_text_line(
                hdc,
                "No par / spawn blocks in current file.",
                RECT { left: area.left + 16, top: area.top + 16, right: area.right - 16, bottom: area.top + 40 },
                C_MUTED,
                DT_LEFT,
            );
            return;
        }
        let mut y = area.top + 12;
        for pg in &rep.par_graphs {
            if y + 40 > area.bottom {
                break;
            }
            let badge = if pg.race_free { "0 LOCKS PROVEN • RACE-FREE" } else { "RACE CONFLICT DETECTED" };
            draw_text_line(
                hdc,
                &format!("{} @ line {} ({} lanes) — {}", pg.kind, pg.line, pg.lanes, badge),
                RECT { left: area.left + 12, top: y, right: area.right - 12, bottom: y + 20 },
                if pg.race_free { C_OK } else { C_ERR },
                DT_LEFT,
            );
            y += 26;
            let mut lanes_map: HashMap<String, Vec<(String, String)>> = HashMap::new();
            let mut lane_order = Vec::new();
            for ed in &pg.edges {
                if !lanes_map.contains_key(&ed.lane) {
                    lane_order.push(ed.lane.clone());
                }
                lanes_map.entry(ed.lane.clone()).or_default().push((ed.mode.clone(), ed.sym.clone()));
            }
            for lane in lane_order {
                if y + 36 > area.bottom {
                    break;
                }
                let lr = RECT { left: area.left + 18, top: y, right: area.left + 180, bottom: y + 30 };
                draw_filled_rect(hdc, lr, C_PANEL, Some(C_ACCENT));
                draw_text_line(hdc, &lane, lr, C_FG, DT_CENTER);
                let mut ex = area.left + 194;
                if let Some(edges) = lanes_map.get(&lane) {
                    for (mode, sym) in edges {
                        if ex + 110 > area.right - 10 {
                            break;
                        }
                        let ecol = match mode.as_str() {
                            "in" => C_ACCENT,
                            "out" | "inout" => C_OK,
                            _ => C_WARN,
                        };
                        let er = RECT { left: ex, top: y + 2, right: ex + 112, bottom: y + 28 };
                        draw_filled_rect(hdc, er, C_PANEL2, Some(ecol));
                        draw_text_line(hdc, &format!("{}: {}", mode, sym), er, ecol, DT_CENTER);
                        ex += 120;
                    }
                }
                y += 38;
            }
            y += 10;
        }
    }

    unsafe fn paint_framebuffer_tab(&self, hdc: HDC, area: RECT) {
        SelectObject(hdc, self.font_small);
        let Some(ref res) = self.last_run else {
            draw_text_line(
                hdc,
                "Press Run (F6) on a 2D/3D graphics program (08_gfx2d / 09_gfx3d / 10_gfx3d) to preview framebuffer.",
                RECT { left: area.left + 16, top: area.top + 16, right: area.right - 16, bottom: area.top + 42 },
                C_MUTED,
                DT_LEFT,
            );
            return;
        };
        let Some((iw, ih, ref px)) = res.last_framebuffer else {
            draw_text_line(
                hdc,
                "Last run produced no g_* img framebuffer. Try 08_gfx2d_sdf_canvas.sc or 09_gfx3d_raymarch_pbr.sc.",
                RECT { left: area.left + 16, top: area.top + 16, right: area.right - 16, bottom: area.top + 42 },
                C_MUTED,
                DT_LEFT,
            );
            return;
        };
        draw_text_line(
            hdc,
            &format!("Live g_* Framebuffer Preview: {}x{} RGBA  (render time {:.2} ms, 0 locks)", iw, ih, res.elapsed_ms),
            RECT { left: area.left + 12, top: area.top + 6, right: area.right - 12, bottom: area.top + 26 },
            C_OK,
            DT_LEFT,
        );
        let avail_w = (area.right - area.left - 24).max(32) as f64;
        let avail_h = (area.bottom - area.top - 40).max(32) as f64;
        let scale = (avail_w / (iw.max(1) as f64)).min(avail_h / (ih.max(1) as f64));
        let dw = ((iw as f64) * scale).round() as i32;
        let dh = ((ih as f64) * scale).round() as i32;
        let dx = area.left + 12 + ((avail_w as i32 - dw) / 2);
        let dy = area.top + 32 + ((avail_h as i32 - dh) / 2);
        let dest = RECT { left: dx, top: dy, right: dx + dw, bottom: dy + dh };
        draw_filled_rect(hdc, RECT { left: dx - 1, top: dy - 1, right: dx + dw + 1, bottom: dy + dh + 1 }, C_PANEL, Some(C_ACCENT));
        draw_rgba_framebuffer(hdc, dest, iw, ih, px);
    }
}

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut IdeState;
    match msg {
        WM_ERASEBKGND => 1,
        WM_SIZE => {
            if !ptr.is_null() {
                let w = (lparam & 0xFFFF) as i32;
                let h = ((lparam >> 16) & 0xFFFF) as i32;
                (*ptr).relayout(w, h);
            }
            0
        }
        WM_PAINT => {
            let mut ps: PAINTSTRUCT = std::mem::zeroed();
            let hdc = BeginPaint(hwnd, &mut ps);
            if !ptr.is_null() {
                (*ptr).paint(hdc);
            }
            EndPaint(hwnd, &ps);
            0
        }
        WM_TIMER => {
            if !ptr.is_null() && wparam == TIMER_HIGHLIGHT {
                KillTimer(hwnd, TIMER_HIGHLIGHT);
                (*ptr).highlight_editor();
                InvalidateRect(hwnd, null(), 0);
            }
            0
        }
        WM_LBUTTONDOWN => {
            if !ptr.is_null() {
                let x = (lparam & 0xFFFF) as i16 as i32;
                let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
                let hits = (*ptr).hits.clone();
                for h in hits {
                    if x >= h.rect.left && x <= h.rect.right && y >= h.rect.top && y <= h.rect.bottom {
                        match h.action {
                            HitAction::Open => (*ptr).action_open(),
                            HitAction::Save => (*ptr).action_save(),
                            HitAction::Check => (*ptr).action_check(),
                            HitAction::Run => (*ptr).action_run(),
                            HitAction::BuildExe => (*ptr).action_build_exe(),
                            HitAction::EmitIr => (*ptr).action_emit("ir"),
                            HitAction::EmitC => (*ptr).action_emit("c"),
                            HitAction::EmitRs => (*ptr).action_emit("rs"),
                            HitAction::EmitWgsl => (*ptr).action_emit("wgsl"),
                            HitAction::CopyAiPack => (*ptr).action_copy_ai_pack(),
                            HitAction::SelectTab(t) => (*ptr).set_tab(t),
                            HitAction::ToggleComp(alias, cname) => {
                                let cur = (*ptr).comp_picks.get(&(alias.clone(), cname.clone())).copied().unwrap_or(false);
                                (*ptr).comp_picks.insert((alias, cname), !cur);
                                InvalidateRect(hwnd, null(), 0);
                            }
                            HitAction::ApplyComponents => (*ptr).action_apply_components(),
                        }
                        break;
                    }
                }
            }
            0
        }
        WM_COMMAND => {
            if !ptr.is_null() {
                let id = wparam & 0xFFFF;
                let code = ((wparam >> 16) & 0xFFFF) as u16;
                if id == ID_EDITOR && code == EN_CHANGE && !(*ptr).suppress_change {
                    SetTimer(hwnd, TIMER_HIGHLIGHT, 180, null());
                } else if id == ID_EDITOR && code == EN_VSCROLL {
                    InvalidateRect(hwnd, null(), 0);
                } else if id == ID_COMBO_EX && code == CBN_SELCHANGE {
                    let sel = SendMessageW((*ptr).hwnd_combo_ex, CB_GETCURSEL, 0, 0) as usize;
                    let state_ref = &mut *ptr;
                    if let Some(p) = state_ref.example_files.get(sel).cloned() {
                        state_ref.load_file(&p);
                        state_ref.action_check();
                    }
                } else if id == ID_COMBO_FMT && code == CBN_SELCHANGE {
                    let sel = SendMessageW((*ptr).hwnd_combo_fmt, CB_GETCURSEL, 0, 0);
                    (*ptr).diag_fmt = match sel {
                        1 => DiagFormat::Line,
                        2 => DiagFormat::Human,
                        _ => DiagFormat::Jsonl,
                    };
                    (*ptr).action_check();
                }
            }
            0
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        0x0082 => { // WM_NCDESTROY
            let p = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut IdeState;
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            if !p.is_null() {
                let boxed = Box::from_raw(p);
                for f in [boxed.font_ui, boxed.font_ui_bold, boxed.font_mono, boxed.font_small] {
                    if !f.is_null() {
                        DeleteObject(f as *mut std::ffi::c_void);
                    }
                }
            }
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

unsafe fn create_ide(initial_file: Option<&Path>, smoke_test: bool) -> Result<*mut IdeState, String> {
    SetProcessDPIAware();
    let hinst = GetModuleHandleW(null());
    static RICHEDIT_DLL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let rich_dll = *RICHEDIT_DLL.get_or_init(|| {
        // SAFETY: Loads system RichEdit DLL once for the process lifetime.
        load_system_dll_w("msftedit.dll") as usize
    });
    let is_richedit = rich_dll != 0;
    let edit_cls = to_wide(if is_richedit { "RICHEDIT50W" } else { "EDIT" });
    let combo_cls = to_wide("COMBOBOX");
    let cls_name = to_wide("StackCNativeIDEWindow");

    let wc = WNDCLASSEXW {
        cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
        style: CS_HREDRAW | CS_VREDRAW,
        lpfnWndProc: wnd_proc,
        cbClsExtra: 0,
        cbWndExtra: 0,
        hInstance: hinst,
        hIcon: null_mut(),
        hCursor: LoadCursorW(null_mut(), IDC_ARROW),
        hbrBackground: null_mut(),
        lpszMenuName: null(),
        lpszClassName: cls_name.as_ptr(),
        hIconSm: null_mut(),
    };
    if RegisterClassExW(&wc) == 0 {
        return Err("RegisterClassExW failed".into());
    }

    let title = to_wide("stackC Native Rust IDE & Dual-Stack Analyzer (v1.0)");
    let hwnd = CreateWindowExW(
        0,
        cls_name.as_ptr(),
        title.as_ptr(),
        WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN | WS_CLIPSIBLINGS,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        1360,
        850,
        null_mut(),
        null_mut(),
        hinst,
        null_mut(),
    );
    if hwnd.is_null() {
        return Err("CreateWindowExW failed".into());
    }

    let hwnd_combo_ex = CreateWindowExW(
        0,
        combo_cls.as_ptr(),
        null(),
        WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST | WS_VSCROLL,
        112,
        10,
        210,
        240,
        hwnd,
        ID_COMBO_EX as HMENU,
        hinst,
        null_mut(),
    );
    let hwnd_combo_fmt = CreateWindowExW(
        0,
        combo_cls.as_ptr(),
        null(),
        WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST,
        1250,
        10,
        84,
        150,
        hwnd,
        ID_COMBO_FMT as HMENU,
        hinst,
        null_mut(),
    );

    let ed_style = WS_CHILD | WS_VISIBLE | WS_VSCROLL | WS_HSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_AUTOHSCROLL | ES_WANTRETURN | WS_TABSTOP;
    let hwnd_editor = CreateWindowExW(0, edit_cls.as_ptr(), null(), ed_style, 46, 72, 600, 740, hwnd, ID_EDITOR as HMENU, hinst, null_mut());
    let ro_style = ed_style | ES_READONLY;
    let hwnd_output = CreateWindowExW(0, edit_cls.as_ptr(), null(), ro_style, 660, 320, 680, 500, hwnd, ID_OUTPUT as HMENU, hinst, null_mut());
    let hwnd_codegen = CreateWindowExW(0, edit_cls.as_ptr(), null(), ro_style & !WS_VISIBLE, 660, 320, 680, 500, hwnd, ID_CODEGEN as HMENU, hinst, null_mut());

    let font_ui = create_font("Segoe UI", 14, false);
    let font_ui_bold = create_font("Segoe UI", 14, true);
    let font_mono = create_font("Consolas", 14, false);
    let font_small = create_font("Segoe UI", 13, false);

    for &h in &[hwnd_combo_ex, hwnd_combo_fmt] {
        SendMessageW(h, WM_SETFONT, font_ui as WPARAM, 1);
    }
    for &h in &[hwnd_editor, hwnd_output, hwnd_codegen] {
        SendMessageW(h, WM_SETFONT, font_mono as WPARAM, 1);
        if is_richedit {
            SendMessageW(h, EM_SETBKGNDCOLOR, 0, C_EDITOR as LPARAM);
            SendMessageW(h, EM_EXLIMITTEXT, 0, 0x7FFF_FFFF as LPARAM);
            let mut cf = CHARFORMAT2W::default();
            cf.cbSize = std::mem::size_of::<CHARFORMAT2W>() as u32;
            cf.dwMask = CFM_COLOR;
            cf.crTextColor = C_FG;
            SendMessageW(h, EM_SETCHARFORMAT, SCF_ALL, &cf as *const _ as LPARAM);
            SendMessageW(h, EM_SETEVENTMASK, 0, ENM_CHANGE | ENM_SCROLL);
        }
    }

    let examples_dir = find_examples_dir();
    let mut example_files = Vec::new();
    if let Ok(entries) = fs::read_dir(&examples_dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("sc") {
                example_files.push(p);
            }
        }
    }
    example_files.sort();
    for p in &example_files {
        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
            let w = to_wide(name);
            SendMessageW(hwnd_combo_ex, CB_ADDSTRING, 0, w.as_ptr() as LPARAM);
        }
    }
    if !example_files.is_empty() {
        SendMessageW(hwnd_combo_ex, CB_SETCURSEL, example_files.len() - 1, 0);
    }

    for lbl in &["jsonl", "line", "human"] {
        let w = to_wide(lbl);
        SendMessageW(hwnd_combo_fmt, CB_ADDSTRING, 0, w.as_ptr() as LPARAM);
    }
    SendMessageW(hwnd_combo_fmt, CB_SETCURSEL, 0, 0);

    let state = Box::new(IdeState {
        hwnd_main: hwnd,
        hwnd_combo_ex,
        hwnd_combo_fmt,
        hwnd_editor,
        hwnd_output,
        hwnd_codegen,
        font_ui,
        font_ui_bold,
        font_mono,
        font_small,
        examples_dir: examples_dir.clone(),
        example_files: example_files.clone(),
        current_file: None,
        diag_fmt: DiagFormat::Jsonl,
        active_tab: 0,
        last_report: None,
        last_run: None,
        comp_picks: BTreeMap::new(),
        hits: Vec::new(),
        is_richedit,
        suppress_change: false,
        width: 1360,
        height: 850,
    });

    let hwnd_main = hwnd;
    let raw_ptr = Box::into_raw(state);
    SetWindowLongPtrW(hwnd_main, GWLP_USERDATA, raw_ptr as isize);

    let mut rc = RECT::default();
    GetClientRect(hwnd_main, &mut rc);
    (*raw_ptr).relayout(rc.right - rc.left, rc.bottom - rc.top);

    let default_target = initial_file
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| examples_dir.join("07_tiled_dsp_benchmark.sc"));
    if default_target.exists() {
        (*raw_ptr).load_file(&default_target);
        (*raw_ptr).action_check();
        (*raw_ptr).action_run();
    }

    if !smoke_test {
        ShowWindow(hwnd_main, SW_SHOW);
        UpdateWindow(hwnd_main);
    }

    Ok(raw_ptr)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let smoke = args.iter().any(|a| a == "--smoke-test");
    if smoke {
        unsafe { AttachConsole(ATTACH_PARENT_PROCESS); }
    }
    let init_file = args.iter().find(|a| !a.starts_with('-')).map(PathBuf::from);

    unsafe {
        let state_ptr = match create_ide(init_file.as_deref(), smoke) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("IDE init error: {}", e);
                return ExitCode::from(1);
            }
        };
        struct SmokeDestroyGuard(*mut std::ffi::c_void);
        impl Drop for SmokeDestroyGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe { DestroyWindow(self.0); }
                }
            }
        }
        let hwnd_main = (*state_ptr).hwnd_main;

        if smoke {
            let _guard = SmokeDestroyGuard(hwnd_main);
            (*state_ptr).action_check();
            if !(*state_ptr).last_report.as_ref().map(|r| r.ok).unwrap_or(false) {
                eprintln!("IDE smoke check failed");
                return ExitCode::from(1);
            }
            (*state_ptr).action_run();
            if !(*state_ptr).last_run.as_ref().map(|r| r.ok).unwrap_or(false) {
                eprintln!("IDE smoke run failed");
                return ExitCode::from(1);
            }
            (*state_ptr).action_emit("ir");
            let ir = get_window_text((*state_ptr).hwnd_codegen);
            if !ir.contains("PIPE_STREAM") {
                eprintln!("IDE smoke IR missing PIPE_STREAM");
                return ExitCode::from(1);
            }
            (*state_ptr).action_emit("c");
            if !get_window_text((*state_ptr).hwnd_codegen).contains("g_sc_mem_stack") {
                eprintln!("IDE smoke C11 missing g_sc_mem_stack");
                return ExitCode::from(1);
            }
            (*state_ptr).action_emit("rs");
            if !get_window_text((*state_ptr).hwnd_codegen).contains("std::thread::scope") {
                eprintln!("IDE smoke Rust missing std::thread::scope");
                return ExitCode::from(1);
            }
            let gfx_ex = (*state_ptr).examples_dir.join("09_gfx3d_raymarch_pbr.sc");
            if gfx_ex.exists() {
                (*state_ptr).load_file(&gfx_ex);
                (*state_ptr).action_check();
                if !(*state_ptr).last_report.as_ref().map(|r| r.ok).unwrap_or(false) {
                    eprintln!("IDE smoke check failed on 09_gfx3d_raymarch_pbr.sc");
                    return ExitCode::from(1);
                }
                (*state_ptr).action_run();
                if (*state_ptr).last_run.as_ref().and_then(|r| r.last_framebuffer.as_ref()).is_none() {
                    eprintln!("IDE smoke run missing framebuffer on 09_gfx3d_raymarch_pbr.sc");
                    return ExitCode::from(1);
                }
                (*state_ptr).action_emit("wgsl");
                if !get_window_text((*state_ptr).hwnd_codegen).contains("@compute") {
                    eprintln!("IDE smoke WGSL missing @compute");
                    return ExitCode::from(1);
                }
                (*state_ptr).set_tab(4);
                let hdc_fb = CreateCompatibleDC(null_mut());
                (*state_ptr).paint(hdc_fb);
                DeleteDC(hdc_fb);
            }
            (*state_ptr).set_tab(1);
            let hdc_smoke = CreateCompatibleDC(null_mut());
            (*state_ptr).paint(hdc_smoke);
            DeleteDC(hdc_smoke);
            (*state_ptr).set_tab(2);
            let hdc_smoke2 = CreateCompatibleDC(null_mut());
            (*state_ptr).paint(hdc_smoke2);
            DeleteDC(hdc_smoke2);
            println!("IDE SMOKE TEST OK");
            let _ = std::io::Write::flush(&mut std::io::stdout());
            return ExitCode::SUCCESS;
        }

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
            if msg.message == WM_KEYDOWN {
                let p = GetWindowLongPtrW(hwnd_main, GWLP_USERDATA) as *mut IdeState;
                if !p.is_null() {
                    if msg.wParam == VK_F5 {
                        (*p).action_check();
                        continue;
                    } else if msg.wParam == VK_F6 {
                        (*p).action_run();
                        continue;
                    } else if msg.wParam == 'S' as usize && (GetKeyState(VK_CONTROL) as u16 & 0x8000) != 0 {
                        (*p).action_save();
                        continue;
                    }
                }
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    ExitCode::SUCCESS
}
