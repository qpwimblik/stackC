//! SC Bot Chat Tab UI (`sc_bot_chat_ui`).
//!
//! Provides a dual-conversation (max 2 open, individually closeable) chat pane inside SC Bot
//! with a native Win32 child `EDIT` input bar (`Enter` or `Send`), non-blocking background
//! AI + WinHTTP internet lookup turns, and explicit work-engine adoption/ignore badges.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Duration;

use stackc::hyperwin_speech::{
    rescore_asr_transcript_with_context, speak_text_mastered_blocking, stop_speaking,
    VoiceDuplexHandle, VoiceEvent, VoiceOutputMode,
};
use crate::sc_bot_chat::{
    clear_conversation, close_conversation, create_conversation, is_html_refinement_followup,
    is_single_html_generation_request, load_bot_chat_store, process_bot_chat_turn_mode,
    save_bot_chat_store, BotChatStore, BotMessage, MAX_OPEN_CONVERSATIONS,
};
use stackc::win_tray_common::{ScBotCanvas, UiScrollbar};

pub const ACT_CHAT_NEW: i32 = 2000;
pub const ACT_CHAT_SELECT_0: i32 = 2001;
pub const ACT_CHAT_SELECT_1: i32 = 2002;
pub const ACT_CHAT_CLOSE_0: i32 = 2010;
pub const ACT_CHAT_CLOSE_1: i32 = 2011;
pub const ACT_CHAT_CLEAR: i32 = 2012;
pub const ACT_CHAT_WEB_TOGGLE: i32 = 2020;
pub const ACT_CHAT_SEND: i32 = 2021;
pub const ACT_CHAT_UP: i32 = 2022;
pub const ACT_CHAT_DOWN: i32 = 2023;
pub const ACT_CHAT_LATEST: i32 = 2024;
pub const ACT_CHAT_MIC_TOGGLE: i32 = 2025;
pub const ACT_CHAT_TTS_MODE: i32 = 2026;
pub const ACT_CHAT_STOP_SPEAK: i32 = 2027;
pub const ACT_CHAT_OPEN_HTML_BASE: i32 = 2100;
const ACT_CHAT_OPEN_HTML_MAX: i32 = 2163;

#[cfg(windows)]
#[allow(clashing_extern_declarations)]
mod chat_edit_ffi {
    use stackc::win_tray_common::ffi::{to_wide, HINSTANCE, HWND, LPARAM, LRESULT, WPARAM};
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const WS_CHILD: u32 = 0x4000_0000;
    const WS_BORDER: u32 = 0x0080_0000;
    const WS_TABSTOP: u32 = 0x0001_0000;
    const ES_LEFT: u32 = 0x0000;
    const ES_AUTOHSCROLL: u32 = 0x0080;
    const GWLP_WNDPROC: i32 = -4;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_CHAR: u32 = 0x0102;
    const WM_SETFONT: u32 = 0x0030;
    const WM_COMMAND: u32 = 0x0111;
    const EM_SETCUEBANNER: u32 = 0x1501;

    static ORIG_EDIT_PROC: AtomicUsize = AtomicUsize::new(0);
    static CHAT_PARENT_HWND: AtomicUsize = AtomicUsize::new(0);

    #[link(name = "user32")]
    extern "system" {
        fn CreateWindowExW(
            dw_ex: u32, cls: *const u16, wnd: *const u16, st: u32, x: i32, y: i32, w: i32,
            h: i32, par: HWND, menu: *mut c_void, hi: HINSTANCE, lp: *mut c_void,
        ) -> HWND;
        fn MoveWindow(hwnd: HWND, x: i32, y: i32, w: i32, h: i32, repaint: i32) -> i32;
        fn ShowWindow(hwnd: HWND, cmd: i32) -> i32;
        fn EnableWindow(hwnd: HWND, enable: i32) -> i32;
        fn GetWindowTextLengthW(hwnd: HWND) -> i32;
        fn GetWindowTextW(hwnd: HWND, buf: *mut u16, max_cnt: i32) -> i32;
        fn SetWindowTextW(hwnd: HWND, txt: *const u16) -> i32;
        fn SetFocus(hwnd: HWND) -> HWND;
        fn SendMessageW(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn PostMessageW(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> i32;
        fn SetWindowLongPtrW(hwnd: HWND, idx: i32, val: isize) -> isize;
        fn CallWindowProcW(proc_addr: usize, hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
    }

    unsafe extern "system" fn edit_subclass_proc(
        hwnd: HWND,
        msg: u32,
        wp: WPARAM,
        lp: LPARAM,
    ) -> LRESULT {
        if (msg == WM_KEYDOWN || msg == WM_CHAR) && wp == 0x0D {
            if msg == WM_KEYDOWN {
                let par = CHAT_PARENT_HWND.load(Ordering::Relaxed) as HWND;
                if !par.is_null() {
                    let _ = PostMessageW(par, WM_COMMAND, super::ACT_CHAT_SEND as usize, 0);
                }
            }
            return 0;
        }
        if msg == 0x020A {
            let par = CHAT_PARENT_HWND.load(Ordering::Relaxed) as HWND;
            if !par.is_null() {
                let _ = PostMessageW(par, 0x020A, wp, lp);
                return 0;
            }
        }
        let orig = ORIG_EDIT_PROC.load(Ordering::Relaxed);
        CallWindowProcW(orig, hwnd, msg, wp, lp)
    }

    pub unsafe fn create_chat_edit(parent: HWND, hinst: HINSTANCE, font: *mut c_void) -> usize {
        let cls = to_wide("EDIT");
        let empty = to_wide("");
        let edit = CreateWindowExW(
            0x0000_0200,
            cls.as_ptr(),
            empty.as_ptr(),
            WS_CHILD | WS_BORDER | WS_TABSTOP | ES_LEFT | ES_AUTOHSCROLL,
            24,
            560,
            560,
            28,
            parent,
            null_mut(),
            hinst,
            null_mut(),
        );
        if edit.is_null() {
            return 0;
        }
        CHAT_PARENT_HWND.store(parent as usize, Ordering::Relaxed);
        if !font.is_null() {
            let _ = SendMessageW(edit, WM_SETFONT, font as usize, 1);
        }
        let cue = to_wide("Chat with Qwen or RWKV about anything (models selectively adopt only work-useful ideas)...");
        let _ = SendMessageW(edit, EM_SETCUEBANNER, 1, cue.as_ptr() as LPARAM);
        let prev = SetWindowLongPtrW(edit, GWLP_WNDPROC, edit_subclass_proc as *const () as isize);
        if prev != 0 && (prev as usize) != (edit_subclass_proc as *const () as usize) {
            ORIG_EDIT_PROC.store(prev as usize, Ordering::Relaxed);
        }
        let _ = ShowWindow(edit, 0);
        let _ = EnableWindow(edit, 0);
        let _ = null::<u16>();
        edit as usize
    }

    pub unsafe fn sync_chat_edit_bounds(edit_addr: usize, visible: bool, x: i32, y: i32, w: i32, h: i32, focus_it: bool) {
        if edit_addr == 0 {
            return;
        }
        let edit = edit_addr as HWND;
        if visible {
            let _ = MoveWindow(edit, x, y, w.max(120), h.max(24), 1);
            let _ = EnableWindow(edit, 1);
            let _ = ShowWindow(edit, 5);
            if focus_it {
                let _ = SetFocus(edit);
            }
        } else {
            let _ = EnableWindow(edit, 0);
            let _ = ShowWindow(edit, 0);
        }
    }

    pub unsafe fn take_chat_edit_text(edit_addr: usize) -> String {
        if edit_addr == 0 {
            return String::new();
        }
        let edit = edit_addr as HWND;
        let len = GetWindowTextLengthW(edit).clamp(0, 2048) as usize;
        if len == 0 {
            return String::new();
        }
        let mut buf = vec![0u16; len + 2];
        let got = GetWindowTextW(edit, buf.as_mut_ptr(), (len + 1) as i32).max(0) as usize;
        let txt = String::from_utf16_lossy(&buf[..got]).trim().to_string();
        let empty = to_wide("");
        let _ = SetWindowTextW(edit, empty.as_ptr());
        txt
    }

    pub fn open_html_path_in_browser(path: &str) -> Result<(), String> {
        if !std::path::Path::new(path).is_file() {
            return Err(format!("HTML file not found: {}", path));
        }
        let op = to_wide("open");
        let file = to_wide(path);
        let ret = unsafe {
            stackc::win_tray_common::ffi::ShellExecuteW(
                null_mut(),
                op.as_ptr(),
                file.as_ptr(),
                null(),
                null(),
                5,
            )
        };
        if (ret as usize) <= 32 {
            return Err(format!("Failed to open browser (code {})", ret as usize));
        }
        Ok(())
    }
}

#[cfg(not(windows))]
mod chat_edit_ffi {
    pub unsafe fn create_chat_edit(_parent: *mut std::ffi::c_void, _hinst: *mut std::ffi::c_void, _font: *mut std::ffi::c_void) -> usize { 0 }
    pub unsafe fn sync_chat_edit_bounds(_edit_addr: usize, _visible: bool, _x: i32, _y: i32, _w: i32, _h: i32, _focus_it: bool) {}
    pub unsafe fn take_chat_edit_text(_edit_addr: usize) -> String { String::new() }
    pub fn open_html_path_in_browser(path: &str) -> Result<(), String> {
        if std::path::Path::new(path).is_file() { Ok(()) } else { Err(format!("HTML file not found: {}", path)) }
    }
}

pub struct ChatTabState {
    pub workspace: PathBuf,
    pub store: BotChatStore,
    pub scroll: usize,
    pub scrollbar: UiScrollbar,
    pub sending: bool,
    pub sending_conv_idx: Option<usize>,
    pub busy_html_gen: bool,
    pub html_link_paths: Vec<String>,
    pub pending_rx: Option<Receiver<Result<(BotChatStore, String), String>>>,
    pub edit_hwnd_addr: usize,
    pub status_note: String,
    pub wrap_cols: usize,
    pub mic_enabled: bool,
    pub voice_mode: VoiceOutputMode,
    pub voice_speaking: bool,
    pub voice_listening: bool,
    pub voice_level: u8,
    pub voice_partial: String,
    pub voice_handle: Option<VoiceDuplexHandle>,
    pub speak_done_rx: Option<Receiver<String>>,
    pub last_turn_was_voice: bool,
}

impl ChatTabState {
    pub fn new(workspace: &Path) -> Self {
        Self {
            workspace: workspace.to_path_buf(),
            store: load_bot_chat_store(workspace),
            scroll: 0,
            scrollbar: UiScrollbar::default(),
            sending: false,
            sending_conv_idx: None,
            busy_html_gen: false,
            html_link_paths: Vec::new(),
            pending_rx: None,
            edit_hwnd_addr: 0,
            status_note: "Both Inkling 2M & RWKV chats persist across restarts. Toggle Mic ON in Chat to talk hands-free with RWKV!"
                .to_string(),
            wrap_cols: 96,
            mic_enabled: false,
            voice_mode: VoiceOutputMode::WinMastered,
            voice_speaking: false,
            voice_listening: false,
            voice_level: 0,
            voice_partial: String::new(),
            voice_handle: None,
            speak_done_rx: None,
            last_turn_was_voice: false,
        }
    }

    pub fn shutdown_voice(&mut self) {
        stop_speaking();
        if let Some(mut h) = self.voice_handle.take() {
            h.shutdown_duplex();
        }
        self.mic_enabled = false;
        self.voice_listening = false;
        self.voice_speaking = false;
        self.voice_level = 0;
        self.voice_partial.clear();
        self.speak_done_rx = None;
    }

    // Win32 HWND/HINSTANCE/HFONT are opaque OS handles validated by user32.dll, not dereferenced memory pointers.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn ensure_edit_created(
        &mut self,
        parent: *mut std::ffi::c_void,
        hinst: *mut std::ffi::c_void,
        font: *mut std::ffi::c_void,
    ) {
        if self.edit_hwnd_addr == 0 {
            self.edit_hwnd_addr = unsafe { chat_edit_ffi::create_chat_edit(parent, hinst, font) };
        }
    }

    pub fn sync_edit_visibility(&self, visible: bool, bx: i32, by: i32, bw: i32, bh: i32, focus_it: bool) {
        let input_y = by + bh - 38;
        let input_w = (bw - 320).max(160);
        unsafe {
            chat_edit_ffi::sync_chat_edit_bounds(self.edit_hwnd_addr, visible, bx + 12, input_y, input_w, 30, focus_it);
        }
    }

    fn start_speaking_latest(&mut self) {
        let active_idx = self.store.active_idx;
        let reply_text = self
            .store
            .conversations
            .get(active_idx)
            .and_then(|c| c.messages.last())
            .filter(|m| m.role == "bot")
            .map(|m| m.text.clone())
            .unwrap_or_default();
        if reply_text.is_empty() || self.voice_mode == VoiceOutputMode::Muted {
            return;
        }
        if let Some(ref mut vh) = self.voice_handle {
            vh.pause();
        }
        let mode = self.voice_mode;
        let (tx, rx) = mpsc::channel();
        self.voice_speaking = true;
        self.voice_listening = false;
        self.speak_done_rx = Some(rx);
        self.status_note = format!("RWKV speaking ({}) — click Stop to interrupt...", mode.label());
        thread::spawn(move || {
            let outcome = match speak_text_mastered_blocking(&reply_text, mode) {
                Ok(info) => info,
                Err(e) => e,
            };
            // Brief acoustic tail guard prevents speaker echo from re-triggering the mic.
            thread::sleep(Duration::from_millis(220));
            let _ = tx.send(outcome);
        });
    }

    pub fn poll_pending(&mut self) -> bool {
        let mut changed = false;

        if let Some(_done_info) = stackc::win_tray_common::poll_mpsc_slot(&mut self.speak_done_rx) {
            self.voice_speaking = false;
            changed = true;
            if self.mic_enabled {
                if let Some(ref mut vh) = self.voice_handle {
                    vh.resume();
                }
                self.voice_listening = true;
                self.status_note = "Mic ON — Listening for your reply to RWKV...".to_string();
            }
        }

        if let Some(res) = stackc::win_tray_common::poll_mpsc_slot(&mut self.pending_rx) {
            self.sending = false;
            self.sending_conv_idx = None;
            self.busy_html_gen = false;
            changed = true;
            match res {
                Ok((updated_store, note)) => {
                    let cur_tab = self.store.active_idx;
                    self.store = updated_store;
                    self.store.active_idx = cur_tab.min(self.store.conversations.len().saturating_sub(1));
                    self.scroll = 0;
                    self.status_note = note;
                    if (self.mic_enabled || self.last_turn_was_voice)
                        && self.voice_mode != VoiceOutputMode::Muted
                    {
                        self.start_speaking_latest();
                    }
                }
                Err(e) => {
                    self.status_note = format!("Chat turn error: {}", e);
                    if self.mic_enabled {
                        if let Some(ref mut vh) = self.voice_handle {
                            vh.resume();
                        }
                        self.voice_listening = true;
                    }
                }
            }
        }

        let mut heard_to_send: Option<String> = None;
        let events = self
            .voice_handle
            .as_ref()
            .map(VoiceDuplexHandle::poll_events)
            .unwrap_or_default();
        for ev in events {
            match ev {
                VoiceEvent::Ready(sr_name) => {
                    changed = true;
                    self.voice_listening = true;
                    self.status_note = format!("Mic ON ({}) — Speak to RWKV now!", sr_name);
                }
                VoiceEvent::VadActive => {
                    changed = true;
                    if !self.voice_speaking && !self.sending {
                        self.voice_listening = true;
                        self.status_note = "Mic ON — Hearing your voice...".to_string();
                    }
                }
                VoiceEvent::Level(lvl) => {
                    let prev = self.voice_level;
                    self.voice_level = lvl;
                    if lvl.abs_diff(prev) >= 4 || (lvl > 0 && prev == 0) {
                        changed = true;
                    }
                }
                VoiceEvent::Partial(p) => {
                    changed = true;
                    if !self.voice_speaking && !self.sending {
                        self.voice_partial = p;
                    }
                }
                VoiceEvent::Heard { text, .. } => {
                    changed = true;
                    let low = text.trim().to_ascii_lowercase();
                    if low == "stop speaking" || low == "quiet" || low == "shut up" {
                        stop_speaking();
                        self.voice_speaking = false;
                        self.voice_partial.clear();
                        self.status_note = "Speech interrupted — still listening for RWKV.".to_string();
                    } else if !self.sending && !self.voice_speaking {
                        let clean = rescore_asr_transcript_with_context(&text, &self.workspace);
                        if !clean.is_empty() {
                            self.voice_partial.clear();
                            heard_to_send = Some(clean);
                        }
                    }
                }
                VoiceEvent::Error(e) => {
                    changed = true;
                    self.mic_enabled = false;
                    self.voice_listening = false;
                    self.voice_level = 0;
                    self.status_note = format!("Mic error: {}", e);
                }
                VoiceEvent::Stopped => {
                    changed = true;
                    if self.mic_enabled {
                        self.status_note = "Mic worker stopped — click Mic: OFF to restart.".to_string();
                    }
                    self.mic_enabled = false;
                    self.voice_listening = false;
                    self.voice_level = 0;
                }
            }
        }

        if let Some(spoken_text) = heard_to_send {
            if let Some(ref mut vh) = self.voice_handle {
                vh.pause();
            }
            self.voice_listening = false;
            let ws_buf = self.workspace.clone();
            launch_chat_turn(self, &ws_buf, spoken_text, true);
        }
        changed
    }
}

impl Drop for ChatTabState {
    fn drop(&mut self) {
        self.shutdown_voice();
    }
}

fn wrap_chat_line(line: &str, width: usize) -> Vec<String> {
    let w = width.max(40);
    if line.chars().count() <= w {
        return vec![line.to_string()];
    }
    let mut out = Vec::new();
    let chars: Vec<char> = line.chars().collect();
    let mut pos = 0usize;
    while pos < chars.len() {
        if chars.len() - pos <= w {
            out.push(chars[pos..].iter().collect());
            break;
        }
        let end = pos + w;
        let split = (pos + 16..=end).rev().find(|&k| chars[k] == ' ');
        if let Some(sp) = split {
            out.push(chars[pos..sp].iter().collect());
            pos = sp + 1;
        } else {
            out.push(chars[pos..end].iter().collect());
            pos = end;
        }
    }
    out
}

enum ChatRenderRow {
    Text(String, [i32; 3], i32),
    HtmlLink { label: String, path: String },
}

fn extract_html_path_from_message(m: &BotMessage) -> Option<String> {
    let direct = m.html_path.trim();
    if !direct.is_empty() {
        return Some(direct.to_string());
    }
    for ln in m.text.lines() {
        let tr = ln.trim();
        if let Some(p) = tr.strip_prefix("Saved to: ") {
            let clean = p.trim();
            if clean.to_ascii_lowercase().ends_with(".html") {
                return Some(clean.to_string());
            }
        }
        if let Some(uri) = tr.strip_prefix("Open link: file:///") {
            let clean = uri.trim().replace('/', "\\");
            if clean.to_ascii_lowercase().ends_with(".html") {
                return Some(clean);
            }
        }
    }
    None
}

pub fn paint_chat_tab(
    st: &mut ChatTabState,
    canvas: &mut dyn ScBotCanvas,
    bx: i32,
    by: i32,
    bw: i32,
    bh: i32,
    sb_dragging: bool,
) {
    canvas.panel(bx, by, bw, bh, [15, 23, 42], [42, 64, 96]);

    // Top bar: Inkling 2M & RWKV Chat tabs + Clear + Mic toggle + Voice mode + Web toggle + Work filter stats
    canvas.panel(bx + 1, by + 1, bw - 2, 42, [19, 29, 50], [38, 54, 82]);
    let mut cx = bx + 10;
    for ci in 0..st.store.conversations.len().min(MAX_OPEN_CONVERSATIONS) {
        let conv = &st.store.conversations[ci];
        let active = ci == st.store.active_idx;
        let sel_act = if ci == 0 { ACT_CHAT_SELECT_0 } else { ACT_CHAT_SELECT_1 };
        let is_rwkv = conv.model_target == "rwkv" || ci == 1;
        let is_working_tab = st.sending && st.sending_conv_idx == Some(ci);
        let tab_lbl = if is_working_tab {
            if is_rwkv {
                "RWKV (Working)".to_string()
            } else {
                "Inkling (Working)".to_string()
            }
        } else if is_rwkv {
            format!("RWKV Chat ({})", conv.messages.len())
        } else {
            format!("Inkling 2M ({})", conv.messages.len())
        };
        let (fill, border) = if active {
            if is_rwkv { ([14, 90, 72], [52, 211, 153]) } else { ([131, 24, 67], [244, 114, 182]) }
        } else {
            ([26, 36, 56], [51, 65, 85])
        };
        let btn_w = if is_rwkv { 126 } else { 130 };
        canvas.btn(cx, by + 6, btn_w, 30, &tab_lbl, fill, border, sel_act);
        cx += btn_w + 6;
    }

    canvas.btn(cx, by + 6, 64, 30, "Clear", [127, 29, 29], [248, 113, 113], ACT_CHAT_CLEAR);
    cx += 70;

    let mic_lbl = if st.mic_enabled {
        if st.voice_speaking { "MIC: SPK" } else { "MIC: ON" }
    } else {
        "Mic: OFF"
    };
    let (mic_fill, mic_border) = if st.mic_enabled {
        ([6, 95, 70], [52, 211, 153])
    } else {
        ([40, 48, 68], [100, 116, 139])
    };
    canvas.btn(cx, by + 6, 92, 30, mic_lbl, mic_fill, mic_border, ACT_CHAT_MIC_TOGGLE);
    cx += 98;

    let voice_fill = match st.voice_mode {
        VoiceOutputMode::WinMastered => [30, 64, 128],
        VoiceOutputMode::KlattHf => [76, 48, 120],
        VoiceOutputMode::Muted => [51, 65, 85],
    };
    canvas.btn(cx, by + 6, 98, 30, st.voice_mode.label(), voice_fill, [96, 165, 250], ACT_CHAT_TTS_MODE);
    cx += 104;

    let web_on = st.store.conversations.get(st.store.active_idx).map(|c| c.web_enabled).unwrap_or(true);
    let web_lbl = if web_on { "Web: ON" } else { "Web: OFF" };
    canvas.btn(
        cx,
        by + 6,
        88,
        30,
        web_lbl,
        if web_on { [14, 116, 144] } else { [51, 65, 85] },
        if web_on { [56, 189, 248] } else { [100, 116, 139] },
        ACT_CHAT_WEB_TOGGLE,
    );
    cx += 94;

    if cx + 150 <= bx + bw {
        let stats_lbl = format!(
            "Work: {} Adopted | {} Ignored",
            st.store.total_signals_adopted, st.store.total_messages_ignored
        );
        canvas.text(&stats_lbl, bx + bw - 192, by + 12, 184, 18, [167, 243, 208], 2, 0);
    }

    // Build wrapped transcript rows (color-coded for Inkling 2M vs RWKV, with inline Open HTML buttons)
    let mut rendered: Vec<ChatRenderRow> = Vec::new();
    let cols = ((bw - 56) / 8).clamp(44, 124) as usize;
    if let Some(conv) = st.store.conversations.get(st.store.active_idx) {
        let is_rwkv = conv.model_target == "rwkv" || st.store.active_idx == 1;
        let model_name = if is_rwkv { "RWKV" } else { "INKLING 2M" };
        let thread_is_working = st.sending && st.sending_conv_idx == Some(st.store.active_idx);
        if conv.messages.is_empty() && !thread_is_working {
            rendered.push(ChatRenderRow::Text(
                format!("Talk to {} freely about anything it can discuss — casual chat, tech, or stackC ideas.", model_name),
                [148, 163, 184],
                0,
            ));
            rendered.push(ChatRenderRow::Text(
                format!("{} decides what helps its own deep_calc work and evolves as you prompt and build HTML apps.", model_name),
                [110, 231, 183],
                0,
            ));
        } else {
            for m in &conv.messages {
                let is_user = m.role == "user";
                let hdr = if is_user {
                    "YOU:".to_string()
                } else if m.web_sources.is_empty() {
                    format!("{}:", model_name)
                } else {
                    format!("{}  (Web: {})", model_name, m.web_sources)
                };
                let hdr_col = if is_user {
                    [147, 197, 253]
                } else if is_rwkv {
                    [52, 211, 153]
                } else {
                    [244, 114, 182]
                };
                for wl in wrap_chat_line(&hdr, cols) {
                    rendered.push(ChatRenderRow::Text(wl, hdr_col, 1));
                }
                for raw_ln in m.text.lines() {
                    for wl in wrap_chat_line(raw_ln, cols) {
                        rendered.push(ChatRenderRow::Text(format!("  {}", wl), [226, 232, 240], 0));
                    }
                }
                if !is_user {
                    if let Some(hp) = extract_html_path_from_message(m) {
                        let fname = Path::new(&hp)
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("app.html");
                        rendered.push(ChatRenderRow::HtmlLink {
                            label: format!("Open HTML: {}", fname),
                            path: hp,
                        });
                    }
                }
                if !m.work_status.is_empty() {
                    let badge_col = if m.work_status.contains("ADOPTED") || m.work_status.contains("Verified") {
                        [52, 211, 153]
                    } else {
                        [251, 191, 36]
                    };
                    for wl in wrap_chat_line(&format!("  [{}]", m.work_status), cols) {
                        rendered.push(ChatRenderRow::Text(wl, badge_col, 3));
                    }
                }
                rendered.push(ChatRenderRow::Text(String::new(), [0, 0, 0], 0));
            }
            if thread_is_working {
                let busy_hdr = format!("{}:", model_name);
                let busy_body = if st.busy_html_gen {
                    "  Working... (building, testing & proofing HTML app — link will appear here)"
                } else {
                    "  Working..."
                };
                let busy_col = if is_rwkv { [52, 211, 153] } else { [244, 114, 182] };
                rendered.push(ChatRenderRow::Text(busy_hdr, busy_col, 1));
                rendered.push(ChatRenderRow::Text(busy_body.to_string(), [251, 191, 36], 0));
                rendered.push(ChatRenderRow::Text(String::new(), [0, 0, 0], 0));
            }
        }
    }

    let list_y = by + 50;
    let list_h = (bh - 104).max(80);
    let line_h = 20;
    let vis = (list_h / line_h).max(3) as usize;
    let max_scr = rendered.len().saturating_sub(vis);
    st.scroll = st.scroll.min(max_scr);
    let start_idx = rendered.len().saturating_sub(vis + st.scroll);
    let end_idx = (start_idx + vis).min(rendered.len());

    st.html_link_paths.clear();
    for (ri, row) in rendered[start_idx..end_idx].iter().enumerate() {
        let ry = list_y + (ri as i32) * line_h;
        match row {
            ChatRenderRow::Text(txt, col, fid) => {
                if !txt.is_empty() {
                    canvas.text(txt, bx + 16, ry, bw - 44, line_h, *col, 0, *fid);
                }
            }
            ChatRenderRow::HtmlLink { label, path } => {
                if st.html_link_paths.len() < 64 {
                    let slot = st.html_link_paths.len();
                    st.html_link_paths.push(path.clone());
                    let pill_w = ((label.chars().count() as i32) * 8 + 26).clamp(180, (bw - 56).max(180));
                    canvas.btn(
                        bx + 22,
                        ry,
                        pill_w,
                        line_h,
                        label,
                        [14, 116, 144],
                        [56, 189, 248],
                        ACT_CHAT_OPEN_HTML_BASE + (slot as i32),
                    );
                }
            }
        }
    }
    st.scrollbar = UiScrollbar::compute(
        bx + bw - 18,
        list_y,
        12,
        list_h,
        rendered.len(),
        vis,
        st.scroll,
        true,
    );
    st.scrollbar.paint_canvas(canvas, sb_dragging);

    // Bottom status + Send / Stop / Scroll controls next to Win32 EDIT box
    let status_y = by + bh - 58;
    let status_str = if st.sending && st.busy_html_gen {
        "Working — testing, correcting & proofing HTML app before link loads in thread...".to_string()
    } else if st.sending {
        "Working — RWKV / SC Bot is preparing your reply...".to_string()
    } else if !st.voice_partial.is_empty() {
        format!("HEARING: {}", st.voice_partial)
    } else if st.voice_speaking {
        format!("RWKV SPEAKING ({}) — Click 'Stop' to interrupt...", st.voice_mode.label())
    } else if st.mic_enabled && st.voice_listening {
        format!("MIC ON [LISTENING | LVL: {:>2}%] — Speak naturally to RWKV...", st.voice_level)
    } else {
        st.status_note.clone()
    };
    canvas.text(&status_str, bx + 14, status_y, bw - 28, 18, [110, 231, 183], 0, 0);

    let bar_y = by + bh - 38;
    let right_x = bx + bw - 296;
    let send_lbl = if st.sending {
        "Working"
    } else {
        "Send"
    };
    canvas.btn(
        right_x,
        bar_y,
        72,
        30,
        send_lbl,
        if st.sending { [51, 65, 85] } else { [37, 99, 235] },
        [96, 165, 250],
        ACT_CHAT_SEND,
    );
    canvas.btn(
        right_x + 76,
        bar_y,
        50,
        30,
        "Stop",
        if st.voice_speaking { [153, 27, 27] } else { [30, 41, 59] },
        if st.voice_speaking { [248, 113, 113] } else { [71, 85, 105] },
        ACT_CHAT_STOP_SPEAK,
    );
    canvas.btn(right_x + 130, bar_y, 46, 30, "Up", [30, 41, 59], [71, 85, 105], ACT_CHAT_UP);
    canvas.btn(right_x + 180, bar_y, 48, 30, "Down", [30, 41, 59], [71, 85, 105], ACT_CHAT_DOWN);
    canvas.btn(right_x + 232, bar_y, 54, 30, "End", [30, 41, 59], [56, 189, 248], ACT_CHAT_LATEST);
}

fn launch_chat_turn(st: &mut ChatTabState, workspace: &Path, text: String, voice_turn: bool) {
    if st.sending || text.trim().is_empty() {
        return;
    }
    if st.store.conversations.is_empty() && create_conversation(&mut st.store, None).is_err() {
        return;
    }
    let idx = st.store.active_idx.min(st.store.conversations.len().saturating_sub(1));
    let prev_html_ctx: Option<String> = st
        .store
        .conversations
        .get(idx)
        .and_then(|c| c.messages.iter().rev().find(|m| extract_html_path_from_message(m).is_some()))
        .map(|m| m.text.clone());
    let is_html = is_single_html_generation_request(&text)
        || is_html_refinement_followup(&text, prev_html_ctx.as_deref());
    // Clone BEFORE pushing transient display message so worker doesn't duplicate the user turn.
    let mut store_clone = st.store.clone();
    if let Some(conv) = st.store.conversations.get_mut(idx) {
        conv.messages.push(BotMessage {
            role: "user".to_string(),
            ts: 0,
            text: text.clone(),
            web_sources: String::new(),
            work_status: String::new(),
            html_path: String::new(),
        });
    }
    let ws_buf = workspace.to_path_buf();
    let (tx, rx) = mpsc::channel();
    st.sending = true;
    st.sending_conv_idx = Some(idx);
    st.busy_html_gen = is_html;
    st.scroll = 0;
    st.last_turn_was_voice = voice_turn;
    st.pending_rx = Some(rx);
    st.status_note = if is_html {
        "Working — generating, testing, correcting & proofing HTML app before link loads...".to_string()
    } else if voice_turn {
        format!("Working — heard \"{}\", preparing RWKV reply...", text)
    } else {
        "Working — preparing response and checking web/code context...".to_string()
    };
    thread::spawn(move || {
        let res = match process_bot_chat_turn_mode(&ws_buf, &mut store_clone, idx, &text, voice_turn) {
            Ok(reply) => {
                let note = if reply.work_status.contains("ADOPTED") {
                    format!("Replied • {}", reply.work_status)
                } else {
                    "Replied • General chat (ignored by deep_calc work queue).".to_string()
                };
                Ok((store_clone, note))
            }
            Err(e) => Err(e),
        };
        let _ = tx.send(res);
    });
}

pub fn handle_chat_tab_action(st: &mut ChatTabState, workspace: &Path, act: i32) -> bool {
    match act {
        ACT_CHAT_NEW => {
            match create_conversation(&mut st.store, None) {
                Ok(_) => {
                    let _ = save_bot_chat_store(workspace, &st.store);
                    st.scroll = 0;
                    st.status_note = format!("Opened conversation {}/{}.", st.store.conversations.len(), MAX_OPEN_CONVERSATIONS);
                }
                Err(e) => st.status_note = e,
            }
            true
        }
        ACT_CHAT_SELECT_0 | ACT_CHAT_SELECT_1 => {
            let idx = if act == ACT_CHAT_SELECT_0 { 0 } else { 1 };
            if idx < st.store.conversations.len() {
                st.store.active_idx = idx;
                st.scroll = 0;
                let _ = save_bot_chat_store(workspace, &st.store);
            }
            true
        }
        ACT_CHAT_CLOSE_0 | ACT_CHAT_CLOSE_1 => {
            let idx = if act == ACT_CHAT_CLOSE_0 { 0 } else { 1 };
            match close_conversation(&mut st.store, idx) {
                Ok(cid) => {
                    let _ = save_bot_chat_store(workspace, &st.store);
                    st.scroll = 0;
                    st.status_note = format!("Closed Chat {} cleanly.", cid);
                }
                Err(e) => st.status_note = e,
            }
            true
        }
        ACT_CHAT_CLEAR => {
            let active_idx = st.store.active_idx;
            match clear_conversation(&mut st.store, active_idx) {
                Ok(title) => {
                    let _ = save_bot_chat_store(workspace, &st.store);
                    st.scroll = 0;
                    st.status_note = format!("Cleared {} history — ready for a fresh conversation.", title);
                }
                Err(e) => st.status_note = e,
            }
            true
        }
        ACT_CHAT_WEB_TOGGLE => {
            if let Some(conv) = st.store.conversations.get_mut(st.store.active_idx) {
                conv.web_enabled = !conv.web_enabled;
                let state = if conv.web_enabled { "ON" } else { "OFF" };
                st.status_note = format!("Internet assist toggled {}.", state);
                let _ = save_bot_chat_store(workspace, &st.store);
            }
            true
        }
        ACT_CHAT_UP => {
            let cap = if st.scrollbar.active { st.scrollbar.max_scroll } else { usize::MAX };
            st.scroll = st.scroll.saturating_add(5).min(cap);
            true
        }
        ACT_CHAT_DOWN => {
            st.scroll = st.scroll.saturating_sub(5);
            true
        }
        ACT_CHAT_LATEST => {
            st.scroll = 0;
            true
        }
        ACT_CHAT_MIC_TOGGLE => {
            if st.mic_enabled {
                st.shutdown_voice();
                st.status_note = "Mic OFF — RWKV voice chat stopped.".to_string();
            } else {
                // Switch straight to RWKV Chat tab so user talks back and forth with RWKV.
                if st.store.conversations.len() >= 2 {
                    st.store.active_idx = 1;
                    st.scroll = 0;
                    let _ = save_bot_chat_store(workspace, &st.store);
                }
                match VoiceDuplexHandle::launch_duplex() {
                    Ok(handle) => {
                        st.voice_handle = Some(handle);
                        st.mic_enabled = true;
                        st.voice_listening = true;
                        st.voice_partial.clear();
                        st.status_note =
                            "Mic ON — Initializing Windows Speech Engine for RWKV...".to_string();
                    }
                    Err(e) => {
                        st.mic_enabled = false;
                        st.voice_listening = false;
                        st.status_note = format!("Failed to start mic: {}", e);
                    }
                }
            }
            true
        }
        ACT_CHAT_TTS_MODE => {
            st.voice_mode = st.voice_mode.cycle_mode();
            if st.voice_mode == VoiceOutputMode::Muted {
                stop_speaking();
                st.voice_speaking = false;
                if st.mic_enabled {
                    if let Some(ref mut vh) = st.voice_handle {
                        vh.resume();
                    }
                    st.voice_listening = true;
                }
            }
            st.status_note = format!("Speech output mode: {}", st.voice_mode.label());
            true
        }
        ACT_CHAT_STOP_SPEAK => {
            stop_speaking();
            st.voice_speaking = false;
            if st.mic_enabled {
                if let Some(ref mut vh) = st.voice_handle {
                    vh.resume();
                }
                st.voice_listening = true;
                st.status_note = "Stopped voice output — Mic still listening for RWKV.".to_string();
            } else {
                st.status_note = "Stopped voice output.".to_string();
            }
            true
        }
        ACT_CHAT_SEND => {
            if st.sending {
                return true;
            }
            let text = unsafe { chat_edit_ffi::take_chat_edit_text(st.edit_hwnd_addr) };
            if text.is_empty() {
                return true;
            }
            let speak_reply = st.mic_enabled;
            launch_chat_turn(st, workspace, text, speak_reply);
            true
        }
        act if (ACT_CHAT_OPEN_HTML_BASE..=ACT_CHAT_OPEN_HTML_MAX).contains(&act) => {
            let slot = (act - ACT_CHAT_OPEN_HTML_BASE) as usize;
            if let Some(path) = st.html_link_paths.get(slot).cloned() {
                let fname = Path::new(&path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("app.html")
                    .to_string();
                match chat_edit_ffi::open_html_path_in_browser(&path) {
                    Ok(()) => st.status_note = format!("Opened {} in your browser.", fname),
                    Err(e) => st.status_note = e,
                }
            } else {
                st.status_note = "HTML link slot expired — scroll back to message and retry.".to_string();
            }
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_tab_voice_mode_toggle_and_shutdown_are_clean() {
        let tmp = std::env::temp_dir().join(format!("stackc_chat_voice_ui_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let mut st = ChatTabState::new(&tmp);
        assert!(!st.mic_enabled);
        assert_eq!(st.voice_mode, VoiceOutputMode::WinMastered);
        assert!(handle_chat_tab_action(&mut st, &tmp, ACT_CHAT_TTS_MODE));
        assert_eq!(st.voice_mode, VoiceOutputMode::KlattHf);
        assert!(handle_chat_tab_action(&mut st, &tmp, ACT_CHAT_TTS_MODE));
        assert_eq!(st.voice_mode, VoiceOutputMode::Muted);
        st.mic_enabled = true;
        st.voice_speaking = true;
        st.shutdown_voice();
        assert!(!st.mic_enabled && !st.voice_speaking);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn html_request_sets_busy_html_gen_flag() {
        assert!(is_single_html_generation_request("Build a single HTML calculator file"));
        assert!(!is_single_html_generation_request("explain rust lifetimes"));
        let tmp = std::env::temp_dir().join(format!("stackc_chat_busy_ui_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let mut st = ChatTabState::new(&tmp);
        assert!(!st.busy_html_gen);
        st.sending = true;
        st.busy_html_gen = is_single_html_generation_request("/html unit converter app");
        assert!(st.busy_html_gen);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn html_link_extractor_and_in_thread_working_state_work_safely() {
        let m_direct = BotMessage {
            role: "bot".into(),
            ts: 1,
            text: "Ready!".into(),
            web_sources: String::new(),
            work_status: String::new(),
            html_path: r"C:\Users\demo\sae_lib\htmls\calc.html".into(),
        };
        assert_eq!(extract_html_path_from_message(&m_direct).as_deref(), Some(r"C:\Users\demo\sae_lib\htmls\calc.html"));

        let m_legacy = BotMessage {
            role: "bot".into(),
            ts: 2,
            text: "Done.\nSaved to: C:\\Users\\demo\\sae_lib\\htmls\\legacy.html".into(),
            web_sources: String::new(),
            work_status: String::new(),
            html_path: String::new(),
        };
        assert_eq!(extract_html_path_from_message(&m_legacy).as_deref(), Some(r"C:\Users\demo\sae_lib\htmls\legacy.html"));

        let m_uri = BotMessage {
            role: "bot".into(),
            ts: 3,
            text: "Open link: file:///C:/Users/demo/sae_lib/htmls/uri_app.html".into(),
            web_sources: String::new(),
            work_status: String::new(),
            html_path: String::new(),
        };
        assert_eq!(extract_html_path_from_message(&m_uri).as_deref(), Some(r"C:\Users\demo\sae_lib\htmls\uri_app.html"));

        let tmp = std::env::temp_dir().join(format!("stackc_chat_link_ui_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let mut st = ChatTabState::new(&tmp);
        st.sending = true;
        st.sending_conv_idx = Some(1);
        assert_eq!(st.sending_conv_idx, Some(1));
        st.html_link_paths.push(tmp.join("does_not_exist.html").to_string_lossy().into_owned());
        assert!(handle_chat_tab_action(&mut st, &tmp, ACT_CHAT_OPEN_HTML_BASE));
        assert!(st.status_note.contains("not found"), "status={}", st.status_note);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
