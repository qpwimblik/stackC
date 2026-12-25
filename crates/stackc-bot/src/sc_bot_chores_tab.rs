//! SC Bot Daily AI Chores Tab UI (`sc_bot_chores_tab`).
//!
//! Renders the 8 daily AI-suggested high-leverage work prompts in the SC Bot Command Center
//! with 1-click individual "Copy Prompt", "Copy All 8", persistent `[x] Done` checkboxes,
//! background "Regenerate 8" (Qwen + RWKV + DeepCalc telemetry), and full scrollbar + mouse-wheel support.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::thread;

use stackc_ai::deep_daily_chores::{
    ensure_daily_chores, format_all_chores_for_clipboard, load_daily_chores, reset_chores_done,
    toggle_chore_done, DailyChorePrompt, DailyChoresStore, DAILY_CHORE_COUNT, DAILY_CHORES_FILE,
};
use stackc_ai::deep_docs_facade::deep_io::now_secs;
use stackc_ai::deep_docs_facade::deep_sota_research::utc_day_string;
use stackc::win_tray_common::{wrap_dashboard_doc, ScBotCanvas, UiScrollbar};

pub const ACT_CHORES_REFRESH: i32 = 3000;
pub const ACT_CHORES_COPY_ALL: i32 = 3001;
pub const ACT_CHORES_RESET_DONE: i32 = 3002;
pub const ACT_CHORES_COPY_BASE: i32 = 3100;
pub const ACT_CHORES_TOGGLE_BASE: i32 = 3200;

const CARD_STRIDE: i32 = 114;
const CARD_HEIGHT: i32 = 106;
const CARD_STEP_Y: usize = 114;

pub struct ChoresTabState {
    pub workspace: PathBuf,
    pub store: DailyChoresStore,
    pub scroll: usize,
    pub scrollbar: UiScrollbar,
    pub status_note: String,
    pub pending_rx: Option<Receiver<DailyChoresStore>>,
    pub generating: bool,
    pub last_checked_day: String,
}

impl ChoresTabState {
    pub fn new(workspace: &Path) -> Self {
        let now = now_secs();
        let today = utc_day_string(now);
        let existing = load_daily_chores(workspace);
        let store = if existing.day_utc == today && existing.chores.len() == DAILY_CHORE_COUNT {
            existing
        } else {
            ensure_daily_chores(workspace, now, false, false)
        };
        let mut st = Self {
            workspace: workspace.to_path_buf(),
            store,
            scroll: 0,
            scrollbar: UiScrollbar::default(),
            status_note: "Daily AI Chores ready — copy any prompt to direct your assistant.".to_string(),
            pending_rx: None,
            generating: false,
            last_checked_day: today,
        };
        if !st.store.ai_source.contains("Qwen") {
            st.trigger_background_refresh(false);
        }
        st
    }

    pub fn ensure_today(&mut self) {
        let now = now_secs();
        let today = utc_day_string(now);
        if today != self.last_checked_day || self.store.day_utc != today {
            self.last_checked_day = today.clone();
            let disk = load_daily_chores(&self.workspace);
            if disk.day_utc == today && disk.chores.len() == DAILY_CHORE_COUNT {
                self.store = disk;
            } else {
                self.store = ensure_daily_chores(&self.workspace, now, false, false);
                self.trigger_background_refresh(false);
            }
            self.scroll = 0;
        }
    }

    pub fn trigger_background_refresh(&mut self, force: bool) {
        if self.generating {
            self.status_note = "Already generating today's 8 AI chore prompts...".to_string();
            return;
        }
        let (tx, rx) = mpsc::channel();
        let ws = self.workspace.clone();
        self.pending_rx = Some(rx);
        self.generating = true;
        self.status_note = if force {
            "Synthesizing fresh 8 daily AI prompts (Qwen + RWKV + Telemetry)...".to_string()
        } else {
            "Upgrading today's 8 prompts with local Qwen + RWKV AI...".to_string()
        };
        thread::spawn(move || {
            let next = ensure_daily_chores(&ws, now_secs(), true, force);
            let _ = tx.send(next);
        });
    }

    pub fn sync_chores_rx(&mut self) -> bool {
        let Some(next) = stackc::win_tray_common::poll_mpsc_slot(&mut self.pending_rx) else {
            return false;
        };
        self.generating = false;
        let done_cnt = next.chores.iter().filter(|c| c.done).count();
        self.status_note = format!(
            "Updated {} chores for {} ({}/{} done) via {}.",
            next.chores.len(),
            next.day_utc,
            done_cnt,
            next.chores.len(),
            next.ai_source
        );
        self.store = next;
        true
    }
}

fn category_colors(cat: &str) -> ([i32; 3], [i32; 3], [i32; 3]) {
    match cat {
        "ENGINE" => ([14, 74, 110], [56, 189, 248], [125, 211, 252]),
        "RESEARCH" => ([76, 29, 149], [167, 139, 250], [216, 180, 254]),
        "RESULTS" => ([6, 78, 59], [52, 211, 153], [167, 243, 208]),
        "DEMO" => ([131, 24, 67], [244, 114, 182], [251, 207, 232]),
        "LM4" => ([67, 56, 202], [129, 140, 248], [199, 210, 254]),
        "ARCH" => ([120, 53, 15], [251, 191, 36], [253, 230, 138]),
        "SOLVER" => ([17, 94, 89], [45, 212, 191], [153, 246, 228]),
        _ => ([51, 65, 85], [148, 163, 184], [226, 232, 240]),
    }
}

pub fn calc_chores_scroll_max(num_chores: usize, list_h: i32) -> usize {
    let total_h = (num_chores as i32) * CARD_STRIDE;
    total_h.saturating_sub(list_h).max(0) as usize
}

pub fn paint_chores_tab(
    st: &mut ChoresTabState,
    c: &mut dyn ScBotCanvas,
    bx: i32,
    by: i32,
    bw: i32,
    bh: i32,
    sb_drag: bool,
) {
    st.ensure_today();
    c.panel(bx, by, bw, bh, [9, 13, 24], [51, 65, 85]);
    c.panel(bx + 1, by + 1, bw - 2, 42, [16, 26, 46], [44, 62, 92]);

    let done_cnt = st.store.chores.iter().filter(|x| x.done).count();
    let hdr = format!(
        "DAILY AI CHORES • {}  |  {}/{} DONE  |  {}",
        st.store.day_utc, done_cnt, st.store.chores.len(), st.store.ai_source
    );
    c.text(&hdr, bx + 12, by + 5, (bw - 390).max(220), 17, [56, 189, 248], 0, 1);
    let sub = format!(
        "8 daily high-leverage prompts synced to {} & sae_lib • Click 'Copy Prompt' to hand to assistant.",
        DAILY_CHORES_FILE
    );
    c.text(&sub, bx + 12, by + 23, (bw - 390).max(220), 15, [148, 163, 184], 0, 0);

    let regen_lbl = if st.generating { "Generating..." } else { "Regenerate 8" };
    let (rr, rg, rb) = if st.generating { (88, 28, 135) } else { (14, 116, 144) };
    c.btn(bx + bw - 368, by + 8, 122, 26, regen_lbl, [rr, rg, rb], [56, 189, 248], ACT_CHORES_REFRESH);
    c.btn(bx + bw - 240, by + 8, 112, 26, "Copy All 8", [5, 150, 105], [52, 211, 153], ACT_CHORES_COPY_ALL);
    c.btn(bx + bw - 122, by + 8, 110, 26, "Reset Checks", [51, 65, 85], [100, 116, 139], ACT_CHORES_RESET_DONE);

    let list_y = by + 48;
    let list_h = (bh - 74).max(110);
    let list_w = (bw - 34).max(320);
    let total_h = (st.store.chores.len() as i32 * CARD_STRIDE).max(1) as usize;
    let max_scr = calc_chores_scroll_max(st.store.chores.len(), list_h);
    st.scroll = st.scroll.min(max_scr);

    let wrap_cols = ((list_w - 30) / 7).clamp(58, 134) as usize;
    let first_idx = st.scroll / CARD_STEP_Y;
    for idx in first_idx..st.store.chores.len() {
        let cy = list_y + (idx as i32) * CARD_STRIDE - (st.scroll as i32);
        if cy >= list_y + list_h - 14 {
            break;
        }
        if cy + CARD_HEIGHT <= list_y + 4 {
            continue;
        }
        let ch: &DailyChorePrompt = &st.store.chores[idx];
        let (p_fill, p_bdr, p_txt) = category_colors(&ch.category);
        let (c_bg, c_bdr) = if ch.done {
            ([12, 24, 30], [34, 197, 94])
        } else {
            ([14, 22, 40], [44, 62, 92])
        };
        c.panel(bx + 12, cy, list_w, CARD_HEIGHT, c_bg, c_bdr);

        // Category pill
        let pill_lbl = format!("#{} {}", ch.id, ch.category);
        c.panel(bx + 20, cy + 7, 104, 21, p_fill, p_bdr);
        c.text(&pill_lbl, bx + 22, cy + 9, 100, 17, p_txt, 1, 1);

        // Title + Top-Right Buttons (Done toggle + Copy Prompt)
        let title_col = if ch.done { [134, 239, 172] } else { [248, 250, 252] };
        let title_x = bx + 132;
        let title_w = (list_w - 332).max(160);
        c.text(&ch.title, title_x, cy + 8, title_w, 20, title_col, 0, 1);

        let (dlbl, dfill, dbdr) = if ch.done {
            ("[x] Done", [20, 83, 45], [52, 211, 153])
        } else {
            ("[ ] Done", [30, 41, 59], [71, 85, 105])
        };
        let btn_r = bx + 12 + list_w - 8;
        c.btn(btn_r - 196, cy + 6, 86, 22, dlbl, dfill, dbdr, ACT_CHORES_TOGGLE_BASE + (idx as i32));
        c.btn(btn_r - 104, cy + 6, 104, 22, "Copy Prompt", [30, 64, 175], [56, 189, 248], ACT_CHORES_COPY_BASE + (idx as i32));

        // Prompt body (up to 3 wrapped lines)
        let wrapped = wrap_dashboard_doc(&ch.prompt, wrap_cols);
        let prompt_col = if ch.done { [148, 163, 184] } else { [226, 232, 240] };
        for (li, line) in wrapped.lines().take(3).enumerate() {
            c.text(line, bx + 20, cy + 32 + (li as i32) * 17, list_w - 24, 16, prompt_col, 0, 0);
        }

        // Rationale footer line
        let why_line = format!("Why ({}): {}", ch.priority, ch.rationale);
        c.text(&why_line, bx + 20, cy + 86, list_w - 24, 15, [148, 163, 184], 0, 0);
    }

    st.scrollbar = UiScrollbar::compute(
        bx + bw - 18,
        list_y,
        12,
        list_h,
        total_h,
        list_h as usize,
        st.scroll,
        false,
    );
    st.scrollbar.paint_canvas(c, sb_drag);

    let foot = format!(
        "Showing 8 daily prompts ({} completed) • Mouse Wheel / Drag Scrollbar / Up-Down Keys",
        done_cnt
    );
    c.text(&foot, bx + 14, by + bh - 20, bw - 28, 16, [148, 163, 184], 0, 0);
}

#[cfg(windows)]
pub fn handle_chores_tab_action(
    st: &mut ChoresTabState,
    hwnd: stackc::win_tray_common::ffi::HWND,
    act: i32,
) -> bool {
    match act {
        ACT_CHORES_REFRESH => {
            st.trigger_background_refresh(true);
            true
        }
        ACT_CHORES_COPY_ALL => {
            let txt = format_all_chores_for_clipboard(&st.store);
            stackc::win_tray_common::copy_text_to_clipboard(hwnd, &txt);
            st.status_note = format!("Copied all {} daily AI prompts to clipboard.", st.store.chores.len());
            true
        }
        ACT_CHORES_RESET_DONE => {
            st.store = reset_chores_done(&st.workspace);
            st.status_note = "Reset daily chore completion checkmarks.".to_string();
            true
        }
        _ if (ACT_CHORES_COPY_BASE..ACT_CHORES_COPY_BASE + (DAILY_CHORE_COUNT as i32)).contains(&act) => {
            let idx = (act - ACT_CHORES_COPY_BASE) as usize;
            if let Some(ch) = st.store.chores.get(idx) {
                stackc::win_tray_common::copy_text_to_clipboard(hwnd, &ch.prompt);
                st.status_note = format!("Copied Prompt #{}: {}", idx + 1, ch.title);
            }
            true
        }
        _ if (ACT_CHORES_TOGGLE_BASE..ACT_CHORES_TOGGLE_BASE + (DAILY_CHORE_COUNT as i32)).contains(&act) => {
            let idx = (act - ACT_CHORES_TOGGLE_BASE) as usize;
            st.store = toggle_chore_done(&st.workspace, idx);
            if let Some(ch) = st.store.chores.get(idx) {
                st.status_note = format!(
                    "Chore #{} marked {}.",
                    idx + 1,
                    if ch.done { "DONE" } else { "TODO" }
                );
            }
            true
        }
        _ => false,
    }
}

#[cfg(not(windows))]
pub fn handle_chores_tab_action(_st: &mut ChoresTabState, _hwnd: usize, _act: i32) -> bool {
    false
}

pub fn verify_chores_tab_assets() -> bool {
    calc_chores_scroll_max(8, 360) > 0 && category_samples_ok()
}

fn category_samples_ok() -> bool {
    let cats = ["ENGINE", "RESEARCH", "RESULTS", "DEMO", "LM4", "ARCH", "SOLVER", "PIPE"];
    cats.iter().all(|c| category_colors(c).1 != [0, 0, 0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chores_tab_assets_and_scroll_bounds_valid() {
        assert!(verify_chores_tab_assets());
        assert!(calc_chores_scroll_max(8, 380) >= 400);
        assert_eq!(calc_chores_scroll_max(2, 500), 0);
    }
}
