//! SC Bot SAE Installs & Auto-Updater Tab (`sc_bot_sae_tab`).
//!
//! Renders and handles the SAE Library & Offline Auto-Updater panel directly inside the
//! unified SC Bot dashboard window without spawning a separate window or tray icon.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};

use stackc::sae;
use stackc::sae_library_ui::{
    calc_total_pages, category_badge_info, category_counts, classify_app_category,
    collect_installed_apps, filtered_app_indices, find_medium_summary, json_str_field,
    json_tok_field, resolve_runner_exe, sae_lib_fingerprint, strip_sae_ext, InstalledApp,
    APP_CAT_ALL, APP_CAT_APPS, APP_CAT_DEMOS, APP_CAT_GAMES,
};
#[cfg(windows)]
use stackc::sae_library_ui::{confirm_sae_dialog, pick_sae_or_sai_file_dialog};
use stackc::sae_updater::{
    clear_deleted_apps, delete_sae_program, load_config, load_deleted_app_slugs,
    read_status_summary, unmark_app_deleted, SaeUpdaterConfig,
};
use stackc::win_tray_common::{ScBotCanvas, UiScrollbar};

pub const ACT_SAE_INSTALL: i32 = 1001;
pub const ACT_SAE_SYNC_NOW: i32 = 1002;
pub const ACT_SAE_PAUSE_RESUME: i32 = 1003;
pub const ACT_SAE_LAUNCH: i32 = 1004;
pub const ACT_SAE_DELETE: i32 = 1005;
pub const ACT_SAE_RESTORE: i32 = 1006;
pub const ACT_SAE_PREV_PAGE: i32 = 1007;
pub const ACT_SAE_NEXT_PAGE: i32 = 1008;
pub const ACT_SAE_PROF_BUDGET: i32 = 1010;
pub const ACT_SAE_PROF_BALANCED: i32 = 1011;
pub const ACT_SAE_PROF_HIGH: i32 = 1012;
pub const ACT_SAE_CAT_ALL: i32 = 1020;
pub const ACT_SAE_CAT_GAMES: i32 = 1021;
pub const ACT_SAE_CAT_DEMOS: i32 = 1022;
pub const ACT_SAE_CAT_APPS: i32 = 1023;
pub const ACT_SAE_ROW_BASE: i32 = 1100;

const LIST_TOP_OFF: i32 = 64;
const PG_BOTTOM_RESERVE: i32 = 44;
const ROW_STRIDE: i32 = 42;
const ROW_HEIGHT: i32 = 38;

/// Computes how many app rows fit in the SAE tab list without overlapping pagination.
pub fn calc_sae_tab_per_page(bh: i32) -> usize {
    let avail = (bh - LIST_TOP_OFF - PG_BOTTOM_RESERVE).max(ROW_STRIDE);
    ((avail + (ROW_STRIDE - ROW_HEIGHT)) / ROW_STRIDE).clamp(3, 12) as usize
}

pub struct SaeTabState {
    pub sae_cfg: SaeUpdaterConfig,
    pub apps: Vec<InstalledApp>,
    pub category: u8,
    pub selected_idx: Option<usize>,
    pub page: usize,
    pub per_page: usize,
    pub lib_fingerprint: u64,
    pub left_panel_right: i32,
    pub profile: String,
    pub cur_sae: String,
    pub insp_json: String,
    pub med_summary: String,
    pub deleted_count: usize,
    pub last_sync_line: String,
    pub status_msg: String,
    pub ico_prefix: PathBuf,
    pub scrollbar: UiScrollbar,
}

impl SaeTabState {
    pub fn create_empty() -> Self {
        Self {
            sae_cfg: load_config(None),
            apps: Vec::new(),
            category: APP_CAT_ALL,
            selected_idx: None,
            page: 0,
            per_page: 5,
            lib_fingerprint: 0,
            left_panel_right: 400,
            profile: "balanced".to_string(),
            cur_sae: String::new(),
            insp_json: String::new(),
            med_summary: String::new(),
            deleted_count: 0,
            last_sync_line: String::new(),
            status_msg: String::new(),
            ico_prefix: PathBuf::new(),
            scrollbar: UiScrollbar::default(),
        }
    }

    pub fn new(workspace: &Path) -> Self {
        let mut cfg = load_config(None);
        if workspace.is_dir() {
            cfg.workspace = workspace.to_path_buf();
        }
        let ico_prefix = std::env::temp_dir().join(format!("scbot_sae_{}", std::process::id()));
        let mut s = Self {
            sae_cfg: cfg,
            apps: Vec::new(),
            category: APP_CAT_ALL,
            selected_idx: None,
            page: 0,
            per_page: 5,
            lib_fingerprint: 0,
            left_panel_right: 400,
            profile: "balanced".to_string(),
            cur_sae: String::new(),
            insp_json: String::new(),
            med_summary: String::new(),
            deleted_count: 0,
            last_sync_line: String::new(),
            status_msg: "Integrated SAE Library & Offline Auto-Updater ready.".to_string(),
            ico_prefix,
            scrollbar: UiScrollbar::default(),
        };
        s.refresh(None);
        s
    }

    pub fn filtered_indices(&self) -> Vec<usize> {
        filtered_app_indices(&self.apps, self.category)
    }

    pub fn refresh(&mut self, prefer_path: Option<&str>) {
        let snap = prefer_path.is_some() || self.cur_sae.is_empty();
        self.refresh_internal(prefer_path, snap);
    }

    /// Re-scans the SAE library only when directory contents or deletions actually changed.
    pub fn refresh_if_changed(&mut self) -> bool {
        let fp = sae_lib_fingerprint(&self.sae_cfg.sae_lib_dir);
        if fp == self.lib_fingerprint && (!self.apps.is_empty() || fp != 0) {
            return false;
        }
        self.refresh_internal(None, false);
        true
    }

    fn refresh_internal(&mut self, prefer_path: Option<&str>, snap_page: bool) {
        let prev_sel = prefer_path
            .map(str::to_string)
            .or_else(|| if self.cur_sae.is_empty() { None } else { Some(self.cur_sae.clone()) });
        self.lib_fingerprint = sae_lib_fingerprint(&self.sae_cfg.sae_lib_dir);
        self.apps = collect_installed_apps(&self.sae_cfg.sae_lib_dir, &self.ico_prefix);
        self.deleted_count = load_deleted_app_slugs(&self.sae_cfg.sae_lib_dir).len();
        let st_snap = read_status_summary(&self.sae_cfg);
        self.last_sync_line = if st_snap.last_line.is_empty() {
            format!(
                "Library: {} | Tracked runners={}, apps={}",
                self.sae_cfg.sae_lib_dir.display(),
                st_snap.tracked_runners,
                st_snap.tracked_apps
            )
        } else {
            st_snap.last_line
        };

        let vis = self.filtered_indices();
        let next_idx = if self.apps.is_empty() {
            None
        } else if let Some(ref want) = prev_sel {
            self.apps
                .iter()
                .position(|a| &a.path == want)
                .or_else(|| vis.first().copied())
                .or(Some(0))
        } else {
            vis.first().copied().or(Some(0))
        };
        if snap_page {
            self.select_index(next_idx);
        } else {
            self.set_selected_only(next_idx);
            let pages = calc_total_pages(vis.len(), self.per_page.max(1));
            self.page = self.page.min(pages - 1);
        }
    }

    fn set_selected_only(&mut self, idx: Option<usize>) {
        self.selected_idx = idx;
        if let Some(i) = idx.filter(|&i| i < self.apps.len()) {
            let p = self.apps[i].path.clone();
            self.cur_sae = p.clone();
            self.insp_json = sae::sc_sae_inspect(&p);
            self.med_summary = find_medium_summary(&self.sae_cfg.sae_lib_dir, &p);
        } else {
            self.cur_sae.clear();
            self.insp_json.clear();
            self.med_summary.clear();
        }
    }

    pub fn select_index(&mut self, idx: Option<usize>) {
        self.set_selected_only(idx);
        if let Some(i) = idx.filter(|&i| i < self.apps.len()) {
            let vis = self.filtered_indices();
            if let Some(vpos) = vis.iter().position(|&k| k == i) {
                self.page = vpos / self.per_page.max(1);
            }
        }
    }

    pub fn step_page(&mut self, delta: i32) -> bool {
        let vis_len = self.filtered_indices().len();
        let pages = calc_total_pages(vis_len, self.per_page.max(1));
        let prev = self.page;
        if delta < 0 {
            self.page = self.page.saturating_sub((-delta) as usize);
        } else if delta > 0 {
            self.page = (self.page + delta as usize).min(pages - 1);
        }
        self.page != prev
    }

    pub fn step_selection(&mut self, delta: i32) -> bool {
        let vis = self.filtered_indices();
        if vis.is_empty() {
            return false;
        }
        let cur_vpos = self
            .selected_idx
            .and_then(|s| vis.iter().position(|&v| v == s))
            .unwrap_or(0);
        let next_vpos = if delta < 0 {
            cur_vpos.saturating_sub((-delta) as usize)
        } else {
            (cur_vpos + delta as usize).min(vis.len() - 1)
        };
        let target = vis[next_vpos];
        self.select_index(Some(target));
        self.status_msg = format!("Selected {} ({})", self.apps[target].name, self.apps[target].kind);
        true
    }

    pub fn launch_selected_app(&mut self) -> bool {
        if self.cur_sae.is_empty() || !sae::sc_sae_verify(&self.cur_sae) {
            self.status_msg = "Select a verified installed .sae app to launch.".to_string();
        } else if let Some(runner) = resolve_runner_exe(&self.sae_cfg.sae_lib_dir) {
            let mut cmd = Command::new(&runner);
            cmd.arg(format!("--{}", self.profile)).arg(&self.cur_sae);
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x0800_0000);
            }
            match cmd.spawn() {
                Ok(_) => {
                    let nm = self
                        .selected_idx
                        .and_then(|i| self.apps.get(i))
                        .map(|a| a.name.as_str())
                        .unwrap_or(&self.cur_sae);
                    self.status_msg = format!("Launched {} (profile={}).", nm, self.profile);
                }
                Err(e) => self.status_msg = format!("Launch error: {}", e),
            }
        } else {
            let rc = sae::sc_sae_exec_sandboxed(&self.cur_sae, &self.profile, "", "");
            self.status_msg = format!("Completed sandboxed run (exit={}).", rc);
        }
        true
    }
}

pub fn paint_sae_tab(
    st: &mut SaeTabState,
    canvas: &mut dyn ScBotCanvas,
    sae_paused: bool,
    live_sync_note: &str,
    bx: i32,
    by: i32,
    bw: i32,
    bh: i32,
    sb_dragging: bool,
) {
    let left_w = ((bw - 12) * 44 / 100).clamp(320, 440);
    let right_x = bx + left_w + 12;
    let right_w = bw - left_w - 12;
    st.per_page = calc_sae_tab_per_page(bh);
    st.left_panel_right = bx + left_w;

    // Left Card: Installed Games, Demos & Apps
    canvas.panel(bx, by, left_w, bh, [15, 23, 42], [42, 64, 96]);
    let vis = st.filtered_indices();
    let counts = category_counts(&st.apps);
    let pages = calc_total_pages(vis.len(), st.per_page);
    st.page = st.page.min(pages - 1);
    let hdr_title = match st.category {
        APP_CAT_GAMES => format!("GAMES ({})  •  Page {}/{}", vis.len(), st.page + 1, pages),
        APP_CAT_DEMOS => format!("DEMOS ({})  •  Page {}/{}", vis.len(), st.page + 1, pages),
        APP_CAT_APPS => format!("APPS ({})  •  Page {}/{}", vis.len(), st.page + 1, pages),
        _ => format!("GAMES & DEMOS ({})  •  Page {}/{}", vis.len(), st.page + 1, pages),
    };
    canvas.text(&hdr_title, bx + 12, by + 8, left_w - 24, 18, [56, 189, 248], 0, 1);

    let cat_specs = [
        (APP_CAT_ALL, format!("All ({})", counts[0]), ACT_SAE_CAT_ALL),
        (APP_CAT_GAMES, format!("Games ({})", counts[1]), ACT_SAE_CAT_GAMES),
        (APP_CAT_DEMOS, format!("Demos ({})", counts[2]), ACT_SAE_CAT_DEMOS),
        (APP_CAT_APPS, format!("Apps ({})", counts[3]), ACT_SAE_CAT_APPS),
    ];
    let cgap = 4;
    let cw = (left_w - 20 - 3 * cgap) / 4;
    for (ci, (cat_id, clbl, cact)) in cat_specs.iter().enumerate() {
        let cx = bx + 10 + (ci as i32) * (cw + cgap);
        let cur_cw = if ci == 3 { bx + left_w - 10 - cx } else { cw };
        let active = st.category == *cat_id;
        canvas.btn(
            cx,
            by + 30,
            cur_cw,
            26,
            clbl,
            if active { [14, 116, 144] } else { [23, 33, 52] },
            if active { [56, 189, 248] } else { [51, 65, 85] },
            *cact,
        );
    }

    let start = st.page * st.per_page;
    let shown = vis.len().saturating_sub(start).min(st.per_page);
    let list_h = (bh - LIST_TOP_OFF - PG_BOTTOM_RESERVE).max(40);
    st.scrollbar = UiScrollbar::compute(
        bx + left_w - 18,
        by + LIST_TOP_OFF,
        12,
        list_h,
        pages,
        1,
        st.page,
        false,
    );
    let sb_pad = if st.scrollbar.active { 16 } else { 0 };
    if shown == 0 {
        let empty_msg = if st.apps.is_empty() {
            "No installed .sae packages yet.\nClick 'Install .SAI' or 'Sync Updates Now' to populate library."
        } else {
            "No items in this category.\nClick 'All' to view all installed packages."
        };
        canvas.text(
            empty_msg,
            bx + 14,
            by + LIST_TOP_OFF + 8,
            left_w - 28 - sb_pad,
            64,
            [148, 163, 184],
            3,
            0,
        );
    } else {
        for mi in 0..shown {
            let gidx = vis[start + mi];
            let ry = by + LIST_TOP_OFF + (mi as i32) * ROW_STRIDE;
            let sel = st.selected_idx == Some(gidx);
            let fill = if sel { [23, 52, 92] } else { [18, 27, 45] };
            let border = if sel { [56, 189, 248] } else { [51, 65, 85] };
            let row_w = left_w - 20 - sb_pad;
            canvas.panel(bx + 10, ry, row_w, ROW_HEIGHT, fill, border);
            if sel {
                canvas.panel(bx + 10, ry, 4, ROW_HEIGHT, [56, 189, 248], [56, 189, 248]);
            }
            let app = &st.apps[gidx];
            let (badge_lbl, bcol) = category_badge_info(classify_app_category(app));
            let fname = Path::new(&app.path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&app.path);
            let sub_lbl = format!("v{}  •  {}", app.version, fname);
            canvas.text(&app.name, bx + 20, ry + 3, row_w - 68, 18, [248, 250, 252], 0, 1);
            canvas.text(&sub_lbl, bx + 20, ry + 20, row_w - 68, 15, [148, 163, 184], 0, 0);
            let badge_x = bx + 10 + row_w - 52;
            canvas.panel(badge_x, ry + 9, 46, 20, bcol, bcol);
            canvas.text(badge_lbl, badge_x, ry + 10, 46, 18, [248, 250, 252], 1, 1);
            canvas.hit(bx + 10, ry, row_w, ROW_HEIGHT, ACT_SAE_ROW_BASE + (mi as i32));
        }
    }
    st.scrollbar.paint_canvas(canvas, sb_dragging);

    let pg_y = by + bh - 38;
    let pg_w = (left_w - 30) / 2;
    let can_prev = st.page > 0;
    let can_next = st.page + 1 < pages;
    canvas.btn(
        bx + 10,
        pg_y,
        pg_w,
        30,
        "< Prev",
        if can_prev { [30, 41, 59] } else { [20, 28, 44] },
        if can_prev { [96, 165, 250] } else { [51, 65, 85] },
        ACT_SAE_PREV_PAGE,
    );
    canvas.btn(
        bx + 20 + pg_w,
        pg_y,
        left_w - 20 - pg_w - 10,
        30,
        "Next >",
        if can_next { [30, 41, 59] } else { [20, 28, 44] },
        if can_next { [96, 165, 250] } else { [51, 65, 85] },
        ACT_SAE_NEXT_PAGE,
    );

    // Right Top Card: Selected Package Details & Controls
    let det_h = (bh * 58 / 100).max(178);
    canvas.panel(right_x, by, right_w, det_h, [15, 23, 42], [42, 64, 96]);
    if st.cur_sae.is_empty() {
        canvas.text(
            "Select a Game, Demo, or App on the left to inspect, launch, or delete.",
            right_x + 14,
            by + 16,
            right_w - 28,
            24,
            [148, 163, 184],
            0,
            0,
        );
    } else if let Some(idx) = st.selected_idx.filter(|&i| i < st.apps.len()) {
        let app = &st.apps[idx];
        let verified = json_tok_field(&st.insp_json, "valid") == "true";
        let mem = json_tok_field(&st.insp_json, "mem_bytes");
        canvas.text(
            &format!("{}  (v{} • {})", app.name, app.version, app.kind),
            right_x + 14,
            by + 10,
            right_w - 160,
            22,
            [248, 250, 252],
            0,
            2,
        );
        let badge_col = if verified { [5, 150, 105] } else { [180, 83, 9] };
        let badge_lbl = if verified { "SAE VERIFIED" } else { "CHECK PKG" };
        canvas.panel(right_x + right_w - 134, by + 10, 120, 24, badge_col, badge_col);
        canvas.text(badge_lbl, right_x + right_w - 130, by + 13, 112, 18, [248, 250, 252], 1, 1);

        canvas.text(
            &format!("File: {}", app.path),
            right_x + 14,
            by + 36,
            right_w - 28,
            18,
            [148, 163, 184],
            0,
            0,
        );
        canvas.text(
            &format!(
                "Sandbox Memory: {} bytes  |  {}",
                if mem.is_empty() { "default" } else { &mem },
                st.med_summary
            ),
            right_x + 14,
            by + 56,
            right_w - 28,
            18,
            [167, 243, 208],
            0,
            0,
        );

        canvas.text("Profile:", right_x + 14, by + 84, 62, 22, [186, 200, 220], 0, 1);
        let profs = [
            ("Budget", "budget", ACT_SAE_PROF_BUDGET),
            ("Balanced", "balanced", ACT_SAE_PROF_BALANCED),
            ("High", "high", ACT_SAE_PROF_HIGH),
        ];
        for (pi, (lbl, key, act)) in profs.iter().enumerate() {
            let active = st.profile == *key;
            let px = right_x + 80 + (pi as i32) * 96;
            canvas.btn(
                px,
                by + 80,
                88,
                28,
                lbl,
                if active { [14, 116, 144] } else { [30, 41, 59] },
                if active { [56, 189, 248] } else { [71, 85, 105] },
                *act,
            );
        }
        canvas.text(
            "Wheel/PgUp/PgDn pages • Up/Down selects • Double-click or Enter launches",
            right_x + 14,
            by + 112,
            right_w - 28,
            16,
            [125, 145, 175],
            0,
            0,
        );

        let act_y = by + det_h - 44;
        let agap = 8;
        let abw = (right_w - 28 - 2 * agap) / 3;
        let last_abw = right_x + right_w - 14 - (right_x + 14 + 2 * (abw + agap));
        canvas.btn(right_x + 14, act_y, abw, 34, "Launch App", [5, 150, 105], [52, 211, 153], ACT_SAE_LAUNCH);
        canvas.btn(right_x + 14 + abw + agap, act_y, abw, 34, "Install .SAI", [37, 99, 235], [96, 165, 250], ACT_SAE_INSTALL);
        canvas.btn(right_x + 14 + 2 * (abw + agap), act_y, last_abw, 34, "Delete App", [153, 27, 27], [248, 113, 113], ACT_SAE_DELETE);
    }

    // Right Bottom Card: Auto-Updater Sync & Exclusions
    let upd_y = by + det_h + 10;
    let upd_h = (bh - det_h - 10).max(110);
    canvas.panel(right_x, upd_y, right_w, upd_h, [15, 23, 42], [42, 64, 96]);
    canvas.text(
        "CONSOLIDATED OFFLINE SAE/SAI AUTO-UPDATER",
        right_x + 14,
        upd_y + 10,
        right_w - 28,
        20,
        [167, 139, 250],
        0,
        1,
    );
    let shown_sync = if live_sync_note.is_empty() {
        st.last_sync_line.as_str()
    } else {
        live_sync_note
    };
    canvas.text(shown_sync, right_x + 14, upd_y + 34, right_w - 28, 18, [226, 232, 240], 0, 0);
    canvas.text(&st.status_msg, right_x + 14, upd_y + 54, right_w - 28, 20, [110, 231, 183], 0, 0);

    let ubtn_y = upd_y + upd_h - 40;
    let ugap = 8;
    let ubw = (right_w - 28 - 2 * ugap) / 3;
    let last_ubw = right_x + right_w - 14 - (right_x + 14 + 2 * (ubw + ugap));
    canvas.btn(right_x + 14, ubtn_y, ubw, 30, "Sync Updates Now", [14, 116, 144], [56, 189, 248], ACT_SAE_SYNC_NOW);
    let pause_lbl = if sae_paused { "Resume Auto-Upd" } else { "Pause Auto-Upd" };
    let (pr, pg, pb) = if sae_paused { (5, 150, 105) } else { (146, 64, 14) };
    canvas.btn(right_x + 14 + ubw + ugap, ubtn_y, ubw, 30, pause_lbl, [pr, pg, pb], [251, 191, 36], ACT_SAE_PAUSE_RESUME);
    let rest_lbl = format!("Restore Del ({})", st.deleted_count);
    canvas.btn(right_x + 14 + 2 * (ubw + ugap), ubtn_y, last_ubw, 30, &rest_lbl, [30, 41, 59], [148, 163, 184], ACT_SAE_RESTORE);
}

pub fn handle_sae_tab_action(
    st: &mut SaeTabState,
    sae_paused: &AtomicBool,
    sae_sync_now: &AtomicBool,
    hosted_in_tray: bool,
    hwnd: *mut std::ffi::c_void,
    act: i32,
    double_click: bool,
) -> bool {
    if (ACT_SAE_ROW_BASE..ACT_SAE_ROW_BASE + 16).contains(&act) {
        let vis = st.filtered_indices();
        let vpos = st.page * st.per_page.max(1) + ((act - ACT_SAE_ROW_BASE) as usize);
        if let Some(&idx) = vis.get(vpos) {
            st.select_index(Some(idx));
            st.status_msg = format!("Selected {} ({})", st.apps[idx].name, st.apps[idx].kind);
            if double_click {
                st.launch_selected_app();
            }
        }
        return true;
    }
    match act {
        ACT_SAE_CAT_ALL | ACT_SAE_CAT_GAMES | ACT_SAE_CAT_DEMOS | ACT_SAE_CAT_APPS => {
            st.category = (act - ACT_SAE_CAT_ALL) as u8;
            st.page = 0;
            let vis = st.filtered_indices();
            let keep = st.selected_idx.map(|s| vis.contains(&s)).unwrap_or(false);
            if !keep {
                if let Some(&first) = vis.first() {
                    st.select_index(Some(first));
                }
            }
            let cat_name = match st.category {
                APP_CAT_GAMES => "Games",
                APP_CAT_DEMOS => "Demos",
                APP_CAT_APPS => "Apps",
                _ => "All",
            };
            st.status_msg = format!("Filter: {} ({} items).", cat_name, vis.len());
            true
        }
        ACT_SAE_PREV_PAGE => {
            st.step_page(-1);
            true
        }
        ACT_SAE_NEXT_PAGE => {
            st.step_page(1);
            true
        }
        ACT_SAE_PROF_BUDGET => {
            st.profile = "budget".to_string();
            st.status_msg = "Runtime profile set to budget.".to_string();
            true
        }
        ACT_SAE_PROF_BALANCED => {
            st.profile = "balanced".to_string();
            st.status_msg = "Runtime profile set to balanced.".to_string();
            true
        }
        ACT_SAE_PROF_HIGH => {
            st.profile = "high".to_string();
            st.status_msg = "Runtime profile set to high.".to_string();
            true
        }
        ACT_SAE_LAUNCH => st.launch_selected_app(),
        ACT_SAE_INSTALL => {
            if let Some(pkg) = pick_sae_or_sai_file_dialog(hwnd) {
                let lib_s = st.sae_cfg.sae_lib_dir.to_string_lossy().into_owned();
                let res = if pkg.to_ascii_lowercase().ends_with(".sai") {
                    sae::sc_sae_install_sai(&pkg, &lib_s)
                } else {
                    sae::sc_sae_install_pkg(&pkg, &lib_s)
                };
                if json_tok_field(&res, "ok") == "true" {
                    let picked = json_str_field(&res, "sae");
                    if !picked.is_empty() {
                        let stem = strip_sae_ext(
                            Path::new(&picked).file_name().and_then(|s| s.to_str()).unwrap_or(""),
                        );
                        let _ = unmark_app_deleted(&st.sae_cfg.sae_lib_dir, stem);
                    }
                    st.refresh(if picked.is_empty() { None } else { Some(&picked) });
                    st.status_msg = format!("Installed package cleanly into {}.", st.sae_cfg.sae_lib_dir.display());
                } else {
                    let err = json_str_field(&res, "error");
                    st.status_msg = format!("Install error: {}", if err.is_empty() { res } else { err });
                }
            }
            true
        }
        ACT_SAE_DELETE => {
            if st.cur_sae.is_empty() {
                st.status_msg = "Select an installed app to delete.".to_string();
                return true;
            }
            let fname = Path::new(&st.cur_sae).file_name().and_then(|s| s.to_str()).unwrap_or(&st.cur_sae);
            let stem = strip_sae_ext(fname).to_string();
            let prompt = format!(
                "Delete '{}' from the SAE Library?\r\nAuto-Updater will remember this until you re-install or click Restore Del.",
                fname
            );
            if confirm_sae_dialog(hwnd, "Confirm Delete SAE App", &prompt) {
                match delete_sae_program(&st.sae_cfg.sae_lib_dir, &PathBuf::from(&st.cur_sae)) {
                    Ok(removed) => {
                        st.refresh(None);
                        st.status_msg = format!("Deleted {} (excluded from auto-reinstall).", removed);
                    }
                    Err(e) => st.status_msg = format!("Delete failed for {}: {}", stem, e),
                }
            } else {
                st.status_msg = format!("Cancelled deleting {}.", stem);
            }
            true
        }
        ACT_SAE_RESTORE => {
            if st.deleted_count == 0 {
                st.status_msg = "No deleted SAE apps waiting to restore.".to_string();
                return true;
            }
            match clear_deleted_apps(&st.sae_cfg.sae_lib_dir) {
                Ok(n) => {
                    st.deleted_count = 0;
                    st.status_msg = format!("Restored {} excluded slug(s); running sync...", n);
                    let rep = stackc::sae_updater::sync_all(&st.sae_cfg, true, false, false);
                    st.refresh(None);
                    st.status_msg = format!("Restored & synced ({}/{} apps ready).", rep.apps_ready, rep.apps_total);
                }
                Err(e) => st.status_msg = format!("Restore failed: {}", e),
            }
            true
        }
        ACT_SAE_SYNC_NOW => {
            if hosted_in_tray {
                sae_paused.store(false, Ordering::Relaxed);
                sae_sync_now.store(true, Ordering::Relaxed);
                st.status_msg = "Queued background SAE/SAI sync in SC Bot tray worker...".to_string();
            } else {
                let rep = stackc::sae_updater::sync_all(&st.sae_cfg, true, false, false);
                st.refresh(None);
                st.status_msg = format!(
                    "Sync complete: {}/{} runners, {}/{} apps ({:.0}ms).",
                    rep.runners_ready, rep.runners_total, rep.apps_ready, rep.apps_total, rep.elapsed_ms
                );
            }
            true
        }
        ACT_SAE_PAUSE_RESUME => {
            let next = !sae_paused.load(Ordering::Relaxed);
            sae_paused.store(next, Ordering::Relaxed);
            let _ = fs::create_dir_all(&st.sae_cfg.install_dir);
            st.status_msg = if next {
                "Paused automatic SAE updates.".to_string()
            } else {
                "Resumed automatic SAE updates.".to_string()
            };
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stackc::sae_library_ui::{calc_per_page, prettify_app_name};

    fn mk_app(path: &str, name: &str, kind: &str) -> InstalledApp {
        InstalledApp {
            path: path.to_string(),
            name: name.to_string(),
            version: "1.0".to_string(),
            kind: kind.to_string(),
            icon_bmp: None,
        }
    }

    #[test]
    fn test_sae_category_classification_and_pretty_names() {
        assert_eq!(classify_app_category(&mk_app("C:/sae/solis_drift.sae", "SolisDrift", "game")), APP_CAT_GAMES);
        assert_eq!(classify_app_category(&mk_app("C:/sae/whisker_isle.sae", "Whisker Isle 3D", "demo")), APP_CAT_GAMES);
        assert_eq!(classify_app_category(&mk_app("C:/sae/lady_dancing.sae", "lady_dancing", "studio")), APP_CAT_DEMOS);
        assert_eq!(classify_app_category(&mk_app("C:/sae/real_garden.sae", "RealGarden", "demo")), APP_CAT_DEMOS);
        assert_eq!(classify_app_category(&mk_app("C:/sae/sudoku_bs9_omega.sae", "Sudoku", "app")), APP_CAT_APPS);
        assert_eq!(prettify_app_name("lady_dancing"), "Lady Dancing");
        assert_eq!(prettify_app_name("ecstatica_hf_models"), "Ecstatica HF Models");
        assert_eq!(prettify_app_name("Bark Manor 3D"), "Bark Manor 3D");
    }

    #[test]
    fn test_sae_tab_and_library_no_pagination_overlap() {
        for h in [640, 681, 720, 900, 1080] {
            let bh = h - 82 - 10 - 244;
            let pp = calc_sae_tab_per_page(bh);
            let last_row_bottom = LIST_TOP_OFF + ((pp as i32) - 1) * ROW_STRIDE + ROW_HEIGHT;
            let pg_top = bh - 38;
            assert!(last_row_bottom < pg_top, "overlap at h={h}: {last_row_bottom} >= {pg_top}");
        }
        for h in [580, 640, 720, 900, 1080] {
            let pp = calc_per_page(h);
            let last_row_bottom = 138 + ((pp as i32) - 1) * 58 + 52;
            let pg_top = h - 68;
            assert!(last_row_bottom < pg_top, "lib overlap at h={h}: {last_row_bottom} >= {pg_top}");
        }
    }

    #[test]
    fn test_sae_tab_paging_not_reset_by_refresh_if_changed() {
        let tmp = std::env::temp_dir().join(format!("scbot_sae_tab_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir");
        let mut st = SaeTabState::create_empty();
        st.sae_cfg.sae_lib_dir = tmp.clone();
        st.per_page = 4;
        for i in 0..10 {
            st.apps.push(mk_app(&format!("C:/tmp/app_{i}.sae"), &format!("App {i}"), if i < 4 { "game" } else { "demo" }));
        }
        st.lib_fingerprint = sae_lib_fingerprint(&tmp);
        st.page = 2;
        assert!(!st.refresh_if_changed());
        assert_eq!(st.page, 2);
        let _ = fs::remove_dir_all(&tmp);
    }
}
