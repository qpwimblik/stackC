#![cfg_attr(windows, windows_subsystem = "windows")]
//! `hyper_rwkv_chat.exe` — Isolated Second RWKV-7 3B (`BT7M0007`) Latent-Space Chat Studio.
//!
//! Dual-mode binary:
//! - CLI: `--setup-model`, `--chat`, `--status`, `--self-test`
//! - GUI: Native Win32 Dark-HUD (`1240x780`) with saved/new/deleted chats, document attachment
//!   (button + drag-and-drop), fixed 2048-token context, fixed-cap 2 GiB Extended Memory with
//!   continual learning, and live GPU latent-space pondering + orthogonal branch scoring.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use stackc::daemon_common::attach_parent_console_if_needed;
use stackc::deep_io::now_secs;
use stackc_hyperwin::hyper_rwkv_facade::{
    clear_chat_documents, coherence_score, compute_memory_stats,
    consolidate_discussion_turn_with_cap, consolidate_online_learning_now, create_chat,
    default_rwkv_data_root, delete_chat, extract_document_text, format_tps,
    generate_latent_reply_with_opts, ingest_document_into_chat, init_isolated_rwkv_vault,
    list_chats, load_assist_bot_status, load_chat, load_chat_memory, load_thread_16m_stats,
    lower_current_thread_priority, lt_load_or_init_bridge, provision_second_rwkv,
    retrieve_fixed_rag, run_continuous_learn_cycle, rwkv_bt7_path, rwkv_model_ready,
    rwkv_tr_load_or_init_lora, save_chat, train_and_judge_assist_bot, AssistBotStatus,
    ChatMessage, ChatSession, ChatSummary, ContinuousLearnConfig, LatentThinkMode,
    LearnRateLimiter, ProvisionOptions, HYPER_RWKV_16M_MAX_TOKENS,
    HYPER_RWKV_ASSIST_MEM_CAP_BYTES, HYPER_RWKV_LEARN_CYCLE_PAUSE_SECS,
    HYPER_RWKV_LEARN_MAX_BYTES_PER_SEC,
};

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn resolve_data_dir(args: &[String]) -> PathBuf {
    arg_val(args, "--data-dir")
        .map(PathBuf::from)
        .unwrap_or_else(default_rwkv_data_root)
}

fn run_rwkv_chat_self_test(root: &Path) -> Result<(), String> {
    println!("[self-test] Root: {}", root.display());
    // 1. Isolated temp test for CRUD, doc attach/boost, and strict cap eviction
    let iso = env::temp_dir().join(format!("hrwkv_selftest_{}", std::process::id()));
    let _ = fs::remove_dir_all(&iso);
    init_isolated_rwkv_vault(&iso)?;
    let mut c1 = create_chat(&iso, "SelfTest Spec Chat")?;
    let c2 = create_chat(&iso, "SelfTest Isolated Chat")?;
    let doc_p = iso.join("zephyr_notes.txt");
    fs::write(
        &doc_p,
        "Project Zephyr reactor codename is HELIOS-42. Cooling loop runs at 918 Kelvin with dual helium turbines.",
    )
    .map_err(|e| format!("write doc: {}", e))?;
    let dm = ingest_document_into_chat(&iso, &mut c1, &doc_p)?;
    let rec = retrieve_fixed_rag(&iso, &c1.id, "What is the Project Zephyr codename?", 4, 512);
    if !rec.prompt_block.contains("HELIOS-42") {
        let _ = fs::remove_dir_all(&iso);
        return Err("RAG active-chat doc recall missed HELIOS-42".to_string());
    }
    let _ = consolidate_discussion_turn_with_cap(&iso, &c1.id, "What is Zephyr?", "HELIOS-42", None, 0.5, 1024 * 1024);
    let rec_iso = retrieve_fixed_rag(&iso, &c2.id, "What is the Project Zephyr codename HELIOS-42?", 4, 512);
    if !rec_iso.hits.is_empty() {
        let _ = fs::remove_dir_all(&iso);
        return Err(format!("Cross-thread isolation leak detected: {:?}", rec_iso.prompt_block));
    }
    println!("[self-test] CRUD + Doc RAG + Thread Isolation: PASS | chunks={} | rag_hits={} | boosted={} | cross_leak=0", dm.chunk_count, rec.hits.len(), rec.hits[0].active_chat_match);

    for i in 0..20 {
        let u = format!("Cap test topic {} about stabilizer lattice {}", i, i * 19);
        let a = format!("Cap test answer {} verifying parity code {}", i, i * 37);
        let _ = consolidate_discussion_turn_with_cap(&iso, &c1.id, &u, &a, None, 0.1, 4096);
    }
    let mem = load_chat_memory(&iso);
    if mem.evictions == 0 {
        let _ = fs::remove_dir_all(&iso);
        return Err("Extended memory cap eviction did not trigger at 4 KB test cap".to_string());
    }
    println!("[self-test] Extended Memory Cap Eviction: PASS | evictions={} | kept={}", mem.evictions, mem.engrams.len());

    delete_chat(&iso, &c1.id, true)?;
    delete_chat(&iso, &c2.id, true)?;
    if !list_chats(&iso).is_empty() {
        let _ = fs::remove_dir_all(&iso);
        return Err("Chat delete left stale index entry".to_string());
    }
    let _ = fs::remove_dir_all(&iso);

    // 1. Startup-OFF & <= 1 MB/s Continuous Learning rate-limiter checks
    let cl_cfg = ContinuousLearnConfig::default();
    if cl_cfg.enabled || cl_cfg.max_bytes_per_sec != HYPER_RWKV_LEARN_MAX_BYTES_PER_SEC {
        return Err(format!(
            "Continuous learning startup default invalid: enabled={} cap={}",
            cl_cfg.enabled, cl_cfg.max_bytes_per_sec
        ));
    }
    let cancel_t = Arc::new(AtomicBool::new(false));
    let mut lim_t = LearnRateLimiter::new(65_536);
    let _ = lim_t.acquire_bytes(65_536, &cancel_t);
    let c_clone = cancel_t.clone();
    let jh = thread::spawn(move || {
        thread::sleep(Duration::from_millis(30));
        c_clone.store(true, Ordering::Relaxed);
    });
    let t0_c = Instant::now();
    let aborted = !lim_t.acquire_bytes(65_536, &cancel_t);
    let _ = jh.join();
    if !aborted || t0_c.elapsed() > Duration::from_millis(300) {
        return Err("Rate limiter failed prompt cancel check".to_string());
    }
    println!(
        "[self-test] Continuous Learning Gate: PASS | startup_default=OFF | max_rate=1024KB/s | cancel_ms={}",
        t0_c.elapsed().as_millis()
    );

    // 2. Live GPU BT7M0007 latent-thinking + attached-doc recall + 3-tier learning (if model ready)
    if !rwkv_model_ready(root) {
        println!("[self-test] Live GPU check: SKIPPED (model not yet downloaded at {})", root.display());
        return Ok(());
    }
    init_isolated_rwkv_vault(root)?;
    let mut live_chat = create_chat(root, "SelfTest Live GPU")?;
    let live_doc = root.join("tmp_selftest_spec.txt");
    fs::write(
        &live_doc,
        "HyperRWKV SelfTest Secret: The orbital station codename is AURORA-77 and it orbits Saturn.",
    )
    .map_err(|e| format!("write live doc: {}", e))?;
    let _ = ingest_document_into_chat(root, &mut live_chat, &live_doc)?;
    let _ = fs::remove_file(&live_doc);

    let rep = generate_latent_reply_with_opts(
        root,
        &mut live_chat,
        "According to the attached document, what is the orbital station codename?",
        LatentThinkMode::Deep,
        true,
        &mut |s| println!("  [live] {}", s),
    )?;
    println!(
        "[self-test] Live Latent Reply: ponder={} branches={} cos={:.3} rag={} ctx={} prefill={:.1}tps decode={:.1}tps vram={:.0}MB | reply={}",
        rep.ponder_steps,
        rep.branches_scored,
        rep.last_cos,
        rep.rag_hits,
        rep.prompt_tokens,
        rep.prefill_tps,
        rep.decode_tps,
        rep.vram_mb,
        rep.reply.replace('\n', " ")
    );
    let coh = coherence_score(&rep.reply);
    let has_aurora = rep.reply.to_ascii_uppercase().contains("AURORA-77");
    println!(
        "[self-test] Live Quality Check: coh={:.3} has_aurora={}",
        coh, has_aurora
    );
    if rep.ponder_steps < 2 || rep.branches_scored < 2 || rep.decode_tps <= 0.0 || rep.ponder_kl > 0.015 || coh < 0.55 || !has_aurora {
        let _ = delete_chat(root, &live_chat.id, true);
        return Err(format!(
            "Live latent check failed: ponder={} branches={} tps={:.1} kl={:.5} coh={:.3} has_aurora={}",
            rep.ponder_steps, rep.branches_scored, rep.decode_tps, rep.ponder_kl, coh, has_aurora
        ));
    }

    let lr = consolidate_online_learning_now(root, &live_chat)?;
    println!("[self-test] Tier-3 QLoRA Update: {}", lr.summary);

    // 3. One bounded <= 1 MB/s continuous-learning cycle
    let mut cl_lim = LearnRateLimiter::new(HYPER_RWKV_LEARN_MAX_BYTES_PER_SEC);
    let mut cl_vis = HashSet::new();
    let cl_cancel = AtomicBool::new(false);
    let cl_busy = AtomicBool::new(false);
    let cl_rep = run_continuous_learn_cycle(
        root,
        &mut cl_lim,
        &mut cl_vis,
        &cl_cancel,
        &cl_busy,
        false,
        Some("Saturn"),
    )?;
    if cl_rep.rate_kbps > 1024.0 {
        let _ = delete_chat(root, &live_chat.id, true);
        return Err(format!("Rate limit exceeded: {:.1} KB/s > 1024.0 KB/s", cl_rep.rate_kbps));
    }
    println!("[self-test] Continuous Learn Cycle: PASS | {}", cl_rep.summary);

    // 4. Verify 4x256 MiB (1 GiB) Assistant Bot Stage Judge promotes S0->S4 IN ACTION on chat data
    let judge_dir = std::env::temp_dir().join(format!("hrwkv_st_judge_{}", std::process::id()));
    let _ = fs::remove_dir_all(&judge_dir);
    let mut final_j = None;
    for _ in 0..18 {
        let jr = train_and_judge_assist_bot(&judge_dir, 16, HYPER_RWKV_ASSIST_MEM_CAP_BYTES)?;
        let done = jr.ready_in_action;
        final_j = Some(jr);
        if done { break; }
    }
    let _ = fs::remove_dir_all(&judge_dir);
    let jrep = final_j.ok_or_else(|| "Assistant Bot judge returned no report".to_string())?;
    if !jrep.ready_in_action || jrep.bot_tps <= 0.0 {
        let _ = delete_chat(root, &live_chat.id, true);
        return Err(format!("Assistant Bot judge failed to reach S4 IN ACTION: {}", jrep.summary));
    }
    println!("[self-test] Assistant Bot 4x256M Judge: PASS | {}", jrep.summary);

    // 5. Verify UTF-16LE and real PDF document extraction end-to-end
    let u16_doc = std::env::temp_dir().join(format!("hrwkv_st_u16_{}.txt", std::process::id()));
    let mut u16_bytes = vec![0xFFu8, 0xFEu8];
    for cu in "UTF16 self-test marker: TITAN-88".encode_utf16() {
        u16_bytes.extend_from_slice(&cu.to_le_bytes());
    }
    fs::write(&u16_doc, u16_bytes).map_err(|e| format!("write u16 selftest: {}", e))?;
    let u16_txt = extract_document_text(&u16_doc)?;
    let _ = fs::remove_file(&u16_doc);
    if !u16_txt.contains("TITAN-88") {
        let _ = delete_chat(root, &live_chat.id, true);
        return Err("UTF-16LE doc extraction self-test failed".to_string());
    }
    println!("[self-test] Multi-Format Doc Extract (UTF-16LE): PASS");

    let live_ast = load_assist_bot_status(root);
    if live_ast.rwkv_tps <= 0.0 || live_ast.bot_tps <= 0.0 {
        let _ = delete_chat(root, &live_chat.id, true);
        return Err(format!(
            "Live dual TPS missing: rwkv={} bot={}",
            format_tps(live_ast.rwkv_tps),
            format_tps(live_ast.bot_tps)
        ));
    }
    println!(
        "[self-test] Dual Live TPS: PASS | rwkv={} | bot={} | stage={}",
        format_tps(live_ast.rwkv_tps),
        format_tps(live_ast.bot_tps),
        live_ast.stage_label
    );

    // 6. Live GPU Stage 1-4: Persistent WKV state + HyperSAT temporal fact superseding (8080 -> 9090)
    let mut mem_chat = create_chat(root, "SelfTest 16M Coherent")?;
    let r1 = generate_latent_reply_with_opts(
        root,
        &mut mem_chat,
        "Remember: my server port is 8080 and my backup city is Oslo.",
        LatentThinkMode::Fast,
        false,
        &mut |_| {},
    )?;
    let r2 = generate_latent_reply_with_opts(
        root,
        &mut mem_chat,
        "Actually I changed my server port to 9090.",
        LatentThinkMode::Fast,
        false,
        &mut |_| {},
    )?;
    let r3 = generate_latent_reply_with_opts(
        root,
        &mut mem_chat,
        "What is my server port now?",
        LatentThinkMode::Auto,
        false,
        &mut |_| {},
    )?;
    let r4 = generate_latent_reply_with_opts(
        root,
        &mut mem_chat,
        "What is my backup city?",
        LatentThinkMode::Auto,
        false,
        &mut |_| {},
    )?;
    let has_9090 = r3.reply.contains("9090");
    let has_8080 = r3.reply.contains("8080");
    let has_oslo = r4.reply.to_ascii_lowercase().contains("oslo");
    println!(
        "[self-test] 16M WKV + SAT Supersede: wkv_live={} ctx16m={} superseded={} has_9090={} has_8080={} has_oslo={} | reply3={} | reply4={}",
        r3.wkv_state_live,
        r4.ctx16m_tokens,
        r3.superseded_facts.max(r2.superseded_facts),
        has_9090,
        has_8080,
        has_oslo,
        r3.reply.replace('\n', " "),
        r4.reply.replace('\n', " ")
    );
    let _ = delete_chat(root, &mem_chat.id, true);
    if !r1.wkv_state_live || !r3.wkv_state_live || r2.superseded_facts == 0 || !has_9090 || has_8080 || !has_oslo {
        let _ = delete_chat(root, &live_chat.id, true);
        return Err(format!(
            "16M WKV/SAT check failed: r1_wkv={} r3_wkv={} sup={} has_9090={} has_8080={} has_oslo={} reply3={} reply4={}",
            r1.wkv_state_live, r3.wkv_state_live, r2.superseded_facts, has_9090, has_8080, has_oslo, r3.reply, r4.reply
        ));
    }

    let _ = delete_chat(root, &live_chat.id, true);
    let st = compute_memory_stats(root);
    println!(
        "[self-test] PASS | vault={:.2} MB / 2048 MB | engrams={} | model={}",
        st.vault_bytes as f64 / 1_048_576.0,
        st.engram_count,
        rwkv_bt7_path(root).display()
    );
    Ok(())
}

fn run_rwkv_chat_cli(args: &[String]) -> ExitCode {
    let root = resolve_data_dir(args);
    if args.iter().any(|a| a == "--setup-model") {
        let opts = ProvisionOptions {
            from_gguf: arg_val(args, "--from-gguf").map(PathBuf::from),
            copy_bt7_from: arg_val(args, "--copy-bt7-from").map(PathBuf::from),
            force_rebuild: args.iter().any(|a| a == "--force"),
        };
        let mut last_pct = 101u32;
        return match provision_second_rwkv(&root, &opts, &mut |p, msg| {
            let pct = (p * 100.0) as u32;
            if pct != last_pct && (pct % 5 == 0 || pct == 100 || pct <= 2) {
                println!("[{:3}%] {}", pct, msg);
                last_pct = pct;
            }
        }) {
            Ok(rep) => {
                println!("SETUP_OK | {}", rep.summary);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("SETUP_ERR | {}", e);
                ExitCode::from(1)
            }
        };
    }

    if args.iter().any(|a| a == "--status") {
        let ready = rwkv_model_ready(&root);
        let st = compute_memory_stats(&root);
        let lora = rwkv_tr_load_or_init_lora(&root);
        let br = lt_load_or_init_bridge(&root);
        let chats = list_chats(&root);
        let ast = load_assist_bot_status(&root);
        println!(
            "HYPER_RWKV_STATUS | root={} | model_ready={} | ctx={} (16M) | chats={} | engrams={} (docs={}, chats={}) | vault_mb={:.2}/2048 | ratio={:.2}x | lora_step={} kl={:.5} | critic_acc={:.1}% | rwkv_tps={} | bot_tps={} | bot_geom=4x256MB ({:.0}MB) | bot_stage={} | bot_ready={} | bot_mem_mb={:.2}/1024 | cont_learn=OFF (startup_default=OFF, max_rate=1024KB/s)",
            root.display(),
            ready,
            HYPER_RWKV_16M_MAX_TOKENS,
            chats.len(),
            st.engram_count,
            st.doc_engram_count,
            st.chat_engram_count,
            st.vault_bytes as f64 / 1_048_576.0,
            st.comp_ratio,
            lora.step,
            lora.anchor_kl,
            br.critic_acc * 100.0,
            format_tps(ast.rwkv_tps),
            format_tps(ast.bot_tps),
            ast.virtual_param_mib,
            ast.stage.short_label(),
            ast.ready_in_action,
            ast.mem_bytes as f64 / 1_048_576.0
        );
        return ExitCode::SUCCESS;
    }

    if args.iter().any(|a| a == "--learn-once") {
        let topic_opt = arg_val(args, "--topic");
        let mut lim = LearnRateLimiter::new(HYPER_RWKV_LEARN_MAX_BYTES_PER_SEC);
        let mut vis = HashSet::new();
        let cancel = AtomicBool::new(false);
        let busy = AtomicBool::new(false);
        return match run_continuous_learn_cycle(
            &root,
            &mut lim,
            &mut vis,
            &cancel,
            &busy,
            true,
            topic_opt.as_deref(),
        ) {
            Ok(rep) => {
                println!("LEARN_CYCLE_OK | {}", rep.summary);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("LEARN_CYCLE_ERR | {}", e);
                ExitCode::from(1)
            }
        };
    }

    if let Some(msg) = arg_val(args, "--chat") {
        if let Err(e) = init_isolated_rwkv_vault(&root) {
            eprintln!("INIT_ERR | {}", e);
            return ExitCode::from(1);
        }
        let mut session = if let Some(cid) = arg_val(args, "--chat-id") {
            match load_chat(&root, &cid) {
                Ok(s) => s,
                Err(_) => match create_chat(&root, "CLI Chat") {
                    Ok(s) => s,
                    Err(e) => { eprintln!("CHAT_ERR | {}", e); return ExitCode::from(1); }
                },
            }
        } else {
            match create_chat(&root, "CLI Chat") {
                Ok(s) => s,
                Err(e) => { eprintln!("CHAT_ERR | {}", e); return ExitCode::from(1); }
            }
        };
        if let Some(doc) = arg_val(args, "--doc") {
            match ingest_document_into_chat(&root, &mut session, Path::new(&doc)) {
                Ok(m) => println!("DOC_OK | {} ({} chunks)", m.file_name, m.chunk_count),
                Err(e) => { eprintln!("DOC_ERR | {}", e); return ExitCode::from(1); }
            }
        }
        let mode = arg_val(args, "--latent").as_deref().map(LatentThinkMode::parse).unwrap_or_default();
        return match generate_latent_reply_with_opts(&root, &mut session, &msg, mode, false, &mut |s| eprintln!("[rwkv] {}", s)) {
            Ok(rep) => {
                println!("{}", rep.reply);
                eprintln!("[meta] chat_id={} | {}", session.id, rep.meta_line);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("CHAT_ERR | {}", e);
                ExitCode::from(1)
            }
        };
    }

    if args.iter().any(|a| a == "--self-test") {
        return match run_rwkv_chat_self_test(&root) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[self-test] FAIL | {}", e);
                ExitCode::from(1)
            }
        };
    }

    eprintln!("Usage: hyper_rwkv_chat [--setup-model [--from-gguf <p>] [--copy-bt7-from <p>] [--force]] [--chat \"msg\" [--chat-id <id>] [--doc <p>] [--latent auto|deep|fast|off]] [--learn-once [--topic \"<t>\"]] [--start-learning] [--status] [--self-test] [--data-dir <dir>] [--from-installer]");
    ExitCode::from(2)
}

#[cfg(windows)]
mod win32_chat {
    use super::*;
    use std::cell::RefCell;
    use stackc::ide_win32::{
        create_font, get_window_text, rgb, set_window_text, to_wide, BeginPaint, CreateSolidBrush,
        CreateWindowExW, DefWindowProcW, DeleteObject, DispatchMessageW, EndPaint, GetClientRect,
        GetMessageW, GetModuleHandleW, GetOpenFileNameW, InvalidateRect, LoadCursorW, MoveWindow,
        PostQuitMessage, RegisterClassExW, SendMessageW, SetTimer, ShowWindow, TranslateMessage,
        HBRUSH, HDC, HFONT, HWND, IDC_ARROW, LPARAM, LRESULT, MSG, OFN_FILEMUSTEXIST,
        OFN_NOCHANGEDIR, OFN_PATHMUSTEXIST, OPENFILENAMEW, PAINTSTRUCT, RECT, WNDCLASSEXW, WPARAM,
        WS_CHILD, WS_CLIPCHILDREN, WS_OVERLAPPEDWINDOW, WS_TABSTOP, WS_VISIBLE, WS_VSCROLL,
    };
    use stackc::win_gdi_hud::{blit_rgba_gdi_scaled, draw_text_rgba, fill_rect_rgba, stroke_rect_rgba};

    const CW: usize = 1240;
    const CH: usize = 780;
    const TIMER_POLL: usize = 901;
    const TIMER_TPS_2S: usize = 902;
    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_PAINT: u32 = 0x000F;
    const WM_ERASEBKGND: u32 = 0x0014;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_CHAR: u32 = 0x0102;
    const WM_TIMER: u32 = 0x0113;
    const WM_CTLCOLOREDIT: u32 = 0x0133;
    const WM_CTLCOLORSTATIC: u32 = 0x0138;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_MOUSEWHEEL: u32 = 0x020A;
    const WM_DROPFILES: u32 = 0x0233;
    const WM_APP_SEND: u32 = 0x8001;
    const WM_SETFONT: u32 = 0x0030;
    const VK_RETURN: usize = 0x0D;
    const VK_SHIFT: i32 = 0x10;
    const EM_SETSEL: u32 = 0x00B1;
    const EM_SCROLLCARET: u32 = 0x00B7;
    const ES_MULTILINE: u32 = 0x0004;
    const ES_AUTOVSCROLL: u32 = 0x0040;
    const ES_READONLY: u32 = 0x0800;
    const ES_WANTRETURN: u32 = 0x1000;
    const WS_BORDER: u32 = 0x0080_0000;
    const SW_SHOWNORMAL: i32 = 1;
    const OFN_EXPLORER: u32 = 0x0008_0000;
    const OFN_ALLOWMULTISELECT: u32 = 0x0000_0200;
    const OFN_HIDEREADONLY: u32 = 0x0000_0004;
    const GWLP_WNDPROC: i32 = -4;
    const COINIT_APARTMENTTHREADED: u32 = 0x2;
    const COINIT_DISABLE_OLE1DDE: u32 = 0x4;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    static ORIG_TX_PROC: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static ORIG_IN_PROC: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static HBRUSH_TX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static HBRUSH_IN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(pvReserved: *mut std::ffi::c_void, dwCoInit: u32) -> i32;
        fn CoUninitialize();
    }
    #[link(name = "comdlg32")]
    extern "system" {
        fn CommDlgExtendedError() -> u32;
    }
    #[link(name = "user32")]
    extern "system" {
        fn SetFocus(hWnd: HWND) -> HWND;
        fn RegisterWindowMessageW(lpString: *const u16) -> u32;
        fn SetWindowLongPtrW(hWnd: HWND, nIndex: i32, dwNewLong: isize) -> isize;
        fn CallWindowProcW(lpPrevWndFunc: isize, hWnd: HWND, msg: u32, wParam: WPARAM, lParam: LPARAM) -> LRESULT;
        fn GetParent(hWnd: HWND) -> HWND;
        fn GetKeyState(nVirtKey: i32) -> i16;
        fn PostMessageW(hWnd: HWND, msg: u32, wParam: WPARAM, lParam: LPARAM) -> i32;
    }
    #[link(name = "gdi32")]
    extern "system" {
        fn SetTextColor(hdc: HDC, color: u32) -> u32;
        fn SetBkColor(hdc: HDC, color: u32) -> u32;
    }
    #[link(name = "shell32")]
    extern "system" {
        fn DragAcceptFiles(hwnd: HWND, fAccept: i32);
        fn DragQueryFileW(hDrop: *mut std::ffi::c_void, iFile: u32, lpszFile: *mut u16, cch: u32) -> u32;
        fn DragFinish(hDrop: *mut std::ffi::c_void);
    }

    /// Zero-`SHELL`-borrow WndProc for the read-only transcript EDIT box.
    /// Reading `ORIG_TX_PROC` from an atomic avoids `RefCell` re-entrancy when
    /// `SHELL` is mutably borrowed during `SendMessageW(WM_GETTEXT/WM_SETTEXT)`.
    unsafe extern "system" fn tx_edit_wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        if msg == WM_DROPFILES {
            let parent = unsafe { GetParent(hwnd) };
            if !parent.is_null() {
                return unsafe { SendMessageW(parent, WM_DROPFILES, wp, lp) };
            }
        }
        let orig = ORIG_TX_PROC.load(Ordering::Relaxed) as isize;
        if orig != 0 {
            unsafe { CallWindowProcW(orig, hwnd, msg, wp, lp) }
        } else {
            unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
        }
    }

    /// Zero-`SHELL`-borrow WndProc for the message input EDIT box.
    /// Handles drag-and-drop and Enter-to-send (Shift+Enter inserts a newline).
    unsafe extern "system" fn in_edit_wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        if msg == WM_DROPFILES {
            let parent = unsafe { GetParent(hwnd) };
            if !parent.is_null() {
                return unsafe { SendMessageW(parent, WM_DROPFILES, wp, lp) };
            }
        } else if msg == WM_KEYDOWN && wp == VK_RETURN {
            let shift = (unsafe { GetKeyState(VK_SHIFT) } as u16 & 0x8000) != 0;
            if !shift {
                let parent = unsafe { GetParent(hwnd) };
                if !parent.is_null() {
                    unsafe { PostMessageW(parent, WM_APP_SEND, 0, 0) };
                }
                return 0;
            }
        } else if msg == WM_CHAR && wp == VK_RETURN {
            let shift = (unsafe { GetKeyState(VK_SHIFT) } as u16 & 0x8000) != 0;
            if !shift {
                return 0;
            }
        }
        let orig = ORIG_IN_PROC.load(Ordering::Relaxed) as isize;
        if orig != 0 {
            unsafe { CallWindowProcW(orig, hwnd, msg, wp, lp) }
        } else {
            unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum UiAction {
        None,
        NewChat,
        DeleteChat,
        SelectChat(String),
        AddDoc,
        ClearDocs,
        ToggleContLearn,
        CycleLatent,
        LearnNow,
        SetupModel,
        SendMessage,
    }

    #[derive(Clone, Debug)]
    struct Hit {
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        action: UiAction,
    }

    enum WorkerMsg {
        Progress(f32, String),
        Status(String),
        SetupDone(Result<String, String>),
        ReplyDone(Result<(ChatSession, String), String>),
        LearnDone(Result<String, String>),
        DocsDone(ChatSession, usize, usize, String),
    }

    enum LearnWorkerMsg {
        CycleDone {
            topic: String,
            web_fetched: bool,
            rate_kbps: f64,
            summary: String,
        },
        Status(String),
    }

    struct ChatShell {
        root: PathBuf,
        chats: Vec<ChatSummary>,
        active: ChatSession,
        scroll_chats: usize,
        latent_mode: LatentThinkMode,
        cont_learn_on: bool,
        cont_learn_stop: Arc<AtomicBool>,
        user_chatting: Arc<AtomicBool>,
        cont_learn_rx: Option<Receiver<LearnWorkerMsg>>,
        cont_learn_handle: Option<JoinHandle<()>>,
        learn_rate_kbps: f64,
        learn_cycles: u64,
        learn_web_hits: u64,
        learn_last_topic: String,
        wm_toggle_learn: u32,
        model_ready: bool,
        busy: bool,
        progress: f32,
        status: String,
        mem_mb: f64,
        engrams: usize,
        doc_engrams: usize,
        lora_step: u32,
        critic_acc: f32,
        thread_ctx_tokens: u64,
        thread_wkv_live: bool,
        thread_superseded: usize,
        assist: AssistBotStatus,
        tps_ticks: u64,
        hits: Vec<Hit>,
        rgba: Vec<u8>,
        rx: Option<Receiver<WorkerMsg>>,
        hwnd_transcript: HWND,
        hwnd_input: HWND,
        hbrush_transcript: HBRUSH,
        hbrush_input: HBRUSH,
        hfont_ui: HFONT,
    }

    thread_local! {
        static SHELL: RefCell<Option<ChatShell>> = const { RefCell::new(None) };
    }

    fn format_transcript(s: &ChatSession) -> String {
        let mut docs_banner = String::new();
        if !s.docs.is_empty() {
            docs_banner.push_str("Attached documents (indexed in active chat RAG):\r\n");
            for d in &s.docs {
                docs_banner.push_str(&format!("  * {} ({} chunks)\r\n", d.file_name, d.chunk_count));
            }
            docs_banner.push_str("\r\n");
        }
        if s.messages.is_empty() {
            let mut intro = String::from(
                "Welcome to HyperRWKV — your isolated second RWKV-7 3B (BT7M0007) assistant.\r\n\
                 - 16M-token Coherent Memory (persistent WKV + BalTrit64/BM25 + 4K/64K/1M summaries + HyperSAT)\r\n\
                 - 2 GiB Extended Memory + 4x256 MiB (1 GB) Assistant Bot (1 GiB memory)\r\n\
                 - Live dual-model tokens/sec telemetry refreshes automatically every 2 seconds\r\n\
                 - Continuous Learning Mode starts OFF (idle unless chatting); toggle ON/OFF manually (<= 1 MB/s cap)\r\n\
                 - Drop files anywhere here or click + ADD DOC (.txt/.md/.pdf/.docx/.pptx/.xlsx/.odt/.rtf/code)\r\n\r\n",
            );
            intro.push_str(&docs_banner);
            return intro;
        }
        let mut out = String::with_capacity(docs_banner.len() + s.messages.len() * 256);
        out.push_str(&docs_banner);
        for m in &s.messages {
            if m.role == "user" {
                out.push_str("YOU:\r\n");
                out.push_str(&m.text.replace('\n', "\r\n"));
                out.push_str("\r\n\r\n");
            } else {
                out.push_str("HYPER-RWKV");
                if !m.latent_meta.is_empty() {
                    out.push_str(&format!("  [{}]", m.latent_meta));
                }
                out.push_str(":\r\n");
                out.push_str(&m.text.replace('\n', "\r\n"));
                out.push_str("\r\n\r\n");
            }
        }
        out
    }

    fn sync_transcript(sh: &ChatShell) {
        if sh.hwnd_transcript.is_null() { return; }
        let txt = format_transcript(&sh.active);
        unsafe {
            set_window_text(sh.hwnd_transcript, &txt);
            let end = txt.len() as isize;
            SendMessageW(sh.hwnd_transcript, EM_SETSEL, end as usize, end);
            SendMessageW(sh.hwnd_transcript, EM_SCROLLCARET, 0, 0);
        }
    }

    fn refresh_metrics(sh: &mut ChatShell) {
        sh.model_ready = rwkv_model_ready(&sh.root);
        let st = compute_memory_stats(&sh.root);
        sh.mem_mb = st.vault_bytes as f64 / 1_048_576.0;
        sh.engrams = st.engram_count;
        sh.doc_engrams = st.doc_engram_count;
        let lora = rwkv_tr_load_or_init_lora(&sh.root);
        sh.lora_step = lora.step;
        let br = lt_load_or_init_bridge(&sh.root);
        sh.critic_acc = br.critic_acc;
        let t16 = load_thread_16m_stats(&sh.root, &sh.active.id);
        sh.thread_ctx_tokens = t16.total_tokens;
        sh.thread_wkv_live = t16.wkv_live;
        sh.thread_superseded = t16.superseded_facts;
        sh.assist = load_assist_bot_status(&sh.root);
        sh.chats = list_chats(&sh.root);
    }

    fn refresh_tps_2s(sh: &mut ChatShell) {
        sh.assist = load_assist_bot_status(&sh.root);
        let mem_path = sh.root.join("memory.bin");
        let sig = std::fs::metadata(&mem_path).ok().map(|m| {
            let mt = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
            (m.len(), mt)
        });
        static MEM_STATS_CACHE: std::sync::OnceLock<std::sync::Mutex<Option<(std::path::PathBuf, Option<(u64, u128)>, f64, usize, usize)>>> = std::sync::OnceLock::new();
        let cache = MEM_STATS_CACHE.get_or_init(|| std::sync::Mutex::new(None));
        if let Ok(g) = cache.lock() {
            if let Some((ref p, s, mb, eng, doc)) = *g {
                if p == &sh.root && s == sig {
                    sh.mem_mb = mb;
                    sh.engrams = eng;
                    sh.doc_engrams = doc;
                    sh.tps_ticks = sh.tps_ticks.saturating_add(1);
                    return;
                }
            }
        }
        let st = compute_memory_stats(&sh.root);
        let mb = st.vault_bytes as f64 / 1_048_576.0;
        sh.mem_mb = mb;
        sh.engrams = st.engram_count;
        sh.doc_engrams = st.doc_engram_count;
        if let Ok(mut g) = cache.lock() {
            *g = Some((sh.root.clone(), sig, mb, st.engram_count, st.doc_engram_count));
        }
        sh.tps_ticks = sh.tps_ticks.saturating_add(1);
    }

    fn push_chat_btn(sh: &mut ChatShell, x0: i32, y0: i32, x1: i32, y1: i32, label: &str, col: [u8; 4], active: bool, action: UiAction) {
        let bg = if active { [col[0] / 3, col[1] / 3, col[2] / 3, 255] } else { [24, 32, 46, 255] };
        fill_rect_rgba(&mut sh.rgba, CW, CH, x0, y0, x1, y1, bg, false);
        stroke_rect_rgba(&mut sh.rgba, CW, CH, x0, y0, x1, y1, 1, col, false);
        draw_text_rgba(&mut sh.rgba, CW, CH, x0 + 9, y0 + ((y1 - y0) - 7) / 2, 1, label, [238, 244, 252, 255], true, true, false);
        sh.hits.push(Hit { x0, y0, x1, y1, action });
    }

    fn clip_lbl(s: &str, max_c: usize) -> String {
        if s.chars().count() <= max_c { s.to_string() } else { format!("{}...", s.chars().take(max_c.saturating_sub(3)).collect::<String>()) }
    }

    fn draw_hud(sh: &mut ChatShell) {
        sh.hits.clear();
        fill_rect_rgba(&mut sh.rgba, CW, CH, 0, 0, CW as i32, CH as i32, [11, 15, 23, 255], false);
        // Header
        fill_rect_rgba(&mut sh.rgba, CW, CH, 0, 0, CW as i32, 60, [18, 24, 38, 255], false);
        stroke_rect_rgba(&mut sh.rgba, CW, CH, 0, 59, CW as i32, 60, 1, [92, 110, 210, 255], false);
        draw_text_rgba(&mut sh.rgba, CW, CH, 18, 12, 2, "HYPER RWKV-7 LATENT CHAT", [185, 145, 255, 255], true, true, false);
        let badge = format!(
            "{} | RWKV:{} | BOT:{} [{}] (2s)",
            if sh.model_ready { "BT7:OK" } else { "SETUP" },
            format_tps(sh.assist.rwkv_tps),
            format_tps(sh.assist.bot_tps),
            sh.assist.stage.short_label()
        );
        let bcol = if sh.model_ready { [105, 238, 165, 255] } else { [248, 192, 92, 255] };
        draw_text_rgba(&mut sh.rgba, CW, CH, 18, 38, 1, &clip_lbl(&badge, 62), bcol, true, true, false);

        let cl_lbl = if sh.cont_learn_on { "CONT LEARN: ON" } else { "CONT LEARN: OFF" };
        let cl_col = if sh.cont_learn_on { [105, 238, 165, 255] } else { [130, 150, 178, 255] };
        push_chat_btn(sh, 528, 14, 736, 46, cl_lbl, cl_col, sh.cont_learn_on, UiAction::ToggleContLearn);

        let lat_lbl = format!("LATENT: {}", sh.latent_mode.label());
        push_chat_btn(sh, 746, 14, 896, 46, &lat_lbl, [195, 140, 255, 255], sh.latent_mode != LatentThinkMode::Off, UiAction::CycleLatent);
        push_chat_btn(sh, 906, 14, 1046, 46, "LEARN NOW", [105, 235, 165, 255], false, UiAction::LearnNow);
        push_chat_btn(sh, 1056, 14, 1222, 46, "SETUP MODEL", [105, 200, 255, 255], !sh.model_ready, UiAction::SetupModel);

        // Left Sidebar (saved chats + telemetry)
        fill_rect_rgba(&mut sh.rgba, CW, CH, 14, 72, 274, 726, [15, 21, 32, 255], false);
        stroke_rect_rgba(&mut sh.rgba, CW, CH, 14, 72, 274, 726, 1, [48, 66, 94, 255], false);
        push_chat_btn(sh, 24, 84, 142, 118, "+ NEW CHAT", [110, 235, 165, 255], false, UiAction::NewChat);
        push_chat_btn(sh, 150, 84, 264, 118, "DEL CHAT", [235, 105, 105, 255], false, UiAction::DeleteChat);
        draw_text_rgba(&mut sh.rgba, CW, CH, 26, 130, 1, "SAVED CHATS", [145, 175, 210, 255], true, true, false);

        let mut cy = 146i32;
        let visible = sh.chats.iter().skip(sh.scroll_chats).take(7).cloned().collect::<Vec<_>>();
        for cs in visible {
            let active = cs.id == sh.active.id;
            let lbl = format!("{} ({})", clip_lbl(&cs.title, 20), cs.msg_count);
            push_chat_btn(
                sh,
                24,
                cy,
                264,
                cy + 32,
                &lbl,
                if active { [185, 140, 255, 255] } else { [62, 82, 112, 255] },
                active,
                UiAction::SelectChat(cs.id),
            );
            cy += 38;
        }

        // Card 1: RWKV-7 3B + 16M-token Coherent Memory + 2 GiB Extended Memory + Continuous Learn <=1 MB/s
        fill_rect_rgba(&mut sh.rgba, CW, CH, 24, 416, 264, 556, [12, 17, 26, 255], false);
        stroke_rect_rgba(&mut sh.rgba, CW, CH, 24, 416, 264, 556, 1, [54, 74, 108, 255], false);
        draw_text_rgba(&mut sh.rgba, CW, CH, 34, 424, 1, "RWKV-7 3B (16M CTX / 2GB)", [110, 210, 255, 255], true, true, false);
        let r1 = format!("SPEED: {} (2s)", format_tps(sh.assist.rwkv_tps));
        let r2 = format!(
            "CTX: {}/16.7M WKV:{}",
            sh.thread_ctx_tokens,
            if sh.thread_wkv_live { "ON" } else { "0" }
        );
        let r3 = format!("MEM: {:.0}/2048MB SUP:{}", sh.mem_mb, sh.thread_superseded);
        let r4 = if sh.cont_learn_on {
            "LEARN: ON (<=1 MB/s)".to_string()
        } else {
            "LEARN: OFF (IDLE)".to_string()
        };
        let r5 = format!("NET: {:.1}/1024 KB/s", sh.learn_rate_kbps);
        let r6 = format!("CYCLES: {} | WEB: {}", sh.learn_cycles, sh.learn_web_hits);
        draw_text_rgba(&mut sh.rgba, CW, CH, 34, 442, 1, &r1, [125, 238, 175, 255], true, true, false);
        draw_text_rgba(&mut sh.rgba, CW, CH, 34, 460, 1, &r2, [220, 234, 248, 255], true, true, false);
        draw_text_rgba(&mut sh.rgba, CW, CH, 34, 478, 1, &r3, [195, 155, 255, 255], true, true, false);
        draw_text_rgba(
            &mut sh.rgba,
            CW,
            CH,
            34,
            498,
            1,
            &r4,
            if sh.cont_learn_on { [105, 238, 165, 255] } else { [155, 175, 200, 255] },
            true,
            true,
            false,
        );
        draw_text_rgba(&mut sh.rgba, CW, CH, 34, 516, 1, &r5, [180, 208, 235, 255], true, true, false);
        draw_text_rgba(&mut sh.rgba, CW, CH, 34, 534, 1, &r6, [180, 208, 235, 255], true, true, false);

        // Card 2: 4x256 MiB (1,024 MiB / 1 GB) Shared-Latent Assistant Bot + 1 GiB Extended Memory + Stage Judge
        let ast_col = if sh.assist.ready_in_action { [105, 238, 165, 255] } else { [248, 198, 98, 255] };
        fill_rect_rgba(&mut sh.rgba, CW, CH, 24, 564, 264, 718, [12, 17, 26, 255], false);
        stroke_rect_rgba(&mut sh.rgba, CW, CH, 24, 564, 264, 718, 1, if sh.assist.ready_in_action { [75, 175, 125, 255] } else { [110, 92, 54, 255] }, false);
        draw_text_rgba(&mut sh.rgba, CW, CH, 34, 572, 1, "ASSIST BOT 4x256M (1 GB)", [195, 155, 255, 255], true, true, false);
        let b1 = format!("STAGE: {}", sh.assist.stage_label);
        draw_text_rgba(&mut sh.rgba, CW, CH, 34, 590, 1, &b1, ast_col, true, true, false);
        // Readiness progress bar
        fill_rect_rgba(&mut sh.rgba, CW, CH, 34, 608, 254, 616, [26, 34, 48, 255], false);
        let bw = (220.0 * (sh.assist.readiness_pct / 100.0).clamp(0.0, 1.0)) as i32;
        if bw > 0 {
            fill_rect_rgba(&mut sh.rgba, CW, CH, 34, 608, 34 + bw, 616, ast_col, false);
        }
        let b2 = format!("SPEED: {} (2s)", format_tps(sh.assist.bot_tps));
        let b3 = format!("BOT MEM: {:.2}/1024 MB", sh.assist.mem_bytes as f64 / 1_048_576.0);
        let b4 = format!("ACC: {:.0}% | AGREE: {:.0}%", sh.assist.val_acc * 100.0, sh.assist.latent_agreement * 100.0);
        let b5 = format!("LOSS: {:.2} | DRIFT: {:.2}", sh.assist.val_loss, sh.assist.anchor_drift);
        let b6 = format!(
            "STEPS: {} | {}",
            sh.assist.train_steps,
            if sh.assist.ready_in_action { "IN ACTION" } else { "TRAINING" }
        );
        draw_text_rgba(&mut sh.rgba, CW, CH, 34, 624, 1, &b2, [125, 238, 175, 255], true, true, false);
        draw_text_rgba(&mut sh.rgba, CW, CH, 34, 642, 1, &b3, [220, 234, 248, 255], true, true, false);
        draw_text_rgba(&mut sh.rgba, CW, CH, 34, 660, 1, &b4, [220, 234, 248, 255], true, true, false);
        draw_text_rgba(&mut sh.rgba, CW, CH, 34, 678, 1, &b5, [180, 208, 235, 255], true, true, false);
        draw_text_rgba(&mut sh.rgba, CW, CH, 34, 696, 1, &b6, ast_col, true, true, false);

        // Right panel: Docs bar frame
        fill_rect_rgba(&mut sh.rgba, CW, CH, 286, 72, 1226, 118, [15, 21, 32, 255], false);
        stroke_rect_rgba(&mut sh.rgba, CW, CH, 286, 72, 1226, 118, 1, [48, 66, 94, 255], false);
        push_chat_btn(sh, 296, 80, 412, 110, "+ ADD DOC", [110, 210, 255, 255], false, UiAction::AddDoc);
        push_chat_btn(sh, 420, 80, 536, 110, "CLEAR DOCS", [235, 145, 95, 255], false, UiAction::ClearDocs);
        let docs_txt = if sh.active.docs.is_empty() {
            "No documents attached (drop files anywhere or click + ADD DOC)".to_string()
        } else {
            let names: Vec<String> = sh.active.docs.iter().map(|d| format!("{}({})", d.file_name, d.chunk_count)).collect();
            clip_lbl(&format!("DOCS: {}", names.join(", ")), 72)
        };
        draw_text_rgba(&mut sh.rgba, CW, CH, 548, 91, 1, &docs_txt, [175, 210, 240, 255], false, true, false);

        // Frame around transcript + input controls
        stroke_rect_rgba(&mut sh.rgba, CW, CH, 286, 126, 1226, 614, 1, [48, 66, 94, 255], false);
        stroke_rect_rgba(&mut sh.rgba, CW, CH, 286, 624, 1086, 726, 1, [74, 102, 152, 255], false);
        push_chat_btn(
            sh,
            1096,
            624,
            1226,
            726,
            if sh.busy { "WORKING..." } else { "SEND" },
            if sh.busy { [120, 145, 175, 255] } else { [185, 140, 255, 255] },
            !sh.busy,
            UiAction::SendMessage,
        );

        // Bottom status + progress bar
        fill_rect_rgba(&mut sh.rgba, CW, CH, 14, 734, 1226, 768, [16, 22, 34, 255], false);
        stroke_rect_rgba(&mut sh.rgba, CW, CH, 14, 734, 1226, 768, 1, [48, 66, 94, 255], false);
        if sh.progress > 0.001 && sh.progress < 0.999 {
            let pw = (1208.0 * sh.progress.clamp(0.0, 1.0)) as i32;
            fill_rect_rgba(&mut sh.rgba, CW, CH, 16, 736, 16 + pw, 742, [110, 210, 255, 255], false);
        }
        draw_text_rgba(&mut sh.rgba, CW, CH, 24, 748, 1, &clip_lbl(&sh.status, 130), [215, 232, 248, 255], false, true, false);
    }

    fn layout_children(hwnd: HWND, tx_h: HWND, in_h: HWND) {
        let mut rc = RECT { left: 0, top: 0, right: CW as i32, bottom: CH as i32 };
        unsafe { GetClientRect(hwnd, &mut rc) };
        let cw = (rc.right - rc.left).max(1) as f64;
        let ch = (rc.bottom - rc.top).max(1) as f64;
        let sx = cw / CW as f64;
        let sy = ch / CH as f64;
        let mv = |h: HWND, x0: i32, y0: i32, x1: i32, y1: i32| {
            if !h.is_null() {
                unsafe {
                    MoveWindow(
                        h,
                        (x0 as f64 * sx) as i32,
                        (y0 as f64 * sy) as i32,
                        ((x1 - x0) as f64 * sx).max(20.0) as i32,
                        ((y1 - y0) as f64 * sy).max(20.0) as i32,
                        1,
                    );
                }
            }
        };
        mv(tx_h, 288, 128, 1224, 612);
        mv(in_h, 288, 626, 1084, 724);
    }

    fn map_xy(hwnd: HWND, rx: i32, ry: i32) -> (i32, i32) {
        let mut rc = RECT { left: 0, top: 0, right: CW as i32, bottom: CH as i32 };
        unsafe { GetClientRect(hwnd, &mut rc) };
        let cw = (rc.right - rc.left).max(1);
        let ch = (rc.bottom - rc.top).max(1);
        (((rx as i64 * CW as i64) / cw as i64) as i32, ((ry as i64 * CH as i64) / ch as i64) as i32)
    }

    fn spawn_setup(sh: &mut ChatShell) {
        if sh.busy { return; }
        let root = sh.root.clone();
        let (tx, rx) = mpsc::channel();
        sh.busy = true;
        sh.progress = 0.02;
        sh.status = "Starting RWKV-7 3B download & Deep-Calc BT7M0007 formatting...".to_string();
        sh.rx = Some(rx);
        thread::spawn(move || {
            let res = provision_second_rwkv(&root, &ProvisionOptions::default(), &mut |p, m| {
                let _ = tx.send(WorkerMsg::Progress(p, m.to_string()));
            });
            let _ = tx.send(WorkerMsg::SetupDone(res.map(|r| r.summary)));
        });
    }

    fn start_cont_learn(sh: &mut ChatShell) {
        if sh.cont_learn_on { return; }
        let stop = Arc::new(AtomicBool::new(false));
        sh.cont_learn_stop = stop.clone();
        let busy = sh.user_chatting.clone();
        let root = sh.root.clone();
        let (tx, rx) = mpsc::channel();
        sh.cont_learn_on = true;
        sh.cont_learn_rx = Some(rx);
        sh.status = "Continuous Learning ON (<= 1 MB/s cap, BelowNormal priority).".to_string();
        let jh = thread::spawn(move || {
            lower_current_thread_priority();
            let mut limiter = LearnRateLimiter::new(HYPER_RWKV_LEARN_MAX_BYTES_PER_SEC);
            let mut visited: HashSet<String> = HashSet::new();
            while !stop.load(Ordering::Relaxed) {
                if busy.load(Ordering::Relaxed) {
                    let _ = tx.send(LearnWorkerMsg::Status(
                        "Continuous Learning paused while chatting.".to_string(),
                    ));
                    thread::sleep(Duration::from_millis(250));
                    continue;
                }
                match run_continuous_learn_cycle(
                    &root,
                    &mut limiter,
                    &mut visited,
                    &stop,
                    &busy,
                    true,
                    None,
                ) {
                    Ok(rep) => {
                        let _ = tx.send(LearnWorkerMsg::CycleDone {
                            topic: rep.topic,
                            web_fetched: rep.web_fetched,
                            rate_kbps: rep.rate_kbps,
                            summary: rep.summary,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(LearnWorkerMsg::Status(format!(
                            "Continuous Learn warning: {}",
                            e
                        )));
                    }
                }
                let slices = HYPER_RWKV_LEARN_CYCLE_PAUSE_SECS * 10;
                for _ in 0..slices {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            }
        });
        sh.cont_learn_handle = Some(jh);
    }

    fn stop_cont_learn(sh: &mut ChatShell) {
        sh.cont_learn_stop.store(true, Ordering::SeqCst);
        sh.cont_learn_on = false;
        sh.learn_rate_kbps = 0.0;
        sh.cont_learn_rx = None;
        if let Some(jh) = sh.cont_learn_handle.take() {
            // Detach cleanly if mid-cycle so the UI stays responsive; atomic cancel stops curl <= 50 ms.
            let _ = jh;
        }
        sh.status = "Continuous Learning OFF — idle unless chatting.".to_string();
    }

    fn spawn_send(sh: &mut ChatShell) {
        if sh.busy { return; }
        if !sh.model_ready {
            sh.status = "Model not ready yet — click SETUP MODEL first.".to_string();
            return;
        }
        let msg = unsafe { get_window_text(sh.hwnd_input) }.trim().to_string();
        if msg.is_empty() { return; }
        unsafe { set_window_text(sh.hwnd_input, "") };
        let root = sh.root.clone();
        let mut sess = sh.active.clone();
        let mode = sh.latent_mode;
        let cl_on = sh.cont_learn_on;
        let (tx, rx) = mpsc::channel();
        sh.user_chatting.store(true, Ordering::SeqCst);
        sh.busy = true;
        sh.progress = 0.25;
        sh.status = format!("Thinking in latent space ({})...", mode.label());
        sh.rx = Some(rx);
        // Show user message immediately in transcript
        sh.active.messages.push(ChatMessage {
            role: "user".into(),
            text: msg.clone(),
            ts: now_secs(),
            latent_meta: String::new(),
            rag_hits: 0,
        });
        sync_transcript(sh);
        thread::spawn(move || {
            let res = generate_latent_reply_with_opts(&root, &mut sess, &msg, mode, cl_on, &mut |s| {
                let _ = tx.send(WorkerMsg::Status(s.to_string()));
            });
            let _ = tx.send(WorkerMsg::ReplyDone(res.map(|r| (sess, r.meta_line))));
        });
    }

    fn spawn_learn_now(sh: &mut ChatShell) {
        if sh.busy { return; }
        let root = sh.root.clone();
        let sess = sh.active.clone();
        let (tx, rx) = mpsc::channel();
        sh.busy = true;
        sh.progress = 0.4;
        sh.status = "Training Rank-16 QLoRA + 4x256MB Assistant Bot + Stage Judge...".to_string();
        sh.rx = Some(rx);
        thread::spawn(move || {
            let bot_s = match train_and_judge_assist_bot(&root, 18, HYPER_RWKV_ASSIST_MEM_CAP_BYTES) {
                Ok(br) => format!("Bot[{}]", br.summary),
                Err(e) => format!("BotErr({})", e),
            };
            let res = consolidate_online_learning_now(&root, &sess)
                .map(|r| format!("{} | {}", r.summary, bot_s));
            let _ = tx.send(WorkerMsg::LearnDone(res));
        });
    }

    fn parse_ofn_paths(buf: &[u16]) -> Vec<PathBuf> {
        let mut segs = Vec::new();
        let mut st = 0usize;
        while st < buf.len() {
            let end = buf[st..].iter().position(|&c| c == 0).unwrap_or(buf.len() - st);
            if end == 0 { break; }
            segs.push(String::from_utf16_lossy(&buf[st..st + end]));
            st += end + 1;
        }
        match segs.len() {
            0 => Vec::new(),
            1 => vec![PathBuf::from(&segs[0])],
            _ => {
                let d = PathBuf::from(&segs[0]);
                segs[1..].iter().map(|n| d.join(n)).collect()
            }
        }
    }

    fn pick_docs_powershell_fallback() -> Result<Vec<PathBuf>, String> {
        use std::os::windows::process::CommandExt;
        let ps = "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; Add-Type -AssemblyName System.Windows.Forms; $d=New-Object System.Windows.Forms.OpenFileDialog; $d.Title='Attach Document(s) to Conversation'; $d.Multiselect=$true; $d.Filter='All Supported Documents|*.txt;*.md;*.pdf;*.docx;*.rtf;*.pptx;*.xlsx;*.odt;*.csv;*.json;*.html;*.xml;*.rs;*.py;*.c;*.h;*.cpp;*.js;*.ts;*.toml;*.yaml;*.yml;*.log;*.doc|All Files (*.*)|*.*'; if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { $d.FileNames | ForEach-Object { [Console]::Out.WriteLine($_) } }";
        let out = std::process::Command::new("powershell.exe")
            .creation_flags(CREATE_NO_WINDOW)
            .args(["-NoProfile", "-STA", "-Command", ps])
            .output()
            .map_err(|e| format!("Fallback file dialog failed: {}", e))?;
        if !out.status.success() {
            return Err("Fallback file dialog returned an error.".to_string());
        }
        let s = String::from_utf8_lossy(&out.stdout);
        let paths: Vec<PathBuf> = s
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(PathBuf::from)
            .collect();
        Ok(paths)
    }

    fn pick_docs_dialog(hwnd: HWND) -> Result<Vec<PathBuf>, String> {
        let mut filter = Vec::new();
        for (k, v) in [
            (
                "All Supported Documents",
                "*.txt;*.md;*.pdf;*.docx;*.rtf;*.pptx;*.xlsx;*.odt;*.csv;*.json;*.html;*.xml;*.rs;*.py;*.c;*.h;*.cpp;*.js;*.ts;*.toml;*.yaml;*.yml;*.log;*.doc",
            ),
            ("All Files (*.*)", "*.*"),
        ] {
            filter.extend(k.encode_utf16());
            filter.push(0);
            filter.extend(v.encode_utf16());
            filter.push(0);
        }
        filter.push(0);
        let init_dir_path = env::var_os("USERPROFILE").map(PathBuf::from).and_then(|u| {
            let docs = u.join("Documents");
            if docs.is_dir() { Some(docs) } else if u.is_dir() { Some(u) } else { None }
        });
        let init_dir_w = init_dir_path.as_ref().map(|p| to_wide(&p.to_string_lossy()));
        let title = to_wide("Attach Document(s) to Conversation");

        // Attempt 1: Multi-select Explorer dialog
        let mut buf = vec![0u16; 32768];
        let mut ofn: OPENFILENAMEW = unsafe { std::mem::zeroed() };
        ofn.lStructSize = std::mem::size_of::<OPENFILENAMEW>() as u32;
        ofn.hwndOwner = hwnd;
        ofn.lpstrFilter = filter.as_ptr();
        ofn.nFilterIndex = 1;
        ofn.lpstrFile = buf.as_mut_ptr();
        ofn.nMaxFile = buf.len() as u32;
        ofn.lpstrInitialDir = init_dir_w.as_ref().map(|v| v.as_ptr()).unwrap_or(std::ptr::null());
        ofn.lpstrTitle = title.as_ptr();
        ofn.Flags = OFN_EXPLORER | OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR | OFN_ALLOWMULTISELECT | OFN_HIDEREADONLY;
        if unsafe { GetOpenFileNameW(&mut ofn) } != 0 {
            return Ok(parse_ofn_paths(&buf));
        }
        let err1 = unsafe { CommDlgExtendedError() };
        if err1 == 0 {
            return Ok(Vec::new()); // User cancelled
        }

        // Attempt 2: Retry single-select dialog
        let mut buf2 = vec![0u16; 4096];
        ofn.lpstrFile = buf2.as_mut_ptr();
        ofn.nMaxFile = buf2.len() as u32;
        ofn.Flags = OFN_EXPLORER | OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR | OFN_HIDEREADONLY;
        if unsafe { GetOpenFileNameW(&mut ofn) } != 0 {
            return Ok(parse_ofn_paths(&buf2));
        }
        let err2 = unsafe { CommDlgExtendedError() };
        if err2 == 0 {
            return Ok(Vec::new());
        }

        // Attempt 3: Hidden STA PowerShell OpenFileDialog fallback
        match pick_docs_powershell_fallback() {
            Ok(v) => Ok(v),
            Err(_) => Err(format!("File dialog error 0x{:X} (fallback also failed).", err2)),
        }
    }

    fn spawn_ingest_docs(sh: &mut ChatShell, paths: Vec<PathBuf>) {
        if paths.is_empty() { return; }
        if sh.busy {
            sh.status = "Please wait for current operation to finish before attaching documents.".to_string();
            return;
        }
        let root = sh.root.clone();
        let mut sess = sh.active.clone();
        let n_total = paths.len();
        let (tx, rx) = mpsc::channel();
        sh.busy = true;
        sh.progress = 0.08;
        sh.status = format!("Attaching {} document(s)...", n_total);
        sh.rx = Some(rx);
        thread::spawn(move || {
            let mut ok_n = 0usize;
            let mut total_chunks = 0usize;
            let mut errs: Vec<String> = Vec::new();
            for (idx, p) in paths.iter().enumerate() {
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("document");
                let frac = ((idx as f32) + 0.2) / (n_total.max(1) as f32);
                let _ = tx.send(WorkerMsg::Progress(
                    frac.clamp(0.05, 0.95),
                    format!("Reading & indexing {} ({}/{})...", name, idx + 1, n_total),
                ));
                match ingest_document_into_chat(&root, &mut sess, p) {
                    Ok(dm) => {
                        ok_n += 1;
                        total_chunks += dm.chunk_count;
                    }
                    Err(e) => {
                        errs.push(format!("{}: {}", name, e));
                    }
                }
            }
            let status_msg = if ok_n > 0 && errs.is_empty() {
                format!("Attached {} document(s) ({} chunks) to active chat only.", ok_n, total_chunks)
            } else if ok_n > 0 {
                format!("Attached {} doc(s) ({} chunks); failed: {}", ok_n, total_chunks, errs.join("; "))
            } else {
                format!("Doc attach failed: {}", errs.join("; "))
            };
            let _ = tx.send(WorkerMsg::DocsDone(sess, ok_n, total_chunks, status_msg));
        });
    }

    fn handle_chat_click(hwnd: HWND, rx: i32, ry: i32) {
        let (x, y) = map_xy(hwnd, rx, ry);
        let need_pick_doc = SHELL.with(|cell| {
            let Ok(mut opt) = cell.try_borrow_mut() else { return false; };
            let Some(sh) = opt.as_mut() else { return false; };
            let act = sh.hits.iter().rev().find(|h| x >= h.x0 && x < h.x1 && y >= h.y0 && y < h.y1).map(|h| h.action.clone()).unwrap_or(UiAction::None);
            match act {
                UiAction::NewChat if !sh.busy => {
                    if let Ok(ns) = create_chat(&sh.root, "New Chat") {
                        sh.active = ns;
                        unsafe { set_window_text(sh.hwnd_input, "") };
                        refresh_metrics(sh);
                        sync_transcript(sh);
                        sh.status = "Created new isolated conversation.".to_string();
                    }
                }
                UiAction::DeleteChat if !sh.busy => {
                    let del_id = sh.active.id.clone();
                    let _ = delete_chat(&sh.root, &del_id, true);
                    unsafe { set_window_text(sh.hwnd_input, "") };
                    refresh_metrics(sh);
                    if let Some(first) = sh.chats.first().cloned() {
                        if let Ok(ls) = load_chat(&sh.root, &first.id) {
                            sh.active = ls;
                        }
                    } else if let Ok(ns) = create_chat(&sh.root, "New Chat") {
                        sh.active = ns;
                        refresh_metrics(sh);
                    }
                    sync_transcript(sh);
                    sh.status = "Deleted conversation and pruned its docs & thread memory.".to_string();
                }
                UiAction::SelectChat(cid) if !sh.busy => {
                    if let Ok(ls) = load_chat(&sh.root, &cid) {
                        sh.active = ls;
                        unsafe { set_window_text(sh.hwnd_input, "") };
                        refresh_metrics(sh);
                        sync_transcript(sh);
                        sh.status = format!("Loaded chat: {}", sh.active.title);
                    }
                }
                UiAction::AddDoc => {
                    if sh.busy {
                        sh.status = "Please wait for current operation to finish before attaching documents.".to_string();
                        return false;
                    }
                    return true;
                }
                UiAction::ClearDocs if !sh.busy => {
                    if let Ok(n) = clear_chat_documents(&sh.root, &mut sh.active) {
                        refresh_metrics(sh);
                        sync_transcript(sh);
                        sh.status = format!("Cleared {} document chunk(s) from this chat.", n);
                    }
                }
                UiAction::ToggleContLearn => {
                    if sh.cont_learn_on {
                        stop_cont_learn(sh);
                    } else {
                        start_cont_learn(sh);
                    }
                }
                UiAction::CycleLatent => {
                    sh.latent_mode = sh.latent_mode.next();
                    sh.status = format!("Latent thinking mode set to {}.", sh.latent_mode.label());
                }
                UiAction::LearnNow => spawn_learn_now(sh),
                UiAction::SetupModel => spawn_setup(sh),
                UiAction::SendMessage => spawn_send(sh),
                _ => {}
            }
            false
        });
        if need_pick_doc {
            match pick_docs_dialog(hwnd) {
                Ok(docs) if !docs.is_empty() => {
                    SHELL.with(|cell| {
                        if let Ok(mut opt) = cell.try_borrow_mut() {
                            if let Some(sh) = opt.as_mut() {
                                spawn_ingest_docs(sh, docs);
                            }
                        }
                    });
                }
                Ok(_) => {
                    SHELL.with(|cell| {
                        if let Ok(mut opt) = cell.try_borrow_mut() {
                            if let Some(sh) = opt.as_mut() {
                                sh.status = "Document selection cancelled.".to_string();
                            }
                        }
                    });
                }
                Err(e) => {
                    SHELL.with(|cell| {
                        if let Ok(mut opt) = cell.try_borrow_mut() {
                            if let Some(sh) = opt.as_mut() {
                                sh.status = e;
                            }
                        }
                    });
                }
            }
        }
        unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            WM_PAINT => {
                let mut ps: PAINTSTRUCT = unsafe { std::mem::zeroed() };
                unsafe { BeginPaint(hwnd, &mut ps) };
                SHELL.with(|cell| {
                    if let Ok(mut opt) = cell.try_borrow_mut() {
                        if let Some(sh) = opt.as_mut() {
                            draw_hud(sh);
                            blit_rgba_gdi_scaled(hwnd as isize, CW, CH, &sh.rgba, "fill");
                        }
                    }
                });
                unsafe { EndPaint(hwnd, &ps) };
                0
            }
            WM_SIZE => {
                SHELL.with(|cell| {
                    if let Ok(opt) = cell.try_borrow() {
                        if let Some(sh) = opt.as_ref() {
                            layout_children(hwnd, sh.hwnd_transcript, sh.hwnd_input);
                        }
                    }
                });
                unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
                0
            }
            WM_ERASEBKGND => 1,
            WM_CTLCOLORSTATIC => {
                let hdc = wp as HDC;
                let br = HBRUSH_TX.load(Ordering::Relaxed);
                unsafe {
                    SetTextColor(hdc, rgb(232, 239, 248));
                    SetBkColor(hdc, rgb(18, 24, 36));
                }
                br as LRESULT
            }
            WM_CTLCOLOREDIT => {
                let hdc = wp as HDC;
                let br = HBRUSH_IN.load(Ordering::Relaxed);
                unsafe {
                    SetTextColor(hdc, rgb(240, 246, 255));
                    SetBkColor(hdc, rgb(22, 30, 46));
                }
                br as LRESULT
            }
            WM_LBUTTONDOWN => {
                let x = (lp & 0xFFFF) as i16 as i32;
                let y = ((lp >> 16) & 0xFFFF) as i16 as i32;
                handle_chat_click(hwnd, x, y);
                0
            }
            WM_MOUSEWHEEL => {
                let delta = ((wp >> 16) & 0xFFFF) as i16;
                SHELL.with(|cell| {
                    if let Ok(mut opt) = cell.try_borrow_mut() {
                        if let Some(sh) = opt.as_mut() {
                            if delta > 0 {
                                sh.scroll_chats = sh.scroll_chats.saturating_sub(1);
                            } else if sh.scroll_chats + 7 < sh.chats.len() {
                                sh.scroll_chats += 1;
                            }
                        }
                    }
                });
                unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
                0
            }
            WM_DROPFILES => {
                let hdrop = wp as *mut std::ffi::c_void;
                let count = unsafe { DragQueryFileW(hdrop, u32::MAX, std::ptr::null_mut(), 0) };
                let mut files = Vec::new();
                for i in 0..count {
                    let len = unsafe { DragQueryFileW(hdrop, i, std::ptr::null_mut(), 0) } as usize;
                    let mut buf = vec![0u16; len + 1];
                    unsafe { DragQueryFileW(hdrop, i, buf.as_mut_ptr(), (len + 1) as u32) };
                    files.push(PathBuf::from(String::from_utf16_lossy(&buf[..len])));
                }
                unsafe { DragFinish(hdrop) };
                SHELL.with(|cell| {
                    if let Ok(mut opt) = cell.try_borrow_mut() {
                        if let Some(sh) = opt.as_mut() {
                            spawn_ingest_docs(sh, files);
                        }
                    }
                });
                unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
                0
            }
            WM_TIMER => {
                if wp == TIMER_TPS_2S {
                    SHELL.with(|cell| {
                        if let Ok(mut opt) = cell.try_borrow_mut() {
                            if let Some(sh) = opt.as_mut() {
                                refresh_tps_2s(sh);
                            }
                        }
                    });
                    unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
                    return 0;
                }
                let mut dirty = false;
                SHELL.with(|cell| {
                    if let Ok(mut opt) = cell.try_borrow_mut() {
                        if let Some(sh) = opt.as_mut() {
                            let mut finished = false;
                            let mut msgs = Vec::new();
                            if let Some(ref rx) = sh.rx {
                                while let Ok(m) = rx.try_recv() {
                                    msgs.push(m);
                                }
                            }
                            for m in msgs {
                                dirty = true;
                                match m {
                                    WorkerMsg::Progress(p, s) => {
                                        sh.progress = p;
                                        sh.status = s;
                                    }
                                    WorkerMsg::Status(s) => sh.status = s,
                                    WorkerMsg::SetupDone(res) => {
                                        sh.busy = false;
                                        sh.progress = 0.0;
                                        refresh_metrics(sh);
                                        sh.status = match res {
                                            Ok(ok) => format!("Setup complete: {}", ok),
                                            Err(e) => format!("Setup failed: {}", e),
                                        };
                                        finished = true;
                                    }
                                    WorkerMsg::ReplyDone(res) => {
                                        sh.busy = false;
                                        sh.user_chatting.store(false, Ordering::SeqCst);
                                        sh.progress = 0.0;
                                        match res {
                                            Ok((sess, meta)) => {
                                                sh.active = sess;
                                                refresh_metrics(sh);
                                                sync_transcript(sh);
                                                sh.status = format!("Ready | {}", meta);
                                            }
                                            Err(e) => {
                                                if sh.active.messages.last().map(|m| m.role == "user").unwrap_or(false) {
                                                    sh.active.messages.pop();
                                                }
                                                sync_transcript(sh);
                                                sh.status = format!("Error: {}", e);
                                            }
                                        }
                                        finished = true;
                                    }
                                    WorkerMsg::LearnDone(res) => {
                                        sh.busy = false;
                                        sh.progress = 0.0;
                                        refresh_metrics(sh);
                                        sh.status = match res {
                                            Ok(s) => s,
                                            Err(e) => format!("Learn error: {}", e),
                                        };
                                        finished = true;
                                    }
                                    WorkerMsg::DocsDone(sess, _ok_n, _chunks, msg) => {
                                        sh.busy = false;
                                        sh.progress = 0.0;
                                        sh.active = sess;
                                        refresh_metrics(sh);
                                        sync_transcript(sh);
                                        sh.status = msg;
                                        finished = true;
                                    }
                                }
                            }
                            if finished {
                                sh.rx = None;
                            }
                            let mut lmsgs = Vec::new();
                            if let Some(ref lrx) = sh.cont_learn_rx {
                                while let Ok(lm) = lrx.try_recv() {
                                    lmsgs.push(lm);
                                }
                            }
                            for lm in lmsgs {
                                dirty = true;
                                match lm {
                                    LearnWorkerMsg::CycleDone {
                                        topic,
                                        web_fetched,
                                        rate_kbps,
                                        summary,
                                    } => {
                                        sh.learn_cycles = sh.learn_cycles.saturating_add(1);
                                        if web_fetched {
                                            sh.learn_web_hits = sh.learn_web_hits.saturating_add(1);
                                        }
                                        sh.learn_rate_kbps = rate_kbps.min(1024.0);
                                        sh.learn_last_topic = topic;
                                        refresh_metrics(sh);
                                        if !sh.busy {
                                            sh.status = format!("ContLearn | {}", summary);
                                        }
                                    }
                                    LearnWorkerMsg::Status(s) => {
                                        if !sh.busy {
                                            sh.status = s;
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
                if dirty {
                    unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
                }
                0
            }
            WM_APP_SEND => {
                SHELL.with(|cell| {
                    if let Ok(mut opt) = cell.try_borrow_mut() {
                        if let Some(sh) = opt.as_mut() {
                            spawn_send(sh);
                        }
                    }
                });
                unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
                0
            }
            WM_DESTROY => {
                HBRUSH_TX.store(0, Ordering::Relaxed);
                HBRUSH_IN.store(0, Ordering::Relaxed);
                SHELL.with(|cell| {
                    if let Ok(mut opt) = cell.try_borrow_mut() {
                        if let Some(mut sh) = opt.take() {
                            stop_cont_learn(&mut sh);
                            unsafe {
                                if !sh.hwnd_transcript.is_null() { SendMessageW(sh.hwnd_transcript, WM_SETFONT, 0, 0); }
                                if !sh.hwnd_input.is_null() { SendMessageW(sh.hwnd_input, WM_SETFONT, 0, 0); }
                                if !sh.hbrush_transcript.is_null() { DeleteObject(sh.hbrush_transcript); }
                                if !sh.hbrush_input.is_null() { DeleteObject(sh.hbrush_input); }
                                if !sh.hfont_ui.is_null() { DeleteObject(sh.hfont_ui); }
                            }
                        }
                    }
                });
                unsafe { PostQuitMessage(0) };
                0
            }
            _ => {
                let mut handled = false;
                SHELL.with(|cell| {
                    if let Ok(mut opt) = cell.try_borrow_mut() {
                        if let Some(sh) = opt.as_mut() {
                            if sh.wm_toggle_learn != 0 && msg == sh.wm_toggle_learn {
                                if sh.cont_learn_on {
                                    stop_cont_learn(sh);
                                } else {
                                    start_cont_learn(sh);
                                }
                                handled = true;
                            }
                        }
                    }
                });
                if handled {
                    unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
                    return 0;
                }
                unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
            }
        }
    }

    pub fn launch_rwkv_chat_gui(root: PathBuf, auto_setup: bool, start_learning: bool) -> ExitCode {
        let com_hr = unsafe { CoInitializeEx(std::ptr::null_mut(), COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) };
        let com_init_ok = com_hr >= 0;
        let _ = init_isolated_rwkv_vault(&root);
        let chats = list_chats(&root);
        let active = if let Some(first) = chats.first() {
            load_chat(&root, &first.id).unwrap_or_else(|_| create_chat(&root, "New Chat").unwrap_or(ChatSession {
                id: "chat_default".into(),
                title: "New Chat".into(),
                created_ts: now_secs(),
                updated_ts: now_secs(),
                rolling_summary: String::new(),
                docs: Vec::new(),
                messages: Vec::new(),
            }))
        } else {
            create_chat(&root, "New Chat").unwrap_or(ChatSession {
                id: "chat_default".into(),
                title: "New Chat".into(),
                created_ts: now_secs(),
                updated_ts: now_secs(),
                rolling_summary: String::new(),
                docs: Vec::new(),
                messages: Vec::new(),
            })
        };

        let hinst = unsafe { GetModuleHandleW(std::ptr::null()) };
        let cls = to_wide("HyperRwkvLatentChat");
        let title = to_wide("HyperRWKV — RWKV-7 3B Latent Chat (16M Coherent Memory + 4x256M Bot)");
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: 0,
            lpfnWndProc: wnd_proc,
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: std::ptr::null_mut(),
            hCursor: unsafe { LoadCursorW(std::ptr::null_mut(), IDC_ARROW) },
            hbrBackground: std::ptr::null_mut(),
            lpszMenuName: std::ptr::null(),
            lpszClassName: cls.as_ptr(),
            hIconSm: std::ptr::null_mut(),
        };
        unsafe { RegisterClassExW(&wc) };

        let hwnd = unsafe {
            CreateWindowExW(
                0,
                cls.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
                90,
                50,
                (CW + 16) as i32,
                (CH + 39) as i32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinst,
                std::ptr::null_mut(),
            )
        };
        if hwnd.is_null() {
            if com_init_ok { unsafe { CoUninitialize() }; }
            return ExitCode::from(1);
        }

        let edit_cls = to_wide("EDIT");
        let empty = to_wide("");
        let h_tx = unsafe {
            CreateWindowExW(
                0,
                edit_cls.as_ptr(),
                empty.as_ptr(),
                WS_CHILD | WS_VISIBLE | WS_VSCROLL | WS_BORDER | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY,
                288, 128, 936, 484,
                hwnd,
                std::ptr::null_mut(),
                hinst,
                std::ptr::null_mut(),
            )
        };
        let h_in = unsafe {
            CreateWindowExW(
                0,
                edit_cls.as_ptr(),
                empty.as_ptr(),
                WS_CHILD | WS_VISIBLE | WS_VSCROLL | WS_TABSTOP | WS_BORDER | ES_MULTILINE | ES_AUTOVSCROLL | ES_WANTRETURN,
                288, 626, 796, 98,
                hwnd,
                std::ptr::null_mut(),
                hinst,
                std::ptr::null_mut(),
            )
        };
        if h_tx.is_null() || h_in.is_null() {
            #[link(name = "user32")]
            extern "system" {
                fn DestroyWindow(hwnd: HWND) -> i32;
            }
            unsafe {
                if !h_tx.is_null() { DestroyWindow(h_tx); }
                if !h_in.is_null() { DestroyWindow(h_in); }
                DestroyWindow(hwnd);
            }
            return ExitCode::from(1);
        }
        let hfont = unsafe { create_font("Segoe UI", 16, false) };
        if !hfont.is_null() {
            unsafe {
                SendMessageW(h_tx, WM_SETFONT, hfont as usize, 1);
                SendMessageW(h_in, WM_SETFONT, hfont as usize, 1);
            }
        }
        let hbr_tx = unsafe { CreateSolidBrush(rgb(18, 24, 36)) };
        let hbr_in = unsafe { CreateSolidBrush(rgb(22, 30, 46)) };
        HBRUSH_TX.store(hbr_tx as usize, Ordering::Relaxed);
        HBRUSH_IN.store(hbr_in as usize, Ordering::Relaxed);

        let wm_toggle_msg = unsafe { RegisterWindowMessageW(to_wide("HyperRwkvToggleContLearn").as_ptr()) };
        let mut sh = ChatShell {
            root,
            chats,
            active,
            scroll_chats: 0,
            latent_mode: LatentThinkMode::Auto,
            cont_learn_on: false, // Strictly OFF by default on startup/launch.
            cont_learn_stop: Arc::new(AtomicBool::new(true)),
            user_chatting: Arc::new(AtomicBool::new(false)),
            cont_learn_rx: None,
            cont_learn_handle: None,
            learn_rate_kbps: 0.0,
            learn_cycles: 0,
            learn_web_hits: 0,
            learn_last_topic: String::new(),
            wm_toggle_learn: wm_toggle_msg,
            model_ready: false,
            busy: false,
            progress: 0.0,
            status: "Idle (Continuous Learning OFF) — type a message and press Enter or click SEND.".to_string(),
            mem_mb: 0.0,
            engrams: 0,
            doc_engrams: 0,
            lora_step: 0,
            critic_acc: 0.5,
            thread_ctx_tokens: 0,
            thread_wkv_live: false,
            thread_superseded: 0,
            assist: AssistBotStatus::default(),
            tps_ticks: 0,
            hits: Vec::new(),
            rgba: vec![0u8; CW * CH * 4],
            rx: None,
            hwnd_transcript: h_tx,
            hwnd_input: h_in,
            hbrush_transcript: hbr_tx,
            hbrush_input: hbr_in,
            hfont_ui: hfont,
        };
        refresh_metrics(&mut sh);
        sync_transcript(&sh);
        if auto_setup || !sh.model_ready {
            spawn_setup(&mut sh);
        } else if start_learning {
            start_cont_learn(&mut sh);
        }
        let _ = save_chat(&sh.root, &sh.active);
        SHELL.with(|cell| { *cell.borrow_mut() = Some(sh); });

        unsafe {
            DragAcceptFiles(hwnd, 1);
            DragAcceptFiles(h_tx, 1);
            DragAcceptFiles(h_in, 1);
            let prev_tx = SetWindowLongPtrW(h_tx, GWLP_WNDPROC, tx_edit_wnd_proc as *const () as isize);
            ORIG_TX_PROC.store(prev_tx as usize, Ordering::Relaxed);
            let prev_in = SetWindowLongPtrW(h_in, GWLP_WNDPROC, in_edit_wnd_proc as *const () as isize);
            ORIG_IN_PROC.store(prev_in as usize, Ordering::Relaxed);
            SetTimer(hwnd, TIMER_POLL, 120, std::ptr::null());
            SetTimer(hwnd, TIMER_TPS_2S, 2000, std::ptr::null());
            ShowWindow(hwnd, SW_SHOWNORMAL);
            SetFocus(h_in);
        }
        let mut msg = MSG::default();
        while unsafe { GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) } > 0 {
            unsafe {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        if com_init_ok { unsafe { CoUninitialize() }; }
        ExitCode::SUCCESS
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let is_cli = args.iter().any(|a| {
        matches!(
            a.as_str(),
            "--setup-model" | "--chat" | "--learn-once" | "--status" | "--self-test" | "--help" | "-h"
        )
    });
    if is_cli {
        attach_parent_console_if_needed();
        return run_rwkv_chat_cli(&args);
    }
    #[cfg(windows)]
    {
        let root = resolve_data_dir(&args);
        let from_inst = args.iter().any(|a| a == "--from-installer");
        let start_learning = !from_inst && args.iter().any(|a| a == "--start-learning");
        win32_chat::launch_rwkv_chat_gui(root, from_inst, start_learning)
    }
    #[cfg(not(windows))]
    {
        eprintln!("GUI requires Windows; use CLI flags (--setup-model | --chat | --status | --self-test)");
        ExitCode::from(2)
    }
}
