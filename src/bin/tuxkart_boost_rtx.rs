//! `tuxkart_boost_rtx.exe` v1.0.0 — SuperTuxKart 1.5 RTX HyperPath Graphics & XPBD Physics Booster.

use std::io::{self, Read};
use std::process::ExitCode;

use stackc::tuxkart_rtx_core::{
    apply_stk_user_config, audit_host_and_stk_with_override, build_stk_rtx_overlay_for_tier,
    default_overlay_root, format_audit_report, launch_stk_boosted, prewarm_stk_rtx_caches,
    restore_stk_user_config, run_self_test, solve_tuxkart_rtx_plan, TkGfxProfile, TkPhysicsPreset,
    TUXKART_RTX_VERSION,
};
use stackc::tuxkart_rtx_gui::{run_tuxkart_rtx_gui_with_stk_dir, stop_other_tuxkart_rtx_instances};

fn arg_val(args: &[String], prefix: &str) -> Option<String> {
    args.iter().find_map(|a| a.strip_prefix(prefix).map(|s| s.to_string()))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pause = args.iter().any(|a| a == "--pause");
    if args.iter().any(|a| a == "--stop-gui") { stop_other_tuxkart_rtx_instances(); return ExitCode::SUCCESS; }
    if args.iter().any(|a| matches!(a.as_str(), "--version" | "-V")) { println!("TuxKartBoost-RTX {TUXKART_RTX_VERSION}"); return ExitCode::SUCCESS; }
    if args.iter().any(|a| matches!(a.as_str(), "--help" | "-h")) {
        println!("TuxKartBoost-RTX v{TUXKART_RTX_VERSION}\n  --gui [--stk-dir=<path>] | self-test | audit | apply [--gfx=rtx144|cinema4k|esports|balanced] [--phys=online|progrip|turbo|simheavy] [--stk-dir=<path>] | build-overlay [--phys=...] [--stk-dir=<path>] | prewarm | launch [--stk-dir=<path>] | restore | --stop-gui");
        return ExitCode::SUCCESS;
    }
    let stk_dir = arg_val(&args, "--stk-dir=").map(std::path::PathBuf::from);
    if args.is_empty() || args.iter().any(|a| a == "--gui") {
        return if run_tuxkart_rtx_gui_with_stk_dir(stk_dir) == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    let gfx = arg_val(&args, "--gfx=").and_then(|s| TkGfxProfile::from_slug(&s)).unwrap_or(TkGfxProfile::RtxHyperPath144);
    let phys = arg_val(&args, "--phys=").and_then(|s| TkPhysicsPreset::from_slug(&s)).unwrap_or(TkPhysicsPreset::ProGripDrift);
    let cmd = args.iter().map(String::as_str).find(|a| !a.starts_with('-')).unwrap_or("audit");
    let a = audit_host_and_stk_with_override(stk_dir.as_deref());
    let ok = match cmd {
        "self-test" => { let (ok, m) = run_self_test(); println!("{m}"); ok }
        "audit" => { println!("{}", format_audit_report(&a, &solve_tuxkart_rtx_plan(&a, gfx, phys))); true }
        "apply" => {
            let plan = solve_tuxkart_rtx_plan(&a, gfx, phys);
            let mut ok = true;
            if let Some(cfg) = &a.config_xml {
                match apply_stk_user_config(cfg, &plan) { Ok(b) => println!("APPLIED_CFG|{}|backup={}", cfg.display(), b.display()), Err(e) => { eprintln!("{e}"); ok = false; } }
            }
            if let Some(exe) = &a.stk_exe {
                match stackc::wukong_boost_hw::set_windows_high_perf_gpu_pref(exe) {
                    Ok(()) => println!("DGPU_PREF_OK|{}", exe.display()),
                    Err(e) => eprintln!("DGPU_PREF_WARN|{e}"),
                }
            }
            if let Some(dd) = &a.stk_data_dir {
                match build_stk_rtx_overlay_for_tier(dd, &default_overlay_root(), phys, plan.shader_tier) { Ok(ov) => println!("OVERLAY_OK|dir={}|tier={}|junctions={}|shaders={}|phys_patched={}", ov.overlay_dir.display(), ov.shader_tier.label(), ov.junctions_created, ov.shaders_upgraded, ov.physics_patched), Err(e) => { eprintln!("{e}"); ok = false; } }
            }
            ok
        }
        "build-overlay" => match &a.stk_data_dir {
            Some(dd) => {
                let plan = solve_tuxkart_rtx_plan(&a, gfx, phys);
                match build_stk_rtx_overlay_for_tier(dd, &default_overlay_root(), phys, plan.shader_tier) {
                    Ok(ov) => { println!("OVERLAY_OK|dir={}|tier={}|junctions={}|shaders={}|phys_patched={}|ms={:.1}", ov.overlay_dir.display(), ov.shader_tier.label(), ov.junctions_created, ov.shaders_upgraded, ov.physics_patched, ov.elapsed_ms); true }
                    Err(e) => { eprintln!("OVERLAY_ERR|{e}"); false }
                }
            }
            None => { eprintln!("STK data dir not found"); false }
        },
        "prewarm" => {
            let r = prewarm_stk_rtx_caches(&a, 512);
            println!("PREWARM_OK|found={}|warmed={}|mb={:.2}|ms={:.1}|api_hits={}", r.files_found, r.files_warmed, r.warmed_mb, r.elapsed_ms, r.api_hits);
            true
        }
        "launch" => match launch_stk_boosted(&a, gfx, phys) { Ok(m) => { println!("{m}"); true } Err(e) => { eprintln!("{e}"); false } },
        "restore" => match a.config_xml.as_ref().map(|c| restore_stk_user_config(c)) {
            Some(Ok(r)) => { println!("RESTORE_OK|restored={r}"); true }
            Some(Err(e)) => { eprintln!("{e}"); false }
            None => false,
        },
        other => { eprintln!("Unknown command: {other}"); false }
    };
    if pause { println!("\nPress Enter to exit..."); let mut b = [0u8; 1]; let _ = io::stdin().read(&mut b); }
    if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
