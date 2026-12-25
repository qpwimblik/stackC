//! Pure-Rust Multi-Page PDF 1.4 Expert Guide Generator (`HYPERDOS4_EXPERT_GUIDE.pdf`).
//!
//! Zero external crates: builds valid Type1 `/Helvetica`, `/Helvetica-Bold`, `/Courier`
//! streams, multi-page catalog, byte-offset `xref` table, and `%%EOF` trailer.

use std::fs;
use std::path::Path;

use crate::dos_cfg::CpuEra;
use stackc::dos_zpt::ZptCodec;

struct PdfDoc {
    pages: Vec<String>,
    cur: String,
    y: f32,
    page_num: usize,
    title: String,
}

fn pdf_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for b in s.bytes() {
        let ch = if (0x20..=0x7E).contains(&b) { b as char } else { '?' };
        match ch {
            '\\' => out.push_str("\\\\"),
            '(' => out.push_str("\\("),
            ')' => out.push_str("\\)"),
            c => out.push(c),
        }
    }
    out
}

impl PdfDoc {
    fn new(title: &str) -> Self {
        let mut d = Self {
            pages: Vec::new(),
            cur: String::new(),
            y: 742.0,
            page_num: 1,
            title: title.to_string(),
        };
        d.draw_chrome();
        d
    }

    fn draw_chrome(&mut self) {
        self.cur.push_str("0.11 0.16 0.25 rg 44 764 524 2.0 re f\n");
        self.cur.push_str("0.35 0.42 0.55 rg 44 42 524 0.8 re f\n");
        self.cur.push_str(&format!(
            "BT /F2 8 Tf 0.28 0.35 0.48 rg 44 770 Td ({}) Tj ET\n",
            pdf_escape(&self.title)
        ));
        self.cur.push_str(&format!(
            "BT /F1 8 Tf 0.42 0.46 0.54 rg 496 28 Td (Page {}) Tj ET\n",
            self.page_num
        ));
        self.cur.push_str("BT /F1 8 Tf 0.42 0.46 0.54 rg 44 28 Td (stackC HyperDOS 4+ & .ZPT Retro Architecture) Tj ET\n");
    }

    fn next_page(&mut self) {
        let done = std::mem::take(&mut self.cur);
        self.pages.push(done);
        self.page_num += 1;
        self.y = 742.0;
        self.draw_chrome();
    }

    fn ensure_space(&mut self, needed: f32) {
        if self.y - needed < 56.0 {
            self.next_page();
        }
    }

    fn h1(&mut self, text: &str) {
        self.ensure_space(34.0);
        self.y -= 6.0;
        self.cur.push_str(&format!(
            "BT /F2 16 Tf 0.08 0.18 0.36 rg 44 {:.1} Td ({}) Tj ET\n",
            self.y,
            pdf_escape(text)
        ));
        self.y -= 20.0;
    }

    fn h2(&mut self, text: &str) {
        self.ensure_space(24.0);
        self.y -= 4.0;
        self.cur.push_str(&format!(
            "BT /F2 12 Tf 0.12 0.28 0.52 rg 44 {:.1} Td ({}) Tj ET\n",
            self.y,
            pdf_escape(text)
        ));
        self.y -= 16.0;
    }

    fn para(&mut self, text: &str) {
        let mut line = String::new();
        for word in text.split_whitespace() {
            if !line.is_empty() && line.len() + 1 + word.len() > 86 {
                self.ensure_space(14.0);
                self.cur.push_str(&format!(
                    "BT /F1 10 Tf 0.12 0.14 0.18 rg 44 {:.1} Td ({}) Tj ET\n",
                    self.y,
                    pdf_escape(&line)
                ));
                self.y -= 13.5;
                line.clear();
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        if !line.is_empty() {
            self.ensure_space(14.0);
            self.cur.push_str(&format!(
                "BT /F1 10 Tf 0.12 0.14 0.18 rg 44 {:.1} Td ({}) Tj ET\n",
                self.y,
                pdf_escape(&line)
            ));
            self.y -= 16.0;
        }
    }

    fn bullet(&mut self, label: &str, body: &str) {
        let full = format!("- {}: {}", label, body);
        let mut first = true;
        let mut line = String::new();
        for word in full.split_whitespace() {
            if !line.is_empty() && line.len() + 1 + word.len() > 82 {
                self.ensure_space(13.5);
                let x = if first { 50.0 } else { 58.0 };
                first = false;
                self.cur.push_str(&format!(
                    "BT /F1 10 Tf 0.14 0.16 0.20 rg {:.1} {:.1} Td ({}) Tj ET\n",
                    x,
                    self.y,
                    pdf_escape(&line)
                ));
                self.y -= 13.0;
                line.clear();
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        if !line.is_empty() {
            self.ensure_space(13.5);
            let x = if first { 50.0 } else { 58.0 };
            self.cur.push_str(&format!(
                "BT /F1 10 Tf 0.14 0.16 0.20 rg {:.1} {:.1} Td ({}) Tj ET\n",
                x,
                self.y,
                pdf_escape(&line)
            ));
            self.y -= 14.5;
        }
    }

    fn code_block(&mut self, lines: &[&str]) {
        let h = (lines.len() as f32) * 11.5 + 10.0;
        self.ensure_space(h + 6.0);
        let top = self.y + 8.0;
        let bot = top - h;
        self.cur.push_str(&format!("0.94 0.96 0.99 rg 44 {:.1} 524 {:.1} re f\n", bot, h));
        self.cur.push_str(&format!("0.76 0.82 0.90 RG 0.6 w 44 {:.1} 524 {:.1} re S\n", bot, h));
        self.y -= 4.0;
        for &l in lines {
            self.cur.push_str(&format!(
                "BT /F3 8.5 Tf 0.08 0.15 0.26 rg 52 {:.1} Td ({}) Tj ET\n",
                self.y,
                pdf_escape(l)
            ));
            self.y -= 11.5;
        }
        self.y -= 8.0;
    }

    fn finalize_pdf_bytes(mut self) -> Vec<u8> {
        if !self.cur.is_empty() {
            let done = std::mem::take(&mut self.cur);
            self.pages.push(done);
        }
        let n_pages = self.pages.len().max(1);
        // Objects:
        // 1: Catalog, 2: Pages, 3: F1 Helvetica, 4: F2 Helvetica-Bold, 5: F3 Courier
        // Then per page i in 0..n_pages: Page obj (6 + 2*i), Content stream (7 + 2*i)
        let mut objs: Vec<Vec<u8>> = Vec::with_capacity(5 + n_pages * 2);
        objs.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
        let kids: String = (0..n_pages)
            .map(|i| format!("{} 0 R", 6 + i * 2))
            .collect::<Vec<_>>()
            .join(" ");
        objs.push(format!("<< /Type /Pages /Kids [{}] /Count {} >>", kids, n_pages).into_bytes());
        objs.push(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec());
        objs.push(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_vec());
        objs.push(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_vec());

        for (i, stream_txt) in self.pages.iter().enumerate() {
            let page_obj = format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> /Contents {} 0 R >>",
                7 + i * 2
            );
            objs.push(page_obj.into_bytes());
            let sb = stream_txt.as_bytes();
            let mut s_obj = format!("<< /Length {} >>\nstream\n", sb.len()).into_bytes();
            s_obj.extend_from_slice(sb);
            s_obj.extend_from_slice(b"endstream");
            objs.push(s_obj);
        }

        let mut pdf = Vec::with_capacity(32768);
        pdf.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
        let mut offsets = Vec::with_capacity(objs.len() + 1);
        offsets.push(0usize);
        for (i, body) in objs.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let xref_off = pdf.len();
        pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
        for off in offsets.iter().skip(1) {
            pdf.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
                objs.len() + 1,
                xref_off
            )
            .as_bytes(),
        );
        pdf
    }
}

/// Generates the multi-page `HYPERDOS4_EXPERT_GUIDE.pdf` manual for retro emulation experts.
pub fn generate_expert_pdf_bytes() -> Vec<u8> {
    let mut doc = PdfDoc::new("HyperDOS 4+ & .ZPT Retro Emulation Technical Guide");

    // Page 1: Architecture Overview
    doc.h1("HyperDOS 4+: Technical Reference for Emulation Experts");
    doc.para("HyperDOS 4+ (hyperdos4.exe) is a standalone, zero-dependency DOSBox-class Win32 x64 workstation built around an upgraded MS-DOS 4.10+ kernel paired with the stackC high-performance host engine. Every hardware generation from Intel 8086 XT through Pentium III with 3dfx Voodoo2 Glide runs out of a single portable binary.");
    doc.h2("1. StackC Codebase Insights Applied to Retro Emulation");
    doc.bullet("HyperSAT CDCL Resource Solver", "Instead of manual IRQ/DMA/UMB trial-and-error or 1988 MS-DOS 4.0 CONFIG.SYS bloat, solve_dos_resources_sat() encodes Sound Blaster 16, MPU-401, Gravis Ultrasound, CD-ROM, and UMB segments (C800-E800) into a CNF formula solved in < 0.5 ms, guaranteeing zero resource clashes and 628 KB free conventional RAM.");
    doc.bullet("BalTrit64 SMC & Dirty-Tile Tracking", "64-page ternary bitmasks track real-mode 4 KB self-modifying code pages (PKLITE, LZEXE, UPX unpackers) and 16x16 VGA dirty tiles in single-cycle POPCNT checks.");
    doc.bullet("Hyper-Focal asinh CRT & I-Cache Locality", "Rational asinh tone warping models CRT phosphor halation without clipping highlights while keeping hot x86 decode blocks clustered.");
    doc.bullet("Multi-Core Tiled 3dfx Voodoo2 Rasterizer", "Inspired by EcstaticaHF ParallelPool + LPT tile splitting, 3dfx triangles bin into 16x16 tiles shaded across all P-cores with perspective-correct UV, bilinear filtering, 24-bit Z, fog, and 4x4 dither.");
    doc.bullet(".ZPT (Zip-Poly-Trit) Archive Format", "Content-addressed SHA-256 deduplication + 5-codec selector (Stored, LZSS, rANS, LZSS+rANS, Poly4+Delta+rANS) + immutable mount with host Copy-on-Write save overlays.");

    // Page 2: GUI & Interactive Prompt
    doc.next_page();
    doc.h1("2. GUI Window, Host Directory Linking & Prompt Workflow");
    doc.para("Launch hyperdos4.exe with no arguments to open the native Win32 GUI window containing the MS-DOS 4.10+ command prompt, clickable hardware toolbar, and live graphics viewport. No external DLLs or runtime redistributables are required.");
    doc.h2("GUI Toolbar Controls");
    doc.bullet("[MOUNT DIR]", "Opens the native Windows folder picker and links any host directory onto C: (or next free drive), ready for DIR, CD, and direct .COM/.EXE game launch.");
    doc.bullet("[MOUNT .ZPT]", "Opens a Windows file picker for any .zpt game collection archive and mounts it on D: with automatic Copy-on-Write save redirection.");
    doc.bullet("[CPU ERA]", "Cycles live between 8086 -> 286 -> 386 -> 486 -> Pentium -> Pentium3 without rebooting host state, updating CPUID, feature gates, and cycle throttling.");
    doc.bullet("[VBE DEMO] & [3DFX DEMO]", "Switches immediately into live High-Res VESA VBE LFB showcase or the multi-core Pentium III 3dfx Voodoo2 Glide rasterizer.");
    doc.h2("Essential DOS Prompt Commands");
    doc.code_block(&[
        "MOUNT C C:\\RetroGames\\DOOM       ; Link a Windows folder directly as DOS C:",
        "ZPTMOUNT D C:\\Collections\\90s.zpt ; Mount deduplicated .zpt archive onto D:",
        "CPU pentium3                     ; Select 8086 | 286 | 386 | 486 | pentium | pentium3",
        "VIDEO 3dfx_voodoo 1024 768 32    ; Switch VGA / VESA VBE LFB / 3dfx Voodoo2",
        "MEM / VER / CONFIG               ; Inspect HyperSAT IRQ/DMA/UMB plan & 628 KB low RAM",
        "VBE / 3DFX                       ; Launch VBE 2.0 showcase or 3dfx Voodoo2 scene",
    ]);

    // Page 3: CPU Architecture 8086 -> Pentium III
    doc.next_page();
    doc.h1("3. CPU Profiles: Authentic 8086 through Pentium III");
    doc.para("Each CPU era configures authentic instruction gating (#UD enforcement when newer opcodes run on older eras), cycle throughput, FPU/MMX/SSE1 extensions, and CPUID brand identification:");
    let mut era_lines: Vec<String> = Vec::new();
    for era in CpuEra::ALL {
        let f = era.features();
        era_lines.push(format!(
            "{:<9} cycles={:<6} 386={} FPU={} MMX={} SSE={} 3dfx={} | {}",
            f.name, f.default_cycles, f.has_386, f.has_fpu, f.has_mmx, f.has_sse1, f.has_3dfx, f.brand
        ));
    }
    let era_refs: Vec<&str> = era_lines.iter().map(|s| s.as_str()).collect();
    doc.code_block(&era_refs);
    doc.h2("Executable Support & Self-Modifying Code");
    doc.bullet(".COM & MZ .EXE Loader", "Supports flat 64 KB .COM images (PSP+0100h) and full MZ .EXE headers with segment relocation fixups, stack setup, and DOS command-tail passing.");
    doc.bullet("Built-In Verification Programs (Z:\\)", "Includes native x86 binaries Z:\\HELLO.COM, Z:\\CPUID.COM, Z:\\VGADEMO.COM, and Z:\\P3SSE.COM to verify INT 21h, INT 10h Mode 13h, RDTSC, and SSE1 ADDPS right from the prompt.");
    doc.bullet("INT 21h / 10h / 16h / 1Ah / 2Fh / 33h / 67h / 7Fh", "Implements MS-DOS 4.10 file handles, host-mapped FindFirst/FindNext, MCB arena tracking, XMS 3.0, EMS 4.0, DPMI, Mouse, and 3dfx Glide dispatch.");

    // Page 4: Video, High-Res VBE & 3dfx Voodoo2
    doc.next_page();
    doc.h1("4. Graphics Pipeline: VGA, VESA VBE LFB & 3dfx Voodoo2");
    doc.para("HyperDOS 4+ covers every classic PC video tier while offloading expensive rasterization and display scaling onto multi-core AVX2 host workers:");
    doc.bullet("CGA / EGA / VGA Mode 13h & Mode X", "320x200x8 linear (0xA000:0000) and 320x240 4-plane Mode X with 256-entry programmable VGA DAC (ports 0x3C8/0x3C9) and vertical retrace bit (0x3DA).");
    doc.bullet("High-Res VESA VBE 2.0/3.0 LFB", "Supports INT 10h AX=4F00h..4F02h for linear framebuffers up to 1280x1024 and 1920x1080x32bpp with zero planar bank-switching bottlenecks.");
    doc.bullet("Pentium III 3dfx Voodoo2 Glide", "12 MB triple-TMU software model with 16x16 ParallelPool tile binning, optional LPT heaviest-tile sorting (3dfx.tile_lpt_split), 1/W perspective-correct bilinear sampling, Gouraud lighting, exponential fog, 24-bit Z-buffer, alpha blending, and 4x4 ordered dithering.");
    doc.bullet("Hyper-Focal asinh CRT Scaler", "Models phosphor glow via a*asinh(k*x) so dark scanline contrast stays crisp while bright CRT highlights never clip harsh white.");

    // Page 5: hyperdos4.cfg Master Reference
    doc.next_page();
    doc.h1("5. hyperdos4.cfg Full-Tweak Reference");
    doc.para("Every subsystem is exposed cleanly inside hyperdos4.cfg and can be modified on disk or live from the DOS prompt via CONFIG SET <section.key> <value>:");
    doc.code_block(&[
        "[cpu]     profile=8086|286|386|486|pentium|pentium3  cycles=auto|max|N  smc_trit64=true",
        "[dos]     version=4.10  umb=true  hma=true  xms_mb=64  ems_mb=32  dpmi=true  sat_auto_config=true",
        "[video]   machine=cga|ega|vga|vesa_vbe|3dfx_voodoo  vbe_width=1024  vbe_height=768  vbe_bpp=32",
        "[video]   fullscreen=true|false  fullscreen_scale=aspect|fill|integer  fullscreen_hide_chrome=false",
        "[joypad]  enabled=true  auto_map=true  hotplug_ms=400  deadzone=0.25  preset=arcade|fps|platformer|rpg",
        "[video]   scaler=none|sharp2x|crt_hyperfocal  crt_scanlines=0.24  crt_asinh_bloom=0.32",
        "[3dfx]    enabled=true  model=voodoo2  vram_mb=12  bilinear=true  dither=true  fog=true  zbuffer_24bit=true",
        "[audio]   sb_type=sb16  sb_base=0x220  sb_irq=5  sb_dma=1  sb_hdma=5  opl_mode=opl3  gus=false",
        "[storage] zpt_cow_overlay=true  zpt_verify_sha256=true  atomic_save_backup=true",
    ]);
    doc.h2("Recommended Compatibility Recipes");
    doc.bullet("1981-1987 CGA/XT Classics (Wing Commander, early Sierra)", "profile=8086, cycles=3000 (or 4770), machine=vga, scaler=crt_hyperfocal.");
    doc.bullet("1993-1995 DOS/4GW Protected-Mode Era (DOOM, Descent)", "profile=486, cycles=36000, xms_mb=32, dpmi=true, machine=vesa_vbe, sb_irq=5.");
    doc.bullet("1997-1999 Late DOS 3dfx / VBE High-Res (Tomb Raider, Blood, Quake)", "profile=pentium3, cycles=max, machine=3dfx_voodoo, vbe_width=1024, vbe_height=768, tdfx.bilinear=true, tdfx.tile_lpt_split=true.");

    // Page 6: .zpt File Format & CLI Tool
    doc.next_page();
    doc.h1("6. .zpt (Zip-Poly-Trit) Archive Specification & Cookbook");
    doc.para("Standard ZIP compresses each file independently and cannot deduplicate identical DOS extenders (DOS4GW.EXE, CWSDPMI.EXE, drivers) or exploit palettized byte-ramp locality across multi-game collections. The .zpt ZPT1 binary container solves both cleanly:");
    doc.bullet("On-Disk Layout", "8B Magic ('ZPT1\\0\\x01\\0\\0') | u32 version | u32 flags | INI Metadata (title, year, cpu_profile, video_mode, entry_exe, cfg_override) | Deduplicated SHA-256 Blob Table | Directory Entry Table | 32B Whole-Archive SHA-256 Seal.");
    let codec_lines: Vec<String> = [
        ZptCodec::Stored,
        ZptCodec::Lzss,
        ZptCodec::Rans,
        ZptCodec::LzssRans,
        ZptCodec::Poly4DeltaRans,
    ]
    .iter()
    .map(|c| format!("Codec {}: {:<16} -- automatic smallest-size selection per blob", *c as u8, c.label()))
    .collect();
    let codec_refs: Vec<&str> = codec_lines.iter().map(|s| s.as_str()).collect();
    doc.code_block(&codec_refs);
    doc.h2("Copy-on-Write Save Preservation & .ZPT GUI / CLI Tools");
    doc.para("Use zpt_studio.exe for drag-and-drop graphical packing, SHA-256 verification, archive entry browsing, and 1-click unpacking or launching into HyperDOS 4+. When storage.zpt_cow_overlay = true, mounting gamepack.zpt isolates modified SAVEGAME.DAT, HIGHSCORE.TBL, or SETUP.CFG files in %APPDATA%\\HyperDOS4\\cow\\ or <gamepack>.zpt.cow\\ while keeping the SHA-256-sealed .zpt archive completely immutable.");
    doc.code_block(&[
        "zpt_tool pack C:\\DOS\\QUAKE quake.zpt --title \"Quake\" --cpu pentium3 --video 3dfx_voodoo",
        "zpt_tool inspect quake.zpt            ; View ratio, dedup savings, codec mix & metadata",
        "zpt_tool verify quake.zpt             ; Full decompress + per-blob & whole-file SHA-256 check",
        "zpt_tool unpack quake.zpt C:\\Out      ; Losslessly extract with path-traversal sandboxing",
        "zpt_tool gen-cfg hyperdos4.cfg        ; Emit master configuration template",
    ]);

    // Page 7: Diagnostics & Troubleshooting
    doc.next_page();
    doc.h1("7. Diagnostics, HyperSAT Audits & Troubleshooting");
    doc.para("Use built-in diagnostics from the HyperDOS prompt or host CLI whenever adapting difficult or timing-sensitive retro software:");
    doc.bullet("IRQ / DMA Conflict Check (CONFIG / MEM)", "Verify sat_ok=true inside MEM or CONFIG output. If enabling Gravis Ultrasound alongside Sound Blaster 16 (audio.gus=true), HyperSAT automatically assigns non-overlapping IRQ and DMA channels without user guesswork.");
    doc.bullet("Timing-Sensitive 8086 Games Run Too Fast", "Run 'CPU 8086' and 'CYCLES 3000' (or lower to 1500-2500 for 4.77 MHz XT loops like Space Quest I or Alley Cat).");
    doc.bullet("3dfx Voodoo2 Visual Clarity vs Authentic CRT Dither", "Toggle 3dfx.bilinear=false for crisp nearest-neighbor retro texels or 3dfx.dither=false for clean 24-bit host output; keep 3dfx.tile_lpt_split=true for optimal multi-core P-core utilization.");
    doc.bullet("Corrupt or Untrusted Archives", "Run zpt_tool verify <file.zpt>. Any 1-bit flip in header, metadata, payload, or directory fails both blob-level and whole-archive SHA-256 verification before execution or unpack.");

    // Page 8: Full-Screen Mode & Live Joypad-to-Keyboard Auto-Mapper
    doc.next_page();
    doc.h1("8. Full-Screen Display (F11) & Live Joypad Auto-Mapping");
    doc.para("HyperDOS 4+ provides instant borderless full-screen gaming across any display aspect ratio together with zero-configuration XInput and WinMM USB joypad hot-plug auto-mapping:");
    doc.bullet("F11 / ALT+ENTER Full-Screen Toggle", "Press F11 (or ALT+ENTER, or click [FULLSCR]) at any time to toggle borderless monitor-native full screen. Set video.fullscreen = true in hyperdos4.cfg (or pass --fullscreen) to launch straight into full screen on startup.");
    doc.bullet("Scaling Modes (video.fullscreen_scale)", "Choose 'aspect' (centered 4:3 with crisp black pillarbox margins), 'fill' (edge-to-edge stretch), or 'integer' (pixel-exact 1x/2x scaling). Enable video.fullscreen_hide_chrome = true to hide the top toolbar/status bar while playing VBE/3dfx/VGA games full screen.");
    doc.bullet("Live Hot-Plug Joypad Auto-Mapping", "With joypad.enabled = true and joypad.auto_map = true, plugging in any XInput Xbox controller or WinMM USB/HID retro gamepad automatically maps its D-Pad, analog stick, shoulders, triggers, and face buttons to DOS INT 16h + 8042 scancodes + gameport 0x201.");
    doc.bullet("Live In-App Joypad Setup & Genre Presets", "Click [JOYPAD] or type JOYPAD to inspect real-time button highlights, switch presets (ARCADE, FPS, PLATFORM, RPG), use LEARN PAD, or click any row + press a keyboard key to bind and auto-save directly to hyperdos4.cfg.");
    doc.code_block(&[
        "JOYPAD PRESET fps                  ; WASD + Arrows + Space + Ctrl/Shift for DOOM/Quake/Duke3D",
        "JOYPAD BIND btn_a SPACE            ; Remap South/A button to SPACE and save to hyperdos4.cfg",
        "JOYPAD AUTO on                     ; Enable live auto-mapping on controller plug-in",
        "FULLSCREEN auto on                 ; Auto-start hyperdos4.exe in F11 borderless full screen",
        "FULLSCREEN scale aspect            ; Options: aspect | fill | integer",
    ]);

    doc.finalize_pdf_bytes()
}

pub fn generate_expert_pdf_guide(out_path: &Path) -> Result<usize, String> {
    let bytes = generate_expert_pdf_bytes();
    if let Some(p) = out_path.parent() {
        if !p.as_os_str().is_empty() {
            let _ = fs::create_dir_all(p);
        }
    }
    fs::write(out_path, &bytes).map_err(|e| format!("write pdf {}: {}", out_path.display(), e))?;
    Ok(bytes.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pdf_guide_generates_valid_multipage_pdf14() {
        let bytes = generate_expert_pdf_bytes();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.starts_with("%PDF-1.4\n"));
        assert!(text.contains("/Count 8"));
        assert!(text.contains("xref\n"));
        assert!(text.trim_end().ends_with("%%EOF"));
        assert!(bytes.len() > 8000);
    }
}
