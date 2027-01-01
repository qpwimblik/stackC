//! `hyperdos4.cfg` Full-Tweak Configuration, CPU Era Profiles (`8086`..`Pentium III`),
//! and HyperSAT Exact IRQ/DMA/UMB Resource Auto-Solver for HyperDOS 4+.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::dos_joypad::{joy_preset_bindings, lookup_dos_key, JoyInput, JoyPollConfig};
use stackc::hypersat::solve_clauses;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuEra {
    Cpu8086,
    Cpu286,
    Cpu386,
    Cpu486,
    Pentium,
    Pentium3,
}

#[derive(Clone, Copy, Debug)]
pub struct CpuFeatures {
    pub era: CpuEra,
    pub name: &'static str,
    pub brand: &'static str,
    pub default_cycles: u32,
    pub has_186: bool,
    pub has_286: bool,
    pub has_386: bool,
    pub has_486: bool,
    pub has_fpu: bool,
    pub has_cpuid: bool,
    pub has_mmx: bool,
    pub has_sse1: bool,
    pub has_3dfx: bool,
    pub default_machine: &'static str,
}

impl CpuEra {
    pub const ALL: [CpuEra; 6] = [
        CpuEra::Cpu8086,
        CpuEra::Cpu286,
        CpuEra::Cpu386,
        CpuEra::Cpu486,
        CpuEra::Pentium,
        CpuEra::Pentium3,
    ];

    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "8086" | "8088" | "xt" => Some(Self::Cpu8086),
            "286" | "80286" | "at" => Some(Self::Cpu286),
            "386" | "80386" | "386dx" => Some(Self::Cpu386),
            "486" | "80486" | "486dx2" | "486dx4" => Some(Self::Cpu486),
            "pentium" | "586" | "p5" => Some(Self::Pentium),
            "pentium3" | "p3" | "piii" | "pentium_3" | "pentium-3" => Some(Self::Pentium3),
            _ => None,
        }
    }

    pub fn features(self) -> CpuFeatures {
        match self {
            CpuEra::Cpu8086 => CpuFeatures {
                era: self,
                name: "8086",
                brand: "Intel 8086/8088 @ 4.77-10 MHz",
                default_cycles: 3000,
                has_186: false,
                has_286: false,
                has_386: false,
                has_486: false,
                has_fpu: false,
                has_cpuid: false,
                has_mmx: false,
                has_sse1: false,
                has_3dfx: false,
                default_machine: "vga",
            },
            CpuEra::Cpu286 => CpuFeatures {
                era: self,
                name: "286",
                brand: "Intel 80286 @ 12-20 MHz",
                default_cycles: 9000,
                has_186: true,
                has_286: true,
                has_386: false,
                has_486: false,
                has_fpu: false,
                has_cpuid: false,
                has_mmx: false,
                has_sse1: false,
                has_3dfx: false,
                default_machine: "vga",
            },
            CpuEra::Cpu386 => CpuFeatures {
                era: self,
                name: "386",
                brand: "Intel 80386DX @ 33 MHz",
                default_cycles: 18000,
                has_186: true,
                has_286: true,
                has_386: true,
                has_486: false,
                has_fpu: false,
                has_cpuid: false,
                has_mmx: false,
                has_sse1: false,
                has_3dfx: false,
                default_machine: "vga",
            },
            CpuEra::Cpu486 => CpuFeatures {
                era: self,
                name: "486",
                brand: "Intel i486DX2/DX4 @ 66-100 MHz",
                default_cycles: 36000,
                has_186: true,
                has_286: true,
                has_386: true,
                has_486: true,
                has_fpu: true,
                has_cpuid: true,
                has_mmx: false,
                has_sse1: false,
                has_3dfx: false,
                default_machine: "vesa_vbe",
            },
            CpuEra::Pentium => CpuFeatures {
                era: self,
                name: "pentium",
                brand: "Intel Pentium MMX @ 200 MHz",
                default_cycles: 75000,
                has_186: true,
                has_286: true,
                has_386: true,
                has_486: true,
                has_fpu: true,
                has_cpuid: true,
                has_mmx: true,
                has_sse1: false,
                has_3dfx: true,
                default_machine: "vesa_vbe",
            },
            CpuEra::Pentium3 => CpuFeatures {
                era: self,
                name: "pentium3",
                brand: "Intel Pentium III Katmai/Coppermine (SSE+3dfx)",
                default_cycles: 160000,
                has_186: true,
                has_286: true,
                has_386: true,
                has_486: true,
                has_fpu: true,
                has_cpuid: true,
                has_mmx: true,
                has_sse1: true,
                has_3dfx: true,
                default_machine: "3dfx_voodoo",
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct DosConfig {
    // [cpu]
    pub cpu_profile: CpuEra,
    pub cycles: String, // "auto" | "max" | fixed number
    pub core: String,
    pub fpu: bool,
    pub mmx: bool,
    pub sse: bool,
    pub smc_trit64: bool,
    pub icache_hyperfocal: bool,
    pub auto_speed_detect: bool,
    // [engine]
    pub engine_backend: String, // auto | native | beast
    pub engine_auto_download: bool,
    pub engine_custom_path: String,
    pub engine_shader: String, // auto | crt | hyperdos_crt | sharp | none
    // [dos]
    pub dos_version: String,
    pub umb: bool,
    pub hma: bool,
    pub xms_mb: u32,
    pub ems_mb: u32,
    pub dpmi: bool,
    pub files: u32,
    pub buffers: u32,
    pub conventional_free_kb: u32,
    pub sat_auto_config: bool,
    // [video]
    pub machine: String, // cga | ega | vga | vesa_vbe | 3dfx_voodoo
    pub vbe_width: u32,
    pub vbe_height: u32,
    pub vbe_bpp: u32,
    pub vbe_lfb: bool,
    pub scaler: String, // none | sharp2x | sharp_vivid | crt_hyperfocal
    pub crt_scanlines: f32,
    pub crt_asinh_bloom: f32,
    pub crt_preset: String, // auto | trinitron | shadowmask | slotmask | composite | pvm | sharp_vivid
    pub crt_phosphor_gamut: String, // p22 | smpte_c | srgb
    pub crt_vibrance: f32,
    pub crt_halation: f32,
    pub crt_mask_strength: f32,
    pub crt_curvature: f32,
    pub crt_convergence: f32,
    pub upscaler_detail_w158: f32,
    pub cga_composite: bool,
    pub hercules_phosphor: String, // green | amber | white
    pub vga_doublescan: bool,
    pub voodoo_22bit_filter: bool,
    pub crt_clarity: f32,
    pub upscaler_diagonal_aa: bool,
    pub crt_dither_10bit: bool,
    pub aspect_correct: bool,
    pub dirty_tile_trit64: bool,
    pub frameskip: u32,
    pub vsync: bool,
    pub fullscreen: bool,
    pub fullscreen_scale: String, // aspect | fill | integer
    pub fullscreen_hide_chrome: bool,
    // [joypad]
    pub joypad_enabled: bool,
    pub joypad_auto_map: bool,
    pub joypad_hotplug_ms: u32,
    pub joypad_deadzone: f32,
    pub joypad_preset: String,
    pub joypad_map: [String; 14],
    // [3dfx]
    pub tdfx_enabled: bool,
    pub tdfx_model: String,
    pub tdfx_vram_mb: u32,
    pub tdfx_threads: u32,
    pub tdfx_bilinear: bool,
    pub tdfx_dither: bool,
    pub tdfx_fog: bool,
    pub tdfx_zbuffer_24bit: bool,
    pub tdfx_tile_lpt_split: bool,
    pub tdfx_resolution_scale: u32,
    // [audio]
    pub sb_type: String,
    pub sb_base: u16,
    pub sb_irq: u8,
    pub sb_dma: u8,
    pub sb_hdma: u8,
    pub opl_mode: String,
    pub opl_rate: u32,
    pub gus: bool,
    pub pc_speaker: bool,
    pub mpu401: bool,
    pub midi_soundfont: String,
    pub hypermidi_hifi: bool,
    // [storage]
    pub zpt_cow_overlay: bool,
    pub zpt_verify_sha256: bool,
    pub atomic_save_backup: bool,
    // [autoexec]
    pub autoexec: Vec<String>,
}

impl Default for DosConfig {
    fn default() -> Self {
        Self {
            cpu_profile: CpuEra::Pentium3,
            cycles: "auto".into(),
            core: "hybrid_o1".into(),
            fpu: true,
            mmx: true,
            sse: true,
            smc_trit64: true,
            icache_hyperfocal: true,
            auto_speed_detect: true,
            engine_backend: "auto".into(),
            engine_auto_download: true,
            engine_custom_path: String::new(),
            engine_shader: "auto".into(),
            dos_version: "4.10".into(),
            umb: true,
            hma: true,
            xms_mb: 64,
            ems_mb: 32,
            dpmi: true,
            files: 60,
            buffers: 30,
            conventional_free_kb: 628,
            sat_auto_config: true,
            machine: "3dfx_voodoo".into(),
            vbe_width: 1024,
            vbe_height: 768,
            vbe_bpp: 32,
            vbe_lfb: true,
            scaler: "crt_hyperfocal".into(),
            crt_scanlines: 0.24,
            crt_asinh_bloom: 0.32,
            crt_preset: "auto".into(),
            crt_phosphor_gamut: "p22".into(),
            crt_vibrance: 0.28,
            crt_halation: 0.24,
            crt_mask_strength: 0.36,
            crt_curvature: 0.025,
            crt_convergence: 0.10,
            upscaler_detail_w158: 0.42,
            cga_composite: false,
            hercules_phosphor: "green".into(),
            vga_doublescan: true,
            voodoo_22bit_filter: true,
            crt_clarity: 0.24,
            upscaler_diagonal_aa: true,
            crt_dither_10bit: true,
            aspect_correct: true,
            dirty_tile_trit64: true,
            frameskip: 0,
            vsync: true,
            fullscreen: false,
            fullscreen_scale: "aspect".into(),
            fullscreen_hide_chrome: true,
            joypad_enabled: true,
            joypad_auto_map: true,
            joypad_hotplug_ms: 400,
            joypad_deadzone: 0.25,
            joypad_preset: "arcade".into(),
            joypad_map: joy_preset_bindings("arcade"),
            tdfx_enabled: true,
            tdfx_model: "voodoo2".into(),
            tdfx_vram_mb: 12,
            tdfx_threads: 0,
            tdfx_bilinear: true,
            tdfx_dither: true,
            tdfx_fog: true,
            tdfx_zbuffer_24bit: true,
            tdfx_tile_lpt_split: true,
            tdfx_resolution_scale: 1,
            sb_type: "sb16".into(),
            sb_base: 0x220,
            sb_irq: 5,
            sb_dma: 1,
            sb_hdma: 5,
            opl_mode: "opl3".into(),
            opl_rate: 44100,
            gus: false,
            pc_speaker: true,
            mpu401: true,
            midi_soundfont: String::new(),
            hypermidi_hifi: true,
            zpt_cow_overlay: true,
            zpt_verify_sha256: true,
            atomic_save_backup: true,
            autoexec: vec![
                "ECHO HyperDOS 4.10+ Ready (8086..Pentium III + 3dfx + .ZPT)".into(),
            ],
        }
    }
}

fn parse_bool(s: &str, fallback: bool) -> bool {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => fallback,
    }
}

fn parse_u16_hex_or_dec(s: &str, fallback: u16) -> u16 {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).unwrap_or(fallback)
    } else {
        t.parse::<u16>().unwrap_or(fallback)
    }
}

impl DosConfig {
    pub fn apply_era_preset(&mut self, era: CpuEra) {
        let f = era.features();
        self.cpu_profile = era;
        self.fpu = f.has_fpu;
        self.mmx = f.has_mmx;
        self.sse = f.has_sse1;
        self.tdfx_enabled = f.has_3dfx;
        self.machine = f.default_machine.to_string();
    }

    pub fn apply_joypad_preset(&mut self, preset: &str) {
        let p = match preset.trim().to_ascii_lowercase().as_str() {
            "fps" | "platformer" | "rpg" | "arcade" => preset.trim().to_ascii_lowercase(),
            _ => "arcade".to_string(),
        };
        self.joypad_preset = p.clone();
        self.joypad_map = joy_preset_bindings(&p);
    }

    pub fn joy_poll_cfg(&self) -> JoyPollConfig<'_> {
        JoyPollConfig {
            enabled: self.joypad_enabled,
            auto_map: self.joypad_auto_map,
            hotplug_ms: self.joypad_hotplug_ms,
            deadzone: self.joypad_deadzone,
            preset: &self.joypad_preset,
            map: &self.joypad_map,
        }
    }

    pub fn set_key(&mut self, key: &str, val: &str) -> Result<(), String> {
        let k = key.trim().to_ascii_lowercase();
        let v = val.trim();
        match k.as_str() {
            "cpu.profile" => {
                let era = CpuEra::from_str(v).ok_or_else(|| format!("unknown cpu.profile: {}", v))?;
                self.cpu_profile = era;
            }
            "cpu.cycles" => self.cycles = v.to_string(),
            "cpu.core" => self.core = v.to_string(),
            "cpu.fpu" => self.fpu = parse_bool(v, self.fpu),
            "cpu.mmx" => self.mmx = parse_bool(v, self.mmx),
            "cpu.sse" => self.sse = parse_bool(v, self.sse),
            "cpu.smc_trit64" => self.smc_trit64 = parse_bool(v, self.smc_trit64),
            "cpu.icache_hyperfocal" => self.icache_hyperfocal = parse_bool(v, self.icache_hyperfocal),
            "cpu.auto_speed_detect" => self.auto_speed_detect = parse_bool(v, self.auto_speed_detect),
            "engine.backend" => {
                let b = v.to_ascii_lowercase();
                if matches!(b.as_str(), "auto" | "native" | "beast") {
                    self.engine_backend = b;
                } else {
                    return Err(format!("invalid engine.backend '{}' (use auto|native|beast)", v));
                }
            }
            "engine.auto_download" => self.engine_auto_download = parse_bool(v, self.engine_auto_download),
            "engine.custom_path" => self.engine_custom_path = v.to_string(),
            "engine.shader" => {
                let s = v.to_ascii_lowercase();
                if matches!(s.as_str(), "auto" | "crt" | "hyperdos_crt" | "sharp" | "none") {
                    self.engine_shader = s;
                } else {
                    return Err(format!("invalid engine.shader '{}' (use auto|crt|hyperdos_crt|sharp|none)", v));
                }
            }
            "dos.version" => self.dos_version = v.to_string(),
            "dos.umb" => self.umb = parse_bool(v, self.umb),
            "dos.hma" => self.hma = parse_bool(v, self.hma),
            "dos.xms_mb" => self.xms_mb = v.parse().unwrap_or(self.xms_mb),
            "dos.ems_mb" => self.ems_mb = v.parse().unwrap_or(self.ems_mb),
            "dos.dpmi" => self.dpmi = parse_bool(v, self.dpmi),
            "dos.files" => self.files = v.parse().unwrap_or(self.files),
            "dos.buffers" => self.buffers = v.parse().unwrap_or(self.buffers),
            "dos.conventional_free_kb" => self.conventional_free_kb = v.parse().unwrap_or(self.conventional_free_kb),
            "dos.sat_auto_config" => self.sat_auto_config = parse_bool(v, self.sat_auto_config),
            "video.machine" => self.machine = v.to_ascii_lowercase(),
            "video.vbe_width" => self.vbe_width = v.parse().unwrap_or(self.vbe_width).clamp(320, 1920),
            "video.vbe_height" => self.vbe_height = v.parse().unwrap_or(self.vbe_height).clamp(200, 1200),
            "video.vbe_bpp" => self.vbe_bpp = v.parse().unwrap_or(self.vbe_bpp),
            "video.vbe_lfb" => self.vbe_lfb = parse_bool(v, self.vbe_lfb),
            "video.scaler" => {
                let s = v.to_ascii_lowercase();
                if matches!(s.as_str(), "none" | "sharp2x" | "sharp_vivid" | "crt_hyperfocal") {
                    self.scaler = s;
                } else {
                    return Err(format!("invalid video.scaler '{}' (use none|sharp2x|sharp_vivid|crt_hyperfocal)", v));
                }
            }
            "video.crt_scanlines" => self.crt_scanlines = v.parse().unwrap_or(self.crt_scanlines).clamp(0.0, 1.0),
            "video.crt_asinh_bloom" => self.crt_asinh_bloom = v.parse().unwrap_or(self.crt_asinh_bloom).clamp(0.0, 1.0),
            "video.crt_preset" => {
                let s = v.to_ascii_lowercase();
                if matches!(s.as_str(), "auto" | "trinitron" | "shadowmask" | "slotmask" | "composite" | "pvm" | "sharp_vivid") {
                    self.crt_preset = s;
                } else {
                    return Err(format!("invalid video.crt_preset '{}'", v));
                }
            }
            "video.crt_phosphor_gamut" => {
                let s = v.to_ascii_lowercase();
                if matches!(s.as_str(), "p22" | "smpte_c" | "srgb") {
                    self.crt_phosphor_gamut = s;
                } else {
                    return Err(format!("invalid video.crt_phosphor_gamut '{}' (use p22|smpte_c|srgb)", v));
                }
            }
            "video.crt_vibrance" => self.crt_vibrance = v.parse().unwrap_or(self.crt_vibrance).clamp(0.0, 1.0),
            "video.crt_halation" => self.crt_halation = v.parse().unwrap_or(self.crt_halation).clamp(0.0, 1.0),
            "video.crt_mask_strength" => self.crt_mask_strength = v.parse().unwrap_or(self.crt_mask_strength).clamp(0.0, 1.0),
            "video.crt_curvature" => self.crt_curvature = v.parse().unwrap_or(self.crt_curvature).clamp(0.0, 0.12),
            "video.crt_convergence" => self.crt_convergence = v.parse().unwrap_or(self.crt_convergence).clamp(0.0, 0.5),
            "video.upscaler_detail_w158" => self.upscaler_detail_w158 = v.parse().unwrap_or(self.upscaler_detail_w158).clamp(0.0, 1.0),
            "video.cga_composite" => self.cga_composite = parse_bool(v, self.cga_composite),
            "video.hercules_phosphor" => {
                let s = v.to_ascii_lowercase();
                if matches!(s.as_str(), "green" | "amber" | "white") {
                    self.hercules_phosphor = s;
                } else {
                    return Err(format!("invalid video.hercules_phosphor '{}' (use green|amber|white)", v));
                }
            }
            "video.vga_doublescan" => self.vga_doublescan = parse_bool(v, self.vga_doublescan),
            "video.voodoo_22bit_filter" => self.voodoo_22bit_filter = parse_bool(v, self.voodoo_22bit_filter),
            "video.crt_clarity" => self.crt_clarity = v.parse().unwrap_or(self.crt_clarity).clamp(0.0, 1.0),
            "video.upscaler_diagonal_aa" => self.upscaler_diagonal_aa = parse_bool(v, self.upscaler_diagonal_aa),
            "video.crt_dither_10bit" => self.crt_dither_10bit = parse_bool(v, self.crt_dither_10bit),
            "video.aspect_correct" => self.aspect_correct = parse_bool(v, self.aspect_correct),
            "video.dirty_tile_trit64" => self.dirty_tile_trit64 = parse_bool(v, self.dirty_tile_trit64),
            "video.frameskip" => self.frameskip = v.parse().unwrap_or(self.frameskip),
            "video.vsync" => self.vsync = parse_bool(v, self.vsync),
            "video.fullscreen" => self.fullscreen = parse_bool(v, self.fullscreen),
            "video.fullscreen_scale" => {
                let s = v.to_ascii_lowercase();
                if matches!(s.as_str(), "aspect" | "fill" | "integer") {
                    self.fullscreen_scale = s;
                } else {
                    return Err(format!("invalid video.fullscreen_scale '{}' (use aspect|fill|integer)", v));
                }
            }
            "video.fullscreen_hide_chrome" => self.fullscreen_hide_chrome = parse_bool(v, self.fullscreen_hide_chrome),
            "joypad.enabled" => self.joypad_enabled = parse_bool(v, self.joypad_enabled),
            "joypad.auto_map" => self.joypad_auto_map = parse_bool(v, self.joypad_auto_map),
            "joypad.hotplug_ms" => self.joypad_hotplug_ms = v.parse().unwrap_or(self.joypad_hotplug_ms).clamp(50, 5000),
            "joypad.deadzone" => self.joypad_deadzone = v.parse().unwrap_or(self.joypad_deadzone).clamp(0.05, 0.85),
            "joypad.preset" => {
                let p = v.to_ascii_lowercase();
                if p == "custom" {
                    self.joypad_preset = p;
                } else {
                    self.apply_joypad_preset(&p);
                }
            }
            _ if k.starts_with("joypad.") => {
                let slot_name = &k["joypad.".len()..];
                let inp = JoyInput::from_name(slot_name)
                    .ok_or_else(|| format!("unknown joypad input '{}'", slot_name))?;
                let spec = lookup_dos_key(v)
                    .ok_or_else(|| format!("unknown DOS key '{}' for joypad.{}", v, slot_name))?;
                self.joypad_map[inp.index()] = spec.name.to_string();
            }
            "3dfx.enabled" => self.tdfx_enabled = parse_bool(v, self.tdfx_enabled),
            "3dfx.model" => self.tdfx_model = v.to_ascii_lowercase(),
            "3dfx.vram_mb" => self.tdfx_vram_mb = v.parse().unwrap_or(self.tdfx_vram_mb),
            "3dfx.threads" => self.tdfx_threads = v.parse().unwrap_or(self.tdfx_threads),
            "3dfx.bilinear" => self.tdfx_bilinear = parse_bool(v, self.tdfx_bilinear),
            "3dfx.dither" => self.tdfx_dither = parse_bool(v, self.tdfx_dither),
            "3dfx.fog" => self.tdfx_fog = parse_bool(v, self.tdfx_fog),
            "3dfx.zbuffer_24bit" => self.tdfx_zbuffer_24bit = parse_bool(v, self.tdfx_zbuffer_24bit),
            "3dfx.tile_lpt_split" => self.tdfx_tile_lpt_split = parse_bool(v, self.tdfx_tile_lpt_split),
            "3dfx.resolution_scale" => self.tdfx_resolution_scale = v.parse().unwrap_or(self.tdfx_resolution_scale).clamp(1, 2),
            "audio.sb_type" => self.sb_type = v.to_ascii_lowercase(),
            "audio.sb_base" => self.sb_base = parse_u16_hex_or_dec(v, self.sb_base),
            "audio.sb_irq" => self.sb_irq = v.parse().unwrap_or(self.sb_irq),
            "audio.sb_dma" => self.sb_dma = v.parse().unwrap_or(self.sb_dma),
            "audio.sb_hdma" => self.sb_hdma = v.parse().unwrap_or(self.sb_hdma),
            "audio.opl_mode" => self.opl_mode = v.to_ascii_lowercase(),
            "audio.opl_rate" => self.opl_rate = v.parse().unwrap_or(self.opl_rate),
            "audio.gus" => self.gus = parse_bool(v, self.gus),
            "audio.pc_speaker" => self.pc_speaker = parse_bool(v, self.pc_speaker),
            "audio.mpu401" => self.mpu401 = parse_bool(v, self.mpu401),
            "audio.midi_soundfont" => self.midi_soundfont = v.to_string(),
            "audio.hypermidi_hifi" => self.hypermidi_hifi = parse_bool(v, self.hypermidi_hifi),
            "storage.zpt_cow_overlay" => self.zpt_cow_overlay = parse_bool(v, self.zpt_cow_overlay),
            "storage.zpt_verify_sha256" => self.zpt_verify_sha256 = parse_bool(v, self.zpt_verify_sha256),
            "storage.atomic_save_backup" => self.atomic_save_backup = parse_bool(v, self.atomic_save_backup),
            _ => return Err(format!("unknown cfg key: {}", key)),
        }
        Ok(())
    }

    pub fn from_ini_str(src: &str) -> Self {
        let mut cfg = Self::default();
        let mut section = String::new();
        let mut saw_autoexec = false;
        for raw_line in src.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_ascii_lowercase();
                if section == "autoexec" && !saw_autoexec {
                    cfg.autoexec.clear();
                    saw_autoexec = true;
                }
                continue;
            }
            if section == "autoexec" {
                cfg.autoexec.push(line.to_string());
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                let clean_v = v.split('#').next().unwrap_or(v).trim();
                let full_k = if section.is_empty() {
                    k.trim().to_string()
                } else {
                    format!("{}.{}", section, k.trim())
                };
                let _ = cfg.set_key(&full_k, clean_v);
            }
        }
        cfg
    }

    pub fn to_ini_string(&self) -> String {
        let mut out = String::with_capacity(2048);
        out.push_str("# HyperDOS 4+ Master Configuration (`hyperdos4.cfg`)\n");
        out.push_str("# Supports total quality & compatibility tweaking from 8086 XT up to Pentium III + 3dfx.\n\n");
        out.push_str("[cpu]\n");
        out.push_str(&format!("profile = {}          # 8086 | 286 | 386 | 486 | pentium | pentium3\n", self.cpu_profile.features().name));
        out.push_str(&format!("cycles = {}             # auto | max | fixed instruction budget\n", self.cycles));
        out.push_str(&format!("core = {}\n", self.core));
        out.push_str(&format!("fpu = {}\n", self.fpu));
        out.push_str(&format!("mmx = {}\n", self.mmx));
        out.push_str(&format!("sse = {}\n", self.sse));
        out.push_str(&format!("smc_trit64 = {}         # BalTrit64 self-modifying-code 4KB page tracker\n", self.smc_trit64));
        out.push_str(&format!("icache_hyperfocal = {}\n", self.icache_hyperfocal));
        out.push_str(&format!("auto_speed_detect = {}\n\n", self.auto_speed_detect));

        out.push_str("[engine]\n");
        out.push_str(&format!("backend = {}            # auto | native | beast (auto hands DOS/4GW/LE/3dfx games to Beast)\n", self.engine_backend));
        out.push_str(&format!("auto_download = {}      # auto-fetch portable DOSBox-Staging x64 runtime if missing\n", self.engine_auto_download));
        out.push_str(&format!("custom_path = {}\n", self.engine_custom_path));
        out.push_str(&format!("shader = {}             # auto | crt | sharp | none\n\n", self.engine_shader));

        out.push_str("[dos]\n");
        out.push_str(&format!("version = {}\n", self.dos_version));
        out.push_str(&format!("umb = {}\n", self.umb));
        out.push_str(&format!("hma = {}\n", self.hma));
        out.push_str(&format!("xms_mb = {}\n", self.xms_mb));
        out.push_str(&format!("ems_mb = {}\n", self.ems_mb));
        out.push_str(&format!("dpmi = {}\n", self.dpmi));
        out.push_str(&format!("files = {}\n", self.files));
        out.push_str(&format!("buffers = {}\n", self.buffers));
        out.push_str(&format!("conventional_free_kb = {}\n", self.conventional_free_kb));
        out.push_str(&format!("sat_auto_config = {}    # HyperSAT exact IRQ/DMA/UMB conflict solver\n\n", self.sat_auto_config));

        out.push_str("[video]\n");
        out.push_str(&format!("machine = {}      # hercules | cga | tandy | ega | vga | vesa_vbe | 3dfx_voodoo\n", self.machine));
        out.push_str(&format!("vbe_width = {}\n", self.vbe_width));
        out.push_str(&format!("vbe_height = {}\n", self.vbe_height));
        out.push_str(&format!("vbe_bpp = {}\n", self.vbe_bpp));
        out.push_str(&format!("vbe_lfb = {}\n", self.vbe_lfb));
        out.push_str(&format!("scaler = {}    # none | sharp2x | sharp_vivid | crt_hyperfocal\n", self.scaler));
        out.push_str(&format!("crt_scanlines = {:.2}\n", self.crt_scanlines));
        out.push_str(&format!("crt_asinh_bloom = {:.2}\n", self.crt_asinh_bloom));
        out.push_str(&format!("crt_preset = {}    # auto | trinitron | shadowmask | slotmask | composite | pvm | sharp_vivid\n", self.crt_preset));
        out.push_str(&format!("crt_phosphor_gamut = {}   # p22 | smpte_c | srgb\n", self.crt_phosphor_gamut));
        out.push_str(&format!("crt_vibrance = {:.2}\n", self.crt_vibrance));
        out.push_str(&format!("crt_halation = {:.2}\n", self.crt_halation));
        out.push_str(&format!("crt_mask_strength = {:.2}\n", self.crt_mask_strength));
        out.push_str(&format!("crt_curvature = {:.3}\n", self.crt_curvature));
        out.push_str(&format!("crt_convergence = {:.2}\n", self.crt_convergence));
        out.push_str(&format!("upscaler_detail_w158 = {:.2}\n", self.upscaler_detail_w158));
        out.push_str(&format!("cga_composite = {}\n", self.cga_composite));
        out.push_str(&format!("hercules_phosphor = {}    # green | amber | white\n", self.hercules_phosphor));
        out.push_str(&format!("vga_doublescan = {}\n", self.vga_doublescan));
        out.push_str(&format!("voodoo_22bit_filter = {}\n", self.voodoo_22bit_filter));
        out.push_str(&format!("crt_clarity = {:.2}\n", self.crt_clarity));
        out.push_str(&format!("upscaler_diagonal_aa = {}\n", self.upscaler_diagonal_aa));
        out.push_str(&format!("crt_dither_10bit = {}\n", self.crt_dither_10bit));
        out.push_str(&format!("aspect_correct = {}\n", self.aspect_correct));
        out.push_str(&format!("dirty_tile_trit64 = {}\n", self.dirty_tile_trit64));
        out.push_str(&format!("frameskip = {}\n", self.frameskip));
        out.push_str(&format!("vsync = {}\n", self.vsync));
        out.push_str(&format!("fullscreen = {}         # true = auto-start F11 borderless full screen\n", self.fullscreen));
        out.push_str(&format!("fullscreen_scale = {}   # aspect | fill | integer\n", self.fullscreen_scale));
        out.push_str(&format!("fullscreen_hide_chrome = {} # hide toolbar/status bar during fullscreen game/demo\n\n", self.fullscreen_hide_chrome));

        out.push_str("[joypad]\n");
        out.push_str(&format!("enabled = {}\n", self.joypad_enabled));
        out.push_str(&format!("auto_map = {}           # live auto-map connected XInput/WinMM joypads to DOS keys\n", self.joypad_auto_map));
        out.push_str(&format!("hotplug_ms = {}\n", self.joypad_hotplug_ms));
        out.push_str(&format!("deadzone = {:.2}\n", self.joypad_deadzone));
        out.push_str(&format!("preset = {}             # arcade | fps | platformer | rpg | custom\n", self.joypad_preset));
        for inp in JoyInput::ALL {
            out.push_str(&format!("{} = {}\n", inp.cfg_key(), self.joypad_map[inp.index()]));
        }
        out.push('\n');

        out.push_str("[3dfx]\n");
        out.push_str(&format!("enabled = {}\n", self.tdfx_enabled));
        out.push_str(&format!("model = {}\n", self.tdfx_model));
        out.push_str(&format!("vram_mb = {}\n", self.tdfx_vram_mb));
        out.push_str(&format!("threads = {}            # 0 = auto ParallelPool P-cores\n", self.tdfx_threads));
        out.push_str(&format!("bilinear = {}\n", self.tdfx_bilinear));
        out.push_str(&format!("dither = {}\n", self.tdfx_dither));
        out.push_str(&format!("fog = {}\n", self.tdfx_fog));
        out.push_str(&format!("zbuffer_24bit = {}\n", self.tdfx_zbuffer_24bit));
        out.push_str(&format!("tile_lpt_split = {}\n", self.tdfx_tile_lpt_split));
        out.push_str(&format!("resolution_scale = {}\n\n", self.tdfx_resolution_scale));

        out.push_str("[audio]\n");
        out.push_str(&format!("sb_type = {}\n", self.sb_type));
        out.push_str(&format!("sb_base = 0x{:X}\n", self.sb_base));
        out.push_str(&format!("sb_irq = {}\n", self.sb_irq));
        out.push_str(&format!("sb_dma = {}\n", self.sb_dma));
        out.push_str(&format!("sb_hdma = {}\n", self.sb_hdma));
        out.push_str(&format!("opl_mode = {}\n", self.opl_mode));
        out.push_str(&format!("opl_rate = {}\n", self.opl_rate));
        out.push_str(&format!("gus = {}\n", self.gus));
        out.push_str(&format!("pc_speaker = {}\n", self.pc_speaker));
        out.push_str(&format!("mpu401 = {}\n", self.mpu401));
        out.push_str(&format!("midi_soundfont = {}\n", self.midi_soundfont));
        out.push_str(&format!("hypermidi_hifi = {}\n\n", self.hypermidi_hifi));

        out.push_str("[storage]\n");
        out.push_str(&format!("zpt_cow_overlay = {}\n", self.zpt_cow_overlay));
        out.push_str(&format!("zpt_verify_sha256 = {}\n", self.zpt_verify_sha256));
        out.push_str(&format!("atomic_save_backup = {}\n\n", self.atomic_save_backup));

        out.push_str("[autoexec]\n");
        for cmd in &self.autoexec {
            out.push_str(cmd);
            out.push('\n');
        }
        out
    }

    pub fn effective_cycles(&self) -> u32 {
        match self.cycles.trim().to_ascii_lowercase().as_str() {
            "auto" => self.cpu_profile.features().default_cycles,
            "max" => 500_000,
            other => other.parse::<u32>().unwrap_or_else(|_| self.cpu_profile.features().default_cycles).max(500),
        }
    }
}

pub fn load_or_create_cfg(path: &Path) -> Result<DosConfig, String> {
    if path.is_file() {
        let s = fs::read_to_string(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
        return Ok(DosConfig::from_ini_str(&s));
    }
    let cfg = DosConfig::default();
    save_cfg(path, &cfg)?;
    Ok(cfg)
}

pub fn save_cfg(path: &Path, cfg: &DosConfig) -> Result<(), String> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            let _ = fs::create_dir_all(p);
        }
    }
    let tmp = path.with_extension("cfg.tmp");
    let bak = path.with_extension("cfg.bak");
    fs::write(&tmp, cfg.to_ini_string()).map_err(|e| format!("write {}: {}", tmp.display(), e))?;
    if path.exists() {
        if cfg.atomic_save_backup {
            let _ = fs::remove_file(&bak);
            fs::rename(path, &bak).map_err(|e| format!("backup {}: {}", path.display(), e))?;
            if let Err(e) = fs::rename(&tmp, path) {
                let _ = fs::rename(&bak, path);
                return Err(format!("rename {}: {}", path.display(), e));
            }
        } else {
            let _ = fs::remove_file(&bak);
            fs::rename(path, &bak).map_err(|e| format!("backup {}: {}", path.display(), e))?;
            if let Err(e) = fs::rename(&tmp, path) {
                let _ = fs::rename(&bak, path);
                return Err(format!("rename {}: {}", path.display(), e));
            }
            let _ = fs::remove_file(&bak);
        }
    } else {
        fs::rename(&tmp, path).map_err(|e| format!("rename {}: {}", path.display(), e))?;
    }
    Ok(())
}

fn dir_is_writable_non_pf(dir: &Path) -> bool {
    let norm = dir.to_string_lossy().to_ascii_lowercase();
    if norm.contains("\\program files") || norm.contains("/program files") {
        return false;
    }
    let probe = dir.join(format!(".hdos_probe_{}", std::process::id()));
    if fs::write(&probe, b"ok").is_ok() {
        let _ = fs::remove_file(&probe);
        true
    } else {
        false
    }
}

pub fn user_appdata_root() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA") {
        if !appdata.trim().is_empty() {
            return PathBuf::from(appdata).join("HyperDOS4");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".hyperdos4");
        }
    }
    std::env::temp_dir().join("HyperDOS4")
}

/// Resolves `hyperdos4.cfg` safely: respects explicit `--cfg`, uses `./hyperdos4.cfg` when
/// writable outside Program Files, and otherwise isolates per-user config in `%APPDATA%\HyperDOS4`.
pub fn resolve_user_cfg_path(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(p) = explicit {
        return p;
    }
    if let Ok(cwd) = std::env::current_dir() {
        if dir_is_writable_non_pf(&cwd) {
            return cwd.join("hyperdos4.cfg");
        }
    }
    let user_cfg = user_appdata_root().join("hyperdos4.cfg");
    if !user_cfg.exists() {
        if let Some(par) = user_cfg.parent() {
            let _ = fs::create_dir_all(par);
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(exe_dir) = exe.parent() {
                let shipped = exe_dir.join("hyperdos4.cfg");
                if shipped.is_file() {
                    let _ = fs::copy(&shipped, &user_cfg);
                }
            }
        }
    }
    user_cfg
}

/// Resolves a writable CoW save overlay directory for immutable `.zpt` archives.
pub fn resolve_user_cow_dir(zpt_path: &Path) -> PathBuf {
    if let Some(par) = zpt_path.parent() {
        if !par.as_os_str().is_empty() && dir_is_writable_non_pf(par) {
            return zpt_path.with_extension("zpt.cow");
        }
    }
    let stem = zpt_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("collection");
    user_appdata_root().join("cow").join(stem)
}

#[derive(Clone, Debug)]
pub struct DosResourcePlan {
    pub sat_ok: bool,
    pub solve_ms: f64,
    pub sb_irq: u8,
    pub sb_dma: u8,
    pub sb_hdma: u8,
    pub mpu_irq: u8,
    pub gus_irq: Option<u8>,
    pub gus_dma: Option<u8>,
    pub blaster_env: String,
    pub umb_map: Vec<(&'static str, &'static str)>,
    pub conventional_free_kb: u32,
}

fn add_exactly_one(clauses: &mut Vec<Vec<i32>>, vars: &[i32]) {
    clauses.push(vars.to_vec());
    for i in 0..vars.len() {
        for j in (i + 1)..vars.len() {
            clauses.push(vec![-vars[i], -vars[j]]);
        }
    }
}

/// Solves a real CNF constraint problem for non-overlapping IRQs, DMAs, and UMB segments via HyperSAT.
pub fn solve_dos_resources_sat(cfg: &DosConfig) -> DosResourcePlan {
    let t0 = Instant::now();
    // IRQ pool: [2, 3, 5, 7, 10, 11]; Devices: SB(0), MPU(1), GUS(2), CDROM(3)
    // DMA pool: [0, 1, 3, 5, 6, 7]; Devices: SB_LO(4), SB_HI(5), GUS_DMA(6)
    // UMB pool: [C800, D000, D800, E000, E800]; TSRs: HIMEM_UMB(7), MSCDEX(8), MOUSE(9), GLIDE_STUB(10)
    const IRQS: [u8; 6] = [2, 3, 5, 7, 10, 11];
    const DMAS: [u8; 6] = [0, 1, 3, 5, 6, 7];
    const UMBS: [&str; 5] = ["C800", "D000", "D800", "E000", "E800"];

    let irq_var = |dev: usize, slot: usize| -> i32 { (dev * 6 + slot + 1) as i32 };
    let dma_var = |dev: usize, slot: usize| -> i32 { (24 + dev * 6 + slot + 1) as i32 };
    let umb_var = |tsr: usize, slot: usize| -> i32 { (42 + tsr * 5 + slot + 1) as i32 };
    let n_vars = 62usize;

    let mut clauses: Vec<Vec<i32>> = Vec::with_capacity(180);
    // Prefer cfg.sb_irq by pinning it unless disabled
    let sb_pref_slot = IRQS.iter().position(|&q| q == cfg.sb_irq).unwrap_or(2);
    clauses.push(vec![irq_var(0, sb_pref_slot)]);
    // Each IRQ device gets exactly 1 IRQ; no two devices share an IRQ slot
    let irq_devs = if cfg.gus { 4 } else { 3 };
    for d in 0..4usize {
        let vars: Vec<i32> = (0..6).map(|s| irq_var(d, s)).collect();
        add_exactly_one(&mut clauses, &vars);
    }
    for s in 0..6usize {
        for d1 in 0..irq_devs {
            for d2 in (d1 + 1)..irq_devs {
                clauses.push(vec![-irq_var(d1, s), -irq_var(d2, s)]);
            }
        }
    }
    // SB DMA in low 0..=3 (indices 0..3), SB HDMA in high 5..=7 (indices 3..6), GUS DMA != SB DMA
    let sb_lo: Vec<i32> = (0..3).map(|s| dma_var(0, s)).collect();
    add_exactly_one(&mut clauses, &sb_lo);
    let dma_lo_pref = DMAS[..3].iter().position(|&d| d == cfg.sb_dma).unwrap_or(1);
    clauses.push(vec![dma_var(0, dma_lo_pref)]);
    let sb_hi: Vec<i32> = (3..6).map(|s| dma_var(1, s)).collect();
    add_exactly_one(&mut clauses, &sb_hi);
    let dma_hi_pref = DMAS[3..].iter().position(|&d| d == cfg.sb_hdma).map(|i| i + 3).unwrap_or(3);
    clauses.push(vec![dma_var(1, dma_hi_pref)]);
    let gus_d: Vec<i32> = (0..6).map(|s| dma_var(2, s)).collect();
    add_exactly_one(&mut clauses, &gus_d);
    for s in 0..6usize {
        for d1 in 0..3usize {
            for d2 in (d1 + 1)..3usize {
                clauses.push(vec![-dma_var(d1, s), -dma_var(d2, s)]);
            }
        }
    }
    // UMB layout: 4 TSRs into 5 UMB segments, distinct
    for t in 0..4usize {
        let vars: Vec<i32> = (0..5).map(|s| umb_var(t, s)).collect();
        add_exactly_one(&mut clauses, &vars);
    }
    for s in 0..5usize {
        for t1 in 0..4usize {
            for t2 in (t1 + 1)..4usize {
                clauses.push(vec![-umb_var(t1, s), -umb_var(t2, s)]);
            }
        }
    }

    let out = solve_clauses(n_vars, &clauses, "cdcl", true, 5000);
    let pick_slot = |base: usize, count: usize, def: usize| -> usize {
        if !out.ok {
            return def;
        }
        (0..count).find(|&s| out.model.get(base + s).copied() == Some(1)).unwrap_or(def)
    };
    let sb_irq = IRQS[pick_slot(0, 6, 2)];
    let mpu_irq = IRQS[pick_slot(6, 6, 1)];
    let gus_irq = if cfg.gus { Some(IRQS[pick_slot(12, 6, 3)]) } else { None };
    let sb_dma = DMAS[pick_slot(24, 6, 1)];
    let sb_hdma = DMAS[pick_slot(30, 6, 3)];
    let gus_dma = if cfg.gus { Some(DMAS[pick_slot(36, 6, 2)]) } else { None };
    let tsr_names = ["HIMEMX/UMB", "MSCDEX", "CTMOUSE", "VOODOO2X"];
    let mut umb_map = Vec::with_capacity(4);
    for (ti, &tname) in tsr_names.iter().enumerate() {
        let seg = UMBS[pick_slot(42 + ti * 5, 5, ti)];
        umb_map.push((tname, seg));
    }
    let blaster_env = format!(
        "A{:X} I{} D{} H{} P330 T6",
        cfg.sb_base, sb_irq, sb_dma, sb_hdma
    );
    let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
    DosResourcePlan {
        sat_ok: out.ok,
        solve_ms,
        sb_irq,
        sb_dma,
        sb_hdma,
        mpu_irq,
        gus_irq,
        gus_dma,
        blaster_env,
        umb_map,
        conventional_free_kb: if cfg.umb { cfg.conventional_free_kb } else { 576 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dos_cfg_roundtrip_era_presets_and_hypersat_solver() {
        let mut cfg = DosConfig::default();
        assert_eq!(cfg.cpu_profile, CpuEra::Pentium3);
        cfg.set_key("cpu.profile", "486").expect("set cpu");
        cfg.set_key("video.vbe_width", "1280").expect("set width");
        cfg.set_key("video.fullscreen", "true").expect("set fullscreen");
        cfg.set_key("video.fullscreen_scale", "fill").expect("set scale");
        cfg.set_key("joypad.preset", "fps").expect("set preset");
        cfg.set_key("joypad.btn_a", "SPACE").expect("set btn_a");
        cfg.set_key("audio.gus", "true").expect("set gus");
        cfg.set_key("audio.midi_soundfont", "C:\\SoundFonts\\FluidR3_GM.sf2").expect("set sf2");
        cfg.set_key("audio.hypermidi_hifi", "true").expect("set hypermidi_hifi");
        cfg.set_key("engine.backend", "beast").expect("set engine backend");
        cfg.set_key("engine.auto_download", "false").expect("set engine auto_download");
        cfg.set_key("engine.shader", "crt").expect("set engine shader");
        assert!(cfg.set_key("engine.backend", "invalid").is_err());
        assert!(cfg.set_key("engine.shader", "bad").is_err());
        let ini = cfg.to_ini_string();
        let parsed = DosConfig::from_ini_str(&ini);
        assert_eq!(parsed.engine_backend, "beast");
        assert!(!parsed.engine_auto_download);
        assert_eq!(parsed.engine_shader, "crt");
        assert_eq!(parsed.cpu_profile, CpuEra::Cpu486);
        assert_eq!(parsed.vbe_width, 1280);
        assert!(parsed.fullscreen);
        assert_eq!(parsed.fullscreen_scale, "fill");
        assert_eq!(parsed.joypad_preset, "fps");
        assert_eq!(parsed.joypad_map[JoyInput::Up.index()], "W");
        assert_eq!(parsed.joypad_map[JoyInput::BtnA.index()], "SPACE");
        assert!(parsed.gus);
        assert_eq!(parsed.midi_soundfont, "C:\\SoundFonts\\FluidR3_GM.sf2");
        assert!(parsed.hypermidi_hifi);

        for era in CpuEra::ALL {
            let f = era.features();
            assert!(!f.brand.is_empty());
            assert!(f.default_cycles >= 3000);
        }

        let plan = solve_dos_resources_sat(&parsed);
        assert!(plan.sat_ok);
        assert_ne!(plan.sb_irq, plan.mpu_irq);
        if let (Some(gi), Some(gd)) = (plan.gus_irq, plan.gus_dma) {
            assert_ne!(gi, plan.sb_irq);
            assert_ne!(gi, plan.mpu_irq);
            assert_ne!(gd, plan.sb_dma);
            assert_ne!(gd, plan.sb_hdma);
        }
        let mut segs: Vec<&str> = plan.umb_map.iter().map(|&(_, s)| s).collect();
        segs.sort_unstable();
        segs.dedup();
        assert_eq!(segs.len(), 4);
    }

    #[test]
    fn dos_cfg_crt_and_upscaler_keys_roundtrip_cleanly() {
        let mut cfg = DosConfig::default();
        cfg.set_key("video.crt_preset", "trinitron").expect("preset");
        cfg.set_key("video.crt_phosphor_gamut", "smpte_c").expect("gamut");
        cfg.set_key("video.crt_vibrance", "0.45").expect("vibrance");
        cfg.set_key("video.crt_halation", "0.33").expect("halation");
        cfg.set_key("video.crt_mask_strength", "0.52").expect("mask");
        cfg.set_key("video.crt_curvature", "0.04").expect("curv");
        cfg.set_key("video.crt_convergence", "0.18").expect("conv");
        cfg.set_key("video.upscaler_detail_w158", "0.60").expect("detail");
        cfg.set_key("video.cga_composite", "true").expect("comp");
        cfg.set_key("video.hercules_phosphor", "amber").expect("herc");
        cfg.set_key("video.vga_doublescan", "false").expect("dscan");
        cfg.set_key("video.voodoo_22bit_filter", "false").expect("v22");
        cfg.set_key("video.crt_clarity", "0.42").expect("clarity");
        cfg.set_key("video.upscaler_diagonal_aa", "false").expect("diagaa");
        cfg.set_key("video.crt_dither_10bit", "false").expect("dither10");
        assert!(cfg.set_key("video.crt_preset", "bogus").is_err());

        let parsed = DosConfig::from_ini_str(&cfg.to_ini_string());
        assert_eq!(parsed.crt_preset, "trinitron");
        assert_eq!(parsed.crt_phosphor_gamut, "smpte_c");
        assert!((parsed.crt_vibrance - 0.45).abs() < 0.01);
        assert!((parsed.crt_halation - 0.33).abs() < 0.01);
        assert!((parsed.crt_mask_strength - 0.52).abs() < 0.01);
        assert!((parsed.crt_curvature - 0.04).abs() < 0.005);
        assert!((parsed.crt_convergence - 0.18).abs() < 0.01);
        assert!((parsed.upscaler_detail_w158 - 0.60).abs() < 0.01);
        assert!(parsed.cga_composite);
        assert_eq!(parsed.hercules_phosphor, "amber");
        assert!(!parsed.vga_doublescan);
        assert!(!parsed.voodoo_22bit_filter);
        assert!((parsed.crt_clarity - 0.42).abs() < 0.01);
        assert!(!parsed.upscaler_diagonal_aa);
        assert!(!parsed.crt_dither_10bit);
    }
}
