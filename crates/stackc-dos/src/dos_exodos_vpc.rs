//! eXoDOS Ultra-Compatibility Engine:
//! - Full 64-Trit `BalTrit64` Hardware DNA Taxonomy (`TRIT 0..63`)
//! - 18 Adaptable Virtual PC Archetypes (`ibm5150_booter` -> `ipx_modem_lan`)
//! - 32-Variable CDCL `HyperSAT` Joint Hardware Constraint Solver
//! - eXoDOS `.conf` / `.bat` / LaunchBox `.xml` / Multi-Disc `.cue` / Floppy Booter Importer
//! - `SWAR21` Pareto Multi-Backend Router (`DosBoxStaging`, `DosBoxX`, `NativeHyperDos`, `PcEm86Box`)
//! - `S^3` Glome Crash Diagnostics & Self-Healing Compatibility Ledger

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use stackc::altbt_swar::BalTrit64;
use stackc::deep_io::fnv1a_64;
use crate::dos_cfg::{user_appdata_root, DosConfig};
use crate::dos_compat_engine::{
    bytes_contain, fingerprint_dos_binary, resolve_bat_target_exe, trit_forbid, trit_forbidden,
    trit_has, trit_require, CompatExecKind, DosBinaryFingerprint, GameEra, TRIT_386_PM32,
    TRIT_386_REAL, TRIT_3DFX_VOODOO, TRIT_AT_286, TRIT_CAP_MEM_31MB, TRIT_CDROM_IMAGE, TRIT_CGA,
    TRIT_CYCLE_THROTTLE, TRIT_DOOM_ENGINE, TRIT_DOS4GW, TRIT_EGA, TRIT_EMS_NEEDED,
    TRIT_GUS_ULTRAMID, TRIT_HERCULES_MDA, TRIT_HIGH_CYCLES, TRIT_LOADFIX_NEEDED, TRIT_NO_EMS,
    TRIT_PACKER_EXEPACK, TRIT_PENTIUM, TRIT_QUAKE_ENGINE, TRIT_SB16, TRIT_SB_ADLIB, TRIT_TANDY,
    TRIT_TURBO_PASCAL_RT200, TRIT_VESA_VBE, TRIT_VGA_MODE13, TRIT_VGA_MODEX, TRIT_WIN_NE,
    TRIT_XT_8086,
};
use stackc::hypersat::solve_clauses;

// ─── Extended BalTrit64 Hardware DNA Trits (42..63) ──────────────────────────
pub const TRIT_BOOTER_IMG: usize = 42;
pub const TRIT_PCJR: usize = 43;
pub const TRIT_VGAONLY_SPLIT: usize = 44;
pub const TRIT_SVGA_ET4000: usize = 45;
pub const TRIT_VESA_NOLFB: usize = 46;
pub const TRIT_VESA_OLDVBE: usize = 47;
pub const TRIT_SBPRO_ONLY: usize = 48;
pub const TRIT_MPU401_INTELLIGENT: usize = 49;
pub const TRIT_MT32_SYSEX: usize = 50;
pub const TRIT_SC55_GM: usize = 51;
pub const TRIT_CMS_GAMEBLASTER: usize = 52;
pub const TRIT_DISNEY_COVOX: usize = 53;
pub const TRIT_JOY_FLIGHTSTICK: usize = 54;
pub const TRIT_JOY_TIMED: usize = 55;
pub const TRIT_MULTIDISC_CUE: usize = 56;
pub const TRIT_CD_REDBOOK: usize = 57;
pub const TRIT_WIN31_NE: usize = 58;
pub const TRIT_REAL_PREFETCH_SMC: usize = 59;
pub const TRIT_NO_XMS: usize = 60;
pub const TRIT_UMB_CONFLICT: usize = 61;
pub const TRIT_IPX_MULTIPLAYER: usize = 62;
pub const TRIT_MODEM_SERIAL: usize = 63;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirtualPcArchetype {
    Ibm5150Booter,
    IbmPcJr,
    Tandy1000SlTl,
    Xt8086CgaComposite,
    XtHerculesMda,
    At286EgaAdlibCms,
    Cpu386VgaOnlySplit,
    Cpu386PrefetchSmcRt200,
    Cpu486Dx2Mt32,
    Cpu486SvgaEt4000OldVbe,
    PentiumDos4gwSc55,
    GusAudioWorkstation,
    MultiDiscCdRedbook,
    Pentium3dfxVoodoo2,
    DosWin31HybridNe,
    FlightSimHotas4Axis,
    ReelMagicExoticAudio,
    IpxModemLanPc,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VpcBackendTier {
    DosBoxStaging,
    DosBoxX,
    NativeHyperDos,
    PcEm86Box,
}

impl VpcBackendTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::DosBoxStaging => "DOSBox-Staging",
            Self::DosBoxX => "DOSBox-X",
            Self::NativeHyperDos => "HyperDOS-Native",
            Self::PcEm86Box => "PCem/86Box",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VpcArchetypeSpec {
    pub kind: VirtualPcArchetype,
    pub id: &'static str,
    pub display_name: &'static str,
    pub era_years: &'static str,
    pub dna: BalTrit64,
    pub machine: &'static str,
    pub cputype: &'static str,
    pub core: &'static str,
    pub cycles_real: &'static str,
    pub cycles_prot: &'static str,
    pub memsize_mb: u32,
    pub ems: bool,
    pub xms: bool,
    pub umb: bool,
    pub sb_type: &'static str,
    pub midi_device: &'static str,
    pub joystick_type: &'static str,
    pub crt_preset: &'static str,
    pub cga_composite: bool,
    pub voodoo: bool,
    pub ipx: bool,
}

const fn dna_from_trits(pos_bits: &[usize], neg_bits: &[usize]) -> BalTrit64 {
    let mut p = 0u64;
    let mut n = 0u64;
    let mut i = 0usize;
    while i < pos_bits.len() {
        let b = pos_bits[i];
        if b < 64 {
            p |= 1u64 << b;
        }
        i += 1;
    }
    let mut j = 0usize;
    while j < neg_bits.len() {
        let b = neg_bits[j];
        if b < 64 {
            n |= 1u64 << b;
        }
        j += 1;
    }
    BalTrit64 { pos: p, neg: n & !p }
}

static VPC_ARCHETYPES: [VpcArchetypeSpec; 18] = [
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::Ibm5150Booter,
        id: "ibm5150_booter",
        display_name: "1981 IBM 5150 PC Booter",
        era_years: "1981-1986",
        dna: dna_from_trits(&[TRIT_XT_8086, TRIT_BOOTER_IMG, TRIT_CGA, TRIT_CYCLE_THROTTLE], &[TRIT_HIGH_CYCLES, TRIT_3DFX_VOODOO]),
        machine: "cga", cputype: "8086_prefetch", core: "normal",
        cycles_real: "400", cycles_prot: "400", memsize_mb: 1,
        ems: false, xms: false, umb: false, sb_type: "none",
        midi_device: "auto", joystick_type: "2axis", crt_preset: "composite",
        cga_composite: true, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::IbmPcJr,
        id: "ibm_pcjr",
        display_name: "IBM PCjr (SN76496 3-Voice)",
        era_years: "1984-1988",
        dna: dna_from_trits(&[TRIT_XT_8086, TRIT_PCJR, TRIT_CYCLE_THROTTLE], &[TRIT_HIGH_CYCLES, TRIT_SB16]),
        machine: "pcjr", cputype: "8086_prefetch", core: "normal",
        cycles_real: "500", cycles_prot: "500", memsize_mb: 1,
        ems: false, xms: false, umb: false, sb_type: "none",
        midi_device: "auto", joystick_type: "2axis", crt_preset: "shadowmask",
        cga_composite: true, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::Tandy1000SlTl,
        id: "tandy_1000",
        display_name: "Tandy 1000 SL/TL (16-Color + DAC)",
        era_years: "1985-1991",
        dna: dna_from_trits(&[TRIT_XT_8086, TRIT_TANDY, TRIT_CYCLE_THROTTLE], &[TRIT_HIGH_CYCLES]),
        machine: "tandy", cputype: "8086_prefetch", core: "normal",
        cycles_real: "1800", cycles_prot: "1800", memsize_mb: 2,
        ems: false, xms: true, umb: true, sb_type: "sb1",
        midi_device: "auto", joystick_type: "2axis", crt_preset: "shadowmask",
        cga_composite: false, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::Xt8086CgaComposite,
        id: "xt_cga_composite",
        display_name: "IBM XT 8086 + CGA Composite",
        era_years: "1982-1988",
        dna: dna_from_trits(&[TRIT_XT_8086, TRIT_CGA, TRIT_LOADFIX_NEEDED, TRIT_CYCLE_THROTTLE], &[TRIT_HIGH_CYCLES]),
        machine: "cga", cputype: "8086_prefetch", core: "normal",
        cycles_real: "3000", cycles_prot: "3000", memsize_mb: 4,
        ems: true, xms: false, umb: true, sb_type: "sbpro1",
        midi_device: "auto", joystick_type: "2axis", crt_preset: "composite",
        cga_composite: true, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::XtHerculesMda,
        id: "xt_hercules",
        display_name: "IBM XT/AT Hercules P39 Monochrome",
        era_years: "1982-1989",
        dna: dna_from_trits(&[TRIT_XT_8086, TRIT_HERCULES_MDA, TRIT_CYCLE_THROTTLE], &[TRIT_CGA, TRIT_VESA_VBE]),
        machine: "hercules", cputype: "8086_prefetch", core: "normal",
        cycles_real: "3000", cycles_prot: "3000", memsize_mb: 4,
        ems: true, xms: true, umb: true, sb_type: "none",
        midi_device: "auto", joystick_type: "auto", crt_preset: "pvm",
        cga_composite: false, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::At286EgaAdlibCms,
        id: "at286_ega_cms",
        display_name: "286 AT + EGA 64-DAC + AdLib/CMS",
        era_years: "1987-1991",
        dna: dna_from_trits(&[TRIT_AT_286, TRIT_EGA, TRIT_SB_ADLIB, TRIT_CMS_GAMEBLASTER], &[TRIT_3DFX_VOODOO]),
        machine: "ega", cputype: "286", core: "auto",
        cycles_real: "6000", cycles_prot: "8000", memsize_mb: 8,
        ems: true, xms: true, umb: true, sb_type: "sb2",
        midi_device: "auto", joystick_type: "2axis", crt_preset: "shadowmask",
        cga_composite: false, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::Cpu386VgaOnlySplit,
        id: "386_vgaonly_split",
        display_name: "386DX Strict VGA-Only (Mode-X/Copper)",
        era_years: "1990-1995",
        dna: dna_from_trits(&[TRIT_386_REAL, TRIT_VGA_MODEX, TRIT_VGAONLY_SPLIT, TRIT_SBPRO_ONLY], &[TRIT_VESA_VBE, TRIT_3DFX_VOODOO]),
        machine: "vgaonly", cputype: "386", core: "auto",
        cycles_real: "14000", cycles_prot: "18000", memsize_mb: 16,
        ems: true, xms: true, umb: true, sb_type: "sbpro2",
        midi_device: "auto", joystick_type: "2axis", crt_preset: "trinitron",
        cga_composite: false, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::Cpu386PrefetchSmcRt200,
        id: "386_prefetch_rt200",
        display_name: "386/486 Prefetch SMC + TP RT200 / Ultima7 Guard",
        era_years: "1989-1994",
        dna: dna_from_trits(&[TRIT_386_REAL, TRIT_REAL_PREFETCH_SMC, TRIT_TURBO_PASCAL_RT200, TRIT_NO_EMS], &[TRIT_EMS_NEEDED, TRIT_HIGH_CYCLES]),
        machine: "vgaonly", cputype: "386_prefetch", core: "normal",
        cycles_real: "3000", cycles_prot: "6000", memsize_mb: 16,
        ems: false, xms: true, umb: true, sb_type: "sbpro2",
        midi_device: "auto", joystick_type: "auto", crt_preset: "trinitron",
        cga_composite: false, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::Cpu486Dx2Mt32,
        id: "486_mt32",
        display_name: "486DX2 + Roland MT-32 / CM-32L",
        era_years: "1988-1994",
        dna: dna_from_trits(&[TRIT_AT_286, TRIT_VGA_MODE13, TRIT_MPU401_INTELLIGENT, TRIT_MT32_SYSEX, TRIT_SBPRO_ONLY], &[]),
        machine: "svga_s3", cputype: "486_slow", core: "auto",
        cycles_real: "20000", cycles_prot: "25000", memsize_mb: 16,
        ems: true, xms: true, umb: true, sb_type: "sbpro2",
        midi_device: "mt32", joystick_type: "2axis", crt_preset: "trinitron",
        cga_composite: false, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::Cpu486SvgaEt4000OldVbe,
        id: "486_et4000_oldvbe",
        display_name: "486DX4 Tseng ET4000 / VESA 1.2 (No-LFB)",
        era_years: "1993-1996",
        dna: dna_from_trits(&[TRIT_386_PM32, TRIT_SVGA_ET4000, TRIT_VESA_NOLFB, TRIT_VESA_OLDVBE], &[TRIT_3DFX_VOODOO]),
        machine: "svga_et4000", cputype: "486_slow", core: "dynamic",
        cycles_real: "32000", cycles_prot: "max", memsize_mb: 31,
        ems: true, xms: true, umb: true, sb_type: "sb16",
        midi_device: "fluidsynth", joystick_type: "auto", crt_preset: "trinitron",
        cga_composite: false, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::PentiumDos4gwSc55,
        id: "pentium_dos4gw_sc55",
        display_name: "Pentium DOS/4GW + Nuked-SC55 GM",
        era_years: "1993-1998",
        dna: dna_from_trits(&[TRIT_386_PM32, TRIT_DOS4GW, TRIT_DOOM_ENGINE, TRIT_SC55_GM, TRIT_SB16, TRIT_CAP_MEM_31MB], &[]),
        machine: "svga_s3", cputype: "pentium_mmx", core: "dynamic",
        cycles_real: "45000", cycles_prot: "max", memsize_mb: 31,
        ems: true, xms: true, umb: true, sb_type: "sb16",
        midi_device: "fluidsynth", joystick_type: "4axis", crt_preset: "trinitron",
        cga_composite: false, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::GusAudioWorkstation,
        id: "gus_workstation",
        display_name: "486/Pentium Gravis UltraSound (ULTRAMID)",
        era_years: "1993-1997",
        dna: dna_from_trits(&[TRIT_386_PM32, TRIT_GUS_ULTRAMID, TRIT_VGA_MODE13, TRIT_VESA_VBE], &[]),
        machine: "svga_s3", cputype: "pentium_mmx", core: "dynamic",
        cycles_real: "40000", cycles_prot: "max", memsize_mb: 31,
        ems: true, xms: true, umb: true, sb_type: "sb16",
        midi_device: "auto", joystick_type: "4axis", crt_preset: "trinitron",
        cga_composite: false, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::MultiDiscCdRedbook,
        id: "multidisc_cd_redbook",
        display_name: "Pentium Multi-Disc CD-ROM + Redbook Audio",
        era_years: "1994-1999",
        dna: dna_from_trits(&[TRIT_PENTIUM, TRIT_CDROM_IMAGE, TRIT_MULTIDISC_CUE, TRIT_CD_REDBOOK, TRIT_VESA_VBE], &[]),
        machine: "svga_s3", cputype: "pentium_mmx", core: "dynamic",
        cycles_real: "55000", cycles_prot: "max", memsize_mb: 31,
        ems: true, xms: true, umb: true, sb_type: "sb16",
        midi_device: "fluidsynth", joystick_type: "auto", crt_preset: "trinitron",
        cga_composite: false, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::Pentium3dfxVoodoo2,
        id: "pentium_3dfx_voodoo2",
        display_name: "Pentium MMX + 3dfx Voodoo2 Glide",
        era_years: "1996-2000",
        dna: dna_from_trits(&[TRIT_PENTIUM, TRIT_3DFX_VOODOO, TRIT_QUAKE_ENGINE, TRIT_HIGH_CYCLES, TRIT_VESA_VBE], &[]),
        machine: "svga_s3", cputype: "pentium_mmx", core: "dynamic",
        cycles_real: "75000", cycles_prot: "max", memsize_mb: 31,
        ems: true, xms: true, umb: true, sb_type: "sb16",
        midi_device: "fluidsynth", joystick_type: "4axis", crt_preset: "trinitron",
        cga_composite: false, voodoo: true, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::DosWin31HybridNe,
        id: "dos_win31_ne",
        display_name: "MS-DOS + Windows 3.1x (Win16 NE)",
        era_years: "1991-1996",
        dna: dna_from_trits(&[TRIT_WIN_NE, TRIT_WIN31_NE, TRIT_VESA_VBE, TRIT_SB16], &[]),
        machine: "svga_s3", cputype: "pentium_mmx", core: "dynamic",
        cycles_real: "40000", cycles_prot: "max", memsize_mb: 31,
        ems: false, xms: true, umb: true, sb_type: "sb16",
        midi_device: "fluidsynth", joystick_type: "auto", crt_preset: "trinitron",
        cga_composite: false, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::FlightSimHotas4Axis,
        id: "flightsim_hotas",
        display_name: "486/Pentium Analog HOTAS (CH/FCS + Timed)",
        era_years: "1992-1998",
        dna: dna_from_trits(&[TRIT_386_PM32, TRIT_JOY_FLIGHTSTICK, TRIT_JOY_TIMED, TRIT_SC55_GM], &[]),
        machine: "svga_s3", cputype: "pentium_mmx", core: "dynamic",
        cycles_real: "38000", cycles_prot: "max", memsize_mb: 31,
        ems: true, xms: true, umb: true, sb_type: "sb16",
        midi_device: "fluidsynth", joystick_type: "ch", crt_preset: "trinitron",
        cga_composite: false, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::ReelMagicExoticAudio,
        id: "reelmagic_exotic",
        display_name: "ReelMagic FMV + Disney/Covox Sound",
        era_years: "1992-1996",
        dna: dna_from_trits(&[TRIT_DISNEY_COVOX, TRIT_CDROM_IMAGE, TRIT_VGA_MODE13], &[]),
        machine: "svga_s3", cputype: "486_slow", core: "auto",
        cycles_real: "25000", cycles_prot: "25000", memsize_mb: 16,
        ems: true, xms: true, umb: true, sb_type: "sbpro2",
        midi_device: "auto", joystick_type: "auto", crt_preset: "slotmask",
        cga_composite: false, voodoo: false, ipx: false,
    },
    VpcArchetypeSpec {
        kind: VirtualPcArchetype::IpxModemLanPc,
        id: "ipx_modem_lan",
        display_name: "Pentium IPX / Null-Modem LAN Station",
        era_years: "1993-1999",
        dna: dna_from_trits(&[TRIT_PENTIUM, TRIT_IPX_MULTIPLAYER, TRIT_MODEM_SERIAL, TRIT_HIGH_CYCLES], &[]),
        machine: "svga_s3", cputype: "pentium_mmx", core: "dynamic",
        cycles_real: "55000", cycles_prot: "max", memsize_mb: 31,
        ems: true, xms: true, umb: true, sb_type: "sb16",
        midi_device: "fluidsynth", joystick_type: "4axis", crt_preset: "trinitron",
        cga_composite: false, voodoo: false, ipx: true,
    },
];

pub fn all_vpc_archetypes() -> &'static [VpcArchetypeSpec] {
    &VPC_ARCHETYPES
}

pub fn lookup_vpc_archetype_by_name(name: &str) -> Option<&'static VpcArchetypeSpec> {
    let key = name.trim().to_ascii_lowercase();
    if key.is_empty() {
        return None;
    }
    if let Some(exact) = VPC_ARCHETYPES.iter().find(|a| a.id.eq_ignore_ascii_case(&key)) {
        return Some(exact);
    }
    if key.len() >= 5 {
        return VPC_ARCHETYPES
            .iter()
            .find(|a| a.display_name.to_ascii_lowercase().contains(&key));
    }
    None
}

/// Computes BalTrit64 archetype similarity using O(1) HW POPCNT ternary dot product + specialty guard.
pub fn score_trits_against_archetype(trits: BalTrit64, arch: &VpcArchetypeSpec) -> f32 {
    // Specialty legacy hardware archetypes require their defining signature trit to actually be present.
    let missing_required = match arch.kind {
        VirtualPcArchetype::Ibm5150Booter => !trit_has(&trits, TRIT_BOOTER_IMG),
        VirtualPcArchetype::IbmPcJr => !trit_has(&trits, TRIT_PCJR),
        VirtualPcArchetype::Tandy1000SlTl => !trit_has(&trits, TRIT_TANDY),
        VirtualPcArchetype::XtHerculesMda => !trit_has(&trits, TRIT_HERCULES_MDA),
        _ => false,
    };
    if missing_required {
        return -1.0;
    }
    let ag_p = (trits.pos & arch.dna.pos).count_ones() as f32;
    let ag_n = (trits.neg & arch.dna.neg).count_ones() as f32;
    let cf = ((trits.pos & arch.dna.neg) | (trits.neg & arch.dna.pos)).count_ones() as f32;
    let norm = ((trits.pos | trits.neg).count_ones().max(1) as f32).sqrt()
        * ((arch.dna.pos | arch.dna.neg).count_ones().max(1) as f32).sqrt();
    ((ag_p + ag_n) - 1.6 * cf) / norm
}

pub fn match_best_vpc_archetype(trits: BalTrit64) -> (&'static VpcArchetypeSpec, f32) {
    let mut best = &VPC_ARCHETYPES[10]; // pentium_dos4gw_sc55 safe svga_s3 default
    let mut best_s = 0.0_f32;
    for a in &VPC_ARCHETYPES {
        let s = score_trits_against_archetype(trits, a);
        if s > best_s {
            best_s = s;
            best = a;
        }
    }
    (best, best_s.clamp(-1.0, 1.0))
}

#[derive(Clone, Debug)]
pub struct SolvedVirtualPc {
    pub sat_ok: bool,
    pub archetype_id: &'static str,
    pub archetype_name: &'static str,
    pub dna_similarity: f32,
    pub backend: VpcBackendTier,
    pub machine: String,
    pub preserve_vgaonly_on_staging: bool,
    pub cputype: String,
    pub core: String,
    pub cpu_cycles_real: String,
    pub cpu_cycles_prot: String,
    pub memsize_mb: u32,
    pub ems: bool,
    pub xms: bool,
    pub umb: bool,
    pub loadfix_kb: u32,
    pub sb_type: String,
    pub midi_device: String,
    pub mpu401_mode: String,
    pub gus: bool,
    pub tandy_speaker: String,
    pub disney_covox: bool,
    pub cms_gameblaster: bool,
    pub voodoo: bool,
    pub cga_composite: bool,
    pub joystick_type: String,
    pub joystick_timed: bool,
    pub ipx_enabled: bool,
    pub crt_preset: String,
    pub boot_floppy_img: Option<PathBuf>,
    pub multidisc_images: Vec<PathBuf>,
    pub summary: String,
}

fn push_exactly_one(clauses: &mut Vec<Vec<i32>>, vars: &[i32]) {
    clauses.push(vars.to_vec());
    for i in 0..vars.len() {
        for j in (i + 1)..vars.len() {
            clauses.push(vec![-vars[i], -vars[j]]);
        }
    }
}

/// Solves 32 hardware/memory/video/audio/input variables using `hypersat::solve_clauses` CDCL.
pub fn solve_exodos_vpc_sat(
    trits: BalTrit64,
    era: GameEra,
    exec_kind: CompatExecKind,
    multidisc_images: Vec<PathBuf>,
    boot_floppy_img: Option<PathBuf>,
    dosbox_x_available: bool,
) -> SolvedVirtualPc {
    let (arch, dna_sim) = match_best_vpc_archetype(trits);
    let mut clauses: Vec<Vec<i32>> = Vec::with_capacity(96);

    // Vars 1..=10: exactly-one chipset (herc=1, cga=2, pcjr=3, tandy=4, ega=5, vgaonly=6, et4000=7, oldvbe=8, nolfb=9, s3=10)
    push_exactly_one(&mut clauses, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);

    // Vars 11..=14: core_normal=11, core_dynamic=12, throttle=13, high_cycles=14
    clauses.push(vec![-11, -12]);
    clauses.push(vec![-13, -14]);
    // Booters & prefetch SMC forbid dynamic core and high cycles
    clauses.push(vec![-13, -12]);
    // 3dfx Voodoo (29) requires svga_s3 (10) and high_cycles (14)
    clauses.push(vec![-29, 10]);
    clauses.push(vec![-29, 14]);
    // CGA composite (30) requires CGA (2)
    clauses.push(vec![-30, 2]);
    // SB mutex: sb16(21), sbpro2(22), sbpro1(23)
    clauses.push(vec![-21, -22]);
    clauses.push(vec![-21, -23]);
    clauses.push(vec![-22, -23]);
    // MIDI mutex: mt32(25) vs sc55(26)
    clauses.push(vec![-25, -26]);

    // Map BalTrit64 evidence onto hard clauses cleanly without self-contradiction
    if trit_has(&trits, TRIT_HERCULES_MDA) {
        clauses.push(vec![1]);
    } else if trit_has(&trits, TRIT_PCJR) {
        clauses.push(vec![3]);
    } else if trit_has(&trits, TRIT_TANDY) {
        clauses.push(vec![4]);
    } else if trit_has(&trits, TRIT_CGA) && !trit_has(&trits, TRIT_VGA_MODE13) {
        clauses.push(vec![2]);
    } else if trit_has(&trits, TRIT_EGA) && !trit_has(&trits, TRIT_VGA_MODE13) && !trit_has(&trits, TRIT_VESA_VBE) {
        clauses.push(vec![5]);
    } else if trit_has(&trits, TRIT_VGAONLY_SPLIT) || (trit_has(&trits, TRIT_VGA_MODEX) && !trit_has(&trits, TRIT_VESA_VBE) && !trit_has(&trits, TRIT_3DFX_VOODOO)) {
        clauses.push(vec![6]);
    } else if trit_has(&trits, TRIT_SVGA_ET4000) {
        clauses.push(vec![7]);
    } else if trit_has(&trits, TRIT_VESA_OLDVBE) {
        clauses.push(vec![8]);
    } else if trit_has(&trits, TRIT_VESA_NOLFB) {
        clauses.push(vec![9]);
    } else if trit_has(&trits, TRIT_3DFX_VOODOO) || trit_has(&trits, TRIT_VESA_VBE) || trit_has(&trits, TRIT_PENTIUM) || exec_kind == CompatExecKind::Protected32 {
        clauses.push(vec![10]);
    } else if dna_sim > 0.05 && matches!(arch.machine, "hercules" | "cga" | "pcjr" | "tandy" | "ega" | "vgaonly") {
        let idx = match arch.machine {
            "hercules" => 1,
            "cga" => 2,
            "pcjr" => 3,
            "tandy" => 4,
            "ega" => 5,
            _ => 6,
        };
        clauses.push(vec![idx]);
    } else {
        clauses.push(vec![10]);
    }

    let want_voodoo = trit_has(&trits, TRIT_3DFX_VOODOO);
    let want_cga_target = trit_has(&trits, TRIT_CGA) && !trit_has(&trits, TRIT_VGA_MODE13) && !want_voodoo;
    let want_throttle = !want_voodoo
        && (trit_has(&trits, TRIT_CYCLE_THROTTLE)
            || trit_has(&trits, TRIT_TURBO_PASCAL_RT200)
            || trit_has(&trits, TRIT_BOOTER_IMG)
            || trit_has(&trits, TRIT_XT_8086));
    let want_high = want_voodoo
        || (!want_throttle
            && (trit_has(&trits, TRIT_HIGH_CYCLES)
                || exec_kind == CompatExecKind::Protected32
                || era == GameEra::EraLate90sPentium
                || era == GameEra::EraMid90s486));

    if want_throttle {
        clauses.push(vec![13]);
        clauses.push(vec![11]);
    } else if want_high {
        clauses.push(vec![14]);
        if trit_has(&trits, TRIT_REAL_PREFETCH_SMC) {
            clauses.push(vec![11]);
        } else {
            clauses.push(vec![12]);
        }
    } else {
        clauses.push(vec![-13]);
        clauses.push(vec![-14]);
        if trit_has(&trits, TRIT_REAL_PREFETCH_SMC) {
            clauses.push(vec![11]);
        } else {
            clauses.push(vec![-11]);
            clauses.push(vec![-12]);
        }
    }

    // Memory constraints 15..=20 (ems=15, xms=16, umb=17, loadfix=18, cap31=19, cap16=20)
    if trit_has(&trits, TRIT_NO_EMS) || trit_forbidden(&trits, TRIT_EMS_NEEDED) {
        clauses.push(vec![-15]);
    } else {
        clauses.push(vec![15]);
    }
    if trit_has(&trits, TRIT_NO_XMS) {
        clauses.push(vec![-16]);
    } else {
        clauses.push(vec![16]);
    }
    if trit_has(&trits, TRIT_UMB_CONFLICT) {
        clauses.push(vec![-17]);
    } else {
        clauses.push(vec![17]);
    }
    if trit_has(&trits, TRIT_LOADFIX_NEEDED) || trit_has(&trits, TRIT_PACKER_EXEPACK) {
        clauses.push(vec![18]);
    } else {
        clauses.push(vec![-18]);
    }
    if trit_has(&trits, TRIT_CAP_MEM_31MB) || trit_has(&trits, TRIT_DOS4GW) {
        clauses.push(vec![19]);
    } else {
        clauses.push(vec![-19]);
    }
    if want_throttle {
        clauses.push(vec![20]);
    } else {
        clauses.push(vec![-20]);
    }

    // Audio 21..=28 (sb16=21, sbpro2=22, sbpro1=23, gus=24, mt32=25, sc55=26, cms=27, disney=28)
    if trit_has(&trits, TRIT_SBPRO_ONLY) {
        clauses.push(vec![22]);
    } else if era == GameEra::Era80sXt {
        clauses.push(vec![23]);
    } else {
        clauses.push(vec![21]);
    }
    if trit_has(&trits, TRIT_GUS_ULTRAMID) {
        clauses.push(vec![24]);
    } else {
        clauses.push(vec![-24]);
    }
    if trit_has(&trits, TRIT_MT32_SYSEX) {
        clauses.push(vec![25]);
        clauses.push(vec![-26]);
    } else if trit_has(&trits, TRIT_SC55_GM) {
        clauses.push(vec![-25]);
        clauses.push(vec![26]);
    } else {
        clauses.push(vec![-25]);
        clauses.push(vec![-26]);
    }
    if trit_has(&trits, TRIT_CMS_GAMEBLASTER) {
        clauses.push(vec![27]);
    } else {
        clauses.push(vec![-27]);
    }
    if trit_has(&trits, TRIT_DISNEY_COVOX) {
        clauses.push(vec![28]);
    } else {
        clauses.push(vec![-28]);
    }

    // Extras 29..=32 (voodoo=29, cga_composite=30, flightstick=31, ipx=32)
    if want_voodoo {
        clauses.push(vec![29]);
    } else {
        clauses.push(vec![-29]);
    }
    if want_cga_target && (trit_has(&trits, TRIT_BOOTER_IMG) || trit_has(&trits, TRIT_CGA)) && arch.cga_composite {
        clauses.push(vec![30]);
    } else {
        clauses.push(vec![-30]);
    }
    if trit_has(&trits, TRIT_JOY_FLIGHTSTICK) {
        clauses.push(vec![31]);
    } else {
        clauses.push(vec![-31]);
    }
    if trit_has(&trits, TRIT_IPX_MULTIPLAYER) {
        clauses.push(vec![32]);
    } else {
        clauses.push(vec![-32]);
    }

    let sat = solve_clauses(32, &clauses, "cdcl", true, 2048);
    let bit = |v: usize| -> bool { sat.ok && sat.model.get(v - 1).copied() == Some(1) };

    let machine = if bit(1) {
        "hercules"
    } else if bit(2) {
        "cga"
    } else if bit(3) {
        "pcjr"
    } else if bit(4) {
        "tandy"
    } else if bit(5) {
        "ega"
    } else if bit(6) {
        "vgaonly"
    } else if bit(7) {
        "svga_et4000"
    } else if bit(8) {
        "vesa_oldvbe"
    } else if bit(9) {
        "vesa_nolfb"
    } else {
        "svga_s3"
    };

    let core = if bit(11) {
        "normal"
    } else if bit(12) {
        "dynamic"
    } else {
        "auto"
    };
    let (cputype, cycles_real, cycles_prot) = if bit(13) {
        let cyc = if trit_has(&trits, TRIT_BOOTER_IMG) {
            "400"
        } else if trit_has(&trits, TRIT_TURBO_PASCAL_RT200) {
            "3000"
        } else {
            "6000"
        };
        ("8086_prefetch", cyc.to_string(), cyc.to_string())
    } else if bit(14) {
        if era == GameEra::EraLate90sPentium || trit_has(&trits, TRIT_PENTIUM) {
            ("pentium_mmx", "60000".to_string(), "max".to_string())
        } else {
            ("486_slow", "35000".to_string(), "max".to_string())
        }
    } else {
        ("386_prefetch", "14000".to_string(), "22000".to_string())
    };

    let memsize_mb = if trit_has(&trits, TRIT_BOOTER_IMG) || trit_has(&trits, TRIT_PCJR) {
        1
    } else if bit(20) {
        16
    } else {
        31
    };

    let sb_type = if bit(22) {
        "sbpro2"
    } else if bit(23) {
        "sbpro1"
    } else {
        "sb16"
    };
    let midi_device = if bit(25) {
        "mt32"
    } else if bit(26) {
        "fluidsynth"
    } else {
        "auto"
    };

    let backend = route_vpc_backend_swar21(&trits, exec_kind, dosbox_x_available);
    let preserve_vgaonly_on_staging = machine == "vgaonly" && trit_has(&trits, TRIT_VGAONLY_SPLIT);
    let crt_preset = if machine == "cga" && bit(30) {
        "composite"
    } else if matches!(machine, "cga" | "tandy" | "ega") {
        "shadowmask"
    } else if machine == "hercules" {
        "pvm"
    } else {
        arch.crt_preset
    };

    let joy_str = if bit(31) {
        "ch".to_string()
    } else if dna_sim > 0.25 {
        arch.joystick_type.to_string()
    } else {
        "auto".to_string()
    };

    let summary = format!(
        "VPC={} ({:.2}) | SAT={} | backend={} | machine={} cpu={} core={} mem={}MB | midi={} joy={}",
        arch.id,
        dna_sim,
        sat.ok,
        backend.label(),
        machine,
        cputype,
        core,
        memsize_mb,
        midi_device,
        joy_str
    );

    SolvedVirtualPc {
        sat_ok: sat.ok,
        archetype_id: arch.id,
        archetype_name: arch.display_name,
        dna_similarity: dna_sim,
        backend,
        machine: machine.to_string(),
        preserve_vgaonly_on_staging,
        cputype: cputype.to_string(),
        core: core.to_string(),
        cpu_cycles_real: cycles_real,
        cpu_cycles_prot: cycles_prot,
        memsize_mb,
        ems: bit(15),
        xms: bit(16),
        umb: bit(17),
        loadfix_kb: if bit(18) { 64 } else { 0 },
        sb_type: sb_type.to_string(),
        midi_device: if trit_has(&trits, TRIT_MPU401_INTELLIGENT) || bit(25) || bit(26) {
            midi_device.to_string()
        } else if dna_sim > 0.25 {
            arch.midi_device.to_string()
        } else {
            "auto".to_string()
        },
        mpu401_mode: "intelligent".to_string(),
        gus: bit(24),
        tandy_speaker: if machine == "tandy" { "on".to_string() } else { "auto".to_string() },
        disney_covox: bit(28),
        cms_gameblaster: bit(27),
        voodoo: bit(29),
        cga_composite: bit(30),
        joystick_type: joy_str,
        joystick_timed: trit_has(&trits, TRIT_JOY_TIMED) || bit(31) || (dna_sim > 0.25 && arch.kind == VirtualPcArchetype::FlightSimHotas4Axis),
        ipx_enabled: bit(32),
        crt_preset: crt_preset.to_string(),
        boot_floppy_img,
        multidisc_images,
        summary,
    }
}

#[inline]
const fn pack_swar21(compat: u32, av_crt: u32, speed: u32) -> u64 {
    (((compat as u64) & 0x1F_FFFF) << 42)
        | (((av_crt as u64) & 0x1F_FFFF) << 21)
        | ((speed as u64) & 0x1F_FFFF)
}

#[inline]
const fn swar21_total(p: u64) -> u64 {
    ((p >> 42) & 0x1F_FFFF) + ((p >> 21) & 0x1F_FFFF) + (p & 0x1F_FFFF)
}

/// SWAR21 3-axis Pareto router across Staging / DOSBox-X / Native HyperDOS / 86Box.
pub fn route_vpc_backend_swar21(
    trits: &BalTrit64,
    exec_kind: CompatExecKind,
    dosbox_x_available: bool,
) -> VpcBackendTier {
    let win16_or_exotic = trit_has(trits, TRIT_WIN31_NE) || exec_kind == CompatExecKind::WinNe;
    let booter = trit_has(trits, TRIT_BOOTER_IMG) || trit_has(trits, TRIT_PCJR);
    let simple_native = exec_kind == CompatExecKind::Com
        && !trit_has(trits, TRIT_CGA)
        && !trit_has(trits, TRIT_EGA)
        && !trit_has(trits, TRIT_VGA_MODE13)
        && !trit_has(trits, TRIT_DOS4GW)
        && !trit_has(trits, TRIT_LOADFIX_NEEDED);

    let staging_score = pack_swar21(if win16_or_exotic { 45 } else { 97 }, 99, 95);
    let dosbox_x_score = pack_swar21(
        if win16_or_exotic || booter { 96 } else { 90 },
        82,
        if dosbox_x_available { 88 } else { 10 },
    );
    let native_score = pack_swar21(if simple_native { 99 } else { 28 }, 94, if simple_native { 100 } else { 40 });

    if dosbox_x_available && swar21_total(dosbox_x_score) > swar21_total(staging_score) && win16_or_exotic {
        VpcBackendTier::DosBoxX
    } else if simple_native && swar21_total(native_score) >= swar21_total(staging_score) {
        VpcBackendTier::NativeHyperDos
    } else {
        VpcBackendTier::DosBoxStaging
    }
}

#[derive(Clone, Debug)]
pub struct ExodosImportReport {
    pub title: String,
    pub dir: PathBuf,
    pub primary_exe: Option<PathBuf>,
    pub trits: BalTrit64,
    pub solved: SolvedVirtualPc,
    pub legacy_overrides_found: usize,
    pub summary: String,
}

fn read_small_text(p: &Path, limit: usize) -> Option<String> {
    let mut f = File::open(p).ok()?;
    let mut buf = vec![0u8; limit];
    let n = f.read(&mut buf).ok()?;
    buf.truncate(n);
    Some(String::from_utf8_lossy(&buf).into_owned())
}

fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{}>", tag);
    let close = format!("</{}>", tag);
    let i = xml.find(&open)? + open.len();
    let j = xml[i..].find(&close)?;
    Some(xml[i..i + j].trim().to_string())
}

fn enrich_trits_from_conf_text(txt: &str, trits: &mut BalTrit64, overrides: &mut usize) {
    for raw in txt.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with('[') {
            continue;
        }
        let low = line.to_ascii_lowercase();
        if low.starts_with("loadfix") {
            trit_require(trits, TRIT_LOADFIX_NEEDED);
            *overrides += 1;
        } else if low.starts_with("boot ") || low.starts_with("boot\"") {
            trit_require(trits, TRIT_BOOTER_IMG);
            *overrides += 1;
        }
        let Some((k_raw, v_raw)) = low.split_once('=') else { continue };
        let k = k_raw.trim();
        let v = v_raw.trim();
        match k {
            "machine" => {
                *overrides += 1;
                match v {
                    "hercules" | "mda" => trit_require(trits, TRIT_HERCULES_MDA),
                    "pcjr" => trit_require(trits, TRIT_PCJR),
                    "tandy" => trit_require(trits, TRIT_TANDY),
                    "cga" => trit_require(trits, TRIT_CGA),
                    "ega" => trit_require(trits, TRIT_EGA),
                    "vgaonly" => trit_require(trits, TRIT_VGAONLY_SPLIT),
                    "svga_et4000" => trit_require(trits, TRIT_SVGA_ET4000),
                    "vesa_oldvbe" => trit_require(trits, TRIT_VESA_OLDVBE),
                    "vesa_nolfb" => trit_require(trits, TRIT_VESA_NOLFB),
                    _ => trit_require(trits, TRIT_VESA_VBE),
                }
            }
            "cputype" if v.contains("prefetch") => {
                trit_require(trits, TRIT_REAL_PREFETCH_SMC);
                *overrides += 1;
            }
            "ems" if v == "false" => {
                trit_require(trits, TRIT_NO_EMS);
                trit_forbid(trits, TRIT_EMS_NEEDED);
                *overrides += 1;
            }
            "xms" if v == "false" => {
                trit_require(trits, TRIT_NO_XMS);
                *overrides += 1;
            }
            "umb" if v == "false" => {
                trit_require(trits, TRIT_UMB_CONFLICT);
                *overrides += 1;
            }
            "sbtype" if v.contains("sbpro") => {
                trit_require(trits, TRIT_SBPRO_ONLY);
                *overrides += 1;
            }
            "gus" if v == "true" => {
                trit_require(trits, TRIT_GUS_ULTRAMID);
                *overrides += 1;
            }
            "mididevice" if v.contains("mt32") => {
                trit_require(trits, TRIT_MT32_SYSEX);
                *overrides += 1;
            }
            "mididevice" if v.contains("fluid") || v.contains("sc55") => {
                trit_require(trits, TRIT_SC55_GM);
                *overrides += 1;
            }
            "joysticktype" if v == "ch" || v == "fcs" => {
                trit_require(trits, TRIT_JOY_FLIGHTSTICK);
                *overrides += 1;
            }
            "timed" if v == "true" => {
                trit_require(trits, TRIT_JOY_TIMED);
                *overrides += 1;
            }
            "ipx" if v == "true" => {
                trit_require(trits, TRIT_IPX_MULTIPLAYER);
                *overrides += 1;
            }
            "voodoo" if v == "true" || v == "auto" => {
                trit_require(trits, TRIT_3DFX_VOODOO);
                *overrides += 1;
            }
            "cycles" | "cpu_cycles" => {
                *overrides += 1;
                if let Ok(n) = v.trim_start_matches("fixed ").parse::<u32>() {
                    if n <= 4000 {
                        trit_require(trits, TRIT_CYCLE_THROTTLE);
                    } else if n >= 25_000 {
                        trit_require(trits, TRIT_HIGH_CYCLES);
                    }
                } else if v == "max" {
                    trit_require(trits, TRIT_HIGH_CYCLES);
                }
            }
            _ => {}
        }
    }
}

fn enrich_trits_from_binary_probe(fp: &mut DosBinaryFingerprint, path: &Path) {
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(_) => return,
    };
    let mut buf = vec![0u8; 64 * 1024];
    let n = f.read(&mut buf).unwrap_or(0);
    buf.truncate(n);
    if bytes_contain(&buf, b"MT32") || bytes_contain(&buf, b"MT-32") || bytes_contain(&buf, b"MPU401") {
        trit_require(&mut fp.trits, TRIT_MT32_SYSEX);
        trit_require(&mut fp.trits, TRIT_MPU401_INTELLIGENT);
    }
    if bytes_contain(&buf, b"GENMIDI") || bytes_contain(&buf, b"SC-55") || bytes_contain(&buf, b"GM.DRV") {
        trit_require(&mut fp.trits, TRIT_SC55_GM);
    }
    if bytes_contain(&buf, b"IPX") || bytes_contain(&buf, b"NETBIOS") {
        trit_require(&mut fp.trits, TRIT_IPX_MULTIPLAYER);
    }
    if bytes_contain(&buf, b"CH FLIGHT") || bytes_contain(&buf, b"THRUSTMASTER") {
        trit_require(&mut fp.trits, TRIT_JOY_FLIGHTSTICK);
        trit_require(&mut fp.trits, TRIT_JOY_TIMED);
    }
    if bytes_contain(&buf, b"ET4000") {
        trit_require(&mut fp.trits, TRIT_SVGA_ET4000);
    }
    if bytes_contain(&buf, b"DISNEY") || bytes_contain(&buf, b"COVOX") {
        trit_require(&mut fp.trits, TRIT_DISNEY_COVOX);
    }
    if bytes_contain(&buf, b"Pinball") || bytes_contain(&buf, b"KEEN4") || bytes_contain(&buf, b"PREHIST") {
        trit_require(&mut fp.trits, TRIT_VGAONLY_SPLIT);
    }
    if fp.exec_kind == CompatExecKind::WinNe {
        trit_require(&mut fp.trits, TRIT_WIN31_NE);
    }
}

fn is_helper_or_installer_stem(stem: &str) -> bool {
    matches!(
        stem,
        "dos4gw" | "cwsdpmi" | "pmodew" | "dos32a" | "setup" | "install" | "setsound" | "soundset"
            | "setmain" | "setd" | "commit" | "ipxsetup" | "sersetup" | "ultramid" | "docshell"
            | "readme" | "helpme" | "picem" | "config" | "detect" | "sb16" | "sbpro" | "sblaster"
            | "sbclone" | "aria" | "gf166" | "nosound" | "pas16" | "paudio" | "soundrv" | "d202"
            | "dm" | "dmod" | "dwango" | "razorcd" | "bootdisk" | "bat2exe" | "t17view" | "black"
            | "qlaunch" | "dzip" | "pdipx" | "chocolate-doom" | "chocolate-doom-setup"
            | "joequake-gl" | "joequake-gl-sdl" | "inc" | "jtuner" | "list" | "snap" | "mssetup"
            | "autorun" | "mkiitrn3" | "dd3trn" | "tl" | "instdos" | "fdbench" | "fdsetup"
            | "demo_ea" | "q95"
    )
}

/// Selects the real primary game executable or launcher `.BAT` in a DOS game directory.
pub fn select_primary_game_executable(dir: &Path) -> Option<PathBuf> {
    let dir_stem = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .replace(' ', "");
    let mut best_bat: Option<(i32, PathBuf)> = None;
    let mut best_dos: Option<(i32, PathBuf)> = None;

    let mut scan_dirs = vec![dir.to_path_buf()];
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            if ent.path().is_dir() {
                let s = ent.file_name().to_string_lossy().to_ascii_lowercase().replace(' ', "");
                if s == dir_stem || s == "megarace" {
                    scan_dirs.push(ent.path());
                }
            }
        }
    }

    for sd in scan_dirs {
        let Ok(rd) = fs::read_dir(&sd) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            if !p.is_file() {
                continue;
            }
            let name_low = ent.file_name().to_string_lossy().to_ascii_lowercase();
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            if is_helper_or_installer_stem(&stem) || stem.contains("gus") {
                continue;
            }
            if name_low.ends_with(".bat") {
                if let Some(tgt) = resolve_bat_target_exe(&p) {
                    let mut score = 200_i32;
                    if stem.replace(' ', "") == dir_stem || stem == "go" || stem == "start" {
                        score += 50;
                    }
                    if best_bat.as_ref().map(|(s, _)| score > *s).unwrap_or(true) {
                        best_bat = Some((score, tgt));
                    }
                }
                continue;
            }
            if !name_low.ends_with(".exe") && !name_low.ends_with(".com") {
                continue;
            }
            let fp = fingerprint_dos_binary(&p);
            if matches!(fp.exec_kind, CompatExecKind::WinPe | CompatExecKind::WinNe) {
                continue;
            }
            let sz = ent.metadata().map(|m| m.len() as i32).unwrap_or(0);
            let mut score = (sz / 1024).clamp(1, 300);
            if stem.replace(' ', "") == dir_stem {
                score += 400;
            }
            let pfx: String = dir_stem.chars().take(4).collect();
            if stem.starts_with(&pfx) && dir_stem.chars().count() >= 3 {
                score += 120;
            }
            if name_low.ends_with(".exe") {
                score += 40;
            }
            if best_dos.as_ref().map(|(s, _)| score > *s).unwrap_or(true) {
                best_dos = Some((score, p));
            }
        }
    }

    best_dos.or(best_bat).map(|(_, p)| p)
}

/// Imports any eXoDOS game folder (`.conf`, LaunchBox `.xml`, `.bat`, `.cue/.iso/.chd`, `.img`, executables)
/// and synthesizes the optimal conflict-free `SolvedVirtualPc`.
pub fn import_exodos_game_dir(dir: &Path, target_exe: Option<&Path>, dosbox_x_available: bool) -> ExodosImportReport {
    let norm_dir = if dir.is_file() {
        dir.parent().unwrap_or(dir).to_path_buf()
    } else {
        dir.to_path_buf()
    };
    let mut title = norm_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("eXoDOS Game")
        .to_string();
    let dir_stem = title.to_ascii_lowercase().replace(' ', "");

    let mut primary_exe = target_exe
        .map(|p| p.to_path_buf())
        .or_else(|| select_primary_game_executable(&norm_dir));
    let mut trits = BalTrit64::ZERO;
    let mut era = GameEra::EraMid90s486;
    let mut exec_kind = CompatExecKind::MzReal16;
    let mut overrides = 0usize;
    let mut discs: Vec<PathBuf> = Vec::new();
    let mut boot_img: Option<PathBuf> = None;

    if let Ok(rd) = fs::read_dir(&norm_dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                let low_d = ent.file_name().to_string_lossy().to_ascii_lowercase();
                if low_d.ends_with(".cd") && !dir_stem.is_empty() && low_d.trim_end_matches(".cd").replace(' ', "") == dir_stem {
                    discs.push(p);
                    trit_require(&mut trits, TRIT_CDROM_IMAGE);
                }
                continue;
            }
            let name_low = ent.file_name().to_string_lossy().to_ascii_lowercase();
            if name_low.ends_with(".conf") {
                if let Some(txt) = read_small_text(&p, 64 * 1024) {
                    enrich_trits_from_conf_text(&txt, &mut trits, &mut overrides);
                }
            } else if name_low.ends_with(".bat") && !name_low.contains("gus") {
                if let Some(txt) = read_small_text(&p, 32 * 1024) {
                    enrich_trits_from_conf_text(&txt, &mut trits, &mut overrides);
                }
            } else if name_low.ends_with(".xml") {
                if let Some(xml) = read_small_text(&p, 64 * 1024) {
                    if let Some(t) = extract_xml_tag(&xml, "Title") {
                        title = t;
                    }
                    if let Some(g) = extract_xml_tag(&xml, "Genre") {
                        let gl = g.to_ascii_lowercase();
                        if gl.contains("flight") || gl.contains("sim") {
                            trit_require(&mut trits, TRIT_JOY_FLIGHTSTICK);
                            trit_require(&mut trits, TRIT_JOY_TIMED);
                        }
                    }
                    if let Some(d) = extract_xml_tag(&xml, "ReleaseDate") {
                        if let Some(yr) = d.get(..4).and_then(|y| y.parse::<u32>().ok()) {
                            if yr <= 1986 {
                                trit_require(&mut trits, TRIT_XT_8086);
                                trit_require(&mut trits, TRIT_CYCLE_THROTTLE);
                            } else if yr <= 1992 {
                                trit_require(&mut trits, TRIT_AT_286);
                            } else if yr >= 1996 {
                                trit_require(&mut trits, TRIT_PENTIUM);
                                trit_require(&mut trits, TRIT_HIGH_CYCLES);
                            }
                        }
                    }
                }
            } else if name_low.ends_with(".cue") || name_low.ends_with(".iso") || name_low.ends_with(".chd") {
                discs.push(p);
                trit_require(&mut trits, TRIT_CDROM_IMAGE);
                if name_low.ends_with(".cue") {
                    trit_require(&mut trits, TRIT_CD_REDBOOK);
                }
            } else if name_low.ends_with(".ima") || name_low.ends_with(".img") {
                if boot_img.is_none() {
                    boot_img = Some(p);
                }
                trit_require(&mut trits, TRIT_BOOTER_IMG);
            }
        }
    }
    if discs.is_empty() && !dir_stem.is_empty() {
        if let Some(parent) = norm_dir.parent() {
            if let Ok(rd) = fs::read_dir(parent) {
                for ent in rd.flatten() {
                    let ep = ent.path();
                    let low = ent.file_name().to_string_lossy().to_ascii_lowercase();
                    let estem = ep.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase().replace(' ', "");
                    if estem == dir_stem && (low.ends_with(".cd") || low.ends_with(".cue") || low.ends_with(".iso")) {
                        discs.push(ep);
                        trit_require(&mut trits, TRIT_CDROM_IMAGE);
                    }
                }
            }
        }
    }
    discs.sort();
    if discs.len() > 1 {
        trit_require(&mut trits, TRIT_MULTIDISC_CUE);
    }

    if let Some(ref exe) = primary_exe {
        let mut fp = fingerprint_dos_binary(exe);
        enrich_trits_from_binary_probe(&mut fp, exe);
        if discs.is_empty() {
            if let Some(cd) = fp.cdrom_image {
                discs.push(cd);
                trit_require(&mut trits, TRIT_CDROM_IMAGE);
            }
        }
        trits.pos |= fp.trits.pos;
        trits.neg |= fp.trits.neg & !trits.pos;
        era = fp.era;
        exec_kind = fp.exec_kind;
    } else if discs.len() == 1 && norm_dir.join("Endorfun (USA).bin").exists() {
        primary_exe = None;
    }

    let solved = solve_exodos_vpc_sat(trits, era, exec_kind, discs, boot_img, dosbox_x_available);
    let summary = format!("eXoDOS [{}]: {} (overrides={})", title, solved.summary, overrides);
    ExodosImportReport {
        title,
        dir: norm_dir,
        primary_exe,
        trits,
        solved,
        legacy_overrides_found: overrides,
        summary,
    }
}

#[derive(Clone, Debug)]
pub struct SelfHealDiagnosis {
    pub healed: bool,
    pub s3_anomaly_score: f32,
    pub pattern_matched: String,
    pub updated_trits: BalTrit64,
    pub updated_vpc: SolvedVirtualPc,
    pub summary: String,
}

/// Inspects crash logs/symptoms (`dosbox_last.log`) and repairs BalTrit64 + 32-var HyperSAT VPC settings.
pub fn diagnose_and_self_heal_launch(
    log_or_symptom: &str,
    prev_trits: BalTrit64,
    era: GameEra,
    exec_kind: CompatExecKind,
    dosbox_x_available: bool,
) -> SelfHealDiagnosis {
    let lo = log_or_symptom.to_ascii_lowercase();
    let mut trits = prev_trits;
    let mut patterns: Vec<&'static str> = Vec::new();
    let mut score = 0.0_f32;

    if lo.contains("packed file is corrupt") || lo.contains("exepack") {
        trit_require(&mut trits, TRIT_LOADFIX_NEEDED);
        patterns.push("loadfix_exepack");
        score += 0.45;
    }
    if lo.contains("runtime error 200") || lo.contains("divide overflow") || lo.contains("division by zero") {
        trit_require(&mut trits, TRIT_TURBO_PASCAL_RT200);
        trit_require(&mut trits, TRIT_CYCLE_THROTTLE);
        trit_forbid(&mut trits, TRIT_HIGH_CYCLES);
        patterns.push("tp_rt200_throttle");
        score += 0.55;
    }
    if lo.contains("emm386") || lo.contains("expanded memory") || (lo.contains("ems") && lo.contains("error")) {
        trit_require(&mut trits, TRIT_NO_EMS);
        trit_forbid(&mut trits, TRIT_EMS_NEEDED);
        patterns.push("disable_ems");
        score += 0.40;
    }
    if lo.contains("vesa") || lo.contains("svga") || lo.contains("mode not supported") || lo.contains("vbe") {
        trit_require(&mut trits, TRIT_VESA_OLDVBE);
        patterns.push("vesa_oldvbe_fallback");
        score += 0.42;
    }
    if lo.contains("sound blaster") || lo.contains("sb16") || lo.contains("dma") || lo.contains("irq") {
        trit_require(&mut trits, TRIT_SBPRO_ONLY);
        patterns.push("sbpro2_safe_fallback");
        score += 0.38;
    }
    if lo.contains("not enough conventional memory") || lo.contains("insufficient memory") {
        trit_require(&mut trits, TRIT_LOADFIX_NEEDED);
        patterns.push("conventional_mem_fix");
        score += 0.35;
    }

    let healed = !patterns.is_empty();
    let updated_vpc = solve_exodos_vpc_sat(trits, era, exec_kind, Vec::new(), None, dosbox_x_available);
    let pat_str = if patterns.is_empty() {
        "none".to_string()
    } else {
        patterns.join("+")
    };
    let summary = if healed {
        format!(
            "S3_HEAL [score={:.2}|{}]: {}",
            score.min(1.0),
            pat_str,
            updated_vpc.summary
        )
    } else {
        "S3_HEAL nominal: no known DOS failure signature detected".to_string()
    };

    SelfHealDiagnosis {
        healed,
        s3_anomaly_score: score.min(1.0),
        pattern_matched: pat_str,
        updated_trits: trits,
        updated_vpc,
        summary,
    }
}

#[derive(Clone, Debug)]
pub struct VpcLedgerEntry {
    pub key: String,
    pub fp_hash: u64,
    pub archetype_id: String,
    pub machine: String,
    pub cputype: String,
    pub backend: String,
    pub verify_count: u32,
}

#[derive(Clone, Debug, Default)]
pub struct VpcCompatLedger {
    pub entries: BTreeMap<String, VpcLedgerEntry>,
}

impl VpcCompatLedger {
    pub fn default_path() -> PathBuf {
        user_appdata_root().join("exodos_vpc_ledger.txt")
    }

    pub fn load_from(path: &Path) -> Self {
        let mut ledger = Self::default();
        let Ok(txt) = fs::read_to_string(path) else {
            return ledger;
        };
        for line in txt.lines() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('|').collect();
            if cols.len() >= 7 && cols[0] == "VPC1" {
                let fp_hash = u64::from_str_radix(cols[2], 16).unwrap_or(0);
                let verify_count = cols[6].parse::<u32>().unwrap_or(1);
                ledger.entries.insert(
                    cols[1].to_string(),
                    VpcLedgerEntry {
                        key: cols[1].to_string(),
                        fp_hash,
                        archetype_id: cols[3].to_string(),
                        machine: cols[4].to_string(),
                        cputype: cols[5].to_string(),
                        backend: if cols.len() >= 8 { cols[7].to_string() } else { "DOSBox-Staging".to_string() },
                        verify_count,
                    },
                );
            }
        }
        ledger
    }

    pub fn record_verified(&mut self, game_key: &str, solved: &SolvedVirtualPc, trits: BalTrit64) {
        let norm = game_key.trim().to_ascii_lowercase().replace(['|', '\r', '\n'], "_");
        let fp_bytes = format!("{}:{}:{:016x}:{:016x}", norm, solved.archetype_id, trits.pos, trits.neg);
        let h = fnv1a_64(fp_bytes.as_bytes());
        let prev_cnt = self.entries.get(&norm).map(|e| e.verify_count).unwrap_or(0);
        self.entries.insert(
            norm.clone(),
            VpcLedgerEntry {
                key: norm,
                fp_hash: h,
                archetype_id: solved.archetype_id.to_string(),
                machine: solved.machine.clone(),
                cputype: solved.cputype.clone(),
                backend: solved.backend.label().to_string(),
                verify_count: prev_cnt.saturating_add(1),
            },
        );
    }

    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {}", parent.display(), e))?;
        }
        let mut out = String::from("# HyperDOS 4+ eXoDOS Verified Virtual PC Ledger\n");
        for e in self.entries.values() {
            out.push_str(&format!(
                "VPC1|{}|{:016x}|{}|{}|{}|{}|{}\n",
                e.key, e.fp_hash, e.archetype_id, e.machine, e.cputype, e.verify_count, e.backend
            ));
        }
        fs::write(path, out).map_err(|e| format!("write {}: {}", path.display(), e))
    }
}

fn folder_health_warnings(dir: &Path, rep: &ExodosImportReport) -> Vec<String> {
    let mut warns = Vec::new();
    if rep.primary_exe.is_none() {
        let has_win_ne = fs::read_dir(dir).ok().map(|rd| {
            rd.flatten().any(|e| {
                let n = e.file_name().to_string_lossy().to_ascii_lowercase();
                n == "autorun.exe" || n == "mssetup.exe"
            })
        }).unwrap_or(false);
        if !rep.solved.multidisc_images.is_empty() {
            warns.push("DISC-IMAGE-ONLY(Win/CD)".into());
        } else if has_win_ne {
            warns.push("WIN16-NE-SUBSYSTEM(Win3.1/WineVDM)".into());
        } else {
            warns.push("NON-DOS-ASSET-FOLDER".into());
        }
    }
    if dir.join("dig.ini").is_file() {
        if let Ok(txt) = fs::read_to_string(dir.join("dig.ini")) {
            let low = txt.to_ascii_lowercase();
            if low.contains("sndscape.dig") && dir.join("drivers").join("sb16.dig").is_file() {
                warns.push("WARN:dig.ini=SNDSCAPE(SB16 available)".into());
            }
        }
    }
    if dir.join("HEAVEN.BAT").is_file() {
        warns.push("AUTO-SUBST(E:=HEAVEN)".into());
    }
    if !rep.solved.multidisc_images.is_empty() {
        warns.push(format!("CD={}", rep.solved.multidisc_images.len()));
    }
    warns
}

/// Audits an entire eXoDOS-style library folder recursively (up to depth 2) and returns summary stats + per-game details.
pub fn audit_exodos_collection(root: &Path, dosbox_x_available: bool) -> String {
    let mut games = 0usize;
    let mut sat_ok = 0usize;
    let mut arch_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut dirs_to_scan = Vec::new();
    if root.is_dir() {
        if let Ok(rd) = fs::read_dir(root) {
            for ent in rd.flatten() {
                if ent.path().is_dir() {
                    dirs_to_scan.push(ent.path());
                }
            }
        }
        dirs_to_scan.sort();
        if dirs_to_scan.is_empty() {
            dirs_to_scan.push(root.to_path_buf());
        }
    }
    let mut rows = Vec::new();
    for d in dirs_to_scan {
        let rep = import_exodos_game_dir(&d, None, dosbox_x_available);
        let warns = folder_health_warnings(&d, &rep);
        if rep.primary_exe.is_some() || rep.legacy_overrides_found > 0 || !rep.solved.multidisc_images.is_empty() {
            games += 1;
            if rep.solved.sat_ok {
                sat_ok += 1;
            }
            *arch_counts.entry(rep.solved.archetype_id).or_insert(0) += 1;
        }
        let exe_lbl = rep
            .primary_exe
            .as_ref()
            .and_then(|p| p.strip_prefix(&d).ok().map(|r| r.display().to_string()).or_else(|| p.file_name().map(|s| s.to_string_lossy().into_owned())))
            .unwrap_or_else(|| "-".to_string());
        let warn_sfx = if warns.is_empty() { String::new() } else { format!(" | {}", warns.join(" ")) };
        rows.push(format!(
            "  {:<18} | exe={:<18} | {} | {} {} {}MB gus={}{}",
            d.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
            exe_lbl,
            rep.solved.archetype_id,
            rep.solved.machine,
            rep.solved.cputype,
            rep.solved.memsize_mb,
            rep.solved.gus,
            warn_sfx
        ));
    }
    let header = format!(
        "eXoDOS Audit ({}): games={} | SAT={}/{} | archetypes_used={}",
        root.display(),
        games,
        sat_ok,
        games,
        arch_counts.len()
    );
    if rows.is_empty() {
        header
    } else {
        format!("{}\n{}", header, rows.join("\n"))
    }
}

pub fn apply_vpc_to_cfg(solved: &SolvedVirtualPc, cfg: &mut DosConfig) {
    cfg.machine = match solved.machine.as_str() {
        "svga_s3" => if solved.voodoo { "3dfx_voodoo".into() } else { "vesa_vbe".into() },
        other => other.to_string(),
    };
    cfg.crt_preset = solved.crt_preset.clone();
    cfg.cga_composite = solved.cga_composite;
    cfg.tdfx_enabled = solved.voodoo;
    cfg.ems_mb = if solved.ems { cfg.ems_mb.max(32) } else { 0 };
    cfg.gus = solved.gus;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dos_compat_engine::TRIT_COM_TINY;

    #[test]
    fn all_18_vpc_archetypes_unique_and_self_match_highest() {
        let list = all_vpc_archetypes();
        assert_eq!(list.len(), 18);
        let mut seen = BTreeMap::new();
        for a in list {
            assert!(seen.insert(a.id, ()).is_none());
            assert!(a.dna != BalTrit64::ZERO);
            let (matched, sim) = match_best_vpc_archetype(a.dna);
            assert_eq!(matched.id, a.id);
            assert!(sim > 0.8);
        }
        assert_eq!(lookup_vpc_archetype_by_name("486_mt32").map(|x| x.midi_device), Some("mt32"));
    }

    #[test]
    fn exodos_32var_hypersat_enforces_cross_subsystem_constraints() {
        let mut vgaonly_t = BalTrit64::ZERO;
        trit_require(&mut vgaonly_t, TRIT_VGAONLY_SPLIT);
        trit_require(&mut vgaonly_t, TRIT_SBPRO_ONLY);
        let s1 = solve_exodos_vpc_sat(vgaonly_t, GameEra::EraEarly90s286_386, CompatExecKind::MzReal16, Vec::new(), None, false);
        assert!(s1.sat_ok);
        assert_eq!(s1.machine, "vgaonly");
        assert!(s1.preserve_vgaonly_on_staging);
        assert_eq!(s1.sb_type, "sbpro2");

        let mut voodoo_t = BalTrit64::ZERO;
        trit_require(&mut voodoo_t, TRIT_3DFX_VOODOO);
        trit_require(&mut voodoo_t, TRIT_IPX_MULTIPLAYER);
        let s2 = solve_exodos_vpc_sat(voodoo_t, GameEra::EraLate90sPentium, CompatExecKind::Protected32, Vec::new(), None, false);
        assert!(s2.sat_ok);
        assert!(s2.voodoo);
        assert_eq!(s2.machine, "svga_s3");
        assert!(s2.ipx_enabled);

        let mut rt200_t = BalTrit64::ZERO;
        trit_require(&mut rt200_t, TRIT_TURBO_PASCAL_RT200);
        trit_require(&mut rt200_t, TRIT_NO_EMS);
        let s3 = solve_exodos_vpc_sat(rt200_t, GameEra::EraEarly90s286_386, CompatExecKind::MzReal16, Vec::new(), None, false);
        assert!(s3.sat_ok);
        assert_eq!(s3.core, "normal");
        assert!(!s3.ems);
    }

    #[test]
    fn exodos_importer_reads_legacy_conf_xml_and_multidisc_cues() {
        let dir = std::env::temp_dir().join(format!("stackc_exodos_imp_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(
            dir.join("dosbox.conf"),
            "[dosbox]\nmachine=vgaonly\n[cpu]\ncycles=fixed 12000\n[sblaster]\nsbtype=sbpro2\n[midi]\nmididevice=mt32\n[joystick]\njoysticktype=ch\ntimed=true\n",
        ).expect("write conf");
        fs::write(dir.join("game.xml"), "<Game><Title>Wing Commander II</Title><ReleaseDate>1991-09-01</ReleaseDate><Genre>Flight Simulator</Genre></Game>").expect("write xml");
        fs::write(dir.join("disc1.cue"), "FILE \"disc1.bin\" BINARY\n").expect("cue1");
        fs::write(dir.join("disc2.cue"), "FILE \"disc2.bin\" BINARY\n").expect("cue2");

        let rep = import_exodos_game_dir(&dir, None, false);
        assert_eq!(rep.title, "Wing Commander II");
        assert!(rep.solved.sat_ok);
        assert_eq!(rep.solved.machine, "vgaonly");
        assert_eq!(rep.solved.midi_device, "mt32");
        assert_eq!(rep.solved.joystick_type, "ch");
        assert_eq!(rep.solved.multidisc_images.len(), 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn swar21_router_routes_win31_pcjr_and_staging_correctly() {
        let mut win_t = BalTrit64::ZERO;
        trit_require(&mut win_t, TRIT_WIN31_NE);
        assert_eq!(route_vpc_backend_swar21(&win_t, CompatExecKind::WinNe, true), VpcBackendTier::DosBoxX);
        assert_eq!(route_vpc_backend_swar21(&win_t, CompatExecKind::WinNe, false), VpcBackendTier::DosBoxStaging);

        let mut com_t = BalTrit64::ZERO;
        trit_require(&mut com_t, TRIT_COM_TINY);
        assert_eq!(route_vpc_backend_swar21(&com_t, CompatExecKind::Com, true), VpcBackendTier::NativeHyperDos);
    }

    #[test]
    fn s3_self_heal_repairs_errors_and_ledger_roundtrips() {
        let h1 = diagnose_and_self_heal_launch("Error: Packed file is corrupt; EMM386 conflict", BalTrit64::ZERO, GameEra::Era80sXt, CompatExecKind::MzReal16, false);
        assert!(h1.healed);
        assert_eq!(h1.updated_vpc.loadfix_kb, 64);
        assert!(!h1.updated_vpc.ems);

        let h2 = diagnose_and_self_heal_launch("Runtime error 200 at 0004:001A", BalTrit64::ZERO, GameEra::EraEarly90s286_386, CompatExecKind::MzReal16, false);
        assert!(h2.healed);
        assert_eq!(h2.updated_vpc.core, "normal");

        let lpath = std::env::temp_dir().join(format!("stackc_vpc_ledger_{}.txt", std::process::id()));
        let _ = fs::remove_file(&lpath);
        let mut ledger = VpcCompatLedger::default();
        ledger.record_verified("DOOM.EXE", &h2.updated_vpc, h2.updated_trits);
        ledger.save_to(&lpath).expect("save ledger");
        let loaded = VpcCompatLedger::load_from(&lpath);
        assert_eq!(loaded.entries.get("doom.exe").map(|e| e.verify_count), Some(1));
        let _ = fs::remove_file(&lpath);
    }

    #[test]
    fn sparse_untagged_exe_does_not_default_to_cga_booter_or_ipx() {
        // Empty/untagged BalTrit64 must fall back to clean svga_s3 without false CGA/GUS/IPX/joystick=ch
        let sol = solve_exodos_vpc_sat(BalTrit64::ZERO, GameEra::EraMid90s486, CompatExecKind::MzReal16, Vec::new(), None, false);
        assert!(sol.sat_ok);
        assert_eq!(sol.machine, "svga_s3");
        assert!(!sol.cga_composite);
        assert!(!sol.gus);
        assert!(!sol.ipx_enabled);
        assert_ne!(sol.joystick_type, "ch");
        assert_ne!(sol.archetype_id, "ibm5150_booter");
    }
}
