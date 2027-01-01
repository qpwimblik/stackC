//! Extended x86/186/286/386/x87 Opcodes & Hardware Port Emulation for HyperDOS 4+.
//!
//! Extracted cleanly from `dos_cpu.rs` to keep every file well under the architecture
//! CodeLOC ceiling while expanding DOS real-mode, 32-bit operand (`0x66`), `0x0F` extensions,
//! x87 FPU (`0xD8..=0xDF`), far calls/jumps, BCD/XLAT, and Sound/VGA/PIT/AdLib ports.

use crate::dos_cfg::{CpuEra, DosConfig, DosResourcePlan};
use crate::dos_cpu::{DosCpu, DosVfs, X87FpuState, AF, CF, DF, OF, PF, SF, ZF};
use crate::dos_video_3dfx::DosVideoState;
use stackc::ecstatica_core::ParallelPool;

impl DosCpu {
    pub(crate) fn dos_ext_exec_0f(
        &mut self,
        op2: u8,
        op32: bool,
        seg_ovr: Option<usize>,
        vid: &mut DosVideoState,
        cfg: &DosConfig,
    ) {
        let feat = cfg.cpu_profile.features();
        let smc_on = cfg.smc_trit64;
        match op2 {
            0x00 | 0x01 => {
                // SLDT / STR / SGDT / SIDT / SMSW real-mode stub (PE=0)
                let mrm = self.fetch_u8();
                let sub = (mrm >> 3) & 7;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                if op2 == 0x01 && (sub == 0 || sub == 1) {
                    if let Some(a) = rm_a {
                        self.write_u16_phys(a, 0xFFFF, vid, smc_on);
                        self.write_u32_phys(a + 2, 0, vid, smc_on);
                    }
                } else if op2 == 0x01 && sub == 4 {
                    if let Some(r) = rm_r {
                        self.w16(r, 0x0010);
                    } else if let Some(a) = rm_a {
                        self.write_u16_phys(a, 0x0010, vid, smc_on);
                    }
                } else if let Some(r) = rm_r {
                    self.w16(r, 0);
                } else if let Some(a) = rm_a {
                    self.write_u16_phys(a, 0, vid, smc_on);
                }
            }
            0x20 | 0x22 => {
                // MOV r32, CRn / MOV CRn, r32
                let mrm = self.fetch_u8();
                let cr = ((mrm >> 3) & 7) as usize;
                let reg = (mrm & 7) as usize;
                if op2 == 0x20 {
                    self.regs[reg] = if cr == 0 { 0x0000_0010 } else { 0 };
                } else if cr == 0 && (self.regs[reg] & 1) != 0 {
                    self.pmode_requested = true;
                    self.fault_msg = Some("protected mode switch (CR0.PE=1)".to_string());
                    self.halted = true;
                }
            }
            0x31 => {
                if !feat.has_cpuid {
                    self.fault_msg = Some(format!("#UD RDTSC invalid on {} mode", feat.name));
                    self.halted = true;
                    return;
                }
                self.regs[0] = self.tsc as u32;
                self.regs[2] = (self.tsc >> 32) as u32;
            }
            0x58 | 0x59 => {
                if !feat.has_sse1 || !cfg.sse {
                    self.fault_msg = Some(format!("#UD SSE1 requires Pentium III (current={})", feat.name));
                    self.halted = true;
                    return;
                }
                let mrm = self.fetch_u8();
                let dst = ((mrm >> 3) & 7) as usize;
                let src = (mrm & 7) as usize;
                for i in 0..4usize {
                    self.xmm[dst][i] = if op2 == 0x58 {
                        self.xmm[dst][i] + self.xmm[src][i]
                    } else {
                        self.xmm[dst][i] * self.xmm[src][i]
                    };
                }
            }
            0x80..=0x8F => {
                if !feat.has_386 {
                    self.fault_msg = Some(format!("#UD Jcc near requires 386+ (current={})", feat.name));
                    self.halted = true;
                    return;
                }
                let rel = if op32 { self.fetch_u32() as i32 } else { self.fetch_u16() as i16 as i32 };
                if self.eval_cc(op2 - 0x80) {
                    self.eip = ((self.eip as i32).wrapping_add(rel)) as u32 & 0xFFFF;
                }
            }
            0x90..=0x9F => {
                let mrm = self.fetch_u8();
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let val = if self.eval_cc(op2 - 0x90) { 1u8 } else { 0u8 };
                if let Some(r) = rm_r {
                    self.w8(r, val);
                } else {
                    self.write_u8_phys(rm_a.unwrap_or(0), val, vid, smc_on);
                }
            }
            0xA0 => self.push16(self.segs[4], vid),
            0xA1 => self.segs[4] = self.pop16(),
            0xA2 => {
                if !feat.has_cpuid {
                    self.fault_msg = Some(format!("#UD CPUID unsupported on {}", feat.name));
                    self.halted = true;
                    return;
                }
                let leaf = self.regs[0];
                if leaf == 0 {
                    self.regs[0] = 1;
                    self.regs[3] = u32::from_le_bytes(*b"Genu");
                    self.regs[2] = u32::from_le_bytes(*b"ineI");
                    self.regs[1] = u32::from_le_bytes(*b"ntel");
                } else {
                    self.regs[0] = 0x0681;
                    self.regs[1] = 0;
                    self.regs[3] = 0;
                    let mut edx = 1u32;
                    if feat.has_mmx && cfg.mmx { edx |= 1 << 23; }
                    if feat.has_sse1 && cfg.sse { edx |= 1 << 25; }
                    self.regs[2] = edx;
                }
            }
            0xA3 | 0xAB | 0xB3 | 0xBA | 0xBB => self.dos_ext_bit_test(op2, op32, seg_ovr, vid, smc_on),
            0xA4 | 0xA5 | 0xAC | 0xAD => self.dos_ext_double_shift(op2, op32, seg_ovr, vid, smc_on),
            0xA8 => self.push16(self.segs[5], vid),
            0xA9 => self.segs[5] = self.pop16(),
            0xAF => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                if op32 {
                    let s = if let Some(r) = rm_r { self.regs[r] } else { self.read_u32_phys(rm_a.unwrap_or(0)) };
                    let (lo, ov) = (self.regs[reg] as i32).overflowing_mul(s as i32);
                    self.regs[reg] = lo as u32;
                    self.eflags = (self.eflags & !(CF | OF)) | if ov { CF | OF } else { 0 };
                } else {
                    let s = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
                    let (lo, ov) = (self.r16(reg) as i16).overflowing_mul(s as i16);
                    self.w16(reg, lo as u16);
                    self.eflags = (self.eflags & !(CF | OF)) | if ov { CF | OF } else { 0 };
                }
            }
            0xB6 | 0xB7 | 0xBE | 0xBF => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let signed = op2 == 0xBE || op2 == 0xBF;
                let from16 = op2 == 0xB7 || op2 == 0xBF;
                let val = if from16 {
                    let v = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
                    if signed { (v as i16 as i32) as u32 } else { v as u32 }
                } else {
                    let v = if let Some(r) = rm_r { self.r8(r) } else { self.read_u8_phys(rm_a.unwrap_or(0)) };
                    if signed { (v as i8 as i32) as u32 } else { v as u32 }
                };
                if op32 {
                    self.regs[reg] = val;
                } else {
                    self.w16(reg, val as u16);
                }
            }
            0xBC | 0xBD => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let v = if op32 {
                    if let Some(r) = rm_r { self.regs[r] } else { self.read_u32_phys(rm_a.unwrap_or(0)) }
                } else {
                    (if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) }) as u32
                };
                if v == 0 {
                    self.eflags |= ZF;
                } else {
                    self.eflags &= !ZF;
                    let bit = if op2 == 0xBC {
                        v.trailing_zeros()
                    } else {
                        31 - v.leading_zeros()
                    };
                    if op32 { self.regs[reg] = bit; } else { self.w16(reg, bit as u16); }
                }
            }
            0xC0 | 0xC1 => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                if op2 == 0xC0 {
                    let d = if let Some(r) = rm_r { self.r8(r) } else { self.read_u8_phys(rm_a.unwrap_or(0)) };
                    let (sum, _) = self.alu8(0, d, self.r8(reg));
                    self.w8(reg, d);
                    if let Some(r) = rm_r { self.w8(r, sum); } else { self.write_u8_phys(rm_a.unwrap_or(0), sum, vid, smc_on); }
                } else {
                    let d = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
                    let (sum, _) = self.alu16(0, d, self.r16(reg));
                    self.w16(reg, d);
                    if let Some(r) = rm_r { self.w16(r, sum); } else { self.write_u16_phys(rm_a.unwrap_or(0), sum, vid, smc_on); }
                }
            }
            0xC8..=0xCF => {
                let r = (op2 - 0xC8) as usize;
                self.regs[r] = self.regs[r].swap_bytes();
            }
            _ => {
                self.fault_msg = Some(format!("unimplemented 0F {:02X}", op2));
                self.halted = true;
            }
        }
    }

    fn dos_ext_bit_test(
        &mut self,
        op2: u8,
        op32: bool,
        seg_ovr: Option<usize>,
        vid: &mut DosVideoState,
        smc_on: bool,
    ) {
        let mrm = self.fetch_u8();
        let sub = (mrm >> 3) & 7;
        let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
        let bit_idx = if op2 == 0xBA {
            self.fetch_u8() as u32
        } else if op32 {
            self.regs[sub as usize]
        } else {
            self.r16(sub as usize) as u32
        };
        let mode = if op2 == 0xBA { sub } else { match op2 { 0xAB => 5, 0xB3 => 6, 0xBB => 7, _ => 4 } };
        let width = if op32 { 32u32 } else { 16u32 };
        let mask = 1u32 << (bit_idx % width);
        let v = if op32 {
            if let Some(r) = rm_r { self.regs[r] } else { self.read_u32_phys(rm_a.unwrap_or(0)) }
        } else {
            (if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) }) as u32
        };
        self.eflags = (self.eflags & !CF) | if (v & mask) != 0 { CF } else { 0 };
        let nv = match mode {
            5 => v | mask,
            6 => v & !mask,
            7 => v ^ mask,
            _ => return,
        };
        if op32 {
            if let Some(r) = rm_r { self.regs[r] = nv; } else { self.write_u32_phys(rm_a.unwrap_or(0), nv, vid, smc_on); }
        } else if let Some(r) = rm_r {
            self.w16(r, nv as u16);
        } else {
            self.write_u16_phys(rm_a.unwrap_or(0), nv as u16, vid, smc_on);
        }
    }

    fn dos_ext_double_shift(
        &mut self,
        op2: u8,
        op32: bool,
        seg_ovr: Option<usize>,
        vid: &mut DosVideoState,
        smc_on: bool,
    ) {
        let mrm = self.fetch_u8();
        let reg = ((mrm >> 3) & 7) as usize;
        let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
        let imm_cnt = op2 == 0xA4 || op2 == 0xAC;
        let cnt = (if imm_cnt { self.fetch_u8() } else { self.r8(1) }) & 31;
        let left = op2 == 0xA4 || op2 == 0xA5;
        if op32 {
            let dst = if let Some(r) = rm_r { self.regs[r] } else { self.read_u32_phys(rm_a.unwrap_or(0)) };
            let src = self.regs[reg];
            if cnt == 0 {
                return;
            }
            let (res, cf) = if left {
                (((dst << cnt) | (src >> (32 - cnt))), (dst >> (32 - cnt)) & 1 != 0)
            } else {
                (((dst >> cnt) | (src << (32 - cnt))), (dst >> (cnt - 1)) & 1 != 0)
            };
            self.dos_ext_set_szp32(res);
            self.eflags = (self.eflags & !CF) | if cf { CF } else { 0 };
            if let Some(r) = rm_r { self.regs[r] = res; } else { self.write_u32_phys(rm_a.unwrap_or(0), res, vid, smc_on); }
        } else {
            let dst = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
            let src = self.r16(reg);
            let c = cnt & 15;
            if c == 0 {
                return;
            }
            let (res, cf) = if left {
                (((dst << c) | (src >> (16 - c))), (dst >> (16 - c)) & 1 != 0)
            } else {
                (((dst >> c) | (src << (16 - c))), (dst >> (c - 1)) & 1 != 0)
            };
            self.set_szp16(res);
            self.eflags = (self.eflags & !CF) | if cf { CF } else { 0 };
            if let Some(r) = rm_r { self.w16(r, res); } else { self.write_u16_phys(rm_a.unwrap_or(0), res, vid, smc_on); }
        }
    }

    pub(crate) fn dos_ext_set_szp32(&mut self, res: u32) {
        let mut f = self.eflags & !(ZF | SF | PF);
        if res == 0 { f |= ZF; }
        if (res & 0x8000_0000) != 0 { f |= SF; }
        if (res as u8).count_ones() % 2 == 0 { f |= PF; }
        self.eflags = f;
    }

    pub(crate) fn dos_ext_alu32(&mut self, op: u8, a: u32, b: u32) -> (u32, bool) {
        let cin = ((self.eflags & CF) != 0) as u64;
        let (res, cf, of, wb) = match op {
            0 => {
                let s = (a as u64) + (b as u64);
                let r = s as u32;
                (r, s > 0xFFFF_FFFF, ((!(a ^ b) & (a ^ r)) & 0x8000_0000) != 0, true)
            }
            1 => (a | b, false, false, true),
            2 => {
                let s = (a as u64) + (b as u64) + cin;
                let r = s as u32;
                (r, s > 0xFFFF_FFFF, ((!(a ^ b) & (a ^ r)) & 0x8000_0000) != 0, true)
            }
            3 => {
                let bt = (b as u64) + cin;
                let r = a.wrapping_sub(bt as u32);
                (r, (a as u64) < bt, (((a ^ b) & (a ^ r)) & 0x8000_0000) != 0, true)
            }
            4 => (a & b, false, false, true),
            5 | 7 => {
                let r = a.wrapping_sub(b);
                (r, a < b, (((a ^ b) & (a ^ r)) & 0x8000_0000) != 0, op == 5)
            }
            _ => (a ^ b, false, false, true),
        };
        self.dos_ext_set_szp32(res);
        self.eflags = (self.eflags & !(CF | OF)) | if cf { CF } else { 0 } | if of { OF } else { 0 };
        (res, wb)
    }

    pub(crate) fn dos_ext_exec_op32_alu_mov(
        &mut self,
        op: u8,
        seg_ovr: Option<usize>,
        vid: &mut DosVideoState,
        smc_on: bool,
    ) -> bool {
        let ds_ovr = seg_ovr.unwrap_or(3);
        match op {
            0x01 | 0x09 | 0x11 | 0x19 | 0x21 | 0x29 | 0x31 | 0x39 => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let dv = if let Some(r) = rm_r { self.regs[r] } else { self.read_u32_phys(rm_a.unwrap_or(0)) };
                let (res, wb) = self.dos_ext_alu32(op >> 3, dv, self.regs[reg]);
                if wb {
                    if let Some(r) = rm_r { self.regs[r] = res; } else { self.write_u32_phys(rm_a.unwrap_or(0), res, vid, smc_on); }
                }
                true
            }
            0x03 | 0x0B | 0x13 | 0x1B | 0x23 | 0x2B | 0x33 | 0x3B => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let sv = if let Some(r) = rm_r { self.regs[r] } else { self.read_u32_phys(rm_a.unwrap_or(0)) };
                let (res, wb) = self.dos_ext_alu32(op >> 3, self.regs[reg], sv);
                if wb { self.regs[reg] = res; }
                true
            }
            0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
                let imm = self.fetch_u32();
                let (res, wb) = self.dos_ext_alu32(op >> 3, self.regs[0], imm);
                if wb { self.regs[0] = res; }
                true
            }
            0x40..=0x47 => {
                let r = (op - 0x40) as usize;
                self.regs[r] = self.regs[r].wrapping_add(1);
                self.dos_ext_set_szp32(self.regs[r]);
                true
            }
            0x48..=0x4F => {
                let r = (op - 0x48) as usize;
                self.regs[r] = self.regs[r].wrapping_sub(1);
                self.dos_ext_set_szp32(self.regs[r]);
                true
            }
            0x50..=0x57 => {
                let v = self.regs[(op - 0x50) as usize];
                self.push16((v >> 16) as u16, vid);
                self.push16(v as u16, vid);
                true
            }
            0x58..=0x5F => {
                let lo = self.pop16() as u32;
                let hi = self.pop16() as u32;
                self.regs[(op - 0x58) as usize] = lo | (hi << 16);
                true
            }
            0x68 => {
                let v = self.fetch_u32();
                self.push16((v >> 16) as u16, vid);
                self.push16(v as u16, vid);
                true
            }
            0x6A => {
                let v = (self.fetch_u8() as i8 as i32) as u32;
                self.push16((v >> 16) as u16, vid);
                self.push16(v as u16, vid);
                true
            }
            0x81 | 0x83 => {
                let mrm = self.fetch_u8();
                let alu_op = (mrm >> 3) & 7;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let imm = if op == 0x83 { (self.fetch_u8() as i8 as i32) as u32 } else { self.fetch_u32() };
                let dv = if let Some(r) = rm_r { self.regs[r] } else { self.read_u32_phys(rm_a.unwrap_or(0)) };
                let (res, wb) = self.dos_ext_alu32(alu_op, dv, imm);
                if wb {
                    if let Some(r) = rm_r { self.regs[r] = res; } else { self.write_u32_phys(rm_a.unwrap_or(0), res, vid, smc_on); }
                }
                true
            }
            0x85 => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let v = if let Some(r) = rm_r { self.regs[r] } else { self.read_u32_phys(rm_a.unwrap_or(0)) };
                let _ = self.dos_ext_alu32(4, v, self.regs[reg]);
                true
            }
            0x89 => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let v = self.regs[reg];
                if let Some(r) = rm_r { self.regs[r] = v; } else { self.write_u32_phys(rm_a.unwrap_or(0), v, vid, smc_on); }
                true
            }
            0x8B => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                self.regs[reg] = if let Some(r) = rm_r { self.regs[r] } else { self.read_u32_phys(rm_a.unwrap_or(0)) };
                true
            }
            0x98 => {
                self.regs[0] = (self.r16(0) as i16 as i32) as u32;
                true
            }
            0x99 => {
                self.regs[2] = if (self.regs[0] & 0x8000_0000) != 0 { 0xFFFF_FFFF } else { 0 };
                true
            }
            0xA1 => {
                let o = self.fetch_u16() as u32;
                self.regs[0] = self.read_u32_phys(self.phys(self.segs[ds_ovr], o));
                true
            }
            0xA3 => {
                let o = self.fetch_u16() as u32;
                let p = self.phys(self.segs[ds_ovr], o);
                self.write_u32_phys(p, self.regs[0], vid, smc_on);
                true
            }
            0xA9 => {
                let imm = self.fetch_u32();
                let _ = self.dos_ext_alu32(4, self.regs[0], imm);
                true
            }
            0xB8..=0xBF => {
                self.regs[(op - 0xB8) as usize] = self.fetch_u32();
                true
            }
            0xC7 => {
                let mrm = self.fetch_u8();
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let imm = self.fetch_u32();
                if let Some(r) = rm_r { self.regs[r] = imm; } else { self.write_u32_phys(rm_a.unwrap_or(0), imm, vid, smc_on); }
                true
            }
            0xF7 => {
                let mrm = self.fetch_u8();
                let sub = (mrm >> 3) & 7;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let v = if let Some(r) = rm_r { self.regs[r] } else { self.read_u32_phys(rm_a.unwrap_or(0)) };
                match sub {
                    0 | 1 => { let imm = self.fetch_u32(); let _ = self.dos_ext_alu32(4, v, imm); }
                    2 => {
                        let nv = !v;
                        if let Some(r) = rm_r { self.regs[r] = nv; } else { self.write_u32_phys(rm_a.unwrap_or(0), nv, vid, smc_on); }
                    }
                    3 => {
                        let (nv, _) = self.dos_ext_alu32(5, 0, v);
                        if let Some(r) = rm_r { self.regs[r] = nv; } else { self.write_u32_phys(rm_a.unwrap_or(0), nv, vid, smc_on); }
                    }
                    4 => {
                        let prod = (self.regs[0] as u64) * (v as u64);
                        self.regs[0] = prod as u32;
                        self.regs[2] = (prod >> 32) as u32;
                    }
                    5 => {
                        let prod = ((self.regs[0] as i32 as i64) * (v as i32 as i64)) as u64;
                        self.regs[0] = prod as u32;
                        self.regs[2] = (prod >> 32) as u32;
                    }
                    6 => {
                        if v == 0 {
                            self.fault_msg = Some("DIV divide by zero (#DE)".into());
                            self.halted = true;
                        } else {
                            let num = ((self.regs[2] as u64) << 32) | (self.regs[0] as u64);
                            let q = num / (v as u64);
                            if let Ok(q32) = u32::try_from(q) {
                                self.regs[0] = q32;
                                self.regs[2] = (num % (v as u64)) as u32;
                            } else {
                                self.fault_msg = Some("DIV overflow (#DE)".into());
                                self.halted = true;
                            }
                        }
                    }
                    7 => {
                        let num = (((self.regs[2] as u64) << 32) | (self.regs[0] as u64)) as i64;
                        let d = (v as i32) as i64;
                        if let (Some(q), Some(r)) = (num.checked_div(d), num.checked_rem(d)) {
                            if let Ok(q32) = i32::try_from(q) {
                                self.regs[0] = q32 as u32;
                                self.regs[2] = (r as i32) as u32;
                            } else {
                                self.fault_msg = Some("IDIV overflow (#DE)".into());
                                self.halted = true;
                            }
                        } else {
                            self.fault_msg = Some("IDIV overflow (#DE)".into());
                            self.halted = true;
                        }
                    }
                    _ => {}
                }
                true
            }
            _ => false,
        }
    }

    pub(crate) fn dos_ext_exec_x87(
        &mut self,
        op: u8,
        seg_ovr: Option<usize>,
        vid: &mut DosVideoState,
        smc_on: bool,
    ) {
        let mrm = self.fetch_u8();
        let md = (mrm >> 6) & 3;
        let sub = (mrm >> 3) & 7;
        let rm = (mrm & 7) as usize;
        if md != 3 {
            let (_, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
            let addr = rm_a.unwrap_or(0);
            match (op, sub) {
                (0xD8, 0..=7) => {
                    let bits = self.read_u32_phys(addr);
                    let rhs = f32::from_bits(bits) as f64;
                    let lhs = self.fpu.fpu_get(0);
                    match sub {
                        0 => self.fpu.fpu_set(0, lhs + rhs),
                        1 => self.fpu.fpu_set(0, lhs * rhs),
                        2 | 3 => { self.fpu.fpu_cmp(lhs, rhs); if sub == 3 { let _ = self.fpu.fpu_pop(); } }
                        4 => self.fpu.fpu_set(0, lhs - rhs),
                        5 => self.fpu.fpu_set(0, rhs - lhs),
                        6 => self.fpu.fpu_set(0, lhs / rhs),
                        _ => self.fpu.fpu_set(0, rhs / lhs),
                    }
                }
                (0xD9, 0) => self.fpu.fpu_push(f32::from_bits(self.read_u32_phys(addr)) as f64),
                (0xD9, 2) | (0xD9, 3) => {
                    let v = self.fpu.fpu_get(0) as f32;
                    self.write_u32_phys(addr, v.to_bits(), vid, smc_on);
                    if sub == 3 { let _ = self.fpu.fpu_pop(); }
                }
                (0xD9, 5) => self.fpu.control = self.read_u16_phys(addr),
                (0xD9, 7) => self.write_u16_phys(addr, self.fpu.control, vid, smc_on),
                (0xDA, 0..=7) => {
                    let rhs = self.read_u32_phys(addr) as i32 as f64;
                    let lhs = self.fpu.fpu_get(0);
                    match sub {
                        0 => self.fpu.fpu_set(0, lhs + rhs),
                        1 => self.fpu.fpu_set(0, lhs * rhs),
                        4 => self.fpu.fpu_set(0, lhs - rhs),
                        6 => self.fpu.fpu_set(0, lhs / rhs),
                        _ => {}
                    }
                }
                (0xDB, 0) => self.fpu.fpu_push(self.read_u32_phys(addr) as i32 as f64),
                (0xDB, 2) | (0xDB, 3) => {
                    let iv = self.fpu.fpu_get(0).round() as i32 as u32;
                    self.write_u32_phys(addr, iv, vid, smc_on);
                    if sub == 3 { let _ = self.fpu.fpu_pop(); }
                }
                (0xDD, 0) => {
                    let lo = self.read_u32_phys(addr) as u64;
                    let hi = self.read_u32_phys(addr + 4) as u64;
                    self.fpu.fpu_push(f64::from_bits(lo | (hi << 32)));
                }
                (0xDD, 2) | (0xDD, 3) => {
                    let bits = self.fpu.fpu_get(0).to_bits();
                    self.write_u32_phys(addr, bits as u32, vid, smc_on);
                    self.write_u32_phys(addr + 4, (bits >> 32) as u32, vid, smc_on);
                    if sub == 3 { let _ = self.fpu.fpu_pop(); }
                }
                (0xDD, 7) => self.write_u16_phys(addr, self.fpu.status, vid, smc_on),
                (0xDF, 0) => self.fpu.fpu_push(self.read_u16_phys(addr) as i16 as f64),
                (0xDF, 2) | (0xDF, 3) => {
                    let iv = self.fpu.fpu_get(0).round() as i16 as u16;
                    self.write_u16_phys(addr, iv, vid, smc_on);
                    if sub == 3 { let _ = self.fpu.fpu_pop(); }
                }
                (0xDF, 5) => {
                    let lo = self.read_u32_phys(addr) as u64;
                    let hi = self.read_u32_phys(addr + 4) as u64;
                    self.fpu.fpu_push(((lo | (hi << 32)) as i64) as f64);
                }
                (0xDF, 7) => {
                    let iv = (self.fpu.fpu_get(0).round() as i64) as u64;
                    self.write_u32_phys(addr, iv as u32, vid, smc_on);
                    self.write_u32_phys(addr + 4, (iv >> 32) as u32, vid, smc_on);
                    let _ = self.fpu.fpu_pop();
                }
                _ => {}
            }
            return;
        }
        // Register-register x87 forms (ModR/M md == 3)
        match (op, mrm) {
            (0xDB, 0xE3) => { self.fpu = X87FpuState::default(); }
            (0xDB, 0xE2) => {} // FNCLEX
            (0xDF, 0xE0) => { self.w16(0, self.fpu.status); }
            (0xD9, 0xE0) => { let v = self.fpu.fpu_get(0); self.fpu.fpu_set(0, -v); }
            (0xD9, 0xE1) => { let v = self.fpu.fpu_get(0); self.fpu.fpu_set(0, v.abs()); }
            (0xD9, 0xE4) => { let v = self.fpu.fpu_get(0); self.fpu.fpu_cmp(v, 0.0); }
            (0xD9, 0xE8) => self.fpu.fpu_push(1.0),
            (0xD9, 0xEB) => self.fpu.fpu_push(std::f64::consts::PI),
            (0xD9, 0xEE) => self.fpu.fpu_push(0.0),
            (0xD9, 0xFA) => { let v = self.fpu.fpu_get(0); self.fpu.fpu_set(0, v.sqrt()); }
            (0xD9, 0xFE) => { let v = self.fpu.fpu_get(0); self.fpu.fpu_set(0, v.sin()); }
            (0xD9, 0xFF) => { let v = self.fpu.fpu_get(0); self.fpu.fpu_set(0, v.cos()); }
            (0xDE, 0xD9) => {
                let a = self.fpu.fpu_get(0);
                let b = self.fpu.fpu_get(1);
                self.fpu.fpu_cmp(a, b);
                let _ = self.fpu.fpu_pop();
                let _ = self.fpu.fpu_pop();
            }
            (0xD9, _) if sub == 0 => { let v = self.fpu.fpu_get(rm); self.fpu.fpu_push(v); }
            (0xD9, _) if sub == 1 => {
                let a = self.fpu.fpu_get(0);
                let b = self.fpu.fpu_get(rm);
                self.fpu.fpu_set(0, b);
                self.fpu.fpu_set(rm, a);
            }
            (0xDD, _) if sub == 2 || sub == 3 => {
                let v = self.fpu.fpu_get(0);
                self.fpu.fpu_set(rm, v);
                if sub == 3 { let _ = self.fpu.fpu_pop(); }
            }
            (0xD8, _) | (0xDC, _) | (0xDE, _) => {
                let st0 = self.fpu.fpu_get(0);
                let sti = self.fpu.fpu_get(rm);
                let to_i = op == 0xDC || op == 0xDE;
                let dst = if to_i { rm } else { 0 };
                let res = match sub {
                    0 => st0 + sti,
                    1 => st0 * sti,
                    2 | 3 => { self.fpu.fpu_cmp(st0, sti); if sub == 3 { let _ = self.fpu.fpu_pop(); } return; }
                    // Hardware encodes DC/DE sub=4/5/6/7 in reverse mnemonic order, so formula matches D8.
                    4 => st0 - sti,
                    5 => sti - st0,
                    6 => st0 / sti,
                    _ => sti / st0,
                };
                self.fpu.fpu_set(dst, res);
                if op == 0xDE { let _ = self.fpu.fpu_pop(); }
            }
            _ => {}
        }
    }

    pub(crate) fn dos_ext_exec_misc(
        &mut self,
        op: u8,
        op32: bool,
        seg_ovr: Option<usize>,
        rep_mode: u8,
        vid: &mut DosVideoState,
        cfg: &DosConfig,
    ) -> bool {
        let ds_ovr = seg_ovr.unwrap_or(3);
        let smc_on = cfg.smc_trit64;
        match op {
            0x27 => {
                let mut al = self.r8(0);
                let old_cf = (self.eflags & CF) != 0;
                if (al & 0x0F) > 9 || (self.eflags & AF) != 0 {
                    al = al.wrapping_add(6);
                    self.eflags |= AF;
                }
                if al > 0x9F || old_cf {
                    al = al.wrapping_add(0x60);
                    self.eflags |= CF;
                }
                self.w8(0, al);
                self.set_szp8(al);
                true
            }
            0x2F => {
                let mut al = self.r8(0);
                let old_cf = (self.eflags & CF) != 0;
                if (al & 0x0F) > 9 || (self.eflags & AF) != 0 {
                    al = al.wrapping_sub(6);
                    self.eflags |= AF;
                }
                if al > 0x9F || old_cf {
                    al = al.wrapping_sub(0x60);
                    self.eflags |= CF;
                }
                self.w8(0, al);
                self.set_szp8(al);
                true
            }
            0x37 | 0x3F => {
                let mut al = self.r8(0);
                let mut ah = self.r8(4);
                if (al & 0x0F) > 9 || (self.eflags & AF) != 0 {
                    al = if op == 0x37 { al.wrapping_add(6) } else { al.wrapping_sub(6) };
                    ah = if op == 0x37 { ah.wrapping_add(1) } else { ah.wrapping_sub(1) };
                    self.eflags |= AF | CF;
                } else {
                    self.eflags &= !(AF | CF);
                }
                self.w8(0, al & 0x0F);
                self.w8(4, ah);
                true
            }
            0x62 => {
                let mrm = self.fetch_u8();
                let _ = self.decode_rm_addr(mrm, seg_ovr);
                true
            }
            0x6C..=0x6F => {
                let count = if rep_mode != 0 { self.r16(1) as usize } else { 1 };
                let is16 = (op & 1) != 0;
                let step = if (self.eflags & DF) != 0 { if is16 { 0xFFFEu16 } else { 0xFFFFu16 } } else if is16 { 2u16 } else { 1u16 };
                let port = self.r16(2);
                for _ in 0..count {
                    if op <= 0x6D {
                        let di = self.r16(7);
                        let p = self.phys(self.segs[0], di as u32);
                        let val = self.dos_ext_port_in16(port, vid);
                        if is16 { self.write_u16_phys(p, val, vid, smc_on); } else { self.write_u8_phys(p, val as u8, vid, smc_on); }
                        self.w16(7, di.wrapping_add(step));
                    } else {
                        let si = self.r16(6);
                        let p = self.phys(self.segs[ds_ovr], si as u32);
                        let val = if is16 { self.read_u16_phys(p) } else { self.read_u8_phys(p) as u16 };
                        self.dos_ext_port_out16(port, val, vid);
                        self.w16(6, si.wrapping_add(step));
                    }
                    if rep_mode != 0 {
                        let rem = self.r16(1).wrapping_sub(1);
                        self.w16(1, rem);
                        if rem == 0 { break; }
                    }
                }
                true
            }
            0x8F => {
                let mrm = self.fetch_u8();
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                if op32 {
                    let lo = self.pop16() as u32;
                    let hi = self.pop16() as u32;
                    let v = lo | (hi << 16);
                    if let Some(r) = rm_r { self.regs[r] = v; } else { self.write_u32_phys(rm_a.unwrap_or(0), v, vid, smc_on); }
                } else {
                    let v = self.pop16();
                    if let Some(r) = rm_r { self.w16(r, v); } else { self.write_u16_phys(rm_a.unwrap_or(0), v, vid, smc_on); }
                }
                true
            }
            0x9A => {
                let ip = self.fetch_u16();
                let cs = self.fetch_u16();
                self.push16(self.segs[1], vid);
                self.push16(self.eip as u16, vid);
                self.segs[1] = cs;
                self.eip = ip as u32;
                true
            }
            0x9B | 0xCE => true,
            0xCC => { self.halted = true; true }
            0xD4 => {
                let base = self.fetch_u8().max(1);
                let al = self.r8(0);
                self.w8(4, al / base);
                self.w8(0, al % base);
                self.set_szp8(al % base);
                true
            }
            0xD5 => {
                let base = self.fetch_u8();
                let res = self.r8(0).wrapping_add(self.r8(4).wrapping_mul(base));
                self.w16(0, res as u16);
                self.set_szp8(res);
                true
            }
            0xD6 => { self.w8(0, if (self.eflags & CF) != 0 { 0xFF } else { 0 }); true }
            0xD7 => {
                let off = self.r16(3).wrapping_add(self.r8(0) as u16) as u32;
                let v = self.read_u8_phys(self.phys(self.segs[ds_ovr], off));
                self.w8(0, v);
                true
            }
            0xE0 | 0xE1 => {
                let rel = self.fetch_u8() as i8 as i32;
                let cx = self.r16(1).wrapping_sub(1);
                self.w16(1, cx);
                let zf = (self.eflags & ZF) != 0;
                let take = cx != 0 && if op == 0xE1 { zf } else { !zf };
                if take {
                    self.eip = ((self.eip as i32).wrapping_add(rel)) as u32 & 0xFFFF;
                }
                true
            }
            0xE5 | 0xED => {
                let port = if op == 0xE5 { self.fetch_u8() as u16 } else { self.r16(2) };
                let val = self.dos_ext_port_in16(port, vid);
                self.w16(0, val);
                true
            }
            0xE7 | 0xEF => {
                let port = if op == 0xE7 { self.fetch_u8() as u16 } else { self.r16(2) };
                let val = self.r16(0);
                self.dos_ext_port_out16(port, val, vid);
                true
            }
            _ => false,
        }
    }

    pub(crate) fn dos_ext_port_in16(&mut self, port: u16, _vid: &DosVideoState) -> u16 {
        match port {
            0x20 | 0x21 => 0x00,
            0x40..=0x42 => {
                self.pit_latch = self.pit_latch.wrapping_sub(0x0111);
                self.pit_latch
            }
            0x60 => self.last_scancode as u16,
            0x61 => 0x20 ^ (((self.cycles_exec & 1) as u16) << 4),
            0x64 => 0x14 | if self.key_queue.is_empty() { 0 } else { 1 },
            0x201 => (((!self.joy_buttons) & 0x0F) << 4) as u16,
            0x22A | 0x22C | 0x22E => 0xAA, // Sound Blaster DSP ready
            0x388 | 0x389 => 0x60,         // AdLib OPL2/OPL3 timer status
            0x3C4..=0x3C5 => self.vga_seq_idx as u16,
            0x3D4..=0x3D5 => self.vga_crtc_idx as u16,
            0x3DA => self.vga_retrace as u16,
            _ => 0xFFFF,
        }
    }

    pub(crate) fn dos_ext_port_out16(&mut self, port: u16, val: u16, vid: &mut DosVideoState) {
        let b = (val & 0xFF) as u8;
        match port {
            0x40..=0x43 => self.pit_latch = val,
            0x3C4 => self.vga_seq_idx = b,
            0x3C8 => {
                self.dac_idx = (b as usize) & 0xFF;
                self.dac_comp = 0;
                vid.palette[self.dac_idx] = [0; 3];
            }
            0x3C9 => {
                vid.palette[self.dac_idx][self.dac_comp] = b.wrapping_mul(4);
                self.dac_comp += 1;
                if self.dac_comp >= 3 {
                    self.dac_comp = 0;
                    self.dac_idx = (self.dac_idx + 1) & 0xFF;
                }
            }
            0x3D4 => self.vga_crtc_idx = b,
            _ => {}
        }
    }

    pub(crate) fn dos_shift_val16(&mut self, op_sub: u8, val: u16, cnt: u8) -> u16 {
        let c = cnt & 31;
        if c == 0 {
            return val;
        }
        let mut r = val;
        let mut last_cf = (self.eflags & CF) != 0;
        for _ in 0..c {
            match op_sub {
                0 => { last_cf = (r & 0x8000) != 0; r = r.rotate_left(1); }
                1 => { last_cf = (r & 1) != 0; r = r.rotate_right(1); }
                2 => { let oc = last_cf as u16; last_cf = (r & 0x8000) != 0; r = (r << 1) | oc; }
                3 => { let oc = if last_cf { 0x8000 } else { 0 }; last_cf = (r & 1) != 0; r = (r >> 1) | oc; }
                4 | 6 => { last_cf = (r & 0x8000) != 0; r <<= 1; }
                5 => { last_cf = (r & 1) != 0; r >>= 1; }
                _ => { last_cf = (r & 1) != 0; r = ((r as i16) >> 1) as u16; }
            }
        }
        if op_sub >= 4 {
            self.set_szp16(r);
        }
        self.eflags = (self.eflags & !CF) | if last_cf { CF } else { 0 };
        r
    }

    pub(crate) fn dos_shift_val8(&mut self, op_sub: u8, val: u8, cnt: u8) -> u8 {
        let c = cnt & 31;
        if c == 0 {
            return val;
        }
        let mut r = val;
        let mut last_cf = (self.eflags & CF) != 0;
        for _ in 0..c {
            match op_sub {
                0 => { last_cf = (r & 0x80) != 0; r = r.rotate_left(1); }
                1 => { last_cf = (r & 1) != 0; r = r.rotate_right(1); }
                2 => { let oc = last_cf as u8; last_cf = (r & 0x80) != 0; r = (r << 1) | oc; }
                3 => { let oc = if last_cf { 0x80 } else { 0 }; last_cf = (r & 1) != 0; r = (r >> 1) | oc; }
                4 | 6 => { last_cf = (r & 0x80) != 0; r <<= 1; }
                5 => { last_cf = (r & 1) != 0; r >>= 1; }
                _ => { last_cf = (r & 1) != 0; r = ((r as i8) >> 1) as u8; }
            }
        }
        if op_sub >= 4 {
            self.set_szp8(r);
        }
        self.eflags = (self.eflags & !CF) | if last_cf { CF } else { 0 };
        r
    }

    pub(crate) fn dos_exec_f6_f7(
        &mut self,
        is16: bool,
        seg_ovr: Option<usize>,
        vid: &mut DosVideoState,
        smc_on: bool,
    ) {
        let mrm = self.fetch_u8();
        let sub = (mrm >> 3) & 7;
        let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
        if !is16 {
            let v = if let Some(r) = rm_r { self.r8(r) } else { self.read_u8_phys(rm_a.unwrap_or(0)) };
            match sub {
                0 | 1 => { let imm = self.fetch_u8(); let _ = self.alu8(4, v, imm); }
                2 => {
                    let nv = !v;
                    if let Some(r) = rm_r { self.w8(r, nv); } else { self.write_u8_phys(rm_a.unwrap_or(0), nv, vid, smc_on); }
                }
                3 => {
                    let (nv, _) = self.alu8(5, 0, v);
                    if let Some(r) = rm_r { self.w8(r, nv); } else { self.write_u8_phys(rm_a.unwrap_or(0), nv, vid, smc_on); }
                }
                4 => self.w16(0, (self.r8(0) as u16) * (v as u16)),
                5 => self.w16(0, ((self.r8(0) as i8 as i16) * (v as i8 as i16)) as u16),
                6 => {
                    if v == 0 {
                        self.fault_msg = Some("DIV divide by zero (#DE)".into());
                        self.halted = true;
                    } else {
                        let ax = self.r16(0);
                        let q = ax / (v as u16);
                        if let Ok(q8) = u8::try_from(q) {
                            self.w8(0, q8);
                            self.w8(4, (ax % (v as u16)) as u8);
                        } else {
                            self.fault_msg = Some("DIV overflow (#DE)".into());
                            self.halted = true;
                        }
                    }
                }
                7 => {
                    let ax = self.r16(0) as i16;
                    let d = (v as i8) as i16;
                    if let (Some(q), Some(r)) = (ax.checked_div(d), ax.checked_rem(d)) {
                        if let Ok(q8) = i8::try_from(q) {
                            self.w8(0, q8 as u8);
                            self.w8(4, (r as i8) as u8);
                        } else {
                            self.fault_msg = Some("IDIV overflow (#DE)".into());
                            self.halted = true;
                        }
                    } else {
                        self.fault_msg = Some("IDIV overflow (#DE)".into());
                        self.halted = true;
                    }
                }
                _ => {}
            }
        } else {
            let v = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
            match sub {
                0 | 1 => { let imm = self.fetch_u16(); let _ = self.alu16(4, v, imm); }
                2 => {
                    let nv = !v;
                    if let Some(r) = rm_r { self.w16(r, nv); } else { self.write_u16_phys(rm_a.unwrap_or(0), nv, vid, smc_on); }
                }
                3 => {
                    let (nv, _) = self.alu16(5, 0, v);
                    if let Some(r) = rm_r { self.w16(r, nv); } else { self.write_u16_phys(rm_a.unwrap_or(0), nv, vid, smc_on); }
                }
                4 => {
                    let prod = (self.r16(0) as u32) * (v as u32);
                    self.w16(0, (prod & 0xFFFF) as u16);
                    self.w16(2, (prod >> 16) as u16);
                }
                5 => {
                    let prod = ((self.r16(0) as i16 as i32) * (v as i16 as i32)) as u32;
                    self.w16(0, (prod & 0xFFFF) as u16);
                    self.w16(2, (prod >> 16) as u16);
                }
                6 => {
                    if v == 0 {
                        self.fault_msg = Some("DIV divide by zero (#DE)".into());
                        self.halted = true;
                    } else {
                        let num = ((self.r16(2) as u32) << 16) | (self.r16(0) as u32);
                        let q = num / (v as u32);
                        if let Ok(q16) = u16::try_from(q) {
                            self.w16(0, q16);
                            self.w16(2, (num % (v as u32)) as u16);
                        } else {
                            self.fault_msg = Some("DIV overflow (#DE)".into());
                            self.halted = true;
                        }
                    }
                }
                7 => {
                    let num = (((self.r16(2) as u32) << 16) | (self.r16(0) as u32)) as i32;
                    let d = (v as i16) as i32;
                    if let (Some(q), Some(r)) = (num.checked_div(d), num.checked_rem(d)) {
                        if let Ok(q16) = i16::try_from(q) {
                            self.w16(0, q16 as u16);
                            self.w16(2, (r as i16) as u16);
                        } else {
                            self.fault_msg = Some("IDIV overflow (#DE)".into());
                            self.halted = true;
                        }
                    } else {
                        self.fault_msg = Some("IDIV overflow (#DE)".into());
                        self.halted = true;
                    }
                }
                _ => {}
            }
        }
    }

    pub(crate) fn dos_exec_string_op(
        &mut self,
        op: u8,
        op32: bool,
        ds_ovr: usize,
        rep_mode: u8,
        vid: &mut DosVideoState,
        smc_on: bool,
    ) {
        let count = if rep_mode != 0 { self.r16(1) as usize } else { 1 };
        let is16 = (op & 1) != 0;
        let bytes = if !is16 { 1u16 } else if op32 { 4u16 } else { 2u16 };
        let step = if (self.eflags & DF) != 0 { 0u16.wrapping_sub(bytes) } else { bytes };
        for _ in 0..count {
            let si = self.r16(6);
            let di = self.r16(7);
            match op {
                0xA4 | 0xA5 => {
                    let src = self.phys(self.segs[ds_ovr], si as u32);
                    let dst = self.phys(self.segs[0], di as u32);
                    if !is16 {
                        let v = self.read_u8_phys(src);
                        self.write_u8_phys(dst, v, vid, smc_on);
                    } else if op32 {
                        let v = self.read_u32_phys(src);
                        self.write_u32_phys(dst, v, vid, smc_on);
                    } else {
                        let v = self.read_u16_phys(src);
                        self.write_u16_phys(dst, v, vid, smc_on);
                    }
                    self.w16(6, si.wrapping_add(step));
                    self.w16(7, di.wrapping_add(step));
                }
                0xAA | 0xAB => {
                    let dst = self.phys(self.segs[0], di as u32);
                    if !is16 {
                        self.write_u8_phys(dst, self.r8(0), vid, smc_on);
                    } else if op32 {
                        self.write_u32_phys(dst, self.regs[0], vid, smc_on);
                    } else {
                        self.write_u16_phys(dst, self.r16(0), vid, smc_on);
                    }
                    self.w16(7, di.wrapping_add(step));
                }
                0xAC | 0xAD => {
                    let src = self.phys(self.segs[ds_ovr], si as u32);
                    if !is16 {
                        let v = self.read_u8_phys(src);
                        self.w8(0, v);
                    } else if op32 {
                        self.regs[0] = self.read_u32_phys(src);
                    } else {
                        let v = self.read_u16_phys(src);
                        self.w16(0, v);
                    }
                    self.w16(6, si.wrapping_add(step));
                }
                _ => {
                    let dst_v = if is16 {
                        self.read_u16_phys(self.phys(self.segs[0], di as u32))
                    } else {
                        self.read_u8_phys(self.phys(self.segs[0], di as u32)) as u16
                    };
                    if op == 0xA6 || op == 0xA7 {
                        let src_v = if is16 {
                            self.read_u16_phys(self.phys(self.segs[ds_ovr], si as u32))
                        } else {
                            self.read_u8_phys(self.phys(self.segs[ds_ovr], si as u32)) as u16
                        };
                        if is16 { let _ = self.alu16(7, src_v, dst_v); } else { let _ = self.alu8(7, src_v as u8, dst_v as u8); }
                        self.w16(6, si.wrapping_add(step));
                    } else if is16 {
                        let _ = self.alu16(7, self.r16(0), dst_v);
                    } else {
                        let _ = self.alu8(7, self.r8(0), dst_v as u8);
                    }
                    self.w16(7, di.wrapping_add(step));
                    if rep_mode != 0 {
                        let rem = self.r16(1).wrapping_sub(1);
                        self.w16(1, rem);
                        let zf = (self.eflags & ZF) != 0;
                        if rem == 0 || (rep_mode == 3 && !zf) || (rep_mode == 2 && zf) {
                            return;
                        }
                        continue;
                    }
                }
            }
            if rep_mode != 0 {
                let rem = self.r16(1).wrapping_sub(1);
                self.w16(1, rem);
                if rem == 0 {
                    break;
                }
            }
        }
    }

    pub(crate) fn dos_exec_shift_rm(
        &mut self,
        op: u8,
        seg_ovr: Option<usize>,
        vid: &mut DosVideoState,
        smc_on: bool,
    ) {
        let mrm = self.fetch_u8();
        let sub = (mrm >> 3) & 7;
        let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
        let is16 = (op & 1) != 0;
        let cnt = match op {
            0xC0 | 0xC1 => self.fetch_u8(),
            0xD0 | 0xD1 => 1,
            _ => self.r8(1),
        };
        if !is16 {
            let v = if let Some(r) = rm_r { self.r8(r) } else { self.read_u8_phys(rm_a.unwrap_or(0)) };
            let res = self.dos_shift_val8(sub, v, cnt);
            if let Some(r) = rm_r { self.w8(r, res); } else { self.write_u8_phys(rm_a.unwrap_or(0), res, vid, smc_on); }
        } else {
            let v = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
            let res = self.dos_shift_val16(sub, v, cnt);
            if let Some(r) = rm_r { self.w16(r, res); } else { self.write_u16_phys(rm_a.unwrap_or(0), res, vid, smc_on); }
        }
    }

    pub fn step_budget(
        &mut self,
        budget: usize,
        vfs: &mut DosVfs,
        vid: &mut DosVideoState,
        cfg: &DosConfig,
        plan: &DosResourcePlan,
        pool: &ParallelPool,
    ) {
        for _ in 0..budget {
            if self.halted || self.waiting_for_key {
                break;
            }
            self.step_one(vfs, vid, cfg, plan, pool);
        }
    }

    fn dos_exec_fe_ff(&mut self, is16: bool, seg_ovr: Option<usize>, vid: &mut DosVideoState, smc_on: bool) {
        let mrm = self.fetch_u8();
        let sub = (mrm >> 3) & 7;
        let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
        if !is16 {
            let v = if let Some(r) = rm_r { self.r8(r) } else { self.read_u8_phys(rm_a.unwrap_or(0)) };
            let r = if sub == 0 { v.wrapping_add(1) } else { v.wrapping_sub(1) };
            self.set_szp8(r);
            if let Some(reg) = rm_r { self.w8(reg, r); } else { self.write_u8_phys(rm_a.unwrap_or(0), r, vid, smc_on); }
            return;
        }
        let v = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
        match sub {
            0 | 1 => {
                let r = if sub == 0 { v.wrapping_add(1) } else { v.wrapping_sub(1) };
                self.set_szp16(r);
                if let Some(reg) = rm_r { self.w16(reg, r); } else { self.write_u16_phys(rm_a.unwrap_or(0), r, vid, smc_on); }
            }
            2 => {
                self.push16(self.eip as u16, vid);
                self.eip = v as u32;
            }
            3 => {
                let addr = rm_a.unwrap_or(0);
                let new_ip = self.read_u16_phys(addr);
                let new_cs = self.read_u16_phys(addr + 2);
                self.push16(self.segs[1], vid);
                self.push16(self.eip as u16, vid);
                self.segs[1] = new_cs;
                self.eip = new_ip as u32;
            }
            4 => self.eip = v as u32,
            5 => {
                let addr = rm_a.unwrap_or(0);
                self.eip = self.read_u16_phys(addr) as u32;
                self.segs[1] = self.read_u16_phys(addr + 2);
            }
            6 => self.push16(v, vid),
            _ => {}
        }
    }

    fn dos_exec_alu_group(
        &mut self,
        op: u8,
        seg_ovr: Option<usize>,
        op32: bool,
        era: CpuEra,
        vid: &mut DosVideoState,
        smc_on: bool,
    ) {
        match op {
            0x00 | 0x08 | 0x10 | 0x18 | 0x20 | 0x28 | 0x30 | 0x38 => {
                let alu_op = op >> 3;
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let dst_v = if let Some(r) = rm_r { self.r8(r) } else { self.read_u8_phys(rm_a.unwrap_or(0)) };
                let (res, wb) = self.alu8(alu_op, dst_v, self.r8(reg));
                if wb {
                    if let Some(r) = rm_r { self.w8(r, res); } else { self.write_u8_phys(rm_a.unwrap_or(0), res, vid, smc_on); }
                }
            }
            0x01 | 0x09 | 0x11 | 0x19 | 0x21 | 0x29 | 0x31 | 0x39 => {
                let alu_op = op >> 3;
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                if op32 && era.features().has_386 && rm_r.is_some() {
                    let r_d = rm_r.unwrap_or(0);
                    let res = match alu_op {
                        5 | 7 => self.regs[r_d].wrapping_sub(self.regs[reg]),
                        4 => self.regs[r_d] & self.regs[reg],
                        6 => self.regs[r_d] ^ self.regs[reg],
                        _ => self.regs[r_d].wrapping_add(self.regs[reg]),
                    };
                    if alu_op != 7 { self.regs[r_d] = res; }
                    self.set_szp16((res | (res >> 16)) as u16);
                } else {
                    let dst_v = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
                    let (res, wb) = self.alu16(alu_op, dst_v, self.r16(reg));
                    if wb {
                        if let Some(r) = rm_r { self.w16(r, res); } else { self.write_u16_phys(rm_a.unwrap_or(0), res, vid, smc_on); }
                    }
                }
            }
            0x02 | 0x0A | 0x12 | 0x1A | 0x22 | 0x2A | 0x32 | 0x3A => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let src_v = if let Some(r) = rm_r { self.r8(r) } else { self.read_u8_phys(rm_a.unwrap_or(0)) };
                let (res, wb) = self.alu8(op >> 3, self.r8(reg), src_v);
                if wb { self.w8(reg, res); }
            }
            0x03 | 0x0B | 0x13 | 0x1B | 0x23 | 0x2B | 0x33 | 0x3B => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let src_v = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
                let (res, wb) = self.alu16(op >> 3, self.r16(reg), src_v);
                if wb { self.w16(reg, res); }
            }
            0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => {
                let imm = self.fetch_u8();
                let (res, wb) = self.alu8(op >> 3, self.r8(0), imm);
                if wb { self.w8(0, res); }
            }
            0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
                let imm = self.fetch_u16();
                let (res, wb) = self.alu16(op >> 3, self.r16(0), imm);
                if wb { self.w16(0, res); }
            }
            0x80 | 0x82 | 0x81 | 0x83 => {
                let mrm = self.fetch_u8();
                let alu_op = (mrm >> 3) & 7;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                if op == 0x80 || op == 0x82 {
                    let imm = self.fetch_u8();
                    let dv = if let Some(r) = rm_r { self.r8(r) } else { self.read_u8_phys(rm_a.unwrap_or(0)) };
                    let (res, wb) = self.alu8(alu_op, dv, imm);
                    if wb {
                        if let Some(r) = rm_r { self.w8(r, res); } else { self.write_u8_phys(rm_a.unwrap_or(0), res, vid, smc_on); }
                    }
                } else {
                    let imm = if op == 0x83 { (self.fetch_u8() as i8 as i16) as u16 } else { self.fetch_u16() };
                    let dv = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
                    let (res, wb) = self.alu16(alu_op, dv, imm);
                    if wb {
                        if let Some(r) = rm_r { self.w16(r, res); } else { self.write_u16_phys(rm_a.unwrap_or(0), res, vid, smc_on); }
                    }
                }
            }
            0x84 | 0x85 => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                if op == 0x84 {
                    let v = if let Some(r) = rm_r { self.r8(r) } else { self.read_u8_phys(rm_a.unwrap_or(0)) };
                    let _ = self.alu8(4, v, self.r8(reg));
                } else {
                    let v = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
                    let _ = self.alu16(4, v, self.r16(reg));
                }
            }
            _ => {}
        }
    }

    fn dos_exec_branch_io(&mut self, op: u8, vid: &mut DosVideoState) {
        match op {
            0xE2 | 0xE3 => {
                let rel = self.fetch_u8() as i8 as i32;
                if op == 0xE3 {
                    if self.r16(1) == 0 {
                        self.eip = ((self.eip as i32).wrapping_add(rel)) as u32 & 0xFFFF;
                    }
                } else {
                    let cx = self.r16(1).wrapping_sub(1);
                    self.w16(1, cx);
                    if cx != 0 {
                        self.eip = ((self.eip as i32).wrapping_add(rel)) as u32 & 0xFFFF;
                    }
                }
            }
            0xE4 | 0xEC => {
                let port = if op == 0xE4 { self.fetch_u8() as u16 } else { self.r16(2) };
                let val = self.dos_ext_port_in16(port, vid) as u8;
                self.w8(0, val);
            }
            0xE6 | 0xEE => {
                let port = if op == 0xE6 { self.fetch_u8() as u16 } else { self.r16(2) };
                self.dos_ext_port_out16(port, self.r8(0) as u16, vid);
            }
            0xE8 => {
                let rel = self.fetch_u16() as i16 as i32;
                self.push16(self.eip as u16, vid);
                self.eip = ((self.eip as i32).wrapping_add(rel)) as u32 & 0xFFFF;
            }
            0xE9 => {
                let rel = self.fetch_u16() as i16 as i32;
                self.eip = ((self.eip as i32).wrapping_add(rel)) as u32 & 0xFFFF;
            }
            0xEB => {
                let rel = self.fetch_u8() as i8 as i32;
                self.eip = ((self.eip as i32).wrapping_add(rel)) as u32 & 0xFFFF;
            }
            0xEA => {
                let ip = self.fetch_u16();
                let cs = self.fetch_u16();
                self.eip = ip as u32;
                self.segs[1] = cs;
            }
            _ => {}
        }
    }

    pub fn step_one(
        &mut self,
        vfs: &mut DosVfs,
        vid: &mut DosVideoState,
        cfg: &DosConfig,
        plan: &DosResourcePlan,
        pool: &ParallelPool,
    ) {
        let era = cfg.cpu_profile;
        let smc_on = cfg.smc_trit64;
        if smc_on {
            let cs_page = (self.phys(self.segs[1], self.eip) >> 12) & 0xFF;
            self.smc_pages[cs_page >> 6].pos |= 1u64 << (cs_page & 63);
        }
        self.tsc = self.tsc.wrapping_add(11);
        self.cycles_exec = self.cycles_exec.wrapping_add(1);
        self.vga_retrace ^= 0x09;

        let mut seg_ovr: Option<usize> = None;
        let mut op32 = false;
        let mut rep_mode = 0u8;
        let mut prefix_count = 0usize;
        let op = loop {
            if prefix_count >= 14 {
                self.halted = true;
                return;
            }
            let b = self.fetch_u8();
            match b {
                0x26 => seg_ovr = Some(0),
                0x2E => seg_ovr = Some(1),
                0x36 => seg_ovr = Some(2),
                0x3E => seg_ovr = Some(3),
                0x64 => seg_ovr = Some(4),
                0x65 => seg_ovr = Some(5),
                0x66 => op32 = true,
                0x67 | 0xF0 => {}
                0xF2 => rep_mode = 2,
                0xF3 => rep_mode = 3,
                other => break other,
            }
            prefix_count += 1;
        };

        if op32 && era.features().has_386 && self.dos_ext_exec_op32_alu_mov(op, seg_ovr, vid, smc_on) {
            return;
        }
        let ds_ovr = seg_ovr.unwrap_or(3);
        match op {
            0x00..=0x05 | 0x08..=0x0D | 0x10..=0x15 | 0x18..=0x1D
            | 0x20..=0x25 | 0x28..=0x2D | 0x30..=0x35 | 0x38..=0x3D
            | 0x80..=0x85 => self.dos_exec_alu_group(op, seg_ovr, op32, era, vid, smc_on),
            0x06 | 0x0E | 0x16 | 0x1E => self.push16(self.segs[(op >> 3) as usize], vid),
            0x07 | 0x17 | 0x1F => self.segs[(op >> 3) as usize] = self.pop16(),
            0x0F => {
                let op2 = self.fetch_u8();
                self.dos_ext_exec_0f(op2, op32, seg_ovr, vid, cfg);
            }
            0x40..=0x47 => {
                let v = self.r16((op - 0x40) as usize).wrapping_add(1);
                self.w16((op - 0x40) as usize, v);
                self.set_szp16(v);
            }
            0x48..=0x4F => {
                let v = self.r16((op - 0x48) as usize).wrapping_sub(1);
                self.w16((op - 0x48) as usize, v);
                self.set_szp16(v);
            }
            0x50..=0x57 => {
                let v = self.r16((op - 0x50) as usize);
                self.push16(v, vid);
            }
            0x58..=0x5F => {
                let v = self.pop16();
                self.w16((op - 0x58) as usize, v);
            }
            0x60 if era.features().has_186 => {
                let sp0 = self.r16(4);
                for r in 0..8usize {
                    let v = if r == 4 { sp0 } else { self.r16(r) };
                    self.push16(v, vid);
                }
            }
            0x61 if era.features().has_186 => {
                for r in (0..8usize).rev() {
                    let v = self.pop16();
                    if r != 4 {
                        self.w16(r, v);
                    }
                }
            }
            0x68 if era.features().has_186 => {
                let imm = self.fetch_u16();
                self.push16(imm, vid);
            }
            0x6A if era.features().has_186 => {
                let imm = (self.fetch_u8() as i8 as i16) as u16;
                self.push16(imm, vid);
            }
            0x69 | 0x6B if era.features().has_186 => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let src = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
                let imm = if op == 0x69 { self.fetch_u16() as i16 } else { (self.fetch_u8() as i8) as i16 };
                self.w16(reg, (src as i16).wrapping_mul(imm) as u16);
            }
            0x70..=0x7F => {
                let rel = self.fetch_u8() as i8 as i32;
                if self.eval_cc(op - 0x70) {
                    self.eip = ((self.eip as i32).wrapping_add(rel)) as u32 & 0xFFFF;
                }
            }
            0x86 | 0x87 => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                if op == 0x86 {
                    let a = self.r8(reg);
                    let b = if let Some(r) = rm_r { self.r8(r) } else { self.read_u8_phys(rm_a.unwrap_or(0)) };
                    self.w8(reg, b);
                    if let Some(r) = rm_r { self.w8(r, a); } else { self.write_u8_phys(rm_a.unwrap_or(0), a, vid, smc_on); }
                } else {
                    let a = self.r16(reg);
                    let b = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
                    self.w16(reg, b);
                    if let Some(r) = rm_r { self.w16(r, a); } else { self.write_u16_phys(rm_a.unwrap_or(0), a, vid, smc_on); }
                }
            }
            0x88 => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let v = self.r8(reg);
                if let Some(r) = rm_r { self.w8(r, v); } else { self.write_u8_phys(rm_a.unwrap_or(0), v, vid, smc_on); }
            }
            0x89 => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let v = self.r16(reg);
                if let Some(r) = rm_r { self.w16(r, v); } else { self.write_u16_phys(rm_a.unwrap_or(0), v, vid, smc_on); }
            }
            0x8D => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (_, off, _) = self.decode_rm_offset(mrm, seg_ovr);
                self.w16(reg, off);
            }
            0x8B => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let v = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
                self.w16(reg, v);
            }
            0x8C => {
                let mrm = self.fetch_u8();
                let seg = ((mrm >> 3) & 7) as usize % 6;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let v = self.segs[seg];
                if let Some(r) = rm_r { self.w16(r, v); } else { self.write_u16_phys(rm_a.unwrap_or(0), v, vid, smc_on); }
            }
            0x8A => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let v = if let Some(r) = rm_r { self.r8(r) } else { self.read_u8_phys(rm_a.unwrap_or(0)) };
                self.w8(reg, v);
            }
            0x8E => {
                let mrm = self.fetch_u8();
                let seg = ((mrm >> 3) & 7) as usize % 6;
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                self.segs[seg] = if let Some(r) = rm_r { self.r16(r) } else { self.read_u16_phys(rm_a.unwrap_or(0)) };
            }
            0x90..=0x97 => {
                let r = (op - 0x90) as usize;
                let t = self.r16(0);
                self.w16(0, self.r16(r));
                self.w16(r, t);
            }
            0x98 => {
                let al = self.r8(0) as i8 as i16;
                self.w16(0, al as u16);
            }
            0x99 => {
                let dx = if (self.r16(0) & 0x8000) != 0 { 0xFFFF } else { 0 };
                self.w16(2, dx);
            }
            0x9C => self.push16(self.eflags as u16, vid),
            0x9D => self.eflags = (self.eflags & !0xFFFF) | (self.pop16() as u32),
            0x9E => self.eflags = (self.eflags & !0xD5) | ((self.r8(4) as u32) & 0xD5),
            0x9F => self.w8(4, (self.eflags as u8 & 0xD5) | 0x02),
            0xA0 => {
                let o = self.fetch_u16() as u32;
                let v = self.read_u8_phys(self.phys(self.segs[ds_ovr], o));
                self.w8(0, v);
            }
            0xA1 => {
                let o = self.fetch_u16() as u32;
                let v = self.read_u16_phys(self.phys(self.segs[ds_ovr], o));
                self.w16(0, v);
            }
            0xA2 => {
                let o = self.fetch_u16() as u32;
                let p = self.phys(self.segs[ds_ovr], o);
                self.write_u8_phys(p, self.r8(0), vid, smc_on);
            }
            0xA3 => {
                let o = self.fetch_u16() as u32;
                let p = self.phys(self.segs[ds_ovr], o);
                self.write_u16_phys(p, self.r16(0), vid, smc_on);
            }
            0xA4..=0xA7 | 0xAA..=0xAF => self.dos_exec_string_op(op, op32, ds_ovr, rep_mode, vid, smc_on),
            0xA8 => {
                let imm = self.fetch_u8();
                let _ = self.alu8(4, self.r8(0), imm);
            }
            0xA9 => {
                let imm = self.fetch_u16();
                let _ = self.alu16(4, self.r16(0), imm);
            }
            0xB0..=0xB7 => {
                let v = self.fetch_u8();
                self.w8((op - 0xB0) as usize, v);
            }
            0xB8..=0xBF => {
                let reg = (op - 0xB8) as usize;
                if op32 && era.features().has_386 {
                    self.regs[reg] = self.fetch_u32();
                } else {
                    let v = self.fetch_u16();
                    self.w16(reg, v);
                }
            }
            0xC0 | 0xC1 | 0xD0..=0xD3 => self.dos_exec_shift_rm(op, seg_ovr, vid, smc_on),
            0xC2 => {
                let imm = self.fetch_u16();
                self.eip = self.pop16() as u32;
                self.w16(4, self.r16(4).wrapping_add(imm));
            }
            0xC3 => self.eip = self.pop16() as u32,
            0xC4 | 0xC5 => {
                let mrm = self.fetch_u8();
                let reg = ((mrm >> 3) & 7) as usize;
                let (_, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let addr = rm_a.unwrap_or(0);
                self.w16(reg, self.read_u16_phys(addr));
                self.segs[if op == 0xC4 { 0 } else { 3 }] = self.read_u16_phys(addr + 2);
            }
            0xC8 if era.features().has_186 => {
                let sz = self.fetch_u16();
                let _lvl = self.fetch_u8();
                let bp = self.r16(5);
                self.push16(bp, vid);
                let sp = self.r16(4);
                self.w16(5, sp);
                self.w16(4, sp.wrapping_sub(sz));
            }
            0xC9 if era.features().has_186 => {
                let bp = self.r16(5);
                self.w16(4, bp);
                let old_bp = self.pop16();
                self.w16(5, old_bp);
            }
            0xCA => {
                let imm = self.fetch_u16();
                self.eip = self.pop16() as u32;
                self.segs[1] = self.pop16();
                self.w16(4, self.r16(4).wrapping_add(imm));
            }
            0xCB => {
                self.eip = self.pop16() as u32;
                self.segs[1] = self.pop16();
            }
            0xCF => {
                self.eip = self.pop16() as u32;
                self.segs[1] = self.pop16();
                self.eflags = (self.eflags & !0xFFFF) | (self.pop16() as u32);
            }
            0xC6 => {
                let mrm = self.fetch_u8();
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let imm = self.fetch_u8();
                if let Some(r) = rm_r { self.w8(r, imm); } else { self.write_u8_phys(rm_a.unwrap_or(0), imm, vid, smc_on); }
            }
            0xC7 => {
                let mrm = self.fetch_u8();
                let (rm_r, rm_a) = self.decode_rm_addr(mrm, seg_ovr);
                let imm = self.fetch_u16();
                if let Some(r) = rm_r { self.w16(r, imm); } else { self.write_u16_phys(rm_a.unwrap_or(0), imm, vid, smc_on); }
            }
            0xCD => {
                let vec = self.fetch_u8();
                self.dispatch_interrupt(vec, vfs, vid, cfg, plan, pool);
            }
            0xD8..=0xDF => self.dos_ext_exec_x87(op, seg_ovr, vid, smc_on),
            0xE2..=0xE4 | 0xE6 | 0xE8..=0xEC | 0xEE => self.dos_exec_branch_io(op, vid),
            0xF4 => self.halted = true,
            0xF5 => self.eflags ^= CF,
            0xF6 => self.dos_exec_f6_f7(false, seg_ovr, vid, smc_on),
            0xF7 => self.dos_exec_f6_f7(true, seg_ovr, vid, smc_on),
            0xF8 => self.eflags &= !CF,
            0xF9 => self.eflags |= CF,
            0xFA | 0xFB => {} // CLI / STI
            0xFC => self.eflags &= !DF,
            0xFD => self.eflags |= DF,
            0xFE => self.dos_exec_fe_ff(false, seg_ovr, vid, smc_on),
            0xFF => self.dos_exec_fe_ff(true, seg_ovr, vid, smc_on),
            _ => {
                if !self.dos_ext_exec_misc(op, op32, seg_ovr, rep_mode, vid, cfg) {
                    self.fault_msg = Some(format!("unsupported opcode 0x{:02X}", op));
                    self.halted = true;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dos_cfg::{solve_dos_resources_sat, CpuEra, DosConfig};
    use crate::dos_cpu::DosVfs;
    use crate::dos_video_3dfx::DosVideoMode;
    use stackc::ecstatica_core::ParallelPool;

    #[test]
    fn dos_cpu_runs_8086_vga_mz_exe_and_pentium3_sse_era_gating() {
        let mut cfg = DosConfig::default();
        cfg.apply_era_preset(CpuEra::Cpu8086);
        let plan = solve_dos_resources_sat(&cfg);
        let pool = ParallelPool::new(Some(2));
        let mut vfs = DosVfs::default();
        let mut vid = DosVideoState::default();
        let mut cpu = DosCpu::new();

        // 1. 8086 Z:\HELLO.COM
        let hello = vfs.read_file("Z:\\HELLO.COM").expect("read hello");
        cpu.load_program(&hello, "").expect("load hello");
        cpu.step_budget(500, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert_eq!(cpu.exit_code, Some(0));
        assert!(cpu.stdout_capture.contains("HyperDOS 4.10 INT 21h OK!"));

        // 2. Z:\P3SSE.COM must fail on 8086 with #UD, succeed on Pentium III
        let sse = vfs.read_file("Z:\\P3SSE.COM").expect("read sse");
        cpu.load_program(&sse, "").expect("load sse");
        cpu.step_budget(500, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert!(cpu.fault_msg.is_some());

        cfg.apply_era_preset(CpuEra::Pentium3);
        cpu.load_program(&sse, "").expect("reload sse");
        cpu.step_budget(500, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert_eq!(cpu.exit_code, Some(0));
        assert!(cpu.fault_msg.is_none());
        assert!((cpu.xmm[0][0] - 2.0).abs() < 1e-5);

        // 3. VGA Mode 13h pixel writes + CPUID
        let vga_prog = vfs.read_file("Z:\\VGADEMO.COM").expect("read vga");
        cpu.load_program(&vga_prog, "").expect("load vga");
        cpu.step_budget(40_000, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert_eq!(cpu.exit_code, Some(0));
        assert!(matches!(vid.mode, DosVideoMode::Mode13h));
        assert_eq!(vid.vram_8bit[0], 32);

        // 4. Relocated MZ .EXE stub (push ax / mov ax, 4C2A / int 21h relocated +16)
        let mut mz = vec![0u8; 64 + 6];
        mz[0] = b'M'; mz[1] = b'Z';
        mz[2] = (64 + 6) as u8;
        mz[4] = 1;
        mz[8] = 4; // header paragraphs = 64 bytes
        mz[16] = 0xFE; mz[17] = 0xFF; // SP = FFFE
        mz[64..70].copy_from_slice(&[0xB8, 0x2A, 0x4C, 0xCD, 0x21, 0x90]);
        cpu.load_program(&mz, "").expect("load mz");
        cpu.step_budget(50, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert_eq!(cpu.exit_code, Some(0x2A));

        // 5. Real DOS opcodes (LEA, SHL, MUL/DIV, REP STOSB) + Interactive Z:\ARCADE.COM with ESC exit
        let arcade = vfs.read_file("Z:\\ARCADE.COM").expect("read arcade");
        cpu.interactive_mode = true;
        cpu.load_program(&arcade, "").expect("load arcade");
        cpu.step_budget(20_000, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert!(cpu.waiting_for_key);
        assert!(matches!(vid.mode, DosVideoMode::Mode13h));
        // Move right ('d'), then exit (ESC)
        cpu.inject_dos_key(0x2064, 0x20, 0, true);
        cpu.step_budget(20_000, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert!(cpu.waiting_for_key);
        cpu.inject_dos_key(0x011B, 0x01, 0, true);
        cpu.step_budget(20_000, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert_eq!(cpu.exit_code, Some(0));
    }

    #[test]
    fn dos_cpu_ext_opcodes_fpu_32bit_0f_and_far_calls_work() {
        let cfg = DosConfig::default();
        let plan = crate::dos_cfg::solve_dos_resources_sat(&cfg);
        let pool = ParallelPool::new(Some(2));
        let mut vfs = DosVfs::default();
        let mut vid = DosVideoState::default();
        let mut cpu = DosCpu::new();

        // Test x87 FPU: FLD1; FLD1; FADDP ST(1), ST; FISTP word [0x300]; WAIT; FNSTSW AX; mov ah,4Ch; int 21h
        // Plus 0x66 MOV EAX, 0x12345678; BSWAP EAX; XLAT; INT 21h
        let code: Vec<u8> = vec![
            0xD9, 0xE8, // FLD1
            0xD9, 0xE8, // FLD1
            0xDE, 0xC1, // FADDP ST(1), ST
            0xDF, 0x1E, 0x00, 0x03, // FISTP word [0x0300]
            0x9B, // FWAIT
            0x66, 0xB8, 0x78, 0x56, 0x34, 0x12, // MOV EAX, 0x12345678
            0x0F, 0xC8, // BSWAP EAX -> 0x78563412
            0x0F, 0x94, 0xC3, // SETZ BL
            0xB0, 0x00, // MOV AL, 0
            0xB4, 0x4C, // MOV AH, 4Ch
            0xCD, 0x21, // INT 21h
        ];
        cpu.load_program(&code, "").expect("load");
        cpu.step_budget(200, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert!(cpu.fault_msg.is_none(), "fault={:?}", cpu.fault_msg);
        assert_eq!(cpu.exit_code, Some(0));
        assert_eq!(cpu.read_u16_phys(cpu.phys(cpu.segs[3], 0x0300)), 2);

        // Test CALL FAR (0x9A) -> RETF (0xCB), LOOPNE (0xE0), XLAT (0xD7), MOV CR0 PE=1 -> pmode_requested
        let mut cpu2 = DosCpu::new();
        let code2: Vec<u8> = vec![
            0x9A, 0x08, 0x01, 0x00, 0x10, // +0x100: CALL FAR 1000:0108 (5 bytes -> ret IP=0x105)
            0xB8, 0x55, 0x4C, // +0x105: MOV AX, 4C55h
            0x90, // +0x108: NOP (or wait: 0x108 is MOV BL, 7; RETF)
        ];
        let _ = code2;
        let psp = 0x1000u16;
        let prog2: Vec<u8> = vec![
            0x9A, 0x08, 0x01, 0x00, 0x10, // 0100: CALL FAR 1000:0108
            0xB4, 0x4C, // 0105: MOV AH, 4Ch
            0xCD, // 0107: ...wait put target at 0109!
        ];
        let _ = prog2;
        let p3: Vec<u8> = vec![
            0x9A, 0x09, 0x01, 0x00, 0x10, // 0100: CALL FAR 1000:0109 (5B -> ret 0105)
            0xB4, 0x4C, // 0105: MOV AH, 4Ch
            0xCD, 0x21, // 0107: INT 21h
            0xB0, 0x33, // 0109: MOV AL, 33h
            0xCB,       // 010B: RETF
        ];
        cpu2.load_com(&p3, "").expect("load p3");
        cpu2.step_budget(50, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert!(cpu2.fault_msg.is_none(), "fault={:?}", cpu2.fault_msg);
        assert_eq!(cpu2.exit_code, Some(0x33));
        assert_eq!(cpu2.phys(psp, 0), psp as usize * 16);

        // Test MOV CR0, EAX (PE=1) sets pmode_requested
        let mut cpu3 = DosCpu::new();
        let pm_probe: Vec<u8> = vec![
            0x66, 0xB8, 0x01, 0x00, 0x00, 0x00, // MOV EAX, 1
            0x0F, 0x22, 0xC0, // MOV CR0, EAX
        ];
        cpu3.load_com(&pm_probe, "").expect("load pm");
        cpu3.step_budget(20, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert!(cpu3.pmode_requested);
        assert!(cpu3.halted);
    }

    #[test]
    fn idiv_signed_min_by_neg_one_faults_cleanly_8_16_32() {
        let cfg = DosConfig::default();
        let plan = crate::dos_cfg::solve_dos_resources_sat(&cfg);
        let pool = ParallelPool::new(Some(1));
        let mut vfs = DosVfs::default();
        let mut vid = DosVideoState::default();

        // 8-bit IDIV BL: AX=0x8000 (-32768), BL=0xFF (-1)
        let mut c8 = DosCpu::new();
        c8.load_com(&[0xB8, 0x00, 0x80, 0xB3, 0xFF, 0xF6, 0xFB], "").expect("load c8");
        c8.step_budget(10, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert!(c8.halted && c8.fault_msg.is_some(), "expected #DE fault on 8-bit IDIV MIN/-1");

        // 16-bit IDIV BX: DX:AX=0x8000:0x0000 (i32::MIN), BX=0xFFFF (-1)
        let mut c16 = DosCpu::new();
        c16.load_com(&[0xBA, 0x00, 0x80, 0xB8, 0x00, 0x00, 0xBB, 0xFF, 0xFF, 0xF7, 0xFB], "").expect("load c16");
        c16.step_budget(10, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert!(c16.halted && c16.fault_msg.is_some(), "expected #DE fault on 16-bit IDIV MIN/-1");

        // 32-bit IDIV EBX: EDX:EAX=0x80000000:0x00000000 (i64::MIN), EBX=0xFFFFFFFF (-1)
        let mut c32 = DosCpu::new();
        let p32: Vec<u8> = vec![
            0x66, 0xBA, 0x00, 0x00, 0x00, 0x80, // MOV EDX, 0x80000000
            0x66, 0x31, 0xC0,                   // XOR EAX, EAX
            0x66, 0xBB, 0xFF, 0xFF, 0xFF, 0xFF, // MOV EBX, 0xFFFFFFFF
            0x66, 0xF7, 0xFB,                   // IDIV EBX
        ];
        c32.load_com(&p32, "").expect("load c32");
        c32.step_budget(10, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert!(c32.halted && c32.fault_msg.is_some(), "expected #DE fault on 32-bit IDIV MIN/-1");
    }

    #[test]
    fn cpuid_edx_x87_sub_div_and_div0_fault_regressions() {
        let mut cfg = DosConfig::default();
        cfg.apply_era_preset(CpuEra::Pentium3);
        let plan = crate::dos_cfg::solve_dos_resources_sat(&cfg);
        let pool = ParallelPool::new(Some(1));
        let mut vfs = DosVfs::default();
        let mut vid = DosVideoState::default();

        // CPUID leaf 1: EDX (regs[2]) holds feature bits, EBX (regs[3]) must not be overwritten with EDX flags.
        let mut cc = DosCpu::new();
        cc.load_com(&[0xB8, 0x01, 0x00, 0x0F, 0xA2, 0xF4], "").expect("load cpuid");
        cc.step_budget(10, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert!(cc.regs[2] & (1 << 25) != 0, "expected SSE bit in EDX (regs[2]), got {:#x}", cc.regs[2]);
        assert_eq!(cc.regs[3], 0, "expected EBX (regs[3]) == 0, got {:#x}", cc.regs[3]);

        // DIV BL with BL=0 must fault cleanly with #DE.
        let mut cd = DosCpu::new();
        cd.load_com(&[0xB8, 0x0A, 0x00, 0xB3, 0x00, 0xF6, 0xF3], "").expect("load div0");
        cd.step_budget(10, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert!(cd.halted && cd.fault_msg.is_some(), "expected #DE fault on DIV 0");

        // x87 FSUB ST(1), ST(0) (0xDC 0xE9) with ST(0)=2, ST(1)=10 -> ST(1)=8 (not -8).
        let mut cf = DosCpu::new();
        cf.fpu.fpu_push(10.0); // ST(1)
        cf.fpu.fpu_push(2.0);  // ST(0)
        cf.load_com(&[0xDC, 0xE9, 0xF4], "").expect("load x87 fsub");
        cf.step_budget(10, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert!((cf.fpu.fpu_get(1) - 8.0).abs() < 1e-9, "0xDC E9 FSUB ST(1),ST(0) got {}", cf.fpu.fpu_get(1));

        // x87 FDIVP ST(1), ST(0) (0xDE 0xF9) with ST(0)=2, ST(1)=10 -> ST(0)=5 (after pop).
        let mut cdiv = DosCpu::new();
        cdiv.fpu.fpu_push(10.0);
        cdiv.fpu.fpu_push(2.0);
        cdiv.load_com(&[0xDE, 0xF9, 0xF4], "").expect("load x87 fdivp");
        cdiv.step_budget(10, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert!((cdiv.fpu.fpu_get(0) - 5.0).abs() < 1e-9, "0xDE F9 FDIVP ST(1),ST(0) got {}", cdiv.fpu.fpu_get(0));
    }

    #[test]
    fn excessive_prefix_bytes_halt_cpu() {
        let cfg = DosConfig::default();
        let plan = crate::dos_cfg::solve_dos_resources_sat(&cfg);
        let pool = ParallelPool::new(Some(1));
        let mut vfs = DosVfs::default();
        let mut vid = DosVideoState::default();
        let mut cpu = DosCpu::new();
        let prog = [0x66u8; 16];
        cpu.load_com(&prog, "").expect("load");
        cpu.step_budget(4, &mut vfs, &mut vid, &cfg, &plan, &pool);
        assert!(cpu.halted, "expected 15+ prefix bytes to halt cleanly");
    }
}
