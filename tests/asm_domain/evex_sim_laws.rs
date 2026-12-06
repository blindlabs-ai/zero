#![forbid(unsafe_code)]

use crate::helpers::f32_bytes;
use crate::rng::splitmix64;
use crate::sgemm::build_const_sgemm_ir;
use zero::asm::{
    CompiledX86, EvexMem, TargetCpu, compile_function_for_target_cpu, decode_evex_insn,
    encode_evex_mem_exact_disp, encode_evex_vmovups_load, evex_tuple_scale, evex4_bytes,
    verify_elf64_object,
};
use zero::ir::RvsdgModule;
use zero::opt::prove_and_optimize;
use zero::tcb::verify_all;

const A_BASE: u64 = 0x1000_0000;
const B_BASE: u64 = 0x2000_0000;
const C_BASE: u64 = 0x3000_0000;
const STACK_BASE: u64 = 0x7000_0000;
const STACK_SIZE: usize = 256 * 1024;
const RET_SENTINEL: u64 = 0xDEAD_BEEF_CAFE_BABE;
const MAX_EXEC_STEPS: u64 = 5_000_000;
const CALLEE_SAVED: [usize; 6] = [3, 5, 12, 13, 14, 15];
const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RSP: usize = 4;
const RSI: usize = 6;
const RDI: usize = 7;

fn gen_matrix(len: usize, mut s: u64) -> Vec<f32> {
    (0..len)
        .map(|_| ((((splitmix64(&mut s) >> 40) as i32) & 0x3FFF) as f32) / 8192.0 - 1.0)
        .collect()
}

fn ref_sgemm_f64(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let acc = (0..k).fold(0.0f64, |s, p| {
                s + f64::from(a[i * k + p]) * f64::from(b[p * n + j])
            });
            c[i * n + j] = acc as f32;
        }
    }
    c
}

fn le_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn rd<const N: usize>(b: &[u8], o: usize) -> Result<[u8; N], String> {
    Ok(b.get(o..o + N).ok_or("ELF OOB")?.try_into().unwrap())
}
fn rd16(b: &[u8], o: usize) -> Result<u16, String> {
    Ok(u16::from_le_bytes(rd(b, o)?))
}
fn rd32(b: &[u8], o: usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(rd(b, o)?))
}
fn rd64(b: &[u8], o: usize) -> Result<u64, String> {
    Ok(u64::from_le_bytes(rd(b, o)?))
}
fn rdcstr(tab: &[u8], off: u32) -> Result<String, String> {
    let tail = tab
        .get(usize::try_from(off).map_err(|_| "off")?..)
        .ok_or("cstr OOB")?;
    let end = tail.iter().position(|&x| x == 0).ok_or("cstr NUL")?;
    String::from_utf8(tail[..end].to_vec()).map_err(|e| format!("utf8: {e}"))
}

fn extract_elf_kernel(elf: &[u8], sym: &str) -> Result<(Vec<u8>, usize), String> {
    verify_elf64_object(elf).map_err(|e| format!("elf: {e}"))?;
    let (shoff, shnum, shstrndx) = (
        rd64(elf, 40)? as usize,
        usize::from(rd16(elf, 60)?),
        usize::from(rd16(elf, 62)?),
    );
    if shstrndx >= shnum {
        return Err("shstrndx >= shnum".into());
    }
    let shh = shoff + shstrndx * 64;
    let (so, ss) = (rd64(elf, shh + 24)? as usize, rd64(elf, shh + 32)? as usize);
    let shstr = elf.get(so..so + ss).ok_or("shstrtab OOB")?;
    let (mut text, mut symtab, mut strtab) = (None, None, None);
    for i in 0..shnum {
        let h = shoff + i * 64;
        let (nm, off, sz) = (
            rd32(elf, h)?,
            rd64(elf, h + 24)? as usize,
            rd64(elf, h + 32)? as usize,
        );
        let sec = elf.get(off..off + sz).ok_or("section OOB")?;
        match rdcstr(shstr, nm)?.as_str() {
            ".text" => text = Some(sec.to_vec()),
            ".symtab" => symtab = Some(sec),
            ".strtab" => strtab = Some(sec),
            _ => {}
        }
    }
    let (text, sym_s, str_s) = (
        text.ok_or(".text")?,
        symtab.ok_or(".symtab")?,
        strtab.ok_or(".strtab")?,
    );
    for i in 1..(sym_s.len() / 24) {
        let b = i * 24;
        if rdcstr(str_s, rd32(sym_s, b)?)? == sym {
            let (val, sz) = (rd64(sym_s, b + 8)? as usize, rd64(sym_s, b + 16)? as usize);
            if val + sz > text.len() {
                return Err(format!("sym {sym} past .text"));
            }
            return Ok((text, val));
        }
    }
    Err(format!("sym {sym} not found"))
}

#[derive(Default, Clone, Debug)]
struct ExecStats {
    insns: u64,
    evex: u64,
    fma: u64,
    bcast: u64,
    vmovups: u64,
    vmovss: u64,
    vzeroupper: u64,
    max_zmm: u8,
    min_rsp: u64,
}

#[derive(Clone, Copy, Default)]
struct Flags {
    zf: bool,
    cf: bool,
    sf: bool,
    of: bool,
}

impl Flags {
    fn cc(self, c: u8) -> Result<bool, String> {
        Ok(match c & 0x0F {
            0x0 => self.of,
            0x1 => !self.of,
            0x2 => self.cf,
            0x3 => !self.cf,
            0x4 => self.zf,
            0x5 => !self.zf,
            0x6 => self.cf || self.zf,
            0x7 => !self.cf && !self.zf,
            0x8 => self.sf,
            0x9 => !self.sf,
            0xC => self.sf != self.of,
            0xD => self.sf == self.of,
            0xE => self.zf || (self.sf != self.of),
            0xF => !self.zf && (self.sf == self.of),
            o => return Err(format!("bad cc 0x{o:X}")),
        })
    }
}

struct X86EvexMachine {
    code: Vec<u8>,
    gprs: [u64; 16],
    zmms: [[u32; 16]; 32],
    flags: Flags,
    rip: usize,
    vzu_clean: bool,
    a: Vec<u8>,
    b: Vec<u8>,
    c: Vec<u8>,
    stack: Vec<u8>,
    stats: ExecStats,
}

impl X86EvexMachine {
    fn new(code: Vec<u8>, rip: usize, a: &[f32], b: &[f32], c_len: usize) -> Self {
        let mut gprs = [0u64; 16];
        for &r in &CALLEE_SAVED {
            gprs[r] = 0xCAFE_0000_0000_0000 | (r as u64);
        }
        (gprs[RDI], gprs[RSI], gprs[RDX]) = (A_BASE, B_BASE, C_BASE);
        let rsp0 = STACK_BASE + (STACK_SIZE as u64) - 8;
        gprs[RSP] = rsp0;
        let mut stack = vec![0xA5u8; STACK_SIZE];
        stack[STACK_SIZE - 8..].copy_from_slice(&RET_SENTINEL.to_le_bytes());
        let stats = ExecStats {
            min_rsp: rsp0,
            ..ExecStats::default()
        };
        Self {
            code,
            gprs,
            zmms: [[0; 16]; 32],
            flags: Flags::default(),
            rip,
            vzu_clean: true,
            a: f32_bytes(a),
            b: f32_bytes(b),
            c: vec![0; c_len * 4],
            stack,
            stats,
        }
    }
    fn fetch<const N: usize>(&self, p: &mut usize) -> Result<[u8; N], String> {
        let s = self.code.get(*p..*p + N).ok_or("fetch OOB")?;
        *p += N;
        Ok(s.try_into().unwrap())
    }
    fn fu8(&self, p: &mut usize) -> Result<u8, String> {
        Ok(self.fetch::<1>(p)?[0])
    }
    fn fi32(&self, p: &mut usize) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.fetch::<4>(p)?))
    }
    fn fu64(&self, p: &mut usize) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.fetch::<8>(p)?))
    }
    fn reg_rm(m: u8, rr: u8, rb: u8) -> (usize, usize) {
        (
            usize::from((rr << 3) | ((m >> 3) & 7)),
            usize::from((rb << 3) | (m & 7)),
        )
    }
    fn rmem(&self, addr: u64, len: usize) -> Result<&[u8], String> {
        let end = addr.checked_add(len as u64).ok_or("addr ovf")?;
        for (base, buf) in [
            (A_BASE, &self.a),
            (B_BASE, &self.b),
            (C_BASE, &self.c),
            (STACK_BASE, &self.stack),
        ] {
            if addr >= base && end <= base + (buf.len() as u64) {
                let off = (addr - base) as usize;
                return Ok(&buf[off..off + len]);
            }
        }
        Err(format!("OOB read 0x{addr:x}+{len} at 0x{:x}", self.rip))
    }
    fn wmem(&mut self, addr: u64, data: &[u8]) -> Result<(), String> {
        let end = addr.checked_add(data.len() as u64).ok_or("addr ovf")?;
        for (base, buf) in [(C_BASE, &mut self.c), (STACK_BASE, &mut self.stack)] {
            if addr >= base && end <= base + (buf.len() as u64) {
                let off = (addr - base) as usize;
                buf[off..off + data.len()].copy_from_slice(data);
                return Ok(());
            }
        }
        Err(format!("OOB write 0x{addr:x} at 0x{:x}", self.rip))
    }
    fn ru64(&self, addr: u64) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.rmem(addr, 8)?.try_into().unwrap()))
    }
    fn ea(&self, pos: &mut usize, m: u8, rx: u8, rb: u8) -> Result<u64, String> {
        let (md, rm3) = ((m >> 6) & 3, m & 7);
        let (base, idx, d32) = if rm3 == 4 {
            let s = self.fu8(pos)?;
            let (sc, ir, b3) = ((s >> 6) & 3, usize::from((rx << 3) | ((s >> 3) & 7)), s & 7);
            let idx = (ir != RSP).then_some((ir, sc));
            let base = (!(md == 0 && b3 == 5)).then_some(usize::from((rb << 3) | b3));
            (base, idx, md == 0 && b3 == 5)
        } else if md == 0 && rm3 == 5 {
            return Err("RIP-rel unexpected".into());
        } else {
            (Some(usize::from((rb << 3) | rm3)), None, false)
        };
        let disp: i64 = if d32 || md == 2 {
            i64::from(self.fi32(pos)?)
        } else if md == 1 {
            i64::from(self.fu8(pos)? as i8)
        } else {
            0
        };
        let mut a = base.map_or(0, |r| self.gprs[r]);
        if let Some((ir, sc)) = idx {
            a = a.wrapping_add(self.gprs[ir].wrapping_shl(u32::from(sc)));
        }
        Ok(a.wrapping_add(disp as u64))
    }
    fn alu(&mut self, sub: u8, a: u64, b: u64, w64: bool) -> Result<Option<u64>, String> {
        let (mask, sb) = if w64 {
            (u64::MAX, 63)
        } else {
            (u64::from(u32::MAX), 31)
        };
        let (aa, bb) = (a & mask, b & mask);
        let set_f = |f: &mut Flags, r: u64, cf: bool, of: bool| {
            *f = Flags {
                zf: r == 0,
                cf,
                sf: ((r >> sb) & 1) != 0,
                of,
            };
            r
        };
        let as_op = |f: &mut Flags, is_sub: bool| {
            let (r, cf, of) = if w64 {
                let (r, c) = if is_sub {
                    aa.overflowing_sub(bb)
                } else {
                    aa.overflowing_add(bb)
                };
                let o = ((if is_sub { aa ^ bb } else { aa ^ !bb }) & (aa ^ r)) >> 63 != 0;
                (r, c, o)
            } else {
                let (a3, b3) = (aa as u32, bb as u32);
                let (r, c) = if is_sub {
                    a3.overflowing_sub(b3)
                } else {
                    a3.overflowing_add(b3)
                };
                let o = ((if is_sub { a3 ^ b3 } else { a3 ^ !b3 }) & (a3 ^ r)) >> 31 != 0;
                (u64::from(r), c, o)
            };
            set_f(f, r, cf, of)
        };
        Ok(match sub {
            0 => Some(as_op(&mut self.flags, false)),
            1 => Some(set_f(&mut self.flags, aa | bb, false, false)),
            4 => Some(set_f(&mut self.flags, aa & bb, false, false)),
            5 => Some(as_op(&mut self.flags, true)),
            6 => Some(set_f(&mut self.flags, aa ^ bb, false, false)),
            7 => {
                let _ = as_op(&mut self.flags, true);
                None
            }
            _ => return Err(format!("bad ALU {sub}")),
        })
    }
    fn exec_evex(&mut self, pos: &mut usize) -> Result<(), String> {
        let start = *pos - 1;
        let sl = self.code.get(start..).ok_or("EVEX OOB")?;
        let d = decode_evex_insn(sl).map_err(|e| format!("EVEX: {e}"))?;
        *pos = start + d.len;
        self.stats.evex += 1;
        self.vzu_clean = false;
        let lanes = match d.ll {
            0 => 4,
            1 => 8,
            2 => 16,
            o => return Err(format!("ll={o}")),
        };
        let (reg, vvvv, rm) = (usize::from(d.reg), usize::from(d.vvvv), usize::from(d.rm));
        self.stats.max_zmm = self.stats.max_zmm.max(d.reg);
        if d.md == 3 {
            self.stats.max_zmm = self.stats.max_zmm.max(d.rm);
        }
        let ea = (d.md != 3).then(|| {
            let mut a = self.gprs[rm];
            if let Some(ir) = d.sib_index {
                let sh = u32::from((sl[6] >> 6) & 3);
                a = a.wrapping_add(self.gprs[usize::from(ir)].wrapping_shl(sh));
            }
            a.wrapping_add(i64::from(d.disp_scaled) as u64)
        });
        let mut o = [0u32; 16];
        match (d.map, d.pp, d.opcode, d.md) {
            (1, 0, 0x57, 3) => {
                self.stats.max_zmm = self.stats.max_zmm.max(d.vvvv);
                for l in 0..lanes {
                    o[l] = self.zmms[vvvv][l] ^ self.zmms[rm][l];
                }
                self.zmms[reg] = o;
            }
            (1, 0, 0x10, 3) => {
                self.stats.vmovups += 1;
                o[..lanes].copy_from_slice(&self.zmms[rm][..lanes]);
                self.zmms[reg] = o;
            }
            (1, 0, 0x10, _) => {
                self.stats.vmovups += 1;
                let bs = self.rmem(ea.ok_or("ea")?, lanes * 4)?;
                for (l, c) in bs.chunks_exact(4).enumerate() {
                    o[l] = u32::from_le_bytes(c.try_into().unwrap());
                }
                self.zmms[reg] = o;
            }
            (1, 0, 0x11, 0..=2) => {
                self.stats.vmovups += 1;
                let bs: Vec<u8> = self.zmms[reg][..lanes]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect();
                self.wmem(ea.ok_or("ea")?, &bs)?;
            }
            (1, 2, 0x10, 0..=2) => {
                self.stats.vmovss += 1;
                o[0] = u32::from_le_bytes(self.rmem(ea.ok_or("ea")?, 4)?.try_into().unwrap());
                self.zmms[reg] = o;
            }
            (1, 2, 0x11, 0..=2) => {
                self.stats.vmovss += 1;
                self.wmem(ea.ok_or("ea")?, &self.zmms[reg][0].to_le_bytes())?;
            }
            (2, 1, 0x18, 0..=2) => {
                self.stats.bcast += 1;
                let v = u32::from_le_bytes(self.rmem(ea.ok_or("ea")?, 4)?.try_into().unwrap());
                o[..lanes].fill(v);
                self.zmms[reg] = o;
            }
            (2, 1, 0xB8, 3) => {
                self.stats.fma += 1;
                self.stats.max_zmm = self.stats.max_zmm.max(d.vvvv);
                for l in 0..lanes {
                    let (a, b, c) = (
                        f32::from_bits(self.zmms[vvvv][l]),
                        f32::from_bits(self.zmms[rm][l]),
                        f32::from_bits(self.zmms[reg][l]),
                    );
                    o[l] = a.mul_add(b, c).to_bits();
                }
                self.zmms[reg] = o;
            }
            x => return Err(format!("EVEX {x:?} at 0x{start:x}")),
        }
        Ok(())
    }
    fn step_ret(&mut self) -> Result<ExecStats, String> {
        let ra = self.ru64(self.gprs[RSP])?;
        self.gprs[RSP] = self.gprs[RSP].wrapping_add(8);
        if ra != RET_SENTINEL
            || self.gprs[RSP] != STACK_BASE + (STACK_SIZE as u64)
            || !self.vzu_clean
        {
            return Err(format!(
                "ret check failed ra=0x{ra:x} vzu={}",
                self.vzu_clean
            ));
        }
        for &r in &CALLEE_SAVED {
            if self.gprs[r] != (0xCAFE_0000_0000_0000 | (r as u64)) {
                return Err(format!("r{r} clobbered"));
            }
        }
        Ok(self.stats.clone())
    }
    fn run(&mut self) -> Result<ExecStats, String> {
        loop {
            if self.stats.insns >= MAX_EXEC_STEPS {
                return Err("step limit".into());
            }
            let mut pos = self.rip;
            let b0 = self.fu8(&mut pos)?;
            self.stats.insns += 1;
            if b0 == 0x62 {
                self.exec_evex(&mut pos)?;
                self.rip = pos;
                continue;
            }
            if b0 == 0xC5 {
                let (b1, b2) = (self.fu8(&mut pos)?, self.fu8(&mut pos)?);
                if b1 != 0xF8 || b2 != 0x77 {
                    return Err(format!("VEX2 {b1:02X} {b2:02X}"));
                }
                for z in &mut self.zmms[..16] {
                    z[4..].fill(0);
                }
                self.vzu_clean = true;
                self.stats.vzeroupper += 1;
                self.rip = pos;
                continue;
            }
            let (mut rw, mut rr, mut rx, mut rb, mut opc) = (false, 0u8, 0u8, 0u8, b0);
            if opc == 0xF3 {
                let n = self.fu8(&mut pos)?;
                if (0x40..=0x4F).contains(&n) {
                    (rw, rr, rb) = ((n & 8) != 0, (n >> 2) & 1, n & 1);
                } else {
                    pos -= 1;
                }
                let (o1, o2, m) = (
                    self.fu8(&mut pos)?,
                    self.fu8(&mut pos)?,
                    self.fu8(&mut pos)?,
                );
                if o1 != 0x0F || (m >> 6) != 3 {
                    return Err("bad 0xF3".into());
                }
                let (dst, src) = Self::reg_rm(m, rr, rb);
                let v = if rw {
                    self.gprs[src]
                } else {
                    u64::from(self.gprs[src] as u32)
                };
                self.gprs[dst] = u64::from(match o2 {
                    0xB8 => v.count_ones(),
                    0xBC => {
                        if rw {
                            v.trailing_zeros()
                        } else {
                            (v as u32).trailing_zeros()
                        }
                    }
                    0xBD => {
                        if rw {
                            v.leading_zeros()
                        } else {
                            (v as u32).leading_zeros()
                        }
                    }
                    _ => return Err(format!("0xF3 0x0F 0x{o2:02X}")),
                });
                self.rip = pos;
                continue;
            }
            if (0x40..=0x4F).contains(&opc) {
                (rw, rr, rx, rb) = ((opc & 8) != 0, (opc >> 2) & 1, (opc >> 1) & 1, opc & 1);
                opc = self.fu8(&mut pos)?;
            }
            match opc {
                0x90 => {}
                0xC3 => return self.step_ret(),
                0x50..=0x57 => {
                    let v = self.gprs[usize::from((rb << 3) | (opc & 7))];
                    self.gprs[RSP] = self.gprs[RSP].wrapping_sub(8);
                    self.stats.min_rsp = self.stats.min_rsp.min(self.gprs[RSP]);
                    self.wmem(self.gprs[RSP], &v.to_le_bytes())?;
                }
                0x58..=0x5F => {
                    let v = self.ru64(self.gprs[RSP])?;
                    self.gprs[RSP] = self.gprs[RSP].wrapping_add(8);
                    self.gprs[usize::from((rb << 3) | (opc & 7))] = v;
                }
                0xE9 => {
                    let rel = self.fi32(&mut pos)?;
                    pos = usize::try_from((pos as isize) + (rel as isize)).map_err(|_| "jmp")?;
                }
                0xB8..=0xBF => {
                    let r = usize::from((rb << 3) | (opc & 7));
                    self.gprs[r] = if rw {
                        self.fu64(&mut pos)?
                    } else {
                        u64::from(self.fi32(&mut pos)? as u32)
                    };
                }
                0x89 | 0x8B => {
                    let m = self.fu8(&mut pos)?;
                    let (reg, rm) = Self::reg_rm(m, rr, rb);
                    if (m >> 6) == 3 {
                        let (d, s) = if opc == 0x89 { (rm, reg) } else { (reg, rm) };
                        self.gprs[d] = if rw {
                            self.gprs[s]
                        } else {
                            u64::from(self.gprs[s] as u32)
                        };
                    } else {
                        if !rw {
                            return Err("32b mem mov".into());
                        }
                        let a = self.ea(&mut pos, m, rx, rb)?;
                        if opc == 0x89 {
                            self.stats.min_rsp = self.stats.min_rsp.min(a);
                            self.wmem(a, &self.gprs[reg].to_le_bytes())?;
                        } else {
                            self.gprs[reg] = self.ru64(a)?;
                        }
                    }
                }
                0xC7 => {
                    let m = self.fu8(&mut pos)?;
                    if (m >> 6) != 3 || ((m >> 3) & 7) != 0 {
                        return Err("bad 0xC7".into());
                    }
                    let imm = self.fi32(&mut pos)?;
                    let (_, rm) = Self::reg_rm(m, 0, rb);
                    self.gprs[rm] = if rw {
                        i64::from(imm) as u64
                    } else {
                        u64::from(imm as u32)
                    };
                }
                0x63 | 0x69 => {
                    let m = self.fu8(&mut pos)?;
                    if (m >> 6) != 3 || !rw {
                        return Err("bad 63/69".into());
                    }
                    let (reg, rm) = Self::reg_rm(m, rr, rb);
                    self.gprs[reg] = if opc == 0x63 {
                        i64::from(self.gprs[rm] as i32) as u64
                    } else {
                        (self.gprs[rm] as i64).wrapping_mul(i64::from(self.fi32(&mut pos)?)) as u64
                    };
                }
                0x01 | 0x09 | 0x21 | 0x29 | 0x31 | 0x39 | 0x85 => {
                    let m = self.fu8(&mut pos)?;
                    if (m >> 6) != 3 {
                        return Err("ALU mem".into());
                    }
                    let (reg, rm) = Self::reg_rm(m, rr, rb);
                    let sub = match opc {
                        0x01 => 0,
                        0x09 => 1,
                        0x21 | 0x85 => 4,
                        0x29 => 5,
                        0x31 => 6,
                        _ => 7,
                    };
                    if let Some(res) = self.alu(sub, self.gprs[rm], self.gprs[reg], rw)?
                        && opc != 0x85
                    {
                        self.gprs[rm] = res;
                    }
                }
                0x81 | 0x83 => {
                    let m = self.fu8(&mut pos)?;
                    if (m >> 6) != 3 {
                        return Err("imm ALU mem".into());
                    }
                    let (sub, rm) = ((m >> 3) & 7, usize::from((rb << 3) | (m & 7)));
                    let imm = if opc == 0x83 {
                        i64::from(self.fu8(&mut pos)? as i8)
                    } else {
                        i64::from(self.fi32(&mut pos)?)
                    } as u64;
                    if let Some(res) = self.alu(sub, self.gprs[rm], imm, rw)? {
                        self.gprs[rm] = res;
                        if rm == RSP {
                            self.stats.min_rsp = self.stats.min_rsp.min(res);
                        }
                    }
                }
                0xC1 | 0xD3 => {
                    let m = self.fu8(&mut pos)?;
                    if (m >> 6) != 3 || !rw {
                        return Err("bad shift".into());
                    }
                    let (sub, rm) = ((m >> 3) & 7, usize::from((rb << 3) | (m & 7)));
                    let sh = u32::from(
                        (if opc == 0xC1 {
                            self.fu8(&mut pos)?
                        } else {
                            self.gprs[RCX] as u8
                        }) & 63,
                    );
                    let l = self.gprs[rm];
                    self.gprs[rm] = match sub {
                        4 => l.wrapping_shl(sh),
                        5 => l.wrapping_shr(sh),
                        7 => ((l as i64).wrapping_shr(sh)) as u64,
                        _ => return Err("shift sub".into()),
                    };
                }
                0x99 if rw => {
                    self.gprs[RDX] = if (self.gprs[RAX] as i64) < 0 {
                        u64::MAX
                    } else {
                        0
                    }
                }
                0xF7 => {
                    let m = self.fu8(&mut pos)?;
                    if (m >> 6) != 3 || !rw {
                        return Err("bad F7".into());
                    }
                    let (sub, rm) = ((m >> 3) & 7, usize::from((rb << 3) | (m & 7)));
                    let v = self.gprs[rm];
                    match sub {
                        2 => self.gprs[rm] = !v,
                        3 => self.gprs[rm] = 0u64.wrapping_sub(v),
                        4 => {
                            let p = u128::from(self.gprs[RAX]) * u128::from(v);
                            (self.gprs[RAX], self.gprs[RDX]) = (p as u64, (p >> 64) as u64);
                        }
                        6 | 7 if v == 0 => return Err("div0".into()),
                        6 => {
                            let num =
                                (u128::from(self.gprs[RDX]) << 64) | u128::from(self.gprs[RAX]);
                            (self.gprs[RAX], self.gprs[RDX]) =
                                ((num / u128::from(v)) as u64, (num % u128::from(v)) as u64);
                        }
                        7 => {
                            let num = (i128::from(self.gprs[RDX] as i64) << 64)
                                | i128::from(self.gprs[RAX]);
                            let d = i128::from(v as i64);
                            (self.gprs[RAX], self.gprs[RDX]) = ((num / d) as u64, (num % d) as u64);
                        }
                        _ => return Err("F7 sub".into()),
                    }
                }
                0x0F => {
                    let o2 = self.fu8(&mut pos)?;
                    match o2 {
                        0x80..=0x8F => {
                            let rel = self.fi32(&mut pos)?;
                            if self.flags.cc(o2)? {
                                pos = usize::try_from((pos as isize) + (rel as isize))
                                    .map_err(|_| "jcc")?;
                            }
                        }
                        0x90..=0x9F => {
                            let m = self.fu8(&mut pos)?;
                            if (m >> 6) != 3 {
                                return Err("setcc mem".into());
                            }
                            let rm = usize::from((rb << 3) | (m & 7));
                            self.gprs[rm] = (self.gprs[rm] & !0xFF) | u64::from(self.flags.cc(o2)?);
                        }
                        0x40..=0x4F | 0xAF | 0xB6 | 0xB7 | 0xBE | 0xBF => {
                            let m = self.fu8(&mut pos)?;
                            if (m >> 6) != 3 {
                                return Err("0F mem".into());
                            }
                            let (reg, rm) = Self::reg_rm(m, rr, rb);
                            let s = self.gprs[rm];
                            match o2 {
                                0x40..=0x4F if rw => {
                                    if self.flags.cc(o2)? {
                                        self.gprs[reg] = s;
                                    }
                                }
                                0xAF if rw => {
                                    self.gprs[reg] =
                                        (self.gprs[reg] as i64).wrapping_mul(s as i64) as u64
                                }
                                0xB6 => self.gprs[reg] = u64::from(s as u8),
                                0xB7 => self.gprs[reg] = u64::from(s as u16),
                                0xBE => self.gprs[reg] = i64::from(s as i8) as u64,
                                0xBF => self.gprs[reg] = i64::from(s as i16) as u64,
                                _ => return Err("0F REX.W".into()),
                            }
                        }
                        0x18 => {
                            let m = self.fu8(&mut pos)?;
                            if (m >> 6) != 3 {
                                let _ = self.ea(&mut pos, m, rx, rb)?;
                            }
                        }
                        _ => return Err(format!("0F 0x{o2:02X}")),
                    }
                }
                _ => return Err(format!("opc 0x{opc:02X} at 0x{:x}", self.rip)),
            }
            self.rip = pos;
        }
    }
}

fn compile_sgemm_avx512(m: usize, n: usize, k: usize, cpu: TargetCpu) -> CompiledX86 {
    let func = build_const_sgemm_ir(m, n, k);
    let opt = prove_and_optimize(&func, cpu.arch_profile()).expect("pao");
    let c = compile_function_for_target_cpu(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        cpu,
    )
    .expect("compile cpu");
    let (m0, m1) = (
        RvsdgModule::single(func),
        RvsdgModule::single(opt.optimized.func),
    );
    verify_all(&m0, &m1, &opt.pre_fixpoint.witness, &opt.trace, &c.witness).expect("tcb");
    assert!(c.uses_avx512, "{cpu:?} {m}x{n}x{k}");
    c
}

fn exec_verify_sgemm(
    c: &CompiledX86,
    cpu: TargetCpu,
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
) -> (Vec<f32>, ExecStats) {
    let (text, entry) = extract_elf_kernel(&c.elf_bytes, &c.kernel_sym).expect("elf");
    assert_eq!(text, c.code_bytes);
    let mut mach = X86EvexMachine::new(text, entry, a, b, m * n);
    let st = mach
        .run()
        .unwrap_or_else(|e| panic!("evex ({cpu:?} {m}x{n}x{k}): {e}"));
    let (got, exp) = (le_to_f32(&mach.c), ref_sgemm_f64(m, n, k, a, b));
    let err = got
        .iter()
        .zip(&exp)
        .map(|(g, e)| (f64::from(*g) - f64::from(*e)).abs())
        .fold(0.0f64, f64::max);
    assert!(err <= 1e-4, "{cpu:?} {m}x{n}x{k} err={err:.3e}");
    assert!(st.fma > 0 && st.vzeroupper > 0 && st.max_zmm >= 16 && st.min_rsp >= STACK_BASE);
    (got, st)
}

#[test]
fn law_v045_avx512_whole_elf_software_sim_parity_counterfactual_and_disp8() {
    let (a64, b64) = (
        gen_matrix(64 * 64, 0xA11CE_0064),
        gen_matrix(64 * 64, 0xB0B_0064),
    );
    let (a19, b19) = (
        gen_matrix(19 * 25, 0xA11CE_1925),
        gen_matrix(25 * 57, 0xB0B_2557),
    );
    for cpu in [TargetCpu::Zen5, TargetCpu::XeonSapphireRapids] {
        let (_, st64) = exec_verify_sgemm(
            &compile_sgemm_avx512(64, 64, 64, cpu),
            cpu,
            64,
            64,
            64,
            &a64,
            &b64,
        );
        assert!(st64.vmovups > 0 && st64.bcast > 0);
        let (_, st19) = exec_verify_sgemm(
            &compile_sgemm_avx512(19, 57, 25, cpu),
            cpu,
            19,
            57,
            25,
            &a19,
            &b19,
        );
        assert!(st19.vmovss > 0, "N-tail=1 must execute vmovss");
    }
    for (m, n, k, cpu) in [
        (64, 64, 64, TargetCpu::Zen5),
        (19, 57, 25, TargetCpu::XeonSapphireRapids),
    ] {
        let (ab, bb) = (
            gen_matrix(m * k, 0xC0DE_1111 + m as u64),
            gen_matrix(k * n, 0xC0DE_2222 + n as u64),
        );
        let comp = compile_sgemm_avx512(m, n, k, cpu);
        let (cb, _) = exec_verify_sgemm(&comp, cpu, m, n, k, &ab, &bb);
        let mut am = ab.clone();
        am[3 * k + 5] += 1.25;
        assert_ne!(exec_verify_sgemm(&comp, cpu, m, n, k, &am, &bb).0, cb);
        let (text, entry) = extract_elf_kernel(&comp.elf_bytes, &comp.kernel_sym).unwrap();
        let mut flip = text.clone();
        let (mut cur, mut off) = (0usize, None);
        while cur + 6 <= flip.len() {
            if flip[cur] == 0x62
                && let Ok(d) = decode_evex_insn(&flip[cur..])
            {
                if d.map == 2 && d.pp == 1 && d.opcode == 0xB8 && d.md == 3 {
                    flip[cur + 5] ^= 0x08;
                    off = Some(cur);
                    break;
                }
                cur += d.len;
                continue;
            }
            cur += 1;
        }
        let off = off.expect("live vfmadd231ps");
        let mut mf = X86EvexMachine::new(flip, entry, &ab, &bb, m * n);
        mf.run().expect("flipped ModRM.reg");
        assert_ne!(le_to_f32(&mf.c), cb);
        let mut bad = text;
        bad[off + 2] &= !0x04;
        assert!(
            X86EvexMachine::new(bad, entry, &ab, &bb, m * n)
                .run()
                .is_err()
        );
    }
    let mem = EvexMem {
        base: RDI as u8,
        index: None,
        disp: 128,
    };
    let mut comp = encode_evex_vmovups_load(24, mem, 2);
    comp.extend_from_slice(&[0xC5, 0xF8, 0x77, 0xC3]);
    let p_ex = evex4_bytes(24, 0, RDI as u8, 0, false, 1, 0, 0, 2);
    let mut exact = encode_evex_mem_exact_disp(p_ex, 0x10, 24, mem);
    exact.extend_from_slice(&[0xC5, 0xF8, 0x77, 0xC3]);
    let (dc, de) = (
        decode_evex_insn(&comp).unwrap(),
        decode_evex_insn(&exact).unwrap(),
    );
    assert_eq!(
        (
            dc.md,
            dc.disp_raw,
            dc.disp_scaled,
            de.md,
            de.disp_raw,
            de.disp_scaled
        ),
        (1, 2, 128, 2, 128, 128)
    );
    assert_eq!(evex_tuple_scale(dc.map, dc.pp, dc.opcode, dc.ll), 64);
    let (a, b) = (
        (0..64).map(|i| i as f32 * 0.5).collect::<Vec<_>>(),
        vec![0.0f32],
    );
    let (mut mc, mut me) = (
        X86EvexMachine::new(comp, 0, &a, &b, 1),
        X86EvexMachine::new(exact, 0, &a, &b, 1),
    );
    mc.run().unwrap();
    me.run().unwrap();
    assert_eq!(mc.zmms[24], me.zmms[24]);
    assert_eq!(
        (mc.zmms[24][0], mc.zmms[24][15]),
        (16.0f32.to_bits(), 23.5f32.to_bits())
    );
}
