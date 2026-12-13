//! Direct-to-metal `x86_64` ELF64 codegen for Cubical-Agda-verified bounded-delta
//! bit-parallel representation transport (`agda/ZeroDeltaBitTransport.agda`).
//!
//! Emits standalone `ET_REL` object bytes (`SysV AMD64` ABI:
//! `extern "C" fn(a_ptr: *const u8, a_len: usize, b_ptr: *const u8, b_len: usize) -> usize`)
//! with zero heap allocation, zero LLVM, and exact carry-chained multi-word support:
//! - `Delta3` (`{-1, 0, +1} ~= BitPlane3`): Myers 64-cell hardware carry-lookahead edit distance.
//! - `Delta2` (`{0, +1} ~= Bool`): 5-op hardware `BT`+`ADC` carry-lookahead unit-cost LCS.
//! Returns `usize::MAX` sentinel only when `min(a_len, b_len) > 64 && max(a_len, b_len) > 4096`
//! so the safe bridge runs the identical stripe-major bit-parallel loop over a heap carry slab.

#![forbid(unsafe_code)]

use crate::asm::elf64::{ElfSymbol, emit_elf64_object};
use crate::ir::DangerSignal;
use crate::ir::util::EM_X86_64;

use super::encode::{RAX, RBP, RBX, RCX, RDI, RDX, RSI, RSP, R8, R9, R10, R11, R12, R13, R14, R15};

/// Maximum `b_len` handled on the stack in multi-word (`m > 64`) mode without heap allocation.
pub const STACK_MULTIWORD_MAX_N: usize = 4096;

/// Sentinel returned by the ELF64 kernel when `m > 64 && n > STACK_MULTIWORD_MAX_N`.
pub const MULTIWORD_FALLBACK_SENTINEL: usize = usize::MAX;

#[derive(Default)]
struct Asm {
    code: Vec<u8>,
}

#[derive(Clone, Copy)]
struct Patch {
    off: usize,
}

impl Asm {
    fn pos(&self) -> usize {
        self.code.len()
    }

    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    fn rex(w: bool, r: u8, x: u8, b: u8) -> u8 {
        0x40 | (u8::from(w) << 3) | (((r >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1)
    }

    fn modrm(md: u8, reg: u8, rm: u8) -> u8 {
        ((md & 3) << 6) | ((reg & 7) << 3) | (rm & 7)
    }

    fn push(&mut self, r: u8) {
        if r >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0x50 + (r & 7));
    }

    fn pop(&mut self, r: u8) {
        if r >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0x58 + (r & 7));
    }

    fn ret(&mut self) {
        self.code.push(0xC3);
    }

    fn mov_rr(&mut self, dst: u8, src: u8) {
        self.emit(&[Self::rex(true, src, 0, dst), 0x89, Self::modrm(3, src, dst)]);
    }

    fn xchg_rr(&mut self, a: u8, b: u8) {
        self.emit(&[Self::rex(true, a, 0, b), 0x87, Self::modrm(3, a, b)]);
    }

    fn xor_rr32(&mut self, dst: u8, src: u8) {
        if dst >= 8 || src >= 8 {
            self.code.push(Self::rex(false, src, 0, dst));
        }
        self.emit(&[0x31, Self::modrm(3, src, dst)]);
    }

    fn alu_rr(&mut self, opc: u8, dst: u8, src: u8) {
        self.emit(&[Self::rex(true, src, 0, dst), opc, Self::modrm(3, src, dst)]);
    }

    fn add_rr(&mut self, dst: u8, src: u8) {
        self.alu_rr(0x01, dst, src);
    }

    fn adc_rr(&mut self, dst: u8, src: u8) {
        self.alu_rr(0x11, dst, src);
    }

    fn sub_rr(&mut self, dst: u8, src: u8) {
        self.alu_rr(0x29, dst, src);
    }

    fn and_rr(&mut self, dst: u8, src: u8) {
        self.alu_rr(0x21, dst, src);
    }

    fn or_rr(&mut self, dst: u8, src: u8) {
        self.alu_rr(0x09, dst, src);
    }

    fn xor_rr(&mut self, dst: u8, src: u8) {
        self.alu_rr(0x31, dst, src);
    }

    fn cmp_rr(&mut self, a: u8, b: u8) {
        self.alu_rr(0x39, a, b);
    }

    fn test_rr(&mut self, a: u8, b: u8) {
        self.alu_rr(0x85, a, b);
    }

    fn not_r(&mut self, r: u8) {
        self.emit(&[Self::rex(true, 0, 0, r), 0xF7, Self::modrm(3, 2, r)]);
    }

    fn inc_r(&mut self, r: u8) {
        self.emit(&[Self::rex(true, 0, 0, r), 0xFF, Self::modrm(3, 0, r)]);
    }

    fn dec_r(&mut self, r: u8) {
        self.emit(&[Self::rex(true, 0, 0, r), 0xFF, Self::modrm(3, 1, r)]);
    }

    fn mov_ri32_sext(&mut self, dst: u8, imm: i32) {
        self.emit(&[Self::rex(true, 0, 0, dst), 0xC7, Self::modrm(3, 0, dst)]);
        self.emit(&imm.to_le_bytes());
    }

    fn alu_ri32(&mut self, ext: u8, dst: u8, imm: i32) {
        self.emit(&[Self::rex(true, 0, 0, dst), 0x81, Self::modrm(3, ext, dst)]);
        self.emit(&imm.to_le_bytes());
    }

    fn add_ri(&mut self, dst: u8, imm: i32) {
        self.alu_ri32(0, dst, imm);
    }

    fn sub_ri(&mut self, dst: u8, imm: i32) {
        self.alu_ri32(5, dst, imm);
    }

    fn and_ri(&mut self, dst: u8, imm: i32) {
        self.alu_ri32(4, dst, imm);
    }

    fn cmp_ri(&mut self, dst: u8, imm: i32) {
        self.alu_ri32(7, dst, imm);
    }

    fn shl_r_cl(&mut self, dst: u8) {
        self.emit(&[Self::rex(true, 0, 0, dst), 0xD3, Self::modrm(3, 4, dst)]);
    }

    fn shr_ri(&mut self, dst: u8, cnt: u8) {
        self.emit(&[Self::rex(true, 0, 0, dst), 0xC1, Self::modrm(3, 5, dst), cnt]);
    }

    fn bt_ri(&mut self, r: u8, bit: u8) {
        self.emit(&[Self::rex(true, 0, 0, r), 0x0F, 0xBA, Self::modrm(3, 4, r), bit]);
    }

    fn popcnt_rr(&mut self, dst: u8, src: u8) {
        self.emit(&[0xF3, Self::rex(true, dst, 0, src), 0x0F, 0xB8, Self::modrm(3, dst, src)]);
    }

    fn setcc_r8(&mut self, cc: u8, dst: u8) {
        self.emit(&[Self::rex(false, 0, 0, dst), 0x0F, cc, Self::modrm(3, 0, dst)]);
    }

    /// `lea dst, [reg + reg + 1]` -> computes `(reg << 1) | 1` in 1 cycle.
    fn lea_2r_plus1(&mut self, dst: u8, reg: u8) {
        assert_ne!(reg, RSP, "rsp cannot be SIB index");
        self.emit(&[
            Self::rex(true, dst, reg, reg),
            0x8D,
            Self::modrm(1, dst, 4),
            ((reg & 7) << 3) | (reg & 7),
            1,
        ]);
    }

    /// Memory addressing helper for `[base + disp32]` (handles `rsp`/`r12` SIB cleanly).
    fn emit_base_disp32(&mut self, reg_field: u8, base: u8, disp: i32) {
        if (base & 7) == 4 {
            self.emit(&[Self::modrm(2, reg_field, 4), 0x24]);
        } else {
            self.code.push(Self::modrm(2, reg_field, base));
        }
        self.emit(&disp.to_le_bytes());
    }

    /// Memory addressing helper for `[base + idx*scale + disp32]`.
    fn emit_sib_disp32(&mut self, reg_field: u8, base: u8, idx: u8, scale_bits: u8, disp: i32) {
        assert_ne!(idx, RSP, "rsp cannot be SIB index");
        self.emit(&[
            Self::modrm(2, reg_field, 4),
            ((scale_bits & 3) << 6) | ((idx & 7) << 3) | (base & 7),
        ]);
        self.emit(&disp.to_le_bytes());
    }

    fn mov_r_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit(&[Self::rex(true, dst, 0, base), 0x8B]);
        self.emit_base_disp32(dst, base, disp);
    }

    fn mov_mem_r(&mut self, base: u8, disp: i32, src: u8) {
        self.emit(&[Self::rex(true, src, 0, base), 0x89]);
        self.emit_base_disp32(src, base, disp);
    }

    fn lea_base_disp(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit(&[Self::rex(true, dst, 0, base), 0x8D]);
        self.emit_base_disp32(dst, base, disp);
    }

    fn mov_r_sib(&mut self, dst: u8, base: u8, idx: u8, scale_bits: u8, disp: i32) {
        self.emit(&[Self::rex(true, dst, idx, base), 0x8B]);
        self.emit_sib_disp32(dst, base, idx, scale_bits, disp);
    }

    fn or_sib_r(&mut self, base: u8, idx: u8, scale_bits: u8, disp: i32, src: u8) {
        self.emit(&[Self::rex(true, src, idx, base), 0x09]);
        self.emit_sib_disp32(src, base, idx, scale_bits, disp);
    }

    fn movzx_r32_sib8(&mut self, dst: u8, base: u8, idx: u8, disp: i32) {
        self.emit(&[Self::rex(false, dst, idx, base), 0x0F, 0xB6]);
        self.emit_sib_disp32(dst, base, idx, 0, disp);
    }

    fn movzx_r32_mem8(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit(&[Self::rex(false, dst, 0, base), 0x0F, 0xB6]);
        self.emit_base_disp32(dst, base, disp);
    }

    fn mov_sib8_r8(&mut self, base: u8, idx: u8, disp: i32, src: u8) {
        self.emit(&[Self::rex(false, src, idx, base), 0x88]);
        self.emit_sib_disp32(src, base, idx, 0, disp);
    }

    fn setc_sib8(&mut self, base: u8, idx: u8, disp: i32) {
        self.emit(&[Self::rex(false, 0, idx, base), 0x0F, 0x92]);
        self.emit_sib_disp32(0, base, idx, 0, disp);
    }

    fn cmp_r_sib64(&mut self, reg: u8, base: u8, idx: u8, disp: i32) {
        self.emit(&[Self::rex(true, reg, idx, base), 0x3B]);
        self.emit_sib_disp32(reg, base, idx, 0, disp);
    }

    fn cmp_r8_sib8(&mut self, reg: u8, base: u8, idx: u8, disp: i32) {
        self.emit(&[Self::rex(false, reg, idx, base), 0x3A]);
        self.emit_sib_disp32(reg, base, idx, 0, disp);
    }

    fn jcc_fwd(&mut self, cc: u8) -> Patch {
        self.emit(&[0x0F, cc, 0, 0, 0, 0]);
        Patch { off: self.code.len() - 4 }
    }

    fn bind(&mut self, p: Patch) {
        let rel = (self.code.len() as i64) - ((p.off + 4) as i64);
        let rel32 = i32::try_from(rel).expect("branch offset fits i32");
        self.code[p.off..p.off + 4].copy_from_slice(&rel32.to_le_bytes());
    }

    fn jcc_back(&mut self, cc: u8, target: usize) {
        let rel = (target as i64) - ((self.code.len() + 6) as i64);
        let rel32 = i32::try_from(rel).expect("back branch fits i32");
        self.emit(&[0x0F, cc]);
        self.emit(&rel32.to_le_bytes());
    }

    fn jmp_back(&mut self, target: usize) {
        let rel = (target as i64) - ((self.code.len() + 5) as i64);
        let rel32 = i32::try_from(rel).expect("back jmp fits i32");
        self.code.push(0xE9);
        self.emit(&rel32.to_le_bytes());
    }

    /// Emits `vpxor ymm0, ymm0, ymm0` (`fill_ones=false`) or `vpcmpeqd ymm0, ymm0, ymm0` (`true`),
    /// fills `[base .. base + byte_len]` (multiple of 256) with AVX2 stores, and executes `vzeroupper`.
    fn emit_avx2_fill_mem(&mut self, base: u8, disp: i32, byte_len: i32, fill_ones: bool) {
        assert_eq!(byte_len % 256, 0);
        if fill_ones {
            self.emit(&[0xC5, 0xFD, 0x76, 0xC0]); // vpcmpeqd ymm0, ymm0, ymm0
        } else {
            self.emit(&[0xC5, 0xFD, 0xEF, 0xC0]); // vpxor ymm0, ymm0, ymm0
        }
        self.lea_base_disp(RAX, base, disp);
        self.lea_base_disp(R15, RAX, byte_len);
        let lp = self.pos();
        for off in (0..256).step_by(32) {
            // vmovdqu [rax + off], ymm0  (C5 FE 7F 80 disp32)
            self.emit(&[0xC5, 0xFE, 0x7F, 0x80]);
            self.emit(&(off as i32).to_le_bytes());
        }
        self.add_ri(RAX, 256);
        self.cmp_rr(RAX, R15);
        self.jcc_back(0x82, lp); // jb
        self.emit(&[0xC5, 0xF8, 0x77]); // vzeroupper
    }

    /// Emits `peq[a[i]] |= 1 << i` for `i = 0..len_reg` into `[rsp + 0..2048]`.
    /// Clobbers `rax, rcx, rdx`. Preserves `a_ptr`, `len_reg`.
    fn emit_build_peq(&mut self, a_ptr: u8, len_reg: u8) {
        self.emit_avx2_fill_mem(RSP, 0, 2048, false);
        self.xor_rr32(RCX, RCX); // i = 0
        self.mov_ri32_sext(RDX, 1); // bit = 1
        let lp = self.pos();
        self.movzx_r32_sib8(RAX, a_ptr, RCX, 0);
        self.or_sib_r(RSP, RAX, 3, 0, RDX); // peq[a[i]] |= bit
        self.add_rr(RDX, RDX); // bit <<= 1
        self.inc_r(RCX);
        self.cmp_rr(RCX, len_reg);
        self.jcc_back(0x82, lp); // jb
    }
}

/// Emits symmetry swap (`m <= n`) plus exact common-prefix and common-suffix trim.
/// Inputs: `rdi=a_ptr, rsi=a_len, rdx=b_ptr, rcx=b_len`.
/// If `m == 0` after trim: returns `n` directly (leaf fast-path) when `ret_n_on_empty`,
/// or `0` when `!ret_n_on_empty` (LCS base case).
fn emit_swap_and_trim(a: &mut Asm, trim_affix: bool) {
    // if rsi > rcx: swap (rdi, rdx) and (rsi, rcx)
    a.cmp_rr(RSI, RCX);
    let no_swap = a.jcc_fwd(0x86); // jbe
    a.xchg_rr(RDI, RDX);
    a.xchg_rr(RSI, RCX);
    a.bind(no_swap);

    if !trim_affix {
        a.test_rr(RSI, RSI);
        let non_empty = a.jcc_fwd(0x85); // jnz
        a.xor_rr32(RAX, RAX);
        a.ret();
        a.bind(non_empty);
        return;
    }

    // 8-byte common prefix trim
    let pfx8 = a.pos();
    a.cmp_ri(RSI, 8);
    let pfx1_entry = a.jcc_fwd(0x82); // jb
    a.mov_r_mem(RAX, RDI, 0);
    a.mov_r_mem(R8, RDX, 0);
    a.cmp_rr(RAX, R8);
    let pfx1_ne = a.jcc_fwd(0x85); // jne
    a.add_ri(RDI, 8);
    a.add_ri(RDX, 8);
    a.sub_ri(RSI, 8);
    a.sub_ri(RCX, 8);
    a.jmp_back(pfx8);

    // 1-byte common prefix trim
    a.bind(pfx1_entry);
    a.bind(pfx1_ne);
    let pfx1 = a.pos();
    a.test_rr(RSI, RSI);
    let ret_n_p = a.jcc_fwd(0x84); // jz
    a.movzx_r32_mem8(RAX, RDI, 0);
    a.movzx_r32_mem8(R8, RDX, 0);
    a.cmp_rr(RAX, R8);
    let sfx8_entry = a.jcc_fwd(0x85); // jne
    a.inc_r(RDI);
    a.inc_r(RDX);
    a.dec_r(RSI);
    a.dec_r(RCX);
    a.jmp_back(pfx1);

    // 8-byte common suffix trim
    a.bind(sfx8_entry);
    let sfx8 = a.pos();
    a.cmp_ri(RSI, 8);
    let sfx1_entry = a.jcc_fwd(0x82); // jb
    a.mov_r_sib(RAX, RDI, RSI, 0, -8);
    a.cmp_r_sib64(RAX, RDX, RCX, -8);
    let sfx1_ne = a.jcc_fwd(0x85); // jne
    a.sub_ri(RSI, 8);
    a.sub_ri(RCX, 8);
    a.jmp_back(sfx8);

    // 1-byte common suffix trim
    a.bind(sfx1_entry);
    a.bind(sfx1_ne);
    let sfx1 = a.pos();
    a.test_rr(RSI, RSI);
    let ret_n_s = a.jcc_fwd(0x84); // jz
    a.movzx_r32_sib8(RAX, RDI, RSI, -1);
    a.cmp_r8_sib8(RAX, RDX, RCX, -1);
    let done_trim = a.jcc_fwd(0x85); // jne
    a.dec_r(RSI);
    a.dec_r(RCX);
    a.jmp_back(sfx1);

    a.bind(ret_n_p);
    a.bind(ret_n_s);
    a.mov_rr(RAX, RCX);
    a.ret();

    a.bind(done_trim);
}

/// Generates raw `x86_64` machine code for Cubical-Agda-verified `Delta3` edit distance.
#[must_use]
pub fn emit_delta3_edit_distance_code() -> Vec<u8> {
    let mut a = Asm::default();
    emit_swap_and_trim(&mut a, true);

    // Branch to multi-word if m > 64.
    a.cmp_ri(RSI, 64);
    let multi_lbl = a.jcc_fwd(0x87); // ja

    // ==================== SINGLE-WORD FAST PATH (1 <= m <= 64, ANY n) ====================
    for r in [RBX, RBP, R12, R13, R14, R15] {
        a.push(r);
    }
    a.sub_ri(RSP, 2056); // 56 + 2056 = 2112 (16B aligned), [rsp..rsp+2048] = peq
    a.mov_rr(R12, RDX); // b_ptr
    a.mov_rr(R13, RDX);
    a.add_rr(R13, RCX); // b_end = b_ptr + n
    a.mov_rr(R14, RSI); // m (1..=64)
    a.emit_build_peq(RDI, R14);

    // Init Myers registers: r8=vp (-1), r9=vn (0), r10=score (m), r11=high_bit (1 << (m-1))
    a.mov_ri32_sext(R8, -1);
    a.xor_rr32(R9, R9);
    a.mov_rr(R10, R14);
    a.mov_ri32_sext(R11, 1);
    a.mov_rr(RCX, R14);
    a.dec_r(RCX);
    a.shl_r_cl(R11);

    let lp1 = a.pos();
    a.movzx_r32_mem8(RAX, R12, 0);
    a.mov_r_sib(RAX, RSP, RAX, 3, 0); // eq = peq[b[j]]
    a.mov_rr(RCX, RAX);
    a.or_rr(RCX, R9); // xv = eq | vn
    a.and_rr(RAX, R8); // eq & vp
    a.add_rr(RAX, R8); // (eq & vp) + vp  [64-cell carry-lookahead!]
    a.xor_rr(RAX, R8); // ((eq & vp) + vp) ^ vp
    a.or_rr(RAX, RCX); // d0
    a.mov_rr(RDX, RAX);
    a.or_rr(RDX, R8);
    a.not_r(RDX);
    a.or_rr(RDX, R9); // hp = vn | ~(d0 | vp)
    a.mov_rr(RSI, RAX);
    a.and_rr(RSI, R8); // hn = d0 & vp
    // score += ((hp & high_bit) != 0) - ((hn & high_bit) != 0)
    a.xor_rr32(RCX, RCX);
    a.test_rr(RDX, R11);
    a.setcc_r8(0x95, RCX); // setnz cl
    a.add_rr(R10, RCX);
    a.xor_rr32(RCX, RCX);
    a.test_rr(RSI, R11);
    a.setcc_r8(0x95, RCX); // setnz cl
    a.sub_rr(R10, RCX);
    // hp_s = (hp << 1) | 1; hn_s = hn << 1
    a.lea_2r_plus1(RDX, RDX);
    a.add_rr(RSI, RSI);
    // vp = hn_s | ~(d0 | hp_s); vn = d0 & hp_s
    a.mov_rr(R8, RAX);
    a.or_rr(R8, RDX);
    a.not_r(R8);
    a.or_rr(R8, RSI);
    a.mov_rr(R9, RAX);
    a.and_rr(R9, RDX);
    a.inc_r(R12);
    a.cmp_rr(R12, R13);
    a.jcc_back(0x82, lp1); // jb

    a.mov_rr(RAX, R10);
    a.add_ri(RSP, 2056);
    for r in [R15, R14, R13, R12, RBP, RBX] {
        a.pop(r);
    }
    a.ret();

    // ==================== MULTI-WORD STRIPE-MAJOR PATH (m > 64, n <= 4096) ====================
    a.bind(multi_lbl);
    a.cmp_ri(RCX, STACK_MULTIWORD_MAX_N as i32);
    let ok_mw = a.jcc_fwd(0x86); // jbe
    a.mov_ri32_sext(RAX, -1); // MULTIWORD_FALLBACK_SENTINEL
    a.ret();

    a.bind(ok_mw);
    for r in [RBX, RBP, R12, R13, R14, R15] {
        a.push(r);
    }
    // Stack frame: [0..2048]=peq, [2048..6144]=hc (u8[4096]),
    // [6144]=a_cur, [6152]=a_rem, [6160]=b_ptr, [6168]=b_len, [6176]=score.
    // Total 6184 B -> 56 + 6184 = 6240 (16B aligned). Touch guard page at +4096 and +0.
    a.sub_ri(RSP, 4096);
    a.mov_mem_r(RSP, 0, RAX);
    a.sub_ri(RSP, 2088);
    a.mov_mem_r(RSP, 0, RAX);

    a.mov_mem_r(RSP, 6144, RDI); // a_cur
    a.mov_mem_r(RSP, 6152, RSI); // a_rem = m
    a.mov_mem_r(RSP, 6160, RDX); // b_ptr
    a.mov_mem_r(RSP, 6168, RCX); // b_len = n
    a.mov_mem_r(RSP, 6176, RSI); // score = m

    // Init hc[0..n] = 1 (hp_in = 1, hn_in = 0). Fill 4096 B with 0x01010101 via loop.
    a.lea_base_disp(RBP, RSP, 2048); // rbp = &hc[0]
    a.xor_rr32(RAX, RAX);
    a.mov_ri32_sext(R8, 1);
    let init_hc = a.pos();
    a.mov_sib8_r8(RBP, RAX, 0, R8);
    a.inc_r(RAX);
    a.cmp_rr(RAX, RCX);
    a.jcc_back(0x82, init_hc);

    // Outer loop over 64-row stripes
    let stripe_lp = a.pos();
    a.mov_r_mem(RDI, RSP, 6144); // a_cur
    a.mov_r_mem(R14, RSP, 6152); // a_rem
    a.cmp_ri(R14, 64);
    let last_stripe_setup = a.jcc_fwd(0x86); // jbe -> blk_len = a_rem (last stripe!)
    a.mov_ri32_sext(R14, 64);
    a.bind(last_stripe_setup);

    // Build peq[256] for a_cur[0..blk_len]
    a.emit_build_peq(RDI, R14);

    // Advance a_cur += blk_len, a_rem -= blk_len
    a.mov_r_mem(RAX, RSP, 6144);
    a.add_rr(RAX, R14);
    a.mov_mem_r(RSP, 6144, RAX);
    a.mov_r_mem(RAX, RSP, 6152);
    a.sub_rr(RAX, R14);
    a.mov_mem_r(RSP, 6152, RAX); // new a_rem (== 0 iff last stripe!)

    // Inner loop setup: rbx=b_ptr, r13=b_len, r12=j=0, r8=vp=-1, r9=vn=0, rbp=&hc[0]
    a.mov_r_mem(RBX, RSP, 6160);
    a.mov_r_mem(R13, RSP, 6168);
    a.xor_rr32(R12, R12);
    a.mov_ri32_sext(R8, -1);
    a.xor_rr32(R9, R9);

    // Choose non-last vs last stripe loop so inner loop has ZERO branch on last-stripe!
    a.test_rr(RAX, RAX);
    let is_last_stripe = a.jcc_fwd(0x84); // jz

    // ---- Non-last stripe inner loop (updates hc[j] with (hp_out | (hn_out << 1))) ----
    let nl_lp = a.pos();
    a.movzx_r32_sib8(R10, RBP, R12, 0); // c = hc[j]
    a.mov_rr(R11, R10);
    a.and_ri(R10, 1); // hp_in
    a.shr_ri(R11, 1); // hn_in
    a.movzx_r32_sib8(RAX, RBX, R12, 0); // b[j]
    a.mov_r_sib(RAX, RSP, RAX, 3, 0); // eq = peq[b[j]]
    a.or_rr(RAX, R11); // x = eq | hn_in
    a.mov_rr(RCX, RAX);
    a.or_rr(RCX, R9); // x | vn
    a.and_rr(RAX, R8); // x & vp
    a.add_rr(RAX, R8); // (x & vp) + vp
    a.xor_rr(RAX, R8); // ((x & vp) + vp) ^ vp
    a.or_rr(RAX, RCX); // d0
    a.mov_rr(RDX, RAX);
    a.or_rr(RDX, R8);
    a.not_r(RDX);
    a.or_rr(RDX, R9); // hp
    a.mov_rr(RSI, RAX);
    a.and_rr(RSI, R8); // hn
    // Store hc[j] = ((hp >> 63) & 1) | (((hn >> 63) & 1) << 1)
    a.mov_rr(RCX, RDX);
    a.shr_ri(RCX, 63);
    a.mov_rr(RDI, RSI);
    a.shr_ri(RDI, 62);
    a.and_ri(RDI, 2);
    a.or_rr(RCX, RDI);
    a.mov_sib8_r8(RBP, R12, 0, RCX);
    // Shift & inject (hp_in, hn_in)
    a.add_rr(RDX, RDX);
    a.or_rr(RDX, R10); // hp_s = (hp << 1) | hp_in
    a.add_rr(RSI, RSI);
    a.or_rr(RSI, R11); // hn_s = (hn << 1) | hn_in
    a.mov_rr(R8, RAX);
    a.or_rr(R8, RDX);
    a.not_r(R8);
    a.or_rr(R8, RSI); // vp
    a.mov_rr(R9, RAX);
    a.and_rr(R9, RDX); // vn
    a.inc_r(R12);
    a.cmp_rr(R12, R13);
    a.jcc_back(0x82, nl_lp);
    a.jmp_back(stripe_lp);

    // ---- Final stripe inner loop (accumulates score at high_bit = 1 << (blk_len - 1)) ----
    a.bind(is_last_stripe);
    a.mov_ri32_sext(R15, 1);
    a.mov_rr(RCX, R14);
    a.dec_r(RCX);
    a.shl_r_cl(R15); // r15 = high_bit
    a.mov_r_mem(R14, RSP, 6176); // r14 = score

    let ls_lp = a.pos();
    a.movzx_r32_sib8(R10, RBP, R12, 0);
    a.mov_rr(R11, R10);
    a.and_ri(R10, 1); // hp_in
    a.shr_ri(R11, 1); // hn_in
    a.movzx_r32_sib8(RAX, RBX, R12, 0);
    a.mov_r_sib(RAX, RSP, RAX, 3, 0); // eq
    a.or_rr(RAX, R11); // x = eq | hn_in
    a.mov_rr(RCX, RAX);
    a.or_rr(RCX, R9);
    a.and_rr(RAX, R8);
    a.add_rr(RAX, R8);
    a.xor_rr(RAX, R8);
    a.or_rr(RAX, RCX); // d0
    a.mov_rr(RDX, RAX);
    a.or_rr(RDX, R8);
    a.not_r(RDX);
    a.or_rr(RDX, R9); // hp
    a.mov_rr(RSI, RAX);
    a.and_rr(RSI, R8); // hn
    a.xor_rr32(RCX, RCX);
    a.test_rr(RDX, R15);
    a.setcc_r8(0x95, RCX);
    a.add_rr(R14, RCX);
    a.xor_rr32(RCX, RCX);
    a.test_rr(RSI, R15);
    a.setcc_r8(0x95, RCX);
    a.sub_rr(R14, RCX);
    a.add_rr(RDX, RDX);
    a.or_rr(RDX, R10);
    a.add_rr(RSI, RSI);
    a.or_rr(RSI, R11);
    a.mov_rr(R8, RAX);
    a.or_rr(R8, RDX);
    a.not_r(R8);
    a.or_rr(R8, RSI);
    a.mov_rr(R9, RAX);
    a.and_rr(R9, RDX);
    a.inc_r(R12);
    a.cmp_rr(R12, R13);
    a.jcc_back(0x82, ls_lp);

    a.mov_rr(RAX, R14);
    a.add_ri(RSP, 6184);
    for r in [R15, R14, R13, R12, RBP, RBX] {
        a.pop(r);
    }
    a.ret();

    a.code
}

/// Generates raw `x86_64` machine code for Cubical-Agda-verified `Delta2` bit-parallel LCS.
/// Uses `BT` + `ADC` + `SETC` to compile `fullAddSum` / `fullAddCarry` directly to `CF`.
#[must_use]
pub fn emit_delta2_lcs_code() -> Vec<u8> {
    let mut a = Asm::default();
    emit_swap_and_trim(&mut a, false);

    a.cmp_ri(RSI, 64);
    let multi_lbl = a.jcc_fwd(0x87); // ja

    // ==================== SINGLE-WORD LCS FAST PATH (1 <= m <= 64, ANY n) ====================
    for r in [RBX, RBP, R12, R13, R14, R15] {
        a.push(r);
    }
    a.sub_ri(RSP, 2056);
    a.mov_rr(R12, RDX); // b_ptr
    a.mov_rr(R13, RDX);
    a.add_rr(R13, RCX); // b_end
    a.mov_rr(R14, RSI); // m
    a.emit_build_peq(RDI, R14);

    // r8 = V (init 0); inner 5-op carry-lookahead:
    //   invV = !V; u = invV & eq; s = invV + u; V = (!s) & (V | eq)
    a.xor_rr32(R8, R8);
    let lp1 = a.pos();
    a.movzx_r32_mem8(RAX, R12, 0);
    a.mov_r_sib(RAX, RSP, RAX, 3, 0); // eq = peq[b[j]]
    a.mov_rr(RCX, R8);
    a.not_r(RCX); // invV
    a.mov_rr(RDX, RCX);
    a.and_rr(RDX, RAX); // u = invV & eq
    a.add_rr(RCX, RDX); // s = invV + u
    a.not_r(RCX); // !s
    a.or_rr(RAX, R8); // V | eq
    a.and_rr(RCX, RAX); // V'
    a.mov_rr(R8, RCX);
    a.inc_r(R12);
    a.cmp_rr(R12, R13);
    a.jcc_back(0x82, lp1);

    // Mask active m bits before popcnt (exact when m < 64: top bits of V are 0 since eq[m..64]=0,
    // wait: invV has 1s in bits m..64, so (!s) is 0 there since (V|eq) is 0 in bits m..64!).
    a.popcnt_rr(RAX, R8);
    a.add_ri(RSP, 2056);
    for r in [R15, R14, R13, R12, RBP, RBX] {
        a.pop(r);
    }
    a.ret();

    // ==================== MULTI-WORD STRIPE-MAJOR LCS (m > 64, n <= 4096) ====================
    a.bind(multi_lbl);
    a.cmp_ri(RCX, STACK_MULTIWORD_MAX_N as i32);
    let ok_mw = a.jcc_fwd(0x86); // jbe
    a.mov_ri32_sext(RAX, -1);
    a.ret();

    a.bind(ok_mw);
    for r in [RBX, RBP, R12, R13, R14, R15] {
        a.push(r);
    }
    a.sub_ri(RSP, 4096);
    a.mov_mem_r(RSP, 0, RAX);
    a.sub_ri(RSP, 2088);
    a.mov_mem_r(RSP, 0, RAX);

    a.mov_mem_r(RSP, 6144, RDI); // a_cur
    a.mov_mem_r(RSP, 6152, RSI); // a_rem
    a.mov_mem_r(RSP, 6160, RDX); // b_ptr
    a.mov_mem_r(RSP, 6168, RCX); // b_len
    a.xor_rr32(RAX, RAX);
    a.mov_mem_r(RSP, 6176, RAX); // total_lcs = 0

    // Zero hc[0..4096] with AVX2
    a.emit_avx2_fill_mem(RSP, 2048, 4096, false);
    a.lea_base_disp(RBP, RSP, 2048); // rbp = &hc[0]

    let stripe_lp = a.pos();
    a.mov_r_mem(R14, RSP, 6152);
    a.test_rr(R14, R14);
    let done_all = a.jcc_fwd(0x84); // jz
    a.cmp_ri(R14, 64);
    let last_sz = a.jcc_fwd(0x86); // jbe
    a.mov_ri32_sext(R14, 64);
    a.bind(last_sz);

    a.mov_r_mem(RDI, RSP, 6144);
    a.emit_build_peq(RDI, R14);
    a.mov_r_mem(RAX, RSP, 6144);
    a.add_rr(RAX, R14);
    a.mov_mem_r(RSP, 6144, RAX);
    a.mov_r_mem(RAX, RSP, 6152);
    a.sub_rr(RAX, R14);
    a.mov_mem_r(RSP, 6152, RAX);

    a.mov_r_mem(RBX, RSP, 6160);
    a.mov_r_mem(R13, RSP, 6168);
    a.xor_rr32(R12, R12);
    a.xor_rr32(R8, R8); // V = 0

    let mw_lp = a.pos();
    a.movzx_r32_sib8(RAX, RBX, R12, 0);
    a.mov_r_sib(RAX, RSP, RAX, 3, 0); // eq = peq[b[j]]
    a.mov_rr(RCX, R8);
    a.not_r(RCX); // invV = !V
    a.mov_rr(RDX, RCX);
    a.and_rr(RDX, RAX); // u = invV & eq
    a.movzx_r32_sib8(R10, RBP, R12, 0); // h_in
    a.bt_ri(R10, 0); // CF = h_in
    a.adc_rr(RCX, RDX); // s = invV + u + CF, CF = h_out!
    a.setc_sib8(RBP, R12, 0); // hc[j] = CF
    a.not_r(RCX); // !s
    a.or_rr(RAX, R8); // V | eq
    a.and_rr(RCX, RAX); // V'
    a.mov_rr(R8, RCX);
    a.inc_r(R12);
    a.cmp_rr(R12, R13);
    a.jcc_back(0x82, mw_lp);

    // Mask active blk_len bits when blk_len < 64? Wait: V' = (!s) & (V | eq), and for all
    // bit positions >= blk_len, eq == 0 and V starts 0, so (V | eq) == 0 inductively!
    a.popcnt_rr(RAX, R8);
    a.mov_r_mem(RCX, RSP, 6176);
    a.add_rr(RCX, RAX);
    a.mov_mem_r(RSP, 6176, RCX);
    a.jmp_back(stripe_lp);

    a.bind(done_all);
    a.mov_r_mem(RAX, RSP, 6176);
    a.add_ri(RSP, 6184);
    for r in [R15, R14, R13, R12, RBP, RBX] {
        a.pop(r);
    }
    a.ret();

    a.code
}

/// Emits a standalone `ET_REL` `x86_64` ELF64 object exporting `sym_name` for `Delta3` edit distance.
pub fn emit_delta3_edit_distance_elf64(sym_name: &str) -> Result<(Vec<u8>, usize), DangerSignal> {
    let text = emit_delta3_edit_distance_code();
    let len = text.len();
    let elf = emit_elf64_object(
        EM_X86_64,
        &text,
        &[ElfSymbol {
            name: sym_name.to_owned(),
            offset: 0,
            size: len as u64,
        }],
        &[],
    )?;
    Ok((elf, len))
}

/// Emits a standalone `ET_REL` `x86_64` ELF64 object exporting `sym_name` for `Delta2` LCS.
pub fn emit_delta2_lcs_elf64(sym_name: &str) -> Result<(Vec<u8>, usize), DangerSignal> {
    let text = emit_delta2_lcs_code();
    let len = text.len();
    let elf = emit_elf64_object(
        EM_X86_64,
        &text,
        &[ElfSymbol {
            name: sym_name.to_owned(),
            offset: 0,
            size: len as u64,
        }],
        &[],
    )?;
    Ok((elf, len))
}
