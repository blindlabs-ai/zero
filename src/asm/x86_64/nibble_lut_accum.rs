//! Direct-to-metal `x86_64` AVX2 `vpshufb` ELF64 codegen for Cubical-Agda-verified
//! 4-Bit Nibble-LUT 32-Lane FastScan Accumulation (`agda/ZeroNibbleLutTransport.agda`).
//!
//! SysV AMD64 ABI (zero stack frame, zero callee-saved registers, zero `.rodata`,
//! overflow-free 256-pair chunk tiling for arbitrary `n_pairs: usize`):
//! ```c
//! void sym(const uint8_t *lut,     // rdi (32 * n_pairs bytes)
//!          const uint8_t *codes,   // rsi (32 * n_pairs bytes)
//!          size_t         n_pairs, // rdx
//!          uint32_t      *out)     // rcx (32 u32 accumulators = 128 bytes)
//! ```
//! Accumulates for each pair `k in 0..n_pairs` and `lane in 0..16`:
//! - `out[lane]      += lut[32*k + (codes[32*k + lane] & 0x0F)]
//!                    + lut[32*k + 16 + (codes[32*k + 16 + lane] & 0x0F)]`
//! - `out[16 + lane] += lut[32*k + (codes[32*k + lane] >> 4)]
//!                    + lut[32*k + 16 + (codes[32*k + 16 + lane] >> 4)]`

#![forbid(unsafe_code)]

use crate::asm::elf64::{ElfSymbol, emit_elf64_object};
use crate::ir::DangerSignal;
use crate::ir::util::EM_X86_64;

use super::encode::{RCX, RDI, RDX, RSI};

const R8: u8 = 8;
const R9: u8 = 9;
const R10: u8 = 10;

/// Maximum pairs accumulated per `u16` tile (`256 * 255 = 65,280 < 65,536`, zero overflow).
pub const NIBBLE_LUT_CHUNK_PAIRS: u32 = 256;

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

    fn emit(&mut self, b: &[u8]) {
        self.code.extend_from_slice(b);
    }

    fn rex(w: bool, r: u8, x: u8, b: u8) -> u8 {
        0x40 | (u8::from(w) << 3) | (((r >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1)
    }

    fn modrm(md: u8, reg: u8, rm: u8) -> u8 {
        ((md & 3) << 6) | ((reg & 7) << 3) | (rm & 7)
    }

    fn sib(scale: u8, idx: u8, base: u8) -> u8 {
        ((scale & 3) << 6) | ((idx & 7) << 3) | (base & 7)
    }

    fn vex3(&mut self, r: u8, x: u8, b: u8, mmmmm: u8, w: u8, vvvv: u8, l: u8, pp: u8) {
        let b1 = (((!r) & 1) << 7) | (((!x) & 1) << 6) | (((!b) & 1) << 5) | (mmmmm & 0x1F);
        let b2 = ((w & 1) << 7) | (((!vvvv) & 0xF) << 3) | ((l & 1) << 2) | (pp & 3);
        self.emit(&[0xC4, b1, b2]);
    }

    fn vzeroupper(&mut self) {
        self.emit(&[0xC5, 0xF8, 0x77]);
    }

    fn ret(&mut self) {
        self.code.push(0xC3);
    }

    fn test_rr(&mut self, a: u8, b: u8) {
        self.emit(&[Self::rex(true, b, 0, a), 0x85, Self::modrm(3, b, a)]);
    }

    fn mov_r64_imm32(&mut self, dst: u8, imm: u32) {
        let b = imm.to_le_bytes();
        self.emit(&[Self::rex(false, 0, 0, dst), 0xB8 | (dst & 7), b[0], b[1], b[2], b[3]]);
    }

    fn mov_rr(&mut self, dst: u8, src: u8) {
        self.emit(&[Self::rex(true, src, 0, dst), 0x89, Self::modrm(3, src, dst)]);
    }

    fn xor_r32_self(&mut self, r: u8) {
        let rex = Self::rex(false, r, 0, r);
        if rex != 0x40 {
            self.code.push(rex);
        }
        self.emit(&[0x31, Self::modrm(3, r, r)]);
    }

    fn shl_ri8(&mut self, r: u8, imm: u8) {
        self.emit(&[Self::rex(true, 0, 0, r), 0xC1, Self::modrm(3, 4, r), imm]);
    }

    fn add_ri8(&mut self, r: u8, imm: i8) {
        self.emit(&[Self::rex(true, 0, 0, r), 0x83, Self::modrm(3, 0, r), imm as u8]);
    }

    fn add_rr(&mut self, dst: u8, src: u8) {
        self.emit(&[Self::rex(true, src, 0, dst), 0x01, Self::modrm(3, src, dst)]);
    }

    fn sub_rr(&mut self, dst: u8, src: u8) {
        self.emit(&[Self::rex(true, src, 0, dst), 0x29, Self::modrm(3, src, dst)]);
    }

    fn cmp_rr(&mut self, a: u8, b: u8) {
        self.emit(&[Self::rex(true, b, 0, a), 0x39, Self::modrm(3, b, a)]);
    }

    fn cmovb_rr(&mut self, dst: u8, src: u8) {
        self.emit(&[Self::rex(true, dst, 0, src), 0x0F, 0x42, Self::modrm(3, dst, src)]);
    }

    fn jcc_rel32(&mut self, cc: u8) -> Patch {
        self.emit(&[0x0F, cc, 0, 0, 0, 0]);
        Patch { off: self.code.len() - 4 }
    }

    fn patch_here(&mut self, p: Patch) {
        let rel = (self.pos() as isize - (p.off as isize + 4)) as i32;
        self.code[p.off..p.off + 4].copy_from_slice(&rel.to_le_bytes());
    }

    fn jcc_back(&mut self, cc: u8, target: usize) {
        self.emit(&[0x0F, cc]);
        let rel = (target as isize - (self.pos() as isize + 4)) as i32;
        self.emit(&rel.to_le_bytes());
    }

    fn vpcmpeqd_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 1, 1);
        self.emit(&[0x76, Self::modrm(3, dst, s2)]);
    }

    fn vpxor_xmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 0, 1);
        self.emit(&[0xEF, Self::modrm(3, dst, s2)]);
    }

    fn vpsrlw_ymm_imm(&mut self, dst: u8, src: u8, imm: u8) {
        self.vex3(0, 0, src >> 3, 1, 0, dst, 1, 1);
        self.emit(&[0x71, Self::modrm(3, 2, src), imm]);
    }

    fn vpackuswb_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 1, 1);
        self.emit(&[0x67, Self::modrm(3, dst, s2)]);
    }

    fn vmovdqu_load_sib(&mut self, dst: u8, base: u8, idx: u8) {
        self.vex3(dst >> 3, idx >> 3, base >> 3, 1, 0, 0, 1, 2);
        self.emit(&[0x6F, Self::modrm(0, dst, 4), Self::sib(0, idx, base)]);
    }

    fn vmovdqu_load_disp(&mut self, dst: u8, base: u8, disp: i8) {
        self.vex3(dst >> 3, 0, base >> 3, 1, 0, 0, 1, 2);
        if disp == 0 {
            self.emit(&[0x6F, Self::modrm(0, dst, base)]);
        } else {
            self.emit(&[0x6F, Self::modrm(1, dst, base), disp as u8]);
        }
    }

    fn vmovdqu_store_disp(&mut self, base: u8, disp: i8, src: u8) {
        self.vex3(src >> 3, 0, base >> 3, 1, 0, 0, 1, 2);
        if disp == 0 {
            self.emit(&[0x7F, Self::modrm(0, src, base)]);
        } else {
            self.emit(&[0x7F, Self::modrm(1, src, base), disp as u8]);
        }
    }

    fn vpand_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 1, 1);
        self.emit(&[0xDB, Self::modrm(3, dst, s2)]);
    }

    fn vpshufb_ymm(&mut self, dst: u8, lut: u8, idx: u8) {
        self.vex3(dst >> 3, 0, idx >> 3, 2, 0, lut, 1, 1);
        self.emit(&[0x00, Self::modrm(3, dst, idx)]);
    }

    fn vpaddw_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 1, 1);
        self.emit(&[0xFD, Self::modrm(3, dst, s2)]);
    }

    fn vextracti128(&mut self, dst_xmm: u8, src_ymm: u8, imm: u8) {
        self.vex3(src_ymm >> 3, 0, dst_xmm >> 3, 3, 0, 0, 1, 1);
        self.emit(&[0x39, Self::modrm(3, src_ymm, dst_xmm), imm]);
    }

    fn vpunpcklwd_xmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 0, 1);
        self.emit(&[0x61, Self::modrm(3, dst, s2)]);
    }

    fn vpunpckhwd_xmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 0, 1);
        self.emit(&[0x69, Self::modrm(3, dst, s2)]);
    }

    fn vpmovzxwd_ymm(&mut self, dst_ymm: u8, src_xmm: u8) {
        self.vex3(dst_ymm >> 3, 0, src_xmm >> 3, 2, 0, 0, 1, 1);
        self.emit(&[0x33, Self::modrm(3, dst_ymm, src_xmm)]);
    }

    fn vpaddd_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 1, 1);
        self.emit(&[0xFE, Self::modrm(3, dst, s2)]);
    }

    fn emit_flush_16_lanes(&mut self, ev: u8, od: u8, off0: i8, off1: i8) {
        self.vextracti128(6, ev, 1);
        self.vextracti128(7, od, 1);
        // Lanes 0..7
        self.vpunpcklwd_xmm(8, ev, od);
        self.vpunpcklwd_xmm(9, 6, 7);
        self.vpmovzxwd_ymm(8, 8);
        self.vpmovzxwd_ymm(9, 9);
        self.vpaddd_ymm(8, 8, 9);
        self.vmovdqu_load_disp(10, RCX, off0);
        self.vpaddd_ymm(8, 8, 10);
        self.vmovdqu_store_disp(RCX, off0, 8);
        // Lanes 8..15
        self.vpunpckhwd_xmm(8, ev, od);
        self.vpunpckhwd_xmm(9, 6, 7);
        self.vpmovzxwd_ymm(8, 8);
        self.vpmovzxwd_ymm(9, 9);
        self.vpaddd_ymm(8, 8, 9);
        self.vmovdqu_load_disp(10, RCX, off1);
        self.vpaddd_ymm(8, 8, 10);
        self.vmovdqu_store_disp(RCX, off1, 8);
    }
}

/// Emits a standalone `x86_64` AVX2 `vpshufb` ELF64 `.o` implementing 32-lane 4-bit Nibble-LUT
/// accumulation with zero stack frame and overflow-free 256-pair chunking.
pub fn emit_nibble_lut32_accum_elf64(sym_name: &str) -> Result<(Vec<u8>, usize), DangerSignal> {
    let mut a = Asm::default();

    // if n_pairs == 0 { return; }
    a.test_rr(RDX, RDX);
    let p_done_early = a.jcc_rel32(0x84); // je .early_ret

    // Pure-register constants (zero .rodata): ymm4 = 0x0F*32, ymm5 = 0x00FF*16
    a.vpcmpeqd_ymm(4, 4, 4);
    a.vpsrlw_ymm_imm(5, 4, 8);
    a.vpsrlw_ymm_imm(4, 4, 12);
    a.vpackuswb_ymm(4, 4, 4);

    // Outer chunk loop: chunk = min(n_pairs, 256)
    let l_chunk = a.pos();
    a.mov_r64_imm32(R10, NIBBLE_LUT_CHUNK_PAIRS);
    a.cmp_rr(RDX, R10);
    a.cmovb_rr(R10, RDX);
    a.mov_rr(R9, R10);
    a.shl_ri8(R9, 5); // r9 = chunk * 32 bytes
    a.xor_r32_self(R8); // byte offset = 0

    // Zero 4 x 16-bit lane accumulators (ymm0=lo_ev, ymm1=lo_od, ymm2=hi_ev, ymm3=hi_od)
    a.vpxor_xmm(0, 0, 0);
    a.vpxor_xmm(1, 1, 1);
    a.vpxor_xmm(2, 2, 2);
    a.vpxor_xmm(3, 3, 3);

    // Tight inner AVX2 vpshufb + vpaddw loop (0 stack spills, 100% YMM resident)
    let l_inner = a.pos();
    a.vmovdqu_load_sib(6, RDI, R8);
    a.vmovdqu_load_sib(7, RSI, R8);
    a.vpand_ymm(8, 7, 4);
    a.vpsrlw_ymm_imm(9, 7, 4);
    a.vpand_ymm(9, 9, 4);
    a.vpshufb_ymm(8, 6, 8);
    a.vpshufb_ymm(9, 6, 9);
    a.vpand_ymm(10, 8, 5);
    a.vpaddw_ymm(0, 0, 10);
    a.vpsrlw_ymm_imm(8, 8, 8);
    a.vpaddw_ymm(1, 1, 8);
    a.vpand_ymm(10, 9, 5);
    a.vpaddw_ymm(2, 2, 10);
    a.vpsrlw_ymm_imm(9, 9, 8);
    a.vpaddw_ymm(3, 3, 9);
    a.add_ri8(R8, 32);
    a.cmp_rr(R8, R9);
    a.jcc_back(0x85, l_inner); // jne .inner

    // Flush 32 u16 lane sums into u32 out[0..32]
    a.emit_flush_16_lanes(0, 1, 0, 32);
    a.emit_flush_16_lanes(2, 3, 64, 96);

    // Advance lut/codes by r9 bytes and decrement n_pairs by chunk
    a.add_rr(RDI, R9);
    a.add_rr(RSI, R9);
    a.sub_rr(RDX, R10);
    a.jcc_back(0x85, l_chunk); // jne .chunk

    a.vzeroupper();
    a.patch_here(p_done_early);
    a.ret();

    let code_len = a.code.len();
    let syms = [ElfSymbol {
        name: sym_name.to_owned(),
        offset: 0,
        size: code_len as u64,
    }];
    let elf = emit_elf64_object(EM_X86_64, &a.code, &syms, &[])?;
    Ok((elf, code_len))
}
