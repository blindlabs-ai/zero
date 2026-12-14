//! Direct-to-metal `x86_64` AVX2+FMA ELF64 codegen for Cubical-Agda-verified
//! Unaligned Byte-Buffer Affine Stream Fusion (`agda/ZeroUnalignedAffineTransport.agda`).
//!
//! SysV AMD64 ABI (zero stack frame, zero callee-saved registers, 2x16-lane AVX2+FMA):
//! ```c
//! void sym(uint8_t       *dst_bytes,   // rdi (4 * n_elems bytes, unaligned OK)
//!          const uint8_t *src_a_bytes, // rsi (4 * n_elems bytes, unaligned OK)
//!          const uint8_t *src_b_bytes, // rdx (4 * n_elems bytes, unaligned OK)
//!          size_t         n_elems,     // rcx
//!          float          alpha,       // xmm0
//!          float          beta)        // xmm1
//! ```
//! Computes `dst_f32[i] = src_a_f32[i] * alpha + src_b_f32[i] * beta` directly
//! across raw little-endian byte slices using `vmovups` + `vmulps` + `vfmadd231ps`.

#![forbid(unsafe_code)]

use crate::asm::elf64::{ElfSymbol, emit_elf64_object};
use crate::ir::DangerSignal;
use crate::ir::util::EM_X86_64;

use super::encode::{RCX, RDI, RDX, RSI};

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

    fn add_ri8(&mut self, r: u8, imm: i8) {
        self.emit(&[Self::rex(true, 0, 0, r), 0x83, Self::modrm(3, 0, r), imm as u8]);
    }

    fn sub_ri8(&mut self, r: u8, imm: i8) {
        self.emit(&[Self::rex(true, 0, 0, r), 0x83, Self::modrm(3, 5, r), imm as u8]);
    }

    fn cmp_ri8(&mut self, r: u8, imm: i8) {
        self.emit(&[Self::rex(true, 0, 0, r), 0x83, Self::modrm(3, 7, r), imm as u8]);
    }

    fn test_rr(&mut self, a: u8, b: u8) {
        self.emit(&[Self::rex(true, b, 0, a), 0x85, Self::modrm(3, b, a)]);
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

    fn vbroadcastss_ymm(&mut self, dst: u8, src: u8) {
        self.vex3(dst >> 3, 0, src >> 3, 2, 0, 0, 1, 1);
        self.emit(&[0x18, Self::modrm(3, dst, src)]);
    }

    fn vmovups_load(&mut self, dst: u8, base: u8, disp: i8) {
        self.vex3(dst >> 3, 0, base >> 3, 1, 0, 0, 1, 0);
        if disp == 0 {
            self.emit(&[0x10, Self::modrm(0, dst, base)]);
        } else {
            self.emit(&[0x10, Self::modrm(1, dst, base), disp as u8]);
        }
    }

    fn vmovups_store(&mut self, base: u8, disp: i8, src: u8) {
        self.vex3(src >> 3, 0, base >> 3, 1, 0, 0, 1, 0);
        if disp == 0 {
            self.emit(&[0x11, Self::modrm(0, src, base)]);
        } else {
            self.emit(&[0x11, Self::modrm(1, src, base), disp as u8]);
        }
    }

    fn vmulps(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 1, 0);
        self.emit(&[0x59, Self::modrm(3, dst, s2)]);
    }

    fn vfmadd231ps(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 2, 0, s1, 1, 1);
        self.emit(&[0xB8, Self::modrm(3, dst, s2)]);
    }

    fn vmovss_load(&mut self, dst: u8, base: u8) {
        self.vex3(dst >> 3, 0, base >> 3, 1, 0, 0, 0, 2);
        self.emit(&[0x10, Self::modrm(0, dst, base)]);
    }

    fn vmovss_store(&mut self, base: u8, src: u8) {
        self.vex3(src >> 3, 0, base >> 3, 1, 0, 0, 0, 2);
        self.emit(&[0x11, Self::modrm(0, src, base)]);
    }

    fn vmulss(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 0, 2);
        self.emit(&[0x59, Self::modrm(3, dst, s2)]);
    }

    fn vfmadd231ss(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 2, 0, s1, 0, 1);
        self.emit(&[0xB9, Self::modrm(3, dst, s2)]);
    }
}

/// Emits a standalone `x86_64` AVX2+FMA `ELF64` (`ET_REL`) object implementing
/// 2x16-lane unaligned little-endian `f32` affine stream fusion:
/// `dst[i] = src_a[i] * alpha + src_b[i] * beta`.
pub fn emit_unaligned_affine_f32_elf64(
    sym_name: &str,
) -> Result<(Vec<u8>, usize), DangerSignal> {
    let mut a = Asm::default();

    // ymm2 = [alpha; 8], ymm3 = [beta; 8]
    a.vbroadcastss_ymm(2, 0);
    a.vbroadcastss_ymm(3, 1);

    // 16-lane (64-byte) dual-pipe main loop
    a.cmp_ri8(RCX, 16);
    let j_chk8 = a.jcc_rel32(0x82); // jb (< 16)
    let loop16 = a.pos();
    a.vmovups_load(0, RSI, 0);
    a.vmovups_load(4, RSI, 32);
    a.vmovups_load(1, RDX, 0);
    a.vmovups_load(5, RDX, 32);
    a.vmulps(0, 0, 2);
    a.vmulps(4, 4, 2);
    a.vfmadd231ps(0, 1, 3);
    a.vfmadd231ps(4, 5, 3);
    a.vmovups_store(RDI, 0, 0);
    a.vmovups_store(RDI, 32, 4);
    a.add_ri8(RSI, 64);
    a.add_ri8(RDX, 64);
    a.add_ri8(RDI, 64);
    a.sub_ri8(RCX, 16);
    a.cmp_ri8(RCX, 16);
    a.jcc_back(0x83, loop16); // jae (>= 16)

    // 8-lane (32-byte) step
    a.patch_here(j_chk8);
    a.cmp_ri8(RCX, 8);
    let j_tail = a.jcc_rel32(0x82); // jb (< 8)
    a.vmovups_load(0, RSI, 0);
    a.vmovups_load(1, RDX, 0);
    a.vmulps(0, 0, 2);
    a.vfmadd231ps(0, 1, 3);
    a.vmovups_store(RDI, 0, 0);
    a.add_ri8(RSI, 32);
    a.add_ri8(RDX, 32);
    a.add_ri8(RDI, 32);
    a.sub_ri8(RCX, 8);

    // Scalar tail (0..7 elements)
    a.patch_here(j_tail);
    a.test_rr(RCX, RCX);
    let j_done = a.jcc_rel32(0x84); // jz
    let loop1 = a.pos();
    a.vmovss_load(0, RSI);
    a.vmovss_load(1, RDX);
    a.vmulss(0, 0, 2);
    a.vfmadd231ss(0, 1, 3);
    a.vmovss_store(RDI, 0);
    a.add_ri8(RSI, 4);
    a.add_ri8(RDX, 4);
    a.add_ri8(RDI, 4);
    a.sub_ri8(RCX, 1);
    a.jcc_back(0x85, loop1); // jnz

    a.patch_here(j_done);
    a.vzeroupper();
    a.ret();

    let code_len = a.code.len();
    let sym = ElfSymbol {
        name: sym_name.to_owned(),
        offset: 0,
        size: code_len as u64,
    };
    let elf = emit_elf64_object(EM_X86_64, &a.code, &[sym], &[])?;
    Ok((elf, code_len))
}
