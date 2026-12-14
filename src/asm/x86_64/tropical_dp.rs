//! Direct-to-metal `x86_64` AVX2 ELF64 codegen for Cubical-Agda-verified
//! Tropical `(max, +)` 1D Column DP Prefix-Scan Transport
//! (`agda/ZeroTropicalDpTransport.agda`).
//!
//! SysV AMD64 ABI (5 GP register arguments, zero stack arguments):
//! ```c
//! struct ZeroTropicalParams {
//!     const uint32_t *prev_runs; // +0
//!     uint32_t       *cur_runs;  // +8
//!     const double   *lut_ptr;   // +16
//!     double          c_ins;     // +24
//!     double          c_del;     // +32
//!     uint32_t        new_char;  // +40
//!     uint32_t        max_exp;   // +44
//!     uint32_t        run_shift; // +48
//!     uint32_t        _pad;      // +52
//! };
//! void sym(const uint32_t *old_ptr,     // rdi: old[0..n]
//!          const double   *prev_scores, // rsi: prev[0..=n]
//!          double         *cur_scores,  // rdx: cur[0..=n], cur[0] initialized
//!          size_t          n,           // rcx: old.len()
//!          const ZeroTropicalParams *p) // r8
//! ```
//!
//! Eliminates:
//! 1. IEEE-754 `f64::max` (`maxNum`) NaN-check branches (75.5% of stock CPU) via
//!    branchless hardware `vmaxpd` / `vmaxsd` (certified NaN-free in Cubical Agda).
//! 2. Separate `cur_runs.fill(0)` memory pass by fusing `vmovdqu zero` stores.
//! 3. Loop-carried `cur[i-1]` dependency via 4-lane Kogge-Stone tropical prefix scan
//!    (`vperm2f128` + `vshufpd` + `vaddpd` + `vmaxpd` + `vpermq`).
//! 4. Runtime `f64::powi` (`__powidf2`) via O(1) hoisted LUT lookup on rare match lanes.

#![forbid(unsafe_code)]

use crate::asm::elf64::{ElfSymbol, emit_elf64_object};
use crate::ir::DangerSignal;
use crate::ir::util::EM_X86_64;

use super::encode::{RAX, RBP, RBX, RCX, RDI, RDX, RSI, RSP, R8, R9, R10, R11, R12, R13, R14, R15};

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

    fn vzeroupper(&mut self) {
        self.emit(&[0xC5, 0xF8, 0x77]);
    }

    fn sub_rsp_imm8(&mut self, imm: u8) {
        self.emit(&[0x48, 0x83, 0xEC, imm]);
    }

    fn add_rsp_imm8(&mut self, imm: u8) {
        self.emit(&[0x48, 0x83, 0xC4, imm]);
    }

    fn mov_rr(&mut self, dst: u8, src: u8) {
        self.emit(&[Self::rex(true, src, 0, dst), 0x89, Self::modrm(3, src, dst)]);
    }

    fn mov_ri64(&mut self, dst: u8, imm: u64) {
        self.emit(&[Self::rex(true, 0, 0, dst), 0xB8 + (dst & 7)]);
        self.emit(&imm.to_le_bytes());
    }

    fn mov_rm_disp8(&mut self, dst: u8, base: u8, disp: i8, w64: bool) {
        let rex = Self::rex(w64, dst, 0, base);
        if w64 || dst >= 8 || base >= 8 {
            self.code.push(rex);
        }
        self.code.push(0x8B);
        if (base & 7) == 4 {
            self.emit(&[Self::modrm(1, dst, 4), Self::sib(0, 4, 4), disp as u8]);
        } else {
            self.emit(&[Self::modrm(1, dst, base), disp as u8]);
        }
    }

    fn mov_mr_disp8(&mut self, base: u8, disp: i8, src: u8, w64: bool) {
        let rex = Self::rex(w64, src, 0, base);
        if w64 || src >= 8 || base >= 8 {
            self.code.push(rex);
        }
        self.code.push(0x89);
        if (base & 7) == 4 {
            self.emit(&[Self::modrm(1, src, 4), Self::sib(0, 4, 4), disp as u8]);
        } else {
            self.emit(&[Self::modrm(1, src, base), disp as u8]);
        }
    }

    fn mov_rm_sib(&mut self, dst: u8, base: u8, idx: u8, scale: u8, disp: i8, w64: bool) {
        let rex = Self::rex(w64, dst, idx, base);
        if w64 || dst >= 8 || idx >= 8 || base >= 8 {
            self.code.push(rex);
        }
        self.code.push(0x8B);
        self.emit(&[Self::modrm(1, dst, 4), Self::sib(scale, idx, base), disp as u8]);
    }

    fn mov_mr_sib(&mut self, base: u8, idx: u8, scale: u8, disp: i8, src: u8, w64: bool) {
        let rex = Self::rex(w64, src, idx, base);
        if w64 || src >= 8 || idx >= 8 || base >= 8 {
            self.code.push(rex);
        }
        self.code.push(0x89);
        self.emit(&[Self::modrm(1, src, 4), Self::sib(scale, idx, base), disp as u8]);
    }

    fn xor_r32(&mut self, r: u8) {
        if r >= 8 {
            self.code.push(Self::rex(false, r, 0, r));
        }
        self.emit(&[0x31, Self::modrm(3, r, r)]);
    }

    fn add_ri8(&mut self, r: u8, imm: i8, w64: bool) {
        if w64 || r >= 8 {
            self.code.push(Self::rex(w64, 0, 0, r));
        }
        self.emit(&[0x83, Self::modrm(3, 0, r), imm as u8]);
    }

    fn sub_ri8(&mut self, r: u8, imm: i8) {
        self.emit(&[Self::rex(true, 0, 0, r), 0x83, Self::modrm(3, 5, r), imm as u8]);
    }

    fn cmp_rr(&mut self, a: u8, b: u8, w64: bool) {
        if w64 || a >= 8 || b >= 8 {
            self.code.push(Self::rex(w64, b, 0, a));
        }
        self.emit(&[0x39, Self::modrm(3, b, a)]);
    }

    fn cmp_ri8(&mut self, r: u8, imm: i8, w64: bool) {
        if w64 || r >= 8 {
            self.code.push(Self::rex(w64, 0, 0, r));
        }
        self.emit(&[0x83, Self::modrm(3, 7, r), imm as u8]);
    }

    fn test_rr(&mut self, a: u8, b: u8) {
        self.emit(&[Self::rex(true, b, 0, a), 0x85, Self::modrm(3, b, a)]);
    }

    fn test_r32_imm32(&mut self, r: u8, imm: u32) {
        if r >= 8 {
            self.code.push(Self::rex(false, 0, 0, r));
        }
        self.emit(&[0xF7, Self::modrm(3, 0, r)]);
        self.emit(&imm.to_le_bytes());
    }

    fn shr_r32_cl(&mut self, r: u8) {
        if r >= 8 {
            self.code.push(Self::rex(false, 0, 0, r));
        }
        self.emit(&[0xD3, Self::modrm(3, 5, r)]);
    }

    fn cmova_r32(&mut self, dst: u8, src: u8) {
        if dst >= 8 || src >= 8 {
            self.code.push(Self::rex(false, dst, 0, src));
        }
        self.emit(&[0x0F, 0x47, Self::modrm(3, dst, src)]);
    }

    fn jcc_rel32(&mut self, cc: u8) -> Patch {
        self.emit(&[0x0F, cc, 0, 0, 0, 0]);
        Patch { off: self.code.len() - 4 }
    }

    fn jmp_rel32(&mut self) -> Patch {
        self.emit(&[0xE9, 0, 0, 0, 0]);
        Patch { off: self.code.len() - 4 }
    }

    fn patch_here(&mut self, p: Patch) {
        let rel = (self.pos() as isize - (p.off as isize + 4)) as i32;
        self.code[p.off..p.off + 4].copy_from_slice(&rel.to_le_bytes());
    }

    fn jmp_back(&mut self, target: usize) {
        self.code.push(0xE9);
        let rel = (target as isize - (self.pos() as isize + 4)) as i32;
        self.emit(&rel.to_le_bytes());
    }

    fn jcc_back(&mut self, cc: u8, target: usize) {
        self.emit(&[0x0F, cc]);
        let rel = (target as isize - (self.pos() as isize + 4)) as i32;
        self.emit(&rel.to_le_bytes());
    }

    // ---- AVX2 VEX helpers ----
    fn emit_mem_disp8(&mut self, reg: u8, base: u8, disp: i8) {
        if (base & 7) == 4 {
            self.emit(&[Self::modrm(1, reg, 4), Self::sib(0, 4, 4), disp as u8]);
        } else {
            self.emit(&[Self::modrm(1, reg, base), disp as u8]);
        }
    }

    fn emit_mem_sib(&mut self, reg: u8, base: u8, idx: u8, scale: u8, disp: i8) {
        self.emit(&[Self::modrm(1, reg, 4), Self::sib(scale, idx, base), disp as u8]);
    }

    fn vpxor_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 1, 1);
        self.emit(&[0xEF, Self::modrm(3, dst, s2)]);
    }

    fn vbroadcastsd_mem(&mut self, dst: u8, base: u8, disp: i8) {
        self.vex3(dst >> 3, 0, base >> 3, 2, 0, 0, 1, 1);
        self.code.push(0x19);
        self.emit_mem_disp8(dst, base, disp);
    }

    fn vmovd_load_mem(&mut self, dst: u8, base: u8, disp: i8) {
        self.vex3(dst >> 3, 0, base >> 3, 1, 0, 0, 0, 1);
        self.code.push(0x6E);
        self.emit_mem_disp8(dst, base, disp);
    }

    fn vpbroadcastd_xmm(&mut self, dst: u8, src: u8) {
        self.vex3(dst >> 3, 0, src >> 3, 2, 0, 0, 0, 1);
        self.emit(&[0x58, Self::modrm(3, dst, src)]);
    }

    fn vmovdqu_xmm_load_sib(&mut self, dst: u8, base: u8, idx: u8, scale: u8, disp: i8) {
        self.vex3(dst >> 3, idx >> 3, base >> 3, 1, 0, 0, 0, 2);
        self.code.push(0x6F);
        self.emit_mem_sib(dst, base, idx, scale, disp);
    }

    fn vmovdqu_xmm_store_sib(&mut self, base: u8, idx: u8, scale: u8, disp: i8, src: u8) {
        self.vex3(src >> 3, idx >> 3, base >> 3, 1, 0, 0, 0, 2);
        self.code.push(0x7F);
        self.emit_mem_sib(src, base, idx, scale, disp);
    }

    fn vpcmpeqd_xmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 0, 1);
        self.emit(&[0x76, Self::modrm(3, dst, s2)]);
    }

    fn vptest_xmm(&mut self, a: u8, b: u8) {
        self.vex3(a >> 3, 0, b >> 3, 2, 0, 0, 0, 1);
        self.emit(&[0x17, Self::modrm(3, a, b)]);
    }

    fn vpmovmskb_r32_xmm(&mut self, dst_gp: u8, src_xmm: u8) {
        self.vex3(dst_gp >> 3, 0, src_xmm >> 3, 1, 0, 0, 0, 1);
        self.emit(&[0xD7, Self::modrm(3, dst_gp, src_xmm)]);
    }

    fn vmovupd_load_sib(&mut self, dst: u8, base: u8, idx: u8, scale: u8, disp: i8) {
        self.vex3(dst >> 3, idx >> 3, base >> 3, 1, 0, 0, 1, 1);
        self.code.push(0x10);
        self.emit_mem_sib(dst, base, idx, scale, disp);
    }

    fn vmovupd_store_sib(&mut self, base: u8, idx: u8, scale: u8, disp: i8, src: u8) {
        self.vex3(src >> 3, idx >> 3, base >> 3, 1, 0, 0, 1, 1);
        self.code.push(0x11);
        self.emit_mem_sib(src, base, idx, scale, disp);
    }

    fn vmovsd_load_sib(&mut self, dst: u8, base: u8, idx: u8, scale: u8, disp: i8) {
        self.vex3(dst >> 3, idx >> 3, base >> 3, 1, 0, 0, 0, 3);
        self.code.push(0x10);
        self.emit_mem_sib(dst, base, idx, scale, disp);
    }

    fn vmovsd_store_sib(&mut self, base: u8, idx: u8, scale: u8, disp: i8, src: u8) {
        self.vex3(src >> 3, idx >> 3, base >> 3, 1, 0, 0, 0, 3);
        self.code.push(0x11);
        self.emit_mem_sib(src, base, idx, scale, disp);
    }

    fn vaddpd(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 1, 1);
        self.emit(&[0x58, Self::modrm(3, dst, s2)]);
    }

    fn vmaxpd(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 1, 1);
        self.emit(&[0x5F, Self::modrm(3, dst, s2)]);
    }

    fn vaddsd(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 0, 3);
        self.emit(&[0x58, Self::modrm(3, dst, s2)]);
    }

    fn vmaxsd(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 0, 3);
        self.emit(&[0x5F, Self::modrm(3, dst, s2)]);
    }

    fn vperm2f128(&mut self, dst: u8, s1: u8, s2: u8, imm: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 3, 0, s1, 1, 1);
        self.emit(&[0x06, Self::modrm(3, dst, s2), imm]);
    }

    fn vshufpd(&mut self, dst: u8, s1: u8, s2: u8, imm: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 1, 1);
        self.emit(&[0xC6, Self::modrm(3, dst, s2), imm]);
    }

    fn vpermq(&mut self, dst: u8, src: u8, imm: u8) {
        self.vex3(dst >> 3, 0, src >> 3, 3, 1, 0, 1, 1);
        self.emit(&[0x00, Self::modrm(3, dst, src), imm]);
    }

    fn vunpcklpd_xmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 1, 0, s1, 0, 1);
        self.emit(&[0x14, Self::modrm(3, dst, s2)]);
    }

    fn vinsertf128(&mut self, dst: u8, s1: u8, s2: u8, imm: u8) {
        self.vex3(dst >> 3, 0, s2 >> 3, 3, 0, s1, 1, 1);
        self.emit(&[0x18, Self::modrm(3, dst, s2), imm]);
    }
}

/// Emits a standalone `x86_64` AVX2 `ELF64` (`ET_REL`) object implementing
/// Cubical-Agda-verified Tropical `(max, +)` 1D Column DP Prefix-Scan.
pub fn emit_tropical_max_plus_dp_elf64(
    sym_name: &str,
) -> Result<(Vec<u8>, usize), DangerSignal> {
    let mut a = Asm::default();

    // Save callee-saved GP registers used for persistent pointers & limits:
    // rbx=prev_runs, rbp=cur_runs, r12=lut_ptr, r13=n, r14=max_exp(u32), r15=new_char(u32)
    a.push(RBX);
    a.push(RBP);
    a.push(R12);
    a.push(R13);
    a.push(R14);
    a.push(R15);
    // Reserve 48 bytes stack scratch: [rsp+0..32] = b[0..4], [rsp+32..40] = -inf const
    a.sub_rsp_imm8(48);

    // Load struct ZeroTropicalParams fields from r8:
    a.mov_rm_disp8(RBX, R8, 0, true); // prev_runs
    a.mov_rm_disp8(RBP, R8, 8, true); // cur_runs
    a.mov_rm_disp8(R12, R8, 16, true); // lut_ptr
    a.mov_rr(R13, RCX); // r13 = n
    a.mov_rm_disp8(R15, R8, 40, false); // r15d = new_char
    a.mov_rm_disp8(R14, R8, 44, false); // r14d = max_exp
    a.mov_rm_disp8(RCX, R8, 48, false); // ecx  = run_shift (cl used by shr!)

    // Always write cur_runs[0] = 0 so caller can elide `cur_runs.fill(0)` safely.
    a.xor_r32(RAX);
    a.mov_mr_disp8(RBP, 0, RAX, false);

    // If n == 0, return immediately.
    a.test_rr(R13, R13);
    let j_done_empty = a.jcc_rel32(0x84); // jz

    // Build constant YMM registers (zero .rodata relocations!):
    // ymm15 = [c_ins; 4]
    a.vbroadcastsd_mem(15, R8, 24);
    // ymm13 = [c_del; 4]
    a.vbroadcastsd_mem(13, R8, 32);
    // ymm12 = [2*c_del; 4]
    a.vaddpd(12, 13, 13);
    // ymm11 = [d, 2d, 3d, 4d]:
    //   xmm0 = d, xmm1 = 2d -> xmm2 = [d, 2d]
    //   xmm3 = 3d, xmm4 = 4d -> xmm5 = [3d, 4d]
    //   ymm11 = insertf128(ymm2, xmm5, 1)
    a.vaddsd(3, 12, 13); // xmm3 = 3d
    a.vaddsd(4, 12, 12); // xmm4 = 4d
    a.vunpcklpd_xmm(2, 13, 12); // xmm2 = [d, 2d]
    a.vunpcklpd_xmm(5, 3, 4); // xmm5 = [3d, 4d]
    a.vinsertf128(11, 2, 5, 1); // ymm11 = [d, 2d, 3d, 4d]

    // ymm14 = [-inf; 4]
    a.mov_ri64(RAX, 0xFFF0_0000_0000_0000);
    a.mov_mr_disp8(RSP, 32, RAX, true);
    a.vbroadcastsd_mem(14, RSP, 32);

    // xmm10 = [new_char; 4] (u32 lanes)
    a.vmovd_load_mem(10, R8, 40);
    a.vpbroadcastd_xmm(10, 10);

    // ymm9 = 0
    a.vpxor_ymm(9, 9, 9);

    // ymm8 = [cur_scores[0]; 4] (initial c_prev!)
    a.vbroadcastsd_mem(8, RDX, 0);

    // r9 = i (starts at 1); r10 = n_vec_limit = (n >= 4) ? n - 3 : 0
    // Loop processes i, i+1, i+2, i+3 while i <= n - 3 (i.e. i + 3 <= n).
    a.mov_ri64(R9, 1);
    a.cmp_ri8(R13, 4, true);
    let j_tail_only = a.jcc_rel32(0x82); // jb (< 4)

    a.mov_rr(R10, R13);
    a.sub_ri8(R10, 3); // r10 = n - 3

    let vec_loop = a.pos();
    // 1. Check 4 old chars: old[i-1..i+3] == new_char
    a.vmovdqu_xmm_load_sib(0, RDI, R9, 2, -4); // [rdi + 4*r9 - 4]
    a.vpcmpeqd_xmm(0, 0, 10);
    // Zero cur_runs[i..i+4] unconditionally (1 store fuses fill(0) on BOTH fast & match paths!)
    a.vmovdqu_xmm_store_sib(RBP, R9, 2, 0, 9);
    // Load prev_scores[i..i+4] + c_ins -> ymm1
    a.vmovupd_load_sib(1, RSI, R9, 3, 0);
    a.vaddpd(1, 1, 15);
    a.vptest_xmm(0, 0);
    let j_match = a.jcc_rel32(0x85); // jnz -> rare match path

    // 2. Fast-path & post-match rejoin: 4-lane Kogge-Stone Tropical (max, +) Prefix Scan
    let kogge_join = a.pos();
    // Stage 1 (shift-1 + d): ymm2 = [-inf, -inf, b0, b1]; ymm3 = [-inf, b0, b1, b2]
    a.vperm2f128(2, 14, 1, 0x20);
    a.vshufpd(3, 2, 1, 0x05);
    a.vaddpd(3, 3, 13);
    a.vmaxpd(1, 1, 3); // t1
    // Stage 2 (shift-2 + 2d): ymm2 = [-inf, -inf, t1_0, t1_1]
    a.vperm2f128(2, 14, 1, 0x20);
    a.vaddpd(2, 2, 12);
    a.vmaxpd(1, 1, 2); // t2
    // Stage 3 (carry c_prev + [d, 2d, 3d, 4d]):
    a.vaddpd(4, 8, 11);
    a.vmaxpd(1, 1, 4); // [c0, c1, c2, c3]
    // Store cur_scores[i..i+4] & broadcast c3 -> ymm8
    a.vmovupd_store_sib(RDX, R9, 3, 0, 1);
    a.vpermq(8, 1, 0xFF);

    a.add_ri8(R9, 4, true);
    a.cmp_rr(R9, R10, true);
    a.jcc_back(0x86, vec_loop); // jbe (r9 <= n - 3)
    let j_to_tail = a.jmp_rel32();

    // ---- Rare Match Path (at least 1 of 4 chars matched new_char) ----
    // Zero-STLF pure-register packing: keep `ymm1` (`b[0..4]`) in registers,
    // accumulate `eq[0..4]` into `xmm2..xmm5` (initialized to `-inf`), then
    // pack via `vunpcklpd` + `vinsertf128` + `vmaxpd` (0 stack stores/loads!).
    a.patch_here(j_match);
    a.vpmovmskb_r32_xmm(R11, 0); // r11d bit 4*k set iff lane k matched
    a.vmaxsd(2, 14, 14);
    a.vmaxsd(3, 14, 14);
    a.vmaxsd(4, 14, 14);
    a.vmaxsd(5, 14, 14);
    for lane in 0u8..4 {
        let dst_xmm = 2 + lane;
        let bit_mask = 1u32 << (lane * 4);
        a.test_r32_imm32(R11, bit_mask);
        let j_skip = a.jcc_rel32(0x84); // jz
        let disp_prev_run = (lane as i8) * 4 - 4; // (i - 1 + lane) * 4
        let disp_cur_run = (lane as i8) * 4; // (i + lane) * 4
        let disp_prev_sc = (lane as i8) * 8 - 8; // (i - 1 + lane) * 8
        // eax = prev_runs[i - 1 + lane] + 1
        a.mov_rm_sib(RAX, RBX, R9, 2, disp_prev_run, false);
        a.add_ri8(RAX, 1, false);
        // cur_runs[i + lane] = eax
        a.mov_mr_sib(RBP, R9, 2, disp_cur_run, RAX, false);
        // eax = min(eax >> cl, r14d)
        a.shr_r32_cl(RAX);
        a.cmp_rr(RAX, R14, false);
        a.cmova_r32(RAX, R14);
        // dst_xmm = prev_scores[i - 1 + lane] + lut[rax]
        a.vmovsd_load_sib(dst_xmm, RSI, R9, 3, disp_prev_sc);
        a.vmovsd_load_sib(6, R12, RAX, 3, 0);
        a.vaddsd(dst_xmm, dst_xmm, 6);
        a.patch_here(j_skip);
    }
    a.vunpcklpd_xmm(2, 2, 3); // xmm2 = [eq0, eq1]
    a.vunpcklpd_xmm(4, 4, 5); // xmm4 = [eq2, eq3]
    a.vinsertf128(2, 2, 4, 1); // ymm2 = [eq0, eq1, eq2, eq3]
    a.vmaxpd(1, 1, 2); // ymm1 = max(b, eq)
    a.jmp_back(kogge_join);

    // ---- Scalar Tail (0..3 remaining elements: r9..=r13) ----
    a.patch_here(j_tail_only);
    a.patch_here(j_to_tail);
    a.cmp_rr(R9, R13, true);
    let j_done = a.jcc_rel32(0x87); // ja (r9 > n)

    let tail_loop = a.pos();
    // xmm0 = prev_scores[i] + c_ins
    a.vmovsd_load_sib(0, RSI, R9, 3, 0);
    a.vaddsd(0, 0, 15);
    // xmm1 = c_prev + c_del
    a.vaddsd(1, 8, 13);
    // xmm0 = vmaxsd(xmm0, xmm1)
    a.vmaxsd(0, 0, 1);
    // cur_runs[i] = 0
    a.xor_r32(RAX);
    a.mov_mr_sib(RBP, R9, 2, 0, RAX, false);
    // Check old[i-1] == new_char
    a.mov_rm_sib(R11, RDI, R9, 2, -4, false);
    a.cmp_rr(R11, R15, false);
    let j_tail_nomatch = a.jcc_rel32(0x85); // jne
    // Match:
    a.mov_rm_sib(RAX, RBX, R9, 2, -4, false);
    a.add_ri8(RAX, 1, false);
    a.mov_mr_sib(RBP, R9, 2, 0, RAX, false);
    a.shr_r32_cl(RAX);
    a.cmp_rr(RAX, R14, false);
    a.cmova_r32(RAX, R14);
    a.vmovsd_load_sib(2, RSI, R9, 3, -8);
    a.vmovsd_load_sib(3, R12, RAX, 3, 0);
    a.vaddsd(2, 2, 3);
    a.vmaxsd(0, 0, 2);
    a.patch_here(j_tail_nomatch);

    // cur_scores[i] = xmm0; c_prev (xmm8) = xmm0
    a.vmovsd_store_sib(RDX, R9, 3, 0, 0);
    a.vmaxsd(8, 0, 0); // copy xmm0 -> xmm8 (NaN-free!)

    a.add_ri8(R9, 1, true);
    a.cmp_rr(R9, R13, true);
    a.jcc_back(0x86, tail_loop); // jbe (r9 <= n)

    a.patch_here(j_done);
    a.patch_here(j_done_empty);
    a.vzeroupper();
    a.add_rsp_imm8(48);
    a.pop(R15);
    a.pop(R14);
    a.pop(R13);
    a.pop(R12);
    a.pop(RBP);
    a.pop(RBX);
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
