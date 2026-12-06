//! Self-contained Z3 `QF_FP` (`(_ FloatingPoint 8 24)`, `RNE`) translation
//! validation verifier for IEEE-754 single-rounding `binary32` scalar and SIMD
//! kernels decoded directly from real `0xC4`/`0xC5` VEX x86-64 machine bytes.
//!
//! Honors Kahan's non-associativity law: floating-point expressions are
//! translated strictly in their exact parenthesized evaluation order without
//! algebraic reassociation, so reassociated SGEMM k-tiling or double-rounded
//! `Add(Mul(a, b), c)` lowering is never falsely claimed bit-exact.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{ElemTy, Function, NodeId, Op, RegionKind};

use crate::tv::smt2::{DEFAULT_Z3_TIMEOUT_MS, TvError, TvVerdict, run_z3_query};

/// SMT-LIB2 IEEE-754 `binary32` sort.
pub const FP32_SORT: &str = "(_ FloatingPoint 8 24)";

/// SMT-LIB2 round-to-nearest-even rounding mode.
pub const FP32_RNE: &str = "RNE";

/// Exact un-reassociated IEEE-754 `binary32` symbolic expression tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FpExpr {
    Input { reg: u8, lane: u8 },
    ConstBits(u32),
    Neg(Box<FpExpr>),
    Abs(Box<FpExpr>),
    Add(Box<FpExpr>, Box<FpExpr>),
    Sub(Box<FpExpr>, Box<FpExpr>),
    Mul(Box<FpExpr>, Box<FpExpr>),
    Div(Box<FpExpr>, Box<FpExpr>),
    Min(Box<FpExpr>, Box<FpExpr>),
    Max(Box<FpExpr>, Box<FpExpr>),
    Fma(Box<FpExpr>, Box<FpExpr>, Box<FpExpr>),
}

impl FpExpr {
    /// Symbolic `binary32` input lane of VEX register `reg` (`0..16`, `lane` `0..8`).
    #[must_use]
    pub fn input(reg: u8, lane: u8) -> Self {
        Self::Input { reg, lane }
    }

    /// Constant IEEE-754 `binary32` bit pattern.
    #[must_use]
    pub fn const_bits(bits: u32) -> Self {
        Self::ConstBits(bits)
    }

    /// Negation `(fp.neg x)`.
    #[must_use]
    pub fn neg(x: Self) -> Self {
        Self::Neg(Box::new(x))
    }

    /// Absolute value `(fp.abs x)`.
    #[must_use]
    pub fn abs(x: Self) -> Self {
        Self::Abs(Box::new(x))
    }

    /// IEEE-754 single-rounded addition `(fp.add RNE a b)`.
    #[must_use]
    pub fn add(a: Self, b: Self) -> Self {
        Self::Add(Box::new(a), Box::new(b))
    }

    /// IEEE-754 single-rounded subtraction `(fp.sub RNE a b)`.
    #[must_use]
    pub fn sub(a: Self, b: Self) -> Self {
        Self::Sub(Box::new(a), Box::new(b))
    }

    /// IEEE-754 single-rounded multiplication `(fp.mul RNE a b)`.
    #[must_use]
    pub fn mul(a: Self, b: Self) -> Self {
        Self::Mul(Box::new(a), Box::new(b))
    }

    /// IEEE-754 single-rounded division `(fp.div RNE a b)`.
    #[must_use]
    pub fn div(a: Self, b: Self) -> Self {
        Self::Div(Box::new(a), Box::new(b))
    }

    /// Exact x86 `vminss` semantics `(ite (fp.lt a b) a b)`.
    #[must_use]
    pub fn min(a: Self, b: Self) -> Self {
        Self::Min(Box::new(a), Box::new(b))
    }

    /// Exact x86 `vmaxss` semantics `(ite (fp.lt b a) a b)`.
    #[must_use]
    pub fn max(a: Self, b: Self) -> Self {
        Self::Max(Box::new(a), Box::new(b))
    }

    /// IEEE-754 single-rounded fused multiply-add `(fp.fma RNE a b c)`.
    #[must_use]
    pub fn fma(a: Self, b: Self, c: Self) -> Self {
        Self::Fma(Box::new(a), Box::new(b), Box::new(c))
    }
}

/// Decoded VEX2/VEX3 floating-point instruction from real `0xC4`/`0xC5` machine bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VexFpInsn {
    MovUps { dst: u8, src: u8, l: u8 },
    MovSs { dst: u8, lhs: u8, rhs: u8 },
    AddPs { dst: u8, lhs: u8, rhs: u8, l: u8 },
    MulPs { dst: u8, lhs: u8, rhs: u8, l: u8 },
    AddSs { dst: u8, lhs: u8, rhs: u8 },
    MulSs { dst: u8, lhs: u8, rhs: u8 },
    SubSs { dst: u8, lhs: u8, rhs: u8 },
    MinSs { dst: u8, lhs: u8, rhs: u8 },
    DivSs { dst: u8, lhs: u8, rhs: u8 },
    MaxSs { dst: u8, lhs: u8, rhs: u8 },
    Fmadd132Ss { dst: u8, a: u8, b: u8 },
    Fmadd213Ss { dst: u8, a: u8, b: u8 },
    Fmadd231Ss { dst: u8, a: u8, b: u8 },
    Fmadd231Ps { dst: u8, a: u8, b: u8, l: u8 },
    Fnmadd231Ps { dst: u8, a: u8, b: u8, l: u8 },
    MovD { dst: u8, src_gpr: u8 },
    MovGprImm32 { dst: u8, bits: u32 },
    Pxor { dst: u8, lhs: u8, rhs: u8, l: u8 },
    XorPs { dst: u8, lhs: u8, rhs: u8, l: u8 },
    AndPs { dst: u8, lhs: u8, rhs: u8, l: u8 },
    Vzeroupper,
    Ret,
}

fn decode_vex_fp_op(
    map: u8,
    pp: u8,
    w: u8,
    l: u8,
    vvvv: u8,
    opc: u8,
    modrm: u8,
    r: u8,
    b: u8,
    pc: usize,
) -> Result<VexFpInsn, TvError> {
    let md = (modrm >> 6) & 3;
    if md != 3 {
        return Err(TvError::UnsupportedIr(format!(
            "VEX FP instruction at offset {pc} requires reg-reg mod=3 (got mod={md})"
        )));
    }
    let reg = ((modrm >> 3) & 7) | (r << 3);
    let rm = (modrm & 7) | (b << 3);
    let insn = match (map, pp, w, opc) {
        (1, 0, 0, 0x10 | 0x28) => VexFpInsn::MovUps {
            dst: reg,
            src: rm,
            l,
        },
        (1, 2, 0, 0x10) if l == 0 => VexFpInsn::MovSs {
            dst: reg,
            lhs: vvvv,
            rhs: rm,
        },
        (1, 0, 0, 0x54) => VexFpInsn::AndPs {
            dst: reg,
            lhs: vvvv,
            rhs: rm,
            l,
        },
        (1, 0, 0, 0x57) => VexFpInsn::XorPs {
            dst: reg,
            lhs: vvvv,
            rhs: rm,
            l,
        },
        (1, 0, 0, 0x58) => VexFpInsn::AddPs {
            dst: reg,
            lhs: vvvv,
            rhs: rm,
            l,
        },
        (1, 0, 0, 0x59) => VexFpInsn::MulPs {
            dst: reg,
            lhs: vvvv,
            rhs: rm,
            l,
        },
        (1, 1, 0, 0x6E) if l == 0 && vvvv == 0 => VexFpInsn::MovD {
            dst: reg,
            src_gpr: rm,
        },
        (1, 1, 0, 0xEF) => VexFpInsn::Pxor {
            dst: reg,
            lhs: vvvv,
            rhs: rm,
            l,
        },
        (1, 2, 0, 0x58) if l == 0 => VexFpInsn::AddSs {
            dst: reg,
            lhs: vvvv,
            rhs: rm,
        },
        (1, 2, 0, 0x59) if l == 0 => VexFpInsn::MulSs {
            dst: reg,
            lhs: vvvv,
            rhs: rm,
        },
        (1, 2, 0, 0x5C) if l == 0 => VexFpInsn::SubSs {
            dst: reg,
            lhs: vvvv,
            rhs: rm,
        },
        (1, 2, 0, 0x5D) if l == 0 => VexFpInsn::MinSs {
            dst: reg,
            lhs: vvvv,
            rhs: rm,
        },
        (1, 2, 0, 0x5E) if l == 0 => VexFpInsn::DivSs {
            dst: reg,
            lhs: vvvv,
            rhs: rm,
        },
        (1, 2, 0, 0x5F) if l == 0 => VexFpInsn::MaxSs {
            dst: reg,
            lhs: vvvv,
            rhs: rm,
        },
        (2, 1, 0, 0x99) if l == 0 => VexFpInsn::Fmadd132Ss {
            dst: reg,
            a: vvvv,
            b: rm,
        },
        (2, 1, 0, 0xA9) if l == 0 => VexFpInsn::Fmadd213Ss {
            dst: reg,
            a: vvvv,
            b: rm,
        },
        (2, 1, 0, 0xB9) if l == 0 => VexFpInsn::Fmadd231Ss {
            dst: reg,
            a: vvvv,
            b: rm,
        },
        (2, 1, 0, 0xB8) => VexFpInsn::Fmadd231Ps {
            dst: reg,
            a: vvvv,
            b: rm,
            l,
        },
        (2, 1, 0, 0xBC) => VexFpInsn::Fnmadd231Ps {
            dst: reg,
            a: vvvv,
            b: rm,
            l,
        },
        _ => {
            return Err(TvError::UnsupportedIr(format!(
                "unsupported VEX FP opcode map={map} pp={pp} w={w} l={l} opc={opc:#04x}"
            )));
        }
    };
    Ok(insn)
}

/// Decodes a sequence of register-register `0xC4`/`0xC5` VEX `binary32` SIMD and scalar
/// instructions, immediate GPR setups (`vmovd`), optional `vzeroupper`, and trailing `ret` (`0xC3`).
pub fn decode_vex3_fp_insns(bytes: &[u8]) -> Result<Vec<VexFpInsn>, TvError> {
    if bytes.is_empty() {
        return Err(TvError::LoweringStructure(
            "empty VEX FP byte stream".to_owned(),
        ));
    }
    let mut insns = Vec::new();
    let mut pc = 0usize;
    while pc < bytes.len() {
        match bytes[pc] {
            0xC3 => {
                insns.push(VexFpInsn::Ret);
                pc += 1;
                if pc != bytes.len() {
                    return Err(TvError::LoweringStructure(format!(
                        "unexpected trailing bytes after ret at offset {pc}"
                    )));
                }
            }
            0xC5 => {
                if pc + 2 > bytes.len() {
                    return Err(TvError::LoweringStructure(format!(
                        "truncated 0xC5 VEX2 instruction at offset {pc}"
                    )));
                }
                let b1 = bytes[pc + 1];
                if pc + 3 <= bytes.len() && b1 == 0xF8 && bytes[pc + 2] == 0x77 {
                    insns.push(VexFpInsn::Vzeroupper);
                    pc += 3;
                    continue;
                }
                if pc + 4 > bytes.len() {
                    return Err(TvError::LoweringStructure(format!(
                        "truncated 0xC5 VEX2 instruction at offset {pc}"
                    )));
                }
                let r = ((b1 >> 7) & 1) ^ 1;
                let vvvv = ((b1 >> 3) & 0xF) ^ 0xF;
                let l = (b1 >> 2) & 1;
                let pp = b1 & 3;
                insns.push(decode_vex_fp_op(
                    1,
                    pp,
                    0,
                    l,
                    vvvv,
                    bytes[pc + 2],
                    bytes[pc + 3],
                    r,
                    0,
                    pc,
                )?);
                pc += 4;
            }
            0xC4 => {
                if pc + 5 > bytes.len() {
                    return Err(TvError::LoweringStructure(format!(
                        "truncated 0xC4 VEX3 instruction at offset {pc}"
                    )));
                }
                let b1 = bytes[pc + 1];
                let b2 = bytes[pc + 2];
                let r = ((b1 >> 7) & 1) ^ 1;
                let b = ((b1 >> 5) & 1) ^ 1;
                let map = b1 & 0x1F;
                let w = (b2 >> 7) & 1;
                let vvvv = ((b2 >> 3) & 0xF) ^ 0xF;
                let l = (b2 >> 2) & 1;
                let pp = b2 & 3;
                insns.push(decode_vex_fp_op(
                    map,
                    pp,
                    w,
                    l,
                    vvvv,
                    bytes[pc + 3],
                    bytes[pc + 4],
                    r,
                    b,
                    pc,
                )?);
                pc += 5;
            }
            0x40..=0x4F | 0x31 | 0xB8..=0xBF => {
                let mut cur = pc;
                let (rex_w, rex_r, rex_b) = if (0x40..=0x4F).contains(&bytes[cur]) {
                    let rx = bytes[cur];
                    cur += 1;
                    ((rx & 8) != 0, (rx >> 2) & 1, rx & 1)
                } else {
                    (false, 0, 0)
                };
                if cur >= bytes.len() {
                    return Err(TvError::LoweringStructure(format!(
                        "truncated instruction after REX at offset {pc}"
                    )));
                }
                match bytes[cur] {
                    0x31 if cur + 2 <= bytes.len() => {
                        let mrm = bytes[cur + 1];
                        let reg = ((mrm >> 3) & 7) | (rex_r << 3);
                        let rm = (mrm & 7) | (rex_b << 3);
                        if (mrm >> 6) != 3 || reg != rm {
                            return Err(TvError::UnsupportedIr(format!(
                                "unsupported xor at offset {pc} in QF_FP decoder"
                            )));
                        }
                        insns.push(VexFpInsn::MovGprImm32 { dst: rm, bits: 0 });
                        pc = cur + 2;
                    }
                    opc @ 0xB8..=0xBF => {
                        let dst = (opc - 0xB8) | (rex_b << 3);
                        let imm_len = if rex_w { 8 } else { 4 };
                        if cur + 1 + imm_len > bytes.len() {
                            return Err(TvError::LoweringStructure(format!(
                                "truncated mov imm at offset {pc}"
                            )));
                        }
                        let bits = u32::from_le_bytes(
                            bytes[cur + 1..cur + 5].try_into().expect("4 imm bytes"),
                        );
                        insns.push(VexFpInsn::MovGprImm32 { dst, bits });
                        pc = cur + 1 + imm_len;
                    }
                    0xC7 if rex_w && cur + 6 <= bytes.len() => {
                        let mrm = bytes[cur + 1];
                        if (mrm >> 6) != 3 || ((mrm >> 3) & 7) != 0 {
                            return Err(TvError::UnsupportedIr(format!(
                                "unsupported 0xC7 mov at offset {pc} in QF_FP decoder"
                            )));
                        }
                        let dst = (mrm & 7) | (rex_b << 3);
                        let bits = u32::from_le_bytes(
                            bytes[cur + 2..cur + 6].try_into().expect("4 imm bytes"),
                        );
                        insns.push(VexFpInsn::MovGprImm32 { dst, bits });
                        pc = cur + 6;
                    }
                    other => {
                        return Err(TvError::UnsupportedIr(format!(
                            "unsupported byte {other:#04x} at offset {pc} in QF_FP decoder"
                        )));
                    }
                }
            }
            other => {
                return Err(TvError::UnsupportedIr(format!(
                    "unsupported byte {other:#04x} at offset {pc} in QF_FP decoder"
                )));
            }
        }
    }
    Ok(insns)
}

#[derive(Clone, Debug)]
struct FpMachineState {
    regs: [[FpExpr; 8]; 16],
    gprs: [Option<u32>; 16],
}

impl FpMachineState {
    fn initial() -> Self {
        let regs =
            std::array::from_fn(|r| std::array::from_fn(|lane| FpExpr::input(r as u8, lane as u8)));
        Self {
            regs,
            gprs: [None; 16],
        }
    }

    fn write_lanes(&mut self, dst: u8, l: u8, next: [FpExpr; 8]) {
        let active = if l == 0 { 4 } else { 8 };
        let d = usize::from(dst);
        for (lane, val) in next.into_iter().enumerate() {
            self.regs[d][lane] = if lane < active {
                val
            } else {
                FpExpr::const_bits(0)
            };
        }
    }

    fn write_scalar_lane0(&mut self, dst: u8, lhs: u8, lane0: FpExpr) {
        let mut next = self.regs[usize::from(lhs)].clone();
        next[0] = lane0;
        self.write_lanes(dst, 0, next);
    }

    fn step(&mut self, insn: VexFpInsn) -> Result<(), TvError> {
        match insn {
            VexFpInsn::MovUps { dst, src, l } => {
                let next = self.regs[usize::from(src)].clone();
                self.write_lanes(dst, l, next);
            }
            VexFpInsn::MovSs { dst, lhs, rhs } => {
                let lane0 = self.regs[usize::from(rhs)][0].clone();
                self.write_scalar_lane0(dst, lhs, lane0);
            }
            VexFpInsn::AddPs { dst, lhs, rhs, l } => {
                let next = std::array::from_fn(|k| {
                    FpExpr::add(
                        self.regs[usize::from(lhs)][k].clone(),
                        self.regs[usize::from(rhs)][k].clone(),
                    )
                });
                self.write_lanes(dst, l, next);
            }
            VexFpInsn::MulPs { dst, lhs, rhs, l } => {
                let next = std::array::from_fn(|k| {
                    FpExpr::mul(
                        self.regs[usize::from(lhs)][k].clone(),
                        self.regs[usize::from(rhs)][k].clone(),
                    )
                });
                self.write_lanes(dst, l, next);
            }
            VexFpInsn::AddSs { dst, lhs, rhs } => {
                let lane0 = FpExpr::add(
                    self.regs[usize::from(lhs)][0].clone(),
                    self.regs[usize::from(rhs)][0].clone(),
                );
                self.write_scalar_lane0(dst, lhs, lane0);
            }
            VexFpInsn::MulSs { dst, lhs, rhs } => {
                let lane0 = FpExpr::mul(
                    self.regs[usize::from(lhs)][0].clone(),
                    self.regs[usize::from(rhs)][0].clone(),
                );
                self.write_scalar_lane0(dst, lhs, lane0);
            }
            VexFpInsn::SubSs { dst, lhs, rhs } => {
                let lane0 = FpExpr::sub(
                    self.regs[usize::from(lhs)][0].clone(),
                    self.regs[usize::from(rhs)][0].clone(),
                );
                self.write_scalar_lane0(dst, lhs, lane0);
            }
            VexFpInsn::MinSs { dst, lhs, rhs } => {
                let lane0 = FpExpr::min(
                    self.regs[usize::from(lhs)][0].clone(),
                    self.regs[usize::from(rhs)][0].clone(),
                );
                self.write_scalar_lane0(dst, lhs, lane0);
            }
            VexFpInsn::DivSs { dst, lhs, rhs } => {
                let lane0 = FpExpr::div(
                    self.regs[usize::from(lhs)][0].clone(),
                    self.regs[usize::from(rhs)][0].clone(),
                );
                self.write_scalar_lane0(dst, lhs, lane0);
            }
            VexFpInsn::MaxSs { dst, lhs, rhs } => {
                let lane0 = FpExpr::max(
                    self.regs[usize::from(lhs)][0].clone(),
                    self.regs[usize::from(rhs)][0].clone(),
                );
                self.write_scalar_lane0(dst, lhs, lane0);
            }
            VexFpInsn::Fmadd132Ss { dst, a, b } => {
                let lane0 = FpExpr::fma(
                    self.regs[usize::from(dst)][0].clone(),
                    self.regs[usize::from(b)][0].clone(),
                    self.regs[usize::from(a)][0].clone(),
                );
                self.write_scalar_lane0(dst, dst, lane0);
            }
            VexFpInsn::Fmadd213Ss { dst, a, b } => {
                let lane0 = FpExpr::fma(
                    self.regs[usize::from(a)][0].clone(),
                    self.regs[usize::from(dst)][0].clone(),
                    self.regs[usize::from(b)][0].clone(),
                );
                self.write_scalar_lane0(dst, dst, lane0);
            }
            VexFpInsn::Fmadd231Ss { dst, a, b } => {
                let lane0 = FpExpr::fma(
                    self.regs[usize::from(a)][0].clone(),
                    self.regs[usize::from(b)][0].clone(),
                    self.regs[usize::from(dst)][0].clone(),
                );
                self.write_scalar_lane0(dst, dst, lane0);
            }
            VexFpInsn::Fmadd231Ps { dst, a, b, l } => {
                let next = std::array::from_fn(|k| {
                    FpExpr::fma(
                        self.regs[usize::from(a)][k].clone(),
                        self.regs[usize::from(b)][k].clone(),
                        self.regs[usize::from(dst)][k].clone(),
                    )
                });
                self.write_lanes(dst, l, next);
            }
            VexFpInsn::Fnmadd231Ps { dst, a, b, l } => {
                let next = std::array::from_fn(|k| {
                    FpExpr::fma(
                        FpExpr::neg(self.regs[usize::from(a)][k].clone()),
                        self.regs[usize::from(b)][k].clone(),
                        self.regs[usize::from(dst)][k].clone(),
                    )
                });
                self.write_lanes(dst, l, next);
            }
            VexFpInsn::MovGprImm32 { dst, bits } => {
                self.gprs[usize::from(dst)] = Some(bits);
            }
            VexFpInsn::MovD { dst, src_gpr } => {
                let bits = self.gprs[usize::from(src_gpr)].ok_or_else(|| {
                    TvError::UnsupportedIr(format!(
                        "vmovd from unknown GPR r{src_gpr} in QF_FP verifier"
                    ))
                })?;
                let mut next = std::array::from_fn(|_| FpExpr::const_bits(0));
                next[0] = FpExpr::const_bits(bits);
                self.write_lanes(dst, 0, next);
            }
            VexFpInsn::Pxor { dst, lhs, rhs, l } => {
                if lhs != rhs {
                    return Err(TvError::UnsupportedIr(
                        "vpxor with distinct operands unsupported in QF_FP verifier".to_owned(),
                    ));
                }
                let next = std::array::from_fn(|_| FpExpr::const_bits(0));
                self.write_lanes(dst, l, next);
            }
            VexFpInsn::XorPs { dst, lhs, rhs, l } => {
                if self.regs[usize::from(rhs)][0] == FpExpr::ConstBits(0x8000_0000) && l == 0 {
                    let lane0 = FpExpr::neg(self.regs[usize::from(lhs)][0].clone());
                    self.write_scalar_lane0(dst, lhs, lane0);
                } else {
                    return Err(TvError::UnsupportedIr(
                        "vxorps without sign-bit mask unsupported in QF_FP verifier".to_owned(),
                    ));
                }
            }
            VexFpInsn::AndPs { dst, lhs, rhs, l } => {
                if self.regs[usize::from(rhs)][0] == FpExpr::ConstBits(0x7FFF_FFFF) && l == 0 {
                    let lane0 = FpExpr::abs(self.regs[usize::from(lhs)][0].clone());
                    self.write_scalar_lane0(dst, lhs, lane0);
                } else {
                    return Err(TvError::UnsupportedIr(
                        "vandps without abs mask unsupported in QF_FP verifier".to_owned(),
                    ));
                }
            }
            VexFpInsn::Vzeroupper => {
                for reg in &mut self.regs {
                    for slot in &mut reg[4..8] {
                        *slot = FpExpr::const_bits(0);
                    }
                }
            }
            VexFpInsn::Ret => {}
        }
        Ok(())
    }
}

fn collect_inputs(expr: &FpExpr, out: &mut BTreeSet<(u8, u8)>) {
    match expr {
        FpExpr::Input { reg, lane } => {
            out.insert((*reg, *lane));
        }
        FpExpr::ConstBits(_) => {}
        FpExpr::Neg(a) | FpExpr::Abs(a) => collect_inputs(a, out),
        FpExpr::Add(a, b)
        | FpExpr::Sub(a, b)
        | FpExpr::Mul(a, b)
        | FpExpr::Div(a, b)
        | FpExpr::Min(a, b)
        | FpExpr::Max(a, b) => {
            collect_inputs(a, out);
            collect_inputs(b, out);
        }
        FpExpr::Fma(a, b, c) => {
            collect_inputs(a, out);
            collect_inputs(b, out);
            collect_inputs(c, out);
        }
    }
}

fn render_fp_expr(expr: &FpExpr) -> String {
    match expr {
        FpExpr::Input { reg, lane } => format!("fp_r{reg}_l{lane}"),
        FpExpr::ConstBits(0) => "(_ +zero 8 24)".to_owned(),
        FpExpr::ConstBits(bits) => format!("((_ to_fp 8 24) #x{bits:08x})"),
        FpExpr::Neg(a) => format!("(fp.neg {})", render_fp_expr(a)),
        FpExpr::Abs(a) => format!("(fp.abs {})", render_fp_expr(a)),
        FpExpr::Add(a, b) => format!(
            "(fp.add {FP32_RNE} {} {})",
            render_fp_expr(a),
            render_fp_expr(b)
        ),
        FpExpr::Sub(a, b) => format!(
            "(fp.sub {FP32_RNE} {} {})",
            render_fp_expr(a),
            render_fp_expr(b)
        ),
        FpExpr::Mul(a, b) => format!(
            "(fp.mul {FP32_RNE} {} {})",
            render_fp_expr(a),
            render_fp_expr(b)
        ),
        FpExpr::Div(a, b) => format!(
            "(fp.div {FP32_RNE} {} {})",
            render_fp_expr(a),
            render_fp_expr(b)
        ),
        FpExpr::Min(a, b) => {
            let (ra, rb) = (render_fp_expr(a), render_fp_expr(b));
            format!("(ite (fp.lt {ra} {rb}) {ra} {rb})")
        }
        FpExpr::Max(a, b) => {
            let (ra, rb) = (render_fp_expr(a), render_fp_expr(b));
            format!("(ite (fp.lt {rb} {ra}) {ra} {rb})")
        }
        FpExpr::Fma(a, b, c) => format!(
            "(fp.fma {FP32_RNE} {} {} {})",
            render_fp_expr(a),
            render_fp_expr(b),
            render_fp_expr(c)
        ),
    }
}

/// Checks exact IEEE-754 `QF_FP` (`RNE`) equality of two `FpExpr` trees.
pub fn check_fp_expr_equiv(
    spec: &FpExpr,
    impl_expr: &FpExpr,
    timeout_ms: u32,
) -> Result<TvVerdict, TvError> {
    let effective_ms = if timeout_ms == 0 {
        DEFAULT_Z3_TIMEOUT_MS
    } else {
        timeout_ms
    };
    let mut inputs = BTreeSet::new();
    collect_inputs(spec, &mut inputs);
    collect_inputs(impl_expr, &mut inputs);

    let mut script = String::new();
    script.push_str("(set-logic QF_FP)\n");
    script.push_str(&format!("(set-option :timeout {effective_ms})\n"));
    for (reg, lane) in inputs {
        script.push_str(&format!("(declare-const fp_r{reg}_l{lane} {FP32_SORT})\n"));
    }
    let lhs = render_fp_expr(spec);
    let rhs = render_fp_expr(impl_expr);
    script.push_str(&format!("(assert (not (= {lhs} {rhs})))\n"));
    run_z3_query(&script)
}

/// Verifies `1..=8` `binary32` lane specifications against decoded `0xC4` VEX3
/// machine bytes in `QF_FP` (`RNE`), checking each lane independently so Z3
/// never fuses 8 multipliers into one monolithic bit-blast query.
pub fn verify_fp_lanes_against_bytes(
    specs: &[FpExpr],
    dst_reg: u8,
    bytes: &[u8],
    timeout_ms: u32,
) -> Result<TvVerdict, TvError> {
    if specs.is_empty() || specs.len() > 8 {
        return Err(TvError::InvalidIr(format!(
            "QF_FP lane count {} out of supported range 1..=8",
            specs.len()
        )));
    }
    if dst_reg >= 16 {
        return Err(TvError::InvalidIr(format!(
            "VEX destination register xmm/ymm{dst_reg} out of range 0..16"
        )));
    }
    let insns = decode_vex3_fp_insns(bytes)?;
    let mut state = FpMachineState::initial();
    for insn in insns {
        state.step(insn)?;
    }
    for (lane, spec) in specs.iter().enumerate() {
        let impl_expr = &state.regs[usize::from(dst_reg)][lane];
        match check_fp_expr_equiv(spec, impl_expr, timeout_ms)? {
            TvVerdict::ProvenEquivalent => {}
            other => return Ok(other),
        }
    }
    Ok(TvVerdict::ProvenEquivalent)
}

fn lower_ir_fp_expr(ir: &Function) -> Result<FpExpr, TvError> {
    ir.validate()
        .map_err(|sig| TvError::InvalidIr(sig.to_string()))?;
    if !ir.bufs.is_empty() || ir.return_tys != [ElemTy::F32] {
        return Err(TvError::UnsupportedIr(
            "QF_FP IR verifier requires buffer-free scalar ElemTy::F32 function".to_owned(),
        ));
    }
    let root = &ir.regions[ir.root_region];
    if !matches!(root.kind, RegionKind::Root) {
        return Err(TvError::InvalidIr("root region kind mismatch".to_owned()));
    }
    if root.arguments.len() > 8 {
        return Err(TvError::UnsupportedIr(
            "QF_FP IR verifier supports at most 8 System V XMM scalar arguments".to_owned(),
        ));
    }

    let mut env: BTreeMap<NodeId, FpExpr> = BTreeMap::new();
    for (xmm_idx, &arg_id) in root.arguments.iter().enumerate() {
        if ir.nodes[arg_id].ty != ElemTy::F32 {
            return Err(TvError::UnsupportedIr(format!(
                "QF_FP IR parameter {arg_id} must be ElemTy::F32"
            )));
        }
        env.insert(arg_id, FpExpr::input(xmm_idx as u8, 0));
    }

    let get = |env: &BTreeMap<NodeId, FpExpr>, id: NodeId| -> Result<FpExpr, TvError> {
        env.get(&id)
            .cloned()
            .ok_or_else(|| TvError::InvalidIr(format!("undefined FP operand node {id}")))
    };

    for &nid in &root.nodes {
        let node = &ir.nodes[nid];
        if node.ty != ElemTy::F32 {
            return Err(TvError::UnsupportedIr(format!(
                "non-F32 node {nid} ({:?}) in QF_FP path",
                node.ty
            )));
        }
        let expr = match &node.op {
            Op::ConstF32(bits) => FpExpr::const_bits(*bits),
            Op::Neg(a) => FpExpr::neg(get(&env, *a)?),
            Op::Abs(a) => FpExpr::abs(get(&env, *a)?),
            Op::Add(a, b) => FpExpr::add(get(&env, *a)?, get(&env, *b)?),
            Op::Sub(a, b) => FpExpr::sub(get(&env, *a)?, get(&env, *b)?),
            Op::Mul(a, b) => FpExpr::mul(get(&env, *a)?, get(&env, *b)?),
            Op::Div(a, b) => FpExpr::div(get(&env, *a)?, get(&env, *b)?),
            Op::Min(a, b) => FpExpr::min(get(&env, *a)?, get(&env, *b)?),
            Op::Max(a, b) => FpExpr::max(get(&env, *a)?, get(&env, *b)?),
            Op::Fma(a, b, c) => FpExpr::fma(get(&env, *a)?, get(&env, *b)?, get(&env, *c)?),
            other => {
                return Err(TvError::UnsupportedIr(format!(
                    "unsupported IR op {other:?} in QF_FP verifier"
                )));
            }
        };
        env.insert(nid, expr);
    }

    let ret_id = *root
        .results
        .first()
        .ok_or_else(|| TvError::InvalidIr("missing root return node".to_owned()))?;
    get(&env, ret_id)
}

/// Verifies a buffer-free scalar `ElemTy::F32` RVSDG function (e.g. `Op::Fma`)
/// against real `0xC4` VEX3 bytes returning in `xmm0` (`dst_reg = 0`).
pub fn verify_ir_fp_against_bytes(
    ir: &Function,
    bytes: &[u8],
    timeout_ms: u32,
) -> Result<TvVerdict, TvError> {
    let spec = lower_ir_fp_expr(ir)?;
    verify_fp_lanes_against_bytes(&[spec], 0, bytes, timeout_ms)
}
