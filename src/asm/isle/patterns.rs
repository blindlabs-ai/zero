//! Declarative ISLE lowering rules, target classes, and `LoweredOp` IR.

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOp, MachineOperand, NodeId,
    ObligationKind, Op, PhysReg, RegClass, RegMap, RegionId, SafetyWitness, ValueDomain,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SelectedClass {
    Scalar32,
    Scalar64,
    VecU8x32,
    VecI16x16,
    VecI32x8,
    VecI64x4,
    VecF32x8,
    VecF32x16,
    VecF64x4,
}

impl SelectedClass {
    const fn lane_geom(self) -> (u8, u8) {
        match self {
            Self::Scalar32 => (32, 1),
            Self::Scalar64 => (64, 1),
            Self::VecI64x4 | Self::VecF64x4 => (64, 4),
            Self::VecI32x8 | Self::VecF32x8 => (32, 8),
            Self::VecI16x16 | Self::VecF32x16 => (16, 16),
            Self::VecU8x32 => (8, 32),
        }
    }

    #[must_use]
    pub const fn lane_bits(self) -> u8 {
        if matches!(self, Self::VecF32x16) {
            32
        } else {
            self.lane_geom().0
        }
    }

    #[must_use]
    pub const fn lanes(self) -> u8 {
        self.lane_geom().1
    }

    #[must_use]
    pub const fn is_vec(self) -> bool {
        !matches!(self, Self::Scalar32 | Self::Scalar64)
    }

    #[must_use]
    pub const fn reg_class(self) -> RegClass {
        if self.is_vec() {
            RegClass::Vec
        } else {
            RegClass::Gpr
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IslePattern {
    Const,
    Load,
    Store,
    LoadNarrowExtend,
    StoreNarrowPack,
    Alu(AluKind),
    ShiftVar,
    Cmp,
    Select,
    Cast,
    Fma,
    FSqrt,
    BarrettDiv,
    MersenneRem,
    NarrowPack,
    Broadcast,
    Shuffle,
    BoundsCheckElide,
    BoundsCheckTrap,
    SafetyElide,
    GammaBranchless,
    GammaStructured,
    ThetaVectorized,
    ThetaLoop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainGuard {
    Any,
    FitsU8,
    FitsI8,
    FitsI16,
    FitsI32,
    NonNeg,
    Discharged,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchGuard {
    Any,
    Avx2Plus,
    Avx512,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleAction {
    EmitScalar,
    EmitVecU8x32,
    EmitVecI16x16,
    EmitVecI32x8,
    EmitVecI64x4,
    EmitVecF32x8,
    EmitVecF32x16,
    EmitStrengthReduced,
    ElideChecked,
    EmitTrap,
    LowerStructured,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsleRule {
    pub name: &'static str,
    pub pattern: IslePattern,
    pub domain_guard: DomainGuard,
    pub arch_guard: ArchGuard,
    pub priority: u8,
    pub action: RuleAction,
}

const fn ir(
    name: &'static str,
    pattern: IslePattern,
    domain_guard: DomainGuard,
    arch_guard: ArchGuard,
    priority: u8,
    action: RuleAction,
) -> IsleRule {
    IsleRule {
        name,
        pattern,
        domain_guard,
        arch_guard,
        priority,
        action,
    }
}

use AluKind::{Abs, Add, Shl, Shr, Sub};
use ArchGuard::{Any as AA, Avx2Plus as V2, Avx512 as V5};
use DomainGuard::{
    Any as DA, Discharged as Dis, FitsI16 as I16, FitsI32 as I32, FitsU8 as U8, NonNeg,
};
use IslePattern as IP;
use RuleAction::{
    ElideChecked as Elide, EmitScalar as Sc, EmitStrengthReduced as Sr, EmitTrap as Trap,
    EmitVecF32x16 as VF16, EmitVecI16x16 as VI16, EmitVecI32x8 as VI32, EmitVecI64x4 as VI64,
    EmitVecU8x32 as VU8, LowerStructured as St,
};

pub const ISLE_RULES: &[IsleRule] = &[
    ir("avx512_f32x16_fma", IP::Fma, DA, V5, 100, VF16),
    ir(
        "avx2_u8x32_load_extend_i16",
        IP::LoadNarrowExtend,
        U8,
        V2,
        95,
        VI16,
    ),
    ir("avx2_i16x16_pack_u8", IP::StoreNarrowPack, U8, V2, 95, VI16),
    ir("avx2_u8x32_add", IP::Alu(Add), U8, V2, 92, VU8),
    ir("avx2_u8x32_sub", IP::Alu(Sub), U8, V2, 92, VU8),
    ir("avx2_i16x16_abs", IP::Alu(Abs), I16, V2, 90, VI16),
    ir("avx2_i16x16_sub", IP::Alu(Sub), I16, V2, 90, VI16),
    ir("avx2_i16x16_add", IP::Alu(Add), I16, V2, 90, VI16),
    ir("avx2_i16x16_shl", IP::Alu(Shl), I16, V2, 90, VI16),
    ir("avx2_i16x16_shr", IP::Alu(Shr), I16, V2, 90, VI16),
    ir("avx2_i16x16_cmp", IP::Cmp, I16, V2, 90, VI16),
    ir("avx2_i16x16_select_blend", IP::Select, I16, V2, 90, VI16),
    ir("avx2_i32x8_abs", IP::Alu(Abs), I32, V2, 85, VI32),
    ir("avx2_i32x8_blend", IP::Select, I32, V2, 85, VI32),
    ir("avx2_i64x4_add", IP::Alu(Add), DA, V2, 80, VI64),
    ir("barrett_mul_shift", IP::BarrettDiv, DA, AA, 95, Sr),
    ir("mersenne_fold_rem", IP::MersenneRem, NonNeg, AA, 95, Sr),
    ir(
        "bounds_check_elide",
        IP::BoundsCheckElide,
        Dis,
        AA,
        98,
        Elide,
    ),
    ir("bounds_check_trap", IP::BoundsCheckTrap, DA, AA, 50, Trap),
    ir("safety_assert_elide", IP::SafetyElide, Dis, AA, 98, Elide),
    ir(
        "theta_vectorized_map",
        IP::ThetaVectorized,
        DA,
        V2,
        92,
        VI16,
    ),
    ir("theta_cyclic_loop", IP::ThetaLoop, DA, AA, 70, St),
    ir(
        "gamma_branchless_select",
        IP::GammaBranchless,
        DA,
        AA,
        75,
        St,
    ),
    ir("gamma_structured_cfg", IP::GammaStructured, DA, AA, 60, St),
    ir("scalar_fallback", IP::Const, DA, AA, 10, Sc),
];

pub(super) fn rule_matches(
    rule: &IsleRule,
    pattern: IslePattern,
    domain: ValueDomain,
    discharged: bool,
    profile: ArchProfile,
) -> bool {
    let arch_ok = match rule.arch_guard {
        AA => true,
        V2 => matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512),
        V5 => matches!(profile, ArchProfile::X86_64Avx512),
    };
    if rule.pattern != pattern || !arch_ok {
        return false;
    }
    let fit = |lo, hi| !domain.is_empty() && domain.lo >= lo && domain.hi <= hi;
    match rule.domain_guard {
        DA => true,
        U8 => fit(0, 255),
        DomainGuard::FitsI8 => fit(-128, 127),
        I16 => fit(i128::from(i16::MIN), i128::from(i16::MAX)),
        I32 => fit(i128::from(i32::MIN), i128::from(i32::MAX)),
        NonNeg => !domain.is_empty() && domain.lo >= 0,
        Dis => discharged,
    }
}

#[must_use]
pub fn select_rule(
    pattern: IslePattern,
    domain: ValueDomain,
    discharged: bool,
    profile: ArchProfile,
) -> Option<&'static IsleRule> {
    let mut best: Option<&'static IsleRule> = None;
    for rule in ISLE_RULES {
        if rule_matches(rule, pattern, domain, discharged, profile)
            && best.is_none_or(|b| rule.priority > b.priority)
        {
            best = Some(rule);
        }
    }
    best
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoweredOp {
    Mov {
        dst: PhysReg,
        src: MachineOperand,
    },
    Load {
        dst: PhysReg,
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        elem_ty: ElemTy,
        vec_lanes: u8,
    },
    LoadExtend {
        dst: PhysReg,
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        src_ty: ElemTy,
        dst_ty: ElemTy,
        lanes: u8,
    },
    Store {
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        src: PhysReg,
        elem_ty: ElemTy,
        vec_lanes: u8,
    },
    StorePack {
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        lhs: PhysReg,
        rhs: Option<PhysReg>,
        src_ty: ElemTy,
        dst_ty: ElemTy,
        saturating: bool,
        lanes: u8,
    },
    SliceLen {
        dst: PhysReg,
        buf: u8,
    },
    Alu {
        kind: AluKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        elem_ty: ElemTy,
    },
    Unary {
        op: UnaryKind,
        dst: PhysReg,
        src: PhysReg,
        elem_ty: ElemTy,
    },
    Cmp {
        kind: CmpKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        elem_ty: ElemTy,
        mask_only: bool,
    },
    Select {
        dst: PhysReg,
        cond: PhysReg,
        t_val: PhysReg,
        f_val: PhysReg,
        elem_ty: ElemTy,
        cond_is_mask: bool,
    },
    Cast {
        dst: PhysReg,
        src: PhysReg,
        from: ElemTy,
        to: ElemTy,
        signed: bool,
    },
    Fma {
        dst: PhysReg,
        a: PhysReg,
        b: PhysReg,
        c: PhysReg,
    },
    BarrettDiv {
        dst: PhysReg,
        src: PhysReg,
        divisor: i64,
        mul_const: i64,
        shift: u8,
        signed: bool,
    },
    MersenneRem {
        dst: PhysReg,
        src: PhysReg,
        k: u8,
    },
    Broadcast {
        dst: PhysReg,
        src: MachineOperand,
        elem_ty: ElemTy,
        lanes: u8,
    },
    Shuffle {
        dst: PhysReg,
        lhs: PhysReg,
        rhs: PhysReg,
        mask: [u8; 32],
        lanes: u8,
    },
    Prefetch {
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        elem_ty: ElemTy,
    },
    TrapIf {
        cond_zero: bool,
        lhs: PhysReg,
        rhs: MachineOperand,
        cmp: CmpKind,
    },
    BranchIf {
        cond: PhysReg,
        invert: bool,
        target_block: usize,
    },
    CmpBranch {
        kind: CmpKind,
        lhs: PhysReg,
        rhs: MachineOperand,
        invert: bool,
        target_block: usize,
    },
    Jump {
        target_block: usize,
    },
    Ret {
        vals: Vec<PhysReg>,
    },
    SpillStore {
        slot: u16,
        src: PhysReg,
        elem_ty: ElemTy,
    },
    SpillLoad {
        dst: PhysReg,
        slot: u16,
        elem_ty: ElemTy,
    },
    HostBarrier {
        op_tag: u16,
        args: Vec<PhysReg>,
        dst: Option<PhysReg>,
    },
    SimdHReduceSum {
        dst: PhysReg,
        src: PhysReg,
        tmp: PhysReg,
        tmp2: PhysReg,
        elem_ty: ElemTy,
    },
    SimdMulI64Lo32 {
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        both_u32: bool,
    },
    BranchlessLsbXor {
        dst: PhysReg,
        src: PhysReg,
        poly: u32,
        elem_ty: ElemTy,
    },
    SimdConstMask {
        kind: AluKind,
        dst: PhysReg,
        lhs: PhysReg,
        mask: [u8; 32],
        lanes: u8,
    },
    VZeroUpper,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryKind {
    BitNot,
    Neg,
    Popcnt,
    Tzcnt,
    Lzcnt,
    Abs,
    FSqrt,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredInstr {
    pub op: LoweredOp,
    pub class: SelectedClass,
    pub source_node: Option<NodeId>,
    pub witness_op: MachineOp,
}

impl LoweredInstr {
    pub(crate) fn new(
        op: LoweredOp,
        class: SelectedClass,
        source_node: Option<NodeId>,
        witness_op: MachineOp,
    ) -> Self {
        Self {
            op,
            class,
            source_node,
            witness_op,
        }
    }

    pub(crate) fn from_op(op: LoweredOp, class: SelectedClass, sn: Option<NodeId>) -> Self {
        let w = match &op {
            &LoweredOp::Mov { dst, src } => MachineOp::Mov { dst, src },
            &LoweredOp::Load {
                dst,
                buf,
                idx,
                elem_ty,
                ..
            } => MachineOp::Load {
                dst,
                buf,
                idx: idx.map_or(MachineOperand::Imm(0), MachineOperand::Reg),
                elem_ty,
            },
            &LoweredOp::Store {
                buf,
                idx,
                src,
                elem_ty,
                ..
            } => MachineOp::Store {
                buf,
                idx: idx.map_or(MachineOperand::Imm(0), MachineOperand::Reg),
                src,
                elem_ty,
            },
            &LoweredOp::SliceLen { dst, .. } => MachineOp::Mov {
                dst,
                src: MachineOperand::Imm(0),
            },
            &LoweredOp::Cmp {
                kind,
                dst,
                lhs,
                rhs,
                ..
            } => MachineOp::Cmp {
                kind,
                dst,
                lhs,
                rhs,
            },
            &LoweredOp::Select {
                dst,
                cond,
                t_val,
                f_val,
                ..
            } => MachineOp::Select {
                dst,
                cond,
                t_val,
                f_val,
            },
            &LoweredOp::Broadcast {
                dst, src, lanes, ..
            } => match src {
                MachineOperand::Reg(s) => MachineOp::SimdBroadcast { dst, src: s, lanes },
                _ => MachineOp::SimdBroadcastConst { dst, lanes },
            },
            &LoweredOp::TrapIf { lhs, rhs, cmp, .. } => MachineOp::Cmp {
                kind: cmp,
                dst: lhs,
                lhs,
                rhs,
            },
            &LoweredOp::BranchIf {
                cond, target_block, ..
            } => MachineOp::BranchIf { cond, target_block },
            &LoweredOp::CmpBranch {
                kind,
                lhs,
                rhs,
                invert,
                target_block,
            } => {
                let wk = if invert { kind.negate() } else { kind };
                MachineOp::CmpBranch {
                    kind: wk,
                    lhs,
                    rhs,
                    target_block,
                }
            }
            &LoweredOp::Jump { target_block } => MachineOp::Jump { target_block },
            LoweredOp::Ret { vals } => MachineOp::Ret { vals: vals.clone() },
            &LoweredOp::SpillLoad { dst, slot, elem_ty } => {
                MachineOp::SpillLoad { dst, slot, elem_ty }
            }
            &LoweredOp::SpillStore { slot, src, elem_ty } => {
                MachineOp::SpillStore { slot, src, elem_ty }
            }
            LoweredOp::HostBarrier { op_tag, args, dst } => MachineOp::HostBarrier {
                op_tag: *op_tag,
                args: args.clone(),
                dst: *dst,
            },
            &LoweredOp::LoadExtend {
                dst,
                buf,
                idx,
                src_ty,
                ..
            } => MachineOp::Load {
                dst,
                buf,
                idx: idx.map_or(MachineOperand::Imm(0), MachineOperand::Reg),
                elem_ty: src_ty,
            },
            &LoweredOp::StorePack {
                lhs,
                rhs,
                src_ty,
                dst_ty,
                saturating,
                ..
            } => MachineOp::SimdPack {
                dst: lhs,
                lhs,
                rhs: rhs.unwrap_or(lhs),
                src_ty,
                dst_ty,
                saturating,
            },
            &LoweredOp::Cast { dst, src, .. } => MachineOp::Mov {
                dst,
                src: MachineOperand::Reg(src),
            },
            &LoweredOp::Alu {
                kind,
                dst,
                lhs,
                rhs,
                elem_ty,
            } => MachineOp::Alu {
                kind,
                dst,
                lhs,
                rhs,
                width_bits: elem_ty.bits(),
            },
            &LoweredOp::Shuffle {
                dst,
                lhs,
                rhs,
                lanes,
                ..
            } => MachineOp::SimdShuffle {
                dst,
                lhs,
                rhs,
                lanes,
            },
            &LoweredOp::MersenneRem { dst, src, k } => MachineOp::MersenneFold { dst, src, k },
            &LoweredOp::BarrettDiv {
                dst,
                src,
                mul_const,
                shift,
                signed,
                ..
            } => MachineOp::BarrettMulShift {
                dst,
                src,
                mul_const,
                shift,
                signed,
            },
            &LoweredOp::Unary {
                op: uk,
                dst,
                src,
                elem_ty,
            } => {
                let (kind, rhs) = match uk {
                    UnaryKind::Abs => (AluKind::Abs, MachineOperand::Reg(src)),
                    UnaryKind::Neg if elem_ty == ElemTy::F32 => {
                        (AluKind::Xor, MachineOperand::Imm(i64::from(0x8000_0000u32)))
                    }
                    UnaryKind::Neg if elem_ty == ElemTy::F64 => (
                        AluKind::Xor,
                        MachineOperand::Imm(0x8000_0000_0000_0000u64 as i64),
                    ),
                    _ => (AluKind::Sub, MachineOperand::Imm(0)),
                };
                MachineOp::Alu {
                    kind,
                    dst,
                    lhs: src,
                    rhs,
                    width_bits: if elem_ty == ElemTy::F32 {
                        32
                    } else if class.is_vec() {
                        class.lane_bits()
                    } else {
                        64
                    },
                }
            }
            &LoweredOp::Fma { dst, a, b, c } => MachineOp::SimdFma {
                dst,
                a,
                b,
                c,
                elem_ty: if matches!(class, SelectedClass::Scalar64 | SelectedClass::VecF64x4) {
                    ElemTy::F64
                } else {
                    ElemTy::F32
                },
                lanes: class.lanes(),
            },
            &LoweredOp::SimdMulI64Lo32 { dst, lhs, rhs, .. } => MachineOp::Alu {
                kind: AluKind::Mul,
                dst,
                lhs,
                rhs,
                width_bits: 128,
            },
            &LoweredOp::SimdHReduceSum { dst, .. } => MachineOp::Mov {
                dst,
                src: MachineOperand::Reg(dst),
            },
            &LoweredOp::SimdConstMask {
                kind,
                dst,
                lhs,
                mask,
                lanes,
            } => MachineOp::SimdConstMask {
                kind,
                dst,
                lhs,
                mask,
                lanes,
            },
            _ => MachineOp::NopMarker,
        };
        Self::new(op, class, sn, w)
    }

    pub(crate) fn mov(
        class: SelectedClass,
        dst: PhysReg,
        src: MachineOperand,
        sn: Option<NodeId>,
    ) -> Self {
        Self::from_op(LoweredOp::Mov { dst, src }, class, sn)
    }

    pub(crate) fn alu(
        class: SelectedClass,
        kind: AluKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        elem_ty: ElemTy,
        width_bits: u8,
        sn: Option<NodeId>,
    ) -> Self {
        let op = LoweredOp::Alu {
            kind,
            dst,
            lhs,
            rhs,
            elem_ty,
        };
        let w = MachineOp::Alu {
            kind,
            dst,
            lhs,
            rhs,
            width_bits,
        };
        Self::new(op, class, sn, w)
    }

    pub(crate) fn unary(
        class: SelectedClass,
        op: UnaryKind,
        dst: PhysReg,
        src: PhysReg,
        elem_ty: ElemTy,
        w_rhs: MachineOperand,
        sn: Option<NodeId>,
    ) -> Self {
        let kind = match op {
            UnaryKind::Abs => AluKind::Abs,
            UnaryKind::Neg => AluKind::Sub,
            _ => AluKind::Xor,
        };
        let w = MachineOp::Alu {
            kind,
            dst,
            lhs: src,
            rhs: w_rhs,
            width_bits: elem_ty.bits().max(32),
        };
        Self::new(
            LoweredOp::Unary {
                op,
                dst,
                src,
                elem_ty,
            },
            class,
            sn,
            w,
        )
    }

    pub(crate) fn cbr(
        kind: CmpKind,
        lhs: PhysReg,
        rhs: MachineOperand,
        invert: bool,
        target_block: usize,
        sn: Option<NodeId>,
    ) -> Self {
        Self::from_op(
            LoweredOp::CmpBranch {
                kind,
                lhs,
                rhs,
                invert,
                target_block,
            },
            SelectedClass::Scalar64,
            sn,
        )
    }

    pub(crate) fn br_if(
        cond: PhysReg,
        invert: bool,
        target_block: usize,
        sn: Option<NodeId>,
    ) -> Self {
        Self::from_op(
            LoweredOp::BranchIf {
                cond,
                invert,
                target_block,
            },
            SelectedClass::Scalar64,
            sn,
        )
    }

    pub(crate) fn jmp(target_block: usize, sn: Option<NodeId>) -> Self {
        Self::from_op(
            LoweredOp::Jump { target_block },
            SelectedClass::Scalar64,
            sn,
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredBlock {
    pub id: usize,
    pub region: RegionId,
    pub align16: bool,
    pub is_loop_header: bool,
    pub instrs: Vec<LoweredInstr>,
}

pub(crate) fn push_lowered_block(
    blocks: &mut Vec<LoweredBlock>,
    region: RegionId,
    align16: bool,
    is_loop_header: bool,
) -> usize {
    let id = blocks.len();
    blocks.push(LoweredBlock {
        id,
        region,
        align16,
        is_loop_header,
        instrs: Vec::new(),
    });
    id
}

impl LoweredBlock {
    pub(crate) fn push(
        &mut self,
        op: LoweredOp,
        class: SelectedClass,
        source_node: Option<NodeId>,
        witness_op: MachineOp,
    ) {
        self.instrs
            .push(LoweredInstr::new(op, class, source_node, witness_op));
    }

    pub(crate) fn emit(&mut self, op: LoweredOp, class: SelectedClass, sn: Option<NodeId>) {
        self.instrs.push(LoweredInstr::from_op(op, class, sn));
    }

    pub(crate) fn push_mov(&mut self, dst: PhysReg, src: MachineOperand) {
        self.emit(LoweredOp::Mov { dst, src }, SelectedClass::Scalar64, None);
    }

    pub(crate) fn mov_r(&mut self, d: PhysReg, s: PhysReg) {
        self.push_mov(d, MachineOperand::Reg(s));
    }

    pub(crate) fn push_alu(
        &mut self,
        class: SelectedClass,
        kind: AluKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        elem_ty: ElemTy,
        width_bits: u8,
    ) {
        self.instrs.push(LoweredInstr::alu(
            class, kind, dst, lhs, rhs, elem_ty, width_bits, None,
        ));
    }

    pub(crate) fn push_cmp_br(
        &mut self,
        kind: CmpKind,
        lhs: PhysReg,
        rhs: MachineOperand,
        target_block: usize,
    ) {
        self.instrs
            .push(LoweredInstr::cbr(kind, lhs, rhs, false, target_block, None));
    }

    pub(crate) fn push_jmp(&mut self, target_block: usize) {
        self.instrs.push(LoweredInstr::jmp(target_block, None));
    }

    pub(crate) fn push_ret(&mut self, vals: Vec<PhysReg>) {
        self.emit(LoweredOp::Ret { vals }, SelectedClass::Scalar64, None);
    }

    pub(crate) fn ret(&mut self, vals: Vec<PhysReg>) {
        self.push_ret(vals);
    }

    pub(crate) fn push_broadcast(
        &mut self,
        class: SelectedClass,
        dst: PhysReg,
        src: MachineOperand,
        elem_ty: ElemTy,
        lanes: u8,
        source_node: Option<NodeId>,
    ) {
        self.emit(
            LoweredOp::Broadcast {
                dst,
                src,
                elem_ty,
                lanes,
            },
            class,
            source_node,
        );
    }

    pub(crate) fn push_prefetch(
        &mut self,
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        elem_ty: ElemTy,
        source_node: Option<NodeId>,
    ) {
        self.emit(
            LoweredOp::Prefetch {
                buf,
                idx,
                disp,
                elem_ty,
            },
            SelectedClass::Scalar64,
            source_node,
        );
    }

    pub(crate) fn push_vzeroupper(&mut self) {
        self.emit(LoweredOp::VZeroUpper, SelectedClass::Scalar64, None);
    }

    pub(crate) fn push_slice_len(&mut self, dst: PhysReg, buf: u8) {
        self.emit(
            LoweredOp::SliceLen { dst, buf },
            SelectedClass::Scalar64,
            None,
        );
    }

    pub(crate) fn push_slice_len_of(
        &mut self,
        func: &Function,
        dst: PhysReg,
        buf: u8,
        source_node: Option<NodeId>,
    ) {
        if let Some(known) = func.bufs.get(usize::from(buf)).and_then(|b| {
            b.known_len()
                .or((b.lanes > 0).then_some(usize::from(b.lanes)))
        }) {
            self.mov_i(dst, known as i64);
        } else {
            self.emit(
                LoweredOp::SliceLen { dst, buf },
                SelectedClass::Scalar64,
                source_node,
            );
        }
    }

    pub(crate) fn push_load(
        &mut self,
        class: SelectedClass,
        dst: PhysReg,
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        elem_ty: ElemTy,
        vec_lanes: u8,
        source_node: Option<NodeId>,
    ) {
        self.emit(
            LoweredOp::Load {
                dst,
                buf,
                idx,
                disp,
                elem_ty,
                vec_lanes,
            },
            class,
            source_node,
        );
    }

    pub(crate) fn push_store(
        &mut self,
        class: SelectedClass,
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        src: PhysReg,
        elem_ty: ElemTy,
        vec_lanes: u8,
        source_node: Option<NodeId>,
    ) {
        self.emit(
            LoweredOp::Store {
                buf,
                idx,
                disp,
                src,
                elem_ty,
                vec_lanes,
            },
            class,
            source_node,
        );
    }
    pub(crate) fn mov_i(&mut self, d: PhysReg, v: i64) {
        self.push_mov(d, MachineOperand::Imm(v));
    }

    pub(crate) fn alu_s(
        &mut self,
        k: AluKind,
        d: PhysReg,
        l: PhysReg,
        r: MachineOperand,
        ty: ElemTy,
    ) {
        let cls = if ty.bytes() <= 4 {
            SelectedClass::Scalar32
        } else {
            SelectedClass::Scalar64
        };
        self.push_alu(cls, k, d, l, r, ty, ty.bits().max(32));
    }

    pub(crate) fn alu_r(&mut self, k: AluKind, d: PhysReg, l: PhysReg, r: PhysReg, ty: ElemTy) {
        self.alu_s(k, d, l, MachineOperand::Reg(r), ty);
    }

    pub(crate) fn alu_i(&mut self, k: AluKind, d: PhysReg, l: PhysReg, v: i64, ty: ElemTy) {
        self.alu_s(k, d, l, MachineOperand::Imm(v), ty);
    }

    pub(crate) fn valu_r(
        &mut self,
        cls: SelectedClass,
        k: AluKind,
        d: PhysReg,
        l: PhysReg,
        r: PhysReg,
        ty: ElemTy,
    ) {
        self.push_alu(cls, k, d, l, MachineOperand::Reg(r), ty, ty.bits());
    }

    pub(crate) fn valu_i(
        &mut self,
        cls: SelectedClass,
        k: AluKind,
        d: PhysReg,
        l: PhysReg,
        v: i64,
        ty: ElemTy,
    ) {
        self.push_alu(cls, k, d, l, MachineOperand::Imm(v), ty, ty.bits());
    }

    pub(crate) fn ld_s(
        &mut self,
        cls: SelectedClass,
        d: PhysReg,
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        ty: ElemTy,
    ) {
        self.push_load(cls, d, buf, idx, disp, ty, 0, None);
    }

    pub(crate) fn st_s(
        &mut self,
        cls: SelectedClass,
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        s: PhysReg,
        ty: ElemTy,
    ) {
        self.push_store(cls, buf, idx, disp, s, ty, 0, None);
    }

    pub(crate) fn vld(
        &mut self,
        cls: SelectedClass,
        d: PhysReg,
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        ty: ElemTy,
        lanes: u8,
    ) {
        self.push_load(cls, d, buf, idx, disp, ty, lanes, None);
    }

    pub(crate) fn vst(
        &mut self,
        cls: SelectedClass,
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        s: PhysReg,
        ty: ElemTy,
        lanes: u8,
    ) {
        self.push_store(cls, buf, idx, disp, s, ty, lanes, None);
    }

    pub(crate) fn cbr_r(&mut self, k: CmpKind, l: PhysReg, r: PhysReg, target: usize) {
        self.push_cmp_br(k, l, MachineOperand::Reg(r), target);
    }

    pub(crate) fn cbr_i(&mut self, k: CmpKind, l: PhysReg, v: i64, target: usize) {
        self.push_cmp_br(k, l, MachineOperand::Imm(v), target);
    }

    pub(crate) fn jmp(&mut self, target: usize) {
        self.push_jmp(target);
    }

    pub(crate) fn bcast_r(
        &mut self,
        cls: SelectedClass,
        d: PhysReg,
        s: PhysReg,
        ty: ElemTy,
        lanes: u8,
    ) {
        self.push_broadcast(cls, d, MachineOperand::Reg(s), ty, lanes, None);
    }

    pub(crate) fn bcast_i(
        &mut self,
        cls: SelectedClass,
        d: PhysReg,
        v: i64,
        ty: ElemTy,
        lanes: u8,
    ) {
        self.push_broadcast(cls, d, MachineOperand::Imm(v), ty, lanes, None);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedSimdInfo {
    pub class: SelectedClass,
    pub lanes: u8,
    pub block_bytes: usize,
    pub is_counted_loop: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredFunction {
    pub name: String,
    pub profile: ArchProfile,
    pub primary_class: SelectedClass,
    pub reg_map: RegMap,
    pub blocks: Vec<LoweredBlock>,
    pub scalar_param_regs: Vec<PhysReg>,
    pub scalar_param_tys: Vec<ElemTy>,
    pub buf_count: usize,
    pub buf_elems: Vec<ElemTy>,
    pub buf_lanes: Vec<u16>,
    pub buf_block_bytes: Vec<usize>,
    pub buf_readonly: Vec<bool>,
    pub buf_dyn_len: Vec<bool>,
    pub return_tys: Vec<ElemTy>,
    pub packed_info: Option<PackedSimdInfo>,
    pub has_theta: bool,
}

impl LoweredFunction {
    /// Infers exact emitted `(unroll, vec_w)` loop geometry directly from `blocks`,
    /// `packed_info`, and `func` buffer element types (zero crate/fn hardcoding).
    #[must_use]
    pub fn emitted_unroll_geometry(&self, func: &Function) -> (u64, u64) {
        let mut best_fma: Option<(u64, u64)> = None;
        let mut best_widen: Option<(u64, u64)> = None;
        let mut best_popcnt: Option<(u64, u64)> = None;
        for blk in &self.blocks {
            let is_self_loop = blk.instrs.iter().any(|i| {
                matches!(
                    i.op,
                    LoweredOp::CmpBranch { target_block, .. } if target_block == blk.id
                )
            });
            if !is_self_loop {
                continue;
            }
            let (mut fma_ops, mut fma_lanes, mut widen_lanes) = (0u64, 0u64, 0u64);
            let (mut popcnt_ops, mut max_iv_step) = (0u64, 0u64);
            for instr in &blk.instrs {
                match instr.op {
                    LoweredOp::Fma { .. } if instr.class.is_vec() => {
                        fma_ops += 1;
                        fma_lanes = fma_lanes.max(u64::from(instr.class.lanes()));
                    }
                    LoweredOp::LoadExtend {
                        idx: Some(_),
                        lanes,
                        ..
                    } if lanes >= 8 => {
                        widen_lanes = widen_lanes.max(u64::from(lanes));
                    }
                    LoweredOp::Unary {
                        op: UnaryKind::Popcnt,
                        elem_ty: ElemTy::U64,
                        ..
                    } => popcnt_ops += 1,
                    LoweredOp::Alu {
                        kind: AluKind::Add,
                        rhs: MachineOperand::Imm(step),
                        ..
                    } if instr.class == SelectedClass::Scalar64 && step > 0 => {
                        max_iv_step = max_iv_step.max(step as u64);
                    }
                    _ => {}
                }
            }
            if fma_ops > 0 && fma_lanes > 0 {
                let cand = (fma_ops, fma_lanes);
                if best_fma.is_none_or(|b| cand.0 * cand.1 > b.0 * b.1) {
                    best_fma = Some(cand);
                }
            }
            if widen_lanes > 0 {
                let unroll = (max_iv_step / widen_lanes).max(1);
                let cand = (unroll, widen_lanes);
                if best_widen.is_none_or(|b| cand.0 * cand.1 > b.0 * b.1) {
                    best_widen = Some(cand);
                }
            }
            if popcnt_ops >= 2 {
                let has_byte_in = func
                    .bufs
                    .iter()
                    .any(|b| matches!(b.elem_ty, ElemTy::U8 | ElemTy::I8))
                    || self
                        .buf_elems
                        .iter()
                        .any(|t| matches!(t, ElemTy::U8 | ElemTy::I8));
                let cand = if has_byte_in {
                    (popcnt_ops, 8)
                } else {
                    (2, popcnt_ops.max(4))
                };
                if best_popcnt.is_none_or(|b| cand.0 * cand.1 > b.0 * b.1) {
                    best_popcnt = Some(cand);
                }
            }
        }
        if let Some(geom) = best_fma.or(best_widen).or(best_popcnt) {
            return geom;
        }
        if let Some(pi) = self.packed_info {
            return (1, u64::from(pi.lanes.max(1)));
        }
        (1, 0)
    }

    /// Returns the minimum emitted vector-loop stride `unroll * vec_w` in elements.
    #[must_use]
    pub fn vec_unroll_elems(&self, func: &Function) -> u16 {
        let (unroll, vec_w) = self.emitted_unroll_geometry(func);
        u16::try_from(unroll.saturating_mul(vec_w)).unwrap_or(u16::MAX)
    }
}

#[must_use]
pub fn node_domain(
    func: &Function,
    safety: Option<&SafetyWitness>,
    region: RegionId,
    node: NodeId,
) -> ValueDomain {
    if let Some(sw) = safety
        && let Some(reg_inv) = sw.regions.get(&region)
    {
        if let Some(&dom) = reg_inv.exit_state.values.get(&node) {
            return dom;
        }
        if let Some(inv) = &reg_inv.loop_invariant
            && let Some(&dom) = inv.values.get(&node)
        {
            return dom;
        }
        if let Some(&dom) = reg_inv.entry_state.values.get(&node) {
            return dom;
        }
    }
    func.nodes.get(node).map_or_else(ValueDomain::top, |n| {
        n.domain_hint.unwrap_or_else(|| n.ty.natural_domain())
    })
}

pub(super) fn op_to_alu(op: &Op) -> Option<(AluKind, NodeId, NodeId)> {
    match *op {
        Op::Add(a, b) => Some((AluKind::Add, a, b)),
        Op::Sub(a, b) => Some((AluKind::Sub, a, b)),
        Op::Mul(a, b) => Some((AluKind::Mul, a, b)),
        Op::Div(a, b) => Some((AluKind::Div, a, b)),
        Op::Rem(a, b) => Some((AluKind::Rem, a, b)),
        Op::Shl(a, b) => Some((AluKind::Shl, a, b)),
        Op::Shr(a, b) => Some((AluKind::Shr, a, b)),
        Op::Ushr(a, b) => Some((AluKind::Ushr, a, b)),
        Op::BitAnd(a, b) => Some((AluKind::And, a, b)),
        Op::BitOr(a, b) => Some((AluKind::Or, a, b)),
        Op::BitXor(a, b) => Some((AluKind::Xor, a, b)),
        Op::Min(a, b) => Some((AluKind::Min, a, b)),
        Op::Max(a, b) => Some((AluKind::Max, a, b)),
        _ => None,
    }
}

#[must_use]
pub const fn invert_cmp_kind(kind: CmpKind) -> CmpKind {
    kind.negate()
}

#[must_use]
pub const fn flip_cmp_kind(kind: CmpKind) -> CmpKind {
    kind.flip()
}

pub(super) fn is_zero_extended_bool(func: &Function, nid: NodeId, depth: u8) -> bool {
    let node = &func.nodes[nid];
    match node.op {
        Op::Cmp(..) => true,
        _ if node.ty == ElemTy::Bool
            && !matches!(node.op, Op::Load { .. } | Op::RegionArg { .. }) =>
        {
            true
        }
        Op::Select { cond, t_val, f_val } if depth > 0 => {
            is_zero_extended_bool(func, cond, depth - 1)
                && matches!(func.nodes[t_val].op, Op::ConstInt(1))
                && matches!(func.nodes[f_val].op, Op::ConstInt(0))
        }
        Op::Cast {
            val,
            to: ElemTy::U32 | ElemTy::U64,
            signed: false,
        } if depth > 0 => is_zero_extended_bool(func, val, depth - 1),
        _ => false,
    }
}

pub(super) fn is_discharged(
    safety: Option<&SafetyWitness>,
    region: RegionId,
    node: NodeId,
    is_bounds: bool,
) -> bool {
    let Some(sw) = safety else { return false };
    sw.obligations.iter().any(|ob| {
        ob.region == region
            && ob.node == node
            && if is_bounds {
                matches!(ob.kind, ObligationKind::BufferBounds { .. })
            } else {
                matches!(
                    ob.kind,
                    ObligationKind::ExplicitAssert
                        | ObligationKind::DivZero
                        | ObligationKind::ShiftBounds { .. }
                        | ObligationKind::IntegerOverflow { .. }
                        | ObligationKind::BufferBounds { .. }
                        | ObligationKind::BufferInit { .. }
                        | ObligationKind::BufferAlive { .. }
                        | ObligationKind::NoAlias { .. }
                )
            }
    })
}
