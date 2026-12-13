//! Binary-structured, in-memory proof witness, rewrite-trace, lowering,
//! and danger-signal types shared across `zero-opt`, `zero-asm`, and `zero-tcb`.

use std::collections::BTreeMap;
use std::fmt;

use crate::ir::lattice::{ArchProfile, CmpKind, NodeId, ReducedState, RegionId};
use crate::ir::rvsdg::{ElemTy, MemSliceToken, Op};

/// Semantic damage signals emitted when verification, allocation, or TCB
/// checking detects an unprovable safety obligation or tampered artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DangerSignal {
    FaultOob {
        node: NodeId,
        buf: u8,
        idx_lo: i128,
        idx_hi: i128,
        limit: i128,
    },
    FaultDiv0 {
        node: NodeId,
    },
    FaultShift {
        node: NodeId,
        shift_lo: i128,
        shift_hi: i128,
        width: u8,
    },
    FaultOverflow {
        node: NodeId,
    },
    FaultUaf {
        node: NodeId,
        buf: u8,
        generation: u32,
    },
    FaultUninit {
        node: NodeId,
        buf: u8,
        idx_lo: i128,
        idx_hi: i128,
    },
    FaultDoubleFree {
        node: NodeId,
        buf: u8,
        generation: u32,
    },
    FaultAlias {
        node: NodeId,
        buf_a: u8,
        buf_b: u8,
        alias_group: u16,
    },
    RegisterSpill {
        profile: ArchProfile,
        peak_gprs: usize,
        max_gprs: usize,
        peak_vecs: usize,
        max_vecs: usize,
    },
    HoistedPastGuard {
        node: NodeId,
        guard: NodeId,
        region: RegionId,
    },
    TcbRefinementFailure {
        node: NodeId,
        detail: String,
    },
    MalformedBinary {
        detail: String,
    },
}

impl fmt::Display for DangerSignal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FaultOob {
                node,
                buf,
                idx_lo,
                idx_hi,
                limit,
            } => write!(
                f,
                "OOB fault at node {node} buf {buf}: idx [{idx_lo}, {idx_hi}] outside 0..{limit}"
            ),
            Self::FaultDiv0 { node } => {
                write!(f, "div/rem fault at node {node} (zero or MIN / -1)")
            }
            Self::FaultShift {
                node,
                shift_lo,
                shift_hi,
                width,
            } => write!(
                f,
                "shift fault at node {node}: [{shift_lo}, {shift_hi}] outside 0..{width}"
            ),
            Self::FaultOverflow { node } => write!(f, "integer overflow at node {node}"),
            Self::FaultUaf {
                node,
                buf,
                generation,
            } => write!(
                f,
                "use-after-free at node {node} buf {buf} (gen {generation})"
            ),
            Self::FaultUninit {
                node,
                buf,
                idx_lo,
                idx_hi,
            } => write!(
                f,
                "uninitialized read at node {node} buf {buf} idx [{idx_lo}, {idx_hi}]"
            ),
            Self::FaultDoubleFree {
                node,
                buf,
                generation,
            } => write!(f, "double-free at node {node} buf {buf} (gen {generation})"),
            Self::FaultAlias {
                node,
                buf_a,
                buf_b,
                alias_group,
            } => write!(
                f,
                "aliasing violation at node {node} bufs ({buf_a}, {buf_b}) group {alias_group}"
            ),
            Self::RegisterSpill {
                profile,
                peak_gprs,
                max_gprs,
                peak_vecs,
                max_vecs,
            } => write!(
                f,
                "register spill on {}: gprs {peak_gprs}/{max_gprs}, vecs {peak_vecs}/{max_vecs}",
                profile.name()
            ),
            Self::HoistedPastGuard {
                node,
                guard,
                region,
            } => write!(
                f,
                "hoisted op at node {node} past guard {guard} in region {region}"
            ),
            Self::TcbRefinementFailure { node, detail } => {
                write!(f, "TCB refinement failure at node {node}: {detail}")
            }
            Self::MalformedBinary { detail } => write!(f, "malformed binary/IR: {detail}"),
        }
    }
}

impl std::error::Error for DangerSignal {}

/// Category of safety obligation discharged by `SafetyWitness`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ObligationKind {
    DivZero,
    ShiftBounds {
        width: u8,
    },
    IntegerOverflow {
        signed: bool,
        bits: u8,
    },
    BufferBounds {
        buf: u8,
        k: i64,
    },
    BufferInit {
        buf: u8,
    },
    BufferAlive {
        buf: u8,
    },
    NoAlias {
        buf_a: u8,
        buf_b: u8,
        alias_group: u16,
    },
    ExplicitAssert,
}

/// Strategy hint enabling polynomial-time TCB checking without fixpoint search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofHint {
    IntervalBounds,
    DbmDiff {
        lhs: NodeId,
        rhs: NodeId,
        max_diff: i128,
    },
    ShadowEpochInit {
        buf: u8,
    },
    UnreachableRegion,
}

/// Discharged safety obligation attached to a node and region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetyObligation {
    pub region: RegionId,
    pub node: NodeId,
    pub kind: ObligationKind,
    pub proof_hint: ProofHint,
}

/// Inductive abstract-state snapshot for a single RVSDG region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionInvariant {
    pub region: RegionId,
    pub entry_state: ReducedState,
    pub exit_state: ReducedState,
    pub loop_invariant: Option<ReducedState>,
}

/// Complete inductive safety witness passed from `zero-opt` to `zero-tcb`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SafetyWitness {
    pub function_name: String,
    pub regions: BTreeMap<RegionId, RegionInvariant>,
    pub obligations: Vec<SafetyObligation>,
}

/// Lean-4-verified algebraic and bitvector rewrite theorem identifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AxiomId {
    BarrettUnsigned,
    BarrettSigned,
    MersenneRem,
    CrtMeet,
    AddZero,
    SubZero,
    SubSelf,
    MulOne,
    MulZero,
    MulPow2,
    DivPow2,
    RemPow2,
    ShiftZero,
    ShiftCoalesce,
    ShiftMask,
    ShiftMaskAlign,
    MaskRedundant,
    XorSelf,
    SelectConst,
    VpackusdwSafe,
    VpackuswbSafe,
    StoreForward,
    DeadBranch,
    CseIdentical,
    FmaFuse,
    BoundsElim,
    PaethAbsDiff,
    ZigzagEncode,
    DbmTriangle,
    DbmOobDischarge,
    PureGammaToSelect,
    SelectBoolIdentity,
    ConstTripThetaUnroll,
    HostEffectBarrier,
    StripMineLoop,
    ColdPathSpill,
    IsleBasisRule,
    MulSmallConstShiftAdd,
    DisjointSliceCommute,
    PureDagInline,
}

/// Canonical alias for `AxiomId` rewrite rules checked by `zero-tcb`.
pub type RewriteRule = AxiomId;

/// Side conditions checked by `zero-tcb::check_rewrites` against `SafetyWitness`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SideCondition {
    NonNeg(NodeId),
    InRange {
        node: NodeId,
        lo: i128,
        hi: i128,
    },
    Congruent {
        node: NodeId,
        modulus: i128,
        rem: i128,
    },
    BarrettValid {
        divisor: i64,
        max_x: i64,
        mul_const: i64,
        shift: u8,
    },
    MersenneValid {
        k: u8,
        max_x: i128,
    },
    DbmDiffLe {
        lhs: NodeId,
        rhs: NodeId,
        bound: i128,
    },
    BranchPredConst {
        pred: NodeId,
        val: bool,
    },
    NoInterveningStore {
        mem_before: NodeId,
        mem_after: NodeId,
        buf: u8,
    },
    ConstTripCount {
        trip_count: u16,
    },
    StripMineFactor {
        vec_lanes: u8,
        trip_node: NodeId,
    },
    DisjointStackSlot {
        slot: u16,
        frame_bytes: u32,
    },
    DisjointAliasSlices {
        earlier: NodeId,
        later: NodeId,
        earlier_token: MemSliceToken,
        later_token: MemSliceToken,
    },
    PureCalleeSite {
        callee_fid: usize,
        callee_hash: u64,
        arg_count: u8,
        buf_count: u8,
        mem_in: NodeId,
        mem_out: NodeId,
        target_region: RegionId,
        buf_map: Vec<(u8, u8)>,
        node_map: Vec<(NodeId, NodeId)>,
    },
}

/// Borrowed view of `SideCondition::PureCalleeSite` fields.
pub struct PureCalleeSiteRef<'a> {
    pub callee_fid: usize,
    pub callee_hash: u64,
    pub arg_count: u8,
    pub buf_count: u8,
    pub mem_in: NodeId,
    pub mem_out: NodeId,
    pub target_region: RegionId,
    pub buf_map: &'a [(u8, u8)],
    pub node_map: &'a [(NodeId, NodeId)],
}

impl SideCondition {
    /// Returns a borrowed view if `self` is `PureCalleeSite`.
    #[must_use]
    pub fn as_pure_callee_site(&self) -> Option<PureCalleeSiteRef<'_>> {
        match self {
            Self::PureCalleeSite {
                callee_fid,
                callee_hash,
                arg_count,
                buf_count,
                mem_in,
                mem_out,
                target_region,
                buf_map,
                node_map,
            } => Some(PureCalleeSiteRef {
                callee_fid: *callee_fid,
                callee_hash: *callee_hash,
                arg_count: *arg_count,
                buf_count: *buf_count,
                mem_in: *mem_in,
                mem_out: *mem_out,
                target_region: *target_region,
                buf_map,
                node_map,
            }),
            _ => None,
        }
    }
}

/// Single e-graph / ISLE rewrite step recorded for TCB verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewriteStep {
    pub region: RegionId,
    pub before_node: NodeId,
    pub after_node: NodeId,
    pub axiom: AxiomId,
    pub side_conditions: Vec<SideCondition>,
}

/// Ordered sequence of verified rewrite steps transforming input RVSDG into optimized RVSDG.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RewriteTrace {
    pub steps: Vec<RewriteStep>,
}

/// Physical register class (`Gpr` vs `Vec`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegClass {
    Gpr,
    Vec,
}

/// Physical target register identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PhysReg {
    pub class: RegClass,
    pub index: u8,
}

impl PhysReg {
    /// Constructs a general-purpose register handle.
    #[must_use]
    pub const fn gpr(index: u8) -> Self {
        Self {
            class: RegClass::Gpr,
            index,
        }
    }

    /// Constructs a vector register handle.
    #[must_use]
    pub const fn vec(index: u8) -> Self {
        Self {
            class: RegClass::Vec,
            index,
        }
    }
}

/// Register-to-register transfer in a sequentialized `Theta` back-edge schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ParallelMove {
    pub dst: PhysReg,
    pub src: PhysReg,
}

/// Alias for `ParallelMove`.
pub type RegMove = ParallelMove;

/// SSA chordal graph coloring output emitted by `zero-opt::chordal_ra`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RegMap {
    pub profile: ArchProfile,
    pub assignments: BTreeMap<NodeId, PhysReg>,
    pub buf_regs: BTreeMap<u8, PhysReg>,
    pub buf_len_regs: BTreeMap<u8, PhysReg>,
    pub callee_saved: Vec<PhysReg>,
    pub loop_back_edges: BTreeMap<RegionId, Vec<ParallelMove>>,
    pub scratch_gpr: Option<PhysReg>,
    pub scratch_vec: Option<PhysReg>,
    pub hoisted_consts: Vec<(NodeId, i64, PhysReg)>,
    pub peak_gprs: usize,
    pub peak_vecs: usize,
    pub spills: usize,
    pub stack_slots: BTreeMap<NodeId, u16>,
    pub frame_bytes: u32,
    pub hot_spills: usize,
}

impl RegMap {
    /// Iterates over all physical registers reserved for buffer pointers and dynamic slice lengths.
    pub fn all_buf_regs(&self) -> impl Iterator<Item = PhysReg> + '_ {
        self.buf_regs
            .values()
            .chain(self.buf_len_regs.values())
            .copied()
    }
}

/// Operand of a symbolic lowered machine instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MachineOperand {
    Reg(PhysReg),
    Imm(i64),
    Mem {
        buf: u8,
        index: Option<PhysReg>,
        disp: i32,
        elem_bytes: u8,
    },
    StackSlot(u16),
}

/// Arithmetic / bitwise ALU kind for `MachineOp::Alu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AluKind {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
    Ushr,
    And,
    Or,
    Xor,
    Abs,
    Min,
    Max,
    FAdd,
    FSub,
    FMul,
    FDiv,
}

/// Symbolic register-transfer representation of lowered machine instructions
/// checked by `zero-tcb::check_lowering`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MachineOp {
    Mov {
        dst: PhysReg,
        src: MachineOperand,
    },
    Alu {
        kind: AluKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        width_bits: u8,
    },
    Cmp {
        kind: CmpKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
    },
    Select {
        dst: PhysReg,
        cond: PhysReg,
        t_val: PhysReg,
        f_val: PhysReg,
    },
    Load {
        dst: PhysReg,
        buf: u8,
        idx: MachineOperand,
        elem_ty: ElemTy,
    },
    Store {
        buf: u8,
        idx: MachineOperand,
        src: PhysReg,
        elem_ty: ElemTy,
    },
    SimdPack {
        dst: PhysReg,
        lhs: PhysReg,
        rhs: PhysReg,
        src_ty: ElemTy,
        dst_ty: ElemTy,
        saturating: bool,
    },
    /// Alignment, prefetch, prologue/epilogue, or ABI marker that neither reads
    /// nor writes tracked SSA registers.
    NopMarker,
    SimdBroadcast {
        dst: PhysReg,
        src: PhysReg,
        lanes: u8,
    },
    /// Immediate or memory-lane SIMD broadcast that reads no source register and
    /// defines `dst`.
    SimdBroadcastConst {
        dst: PhysReg,
        lanes: u8,
    },
    SimdShuffle {
        dst: PhysReg,
        lhs: PhysReg,
        rhs: PhysReg,
        lanes: u8,
    },
    BarrettMulShift {
        dst: PhysReg,
        src: PhysReg,
        mul_const: i64,
        shift: u8,
        signed: bool,
    },
    MersenneFold {
        dst: PhysReg,
        src: PhysReg,
        k: u8,
    },
    BranchIf {
        cond: PhysReg,
        target_block: usize,
    },
    /// Macro-fused comparison and conditional branch (`cmp; jcc`) that reads
    /// `lhs` (and any register inside `rhs`) without writing a dummy GPR.
    CmpBranch {
        kind: CmpKind,
        lhs: PhysReg,
        rhs: MachineOperand,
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
    SimdFma {
        dst: PhysReg,
        a: PhysReg,
        b: PhysReg,
        c: PhysReg,
        elem_ty: ElemTy,
        lanes: u8,
    },
    StackArgLoad {
        dst: PhysReg,
        arg_index: u16,
    },
    SimdConstMask {
        kind: AluKind,
        dst: PhysReg,
        lhs: PhysReg,
        mask: [u8; 32],
        lanes: u8,
    },
}

/// Single lowered machine instruction tied to its origin RVSDG node and byte length.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MachineInstr {
    pub op: MachineOp,
    pub source_node: Option<NodeId>,
    pub byte_len: u8,
}

/// Symbolic lowering witness for one lowered basic block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockLoweringWitness {
    pub block_id: usize,
    pub region: RegionId,
    pub byte_offset: usize,
    pub byte_len: usize,
    pub instrs: Vec<MachineInstr>,
}

/// Emitted executable or object container format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryFormat {
    Elf64Exec,
    Elf64Rel,
    Wasm32,
}

/// Structural layout and `W^X` security invariants of an emitted binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryLayout {
    pub format: BinaryFormat,
    pub entry_offset: usize,
    pub code_offset: usize,
    pub code_len: usize,
    pub const_pool_len: usize,
    pub stack_nx: bool,
    pub wx_enforced: bool,
}

/// Complete lowering equivalence witness emitted by `zero-asm` for `zero-tcb`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EquivWitness {
    pub profile: ArchProfile,
    pub reg_map: RegMap,
    pub blocks: Vec<BlockLoweringWitness>,
    pub layout: BinaryLayout,
    pub bytes: Vec<u8>,
}

/// Verification proof tier classifying the mathematical guarantee certified by `zero-tcb`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProofTier {
    /// Bit-exact quantifier-free bitvector proof (`QF_BV`) with zero floating-point
    /// approximations and zero opaque host effect barriers.
    BitExactQFBV,
    /// Floating-point safety proof (`F32` / `SimdFma`) guaranteeing memory/control-flow
    /// safety under IEEE-754 non-associative arithmetic.
    FloatApproxSafety,
    /// MIR barrier safety proof where opaque `Op::HostEffect` calls constrain
    /// value domains to `Top` across effect boundaries.
    MirBarrierSafety,
}

impl ProofTier {
    /// Returns the canonical machine-readable identifier for this proof tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BitExactQFBV => "bit-exact-qfbv",
            Self::FloatApproxSafety => "float-approx-safety",
            Self::MirBarrierSafety => "mir-barrier-safety",
        }
    }
}

/// Machine-readable summary of verified TCB guarantees and explicit caller/domain boundaries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrustBoundary {
    pub tcb_def_init_checked: bool,
    pub no_opcode_punning: bool,
    pub packed_dbm_active: bool,
    pub requires_caller_noalias: bool,
    pub max_gprs_certified: usize,
    pub byte_tv_domain: String,
    pub lean_refinement_mode: String,
    pub axioms_sha256: String,
    pub tcb_spec_sha256: String,
    pub proof_tier: ProofTier,
    pub vex_opcode_checked: bool,
    pub host_effect_count: usize,
    pub float_ops_present: bool,
}

/// Pure, total, exhaustive structural homomorphism remapping node, buffer, and region IDs in `Op`.
#[must_use]
pub fn remap_op_struct(
    op: &Op,
    phi: &[Option<NodeId>],
    bmap: &[u8],
    rm: &BTreeMap<RegionId, RegionId>,
) -> Option<Op> {
    let n = |id: NodeId| phi.get(id).copied().flatten();
    let b = |buf: u8| bmap.get(usize::from(buf)).copied();
    let r = |reg: RegionId| rm.get(&reg).copied();
    let ns = |ids: &[NodeId]| ids.iter().map(|&id| n(id)).collect::<Option<Vec<_>>>();
    let rs = |ids: &[RegionId]| ids.iter().map(|&id| r(id)).collect::<Option<Vec<_>>>();
    match op {
        Op::RegionArg { region, index } => Some(Op::RegionArg {
            region: r(*region)?,
            index: *index,
        }),
        Op::Gamma {
            pred,
            inputs,
            branches,
            output_tys,
        } => Some(Op::Gamma {
            pred: n(*pred)?,
            inputs: ns(inputs)?,
            branches: rs(branches)?,
            output_tys: output_tys.clone(),
        }),
        Op::Theta {
            inputs,
            body,
            output_tys,
        } => Some(Op::Theta {
            inputs: ns(inputs)?,
            body: r(*body)?,
            output_tys: output_tys.clone(),
        }),
        Op::Project { owner, index } => Some(Op::Project {
            owner: n(*owner)?,
            index: *index,
        }),
        Op::ConstInt(x) => Some(Op::ConstInt(*x)),
        Op::ConstF32(x) => Some(Op::ConstF32(*x)),
        Op::ConstF64(x) => Some(Op::ConstF64(*x)),
        Op::MemInit => Some(Op::MemInit),
        Op::BufPtr(buf) => Some(Op::BufPtr(b(*buf)?)),
        Op::SliceLen(buf) => Some(Op::SliceLen(b(*buf)?)),
        Op::Alloc { mem, buf, len } => Some(Op::Alloc {
            mem: n(*mem)?,
            buf: b(*buf)?,
            len: n(*len)?,
        }),
        Op::Free { mem, buf } => Some(Op::Free {
            mem: n(*mem)?,
            buf: b(*buf)?,
        }),
        Op::Init { mem, buf, idx } => Some(Op::Init {
            mem: n(*mem)?,
            buf: b(*buf)?,
            idx: n(*idx)?,
        }),
        Op::Load { mem, buf, idx } => Some(Op::Load {
            mem: n(*mem)?,
            buf: b(*buf)?,
            idx: n(*idx)?,
        }),
        Op::Store { mem, buf, idx, val } => Some(Op::Store {
            mem: n(*mem)?,
            buf: b(*buf)?,
            idx: n(*idx)?,
            val: n(*val)?,
        }),
        Op::BoundsCheck { idx, len } => Some(Op::BoundsCheck {
            idx: n(*idx)?,
            len: n(*len)?,
        }),
        Op::SafetyAssert { mem, cond, kind } => Some(Op::SafetyAssert {
            mem: n(*mem)?,
            cond: n(*cond)?,
            kind: *kind,
        }),
        Op::HostEffect { mem, op_tag, args } => Some(Op::HostEffect {
            mem: n(*mem)?,
            op_tag: *op_tag,
            args: ns(args)?,
        }),
        Op::CheckGen {
            mem,
            buf,
            expected_gen,
        } => Some(Op::CheckGen {
            mem: n(*mem)?,
            buf: b(*buf)?,
            expected_gen: *expected_gen,
        }),
        Op::Add(x, y) => Some(Op::Add(n(*x)?, n(*y)?)),
        Op::Sub(x, y) => Some(Op::Sub(n(*x)?, n(*y)?)),
        Op::Mul(x, y) => Some(Op::Mul(n(*x)?, n(*y)?)),
        Op::Div(x, y) => Some(Op::Div(n(*x)?, n(*y)?)),
        Op::Rem(x, y) => Some(Op::Rem(n(*x)?, n(*y)?)),
        Op::Shl(x, y) => Some(Op::Shl(n(*x)?, n(*y)?)),
        Op::Shr(x, y) => Some(Op::Shr(n(*x)?, n(*y)?)),
        Op::Ushr(x, y) => Some(Op::Ushr(n(*x)?, n(*y)?)),
        Op::BitAnd(x, y) => Some(Op::BitAnd(n(*x)?, n(*y)?)),
        Op::BitOr(x, y) => Some(Op::BitOr(n(*x)?, n(*y)?)),
        Op::BitXor(x, y) => Some(Op::BitXor(n(*x)?, n(*y)?)),
        Op::BitNot(x) => Some(Op::BitNot(n(*x)?)),
        Op::Neg(x) => Some(Op::Neg(n(*x)?)),
        Op::Popcnt(x) => Some(Op::Popcnt(n(*x)?)),
        Op::Tzcnt(x) => Some(Op::Tzcnt(n(*x)?)),
        Op::Lzcnt(x) => Some(Op::Lzcnt(n(*x)?)),
        Op::Cmp(k, x, y) => Some(Op::Cmp(*k, n(*x)?, n(*y)?)),
        Op::Select { cond, t_val, f_val } => Some(Op::Select {
            cond: n(*cond)?,
            t_val: n(*t_val)?,
            f_val: n(*f_val)?,
        }),
        Op::Cast { val, to, signed } => Some(Op::Cast {
            val: n(*val)?,
            to: *to,
            signed: *signed,
        }),
        Op::Fma(x, y, z) => Some(Op::Fma(n(*x)?, n(*y)?, n(*z)?)),
        Op::Abs(x) => Some(Op::Abs(n(*x)?)),
        Op::Min(x, y) => Some(Op::Min(n(*x)?, n(*y)?)),
        Op::Max(x, y) => Some(Op::Max(n(*x)?, n(*y)?)),
        Op::FSqrt(x) => Some(Op::FSqrt(n(*x)?)),
        Op::Broadcast { val, lanes } => Some(Op::Broadcast {
            val: n(*val)?,
            lanes: *lanes,
        }),
        Op::Shuffle {
            lhs,
            rhs,
            mask,
            lanes,
        } => Some(Op::Shuffle {
            lhs: n(*lhs)?,
            rhs: n(*rhs)?,
            mask: *mask,
            lanes: *lanes,
        }),
        Op::BarrettDiv {
            val,
            divisor,
            mul_const,
            shift,
            signed,
        } => Some(Op::BarrettDiv {
            val: n(*val)?,
            divisor: *divisor,
            mul_const: *mul_const,
            shift: *shift,
            signed: *signed,
        }),
        Op::MersenneRem { val, k } => Some(Op::MersenneRem {
            val: n(*val)?,
            k: *k,
        }),
        Op::NarrowPack {
            lhs,
            rhs,
            src_ty,
            dst_ty,
            saturating,
        } => Some(Op::NarrowPack {
            lhs: n(*lhs)?,
            rhs: n(*rhs)?,
            src_ty: *src_ty,
            dst_ty: *dst_ty,
            saturating: *saturating,
        }),
    }
}
