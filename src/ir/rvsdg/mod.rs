//! Typed Regionalized Value State Dependence Graph (RVSDG) carrier.
//!
//! All frontends (`zero-fe`), optimizer passes (`zero-opt`), code generators
//! (`zero-asm`), and the trusted checking base (`zero-tcb`) operate directly
//! over `RvsdgModule` in memory with zero text serialization.

use std::collections::BTreeMap;

use crate::ir::lattice::{CmpKind, NodeId, RegionId, ValueDomain};
use crate::ir::witness::{DangerSignal, ObligationKind};

/// Primitive element and token types carried by RVSDG nodes and buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ElemTy {
    I8,
    I16,
    I32,
    #[default]
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Bool,
    Ptr,
    MemToken,
}

impl ElemTy {
    const ALL: [(Self, &'static str, u8, u8, i128, i128); 13] = [
        (Self::I8, "i8", 0, 8, i8::MIN as i128, i8::MAX as i128),
        (Self::I16, "i16", 1, 16, i16::MIN as i128, i16::MAX as i128),
        (Self::I32, "i32", 2, 32, i32::MIN as i128, i32::MAX as i128),
        (Self::I64, "i64", 3, 64, i64::MIN as i128, i64::MAX as i128),
        (Self::U8, "u8", 0, 8, 0, u8::MAX as i128),
        (Self::U16, "u16", 1, 16, 0, u16::MAX as i128),
        (Self::U32, "u32", 2, 32, 0, u32::MAX as i128),
        (Self::U64, "u64", 3, 64, 0, u64::MAX as i128),
        (Self::F32, "f32", 2, 32, i64::MIN as i128, u64::MAX as i128),
        (Self::F64, "f64", 3, 64, i64::MIN as i128, u64::MAX as i128),
        (Self::Bool, "bool", 0, 1, 0, 1),
        (Self::Ptr, "ptr", 3, 64, i64::MIN as i128, u64::MAX as i128),
        (Self::MemToken, "mem", 0, 0, 0, 0),
    ];

    const fn meta(self) -> (Self, &'static str, u8, u8, i128, i128) {
        let idx = self as usize;
        if idx < Self::ALL.len() {
            Self::ALL[idx]
        } else {
            Self::ALL[3]
        }
    }

    /// Log2 byte width (`0..=3`) for scalar and vector address scaling.
    #[must_use]
    pub const fn scale_shift(self) -> u8 {
        self.meta().2
    }

    /// Storage size in bytes (`0` for `MemToken`).
    #[must_use]
    pub const fn bytes(self) -> u8 {
        match self {
            Self::MemToken => 0,
            _ => 1u8 << self.scale_shift(),
        }
    }

    /// Bit width (`1` for `Bool`, `0` for `MemToken`, `8..=64` otherwise).
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.meta().3
    }

    /// Returns `true` for signed integer types (`I8..=I64`).
    #[must_use]
    pub const fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    /// Returns `true` for unsigned integer types (`U8..=U64`, `Bool`).
    #[must_use]
    pub const fn is_unsigned(self) -> bool {
        matches!(
            self,
            Self::U8 | Self::U16 | Self::U32 | Self::U64 | Self::Bool
        )
    }

    /// Returns `true` for integer/boolean arithmetic types.
    #[must_use]
    pub const fn is_int(self) -> bool {
        self.is_signed() || self.is_unsigned()
    }

    /// Returns `true` for IEEE-754 `F32` and `F64`.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    /// Returns `true` for linear memory state tokens.
    #[must_use]
    pub const fn is_mem_token(self) -> bool {
        matches!(self, Self::MemToken)
    }

    /// Returns `true` for machine pointers.
    #[must_use]
    pub const fn is_ptr(self) -> bool {
        matches!(self, Self::Ptr)
    }

    /// Maximum SIMD lane count in a 256-bit AVX2 vector register.
    #[must_use]
    pub const fn max_lanes_avx2(self) -> usize {
        match self {
            Self::I8 | Self::U8 | Self::Bool => 32,
            Self::I16 | Self::U16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 8,
            Self::I64 | Self::U64 | Self::F64 | Self::Ptr | Self::MemToken => 4,
        }
    }

    /// Maximum SIMD lane count in a 512-bit AVX-512 vector register.
    #[must_use]
    pub const fn max_lanes_avx512(self) -> usize {
        self.max_lanes_avx2() * 2
    }

    /// Canonical Rust source type name.
    #[must_use]
    pub const fn rust_name(self) -> &'static str {
        self.meta().1
    }

    /// Parses a primitive Rust type name (`isize`/`usize` map to `I64`/`U64`).
    #[must_use]
    pub fn from_rust_name(name: &str) -> Option<Self> {
        match name {
            "isize" => Some(Self::I64),
            "usize" => Some(Self::U64),
            _ => Self::ALL.iter().find(|t| t.1 == name).map(|t| t.0),
        }
    }

    /// Natural abstract value domain for this element type.
    #[must_use]
    pub const fn natural_domain(self) -> ValueDomain {
        match self {
            Self::F32 | Self::F64 | Self::Ptr => ValueDomain::top(),
            _ => ValueDomain::range(self.meta().4, self.meta().5),
        }
    }

    /// Truncates or sign-extends a 128-bit integer according to this element type.
    #[must_use]
    pub const fn cast_i128(self, v: i128) -> i128 {
        match self {
            Self::I8 => (v as i8) as i128,
            Self::I16 => (v as i16) as i128,
            Self::I32 => (v as i32) as i128,
            Self::I64 | Self::Ptr | Self::MemToken => (v as i64) as i128,
            Self::U8 => (v as u8) as i128,
            Self::U16 => (v as u16) as i128,
            Self::U32 | Self::F32 => (v as u32) as i128,
            Self::U64 | Self::F64 => (v as u64) as i128,
            Self::Bool => {
                if v != 0 {
                    1
                } else {
                    0
                }
            }
        }
    }

    /// Truncates or sign-extends a 64-bit integer according to this element type.
    #[must_use]
    pub const fn cast_i64(self, v: i64) -> i64 {
        self.cast_i128(v as i128) as i64
    }
}

/// Aliasing and mutability classification for an input or workspace buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BufAccess {
    ReadOnly,
    MutNoAlias,
    LookupTable(usize),
}

/// Buffer/slice parameter declaration associated with an RVSDG function.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BufDecl {
    pub id: u8,
    pub name: String,
    pub access: BufAccess,
    pub elem_ty: ElemTy,
    pub lanes: u16,
    pub static_len: Option<usize>,
    pub domain: ValueDomain,
    pub pre_init: bool,
    pub alias_group: u16,
}

impl BufDecl {
    /// Returns the total byte span of a fixed-lane buffer.
    #[must_use]
    pub const fn block_bytes(&self) -> usize {
        (self.elem_ty.bytes() as usize) * (self.lanes as usize)
    }

    /// Returns the static element capacity if statically bounded.
    #[must_use]
    pub const fn known_len(&self) -> Option<usize> {
        match self.access {
            BufAccess::LookupTable(n) => Some(n),
            _ => self.static_len,
        }
    }
}

/// Scalar or buffer parameter declaration for an RVSDG function.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ParamDecl {
    pub name: String,
    pub ty: ElemTy,
    pub domain: ValueDomain,
    pub buf: Option<u8>,
}

/// Classification of an RVSDG region within the region tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegionKind {
    Root,
    GammaBranch {
        gamma_node: NodeId,
        branch_idx: usize,
    },
    ThetaBody {
        theta_node: NodeId,
    },
}

/// Lexical/structured RVSDG region holding entry arguments, ordered body nodes,
/// and exit results.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    pub id: RegionId,
    pub parent: Option<RegionId>,
    pub kind: RegionKind,
    pub arguments: Vec<NodeId>,
    pub nodes: Vec<NodeId>,
    pub results: Vec<NodeId>,
    /// Affine proof-token dominance table mapping a guarded `op_node` in this
    /// region to the `guard_node` that must strictly dominate it.
    pub proof_guards: BTreeMap<NodeId, NodeId>,
}

impl Region {
    /// For a `ThetaBody` region, returns the loop-continuation predicate node
    /// (`results[0]`, `Bool`: `1` = repeat, `0` = exit).
    #[must_use]
    pub fn theta_continue_pred(&self) -> Option<NodeId> {
        match self.kind {
            RegionKind::ThetaBody { .. } => self.results.first().copied(),
            _ => None,
        }
    }

    /// For a `ThetaBody` region, returns the updated loop-carried state nodes
    /// (`results[1..]`).
    #[must_use]
    pub fn theta_back_edge_results(&self) -> &[NodeId] {
        match self.kind {
            RegionKind::ThetaBody { .. } if self.results.len() > 1 => &self.results[1..],
            _ => &[],
        }
    }
}

/// RVSDG node operation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    /// Entry parameter of `region` at slot `index`.
    RegionArg {
        region: RegionId,
        index: usize,
    },
    /// Predicated branch region: `branches[0]` runs on `pred == 0`, `branches[1]` on `pred == 1`
    /// (or `branches[pred]` for multi-way switches, clamping to the final default branch).
    Gamma {
        pred: NodeId,
        inputs: Vec<NodeId>,
        branches: Vec<RegionId>,
        output_tys: Vec<ElemTy>,
    },
    /// Cyclic tail-controlled loop: `body` takes `inputs` via `RegionArg` and yields
    /// `[continue_pred, next_state_0, ..., next_state_{k-1}]` in `body.results`.
    Theta {
        inputs: Vec<NodeId>,
        body: RegionId,
        output_tys: Vec<ElemTy>,
    },
    /// Extracts output `index` from a `Gamma` or `Theta` node.
    Project {
        owner: NodeId,
        index: usize,
    },

    /// Integer or boolean constant.
    ConstInt(i64),
    /// IEEE-754 `f32` constant bits.
    ConstF32(u32),
    /// IEEE-754 `f64` constant bits.
    ConstF64(u64),

    /// Initial linear memory token at function entry.
    MemInit,
    /// Base pointer to declared buffer `buf`.
    BufPtr(u8),
    /// Symbolic runtime element length of declared buffer/slice `buf`.
    SliceLen(u8),
    /// Linear memory allocation updating `ShadowEpoch` and yielding a new `MemToken`.
    Alloc {
        mem: NodeId,
        buf: u8,
        len: NodeId,
    },
    /// Linear memory deallocation updating `ShadowEpoch` and yielding a new `MemToken`.
    Free {
        mem: NodeId,
        buf: u8,
    },
    /// Marks element `idx` of buffer `buf` initialized and yields a new `MemToken`.
    Init {
        mem: NodeId,
        buf: u8,
        idx: NodeId,
    },
    /// Linearly ordered load from buffer `buf` at element index `idx`.
    Load {
        mem: NodeId,
        buf: u8,
        idx: NodeId,
    },
    /// Linearly ordered store to buffer `buf` at element index `idx`, yielding a new `MemToken`.
    Store {
        mem: NodeId,
        buf: u8,
        idx: NodeId,
        val: NodeId,
    },
    /// Explicit bounds check asserting `0 <= idx < len`, yielding narrowed `idx`.
    BoundsCheck {
        idx: NodeId,
        len: NodeId,
    },
    /// Explicit safety assertion chaining `MemToken` and checking `cond != 0`.
    SafetyAssert {
        mem: NodeId,
        cond: NodeId,
        kind: ObligationKind,
    },
    /// Explicit opaque host/external call or drop barrier threaded on `MemToken`.
    HostEffect {
        mem: NodeId,
        op_tag: u16,
        args: Vec<NodeId>,
    },
    /// Explicit generation tag verification against `ShadowEpoch`.
    CheckGen {
        mem: NodeId,
        buf: u8,
        expected_gen: u32,
    },

    Add(NodeId, NodeId),
    Sub(NodeId, NodeId),
    Mul(NodeId, NodeId),
    Div(NodeId, NodeId),
    Rem(NodeId, NodeId),
    Shl(NodeId, NodeId),
    Shr(NodeId, NodeId),
    Ushr(NodeId, NodeId),
    BitAnd(NodeId, NodeId),
    BitOr(NodeId, NodeId),
    BitXor(NodeId, NodeId),
    BitNot(NodeId),
    Neg(NodeId),
    Popcnt(NodeId),
    Tzcnt(NodeId),
    Lzcnt(NodeId),
    Cmp(CmpKind, NodeId, NodeId),
    Select {
        cond: NodeId,
        t_val: NodeId,
        f_val: NodeId,
    },
    Cast {
        val: NodeId,
        to: ElemTy,
        signed: bool,
    },
    Fma(NodeId, NodeId, NodeId),
    Abs(NodeId),
    Min(NodeId, NodeId),
    Max(NodeId, NodeId),
    FSqrt(NodeId),
    Broadcast {
        val: NodeId,
        lanes: u8,
    },
    Shuffle {
        lhs: NodeId,
        rhs: NodeId,
        mask: [u8; 32],
        lanes: u8,
    },

    /// Lowered strength-reduced constant division via multiply-shift.
    BarrettDiv {
        val: NodeId,
        divisor: i64,
        mul_const: i64,
        shift: u8,
        signed: bool,
    },
    /// Lowered compare-free modular reduction modulo `2^k - 1`.
    MersenneRem {
        val: NodeId,
        k: u8,
    },
    /// Lowered narrow integer vector packing (`src_ty -> dst_ty`).
    NarrowPack {
        lhs: NodeId,
        rhs: NodeId,
        src_ty: ElemTy,
        dst_ty: ElemTy,
        saturating: bool,
    },
}

impl Op {
    /// Collects all direct `NodeId` value/token operands referenced by this op.
    pub fn operands(&self, out: &mut Vec<NodeId>) {
        match self {
            Self::RegionArg { .. }
            | Self::ConstInt(_)
            | Self::ConstF32(_)
            | Self::ConstF64(_)
            | Self::MemInit
            | Self::BufPtr(_)
            | Self::SliceLen(_) => {}
            Self::Gamma { pred, inputs, .. } => {
                out.push(*pred);
                out.extend_from_slice(inputs);
            }
            Self::Theta { inputs, .. } => {
                out.extend_from_slice(inputs);
            }
            Self::Project { owner, .. } => out.push(*owner),
            Self::Alloc { mem, len, .. } => {
                out.push(*mem);
                out.push(*len);
            }
            Self::Free { mem, .. } | Self::CheckGen { mem, .. } => out.push(*mem),
            Self::Init { mem, idx, .. } | Self::Load { mem, idx, .. } => {
                out.push(*mem);
                out.push(*idx);
            }
            Self::Store { mem, idx, val, .. } => {
                out.push(*mem);
                out.push(*idx);
                out.push(*val);
            }
            Self::BoundsCheck { idx, len } => {
                out.push(*idx);
                out.push(*len);
            }
            Self::SafetyAssert { mem, cond, .. } => {
                out.push(*mem);
                out.push(*cond);
            }
            Self::HostEffect { mem, args, .. } => {
                out.push(*mem);
                out.extend_from_slice(args);
            }
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Rem(a, b)
            | Self::Shl(a, b)
            | Self::Shr(a, b)
            | Self::Ushr(a, b)
            | Self::BitAnd(a, b)
            | Self::BitOr(a, b)
            | Self::BitXor(a, b)
            | Self::Cmp(_, a, b)
            | Self::Min(a, b)
            | Self::Max(a, b)
            | Self::Shuffle { lhs: a, rhs: b, .. }
            | Self::NarrowPack { lhs: a, rhs: b, .. } => {
                out.push(*a);
                out.push(*b);
            }
            Self::BitNot(a)
            | Self::Neg(a)
            | Self::Popcnt(a)
            | Self::Tzcnt(a)
            | Self::Lzcnt(a)
            | Self::Cast { val: a, .. }
            | Self::Abs(a)
            | Self::FSqrt(a)
            | Self::Broadcast { val: a, .. }
            | Self::BarrettDiv { val: a, .. }
            | Self::MersenneRem { val: a, .. } => out.push(*a),
            Self::Select { cond, t_val, f_val } => {
                out.push(*cond);
                out.push(*t_val);
                out.push(*f_val);
            }
            Self::Fma(a, b, c) => {
                out.push(*a);
                out.push(*b);
                out.push(*c);
            }
        }
    }

    /// Returns `true` if the op has no memory side-effects and can be safely rematerialized.
    #[must_use]
    pub const fn is_pure(&self) -> bool {
        !matches!(
            self,
            Self::Gamma { .. }
                | Self::Theta { .. }
                | Self::Alloc { .. }
                | Self::Free { .. }
                | Self::Init { .. }
                | Self::Load { .. }
                | Self::Store { .. }
                | Self::SafetyAssert { .. }
                | Self::HostEffect { .. }
                | Self::CheckGen { .. }
        )
    }
}

/// Typed SSA node inside an RVSDG function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub id: NodeId,
    pub region: RegionId,
    pub ty: ElemTy,
    pub op: Op,
    pub checked_overflow: bool,
    pub domain_hint: Option<ValueDomain>,
}

/// Per-function optimization contract mirroring Rust's `#[optimize(speed|size|none)]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OptHint {
    #[default]
    Default,
    Speed,
    Size,
    None,
}

/// Complete RVSDG function representation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Function {
    pub name: String,
    pub params: Vec<ParamDecl>,
    pub bufs: Vec<BufDecl>,
    pub return_tys: Vec<ElemTy>,
    pub root_region: RegionId,
    pub regions: Vec<Region>,
    pub nodes: Vec<Node>,
    pub opt_hint: OptHint,
}

enum ValidateStep {
    Enter(RegionId),
    Exit(usize),
}

impl Function {
    /// Creates a new function with an empty `Root` region (`RegionId = 0`).
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        let root = Region {
            id: 0,
            parent: None,
            kind: RegionKind::Root,
            arguments: Vec::new(),
            nodes: Vec::new(),
            results: Vec::new(),
            proof_guards: BTreeMap::new(),
        };
        Self {
            name: name.into(),
            params: Vec::new(),
            bufs: Vec::new(),
            return_tys: Vec::new(),
            root_region: 0,
            regions: vec![root],
            nodes: Vec::new(),
            opt_hint: OptHint::Default,
        }
    }

    /// Appends a buffer declaration and returns its `BufId` (`u8`).
    pub fn add_buf(&mut self, mut decl: BufDecl) -> u8 {
        let id = self.bufs.len() as u8;
        decl.id = id;
        self.bufs.push(decl);
        id
    }

    /// Adds a scalar or buffer parameter to the root region and returns its `RegionArg` node.
    pub fn add_param(
        &mut self,
        name: impl Into<String>,
        ty: ElemTy,
        domain: ValueDomain,
    ) -> NodeId {
        let index = self.regions[self.root_region].arguments.len();
        let node = self.alloc_node_raw(
            self.root_region,
            ty,
            Op::RegionArg {
                region: self.root_region,
                index,
            },
            false,
            Some(domain),
        );
        self.regions[self.root_region].arguments.push(node);
        self.params.push(ParamDecl {
            name: name.into(),
            ty,
            domain,
            buf: None,
        });
        node
    }

    /// Allocates a new child region and returns its `RegionId`.
    pub fn new_region(&mut self, parent: RegionId, kind: RegionKind) -> RegionId {
        let id = self.regions.len();
        self.regions.push(Region {
            id,
            parent: Some(parent),
            kind,
            arguments: Vec::new(),
            nodes: Vec::new(),
            results: Vec::new(),
            proof_guards: BTreeMap::new(),
        });
        id
    }

    /// Adds a `RegionArg` node to `region` and returns its `NodeId`.
    pub fn add_region_arg(
        &mut self,
        region: RegionId,
        ty: ElemTy,
        domain_hint: Option<ValueDomain>,
    ) -> NodeId {
        let index = self.regions[region].arguments.len();
        let node = self.alloc_node_raw(
            region,
            ty,
            Op::RegionArg { region, index },
            false,
            domain_hint,
        );
        self.regions[region].arguments.push(node);
        node
    }

    /// Appends an operational node to `region` and returns its `NodeId`.
    pub fn push_node(&mut self, region: RegionId, ty: ElemTy, op: Op) -> NodeId {
        let id = self.alloc_node_raw(region, ty, op, false, None);
        self.regions[region].nodes.push(id);
        id
    }

    /// Appends an operational node with overflow checking control.
    pub fn push_node_checked(
        &mut self,
        region: RegionId,
        ty: ElemTy,
        op: Op,
        checked_overflow: bool,
    ) -> NodeId {
        let id = self.alloc_node_raw(region, ty, op, checked_overflow, None);
        self.regions[region].nodes.push(id);
        id
    }

    fn alloc_node_raw(
        &mut self,
        region: RegionId,
        ty: ElemTy,
        op: Op,
        checked_overflow: bool,
        domain_hint: Option<ValueDomain>,
    ) -> NodeId {
        let id = self.nodes.len();
        match &op {
            Op::Gamma { branches, .. } => {
                for (idx, &br) in branches.iter().enumerate() {
                    if let Some(reg) = self.regions.get_mut(br) {
                        reg.kind = RegionKind::GammaBranch {
                            gamma_node: id,
                            branch_idx: idx,
                        };
                    }
                }
            }
            Op::Theta { body, .. } => {
                if let Some(reg) = self.regions.get_mut(*body) {
                    reg.kind = RegionKind::ThetaBody { theta_node: id };
                }
            }
            _ => {}
        }
        self.nodes.push(Node {
            id,
            region,
            ty,
            op,
            checked_overflow,
            domain_hint,
        });
        id
    }

    /// Sets the exit result vector of `region`.
    pub fn set_results(&mut self, region: RegionId, results: Vec<NodeId>) {
        self.regions[region].results = results;
    }

    /// Validates region tree structure, lexical SSA scoping, and typed ports.
    pub fn validate(&self) -> Result<(), DangerSignal> {
        let Some(root) = self.regions.get(self.root_region) else {
            return Err(DangerSignal::MalformedBinary {
                detail: "missing root region".to_owned(),
            });
        };
        if !matches!(root.kind, RegionKind::Root) {
            return Err(DangerSignal::MalformedBinary {
                detail: "root_region kind is not Root".to_owned(),
            });
        }
        let mut seen_nodes = vec![false; self.nodes.len()];
        let mut ops = Vec::new();
        let mut undo_stack = Vec::new();
        self.validate_region(self.root_region, &mut seen_nodes, &mut ops, &mut undo_stack)?;
        if root.results.len() != self.return_tys.len() {
            return Err(DangerSignal::MalformedBinary {
                detail: format!(
                    "root results len {} != return_tys len {}",
                    root.results.len(),
                    self.return_tys.len()
                ),
            });
        }
        Ok(())
    }

    fn validate_region(
        &self,
        root_region_id: RegionId,
        visible: &mut [bool],
        ops: &mut Vec<NodeId>,
        undo_stack: &mut Vec<NodeId>,
    ) -> Result<(), DangerSignal> {
        let mut work = vec![ValidateStep::Enter(root_region_id)];
        while let Some(step) = work.pop() {
            match step {
                ValidateStep::Exit(mark) => {
                    for &id in &undo_stack[mark..] {
                        visible[id] = false;
                    }
                    undo_stack.truncate(mark);
                }
                ValidateStep::Enter(region_id) => {
                    let region = self.regions.get(region_id).ok_or_else(|| {
                        DangerSignal::MalformedBinary {
                            detail: format!("invalid region {region_id}"),
                        }
                    })?;
                    let mark = undo_stack.len();
                    for (expected_idx, &arg_id) in region.arguments.iter().enumerate() {
                        let node = self.nodes.get(arg_id).ok_or_else(|| {
                            DangerSignal::MalformedBinary {
                                detail: format!("invalid arg node {arg_id}"),
                            }
                        })?;
                        match node.op {
                            Op::RegionArg { region: r, index }
                                if r == region_id && index == expected_idx => {}
                            _ => {
                                return Err(DangerSignal::MalformedBinary {
                                    detail: format!(
                                        "node {arg_id} is not RegionArg({region_id}, {expected_idx})"
                                    ),
                                });
                            }
                        }
                        if visible[arg_id] {
                            return Err(DangerSignal::MalformedBinary {
                                detail: format!("duplicate arg node {arg_id}"),
                            });
                        }
                        visible[arg_id] = true;
                        undo_stack.push(arg_id);
                    }

                    let child_start = work.len();
                    work.push(ValidateStep::Exit(mark));
                    for &node_id in &region.nodes {
                        let node = self.nodes.get(node_id).ok_or_else(|| {
                            DangerSignal::MalformedBinary {
                                detail: format!("invalid node {node_id}"),
                            }
                        })?;
                        if node.region != region_id {
                            return Err(DangerSignal::MalformedBinary {
                                detail: format!(
                                    "node {node_id} claims region {}, placed in {region_id}",
                                    node.region
                                ),
                            });
                        }
                        ops.clear();
                        node.op.operands(ops);
                        for &op_id in ops.iter() {
                            if !visible.get(op_id).copied().unwrap_or(false) {
                                return Err(DangerSignal::TcbRefinementFailure {
                                    node: node_id,
                                    detail: format!("operand {op_id} not in lexical scope"),
                                });
                            }
                        }
                        self.validate_node_op(node, &mut work)?;
                        if visible[node_id] {
                            return Err(DangerSignal::MalformedBinary {
                                detail: format!("duplicate node {node_id} in region {region_id}"),
                            });
                        }
                        visible[node_id] = true;
                        undo_stack.push(node_id);
                    }
                    for &res_id in &region.results {
                        if !visible.get(res_id).copied().unwrap_or(false) {
                            return Err(DangerSignal::TcbRefinementFailure {
                                node: res_id,
                                detail: format!("region {region_id} result {res_id} out of scope"),
                            });
                        }
                    }
                    // Preserve DFS visit order: Exit runs after all children of this region.
                    work[child_start + 1..].reverse();
                }
            }
        }
        Ok(())
    }

    fn validate_node_op(
        &self,
        node: &Node,
        work: &mut Vec<ValidateStep>,
    ) -> Result<(), DangerSignal> {
        match &node.op {
            Op::Gamma {
                inputs,
                branches,
                output_tys,
                ..
            } => {
                if branches.is_empty() {
                    return Err(DangerSignal::MalformedBinary {
                        detail: format!("gamma {} has zero branches", node.id),
                    });
                }
                for &br in branches {
                    let br_reg =
                        self.regions
                            .get(br)
                            .ok_or_else(|| DangerSignal::MalformedBinary {
                                detail: format!("gamma {} invalid branch {br}", node.id),
                            })?;
                    if br_reg.arguments.len() != inputs.len()
                        || br_reg.results.len() != output_tys.len()
                    {
                        return Err(DangerSignal::MalformedBinary {
                            detail: format!("gamma {} branch {br} arity mismatch", node.id),
                        });
                    }
                    work.push(ValidateStep::Enter(br));
                }
            }
            Op::Theta {
                inputs,
                body,
                output_tys,
            } => {
                let body_reg =
                    self.regions
                        .get(*body)
                        .ok_or_else(|| DangerSignal::MalformedBinary {
                            detail: format!("theta {} invalid body {body}", node.id),
                        })?;
                if inputs.len() != output_tys.len()
                    || body_reg.arguments.len() != inputs.len()
                    || body_reg.results.len() != inputs.len() + 1
                {
                    return Err(DangerSignal::MalformedBinary {
                        detail: format!("theta {} loop-state arity mismatch", node.id),
                    });
                }
                work.push(ValidateStep::Enter(*body));
            }
            Op::Project { owner, index } => {
                let owner_node =
                    self.nodes
                        .get(*owner)
                        .ok_or_else(|| DangerSignal::MalformedBinary {
                            detail: format!("project {} invalid owner {owner}", node.id),
                        })?;
                let out_len = match &owner_node.op {
                    Op::Gamma { output_tys, .. } | Op::Theta { output_tys, .. } => output_tys.len(),
                    _ => {
                        return Err(DangerSignal::MalformedBinary {
                            detail: format!("project {} owner {owner} is not Gamma/Theta", node.id),
                        });
                    }
                };
                if *index >= out_len {
                    return Err(DangerSignal::MalformedBinary {
                        detail: format!("project {} index {index} >= {out_len}", node.id),
                    });
                }
            }
            Op::Load { buf, .. }
            | Op::Store { buf, .. }
            | Op::Alloc { buf, .. }
            | Op::Free { buf, .. }
            | Op::Init { buf, .. }
            | Op::BufPtr(buf)
            | Op::SliceLen(buf)
            | Op::CheckGen { buf, .. } => {
                if usize::from(*buf) >= self.bufs.len() {
                    return Err(DangerSignal::MalformedBinary {
                        detail: format!("node {} references missing buf {buf}", node.id),
                    });
                }
            }
            Op::HostEffect { mem, args, .. } => {
                let mem_ok = self
                    .nodes
                    .get(*mem)
                    .is_some_and(|n| n.ty == ElemTy::MemToken);
                if !mem_ok {
                    return Err(DangerSignal::TcbRefinementFailure {
                        node: node.id,
                        detail: format!(
                            "host_effect {} mem operand {mem} is not MemToken",
                            node.id
                        ),
                    });
                }
                for &arg_id in args {
                    if self.nodes.get(arg_id).is_none() {
                        return Err(DangerSignal::MalformedBinary {
                            detail: format!("host_effect {} invalid arg {arg_id}", node.id),
                        });
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

pub mod effect_slice;
mod eval;
mod eval_pred;
pub mod host_oracle;

pub use effect_slice::{
    AffineEffectGraph, CalleeEffectSummary, EffectAccess, EffectTokenKind, MemSliceToken,
    effects_commute, node_mem_buf, node_mem_input, node_slice_token, set_node_mem_input,
};
pub use host_oracle::{
    HostEffectReplayTable, HostOracle, RecordedHostEffect, RecordingOracle, ShadowMemDiff,
    ZeroStubOracle, reduce_host_writes,
};

/// Top-level RVSDG compilation unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RvsdgModule {
    pub name: String,
    pub functions: Vec<Function>,
    pub entry: usize,
}

impl RvsdgModule {
    /// Creates a module containing a single function.
    #[must_use]
    pub fn single(func: Function) -> Self {
        Self {
            name: func.name.clone(),
            functions: vec![func],
            entry: 0,
        }
    }

    /// Validates every function in the module and the entry index.
    pub fn validate(&self) -> Result<(), DangerSignal> {
        if self.entry >= self.functions.len() {
            return Err(DangerSignal::MalformedBinary {
                detail: format!("entry {} out of range", self.entry),
            });
        }
        for f in &self.functions {
            f.validate()?;
        }
        Ok(())
    }
}
