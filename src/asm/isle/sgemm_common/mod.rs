//! Shared SGEMM cache-tiling, B-packing, microkernel, and tail lowering for AVX2 and AVX-512.

mod kernel;
mod pack_tail;

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AluKind, ArchProfile, BufAccess, CmpKind, ElemTy, Function, MachineOp, MachineOperand, NodeId,
    Op, PhysReg, RegClass, RegMap, RegionId, RegionKind, SafetyWitness,
};

use super::lower_regions::build_lowered_function;
use super::patterns::{
    LoweredBlock, LoweredFunction, LoweredOp, PackedSimdInfo, SelectedClass, node_domain,
    push_lowered_block,
};
use super::sgemm_detect::{DimRef, SgemmSpec, detect_sgemm};

pub(in crate::asm::isle) const SCRATCH_BUF: u8 = u8::MAX;
pub(in crate::asm::isle) const ABI_LOGICAL_GPRS: [u8; 6] = [4, 3, 2, 1, 5, 6];
pub(in crate::asm::isle) const LOGICAL_RBP: u8 = 9;

#[derive(Clone, Copy)]
pub(in crate::asm::isle) struct SgemmArch {
    pub(in crate::asm::isle) vec_lanes: u8,
    pub(in crate::asm::isle) v_b_base: u8,
    pub(in crate::asm::isle) v_a0: u8,
    pub(in crate::asm::isle) v_a1: u8,
    pub(in crate::asm::isle) acc_col_stride: u8,
    pub(in crate::asm::isle) a_split_rows: u8,
    pub(in crate::asm::isle) scalar_as_vec: bool,
    pub(in crate::asm::isle) bottom_tested_k8: bool,
    pub(in crate::asm::isle) prefetch_a_in_k_prep: bool,
    pub(in crate::asm::isle) peak_vecs: usize,
}

const fn arch(v: [u8; 6], flags: [bool; 3], peak_vecs: usize) -> SgemmArch {
    SgemmArch {
        vec_lanes: v[0],
        v_b_base: v[1],
        v_a0: v[2],
        v_a1: v[3],
        acc_col_stride: v[4],
        a_split_rows: v[5],
        scalar_as_vec: flags[0],
        bottom_tested_k8: flags[1],
        prefetch_a_in_k_prep: flags[2],
        peak_vecs,
    }
}

pub(in crate::asm::isle) const ARCH_AVX2_6X16: SgemmArch =
    arch([8, 12, 14, 15, 0, 3], [true, false, true], 16);
pub(in crate::asm::isle) const ARCH_AVX2_4X24: SgemmArch =
    arch([8, 12, 14, 15, 0, 0], [true, true, false], 16);
pub(in crate::asm::isle) const ARCH_AVX512_8X32: SgemmArch =
    arch([16, 24, 26, 27, 16, 4], [false, false, true], 28);

impl SgemmArch {
    #[must_use]
    pub(in crate::asm::isle) const fn class_for_lanes(self, lanes: u8) -> SelectedClass {
        if lanes >= 16 {
            SelectedClass::VecF32x16
        } else if lanes >= 8 || self.scalar_as_vec {
            SelectedClass::VecI32x8
        } else {
            SelectedClass::Scalar32
        }
    }

    #[must_use]
    pub(in crate::asm::isle) const fn vec_bytes(self) -> i32 {
        (self.vec_lanes as i32) * 4
    }

    #[must_use]
    pub(in crate::asm::isle) const fn accum_vec(self, r: u8, c: u8, mr: u8, nrv: u8) -> PhysReg {
        let idx = if self.acc_col_stride > 0 {
            c * self.acc_col_stride + r
        } else if self.a_split_rows == 3 {
            c * mr + r
        } else {
            r * nrv + c
        };
        PhysReg::vec(idx)
    }

    #[must_use]
    pub(in crate::asm::isle) const fn split_rows(self, mr: u8) -> u8 {
        if self.a_split_rows > 0 {
            self.a_split_rows
        } else if mr > 4 {
            4
        } else {
            2
        }
    }
}

fn unwrap_bcast1(func: &Function, mut nid: NodeId) -> NodeId {
    for _ in 0..8 {
        match func.nodes[nid].op {
            Op::Broadcast { val, lanes: 1 } => nid = val,
            Op::Cast { val, .. } if matches!(func.nodes[val].op, Op::Broadcast { lanes: 1, .. }) => {
                if let Op::Broadcast { val: inner, .. } = func.nodes[val].op {
                    nid = inner;
                }
            }
            _ => break,
        }
    }
    nid
}

fn unwrap_inv_cast(func: &Function, mut nid: NodeId) -> NodeId {
    for _ in 0..12 {
        nid = unwrap_bcast1(func, nid);
        match func.nodes[nid].op {
            Op::Cast { val, .. } => nid = val,
            Op::RegionArg { region, index } => {
                let reg = &func.regions[region];
                if let RegionKind::ThetaBody { theta_node } = reg.kind
                    && reg.results.get(index + 1) == Some(&nid)
                    && let Op::Theta { inputs, .. } = &func.nodes[theta_node].op
                    && let Some(&outer) = inputs.get(index)
                {
                    nid = outer;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    nid
}

fn eval_const_i64_inv(func: &Function, nid: NodeId) -> Option<i64> {
    match func.nodes[unwrap_inv_cast(func, nid)].op {
        Op::ConstInt(c) => Some(c),
        _ => None,
    }
}

fn eval_linear_const_mul(func: &Function, nid: NodeId, depth: u8) -> Option<(NodeId, i64)> {
    if depth >= 8 {
        return None;
    }
    let u = unwrap_inv_cast(func, nid);
    match func.nodes[u].op {
        Op::Shl(val, sh_n) => {
            let sh = eval_const_i64_inv(func, sh_n)?;
            if !(0..63).contains(&sh) {
                return None;
            }
            let (base, k) = eval_linear_const_mul(func, val, depth + 1)?;
            Some((base, k.checked_shl(sh as u32)?))
        }
        Op::Add(x, y) => {
            let (bx, kx) = eval_linear_const_mul(func, x, depth + 1)?;
            let (by, ky) = eval_linear_const_mul(func, y, depth + 1)?;
            (bx == by).then_some((bx, kx.checked_add(ky)?))
        }
        Op::Sub(x, y) => {
            let (bx, kx) = eval_linear_const_mul(func, x, depth + 1)?;
            let (by, ky) = eval_linear_const_mul(func, y, depth + 1)?;
            (bx == by).then_some((bx, kx.checked_sub(ky)?))
        }
        Op::Mul(a, b) => {
            for (v, c) in [(a, b), (b, a)] {
                if let Some(k) = eval_const_i64_inv(func, c)
                    && let Some((base, kv)) = eval_linear_const_mul(func, v, depth + 1)
                {
                    return Some((base, kv.checked_mul(k)?));
                }
            }
            None
        }
        Op::RegionArg { .. } => Some((u, 1)),
        _ => None,
    }
}

fn canonicalize_sgemm_strides(func: &Function) -> Function {
    let mut f = func.clone();
    let orig_len = f.nodes.len();
    for nid in 0..orig_len {
        let op = f.nodes[nid].op.clone();
        f.nodes[nid].op = match op {
            Op::Add(a, b) => Op::Add(unwrap_bcast1(&f, a), unwrap_bcast1(&f, b)),
            Op::Sub(a, b) => Op::Sub(unwrap_bcast1(&f, a), unwrap_bcast1(&f, b)),
            Op::Mul(a, b) => Op::Mul(unwrap_bcast1(&f, a), unwrap_bcast1(&f, b)),
            Op::Shl(a, b) => Op::Shl(unwrap_bcast1(&f, a), unwrap_bcast1(&f, b)),
            Op::Cmp(ck, a, b) => Op::Cmp(ck, unwrap_bcast1(&f, a), unwrap_bcast1(&f, b)),
            Op::Load { mem, buf, idx } => Op::Load {
                mem,
                buf,
                idx: unwrap_bcast1(&f, idx),
            },
            Op::Store { mem, buf, idx, val } => Op::Store {
                mem,
                buf,
                idx: unwrap_bcast1(&f, idx),
                val: unwrap_bcast1(&f, val),
            },
            Op::Theta {
                inputs,
                body,
                output_tys,
            } => Op::Theta {
                inputs: inputs.into_iter().map(|x| unwrap_bcast1(&f, x)).collect(),
                body,
                output_tys,
            },
            other => other,
        };
    }
    for r in 0..f.regions.len() {
        let res: Vec<NodeId> = f.regions[r]
            .results
            .iter()
            .map(|&x| unwrap_bcast1(&f, x))
            .collect();
        f.regions[r].results = res;
    }
    for nid in 0..orig_len {
        let (reg, op) = (f.nodes[nid].region, f.nodes[nid].op.clone());
        let Op::Add(a, b) = op else {
            continue;
        };
        let mut na = a;
        let mut nb = b;
        for slot in [&mut na, &mut nb] {
            let orig = *slot;
            if let Some((base, k)) = eval_linear_const_mul(&f, orig, 0)
                && k > 1
            {
                let ck = f.push_node(reg, ElemTy::U64, Op::ConstInt(k));
                let mul = f.push_node(reg, ElemTy::U64, Op::Mul(base, ck));
                *slot = mul;
            }
        }
        if na != a || nb != b {
            f.nodes[nid].op = Op::Add(na, nb);
        }
    }
    f
}

pub(in crate::asm::isle) fn validate_sgemm_entry(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
) -> Option<SgemmSpec> {
    let sw = safety?;
    if !map.stack_slots.is_empty()
        || func.bufs.len() != 3
        || func.return_tys.iter().any(|t| !t.is_mem_token())
        || func.bufs.iter().any(|b| b.elem_ty != ElemTy::F32)
    {
        return None;
    }
    let spec = detect_sgemm(func).or_else(|| {
        let canon = canonicalize_sgemm_strides(func);
        detect_sgemm(&canon)
    })?;
    if !sw.regions.contains_key(&spec.root_region)
        || !sw.regions.contains_key(&spec.k_body)
        || spec.c_buf == spec.a_buf
        || spec.c_buf == spec.b_buf
    {
        return None;
    }
    let (ba, bb, bc) = (
        &func.bufs[usize::from(spec.a_buf)],
        &func.bufs[usize::from(spec.b_buf)],
        &func.bufs[usize::from(spec.c_buf)],
    );
    if bc.access != BufAccess::MutNoAlias
        || bc.alias_group == ba.alias_group
        || bc.alias_group == bb.alias_group
    {
        return None;
    }
    let dim_hi = |d: DimRef| -> Option<u128> {
        let hi = match d {
            DimRef::Const(c) => i128::from(c),
            DimRef::Root(nid) => {
                let dom = node_domain(func, Some(sw), spec.root_region, nid);
                if dom.is_empty() {
                    return None;
                }
                dom.hi
            }
        };
        Some(if hi <= 0 { 0 } else { hi as u128 })
    };
    for (buf, d1, d2) in [
        (ba, spec.m_dim, spec.k_dim),
        (bb, spec.k_dim, spec.n_dim),
        (bc, spec.m_dim, spec.n_dim),
    ] {
        if let Some(len) = buf.known_len()
            && dim_hi(d1)?.checked_mul(dim_hi(d2)?)? > len as u128
        {
            return None;
        }
    }
    Some(spec)
}

pub(in crate::asm::isle) struct SgemmAbi {
    pub(in crate::asm::isle) pinned_buf_regs: BTreeMap<u8, PhysReg>,
    pub(in crate::asm::isle) used_gprs: BTreeSet<u8>,
    pub(in crate::asm::isle) dim_regs: BTreeMap<NodeId, PhysReg>,
}

pub(in crate::asm::isle) fn next_free_gpr(used: &mut BTreeSet<u8>) -> Option<PhysReg> {
    let idx = (0u8..14).find(|i| !used.contains(i))?;
    used.insert(idx);
    Some(PhysReg::gpr(idx))
}

pub(in crate::asm::isle) fn setup_sgemm_abi(
    func: &Function,
    map: &RegMap,
    spec: &SgemmSpec,
    reject_int_args: bool,
) -> Option<SgemmAbi> {
    let mut abi_idx = 0usize;
    let mut pinned_buf_regs = BTreeMap::new();
    let mut used_gprs = BTreeSet::from([LOGICAL_RBP]);
    for (b_id, bd) in func.bufs.iter().enumerate() {
        if map.buf_regs.contains_key(&(b_id as u8)) {
            let g = *ABI_LOGICAL_GPRS.get(abi_idx)?;
            pinned_buf_regs.insert(b_id as u8, PhysReg::gpr(g));
            used_gprs.insert(g);
            abi_idx += 1;
        }
        if bd.known_len().is_none() && bd.lanes == 0 {
            abi_idx += 1;
        }
    }
    let mut dim_regs = BTreeMap::new();
    let root = &func.regions[spec.root_region];
    for (i, &arg_id) in root.arguments.iter().enumerate() {
        let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
            || func.nodes[arg_id].ty.is_mem_token();
        if !is_buf && func.nodes[arg_id].ty.is_int() {
            if reject_int_args {
                return None;
            }
            let r = if let Some(&g) = ABI_LOGICAL_GPRS.get(abi_idx) {
                used_gprs.insert(g);
                PhysReg::gpr(g)
            } else {
                next_free_gpr(&mut used_gprs)?
            };
            abi_idx += 1;
            dim_regs.insert(arg_id, r);
        }
    }
    if !reject_int_args {
        for d in [spec.m_dim, spec.n_dim, spec.k_dim] {
            if let DimRef::Root(nid) = d
                && !dim_regs.contains_key(&nid)
            {
                return None;
            }
        }
    }
    Some(SgemmAbi {
        pinned_buf_regs,
        used_gprs,
        dim_regs,
    })
}

pub(in crate::asm::isle) struct SgemmCore<'a> {
    pub(in crate::asm::isle) spec: &'a SgemmSpec,
    pub(in crate::asm::isle) arch: SgemmArch,
    pub(in crate::asm::isle) kc_limit: i64,
    pub(in crate::asm::isle) panel_limit_override: Option<i64>,
    pub(in crate::asm::isle) mc_limit_opt: Option<i64>,
    pub(in crate::asm::isle) dim_regs: BTreeMap<NodeId, PhysReg>,
    pub(in crate::asm::isle) r_j: PhysReg,
    pub(in crate::asm::isle) r_kk: PhysReg,
    pub(in crate::asm::isle) r_i: PhysReg,
    pub(in crate::asm::isle) r_k: PhysReg,
    pub(in crate::asm::isle) r_pack_off: PhysReg,
    pub(in crate::asm::isle) r_a0: PhysReg,
    pub(in crate::asm::isle) r_tmp: PhysReg,
    pub(in crate::asm::isle) r_a_hi_opt: Option<PhysReg>,
    pub(in crate::asm::isle) r_bp_off_opt: Option<PhysReg>,
    pub(in crate::asm::isle) r_ii_opt: Option<PhysReg>,
    pub(in crate::asm::isle) r_iend_opt: Option<PhysReg>,
    pub(in crate::asm::isle) blocks: Vec<LoweredBlock>,
}

impl SgemmCore<'_> {
    pub(in crate::asm::isle) fn new_block(&mut self, reg: RegionId, a16: bool, hdr: bool) -> usize {
        push_lowered_block(&mut self.blocks, reg, a16, hdr)
    }

    pub(in crate::asm::isle) fn mov(&mut self, b: usize, d: PhysReg, s: MachineOperand) {
        self.blocks[b].push_mov(d, s);
    }

    pub(in crate::asm::isle) fn mov_i(&mut self, b: usize, d: PhysReg, v: i64) {
        self.blocks[b].push_mov(d, MachineOperand::Imm(v));
    }

    pub(in crate::asm::isle) fn alu(
        &mut self,
        b: usize,
        k: AluKind,
        d: PhysReg,
        l: PhysReg,
        r: MachineOperand,
    ) {
        self.blocks[b].alu_s(k, d, l, r, ElemTy::U64);
    }

    pub(in crate::asm::isle) fn alu_i(
        &mut self,
        b: usize,
        k: AluKind,
        d: PhysReg,
        l: PhysReg,
        v: i64,
    ) {
        self.blocks[b].alu_s(k, d, l, MachineOperand::Imm(v), ElemTy::U64);
    }

    pub(in crate::asm::isle) fn alu_r(
        &mut self,
        b: usize,
        k: AluKind,
        d: PhysReg,
        l: PhysReg,
        r: PhysReg,
    ) {
        self.blocks[b].alu_s(k, d, l, MachineOperand::Reg(r), ElemTy::U64);
    }

    pub(in crate::asm::isle) fn cbr(
        &mut self,
        b: usize,
        k: CmpKind,
        l: PhysReg,
        r: MachineOperand,
        t: usize,
    ) {
        self.blocks[b].push_cmp_br(k, l, r, t);
    }

    pub(in crate::asm::isle) fn cbr_i(
        &mut self,
        b: usize,
        k: CmpKind,
        l: PhysReg,
        v: i64,
        t: usize,
    ) {
        self.blocks[b].push_cmp_br(k, l, MachineOperand::Imm(v), t);
    }

    pub(in crate::asm::isle) fn jmp(&mut self, b: usize, t: usize) {
        self.blocks[b].push_jmp(t);
    }

    pub(in crate::asm::isle) fn prefetch(
        &mut self,
        b: usize,
        m: (u8, Option<PhysReg>, i32),
        sn: NodeId,
    ) {
        self.blocks[b].push_prefetch(m.0, m.1, m.2, ElemTy::F32, Some(sn));
    }

    pub(in crate::asm::isle) fn f32_zero(&mut self, b: usize, dst: PhysReg, lanes: u8) {
        let cls = self.arch.class_for_lanes(lanes);
        let bl = if matches!(cls, SelectedClass::VecF32x16) || lanes > 8 {
            lanes.max(4)
        } else {
            lanes.max(8)
        };
        self.blocks[b].push_broadcast(cls, dst, MachineOperand::Imm(0), ElemTy::F32, bl, None);
    }

    fn f32_mem(
        &mut self,
        b: usize,
        reg: PhysReg,
        m: (u8, PhysReg, i32),
        l: u8,
        sn: NodeId,
        st: bool,
    ) {
        let cls = self.arch.class_for_lanes(l);
        if st {
            self.blocks[b].push_store(cls, m.0, Some(m.1), m.2, reg, ElemTy::F32, l, Some(sn));
        } else {
            self.blocks[b].push_load(cls, reg, m.0, Some(m.1), m.2, ElemTy::F32, l, Some(sn));
        }
    }

    pub(in crate::asm::isle) fn f32_ld(
        &mut self,
        b: usize,
        d: PhysReg,
        m: (u8, PhysReg, i32),
        l: u8,
        sn: NodeId,
    ) {
        self.f32_mem(b, d, m, l, sn, false);
    }

    pub(in crate::asm::isle) fn f32_st(
        &mut self,
        b: usize,
        m: (u8, PhysReg, i32),
        s: PhysReg,
        l: u8,
        sn: NodeId,
    ) {
        self.f32_mem(b, s, m, l, sn, true);
    }

    pub(in crate::asm::isle) fn f32_bcast(
        &mut self,
        b: usize,
        dst: PhysReg,
        m: (u8, PhysReg, i32),
        lanes: u8,
        sn: NodeId,
    ) {
        let cls = self.arch.class_for_lanes(lanes);
        let op = MachineOperand::Mem {
            buf: m.0,
            index: Some(m.1),
            disp: m.2,
            elem_bytes: 4,
        };
        self.blocks[b].push_broadcast(cls, dst, op, ElemTy::F32, lanes, Some(sn));
    }

    pub(in crate::asm::isle) fn f32_fma(
        &mut self,
        b: usize,
        r: [PhysReg; 3],
        lanes: u8,
        sn: NodeId,
    ) {
        let cls = self.arch.class_for_lanes(lanes);
        let (dst, a, bv) = (r[0], r[1], r[2]);
        let lop = LoweredOp::Fma {
            dst,
            a,
            b: bv,
            c: dst,
        };
        let mop = MachineOp::SimdFma {
            dst,
            a,
            b: bv,
            c: dst,
            elem_ty: ElemTy::F32,
            lanes,
        };
        self.blocks[b].push(lop, cls, Some(sn), mop);
    }

    pub(in crate::asm::isle) fn dim_op(&self, d: DimRef) -> Option<MachineOperand> {
        match d {
            DimRef::Const(c) => Some(MachineOperand::Imm(c)),
            DimRef::Root(nid) => self.dim_regs.get(&nid).copied().map(MachineOperand::Reg),
        }
    }

    pub(in crate::asm::isle) fn is_k8_exact(&self) -> bool {
        let DimRef::Const(kv) = self.spec.k_dim else {
            return false;
        };
        kv >= 8 && kv % 8 == 0 && (kv <= self.kc_limit || self.kc_limit % 8 == 0)
    }

    pub(in crate::asm::isle) fn const_pack_limit(&self, min_k: i64, nrv: u8) -> Option<i64> {
        if self.panel_limit_override.is_some() {
            return None;
        }
        let DimRef::Const(kv) = self.spec.k_dim else {
            return None;
        };
        if kv < min_k {
            return None;
        }
        let exact = if self.arch.bottom_tested_k8 && min_k == 8 {
            self.is_k8_exact()
        } else {
            (kv <= self.kc_limit && kv % min_k == 0) || (kv % self.kc_limit == 0)
        };
        if !exact {
            return None;
        }
        let rb = i64::from(nrv) * i64::from(self.arch.vec_bytes());
        Some(kv.min(self.kc_limit) * rb - rb * min_k + 1)
    }

    pub(in crate::asm::isle) fn const_k8_pack_limit(&self, nrv: u8) -> Option<i64> {
        self.const_pack_limit(8, nrv)
    }

    pub(in crate::asm::isle) fn const_k1_pack_limit(&self, nrv: u8) -> Option<i64> {
        self.const_pack_limit(1, nrv)
    }

    fn const_dim_stride(dim: DimRef, row_span: i64, tail_disp: i64) -> Option<i32> {
        let DimRef::Const(val) = dim else {
            return None;
        };
        if val <= 0 {
            return None;
        }
        let stride = val.checked_mul(4)?;
        i32::try_from(row_span.checked_mul(stride)?.checked_add(tail_disp)?).ok()?;
        i32::try_from(stride).ok()
    }

    pub(in crate::asm::isle) fn const_k_strides(&self, mr: u8) -> Option<i32> {
        let span = match self.arch.a_split_rows {
            0 => {
                if mr > 4 {
                    3
                } else {
                    1
                }
            }
            3 => 2,
            s => i64::from(s) * 2 - 1,
        };
        Self::const_dim_stride(self.spec.k_dim, span, 28)
    }

    pub(in crate::asm::isle) fn const_n_stride(&self, max_rows: i64, nrv: u8) -> Option<i32> {
        let vb = i64::from(self.arch.vec_bytes());
        let td = if self.arch.a_split_rows == 0 {
            i64::from(nrv - 1) * vb
        } else {
            vb
        };
        Self::const_dim_stride(self.spec.n_dim, max_rows - 1, td)
    }

    pub(in crate::asm::isle) fn emit_k_len(&mut self, blk: usize) -> Option<()> {
        let kc = self.kc_limit;
        if let DimRef::Const(c) = self.spec.k_dim
            && c > 0
            && c <= kc
        {
            self.mov_i(blk, self.r_k, c);
            return Some(());
        }
        let (r_k, r_kk) = (self.r_k, self.r_kk);
        match self.dim_op(self.spec.k_dim)? {
            MachineOperand::Imm(c) => {
                self.mov_i(blk, r_k, c);
                self.alu_r(blk, AluKind::Sub, r_k, r_k, r_kk);
            }
            MachineOperand::Reg(rk) => self.alu_r(blk, AluKind::Sub, r_k, rk, r_kk),
            _ => return None,
        }
        self.alu_i(blk, AluKind::Min, r_k, r_k, kc);
        Some(())
    }

    /// Emits a guarded jump ensuring `in_bounds[body_blk][r_pack_off] <= limit - 1`.
    pub(in crate::asm::isle) fn emit_pack_guard_and_bridge(
        &mut self,
        region: RegionId,
        guard_blk: usize,
        limit: i64,
        body_blk: usize,
        exit_blk: usize,
    ) {
        let bridge = self.new_block(region, false, false);
        debug_assert_eq!(bridge, guard_blk + 1);
        self.cbr_i(guard_blk, CmpKind::Ult, self.r_pack_off, limit, body_blk);
        self.jmp(guard_blk, bridge);
        self.jmp(bridge, exit_blk);
    }

    pub(in crate::asm::isle) fn emit_entry_dim_guards(
        &mut self,
        b_entry: usize,
        b_exit: usize,
        first_loop: usize,
        dim_ops: [MachineOperand; 3],
        extra_gprs: &[PhysReg],
    ) -> Option<()> {
        let root_id = self.spec.root_region;
        for r in [
            self.r_j,
            self.r_kk,
            self.r_i,
            self.r_k,
            self.r_pack_off,
            self.r_a0,
            self.r_tmp,
        ] {
            self.mov_i(b_entry, r, 0);
        }
        for &r in extra_gprs {
            self.mov_i(b_entry, r, 0);
        }
        let mut cur = b_entry;
        let mut early = false;
        for op in dim_ops {
            match op {
                MachineOperand::Imm(c) if c <= 0 => {
                    self.jmp(cur, b_exit);
                    early = true;
                    break;
                }
                MachineOperand::Imm(_) => {}
                MachineOperand::Reg(dr) => {
                    let next = self.new_block(root_id, false, false);
                    self.cbr_i(cur, CmpKind::Le, dr, 0, b_exit);
                    self.jmp(cur, next);
                    cur = next;
                }
                _ => return None,
            }
        }
        if !early {
            self.jmp(cur, first_loop);
        }
        Some(())
    }

    pub(in crate::asm::isle) fn finish_sgemm_function(
        self,
        func: &Function,
        map: &RegMap,
        profile: ArchProfile,
        pinned_buf_regs: BTreeMap<u8, PhysReg>,
        frame_bytes: u32,
        extra_gprs: &[PhysReg],
    ) -> LoweredFunction {
        let mut synced = map.clone();
        synced.profile = profile;
        synced.buf_regs = pinned_buf_regs;
        synced.spills = 0;
        synced.hot_spills = 0;
        synced.frame_bytes = frame_bytes;
        synced.stack_slots.clear();
        synced.hoisted_consts.clear();
        synced.loop_back_edges.clear();
        synced.scratch_gpr = None;

        let root = &func.regions[self.spec.root_region];
        synced.assignments = root
            .arguments
            .iter()
            .enumerate()
            .filter_map(|(i, &id)| {
                let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
                    || func.nodes[id].ty.is_mem_token();
                (!is_buf).then(|| self.dim_regs.get(&id).copied().map(|r| (id, r)))?
            })
            .collect();

        let mut peak_gprs = synced.buf_regs.len() + synced.assignments.len();
        let mut callee_saved = Vec::new();
        let mut record = |r: PhysReg| {
            if r.class == RegClass::Gpr {
                peak_gprs = peak_gprs.max(usize::from(r.index) + 1);
                if profile.is_callee_saved(r) && !callee_saved.contains(&r) {
                    callee_saved.push(r);
                }
            }
        };
        let core_regs = [
            self.r_j,
            self.r_kk,
            self.r_i,
            self.r_k,
            self.r_pack_off,
            self.r_a0,
            self.r_tmp,
        ];
        for &r in synced
            .buf_regs
            .values()
            .chain(synced.assignments.values())
            .chain(core_regs.iter())
            .chain(extra_gprs.iter())
        {
            record(r);
        }
        synced.peak_gprs = peak_gprs;
        synced.peak_vecs = self.arch.peak_vecs;
        synced.callee_saved = callee_saved;

        let cls = self.arch.class_for_lanes(self.arch.vec_lanes);
        build_lowered_function(
            func,
            &synced,
            profile,
            cls,
            self.blocks,
            Some(PackedSimdInfo {
                class: cls,
                lanes: self.arch.vec_lanes,
                block_bytes: func.bufs.first().map_or(0, |b| b.block_bytes()),
                is_counted_loop: true,
            }),
            true,
        )
    }
}

/// Lowers a 2-column-vector B-packed SGEMM (`6x16` AVX2 or `8x32` AVX-512) using `SgemmCore`.
pub(in crate::asm::isle) fn lower_sgemm_2col_panel(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &SgemmSpec,
    arch: SgemmArch,
    kc: i64,
    frame_bytes: u32,
    mr_main: u8,
) -> Option<LoweredFunction> {
    let mut abi = setup_sgemm_abi(func, map, spec, false)?;
    let r_j = next_free_gpr(&mut abi.used_gprs)?;
    let r_kk = next_free_gpr(&mut abi.used_gprs)?;
    let r_i = next_free_gpr(&mut abi.used_gprs)?;
    let r_k = next_free_gpr(&mut abi.used_gprs)?;
    let r_pack_off = next_free_gpr(&mut abi.used_gprs)?;
    let r_a0 = next_free_gpr(&mut abi.used_gprs)?;
    let r_tmp = next_free_gpr(&mut abi.used_gprs)?;
    let r_a_hi_opt = next_free_gpr(&mut abi.used_gprs);

    let mut core = SgemmCore {
        spec,
        arch,
        kc_limit: kc,
        panel_limit_override: None,
        mc_limit_opt: None,
        dim_regs: abi.dim_regs,
        r_j,
        r_kk,
        r_i,
        r_k,
        r_pack_off,
        r_a0,
        r_tmp,
        r_a_hi_opt,
        r_bp_off_opt: None,
        r_ii_opt: None,
        r_iend_opt: None,
        blocks: Vec::new(),
    };

    let root_id = spec.root_region;
    let (m_op, n_op, k_op) = (
        core.dim_op(spec.m_dim)?,
        core.dim_op(spec.n_dim)?,
        core.dim_op(spec.k_dim)?,
    );
    let b_entry = core.new_block(root_id, false, false);
    let b_exit = core.new_block(root_id, false, false);
    core.blocks[b_exit].push_ret(Vec::new());

    let nr = i64::from(arch.vec_lanes) * 2;
    let n_rem = match spec.n_dim {
        DimRef::Const(n) if n > 0 => Some((n % nr) as usize),
        _ => None,
    };
    let mut next_j_tail = b_exit;
    if n_rem.is_none_or(|rem| (rem % 8) != 0) {
        next_j_tail = core.emit_tail_j_panel(1, next_j_tail)?;
    }
    if n_rem.is_none_or(|rem| (rem % 16) >= 8) {
        next_j_tail = core.emit_tail_j_panel(8, next_j_tail)?;
    }
    if nr >= 32 && n_rem.is_none_or(|rem| rem >= 16) {
        next_j_tail = core.emit_tail_j_panel(16, next_j_tail)?;
    }

    let b_j_chk = core.new_block(root_id, false, false);
    let b_kk_init = core.new_block(root_id, false, false);
    let b_kk_hdr = core.new_block(root_id, false, false);
    let b_kk_next = core.new_block(root_id, false, false);
    let b_j_next = core.new_block(root_id, false, false);

    let extra: Vec<_> = r_a_hi_opt.into_iter().collect();
    core.emit_entry_dim_guards(b_entry, b_exit, b_j_chk, [m_op, n_op, k_op], &extra)?;

    core.alu_i(b_j_chk, AluKind::Add, r_tmp, r_j, nr);
    core.cbr(b_j_chk, CmpKind::Ugt, r_tmp, n_op, next_j_tail);
    core.jmp(b_j_chk, b_kk_init);
    core.mov_i(b_kk_init, r_kk, 0);
    core.jmp(b_kk_init, b_kk_hdr);

    let m_rem = match spec.m_dim {
        DimRef::Const(m) if m > 0 => Some((m % i64::from(mr_main)) as usize),
        _ => None,
    };
    let tail_k8 = m_rem.is_none() || core.const_k8_pack_limit(2).is_some();
    let mut next_m = b_kk_next;
    for m_tail in [1u8, 2, 4] {
        if m_rem.is_none_or(|rem| (rem & usize::from(m_tail)) != 0) {
            next_m = core.emit_mr_tile(m_tail, 2, false, tail_k8, next_m)?;
        }
    }
    let b_i_chk = core.emit_mr_tile(mr_main, 2, true, true, next_m)?;

    let b_pack_done = core.new_block(root_id, false, false);
    core.mov_i(b_pack_done, r_i, 0);
    core.jmp(b_pack_done, b_i_chk);
    core.emit_pack_b_2col(b_kk_hdr, b_pack_done)?;

    core.alu_i(b_kk_next, AluKind::Add, r_kk, r_kk, kc);
    core.cbr(b_kk_next, CmpKind::Ult, r_kk, k_op, b_kk_hdr);
    core.jmp(b_kk_next, b_j_next);

    core.alu_i(b_j_next, AluKind::Add, r_j, r_j, nr);
    core.jmp(b_j_next, b_j_chk);

    Some(core.finish_sgemm_function(func, map, profile, abi.pinned_buf_regs, frame_bytes, &extra))
}
