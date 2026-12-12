//! Canonical RVSDG emission narrow waist (`RvsdgEmit`) shared by `kernel_fe` and `mir_bridge`.

use std::collections::BTreeMap;

use crate::ir::{
    BufAccess, BufDecl, CmpKind, ElemTy, Function, NodeId, ObligationKind, Op, RegionId,
    RegionKind, ValueDomain,
};

/// Partial integer operations guarded by a runtime `Gamma` check when invoked via `checked_*`.
#[derive(Clone, Copy)]
pub(crate) enum PartialOp {
    Div,
    Rem,
    Shl,
    Shr,
}

impl PartialOp {
    pub(crate) fn from_checked_method(method: &str) -> Self {
        match method {
            "checked_div" => Self::Div,
            "checked_rem" => Self::Rem,
            "checked_shl" => Self::Shl,
            _ => Self::Shr,
        }
    }
}

/// Returns the next fresh non-zero `alias_group` above all existing buffers.
pub(crate) fn next_unique_alias_group(bufs: &[BufDecl]) -> u16 {
    let mx = bufs.iter().map(|b| b.alias_group).max().unwrap_or(0);
    mx.saturating_add(1).max(1)
}

/// Resolves an integer constant through up to 3 lossless `Op::Cast` nodes.
pub(crate) fn const_int_through_cast(func: &Function, mut n: NodeId) -> Option<i64> {
    let (mut lo, mut hi) = (i128::MIN, i128::MAX);
    for _ in 0..3 {
        match func.nodes[n].op {
            Op::ConstInt(k) => return (lo..=hi).contains(&i128::from(k)).then_some(k),
            Op::Cast { val, to, .. } if to.is_int() && to != ElemTy::Bool => {
                let d = to.natural_domain();
                (lo, hi, n) = (lo.max(d.lo), hi.min(d.hi), val);
            }
            _ => return None,
        }
    }
    None
}

/// Returns the single canonical `Op::SliceLen(buf)` node hoisted to `func.root_region`.
pub(crate) fn canonical_slice_len(func: &mut Function, buf: u8) -> NodeId {
    let root = func.root_region;
    for &id in &func.regions[root].nodes {
        if matches!(func.nodes[id].op, Op::SliceLen(b) if b == buf) {
            return id;
        }
    }
    let id = func.push_node(root, ElemTy::U64, Op::SliceLen(buf));
    if let Some(last) = func.regions[root].nodes.pop() {
        func.regions[root].nodes.insert(0, last);
    }
    id
}

/// Returns either a static-length `ConstInt` in `region` or the canonical `Op::SliceLen(buf)`.
pub(crate) fn buf_len_node(func: &mut Function, region: RegionId, buf: u8) -> NodeId {
    match func.bufs[usize::from(buf)].known_len() {
        Some(n) => func.push_node(region, ElemTy::U64, Op::ConstInt(n as i64)),
        None => canonical_slice_len(func, buf),
    }
}

/// Emits a multi-output aggregate node (`Theta`/`Gamma`) in `r` and returns its `Project` nodes.
pub(crate) fn push_projs(f: &mut Function, r: RegionId, op: Op, tys: &[ElemTy]) -> Vec<NodeId> {
    let owner = f.push_node(r, tys[0], op);
    (0..tys.len())
        .map(|i| f.push_node(r, tys[i], Op::Project { owner, index: i }))
        .collect()
}

fn mem_op(f: &mut Function, r: RegionId, m: &mut NodeId, op: Op) -> NodeId {
    let id = f.push_node(r, ElemTy::MemToken, op);
    *m = id;
    id
}

fn guarded_op(f: &mut Function, r: RegionId, ty: ElemTy, op: Op, chk: NodeId) -> NodeId {
    let id = f.push_node(r, ty, op);
    f.bind_proof_guard(r, id, chk);
    id
}

fn sassert_cmp(
    f: &mut Function,
    r: RegionId,
    m: &mut NodeId,
    x: NodeId,
    k: CmpKind,
    y: i64,
    q: ObligationKind,
) -> NodeId {
    let c = f.ci(r, f.nodes[x].ty, y);
    let cond = f.cmp(r, k, x, c);
    f.sassert(r, m, cond, q)
}

fn gamma_args(f: &mut Function, br: RegionId, a_ty: ElemTy, b_ty: ElemTy) -> [NodeId; 3] {
    [a_ty, b_ty, ElemTy::MemToken].map(|t| f.add_region_arg(br, t, None))
}

/// Canonical RVSDG emission narrow waist shared across `kernel_fe` and `mir_bridge`.
pub(crate) trait RvsdgEmit {
    fn rvsdg_fn(&self) -> &Function;
    fn rvsdg_fn_mut(&mut self) -> &mut Function;

    fn op(&mut self, r: RegionId, ty: ElemTy, op: Op) -> NodeId {
        self.rvsdg_fn_mut().push_node(r, ty, op)
    }
    fn op_checked(&mut self, r: RegionId, ty: ElemTy, op: Op, ck: bool) -> NodeId {
        self.rvsdg_fn_mut().push_node_checked(r, ty, op, ck)
    }
    fn ci(&mut self, r: RegionId, ty: ElemTy, v: i64) -> NodeId {
        self.op(r, ty, Op::ConstInt(v))
    }
    fn c_bool(&mut self, r: RegionId, v: bool) -> NodeId {
        self.ci(r, ElemTy::Bool, i64::from(v))
    }
    fn cf32(&mut self, r: RegionId, bits: u32) -> NodeId {
        self.op(r, ElemTy::F32, Op::ConstF32(bits))
    }
    fn cmp(&mut self, r: RegionId, k: CmpKind, a: NodeId, b: NodeId) -> NodeId {
        self.op(r, ElemTy::Bool, Op::Cmp(k, a, b))
    }
    fn not_bool(&mut self, r: RegionId, b: NodeId) -> NodeId {
        let z = self.c_bool(r, false);
        self.cmp(r, CmpKind::Eq, b, z)
    }
    fn cast(&mut self, r: RegionId, val: NodeId, to: ElemTy) -> NodeId {
        let s = to.is_signed();
        self.op(r, to, Op::Cast { val, to, signed: s })
    }
    fn coerce(&mut self, r: RegionId, n: NodeId, to: ElemTy) -> NodeId {
        if self.rvsdg_fn().nodes[n].ty == to {
            n
        } else {
            self.cast(r, n, to)
        }
    }
    fn ensure_bool(&mut self, r: RegionId, n: NodeId, ty: ElemTy, inv: bool) -> NodeId {
        if !inv && ty == ElemTy::Bool {
            return n;
        }
        let z = self.ci(r, ty, 0);
        self.cmp(r, if inv { CmpKind::Eq } else { CmpKind::Ne }, n, z)
    }
    fn sel(&mut self, r: RegionId, ty: ElemTy, c: NodeId, t: NodeId, f: NodeId) -> NodeId {
        self.op(
            r,
            ty,
            Op::Select {
                cond: c,
                t_val: t,
                f_val: f,
            },
        )
    }
    fn buf_len(&mut self, r: RegionId, buf: u8) -> NodeId {
        buf_len_node(self.rvsdg_fn_mut(), r, buf)
    }
    fn bounds_check_len(&mut self, r: RegionId, idx: NodeId, len: NodeId) -> NodeId {
        self.op(r, ElemTy::U64, Op::BoundsCheck { idx, len })
    }
    fn bind_guard_if_valid(&mut self, r: RegionId, node: NodeId, guard: NodeId) {
        if crate::ir::util::is_valid_guard_node(self.rvsdg_fn(), guard) {
            self.rvsdg_fn_mut().bind_proof_guard(r, node, guard);
        }
    }
    fn load_guarded(
        &mut self,
        r: RegionId,
        mem: NodeId,
        buf: u8,
        ty: ElemTy,
        chk: NodeId,
    ) -> NodeId {
        guarded_op(
            self.rvsdg_fn_mut(),
            r,
            ty,
            Op::Load { mem, buf, idx: chk },
            chk,
        )
    }
    fn store_guarded(
        &mut self,
        r: RegionId,
        m: &mut NodeId,
        b: u8,
        chk: NodeId,
        v: NodeId,
    ) -> NodeId {
        let op = Op::Store {
            mem: *m,
            buf: b,
            idx: chk,
            val: v,
        };
        let st = guarded_op(self.rvsdg_fn_mut(), r, ElemTy::MemToken, op, chk);
        *m = st;
        st
    }
    fn sassert(
        &mut self,
        r: RegionId,
        m: &mut NodeId,
        cond: NodeId,
        kind: ObligationKind,
    ) -> NodeId {
        mem_op(
            self.rvsdg_fn_mut(),
            r,
            m,
            Op::SafetyAssert {
                mem: *m,
                cond,
                kind,
            },
        )
    }
    fn sassert_div_zero(&mut self, r: RegionId, m: &mut NodeId, d: NodeId) -> NodeId {
        sassert_cmp(
            self.rvsdg_fn_mut(),
            r,
            m,
            d,
            CmpKind::Ne,
            0,
            ObligationKind::DivZero,
        )
    }
    fn sassert_nonzero_params(
        &mut self,
        r: RegionId,
        m: &mut NodeId,
        ps: &[(NodeId, ElemTy)],
    ) -> BTreeMap<NodeId, NodeId> {
        ps.iter()
            .map(|&(p, _)| (p, self.sassert_div_zero(r, m, p)))
            .collect()
    }
    fn sassert_shift_bounds(&mut self, r: RegionId, m: &mut NodeId, sh: NodeId, w: u8) -> NodeId {
        sassert_cmp(
            self.rvsdg_fn_mut(),
            r,
            m,
            sh,
            CmpKind::Ult,
            i64::from(w.max(1)),
            ObligationKind::ShiftBounds { width: w },
        )
    }
    fn sassert_subslice_bound(
        &mut self,
        r: RegionId,
        m: &mut NodeId,
        b: u8,
        l: NodeId,
        rhs: NodeId,
    ) {
        if l != rhs && !matches!(self.rvsdg_fn().nodes[l].op, Op::Min(x, y) if x == rhs || y == rhs)
        {
            let cond = self.cmp(r, CmpKind::Ule, l, rhs);
            let _ = self.sassert(r, m, cond, ObligationKind::BufferBounds { buf: b, k: 0 });
        }
    }
    /// Emits a masked `wrapping_shl`/`wrapping_shr` guarded by a dominating `ShiftBounds` assert.
    fn emit_masked_shift(
        &mut self,
        r: RegionId,
        m: &mut NodeId,
        ty: ElemTy,
        lhs: NodeId,
        rhs: NodeId,
        shl: bool,
    ) -> NodeId {
        let mask = self.ci(r, ElemTy::U32, i64::from(ty.bits().max(1)) - 1);
        let sh32 = self.coerce(r, rhs, ElemTy::U32);
        let sh = self.op(r, ElemTy::U32, Op::BitAnd(sh32, mask));
        let sa = self.sassert_shift_bounds(r, m, sh, ty.bits());
        let op = match (shl, ty.is_unsigned()) {
            (true, _) => Op::Shl(lhs, sh),
            (false, true) => Op::Ushr(lhs, sh),
            (false, false) => Op::Shr(lhs, sh),
        };
        guarded_op(self.rvsdg_fn_mut(), r, ty, op, sa)
    }
    /// Emits a `ShiftBounds` safety assert when `sh` is bounded by a mask or unsigned rem.
    fn bitmask_shift_guard(
        &mut self,
        r: RegionId,
        m: &mut NodeId,
        sh: NodeId,
        ty: ElemTy,
    ) -> Option<NodeId> {
        let (mut cur, w, mut hi, mut ok) = (sh, i64::from(ty.bits().max(1)), i128::MAX, false);
        for _ in 0..3 {
            let f = self.rvsdg_fn();
            match f.nodes[cur].op {
                Op::Cast { val, to, .. } if to.is_int() && to != ElemTy::Bool => {
                    (hi, cur) = (hi.min(to.natural_domain().hi), val)
                }
                Op::BitAnd(l, rhs) => {
                    let c = const_int_through_cast(f, rhs).or_else(|| const_int_through_cast(f, l));
                    ok = c.is_some_and(|k| (0..w).contains(&k) && i128::from(k) <= hi);
                    break;
                }
                Op::Rem(l, rhs) => {
                    let lt = f.nodes[l].ty;
                    ok = lt.is_unsigned()
                        && lt != ElemTy::Bool
                        && const_int_through_cast(f, rhs)
                            .is_some_and(|k| (1..=w).contains(&k) && i128::from(k - 1) <= hi);
                    break;
                }
                _ => return None,
            }
        }
        ok.then(|| self.sassert_shift_bounds(r, m, sh, ty.bits()))
    }
    /// Emits saturating arithmetic (`saturating_add`/`saturating_sub`/`saturating_mul`).
    fn emit_saturating_op(
        &mut self,
        r: RegionId,
        m: &str,
        ty: ElemTy,
        a: NodeId,
        b: NodeId,
    ) -> NodeId {
        let bin = |x, y| match m {
            "saturating_add" => Op::Add(x, y),
            "saturating_sub" => Op::Sub(x, y),
            _ => Op::Mul(x, y),
        };
        if ty.bits() < 64 {
            let (a64, b64) = (
                self.coerce(r, a, ElemTy::I64),
                self.coerce(r, b, ElemTy::I64),
            );
            let wide = self.op(r, ElemTy::I64, bin(a64, b64));
            let d = ty.natural_domain();
            let [lo, hi] = [d.lo, d.hi].map(|v| self.ci(r, ElemTy::I64, v as i64));
            let lo_s = self.op(r, ElemTy::I64, Op::Max(wide, lo));
            let sat = self.op(r, ElemTy::I64, Op::Min(lo_s, hi));
            return self.coerce(r, sat, ty);
        }
        if ty == ElemTy::U64 && m != "saturating_mul" {
            let out = self.op(r, ty, bin(a, b));
            let (cond, edge) = if m == "saturating_add" {
                (self.cmp(r, CmpKind::Ult, out, a), u64::MAX as i64)
            } else {
                (self.cmp(r, CmpKind::Ult, a, b), 0)
            };
            let edge_c = self.ci(r, ty, edge);
            return self.sel(r, ty, cond, edge_c, out);
        }
        self.op(r, ty, bin(a, b))
    }
    /// Emits a guarded `Gamma` for a partial op (`checked_div`/`rem`/`shl`/`shr`).
    fn emit_guarded_partial_gamma(
        &mut self,
        r: RegionId,
        m: &mut NodeId,
        cond: NodeId,
        a: NodeId,
        b: NodeId,
        ty: ElemTy,
        kind: PartialOp,
    ) -> NodeId {
        let [br0, br1] = self.new_gamma_pair(r);
        let bt = self.rvsdg_fn().nodes[b].ty;
        let f = self.rvsdg_fn_mut();
        let [_, _, m0] = gamma_args(f, br0, ty, bt);
        let z0 = f.ci(br0, ty, 0);
        f.set_results(br0, vec![z0, m0]);
        let [a1, b1, m1] = gamma_args(f, br1, ty, bt);
        let op = match kind {
            PartialOp::Div => Op::Div(a1, b1),
            PartialOp::Rem => Op::Rem(a1, b1),
            PartialOp::Shl => Op::Shl(a1, b1),
            PartialOp::Shr if ty.is_unsigned() => Op::Ushr(a1, b1),
            PartialOp::Shr => Op::Shr(a1, b1),
        };
        let res1 = guarded_op(f, br1, ty, op, cond);
        f.set_results(br1, vec![res1, m1]);
        let g = Op::Gamma {
            pred: cond,
            inputs: vec![a, b, *m],
            branches: vec![br0, br1],
            output_tys: vec![ty, ElemTy::MemToken],
        };
        let outs = push_projs(f, r, g, &[ty, ElemTy::MemToken]);
        *m = outs[1];
        outs[0]
    }
    fn hfx(&mut self, r: RegionId, m: &mut NodeId, op_tag: u16, args: Vec<NodeId>) -> NodeId {
        mem_op(
            self.rvsdg_fn_mut(),
            r,
            m,
            Op::HostEffect {
                mem: *m,
                op_tag,
                args,
            },
        )
    }
    fn hfx_val(
        &mut self,
        r: RegionId,
        m: &mut NodeId,
        ty: ElemTy,
        op_tag: u16,
        args: Vec<NodeId>,
    ) -> NodeId {
        if ty == ElemTy::MemToken {
            return self.hfx(r, m, op_tag, args);
        }
        let val = self.op(
            r,
            ty,
            Op::HostEffect {
                mem: *m,
                op_tag,
                args,
            },
        );
        let _ = self.hfx(r, m, op_tag, vec![val]);
        val
    }
    fn add_buf_param(
        &mut self,
        name: &str,
        mut_: bool,
        elem: ElemTy,
        len: Option<usize>,
        ov: Option<ValueDomain>,
    ) -> u8 {
        let f = self.rvsdg_fn_mut();
        let (access, alias_group) = if mut_ {
            (BufAccess::MutNoAlias, next_unique_alias_group(&f.bufs))
        } else {
            (BufAccess::ReadOnly, 0)
        };
        let bid = f.add_buf(BufDecl {
            id: 0,
            name: name.to_owned(),
            elem_ty: elem,
            lanes: len.unwrap_or(0) as u16,
            access,
            static_len: len,
            domain: ov.unwrap_or_else(|| elem.natural_domain()),
            pre_init: true,
            alias_group,
        });
        let _ = f.add_param(name, ElemTy::Ptr, ValueDomain::top());
        if let Some(last) = f.params.last_mut() {
            last.buf = Some(bid);
        }
        bid
    }
    fn new_gamma_pair(&mut self, r: RegionId) -> [RegionId; 2] {
        let f = self.rvsdg_fn_mut();
        [0, 1].map(|branch_idx| {
            f.new_region(
                r,
                RegionKind::GammaBranch {
                    gamma_node: 0,
                    branch_idx,
                },
            )
        })
    }
    fn new_theta_body(&mut self, r: RegionId) -> RegionId {
        self.rvsdg_fn_mut()
            .new_region(r, RegionKind::ThetaBody { theta_node: 0 })
    }
    fn emit_theta_projs(
        &mut self,
        r: RegionId,
        inputs: Vec<NodeId>,
        body: RegionId,
        tys: &[ElemTy],
    ) -> Vec<NodeId> {
        let op = Op::Theta {
            inputs,
            body,
            output_tys: tys.to_vec(),
        };
        push_projs(self.rvsdg_fn_mut(), r, op, tys)
    }
}

impl RvsdgEmit for Function {
    fn rvsdg_fn(&self) -> &Function {
        self
    }
    fn rvsdg_fn_mut(&mut self) -> &mut Function {
        self
    }
}
