#![forbid(unsafe_code)]

//! Fail-closed 1-to-1 cross-kernel GPU grid fuser (dispatches 2 -> 1).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::host_effect::{
    GPU_TAG_FCOS32, GPU_TAG_FEXP32, GPU_TAG_FFLOOR32, GPU_TAG_FLDEXP32, GPU_TAG_FLOG32,
    GPU_TAG_FRSQRT32, GPU_TAG_FSIN32,
};
use crate::ir::lattice::{CmpKind, NodeId, RegionId};
use crate::ir::rvsdg::{BufAccess, ElemTy, Function, Op, RegionKind};
use crate::opt::symplectic_color::{ColorAxis, IsaId, color_type_function};

/// Result bundle produced by [`fuse_adjacent_grid_kernels`].
#[derive(Clone, Debug)]
pub struct FusedKernelPlan {
    pub fused: Function,
    pub eliminated_buf_name: String,
    pub producer_name: String,
    pub consumer_name: String,
    pub before_buf_count: usize,
    pub after_buf_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum GuardBound {
    ScalarParam(String),
    SliceLen(String),
    Const(i64),
}

struct KernelShape {
    gid_param_idx: usize,
    gid_arg: NodeId,
    gid_ty: ElemTy,
    active_reg: RegionId,
    guard_bound: Option<GuardBound>,
    guard_cmp: CmpKind,
    guard_uses_pos_check: bool,
    guard_pred_nodes: BTreeSet<NodeId>,
    entry_mem: NodeId,
}

fn is_gid_x_param(name: &str) -> bool {
    matches!(name, "gid" | "gid_x" | "gx" | "global_id")
}

fn is_pure_math_gpu_tag(op_tag: u16) -> bool {
    matches!(
        op_tag,
        GPU_TAG_FRSQRT32
            | GPU_TAG_FEXP32
            | GPU_TAG_FLOG32
            | GPU_TAG_FSIN32
            | GPU_TAG_FCOS32
            | GPU_TAG_FFLOOR32
            | GPU_TAG_FLDEXP32
    )
}

fn find_unique_buf(f: &Function, name: &str, role: &str) -> Result<u8, String> {
    let mut found = None;
    for b in f.bufs.iter().filter(|b| b.name == name) {
        if found.replace(b.id).is_some() { return Err(format!("{role}: dup buf '{name}'")); }
    }
    found.ok_or_else(|| format!("{role}: missing buf '{name}'"))
}

fn find_gid_x_param(f: &Function) -> Result<(usize, NodeId, ElemTy), String> {
    let root = f.regions.get(f.root_region).ok_or("missing root")?;
    let mut found = None;
    for (idx, p) in f.params.iter().enumerate() {
        if p.buf.is_none() && is_gid_x_param(&p.name) {
            if found.is_some() { return Err(format!("{}: dup gid_x", f.name)); }
            let &arg = root.arguments.get(idx).ok_or("missing gid_x arg")?;
            if !p.ty.is_int() { return Err(format!("{}: non-int gid_x", f.name)); }
            found = Some((idx, arg, p.ty));
        }
    }
    found.ok_or_else(|| format!("{}: missing gid_x", f.name))
}

fn peel_int_casts(f: &Function, mut cur: NodeId) -> NodeId {
    for _ in 0..8 {
        match f.nodes.get(cur).map(|n| &n.op) {
            Some(Op::Cast { val, to, .. }) if to.is_int() => cur = *val,
            _ => return cur,
        }
    }
    cur
}

fn is_exact_thread_idx(f: &Function, mut cur: NodeId, gid_arg: NodeId) -> bool {
    for _ in 0..8 {
        if cur == gid_arg { return true; }
        match f.nodes.get(cur).map(|n| &n.op) {
            Some(Op::Cast { val, to, .. }) if to.is_int() => cur = *val,
            Some(Op::BoundsCheck { idx, .. }) => cur = *idx,
            _ => return false,
        }
    }
    false
}

fn extract_guard_bound(f: &Function, rhs: NodeId) -> Result<GuardBound, String> {
    let node = f.nodes.get(peel_int_casts(f, rhs)).ok_or("bad guard bound")?;
    match node.op {
        Op::RegionArg { region, index } if region == f.root_region => {
            let p = f.params.get(index).ok_or("bad guard param")?;
            if p.buf.is_some() { return Err("buf guard param".into()); }
            Ok(GuardBound::ScalarParam(p.name.clone()))
        }
        Op::SliceLen(bid) => Ok(GuardBound::SliceLen(
            f.bufs.iter().find(|d| d.id == bid).ok_or("missing SliceLen")?.name.clone(),
        )),
        Op::ConstInt(k) => Ok(GuardBound::Const(k)),
        _ => Err(format!("bad guard op {:?}", node.op)),
    }
}

fn parse_guard_pred(f: &Function, pred: NodeId, gid: NodeId) -> Result<(GuardBound, CmpKind, bool, BTreeSet<NodeId>), String> {
    let mut pn = BTreeSet::new();
    match f.nodes.get(pred).ok_or("bad guard pred")?.op {
        Op::Cmp(cmp @ (CmpKind::Ult | CmpKind::Lt), l, r) => {
            if !is_exact_thread_idx(f, l, gid) { return Err("guard lhs != gid_x".into()); }
            pn.insert(pred);
            Ok((extract_guard_bound(f, r)?, cmp, false, pn))
        }
        Op::BitAnd(a, b) => {
            let ao = &f.nodes.get(a).ok_or("bad guard lhs")?.op;
            let bo = &f.nodes.get(b).ok_or("bad guard rhs")?.op;
            let (po, ro) = match (ao, bo) {
                (Op::Cmp(CmpKind::Lt, zl, zr), Op::Cmp(CmpKind::Ult, gl, gr)) => ((*zl, *zr), (*gl, *gr)),
                (Op::Cmp(CmpKind::Ult, gl, gr), Op::Cmp(CmpKind::Lt, zl, zr)) => ((*zl, *zr), (*gl, *gr)),
                _ => return Err("bad guard BitAnd".into()),
            };
            let zero = matches!(f.nodes.get(po.0).map(|n| &n.op), Some(Op::ConstInt(0)));
            if !zero || !is_exact_thread_idx(f, ro.0, gid) { return Err("bad guard range".into()); }
            let (b0, b1) = (extract_guard_bound(f, po.1)?, extract_guard_bound(f, ro.1)?);
            if b0 != b1 { return Err("guard bounds disagree".into()); }
            pn.extend([pred, a, b]);
            Ok((b0, CmpKind::Ult, true, pn))
        }
        ref op => Err(format!("bad guard pred {op:?}")),
    }
}

fn check_ops_fusable(f: &Function, role: &str) -> Result<(), String> {
    for n in &f.nodes {
        match n.op {
            Op::Theta { .. } => return Err(format!("{role}: Op::Theta")),
            Op::Alloc { .. } | Op::Free { .. } | Op::Init { .. } | Op::CheckGen { .. } => {
                return Err(format!("{role}: lifecycle op {:?}", n.op));
            }
            Op::HostEffect { op_tag, .. } if !is_pure_math_gpu_tag(op_tag) => {
                return Err(format!("{role}: HostEffect 0x{op_tag:04x}"));
            }
            _ => {}
        }
    }
    Ok(())
}

fn analyze_kernel_shape(func: &Function, role: &str) -> Result<KernelShape, String> {
    func.validate().map_err(|e| format!("{role}: invalid RVSDG: {e:?}"))?;
    check_ops_fusable(func, role)?;
    if func.return_tys.as_slice() != [ElemTy::MemToken] {
        return Err(format!("{role}: must return [MemToken]"));
    }
    let root = func.regions.get(func.root_region).ok_or("missing root")?;
    if root.results.len() != 1 { return Err(format!("{role}: root needs 1 result")); }
    let (gid_param_idx, gid_arg, gid_ty) = find_gid_x_param(func)?;
    let gammas: Vec<NodeId> = root.nodes.iter().copied()
        .filter(|&nid| matches!(func.nodes.get(nid).map(|n| &n.op), Some(Op::Gamma { .. })))
        .collect();
    if gammas.is_empty() {
        let entry_mem = root.nodes.iter().copied()
            .find(|&nid| matches!(func.nodes.get(nid).map(|n| &n.op), Some(Op::MemInit)))
            .ok_or_else(|| format!("{role}: missing MemInit"))?;
        return Ok(KernelShape {
            gid_param_idx, gid_arg, gid_ty, active_reg: func.root_region,
            guard_bound: None, guard_cmp: CmpKind::Ult, guard_uses_pos_check: false,
            guard_pred_nodes: BTreeSet::new(), entry_mem,
        });
    }
    if gammas.len() != 1 { return Err(format!("{role}: multiple top-level Gammas")); }
    let g_nid = gammas[0];
    for &nid in &root.nodes {
        if nid == g_nid { continue; }
        if let Some(op) = func.nodes.get(nid).map(|n| &n.op) {
            if matches!(
                op,
                Op::Store { .. } | Op::Load { .. } | Op::SafetyAssert { .. } | Op::HostEffect { .. }
                    | Op::Alloc { .. } | Op::Free { .. } | Op::Init { .. } | Op::CheckGen { .. }
                    | Op::Theta { .. } | Op::Gamma { .. }
            ) {
                return Err(format!("{role}: root effect {op:?}"));
            }
        }
    }
    let Op::Gamma { pred, ref inputs, ref branches, ref output_tys } = func.nodes[g_nid].op else {
        return Err(format!("{role}: expected Gamma"));
    };
    if branches.len() != 2 || inputs.len() != 1 || output_tys.as_slice() != [ElemTy::MemToken] {
        return Err(format!("{role}: guard Gamma must be 2-branch MemToken"));
    }
    let (e_reg, t_reg) = (&func.regions[branches[0]], &func.regions[branches[1]]);
    if !e_reg.nodes.is_empty() || e_reg.arguments.len() != 1 || e_reg.results != e_reg.arguments {
        return Err(format!("{role}: guard else must be MemToken no-op"));
    }
    if t_reg.arguments.len() != 1 || t_reg.results.len() != 1 {
        return Err(format!("{role}: guard then must take/yield 1 MemToken"));
    }
    if t_reg.nodes.iter().any(|&nid| {
        matches!(func.nodes.get(nid).map(|n| &n.op), Some(Op::Gamma { .. } | Op::Theta { .. }))
    }) {
        return Err(format!("{role}: nested control flow in guard body"));
    }
    if !matches!(
        func.nodes.get(root.results[0]).map(|n| &n.op),
        Some(Op::Project { owner, index: 0 }) if *owner == g_nid
    ) {
        return Err(format!("{role}: root != guard proj"));
    }
    let (gb, gcmp, pos, pn) = parse_guard_pred(func, pred, gid_arg)?;
    Ok(KernelShape {
        gid_param_idx, gid_arg, gid_ty, active_reg: branches[1],
        guard_bound: Some(gb), guard_cmp: gcmp, guard_uses_pos_check: pos,
        guard_pred_nodes: pn, entry_mem: t_reg.arguments[0],
    })
}

fn verify_no_mid_escape(f: &Function, sh: &KernelShape, mid: u8, role: &str) -> Result<(), String> {
    for node in &f.nodes {
        match node.op {
            Op::BufPtr(bid) if bid == mid => return Err(format!("{role}: BufPtr escapes mid")),
            Op::SliceLen(bid) if bid == mid => {
                let in_g = sh.guard_pred_nodes.iter().any(|&pn| {
                    let mut ops = Vec::with_capacity(4);
                    f.nodes[pn].op.operands(&mut ops);
                    ops.iter().any(|&o| peel_int_casts(f, o) == node.id)
                });
                if !in_g { return Err(format!("{role}: SliceLen(mid) outside guard")); }
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_producer_stores(prod: &Function, sh: &KernelShape, mid: u8) -> Result<(NodeId, NodeId), String> {
    verify_no_mid_escape(prod, sh, mid, "producer")?;
    let mut info = None;
    for node in &prod.nodes {
        match node.op {
            Op::Load { buf, .. } if buf == mid => return Err("producer: reads mid".into()),
            Op::Store { buf, idx, val, .. } => {
                if buf != mid { return Err(format!("producer: extra Store buf {buf}")); }
                if node.region != sh.active_reg { return Err("producer: Store off active reg".into()); }
                if !is_exact_thread_idx(prod, idx, sh.gid_arg) {
                    return Err("producer: Store idx != gid_x".into());
                }
                if info.is_some() { return Err("producer: multiple Stores to mid".into()); }
                info = Some((node.id, val));
            }
            _ => {}
        }
    }
    info.ok_or_else(|| "producer: zero Stores to mid".into())
}

fn check_consumer_loads(cons: &Function, sh: &KernelShape, mid: u8) -> Result<BTreeSet<NodeId>, String> {
    verify_no_mid_escape(cons, sh, mid, "consumer")?;
    let mut loads = BTreeSet::new();
    for node in &cons.nodes {
        match node.op {
            Op::Store { buf, .. } if buf == mid => return Err("consumer: writes ReadOnly mid".into()),
            Op::Load { buf, idx, .. } if buf == mid => {
                if node.region != sh.active_reg { return Err("consumer: Load off active reg".into()); }
                if !is_exact_thread_idx(cons, idx, sh.gid_arg) {
                    return Err("consumer: stencil/shifted Load index".into());
                }
                loads.insert(node.id);
            }
            _ => {}
        }
    }
    if loads.is_empty() { return Err("consumer: zero Loads from mid".into()); }
    Ok(loads)
}

fn resolve_fused_guard(
    prod: &Function,
    cons: &Function,
    pm: u8,
    p: &KernelShape,
    c: &KernelShape,
    mid: &str,
) -> Result<(Option<GuardBound>, CmpKind, bool), String> {
    match (&p.guard_bound, &c.guard_bound) {
        (None, None) => Ok((None, CmpKind::Ult, false)),
        (Some(pb), Some(cb)) => {
            if p.guard_cmp != c.guard_cmp {
                return Err(format!("guard cmp mismatch: {:?} vs {:?}", p.guard_cmp, c.guard_cmp));
            }
            let pos = p.guard_uses_pos_check || c.guard_uses_pos_check;
            if pb == cb { return Ok((Some(cb.clone()), p.guard_cmp, pos)); }
            if let (GuardBound::SliceLen(pn), GuardBound::SliceLen(cn)) = (pb, cb) {
                if pn == mid && cn != mid {
                    let pl = prod.bufs.iter().find(|b| b.id == pm).and_then(|b| b.static_len);
                    let cl = cons.bufs.iter().find(|b| b.name == *cn).and_then(|b| b.static_len);
                    if matches!((pl, cl), (Some(pk), Some(ck)) if pk == ck) {
                        return Ok((Some(cb.clone()), p.guard_cmp, pos));
                    }
                    return Err(format!("unproven SliceLen {pn}->{cn}: {pl:?} vs {cl:?}"));
                }
            }
            Err(format!("guard mismatch: {pb:?} vs {cb:?}"))
        }
        _ => Err("guard mismatch: guarded vs unguarded".into()),
    }
}

struct FusionEmitter {
    out: Function, root_mem_init: NodeId, gid_out_arg: NodeId,
    buf_map: [BTreeMap<u8, u8>; 2], arg_map: [BTreeMap<NodeId, NodeId>; 2], node_map: [BTreeMap<NodeId, NodeId>; 2],
    buf_by_name: BTreeMap<String, u8>, scalar_by_name: BTreeMap<String, (NodeId, ElemTy)>,
}

impl FusionEmitter {
    fn new(name: String) -> Self {
        Self {
            out: Function::new(name), root_mem_init: 0, gid_out_arg: 0,
            buf_map: [BTreeMap::new(), BTreeMap::new()], arg_map: [BTreeMap::new(), BTreeMap::new()],
            node_map: [BTreeMap::new(), BTreeMap::new()],
            buf_by_name: BTreeMap::new(), scalar_by_name: BTreeMap::new(),
        }
    }

    fn merge_buffers(&mut self, prod: &Function, cons: &Function, pmid: u8, cmid: u8) -> Result<(usize, usize), String> {
        let mut by_name: BTreeMap<String, (u8, BufAccess, ElemTy)> = BTreeMap::new();
        for (side, f, mid) in [(0usize, prod, pmid), (1usize, cons, cmid)] {
            for b in f.bufs.iter().filter(|b| b.id != mid) {
                if !matches!(b.access, BufAccess::ReadOnly | BufAccess::MutNoAlias) {
                    return Err(format!("unsupported buf access {:?} for '{}'", b.access, b.name));
                }
                if let Some(&(eid, acc, ety)) = by_name.get(&b.name) {
                    if ety != b.elem_ty { return Err(format!("elem_ty conflict '{}'", b.name)); }
                    if acc == BufAccess::ReadOnly && b.access == BufAccess::ReadOnly {
                        self.buf_map[side].insert(b.id, eid);
                        continue;
                    }
                    return Err(format!("mutable buf conflict '{}'", b.name));
                }
                let id = self.out.add_buf(b.clone());
                self.buf_map[side].insert(b.id, id);
                self.buf_by_name.insert(b.name.clone(), id);
                by_name.insert(b.name.clone(), (id, b.access, b.elem_ty));
            }
        }
        let after = self.out.bufs.len();
        Ok((after.saturating_add(1), after))
    }

    fn merge_params(&mut self, funcs: [&Function; 2], sh: [&KernelShape; 2], mids: [u8; 2]) -> Result<(), String> {
        if sh[0].gid_ty != sh[1].gid_ty { return Err("gid_x type mismatch".into()); }
        let mut added_buf: BTreeMap<u8, NodeId> = BTreeMap::new();
        let mut gid_added = false;
        for s in 0..2 {
            let root = &funcs[s].regions[funcs[s].root_region];
            for (idx, p) in funcs[s].params.iter().enumerate() {
                let oa = root.arguments[idx];
                if let Some(ob) = p.buf {
                    if ob == mids[s] { continue; }
                    let &nb = self.buf_map[s].get(&ob).ok_or("unmapped buf")?;
                    let tgt = if let Some(&ex) = added_buf.get(&nb) { ex } else {
                        let na = self.out.add_param(p.name.clone(), p.ty, p.domain);
                        let pi = self.out.params.len() - 1;
                        self.out.params[pi].buf = Some(nb);
                        added_buf.insert(nb, na);
                        na
                    };
                    self.arg_map[s].insert(oa, tgt);
                } else if idx == sh[s].gid_param_idx {
                    if !gid_added {
                        self.gid_out_arg = self.out.add_param("gid_x", p.ty, p.domain);
                        gid_added = true;
                    }
                    self.arg_map[s].insert(oa, self.gid_out_arg);
                } else if let Some(&(ea, ety)) = self.scalar_by_name.get(&p.name) {
                    if ety != p.ty { return Err(format!("param type conflict '{}'", p.name)); }
                    self.arg_map[s].insert(oa, ea);
                } else {
                    let na = self.out.add_param(p.name.clone(), p.ty, p.domain);
                    self.scalar_by_name.insert(p.name.clone(), (na, p.ty));
                    self.arg_map[s].insert(oa, na);
                }
            }
        }
        Ok(())
    }

    fn emit_guard_pred(&mut self, bound: &GuardBound, cmp: CmpKind, pos: bool, gty: ElemTy) -> Result<NodeId, String> {
        let bn = match bound {
            GuardBound::ScalarParam(n) => self.scalar_by_name.get(n).ok_or("missing guard scalar")?.0,
            GuardBound::SliceLen(n) => {
                let &bid = self.buf_by_name.get(n).ok_or("missing guard buf")?;
                self.out.push_node(0, gty, Op::SliceLen(bid))
            }
            GuardBound::Const(k) => self.out.push_node(0, gty, Op::ConstInt(*k)),
        };
        let rhs = if self.out.nodes[bn].ty == gty { bn } else {
            self.out.push_node(0, gty, Op::Cast { val: bn, to: gty, signed: gty.is_signed() })
        };
        let in_r = self.out.push_node(0, ElemTy::Bool, Op::Cmp(cmp, self.gid_out_arg, rhs));
        if pos {
            let z = self.out.push_node(0, gty, Op::ConstInt(0));
            let p = self.out.push_node(0, ElemTy::Bool, Op::Cmp(CmpKind::Lt, z, rhs));
            Ok(self.out.push_node(0, ElemTy::Bool, Op::BitAnd(p, in_r)))
        } else { Ok(in_r) }
    }

    fn map_ref(&mut self, src_fn: &Function, side: usize, orig: NodeId) -> Result<NodeId, String> {
        if let Some(&m) = self.node_map[side].get(&orig) {
            return Ok(m);
        }
        if let Some(&m) = self.arg_map[side].get(&orig) {
            return Ok(m);
        }
        let sn = src_fn.nodes.get(orig).ok_or("dangling node ref")?.clone();
        if sn.region != src_fn.root_region {
            return Err(format!("missing mapped active-region node {orig}"));
        }
        let new_nid = self.clone_op(src_fn, side, &sn.op, sn.ty, sn.checked_overflow, 0)?;
        self.node_map[side].insert(orig, new_nid);
        Ok(new_nid)
    }

    fn clone_op(&mut self, f: &Function, s: usize, op: &Op, ty: ElemTy, checked: bool, dst: RegionId) -> Result<NodeId, String> {
        macro_rules! m { ($x:expr) => { self.map_ref(f, s, *$x)? }; }
        macro_rules! bin { ($v:ident, $a:expr, $b:expr) => { Op::$v(m!($a), m!($b)) }; }
        macro_rules! un { ($v:ident, $a:expr) => { Op::$v(m!($a)) }; }
        let rb = |em: &Self, bid: u8| em.buf_map[s].get(&bid).copied().ok_or("unmapped buf");
        let mapped = match op {
            Op::MemInit => return Ok(self.root_mem_init),
            Op::ConstInt(v) => Op::ConstInt(*v),
            Op::ConstF32(b) => Op::ConstF32(*b),
            Op::ConstF64(b) => Op::ConstF64(*b),
            Op::BufPtr(b) => Op::BufPtr(rb(self, *b)?),
            Op::SliceLen(b) => Op::SliceLen(rb(self, *b)?),
            Op::Load { mem, buf, idx } => {
                Op::Load { mem: m!(mem), buf: rb(self, *buf)?, idx: m!(idx) }
            }
            Op::Store { mem, buf, idx, val } => {
                Op::Store { mem: m!(mem), buf: rb(self, *buf)?, idx: m!(idx), val: m!(val) }
            }
            Op::BoundsCheck { idx, len } => Op::BoundsCheck { idx: m!(idx), len: m!(len) },
            Op::SafetyAssert { mem, cond, kind } => {
                Op::SafetyAssert { mem: m!(mem), cond: m!(cond), kind: kind.clone() }
            }
            Op::HostEffect { mem, op_tag, args } => {
                let nm = m!(mem);
                let mut nargs = Vec::with_capacity(args.len());
                for a in args { nargs.push(m!(a)); }
                Op::HostEffect { mem: nm, op_tag: *op_tag, args: nargs }
            }
            Op::Add(a, b) => bin!(Add, a, b),
            Op::Sub(a, b) => bin!(Sub, a, b),
            Op::Mul(a, b) => bin!(Mul, a, b),
            Op::Div(a, b) => bin!(Div, a, b),
            Op::Rem(a, b) => bin!(Rem, a, b),
            Op::Shl(a, b) => bin!(Shl, a, b),
            Op::Shr(a, b) => bin!(Shr, a, b),
            Op::Ushr(a, b) => bin!(Ushr, a, b),
            Op::BitAnd(a, b) => bin!(BitAnd, a, b),
            Op::BitOr(a, b) => bin!(BitOr, a, b),
            Op::BitXor(a, b) => bin!(BitXor, a, b),
            Op::Min(a, b) => bin!(Min, a, b),
            Op::Max(a, b) => bin!(Max, a, b),
            Op::Cmp(k, a, b) => Op::Cmp(*k, m!(a), m!(b)),
            Op::BitNot(a) => un!(BitNot, a),
            Op::Neg(a) => un!(Neg, a),
            Op::Popcnt(a) => un!(Popcnt, a),
            Op::Tzcnt(a) => un!(Tzcnt, a),
            Op::Lzcnt(a) => un!(Lzcnt, a),
            Op::Abs(a) => un!(Abs, a),
            Op::FSqrt(a) => un!(FSqrt, a),
            Op::Cast { val, to, signed } => Op::Cast { val: m!(val), to: *to, signed: *signed },
            Op::Select { cond, t_val, f_val } => {
                Op::Select { cond: m!(cond), t_val: m!(t_val), f_val: m!(f_val) }
            }
            Op::Fma(a, b, c) => Op::Fma(m!(a), m!(b), m!(c)),
            Op::Broadcast { val, lanes } => Op::Broadcast { val: m!(val), lanes: *lanes },
            Op::Shuffle { lhs, rhs, mask, lanes } => {
                Op::Shuffle { lhs: m!(lhs), rhs: m!(rhs), mask: *mask, lanes: *lanes }
            }
            Op::BarrettDiv { val, divisor, mul_const, shift, signed } => Op::BarrettDiv {
                val: m!(val), divisor: *divisor, mul_const: *mul_const, shift: *shift, signed: *signed,
            },
            Op::MersenneRem { val, k } => Op::MersenneRem { val: m!(val), k: *k },
            Op::NarrowPack { lhs, rhs, src_ty, dst_ty, saturating } => Op::NarrowPack {
                lhs: m!(lhs), rhs: m!(rhs), src_ty: *src_ty, dst_ty: *dst_ty, saturating: *saturating,
            },
            other => return Err(format!("unsupported op: {other:?}")),
        };
        Ok(self.out.push_node_checked(dst, ty, mapped, checked))
    }
    fn emit_side(
        &mut self,
        f: &Function,
        side: usize,
        src_reg: RegionId,
        active: RegionId,
        skip_nid: Option<NodeId>,
        sub_loads: Option<(&BTreeSet<NodeId>, NodeId)>,
        mut cur_mem: NodeId,
    ) -> Result<NodeId, String> {
        for &nid in &f.regions[src_reg].nodes {
            if skip_nid == Some(nid) { self.node_map[side].insert(nid, cur_mem); continue; }
            if let Some((set, val)) = sub_loads {
                if set.contains(&nid) { self.node_map[side].insert(nid, val); continue; }
            }
            let node = &f.nodes[nid];
            if matches!(node.op, Op::MemInit) { self.node_map[side].insert(nid, cur_mem); continue; }
            let nn = self.clone_op(f, side, &node.op, node.ty, node.checked_overflow, active)?;
            self.node_map[side].insert(nid, nn);
            if node.ty == ElemTy::MemToken { cur_mem = nn; }
        }
        Ok(cur_mem)
    }
}

/// Fuses two adjacent 1-to-1 elementwise GPU grid kernels sharing `shared_buf_name`.
pub fn fuse_adjacent_grid_kernels(
    prod: &Function,
    cons: &Function,
    shared_buf_name: &str,
) -> Result<FusedKernelPlan, String> {
    let (pm, cm) = (find_unique_buf(prod, shared_buf_name, "prod")?, find_unique_buf(cons, shared_buf_name, "cons")?);
    let pd = prod.bufs.iter().find(|b| b.id == pm).ok_or("missing prod mid")?;
    let cd = cons.bufs.iter().find(|b| b.id == cm).ok_or("missing cons mid")?;
    if pd.access != BufAccess::MutNoAlias || cd.access != BufAccess::ReadOnly || pd.elem_ty != cd.elem_ty {
        return Err(format!("incompatible shared buf '{shared_buf_name}'"));
    }
    let (ps, cs) = (analyze_kernel_shape(prod, "prod")?, analyze_kernel_shape(cons, "cons")?);
    let (gb, gcmp, pos) = resolve_fused_guard(prod, cons, pm, &ps, &cs, shared_buf_name)?;
    let (st_nid, st_val) = check_producer_stores(prod, &ps, pm)?;
    let mid_loads = check_consumer_loads(cons, &cs, cm)?;

    let mut em = FusionEmitter::new(format!("{}_{}_fused", prod.name, cons.name));
    let (before_buf_count, after_buf_count) = em.merge_buffers(prod, cons, pm, cm)?;
    em.merge_params([prod, cons], [&ps, &cs], [pm, cm])?;
    em.out.opt_hint = cons.opt_hint;

    let entry_mem = em.out.push_node(0, ElemTy::MemToken, Op::MemInit);
    let (act, guard_pair) = if let Some(ref b) = gb {
        let pred = em.emit_guard_pred(b, gcmp, pos, ps.gid_ty)?;
        let br0 = em.out.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
        let m0 = em.out.add_region_arg(br0, ElemTy::MemToken, None);
        em.out.set_results(br0, vec![m0]);
        let br1 = em.out.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
        em.root_mem_init = em.out.add_region_arg(br1, ElemTy::MemToken, None);
        (br1, Some((br0, pred)))
    } else {
        em.root_mem_init = entry_mem;
        (0, None)
    };

    em.node_map[0].insert(ps.entry_mem, em.root_mem_init);
    let mm = em.emit_side(prod, 0, ps.active_reg, act, Some(st_nid), None, em.root_mem_init)?;
    let fmid = em.map_ref(prod, 0, st_val)?;
    em.node_map[1].insert(cs.entry_mem, mm);
    let cur = em.emit_side(cons, 1, cs.active_reg, act, None, Some((&mid_loads, fmid)), mm)?;

    if let Some((br0, pred)) = guard_pair {
        em.out.set_results(act, vec![cur]);
        let g = em.out.push_node(0, ElemTy::MemToken, Op::Gamma {
            pred, inputs: vec![entry_mem], branches: vec![br0, act], output_tys: vec![ElemTy::MemToken],
        });
        em.out.regions[br0].kind = RegionKind::GammaBranch { gamma_node: g, branch_idx: 0 };
        em.out.regions[act].kind = RegionKind::GammaBranch { gamma_node: g, branch_idx: 1 };
        let p = em.out.push_node(0, ElemTy::MemToken, Op::Project { owner: g, index: 0 });
        em.out.set_results(0, vec![p]);
    } else {
        em.out.set_results(0, vec![cur]);
    }
    em.out.return_tys = vec![ElemTy::MemToken];
    em.out.validate().map_err(|e| format!("fused validate: {e:?}"))?;

    let peak = color_type_function(&em.out, IsaId::AppleAgxG14x).total_color.get(ColorAxis::RegPressure);
    let cap = u64::from(IsaId::AppleAgxG14x.max_live_regs());
    if peak > cap { return Err(format!("reg_pressure {peak} > {cap}")); }
    Ok(FusedKernelPlan {
        fused: em.out, eliminated_buf_name: shared_buf_name.into(),
        producer_name: prod.name.clone(), consumer_name: cons.name.clone(),
        before_buf_count, after_buf_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::agx::device::{AgxDevice, AgxDispatchConfig};
    use crate::asm::agx::device_mem::AgxBuffer;
    use crate::asm::agx::grid_lower::compile_grid_rvsdg_to_agx_g14x_opt;
    use crate::asm::agx::grid_verify::{AGX_GRID_DEFAULT_SEED, verify_agx_grid_full};
    use crate::ir::host_effect::{GPU_TAG_ATOMIC_ADD_U32, GPU_TAG_SIMD_SHUFFLE_XOR, GPU_TAG_TG_BARRIER};
    use crate::ir::lattice::ValueDomain;
    use crate::ir::rvsdg::BufDecl;

    fn splitmix64(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn add_buf(f: &mut Function, name: &str, access: BufAccess) -> u8 {
        let id = f.add_buf(BufDecl {
            id: 0, name: name.into(), access, elem_ty: ElemTy::F32, lanes: 1,
            static_len: None, domain: ValueDomain::top(), pre_init: true, alias_group: 0,
        });
        let _ = f.add_param(name, ElemTy::Ptr, ValueDomain::top());
        let i = f.params.len() - 1;
        f.params[i].buf = Some(id);
        id
    }

    fn make_kernel(
        name: &str,
        in_names: [&str; 2],
        out_name: &str,
        guarded: bool,
        slice_len_buf: Option<usize>,
        has_alpha: bool,
        stencil_off: i64,
    ) -> Function {
        let mut f = Function::new(name);
        let (b0, b1, bout) = (
            add_buf(&mut f, in_names[0], BufAccess::ReadOnly),
            add_buf(&mut f, in_names[1], BufAccess::ReadOnly),
            add_buf(&mut f, out_name, BufAccess::MutNoAlias),
        );
        let alpha = has_alpha.then(|| f.add_param("alpha", ElemTy::F32, ValueDomain::top()));
        let len_p = (guarded && slice_len_buf.is_none())
            .then(|| f.add_param("len", ElemTy::U32, ValueDomain::top()));
        let gid = f.add_param("gid_x", ElemTy::U32, ValueDomain::top());
        let (reg, m0, guard) = if guarded {
            let bound = len_p.unwrap_or_else(|| f.push_node(0, ElemTy::U32, Op::SliceLen(bout)));
            let pred = f.push_node(0, ElemTy::Bool, Op::Cmp(CmpKind::Ult, gid, bound));
            let em = f.push_node(0, ElemTy::MemToken, Op::MemInit);
            let br0 = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
            let bm0 = f.add_region_arg(br0, ElemTy::MemToken, None);
            f.set_results(br0, vec![bm0]);
            let br1 = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
            let bm1 = f.add_region_arg(br1, ElemTy::MemToken, None);
            (br1, bm1, Some((pred, em, br0)))
        } else {
            (0, f.push_node(0, ElemTy::MemToken, Op::MemInit), None)
        };
        let idx0 = if stencil_off != 0 {
            let off = f.push_node(reg, ElemTy::U32, Op::ConstInt(stencil_off));
            f.push_node(reg, ElemTy::U32, Op::Add(gid, off))
        } else { gid };
        let v0 = f.push_node(reg, ElemTy::F32, Op::Load { mem: m0, buf: b0, idx: idx0 });
        let v1 = f.push_node(reg, ElemTy::F32, Op::Load { mem: m0, buf: b1, idx: gid });
        let lhs = match alpha {
            Some(a) => f.push_node(reg, ElemTy::F32, Op::Mul(v0, a)),
            None => f.push_node(reg, ElemTy::F32, Op::Mul(v0, v0)),
        };
        let val = f.push_node(reg, ElemTy::F32, Op::Add(lhs, v1));
        let st = f.push_node(reg, ElemTy::MemToken, Op::Store { mem: m0, buf: bout, idx: gid, val });
        if let Some((pred, em, br0)) = guard {
            f.set_results(reg, vec![st]);
            let g = f.push_node(0, ElemTy::MemToken, Op::Gamma {
                pred, inputs: vec![em], branches: vec![br0, reg], output_tys: vec![ElemTy::MemToken],
            });
            let p = f.push_node(0, ElemTy::MemToken, Op::Project { owner: g, index: 0 });
            f.set_results(0, vec![p]);
        } else {
            f.set_results(0, vec![st]);
        }
        f.return_tys = vec![ElemTy::MemToken];
        f
    }

    fn make_producer(g: bool, sl: bool) -> Function {
        make_kernel("prod", ["a", "b"], "mid", g, sl.then_some(2), true, 0)
    }

    fn make_consumer(g: bool, sl: bool, off: i64) -> Function {
        make_kernel("cons", ["mid", "c"], "out", g, sl.then_some(2), false, off)
    }

    fn run_fusion_parity(prod: &Function, cons: &Function, guarded: bool, n_elems: usize) {
        let plan = fuse_adjacent_grid_kernels(prod, cons, "mid").expect("fuse ok");
        plan.fused.validate().expect("fused validate");
        assert_eq!((plan.eliminated_buf_name.as_str(), plan.before_buf_count, plan.after_buf_count), ("mid", 5, 4));
        if guarded {
            let gn = plan.fused.nodes.iter().find(|n| matches!(n.op, Op::Gamma { .. })).expect("outer gamma").id;
            assert_ne!(gn, 0);
            for r in plan.fused.regions.iter().skip(1) {
                assert_eq!(match r.kind { RegionKind::GammaBranch { gamma_node, .. } => gamma_node, _ => 0 }, gn);
            }
        }
        let (pa, _) = compile_grid_rvsdg_to_agx_g14x_opt(prod, false).expect("prod");
        let (ca, _) = compile_grid_rvsdg_to_agx_g14x_opt(cons, false).expect("cons");
        let (fa, _) = compile_grid_rvsdg_to_agx_g14x_opt(&plan.fused, false).expect("fused");
        assert!(fa.peak_live_gprs <= 30);
        assert!(verify_agx_grid_full(&plan.fused, &fa, b"// fused", AGX_GRID_DEFAULT_SEED, true).expect("verify").z3_icf);

        let (grid, alpha, sentinel) = (64usize, 1.5f32, 0xCAFE_BABEu32);
        let mut rng = 0xF05E_1234_u64 ^ (n_elems as u64);
        let mut sample = |s: f32| -> Vec<f32> {
            (0..grid).map(|_| (((splitmix64(&mut rng) & 31) as i32) - 15) as f32 * s).collect()
        };
        let (mut a, b, c) = (sample(0.25), sample(0.5), sample(0.125));
        let cfg = AgxDispatchConfig::threadgroups([1, 1, 1], [grid as u32, 1, 1], 0);
        let run = |bin: &[u8], ps: &[String], bufs: Vec<AgxBuffer>| -> Vec<u32> {
            let mut dev = AgxDevice::new();
            let out_slot = (bufs.len() - 1) as u8;
            for (i, buf) in bufs.into_iter().enumerate() { dev.bind_buffer(i as u8, buf); }
            let u: Vec<u32> = ps.iter().map(|n| {
                if n == "alpha" { alpha.to_bits() } else if n == "len" || n.starts_with("len_buf") { n_elems as u32 } else { 0 }
            }).collect();
            dev.set_uniforms(&u).unwrap();
            dev.dispatch_binarch(bin, cfg).expect("dispatch");
            dev.buffers[&out_slot].to_u32_vec()
        };
        let fill = || AgxBuffer::from_u32(&vec![sentinel; grid]);
        let mid_bits = run(&pa.binarch_bytes, &pa.uniform_params, vec![AgxBuffer::from_f32(&a), AgxBuffer::from_f32(&b), fill()]);
        let seq_out = run(&ca.binarch_bytes, &ca.uniform_params, vec![AgxBuffer::from_u32(&mid_bits), AgxBuffer::from_f32(&c), fill()]);
        let fused_out = run(&fa.binarch_bytes, &fa.uniform_params, vec![AgxBuffer::from_f32(&a), AgxBuffer::from_f32(&b), AgxBuffer::from_f32(&c), fill()]);
        assert_eq!(fused_out, seq_out);
        if guarded && n_elems < grid { assert_eq!(fused_out[n_elems], sentinel); }
        a[0] += 3.0;
        let cf_out = run(&fa.binarch_bytes, &fa.uniform_params, vec![AgxBuffer::from_f32(&a), AgxBuffer::from_f32(&b), AgxBuffer::from_f32(&c), fill()]);
        assert_ne!(fused_out[0], cf_out[0]);
    }

    #[test]
    fn fuses_guarded_and_unguarded_64_lane_bit_exact_with_z3_icf() {
        run_fusion_parity(&make_producer(false, false), &make_consumer(false, false, 0), false, 64);
        run_fusion_parity(&make_producer(true, false), &make_consumer(true, false, 0), true, 37);
        // Equal static_len=Some(64) allows SliceLen(mid) -> SliceLen(out).
        let (mut ps, mut cs) = (make_producer(true, true), make_consumer(true, true, 0));
        ps.bufs[2].static_len = Some(64);
        cs.bufs[2].static_len = Some(64);
        run_fusion_parity(&ps, &cs, true, 37);
    }

    #[test]
    fn soundness_regressions_signed_lt_slicelen_and_root_side_effect() {
        // 1. Signed CmpKind::Lt (I32) with len = -1i32 executes 0 lanes.
        let (mut ps, mut cs) = (make_producer(true, false), make_consumer(true, false, 0));
        for f in [&mut ps, &mut cs] {
            for p in &mut f.params { if matches!(p.name.as_str(), "len" | "gid_x") { p.ty = ElemTy::I32; } }
            for n in &mut f.nodes {
                if let Op::RegionArg { index, .. } = n.op {
                    if matches!(f.params.get(index).map(|p| p.name.as_str()), Some("len" | "gid_x")) { n.ty = ElemTy::I32; }
                } else if let Op::Cmp(ref mut k, _, _) = n.op { *k = CmpKind::Lt; }
            }
        }
        let splan = fuse_adjacent_grid_kernels(&ps, &cs, "mid").expect("signed Lt fuse");
        assert!(splan.fused.nodes.iter().any(|n| matches!(n.op, Op::Cmp(CmpKind::Lt, _, _))));
        let (fa, _) = compile_grid_rvsdg_to_agx_g14x_opt(&splan.fused, false).expect("compile splan");
        let cfg = AgxDispatchConfig::threadgroups([1, 1, 1], [64, 1, 1], 0);
        let mut dev = AgxDevice::new();
        for s in 0..3u8 { dev.bind_buffer(s, AgxBuffer::from_f32(&vec![1.0; 64])); }
        dev.bind_buffer(3, AgxBuffer::from_u32(&vec![0xBEEF_0001; 64]));
        let u: Vec<u32> = fa.uniform_params.iter().map(|n| if n == "len" { (-1i32) as u32 } else { 1.0f32.to_bits() }).collect();
        dev.set_uniforms(&u).unwrap();
        dev.dispatch_binarch(&fa.binarch_bytes, cfg).expect("dispatch -1i32");
        assert!(dev.buffers[&3].to_u32_vec().iter().all(|&v| v == 0xBEEF_0001));
        // Signed Lt vs unsigned Ult mismatch must fail closed.
        assert!(fuse_adjacent_grid_kernels(&ps, &make_consumer(true, false, 0), "mid").is_err());

        // 2. Dynamic SliceLen(mid) -> SliceLen(out) with static_len=None must fail closed.
        assert!(fuse_adjacent_grid_kernels(&make_producer(true, true), &make_consumer(true, true, 0), "mid").is_err());

        // 3. Extra root Store outside guard Gamma must fail closed.
        let mut pr = make_producer(true, false);
        let em = pr.nodes.iter().find(|n| matches!(n.op, Op::MemInit)).unwrap().id;
        let gid = pr.regions[0].arguments[5];
        let z = pr.push_node(0, ElemTy::F32, Op::ConstF32(0));
        let _ = pr.push_node(0, ElemTy::MemToken, Op::Store { mem: em, buf: 2, idx: gid, val: z });
        assert!(fuse_adjacent_grid_kernels(&pr, &make_consumer(true, false, 0), "mid").is_err());
    }

    #[test]
    fn rejects_stencil_barrier_atomic_shuffle_double_store_and_missing() {
        let (prod, cons) = (make_producer(false, false), make_consumer(false, false, 0));
        assert!(fuse_adjacent_grid_kernels(&prod, &make_consumer(false, false, 1), "mid").is_err());

        for tag in [GPU_TAG_TG_BARRIER, GPU_TAG_ATOMIC_ADD_U32, GPU_TAG_SIMD_SHUFFLE_XOR] {
            let mut pb = make_producer(false, false);
            let m0 = pb.nodes.iter().find(|n| matches!(n.op, Op::MemInit)).unwrap().id;
            let eff = pb.push_node(0, ElemTy::MemToken, Op::HostEffect { mem: m0, op_tag: tag, args: vec![] });
            pb.set_results(0, vec![eff]);
            assert!(fuse_adjacent_grid_kernels(&pb, &cons, "mid").is_err());
        }

        let (mut p_shift, mut p_dbl) = (make_producer(false, false), make_producer(false, false));
        let gid_arg = p_shift.regions[0].arguments[4];
        let one = p_shift.push_node(0, ElemTy::U32, Op::ConstInt(1));
        let shifted = p_shift.push_node(0, ElemTy::U32, Op::Add(gid_arg, one));
        let prev_st = p_shift.regions[0].results[0];
        if let Op::Store { ref mut idx, .. } = p_shift.nodes[prev_st].op { *idx = shifted; }
        assert!(fuse_adjacent_grid_kernels(&p_shift, &cons, "mid").is_err());

        let (prev, g2) = (p_dbl.regions[0].results[0], p_dbl.regions[0].arguments[4]);
        let z = p_dbl.push_node(0, ElemTy::F32, Op::ConstF32(0));
        let st2 = p_dbl.push_node(0, ElemTy::MemToken, Op::Store { mem: prev, buf: 2, idx: g2, val: z });
        p_dbl.set_results(0, vec![st2]);
        assert!(fuse_adjacent_grid_kernels(&p_dbl, &cons, "mid").is_err());
        assert!(fuse_adjacent_grid_kernels(&prod, &cons, "none").is_err());
        assert!(fuse_adjacent_grid_kernels(&make_producer(true, false), &cons, "mid").is_err());
    }
}
