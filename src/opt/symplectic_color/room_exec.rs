#![forbid(unsafe_code)]

//! Executable narrow-waist RVSDG rewrites for the symplectic color room.
//! Preserves `Function::nodes` indices via in-place tombstoning.

use crate::ir::host_effect::{
    is_gpu_intrinsic_tag, GPU_TAG_TG_ATOMIC_ADD_F32, GPU_TAG_TG_ATOMIC_ADD_U32,
    GPU_TAG_TG_ATOMIC_MAX_U32, GPU_TAG_TG_ATOMIC_MIN_U32, GPU_TAG_TG_BARRIER,
    GPU_TAG_TG_LOAD_F32, GPU_TAG_TG_LOAD_U32, GPU_TAG_TG_STORE_F32, GPU_TAG_TG_STORE_U32,
};
use crate::ir::lattice::{CmpKind, NodeId, RegionId};
use crate::ir::rvsdg::{ElemTy, Function, Node, Op, RegionKind};

/// Executable RVSDG rewrite move kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExecMoveKind {
    BranchlessSelect,
    TreeReduce,
    BarrierPrune,
}

/// Counts of executed RVSDG rewrites.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoomExecStats {
    pub gammas_flattened: usize,
    pub trees_balanced: usize,
    pub barriers_pruned: usize,
}

impl RoomExecStats {
    /// Total rewrites across all moves.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.gammas_flattened + self.trees_balanced + self.barriers_pruned
    }
}

/// Executes one RVSDG rewrite move on `func`.
pub fn apply_exec_move(func: &mut Function, kind: ExecMoveKind, allow_fp_reassoc: bool) -> usize {
    match kind {
        ExecMoveKind::BranchlessSelect => apply_branchless_select(func),
        ExecMoveKind::TreeReduce => apply_tree_reduce(func, allow_fp_reassoc),
        ExecMoveKind::BarrierPrune => apply_barrier_prune(func),
    }
}

/// Executes a sequence of RVSDG rewrite moves on `func`.
pub fn apply_exec_moves(
    func: &mut Function,
    moves: &[ExecMoveKind],
    allow_fp_reassoc: bool,
) -> RoomExecStats {
    let mut s = RoomExecStats::default();
    for &k in moves {
        let c = apply_exec_move(func, k, allow_fp_reassoc);
        match k {
            ExecMoveKind::BranchlessSelect => s.gammas_flattened += c,
            ExecMoveKind::TreeReduce => s.trees_balanced += c,
            ExecMoveKind::BarrierPrune => s.barriers_pruned += c,
        }
    }
    s
}

fn is_pin(p: &[bool], id: NodeId) -> bool { p.get(id).copied().unwrap_or(false) }

fn tombstone(func: &mut Function, nid: NodeId) {
    if let Some(n) = func.nodes.get_mut(nid) {
        n.op = Op::ConstInt(0);
        n.checked_overflow = false;
        n.domain_hint = None;
    }
}

fn alloc_detached(func: &mut Function, region: RegionId, ty: ElemTy, op: Op) -> NodeId {
    let id = func.nodes.len();
    func.nodes.push(Node { id, region, ty, op, checked_overflow: false, domain_hint: None });
    id
}

fn reachable_postorder(func: &Function, root: RegionId) -> Vec<RegionId> {
    let n = func.regions.len();
    let (mut seen, mut out, mut stack) = (vec![false; n], Vec::with_capacity(n), Vec::new());
    if root < n { stack.push((root, false)); }
    while let Some((rid, exp)) = stack.pop() {
        if rid >= n { continue; }
        if exp { out.push(rid); continue; }
        if seen[rid] { continue; }
        seen[rid] = true;
        stack.push((rid, true));
        for &nid in &func.regions[rid].nodes {
            match func.nodes.get(nid).map(|x| &x.op) {
                Some(Op::Gamma { branches, .. }) => {
                    for &br in branches { if br < n && !seen[br] { stack.push((br, false)); } }
                }
                Some(Op::Theta { body, .. }) if *body < n && !seen[*body] => stack.push((*body, false)),
                _ => {}
            }
        }
    }
    out
}

fn pins_and_uses(func: &Function, reach: &[RegionId]) -> (Vec<bool>, Vec<usize>) {
    let n = func.nodes.len();
    let (mut pin, mut uses, mut ops) = (vec![false; n], vec![0usize; n], Vec::with_capacity(4));
    for &rid in reach {
        let Some(reg) = func.regions.get(rid) else { continue };
        for (&k, &v) in &reg.proof_guards {
            if k < n { pin[k] = true; }
            if v < n { pin[v] = true; }
        }
        for &nid in &reg.nodes {
            if let Some(node) = func.nodes.get(nid) {
                ops.clear();
                node.op.operands(&mut ops);
                for &s in &ops { if s < n { uses[s] = uses[s].saturating_add(1); } }
            }
        }
        for &r in &reg.results { if r < n { uses[r] = uses[r].saturating_add(1); } }
    }
    (pin, uses)
}

fn remap_id(slot: &mut NodeId, m: &[NodeId]) {
    let (mut id, lim, mut steps) = (*slot, m.len(), 0usize);
    while let Some(&next) = m.get(id) {
        if next == id || steps >= lim { break; }
        id = next;
        steps += 1;
    }
    *slot = id;
}

fn remap_op(op: &mut Op, m: &[NodeId]) {
    match op {
        Op::RegionArg { .. } | Op::ConstInt(_) | Op::ConstF32(_) | Op::ConstF64(_)
        | Op::MemInit | Op::BufPtr(_) | Op::SliceLen(_) => {}
        Op::Gamma { pred, inputs, .. } => { remap_id(pred, m); inputs.iter_mut().for_each(|x| remap_id(x, m)); }
        Op::Theta { inputs, .. } => inputs.iter_mut().for_each(|x| remap_id(x, m)),
        Op::HostEffect { mem, args, .. } => { remap_id(mem, m); args.iter_mut().for_each(|x| remap_id(x, m)); }
        Op::Project { owner: a, .. } | Op::Free { mem: a, .. } | Op::CheckGen { mem: a, .. }
        | Op::BitNot(a) | Op::Neg(a) | Op::Popcnt(a) | Op::Tzcnt(a) | Op::Lzcnt(a)
        | Op::Cast { val: a, .. } | Op::Abs(a) | Op::FSqrt(a) | Op::Broadcast { val: a, .. }
        | Op::BarrettDiv { val: a, .. } | Op::MersenneRem { val: a, .. } => remap_id(a, m),
        Op::Alloc { mem: a, len: b, .. } | Op::Init { mem: a, idx: b, .. }
        | Op::Load { mem: a, idx: b, .. } | Op::BoundsCheck { idx: a, len: b }
        | Op::SafetyAssert { mem: a, cond: b, .. } | Op::Add(a, b) | Op::Sub(a, b)
        | Op::Mul(a, b) | Op::Div(a, b) | Op::Rem(a, b) | Op::Shl(a, b) | Op::Shr(a, b)
        | Op::Ushr(a, b) | Op::BitAnd(a, b) | Op::BitOr(a, b) | Op::BitXor(a, b)
        | Op::Cmp(_, a, b) | Op::Min(a, b) | Op::Max(a, b)
        | Op::Shuffle { lhs: a, rhs: b, .. } | Op::NarrowPack { lhs: a, rhs: b, .. } => {
            remap_id(a, m); remap_id(b, m);
        }
        Op::Store { mem: a, idx: b, val: c, .. } | Op::Select { cond: a, t_val: b, f_val: c }
        | Op::Fma(a, b, c) => { remap_id(a, m); remap_id(b, m); remap_id(c, m); }
    }
}

fn apply_remap(func: &mut Function, m: &[NodeId]) {
    func.nodes.iter_mut().for_each(|n| remap_op(&mut n.op, m));
    func.regions.iter_mut().for_each(|r| r.results.iter_mut().for_each(|x| remap_id(x, m)));
}

// Move 1: BranchlessSelect

fn is_spec_safe(func: &Function, node: &Node) -> bool {
    if node.checked_overflow || !node.op.is_pure() { return false; }
    match &node.op {
        Op::Cast { val, to, .. } => {
            *to != ElemTy::Ptr && func.nodes.get(*val).is_some_and(|n| n.ty != ElemTy::Ptr)
        }
        Op::Shl(_, sh) | Op::Shr(_, sh) | Op::Ushr(_, sh) => {
            let w = i64::from(node.ty.bits().max(1));
            matches!(func.nodes.get(*sh).map(|n| &n.op), Some(Op::ConstInt(s)) if *s >= 0 && *s < w)
        }
        Op::RegionArg { .. } | Op::Gamma { .. } | Op::Theta { .. } | Op::Alloc { .. }
        | Op::Free { .. } | Op::Init { .. } | Op::Load { .. } | Op::Store { .. }
        | Op::BoundsCheck { .. } | Op::SafetyAssert { .. } | Op::HostEffect { .. }
        | Op::CheckGen { .. } | Op::Div(..) | Op::Rem(..) => false,
        _ => true,
    }
}

fn live_in_branch(func: &Function, br: RegionId) -> Vec<bool> {
    let n = func.nodes.len();
    let (mut live, mut in_br, mut work) = (vec![false; n], vec![false; n], Vec::new());
    let Some(reg) = func.regions.get(br) else { return live };
    for &nid in &reg.nodes { if nid < n { in_br[nid] = true; } }
    for &res in &reg.results {
        if res < n && in_br[res] && !live[res] { live[res] = true; work.push(res); }
    }
    let mut ops = Vec::with_capacity(4);
    while let Some(nid) = work.pop() {
        if let Some(node) = func.nodes.get(nid) {
            ops.clear();
            node.op.operands(&mut ops);
            for &s in &ops {
                if s < n && in_br[s] && !live[s] { live[s] = true; work.push(s); }
            }
        }
    }
    live
}

fn resolve_arg(id: NodeId, args: &[NodeId], inputs: &[NodeId]) -> NodeId {
    args.iter().position(|&a| a == id).and_then(|i| inputs.get(i).copied()).unwrap_or(id)
}

fn try_flatten_gamma(func: &mut Function, parent: RegionId, gid: NodeId, pinned: &[bool]) -> bool {
    if gid >= func.nodes.len() || is_pin(pinned, gid) { return false; }
    let Op::Gamma { pred, ref inputs, ref branches, ref output_tys } = func.nodes[gid].op else {
        return false;
    };
    if branches.len() != 2 || output_tys.is_empty() { return false; }
    let (br0, br1, inputs, out_tys) = (branches[0], branches[1], inputs.clone(), output_tys.clone());
    if br0 == br1 || br0 >= func.regions.len() || br1 >= func.regions.len() { return false; }
    let Some(pred_ty) = func.nodes.get(pred).map(|n| n.ty).filter(|t| t.is_int()) else { return false };
    let (a0, a1) = (func.regions[br0].arguments.clone(), func.regions[br1].arguments.clone());
    let (n0, n1) = (func.regions[br0].nodes.clone(), func.regions[br1].nodes.clone());
    let (r0, r1) = (func.regions[br0].results.clone(), func.regions[br1].results.clone());
    if a0.len() != inputs.len() || a1.len() != inputs.len() || r0.len() != out_tys.len() || r1.len() != out_tys.len() {
        return false;
    }
    if !func.regions[br0].proof_guards.is_empty()
        || !func.regions[br1].proof_guards.is_empty()
        || n0.len() + n1.len() > 32
    {
        return false;
    }
    if func.nodes.iter().any(|n| matches!(n.op, Op::Project { owner, .. } if owner == gid) && is_pin(pinned, n.id)) {
        return false;
    }
    for &nid in n0.iter().chain(n1.iter()) {
        if is_pin(pinned, nid) || !func.nodes.get(nid).is_some_and(|n| is_spec_safe(func, n)) { return false; }
    }
    let mut resolved = Vec::with_capacity(out_tys.len());
    for (i, &oty) in out_tys.iter().enumerate() {
        let (fv, tv) = (resolve_arg(r0[i], &a0, &inputs), resolve_arg(r1[i], &a1, &inputs));
        if (oty.is_mem_token() || oty.is_ptr()) && fv != tv { return false; }
        resolved.push((oty, fv, tv));
    }

    let (live0, live1) = (live_in_branch(func, br0), live_in_branch(func, br1));
    let mut amap: Vec<NodeId> = (0..func.nodes.len()).collect();
    for args in [&a0, &a1] {
        for (i, &aid) in args.iter().enumerate() { if aid < amap.len() { amap[aid] = inputs[i]; } }
    }
    let mut spliced = Vec::with_capacity(n0.len() + n1.len() + out_tys.len() + 2);
    for (b_nodes, live) in [(&n0, &live0), (&n1, &live1)] {
        for &nid in b_nodes {
            if is_pin(live, nid) {
                remap_op(&mut func.nodes[nid].op, &amap);
                func.nodes[nid].region = parent;
                spliced.push(nid);
            } else {
                tombstone(func, nid);
            }
        }
    }
    for br in [br0, br1] {
        func.regions[br].nodes.clear();
        func.regions[br].results.clear();
        func.regions[br].proof_guards.clear();
    }
    let cond = if pred_ty == ElemTy::Bool {
        pred
    } else {
        let z = alloc_detached(func, parent, pred_ty, Op::ConstInt(0));
        let c = alloc_detached(func, parent, ElemTy::Bool, Op::Cmp(CmpKind::Ne, pred, z));
        spliced.push(z);
        spliced.push(c);
        c
    };
    let mut outs = Vec::with_capacity(resolved.len());
    for (oty, fv, tv) in resolved {
        let out = if oty.is_mem_token() || oty.is_ptr() || fv == tv {
            fv
        } else {
            let s = alloc_detached(func, parent, oty, Op::Select { cond, t_val: tv, f_val: fv });
            spliced.push(s);
            s
        };
        outs.push(out);
    }
    let mut new_nodes = Vec::with_capacity(func.regions[parent].nodes.len() + spliced.len());
    for &nid in &func.regions[parent].nodes {
        if nid == gid { new_nodes.extend_from_slice(&spliced); } else { new_nodes.push(nid); }
    }
    func.regions[parent].nodes = new_nodes;
    tombstone(func, gid);

    let total = func.nodes.len();
    let (mut pmap, mut dead, mut pids) = ((0..total).collect::<Vec<_>>(), vec![false; total], Vec::new());
    for n in &func.nodes {
        if let Op::Project { owner, index } = n.op {
            if owner == gid && index < outs.len() {
                pmap[n.id] = outs[index];
                dead[n.id] = true;
                pids.push(n.id);
            }
        }
    }
    if !pids.is_empty() {
        apply_remap(func, &pmap);
        for reg in &mut func.regions { reg.nodes.retain(|&id| id >= total || !dead[id]); }
        for pid in pids { tombstone(func, pid); }
    }
    true
}

fn apply_branchless_select(func: &mut Function) -> usize {
    let mut count = 0usize;
    for _ in 0..func.nodes.len().max(1) {
        let reach = reachable_postorder(func, func.root_region);
        let (pinned, _) = pins_and_uses(func, &reach);
        let mut did = false;
        'outer: for rid in reach {
            let gs: Vec<NodeId> = func.regions[rid].nodes.iter().copied()
                .filter(|&id| func.nodes.get(id).is_some_and(|n| matches!(n.op, Op::Gamma { .. })))
                .collect();
            for gid in gs {
                if try_flatten_gamma(func, rid, gid, &pinned) { count += 1; did = true; break 'outer; }
            }
        }
        if !did { break; }
    }
    count
}

// Move 2: TreeReduce

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssocOp { Add, Mul, BitAnd, BitOr, BitXor, Min, Max }

impl AssocOp {
    fn classify(op: &Op, ty: ElemTy, allow_fp: bool) -> Option<(Self, NodeId, NodeId)> {
        let is_int = ty.is_int() && ty != ElemTy::Bool;
        let is_fp = ty.is_float();
        let (k, a, b) = match *op {
            Op::Add(a, b) => (Self::Add, a, b),
            Op::Mul(a, b) => (Self::Mul, a, b),
            Op::BitAnd(a, b) => (Self::BitAnd, a, b),
            Op::BitOr(a, b) => (Self::BitOr, a, b),
            Op::BitXor(a, b) => (Self::BitXor, a, b),
            Op::Min(a, b) => (Self::Min, a, b),
            Op::Max(a, b) => (Self::Max, a, b),
            _ => return None,
        };
        let ok = match k {
            Self::Add | Self::Mul | Self::Min | Self::Max => is_int || (is_fp && allow_fp),
            Self::BitAnd | Self::BitOr | Self::BitXor => is_int,
        };
        if ok { Some((k, a, b)) } else { None }
    }

    fn into_op(self, a: NodeId, b: NodeId) -> Op {
        match self {
            Self::Add => Op::Add(a, b),
            Self::Mul => Op::Mul(a, b),
            Self::BitAnd => Op::BitAnd(a, b),
            Self::BitOr => Op::BitOr(a, b),
            Self::BitXor => Op::BitXor(a, b),
            Self::Min => Op::Min(a, b),
            Self::Max => Op::Max(a, b),
        }
    }
}

struct ChainCtx<'a> {
    func: &'a Function,
    reg: RegionId,
    ty: ElemTy,
    kind: AssocOp,
    allow_fp: bool,
    uses: &'a [usize],
    pinned: &'a [bool],
    seen: &'a mut [bool],
    leaves: Vec<NodeId>,
    interior: Vec<NodeId>,
}

fn collect_chain(ctx: &mut ChainCtx<'_>, nid: NodeId, root: bool) -> u32 {
    let Some(n) = ctx.func.nodes.get(nid).filter(|_| !ctx.seen[nid]) else {
        ctx.leaves.push(nid); return 0;
    };
    let ok = root || (n.region == ctx.reg && n.ty == ctx.ty && !n.checked_overflow
        && !is_pin(ctx.pinned, nid) && ctx.uses.get(nid).copied().unwrap_or(0) == 1);
    let Some((k, a, b)) = ok.then(|| AssocOp::classify(&n.op, n.ty, ctx.allow_fp)).flatten() else {
        ctx.leaves.push(nid); return 0;
    };
    if k != ctx.kind { ctx.leaves.push(nid); return 0; }
    ctx.seen[nid] = true;
    if !root { ctx.interior.push(nid); }
    collect_chain(ctx, a, false).max(collect_chain(ctx, b, false)).saturating_add(1)
}

fn balanced_metrics(ds: &[u32]) -> (u32, u32) {
    if ds.len() <= 1 { return (0, ds.first().copied().unwrap_or(0)); }
    let mid = ds.len() >> 1;
    let (hl, dl) = balanced_metrics(&ds[..mid]);
    let (hr, dr) = balanced_metrics(&ds[mid..]);
    (hl.max(hr).saturating_add(1), dl.max(dr).saturating_add(1))
}

fn orig_wdepth(f: &Function, nid: NodeId, is_int: &[bool], ld: &[u32]) -> u32 {
    if nid >= f.nodes.len() || !is_int[nid] { return ld.get(nid).copied().unwrap_or(0); }
    let mut ops = Vec::with_capacity(2);
    f.nodes[nid].op.operands(&mut ops);
    ops.iter().map(|&s| orig_wdepth(f, s, is_int, ld)).max().unwrap_or(0).saturating_add(1)
}

fn region_depths(func: &Function, rid: RegionId) -> Vec<u32> {
    let n = func.nodes.len();
    let (mut d, mut ops) = (vec![0u32; n], Vec::with_capacity(4));
    let Some(reg) = func.regions.get(rid) else { return d };
    for &nid in &reg.nodes {
        if let Some(node) = func.nodes.get(nid) {
            ops.clear();
            node.op.operands(&mut ops);
            let mp = ops.iter().filter_map(|&s| d.get(s).copied()).max().unwrap_or(0);
            let zero = matches!(node.op, Op::ConstInt(_) | Op::ConstF32(_) | Op::ConstF64(_) | Op::RegionArg { .. });
            d[nid] = if zero { 0 } else { mp.saturating_add(1) };
        }
    }
    d
}

fn build_balanced(
    leaves: &[NodeId], pool: &mut Vec<NodeId>, root: NodeId, top: bool,
    kind: AssocOp, out: &mut Vec<(NodeId, Op)>,
) -> NodeId {
    if leaves.len() == 1 { return leaves[0]; }
    let mid = leaves.len() >> 1;
    let lhs = build_balanced(&leaves[..mid], pool, root, false, kind, out);
    let rhs = build_balanced(&leaves[mid..], pool, root, false, kind, out);
    let slot = if top { root } else { pool.pop().unwrap_or(root) };
    out.push((slot, kind.into_op(lhs, rhs)));
    slot
}

fn apply_tree_reduce(func: &mut Function, allow_fp: bool) -> usize {
    let reach = reachable_postorder(func, func.root_region);
    let (pinned, uses) = pins_and_uses(func, &reach);
    let mut count = 0usize;
    for rid in reach {
        let (nn, depths) = (func.nodes.len(), region_depths(func, rid));
        let (reg_nodes, mut consumed) = (func.regions[rid].nodes.clone(), vec![false; nn]);
        for &root in reg_nodes.iter().rev() {
            if root >= nn || consumed[root] || is_pin(&pinned, root) { continue; }
            let n = &func.nodes[root];
            if n.checked_overflow { continue; }
            let (ty, Some((kind, _, _))) = (n.ty, AssocOp::classify(&n.op, n.ty, allow_fp)) else { continue };
            let mut seen = vec![false; nn];
            let (cur_h, leaves, interior) = {
                let mut ctx = ChainCtx {
                    func, reg: rid, ty, kind, allow_fp, uses: &uses, pinned: &pinned,
                    seen: &mut seen, leaves: Vec::new(), interior: Vec::new(),
                };
                let h = collect_chain(&mut ctx, root, true);
                (h, ctx.leaves, ctx.interior)
            };
            if leaves.len() < 4 || interior.len() + 2 != leaves.len() { continue; }
            let lds: Vec<u32> = leaves.iter().map(|&l| depths.get(l).copied().unwrap_or(0)).collect();
            let (opt_h, opt_w) = balanced_metrics(&lds);
            if opt_h >= cur_h { continue; }
            let mut is_int = vec![false; nn];
            is_int[root] = true;
            interior.iter().for_each(|&i| is_int[i] = true);
            if opt_w > orig_wdepth(func, root, &is_int, &depths) { continue; }
            let (mut pool, mut emitted) = (interior.clone(), Vec::with_capacity(interior.len() + 1));
            let _ = build_balanced(&leaves, &mut pool, root, true, kind, &mut emitted);
            for (slot, op) in &emitted {
                func.nodes[*slot].op = op.clone();
                if *slot != root || allow_fp {
                    func.nodes[*slot].domain_hint = None;
                }
                consumed[*slot] = true;
            }
            let mut moved = vec![false; nn];
            interior.iter().for_each(|&i| moved[i] = true);
            let mut next = Vec::with_capacity(func.regions[rid].nodes.len());
            for &nid in &func.regions[rid].nodes {
                if nid < nn && moved[nid] { continue; }
                if nid == root { emitted.iter().for_each(|&(s, _)| next.push(s)); } else { next.push(nid); }
            }
            func.regions[rid].nodes = next;
            count += 1;
        }
    }
    count
}

// Move 3: BarrierPrune

const fn is_tg_write_or_opaque(tag: u16) -> bool {
    matches!(
        tag,
        GPU_TAG_TG_STORE_U32 | GPU_TAG_TG_STORE_F32 | GPU_TAG_TG_ATOMIC_ADD_U32
            | GPU_TAG_TG_ATOMIC_MAX_U32 | GPU_TAG_TG_ATOMIC_MIN_U32 | GPU_TAG_TG_ATOMIC_ADD_F32
    ) || !is_gpu_intrinsic_tag(tag)
}

const fn is_tg_rw_or_opaque(tag: u16) -> bool {
    matches!(tag, GPU_TAG_TG_LOAD_U32 | GPU_TAG_TG_LOAD_F32) || is_tg_write_or_opaque(tag)
}

fn func_has_tg_write_or_opaque(func: &Function, reach: &[RegionId]) -> bool {
    reach.iter().any(|&rid| {
        func.regions[rid].nodes.iter().any(|&nid| {
            matches!(func.nodes.get(nid).map(|n| &n.op), Some(Op::HostEffect { op_tag, .. }) if is_tg_write_or_opaque(*op_tag))
        })
    })
}

fn is_uniform_region(func: &Function, rid: RegionId) -> bool {
    let (mut cur, lim, mut steps) = (Some(rid), func.regions.len(), 0usize);
    while let Some(r) = cur {
        if steps >= lim { return false; }
        steps += 1;
        let Some(reg) = func.regions.get(r) else { return false };
        if matches!(reg.kind, RegionKind::GammaBranch { .. }) { return false; }
        cur = reg.parent;
    }
    true
}

fn subtree_touches_tg(func: &Function, root: RegionId) -> bool {
    let (n, mut seen, mut stack) = (func.regions.len(), vec![false; func.regions.len()], vec![root]);
    while let Some(rid) = stack.pop() {
        if rid >= n || seen[rid] { continue; }
        seen[rid] = true;
        for &nid in &func.regions[rid].nodes {
            match func.nodes.get(nid).map(|x| &x.op) {
                Some(Op::HostEffect { op_tag, .. }) if is_tg_rw_or_opaque(*op_tag) || *op_tag == GPU_TAG_TG_BARRIER => return true,
                Some(Op::Gamma { branches, .. }) => stack.extend_from_slice(branches),
                Some(Op::Theta { body, .. }) => stack.push(*body),
                _ => {}
            }
        }
    }
    false
}

fn apply_barrier_prune(func: &mut Function) -> usize {
    let reach = reachable_postorder(func, func.root_region);
    let (pinned, _) = pins_and_uses(func, &reach);
    let fn_dirty = func_has_tg_write_or_opaque(func, &reach);
    let nn = func.nodes.len();
    let (mut remap, mut pruned, mut dead) = ((0..nn).collect::<Vec<_>>(), Vec::new(), vec![false; nn]);
    for rid in reach {
        if !is_uniform_region(func, rid) { continue; }
        let reg_nodes = func.regions[rid].nodes.clone();
        let mut seen_clean_bar = false;
        for nid in reg_nodes {
            let Some(node) = func.nodes.get(nid) else { continue };
            match &node.op {
                Op::HostEffect { mem, op_tag, args } => {
                    if *op_tag == GPU_TAG_TG_BARRIER {
                        let ok = args.is_empty()
                            && func.nodes.get(*mem).is_some_and(|m| m.ty == ElemTy::MemToken);
                        if (!fn_dirty || seen_clean_bar) && ok && !is_pin(&pinned, nid) {
                            remap[nid] = *mem;
                            dead[nid] = true;
                            pruned.push(nid);
                        } else if ok {
                            seen_clean_bar = true;
                        } else {
                            seen_clean_bar = false;
                        }
                    } else if is_tg_rw_or_opaque(*op_tag) {
                        seen_clean_bar = false;
                    }
                }
                Op::Gamma { branches, .. } if branches.iter().any(|&br| subtree_touches_tg(func, br)) => {
                    seen_clean_bar = false;
                }
                Op::Theta { body, .. } if subtree_touches_tg(func, *body) => {
                    seen_clean_bar = false;
                }
                _ => {}
            }
        }
    }
    if pruned.is_empty() { return 0; }
    apply_remap(func, &remap);
    for reg in &mut func.regions { reg.nodes.retain(|&id| id >= nn || !dead[id]); }
    for &pid in &pruned { tombstone(func, pid); }
    pruned.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::host_effect::{GPU_TAG_TG_LOAD_U32 as TG_LD, MIR_DROP};
    use crate::ir::lattice::ValueDomain;
    use crate::ir::rvsdg::{BufAccess, BufDecl};
    use crate::opt::symplectic_color::color_type::{color_type_function, ColorAxis as Ax};
    use crate::opt::symplectic_color::isa_words::IsaId as Isa;
    use ElemTy::{Bool, F32, F64, I64, MemToken, U32};
    use ExecMoveKind::{BarrierPrune as BP, BranchlessSelect as BS, TreeReduce as TR};
    const BAR: u16 = GPU_TAG_TG_BARRIER;
    const ST: u16 = GPU_TAG_TG_STORE_U32;
    const AT: u16 = GPU_TAG_TG_ATOMIC_ADD_U32;

    fn sm64(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (*s ^ (*s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn parity(a: &Function, b: &Function, n: usize, m0: u64, seed: u64) {
        let mut rng = seed;
        for _ in 0..64 {
            let args: Vec<i64> = (0..n).map(|i| {
                let v = sm64(&mut rng);
                if i == 0 && m0 != 0 { (v & m0) as i64 } else { v as i64 }
            }).collect();
            assert_eq!(a.eval(&args, &mut vec![]), b.eval(&args, &mut vec![]));
        }
    }

    fn he(f: &mut Function, r: RegionId, mem: NodeId, op_tag: u16, args: Vec<NodeId>) -> NodeId {
        f.push_node(r, MemToken, Op::HostEffect { mem, op_tag, args })
    }

    fn cax(f: &Function, isa: Isa, ax: Ax) -> u64 {
        color_type_function(f, isa).total_color.get(ax)
    }

    fn run_ok(f: &mut Function, k: ExecMoveKind, fp: bool, exp: usize) {
        assert_eq!(apply_exec_move(f, k, fp), exp);
        assert!(f.validate().is_ok());
    }

    fn mk_gamma(nb: bool, mo: bool) -> Function {
        let (mut f, t) = (Function::new("g"), ValueDomain::top());
        let c = f.add_param("c", if nb { U32 } else { Bool }, t);
        let (x, y) = (f.add_param("x", I64, t), f.add_param("y", I64, t));
        f.return_tys = vec![I64];
        let mem = f.push_node(0, MemToken, Op::MemInit);
        let r0 = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
        let r1 = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
        let (m0, x0, y0) = (f.add_region_arg(r0, MemToken, None), f.add_region_arg(r0, I64, None), f.add_region_arg(r0, I64, None));
        let (m1, x1, y1) = (f.add_region_arg(r1, MemToken, None), f.add_region_arg(r1, I64, None), f.add_region_arg(r1, I64, None));
        let (a0, s1) = (f.push_node(r0, I64, Op::Add(x0, y0)), f.push_node(r1, I64, Op::Sub(x1, y1)));
        let (ot, vi) = if mo { f.set_results(r0, vec![m0, a0]); f.set_results(r1, vec![m1, s1]); (vec![MemToken, I64], 1) }
        else { f.set_results(r0, vec![a0]); f.set_results(r1, vec![s1]); (vec![I64], 0) };
        let g = f.push_node(0, I64, Op::Gamma { pred: c, inputs: vec![mem, x, y], branches: vec![r0, r1], output_tys: ot });
        let p = f.push_node(0, I64, Op::Project { owner: g, index: vi });
        f.set_results(0, vec![p]);
        f
    }

    fn mk_chain(ty: ElemTy, kind: AssocOp, k: usize, chk: bool) -> Function {
        let mut f = Function::new("c");
        let ps: Vec<NodeId> = (0..k).map(|i| f.add_param(format!("x{i}"), ty, ValueDomain::top())).collect();
        f.return_tys = vec![ty];
        let mut acc = ps[0];
        for &p in &ps[1..] { acc = f.push_node_checked(0, ty, kind.into_op(acc, p), chk); }
        f.set_results(0, vec![acc]);
        f
    }

    fn mk_bar(tags: &[u16]) -> Function {
        let (mut f, t) = (Function::new("b"), ValueDomain::top());
        let (i, v) = (f.add_param("i", U32, t), f.add_param("v", U32, t));
        f.return_tys = vec![U32];
        let (m, mut ret) = (f.push_node(0, MemToken, Op::MemInit), v);
        let mut mem = m;
        for &tag in tags {
            if tag == TG_LD { ret = f.push_node(0, U32, Op::HostEffect { mem, op_tag: tag, args: vec![i] }); }
            else { mem = he(&mut f, 0, mem, tag, if tag == ST || tag == AT { vec![i, v] } else { vec![] }); }
        }
        f.set_results(0, vec![ret]);
        f
    }

    #[test]
    fn branchless_select_parity_color_and_knockouts() {
        for &(nb, mo) in &[(false, false), (true, false), (false, true)] {
            let orig = mk_gamma(nb, mo);
            let mut opt = orig.clone();
            let bef = cax(&orig, Isa::AppleAgxG14x, Ax::Divergence);
            run_ok(&mut opt, BS, false, 1);
            assert!(!opt.nodes.iter().any(|n| matches!(n.op, Op::Gamma { .. })));
            let aft = cax(&opt, Isa::AppleAgxG14x, Ax::Divergence);
            assert_ne!(bef, aft);
            assert!(aft < bef);
            parity(&orig, &opt, 3, if nb { 3 } else { 1 }, 0x5eed_1234);
            run_ok(&mut opt, BS, false, 0);
        }
        let mut f = mk_gamma(false, false);
        f.add_buf(BufDecl {
            id: 0, name: "b".into(), access: BufAccess::MutNoAlias, elem_ty: I64,
            lanes: 1, static_len: Some(4), domain: ValueDomain::top(), pre_init: true, alias_group: 0,
        });
        let (m0, x0, y0) = (f.regions[1].arguments[0], f.regions[1].arguments[1], f.regions[1].arguments[2]);
        f.push_node(1, MemToken, Op::Store { mem: m0, buf: 0, idx: x0, val: y0 });
        assert_eq!(apply_exec_move(&mut f, BS, false), 0);
        for op in [Op::Div(x0, y0), Op::Shl(x0, y0)] {
            let mut fd = mk_gamma(false, false);
            let nid = fd.push_node(1, I64, op);
            fd.set_results(1, vec![nid]);
            assert_eq!(apply_exec_move(&mut fd, BS, false), 0);
        }
        let mut fh = mk_gamma(false, false);
        let mh = fh.regions[2].arguments[0];
        he(&mut fh, 2, mh, BAR, vec![]);
        assert_eq!(apply_exec_move(&mut fh, BS, false), 0);
        let mut fc = mk_gamma(false, false);
        fc.nodes[fc.regions[1].nodes[0]].checked_overflow = true;
        assert_eq!(apply_exec_move(&mut fc, BS, false), 0);
        let mut fm = mk_gamma(false, true);
        let (mm, rv) = (fm.regions[2].arguments[0], fm.regions[2].results[1]);
        let (zi, ov) = (fm.push_node(2, U32, Op::ConstInt(0)), fm.push_node(2, U32, Op::ConstInt(1)));
        let mn = he(&mut fm, 2, mm, ST, vec![zi, ov]);
        fm.set_results(2, vec![mn, rv]);
        assert_eq!(apply_exec_move(&mut fm, BS, false), 0);
        let mut fp = mk_gamma(false, false);
        let gid = fp.regions[0].nodes[1];
        fp.regions[0].proof_guards.insert(gid, 0);
        assert_eq!(apply_exec_move(&mut fp, BS, false), 0);
        let mut fpg = mk_gamma(false, false);
        let pg0 = fpg.regions[1].nodes[0];
        fpg.regions[1].proof_guards.insert(pg0, 0);
        assert_eq!(apply_exec_move(&mut fpg, BS, false), 0);
        let mut fbig = mk_gamma(false, false);
        let (bx0, by0) = (fbig.regions[1].arguments[1], fbig.regions[1].arguments[2]);
        for _ in 0..32 { fbig.push_node(1, I64, Op::Add(bx0, by0)); }
        assert_eq!(apply_exec_move(&mut fbig, BS, false), 0);
        let mut ft = mk_gamma(false, false);
        let tx = ft.regions[1].arguments[1];
        let tb = ft.new_region(1, RegionKind::ThetaBody { theta_node: 0 });
        let (bx, z0) = (ft.add_region_arg(tb, I64, None), ft.push_node(tb, Bool, Op::ConstInt(0)));
        ft.set_results(tb, vec![z0, bx]);
        let th = ft.push_node(1, I64, Op::Theta { inputs: vec![tx], body: tb, output_tys: vec![I64] });
        let tp = ft.push_node(1, I64, Op::Project { owner: th, index: 0 });
        ft.set_results(1, vec![tp]);
        assert_eq!(apply_exec_move(&mut ft, BS, false), 0);
    }

    #[test]
    fn tree_reduce_parity_latency_and_knockouts() {
        let orig = mk_chain(I64, AssocOp::Add, 8, false);
        let mut opt = orig.clone();
        let bef = cax(&orig, Isa::X86_64Avx2, Ax::LatencyDepth);
        run_ok(&mut opt, TR, false, 1);
        let aft = cax(&opt, Isa::X86_64Avx2, Ax::LatencyDepth);
        assert_ne!(bef, aft);
        assert!(aft < bef);
        run_ok(&mut opt, TR, false, 0);
        parity(&orig, &opt, 8, 0, 0xdead_beef_0001);
        for mut f in [mk_chain(I64, AssocOp::Add, 4, true), mk_chain(F64, AssocOp::Add, 4, false)] {
            assert_eq!(apply_exec_move(&mut f, TR, false), 0);
        }
        let mut f32 = mk_chain(F32, AssocOp::Add, 4, false);
        let f32_root = f32.regions[0].results[0];
        let f32_int = f32.regions[0].nodes[0];
        f32.nodes[f32_int].domain_hint = Some(ValueDomain::top());
        f32.nodes[f32_root].domain_hint = Some(ValueDomain::top());
        assert_eq!(apply_exec_move(&mut f32, TR, false), 0);
        run_ok(&mut f32, TR, true, 1);
        assert!(f32.nodes[f32_int].domain_hint.is_none());
        assert!(f32.nodes[f32_root].domain_hint.is_none());
        let mut f_hint = mk_chain(I64, AssocOp::Add, 4, false);
        let hi = f_hint.regions[0].nodes[0];
        f_hint.nodes[hi].domain_hint = Some(ValueDomain::top());
        run_ok(&mut f_hint, TR, false, 1);
        assert!(f_hint.nodes[hi].domain_hint.is_none());
        let mut fs = mk_chain(I64, AssocOp::Add, 4, false);
        let t1 = fs.regions[0].nodes[0];
        let ex = fs.push_node(0, I64, Op::Add(t1, t1));
        fs.return_tys.push(I64);
        fs.regions[0].results.push(ex);
        assert_eq!(apply_exec_move(&mut fs, TR, false), 0);
        let mut fp = mk_chain(I64, AssocOp::Add, 4, false);
        let t2 = fp.regions[0].nodes[1];
        fp.regions[0].proof_guards.insert(t2, 0);
        assert_eq!(apply_exec_move(&mut fp, TR, false), 0);
    }

    #[test]
    fn barrier_prune_uniform_knockouts_and_compose() {
        let orig = mk_bar(&[BAR, TG_LD]);
        let mut opt = orig.clone();
        let bef = cax(&orig, Isa::AppleAgxG14x, Ax::Divergence);
        run_ok(&mut opt, BP, false, 1);
        let aft = cax(&opt, Isa::AppleAgxG14x, Ax::Divergence);
        assert_ne!(bef, aft);
        assert!(aft < bef);
        // WAR race regression: [ST, BAR1, TG_LD, BAR2, ST] retains both barriers (0 pruned).
        let mut war = mk_bar(&[ST, BAR, TG_LD, BAR, ST]);
        let war_pruned = apply_exec_move(&mut war, BP, false);
        assert_eq!(war_pruned, 0);
        assert_eq!(war.nodes.iter().filter(|n| matches!(n.op, Op::HostEffect { op_tag: BAR, .. })).count(), 2);
        // Consecutive duplicate uniform barrier: [ST, BAR1, BAR2, TG_LD] prunes only BAR2 (1 pruned).
        let mut dup = mk_bar(&[ST, BAR, BAR, TG_LD]);
        let dup_pruned = apply_exec_move(&mut dup, BP, false);
        assert_ne!(war_pruned, dup_pruned);
        assert_eq!(dup_pruned, 1);
        assert!(dup.validate().is_ok());
        assert_eq!(dup.nodes.iter().filter(|n| matches!(n.op, Op::HostEffect { op_tag: BAR, .. })).count(), 1);
        // Cross-region ThetaBody regression: root TG_STORE before uniform ThetaBody([BAR, TG_LD]) retains BAR.
        let (mut fxr, txr) = (Function::new("xr"), ValueDomain::top());
        let (xri, xrv) = (fxr.add_param("i", U32, txr), fxr.add_param("v", U32, txr));
        fxr.return_tys = vec![U32];
        let xrm0 = fxr.push_node(0, MemToken, Op::MemInit);
        let xrst = he(&mut fxr, 0, xrm0, ST, vec![xri, xrv]);
        let xrbd = fxr.new_region(0, RegionKind::ThetaBody { theta_node: 0 });
        let (xbm, xbi) = (fxr.add_region_arg(xrbd, MemToken, None), fxr.add_region_arg(xrbd, U32, None));
        let xrc = fxr.push_node(xrbd, Bool, Op::ConstInt(0));
        let xrb = he(&mut fxr, xrbd, xbm, BAR, vec![]);
        let xrl = fxr.push_node(xrbd, U32, Op::HostEffect { mem: xrb, op_tag: TG_LD, args: vec![xbi] });
        fxr.set_results(xrbd, vec![xrc, xrb, xrl]);
        let xrth = fxr.push_node(0, U32, Op::Theta { inputs: vec![xrst, xri], body: xrbd, output_tys: vec![MemToken, U32] });
        let xrp = fxr.push_node(0, U32, Op::Project { owner: xrth, index: 1 });
        fxr.set_results(0, vec![xrp]);
        assert_eq!(apply_exec_move(&mut fxr, BP, false), 0);
        assert!(fxr.validate().is_ok());
        for seq in [&[ST, BAR, TG_LD][..], &[AT, BAR][..], &[MIR_DROP, BAR][..]] {
            assert_eq!(apply_exec_move(&mut mk_bar(seq), BP, false), 0);
        }
        let mut fdiv = mk_gamma(false, false);
        let m1 = fdiv.regions[2].arguments[0];
        he(&mut fdiv, 2, m1, BAR, vec![]);
        assert_eq!(apply_exec_move(&mut fdiv, BP, false), 0);
        let mut fpn = mk_bar(&[BAR]);
        let b0 = fpn.regions[0].nodes[1];
        fpn.regions[0].proof_guards.insert(b0, 0);
        assert_eq!(apply_exec_move(&mut fpn, BP, false), 0);

        let (mut fth, t) = (Function::new("th"), ValueDomain::top());
        let (ix, vl) = (fth.add_param("i", U32, t), fth.add_param("v", U32, t));
        fth.return_tys = vec![U32];
        let mem = fth.push_node(0, MemToken, Op::MemInit);
        let bd = fth.new_region(0, RegionKind::ThetaBody { theta_node: 0 });
        let (bm, bi, bv) = (fth.add_region_arg(bd, MemToken, None), fth.add_region_arg(bd, U32, None), fth.add_region_arg(bd, U32, None));
        let c0 = fth.push_node(bd, Bool, Op::ConstInt(0));
        let b1 = he(&mut fth, bd, bm, BAR, vec![]);
        let st = he(&mut fth, bd, b1, ST, vec![bi, bv]);
        fth.set_results(bd, vec![c0, st, bi, bv]);
        let th = fth.push_node(0, U32, Op::Theta { inputs: vec![mem, ix, vl], body: bd, output_tys: vec![MemToken, U32, U32] });
        let pr = fth.push_node(0, U32, Op::Project { owner: th, index: 2 });
        fth.set_results(0, vec![pr]);
        assert_eq!(apply_exec_move(&mut fth, BP, false), 0);

        let mut f = mk_gamma(false, false);
        let (x, y, g_out, mm) = (f.regions[0].arguments[1], f.regions[0].arguments[2], f.regions[0].results[0], f.regions[0].nodes[0]);
        let bar = he(&mut f, 0, mm, BAR, vec![]);
        let t1 = f.push_node(0, I64, Op::Add(g_out, x));
        let t2 = f.push_node(0, I64, Op::Add(t1, y));
        let t3 = f.push_node(0, I64, Op::Add(t2, x));
        f.set_results(0, vec![t3]);
        let orig = f.clone();
        let st = apply_exec_moves(&mut f, &[BS, TR, BP], false);
        assert_eq!((st.gammas_flattened, st.trees_balanced, st.barriers_pruned, st.total()), (1, 1, 1, 3));
        assert!(f.validate().is_ok());
        assert!(!matches!(f.nodes[bar].op, Op::HostEffect { op_tag: BAR, .. }));
        assert!(cax(&f, Isa::AppleAgxG14x, Ax::Divergence) < cax(&orig, Isa::AppleAgxG14x, Ax::Divergence));
        assert!(cax(&f, Isa::AppleAgxG14x, Ax::LatencyDepth) < cax(&orig, Isa::AppleAgxG14x, Ax::LatencyDepth));
        parity(&orig, &f, 3, 1, 0x1234_5678_9abc);
    }
}
