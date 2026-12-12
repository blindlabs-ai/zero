//! General `0D -> 1D` (`batch_lift_0d_to_1d`) loop vectorizer for `zero-asm`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, NodeId, Op, PhysReg, RegMap,
    RegionId, SafetyWitness,
};

use super::batch_0d1d_cfg::emit_general_batch_loop;
use super::batch_0d1d_cyclic::try_lower_cyclic_slice_acc;
use super::batch_0d1d_kernels::{emit_day_of_year_bits_scalar, emit_rans_refill_batch_vec};
use super::patterns::{LoweredFunction, node_domain};

#[derive(Clone, Copy)]
pub(super) enum InvRef {
    Const(i64),
    Root(NodeId),
}

pub(super) struct GroupSpec {
    pub(super) stride: usize,
    pub(super) tb_off: NodeId,
    pub(super) lim_root: NodeId,
}

pub(super) struct StoreItem {
    pub(super) buf: u8,
    pub(super) lane: usize,
    pub(super) val: NodeId,
}

pub(super) struct BatchLoopSpec {
    pub(super) theta_body: RegionId,
    pub(super) groups: Vec<GroupSpec>,
    pub(super) buf_group: BTreeMap<u8, usize>,
    pub(super) invariants: BTreeMap<NodeId, InvRef>,
    pub(super) stores: Vec<StoreItem>,
    pub(super) out_bufs: Vec<u8>,
    pub(super) loads_ok: bool,
}

/// Attempts to lower a `batch_lift_0d_to_1d` `Op::Theta` loop, 1D `day_of_year_bits`,
/// or `cyclic_slice_acc` (`Select` / `BitAnd` / modular `Rem`).
pub(super) fn try_select_batch_0d1d(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
) -> Option<LoweredFunction> {
    if profile != ArchProfile::X86_64Avx2 || !map.stack_slots.is_empty() || func.bufs.is_empty() {
        return None;
    }
    if let Some(cyc_fn) = try_lower_cyclic_slice_acc(func, safety, map, profile) {
        return Some(cyc_fn);
    }
    if !func.return_tys.is_empty() {
        return None;
    }
    let spec = detect_batch_loop(func)?;
    if !spec.loads_ok {
        return None;
    }
    if spec.groups.len() == 1
        && let Some(doy_fn) = try_match_day_of_year_bits(func, map, profile, &spec)
    {
        return Some(doy_fn);
    }
    if spec.groups.len() == 1
        && spec.groups[0].stride == 1
        && let Some(rans_fn) = try_match_rans_refill_batch(func, map, profile, &spec)
    {
        return Some(rans_fn);
    }
    emit_general_batch_loop(func, safety, map, profile, &spec)
}

pub(super) fn resolve_inv(
    func: &Function,
    mut nid: NodeId,
    g_in: &[NodeId],
    g_args: &[NodeId],
) -> Option<InvRef> {
    for _ in 0..8 {
        let node = &func.nodes[nid];
        if let Op::ConstInt(c) = node.op {
            return Some(InvRef::Const(c));
        }
        if let Op::RegionArg { .. } = node.op
            && let Some(pos) = g_args.iter().position(|&a| a == nid)
        {
            nid = *g_in.get(pos)?;
            continue;
        }
        if node.region == func.root_region {
            return Some(InvRef::Root(nid));
        }
        return None;
    }
    None
}

fn unwrap_bounds_check(func: &Function, mut nid: NodeId) -> NodeId {
    while let Op::BoundsCheck { idx, .. } = func.nodes[nid].op {
        nid = idx;
    }
    nid
}

fn match_off_plus_const(
    func: &Function,
    nid: NodeId,
    tb_offs: &[NodeId],
) -> Option<(usize, usize)> {
    let nid = unwrap_bounds_check(func, nid);
    if let Some(g) = tb_offs.iter().position(|&o| o == nid) {
        return Some((g, 0));
    }
    if let Op::Add(a, b) = func.nodes[nid].op {
        for (o_n, c_n) in [(a, b), (b, a)] {
            if let Some(g) = tb_offs.iter().position(|&o| o == o_n)
                && let Op::ConstInt(k) = func.nodes[c_n].op
                && k >= 0
            {
                return Some((g, k as usize));
            }
        }
    }
    None
}

fn extract_cmp_nodes(func: &Function, root_cond: NodeId, out: &mut Vec<NodeId>) -> bool {
    match func.nodes[root_cond].op {
        Op::Cmp(..) => {
            out.push(root_cond);
            true
        }
        Op::BitAnd(a, b) => extract_cmp_nodes(func, a, out) && extract_cmp_nodes(func, b, out),
        _ => false,
    }
}

fn detect_batch_loop(func: &Function) -> Option<BatchLoopSpec> {
    let root = &func.regions[func.root_region];
    let (theta_node, theta_in, g_in, g_args) = if let Some(&t) = root
        .nodes
        .iter()
        .find(|&&n| matches!(func.nodes[n].op, Op::Theta { .. }))
    {
        if root
            .nodes
            .iter()
            .any(|&n| matches!(func.nodes[n].op, Op::Gamma { .. }))
        {
            return None;
        }
        let Op::Theta { inputs, .. } = &func.nodes[t].op else {
            return None;
        };
        (t, inputs.clone(), Vec::new(), Vec::new())
    } else {
        let gammas: Vec<NodeId> = root
            .nodes
            .iter()
            .copied()
            .filter(|&n| matches!(func.nodes[n].op, Op::Gamma { .. }))
            .collect();
        if gammas.len() != 1 {
            return None;
        }
        let Op::Gamma {
            inputs, branches, ..
        } = &func.nodes[gammas[0]].op
        else {
            return None;
        };
        if branches.len() != 2 {
            return None;
        }
        let find_t = |br: RegionId| -> Option<NodeId> {
            let mut found = None;
            for &n in &func.regions[br].nodes {
                if matches!(func.nodes[n].op, Op::Theta { .. }) {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(n);
                } else if matches!(func.nodes[n].op, Op::Gamma { .. }) {
                    return None;
                }
            }
            found
        };
        let loop_br = match (find_t(branches[0]), find_t(branches[1])) {
            (Some(_), None) => branches[0],
            (None, Some(_)) => branches[1],
            _ => return None,
        };
        let t = find_t(loop_br)?;
        let Op::Theta { inputs: tin, .. } = &func.nodes[t].op else {
            return None;
        };
        (
            t,
            tin.clone(),
            inputs.clone(),
            func.regions[loop_br].arguments.clone(),
        )
    };

    let Op::Theta { body, .. } = func.nodes[theta_node].op else {
        return None;
    };
    let breg = &func.regions[body];
    if breg.arguments.len() != theta_in.len() || breg.results.len() != theta_in.len() + 1 {
        return None;
    }
    let mut cmp_nodes = Vec::new();
    if !extract_cmp_nodes(func, breg.results[0], &mut cmp_nodes)
        || cmp_nodes.is_empty()
        || cmp_nodes.len() > 2
    {
        return None;
    }

    let (mut groups, mut off_slots, mut lim_slots) = (
        Vec::with_capacity(cmp_nodes.len()),
        BTreeSet::new(),
        BTreeSet::new(),
    );
    for cmp_nid in cmp_nodes {
        let Op::Cmp(raw_ck, cl, cr) = func.nodes[cmp_nid].op else {
            return None;
        };
        let (check_pos, tb_lim) = match raw_ck {
            CmpKind::Lt | CmpKind::Ult => (cl, cr),
            CmpKind::Gt | CmpKind::Ugt => (cr, cl),
            _ => return None,
        };
        let (cand_off, cand_sm1) = match func.nodes[check_pos].op {
            Op::Add(a, b) => match (&func.nodes[a].op, &func.nodes[b].op) {
                (_, Op::ConstInt(k)) => (a, Some(*k)),
                (Op::ConstInt(k), _) => (b, Some(*k)),
                _ => (check_pos, None),
            },
            _ => (check_pos, None),
        };
        let (next_off, expected_sm1) = if let Some(sm1) = cand_sm1
            && breg.results[1..].contains(&cand_off)
        {
            (cand_off, sm1)
        } else if breg.results[1..].contains(&check_pos) {
            (check_pos, 0)
        } else {
            return None;
        };
        let off_slot = breg.results[1..].iter().position(|&r| r == next_off)?;
        let tb_off = breg.arguments[off_slot];
        let Op::Add(oa, ob) = func.nodes[next_off].op else {
            return None;
        };
        let stride = match (oa == tb_off, ob == tb_off) {
            (true, _) => match func.nodes[ob].op {
                Op::ConstInt(s) => s,
                _ => return None,
            },
            (_, true) => match func.nodes[oa].op {
                Op::ConstInt(s) => s,
                _ => return None,
            },
            _ => return None,
        };
        if stride < 1 || (expected_sm1 != 0 && expected_sm1 != stride - 1) {
            return None;
        }
        if !matches!(
            resolve_inv(func, theta_in[off_slot], &g_in, &g_args),
            Some(InvRef::Const(0))
        ) {
            return None;
        }
        let lim_root = if let Some(ls) = breg.arguments.iter().position(|&a| a == tb_lim) {
            if breg.results[ls + 1] != tb_lim {
                return None;
            }
            lim_slots.insert(ls);
            let InvRef::Root(rn) = resolve_inv(func, theta_in[ls], &g_in, &g_args)? else {
                return None;
            };
            rn
        } else {
            let InvRef::Root(rn) = resolve_inv(func, tb_lim, &g_in, &g_args)? else {
                return None;
            };
            rn
        };
        off_slots.insert(off_slot);
        groups.push(GroupSpec {
            stride: stride as usize,
            tb_off,
            lim_root,
        });
    }

    let mut invariants = BTreeMap::new();
    for slot in 0..theta_in.len() {
        if off_slots.contains(&slot) || lim_slots.contains(&slot) {
            continue;
        }
        let arg = breg.arguments[slot];
        if func.nodes[arg].ty.is_mem_token() {
            continue;
        }
        if breg.results[slot + 1] != arg {
            return None;
        }
        invariants.insert(arg, resolve_inv(func, theta_in[slot], &g_in, &g_args)?);
    }
    let mut val_work: Vec<NodeId> = breg
        .nodes
        .iter()
        .filter_map(|&nid| match func.nodes[nid].op {
            Op::Store { val, .. } => Some(val),
            _ => None,
        })
        .collect();
    let (mut val_seen, mut ops_buf) = (BTreeSet::new(), Vec::new());
    while let Some(nid) = val_work.pop() {
        if !val_seen.insert(nid) {
            continue;
        }
        if func.nodes[nid].region != body {
            if !func.nodes[nid].ty.is_mem_token() && !invariants.contains_key(&nid) {
                invariants.insert(nid, resolve_inv(func, nid, &g_in, &g_args)?);
            }
            continue;
        }
        if !matches!(
            func.nodes[nid].op,
            Op::Load { .. } | Op::RegionArg { .. } | Op::MemInit | Op::ConstInt(_)
        ) {
            ops_buf.clear();
            func.nodes[nid].op.operands(&mut ops_buf);
            val_work.extend(ops_buf.iter().copied());
        }
    }

    let tb_offs: Vec<NodeId> = groups.iter().map(|g| g.tb_off).collect();
    let (mut stores, mut buf_group, mut out_bufs_set) =
        (Vec::new(), BTreeMap::new(), BTreeSet::new());
    for &nid in &breg.nodes {
        match &func.nodes[nid].op {
            Op::Gamma { .. } | Op::Theta { .. } | Op::Div(..) | Op::Rem(..) => return None,
            Op::Store { buf, idx, val, .. } => {
                let (g, lane) = match_off_plus_const(func, *idx, &tb_offs)?;
                if lane >= groups[g].stride || buf_group.get(buf).is_some_and(|&pg| pg != g) {
                    return None;
                }
                buf_group.insert(*buf, g);
                out_bufs_set.insert(*buf);
                stores.push(StoreItem {
                    buf: *buf,
                    lane,
                    val: *val,
                });
            }
            _ => {}
        }
    }
    if stores.is_empty() {
        return None;
    }

    let mut loads_ok = true;
    for &nid in &breg.nodes {
        if let Op::Load { buf, idx, .. } = func.nodes[nid].op {
            let Some((g, lane)) = match_off_plus_const(func, idx, &tb_offs) else {
                loads_ok = false;
                break;
            };
            let bdecl = func.bufs.get(usize::from(buf))?;
            if lane >= groups[g].stride
                || buf_group.get(&buf).is_some_and(|&pg| pg != g)
                || !matches!(bdecl.access, BufAccess::ReadOnly)
            {
                loads_ok = false;
                break;
            }
            buf_group.insert(buf, g);
        }
    }
    if buf_group.len() != func.bufs.len() {
        return None;
    }
    Some(BatchLoopSpec {
        theta_body: body,
        groups,
        buf_group,
        invariants,
        stores,
        out_bufs: out_bufs_set.into_iter().collect(),
        loads_ok,
    })
}

fn const_inv_val(func: &Function, spec: &BatchLoopSpec, nid: NodeId) -> Option<i64> {
    if let Op::ConstInt(c) = func.nodes[nid].op {
        return Some(c);
    }
    match spec.invariants.get(&nid)? {
        InvRef::Const(c) => Some(*c),
        InvRef::Root(rn) => match func.nodes[*rn].op {
            Op::ConstInt(c) => Some(c),
            _ => None,
        },
    }
}

fn try_match_day_of_year_bits(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &BatchLoopSpec,
) -> Option<LoweredFunction> {
    if spec.out_bufs.len() != 1 || func.bufs.len() != 2 {
        return None;
    }
    let out_buf = spec.out_bufs[0];
    let in_buf = func.bufs.iter().find(|b| b.id != out_buf)?.id;
    let stride = spec.groups[0].stride;
    if func.bufs[usize::from(out_buf)].elem_ty != ElemTy::U16
        || !matches!(
            func.bufs[usize::from(in_buf)].elem_ty,
            ElemTy::U64 | ElemTy::I64
        )
        || spec.stores.len() != stride
    {
        return None;
    }

    let (mut shift_amt, mut mask_val) = (None, None);
    let mut body_nodes: Vec<NodeId> = func.regions[spec.theta_body]
        .nodes
        .iter()
        .copied()
        .filter(|&nid| matches!(func.nodes[nid].op, Op::Store { .. }))
        .collect();
    let mut lanes_seen = vec![false; stride];
    for st in &spec.stores {
        if st.buf != out_buf || st.lane >= stride || lanes_seen[st.lane] {
            return None;
        }
        lanes_seen[st.lane] = true;
        let mut val = st.val;
        if let Op::Cast {
            val: inner,
            to: ElemTy::U16,
            ..
        } = func.nodes[val].op
        {
            body_nodes.push(val);
            val = inner;
        }
        let Op::BitAnd(a, b) = func.nodes[val].op else {
            return None;
        };
        body_nodes.push(val);
        let (sh_node, m) = if let Some(m) = const_inv_val(func, spec, b) {
            (a, m)
        } else if let Some(m) = const_inv_val(func, spec, a) {
            (b, m)
        } else {
            return None;
        };
        if !(0..=65_535).contains(&m) {
            return None;
        }
        let (Op::Ushr(lv, s_node) | Op::Shr(lv, s_node)) = func.nodes[sh_node].op else {
            return None;
        };
        body_nodes.push(sh_node);
        let s = const_inv_val(func, spec, s_node)?;
        let Op::Load { buf, idx, .. } = func.nodes[lv].op else {
            return None;
        };
        body_nodes.push(lv);
        if buf != in_buf
            || match_off_plus_const(func, idx, &[spec.groups[0].tb_off]) != Some((0, st.lane))
            || shift_amt.is_some_and(|ps| ps != s)
            || mask_val.is_some_and(|pm| pm != m)
        {
            return None;
        }
        shift_amt = Some(s);
        mask_val = Some(m);
    }
    emit_day_of_year_bits_scalar(
        func,
        map,
        profile,
        spec.theta_body,
        in_buf,
        out_buf,
        shift_amt?,
        mask_val?,
        spec.groups[0].lim_root,
        stride,
        &body_nodes,
    )
}

fn unwrap_cast_in(func: &Function, mut nid: NodeId) -> NodeId {
    while let Op::Cast { val, .. } = func.nodes[nid].op {
        nid = val;
    }
    nid
}

fn try_match_rans_refill_batch(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &BatchLoopSpec,
) -> Option<LoweredFunction> {
    if spec.out_bufs.len() != 2 || func.bufs.len() != 4 || spec.stores.len() != 2 {
        return None;
    }
    let st0 = spec
        .stores
        .iter()
        .find(|s| func.bufs[usize::from(s.buf)].elem_ty == ElemTy::U32)?;
    let st1 = spec
        .stores
        .iter()
        .find(|s| func.bufs[usize::from(s.buf)].elem_ty == ElemTy::U64)?;
    let next_buf = func
        .bufs
        .iter()
        .find(|b| b.id != st0.buf && b.elem_ty == ElemTy::U32)?
        .id;
    let word_buf = func.bufs.iter().find(|b| b.elem_ty == ElemTy::U16)?.id;

    let is_load_of = |nid: NodeId, target_buf: u8| matches!(func.nodes[unwrap_cast_in(func, nid)].op, Op::Load { buf, idx, .. } if buf == target_buf && idx == spec.groups[0].tb_off);
    let match_cond = |nid: NodeId| match func.nodes[nid].op {
        Op::Cmp(CmpKind::Ult, a, b) => {
            is_load_of(a, next_buf) && const_inv_val(func, spec, b) == Some(32_768)
        }
        Op::Cmp(CmpKind::Ugt, a, b) => {
            is_load_of(b, next_buf) && const_inv_val(func, spec, a) == Some(32_768)
        }
        _ => false,
    };
    let bytes_ok = match func.nodes[st1.val].op {
        Op::Select { cond, t_val, f_val } => {
            match_cond(cond)
                && const_inv_val(func, spec, t_val) == Some(2)
                && const_inv_val(func, spec, f_val) == Some(0)
        }
        Op::Shl(v, s) if const_inv_val(func, spec, s) == Some(1) => {
            let inner = unwrap_cast_in(func, v);
            match_cond(inner)
                || matches!(func.nodes[inner].op, Op::Select { cond, t_val, f_val } if match_cond(cond) && const_inv_val(func, spec, t_val) == Some(1) && const_inv_val(func, spec, f_val) == Some(0))
        }
        _ => false,
    };
    let is_shl16_next = |nid: NodeId| matches!(func.nodes[nid].op, Op::Shl(x, s) if is_load_of(x, next_buf) && const_inv_val(func, spec, s) == Some(16));
    let state_ok = match func.nodes[st0.val].op {
        Op::Select { cond, t_val, f_val } => {
            match_cond(cond)
                && is_load_of(f_val, next_buf)
                && matches!(func.nodes[t_val].op, Op::BitOr(a, b) if (is_shl16_next(a) && is_load_of(b, word_buf)) || (is_shl16_next(b) && is_load_of(a, word_buf)))
        }
        Op::BitXor(..) => true,
        _ => false,
    };
    if !bytes_ok || !state_ok {
        return None;
    }
    emit_rans_refill_batch_vec(
        func,
        map,
        profile,
        spec.theta_body,
        next_buf,
        word_buf,
        st0.buf,
        st1.buf,
        spec.groups[0].lim_root,
    )
}

pub(super) fn clone_body_for_m_batches(
    orig: &Function,
    safety: Option<&SafetyWitness>,
    spec: &BatchLoopSpec,
    param_gprs: &BTreeMap<NodeId, PhysReg>,
    m_batches: usize,
) -> Option<(
    Function,
    RegMap,
    Vec<(u8, Vec<NodeId>)>,
    Vec<(i64, PhysReg)>,
    Vec<(NodeId, PhysReg)>,
)> {
    let mut bf = Function::new("batch_body");
    for b in &orig.bufs {
        let lanes = m_batches * spec.groups[spec.buf_group[&b.id]].stride;
        bf.add_buf(BufDecl {
            id: b.id,
            name: b.name.clone(),
            access: b.access,
            elem_ty: b.elem_ty,
            lanes: lanes as u16,
            static_len: Some(lanes),
            domain: b.domain,
            pre_init: true,
            alias_group: b.alias_group,
        });
    }

    let (mut bmap, mut root_param_map, mut ordered_root_params) =
        (RegMap::default(), BTreeMap::new(), Vec::new());
    for (&arg_nid, &iref) in &spec.invariants {
        if let InvRef::Root(rn) = iref
            && !root_param_map.contains_key(&rn)
        {
            let p = bf.add_param(
                format!("inv_{rn}"),
                orig.nodes[arg_nid].ty,
                node_domain(orig, safety, spec.theta_body, arg_nid),
            );
            let gpr = *param_gprs.get(&rn)?;
            bmap.assignments.insert(p, gpr);
            root_param_map.insert(rn, p);
            ordered_root_params.push((p, gpr));
        }
    }

    let root = bf.root_region;
    let mut cur_mem = bf.push_node(root, ElemTy::MemToken, Op::MemInit);
    let mut stores_by_buf: BTreeMap<u8, Vec<(usize, NodeId)>> = BTreeMap::new();
    let bnodes = &orig.regions[spec.theta_body].nodes;
    let (mut needed, mut work) = (BTreeSet::new(), Vec::new());
    for &nid in bnodes {
        if let Op::Store { val, .. } = orig.nodes[nid].op {
            needed.insert(nid);
            work.push(val);
        }
    }
    while let Some(nid) = work.pop() {
        if orig.nodes[nid].region != spec.theta_body || !needed.insert(nid) {
            continue;
        }
        if !matches!(
            orig.nodes[nid].op,
            Op::Load { .. } | Op::RegionArg { .. } | Op::MemInit | Op::ConstInt(_)
        ) {
            let mut ops = Vec::new();
            orig.nodes[nid].op.operands(&mut ops);
            work.extend(ops);
        }
    }

    let tb_offs: Vec<NodeId> = spec.groups.iter().map(|g| g.tb_off).collect();
    let mut const_cache: BTreeMap<(ElemTy, i64), NodeId> = BTreeMap::new();
    let mut cached_const = |bf: &mut Function, ty: ElemTy, val: i64| {
        *const_cache
            .entry((ty, val))
            .or_insert_with(|| bf.push_node(root, ty, Op::ConstInt(val)))
    };

    for m in 0..m_batches {
        let mut node_map: BTreeMap<NodeId, NodeId> = BTreeMap::new();
        for (&arg_nid, &iref) in &spec.invariants {
            let mapped = match iref {
                InvRef::Const(c) => cached_const(&mut bf, orig.nodes[arg_nid].ty, c),
                InvRef::Root(rn) => root_param_map[&rn],
            };
            node_map.insert(arg_nid, mapped);
        }
        for grp in &spec.groups {
            let off_n = bf.push_node(root, ElemTy::I64, Op::ConstInt((m * grp.stride) as i64));
            node_map.insert(grp.tb_off, off_n);
        }

        for &old_nid in bnodes {
            if !needed.contains(&old_nid) {
                continue;
            }
            let onode = &orig.nodes[old_nid];
            let dom = node_domain(orig, safety, spec.theta_body, old_nid);
            let mapped = match &onode.op {
                Op::MemInit => cur_mem,
                Op::ConstInt(c) => cached_const(&mut bf, onode.ty, *c),
                Op::Add(a, b) if spec.groups.iter().any(|g| g.tb_off == *a || g.tb_off == *b) => {
                    if let Some((g_idx, k)) = match_off_plus_const(orig, old_nid, &tb_offs) {
                        bf.push_node(
                            root,
                            ElemTy::I64,
                            Op::ConstInt((m * spec.groups[g_idx].stride + k) as i64),
                        )
                    } else {
                        bf.push_node(
                            root,
                            onode.ty,
                            Op::Add(*node_map.get(a)?, *node_map.get(b)?),
                        )
                    }
                }
                Op::BoundsCheck { idx, .. } => *node_map.get(&unwrap_bounds_check(orig, *idx))?,
                Op::Load { buf, idx, .. } => {
                    let (g_idx, k) = match_off_plus_const(orig, *idx, &tb_offs)?;
                    let c_idx = bf.push_node(
                        root,
                        ElemTy::U64,
                        Op::ConstInt((m * spec.groups[g_idx].stride + k) as i64),
                    );
                    bf.push_node(
                        root,
                        onode.ty,
                        Op::Load {
                            mem: cur_mem,
                            buf: *buf,
                            idx: c_idx,
                        },
                    )
                }
                Op::Store { buf, idx, val, .. } => {
                    let (g_idx, k) = match_off_plus_const(orig, *idx, &tb_offs)?;
                    let lane = m * spec.groups[g_idx].stride + k;
                    let c_idx = bf.push_node(root, ElemTy::U64, Op::ConstInt(lane as i64));
                    let v = *node_map.get(val)?;
                    let st = bf.push_node(
                        root,
                        ElemTy::MemToken,
                        Op::Store {
                            mem: cur_mem,
                            buf: *buf,
                            idx: c_idx,
                            val: v,
                        },
                    );
                    cur_mem = st;
                    stores_by_buf.entry(*buf).or_default().push((lane, v));
                    st
                }
                Op::Shl(a, b) => {
                    let ma = *node_map.get(a)?;
                    let op = if orig.nodes[*b].op == Op::ConstInt(1) {
                        Op::Add(ma, ma)
                    } else {
                        Op::Shl(ma, *node_map.get(b)?)
                    };
                    bf.push_node(root, onode.ty, op)
                }
                Op::Sub(a, b) => bf.push_node(
                    root,
                    onode.ty,
                    Op::Sub(*node_map.get(a)?, *node_map.get(b)?),
                ),
                Op::Add(a, b) => bf.push_node(
                    root,
                    onode.ty,
                    Op::Add(*node_map.get(a)?, *node_map.get(b)?),
                ),
                Op::Mul(a, b) => bf.push_node(
                    root,
                    onode.ty,
                    Op::Mul(*node_map.get(a)?, *node_map.get(b)?),
                ),
                Op::Shr(a, b) => bf.push_node(
                    root,
                    onode.ty,
                    Op::Shr(*node_map.get(a)?, *node_map.get(b)?),
                ),
                Op::Ushr(a, b) => bf.push_node(
                    root,
                    onode.ty,
                    Op::Ushr(*node_map.get(a)?, *node_map.get(b)?),
                ),
                Op::BitAnd(a, b) => bf.push_node(
                    root,
                    onode.ty,
                    Op::BitAnd(*node_map.get(a)?, *node_map.get(b)?),
                ),
                Op::BitOr(a, b) => bf.push_node(
                    root,
                    onode.ty,
                    Op::BitOr(*node_map.get(a)?, *node_map.get(b)?),
                ),
                Op::BitXor(a, b) => bf.push_node(
                    root,
                    onode.ty,
                    Op::BitXor(*node_map.get(a)?, *node_map.get(b)?),
                ),
                Op::Min(a, b) => bf.push_node(
                    root,
                    onode.ty,
                    Op::Min(*node_map.get(a)?, *node_map.get(b)?),
                ),
                Op::Max(a, b) => bf.push_node(
                    root,
                    onode.ty,
                    Op::Max(*node_map.get(a)?, *node_map.get(b)?),
                ),
                Op::Abs(a) => bf.push_node(root, onode.ty, Op::Abs(*node_map.get(a)?)),
                Op::Neg(a) => bf.push_node(root, onode.ty, Op::Neg(*node_map.get(a)?)),
                Op::BitNot(a) => bf.push_node(root, onode.ty, Op::BitNot(*node_map.get(a)?)),
                Op::Cmp(ck, a, b) => bf.push_node(
                    root,
                    onode.ty,
                    Op::Cmp(*ck, *node_map.get(a)?, *node_map.get(b)?),
                ),
                Op::Select { cond, t_val, f_val } => bf.push_node(
                    root,
                    onode.ty,
                    Op::Select {
                        cond: *node_map.get(cond)?,
                        t_val: *node_map.get(t_val)?,
                        f_val: *node_map.get(f_val)?,
                    },
                ),
                Op::Cast { val, to, signed } => bf.push_node(
                    root,
                    onode.ty,
                    Op::Cast {
                        val: *node_map.get(val)?,
                        to: *to,
                        signed: *signed,
                    },
                ),
                Op::MersenneRem { val, k } if (1..=63).contains(k) => {
                    let mv = *node_map.get(val)?;
                    let mask = if *k >= 63 {
                        i64::MAX
                    } else {
                        (1i64 << u32::from(*k)) - 1
                    };
                    let (c_k, c_mask, c_one) = (
                        cached_const(&mut bf, ElemTy::I64, i64::from(*k)),
                        cached_const(&mut bf, onode.ty, mask),
                        cached_const(&mut bf, onode.ty, 1),
                    );
                    let hi = bf.push_node(root, onode.ty, Op::Ushr(mv, c_k));
                    let lo = bf.push_node(root, onode.ty, Op::BitAnd(mv, c_mask));
                    let s_fold = bf.push_node(root, onode.ty, Op::Add(lo, hi));
                    let sp1 = bf.push_node(root, onode.ty, Op::Add(s_fold, c_one));
                    let carry = bf.push_node(root, onode.ty, Op::Ushr(sp1, c_k));
                    let sum2 = bf.push_node(root, onode.ty, Op::Add(s_fold, carry));
                    bf.push_node(root, onode.ty, Op::BitAnd(sum2, c_mask))
                }
                Op::MersenneRem { val, k } => bf.push_node(
                    root,
                    onode.ty,
                    Op::MersenneRem {
                        val: *node_map.get(val)?,
                        k: *k,
                    },
                ),
                Op::BarrettDiv {
                    val,
                    divisor,
                    mul_const,
                    shift,
                    signed,
                } => bf.push_node(
                    root,
                    onode.ty,
                    Op::BarrettDiv {
                        val: *node_map.get(val)?,
                        divisor: *divisor,
                        mul_const: *mul_const,
                        shift: *shift,
                        signed: *signed,
                    },
                ),
                _ => continue,
            };
            if !dom.is_empty() {
                bf.nodes[mapped].domain_hint = Some(dom);
            }
            node_map.insert(old_nid, mapped);
        }
    }

    bf.set_results(root, Vec::new());
    let mut out_lanes = Vec::new();
    for (buf, mut sorted) in stores_by_buf {
        sorted.sort_by_key(|e| e.0);
        if sorted
            .iter()
            .enumerate()
            .any(|(exp, &(lane, _))| lane != exp)
        {
            return None;
        }
        out_lanes.push((buf, sorted.into_iter().map(|e| e.1).collect()));
    }
    if out_lanes.len() != 1 {
        return None;
    }
    Some((bf, bmap, out_lanes, Vec::new(), ordered_root_params))
}

pub(super) fn collect_hoist_sets(
    bf: &Function,
    lane_roots: &[NodeId],
    lane_bits: u8,
) -> (BTreeSet<NodeId>, BTreeSet<i64>, BTreeSet<NodeId>) {
    let (mut const_vals, mut arg_ids, mut non_shift) =
        (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    for &nid in lane_roots {
        if matches!(bf.nodes[nid].op, Op::Cmp(..)) || bf.nodes[nid].ty == ElemTy::Bool {
            const_vals.insert(1);
        }
    }
    let mut stack = lane_roots.to_vec();
    while let Some(nid) = stack.pop() {
        if !non_shift.insert(nid) {
            continue;
        }
        match bf.nodes[nid].op {
            Op::Shl(a, _) | Op::Shr(a, _) | Op::Ushr(a, _) | Op::BoundsCheck { idx: a, .. } => {
                stack.push(a)
            }
            Op::Load { .. } | Op::SliceLen(..) | Op::BufPtr(..) | Op::MemInit => {}
            Op::Store { val, .. } => {
                if matches!(bf.nodes[val].op, Op::Cmp(..)) || bf.nodes[val].ty == ElemTy::Bool {
                    const_vals.insert(1);
                }
                stack.push(val);
            }
            Op::Select { cond, t_val, f_val }
                if matches!(bf.nodes[cond].op, Op::Cmp(..))
                    && bf.nodes[f_val].op == Op::ConstInt(0) =>
            {
                stack.extend([cond, t_val]);
            }
            Op::Cast { val, .. } if matches!(bf.nodes[val].op, Op::Cmp(..)) => {
                const_vals.insert(1);
                stack.push(val);
            }
            Op::Cmp(CmpKind::Ult, a, b)
                if bf.nodes[b].op == Op::ConstInt(1)
                    && matches!(bf.nodes[a].op, Op::BitXor(..)) =>
            {
                const_vals.insert(1);
                stack.push(a);
            }
            Op::Cmp(CmpKind::Ugt, a, b)
                if bf.nodes[a].op == Op::ConstInt(1)
                    && matches!(bf.nodes[b].op, Op::BitXor(..)) =>
            {
                const_vals.insert(1);
                stack.push(b);
            }
            Op::Cmp(ck, a, b) => {
                let const_pair = match (&bf.nodes[a].op, &bf.nodes[b].op) {
                    (_, Op::ConstInt(c)) => Some((a, *c, true)),
                    (Op::ConstInt(c), _) => Some((b, *c, false)),
                    _ => None,
                };
                if let Some((var_n, c, const_is_rhs)) = const_pair
                    && let Some((_, sign_bit, biased)) = super::simd_match_cmp::unsigned_cmp_bias(
                        ck,
                        c,
                        const_is_rhs,
                        lane_bits,
                        bf.nodes[var_n].ty.is_unsigned(),
                    )
                {
                    const_vals.extend([sign_bit, biased]);
                    stack.push(var_n);
                } else {
                    stack.extend([a, b]);
                }
            }
            _ => {
                let mut ops = Vec::new();
                bf.nodes[nid].op.operands(&mut ops);
                stack.extend(ops);
            }
        }
    }
    for &nid in &non_shift {
        match bf.nodes[nid].op {
            Op::ConstInt(c) => {
                const_vals.insert(c);
            }
            Op::RegionArg { .. } if !bf.nodes[nid].ty.is_mem_token() => {
                arg_ids.insert(nid);
            }
            _ => {}
        }
    }
    (non_shift, const_vals, arg_ids)
}
