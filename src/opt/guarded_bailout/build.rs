//! Guard synthesis builder for `GuardedSafeBailout`.

use std::collections::BTreeMap;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind, ValueDomain};
use crate::opt::fixpoint::audit_fast::FastLiveness;

use super::collect::{resolve_gamma_passthrough, root_domain_pair, static_dom};
use super::materialize::RootMatCtx;
use super::split::{DivSplitSpec, MulSplitSpec, OvfSplitSpec, SplitEnv, emit_interval_split_body};
use super::{LenTarget, PrecondAtom, and_fold_balanced, clone_region_into, push_bailout_body};

const MAX_INTERVAL_SPLITS: usize = 3;
const MAX_POST_SPLIT_NODES: usize = 4096;

fn push_mapped_expr(
    func: &Function,
    src_root: RegionId,
    orig_id: NodeId,
    root_id: NodeId,
    mapped: &mut Vec<(NodeId, NodeId)>,
) {
    let canon = resolve_gamma_passthrough(func, orig_id).unwrap_or(orig_id);
    if matches!(func.nodes[canon].op, Op::ConstInt(_))
        || matches!(func.nodes[orig_id].op, Op::RegionArg { region, .. } if region == src_root)
    {
        return;
    }
    mapped.push((orig_id, root_id));
}

pub(super) fn build_guarded_function(
    func: &Function,
    atoms: &[PrecondAtom],
    lv: &FastLiveness,
) -> Result<(Function, usize), ()> {
    let mut out = Function::new(func.name.clone());
    (out.params, out.bufs, out.return_tys) = (
        func.params.clone(),
        func.bufs.clone(),
        func.return_tys.clone(),
    );
    let (out_root, src_root) = (out.root_region, func.root_region);
    let (src_doms, unrefined_doms) = root_domain_pair(func, lv);
    let (mut expr_map, mut root_mem) = (BTreeMap::new(), None);
    for &old_arg in &func.regions[src_root].arguments {
        let n = &func.nodes[old_arg];
        let new_arg = out.add_region_arg(out_root, n.ty, n.domain_hint);
        expr_map.insert(old_arg, new_arg);
        if n.ty == ElemTy::MemToken && root_mem.is_none() {
            root_mem = Some(new_arg);
        }
    }
    let root_mem =
        root_mem.unwrap_or_else(|| out.push_node(out_root, ElemTy::MemToken, Op::MemInit));
    let mut mat = RootMatCtx {
        src: func,
        dst: &mut out,
        root: out_root,
        expr_map,
        slice_lens: BTreeMap::new(),
        unrefined_doms,
    };
    let (mut guards, mut pass_conds, mut mapped) = (Vec::new(), Vec::new(), Vec::new());
    let (mut div_s, mut ovf_s, mut mul_s) = (Vec::new(), Vec::new(), Vec::new());

    for &atom in atoms {
        match atom {
            PrecondAtom::BoolExpr {
                orig_cond,
                needs_arg_passthrough,
            } => {
                let g = mat.materialize(orig_cond)?;
                guards.push(g);
                if needs_arg_passthrough {
                    pass_conds.push((orig_cond, g));
                    if let Op::Cmp(k, a, b) = func.nodes[orig_cond].op
                        && !matches!(k, CmpKind::Eq | CmpKind::Ne)
                    {
                        for x in [a, b] {
                            if let Ok(rx) = mat.materialize(x) {
                                push_mapped_expr(func, src_root, x, rx, &mut mapped);
                            }
                        }
                    }
                }
            }
            PrecondAtom::Bounds { idx, len } => {
                let r_idx = mat.materialize(idx)?;
                let (idx_ty, di) = (mat.dst.nodes[r_idx].ty, static_dom(func, &src_doms, idx));
                let r_len = match len {
                    LenTarget::Static(cap) => {
                        mat.push_const(idx_ty, i64::try_from(cap).map_err(|_| ())?)
                    }
                    LenTarget::BufSlice(buf) => mat.slice_len_node(buf),
                    LenTarget::Node(n) => mat.materialize(n)?,
                };
                let len_ty = mat.dst.nodes[r_len].ty;
                let r_cmp = if idx_ty != len_ty {
                    mat.dst.push_node(
                        mat.root,
                        len_ty,
                        Op::Cast {
                            val: r_idx,
                            to: len_ty,
                            signed: idx_ty.is_signed(),
                        },
                    )
                } else {
                    r_idx
                };
                if di.lo < 0 {
                    let z = mat.push_const(idx_ty, 0);
                    guards.push(mat.push_cmp(CmpKind::Ge, r_idx, z));
                }
                let ck = if di.lo >= 0 && di.hi > i128::from(i64::MAX) {
                    CmpKind::Ult
                } else {
                    CmpKind::Lt
                };
                guards.push(mat.push_cmp(ck, r_cmp, r_len));
                push_mapped_expr(func, src_root, idx, r_idx, &mut mapped);
                if let LenTarget::Node(n) = len {
                    push_mapped_expr(func, src_root, n, r_len, &mut mapped);
                }
            }
            PrecondAtom::UpperBound { max_idx, len } => {
                let r_len = match len {
                    LenTarget::Static(cap) => {
                        let c = i64::try_from(cap).map_err(|_| ())?;
                        if max_idx >= c {
                            return Err(());
                        }
                        continue;
                    }
                    LenTarget::BufSlice(buf) => mat.slice_len_node(buf),
                    LenTarget::Node(n) => mat.materialize(n)?,
                };
                let len_ty = mat.dst.nodes[r_len].ty;
                let c_max = mat.push_const(len_ty, max_idx);
                let ck = if len_ty.is_signed() {
                    CmpKind::Lt
                } else {
                    CmpKind::Ult
                };
                guards.push(mat.push_cmp(ck, c_max, r_len));
                if let LenTarget::Node(n) = len {
                    push_mapped_expr(func, src_root, n, r_len, &mut mapped);
                }
            }
            PrecondAtom::Divisor { num, den, ty } => {
                let (r_den, db) = (mat.materialize(den)?, static_dom(func, &src_doms, den));
                let z = mat.push_const(ty, 0);
                guards.push(mat.push_cmp(CmpKind::Ne, r_den, z));
                let mut r_num = None;
                if let Some(a) = num {
                    let ra = mat.materialize(a)?;
                    let cm =
                        mat.push_const(ty, i64::try_from(ty.natural_domain().lo).map_err(|_| ())?);
                    let cn1 = mat.push_const(ty, -1);
                    let (am, dn) = (
                        mat.push_cmp(CmpKind::Ne, ra, cm),
                        mat.push_cmp(CmpKind::Ne, r_den, cn1),
                    );
                    guards.push(mat.push_or(am, dn));
                    push_mapped_expr(func, src_root, a, ra, &mut mapped);
                    r_num = Some(ra);
                }
                push_mapped_expr(func, src_root, den, r_den, &mut mapped);
                if db.lo < 0 && db.hi > 0 {
                    div_s.push(DivSplitSpec {
                        den_root: r_den,
                        num_root: r_num,
                        ty,
                    });
                }
            }
            PrecondAtom::DivisorPositive { den, ty } => {
                let r_den = mat.materialize(den)?;
                let z = mat.push_const(ty, 0);
                let ck = if ty.is_signed() {
                    CmpKind::Gt
                } else {
                    CmpKind::Ugt
                };
                guards.push(mat.push_cmp(ck, r_den, z));
                push_mapped_expr(func, src_root, den, r_den, &mut mapped);
            }
            PrecondAtom::Shift { shift, width } => {
                let r_sh = mat.materialize(shift)?;
                let (sh_ty, ds) = (mat.dst.nodes[r_sh].ty, static_dom(func, &src_doms, shift));
                if ds.lo < 0 {
                    let z = mat.push_const(sh_ty, 0);
                    guards.push(mat.push_cmp(CmpKind::Ge, r_sh, z));
                }
                let wc = mat.push_const(sh_ty, i64::from(width));
                let ck = if ds.lo >= 0 && ds.hi > i128::from(i64::MAX) {
                    CmpKind::Ult
                } else {
                    CmpKind::Lt
                };
                guards.push(mat.push_cmp(ck, r_sh, wc));
                push_mapped_expr(func, src_root, shift, r_sh, &mut mapped);
            }
            PrecondAtom::NoAddSubOverflow { a, b, ty, is_sub } => {
                let (ra, rb) = (mat.materialize(a)?, mat.materialize(b)?);
                let (da, db, nat) = (
                    static_dom(func, &src_doms, a),
                    static_dom(func, &src_doms, b),
                    ty.natural_domain(),
                );
                if ty.is_unsigned() && is_sub {
                    guards.push(mat.push_cmp(CmpKind::Uge, ra, rb));
                } else if ty.is_unsigned() {
                    emit_unsigned_add_guard(&mut mat, (ra, rb), (da, db), ty, &mut guards);
                } else if let Some(c) = db.is_const() {
                    let (lo, hi) = if is_sub {
                        (
                            nat.lo.saturating_add(c).max(nat.lo),
                            nat.hi.saturating_add(c).min(nat.hi),
                        )
                    } else {
                        (
                            nat.lo.saturating_sub(c).max(nat.lo),
                            nat.hi.saturating_sub(c).min(nat.hi),
                        )
                    };
                    if lo > nat.lo {
                        let c_lo = mat.push_const(ty, lo as i64);
                        guards.push(mat.push_cmp(CmpKind::Ge, ra, c_lo));
                    }
                    if hi < nat.hi {
                        let c_hi = mat.push_const(ty, hi as i64);
                        guards.push(mat.push_cmp(CmpKind::Le, ra, c_hi));
                    }
                } else if da.lo >= 0 && db.lo >= 0 && !is_sub {
                    let ch = mat.push_const(ty, (nat.hi / 2) as i64);
                    guards.extend([
                        mat.push_cmp(CmpKind::Le, ra, ch),
                        mat.push_cmp(CmpKind::Le, rb, ch),
                    ]);
                } else {
                    guards.push(emit_signed_box_guard(&mut mat, (ra, rb), ty, is_sub));
                    ovf_s.push(OvfSplitSpec {
                        a_root: ra,
                        b_root: rb,
                        ty,
                        is_sub,
                    });
                }
                push_mapped_expr(func, src_root, a, ra, &mut mapped);
                push_mapped_expr(func, src_root, b, rb, &mut mapped);
            }
            PrecondAtom::NoMulOverflow { a, b, ty } => {
                let (ra, rb) = (mat.materialize(a)?, mat.materialize(b)?);
                let (da, db) = (
                    static_dom(func, &src_doms, a),
                    static_dom(func, &src_doms, b),
                );
                emit_mul_guard(&mut mat, (ra, rb), (da, db), ty, &mut guards, &mut mul_s)?;
                push_mapped_expr(func, src_root, a, ra, &mut mapped);
                push_mapped_expr(func, src_root, b, rb, &mut mapped);
            }
            PrecondAtom::NotMin { val, ty } => {
                let rv = mat.materialize(val)?;
                let cm = mat.push_const(ty, i64::try_from(ty.natural_domain().lo).map_err(|_| ())?);
                guards.push(mat.push_cmp(CmpKind::Ne, rv, cm));
                push_mapped_expr(func, src_root, val, rv, &mut mapped);
            }
        }
    }
    if guards.is_empty() {
        return Err(());
    }
    let split_count = div_s.len() + ovf_s.len() + mul_s.len();
    if split_count > MAX_INTERVAL_SPLITS {
        return Err(());
    }
    if split_count > 0 {
        let leaf_factor = div_s
            .iter()
            .fold(1usize, |acc, d| {
                acc.saturating_mul(if d.num_root.is_some() { 3 } else { 2 })
            })
            .saturating_mul(3usize.saturating_pow((ovf_s.len() + mul_s.len()) as u32));
        let est_nodes = out
            .nodes
            .len()
            .saturating_add(func.nodes.len().saturating_mul(leaf_factor));
        if est_nodes > MAX_POST_SPLIT_NODES {
            return Err(());
        }
    }
    let guard_count = guards.len();
    let pred_p = and_fold_balanced(&mut out, out_root, &guards);
    let mut gamma_inputs = vec![root_mem];
    let mut root_arg_slot = Vec::new();
    for (idx, _) in func.regions[src_root].arguments.iter().enumerate() {
        root_arg_slot.push(gamma_inputs.len());
        gamma_inputs.push(out.regions[out_root].arguments[idx]);
    }
    let mut extra_slots = Vec::new();
    for &(orig_id, root_id) in pass_conds.iter().chain(mapped.iter()) {
        let slot = gamma_inputs
            .iter()
            .position(|&x| x == root_id)
            .unwrap_or_else(|| {
                gamma_inputs.push(root_id);
                gamma_inputs.len() - 1
            });
        extra_slots.push((orig_id, slot));
    }
    let mut ensure_split_root = |root_id: NodeId| {
        if !gamma_inputs.contains(&root_id) {
            gamma_inputs.push(root_id);
        }
    };
    for s in &div_s {
        ensure_split_root(s.den_root);
        if let Some(num_root) = s.num_root {
            ensure_split_root(num_root);
        }
    }
    for s in &ovf_s {
        ensure_split_root(s.a_root);
        ensure_split_root(s.b_root);
    }
    for s in &mul_s {
        ensure_split_root(s.a_root);
        ensure_split_root(s.b_root);
    }
    let bail_br = out.new_region(
        out_root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let bail_args: Vec<NodeId> = gamma_inputs
        .iter()
        .map(|&i| out.add_region_arg(bail_br, out.nodes[i].ty, None))
        .collect();
    push_bailout_body(&mut out, bail_br, bail_args[0], &func.return_tys);

    let ok_br = out.new_region(
        out_root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let ok_args: Vec<NodeId> = gamma_inputs
        .iter()
        .map(|&i| out.add_region_arg(ok_br, out.nodes[i].ty, None))
        .collect();
    let mut ok_map: BTreeMap<NodeId, NodeId> = func.regions[src_root]
        .arguments
        .iter()
        .enumerate()
        .map(|(i, &a)| (a, ok_args[root_arg_slot[i]]))
        .collect();
    for (orig_id, slot) in extra_slots {
        ok_map.insert(orig_id, ok_args[slot]);
    }
    let env = SplitEnv {
        src: func,
        src_root,
        mem_id: ok_args[0],
        body_map: ok_map,
        root_to_cur: gamma_inputs
            .iter()
            .copied()
            .zip(ok_args.iter().copied())
            .collect(),
    };
    if div_s.is_empty() && ovf_s.is_empty() && mul_s.is_empty() {
        clone_region_into(func, src_root, &mut out, ok_br, &env.body_map);
    } else {
        emit_interval_split_body(&mut out, ok_br, env, &div_s, &ovf_s, &mul_s)?;
    }
    let g = out.push_node(
        out_root,
        func.return_tys.first().copied().unwrap_or(ElemTy::I64),
        Op::Gamma {
            pred: pred_p,
            inputs: gamma_inputs,
            branches: vec![bail_br, ok_br],
            output_tys: func.return_tys.clone(),
        },
    );
    let results = func
        .return_tys
        .iter()
        .enumerate()
        .map(|(index, &ty)| out.push_node(out_root, ty, Op::Project { owner: g, index }))
        .collect();
    out.set_results(out_root, results);
    Ok((out, guard_count))
}

fn emit_unsigned_add_guard(
    mat: &mut RootMatCtx<'_>,
    (ra, rb): (NodeId, NodeId),
    (da, db): (ValueDomain, ValueDomain),
    ty: ElemTy,
    guards: &mut Vec<NodeId>,
) {
    let nat = ty.natural_domain();
    let single = if let Some(c) = db.is_const().filter(|&v| v > 0 && v <= nat.hi) {
        Some((ra, nat.hi - c))
    } else if let Some(c) = da.is_const().filter(|&v| v > 0 && v <= nat.hi) {
        Some((rb, nat.hi - c))
    } else if da.hi <= nat.hi / 2 {
        Some((rb, nat.hi - da.hi))
    } else if db.hi <= nat.hi / 2 {
        Some((ra, nat.hi - db.hi))
    } else {
        None
    };
    if let Some((rx, lim)) = single {
        let ch = mat.push_const(ty, (lim as u64) as i64);
        guards.push(mat.push_cmp(CmpKind::Ule, rx, ch));
    } else {
        let ch = mat.push_const(ty, ((nat.hi / 2) as u64) as i64);
        guards.extend([
            mat.push_cmp(CmpKind::Ule, ra, ch),
            mat.push_cmp(CmpKind::Ule, rb, ch),
        ]);
    }
}

pub(super) fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut rem = n;
    let mut res = 0u128;
    let mut bit = 1u128 << ((127 - n.leading_zeros()) & !1);
    while bit != 0 {
        let trial = res + bit;
        if rem >= trial {
            rem -= trial;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    res
}

fn emit_const_factor_mul_guard(
    mat: &mut RootMatCtx<'_>,
    rx: NodeId,
    dx: ValueDomain,
    c: i128,
    ty: ElemTy,
    guards: &mut Vec<NodeId>,
) {
    let nat = ty.natural_domain();
    if ty.is_unsigned() {
        let hi = nat.hi / c;
        if dx.hi > hi {
            let ch = mat.push_const(ty, (hi as u64) as i64);
            guards.push(mat.push_cmp(CmpKind::Ule, rx, ch));
        }
        return;
    }
    let (lo, hi) = if c > 0 {
        ((nat.lo / c).max(nat.lo), (nat.hi / c).min(nat.hi))
    } else {
        ((nat.hi / c).max(nat.lo), (nat.lo / c).min(nat.hi))
    };
    if dx.lo < lo {
        let cl = mat.push_const(ty, lo as i64);
        guards.push(mat.push_cmp(CmpKind::Ge, rx, cl));
    }
    if dx.hi > hi {
        let ch = mat.push_const(ty, hi as i64);
        guards.push(mat.push_cmp(CmpKind::Le, rx, ch));
    }
}

fn try_emit_bounded_mul_guard(
    mat: &mut RootMatCtx<'_>,
    rx: NodeId,
    dx: ValueDomain,
    d_self: ValueDomain,
    s: i128,
    nat_hi: i128,
    ty: ElemTy,
    guards: &mut Vec<NodeId>,
) -> bool {
    let max_abs = d_self.lo.abs().max(d_self.hi.abs());
    if max_abs <= 0 || max_abs > s {
        return false;
    }
    let lim = nat_hi / max_abs;
    if ty.is_unsigned() {
        let ch = mat.push_const(ty, (lim as u64) as i64);
        guards.push(mat.push_cmp(CmpKind::Ule, rx, ch));
    } else {
        let (cl, ch) = (
            mat.push_const(ty, (-lim) as i64),
            mat.push_const(ty, lim as i64),
        );
        if dx.lo < -lim {
            guards.push(mat.push_cmp(CmpKind::Ge, rx, cl));
        }
        if dx.hi > lim {
            guards.push(mat.push_cmp(CmpKind::Le, rx, ch));
        }
    }
    true
}

fn emit_mul_guard(
    mat: &mut RootMatCtx<'_>,
    (ra, rb): (NodeId, NodeId),
    (da, db): (ValueDomain, ValueDomain),
    ty: ElemTy,
    guards: &mut Vec<NodeId>,
    mul_splits: &mut Vec<MulSplitSpec>,
) -> Result<(), ()> {
    let nat = ty.natural_domain();
    for (rx, dx, dc) in [(ra, da, db), (rb, db, da)] {
        if let Some(c) = dc.is_const() {
            if c != 0 {
                emit_const_factor_mul_guard(mat, rx, dx, c, ty, guards);
            }
            return Ok(());
        }
    }
    let s = isqrt_u128(nat.hi as u128) as i128;
    let bound = i64::try_from(s).map_err(|_| ())?;
    if try_emit_bounded_mul_guard(mat, rb, db, da, s, nat.hi, ty, guards)
        || try_emit_bounded_mul_guard(mat, ra, da, db, s, nat.hi, ty, guards)
    {
        return Ok(());
    }
    let z = mat.push_const(ty, 0);
    let (a0, b0) = (
        mat.push_cmp(CmpKind::Eq, ra, z),
        mat.push_cmp(CmpKind::Eq, rb, z),
    );
    let ch = mat.push_const(ty, bound);
    let box_c = if ty.is_unsigned() {
        let (al, bl) = (
            mat.push_cmp(CmpKind::Ule, ra, ch),
            mat.push_cmp(CmpKind::Ule, rb, ch),
        );
        mat.push_and(al, bl)
    } else {
        let cl = mat.push_const(ty, -bound);
        let (ag, al) = (
            mat.push_cmp(CmpKind::Ge, ra, cl),
            mat.push_cmp(CmpKind::Le, ra, ch),
        );
        let (bg, bl) = (
            mat.push_cmp(CmpKind::Ge, rb, cl),
            mat.push_cmp(CmpKind::Le, rb, ch),
        );
        let (aa, bb) = (mat.push_and(ag, al), mat.push_and(bg, bl));
        mat.push_and(aa, bb)
    };
    let zor = mat.push_or(a0, b0);
    guards.push(mat.push_or(zor, box_c));
    mul_splits.push(MulSplitSpec {
        a_root: ra,
        b_root: rb,
        ty,
        bound,
    });
    Ok(())
}

fn emit_signed_box_guard(
    mat: &mut RootMatCtx<'_>,
    (ra, rb): (NodeId, NodeId),
    ty: ElemTy,
    is_sub: bool,
) -> NodeId {
    let nat = ty.natural_domain();
    let (z, cl, ch) = (
        mat.push_const(ty, 0),
        mat.push_const(ty, (nat.lo / 2) as i64),
        mat.push_const(ty, (nat.hi / 2) as i64),
    );
    let (ag0, al0) = (
        mat.push_cmp(CmpKind::Ge, ra, z),
        mat.push_cmp(CmpKind::Lt, ra, z),
    );
    let (bg0, bl0) = (
        mat.push_cmp(CmpKind::Ge, rb, z),
        mat.push_cmp(CmpKind::Lt, rb, z),
    );
    let (q1, q2) = if is_sub {
        (mat.push_and(ag0, bg0), mat.push_and(al0, bl0))
    } else {
        (mat.push_and(ag0, bl0), mat.push_and(al0, bg0))
    };
    let (al, ah) = (
        mat.push_cmp(CmpKind::Ge, ra, cl),
        mat.push_cmp(CmpKind::Le, ra, ch),
    );
    let (bl, bh) = (
        mat.push_cmp(CmpKind::Ge, rb, cl),
        mat.push_cmp(CmpKind::Le, rb, ch),
    );
    let (am, bm) = (mat.push_and(al, ah), mat.push_and(bl, bh));
    let mid = mat.push_and(am, bm);
    let q12 = mat.push_or(q1, q2);
    mat.push_or(q12, mid)
}

#[cfg(test)]
mod tests {
    use super::isqrt_u128;

    fn assert_isqrt_exact(n: u128, expected: u128) {
        let r = isqrt_u128(n);
        assert_eq!(r, expected, "isqrt_u128({n})");
        assert!(r.checked_mul(r).is_some_and(|sq| sq <= n));
        if let Some(rp1) = r.checked_add(1) {
            if let Some(sq1) = rp1.checked_mul(rp1) {
                assert!(n < sq1);
            }
        }
    }

    #[test]
    fn isqrt_u128_boundary_exact() {
        assert_isqrt_exact(0, 0);
        assert_isqrt_exact(1, 1);
        assert_isqrt_exact(2, 1);
        assert_isqrt_exact(3, 1);
        assert_isqrt_exact(4, 2);
        assert_isqrt_exact(u128::from(u64::MAX), u128::from(u32::MAX));
        assert_isqrt_exact(u128::MAX, u128::from(u64::MAX));
        assert_ne!(isqrt_u128(10_000), isqrt_u128(9_999));

        for shift in 1..64u32 {
            let k = 1u128 << shift;
            let sq = k * k;
            assert_isqrt_exact(sq - 1, k - 1);
            assert_isqrt_exact(sq, k);
            assert_isqrt_exact(sq + 1, k);
        }
        let max_k = u128::from(u64::MAX);
        let max_sq = max_k * max_k;
        assert_isqrt_exact(max_sq - 1, max_k - 1);
        assert_isqrt_exact(max_sq, max_k);
        assert_isqrt_exact(max_sq + 1, max_k);
        for k in [
            3u128,
            17,
            65_535,
            65_537,
            u128::from(u32::MAX),
            u128::from(u32::MAX) + 1,
            0x0123_4567_89AB_CDEF,
        ] {
            let sq = k * k;
            assert_isqrt_exact(sq - 1, k - 1);
            assert_isqrt_exact(sq, k);
            assert_isqrt_exact(sq + 1, k);
        }
    }
}
