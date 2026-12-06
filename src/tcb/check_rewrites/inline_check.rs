use std::collections::{BTreeMap, BTreeSet};

use super::{ensure as chk, fail_rewrite};
use crate::ir::closed_loop::function_structural_hash as fhash;
use crate::ir::host_effect::fnv1a_u16;
use crate::ir::rvsdg::node_mem_input as mem_in;
use crate::ir::witness::{PureCalleeSiteRef, remap_op_struct};
use crate::ir::{ElemTy::MemToken as Mt, *};

type Res<T> = Result<T, DangerSignal>;

fn traces_to_buf(f: &Function, mut c: NodeId, exp: u8) -> bool {
    let mut ops = Vec::new();
    for _ in 0..16 {
        let (r, i) = match f.nodes.get(c).map(|n| &n.op) {
            Some(Op::BufPtr(b)) => return *b == exp,
            Some(Op::RegionArg { region, index }) => (*region, *index),
            _ => return false,
        };
        if r == f.root_region {
            return f.params.get(i).and_then(|p| p.buf) == Some(exp);
        }
        let reg = f.regions.get(r);
        let ok = reg.is_some_and(|x| x.results.get(i + 1) == Some(&c));
        let (pn, slot) = match reg.map(|x| x.kind) {
            Some(RegionKind::GammaBranch { gamma_node: g, .. }) => (g, i + 1),
            Some(RegionKind::ThetaBody { theta_node: t }) if ok => (t, i),
            _ => return false,
        };
        ops.clear();
        f.nodes[pn].op.operands(&mut ops);
        c = *ops.get(slot).unwrap_or(&usize::MAX);
    }
    false
}

fn verify_bmap(g: &Function, o: &Function, bm: &[(u8, u8)], bn: NodeId) -> Res<Vec<u8>> {
    chk(bm.len() == g.bufs.len(), bn, "buf_map len")?;
    let (mut bmap, mna) = (vec![None; g.bufs.len()], BufAccess::MutNoAlias);
    for &(gb, fb) in bm {
        let (gi, fi) = (usize::from(gb), usize::from(fb));
        let ok = gi < g.bufs.len() && fi < o.bufs.len() && bmap[gi].is_none();
        chk(ok && g.bufs[gi].elem_ty == o.bufs[fi].elem_ty, bn, "buf ty")?;
        let mok = g.bufs[gi].access != mna || o.bufs[fi].access == mna;
        chk(mok, bn, "MutNoAlias lost")?;
        bmap[gi] = Some(fb);
    }
    let m: Vec<u8> = bmap.into_iter().map(Option::unwrap).collect();
    let is_m = |gi: usize, fi: usize| g.bufs[gi].access == mna || o.bufs[fi].access == mna;
    for i in 0..m.len() {
        for j in (i + 1)..m.len() {
            let (bi, bj) = (usize::from(m[i]), usize::from(m[j]));
            let (mi, mj, obi, obj) = (is_m(i, bi), is_m(j, bj), &o.bufs[bi], &o.bufs[bj]);
            let dis = !(mi || mj) || (bi != bj && obi.alias_group != obj.alias_group);
            let t0 = MemSliceToken::from_buf_decl(obi, mi);
            let t1 = MemSliceToken::from_buf_decl(obj, mj);
            chk(effects_commute(t0, t1) && dis, bn, "aliased MutNoAlias")?;
        }
    }
    Ok(m)
}

fn site_ret(g: &Function, s: &PureCalleeSiteRef<'_>, mem: bool) -> Option<NodeId> {
    if mem || g.return_tys.is_empty() {
        return Some(s.mem_out);
    }
    let r = *g.regions[g.root_region].results.first()?;
    s.node_map.iter().find(|x| x.0 == r).map(|x| x.1)
}

/// Verifies `PureDagInline` via full `O(|V_g|)` structural isomorphism and disjoint `MutNoAlias` `buf_map`.
pub fn verify_pure_dag_inline_step(
    in_mod: &RvsdgModule,
    in_func: &Function,
    opt: &Function,
    step: &RewriteStep,
) -> Result<(), DangerSignal> {
    use Op::*;
    let (bn, fns, sc) = (step.before_node, &in_mod.functions, &step.side_conditions);
    let err = |m| fail_rewrite(bn, m);
    chk(step.axiom == AxiomId::PureDagInline, bn, "bad axiom")?;
    let Op::HostEffect { op_tag, .. } = &in_func.nodes[bn].op else {
        return Err(err("host"));
    };
    let sites: Vec<_> = sc.iter().filter_map(|s| s.as_pure_callee_site()).collect();
    let eq_f = |f: &Function| std::ptr::eq(f, in_func) || f.name == in_func.name;
    let cf = fns.iter().position(eq_f);
    let ok_s = !sites.is_empty() && sites.iter().all(|s| cf != Some(s.callee_fid));
    chk(ok_s, bn, "sites")?;
    let g0 = fns.get(sites[0].callee_fid).ok_or_else(|| err("g0"))?;
    fn tag_ok(n: &str, t: u16) -> bool {
        fnv1a_u16(n) == t
            || n.rsplit("::")
                .next()
                .is_some_and(|s| s != n && fnv1a_u16(s) == t)
    }
    chk(tag_ok(&g0.name, *op_tag), bn, "tag")?;
    let is_mem = |id: NodeId| opt.nodes.get(id).is_some_and(|n| n.ty == Mt);
    let mut stack = vec![(0usize, BTreeSet::from_iter(cf), 1usize)];
    while let Some((idx, mut seen, depth)) = stack.pop() {
        let s = &sites[idx];
        chk(depth <= 8 && seen.insert(s.callee_fid), bn, "cycle/depth")?;
        let g = fns.get(s.callee_fid).ok_or_else(|| err("g"))?;
        let rr = g.root_region;
        let h_ok = s.callee_hash == fhash(g) && usize::from(s.arg_count) == g.params.len();
        let (mi, mo) = (s.mem_in, s.mem_out);
        let m_ok = usize::from(s.buf_count) == g.bufs.len() && is_mem(mi) && is_mem(mo);
        let r_ok = opt.regions.get(s.target_region).is_some() && s.node_map.len() == g.nodes.len();
        chk(h_ok && m_ok && r_ok, bn, "meta")?;
        let bmap = verify_bmap(g, opt, s.buf_map, bn)?;
        let (mut phi, mut inj) = (vec![None; g.nodes.len()], BTreeSet::new());
        for &(gn, an) in s.node_map {
            let ok = gn < g.nodes.len() && an < opt.nodes.len() && phi[gn].is_none();
            chk(ok, bn, "nmap")?;
            let r_arg = matches!(g.nodes[gn].op, Op::RegionArg { region, .. } if region == rr);
            let skip = r_arg || matches!(g.nodes[gn].op, Op::MemInit | Op::HostEffect { .. });
            chk(skip || inj.insert(an), an, "inj")?;
            phi[gn] = Some(an);
        }
        for (pi, &aid) in g.regions[rr].arguments.iter().enumerate() {
            let an = phi[aid].ok_or_else(|| err("arg"))?;
            let pb = g.params[pi].buf;
            let bok = pb.is_none_or(|b| traces_to_buf(opt, an, bmap[usize::from(b)]));
            chk(opt.nodes[an].ty == g.nodes[aid].ty && bok, an, "arg")?;
        }
        let mut rmap = BTreeMap::from([(rr, s.target_region)]);
        let (mut work, mut wr) = (vec![rr], BTreeSet::new());
        while let Some(gr) = work.pop() {
            let (or, greg, oreg) = (rmap[&gr], &g.regions[gr], &opt.regions[rmap[&gr]]);
            if gr != rr {
                let (ga, oa) = (&greg.arguments, &oreg.arguments);
                let eq_p = |a: &[NodeId], b: &[NodeId]| {
                    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| phi[x] == Some(y))
                };
                let (gr, or_) = (&greg.results, &oreg.results);
                chk(eq_p(ga, oa) && eq_p(gr, or_), bn, "subreg")?;
                let eq_t = (0..ga.len()).all(|i| g.nodes[ga[i]].ty == opt.nodes[oa[i]].ty);
                chk(eq_t, bn, "subreg")?;
            }
            let mut dis = BTreeMap::<NodeId, (u16, NodeId, NodeId)>::new();
            for &gn in &greg.nodes {
                let (v, an) = (&g.nodes[gn], phi[gn].unwrap());
                let a = &opt.nodes[an];
                let lin = v.ty != Mt || mem_in(&v.op).is_none_or(|m| wr.insert(m));
                chk(lin, gn, "mem")?;
                let forb = matches!(v.op, Alloc { .. } | Free { .. } | CheckGen { .. });
                chk(!forb, bn, "forbid")?;
                if matches!(v.op, Op::MemInit) {
                    chk(an == mi, an, "mem_in")?;
                    continue;
                }
                if let Op::HostEffect { mem, op_tag, args } = &v.op {
                    if v.ty.is_mem_token()
                        && args.len() == 1
                        && let Some(&(t, m, m_out)) = dis.get(&args[0])
                        && (t, m) == (*op_tag, *mem)
                    {
                        chk(an == m_out, an, "comp")?;
                        continue;
                    }
                    let ok_sub = |&i: &usize| {
                        phi[*mem] == Some(sites[i].mem_in)
                            && tag_ok(&fns[sites[i].callee_fid].name, *op_tag)
                    };
                    let sub_i = ((idx + 1)..sites.len()).find(ok_sub);
                    let sub = sub_i.ok_or_else(|| err("host"))?;
                    let sr = site_ret(&fns[sites[sub].callee_fid], &sites[sub], false);
                    chk(sr == Some(an), an, "sret")?;
                    dis.insert(gn, (*op_tag, *mem, sites[sub].mem_out));
                    stack.push((sub, seen.clone(), depth + 1));
                    continue;
                }
                let attr = (a.region, a.ty, a.checked_overflow) == (or, v.ty, v.checked_overflow);
                chk(attr, an, "attr")?;
                if let (Gamma { branches: gb, .. }, Gamma { branches: ab, .. }) = (&v.op, &a.op) {
                    chk(gb.len() == ab.len(), an, "glen")?;
                    rmap.extend(gb.iter().copied().zip(ab.iter().copied()));
                    work.extend_from_slice(gb);
                } else if let (Theta { body: gb, .. }, Theta { body: ab, .. }) = (&v.op, &a.op) {
                    rmap.insert(*gb, *ab);
                    work.push(*gb);
                }
                let op_m = remap_op_struct(&v.op, &phi, &bmap, &rmap);
                chk(op_m.as_ref() == Some(&a.op), an, "op")?;
            }
        }
        let lm = g.regions[rr].nodes.iter().rfind(|&&i| g.nodes[i].ty == Mt);
        chk(lm.map_or(mi == mo, |&i| phi[i] == Some(mo)), bn, "mem_out")?;
    }
    let ret = site_ret(g0, &sites[0], in_func.nodes[bn].ty == Mt);
    chk(ret == Some(step.after_node), step.after_node, "ret")
}
