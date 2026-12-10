//! Natural-loop, post-dominator (`ipdom`), and sub-CFG liveness analysis over MIR blocks.

use std::collections::{BTreeMap, BTreeSet};

use super::lower::MirCtx;
use super::{MirBlock, MirFn, MirOperand, MirPlace, MirProj, MirRvalue, MirStmt, MirTerm, MirTy};

#[derive(Clone, Debug)]
pub(super) struct NaturalLoop {
    pub(super) header: usize,
    pub(super) body: BTreeSet<usize>,
    pub(super) exits: Vec<usize>,
}

#[inline]
fn bit_get(bits: &[u64], idx: usize) -> bool {
    (bits[idx >> 6] & (1u64 << (idx & 63))) != 0
}

#[inline]
fn bit_set(bits: &mut [u64], idx: usize) {
    bits[idx >> 6] |= 1u64 << (idx & 63);
}

fn solve_bitset_meet(
    n: usize,
    words: usize,
    order: &[usize],
    adj: &[Vec<usize>],
    is_seed: impl Fn(usize) -> bool,
    valid_adj: impl Fn(usize) -> bool,
    all_reach: &[u64],
) -> Vec<u64> {
    let mut table = vec![0u64; n * words];
    for &b in order {
        let row = &mut table[b * words..(b + 1) * words];
        if is_seed(b) {
            bit_set(row, b);
        } else {
            row.copy_from_slice(all_reach);
        }
    }
    let mut next_row = vec![0u64; words];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order {
            if is_seed(b) || adj[b].is_empty() {
                continue;
            }
            let mut has_any = false;
            for &p in &adj[b] {
                if !valid_adj(p) {
                    continue;
                }
                let p_row = &table[p * words..(p + 1) * words];
                if !has_any {
                    next_row.copy_from_slice(p_row);
                    has_any = true;
                } else {
                    for (nw, &pw) in next_row.iter_mut().zip(p_row) {
                        *nw &= pw;
                    }
                }
            }
            if has_any {
                bit_set(&mut next_row, b);
                let cur_row = &mut table[b * words..(b + 1) * words];
                if next_row != cur_row {
                    cur_row.copy_from_slice(&next_row);
                    changed = true;
                }
            }
        }
    }
    table
}

pub(super) fn analyze_cfg(
    blocks: &[MirBlock],
) -> (BTreeMap<usize, NaturalLoop>, Vec<Option<usize>>, Vec<usize>) {
    let n = blocks.len();
    let (mut succs, mut preds) = (vec![Vec::new(); n], vec![Vec::new(); n]);
    let is_live = |t: usize| {
        blocks
            .get(t)
            .is_some_and(|b| !b.is_cleanup && !matches!(b.term, MirTerm::Unreachable))
    };
    let mut raw_succs = Vec::new();
    for b in blocks.iter().filter(|b| !b.is_cleanup) {
        raw_succs.clear();
        term_succs(&b.term, &mut raw_succs);
        for &t in &raw_succs {
            if t < n && is_live(t) && !succs[b.id].contains(&t) {
                succs[b.id].push(t);
                preds[t].push(b.id);
            }
        }
    }

    let (mut visited, mut rpo) = (vec![false; n], Vec::new());
    fn dfs(u: usize, succs: &[Vec<usize>], vis: &mut [bool], post: &mut Vec<usize>) {
        if !vis[u] {
            vis[u] = true;
            for &v in &succs[u] {
                dfs(v, succs, vis, post);
            }
            post.push(u);
        }
    }
    if n > 0 {
        dfs(0, &succs, &mut visited, &mut rpo);
    }
    rpo.reverse();

    let words = n.div_ceil(64).max(1);
    let mut all_reach = vec![0u64; words];
    for &b in &rpo {
        bit_set(&mut all_reach, b);
    }
    let dom = solve_bitset_meet(
        n,
        words,
        &rpo,
        &preds,
        |b| b == 0,
        |p| visited[p],
        &all_reach,
    );

    let mut loops: BTreeMap<usize, NaturalLoop> = BTreeMap::new();
    for &u in &rpo {
        let u_dom = &dom[u * words..(u + 1) * words];
        for &h in &succs[u] {
            if !bit_get(u_dom, h) {
                continue;
            }
            let lp = loops.entry(h).or_insert_with(|| NaturalLoop {
                header: h,
                body: BTreeSet::from([h]),
                exits: Vec::new(),
            });
            let mut stack = vec![u];
            while let Some(cur) = stack.pop() {
                if lp.body.insert(cur) {
                    stack.extend(preds[cur].iter().copied().filter(|&p| visited[p]));
                }
            }
        }
    }
    for lp in loops.values_mut() {
        for &b in &lp.body {
            for &s in &succs[b] {
                if !lp.body.contains(&s) && !lp.exits.contains(&s) {
                    lp.exits.push(s);
                }
            }
        }
    }

    let (mut exit_nodes, mut exit_stack) = (vec![false; n], Vec::new());
    for &b in &rpo {
        if succs[b].is_empty()
            || matches!(
                blocks[b].term,
                MirTerm::Return | MirTerm::CallDiverge(_, _, _)
            )
        {
            exit_nodes[b] = true;
            exit_stack.push(b);
        }
    }
    let mut reaches_exit = exit_nodes.clone();
    while let Some(u) = exit_stack.pop() {
        for &p in &preds[u] {
            if visited[p] && !reaches_exit[p] {
                reaches_exit[p] = true;
                exit_stack.push(p);
            }
        }
    }
    for &b in &rpo {
        if !reaches_exit[b] {
            exit_nodes[b] = true;
        }
    }
    let rev_rpo: Vec<usize> = rpo.iter().copied().rev().collect();
    let pdom = solve_bitset_meet(
        n,
        words,
        &rev_rpo,
        &succs,
        |b| exit_nodes[b],
        |_| true,
        &all_reach,
    );

    let mut ipdom = vec![None; n];
    for &b in &rpo {
        let (b_pdom, b_dom) = (
            &pdom[b * words..(b + 1) * words],
            &dom[b * words..(b + 1) * words],
        );
        'words: for (w, &word) in b_pdom.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let cand = (w << 6) + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if cand == b || bit_get(b_dom, cand) {
                    continue;
                }
                let c_pdom = &pdom[cand * words..(cand + 1) * words];
                let closest = (0..words).all(|k| {
                    let mut mask = b_pdom[k];
                    if (b >> 6) == k {
                        mask &= !(1u64 << (b & 63));
                    }
                    if (cand >> 6) == k {
                        mask &= !(1u64 << (cand & 63));
                    }
                    (mask & !c_pdom[k]) == 0
                });
                if closest {
                    ipdom[b] = Some(cand);
                    break 'words;
                }
            }
        }
    }
    (loops, ipdom, preds.iter().map(Vec::len).collect())
}

pub(super) fn find_switch_merge(
    mir_fn: &MirFn,
    ctx: &MirCtx<'_>,
    bb: usize,
    stop_bbs: &BTreeSet<usize>,
) -> Option<(usize, bool)> {
    if let Some(m) = ctx.ipdom.get(bb).copied().flatten()
        && !stop_bbs.contains(&m)
        && !mir_fn.blocks[m].is_cleanup
        && !matches!(mir_fn.blocks[m].term, MirTerm::Unreachable)
    {
        return Some((m, true));
    }
    find_earliest_switch_join(mir_fn, ctx, bb, stop_bbs).map(|m| (m, false))
}

fn can_reach_without_stop(
    mir_fn: &MirFn,
    start: usize,
    target: usize,
    stop_bbs: &BTreeSet<usize>,
) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![start];
    let mut succs = Vec::new();
    while let Some(u) = stack.pop() {
        if u == target {
            return true;
        }
        if stop_bbs.contains(&u) || !seen.insert(u) {
            continue;
        }
        let Some(blk) = mir_fn.blocks.get(u).filter(|b| !b.is_cleanup) else {
            continue;
        };
        succs.clear();
        term_succs(&blk.term, &mut succs);
        stack.extend(succs.iter().copied());
    }
    false
}

fn find_earliest_switch_join(
    mir_fn: &MirFn,
    ctx: &MirCtx<'_>,
    bb: usize,
    stop_bbs: &BTreeSet<usize>,
) -> Option<usize> {
    let MirTerm::SwitchInt(_, targets, otherwise) = &mir_fn.blocks.get(bb)?.term else {
        return None;
    };
    let is_live = |t: usize| {
        mir_fn
            .blocks
            .get(t)
            .is_some_and(|b| !b.is_cleanup && !matches!(b.term, MirTerm::Unreachable))
    };
    let mut roots = Vec::new();
    for &(_, t) in targets {
        if t != bb && !stop_bbs.contains(&t) && is_live(t) && !roots.contains(&t) {
            roots.push(t);
        }
    }
    if *otherwise != bb
        && !stop_bbs.contains(otherwise)
        && is_live(*otherwise)
        && !roots.contains(otherwise)
    {
        roots.push(*otherwise);
    }
    if roots.len() < 2 || roots.len() > 64 || mir_fn.blocks.len() > 512 {
        return None;
    }

    let n = mir_fn.blocks.len();
    let mut reach_count = vec![0usize; n];
    let mut max_dist = vec![0usize; n];
    let mut sum_dist = vec![0usize; n];
    let mut rev_edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut normal_seed = Vec::new();
    let mut succs = Vec::new();

    for &root in &roots {
        let mut dists = vec![usize::MAX; n];
        let mut queue = std::collections::VecDeque::new();
        dists[root] = 0;
        queue.push_back(root);
        while let Some(u) = queue.pop_front() {
            let d = dists[u];
            reach_count[u] += 1;
            max_dist[u] = max_dist[u].max(d);
            sum_dist[u] += d;
            let blk = &mir_fn.blocks[u];
            if matches!(blk.term, MirTerm::Return) {
                normal_seed.push(u);
            }
            succs.clear();
            term_succs(&blk.term, &mut succs);
            for &s in &succs {
                if stop_bbs.contains(&s) {
                    normal_seed.push(u);
                } else if s != bb && s < n && is_live(s) {
                    rev_edges[s].push(u);
                    if dists[s] == usize::MAX {
                        dists[s] = d + 1;
                        queue.push_back(s);
                    }
                }
            }
        }
    }

    let mut reaches_normal = vec![false; n];
    for s in normal_seed {
        if !reaches_normal[s] {
            reaches_normal[s] = true;
            let mut stack = vec![s];
            while let Some(v) = stack.pop() {
                for &p in &rev_edges[v] {
                    if !reaches_normal[p] {
                        reaches_normal[p] = true;
                        stack.push(p);
                    }
                }
            }
        }
    }

    let mut best: Option<(usize, usize, usize, usize)> = None; // (reach, neg_max_d, neg_sum_d, node)
    for c in 0..n {
        if c == bb || stop_bbs.contains(&c) || reach_count[c] < 2 || !reaches_normal[c] {
            continue;
        }
        if ctx
            .loops
            .values()
            .any(|lp| lp.header != c && lp.body.contains(&c) && !lp.body.contains(&bb))
        {
            continue;
        }
        if can_reach_without_stop(mir_fn, c, bb, stop_bbs) {
            continue;
        }
        let better = match best {
            None => true,
            Some((br, bmd, bsd, bnode)) => {
                (
                    reach_count[c],
                    usize::MAX - max_dist[c],
                    usize::MAX - sum_dist[c],
                    usize::MAX - c,
                ) > (br, bmd, bsd, bnode)
            }
        };
        if better {
            best = Some((
                reach_count[c],
                usize::MAX - max_dist[c],
                usize::MAX - sum_dist[c],
                usize::MAX - c,
            ));
        }
    }
    best.map(|(_, _, _, inv_c)| usize::MAX - inv_c)
}

fn walk_subcfg<'a>(
    mir_fn: &'a MirFn,
    start: usize,
    stop: &BTreeSet<usize>,
    mut on_stop: impl FnMut(usize),
    mut on_block: impl FnMut(usize, &'a MirBlock),
) {
    let (mut seen, mut stack, mut succs) = (BTreeSet::new(), vec![start], Vec::new());
    while let Some(bb) = stack.pop() {
        if stop.contains(&bb) {
            on_stop(bb);
            continue;
        }
        let Some(b) = mir_fn
            .blocks
            .get(bb)
            .filter(|b| !b.is_cleanup && seen.insert(bb))
        else {
            continue;
        };
        on_block(bb, b);
        succs.clear();
        term_succs(&b.term, &mut succs);
        stack.extend(succs.iter().copied());
    }
}

pub(super) fn collect_assigned_locals_in_subcfg(
    mir_fn: &MirFn,
    start: usize,
    stop: &BTreeSet<usize>,
) -> BTreeSet<usize> {
    let mut locals = BTreeSet::new();
    walk_subcfg(
        mir_fn,
        start,
        stop,
        |_| {},
        |_, b| {
            for s in &b.stmts {
                if let MirStmt::Assign(p, _) = s
                    && !p.projs.iter().any(|pr| matches!(pr, MirProj::Index(_)))
                    && p.local < mir_fn.locals.len()
                {
                    locals.insert(p.local);
                }
            }
            if let MirTerm::Call(_, args, dest, _) = &b.term {
                if dest.local < mir_fn.locals.len() {
                    locals.insert(dest.local);
                }
                for a in args {
                    if let MirOperand::Copy(p) | MirOperand::Move(p) = a
                        && mir_fn.locals.get(p.local).is_some_and(|d| {
                            matches!(
                                d.ty,
                                MirTy::Ref(true, _, _, _)
                                    | MirTy::NonScalarRef(true, _, _)
                                    | MirTy::PtrTo(true, _)
                            )
                        })
                    {
                        locals.insert(p.local);
                    }
                }
            }
        },
    );
    locals
}

fn collect_place_locals(place: &MirPlace, out: &mut impl FnMut(usize)) {
    out(place.local);
    for pr in &place.projs {
        if let MirProj::Index(idx) = pr {
            out(*idx);
        }
    }
}

fn collect_operand_locals(op: &MirOperand, out: &mut impl FnMut(usize)) {
    if let MirOperand::Copy(p) | MirOperand::Move(p) = op {
        collect_place_locals(p, out);
    }
}

fn visit_rvalue_reads(rval: &MirRvalue, out: &mut impl FnMut(usize)) {
    match rval {
        MirRvalue::Use(op)
        | MirRvalue::UnaryNeg(op)
        | MirRvalue::UnaryNot(op)
        | MirRvalue::Cast(op, _)
        | MirRvalue::Transmute(op, _)
        | MirRvalue::PtrMetadata(op)
        | MirRvalue::RangeToAgg(op, _)
        | MirRvalue::RangeFromAgg(op, _)
        | MirRvalue::RepeatAgg(op, _) => collect_operand_locals(op, out),
        MirRvalue::Binary(_, a, b) | MirRvalue::RangeAgg(a, b, _) => {
            collect_operand_locals(a, out);
            collect_operand_locals(b, out);
        }
        MirRvalue::Discriminant(p) | MirRvalue::Ref(p) => collect_place_locals(p, out),
        MirRvalue::TupleAgg(ops) | MirRvalue::AdtAgg(_, ops, _) => {
            for op in ops {
                collect_operand_locals(op, out);
            }
        }
    }
}

fn term_succs(term: &MirTerm, out: &mut Vec<usize>) {
    match term {
        MirTerm::Goto(t)
        | MirTerm::Assert(_, _, _, t)
        | MirTerm::Call(_, _, _, t)
        | MirTerm::Drop(_, t) => out.push(*t),
        MirTerm::SwitchInt(_, targets, otherwise) => {
            out.extend(targets.iter().map(|&(_, t)| t));
            out.push(*otherwise);
        }
        MirTerm::Return | MirTerm::Unreachable | MirTerm::CallDiverge(_, _, _) => {}
    }
}

fn visit_term_reads(mir_fn: &MirFn, term: &MirTerm, out: &mut impl FnMut(usize)) {
    match term {
        MirTerm::Assert(op, _, _, _) | MirTerm::SwitchInt(op, _, _) => {
            collect_operand_locals(op, out);
        }
        MirTerm::Call(_, args, _, _) | MirTerm::CallDiverge(_, args, _) => {
            for a in args {
                collect_operand_locals(a, out);
            }
        }
        MirTerm::Drop(place, _) => collect_place_locals(place, out),
        MirTerm::Return
            if mir_fn
                .locals
                .first()
                .is_some_and(|l| !matches!(l.ty, MirTy::Unit)) =>
        {
            out(0)
        }
        MirTerm::Return | MirTerm::Goto(_) | MirTerm::Unreachable => {}
    }
}

pub(super) fn collect_read_locals_in_subcfg(
    mir_fn: &MirFn,
    start: usize,
    stop: &BTreeSet<usize>,
) -> BTreeSet<usize> {
    let mut reads = BTreeSet::new();
    walk_subcfg(
        mir_fn,
        start,
        stop,
        |_| {},
        |_, b| {
            let mut push = |l| {
                reads.insert(l);
            };
            for s in &b.stmts {
                if let MirStmt::Assign(place, rval) = s {
                    if !place.projs.is_empty() {
                        collect_place_locals(place, &mut push);
                    }
                    visit_rvalue_reads(rval, &mut push);
                }
            }
            visit_term_reads(mir_fn, &b.term, &mut push);
        },
    );
    reads
}

pub(super) fn collect_upward_exposed_reads(
    mir_fn: &MirFn,
    start: usize,
    stop: &BTreeSet<usize>,
) -> BTreeSet<usize> {
    let (mut order, mut block_to_idx) = (Vec::new(), BTreeMap::new());
    walk_subcfg(
        mir_fn,
        start,
        stop,
        |_| {},
        |bb, _| {
            block_to_idx.insert(bb, order.len());
            order.push(bb);
        },
    );
    if order.is_empty() {
        return BTreeSet::new();
    }
    let n = order.len();
    let (mut up_use, mut must_kill, mut succs, mut sbuf) = (
        vec![BTreeSet::new(); n],
        vec![BTreeSet::new(); n],
        vec![Vec::new(); n],
        Vec::new(),
    );
    for (idx, &bb) in order.iter().enumerate() {
        let (b, kill, uses) = (&mir_fn.blocks[bb], &mut must_kill[idx], &mut up_use[idx]);
        let record = |l: usize, kill: &BTreeSet<usize>, uses: &mut BTreeSet<usize>| {
            if !kill.contains(&l) {
                uses.insert(l);
            }
        };
        for s in &b.stmts {
            match s {
                MirStmt::StorageLive(l) => {
                    kill.insert(*l);
                }
                MirStmt::StorageDead(_) => {}
                MirStmt::Assign(place, rval) => {
                    visit_rvalue_reads(rval, &mut |l| record(l, kill, uses));
                    if !place.projs.is_empty() {
                        collect_place_locals(place, &mut |l| record(l, kill, uses));
                    } else {
                        kill.insert(place.local);
                    }
                }
            }
        }
        visit_term_reads(mir_fn, &b.term, &mut |l| record(l, kill, uses));
        if let MirTerm::Call(_, _, dest, _) = &b.term {
            if !dest.projs.is_empty() {
                collect_place_locals(dest, &mut |l| record(l, kill, uses));
            } else {
                kill.insert(dest.local);
            }
        }
        sbuf.clear();
        term_succs(&b.term, &mut sbuf);
        succs[idx].extend(sbuf.iter().filter_map(|s| block_to_idx.get(s).copied()));
    }
    let (mut live_in, mut changed) = (up_use.clone(), true);
    while changed {
        changed = false;
        for idx in (0..n).rev() {
            let mut next_in = up_use[idx].clone();
            for &si in &succs[idx] {
                next_in.extend(
                    live_in[si]
                        .iter()
                        .copied()
                        .filter(|l| !must_kill[idx].contains(l)),
                );
            }
            if next_in != live_in[idx] {
                live_in[idx] = next_in;
                changed = true;
            }
        }
    }
    live_in.into_iter().next().unwrap_or_default()
}

pub(super) fn collect_reachable_stops(
    mir_fn: &MirFn,
    start: usize,
    stop: &BTreeSet<usize>,
) -> BTreeSet<usize> {
    let mut reached = BTreeSet::new();
    walk_subcfg(
        mir_fn,
        start,
        stop,
        |bb| {
            reached.insert(bb);
        },
        |_, _| {},
    );
    reached
}
