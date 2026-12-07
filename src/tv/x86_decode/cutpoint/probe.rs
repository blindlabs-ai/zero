//! Concrete evaluation environment generation and shared-base incremental
//! Boolean predicate probing across partition cells.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use crate::tv::fuzz_rvsdg::SplitMix64;
use crate::tv::sexpr::{SExpr, bv_mask, parse_all_sexprs};
use crate::tv::smt2::{TvError, Z3Session, smt_and, smt_or};

use super::eval::{
    DeclInfo, EvalVal, Expr, ScriptData, collect_expr_refs, eval_expr, expr_has_any_op,
    parse_expr_bv_lit,
};
use super::render::{cell_check_cmd, collect_free_syms, ground_array_const, ground_array_splitmix};

const MAX_CELL_BOOL_PROBES: usize = 256;

#[derive(Default)]
pub(super) struct BoolFacts {
    pub atoms: HashMap<usize, bool>,
    pub exprs: HashMap<Expr, bool>,
}

struct BoolCand {
    expr: Expr,
    sym: String,
    atom_idx: Option<usize>,
}

pub(super) fn build_eval_envs(
    script: &ScriptData,
    session: &mut Z3Session,
    extra_guard: Option<&Expr>,
    timeout_ms: u32,
) -> Result<Option<Vec<Vec<EvalVal>>>, TvError> {
    let n = script.decls.len();
    let free_scalars: Vec<usize> = (0..n)
        .filter(|&i| {
            script.defs[i].is_none()
                && !script.decls[i].is_array
                && (script.decls[i].bv_width.is_some_and(|w| w <= 128) || script.decls[i].is_fp32)
        })
        .collect();
    let mut needed = vec![false; n];
    let mut work = Vec::new();
    let mut extra_refs = Vec::new();
    if let Some(g) = extra_guard {
        collect_expr_refs(g, &script.decl_map, &mut extra_refs);
        for r in extra_refs {
            if !needed[r] {
                needed[r] = true;
                work.push(r);
            }
        }
    }
    let mut kept_nd = vec![false; script.non_defs.len()];
    for (ni, nd) in script.non_defs.iter().enumerate() {
        if !nd.refs.iter().any(|&r| script.depends_on_arr[r]) {
            kept_nd[ni] = true;
            for &r in &nd.refs {
                if !needed[r] {
                    needed[r] = true;
                    work.push(r);
                }
            }
        }
    }
    while let Some(idx) = work.pop() {
        if let Some(def) = &script.defs[idx] {
            for &dep in &def.deps {
                if !needed[dep] {
                    needed[dep] = true;
                    work.push(dep);
                }
            }
        }
    }
    let empty_subst = HashMap::new();
    let mut m0: Vec<EvalVal> = (0..n)
        .map(|i| {
            if script.decls[i].is_array {
                EvalVal::Arr(
                    HashMap::new(),
                    0x1234_5678_9abc_def0 ^ (i as u64),
                    script.decls[i].arr_elem_width.unwrap_or(64),
                )
            } else if script.decls[i].is_fp32 {
                EvalVal::Fp32(0)
            } else if let Some(w) = script.decls[i].bv_width {
                if w <= 128 {
                    EvalVal::Bv(0, w)
                } else {
                    EvalVal::BvWide([0; 4], w)
                }
            } else if script.decls[i].is_bool {
                EvalVal::Bv(0, 1)
            } else {
                EvalVal::Other
            }
        })
        .collect();

    let query_free: Vec<usize> = free_scalars
        .iter()
        .copied()
        .filter(|&i| needed[i])
        .collect();
    if !query_free.is_empty() || extra_guard.is_some() {
        let uses_arr = (0..n).any(|i| needed[i] && script.decls[i].is_array);
        let uses_fp = script.uses_fp
            && ((0..n).any(|i| {
                needed[i]
                    && (script.decls[i].is_fp32
                        || script.defs[i]
                            .as_ref()
                            .is_some_and(|d| super::fp_cut::expr_uses_fp(&d.rhs)))
            }) || extra_guard.is_some_and(super::fp_cut::expr_uses_fp));
        let logic = super::fp_cut::smt_logic_for(uses_arr, uses_fp);
        let mut q = format!("(set-logic {logic})\n(set-option :timeout {timeout_ms})\n");
        for i in 0..n {
            if needed[i] {
                let _ = writeln!(
                    q,
                    "(declare-const {} {})",
                    script.decls[i].name, script.decls[i].sort_str
                );
            }
        }
        for &d_idx in &script.defs_order {
            if needed[d_idx]
                && let Some(def) = &script.defs[d_idx]
            {
                q.push_str("(assert (= ");
                q.push_str(&script.decls[d_idx].name);
                q.push(' ');
                def.rhs.fmt_into(&mut q, &empty_subst, script);
                q.push_str("))\n");
            }
        }
        for (ni, nd) in script.non_defs.iter().enumerate() {
            if kept_nd[ni] {
                q.push_str("(assert ");
                nd.expr.fmt_into(&mut q, &empty_subst, script);
                q.push_str(")\n");
            }
        }
        if let Some(g) = extra_guard {
            q.push_str("(assert ");
            g.fmt_into(&mut q, &empty_subst, script);
            q.push_str(")\n");
        }
        q.push_str("(check-sat)\n");
        if !query_free.is_empty() {
            q.push_str("(get-value (");
            for (k, &fi) in query_free.iter().enumerate() {
                if k > 0 {
                    q.push(' ');
                }
                q.push_str(&script.decls[fi].name);
            }
            q.push_str("))\n");
        }
        let out = session.run_query(&q)?;
        let mut lines = out.lines().map(str::trim).filter(|l| !l.is_empty());
        match lines.next() {
            Some("unsat") => return Ok(None),
            Some("sat") => {
                if !query_free.is_empty() {
                    let rest: String = lines.collect::<Vec<_>>().join(" ");
                    if let Some(SExpr::List(pairs)) =
                        parse_all_sexprs(&rest).and_then(|mut v| v.pop())
                    {
                        for pair in pairs {
                            if let SExpr::List(kv) = pair
                                && kv.len() == 2
                                && let Some(name) = kv[0].as_atom()
                                && let Some(&idx) = script.decl_map.get(name)
                            {
                                let val_expr = Expr::from_sexpr(&kv[1]);
                                if script.decls[idx].is_fp32 {
                                    if let Some(bits) = super::fp_cut::fp32_from_sexpr(&val_expr) {
                                        m0[idx] = EvalVal::Fp32(bits);
                                    }
                                } else if let Some((val, w)) = parse_expr_bv_lit(&val_expr) {
                                    m0[idx] = EvalVal::Bv(val, w);
                                }
                            }
                        }
                    }
                }
            }
            _ => return Ok(Some(Vec::new())),
        }
    }

    let check_constraints = |env: &mut Vec<EvalVal>| -> bool {
        for &d_idx in &script.defs_order {
            if needed[d_idx]
                && let Some(def) = &script.defs[d_idx]
            {
                env[d_idx] = eval_expr(&def.rhs, env, &script.decl_map);
            }
        }
        for (ni, nd) in script.non_defs.iter().enumerate() {
            if kept_nd[ni]
                && let EvalVal::Bv(0, _) = eval_expr(&nd.expr, env, &script.decl_map)
            {
                return false;
            }
        }
        if let Some(g) = extra_guard
            && let EvalVal::Bv(0, _) = eval_expr(g, env, &script.decl_map)
        {
            return false;
        }
        true
    };

    let mut envs = Vec::with_capacity(6);
    let seeds = [
        0x1122_3344_5566_7788u64,
        0xdead_beef_cafe_babe,
        0x0102_0304_0506_0708,
        0x9e37_79b9_7f4a_7c15,
        0xfedc_ba98_7654_3210,
        0x517c_c1b7_2722_0a95,
    ];
    for (v_idx, &seed_init) in seeds.iter().enumerate() {
        let mut sm = SplitMix64::new(seed_init);
        let mut env = m0.clone();
        for i in 0..n {
            if script.decls[i].is_array {
                env[i] = EvalVal::Arr(
                    HashMap::new(),
                    sm.next_u64(),
                    script.decls[i].arr_elem_width.unwrap_or(64),
                );
            }
        }
        for &fi in &free_scalars {
            if v_idx == 0 && needed[fi] {
                continue;
            }
            let prev = env[fi].clone();
            let mut ok = false;
            if script.decls[fi].is_fp32 {
                for bits in super::fp_cut::fp32_splitmix_cands(&mut sm) {
                    env[fi] = EvalVal::Fp32(bits);
                    if check_constraints(&mut env) {
                        ok = true;
                        break;
                    }
                }
            } else {
                let w = script.decls[fi].bv_width.unwrap_or(64);
                let mask = bv_mask(w);
                let r = if w > 64 {
                    (u128::from(sm.next_u64()) << 64) | u128::from(sm.next_u64())
                } else {
                    u128::from(sm.next_u64())
                } & mask;
                let fp_bits = u128::from(super::fp_cut::fp32_splitmix_cands(&mut sm)[0]);
                let m0_val = match m0[fi] {
                    EvalVal::Bv(v, _) => v,
                    _ => 0,
                };
                let delta = (r & 0x1f) + 1;
                let sext_neg32 = (i128::from(((r as u32) | 0x8000_0000) as i32) as u128) & mask;
                let cands = [
                    r,
                    fp_bits & mask,
                    r & 0xffff_ffff,
                    (r & 0xffff) | 32,
                    (r & 0x7f) + 32,
                    r & 0xff,
                    (r & 0x1f) + 1,
                    (r & 0x7) + 1,
                    32,
                    (!(r & 0xffff)) & mask,
                    (!(r & 0xff)) & mask,
                    (!(r & 0x1f)) & mask,
                    sext_neg32,
                    m0_val.wrapping_add(delta) & mask,
                    m0_val.wrapping_sub(delta) & mask,
                    (m0_val ^ delta) & mask,
                ];
                for cand in cands {
                    env[fi] = EvalVal::Bv(cand & mask, w);
                    if check_constraints(&mut env) {
                        ok = true;
                        break;
                    }
                }
            }
            if !ok {
                env[fi] = prev;
            }
        }
        for &d_idx in &script.defs_order {
            if let Some(def) = &script.defs[d_idx] {
                env[d_idx] = eval_expr(&def.rhs, &env, &script.decl_map);
            }
        }
        envs.push(env);
    }
    Ok(Some(envs))
}

fn expr_has_mul_div(e: &Expr) -> bool {
    expr_has_any_op(
        e,
        &[
            "bvmul", "bvurem", "bvudiv", "bvsrem", "bvsdiv", "fp.mul", "fp.div", "fp.fma",
            "fp.sqrt",
        ],
    )
}

fn expr_pure_ctrl(e: &Expr, script: &ScriptData, pure_ctrl: &[bool]) -> bool {
    if expr_has_mul_div(e) || super::fp_cut::expr_uses_fp(e) {
        return false;
    }
    let mut refs = Vec::new();
    collect_expr_refs(e, &script.decl_map, &mut refs);
    refs.into_iter().all(|r| pure_ctrl[r])
}

fn push_bool_cand(
    e: &Expr,
    atom_idx: Option<usize>,
    script: &ScriptData,
    pure_ctrl: &[bool],
    seen: &mut HashSet<String>,
    out: &mut Vec<BoolCand>,
) {
    if !expr_pure_ctrl(e, script, pure_ctrl) {
        return;
    }
    let mut smt = String::new();
    e.fmt_into(&mut smt, &HashMap::new(), script);
    if seen.insert(smt.clone()) {
        let sym = if atom_idx.is_some() {
            smt
        } else {
            format!("_p_{}", out.len())
        };
        out.push(BoolCand {
            expr: e.clone(),
            sym,
            atom_idx,
        });
    }
}

fn collect_cond_leaves(
    cond: &Expr,
    script: &ScriptData,
    pure_ctrl: &[bool],
    seen: &mut HashSet<String>,
    out: &mut Vec<BoolCand>,
) {
    if let Some(name) = cond.as_atom() {
        if let Some(&idx) = script.decl_map.get(name)
            && script.decls[idx].is_bool
        {
            push_bool_cand(cond, Some(idx), script, pure_ctrl, seen, out);
        }
        return;
    }
    if let Expr::List(items) = cond
        && let Some(op) = items.first().and_then(Expr::as_atom)
    {
        if matches!(op, "and" | "or" | "not") {
            for arg in &items[1..] {
                collect_cond_leaves(arg, script, pure_ctrl, seen, out);
            }
        } else if matches!(
            op,
            "=" | "distinct"
                | "bvult"
                | "bvule"
                | "bvugt"
                | "bvuge"
                | "bvslt"
                | "bvsle"
                | "bvsgt"
                | "bvsge"
        ) || super::fp_cut::is_fp_cmp_op(op)
        {
            push_bool_cand(cond, None, script, pure_ctrl, seen, out);
        }
    }
}

fn collect_bool_ite_conds(
    e: &Expr,
    script: &ScriptData,
    pure_ctrl: &[bool],
    seen: &mut HashSet<String>,
    out: &mut Vec<BoolCand>,
) {
    if let Expr::List(items) = e {
        if items.len() == 4 && items[0].is_atom("ite") {
            collect_cond_leaves(&items[1], script, pure_ctrl, seen, out);
        }
        for item in items {
            collect_bool_ite_conds(item, script, pure_ctrl, seen, out);
        }
    }
}

fn record_bool_fact(c: &BoolCand, val: bool, facts: &mut BoolFacts) {
    if let Some(ai) = c.atom_idx {
        facts.atoms.insert(ai, val);
    } else {
        facts.exprs.insert(c.expr.clone(), val);
    }
}

fn probe_bool_side(
    session: &mut Z3Session,
    cands: &[usize],
    all_cands: &[BoolCand],
    negate: bool,
    probe_deadline: Instant,
    rem_ms: &dyn Fn() -> u32,
    facts: &mut BoolFacts,
) -> Result<(), TvError> {
    if cands.is_empty() {
        return Ok(());
    }
    let expired = || rem_ms() <= 5 || Instant::now() >= probe_deadline;
    let mk_clause = |slice: &[usize]| -> String {
        let terms: Vec<String> = slice.iter().map(|&i| all_cands[i].sym.clone()).collect();
        if negate {
            format!("(not {})", smt_and(&terms))
        } else {
            smt_or(&terms)
        }
    };
    let mut rem: Vec<usize> = cands.to_vec();
    let flip_atom = if negate { "false" } else { "true" };
    for _ in 0..4 {
        if rem.len() <= 4 || expired() {
            break;
        }
        let mut q = format!("(push 1)\n(assert {})\n(check-sat)\n", mk_clause(&rem));
        let st_out = session.run_raw_no_reset(&q)?;
        let st = st_out.lines().next().map(str::trim);
        if st == Some("unsat") {
            session.run_raw_no_reset("(pop 1)\n")?;
            for &ci in &rem {
                record_bool_fact(&all_cands[ci], negate, facts);
            }
            return Ok(());
        }
        if st != Some("sat") || expired() {
            session.run_raw_no_reset("(pop 1)\n")?;
            if st != Some("sat") {
                break;
            }
            return Ok(());
        }
        q.clear();
        q.push_str("(get-value (");
        for (k, &ci) in rem.iter().enumerate() {
            if k > 0 {
                q.push(' ');
            }
            q.push_str(&all_cands[ci].sym);
        }
        q.push_str("))\n(pop 1)\n");
        let val_out = session.run_raw_no_reset(&q)?;
        let prev_len = rem.len();
        if let Some(SExpr::List(pairs)) = parse_all_sexprs(&val_out).and_then(|mut v| v.pop()) {
            let mut next_rem = Vec::with_capacity(rem.len());
            for (pos, &ci) in rem.iter().enumerate() {
                let flipped = pairs
                    .get(pos)
                    .and_then(|p| match p {
                        SExpr::List(kv) if kv.len() == 2 => Some(kv[1].is_atom(flip_atom)),
                        _ => None,
                    })
                    .unwrap_or(false);
                if !flipped {
                    next_rem.push(ci);
                }
            }
            rem = next_rem;
        }
        if rem.len() == prev_len {
            break;
        }
    }
    if rem.is_empty() || expired() {
        return Ok(());
    }
    let mut suspect = Vec::new();
    if rem.len() <= 8 {
        suspect.extend_from_slice(&rem);
    } else {
        let chunks: Vec<&[usize]> = rem.chunks(8).collect();
        for sub in chunks.chunks(4) {
            if expired() {
                return Ok(());
            }
            let mut q_chunks = String::new();
            for ch in sub {
                let _ = writeln!(
                    q_chunks,
                    "(push 1)\n(assert {})\n(check-sat)\n(pop 1)",
                    mk_clause(ch)
                );
            }
            let out = session.run_raw_no_reset(&q_chunks)?;
            for (ch, st) in sub
                .iter()
                .zip(out.lines().map(str::trim).filter(|l| !l.is_empty()))
            {
                if st == "unsat" {
                    for &ci in *ch {
                        record_bool_fact(&all_cands[ci], negate, facts);
                    }
                } else {
                    suspect.extend_from_slice(ch);
                }
            }
        }
    }
    for sub in suspect.chunks(4) {
        if expired() {
            return Ok(());
        }
        let mut q_ind = String::new();
        for &ci in sub {
            let cond = if negate {
                format!("(not {})", all_cands[ci].sym)
            } else {
                all_cands[ci].sym.clone()
            };
            let _ = writeln!(q_ind, "(push 1)\n(assert {cond})\n(check-sat)\n(pop 1)");
        }
        let out_ind = session.run_raw_no_reset(&q_ind)?;
        for (&ci, st) in sub
            .iter()
            .zip(out_ind.lines().map(str::trim).filter(|l| !l.is_empty()))
        {
            if st == "unsat" {
                record_bool_fact(&all_cands[ci], negate, facts);
            }
        }
    }
    Ok(())
}

/// Probes cell-implied Boolean atoms and non-array `ite` branch conditions across
/// all partition cells in one shared-base incremental Z3 session.
pub(super) fn probe_all_cells_bool_facts(
    script: &ScriptData,
    cell_exprs: &[Expr],
    goal_expr: &Expr,
    subst: &HashMap<usize, usize>,
    envs: Option<&[Vec<EvalVal>]>,
    session: &mut Z3Session,
    rem_ms: &dyn Fn() -> u32,
) -> Result<Option<Vec<Option<BoolFacts>>>, TvError> {
    let n = script.decls.len();
    let mut needed = vec![false; n];
    let mut work = Vec::new();
    let mut refs = Vec::new();
    collect_expr_refs(goal_expr, &script.decl_map, &mut refs);
    for ce in cell_exprs {
        collect_expr_refs(ce, &script.decl_map, &mut refs);
    }
    for r in refs {
        let t = subst.get(&r).copied().unwrap_or(r);
        if !needed[t] {
            needed[t] = true;
            work.push(t);
        }
    }
    while let Some(cur) = work.pop() {
        if let Some(def) = &script.defs[cur] {
            for &dep in &def.deps {
                let t = subst.get(&dep).copied().unwrap_or(dep);
                if !needed[t] {
                    needed[t] = true;
                    work.push(t);
                }
            }
        }
    }

    let mut cell_cone = vec![false; n];
    let mut cone_work = Vec::new();
    for ce in cell_exprs {
        collect_expr_refs(ce, &script.decl_map, &mut cone_work);
    }
    for &r in &cone_work {
        cell_cone[r] = true;
    }
    while let Some(cur) = cone_work.pop() {
        if let Some(def) = &script.defs[cur] {
            for &dep in &def.deps {
                if !cell_cone[dep] {
                    cell_cone[dep] = true;
                    cone_work.push(dep);
                }
            }
        }
    }
    let mut no_mul_div = vec![false; n];
    for (i, d) in script.decls.iter().enumerate() {
        if script.defs[i].is_none() && !d.is_array {
            no_mul_div[i] = true;
        }
    }
    for &d_idx in &script.defs_order {
        if let Some(def) = &script.defs[d_idx]
            && !script.depends_on_arr[d_idx]
            && !script.decls[d_idx].is_fp32
            && !expr_has_mul_div(&def.rhs)
            && !super::fp_cut::expr_uses_fp(&def.rhs)
            && def.deps.iter().all(|&dep| no_mul_div[dep])
        {
            no_mul_div[d_idx] = true;
        }
    }
    let mut pure_ctrl = vec![false; n];
    for i in 0..n {
        if cell_cone[i] && no_mul_div[i] {
            pure_ctrl[i] = true;
        }
    }

    let mut seen_b = HashSet::new();
    let mut bool_cands = Vec::new();
    let mut goal_refs = Vec::new();
    collect_expr_refs(goal_expr, &script.decl_map, &mut goal_refs);
    for r in goal_refs {
        if script.decls[r].is_bool {
            let e = Expr::Atom(script.decls[r].name.clone());
            push_bool_cand(
                &e,
                Some(r),
                script,
                &no_mul_div,
                &mut seen_b,
                &mut bool_cands,
            );
        }
    }
    for &d_idx in script.defs_order.iter().rev() {
        if bool_cands.len() >= MAX_CELL_BOOL_PROBES {
            break;
        }
        if needed[d_idx] && script.decls[d_idx].is_bool && no_mul_div[d_idx] {
            let e = Expr::Atom(script.decls[d_idx].name.clone());
            push_bool_cand(
                &e,
                Some(d_idx),
                script,
                &no_mul_div,
                &mut seen_b,
                &mut bool_cands,
            );
        }
    }
    for &d_idx in script.defs_order.iter().rev() {
        if bool_cands.len() >= MAX_CELL_BOOL_PROBES {
            break;
        }
        if needed[d_idx]
            && script.decls[d_idx].name.starts_with("ir_")
            && let Some(def) = &script.defs[d_idx]
        {
            collect_bool_ite_conds(&def.rhs, script, &pure_ctrl, &mut seen_b, &mut bool_cands);
        }
    }
    bool_cands.truncate(MAX_CELL_BOOL_PROBES);

    let mut b_need = vec![false; n];
    let mut b_work = Vec::new();
    let mut c_refs = Vec::new();
    for ce in cell_exprs {
        collect_expr_refs(ce, &script.decl_map, &mut c_refs);
    }
    for cand in &bool_cands {
        collect_expr_refs(&cand.expr, &script.decl_map, &mut c_refs);
    }
    for r in c_refs {
        if !b_need[r] {
            b_need[r] = true;
            b_work.push(r);
        }
    }
    let mut b_nd = vec![false; script.non_defs.len()];
    loop {
        while let Some(cur) = b_work.pop() {
            if let Some(def) = &script.defs[cur] {
                for &dep in &def.deps {
                    if !b_need[dep] {
                        b_need[dep] = true;
                        b_work.push(dep);
                    }
                }
            }
        }
        let mut added = false;
        for (ni, nd) in script.non_defs.iter().enumerate() {
            if !b_nd[ni]
                && !nd.refs.iter().any(|&r| script.depends_on_arr[r])
                && !super::fp_cut::expr_uses_fp(&nd.expr)
                && (nd.refs.is_empty() || nd.refs.iter().any(|&r| b_need[r]))
            {
                b_nd[ni] = true;
                added = true;
                for &r in &nd.refs {
                    if !b_need[r] {
                        b_need[r] = true;
                        b_work.push(r);
                    }
                }
            }
        }
        if !added {
            break;
        }
    }

    let left = rem_ms();
    if left <= 5 {
        return Ok(None);
    }
    let empty = HashMap::new();
    let uses_arr = (0..n).any(|i| b_need[i] && script.decls[i].is_array);
    let uses_fp = script.uses_fp
        && (0..n).any(|i| {
            b_need[i]
                && (script.decls[i].is_fp32
                    || script.defs[i]
                        .as_ref()
                        .is_some_and(|d| super::fp_cut::expr_uses_fp(&d.rhs)))
        });
    let logic = super::fp_cut::smt_logic_for(uses_arr, uses_fp);
    let expanded = super::is_expanded_profile(script);
    let probe_ms = if expanded {
        u64::from((left / 3).max(40))
    } else {
        (u64::from(left) * 2 / 3).max(40)
    };
    let probe_deadline = Instant::now() + Duration::from_millis(probe_ms);
    let cell_timeout = left.min(if expanded { 100 } else { 250 });
    let mut base = format!("(set-logic {logic})\n(set-option :timeout {cell_timeout})\n");
    for i in 0..n {
        if b_need[i] {
            let _ = writeln!(
                base,
                "(declare-const {} {})",
                script.decls[i].name, script.decls[i].sort_str
            );
        }
    }
    for &d_idx in &script.defs_order {
        if b_need[d_idx]
            && let Some(def) = &script.defs[d_idx]
        {
            base.push_str("(assert (= ");
            base.push_str(&script.decls[d_idx].name);
            base.push(' ');
            def.rhs.fmt_no_distinct(&mut base, &empty, script);
            base.push_str("))\n");
        }
    }
    for (ni, nd) in script.non_defs.iter().enumerate() {
        if b_nd[ni] {
            base.push_str("(assert ");
            nd.expr.fmt_no_distinct(&mut base, &empty, script);
            base.push_str(")\n");
        }
    }
    for cand in &bool_cands {
        if cand.atom_idx.is_none() {
            let _ = writeln!(base, "(declare-const {} Bool)", cand.sym);
            base.push_str("(assert (= ");
            base.push_str(&cand.sym);
            base.push(' ');
            cand.expr.fmt_no_distinct(&mut base, &empty, script);
            base.push_str("))\n");
        }
    }
    session.run_query(&base)?;

    let mut get_val = String::new();
    if !bool_cands.is_empty() {
        get_val.push_str("(get-value (");
        for (k, cand) in bool_cands.iter().enumerate() {
            if k > 0 {
                get_val.push(' ');
            }
            get_val.push_str(&cand.sym);
        }
        get_val.push_str("))\n");
    }

    let mut out_all = Vec::with_capacity(cell_exprs.len());
    let mut need_pop = false;
    for cell_expr in cell_exprs {
        if rem_ms() <= 5 {
            if need_pop {
                session.run_raw_no_reset("(pop 1)\n")?;
            }
            return Ok(None);
        }
        if Instant::now() >= probe_deadline {
            out_all.push(Some(BoolFacts::default()));
            continue;
        }
        let mut q1 = String::from(if need_pop {
            "(pop 1)\n(push 1)\n(assert "
        } else {
            "(push 1)\n(assert "
        });
        cell_expr.fmt_no_distinct(&mut q1, &empty, script);
        q1.push_str(")\n(check-sat)\n");
        let out1 = session.run_raw_no_reset(&q1)?;
        need_pop = true;
        match out1.lines().next().map(str::trim) {
            Some("unsat") => {
                out_all.push(None);
                continue;
            }
            Some("sat") => {}
            _ => {
                out_all.push(Some(BoolFacts::default()));
                continue;
            }
        }
        let mut facts = BoolFacts::default();
        if !bool_cands.is_empty() {
            let mut env_seen_true = vec![false; bool_cands.len()];
            let mut env_seen_false = vec![false; bool_cands.len()];
            if let Some(eval_envs) = envs {
                for env in eval_envs {
                    if !matches!(
                        eval_expr(cell_expr, env, &script.decl_map),
                        EvalVal::Bv(1, 1)
                    ) {
                        continue;
                    }
                    for (ci, cand) in bool_cands.iter().enumerate() {
                        if env_seen_true[ci] && env_seen_false[ci] {
                            continue;
                        }
                        match eval_expr(&cand.expr, env, &script.decl_map) {
                            EvalVal::Bv(1, 1) => env_seen_true[ci] = true,
                            EvalVal::Bv(0, 1) => env_seen_false[ci] = true,
                            _ => {}
                        }
                    }
                }
            }
            let val_out = session.run_raw_no_reset(&get_val)?;
            let mut model_true = Vec::new();
            let mut model_false = Vec::new();
            if let Some(SExpr::List(pairs)) = parse_all_sexprs(&val_out).and_then(|mut v| v.pop()) {
                for (ci, pair) in pairs.iter().enumerate() {
                    if ci < bool_cands.len()
                        && let SExpr::List(kv) = pair
                        && kv.len() == 2
                    {
                        if kv[1].is_atom("true") && !env_seen_false[ci] {
                            model_true.push(ci);
                        } else if kv[1].is_atom("false") && !env_seen_true[ci] {
                            model_false.push(ci);
                        }
                    }
                }
            }
            probe_bool_side(
                session,
                &model_false,
                &bool_cands,
                false,
                probe_deadline,
                rem_ms,
                &mut facts,
            )?;
            if rem_ms() <= 5 {
                session.run_raw_no_reset("(pop 1)\n")?;
                return Ok(None);
            }
            if Instant::now() < probe_deadline {
                probe_bool_side(
                    session,
                    &model_true,
                    &bool_cands,
                    true,
                    probe_deadline,
                    rem_ms,
                    &mut facts,
                )?;
            }
        }
        need_pop = true;
        out_all.push(Some(facts));
    }
    if need_pop {
        session.run_raw_no_reset("(pop 1)\n")?;
    }
    Ok(Some(out_all))
}

fn format_scalar_fallback(decl: &DeclInfo, env_val: Option<&EvalVal>) -> Option<String> {
    if decl.is_bool {
        let b = matches!(env_val, Some(EvalVal::Bv(v, _)) if *v != 0);
        return Some(if b { "true" } else { "false" }.to_owned());
    }
    if decl.is_fp32 {
        let bits = match env_val {
            Some(EvalVal::Fp32(b)) => *b,
            _ => 0,
        };
        return Some(format!("((_ to_fp 8 24) (_ bv{bits} 32))"));
    }
    let w = decl.bv_width?;
    if w == 0 || w > 128 {
        return None;
    }
    let v = match env_val {
        Some(EvalVal::Bv(val, _)) => *val,
        _ => 0,
    };
    let masked = if w < 128 { v & ((1u128 << w) - 1) } else { v };
    Some(format!("(_ bv{masked} {w})"))
}

pub(super) fn try_pinned_full(
    script: &ScriptData,
    full_prep: &str,
    full_free: &[usize],
    prep_vals: Option<&HashMap<String, String>>,
    env: Option<&[EvalVal]>,
    session: &mut Z3Session,
) -> Result<Option<String>, TvError> {
    let mut scalar_pins = String::new();
    let mut array_idxs = Vec::new();
    for &idx in full_free {
        let decl = &script.decls[idx];
        if decl.is_array {
            array_idxs.push(idx);
        } else if let Some(val) = prep_vals.and_then(|m| m.get(&decl.name)) {
            scalar_pins.push_str("(assert (= ");
            scalar_pins.push_str(&decl.name);
            scalar_pins.push(' ');
            scalar_pins.push_str(val);
            scalar_pins.push_str("))\n");
        } else if let Some(val) = format_scalar_fallback(decl, env.and_then(|e| e.get(idx))) {
            scalar_pins.push_str("(assert (= ");
            scalar_pins.push_str(&decl.name);
            scalar_pins.push(' ');
            scalar_pins.push_str(&val);
            scalar_pins.push_str("))\n");
        }
    }
    if scalar_pins.is_empty() && array_idxs.is_empty() {
        return Ok(None);
    }
    let check_cmd = "(check-sat-using (then simplify propagate-values solve-eqs smt))\n";
    let fills: &[Option<u8>] = if array_idxs.is_empty() {
        &[Some(0x00)]
    } else {
        &[Some(0x00), Some(0x5a), None]
    };
    for &fill_opt in fills {
        let mut pinned = String::with_capacity(full_prep.len() + scalar_pins.len() + 256);
        pinned.push_str(full_prep);
        pinned.push_str(&scalar_pins);
        for &idx in &array_idxs {
            let decl = &script.decls[idx];
            let arr_const = match fill_opt {
                Some(fb) => ground_array_const(&decl.sort_str, fb),
                None => ground_array_splitmix(&decl.sort_str, idx as u64),
            };
            let Some(arr_const) = arr_const else {
                return Ok(None);
            };
            pinned.push_str("(assert (= ");
            pinned.push_str(&decl.name);
            pinned.push(' ');
            pinned.push_str(&arr_const);
            pinned.push_str("))\n");
        }
        let check_out = session.run_query(&format!("{pinned}{check_cmd}"))?;
        match check_out.lines().next().map(str::trim) {
            Some("sat") => {
                let model_out = session.run_query(&format!("{pinned}{check_cmd}(get-model)\n"))?;
                let model = model_out
                    .strip_prefix("sat")
                    .unwrap_or(&model_out)
                    .trim()
                    .to_owned();
                return Ok(Some(model));
            }
            Some("unsat") => continue,
            _ => return Ok(None),
        }
    }
    Ok(None)
}

pub(super) fn validate_sat_model_on_full(
    script: &ScriptData,
    envs: Option<&[Vec<EvalVal>]>,
    cell_expr: &Expr,
    (prepared, full_prep): (&str, &str),
    (prep_timeout_ms, deadline): (u32, Instant),
    session: &mut Z3Session,
) -> Result<Option<String>, TvError> {
    let val_dl = if prep_timeout_ms <= 60 {
        deadline.min(Instant::now() + Duration::from_millis(200))
    } else {
        deadline
    };
    let prep_scalars: Vec<&str> = collect_free_syms(script, prepared)
        .into_iter()
        .filter(|&idx| !script.decls[idx].is_array)
        .map(|idx| script.decls[idx].name.as_str())
        .collect();
    let mut prep_vals: HashMap<String, String> = HashMap::new();
    if !prep_scalars.is_empty() {
        let cmd = cell_check_cmd(prepared, prep_timeout_ms);
        let val_query = format!("{prepared}{cmd}(get-value ({}))\n", prep_scalars.join(" "));
        let val_out = session.run_query(&val_query)?;
        let mut lines = val_out.lines().map(str::trim).filter(|l| !l.is_empty());
        if lines.next() != Some("sat") {
            return Ok(None);
        }
        let rest: String = lines.collect::<Vec<_>>().join(" ");
        let Some(SExpr::List(pairs)) = parse_all_sexprs(&rest).and_then(|mut v| v.pop()) else {
            return Ok(None);
        };
        let empty = HashMap::new();
        for pair in pairs {
            if let SExpr::List(kv) = pair
                && kv.len() == 2
                && let Some(sym) = kv[0].as_atom()
            {
                let mut val_str = String::new();
                Expr::from_sexpr(&kv[1]).fmt_into(&mut val_str, &empty, script);
                prep_vals.insert(sym.to_owned(), val_str);
            }
        }
    }

    let full_free = collect_free_syms(script, full_prep);
    if full_free.is_empty() {
        return Ok(None);
    }
    let env0 = envs.and_then(|e| e.first()).map(Vec::as_slice);
    if let Some(model) = try_pinned_full(
        script,
        full_prep,
        &full_free,
        Some(&prep_vals),
        env0,
        session,
    )? {
        return Ok(Some(model));
    }
    if Instant::now() >= val_dl {
        return Ok(None);
    }
    if let Some(cell_envs) =
        build_eval_envs(script, session, Some(cell_expr), prep_timeout_ms.max(120))?
    {
        for env in &cell_envs {
            if Instant::now() >= val_dl {
                break;
            }
            if let Some(model) = try_pinned_full(
                script,
                full_prep,
                &full_free,
                Some(&prep_vals),
                Some(env.as_slice()),
                session,
            )? {
                return Ok(Some(model));
            }
            if Instant::now() >= val_dl {
                break;
            }
            if let Some(model) = try_pinned_full(
                script,
                full_prep,
                &full_free,
                None,
                Some(env.as_slice()),
                session,
            )? {
                return Ok(Some(model));
            }
        }
    }
    Ok(None)
}
