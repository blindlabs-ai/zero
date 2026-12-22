use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use crate::tv::fuzz_rvsdg::SplitMix64;
use crate::tv::sexpr::{SExpr, bv_mask, parse_all_sexprs};
use crate::tv::smt2::{TvError, Z3Session};

use super::eval::{
    DeclInfo, EvalVal, Expr, ScriptData, collect_expr_refs, eval_expr, parse_expr_bv_lit,
};
use super::eval_wide::{eval_from_limbs, parse_wide_bv_lit};
use super::render::{cell_check_cmd, collect_free_syms};
use super::render_script::{ground_array_const, ground_array_splitmix};

fn collect_eq_free_couplings(
    e: &Expr,
    script: &ScriptData,
    free_deps: &[Vec<usize>],
    parent: &mut [usize],
) {
    let Expr::List(items) = e else {
        return;
    };
    if items.first().is_some_and(|h| h.is_atom("and")) {
        for arg in &items[1..] {
            collect_eq_free_couplings(arg, script, free_deps, parent);
        }
        return;
    }
    if items.len() == 3 && items[0].is_atom("=") {
        let mut refs = Vec::new();
        collect_expr_refs(&items[1], &script.decl_map, &mut refs);
        collect_expr_refs(&items[2], &script.decl_map, &mut refs);
        let mut coupled = Vec::new();
        for r in refs {
            coupled.extend_from_slice(&free_deps[r]);
        }
        coupled.sort_unstable();
        coupled.dedup();
        if (2..=6).contains(&coupled.len()) {
            let root = find_uf(parent, coupled[0]);
            for &other in &coupled[1..] {
                let r2 = find_uf(parent, other);
                parent[r2] = root;
            }
        }
    }
}

fn find_uf(parent: &mut [usize], start: usize) -> usize {
    let mut root = start;
    for _ in 0..parent.len() {
        let p = parent[root];
        if p == root {
            break;
        }
        let gp = parent[p];
        parent[root] = gp;
        root = gp;
    }
    root
}

fn build_free_scalar_groups(
    script: &ScriptData,
    free_scalars: &[usize],
    kept_nd: &[bool],
    needed: &[bool],
) -> Vec<Vec<usize>> {
    let n = script.decls.len();
    let mut is_free = vec![false; n];
    for &fi in free_scalars {
        is_free[fi] = true;
    }
    let mut free_deps: Vec<Vec<usize>> = (0..n)
        .map(|i| if is_free[i] { vec![i] } else { Vec::new() })
        .collect();
    for &d_idx in &script.defs_order {
        if needed[d_idx]
            && let Some(def) = &script.defs[d_idx]
        {
            let mut deps = Vec::new();
            for &dep in &def.deps {
                deps.extend_from_slice(&free_deps[dep]);
            }
            deps.sort_unstable();
            deps.dedup();
            free_deps[d_idx] = deps;
        }
    }
    let mut parent: Vec<usize> = (0..n).collect();
    for (ni, nd) in script.non_defs.iter().enumerate() {
        if kept_nd[ni] {
            collect_eq_free_couplings(&nd.expr, script, &free_deps, &mut parent);
        }
    }
    let mut by_root: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut order = Vec::new();
    for &fi in free_scalars {
        let r = find_uf(&mut parent, fi);
        by_root
            .entry(r)
            .or_insert_with(|| {
                order.push(r);
                Vec::new()
            })
            .push(fi);
    }
    order
        .into_iter()
        .filter_map(|r| by_root.remove(&r))
        .collect()
}

pub(in crate::tv::x86_decode::cutpoint) fn build_eval_envs(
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
                && (script.decls[i].bv_width.is_some_and(|w| w <= 256) || script.decls[i].is_fp32)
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
        let out = session.run_query(&q)?;
        let st = out.lines().map(str::trim).find(|l| !l.is_empty());
        match st {
            Some("unsat") => return Ok(None),
            Some("sat") => {
                if !query_free.is_empty() {
                    let mut qv = String::from("(get-value (");
                    for (k, &fi) in query_free.iter().enumerate() {
                        if k > 0 {
                            qv.push(' ');
                        }
                        qv.push_str(&script.decls[fi].name);
                    }
                    qv.push_str("))\n");
                    let val_out = session.run_raw_no_reset(&qv)?;
                    if let Some(SExpr::List(pairs)) =
                        parse_all_sexprs(&val_out).and_then(|mut v| v.pop())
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
                                } else if let Some((limbs, w)) = parse_wide_bv_lit(&val_expr) {
                                    m0[idx] = eval_from_limbs(limbs, w);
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

    let mut is_free = vec![false; n];
    for &fi in &free_scalars {
        is_free[fi] = true;
    }
    let mut func_defs: Vec<(usize, Expr, Vec<usize>)> = Vec::new();
    let mut is_func_derived = vec![false; n];
    let mut eq_free_hits = vec![0usize; n];
    let mut func_cands: Vec<Option<(usize, Expr, Vec<usize>)>> = (0..n).map(|_| None).collect();
    for (ni, nd) in script.non_defs.iter().enumerate() {
        if !kept_nd[ni] {
            continue;
        }
        if let Expr::List(items) = &nd.expr
            && items.len() == 3
            && items[0].is_atom("=")
        {
            for (lhs_e, rhs_e) in [(&items[1], &items[2]), (&items[2], &items[1])] {
                if let Some(fi) = lhs_e.sym_idx(&script.decl_map)
                    && is_free[fi]
                {
                    let rhs_is_free_atom = rhs_e
                        .sym_idx(&script.decl_map)
                        .is_some_and(|ri| is_free[ri]);
                    if rhs_is_free_atom {
                        continue;
                    }
                    let mut refs = Vec::new();
                    collect_expr_refs(rhs_e, &script.decl_map, &mut refs);
                    if !refs.contains(&fi) {
                        eq_free_hits[fi] += 1;
                        func_cands[fi] = Some((fi, rhs_e.clone(), refs));
                    }
                }
            }
        }
    }
    for fi in 0..n {
        if eq_free_hits[fi] == 1
            && let Some((idx, rhs, refs)) = func_cands[fi].take()
        {
            is_func_derived[idx] = true;
            func_defs.push((idx, rhs, refs));
        }
    }
    let needed_defs: Vec<usize> = script
        .defs_order
        .iter()
        .copied()
        .filter(|&d| needed[d])
        .collect();
    let needed_nds: Vec<usize> = (0..script.non_defs.len())
        .filter(|&ni| kept_nd[ni])
        .collect();
    let groups = build_free_scalar_groups(script, &free_scalars, &kept_nd, &needed);
    let grp_cones: Vec<Option<(Vec<usize>, Vec<usize>)>> = groups
        .iter()
        .map(|grp| {
            if !grp.iter().any(|&fi| needed[fi]) {
                return None;
            }
            let mut dirty = vec![false; n];
            for &fi in grp {
                if !is_func_derived[fi] {
                    dirty[fi] = true;
                }
            }
            for &d_idx in &needed_defs {
                if let Some(def) = &script.defs[d_idx]
                    && def.deps.iter().any(|&dep| dirty[dep])
                {
                    dirty[d_idx] = true;
                }
            }
            let mut func_dirty = false;
            for (fi, _, refs) in &func_defs {
                if refs.iter().any(|&r| dirty[r]) {
                    dirty[*fi] = true;
                    func_dirty = true;
                }
            }
            if func_dirty {
                for &d_idx in &needed_defs {
                    if !dirty[d_idx]
                        && let Some(def) = &script.defs[d_idx]
                        && def.deps.iter().any(|&dep| dirty[dep])
                    {
                        dirty[d_idx] = true;
                    }
                }
            }
            let aff_defs: Vec<usize> = needed_defs.iter().copied().filter(|&d| dirty[d]).collect();
            let aff_nds: Vec<usize> = needed_nds
                .iter()
                .copied()
                .filter(|&ni| script.non_defs[ni].refs.iter().any(|&r| dirty[r]))
                .collect();
            Some((aff_defs, aff_nds))
        })
        .collect();
    let eval_cone_and_check = |env: &mut Vec<EvalVal>,
                               aff_defs: &[usize],
                               aff_nds: &[usize]|
     -> bool {
        let eval_slice = |env: &mut Vec<EvalVal>| {
            for &d_idx in aff_defs {
                if let Some(def) = &script.defs[d_idx] {
                    env[d_idx] = eval_expr(&def.rhs, env, &script.decl_map);
                }
            }
        };
        eval_slice(env);
        if !func_defs.is_empty() {
            for (fi, rhs, _) in &func_defs {
                env[*fi] = eval_expr(rhs, env, &script.decl_map);
            }
            eval_slice(env);
        }
        for &ni in aff_nds {
            if let EvalVal::Bv(0, _) = eval_expr(&script.non_defs[ni].expr, env, &script.decl_map) {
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
        let base_ok = eval_cone_and_check(&mut env, &needed_defs, &needed_nds);
        let mut group_changed = vec![false; groups.len()];
        for pass in 0..2 {
            for (gi, grp) in groups.iter().enumerate() {
                if (v_idx == 0 && grp.iter().any(|&fi| needed[fi]))
                    || (pass == 1 && group_changed[gi])
                {
                    continue;
                }
                let prevs: Vec<EvalVal> = grp.iter().map(|&fi| env[fi].clone()).collect();
                let mut ok = false;
                if grp.iter().all(|&fi| script.decls[fi].is_fp32) {
                    for bits in super::fp_cut::fp32_splitmix_cands(&mut sm) {
                        for &fi in grp {
                            env[fi] = EvalVal::Fp32(bits);
                        }
                        let pass_ok = match &grp_cones[gi] {
                            Some((aff_defs, aff_nds)) => {
                                eval_cone_and_check(&mut env, aff_defs, aff_nds)
                            }
                            None => base_ok,
                        };
                        if pass_ok {
                            ok = true;
                            break;
                        }
                    }
                } else {
                    let lead = grp
                        .iter()
                        .copied()
                        .find(|&fi| !script.decls[fi].is_fp32)
                        .unwrap_or(grp[0]);
                    let w_lead = script.decls[lead].bv_width.unwrap_or(64).min(128);
                    let mask_lead = bv_mask(w_lead);
                    let r = if w_lead > 64 {
                        (u128::from(sm.next_u64()) << 64) | u128::from(sm.next_u64())
                    } else {
                        u128::from(sm.next_u64())
                    } & mask_lead;
                    let r_hi = (u128::from(sm.next_u64()) << 64) | u128::from(sm.next_u64());
                    let fp_bits = u128::from(super::fp_cut::fp32_splitmix_cands(&mut sm)[0]);
                    let m0_val = match m0[lead] {
                        EvalVal::Bv(v, _) => v,
                        EvalVal::BvWide(limbs, _) => limbs[0],
                        _ => 0,
                    };
                    let delta = (r & 0x1f) + 1;
                    let sext_neg32 =
                        (i128::from(((r as u32) | 0x8000_0000) as i32) as u128) & mask_lead;
                    let cands = [
                        r,
                        fp_bits & mask_lead,
                        r & 0xffff_ffff,
                        (r & 0xffff) | 32,
                        (r & 0x7f) + 32,
                        r & 0xff,
                        (r & 0x1f) + 1,
                        (r & 0x7) + 1,
                        32,
                        (!(r & 0xffff)) & mask_lead,
                        (!(r & 0xff)) & mask_lead,
                        (!(r & 0x1f)) & mask_lead,
                        sext_neg32,
                        m0_val.wrapping_add(delta) & mask_lead,
                        m0_val.wrapping_sub(delta) & mask_lead,
                        (m0_val ^ delta) & mask_lead,
                    ];
                    for cand in cands {
                        for &fi in grp {
                            if is_func_derived[fi] {
                                continue;
                            }
                            if script.decls[fi].is_fp32 {
                                env[fi] = EvalVal::Fp32(cand as u32);
                            } else {
                                let wf = script.decls[fi].bv_width.unwrap_or(64);
                                if wf <= 128 {
                                    env[fi] = EvalVal::Bv(cand & bv_mask(wf), wf);
                                } else {
                                    env[fi] = eval_from_limbs([cand, r_hi, 0, 0], wf);
                                }
                            }
                        }
                        let pass_ok = match &grp_cones[gi] {
                            Some((aff_defs, aff_nds)) => {
                                eval_cone_and_check(&mut env, aff_defs, aff_nds)
                            }
                            None => base_ok,
                        };
                        if pass_ok {
                            ok = true;
                            break;
                        }
                    }
                }
                if ok {
                    group_changed[gi] = true;
                } else {
                    for (&fi, prev) in grp.iter().zip(prevs) {
                        env[fi] = prev;
                    }
                    if let Some((aff_defs, _)) = &grp_cones[gi] {
                        let _ = eval_cone_and_check(&mut env, aff_defs, &[]);
                    }
                }
            }
        }
        if !func_defs.is_empty() {
            for &d_idx in &script.defs_order {
                if let Some(def) = &script.defs[d_idx] {
                    env[d_idx] = eval_expr(&def.rhs, &env, &script.decl_map);
                }
            }
            for (fi, rhs, _) in &func_defs {
                env[*fi] = eval_expr(rhs, &env, &script.decl_map);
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
    if w == 0 || w > 256 {
        return None;
    }
    if w > 128 {
        if w == 256 {
            let (l0, l1) = match env_val {
                Some(EvalVal::BvWide(limbs, _)) => (limbs[0], limbs[1]),
                _ => (0, 0),
            };
            return Some(format!("#x{l1:032x}{l0:032x}"));
        }
        return None;
    }
    let v = match env_val {
        Some(EvalVal::Bv(val, _)) => *val,
        _ => 0,
    };
    let masked = if w < 128 { v & ((1u128 << w) - 1) } else { v };
    Some(format!("(_ bv{masked} {w})"))
}

pub(in crate::tv::x86_decode::cutpoint) fn try_pinned_full(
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
            Some("sat") => return Ok(super::fetch_live_model(session)),
            Some("unsat") => continue,
            _ => return Ok(None),
        }
    }
    Ok(None)
}

pub(in crate::tv::x86_decode::cutpoint) fn validate_sat_model_on_full(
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
    if Instant::now() >= val_dl {
        return Ok(None);
    }
    let prep_scalars: Vec<&str> = collect_free_syms(script, prepared)
        .into_iter()
        .filter(|&idx| !script.decls[idx].is_array)
        .map(|idx| script.decls[idx].name.as_str())
        .collect();
    let mut prep_vals: HashMap<String, String> = HashMap::new();
    if !prep_scalars.is_empty() {
        let cmd = cell_check_cmd(prepared, prep_timeout_ms);
        let sat_out = session.run_query(&format!("{prepared}{cmd}"))?;
        if sat_out.lines().next().map(str::trim) != Some("sat") {
            return Ok(None);
        }
        let val_out =
            session.run_raw_no_reset(&format!("(get-value ({}))\n", prep_scalars.join(" ")))?;
        let rest: String = val_out
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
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
