//! SplitMix64 concrete trace seeding and SMT expression evaluation for `FrameMap` synthesis.

use std::collections::HashMap;

use crate::ir::{ElemTy, Function};
use crate::tv::fuzz_rvsdg::SplitMix64;
use crate::tv::smt2::{bveq, extract};
use crate::tv::x86_decode::ExecState;
use crate::tv::x86_decode::cutpoint::eval::{EvalVal, ScriptData, eval_expr, parse_one_expr};

pub(super) fn eval_all_defs(sd: &ScriptData, init_env: &[EvalVal]) -> Vec<EvalVal> {
    let mut env = init_env.to_vec();
    for &idx in &sd.defs_order {
        if let Some(def) = &sd.defs[idx] {
            env[idx] = eval_expr(&def.rhs, &env, &sd.decl_map);
        }
    }
    env
}

fn eval_val_to_u64(val: &EvalVal) -> u64 {
    match val {
        EvalVal::Bv(v, _) => *v as u64,
        EvalVal::BvWide(limbs, _) => limbs[0] as u64,
        EvalVal::Fp32(bits) => u64::from(*bits),
        _ => 0,
    }
}

pub(super) fn eval_sym(sd: &ScriptData, env: &[EvalVal], sym: &str) -> u64 {
    if let Some(rest) = sym.strip_prefix("#x") {
        return u64::from_str_radix(rest, 16).unwrap_or(0);
    }
    if let Some(rest) = sym.strip_prefix("#b") {
        return u64::from_str_radix(rest, 2).unwrap_or(0);
    }
    if sym == "true" {
        return 1;
    }
    if sym == "false" {
        return 0;
    }
    if sym.starts_with('(') {
        return parse_one_expr(sym)
            .map(|e| eval_expr(&e, env, &sd.decl_map))
            .map_or(0, |v| eval_val_to_u64(&v));
    }
    let Some(&idx) = sd.decl_map.get(sym) else {
        return 0;
    };
    eval_val_to_u64(&env[idx])
}

pub(super) fn eval_sym_val(sd: &ScriptData, env: &[EvalVal], sym: &str) -> EvalVal {
    if sym.starts_with('(') {
        return parse_one_expr(sym).map_or(EvalVal::Other, |e| eval_expr(&e, env, &sd.decl_map));
    }
    sd.decl_map
        .get(sym)
        .map_or(EvalVal::Other, |&idx| env[idx].clone())
}

pub(super) fn mask_u64_for_ty(val: u64, ty: ElemTy) -> u64 {
    match ty {
        ElemTy::Bool | ElemTy::U8 => val & 0xFF,
        ElemTy::U16 => val & 0xFFFF,
        ElemTy::U32 | ElemTy::F32 => val & 0xFFFF_FFFF,
        _ => val,
    }
}

fn find_input_decl(sd: &ScriptData, base: &str) -> Option<usize> {
    if let Some(&idx) = sd.decl_map.get(base)
        && sd.defs[idx].is_none()
    {
        return Some(idx);
    }
    sd.decls.iter().enumerate().find_map(|(idx, d)| {
        if sd.defs[idx].is_some() {
            return None;
        }
        let rest = d.name.strip_prefix(base)?.strip_prefix('_')?;
        (!rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())).then_some(idx)
    })
}

fn seed_buf_elem(rng: &mut SplitMix64, is_f32_buf: bool) -> u128 {
    let raw = rng.next_u64();
    if is_f32_buf {
        let exp = (126 + (raw % 5)) as u32;
        let frac = raw & 0x7F_FFFF;
        u128::from((exp << 23) | (frac as u32))
    } else {
        u128::from(raw)
    }
}

fn buf_elem_ty(sd: &ScriptData, ir: &Function, decl_idx: usize) -> Option<ElemTy> {
    sd.decls[decl_idx]
        .name
        .strip_prefix("buf_mem_")
        .and_then(|s| s.split('_').next())
        .and_then(|s| s.parse::<usize>().ok())
        .and_then(|b_id| ir.bufs.get(b_id))
        .map(|b| b.elem_ty)
}

pub(super) fn seed_init_env(
    sd: &ScriptData,
    ir: &Function,
    rng: &mut SplitMix64,
    large_n: bool,
) -> Vec<EvalVal> {
    let n_decls = sd.decls.len();
    let mut env: Vec<EvalVal> = (0..n_decls)
        .map(|i| {
            let d = &sd.decls[i];
            if d.is_array {
                let is_f32_buf = buf_elem_ty(sd, ir, i) == Some(ElemTy::F32);
                let mut map = HashMap::new();
                for k in 0u128..128 {
                    map.insert(k, seed_buf_elem(rng, is_f32_buf));
                }
                EvalVal::Arr(map, rng.next_u64(), d.arr_elem_width.unwrap_or(64))
            } else if d.is_fp32 {
                EvalVal::Fp32(0x3FC0_0000)
            } else if let Some(w) = d.bv_width {
                if w <= 128 {
                    EvalVal::Bv(0, w)
                } else {
                    EvalVal::BvWide([0; 4], w)
                }
            } else if d.is_bool {
                EvalVal::Bv(0, 1)
            } else {
                EvalVal::Other
            }
        })
        .collect();

    let mut scalar_tys = Vec::new();
    let mut scalar_doms = Vec::new();
    let root = &ir.regions[ir.root_region];
    for (idx, &arg_id) in root.arguments.iter().enumerate() {
        let node = &ir.nodes[arg_id];
        let is_buf = ir.params.get(idx).and_then(|p| p.buf).is_some() || node.ty.is_mem_token();
        if !is_buf {
            let mut dom = node.ty.natural_domain();
            if let Some(p) = ir.params.get(idx) {
                dom = dom.meet(p.domain);
            }
            if let Some(h) = node.domain_hint {
                dom = dom.meet(h);
            }
            scalar_tys.push(node.ty);
            scalar_doms.push(dom);
        }
    }

    for (s_idx, (&ty, &dom)) in scalar_tys.iter().zip(scalar_doms.iter()).enumerate() {
        let val: u64 = if ty == ElemTy::F32 {
            let exp = (126 + (rng.next_u64() % 4)) as u32;
            let frac = (rng.next_u64() & 0x7F_FFFF) as u32;
            u64::from((exp << 23) | frac)
        } else if dom.lo == dom.hi && !dom.is_empty() {
            dom.lo as u64
        } else {
            let hi = dom.hi.min(i128::from(u32::MAX)) as i128;
            let lo = dom.lo.max(if hi >= 16 { 16 } else { 5 }) as i128;
            if large_n && s_idx == 0 && hi >= 5000 {
                5000
            } else if large_n && hi >= 4096 && lo <= 4096 {
                4096
            } else if hi > lo {
                let span = (hi - lo).min(1_000_000) as u64;
                let off = ((u128::from(rng.next_u64()) * u128::from(span.max(1))) >> 64) as u64;
                (lo as u64).wrapping_add(off)
            } else {
                5 + (rng.next_u64() % 64)
            }
        };
        let name = format!("in_arg_{s_idx}");
        if let Some(idx) = find_input_decl(sd, &name) {
            let w = sd.decls[idx].bv_width.unwrap_or(64);
            let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
            env[idx] = EvalVal::Bv(u128::from(val & mask), w);
        }
    }

    let n_bufs = ir.bufs.len();
    for (b_idx, decl) in ir.bufs.iter().enumerate() {
        let len_val = decl.known_len().unwrap_or_else(|| {
            if large_n {
                128 + n_bufs.saturating_sub(1).saturating_sub(b_idx) * 16
            } else {
                64 + b_idx * 16
            }
        });
        let name = format!("buf_len_{b_idx}");
        if let Some(idx) = find_input_decl(sd, &name) {
            env[idx] = EvalVal::Bv(u128::from(len_val as u64), 64);
        }
    }
    for (idx, decl) in sd.decls.iter().enumerate() {
        if sd.defs[idx].is_none()
            && decl.name.starts_with("byte_init_")
            && let Some(w) = decl.bv_width
        {
            let v = rng.next_u64();
            env[idx] = if w <= 128 {
                EvalVal::Bv(u128::from(v), w)
            } else {
                EvalVal::BvWide([u128::from(v), 0, 0, 0], w)
            };
        }
    }
    env
}

pub(super) fn equalize_dyn_buf_lens(
    sd: &ScriptData,
    ir: &Function,
    env: &mut [EvalVal],
    eq_len: u64,
) {
    for (b_idx, decl) in ir.bufs.iter().enumerate() {
        if decl.known_len().is_none()
            && let Some(idx) = find_input_decl(sd, &format!("buf_len_{b_idx}"))
        {
            env[idx] = EvalVal::Bv(u128::from(eq_len), 64);
        }
    }
}

/// Replaces `0..128` elements of same-`ElemTy` multi-buffer arrays with shared
/// deterministic `SplitMix64` prefixes so prefix-matching scans advance cleanly.
pub(super) fn equalize_same_ty_buf_prefixes(
    sd: &ScriptData,
    ir: &Function,
    env: &mut [EvalVal],
    rng: &mut SplitMix64,
) {
    if ir.bufs.len() < 2 {
        return;
    }
    let mut shared_by_ty: HashMap<ElemTy, Vec<u128>> = HashMap::new();
    for (i, a) in ir.bufs.iter().enumerate() {
        if shared_by_ty.contains_key(&a.elem_ty) {
            continue;
        }
        if ir.bufs[i + 1..].iter().any(|b| b.elem_ty == a.elem_ty) {
            let is_f32 = a.elem_ty == ElemTy::F32;
            let vals = (0..128).map(|_| seed_buf_elem(rng, is_f32)).collect();
            shared_by_ty.insert(a.elem_ty, vals);
        }
    }
    if shared_by_ty.is_empty() {
        return;
    }
    for i in 0..sd.decls.len() {
        let Some(ty) = buf_elem_ty(sd, ir, i) else {
            continue;
        };
        let Some(vals) = shared_by_ty.get(&ty) else {
            continue;
        };
        if let EvalVal::Arr(map, _, _) = &mut env[i] {
            for (k, &v) in vals.iter().enumerate() {
                map.insert(k as u128, v);
            }
        }
    }
}

/// Unmodified x86-64 storage location pinned to its prologue SMT expression by `P_inv_x86`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum X86PinLoc {
    Gpr(u8),
    Ymm(u8),
    XmmLo32(u8),
    Stack64(i64),
    VecStack256(i64),
}

pub(crate) fn is_x86_loc_unmodified(
    loc: &X86PinLoc,
    sym: &ExecState,
    next: &ExecState,
    exit: Option<&ExecState>,
) -> bool {
    match loc {
        X86PinLoc::Gpr(r) => {
            let s = &sym.regs[usize::from(*r)].bv;
            next.regs[usize::from(*r)].bv == *s
                && exit.is_none_or(|e| e.regs[usize::from(*r)].bv == *s)
        }
        X86PinLoc::Ymm(r) | X86PinLoc::XmmLo32(r) => {
            let s = &sym.ymms[usize::from(*r)];
            next.ymms[usize::from(*r)] == *s && exit.is_none_or(|e| e.ymms[usize::from(*r)] == *s)
        }
        X86PinLoc::Stack64(off) => sym.stack.get(off).is_some_and(|sv| {
            next.stack.get(off).is_some_and(|nv| nv.bv == sv.bv)
                && exit.is_none_or(|e| e.stack.get(off).is_some_and(|ev| ev.bv == sv.bv))
        }),
        X86PinLoc::VecStack256(off) => sym.vec_stack.get(off).is_some_and(|sv| {
            next.vec_stack.get(off) == Some(sv)
                && exit.is_none_or(|e| e.vec_stack.get(off) == Some(sv))
        }),
    }
}

pub(crate) fn x86_pin_matches_state(loc: &X86PinLoc, pro_bv: &str, st: &ExecState) -> bool {
    match loc {
        X86PinLoc::Gpr(r) => st.regs[usize::from(*r)].bv == pro_bv,
        X86PinLoc::Ymm(r) => st.ymms[usize::from(*r)] == pro_bv,
        X86PinLoc::XmmLo32(r) => extract(31, 0, &st.ymms[usize::from(*r)]) == pro_bv,
        X86PinLoc::Stack64(off) => st.stack.get(off).is_some_and(|sv| sv.bv == pro_bv),
        X86PinLoc::VecStack256(off) => st.vec_stack.get(off).is_some_and(|bv| bv == pro_bv),
    }
}

pub(crate) fn collect_x86_pins(
    pro: &ExecState,
    sym: &ExecState,
    next: &ExecState,
    exit: Option<&ExecState>,
) -> Vec<(X86PinLoc, String)> {
    let mut pins = Vec::new();
    for r in 0..16u8 {
        if pro.regs[usize::from(r)].ptr.is_none() {
            let loc = X86PinLoc::Gpr(r);
            if is_x86_loc_unmodified(&loc, sym, next, exit) {
                pins.push((loc, pro.regs[usize::from(r)].bv.clone()));
            }
        }
        let yloc = X86PinLoc::Ymm(r);
        if is_x86_loc_unmodified(&yloc, sym, next, exit) {
            pins.push((yloc, pro.ymms[usize::from(r)].clone()));
        }
    }
    for (&off, sv) in &pro.stack {
        let loc = X86PinLoc::Stack64(off);
        if sv.ptr.is_none() && is_x86_loc_unmodified(&loc, sym, next, exit) {
            pins.push((loc, sv.bv.clone()));
        }
    }
    for (&off, bv) in &pro.vec_stack {
        let loc = X86PinLoc::VecStack256(off);
        if is_x86_loc_unmodified(&loc, sym, next, exit) {
            pins.push((loc, bv.clone()));
        }
    }
    pins
}

pub(crate) fn build_x86_pin_eqs(pins: &[(X86PinLoc, String)], st: &ExecState) -> Vec<String> {
    pins.iter()
        .map(|(loc, pro_bv)| match loc {
            X86PinLoc::Gpr(r) => bveq(&st.regs[usize::from(*r)].bv, pro_bv),
            X86PinLoc::Ymm(r) => bveq(&st.ymms[usize::from(*r)], pro_bv),
            X86PinLoc::XmmLo32(r) => bveq(&extract(31, 0, &st.ymms[usize::from(*r)]), pro_bv),
            X86PinLoc::Stack64(off) => st
                .stack
                .get(off)
                .map_or_else(|| "false".to_owned(), |sv| bveq(&sv.bv, pro_bv)),
            X86PinLoc::VecStack256(off) => st
                .vec_stack
                .get(off)
                .map_or_else(|| "false".to_owned(), |bv| bveq(bv, pro_bv)),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::ir::{BufAccess, BufDecl, ValueDomain};
    use crate::tv::x86_decode::cutpoint::eval::parse_script_data;

    #[test]
    fn seed_init_env_assigns_distinct_order_reversing_buf_lens() {
        let mut ir = Function::new("two_dyn_bufs");
        for (name, access) in [("src", BufAccess::ReadOnly), ("dst", BufAccess::MutNoAlias)] {
            ir.add_buf(BufDecl {
                id: 0,
                name: name.to_owned(),
                access,
                elem_ty: ElemTy::U8,
                lanes: 1,
                static_len: None,
                domain: ValueDomain::top(),
                pre_init: true,
                alias_group: 0,
            });
        }
        let sd = parse_script_data(
            "(declare-const buf_len_0 (_ BitVec 64))\n\
             (declare-const buf_len_1 (_ BitVec 64))\n",
            false,
        )
        .expect("parse script");
        let mut rng0 = SplitMix64::new(0x9E37_79B9_7F4A_7C15);
        let mut rng1 = SplitMix64::new(0x9E37_79B9_7F4A_7C15);
        let env0 = seed_init_env(&sd, &ir, &mut rng0, false);
        let env1 = seed_init_env(&sd, &ir, &mut rng1, true);
        let p0 = (
            eval_sym(&sd, &env0, "buf_len_0"),
            eval_sym(&sd, &env1, "buf_len_0"),
        );
        let p1 = (
            eval_sym(&sd, &env0, "buf_len_1"),
            eval_sym(&sd, &env1, "buf_len_1"),
        );
        let p_min = (p0.0.min(p1.0), p0.1.min(p1.1));
        let p_max = (p0.0.max(p1.0), p0.1.max(p1.1));
        assert_eq!(p0, (64, 144));
        assert_eq!(p1, (80, 128));
        assert_eq!(p_min, (64, 128));
        assert_eq!(p_max, (80, 144));
        assert_eq!(HashSet::from([p0, p1, p_min, p_max]).len(), 4);
    }

    #[test]
    fn x86_pin_matches_state_rejects_uninitialized_ymm_and_accepts_shared_gpr() {
        use std::collections::BTreeMap;

        use crate::tv::rvsdg_bv::StoreSlots;
        use crate::tv::x86_decode::state::{FlagsState, RegVal};

        let mut regs: [RegVal; 16] =
            std::array::from_fn(|r| RegVal::sym(format!("byte_init_r{r}")));
        regs[1] = RegVal::sym("xpro_12_p31_42".to_owned());
        let ymms: [String; 16] = std::array::from_fn(|r| format!("byte_init_ymm{r}_24"));
        let st = ExecState {
            regs,
            ymms,
            zmms: BTreeMap::new(),
            flags: FlagsState::initial(),
            rsp_off: 0,
            stack: BTreeMap::new(),
            vec_stack: BTreeMap::new(),
            mems: Vec::new(),
            store_slots: StoreSlots::new(0),
            back_edge_counts: BTreeMap::new(),
        };
        assert!(!x86_pin_matches_state(
            &X86PinLoc::Ymm(0),
            "xpro_19_p58_vbcast_49",
            &st
        ));
        assert!(x86_pin_matches_state(
            &X86PinLoc::Gpr(1),
            "xpro_12_p31_42",
            &st
        ));
    }
}
