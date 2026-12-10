//! Sound CFG abstract interpreter proving UTF-8 ASCII-closed `char` predicates
//! (`p(c) == false` for all `c >= 0x80`).

use crate::ir::ElemTy;

use super::super::cfg::analyze_cfg;
use super::super::{MirBinOp, MirFn, MirOperand, MirProj, MirRvalue, MirStmt, MirTerm};
use super::MirCtx;
use super::const_table::{RANGE_INCLUSIVE_SENTINEL_LEN, decode_le_scalar};
use super::iter::mir_callee_method;
use super::place_call::resolve_callee_idx;
use super::str_iter::PredTarget;

#[derive(Clone, PartialEq, Eq)]
enum AbsVal {
    CharHi,
    ConstInt(i128),
    BoolFalse,
    BoolTrue,
    BoolUnknown,
    Ref(usize),
    RangeInclChar { hi: i128 },
    ConstCharSlice { max_ch: i128 },
    ConstAsciiStr,
    Unknown,
}

fn abs_join(a: &AbsVal, b: &AbsVal) -> AbsVal {
    if a == b {
        return a.clone();
    }
    match (a, b) {
        (
            AbsVal::BoolFalse | AbsVal::BoolTrue | AbsVal::BoolUnknown,
            AbsVal::BoolFalse | AbsVal::BoolTrue | AbsVal::BoolUnknown,
        ) => AbsVal::BoolUnknown,
        _ => AbsVal::Unknown,
    }
}

fn abs_eval_op(op: &MirOperand, env: &[AbsVal]) -> AbsVal {
    match op {
        MirOperand::ConstInt(v, ElemTy::Bool) => {
            if *v == 0 {
                AbsVal::BoolFalse
            } else {
                AbsVal::BoolTrue
            }
        }
        MirOperand::ConstInt(v, ty) => AbsVal::ConstInt(ty.cast_i128(i128::from(*v))),
        MirOperand::ConstTable(ty, len, bytes) if *len == RANGE_INCLUSIVE_SENTINEL_LEN => {
            if let (Some(lo_raw), Some(hi_raw)) = (
                decode_le_scalar(bytes, 0, *ty),
                decode_le_scalar(bytes, 1, *ty),
            ) {
                let lo = ty.cast_i128(i128::from(lo_raw));
                let hi = ty.cast_i128(i128::from(hi_raw));
                if lo <= hi {
                    AbsVal::RangeInclChar { hi }
                } else {
                    AbsVal::RangeInclChar { hi: -1 }
                }
            } else {
                AbsVal::Unknown
            }
        }
        MirOperand::ConstTable(ElemTy::U32, len, bytes) => {
            let mut mx = -1i128;
            for i in 0..*len {
                let Some(v) = decode_le_scalar(bytes, i, ElemTy::U32) else {
                    return AbsVal::Unknown;
                };
                mx = mx.max(ElemTy::U32.cast_i128(i128::from(v)));
            }
            AbsVal::ConstCharSlice { max_ch: mx }
        }
        MirOperand::ConstTable(ElemTy::U8, len, bytes)
            if *len <= 64 && bytes.len() == *len && bytes.iter().all(|&b| b <= 0x7F) =>
        {
            AbsVal::ConstAsciiStr
        }
        MirOperand::Copy(p) | MirOperand::Move(p) => {
            let Some(mut cur) = env.get(p.local).cloned() else {
                return AbsVal::Unknown;
            };
            for proj in &p.projs {
                cur = match (proj, cur) {
                    (MirProj::Deref, AbsVal::Ref(t)) => {
                        env.get(t).cloned().unwrap_or(AbsVal::Unknown)
                    }
                    (
                        MirProj::Deref,
                        v
                        @ (AbsVal::CharHi | AbsVal::ConstCharSlice { .. } | AbsVal::ConstAsciiStr),
                    ) => v,
                    _ => return AbsVal::Unknown,
                };
            }
            cur
        }
        _ => AbsVal::Unknown,
    }
}

fn abs_cmp_char_hi(op: MirBinOp, k: i128, char_on_lhs: bool) -> AbsVal {
    let eff = if char_on_lhs {
        op
    } else {
        match op {
            MirBinOp::Lt => MirBinOp::Gt,
            MirBinOp::Le => MirBinOp::Ge,
            MirBinOp::Gt => MirBinOp::Lt,
            MirBinOp::Ge => MirBinOp::Le,
            other => other,
        }
    };
    match eff {
        MirBinOp::Eq if k < 0x80 => AbsVal::BoolFalse,
        MirBinOp::Ne if k < 0x80 => AbsVal::BoolTrue,
        MirBinOp::Lt if k <= 0x80 => AbsVal::BoolFalse,
        MirBinOp::Le if k < 0x80 => AbsVal::BoolFalse,
        MirBinOp::Gt if k < 0x80 => AbsVal::BoolTrue,
        MirBinOp::Ge if k <= 0x80 => AbsVal::BoolTrue,
        _ => AbsVal::BoolUnknown,
    }
}

fn abs_eval_rval(rval: &MirRvalue, env: &[AbsVal]) -> AbsVal {
    match rval {
        MirRvalue::Use(op) => abs_eval_op(op, env),
        MirRvalue::Cast(op, to) | MirRvalue::Transmute(op, to) => {
            let v = abs_eval_op(op, env);
            match v {
                AbsVal::CharHi
                    if matches!(to, ElemTy::U32 | ElemTy::U64 | ElemTy::I32 | ElemTy::I64) =>
                {
                    AbsVal::CharHi
                }
                AbsVal::ConstInt(k) => AbsVal::ConstInt(to.cast_i128(k)),
                _ => AbsVal::Unknown,
            }
        }
        MirRvalue::Ref(p) if p.projs.is_empty() => AbsVal::Ref(p.local),
        MirRvalue::UnaryNot(op) => match abs_eval_op(op, env) {
            AbsVal::BoolFalse => AbsVal::BoolTrue,
            AbsVal::BoolTrue => AbsVal::BoolFalse,
            _ => AbsVal::BoolUnknown,
        },
        MirRvalue::Binary(op, lhs, rhs) => {
            let a = abs_eval_op(lhs, env);
            let b = abs_eval_op(rhs, env);
            match (op, a, b) {
                (MirBinOp::BitAnd, AbsVal::BoolFalse, _)
                | (MirBinOp::BitAnd, _, AbsVal::BoolFalse) => AbsVal::BoolFalse,
                (MirBinOp::BitAnd, AbsVal::BoolTrue, AbsVal::BoolTrue) => AbsVal::BoolTrue,
                (MirBinOp::BitOr, AbsVal::BoolFalse, AbsVal::BoolFalse) => AbsVal::BoolFalse,
                (MirBinOp::BitOr, AbsVal::BoolTrue, _) | (MirBinOp::BitOr, _, AbsVal::BoolTrue) => {
                    AbsVal::BoolTrue
                }
                (
                    op @ (MirBinOp::Eq | MirBinOp::Ne),
                    a @ (AbsVal::BoolFalse | AbsVal::BoolTrue),
                    b @ (AbsVal::BoolFalse | AbsVal::BoolTrue),
                ) => {
                    if (a == b) == (*op == MirBinOp::Eq) {
                        AbsVal::BoolTrue
                    } else {
                        AbsVal::BoolFalse
                    }
                }
                (
                    op @ (MirBinOp::Eq
                    | MirBinOp::Ne
                    | MirBinOp::Lt
                    | MirBinOp::Le
                    | MirBinOp::Gt
                    | MirBinOp::Ge),
                    AbsVal::CharHi,
                    AbsVal::ConstInt(k),
                ) => abs_cmp_char_hi(*op, k, true),
                (
                    op @ (MirBinOp::Eq
                    | MirBinOp::Ne
                    | MirBinOp::Lt
                    | MirBinOp::Le
                    | MirBinOp::Gt
                    | MirBinOp::Ge),
                    AbsVal::ConstInt(k),
                    AbsVal::CharHi,
                ) => abs_cmp_char_hi(*op, k, false),
                _ => AbsVal::Unknown,
            }
        }
        _ => AbsVal::Unknown,
    }
}

fn abs_unwrap_ref(val: AbsVal, env: &[AbsVal]) -> AbsVal {
    match val {
        AbsVal::Ref(t) => env.get(t).cloned().unwrap_or(AbsVal::Unknown),
        other => other,
    }
}

fn abs_eval_call(
    ctx: &MirCtx<'_>,
    caller: &MirFn,
    callee: &str,
    args: &[MirOperand],
    env: &[AbsVal],
    depth: usize,
) -> Option<AbsVal> {
    let method = mir_callee_method(callee);
    if callee.contains("char>::") && method.starts_with("is_ascii") && args.len() == 1 {
        let arg = abs_unwrap_ref(abs_eval_op(&args[0], env), env);
        return Some(if arg == AbsVal::CharHi {
            AbsVal::BoolFalse
        } else {
            AbsVal::BoolUnknown
        });
    }
    if callee.contains("RangeInclusive") && method == "new" && args.len() == 2 {
        return Some(match abs_eval_op(&args[1], env) {
            AbsVal::ConstInt(hi) => AbsVal::RangeInclChar { hi },
            _ => AbsVal::Unknown,
        });
    }
    if callee.contains("RangeInclusive") && method == "contains" && args.len() == 2 {
        let r = abs_unwrap_ref(abs_eval_op(&args[0], env), env);
        let c = abs_unwrap_ref(abs_eval_op(&args[1], env), env);
        return Some(match (r, c) {
            (AbsVal::RangeInclChar { hi }, AbsVal::CharHi) if hi < 0x80 => AbsVal::BoolFalse,
            _ => AbsVal::BoolUnknown,
        });
    }
    if callee.contains("slice") && method == "contains" && args.len() == 2 {
        let s = abs_unwrap_ref(abs_eval_op(&args[0], env), env);
        let c = abs_unwrap_ref(abs_eval_op(&args[1], env), env);
        return Some(match (s, c) {
            (AbsVal::ConstCharSlice { max_ch }, AbsVal::CharHi) if max_ch < 0x80 => {
                AbsVal::BoolFalse
            }
            _ => AbsVal::BoolUnknown,
        });
    }
    if let Some((haystack, needle)) =
        if callee.contains("str") && method == "contains" && args.len() == 2 {
            Some((&args[0], &args[1]))
        } else if callee.contains("Pattern")
            && callee.contains("char")
            && method == "is_contained_in"
            && args.len() == 2
        {
            Some((&args[1], &args[0]))
        } else {
            None
        }
    {
        let h = abs_unwrap_ref(abs_eval_op(haystack, env), env);
        let n = abs_unwrap_ref(abs_eval_op(needle, env), env);
        return Some(match (h, n) {
            (AbsVal::ConstAsciiStr, AbsVal::CharHi) => AbsVal::BoolFalse,
            _ => AbsVal::BoolUnknown,
        });
    }
    if callee.contains("char>::") && method == "eq_ignore_ascii_case" && args.len() == 2 {
        let a = abs_unwrap_ref(abs_eval_op(&args[0], env), env);
        let b = abs_unwrap_ref(abs_eval_op(&args[1], env), env);
        return Some(match (a, b) {
            (AbsVal::CharHi, AbsVal::ConstInt(k)) | (AbsVal::ConstInt(k), AbsVal::CharHi)
                if k < 0x80 =>
            {
                AbsVal::BoolFalse
            }
            _ => AbsVal::BoolUnknown,
        });
    }
    if depth < 4
        && let Some(idx) = resolve_callee_idx(ctx, caller, callee, method)
    {
        let sub = &ctx.mir_fns[idx];
        let sub_args: Vec<AbsVal> = args.iter().map(|a| abs_eval_op(a, env)).collect();
        return Some(abs_eval_fn_hi(ctx, sub, &sub_args, depth + 1));
    }
    None
}

fn abs_eval_fn_hi(ctx: &MirCtx<'_>, mir_fn: &MirFn, args: &[AbsVal], depth: usize) -> AbsVal {
    if mir_fn.blocks.is_empty() || mir_fn.blocks.len() > 32 {
        return AbsVal::Unknown;
    }
    let (loops, _, _) = analyze_cfg(&mir_fn.blocks);
    if !loops.is_empty() {
        return AbsVal::Unknown;
    }
    let mut init = vec![AbsVal::Unknown; mir_fn.locals.len()];
    for (i, v) in args.iter().enumerate() {
        if i + 1 < init.len() {
            init[i + 1] = v.clone();
        }
    }
    let mut in_envs: Vec<Option<Vec<AbsVal>>> = vec![None; mir_fn.blocks.len()];
    in_envs[0] = Some(init);
    let mut work = vec![0usize];
    let mut ret_abs: Option<AbsVal> = None;
    let mut steps = 0usize;
    while let Some(bb) = work.pop() {
        steps += 1;
        if steps > 128 {
            return AbsVal::Unknown;
        }
        let Some(block) = mir_fn.blocks.get(bb).filter(|b| !b.is_cleanup) else {
            return AbsVal::Unknown;
        };
        let mut env = in_envs[bb].clone().unwrap_or_default();
        for stmt in &block.stmts {
            if let MirStmt::Assign(p, rv) = stmt {
                if !p.projs.is_empty() || p.local >= env.len() {
                    return AbsVal::Unknown;
                }
                env[p.local] = abs_eval_rval(rv, &env);
            }
        }
        let mut push_edge = |dst: usize, next_env: Vec<AbsVal>| -> bool {
            if dst >= in_envs.len() {
                return false;
            }
            match &mut in_envs[dst] {
                None => {
                    in_envs[dst] = Some(next_env);
                    work.push(dst);
                }
                Some(prev) => {
                    let mut changed = false;
                    for (pv, nv) in prev.iter_mut().zip(next_env.iter()) {
                        let j = abs_join(pv, nv);
                        if j != *pv {
                            *pv = j;
                            changed = true;
                        }
                    }
                    if changed {
                        work.push(dst);
                    }
                }
            }
            true
        };
        match &block.term {
            MirTerm::Goto(t) => {
                if !push_edge(*t, env) {
                    return AbsVal::Unknown;
                }
            }
            MirTerm::Return => {
                let rv = env.first().cloned().unwrap_or(AbsVal::Unknown);
                ret_abs = Some(match &ret_abs {
                    None => rv,
                    Some(prev) => abs_join(prev, &rv),
                });
            }
            MirTerm::Assert(_, _, _, t) => {
                if !push_edge(*t, env) {
                    return AbsVal::Unknown;
                }
            }
            MirTerm::Call(callee, cargs, dest, t) => {
                if !dest.projs.is_empty() || dest.local >= env.len() {
                    return AbsVal::Unknown;
                }
                let Some(cv) = abs_eval_call(ctx, mir_fn, callee, cargs, &env, depth) else {
                    return AbsVal::Unknown;
                };
                env[dest.local] = cv;
                if !push_edge(*t, env) {
                    return AbsVal::Unknown;
                }
            }
            MirTerm::SwitchInt(disc, targets, otherwise) => {
                let dv = abs_eval_op(disc, &env);
                let mut succs: Vec<usize> = Vec::new();
                match dv {
                    AbsVal::BoolFalse => {
                        let dst = targets
                            .iter()
                            .find(|&&(k, _)| k == 0)
                            .map_or(*otherwise, |&(_, b)| b);
                        succs.push(dst);
                    }
                    AbsVal::BoolTrue => {
                        let mut any_non0 = false;
                        for &(k, b) in targets {
                            if k != 0 {
                                succs.push(b);
                                any_non0 = true;
                            }
                        }
                        if !any_non0 || !targets.iter().any(|&(k, _)| k != 0) {
                            succs.push(*otherwise);
                        }
                    }
                    AbsVal::CharHi => {
                        for &(k, b) in targets {
                            if k >= 0x80 {
                                succs.push(b);
                            }
                        }
                        succs.push(*otherwise);
                    }
                    _ => {
                        for &(_, b) in targets {
                            succs.push(b);
                        }
                        succs.push(*otherwise);
                    }
                }
                for dst in succs {
                    if !push_edge(dst, env.clone()) {
                        return AbsVal::Unknown;
                    }
                }
            }
            MirTerm::Unreachable | MirTerm::CallDiverge(_, _, _) | MirTerm::Drop(_, _) => {
                return AbsVal::Unknown;
            }
        }
    }
    ret_abs.unwrap_or(AbsVal::Unknown)
}

pub(super) fn is_ascii_closed_char_pred(ctx: &MirCtx<'_>, target: PredTarget<'_>) -> bool {
    match target {
        PredTarget::BuiltinAscii { .. } => true,
        PredTarget::MirFn {
            idx,
            has_closure_env,
        } => {
            let f = &ctx.mir_fns[idx];
            let args = if has_closure_env {
                vec![AbsVal::Unknown, AbsVal::CharHi]
            } else {
                vec![AbsVal::CharHi]
            };
            abs_eval_fn_hi(ctx, f, &args, 0) == AbsVal::BoolFalse
        }
    }
}
