//! Structural MIR lowering for `slice::as_chunks::<N>()` zero-byte scans
//! (`agda/ZeroSliceChunksTransport.agda`).
//!
//! Recognizes name-oblivious chunk-plus-remainder byte-zero predicates:
//! - `(chunks, rem) = bytes.as_chunks::<N>()` (`N in {2, 4, 8}`)
//! - `chunks` checked via `.iter().all(|&w| u{16,32,64}::from_{ne,le,be}_bytes(w) == 0)`
//!   or `.iter().fold(0, |acc, w| acc | u{16,32,64}::from_{ne,le,be}_bytes(*w)) == 0`
//! - short-circuited `&&` with `rem` checked via `.iter().all(|&b| b == 0)`
//!   or `.iter().fold(0_u8, |acc, b| acc | b) == 0`
//!
//! Lowers directly to the canonical `Gamma(0 < len) -> Theta` byte-zero scan RVSDG,
//! which compiles through `monoid_avx2` (`128 B` 4x `vpor` + `32 B` + `16 B` + `1 B`)
//! and is certified fail-closed by Z3 emitted-byte translation validation.

use std::collections::BTreeMap;

use crate::fe::buf_len_node;
use super::RvsdgEmit as _;
use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind};

use super::super::{
    MirBinOp, MirBlock, MirFn, MirOperand, MirPlace, MirProj, MirRvalue, MirStmt, MirTerm, MirTy,
};
use super::{LowerState, MirCtx, MirVal};

fn op_local(op: &MirOperand) -> Option<usize> {
    match op {
        MirOperand::Copy(p) | MirOperand::Move(p) if p.projs.is_empty() => Some(p.local),
        _ => None,
    }
}

fn is_const_zero(op: &MirOperand) -> bool {
    matches!(op, MirOperand::ConstInt(0, _))
}

fn parse_as_chunks_n(callee: &str) -> Option<usize> {
    let idx = callee.find("::as_chunks::<")?;
    let rest = &callee[idx + "::as_chunks::<".len()..];
    let end = rest.find('>')?;
    let n: usize = rest[..end].trim().parse().ok()?;
    matches!(n, 2 | 4 | 8).then_some(n)
}

fn is_from_bytes_of_width(callee: &str, width_bytes: usize) -> bool {
    let expected_ty = match width_bytes {
        2 => "u16",
        4 => "u32",
        8 => "u64",
        _ => return false,
    };
    let ok_method = callee.ends_with("::from_ne_bytes")
        || callee.ends_with("::from_le_bytes")
        || callee.ends_with("::from_be_bytes");
    ok_method && callee.contains(&format!("impl {expected_ty}>"))
}

fn resolve_closure_fn<'a>(
    mir_fn: &MirFn,
    mir_fns: &'a [MirFn],
    callee: &str,
    idx_hint: usize,
) -> Option<&'a MirFn> {
    let prefix = format!("{}::{{closure#", mir_fn.name);
    let mut matches: Vec<&MirFn> = mir_fns
        .iter()
        .filter(|f| f.name.starts_with(&prefix))
        .collect();
    if let Some(start) = callee.find("{closure@")
        && let Some(end) = callee[start..].find('}')
    {
        let span_sig = &callee[start..start + end + 1];
        if let Some(found) = matches.iter().find(|f| {
            f.locals
                .get(1)
                .is_some_and(|l| l.raw_ty.contains(span_sig))
        }) {
            return Some(*found);
        }
    }
    matches.sort_by(|a, b| a.name.cmp(&b.name));
    matches.get(idx_hint).copied()
}

fn trace_deref_copy_aliases(blk: &MirBlock, param_local: usize) -> Vec<usize> {
    let mut out = vec![param_local];
    for st in &blk.stmts {
        if let MirStmt::Assign(dst, MirRvalue::Use(MirOperand::Copy(src) | MirOperand::Move(src))) =
            st
            && dst.projs.is_empty()
            && out.contains(&src.local)
            && (src.projs.is_empty() || src.projs == [MirProj::Deref])
        {
            out.push(dst.local);
        }
    }
    out
}

fn verify_chunk_all_closure(clos: &MirFn, width_bytes: usize) -> bool {
    if clos.arg_count != 2
        || !matches!(clos.locals.first().map(|l| &l.ty), Some(MirTy::Scalar(ElemTy::Bool)))
    {
        return false;
    }
    let Some(bb0) = clos.blocks.first() else {
        return false;
    };
    let word_aliases = trace_deref_copy_aliases(bb0, 2);
    let MirTerm::Call(callee, args, dest, next_bb) = &bb0.term else {
        return false;
    };
    if !is_from_bytes_of_width(callee, width_bytes)
        || args.len() != 1
        || !dest.projs.is_empty()
        || !op_local(&args[0]).is_some_and(|l| word_aliases.contains(&l))
    {
        return false;
    }
    let word_val = dest.local;
    let Some(bb1) = clos.blocks.iter().find(|b| b.id == *next_bb) else {
        return false;
    };
    if !matches!(bb1.term, MirTerm::Return) {
        return false;
    }
    bb1.stmts.iter().any(|st| {
        matches!(
            st,
            MirStmt::Assign(
                MirPlace { local: 0, projs },
                MirRvalue::Binary(MirBinOp::Eq, a, b)
            ) if projs.is_empty()
                && ((op_local(a) == Some(word_val) && is_const_zero(b))
                    || (op_local(b) == Some(word_val) && is_const_zero(a)))
        )
    })
}

fn verify_chunk_fold_closure(clos: &MirFn, width_bytes: usize) -> bool {
    if clos.arg_count != 3 {
        return false;
    }
    let Some(bb0) = clos.blocks.first() else {
        return false;
    };
    let word_aliases = trace_deref_copy_aliases(bb0, 3);
    let MirTerm::Call(callee, args, dest, next_bb) = &bb0.term else {
        return false;
    };
    if !is_from_bytes_of_width(callee, width_bytes)
        || args.len() != 1
        || !dest.projs.is_empty()
        || !op_local(&args[0]).is_some_and(|l| word_aliases.contains(&l))
    {
        return false;
    }
    let word_val = dest.local;
    let Some(bb1) = clos.blocks.iter().find(|b| b.id == *next_bb) else {
        return false;
    };
    if !matches!(bb1.term, MirTerm::Return) {
        return false;
    }
    bb1.stmts.iter().any(|st| {
        matches!(
            st,
            MirStmt::Assign(
                MirPlace { local: 0, projs },
                MirRvalue::Binary(MirBinOp::BitOr, a, b)
            ) if projs.is_empty()
                && ((op_local(a) == Some(2) && op_local(b) == Some(word_val))
                    || (op_local(b) == Some(2) && op_local(a) == Some(word_val)))
        )
    })
}

fn verify_rem_all_closure(clos: &MirFn) -> bool {
    if clos.arg_count != 2
        || !matches!(clos.locals.first().map(|l| &l.ty), Some(MirTy::Scalar(ElemTy::Bool)))
    {
        return false;
    }
    let Some(bb0) = clos.blocks.first() else {
        return false;
    };
    if !matches!(bb0.term, MirTerm::Return) {
        return false;
    }
    let aliases = trace_deref_copy_aliases(bb0, 2);
    bb0.stmts.iter().any(|st| {
        matches!(
            st,
            MirStmt::Assign(
                MirPlace { local: 0, projs },
                MirRvalue::Binary(MirBinOp::Eq, a, b)
            ) if projs.is_empty()
                && ((op_local(a).is_some_and(|l| aliases.contains(&l)) && is_const_zero(b))
                    || (op_local(b).is_some_and(|l| aliases.contains(&l)) && is_const_zero(a)))
        )
    })
}

fn verify_rem_fold_closure(clos: &MirFn) -> bool {
    if clos.arg_count != 3
        || !matches!(clos.locals.first().map(|l| &l.ty), Some(MirTy::Scalar(ElemTy::U8)))
    {
        return false;
    }
    let Some(bb0) = clos.blocks.first() else {
        return false;
    };
    match &bb0.term {
        MirTerm::Return => {
            let aliases = trace_deref_copy_aliases(bb0, 3);
            bb0.stmts.iter().any(|st| {
                matches!(
                    st,
                    MirStmt::Assign(
                        MirPlace { local: 0, projs },
                        MirRvalue::Binary(MirBinOp::BitOr, a, b)
                    ) if projs.is_empty()
                        && ((op_local(a) == Some(2)
                            && op_local(b).is_some_and(|l| aliases.contains(&l)))
                            || (op_local(b) == Some(2)
                                && op_local(a).is_some_and(|l| aliases.contains(&l))))
                )
            })
        }
        MirTerm::Call(callee, args, dest, next_bb) => {
            if !callee.ends_with("::bitor")
                || args.len() != 2
                || dest.local != 0
                || !dest.projs.is_empty()
            {
                return false;
            }
            let aliases = trace_deref_copy_aliases(bb0, 3);
            let pair_ok = (op_local(&args[0]) == Some(2)
                && op_local(&args[1]).is_some_and(|l| aliases.contains(&l)))
                || (op_local(&args[1]) == Some(2)
                    && op_local(&args[0]).is_some_and(|l| aliases.contains(&l)));
            pair_ok
                && clos
                    .blocks
                    .iter()
                    .find(|b| b.id == *next_bb)
                    .is_some_and(|b| matches!(b.term, MirTerm::Return))
        }
        _ => false,
    }
}

fn resolve_ref_mut_alias(blk: &MirBlock, local: usize) -> usize {
    for st in &blk.stmts {
        if let MirStmt::Assign(dst, MirRvalue::Ref(src)) = st
            && dst.projs.is_empty()
            && dst.local == local
            && src.projs.is_empty()
        {
            return src.local;
        }
    }
    local
}

fn find_eq_zero_target(blk: &MirBlock, src_local: usize) -> Option<usize> {
    for st in &blk.stmts {
        if let MirStmt::Assign(dst, MirRvalue::Binary(MirBinOp::Eq, a, b)) = st
            && dst.projs.is_empty()
            && ((op_local(a) == Some(src_local) && is_const_zero(b))
                || (op_local(b) == Some(src_local) && is_const_zero(a)))
        {
            return Some(dst.local);
        }
    }
    None
}

fn matches_as_chunks_zero_scan(mir_fn: &MirFn, mir_fns: &[MirFn]) -> Result<(), &'static str> {
    if mir_fn.arg_count != 1
        || !matches!(mir_fn.locals.first().map(|l| &l.ty), Some(MirTy::Scalar(ElemTy::Bool)))
        || !matches!(
            mir_fn.locals.get(1).map(|l| &l.ty),
            Some(MirTy::Ref(false, ElemTy::U8, None, true))
        )
    {
        return Err("sig");
    }
    let bb_map: BTreeMap<usize, &MirBlock> = mir_fn.blocks.iter().map(|b| (b.id, b)).collect();
    let Some(bb0) = bb_map.get(&0) else {
        return Err("no_bb0");
    };
    let MirTerm::Call(callee0, args0, tuple_dst, bb1_id) = &bb0.term else {
        return Err("bb0_not_call");
    };
    let Some(width_bytes) = parse_as_chunks_n(callee0) else {
        return Err("not_as_chunks");
    };
    if args0.len() != 1 || op_local(&args0[0]) != Some(1) || !tuple_dst.projs.is_empty() {
        return Err("as_chunks_args");
    }
    let tup_local = tuple_dst.local;

    let Some(bb1) = bb_map.get(bb1_id) else {
        return Err("no_bb1");
    };
    let (mut chunks_local, mut rem_local) = (None, None);
    for st in &bb1.stmts {
        if let MirStmt::Assign(dst, MirRvalue::Use(MirOperand::Copy(src) | MirOperand::Move(src))) =
            st
            && dst.projs.is_empty()
            && src.local == tup_local
        {
            if src.projs == [MirProj::Field(0)] {
                chunks_local = Some(dst.local);
            } else if src.projs == [MirProj::Field(1)] {
                rem_local = Some(dst.local);
            }
        }
    }
    let (Some(chunks_local), Some(rem_local)) = (chunks_local, rem_local) else {
        return Err("bb1_tuple_proj");
    };
    let MirTerm::Call(iter_c_callee, iter_c_args, iter_c_dst, bb2_id) = &bb1.term else {
        return Err("bb1_not_iter");
    };
    if !iter_c_callee.ends_with("::iter")
        || iter_c_args.len() != 1
        || op_local(&iter_c_args[0]) != Some(chunks_local)
        || !iter_c_dst.projs.is_empty()
    {
        return Err("bb1_iter_args");
    }
    let Some(bb2) = bb_map.get(bb2_id) else {
        return Err("no_bb2");
    };
    let MirTerm::Call(red_c_callee, red_c_args, red_c_dst, bb3_id) = &bb2.term else {
        return Err("bb2_not_call");
    };
    let recv_c = op_local(red_c_args.first().unwrap_or(&MirOperand::ConstUnit))
        .map(|l| resolve_ref_mut_alias(bb2, l));
    if recv_c != Some(iter_c_dst.local) || !red_c_dst.projs.is_empty() {
        return Err("bb2_recv");
    }
    let Some(clos0) = resolve_closure_fn(mir_fn, mir_fns, red_c_callee, 0) else {
        return Err("no_clos0");
    };
    let chunks_is_fold = if red_c_callee.contains(">::all::<") {
        if red_c_args.len() != 2 || !verify_chunk_all_closure(clos0, width_bytes) {
            return Err("clos0_all_fail");
        }
        false
    } else if red_c_callee.contains(">::fold::<") {
        if red_c_args.len() != 3
            || !is_const_zero(&red_c_args[1])
            || !verify_chunk_fold_closure(clos0, width_bytes)
        {
            return Err("clos0_fold_fail");
        }
        true
    } else {
        return Err("bb2_red_kind");
    };

    let Some(bb3) = bb_map.get(bb3_id) else {
        return Err("no_bb3");
    };
    let MirTerm::SwitchInt(sw_op, arms, otherwise_bb) = &bb3.term else {
        return Err("bb3_not_sw");
    };
    if arms.len() != 1 || arms[0].0 != 0 {
        return Err("bb3_sw_arms");
    }
    let (false_bb_id, rem_iter_bb_id) = if chunks_is_fold {
        if let Some(eq_l) = find_eq_zero_target(bb3, red_c_dst.local)
            && op_local(sw_op) == Some(eq_l)
        {
            (arms[0].1, *otherwise_bb)
        } else if op_local(sw_op) == Some(red_c_dst.local) {
            (*otherwise_bb, arms[0].1)
        } else {
            return Err("bb3_eq_zero");
        }
    } else if op_local(sw_op) == Some(red_c_dst.local) {
        (arms[0].1, *otherwise_bb)
    } else {
        return Err("bb3_sw_arms");
    };
    let Some(false_bb) = bb_map.get(&false_bb_id) else {
        return Err("no_false_bb");
    };
    let sets_false = false_bb.stmts.iter().any(|st| {
        matches!(
            st,
            MirStmt::Assign(
                MirPlace { local: 0, projs },
                MirRvalue::Use(MirOperand::ConstInt(0, ElemTy::Bool))
            ) if projs.is_empty()
        )
    });
    let false_ret_ok = match false_bb.term {
        MirTerm::Return => true,
        MirTerm::Goto(ret_bb) => bb_map
            .get(&ret_bb)
            .is_some_and(|b| matches!(b.term, MirTerm::Return)),
        _ => false,
    };
    if !sets_false || !false_ret_ok {
        return Err("false_bb_bad");
    }

    let Some(rem_iter_bb) = bb_map.get(&rem_iter_bb_id) else {
        return Err("no_rem_iter_bb");
    };
    let MirTerm::Call(iter_r_callee, iter_r_args, iter_r_dst, rem_red_bb_id) = &rem_iter_bb.term
    else {
        return Err("rem_not_iter");
    };
    if !iter_r_callee.ends_with("::iter")
        || iter_r_args.len() != 1
        || op_local(&iter_r_args[0]) != Some(rem_local)
        || !iter_r_dst.projs.is_empty()
    {
        return Err("rem_iter_args");
    }
    let Some(rem_red_bb) = bb_map.get(rem_red_bb_id) else {
        return Err("no_rem_red_bb");
    };
    let MirTerm::Call(red_r_callee, red_r_args, red_r_dst, rem_post_bb_id) = &rem_red_bb.term
    else {
        return Err("rem_red_not_call");
    };
    let recv_r = op_local(red_r_args.first().unwrap_or(&MirOperand::ConstUnit))
        .map(|l| resolve_ref_mut_alias(rem_red_bb, l));
    if recv_r != Some(iter_r_dst.local) || !red_r_dst.projs.is_empty() {
        return Err("rem_red_recv");
    }
    let Some(clos1) = resolve_closure_fn(mir_fn, mir_fns, red_r_callee, 1) else {
        return Err("no_clos1");
    };
    let Some(rem_post_bb) = bb_map.get(rem_post_bb_id) else {
        return Err("no_rem_post_bb");
    };
    if red_r_callee.contains(">::all::<") {
        if red_r_args.len() == 2
            && red_r_dst.local == 0
            && verify_rem_all_closure(clos1)
            && matches!(rem_post_bb.term, MirTerm::Return)
        {
            Ok(())
        } else {
            Err("clos1_all_fail")
        }
    } else if red_r_callee.contains(">::fold::<") {
        if red_r_args.len() != 3
            || !is_const_zero(&red_r_args[1])
            || !verify_rem_fold_closure(clos1)
            || find_eq_zero_target(rem_post_bb, red_r_dst.local) != Some(0)
        {
            return Err("clos1_fold_fail");
        }
        match rem_post_bb.term {
            MirTerm::Return => Ok(()),
            MirTerm::Goto(ret_bb) => bb_map
                .get(&ret_bb)
                .is_some_and(|b| matches!(b.term, MirTerm::Return))
                .then_some(())
                .ok_or("rem_post_goto"),
            _ => Err("rem_post_term"),
        }
    } else {
        Err("rem_red_kind")
    }
}

fn emit_canonical_byte_zero_scan(
    func: &mut Function,
    root: RegionId,
    buf_id: u8,
    mem_in: NodeId,
) -> (NodeId, NodeId) {
    let zero_u64 = func.ci(root, ElemTy::U64, 0);
    let len = buf_len_node(func, root, buf_id);
    let has_items = func.cmp(root, CmpKind::Ult, zero_u64, len);

    let br_skip = func.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let br_run = func.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let base_tys = [ElemTy::U64, ElemTy::U64, ElemTy::U64];
    let mut skip_args = Vec::with_capacity(3);
    let mut run_args = Vec::with_capacity(3);
    for ty in base_tys {
        skip_args.push(func.add_region_arg(br_skip, ty, None));
        run_args.push(func.add_region_arg(br_run, ty, None));
    }
    let skip_mem = func.add_region_arg(br_skip, ElemTy::MemToken, None);
    let run_mem = func.add_region_arg(br_run, ElemTy::MemToken, None);

    let skip_true = func.ci(br_skip, ElemTy::Bool, 1);
    func.set_results(
        br_skip,
        vec![skip_args[0], skip_args[1], skip_args[2], skip_true, skip_mem],
    );

    let theta_body = func.new_region(br_run, RegionKind::ThetaBody { theta_node: 0 });
    let t_idx = func.add_region_arg(theta_body, ElemTy::U64, None);
    let t_len = func.add_region_arg(theta_body, ElemTy::U64, None);
    let _ = func.add_region_arg(theta_body, ElemTy::U64, None);
    let _ = func.add_region_arg(theta_body, ElemTy::Bool, None);
    let t_mem = func.add_region_arg(theta_body, ElemTy::MemToken, None);

    let bc = func.op(
        theta_body,
        ElemTy::U64,
        Op::BoundsCheck {
            idx: t_idx,
            len: t_len,
        },
    );
    let byte = func.op(
        theta_body,
        ElemTy::U8,
        Op::Load {
            buf: buf_id,
            idx: bc,
            mem: t_mem,
        },
    );
    let z8 = func.ci(theta_body, ElemTy::U8, 0);
    let pred_ok = func.cmp(theta_body, CmpKind::Eq, byte, z8);
    let one = func.ci(theta_body, ElemTy::U64, 1);
    let next_idx = func.op(theta_body, ElemTy::U64, Op::Add(t_idx, one));
    let has_more = func.cmp(theta_body, CmpKind::Ult, next_idx, t_len);
    let cont = func.op(theta_body, ElemTy::Bool, Op::BitAnd(has_more, pred_ok));
    func.set_results(
        theta_body,
        vec![cont, next_idx, t_len, next_idx, pred_ok, t_mem],
    );

    let init_true = func.ci(br_run, ElemTy::Bool, 1);
    let theta_tys = vec![
        ElemTy::U64,
        ElemTy::U64,
        ElemTy::U64,
        ElemTy::Bool,
        ElemTy::MemToken,
    ];
    let theta = func.op(
        br_run,
        ElemTy::U64,
        Op::Theta {
            inputs: vec![run_args[0], run_args[1], run_args[2], init_true, run_mem],
            body: theta_body,
            output_tys: theta_tys.clone(),
        },
    );
    let mut run_res = Vec::with_capacity(theta_tys.len());
    for (i, ty) in theta_tys.iter().copied().enumerate() {
        run_res.push(func.op(br_run, ty, Op::Project { owner: theta, index: i }));
    }
    func.set_results(br_run, run_res);

    let gamma_tys = theta_tys;
    let gamma = func.op(
        root,
        gamma_tys[0],
        Op::Gamma {
            pred: has_items,
            inputs: vec![zero_u64, len, zero_u64, mem_in],
            branches: vec![br_skip, br_run],
            output_tys: gamma_tys.clone(),
        },
    );
    let out_flag = func.op(
        root,
        ElemTy::Bool,
        Op::Project {
            owner: gamma,
            index: 3,
        },
    );
    let out_mem = func.op(
        root,
        ElemTy::MemToken,
        Op::Project {
            owner: gamma,
            index: 4,
        },
    );
    (out_flag, out_mem)
}

/// Attempts structural `slice::as_chunks::<N>()` zero-byte scan transport lowering.
/// Returns `true` if lowered to canonical byte-zero scan RVSDG.
pub(super) fn try_lower_as_chunks_zero_scan(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    root: RegionId,
    state: &mut LowerState,
) -> bool {
    if matches_as_chunks_zero_scan(mir_fn, ctx.mir_fns).is_err() {
        return false;
    }
    let Some(buf_id) = state.local_bufs.get(&1).copied().or_else(|| match state.locals.get(1) {
        Some(Some(MirVal::Buf(b))) => Some(*b),
        _ => None,
    }) else {
        return false;
    };
    let (out_flag, out_mem) = emit_canonical_byte_zero_scan(ctx.func, root, buf_id, state.mem);
    state.locals[0] = Some(MirVal::Scalar(out_flag, ElemTy::Bool));
    state.mem = out_mem;
    true
}
