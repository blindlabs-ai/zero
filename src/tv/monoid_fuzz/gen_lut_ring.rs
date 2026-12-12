//! Generators for `Lut16Map`, `MaskedRingStride`, and non-monoid/non-AVX2
//! distractor RVSDG test cases.

use crate::ir::{BufAccess, CmpKind, ElemTy, Function, NodeId, Op, RegionKind, ValueDomain};
use crate::opt::batch_lift_0d_to_1d;

use crate::tv::fuzz_rvsdg::SplitMix64;

use super::r#gen::{MonoidCaseFamily, build_assoc_fold, make_buf, rand_vec};

pub(crate) fn add_region_args(f: &mut Function, reg: usize, tys: &[ElemTy]) -> Vec<NodeId> {
    tys.iter()
        .map(|&ty| f.add_region_arg(reg, ty, None))
        .collect()
}

fn build_branch(
    f: &mut Function,
    parent: usize,
    kind: RegionKind,
    in_tys: &[ElemTy],
    body_fn: impl FnOnce(&mut Function, usize, &[NodeId]) -> Vec<NodeId>,
) -> usize {
    let reg = f.new_region(parent, kind);
    let args = add_region_args(f, reg, in_tys);
    let res = body_fn(f, reg, &args);
    f.set_results(reg, res);
    reg
}

fn build_structured(
    f: &mut Function,
    parent: usize,
    inputs: Vec<(NodeId, ElemTy)>,
    output_tys: Vec<ElemTy>,
    build_op: impl FnOnce(&mut Function, Vec<NodeId>, &[ElemTy]) -> Op,
) -> Vec<NodeId> {
    let (in_ids, in_tys): (Vec<NodeId>, Vec<ElemTy>) = inputs.into_iter().unzip();
    let op = build_op(f, in_ids, &in_tys);
    let proj_ty = *output_tys.last().unwrap_or(&ElemTy::MemToken);
    let node = f.push_node(parent, proj_ty, op);
    output_tys
        .iter()
        .enumerate()
        .map(|(index, &ty)| f.push_node(parent, ty, Op::Project { owner: node, index }))
        .collect()
}

pub(crate) fn push_gamma_pair<F0, F1>(
    f: &mut Function,
    parent: usize,
    pred: NodeId,
    inputs: Vec<(NodeId, ElemTy)>,
    output_tys: Vec<ElemTy>,
    build_f: F0,
    build_t: F1,
) -> Vec<NodeId>
where
    F0: FnOnce(&mut Function, usize, &[NodeId]) -> Vec<NodeId>,
    F1: FnOnce(&mut Function, usize, &[NodeId]) -> Vec<NodeId>,
{
    let out_clone = output_tys.clone();
    build_structured(f, parent, inputs, output_tys, |func, in_ids, in_tys| {
        let br_f = build_branch(
            func,
            parent,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
            in_tys,
            build_f,
        );
        let br_t = build_branch(
            func,
            parent,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
            in_tys,
            build_t,
        );
        Op::Gamma {
            pred,
            inputs: in_ids,
            branches: vec![br_f, br_t],
            output_tys: out_clone,
        }
    })
}

pub(crate) fn push_theta_loop<FB>(
    f: &mut Function,
    parent: usize,
    inputs: Vec<(NodeId, ElemTy)>,
    build_body: FB,
) -> Vec<NodeId>
where
    FB: FnOnce(&mut Function, usize, &[NodeId]) -> (NodeId, Vec<NodeId>),
{
    let out_tys: Vec<ElemTy> = inputs.iter().map(|&(_, ty)| ty).collect();
    let out_clone = out_tys.clone();
    build_structured(f, parent, inputs, out_tys, |func, in_ids, in_tys| {
        let body = build_branch(
            func,
            parent,
            RegionKind::ThetaBody { theta_node: 0 },
            in_tys,
            |tb, reg, args| {
                let (cont, next_vals) = build_body(tb, reg, args);
                let mut results = Vec::with_capacity(1 + next_vals.len());
                results.push(cont);
                results.extend(next_vals);
                results
            },
        );
        Op::Theta {
            inputs: in_ids,
            body,
            output_tys: out_clone,
        }
    })
}

fn emit_hex_pair(f: &mut Function, reg: usize, b: NodeId) -> NodeId {
    let c4 = f.push_node(reg, ElemTy::U8, Op::ConstInt(4));
    let c15 = f.push_node(reg, ElemTy::U8, Op::ConstInt(15));
    let c10 = f.push_node(reg, ElemTy::U8, Op::ConstInt(10));
    let c48 = f.push_node(reg, ElemTy::U8, Op::ConstInt(48));
    let c87 = f.push_node(reg, ElemTy::U8, Op::ConstInt(87));
    let c8_16 = f.push_node(reg, ElemTy::U16, Op::ConstInt(8));
    let nib_ascii = |func: &mut Function, n: NodeId| -> NodeId {
        let lt = func.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ult, n, c10));
        let d = func.push_node(reg, ElemTy::U8, Op::Add(n, c48));
        let a = func.push_node(reg, ElemTy::U8, Op::Add(n, c87));
        func.push_node(
            reg,
            ElemTy::U8,
            Op::Select {
                cond: lt,
                t_val: d,
                f_val: a,
            },
        )
    };
    let hi = f.push_node(reg, ElemTy::U8, Op::Ushr(b, c4));
    let lo = f.push_node(reg, ElemTy::U8, Op::BitAnd(b, c15));
    let hc = nib_ascii(f, hi);
    let lc = nib_ascii(f, lo);
    let h16 = f.push_node(
        reg,
        ElemTy::U16,
        Op::Cast {
            val: hc,
            to: ElemTy::U16,
            signed: false,
        },
    );
    let l16 = f.push_node(
        reg,
        ElemTy::U16,
        Op::Cast {
            val: lc,
            to: ElemTy::U16,
            signed: false,
        },
    );
    let lsh = f.push_node(reg, ElemTy::U16, Op::Shl(l16, c8_16));
    f.push_node(reg, ElemTy::U16, Op::BitOr(h16, lsh))
}

pub fn build_lut16_stride1(name: &str) -> Function {
    let mut f = Function::new(name);
    let b0 = f.add_buf(make_buf(
        0,
        "src",
        BufAccess::ReadOnly,
        ElemTy::U8,
        None,
        ValueDomain::range(0, 255),
    ));
    let b1 = f.add_buf(make_buf(
        1,
        "out",
        BufAccess::MutNoAlias,
        ElemTy::U16,
        None,
        ValueDomain::range(0, 65_535),
    ));
    let n_param = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len0 = f.push_node(r, ElemTy::U64, Op::SliceLen(b0));
    let len1 = f.push_node(r, ElemTy::U64, Op::SliceLen(b1));
    let min_l = f.push_node(r, ElemTy::U64, Op::Min(len0, len1));
    let lim = f.push_node(r, ElemTy::U64, Op::Min(n_param, min_l));
    let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::U64, Op::ConstInt(1));
    let guard = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, lim, c0));

    let _g = push_gamma_pair(
        &mut f,
        r,
        guard,
        vec![(mem0, ElemTy::MemToken), (lim, ElemTy::U64)],
        vec![ElemTy::MemToken],
        |_, _, args| vec![args[0]],
        |func, br_loop, args| {
            let th_out = push_theta_loop(
                func,
                br_loop,
                vec![
                    (args[0], ElemTy::MemToken),
                    (c0, ElemTy::U64),
                    (args[1], ElemTy::U64),
                ],
                |tb, body, t| {
                    let b = tb.push_node(
                        body,
                        ElemTy::U8,
                        Op::Load {
                            mem: t[0],
                            buf: b0,
                            idx: t[1],
                        },
                    );
                    let pair = emit_hex_pair(tb, body, b);
                    let nm = tb.push_node(
                        body,
                        ElemTy::MemToken,
                        Op::Store {
                            mem: t[0],
                            buf: b1,
                            idx: t[1],
                            val: pair,
                        },
                    );
                    let ni = tb.push_node(body, ElemTy::U64, Op::Add(t[1], c1));
                    let cont = tb.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, ni, t[2]));
                    (cont, vec![nm, ni, t[2]])
                },
            );
            vec![th_out[0]]
        },
    );
    f.set_results(r, vec![]);
    f
}

fn build_lut16_stride8(name: &str) -> Function {
    let mut f = Function::new(name);
    f.add_buf(make_buf(
        0,
        "src",
        BufAccess::ReadOnly,
        ElemTy::U8,
        Some(8),
        ValueDomain::range(0, 255),
    ));
    f.add_buf(make_buf(
        1,
        "out",
        BufAccess::MutNoAlias,
        ElemTy::U16,
        Some(8),
        ValueDomain::range(0, 65_535),
    ));
    let r = f.root_region;
    let mut mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    for k in 0..8i64 {
        let idx = f.push_node(r, ElemTy::U64, Op::ConstInt(k));
        let b = f.push_node(r, ElemTy::U8, Op::Load { mem, buf: 0, idx });
        let pair = emit_hex_pair(&mut f, r, b);
        mem = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Store {
                mem,
                buf: 1,
                idx,
                val: pair,
            },
        );
    }
    let _ = mem;
    batch_lift_0d_to_1d(&f).expect("batch_lift_0d_to_1d hex")
}

pub fn build_masked_ring(name: &str, commute: bool) -> Function {
    let mut f = Function::new(name);
    let b0 = f.add_buf(make_buf(
        0,
        "ar",
        BufAccess::ReadOnly,
        ElemTy::U16,
        None,
        ValueDomain::range(0, 65_535),
    ));
    let b1 = f.add_buf(make_buf(
        1,
        "df",
        BufAccess::ReadOnly,
        ElemTy::U16,
        None,
        ValueDomain::range(0, 65_535),
    ));
    let n_p = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
    let avail = f.add_param("avail", ElemTy::U16, ValueDomain::range(0, 65_535));
    let mask = f.add_param("mask", ElemTy::U16, ValueDomain::range(0, 255));
    f.return_tys = vec![ElemTy::U64];

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len0 = f.push_node(r, ElemTy::U64, Op::SliceLen(b0));
    let len1 = f.push_node(r, ElemTy::U64, Op::SliceLen(b1));
    let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::U64, Op::ConstInt(1));

    let th_out = push_theta_loop(
        &mut f,
        r,
        vec![
            (mem0, ElemTy::MemToken),
            (c0, ElemTy::U64),
            (c0, ElemTy::U64),
        ],
        |tb, body, t| {
            let i16 = tb.push_node(
                body,
                ElemTy::U16,
                Op::Cast {
                    val: t[1],
                    to: ElemTy::U16,
                    signed: false,
                },
            );
            let sum16 = if commute {
                tb.push_node(body, ElemTy::U16, Op::Add(i16, avail))
            } else {
                tb.push_node(body, ElemTy::U16, Op::Add(avail, i16))
            };
            let slot16 = tb.push_node(body, ElemTy::U16, Op::BitAnd(sum16, mask));
            let slot = tb.push_node(
                body,
                ElemTy::U64,
                Op::Cast {
                    val: slot16,
                    to: ElemTy::U64,
                    signed: false,
                },
            );
            let c_ar = tb.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, slot, len0));
            let c_df = tb.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, slot, len1));
            let in_b = tb.push_node(body, ElemTy::Bool, Op::BitAnd(c_ar, c_df));

            let gp = push_gamma_pair(
                tb,
                body,
                in_b,
                vec![
                    (t[0], ElemTy::MemToken),
                    (t[2], ElemTy::U64),
                    (slot, ElemTy::U64),
                ],
                vec![ElemTy::MemToken, ElemTy::U64],
                |_, _, bf| vec![bf[0], bf[1]],
                |gb, br_t, bt| {
                    let s16 = gb.push_node(
                        br_t,
                        ElemTy::U16,
                        Op::Cast {
                            val: bt[2],
                            to: ElemTy::U16,
                            signed: false,
                        },
                    );
                    let v_ar = gb.push_node(
                        br_t,
                        ElemTy::U16,
                        Op::Load {
                            mem: bt[0],
                            buf: b0,
                            idx: bt[2],
                        },
                    );
                    let v_df = gb.push_node(
                        br_t,
                        ElemTy::U16,
                        Op::Load {
                            mem: bt[0],
                            buf: b1,
                            idx: bt[2],
                        },
                    );
                    let x0 = gb.push_node(br_t, ElemTy::U16, Op::BitXor(v_ar, v_df));
                    let x1 = gb.push_node(br_t, ElemTy::U16, Op::BitXor(x0, s16));
                    let x64 = gb.push_node(
                        br_t,
                        ElemTy::U64,
                        Op::Cast {
                            val: x1,
                            to: ElemTy::U64,
                            signed: false,
                        },
                    );
                    let next = gb.push_node(br_t, ElemTy::U64, Op::Add(bt[1], x64));
                    vec![bt[0], next]
                },
            );
            let ni = tb.push_node(body, ElemTy::U64, Op::Add(t[1], c1));
            let cont = tb.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, ni, n_p));
            (cont, vec![gp[0], ni, gp[1]])
        },
    );
    let guard = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, n_p, c0));
    let out = f.push_node(
        r,
        ElemTy::U64,
        Op::Select {
            cond: guard,
            t_val: th_out[2],
            f_val: c0,
        },
    );
    f.set_results(r, vec![out]);
    f
}

fn build_multi_state_distractor(name: &str) -> Function {
    let mut f = Function::new(name);
    let b0 = f.add_buf(make_buf(
        0,
        "data",
        BufAccess::ReadOnly,
        ElemTy::U8,
        None,
        ValueDomain::top(),
    ));
    let n_p = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
    f.return_tys = vec![ElemTy::U64];
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len0 = f.push_node(r, ElemTy::U64, Op::SliceLen(b0));
    let lim = f.push_node(r, ElemTy::U64, Op::Min(n_p, len0));
    let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::U64, Op::ConstInt(1));

    let th_out = push_theta_loop(
        &mut f,
        r,
        vec![
            (mem0, ElemTy::MemToken),
            (c0, ElemTy::U64),
            (c0, ElemTy::U64),
            (c0, ElemTy::U64),
        ],
        |tb, body, t| {
            let ld = tb.push_node(
                body,
                ElemTy::U8,
                Op::Load {
                    mem: t[0],
                    buf: b0,
                    idx: t[1],
                },
            );
            let x = tb.push_node(
                body,
                ElemTy::U64,
                Op::Cast {
                    val: ld,
                    to: ElemTy::U64,
                    signed: false,
                },
            );
            let na = tb.push_node(body, ElemTy::U64, Op::Add(t[2], x));
            let nb = tb.push_node(body, ElemTy::U64, Op::BitXor(t[3], na));
            let ni = tb.push_node(body, ElemTy::U64, Op::Add(t[1], c1));
            let cont = tb.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, ni, lim));
            (cont, vec![t[0], ni, na, nb])
        },
    );
    let guard = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, lim, c0));
    let out = f.push_node(
        r,
        ElemTy::U64,
        Op::Select {
            cond: guard,
            t_val: th_out[2],
            f_val: c0,
        },
    );
    f.set_results(r, vec![out]);
    f
}

pub(crate) fn build_lut_ring_or_distractor_case(
    fam: MonoidCaseFamily,
    name: &str,
    len: usize,
    commute: bool,
    rng: &mut SplitMix64,
) -> Option<(Function, Vec<Vec<i64>>, Vec<i64>)> {
    let built = match fam {
        MonoidCaseFamily::Lut16MapStride1 => (
            build_lut16_stride1(name),
            vec![rand_vec(rng, len.max(1), 255), vec![0; len.max(1)]],
            vec![len as i64],
        ),
        MonoidCaseFamily::Lut16MapStride8 => {
            let batches = (len / 8).max(16);
            let bytes = batches * 8;
            (
                build_lut16_stride8(name),
                vec![rand_vec(rng, bytes, 255), vec![0; bytes]],
                vec![batches as i64],
            )
        }
        MonoidCaseFamily::MaskedRingPow2 => {
            let blen = len.max(64);
            (
                build_masked_ring(name, commute),
                vec![rand_vec(rng, blen, 65_535), rand_vec(rng, blen, 65_535)],
                vec![len as i64, (rng.next_u64() % 16) as i64, 31],
            )
        }
        MonoidCaseFamily::MaskedRingOddMask => {
            let blen = len.max(64);
            (
                build_masked_ring(name, commute),
                vec![rand_vec(rng, blen, 65_535), rand_vec(rng, blen, 65_535)],
                vec![len as i64, 7, 0x55],
            )
        }
        MonoidCaseFamily::MaskedRingSlowOob => (
            build_masked_ring(name, commute),
            vec![rand_vec(rng, 10, 65_535), rand_vec(rng, 10, 65_535)],
            vec![len.max(16) as i64, 5, 15],
        ),
        MonoidCaseFamily::DistractorSub => (
            build_assoc_fold(name, ElemTy::U8, ElemTy::U64, 1000, false, 5, 0),
            vec![rand_vec(rng, len.max(1), 255)],
            vec![len as i64],
        ),
        MonoidCaseFamily::DistractorDiv => (
            build_assoc_fold(name, ElemTy::U8, ElemTy::U64, 1000, false, 6, 0),
            vec![rand_vec(rng, len.max(1), 255)],
            vec![len as i64],
        ),
        MonoidCaseFamily::DistractorNonlinear => (
            build_assoc_fold(name, ElemTy::U8, ElemTy::U64, 1, false, 7, 0),
            vec![rand_vec(rng, len.max(1), 255)],
            vec![len as i64],
        ),
        MonoidCaseFamily::DistractorMultiState => (
            build_multi_state_distractor(name),
            vec![rand_vec(rng, len.max(1), 255)],
            vec![len as i64],
        ),
        MonoidCaseFamily::DistractorWideU32Add => (
            build_assoc_fold(name, ElemTy::U32, ElemTy::U32, 0, commute, 3, 0),
            vec![rand_vec(rng, len.max(1), 10_000)],
            vec![len as i64],
        ),
        _ => return None,
    };
    Some(built)
}
