#![forbid(unsafe_code)]

use crate::buf::dyn_buf;
use crate::exec::run_live_elf_exec;
use crate::helpers::{
    Ir, build_0d_lanes, bytes_i32, bytes_u16, bytes_u32, bytes_u64, chk_l, cmp_x, ex_run,
    exec_spec, i32_bytes, i64_bytes, ir, new_br, new_theta, read_i64, sel_x, u16_bytes, u32_bytes,
    u64_bytes, verify_void, wire_gamma, wire_theta,
};
use zero::asm::isle::{LoopCandidate, score_loop_lowering, select_best_loop_class};
use zero::asm::{SelectedClass, compile_x86_64_exec};
use zero::ir::CmpKind::*;
use zero::ir::ElemTy::{Bool, I32, I64, MemToken as M, U8, U16, U32, U64};
use zero::ir::{ArchProfile, BufAccess, BufDecl, ElemTy, Function, NodeId, Op, ValueDomain};

fn vr(a: i128, b: i128) -> ValueDomain {
    ValueDomain::range(a, b)
}
pub(crate) fn off_k(b: &Ir<'_>, base: NodeId, k: i64) -> NodeId {
    if k == 0 {
        base
    } else {
        b.add(I64, base, b.c(I64, k))
    }
}

pub(crate) fn batch_g1<F>(
    name: &str,
    bufs: Vec<BufDecl>,
    params: Vec<(&str, ElemTy, ValueDomain)>,
    stride: usize,
    emit: F,
) -> Function
where
    F: FnOnce(&Ir<'_>, NodeId, NodeId, &[NodeId]) -> NodeId,
{
    let mut f = Function::new(name);
    for bd in bufs {
        f.add_buf(bd);
    }
    let ps: Vec<(NodeId, ElemTy)> = params
        .into_iter()
        .map(|(n, t, d)| (f.add_param(n, t, d), t))
        .collect();
    let (nb, root) = (f.add_param("n_batches", U64, vr(0, 1 << 30)), f.root_region);
    let ids: Vec<u8> = f.bufs.iter().map(|b| b.id).collect();
    let (mem0, lim, guard) = {
        let b = ir(&mut f, root);
        let (m0, ni) = (b.p(M, Op::MemInit), b.cast(nb, I64, false));
        let mut ml: Option<NodeId> = None;
        for id in ids {
            let l = b.p(I64, Op::SliceLen(id));
            ml = Some(match ml {
                None => l,
                Some(p) => b.min(I64, p, l),
            });
        }
        let cap = if stride == 1 {
            ni
        } else {
            b.mul(I64, ni, b.c(I64, stride as i64))
        };
        let lm = b.min(I64, cap, ml.unwrap());
        let g = b.cmp(Gt, lm, b.c(I64, (stride - 1) as i64));
        (m0, lm, g)
    };
    let mut gtys = vec![M, I64];
    let mut gins = vec![mem0, lim];
    for &(pn, pt) in &ps {
        gtys.push(pt);
        gins.push(pn);
    }
    let (ebr, ea) = new_br(&mut f, root, 0, &gtys);
    f.set_results(ebr, vec![ea[0]]);
    let (lbr, la) = new_br(&mut f, root, 1, &gtys);
    let lz = ir(&mut f, lbr).c(I64, 0);
    let mut ttys = vec![M, I64, I64];
    for &(_, pt) in &ps {
        ttys.push(pt);
    }
    let (body, ta) = new_theta(&mut f, lbr, &ttys);
    let fm = {
        let b = ir(&mut f, body);
        let m = emit(&b, ta[0], ta[1], &ta[3..]);
        let no = b.add(I64, ta[1], b.c(I64, stride as i64));
        let cp = if stride == 1 {
            no
        } else {
            b.add(I64, no, b.c(I64, (stride - 1) as i64))
        };
        let ct = b.cmp(Lt, cp, ta[2]);
        let mut br = vec![ct, m, no, ta[2]];
        br.extend_from_slice(&ta[3..]);
        b.res(br);
        m
    };
    let _ = fm;
    let mut tin = vec![la[0], lz, la[1]];
    tin.extend_from_slice(&la[2..]);
    let th = wire_theta(&mut f, lbr, tin, body, &ttys);
    f.set_results(lbr, vec![th[0]]);
    let _ = wire_gamma(&mut f, root, guard, gins, vec![ebr, lbr], &[M]);
    f.set_results(root, vec![]);
    f
}

pub(crate) fn bg8<F: FnOnce(&Ir<'_>, NodeId, NodeId) -> NodeId>(
    n: &str,
    bs: Vec<BufDecl>,
    f: F,
) -> Function {
    batch_g1(n, bs, vec![], 8, |b, m, o, _| f(b, m, o))
}
pub(crate) fn db(id: u8, n: &str, rw: bool, t: ElemTy, d: ValueDomain) -> BufDecl {
    let a = if rw {
        BufAccess::MutNoAlias
    } else {
        BufAccess::ReadOnly
    };
    dyn_buf(id, n, a, t, d)
}

#[derive(Clone, Copy)]
pub(crate) enum BatchK {
    SynthAffine,
    Deq,
    ByteCmp,
    Wtx,
    Paeth(ElemTy),
    Zigzag(ElemTy),
    Doy(usize),
    Rans,
    Narrow16,
    Widen32,
}

pub(crate) fn mk_batch(k: BatchK) -> Function {
    match k {
        BatchK::SynthAffine => {
            let d = vr(0, 65_535);
            let bs = vec![
                db(0, "a", false, U32, d),
                db(1, "b", false, U32, d),
                db(2, "c", false, U32, d),
                db(3, "out", true, U32, d),
            ];
            bg8("synth_affine_xor_shift_8_batch", bs, |b, mut m, o| {
                let c3 = b.c(U32, 3);
                for k in 0..8i64 {
                    let i = off_k(b, o, k);
                    let (av, bv, cv) = (b.ld(U32, m, 0, i), b.ld(U32, m, 1, i), b.ld(U32, m, 2, i));
                    let s = b.add(U32, b.xor(U32, av, bv), cv);
                    m = b.st(m, 3, i, b.ushr(U32, s, c3));
                }
                m
            })
        }
        BatchK::Deq => {
            let d = vr(0, 1_000_000);
            let bs = vec![
                db(0, "elem_idx", false, U64, d),
                db(1, "elem_idx_last", false, U64, d),
                db(2, "out", true, U64, vr(0, i128::from(i64::MAX))),
            ];
            bg8("backward_deque_idx_batch", bs, |b, mut m, o| {
                for k in 0..8i64 {
                    let i = off_k(b, o, k);
                    let val = b.sub(U64, b.ld(U64, m, 1, i), b.ld(U64, m, 0, i));
                    m = b.st(m, 2, i, b.p(U64, Op::MersenneRem { val, k: 63 }));
                }
                m
            })
        }
        BatchK::ByteCmp => {
            let d = vr(0, 255);
            let bs = vec![
                db(0, "lhs", false, U8, d),
                db(1, "rhs", false, U8, d),
                db(2, "out", true, U8, d),
            ];
            bg8("byte_cmp_ct_batch", bs, |b, mut m, o| {
                let (c1, c0) = (b.c(U8, 1), b.c(U8, 0));
                for k in 0..8i64 {
                    let i = off_k(b, o, k);
                    let c = b.cmp(Ult, b.xor(U8, b.ld(U8, m, 0, i), b.ld(U8, m, 1, i)), c1);
                    m = b.st(m, 2, i, b.sel(U8, c, c1, c0));
                }
                m
            })
        }
        BatchK::Wtx => {
            let d = vr(0, i128::from(u32::MAX));
            let bs = vec![db(0, "src", false, U32, d), db(1, "dst", true, U32, d)];
            batch_g1(
                "wtx_mask_xor8_u32_batch",
                bs,
                vec![("mask", U32, d)],
                8,
                |b, mut m, o, p| {
                    for k in 0..8i64 {
                        let i = off_k(b, o, k);
                        m = b.st(m, 1, i, b.xor(U32, b.ld(U32, m, 0, i), p[0]));
                    }
                    m
                },
            )
        }
        BatchK::Paeth(ty) => {
            let d = vr(0, 255);
            let bs = vec![
                db(0, "w", false, ty, d),
                db(1, "n", false, ty, d),
                db(2, "nw", false, ty, d),
                db(3, "out", true, ty, d),
            ];
            bg8("zcc_paeth_pred8_batch", bs, |b, mut m, o| {
                for k in 0..8i64 {
                    let i = off_k(b, o, k);
                    let (w, n, nw) = (b.ld(ty, m, 0, i), b.ld(ty, m, 1, i), b.ld(ty, m, 2, i));
                    let p = b.sub(ty, b.add(ty, w, n), nw);
                    let (pa, pb, pc) = (
                        b.abs(ty, b.sub(ty, p, w)),
                        b.abs(ty, b.sub(ty, p, n)),
                        b.abs(ty, b.sub(ty, p, nw)),
                    );
                    let ca = b.and(Bool, b.cmp(Le, pa, pb), b.cmp(Le, pa, pc));
                    m = b.st(
                        m,
                        3,
                        i,
                        b.sel(ty, ca, w, b.sel(ty, b.cmp(Le, pb, pc), n, nw)),
                    );
                }
                m
            })
        }
        BatchK::Zigzag(ty) => {
            let bs = vec![
                db(0, "err", false, ty, vr(-128, 127)),
                db(1, "out", true, ty, vr(0, 255)),
            ];
            bg8("zcc_zigzag_u8_8_batch", bs, |b, mut m, o| {
                let (c1, c7, c255) = (b.c(ty, 1), b.c(ty, 7), b.c(ty, 255));
                for k in 0..8i64 {
                    let i = off_k(b, o, k);
                    let e = b.ld(ty, m, 0, i);
                    m = b.st(
                        m,
                        1,
                        i,
                        b.and(ty, b.xor(ty, b.shl(ty, e, c1), b.shr(ty, e, c7)), c255),
                    );
                }
                m
            })
        }
        BatchK::Doy(stride) => {
            let bs = vec![
                db(0, "rest_num", false, U64, U64.natural_domain()),
                db(1, "out", true, U16, vr(0, 511)),
            ];
            batch_g1(
                "day_of_year_bits_batch",
                bs,
                vec![],
                stride,
                |b, mut m, o, _| {
                    let (s47, m511) = (b.c(U64, 47), b.c(U64, 511));
                    for k in 0..stride as i64 {
                        let i = off_k(b, o, k);
                        let v = b.and(U64, b.ushr(U64, b.ld(U64, m, 0, i), s47), m511);
                        m = b.st(m, 1, i, b.cast(v, U16, false));
                    }
                    m
                },
            )
        }
        BatchK::Rans => {
            let bs = vec![
                db(0, "next", false, U32, U32.natural_domain()),
                db(1, "word", false, U16, vr(0, 65_535)),
                db(2, "out_0", true, U32, ValueDomain::top()),
                db(3, "out_1", true, U64, ValueDomain::top()),
            ];
            batch_g1(
                "rans_refill_branchless_batch",
                bs,
                vec![],
                1,
                |b, m, o, _| {
                    let (th, c16, c2, c0) =
                        (b.c(U32, 32_768), b.c(U32, 16), b.c(U64, 2), b.c(U64, 0));
                    let (nv, wv) = (b.ld(U32, m, 0, o), b.ld(U16, m, 1, o));
                    let cond = b.cmp(Ult, nv, th);
                    let rf = b.or(U32, b.shl(U32, nv, c16), b.cast(wv, U32, false));
                    let m1 = b.st(m, 2, o, b.sel(U32, cond, rf, nv));
                    b.st(m1, 3, o, b.sel(U64, cond, c2, c0))
                },
            )
        }
        BatchK::Narrow16 => {
            let bs = vec![
                db(0, "a", false, U64, U64.natural_domain()),
                db(1, "out", true, U16, vr(0, 1023)),
            ];
            bg8("synth_narrow_shift_16_batch", bs, |b, mut m, o| {
                let (s39, m1023) = (b.c(U64, 39), b.c(U64, 1023));
                for k in 0..8i64 {
                    let i = off_k(b, o, k);
                    let v = b.and(U64, b.ushr(U64, b.ld(U64, m, 0, i), s39), m1023);
                    m = b.st(m, 1, i, b.cast(v, U16, false));
                }
                m
            })
        }
        BatchK::Widen32 => {
            let bs = vec![
                db(0, "word", false, U16, U16.natural_domain()),
                db(1, "flags", false, U32, U32.natural_domain()),
                db(2, "out", true, U64, vr(0, i128::from(u32::MAX))),
            ];
            bg8("synth_widen_select_32_batch", bs, |b, mut m, o| {
                let (th, hi) = (b.c(U32, 32_768), b.c(U32, 0x8000_0001));
                for k in 0..8i64 {
                    let i = off_k(b, o, k);
                    let (wd, fl) = (b.ld(U16, m, 0, i), b.ld(U32, m, 1, i));
                    let w32 = b.cast(wd, U32, false);
                    let s = b.sel(U32, b.cmp(Ult, fl, th), b.or(U32, w32, hi), w32);
                    m = b.st(m, 2, i, b.cast(s, U64, false));
                }
                m
            })
        }
    }
}

fn mk_doy_static(lanes: usize) -> Function {
    let bs = [
        ("rest_num", false, U64, lanes, U64.natural_domain()),
        ("out", true, U16, lanes, vr(0, 511)),
    ];
    build_0d_lanes(
        &format!("day_of_year_bits_static_{lanes}"),
        &bs,
        lanes as i64,
        false,
        &[],
        |b, _| (b.c(U64, 47), b.c(U64, 511)),
        |b, &(s47, m511), m, _, i| {
            b.st(
                m,
                1,
                i,
                b.cast(
                    b.and(U64, b.ushr(U64, b.ld(U64, m, 0, i), s47), m511),
                    U16,
                    false,
                ),
            )
        },
    )
}

#[derive(Clone, Copy)]
pub(crate) enum IdctMode {
    MinMaxClamp,
    FrontendSelectClamp,
    UnguardedRootCast,
    UnguardedInteriorCast,
}

pub(crate) fn mk_idct_variant(mode: IdctMode) -> Function {
    let (name, wide, out_ty) = match mode {
        IdctMode::MinMaxClamp => (
            "idct8_1d_combine_batch",
            vr(-10_000_000_000_000, 10_000_000_000_000),
            I32,
        ),
        IdctMode::FrontendSelectClamp => (
            "idct8_1d_combine_fe_select_batch",
            vr(-70_000_000_000, 70_000_000_000),
            I32,
        ),
        IdctMode::UnguardedRootCast => (
            "idct8_1d_unguarded_root_cast",
            vr(-70_000_000_000, 70_000_000_000),
            I32,
        ),
        IdctMode::UnguardedInteriorCast => (
            "idct8_1d_unguarded_interior_cast",
            vr(-70_000_000_000, 70_000_000_000),
            I64,
        ),
    };
    let mut f = Function::new(name);
    let b0 = f.add_buf(db(0, "even", false, I64, wide));
    let b1 = f.add_buf(db(1, "odd", false, I64, wide));
    let b2 = f.add_buf(db(2, "out", true, out_ty, out_ty.natural_domain()));
    let (nb, root) = (f.add_param("n_batches", U64, vr(0, 1 << 28)), f.root_region);
    let (m0, lim0, lim1, guard) = {
        let b = ir(&mut f, root);
        let (m0, ni) = (b.p(M, Op::MemInit), b.cast(nb, I64, false));
        let l0 = b.min(I64, b.p(I64, Op::SliceLen(b0)), b.p(I64, Op::SliceLen(b1)));
        let lim0 = b.min(I64, b.mul(I64, ni, b.c(I64, 4)), l0);
        let lim1 = b.min(I64, b.mul(I64, ni, b.c(I64, 8)), b.p(I64, Op::SliceLen(b2)));
        let g = b.and(
            Bool,
            b.cmp(Gt, lim0, b.c(I64, 3)),
            b.cmp(Gt, lim1, b.c(I64, 7)),
        );
        (m0, lim0, lim1, g)
    };
    let (ebr, ea) = new_br(&mut f, root, 0, &[M, I64, I64]);
    f.set_results(ebr, vec![ea[0]]);
    let (lbr, la) = new_br(&mut f, root, 1, &[M, I64, I64]);
    let lz = ir(&mut f, lbr).c(I64, 0);
    let ttys = [M, I64, I64, I64, I64];
    let (body, ta) = new_theta(&mut f, lbr, &ttys);
    {
        let b = ir(&mut f, body);
        let (mut m, o0, o1) = (ta[0], ta[1], ta[2]);
        let (cmax, cmin, c1) = (
            b.c(I64, i64::from(i32::MAX)),
            b.c(I64, i64::from(i32::MIN)),
            b.c(I64, 1),
        );
        let emit_v = |v: NodeId| match mode {
            IdctMode::MinMaxClamp => b.cast(b.max(I64, b.min(I64, v, cmax), cmin), I32, true),
            IdctMode::FrontendSelectClamp => {
                let (cgt, clt) = (b.cmp(Gt, v, cmax), b.cmp(Lt, v, cmin));
                let nar = b.cast(v, I32, true);
                b.sel(I64, cgt, cmax, b.sel(I64, clt, cmin, nar))
            }
            IdctMode::UnguardedRootCast => b.cast(v, I32, true),
            IdctMode::UnguardedInteriorCast => {
                b.add(I64, b.cast(b.cast(v, I32, true), I64, true), c1)
            }
        };
        for lane in 0..4i64 {
            let (is, id1, id2) = (
                off_k(&b, o0, lane),
                off_k(&b, o1, lane),
                off_k(&b, o1, 7 - lane),
            );
            let (ev, od) = (b.ld(I64, m, b0, is), b.ld(I64, m, b1, is));
            let (s, d) = (b.add(I64, ev, od), b.sub(I64, ev, od));
            m = b.st(m, b2, id1, emit_v(s));
            m = b.st(m, b2, id2, emit_v(d));
        }
        let (no0, no1) = (b.add(I64, o0, b.c(I64, 4)), b.add(I64, o1, b.c(I64, 8)));
        let k0 = b.cmp(Lt, b.add(I64, no0, b.c(I64, 3)), ta[3]);
        let k1 = b.cmp(Lt, b.add(I64, no1, b.c(I64, 7)), ta[4]);
        b.res(vec![b.and(Bool, k0, k1), m, no0, no1, ta[3], ta[4]]);
    }
    let th = wire_theta(&mut f, lbr, vec![la[0], lz, lz, la[1], la[2]], body, &ttys);
    f.set_results(lbr, vec![th[0]]);
    let _ = wire_gamma(
        &mut f,
        root,
        guard,
        vec![m0, lim0, lim1],
        vec![ebr, lbr],
        &[M],
    );
    f.set_results(root, vec![]);
    f
}

fn mk_wtx_32_u32() -> Function {
    let d = vr(0, i128::from(u32::MAX));
    let bs = [("src", false, U32, 32, d), ("dst", true, U32, 32, d)];
    build_0d_lanes(
        "wtx_mask_xor_32_u32",
        &bs,
        32,
        false,
        &[("mask", U32, d)],
        |_, p| p[0],
        |b, &mk, m, _, i| b.st(m, 1, i, b.xor(U32, b.ld(U32, m, 0, i), mk)),
    )
}

pub(crate) fn mk_byte_cmp_128() -> Function {
    let d = vr(0, 255);
    let bs = [
        ("lhs", false, U8, 128, d),
        ("rhs", false, U8, 128, d),
        ("out", true, U8, 128, d),
    ];
    build_0d_lanes(
        "byte_cmp_ct_128",
        &bs,
        128,
        false,
        &[],
        |b, _| (b.c(U8, 1), b.c(U8, 0)),
        |b, &(c1, c0), m, _, i| {
            let (x, y) = (b.ld(U8, m, 0, i), b.ld(U8, m, 1, i));
            let c = b.cmp(Ult, b.xor(U8, x, y), c1);
            b.st(m, 2, i, b.sel(U8, c, c1, c0))
        },
    )
}

#[derive(Clone, Copy)]
enum CyclicShape {
    SelectBound,
    BitAndCond,
    ModularRem,
}

fn mk_cyclic_shape(shape: CyclicShape) -> Function {
    let mut f = Function::new("cyclic_slice_acc");
    let b0 = f.add_buf(db(0, "xs", false, I64, vr(-100_000, 100_000)));
    let np = f.add_param("n", U64, vr(0, i128::from(i64::MAX)));
    f.return_tys = vec![I64];
    let r = f.root_region;
    let (m0, len, z, o, t3) = {
        let b = ir(&mut f, r);
        (
            b.p(M, Op::MemInit),
            b.p(U64, Op::SliceLen(b0)),
            b.c(I64, 0),
            b.c(I64, 1),
            b.c(I64, 3),
        )
    };
    let (has, gtys, gins) = match shape {
        CyclicShape::SelectBound => {
            let b = ir(&mut f, r);
            let bnd = b.sel(U64, b.cmp(Lt, np, len), np, len);
            (
                b.cmp(Lt, z, bnd),
                vec![M, I64, I64, I64, U64],
                vec![m0, z, o, t3, bnd],
            )
        }
        CyclicShape::BitAndCond | CyclicShape::ModularRem => {
            let b = ir(&mut f, r);
            let h = b.and(Bool, b.cmp(Ugt, np, z), b.cmp(Ugt, len, z));
            (h, vec![M, U64, U64], vec![m0, np, len])
        }
    };
    let (ebr, _) = new_br(&mut f, r, 0, &gtys);
    let ez = ir(&mut f, ebr).c(I64, 0);
    f.set_results(ebr, vec![ez]);
    let (lbr, la) = new_br(&mut f, r, 1, &gtys);
    let ta = match shape {
        CyclicShape::SelectBound => {
            let ttys = [I64, I64, U64, I64, I64, M];
            let (body, ba) = new_theta(&mut f, lbr, &ttys);
            {
                let b = ir(&mut f, body);
                let xv = b.ld(I64, ba[5], b0, ba[0]);
                let na = b.add(I64, ba[1], b.add(I64, b.mul(I64, xv, ba[4]), ba[3]));
                let ni = b.add(I64, ba[0], ba[3]);
                let ct = b.cmp(Lt, ni, ba[2]);
                b.res(vec![ct, ni, na, ba[2], ba[3], ba[4], ba[5]]);
            }
            wire_theta(
                &mut f,
                lbr,
                vec![la[1], la[1], la[4], la[2], la[3], la[0]],
                body,
                &ttys,
            )[1]
        }
        CyclicShape::BitAndCond | CyclicShape::ModularRem => {
            let lz = ir(&mut f, lbr).c(I64, 0);
            let ttys = [U64, I64, U64, U64, M];
            let (body, ba) = new_theta(&mut f, lbr, &ttys);
            {
                let b = ir(&mut f, body);
                let (c1, c3) = (b.c(I64, 1), b.c(I64, 3));
                let idx = if matches!(shape, CyclicShape::ModularRem) {
                    b.rem(U64, ba[0], ba[3])
                } else {
                    ba[0]
                };
                let xv = b.ld(I64, ba[4], b0, idx);
                let na = b.add(I64, ba[1], b.add(I64, b.mul(I64, xv, c3), c1));
                let ni = b.add(U64, ba[0], c1);
                let ct = if matches!(shape, CyclicShape::ModularRem) {
                    b.cmp(Ult, ni, ba[2])
                } else {
                    b.and(Bool, b.cmp(Ult, ni, ba[2]), b.cmp(Ult, ni, ba[3]))
                };
                b.res(vec![ct, ni, na, ba[2], ba[3], ba[4]]);
            }
            wire_theta(&mut f, lbr, vec![lz, lz, la[1], la[2], la[0]], body, &ttys)[1]
        }
    };
    f.set_results(lbr, vec![ta]);
    let g = wire_gamma(&mut f, r, has, gins, vec![ebr, lbr], &[I64]);
    f.set_results(r, vec![g[0]]);
    f
}

fn vv(t: &str, f: &Function, bs: Vec<Vec<u8>>, ar: Vec<i64>, o: u8, v: bool) -> Vec<u8> {
    verify_void(t, f, None, bs, ar, o, v)
}

#[test]
fn law_w8_probe_falsifiers_a_b_c_d() {
    // 1. probe_wtx32_and_byte_cmp_128_bytes
    for (f, max_b) in [(mk_wtx_32_u32(), 96usize), (mk_byte_cmp_128(), 160usize)] {
        let (lf, obj) = (sel_x(&f, None), cmp_x(&f, None));
        assert_eq!(lf.reg_map.spills, 0);
        assert!(obj.code_bytes.len() <= max_b);
    }
    // 2. falsifier_a: synth_affine_xor_shift_8_batch
    let fa = mk_batch(BatchK::SynthAffine);
    for &nb in &[0usize, 1, 3, 4, 7, 17] {
        let n = nb * 8;
        let a: Vec<u32> = (0..n).map(|i| ((i * 73 + 11) & 0xFFFF) as u32).collect();
        let bv: Vec<u32> = (0..n).map(|i| ((i * 37 + 5) & 0xFFFF) as u32).collect();
        let c: Vec<u32> = (0..n).map(|i| ((i * 19 + 3) & 0xFFFF) as u32).collect();
        let oi = vec![if n == 0 { 0xAA } else { 0 }; (n.max(1)) * 4];
        let bs = vec![u32_bytes(&a), u32_bytes(&bv), u32_bytes(&c), oi.clone()];
        let got = vv(&format!("sa_{nb}"), &fa, bs, vec![nb as i64], 3, true);
        if n == 0 {
            assert_eq!(got, oi);
        } else {
            let exp: Vec<u32> = (0..n)
                .map(|i| ((a[i] ^ bv[i]).wrapping_add(c[i])) >> 3)
                .collect();
            assert_eq!(bytes_u32(&got), exp);
        }
    }
    // 3. falsifier_b: all 8 batched 0D kernels TCB, 0 spills, live parity
    let (fdeq, fcmp, fwtx) = (
        mk_batch(BatchK::Deq),
        mk_batch(BatchK::ByteCmp),
        mk_batch(BatchK::Wtx),
    );
    let (fpth, fzz, fidct) = (
        mk_batch(BatchK::Paeth(I32)),
        mk_batch(BatchK::Zigzag(I32)),
        mk_idct_variant(IdctMode::MinMaxClamp),
    );
    let (fd1, fd8, frans) = (
        mk_batch(BatchK::Doy(1)),
        mk_batch(BatchK::Doy(8)),
        mk_batch(BatchK::Rans),
    );
    for &nb in &[0usize, 1, 3, 4, 7, 33] {
        let n = nb * 8;
        let sen = |eb| vec![0xAAu8; eb];
        // backward_deque_idx
        let ix: Vec<u64> = (0..n).map(|i| (i as u64 * 97) % 10_000).collect();
        let ls: Vec<u64> = (0..n).map(|i| (i as u64 * 53 + 7) % 10_000).collect();
        let od = vec![if n == 0 { 0xAA } else { 0 }; (n.max(1)) * 8];
        let bs = vec![u64_bytes(&ix), u64_bytes(&ls), od.clone()];
        let g = vv(&format!("dq_{nb}"), &fdeq, bs, vec![nb as i64], 2, true);
        if n == 0 {
            assert_eq!(g, od);
        } else {
            let e: Vec<u64> = (0..n)
                .map(|i| ls[i].wrapping_sub(ix[i]) % ((1u64 << 63) - 1))
                .collect();
            assert_eq!(bytes_u64(&g), e);
        }
        // byte_cmp_ct
        let lh: Vec<u8> = (0..n).map(|i| ((i * 13 + 3) & 0xFF) as u8).collect();
        let rh: Vec<u8> = (0..n)
            .map(|i| if i % 5 == 0 { lh[i] } else { lh[i] ^ 1 })
            .collect();
        let oc = vec![if n == 0 { 0xAA } else { 0 }; n.max(1)];
        let bs = vec![lh.clone(), rh.clone(), oc.clone()];
        let g = vv(&format!("cm_{nb}"), &fcmp, bs, vec![nb as i64], 2, true);
        if n == 0 {
            assert_eq!(g, oc);
        } else {
            let e: Vec<u8> = (0..n).map(|i| u8::from(lh[i] == rh[i])).collect();
            assert_eq!(g, e);
        }
        // wtx_mask_xor8_u32
        let su: Vec<u32> = (0..n)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B9))
            .collect();
        let mv = 0xDEAD_BEEFu32;
        let ow = vec![if n == 0 { 0xAA } else { 0 }; (n.max(1)) * 4];
        let bs = vec![u32_bytes(&su), ow.clone()];
        let g = vv(
            &format!("wx_{nb}"),
            &fwtx,
            bs,
            vec![i64::from(mv), nb as i64],
            1,
            true,
        );
        if n == 0 {
            assert_eq!(g, ow);
        } else {
            let e: Vec<u32> = su.iter().map(|&x| x ^ mv).collect();
            assert_eq!(bytes_u32(&g), e);
        }
        // paeth_pred8
        let wv: Vec<i32> = (0..n).map(|i| ((i * 29) % 256) as i32).collect();
        let nv: Vec<i32> = (0..n).map(|i| ((i * 41 + 17) % 256) as i32).collect();
        let nw: Vec<i32> = (0..n).map(|i| ((i * 61 + 5) % 256) as i32).collect();
        let op = vec![if n == 0 { 0xAA } else { 0 }; (n.max(1)) * 4];
        let bs = vec![i32_bytes(&wv), i32_bytes(&nv), i32_bytes(&nw), op.clone()];
        let g = vv(&format!("pt_{nb}"), &fpth, bs, vec![nb as i64], 3, true);
        if n == 0 {
            assert_eq!(g, op);
        } else {
            let e: Vec<i32> = (0..n)
                .map(|i| {
                    let p = wv[i] + nv[i] - nw[i];
                    let (pa, pb, pc) = ((p - wv[i]).abs(), (p - nv[i]).abs(), (p - nw[i]).abs());
                    if pa <= pb && pa <= pc {
                        wv[i]
                    } else if pb <= pc {
                        nv[i]
                    } else {
                        nw[i]
                    }
                })
                .collect();
            assert_eq!(bytes_i32(&g), e);
        }
        // zigzag_u8_8
        let er: Vec<i32> = (0..n).map(|i| ((i as i32 * 17) % 256) - 128).collect();
        let oz = vec![if n == 0 { 0xAA } else { 0 }; (n.max(1)) * 4];
        let bs = vec![i32_bytes(&er), oz.clone()];
        let g = vv(&format!("zz_{nb}"), &fzz, bs, vec![nb as i64], 1, true);
        if n == 0 {
            assert_eq!(g, oz);
        } else {
            let e: Vec<i32> = er.iter().map(|&e| ((e << 1) ^ (e >> 7)) & 255).collect();
            assert_eq!(bytes_i32(&g), e);
        }
        // idct8_1d_combine
        let ev: Vec<i64> = (0..nb * 4)
            .map(|i| ((i as i64 * 123_457) - 500_000) * 1000)
            .collect();
        let od2: Vec<i64> = (0..nb * 4)
            .map(|i| ((i as i64 * 77_773) - 300_000) * 1000)
            .collect();
        let oi2 = vec![if n == 0 { 0xAA } else { 0 }; (n.max(1)) * 4];
        let bs = vec![i64_bytes(&ev), i64_bytes(&od2), oi2.clone()];
        let g = vv(&format!("id_{nb}"), &fidct, bs, vec![nb as i64], 2, true);
        if n == 0 {
            assert_eq!(g, oi2);
        } else {
            let mut e = vec![0i32; n];
            for b in 0..nb {
                for l in 0..4 {
                    let (a, d) = (ev[b * 4 + l], od2[b * 4 + l]);
                    e[b * 8 + l] = (a + d).min(i64::from(i32::MAX)).max(i64::from(i32::MIN)) as i32;
                    e[b * 8 + 7 - l] =
                        (a - d).min(i64::from(i32::MAX)).max(i64::from(i32::MIN)) as i32;
                }
            }
            assert_eq!(bytes_i32(&g), e);
        }
        // day_of_year_bits s=1 and s=8
        for (st, fd) in [(1usize, &fd1), (8usize, &fd8)] {
            let me = if st == 1 { nb } else { n };
            let r: Vec<u64> = (0..me)
                .map(|i| (i as u64).wrapping_mul(0x0123_4567_89AB_CDEF))
                .collect();
            let oy = vec![if me == 0 { 0xAA } else { 0 }; (me.max(1)) * 2];
            let bs = vec![u64_bytes(&r), oy.clone()];
            let g = vv(&format!("dy{st}_{nb}"), fd, bs, vec![nb as i64], 1, false);
            if me == 0 {
                assert_eq!(g, oy);
            } else {
                let e: Vec<u16> = r.iter().map(|&x| ((x >> 47) & 511) as u16).collect();
                assert_eq!(bytes_u16(&g), e);
            }
        }
        // rans_refill_branchless
        let nx: Vec<u32> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    10_000 + i as u32
                } else {
                    50_000 + i as u32
                }
            })
            .collect();
        let wd: Vec<u16> = (0..n).map(|i| (i * 313 + 7) as u16).collect();
        let (os, ob) = if n == 0 {
            (sen(4), sen(8))
        } else {
            (vec![0; n * 4], vec![0; n * 8])
        };
        let rbs = vec![u32_bytes(&nx), u16_bytes(&wd), os.clone(), ob.clone()];
        let gs = vv(
            &format!("rs_{nb}"),
            &frans,
            rbs.clone(),
            vec![n as i64],
            2,
            false,
        );
        let gb = vv(&format!("rb_{nb}"), &frans, rbs, vec![n as i64], 3, false);
        if n == 0 {
            assert_eq!((gs, gb), (os, ob));
        } else {
            let (sv, bv2) = (bytes_u32(&gs), bytes_u64(&gb));
            for i in 0..n {
                let nd = nx[i] < 32_768;
                assert_eq!(
                    sv[i],
                    if nd {
                        (nx[i] << 16) | u32::from(wd[i])
                    } else {
                        nx[i]
                    }
                );
                assert_eq!(bv2[i], if nd { 2 } else { 0 });
            }
        }
    }
    // 4. falsifier_c: cyclic_slice_acc all 3 shapes + straight-line 128B/32-u32
    let xs: Vec<i64> = (0..21).map(|i| i * 7 - 50).collect();
    let xsb = i64_bytes(&xs);
    for (tag, sh) in [
        ("sel", CyclicShape::SelectBound),
        ("and", CyclicShape::BitAndCond),
        ("rem", CyclicShape::ModularRem),
    ] {
        let f = mk_cyclic_shape(sh);
        let lf = sel_x(&f, None);
        assert_eq!(lf.reg_map.spills, 0);
        assert!(cmp_x(&f, None).code_bytes.contains(&0xC4));
        for &n in &[0usize, 1, 5, 8, 15, 16, 17, 21, 37] {
            let ex = compile_x86_64_exec(&lf, &exec_spec(vec![xsb.clone()], vec![n as i64], None))
                .unwrap();
            chk_l(&f, &ex.witness);
            let got = read_i64(&run_live_elf_exec(&format!("cyc_{tag}_{n}"), &ex.elf_bytes));
            let exp: i64 = match sh {
                CyclicShape::ModularRem => (0..n)
                    .map(|i| xs[i % xs.len()].wrapping_mul(3).wrapping_add(1))
                    .sum(),
                _ => (0..n.min(xs.len()))
                    .map(|i| xs[i].wrapping_mul(3).wrapping_add(1))
                    .sum(),
            };
            assert_eq!(got, exp, "cyc {tag} n={n}");
        }
        let oe = ex_run(
            &format!("cyc_{tag}_e"),
            &lf,
            vec![Vec::new()],
            vec![10],
            None,
        );
        assert_eq!(
            read_i64(&oe),
            if matches!(sh, CyclicShape::ModularRem) {
                10
            } else {
                1
            }
        );
    }
    let a128: Vec<u8> = (0..128).map(|i| (i * 11) as u8).collect();
    let b128: Vec<u8> = (0..128)
        .map(|i| if i % 4 == 0 { a128[i] } else { a128[i] ^ 7 })
        .collect();
    let g128 = vv(
        "bc128",
        &mk_byte_cmp_128(),
        vec![a128.clone(), b128.clone(), vec![0; 128]],
        vec![],
        2,
        true,
    );
    let e128: Vec<u8> = (0..128).map(|i| u8::from(a128[i] == b128[i])).collect();
    assert_eq!(g128, e128);
    let s32: Vec<u32> = (0..32).map(|i| (i as u32) * 12_345 + 99).collect();
    let msk = 0xCAFE_BABEu32;
    let g32 = vv(
        "wx32",
        &mk_wtx_32_u32(),
        vec![u32_bytes(&s32), vec![0; 128]],
        vec![i64::from(msk)],
        1,
        true,
    );
    assert_eq!(
        bytes_u32(&g32),
        s32.iter().map(|&x| x ^ msk).collect::<Vec<_>>()
    );
    // 5. falsifier_d: cost ablation Scalar64 on static N=4 vs VecI64x4 on static N=8 & batched
    let arch = ArchProfile::X86_64Avx2;
    let cands = [
        LoopCandidate {
            class: SelectedClass::Scalar64,
            unroll: 4,
        },
        LoopCandidate {
            class: SelectedClass::VecI64x4,
            unroll: 4,
        },
    ];
    let (fs4, fs8) = (mk_doy_static(4), mk_doy_static(8));
    let (lf4, lf8) = (sel_x(&fs4, None), sel_x(&fs8, None));
    assert_eq!(lf4.primary_class, SelectedClass::Scalar64);
    assert_eq!(lf8.primary_class, SelectedClass::VecI64x4);
    let sc = |f, ns, c| score_loop_lowering(f, ns, U64, U16, c, arch).unwrap();
    let sb = |f, ns| {
        select_best_loop_class(f, ns, U64, U16, &cands, arch)
            .unwrap()
            .class
    };
    let n4 = fs4.regions[fs4.root_region].nodes.clone();
    assert_eq!(sb(&fs4, &n4), SelectedClass::Scalar64);
    assert!(sc(&fs4, &n4, cands[0]) < sc(&fs4, &n4, cands[1]));
    let n8 = fs8.regions[fs8.root_region].nodes.clone();
    assert!(sc(&fs8, &n8, cands[1]) < sc(&fs8, &n8, cands[0]));
    assert_eq!(sel_x(&fd8, None).primary_class, SelectedClass::VecI64x4);
    let tb = fd8
        .nodes
        .iter()
        .find_map(|n| match n.op {
            Op::Theta { body, .. } => Some(body),
            _ => None,
        })
        .unwrap();
    let bn = fd8.regions[tb].nodes.clone();
    assert_eq!(sb(&fd8, &bn), SelectedClass::VecI64x4);
    assert!(sc(&fd8, &bn, cands[1]) < sc(&fd8, &bn, cands[0]));
    for fw in [&fcmp, &fwtx, &fdeq, &fpth, &fzz, &fidct] {
        assert!(sel_x(fw, None).primary_class.is_vec(), "wide {}", fw.name);
    }
}
