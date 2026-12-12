#![forbid(unsafe_code)]

use crate::helpers::{
    bytes_i32, bytes_u64, cast, ci, i32_bytes, ld, pn, read_two_u64, ro_buf, run_monoid, rw_buf,
    sel, st, u64_bytes,
};
use crate::le_bytes::u32_bytes;
use crate::monoid_sw::{verify_and_disasm, wrap_outer_len_guard};
use crate::read_u64::read_u64;
use crate::rng::splitmix64;
use zero::ir::{CmpKind, ElemTy, Function, Op, ValueDomain};

#[test]
fn law_oos_monoid_1_and_2_fused_map_fold_and_popcount() {
    let mut f = Function::new("oos_fused_map_fold");
    f.return_tys = vec![ElemTy::U64];
    let (ba, bb) = (
        ro_buf(&mut f, 0, "a", ElemTy::U32),
        ro_buf(&mut f, 1, "b", ElemTy::U32),
    );
    let n_param = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
    let k_param = f.add_param("k", ElemTy::U32, ValueDomain::top());
    let r = f.root_region;
    let (la, lb, init) = (
        pn(&mut f, r, ElemTy::U64, Op::SliceLen(ba)),
        pn(&mut f, r, ElemTy::U64, Op::SliceLen(bb)),
        ci(&mut f, r, ElemTy::U64, 17),
    );
    let proj = wrap_outer_len_guard(
        &mut f,
        &[la, lb],
        n_param,
        &[(init, ElemTy::U64)],
        |func, ti, args| {
            let (mem, acc, body) = (args[0], args[1], func.nodes[args[0]].region);
            let va = ld(func, body, ElemTy::U32, mem, ba, ti);
            let vb = ld(func, body, ElemTy::U32, mem, bb, ti);
            let (va64, vb64, k64) = (
                cast(func, body, va, ElemTy::U64, false),
                cast(func, body, vb, ElemTy::U64, false),
                cast(func, body, k_param, ElemTy::U64, false),
            );
            let c3 = ci(func, body, ElemTy::U64, 3);
            let mul = pn(func, body, ElemTy::U64, Op::Mul(va64, c3));
            let xored = pn(func, body, ElemTy::U64, Op::BitXor(vb64, k64));
            let term = pn(func, body, ElemTy::U64, Op::Add(mul, xored));
            (mem, vec![pn(func, body, ElemTy::U64, Op::Add(acc, term))])
        },
    );
    f.set_results(r, vec![proj[1]]);
    verify_and_disasm(&f, true);
    let mut rng = 0x1111_2222_3333_4444u64;
    let mk_u32 = |r: &mut u64| -> Vec<u32> { (0..21).map(|_| splitmix64(r) as u32).collect() };
    let (a1, b1, a2, b2) = (
        mk_u32(&mut rng),
        mk_u32(&mut rng),
        mk_u32(&mut rng),
        mk_u32(&mut rng),
    );
    let (k1, k2) = (0x1357_9BDFu32, 0x2468_ACE0u32);
    let fmf = |a: &[u32], b: &[u32], n: usize, k: u32| -> u64 {
        (0..n).fold(17u64, |acc, i| {
            acc.wrapping_add(
                u64::from(a[i])
                    .wrapping_mul(3)
                    .wrapping_add(u64::from(b[i]) ^ u64::from(k)),
            )
        })
    };
    for n in [0usize, 5, 8, 21] {
        let g1 = read_u64(&run_monoid(
            &f,
            vec![u32_bytes(&a1), u32_bytes(&b1)],
            vec![n as i64, i64::from(k1)],
            None,
            &format!("fmf1_{n}"),
        ));
        let g2 = read_u64(&run_monoid(
            &f,
            vec![u32_bytes(&a2), u32_bytes(&b2)],
            vec![n as i64, i64::from(k2)],
            None,
            &format!("fmf2_{n}"),
        ));
        assert_eq!((g1, g2), (fmf(&a1, &b1, n, k1), fmf(&a2, &b2, n, k2)));
        if n > 0 {
            assert_ne!(g1, g2);
        }
    }
    let mut fp = Function::new("oos_popcount_bitmap");
    fp.return_tys = vec![ElemTy::U64];
    let (pa, pb) = (
        ro_buf(&mut fp, 0, "a", ElemTy::U64),
        ro_buf(&mut fp, 1, "b", ElemTy::U64),
    );
    let p_n = fp.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
    let pr = fp.root_region;
    let (pla, plb, pinit) = (
        pn(&mut fp, pr, ElemTy::U64, Op::SliceLen(pa)),
        pn(&mut fp, pr, ElemTy::U64, Op::SliceLen(pb)),
        ci(&mut fp, pr, ElemTy::U64, 5),
    );
    let pproj = wrap_outer_len_guard(
        &mut fp,
        &[pla, plb],
        p_n,
        &[(pinit, ElemTy::U64)],
        |func, ti, args| {
            let (mem, acc, body) = (args[0], args[1], func.nodes[args[0]].region);
            let va = ld(func, body, ElemTy::U64, mem, pa, ti);
            let vb = ld(func, body, ElemTy::U64, mem, pb, ti);
            let both = pn(func, body, ElemTy::U64, Op::BitAnd(va, vb));
            let pc = pn(func, body, ElemTy::U64, Op::Popcnt(both));
            (mem, vec![pn(func, body, ElemTy::U64, Op::Add(acc, pc))])
        },
    );
    fp.set_results(pr, vec![pproj[1]]);
    verify_and_disasm(&fp, true);
    let mut prng = 0x2222_3333_4444_5555u64;
    let mk_u64 = |r: &mut u64| -> Vec<u64> { (0..29).map(|_| splitmix64(r)).collect() };
    let (u1, v1, u2, v2) = (
        mk_u64(&mut prng),
        mk_u64(&mut prng),
        mk_u64(&mut prng),
        mk_u64(&mut prng),
    );
    let pop = |a: &[u64], b: &[u64], n: usize| -> u64 {
        5 + (0..n)
            .map(|i| u64::from((a[i] & b[i]).count_ones()))
            .sum::<u64>()
    };
    for n in [0usize, 3, 4, 15, 29] {
        let g1 = read_u64(&run_monoid(
            &fp,
            vec![u64_bytes(&u1), u64_bytes(&v1)],
            vec![n as i64],
            None,
            &format!("pop1_{n}"),
        ));
        let g2 = read_u64(&run_monoid(
            &fp,
            vec![u64_bytes(&u2), u64_bytes(&v2)],
            vec![n as i64],
            None,
            &format!("pop2_{n}"),
        ));
        assert_eq!((g1, g2), (pop(&u1, &v1, n), pop(&u2, &v2, n)));
        if n > 0 {
            assert_ne!(g1, g2);
        }
    }
}

#[test]
fn law_oos_monoid_3_4_5_argmax_prefix_scan_and_adler32() {
    let mut rng = 0x3333_4444_5555_6666u64;
    let mut a1: Vec<i32> = (0..37).map(|_| splitmix64(&mut rng) as i32).collect();
    let mut a2: Vec<i32> = (0..37).map(|_| splitmix64(&mut rng) as i32).collect();
    (a1[3], a1[19], a1[2], a1[33]) = (0x7000_0001, 0x7000_0001, -0x7000_0001, -0x7000_0001);
    (a2[5], a2[24], a2[7], a2[31]) = (0x6000_0002, 0x6000_0002, -0x6000_0002, -0x6000_0002);
    for (is_min, strict) in [(false, true), (false, false), (true, true), (true, false)] {
        let mut f = Function::new(format!("oos_argmax_{is_min}_{strict}"));
        f.return_tys = vec![ElemTy::I32, ElemTy::U64];
        let ba = ro_buf(&mut f, 0, "a", ElemTy::I32);
        let np = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
        let r = f.root_region;
        let la = pn(&mut f, r, ElemTy::U64, Op::SliceLen(ba));
        let iv = ci(
            &mut f,
            r,
            ElemTy::I32,
            if is_min {
                i64::from(i32::MAX)
            } else {
                i64::from(i32::MIN)
            },
        );
        let ii = ci(&mut f, r, ElemTy::U64, -1);
        let proj = wrap_outer_len_guard(
            &mut f,
            &[la],
            np,
            &[(iv, ElemTy::I32), (ii, ElemTy::U64)],
            |func, ti, args| {
                let (mem, bv, bi, body) = (args[0], args[1], args[2], func.nodes[args[0]].region);
                let cand = ld(func, body, ElemTy::I32, mem, ba, ti);
                let ck = match (is_min, strict) {
                    (false, true) => CmpKind::Gt,
                    (false, false) => CmpKind::Ge,
                    (true, true) => CmpKind::Lt,
                    (true, false) => CmpKind::Le,
                };
                let cond = pn(func, body, ElemTy::Bool, Op::Cmp(ck, cand, bv));
                (
                    mem,
                    vec![
                        sel(func, body, ElemTy::I32, cond, cand, bv),
                        sel(func, body, ElemTy::U64, cond, ti, bi),
                    ],
                )
            },
        );
        f.set_results(r, vec![proj[1], proj[2]]);
        verify_and_disasm(&f, true);
        let oracle = |arr: &[i32], n: usize| -> (i32, u64) {
            let (mut bv, mut bi) = (if is_min { i32::MAX } else { i32::MIN }, u64::MAX);
            for (i, &x) in arr[..n].iter().enumerate() {
                if match (is_min, strict) {
                    (false, true) => x > bv,
                    (false, false) => x >= bv,
                    (true, true) => x < bv,
                    (true, false) => x <= bv,
                } {
                    (bv, bi) = (x, i as u64);
                }
            }
            (bv, bi)
        };
        for n in [0usize, 5, 8, 19, 37] {
            let (gv1, gi1) = read_two_u64(&run_monoid(
                &f,
                vec![i32_bytes(&a1)],
                vec![n as i64],
                None,
                &format!("am1_{n}"),
            ));
            let (gv2, gi2) = read_two_u64(&run_monoid(
                &f,
                vec![i32_bytes(&a2)],
                vec![n as i64],
                None,
                &format!("am2_{n}"),
            ));
            assert_eq!(
                ((gv1 as i32, gi1), (gv2 as i32, gi2)),
                (oracle(&a1, n), oracle(&a2, n))
            );
            if n > 0 {
                assert_ne!((gv1 as i32, gi1), (gv2 as i32, gi2));
            }
        }
    }
    let build_scan = |ty: ElemTy, use_max: bool, inclusive: bool| -> Function {
        let mut f = Function::new(format!("oos_scan_{ty:?}_{use_max}_{inclusive}"));
        f.return_tys = vec![ty];
        let (bi, bo) = (ro_buf(&mut f, 0, "inp", ty), rw_buf(&mut f, 1, "out", ty));
        let np = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
        let r = f.root_region;
        let (li, lo, init) = (
            pn(&mut f, r, ElemTy::U64, Op::SliceLen(bi)),
            pn(&mut f, r, ElemTy::U64, Op::SliceLen(bo)),
            ci(&mut f, r, ty, if use_max { -500 } else { 11 }),
        );
        let proj = wrap_outer_len_guard(&mut f, &[li, lo], np, &[(init, ty)], |func, ti, args| {
            let (mem, acc, body) = (args[0], args[1], func.nodes[args[0]].region);
            let x = ld(func, body, ty, mem, bi, ti);
            let nxt = pn(
                func,
                body,
                ty,
                if use_max {
                    Op::Max(acc, x)
                } else {
                    Op::Add(acc, x)
                },
            );
            let nm = st(func, body, mem, bo, ti, if inclusive { nxt } else { acc });
            (nm, vec![nxt])
        });
        f.set_results(r, vec![proj[1]]);
        f
    };
    let mut srng = 0x4444_5555_6666_7777u64;
    let x1: Vec<i32> = (0..35)
        .map(|_| (splitmix64(&mut srng) as i32) >> 16)
        .collect();
    let x2: Vec<i32> = (0..35)
        .map(|_| (splitmix64(&mut srng) as i32) >> 16)
        .collect();
    for (use_max, inclusive) in [(false, true), (false, false), (true, true), (true, false)] {
        let f = build_scan(ElemTy::I32, use_max, inclusive);
        verify_and_disasm(&f, true);
        let oracle = |inp: &[i32], n: usize| -> (Vec<i32>, i32) {
            let (mut acc, mut out) = (if use_max { -500i32 } else { 11i32 }, vec![0i32; inp.len()]);
            for i in 0..n {
                let nxt = if use_max {
                    acc.max(inp[i])
                } else {
                    acc.wrapping_add(inp[i])
                };
                out[i] = if inclusive { nxt } else { acc };
                acc = nxt;
            }
            (out, acc)
        };
        for n in [0usize, 3, 8, 13, 35] {
            let z = vec![0u8; x1.len() * 4];
            let g1 = bytes_i32(&run_monoid(
                &f,
                vec![i32_bytes(&x1), z.clone()],
                vec![n as i64],
                Some(1),
                &format!("sc1_{n}"),
            ));
            let g2 = bytes_i32(&run_monoid(
                &f,
                vec![i32_bytes(&x2), z.clone()],
                vec![n as i64],
                Some(1),
                &format!("sc2_{n}"),
            ));
            let ((e1, ea1), (e2, ea2)) = (oracle(&x1, n), oracle(&x2, n));
            assert_eq!((&g1, &g2), (&e1, &e2));
            let r1 = read_u64(&run_monoid(
                &f,
                vec![i32_bytes(&x1), z],
                vec![n as i64],
                None,
                &format!("scr_{n}"),
            )) as i32;
            assert_eq!(r1, ea1);
            if n > 0 {
                assert_ne!((g1, ea1), (g2, ea2));
            }
        }
    }
    let u1: Vec<u64> = (0..19).map(|_| splitmix64(&mut srng)).collect();
    let u2: Vec<u64> = (0..19).map(|_| splitmix64(&mut srng)).collect();
    for inclusive in [true, false] {
        let f64 = build_scan(ElemTy::U64, false, inclusive);
        verify_and_disasm(&f64, true);
        let oracle64 = |inp: &[u64], n: usize| -> Vec<u64> {
            let (mut acc, mut out) = (11u64, vec![0u64; inp.len()]);
            for i in 0..n {
                let nxt = acc.wrapping_add(inp[i]);
                out[i] = if inclusive { nxt } else { acc };
                acc = nxt;
            }
            out
        };
        for n in [0usize, 3, 4, 19] {
            let z = vec![0u8; u1.len() * 8];
            let g1 = bytes_u64(&run_monoid(
                &f64,
                vec![u64_bytes(&u1), z.clone()],
                vec![n as i64],
                Some(1),
                &format!("s64_1_{n}"),
            ));
            let g2 = bytes_u64(&run_monoid(
                &f64,
                vec![u64_bytes(&u2), z],
                vec![n as i64],
                Some(1),
                &format!("s64_2_{n}"),
            ));
            assert_eq!((&g1, &g2), (&oracle64(&u1, n), &oracle64(&u2, n)));
            if n > 0 {
                assert_ne!(g1, g2);
            }
        }
    }
    let mut arng = 0x5555_6666_7777_8888u64;
    let t1: Vec<u32> = (0..37)
        .map(|_| (splitmix64(&mut arng) as u32) & 0xFFFF)
        .collect();
    let t2: Vec<u32> = (0..37)
        .map(|_| (splitmix64(&mut arng) as u32) & 0xFFFF)
        .collect();
    for adler in [false, true] {
        let mut f = Function::new(if adler { "oos_adler32" } else { "oos_two_acc" });
        f.return_tys = vec![ElemTy::U64, ElemTy::U64];
        let ba = ro_buf(&mut f, 0, "a", ElemTy::U32);
        let np = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
        let r = f.root_region;
        let (la, i1, i2) = (
            pn(&mut f, r, ElemTy::U64, Op::SliceLen(ba)),
            ci(&mut f, r, ElemTy::U64, 1),
            ci(&mut f, r, ElemTy::U64, if adler { 0 } else { 99 }),
        );
        let proj = wrap_outer_len_guard(
            &mut f,
            &[la],
            np,
            &[(i1, ElemTy::U64), (i2, ElemTy::U64)],
            |func, ti, args| {
                let (mem, s1, s2, body) = (args[0], args[1], args[2], func.nodes[args[0]].region);
                let x = ld(func, body, ElemTy::U32, mem, ba, ti);
                let x64 = cast(func, body, x, ElemTy::U64, false);
                let n1 = pn(func, body, ElemTy::U64, Op::Add(s1, x64));
                let n2 = pn(
                    func,
                    body,
                    ElemTy::U64,
                    if adler {
                        Op::Add(s2, n1)
                    } else {
                        Op::BitXor(s2, x64)
                    },
                );
                (mem, vec![n1, n2])
            },
        );
        f.set_results(r, vec![proj[1], proj[2]]);
        verify_and_disasm(&f, true);
        let oracle = |arr: &[u32], n: usize| -> (u64, u64) {
            let (mut s1, mut s2) = (1u64, if adler { 0u64 } else { 99u64 });
            for &x in &arr[..n] {
                s1 = s1.wrapping_add(u64::from(x));
                s2 = if adler {
                    s2.wrapping_add(s1)
                } else {
                    s2 ^ u64::from(x)
                };
            }
            (s1, s2)
        };
        for n in [0usize, 3, 8, 19, 37] {
            let g1 = read_two_u64(&run_monoid(
                &f,
                vec![u32_bytes(&t1)],
                vec![n as i64],
                None,
                &format!("ta1_{adler}_{n}"),
            ));
            let g2 = read_two_u64(&run_monoid(
                &f,
                vec![u32_bytes(&t2)],
                vec![n as i64],
                None,
                &format!("ta2_{adler}_{n}"),
            ));
            assert_eq!((g1, g2), (oracle(&t1, n), oracle(&t2, n)));
            if n > 0 {
                assert_ne!(g1, g2);
            }
        }
    }
}
