#![forbid(unsafe_code)]

use crate::exec::run_live_elf_exec;
use crate::helpers::{
    build_1buf_fold, build_hex_0d, build_loop_sw, build_lut16_hex_1d, build_memchr_scan,
    build_u16_sum_or_cksum, build_utf8_scan, build_virtio_ring_ex, check_tcb, cmp_x,
    count_inner_cond_branches, exec_spec, objdump_bytes, read_u32, run_exec, sel_x, u16_bytes,
    u64_bytes,
};
use crate::monoid_sw::build_monoid_sw;
use crate::read_u64::read_u64;
use crate::rng::splitmix64;
use zero::asm::{LoweredFunction, SelectedClass, compile_x86_64_exec};
use zero::ir::{CmpKind, ElemTy, Function, Op, ValueDomain};

fn verify_v020(f: &Function, expect_b_inner_zero: bool) -> LoweredFunction {
    let lf = sel_x(f, None);
    assert!(!matches!(
        lf.primary_class,
        SelectedClass::Scalar32 | SelectedClass::Scalar64
    ));
    assert_eq!((lf.reg_map.spills, lf.reg_map.hot_spills), (0, 0));
    let obj = cmp_x(f, None);
    assert!(obj.code_bytes.contains(&0xC4));
    let sw = if f.name == "hex_encode_1d" {
        build_monoid_sw(f)
    } else {
        build_loop_sw(f)
    };
    check_tcb(f, &sw, &obj.witness);
    let dis = objdump_bytes(
        &f.name,
        &obj.code_bytes[..obj.witness.layout.code_len],
        true,
    );
    if expect_b_inner_zero {
        let b = count_inner_cond_branches(&dis);
        assert_eq!(b, 0, "{} B_inner={b} != 0\n{dis}", f.name);
    }
    lf
}

fn run_out(
    tag: &str,
    lf: &LoweredFunction,
    bufs: Vec<Vec<u8>>,
    args: Vec<i64>,
    out: u8,
) -> Vec<u8> {
    let exec = compile_x86_64_exec(lf, &exec_spec(bufs, args, Some(out))).expect("compile exec");
    run_live_elf_exec(tag, &exec.elf_bytes)
}

fn build_cow_dirty_bitmap() -> Function {
    let (mut f, acc) = build_1buf_fold(
        "cow_dirty_bitmap",
        "bitmap",
        ElemTy::U64,
        i128::from(u64::MAX),
        ElemTy::U64,
        false,
        |b, b0, t| {
            let v = b.ld(ElemTy::U64, t[0], b0, t[1]);
            let pc = b.p(ElemTy::U64, Op::Popcnt(v));
            b.add(ElemTy::U64, t[2], pc)
        },
    );
    f.set_results(f.root_region, vec![acc]);
    f
}

fn build_memory_layout_align() -> Function {
    use ElemTy::U64 as U;
    let lim = 1_099_511_627_776i128;
    let bs = [
        ("req_bytes", false, U, 8, ValueDomain::range(0, lim)),
        (
            "out_span",
            true,
            U,
            8,
            ValueDomain::range(0, lim + 0x4000_0000),
        ),
    ];
    crate::helpers::build_0d_lanes(
        "memory_layout_align",
        &bs,
        8,
        false,
        &[],
        |b, _| {
            (
                b.c(U, 4095),
                b.c(U, !4095i64),
                b.c(U, 0xC000_0000),
                b.c(U, 0x4000_0000),
                b.c(U, 0),
            )
        },
        |b, &(c4095, cmask, chigh, chole, c0), m, _, i| {
            let aligned = b.and(U, b.add(U, b.ld(U, m, 0, i), c4095), cmask);
            let hole = b.sel(U, b.cmp(CmpKind::Ugt, aligned, chigh), chole, c0);
            b.st(m, 1, i, b.add(U, aligned, hole))
        },
    )
}

fn build_rans_step() -> Function {
    use ElemTy::U32;
    let top = ValueDomain::range(0, i128::from(u32::MAX));
    let bs = [
        ("states_in", false, U32, 8, top),
        ("lut_entries", false, U32, 8, top),
        ("refill_words", false, U32, 8, top),
        ("states_out", true, U32, 8, top),
        ("syms_out", true, U32, 8, top),
    ];
    crate::helpers::build_0d_lanes(
        "rans_step",
        &bs,
        8,
        false,
        &[],
        |b, _| [0, 1, 8, 12, 16, 20, 255, 4095, 65_535, 32_768].map(|v| b.c(U32, v)),
        |b, c, m, _, i| {
            let (st, e, rw) = (b.ld(U32, m, 0, i), b.ld(U32, m, 1, i), b.ld(U32, m, 2, i));
            let freq = b.add(U32, b.ushr(U32, e, c[5]), c[1]);
            let bias = b.and(U32, b.ushr(U32, e, c[2]), c[7]);
            let next = b.add(U32, b.mul(U32, freq, b.ushr(U32, st, c[3])), bias);
            let need = b.sel(U32, b.cmp(CmpKind::Ult, next, c[9]), c[1], c[0]);
            let rf = b.or(U32, b.shl(U32, next, c[4]), b.and(U32, rw, c[8]));
            let mk = b.sub(U32, c[0], need);
            let so = b.xor(U32, next, b.and(U32, b.xor(U32, rf, next), mk));
            let sym = b.or(U32, b.shl(U32, need, c[2]), b.and(U32, e, c[6]));
            let m = b.st(m, 3, i, so);
            b.st(m, 4, i, sym)
        },
    )
}

fn build_ntt_butterfly() -> Function {
    use ElemTy::{I32, I64};
    let d = ValueDomain::range(0, 8_380_416);
    let bs = [
        ("u", false, I64, 8, d),
        ("v", false, I64, 8, d),
        ("zeta", false, I64, 8, d),
        ("out_even", true, I64, 8, d),
        ("out_odd", true, I64, 8, d),
    ];
    crate::helpers::build_0d_lanes(
        "ntt_butterfly",
        &bs,
        8,
        false,
        &[],
        |b, _| {
            (
                b.c(I64, 8_380_417),
                b.c(I32, 58_728_449),
                b.c(I64, 32),
                b.c(I64, 0),
            )
        },
        |b, &(cq, qinv, c32, c0), m, _, i| {
            let (uk, vk, zk) = (b.ld(I64, m, 0, i), b.ld(I64, m, 1, i), b.ld(I64, m, 2, i));
            let a = b.mul(I64, vk, zk);
            let tlo = b.cast(b.mul(I32, b.cast(a, I32, true), qinv), I64, true);
            let mr = b.shr(I64, b.sub(I64, a, b.mul(I64, tlo, cq)), c32);
            let t = b.sel(I64, b.cmp(CmpKind::Lt, mr, c0), b.add(I64, mr, cq), mr);
            let (sum, diff) = (b.add(I64, uk, t), b.sub(I64, uk, t));
            let ev = b.sel(I64, b.cmp(CmpKind::Ge, sum, cq), b.sub(I64, sum, cq), sum);
            let od = b.sel(
                I64,
                b.cmp(CmpKind::Lt, diff, c0),
                b.add(I64, diff, cq),
                diff,
            );
            let m = b.st(m, 3, i, ev);
            b.st(m, 4, i, od)
        },
    )
}

#[test]
fn law_v020_1d_branchless_kernels_sweep_and_counterfactuals() {
    // 1. virtio_queue_avail: 0..=67 + non-pow2 mask 0x55 + OOB mask >= len
    let lf_v = verify_v020(&build_virtio_ring_ex(false, true), true);
    let run_v = |tag: &str, len: usize, n: usize, ai: u16, mask: u16, mut rng: u64| -> u64 {
        let ar: Vec<u16> = (0..len).map(|_| splitmix64(&mut rng) as u16).collect();
        let df: Vec<u16> = (0..len).map(|_| splitmix64(&mut rng) as u16).collect();
        let exp = (0..n.min(len)).fold(0u64, |acc, i| {
            let slot = usize::from(ai.wrapping_add(i as u16) & mask);
            if slot < len {
                acc.wrapping_add(u64::from(ar[slot] ^ df[slot] ^ (slot as u16)))
            } else {
                acc
            }
        });
        let got = read_u64(&run_exec(
            tag,
            &lf_v,
            vec![u16_bytes(&ar), u16_bytes(&df)],
            vec![n as i64, i64::from(ai), i64::from(mask)],
        ));
        assert_eq!(got, exp, "{tag}");
        got
    };
    for n in 0..=67 {
        run_v("virtio_n", 128, n, 19, 31, 0xA100_0000 + n as u64);
    }
    assert_ne!(
        run_v("virtio_55_1", 128, 67, 7, 0x55, 0x1111_2222_3333_4444),
        run_v("virtio_55_2", 128, 67, 7, 0x55, 0x9999_8888_7777_6666)
    );
    run_v("virtio_oob0", 10, 10, 0, 15, 0xCAFE_BABE_0000_0001);
    run_v("virtio_oob12", 10, 67, 12, 15, 0xCAFE_BABE_0000_0002);
    // 2. cow_dirty_bitmap: 0..=67 + SplitMix64 counterfactual
    let lf_c = verify_v020(&build_cow_dirty_bitmap(), true);
    let run_c = |n: usize, mut rng: u64| -> u64 {
        let ws: Vec<u64> = (0..n.max(1)).map(|_| splitmix64(&mut rng)).collect();
        let exp: u64 = ws[..n].iter().map(|w| u64::from(w.count_ones())).sum();
        let got = read_u64(&run_exec(
            "cow",
            &lf_c,
            vec![u64_bytes(&ws)],
            vec![n as i64],
        ));
        assert_eq!(got, exp, "cow n={n}");
        got
    };
    for n in 0..=67 {
        run_c(n, 0xB200_0000 + n as u64);
    }
    assert_ne!(
        run_c(67, 0x1010_2020_3030_4040),
        run_c(67, 0x5050_6060_7070_8080)
    );
    // 3. xdp_cksum: 0..=67 + SplitMix64 counterfactual
    let lf_x = verify_v020(
        &build_u16_sum_or_cksum(ElemTy::U32, true, false, false),
        true,
    );
    let run_x = |n: usize, mut rng: u64| -> u32 {
        let ws: Vec<u16> = (0..n.max(1)).map(|_| splitmix64(&mut rng) as u16).collect();
        let mut s: u32 = ws[..n].iter().map(|&w| u32::from(w)).sum();
        s = (s & 0xFFFF) + (s >> 16);
        let exp = (!((s & 0xFFFF) + (s >> 16))) & 0xFFFF;
        let got = read_u32(&run_exec(
            "xdp",
            &lf_x,
            vec![u16_bytes(&ws)],
            vec![n as i64],
        ));
        assert_eq!(got, exp, "xdp n={n}");
        got
    };
    for n in 0..=67 {
        run_x(n, 0xC300_0000 + n as u64);
    }
    assert_ne!(
        run_x(67, 0x1234_5678_9ABC_DEF0),
        run_x(67, 0x0FED_CBA9_8765_4321)
    );
    // 4. utf8_ascii_scan: 0..=135 + boundary dirty positions
    let lf_u = verify_v020(&build_utf8_scan(false, false), true);
    let run_u = |bs: &[u8], n: usize| -> u8 {
        let exp = u8::from(bs[..n].iter().all(|&b| (b & 0x80) == 0));
        let got = run_exec("utf8", &lf_u, vec![bs.to_vec()], vec![n as i64])[0];
        assert_eq!(got, exp, "utf8 n={n}");
        got
    };
    for n in 0..=135 {
        let mut rng = 0xD400_0000 + n as u64;
        let pure: Vec<u8> = (0..n.max(1))
            .map(|_| (splitmix64(&mut rng) & 0x7F) as u8)
            .collect();
        assert_eq!(run_u(&pure, n), 1);
        if n > 0 {
            let mut pos = vec![0, n / 2, n - 1];
            for e in [31, 32, 63, 64, 95, 96, 127, 128] {
                if e < n && !pos.contains(&e) {
                    pos.push(e);
                }
            }
            for p in pos {
                let mut d = pure.clone();
                d[p] |= 0x80;
                assert_eq!(run_u(&d, n), 0);
            }
        }
    }
    let mut s2 = [b'a'; 135];
    s2[134] = 0x81;
    assert_ne!(run_u(&[b'a'; 135], 135), run_u(&s2, 135));
    // 5. memchr_u8: 0..=67 + miss/hit + counterfactual
    let lf_m = verify_v020(&build_memchr_scan(), false);
    let run_m = |hay: &[u8], n: usize, nd: u8| -> u64 {
        let exp = hay[..n].iter().position(|&b| b == nd).unwrap_or(n) as u64;
        let got = read_u64(&run_exec(
            "memchr",
            &lf_m,
            vec![hay.to_vec()],
            vec![n as i64, i64::from(nd)],
        ));
        assert_eq!(got, exp, "memchr n={n}");
        got
    };
    let nd = 0xA5u8;
    for n in 0..=67 {
        let mut rng = 0xE500_0000 + n as u64;
        let base: Vec<u8> = (0..n.max(1))
            .map(|_| {
                let b = splitmix64(&mut rng) as u8;
                if b == nd { b ^ 1 } else { b }
            })
            .collect();
        assert_eq!(run_m(&base, n, nd), n as u64);
        if n > 0 {
            for p in [0, n / 2, n - 1] {
                let mut h = base.clone();
                h[p] = nd;
                assert_eq!(run_m(&h, n, nd), p as u64);
            }
        }
    }
    let (mut h1, mut h2) = (vec![1u8; 67], vec![1u8; 67]);
    (h1[5], h2[59]) = (nd, nd);
    assert_ne!(run_m(&h1, 67, nd), run_m(&h2, 67, nd));
}

#[test]
fn law_v020_hex_and_0d_kernels_parity_and_ntt_wraparound() {
    let hex_pair = |b: u8| -> u16 {
        let (hi, lo) = (b >> 4, b & 15);
        let h = if hi < 10 { hi + 48 } else { hi + 87 };
        let l = if lo < 10 { lo + 48 } else { lo + 87 };
        u16::from(h) | (u16::from(l) << 8)
    };
    let l0 = verify_v020(&build_hex_0d("hex_encode_0d"), true);
    let run_h0 = |mut rng: u64| -> Vec<u8> {
        let src: Vec<u8> = (0..8).map(|_| splitmix64(&mut rng) as u8).collect();
        let exp: Vec<u8> = src
            .iter()
            .flat_map(|&b| hex_pair(b).to_le_bytes())
            .collect();
        let out = run_out("hex0d", &l0, vec![src, vec![0; 16]], vec![], 1);
        assert_eq!(out, exp);
        out
    };
    assert_ne!(run_h0(0x1111_2222_3333_4444), run_h0(0xAAAA_BBBB_CCCC_DDDD));
    let l1 = verify_v020(&build_lut16_hex_1d(), true);
    let run_h1 = |n: usize, mut rng: u64| -> Vec<u8> {
        let src: Vec<u8> = (0..n.max(1)).map(|_| splitmix64(&mut rng) as u8).collect();
        let exp: Vec<u8> = src[..n]
            .iter()
            .flat_map(|&b| hex_pair(b).to_le_bytes())
            .collect();
        let out = run_out(
            "hex1d",
            &l1,
            vec![src, vec![0; n.max(1) * 2]],
            vec![n as i64],
            1,
        );
        assert_eq!(out[..n * 2], exp[..]);
        out
    };
    for n in 0..=67 {
        run_h1(n, 0xF600_0000 + n as u64);
    }
    assert_ne!(
        run_h1(67, 0x0102_0304_0506_0708),
        run_h1(67, 0x8070_6050_4030_2010)
    );
    // memory_layout_align 0D
    let lf_a = verify_v020(&build_memory_layout_align(), true);
    let run_a = |mut rng: u64| -> Vec<u8> {
        let (mut req, mut exp) = (Vec::with_capacity(64), Vec::with_capacity(64));
        for k in 0..8 {
            let v = if k == 0 {
                0xC000_0001
            } else {
                (splitmix64(&mut rng) % 1_099_511_627_776) + 1
            };
            req.extend_from_slice(&v.to_le_bytes());
            let al = (v + 4095) & !4095;
            exp.extend_from_slice(
                &(al + if al > 0xC000_0000 { 0x4000_0000 } else { 0 }).to_le_bytes(),
            );
        }
        let out = run_out("memlayout", &lf_a, vec![req, vec![0; 64]], vec![], 1);
        assert_eq!(out, exp);
        out
    };
    assert_ne!(run_a(0x4242_4242_0000_0001), run_a(0x4242_4242_0000_0002));
    // rans_step 0D
    let lf_r = verify_v020(&build_rans_step(), true);
    let run_r = |mut rng: u64| -> Vec<u8> {
        let (mut si, mut lu, mut rw, mut es, mut ey) = (vec![], vec![], vec![], vec![], vec![]);
        for _ in 0..8 {
            let (st, e, w) = (
                splitmix64(&mut rng) as u32,
                splitmix64(&mut rng) as u32,
                splitmix64(&mut rng) as u32,
            );
            si.extend_from_slice(&st.to_le_bytes());
            lu.extend_from_slice(&e.to_le_bytes());
            rw.extend_from_slice(&w.to_le_bytes());
            let next = ((e >> 20) + 1)
                .wrapping_mul(st >> 12)
                .wrapping_add((e >> 8) & 4095);
            let (need, rf) = (u32::from(next < 32_768), (next << 16) | (w & 65_535));
            let so = next ^ ((rf ^ next) & 0u32.wrapping_sub(need));
            es.extend_from_slice(&so.to_le_bytes());
            ey.extend_from_slice(&((need << 8) | (e & 255)).to_le_bytes());
        }
        let bufs = vec![si, lu, rw, vec![0; 32], vec![0; 32]];
        let gs = run_out("rans_st", &lf_r, bufs.clone(), vec![], 3);
        let gy = run_out("rans_sym", &lf_r, bufs, vec![], 4);
        assert_eq!((&gs, &gy), (&es, &ey));
        gs
    };
    assert_ne!(run_r(0x3141_5926_5358_9793), run_r(0x2718_2818_2845_9045));
    // ntt_butterfly 0D with negative i32 wraparound & negative mr
    const Q: i64 = 8_380_417;
    let lf_n = verify_v020(&build_ntt_butterfly(), true);
    let run_n = |mut rng: u64| -> (Vec<u8>, Vec<u8>) {
        let (mut u, mut v, mut z) = ([0i64; 8], [0i64; 8], [0i64; 8]);
        for k in 0..8 {
            u[k] = (splitmix64(&mut rng) % (Q as u64)) as i64;
            v[k] = (splitmix64(&mut rng) % (Q as u64)) as i64;
            z[k] = (splitmix64(&mut rng) % (Q as u64)) as i64;
        }
        (u[0], v[0], z[0], u[1], v[1], z[1]) =
            (Q - 1, 5_000_000, 7_000_000, 1, 6_111_111, 8_000_001);
        let (mut ee, mut eo, mut neg32, mut neg_mr) = (vec![], vec![], false, false);
        for k in 0..8 {
            let a = v[k] * z[k];
            neg32 |= (a as i32) < 0;
            let t_lo = i64::from((a as i32).wrapping_mul(58_728_449));
            let mr = (a - t_lo * Q) >> 32;
            neg_mr |= mr < 0;
            let t = if mr < 0 { mr + Q } else { mr };
            let (sum, diff) = (u[k] + t, u[k] - t);
            ee.extend_from_slice(&(if sum >= Q { sum - Q } else { sum }).to_le_bytes());
            eo.extend_from_slice(&(if diff < 0 { diff + Q } else { diff }).to_le_bytes());
        }
        assert!(neg32 && neg_mr);
        let to_b = |a: &[i64; 8]| -> Vec<u8> { a.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let bufs = vec![to_b(&u), to_b(&v), to_b(&z), vec![0; 64], vec![0; 64]];
        let ge = run_out("ntt_e", &lf_n, bufs.clone(), vec![], 3);
        let go = run_out("ntt_o", &lf_n, bufs, vec![], 4);
        assert_eq!((&ge, &go), (&ee, &eo));
        (ge, go)
    };
    assert_ne!(run_n(0x7777_1111_2222_3333), run_n(0x8888_4444_5555_6666));
}
