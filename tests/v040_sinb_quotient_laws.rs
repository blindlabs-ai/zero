#![forbid(unsafe_code)]

//! Sovereign Fugue Lane B (`Sin B`) algebraic quotient laws:
//! - Law 1 (Class I): `K <= 8` straight-line SIMD-lane kernels (`zcc_paeth_pred8`,
//!   `zcc_zigzag_u8_8`) unroll cleanly via `ConstTripThetaUnroll` to `T = 0` DAGs and
//!   emit `0xC4` VEX AVX2 with live SplitMix64 counterfactual parity.
//! - Law 2 (Class II): `K >= 16` (`16`/`32`) vectorizable `Op::Theta` loops (both
//!   read-only Fold AND store-Map lockstep zips) collapse lockstep predicates cleanly
//!   regardless of `has_store`, yield from `ConstUnroll` to `VecAlgebraAvx2` /
//!   `ThetaSimdLoop`, and pass `tcb::verify_all` + live `ET_EXEC` counterfactual parity.
//! - Law 3 (Weak Commutator & Class III Budget): `[simplify_zip, ConstUnroll]` and
//!   `[ConstUnroll, VecAlgebra/SIMD]` commute on both 2-IV and 1-IV forms, while
//!   non-vectorizable Class III loops remain governed by the expansion budget.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use rng::splitmix64;
use zero::asm::{ExecSpec, TargetCpu, compile_x86_64_exec, compile_x86_64_object, select_function};
use zero::cli::bench_kernels::{ZCC_PAETH_PRED8_SRC, ZCC_ZIGZAG_U8_8_SRC};
use zero::cli::compile_module_scc_closed_loop;
use zero::fe::{compile_source_via_rustc_mir, normalize_counted_loops, parse_rust_module};
use zero::ir::{
    ArchProfile, AxiomId, BufAccess, BufDecl, CmpKind, ElemTy, Function, LoopSelectorId, Op,
    RegionKind, RvsdgModule, ValueDomain, ZeroStubOracle,
};
use zero::monoid::classify_vec_algebra_raw;
use zero::opt::{analyze_function, prove_and_optimize, unroll_function};
use zero::tcb::verify_all;

const PROF: ArchProfile = ArchProfile::X86_64Avx2;

fn count_thetas(func: &Function) -> usize {
    func.nodes
        .iter()
        .filter(|n| matches!(n.op, Op::Theta { .. }))
        .count()
}

fn find_fn<'a>(m: &'a RvsdgModule, name: &str) -> &'a Function {
    m.functions
        .iter()
        .find(|f| f.name == name || f.name.ends_with(&format!("::{name}")))
        .unwrap_or_else(|| panic!("missing function {name}"))
}

fn verify_and_select(
    func: &Function,
) -> (zero::opt::VerifiedOptResult, zero::asm::LoweredFunction) {
    let opt = prove_and_optimize(func, PROF)
        .unwrap_or_else(|e| panic!("prove_and_optimize failed on {}: {e:?}", func.name));
    let low = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .unwrap_or_else(|e| panic!("select_function failed on {}: {e:?}", func.name));
    let obj = compile_x86_64_object(&low)
        .unwrap_or_else(|e| panic!("compile_x86_64_object failed on {}: {e:?}", func.name));
    assert!(
        obj.code_bytes.contains(&0xC4),
        "{}: expected 0xC4 VEX AVX2 encoding",
        func.name
    );
    verify_all(
        &RvsdgModule::single(func.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .unwrap_or_else(|e| panic!("tcb::verify_all failed on {}: {e:?}", func.name));
    (opt, low)
}

fn pack_i32s(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn unpack_i32s(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn pack_u32s(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn unpack_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn has_single_cmp_theta(func: &Function) -> bool {
    func.nodes.iter().any(|n| {
        if let Op::Theta { body, .. } = n.op {
            let cont = func.regions[body].results[0];
            matches!(func.nodes[cont].op, Op::Cmp(..))
        } else {
            false
        }
    })
}

fn assert_no_const_unroll(func: &Function, opt: &zero::opt::VerifiedOptResult) {
    assert!(
        !opt.trace
            .steps
            .iter()
            .any(|s| s.axiom == AxiomId::ConstTripThetaUnroll),
        "{}: Class II vectorizable loop must yield from ConstTripThetaUnroll",
        func.name
    );
    assert!(
        count_thetas(&opt.optimized.func) >= 1,
        "{}: expected Op::Theta preserved for SIMD vectorizer",
        func.name
    );
}

#[test]
fn law1_class1_k8_paeth_and_zigzag_unroll_to_0xc4_vex_with_splitmix_parity() {
    let mut seed = 0xB040_51AB_0000_0001u64;

    // 1. zcc_paeth_pred8 (K = 8)
    let paeth_fn = parse_rust_module(ZCC_PAETH_PRED8_SRC)
        .expect("parse paeth")
        .functions
        .into_iter()
        .next()
        .unwrap();
    let (paeth_opt, paeth_low) = verify_and_select(&paeth_fn);
    assert_eq!(count_thetas(&paeth_opt.optimized.func), 0);
    assert!(
        paeth_opt
            .trace
            .steps
            .iter()
            .any(|s| s.axiom == AxiomId::ConstTripThetaUnroll)
    );

    let mut paeth_outputs = Vec::new();
    for trial in 0..2 {
        let w: Vec<i32> = (0..8)
            .map(|_| (splitmix64(&mut seed) % 256) as i32)
            .collect();
        let n: Vec<i32> = (0..8)
            .map(|_| (splitmix64(&mut seed) % 256) as i32)
            .collect();
        let nw: Vec<i32> = (0..8)
            .map(|_| (splitmix64(&mut seed) % 256) as i32)
            .collect();
        let mut host_bufs = vec![
            w.iter().map(|&x| i64::from(x)).collect(),
            n.iter().map(|&x| i64::from(x)).collect(),
            nw.iter().map(|&x| i64::from(x)).collect(),
            vec![0i64; 8],
        ];
        let mut oracle = ZeroStubOracle;
        paeth_fn
            .eval_with_host(&[], &mut host_bufs, &mut oracle)
            .expect("eval paeth");
        let expected: Vec<i32> = host_bufs[3].iter().map(|&x| x as i32).collect();

        let spec = ExecSpec {
            buf_inputs: vec![pack_i32s(&w), pack_i32s(&n), pack_i32s(&nw), vec![0u8; 32]],
            primary_out_buf: Some(3),
            ..ExecSpec::default()
        };
        let exe = compile_x86_64_exec(&paeth_low, &spec).expect("exec paeth");
        let stdout = exec::run_live_elf_exec(&format!("sinb_paeth_{trial}"), &exe.elf_bytes);
        let got = unpack_i32s(&stdout);
        assert_eq!(got, expected, "paeth live != eval");
        paeth_outputs.push(got);
    }
    assert_ne!(paeth_outputs[0], paeth_outputs[1]);

    // 2. zcc_zigzag_u8_8 (K = 8)
    let zz_fn = parse_rust_module(ZCC_ZIGZAG_U8_8_SRC)
        .expect("parse zigzag")
        .functions
        .into_iter()
        .next()
        .unwrap();
    let (zz_opt, zz_low) = verify_and_select(&zz_fn);
    assert_eq!(count_thetas(&zz_opt.optimized.func), 0);
    assert!(
        zz_opt
            .trace
            .steps
            .iter()
            .any(|s| s.axiom == AxiomId::ConstTripThetaUnroll)
    );

    let mut zz_outputs = Vec::new();
    for trial in 0..2 {
        let err: Vec<i32> = (0..8)
            .map(|_| ((splitmix64(&mut seed) % 256) as i32) - 128)
            .collect();
        let mut host_bufs = vec![err.iter().map(|&x| i64::from(x)).collect(), vec![0i64; 8]];
        let mut oracle = ZeroStubOracle;
        zz_fn
            .eval_with_host(&[], &mut host_bufs, &mut oracle)
            .expect("eval zigzag");
        let expected: Vec<i32> = host_bufs[1].iter().map(|&x| x as i32).collect();

        let spec = ExecSpec {
            buf_inputs: vec![pack_i32s(&err), vec![0u8; 32]],
            primary_out_buf: Some(1),
            ..ExecSpec::default()
        };
        let exe = compile_x86_64_exec(&zz_low, &spec).expect("exec zigzag");
        let stdout = exec::run_live_elf_exec(&format!("sinb_zigzag_{trial}"), &exe.elf_bytes);
        let got = unpack_i32s(&stdout);
        assert_eq!(got, expected, "zigzag live != eval");
        zz_outputs.push(got);
    }
    assert_ne!(zz_outputs[0], zz_outputs[1]);
}

#[test]
fn law2_class2_k16_k32_readonly_fold_and_store_map_yield_to_avx2() {
    let src = r#"
pub fn ro_equal_32(left: &[u8; 32], right: &[u8; 32]) -> bool {
    let mut diff = 0_u8;
    for (a, b) in left.iter().zip(right.iter()) {
        diff |= *a ^ *b;
    }
    diff == 0
}

pub fn ro_xor_fold_16(left: &[u32; 16], right: &[u32; 16]) -> u32 {
    let mut acc = 0_u32;
    for (a, b) in left.iter().zip(right.iter()) {
        acc ^= *a ^ *b;
    }
    acc
}

pub fn st_zip_xor_32(dst: &mut [u8; 32], src: &[u8; 32]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d ^= *s;
    }
}

pub fn st_zip_add_16(dst: &mut [u32; 16], src: &[u32; 16]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = d.wrapping_add(*s);
    }
}
"#;
    let m = compile_source_via_rustc_mir("v040_sinb_class2", src).expect("compile mir");
    let mut seed = 0x51AB_C1A5_5000_0002u64;

    // A. Read-only lockstep zip K=32 (u8)
    {
        let mut f = find_fn(&m, "ro_equal_32").clone();
        normalize_counted_loops(&mut f);
        assert!(
            has_single_cmp_theta(&f),
            "simplify_lockstep_zip_pred must collapse read-only zip predicate to single Cmp"
        );
        assert!(classify_vec_algebra_raw(&f, None, false).is_ok());
        let (opt, low) = verify_and_select(&f);
        assert_no_const_unroll(&f, &opt);

        let rep =
            compile_module_scc_closed_loop(&RvsdgModule::single(f.clone()), None, TargetCpu::Zen2)
                .expect("closed loop ro_equal_32");
        assert!(rep.receipts[0].tcb_ok);
        assert!(
            rep.selector_win_counts
                .get(&LoopSelectorId::VecAlgebraAvx2)
                .copied()
                .unwrap_or(0)
                >= 1,
            "expected VecAlgebraAvx2 win for ro_equal_32, got {:?}",
            rep.selector_win_counts
        );

        let left: Vec<u8> = (0..32).map(|_| splitmix64(&mut seed) as u8).collect();
        let mut diff = left.clone();
        diff[19] ^= 0x10;
        for (tag, rhs, exp) in [("eq", &left, 1i64), ("ne", &diff, 0i64)] {
            let mut host_bufs = vec![
                left.iter().map(|&b| i64::from(b)).collect(),
                rhs.iter().map(|&b| i64::from(b)).collect(),
            ];
            let mut oracle = ZeroStubOracle;
            let eval_ret = f.eval_with_host(&[], &mut host_bufs, &mut oracle).unwrap();
            assert_eq!(eval_ret, vec![exp]);
            let spec = ExecSpec {
                buf_inputs: vec![left.clone(), rhs.clone()],
                ..ExecSpec::default()
            };
            let exe = compile_x86_64_exec(&low, &spec).expect("exec ro_equal_32");
            let stdout = exec::run_live_elf_exec(&format!("sinb_ro_eq32_{tag}"), &exe.elf_bytes);
            let live_ret = i64::from_le_bytes(stdout[..8].try_into().unwrap());
            assert_eq!(vec![live_ret], eval_ret);
        }
    }

    // B. Read-only lockstep zip K=16 (u32)
    {
        let mut f = find_fn(&m, "ro_xor_fold_16").clone();
        normalize_counted_loops(&mut f);
        assert!(has_single_cmp_theta(&f));
        let (opt, low) = verify_and_select(&f);
        assert_no_const_unroll(&f, &opt);

        let rep =
            compile_module_scc_closed_loop(&RvsdgModule::single(f.clone()), None, TargetCpu::Zen2)
                .expect("closed loop ro_xor_fold_16");
        assert!(rep.receipts[0].tcb_ok);
        assert!(
            rep.selector_win_counts.values().sum::<usize>() >= 1,
            "expected SIMD win for ro_xor_fold_16, got {:?}",
            rep.selector_win_counts
        );

        let mut rets = Vec::new();
        for trial in 0..2 {
            let a: Vec<u32> = (0..16).map(|_| splitmix64(&mut seed) as u32).collect();
            let b: Vec<u32> = (0..16).map(|_| splitmix64(&mut seed) as u32).collect();
            let mut host_bufs = vec![
                a.iter().map(|&x| i64::from(x)).collect(),
                b.iter().map(|&x| i64::from(x)).collect(),
            ];
            let mut oracle = ZeroStubOracle;
            let eval_ret = f.eval_with_host(&[], &mut host_bufs, &mut oracle).unwrap();
            let spec = ExecSpec {
                buf_inputs: vec![pack_u32s(&a), pack_u32s(&b)],
                ..ExecSpec::default()
            };
            let exe = compile_x86_64_exec(&low, &spec).expect("exec ro_xor_fold_16");
            let stdout = exec::run_live_elf_exec(&format!("sinb_ro_xor16_{trial}"), &exe.elf_bytes);
            let live_ret = i64::from_le_bytes(stdout[..8].try_into().unwrap());
            assert_eq!(live_ret as u32, eval_ret[0] as u32);
            rets.push(live_ret as u32);
        }
        assert_ne!(rets[0], rets[1]);
    }

    // C. Store-Map lockstep zip K=32 (u8)
    {
        let mut f = find_fn(&m, "st_zip_xor_32").clone();
        normalize_counted_loops(&mut f);
        assert!(has_single_cmp_theta(&f));
        let (opt, low) = verify_and_select(&f);
        assert_no_const_unroll(&f, &opt);

        let rep =
            compile_module_scc_closed_loop(&RvsdgModule::single(f.clone()), None, TargetCpu::Zen2)
                .expect("closed loop st_zip_xor_32");
        assert!(rep.receipts[0].tcb_ok);
        assert!(
            rep.selector_win_counts
                .get(&LoopSelectorId::ThetaSimdLoop)
                .copied()
                .unwrap_or(0)
                >= 1,
            "expected ThetaSimdLoop win for st_zip_xor_32, got {:?}",
            rep.selector_win_counts
        );

        let mut outs = Vec::new();
        for trial in 0..2 {
            let dst: Vec<u8> = (0..32).map(|_| splitmix64(&mut seed) as u8).collect();
            let src_v: Vec<u8> = (0..32).map(|_| splitmix64(&mut seed) as u8).collect();
            let mut host_bufs = vec![
                dst.iter().map(|&b| i64::from(b)).collect(),
                src_v.iter().map(|&b| i64::from(b)).collect(),
            ];
            let mut oracle = ZeroStubOracle;
            f.eval_with_host(&[], &mut host_bufs, &mut oracle).unwrap();
            let expected: Vec<u8> = host_bufs[0].iter().map(|&x| x as u8).collect();

            let spec = ExecSpec {
                buf_inputs: vec![dst, src_v],
                primary_out_buf: Some(0),
                ..ExecSpec::default()
            };
            let exe = compile_x86_64_exec(&low, &spec).expect("exec st_zip_xor_32");
            let stdout = exec::run_live_elf_exec(&format!("sinb_st_xor32_{trial}"), &exe.elf_bytes);
            assert_eq!(stdout, expected);
            outs.push(stdout);
        }
        assert_ne!(outs[0], outs[1]);
    }

    // D. Store-Map lockstep zip K=16 (u32)
    {
        let mut f = find_fn(&m, "st_zip_add_16").clone();
        normalize_counted_loops(&mut f);
        assert!(has_single_cmp_theta(&f));
        let (opt, low) = verify_and_select(&f);
        assert_no_const_unroll(&f, &opt);

        let rep =
            compile_module_scc_closed_loop(&RvsdgModule::single(f.clone()), None, TargetCpu::Zen2)
                .expect("closed loop st_zip_add_16");
        assert!(rep.receipts[0].tcb_ok);
        assert!(
            rep.selector_win_counts
                .get(&LoopSelectorId::ThetaSimdLoop)
                .copied()
                .unwrap_or(0)
                >= 1,
            "expected ThetaSimdLoop win for st_zip_add_16, got {:?}",
            rep.selector_win_counts
        );

        let mut outs = Vec::new();
        for trial in 0..2 {
            let dst: Vec<u32> = (0..16).map(|_| splitmix64(&mut seed) as u32).collect();
            let src_v: Vec<u32> = (0..16).map(|_| splitmix64(&mut seed) as u32).collect();
            let mut host_bufs = vec![
                dst.iter().map(|&x| i64::from(x)).collect(),
                src_v.iter().map(|&x| i64::from(x)).collect(),
            ];
            let mut oracle = ZeroStubOracle;
            f.eval_with_host(&[], &mut host_bufs, &mut oracle).unwrap();
            let expected: Vec<u32> = host_bufs[0].iter().map(|&x| x as u32).collect();

            let spec = ExecSpec {
                buf_inputs: vec![pack_u32s(&dst), pack_u32s(&src_v)],
                primary_out_buf: Some(0),
                ..ExecSpec::default()
            };
            let exe = compile_x86_64_exec(&low, &spec).expect("exec st_zip_add_16");
            let stdout = exec::run_live_elf_exec(&format!("sinb_st_add16_{trial}"), &exe.elf_bytes);
            assert_eq!(unpack_u32s(&stdout), expected);
            outs.push(stdout);
        }
        assert_ne!(outs[0], outs[1]);
    }
}

fn build_zip_fold_ir(name: &str, two_iv: bool, trip: i64) -> Function {
    let mut f = Function::new(name);
    let r = f.root_region;
    f.add_buf(BufDecl {
        id: 0,
        name: "a".into(),
        elem_ty: ElemTy::U8,
        access: BufAccess::ReadOnly,
        lanes: 0,
        static_len: Some(trip as usize),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 1,
    });
    f.add_buf(BufDecl {
        id: 1,
        name: "b".into(),
        elem_ty: ElemTy::U8,
        access: BufAccess::ReadOnly,
        lanes: 0,
        static_len: Some(trip as usize),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 2,
    });
    f.return_tys = vec![ElemTy::U8];
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c0_u8 = f.push_node(r, ElemTy::U8, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::U64, Op::ConstInt(1));
    let clim = f.push_node(r, ElemTy::U64, Op::ConstInt(trip));

    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let ta_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let ta_i = f.add_region_arg(body, ElemTy::U64, None);
    let ta_acc = f.add_region_arg(body, ElemTy::U8, None);
    let ta_lim = f.add_region_arg(body, ElemTy::U64, None);
    let ta_c1 = f.add_region_arg(body, ElemTy::U64, None);
    let ta_j = if two_iv {
        Some(f.add_region_arg(body, ElemTy::U64, None))
    } else {
        None
    };

    let la = f.push_node(
        body,
        ElemTy::U8,
        Op::Load {
            mem: ta_mem,
            buf: 0,
            idx: ta_i,
        },
    );
    let lb = f.push_node(
        body,
        ElemTy::U8,
        Op::Load {
            mem: ta_mem,
            buf: 1,
            idx: ta_j.unwrap_or(ta_i),
        },
    );
    let x = f.push_node(body, ElemTy::U8, Op::BitXor(la, lb));
    let next_acc = f.push_node(body, ElemTy::U8, Op::BitOr(ta_acc, x));
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(ta_i, ta_c1));
    let cmp_i = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, ta_lim));

    let (cont, mut t_in, mut t_tys, mut t_res) = if let Some(tj) = ta_j {
        let next_j = f.push_node(body, ElemTy::U64, Op::Add(tj, ta_c1));
        let cmp_j = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_j, ta_lim));
        let both = f.push_node(body, ElemTy::Bool, Op::BitAnd(cmp_i, cmp_j));
        (
            both,
            vec![mem0, c0, c0_u8, clim, c1, c0],
            vec![
                ElemTy::MemToken,
                ElemTy::U64,
                ElemTy::U8,
                ElemTy::U64,
                ElemTy::U64,
                ElemTy::U64,
            ],
            vec![both, ta_mem, next_i, next_acc, ta_lim, ta_c1, next_j],
        )
    } else {
        (
            cmp_i,
            vec![mem0, c0, c0_u8, clim, c1],
            vec![
                ElemTy::MemToken,
                ElemTy::U64,
                ElemTy::U8,
                ElemTy::U64,
                ElemTy::U64,
            ],
            vec![cmp_i, ta_mem, next_i, next_acc, ta_lim, ta_c1],
        )
    };
    let _ = cont;
    f.set_results(body, t_res.split_off(0));
    let th = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: t_in.split_off(0),
            body,
            output_tys: t_tys.split_off(0),
        },
    );
    let out = f.push_node(
        r,
        ElemTy::U8,
        Op::Project {
            owner: th,
            index: 2,
        },
    );
    f.set_results(r, vec![out]);
    f.validate().expect("valid zip fold IR");
    f
}

fn build_class3_non_vec_loop(name: &str, trip: i64, extra_ops: usize) -> Function {
    let mut f = Function::new(name);
    let r = f.root_region;
    f.return_tys = vec![ElemTy::I64];
    let px = f.add_param("x", ElemTy::I64, ValueDomain::top());
    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let clim = f.push_node(r, ElemTy::I64, Op::ConstInt(trip));

    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let ta_i = f.add_region_arg(body, ElemTy::I64, None);
    let ta_acc = f.add_region_arg(body, ElemTy::I64, None);
    let ta_lim = f.add_region_arg(body, ElemTy::I64, None);
    let ta_c1 = f.add_region_arg(body, ElemTy::I64, None);

    let mut cur = f.push_node(body, ElemTy::I64, Op::Add(ta_acc, ta_i));
    for step in 0..extra_ops {
        let k = f.push_node(body, ElemTy::I64, Op::ConstInt((step as i64) + 3));
        cur = f.push_node(body, ElemTy::I64, Op::BitXor(cur, k));
    }
    let next_i = f.push_node(body, ElemTy::I64, Op::Add(ta_i, ta_c1));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_i, ta_lim));
    f.set_results(body, vec![cont, next_i, cur, ta_lim, ta_c1]);

    let th = f.push_node(
        r,
        ElemTy::I64,
        Op::Theta {
            inputs: vec![c0, px, clim, c1],
            body,
            output_tys: vec![ElemTy::I64, ElemTy::I64, ElemTy::I64, ElemTy::I64],
        },
    );
    let out = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: th,
            index: 1,
        },
    );
    f.set_results(r, vec![out]);
    f.validate().expect("valid class3 IR");
    f
}

#[test]
fn law3_weak_commutator_simplify_zip_unroll_simd_and_class3_budget() {
    // 1. [simplify_zip, ConstUnroll] == 0 and [ConstUnroll, VecAlgebra] == 0
    let f_2iv = build_zip_fold_ir("zip_fold_2iv_32", true, 32);
    let f_1iv = build_zip_fold_ir("zip_fold_1iv_32", false, 32);

    let fix_2iv = analyze_function(&f_2iv).expect("analyze 2iv");
    let fix_1iv = analyze_function(&f_1iv).expect("analyze 1iv");
    let u_2iv = unroll_function(&f_2iv, &fix_2iv).expect("unroll 2iv");
    let u_1iv = unroll_function(&f_1iv, &fix_1iv).expect("unroll 1iv");
    assert_eq!(count_thetas(&u_2iv.func), 1);
    assert_eq!(count_thetas(&u_1iv.func), 1);
    assert!(u_2iv.trace.steps.is_empty() && u_1iv.trace.steps.is_empty());

    let rep_2iv_pre =
        compile_module_scc_closed_loop(&RvsdgModule::single(f_2iv.clone()), None, TargetCpu::Zen2)
            .expect("closed loop 2iv pre");
    let rep_1iv_pre =
        compile_module_scc_closed_loop(&RvsdgModule::single(f_1iv.clone()), None, TargetCpu::Zen2)
            .expect("closed loop 1iv pre");
    let rep_1iv_post = compile_module_scc_closed_loop(
        &RvsdgModule::single(u_1iv.func.clone()),
        None,
        TargetCpu::Zen2,
    )
    .expect("closed loop 1iv post");
    assert_eq!(
        rep_2iv_pre.selector_win_counts,
        rep_1iv_pre.selector_win_counts
    );
    assert_eq!(
        rep_1iv_pre.selector_win_counts,
        rep_1iv_post.selector_win_counts
    );
    assert!(
        rep_1iv_post
            .selector_win_counts
            .get(&LoopSelectorId::VecAlgebraAvx2)
            .copied()
            .unwrap_or(0)
            >= 1
    );

    let mut seed = 0xC0AA_17A7_0000_0003u64;
    for _ in 0..4 {
        let a: Vec<i64> = (0..32)
            .map(|_| i64::from(splitmix64(&mut seed) as u8))
            .collect();
        let b: Vec<i64> = (0..32)
            .map(|_| i64::from(splitmix64(&mut seed) as u8))
            .collect();
        let mut oracle = ZeroStubOracle;
        let r2 = f_2iv
            .eval_with_host(&[], &mut [a.clone(), b.clone()], &mut oracle)
            .unwrap();
        let r1 = u_1iv
            .func
            .eval_with_host(&[], &mut [a, b], &mut oracle)
            .unwrap();
        assert_eq!(r2, r1);
    }

    // 2. Class III non-vectorizable loops stay bounded by MAX_CONST_UNROLL_EXPANDED_NODES
    let c3_small = build_class3_non_vec_loop("class3_small_16", 16, 2);
    let c3_small_opt = prove_and_optimize(&c3_small, PROF).expect("opt c3 small");
    assert_eq!(count_thetas(&c3_small_opt.optimized.func), 0);

    let c3_large = build_class3_non_vec_loop("class3_large_32", 32, 20);
    let c3_large_opt = prove_and_optimize(&c3_large, PROF).expect("opt c3 large");
    assert_eq!(
        count_thetas(&c3_large_opt.optimized.func),
        1,
        "oversized Class III loop must stay bounded by MAX_CONST_UNROLL_EXPANDED_NODES"
    );
}
