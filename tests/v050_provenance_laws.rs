#![forbid(unsafe_code)]

#[path = "common/rng.rs"]
mod rng;

use rng::splitmix64;
use zero::fe::parse_rust_kernel;
use zero::ir::lattice::CmpKind;
use zero::ir::rvsdg::{
    BufAccess, BufDecl, ElemTy, Function, HostOracle, Op, RegionKind, ZeroStubOracle,
};
use zero::ir::{DangerSignal, ValueDomain};

fn make_buf_fn(name: &str, ret_ty: ElemTy, elem_ty: ElemTy) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![ret_ty];
    f.add_buf(BufDecl {
        id: 0,
        name: "xs".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty,
        lanes: 0,
        static_len: None,
        domain: elem_ty.natural_domain(),
        pre_init: true,
        alias_group: 1,
    });
    let _ = f.add_param("xs", ElemTy::Ptr, ValueDomain::top());
    if let Some(last) = f.params.last_mut() {
        last.buf = Some(0);
    }
    f
}

struct RecordingBufHostOracle {
    seen_calls: usize,
    seen_arg_count: usize,
}

impl HostOracle for RecordingBufHostOracle {
    fn invoke(&mut self, _op_tag: u16, args: &[i64], bufs: &mut [Vec<u8>]) -> i64 {
        self.seen_calls += 1;
        self.seen_arg_count = args.len();
        let sum: i64 = bufs
            .first()
            .map_or(0, |b| b.iter().fold(0i64, |acc, &x| acc + i64::from(x)));
        sum + args.get(1).copied().unwrap_or(0)
    }
}

fn assert_traps_with(res: Result<Vec<i64>, DangerSignal>, expected_detail: &str) {
    match res {
        Err(DangerSignal::TcbRefinementFailure { detail, .. }) => {
            assert_eq!(detail, expected_detail);
        }
        other => panic!("expected TcbRefinementFailure({expected_detail}), got {other:?}"),
    }
}

#[test]
fn law1_buf_ptr_cast_to_i64_traps_in_eval() {
    for target_ty in [
        ElemTy::I64,
        ElemTy::U64,
        ElemTy::U32,
        ElemTy::F32,
        ElemTy::Bool,
    ] {
        let mut cast_fn = make_buf_fn("ptr_cast", target_ty, ElemTy::I64);
        let r = cast_fn.root_region;
        let bp = cast_fn.push_node(r, ElemTy::Ptr, Op::BufPtr(0));
        let casted = cast_fn.push_node(
            r,
            target_ty,
            Op::Cast {
                val: bp,
                to: target_ty,
                signed: target_ty.is_signed(),
            },
        );
        cast_fn.set_results(r, vec![casted]);
        let mut oracle = ZeroStubOracle;
        let mut bufs = vec![vec![777_i64, 888_i64]];
        let res = cast_fn.eval_with_host(&[], &mut bufs, &mut oracle);
        assert_traps_with(res, "eval_ptr_to_int_cast");
    }

    let mut load_fn = make_buf_fn("clean_load", ElemTy::I64, ElemTy::I64);
    let r = load_fn.root_region;
    let mem = load_fn.push_node(r, ElemTy::MemToken, Op::MemInit);
    let idx = load_fn.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let loaded = load_fn.push_node(r, ElemTy::I64, Op::Load { mem, buf: 0, idx });
    load_fn.set_results(r, vec![loaded]);
    let mut oracle = ZeroStubOracle;
    let mut bufs = vec![vec![777_i64, 888_i64]];
    let ok_res = load_fn.eval_with_host(&[], &mut bufs, &mut oracle);
    assert_eq!(ok_res, Ok(vec![777_i64]));
    assert_ne!(ok_res.as_ref().ok().map(|v| v[0]), Some(0));
}

#[test]
fn law2_buf_ptr_root_return_traps_in_eval() {
    let mut ret_ptr_fn = make_buf_fn("ret_ptr", ElemTy::Ptr, ElemTy::I64);
    let r = ret_ptr_fn.root_region;
    let bp = ret_ptr_fn.push_node(r, ElemTy::Ptr, Op::BufPtr(0));
    ret_ptr_fn.set_results(r, vec![bp]);
    let mut oracle = ZeroStubOracle;
    let mut bufs = vec![vec![10, 20, 30, 40]];
    assert_traps_with(
        ret_ptr_fn.eval_with_host(&[], &mut bufs, &mut oracle),
        "eval_ptr_value_escape",
    );

    // Provenance through Gamma branch must also still trap on root return.
    let mut gamma_ptr_fn = make_buf_fn("gamma_ret_ptr", ElemTy::Ptr, ElemTy::I64);
    let gr = gamma_ptr_fn.root_region;
    let gbp = gamma_ptr_fn.push_node(gr, ElemTy::Ptr, Op::BufPtr(0));
    let pred = gamma_ptr_fn.push_node(gr, ElemTy::Bool, Op::ConstInt(1));
    let b0 = gamma_ptr_fn.new_region(
        gr,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let b1 = gamma_ptr_fn.new_region(
        gr,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let b0_arg = gamma_ptr_fn.add_region_arg(b0, ElemTy::Ptr, None);
    let b1_arg = gamma_ptr_fn.add_region_arg(b1, ElemTy::Ptr, None);
    gamma_ptr_fn.set_results(b0, vec![b0_arg]);
    gamma_ptr_fn.set_results(b1, vec![b1_arg]);
    let gamma = gamma_ptr_fn.push_node(
        gr,
        ElemTy::Ptr,
        Op::Gamma {
            pred,
            inputs: vec![gbp],
            branches: vec![b0, b1],
            output_tys: vec![ElemTy::Ptr],
        },
    );
    let proj = gamma_ptr_fn.push_node(
        gr,
        ElemTy::Ptr,
        Op::Project {
            owner: gamma,
            index: 0,
        },
    );
    gamma_ptr_fn.set_results(gr, vec![proj]);
    assert_traps_with(
        gamma_ptr_fn.eval_with_host(&[], &mut bufs, &mut oracle),
        "eval_ptr_value_escape",
    );

    // Counterfactual: returning Op::SliceLen(0) returns exact element count cleanly.
    let mut len_fn = make_buf_fn("ret_len", ElemTy::U64, ElemTy::I64);
    let lr = len_fn.root_region;
    let slen = len_fn.push_node(lr, ElemTy::U64, Op::SliceLen(0));
    len_fn.set_results(lr, vec![slen]);
    let len_res = len_fn.eval_with_host(&[], &mut bufs, &mut oracle);
    assert_eq!(len_res, Ok(vec![4]));
    assert_ne!(len_res.as_ref().ok().map(|v| v[0]), Some(0));
}

#[test]
fn law3_buf_ptr_alu_escape_traps_in_eval() {
    let build_alu_escape = |op_kind: u8| {
        let mut f = make_buf_fn("alu_escape", ElemTy::I64, ElemTy::I64);
        let r = f.root_region;
        let bp = f.push_node(r, ElemTy::Ptr, Op::BufPtr(0));
        let c1 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));
        let out = match op_kind {
            0 => f.push_node(r, ElemTy::I64, Op::Add(bp, c1)),
            1 => f.push_node(r, ElemTy::I64, Op::BitXor(bp, c1)),
            2 => f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Eq, bp, c1)),
            3 => f.push_node(
                r,
                ElemTy::I64,
                Op::Select {
                    cond: c1,
                    t_val: bp,
                    f_val: c1,
                },
            ),
            _ => {
                let mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
                let idx = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
                f.push_node(
                    r,
                    ElemTy::MemToken,
                    Op::Store {
                        mem,
                        buf: 0,
                        idx,
                        val: bp,
                    },
                )
            }
        };
        f.set_results(r, vec![out]);
        f
    };

    let mut stub = ZeroStubOracle;
    for kind in 0..5 {
        let f = build_alu_escape(kind);
        let mut bufs = vec![vec![41_i64, 99_i64]];
        assert_traps_with(
            f.eval_with_host(&[], &mut bufs, &mut stub),
            "eval_ptr_value_escape",
        );
    }

    // Counterfactual: Op::Add(Op::Load(0, 0), 1) yields exact element + 1.
    let mut ok_fn = make_buf_fn("clean_add", ElemTy::I64, ElemTy::I64);
    let r = ok_fn.root_region;
    let mem = ok_fn.push_node(r, ElemTy::MemToken, Op::MemInit);
    let idx = ok_fn.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let ld = ok_fn.push_node(r, ElemTy::I64, Op::Load { mem, buf: 0, idx });
    let c1 = ok_fn.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let sum = ok_fn.push_node(r, ElemTy::I64, Op::Add(ld, c1));
    ok_fn.set_results(r, vec![sum]);
    let mut bufs = vec![vec![41_i64, 99_i64]];
    let ok_res = ok_fn.eval_with_host(&[], &mut bufs, &mut stub);
    assert_eq!(ok_res, Ok(vec![42]));
    assert_ne!(ok_res.as_ref().ok().map(|v| v[0]), Some(1));

    // Legitimate Op::HostEffect passing Op::BufPtr(0) preserves 100% compatibility.
    let mut host_fn = make_buf_fn("host_ptr_arg", ElemTy::I64, ElemTy::U8);
    let hr = host_fn.root_region;
    let hmem = host_fn.push_node(hr, ElemTy::MemToken, Op::MemInit);
    let hbp = host_fn.push_node(hr, ElemTy::Ptr, Op::BufPtr(0));
    let harg = host_fn.push_node(hr, ElemTy::I64, Op::ConstInt(17));
    let heff = host_fn.push_node(
        hr,
        ElemTy::I64,
        Op::HostEffect {
            mem: hmem,
            op_tag: 7,
            args: vec![hbp, harg],
        },
    );
    host_fn.set_results(hr, vec![heff]);
    let mut host = RecordingBufHostOracle {
        seen_calls: 0,
        seen_arg_count: 0,
    };
    let mut byte_bufs = vec![vec![5_i64, 6_i64, 9_i64]];
    let hres = host_fn.eval_with_host(&[], &mut byte_bufs, &mut host);
    assert_eq!(hres, Ok(vec![37]));
    assert_eq!((host.seen_calls, host.seen_arg_count), (1, 2));
}

#[test]
fn law4_splitmix64_clean_load_store_parity_preserved() {
    let f = parse_rust_kernel(
        "pub fn acc_xor_slice(xs: &mut [u64], salt: u64) -> u64 {
            let mut acc: u64 = salt;
            let mut i: usize = 0;
            while i < xs.len() {
                let v = xs[i] ^ salt;
                xs[i] = v.wrapping_add(i as u64);
                acc = acc.wrapping_add(xs[i]);
                i += 1;
            }
            acc
        }",
    )
    .expect("parse acc_xor_slice");

    let mut seed = 0x5EED_CAFE_B055_0501_u64;
    let mut oracle = ZeroStubOracle;
    for case_idx in 0..64 {
        let len = (splitmix64(&mut seed) as usize % 17) + 1;
        let salt = splitmix64(&mut seed);
        let mut init_xs = Vec::with_capacity(len);
        for _ in 0..len {
            init_xs.push(splitmix64(&mut seed) as i64);
        }

        let mut expected_xs = init_xs.clone();
        let mut expected_acc = salt;
        for (i, slot) in expected_xs.iter_mut().enumerate() {
            let v = (*slot as u64) ^ salt;
            let written = v.wrapping_add(i as u64);
            *slot = written as i64;
            expected_acc = expected_acc.wrapping_add(written);
        }

        let mut bufs = vec![init_xs];
        let out = f
            .eval_with_host(&[salt as i64], &mut bufs, &mut oracle)
            .expect("clean load/store eval");
        assert_eq!(
            out,
            vec![expected_acc as i64],
            "case {case_idx} acc mismatch"
        );
        assert_eq!(bufs[0], expected_xs, "case {case_idx} buffer mismatch");
    }
}
