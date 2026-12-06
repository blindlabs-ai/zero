#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::collections::BTreeMap;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{
    ExecHostStub, ExecSpec, compile_x86_64_exec_with_hosts, compile_x86_64_object, select_function,
    verify_elf64_object,
};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, DangerSignal, ElemTy, Function, HostOracle,
    ObligationKind, Op, RvsdgModule, ValueDomain,
};
use zero::opt::{
    GUARDED_BAILOUT_HOST_TAG, VerificationRegime, analyze_function, prove_and_optimize,
    synthesize_guarded_bailout,
};
use zero::tcb::{check_safety, verify_all};

const HOST_TAG_A: u16 = 0x5101;
const HOST_TAG_B: u16 = 0x5202;
const BAIL_RET: i64 = 0xBA11_0001;

struct MapHostOracle {
    outputs: BTreeMap<u16, i64>,
    calls: BTreeMap<u16, usize>,
}

impl MapHostOracle {
    fn new(pairs: &[(u16, i64)]) -> Self {
        Self {
            outputs: pairs.iter().copied().collect(),
            calls: BTreeMap::new(),
        }
    }

    fn count(&self, tag: u16) -> usize {
        self.calls.get(&tag).copied().unwrap_or(0)
    }
}

impl HostOracle for MapHostOracle {
    fn invoke(&mut self, op_tag: u16, _args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        *self.calls.entry(op_tag).or_insert(0) += 1;
        if op_tag == GUARDED_BAILOUT_HOST_TAG {
            return BAIL_RET;
        }
        self.outputs.get(&op_tag).copied().unwrap_or(0)
    }
}

fn make_const_host_stub(op_tag: u16, ret_val: u64) -> ExecHostStub {
    let mut code = vec![0x48u8, 0xB8]; // movabs rax, imm64
    code.extend_from_slice(&ret_val.to_le_bytes());
    code.push(0xC3); // ret
    ExecHostStub { op_tag, code }
}

fn check_with_tcb(func: &Function) -> Result<usize, DangerSignal> {
    let fix = analyze_function(func)?;
    check_safety(&RvsdgModule::single(func.clone()), &fix.witness)
}

fn verify_compile_guarded(raw: &Function) -> (Function, zero::asm::LoweredFunction) {
    let rep = synthesize_guarded_bailout(raw);
    assert_eq!(
        rep.regime,
        VerificationRegime::GuardedSafeBailout,
        "{} must synthesize GuardedSafeBailout",
        raw.name
    );
    assert!(rep.guard_count >= 1, "{} must emit >= 1 guard", raw.name);
    let guarded = rep.guarded_fn.expect("guarded_fn");
    check_with_tcb(&guarded).unwrap_or_else(|e| panic!("{} guarded TCB failed: {e:?}", raw.name));

    let opt = prove_and_optimize(&guarded, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("{} prove_and_optimize failed: {e:?}", raw.name));
    let low = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .unwrap_or_else(|e| panic!("{} select_function failed: {e:?}", raw.name));
    let obj = compile_x86_64_object(&low)
        .unwrap_or_else(|e| panic!("{} compile_x86_64_object failed: {e:?}", raw.name));
    verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
    verify_all(
        &RvsdgModule::single(guarded.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .unwrap_or_else(|e| panic!("{} verify_all failed: {e:?}", raw.name));

    (guarded, low)
}

fn add_mut_i64_buf(f: &mut Function, name: &str) -> u8 {
    f.add_buf(BufDecl {
        id: 0,
        name: name.to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::I64,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    })
}

fn pack_i64s_le(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn unpack_i64s_le(bytes: &[u8]) -> Vec<i64> {
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn exec_scalar_and_buf(
    tag: &str,
    low: &zero::asm::LoweredFunction,
    scalar_args: &[i64],
    buf_i64s: &[i64],
    stubs: &[ExecHostStub],
    out_buf: Option<usize>,
) -> Vec<i64> {
    let spec = ExecSpec {
        scalar_args: scalar_args.to_vec(),
        buf_inputs: if buf_i64s.is_empty() {
            Vec::new()
        } else {
            vec![pack_i64s_le(buf_i64s)]
        },
        primary_out_buf: out_buf.map(|i| i as u8),
        ..ExecSpec::default()
    };
    let exe = compile_x86_64_exec_with_hosts(low, &spec, stubs)
        .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_exec_with_hosts failed: {e:?}"));
    let stdout = run_live_elf_exec(tag, &exe.elf_bytes);
    unpack_i64s_le(&stdout)
}

fn build_post_host_buffer_bounds_fn() -> Function {
    let mut f = Function::new("post_host_buffer_bounds");
    let buf = add_mut_i64_buf(&mut f, "dst");
    let x = f.add_param("x", ElemTy::I64, ValueDomain::top());
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let h_idx = f.push_node(
        r,
        ElemTy::I64,
        Op::HostEffect {
            mem: mem0,
            op_tag: HOST_TAG_A,
            args: vec![x],
        },
    );
    let mem1 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: mem0,
            op_tag: HOST_TAG_A,
            args: vec![h_idx],
        },
    );
    let len = f.push_node(r, ElemTy::U64, Op::SliceLen(buf));
    let h_u64 = f.push_node(
        r,
        ElemTy::U64,
        Op::Cast {
            val: h_idx,
            to: ElemTy::U64,
            signed: false,
        },
    );
    let cond = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ult, h_u64, len));
    let mem2 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: mem1,
            cond,
            kind: ObligationKind::BufferBounds { buf, k: 0 },
        },
    );
    let bc = f.push_node(r, ElemTy::U64, Op::BoundsCheck { idx: h_u64, len });
    let bc_i = f.push_node(
        r,
        ElemTy::I64,
        Op::Cast {
            val: bc,
            to: ElemTy::I64,
            signed: false,
        },
    );
    let old = f.push_node(
        r,
        ElemTy::I64,
        Op::Load {
            mem: mem2,
            buf,
            idx: bc_i,
        },
    );
    let val = f.push_node(r, ElemTy::I64, Op::BitXor(old, x));
    let _mem3 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Store {
            mem: mem2,
            buf,
            idx: bc_i,
            val,
        },
    );
    let out = f.push_node(r, ElemTy::I64, Op::Add(val, h_idx));
    f.set_results(r, vec![out]);
    f
}

fn build_chained_post_host_explicit_assert_fn() -> Function {
    let mut f = Function::new("chained_post_host_explicit_assert");
    let buf = add_mut_i64_buf(&mut f, "dst");
    let x = f.add_param("x", ElemTy::I64, ValueDomain::top());
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let c64 = f.push_node(r, ElemTy::I64, Op::ConstInt(64));

    // Split 1: ExplicitAssert on h1 before storing dst[0].
    let h1 = f.push_node(
        r,
        ElemTy::I64,
        Op::HostEffect {
            mem: mem0,
            op_tag: HOST_TAG_A,
            args: vec![x],
        },
    );
    let mem1 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: mem0,
            op_tag: HOST_TAG_A,
            args: vec![h1],
        },
    );
    let ge0 = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ge, h1, c0));
    let lt64 = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Lt, h1, c64));
    let cond1 = f.push_node(r, ElemTy::Bool, Op::BitAnd(ge0, lt64));
    let mem2 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: mem1,
            cond: cond1,
            kind: ObligationKind::ExplicitAssert,
        },
    );
    let len = f.push_node(r, ElemTy::I64, Op::SliceLen(buf));
    let c2 = f.push_node(r, ElemTy::I64, Op::ConstInt(2));
    let has2 = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ge, len, c2));
    let mem3 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: mem2,
            cond: has2,
            kind: ObligationKind::BufferBounds { buf, k: 0 },
        },
    );
    let bc0 = f.push_node(r, ElemTy::I64, Op::BoundsCheck { idx: c0, len });
    let mem4 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Store {
            mem: mem3,
            buf,
            idx: bc0,
            val: h1,
        },
    );

    // Split 2: ExplicitAssert on h2 after dst[0] store, guarding dst[1] store.
    let h2 = f.push_node(
        r,
        ElemTy::I64,
        Op::HostEffect {
            mem: mem4,
            op_tag: HOST_TAG_B,
            args: vec![h1],
        },
    );
    let mem5 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: mem4,
            op_tag: HOST_TAG_B,
            args: vec![h2],
        },
    );
    let h2_ge1 = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ge, h2, c1));
    let h2_lt_len = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Lt, h2, len));
    let cond2 = f.push_node(r, ElemTy::Bool, Op::BitAnd(h2_ge1, h2_lt_len));
    let mem6 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: mem5,
            cond: cond2,
            kind: ObligationKind::ExplicitAssert,
        },
    );
    let bc_h2 = f.push_node(r, ElemTy::I64, Op::BoundsCheck { idx: h2, len });
    let v_load = f.push_node(
        r,
        ElemTy::I64,
        Op::Load {
            mem: mem6,
            buf,
            idx: bc_h2,
        },
    );
    let bc1 = f.push_node(r, ElemTy::I64, Op::BoundsCheck { idx: c1, len });
    let mixed = f.push_node(r, ElemTy::I64, Op::Add(v_load, x));
    let _mem7 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Store {
            mem: mem6,
            buf,
            idx: bc1,
            val: mixed,
        },
    );
    f.set_results(r, vec![mixed]);
    f
}

fn build_post_host_const_mul_fn() -> Function {
    let mut f = Function::new("post_host_const_mul_overflow");
    let x = f.add_param("x", ElemTy::U64, ValueDomain::top());
    f.return_tys = vec![ElemTy::U64];
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let h = f.push_node(
        r,
        ElemTy::U64,
        Op::HostEffect {
            mem: mem0,
            op_tag: HOST_TAG_A,
            args: vec![],
        },
    );
    let c7 = f.push_node(r, ElemTy::U64, Op::ConstInt(7));
    let prod = f.push_node_checked(r, ElemTy::U64, Op::Mul(h, c7), true);
    let out = f.push_node(r, ElemTy::U64, Op::BitXor(prod, x));
    f.set_results(r, vec![out]);
    f
}

fn build_post_host_dyn_mul_fn() -> Function {
    let mut f = Function::new("post_host_dyn_mul_overflow");
    let x = f.add_param("x", ElemTy::U64, ValueDomain::top());
    f.return_tys = vec![ElemTy::U64];
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let h1 = f.push_node(
        r,
        ElemTy::U64,
        Op::HostEffect {
            mem: mem0,
            op_tag: HOST_TAG_A,
            args: vec![],
        },
    );
    let mem1 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: mem0,
            op_tag: HOST_TAG_A,
            args: vec![h1],
        },
    );
    let h2 = f.push_node(
        r,
        ElemTy::U64,
        Op::HostEffect {
            mem: mem1,
            op_tag: HOST_TAG_B,
            args: vec![],
        },
    );
    let prod = f.push_node_checked(r, ElemTy::U64, Op::Mul(h1, h2), true);
    let out = f.push_node(r, ElemTy::U64, Op::BitXor(prod, x));
    f.set_results(r, vec![out]);
    f
}

#[test]
fn law1_post_host_buffer_bounds_bailout_and_splitmix_parity() {
    let raw = build_post_host_buffer_bounds_fn();
    assert!(matches!(
        check_with_tcb(&raw),
        Err(DangerSignal::FaultOob { .. })
    ));

    let (guarded, low) = verify_compile_guarded(&raw);
    let mut prng = 0xD1B5_4A32_D192_ED03u64;
    let mut fast_outs = Vec::new();
    let bail_stub = make_const_host_stub(GUARDED_BAILOUT_HOST_TAG, BAIL_RET as u64);

    for i in 0..6 {
        let init_buf: Vec<i64> = (0..6).map(|_| splitmix64(&mut prng) as i64).collect();
        let x = splitmix64(&mut prng) as i64;
        let idx = (splitmix64(&mut prng) % 6) as i64;

        let mut oracle_raw = MapHostOracle::new(&[(HOST_TAG_A, idx)]);
        let mut raw_buf = init_buf.clone();
        let raw_ret = raw
            .eval_with_host(&[x], std::slice::from_mut(&mut raw_buf), &mut oracle_raw)
            .expect("raw fast eval");

        let mut oracle_g = MapHostOracle::new(&[(HOST_TAG_A, idx)]);
        let mut g_buf = init_buf.clone();
        let g_ret = guarded
            .eval_with_host(&[x], std::slice::from_mut(&mut g_buf), &mut oracle_g)
            .expect("guarded fast eval");

        assert_eq!(g_ret, raw_ret, "iter {i}: scalar ret mismatch");
        assert_eq!(g_buf, raw_buf, "iter {i}: buffer mutation mismatch");
        assert_eq!(oracle_g.count(GUARDED_BAILOUT_HOST_TAG), 0);
        fast_outs.push(g_ret[0]);

        let stubs = [
            make_const_host_stub(HOST_TAG_A, idx as u64),
            bail_stub.clone(),
        ];
        let live_ret = exec_scalar_and_buf(
            &format!("law1_fast_ret_{i}"),
            &low,
            &[x],
            &init_buf,
            &stubs,
            None,
        );
        let live_buf = exec_scalar_and_buf(
            &format!("law1_fast_buf_{i}"),
            &low,
            &[x],
            &init_buf,
            &stubs,
            Some(0),
        );
        assert_eq!(live_ret, g_ret, "iter {i}: ET_EXEC scalar mismatch");
        assert_eq!(live_buf, g_buf, "iter {i}: ET_EXEC buf mismatch");
    }
    assert!(
        fast_outs.windows(2).any(|w| w[0] != w[1]),
        "counterfactual fast-path outputs must vary"
    );

    // Bailout counterfactuals: out-of-range positive (6) and negative (-1 as u64 = u64::MAX).
    for (btag, bad_idx) in [("oob_pos", 6i64), ("oob_neg", -1i64)] {
        let init_buf = vec![11i64, 22, 33, 44];
        let mut oracle_b = MapHostOracle::new(&[(HOST_TAG_A, bad_idx)]);
        let mut eval_buf = init_buf.clone();
        let eval_ret = guarded
            .eval_with_host(&[0x55], std::slice::from_mut(&mut eval_buf), &mut oracle_b)
            .expect("bailout eval");
        assert_eq!(eval_ret, vec![BAIL_RET], "{btag}: expected 0xBA11 ret");
        assert_eq!(oracle_b.count(GUARDED_BAILOUT_HOST_TAG), 1);
        assert_eq!(eval_buf, init_buf, "{btag}: bailout must not mutate dst");

        let stubs = [
            make_const_host_stub(HOST_TAG_A, bad_idx as u64),
            bail_stub.clone(),
        ];
        let live_ret = exec_scalar_and_buf(
            &format!("law1_bail_ret_{btag}"),
            &low,
            &[0x55],
            &init_buf,
            &stubs,
            None,
        );
        let live_buf = exec_scalar_and_buf(
            &format!("law1_bail_buf_{btag}"),
            &low,
            &[0x55],
            &init_buf,
            &stubs,
            Some(0),
        );
        assert_eq!(live_ret, vec![BAIL_RET], "{btag}: ET_EXEC bail ret");
        assert_eq!(live_buf, init_buf, "{btag}: ET_EXEC bail buf untouched");
    }
}

#[test]
fn law2_chained_post_host_explicit_assert_and_store_isolation() {
    let raw = build_chained_post_host_explicit_assert_fn();
    assert!(matches!(
        check_with_tcb(&raw),
        Err(DangerSignal::TcbRefinementFailure { .. })
    ));

    let rep = synthesize_guarded_bailout(&raw);
    assert_eq!(rep.regime, VerificationRegime::GuardedSafeBailout);
    assert!(
        rep.guard_count >= 2,
        "chained split must emit >= 2 guards, got {}",
        rep.guard_count
    );
    let (guarded, low) = verify_compile_guarded(&raw);
    let bail_stub = make_const_host_stub(GUARDED_BAILOUT_HOST_TAG, BAIL_RET as u64);

    // 1. Both splits succeed across SplitMix64 inputs.
    let mut prng = 0x9E37_79B9_7F4A_7C15u64;
    for i in 0..4 {
        let init_buf: Vec<i64> = (0..8)
            .map(|_| (splitmix64(&mut prng) & 0xFFFF) as i64)
            .collect();
        let x = (splitmix64(&mut prng) & 0xFFFF) as i64;
        let h1 = ((splitmix64(&mut prng) % 63) + 1) as i64;
        let h2 = ((splitmix64(&mut prng) % 7) + 1) as i64;

        let mut oracle_raw = MapHostOracle::new(&[(HOST_TAG_A, h1), (HOST_TAG_B, h2)]);
        let mut raw_buf = init_buf.clone();
        let raw_ret = raw
            .eval_with_host(&[x], std::slice::from_mut(&mut raw_buf), &mut oracle_raw)
            .expect("raw chained fast");

        let mut oracle_g = MapHostOracle::new(&[(HOST_TAG_A, h1), (HOST_TAG_B, h2)]);
        let mut g_buf = init_buf.clone();
        let g_ret = guarded
            .eval_with_host(&[x], std::slice::from_mut(&mut g_buf), &mut oracle_g)
            .expect("guarded chained fast");
        assert_eq!(g_ret, raw_ret);
        assert_eq!(g_buf, raw_buf);
        assert_eq!(oracle_g.count(GUARDED_BAILOUT_HOST_TAG), 0);

        let stubs = [
            make_const_host_stub(HOST_TAG_A, h1 as u64),
            make_const_host_stub(HOST_TAG_B, h2 as u64),
            bail_stub.clone(),
        ];
        let live_ret = exec_scalar_and_buf(
            &format!("law2_fast_ret_{i}"),
            &low,
            &[x],
            &init_buf,
            &stubs,
            None,
        );
        let live_buf = exec_scalar_and_buf(
            &format!("law2_fast_buf_{i}"),
            &low,
            &[x],
            &init_buf,
            &stubs,
            Some(0),
        );
        assert_eq!(live_ret, g_ret);
        assert_eq!(live_buf, g_buf);
    }

    // 2. Split 1 fails (h1 = 64): dst[0] untouched, HOST_TAG_B never called.
    {
        let init_buf = vec![101i64, 202, 303, 404];
        let mut oracle = MapHostOracle::new(&[(HOST_TAG_A, 64), (HOST_TAG_B, 2)]);
        let mut buf = init_buf.clone();
        let ret = guarded
            .eval_with_host(&[9], std::slice::from_mut(&mut buf), &mut oracle)
            .expect("split1 bail");
        assert_eq!(ret, vec![BAIL_RET]);
        assert_eq!(oracle.count(GUARDED_BAILOUT_HOST_TAG), 1);
        assert_eq!(oracle.count(HOST_TAG_B), 0);
        assert_eq!(buf, init_buf);

        let stubs = [
            make_const_host_stub(HOST_TAG_A, 64),
            make_const_host_stub(HOST_TAG_B, 2),
            bail_stub.clone(),
        ];
        assert_eq!(
            exec_scalar_and_buf("law2_s1_bail_buf", &low, &[9], &init_buf, &stubs, Some(0)),
            init_buf
        );
    }

    // 3. Split 1 passes (h1 = 17), Split 2 fails (h2 = 4 == len): dst[0] == 17, dst[1] untouched!
    {
        let init_buf = vec![101i64, 202, 303, 404];
        let mut oracle = MapHostOracle::new(&[(HOST_TAG_A, 17), (HOST_TAG_B, 4)]);
        let mut buf = init_buf.clone();
        let ret = guarded
            .eval_with_host(&[9], std::slice::from_mut(&mut buf), &mut oracle)
            .expect("split2 bail");
        assert_eq!(ret, vec![BAIL_RET]);
        assert_eq!(oracle.count(GUARDED_BAILOUT_HOST_TAG), 1);
        assert_eq!(buf, vec![17, 202, 303, 404]);

        let stubs = [
            make_const_host_stub(HOST_TAG_A, 17),
            make_const_host_stub(HOST_TAG_B, 4),
            bail_stub,
        ];
        assert_eq!(
            exec_scalar_and_buf("law2_s2_bail_ret", &low, &[9], &init_buf, &stubs, None),
            vec![BAIL_RET]
        );
        assert_eq!(
            exec_scalar_and_buf("law2_s2_bail_buf", &low, &[9], &init_buf, &stubs, Some(0)),
            vec![17, 202, 303, 404]
        );
    }
}

#[test]
fn law3_post_host_checked_mul_guards_and_negative_tcb_knockout() {
    let bail_stub = make_const_host_stub(GUARDED_BAILOUT_HOST_TAG, BAIL_RET as u64);

    // 3a. Const-factor checked Mul(h, 7).
    let raw_const = build_post_host_const_mul_fn();
    assert!(matches!(
        check_with_tcb(&raw_const),
        Err(DangerSignal::FaultOverflow { .. })
    ));
    let (g_const, low_const) = verify_compile_guarded(&raw_const);
    let max_safe = u64::MAX / 7;
    for (tag, h_val, should_bail) in [
        ("const_zero", 0u64, false),
        ("const_max_safe", max_safe, false),
        ("const_oob", max_safe + 1, true),
    ] {
        let mut oracle = MapHostOracle::new(&[(HOST_TAG_A, h_val as i64)]);
        let eval_ret = g_const
            .eval_with_host(&[0x1234], &mut [], &mut oracle)
            .expect("const mul eval");
        assert_eq!(
            oracle.count(GUARDED_BAILOUT_HOST_TAG) == 1,
            should_bail,
            "{tag}: bail count"
        );
        if !should_bail {
            let expected = (h_val * 7) ^ 0x1234;
            assert_eq!(eval_ret, vec![expected as i64], "{tag}: scalar value");
        } else {
            assert_eq!(eval_ret, vec![BAIL_RET], "{tag}: bail ret");
        }
        let stubs = [make_const_host_stub(HOST_TAG_A, h_val), bail_stub.clone()];
        let live = exec_scalar_and_buf(tag, &low_const, &[0x1234], &[], &stubs, None);
        assert_eq!(live, eval_ret, "{tag}: ET_EXEC mismatch");
    }

    // 3b. Dynamic checked Mul(h1, h2).
    let raw_dyn = build_post_host_dyn_mul_fn();
    assert!(matches!(
        check_with_tcb(&raw_dyn),
        Err(DangerSignal::FaultOverflow { .. })
    ));
    let (g_dyn, low_dyn) = verify_compile_guarded(&raw_dyn);
    let sqrt_max = u64::from(u32::MAX);
    for (tag, h1, h2, should_bail) in [
        ("dyn_a_zero", 0u64, u64::MAX, false),
        ("dyn_b_zero", u64::MAX, 0u64, false),
        ("dyn_box_ok", sqrt_max, sqrt_max, false),
        ("dyn_oob", sqrt_max + 1, sqrt_max + 1, true),
    ] {
        let mut oracle = MapHostOracle::new(&[(HOST_TAG_A, h1 as i64), (HOST_TAG_B, h2 as i64)]);
        let eval_ret = g_dyn
            .eval_with_host(&[0x99], &mut [], &mut oracle)
            .expect("dyn mul eval");
        assert_eq!(
            oracle.count(GUARDED_BAILOUT_HOST_TAG) == 1,
            should_bail,
            "{tag}: bail count"
        );
        if !should_bail {
            assert_eq!(eval_ret, vec![(h1.wrapping_mul(h2) ^ 0x99) as i64]);
        } else {
            assert_eq!(eval_ret, vec![BAIL_RET]);
        }
        let stubs = [
            make_const_host_stub(HOST_TAG_A, h1),
            make_const_host_stub(HOST_TAG_B, h2),
            bail_stub.clone(),
        ];
        let live = exec_scalar_and_buf(tag, &low_dyn, &[0x99], &[], &stubs, None);
        assert_eq!(live, eval_ret, "{tag}: ET_EXEC mismatch");
    }

    // 3c. Negative TCB knockout: weakening the local Gamma guard predicate MUST fail TCB!
    let mut weakened = g_const.clone();
    let true_node = weakened.push_node(weakened.root_region, ElemTy::Bool, Op::ConstInt(1));
    let mut patched = false;
    for node in &mut weakened.nodes {
        if let Op::Gamma { pred, .. } = &mut node.op {
            *pred = true_node;
            patched = true;
            break;
        }
    }
    assert!(patched, "guarded_fn must contain a local Gamma");
    assert!(
        check_with_tcb(&weakened).is_err(),
        "weakened local bailout Gamma predicate must be rejected by TCB"
    );

    let mut loosened_bound = g_const;
    let mut loosened = false;
    for node in &mut loosened_bound.nodes {
        if let Op::ConstInt(v) = &mut node.op
            && *v as u64 == max_safe
        {
            *v = (max_safe + 1) as i64;
            loosened = true;
            break;
        }
    }
    assert!(loosened, "const mul guard bound must exist");
    assert!(
        check_with_tcb(&loosened_bound).is_err(),
        "off-by-one mul guard bound must be rejected by TCB"
    );
}
