#![forbid(unsafe_code)]

//! EXT-1A MIR Subslice & Fixed-Array Length Propagation + `guarded_bailout` `in_theta` laws:
//! - Law 1: `&src[..len]` / `&mut dst[..len]` 2-input `zip` & indexed XOR (`raptorq::add_assign_binary` shape).
//! - Law 2: Non-zero offset `&mut a[lo..hi]` (`lo != 0` with counterfactual `assert_ne!` vs `lo == 0`).
//! - Law 3: Out-of-bounds subslice `hi > backing.len()` / `lo > hi` MUST bailout/trap, and unprovable
//!   `Theta` loops MUST still fail closed (`UnprovenOpaque`).
//! - Law 4: Compile-time fixed arrays `[u64; 8]` / `[u8; 64]` with `Unsize` coercion (`static_len = Some(N)`).

#[path = "common/exec.rs"]
mod exec;

use zero::asm::{
    ExecHostStub, ExecSpec, TargetCpu, compile_x86_64_exec, compile_x86_64_exec_with_hosts,
    compile_x86_64_object, select_function,
};
use zero::cli::compile_module_scc_closed_loop;
use zero::fe::{
    compile_crate_via_rustc_mir, compile_source_via_rustc_mir, normalize_counted_loops,
};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, DangerSignal, ElemTy, Function, HostOracle, LoopSelectorId,
    Op, RegionKind, RvsdgModule, ValueDomain, ZeroStubOracle,
};
use zero::monoid::{AlgebraFoldOp, CanonVecAlgebraKind, classify_vec_algebra_raw};
use zero::opt::{
    GUARDED_BAILOUT_HOST_TAG, VerificationRegime, analyze_function, prove_and_optimize,
    synthesize_guarded_bailout,
};
use zero::tcb::verify_all;

#[derive(Default)]
struct BailTracker {
    bail_calls: usize,
}

impl HostOracle for BailTracker {
    fn invoke(&mut self, op_tag: u16, _args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        if op_tag == GUARDED_BAILOUT_HOST_TAG {
            self.bail_calls += 1;
            return 0xBA11_0001;
        }
        0
    }
}

fn find_fn<'a>(m: &'a RvsdgModule, name: &str) -> &'a Function {
    m.functions
        .iter()
        .find(|f| f.name == name || f.name.ends_with(&format!("::{name}")))
        .unwrap_or_else(|| panic!("missing function {name}"))
}

fn verify_and_compile(func: &Function) -> (Function, zero::asm::LoweredFunction) {
    let opt = prove_and_optimize(func, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("prove_and_optimize failed on {}: {e:?}", func.name));
    let low = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .unwrap_or_else(|e| panic!("select_function failed on {}: {e:?}", func.name));
    let comp = compile_x86_64_object(&low)
        .unwrap_or_else(|e| panic!("compile_x86_64_object failed on {}: {e:?}", func.name));
    verify_all(
        &RvsdgModule::single(func.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &comp.witness,
    )
    .unwrap_or_else(|e| panic!("tcb::verify_all failed on {}: {e:?}", func.name));
    (opt.optimized.func, low)
}

fn pack_u64s_le(vals: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn unpack_u64s_le(bytes: &[u8]) -> Vec<u64> {
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn assert_live_exec_u64_parity(
    tag: &str,
    eval_fn: &Function,
    low: &zero::asm::LoweredFunction,
    scalar_args: &[i64],
    buf_u64s: &[Vec<u64>],
    primary_out_buf: Option<usize>,
) -> (Vec<i64>, Vec<Vec<u64>>) {
    let mut host_bufs: Vec<Vec<i64>> = buf_u64s
        .iter()
        .map(|b| b.iter().map(|&x| x as i64).collect())
        .collect();
    while host_bufs.len() < eval_fn.bufs.len() {
        let len = eval_fn.bufs[host_bufs.len()].static_len.unwrap_or(0);
        host_bufs.push(vec![0i64; len]);
    }
    let mut oracle = ZeroStubOracle;
    let eval_ret = eval_fn
        .eval_with_host(scalar_args, &mut host_bufs, &mut oracle)
        .unwrap_or_else(|e| panic!("{tag}: eval_with_host failed: {e:?}"));
    let eval_bufs: Vec<Vec<u64>> = host_bufs
        .iter()
        .map(|b| b.iter().map(|&x| x as u64).collect())
        .collect();

    let spec = ExecSpec {
        scalar_args: scalar_args.to_vec(),
        buf_inputs: buf_u64s.iter().map(|b| pack_u64s_le(b)).collect(),
        primary_out_buf: primary_out_buf.map(|i| i as u8),
        ..ExecSpec::default()
    };
    let exe = compile_x86_64_exec(low, &spec)
        .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_exec failed: {e:?}"));
    let live_stdout = exec::run_live_elf_exec(tag, &exe.elf_bytes);
    if let Some(out_idx) = primary_out_buf {
        let live_u64s = unpack_u64s_le(&live_stdout);
        assert_eq!(live_u64s, eval_bufs[out_idx], "{tag}: ET_EXEC buf != eval");
    } else {
        assert_eq!(live_stdout.len(), 8, "{tag}: expected 8-byte scalar stdout");
        let live_ret = i64::from_le_bytes(live_stdout[..8].try_into().unwrap());
        assert_eq!(vec![live_ret], eval_ret, "{tag}: ET_EXEC ret != eval");
    }
    (eval_ret, eval_bufs)
}

#[test]
fn law1_mir_subslice_zip_and_indexed_xor_raptorq_parity() {
    let src = r#"
pub fn add_assign_binary(dest: &mut [u64], src: &[u64]) {
    let len = dest.len();
    for (d, s) in dest.iter_mut().zip(src[..len].iter()) {
        *d ^= *s;
    }
}

pub fn subslice_idx_xor(dest: &mut [u64], src: &[u64]) {
    let len = dest.len();
    let d = &mut dest[..len];
    let s = &src[..len];
    for i in 0..d.len() {
        d[i] ^= s[i];
    }
}
"#;
    let m = compile_source_via_rustc_mir("v040_law1_subslice", src).expect("compile mir");

    for fname in ["add_assign_binary", "subslice_idx_xor"] {
        let mut raw = find_fn(&m, fname).clone();
        normalize_counted_loops(&mut raw);
        let rep = synthesize_guarded_bailout(&raw);
        assert_eq!(
            rep.regime,
            VerificationRegime::GuardedSafeBailout,
            "{fname} should synthesize GuardedSafeBailout"
        );
        let guarded = rep.guarded_fn.expect("guarded fn");
        let (_, low) = verify_and_compile(&guarded);

        let dst_init = vec![0x1122_3344_5566_7788u64, 0xA5A5_0102_0304_0506, 7, 99];
        let src_zero = vec![0u64, 0, 0, 0, 123];
        let src_nonzero = vec![0xFFFF_0000_FFFF_0000u64, 0x0101_0202_0304_0506, 42, 11, 999];

        let (_, out_zero) = assert_live_exec_u64_parity(
            &format!("{fname}_zero"),
            &guarded,
            &low,
            &[],
            &[dst_init.clone(), src_zero],
            Some(0),
        );
        let (_, out_nonzero) = assert_live_exec_u64_parity(
            &format!("{fname}_nonzero"),
            &guarded,
            &low,
            &[],
            &[dst_init.clone(), src_nonzero.clone()],
            Some(0),
        );
        assert_eq!(out_zero[0], dst_init);
        let expected: Vec<u64> = dst_init
            .iter()
            .zip(&src_nonzero[..dst_init.len()])
            .map(|(a, b)| a ^ b)
            .collect();
        assert_eq!(out_nonzero[0], expected);
        assert_ne!(out_zero[0], out_nonzero[0]);
    }
}

#[test]
fn law2_mir_nonzero_offset_subslice_iter_and_index_parity() {
    let src = r#"
pub fn subslice_mut_off(a: &mut [u64], lo: usize, hi: usize) -> u64 {
    let s = &mut a[lo..hi];
    for x in s.iter_mut() {
        *x ^= 0x55AA;
    }
    s.len() as u64
}

pub fn subslice_idx_off(a: &mut [u64], lo: usize, hi: usize) -> u64 {
    let s = &mut a[lo..hi];
    for i in 0..s.len() {
        s[i] = s[i].wrapping_add(10);
    }
    let mut acc = 0u64;
    for i in 0..s.len() {
        acc = acc.wrapping_add(s[i]);
    }
    acc
}
"#;
    let m = compile_source_via_rustc_mir("v040_law2_nonzero_off", src).expect("compile mir");

    // 1. Iterator over &mut a[lo..hi]
    {
        let mut raw = find_fn(&m, "subslice_mut_off").clone();
        normalize_counted_loops(&mut raw);
        let rep = synthesize_guarded_bailout(&raw);
        assert_eq!(rep.regime, VerificationRegime::GuardedSafeBailout);
        let guarded = rep.guarded_fn.expect("guarded subslice_mut_off");
        let (_, low) = verify_and_compile(&guarded);

        let init = vec![10u64, 20, 30, 40, 50, 60];
        let (ret_lo0, _) = assert_live_exec_u64_parity(
            "subslice_mut_off_lo0",
            &guarded,
            &low,
            &[0, 4],
            &[init.clone()],
            None,
        );
        let (ret_lo2, _) = assert_live_exec_u64_parity(
            "subslice_mut_off_lo2",
            &guarded,
            &low,
            &[2, 5],
            &[init.clone()],
            None,
        );
        assert_eq!(ret_lo0, vec![4]);
        assert_eq!(ret_lo2, vec![3]);
        assert_ne!(ret_lo0, ret_lo2);

        let (_, bufs_lo0) = assert_live_exec_u64_parity(
            "subslice_mut_off_buf_lo0",
            &guarded,
            &low,
            &[0, 4],
            &[init.clone()],
            Some(0),
        );
        let (_, bufs_lo2) = assert_live_exec_u64_parity(
            "subslice_mut_off_buf_lo2",
            &guarded,
            &low,
            &[2, 5],
            &[init.clone()],
            Some(0),
        );
        assert_eq!(
            bufs_lo2[0],
            vec![10, 20, 30 ^ 0x55AA, 40 ^ 0x55AA, 50 ^ 0x55AA, 60]
        );
        assert_ne!(bufs_lo0[0], bufs_lo2[0]);
    }

    // 2. Indexed read+write over &mut a[lo..hi]
    {
        let mut raw = find_fn(&m, "subslice_idx_off").clone();
        normalize_counted_loops(&mut raw);
        let rep = synthesize_guarded_bailout(&raw);
        assert_eq!(rep.regime, VerificationRegime::GuardedSafeBailout);
        let guarded = rep.guarded_fn.expect("guarded subslice_idx_off");
        let (_, low) = verify_and_compile(&guarded);

        let init = vec![1u64, 2, 3, 4, 5, 6];
        let (ret_lo2, bufs_lo2) = assert_live_exec_u64_parity(
            "subslice_idx_off_lo2",
            &guarded,
            &low,
            &[2, 5],
            &[init.clone()],
            None,
        );
        assert_eq!(ret_lo2, vec![(3 + 10) + (4 + 10) + (5 + 10)]);
        assert_eq!(bufs_lo2[0], vec![1, 2, 13, 14, 15, 6]);
        let (ret_lo0, _) = assert_live_exec_u64_parity(
            "subslice_idx_off_lo0",
            &guarded,
            &low,
            &[0, 3],
            &[init],
            None,
        );
        assert_ne!(ret_lo0, ret_lo2);
    }
}

#[test]
fn law3_oob_subslice_bails_out_and_unprovable_theta_fails_closed() {
    let src = r#"
pub fn add_assign_binary(dest: &mut [u64], src: &[u64]) {
    let len = dest.len();
    for (d, s) in dest.iter_mut().zip(src[..len].iter()) {
        *d ^= *s;
    }
}

pub fn subslice_mut_off(a: &mut [u64], lo: usize, hi: usize) -> u64 {
    let s = &mut a[lo..hi];
    for x in s.iter_mut() {
        *x ^= 0x55AA;
    }
    s.len() as u64
}
"#;
    let m = compile_source_via_rustc_mir("v040_law3_oob", src).expect("compile mir");

    // 1. Raw unguarded add_assign_binary MUST fail unconditional check_safety
    let mut raw_add = find_fn(&m, "add_assign_binary").clone();
    normalize_counted_loops(&mut raw_add);
    assert!(analyze_function(&raw_add).is_err());

    let guarded_add = synthesize_guarded_bailout(&raw_add)
        .guarded_fn
        .expect("guarded add_assign_binary");
    let dst_oob = vec![10i64, 20, 30, 40];
    let src_short = vec![1i64, 2]; // src.len() == 2 < dst.len() == 4
    let mut bufs = vec![dst_oob.clone(), src_short];
    let mut tracker = BailTracker::default();
    guarded_add
        .eval_with_host(&[], &mut bufs, &mut tracker)
        .expect("guarded bailout executes deterministically");
    assert_eq!(tracker.bail_calls, 1, "hi > src.len() MUST bailout");
    assert_eq!(bufs[0], dst_oob, "bailout must leave dest untouched");

    // 2. Inverted range lo > hi and OOB hi > backing.len() MUST bailout
    let mut raw_off = find_fn(&m, "subslice_mut_off").clone();
    normalize_counted_loops(&mut raw_off);
    let guarded_off = synthesize_guarded_bailout(&raw_off)
        .guarded_fn
        .expect("guarded subslice_mut_off");
    let a_init = vec![1i64, 2, 3, 4];
    for (lo, hi) in [(3i64, 1i64), (1i64, 5i64)] {
        let mut t = BailTracker::default();
        let mut b = vec![a_init.clone()];
        guarded_off
            .eval_with_host(&[lo, hi], &mut b, &mut t)
            .expect("bailout host path");
        assert_eq!(t.bail_calls, 1, "({lo}, {hi}) MUST bailout");
        assert_eq!(b[0], a_init, "({lo}, {hi}) must leave buffer untouched");
    }

    // 3. Counterfactual soundness check for collect.rs in_theta:
    // An unprovable Theta loop (e.g. reading buf[idx] where idx is unbounded loop-carried arg)
    // MUST still fail closed (UnprovenOpaque), never falsely promoted to GuardedSafeBailout.
    let mut unprovable = Function::new("unprovable_theta_oob");
    let buf = unprovable.add_buf(BufDecl {
        id: 0,
        name: "xs".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::I64,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let start = unprovable.add_param("start", ElemTy::U64, ValueDomain::top());
    unprovable.return_tys = vec![ElemTy::I64];
    let r = unprovable.root_region;
    let mem0 = unprovable.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len0 = unprovable.push_node(r, ElemTy::U64, Op::SliceLen(buf));
    let guard_start = unprovable.push_node(
        r,
        ElemTy::Bool,
        Op::Cmp(zero::ir::CmpKind::Ult, start, len0),
    );
    let mem1 = unprovable.push_node(
        r,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: mem0,
            cond: guard_start,
            kind: zero::ir::ObligationKind::BufferBounds { buf, k: 0 },
        },
    );
    let theta_body = unprovable.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let tm = unprovable.add_region_arg(theta_body, ElemTy::MemToken, None);
    let ti = unprovable.add_region_arg(theta_body, ElemTy::U64, None);
    let tacc = unprovable.add_region_arg(theta_body, ElemTy::I64, None);
    // Unbounded Load at `ti` with NO loop bound `ti < SliceLen(buf)`!
    let lv = unprovable.push_node(
        theta_body,
        ElemTy::I64,
        Op::Load {
            mem: tm,
            buf,
            idx: ti,
        },
    );
    let nacc = unprovable.push_node(theta_body, ElemTy::I64, Op::Add(tacc, lv));
    let one = unprovable.push_node(theta_body, ElemTy::U64, Op::ConstInt(1));
    let ni = unprovable.push_node(theta_body, ElemTy::U64, Op::Add(ti, one));
    let c4 = unprovable.push_node(theta_body, ElemTy::U64, Op::ConstInt(4));
    let cont = unprovable.push_node(
        theta_body,
        ElemTy::Bool,
        Op::Cmp(zero::ir::CmpKind::Ult, ni, c4),
    );
    unprovable.set_results(theta_body, vec![cont, tm, ni, nacc]);
    let z0 = unprovable.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let th = unprovable.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![mem1, start, z0],
            body: theta_body,
            output_tys: vec![ElemTy::MemToken, ElemTy::U64, ElemTy::I64],
        },
    );
    let out = unprovable.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: th,
            index: 2,
        },
    );
    unprovable.set_results(r, vec![out]);
    unprovable.validate().expect("valid unprovable IR");
    assert!(matches!(
        analyze_function(&unprovable),
        Err(DangerSignal::FaultOob { .. })
    ));
    let rep_u = synthesize_guarded_bailout(&unprovable);
    assert_eq!(rep_u.regime, VerificationRegime::UnprovenOpaque);
    assert!(rep_u.guarded_fn.is_none());
}

#[test]
fn law4_fixed_array_static_len_unsize_and_live_exec_parity() {
    let src = r#"
pub fn arr_xor_8(dst: &mut [u64; 8], src: &[u64; 8]) -> u64 {
    let ds: &mut [u64] = dst;
    let ss: &[u64] = src;
    for (d, s) in ds.iter_mut().zip(ss.iter()) {
        *d ^= *s;
    }
    let mut acc = 0u64;
    for i in 0..ds.len() {
        acc = acc.wrapping_add(ds[i]);
    }
    acc
}

pub fn local_arr_sum(bias: u8) -> u64 {
    let mut buf = [0u8; 64];
    let s: &mut [u8] = &mut buf;
    for i in 0..s.len() {
        s[i] = (i as u8).wrapping_add(bias);
    }
    let mut acc = 0u64;
    for b in s.iter() {
        acc = acc.wrapping_add(u64::from(*b));
    }
    acc
}
"#;
    let m = compile_source_via_rustc_mir("v040_law4_fixed_arr", src).expect("compile mir");

    // 1. &[u64; 8] / &mut [u64; 8] with Unsize coercion
    {
        let mut f = find_fn(&m, "arr_xor_8").clone();
        normalize_counted_loops(&mut f);
        assert_eq!(f.bufs[0].static_len, Some(8));
        assert_eq!(f.bufs[1].static_len, Some(8));
        let rep = synthesize_guarded_bailout(&f);
        assert_eq!(rep.regime, VerificationRegime::UncondProven);
        let (_, low) = verify_and_compile(&f);

        let dst = vec![1u64, 2, 3, 4, 5, 6, 7, 8];
        let src_v = vec![10u64, 20, 30, 40, 50, 60, 70, 80];
        let (ret, bufs) = assert_live_exec_u64_parity(
            "arr_xor_8_ret",
            &f,
            &low,
            &[],
            &[dst.clone(), src_v.clone()],
            None,
        );
        let expected_buf: Vec<u64> = dst.iter().zip(&src_v).map(|(a, b)| a ^ b).collect();
        let expected_sum: u64 = expected_buf.iter().copied().sum();
        assert_eq!(ret, vec![expected_sum as i64]);
        assert_eq!(bufs[0], expected_buf);
    }

    // 2. Local stack [0u8; 64] with Unsize coercion
    {
        let mut f = find_fn(&m, "local_arr_sum").clone();
        normalize_counted_loops(&mut f);
        assert!(
            f.bufs.iter().any(|b| b.static_len == Some(64)),
            "expected local [u8; 64] BufDecl with static_len = Some(64), got {:?}",
            f.bufs
        );
        let rep = synthesize_guarded_bailout(&f);
        assert_eq!(rep.regime, VerificationRegime::UncondProven);
        let (_, low) = verify_and_compile(&f);

        let (ret1, _) = assert_live_exec_u64_parity("local_arr_sum_1", &f, &low, &[1], &[], None);
        let (ret5, _) = assert_live_exec_u64_parity("local_arr_sum_5", &f, &low, &[5], &[], None);
        let exp1: u64 = (0..64u64)
            .map(|i| u64::from((i as u8).wrapping_add(1)))
            .sum();
        let exp5: u64 = (0..64u64)
            .map(|i| u64::from((i as u8).wrapping_add(5)))
            .sum();
        assert_eq!(ret1, vec![exp1 as i64]);
        assert_eq!(ret5, vec![exp5 as i64]);
        assert_ne!(ret1, ret5);
    }
}

#[test]
fn law5_soma_equal_u8_32_zip_monoid_avx2_and_live_parity() {
    let src = r#"
pub fn equal(left: &[u8; 32], right: &[u8; 32]) -> bool {
    let mut difference = 0_u8;
    for (own, other) in left.iter().zip(right.iter()) {
        difference |= *own ^ *other;
    }
    difference == 0
}

pub fn equal_64(left: &[u8; 64], right: &[u8; 64]) -> bool {
    let mut difference = 0_u8;
    for (own, other) in left.iter().zip(right.iter()) {
        difference |= *own ^ *other;
    }
    difference == 0
}
"#;
    let m = compile_source_via_rustc_mir("v040_law5_equal32", src).expect("compile equal");
    let mut f = find_fn(&m, "equal").clone();
    normalize_counted_loops(&mut f);
    assert_eq!(f.bufs[0].static_len, Some(32));
    assert_eq!(f.bufs[1].static_len, Some(32));

    let plan = classify_vec_algebra_raw(&f, None, false)
        .expect("equal(&[u8;32], &[u8;32]) MUST classify as VecAlgebra FusedMapFold BitOr u8");
    assert!(
        matches!(
            plan.kind,
            CanonVecAlgebraKind::FusedMapFold {
                op: AlgebraFoldOp::BitOr,
                elem_ty: ElemTy::U8,
                ..
            }
        ) && plan.slice_args.len() == 2,
        "unexpected vec algebra plan: kind={:?}, slices={}",
        plan.kind,
        plan.slice_args.len()
    );
    let opt = prove_and_optimize(&f, ArchProfile::X86_64Avx2).expect("opt equal");

    let mut f64 = find_fn(&m, "equal_64").clone();
    normalize_counted_loops(&mut f64);
    let plan64 = classify_vec_algebra_raw(&f64, None, false)
        .expect("equal_64 MUST classify as VecAlgebra FusedMapFold BitOr u8");
    assert!(
        matches!(
            plan64.kind,
            CanonVecAlgebraKind::FusedMapFold {
                op: AlgebraFoldOp::BitOr,
                elem_ty: ElemTy::U8,
                ..
            }
        ) && plan64.slice_args.len() == 2
    );
    let rep64 =
        compile_module_scc_closed_loop(&RvsdgModule::single(f64.clone()), None, TargetCpu::Zen2)
            .expect("closed-loop equal_64");
    assert!(rep64.receipts[0].tcb_ok);
    assert!(
        rep64
            .selector_win_counts
            .get(&LoopSelectorId::VecAlgebraAvx2)
            .copied()
            .unwrap_or(0)
            >= 1,
        "expected VecAlgebraAvx2 win for equal_64(&[u8; 64], &[u8; 64]), got {:?}",
        rep64.selector_win_counts
    );

    let rep =
        compile_module_scc_closed_loop(&RvsdgModule::single(f.clone()), None, TargetCpu::Zen2)
            .expect("closed-loop equal");
    assert!(rep.receipts[0].tcb_ok);

    let (_, low64) = verify_and_compile(&f64);
    let left64 = vec![0x42u8; 64];
    let mut diff64 = left64.clone();
    diff64[49] ^= 0x01;
    for (tag, r_bytes, expected) in [
        ("equal64_same", &left64, 1i64),
        ("equal64_diff", &diff64, 0i64),
    ] {
        let mut host_bufs: Vec<Vec<i64>> = vec![
            left64.iter().map(|&b| i64::from(b)).collect(),
            r_bytes.iter().map(|&b| i64::from(b)).collect(),
        ];
        let mut oracle = ZeroStubOracle;
        let eval_ret = f64
            .eval_with_host(&[], &mut host_bufs, &mut oracle)
            .expect("eval equal_64");
        assert_eq!(eval_ret, vec![expected], "{tag}: eval mismatch");

        let spec = ExecSpec {
            scalar_args: Vec::new(),
            buf_inputs: vec![left64.clone(), r_bytes.clone()],
            primary_out_buf: None,
            ..ExecSpec::default()
        };
        let exe = compile_x86_64_exec(&low64, &spec).expect("compile equal_64 exec");
        let stdout = exec::run_live_elf_exec(tag, &exe.elf_bytes);
        assert_eq!(stdout.len(), 8);
        let live_ret = i64::from_le_bytes(stdout[..8].try_into().unwrap());
        assert_eq!(vec![live_ret], eval_ret, "{tag}: ET_EXEC != eval");
    }

    let (_, low) = verify_and_compile(&f);
    let left = vec![0x42u8; 32];
    let mut diff_bytes = left.clone();
    diff_bytes[17] ^= 0x01;
    for (tag, r_bytes, expected) in [
        ("equal32_same", &left, 1i64),
        ("equal32_diff", &diff_bytes, 0i64),
    ] {
        let mut host_bufs: Vec<Vec<i64>> = vec![
            left.iter().map(|&b| i64::from(b)).collect(),
            r_bytes.iter().map(|&b| i64::from(b)).collect(),
        ];
        let mut oracle = ZeroStubOracle;
        let eval_ret = opt
            .optimized
            .func
            .eval_with_host(&[], &mut host_bufs, &mut oracle)
            .expect("eval equal");
        assert_eq!(eval_ret, vec![expected], "{tag}: eval mismatch");

        let spec = ExecSpec {
            scalar_args: Vec::new(),
            buf_inputs: vec![left.clone(), r_bytes.clone()],
            primary_out_buf: None,
            ..ExecSpec::default()
        };
        let exe = compile_x86_64_exec(&low, &spec).expect("compile equal exec");
        let stdout = exec::run_live_elf_exec(tag, &exe.elf_bytes);
        assert_eq!(stdout.len(), 8);
        let live_ret = i64::from_le_bytes(stdout[..8].try_into().unwrap());
        assert_eq!(vec![live_ret], eval_ret, "{tag}: ET_EXEC != eval");
    }
}

fn pack_u32s_le(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn law6_bounded_iv_256_dot_product_guarded_bailout_and_live_parity() {
    let src = r#"
pub fn dot_256_u32(a: &[u32], b: &[u32]) -> u64 {
    let mut acc = 0u64;
    for i in 0..256usize {
        acc = acc.wrapping_add((a[i] as u64).wrapping_mul(b[i] as u64));
    }
    acc
}
"#;
    let m = compile_source_via_rustc_mir("v040_law6_dot256", src).expect("compile dot_256_u32");
    let mut raw = find_fn(&m, "dot_256_u32").clone();
    normalize_counted_loops(&mut raw);
    assert!(matches!(
        analyze_function(&raw),
        Err(DangerSignal::FaultOob { .. })
    ));

    let rep = synthesize_guarded_bailout(&raw);
    assert_eq!(
        rep.regime,
        VerificationRegime::GuardedSafeBailout,
        "0..256 dynamic &[u32] dot-product must synthesize GuardedSafeBailout"
    );
    let guarded = rep.guarded_fn.expect("guarded dot_256_u32");
    let (_, low) = verify_and_compile(&guarded);

    let a_256: Vec<u32> = (1..=256).collect();
    let b_256: Vec<u32> = (1..=256).map(|x| x * 3).collect();
    let b_zero = vec![0u32; 300];
    let a_300: Vec<u32> = (1..=300).collect();

    for (tag, av, bv) in [
        ("dot256_exact", &a_256, &b_256),
        ("dot256_zero", &a_300, &b_zero),
    ] {
        let mut host_bufs: Vec<Vec<i64>> = vec![
            av.iter().map(|&x| i64::from(x)).collect(),
            bv.iter().map(|&x| i64::from(x)).collect(),
        ];
        let mut oracle = ZeroStubOracle;
        let eval_ret = guarded
            .eval_with_host(&[], &mut host_bufs, &mut oracle)
            .expect("eval dot256");
        let expected: u64 = av
            .iter()
            .zip(bv.iter())
            .take(256)
            .map(|(&x, &y)| (x as u64).wrapping_mul(y as u64))
            .sum();
        assert_eq!(eval_ret, vec![expected as i64], "{tag}: eval mismatch");

        let spec = ExecSpec {
            scalar_args: Vec::new(),
            buf_inputs: vec![pack_u32s_le(av), pack_u32s_le(bv)],
            primary_out_buf: None,
            ..ExecSpec::default()
        };
        let exe = compile_x86_64_exec(&low, &spec).expect("compile dot256 exec");
        let stdout = exec::run_live_elf_exec(tag, &exe.elf_bytes);
        assert_eq!(stdout.len(), 8);
        let live_ret = i64::from_le_bytes(stdout[..8].try_into().unwrap());
        assert_eq!(vec![live_ret], eval_ret, "{tag}: ET_EXEC != eval");
    }

    // Short slice len < 256 MUST hit GuardedBailout trap.
    let bail_stub = ExecHostStub {
        op_tag: GUARDED_BAILOUT_HOST_TAG,
        code: [
            &[0x48u8, 0xB8][..],
            &0xBA11_0001u64.to_le_bytes()[..],
            &[0xC3u8][..],
        ]
        .concat(),
    };
    for short_len in [0usize, 255] {
        let av = vec![7u32; short_len];
        let bv = vec![9u32; 256];
        let mut host_bufs: Vec<Vec<i64>> = vec![
            av.iter().map(|&x| i64::from(x)).collect(),
            bv.iter().map(|&x| i64::from(x)).collect(),
        ];
        let mut tracker = BailTracker::default();
        let eval_ret = guarded
            .eval_with_host(&[], &mut host_bufs, &mut tracker)
            .expect("bailout eval");
        assert_eq!(tracker.bail_calls, 1, "len={short_len} must bailout");
        assert_eq!(eval_ret, vec![0xBA11_0001]);

        let spec = ExecSpec {
            scalar_args: Vec::new(),
            buf_inputs: vec![pack_u32s_le(&av), pack_u32s_le(&bv)],
            primary_out_buf: None,
            ..ExecSpec::default()
        };
        let exe = compile_x86_64_exec_with_hosts(&low, &spec, std::slice::from_ref(&bail_stub))
            .expect("compile short dot256");
        let stdout = exec::run_live_elf_exec(&format!("dot256_short_{short_len}"), &exe.elf_bytes);
        assert_eq!(stdout.len(), 8);
        let live_ret = i64::from_le_bytes(stdout[..8].try_into().unwrap());
        assert_eq!(
            vec![live_ret],
            eval_ret,
            "short len={short_len} should hit guarded bailout stub"
        );
    }
}

struct TempCrateGuard(std::path::PathBuf);

impl Drop for TempCrateGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn law7_mir_edition_2021_gen_ident_workspace_and_offline_fast_fail() {
    let base = std::env::temp_dir().join(format!("zero_v040_ed_law_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let _guard = TempCrateGuard(base.clone());

    let gen_src = "pub fn mix_gen(x: u64, k: u64) -> u64 {\n    let gen = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);\n    gen ^ k\n}\n";

    // Counterfactual: Edition-2024 MUST reject `let gen = ...;`, while Edition-2021 & 2018 extract MIR cleanly.
    let err_2024 = compile_source_via_rustc_mir("v040_law7_ed2024_reject", gen_src)
        .expect_err("edition 2024 must reject `gen` keyword");
    assert!(
        err_2024.message.contains("gen") || err_2024.message.contains("reserved"),
        "expected reserved `gen` error under 2024, got: {}",
        err_2024.message
    );

    for (tag, ed) in [("ed2021", "2021"), ("ed2018", "2018")] {
        let cdir = base.join(tag);
        std::fs::create_dir_all(cdir.join("src")).unwrap();
        std::fs::write(
            cdir.join("Cargo.toml"),
            format!("[package]\nname = \"crate_{tag}\"\nversion = \"0.1.0\"\nedition = \"{ed}\"\n"),
        )
        .unwrap();
        std::fs::write(cdir.join("src/lib.rs"), gen_src).unwrap();
        let fns = compile_crate_via_rustc_mir(&cdir)
            .unwrap_or_else(|e| panic!("{tag} crate must extract MIR: {}", e.message));
        let (_, f) = fns
            .iter()
            .find(|(n, _)| n.ends_with("mix_gen"))
            .expect("mix_gen");
        let r1 = f.eval(&[0x1234_5678, 0x9ABC], &mut []).unwrap();
        let r2 = f.eval(&[0xDEAD_BEEF, 0x0102], &mut []).unwrap();
        assert_eq!(
            r1,
            vec![(0x1234_5678u64.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x9ABC) as i64]
        );
        assert_ne!(r1, r2);
    }

    // Workspace-inherited `edition.workspace = true` (both resolved workspace and fallback to "2021").
    let ws = base.join("ws_root");
    let ws_mem = ws.join("crates/mem");
    std::fs::create_dir_all(ws_mem.join("src")).unwrap();
    std::fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/mem\"]\n[workspace.package]\nedition = \"2021\"\n",
    )
    .unwrap();
    std::fs::write(
        ws_mem.join("Cargo.toml"),
        "[package]\nname = \"ws_mem\"\nversion = \"0.1.0\"\nedition.workspace = true\n",
    )
    .unwrap();
    std::fs::write(ws_mem.join("src/lib.rs"), gen_src).unwrap();
    let ws_fns = compile_crate_via_rustc_mir(&ws_mem).expect("workspace edition 2021");
    assert!(ws_fns.iter().any(|(n, _)| n.ends_with("mix_gen")));

    let orphan = base.join("orphan_ws/sub");
    std::fs::create_dir_all(orphan.join("src")).unwrap();
    std::fs::write(
        orphan.join("Cargo.toml"),
        "[package]\nname = \"orphan_ws\"\nversion = \"0.1.0\"\nedition = { workspace = true }\n",
    )
    .unwrap();
    std::fs::write(orphan.join("src/lib.rs"), gen_src).unwrap();
    let orph_fns =
        compile_crate_via_rustc_mir(&orphan).expect("missing workspace defaults to 2021");
    assert!(orph_fns.iter().any(|(n, _)| n.ends_with("mix_gen")));

    // Missing required non-dev offline dependency must fast-fail without burning time in rustc.
    let miss = base.join("miss_dep");
    std::fs::create_dir_all(miss.join("src")).unwrap();
    std::fs::write(
        miss.join("Cargo.toml"),
        "[package]\nname = \"miss_dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nzero_nonexistent_offline_dep_xyz = \"0.1\"\n",
    )
    .unwrap();
    std::fs::write(miss.join("src/lib.rs"), "pub fn f(x: u64) -> u64 { x }\n").unwrap();
    let t0 = std::time::Instant::now();
    let err_miss = compile_crate_via_rustc_mir(&miss).expect_err("missing offline dep must err");
    assert!(
        err_miss.message.contains("offline_missing_dep"),
        "got: {}",
        err_miss.message
    );
    assert!(
        t0.elapsed().as_millis() < 500,
        "fast-fail took {:?}",
        t0.elapsed()
    );

    // Crate pinning a nonexistent rust-toolchain.toml must ignore the pin and extract MIR.
    let tc_pin = base.join("tc_pin");
    std::fs::create_dir_all(tc_pin.join("src")).unwrap();
    std::fs::write(
        tc_pin.join("rust-toolchain.toml"),
        "[toolchain]\nchannel = \"0.0.0-nonexistent\"\n",
    )
    .unwrap();
    std::fs::write(
        tc_pin.join("Cargo.toml"),
        "[package]\nname = \"tc_pin\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    std::fs::write(tc_pin.join("src/lib.rs"), gen_src).unwrap();
    let tc_fns = compile_crate_via_rustc_mir(&tc_pin).expect("rust-toolchain.toml pin bypassed");
    let (_, tf) = tc_fns
        .iter()
        .find(|(n, _)| n.ends_with("mix_gen"))
        .expect("mix_gen");
    assert_eq!(
        tf.eval(&[0xCAFE_BABE, 0x55], &mut []).unwrap(),
        vec![(0xCAFE_BABEu64.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x55) as i64]
    );
}
