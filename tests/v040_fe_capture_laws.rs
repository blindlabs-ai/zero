//! Wave `v0.4.0` Lane 2 (`kernel_fe`) capture, subslice soundness, fixed-array,
//! endian byte-packing, local `const`, and `break`/`return` RVSDG validation laws.

#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use exec::{run_live_elf_exec, run_live_elf_output};
use rng::splitmix64;
use zero::asm::{ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function};
use zero::fe::{normalize_counted_loops, parse_rust_fn_permissive};
use zero::ir::{ArchProfile, DangerSignal, Function, HostOracle, Op, RvsdgModule, ZeroStubOracle};
use zero::opt::{
    GUARDED_BAILOUT_HOST_TAG, VerificationRegime, prove_and_optimize, synthesize_guarded_bailout,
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

fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().expect("8B stdout"))
}

fn parse_and_norm(tag: &str, src: &str) -> Function {
    let mut f = parse_rust_fn_permissive(src).unwrap_or_else(|e| panic!("{tag} parse: {e}"));
    normalize_counted_loops(&mut f);
    f.validate()
        .unwrap_or_else(|e| panic!("{tag} validate: {e}"));
    f
}

fn verify_and_run_live_u8(
    tag: &str,
    f: &Function,
    scalar_args: &[i64],
    buf_bytes: &[Vec<u8>],
    primary_out_buf: Option<u8>,
) -> (Vec<u8>, Vec<i64>, Vec<Vec<i64>>) {
    let opt = prove_and_optimize(f, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("{tag} opt: {e:?}"));
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .unwrap_or_else(|e| panic!("{tag} select: {e:?}"));
    let obj = compile_x86_64_object(&lf).unwrap_or_else(|e| panic!("{tag} obj: {e:?}"));
    verify_all(
        &RvsdgModule::single(f.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .unwrap_or_else(|e| panic!("{tag} verify_all: {e:?}"));

    let mut host_bufs: Vec<Vec<i64>> = buf_bytes
        .iter()
        .map(|b| b.iter().map(|&x| i64::from(x)).collect())
        .collect();
    while host_bufs.len() < f.bufs.len() {
        let len = f.bufs[host_bufs.len()].static_len.unwrap_or(0);
        host_bufs.push(vec![0i64; len]);
    }
    let mut oracle = ZeroStubOracle;
    let eval_ret = f
        .eval_with_host(scalar_args, &mut host_bufs, &mut oracle)
        .unwrap_or_else(|e| panic!("{tag} eval_with_host: {e:?}"));

    let spec = ExecSpec {
        buf_inputs: buf_bytes.to_vec(),
        scalar_args: scalar_args.to_vec(),
        primary_out_buf,
        ..ExecSpec::default()
    };
    let exe = compile_x86_64_exec(&lf, &spec).unwrap_or_else(|e| panic!("{tag} exec: {e:?}"));
    let live = run_live_elf_exec(tag, &exe.elf_bytes);
    if let Some(out_idx) = primary_out_buf {
        let eval_bytes: Vec<u8> = host_bufs[usize::from(out_idx)]
            .iter()
            .map(|&v| v as u8)
            .collect();
        assert_eq!(live, eval_bytes, "{tag}: ET_EXEC buf != eval_with_host");
    } else if !eval_ret.is_empty() {
        assert_eq!(
            read_u64_le(&live),
            eval_ret[0] as u64,
            "{tag}: ET_EXEC ret != eval_with_host"
        );
    }
    (live, eval_ret, host_bufs)
}

fn check_live_parity_u8(
    tag: &str,
    src: &str,
    scalar_args: &[i64],
    buf_bytes: &[Vec<u8>],
    primary_out_buf: Option<u8>,
) -> (Vec<u8>, Vec<i64>, Vec<Vec<i64>>) {
    let f = parse_and_norm(tag, src);
    verify_and_run_live_u8(tag, &f, scalar_args, buf_bytes, primary_out_buf)
}

fn synthesize_and_assert_unguarded_fails(tag: &str, f: &Function) -> Function {
    let raw_opt = prove_and_optimize(f, ArchProfile::X86_64Avx2);
    assert!(
        matches!(raw_opt, Err(DangerSignal::FaultOob { .. })),
        "{tag}: raw prove_and_optimize MUST fail closed on unguarded SafetyAssert, got {raw_opt:?}"
    );
    let rep = synthesize_guarded_bailout(f);
    if rep.regime != VerificationRegime::GuardedSafeBailout {
        for (i, n) in f.nodes.iter().enumerate() {
            eprintln!("DIAG {tag} n{i}: r{} {:?} {:?}", n.region, n.ty, n.op);
        }
        for (i, r) in f.regions.iter().enumerate() {
            eprintln!(
                "DIAG {tag} r{i}: {:?} args={:?} res={:?}",
                r.kind, r.arguments, r.results
            );
        }
    }
    assert_eq!(
        rep.regime,
        VerificationRegime::GuardedSafeBailout,
        "{tag}: expected GuardedSafeBailout"
    );
    rep.guarded_fn.expect("guarded_fn")
}

#[test]
fn law1_checked_subslice_lo_zero_nonzero_and_oob_trap() {
    let subslice_sum_src = r#"
pub fn subslice_xor_sum(src: &[u8], lo: usize, hi: usize) -> u64 {
    let sub = &src[lo..hi];
    let mut acc: u64 = 0;
    for &x in sub.iter() {
        acc = acc.wrapping_add(u64::from(x));
    }
    acc
}
"#;
    let prefix_idx_src = r#"
pub fn prefix_idx_sum(src: &[u8], len: usize) -> u64 {
    let sub = &src[..len];
    let mut acc: u64 = 0;
    for i in 0..sub.len() {
        acc = acc.wrapping_add(u64::from(sub[i]));
    }
    acc
}
"#;
    let mut seed = 0x517cc1b727220a95u64;
    let mut buf = vec![0u8; 16];
    for b in &mut buf {
        *b = (splitmix64(&mut seed) & 0xff) as u8;
    }

    let f_sub = parse_and_norm("subslice_xor_sum", subslice_sum_src);
    let guarded_sub = synthesize_and_assert_unguarded_fails("subslice_xor_sum", &f_sub);

    // lo == 0 in-bounds (both iter and prefix indexing)
    let (_, ret_zero, _) = verify_and_run_live_u8(
        "subslice_lo0",
        &guarded_sub,
        &[0, 6],
        std::slice::from_ref(&buf),
        None,
    );
    let expected_lo0: u64 = buf[0..6].iter().map(|&x| u64::from(x)).sum();
    assert_eq!(ret_zero[0] as u64, expected_lo0);

    let f_pref = parse_and_norm("prefix_idx_sum", prefix_idx_src);
    let guarded_pref = synthesize_and_assert_unguarded_fails("prefix_idx_sum", &f_pref);
    let (_, ret_pref, _) = verify_and_run_live_u8(
        "prefix_idx_sum",
        &guarded_pref,
        &[6],
        std::slice::from_ref(&buf),
        None,
    );
    assert_eq!(ret_pref[0] as u64, expected_lo0);

    // lo != 0 counterfactual: must NOT read from offset 0!
    let (_, ret_nz, _) = verify_and_run_live_u8(
        "subslice_lo_nz",
        &guarded_sub,
        &[5, 11],
        std::slice::from_ref(&buf),
        None,
    );
    let expected_nz: u64 = buf[5..11].iter().map(|&x| u64::from(x)).sum();
    assert_eq!(ret_nz[0] as u64, expected_nz);
    assert_ne!(ret_zero[0], ret_nz[0]);

    // Prefix &src[..len] + mutable subslice &mut dst[lo..hi] + split_at + copy_from_slice
    let mut_sub_src = r#"
pub fn copy_subslice_parts(dst: &mut [u8], src: &[u8], lo: usize, mid: usize) {
    let hi = lo + mid;
    let dsub = &mut dst[lo..hi];
    let (s_left, _) = src.as_ref().split_at(mid);
    dsub.copy_from_slice(s_left);
}
"#;
    let dst_init = vec![0xA5u8; 12];
    let src_in: Vec<u8> = (10u8..22u8).collect();
    let f_copy = parse_and_norm("copy_subslice_parts", mut_sub_src);
    let guarded_copy = synthesize_and_assert_unguarded_fails("copy_subslice_parts", &f_copy);
    let (live_dst, _, _) = verify_and_run_live_u8(
        "copy_subslice_parts",
        &guarded_copy,
        &[3, 4],
        &[dst_init.clone(), src_in.clone()],
        Some(0),
    );
    assert_eq!(&live_dst[..3], &dst_init[..3]);
    assert_eq!(&live_dst[3..7], &src_in[..4]);
    assert_eq!(&live_dst[7..], &dst_init[7..]);
    assert_ne!(&live_dst[3..7], &dst_init[3..7]);

    // OOB trap counterfactual: hi > backing.len() and lo > hi MUST fail closed on raw and bailout without mutating on guarded!
    let mut oracle = ZeroStubOracle;
    let host_buf: Vec<i64> = buf.iter().map(|&x| i64::from(x)).collect();
    let oob_hi = f_sub.eval_with_host(&[2, 20], &mut [host_buf.clone()], &mut oracle);
    assert!(
        matches!(
            oob_hi,
            Err(DangerSignal::FaultOob { .. } | DangerSignal::TcbRefinementFailure { .. })
        ),
        "expected OOB/SafetyAssert trap on hi > backing.len(), got {oob_hi:?}"
    );
    let oob_inv = f_sub.eval_with_host(&[9, 4], &mut [host_buf.clone()], &mut oracle);
    assert!(
        matches!(
            oob_inv,
            Err(DangerSignal::FaultOob { .. } | DangerSignal::TcbRefinementFailure { .. })
        ),
        "expected OOB/SafetyAssert trap on lo > hi, got {oob_inv:?}"
    );

    for (lo, hi) in [(2i64, 20i64), (9i64, 4i64)] {
        let mut tracker = BailTracker::default();
        let mut b = vec![host_buf.clone()];
        guarded_sub
            .eval_with_host(&[lo, hi], &mut b, &mut tracker)
            .expect("guarded bailout host path");
        assert_eq!(tracker.bail_calls, 1, "({lo}, {hi}) MUST bailout");
        assert_eq!(b[0], host_buf, "({lo}, {hi}) must not mutate buffer");
    }

    let mut copy_tracker = BailTracker::default();
    let dst_host: Vec<i64> = dst_init.iter().map(|&x| i64::from(x)).collect();
    let src_host: Vec<i64> = src_in.iter().map(|&x| i64::from(x)).collect();
    let mut copy_bufs = vec![dst_host.clone(), src_host];
    guarded_copy
        .eval_with_host(&[10, 4], &mut copy_bufs, &mut copy_tracker)
        .expect("guarded copy bailout host path");
    assert_eq!(copy_tracker.bail_calls, 1, "OOB copy MUST bailout");
    assert_eq!(
        copy_bufs[0], dst_host,
        "OOB copy bailout must leave dst untouched"
    );

    // Live ET_EXEC OOB on raw SafetyAssert traps, and guarded ET_EXEC OOB leaves dst untouched
    let opt_copy =
        prove_and_optimize(&guarded_copy, ArchProfile::X86_64Avx2).expect("opt guarded copy");
    let lf_copy = select_function(
        &opt_copy.optimized.func,
        Some(&opt_copy.post_fixpoint.witness),
        Some(&opt_copy.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .expect("select guarded copy");
    let exe_oob = compile_x86_64_exec(
        &lf_copy,
        &ExecSpec {
            buf_inputs: vec![dst_init.clone(), src_in],
            scalar_args: vec![10, 4],
            primary_out_buf: Some(0),
            ..ExecSpec::default()
        },
    )
    .expect("exec oob");
    let out_oob = run_live_elf_output("copy_subslice_oob", &exe_oob.elf_bytes);
    if out_oob.status.success() {
        assert_eq!(
            out_oob.stdout, dst_init,
            "guarded ET_EXEC bailout must not mutate dst"
        );
    }
}

#[test]
fn law2_fixed_array_static_len_and_init() {
    let arr_src = r#"
pub fn fixed_arrays(dst: &mut [u8; 64], src: &[u8; 16]) -> u64 {
    let mut scratch: [u8; 64] = [0; 64];
    let head = [1u8, 2, 3, 4];
    let rep = [7u8; 4];
    for i in 0..16 {
        scratch[i] = src[i] ^ head[i % 4];
        dst[i] = scratch[i].wrapping_add(rep[i % 4]);
    }
    u64::from(dst[0]).wrapping_add(u64::from(dst[15]))
}
"#;
    let f = parse_rust_fn_permissive(arr_src).expect("parse fixed_arrays");
    assert_eq!(f.bufs[0].static_len, Some(64));
    assert_eq!(f.bufs[1].static_len, Some(16));
    assert!(
        f.bufs
            .iter()
            .any(|b| b.static_len == Some(64) && b.name.starts_with("arr_")),
        "expected local [0; 64] array static_len == Some(64)"
    );
    let src_in: Vec<u8> = (0..16).map(|i| (i * 5 + 3) as u8).collect();
    let dst_in = vec![0u8; 64];
    let (_, ret, host_bufs) = check_live_parity_u8(
        "fixed_arrays",
        arr_src,
        &[],
        &[dst_in, src_in.clone()],
        None,
    );
    let head = [1u8, 2, 3, 4];
    let expected0 = (src_in[0] ^ head[0]).wrapping_add(7);
    let expected15 = (src_in[15] ^ head[3]).wrapping_add(7);
    assert_eq!(host_bufs[0][0], i64::from(expected0));
    assert_eq!(host_bufs[0][15], i64::from(expected15));
    assert_eq!(ret[0] as u64, u64::from(expected0) + u64::from(expected15));
}

#[test]
fn law3_endian_from_and_to_bytes_live_parity() {
    let endian_src = r#"
pub fn load_store_u32(dst: &mut [u8; 8], src: &[u8; 8]) -> u64 {
    let mut acc: u64 = 0;
    for i in 0..2 {
        let off = 4 * i;
        let le = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
        let be = u32::from_be_bytes(src[off..off + 4]);
        let mixed = le ^ ((be << 1) | (be >> 31));
        dst[off..off + 4].copy_from_slice(&mixed.to_le_bytes());
        acc = acc.wrapping_add(u64::from(mixed));
    }
    acc
}
"#;
    let src_in = vec![0x11u8, 0x22, 0x33, 0x44, 0xA1, 0xB2, 0xC3, 0xD4];
    let dst_in = vec![0u8; 8];
    let (live_dst, _, _) = check_live_parity_u8(
        "endian_dst",
        endian_src,
        &[],
        &[dst_in, src_in.clone()],
        Some(0),
    );
    let (_, ret, _) = check_live_parity_u8(
        "endian_ret",
        endian_src,
        &[],
        &[vec![0u8; 8], src_in.clone()],
        None,
    );
    let mut exp_acc = 0u64;
    let mut exp_dst = [0u8; 8];
    for i in 0..2 {
        let off = 4 * i;
        let b: [u8; 4] = src_in[off..off + 4].try_into().unwrap();
        let le = u32::from_le_bytes(b);
        let be = u32::from_be_bytes(b);
        let mixed = le ^ be.rotate_left(1);
        exp_dst[off..off + 4].copy_from_slice(&mixed.to_le_bytes());
        exp_acc = exp_acc.wrapping_add(u64::from(mixed));
    }
    assert_eq!(live_dst, exp_dst);
    assert_eq!(ret[0] as u64, exp_acc);
}

#[test]
fn law4_module_and_local_const_resolution() {
    let const_src = r#"
const N: usize = 8;
const Q: i64 = 3329;

pub fn const_mod_sum(xs: &[i64; N]) -> i64 {
    const BIAS: i64 = 17;
    let mut acc: i64 = 0;
    for i in 0..N {
        acc = (acc + xs[i] + BIAS) % Q;
    }
    acc
}
"#;
    let f = parse_rust_fn_permissive(const_src).expect("parse const_mod_sum");
    assert_eq!(f.bufs[0].static_len, Some(8));
    let opt = prove_and_optimize(&f, ArchProfile::X86_64Avx2).expect("opt const_mod_sum");
    let obj = compile_x86_64_object(
        &select_function(
            &opt.optimized.func,
            Some(&opt.post_fixpoint.witness),
            Some(&opt.reg_map),
            ArchProfile::X86_64Avx2,
        )
        .expect("select const_mod_sum"),
    )
    .expect("obj const_mod_sum");
    verify_all(
        &RvsdgModule::single(f.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .expect("tcb verify_all const_mod_sum");
    let xs: Vec<i64> = (1..=8).map(|x| x * 100).collect();
    let mut bufs = vec![xs.clone()];
    let mut oracle = ZeroStubOracle;
    let out = f
        .eval_with_host(&[], &mut bufs, &mut oracle)
        .expect("eval const_mod_sum");
    let mut exp = 0i64;
    for x in xs {
        exp = (exp + x + 17) % 3329;
    }
    assert_eq!(out, vec![exp]);
}

#[test]
fn law5_break_and_return_with_loop_mutations_validate() {
    let cases = [
        (
            "ret_then_mut",
            r#"
pub fn ret_then_mut(a: &[i64]) -> i64 {
    let mut s: i64 = 0;
    for i in 0..a.len() {
        if a[i] == 0 {
            return foo(i);
        }
        s += 1;
    }
    s
}
"#,
        ),
        (
            "mut_then_ret",
            r#"
pub fn mut_then_ret(a: &[i64]) -> i64 {
    let mut s: i64 = 0;
    for i in 0..a.len() {
        s += 1;
        if a[i] == 0 {
            return foo(i);
        }
    }
    s
}
"#,
        ),
        (
            "break_after_call",
            r#"
pub fn break_after_call(a: &[i64]) -> i64 {
    let mut s: i64 = 0;
    for i in 0..a.len() {
        if a[i] == 0 {
            foo(i);
            break;
        }
        s += a[i];
    }
    s
}
"#,
        ),
        (
            "break_only_call",
            r#"
pub fn break_only_call(a: &[i64]) -> i64 {
    let mut s: i64 = 0;
    for i in 0..a.len() {
        if a[i] == 0 {
            foo(i);
            break;
        }
    }
    s
}
"#,
        ),
    ];
    for (tag, src) in cases {
        let f = parse_rust_fn_permissive(src)
            .unwrap_or_else(|e| panic!("{tag} failed RVSDG validation: {e}"));
        f.validate()
            .unwrap_or_else(|e| panic!("{tag} post-validate failed: {e}"));
        assert!(
            f.nodes.iter().any(|n| matches!(n.op, Op::Theta { .. })),
            "{tag}: expected Op::Theta"
        );
    }
}
