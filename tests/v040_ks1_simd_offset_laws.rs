//! Wave `v0.4.0` KS1-C shifted-offset, nested-bailout, and cold-session laws:
//! - Law 1: Single-IV `Add(inv_base, iv)` shifted base-pointer `Mov` into `b_syn` (`U8`/`I32`/`U64`)
//!   verified with SplitMix64 `ET_EXEC == eval_with_host` parity on `count == 0`, `< W`, `>= W`.
//! - Law 2: Lockstep dual-IV runtime offsets (`BitAnd` + secondary unit-stride IV) with clamped
//!   `dual_trip` across unequal runtime offsets and empty slices.
//! - Law 3: 2-deep post-`HostEffect` `GuardedBailout` chain (fast path + both `0xBA11` bailout arms)
//!   and sequential multi-loop copy with `tmp[0] &= mask` + `HostEffect` (`bls12_381`-style).
//! - Law 4: Cold-prefix/suffix scalar `Load`/`Store` + 16-node pure DAG (`hash_key_only`-style
//!   `ExprUseTracker` 13-GPR budget stress test).
//! - Law 5: Negative aliasing knockouts (same `alias_group` shifted `Load`/`Store`, cold `Store`
//!   sharing `alias_group` with vector-loop `Store`, non-`MutNoAlias` shifted store).

#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/read_u64.rs"]
mod read_u64_mod;
#[path = "common/rng.rs"]
mod rng;

use std::cell::RefCell;

use exec::run_live_elf_exec;
use read_u64_mod::read_u64;
use rng::splitmix64;
use zero::asm::isle::{
    DEFAULT_LOOP_SELECTOR_ORDER, collect_packed_simd_candidates, packed_base_reg_map,
};
use zero::asm::target::TargetCpu;
use zero::asm::{
    ExecHostStub, ExecSpec, LoweredFunction, SelectedClass, compile_x86_64_exec_with_hosts,
    compile_x86_64_object, select_function,
};
use zero::fe::{normalize_counted_loops, parse_rust_fn_permissive};
use zero::ir::BufAccess::{MutNoAlias, ReadOnly};
use zero::ir::CmpKind::{Ne, Ult};
use zero::ir::ElemTy::{Bool, I32, MemToken, Ptr, U8, U64};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, ElemTy, Function, HostOracle, NodeId, Op, RegionId,
    RegionKind, RvsdgModule, ValueDomain,
};
use zero::opt::{
    GUARDED_BAILOUT_HOST_TAG, VerificationRegime, prove_and_optimize, synthesize_guarded_bailout,
};
use zero::tcb::check_lowering;

struct B(RefCell<Function>);

impl B {
    fn new(name: &str) -> (Self, RegionId) {
        let f = Function::new(name);
        let root = f.root_region;
        (Self(RefCell::new(f)), root)
    }

    fn finish(self) -> Function {
        self.0.into_inner()
    }

    fn ci(&self, r: RegionId, ty: ElemTy, v: i64) -> NodeId {
        self.0.borrow_mut().push_node(r, ty, Op::ConstInt(v))
    }

    fn pn(&self, r: RegionId, ty: ElemTy, op: Op) -> NodeId {
        self.0.borrow_mut().push_node(r, ty, op)
    }

    fn res(&self, r: RegionId, out: Vec<NodeId>) {
        self.0.borrow_mut().set_results(r, out);
    }

    fn param(&self, name: &str, ty: ElemTy) -> NodeId {
        self.0.borrow_mut().add_param(name, ty, ValueDomain::top())
    }

    fn buf(&self, name: &str, access: BufAccess, elem_ty: ElemTy, alias_group: u16) -> u8 {
        let mut f = self.0.borrow_mut();
        let id = f.bufs.len() as u8;
        f.add_buf(BufDecl {
            id,
            name: name.to_owned(),
            access,
            elem_ty,
            lanes: 0,
            static_len: None,
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group,
        });
        let _ = f.add_param(name, Ptr, ValueDomain::top());
        f.params.last_mut().expect("param").buf = Some(id);
        id
    }

    fn br(&self, p: RegionId, br_idx: usize, tys: &[ElemTy]) -> (RegionId, Vec<NodeId>) {
        let mut f = self.0.borrow_mut();
        let br = f.new_region(
            p,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: br_idx,
            },
        );
        let args = tys.iter().map(|&t| f.add_region_arg(br, t, None)).collect();
        (br, args)
    }

    fn theta(&self, p: RegionId, tys: &[ElemTy]) -> (RegionId, Vec<NodeId>) {
        let mut f = self.0.borrow_mut();
        let tb = f.new_region(p, RegionKind::ThetaBody { theta_node: 0 });
        let args = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
        (tb, args)
    }

    fn projs(&self, p: RegionId, owner: NodeId, out_tys: &[ElemTy]) -> Vec<NodeId> {
        (0..out_tys.len())
            .map(|i| self.pn(p, out_tys[i], Op::Project { owner, index: i }))
            .collect()
    }

    fn w_gamma(
        &self,
        p: RegionId,
        pred: NodeId,
        inputs: Vec<NodeId>,
        branches: Vec<RegionId>,
        out_tys: &[ElemTy],
    ) -> Vec<NodeId> {
        let gn = self.pn(
            p,
            out_tys[0],
            Op::Gamma {
                pred,
                inputs,
                branches: branches.clone(),
                output_tys: out_tys.to_vec(),
            },
        );
        let mut f = self.0.borrow_mut();
        for (idx, br) in branches.into_iter().enumerate() {
            f.regions[br].kind = RegionKind::GammaBranch {
                gamma_node: gn,
                branch_idx: idx,
            };
        }
        drop(f);
        self.projs(p, gn, out_tys)
    }

    fn w_theta(
        &self,
        p: RegionId,
        inputs: Vec<NodeId>,
        body: RegionId,
        out_tys: &[ElemTy],
    ) -> Vec<NodeId> {
        let th = self.pn(
            p,
            out_tys[0],
            Op::Theta {
                inputs,
                body,
                output_tys: out_tys.to_vec(),
            },
        );
        self.0.borrow_mut().regions[body].kind = RegionKind::ThetaBody { theta_node: th };
        self.projs(p, th, out_tys)
    }
}

struct TestOracle;
impl HostOracle for TestOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        match op_tag {
            101 => args.first().copied().unwrap_or(0).wrapping_add(7),
            GUARDED_BAILOUT_HOST_TAG => 0xBA11,
            _ => 0,
        }
    }
}

fn mov_rax_imm64_ret(val: i64) -> Vec<u8> {
    let mut code = Vec::with_capacity(11);
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&(val as u64).to_le_bytes());
    code.push(0xC3);
    code
}

fn host_stubs() -> Vec<ExecHostStub> {
    vec![
        ExecHostStub {
            op_tag: 101,
            // lea rax, [rdi + 7]; ret
            code: vec![0x48, 0x8D, 0x47, 0x07, 0xC3],
        },
        ExecHostStub {
            op_tag: GUARDED_BAILOUT_HOST_TAG,
            code: mov_rax_imm64_ret(0xBA11),
        },
    ]
}

fn fill_prng(seed: &mut u64, count: usize, elem_bytes: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * elem_bytes);
    for _ in 0..count {
        let v = splitmix64(seed);
        out.extend_from_slice(&v.to_le_bytes()[..elem_bytes]);
    }
    out
}

fn eval_host_bufs(
    f: &Function,
    buf_bytes: &[Vec<u8>],
    buf_tys: &[ElemTy],
    scalars: &[i64],
) -> (Vec<i64>, Vec<Vec<u8>>) {
    let mut host_bufs: Vec<Vec<i64>> = buf_bytes
        .iter()
        .zip(buf_tys.iter())
        .map(|(b, &t)| {
            let eb = usize::from(t.bytes());
            b.chunks_exact(eb)
                .map(|c| {
                    let mut arr = [0u8; 8];
                    arr[..eb].copy_from_slice(c);
                    let raw = u64::from_le_bytes(arr);
                    if t == I32 {
                        i64::from(raw as i32)
                    } else {
                        raw as i64
                    }
                })
                .collect()
        })
        .collect();
    let mut oracle = TestOracle;
    let rets = f
        .eval_with_host(scalars, &mut host_bufs, &mut oracle)
        .expect("eval_with_host");
    let out_bytes = host_bufs
        .iter()
        .zip(buf_tys.iter())
        .map(|(vals, &t)| {
            let eb = usize::from(t.bytes());
            let mut b = Vec::with_capacity(vals.len() * eb);
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes()[..eb]);
            }
            b
        })
        .collect();
    (rets, out_bytes)
}

fn check_vec_and_exec(
    tag: &str,
    f: &Function,
    use_opt: bool,
    bufs: &[Vec<u8>],
    buf_tys: &[ElemTy],
    scalars: &[i64],
) -> LoweredFunction {
    let (of, witness) = if use_opt {
        let opt = prove_and_optimize(f, ArchProfile::X86_64Avx2)
            .unwrap_or_else(|e| panic!("{tag} opt: {e:?}"));
        (opt.optimized.func, Some(opt.post_fixpoint.witness))
    } else {
        (f.clone(), None)
    };
    let lf = select_function(&of, witness.as_ref(), None, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("{tag} select: {e:?}"));
    let expect_straight_line = tag == "law3_multi_copy";
    assert!(
        if expect_straight_line {
            lf.primary_class == SelectedClass::VecU8x32 && !lf.has_theta
        } else {
            lf.primary_class.is_vec() && lf.has_theta
        },
        "{tag}: expected {} lowering, got {:?} has_theta={}",
        if expect_straight_line {
            "straight-line VecU8x32"
        } else {
            "vector theta"
        },
        lf.primary_class,
        lf.has_theta
    );
    let obj = compile_x86_64_object(&lf).unwrap_or_else(|e| panic!("{tag} obj: {e:?}"));
    check_lowering(&RvsdgModule::single(of), &obj.witness)
        .unwrap_or_else(|e| panic!("{tag} check_lowering: {e:?}"));

    let (eval_rets, eval_bufs) = eval_host_bufs(f, bufs, buf_tys, scalars);
    let has_scalar_ret = f.return_tys.iter().any(|t| !t.is_mem_token());
    let spec = ExecSpec {
        buf_inputs: bufs.to_vec(),
        scalar_args: scalars.to_vec(),
        primary_out_buf: if has_scalar_ret { None } else { Some(0) },
        ..ExecSpec::default()
    };
    let exe = compile_x86_64_exec_with_hosts(&lf, &spec, &host_stubs())
        .unwrap_or_else(|e| panic!("{tag} exec: {e:?}"));
    let live = run_live_elf_exec(tag, &exe.elf_bytes);
    if has_scalar_ret {
        let got = read_u64(&live) as i64;
        assert_eq!(got, eval_rets[0], "{tag}: scalar ret mismatch");
    } else {
        assert_eq!(live, eval_bufs[0], "{tag}: buf[0] mismatch");
    }
    lf
}

fn build_shifted_single_iv_fn(
    elem_ty: ElemTy,
    dst_alias: u16,
    src_alias: u16,
    src_acc: BufAccess,
) -> Function {
    let (b, root) = B::new(&format!("shifted_single_{elem_ty:?}"));
    let dst = b.buf("dst", MutNoAlias, elem_ty, dst_alias);
    let src = b.buf("src", src_acc, elem_ty, src_alias);
    let d_off = b.param("d_off", U64);
    let s_off = b.param("s_off", U64);
    let count = b.param("count", U64);
    let m0 = b.pn(root, MemToken, Op::MemInit);
    let c0 = b.ci(root, U64, 0);
    let c1 = b.ci(root, U64, 1);

    let pred = b.pn(root, Bool, Op::Cmp(Ult, c0, count));
    let (br0, ba0) = b.br(root, 0, &[MemToken, U64, U64, U64]);
    b.res(br0, vec![ba0[0]]);
    let (br1, ba1) = b.br(root, 1, &[MemToken, U64, U64, U64]);
    let (tb, ta) = b.theta(br1, &[U64, MemToken, U64, U64, U64]);
    let s_idx = b.pn(tb, U64, Op::Add(ta[3], ta[0]));
    let d_idx = b.pn(tb, U64, Op::Add(ta[0], ta[2]));
    let ld = b.pn(
        tb,
        elem_ty,
        Op::Load {
            mem: ta[1],
            buf: src,
            idx: s_idx,
        },
    );
    let st = b.pn(
        tb,
        MemToken,
        Op::Store {
            mem: ta[1],
            buf: dst,
            idx: d_idx,
            val: ld,
        },
    );
    let ni = b.pn(tb, U64, Op::Add(ta[0], c1));
    let ct = b.pn(tb, Bool, Op::Cmp(Ult, ni, ta[4]));
    b.res(tb, vec![ct, ni, st, ta[2], ta[3], ta[4]]);
    let th = b.w_theta(
        br1,
        vec![c0, ba1[0], ba1[1], ba1[2], ba1[3]],
        tb,
        &[U64, MemToken, U64, U64, U64],
    );
    b.res(br1, vec![th[1]]);
    let _g = b.w_gamma(
        root,
        pred,
        vec![m0, d_off, s_off, count],
        vec![br0, br1],
        &[MemToken],
    );
    b.res(root, vec![]);
    b.finish()
}

#[test]
fn law1_shifted_single_iv_u8_i32_u64_live_parity() {
    let mut seed = 0x0400_C101_55AA_0001u64;
    for (elem_ty, counts) in [
        (U8, [0usize, 13, 64, 97]),
        (I32, [0usize, 5, 16, 37]),
        (U64, [0usize, 3, 8, 21]),
    ] {
        let f = build_shifted_single_iv_fn(elem_ty, 0, 1, ReadOnly);
        let eb = usize::from(elem_ty.bytes());
        for count in counts {
            let (d_off, s_off) = (3i64, 5i64);
            let dst = fill_prng(&mut seed, count + 12, eb);
            let src = fill_prng(&mut seed, count + 12, eb);
            check_vec_and_exec(
                &format!("law1_{elem_ty:?}_{count}"),
                &f,
                false,
                &[dst, src],
                &[elem_ty, elem_ty],
                &[d_off, s_off, count as i64],
            );
        }
    }
}

#[test]
fn law2_lockstep_dual_iv_runtime_offsets_and_dual_trip_parity() {
    let src_code = r#"
pub fn copy_subslice(dst: &mut [u8], d_lo: usize, d_hi: usize, src: &[u8], s_lo: usize, s_hi: usize) {
    dst[d_lo..d_hi].copy_from_slice(&src[s_lo..s_hi]);
}
"#;
    let mut f = parse_rust_fn_permissive(src_code).expect("parse");
    normalize_counted_loops(&mut f);
    f.validate().expect("validate");
    let rep = synthesize_guarded_bailout(&f);
    assert_eq!(rep.regime, VerificationRegime::GuardedSafeBailout);
    let gf = rep.guarded_fn.expect("guarded_fn");

    let mut seed = 0x0400_C202_AA55_0002u64;
    for (d_lo, s_lo, len) in [
        (0usize, 0usize, 0usize),
        (3, 7, 13),
        (5, 19, 64),
        (11, 2, 79),
    ] {
        let dst = fill_prng(&mut seed, 128, 1);
        let src = fill_prng(&mut seed, 128, 1);
        let d_hi = d_lo + len;
        let s_hi = s_lo + len;
        check_vec_and_exec(
            &format!("law2_len_{len}"),
            &gf,
            true,
            &[dst, src],
            &[U8, U8],
            &[d_lo as i64, d_hi as i64, s_lo as i64, s_hi as i64],
        );
    }
}

#[test]
fn law3_nested_2deep_bailout_post_host_effect_and_multi_copy_sequence() {
    let mut seed = 0x0400_C303_1234_5678u64;
    // 2-deep post-HostEffect GuardedBailout chain with shifted offset copy.
    let (b, root) = B::new("nested2_bailout");
    let dst = b.buf("dst", MutNoAlias, U8, 0);
    let src = b.buf("src", ReadOnly, U8, 1);
    let key_len = b.param("key_len", U64);
    let out_len = b.param("out_len", U64);
    let m0 = b.pn(root, MemToken, Op::MemInit);
    let c0 = b.ci(root, U64, 0);
    let c1 = b.ci(root, U64, 1);
    let c32 = b.ci(root, U64, 32);
    let c64 = b.ci(root, U64, 64);

    let h0_v = b.pn(
        root,
        U64,
        Op::HostEffect {
            mem: m0,
            op_tag: 101,
            args: vec![key_len],
        },
    );
    let h0_m = b.pn(
        root,
        MemToken,
        Op::HostEffect {
            mem: m0,
            op_tag: 101,
            args: vec![h0_v],
        },
    );
    let g1_pred = b.pn(root, Bool, Op::Cmp(Ne, out_len, c0));
    let (f1, fa1) = b.br(root, 0, &[MemToken, U64, U64]);
    let b1_v = b.pn(
        f1,
        U64,
        Op::HostEffect {
            mem: fa1[0],
            op_tag: GUARDED_BAILOUT_HOST_TAG,
            args: vec![],
        },
    );
    b.res(f1, vec![fa1[0], b1_v]);

    let (ok1, ok1a) = b.br(root, 1, &[MemToken, U64, U64]);
    let g2_pred = b.pn(ok1, Bool, Op::Cmp(Ult, ok1a[1], c64));
    let (f2, fa2) = b.br(ok1, 0, &[MemToken, U64]);
    let b2_v = b.pn(
        f2,
        U64,
        Op::HostEffect {
            mem: fa2[0],
            op_tag: GUARDED_BAILOUT_HOST_TAG,
            args: vec![],
        },
    );
    b.res(f2, vec![fa2[0], b2_v]);

    let (ok2, ok2a) = b.br(ok1, 1, &[MemToken, U64]);
    let (tb, ta) = b.theta(ok2, &[U64, MemToken, U64]);
    let s_idx = b.pn(tb, U64, Op::Add(c32, ta[0]));
    let ld = b.pn(
        tb,
        U8,
        Op::Load {
            mem: ta[1],
            buf: src,
            idx: s_idx,
        },
    );
    let st = b.pn(
        tb,
        MemToken,
        Op::Store {
            mem: ta[1],
            buf: dst,
            idx: ta[0],
            val: ld,
        },
    );
    let ni = b.pn(tb, U64, Op::Add(ta[0], c1));
    let ct = b.pn(tb, Bool, Op::Cmp(Ult, ni, ta[2]));
    b.res(tb, vec![ct, ni, st, ta[2]]);
    let th = b.w_theta(ok2, vec![c0, ok2a[0], ok2a[1]], tb, &[U64, MemToken, U64]);
    b.res(ok2, vec![th[1], h0_v]);
    let g2 = b.w_gamma(
        ok1,
        g2_pred,
        vec![ok1a[0], ok1a[2]],
        vec![f2, ok2],
        &[MemToken, U64],
    );
    b.res(ok1, g2);
    let g1 = b.w_gamma(
        root,
        g1_pred,
        vec![h0_m, key_len, out_len],
        vec![f1, ok1],
        &[MemToken, U64],
    );
    b.0.borrow_mut().return_tys = vec![U64];
    b.res(root, vec![g1[1]]);
    let f = b.finish();
    f.validate().expect("validate nested2");

    // Fast path + both 0xBA11 bailout arms.
    for (kl, ol) in [(48i64, 32i64), (48, 0), (96, 32)] {
        let dst_b = fill_prng(&mut seed, 64, 1);
        let src_b = fill_prng(&mut seed, 128, 1);
        check_vec_and_exec(
            &format!("law3_nested2_{kl}_{ol}"),
            &f,
            false,
            &[dst_b, src_b],
            &[U8, U8],
            &[kl, ol],
        );
    }

    // Sequential multi-loop copy with `tmp[0] &= 0x1f` between 0..48 and 48..96.
    let multi_src = r#"
pub fn multi_copy(out: &mut [u8; 48], out2: &mut [u8; 48], bytes: &[u8; 96]) -> u8 {
    out.copy_from_slice(&bytes[0..48]);
    out[0] &= 0x1f;
    out2.copy_from_slice(&bytes[48..96]);
    out[0] ^ out2[0]
}
"#;
    let mut mf = parse_rust_fn_permissive(multi_src).expect("parse multi");
    normalize_counted_loops(&mut mf);
    mf.validate().expect("validate multi");
    let b0 = fill_prng(&mut seed, 48, 1);
    let b1 = fill_prng(&mut seed, 48, 1);
    let b2 = fill_prng(&mut seed, 96, 1);
    check_vec_and_exec(
        "law3_multi_copy",
        &mf,
        true,
        &[b0, b1, b2],
        &[U8, U8, U8],
        &[],
    );
}

#[test]
fn law4_cold_scalar_mem_and_16node_dag_expr_tracker() {
    let (b, root) = B::new("cold_16node_dag");
    let dst = b.buf("dst", MutNoAlias, U8, 0);
    let src = b.buf("src", ReadOnly, U8, 1);
    let state = b.buf("state", MutNoAlias, U64, 2);
    let k0 = b.param("k0", U64);
    let k1 = b.param("k1", U64);
    let n = b.param("n", U64);
    let m0 = b.pn(root, MemToken, Op::MemInit);
    let c0 = b.ci(root, U64, 0);
    let c1 = b.ci(root, U64, 1);

    // 16-node pure DAG before loop + cold Load/Store on disjoint `state` buffer.
    let s0 = b.pn(
        root,
        U64,
        Op::Load {
            mem: m0,
            buf: state,
            idx: c0,
        },
    );
    let mut cur = b.pn(root, U64, Op::BitXor(s0, k0));
    for step in 0..16u64 {
        let sc = b.ci(root, U64, (step * 0x9E37 + 3) as i64);
        let rhs = if step % 2 == 0 { k1 } else { sc };
        let op = match step % 4 {
            0 => Op::Add(cur, rhs),
            1 => Op::BitXor(cur, rhs),
            2 => Op::BitOr(cur, sc),
            _ => Op::Sub(cur, sc),
        };
        cur = b.pn(root, U64, op);
    }
    let pre_st = b.pn(
        root,
        MemToken,
        Op::Store {
            mem: m0,
            buf: state,
            idx: c1,
            val: cur,
        },
    );

    let (tb, ta) = b.theta(root, &[U64, MemToken, U64]);
    let ld = b.pn(
        tb,
        U8,
        Op::Load {
            mem: ta[1],
            buf: src,
            idx: ta[0],
        },
    );
    let st = b.pn(
        tb,
        MemToken,
        Op::Store {
            mem: ta[1],
            buf: dst,
            idx: ta[0],
            val: ld,
        },
    );
    let ni = b.pn(tb, U64, Op::Add(ta[0], c1));
    let ct = b.pn(tb, Bool, Op::Cmp(Ult, ni, ta[2]));
    b.res(tb, vec![ct, ni, st, ta[2]]);
    let th = b.w_theta(root, vec![c0, pre_st, n], tb, &[U64, MemToken, U64]);

    let s1 = b.pn(
        root,
        U64,
        Op::Load {
            mem: th[1],
            buf: state,
            idx: c1,
        },
    );
    let fin = b.pn(root, U64, Op::BitXor(s1, cur));
    let _post_st = b.pn(
        root,
        MemToken,
        Op::Store {
            mem: th[1],
            buf: state,
            idx: c0,
            val: fin,
        },
    );
    b.0.borrow_mut().return_tys = vec![U64];
    b.res(root, vec![fin]);
    let f = b.finish();
    f.validate().expect("validate 16node");

    let mut seed = 0x0400_C404_FEED_FACEu64;
    let dst_b = fill_prng(&mut seed, 48, 1);
    let src_b = fill_prng(&mut seed, 48, 1);
    let state_b = fill_prng(&mut seed, 4, 8);
    check_vec_and_exec(
        "law4_16node",
        &f,
        false,
        &[dst_b, src_b, state_b],
        &[U8, U8, U64],
        &[0x1234_5678, 0x9ABC_DEF0, 39],
    );

    // 16-byte deferred-Load tail assembly (MutNoAlias scratch) + store-barrier safety.
    let (bt, rt) = B::new("tail_16b_deferred_and_barrier");
    let t_dst = bt.buf("dst", MutNoAlias, U8, 0);
    let t_src = bt.buf("src", ReadOnly, U8, 1);
    let t_len = bt.param("n", U64);
    let tm0 = bt.pn(rt, MemToken, Op::MemInit);
    let tc0 = bt.ci(rt, U64, 0);
    let tc1 = bt.ci(rt, U64, 1);
    let (ttb, tta) = bt.theta(rt, &[U64, MemToken, U64]);
    let tld = bt.pn(
        ttb,
        U8,
        Op::Load {
            mem: tta[1],
            buf: t_src,
            idx: tta[0],
        },
    );
    let tst = bt.pn(
        ttb,
        MemToken,
        Op::Store {
            mem: tta[1],
            buf: t_dst,
            idx: tta[0],
            val: tld,
        },
    );
    let tni = bt.pn(ttb, U64, Op::Add(tta[0], tc1));
    let tct = bt.pn(ttb, Bool, Op::Cmp(Ult, tni, tta[2]));
    bt.res(ttb, vec![tct, tni, tst, tta[2]]);
    let tth = bt.w_theta(rt, vec![tc0, tm0, t_len], ttb, &[U64, MemToken, U64]);

    let mut acc = tc0;
    for byte_i in 0..16u64 {
        let idx = bt.ci(rt, U64, byte_i as i64);
        let bval = bt.pn(
            rt,
            U8,
            Op::Load {
                mem: tth[1],
                buf: t_dst,
                idx,
            },
        );
        let ext = bt.pn(
            rt,
            U64,
            Op::Cast {
                val: bval,
                to: U64,
                signed: false,
            },
        );
        let sh = bt.ci(rt, ElemTy::U32, ((7 - (byte_i % 8)) * 8) as i64);
        let shifted = bt.pn(rt, U64, Op::Shl(ext, sh));
        acc = if byte_i < 8 {
            bt.pn(rt, U64, Op::BitOr(acc, shifted))
        } else {
            bt.pn(rt, U64, Op::BitXor(acc, shifted))
        };
    }
    bt.0.borrow_mut().return_tys = vec![U64];
    bt.res(rt, vec![acc]);
    let f_tail = bt.finish();
    f_tail.validate().expect("validate tail 16b");

    let mut seed2 = 0xDEAD_BEEF_1616_1616u64;
    let dst_a = fill_prng(&mut seed2, 32, 1);
    let src_a = fill_prng(&mut seed2, 32, 1);
    let dst_b2 = fill_prng(&mut seed2, 32, 1);
    let src_b2 = fill_prng(&mut seed2, 32, 1);
    check_vec_and_exec(
        "law4_tail_16b_a",
        &f_tail,
        false,
        &[dst_a.clone(), src_a.clone()],
        &[U8, U8],
        &[16],
    );
    check_vec_and_exec(
        "law4_tail_16b_b",
        &f_tail,
        false,
        &[dst_b2.clone(), src_b2.clone()],
        &[U8, U8],
        &[16],
    );
    let (ret_a, _) = eval_host_bufs(&f_tail, &[dst_a, src_a], &[U8, U8], &[16]);
    let (ret_b, _) = eval_host_bufs(&f_tail, &[dst_b2, src_b2], &[U8, U8], &[16]);
    assert_ne!(
        ret_a[0], ret_b[0],
        "counterfactual tail 16b inputs must differ"
    );

    // Store-barrier counterfactual: a Load BEFORE a Store on the same slot MUST NOT be deferred past the Store.
    let (bb, rb) = B::new("tail_load_before_store_barrier");
    let b_dst = bb.buf("dst", MutNoAlias, U8, 0);
    let b_src = bb.buf("src", ReadOnly, U8, 1);
    let b_len = bb.param("n", U64);
    let bm0 = bb.pn(rb, MemToken, Op::MemInit);
    let bc0 = bb.ci(rb, U64, 0);
    let bc1 = bb.ci(rb, U64, 1);
    let bc_sentinel = bb.ci(rb, U8, 0xA5);
    let (btb, bta) = bb.theta(rb, &[U64, MemToken, U64]);
    let bld = bb.pn(
        btb,
        U8,
        Op::Load {
            mem: bta[1],
            buf: b_src,
            idx: bta[0],
        },
    );
    let bst = bb.pn(
        btb,
        MemToken,
        Op::Store {
            mem: bta[1],
            buf: b_dst,
            idx: bta[0],
            val: bld,
        },
    );
    let bni = bb.pn(btb, U64, Op::Add(bta[0], bc1));
    let bct = bb.pn(btb, Bool, Op::Cmp(Ult, bni, bta[2]));
    bb.res(btb, vec![bct, bni, bst, bta[2]]);
    let bth = bb.w_theta(rb, vec![bc0, bm0, b_len], btb, &[U64, MemToken, U64]);
    let old_b0 = bb.pn(
        rb,
        U8,
        Op::Load {
            mem: bth[1],
            buf: b_dst,
            idx: bc0,
        },
    );
    let _ow = bb.pn(
        rb,
        MemToken,
        Op::Store {
            mem: bth[1],
            buf: b_dst,
            idx: bc0,
            val: bc_sentinel,
        },
    );
    let old_u64 = bb.pn(
        rb,
        U64,
        Op::Cast {
            val: old_b0,
            to: U64,
            signed: false,
        },
    );
    bb.0.borrow_mut().return_tys = vec![U64];
    bb.res(rb, vec![old_u64]);
    let f_bar = bb.finish();
    f_bar.validate().expect("validate store barrier");

    let mut bar_src = fill_prng(&mut seed2, 32, 1);
    bar_src[0] = 0x3C;
    let bar_dst = vec![0u8; 32];
    check_vec_and_exec(
        "law4_store_barrier",
        &f_bar,
        false,
        &[bar_dst.clone(), bar_src.clone()],
        &[U8, U8],
        &[32],
    );
    let (bar_ret, _) = eval_host_bufs(&f_bar, &[bar_dst, bar_src], &[U8, U8], &[32]);
    assert_eq!(bar_ret[0], 0x3C);
    assert_ne!(bar_ret[0], 0xA5);
}

#[test]
fn law5_shifted_aliasing_and_cold_aliasing_knockouts() {
    // Knockout 1: Same `alias_group` between shifted Store and Load MUST fail vector selection.
    let f_same_group = build_shifted_single_iv_fn(U64, 0, 0, ReadOnly);
    let rm = packed_base_reg_map(&f_same_group, ArchProfile::X86_64Avx2).expect("rm");
    assert!(
        collect_packed_simd_candidates(
            &f_same_group,
            None,
            &rm,
            ArchProfile::X86_64Avx2,
            TargetCpu::Zen2,
            &DEFAULT_LOOP_SELECTOR_ORDER,
        )
        .is_empty(),
        "same alias_group shifted Load/Store MUST NOT vectorize"
    );

    // Knockout 2: Shifted Store on `ReadOnly` buffer MUST fail vector selection.
    let (b_ro, r_ro) = B::new("shifted_ro_store");
    let dst_ro = b_ro.buf("dst", ReadOnly, U64, 0);
    let src_ro = b_ro.buf("src", ReadOnly, U64, 1);
    let off = b_ro.param("off", U64);
    let n = b_ro.param("n", U64);
    let m0 = b_ro.pn(r_ro, MemToken, Op::MemInit);
    let c0 = b_ro.ci(r_ro, U64, 0);
    let c1 = b_ro.ci(r_ro, U64, 1);
    let (tb, ta) = b_ro.theta(r_ro, &[U64, MemToken, U64, U64]);
    let d_idx = b_ro.pn(tb, U64, Op::Add(ta[2], ta[0]));
    let ld = b_ro.pn(
        tb,
        U64,
        Op::Load {
            mem: ta[1],
            buf: src_ro,
            idx: ta[0],
        },
    );
    let st = b_ro.pn(
        tb,
        MemToken,
        Op::Store {
            mem: ta[1],
            buf: dst_ro,
            idx: d_idx,
            val: ld,
        },
    );
    let ni = b_ro.pn(tb, U64, Op::Add(ta[0], c1));
    let ct = b_ro.pn(tb, Bool, Op::Cmp(Ult, ni, ta[3]));
    b_ro.res(tb, vec![ct, ni, st, ta[2], ta[3]]);
    let _ = b_ro.w_theta(r_ro, vec![c0, m0, off, n], tb, &[U64, MemToken, U64, U64]);
    b_ro.res(r_ro, vec![]);
    let f_ro = b_ro.finish();
    let rm_ro = packed_base_reg_map(&f_ro, ArchProfile::X86_64Avx2).expect("rm_ro");
    assert!(
        collect_packed_simd_candidates(
            &f_ro,
            None,
            &rm_ro,
            ArchProfile::X86_64Avx2,
            TargetCpu::Zen2,
            &DEFAULT_LOOP_SELECTOR_ORDER,
        )
        .is_empty(),
        "ReadOnly shifted Store MUST NOT vectorize"
    );

    // Knockout 3: Cold `Store` sharing `alias_group` with another buffer (vector-loop `Store`) MUST NOT vectorize.
    let (bc, rc) = B::new("cold_aliased_store");
    let dst0 = bc.buf("dst0", MutNoAlias, U64, 0);
    let src0 = bc.buf("src0", ReadOnly, U64, 1);
    let dst_alias = bc.buf("dst_alias", MutNoAlias, U64, 0);
    let n_c = bc.param("n", U64);
    let m_c = bc.pn(rc, MemToken, Op::MemInit);
    let c0_c = bc.ci(rc, U64, 0);
    let c1_c = bc.ci(rc, U64, 1);
    let c7_c = bc.ci(rc, U64, 7);
    let (tb_c, ta_c) = bc.theta(rc, &[U64, MemToken, U64]);
    let ld_c = bc.pn(
        tb_c,
        U64,
        Op::Load {
            mem: ta_c[1],
            buf: src0,
            idx: ta_c[0],
        },
    );
    let st_c = bc.pn(
        tb_c,
        MemToken,
        Op::Store {
            mem: ta_c[1],
            buf: dst0,
            idx: ta_c[0],
            val: ld_c,
        },
    );
    let ni_c = bc.pn(tb_c, U64, Op::Add(ta_c[0], c1_c));
    let ct_c = bc.pn(tb_c, Bool, Op::Cmp(Ult, ni_c, ta_c[2]));
    bc.res(tb_c, vec![ct_c, ni_c, st_c, ta_c[2]]);
    let th_c = bc.w_theta(rc, vec![c0_c, m_c, n_c], tb_c, &[U64, MemToken, U64]);
    let _bad_st = bc.pn(
        rc,
        MemToken,
        Op::Store {
            mem: th_c[1],
            buf: dst_alias,
            idx: c0_c,
            val: c7_c,
        },
    );
    bc.res(rc, vec![]);
    let f_ca = bc.finish();
    let rm_ca = packed_base_reg_map(&f_ca, ArchProfile::X86_64Avx2).expect("rm_ca");
    assert!(
        collect_packed_simd_candidates(
            &f_ca,
            None,
            &rm_ca,
            ArchProfile::X86_64Avx2,
            TargetCpu::Zen2,
            &DEFAULT_LOOP_SELECTOR_ORDER,
        )
        .is_empty(),
        "cold Store sharing alias_group with vector-loop Store MUST NOT vectorize"
    );
}
