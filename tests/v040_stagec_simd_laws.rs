//! Wave `v0.4.0` Stage-C Lane C3 SIMD outer-`HostEffect` / outer-`Gamma` laws:
//! - Law 1: `GuardedBailout` + pre-loop `HostEffect`s + pure-passthrough `Gamma`s +
//!   widening `U8 -> I64` `Theta` + post-loop `HostEffect` (live `ET_EXEC` parity + bailout).
//! - Law 2: Direct `Theta` sandwiched between pure non-passthrough conditional `Op::Gamma`s
//!   and `HostEffect`s (both branches verified with SplitMix64 counterfactual parity).
//! - Law 3: Negative knockouts for aliased outer-`Gamma` buffer stores & impure `Theta` body.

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
    ExecHostStub, ExecSpec, LoweredFunction, compile_function_x86_64,
    compile_x86_64_exec_with_hosts, select_function,
};
use zero::ir::BufAccess::{LookupTable, MutNoAlias, ReadOnly};
use zero::ir::CmpKind::{Lt, Ne, Ule, Ult};
use zero::ir::ElemTy::{Bool, I64, MemToken, Ptr, U8, U32, U64};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, ElemTy, Function, HostOracle, NodeId, ObligationKind,
    RegionId, RegionKind, RvsdgModule, ValueDomain,
};
use zero::opt::{GUARDED_BAILOUT_HOST_TAG, prove_and_optimize};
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
        self.0
            .borrow_mut()
            .push_node(r, ty, zero::ir::Op::ConstInt(v))
    }

    fn pn(&self, r: RegionId, ty: ElemTy, op: zero::ir::Op) -> NodeId {
        self.0.borrow_mut().push_node(r, ty, op)
    }

    fn res(&self, r: RegionId, out: Vec<NodeId>) {
        self.0.borrow_mut().set_results(r, out);
    }

    fn param(&self, name: &str, ty: ElemTy) -> NodeId {
        self.0.borrow_mut().add_param(name, ty, ValueDomain::top())
    }

    fn br(&self, p: RegionId, br_idx: usize, tys: &[ElemTy]) -> (RegionId, Vec<NodeId>) {
        let mut f = self.0.borrow_mut();
        let kind = RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: br_idx,
        };
        let br = f.new_region(p, kind);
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
            .map(|i| self.pn(p, out_tys[i], zero::ir::Op::Project { owner, index: i }))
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
            zero::ir::Op::Gamma {
                pred,
                inputs,
                branches: branches.clone(),
                output_tys: out_tys.to_vec(),
            },
        );
        {
            let mut f = self.0.borrow_mut();
            for (idx, br) in branches.into_iter().enumerate() {
                f.regions[br].kind = RegionKind::GammaBranch {
                    gamma_node: gn,
                    branch_idx: idx,
                };
            }
        }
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
            zero::ir::Op::Theta {
                inputs,
                body,
                output_tys: out_tys.to_vec(),
            },
        );
        self.0.borrow_mut().regions[body].kind = RegionKind::ThetaBody { theta_node: th };
        self.projs(p, th, out_tys)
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

    fn passthrough_gamma(&self, p: RegionId, pred: NodeId, mem: NodeId) -> NodeId {
        let (g0, ga0) = self.br(p, 0, &[MemToken]);
        self.res(g0, vec![ga0[0]]);
        let (g1, ga1) = self.br(p, 1, &[MemToken]);
        self.res(g1, vec![ga1[0]]);
        self.w_gamma(p, pred, vec![mem], vec![g0, g1], &[MemToken])[0]
    }
}

struct StageCOracle {
    pre_val: i64,
    post_tag_mul: i64,
}

impl HostOracle for StageCOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        match op_tag {
            101 => self.pre_val,
            102 => args.first().copied().unwrap_or(0).wrapping_add(1),
            103 => self.post_tag_mul,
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

fn host_stubs(pre_val: i64, post_tag_mul: i64) -> Vec<ExecHostStub> {
    vec![
        ExecHostStub {
            op_tag: 101,
            code: mov_rax_imm64_ret(pre_val),
        },
        ExecHostStub {
            op_tag: 102,
            code: vec![0x48, 0x8D, 0x47, 0x01, 0xC3],
        },
        ExecHostStub {
            op_tag: 103,
            code: mov_rax_imm64_ret(post_tag_mul),
        },
        ExecHostStub {
            op_tag: GUARDED_BAILOUT_HOST_TAG,
            code: mov_rax_imm64_ret(0xBA11),
        },
    ]
}

fn eval_host_bufs(
    f: &Function,
    buf_bytes: &[Vec<u8>],
    buf_tys: &[ElemTy],
    scalars: &[i64],
    oracle: &mut dyn HostOracle,
) -> (Vec<i64>, Vec<Vec<i64>>) {
    let mut host_bufs: Vec<Vec<i64>> = buf_bytes
        .iter()
        .zip(buf_tys.iter())
        .map(|(b, &t)| {
            let eb = usize::from(t.bytes());
            b.chunks_exact(eb)
                .map(|ch| {
                    let mut raw = [0u8; 8];
                    raw[..eb].copy_from_slice(ch);
                    t.cast_i64(u64::from_le_bytes(raw) as i64)
                })
                .collect()
        })
        .collect();
    let ret = f
        .eval_with_host(scalars, &mut host_bufs, oracle)
        .expect("eval_with_host");
    (ret, host_bufs)
}

fn host_i64_to_bytes(vals: &[i64], ty: ElemTy) -> Vec<u8> {
    let eb = usize::from(ty.bytes());
    let mut out = Vec::with_capacity(vals.len() * eb);
    for &v in vals {
        out.extend_from_slice(&(v as u64).to_le_bytes()[..eb]);
    }
    out
}

fn fill_prng(mut seed: u64, count: usize, elem_bytes: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * elem_bytes);
    for _ in 0..count {
        let v = splitmix64(&mut seed);
        out.extend_from_slice(&v.to_le_bytes()[..elem_bytes]);
    }
    out
}

fn check_vec_tcb(f: &Function, use_opt: bool) -> LoweredFunction {
    let (of, witness, reg_map) = if use_opt {
        let opt = prove_and_optimize(f, ArchProfile::X86_64Avx2).expect("prove_and_optimize");
        (
            opt.optimized.func,
            Some(opt.post_fixpoint.witness),
            Some(opt.reg_map),
        )
    } else {
        (f.clone(), None, None)
    };
    let lf = select_function(
        &of,
        witness.as_ref(),
        reg_map.as_ref(),
        ArchProfile::X86_64Avx2,
    )
    .expect("select_function");
    assert!(
        lf.primary_class.is_vec(),
        "expected vector class for {}, got {:?}",
        f.name,
        lf.primary_class
    );
    let obj = compile_function_x86_64(
        &of,
        witness.as_ref(),
        reg_map.as_ref(),
        ArchProfile::X86_64Avx2,
    )
    .expect("compile");
    check_lowering(&RvsdgModule::single(of), &obj.witness).expect("TCB check_lowering");
    lf
}

fn run_exec(
    lf: &LoweredFunction,
    tag: &str,
    bufs: Vec<Vec<u8>>,
    params: &[i64],
    dump_buf: Option<u8>,
    stubs: &[ExecHostStub],
) -> Vec<u8> {
    let spec = ExecSpec {
        buf_inputs: bufs,
        scalar_args: params.to_vec(),
        primary_out_buf: dump_buf,
        ..ExecSpec::default()
    };
    let exe = compile_x86_64_exec_with_hosts(lf, &spec, stubs).expect("compile exec");
    run_live_elf_exec(tag, &exe.elf_bytes)
}

fn build_bailout_passthrough_widening(impure_theta: bool) -> Function {
    let (b, root) = B::new("stagec_bailout_passthrough_widen");
    b.0.borrow_mut().return_tys = vec![I64];
    let src = b.buf("src", ReadOnly, U8, 0);
    let dst = b.buf("dst", MutNoAlias, I64, 1);
    let m0 = b.pn(root, MemToken, zero::ir::Op::MemInit);
    let len_s = b.pn(root, U64, zero::ir::Op::SliceLen(src));
    let len_d = b.pn(root, U64, zero::ir::Op::SliceLen(dst));
    let guard = b.pn(root, Bool, zero::ir::Op::Cmp(Ule, len_s, len_d));

    let (br_fail, fa) = b.br(root, 0, &[MemToken]);
    let bail = b.pn(
        br_fail,
        I64,
        zero::ir::Op::HostEffect {
            mem: fa[0],
            op_tag: GUARDED_BAILOUT_HOST_TAG,
            args: vec![],
        },
    );
    b.res(br_fail, vec![bail]);

    let (br_ok, oa) = b.br(root, 1, &[MemToken]);
    let h1 = b.pn(
        br_ok,
        I64,
        zero::ir::Op::HostEffect {
            mem: oa[0],
            op_tag: 101,
            args: vec![],
        },
    );
    let m1 = b.pn(
        br_ok,
        MemToken,
        zero::ir::Op::HostEffect {
            mem: oa[0],
            op_tag: 101,
            args: vec![h1],
        },
    );
    let p1 = b.pn(br_ok, Bool, zero::ir::Op::Cmp(Ne, h1, b.ci(br_ok, I64, 0)));
    let m2 = b.passthrough_gamma(br_ok, p1, m1);
    let h2 = b.pn(
        br_ok,
        I64,
        zero::ir::Op::HostEffect {
            mem: m2,
            op_tag: 102,
            args: vec![h1],
        },
    );
    let m3 = b.pn(
        br_ok,
        MemToken,
        zero::ir::Op::HostEffect {
            mem: m2,
            op_tag: 102,
            args: vec![h2],
        },
    );
    let p2 = b.pn(br_ok, Bool, zero::ir::Op::Cmp(Ne, h2, b.ci(br_ok, I64, 0)));
    let m4 = b.passthrough_gamma(br_ok, p2, m3);
    let m5 = b.pn(
        br_ok,
        MemToken,
        zero::ir::Op::SafetyAssert {
            mem: m4,
            cond: b.ci(br_ok, Bool, 1),
            kind: ObligationKind::BufferBounds { buf: dst, k: 0 },
        },
    );
    let n_s = b.pn(br_ok, U64, zero::ir::Op::SliceLen(src));
    let z0 = b.ci(br_ok, U64, 0);
    let nz = b.pn(br_ok, Bool, zero::ir::Op::Cmp(Ult, z0, n_s));
    let loop_pred = b.pn(br_ok, Bool, zero::ir::Op::BitAnd(nz, nz));

    let (ebr0, ea0) = b.br(br_ok, 0, &[MemToken]);
    b.res(ebr0, vec![ea0[0]]);
    let (ebr1, ea1) = b.br(br_ok, 1, &[MemToken]);
    let (tb, ta) = b.theta(ebr1, &[U64, MemToken]);
    let lv = b.pn(
        tb,
        U8,
        zero::ir::Op::Load {
            mem: ta[1],
            buf: src,
            idx: ta[0],
        },
    );
    let cv = b.pn(
        tb,
        I64,
        zero::ir::Op::Cast {
            val: lv,
            to: I64,
            signed: true,
        },
    );
    let mut mem_step = ta[1];
    if impure_theta {
        mem_step = b.pn(
            tb,
            MemToken,
            zero::ir::Op::HostEffect {
                mem: mem_step,
                op_tag: 101,
                args: vec![],
            },
        );
    }
    let ms = b.pn(
        tb,
        MemToken,
        zero::ir::Op::Store {
            mem: mem_step,
            buf: dst,
            idx: ta[0],
            val: cv,
        },
    );
    let ni = b.pn(tb, U64, zero::ir::Op::Add(ta[0], b.ci(tb, U64, 1)));
    let ct = b.pn(tb, Bool, zero::ir::Op::Cmp(Ult, ni, n_s));
    b.res(tb, vec![ct, ni, ms]);
    let th_out = b.w_theta(ebr1, vec![b.ci(ebr1, U64, 0), ea1[0]], tb, &[U64, MemToken]);
    b.res(ebr1, vec![th_out[1]]);

    let skip_mem = b.w_gamma(br_ok, loop_pred, vec![m5], vec![ebr0, ebr1], &[MemToken])[0];
    let dst_ptr = b.pn(br_ok, Ptr, zero::ir::Op::BufPtr(dst));
    let h3 = b.pn(
        br_ok,
        I64,
        zero::ir::Op::HostEffect {
            mem: skip_mem,
            op_tag: 103,
            args: vec![dst_ptr],
        },
    );
    b.res(br_ok, vec![h3]);

    let out = b.w_gamma(root, guard, vec![m0], vec![br_fail, br_ok], &[I64])[0];
    b.res(root, vec![out]);
    b.finish()
}

#[test]
fn law1_outer_bailout_passthrough_gammas_widening_theta_live_parity() {
    let f = build_bailout_passthrough_widening(false);
    let lf = check_vec_tcb(&f, true);

    // Bailout counterfactual: len(src) > len(dst) must leave dst untouched and return 0xBA11.
    let src_fail = fill_prng(0x1111, 17, 1);
    let dst_fail = fill_prng(0x2222, 8, 8);
    let stubs = host_stubs(42, 777);
    let got_fail_dst = run_exec(
        &lf,
        "law1_bail_dst",
        vec![src_fail.clone(), dst_fail.clone()],
        &[],
        Some(1),
        &stubs,
    );
    assert_eq!(got_fail_dst, dst_fail, "bailout must preserve dst");
    let got_fail_ret = read_u64(&run_exec(
        &lf,
        "law1_bail_ret",
        vec![src_fail, dst_fail],
        &[],
        None,
        &stubs,
    ));
    assert_eq!(got_fail_ret, 0xBA11);

    // Passing counterfactual across lengths: widening U8 -> I64 + post-loop HostEffect ret.
    for &n in &[0usize, 1, 7, 8, 15, 16, 33] {
        let s1 = fill_prng(0xA001 ^ (n as u64), n, 1);
        let s2 = fill_prng(0xB002 ^ (n as u64), n, 1);
        let d_init = vec![0xCCu8; n.max(1) * 8];
        let mut oracle = StageCOracle {
            pre_val: 42,
            post_tag_mul: 777,
        };
        let (ev_ret, hbufs1) = eval_host_bufs(
            &f,
            &[s1.clone(), d_init.clone()],
            &[U8, I64],
            &[],
            &mut oracle,
        );
        let expected1 = host_i64_to_bytes(&hbufs1[1], I64);
        if n == 0 {
            assert_eq!(expected1, d_init, "law1 eval empty-skip n=0");
            continue;
        }
        let got1 = run_exec(
            &lf,
            &format!("law1_ok1_{n}"),
            vec![s1.clone(), d_init.clone()],
            &[],
            Some(1),
            &stubs,
        );
        assert_eq!(got1, expected1, "law1 parity n={n}");

        let got1_ret = read_u64(&run_exec(
            &lf,
            &format!("law1_ok1_ret_{n}"),
            vec![s1, d_init.clone()],
            &[],
            None,
            &stubs,
        ));
        assert_eq!(got1_ret, ev_ret[0] as u64, "law1 ret parity n={n}");

        let got2 = run_exec(
            &lf,
            &format!("law1_ok2_{n}"),
            vec![s2, d_init],
            &[],
            Some(1),
            &stubs,
        );
        if n > 0 {
            assert_ne!(got1, got2, "SplitMix64 counterfactual n={n}");
        }
    }
}

fn build_pure_outer_gamma_sandwiched_theta(
    outer_gamma_buf_access: BufAccess,
    outer_gamma_alias_group: u16,
    with_aliased_store: bool,
) -> Function {
    let (b, root) = B::new("stagec_pure_outer_gamma_theta");
    b.0.borrow_mut().return_tys = vec![U64];
    let flag = b.param("flag", U64);
    let src = b.buf("src", ReadOnly, U64, 0);
    let dst = b.buf("dst", MutNoAlias, U64, 1);
    let aux_g = if with_aliased_store {
        b.buf("aux", outer_gamma_buf_access, U64, outer_gamma_alias_group)
    } else {
        dst
    };
    let m0 = b.pn(root, MemToken, zero::ir::Op::MemInit);
    let h_pre = b.pn(
        root,
        I64,
        zero::ir::Op::HostEffect {
            mem: m0,
            op_tag: 101,
            args: vec![],
        },
    );
    let m1 = b.pn(
        root,
        MemToken,
        zero::ir::Op::HostEffect {
            mem: m0,
            op_tag: 101,
            args: vec![h_pre],
        },
    );
    let cond_nz = b.pn(root, Bool, zero::ir::Op::Cmp(Ne, flag, b.ci(root, U64, 0)));
    // Pre-loop pure non-passthrough Gamma computing a dynamic scalar bias feeding the Theta body.
    let (gb0, gba0) = b.br(root, 0, &[MemToken, I64]);
    let v0 = b.pn(
        gb0,
        U64,
        zero::ir::Op::Cast {
            val: gba0[1],
            to: U64,
            signed: false,
        },
    );
    let m_gb0 = if with_aliased_store {
        b.pn(
            gb0,
            MemToken,
            zero::ir::Op::Store {
                mem: gba0[0],
                buf: aux_g,
                idx: b.ci(gb0, U64, 0),
                val: v0,
            },
        )
    } else {
        gba0[0]
    };
    b.res(gb0, vec![m_gb0, v0]);

    let (gb1, gba1) = b.br(root, 1, &[MemToken, I64]);
    let v1 = b.pn(
        gb1,
        U64,
        zero::ir::Op::Add(
            b.pn(
                gb1,
                U64,
                zero::ir::Op::Cast {
                    val: gba1[1],
                    to: U64,
                    signed: false,
                },
            ),
            b.ci(gb1, U64, 0x55),
        ),
    );
    b.res(gb1, vec![gba1[0], v1]);

    let pre_g = b.w_gamma(
        root,
        cond_nz,
        vec![m1, h_pre],
        vec![gb0, gb1],
        &[MemToken, U64],
    );

    let len_s = b.pn(root, U64, zero::ir::Op::SliceLen(src));
    let len_d = b.pn(root, U64, zero::ir::Op::SliceLen(dst));
    let lim = b.pn(root, U64, zero::ir::Op::Min(len_s, len_d));
    let z0 = b.ci(root, U64, 0);
    let (tb, ta) = b.theta(root, &[U64, MemToken]);
    let x = b.pn(
        tb,
        U64,
        zero::ir::Op::Load {
            mem: ta[1],
            buf: src,
            idx: ta[0],
        },
    );
    let y = b.pn(tb, U64, zero::ir::Op::BitXor(x, pre_g[1]));
    let ms = b.pn(
        tb,
        MemToken,
        zero::ir::Op::Store {
            mem: ta[1],
            buf: dst,
            idx: ta[0],
            val: y,
        },
    );
    let ni = b.pn(tb, U64, zero::ir::Op::Add(ta[0], b.ci(tb, U64, 1)));
    let ct = b.pn(tb, Bool, zero::ir::Op::Cmp(Ult, ni, lim));
    b.res(tb, vec![ct, ni, ms]);
    let th = b.w_theta(root, vec![z0, pre_g[0]], tb, &[U64, MemToken]);

    // Post-loop pure non-passthrough Gamma computing return adjustment.
    let (pb0, _pba0) = b.br(root, 0, &[MemToken]);
    b.res(pb0, vec![b.ci(pb0, U64, 0x10)]);
    let (pb1, _pba1) = b.br(root, 1, &[MemToken]);
    b.res(pb1, vec![b.ci(pb1, U64, 0x20)]);
    let post_g = b.w_gamma(root, cond_nz, vec![th[1]], vec![pb0, pb1], &[U64]);
    let ret = b.pn(root, U64, zero::ir::Op::Add(pre_g[1], post_g[0]));
    b.res(root, vec![ret]);
    b.finish()
}

#[test]
fn law2_direct_theta_between_pure_non_passthrough_gammas_live_parity() {
    let f = build_pure_outer_gamma_sandwiched_theta(MutNoAlias, 2, false);
    let lf = check_vec_tcb(&f, false);
    let stubs = host_stubs(0x1234, 1);

    for &n in &[1usize, 7, 8, 15, 16, 33] {
        for &flag in &[0u64, 1u64] {
            let s1 = fill_prng(0x3001 ^ (n as u64) ^ flag, n, 8);
            let s2 = fill_prng(0x4002 ^ (n as u64) ^ flag, n, 8);
            let d0 = vec![0u8; n * 8];
            let mut oracle = StageCOracle {
                pre_val: 0x1234,
                post_tag_mul: 1,
            };
            let (ev_ret, ev_bufs) = eval_host_bufs(
                &f,
                &[s1.clone(), d0.clone()],
                &[U64, U64],
                &[flag as i64],
                &mut oracle,
            );
            let expected_buf = host_i64_to_bytes(&ev_bufs[1], U64);
            let got_buf = run_exec(
                &lf,
                &format!("law2_b_{n}_{flag}"),
                vec![s1.clone(), d0.clone()],
                &[flag as i64],
                Some(1),
                &stubs,
            );
            assert_eq!(got_buf, expected_buf, "law2 buf parity n={n} flag={flag}");

            let got_ret = read_u64(&run_exec(
                &lf,
                &format!("law2_r_{n}_{flag}"),
                vec![s1, d0.clone()],
                &[flag as i64],
                None,
                &stubs,
            ));
            assert_eq!(
                got_ret, ev_ret[0] as u64,
                "law2 ret parity n={n} flag={flag}"
            );

            let got_cf = run_exec(
                &lf,
                &format!("law2_cf_{n}_{flag}"),
                vec![s2, d0],
                &[flag as i64],
                Some(1),
                &stubs,
            );
            assert_ne!(got_buf, got_cf, "SplitMix64 counterfactual n={n}");
        }
    }
}

#[test]
fn law3_outer_gamma_aliasing_and_impure_theta_knockouts() {
    let cpu = TargetCpu::Zen2;
    let prof = cpu.arch_profile();

    let assert_no_vec = |f: &Function, label: &str| {
        let lf = select_function(f, None, None, prof).expect("select scalar fallback");
        assert!(
            !lf.primary_class.is_vec(),
            "{label}: must reject vector SIMD"
        );
        let bm = packed_base_reg_map(f, prof).expect("reg map");
        let cands =
            collect_packed_simd_candidates(f, None, &bm, prof, cpu, &DEFAULT_LOOP_SELECTOR_ORDER);
        assert!(
            cands.is_empty(),
            "{label}: packed SIMD candidates must be empty"
        );
    };

    // Positive contrast: Outer Gamma writes MutNoAlias buffer in distinct alias_group (2) -> accepted.
    let f_distinct_group = build_pure_outer_gamma_sandwiched_theta(MutNoAlias, 2, true);
    let lf_distinct = check_vec_tcb(&f_distinct_group, false);
    let stubs = host_stubs(0x4321, 1);
    let s_pos = fill_prng(0x7777, 15, 8);
    let d_pos = vec![0u8; 15 * 8];
    let aux_pos = vec![0u8; 8];
    let mut oracle = StageCOracle {
        pre_val: 0x4321,
        post_tag_mul: 1,
    };
    let (_, ev_bufs) = eval_host_bufs(
        &f_distinct_group,
        &[s_pos.clone(), d_pos.clone(), aux_pos.clone()],
        &[U64, U64, U64],
        &[0],
        &mut oracle,
    );
    let got_aux = run_exec(
        &lf_distinct,
        "law3_distinct_aux",
        vec![s_pos, d_pos, aux_pos],
        &[0],
        Some(2),
        &stubs,
    );
    assert_eq!(got_aux, host_i64_to_bytes(&ev_bufs[2], U64));

    // Case A: Outer Gamma writes non-MutNoAlias buffer (LookupTable) -> rejected.
    let f_non_mut_noalias = build_pure_outer_gamma_sandwiched_theta(LookupTable(16), 2, true);
    assert_no_vec(&f_non_mut_noalias, "LookupTable outer gamma store");

    // Case B: Outer Gamma writes buffer sharing alias_group with src (0) -> rejected.
    let f_same_group = build_pure_outer_gamma_sandwiched_theta(MutNoAlias, 0, true);
    assert_no_vec(&f_same_group, "shared alias_group outer gamma store");

    // Case C: Impure Theta body (HostEffect inside Theta) -> rejected.
    let f_impure_theta = build_bailout_passthrough_widening(true);
    assert_no_vec(&f_impure_theta, "HostEffect inside Theta");
}

fn build_compound_map_fn(
    different_iv: bool,
    opposite_signed: bool,
    weakened_guard: bool,
) -> Function {
    let (b, root) = B::new("stagec_compound_bound_map");
    let src = b.buf("src", ReadOnly, U32, 0);
    let dst = b.buf("dst", MutNoAlias, U32, 1);
    let lim_arg = b.param("lim_arg", U64);
    let m0 = b.pn(root, MemToken, zero::ir::Op::MemInit);
    let len_s = b.pn(root, U64, zero::ir::Op::SliceLen(src));
    let zero_i = b.ci(root, U64, 0);
    let p_a = b.pn(root, Bool, zero::ir::Op::Cmp(Ult, zero_i, len_s));
    let p_b = b.pn(root, Bool, zero::ir::Op::Cmp(Ult, zero_i, lim_arg));
    let guard = if weakened_guard {
        p_a
    } else {
        b.pn(root, Bool, zero::ir::Op::BitAnd(p_a, p_b))
    };

    let (br_empty, ea) = b.br(root, 0, &[MemToken]);
    b.res(br_empty, vec![ea[0]]);

    let (br_loop, la) = b.br(root, 1, &[MemToken]);
    let (th_in, tys): (Vec<NodeId>, Vec<ElemTy>) = if different_iv {
        (vec![zero_i, zero_i, la[0]], vec![U64, U64, MemToken])
    } else {
        (vec![zero_i, la[0]], vec![U64, MemToken])
    };
    let (tb, ta) = b.theta(br_loop, &tys);
    let (iv_a, iv_b, tmem) = if different_iv {
        (ta[0], ta[1], ta[2])
    } else {
        (ta[0], ta[0], ta[1])
    };
    let ld = b.pn(
        tb,
        U32,
        zero::ir::Op::Load {
            mem: tmem,
            buf: src,
            idx: iv_a,
        },
    );
    let k = b.ci(tb, U32, 0x5A5A_1234);
    let xv = b.pn(tb, U32, zero::ir::Op::BitXor(ld, k));
    let st = b.pn(
        tb,
        MemToken,
        zero::ir::Op::Store {
            mem: tmem,
            buf: dst,
            idx: iv_b,
            val: xv,
        },
    );
    let one = b.ci(tb, U64, 1);
    let next_a = b.pn(tb, U64, zero::ir::Op::Add(iv_a, one));
    let next_b = if different_iv {
        b.pn(tb, U64, zero::ir::Op::Add(iv_b, one))
    } else {
        next_a
    };
    let c0 = b.pn(tb, Bool, zero::ir::Op::Cmp(Ult, next_a, len_s));
    let ck1 = if opposite_signed { Lt } else { Ult };
    let c1 = b.pn(tb, Bool, zero::ir::Op::Cmp(ck1, next_b, lim_arg));
    let cont = b.pn(tb, Bool, zero::ir::Op::BitAnd(c0, c1));
    if different_iv {
        b.res(tb, vec![cont, next_a, next_b, st]);
    } else {
        b.res(tb, vec![cont, next_a, st]);
    }
    let th_out = b.w_theta(br_loop, th_in, tb, &tys);
    b.res(br_loop, vec![*th_out.last().expect("theta mem")]);

    let _ = b.w_gamma(root, guard, vec![m0], vec![br_empty, br_loop], &[MemToken]);
    b.finish()
}

fn build_compound_signed_reduction_fn() -> Function {
    let (b, root) = B::new("stagec_compound_signed_red");
    b.0.borrow_mut().return_tys = vec![I64];
    let src = b.buf("src", ReadOnly, I64, 0);
    let lim_a = b.param("lim_a", I64);
    let lim_b = b.param("lim_b", I64);
    let zero_i = b.ci(root, I64, 0);
    let p_a = b.pn(root, Bool, zero::ir::Op::Cmp(Lt, zero_i, lim_a));
    let p_b = b.pn(root, Bool, zero::ir::Op::Cmp(Lt, zero_i, lim_b));
    let guard = b.pn(root, Bool, zero::ir::Op::BitAnd(p_a, p_b));

    let (br_empty, _ea) = b.br(root, 0, &[]);
    b.res(br_empty, vec![zero_i]);

    let (br_loop, _la) = b.br(root, 1, &[]);
    let m_init = b.pn(br_loop, MemToken, zero::ir::Op::MemInit);
    let (tb, ta) = b.theta(br_loop, &[I64, I64, MemToken]);
    let ld = b.pn(
        tb,
        I64,
        zero::ir::Op::Load {
            mem: ta[2],
            buf: src,
            idx: ta[0],
        },
    );
    let next_acc = b.pn(tb, I64, zero::ir::Op::Add(ta[1], ld));
    let one = b.ci(tb, I64, 1);
    let next_i = b.pn(tb, I64, zero::ir::Op::Add(ta[0], one));
    let c0 = b.pn(tb, Bool, zero::ir::Op::Cmp(Lt, next_i, lim_a));
    let c1 = b.pn(tb, Bool, zero::ir::Op::Cmp(Lt, next_i, lim_b));
    let cont = b.pn(tb, Bool, zero::ir::Op::BitAnd(c0, c1));
    b.res(tb, vec![cont, next_i, next_acc, ta[2]]);
    let th_out = b.w_theta(
        br_loop,
        vec![zero_i, zero_i, m_init],
        tb,
        &[I64, I64, MemToken],
    );
    b.res(br_loop, vec![th_out[1]]);

    let g_out = b.w_gamma(root, guard, vec![], vec![br_empty, br_loop], &[I64]);
    b.res(root, vec![g_out[0]]);
    b.finish()
}

#[test]
fn law4_compound_lockstep_bound_min_quotient_and_knockouts() {
    let cpu = TargetCpu::Zen2;
    let prof = cpu.arch_profile();

    // Part A: Unsigned `U32` compound `BitAnd(Cmp(Ult, iv, len_s), Cmp(Ult, iv, lim_arg))` map.
    let f_map = build_compound_map_fn(false, false, false);
    let lf_map = check_vec_tcb(&f_map, false);
    let mut oracle = StageCOracle {
        pre_val: 0,
        post_tag_mul: 1,
    };
    for &(len_s, lim_arg) in &[
        (0usize, 19i64),
        (19, 0),
        (0, 0),
        (5, 29),
        (17, 35),
        (25, 25),
        (35, 17),
        (64, 33),
        (33, 64),
    ] {
        let s_raw = fill_prng(
            0xA401 ^ (len_s as u64) ^ ((lim_arg as u64) << 8),
            len_s.max(1),
            4,
        );
        let buf_len = len_s.max(lim_arg as usize).max(1);
        let d_init = fill_prng(0xB402 ^ (buf_len as u64), buf_len, 4);

        if len_s > 0 {
            let s_slice = s_raw.clone();
            let (_, ev_bufs) = eval_host_bufs(
                &f_map,
                &[s_slice.clone(), d_init.clone()],
                &[U32, U32],
                &[lim_arg],
                &mut oracle,
            );
            let got = run_exec(
                &lf_map,
                &format!("law4_map_{len_s}_{lim_arg}"),
                vec![s_slice, d_init.clone()],
                &[lim_arg],
                Some(1),
                &[],
            );
            assert_eq!(
                got,
                host_i64_to_bytes(&ev_bufs[1], U32),
                "compound Ult map parity failed for len_s={len_s}, lim_arg={lim_arg}"
            );
            if len_s.min(lim_arg as usize) > 0 {
                let s_cf = fill_prng(0xC403 ^ (len_s as u64), len_s, 4);
                let got_cf = run_exec(
                    &lf_map,
                    &format!("law4_map_cf_{len_s}_{lim_arg}"),
                    vec![s_cf, d_init],
                    &[lim_arg],
                    Some(1),
                    &[],
                );
                assert_ne!(got, got_cf, "SplitMix64 counterfactual failed");
            }
        } else {
            let (_, ev_bufs) = eval_host_bufs(
                &f_map,
                &[Vec::new(), d_init.clone()],
                &[U32, U32],
                &[lim_arg],
                &mut oracle,
            );
            assert_eq!(d_init, host_i64_to_bytes(&ev_bufs[1], U32));
        }
    }

    // Part B: Signed `I64` compound `BitAnd(Cmp(Lt, iv, lim_a), Cmp(Lt, iv, lim_b))` reduction.
    let f_red = build_compound_signed_reduction_fn();
    let lf_red = check_vec_tcb(&f_red, false);
    for &(lim_a, lim_b) in &[
        (0i64, 15i64),
        (15, 0),
        (-5, 10),
        (10, -5),
        (7, 19),
        (19, 7),
        (16, 16),
        (33, 41),
        (41, 33),
    ] {
        let n_buf = lim_a.max(lim_b).max(1) as usize;
        let s_raw = fill_prng(0xD404 ^ (n_buf as u64), n_buf, 8);
        let (ev_ret, _) = eval_host_bufs(
            &f_red,
            &[s_raw.clone()],
            &[I64],
            &[lim_a, lim_b],
            &mut oracle,
        );
        let got = read_u64(&run_exec(
            &lf_red,
            &format!("law4_red_{lim_a}_{lim_b}"),
            vec![s_raw.clone()],
            &[lim_a, lim_b],
            None,
            &[],
        )) as i64;
        assert_eq!(
            got, ev_ret[0],
            "compound Lt reduction parity failed for lim_a={lim_a}, lim_b={lim_b}"
        );
        if lim_a > 0 && lim_b > 0 {
            let s_cf = fill_prng(0xE405 ^ (n_buf as u64), n_buf, 8);
            let got_cf = read_u64(&run_exec(
                &lf_red,
                &format!("law4_red_cf_{lim_a}_{lim_b}"),
                vec![s_cf],
                &[lim_a, lim_b],
                None,
                &[],
            )) as i64;
            assert_ne!(got, got_cf, "SplitMix64 counterfactual failed on reduction");
        }
    }

    // Part C: Negative knockouts (mismatched IVs, opposite signedness, weakened empty-skip guard).
    for (label, bad_fn) in [
        ("mismatched IVs", build_compound_map_fn(true, false, false)),
        (
            "opposite signedness",
            build_compound_map_fn(false, true, false),
        ),
        (
            "weakened empty guard",
            build_compound_map_fn(false, false, true),
        ),
    ] {
        let lf = select_function(&bad_fn, None, None, prof).expect("select scalar fallback");
        assert!(
            !lf.primary_class.is_vec(),
            "{label}: must reject vector SIMD"
        );
        let bm = packed_base_reg_map(&bad_fn, prof).expect("reg map");
        let cands = collect_packed_simd_candidates(
            &bad_fn,
            None,
            &bm,
            prof,
            cpu,
            &DEFAULT_LOOP_SELECTOR_ORDER,
        );
        assert!(
            cands.is_empty(),
            "{label}: packed SIMD candidates must be empty"
        );
    }
}
