#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::buf::dyn_buf;
use crate::exec::run_live_elf_exec;
use crate::helpers::{
    cast, check_tcb, chk_l, ci, cmp_x, exec_spec, new_br, new_theta, pn, read_two_u64, run_exec,
    sel_x, wire_gamma, wire_theta,
};
use crate::objdump::objdump_elf;
use crate::read_u64::read_u64;
use crate::rng::splitmix64;
use zero::asm::{
    ExecHostStub, LoweredFunction, classify_monoid_avx2_summary, compile_x86_64_exec_with_hosts,
    compile_x86_64_object, select_function,
};
use zero::cli::soma_exec::{
    LoopParityOutcome, build_host_oracle_for_fn, execute_and_check_loop_parity,
};
use zero::fe::loop_norm::{HotPathThetaClass, classify_hot_path_theta};
use zero::fe::parse_rust_kernel;
use zero::ir::CmpKind::{Eq, Lt, Ugt, Ule, Ult};
use zero::ir::ElemTy::{Bool, I64, MemToken, Ptr, U8, U64};
use zero::ir::{
    ArchProfile, BufAccess, CmpKind, ElemTy, Function, HostOracle, NodeId, Op, ReducedState,
    RegionId, RegionInvariant, RegionKind, RvsdgModule, SafetyWitness, ValueDomain,
};
use zero::opt::hot_path_split::split_pure_hot_path_cold_exit_thetas;
use zero::opt::monoid_vec::{classify_monoid_theta, classify_vec_algebra};
use zero::opt::prove_and_optimize;
use zero::tcb::verify_all;

fn verify_soma_loop_parity(
    tag: &str,
    f: &Function,
    seed: u64,
    require_host: bool,
    require_vex: bool,
) -> (zero::opt::VerifiedOptResult, LoweredFunction) {
    let opt = prove_and_optimize(f, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("opt {tag}: {e:?}"));
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .unwrap_or_else(|e| panic!("select {tag}: {e:?}"));
    let obj = compile_x86_64_object(&lf).unwrap();
    verify_all(
        &RvsdgModule::single(f.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .unwrap_or_else(|e| panic!("tcb {tag}: {e:?}"));
    if require_vex {
        let klen = obj.witness.layout.code_len.min(obj.code_bytes.len());
        assert!(
            obj.code_bytes[..klen]
                .iter()
                .any(|&b| b == 0xC4 || b == 0xC5)
        );
    }
    let mut oracle = build_host_oracle_for_fn(&opt.optimized.func).unwrap();
    let stubs = oracle.to_exec_stubs();
    if require_host {
        assert!(!stubs.is_empty(), "{tag} expected host stubs");
    }
    match execute_and_check_loop_parity(tag, f, &opt, &lf, &mut oracle, &stubs, seed) {
        LoopParityOutcome::Matched {
            s1_out,
            s2_out,
            host_calls,
            counterfactual_diff,
        } => {
            assert!(counterfactual_diff && s1_out != s2_out, "{tag} S1 == S2");
            if require_host {
                assert!(host_calls > 0, "{tag} host_calls == 0");
            }
        }
        other => panic!("{tag} expected Matched, got {other:?}"),
    }
    (opt, lf)
}

fn build_cold_exit_host_loop() -> Function {
    let mut f = Function::new("soma_hot_cold_host_loop");
    let np = f.add_param("n", I64, ValueDomain::range(1, 32));
    let gp = f.add_param("gate", I64, ValueDomain::range(0, 64));
    f.return_tys = vec![I64];
    let r = f.root_region;
    let (m0, c0, c1, c32) = (
        pn(&mut f, r, MemToken, Op::MemInit),
        ci(&mut f, r, I64, 0),
        ci(&mut f, r, I64, 1),
        ci(&mut f, r, I64, 32),
    );
    let nb = pn(&mut f, r, I64, Op::Min(np, c32));
    let ttys = [MemToken, I64, I64, I64, I64];
    let (tb, ta) = new_theta(&mut f, r, &ttys);
    let hit = pn(&mut f, tb, Bool, Op::Cmp(Eq, ta[1], ta[4]));
    let gtys = [MemToken, I64, I64, I64];
    let (hr, ha) = new_br(&mut f, tb, 0, &gtys);
    let (hc1, hc3) = (ci(&mut f, hr, I64, 1), ci(&mut f, hr, I64, 3));
    let hin = pn(&mut f, hr, I64, Op::Add(ha[1], hc1));
    let hsc = pn(&mut f, hr, I64, Op::Mul(hin, hc3));
    let han = pn(&mut f, hr, I64, Op::Add(ha[2], hsc));
    let hct = pn(&mut f, hr, Bool, Op::Cmp(Lt, hin, ha[3]));
    f.set_results(hr, vec![hct, ha[0], hin, han]);
    let (cr, ca) = new_br(&mut f, tb, 1, &gtys);
    let cc0 = ci(&mut f, cr, Bool, 0);
    let hret = pn(
        &mut f,
        cr,
        I64,
        Op::HostEffect {
            mem: ca[0],
            op_tag: 1,
            args: vec![ca[2], ca[1]],
        },
    );
    let cao = pn(&mut f, cr, I64, Op::Add(ca[2], hret));
    f.set_results(cr, vec![cc0, ca[0], ca[1], cao]);
    let g = wire_gamma(
        &mut f,
        tb,
        hit,
        vec![ta[0], ta[1], ta[2], ta[3]],
        vec![hr, cr],
        &[Bool, MemToken, I64, I64],
    );
    f.set_results(tb, vec![g[0], g[1], g[2], g[3], ta[3], ta[4]]);
    let th = wire_theta(&mut f, r, vec![m0, c0, c1, nb, gp], tb, &ttys);
    f.set_results(r, vec![th[2]]);
    f.validate().unwrap();
    f
}

#[test]
fn law_v0303_soma_pure_hot_cold_knockout_and_monoid_vex() {
    let pure_fn = parse_rust_kernel(
        "pub fn pure_soma_acc(xs: &[u64], n: usize) -> u64 { let mut acc = 0u64; let mut i = 0usize; while i < n && i < xs.len() { acc = acc.wrapping_add(xs[i] ^ (i as u64)); i += 1usize; } acc }",
    ).unwrap();
    let pt = pure_fn
        .nodes
        .iter()
        .position(|n| matches!(n.op, Op::Theta { .. }))
        .unwrap();
    assert_eq!(
        classify_hot_path_theta(&pure_fn, pt),
        HotPathThetaClass::PureWholeTheta
    );
    let _ = verify_soma_loop_parity("law1_pure", &pure_fn, 1, false, false);
    let hc_fn = build_cold_exit_host_loop();
    let ht = hc_fn
        .nodes
        .iter()
        .position(|n| matches!(n.op, Op::Theta { .. }))
        .unwrap();
    assert_eq!(
        classify_hot_path_theta(&hc_fn, ht),
        HotPathThetaClass::PureHotPathColdExit
    );
    assert!(split_pure_hot_path_cold_exit_thetas(&mut hc_fn.clone()).split_hot_cold >= 1);
    let (opt_hc, lf_hc) = verify_soma_loop_parity("law1_hc", &hc_fn, 7, true, false);
    // Negative knockout: corrupt stub returns 0x1337 -> Mismatch detected.
    let mut hc_or = build_host_oracle_for_fn(&opt_hc.optimized.func).unwrap();
    let bad = ExecHostStub {
        op_tag: 1,
        code: vec![0x48, 0xB8, 0x37, 0x13, 0, 0, 0, 0, 0, 0, 0xC3],
    };
    assert!(matches!(
        execute_and_check_loop_parity("law2_ko", &hc_fn, &opt_hc, &lf_hc, &mut hc_or, &[bad], 7),
        LoopParityOutcome::Mismatch { .. }
    ));
    let m_fn = parse_rust_kernel(
        "/// @domain n: 0..=4096\npub fn soma_sum_u64(xs: &[u64], n: usize) -> u64 { let mut acc = 0u64; let mut i = 0usize; while i < n && i < xs.len() { acc = acc.wrapping_add(xs[i]); i += 1usize; } acc }",
    ).unwrap();
    let (opt_m, _) = verify_soma_loop_parity("law3_monoid", &m_fn, 11, false, true);
    assert!(
        classify_monoid_theta(&opt_m.optimized.func).is_some()
            || classify_vec_algebra(&opt_m.optimized.func).is_ok()
    );
}

#[test]
fn law_v0303_soma_bool_host_multi_ret_and_stack_args_abi() {
    let mut f = Function::new("soma_bool_host_multi_ret");
    let np = f.add_param("n", I64, ValueDomain::range(1, 16));
    f.return_tys = vec![I64, I64];
    let r = f.root_region;
    let (m0, c0, c16) = (
        pn(&mut f, r, MemToken, Op::MemInit),
        ci(&mut f, r, I64, 0),
        ci(&mut f, r, I64, 16),
    );
    let nb = pn(&mut f, r, I64, Op::Min(np, c16));
    let ttys = [MemToken, I64, I64, I64];
    let (tb, ta) = new_theta(&mut f, r, &ttys);
    let hflg = pn(
        &mut f,
        tb,
        Bool,
        Op::HostEffect {
            mem: ta[0],
            op_tag: 36128,
            args: vec![],
        },
    );
    let hmem = pn(
        &mut f,
        tb,
        MemToken,
        Op::HostEffect {
            mem: ta[0],
            op_tag: 36128,
            args: vec![hflg],
        },
    );
    let (b0, b0a) = new_br(&mut f, tb, 0, &[I64]);
    let b0c = ci(&mut f, b0, I64, 1);
    let b0o = pn(&mut f, b0, I64, Op::Add(b0a[0], b0c));
    f.set_results(b0, vec![b0o]);
    let (b1, b1a) = new_br(&mut f, tb, 1, &[I64]);
    let b1c = ci(&mut f, b1, I64, 5);
    let b1o = pn(&mut f, b1, I64, Op::Add(b1a[0], b1c));
    f.set_results(b1, vec![b1o]);
    let g = wire_gamma(&mut f, tb, hflg, vec![ta[2]], vec![b0, b1], &[I64]);
    let tc1 = ci(&mut f, tb, I64, 1);
    let inx = pn(&mut f, tb, I64, Op::Add(ta[1], tc1));
    let cont = pn(&mut f, tb, Bool, Op::Cmp(Lt, inx, ta[3]));
    f.set_results(tb, vec![cont, hmem, inx, g[0], ta[3]]);
    let th = wire_theta(&mut f, r, vec![m0, c0, c0, nb], tb, &ttys);
    f.set_results(r, vec![th[1], th[2]]);
    f.validate().unwrap();
    let or = build_host_oracle_for_fn(&f).unwrap();
    let sp = or.specs.get(&36128).unwrap();
    assert!(sp.bool_ret && (sp.eval_rust(&[]) == 0 || sp.eval_rust(&[]) == 1));
    let _ = verify_soma_loop_parity("law4_bool", &f, 19, true, false);
    let s9 = parse_rust_kernel(
        "/// @domain n: 1..=16\npub fn soma_stack_args_loop(xs: &[u64], ys: &[u64], n: usize, k0: u64, k1: u64, k2: u64, k3: u64) -> u64 { let mut acc = k1 ^ k2; let mut i = 0usize; while i < n && i < xs.len() && i < ys.len() { acc = acc.wrapping_add((xs[i] ^ ys[i]).wrapping_add(k0 ^ k3)); i += 1usize; } acc }",
    ).unwrap();
    let _ = verify_soma_loop_parity("law5_s9", &s9, 23, false, false);
    let mut f8 = Function::new("soma_stack_args_host_multi_ret");
    let np8 = f8.add_param("n", I64, ValueDomain::range(1, 16));
    let ps: Vec<_> = (1..=7)
        .map(|i| f8.add_param(format!("k{i}"), I64, ValueDomain::top()))
        .collect();
    f8.return_tys = vec![I64, I64];
    let r8 = f8.root_region;
    let (m8, c08, c168) = (
        pn(&mut f8, r8, MemToken, Op::MemInit),
        ci(&mut f8, r8, I64, 0),
        ci(&mut f8, r8, I64, 16),
    );
    let nb8 = pn(&mut f8, r8, I64, Op::Min(np8, c168));
    let s0 = pn(&mut f8, r8, I64, Op::BitXor(ps[0], ps[1]));
    let s1 = pn(&mut f8, r8, I64, Op::Add(ps[2], ps[3]));
    let st_ = pn(&mut f8, r8, I64, Op::BitXor(ps[4], ps[5]));
    let mx = pn(&mut f8, r8, I64, Op::Add(s1, ps[6]));
    let t8 = [MemToken, I64, I64, I64, I64, I64, I64];
    let (tb8, a8) = new_theta(&mut f8, r8, &t8);
    let hv = pn(
        &mut f8,
        tb8,
        I64,
        Op::HostEffect {
            mem: a8[0],
            op_tag: 42,
            args: vec![a8[2], a8[1]],
        },
    );
    let a0n = pn(&mut f8, tb8, I64, Op::Add(a8[2], hv));
    let a1x = pn(&mut f8, tb8, I64, Op::BitXor(a8[3], a8[5]));
    let a1n = pn(&mut f8, tb8, I64, Op::Add(a1x, a8[6]));
    let c18 = ci(&mut f8, tb8, I64, 1);
    let in8 = pn(&mut f8, tb8, I64, Op::Add(a8[1], c18));
    let ct8 = pn(&mut f8, tb8, Bool, Op::Cmp(Lt, in8, a8[4]));
    f8.set_results(tb8, vec![ct8, a8[0], in8, a0n, a1n, a8[4], a8[5], a8[6]]);
    let th8 = pn(
        &mut f8,
        r8,
        I64,
        Op::Theta {
            inputs: vec![m8, c08, s0, mx, nb8, st_, mx],
            body: tb8,
            output_tys: t8.to_vec(),
        },
    );
    f8.regions[tb8].kind = RegionKind::ThetaBody { theta_node: th8 };
    let o0 = pn(
        &mut f8,
        r8,
        I64,
        Op::Project {
            owner: th8,
            index: 2,
        },
    );
    let o1 = pn(
        &mut f8,
        r8,
        I64,
        Op::Project {
            owner: th8,
            index: 3,
        },
    );
    f8.set_results(r8, vec![o0, o1]);
    f8.validate().unwrap();
    let (opt8, lf8) = verify_soma_loop_parity("law5_h8", &f8, 29, true, false);
    let mut ko_or = build_host_oracle_for_fn(&opt8.optimized.func).unwrap();
    let bad8 = ExecHostStub {
        op_tag: 42,
        code: vec![0x48, 0xB8, 0xEF, 0xBE, 0xAD, 0xDE, 0, 0, 0, 0, 0xC3],
    };
    assert!(matches!(
        execute_and_check_loop_parity("law5_ko", &f8, &opt8, &lf8, &mut ko_or, &[bad8], 29),
        LoopParityOutcome::Mismatch { .. }
    ));
}

struct NoopOracle;
impl HostOracle for NoopOracle {
    fn invoke(&mut self, _: u16, _: &[i64], _: &mut [Vec<u8>]) -> i64 {
        0
    }
}
struct HashOracle;
impl HostOracle for HashOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], _: &mut [Vec<u8>]) -> i64 {
        assert_eq!(op_tag, 0);
        args[0].wrapping_mul(3).wrapping_add(7)
    }
}

fn bc_load(
    f: &mut Function,
    reg: RegionId,
    mem: NodeId,
    buf: u8,
    idx: NodeId,
    len: NodeId,
) -> NodeId {
    let bc = pn(f, reg, U64, Op::BoundsCheck { idx, len });
    pn(f, reg, U8, Op::Load { mem, buf, idx: bc })
}

fn guard_len(
    f: &mut Function,
    p: RegionId,
    k: CmpKind,
    len: NodeId,
    rhs: i64,
) -> (NodeId, RegionId, NodeId) {
    let c = ci(f, p, U64, rhs);
    let pred = pn(f, p, Bool, Op::Cmp(k, len, c));
    let (ok, a) = new_br(f, p, 1, &[MemToken]);
    (pred, ok, a[0])
}

fn wrap_guard(
    f: &mut Function,
    p: RegionId,
    pred: NodeId,
    mem: NodeId,
    fail: &[(ElemTy, i64)],
    ok: RegionId,
) -> Vec<NodeId> {
    let tys: Vec<ElemTy> = fail.iter().map(|&(t, _)| t).collect();
    let (gf, _) = new_br(f, p, 0, &[MemToken]);
    let fv = fail.iter().map(|&(t, v)| ci(f, gf, t, v)).collect();
    f.set_results(gf, fv);
    wire_gamma(f, p, pred, vec![mem], vec![gf, ok], &tys)
}

fn init_u8_buf_fn(name: &str, ret_tys: &[ElemTy]) -> (Function, u8, RegionId, NodeId, NodeId) {
    let mut f = Function::new(name);
    let buf = f.add_buf(dyn_buf(
        0,
        "buf",
        BufAccess::ReadOnly,
        U8,
        ValueDomain::top(),
    ));
    let _ = f.add_param("buf", Ptr, ValueDomain::top());
    f.params[0].buf = Some(buf);
    f.return_tys = ret_tys.to_vec();
    let r = f.root_region;
    let m0 = pn(&mut f, r, MemToken, Op::MemInit);
    let l0 = pn(&mut f, r, U64, Op::SliceLen(buf));
    (f, buf, r, m0, l0)
}

fn set_bounds(st: &mut ReducedState, nid: NodeId, lo: i128, hi: i128) {
    st.values.insert(nid, ValueDomain::range(lo, hi));
    let _ = st.dbm.add_lower(nid, lo);
    let _ = st.dbm.add_upper(nid, hi);
}

fn build_multi_guard_sw(f: &Function) -> SafetyWitness {
    let lens: Vec<NodeId> = f.regions[f.root_region]
        .nodes
        .iter()
        .copied()
        .filter(|&n| matches!(f.nodes[n].op, Op::SliceLen(_)))
        .collect();
    let imax = i128::from(i64::MAX);
    let mut regions = BTreeMap::new();
    for reg in &f.regions {
        let (mut entry, mut exit, mut loop_inv) = (ReducedState::top(), ReducedState::top(), None);
        let is_post = reg.parent == Some(f.root_region)
            && matches!(reg.kind, RegionKind::GammaBranch { .. })
            && f.nodes.iter().any(|n| matches!(&n.op, Op::Gamma { branches, inputs, .. } if branches.contains(&reg.id) && inputs.iter().all(|&x| f.nodes[x].ty != MemToken)));
        let in_th = reg
            .parent
            .is_some_and(|p| matches!(f.regions[p].kind, RegionKind::ThetaBody { .. }));
        if let RegionKind::GammaBranch { branch_idx: 1, .. } = reg.kind
            && !is_post
            && !in_th
        {
            for &ln in &lens {
                set_bounds(&mut entry, ln, 1, imax);
            }
        }
        if in_th && let RegionKind::GammaBranch { .. } = reg.kind {
            let nodes = &f.regions[reg.parent.unwrap()].nodes;
            let bcs: Vec<_> = nodes
                .iter()
                .filter_map(|&n| match f.nodes[n].op {
                    Op::BoundsCheck { idx, .. } => Some(idx),
                    _ => None,
                })
                .collect();
            let cmps: Vec<_> = nodes
                .iter()
                .filter_map(|&n| match f.nodes[n].op {
                    Op::Cmp(Ult | Lt, l, _) => Some(l),
                    _ => None,
                })
                .collect();
            for &nid in nodes {
                if let Op::Project { owner, index } = f.nodes[nid].op
                    && let Op::Gamma {
                        inputs, branches, ..
                    } = &f.nodes[owner].op
                    && branches.contains(&reg.id)
                {
                    if index == 0 {
                        for (i, &inp) in inputs.iter().enumerate() {
                            if bcs.contains(&inp) {
                                set_bounds(&mut entry, reg.arguments[i], 0, imax - 1);
                            }
                        }
                    }
                    if f.nodes[nid].ty == U64 && cmps.contains(&nid) {
                        set_bounds(&mut exit, reg.results[index], 0, imax);
                    }
                }
            }
        }
        if let RegionKind::ThetaBody { .. } = reg.kind {
            let mut inv = entry.clone();
            for &nid in &reg.nodes {
                if let Op::BoundsCheck { idx, len } = f.nodes[nid].op {
                    inv.values.insert(idx, ValueDomain::range(0, imax));
                    let _ = inv.dbm.add_lower(idx, 0);
                    set_bounds(&mut inv, len, 1, imax);
                    let _ = inv.dbm.add_constraint(idx, len, -1);
                }
            }
            assert!(inv.dbm.close());
            for v in inv.dbm.tracked_vars().to_vec() {
                inv.reduce_node(v);
            }
            entry = inv.clone();
            loop_inv = Some(inv);
        }
        regions.insert(
            reg.id,
            RegionInvariant {
                region: reg.id,
                entry_state: entry,
                exit_state: exit,
                loop_invariant: loop_inv,
            },
        );
    }
    SafetyWitness {
        function_name: f.name.clone(),
        regions,
        obligations: vec![],
    }
}

fn mk_path_3g(impure: bool) -> Function {
    let (mut f, buf, r, m0, l0) = init_u8_buf_fn(
        if impure { "path_impure" } else { "path_3guard" },
        &[U64, U64],
    );
    let (p1, g1, g1m) = guard_len(&mut f, r, Ugt, l0, 0);
    let (p2, g2, g2m) = guard_len(&mut f, g1, Ugt, l0, 1);
    let g2c0 = ci(&mut f, g2, U64, 0);
    let b0 = bc_load(&mut f, g2, g2m, buf, g2c0, l0);
    let sl = ci(&mut f, g2, U8, i64::from(b'/'));
    let p3 = pn(&mut f, g2, Bool, Op::Cmp(Eq, b0, sl));
    let (g3, g3a) = new_br(&mut f, g2, 1, &[MemToken]);
    let th_tys = [U64, U64, MemToken, U64, Bool];
    let (g3c0, g3t) = (ci(&mut f, g3, U64, 0), ci(&mut f, g3, Bool, 1));
    let (tb, ta) = new_theta(&mut f, g3, &th_tys);
    let byte = bc_load(&mut f, tb, ta[2], buf, ta[3], l0);
    let next_tag = if impure {
        let bx = cast(&mut f, tb, byte, I64, false);
        let h = pn(
            &mut f,
            tb,
            I64,
            Op::HostEffect {
                mem: ta[2],
                op_tag: 0,
                args: vec![bx],
            },
        );
        cast(&mut f, tb, h, U64, false)
    } else {
        ta[0]
    };
    let nul = ci(&mut f, tb, U8, 0);
    let is_nul = pn(&mut f, tb, Bool, Op::Cmp(Eq, byte, nul));
    let in_tys = [U64, U64, U64, Bool];
    let (bc, bca) = new_br(&mut f, tb, 0, &in_tys);
    let c1 = ci(&mut f, bc, U64, 1);
    let ni = pn(&mut f, bc, U64, Op::Add(bca[2], c1));
    let cb1 = ci(&mut f, bc, Bool, 1);
    f.set_results(bc, vec![bca[0], ni, ni, cb1]);
    let (bh, bha) = new_br(&mut f, tb, 1, &in_tys);
    let (ht, cb0) = (ci(&mut f, bh, U64, 1), ci(&mut f, bh, Bool, 0));
    f.set_results(bh, vec![ht, bha[2], bha[2], cb0]);
    let gp = wire_gamma(
        &mut f,
        tb,
        is_nul,
        vec![next_tag, ta[1], ta[3], ta[4]],
        vec![bc, bh],
        &in_tys,
    );
    let inr = pn(&mut f, tb, Bool, Op::Cmp(Ult, gp[2], l0));
    let ct = pn(&mut f, tb, Bool, Op::BitAnd(gp[3], inr));
    f.set_results(tb, vec![ct, gp[0], gp[1], ta[2], gp[2], gp[3]]);
    let tho = wire_theta(&mut f, g3, vec![g3c0, g3c0, g3a[0], g3c0, g3t], tb, &th_tys);
    f.set_results(g3, vec![tho[0], tho[1]]);
    let o2 = wrap_guard(&mut f, g2, p3, g2m, &[(U64, 1), (U64, 11)], g3);
    f.set_results(g2, o2);
    let o1 = wrap_guard(&mut f, g1, p2, g1m, &[(U64, 1), (U64, 12)], g2);
    f.set_results(g1, o1);
    let o0 = wrap_guard(&mut f, r, p1, m0, &[(U64, 1), (U64, 13)], g1);
    f.set_results(r, o0);
    f
}

fn mk_bool_scan_2g(is_all: bool) -> Function {
    let (mut f, buf, r, m0, l0) =
        init_u8_buf_fn(if is_all { "all_2guard" } else { "any_2guard" }, &[Bool]);
    let needle = f.add_param("needle", U8, ValueDomain::top());
    let (p1, g1, g1m) = guard_len(&mut f, r, Ugt, l0, 0);
    let (p2, g2, g2m) = guard_len(&mut f, g1, Ule, l0, 1024);
    let (g2c0, g2t, init_r) = (
        ci(&mut f, g2, U64, 0),
        ci(&mut f, g2, Bool, 1),
        ci(&mut f, g2, Bool, i64::from(is_all)),
    );
    let ttys = [Bool, MemToken, U64, Bool];
    let (tb, ta) = new_theta(&mut f, g2, &ttys);
    let b = bc_load(&mut f, tb, ta[1], buf, ta[2], l0);
    let hit = pn(&mut f, tb, Bool, Op::Cmp(Eq, b, needle));
    let itys = [Bool, U64, Bool];
    let (bc, bca) = new_br(&mut f, tb, 0, &itys);
    let c1 = ci(&mut f, bc, U64, 1);
    let ni = pn(&mut f, bc, U64, Op::Add(bca[1], c1));
    let (cr, cb1) = (
        ci(&mut f, bc, Bool, i64::from(is_all)),
        ci(&mut f, bc, Bool, 1),
    );
    f.set_results(bc, vec![cr, ni, cb1]);
    let (bh, bha) = new_br(&mut f, tb, 1, &itys);
    let (hr, cb0) = (
        ci(&mut f, bh, Bool, i64::from(!is_all)),
        ci(&mut f, bh, Bool, 0),
    );
    f.set_results(bh, vec![hr, bha[1], cb0]);
    let gp = wire_gamma(
        &mut f,
        tb,
        hit,
        vec![ta[0], ta[2], ta[3]],
        vec![bc, bh],
        &itys,
    );
    let inr = pn(&mut f, tb, Bool, Op::Cmp(Ult, gp[1], l0));
    let ct = pn(&mut f, tb, Bool, Op::BitAnd(gp[2], inr));
    f.set_results(tb, vec![ct, gp[0], ta[1], gp[1], gp[2]]);
    let tho = wire_theta(&mut f, g2, vec![init_r, g2m, g2c0, g2t], tb, &ttys);
    f.set_results(g2, vec![tho[0]]);
    let o1 = wrap_guard(&mut f, g1, p2, g1m, &[(Bool, 0)], g2);
    f.set_results(g1, o1);
    let o0 = wrap_guard(&mut f, r, p1, m0, &[(Bool, 0)], g1);
    f.set_results(r, o0);
    f
}

fn verify_mg_vex_tcb(f: &Function, req_scan: bool) -> LoweredFunction {
    if req_scan {
        assert!(classify_monoid_avx2_summary(f).is_some(), "{}", f.name);
    }
    let sw = build_multi_guard_sw(f);
    let lf = sel_x(f, Some(&sw));
    assert!(
        (
            lf.reg_map.spills,
            lf.reg_map.hot_spills,
            lf.reg_map.frame_bytes
        ) == (0, 0, 0)
            && lf.primary_class.is_vec()
            && lf.has_theta
    );
    let obj = cmp_x(f, Some(&sw));
    check_tcb(f, &sw, &obj.witness);
    chk_l(&f, &obj.witness);
    assert!(obj.code_bytes.contains(&0xC4));
    let dis = objdump_elf(&f.name, &obj.elf_bytes, true);
    if req_scan {
        assert!(dis.contains("vpcmpeqb") && dis.contains("vpmovmskb"));
    }
    lf
}

#[test]
fn law_v0303_multi_guard_early_exit_scan_and_impure_knockout() {
    let (fp, fa, fl) = (
        mk_path_3g(false),
        mk_bool_scan_2g(false),
        mk_bool_scan_2g(true),
    );
    let ff = {
        let (mut f, buf, r, m0, l0) = init_u8_buf_fn("multi_guard_post_exit_bitor", &[U8]);
        let flag = f.add_param("mask_hi", Bool, ValueDomain::range(0, 1));
        let (p1, g1, g1m) = guard_len(&mut f, r, Ugt, l0, 0);
        let (p2, g2, g2m) = guard_len(&mut f, g1, Ugt, l0, 1);
        let (c0, z) = (ci(&mut f, g2, U64, 0), ci(&mut f, g2, U8, 0));
        let (tb, ta) = new_theta(&mut f, g2, &[U64, U8, MemToken]);
        let v = bc_load(&mut f, tb, ta[2], buf, ta[0], l0);
        let na = pn(&mut f, tb, U8, Op::BitOr(ta[1], v));
        let c1 = ci(&mut f, tb, U64, 1);
        let ni = pn(&mut f, tb, U64, Op::Add(ta[0], c1));
        let ct = pn(&mut f, tb, Bool, Op::Cmp(Ult, ni, l0));
        f.set_results(tb, vec![ct, ni, na, ta[2]]);
        let tho = wire_theta(&mut f, g2, vec![c0, z, g2m], tb, &[U64, U8, MemToken]);
        f.set_results(g2, vec![tho[1]]);
        let o1 = wrap_guard(&mut f, g1, p2, g1m, &[(U8, 1)], g2);
        f.set_results(g1, o1);
        let g1o = wrap_guard(&mut f, r, p1, m0, &[(U8, 0)], g1);
        let (pg0, a0) = new_br(&mut f, r, 0, &[U8]);
        f.set_results(pg0, vec![a0[0]]);
        let (pg1, a1) = new_br(&mut f, r, 1, &[U8]);
        let m80 = ci(&mut f, pg1, U8, 0x80);
        let msk = pn(&mut f, pg1, U8, Op::BitAnd(a1[0], m80));
        f.set_results(pg1, vec![msk]);
        let post = wire_gamma(&mut f, r, flag, g1o, vec![pg0, pg1], &[U8]);
        f.set_results(r, post);
        f
    };
    let (lfp, lfa, lfl, lff) = (
        verify_mg_vex_tcb(&fp, true),
        verify_mg_vex_tcb(&fa, true),
        verify_mg_vex_tcb(&fl, true),
        verify_mg_vex_tcb(&ff, false),
    );
    let ev0 = |f: &Function, sc: &[i64], b: &[u8]| {
        f.eval_with_host(
            sc,
            &mut vec![b.iter().map(|&x| i64::from(x)).collect()],
            &mut NoopOracle,
        )
        .unwrap()
    };
    let rpc = |b: &[u8], tag: &str| {
        let ev = ev0(&fp, &[], b);
        let got = read_two_u64(&run_exec(tag, &lfp, vec![b.to_vec()], vec![]));
        assert_eq!(got, (ev[0] as u64, ev[1] as u64), "{tag}");
        got
    };
    let mut rng = 0x503A_A533_1234_9876u64;
    let mk_bytes = |r: &mut u64, n: usize, base: u8, m: u8| -> Vec<u8> {
        (0..n).map(|_| base + (splitmix64(r) as u8 % m)).collect()
    };
    let lens = [0usize, 1, 7, 31, 32, 33, 63, 64, 96];
    assert_eq!(ev0(&fp, &[], &[]), vec![1, 13]);
    assert_eq!(
        (rpc(b"/", "p_g2"), rpc(b"no_slash", "p_g3")),
        ((1, 12), (1, 11))
    );
    for &len in &lens[2..] {
        let mut s1 = mk_bytes(&mut rng, len, b'a', 25);
        s1[0] = b'/';
        let rc = rpc(&s1, &format!("pc_{len}"));
        assert_eq!(rc, (0, len as u64));
        for hit in [1usize, 31, 32, 37, 63, 67]
            .into_iter()
            .filter(|&h| h < len)
        {
            let mut s2 = s1.clone();
            s2[hit] = 0;
            let rh = rpc(&s2, &format!("ph_{len}_{hit}"));
            assert!(rh == (1, hit as u64) && rh != rc);
        }
    }
    let z = [i64::from(b'Z')];
    assert!(ev0(&fa, &z, &[]) == vec![0] && ev0(&fl, &z, &[]) == vec![0]);
    for len in [1usize, 7, 31, 32, 33, 63, 64, 96, 1025] {
        let mut buf = mk_bytes(&mut rng, len, b'a', 20);
        let ca = read_u64(&run_exec(
            &format!("ac_{len}"),
            &lfa,
            vec![buf.clone()],
            z.to_vec(),
        )) != 0;
        let cl = read_u64(&run_exec(
            &format!("lc_{len}"),
            &lfl,
            vec![buf.clone()],
            z.to_vec(),
        )) != 0;
        assert!(!ca && ca == (ev0(&fa, &z, &buf)[0] != 0) && cl == (len <= 1024));
        if len > 1024 {
            continue;
        }
        for hit in [0usize, 31, 32, 37, 63, 67]
            .into_iter()
            .filter(|&h| h < len)
        {
            buf[hit] = b'Z';
            let ha = read_u64(&run_exec(
                &format!("ah_{len}_{hit}"),
                &lfa,
                vec![buf.clone()],
                z.to_vec(),
            )) != 0;
            let hl = read_u64(&run_exec(
                &format!("lh_{len}_{hit}"),
                &lfl,
                vec![buf.clone()],
                z.to_vec(),
            )) != 0;
            assert!(ha && !hl && ha != ca && hl != cl);
            buf[hit] = b'a';
        }
    }
    assert_eq!(ev0(&ff, &[0], &[]), vec![0]);
    for &len in &lens[1..] {
        let b1 = mk_bytes(&mut rng, len, 0, 128);
        let mut b2 = mk_bytes(&mut rng, len, 0, 255);
        if len >= 2 {
            b2[len - 1] |= 0x80;
        }
        for flag in [0i64, 1] {
            let e1 = read_u64(&run_exec(
                &format!("f1_{len}_{flag}"),
                &lff,
                vec![b1.clone()],
                vec![flag],
            )) as u8;
            let e2 = read_u64(&run_exec(
                &format!("f2_{len}_{flag}"),
                &lff,
                vec![b2.clone()],
                vec![flag],
            )) as u8;
            assert_eq!(
                (e1, e2),
                (
                    ev0(&ff, &[flag], &b1)[0] as u8,
                    ev0(&ff, &[flag], &b2)[0] as u8
                )
            );
            if len >= 2 && flag == 1 {
                assert_ne!(e1, e2);
            }
        }
    }
    // Negative knockout: impure hot backedge must NOT vectorize and must match scalar oracle.
    assert!(classify_monoid_avx2_summary(&mk_path_3g(true)).is_none());
    let impure = {
        let (mut f, buf, r, m0, l0) = init_u8_buf_fn("compact_impure_theta", &[U64]);
        let (p1, gok, gm) = guard_len(&mut f, r, Ugt, l0, 1);
        let c0 = ci(&mut f, gok, U64, 0);
        let (tb, ta) = new_theta(&mut f, gok, &[U64, U64, MemToken]);
        let v = bc_load(&mut f, tb, ta[2], buf, ta[0], l0);
        let v64 = cast(&mut f, tb, v, I64, false);
        let h = pn(
            &mut f,
            tb,
            I64,
            Op::HostEffect {
                mem: ta[2],
                op_tag: 0,
                args: vec![v64],
            },
        );
        let h64 = cast(&mut f, tb, h, U64, false);
        let na = pn(&mut f, tb, U64, Op::Add(ta[1], h64));
        let c1 = ci(&mut f, tb, U64, 1);
        let ni = pn(&mut f, tb, U64, Op::Add(ta[0], c1));
        let ct = pn(&mut f, tb, Bool, Op::Cmp(Ult, ni, l0));
        f.set_results(tb, vec![ct, ni, na, ta[2]]);
        let tho = wire_theta(&mut f, gok, vec![c0, c0, gm], tb, &[U64, U64, MemToken]);
        f.set_results(gok, vec![tho[1]]);
        let o0 = wrap_guard(&mut f, r, p1, m0, &[(U64, 99)], gok);
        f.set_results(r, o0);
        f
    };
    assert!(classify_monoid_avx2_summary(&impure).is_none());
    let swi = build_multi_guard_sw(&impure);
    let lfi = sel_x(&impure, Some(&swi));
    assert!(!lfi.primary_class.is_vec());
    let stub = ExecHostStub {
        op_tag: 0,
        code: vec![0x48, 0x8D, 0x04, 0x7F, 0x48, 0x83, 0xC0, 0x07, 0xC3],
    };
    let mut or = HashOracle;
    for (tag, bytes) in [
        ("imp_g1", b"x".as_slice()),
        ("imp_sh", b"ab".as_slice()),
        (
            "imp_vc",
            b"/abcdefghijklmnopqrstuvwxyz0123456789".as_slice(),
        ),
    ] {
        let ev = impure
            .eval_with_host(
                &[],
                &mut vec![bytes.iter().map(|&x| i64::from(x)).collect()],
                &mut or,
            )
            .unwrap()[0] as u64;
        let exec = compile_x86_64_exec_with_hosts(
            &lfi,
            &exec_spec(vec![bytes.to_vec()], vec![], None),
            &[stub.clone()],
        )
        .unwrap();
        assert_eq!(read_u64(&run_live_elf_exec(tag, &exec.elf_bytes)[..8]), ev);
    }
}
