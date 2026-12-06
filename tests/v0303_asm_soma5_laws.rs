#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/objdump.rs"]
mod objdump;
#[path = "common/read_u64.rs"]
mod read_u64_mod;
#[path = "common/rng.rs"]
mod rng;
#[path = "common/soma.rs"]
mod soma;

use exec::run_live_elf_exec;
use objdump::objdump_elf;
use read_u64_mod::read_u64;
use rng::splitmix64;
use soma::{
    bc_load, build_soma5_sw, ci, emit_guarded_load_step, emit_post_cold_host_gamma, new_br,
    new_theta, pn, wire_gamma, wire_theta,
};
use zero::asm::{
    ExecHostStub, ExecSpec, LoweredFunction, classify_monoid_avx2_summary, compile_function_x86_64,
    compile_x86_64_exec_with_hosts, select_function,
};
use zero::ir::CmpKind::{Eq, Ne, Ult};
use zero::ir::ElemTy::{Bool, MemToken, U8, U64};
use zero::ir::{ArchProfile, BufAccess, Function, HostOracle, Op, RvsdgModule, ValueDomain};
use zero::tcb::check_lowering;

struct TagHostOracle;
impl HostOracle for TagHostOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], _: &mut [Vec<u8>]) -> i64 {
        let base = args.first().copied().unwrap_or(0);
        match op_tag {
            0x5011 => 17,
            0x5014 => 0,
            _ => base.wrapping_mul(3).wrapping_add(7),
        }
    }
}

fn add_u8_buf(f: &mut Function, name: &str, static_len: Option<usize>) -> u8 {
    soma::add_u8_buf(f, name, BufAccess::ReadOnly, static_len)
}

fn verify_vex_tcb_and_dis(f: &Function, expected_insns: &[&str]) -> LoweredFunction {
    let sw = build_soma5_sw(f);
    let lf = select_function(f, Some(&sw), None, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("select {}: {e:?}", f.name));
    assert!(
        lf.reg_map.spills == 0 && lf.reg_map.hot_spills == 0 && lf.reg_map.frame_bytes == 0,
        "{} spills={} hot={} frame={}",
        f.name,
        lf.reg_map.spills,
        lf.reg_map.hot_spills,
        lf.reg_map.frame_bytes
    );
    assert!(lf.primary_class.is_vec() && lf.has_theta, "{}", f.name);

    let obj = compile_function_x86_64(f, Some(&sw), None, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("compile {}: {e:?}", f.name));
    let m = RvsdgModule::single(f.clone());
    check_lowering(&m, &obj.witness).unwrap_or_else(|e| panic!("tcb {}: {e:?}", f.name));
    assert!(obj.code_bytes.contains(&0xC4), "{}: missing 0xC4", f.name);

    let dis = objdump_elf(&f.name, &obj.elf_bytes, true);
    for insn in expected_insns {
        assert!(
            dis.contains(insn),
            "{}: missing `{insn}` in:\n{dis}",
            f.name
        );
    }
    lf
}

fn noop_stubs() -> Vec<ExecHostStub> {
    vec![
        ExecHostStub {
            op_tag: 0x5011,
            code: vec![0x48, 0xC7, 0xC0, 17, 0, 0, 0, 0xC3],
        },
        ExecHostStub {
            op_tag: 0x5014,
            code: vec![0x48, 0x31, 0xC0, 0xC3],
        },
    ]
}

fn assert_exec_parity(
    f: &Function,
    lf: &LoweredFunction,
    bufs: &[Vec<u8>],
    scalars: &[i64],
    tag: &str,
) -> u64 {
    let mut i_bufs: Vec<Vec<i64>> = bufs
        .iter()
        .map(|b| b.iter().copied().map(i64::from).collect())
        .collect();
    let mut oracle = TagHostOracle;
    let eval = f.eval_with_host(scalars, &mut i_bufs, &mut oracle).unwrap();
    let exec = compile_x86_64_exec_with_hosts(
        lf,
        &ExecSpec {
            buf_inputs: bufs.to_vec(),
            scalar_args: scalars.to_vec(),
            ..ExecSpec::default()
        },
        &noop_stubs(),
    )
    .unwrap();
    let got = read_u64(&run_live_elf_exec(tag, &exec.elf_bytes));
    assert_eq!(got, eval[0] as u64, "{tag}");
    got
}

fn build_fixed32_direct_cont_scan(hot_host: bool) -> Function {
    let mut f = Function::new(if hot_host {
        "fixed32_hot_host_knockout"
    } else {
        "fixed32_direct_cont_scan"
    });
    let buf = add_u8_buf(&mut f, "arr", Some(32));
    f.return_tys = vec![Bool];

    let root = f.root_region;
    let mem0 = pn(&mut f, root, MemToken, Op::MemInit);
    let c32 = ci(&mut f, root, U64, 32);
    let c0_u = ci(&mut f, root, U64, 0);
    let c1_b = ci(&mut f, root, Bool, 1);

    let th_tys = [U64, Bool, MemToken];
    let (tb, ta) = new_theta(&mut f, root, &th_tys);
    let tb_mem = if hot_host {
        pn(
            &mut f,
            tb,
            MemToken,
            Op::HostEffect {
                mem: ta[2],
                op_tag: 0x5013,
                args: vec![],
            },
        )
    } else {
        ta[2]
    };
    let byte = bc_load(&mut f, tb, tb_mem, buf, ta[0], c32);
    let c1_u = ci(&mut f, tb, U64, 1);
    let next_i = pn(&mut f, tb, U64, Op::Add(ta[0], c1_u));
    let c0_b = ci(&mut f, tb, U8, 0);
    let is_zero = pn(&mut f, tb, Bool, Op::Cmp(Eq, byte, c0_b));
    let in_bnd = pn(&mut f, tb, Bool, Op::Cmp(Ult, next_i, c32));
    let cont = pn(&mut f, tb, Bool, Op::BitAnd(is_zero, in_bnd));
    f.set_results(tb, vec![cont, next_i, is_zero, tb_mem]);

    let th_out = wire_theta(&mut f, root, vec![c0_u, c1_b, mem0], tb, &th_tys);
    f.set_results(root, vec![th_out[1]]);
    f
}

fn build_cold_post_exit_gamma_scan() -> Function {
    let mut f = Function::new("cold_post_exit_gamma_scan");
    let buf = add_u8_buf(&mut f, "arr", Some(32));
    let gate = f.add_param("gate", Bool, ValueDomain::top());
    f.return_tys = vec![Bool];

    let root = f.root_region;
    let mem0 = pn(&mut f, root, MemToken, Op::MemInit);
    let c32 = ci(&mut f, root, U64, 32);
    let c0_u = ci(&mut f, root, U64, 0);
    let c1_b = ci(&mut f, root, Bool, 1);

    let (br_fail, fa) = new_br(&mut f, root, 0, &[MemToken]);
    let fail_res = ci(&mut f, br_fail, Bool, 0);
    let fail_mem = pn(
        &mut f,
        br_fail,
        MemToken,
        Op::HostEffect {
            mem: fa[0],
            op_tag: 0x5011,
            args: vec![],
        },
    );
    f.set_results(br_fail, vec![fail_res, fail_mem]);

    let (br_hot, ha) = new_br(&mut f, root, 1, &[MemToken]);
    let th_tys = [U64, Bool, MemToken];
    let (tb, ta) = new_theta(&mut f, br_hot, &th_tys);
    let byte = bc_load(&mut f, tb, ta[2], buf, ta[0], c32);
    let c1_u = ci(&mut f, tb, U64, 1);
    let next_i = pn(&mut f, tb, U64, Op::Add(ta[0], c1_u));
    let c0_b = ci(&mut f, tb, U8, 0);
    let is_zero = pn(&mut f, tb, Bool, Op::Cmp(Eq, byte, c0_b));
    let in_bnd = pn(&mut f, tb, Bool, Op::Cmp(Ult, next_i, c32));
    let cont = pn(&mut f, tb, Bool, Op::BitAnd(is_zero, in_bnd));
    f.set_results(tb, vec![cont, next_i, is_zero, ta[2]]);

    let th_out = wire_theta(&mut f, br_hot, vec![c0_u, c1_b, ha[0]], tb, &th_tys);
    let (post_r, post_m) = emit_post_cold_host_gamma(&mut f, br_hot, th_out[1], th_out[2], 0x5014);
    f.set_results(br_hot, vec![post_r, post_m]);

    let outer = wire_gamma(
        &mut f,
        root,
        gate,
        vec![mem0],
        vec![br_fail, br_hot],
        &[Bool, MemToken],
    );
    f.set_results(root, vec![outer[0]]);
    f
}

fn build_two_buf_lockstep_equal_32() -> Function {
    let mut f = Function::new("two_buf_lockstep_equal_32");
    let b0 = add_u8_buf(&mut f, "lhs", Some(32));
    let b1 = add_u8_buf(&mut f, "rhs", Some(32));
    f.return_tys = vec![Bool];

    let root = f.root_region;
    let mem0 = pn(&mut f, root, MemToken, Op::MemInit);
    let c0_8 = ci(&mut f, root, U8, 0);
    let c32 = ci(&mut f, root, U64, 32);
    let c0_u = ci(&mut f, root, U64, 0);
    let init_pred = pn(&mut f, root, Bool, Op::Cmp(Ult, c0_u, c32));

    let (_, v0_init, mem1, iv0_init) = emit_guarded_load_step(&mut f, root, mem0, b0, c0_u, c32);
    let (_, v1_init, mem2, iv1_init) = emit_guarded_load_step(&mut f, root, mem1, b1, c0_u, c32);

    let g_tys = [U64, U64, U8, U8, MemToken];
    let (gb0, _) = new_br(&mut f, root, 0, &g_tys);
    f.set_results(gb0, vec![c0_8]);

    let (gb1, g1a) = new_br(&mut f, root, 1, &g_tys);
    let th_tys = [U8, U64, U64, U8, U8, MemToken];
    let (tb, ta) = new_theta(&mut f, gb1, &th_tys);
    let diff = pn(&mut f, tb, U8, Op::BitXor(ta[3], ta[4]));
    let next_acc = pn(&mut f, tb, U8, Op::BitOr(ta[0], diff));
    let (p0, v0_next, m_mid, iv0_next) = emit_guarded_load_step(&mut f, tb, ta[5], b0, ta[1], c32);
    let (p1, v1_next, m_end, iv1_next) = emit_guarded_load_step(&mut f, tb, m_mid, b1, ta[2], c32);
    let cont = pn(&mut f, tb, Bool, Op::BitAnd(p0, p1));
    f.set_results(
        tb,
        vec![cont, next_acc, iv0_next, iv1_next, v0_next, v1_next, m_end],
    );
    let th_out = wire_theta(
        &mut f,
        gb1,
        vec![c0_8, g1a[0], g1a[1], g1a[2], g1a[3], g1a[4]],
        tb,
        &th_tys,
    );
    f.set_results(gb1, vec![th_out[0]]);

    let acc_out = wire_gamma(
        &mut f,
        root,
        init_pred,
        vec![iv0_init, iv1_init, v0_init, v1_init, mem2],
        vec![gb0, gb1],
        &[U8],
    );
    let eq_res = pn(&mut f, root, Bool, Op::Cmp(Eq, acc_out[0], c0_8));
    f.set_results(root, vec![eq_res]);
    f
}

#[test]
fn law1_fixed32_direct_cont_cmp_and_cold_post_exit_gamma_vex_parity() {
    let f_direct = build_fixed32_direct_cont_scan(false);
    let lf_direct = verify_vex_tcb_and_dis(&f_direct, &["vpcmpeqb", "vpmovmskb", "not"]);
    let f_cold = build_cold_post_exit_gamma_scan();
    let lf_cold = verify_vex_tcb_and_dis(&f_cold, &["vpcmpeqb", "vpmovmskb", "not"]);

    let mut rng = 0x50A5_3030_1122_3344u64;
    let s1 = vec![0u8; 32];
    assert_eq!(
        assert_exec_parity(&f_direct, &lf_direct, &[s1.clone()], &[], "d_z"),
        1
    );
    assert_eq!(
        assert_exec_parity(&f_cold, &lf_cold, &[s1.clone()], &[1], "c_z1"),
        1
    );
    assert_eq!(
        assert_exec_parity(&f_cold, &lf_cold, &[s1.clone()], &[0], "c_z0"),
        0
    );

    for pos in [0usize, 15, 31] {
        let mut s2 = vec![0u8; 32];
        s2[pos] = ((splitmix64(&mut rng) as u8) % 250) + 1;
        let r_d = assert_exec_parity(
            &f_direct,
            &lf_direct,
            &[s2.clone()],
            &[],
            &format!("d_{pos}"),
        );
        let r_c = assert_exec_parity(&f_cold, &lf_cold, &[s2], &[1], &format!("c_{pos}"));
        assert_eq!(r_d, 0);
        assert_eq!(r_c, 0);
    }
}

#[test]
fn law2_two_buf_lockstep_equal_32_vex_parity_and_hot_host_knockout() {
    let f_eq = build_two_buf_lockstep_equal_32();
    let lf_eq = verify_vex_tcb_and_dis(&f_eq, &["vpxor", "vpor"]);

    let mut rng = 0x50A5_7788_99AA_BBCCu64;
    let lhs: Vec<u8> = (0..32).map(|_| splitmix64(&mut rng) as u8).collect();
    let rhs_eq = lhs.clone();
    assert_eq!(
        assert_exec_parity(&f_eq, &lf_eq, &[lhs.clone(), rhs_eq], &[], "eq_same"),
        1
    );

    for pos in [0usize, 17, 31] {
        let mut rhs_diff = lhs.clone();
        rhs_diff[pos] ^= 1u8 << ((splitmix64(&mut rng) as u32) % 8);
        assert_eq!(
            assert_exec_parity(
                &f_eq,
                &lf_eq,
                &[lhs.clone(), rhs_diff],
                &[],
                &format!("eq_d_{pos}")
            ),
            0
        );
    }

    let bad = build_fixed32_direct_cont_scan(true);
    assert!(classify_monoid_avx2_summary(&bad).is_none());
    let sw = build_soma5_sw(&bad);
    let lf_bad = select_function(&bad, Some(&sw), None, ArchProfile::X86_64Avx2)
        .expect("scalar fallback must lower hot HostEffect loop");
    assert!(
        !lf_bad.primary_class.is_vec(),
        "hot-backedge HostEffect must not vectorize"
    );
    let obj_bad = compile_function_x86_64(&bad, Some(&sw), None, ArchProfile::X86_64Avx2).unwrap();
    let m_bad = RvsdgModule::single(bad.clone());
    check_lowering(&m_bad, &obj_bad.witness).unwrap();
}

fn build_three_ret_cold_post_gamma_16() -> Function {
    let mut f = Function::new("three_ret_cold_post_gamma_16");
    let buf = add_u8_buf(&mut f, "bytes", Some(16));
    let salt = f.add_param("salt", zero::ir::ElemTy::I64, ValueDomain::top());
    f.return_tys = vec![zero::ir::ElemTy::I64; 3];

    let root = f.root_region;
    let mem0 = pn(&mut f, root, MemToken, Op::MemInit);
    let c16 = ci(&mut f, root, U64, 16);
    let c0_u = ci(&mut f, root, U64, 0);
    let c1_b = ci(&mut f, root, Bool, 1);

    let th_tys = [U64, Bool, MemToken];
    let (tb, ta) = new_theta(&mut f, root, &th_tys);
    let byte = bc_load(&mut f, tb, ta[2], buf, ta[0], c16);
    let c1_u = ci(&mut f, tb, U64, 1);
    let next_i = pn(&mut f, tb, U64, Op::Add(ta[0], c1_u));
    let c0_b = ci(&mut f, tb, U8, 0);
    let not_zero = pn(&mut f, tb, Bool, Op::Cmp(Ne, byte, c0_b));
    let in_bnd = pn(&mut f, tb, Bool, Op::Cmp(Ult, next_i, c16));
    let cont = pn(&mut f, tb, Bool, Op::BitAnd(not_zero, in_bnd));
    f.set_results(tb, vec![cont, next_i, not_zero, ta[2]]);

    let th_out = wire_theta(&mut f, root, vec![c0_u, c1_b, mem0], tb, &th_tys);
    let post_m = pn(
        &mut f,
        root,
        MemToken,
        Op::HostEffect {
            mem: th_out[2],
            op_tag: 0x5014,
            args: vec![],
        },
    );

    let (b0, b0a) = new_br(&mut f, root, 0, &[MemToken]);
    let b0_r0 = pn(
        &mut f,
        b0,
        zero::ir::ElemTy::I64,
        Op::HostEffect {
            mem: b0a[0],
            op_tag: 0x5011,
            args: vec![],
        },
    );
    let b0_r1 = ci(&mut f, b0, zero::ir::ElemTy::I64, 0);
    let b0_r2 = ci(&mut f, b0, zero::ir::ElemTy::I64, 99);
    let b0_m = pn(
        &mut f,
        b0,
        MemToken,
        Op::HostEffect {
            mem: b0a[0],
            op_tag: 0x5014,
            args: vec![b0_r0],
        },
    );
    f.set_results(b0, vec![b0_r0, b0_r1, b0_r2, b0_m]);

    let (b1, b1a) = new_br(&mut f, root, 1, &[MemToken]);
    let b1_r1 = ci(&mut f, b1, zero::ir::ElemTy::I64, 1);
    let b1_r2 = pn(
        &mut f,
        b1,
        zero::ir::ElemTy::I64,
        Op::HostEffect {
            mem: b1a[0],
            op_tag: 0x5014,
            args: vec![],
        },
    );
    let b1_m = pn(
        &mut f,
        b1,
        MemToken,
        Op::HostEffect {
            mem: b1a[0],
            op_tag: 0x5014,
            args: vec![b1_r2],
        },
    );
    f.set_results(b1, vec![salt, b1_r1, b1_r2, b1_m]);

    let g_out = wire_gamma(
        &mut f,
        root,
        th_out[1],
        vec![post_m],
        vec![b0, b1],
        &[
            zero::ir::ElemTy::I64,
            zero::ir::ElemTy::I64,
            zero::ir::ElemTy::I64,
            MemToken,
        ],
    );
    f.set_results(root, vec![g_out[0], g_out[1], g_out[2]]);
    f
}

#[test]
fn law3_three_return_cold_post_exit_gamma_direct_cmp_vex_parity() {
    let f = build_three_ret_cold_post_gamma_16();
    let lf = verify_vex_tcb_and_dis(&f, &["vpcmpeqb", "vpmovmskb"]);
    let mut rng = 0x50A5_9988_7766_5544u64;
    let s1: Vec<u8> = (0..16)
        .map(|_| ((splitmix64(&mut rng) as u8) % 250) + 1)
        .collect();
    let r_ok = assert_exec_parity(&f, &lf, &[s1.clone()], &[42], "r3_ok_1");
    let r_ok2 = assert_exec_parity(&f, &lf, &[s1], &[1337], "r3_ok_2");
    assert_eq!(r_ok, 42);
    assert_eq!(r_ok2, 1337);
    assert_ne!(r_ok, r_ok2);

    for pos in [0usize, 7, 15] {
        let mut s2 = vec![7u8; 16];
        s2[pos] = 0;
        let r_bad = assert_exec_parity(&f, &lf, &[s2], &[42], &format!("r3_bad_{pos}"));
        assert_eq!(r_bad, 17);
    }
}
