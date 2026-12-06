#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;

use zero::ir::AluKind::{Add, And};
use zero::ir::CmpKind::{Lt, Ult};
use zero::ir::ElemTy::{F32, I32, I64, U16, U32};
use zero::ir::util::{EM_AARCH64, PF_R, PF_W, PF_X, WASM_MAGIC, WASM_VERSION, sha256_hex};
use zero::ir::{
    ArchProfile, BinaryFormat, BinaryLayout, BlockLoweringWitness, BufAccess, CmpKind,
    DangerSignal, EquivWitness, Function, MachineInstr, MachineOp, Op, ParallelMove, RegMap,
    RegionKind, RvsdgModule, ValueDomain,
};
use zero::tcb::{ZERO_AXIOMS_SHA256, ZERO_TCB_SPEC_SHA256, check_lowering, verify_all};

use super::helpers::{
    Blks, Inst, alu, bc, bcr, br, buf_decl, build_elf64_rel, chk, chkb, dom, fn1, g, gamma_br, hex,
    imm, is_mal, is_ref, ld, lean_path, m_bif, m_cmp, m_hb, m_jmp, make_kernel_with_rewrites, mi,
    mi_n, mov, mut_buf, nd, nop, p_add, p_c, p_cmp, p_gm, p_th, proj, rargs, reg, ret, rm_avx2,
    ro_buf, sp_ld, sp_st, st, v,
};

fn is_uninit(r: &Result<(usize, usize), DangerSignal>) -> bool {
    matches!(r, Err(DangerSignal::TcbRefinementFailure { detail, .. }) if detail.starts_with("uninitialized physical register"))
}

#[test]
fn knockout_d_regmap_collision_budget_and_callee_saved_tamper() {
    let (_, opt_mod, _, _, equiv) = make_kernel_with_rewrites();
    assert_eq!(check_lowering(&opt_mod, &equiv), Ok((1, 13)));
    for (node, r) in [(4, g(1)), (3, g(14)), (7, g(8))] {
        let mut bad = equiv.clone();
        bad.reg_map.assignments.insert(node, r);
        assert!(is_ref(&check_lowering(&opt_mod, &bad)));
    }
    let mut bad_bud = equiv;
    bad_bud.reg_map.peak_gprs = 15;
    assert!(matches!(
        check_lowering(&opt_mod, &bad_bud),
        Err(DangerSignal::RegisterSpill { .. })
    ));
}

#[test]
fn knockout_e_elf_wx_gnu_stack_coordinates_and_text_opcode_tamper() {
    let (_, opt_mod, _, _, equiv) = make_kernel_with_rewrites();
    let ok_low = check_lowering(&opt_mod, &equiv);
    assert_eq!(ok_low, Ok((1, 13)));
    const RWX: [u8; 4] = (PF_R | PF_W | PF_X).to_le_bytes();
    let tampers: [fn(&mut EquivWitness); 5] = [
        |e| e.bytes[68..72].copy_from_slice(&RWX),
        |e| e.bytes[124..128].copy_from_slice(&RWX),
        |e| e.bytes[e.layout.code_offset + 12] = 0x90,
        |e| e.bytes[e.layout.code_offset + 1] = 0xFF,
        |e| e.blocks[0].byte_offset = e.layout.code_offset,
    ];
    for mutate in tampers {
        let mut bad = equiv.clone();
        mutate(&mut bad);
        let res = check_lowering(&opt_mod, &bad);
        assert!(ok_low != res && is_mal(&res));
    }
}

fn mk_eq(
    rm: RegMap,
    r: usize,
    bl: usize,
    instrs: Vec<MachineInstr>,
    fmt: BinaryFormat,
    off: usize,
    bytes: Vec<u8>,
) -> EquivWitness {
    let profile = rm.profile;
    let blk = BlockLoweringWitness {
        block_id: 0,
        region: r,
        byte_offset: 0,
        byte_len: bl,
        instrs,
    };
    let layout = BinaryLayout {
        format: fmt,
        entry_offset: 0,
        code_offset: off,
        code_len: bl,
        const_pool_len: 0,
        stack_nx: true,
        wx_enforced: true,
    };
    EquivWitness {
        profile,
        reg_map: rm,
        blocks: vec![blk],
        layout,
        bytes,
    }
}

fn aarch64_ret_eq(rm: RegMap, root: usize) -> EquivWitness {
    let (a_elf, a_off) = build_elf64_rel(EM_AARCH64, &hex("C0035FD6"));
    let a_in = vec![mi(MachineOp::Ret { vals: vec![g(0)] }, "C0035FD6").0];
    mk_eq(rm, root, 4, a_in, BinaryFormat::Elf64Rel, a_off, a_elf)
}

#[test]
fn positive_aarch64_elf_rel_and_wasm32_lowering_checks() {
    let (mut f, root, a) = fn1("ret_arg", I64, ValueDomain::top());
    f.set_results(root, vec![a]);
    let module = RvsdgModule::single(f);

    let asgn = BTreeMap::from([(a, g(0))]);
    let mut a_rm = RegMap {
        profile: ArchProfile::Aarch64Neon,
        peak_gprs: 1,
        ..Default::default()
    };
    a_rm.assignments = asgn.clone();
    assert_eq!(
        check_lowering(&module, &aarch64_ret_eq(a_rm, root)),
        Ok((1, 4))
    );

    let mut wb = [WASM_MAGIC.as_slice(), &WASM_VERSION, &[10, 3]].concat();
    let w_off = wb.len();
    wb.extend_from_slice(&[0x20, 0x00, 0x0B]);
    let mut w_rm = RegMap {
        profile: ArchProfile::Wasm32Simd128,
        peak_gprs: 1,
        ..Default::default()
    };
    w_rm.assignments = asgn;
    let w_in = vec![nd(mov(g(0), reg(0), "2000"), a).0, ret(&[g(0)]).0];
    let w_eq = mk_eq(w_rm, root, 3, w_in, BinaryFormat::Wasm32, w_off, wb);
    assert_eq!(check_lowering(&module, &w_eq), Ok((1, 3)));
}

#[test]
fn knockout_7_cross_region_live_across_clobber_rejected() {
    let (mut f, root, n_in) = fn1("theta_nested_gamma_live_across", I64, dom(1, 16));
    let (s_in, k0) = (
        f.add_param("s_in", I64, ValueDomain::top()),
        p_c(&mut f, root, 0),
    );
    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let ba = rargs(&mut f, body, &[I64, I64]);
    let (k, s) = (ba[0], ba[1]);
    let cond = p_cmp(&mut f, body, Lt, k, s);

    let (br0, br1) = (gamma_br(&mut f, body, 0, 0), gamma_br(&mut f, body, 0, 1));
    let b0_s = f.add_region_arg(br0, I64, None);
    let b0_v = p_add(&mut f, br0, b0_s, b0_s);
    f.set_results(br0, vec![b0_v]);
    let b1_s = f.add_region_arg(br1, I64, None);
    let b1_v = f.push_node(br1, I64, Op::Neg(b1_s));
    f.set_results(br1, vec![b1_v]);

    let gm = p_gm(&mut f, body, cond, &[s], &[br0, br1], &[I64]);
    let clp = proj(&mut f, body, I64, gm, 0);
    let (ns, one) = (p_add(&mut f, body, clp, k), p_c(&mut f, body, 1));
    let nk = p_add(&mut f, body, k, one);
    let cont = p_cmp(&mut f, body, Lt, nk, n_in);
    f.set_results(body, vec![cont, nk, ns]);
    let th = p_th(&mut f, root, body, &[k0, s_in], &[I64, I64]);
    let out = proj(&mut f, root, I64, th, 1);
    f.set_results(root, vec![out]);
    let m = RvsdgModule::single(f);

    let pairs = [
        (n_in, 0),
        (s_in, 1),
        (k0, 2),
        (k, 3),
        (s, 4),
        (cond, 5),
        (b0_s, 6),
        (b0_v, 6),
        (b1_s, 6),
        (b1_v, 6),
        (clp, 6),
        (ns, 4),
        (one, 5),
        (nk, 7),
        (cont, 5),
        (out, 0),
    ];
    let asgn = pairs.into_iter().map(|(n, r)| (n, g(r))).collect();
    let mut rm = RegMap {
        profile: ArchProfile::Aarch64Neon,
        assignments: asgn,
        scratch_gpr: Some(g(8)),
        peak_gprs: 8,
        ..Default::default()
    };
    rm.loop_back_edges.insert(
        body,
        vec![ParallelMove {
            dst: g(3),
            src: g(7),
        }],
    );
    let eq = aarch64_ret_eq(rm, root);
    assert_eq!(check_lowering(&m, &eq), Ok((1, 4)));

    let detail = "cross-region register clobber of enclosing live value".to_owned();
    for node in [b0_s, b0_v] {
        let mut bad = eq.clone();
        bad.reg_map.assignments.insert(node, g(3));
        assert_eq!(
            check_lowering(&m, &bad),
            Err(DangerSignal::TcbRefinementFailure {
                node,
                detail: detail.clone()
            })
        );
    }
    let mut bad_bk = eq;
    bad_bk.reg_map.loop_back_edges.insert(
        body,
        vec![ParallelMove {
            dst: g(0),
            src: g(7),
        }],
    );
    assert_eq!(
        check_lowering(&m, &bad_bk),
        Err(DangerSignal::TcbRefinementFailure { node: th, detail })
    );
}

#[test]
fn knockout_8_uninitialized_ghost_reg_rejected() {
    let (mut f, r, n_arg) = fn1("loop_def_init", I64, dom(0, 16));
    f.set_results(r, vec![n_arg]);
    let m = RvsdgModule::single(f);

    let mut l_rm = rm_avx2(&[(n_arg, g(0))], 2, 0);
    l_rm.callee_saved = vec![g(8)];
    let mk_loop = |init: bool| {
        let mut b0 = if init {
            vec![mov(g(8), imm(0), "4531C0")]
        } else {
            vec![]
        };
        b0.push(m_jmp(1));
        let b1 = vec![
            nop("90"),
            mi(m_cmp(Lt, g(8), g(8), imm(0)), "4983F800"),
            m_bif(g(8), 1),
        ];
        chkb(
            &m,
            l_rm.clone(),
            vec![(0, r, b0), (1, r, b1), (2, r, vec![ret(&[g(0)])])],
        )
    };
    let (ok_l, err_l) = (mk_loop(true), mk_loop(false));
    assert!(ok_l.is_ok() && ok_l != err_l && is_uninit(&err_l));

    // Part B: Kildall diamond meet (set intersection, not union).
    let d_rm = rm_avx2(&[(n_arg, g(0))], 2, 0);
    let mk_dia = |init_else: bool| {
        let b0 = vec![m_bif(g(0), 2), m_jmp(1)];
        let b1 = vec![mov(g(1), imm(10), "48C7C10A000000"), m_jmp(3)];
        let mut b2 = if init_else {
            vec![mov(g(1), imm(20), "48C7C114000000")]
        } else {
            vec![]
        };
        b2.push(m_jmp(3));
        let b3 = vec![mov(g(0), reg(1), "4889C8"), ret(&[g(0)])];
        chkb(
            &m,
            d_rm.clone(),
            vec![(0, r, b0), (1, r, b1), (2, r, b2), (3, r, b3)],
        )
    };
    let (ok_d, err_d) = (mk_dia(true), mk_dia(false));
    assert!(ok_d.is_ok() && ok_d != err_d && is_uninit(&err_d));
}

#[test]
fn knockout_9_no_opcode_punning_self_mov_and_simd_broadcast_rejected() {
    let (mut f, r, n_arg) = fn1("no_opcode_punning", I64, dom(0, 16));
    f.set_results(r, vec![n_arg]);
    let m = RvsdgModule::single(f);

    let mut rm = rm_avx2(&[(n_arg, g(0))], 2, 2);
    rm.callee_saved = vec![g(8)];
    let (b3, b4) = ("C4E27D58DB", "C4E27D58E3");
    let run = |a, b| {
        chk(
            &m,
            r,
            rm.clone(),
            vec![a, b, bcr(v(4), v(3), 8, b4), ret(&[g(0)])],
        )
    };
    let ok = run(nop("90"), bc(v(3), 8, b3));
    assert!(ok.is_ok(), "baseline: {ok:?}");
    for err in [
        run(mov(g(8), reg(8), "4D89C0"), bc(v(3), 8, b3)),
        run(nop("90"), bcr(v(3), v(3), 8, b3)),
    ] {
        assert!(ok != err && is_uninit(&err));
    }

    let spec = fs::read(lean_path("ZeroTcbSpec.lean")).expect("spec");
    assert_eq!(sha256_hex(&spec), ZERO_TCB_SPEC_SHA256);

    let (in_m, opt_m, safety, rws, eq) = make_kernel_with_rewrites();
    let p0 = verify_all(&in_m, &opt_m, &safety, &rws, &eq).expect("verify_all");
    let tb = &p0.trust_boundary;
    assert!(
        tb.tcb_def_init_checked
            && tb.no_opcode_punning
            && tb.packed_dbm_active
            && !tb.requires_caller_noalias
    );
    assert_eq!(
        tb.max_gprs_certified,
        ArchProfile::X86_64Avx2.budget().max_gprs
    );
    assert_eq!(
        tb.lean_refinement_mode,
        "spec_sha256_plus_differential_conformance"
    );
    assert_eq!(
        (tb.axioms_sha256.as_str(), tb.tcb_spec_sha256.as_str()),
        (ZERO_AXIOMS_SHA256, ZERO_TCB_SPEC_SHA256)
    );

    let mut mut_opt = opt_m;
    mut_opt.functions[0].add_buf(ro_buf(0, "src", I64, Some(8)));
    mut_opt.functions[0].add_buf(buf_decl(
        1,
        "dst",
        BufAccess::MutNoAlias,
        I64,
        1,
        Some(8),
        true,
        1,
    ));
    assert!(
        verify_all(&in_m, &mut_opt, &safety, &rws, &eq)
            .expect("mut")
            .trust_boundary
            .requires_caller_noalias
    );
}

#[test]
fn knockout_11_cold_spill_bounds_alias_definit_and_hot_loop_rejected() {
    let (mut f, r, x) = fn1("cold_spill_knockout", I64, dom(0, 50));
    let y = f.add_param("y", I64, dom(1, 50));
    let (a, b) = (p_add(&mut f, r, x, y), f.push_node(r, I64, Op::Sub(x, y)));
    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let (b_arg, b_one) = (f.add_region_arg(body, I64, None), p_c(&mut f, body, 1));
    let b_nx = p_add(&mut f, body, b_arg, b_one);
    let b_c = p_cmp(&mut f, body, Lt, b_nx, b_one);
    f.set_results(body, vec![b_c, b_nx]);
    let (th, out) = (p_th(&mut f, r, body, &[x], &[I64]), p_add(&mut f, r, a, b));
    f.set_results(r, vec![out]);
    let m = RvsdgModule::single(f);

    let mut rm = rm_avx2(&[(x, g(0)), (y, g(1)), (th, g(2)), (out, g(0))], 4, 0);
    rm.stack_slots = BTreeMap::from([(a, 0u16), (b, 1u16)]);
    (rm.frame_bytes, rm.spills) = (16, 2);

    let ld1 = "488B5C2408";
    let mk = |l1: &str, rgn: usize| {
        let ops = vec![
            sp_st(0, g(0), a, "4889442400"),
            sp_st(1, g(1), b, "48894C2408"),
            sp_ld(g(2), 0, a, "488B542400"),
            sp_ld(g(3), 1, b, l1),
            alu(Add, g(2), g(2), reg(3), 64, "4801DA"),
            nd(mov(g(0), reg(2), "4889D0"), out),
            ret(&[g(0)]),
        ];
        vec![(0, rgn, ops)]
    };
    assert_eq!(chkb(&m, rm.clone(), mk(ld1, r)), Ok((1, 27)));

    let (mut oob, mut unal, mut ali) = (rm.clone(), rm.clone(), rm.clone());
    (
        oob.stack_slots.insert(b, 2),
        unal.frame_bytes = 24,
        ali.stack_slots.insert(b, 0),
    );
    [oob, unal, ali]
        .into_iter()
        .for_each(|bad| assert!(is_ref(&chkb(&m, bad, mk(ld1, r)))));
    assert!(is_mal(&chkb(&m, rm.clone(), mk("488B5C2410", r))));

    let mut uninit = mk(ld1, r);
    uninit[0].2.remove(1);
    assert!(is_ref(&chkb(&m, rm.clone(), uninit)));
    let mut hot = rm.clone();
    hot.hot_spills = 1;
    assert!(matches!(
        chkb(&m, hot, mk(ld1, r)),
        Err(DangerSignal::RegisterSpill { .. })
    ));
    assert!(matches!(
        chkb(&m, rm, mk(ld1, body)),
        Err(DangerSignal::RegisterSpill { .. })
    ));
}

#[test]
fn knockout_13_track3_host_barrier_and_cold_spill_seams() {
    let (mut f, r, x) = fn1("seam_verify", I64, ValueDomain::top());
    let y = f.add_param("y", I64, ValueDomain::top());
    let (a, b) = (p_add(&mut f, r, x, y), f.push_node(r, I64, Op::Sub(x, y)));
    let out = p_add(&mut f, r, a, b);
    f.set_results(r, vec![out]);
    let m = RvsdgModule::single(f);

    let mut rm = rm_avx2(&[(x, g(0)), (y, g(1)), (out, g(0))], 4, 0);
    rm.stack_slots = BTreeMap::from([(a, 0u16), (b, 16u16)]);
    (rm.frame_bytes, rm.spills, rm.scratch_gpr) = (144, 2, Some(g(7)));
    let run = |rm_in: RegMap, bar: &str, m00: bool| {
        let (s0, l0) = if m00 {
            ("48890424", "4C8B1424")
        } else {
            ("4889442400", "4C8B542400")
        };
        let ops = vec![
            mi(m_hb(0, vec![g(0)]), bar),
            sp_st(0, g(0), a, s0),
            sp_st(16, g(1), b, "48898C2480000000"),
            sp_ld(g(7), 0, a, l0),
            sp_ld(g(6), 16, b, "4C8B8C2480000000"),
            alu(Add, g(7), g(7), reg(6), 64, "4D01CA"),
            nd(mov(g(0), reg(7), "4C89D0"), out),
            ret(&[g(0)]),
        ];
        chk(&m, r, rm_in, ops)
    };
    assert_eq!(run(rm.clone(), "90", true), Ok((1, 32)));
    assert_eq!(run(rm.clone(), "0F1F440000", false), Ok((1, 38)));
    assert_eq!(run(rm.clone(), "0FAEF0", true), Ok((1, 34)));
    assert!(is_mal(&run(rm.clone(), "0FAE00", true)));
    let mut bad = rm;
    bad.assignments.insert(y, g(0));
    assert!(is_ref(&run(bad, "90", true)));
}

fn scratch_mod_rm(with_param: bool) -> (RvsdgModule, RegMap) {
    let mut f = Function::new("w8_scratch_kernel");
    f.bufs.push(mut_buf(0, "dst", F32, Some(64)));
    let asgn = if with_param {
        vec![(f.add_param("n", I64, dom(0, 8192)), g(1))]
    } else {
        vec![]
    };
    f.set_results(f.root_region, vec![]);
    let mut rm = rm_avx2(&asgn, 4, 1);
    rm.buf_regs.insert(0, g(4));
    (rm.callee_saved, rm.frame_bytes) = (vec![g(8)], 4160);
    (RvsdgModule::single(f), rm)
}

fn cs_op(opc: u8, cs: [u8; 4]) -> Inst {
    nop(&[0x48, opc, 0x9C, 0x24, cs[0], cs[1], cs[2], cs[3]][..])
}
fn cmp_imm(rm_b: u8, lim: i64) -> Vec<u8> {
    let lb = (lim as i32).to_le_bytes();
    vec![0x48, 0x81, rm_b, lb[0], lb[1], lb[2], lb[3]]
}
fn epi_pairs(cs: [u8; 4]) -> Vec<Inst> {
    vec![
        cs_op(0x8B, cs),
        nop("C5F877"),
        nop("4889EC"),
        nop("5D"),
        ret(&[]),
    ]
}

fn base_blks(r: usize, lim: i64, pf: &str) -> Blks {
    let b0 = vec![
        nop("55"),
        nop("4889E5"),
        nop("4883E4E0"),
        nop("4881EC40100000"),
        nop("48899C2400100000"),
        mov(g(0), imm(0), "31C0"),
        mov(g(5), imm(0), "4531C0"),
        alu(Add, g(0), g(0), imm(64), 64, "4883C040"),
        ld(v(0), 0, imm(0), F32, "C5FC1007"),
        br(Ult, g(0), imm(lim), 2, cmp_imm(0xF8, lim)),
        br(Ult, g(0), imm(lim), 2, "0F8205000000"),
    ];
    let cs = 4096i32.to_le_bytes();
    let mut b2 = vec![
        st(u8::MAX, reg(0), v(0), F32, "C5FC11440420"),
        ld(v(0), u8::MAX, imm(0), F32, "C5FC100424"),
        nop(pf),
    ];
    b2.extend(epi_pairs(cs));
    vec![(0, r, b0), (1, r, epi_pairs(cs)), (2, r, b2)]
}

#[test]
fn w8_veto1_positive_baseline_and_five_negative_knockouts() {
    let ((m, rm), (pm, prm)) = (scratch_mod_rm(false), scratch_mod_rm(true));
    let (r, pr, cs) = (
        m.functions[0].root_region,
        pm.functions[0].root_region,
        4096i32.to_le_bytes(),
    );
    let ok = chkb(&m, rm.clone(), base_blks(r, 4033, "420F184C0740"));
    assert!(ok.is_ok(), "VETO-1 baseline: {ok:?}");

    let rcx_st = || st(u8::MAX, reg(1), v(0), F32, "C5FC11440C20");
    let b0_pre = || {
        let mut b0 = base_blks(pr, 4033, "0F184F40").remove(0).2;
        b0.truncate(b0.len() - 2);
        b0
    };
    let run_pg = |lim: i64, k: CmpKind, jcc: u8, post_add: bool| {
        let mut b0 = b0_pre();
        b0.extend([
            br(k, g(1), imm(lim), 2, cmp_imm(0xF9, lim)),
            br(k, g(1), imm(lim), 2, &[0x0F, jcc, 5, 0, 0, 0][..]),
        ]);
        if post_add {
            b0.push(alu(Add, g(1), g(1), imm(64), 64, "4883C140"));
        }
        let mut b2 = vec![rcx_st()];
        b2.extend(epi_pairs(cs));
        chkb(
            &pm,
            prm.clone(),
            vec![(0, pr, b0), (1, pr, epi_pairs(cs)), (2, pr, b2)],
        )
    };
    let ok_p = run_pg(4033, Ult, 0x82, false);
    assert!(ok_p.is_ok(), "param Ult 4033: {ok_p:?}");
    for (lbl, lim, k, jcc, pa) in [
        ("a1_4034", 4034, Ult, 0x82, false),
        ("a3_lt", 4033, Lt, 0x8C, false),
        ("esc3_add", 4033, Ult, 0x82, true),
    ] {
        let res = run_pg(lim, k, jcc, pa);
        assert!(res.is_err() && res.is_ok() != ok_p.is_ok(), "{lbl}");
    }

    for (lbl, extra) in [
        ("a2_ung", None),
        ("esc1_nop", Some(alu(And, g(1), g(1), imm(0), 64, "90"))),
    ] {
        let mut b0 = b0_pre();
        if let Some(op) = extra {
            b0.push(op);
        }
        let mut b1 = vec![rcx_st()];
        b1.extend(epi_pairs(cs));
        let res = chkb(&pm, prm.clone(), vec![(0, pr, b0), (1, pr, b1)]);
        assert!(res.is_err() && res.is_ok() != ok.is_ok(), "{lbl}");
    }

    for (lbl, pf) in [
        ("c_mod3", "0F18CF"),
        ("d1_r0", "0F184740"),
        ("d2_r2", "0F185740"),
        ("d3_66", "660F184F40"),
        ("e1_r9b", "410F184940"),
        ("e2_r9i", "420F184C0F40"),
    ] {
        let res = chkb(&m, rm.clone(), base_blks(r, 4033, pf));
        assert!(res.is_err() && res.is_ok() != ok.is_ok(), "{lbl}");
    }

    let tampers: [(&str, fn(&mut Blks)); 6] = [
        ("b1_ret", |b| b[1].2 = vec![ret(&[])]),
        ("b2_rbp", |b| b[2].2.insert(0, mov(g(9), imm(0), "31ED"))),
        ("b3_raw", |b| b[2].2.insert(0, nop("4889C5"))),
        ("esc2a", |b| b[2].2.insert(0, nop("4889842400100000"))),
        ("esc2b", |b| b[2].2 = vec![m_jmp(0)]),
        ("esc2c", |b| {
            b[2].2
                .insert(0, st(0, imm(0), v(0), F32, "C5FC11842400100000"))
        }),
    ];
    for (lbl, mutate) in tampers {
        let mut blks = base_blks(r, 4033, "0F184F40");
        mutate(&mut blks);
        let res = chkb(&m, rm.clone(), blks);
        assert!(res.is_err() && res.is_ok() != ok.is_ok(), "{lbl}");
    }
}

#[test]
fn w8_amend_probed_stack_128k_and_avx2_pack_extend_knockouts() {
    let (m, rm) = scratch_mod_rm(false);
    let r = m.functions[0].root_region;
    let run_p = |fb: u32, pseq: Vec<Inst>| {
        let mut r2 = rm.clone();
        r2.frame_bytes = fb;
        let cs = (fb as i32 - 64).to_le_bytes();
        let mut b0 = vec![nop("55"), nop("4889E5"), nop("4883E4E0")];
        b0.extend(pseq);
        b0.extend([
            cs_op(0x89, cs),
            mov(g(0), imm(0), "31C0"),
            ld(v(0), 0, imm(0), F32, "C5FC1007"),
            br(Ult, g(0), imm(77_761), 2, cmp_imm(0xF8, 77_761)),
            br(Ult, g(0), imm(77_761), 2, "0F8205000000"),
        ]);
        let mut b2 = vec![st(u8::MAX, reg(0), v(0), F32, "C5FC11440420")];
        b2.extend(epi_pairs(cs));
        chkb(&m, r2, vec![(0, r, b0), (1, r, epi_pairs(cs)), (2, r, b2)])
    };

    let mk_p = |pages: usize, rem: u8| {
        let mut p = Vec::with_capacity(pages * 2 + 1);
        for _ in 0..pages {
            p.extend([nop("4881EC00100000"), nop("48892C24")]);
        }
        p.push(nop(&[0x48, 0x83, 0xEC, rem][..]));
        p
    };
    let good = mk_p(19, 0x40);
    let ok_p = run_p(77_888, good.clone());
    assert!(ok_p.is_ok(), "77,888 B probed: {ok_p:?}");

    let mut skip = vec![nop("4881EC00200000"), nop("48892C24")];
    skip.extend(mk_p(17, 0x40));
    let mut miss = good;
    miss[1] = nop("90");
    for (lbl, fb, seq) in [
        ("p1_skip", 77_888, skip),
        ("p2_miss", 77_888, miss),
        ("p3_128k", 131_104, mk_p(32, 0x20)),
    ] {
        let res = run_p(fb, seq);
        assert!(res.is_err() && res.is_ok() != ok_p.is_ok(), "{lbl}");
    }

    let mut vrm = rm_avx2(&[], 1, 3);
    vrm.buf_regs.insert(0, g(4));
    let run_v = |ops| chk(&m, r, vrm.clone(), ops);
    let pk = |opc| {
        let op = MachineOp::SimdPack {
            dst: v(2),
            lhs: v(1),
            rhs: v(0),
            src_ty: I32,
            dst_ty: U16,
            saturating: true,
        };
        mi(op, &[0xC4, 0xE2, 0x75, opc, 0xD0][..])
    };
    let (l16, l32) = (
        |opc| ld(v(0), 0, imm(0), U16, &[0xC4, 0xE2, 0x7D, opc, 7][..]),
        |opc| ld(v(1), 0, imm(0), U32, &[0xC4, 0xE2, 0x7D, opc, 0x0F][..]),
    );

    let ok_v = run_v(vec![
        l16(0x33),
        l32(0x35),
        pk(0x2B),
        nop("C5F877"),
        ret(&[]),
    ]);
    assert!(ok_v.is_ok(), "AVX2 0x33/0x35/0x2B: {ok_v:?}");
    let v_bads = [
        ("pun_2a", vec![l16(0x33), l32(0x35), pk(0x2A), ret(&[])]),
        ("pun_31", vec![l16(0x31), ret(&[])]),
        ("pun_34", vec![l32(0x34), ret(&[])]),
    ];
    for (lbl, ops) in v_bads {
        let res = run_v(ops);
        assert!(res.is_err() && res.is_ok() != ok_v.is_ok(), "{lbl}");
    }
}

#[test]
fn w15_buf_len_root_only_and_immortal_counterfactual_laws() {
    let mk_theta_ir = |immortal: bool| {
        let (mut f, root, n_in) = fn1("root_len_theta", I64, dom(1, 16));
        f.add_buf(ro_buf(0, "buf", I64, None));
        let k0 = p_c(&mut f, root, 0);
        let slen = f.push_node(root, I64, Op::SliceLen(0));
        let cmp_r = p_cmp(&mut f, root, Lt, slen, n_in);
        let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
        let k = rargs(&mut f, body, &[I64])[0];
        let one = p_c(&mut f, body, 1);
        let nk = p_add(&mut f, body, k, one);
        let cont = p_cmp(&mut f, body, Lt, nk, if immortal { slen } else { n_in });
        f.set_results(body, vec![cont, nk]);
        let th = p_th(&mut f, root, body, &[k0], &[I64]);
        let out = proj(&mut f, root, I64, th, 0);
        f.set_results(root, vec![out]);
        (
            RvsdgModule::single(f),
            root,
            body,
            (n_in, k0, cmp_r, k, one, nk, cont, out),
        )
    };

    let (m_ok, root, body, (n_in, k0, cmp_r, k, one, nk, cont, out)) = mk_theta_ir(false);
    let mut rm = rm_avx2(
        &[
            (n_in, g(1)),
            (k0, g(2)),
            (cmp_r, g(3)),
            (k, g(4)),
            (one, g(8)),
            (nk, g(5)),
            (cont, g(3)),
            (out, g(0)),
        ],
        9,
        0,
    );
    rm.callee_saved = vec![g(8)];
    rm.buf_regs.insert(0, g(7));
    rm.buf_len_regs.insert(0, g(8));
    rm.loop_back_edges.insert(
        body,
        vec![ParallelMove {
            dst: g(4),
            src: g(5),
        }],
    );

    let b0 = vec![
        nop("55"),
        nop("4889E5"),
        mi(
            MachineOp::StackArgLoad {
                dst: g(8),
                arg_index: 6,
            },
            "4C8B4510",
        ),
        nd(mov(g(2), imm(0), "31D2"), k0),
        mi_n(m_cmp(Lt, g(3), g(8), reg(1)), cmp_r, "4939C8"),
        mov(g(4), reg(2), "4889D6"),
        m_jmp(1),
    ];
    let b1 = vec![
        nd(mov(g(8), imm(1), "49C7C001000000"), one),
        nd(alu(Add, g(5), g(4), reg(8), 64, "4C01C6"), nk),
        mi_n(m_cmp(Lt, g(3), g(5), reg(1)), cont, "4839CE"),
        m_bif(g(3), 1),
    ];
    let b2 = vec![
        mov(g(8), reg(5), "4989E8"),
        nd(mov(g(0), reg(8), "4C89C0"), out),
        ret(&[g(0)]),
    ];
    let blks = vec![
        (0, root, b0.clone()),
        (1, body, b1.clone()),
        (2, root, b2.clone()),
    ];

    // Case 1 (GOOD): RootOnly(0) consumed before Theta and reused in ThetaBody & post-loop b2.
    let ok_res = chkb(&m_ok, rm.clone(), blks.clone());
    assert!(
        ok_res.is_ok(),
        "RootOnly ThetaBody + post-loop reuse: {ok_res:?}"
    );

    // Case 2 (KNOCKOUT A): RootOnly(0) clobbered before last_use(SliceLen(0)) (block + RVSDG).
    let mut b0_clobber = b0.clone();
    b0_clobber.insert(4, mov(g(8), imm(0), "4531C0"));
    let clobber_blk = chkb(
        &m_ok,
        rm.clone(),
        vec![
            (0, root, b0_clobber),
            (1, body, b1.clone()),
            (2, root, b2.clone()),
        ],
    );
    assert!(
        clobber_blk.is_err() && ok_res.is_ok() != clobber_blk.is_ok(),
        "{clobber_blk:?}"
    );
    let mut rm_overlap = rm.clone();
    rm_overlap.assignments.insert(k0, g(8));
    let clobber_rv = chkb(&m_ok, rm_overlap, blks.clone());
    assert!(
        clobber_rv.is_err() && ok_res.is_ok() != clobber_rv.is_ok(),
        "{clobber_rv:?}"
    );

    // Case 3 (KNOCKOUT B): Immortal(0) clobbered in ThetaBody or loop_back_edges.
    let (rm7, b0_7, b1_7, b2_7) = (rm.clone(), b0.clone(), b1.clone(), b2.clone());
    let (m_imm, _, imm_body, (_, _, _, _, imm_one, _, _, _)) = mk_theta_ir(true);
    let imm_theta = chkb(&m_imm, rm.clone(), blks);
    assert!(
        imm_theta.is_err() && ok_res.is_ok() != imm_theta.is_ok(),
        "{imm_theta:?}"
    );
    let mut rm_imm_bk = rm;
    rm_imm_bk.assignments.insert(imm_one, g(6));
    rm_imm_bk.loop_back_edges.insert(
        imm_body,
        vec![
            ParallelMove {
                dst: g(4),
                src: g(5),
            },
            ParallelMove {
                dst: g(8),
                src: g(5),
            },
        ],
    );
    let mut b1_imm = b1;
    b1_imm[0] = nd(mov(g(6), imm(1), "48C7C601000000"), imm_one);
    b1_imm[1] = nd(alu(Add, g(5), g(4), reg(6), 64, "4801F6"), nk);
    let imm_bk = chkb(
        &m_imm,
        rm_imm_bk,
        vec![(0, root, b0), (1, imm_body, b1_imm), (2, root, b2)],
    );
    assert!(
        imm_bk.is_err() && ok_res.is_ok() != imm_bk.is_ok(),
        "{imm_bk:?}"
    );

    // Case 4 (#2906/#2909): Legal bi == 0 intra-block post-death reclamation vs premature clobber.
    let (mut f4, r4, n4) = fn1("bi0_reclaim", I64, dom(1, 16));
    f4.add_buf(ro_buf(0, "buf", I64, None));
    let sl4 = f4.push_node(r4, I64, Op::SliceLen(0));
    let cmp4 = p_cmp(&mut f4, r4, Lt, sl4, n4);
    let c0 = p_c(&mut f4, r4, 0);
    let c1 = p_c(&mut f4, r4, 1);
    let sum4 = p_add(&mut f4, r4, c0, c1);
    f4.set_results(r4, vec![sum4]);
    let m4 = RvsdgModule::single(f4);
    let mut rm4 = rm_avx2(
        &[
            (n4, g(1)),
            (cmp4, g(3)),
            (c0, g(8)),
            (c1, g(2)),
            (sum4, g(8)),
        ],
        9,
        0,
    );
    rm4.callee_saved = vec![g(8)];
    rm4.buf_regs.insert(0, g(7));
    rm4.buf_len_regs.insert(0, g(8));
    let bi0_ok = chk(
        &m4,
        r4,
        rm4.clone(),
        vec![
            mov(g(8), reg(1), "4989C8"),
            mi_n(m_cmp(Lt, g(3), g(8), reg(1)), cmp4, "4939C8"),
            nd(mov(g(8), imm(0), "4531C0"), c0),
            nd(mov(g(2), imm(1), "BA01000000"), c1),
            nd(alu(Add, g(8), g(8), reg(2), 64, "4901D0"), sum4),
            ret(&[g(8)]),
        ],
    );
    assert!(bi0_ok.is_ok(), "bi==0 post-death reclamation: {bi0_ok:?}");
    let bi0_bad = chk(
        &m4,
        r4,
        rm4.clone(),
        vec![
            mov(g(8), reg(1), "4989C8"),
            nd(mov(g(8), imm(0), "4531C0"), c0),
            mi_n(m_cmp(Lt, g(3), g(8), reg(1)), cmp4, "4939C8"),
            nd(mov(g(2), imm(1), "BA01000000"), c1),
            nd(alu(Add, g(8), g(8), reg(2), 64, "4901D0"), sum4),
            ret(&[g(8)]),
        ],
    );
    assert!(
        bi0_bad.is_err() && bi0_ok.is_ok() != bi0_bad.is_ok(),
        "{bi0_bad:?}"
    );

    // Case 5 (as32): Same-source_node multi-instr consumer positive & counterfactual knockout.
    let mut rm5 = rm4;
    rm5.assignments.insert(cmp4, g(8));
    let multi_ok = chk(
        &m4,
        r4,
        rm5.clone(),
        vec![
            mov(g(8), reg(1), "4989C8"),
            mi_n(m_cmp(Lt, g(8), g(8), reg(1)), cmp4, "4939C8"),
            nd(mov(g(8), imm(0), "4531C0"), cmp4),
            ret(&[g(8)]),
        ],
    );
    assert!(multi_ok.is_ok(), "multi-instr consumer write: {multi_ok:?}");
    let multi_bad = chk(
        &m4,
        r4,
        rm5.clone(),
        vec![
            mov(g(8), reg(1), "4989C8"),
            nd(mov(g(8), imm(0), "4531C0"), cmp4),
            mi_n(m_cmp(Lt, g(8), g(8), reg(1)), cmp4, "4939C8"),
            ret(&[g(8)]),
        ],
    );
    assert!(
        multi_bad.is_err() && multi_ok.is_ok() != multi_bad.is_ok(),
        "{multi_bad:?}"
    );

    // Case 6: Contiguous identical (source_node, op) run vs distinct op on same source_node.
    let run_ok = chk(
        &m4,
        r4,
        rm5.clone(),
        vec![
            mov(g(8), reg(1), "4989C8"),
            mi_n(m_cmp(Lt, g(8), g(8), reg(1)), cmp4, "4939C8"),
            mi_n(m_cmp(Lt, g(8), g(8), reg(1)), cmp4, "4939C8"),
            ret(&[g(8)]),
        ],
    );
    assert!(run_ok.is_ok(), "contiguous identical run: {run_ok:?}");
    let run_bad = chk(
        &m4,
        r4,
        rm5,
        vec![
            mov(g(8), reg(1), "4989C8"),
            nd(alu(Add, g(8), g(8), reg(1), 64, "4901C8"), cmp4),
            mi_n(m_cmp(Lt, g(8), g(8), reg(1)), cmp4, "4939C8"),
            ret(&[g(8)]),
        ],
    );
    assert!(
        run_bad.is_err() && run_ok.is_ok() != run_bad.is_ok(),
        "{run_bad:?}"
    );

    // Case 7 (v0.4.6 Gate-T): Synthetic shifted buf init after Alu in root vs ABI buf / ThetaBody.
    let mut rm7 = rm7;
    rm7.buf_regs
        .insert(m_ok.functions[0].bufs.len() as u8, g(6));
    let mut b0_syn = b0_7.clone();
    b0_syn.insert(4, alu(Add, g(2), g(2), imm(0), 64, "4883C200"));
    b0_syn.insert(5, mov(g(6), reg(7), "4D89D1"));
    let syn_ok = chkb(
        &m_ok,
        rm7.clone(),
        vec![
            (0, root, b0_syn.clone()),
            (1, body, b1_7.clone()),
            (2, root, b2_7.clone()),
        ],
    );
    assert!(
        syn_ok.is_ok(),
        "synthetic shifted buf init after Alu in root: {syn_ok:?}"
    );
    let mut b0_abi = b0_7;
    b0_abi.insert(4, alu(Add, g(2), g(2), imm(0), 64, "4883C200"));
    b0_abi.insert(5, mov(g(7), reg(2), "4989D2"));
    let abi_bad = chkb(
        &m_ok,
        rm7.clone(),
        vec![
            (0, root, b0_abi),
            (1, body, b1_7.clone()),
            (2, root, b2_7.clone()),
        ],
    );
    assert!(
        abi_bad.is_err() && syn_ok.is_ok() != abi_bad.is_ok(),
        "{abi_bad:?}"
    );
    let mut b1_theta = b1_7;
    b1_theta.insert(0, mov(g(6), reg(7), "4D89D1"));
    let syn_theta_bad = chkb(
        &m_ok,
        rm7,
        vec![(0, root, b0_syn), (1, body, b1_theta), (2, root, b2_7)],
    );
    assert!(
        syn_theta_bad.is_err() && syn_ok.is_ok() != syn_theta_bad.is_ok(),
        "{syn_theta_bad:?}"
    );

    let (mut fg, rg, ng) = fn1("syn_gamma", I64, dom(1, 16));
    fg.add_buf(ro_buf(0, "buf", I64, None));
    let cz = p_c(&mut fg, rg, 0);
    let cnd = p_cmp(&mut fg, rg, Lt, cz, ng);
    let (br0, br1) = (gamma_br(&mut fg, rg, 0, 0), gamma_br(&mut fg, rg, 0, 1));
    let r0 = p_c(&mut fg, br0, 1);
    fg.set_results(br0, vec![r0]);
    let r1 = p_c(&mut fg, br1, 2);
    fg.set_results(br1, vec![r1]);
    let gm = p_gm(&mut fg, rg, cnd, &[], &[br0, br1], &[I64]);
    fg.regions[br0].kind = RegionKind::GammaBranch {
        gamma_node: gm,
        branch_idx: 0,
    };
    fg.regions[br1].kind = RegionKind::GammaBranch {
        gamma_node: gm,
        branch_idx: 1,
    };
    let gout = proj(&mut fg, rg, I64, gm, 0);
    fg.set_results(rg, vec![gout]);
    let mg = RvsdgModule::single(fg);
    let mut rmg = rm_avx2(
        &[
            (ng, g(1)),
            (cz, g(2)),
            (cnd, g(3)),
            (r0, g(4)),
            (r1, g(4)),
            (gout, g(0)),
        ],
        9,
        0,
    );
    rmg.buf_regs.insert(0, g(7));
    rmg.buf_regs.insert(1, g(6));
    let gb0 = vec![
        nd(mov(g(2), imm(0), "31D2"), cz),
        mi_n(m_cmp(Lt, g(3), g(2), reg(1)), cnd, "4839CA"),
        m_bif(g(3), 2),
    ];
    let gb1 = vec![nd(mov(g(4), imm(2), "BF02000000"), r1), m_jmp(3)];
    let gb2 = vec![
        mov(g(6), reg(7), "4D89D1"),
        nd(mov(g(4), imm(1), "BF01000000"), r0),
    ];
    let gb3 = vec![nd(mov(g(0), reg(4), "4889F8"), gout), ret(&[g(0)])];
    let syn_gamma_ok = chkb(
        &mg,
        rmg.clone(),
        vec![
            (0, rg, gb0.clone()),
            (1, br1, gb1.clone()),
            (2, br0, gb2.clone()),
            (3, rg, gb3.clone()),
        ],
    );
    assert!(
        syn_gamma_ok.is_ok(),
        "synthetic shifted buf init in non-Theta GammaBranch: {syn_gamma_ok:?}"
    );
    assert!(syn_gamma_ok.is_ok() != syn_theta_bad.is_ok());

    let mut gb2_dbl = gb2;
    gb2_dbl.insert(1, mov(g(6), reg(7), "4D89D1"));
    let syn_double_write_bad = chkb(
        &mg,
        rmg,
        vec![(0, rg, gb0), (1, br1, gb1), (2, br0, gb2_dbl), (3, rg, gb3)],
    );
    assert!(
        syn_double_write_bad.is_err() && syn_gamma_ok.is_ok() != syn_double_write_bad.is_ok(),
        "{syn_double_write_bad:?}"
    );
}
