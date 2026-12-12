#![forbid(unsafe_code)]

#[path = "common/elf_rel.rs"]
mod elf_rel;
mod lean_spec_ref;
#[path = "common/workspace.rs"]
mod workspace;

use std::collections::BTreeMap;
use std::fs;

use elf_rel::build_elf64_rel_x86;
use lean_spec_ref::{
    SpecDefInitInstr, build_equiv_single, build_guarded_load_div_kernel, mi,
    spec_check_barrett_valid, spec_check_def_init_cfg, spec_check_regmap_disjoint,
    spec_check_spill_frame, spec_derive_proof_tier, spec_guard_dominates, spec_wrap_bucket,
};
use zero::ir::util::{WASM_MAGIC, WASM_VERSION};
use zero::ir::{
    ArchProfile, AxiomId, BinaryFormat, BinaryLayout, BlockLoweringWitness, CmpKind, DangerSignal,
    ElemTy, EquivWitness, Function, MachineInstr, MachineOp, MachineOperand, NodeId, Op, ParamDecl,
    PhysReg, ProofTier, ReducedState, RegMap, RegionInvariant, RewriteStep, RewriteTrace,
    RvsdgModule, SafetyWitness, SideCondition, ValueDomain, barrett_params, wrap_domain_to_ty,
};
use zero::tcb::{
    ZERO_TCB_SPEC_SHA256 as LIB_SPEC_SHA256, check_lowering, check_rewrites, check_safety,
    sha256_hex, verify_all, verify_zero_axioms_digest,
};

const ZERO_TCB_SPEC_SHA256: &str =
    "263b56b5e03acfa64bc9d42c1ccae5224782ad1ef568a12e06bcae3a785fa0b9";

#[test]
fn spec_file_digest_axioms_and_theorems_locked() {
    let spec_path = workspace::workspace_root()
        .join("lean")
        .join("ZeroTcbSpec.lean");
    let spec_src = fs::read_to_string(&spec_path).expect("read lean/ZeroTcbSpec.lean");
    assert_eq!(
        sha256_hex(spec_src.as_bytes()),
        ZERO_TCB_SPEC_SHA256,
        "ZeroTcbSpec.lean SHA-256 mismatch"
    );

    let forbidden = [
        "sorry",
        "axiom",
        "native_decide",
        "ofReduceBool",
        "ofReduceNat",
    ];
    for tok in forbidden {
        assert!(
            !spec_src.contains(tok),
            "forbidden Lean kernel-bypass token '{tok}' found in ZeroTcbSpec.lean"
        );
    }

    let required_theorems = [
        "theorem wrap_domain_sound",
        "theorem wrap_u32_negative_contained",
        "theorem wrap_i8_overflow_contained",
        "theorem check_safety_sound",
        "theorem hoisted_load_rejected",
        "theorem check_rewrite_step_sound",
        "theorem check_rewrites_sound",
        "theorem check_regmap_sound",
        "theorem regfile_write_preserves_live",
        "theorem reg_aliasing_rejected",
        "theorem tcb_verifier_sound",
        "theorem def_init_no_ghost_reg",
        "theorem uninit_ghost_reg_rejected",
        "theorem cold_spill_slot_sound",
        "theorem cold_spill_aliasing_rejected",
        "theorem cold_spill_oob_rejected",
        "theorem stack_arg_load_disjoint_from_spill",
        "theorem vex_opcode_check_sound",
        "theorem vex_opcode_punning_rejected",
        "theorem proof_tier_unforgeable",
        "theorem scratch_panel_in_frame_sound",
        "theorem scratch_panel_disjoint_from_spill",
        "theorem prefetch_t0_encoding_sound",
        "theorem prefetch_invalid_modrm_rejected",
        "theorem evex_int_opcode_check_sound",
        "theorem evex_opcode_punning_rejected",
        "theorem stack_probe_prologue_sound",
        "theorem stack_probe_skip_or_overflow_rejected",
        "theorem avx2_pack_extend_opcode_sound",
        "theorem avx2_pack_extend_punning_rejected",
        "theorem branchless_monoid_tcb_invariant",
        "theorem branchless_inner_zero_branches",
    ];
    assert_eq!(LIB_SPEC_SHA256, ZERO_TCB_SPEC_SHA256);
    for thm in required_theorems {
        assert!(
            spec_src.contains(thm),
            "ZeroTcbSpec.lean missing required theorem declaration '{thm}'"
        );
    }

    let axioms_bytes = fs::read(
        workspace::workspace_root()
            .join("lean")
            .join("ZeroAxioms.lean"),
    )
    .expect("read lean/ZeroAxioms.lean");
    let axioms_src = std::str::from_utf8(&axioms_bytes).expect("utf8 ZeroAxioms.lean");
    for tok in ["sorry", "native_decide", "ofReduceBool", "ofReduceNat"] {
        assert!(
            !axioms_src.contains(tok),
            "forbidden Lean token '{tok}' found in ZeroAxioms.lean"
        );
    }
    for thm in [
        "theorem host_effect_barrier_sound",
        "theorem strip_mine_theta_sound",
        "theorem isle_basis_cost_sound",
        "theorem bv64_zero_xor_to_eq",
        "theorem bv64_signed_borrow_to_cmp",
        "theorem barrett_signed_branchless_eq_tdiv",
        "theorem barrett_signed_neg1_div_7",
        "theorem bv64_mul_small_const_shift_add",
        "theorem audit_fast_identity_sound",
        "theorem sgemm_tile_bounds_safe",
        "theorem u64_i128_carrier_sound",
        "theorem u64_signed_i64_wrap_unsound",
        "theorem host_effect_top_galois_sound",
        "theorem const_zero_default_unsound",
        "theorem roundEven24_error_le_one",
        "theorem sgemm_f32_float_tier_non_bitexact",
        "theorem batch_lift_0d_to_1d_sound",
        "theorem eq_zero_xor_iff_eq",
        "theorem sgemm_mr6_nr16_tile_bounds_safe",
        "theorem evex_int_and_fp_fma_sound",
        "theorem assoc_monoid_chunk_fold_eq",
        "theorem assoc_monoid_sub_knockout",
        "theorem branchless_ascii_or_sound",
        "theorem disjoint_mem_slice_commute_sound",
        "theorem overlapping_mem_slice_not_commute",
        "theorem host_io_barrier_not_commute",
        "theorem pure_dag_inline_sound",
        "theorem mutated_callee_or_aliased_buf_not_sound",
    ] {
        assert!(
            axioms_src.contains(thm),
            "ZeroAxioms.lean missing required theorem declaration '{thm}'"
        );
    }
    assert_eq!(verify_zero_axioms_digest(&axioms_bytes), Ok(()));
}

#[test]
fn differential_wrap_domain_to_ty_matches_wrap_bucket_model() {
    // Adversarial boundary 1: [-1, 0] on U32 must NOT collapse to [0, 0].
    let u32_dom = wrap_domain_to_ty(ValueDomain::range(-1, 0), ElemTy::U32);
    let u32_spec = spec_wrap_bucket(-1, 0, ElemTy::U32.bits(), ElemTy::U32.is_signed());
    assert_eq!((u32_dom.lo, u32_dom.hi), u32_spec);
    assert_eq!(u32_spec, (0, i128::from(u32::MAX)));
    assert_ne!((u32_dom.lo, u32_dom.hi), (0, 0));
    let wrapped_neg1 = ElemTy::U32.cast_i128(-1);
    assert!(u32_dom.lo <= wrapped_neg1 && wrapped_neg1 <= u32_dom.hi);

    // Adversarial boundary 2: [127, 128] on I8 crosses signed wrap boundary.
    let i8_dom = wrap_domain_to_ty(ValueDomain::range(127, 128), ElemTy::I8);
    let i8_spec = spec_wrap_bucket(127, 128, ElemTy::I8.bits(), ElemTy::I8.is_signed());
    assert_eq!((i8_dom.lo, i8_dom.hi), i8_spec);
    assert_eq!(i8_spec, (-128, 127));
    let wrapped_128 = ElemTy::I8.cast_i128(128);
    assert_eq!(wrapped_128, -128);
    assert!(i8_dom.lo <= wrapped_128 && wrapped_128 <= i8_dom.hi);

    // Differential sweep across signed and unsigned bitwidths and boundary intervals.
    let tys = [
        ElemTy::U8,
        ElemTy::I8,
        ElemTy::U16,
        ElemTy::I16,
        ElemTy::U32,
        ElemTy::I32,
    ];
    let intervals = [
        (-300i128, -290i128),
        (-129, -128),
        (-128, 127),
        (-3, -1),
        (-1, 0),
        (0, 255),
        (127, 128),
        (255, 256),
        (257, 260),
        (65535, 65536),
    ];
    for ty in tys {
        for &(lo, hi) in &intervals {
            let rust_dom = wrap_domain_to_ty(ValueDomain::range(lo, hi), ty);
            let spec_iv = spec_wrap_bucket(lo, hi, ty.bits(), ty.is_signed());
            assert_eq!(
                (rust_dom.lo, rust_dom.hi),
                spec_iv,
                "wrap_domain_to_ty diverged from ZeroTcbSpec::wrapBucket on {ty:?} [{lo}, {hi}]"
            );
            for sample in [lo, lo + (hi - lo) / 2, hi] {
                let w = ty.cast_i128(sample);
                assert!(
                    spec_iv.0 <= w && w <= spec_iv.1,
                    "concrete wrapped {w} escaped {spec_iv:?} for {ty:?} sample {sample}"
                );
            }
        }
    }
}

#[test]
fn differential_check_safety_and_hoisted_load_knockout() {
    let (valid_mod, witness, idx, _den, guard, load, root) = build_guarded_load_div_kernel();
    let ok_res = check_safety(&valid_mod, &witness);
    assert!(ok_res.is_ok(), "valid guarded kernel must pass: {ok_res:?}");

    let gpos_ok = valid_mod.functions[0].regions[root]
        .nodes
        .iter()
        .position(|&id| id == guard)
        .expect("guard position");
    let lpos_ok = valid_mod.functions[0].regions[root]
        .nodes
        .iter()
        .position(|&id| id == load)
        .expect("load position");
    assert!(spec_guard_dominates(gpos_ok, lpos_ok));

    // Knockout 1: Hoist the Load node ABOVE its dominating BoundsCheck guard.
    let mut hoisted_mod = valid_mod.clone();
    hoisted_mod.functions[0].regions[root]
        .nodes
        .swap(gpos_ok, lpos_ok);
    let gpos_bad = hoisted_mod.functions[0].regions[root]
        .nodes
        .iter()
        .position(|&id| id == guard)
        .expect("guard position after swap");
    let lpos_bad = hoisted_mod.functions[0].regions[root]
        .nodes
        .iter()
        .position(|&id| id == load)
        .expect("load position after swap");
    assert!(!spec_guard_dominates(gpos_bad, lpos_bad));
    let hoisted_res = check_safety(&hoisted_mod, &witness);
    assert_ne!(ok_res, hoisted_res);
    assert_eq!(
        hoisted_res,
        Err(DangerSignal::HoistedPastGuard {
            node: load,
            guard,
            region: root,
        })
    );

    // Knockout 2: Relax idx upper bound to 16 (OOB) in both params and witness.
    let mut oob_mod = valid_mod.clone();
    oob_mod.functions[0].params[0].domain = ValueDomain::range(0, 16);
    let mut oob_wit = witness.clone();
    let inv = oob_wit.regions.get_mut(&root).expect("root inv");
    inv.entry_state = ReducedState::top();
    inv.entry_state.meet_domain(idx, ValueDomain::range(0, 16));
    inv.entry_state.meet_domain(_den, ValueDomain::range(1, 8));
    inv.entry_state
        .memory
        .allocs
        .insert(0, zero::ir::AllocState::initial(16, true));
    inv.entry_state.memory.alias_groups.insert(0, 0);
    let oob_res = check_safety(&oob_mod, &oob_wit);
    assert_ne!(ok_res, oob_res);
    assert!(matches!(oob_res, Err(DangerSignal::FaultOob { .. })));

    // Knockout 3: Allow divisor den = 0 -> FaultDiv0.
    let mut div0_mod = valid_mod;
    div0_mod.functions[0].params[1].domain = ValueDomain::range(0, 8);
    let mut div0_wit = witness;
    let inv2 = div0_wit.regions.get_mut(&root).expect("root inv");
    inv2.entry_state = ReducedState::top();
    inv2.entry_state.meet_domain(idx, ValueDomain::range(0, 15));
    inv2.entry_state.meet_domain(_den, ValueDomain::range(0, 8));
    inv2.entry_state
        .memory
        .allocs
        .insert(0, zero::ir::AllocState::initial(16, true));
    inv2.entry_state.memory.alias_groups.insert(0, 0);
    let div0_res = check_safety(&div0_mod, &div0_wit);
    assert_ne!(ok_res, div0_res);
    assert!(matches!(div0_res, Err(DangerSignal::FaultDiv0 { .. })));
}

#[test]
fn differential_check_lowering_reg_aliasing_and_rewrite_knockouts() {
    let mut f = Function::new("reg_and_rewrite_probe");
    f.params = vec![
        ParamDecl {
            name: "a".to_owned(),
            ty: ElemTy::I64,
            domain: ValueDomain::range(0, 1000),
            buf: None,
        },
        ParamDecl {
            name: "b".to_owned(),
            ty: ElemTy::I64,
            domain: ValueDomain::range(1, 100),
            buf: None,
        },
    ];
    f.return_tys = vec![ElemTy::I64];

    let root = f.root_region;
    let a = f.add_region_arg(root, ElemTy::I64, None);
    let b = f.add_region_arg(root, ElemTy::I64, None);
    let c3 = f.push_node(root, ElemTy::I64, Op::ConstInt(3));
    let div_node = f.push_node(root, ElemTy::I64, Op::Div(a, c3));
    let sum = f.push_node(root, ElemTy::I64, Op::Add(div_node, b));
    f.set_results(root, vec![sum]);

    let (mul_const, shift) = barrett_params(3, 1000).expect("valid barrett params");
    let mut opt_f = Function::new("reg_and_rewrite_probe");
    opt_f.params = f.params.clone();
    opt_f.return_tys = f.return_tys.clone();
    let opt_root = opt_f.root_region;
    let oa = opt_f.add_region_arg(opt_root, ElemTy::I64, None);
    let ob = opt_f.add_region_arg(opt_root, ElemTy::I64, None);
    let _oc3 = opt_f.push_node(opt_root, ElemTy::I64, Op::ConstInt(3));
    let odiv = opt_f.push_node(
        opt_root,
        ElemTy::I64,
        Op::BarrettDiv {
            val: oa,
            divisor: 3,
            mul_const,
            shift,
            signed: false,
        },
    );
    let osum = opt_f.push_node(opt_root, ElemTy::I64, Op::Add(odiv, ob));
    opt_f.set_results(opt_root, vec![osum]);

    let in_mod = RvsdgModule::single(f);
    let opt_mod = RvsdgModule::single(opt_f);

    let mut entry = ReducedState::top();
    entry.meet_domain(a, ValueDomain::range(0, 1000));
    entry.meet_domain(b, ValueDomain::range(1, 100));
    let mut exit = entry.clone();
    exit.values.insert(c3, ValueDomain::exact(3));
    exit.values.insert(div_node, ValueDomain::range(0, 333));
    exit.values.insert(sum, ValueDomain::range(1, 433));

    let mut regions = BTreeMap::new();
    regions.insert(
        root,
        RegionInvariant {
            region: root,
            entry_state: entry,
            exit_state: exit,
            loop_invariant: None,
        },
    );
    let safety = SafetyWitness {
        function_name: "reg_and_rewrite_probe".to_owned(),
        regions,
        obligations: Vec::new(),
    };
    assert!(check_safety(&in_mod, &safety).is_ok());

    let trace = RewriteTrace {
        steps: vec![RewriteStep {
            region: root,
            before_node: div_node,
            after_node: odiv,
            axiom: AxiomId::BarrettUnsigned,
            side_conditions: vec![SideCondition::BarrettValid {
                divisor: 3,
                max_x: 1000,
                mul_const,
                shift,
            }],
        }],
    };
    assert!(spec_check_barrett_valid(
        3,
        1000,
        mul_const as u128,
        u32::from(shift)
    ));
    let ok_rew = check_rewrites(&in_mod, &opt_mod, &safety, &trace);
    assert_eq!(ok_rew, Ok(1));

    // Knockout 1 (Rewrite): off-by-1 Barrett multiplier fails both Lean model and Rust TCB.
    let mut bad_trace = trace.clone();
    if let SideCondition::BarrettValid { mul_const: m, .. } =
        &mut bad_trace.steps[0].side_conditions[0]
    {
        *m -= 1;
    }
    assert!(!spec_check_barrett_valid(
        3,
        1000,
        (mul_const - 1) as u128,
        u32::from(shift)
    ));
    let bad_rew = check_rewrites(&in_mod, &opt_mod, &safety, &bad_trace);
    assert_ne!(ok_rew, bad_rew);
    assert!(matches!(
        bad_rew,
        Err(DangerSignal::TcbRefinementFailure { .. })
    ));

    // Lowering & Register Disjointness differential check using minimal valid WASM32 container.
    let mut wasm_bytes = Vec::new();
    wasm_bytes.extend_from_slice(&WASM_MAGIC);
    wasm_bytes.extend_from_slice(&WASM_VERSION);
    wasm_bytes.push(10);
    wasm_bytes.push(3);
    let code_off = wasm_bytes.len();
    wasm_bytes.extend_from_slice(&[0x20, 0x00, 0x0B]);

    let mut assignments = BTreeMap::new();
    assignments.insert(oa, PhysReg::gpr(0));
    assignments.insert(ob, PhysReg::gpr(1));
    assignments.insert(odiv, PhysReg::gpr(0));
    assignments.insert(osum, PhysReg::gpr(0));

    let live_ranges_ok = [
        (oa, 0usize, 2usize, PhysReg::gpr(0)),
        (ob, 0, 3, PhysReg::gpr(1)),
        (odiv, 2, 3, PhysReg::gpr(0)),
        (osum, 3, 4, PhysReg::gpr(0)),
    ];
    let wasm_max_gprs = ArchProfile::Wasm32Simd128.budget().max_gprs;
    assert!(spec_check_regmap_disjoint(&live_ranges_ok, wasm_max_gprs));

    let equiv = EquivWitness {
        profile: ArchProfile::Wasm32Simd128,
        reg_map: RegMap {
            profile: ArchProfile::Wasm32Simd128,
            assignments,
            peak_gprs: 2,
            ..Default::default()
        },
        blocks: vec![BlockLoweringWitness {
            block_id: 0,
            region: opt_root,
            byte_offset: 0,
            byte_len: 3,
            instrs: vec![
                MachineInstr {
                    op: MachineOp::Mov {
                        dst: PhysReg::gpr(0),
                        src: MachineOperand::Reg(PhysReg::gpr(0)),
                    },
                    source_node: Some(oa),
                    byte_len: 2,
                },
                MachineInstr {
                    op: MachineOp::Ret {
                        vals: vec![PhysReg::gpr(0)],
                    },
                    source_node: None,
                    byte_len: 1,
                },
            ],
        }],
        layout: BinaryLayout {
            format: BinaryFormat::Wasm32,
            entry_offset: 0,
            code_offset: code_off,
            code_len: 3,
            const_pool_len: 0,
            stack_nx: true,
            wx_enforced: true,
        },
        bytes: wasm_bytes,
    };
    let ok_low = check_lowering(&opt_mod, &equiv);
    assert_eq!(ok_low, Ok((1, 3)));

    // Knockout 2 (RegMap aliasing): oa and ob are both live at pos 0..2, assign both to gpr(0).
    let live_ranges_alias = [
        (oa, 0usize, 2usize, PhysReg::gpr(0)),
        (ob, 0, 3, PhysReg::gpr(0)),
        (odiv, 2, 3, PhysReg::gpr(0)),
        (osum, 3, 4, PhysReg::gpr(0)),
    ];
    assert!(!spec_check_regmap_disjoint(
        &live_ranges_alias,
        wasm_max_gprs
    ));
    let mut bad_alias = equiv.clone();
    bad_alias.reg_map.assignments.insert(ob, PhysReg::gpr(0));
    let alias_res = check_lowering(&opt_mod, &bad_alias);
    assert_ne!(ok_low, alias_res);
    assert!(matches!(
        alias_res,
        Err(DangerSignal::TcbRefinementFailure { .. })
    ));

    // Knockout 3 (RegMap budget overflow): register index >= max_gprs rejected by both.
    let live_ranges_budget = [
        (oa, 0usize, 2usize, PhysReg::gpr(0)),
        (ob, 0, 3, PhysReg::gpr(wasm_max_gprs as u8)),
    ];
    assert!(!spec_check_regmap_disjoint(
        &live_ranges_budget,
        wasm_max_gprs
    ));
    let mut bad_budget = equiv;
    bad_budget
        .reg_map
        .assignments
        .insert(ob, PhysReg::gpr(wasm_max_gprs as u8));
    let budget_res = check_lowering(&opt_mod, &bad_budget);
    assert_ne!(ok_low, budget_res);
    assert!(matches!(
        budget_res,
        Err(DangerSignal::TcbRefinementFailure { .. })
    ));
}

#[test]
fn differential_verify_def_init_matches_lean_cfg_model() {
    let mut f = Function::new("def_init_conformance");
    f.params = vec![ParamDecl {
        name: "x".to_owned(),
        ty: ElemTy::I64,
        domain: ValueDomain::top(),
        buf: None,
    }];
    f.return_tys = vec![ElemTy::I64];
    let root = f.root_region;
    let x = f.add_region_arg(root, ElemTy::I64, None);
    f.set_results(root, vec![x]);
    let module = RvsdgModule::single(f);

    let r0 = PhysReg::gpr(0);
    let r8 = PhysReg::gpr(8);
    let mut assignments = BTreeMap::new();
    assignments.insert(x, r0);
    let reg_map = RegMap {
        profile: ArchProfile::X86_64Avx2,
        assignments,
        callee_saved: vec![r8],
        peak_gprs: 2,
        ..Default::default()
    };

    let mut entry_live = vec![false; 14];
    entry_live[0] = true;

    // Clean loop: block 0 initializes r8, jumps to header block 1 (NopMarker + cmp + jnz),
    // falls through to block 2 ret r0.
    let spec_ok = vec![
        vec![
            SpecDefInitInstr::Op {
                srcs: vec![],
                dst: Some(8),
            },
            SpecDefInitInstr::Jump { target: 1 },
        ],
        vec![
            SpecDefInitInstr::Noop,
            SpecDefInitInstr::Op {
                srcs: vec![8],
                dst: Some(8),
            },
            SpecDefInitInstr::BranchIf { cond: 8, target: 1 },
        ],
        vec![SpecDefInitInstr::Ret],
    ];
    assert!(spec_check_def_init_cfg(&spec_ok, &entry_live, 14));

    let code_ok = vec![
        0x45, 0x31, 0xC0, // xor r8d, r8d
        0xE9, 0x00, 0x00, 0x00, 0x00, // jmp rel32
        0x90, // nop (Prefetch marker)
        0x49, 0x83, 0xF8, 0x00, // cmp r8, 0
        0x0F, 0x85, 0x00, 0x00, 0x00, 0x00, // jnz rel32
        0xC3, // ret
    ];
    let blk = |id, off, len, instrs| BlockLoweringWitness {
        block_id: id,
        region: root,
        byte_offset: off,
        byte_len: len,
        instrs,
    };
    let mk_equiv = |rm, code: &[u8], blocks| {
        let (elf, code_off) = build_elf64_rel_x86(code);
        EquivWitness {
            profile: ArchProfile::X86_64Avx2,
            reg_map: rm,
            blocks,
            layout: BinaryLayout {
                format: BinaryFormat::Elf64Rel,
                entry_offset: 0,
                code_offset: code_off,
                code_len: code.len(),
                const_pool_len: 0,
                stack_nx: true,
                wx_enforced: true,
            },
            bytes: elf,
        }
    };
    let mi_only = |op, byte_len| MachineInstr {
        op,
        source_node: None,
        byte_len,
    };
    let equiv_ok = mk_equiv(
        reg_map.clone(),
        &code_ok,
        vec![
            blk(
                0,
                0,
                8,
                vec![
                    mi_only(
                        MachineOp::Mov {
                            dst: r8,
                            src: MachineOperand::Imm(0),
                        },
                        3,
                    ),
                    mi_only(MachineOp::Jump { target_block: 1 }, 5),
                ],
            ),
            blk(
                1,
                8,
                11,
                vec![
                    mi_only(MachineOp::NopMarker, 1),
                    mi_only(
                        MachineOp::Cmp {
                            kind: CmpKind::Lt,
                            dst: r8,
                            lhs: r8,
                            rhs: MachineOperand::Imm(0),
                        },
                        4,
                    ),
                    mi_only(
                        MachineOp::BranchIf {
                            cond: r8,
                            target_block: 1,
                        },
                        6,
                    ),
                ],
            ),
            blk(
                2,
                19,
                1,
                vec![mi_only(MachineOp::Ret { vals: vec![r0] }, 1)],
            ),
        ],
    );
    let rust_ok = check_lowering(&module, &equiv_ok);
    assert!(rust_ok.is_ok(), "clean CFG must pass: {rust_ok:?}");

    // Tamper: drop r8 initialization in block 0; both Lean model and Rust TCB must reject.
    let spec_bad = vec![
        vec![SpecDefInitInstr::Jump { target: 1 }],
        spec_ok[1].clone(),
        spec_ok[2].clone(),
    ];
    assert!(!spec_check_def_init_cfg(&spec_bad, &entry_live, 14));

    let code_bad = vec![
        0xE9, 0x00, 0x00, 0x00, 0x00, // jmp rel32
        0x90, // nop
        0x49, 0x83, 0xF8, 0x00, // cmp r8, 0
        0x0F, 0x85, 0x00, 0x00, 0x00, 0x00, // jnz rel32
        0xC3, // ret
    ];
    let equiv_bad = mk_equiv(
        reg_map,
        &code_bad,
        vec![
            blk(
                0,
                0,
                5,
                vec![mi_only(MachineOp::Jump { target_block: 1 }, 5)],
            ),
            blk(1, 5, 11, equiv_ok.blocks[1].instrs.clone()),
            blk(2, 16, 1, equiv_ok.blocks[2].instrs.clone()),
        ],
    );
    let rust_bad = check_lowering(&module, &equiv_bad);
    assert_ne!(rust_ok, rust_bad);
    assert!(matches!(
        rust_bad,
        Err(DangerSignal::TcbRefinementFailure { ref detail, .. })
            if detail.starts_with("uninitialized physical register")
    ));
}

/// Mirror of `ZeroTcbSpec.checkSpillFrame` in `lean/ZeroTcbSpec.lean`.
#[test]
fn differential_check_spill_frame_matches_lean_spec() {
    let mut func = Function::new("cold_spill_conformance");
    let p0 = func.add_param("x", ElemTy::I64, ValueDomain::range(0, 100));
    let p1 = func.add_param("y", ElemTy::I64, ValueDomain::range(0, 100));
    func.return_tys = vec![ElemTy::I64];
    let root = func.root_region;
    let s0 = func.push_node(root, ElemTy::I64, Op::Add(p0, p1));
    let s1 = func.push_node(root, ElemTy::I64, Op::Sub(p0, p1));
    let sum = func.push_node(root, ElemTy::I64, Op::Add(s0, s1));
    func.set_results(root, vec![sum]);
    let module = RvsdgModule {
        name: "cold_spill_conformance_mod".to_owned(),
        functions: vec![func],
        entry: 0,
    };

    let r0 = PhysReg::gpr(0);
    let r1 = PhysReg::gpr(1);
    let r2 = PhysReg::gpr(2);
    let r3 = PhysReg::gpr(3);

    let mut assignments = BTreeMap::new();
    assignments.insert(p0, r0);
    assignments.insert(p1, r1);
    assignments.insert(sum, r0);

    let mut stack_slots = BTreeMap::new();
    stack_slots.insert(s0, 0u16);
    stack_slots.insert(s1, 1u16);

    let reg_map_ok = RegMap {
        profile: ArchProfile::X86_64Avx2,
        assignments,
        stack_slots,
        frame_bytes: 16,
        hot_spills: 0,
        spills: 2,
        peak_gprs: 4,
        ..Default::default()
    };

    let instrs_ok = vec![
        mi(
            MachineOp::Alu {
                kind: zero::ir::AluKind::Add,
                dst: r0,
                lhs: r0,
                rhs: MachineOperand::Reg(r1),
                width_bits: 64,
            },
            None,
            vec![0x48, 0x01, 0xC8],
        ),
        mi(
            MachineOp::SpillStore {
                slot: 0,
                src: r0,
                elem_ty: ElemTy::I64,
            },
            Some(s0),
            vec![0x48, 0x89, 0x44, 0x24, 0x00],
        ),
        mi(
            MachineOp::Mov {
                dst: r2,
                src: MachineOperand::Reg(r1),
            },
            None,
            vec![0x48, 0x89, 0xCA],
        ),
        mi(
            MachineOp::SpillStore {
                slot: 1,
                src: r2,
                elem_ty: ElemTy::I64,
            },
            Some(s1),
            vec![0x48, 0x89, 0x54, 0x24, 0x08],
        ),
        mi(
            MachineOp::SpillLoad {
                dst: r1,
                slot: 0,
                elem_ty: ElemTy::I64,
            },
            Some(s0),
            vec![0x48, 0x8B, 0x4C, 0x24, 0x00],
        ),
        mi(
            MachineOp::SpillLoad {
                dst: r3,
                slot: 1,
                elem_ty: ElemTy::I64,
            },
            Some(s1),
            vec![0x48, 0x8B, 0x54, 0x24, 0x08],
        ),
        mi(
            MachineOp::Alu {
                kind: zero::ir::AluKind::Add,
                dst: r1,
                lhs: r1,
                rhs: MachineOperand::Reg(r3),
                width_bits: 64,
            },
            None,
            vec![0x48, 0x01, 0xD1],
        ),
        mi(
            MachineOp::Mov {
                dst: r0,
                src: MachineOperand::Reg(r1),
            },
            Some(sum),
            vec![0x48, 0x89, 0xC8],
        ),
        mi(MachineOp::Ret { vals: vec![r0] }, None, vec![0xC3]),
    ];

    let build_equiv = |rm: RegMap, pairs: &[(MachineInstr, Vec<u8>)]| {
        build_equiv_single(
            ArchProfile::X86_64Avx2,
            rm,
            root,
            pairs,
            build_elf64_rel_x86,
        )
    };

    assert!(spec_check_spill_frame(
        &[(s0, 0, 3, 0, false), (s1, 1, 3, 1, false)],
        16,
        0
    ));
    let ok_res = check_lowering(&module, &build_equiv(reg_map_ok.clone(), &instrs_ok));
    assert_eq!(ok_res, Ok((1, 33)));

    // Counterexamples 1..4: OOB slot, unaligned frame_bytes, overlapping slot alias, hot spill > 0.
    let tamper_cases: [(
        &[(NodeId, usize, usize, u16, bool)],
        u32,
        usize,
        fn(&mut RegMap, NodeId),
    ); 4] = [
        (
            &[(0, 0, 3, 0, false), (0, 1, 3, 2, false)],
            16,
            0,
            |rm, s1| {
                rm.stack_slots.insert(s1, 2);
            },
        ),
        (
            &[(0, 0, 3, 0, false), (0, 1, 3, 1, false)],
            24,
            0,
            |rm, _| {
                rm.frame_bytes = 24;
            },
        ),
        (
            &[(0, 0, 3, 0, false), (0, 1, 3, 0, false)],
            16,
            0,
            |rm, s1| {
                rm.stack_slots.insert(s1, 0);
            },
        ),
        (
            &[(0, 0, 3, 0, true), (0, 1, 3, 1, false)],
            16,
            1,
            |rm, _| {
                rm.hot_spills = 1;
            },
        ),
    ];
    for (spills_raw, frame_bytes, hot_spills, mutate) in tamper_cases {
        let spills = [
            (
                s0,
                spills_raw[0].1,
                spills_raw[0].2,
                spills_raw[0].3,
                spills_raw[0].4,
            ),
            (
                s1,
                spills_raw[1].1,
                spills_raw[1].2,
                spills_raw[1].3,
                spills_raw[1].4,
            ),
        ];
        assert!(!spec_check_spill_frame(&spills, frame_bytes, hot_spills));
        let mut rm_bad = reg_map_ok.clone();
        mutate(&mut rm_bad, s1);
        assert_ne!(
            ok_res,
            check_lowering(&module, &build_equiv(rm_bad, &instrs_ok))
        );
    }

    // Counterexample 5: Uninitialized stack slot reload (remove SpillStore to slot 1).
    let mut instrs_uninit = instrs_ok.clone();
    instrs_uninit.remove(3);
    let err_uninit = check_lowering(&module, &build_equiv(reg_map_ok, &instrs_uninit));
    assert_ne!(ok_res, err_uninit);
    assert!(matches!(
        err_uninit,
        Err(DangerSignal::TcbRefinementFailure { ref detail, .. })
            if detail.starts_with("uninitialized stack slot 1")
    ));
}

/// Mirror of `ZeroTcbSpec.deriveProofTier`.
#[test]
fn differential_proof_tier_matches_lean_derive_proof_tier() {
    use zero::ir::AluKind;

    let run_tier_case = |has_host: bool, has_float: bool| -> ProofTier {
        let ty = if has_float { ElemTy::F32 } else { ElemTy::I64 };
        let mut func = Function::new("tier_conformance");
        let root = func.root_region;
        let x = func.add_param("x", ty, ValueDomain::top());
        func.return_tys = vec![ty];
        let mut entry = ReducedState::top();
        let out = if has_host {
            let mem0 = func.push_node(root, ElemTy::MemToken, Op::MemInit);
            let h = func.push_node(
                root,
                ElemTy::MemToken,
                Op::HostEffect {
                    mem: mem0,
                    op_tag: 7,
                    args: vec![x],
                },
            );
            let _ = h;
            x
        } else if has_float {
            let y = func.push_node(root, ElemTy::F32, Op::ConstF32(1.0f32.to_bits()));
            let fma = func.push_node(root, ElemTy::F32, Op::Fma(x, y, x));
            fma
        } else {
            func.push_node(root, ElemTy::I64, Op::Add(x, x))
        };
        func.set_results(root, vec![out]);

        let mut exit = entry.clone();
        for n in &func.nodes {
            entry.meet_domain(n.id, ValueDomain::top());
            exit.meet_domain(n.id, ValueDomain::top());
        }
        let mut regions = BTreeMap::new();
        regions.insert(
            root,
            RegionInvariant {
                region: root,
                entry_state: entry,
                exit_state: exit,
                loop_invariant: None,
            },
        );
        let safety = SafetyWitness {
            function_name: func.name.clone(),
            regions,
            obligations: Vec::new(),
        };
        let rewrites = RewriteTrace { steps: Vec::new() };

        let mut assignments = BTreeMap::new();
        assignments.insert(x, PhysReg::gpr(0));
        if has_float {
            assignments.insert(out, PhysReg::vec(0));
        } else {
            assignments.insert(out, PhysReg::gpr(0));
        }
        let reg_map = RegMap {
            profile: ArchProfile::X86_64Avx2,
            assignments,
            peak_gprs: 1,
            peak_vecs: usize::from(has_float),
            ..Default::default()
        };

        let (instr_pairs, profile): (Vec<(MachineInstr, Vec<u8>)>, ArchProfile) = if has_float {
            let code_pairs = vec![
                mi(
                    MachineOp::SimdBroadcastConst {
                        dst: PhysReg::vec(0),
                        lanes: 8,
                    },
                    None,
                    vec![0xC5, 0xFC, 0x57, 0xC0],
                ),
                mi(
                    MachineOp::SimdFma {
                        dst: PhysReg::vec(0),
                        a: PhysReg::vec(0),
                        b: PhysReg::vec(0),
                        c: PhysReg::vec(0),
                        elem_ty: ElemTy::F32,
                        lanes: 8,
                    },
                    Some(out),
                    vec![0xC4, 0xE2, 0x7D, 0xB8, 0xC0],
                ),
                mi(
                    MachineOp::Ret {
                        vals: vec![PhysReg::vec(0)],
                    },
                    None,
                    vec![0xC3],
                ),
            ];
            (code_pairs, ArchProfile::X86_64Avx2)
        } else {
            let mut pairs = Vec::new();
            if has_host {
                pairs.push(mi(
                    MachineOp::HostBarrier {
                        op_tag: 7,
                        args: vec![PhysReg::gpr(0)],
                        dst: None,
                    },
                    None,
                    vec![0x90],
                ));
            } else {
                pairs.push(mi(
                    MachineOp::Alu {
                        kind: AluKind::Add,
                        dst: PhysReg::gpr(0),
                        lhs: PhysReg::gpr(0),
                        rhs: MachineOperand::Reg(PhysReg::gpr(0)),
                        width_bits: 64,
                    },
                    Some(out),
                    vec![0x48, 0x01, 0xC0],
                ));
            }
            pairs.push(mi(
                MachineOp::Ret {
                    vals: vec![PhysReg::gpr(0)],
                },
                None,
                vec![0xC3],
            ));
            (pairs, ArchProfile::X86_64Avx2)
        };

        let equiv = build_equiv_single(profile, reg_map, root, &instr_pairs, build_elf64_rel_x86);
        let module = RvsdgModule::single(func);
        let verified = verify_all(&module, &module, &safety, &rewrites, &equiv)
            .expect("verify_all must succeed for tier conformance");
        assert!(verified.trust_boundary.vex_opcode_checked);
        assert_eq!(
            verified.trust_boundary.tcb_spec_sha256,
            ZERO_TCB_SPEC_SHA256
        );
        assert_eq!(verified.proof_tier, verified.trust_boundary.proof_tier);
        assert_eq!(
            verified.proof_tier,
            spec_derive_proof_tier(has_host, has_float)
        );
        verified.proof_tier
    };

    let t_qfbv = run_tier_case(false, false);
    let t_float = run_tier_case(false, true);
    let t_mir = run_tier_case(true, false);
    assert_eq!(t_qfbv, ProofTier::BitExactQFBV);
    assert_eq!(t_float, ProofTier::FloatApproxSafety);
    assert_eq!(t_mir, ProofTier::MirBarrierSafety);
    assert_ne!(t_qfbv, t_float);
    assert_ne!(t_qfbv, t_mir);
    assert_ne!(t_float, t_mir);
}

#[test]
fn differential_vex_opcode_check_matches_lean_spec() {
    use zero::ir::AluKind;

    let mut f = Function::new("vex_lean_diff");
    let x = f.add_param("x", ElemTy::F32, ValueDomain::top());
    f.return_tys = vec![ElemTy::F32];
    let root = f.root_region;
    let c = f.push_node(root, ElemTy::F32, Op::ConstF32(1.0f32.to_bits()));
    let fma = f.push_node(root, ElemTy::F32, Op::Fma(x, c, x));
    let add = f.push_node(root, ElemTy::I32, Op::Add(x, x));
    f.set_results(root, vec![fma]);

    let mut assignments = BTreeMap::new();
    assignments.insert(x, PhysReg::gpr(0));
    assignments.insert(c, PhysReg::vec(1));
    assignments.insert(fma, PhysReg::vec(0));
    assignments.insert(add, PhysReg::vec(2));
    let reg_map = RegMap {
        profile: ArchProfile::X86_64Avx2,
        assignments,
        peak_gprs: 1,
        peak_vecs: 3,
        ..Default::default()
    };
    let module = RvsdgModule::single(f);

    let run = |pairs: Vec<(MachineInstr, Vec<u8>)>| {
        let equiv = build_equiv_single(
            ArchProfile::X86_64Avx2,
            reg_map.clone(),
            root,
            &pairs,
            build_elf64_rel_x86,
        );
        check_lowering(&module, &equiv)
    };

    let base_pairs = |vpadd_opc: u8, fma_opc: u8, fma_modrm: u8| {
        vec![
            mi(
                MachineOp::SimdBroadcastConst {
                    dst: PhysReg::vec(0),
                    lanes: 8,
                },
                None,
                vec![0xC5, 0xFC, 0x57, 0xC0],
            ),
            mi(
                MachineOp::SimdBroadcastConst {
                    dst: PhysReg::vec(1),
                    lanes: 8,
                },
                Some(c),
                vec![0xC5, 0xF4, 0x57, 0xC9],
            ),
            mi(
                MachineOp::Alu {
                    kind: AluKind::Add,
                    dst: PhysReg::vec(2),
                    lhs: PhysReg::vec(0),
                    rhs: MachineOperand::Reg(PhysReg::vec(1)),
                    width_bits: 32,
                },
                Some(add),
                vec![0xC5, 0xFD, vpadd_opc, 0xD1], // vpaddd ymm2, ymm0, ymm1
            ),
            mi(
                MachineOp::SimdFma {
                    dst: PhysReg::vec(0),
                    a: PhysReg::vec(1),
                    b: PhysReg::vec(2),
                    c: PhysReg::vec(0),
                    elem_ty: ElemTy::F32,
                    lanes: 8,
                },
                Some(fma),
                vec![0xC4, 0xE2, 0x75, fma_opc, fma_modrm], // vfmadd231ps ymm0, ymm1, ymm2
            ),
            mi(
                MachineOp::Ret {
                    vals: vec![PhysReg::vec(0)],
                },
                None,
                vec![0xC3],
            ),
        ]
    };

    let ok_res = run(base_pairs(0xFE, 0xB8, 0xC2));
    assert!(ok_res.is_ok(), "expected VEX baseline ok, got {ok_res:?}");
    for bad in [
        (0xFA, 0xB8, 0xC2),
        (0xFE, 0xBC, 0xC2),
        (0xFE, 0x18, 0xC2),
        (0xFE, 0xB8, 0xC3),
    ] {
        assert!(run(base_pairs(bad.0, bad.1, bad.2)).is_err());
    }
}
