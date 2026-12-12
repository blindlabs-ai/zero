#![forbid(unsafe_code)]

#[path = "common/buf.rs"]
pub(crate) mod buf;
#[path = "common/exec.rs"]
pub(crate) mod exec;
#[path = "common/le_bytes.rs"]
pub(crate) mod le_bytes;
#[path = "common/monoid_sw.rs"]
pub(crate) mod monoid_sw;
#[path = "common/objdump.rs"]
pub(crate) mod objdump;
#[path = "common/read_u64.rs"]
pub(crate) mod read_u64;
#[path = "common/rng.rs"]
pub(crate) mod rng;
#[path = "common/sgemm.rs"]
pub(crate) mod sgemm;

#[path = "asm_domain/helpers.rs"]
pub(crate) mod helpers;

#[path = "asm_domain/batch_0d1d.rs"]
pub(crate) mod batch_0d1d;
#[path = "asm_domain/batch_0d1d_b.rs"]
mod batch_0d1d_b;
#[path = "asm_domain/batch_lift_0d.rs"]
pub(crate) mod batch_lift_0d;
#[path = "asm_domain/cold_host_parmove.rs"]
mod cold_host_parmove;
#[path = "asm_domain/evex_sim_laws.rs"]
mod evex_sim_laws;
#[path = "asm_domain/live_a.rs"]
mod live_a;
#[path = "asm_domain/live_b.rs"]
mod live_b;
#[path = "asm_domain/monoid_avx2_laws.rs"]
mod monoid_avx2_laws;
#[path = "asm_domain/perf_reloc_sgemm.rs"]
mod perf_reloc_sgemm;
#[path = "asm_domain/soma_exec_monoid.rs"]
mod soma_exec_monoid;
#[path = "asm_domain/v020_branchless.rs"]
mod v020_branchless;
#[path = "asm_domain/vex_zen_laws.rs"]
mod vex_zen_laws;

mod v040_asm_iia_killswitch1 {
    use std::collections::BTreeMap;

    use crate::buf::dyn_buf;
    use crate::helpers::{
        build_hex_0d, build_loop_sw, build_u16_sum_or_cksum, build_utf8_scan, build_virtio_ring,
        ci, ld, pn, sel, st,
    };
    use crate::monoid_sw::wrap_outer_len_guard;
    use crate::rng::splitmix64;
    use zero::asm::isle::{
        DEFAULT_LOOP_SELECTOR_ORDER, LoopCandidate, LoweredBlock, LoweredFunction, LoweredInstr,
        LoweredOp, SelectedClass, VerifiedCompiledPath, check_ct_taint_non_interference,
        collect_packed_simd_candidates, count_uop_window_crossings, encode_and_verify_path,
        packed_base_reg_map, score_compiled_plan, score_loop_lowering_for_profile, select_function,
        select_function_for_target_cpu, select_iia_compiled_path, select_packed_simd_with_order,
        select_packed_simd_with_selector,
    };
    use zero::asm::{CpuCostModel, TargetCpu};
    use zero::cli::bench_multiblock::build_strip_mined_slice_acc_ir;
    use zero::ir::{
        AluKind, ArchProfile, BinaryFormat, BinaryLayout, BlockLoweringWitness, BufAccess, CmpKind,
        ElemTy, EquivWitness, Function, IrVariantId, LoopSelectorId as Ls, MachineInstr, MachineOp,
        MachineOperand, Op, PhysReg, RegMap, SccCallContext, ValueDomain,
    };

    fn ctx_with(trip_dist: [(u32, u16); 5], secret_param_mask: u64) -> SccCallContext {
        SccCallContext {
            trip_dist,
            secret_param_mask,
            ..SccCallContext::default_zipf()
        }
    }

    fn build_oos_argmax_ir() -> Function {
        let mut f = Function::new("oos_argmax_ks1");
        f.return_tys = vec![ElemTy::I32, ElemTy::U64];
        let ba = f.add_buf(dyn_buf(
            0,
            "a",
            BufAccess::ReadOnly,
            ElemTy::I32,
            ValueDomain::top(),
        ));
        let np = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
        let r = f.root_region;
        let la = pn(&mut f, r, ElemTy::U64, Op::SliceLen(ba));
        let iv = ci(&mut f, r, ElemTy::I32, i64::from(i32::MIN));
        let ii = ci(&mut f, r, ElemTy::U64, -1);
        let proj = wrap_outer_len_guard(
            &mut f,
            &[la],
            np,
            &[(iv, ElemTy::I32), (ii, ElemTy::U64)],
            |func, ti, args| {
                let (mem, bv, bi, body) = (args[0], args[1], args[2], func.nodes[args[0]].region);
                let cand = ld(func, body, ElemTy::I32, mem, ba, ti);
                let cond = pn(func, body, ElemTy::Bool, Op::Cmp(CmpKind::Gt, cand, bv));
                (
                    mem,
                    vec![
                        sel(func, body, ElemTy::I32, cond, cand, bv),
                        sel(func, body, ElemTy::U64, cond, ti, bi),
                    ],
                )
            },
        );
        f.set_results(r, vec![proj[1], proj[2]]);
        f
    }

    fn build_oos_scan_ir() -> Function {
        let mut f = Function::new("oos_scan_ks1");
        f.return_tys = vec![ElemTy::I32];
        let bi = f.add_buf(dyn_buf(
            0,
            "inp",
            BufAccess::ReadOnly,
            ElemTy::I32,
            ValueDomain::top(),
        ));
        let bo = f.add_buf(dyn_buf(
            1,
            "out",
            BufAccess::MutNoAlias,
            ElemTy::I32,
            ValueDomain::top(),
        ));
        let np = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
        let r = f.root_region;
        let (li, lo, init) = (
            pn(&mut f, r, ElemTy::U64, Op::SliceLen(bi)),
            pn(&mut f, r, ElemTy::U64, Op::SliceLen(bo)),
            ci(&mut f, r, ElemTy::I32, 11),
        );
        let proj = wrap_outer_len_guard(
            &mut f,
            &[li, lo],
            np,
            &[(init, ElemTy::I32)],
            |func, ti, args| {
                let (mem, acc, body) = (args[0], args[1], func.nodes[args[0]].region);
                let x = ld(func, body, ElemTy::I32, mem, bi, ti);
                let nxt = pn(func, body, ElemTy::I32, Op::Add(acc, x));
                let nm = st(func, body, mem, bo, ti, nxt);
                (nm, vec![nxt])
            },
        );
        f.set_results(r, vec![proj[1]]);
        f
    }

    fn li(op: LoweredOp, class: SelectedClass) -> LoweredInstr {
        LoweredInstr {
            op,
            class,
            source_node: None,
            witness_op: MachineOp::NopMarker,
        }
    }

    fn alu(
        kind: AluKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        cls: SelectedClass,
    ) -> LoweredInstr {
        li(
            LoweredOp::Alu {
                kind,
                dst,
                lhs,
                rhs,
                elem_ty: ElemTy::I64,
            },
            cls,
        )
    }

    fn ret1(r: PhysReg) -> LoweredInstr {
        LoweredInstr {
            op: LoweredOp::Ret { vals: vec![r] },
            class: SelectedClass::Scalar64,
            source_node: None,
            witness_op: MachineOp::Ret { vals: vec![r] },
        }
    }

    fn blk(id: usize, is_loop_header: bool, instrs: Vec<LoweredInstr>) -> LoweredBlock {
        LoweredBlock {
            id,
            region: usize::from(is_loop_header),
            align16: false,
            is_loop_header,
            instrs,
        }
    }

    fn synth_lf(
        name: &str,
        buf_count: usize,
        scalar_param_regs: Vec<PhysReg>,
        blocks: Vec<LoweredBlock>,
    ) -> LoweredFunction {
        let mut buf_regs = BTreeMap::new();
        for b in 0..buf_count {
            buf_regs.insert(b as u8, PhysReg::gpr(b as u8));
        }
        let reg_map = RegMap {
            profile: ArchProfile::X86_64Avx2,
            buf_regs,
            peak_gprs: (buf_count + scalar_param_regs.len() + 2).max(3),
            peak_vecs: 1,
            ..RegMap::default()
        };
        LoweredFunction {
            name: name.to_owned(),
            profile: ArchProfile::X86_64Avx2,
            primary_class: SelectedClass::Scalar64,
            reg_map,
            blocks,
            scalar_param_tys: vec![ElemTy::I64; scalar_param_regs.len()],
            scalar_param_regs,
            buf_count,
            buf_elems: vec![ElemTy::I64; buf_count],
            buf_lanes: vec![0; buf_count],
            buf_block_bytes: vec![0; buf_count],
            buf_readonly: vec![true; buf_count],
            buf_dyn_len: vec![true; buf_count],
            return_tys: vec![ElemTy::I64],
            packed_info: None,
            has_theta: true,
        }
    }

    fn synth_path(
        selector: Option<Ls>,
        lf: LoweredFunction,
        encoded_bytes: usize,
        uop_window_crossings: u16,
        tcb_ok: bool,
        cpu: TargetCpu,
        ctx: &SccCallContext,
    ) -> VerifiedCompiledPath {
        let mut reg_map = lf.reg_map.clone();
        reg_map.profile = lf.profile;
        let rank = score_compiled_plan(
            &lf,
            encoded_bytes,
            uop_window_crossings,
            ctx,
            CpuCostModel::new(cpu),
        );
        let witness = EquivWitness {
            profile: lf.profile,
            reg_map,
            blocks: Vec::new(),
            layout: BinaryLayout {
                format: BinaryFormat::Elf64Rel,
                entry_offset: 0,
                code_offset: 0,
                code_len: encoded_bytes,
                const_pool_len: 0,
                stack_nx: true,
                wx_enforced: true,
            },
            bytes: vec![0xC3; encoded_bytes.max(1)],
        };
        VerifiedCompiledPath {
            ir_variant: IrVariantId::Direct,
            selector,
            ct_taint_ok: check_ct_taint_non_interference(&lf, ctx.secret_param_mask),
            b_inner: 0,
            code_bytes: vec![0x90; encoded_bytes.max(1)],
            elf_bytes: vec![0x7f, b'E', b'L', b'F'],
            witness,
            encoded_bytes,
            hot_code_bytes: encoded_bytes,
            cold_code_bytes: 0,
            uop_window_crossings,
            tcb_ok,
            rank,
            lowered: lf,
        }
    }

    fn next_perm<T: Ord>(s: &mut [T]) -> bool {
        let n = s.len();
        if n < 2 {
            return false;
        }
        let mut i = n - 2;
        while s[i] >= s[i + 1] {
            if i == 0 {
                s.reverse();
                return false;
            }
            i -= 1;
        }
        let mut j = n - 1;
        while s[j] <= s[i] {
            j -= 1;
        }
        s.swap(i, j);
        s[i + 1..].reverse();
        true
    }

    #[test]
    fn law_v040_killswitch1_a_counterfactual_overlap_targets_and_uop_crossings() {
        let ctx = SccCallContext::default_zipf();
        let cpu = TargetCpu::Zen2;
        let profile = ArchProfile::X86_64Avx2;

        // 1. Overlapping cyclic_slice_acc_4096: ThetaSimdLoop (E_iter=16) vs VecAlgebraAvx2 (E_iter=4).
        let cyc = build_strip_mined_slice_acc_ir("cyclic_slice_acc_4096", ElemTy::I64);
        let cyc_sw = build_loop_sw(&cyc);
        let cyc_map = packed_base_reg_map(&cyc, profile).expect("cyc map");
        let cands = collect_packed_simd_candidates(
            &cyc,
            Some(&cyc_sw),
            &cyc_map,
            profile,
            cpu,
            &DEFAULT_LOOP_SELECTOR_ORDER,
        );
        let sels: Vec<Ls> = cands.iter().map(|(s, _)| *s).collect();
        assert!(sels.contains(&Ls::ThetaSimdLoop));
        assert!(sels.contains(&Ls::VecAlgebraAvx2));

        let verified: Vec<VerifiedCompiledPath> = cands
            .into_iter()
            .map(|(sel, lf)| {
                let p = encode_and_verify_path(&cyc, IrVariantId::Direct, Some(sel), lf, &ctx, cpu)
                    .expect("encode");
                assert!(p.tcb_ok && p.ct_taint_ok);
                p
            })
            .collect();
        let p_theta = verified
            .iter()
            .find(|p| p.selector == Some(Ls::ThetaSimdLoop))
            .unwrap();
        let p_alg = verified
            .iter()
            .find(|p| p.selector == Some(Ls::VecAlgebraAvx2))
            .unwrap();
        assert_ne!(p_theta.rank, p_alg.rank);
        assert!(
            p_theta.rank < p_alg.rank,
            "theta {:?} vs alg {:?}",
            p_theta.rank,
            p_alg.rank
        );
        assert_eq!(
            select_iia_compiled_path(&verified, &ctx, cpu)
                .unwrap()
                .selector,
            Some(Ls::ThetaSimdLoop)
        );
        let (wsel, wlf) = select_packed_simd_with_selector(
            &cyc,
            Some(&cyc_sw),
            &cyc_map,
            profile,
            cpu,
            &ctx,
            &DEFAULT_LOOP_SELECTOR_ORDER,
        )
        .unwrap();
        assert_eq!(wsel, Ls::ThetaSimdLoop);
        assert_eq!(wlf, p_theta.lowered);

        // 2. Real silicon kernels + OOS VecAlgebra + UnrolledLane.
        let utf8 = build_utf8_scan(false, false);
        let xdp = build_u16_sum_or_cksum(ElemTy::U32, true, false, false);
        let virtio = build_virtio_ring(false);
        let argmax = build_oos_argmax_ir();
        let scan = build_oos_scan_ir();
        let hex0d = build_hex_0d("hex_0d");
        for (func, sw_opt, exp) in [
            (&utf8, Some(build_loop_sw(&utf8)), Ls::MonoidAvx2),
            (&xdp, Some(build_loop_sw(&xdp)), Ls::MonoidAvx2),
            (&virtio, None, Ls::MonoidAvx2),
            (&argmax, None, Ls::VecAlgebraAvx2),
            (&scan, None, Ls::VecAlgebraAvx2),
            (&hex0d, None, Ls::UnrolledLane),
        ] {
            let map = packed_base_reg_map(func, profile).expect("kernel map");
            let c = collect_packed_simd_candidates(
                func,
                sw_opt.as_ref(),
                &map,
                profile,
                cpu,
                &DEFAULT_LOOP_SELECTOR_ORDER,
            );
            assert!(
                c.iter().any(|(s, _)| *s == exp),
                "{} missing {exp:?}",
                func.name
            );
            let (sel, lf) = select_packed_simd_with_selector(
                func,
                sw_opt.as_ref(),
                &map,
                profile,
                cpu,
                &ctx,
                &DEFAULT_LOOP_SELECTOR_ORDER,
            )
            .unwrap();
            let v = encode_and_verify_path(func, IrVariantId::Direct, Some(sel), lf, &ctx, cpu)
                .unwrap();
            assert!(v.tcb_ok && v.ct_taint_ok);
        }

        // 3. Aarch64Neon / Wasm32Simd128 protection under TargetCpu::Zen4.
        let zen4_lf =
            select_function_for_target_cpu(&cyc, Some(&cyc_sw), None, TargetCpu::Zen4).unwrap();
        assert!(
            encode_and_verify_path(
                &cyc,
                IrVariantId::Direct,
                None,
                zen4_lf,
                &ctx,
                TargetCpu::Zen4
            )
            .unwrap()
            .tcb_ok
        );
        let lc = LoopCandidate {
            class: SelectedClass::VecI64x4,
            unroll: 1,
        };
        for prof in [ArchProfile::Aarch64Neon, ArchProfile::Wasm32Simd128] {
            let lf = select_function(&cyc, Some(&cyc_sw), None, prof).unwrap();
            assert_eq!(lf.profile, prof);
            assert!(
                encode_and_verify_path(&cyc, IrVariantId::Direct, None, lf, &ctx, TargetCpu::Zen4)
                    .unwrap()
                    .tcb_ok
            );
            assert!(
                score_loop_lowering_for_profile(
                    &cyc,
                    &[],
                    ElemTy::I64,
                    ElemTy::I64,
                    lc,
                    prof,
                    TargetCpu::Zen4
                )
                .unwrap()
                    > 0
            );
        }

        // 4. count_uop_window_crossings ignores NopMarker.
        let mk_eq = |op: MachineOp| EquivWitness {
            profile,
            reg_map: RegMap::default(),
            blocks: vec![BlockLoweringWitness {
                block_id: 0,
                region: 0,
                byte_offset: 30,
                byte_len: 4,
                instrs: vec![MachineInstr {
                    op,
                    source_node: None,
                    byte_len: 4,
                }],
            }],
            layout: BinaryLayout {
                format: BinaryFormat::Elf64Rel,
                entry_offset: 0,
                code_offset: 0,
                code_len: 4,
                const_pool_len: 0,
                stack_nx: true,
                wx_enforced: true,
            },
            bytes: vec![0x90; 4],
        };
        assert_eq!(count_uop_window_crossings(&mk_eq(MachineOp::NopMarker)), 0);
        assert_eq!(
            count_uop_window_crossings(&mk_eq(MachineOp::Alu {
                kind: AluKind::Add,
                dst: PhysReg::gpr(0),
                lhs: PhysReg::gpr(0),
                rhs: MachineOperand::Imm(1),
                width_bits: 64,
            })),
            1
        );
    }

    #[test]
    fn law_v040_killswitch1_b_exact_s6_permutation_invariance() {
        let ctx = SccCallContext::default_zipf();
        let cpu = TargetCpu::Zen2;
        let profile = ArchProfile::X86_64Avx2;

        // Exhaustive 720-permutation invariance on select_iia_compiled_path over all 6 selectors.
        let mut perm = DEFAULT_LOOP_SELECTOR_ORDER;
        perm.sort();
        let mut paths = BTreeMap::new();
        for (k, &s) in perm.iter().enumerate() {
            let b = blk(
                0,
                false,
                vec![
                    alu(
                        AluKind::Add,
                        PhysReg::gpr(0),
                        PhysReg::gpr(0),
                        MachineOperand::Imm((k + 1) as i64),
                        SelectedClass::Scalar64,
                    ),
                    ret1(PhysReg::gpr(0)),
                ],
            );
            let lf = synth_lf("s6_perm", 1, vec![PhysReg::gpr(1)], vec![b]);
            paths.insert(
                s,
                synth_path(
                    Some(s),
                    lf,
                    64 + ((k + 3) % 6) * 8,
                    (k % 2) as u16,
                    true,
                    cpu,
                    &ctx,
                ),
            );
        }
        let base: Vec<_> = perm.iter().map(|s| paths[s].clone()).collect();
        let ref_win = select_iia_compiled_path(&base, &ctx, cpu).unwrap().clone();
        let mut count = 0usize;
        loop {
            let slice: Vec<_> = perm.iter().map(|s| paths[s].clone()).collect();
            let got = select_iia_compiled_path(&slice, &ctx, cpu).unwrap();
            assert_eq!(
                (got.selector, got.rank, &got.lowered, &got.code_bytes),
                (
                    ref_win.selector,
                    ref_win.rank,
                    &ref_win.lowered,
                    &ref_win.code_bytes
                )
            );
            count += 1;
            if !next_perm(&mut perm) {
                break;
            }
        }
        assert_eq!(count, 720);

        // Key + SplitMix64-shuffled permutations on select_packed_simd_with_order & _with_selector.
        let cyc = build_strip_mined_slice_acc_ir("cyclic_slice_acc_4096", ElemTy::I64);
        let cyc_sw = build_loop_sw(&cyc);
        let utf8 = build_utf8_scan(false, false);
        let xdp = build_u16_sum_or_cksum(ElemTy::U32, true, false, false);
        let virtio = build_virtio_ring(false);
        let argmax = build_oos_argmax_ir();
        let scan = build_oos_scan_ir();

        let mut orders = vec![DEFAULT_LOOP_SELECTOR_ORDER];
        let mut rev = DEFAULT_LOOP_SELECTOR_ORDER;
        rev.reverse();
        orders.push(rev);
        for rot in 1..6 {
            let mut r = DEFAULT_LOOP_SELECTOR_ORDER;
            r.rotate_left(rot);
            orders.push(r);
        }
        let mut rng = 0x56_40_41_49_49_41_36u64;
        for _ in 0..16 {
            let mut shuf = DEFAULT_LOOP_SELECTOR_ORDER;
            for i in (1..shuf.len()).rev() {
                shuf.swap(i, (splitmix64(&mut rng) as usize) % (i + 1));
            }
            orders.push(shuf);
        }

        for (func, sw_opt) in [
            (&cyc, Some(cyc_sw)),
            (&utf8, Some(build_loop_sw(&utf8))),
            (&xdp, Some(build_loop_sw(&xdp))),
            (&virtio, None),
            (&argmax, None),
            (&scan, None),
        ] {
            let map = packed_base_reg_map(func, profile).unwrap();
            let (ref_sel, ref_lf) = select_packed_simd_with_selector(
                func,
                sw_opt.as_ref(),
                &map,
                profile,
                cpu,
                &ctx,
                &DEFAULT_LOOP_SELECTOR_ORDER,
            )
            .unwrap();
            let ref_code = encode_and_verify_path(
                func,
                IrVariantId::Direct,
                Some(ref_sel),
                ref_lf.clone(),
                &ctx,
                cpu,
            )
            .unwrap()
            .code_bytes;
            for ord in &orders {
                let (gsel, glf) = select_packed_simd_with_selector(
                    func,
                    sw_opt.as_ref(),
                    &map,
                    profile,
                    cpu,
                    &ctx,
                    ord,
                )
                .unwrap();
                let olf = select_packed_simd_with_order(
                    func,
                    sw_opt.as_ref(),
                    &map,
                    profile,
                    cpu,
                    &ctx,
                    ord,
                )
                .unwrap();
                assert_eq!((gsel, &glf, &olf), (ref_sel, &ref_lf, &ref_lf));
                let gcode =
                    encode_and_verify_path(func, IrVariantId::Direct, Some(gsel), glf, &ctx, cpu)
                        .unwrap()
                        .code_bytes;
                assert_eq!(gcode, ref_code);
            }
        }
    }

    #[test]
    fn law_v040_killswitch1_c_arrow_iia_and_trip_dist_counterfactual() {
        let cpu = TargetCpu::Zen2;
        let ctx_zipf = SccCallContext::default_zipf();
        let cyc = build_strip_mined_slice_acc_ir("cyclic_slice_acc_4096", ElemTy::I64);
        let cyc_sw = build_loop_sw(&cyc);
        let cyc_map = packed_base_reg_map(&cyc, ArchProfile::X86_64Avx2).unwrap();
        let verified: Vec<_> = collect_packed_simd_candidates(
            &cyc,
            Some(&cyc_sw),
            &cyc_map,
            ArchProfile::X86_64Avx2,
            cpu,
            &DEFAULT_LOOP_SELECTOR_ORDER,
        )
        .into_iter()
        .map(|(s, lf)| {
            encode_and_verify_path(&cyc, IrVariantId::Direct, Some(s), lf, &ctx_zipf, cpu).unwrap()
        })
        .collect();
        let a = verified
            .iter()
            .find(|p| p.selector == Some(Ls::ThetaSimdLoop))
            .unwrap()
            .clone();
        let b = verified
            .iter()
            .find(|p| p.selector == Some(Ls::VecAlgebraAvx2))
            .unwrap()
            .clone();
        assert_eq!(
            select_iia_compiled_path(&[a.clone(), b.clone()], &ctx_zipf, cpu)
                .unwrap()
                .selector,
            a.selector
        );

        let d_dom = synth_path(
            Some(Ls::SgemmAvx2),
            b.lowered.clone(),
            b.encoded_bytes + 64,
            b.uop_window_crossings + 4,
            true,
            cpu,
            &ctx_zipf,
        );
        let mut d_bad_tcb = a.clone();
        (
            d_bad_tcb.selector,
            d_bad_tcb.tcb_ok,
            d_bad_tcb.encoded_bytes,
        ) = (Some(Ls::U8x32Batch), false, 4);
        let mut d_hot_spill = a.clone();
        (
            d_hot_spill.selector,
            d_hot_spill.lowered.reg_map.hot_spills,
            d_hot_spill.encoded_bytes,
        ) = (Some(Ls::UnrolledLane), 1, 4);
        for d in [d_dom, d_bad_tcb, d_hot_spill] {
            for slice in [[a.clone(), b.clone(), d.clone()], [d, b.clone(), a.clone()]] {
                let w = select_iia_compiled_path(&slice, &ctx_zipf, cpu).unwrap();
                assert_eq!((w.selector, w.rank), (a.selector, a.rank));
            }
        }

        // ctx.trip_dist counterfactual: compact low-pro loop vs wide high-pro vector loop.
        let mk_loop = |name: &str, step: i64, cls: SelectedClass, pro_n: usize| {
            let pro: Vec<_> = (0..pro_n)
                .map(|_| {
                    alu(
                        AluKind::Add,
                        PhysReg::gpr(3),
                        PhysReg::gpr(3),
                        MachineOperand::Imm(1),
                        SelectedClass::Scalar64,
                    )
                })
                .collect();
            let body = vec![
                li(
                    LoweredOp::Load {
                        dst: PhysReg::vec(0),
                        buf: 0,
                        idx: Some(PhysReg::gpr(1)),
                        disp: 0,
                        elem_ty: ElemTy::I64,
                        vec_lanes: step as u8,
                    },
                    cls,
                ),
                alu(
                    AluKind::Add,
                    PhysReg::gpr(2),
                    PhysReg::gpr(2),
                    MachineOperand::Imm(1),
                    cls,
                ),
                alu(
                    AluKind::Add,
                    PhysReg::gpr(2),
                    PhysReg::gpr(2),
                    MachineOperand::Imm(1),
                    cls,
                ),
                alu(
                    AluKind::Add,
                    PhysReg::gpr(1),
                    PhysReg::gpr(1),
                    MachineOperand::Imm(step),
                    SelectedClass::Scalar64,
                ),
                li(
                    LoweredOp::CmpBranch {
                        kind: CmpKind::Ult,
                        lhs: PhysReg::gpr(1),
                        rhs: MachineOperand::Reg(PhysReg::gpr(4)),
                        invert: false,
                        target_block: 1,
                    },
                    SelectedClass::Scalar64,
                ),
            ];
            synth_lf(
                name,
                1,
                vec![PhysReg::gpr(4)],
                vec![
                    blk(0, false, pro),
                    blk(1, true, body),
                    blk(2, false, vec![ret1(PhysReg::gpr(2))]),
                ],
            )
        };
        let ctx_small = ctx_with([(1, 1000), (4, 0), (96, 0), (512, 0), (4096, 0)], 0);
        let ctx_large = ctx_with([(4096, 1000), (4, 0), (96, 0), (512, 0), (1, 0)], 0);
        let pool = [
            synth_path(
                Some(Ls::UnrolledLane),
                mk_loop("compact", 1, SelectedClass::Scalar64, 1),
                48,
                0,
                true,
                cpu,
                &ctx_small,
            ),
            synth_path(
                Some(Ls::ThetaSimdLoop),
                mk_loop("wide_vec", 8, SelectedClass::VecI64x4, 24),
                128,
                0,
                true,
                cpu,
                &ctx_small,
            ),
        ];
        let win_s = select_iia_compiled_path(&pool, &ctx_small, cpu)
            .unwrap()
            .selector;
        let win_l = select_iia_compiled_path(&pool, &ctx_large, cpu)
            .unwrap()
            .selector;
        assert_ne!(win_s, win_l);
        assert_eq!(
            (win_s, win_l),
            (Some(Ls::UnrolledLane), Some(Ls::ThetaSimdLoop))
        );
        assert_ne!(
            score_compiled_plan(
                &a.lowered,
                a.encoded_bytes,
                a.uop_window_crossings,
                &ctx_small,
                CpuCostModel::new(cpu)
            ),
            score_compiled_plan(
                &a.lowered,
                a.encoded_bytes,
                a.uop_window_crossings,
                &ctx_large,
                CpuCostModel::new(cpu)
            ),
        );
    }

    #[test]
    fn law_v040_killswitch1_d_ct_taint_knockout_b_inner_zero() {
        let cpu = TargetCpu::Zen2;
        let profile = ArchProfile::X86_64Avx2;

        // 1. nostd_utf8_ascii_scan: secret bytes (mask=1) passes; secret n (mask=2) is vetoed.
        let utf8 = build_utf8_scan(false, false);
        let utf8_sw = build_loop_sw(&utf8);
        let utf8_map = packed_base_reg_map(&utf8, profile).unwrap();
        let ctx_s1 = ctx_with(SccCallContext::default_zipf().trip_dist, 1);
        let ctx_s2 = ctx_with(SccCallContext::default_zipf().trip_dist, 2);
        let ok_lf = select_packed_simd_with_order(
            &utf8,
            Some(&utf8_sw),
            &utf8_map,
            profile,
            cpu,
            &ctx_s1,
            &DEFAULT_LOOP_SELECTOR_ORDER,
        )
        .unwrap();
        assert!(check_ct_taint_non_interference(&ok_lf, 1));
        assert!(!check_ct_taint_non_interference(&ok_lf, 2));
        assert!(
            select_packed_simd_with_order(
                &utf8,
                Some(&utf8_sw),
                &utf8_map,
                profile,
                cpu,
                &ctx_s2,
                &DEFAULT_LOOP_SELECTOR_ORDER
            )
            .is_none()
        );

        // 2. Synthetic B_inner == 0 kernels: secret Load index, Div/Rem, trip bound fail; branchless Select passes.
        let (sec, pub_r, tmp) = (PhysReg::gpr(1), PhysReg::gpr(2), PhysReg::gpr(3));
        let sc = SelectedClass::Scalar64;
        let secret_idx = synth_lf(
            "ct_idx",
            1,
            vec![sec],
            vec![blk(
                0,
                false,
                vec![
                    li(
                        LoweredOp::Load {
                            dst: tmp,
                            buf: 0,
                            idx: Some(sec),
                            disp: 0,
                            elem_ty: ElemTy::I64,
                            vec_lanes: 1,
                        },
                        sc,
                    ),
                    ret1(tmp),
                ],
            )],
        );
        let secret_div = synth_lf(
            "ct_div",
            1,
            vec![sec],
            vec![blk(
                0,
                false,
                vec![
                    alu(AluKind::Div, tmp, sec, MachineOperand::Imm(7), sc),
                    ret1(tmp),
                ],
            )],
        );
        let secret_rem = synth_lf(
            "ct_rem",
            1,
            vec![sec],
            vec![blk(
                0,
                false,
                vec![
                    alu(AluKind::Rem, tmp, pub_r, MachineOperand::Reg(sec), sc),
                    ret1(tmp),
                ],
            )],
        );
        let secret_trip = synth_lf(
            "ct_trip",
            1,
            vec![sec],
            vec![
                blk(
                    0,
                    true,
                    vec![
                        alu(AluKind::Add, pub_r, pub_r, MachineOperand::Imm(1), sc),
                        li(
                            LoweredOp::CmpBranch {
                                kind: CmpKind::Ult,
                                lhs: pub_r,
                                rhs: MachineOperand::Reg(sec),
                                invert: false,
                                target_block: 0,
                            },
                            sc,
                        ),
                    ],
                ),
                blk(1, false, vec![ret1(tmp)]),
            ],
        );
        let branchless_sel = synth_lf(
            "ct_sel",
            1,
            vec![sec],
            vec![blk(
                0,
                false,
                vec![
                    li(
                        LoweredOp::Cmp {
                            kind: CmpKind::Eq,
                            dst: tmp,
                            lhs: sec,
                            rhs: MachineOperand::Imm(0),
                            elem_ty: ElemTy::I64,
                            mask_only: false,
                        },
                        sc,
                    ),
                    li(
                        LoweredOp::Select {
                            dst: tmp,
                            cond: tmp,
                            t_val: sec,
                            f_val: pub_r,
                            elem_ty: ElemTy::I64,
                            cond_is_mask: false,
                        },
                        sc,
                    ),
                    ret1(tmp),
                ],
            )],
        );

        for lf in [&secret_idx, &secret_div, &secret_rem, &secret_trip] {
            assert!(
                !check_ct_taint_non_interference(lf, 2),
                "{} must fail CT",
                lf.name
            );
        }
        assert!(check_ct_taint_non_interference(&branchless_sel, 2));

        let bad = [
            synth_path(Some(Ls::SgemmAvx2), secret_idx, 8, 0, true, cpu, &ctx_s2),
            synth_path(Some(Ls::MonoidAvx2), secret_div, 8, 0, true, cpu, &ctx_s2),
            synth_path(
                Some(Ls::ThetaSimdLoop),
                secret_rem,
                8,
                0,
                true,
                cpu,
                &ctx_s2,
            ),
            synth_path(
                Some(Ls::VecAlgebraAvx2),
                secret_trip,
                8,
                0,
                true,
                cpu,
                &ctx_s2,
            ),
        ];
        assert!(bad.iter().all(|p| p.b_inner == 0 && !p.ct_taint_ok));
        assert!(select_iia_compiled_path(&bad, &ctx_s2, cpu).is_none());

        let mut mixed = bad.to_vec();
        mixed.push(synth_path(
            Some(Ls::UnrolledLane),
            branchless_sel,
            64,
            0,
            true,
            cpu,
            &ctx_s2,
        ));
        assert_eq!(
            select_iia_compiled_path(&mixed, &ctx_s2, cpu)
                .unwrap()
                .selector,
            Some(Ls::UnrolledLane)
        );
    }

    #[test]
    fn law_v040_legacy_monoid_vs_vec_algebra_quotient_disjointness() {
        let mk_fold = |name: &str, ty: ElemTy, kind: u8| {
            let mut f = Function::new(name);
            f.return_tys = vec![ty];
            let ba = f.add_buf(dyn_buf(0, "a", BufAccess::ReadOnly, ty, ValueDomain::top()));
            let np = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
            let r = f.root_region;
            let la = pn(&mut f, r, ElemTy::U64, Op::SliceLen(ba));
            let init = ci(&mut f, r, ty, 0);
            let proj = wrap_outer_len_guard(&mut f, &[la], np, &[(init, ty)], |func, ti, args| {
                let (mem, acc, body) = (args[0], args[1], func.nodes[args[0]].region);
                let elem = ld(func, body, ty, mem, ba, ti);
                let op = match kind {
                    0 => Op::BitOr(acc, elem),
                    1 => Op::BitXor(acc, elem),
                    _ => Op::Add(acc, elem),
                };
                (mem, vec![pn(func, body, ty, op)])
            });
            f.set_results(r, vec![proj[1]]);
            f
        };

        let ctx = SccCallContext::default_zipf();
        let cpu = TargetCpu::Zen2;
        let u8_or = mk_fold("legacy_u8_bitor", ElemTy::U8, 0);
        let u8_xor = mk_fold("legacy_u8_bitxor", ElemTy::U8, 1);
        let u32_add = mk_fold("extended_u32_add", ElemTy::U32, 2);

        let selectors_for = |f: &Function| {
            let sw = build_loop_sw(f);
            let map = packed_base_reg_map(f, ArchProfile::X86_64Avx2).unwrap();
            let cands = collect_packed_simd_candidates(
                f,
                Some(&sw),
                &map,
                ArchProfile::X86_64Avx2,
                cpu,
                &DEFAULT_LOOP_SELECTOR_ORDER,
            );
            let sels: Vec<_> = cands.iter().map(|(s, _)| *s).collect();
            (sels, cands)
        };

        let (or_sels, or_cands) = selectors_for(&u8_or);
        let (xor_sels, xor_cands) = selectors_for(&u8_xor);
        let (u32_sels, u32_cands) = selectors_for(&u32_add);

        for (name, sels, cands, f) in [
            ("u8_bitor", &or_sels, &or_cands, &u8_or),
            ("u8_bitxor", &xor_sels, &xor_cands, &u8_xor),
        ] {
            assert!(
                sels.contains(&Ls::MonoidAvx2),
                "{name} must route to MonoidAvx2"
            );
            assert!(
                !sels.contains(&Ls::VecAlgebraAvx2),
                "{name} must defer from VecAlgebraAvx2 to MonoidAvx2: {sels:?}"
            );
            let (_, lf) = cands.iter().find(|(s, _)| *s == Ls::MonoidAvx2).unwrap();
            // MonoidAvx2 fold.rs preserves r_acc[63:8] via Scalar64 / ElemTy::U64 scalar merge.
            let has_u64_acc = lf.blocks.iter().flat_map(|b| &b.instrs).any(|ins| {
                matches!(
                    ins.op,
                    LoweredOp::Alu {
                        kind: AluKind::Or | AluKind::Xor,
                        elem_ty: ElemTy::U64,
                        ..
                    }
                )
            });
            assert!(
                has_u64_acc,
                "{name} MonoidAvx2 lowering must preserve r_acc[63:8]"
            );
            encode_and_verify_path(
                f,
                IrVariantId::Direct,
                Some(Ls::MonoidAvx2),
                lf.clone(),
                &ctx,
                cpu,
            )
            .unwrap();
        }

        // Counterfactual: uncovered u32 Add is rejected by MonoidAvx2 and emitted by VecAlgebraAvx2.
        assert!(!u32_sels.contains(&Ls::MonoidAvx2));
        assert!(u32_sels.contains(&Ls::VecAlgebraAvx2));
        assert_ne!(
            or_sels.contains(&Ls::VecAlgebraAvx2),
            u32_sels.contains(&Ls::VecAlgebraAvx2)
        );
        let (_, u32_lf) = u32_cands
            .iter()
            .find(|(s, _)| *s == Ls::VecAlgebraAvx2)
            .unwrap();
        encode_and_verify_path(
            &u32_add,
            IrVariantId::Direct,
            Some(Ls::VecAlgebraAvx2),
            u32_lf.clone(),
            &ctx,
            cpu,
        )
        .unwrap();
    }
}
