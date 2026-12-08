//! Conservative Z3 branch-feasibility pruner and self-certifying partition
//! solver for bounded symbolic loops.

mod certify;
mod partition;
mod prober;

use std::time::Instant;

pub(super) use partition::solve_tv_with_partition;
pub(super) use prober::FeasibilityProber;

const PARTITION_FAST_PROBE_MS: u32 = 450;
const LEMMA_PROBE_TIMEOUT_MS: u32 = 500;

pub(super) fn rem_deadline_ms(deadline: Instant) -> u32 {
    u32::try_from(
        deadline
            .saturating_duration_since(Instant::now())
            .as_millis(),
    )
    .unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use crate::ir::{CmpKind, ElemTy, Function, Op, RegionKind, ValueDomain};

    use crate::tv::rvsdg_bv::{allocate_shared_inputs, encode_function_bv_bounded_with_partition};
    use crate::tv::smt2::{SmtBuilder, TvVerdict, bv_u64, bveq, bvne, smt_not, smt_or};

    use super::LEMMA_PROBE_TIMEOUT_MS;
    use super::certify::certify_partition_lemmas;
    use super::partition::{build_refined_partition_slices, check_sat_with_partition};

    fn build_bounded_gamma_theta_fn() -> Function {
        let mut f = Function::new("bounded_sum");
        let root = f.root_region;
        let n = f.add_param("n", ElemTy::U64, ValueDomain::top());
        let c0 = f.push_node(root, ElemTy::I64, Op::ConstInt(0));
        let c0u = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
        let enter = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, n, c0u));

        let br_skip = f.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let skip_acc = f.add_region_arg(br_skip, ElemTy::I64, None);
        let _skip_n = f.add_region_arg(br_skip, ElemTy::U64, None);
        f.set_results(br_skip, vec![skip_acc]);

        let br_loop = f.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let lp_acc0 = f.add_region_arg(br_loop, ElemTy::I64, None);
        let lp_n = f.add_region_arg(br_loop, ElemTy::U64, None);
        let tb = f.new_region(br_loop, RegionKind::ThetaBody { theta_node: 0 });
        let tb_i = f.add_region_arg(tb, ElemTy::U64, None);
        let tb_acc = f.add_region_arg(tb, ElemTy::I64, None);
        let tb_n = f.add_region_arg(tb, ElemTy::U64, None);
        let c1u = f.push_node(tb, ElemTy::U64, Op::ConstInt(1));
        let c7i = f.push_node(tb, ElemTy::I64, Op::ConstInt(7));
        let next_i = f.push_node(tb, ElemTy::U64, Op::Add(tb_i, c1u));
        let next_acc = f.push_node(tb, ElemTy::I64, Op::Add(tb_acc, c7i));
        let cont = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, tb_n));
        f.set_results(tb, vec![cont, next_i, next_acc, tb_n]);

        let c0_lp = f.push_node(br_loop, ElemTy::U64, Op::ConstInt(0));
        let theta = f.push_node(
            br_loop,
            ElemTy::U64,
            Op::Theta {
                inputs: vec![c0_lp, lp_acc0, lp_n],
                body: tb,
                output_tys: vec![ElemTy::U64, ElemTy::I64, ElemTy::U64],
            },
        );
        f.regions[tb].kind = RegionKind::ThetaBody { theta_node: theta };
        let res_acc = f.push_node(
            br_loop,
            ElemTy::I64,
            Op::Project {
                owner: theta,
                index: 1,
            },
        );
        f.set_results(br_loop, vec![res_acc]);

        let gamma = f.push_node(
            root,
            ElemTy::I64,
            Op::Gamma {
                pred: enter,
                inputs: vec![c0, n],
                branches: vec![br_skip, br_loop],
                output_tys: vec![ElemTy::I64],
            },
        );
        f.regions[br_skip].kind = RegionKind::GammaBranch {
            gamma_node: gamma,
            branch_idx: 0,
        };
        f.regions[br_loop].kind = RegionKind::GammaBranch {
            gamma_node: gamma,
            branch_idx: 1,
        };
        let out = f.push_node(
            root,
            ElemTy::I64,
            Op::Project {
                owner: gamma,
                index: 0,
            },
        );
        f.return_tys = vec![ElemTy::I64];
        f.set_results(root, vec![out]);
        f
    }

    #[test]
    fn incomplete_partition_is_rejected_by_slice0_and_fails_closed() {
        let func = build_bounded_gamma_theta_fn();
        let mut builder = SmtBuilder::new();
        let inputs = allocate_shared_inputs(&mut builder, &func).expect("inputs");
        let (ir_out, _, bounds, partition) =
            encode_function_bv_bounded_with_partition(&mut builder, &func, "ir", &inputs, 4)
                .expect("encode partition");
        for b in bounds {
            builder.assert(&b);
        }
        // Expect 1 Gamma-skip cell (n == 0) + 4 Theta exit cells (n in 1..=4) = 5 cells.
        assert_eq!(partition.len(), 5);

        // Complete partition passes Slice 0 exhaustiveness proof (unsat).
        let complete_guard = smt_not(&smt_or(&partition));
        let complete_verdict = builder
            .check_sat_slices_with_z3(None, 4_000, std::slice::from_ref(&complete_guard))
            .expect("complete slice 0");
        assert_eq!(complete_verdict, TvVerdict::ProvenEquivalent);

        // Dropping step 4 creates an incomplete partition; Slice 0 MUST catch it (SAT).
        let incomplete = partition[..4].to_vec();
        let incomplete_guard = smt_not(&smt_or(&incomplete));
        let incomplete_verdict = builder
            .check_sat_slices_with_z3(None, 4_000, std::slice::from_ref(&incomplete_guard))
            .expect("incomplete slice 0");
        assert_ne!(incomplete_verdict, TvVerdict::ProvenEquivalent);
        assert!(matches!(incomplete_verdict, TvVerdict::Counterexample(_)));

        // Fail-closed check: a failure predicate active ONLY on the missing cell (n == 4 -> ret == 28)
        // must NOT be falsely reported UNSAT when using the incomplete partition.
        let bug_on_step4 = bveq(&ir_out.returns[0], &bv_u64(28, 64));
        let fail_closed = check_sat_with_partition(
            &builder,
            None,
            4_000,
            std::slice::from_ref(&bug_on_step4),
            &incomplete,
        )
        .expect("fail-closed fallback");
        assert_ne!(fail_closed, TvVerdict::ProvenEquivalent);
        assert!(matches!(fail_closed, TvVerdict::Counterexample(_)));

        // Sound baseline on a valid invariant (`ret == n * 7`? Here check `ret != 99` under complete partition).
        let no_99 = bveq(&ir_out.returns[0], &bv_u64(99, 64));
        let ok_verdict =
            check_sat_with_partition(&builder, None, 4_000, &[no_99], &partition).expect("unsat");
        assert_eq!(ok_verdict, TvVerdict::ProvenEquivalent);
    }

    #[test]
    fn forged_or_unproved_lemma_is_rejected_by_self_certifier() {
        use crate::tv::smt2::{bvuge, bvule, smt_ite};

        let mut builder = SmtBuilder::new();
        let n = builder.declare_bv("n", 64);
        let lim_expr = smt_ite(&bvule(&n, &bv_u64(10, 64)), &n, &bv_u64(10, 64));
        let m = builder.define_bv("merge_lim", 64, &lim_expr);

        // Cell 0 (`n >= 5`): `n != 0` IS entailed, whereas `m == 5` is NOT entailed (m can be 5..=10).
        // Cell 1 (`n < 5`): completes the partition so Slice 0 is exhaustive.
        let cell_ge5 = bvuge(&n, &bv_u64(5, 64));
        let cell_lt5 = crate::tv::smt2::bvult(&n, &bv_u64(5, 64));

        let certified = certify_partition_lemmas(
            &builder,
            None,
            &[cell_ge5.clone(), cell_lt5.clone()],
            LEMMA_PROBE_TIMEOUT_MS,
        )
        .expect("certify");
        let lemmas_ge5 = certified[0].as_ref().expect("cell_ge5 is feasible");
        assert!(
            lemmas_ge5.iter().any(|l| l == &bvne(&n, &bv_u64(0, 64))),
            "expected certified non-zero lemma for n under n >= 5, got {lemmas_ge5:?}"
        );
        assert!(
            !lemmas_ge5.iter().any(|l| l == &bveq(&m, &bv_u64(5, 64))),
            "forged/unproved equality m == 5 must NOT be certified under n >= 5"
        );

        // Counterfactual: a forged equality `m == 5` makes `(distinct m 6)` still SAT,
        // whereas under `n == 5` (`m == 5` IS certified), a buggy target `m != 6` MUST stay SAT (`assert_ne!`).
        let cell_eq5 = bveq(&n, &bv_u64(5, 64));
        let certified_eq5 =
            certify_partition_lemmas(&builder, None, &[cell_eq5.clone()], LEMMA_PROBE_TIMEOUT_MS)
                .expect("certify eq5");
        let lemmas_eq5 = certified_eq5[0].as_ref().expect("cell_eq5 is feasible");
        assert!(
            lemmas_eq5.iter().any(|l| l == &bveq(&m, &bv_u64(5, 64))),
            "exact cell n == 5 must certify m == 5, got {lemmas_eq5:?}"
        );

        let buggy_goal = bvne(&m, &bv_u64(6, 64));
        let refined_bug = build_refined_partition_slices(
            &builder,
            None,
            LEMMA_PROBE_TIMEOUT_MS,
            &[cell_ge5, cell_lt5],
            &buggy_goal,
        )
        .expect("refined");
        let bug_verdict = builder
            .check_sat_slices_with_z3(None, 4_000, &refined_bug)
            .expect("z3");
        assert_ne!(bug_verdict, TvVerdict::ProvenEquivalent);
        assert!(matches!(bug_verdict, TvVerdict::Counterexample(_)));
    }

    #[test]
    fn forced_1ms_z3_timeout_in_certify_partition_lemmas_fails_closed() {
        use crate::tv::smt2::{bvadd, bvmul, bvor, bvudiv, bvurem};

        let mut builder = SmtBuilder::new();
        let x = builder.declare_bv("x", 64);
        let y = builder.declare_bv("y", 64);
        let yp1 = bvor(&y, &bv_u64(1, 64));
        let lhs = bvadd(&bvmul(&bvudiv(&x, &yp1), &yp1), &bvurem(&x, &yp1));
        let hard_cell = bvne(&lhs, &x);
        let easy_cell = bveq(&x, &bv_u64(7, 64));

        let err_0ms = certify_partition_lemmas(&builder, None, &[easy_cell.clone()], 0);
        assert!(err_0ms.is_err(), "0ms timeout must fail closed");

        let t0 = Instant::now();
        let err_1ms = certify_partition_lemmas(&builder, None, &[hard_cell], 1);
        assert!(
            err_1ms.is_err(),
            "forced 1ms Z3 timeout must fail closed with Err, got {err_1ms:?}"
        );
        assert!(t0.elapsed().as_secs() < 5, "1ms Z3 timeout must not hang");

        let ok_easy = certify_partition_lemmas(&builder, None, &[easy_cell], 4_000);
        assert!(ok_easy.is_ok());
        assert_ne!(err_1ms.is_ok(), ok_easy.is_ok());
    }
}
