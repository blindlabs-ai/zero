#![forbid(unsafe_code)]

//! Gate G-CR: 64-seed SplitMix64 Church-Rosser `aegraph` confluence laws and
//! static `ISLE_RULES` overlap / priority-shadowing linter verification.

use zero::asm::isle::{
    ArchGuard, DomainGuard, ISLE_RULES, IslePattern, IsleRule, OverlapViolation, RuleAction,
    check_isle_rules, check_isle_rules_all, select_rule,
};
use zero::ir::{ArchProfile, ElemTy, Function, Op, ValueDomain};
use zero::opt::aegraph::{
    ExtraAegraphRule, ExtraRulePattern, ExtraRuleRhs, canonical_struct_hash,
    optimize_function_with_seed,
};
use zero::opt::commutator::{
    CONFLUENCE_SEED_COUNT, ConfluenceError, build_confluence_oos_kernels,
    check_confluence_with_extra_rules, check_kernel_confluence_64, run_confluence_audit_64,
};
use zero::opt::verify_function;

fn build_mul_add_kernel() -> Function {
    let mut f = Function::new("mul2_add3");
    let x = f.add_param("x", ElemTy::I64, ValueDomain::range(0, 1024));
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let c2 = f.push_node(r, ElemTy::I64, Op::ConstInt(2));
    let c3 = f.push_node(r, ElemTy::I64, Op::ConstInt(3));
    let mul = f.push_node(r, ElemTy::I64, Op::Mul(x, c2));
    let add = f.push_node(r, ElemTy::I64, Op::Add(mul, c3));
    f.set_results(r, vec![add]);
    f
}

fn build_add_pair_kernel() -> Function {
    let mut f = Function::new("add_pair");
    let x = f.add_param("x", ElemTy::I64, ValueDomain::range(0, 1024));
    let y = f.add_param("y", ElemTy::I64, ValueDomain::range(0, 1024));
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let add = f.push_node(r, ElemTy::I64, Op::Add(x, y));
    f.set_results(r, vec![add]);
    f
}

#[test]
fn gate_g_cr_good_64_seed_confluence_base_and_oos() {
    let report = run_confluence_audit_64(0x5A17_0474_C0DF_0001)
        .expect("64-seed confluence audit must pass on base + OOS kernels");
    assert_eq!(report.num_seeds, CONFLUENCE_SEED_COUNT);
    assert_eq!(report.num_seeds, 64);
    assert!(report.kernels_checked >= 11);
    assert!(report.all_hashes_equal);
    assert!(report.all_evals_equal);

    let kernels = build_confluence_oos_kernels(0xDEAD_BEEF_4747);
    for (idx, func) in kernels.iter().enumerate() {
        let seed = 0x1000_0000_u64 + (idx as u64) * 97;
        let (scalars, bufs) = zero::opt::commutator::build_eval_inputs(func, 11, seed);
        let rep = check_kernel_confluence_64(func, &scalars, &bufs, seed)
            .unwrap_or_else(|e| panic!("kernel {} failed 64-seed confluence: {e:?}", func.name));
        assert_eq!(rep.distinct_hashes.len(), 1);
        assert_eq!(rep.num_seeds, 64);
    }
}

#[test]
fn gate_g_cr_good_alpha_and_commutativity_hash_invariance() {
    let mut f1 = Function::new("alpha_a");
    let x1 = f1.add_param("x", ElemTy::I64, ValueDomain::top());
    let y1 = f1.add_param("y", ElemTy::I64, ValueDomain::top());
    f1.return_tys = vec![ElemTy::I64];
    let r1 = f1.root_region;
    let c5a = f1.push_node(r1, ElemTy::I64, Op::ConstInt(5));
    let c9a = f1.push_node(r1, ElemTy::I64, Op::ConstInt(9));
    let mx1 = f1.push_node(r1, ElemTy::I64, Op::Add(x1, c5a));
    let my1 = f1.push_node(r1, ElemTy::I64, Op::Add(c9a, y1));
    let s1 = f1.push_node(r1, ElemTy::I64, Op::Sub(mx1, my1));
    f1.set_results(r1, vec![s1]);

    let mut f2 = Function::new("alpha_b");
    let x2 = f2.add_param("x", ElemTy::I64, ValueDomain::top());
    let y2 = f2.add_param("y", ElemTy::I64, ValueDomain::top());
    f2.return_tys = vec![ElemTy::I64];
    let r2 = f2.root_region;
    let c9b = f2.push_node(r2, ElemTy::I64, Op::ConstInt(9));
    let c5b = f2.push_node(r2, ElemTy::I64, Op::ConstInt(5));
    let _ = f2.push_node(r2, ElemTy::I64, Op::ConstInt(777));
    let my2 = f2.push_node(r2, ElemTy::I64, Op::Add(y2, c9b));
    let mx2 = f2.push_node(r2, ElemTy::I64, Op::Add(c5b, x2));
    let s2 = f2.push_node(r2, ElemTy::I64, Op::Sub(mx2, my2));
    f2.set_results(r2, vec![s2]);

    assert_eq!(canonical_struct_hash(&f1), canonical_struct_hash(&f2));

    let mut f_diff = f2.clone();
    let r_diff = f_diff.root_region;
    let swapped = f_diff.push_node(r_diff, ElemTy::I64, Op::Sub(my2, mx2));
    f_diff.set_results(r_diff, vec![swapped]);
    assert_ne!(canonical_struct_hash(&f1), canonical_struct_hash(&f_diff));
}

#[test]
fn gate_g_cr_sin_non_commutative_rule_pair_diverges() {
    let f = build_mul_add_kernel();
    let good = check_kernel_confluence_64(&f, &[5], &[], 0x47_5401)
        .expect("baseline production rules must be confluent on mul2_add3");
    assert_eq!(good.distinct_hashes.len(), 1);

    let critical_pair = [
        ExtraAegraphRule {
            pattern: ExtraRulePattern::MulConst(2),
            rhs: ExtraRuleRhs::ShiftLeftConst(1),
            subsume: true,
        },
        ExtraAegraphRule {
            pattern: ExtraRulePattern::AddOfMulConst(2),
            rhs: ExtraRuleRhs::ConstInt(99),
            subsume: true,
        },
    ];
    let err = check_confluence_with_extra_rules(&f, &[5], &[], 0x47_5401, &critical_pair)
        .expect_err("non-commutative critical pair must fail confluence");
    let ConfluenceError::Divergence(v) = err else {
        panic!("expected Divergence error, got {err:?}");
    };
    assert_ne!(v.hash_a, v.hash_b);
    assert!(v.eval_diverged);

    let fix = verify_function(&f).expect("verify mul2_add3");
    let opt_a = optimize_function_with_seed(&f, &fix, v.seed_a, &critical_pair).expect("seed_a");
    let opt_b = optimize_function_with_seed(&f, &fix, v.seed_b, &critical_pair).expect("seed_b");
    let eval_a = opt_a.func.eval(&[5], &mut []).expect("eval_a");
    let eval_b = opt_b.func.eval(&[5], &mut []).expect("eval_b");
    assert_ne!(eval_a, eval_b);

    let g = build_add_pair_kernel();
    let rival_pair = [
        ExtraAegraphRule {
            pattern: ExtraRulePattern::AddAny,
            rhs: ExtraRuleRhs::KeepLhs,
            subsume: true,
        },
        ExtraAegraphRule {
            pattern: ExtraRulePattern::AddAny,
            rhs: ExtraRuleRhs::KeepRhs,
            subsume: true,
        },
    ];
    let err2 = check_confluence_with_extra_rules(&g, &[3, 10], &[], 0x47_5402, &rival_pair)
        .expect_err("competing KeepLhs vs KeepRhs rules must diverge");
    let ConfluenceError::Divergence(v2) = err2 else {
        panic!("expected Divergence error for rival_pair, got {err2:?}");
    };
    assert_ne!(v2.hash_a, v2.hash_b);
    assert!(v2.eval_diverged);
}

#[test]
fn gate_g_cr_good_live_isle_rules_pass() {
    assert_eq!(check_isle_rules(ISLE_RULES), Ok(()));
    assert!(check_isle_rules_all(ISLE_RULES).is_empty());

    let r_u8 = select_rule(
        IslePattern::Alu(zero::ir::AluKind::Add),
        ValueDomain::range(0, 255),
        false,
        ArchProfile::X86_64Avx2,
    )
    .expect("u8 add rule");
    assert_eq!(r_u8.name, "avx2_u8x32_add");
    assert_eq!(r_u8.priority, 92);

    let r_i16 = select_rule(
        IslePattern::Alu(zero::ir::AluKind::Add),
        ValueDomain::range(-100, 100),
        false,
        ArchProfile::X86_64Avx2,
    )
    .expect("i16 add rule");
    assert_eq!(r_i16.name, "avx2_i16x16_add");
    assert_eq!(r_i16.priority, 90);
}

#[test]
fn gate_g_cr_sin_colliding_priority_and_inverted_shadow_rejected() {
    let colliding = [
        IsleRule {
            name: "r_u8_add",
            pattern: IslePattern::Alu(zero::ir::AluKind::Add),
            domain_guard: DomainGuard::FitsU8,
            arch_guard: ArchGuard::Avx2Plus,
            priority: 90,
            action: RuleAction::EmitVecU8x32,
        },
        IsleRule {
            name: "r_i16_add",
            pattern: IslePattern::Alu(zero::ir::AluKind::Add),
            domain_guard: DomainGuard::FitsI16,
            arch_guard: ArchGuard::Avx2Plus,
            priority: 90,
            action: RuleAction::EmitVecI16x16,
        },
    ];
    let err_col = check_isle_rules(&colliding).expect_err("colliding priority must fail");
    assert!(matches!(
        err_col,
        OverlapViolation::CollidingPriority { priority: 90, .. }
    ));
    let mut saw_col_match = 0usize;
    for r in &colliding {
        if r.pattern == IslePattern::Alu(zero::ir::AluKind::Add)
            && matches!(r.domain_guard, DomainGuard::FitsU8 | DomainGuard::FitsI16)
        {
            saw_col_match += 1;
        }
    }
    assert_eq!(saw_col_match, 2);

    let partial_overlap_col = [
        IsleRule {
            name: "r_i8",
            pattern: IslePattern::Cmp,
            domain_guard: DomainGuard::FitsI8,
            arch_guard: ArchGuard::Avx2Plus,
            priority: 88,
            action: RuleAction::EmitVecI16x16,
        },
        IsleRule {
            name: "r_u8",
            pattern: IslePattern::Cmp,
            domain_guard: DomainGuard::FitsU8,
            arch_guard: ArchGuard::Any,
            priority: 88,
            action: RuleAction::EmitVecU8x32,
        },
    ];
    assert!(matches!(
        check_isle_rules(&partial_overlap_col),
        Err(OverlapViolation::CollidingPriority { priority: 88, .. })
    ));

    let shadowed = [
        IsleRule {
            name: "broad_any_add",
            pattern: IslePattern::Alu(zero::ir::AluKind::Add),
            domain_guard: DomainGuard::Any,
            arch_guard: ArchGuard::Avx2Plus,
            priority: 95,
            action: RuleAction::EmitVecI64x4,
        },
        IsleRule {
            name: "narrow_u8_add",
            pattern: IslePattern::Alu(zero::ir::AluKind::Add),
            domain_guard: DomainGuard::FitsU8,
            arch_guard: ArchGuard::Avx2Plus,
            priority: 90,
            action: RuleAction::EmitVecU8x32,
        },
    ];
    let err_shad = check_isle_rules(&shadowed).expect_err("inverted shadow must fail");
    assert!(matches!(
        err_shad,
        OverlapViolation::InvertedShadow {
            broader_priority: 95,
            narrower_priority: 90,
            ..
        }
    ));
    let live_u8 = select_rule(
        IslePattern::Alu(zero::ir::AluKind::Add),
        ValueDomain::range(0, 255),
        false,
        ArchProfile::X86_64Avx2,
    )
    .expect("live u8 rule");
    assert_ne!(live_u8.name, "avx2_i64x4_add");

    let arch_shadowed = [
        IsleRule {
            name: "broad_arch_fma",
            pattern: IslePattern::Fma,
            domain_guard: DomainGuard::Any,
            arch_guard: ArchGuard::Any,
            priority: 98,
            action: RuleAction::EmitScalar,
        },
        IsleRule {
            name: "avx512_fma",
            pattern: IslePattern::Fma,
            domain_guard: DomainGuard::Any,
            arch_guard: ArchGuard::Avx512,
            priority: 92,
            action: RuleAction::EmitVecF32x16,
        },
    ];
    assert!(matches!(
        check_isle_rules(&arch_shadowed),
        Err(OverlapViolation::InvertedShadow {
            broader_priority: 98,
            narrower_priority: 92,
            ..
        })
    ));
}
