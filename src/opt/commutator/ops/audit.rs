//! Executable `[opt_passes, classify]` commutator and OOS-algebra audit.

use crate::ir::{ArchProfile, Function};

use crate::opt::monoid_vec::{
    WhyNotMonoid, classify_monoid_theta, classify_vec_algebra, diagnose_monoid_eligibility,
    normalize_monoid_theta_ir,
};
use crate::opt::prove_and_optimize;

use super::super::types::CommutatorAuditReport;
use super::fixtures_base::build_random_base_monoid;
use super::fixtures_oos::{build_non_associative_counterfactuals, build_oos_algebra_monoids};
use super::perturb::{SplitMix64, perturb_monoid_function};

/// Runs the executable commutator defect, OOS-algebra lift, and counterfactual
/// non-associative knockout audit driven deterministically by `seed`.
#[must_use]
pub fn run_commutator_audit(seed: u64) -> CommutatorAuditReport {
    let mut rng = SplitMix64::new(seed);
    let mut total_trials = 0usize;
    let mut defect_count = 0usize;
    let mut eval_parity_ok = 0usize;

    // 1. Base 4-drawer commutator trials across perturbations + opt passes.
    for idx in 0..12usize {
        total_trials += 1;
        let (f_base, num_bufs) = build_random_base_monoid(idx, &mut rng);
        let f_perm = perturb_monoid_function(&f_base, &mut rng);
        let mut f_norm = f_perm.clone();
        let _ = normalize_monoid_theta_ir(&mut f_norm);
        let second_edits = normalize_monoid_theta_ir(&mut f_norm);

        let sig_base = diagnose_monoid_eligibility(&f_base);
        let sig_perm = diagnose_monoid_eligibility(&f_perm);
        let sig_norm = diagnose_monoid_eligibility(&f_norm);

        let opt_base = prove_and_optimize(&f_base, ArchProfile::X86_64Avx2);
        let opt_perm = prove_and_optimize(&f_perm, ArchProfile::X86_64Avx2);
        let opt_sigs_ok = match (&opt_base, &opt_perm) {
            (Ok(ob), Ok(op)) => {
                let sb = diagnose_monoid_eligibility(&ob.optimized.func);
                let sp = diagnose_monoid_eligibility(&op.optimized.func);
                sb.is_ok() && sb == sig_base && sp == sig_base
            }
            _ => false,
        };

        let len = (rng.next_usize(49) + 1) as i64;
        let eval_ok = check_eval_parity(
            &[
                &f_base,
                &f_perm,
                &f_norm,
                &opt_base
                    .as_ref()
                    .map(|r| r.optimized.func.clone())
                    .unwrap_or_else(|_| f_base.clone()),
                &opt_perm
                    .as_ref()
                    .map(|r| r.optimized.func.clone())
                    .unwrap_or_else(|_| f_perm.clone()),
            ],
            num_bufs,
            len,
            &mut rng,
        );
        if eval_ok {
            eval_parity_ok += 1;
        }

        if second_edits != 0
            || sig_base.is_err()
            || sig_base != sig_perm
            || sig_base != sig_norm
            || !opt_sigs_ok
            || !eval_ok
        {
            defect_count += 1;
        }
    }

    // 2. OOS unseen associative monoids (must miss 4 drawers, hit VecAlgebra, commute & eval-match).
    let oos_cases = build_oos_algebra_monoids(&mut rng);
    let oos_total = oos_cases.len();
    let mut oos_hits = 0usize;
    for (_name, f_oos, num_bufs) in oos_cases {
        total_trials += 1;
        let f_perm = perturb_monoid_function(&f_oos, &mut rng);
        let mut f_norm = f_perm.clone();
        let _ = normalize_monoid_theta_ir(&mut f_norm);

        let misses_4_drawers = classify_monoid_theta(&f_oos).is_none();
        let p_base = classify_vec_algebra(&f_oos);
        let p_perm = classify_vec_algebra(&f_perm);
        let p_norm = classify_vec_algebra(&f_norm);

        let len = (rng.next_usize(49) + 1) as i64;
        let eval_ok = check_eval_parity(&[&f_oos, &f_perm, &f_norm], num_bufs, len, &mut rng);
        if eval_ok {
            eval_parity_ok += 1;
        }

        let alg_ok = match (&p_base, &p_perm, &p_norm) {
            (Ok(a), Ok(b), Ok(c)) => a.kind == b.kind && a.kind == c.kind && !a.is_avx2_lowerable(),
            _ => false,
        };
        if misses_4_drawers && alg_ok && eval_ok {
            oos_hits += 1;
        } else {
            defect_count += 1;
        }
    }

    // 3. Non-associative counterfactual knockouts (must reject as NonAssociativeOp).
    let bad_cases = build_non_associative_counterfactuals();
    let non_associative_total = bad_cases.len();
    let mut non_associative_rejected = 0usize;
    for (_name, f_bad) in bad_cases {
        total_trials += 1;
        let d_res = diagnose_monoid_eligibility(&f_bad);
        let a_res = classify_vec_algebra(&f_bad);
        if d_res == Err(WhyNotMonoid::NonAssociativeOp)
            && a_res == Err(WhyNotMonoid::NonAssociativeOp)
        {
            non_associative_rejected += 1;
        } else {
            defect_count += 1;
        }
    }

    let commutator_defect_rate = (defect_count as f64) / (total_trials.max(1) as f64);
    let pass = defect_count == 0
        && total_trials > 0
        && oos_hits >= 4
        && non_associative_rejected == non_associative_total;

    CommutatorAuditReport {
        seed,
        total_trials,
        defect_count,
        commutator_defect_rate,
        eval_parity_ok,
        oos_algebra_monoid_hits: (oos_hits, oos_total),
        non_associative_rejected,
        non_associative_total,
        pass,
    }
}

fn check_eval_parity(funcs: &[&Function], num_bufs: usize, len: i64, rng: &mut SplitMix64) -> bool {
    let mut base_bufs = Vec::with_capacity(num_bufs);
    for b_idx in 0..num_bufs {
        let sz = if b_idx == 2 { 16 } else { len as usize };
        let mut v = Vec::with_capacity(sz);
        for _ in 0..sz {
            v.push((rng.next_u64() & 0xff) as i64);
        }
        base_bufs.push(v);
    }

    let mut expected_out = None;
    let mut expected_bufs = None;
    for f in funcs {
        let mut bufs = base_bufs.clone();
        let Ok(out) = f.eval(&[len], &mut bufs) else {
            return false;
        };
        if let Some(ref exp) = expected_out {
            if &out != exp || Some(&bufs) != expected_bufs.as_ref() {
                return false;
            }
        } else {
            expected_out = Some(out);
            expected_bufs = Some(bufs);
        }
    }
    true
}
