//! Implementation modules for `loop_norm` passes and `WhyNotFe` diagnostics.

mod early_exit;
mod guard_elide;
mod helpers;
mod hot_path;
mod iv_canon;
mod prune;
mod unrotate;
mod why_not;

use crate::ir::Function;

pub use hot_path::{HotPathThetaClass, classify_hot_path_theta};
pub use why_not::{diagnose_fe_function, diagnose_fe_source};

const MAX_NORM_ROUNDS: usize = 8;

/// Normalizes counted RVSDG loops in-place into canonical `0`-init stride-`1`
/// `Op::Theta` form, preserving `Op::BoundsCheck` and all unguarded safety
/// assertions. Returns the total discrete normalization edits applied (`0` on
/// a second call).
pub fn normalize_counted_loops(func: &mut Function) -> usize {
    if func.validate().is_err() {
        return 0;
    }

    let mut total_edits = 0usize;
    for _ in 0..MAX_NORM_ROUNDS {
        let mut edits = 0usize;
        let protected = helpers::collect_protected_nodes(func);
        edits += helpers::simplify_pure_scalars(func, &protected);
        edits += prune::flatten_pure_inner_gammas(func, &protected);
        edits += iv_canon::canonicalize_counted_ivs(func, &protected);
        edits += early_exit::normalize_early_exit_scans(func, &protected);
        edits += guard_elide::elide_proven_loop_guards(func, &protected);
        edits += prune::prune_loop_slots_and_dead_nodes(func, &protected);
        total_edits += edits;
        if edits == 0 {
            break;
        }
    }
    if total_edits > 0 {
        helpers::compact_unreachable_regions(func);
    }
    total_edits
}
