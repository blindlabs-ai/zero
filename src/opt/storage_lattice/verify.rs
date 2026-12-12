//! Independent O(|V| + |E|) conflict/capacity/hot-loop/lower-bound verifier
//! and Lean 4.36.0 SHA-256 + comment-stripped banned-token integrity guard.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::ir::Function;
use crate::opt::cold_spill::is_clique;
use crate::tcb::sha256_hex;

use super::lattice::{
    LatticeErr, StorageLoc, StoragePlan, StorageTier, build_unified_liveness,
    clique_floor_for_nodes, compute_node_eligibility,
};

/// Exact SHA-256 hex digest of `lean/ZeroStorageLatticeSpec.lean`.
pub const LEAN_STORAGE_LATTICE_SPEC_SHA256: &str =
    "6857f2687276e8906ca799173a6df19ca30580ea8004f2a24f0869364125350c";

const BANNED_LEAN_TOKENS: [&str; 8] = [
    "sorry",
    "axiom",
    "admit",
    "unsafe",
    "partial",
    "native_decide",
    "ofReduceBool",
    "ofReduceNat",
];

/// Strips Lean `--` line comments and nested `/- ... -/` block comments.
#[must_use]
pub fn strip_lean_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut block_depth = 0usize;
    let mut in_line_comment = false;

    while i < bytes.len() {
        if in_line_comment {
            if bytes[i] == b'\n' {
                in_line_comment = false;
                out.push(b'\n');
            }
            i += 1;
            continue;
        }
        if block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'-' {
                block_depth += 1;
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'-' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    out.push(b'\n');
                }
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'-' && bytes[i + 1] == b'-' {
            in_line_comment = true;
            i += 2;
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'-' {
            block_depth = 1;
            i += 2;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn find_banned_lean_ident(stripped: &str) -> Option<&'static str> {
    stripped
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .find_map(|word| BANNED_LEAN_TOKENS.iter().copied().find(|&t| t == word))
}

/// Verifies `lean/ZeroStorageLatticeSpec.lean` SHA-256 digest, comment-stripped
/// banned-token absence, and absence of `.olean` artifacts in `lean/`.
pub fn verify_lean_spec_integrity(spec_path: &Path) -> Result<(), LatticeErr> {
    let bytes = fs::read(spec_path).map_err(|e| LatticeErr::LeanDigestMismatch {
        expected: LEAN_STORAGE_LATTICE_SPEC_SHA256,
        actual: format!("read-error: {e}"),
    })?;
    let actual_sha = sha256_hex(&bytes);
    if actual_sha != LEAN_STORAGE_LATTICE_SPEC_SHA256 {
        return Err(LatticeErr::LeanDigestMismatch {
            expected: LEAN_STORAGE_LATTICE_SPEC_SHA256,
            actual: actual_sha,
        });
    }
    let src = String::from_utf8_lossy(&bytes);
    let stripped = strip_lean_comments(&src);
    if let Some(tok) = find_banned_lean_ident(&stripped) {
        return Err(LatticeErr::BannedLeanToken { token: tok });
    }
    if let Some(lean_dir) = spec_path.parent()
        && let Ok(entries) = fs::read_dir(lean_dir)
    {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().is_some_and(|ext| ext == "olean") {
                return Err(LatticeErr::LeanArtifactsPresent {
                    path: p.display().to_string(),
                });
            }
        }
    }
    Ok(())
}

/// Independently verifies `plan` against `func` in O(|V| + |E|):
/// - eligibility, capacity, and hot-loop zero-stack invariants
/// - interference edge conflict-freedom
/// - peak clique certificate & weighted lattice pigeonhole lower bound
/// - exact tier tallies and total cost accounting
pub fn verify_storage_plan(func: &Function, plan: &StoragePlan) -> Result<(), LatticeErr> {
    func.validate().map_err(LatticeErr::InvalidFunction)?;
    let n = func.nodes.len();
    let elig = compute_node_eligibility(func);
    if plan.eligibility != elig {
        let mismatch = plan
            .eligibility
            .iter()
            .zip(elig.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        return Err(LatticeErr::InvalidCliqueCertificate { node: mismatch });
    }
    if plan.active.len() != n
        || plan
            .active
            .iter()
            .zip(elig.iter())
            .any(|(&a, e)| a != e.active)
    {
        return Err(LatticeErr::TallyMismatch {
            field: "active",
            expected: elig.iter().filter(|e| e.active).count(),
            actual: plan.active.iter().filter(|&&a| a).count(),
        });
    }

    let graph = build_unified_liveness(func, &elig);
    let mut loc_vec: Vec<Option<StorageLoc>> = vec![None; n];
    for (&nid, &loc) in &plan.locs {
        if nid >= n || !elig[nid].active {
            return Err(LatticeErr::UnexpectedAssignment { node: nid });
        }
        loc_vec[nid] = Some(loc);
    }

    let (mut imm_c, mut gpr_c, mut xmm_c, mut stk_c) = (0, 0, 0, 0);
    let mut stack_slots = BTreeSet::new();
    let mut total_cost = 0u64;

    for (nid, &e) in elig.iter().enumerate() {
        if !e.active {
            continue;
        }
        let loc = loc_vec[nid].ok_or(LatticeErr::MissingAssignment { node: nid })?;
        if let StorageLoc::Stack(slot) = loc
            && e.is_hot
        {
            return Err(LatticeErr::HotSpillForbidden { node: nid, slot });
        }
        if !loc.fits(plan.caps, e) {
            return Err(LatticeErr::NodeIneligible { node: nid, loc });
        }
        total_cost += u64::from(loc.cost());
        match loc.tier() {
            StorageTier::Imm => imm_c += 1,
            StorageTier::Gpr => gpr_c += 1,
            StorageTier::Xmm => xmm_c += 1,
            StorageTier::Stack => {
                stk_c += 1;
                if let StorageLoc::Stack(slot) = loc {
                    stack_slots.insert(slot);
                }
            }
        }
    }

    for (u, adj) in graph.adj.iter().enumerate() {
        let Some(lu) = loc_vec[u] else {
            continue;
        };
        for &v in adj {
            if u < v
                && let Some(lv) = loc_vec[v]
                && lu.conflicts_with(lv)
            {
                return Err(LatticeErr::InterferenceConflict {
                    a: u,
                    b: v,
                    loc: lu,
                });
            }
        }
    }

    let mut seen_clique = BTreeSet::new();
    let mut clique_cost = 0u64;
    for &nid in &plan.peak_clique_nodes {
        if nid >= n || !elig[nid].active || !seen_clique.insert(nid) {
            return Err(LatticeErr::InvalidCliqueCertificate { node: nid });
        }
        if let Some(loc) = loc_vec[nid] {
            clique_cost += u64::from(loc.cost());
        }
    }
    if !is_clique(&graph, &plan.peak_clique_nodes) {
        let bad = plan.peak_clique_nodes.first().copied().unwrap_or(0);
        return Err(LatticeErr::InvalidCliqueCertificate { node: bad });
    }
    let expected_floor = clique_floor_for_nodes(&plan.peak_clique_nodes, &elig, plan.caps);
    if plan.peak_clique_floor != expected_floor {
        return Err(LatticeErr::LowerBoundViolated {
            actual_cost: plan.peak_clique_floor,
            clique_floor: expected_floor,
        });
    }
    if clique_cost < expected_floor || total_cost < expected_floor {
        return Err(LatticeErr::LowerBoundViolated {
            actual_cost: clique_cost.min(total_cost),
            clique_floor: expected_floor,
        });
    }

    let checks = [
        ("imm_count", imm_c, plan.imm_count),
        ("gpr_count", gpr_c, plan.gpr_count),
        ("xmm_count", xmm_c, plan.xmm_count),
        ("stack_spills", stk_c, plan.stack_spills),
        (
            "stack_slots_coalesced",
            stack_slots.len(),
            plan.stack_slots_coalesced,
        ),
        ("hot_spills", 0, plan.hot_spills),
    ];
    for (field, expected, actual) in checks {
        if expected != actual {
            return Err(LatticeErr::TallyMismatch {
                field,
                expected,
                actual,
            });
        }
    }
    if total_cost != plan.total_cost {
        return Err(LatticeErr::CostMismatch {
            expected: total_cost,
            actual: plan.total_cost,
        });
    }

    Ok(())
}
