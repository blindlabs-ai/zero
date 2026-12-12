//! Static ISLE rule overlap and priority-shadowing linter over `ISLE_RULES`.
//!
//! Ensures that no two overlapping `(pattern, domain_guard, arch_guard)` rules
//! share the same priority (order-dependent ambiguity in `select_rule`), and
//! that no broader rule has strictly higher priority than a narrower rule it
//! subsumes (unreachable shadowed rule).

use std::fmt;

use super::patterns::{ArchGuard, DomainGuard, IslePattern, IsleRule};

/// Static overlap or shadowing defect discovered in an ISLE rule table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlapViolation {
    CollidingPriority {
        rule_a: &'static str,
        rule_b: &'static str,
        priority: u8,
        pattern: IslePattern,
    },
    InvertedShadow {
        broader_rule: &'static str,
        broader_priority: u8,
        narrower_rule: &'static str,
        narrower_priority: u8,
        pattern: IslePattern,
    },
}

impl fmt::Display for OverlapViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CollidingPriority {
                rule_a,
                rule_b,
                priority,
                pattern,
            } => write!(
                f,
                "colliding priority {priority} on overlapping rules `{rule_a}` and `{rule_b}` for pattern {pattern:?}"
            ),
            Self::InvertedShadow {
                broader_rule,
                broader_priority,
                narrower_rule,
                narrower_priority,
                pattern,
            } => write!(
                f,
                "broader rule `{broader_rule}` (priority {broader_priority}) shadows narrower rule `{narrower_rule}` (priority {narrower_priority}) for pattern {pattern:?}"
            ),
        }
    }
}

impl std::error::Error for OverlapViolation {}

const fn arch_mask(guard: ArchGuard) -> u8 {
    match guard {
        ArchGuard::Any => 0b1111,
        ArchGuard::Avx2Plus => 0b0011,
        ArchGuard::Avx512 => 0b0010,
    }
}

const fn domain_bounds(guard: DomainGuard) -> (i128, i128, bool) {
    match guard {
        DomainGuard::Any => (i128::MIN, i128::MAX, false),
        DomainGuard::Discharged => (i128::MIN, i128::MAX, true),
        DomainGuard::NonNeg => (0, i128::MAX, false),
        DomainGuard::FitsU8 => (0, 255, false),
        DomainGuard::FitsI8 => (-128, 127, false),
        DomainGuard::FitsI16 => (i16::MIN as i128, i16::MAX as i128, false),
        DomainGuard::FitsI32 => (i32::MIN as i128, i32::MAX as i128, false),
    }
}

fn domains_overlap(a: DomainGuard, b: DomainGuard) -> bool {
    let (lo_a, hi_a, _) = domain_bounds(a);
    let (lo_b, hi_b, _) = domain_bounds(b);
    lo_a.max(lo_b) <= hi_a.min(hi_b)
}

fn domain_subsumes(broad: DomainGuard, narrow: DomainGuard) -> bool {
    let (lo_b, hi_b, req_dis_b) = domain_bounds(broad);
    let (lo_n, hi_n, req_dis_n) = domain_bounds(narrow);
    (!req_dis_b || req_dis_n) && lo_b <= lo_n && hi_n <= hi_b
}

/// Collects all static overlap and shadowing violations in `rules`.
#[must_use]
pub fn check_isle_rules_all(rules: &[IsleRule]) -> Vec<OverlapViolation> {
    let mut violations = Vec::new();
    for i in 0..rules.len() {
        for j in (i + 1)..rules.len() {
            let a = &rules[i];
            let b = &rules[j];
            let (ma, mb) = (arch_mask(a.arch_guard), arch_mask(b.arch_guard));
            if a.pattern != b.pattern
                || (ma & mb) == 0
                || !domains_overlap(a.domain_guard, b.domain_guard)
            {
                continue;
            }
            let a_sub_b = (mb & !ma) == 0 && domain_subsumes(a.domain_guard, b.domain_guard);
            let b_sub_a = (ma & !mb) == 0 && domain_subsumes(b.domain_guard, a.domain_guard);
            if a.priority == b.priority {
                violations.push(OverlapViolation::CollidingPriority {
                    rule_a: a.name,
                    rule_b: b.name,
                    priority: a.priority,
                    pattern: a.pattern,
                });
            } else if a_sub_b && a.priority > b.priority {
                violations.push(OverlapViolation::InvertedShadow {
                    broader_rule: a.name,
                    broader_priority: a.priority,
                    narrower_rule: b.name,
                    narrower_priority: b.priority,
                    pattern: a.pattern,
                });
            } else if b_sub_a && b.priority > a.priority {
                violations.push(OverlapViolation::InvertedShadow {
                    broader_rule: b.name,
                    broader_priority: b.priority,
                    narrower_rule: a.name,
                    narrower_priority: a.priority,
                    pattern: a.pattern,
                });
            }
        }
    }
    violations
}

/// Statically verifies that `rules` has no colliding priorities on overlapping
/// shapes and no inverted-specificity priority shadowing.
pub fn check_isle_rules(rules: &[IsleRule]) -> Result<(), OverlapViolation> {
    match check_isle_rules_all(rules).into_iter().next() {
        Some(v) => Err(v),
        None => Ok(()),
    }
}
