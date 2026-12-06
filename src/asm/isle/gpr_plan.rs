//! Narrow-waist caller-saved-first GPR planner for `zero-asm`.
//!
//! Queries [`ArchProfile::is_callee_saved`] and [`ArchProfile::budget`] so both
//! `x86_64` (caller-saved logical indices `0..=7`, callee-saved `8..=13`) and
//! `aarch64` (caller-saved `0..=18`, callee-saved `19..=27`) allocate all ABI,
//! loop, and scratch GPRs from caller-saved registers before touching any
//! callee-saved register.

use crate::ir::{ArchProfile, PhysReg};

/// Returns `true` when `profile` targets SysV `x86_64`.
#[must_use]
pub(in crate::asm::isle) const fn is_x86_profile(profile: ArchProfile) -> bool {
    matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512)
}

/// Returns `true` when logical GPR `idx` is reserved for `RBP` or `forbidden_mask`.
#[must_use]
const fn is_blocked_gpr(
    profile: ArchProfile,
    idx: usize,
    reserve_rbp: bool,
    forbidden_mask: u32,
) -> bool {
    let rbp_blocked = reserve_rbp && is_x86_profile(profile) && idx == 9;
    let mask_blocked = idx < 32 && (forbidden_mask & (1u32 << idx)) != 0;
    rbp_blocked || mask_blocked
}

/// Counts usable non-blocked GPRs in `0..max_gpr`.
#[must_use]
pub(in crate::asm::isle) const fn count_usable_gprs(
    profile: ArchProfile,
    max_gpr: usize,
    reserve_rbp: bool,
    forbidden_mask: u32,
) -> usize {
    let cap = if max_gpr < 32 { max_gpr } else { 32 };
    let mut count = 0usize;
    let mut g = 0usize;
    while g < cap {
        if !is_blocked_gpr(profile, g, reserve_rbp, forbidden_mask) {
            count += 1;
        }
        g += 1;
    }
    count
}

/// Allocates the next free GPR in caller-saved-first ascending order from `used_mask`.
pub(in crate::asm::isle) fn alloc_caller_first_from_mask(
    profile: ArchProfile,
    max_gpr: usize,
    reserve_rbp: bool,
    forbidden_mask: u32,
    used_mask: &mut u32,
    peak: &mut usize,
) -> Option<PhysReg> {
    let cap = max_gpr.min(32);
    for want_cs in [false, true] {
        for g in 0..cap {
            if is_blocked_gpr(profile, g, reserve_rbp, forbidden_mask)
                || (*used_mask & (1u32 << g)) != 0
            {
                continue;
            }
            let r = PhysReg::gpr(g as u8);
            if profile.is_callee_saved(r) == want_cs {
                *used_mask |= 1u32 << g;
                *peak = (*peak).max(g + 1);
                return Some(r);
            }
        }
    }
    None
}

/// Allocates the next free GPR in caller-saved-first ascending order from a boolean slice.
pub(in crate::asm::isle) fn alloc_caller_first_from_used(
    profile: ArchProfile,
    used: &mut [bool],
    reserve_rbp: bool,
) -> Option<PhysReg> {
    for want_cs in [false, true] {
        for (g, slot) in used.iter_mut().enumerate() {
            if *slot || is_blocked_gpr(profile, g, reserve_rbp, 0) {
                continue;
            }
            let r = PhysReg::gpr(g as u8);
            if profile.is_callee_saved(r) == want_cs {
                *slot = true;
                return Some(r);
            }
        }
    }
    None
}

/// Picks a `scratch_gpr` from caller-saved registers first (highest free index so low
/// caller-saved indices remain free for ABI/loop temps), falling back to callee-saved
/// only when all caller-saved registers are occupied.
#[must_use]
pub(in crate::asm::isle) fn pick_scratch_gpr(
    profile: ArchProfile,
    max_gpr: usize,
    reserve_rbp: bool,
    used_mask: u32,
    forbidden_mask: u32,
) -> Option<PhysReg> {
    let cap = max_gpr.min(32);
    let blocked = used_mask | forbidden_mask;
    for want_cs in [false, true] {
        for g in (0..cap).rev() {
            if is_blocked_gpr(profile, g, reserve_rbp, blocked) {
                continue;
            }
            let r = PhysReg::gpr(g as u8);
            if profile.is_callee_saved(r) == want_cs {
                return Some(r);
            }
        }
    }
    None
}

/// Builds the descending `free_gprs` stack for region allocation so `pop_caller_saved_gpr`
/// pops low caller-saved registers first before touching callee-saved registers.
#[must_use]
pub(in crate::asm::isle) fn build_free_gpr_stack(
    profile: ArchProfile,
    max_gpr: usize,
    reserve_rbp: bool,
    forbidden_mask: u32,
    enclosing_live_gprs: u64,
) -> Vec<u8> {
    let cap = max_gpr.min(32);
    let mut out = Vec::with_capacity(cap);
    for g in (0..cap).rev() {
        if is_blocked_gpr(profile, g, reserve_rbp, forbidden_mask) {
            continue;
        }
        if (enclosing_live_gprs & (1u64 << g)) == 0 {
            out.push(g as u8);
        }
    }
    out
}
