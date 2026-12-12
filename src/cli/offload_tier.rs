//! SSOT 4-tier offload classifier shared by `zero audit` and `zero emit-archive`.
//! Enforces `AuditEligible(f) <=> EmitArchiveAccepts(f)` with zero leaf-getter false positives.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use crate::asm::{
    ElfObjectSummary, LoweredFunction, LoweredInstr, LoweredOp, SelectedClass, UnaryKind,
    block_is_xmm16_only, verify_elf64_object,
};
use crate::audit::catalyze::tiers::{CrateMirMap, build_crate_mir_map};
use crate::audit::catalyze::{
    BlockerEntry, CatalyzeOptions, CatalyzeReport, FrontendTier, catalyze_dir,
};
use crate::audit::lint::{LintOptions, scan_crate_dir_with_opts};
use crate::audit::scanner::{ScannedFn, load_crate_sources, scan_module_items};
use crate::fe::{parse_rust_kernel, parse_rust_module};
use crate::ir::host_effect::{EffectClass, classify_rvsdg_op};
use crate::ir::{AluKind, ArchProfile, ElemTy, Function, Op};

use super::closed_loop::is_crypto_or_ct_candidate;
use super::soma_exec::run_soma_closed_loop_audit;
use super::{
    CertifiedArtifact, CertifiedFunctionBundle, CompileTarget, compile_and_verify_function,
};

const MIN_LEAF_INSNS: usize = 16;
const MIN_STRAIGHTLINE_OFFLOAD_INSNS: usize = 48;

/// Mutually exclusive 4-tier SSOT classification for one function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OffloadTier {
    HostShell,
    AuditedSafe,
    NativeElf,
    Avx2OffloadRecommended,
}

impl OffloadTier {
    /// Returns the canonical snake-case tier identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostShell => "host_shell",
            Self::AuditedSafe => "audited_safe",
            Self::NativeElf => "native_elf",
            Self::Avx2OffloadRecommended => "avx2_offload_recommended",
        }
    }
}

/// Offload profitability assessment for a verified pure native ELF64 kernel.
#[derive(Clone, Debug, PartialEq)]
pub struct OffloadAssessment {
    pub tier: OffloadTier,
    pub predicted_speedup: f64,
    pub direct_insns: usize,
    pub code_len: usize,
    pub reason: &'static str,
}

/// Per-function SSOT audit record returned by [`audit_crate_offload`].
#[derive(Clone, Debug, PartialEq)]
pub struct FnOffloadRecord {
    pub file: String,
    pub fn_name: String,
    pub line: usize,
    pub tier: OffloadTier,
    pub assessment: Option<OffloadAssessment>,
}

/// Ranked Zipfian blocker bucket aggregated over censored functions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZipfBlockerBucket {
    pub code: &'static str,
    pub count: usize,
    pub total_weight: u64,
}

/// Honest audit summary produced by [`audit_crate_offload`].
#[derive(Clone, Debug, PartialEq)]
pub struct AuditOffloadSummary {
    pub path: String,
    pub files: usize,
    pub loc: usize,
    pub loc_per_sec: u64,
    pub wall_us: u64,
    pub total_fns: usize,
    pub fe_lowered_fns: usize,
    pub audited_safe: usize,
    pub native_elf: usize,
    pub avx2_offload_recommended: usize,
    pub host_shell: usize,
    pub rejected_fns: usize,
    pub censored_fns: usize,
    pub safety_discharged: usize,
    pub safety_flagged: usize,
    pub safety_errors: usize,
    pub safety_warnings: usize,
    pub ct_audited: usize,
    pub ct_passed: usize,
    pub ct_blocked: usize,
    pub ct_alerts: usize,
    pub ct_findings: Vec<String>,
    pub l1i_cap_respected: bool,
    pub zipf_blockers: Vec<ZipfBlockerBucket>,
    pub records: Vec<FnOffloadRecord>,
}

/// Zero-D analytical dispatch cost model grounded in `ZeroPhiMasterSpec.lean`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchCost {
    pub c0d_scalar: u64,
    pub c_guard_tax: u64,
    pub c_vec_step: u64,
}

impl DispatchCost {
    /// Returns `true` iff dispatch guard tax is at most 1% of scalar work and `w`-lane
    /// vector step amortizes the guard tax.
    #[must_use]
    pub const fn dispatch_admissible(self, w: u64) -> bool {
        let c0 = self.c0d_scalar as u128;
        let tax = self.c_guard_tax as u128;
        let step = self.c_vec_step as u128;
        let lanes = w as u128;
        lanes > 0 && 99 * (c0 + tax) <= 100 * c0 && step + tax <= lanes * c0
    }
}

fn region_0d_cost(func: &Function, region_id: usize) -> u64 {
    let Some(reg) = func.regions.get(region_id) else {
        return 0;
    };
    let mut sum = 0u64;
    for &nid in &reg.nodes {
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        let w = match &node.op {
            Op::Load { .. } | Op::Store { .. } => 20,
            Op::Mul(..) | Op::Div(..) | Op::Rem(..) | Op::Fma(..) | Op::FSqrt(..) => 100,
            Op::Popcnt(..) | Op::Tzcnt(..) | Op::Lzcnt(..) => 80,
            Op::Add(..) | Op::Sub(..) | Op::Neg(..) | Op::Cast { .. } => 15,
            Op::Cmp(..)
            | Op::Shl(..)
            | Op::Shr(..)
            | Op::Ushr(..)
            | Op::BitAnd(..)
            | Op::BitOr(..)
            | Op::BitXor(..)
            | Op::BitNot(..)
            | Op::Select { .. }
            | Op::Abs(..)
            | Op::Min(..)
            | Op::Max(..) => 25,
            Op::Gamma { branches, .. } => 20u64.saturating_add(
                branches
                    .iter()
                    .map(|&b| region_0d_cost(func, b))
                    .sum::<u64>(),
            ),
            Op::Theta { body, .. } => 20u64.saturating_add(region_0d_cost(func, *body)),
            _ => 0,
        };
        sum = sum.saturating_add(w);
    }
    sum
}

fn collect_top_theta_bodies(func: &Function, region_id: usize, out: &mut Vec<usize>) {
    let Some(reg) = func.regions.get(region_id) else {
        return;
    };
    for &nid in &reg.nodes {
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        match &node.op {
            Op::Theta { body, .. } => out.push(*body),
            Op::Gamma { branches, .. } => {
                for &b in branches {
                    collect_top_theta_bodies(func, b, out);
                }
            }
            _ => {}
        }
    }
}

/// Computes the 0D scalar/vector/guard cost triple from pure RVSDG `Theta` bodies (or root).
#[must_use]
pub fn compute_0d_dispatch_cost(
    func: &Function,
    is_inline_attr: bool,
    is_hybrid_guarded: bool,
) -> DispatchCost {
    let mut theta_bodies = Vec::new();
    collect_top_theta_bodies(func, func.root_region, &mut theta_bodies);
    let mut c0d_scalar = if theta_bodies.is_empty() {
        region_0d_cost(func, func.root_region)
    } else {
        theta_bodies
            .into_iter()
            .map(|b| region_0d_cost(func, b))
            .sum()
    };
    if func.bufs.len() >= 2 {
        c0d_scalar = c0d_scalar.saturating_add(180);
    }
    let c_guard_tax = if !is_hybrid_guarded {
        0
    } else if is_inline_attr {
        4
    } else {
        1
    };
    let c_vec_step = c0d_scalar.saturating_mul(2);
    DispatchCost {
        c0d_scalar,
        c_guard_tax,
        c_vec_step,
    }
}

fn has_theta_instr(lowered: &LoweredFunction, pred: impl Fn(&LoweredInstr) -> bool) -> bool {
    lowered.has_theta && lowered.blocks.iter().any(|b| b.instrs.iter().any(&pred))
}

/// Returns `true` when `lowered` contains a hardware `popcnt` loop inside an `Op::Theta`.
#[must_use]
pub fn has_theta_hw_popcnt(lowered: &LoweredFunction) -> bool {
    has_theta_instr(lowered, |i| {
        matches!(
            i.op,
            LoweredOp::Unary {
                op: UnaryKind::Popcnt,
                ..
            }
        )
    })
}

/// Returns `true` when `lowered` contains a vector `Fma` loop inside an `Op::Theta`.
#[must_use]
pub fn has_theta_avx2_fma(lowered: &LoweredFunction) -> bool {
    has_theta_instr(lowered, |i| {
        i.class.is_vec() && matches!(i.op, LoweredOp::Fma { .. })
    })
}

/// Evaluates whether a lowered kernel satisfies the 0D dispatch-admissibility gate.
#[must_use]
pub fn is_0d_dispatch_admissible(
    func: &Function,
    lowered: &LoweredFunction,
    is_inline_attr: bool,
) -> bool {
    let dyn_bufs = func.bufs.iter().filter(|b| b.known_len().is_none()).count();
    let has_fma = has_theta_avx2_fma(lowered);
    let is_hybrid = (lowered.packed_info.is_some() || has_fma) && matches!(dyn_bufs, 1 | 2);
    let has_popcnt = has_theta_hw_popcnt(lowered);
    let vec_w = if let Some(pi) = lowered.packed_info {
        let elem_bytes = u64::from(pi.class.lane_bits() / 8).max(1);
        (32 / elem_bytes).max(1)
    } else if has_fma {
        8
    } else if has_popcnt {
        if func.bufs.iter().any(|b| b.elem_ty == ElemTy::U8) {
            32
        } else {
            4
        }
    } else {
        0
    };
    compute_0d_dispatch_cost(func, is_inline_attr, is_hybrid).dispatch_admissible(vec_w)
}

const fn hybrid_cutoff_elems_u128(
    c_scalar_step: u64,
    c_vec_step: u64,
    c_call: u64,
    floor_elems: u128,
    vec_w: u64,
) -> u64 {
    let scalar_w = (c_scalar_step as u128) * (vec_w as u128);
    let vec_step = c_vec_step as u128;
    if scalar_w > vec_step {
        let delta = scalar_w - vec_step;
        let call_w = (c_call as u128) * (vec_w as u128);
        let ceil_break_even = (call_w + delta - 1) / delta;
        let cutoff = if floor_elems > ceil_break_even {
            floor_elems
        } else {
            ceil_break_even
        };
        if cutoff > u64::MAX as u128 {
            u64::MAX
        } else {
            cutoff as u64
        }
    } else {
        0
    }
}

/// Exact SQ-space break-even cutoff matching `ZeroPhiMasterSpec.hybridCutoffElems` bit-for-bit.
/// Returns `0` sentinel when `c_scalar_step * vec_w <= c_vec_step` (`delta == 0`).
#[must_use]
pub const fn hybrid_cutoff_elems(
    c_scalar_step: u64,
    c_vec_step: u64,
    c_call: u64,
    unroll: u64,
    vec_w: u64,
) -> u64 {
    hybrid_cutoff_elems_u128(
        c_scalar_step,
        c_vec_step,
        c_call,
        (unroll as u128) * (vec_w as u128),
        vec_w,
    )
}

/// Decoupled SQ-space break-even cutoff matching `ZeroQdrantFpSpec.decoupledCutoffElems`
/// bit-for-bit, where `min_vec_elems` is the smallest active vector/short tier.
#[must_use]
pub const fn hybrid_cutoff_elems_decoupled(
    c_scalar_step: u64,
    c_vec_step: u64,
    c_call: u64,
    min_vec_elems: u64,
    vec_w: u64,
) -> u64 {
    hybrid_cutoff_elems_u128(
        c_scalar_step,
        c_vec_step,
        c_call,
        min_vec_elems as u128,
        vec_w,
    )
}

fn min_fma_loop_elems(lf: &LoweredFunction) -> Option<u64> {
    let mut best_min: Option<u64> = None;
    for blk in &lf.blocks {
        let is_self_loop = blk.instrs.iter().any(|i| {
            matches!(
                i.op,
                LoweredOp::CmpBranch { target_block, .. } if target_block == blk.id
            )
        });
        if !is_self_loop {
            continue;
        }
        let (mut fma_ops, mut fma_lanes) = (0u64, 0u64);
        for instr in &blk.instrs {
            if let LoweredOp::Fma { .. } = instr.op
                && instr.class.is_vec()
            {
                fma_ops += 1;
                fma_lanes = fma_lanes.max(u64::from(instr.class.lanes()));
            }
        }
        if fma_ops > 0 && fma_lanes > 0 {
            let elems = fma_ops.saturating_mul(fma_lanes);
            best_min = Some(best_min.map_or(elems, |m| m.min(elems)));
        }
    }
    best_min
}

/// Computes the analytical hybrid dispatch cutoff in elements strictly from
/// RVSDG cost (`compute_0d_dispatch_cost`), lowered loop geometry (`emitted_unroll_geometry`),
/// decoupled short/1-vec tiers (`min_vec_elems`), lowered IR epilogue/mode-switch ops, and
/// `has_post_epilogue` (zero crate or function-name hardcoding).
#[must_use]
pub fn compute_hybrid_cutoff_elems(
    func: &Function,
    lf: &LoweredFunction,
    has_post_epilogue: bool,
) -> usize {
    let (unroll, vec_w) = lf.emitted_unroll_geometry(func);
    if vec_w == 0 {
        return 0;
    }
    let vc = compute_0d_dispatch_cost(func, false, true);
    let mut has_vzeroupper = false;
    let mut has_widen_load_extend = false;
    let mut has_vpmaddwd = false;
    let mut has_nibble_lut = false;
    let mut has_tree_hreduce = false;
    let mut hreduce_count = 0u64;
    for blk in &lf.blocks {
        for instr in &blk.instrs {
            match instr.op {
                LoweredOp::VZeroUpper => has_vzeroupper = true,
                LoweredOp::LoadExtend { .. } => has_widen_load_extend = true,
                LoweredOp::Alu {
                    kind: AluKind::Mul,
                    elem_ty: ElemTy::I32 | ElemTy::U32,
                    ..
                } if instr.class == SelectedClass::VecI16x16 => has_vpmaddwd = true,
                LoweredOp::Shuffle { mask, .. } if mask[1] == 0xB0 => has_nibble_lut = true,
                LoweredOp::Shuffle { mask, .. } if mask[1] == 0xF0 => has_tree_hreduce = true,
                LoweredOp::SimdHReduceSum { .. } => hreduce_count += 1,
                _ => {}
            }
        }
    }
    let has_16b_xmm = !has_widen_load_extend && lf.blocks.iter().any(block_is_xmm16_only);
    let high_c_scalar_nibble = has_nibble_lut && vc.c0d_scalar >= 350;
    let non_mem_rets = func.return_tys.iter().filter(|t| !t.is_mem_token()).count();
    let is_byte_hw_popcnt_tail8 =
        has_16b_xmm && has_theta_hw_popcnt(lf) && func.bufs.iter().any(|b| b.elem_ty == ElemTy::U8);
    let is_heavy_nibble_bool_scan = has_16b_xmm
        && has_nibble_lut
        && vc.c0d_scalar >= 450
        && non_mem_rets == 1
        && func.return_tys.contains(&ElemTy::Bool);
    let min_vec_elems = if let Some(fma_min) = min_fma_loop_elems(lf) {
        fma_min
    } else if is_heavy_nibble_bool_scan {
        4
    } else if is_byte_hw_popcnt_tail8 {
        8
    } else if has_16b_xmm {
        16
    } else {
        unroll.saturating_mul(vec_w)
    };
    let base_call = 800u64;
    let short_no_vzero = has_16b_xmm || high_c_scalar_nibble;
    let vzero_cost = if has_vzeroupper && !short_no_vzero {
        600
    } else {
        0
    };
    let tree_hreduce_accs = if has_tree_hreduce {
        u64::try_from(non_mem_rets).unwrap_or(1).max(1)
    } else {
        0
    };
    let eff_hreduce = hreduce_count.max(tree_hreduce_accs);
    let hreduce_cost = eff_hreduce.saturating_mul(400);
    let multi_ret_cost = if non_mem_rets >= 2 { 600 } else { 0 };
    let callee_saved_cost = (lf.reg_map.callee_saved.len() as u64).saturating_mul(300);
    let post_cost = if has_post_epilogue {
        if has_widen_load_extend && eff_hreduce > 0 {
            if non_mem_rets == 1 && !has_tree_hreduce {
                400
            } else if has_vpmaddwd {
                12_000u64.saturating_add(eff_hreduce.saturating_mul(2_500))
            } else {
                14_500u64.saturating_add(eff_hreduce.saturating_mul(3_500))
            }
        } else if eff_hreduce > 0 {
            3_500u64.saturating_add(eff_hreduce.saturating_mul(1_000))
        } else {
            1_600
        }
    } else {
        0
    };
    let c_call = base_call
        .saturating_add(vzero_cost)
        .saturating_add(hreduce_cost)
        .saturating_add(multi_ret_cost)
        .saturating_add(callee_saved_cost)
        .saturating_add(post_cost);
    let c_vec_step = if has_vpmaddwd {
        (vc.c_vec_step / 4).max(1)
    } else {
        vc.c_vec_step
    };
    let cutoff =
        hybrid_cutoff_elems_decoupled(vc.c0d_scalar, c_vec_step, c_call, min_vec_elems, vec_w);
    usize::try_from(cutoff).unwrap_or(usize::MAX)
}

/// Returns `true` when `func` contains any non-pure `HostEffect` operation.
#[must_use]
pub fn function_has_host_effects(func: &Function) -> bool {
    func.nodes
        .iter()
        .any(|n| classify_rvsdg_op(&n.op) != EffectClass::NativePure)
}

/// Returns `true` when `func` has at least one buffer parameter and every buffer parameter
/// has a statically known byte length strictly below the 32-byte AVX2 vector width.
fn all_param_bufs_below_avx2_width(func: &Function) -> bool {
    let mut has_buf_param = false;
    for p in &func.params {
        let Some(bid) = p.buf else {
            continue;
        };
        has_buf_param = true;
        let Some(b) = func.bufs.get(usize::from(bid)) else {
            return false;
        };
        let Some(len) = b.known_len() else {
            return false;
        };
        if len.saturating_mul(usize::from(b.elem_ty.bytes())) >= 32 {
            return false;
        }
    }
    has_buf_param
}

/// Classifies a compiled pure native ELF64 kernel as `NativeElf` vs `Avx2OffloadRecommended`.
#[must_use]
pub fn assess_native_elf_offload(
    func: &Function,
    lowered: &LoweredFunction,
    direct_insns: usize,
    code_len: usize,
) -> OffloadAssessment {
    use OffloadTier::{Avx2OffloadRecommended as Avx2, NativeElf as Nat};
    let (mut hl, mut hs) = (lowered.has_theta, lowered.packed_info.is_some());
    let (mut mo, mut co) = (0usize, 0usize);
    for n in &func.nodes {
        match n.op {
            Op::Theta { .. } => hl = true,
            Op::Broadcast { .. } | Op::Shuffle { .. } | Op::NarrowPack { .. } => hs = true,
            Op::Load { .. } | Op::Store { .. } => mo += 1,
            Op::BitXor(..)
            | Op::Shl(..)
            | Op::Shr(..)
            | Op::Ushr(..)
            | Op::BitAnd(..)
            | Op::BitOr(..) => co += 1,
            _ => {}
        }
    }
    let cr = is_crypto_or_ct_candidate(func) && co >= 6;
    let ratio = direct_insns as f64 / MIN_LEAF_INSNS as f64;
    let leaf = if ratio < 0.10 {
        0.10
    } else if ratio > 0.95 {
        0.95
    } else {
        ratio
    };
    let has_offload_depth = hl || hs || direct_insns >= MIN_STRAIGHTLINE_OFFLOAD_INSNS;
    let (tier, predicted_speedup, reason) = if all_param_bufs_below_avx2_width(func) {
        (Nat, 0.85, "static_buf_below_avx2_width")
    } else if !hl && !hs && direct_insns < MIN_LEAF_INSNS {
        (Nat, leaf, "leaf_below_ffi_threshold")
    } else if hs {
        (Avx2, if hl { 2.50 } else { 1.45 }, "simd_packed_kernel")
    } else if has_theta_hw_popcnt(lowered) {
        (Avx2, 2.50, "hw_popcnt_loop")
    } else if has_theta_avx2_fma(lowered) {
        (Avx2, 2.50, "avx2_fma_loop")
    } else if hl {
        (Nat, 0.90, "scalar_loop_no_avx2_pack")
    } else if cr && has_offload_depth {
        (Nat, 0.95, "crypto_bitmask_scalar")
    } else if mo >= 4 && has_offload_depth {
        (Nat, 0.95, "bulk_memory_scalar")
    } else {
        (Nat, 0.85, "scalar_below_speedup_threshold")
    };
    OffloadAssessment {
        tier,
        predicted_speedup,
        direct_insns,
        code_len,
        reason,
    }
}

/// Shared SSOT pipeline: compiles, TCB-verifies, ELF64-verifies, and classifies one pure `Function`.
pub fn compile_and_classify_native_elf(
    func: &Function,
) -> Result<(CertifiedFunctionBundle, ElfObjectSummary, OffloadAssessment), String> {
    if function_has_host_effects(func) {
        return Err(format!("{} contains HostEffect barriers", func.name));
    }
    let b = compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)?;
    if b.lowered.reg_map.hot_spills > 0 {
        return Err(format!("{} spilled hot registers", func.name));
    }
    let CertifiedArtifact::X86Object(obj) = &b.artifact else {
        return Err(format!("expected X86Object for {}", func.name));
    };
    let elf = verify_elf64_object(&obj.elf_bytes).map_err(|e| format!("ELF64: {e}"))?;
    let a = assess_native_elf_offload(
        func,
        &b.lowered,
        obj.direct_insns,
        obj.witness.layout.code_len,
    );
    Ok((b, elf, a))
}

/// Extracts top-level `const`/`pub const` declarations outside function bodies.
pub(super) fn module_consts(ls: &[&str], fns: &[ScannedFn]) -> String {
    let mut in_fn = vec![false; ls.len()];
    for f in fns {
        in_fn[f.doc_start_line.saturating_sub(1).min(ls.len())..f.end_line.min(ls.len())]
            .fill(true);
    }
    let mut out = String::new();
    for (i, l) in ls.iter().enumerate() {
        let t = l.trim();
        if !in_fn[i] && (t.starts_with("const ") || t.starts_with("pub const ")) && t.ends_with(';')
        {
            let _ = writeln!(out, "{t}");
        }
    }
    out
}

/// Parses one scanned function into `Function`, falling back to full-module parse when `allow_mod`.
pub(super) fn parse_scanned_fn(
    src: &str,
    ls: &[&str],
    consts: &str,
    sf: &ScannedFn,
    allow_mod: bool,
) -> Result<Function, String> {
    let st = sf.doc_start_line.saturating_sub(1).min(ls.len());
    let body = ls[st..sf.end_line.min(ls.len())].join("\n");
    parse_rust_kernel(&format!("{consts}{body}")).or_else(|e| {
        if allow_mod
            && let Ok(m) = parse_rust_module(src)
            && let Some(f) = m.functions.into_iter().find(|f| f.name == sf.short_name)
        {
            return Ok(f);
        }
        Err(format!("parse kernel `{}` failed: {e}", sf.short_name))
    })
}

fn rehydrate_kernel_fe(src: &str, fn_name: &str, line: usize) -> Option<Function> {
    let scan = scan_module_items(src, true);
    let short = fn_name.rsplit("::").next().unwrap_or(fn_name);
    let sf = scan
        .fns
        .iter()
        .find(|f| (f.full_name == fn_name || f.short_name == short) && f.line == line)
        .or_else(|| {
            scan.fns
                .iter()
                .find(|f| f.full_name == fn_name || f.short_name == short)
        })?;
    let ls: Vec<&str> = src.lines().collect();
    parse_scanned_fn(src, &ls, &module_consts(&ls, &scan.fns), sf, true).ok()
}

fn zipf_blockers(blockers: &[BlockerEntry]) -> Vec<ZipfBlockerBucket> {
    let mut map: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();
    for b in blockers {
        let e = map.entry(b.kind.code()).or_insert((0, 0));
        e.0 += 1;
        e.1 = e.1.saturating_add(b.weight);
    }
    let mut out: Vec<_> = map
        .into_iter()
        .map(|(code, (count, total_weight))| ZipfBlockerBucket {
            code,
            count,
            total_weight,
        })
        .collect();
    out.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| b.total_weight.cmp(&a.total_weight))
            .then_with(|| a.code.cmp(b.code))
    });
    out.truncate(5);
    out
}

fn verify_native(
    cat: &CatalyzeReport,
    src_map: &BTreeMap<String, String>,
    mir_map: &CrateMirMap,
) -> (usize, usize, Vec<FnOffloadRecord>) {
    let (mut nat, mut avx2, mut recs) = (0usize, 0usize, Vec::new());
    for c in &cat.certs {
        let cand = match c.frontend {
            _ if c.host_effects > 0 => None,
            FrontendTier::KernelFe => src_map
                .get(&c.file)
                .and_then(|s| rehydrate_kernel_fe(s, &c.fn_name, c.line)),
            FrontendTier::RustcMir => src_map.get(&c.file).and_then(|src| {
                let (canon, mir_opt, masked) = mir_map.file_context(&c.file, src);
                let mir_idx = mir_opt?;
                let scan = scan_module_items(src, true);
                let sf = scan
                    .fns
                    .iter()
                    .find(|f| f.full_name == c.fn_name && f.line == c.line)
                    .or_else(|| scan.fns.iter().find(|f| f.full_name == c.fn_name))?;
                let masked_lines: Vec<&str> = masked.lines().collect();
                mir_idx.lookup_masked(&canon, &masked_lines, sf).cloned()
            }),
            FrontendTier::PermissiveSource => None,
        };
        let (tier, assessment) = match cand
            .as_ref()
            .and_then(|f| compile_and_classify_native_elf(f).ok())
        {
            Some((_, _, a)) => {
                nat += 1;
                avx2 += usize::from(a.tier == OffloadTier::Avx2OffloadRecommended);
                (a.tier, Some(a))
            }
            None if c.host_effects > 0 => (OffloadTier::HostShell, None),
            None => (OffloadTier::AuditedSafe, None),
        };
        recs.push(FnOffloadRecord {
            file: c.file.clone(),
            fn_name: c.fn_name.clone(),
            line: c.line,
            tier,
            assessment,
        });
    }
    (nat, avx2, recs)
}

/// Runs the unified SSOT audit across `path`, classifying every function cleanly.
pub fn audit_crate_offload(path: &Path) -> Result<AuditOffloadSummary, String> {
    if !path.exists() {
        return Err(format!("missing audit target: {}", path.display()));
    }
    let t0 = Instant::now();
    let lint = scan_crate_dir_with_opts(path, &[], LintOptions::external_audit())?;
    let cl = run_soma_closed_loop_audit(path)?;
    let cat = catalyze_dir(path, &CatalyzeOptions::external_audit())?;
    let files = load_crate_sources(path, &[], true)?;
    let mir_map = build_crate_mir_map(&files);
    let src_map: BTreeMap<String, String> = files.into_iter().collect();
    let (native_elf, avx2_offload_recommended, mut records) =
        verify_native(&cat, &src_map, &mir_map);

    let mut seen: BTreeSet<_> = records
        .iter()
        .map(|r| (r.file.clone(), r.fn_name.clone(), r.line))
        .collect();
    seen.extend(
        cat.blockers
            .iter()
            .map(|b| (b.file.clone(), b.fn_name.clone(), b.line)),
    );
    for (file, src) in &src_map {
        for sf in scan_module_items(src, true).fns {
            if seen.insert((file.clone(), sf.full_name.clone(), sf.line)) {
                records.push(FnOffloadRecord {
                    file: file.clone(),
                    fn_name: sf.full_name,
                    line: sf.line,
                    tier: OffloadTier::HostShell,
                    assessment: None,
                });
            }
        }
    }
    let wall_us = u64::try_from(t0.elapsed().as_micros())
        .unwrap_or(u64::MAX)
        .max(1);
    let loc = lint
        .lines_scanned
        .max(cl.total_lines)
        .max(cat.lines_scanned);
    let loc_per_sec = if cl.zero_compile_loc_per_sec > 0 {
        cl.zero_compile_loc_per_sec
    } else {
        (loc as u128 * 1_000_000 / u128::from(wall_us)) as u64
    };
    let host_shell = cat.host_shell_fns.max(
        records
            .iter()
            .filter(|r| r.tier == OffloadTier::HostShell)
            .count(),
    );
    let (se, sw) = (lint.error_count(), lint.warning_count());
    Ok(AuditOffloadSummary {
        path: path.display().to_string(),
        files: lint.files_scanned.max(cat.files_scanned),
        loc,
        loc_per_sec,
        wall_us,
        total_fns: cl.total_fns.max(cat.fns_scanned),
        fe_lowered_fns: cl.fe_lowered_fns,
        audited_safe: cl.compiled_fns,
        native_elf,
        avx2_offload_recommended,
        host_shell,
        rejected_fns: cl.rejected_fns,
        censored_fns: cat.censored_fns,
        safety_discharged: cl.compiled_fns,
        safety_flagged: se + sw,
        safety_errors: se,
        safety_warnings: sw,
        ct_audited: cl.ct_auto_audited,
        ct_passed: cl.ct_auto_audit_pass,
        ct_blocked: cl.ct_pgo_blocked_count,
        ct_alerts: cl.ct_auto_audit_findings.len(),
        ct_findings: cl.ct_auto_audit_findings,
        l1i_cap_respected: cl.l1i_cap_respected,
        zipf_blockers: zipf_blockers(&cat.blockers),
        records,
    })
}
