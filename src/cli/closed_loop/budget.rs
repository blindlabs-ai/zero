//! Tier-0 baseline immunity, per-crate `.text.hot` L1i budgeting,
//! cold bailout accounting, CT-isolated PGO hint selection, and throughput telemetry.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::asm::isle::{
    DEFAULT_LOOP_SELECTOR_ORDER, LoweredFunction, VerifiedCompiledPath,
    check_ct_taint_non_interference, collect_packed_simd_candidates, encode_and_verify_path,
    packed_base_reg_map, select_scalar_for_target_cpu,
};
use crate::asm::target::TargetCpu;
use crate::audit::catalyze::tiers::CrateMirMap;
use crate::audit::scanner::{ScannedFn, scan_module_items};
use crate::cli::scorecard::funnel::lower_fn_for_funnel;
use crate::ir::host_effect::{EffectClass, MIR_DROP, classify_host_effect_tag, fnv1a_u16};
use crate::ir::{
    ArchProfile, BufAccess, DEFAULT_ZIPF_TRIP_DIST, DangerSignal, DeterministicCounterProfile,
    ElemTy, Function, IrVariantId, LoopSelectorId, MODULE_MULTI_VERSION_L1I_CAP_BYTES, Op,
    RegionId, RvsdgModule, SccCallContext, SccGroup, ValueDomain, function_structural_hash,
    select_trip_dist_for_fn, validate_trip_dist,
};
use crate::opt::leaf_inline::{
    LeafInlineStats, MAX_CALLER_INLINED_NODES, inline_module_pure_leaves_scc_budgeted,
};
use crate::opt::{
    IrCandidate, batch_lift_0d_to_1d, generate_ir_frontier, synthesize_guarded_bailout,
};
use crate::tcb::verify_all;

pub(super) struct EvalCand {
    pub(super) path: VerifiedCompiledPath,
    pub(super) ro_buf_mask: u64,
    pub(super) mv_delta: usize,
    pub(super) cold_bailout_bytes: usize,
}

pub(super) struct EvalBundle {
    pub(super) cands: Vec<EvalCand>,
    pub(super) auto_audit: bool,
}

#[derive(Default)]
pub(super) struct Accum {
    pub(super) wins: BTreeMap<LoopSelectorId, usize>,
    pub(super) uniq: BTreeMap<LoopSelectorId, usize>,
    pub(super) ov: BTreeSet<LoopSelectorId>,
    pub(super) mv: usize,
    pub(super) cold_bailout: usize,
    pub(super) tier0_evictions: usize,
    pub(super) ct_pgo_blocked: usize,
    pub(super) ct_n: usize,
    pub(super) ct_ok: usize,
    pub(super) ct_bad: Vec<String>,
}

pub(super) fn run_ct_auto_audit(w: &EvalCand) -> bool {
    let lf = &w.path.lowered;
    let mut m = w.ro_buf_mask;
    if m == 0 && lf.buf_count == 0 {
        for i in 0..lf.scalar_param_regs.len().min(64) {
            m |= 1u64 << i;
        }
    }
    check_ct_taint_non_interference(lf, m)
}

impl Accum {
    pub(super) fn record_with_ct(
        &mut self,
        nm: &str,
        mv_delta: usize,
        cold_bailout_bytes: usize,
        winning_selector: Option<LoopSelectorId>,
        uq: bool,
        ov: Vec<LoopSelectorId>,
        ct_pass: Option<bool>,
    ) {
        self.mv = self.mv.saturating_add(mv_delta);
        self.cold_bailout = self.cold_bailout.saturating_add(cold_bailout_bytes);
        if let Some(sel) = winning_selector {
            *self.wins.entry(sel).or_insert(0) += 1;
            if uq {
                *self.uniq.entry(sel).or_insert(0) += 1;
            }
        }
        self.ov.extend(ov);
        if let Some(ok) = ct_pass {
            self.ct_n += 1;
            if ok {
                self.ct_ok += 1;
            } else {
                self.ct_bad.push(format!("ct_auto_audit_fail:{nm}"));
            }
        }
    }

    pub(super) fn ap(&self) -> Vec<LoopSelectorId> {
        if self.wins.values().sum::<usize>() == 0 {
            return Vec::new();
        }
        self.ov
            .iter()
            .copied()
            .filter(|s| self.wins.get(s).copied().unwrap_or(0) == 0)
            .collect()
    }
}

/// Deterministic pure-IR structural heuristic for advisory `AutoAuditCrypto`.
/// Reads zero bytes of `func.name` so identifier renaming `sigma` is invariant.
#[must_use]
pub fn is_crypto_or_ct_candidate(func: &Function) -> bool {
    let has_int_buf = func.bufs.iter().any(|b| {
        matches!(
            b.elem_ty,
            ElemTy::U8 | ElemTy::U16 | ElemTy::U32 | ElemTy::U64 | ElemTy::I32 | ElemTy::I64
        ) && matches!(b.access, BufAccess::ReadOnly | BufAccess::MutNoAlias)
    });
    let mut n_int_xor = 0usize;
    let mut n_shift = 0usize;
    let mut n_int_bitmask = 0usize;
    let mut has_select = false;
    let mut has_theta = false;
    let mut has_host_effect = false;
    for n in &func.nodes {
        match n.op {
            Op::BitXor(_, _) if n.ty != ElemTy::Bool => n_int_xor += 1,
            Op::Shl(_, _) | Op::Shr(_, _) | Op::Ushr(_, _) => n_shift += 1,
            Op::BitAnd(_, _) | Op::BitOr(_, _) if n.ty != ElemTy::Bool => n_int_bitmask += 1,
            Op::Select { .. } => has_select = true,
            Op::Theta { .. } => has_theta = true,
            Op::HostEffect { .. } => has_host_effect = true,
            _ => {}
        }
    }
    let clause1 =
        has_int_buf && n_int_xor >= 1 && (n_shift >= 1 || has_theta || n_int_bitmask >= 1);
    let clause2 = has_int_buf
        && !has_host_effect
        && ((n_shift >= 2 && n_int_bitmask >= 2)
            || (has_theta && n_int_bitmask >= 2)
            || (has_theta && n_int_bitmask >= 1 && (n_shift >= 1 || has_select)));
    let clause3 = func.bufs.is_empty()
        && !has_host_effect
        && (n_int_xor >= 1
            || (has_select && (n_int_bitmask >= 1 || n_shift >= 1))
            || (n_shift >= 2 && n_int_bitmask >= 2));
    clause1 || clause2 || clause3
}

/// Returns `(hot_bytes, cold_bytes)` for a candidate, plugging directly into
/// `X86HotColdLayout` `(hot_code_bytes, cold_code_bytes)` at integration.
#[must_use]
pub fn hot_bytes_for_candidate(
    variant: IrVariantId,
    encoded_bytes: usize,
    layout_hot_cold: Option<(usize, usize)>,
) -> (usize, usize) {
    if let Some((hot, cold)) = layout_hot_cold {
        return (hot, cold);
    }
    if variant == IrVariantId::GuardedBailout {
        (encoded_bytes, encoded_bytes)
    } else {
        (encoded_bytes, 0)
    }
}

fn physical_hot_cold(c: &EvalCand) -> (usize, usize) {
    hot_bytes_for_candidate(
        c.path.ir_variant,
        c.path.encoded_bytes,
        Some((c.path.hot_code_bytes, c.path.cold_code_bytes)),
    )
}

/// Assigns Tier-0 baseline immunity (`mv_delta == 0`) and separates physical cold
/// bailout bytes (`.text.cold`) from Tier-1 `.text.hot` multi-versioning deltas.
pub(super) fn assign_tier0_and_hot_mv_deltas(cands: &mut [EvalCand]) {
    let dir_b = cands
        .iter()
        .filter(|c| c.path.ir_variant == IrVariantId::Direct)
        .map(|c| physical_hot_cold(c).0)
        .min();
    let cheapest_b = cands
        .iter()
        .map(physical_hot_cold)
        .map(|(h, _)| h)
        .min()
        .unwrap_or(0);
    let base = dir_b.unwrap_or(cheapest_b);

    for c in cands {
        let (hot_b, cold_b) = physical_hot_cold(c);
        c.cold_bailout_bytes = cold_b;
        let is_tier0 = if dir_b.is_some() {
            c.path.ir_variant == IrVariantId::Direct
        } else {
            hot_b <= base
        };
        c.mv_delta = if is_tier0 {
            0
        } else {
            hot_b.saturating_sub(base)
        };
    }
}

/// Enforces the hard CT Non-Interference Lock (`secret_param_mask != 0 || AutoAuditCrypto`)
/// and fail-closed hint validation when building a per-function `SccCallContext`.
///
/// Returns `(fn_ctx, pgo_blocked_by_ct)`.
pub(super) fn select_fn_trip_context(
    func: &Function,
    base_ctx: &SccCallContext,
    prof: Option<&DeterministicCounterProfile>,
) -> (SccCallContext, bool) {
    let is_auto_ct = base_ctx.secret_param_mask == 0 && is_crypto_or_ct_candidate(func);
    let (trip_dist, pgo_applied) = match prof {
        Some(p) => select_trip_dist_for_fn(Some(p), base_ctx.secret_param_mask, is_auto_ct),
        None => {
            if base_ctx.secret_param_mask != 0
                || is_auto_ct
                || validate_trip_dist(&base_ctx.trip_dist).is_err()
            {
                (DEFAULT_ZIPF_TRIP_DIST, false)
            } else {
                (base_ctx.trip_dist, false)
            }
        }
    };
    let ct_blocked =
        prof.is_some() && !pgo_applied && (base_ctx.secret_param_mask != 0 || is_auto_ct);
    (
        SccCallContext {
            trip_dist,
            ..base_ctx.clone()
        },
        ct_blocked,
    )
}

/// Computes the immutable SHA-256 hex digest for the active counter profile
/// (falling back to static `DEFAULT_ZIPF_TRIP_DIST` when absent or invalid).
pub(super) fn active_profile_sha256_hex(prof: Option<&DeterministicCounterProfile>) -> String {
    prof.filter(|p| p.validate().is_ok()).map_or_else(
        || DeterministicCounterProfile::default_zipf().sha256_hex(),
        DeterministicCounterProfile::sha256_hex,
    )
}

/// Resolves the innermost crate root containing `Cargo.toml` for `file` within `audit_root`.
pub(super) fn crate_root_for_file(file: &Path, audit_root: &Path) -> PathBuf {
    let mut cur = file.parent();
    while let Some(dir) = cur {
        if dir.join("Cargo.toml").is_file() {
            return dir.to_path_buf();
        }
        if dir == audit_root || !dir.starts_with(audit_root) {
            break;
        }
        cur = dir.parent();
    }
    audit_root.to_path_buf()
}

/// Computes `(elapsed_us, loc_per_sec, us_per_fn)` throughput metrics.
#[must_use]
pub fn compute_throughput_metrics(
    total_lines: usize,
    compiled_fns: usize,
    elapsed_us: u64,
) -> (u64, u64, u64) {
    let safe_us = elapsed_us.max(1);
    let loc_per_sec = if total_lines == 0 {
        0
    } else {
        u64::try_from((total_lines as u128).saturating_mul(1_000_000) / u128::from(safe_us))
            .unwrap_or(u64::MAX)
    };
    let us_per_fn = if compiled_fns > 0 {
        safe_us / (compiled_fns as u64)
    } else {
        0
    };
    (safe_us, loc_per_sec, us_per_fn)
}

fn scan_depths(
    func: &Function,
    rid: RegionId,
    d: u8,
    ex: &BTreeMap<u16, Vec<usize>>,
    sh: &BTreeMap<u16, Vec<usize>>,
    out: &mut [u8],
) {
    let Some(r) = func.regions.get(rid) else {
        return;
    };
    for &nid in &r.nodes {
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        match &node.op {
            Op::Theta { body, .. } => scan_depths(func, *body, d.saturating_add(1), ex, sh, out),
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    scan_depths(func, br, d, ex, sh, out);
                }
            }
            Op::HostEffect { op_tag, .. }
                if *op_tag != MIR_DROP
                    && classify_host_effect_tag(*op_tag) == EffectClass::CapabilityCall =>
            {
                if let Some(list) = ex.get(op_tag).or_else(|| sh.get(op_tag)) {
                    for &c in list {
                        out[c] = out[c].max(d);
                    }
                }
            }
            _ => {}
        }
    }
}

pub(super) fn caller_depths(m: &RvsdgModule) -> Vec<u8> {
    let (mut ex, mut sh): (BTreeMap<u16, Vec<usize>>, BTreeMap<u16, Vec<usize>>) =
        (BTreeMap::new(), BTreeMap::new());
    for (i, f) in m.functions.iter().enumerate() {
        ex.entry(fnv1a_u16(&f.name)).or_default().push(i);
        if let Some(s) = f.name.rsplit("::").next()
            && s != f.name
        {
            sh.entry(fnv1a_u16(s)).or_default().push(i);
        }
    }
    let mut out = vec![0u8; m.functions.len()];
    for f in &m.functions {
        scan_depths(f, f.root_region, 0, &ex, &sh, &mut out);
    }
    out
}

pub(super) fn canonical_ranks(m: &RvsdgModule) -> Vec<usize> {
    let mut rows: Vec<(&str, usize)> = m
        .functions
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name.as_str(), i))
        .collect();
    rows.sort_unstable_by(|&(na, ia), &(nb, ib)| na.cmp(nb).then_with(|| ia.cmp(&ib)));
    let mut i = 0usize;
    while i + 1 < rows.len() {
        let name = rows[i].0;
        let mut j = i + 1;
        while j < rows.len() && rows[j].0 == name {
            j += 1;
        }
        if j - i > 1 {
            let mut hashed: Vec<(u64, usize)> = rows[i..j]
                .iter()
                .map(|&(_, fid)| (function_structural_hash(&m.functions[fid]), fid))
                .collect();
            hashed.sort_unstable();
            for (dst, (_, fid)) in rows[i..j].iter_mut().zip(hashed) {
                dst.1 = fid;
            }
        }
        i = j;
    }
    let mut rank = vec![0usize; m.functions.len()];
    for (r, &(_, fid)) in rows.iter().enumerate() {
        rank[fid] = r;
    }
    rank
}

pub(super) fn apply_scc_pure_leaf_inlining(
    m: &mut RvsdgModule,
    sccs: &[SccGroup],
    caller_weights: Option<&[u32]>,
) -> LeafInlineStats {
    inline_module_pure_leaves_scc_budgeted(
        &mut m.functions,
        sccs,
        MAX_CALLER_INLINED_NODES,
        MODULE_MULTI_VERSION_L1I_CAP_BYTES / 16,
        caller_weights,
    )
}

pub(super) fn mal(d: String) -> DangerSignal {
    DangerSignal::MalformedBinary { detail: d }
}

/// Remaps `orig` CT `secret_param_mask` bits onto a `batch_lift_0d_to_1d` `lifted` function.
///
/// Preserves buffer/scalar taint alignment across `0D -> 1D` lifting while keeping
/// the synthesized `n_batches` scalar parameter public (`0`).
#[must_use]
pub fn remap_secret_mask_for_batch_lift(orig: &Function, lifted: &Function, mask: u64) -> u64 {
    if mask == 0 {
        return 0;
    }
    let mut out = 0u64;
    if orig.bufs.is_empty() {
        let pc = orig.params.len();
        for i in 0..pc.min(64) {
            if ((mask >> i) & 1) != 0 {
                out |= 1u64 << if i < lifted.bufs.len() { i } else { 63 };
            }
        }
        if pc < 64 && (mask >> pc) != 0 {
            out |= 1u64 << 63;
        }
        return out;
    }
    let ob = orig.bufs.len();
    for i in 0..ob.min(64) {
        if ((mask >> i) & 1) != 0 {
            out |= 1u64 << i;
        }
    }
    let sh = lifted.bufs.len().saturating_sub(ob);
    for bit in ob..64 {
        if ((mask >> bit) & 1) != 0 {
            out |= 1u64 << bit.saturating_add(sh).min(63);
        }
    }
    out
}

const SCALAR_COMPETE_MAX_NODES: usize = 512;

fn lower_cand(
    c: &IrCandidate,
    p: ArchProfile,
    cpu: TargetCpu,
    is_ct_forced: bool,
) -> Vec<(Option<LoopSelectorId>, LoweredFunction)> {
    let (f, saf, mut out) = (
        &c.result.optimized.func,
        Some(&c.result.post_fixpoint.witness),
        Vec::new(),
    );
    if let Ok(bm) = packed_base_reg_map(f, p)
        && bm.stack_slots.is_empty()
    {
        for (s, lf) in
            collect_packed_simd_candidates(f, saf, &bm, p, cpu, &DEFAULT_LOOP_SELECTOR_ORDER)
        {
            out.push((Some(s), lf));
        }
    }
    if (out.is_empty() || (!is_ct_forced && f.nodes.len() <= SCALAR_COMPETE_MAX_NODES))
        && let Ok(lf) = select_scalar_for_target_cpu(f, saf, Some(&c.result.reg_map), cpu)
    {
        out.push((None, lf));
    }
    out
}

pub(super) fn contracted_base(func: &Function, ctx: &SccCallContext) -> Function {
    if ctx.verified_arg_domains.is_empty() {
        return func.clone();
    }
    let mut w = func.clone();
    let args = w.regions[w.root_region].arguments.clone();
    for (i, &dom) in ctx.verified_arg_domains.iter().enumerate() {
        let Some(p) = w.params.get_mut(i) else { break };
        p.domain = p.domain.meet(dom);
        if let Some(&aid) = args.get(i)
            && let Some(nd) = w.nodes.get_mut(aid)
            && (dom != ValueDomain::top() || nd.domain_hint.is_some())
        {
            nd.domain_hint = Some(nd.domain_hint.map_or(p.domain, |h| h.meet(p.domain)));
        }
    }
    w
}

fn trace_base(variant: IrVariantId, func: &Function) -> Result<Function, String> {
    match variant {
        IrVariantId::BatchLifted => batch_lift_0d_to_1d(func).map_err(|e| format!("{e:?}")),
        IrVariantId::GuardedBailout => synthesize_guarded_bailout(func)
            .guarded_fn
            .ok_or_else(|| format!("missing guarded bailout base for '{}'", func.name)),
        IrVariantId::Direct | IrVariantId::HotPathSplit | IrVariantId::StripMined => {
            Ok(func.clone())
        }
    }
}

pub(super) fn eval_fn_cands(
    func: &Function,
    ctx: &SccCallContext,
    cpu: TargetCpu,
) -> Result<EvalBundle, DangerSignal> {
    let prof = cpu.arch_profile();
    let is_ct_forced = ctx.secret_param_mask != 0 || is_crypto_or_ct_candidate(func);
    let eff_dist = if is_ct_forced || validate_trip_dist(&ctx.trip_dist).is_err() {
        DEFAULT_ZIPF_TRIP_DIST
    } else {
        ctx.trip_dist
    };
    let (w_trip, w_sum) = eff_dist.iter().fold((0u64, 0u64), |(wt, ws), &(n, w)| {
        (
            wt.saturating_add(u64::from(n.max(1)).saturating_mul(u64::from(w))),
            ws.saturating_add(u64::from(w)),
        )
    });
    let eff_func_cow =
        super::scc_domains::apply_buf_min_lens_to_fn(func, &ctx.verified_buf_min_lens);
    let eff_func = eff_func_cow.as_ref();
    let frontier = generate_ir_frontier(eff_func, ctx, prof)?;
    let base_ctx = contracted_base(eff_func, ctx);
    let auto_audit = ctx.secret_param_mask == 0 && is_crypto_or_ct_candidate(func);
    let mut direct_in_m: Option<RvsdgModule> = None;
    let mut cands: Vec<EvalCand> = Vec::new();

    for cand in &frontier {
        let lowered = lower_cand(cand, prof, cpu, is_ct_forced);
        if lowered.is_empty() {
            continue;
        }
        let owned_in_m;
        let in_m = match cand.variant {
            IrVariantId::Direct | IrVariantId::HotPathSplit | IrVariantId::StripMined => {
                if direct_in_m.is_none() {
                    direct_in_m = Some(RvsdgModule::single(base_ctx.clone()));
                }
                direct_in_m
                    .as_ref()
                    .ok_or_else(|| mal("missing base".to_owned()))?
            }
            IrVariantId::BatchLifted | IrVariantId::GuardedBailout => {
                if let Some(base_f) = cand.base_fn.as_ref() {
                    owned_in_m = RvsdgModule::single(base_f.clone());
                } else {
                    let Ok(base_f) = trace_base(cand.variant, &base_ctx) else {
                        continue;
                    };
                    owned_in_m = RvsdgModule::single(base_f);
                }
                &owned_in_m
            }
        };
        let opt_f = &cand.result.optimized.func;
        let opt_m = RvsdgModule::single(opt_f.clone());
        let ro_buf_base = if auto_audit {
            let mut m = 0u64;
            for (i, b) in opt_f.bufs.iter().enumerate().take(64) {
                if matches!(b.access, BufAccess::ReadOnly) {
                    m |= 1u64 << i;
                }
            }
            m
        } else {
            0
        };
        let mut ectx = ctx.clone();
        if cand.variant == IrVariantId::BatchLifted {
            ectx.secret_param_mask =
                remap_secret_mask_for_batch_lift(func, opt_f, ctx.secret_param_mask);
        }
        for (sel, lf) in lowered {
            let Ok(path) = encode_and_verify_path(opt_f, cand.variant, sel, lf, &ectx, cpu) else {
                continue;
            };
            if verify_all(
                in_m,
                &opt_m,
                &cand.result.pre_fixpoint.witness,
                &cand.result.trace,
                &path.witness,
            )
            .is_err()
                || !path.tcb_ok
                || path.lowered.reg_map.hot_spills > 0
                || !path.ct_taint_ok
            {
                continue;
            }
            let buf_mask = if path.lowered.buf_count < 64 {
                (1u64 << path.lowered.buf_count) - 1
            } else {
                u64::MAX
            };
            cands.push(EvalCand {
                ro_buf_mask: ro_buf_base & buf_mask,
                path,
                mv_delta: 0,
                cold_bailout_bytes: 0,
            });
        }
    }
    if cands.is_empty() {
        return Err(mal(format!("no verified path for '{}'", func.name)));
    }
    let has_scalar = cands.iter().any(|c| c.path.selector.is_none());
    if has_scalar && w_sum > 0 {
        cands.retain(|c| {
            if c.path.selector.is_none() || c.path.ir_variant == IrVariantId::BatchLifted {
                return true;
            }
            !c.path.lowered.packed_info.is_some_and(|pi| {
                pi.is_counted_loop && w_trip < u64::from(pi.lanes.max(1)).saturating_mul(w_sum)
            })
        });
    }
    assign_tier0_and_hot_mv_deltas(&mut cands);
    Ok(EvalBundle { cands, auto_audit })
}

pub(super) struct FileLowerPrep {
    pub(super) fidx: usize,
    pub(super) canon: PathBuf,
    pub(super) has_mir: bool,
    pub(super) masked: String,
    pub(super) src_ranges: Vec<(usize, usize)>,
    pub(super) masked_ranges: Vec<(usize, usize)>,
    pub(super) has_cr: bool,
    pub(super) scanned: Vec<ScannedFn>,
}

fn line_byte_ranges(s: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            let end = if i > start && bytes[i - 1] == b'\r' {
                i - 1
            } else {
                i
            };
            out.push((start, end));
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        out.push((start, bytes.len()));
    }
    out
}

pub(super) fn scan_file_for_lowering(
    fidx: usize,
    file: &str,
    src: &str,
    mir_map: &CrateMirMap,
) -> FileLowerPrep {
    let (canon, mir, masked) = mir_map.file_context(file, src);
    let src_ranges = line_byte_ranges(src);
    let masked_ranges = if mir.is_some() {
        line_byte_ranges(&masked)
    } else {
        Vec::new()
    };
    let has_cr = src.as_bytes().contains(&b'\r');
    let scanned = scan_module_items(src, true).fns;
    FileLowerPrep {
        fidx,
        canon,
        has_mir: mir.is_some(),
        masked,
        src_ranges,
        masked_ranges,
        has_cr,
        scanned,
    }
}

pub(super) fn lower_scanned_fn(
    prep: &FileLowerPrep,
    src: &str,
    mir_map: &CrateMirMap,
    fn_idx: usize,
) -> Option<Function> {
    let f = &prep.scanned[fn_idx];
    let mir = if prep.has_mir {
        mir_map.for_file(&prep.canon)
    } else {
        None
    };
    let n_lines = prep.src_ranges.len();
    let st = f.doc_start_line.saturating_sub(1).min(n_lines);
    let en = f.end_line.min(n_lines);
    let ml: Vec<&str> = if mir.is_some() && f.full_name != f.short_name {
        prep.masked_ranges
            .iter()
            .map(|&(a, b)| &prep.masked[a..b])
            .collect()
    } else {
        Vec::new()
    };
    if st >= en {
        return lower_fn_for_funnel("", f, &prep.canon, &ml, mir);
    }
    if !prep.has_cr {
        let b0 = prep.src_ranges[st].0;
        let b1 = prep.src_ranges[en - 1].1;
        return lower_fn_for_funnel(&src[b0..b1], f, &prep.canon, &ml, mir);
    }
    let fn_src: String = prep.src_ranges[st..en]
        .iter()
        .map(|&(a, b)| &src[a..b])
        .collect::<Vec<_>>()
        .join("\n");
    lower_fn_for_funnel(&fn_src, f, &prep.canon, &ml, mir)
}
