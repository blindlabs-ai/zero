//! Closed-loop lowering SSOT contracts, intrinsic Arrow-IIA plan ranking,
//! bottom-up Tarjan SCC call-graph ordering, and deterministic L1i budgeting.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hash::{Hash, Hasher};

use crate::ir::host_effect::{EffectClass, MIR_DROP, classify_host_effect_tag, fnv1a_u16};
use crate::ir::lattice::ValueDomain;
use crate::ir::rvsdg::{Function, Op, RvsdgModule};
use crate::ir::util::{sha256_bytes, sha256_hex};
use crate::ir::witness::DangerSignal;

/// Hard module-wide L1i multi-versioning code-size governor (25% of Zen 2 32 KiB L1i).
pub const MODULE_MULTI_VERSION_L1I_CAP_BYTES: usize = 8_192;

/// Danger bit: multiple overlapping backend selectors match the function.
pub const DANGER_OVERLAP: u8 = 1;
/// Danger bit: register allocation pressure threatens hot-loop spills.
pub const DANGER_SPILL: u8 = 2;
/// Danger bit: callee is invoked inside a caller loop (`caller_loop_depth > 0`).
pub const DANGER_CALLER_LOOP: u8 = 4;
/// Danger bit: Regime I static verification failed or required guarded bailout.
pub const DANGER_REGIME1_FAIL: u8 = 8;

/// Exact permille weight sum required for 5-bucket trip distributions.
pub const ZIPF_TRIP_WEIGHT_SUM: u16 = 1_000;

/// Default empirical Zipf-weighted 5-bucket trip-count distribution (`sum == 1_000`).
pub const DEFAULT_ZIPF_TRIP_DIST: [(u32, u16); 5] =
    [(4, 250), (24, 250), (96, 200), (512, 175), (4096, 125)];

struct Fnv64(u64);

impl Fnv64 {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for Fnv64 {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn write_usize(&mut self, i: usize) {
        self.write(&(i as u64).to_le_bytes());
    }
}

/// Validates a 5-bucket `(trip_count, weight_permille)` distribution.
///
/// Rejects weight sums not equal to `1_000` and any active bucket (`weight > 0`)
/// with `trip_count == 0`.
pub fn validate_trip_dist(trip_dist: &[(u32, u16); 5]) -> Result<(), DangerSignal> {
    let mut sum: u32 = 0;
    for &(trip_count, weight) in trip_dist {
        if weight > 0 && trip_count == 0 {
            return Err(DangerSignal::MalformedBinary {
                detail: "trip_dist active bucket has trip_count == 0".to_owned(),
            });
        }
        sum += u32::from(weight);
    }
    if sum != u32::from(ZIPF_TRIP_WEIGHT_SUM) {
        return Err(DangerSignal::MalformedBinary {
            detail: format!("trip_dist weights sum to {sum}, expected {ZIPF_TRIP_WEIGHT_SUM}"),
        });
    }
    Ok(())
}

/// Computes a deterministic 64-bit structural hash of `func` independent of module index.
#[must_use]
pub fn function_structural_hash(func: &Function) -> u64 {
    let mut h = Fnv64::new();
    func.name.hash(&mut h);
    func.params.hash(&mut h);
    func.bufs.hash(&mut h);
    func.return_tys.hash(&mut h);
    func.root_region.hash(&mut h);
    func.regions.len().hash(&mut h);
    for r in &func.regions {
        r.id.hash(&mut h);
        r.parent.hash(&mut h);
        r.kind.hash(&mut h);
        r.arguments.hash(&mut h);
        r.nodes.hash(&mut h);
        r.results.hash(&mut h);
        r.proof_guards.hash(&mut h);
    }
    func.nodes.len().hash(&mut h);
    for n in &func.nodes {
        n.id.hash(&mut h);
        n.region.hash(&mut h);
        n.ty.hash(&mut h);
        n.op.hash(&mut h);
        n.checked_overflow.hash(&mut h);
        n.domain_hint.hash(&mut h);
    }
    h.finish()
}

/// Immutable ABI and TCB-verified summary exported bottom-up from a compiled callee SCC.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CalleeSummary {
    pub clobbered_gprs: u16,
    pub clobbered_vecs: u16,
    pub encoded_bytes: usize,
    pub leaf_pure: bool,
    pub verified_preconds: Vec<ValueDomain>,
}

impl CalleeSummary {
    /// Fail-closed conservative ABI summary for cyclic SCCs (`|SCC| > 1` or self-recursion).
    #[must_use]
    pub const fn conservative_cycle() -> Self {
        Self {
            clobbered_gprs: u16::MAX,
            clobbered_vecs: u16::MAX,
            encoded_bytes: 0,
            leaf_pure: false,
            verified_preconds: Vec::new(),
        }
    }

    /// Returns `true` if this summary matches the fail-closed recursive cycle contract.
    #[must_use]
    pub fn is_conservative_cycle(&self) -> bool {
        self.clobbered_gprs == u16::MAX
            && self.clobbered_vecs == u16::MAX
            && !self.leaf_pure
            && self.verified_preconds.is_empty()
    }
}

/// Caller-supplied structural context passed into IR frontier generation and backend IIA selection.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SccCallContext {
    pub caller_loop_depth: u8,
    pub trip_dist: [(u32, u16); 5],
    pub verified_arg_domains: Vec<ValueDomain>,
    pub verified_buf_min_lens: Vec<Option<usize>>,
    pub secret_param_mask: u64,
    pub danger_flags: u8,
    pub remaining_l1i_mv_bytes: usize,
}

impl Default for SccCallContext {
    fn default() -> Self {
        Self::default_zipf()
    }
}

impl SccCallContext {
    /// Returns the default Zipf-weighted `SccCallContext` with full module L1i budget.
    #[must_use]
    pub const fn default_zipf() -> Self {
        Self {
            caller_loop_depth: 0,
            trip_dist: DEFAULT_ZIPF_TRIP_DIST,
            verified_arg_domains: Vec::new(),
            verified_buf_min_lens: Vec::new(),
            secret_param_mask: 0,
            danger_flags: 0,
            remaining_l1i_mv_bytes: MODULE_MULTI_VERSION_L1I_CAP_BYTES,
        }
    }

    /// Validates that `self.trip_dist` sums to `1_000` with positive active trip counts.
    pub fn validate(&self) -> Result<(), DangerSignal> {
        validate_trip_dist(&self.trip_dist)
    }

    /// Computes a deterministic 64-bit hash over all context fields.
    #[must_use]
    pub fn deterministic_hash(&self) -> u64 {
        let mut h = Fnv64::new();
        self.hash(&mut h);
        h.finish()
    }

    /// Computes the SHA-256 digest of the effective validated trip distribution
    /// (enforcing CT Non-Interference Lock when `secret_param_mask != 0`).
    #[must_use]
    pub fn profile_sha256(&self) -> [u8; 32] {
        let effective =
            if self.secret_param_mask != 0 || validate_trip_dist(&self.trip_dist).is_err() {
                DEFAULT_ZIPF_TRIP_DIST
            } else {
                self.trip_dist
            };
        trip_dist_sha256(&effective)
    }
}

/// Purely intrinsic plan ranking tuple satisfying exact Arrow IIA and `S_k` invariance.
///
/// Field declaration order defines the exact lexicographic `Ord` comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompiledPlanRank {
    pub has_hot_spill: bool,
    pub spills: usize,
    pub expected_mc_zipf: u64,
    pub worst_bucket_mc: u64,
    pub uop_window_crossings: u16,
    pub encoded_bytes: usize,
    pub peak_vecs: u8,
    pub peak_gprs: u8,
    pub canonical_op_digest: u64,
}

impl CompiledPlanRank {
    /// Returns `true` iff `self` is `<= other` across all 8 intrinsic physical coordinates
    /// and strictly `<` on at least one physical coordinate (excluding `canonical_op_digest`).
    #[must_use]
    pub const fn pareto_dominates(&self, other: &Self) -> bool {
        let self_spill = self.has_hot_spill as u8;
        let other_spill = other.has_hot_spill as u8;
        let le_all = self_spill <= other_spill
            && self.spills <= other.spills
            && self.expected_mc_zipf <= other.expected_mc_zipf
            && self.worst_bucket_mc <= other.worst_bucket_mc
            && self.uop_window_crossings <= other.uop_window_crossings
            && self.encoded_bytes <= other.encoded_bytes
            && self.peak_vecs <= other.peak_vecs
            && self.peak_gprs <= other.peak_gprs;
        let lt_one = self_spill < other_spill
            || self.spills < other.spills
            || self.expected_mc_zipf < other.expected_mc_zipf
            || self.worst_bucket_mc < other.worst_bucket_mc
            || self.uop_window_crossings < other.uop_window_crossings
            || self.encoded_bytes < other.encoded_bytes
            || self.peak_vecs < other.peak_vecs
            || self.peak_gprs < other.peak_gprs;
        le_all && lt_one
    }
}

/// Canonical identifier for backend packed-SIMD and loop-lowering selectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LoopSelectorId {
    SgemmAvx512,
    SgemmAvx2,
    MonoidAvx2,
    ThetaSimdLoop,
    VecAlgebraAvx2,
    U8x32Batch,
    UnrolledLane,
}

impl LoopSelectorId {
    /// Canonical list of all packed-SIMD/loop selectors.
    pub const ALL: [Self; 7] = [
        Self::SgemmAvx512,
        Self::SgemmAvx2,
        Self::MonoidAvx2,
        Self::ThetaSimdLoop,
        Self::VecAlgebraAvx2,
        Self::U8x32Batch,
        Self::UnrolledLane,
    ];

    const NAMES: [&'static str; 7] = [
        "sgemm_avx512",
        "sgemm_avx2",
        "monoid_avx2",
        "theta_simd_loop",
        "vec_algebra_avx2",
        "u8x32_batch",
        "unrolled_lane",
    ];

    /// Stable lowercase identifier string for telemetry and receipts.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

impl fmt::Display for LoopSelectorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical identifier for bounded IR frontier shapes emitted by `zero-opt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IrVariantId {
    Direct,
    HotPathSplit,
    StripMined,
    BatchLifted,
    GuardedBailout,
}

impl IrVariantId {
    /// Canonical list of all IR frontier variants.
    pub const ALL: [Self; 5] = [
        Self::Direct,
        Self::HotPathSplit,
        Self::StripMined,
        Self::BatchLifted,
        Self::GuardedBailout,
    ];

    const NAMES: [&'static str; 5] = [
        "direct",
        "hot_path_split",
        "strip_mined",
        "batch_lifted",
        "guarded_bailout",
    ];

    /// Stable lowercase identifier string for telemetry and receipts.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

impl fmt::Display for IrVariantId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Verified per-function compilation telemetry emitted by closed-loop SCC lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CompiledPathReceipt {
    pub func_hash: u64,
    pub ctx_hash: u64,
    pub winning_ir_variant: IrVariantId,
    pub winning_selector: Option<LoopSelectorId>,
    pub candidates_evaluated: u8,
    pub tcb_ok: bool,
    pub hot_spills: usize,
    pub b_inner: usize,
    pub encoded_bytes: usize,
    pub est_mc: u64,
}

/// Strictly discrete hardware-counter hint profile (contains ZERO wall-clock `ns` fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeterministicCounterProfile {
    pub trip_buckets: [(u32, u16); 5],
    pub retired_uops: u64,
    pub hot_call_weight: u32,
}

impl Default for DeterministicCounterProfile {
    fn default() -> Self {
        Self::default_zipf()
    }
}

impl DeterministicCounterProfile {
    /// Constructs and validates a discrete hardware-counter profile.
    pub fn new(
        trip_buckets: [(u32, u16); 5],
        retired_uops: u64,
        hot_call_weight: u32,
    ) -> Result<Self, DangerSignal> {
        let prof = Self {
            trip_buckets,
            retired_uops,
            hot_call_weight,
        };
        prof.validate()?;
        Ok(prof)
    }

    /// Returns a valid Zipf default counter profile (`retired_uops = 0`, `hot_call_weight = 1`).
    #[must_use]
    pub const fn default_zipf() -> Self {
        Self {
            trip_buckets: DEFAULT_ZIPF_TRIP_DIST,
            retired_uops: 0,
            hot_call_weight: 1,
        }
    }

    /// Validates discrete bucket weights (`sum == 1_000`) and non-zero active trip counts.
    pub fn validate(&self) -> Result<(), DangerSignal> {
        validate_trip_dist(&self.trip_buckets)
    }

    /// Returns the 5-bucket trip distribution array.
    #[must_use]
    pub const fn to_trip_dist(&self) -> [(u32, u16); 5] {
        self.trip_buckets
    }

    /// Serializes canonical counter-profile bytes for immutable SHA-256 hashing.
    fn canonical_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(64);
        buf.extend_from_slice(b"zero.pgo.counter_profile.v1");
        for &(trip_count, weight) in &self.trip_buckets {
            buf.extend_from_slice(&trip_count.to_le_bytes());
            buf.extend_from_slice(&weight.to_le_bytes());
        }
        buf.extend_from_slice(&self.retired_uops.to_le_bytes());
        buf.extend_from_slice(&self.hot_call_weight.to_le_bytes());
        buf
    }

    /// Computes the immutable SHA-256 digest of this hardware-counter hint profile.
    #[must_use]
    pub fn sha256_digest(&self) -> [u8; 32] {
        sha256_bytes(&self.canonical_bytes())
    }

    /// Computes the lowercase hex SHA-256 digest of this hardware-counter hint profile.
    #[must_use]
    pub fn sha256_hex(&self) -> String {
        sha256_hex(&self.canonical_bytes())
    }
}

/// Serializes canonical 5-bucket trip distribution bytes for immutable SHA-256 hashing.
fn trip_dist_canonical_bytes(trip_dist: &[(u32, u16); 5]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(b"zero.pgo.trip_dist.v1");
    for &(trip_count, weight) in trip_dist {
        buf.extend_from_slice(&trip_count.to_le_bytes());
        buf.extend_from_slice(&weight.to_le_bytes());
    }
    buf
}

/// Computes the domain-separated SHA-256 digest of a 5-bucket trip-count distribution.
#[must_use]
pub fn trip_dist_sha256(trip_dist: &[(u32, u16); 5]) -> [u8; 32] {
    sha256_bytes(&trip_dist_canonical_bytes(trip_dist))
}

/// Computes the lowercase hex SHA-256 digest of a 5-bucket trip-count distribution.
#[must_use]
pub fn trip_dist_sha256_hex(trip_dist: &[(u32, u16); 5]) -> String {
    sha256_hex(&trip_dist_canonical_bytes(trip_dist))
}

/// Selects a validated trip-count distribution for scoring while enforcing a hard
/// CT Non-Interference Lock (`secret_mask != 0 || is_auto_ct` always freezes on
/// `DEFAULT_ZIPF_TRIP_DIST`) and fail-closed validation on untrusted hint profiles.
///
/// Returns `(selected_trip_dist, pgo_applied)`.
#[must_use]
pub fn select_trip_dist_for_fn(
    profile: Option<&DeterministicCounterProfile>,
    secret_mask: u64,
    is_auto_ct: bool,
) -> ([(u32, u16); 5], bool) {
    if secret_mask != 0 || is_auto_ct {
        return (DEFAULT_ZIPF_TRIP_DIST, false);
    }
    let Some(p) = profile else {
        return (DEFAULT_ZIPF_TRIP_DIST, false);
    };
    if p.validate().is_err() {
        return (DEFAULT_ZIPF_TRIP_DIST, false);
    }
    (p.to_trip_dist(), true)
}

/// Strongly connected component of module function indices emitted in bottom-up SCC order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SccGroup {
    pub func_ids: Vec<usize>,
    pub is_recursive: bool,
}

/// Extracts deterministic sorted intra-module call edges (`caller_idx -> [callee_idx...]`)
/// from `CapabilityCall` `Op::HostEffect` tags matched against module function names.
#[must_use]
pub fn extract_module_call_edges(m: &RvsdgModule) -> Vec<Vec<usize>> {
    let n = m.functions.len();
    let mut exact_tags: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
    let mut short_tags: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
    for (idx, func) in m.functions.iter().enumerate() {
        exact_tags
            .entry(fnv1a_u16(&func.name))
            .or_default()
            .push(idx);
        if let Some(short) = func.name.rsplit("::").next()
            && short != func.name
        {
            short_tags.entry(fnv1a_u16(short)).or_default().push(idx);
        }
    }

    let mut edges = Vec::with_capacity(n);
    for func in &m.functions {
        let mut callees = BTreeSet::new();
        for node in &func.nodes {
            if let Op::HostEffect { op_tag, .. } = node.op
                && op_tag != MIR_DROP
                && classify_host_effect_tag(op_tag) == EffectClass::CapabilityCall
            {
                let targets = exact_tags.get(&op_tag).or_else(|| short_tags.get(&op_tag));
                if let Some(list) = targets {
                    callees.extend(list.iter().copied());
                }
            }
        }
        edges.push(callees.into_iter().collect());
    }
    edges
}

fn tarjan_sccs(callees: &[Vec<usize>]) -> Vec<SccGroup> {
    let n = callees.len();
    let mut next_index = 0usize;
    let mut indices = vec![None; n];
    let mut lowlink = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::with_capacity(n);
    let mut frames: Vec<(usize, usize)> = Vec::new();
    let mut sccs = Vec::new();

    for start in 0..n {
        if indices[start].is_some() {
            continue;
        }
        indices[start] = Some(next_index);
        lowlink[start] = next_index;
        next_index += 1;
        on_stack[start] = true;
        stack.push(start);
        frames.push((start, 0));

        while let Some((u, edge_idx)) = frames.last_mut() {
            let u = *u;
            if *edge_idx < callees[u].len() {
                let v = callees[u][*edge_idx];
                *edge_idx += 1;
                if let Some(v_idx) = indices[v] {
                    if on_stack[v] {
                        lowlink[u] = lowlink[u].min(v_idx);
                    }
                } else {
                    indices[v] = Some(next_index);
                    lowlink[v] = next_index;
                    next_index += 1;
                    on_stack[v] = true;
                    stack.push(v);
                    frames.push((v, 0));
                }
                continue;
            }
            frames.pop();
            if let Some(&(parent, _)) = frames.last() {
                lowlink[parent] = lowlink[parent].min(lowlink[u]);
            }
            if indices[u].is_some_and(|u_idx| lowlink[u] == u_idx) {
                let mut group = Vec::new();
                while let Some(w) = stack.pop() {
                    on_stack[w] = false;
                    group.push(w);
                    if w == u {
                        break;
                    }
                }
                group.sort_unstable();
                let is_recursive =
                    group.len() > 1 || (group.len() == 1 && callees[group[0]].contains(&group[0]));
                sccs.push(SccGroup {
                    func_ids: group,
                    is_recursive,
                });
            }
        }
    }
    sccs
}

/// Computes deterministic bottom-up Tarjan SCC order (`callees` strictly before `callers`),
/// breaking topological ties canonically by ascending `func_id`.
#[must_use]
pub fn compute_bottom_up_scc_order(m: &RvsdgModule) -> Vec<SccGroup> {
    let n = m.functions.len();
    if n == 0 {
        return Vec::new();
    }
    let callees = extract_module_call_edges(m);
    let mut sccs = tarjan_sccs(&callees);
    let k = sccs.len();
    let mut comp_of = vec![0usize; n];
    for (cid, group) in sccs.iter().enumerate() {
        for &fid in &group.func_ids {
            comp_of[fid] = cid;
        }
    }

    // Orient condensation edges callee_scc -> caller_scc so leaf callees start at indegree == 0.
    let mut caller_sccs = vec![BTreeSet::new(); k];
    let mut indeg = vec![0usize; k];
    for (u, u_callees) in callees.iter().enumerate() {
        let cu = comp_of[u];
        for &v in u_callees {
            let cv = comp_of[v];
            if cu != cv && caller_sccs[cv].insert(cu) {
                indeg[cu] += 1;
            }
        }
    }

    let mut ready = BTreeSet::new();
    for (cid, group) in sccs.iter().enumerate() {
        if indeg[cid] == 0 {
            ready.insert((group.func_ids[0], cid));
        }
    }

    let mut ordered = Vec::with_capacity(k);
    while let Some((_, cid)) = ready.pop_first() {
        ordered.push(std::mem::replace(
            &mut sccs[cid],
            SccGroup {
                func_ids: Vec::new(),
                is_recursive: false,
            },
        ));
        for &caller_cid in &caller_sccs[cid] {
            indeg[caller_cid] -= 1;
            if indeg[caller_cid] == 0 {
                ready.insert((sccs[caller_cid].func_ids[0], caller_cid));
            }
        }
    }
    ordered
}

/// Allocates module multi-versioning L1i budgets up to `cap_bytes` in descending
/// `hot_call_weight` order with ascending `func_id_canonical_key` tie-breaking.
///
/// Output is sorted canonically by `(key, granted_bytes)` and is strictly invariant
/// under any permutation of `requests`.
#[must_use]
pub fn allocate_l1i_mv_budgets(
    requests: &[(usize, u32, usize)],
    cap_bytes: usize,
) -> Vec<(usize, usize)> {
    let mut sorted = requests.to_vec();
    sorted.sort_unstable_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut remaining = cap_bytes;
    let mut out = Vec::with_capacity(sorted.len());
    for (key, _weight, req_bytes) in sorted {
        let granted = if req_bytes <= remaining {
            remaining -= req_bytes;
            req_bytes
        } else {
            0
        };
        out.push((key, granted));
    }
    out.sort_unstable();
    out
}

/// One verified candidate point `(mv_delta, expected_mc)` on a function's frontier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MarginalUtilityPoint {
    pub mv_delta: usize,
    pub expected_mc: u64,
}

/// Per-function Pareto frontier request for `arXiv:2609.40127` marginal-utility L1i water-filling.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MarginalUtilityReq {
    pub key: usize,
    pub weight: u32,
    pub points: Vec<MarginalUtilityPoint>,
}

#[inline]
const fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let (a_lo, a_hi) = (a & u64::MAX as u128, a >> 64);
    let (b_lo, b_hi) = (b & u64::MAX as u128, b >> 64);
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let mid = (p0 >> 64) + (p1 & u64::MAX as u128) + (p2 & u64::MAX as u128);
    let lo = (p0 & u64::MAX as u128) | ((mid & u64::MAX as u128) << 64);
    let hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);
    (hi, lo)
}

#[inline]
fn cmp_utility_density(du_a: u128, db_a: usize, du_b: u128, db_b: usize) -> std::cmp::Ordering {
    let lhs = mul_u128_wide(du_a, u128::try_from(db_b.max(1)).unwrap_or(u128::MAX));
    let rhs = mul_u128_wide(du_b, u128::try_from(db_a.max(1)).unwrap_or(u128::MAX));
    lhs.cmp(&rhs)
}

#[derive(Clone, Copy)]
struct HullUpgradeStep {
    req_idx: usize,
    key: usize,
    prev_b: usize,
    target_b: usize,
    delta_b: usize,
    delta_u: u128,
}

/// Allocates module multi-versioning L1i budgets up to `cap_bytes` via `arXiv:2609.40127`
/// marginal-utility water-filling over each function's Pareto frontier using exact 256-bit
/// cross-multiplication (`ZERO` float tie drift).
///
/// Output is sorted canonically by `(key, granted_bytes)` and is strictly invariant under
/// any permutation of `frontiers` or `req.points`.
#[must_use]
pub fn allocate_l1i_marginal_utility_budgets(
    frontiers: &[MarginalUtilityReq],
    cap_bytes: usize,
) -> Vec<(usize, usize)> {
    let n = frontiers.len();
    if n == 0 {
        return Vec::new();
    }

    let mut pareto_lists: Vec<Vec<(usize, u128)>> = vec![Vec::new(); n];
    let mut hull_steps: Vec<HullUpgradeStep> = Vec::new();
    for (req_idx, req) in frontiers.iter().enumerate() {
        let Some(mc_tier0) = req
            .points
            .iter()
            .filter(|p| p.mv_delta == 0)
            .map(|p| p.expected_mc)
            .min()
        else {
            continue;
        };
        let w = u128::from(req.weight);
        if w == 0 {
            continue;
        }
        let mut pts = req.points.clone();
        pts.sort_unstable_by(|a, b| {
            a.mv_delta
                .cmp(&b.mv_delta)
                .then_with(|| a.expected_mc.cmp(&b.expected_mc))
        });

        let mut best_mc = mc_tier0;
        let pareto = &mut pareto_lists[req_idx];
        for p in pts {
            if p.mv_delta > 0 && p.expected_mc < best_mc {
                best_mc = p.expected_mc;
                let du = w * u128::from(mc_tier0 - p.expected_mc);
                pareto.push((p.mv_delta, du));
            }
        }
        if pareto.is_empty() {
            continue;
        }

        let mut hull: Vec<(usize, u128)> = Vec::with_capacity(pareto.len() + 1);
        hull.push((0, 0));
        for &(b, u) in pareto.iter() {
            while hull.len() >= 2 {
                let (b0, u0) = hull[hull.len() - 2];
                let (b1, u1) = hull[hull.len() - 1];
                if cmp_utility_density(u1 - u0, b1 - b0, u - u1, b - b1)
                    != std::cmp::Ordering::Greater
                {
                    hull.pop();
                } else {
                    break;
                }
            }
            hull.push((b, u));
        }

        for pair in hull.windows(2) {
            let (prev_b, prev_u) = pair[0];
            let (target_b, next_u) = pair[1];
            hull_steps.push(HullUpgradeStep {
                req_idx,
                key: req.key,
                prev_b,
                target_b,
                delta_b: target_b - prev_b,
                delta_u: next_u - prev_u,
            });
        }
    }

    hull_steps.sort_unstable_by(|a, b| {
        cmp_utility_density(b.delta_u, b.delta_b, a.delta_u, a.delta_b)
            .then_with(|| a.key.cmp(&b.key))
            .then_with(|| a.target_b.cmp(&b.target_b))
            .then_with(|| a.req_idx.cmp(&b.req_idx))
    });

    let mut cur_b = vec![0usize; n];
    let mut cur_u = vec![0u128; n];
    let mut remaining = cap_bytes;

    for step in hull_steps {
        if cur_b[step.req_idx] == step.prev_b && step.delta_b <= remaining {
            cur_b[step.req_idx] = step.target_b;
            cur_u[step.req_idx] += step.delta_u;
            remaining -= step.delta_b;
        }
    }

    while remaining > 0 {
        let mut best: Option<(usize, usize, u128)> = None;
        for (req_idx, pareto) in pareto_lists.iter().enumerate() {
            let key = frontiers[req_idx].key;
            let cb = cur_b[req_idx];
            let cu = cur_u[req_idx];
            for &(b, u) in pareto {
                if b <= cb || u <= cu {
                    continue;
                }
                let db = b - cb;
                if db > remaining {
                    continue;
                }
                let du = u - cu;
                let better = match best {
                    None => true,
                    Some((bi, b_best, du_best)) => {
                        let bkey = frontiers[bi].key;
                        let db_best = b_best - cur_b[bi];
                        match cmp_utility_density(du, db, du_best, db_best) {
                            std::cmp::Ordering::Greater => true,
                            std::cmp::Ordering::Less => false,
                            std::cmp::Ordering::Equal => (key, b, req_idx) < (bkey, b_best, bi),
                        }
                    }
                };
                if better {
                    best = Some((req_idx, b, du));
                }
            }
        }
        let Some((bi, target_b, du)) = best else {
            break;
        };
        remaining -= target_b - cur_b[bi];
        cur_b[bi] = target_b;
        cur_u[bi] += du;
    }

    let mut out: Vec<(usize, usize)> = (0..n).map(|i| (frontiers[i].key, cur_b[i])).collect();
    out.sort_unstable();
    out
}

/// Allocates Tier-1 `.text.hot` multi-versioning L1i budgets independently per crate root
/// up to `cap_bytes_per_crate`, preserving exact multi-crate additivity and permutation
/// invariance.
///
/// Each request is `(crate_id, key, hot_weight, mv_delta_bytes)`. Output is canonically
/// sorted by `(crate_id, key, granted_bytes)`.
#[must_use]
pub fn allocate_per_crate_l1i_mv_budgets(
    requests: &[(usize, usize, u32, usize)],
    cap_bytes_per_crate: usize,
) -> Vec<(usize, usize, usize)> {
    let mut by_crate: BTreeMap<usize, Vec<(usize, u32, usize)>> = BTreeMap::new();
    for &(crate_id, key, weight, req_bytes) in requests {
        by_crate
            .entry(crate_id)
            .or_default()
            .push((key, weight, req_bytes));
    }
    let mut out = Vec::with_capacity(requests.len());
    for (crate_id, crate_reqs) in by_crate {
        for (key, granted) in allocate_l1i_mv_budgets(&crate_reqs, cap_bytes_per_crate) {
            out.push((crate_id, key, granted));
        }
    }
    out.sort_unstable();
    out
}
