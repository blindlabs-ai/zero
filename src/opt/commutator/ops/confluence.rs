//! 64-seed SplitMix64 Church-Rosser confluence verifier for `aegraph` saturation
//! and alpha-invariant RVSDG structural hashing.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::mem::discriminant;

use crate::ir::{
    BufAccess, CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind, ValueDomain,
};
use crate::opt::aegraph::{ExtraAegraphRule, optimize_function_with_seed};
use crate::opt::verify_function;

use super::super::types::{ConfluenceError, ConfluenceReport, ConfluenceViolation};
use super::fixtures_base::build_random_base_monoid;
use super::fixtures_oos::build_oos_algebra_monoids;
use super::perturb::SplitMix64;

/// Number of deterministic SplitMix64 schedule permutations per confluence check.
pub const CONFLUENCE_SEED_COUNT: usize = 64;

struct CanonMix(u64);

impl CanonMix {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn u64(&mut self, v: u64) {
        self.0 ^= v.wrapping_add(0x9e37_79b9_7f4a_7c15);
        self.0 = self.0.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        self.0 ^= self.0 >> 30;
    }

    fn dom(&mut self, d: ValueDomain) {
        self.u64(d.lo as u64);
        self.u64((d.lo >> 64) as u64);
        self.u64(d.hi as u64);
        self.u64((d.hi >> 64) as u64);
        self.u64(d.modulus as u64);
        self.u64(d.rem as u64);
    }

    fn opt_dom(&mut self, od: Option<ValueDomain>) {
        match od {
            None => self.u64(0),
            Some(d) => {
                self.u64(1);
                self.dom(d);
            }
        }
    }
}

fn is_comm_op(op: &Op, ty: ElemTy) -> Option<(u64, NodeId, NodeId)> {
    if ty.is_float() {
        return None;
    }
    match op {
        Op::Add(a, b) => Some((100, *a, *b)),
        Op::Mul(a, b) => Some((101, *a, *b)),
        Op::BitAnd(a, b) => Some((102, *a, *b)),
        Op::BitOr(a, b) => Some((103, *a, *b)),
        Op::BitXor(a, b) => Some((104, *a, *b)),
        Op::Min(a, b) => Some((105, *a, *b)),
        Op::Max(a, b) => Some((106, *a, *b)),
        Op::Cmp(k @ (CmpKind::Eq | CmpKind::Ne), a, b) => Some((110 + (*k as u64), *a, *b)),
        _ => None,
    }
}

impl Hasher for CanonMix {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            self.u64(u64::from_le_bytes(buf) ^ ((chunk.len() as u64) << 56));
        }
    }
}

fn op_structural_tag(m: &mut CanonMix, op: &Op) {
    discriminant(op).hash(m);
    match op {
        Op::ConstInt(c) => m.u64(*c as u64),
        Op::ConstF32(b) => m.u64(u64::from(*b)),
        Op::BufPtr(b)
        | Op::SliceLen(b)
        | Op::Alloc { buf: b, .. }
        | Op::Free { buf: b, .. }
        | Op::Init { buf: b, .. }
        | Op::Load { buf: b, .. }
        | Op::Store { buf: b, .. } => m.u64(u64::from(*b)),
        Op::SafetyAssert { kind, .. } => kind.hash(m),
        Op::HostEffect { op_tag, .. } => m.u64(u64::from(*op_tag)),
        Op::CheckGen {
            buf, expected_gen, ..
        } => {
            m.u64((u64::from(*expected_gen) << 8) | u64::from(*buf));
        }
        Op::Cmp(k, ..) => m.u64(*k as u64),
        Op::Cast { to, signed, .. } => m.u64(((*to as u64) << 1) | u64::from(*signed)),
        Op::Broadcast { lanes, .. } => m.u64(u64::from(*lanes)),
        Op::Shuffle { mask, lanes, .. } => {
            m.u64(u64::from(*lanes));
            m.write(mask);
        }
        Op::BarrettDiv {
            divisor,
            mul_const,
            shift,
            signed,
            ..
        } => {
            m.u64(*divisor as u64);
            m.u64(*mul_const as u64);
            m.u64((u64::from(*shift) << 1) | u64::from(*signed));
        }
        Op::MersenneRem { k, .. } => m.u64(u64::from(*k)),
        Op::NarrowPack {
            src_ty,
            dst_ty,
            saturating,
            ..
        } => {
            m.u64(((*src_ty as u64) << 9) | ((*dst_ty as u64) << 1) | u64::from(*saturating));
        }
        _ => {}
    }
}

struct HashCtx<'a> {
    func: &'a Function,
    memo: BTreeMap<NodeId, u64>,
    region_hashes: BTreeMap<RegionId, u64>,
}

fn hash_node_struct(
    ctx: &mut HashCtx<'_>,
    nid: NodeId,
    arg_pos: &BTreeMap<NodeId, (u64, u64)>,
    depth: u64,
) -> u64 {
    if let Some(&h) = ctx.memo.get(&nid) {
        return h;
    }
    let node = &ctx.func.nodes[nid];
    let mut m = CanonMix::new();
    m.u64(node.ty as u64);
    m.u64(u64::from(node.checked_overflow));
    m.opt_dom(node.domain_hint);
    if let Some((tag, a, b)) = is_comm_op(&node.op, node.ty) {
        let ha = hash_node_struct(ctx, a, arg_pos, depth);
        let hb = hash_node_struct(ctx, b, arg_pos, depth);
        let (lo, hi) = if ha <= hb { (ha, hb) } else { (hb, ha) };
        m.u64(tag);
        m.u64(lo);
        m.u64(hi);
    } else {
        match &node.op {
            Op::RegionArg { index, .. } => {
                m.u64(1);
                let (d, slot) = arg_pos.get(&nid).copied().unwrap_or((depth, *index as u64));
                m.u64(d);
                m.u64(slot);
            }
            Op::Gamma {
                pred,
                inputs,
                branches,
                output_tys,
            } => {
                m.u64(2);
                m.u64(hash_node_struct(ctx, *pred, arg_pos, depth));
                m.u64(inputs.len() as u64);
                for &inp in inputs {
                    m.u64(hash_node_struct(ctx, inp, arg_pos, depth));
                }
                m.u64(output_tys.len() as u64);
                for &ot in output_tys {
                    m.u64(ot as u64);
                }
                m.u64(branches.len() as u64);
                for &br in branches {
                    m.u64(hash_region_struct(ctx, br, arg_pos, depth + 1));
                }
            }
            Op::Theta {
                inputs,
                body,
                output_tys,
            } => {
                m.u64(3);
                m.u64(inputs.len() as u64);
                for &inp in inputs {
                    m.u64(hash_node_struct(ctx, inp, arg_pos, depth));
                }
                m.u64(output_tys.len() as u64);
                for &ot in output_tys {
                    m.u64(ot as u64);
                }
                m.u64(hash_region_struct(ctx, *body, arg_pos, depth + 1));
            }
            Op::Project { owner, index } => {
                m.u64(4);
                m.u64(hash_node_struct(ctx, *owner, arg_pos, depth));
                m.u64(*index as u64);
            }
            other => {
                op_structural_tag(&mut m, other);
                let mut kids = Vec::new();
                other.operands(&mut kids);
                m.u64(kids.len() as u64);
                for k in kids {
                    m.u64(hash_node_struct(ctx, k, arg_pos, depth));
                }
            }
        }
    }
    let out = m.0;
    ctx.memo.insert(nid, out);
    out
}

fn hash_region_struct(
    ctx: &mut HashCtx<'_>,
    rid: RegionId,
    parent_args: &BTreeMap<NodeId, (u64, u64)>,
    depth: u64,
) -> u64 {
    if let Some(&h) = ctx.region_hashes.get(&rid) {
        return h;
    }
    let reg = &ctx.func.regions[rid];
    let mut arg_pos = parent_args.clone();
    let mut m = CanonMix::new();
    match reg.kind {
        RegionKind::Root => m.u64(0),
        RegionKind::GammaBranch { branch_idx, .. } => {
            m.u64(1);
            m.u64(branch_idx as u64);
        }
        RegionKind::ThetaBody { .. } => m.u64(2),
    }
    m.u64(reg.arguments.len() as u64);
    for (slot, &aid) in reg.arguments.iter().enumerate() {
        arg_pos.insert(aid, (depth, slot as u64));
        let an = &ctx.func.nodes[aid];
        m.u64(an.ty as u64);
        m.opt_dom(an.domain_hint);
    }
    let mut effect_count = 0u64;
    for &nid in &reg.nodes {
        let op = &ctx.func.nodes[nid].op;
        if !op.is_pure() || matches!(op, Op::Project { .. }) || reg.proof_guards.contains_key(&nid)
        {
            effect_count += 1;
            m.u64(hash_node_struct(ctx, nid, &arg_pos, depth));
        }
    }
    m.u64(effect_count);
    m.u64(reg.results.len() as u64);
    for &res in &reg.results {
        m.u64(hash_node_struct(ctx, res, &arg_pos, depth));
    }
    let mut guard_hashes: Vec<(u64, u64)> = reg
        .proof_guards
        .iter()
        .map(|(&op_id, &gid)| {
            (
                hash_node_struct(ctx, op_id, &arg_pos, depth),
                hash_node_struct(ctx, gid, &arg_pos, depth),
            )
        })
        .collect();
    guard_hashes.sort_unstable();
    m.u64(guard_hashes.len() as u64);
    for (oh, gh) in guard_hashes {
        m.u64(oh);
        m.u64(gh);
    }
    let out = m.0;
    ctx.region_hashes.insert(rid, out);
    out
}

/// Computes an alpha-invariant structural hash of `func` independent of raw
/// `NodeId` / `RegionId` numbering and commutative pure operand order.
#[must_use]
pub fn canonical_struct_hash(func: &Function) -> u64 {
    let mut m = CanonMix::new();
    m.u64(func.params.len() as u64);
    for p in &func.params {
        m.u64(p.ty as u64);
        m.dom(p.domain);
        m.u64(p.buf.map_or(u64::MAX, u64::from));
    }
    m.u64(func.bufs.len() as u64);
    for b in &func.bufs {
        m.u64(u64::from(b.id));
        match b.access {
            BufAccess::ReadOnly => m.u64(0),
            BufAccess::MutNoAlias => m.u64(1),
            BufAccess::LookupTable(n) => {
                m.u64(2);
                m.u64(n as u64);
            }
        }
        m.u64(b.elem_ty as u64);
        m.u64(u64::from(b.lanes));
        m.u64(b.static_len.map_or(u64::MAX, |x| x as u64));
        m.dom(b.domain);
        m.u64(u64::from(b.pre_init));
        m.u64(u64::from(b.alias_group));
    }
    m.u64(func.return_tys.len() as u64);
    for &rt in &func.return_tys {
        m.u64(rt as u64);
    }
    let arg_pos = BTreeMap::new();
    let mut ctx = HashCtx {
        func,
        memo: BTreeMap::new(),
        region_hashes: BTreeMap::new(),
    };
    m.u64(hash_region_struct(&mut ctx, func.root_region, &arg_pos, 0));
    m.0
}

fn bound_i64(val: i64, dom: ValueDomain) -> i64 {
    let lo = i64::try_from(dom.lo).unwrap_or(i64::MIN);
    let hi = i64::try_from(dom.hi).unwrap_or(i64::MAX);
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

/// Builds deterministic scalar arguments and buffer contents for evaluating `func`.
#[must_use]
pub fn build_eval_inputs(func: &Function, len: i64, seed: u64) -> (Vec<i64>, Vec<Vec<i64>>) {
    let mut rng = SplitMix64::new(seed);
    let mut scalars = Vec::new();
    for p in &func.params {
        if p.buf.is_none() && !p.ty.is_mem_token() {
            let v = if p.name == "n" {
                bound_i64(len, p.domain)
            } else {
                let raw = (rng.next_u64() & 0xff) as i64 + 1;
                bound_i64(p.ty.cast_i64(raw), p.domain)
            };
            scalars.push(v);
        }
    }
    let bufs = func
        .bufs
        .iter()
        .map(|b| {
            let sz = b.known_len().unwrap_or(len.max(1) as usize);
            (0..sz)
                .map(|_| {
                    let raw = (rng.next_u64() & 0xff) as i64;
                    bound_i64(b.elem_ty.cast_i64(raw), b.domain)
                })
                .collect()
        })
        .collect();
    (scalars, bufs)
}

/// Verifies 64-seed SplitMix64 Church-Rosser confluence of `func` with optional
/// injected extra rewrite rules (`extra_rules`), checking both alpha-invariant
/// `canonical_struct_hash` and `Function::eval` parity across all 64 seeds.
pub fn check_confluence_with_extra_rules(
    func: &Function,
    scalar_args: &[i64],
    init_bufs: &[Vec<i64>],
    base_seed: u64,
    extra_rules: &[ExtraAegraphRule],
) -> Result<ConfluenceReport, ConfluenceError> {
    let fix = verify_function(func).map_err(|e| ConfluenceError::OptimizeFailed {
        kernel_name: func.name.clone(),
        seed: base_seed,
        detail: format!("{e}"),
    })?;
    let mut orig_bufs = init_bufs.to_vec();
    let orig_out =
        func.eval(scalar_args, &mut orig_bufs)
            .map_err(|e| ConfluenceError::EvalFailed {
                kernel_name: func.name.clone(),
                seed: base_seed,
                detail: format!("{e}"),
            })?;

    let mut rng = SplitMix64::new(base_seed);
    let mut baseline: Option<(u64, u64, Vec<i64>, Vec<Vec<i64>>)> = None;
    let mut distinct_hashes = Vec::new();

    for _ in 0..CONFLUENCE_SEED_COUNT {
        let seed = rng.next_u64();
        let opt = optimize_function_with_seed(func, &fix, seed, extra_rules).map_err(|e| {
            ConfluenceError::OptimizeFailed {
                kernel_name: func.name.clone(),
                seed,
                detail: format!("{e}"),
            }
        })?;
        let hash = canonical_struct_hash(&opt.func);
        if !distinct_hashes.contains(&hash) {
            distinct_hashes.push(hash);
        }
        let mut run_bufs = init_bufs.to_vec();
        let run_out =
            opt.func
                .eval(scalar_args, &mut run_bufs)
                .map_err(|e| ConfluenceError::EvalFailed {
                    kernel_name: func.name.clone(),
                    seed,
                    detail: format!("{e}"),
                })?;

        if extra_rules.is_empty() && (run_out != orig_out || run_bufs != orig_bufs) {
            return Err(ConfluenceError::EvalFailed {
                kernel_name: func.name.clone(),
                seed,
                detail: "eval parity mismatch against unoptimized kernel".to_owned(),
            });
        }
        if let Some((seed_0, hash_0, ref out_0, ref bufs_0)) = baseline {
            let eval_diverged = &run_out != out_0 || &run_bufs != bufs_0;
            if hash != hash_0 || eval_diverged {
                return Err(ConfluenceError::Divergence(ConfluenceViolation {
                    kernel_name: func.name.clone(),
                    seed_a: seed_0,
                    seed_b: seed,
                    hash_a: hash_0,
                    hash_b: hash,
                    eval_diverged,
                }));
            }
        } else {
            baseline = Some((seed, hash, run_out, run_bufs));
        }
    }

    let baseline_hash = baseline.map_or(0, |b| b.1);
    Ok(ConfluenceReport {
        base_seed,
        num_seeds: CONFLUENCE_SEED_COUNT,
        kernels_checked: 1,
        baseline_hash,
        all_hashes_equal: true,
        all_evals_equal: true,
        distinct_hashes,
    })
}

/// Verifies 64-seed SplitMix64 Church-Rosser confluence on `func` with production rules.
pub fn check_kernel_confluence_64(
    func: &Function,
    scalar_args: &[i64],
    init_bufs: &[Vec<i64>],
    base_seed: u64,
) -> Result<ConfluenceReport, ConfluenceError> {
    check_confluence_with_extra_rules(func, scalar_args, init_bufs, base_seed, &[])
}

/// Builds a diverse suite of base 4-drawer monoids, OOS algebra monoids, and
/// multi-rule arithmetic/control RVSDG kernels for 64-seed confluence auditing.
#[must_use]
pub fn build_confluence_oos_kernels(seed: u64) -> Vec<Function> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::new();
    for idx in 0..4usize {
        out.push(build_random_base_monoid(idx, &mut rng).0);
    }
    for (_, func, _) in build_oos_algebra_monoids(&mut rng) {
        out.push(func);
    }
    let mut arith = Function::new("arith_rewrite_confluence");
    let x = arith.add_param("x", ElemTy::I64, ValueDomain::range(0, 1024));
    let y = arith.add_param("y", ElemTy::I64, ValueDomain::range(0, 1024));
    arith.return_tys = vec![ElemTy::I64];
    let r = arith.root_region;
    let c0 = arith.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let c1 = arith.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let c3 = arith.push_node(r, ElemTy::I64, Op::ConstInt(3));
    let c4 = arith.push_node(r, ElemTy::I64, Op::ConstInt(4));
    let c8 = arith.push_node(r, ElemTy::I64, Op::ConstInt(8));
    let c255 = arith.push_node(r, ElemTy::I64, Op::ConstInt(255));
    let mul4 = arith.push_node(r, ElemTy::I64, Op::Mul(x, c4));
    let add0 = arith.push_node(r, ElemTy::I64, Op::Add(mul4, c0));
    let sub_self = arith.push_node(r, ElemTy::I64, Op::Sub(y, y));
    let xor_self = arith.push_node(r, ElemTy::I64, Op::BitXor(x, x));
    let mul3 = arith.push_node(r, ElemTy::I64, Op::Mul(y, c3));
    let div8 = arith.push_node(r, ElemTy::I64, Op::Div(mul3, c8));
    let mask = arith.push_node(r, ElemTy::I64, Op::BitAnd(div8, c255));
    let mul1 = arith.push_node(r, ElemTy::I64, Op::Mul(mask, c1));
    let s0 = arith.push_node(r, ElemTy::I64, Op::Add(add0, sub_self));
    let s1 = arith.push_node(r, ElemTy::I64, Op::BitXor(s0, xor_self));
    let res = arith.push_node(r, ElemTy::I64, Op::Add(s1, mul1));
    arith.set_results(r, vec![res]);
    out.push(arith);

    let mut gam_f = Function::new("gamma_select_confluence");
    let gx = gam_f.add_param("x", ElemTy::I64, ValueDomain::range(1, 200));
    let gy = gam_f.add_param("y", ElemTy::I64, ValueDomain::range(1, 200));
    gam_f.return_tys = vec![ElemTy::I64];
    let gr = gam_f.root_region;
    let c5 = gam_f.push_node(gr, ElemTy::I64, Op::ConstInt(5));
    let ctrue = gam_f.push_node(gr, ElemTy::Bool, Op::ConstInt(1));
    let mx = gam_f.push_node(gr, ElemTy::I64, Op::Mul(gx, c5));
    let sel = gam_f.push_node(
        gr,
        ElemTy::I64,
        Op::Select {
            cond: ctrue,
            t_val: mx,
            f_val: gy,
        },
    );
    let br0 = gam_f.new_region(
        gr,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let a0 = gam_f.add_region_arg(br0, ElemTy::I64, None);
    gam_f.set_results(br0, vec![a0]);
    let br1 = gam_f.new_region(
        gr,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let a1 = gam_f.add_region_arg(br1, ElemTy::I64, None);
    let b1c = gam_f.push_node(br1, ElemTy::I64, Op::ConstInt(11));
    let b1r = gam_f.push_node(br1, ElemTy::I64, Op::Add(a1, b1c));
    gam_f.set_results(br1, vec![b1r]);
    let pred = gam_f.push_node(gr, ElemTy::Bool, Op::Cmp(CmpKind::Lt, gx, gy));
    let gam = gam_f.push_node(
        gr,
        ElemTy::I64,
        Op::Gamma {
            pred,
            inputs: vec![sel],
            branches: vec![br0, br1],
            output_tys: vec![ElemTy::I64],
        },
    );
    gam_f.regions[br0].kind = RegionKind::GammaBranch {
        gamma_node: gam,
        branch_idx: 0,
    };
    gam_f.regions[br1].kind = RegionKind::GammaBranch {
        gamma_node: gam,
        branch_idx: 1,
    };
    let proj = gam_f.push_node(
        gr,
        ElemTy::I64,
        Op::Project {
            owner: gam,
            index: 0,
        },
    );
    gam_f.set_results(gr, vec![proj]);
    out.push(gam_f);
    out
}

/// Runs the 64-seed Church-Rosser confluence audit across all base and OOS RVSDG kernels.
pub fn run_confluence_audit_64(base_seed: u64) -> Result<ConfluenceReport, ConfluenceError> {
    let kernels = build_confluence_oos_kernels(base_seed);
    let mut combined_hash = CanonMix::new();
    let mut count = 0usize;
    for (idx, func) in kernels.iter().enumerate() {
        let kseed = base_seed
            ^ ((idx as u64)
                .wrapping_add(1)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15));
        // Exact Granlund-Montgomery quotient for all u64: ceil(2^68 / 19) = 0xD794_35E5_0D79_435F.
        let q = ((u128::from(kseed) * 0xD794_35E5_0D79_435Fu128) >> 68) as u64;
        let len = ((kseed - q * 19) + 5) as i64;
        let (scalars, bufs) = build_eval_inputs(func, len, kseed);
        let rep = check_kernel_confluence_64(func, &scalars, &bufs, kseed)?;
        combined_hash.u64(rep.baseline_hash);
        count += 1;
    }
    Ok(ConfluenceReport {
        base_seed,
        num_seeds: CONFLUENCE_SEED_COUNT,
        kernels_checked: count,
        baseline_hash: combined_hash.0,
        all_hashes_equal: true,
        all_evals_equal: true,
        distinct_hashes: vec![combined_hash.0],
    })
}
