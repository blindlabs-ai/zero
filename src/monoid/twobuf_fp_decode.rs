//! Pure `u16 -> f32` decode cone matchers for `bf16` and IEEE-754 `f16`.
//!
//! `match_f16_load` runs a two-stage total decision procedure over the
//! single-input pure `u16 -> f32` RVSDG cone:
//! 1. 16-probe fast reject (`< 1 us` on non-f16 cones),
//! 2. Exhaustive `0u16..=u16::MAX` (`65,536` inputs) equivalence check against
//!    `f16_to_f32_bits_ref` (exact IEEE-754 bit match on finite/zero/subnormal/inf
//!    and NaN-to-NaN preservation).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{ElemTy, Function, NodeId, Op, RegionId, RegionKind};

use super::const_eval::{const_eval_i64, unwrap_cast_only, unwrap_idx_and_cast};
use super::types::IvSpec;

struct StampMemo {
    stamp: u32,
    slots: Vec<(u32, i64)>,
}

impl StampMemo {
    fn new(num_nodes: usize) -> Self {
        Self {
            stamp: 1,
            slots: vec![(0, 0); num_nodes],
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.slots.fill((0, 0));
            self.stamp = 1;
        }
    }

    #[inline]
    fn get(&self, nid: NodeId) -> Option<i64> {
        self.slots
            .get(nid)
            .and_then(|&(s, v)| (s == self.stamp).then_some(v))
    }

    #[inline]
    fn insert(&mut self, nid: NodeId, val: i64) {
        if let Some(slot) = self.slots.get_mut(nid) {
            *slot = (self.stamp, val);
        }
    }
}

fn resolve_region_arg_input(func: &Function, region: RegionId, index: usize) -> Option<NodeId> {
    match func.regions.get(region)?.kind {
        RegionKind::ThetaBody { theta_node } => {
            if let Op::Theta { inputs, .. } = &func.nodes.get(theta_node)?.op {
                inputs.get(index).copied()
            } else {
                None
            }
        }
        RegionKind::GammaBranch { gamma_node, .. } => {
            if let Op::Gamma { inputs, .. } = &func.nodes.get(gamma_node)?.op {
                inputs.get(index).copied()
            } else {
                None
            }
        }
        _ => None,
    }
}

fn resolve_pure_const_i64(func: &Function, mut nid: NodeId) -> Option<i64> {
    for _ in 0..8 {
        if let Some(c) = const_eval_i64(func, nid) {
            return Some(c);
        }
        if let Op::RegionArg { region, index } = func.nodes.get(nid)?.op
            && let Some(inp) = resolve_region_arg_input(func, region, index)
        {
            nid = inp;
        } else {
            return None;
        }
    }
    const_eval_i64(func, nid)
}

pub(super) fn match_bf16_load(func: &Function, iv: &IvSpec, nid: NodeId) -> Option<u8> {
    let Op::Cast {
        val,
        to: ElemTy::F32,
        signed: false,
    } = func.nodes.get(nid)?.op
    else {
        return None;
    };
    let shifted = unwrap_cast_only(func, val);
    let Op::Shl(lhs, rhs) = func.nodes.get(shifted)?.op else {
        return None;
    };
    if resolve_pure_const_i64(func, rhs) != Some(16) {
        return None;
    }
    let load_node = unwrap_cast_only(func, lhs);
    let Op::Load { buf, idx, .. } = func.nodes.get(load_node)?.op else {
        return None;
    };
    if func.bufs.get(usize::from(buf)).map(|b| b.elem_ty) != Some(ElemTy::U16) {
        return None;
    }
    let idx_core = unwrap_idx_and_cast(func, idx);
    (idx_core == iv.tb_i || iv.extra_iv_slots.iter().any(|&(_, tb)| idx_core == tb)).then_some(buf)
}

fn f16_to_f32_bits_ref(h: u16) -> u32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let norm_mant = (mant << shift) & 0x03FF;
            let norm_exp = 127 - 14 - shift;
            sign | (norm_exp << 23) | (norm_mant << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    }
}

fn find_unique_u16_load_in_cone(
    func: &Function,
    iv: &IvSpec,
    root: NodeId,
    bound_regions: &mut BTreeSet<RegionId>,
    seen: &mut BTreeSet<NodeId>,
    target_buf: &mut Option<u8>,
) -> Option<()> {
    if seen.len() >= 192 {
        return None;
    }
    if !seen.insert(root) {
        return Some(());
    }
    let node = func.nodes.get(root)?;
    match &node.op {
        Op::Load { buf, idx, .. } => {
            if func.bufs.get(usize::from(*buf)).map(|b| b.elem_ty) != Some(ElemTy::U16) {
                return None;
            }
            let idx_core = unwrap_idx_and_cast(func, *idx);
            if idx_core != iv.tb_i && !iv.extra_iv_slots.iter().any(|&(_, tb)| idx_core == tb) {
                return None;
            }
            if let Some(prev) = *target_buf
                && prev != *buf
            {
                return None;
            }
            *target_buf = Some(*buf);
            Some(())
        }
        Op::RegionArg { region, index } => {
            if bound_regions.contains(region) {
                return Some(());
            }
            let inp = resolve_region_arg_input(func, *region, *index)?;
            find_unique_u16_load_in_cone(func, iv, inp, bound_regions, seen, target_buf)
        }
        Op::Project { owner, index } => {
            let Op::Gamma {
                pred,
                inputs,
                branches,
                ..
            } = &func.nodes.get(*owner)?.op
            else {
                return None;
            };
            if branches.len() != 2 {
                return None;
            }
            find_unique_u16_load_in_cone(func, iv, *pred, bound_regions, seen, target_buf)?;
            for &inp in inputs {
                if !func.nodes.get(inp)?.ty.is_mem_token() {
                    find_unique_u16_load_in_cone(func, iv, inp, bound_regions, seen, target_buf)?;
                }
            }
            for &br in branches {
                let inserted = bound_regions.insert(br);
                let res = *func.regions.get(br)?.results.get(*index)?;
                let ok =
                    find_unique_u16_load_in_cone(func, iv, res, bound_regions, seen, target_buf);
                if inserted {
                    bound_regions.remove(&br);
                }
                ok?;
            }
            Some(())
        }
        Op::ConstInt(_) | Op::ConstF32(_) | Op::ConstF64(_) => Some(()),
        Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::Shl(a, b)
        | Op::Shr(a, b)
        | Op::Ushr(a, b)
        | Op::BitAnd(a, b)
        | Op::BitOr(a, b)
        | Op::BitXor(a, b)
        | Op::Min(a, b)
        | Op::Max(a, b)
        | Op::Cmp(_, a, b) => {
            find_unique_u16_load_in_cone(func, iv, *a, bound_regions, seen, target_buf)?;
            find_unique_u16_load_in_cone(func, iv, *b, bound_regions, seen, target_buf)
        }
        Op::BitNot(a)
        | Op::Neg(a)
        | Op::Popcnt(a)
        | Op::Tzcnt(a)
        | Op::Lzcnt(a)
        | Op::Abs(a)
        | Op::Cast { val: a, .. }
        | Op::Broadcast { val: a, lanes: 1 } => {
            find_unique_u16_load_in_cone(func, iv, *a, bound_regions, seen, target_buf)
        }
        Op::Select { cond, t_val, f_val } => {
            find_unique_u16_load_in_cone(func, iv, *cond, bound_regions, seen, target_buf)?;
            find_unique_u16_load_in_cone(func, iv, *t_val, bound_regions, seen, target_buf)?;
            find_unique_u16_load_in_cone(func, iv, *f_val, bound_regions, seen, target_buf)
        }
        _ => None,
    }
}

fn eval_u16_cone_node(
    func: &Function,
    nid: NodeId,
    h: u16,
    gamma_env: &BTreeMap<(RegionId, usize), i64>,
    memo: &mut StampMemo,
    depth: usize,
) -> Option<i64> {
    if depth > 128 {
        return None;
    }
    if gamma_env.is_empty()
        && let Some(cached) = memo.get(nid)
    {
        return Some(cached);
    }
    let node = func.nodes.get(nid)?;
    let out = match &node.op {
        Op::ConstInt(c) => *c,
        Op::ConstF32(b) => i64::from(*b),
        Op::ConstF64(b) => *b as i64,
        Op::Load { .. } => i64::from(h),
        Op::RegionArg { region, index } => {
            if let Some(&v) = gamma_env.get(&(*region, *index)) {
                v
            } else {
                let inp = resolve_region_arg_input(func, *region, *index)?;
                eval_u16_cone_node(func, inp, h, gamma_env, memo, depth + 1)?
            }
        }
        Op::Broadcast { val, lanes: 1 } => {
            eval_u16_cone_node(func, *val, h, gamma_env, memo, depth + 1)?
        }
        Op::Add(a, b) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            let y = eval_u16_cone_node(func, *b, h, gamma_env, memo, depth + 1)?;
            match node.ty {
                ElemTy::F32 => {
                    i64::from((f32::from_bits(x as u32) + f32::from_bits(y as u32)).to_bits())
                }
                ElemTy::F64 => {
                    (f64::from_bits(x as u64) + f64::from_bits(y as u64)).to_bits() as i64
                }
                _ => node.ty.cast_i64(x.wrapping_add(y)),
            }
        }
        Op::Sub(a, b) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            let y = eval_u16_cone_node(func, *b, h, gamma_env, memo, depth + 1)?;
            match node.ty {
                ElemTy::F32 => {
                    i64::from((f32::from_bits(x as u32) - f32::from_bits(y as u32)).to_bits())
                }
                ElemTy::F64 => {
                    (f64::from_bits(x as u64) - f64::from_bits(y as u64)).to_bits() as i64
                }
                _ => node.ty.cast_i64(x.wrapping_sub(y)),
            }
        }
        Op::Mul(a, b) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            let y = eval_u16_cone_node(func, *b, h, gamma_env, memo, depth + 1)?;
            match node.ty {
                ElemTy::F32 => {
                    i64::from((f32::from_bits(x as u32) * f32::from_bits(y as u32)).to_bits())
                }
                ElemTy::F64 => {
                    (f64::from_bits(x as u64) * f64::from_bits(y as u64)).to_bits() as i64
                }
                _ => node.ty.cast_i64(x.wrapping_mul(y)),
            }
        }
        Op::Shl(a, b) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            let s = eval_u16_cone_node(func, *b, h, gamma_env, memo, depth + 1)?;
            let w = u32::from(node.ty.bits().max(1));
            let su = u32::try_from(s).ok().filter(|&v| v < w)?;
            node.ty.cast_i64(x.wrapping_shl(su))
        }
        Op::Shr(a, b) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            let s = eval_u16_cone_node(func, *b, h, gamma_env, memo, depth + 1)?;
            let w = u32::from(node.ty.bits().max(1));
            let su = u32::try_from(s).ok().filter(|&v| v < w)?;
            node.ty.cast_i64(x.wrapping_shr(su))
        }
        Op::Ushr(a, b) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            let s = eval_u16_cone_node(func, *b, h, gamma_env, memo, depth + 1)?;
            let w = u32::from(node.ty.bits().max(1));
            let su = u32::try_from(s).ok().filter(|&v| v < w)?;
            let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
            node.ty
                .cast_i64((((x as u64) & mask).wrapping_shr(su)) as i64)
        }
        Op::BitAnd(a, b) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            let y = eval_u16_cone_node(func, *b, h, gamma_env, memo, depth + 1)?;
            node.ty.cast_i64(x & y)
        }
        Op::BitOr(a, b) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            let y = eval_u16_cone_node(func, *b, h, gamma_env, memo, depth + 1)?;
            node.ty.cast_i64(x | y)
        }
        Op::BitXor(a, b) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            let y = eval_u16_cone_node(func, *b, h, gamma_env, memo, depth + 1)?;
            node.ty.cast_i64(x ^ y)
        }
        Op::BitNot(a) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            node.ty.cast_i64(!x)
        }
        Op::Neg(a) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            match node.ty {
                ElemTy::F32 => i64::from((-f32::from_bits(x as u32)).to_bits()),
                ElemTy::F64 => (-f64::from_bits(x as u64)).to_bits() as i64,
                _ => node.ty.cast_i64(x.wrapping_neg()),
            }
        }
        Op::Popcnt(a) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            i64::from((x as u64).count_ones())
        }
        Op::Tzcnt(a) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            i64::from((x as u64).trailing_zeros())
        }
        Op::Lzcnt(a) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            i64::from((x as u64).leading_zeros())
        }
        Op::Abs(a) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            match node.ty {
                ElemTy::F32 => i64::from(f32::from_bits(x as u32).abs().to_bits()),
                ElemTy::F64 => f64::from_bits(x as u64).abs().to_bits() as i64,
                _ => node.ty.cast_i64(x.wrapping_abs()),
            }
        }
        Op::Min(a, b) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            let y = eval_u16_cone_node(func, *b, h, gamma_env, memo, depth + 1)?;
            node.ty.cast_i128(
                node.ty
                    .cast_i128(i128::from(x))
                    .min(node.ty.cast_i128(i128::from(y))),
            ) as i64
        }
        Op::Max(a, b) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            let y = eval_u16_cone_node(func, *b, h, gamma_env, memo, depth + 1)?;
            node.ty.cast_i128(
                node.ty
                    .cast_i128(i128::from(x))
                    .max(node.ty.cast_i128(i128::from(y))),
            ) as i64
        }
        Op::Cmp(k, a, b) => {
            let x = eval_u16_cone_node(func, *a, h, gamma_env, memo, depth + 1)?;
            let y = eval_u16_cone_node(func, *b, h, gamma_env, memo, depth + 1)?;
            i64::from(k.eval(x, y))
        }
        Op::Select { cond, t_val, f_val } => {
            let c = eval_u16_cone_node(func, *cond, h, gamma_env, memo, depth + 1)?;
            let chosen = if c != 0 { *t_val } else { *f_val };
            eval_u16_cone_node(func, chosen, h, gamma_env, memo, depth + 1)?
        }
        Op::Project { owner, index } => {
            let Op::Gamma {
                pred,
                inputs,
                branches,
                ..
            } = &func.nodes.get(*owner)?.op
            else {
                return None;
            };
            let p = eval_u16_cone_node(func, *pred, h, gamma_env, memo, depth + 1)?;
            let br = if p != 0 { branches[1] } else { branches[0] };
            let mut inner_env = gamma_env.clone();
            for (i, &inp) in inputs.iter().enumerate() {
                if !func.nodes.get(inp)?.ty.is_mem_token() {
                    let val = eval_u16_cone_node(func, inp, h, gamma_env, memo, depth + 1)?;
                    inner_env.insert((br, i), val);
                }
            }
            let res = *func.regions.get(br)?.results.get(*index)?;
            eval_u16_cone_node(func, res, h, &inner_env, memo, depth + 1)?
        }
        Op::Cast { val, to, signed } => {
            let x = eval_u16_cone_node(func, *val, h, gamma_env, memo, depth + 1)?;
            let from = func.nodes.get(*val)?.ty;
            if from.is_int() && *to == ElemTy::F32 {
                if from == ElemTy::U32 && !*signed {
                    to.cast_i64(x)
                } else {
                    let iv = from.cast_i128(i128::from(x));
                    let f = if *signed {
                        (iv as i64) as f32
                    } else {
                        (iv as u64) as f32
                    };
                    i64::from(f.to_bits())
                }
            } else if from.is_int() && *to == ElemTy::F64 {
                if from == ElemTy::U64 && !*signed {
                    to.cast_i64(x)
                } else {
                    let iv = from.cast_i128(i128::from(x));
                    let f = if *signed {
                        (iv as i64) as f64
                    } else {
                        (iv as u64) as f64
                    };
                    f.to_bits() as i64
                }
            } else if from == ElemTy::F32 && *to == ElemTy::F64 {
                (f32::from_bits(x as u32) as f64).to_bits() as i64
            } else if from == ElemTy::F64 && *to == ElemTy::F32 {
                i64::from((f64::from_bits(x as u64) as f32).to_bits())
            } else {
                to.cast_i64(x)
            }
        }
        _ => return None,
    };
    if gamma_env.is_empty() {
        memo.insert(nid, out);
    }
    Some(out)
}

#[inline]
fn check_f16_probe(
    func: &Function,
    nid: NodeId,
    h: u16,
    empty_env: &BTreeMap<(RegionId, usize), i64>,
    memo: &mut StampMemo,
) -> bool {
    memo.reset();
    let Some(got) = eval_u16_cone_node(func, nid, h, empty_env, memo, 0) else {
        return false;
    };
    let got_u32 = got as u32;
    let is_nan_in = (h & 0x7FFF) > 0x7C00;
    if is_nan_in {
        (got_u32 & 0x7F80_0000) == 0x7F80_0000 && (got_u32 & 0x007F_FFFF) != 0
    } else {
        got_u32 == f16_to_f32_bits_ref(h)
    }
}

pub(super) fn match_f16_load(func: &Function, iv: &IvSpec, nid: NodeId) -> Option<u8> {
    if func.nodes.get(nid)?.ty != ElemTy::F32 {
        return None;
    }
    let mut bound_regions = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut target_buf = None;
    find_unique_u16_load_in_cone(
        func,
        iv,
        nid,
        &mut bound_regions,
        &mut seen,
        &mut target_buf,
    )?;
    let buf = target_buf?;

    let empty_env = BTreeMap::new();
    let mut memo = StampMemo::new(func.nodes.len());

    // Stage 1: 16-probe fast reject (< 1 us on non-f16 cones).
    const FAST_PROBES: [u16; 16] = [
        0x0000, 0x8000, 0x3C00, 0xBC00, 0x0001, 0x0002, 0x0200, 0x03FF, 0x0400, 0x3555, 0xBE00,
        0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00,
    ];
    for h in FAST_PROBES {
        if !check_f16_probe(func, nid, h, &empty_env, &mut memo) {
            return None;
        }
    }

    // Stage 2: Exhaustive verification across all 65,536 u16 bit patterns.
    for h in 0u16..=u16::MAX {
        if !check_f16_probe(func, nid, h, &empty_env, &mut memo) {
            return None;
        }
    }
    Some(buf)
}
