//! Pure constant-table lowering for MIR `ConstAlloc` and `ConstBytes` operands.

use super::FnEmit;
use crate::ir::host_effect::fnv1a_u16;
use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind};

use super::super::MirTy;
use super::MirVal;
use crate::fe::kernel_fe::shared::coerce_node;

pub(in crate::fe::mir_bridge) fn elem_byte_size(elem: ElemTy) -> Option<usize> {
    match elem {
        ElemTy::Bool | ElemTy::I8 | ElemTy::U8 => Some(1),
        ElemTy::I16 | ElemTy::U16 => Some(2),
        ElemTy::I32 | ElemTy::U32 | ElemTy::F32 => Some(4),
        ElemTy::I64 | ElemTy::U64 | ElemTy::F64 => Some(8),
        ElemTy::Ptr | ElemTy::MemToken => None,
    }
}

pub(in crate::fe::mir_bridge) fn encode_le_scalar(
    val: i128,
    elem: ElemTy,
    out: &mut Vec<u8>,
) -> bool {
    match elem {
        ElemTy::Bool => out.push(u8::from(val != 0)),
        ElemTy::U8 => out.push(val as u8),
        ElemTy::I8 => out.push((val as i8) as u8),
        ElemTy::U16 => out.extend_from_slice(&(val as u16).to_le_bytes()),
        ElemTy::I16 => out.extend_from_slice(&(val as i16).to_le_bytes()),
        ElemTy::U32 => out.extend_from_slice(&(val as u32).to_le_bytes()),
        ElemTy::I32 => out.extend_from_slice(&(val as i32).to_le_bytes()),
        ElemTy::U64 => out.extend_from_slice(&(val as u64).to_le_bytes()),
        ElemTy::I64 => out.extend_from_slice(&(val as i64).to_le_bytes()),
        ElemTy::F32 | ElemTy::F64 | ElemTy::Ptr | ElemTy::MemToken => return false,
    }
    true
}

const MAX_CONST_TABLE_U64_WORDS: usize = 16;
pub(in crate::fe::mir_bridge) const RANGE_INCLUSIVE_SENTINEL_LEN: usize = usize::MAX;

pub(super) fn supports_const_table_get(elem: ElemTy, len: usize, byte_len: usize) -> bool {
    if elem.is_float() || elem == ElemTy::Ptr || elem == ElemTy::MemToken {
        return false;
    }
    let Some(sz) = elem_byte_size(elem) else {
        return false;
    };
    if len.checked_mul(sz) != Some(byte_len) {
        return false;
    }
    if elem == ElemTy::Bool {
        return len <= MAX_CONST_TABLE_U64_WORDS * 64;
    }
    let elems_per_word = 8 / sz;
    len <= MAX_CONST_TABLE_U64_WORDS * elems_per_word
}

pub(in crate::fe::mir_bridge) fn decode_le_scalar(
    bytes: &[u8],
    idx: usize,
    elem: ElemTy,
) -> Option<i64> {
    let sz = elem_byte_size(elem)?;
    let s = bytes.get(idx.checked_mul(sz)?..idx.checked_add(1)?.checked_mul(sz)?)?;
    match elem {
        ElemTy::Bool => Some(i64::from(s[0] != 0)),
        ElemTy::U8 => Some(i64::from(s[0])),
        ElemTy::I8 => Some(i64::from(s[0] as i8)),
        ElemTy::U16 => Some(i64::from(u16::from_le_bytes([s[0], s[1]]))),
        ElemTy::I16 => Some(i64::from(i16::from_le_bytes([s[0], s[1]]))),
        ElemTy::U32 => Some(i64::from(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))),
        ElemTy::I32 => Some(i64::from(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))),
        ElemTy::U64 => {
            Some(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as i64)
        }
        ElemTy::I64 => Some(i64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ])),
        ElemTy::F32 | ElemTy::F64 | ElemTy::Ptr | ElemTy::MemToken => None,
    }
}

pub(super) fn eval_const_table_alloc(
    func: &mut Function,
    region: RegionId,
    ty: &MirTy,
    bytes: &[u8],
) -> Option<MirVal> {
    match ty {
        MirTy::Ref(_, elem, len, _) => {
            let sz = elem_byte_size(*elem)?;
            if *elem == ElemTy::F32 || bytes.len() % sz != 0 {
                return None;
            }
            let actual_len = bytes.len() / sz;
            if len.is_some_and(|l| l != actual_len) {
                return None;
            }
            Some(MirVal::ConstTable(*elem, actual_len, bytes.to_vec()))
        }
        MirTy::PtrTo(false, inner) => match inner.as_ref() {
            MirTy::Scalar(e) => {
                let sz = elem_byte_size(*e)?;
                if bytes.len() != sz {
                    return None;
                }
                if *e == ElemTy::F32 {
                    let bits = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    let nid = func.op(region, ElemTy::F32, Op::ConstF32(bits));
                    return Some(MirVal::BorrowedScalar(nid, ElemTy::F32));
                }
                if *e == ElemTy::F64 {
                    let bits = u64::from_le_bytes([
                        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6],
                        bytes[7],
                    ]);
                    let nid = func.op(region, ElemTy::F64, Op::ConstF64(bits));
                    return Some(MirVal::BorrowedScalar(nid, ElemTy::F64));
                }
                let val = decode_le_scalar(bytes, 0, *e)?;
                let nid = func.ci(region, *e, val);
                Some(MirVal::BorrowedScalar(nid, *e))
            }
            MirTy::Opaque => Some(MirVal::ConstTable(ElemTy::U8, bytes.len(), bytes.to_vec())),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn eval_const_table_index(
    func: &mut Function,
    region: RegionId,
    elem: ElemTy,
    len: usize,
    bytes: &[u8],
    idx_node: NodeId,
) -> Option<MirVal> {
    if len == 0 || elem.is_float() || elem == ElemTy::Ptr || elem == ElemTy::MemToken {
        return None;
    }
    let sz = elem_byte_size(elem)?;
    if bytes.len() != len.checked_mul(sz)? {
        return None;
    }
    if let Op::ConstInt(c) = func.nodes[idx_node].op
        && c >= 0
        && (c as usize) < len
    {
        let val = decode_le_scalar(bytes, c as usize, elem)?;
        let nid = func.ci(region, elem, val);
        return Some(MirVal::Scalar(nid, elem));
    }

    let idx_u64 = coerce_node(func, region, idx_node, ElemTy::U64);
    let len_node = func.ci(region, ElemTy::U64, len as i64);
    let checked = func.op(
        region,
        ElemTy::U64,
        Op::BoundsCheck {
            idx: idx_u64,
            len: len_node,
        },
    );

    if elem == ElemTy::Bool && len <= MAX_CONST_TABLE_U64_WORDS * 64 {
        let n_words = len.div_ceil(64);
        let mut words = [0u64; MAX_CONST_TABLE_U64_WORDS];
        for (i, &b) in bytes.iter().enumerate() {
            if b != 0 {
                words[i / 64] |= 1u64 << (i % 64);
            }
        }
        let word = if n_words == 1 {
            func.ci(region, ElemTy::U64, words[0] as i64)
        } else {
            let six = func.ci(region, ElemTy::U64, 6);
            let word_idx = func.op(region, ElemTy::U64, Op::Ushr(checked, six));
            select_u64_words(func, region, word_idx, &words[..n_words])
        };
        let mask63 = func.ci(region, ElemTy::U64, 63);
        let bit_idx = func.op(region, ElemTy::U64, Op::BitAnd(checked, mask63));
        let shifted = func.op(region, ElemTy::U64, Op::Ushr(word, bit_idx));
        let one = func.ci(region, ElemTy::U64, 1);
        let bit = func.op(region, ElemTy::U64, Op::BitAnd(shifted, one));
        let zero = func.ci(region, ElemTy::U64, 0);
        let res = func.cmp(region, CmpKind::Ne, bit, zero);
        return Some(MirVal::Scalar(res, ElemTy::Bool));
    }

    if supports_const_table_get(elem, len, bytes.len()) {
        let elems_per_word = 8 / sz;
        let word_shift = elems_per_word.trailing_zeros();
        let lane_mask = elems_per_word - 1;
        let bit_shift_mul = (sz * 8).trailing_zeros();
        let n_words = len.div_ceil(elems_per_word);
        let mut words = vec![0u64; n_words];
        for (i, chunk) in bytes.chunks_exact(sz).enumerate() {
            let mut raw = 0u64;
            for (b_idx, &byte) in chunk.iter().enumerate() {
                raw |= u64::from(byte) << (b_idx * 8);
            }
            words[i >> word_shift] |= raw << ((i & lane_mask) << bit_shift_mul);
        }
        let word = if n_words == 1 {
            func.ci(region, ElemTy::U64, words[0] as i64)
        } else {
            let word_idx = if word_shift == 0 {
                checked
            } else {
                let sh = func.ci(region, ElemTy::U64, i64::from(word_shift));
                func.op(region, ElemTy::U64, Op::Ushr(checked, sh))
            };
            select_u64_words(func, region, word_idx, &words)
        };
        if sz == 8 {
            let res = coerce_node(func, region, word, elem);
            return Some(MirVal::Scalar(res, elem));
        }
        let lane_mask_node = func.ci(region, ElemTy::U64, lane_mask as i64);
        let lane_idx = func.op(region, ElemTy::U64, Op::BitAnd(checked, lane_mask_node));
        let bit_mul = func.ci(region, ElemTy::U64, i64::from(bit_shift_mul));
        let bit_shift = func.op(region, ElemTy::U64, Op::Shl(lane_idx, bit_mul));
        let shifted = func.op(region, ElemTy::U64, Op::Ushr(word, bit_shift));
        let elem_mask = func.ci(region, ElemTy::U64, ((1u64 << (sz * 8)) - 1) as i64);
        let val_u64 = func.op(region, ElemTy::U64, Op::BitAnd(shifted, elem_mask));
        let res = coerce_node(func, region, val_u64, elem);
        return Some(MirVal::Scalar(res, elem));
    }

    None
}

pub(super) fn emit_checked_const_table_get(
    func: &mut Function,
    region: RegionId,
    elem: ElemTy,
    len: usize,
    bytes: &[u8],
    idx_node: NodeId,
) -> Option<(NodeId, NodeId)> {
    if elem.is_float() || elem == ElemTy::Ptr || elem == ElemTy::MemToken {
        return None;
    }
    let sz = elem_byte_size(elem)?;
    if bytes.len() != len.checked_mul(sz)? {
        return None;
    }
    if len == 0 {
        let in_b = func.ci(region, ElemTy::Bool, 0);
        let z = func.ci(region, elem, 0);
        return Some((in_b, z));
    }
    if let Op::ConstInt(c) = func.nodes[idx_node].op {
        if c >= 0 && (c as usize) < len {
            let val = decode_le_scalar(bytes, c as usize, elem)?;
            let in_b = func.ci(region, ElemTy::Bool, 1);
            let v = func.ci(region, elem, val);
            return Some((in_b, v));
        }
        let in_b = func.ci(region, ElemTy::Bool, 0);
        let z = func.ci(region, elem, 0);
        return Some((in_b, z));
    }
    if !supports_const_table_get(elem, len, bytes.len()) {
        return None;
    }

    let idx_u64 = coerce_node(func, region, idx_node, ElemTy::U64);
    let len_node = func.ci(region, ElemTy::U64, len as i64);
    let in_bounds = func.cmp(region, CmpKind::Ult, idx_u64, len_node);
    let br0 = func.new_region(
        region,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let br1 = func.new_region(
        region,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let _i0 = func.add_region_arg(br0, ElemTy::U64, None);
    let z0 = func.ci(br0, elem, 0);
    func.set_results(br0, vec![z0]);

    let i1 = func.add_region_arg(br1, ElemTy::U64, None);
    let Some(MirVal::Scalar(v1, _)) = eval_const_table_index(func, br1, elem, len, bytes, i1)
    else {
        return None;
    };
    func.set_results(br1, vec![v1]);

    let g = func.op(
        region,
        elem,
        Op::Gamma {
            pred: in_bounds,
            inputs: vec![idx_u64],
            branches: vec![br0, br1],
            output_tys: vec![elem],
        },
    );
    let out_v = func.op(region, elem, Op::Project { owner: g, index: 0 });
    Some((in_bounds, out_v))
}

fn select_u64_words(
    func: &mut Function,
    region: RegionId,
    word_idx: NodeId,
    words: &[u64],
) -> NodeId {
    select_u64_words_range(func, region, word_idx, words, 0)
}

fn select_u64_words_range(
    func: &mut Function,
    region: RegionId,
    word_idx: NodeId,
    words: &[u64],
    base: usize,
) -> NodeId {
    if words.len() == 1 {
        return func.ci(region, ElemTy::U64, words[0] as i64);
    }
    let mid = words.len() / 2;
    let t_val = select_u64_words_range(func, region, word_idx, &words[..mid], base);
    let f_val = select_u64_words_range(func, region, word_idx, &words[mid..], base + mid);
    let split = func.ci(region, ElemTy::U64, (base + mid) as i64);
    let cond = func.cmp(region, CmpKind::Ult, word_idx, split);
    func.op(region, ElemTy::U64, Op::Select { cond, t_val, f_val })
}

pub(super) fn const_table_host_args(
    func: &mut Function,
    region: RegionId,
    len: usize,
    bytes: &[u8],
) -> [NodeId; 2] {
    let mut h = 0x811c_9dc5u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    let tag_mix = u64::from(fnv1a_u16("const_table"));
    let len_node = func.ci(region, ElemTy::U64, len as i64);
    let hash_node = func.ci(region, ElemTy::U64, (h ^ tag_mix) as i64);
    [len_node, hash_node]
}
