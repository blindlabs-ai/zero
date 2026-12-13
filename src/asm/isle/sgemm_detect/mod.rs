//! Triple-nested `ElemTy::F32` SGEMM `Op::Theta` detector (`NN` `A * B` and `NT` `A * B^T`).

mod ir_build;
mod matchers;

use crate::ir::{ElemTy, Function, NodeId, Op, RegionId};

use matchers::{
    LoopVar, VarEnv, classify_var, find_single_theta, match_counted_theta, match_linear_idx,
    resolve_const_in_hdr, resolve_dim_in_root, unwrap_cast,
};

pub use ir_build::{build_sgemm_f32_const_ir, build_sgemm_f32_nt_const_ir};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::asm::isle) enum DimRef {
    Const(i64),
    Root(NodeId),
}

pub(in crate::asm::isle) struct SgemmSpec {
    pub(in crate::asm::isle) a_buf: u8,
    pub(in crate::asm::isle) b_buf: u8,
    pub(in crate::asm::isle) c_buf: u8,
    pub(in crate::asm::isle) b_transposed: bool,
    pub(in crate::asm::isle) m_dim: DimRef,
    pub(in crate::asm::isle) n_dim: DimRef,
    pub(in crate::asm::isle) k_dim: DimRef,
    pub(in crate::asm::isle) root_region: RegionId,
    pub(in crate::asm::isle) k_body: RegionId,
    pub(in crate::asm::isle) a_load_node: NodeId,
    pub(in crate::asm::isle) b_load_node: NodeId,
    pub(in crate::asm::isle) fma_node: NodeId,
    pub(in crate::asm::isle) c_store_node: NodeId,
}

pub(in crate::asm::isle) fn detect_sgemm(func: &Function) -> Option<SgemmSpec> {
    let root_id = func.root_region;
    let i_theta = find_single_theta(func, root_id)?;
    let root_const = |nid: NodeId| match func.nodes[unwrap_cast(func, nid)].op {
        Op::ConstInt(c) => Some(c),
        _ => None,
    };
    let i_hdr = match_counted_theta(func, i_theta, &root_const)?;
    let m_dim = resolve_dim_in_root(func, i_hdr.bound)?;
    if func.regions[i_hdr.body]
        .nodes
        .iter()
        .any(|&n| matches!(func.nodes[n].op, Op::Store { .. }))
    {
        return None;
    }

    let j_theta = find_single_theta(func, i_hdr.body)?;
    let i_const = |nid| resolve_const_in_hdr(func, &i_hdr, &root_const, nid);
    let j_hdr = match_counted_theta(func, j_theta, &i_const)?;
    let env_j = VarEnv {
        func,
        i_hdr: &i_hdr,
        j_hdr: &j_hdr,
        k_hdr: None,
    };
    let LoopVar::Dim(n_dim) = classify_var(&env_j, j_hdr.bound)? else {
        return None;
    };

    let k_theta = find_single_theta(func, j_hdr.body)?;
    let mut c_stores = Vec::new();
    for &bn in &func.regions[j_hdr.body].nodes {
        if let Op::Store { buf, idx, val, .. } = func.nodes[bn].op {
            c_stores.push((bn, buf, idx, val));
        }
    }
    if c_stores.len() != 1 {
        return None;
    }
    let (c_store_node, c_buf, c_idx, c_val) = c_stores[0];
    if !match_linear_idx(&env_j, c_idx, LoopVar::I, n_dim, LoopVar::J) {
        return None;
    }
    let Op::Project {
        owner,
        index: acc_idx,
    } = func.nodes[unwrap_cast(func, c_val)].op
    else {
        return None;
    };
    if owner != k_theta {
        return None;
    }

    let j_const = |nid| resolve_const_in_hdr(func, &j_hdr, &i_const, nid);
    let k_hdr = match_counted_theta(func, k_theta, &j_const)?;
    let env_k = VarEnv {
        func,
        i_hdr: &i_hdr,
        j_hdr: &j_hdr,
        k_hdr: Some(&k_hdr),
    };
    let LoopVar::Dim(k_dim) = classify_var(&env_k, k_hdr.bound)? else {
        return None;
    };

    let k_reg = &func.regions[k_hdr.body];
    if k_reg.nodes.iter().any(|&bn| {
        matches!(
            func.nodes[bn].op,
            Op::Gamma { .. } | Op::Theta { .. } | Op::Store { .. } | Op::Div(..) | Op::Rem(..)
        )
    }) {
        return None;
    }
    let non_mem_mut: Vec<usize> = (0..k_hdr.inputs.len())
        .filter(|&s| {
            s != k_hdr.var_slot
                && Some(s) != k_hdr.lim_slot
                && !func.nodes[k_reg.arguments[s]].ty.is_mem_token()
                && k_reg.results[s + 1] != k_reg.arguments[s]
        })
        .collect();
    if non_mem_mut.as_slice() != [acc_idx] {
        return None;
    }
    let tb_acc = k_reg.arguments[acc_idx];
    if func.nodes[tb_acc].ty != ElemTy::F32
        || !matches!(
            func.nodes[unwrap_cast(func, k_hdr.inputs[acc_idx])].op,
            Op::ConstF32(0) | Op::ConstInt(0)
        )
    {
        return None;
    }
    let next_acc = unwrap_cast(func, k_reg.results[acc_idx + 1]);
    let (lhs_p, rhs_p) = match func.nodes[next_acc].op {
        Op::Fma(a, b, c) if unwrap_cast(func, c) == tb_acc => (a, b),
        Op::Add(x, y) if unwrap_cast(func, x) == tb_acc => {
            match func.nodes[unwrap_cast(func, y)].op {
                Op::Mul(a, b) => (a, b),
                _ => return None,
            }
        }
        Op::Add(x, y) if unwrap_cast(func, y) == tb_acc => {
            match func.nodes[unwrap_cast(func, x)].op {
                Op::Mul(a, b) => (a, b),
                _ => return None,
            }
        }
        _ => return None,
    };

    let (lu, ru) = (unwrap_cast(func, lhs_p), unwrap_cast(func, rhs_p));
    let (
        Op::Load {
            buf: b0, idx: i0, ..
        },
        Op::Load {
            buf: b1, idx: i1, ..
        },
    ) = (&func.nodes[lu].op, &func.nodes[ru].op)
    else {
        return None;
    };
    let is_a = |buf: u8, idx: NodeId| {
        buf != c_buf && match_linear_idx(&env_k, idx, LoopVar::I, k_dim, LoopVar::K)
    };
    let is_b_nn = |buf: u8, idx: NodeId| {
        buf != c_buf && match_linear_idx(&env_k, idx, LoopVar::K, n_dim, LoopVar::J)
    };
    let is_b_nt = |buf: u8, idx: NodeId| {
        buf != c_buf && match_linear_idx(&env_k, idx, LoopVar::J, k_dim, LoopVar::K)
    };
    let (a_buf, a_load_node, b_buf, b_load_node, b_transposed) =
        if is_a(*b0, *i0) && is_b_nn(*b1, *i1) {
            (*b0, lu, *b1, ru, false)
        } else if is_a(*b1, *i1) && is_b_nn(*b0, *i0) {
            (*b1, ru, *b0, lu, false)
        } else if is_a(*b0, *i0) && is_b_nt(*b1, *i1) {
            (*b0, lu, *b1, ru, true)
        } else if is_a(*b1, *i1) && is_b_nt(*b0, *i0) {
            (*b1, ru, *b0, lu, true)
        } else {
            return None;
        };

    Some(SgemmSpec {
        a_buf,
        b_buf,
        c_buf,
        b_transposed,
        m_dim,
        n_dim,
        k_dim,
        root_region: root_id,
        k_body: k_hdr.body,
        a_load_node,
        b_load_node,
        fma_node: next_acc,
        c_store_node,
    })
}
