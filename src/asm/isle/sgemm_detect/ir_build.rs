//! Canonical `NN` (`C = A * B`) and `NT` (`C = A * B^T`) SGEMM RVSDG builders.

use crate::ir::{
    BufAccess, BufDecl, CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind, ValueDomain,
};

type ScaleRowFn = fn(&mut Function, RegionId, NodeId, NodeId) -> NodeId;

fn scale_mul(f: &mut Function, reg: RegionId, row: NodeId, stride: NodeId) -> NodeId {
    f.push_node(reg, ElemTy::U64, Op::Mul(row, stride))
}

struct SgemmIrBuildOpts {
    name: String,
    dims: [i64; 3],
    static_lens: Option<[usize; 3]>,
    carry_dims: bool,
    scales: [ScaleRowFn; 3],
    commute_b_add: bool,
    b_transposed: bool,
}

fn push_theta(
    f: &mut Function,
    parent: RegionId,
    body: RegionId,
    inputs: Vec<NodeId>,
    output_tys: Vec<ElemTy>,
) -> NodeId {
    let op = Op::Theta {
        inputs,
        body,
        output_tys,
    };
    let th = f.push_node(parent, ElemTy::MemToken, op);
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    th
}

fn build_sgemm_const_ir_with_opts(opts: SgemmIrBuildOpts) -> (Function, [NodeId; 4]) {
    let mut f = Function::new(opts.name);
    for (idx, (id, name, access)) in [
        (0u8, "a", BufAccess::ReadOnly),
        (1u8, "b", BufAccess::ReadOnly),
        (2u8, "c", BufAccess::MutNoAlias),
    ]
    .into_iter()
    .enumerate()
    {
        f.add_buf(BufDecl {
            id,
            name: name.to_owned(),
            access,
            elem_ty: ElemTy::F32,
            lanes: 0,
            static_len: opts.static_lens.map(|l| l[idx]),
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: u16::from(id),
        });
    }

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let i0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c_m = f.push_node(r, ElemTy::U64, Op::ConstInt(opts.dims[0]));
    let c_n = f.push_node(r, ElemTy::U64, Op::ConstInt(opts.dims[1]));
    let c_k = f.push_node(r, ElemTy::U64, Op::ConstInt(opts.dims[2]));

    let i_body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let ib_mem = f.add_region_arg(i_body, ElemTy::MemToken, None);
    let ib_i = f.add_region_arg(i_body, ElemTy::U64, None);
    let (ib_m, ib_n, ib_k) = if opts.carry_dims {
        (
            f.add_region_arg(i_body, ElemTy::U64, None),
            f.add_region_arg(i_body, ElemTy::U64, None),
            f.add_region_arg(i_body, ElemTy::U64, None),
        )
    } else {
        (c_m, c_n, c_k)
    };
    let ib_j0 = f.push_node(i_body, ElemTy::U64, Op::ConstInt(0));
    let ib_c1 = f.push_node(i_body, ElemTy::U64, Op::ConstInt(1));

    let j_body = f.new_region(i_body, RegionKind::ThetaBody { theta_node: 0 });
    let jb_mem = f.add_region_arg(j_body, ElemTy::MemToken, None);
    let jb_j = f.add_region_arg(j_body, ElemTy::U64, None);
    let (jb_i, jb_n, jb_k) = if opts.carry_dims {
        (
            f.add_region_arg(j_body, ElemTy::U64, None),
            f.add_region_arg(j_body, ElemTy::U64, None),
            f.add_region_arg(j_body, ElemTy::U64, None),
        )
    } else {
        (ib_i, c_n, c_k)
    };
    let jb_k0 = f.push_node(j_body, ElemTy::U64, Op::ConstInt(0));
    let jb_acc0 = f.push_node(j_body, ElemTy::F32, Op::ConstF32(0));
    let jb_c1 = f.push_node(j_body, ElemTy::U64, Op::ConstInt(1));

    let k_body = f.new_region(j_body, RegionKind::ThetaBody { theta_node: 0 });
    let kb_mem = f.add_region_arg(k_body, ElemTy::MemToken, None);
    let kb_kk = f.add_region_arg(k_body, ElemTy::U64, None);
    let kb_acc = f.add_region_arg(k_body, ElemTy::F32, None);
    let (kb_i, kb_j, kb_n, kb_k) = if opts.carry_dims {
        (
            f.add_region_arg(k_body, ElemTy::U64, None),
            f.add_region_arg(k_body, ElemTy::U64, None),
            f.add_region_arg(k_body, ElemTy::U64, None),
            f.add_region_arg(k_body, ElemTy::U64, None),
        )
    } else {
        (ib_i, jb_j, c_n, c_k)
    };
    let kb_c1 = f.push_node(k_body, ElemTy::U64, Op::ConstInt(1));
    let a_row = (opts.scales[0])(&mut f, k_body, kb_i, kb_k);
    let a_idx = f.push_node(k_body, ElemTy::U64, Op::Add(a_row, kb_kk));
    let (b_row, b_col) = if opts.b_transposed {
        ((opts.scales[1])(&mut f, k_body, kb_j, kb_k), kb_kk)
    } else {
        ((opts.scales[1])(&mut f, k_body, kb_kk, kb_n), kb_j)
    };
    let b_idx = f.push_node(
        k_body,
        ElemTy::U64,
        if opts.commute_b_add {
            Op::Add(b_col, b_row)
        } else {
            Op::Add(b_row, b_col)
        },
    );
    let a_val = f.push_node(
        k_body,
        ElemTy::F32,
        Op::Load {
            mem: kb_mem,
            buf: 0,
            idx: a_idx,
        },
    );
    let b_val = f.push_node(
        k_body,
        ElemTy::F32,
        Op::Load {
            mem: kb_mem,
            buf: 1,
            idx: b_idx,
        },
    );
    let fma_node = f.push_node(k_body, ElemTy::F32, Op::Fma(a_val, b_val, kb_acc));
    let next_kk = f.push_node(k_body, ElemTy::U64, Op::Add(kb_kk, kb_c1));
    let k_cont = f.push_node(k_body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_kk, kb_k));
    let mut k_res = vec![k_cont, kb_mem, next_kk, fma_node];
    let mut k_in = vec![jb_mem, jb_k0, jb_acc0];
    let mut k_tys = vec![ElemTy::MemToken, ElemTy::U64, ElemTy::F32];
    if opts.carry_dims {
        k_res.extend_from_slice(&[kb_i, kb_j, kb_n, kb_k]);
        k_in.extend_from_slice(&[jb_i, jb_j, jb_n, jb_k]);
        k_tys.extend_from_slice(&[ElemTy::U64; 4]);
    }
    f.set_results(k_body, k_res);

    let k_th = push_theta(&mut f, j_body, k_body, k_in, k_tys);
    let k_mem = f.push_node(
        j_body,
        ElemTy::MemToken,
        Op::Project {
            owner: k_th,
            index: 0,
        },
    );
    let k_acc = f.push_node(
        j_body,
        ElemTy::F32,
        Op::Project {
            owner: k_th,
            index: 2,
        },
    );
    let c_row = (opts.scales[2])(&mut f, j_body, jb_i, jb_n);
    let c_idx = f.push_node(j_body, ElemTy::U64, Op::Add(c_row, jb_j));
    let c_st = f.push_node(
        j_body,
        ElemTy::MemToken,
        Op::Store {
            mem: k_mem,
            buf: 2,
            idx: c_idx,
            val: k_acc,
        },
    );
    let next_j = f.push_node(j_body, ElemTy::U64, Op::Add(jb_j, jb_c1));
    let j_cont = f.push_node(j_body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_j, jb_n));
    let mut j_res = vec![j_cont, c_st, next_j];
    let mut j_in = vec![ib_mem, ib_j0];
    let mut j_tys = vec![ElemTy::MemToken, ElemTy::U64];
    if opts.carry_dims {
        j_res.extend_from_slice(&[jb_i, jb_n, jb_k]);
        j_in.extend_from_slice(&[ib_i, ib_n, ib_k]);
        j_tys.extend_from_slice(&[ElemTy::U64; 3]);
    }
    f.set_results(j_body, j_res);

    let j_th = push_theta(&mut f, i_body, j_body, j_in, j_tys);
    let j_mem = f.push_node(
        i_body,
        ElemTy::MemToken,
        Op::Project {
            owner: j_th,
            index: 0,
        },
    );
    let next_i = f.push_node(i_body, ElemTy::U64, Op::Add(ib_i, ib_c1));
    let i_cont = f.push_node(i_body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, ib_m));
    let mut i_res = vec![i_cont, j_mem, next_i];
    let mut i_in = vec![mem0, i0];
    let mut i_tys = vec![ElemTy::MemToken, ElemTy::U64];
    if opts.carry_dims {
        i_res.extend_from_slice(&[ib_m, ib_n, ib_k]);
        i_in.extend_from_slice(&[c_m, c_n, c_k]);
        i_tys.extend_from_slice(&[ElemTy::U64; 3]);
    }
    f.set_results(i_body, i_res);

    push_theta(&mut f, r, i_body, i_in, i_tys);
    f.set_results(r, Vec::new());
    (f, [a_val, b_val, fma_node, c_st])
}

/// Canonical triple-nested `ElemTy::F32` SGEMM (`C = A * B`) RVSDG builder with
/// `ConstInt` dimensions and static buffer extents.
#[must_use]
pub fn build_sgemm_f32_const_ir(m: usize, n: usize, k: usize) -> Function {
    build_sgemm_const_ir_with_opts(SgemmIrBuildOpts {
        name: format!("sgemm_f32_{m}x{n}x{k}"),
        dims: [m as i64, n as i64, k as i64],
        static_lens: Some([m * k, k * n, m * n]),
        carry_dims: true,
        scales: [scale_mul; 3],
        commute_b_add: false,
        b_transposed: false,
    })
    .0
}

/// Canonical triple-nested `ElemTy::F32` SGEMM (`C = A * B^T`) RVSDG builder with
/// `ConstInt` dimensions and static buffer extents (zero-prep row-major `B[j * K + k]`).
#[must_use]
pub fn build_sgemm_f32_nt_const_ir(m: usize, n: usize, k: usize) -> Function {
    build_sgemm_const_ir_with_opts(SgemmIrBuildOpts {
        name: format!("sgemm_f32_nt_{m}x{n}x{k}"),
        dims: [m as i64, n as i64, k as i64],
        static_lens: Some([m * k, n * k, m * n]),
        carry_dims: true,
        scales: [scale_mul; 3],
        commute_b_add: false,
        b_transposed: true,
    })
    .0
}

#[cfg(test)]
mod tests {
    use super::super::detect_sgemm;
    use super::*;

    fn scale_shl6(f: &mut Function, r: RegionId, row: NodeId, _: NodeId) -> NodeId {
        let s = f.push_node(r, ElemTy::I64, Op::ConstInt(6));
        f.push_node(r, ElemTy::U64, Op::Shl(row, s))
    }

    fn scale_unit(_: &mut Function, _: RegionId, row: NodeId, _: NodeId) -> NodeId {
        row
    }

    fn scale_add_shl2(f: &mut Function, r: RegionId, row: NodeId, _: NodeId) -> NodeId {
        let s = f.push_node(r, ElemTy::I64, Op::ConstInt(2));
        let shl = f.push_node(r, ElemTy::U64, Op::Shl(row, s));
        f.push_node(r, ElemTy::U64, Op::Add(row, shl))
    }

    fn scale_sub_shl3(f: &mut Function, r: RegionId, row: NodeId, _: NodeId) -> NodeId {
        let s = f.push_node(r, ElemTy::I64, Op::ConstInt(3));
        let shl = f.push_node(r, ElemTy::U64, Op::Shl(row, s));
        f.push_node(r, ElemTy::U64, Op::Sub(shl, row))
    }

    fn mk(dims: [i64; 3], scales: [ScaleRowFn; 3], b_transposed: bool) -> (Function, [NodeId; 4]) {
        build_sgemm_const_ir_with_opts(SgemmIrBuildOpts {
            name: "sgemm_const".to_owned(),
            dims,
            static_lens: None,
            carry_dims: false,
            scales,
            commute_b_add: true,
            b_transposed,
        })
    }

    #[test]
    fn detect_sgemm_handles_all_post_aegraph_stride_forms_and_nt() {
        let (f_shl, [a_n, b_n, fma_n, c_n]) = mk([64, 64, 64], [scale_shl6; 3], false);
        let s = detect_sgemm(&f_shl).expect("Shl(row, 6) SGEMM NN must be detected");
        assert!(!s.b_transposed);
        assert_eq!(
            [s.a_load_node, s.b_load_node, s.fma_node, s.c_store_node],
            [a_n, b_n, fma_n, c_n]
        );

        let (f_nt, [a_nt, b_nt, fma_nt, c_nt]) = mk([48, 4096, 1536], [scale_mul; 3], true);
        let s_nt = detect_sgemm(&f_nt).expect("SGEMM NT Q*DB^T must be detected");
        assert!(s_nt.b_transposed);
        assert_eq!(
            [
                s_nt.a_load_node,
                s_nt.b_load_node,
                s_nt.fma_node,
                s_nt.c_store_node
            ],
            [a_nt, b_nt, fma_nt, c_nt]
        );

        let (f_mix, _) = mk([3, 5, 1], [scale_unit, scale_add_shl2, scale_add_shl2], false);
        assert!(detect_sgemm(&f_mix).is_some());

        let (f_sub, _) = mk([4, 7, 7], [scale_sub_shl3, scale_mul, scale_sub_shl3], false);
        assert!(detect_sgemm(&f_sub).is_some());
    }
}
