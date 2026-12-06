//! Parameterized RVSDG shell and `SplitMix64`-driven base 4-drawer monoid
//! fixtures for the `[opt_passes, classify]` commutator audit.

use crate::ir::{
    BufAccess, BufDecl, CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind, ValueDomain,
};

use super::perturb::SplitMix64;

pub(super) struct ShellHandles {
    pub(super) func: Function,
    pub(super) tb: RegionId,
    pub(super) t_mem: NodeId,
    pub(super) t_i: NodeId,
    pub(super) t_accs: Vec<NodeId>,
    pub(super) len_nodes: Vec<NodeId>,
    pub(super) n_param_in_tb: NodeId,
}

pub(super) fn build_theta_shell(
    name: &str,
    buf_specs: &[(&str, ElemTy, BufAccess)],
    acc_specs: &[(ElemTy, i64)],
    ret_ty: ElemTy,
) -> ShellHandles {
    let mut f = Function::new(name);
    let mut len_nodes = Vec::with_capacity(buf_specs.len());
    let root = f.root_region;
    for (idx, &(bname, elem_ty, access)) in buf_specs.iter().enumerate() {
        let bid = f.add_buf(BufDecl {
            id: idx as u8,
            name: bname.to_owned(),
            access,
            elem_ty,
            lanes: 0,
            static_len: None,
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: idx as u16,
        });
        let _ = f.add_param(bname, ElemTy::Ptr, ValueDomain::top());
        if let Some(p) = f.params.last_mut() {
            p.buf = Some(bid);
        }
    }
    let n = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
    f.return_tys = vec![ret_ty];

    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    for idx in 0..buf_specs.len() {
        if !matches!(buf_specs[idx].2, BufAccess::LookupTable(_)) {
            len_nodes.push(f.push_node(root, ElemTy::U64, Op::SliceLen(idx as u8)));
        }
    }
    let c0_u64 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let mut acc_inits = Vec::with_capacity(acc_specs.len());
    for &(ty, init) in acc_specs {
        acc_inits.push(f.push_node(root, ty, Op::ConstInt(init)));
    }

    let mut init_pred = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Ult, c0_u64, n));
    for &ln in &len_nodes {
        let p = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Ult, c0_u64, ln));
        init_pred = f.push_node(root, ElemTy::Bool, Op::BitAnd(init_pred, p));
    }

    let br0 = f.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let b0_mem = f.add_region_arg(br0, ElemTy::MemToken, None);
    let _b0_i = f.add_region_arg(br0, ElemTy::U64, None);
    let mut b0_accs = Vec::with_capacity(acc_specs.len());
    for &(ty, _) in acc_specs {
        b0_accs.push(f.add_region_arg(br0, ty, None));
    }
    let _b0_n = f.add_region_arg(br0, ElemTy::U64, None);
    let mut br0_res = vec![b0_mem];
    br0_res.extend_from_slice(&b0_accs);
    f.set_results(br0, br0_res);

    let br1 = f.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let b1_mem = f.add_region_arg(br1, ElemTy::MemToken, None);
    let b1_i = f.add_region_arg(br1, ElemTy::U64, None);
    let mut b1_accs = Vec::with_capacity(acc_specs.len());
    for &(ty, _) in acc_specs {
        b1_accs.push(f.add_region_arg(br1, ty, None));
    }
    let b1_n = f.add_region_arg(br1, ElemTy::U64, None);

    let tb = f.new_region(br1, RegionKind::ThetaBody { theta_node: 0 });
    let t_mem = f.add_region_arg(tb, ElemTy::MemToken, None);
    let t_i = f.add_region_arg(tb, ElemTy::U64, None);
    let mut t_accs = Vec::with_capacity(acc_specs.len());
    for &(ty, _) in acc_specs {
        t_accs.push(f.add_region_arg(tb, ty, None));
    }
    let t_n = f.add_region_arg(tb, ElemTy::U64, None);

    let mut theta_inputs = vec![b1_mem, b1_i];
    theta_inputs.extend_from_slice(&b1_accs);
    theta_inputs.push(b1_n);

    let mut theta_out_tys = vec![ElemTy::MemToken, ElemTy::U64];
    let mut gamma_out_tys = vec![ElemTy::MemToken];
    for &(ty, _) in acc_specs {
        theta_out_tys.push(ty);
        gamma_out_tys.push(ty);
    }
    theta_out_tys.push(ElemTy::U64);

    let theta = f.push_node(
        br1,
        ElemTy::MemToken,
        Op::Theta {
            inputs: theta_inputs,
            body: tb,
            output_tys: theta_out_tys,
        },
    );
    f.regions[tb].kind = RegionKind::ThetaBody { theta_node: theta };
    let th_mem = f.push_node(
        br1,
        ElemTy::MemToken,
        Op::Project {
            owner: theta,
            index: 0,
        },
    );
    let mut br1_res = vec![th_mem];
    for (k, &(ty, _)) in acc_specs.iter().enumerate() {
        br1_res.push(f.push_node(
            br1,
            ty,
            Op::Project {
                owner: theta,
                index: 2 + k,
            },
        ));
    }
    f.set_results(br1, br1_res);

    let mut gamma_inputs = vec![mem0, c0_u64];
    gamma_inputs.extend_from_slice(&acc_inits);
    gamma_inputs.push(n);

    let gamma = f.push_node(
        root,
        ElemTy::MemToken,
        Op::Gamma {
            pred: init_pred,
            inputs: gamma_inputs,
            branches: vec![br0, br1],
            output_tys: gamma_out_tys,
        },
    );
    f.regions[br0].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 0,
    };
    f.regions[br1].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 1,
    };
    let ret = if acc_specs.is_empty() {
        f.push_node(root, ret_ty, Op::ConstInt(0))
    } else {
        f.push_node(
            root,
            ret_ty,
            Op::Project {
                owner: gamma,
                index: 1,
            },
        )
    };
    f.set_results(root, vec![ret]);

    ShellHandles {
        func: f,
        tb,
        t_mem,
        t_i,
        t_accs,
        len_nodes,
        n_param_in_tb: t_n,
    }
}

pub(super) fn finish_iv_and_bounds(sh: &mut ShellHandles, next_accs: &[NodeId], out_mem: NodeId) {
    let c1 = sh.func.push_node(sh.tb, ElemTy::U64, Op::ConstInt(1));
    let next_i = sh.func.push_node(sh.tb, ElemTy::U64, Op::Add(sh.t_i, c1));
    let mut cont = sh.func.push_node(
        sh.tb,
        ElemTy::Bool,
        Op::Cmp(CmpKind::Ult, next_i, sh.n_param_in_tb),
    );
    for &ln in &sh.len_nodes {
        let c_ln = sh
            .func
            .push_node(sh.tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, ln));
        cont = sh
            .func
            .push_node(sh.tb, ElemTy::Bool, Op::BitAnd(cont, c_ln));
    }
    let mut res = vec![cont, out_mem, next_i];
    res.extend_from_slice(next_accs);
    res.push(sh.n_param_in_tb);
    sh.func.set_results(sh.tb, res);
}

pub(super) fn load_at_iv(sh: &mut ShellHandles, buf: u8, ty: ElemTy) -> NodeId {
    sh.func.push_node(
        sh.tb,
        ty,
        Op::Load {
            mem: sh.t_mem,
            buf,
            idx: sh.t_i,
        },
    )
}

/// Generates one of the 4 base monoid classes driven by `rng`.
pub(crate) fn build_random_base_monoid(idx: usize, rng: &mut SplitMix64) -> (Function, usize) {
    match idx % 4 {
        0 => {
            let elem_ty = match rng.next_usize(3) {
                0 => ElemTy::U8,
                1 => ElemTy::U16,
                _ => ElemTy::U64,
            };
            let acc_ty = if elem_ty == ElemTy::U8 {
                ElemTy::U8
            } else if elem_ty == ElemTy::U16 {
                ElemTy::U32
            } else {
                ElemTy::U64
            };
            let u8_op = if elem_ty == ElemTy::U8 {
                rng.next_usize(3)
            } else {
                0
            };
            let acc_init = if elem_ty == ElemTy::U8 && u8_op == 1 {
                match acc_ty {
                    ElemTy::U8 => 0xFF,
                    ElemTy::U16 => 0xFFFF,
                    ElemTy::U32 => 0xFFFF_FFFF,
                    _ => -1i64,
                }
            } else {
                0
            };
            let mut sh = build_theta_shell(
                "audit_assoc_fold",
                &[("xs", elem_ty, BufAccess::ReadOnly)],
                &[(acc_ty, acc_init)],
                acc_ty,
            );
            let ld = load_at_iv(&mut sh, 0, elem_ty);
            let val = if elem_ty == acc_ty {
                ld
            } else {
                sh.func.push_node(
                    sh.tb,
                    acc_ty,
                    Op::Cast {
                        val: ld,
                        to: acc_ty,
                        signed: false,
                    },
                )
            };
            let next_acc = match elem_ty {
                ElemTy::U8 => match u8_op {
                    0 => sh
                        .func
                        .push_node(sh.tb, acc_ty, Op::BitOr(sh.t_accs[0], val)),
                    1 => sh
                        .func
                        .push_node(sh.tb, acc_ty, Op::BitAnd(sh.t_accs[0], val)),
                    _ => sh
                        .func
                        .push_node(sh.tb, acc_ty, Op::BitXor(sh.t_accs[0], val)),
                },
                ElemTy::U16 => sh.func.push_node(sh.tb, acc_ty, Op::Add(sh.t_accs[0], val)),
                _ => {
                    let pop = sh.func.push_node(sh.tb, ElemTy::U64, Op::Popcnt(val));
                    sh.func.push_node(sh.tb, acc_ty, Op::Add(sh.t_accs[0], pop))
                }
            };
            let t_mem = sh.t_mem;
            finish_iv_and_bounds(&mut sh, &[next_acc], t_mem);
            (sh.func, 1)
        }
        1 => {
            let mut sh = build_theta_shell(
                "audit_byte_pred",
                &[("hay", ElemTy::U8, BufAccess::ReadOnly)],
                &[(ElemTy::U64, 0)],
                ElemTy::U64,
            );
            let target_val = (rng.next_u64() & 0xff) as i64;
            let target = sh
                .func
                .push_node(sh.tb, ElemTy::U8, Op::ConstInt(target_val));
            let ld = load_at_iv(&mut sh, 0, ElemTy::U8);
            let c_eq = sh
                .func
                .push_node(sh.tb, ElemTy::Bool, Op::Cmp(CmpKind::Eq, ld, target));
            let next_acc = sh.func.push_node(
                sh.tb,
                ElemTy::U64,
                Op::Select {
                    cond: c_eq,
                    t_val: sh.t_i,
                    f_val: sh.t_accs[0],
                },
            );
            let t_mem = sh.t_mem;
            finish_iv_and_bounds(&mut sh, &[next_acc], t_mem);
            (sh.func, 1)
        }
        2 => {
            let mut sh = build_theta_shell(
                "audit_masked_ring",
                &[
                    ("ring0", ElemTy::U16, BufAccess::ReadOnly),
                    ("ring1", ElemTy::U16, BufAccess::ReadOnly),
                ],
                &[(ElemTy::U64, 0)],
                ElemTy::U64,
            );
            let base = sh.func.push_node(sh.tb, ElemTy::U16, Op::ConstInt(3));
            let mask = sh.func.push_node(sh.tb, ElemTy::U16, Op::ConstInt(15));
            let i16 = sh.func.push_node(
                sh.tb,
                ElemTy::U16,
                Op::Cast {
                    val: sh.t_i,
                    to: ElemTy::U16,
                    signed: false,
                },
            );
            let sum_i = sh.func.push_node(sh.tb, ElemTy::U16, Op::Add(base, i16));
            let m16 = sh
                .func
                .push_node(sh.tb, ElemTy::U16, Op::BitAnd(sum_i, mask));
            let m_idx = sh.func.push_node(
                sh.tb,
                ElemTy::U64,
                Op::Cast {
                    val: m16,
                    to: ElemTy::U64,
                    signed: false,
                },
            );
            let g0 = sh.func.push_node(
                sh.tb,
                ElemTy::Bool,
                Op::Cmp(CmpKind::Ult, m_idx, sh.len_nodes[0]),
            );
            let g1 = sh.func.push_node(
                sh.tb,
                ElemTy::Bool,
                Op::Cmp(CmpKind::Ult, m_idx, sh.len_nodes[1]),
            );
            let in_b = sh.func.push_node(sh.tb, ElemTy::Bool, Op::BitAnd(g0, g1));
            let ib0 = sh.func.new_region(
                sh.tb,
                RegionKind::GammaBranch {
                    gamma_node: 0,
                    branch_idx: 0,
                },
            );
            let ib0_mem = sh.func.add_region_arg(ib0, ElemTy::MemToken, None);
            let ib0_acc = sh.func.add_region_arg(ib0, ElemTy::U64, None);
            let _ib0_slot = sh.func.add_region_arg(ib0, ElemTy::U64, None);
            sh.func.set_results(ib0, vec![ib0_mem, ib0_acc]);
            let ib1 = sh.func.new_region(
                sh.tb,
                RegionKind::GammaBranch {
                    gamma_node: 0,
                    branch_idx: 1,
                },
            );
            let ib1_mem = sh.func.add_region_arg(ib1, ElemTy::MemToken, None);
            let ib1_acc = sh.func.add_region_arg(ib1, ElemTy::U64, None);
            let ib1_slot = sh.func.add_region_arg(ib1, ElemTy::U64, None);
            let ld0 = sh.func.push_node(
                ib1,
                ElemTy::U16,
                Op::Load {
                    mem: ib1_mem,
                    buf: 0,
                    idx: ib1_slot,
                },
            );
            let ld1 = sh.func.push_node(
                ib1,
                ElemTy::U16,
                Op::Load {
                    mem: ib1_mem,
                    buf: 1,
                    idx: ib1_slot,
                },
            );
            let x = sh.func.push_node(ib1, ElemTy::U16, Op::BitXor(ld0, ld1));
            let wide = sh.func.push_node(
                ib1,
                ElemTy::U64,
                Op::Cast {
                    val: x,
                    to: ElemTy::U64,
                    signed: false,
                },
            );
            let ib1_next = sh.func.push_node(ib1, ElemTy::U64, Op::Add(ib1_acc, wide));
            sh.func.set_results(ib1, vec![ib1_mem, ib1_next]);
            let inner_g = sh.func.push_node(
                sh.tb,
                ElemTy::MemToken,
                Op::Gamma {
                    pred: in_b,
                    inputs: vec![sh.t_mem, sh.t_accs[0], m_idx],
                    branches: vec![ib0, ib1],
                    output_tys: vec![ElemTy::MemToken, ElemTy::U64],
                },
            );
            sh.func.regions[ib0].kind = RegionKind::GammaBranch {
                gamma_node: inner_g,
                branch_idx: 0,
            };
            sh.func.regions[ib1].kind = RegionKind::GammaBranch {
                gamma_node: inner_g,
                branch_idx: 1,
            };
            let next_mem = sh.func.push_node(
                sh.tb,
                ElemTy::MemToken,
                Op::Project {
                    owner: inner_g,
                    index: 0,
                },
            );
            let next_acc = sh.func.push_node(
                sh.tb,
                ElemTy::U64,
                Op::Project {
                    owner: inner_g,
                    index: 1,
                },
            );
            finish_iv_and_bounds(&mut sh, &[next_acc], next_mem);
            (sh.func, 2)
        }
        _ => {
            let mut sh = build_theta_shell(
                "audit_lut16_map",
                &[
                    ("src", ElemTy::U8, BufAccess::ReadOnly),
                    ("dst", ElemTy::U16, BufAccess::MutNoAlias),
                    ("lut", ElemTy::U8, BufAccess::LookupTable(16)),
                ],
                &[],
                ElemTy::U64,
            );
            let root = sh.func.root_region;
            let c0 = sh.func.push_node(root, ElemTy::U64, Op::ConstInt(0));
            sh.func.set_results(root, vec![c0]);
            let ld = load_at_iv(&mut sh, 0, ElemTy::U8);
            let mask15 = sh.func.push_node(sh.tb, ElemTy::U8, Op::ConstInt(15));
            let nib = sh.func.push_node(sh.tb, ElemTy::U8, Op::BitAnd(ld, mask15));
            let nib_u64 = sh.func.push_node(
                sh.tb,
                ElemTy::U64,
                Op::Cast {
                    val: nib,
                    to: ElemTy::U64,
                    signed: false,
                },
            );
            let mapped = sh.func.push_node(
                sh.tb,
                ElemTy::U8,
                Op::Load {
                    mem: sh.t_mem,
                    buf: 2,
                    idx: nib_u64,
                },
            );
            let mapped16 = sh.func.push_node(
                sh.tb,
                ElemTy::U16,
                Op::Cast {
                    val: mapped,
                    to: ElemTy::U16,
                    signed: false,
                },
            );
            let st = sh.func.push_node(
                sh.tb,
                ElemTy::MemToken,
                Op::Store {
                    mem: sh.t_mem,
                    buf: 1,
                    idx: sh.t_i,
                    val: mapped16,
                },
            );
            finish_iv_and_bounds(&mut sh, &[], st);
            (sh.func, 3)
        }
    }
}
