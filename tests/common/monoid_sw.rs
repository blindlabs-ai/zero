#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use zero::asm::{LoweredFunction, compile_function_x86_64, select_function};
use zero::ir::{
    ArchProfile, CmpKind, ElemTy, Function, NodeId, Op, ReducedState, RegionInvariant, RegionKind,
    RewriteTrace, RvsdgModule, SafetyWitness, ValueDomain,
};
use zero::tcb::verify_all;

#[path = "objdump.rs"]
mod objdump;

pub fn build_monoid_sw(f: &Function) -> SafetyWitness {
    let mut root_lens = Vec::new();
    let mut root_consts = Vec::new();
    for &nid in &f.regions[f.root_region].nodes {
        match f.nodes[nid].op {
            Op::SliceLen(_) => root_lens.push(nid),
            Op::ConstInt(c) => root_consts.push((nid, f.nodes[nid].ty.cast_i128(i128::from(c)))),
            Op::Gamma { .. } | Op::Theta { .. } => break,
            _ => {}
        }
    }
    let mut regions = BTreeMap::new();
    for reg in &f.regions {
        let mut entry = ReducedState::top();
        let mut loop_inv = None;
        if reg.id != f.root_region {
            for &(cid, cval) in &root_consts {
                entry.values.insert(cid, ValueDomain::exact(cval));
            }
            for &ln in &root_lens {
                let _ = entry.dbm.add_lower(ln, 0);
                let _ = entry.dbm.add_upper(ln, i128::from(i64::MAX));
            }
        }
        match reg.kind {
            RegionKind::GammaBranch { branch_idx: 1, .. } if reg.parent == Some(f.root_region) => {
                if let Some(&bl_lim) = reg.arguments.get(1) {
                    let _ = entry.dbm.add_lower(bl_lim, 1);
                    let _ = entry.dbm.add_upper(bl_lim, i128::from(i64::MAX));
                    for &ln in &root_lens {
                        let _ = entry.dbm.add_lower(ln, 1);
                        let _ = entry.dbm.add_constraint(bl_lim, ln, 0);
                    }
                }
            }
            RegionKind::ThetaBody { .. } => {
                let mut inv = entry.clone();
                if let Some(&cond_id) = reg.results.first()
                    && let Op::Cmp(CmpKind::Ult | CmpKind::Lt, next_i, tb_lim) = f.nodes[cond_id].op
                    && let Op::Add(tb_i, _) = f.nodes[next_i].op
                {
                    let _ = inv.dbm.add_lower(tb_i, 0);
                    let _ = inv.dbm.add_upper(tb_i, i128::from(i64::MAX));
                    let _ = inv.dbm.add_lower(tb_lim, 1);
                    let _ = inv.dbm.add_upper(tb_lim, i128::from(i64::MAX));
                    let _ = inv.dbm.add_constraint(tb_i, tb_lim, -1);
                    for &ln in &root_lens {
                        let _ = inv.dbm.add_lower(ln, 1);
                        let _ = inv.dbm.add_constraint(tb_lim, ln, 0);
                    }
                }
                assert!(inv.dbm.close());
                for v in inv.dbm.tracked_vars().to_vec() {
                    inv.reduce_node(v);
                }
                entry = inv.clone();
                loop_inv = Some(inv);
            }
            _ => {}
        }
        assert!(entry.dbm.close());
        for v in entry.dbm.tracked_vars().to_vec() {
            entry.reduce_node(v);
        }
        regions.insert(
            reg.id,
            RegionInvariant {
                region: reg.id,
                entry_state: entry,
                exit_state: ReducedState::top(),
                loop_invariant: loop_inv,
            },
        );
    }
    SafetyWitness {
        function_name: f.name.clone(),
        regions,
        obligations: Vec::new(),
    }
}

pub fn verify_and_disasm(f: &Function, require_theta_vec: bool) -> (LoweredFunction, String) {
    let sw = build_monoid_sw(f);
    let lowered = select_function(f, Some(&sw), None, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("select_function {}: {e:?}", f.name));
    assert_eq!(lowered.reg_map.spills, 0, "{} spills != 0", f.name);
    assert_eq!(lowered.reg_map.hot_spills, 0, "{} hot_spills != 0", f.name);
    assert_eq!(
        lowered.reg_map.frame_bytes, 0,
        "{} frame_bytes != 0",
        f.name
    );
    assert!(
        lowered.primary_class.is_vec(),
        "{} got {:?}",
        f.name,
        lowered.primary_class
    );
    if require_theta_vec {
        assert!(lowered.has_theta, "{} expected has_theta=true", f.name);
    }
    let obj = compile_function_x86_64(f, Some(&sw), None, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("compile_function_x86_64 {}: {e:?}", f.name));
    let m = RvsdgModule::single(f.clone());
    verify_all(&m, &m, &sw, &RewriteTrace::default(), &obj.witness)
        .unwrap_or_else(|e| panic!("verify_all {}: {e:?}", f.name));
    let dis = objdump::objdump_elf(&f.name, &obj.elf_bytes, true);
    (lowered, dis)
}

pub fn wrap_outer_len_guard(
    f: &mut Function,
    len_nodes: &[NodeId],
    n_param: NodeId,
    init_accs: &[(NodeId, ElemTy)],
    build_body: impl FnOnce(&mut Function, NodeId, &[NodeId]) -> (NodeId, Vec<NodeId>),
) -> Vec<NodeId> {
    let r = f.root_region;
    let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let mut lim = n_param;
    for &ln in len_nodes {
        lim = f.push_node(r, ElemTy::U64, Op::Min(lim, ln));
    }
    let has_iters = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, lim, c0));

    let br_empty = f.new_region(
        r,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let mut br0_res = vec![f.add_region_arg(br_empty, ElemTy::MemToken, None)];
    let _ = f.add_region_arg(br_empty, ElemTy::U64, None);
    for &(_, ty) in init_accs {
        br0_res.push(f.add_region_arg(br_empty, ty, None));
    }
    f.set_results(br_empty, br0_res);

    let br_loop = f.new_region(
        r,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let bl_mem = f.add_region_arg(br_loop, ElemTy::MemToken, None);
    let bl_lim = f.add_region_arg(br_loop, ElemTy::U64, None);
    let bl_accs: Vec<NodeId> = init_accs
        .iter()
        .map(|&(_, ty)| f.add_region_arg(br_loop, ty, None))
        .collect();

    let body = f.new_region(br_loop, RegionKind::ThetaBody { theta_node: 0 });
    let tb_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let tb_i = f.add_region_arg(body, ElemTy::U64, None);
    let mut tb_args = vec![tb_mem];
    for &(_, ty) in init_accs {
        tb_args.push(f.add_region_arg(body, ty, None));
    }
    let (next_mem, next_accs) = build_body(f, tb_i, &tb_args);
    let c1 = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(tb_i, c1));
    let cond = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, bl_lim));
    let mut body_res = vec![cond, next_mem, next_i];
    body_res.extend(next_accs);
    f.set_results(body, body_res);

    let bl_c0 = f.push_node(br_loop, ElemTy::U64, Op::ConstInt(0));
    let mut t_in = vec![bl_mem, bl_c0];
    t_in.extend(bl_accs);
    let mut t_tys = vec![ElemTy::MemToken, ElemTy::U64];
    t_tys.extend(init_accs.iter().map(|&(_, ty)| ty));
    let theta = f.push_node(
        br_loop,
        ElemTy::MemToken,
        Op::Theta {
            inputs: t_in,
            body,
            output_tys: t_tys,
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    let mut br1_res = vec![f.push_node(
        br_loop,
        ElemTy::MemToken,
        Op::Project {
            owner: theta,
            index: 0,
        },
    )];
    for (idx, &(_, ty)) in init_accs.iter().enumerate() {
        br1_res.push(f.push_node(
            br_loop,
            ty,
            Op::Project {
                owner: theta,
                index: 2 + idx,
            },
        ));
    }
    f.set_results(br_loop, br1_res);

    let mut g_in = vec![f.push_node(r, ElemTy::MemToken, Op::MemInit), lim];
    g_in.extend(init_accs.iter().map(|&(acc, _)| acc));
    let mut g_tys = vec![ElemTy::MemToken];
    g_tys.extend(init_accs.iter().map(|&(_, ty)| ty));
    let gamma = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Gamma {
            pred: has_iters,
            inputs: g_in,
            branches: vec![br_empty, br_loop],
            output_tys: g_tys.clone(),
        },
    );
    f.regions[br_empty].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 0,
    };
    f.regions[br_loop].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 1,
    };
    (0..g_tys.len())
        .map(|i| {
            f.push_node(
                r,
                g_tys[i],
                Op::Project {
                    owner: gamma,
                    index: i,
                },
            )
        })
        .collect()
}
