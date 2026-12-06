#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use zero::ir::{
    BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, ReducedState, RegionInvariant, RegionKind,
    SafetyWitness, ValueDomain,
};

pub fn build_const_sgemm_ir(m: usize, n: usize, k: usize) -> Function {
    let mut f = Function::new(format!("sgemm_f32_{m}x{n}x{k}"));
    let dom = ValueDomain::top();
    for (id, name, access, len) in [
        (0u8, "a", BufAccess::ReadOnly, m * k),
        (1u8, "b", BufAccess::ReadOnly, k * n),
        (2u8, "c", BufAccess::MutNoAlias, m * n),
    ] {
        f.add_buf(BufDecl {
            id,
            name: name.to_owned(),
            access,
            elem_ty: ElemTy::F32,
            lanes: 0,
            static_len: Some(len),
            domain: dom,
            pre_init: true,
            alias_group: u16::from(id),
        });
    }
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let cm = f.push_node(r, ElemTy::U64, Op::ConstInt(m as i64));
    let cn = f.push_node(r, ElemTy::U64, Op::ConstInt(n as i64));
    let ck = f.push_node(r, ElemTy::U64, Op::ConstInt(k as i64));

    let i_body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let ib_mem = f.add_region_arg(i_body, ElemTy::MemToken, None);
    let ib_i = f.add_region_arg(i_body, ElemTy::U64, None);
    let ib_j0 = f.push_node(i_body, ElemTy::U64, Op::ConstInt(0));
    let ib_c1 = f.push_node(i_body, ElemTy::U64, Op::ConstInt(1));

    let j_body = f.new_region(i_body, RegionKind::ThetaBody { theta_node: 0 });
    let jb_mem = f.add_region_arg(j_body, ElemTy::MemToken, None);
    let jb_j = f.add_region_arg(j_body, ElemTy::U64, None);
    let jb_k0 = f.push_node(j_body, ElemTy::U64, Op::ConstInt(0));
    let jb_acc0 = f.push_node(j_body, ElemTy::F32, Op::ConstF32(0));
    let jb_c1 = f.push_node(j_body, ElemTy::U64, Op::ConstInt(1));

    let k_body = f.new_region(j_body, RegionKind::ThetaBody { theta_node: 0 });
    let kb_mem = f.add_region_arg(k_body, ElemTy::MemToken, None);
    let kb_kk = f.add_region_arg(k_body, ElemTy::U64, None);
    let kb_acc = f.add_region_arg(k_body, ElemTy::F32, None);
    let kb_c1 = f.push_node(k_body, ElemTy::U64, Op::ConstInt(1));
    let a_row = f.push_node(k_body, ElemTy::U64, Op::Mul(ib_i, ck));
    let a_idx = f.push_node(k_body, ElemTy::U64, Op::Add(a_row, kb_kk));
    let b_row = f.push_node(k_body, ElemTy::U64, Op::Mul(kb_kk, cn));
    let b_idx = f.push_node(k_body, ElemTy::U64, Op::Add(b_row, jb_j));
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
    let next_acc = f.push_node(k_body, ElemTy::F32, Op::Fma(a_val, b_val, kb_acc));
    let next_kk = f.push_node(k_body, ElemTy::U64, Op::Add(kb_kk, kb_c1));
    let k_cont = f.push_node(k_body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_kk, ck));
    f.set_results(k_body, vec![k_cont, kb_mem, next_kk, next_acc]);

    let k_theta = f.push_node(
        j_body,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![jb_mem, jb_k0, jb_acc0],
            body: k_body,
            output_tys: vec![ElemTy::MemToken, ElemTy::U64, ElemTy::F32],
        },
    );
    f.regions[k_body].kind = RegionKind::ThetaBody {
        theta_node: k_theta,
    };
    let k_mem_out = f.push_node(
        j_body,
        ElemTy::MemToken,
        Op::Project {
            owner: k_theta,
            index: 0,
        },
    );
    let k_acc_out = f.push_node(
        j_body,
        ElemTy::F32,
        Op::Project {
            owner: k_theta,
            index: 2,
        },
    );
    let c_row = f.push_node(j_body, ElemTy::U64, Op::Mul(ib_i, cn));
    let c_idx = f.push_node(j_body, ElemTy::U64, Op::Add(c_row, jb_j));
    let c_store = f.push_node(
        j_body,
        ElemTy::MemToken,
        Op::Store {
            mem: k_mem_out,
            buf: 2,
            idx: c_idx,
            val: k_acc_out,
        },
    );
    let next_j = f.push_node(j_body, ElemTy::U64, Op::Add(jb_j, jb_c1));
    let j_cont = f.push_node(j_body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_j, cn));
    f.set_results(j_body, vec![j_cont, c_store, next_j]);

    let j_theta = f.push_node(
        i_body,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![ib_mem, ib_j0],
            body: j_body,
            output_tys: vec![ElemTy::MemToken, ElemTy::U64],
        },
    );
    f.regions[j_body].kind = RegionKind::ThetaBody {
        theta_node: j_theta,
    };
    let j_mem_out = f.push_node(
        i_body,
        ElemTy::MemToken,
        Op::Project {
            owner: j_theta,
            index: 0,
        },
    );
    let next_i = f.push_node(i_body, ElemTy::U64, Op::Add(ib_i, ib_c1));
    let i_cont = f.push_node(i_body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, cm));
    f.set_results(i_body, vec![i_cont, j_mem_out, next_i]);

    let i_theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![mem0, c0],
            body: i_body,
            output_tys: vec![ElemTy::MemToken, ElemTy::U64],
        },
    );
    f.regions[i_body].kind = RegionKind::ThetaBody {
        theta_node: i_theta,
    };
    let _ = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Project {
            owner: i_theta,
            index: 0,
        },
    );
    f.set_results(r, Vec::new());
    f
}

pub fn make_const_sgemm_witness(f: &Function, m: usize, n: usize, k: usize) -> SafetyWitness {
    let mut regions = BTreeMap::new();
    let i_arg = f.regions[1].arguments[1];
    let j_arg = f.regions[2].arguments[1];
    let k_arg = f.regions[3].arguments[1];
    let mut root_vals = BTreeMap::new();
    for &nid in &f.regions[0].nodes {
        if let Op::ConstInt(v) = f.nodes[nid].op {
            root_vals.insert(nid, ValueDomain::exact(v as i128));
        }
    }
    let mut base_vals = root_vals.clone();
    base_vals.insert(i_arg, ValueDomain::range(0, m.saturating_sub(1) as i128));
    let mut j_vals = base_vals.clone();
    j_vals.insert(j_arg, ValueDomain::range(0, n.saturating_sub(1) as i128));
    let mut k_vals = j_vals.clone();
    k_vals.insert(k_arg, ValueDomain::range(0, k.saturating_sub(1) as i128));
    for reg in &f.regions {
        let state = match reg.id {
            1 => ReducedState {
                values: base_vals.clone(),
                ..ReducedState::top()
            },
            2 => ReducedState {
                values: j_vals.clone(),
                ..ReducedState::top()
            },
            3 => ReducedState {
                values: k_vals.clone(),
                ..ReducedState::top()
            },
            _ => ReducedState::top(),
        };
        regions.insert(
            reg.id,
            RegionInvariant {
                region: reg.id,
                entry_state: state.clone(),
                exit_state: state,
                loop_invariant: None,
            },
        );
    }
    SafetyWitness {
        function_name: f.name.clone(),
        regions,
        obligations: Vec::new(),
    }
}
