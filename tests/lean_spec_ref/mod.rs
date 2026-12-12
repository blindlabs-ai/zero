#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use zero::ir::{
    ArchProfile, BinaryFormat, BinaryLayout, BlockLoweringWitness, BufAccess, BufDecl, ElemTy,
    EquivWitness, Function, MachineInstr, MachineOp, NodeId, Op, PhysReg, ProofTier, ReducedState,
    RegMap, RegionInvariant, RvsdgModule, SafetyWitness, ValueDomain,
};

#[derive(Clone)]
pub enum SpecDefInitInstr {
    Noop,
    Op {
        srcs: Vec<usize>,
        dst: Option<usize>,
    },
    BranchIf {
        cond: usize,
        target: usize,
    },
    Jump {
        target: usize,
    },
    Ret,
}

/// Mirror of `ZeroTcbSpec.wrapBucket` in `lean/ZeroTcbSpec.lean`.
pub fn spec_wrap_bucket(lo: i128, hi: i128, ty_bits: u8, signed: bool) -> (i128, i128) {
    assert!(lo <= hi);
    assert!(ty_bits >= 1 && ty_bits < 64);
    let p = 1i128 << u32::from(ty_bits);
    let b = if signed {
        -(1i128 << u32::from(ty_bits - 1))
    } else {
        0i128
    };
    let b_lo = (lo - b).div_euclid(p);
    let b_hi = (hi - b).div_euclid(p);
    let wrap_int = |x: i128| -> i128 { b + (x - b).rem_euclid(p) };
    if b_lo == b_hi {
        (wrap_int(lo), wrap_int(hi))
    } else {
        (b, b + p - 1)
    }
}

/// Mirror of `ZeroTcbSpec.guardDominates`: strict schedule dominance `guard_pos < op_pos`.
pub fn spec_guard_dominates(guard_pos: usize, op_pos: usize) -> bool {
    guard_pos < op_pos
}

/// Mirror of `ZeroTcbSpec.checkPairDisjoint`.
pub fn spec_check_regmap_disjoint(
    alloc: &[(NodeId, usize, usize, PhysReg)],
    max_gprs: usize,
) -> bool {
    for &(nid_a, def_a, use_a, reg_a) in alloc {
        if usize::from(reg_a.index) >= max_gprs {
            return false;
        }
        for &(nid_b, def_b, use_b, reg_b) in alloc {
            if nid_a != nid_b && reg_a == reg_b && def_a < use_b && def_b < use_a {
                return false;
            }
        }
    }
    true
}

/// Mirror of `ZeroTcbSpec.checkRewriteStep` for `BarrettValid`.
pub fn spec_check_barrett_valid(d: u128, max_x: u128, m: u128, shift: u32) -> bool {
    if d < 3 || shift >= 64 {
        return false;
    }
    let two_s = 1u128 << shift;
    m.saturating_mul(d) >= two_s
        && (max_x / d)
            .saturating_mul(m * d - two_s)
            .saturating_add((d - 1).saturating_mul(m))
            < two_s
}

pub fn build_guarded_load_div_kernel() -> (
    RvsdgModule,
    SafetyWitness,
    NodeId,
    NodeId,
    NodeId,
    NodeId,
    usize,
) {
    let mut func = Function::new("lean_conformance_safety");
    let buf_id = func.add_buf(BufDecl {
        id: 0,
        name: "xs".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::I64,
        lanes: 1,
        static_len: Some(16),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let idx = func.add_param("idx", ElemTy::I64, ValueDomain::range(0, 15));
    let den = func.add_param("den", ElemTy::I64, ValueDomain::range(1, 8));
    func.return_tys = vec![ElemTy::I64];

    let root = func.root_region;
    let mem = func.push_node(root, ElemTy::MemToken, Op::MemInit);
    let len = func.push_node(root, ElemTy::I64, Op::SliceLen(buf_id));
    let guard = func.push_node(root, ElemTy::I64, Op::BoundsCheck { idx, len });
    let load = func.push_node(
        root,
        ElemTy::I64,
        Op::Load {
            mem,
            buf: buf_id,
            idx,
        },
    );
    let q = func.push_node(root, ElemTy::I64, Op::Div(load, den));
    func.set_results(root, vec![q]);
    func.bind_proof_guard(root, load, guard);

    let mut entry_state = ReducedState::top();
    entry_state.meet_domain(idx, ValueDomain::range(0, 15));
    entry_state.meet_domain(den, ValueDomain::range(1, 8));
    entry_state.meet_domain(len, ValueDomain::exact(16));
    entry_state
        .memory
        .allocs
        .insert(buf_id, zero::ir::AllocState::initial(16, true));
    entry_state.memory.alias_groups.insert(buf_id, 0);

    let mut exit_state = entry_state.clone();
    exit_state.values.insert(mem, ValueDomain::exact(0));
    exit_state.values.insert(len, ValueDomain::exact(16));
    let _ = exit_state.dbm.add_lower(idx, 0);
    let _ = exit_state.dbm.add_constraint(idx, len, -1);
    let _ = exit_state.dbm.assign_offset(guard, idx, 0);
    exit_state.values.insert(guard, ValueDomain::range(0, 15));
    exit_state.values.insert(load, ValueDomain::top());
    exit_state.values.insert(
        q,
        ValueDomain::range(i128::from(i64::MIN), i128::from(i64::MAX))
            .meet(ElemTy::I64.natural_domain()),
    );
    exit_state.reduce_node(idx);
    exit_state.reduce_node(len);
    exit_state.reduce_node(guard);

    let mut regions = BTreeMap::new();
    regions.insert(
        root,
        RegionInvariant {
            region: root,
            entry_state,
            exit_state,
            loop_invariant: None,
        },
    );
    let witness = SafetyWitness {
        function_name: func.name.clone(),
        regions,
        obligations: Vec::new(),
    };
    (
        RvsdgModule::single(func),
        witness,
        idx,
        den,
        guard,
        load,
        root,
    )
}

/// Mirror of `ZeroTcbSpec.checkDefInitCfg` over register indices `0..max_reg`.
pub fn spec_check_def_init_cfg(
    blocks: &[Vec<SpecDefInitInstr>],
    entry_live: &[bool],
    max_reg: usize,
) -> bool {
    if blocks.is_empty() {
        return false;
    }
    let n = blocks.len();
    let mut in_sets: Vec<Vec<bool>> = vec![vec![true; max_reg]; n];
    in_sets[0] = (0..max_reg)
        .map(|r| entry_live.get(r).copied().unwrap_or(false))
        .collect();

    let mut changed = true;
    while changed {
        changed = false;
        let mut next_in = vec![vec![true; max_reg]; n];
        for r in 0..max_reg {
            next_in[0][r] = entry_live.get(r).copied().unwrap_or(false);
        }
        for (b, instrs) in blocks.iter().enumerate() {
            let mut cur = in_sets[b].clone();
            let mut falls_through = true;
            for ins in instrs {
                match ins {
                    SpecDefInitInstr::Noop | SpecDefInitInstr::Op { dst: None, .. } => {}
                    SpecDefInitInstr::Op { dst: Some(d), .. } => {
                        if *d < max_reg {
                            cur[*d] = true;
                        }
                    }
                    SpecDefInitInstr::BranchIf { target, .. } => {
                        if *target < n {
                            for r in 0..max_reg {
                                next_in[*target][r] &= cur[r];
                            }
                        }
                    }
                    SpecDefInitInstr::Jump { target } => {
                        if *target < n {
                            for r in 0..max_reg {
                                next_in[*target][r] &= cur[r];
                            }
                        }
                        falls_through = false;
                        break;
                    }
                    SpecDefInitInstr::Ret => {
                        falls_through = false;
                        break;
                    }
                }
            }
            if falls_through && b + 1 < n {
                for r in 0..max_reg {
                    next_in[b + 1][r] &= cur[r];
                }
            }
        }
        if next_in != in_sets {
            in_sets = next_in;
            changed = true;
        }
    }

    for (b, instrs) in blocks.iter().enumerate() {
        let mut cur = in_sets[b].clone();
        let mut falls_through = true;
        for ins in instrs {
            let srcs: &[usize] = match ins {
                SpecDefInitInstr::Noop | SpecDefInitInstr::Jump { .. } | SpecDefInitInstr::Ret => {
                    &[]
                }
                SpecDefInitInstr::Op { srcs, .. } => srcs,
                SpecDefInitInstr::BranchIf { cond, .. } => std::slice::from_ref(cond),
            };
            if srcs.iter().any(|&s| s >= max_reg || !cur[s]) {
                return false;
            }
            match ins {
                SpecDefInitInstr::Noop | SpecDefInitInstr::Op { dst: None, .. } => {}
                SpecDefInitInstr::Op { dst: Some(d), .. } => {
                    if *d < max_reg {
                        cur[*d] = true;
                    }
                }
                SpecDefInitInstr::BranchIf { target, .. } => {
                    if *target >= n || (0..max_reg).any(|r| in_sets[*target][r] && !cur[r]) {
                        return false;
                    }
                }
                SpecDefInitInstr::Jump { target } => {
                    if *target >= n || (0..max_reg).any(|r| in_sets[*target][r] && !cur[r]) {
                        return false;
                    }
                    falls_through = false;
                    break;
                }
                SpecDefInitInstr::Ret => {
                    falls_through = false;
                    break;
                }
            }
        }
        if falls_through && (b + 1 >= n || (0..max_reg).any(|r| in_sets[b + 1][r] && !cur[r])) {
            return false;
        }
    }
    true
}

/// Mirror of `ZeroTcbSpec.checkSpillFrame` in `lean/ZeroTcbSpec.lean`.
pub fn spec_check_spill_frame(
    spills: &[(NodeId, usize, usize, u16, bool)],
    frame_bytes: u32,
    hot_spills: usize,
) -> bool {
    if hot_spills != 0 || frame_bytes % 16 != 0 {
        return false;
    }
    for &(_, _, _, slot, in_hot) in spills {
        if in_hot || u32::from(slot) * 8 + 8 > frame_bytes {
            return false;
        }
    }
    for &(nid_a, def_a, use_a, slot_a, _) in spills {
        for &(nid_b, def_b, use_b, slot_b, _) in spills {
            if nid_a != nid_b && slot_a == slot_b && def_a < use_b && def_b < use_a {
                return false;
            }
        }
    }
    true
}

/// Mirror of `ZeroTcbSpec.deriveProofTier`.
pub fn spec_derive_proof_tier(has_host_effect: bool, has_float: bool) -> ProofTier {
    if has_host_effect {
        ProofTier::MirBarrierSafety
    } else if has_float {
        ProofTier::FloatApproxSafety
    } else {
        ProofTier::BitExactQFBV
    }
}

pub fn mi(op: MachineOp, source_node: Option<NodeId>, bytes: Vec<u8>) -> (MachineInstr, Vec<u8>) {
    (
        MachineInstr {
            op,
            source_node,
            byte_len: bytes.len() as u8,
        },
        bytes,
    )
}

pub fn build_equiv_single(
    profile: ArchProfile,
    reg_map: RegMap,
    region: usize,
    pairs: &[(MachineInstr, Vec<u8>)],
    build_elf: fn(&[u8]) -> (Vec<u8>, usize),
) -> EquivWitness {
    let mut code = Vec::new();
    let mut instrs = Vec::with_capacity(pairs.len());
    for (m, b) in pairs {
        code.extend_from_slice(b);
        instrs.push(m.clone());
    }
    let code_len = code.len();
    let (elf, code_off) = build_elf(&code);
    EquivWitness {
        profile,
        reg_map,
        blocks: vec![BlockLoweringWitness {
            block_id: 0,
            region,
            byte_offset: 0,
            byte_len: code_len,
            instrs,
        }],
        layout: BinaryLayout {
            format: BinaryFormat::Elf64Rel,
            entry_offset: 0,
            code_offset: code_off,
            code_len,
            const_pool_len: 0,
            stack_nx: true,
            wx_enforced: true,
        },
        bytes: elf,
    }
}
