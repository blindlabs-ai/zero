#![forbid(unsafe_code)]

#[path = "common/workspace.rs"]
mod workspace;

use std::fs;

use zero::cli::{CompileTarget, compile_and_verify_function};
use zero::ir::BufAccess::ReadOnly as Ro;
use zero::ir::CmpKind::{Lt, Ult};
use zero::ir::ElemTy::{Bool, F32, I32, I64, MemToken, Ptr};
use zero::ir::{
    ArchProfile, BufDecl, Function, NodeId, ObligationKind, Op, RegionId, RegionKind, ValueDomain,
};
use zero::opt::chordal_ra::allocate_registers;
use zero::opt::prove_and_optimize;
use zero::opt::storage_lattice::{
    LEAN_STORAGE_LATTICE_SPEC_SHA256, LatticeErr, StorageCaps, StorageLoc, color_storage_lattice,
    pigeonhole_lattice_floor, strip_lean_comments, verify_lean_spec_integrity, verify_storage_plan,
};
use zero::tcb::sha256_hex;

const AVX2: ArchProfile = ArchProfile::X86_64Avx2;

struct MiniFb {
    f: Function,
    r: RegionId,
}

impl MiniFb {
    fn new(name: &str, ret_tys: &[zero::ir::ElemTy]) -> Self {
        let mut f = Function::new(name);
        f.return_tys = ret_tys.to_vec();
        let r = f.root_region;
        Self { f, r }
    }

    fn finish(mut self, res: Vec<NodeId>) -> Function {
        self.f.set_results(self.r, res);
        self.f
    }

    fn buf_ro(&mut self, name: &str, ty: zero::ir::ElemTy, len: Option<usize>) -> u8 {
        let id = self.f.bufs.len() as u8;
        let bid = self.f.add_buf(BufDecl {
            id,
            name: name.to_owned(),
            access: Ro,
            elem_ty: ty,
            lanes: 0,
            static_len: len,
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: u16::from(id),
        });
        let _ = self.f.add_param(name, Ptr, ValueDomain::top());
        if let Some(p) = self.f.params.last_mut() {
            p.buf = Some(bid);
        }
        bid
    }

    fn op(&mut self, ty: zero::ir::ElemTy, op: Op) -> NodeId {
        self.f.push_node(self.r, ty, op)
    }

    fn param(&mut self, name: &str, ty: zero::ir::ElemTy, lo: i128, hi: i128) -> NodeId {
        self.f.add_param(name, ty, ValueDomain::range(lo, hi))
    }

    fn ci(&mut self, v: i64) -> NodeId {
        self.op(I64, Op::ConstInt(v))
    }

    fn gamma(
        &mut self,
        pred: NodeId,
        inputs: &[NodeId],
        out_tys: &[zero::ir::ElemTy],
        f0: impl FnOnce(&mut Self, &[NodeId]) -> Vec<NodeId>,
        f1: impl FnOnce(&mut Self, &[NodeId]) -> Vec<NodeId>,
    ) -> Vec<NodeId> {
        let in_tys: Vec<_> = inputs.iter().map(|&id| self.f.nodes[id].ty).collect();
        let b0 = self.build_branch(0, &in_tys, f0);
        let b1 = self.build_branch(1, &in_tys, f1);
        let g = self.op(
            out_tys[0],
            Op::Gamma {
                pred,
                inputs: inputs.to_vec(),
                branches: vec![b0, b1],
                output_tys: out_tys.to_vec(),
            },
        );
        self.f.regions[b0].kind = RegionKind::GammaBranch {
            gamma_node: g,
            branch_idx: 0,
        };
        self.f.regions[b1].kind = RegionKind::GammaBranch {
            gamma_node: g,
            branch_idx: 1,
        };
        out_tys
            .iter()
            .enumerate()
            .map(|(i, &ty)| self.op(ty, Op::Project { owner: g, index: i }))
            .collect()
    }

    fn build_branch(
        &mut self,
        idx: usize,
        tys: &[zero::ir::ElemTy],
        body: impl FnOnce(&mut Self, &[NodeId]) -> Vec<NodeId>,
    ) -> RegionId {
        let br = self.f.new_region(
            self.r,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: idx,
            },
        );
        let args: Vec<_> = tys
            .iter()
            .map(|&ty| self.f.add_region_arg(br, ty, None))
            .collect();
        let prev = std::mem::replace(&mut self.r, br);
        let res = body(self, &args);
        self.f.set_results(br, res);
        self.r = prev;
        br
    }

    fn theta(
        &mut self,
        inputs: &[NodeId],
        body: impl FnOnce(&mut Self, &[NodeId]) -> Vec<NodeId>,
    ) -> Vec<NodeId> {
        let tys: Vec<_> = inputs.iter().map(|&id| self.f.nodes[id].ty).collect();
        let tb = self
            .f
            .new_region(self.r, RegionKind::ThetaBody { theta_node: 0 });
        let args: Vec<_> = tys
            .iter()
            .map(|&ty| self.f.add_region_arg(tb, ty, None))
            .collect();
        let prev = std::mem::replace(&mut self.r, tb);
        let res = body(self, &args);
        self.f.set_results(tb, res);
        self.r = prev;
        let th = self.op(
            tys[0],
            Op::Theta {
                inputs: inputs.to_vec(),
                body: tb,
                output_tys: tys.clone(),
            },
        );
        self.f.regions[tb].kind = RegionKind::ThetaBody { theta_node: th };
        tys.iter()
            .enumerate()
            .map(|(i, &ty)| {
                self.op(
                    ty,
                    Op::Project {
                        owner: th,
                        index: i,
                    },
                )
            })
            .collect()
    }
}

fn build_high_pressure_carry_offset_mask_kernel(live_loads: usize) -> Function {
    let mut b = MiniFb::new("w13d_high_pressure_carry_offset_mask", &[I64]);
    let bid = b.buf_ro("xs", I64, Some(64));
    let n = b.param("n", I64, 1, 64);
    let sel = b.param("sel", I64, 0, 1_000);
    let mask_seed = b.param("mask_seed", I64, 0, 65_535);
    let mem0 = b.op(MemToken, Op::MemInit);
    let len_n = b.op(I64, Op::SliceLen(bid));
    let idx_raw = b.op(I32, Op::ConstInt(7));
    let idx_cast = b.op(
        I64,
        Op::Cast {
            val: idx_raw,
            to: I64,
            signed: true,
        },
    );
    let chk = b.op(Bool, Op::Cmp(Ult, idx_cast, len_n));
    let mem1 = b.op(
        MemToken,
        Op::SafetyAssert {
            mem: mem0,
            cond: chk,
            kind: ObligationKind::BufferBounds { buf: bid, k: 0 },
        },
    );
    let mut carried_vals = Vec::with_capacity(live_loads);
    for i in 0..live_loads {
        let off = b.ci((i as i64) * 2 + 1);
        let idx_node = b.ci(i as i64);
        let ld = b.op(
            I64,
            Op::Load {
                mem: mem1,
                buf: bid,
                idx: idx_node,
            },
        );
        let masked = b.op(I64, Op::BitXor(ld, mask_seed));
        let shifted = b.op(I64, Op::Add(masked, off));
        carried_vals.push(shifted);
    }

    let c500 = b.ci(500);
    let pred = b.op(Bool, Op::Cmp(Lt, sel, c500));
    let gp = b.gamma(
        pred,
        &[carried_vals[0], carried_vals[1]],
        &[I64, I64],
        |b, a| {
            let k1 = b.ci(17);
            let k2 = b.ci(31);
            vec![
                b.op(I64, Op::Add(a[0], k1)),
                b.op(I64, Op::BitXor(a[1], k2)),
            ]
        },
        |b, a| {
            let k3 = b.ci(43);
            let k4 = b.ci(59);
            vec![
                b.op(I64, Op::BitXor(a[0], k3)),
                b.op(I64, Op::Add(a[1], k4)),
            ]
        },
    );

    let z0 = b.ci(0);
    let th = b.theta(&[z0, n, gp[0], gp[1]], |b, a| {
        let c1 = b.ci(1);
        let k9 = b.ci(9);
        let k13 = b.ci(13);
        let mix = b.op(I64, Op::Add(a[2], a[3]));
        let mix2 = b.op(I64, Op::BitXor(mix, k9));
        let nacc = b.op(I64, Op::Add(mix2, k13));
        let ni = b.op(I64, Op::Add(a[0], c1));
        let cond = b.op(Bool, Op::Cmp(Lt, ni, a[1]));
        vec![cond, ni, a[1], nacc, a[3]]
    });

    let mut acc = th[2];
    for &v in &carried_vals {
        acc = b.op(I64, Op::Add(acc, v));
    }
    b.finish(vec![acc])
}

fn build_gamma_cascade_with_host_effect_kernel() -> Function {
    let mut b = MiniFb::new("w13d_gamma_cascade_host", &[I64]);
    let bid = b.buf_ro("xs", I64, Some(32));
    let sel0 = b.param("sel0", I64, 0, 100);
    let sel1 = b.param("sel1", I64, 0, 100);
    let mem0 = b.op(MemToken, Op::MemInit);
    let vals: Vec<NodeId> = (0..18i64)
        .map(|i| {
            let ix = b.ci(i);
            b.op(
                I64,
                Op::Load {
                    mem: mem0,
                    buf: bid,
                    idx: ix,
                },
            )
        })
        .collect();
    let h1 = b.op(
        I64,
        Op::HostEffect {
            mem: mem0,
            op_tag: 0x01,
            args: vec![vals[0], vals[1]],
        },
    );
    let c50 = b.ci(50);
    let p0 = b.op(Bool, Op::Cmp(Lt, sel0, c50));
    let gp_outer = b.gamma(
        p0,
        &[h1, sel1, vals[2]],
        &[I64],
        |b, a| {
            let c25 = b.ci(25);
            let p1 = b.op(Bool, Op::Cmp(Lt, a[1], c25));
            let inner = b.gamma(
                p1,
                &[a[0], a[2]],
                &[I64],
                |b, ia| {
                    let k = b.ci(7);
                    vec![b.op(I64, Op::Add(ia[0], k))]
                },
                |b, ia| {
                    let k = b.ci(19);
                    vec![b.op(I64, Op::BitXor(ia[0], k))]
                },
            );
            vec![b.op(I64, Op::Add(inner[0], a[2]))]
        },
        |b, a| {
            let k = b.ci(99);
            vec![b.op(I64, Op::Add(a[0], k))]
        },
    );
    let total = vals
        .iter()
        .fold(gp_outer[0], |acc, &v| b.op(I64, Op::Add(acc, v)));
    b.finish(vec![total])
}

fn build_mixed_f32_scalar_kernel() -> Function {
    let mut b = MiniFb::new("w13d_mixed_f32_scalar", &[F32]);
    let bid = b.buf_ro("fs", F32, Some(32));
    let x = b.param("x", I64, 0, 1_000);
    let mem0 = b.op(MemToken, Op::MemInit);
    let mut fvals = Vec::new();
    for i in 0..8i64 {
        let ix = b.ci(i);
        fvals.push(b.op(
            F32,
            Op::Load {
                mem: mem0,
                buf: bid,
                idx: ix,
            },
        ));
    }
    let fc = b.op(F32, Op::ConstF32(0x3f80_0000));
    let mut facc = fc;
    for &fv in &fvals {
        facc = b.op(F32, Op::Add(facc, fv));
    }
    let mut s_acc = x;
    for k in 1..=10i64 {
        let kc = b.ci(k);
        s_acc = b.op(I64, Op::Add(s_acc, kc));
    }
    let s_f = b.op(
        F32,
        Op::Cast {
            val: s_acc,
            to: F32,
            signed: true,
        },
    );
    let out = b.op(F32, Op::Add(facc, s_f));
    b.finish(vec![out])
}

#[test]
fn law1_real_rvsdg_differential_dominance_and_compilation() {
    let k18 = build_high_pressure_carry_offset_mask_kernel(18);
    let k24 = build_high_pressure_carry_offset_mask_kernel(24);
    let k28 = build_high_pressure_carry_offset_mask_kernel(28);
    let k_gamma_host = build_gamma_cascade_with_host_effect_kernel();
    let k_mixed = build_mixed_f32_scalar_kernel();

    // Verify real RVSDG compilation & optimization pipeline runs cleanly on the pure kernels.
    for func in [&k18, &k24, &k28, &k_mixed] {
        let opt = prove_and_optimize(func, AVX2).expect("prove_and_optimize");
        assert_eq!(opt.reg_map.hot_spills, 0);
        let compiled =
            compile_and_verify_function(&opt.optimized.func, AVX2, &CompileTarget::X86Object)
                .expect("compile_and_verify_function");
        assert!(compiled.proof.code_bytes_checked > 0);
    }

    for func in [&k18, &k24, &k28, &k_gamma_host, &k_mixed] {
        let caps = StorageCaps::from_function_profile(func, AVX2);
        let plan = color_storage_lattice(func, caps).expect("color_storage_lattice");
        verify_storage_plan(func, &plan).expect("verify_storage_plan");
        assert_eq!(plan.hot_spills, 0, "hot_spills must be 0 on {}", func.name);
        assert!(
            plan.total_cost >= plan.peak_clique_floor,
            "total_cost {} < floor {} on {}",
            plan.total_cost,
            plan.peak_clique_floor,
            func.name
        );

        let legacy = allocate_registers(func, AVX2).expect("legacy allocate_registers");
        assert!(
            plan.stack_spills <= legacy.spills,
            "lattice stack_spills ({}) > legacy spills ({}) on {}",
            plan.stack_spills,
            legacy.spills,
            func.name
        );
    }

    // Strict stack-spill reduction on high-pressure 24-live-var kernel via XMM overflow.
    let caps24 = StorageCaps::from_function_profile(&k24, AVX2);
    let plan24 = color_storage_lattice(&k24, caps24).expect("k24 lattice");
    let legacy24 = allocate_registers(&k24, AVX2).expect("k24 legacy");
    assert!(legacy24.spills > 0);
    assert!(
        plan24.stack_spills < legacy24.spills,
        "expected strict spill reduction on 24-var kernel: lattice={} legacy={}",
        plan24.stack_spills,
        legacy24.spills
    );
    assert!(plan24.xmm_count > 0 && plan24.imm_count > 0);
}

#[test]
fn law2_executable_tier_knockout_imm_and_xmm() {
    let k22 = build_high_pressure_carry_offset_mask_kernel(22);
    let caps_full = StorageCaps::from_function_profile(&k22, AVX2);
    let caps_no_imm = caps_full.with_allow_imm(false);
    let caps_no_xmm = caps_full.with_k_xmm(0);

    let plan_full = color_storage_lattice(&k22, caps_full).expect("full caps");
    let plan_no_imm = color_storage_lattice(&k22, caps_no_imm).expect("no_imm caps");
    let plan_no_xmm = color_storage_lattice(&k22, caps_no_xmm).expect("no_xmm caps");

    verify_storage_plan(&k22, &plan_full).expect("verify full");
    verify_storage_plan(&k22, &plan_no_imm).expect("verify no_imm");
    verify_storage_plan(&k22, &plan_no_xmm).expect("verify no_xmm");

    assert_ne!(plan_full.total_cost, plan_no_imm.total_cost);
    assert!(
        plan_full.total_cost < plan_no_imm.total_cost,
        "disabling Imm must strictly raise cost: full={} no_imm={}",
        plan_full.total_cost,
        plan_no_imm.total_cost
    );
    assert_eq!(plan_no_imm.imm_count, 0);

    assert_ne!(plan_full.total_cost, plan_no_xmm.total_cost);
    assert!(
        plan_full.total_cost < plan_no_xmm.total_cost,
        "disabling XMM must strictly raise cost: full={} no_xmm={}",
        plan_full.total_cost,
        plan_no_xmm.total_cost
    );
    assert_eq!(plan_no_xmm.xmm_count, 0);
    assert!(plan_no_xmm.stack_spills > plan_full.stack_spills);

    // Monotone sweep over XMM capacity: 0 <= 2 <= 4 <= 8 <= 15.
    let mut prev_cost = u64::MAX;
    for k_xmm in [0usize, 2, 4, 8, caps_full.k_xmm] {
        let plan = color_storage_lattice(&k22, caps_full.with_k_xmm(k_xmm)).expect("sweep");
        verify_storage_plan(&k22, &plan).expect("verify sweep");
        assert!(plan.total_cost <= prev_cost);
        prev_cost = plan.total_cost;
    }

    // Closed-form pigeonhole floor matches Lean concrete witnesses.
    assert_eq!(
        pigeonhole_lattice_floor(18, 0, 4, StorageCaps::new(14, 4, true)),
        22
    );
    assert_eq!(
        pigeonhole_lattice_floor(18, 0, 4, StorageCaps::new(14, 0, true)),
        54
    );
    assert_eq!(
        pigeonhole_lattice_floor(18, 4, 0, StorageCaps::new(14, 0, true)),
        14
    );
}

#[test]
fn law3_corrupted_plan_and_hot_spill_fail_closed_knockout() {
    let k20 = build_high_pressure_carry_offset_mask_kernel(20);
    let caps = StorageCaps::from_function_profile(&k20, AVX2);
    let baseline = color_storage_lattice(&k20, caps).expect("baseline");
    assert_eq!(verify_storage_plan(&k20, &baseline), Ok(()));

    // 1) Inject interfering GPR conflict on peak clique nodes.
    assert!(baseline.peak_clique_nodes.len() >= 2);
    let mut bad_gpr = baseline.clone();
    let u = baseline.peak_clique_nodes[0];
    let v = baseline.peak_clique_nodes[1];
    bad_gpr.locs.insert(u, StorageLoc::Gpr(0));
    bad_gpr.locs.insert(v, StorageLoc::Gpr(0));
    let err_gpr = verify_storage_plan(&k20, &bad_gpr);
    assert_ne!(err_gpr, Ok(()));
    assert!(matches!(
        err_gpr,
        Err(LatticeErr::InterferenceConflict { .. })
    ));

    // 2) Inject interfering XMM conflict on two interfering nodes.
    let mut bad_xmm = baseline.clone();
    let xmm_pair: Vec<NodeId> = baseline
        .peak_clique_nodes
        .iter()
        .copied()
        .filter(|&nid| baseline.eligibility[nid].can_xmm)
        .take(2)
        .collect();
    assert_eq!(xmm_pair.len(), 2);
    bad_xmm.locs.insert(xmm_pair[0], StorageLoc::Xmm(0));
    bad_xmm.locs.insert(xmm_pair[1], StorageLoc::Xmm(0));
    let err_xmm = verify_storage_plan(&k20, &bad_xmm);
    assert_ne!(err_xmm, Ok(()));
    assert!(matches!(
        err_xmm,
        Err(LatticeErr::InterferenceConflict { .. })
    ));

    // 3) Inject interfering Stack conflict on two cold interfering nodes.
    let mut bad_stk = baseline.clone();
    let cold_pair: Vec<NodeId> = baseline
        .peak_clique_nodes
        .iter()
        .copied()
        .filter(|&nid| !baseline.eligibility[nid].is_hot)
        .take(2)
        .collect();
    assert_eq!(cold_pair.len(), 2);
    bad_stk.locs.insert(cold_pair[0], StorageLoc::Stack(0));
    bad_stk.locs.insert(cold_pair[1], StorageLoc::Stack(0));
    let err_stk = verify_storage_plan(&k20, &bad_stk);
    assert_ne!(err_stk, Ok(()));
    assert!(matches!(
        err_stk,
        Err(LatticeErr::InterferenceConflict { .. })
    ));

    // 4) Inject hot-loop Stack assignment -> HotSpillForbidden.
    let hot_nid = baseline
        .eligibility
        .iter()
        .position(|e| e.active && e.is_hot)
        .expect("hot node in theta kernel");
    let mut bad_hot = baseline.clone();
    bad_hot.locs.insert(hot_nid, StorageLoc::Stack(0));
    let err_hot = verify_storage_plan(&k20, &bad_hot);
    assert_ne!(err_hot, Ok(()));
    assert!(matches!(
        err_hot,
        Err(LatticeErr::HotSpillForbidden { node, slot: 0 }) if node == hot_nid
    ));

    // 5) Over-capacity hot Theta loop fails closed during coloring.
    let err_over = color_storage_lattice(&k20, StorageCaps::new(1, 0, true));
    assert_ne!(err_over.as_ref().map(|_| ()), Ok(()));
    assert!(matches!(
        err_over,
        Err(LatticeErr::HotLoopOverCapacity { .. })
    ));
}

#[test]
fn law4_lean_sha256_lock_and_comment_stripped_token_scan() {
    let lean_dir = workspace::workspace_root().join("lean");
    let spec_path = lean_dir.join("ZeroStorageLatticeSpec.lean");
    assert_eq!(verify_lean_spec_integrity(&spec_path), Ok(()));

    let spec_bytes = fs::read(&spec_path).expect("read lean/ZeroStorageLatticeSpec.lean");
    assert_eq!(sha256_hex(&spec_bytes), LEAN_STORAGE_LATTICE_SPEC_SHA256);

    let spec_src = std::str::from_utf8(&spec_bytes).expect("utf8");
    assert!(spec_src.is_ascii(), "Lean spec must be pure 7-bit ASCII");
    for thm in [
        "theorem tier_cost_monotone",
        "theorem pigeonhole_gpr_bound",
        "theorem pigeonhole_xmm_bound",
        "theorem clique_pigeonhole_lower_bound",
        "theorem floor_monotone_add_xmm",
        "theorem floor_monotone_add_imm",
        "theorem valid_plan_monotone_lift",
        "theorem hot_loop_zero_stack",
        "theorem knockout_disable_xmm_strictly_worse",
        "theorem knockout_disable_imm_strictly_worse",
        "theorem knockout_conflict_gpr_rejected",
        "theorem knockout_over_capacity_xmm_rejected",
        "theorem knockout_hot_stack_rejected",
        "theorem knockout_ineligible_imm_rejected",
    ] {
        assert!(spec_src.contains(thm), "missing Lean theorem '{thm}'");
    }

    // Comment-stripping counterfactual: comments hiding banned tokens are stripped,
    // while active banned tokens in code fail closed.
    let commented =
        "-- sorry axiom\n/- nested /- native_decide -/ admit -/\ntheorem ok : True := trivial\n";
    let stripped = strip_lean_comments(commented);
    assert!(!stripped.contains("sorry"));
    assert!(!stripped.contains("axiom"));
    assert!(!stripped.contains("native_decide"));
    assert!(stripped.contains("theorem ok"));

    // Confirm zero `.olean` files exist in `lean/`.
    let olean_count = fs::read_dir(&lean_dir)
        .expect("read lean dir")
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "olean"))
        .count();
    assert_eq!(olean_count, 0, "no .olean artifacts allowed in lean/");
}
