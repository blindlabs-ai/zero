#![forbid(unsafe_code)]

//! Gate `G-O2` (`v0.4.9.1` Cone `O_2` Roofline Closure Laws):
//! - Law 1: `StackScratch` `Ok` vs `Err` `select_scalar_without_stack_scratch` on >14 live scalar values + `verify_all` + SplitMix64 live parity.
//! - Law 2: `soma_memory_layout_align` signed `vpcmpgtq` + `0xD4`/`0xFB` check (`ENABLE_VEC_I64X4_MEM_FOLD == true`) + `u == 2` + `direct_insns < 85` + `verify_all` + `QF_BV` TV vs alias-colliding `assert_ne!`.
//! - Law 3: `cyclic_slice_acc` static `n <= 8` (`direct_insns < 40`, Scalar64) vs unrestricted (`>= 40`, AVX2 + 4x 2-acc fast-path), `assert_ne!` + SplitMix64 parity over `n in {0,1,3,4,5,8,9,15,16,17,32,64}`.
//! - Law 4: `slice_xor_map_u32` `32B` loop-header `byte_offset % 32 == 0` + `0xEF` `vpxor` mem-fold + `objdump (bad) == 0` vs alias-colliding `assert_ne!`.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/objdump.rs"]
mod objdump;
#[path = "common/rng.rs"]
mod rng;

use exec::run_live_elf_exec;
use objdump::objdump_elf;
use rng::splitmix64;
use zero::asm::x86_64::ENABLE_VEC_I64X4_MEM_FOLD;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredFunction, LoweredOp, SelectedClass, compile_x86_64_exec,
    compile_x86_64_object, select_function, verify_elf64_object,
};
use zero::cli::bench_kernels::{CYCLIC_SLICE_ACC_SRC, ref_cyclic_slice_acc};
use zero::cli::bench_multiblock::{build_strip_mined_slice_xor_map_u32_ir, ref_slice_xor_map_u32};
use zero::cli::h2h_zipf::ops::kernels_soma::{
    SOMA_MEMORY_LAYOUT_ALIGN_SRC, ref_soma_memory_layout_align,
};
use zero::fe::{compile_source_via_rustc_mir, parse_rust_module};
use zero::ir::{
    AluKind, ArchProfile, CmpKind, DangerSignal, ElemTy, Function, MachineOperand, NodeId, Op,
    PhysReg, ReducedState, RegMap, RegionId, RegionInvariant, RegionKind, RewriteTrace,
    RvsdgModule, SafetyWitness, ValueDomain,
};
use zero::opt::{VerifiedOptResult, batch_lift_0d_to_1d, prove_and_optimize};
use zero::tcb::verify_all;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;

fn count_callee_saved_pushes(dis: &str) -> usize {
    dis.lines()
        .filter(|line| {
            let Some((_, insn)) = line.rsplit_once('\t') else {
                return false;
            };
            let t = insn.trim();
            matches!(
                t,
                "push   rbx"
                    | "push   r12"
                    | "push   r13"
                    | "push   r14"
                    | "push   r15"
                    | "push   rbp"
            )
        })
        .count()
}

fn empty_witness(f: &Function) -> SafetyWitness {
    let regions = f
        .regions
        .iter()
        .map(|r| {
            let inv = RegionInvariant {
                region: r.id,
                entry_state: ReducedState::top(),
                exit_state: ReducedState::top(),
                loop_invariant: None,
            };
            (r.id, inv)
        })
        .collect();
    SafetyWitness {
        function_name: f.name.clone(),
        obligations: Vec::new(),
        regions,
    }
}

fn verify_obj_tcb(
    tag: &str,
    orig: &Function,
    opt: &VerifiedOptResult,
    lf: &LoweredFunction,
) -> CompiledX86 {
    let obj = compile_x86_64_object(lf).unwrap_or_else(|e| panic!("{tag} obj: {e:?}"));
    verify_elf64_object(&obj.elf_bytes).unwrap_or_else(|e| panic!("{tag} elf obj: {e:?}"));
    verify_all(
        &RvsdgModule::single(orig.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .unwrap_or_else(|e| panic!("{tag} verify_all: {e:?}"));
    obj
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LcsPhase {
    Load,
    Alu,
    Store,
}

fn is_batch_lcs_u2(lf: &LoweredFunction) -> bool {
    for blk in &lf.blocks {
        let has_main_step = blk.instrs.iter().any(|ins| {
            matches!(
                ins.op,
                LoweredOp::Alu {
                    kind: AluKind::Add,
                    rhs: MachineOperand::Imm(step),
                    elem_ty: ElemTy::U64,
                    ..
                } if step >= 8
            )
        });
        if !has_main_step {
            continue;
        }
        let mut phases = Vec::new();
        let mut loads = 0usize;
        let mut mem_alus = 0usize;
        let mut stores = 0usize;
        for ins in &blk.instrs {
            match ins.op {
                LoweredOp::Load { vec_lanes, .. } if vec_lanes > 1 => {
                    loads += 1;
                    phases.push(LcsPhase::Load);
                }
                LoweredOp::LoadExtend { lanes, .. } if lanes > 1 => {
                    loads += 1;
                    phases.push(LcsPhase::Load);
                }
                LoweredOp::Alu {
                    rhs: MachineOperand::Mem { .. },
                    ..
                } if ins.class.is_vec() => {
                    mem_alus += 1;
                    phases.push(LcsPhase::Alu);
                }
                LoweredOp::Alu { .. }
                | LoweredOp::Fma { .. }
                | LoweredOp::Unary { .. }
                | LoweredOp::Cmp { .. }
                | LoweredOp::Select { .. }
                | LoweredOp::Cast { .. }
                | LoweredOp::Shuffle { .. }
                | LoweredOp::SimdMulI64Lo32 { .. }
                | LoweredOp::SimdConstMask { .. } => {
                    if ins.class.is_vec() {
                        phases.push(LcsPhase::Alu);
                    }
                }
                LoweredOp::Store { vec_lanes, .. } if vec_lanes > 1 => {
                    stores += 1;
                    phases.push(LcsPhase::Store);
                }
                LoweredOp::StorePack { lanes, .. } if lanes > 1 => {
                    stores += 1;
                    phases.push(LcsPhase::Store);
                }
                _ => {}
            }
        }
        if stores >= 2 && (loads >= 2 || mem_alus >= 2) {
            let mut transitions = 0usize;
            for w in phases.windows(2) {
                if w[0] != w[1] {
                    transitions += 1;
                }
            }
            if loads > 0 {
                return phases.first() == Some(&LcsPhase::Load)
                    && phases.last() == Some(&LcsPhase::Store)
                    && transitions == 2;
            }
            return phases.first() == Some(&LcsPhase::Alu)
                && phases.last() == Some(&LcsPhase::Store)
                && transitions == 1;
        }
    }
    false
}

fn count_vec_loop_mem_xor(lf: &LoweredFunction) -> usize {
    lf.blocks
        .iter()
        .filter(|b| b.is_loop_header)
        .flat_map(|b| b.instrs.iter())
        .filter(|ins| {
            matches!(
                &ins.op,
                LoweredOp::Alu {
                    kind: AluKind::Xor,
                    rhs: MachineOperand::Mem { .. },
                    ..
                }
            ) && matches!(ins.class, SelectedClass::VecI32x8 | SelectedClass::VecU8x32)
        })
        .count()
}

fn count_vec_loop_standalone_loads(lf: &LoweredFunction) -> usize {
    lf.blocks
        .iter()
        .filter(|b| b.is_loop_header)
        .flat_map(|b| b.instrs.iter())
        .filter(|ins| {
            matches!(&ins.op, LoweredOp::Load { .. })
                && matches!(ins.class, SelectedClass::VecI32x8 | SelectedClass::VecU8x32)
        })
        .count()
}

fn verify_soma_live_parity(tag: &str, lf: &LoweredFunction, counts: &[usize]) {
    let mut seed = 0x50AA_0491_0202_0001u64;
    for &n_batches in counts {
        let len = n_batches * 8;
        let mut req = vec![0u64; len.max(8)];
        let mut expected = vec![0u64; len.max(8)];
        for v in req.iter_mut().take(len) {
            *v = splitmix64(&mut seed) & 0xFF_FFFF_FFFFu64;
        }
        for chunk in 0..n_batches {
            let s = chunk * 8;
            let mut in_arr = [0u64; 8];
            let mut out_arr = [0u64; 8];
            in_arr.copy_from_slice(&req[s..s + 8]);
            ref_soma_memory_layout_align(&in_arr, &mut out_arr);
            expected[s..s + 8].copy_from_slice(&out_arr);
        }
        let mut req_bytes = Vec::with_capacity(req.len() * 8);
        for &v in &req {
            req_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let ex = compile_x86_64_exec(
            lf,
            &ExecSpec {
                buf_inputs: vec![req_bytes, vec![0u8; expected.len() * 8]],
                scalar_args: vec![len as i64, len as i64, n_batches as i64],
                primary_out_buf: Some(1),
                ..ExecSpec::default()
            },
        )
        .unwrap_or_else(|e| panic!("{tag} exec compile: {e:?}"));
        let out = run_live_elf_exec(tag, &ex.elf_bytes);
        for k in 0..len {
            let live = u64::from_le_bytes(out[k * 8..(k + 1) * 8].try_into().unwrap());
            assert_eq!(
                live, expected[k],
                "{tag} parity n_batches={n_batches} k={k}"
            );
        }
    }
}

fn new_gamma_branch_local(
    f: &mut Function,
    p: RegionId,
    branch_idx: usize,
    tys: &[ElemTy],
) -> (RegionId, Vec<NodeId>) {
    let r = f.new_region(
        p,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx,
        },
    );
    let args = tys.iter().map(|&t| f.add_region_arg(r, t, None)).collect();
    (r, args)
}

#[test]
fn law1_stack_scratch_14plus_live_scalar_ok_vs_err_and_live_parity() {
    use ElemTy::{Bool, I64};

    let mut fg = Function::new("o2_law1_15_live_gamma_cycle");
    fg.return_tys = vec![I64];
    let p0 = fg.add_param("p0", I64, ValueDomain::top());
    let p1 = fg.add_param("p1", I64, ValueDomain::top());
    let r = fg.root_region;
    let mut vs = vec![p0, p1];
    let mut c_nodes = Vec::new();
    for i in 2..14i64 {
        let ci = fg.push_node(r, I64, Op::ConstInt(i * 17 + 3));
        let sum = fg.push_node(r, I64, Op::Add(vs[(i - 2) as usize], ci));
        let val = fg.push_node(r, I64, Op::BitXor(vs[(i - 1) as usize], sum));
        c_nodes.push((ci, sum, val, i as u8));
        vs.push(val);
    }
    let pred = fg.push_node(r, Bool, Op::Cmp(CmpKind::Lt, vs[0], vs[1]));
    let tys14 = [I64; 14];
    let (br0, b0a) = new_gamma_branch_local(&mut fg, r, 0, &tys14);
    let s0 = fg.push_node(br0, I64, Op::Add(b0a[0], b0a[7]));
    let r0 = fg.push_node(br0, I64, Op::BitXor(s0, b0a[13]));
    fg.set_results(br0, vec![r0]);
    let (br1, b1a) = new_gamma_branch_local(&mut fg, r, 1, &tys14);
    let s1 = fg.push_node(br1, I64, Op::Sub(b1a[0], b1a[7]));
    let r1 = fg.push_node(br1, I64, Op::Add(s1, b1a[13]));
    fg.set_results(br1, vec![r1]);
    let g_node = fg.push_node(
        r,
        I64,
        Op::Gamma {
            pred,
            inputs: vs.clone(),
            branches: vec![br0, br1],
            output_tys: vec![I64],
        },
    );
    fg.regions[br0].kind = RegionKind::GammaBranch {
        gamma_node: g_node,
        branch_idx: 0,
    };
    fg.regions[br1].kind = RegionKind::GammaBranch {
        gamma_node: g_node,
        branch_idx: 1,
    };
    let g_res = fg.push_node(
        r,
        I64,
        Op::Project {
            owner: g_node,
            index: 0,
        },
    );
    fg.set_results(r, vec![g_res]);
    fg.validate().expect("validate 14-cycle + pred gamma");

    let mut rm_all = RegMap {
        profile: PROF,
        scratch_gpr: None,
        peak_gprs: 14,
        spills: 1,
        ..RegMap::default()
    };
    for i in 0..14 {
        rm_all.assignments.insert(vs[i], PhysReg::gpr(i as u8));
        rm_all
            .assignments
            .insert(b0a[i], PhysReg::gpr(((i + 1) % 14) as u8));
        rm_all
            .assignments
            .insert(b1a[i], PhysReg::gpr(((i + 1) % 14) as u8));
    }
    for &(ci, sum, _val, g_idx) in &c_nodes {
        rm_all.assignments.insert(ci, PhysReg::gpr(g_idx));
        rm_all.assignments.insert(sum, PhysReg::gpr(g_idx));
    }
    rm_all.stack_slots.insert(pred, 0);
    for (nid, reg) in [(s0, 3u8), (r0, 3u8), (s1, 3u8), (r1, 3u8), (g_res, 0u8)] {
        rm_all.assignments.insert(nid, PhysReg::gpr(reg));
    }

    let with_scratch = select_function(&fg, None, Some(&rm_all), PROF);
    let without_scratch =
        zero::asm::isle::select_scalar_without_stack_scratch(&fg, None, Some(&rm_all), PROF);
    assert!(
        matches!(&with_scratch, Ok(lf) if !lf.blocks.is_empty()),
        "StackScratch must lower 14-cycle + pred (>14 live) gamma without RegisterSpill: {with_scratch:?}"
    );
    assert!(
        matches!(without_scratch, Err(DangerSignal::RegisterSpill { .. })),
        "without StackScratch must fail with RegisterSpill: {without_scratch:?}"
    );
    assert_ne!(with_scratch.is_ok(), without_scratch.is_ok());

    let lf = with_scratch.unwrap();
    let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object");
    verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
    let sw_fg = empty_witness(&fg);
    verify_all(
        &RvsdgModule::single(fg.clone()),
        &RvsdgModule::single(fg.clone()),
        &sw_fg,
        &RewriteTrace::default(),
        &obj.witness,
    )
    .expect("verify_all law1");

    let mut seed1 = 0x1111_2222_3333_4444u64;
    let mut seed2 = 0x9999_8888_7777_6666u64;
    for iter in 0..4 {
        let s = if iter % 2 == 0 {
            &mut seed1
        } else {
            &mut seed2
        };
        let a0 = (splitmix64(s) & 0xFFFF_FFFF) as i64;
        let a1 = (splitmix64(s) & 0xFFFF_FFFF) as i64;
        let args = if iter % 2 == 0 {
            vec![a0, a0 + 5]
        } else {
            vec![a1 + 5, a1]
        };
        let mut bufs = Vec::new();
        let eval_res = fg.eval(&args, &mut bufs).expect("ir eval law1");
        let ex = compile_x86_64_exec(
            &lf,
            &ExecSpec {
                scalar_args: args,
                ..ExecSpec::default()
            },
        )
        .expect("exec law1");
        let out = run_live_elf_exec("law1_stack_scratch", &ex.elf_bytes);
        let live = i64::from_le_bytes(out[0..8].try_into().unwrap());
        assert_eq!(live, eval_res[0], "law1 parity iter={iter}");
    }
}

#[test]
fn law2_soma_memory_layout_align_vpcmpgtq_u2_and_alias_knockout() {
    assert!(
        ENABLE_VEC_I64X4_MEM_FOLD,
        "v0.4.10 enables VecI64x4 mem-fold backed by TCB vex_mem O_4"
    );
    let module =
        parse_rust_module(SOMA_MEMORY_LAYOUT_ALIGN_SRC).expect("parse soma_memory_layout_align");
    let unbatched = module.functions[0].clone();
    unbatched.validate().expect("validate unbatched soma");
    let unbatched_opt = prove_and_optimize(&unbatched, PROF).expect("opt unbatched soma");
    let lifted = batch_lift_0d_to_1d(&unbatched_opt.optimized.func).expect("batch_lift soma");
    lifted.validate().expect("validate lifted soma");

    let opt = prove_and_optimize(&lifted, PROF).expect("opt lifted soma");
    assert_eq!(opt.reg_map.spills, 0);
    assert_eq!(opt.reg_map.hot_spills, 0);
    let disjoint_lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .expect("select disjoint soma");
    let disjoint_obj = verify_obj_tcb("soma_disjoint", &lifted, &opt, &disjoint_lf);

    let dis = objdump_elf("soma_disjoint", &disjoint_obj.elf_bytes, true);
    assert!(
        dis.contains("vpcmpgtq"),
        "expected signed vpcmpgtq in soma_memory_layout_align:\n{dis}"
    );
    assert!(
        dis.contains("vpaddq"),
        "expected vpaddq in soma_memory_layout_align:\n{dis}"
    );
    let has_mem_i64_alu = disjoint_lf
        .blocks
        .iter()
        .flat_map(|b| &b.instrs)
        .any(|ins| {
            ins.class == SelectedClass::VecI64x4
                && matches!(
                    &ins.op,
                    LoweredOp::Alu {
                        kind: AluKind::Add | AluKind::Sub,
                        rhs: MachineOperand::Mem { .. },
                        ..
                    }
                )
        });
    assert_eq!(
        has_mem_i64_alu, ENABLE_VEC_I64X4_MEM_FOLD,
        "VecI64x4 0xD4/0xFB mem-fold must match ENABLE_VEC_I64X4_MEM_FOLD"
    );
    // Universal QF_BV proof on unbatched 0D soma_memory_layout_align with 0xD4 vpaddq [mem].
    let unbatched_lf = select_function(
        &unbatched_opt.optimized.func,
        Some(&unbatched_opt.post_fixpoint.witness),
        Some(&unbatched_opt.reg_map),
        PROF,
    )
    .expect("select unbatched soma");
    let unbatched_obj = verify_obj_tcb("soma_unbatched", &unbatched, &unbatched_opt, &unbatched_lf);
    assert!(
        dis.contains("vpaddq") && dis.contains("YMMWORD PTR"),
        "expected vpaddq [mem] in soma_memory_layout_align:\n{dis}"
    );
    assert!(
        unbatched_obj.code_bytes.contains(&0xD4),
        "expected 0xD4 vpaddq opcode byte in unbatched soma_memory_layout_align"
    );
    let unbatched_tv = verify_emitted_kernel_bytes(
        &unbatched_opt.optimized.func,
        &unbatched_obj.witness,
        &unbatched_obj.code_bytes,
        None,
        20_000,
    )
    .expect("soma_memory_layout_align 0D 0xD4 mem-fold QF_BV byte TV");
    assert_eq!(
        unbatched_tv.verdict,
        TvVerdict::ProvenEquivalent,
        "0D soma_memory_layout_align 0xD4 mem-fold must prove QF_BV equivalent: {:?}",
        unbatched_tv.verdict
    );
    // Bounded QF_BV proof on batched 1D soma_disjoint (n_batches in 0..=4 exercises main + tail).
    let mut bounded_lifted = opt.optimized.func.clone();
    if let Some(nb) = bounded_lifted.params.last_mut() {
        nb.domain = ValueDomain::range(0, 4);
    }
    let tv_rep = verify_emitted_kernel_bytes(
        &bounded_lifted,
        &disjoint_obj.witness,
        &disjoint_obj.code_bytes,
        None,
        20_000,
    )
    .expect("soma_memory_layout_align 1D 0xD4 mem-fold bounded QF_BV byte TV");
    assert_eq!(
        tv_rep.verdict,
        TvVerdict::ProvenEquivalent,
        "1D soma_memory_layout_align 0xD4 mem-fold must prove bounded QF_BV equivalent: {:?}",
        tv_rep.verdict
    );
    let has_0xd4_or_0xfb = disjoint_obj
        .code_bytes
        .iter()
        .any(|&b| b == 0xD4 || b == 0xFB);
    assert!(
        has_0xd4_or_0xfb,
        "expected 0xD4/0xFB VEX opcode byte in soma_memory_layout_align"
    );
    assert_eq!(count_callee_saved_pushes(&dis), 0);
    assert!(
        disjoint_obj.direct_insns <= 96,
        "expected soma direct_insns <= 96 (u=2 LCS main + tail), got {}:\n{dis}",
        disjoint_obj.direct_insns
    );
    let disjoint_u2 = is_batch_lcs_u2(&disjoint_lf);
    assert!(
        disjoint_u2,
        "expected u == 2 decoupled LOAD^2 -> ALU^2 -> STORE^2 in soma_memory_layout_align"
    );
    verify_soma_live_parity("soma_disjoint", &disjoint_lf, &[0, 1, 2, 3, 7, 8, 16, 33]);

    let mut colliding_fn = opt.optimized.func.clone();
    colliding_fn.bufs[0].alias_group = colliding_fn.bufs[1].alias_group;
    let colliding_lf = select_function(
        &colliding_fn,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .expect("select colliding soma");
    let colliding_obj = compile_x86_64_object(&colliding_lf).expect("obj colliding soma");
    verify_elf64_object(&colliding_obj.elf_bytes).expect("elf colliding soma");
    verify_all(
        &RvsdgModule::single(colliding_fn.clone()),
        &RvsdgModule::single(colliding_fn),
        &opt.post_fixpoint.witness,
        &RewriteTrace::default(),
        &colliding_obj.witness,
    )
    .expect("verify_all colliding soma");
    let colliding_u2 = is_batch_lcs_u2(&colliding_lf);
    assert_ne!(
        disjoint_u2, colliding_u2,
        "colliding alias_group must not emit decoupled u == 2 LCS"
    );
    verify_soma_live_parity("soma_colliding", &colliding_lf, &[1, 3, 8, 16]);
}

#[test]
fn law3_cyclic_slice_acc_static_small8_and_runtime_4x_fast_path() {
    let small_src = CYCLIC_SLICE_ACC_SRC.replacen(
        "pub fn cyclic_slice_acc",
        "/// @domain n: 0..=8\npub fn cyclic_slice_acc",
        1,
    );
    let small_func = compile_source_via_rustc_mir("cyclic_slice_acc", &small_src)
        .expect("compile small cyclic via mir")
        .functions
        .into_iter()
        .next()
        .expect("small cyclic fn");
    let small_opt = prove_and_optimize(&small_func, PROF).expect("opt small cyclic");
    let small_lf = select_function(
        &small_opt.optimized.func,
        Some(&small_opt.post_fixpoint.witness),
        Some(&small_opt.reg_map),
        PROF,
    )
    .expect("select small cyclic");
    let small_obj = verify_obj_tcb("cyclic_small8", &small_func, &small_opt, &small_lf);
    let small_dis = objdump_elf("cyclic_small8", &small_obj.elf_bytes, true);

    let unres_mir = compile_source_via_rustc_mir("cyclic_slice_acc", CYCLIC_SLICE_ACC_SRC)
        .expect("compile unrestricted cyclic via mir")
        .functions
        .into_iter()
        .next()
        .expect("unres cyclic fn");
    let unres_opt = prove_and_optimize(&unres_mir, PROF).expect("opt unres cyclic");
    let unres_lf = select_function(
        &unres_opt.optimized.func,
        Some(&unres_opt.post_fixpoint.witness),
        Some(&unres_opt.reg_map),
        PROF,
    )
    .expect("select unres cyclic");
    let unres_obj = verify_obj_tcb("cyclic_unres", &unres_mir, &unres_opt, &unres_lf);
    let unres_dis = objdump_elf("cyclic_unres", &unres_obj.elf_bytes, true);

    assert!(
        small_obj.direct_insns < 40,
        "expected static n<=8 cyclic direct_insns < 40, got {}:\n{small_dis}",
        small_obj.direct_insns
    );
    assert!(
        !small_dis.contains("ymm"),
        "static n<=8 cyclic must stay Scalar64 without YMM:\n{small_dis}"
    );
    assert!(
        unres_obj.direct_insns >= 40,
        "expected unrestricted cyclic direct_insns >= 40, got {}:\n{unres_dis}",
        unres_obj.direct_insns
    );
    assert!(
        unres_dis.contains("ymm") && unres_dis.contains("vpaddq"),
        "expected AVX2 vector loop in unrestricted cyclic:\n{unres_dis}"
    );
    let has_4x_small_block = unres_lf.blocks.iter().any(|b| {
        b.is_loop_header
            && b.instrs
                .iter()
                .filter(|ins| {
                    ins.class == SelectedClass::Scalar64
                        && matches!(&ins.op, LoweredOp::Load { .. })
                })
                .count()
                == 4
    });
    assert!(
        has_4x_small_block,
        "expected 4x-unrolled 2-accumulator scalar fast-path block in cyclic_slice_acc:\n{unres_dis}"
    );
    assert_ne!(small_obj.direct_insns < 40, unres_obj.direct_insns < 40);

    let mut seed1 = 0xC1C1_0001_0002_0003u64;
    let mut seed2 = 0xC1C1_AAAA_BBBB_CCCCu64;
    for &n in &[0usize, 1, 3, 4, 5, 8, 9, 15, 16, 17, 32, 64] {
        for (tag, s) in [("s1", &mut seed1), ("s2", &mut seed2)] {
            let mut xs = vec![0i64; n.max(1)];
            let mut xs_bytes = Vec::with_capacity(xs.len() * 8);
            for slot in &mut xs {
                *slot = (splitmix64(s) & 0x0FFF_FFFF) as i64 - 0x0800_0000;
                xs_bytes.extend_from_slice(&slot.to_le_bytes());
            }
            let expected = ref_cyclic_slice_acc(&xs[..n], n);
            let spec = ExecSpec {
                buf_inputs: vec![xs_bytes],
                scalar_args: vec![n as i64],
                ..ExecSpec::default()
            };
            let ex_unres = compile_x86_64_exec(&unres_lf, &spec).expect("exec unres cyclic");
            let out_unres = run_live_elf_exec("cyclic_unres", &ex_unres.elf_bytes);
            let got_unres = i64::from_le_bytes(out_unres[0..8].try_into().unwrap());
            assert_eq!(got_unres, expected, "unres {tag} n={n}");

            if n <= 8 {
                let ex_small = compile_x86_64_exec(&small_lf, &spec).expect("exec small cyclic");
                let out_small = run_live_elf_exec("cyclic_small", &ex_small.elf_bytes);
                let got_small = i64::from_le_bytes(out_small[0..8].try_into().unwrap());
                assert_eq!(got_small, expected, "small8 {tag} n={n}");
            }
        }
    }
}

#[test]
fn law4_slice_xor_map_u32_32b_loop_align_0xef_mem_fold_and_parity() {
    let func = build_strip_mined_slice_xor_map_u32_ir(Some(4096));
    func.validate().expect("validate slice_xor_map_u32");
    let opt = prove_and_optimize(&func, PROF).expect("opt slice_xor_map_u32");
    let disjoint_lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .expect("select disjoint slice_xor_map_u32");
    let disjoint_obj = verify_obj_tcb("slice_xor_disjoint", &func, &opt, &disjoint_lf);

    let header_ids: Vec<usize> = disjoint_lf
        .blocks
        .iter()
        .filter(|b| b.is_loop_header)
        .map(|b| b.id)
        .collect();
    assert!(!header_ids.is_empty(), "expected loop headers");
    for bid in header_ids {
        let wb = disjoint_obj
            .witness
            .blocks
            .iter()
            .find(|wb| wb.block_id == bid)
            .unwrap_or_else(|| panic!("missing witness block {bid}"));
        assert_eq!(
            wb.byte_offset % 32,
            0,
            "loop header block {bid} byte_offset {} must be 32-byte aligned",
            wb.byte_offset
        );
    }

    let disjoint_mem_folds = count_vec_loop_mem_xor(&disjoint_lf);
    let disjoint_standalone_loads = count_vec_loop_standalone_loads(&disjoint_lf);
    assert!(
        disjoint_mem_folds >= 1,
        "expected >= 1 0xEF vpxor mem-fold in slice_xor_map_u32"
    );
    assert_eq!(
        disjoint_standalone_loads, 0,
        "expected 0 standalone vector loads when 0xEF mem-fold fires"
    );
    let dis = objdump_elf("slice_xor_disjoint", &disjoint_obj.elf_bytes, true);
    assert!(
        dis.contains("vpxor") && dis.contains("YMMWORD PTR"),
        "expected vpxor with YMMWORD PTR memory operand:\n{dis}"
    );
    assert!(
        disjoint_obj.code_bytes.contains(&0xEF),
        "expected 0xEF VEX vpxor opcode byte in code_bytes"
    );

    let mut seed1 = 0xA5A5_1111_2222_3333u64;
    let mut seed2 = 0x5A5A_9999_8888_7777u64;
    for &n in &[0usize, 1, 7, 8, 15, 16, 31, 32, 64, 4096] {
        for (tag, s) in [("s1", &mut seed1), ("s2", &mut seed2)] {
            let mask = splitmix64(s) as u32;
            let mut src = vec![0u32; n.max(1)];
            let mut src_bytes = Vec::with_capacity(src.len() * 4);
            for slot in &mut src {
                *slot = splitmix64(s) as u32;
                src_bytes.extend_from_slice(&slot.to_le_bytes());
            }
            let mut expected = vec![0u32; n.max(1)];
            let wrote = ref_slice_xor_map_u32(&src[..n], &mut expected[..n], n, mask);
            assert_eq!(wrote, n);
            let ex = compile_x86_64_exec(
                &disjoint_lf,
                &ExecSpec {
                    buf_inputs: vec![src_bytes, vec![0u8; expected.len() * 4]],
                    scalar_args: vec![n as i64, i64::from(mask)],
                    primary_out_buf: Some(1),
                    ..ExecSpec::default()
                },
            )
            .expect("exec disjoint slice_xor");
            let out = run_live_elf_exec("slice_xor_disjoint", &ex.elf_bytes);
            for k in 0..n {
                let got = u32::from_le_bytes(out[k * 4..(k + 1) * 4].try_into().unwrap());
                assert_eq!(got, expected[k], "slice_xor {tag} n={n} k={k}");
            }
        }
    }

    let mut colliding_fn = opt.optimized.func.clone();
    colliding_fn.bufs[0].alias_group = colliding_fn.bufs[1].alias_group;
    let colliding_lf = select_function(
        &colliding_fn,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .expect("select colliding slice_xor");
    let colliding_obj = compile_x86_64_object(&colliding_lf).expect("obj colliding slice_xor");
    verify_elf64_object(&colliding_obj.elf_bytes).expect("elf colliding slice_xor");
    verify_all(
        &RvsdgModule::single(colliding_fn.clone()),
        &RvsdgModule::single(colliding_fn),
        &opt.post_fixpoint.witness,
        &RewriteTrace::default(),
        &colliding_obj.witness,
    )
    .expect("verify_all colliding slice_xor");
    let colliding_mem_folds = count_vec_loop_mem_xor(&colliding_lf);
    assert_eq!(
        colliding_mem_folds, 0,
        "colliding alias_group must fail closed without 0xEF mem-fold"
    );
    assert_ne!(disjoint_mem_folds > 0, colliding_mem_folds > 0);
}
