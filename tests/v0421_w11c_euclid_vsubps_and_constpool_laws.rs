#![forbid(unsafe_code)]

//! Wave `v0.4.21` Lane C (`O_11C`) Laws:
//! - Law 1: `euclid_f32` (`F32L2Sq`) 4-reg + fused `vsubps [mem]` (`<= 15` insns in 4x32B
//!   `vec_main_blk`, `4` fused `vsubps ymm, ymm, YMMWORD PTR [...]`, `0` `rsp_mem`,
//!   `<= 7` insns in `hred_blk` for `+0.0` init).
//! - Law 2: Live `ET_EXEC` 0-ULP parity across `d = 0..=1536`, IEEE-754 `NaN`/`+/-Inf`/`-0.0`/`d=0`
//!   edge cases, mutated-input `assert_ne!` counterfactual, and Zen 2 `ns` comparison vs `dot_f32`.
//! - Law 3: `check_lowering` + `decode_x86_stream` + `objdump` (0 `(bad)`) + Z3 TV
//!   verification of RIP-relative `vmovdqu ymm/xmm, [rip+disp32]` (`pp=2`, `0x6F`,
//!   `l=1` & `l=0`) for `POPCNT_LUT`, negative counterfactual `SimdConstMask::Or` with
//!   `mask = [0x20; 32]` and `lhs != dst` emitting `vpor` (`0xEB`), AND fail-closed TCB
//!   negative knockouts for malformed `vsubps` and `0x6F` encodings.

#[path = "common/elf_rel.rs"]
mod elf_rel;
#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::process::Command;
use std::sync::Mutex;
use std::time::Instant;

use elf_rel::build_elf64_rel_x86;
use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::isle::monoid_avx2::try_lower_twobuf_reduce_spec;
use zero::asm::isle::{
    LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, SelectedClass, packed_base_reg_map,
};
use zero::asm::{CompiledX86, ExecSpec, compile_x86_64_exec, compile_x86_64_object};
use zero::ir::BufAccess::{MutNoAlias, ReadOnly};
use zero::ir::CmpKind::Ult;
use zero::ir::ElemTy::{Bool, F32, MemToken, Ptr, U8, U64};
use zero::ir::{
    AluKind, ArchProfile, BinaryFormat, BinaryLayout, BlockLoweringWitness, BufAccess, BufDecl,
    ElemTy, EquivWitness, Function, MachineInstr, MachineOp, MachineOperand, NodeId, Op, PhysReg,
    RegMap, RegionId, RegionKind, RvsdgModule, ValueDomain,
};
use zero::monoid::{
    TwoBufReduceOp, classify_twobuf_reduce_with_fp_flag, validate_twobuf_reduce_spec,
};
use zero::tcb::check_lowering;
use zero::tv::TvVerdict;
use zero::tv::witness_bisim::{emit_untrusted_witness_from_equiv, verify_with_witness};
use zero::tv::x86_decode::decode_x86_stream;

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 20_000;
const POPCNT_LUT_16: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];
static CORE_LOCK: Mutex<()> = Mutex::new(());

struct IrB(RefCell<Function>);

impl IrB {
    fn new(name: &str) -> (Self, RegionId) {
        let f = Function::new(name);
        let root = f.root_region;
        (Self(RefCell::new(f)), root)
    }

    fn finish(self, ret_tys: Vec<ElemTy>) -> Function {
        let mut f = self.0.into_inner();
        f.return_tys = ret_tys;
        f.validate().expect("IR validate");
        f
    }

    fn ci(&self, r: RegionId, ty: ElemTy, v: i64) -> NodeId {
        self.0.borrow_mut().push_node(r, ty, Op::ConstInt(v))
    }

    fn cf32(&self, r: RegionId, bits: u32) -> NodeId {
        self.0.borrow_mut().push_node(r, F32, Op::ConstF32(bits))
    }

    fn pn(&self, r: RegionId, ty: ElemTy, op: Op) -> NodeId {
        self.0.borrow_mut().push_node(r, ty, op)
    }

    fn res(&self, r: RegionId, out: Vec<NodeId>) {
        self.0.borrow_mut().set_results(r, out);
    }

    fn param(&self, name: &str, ty: ElemTy) -> NodeId {
        self.0.borrow_mut().add_param(name, ty, ValueDomain::top())
    }

    fn buf(&self, name: &str, access: BufAccess, elem_ty: ElemTy) -> u8 {
        let mut f = self.0.borrow_mut();
        let id = f.bufs.len() as u8;
        f.add_buf(BufDecl {
            id,
            name: name.to_owned(),
            access,
            elem_ty,
            lanes: 0,
            static_len: None,
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: id as u16,
        });
        let _ = f.add_param(name, Ptr, ValueDomain::top());
        f.params.last_mut().expect("buf param").buf = Some(id);
        id
    }

    fn theta(&self, p: RegionId, tys: &[ElemTy]) -> (RegionId, Vec<NodeId>) {
        let mut f = self.0.borrow_mut();
        let tb = f.new_region(p, RegionKind::ThetaBody { theta_node: 0 });
        let args = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
        (tb, args)
    }

    fn theta_node(
        &self,
        p: RegionId,
        tb: RegionId,
        inputs: Vec<NodeId>,
        tys: &[ElemTy],
    ) -> Vec<NodeId> {
        let th = self.pn(
            p,
            MemToken,
            Op::Theta {
                body: tb,
                inputs,
                output_tys: tys.to_vec(),
            },
        );
        if let Some(r) = self.0.borrow_mut().regions.get_mut(tb) {
            r.kind = RegionKind::ThetaBody { theta_node: th };
        }
        (0..tys.len())
            .map(|i| {
                self.pn(
                    p,
                    tys[i],
                    Op::Project {
                        owner: th,
                        index: i,
                    },
                )
            })
            .collect()
    }

    fn min_slice_len(&self, r: RegionId, ba: u8, bb: u8) -> NodeId {
        let la = self.pn(r, U64, Op::SliceLen(ba));
        let lb = self.pn(r, U64, Op::SliceLen(bb));
        self.pn(r, U64, Op::Min(la, lb))
    }

    fn guarded_gamma_begin(
        &self,
        p: RegionId,
        tys: &[ElemTy],
    ) -> (RegionId, RegionId, Vec<NodeId>) {
        let mut f = self.0.borrow_mut();
        let br_skip = f.new_region(
            p,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let skip_args: Vec<NodeId> = tys
            .iter()
            .map(|&t| f.add_region_arg(br_skip, t, None))
            .collect();
        f.set_results(br_skip, skip_args);
        let br_run = f.new_region(
            p,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let run_args: Vec<NodeId> = tys
            .iter()
            .map(|&t| f.add_region_arg(br_run, t, None))
            .collect();
        (br_skip, br_run, run_args)
    }

    fn guarded_gamma_end(
        &self,
        p: RegionId,
        pred: NodeId,
        inputs: Vec<NodeId>,
        br_skip: RegionId,
        br_run: RegionId,
        run_results: Vec<NodeId>,
        tys: &[ElemTy],
    ) -> Vec<NodeId> {
        self.res(br_run, run_results);
        let g = self.pn(
            p,
            tys.first().copied().unwrap_or(MemToken),
            Op::Gamma {
                pred,
                inputs,
                branches: vec![br_skip, br_run],
                output_tys: tys.to_vec(),
            },
        );
        (0..tys.len())
            .map(|i| self.pn(p, tys[i], Op::Project { owner: g, index: i }))
            .collect()
    }
}

fn build_f32_reduce_ir(name: &str, is_l2: bool, init_bits: u32) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, F32);
    let bb = b.buf("b", ReadOnly, F32);
    let mem = b.param("mem", MemToken);
    let lim = b.min_slice_len(root, ba, bb);
    let c0_u64 = b.ci(root, U64, 0);
    let c0_f32 = b.cf32(root, init_bits);
    let pred = b.pn(root, Bool, Op::Cmp(Ult, c0_u64, lim));
    let tys = [U64, F32, MemToken];
    let (br_skip, br_run, run_args) = b.guarded_gamma_begin(root, &tys);
    let (tb, args) = b.theta(br_run, &tys);
    let (i, acc, tmem) = (args[0], args[1], args[2]);
    let la = b.pn(
        tb,
        F32,
        Op::Load {
            buf: ba,
            idx: i,
            mem: tmem,
        },
    );
    let lb = b.pn(
        tb,
        F32,
        Op::Load {
            buf: bb,
            idx: i,
            mem: tmem,
        },
    );
    let term = if is_l2 {
        let d = b.pn(tb, F32, Op::Sub(la, lb));
        b.pn(tb, F32, Op::Mul(d, d))
    } else {
        b.pn(tb, F32, Op::Mul(la, lb))
    };
    let next_acc = b.pn(tb, F32, Op::Add(acc, term));
    let c1 = b.ci(tb, U64, 1);
    let next_i = b.pn(tb, U64, Op::Add(i, c1));
    let cond = b.pn(tb, Bool, Op::Cmp(Ult, next_i, lim));
    b.res(tb, vec![cond, next_i, next_acc, tmem]);
    let tproj = b.theta_node(br_run, tb, run_args, &tys);
    let proj = b.guarded_gamma_end(
        root,
        pred,
        vec![c0_u64, c0_f32, mem],
        br_skip,
        br_run,
        tproj,
        &tys,
    );
    b.res(root, vec![proj[1]]);
    b.finish(vec![F32])
}

fn lower_f32(name: &str, is_l2: bool, init_bits: u32) -> (Function, LoweredFunction) {
    let f = build_f32_reduce_ir(name, is_l2, init_bits);
    let spec = classify_twobuf_reduce_with_fp_flag(&f, None, true).expect("classify");
    let exp = if is_l2 {
        TwoBufReduceOp::F32L2Sq
    } else {
        TwoBufReduceOp::F32FmaDot
    };
    assert_eq!(spec.op, exp);
    assert!(validate_twobuf_reduce_spec(&spec));
    let map = packed_base_reg_map(&f, PROF).expect("regmap");
    let low = try_lower_twobuf_reduce_spec(&f, &map, PROF, &spec).expect("lower");
    (f, low)
}

fn objdump_intel(tag: &str, obj: &CompiledX86) -> String {
    let path = std::env::temp_dir().join(format!("zero_w11c_obj_{tag}_{}.o", std::process::id()));
    std::fs::write(&path, &obj.elf_bytes).expect("write obj");
    let stop = format!("--stop-address=0x{:x}", obj.code_bytes.len());
    let out = Command::new("objdump")
        .args(["-d", "-M", "intel", &stop])
        .arg(&path)
        .output()
        .expect("objdump");
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "objdump failed on {tag}");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(!text.contains("(bad)"), "{tag}: objdump saw (bad):\n{text}");
    text
}

fn pack_f32s(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn read_f32_le(bytes: &[u8]) -> f32 {
    assert!(bytes.len() >= 4, "short stdout {}", bytes.len());
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn ref_f32_l2_tree(a: &[f32], b: &[f32], init: f32) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return init;
    }
    let mut acc = [[0.0f32; 8]; 8];
    let mut i = 0usize;
    if n >= 256 {
        while i + 64 <= n {
            for k in 0..8 {
                let base = i + k * 8;
                for lane in 0..8 {
                    let d = a[base + lane] - b[base + lane];
                    acc[k][lane] = d.mul_add(d, acc[k][lane]);
                }
            }
            i += 64;
        }
        for lane in 0..8 {
            for k in 0..4 {
                acc[k][lane] += acc[k + 4][lane];
            }
        }
    }
    while i + 32 <= n {
        for k in 0..4 {
            let base = i + k * 8;
            for lane in 0..8 {
                let d = a[base + lane] - b[base + lane];
                acc[k][lane] = d.mul_add(d, acc[k][lane]);
            }
        }
        i += 32;
    }
    for lane in 0..8 {
        let s01 = acc[0][lane] + acc[1][lane];
        let s23 = acc[2][lane] + acc[3][lane];
        acc[0][lane] = s01 + s23;
    }
    while i + 8 <= n {
        for lane in 0..8 {
            let d = a[i + lane] - b[i + lane];
            acc[0][lane] = d.mul_add(d, acc[0][lane]);
        }
        i += 8;
    }
    let s128 = [
        acc[0][0] + acc[0][4],
        acc[0][1] + acc[0][5],
        acc[0][2] + acc[0][6],
        acc[0][3] + acc[0][7],
    ];
    let s64 = [s128[0] + s128[2], s128[1] + s128[3]];
    let mut scalar = if init.to_bits() != 0 {
        init + (s64[0] + s64[1])
    } else {
        s64[0] + s64[1]
    };
    while i < n {
        let d = a[i] - b[i];
        scalar = d.mul_add(d, scalar);
        i += 1;
    }
    scalar
}

#[test]
fn law1_euclid_f32_4reg_vsubps_mem_15insns_and_objdump_hygiene() {
    let (f, low) = lower_f32("euclid_f32_law1", true, 0);
    let obj = compile_x86_64_object(&low).expect("compile_x86_64_object");
    check_lowering(&RvsdgModule::single(f), &obj.witness)
        .expect("check_lowering must accept 4-way euclid_f32 with fused vsubps [mem]");
    assert_eq!(low.reg_map.frame_bytes, 0, "frame_bytes != 0");
    assert_eq!(low.reg_map.spills, 0, "spills != 0");

    let vec_main_blk = low
        .blocks
        .iter()
        .find(|blk| {
            blk.instrs.iter().any(|ins| {
                matches!(
                    ins.op,
                    LoweredOp::Alu {
                        kind: AluKind::FSub,
                        rhs: MachineOperand::Mem { .. },
                        ..
                    }
                )
            }) && blk
                .instrs
                .iter()
                .filter(|ins| matches!(ins.op, LoweredOp::Fma { .. }))
                .count()
                == 4
        })
        .expect("missing 4x32B vec_main_blk with fused FSub Mem");

    let loop_bw = obj
        .witness
        .blocks
        .iter()
        .find(|b| b.block_id == vec_main_blk.id)
        .expect("witness vec_main_blk");
    let loop_bytes = &obj.code_bytes[loop_bw.byte_offset..loop_bw.byte_offset + loop_bw.byte_len];
    let loop_decoded = decode_x86_stream(loop_bytes).expect("decode vec_main_blk");
    assert!(
        loop_decoded.len() <= 15,
        "euclid_f32 4x32B loop must be <= 15 insns, got {}",
        loop_decoded.len()
    );

    let dis = objdump_intel("euclid_f32_law1", &obj);
    for line in dis.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some((_, insn)) = lower.rsplit_once('\t') {
            assert!(!insn.contains("rsp"), "rsp_mem found: {insn}");
            assert!(!insn.contains("[rbp"), "rbp_mem found: {insn}");
        }
    }

    let loop_dis = {
        let path = std::env::temp_dir().join(format!("zero_w11c_loop_{}.bin", std::process::id()));
        std::fs::write(&path, loop_bytes).expect("write loop bytes");
        let out = Command::new("objdump")
            .args(["-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel"])
            .arg(&path)
            .output()
            .expect("objdump loop");
        let _ = std::fs::remove_file(&path);
        assert!(out.status.success());
        String::from_utf8_lossy(&out.stdout).into_owned()
    };

    let vsubps_mem_lines: Vec<&str> = loop_dis
        .lines()
        .filter(|l| l.contains("vsubps") && l.contains("YMMWORD PTR"))
        .collect();
    assert_eq!(
        vsubps_mem_lines.len(),
        4,
        "expected 4 fused `vsubps ymm, ymm, YMMWORD PTR [...]` in loop:\n{loop_dis}"
    );
    let mut dst_regs = std::collections::BTreeSet::new();
    for l in &vsubps_mem_lines {
        if let Some((_, rhs)) = l.split_once("vsubps")
            && let Some(reg) = rhs.trim().split(',').next()
        {
            dst_regs.insert(reg.trim().to_owned());
        }
    }
    assert_eq!(
        dst_regs.len(),
        4,
        "expected 4 distinct scratch YMM regs on vsubps [mem], got {dst_regs:?}"
    );

    let v1_hdr_pos = low
        .blocks
        .iter()
        .position(|b| {
            b.instrs.iter().any(|ins| {
                matches!(
                    ins.op,
                    LoweredOp::CmpBranch {
                        kind: Ult | zero::ir::CmpKind::Uge,
                        rhs: MachineOperand::Imm(8),
                        ..
                    }
                )
            })
        })
        .expect("v1_hdr");
    let hred_id = low.blocks[v1_hdr_pos]
        .instrs
        .iter()
        .find_map(|ins| match ins.op {
            LoweredOp::CmpBranch {
                kind: Ult,
                rhs: MachineOperand::Imm(8),
                target_block,
                ..
            } => Some(target_block),
            _ => None,
        })
        .unwrap_or_else(|| low.blocks[v1_hdr_pos + 1].id);
    assert!(
        low.blocks[hred_id].instrs.len() <= 7,
        "hred_blk (+0.0 init) must be <= 7 insns, got {}",
        low.blocks[hred_id].instrs.len()
    );
}

#[test]
fn law2_euclid_f32_0ulp_parity_ieee754_edges_and_zen2_bench() {
    let _guard = CORE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut seed = 0x0421_11C0_5EED_BEEFu64;

    let (_fl2, low_l2) = lower_f32("euclid_f32_law2", true, 0);
    let (_fdot, low_dot) = lower_f32("dot_f32_law2", false, 0);

    let dims = [
        0usize, 1, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 128, 256, 384, 512, 768, 1024, 1536,
    ];
    for &d in &dims {
        let a: Vec<f32> = (0..d)
            .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.01)
            .collect();
        let mut b: Vec<f32> = (0..d)
            .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.01)
            .collect();
        let out = run_live_elf_exec(
            &format!("euclid_d{d}"),
            &compile_x86_64_exec(
                &low_l2,
                &ExecSpec {
                    buf_inputs: vec![pack_f32s(&a), pack_f32s(&b)],
                    ..ExecSpec::default()
                },
            )
            .expect("exec")
            .elf_bytes,
        );
        let got = read_f32_le(&out);
        let expected = ref_f32_l2_tree(&a, &b, 0.0);
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "d={d}: got={got} ({:#010x}) != ref={expected} ({:#010x})",
            got.to_bits(),
            expected.to_bits()
        );
        if d > 0 {
            b[d - 1] += 3.5;
            let mutated = read_f32_le(&run_live_elf_exec(
                &format!("euclid_mut_d{d}"),
                &compile_x86_64_exec(
                    &low_l2,
                    &ExecSpec {
                        buf_inputs: vec![pack_f32s(&a), pack_f32s(&b)],
                        ..ExecSpec::default()
                    },
                )
                .expect("exec mut")
                .elf_bytes,
            ));
            assert_ne!(
                got.to_bits(),
                mutated.to_bits(),
                "d={d}: counterfactual mutation must change result"
            );
        }
    }

    let (_fnz, low_nz) = lower_f32("euclid_f32_nz", true, (-0.0f32).to_bits());
    let d0_neg0 = read_f32_le(&run_live_elf_exec(
        "euclid_d0_neg0",
        &compile_x86_64_exec(
            &low_nz,
            &ExecSpec {
                buf_inputs: vec![Vec::new(), Vec::new()],
                ..ExecSpec::default()
            },
        )
        .expect("exec d0 neg0")
        .elf_bytes,
    ));
    assert_eq!(d0_neg0.to_bits(), (-0.0f32).to_bits());

    for (tag, av, bv) in [
        ("nan", vec![f32::NAN; 33], vec![1.0f32; 33]),
        ("pos_inf", vec![f32::INFINITY; 33], vec![0.0f32; 33]),
        ("neg_inf", vec![f32::NEG_INFINITY; 33], vec![0.0f32; 33]),
        ("neg_zero", vec![-0.0f32; 33], vec![-0.0f32; 33]),
    ] {
        let got = read_f32_le(&run_live_elf_exec(
            tag,
            &compile_x86_64_exec(
                &low_l2,
                &ExecSpec {
                    buf_inputs: vec![pack_f32s(&av), pack_f32s(&bv)],
                    ..ExecSpec::default()
                },
            )
            .expect("exec edge")
            .elf_bytes,
        ));
        let exp = ref_f32_l2_tree(&av, &bv, 0.0);
        if exp.is_nan() {
            assert!(got.is_nan(), "{tag}: expected NaN, got {got}");
        } else {
            assert_eq!(got.to_bits(), exp.to_bits(), "{tag}: bit mismatch");
        }
    }

    let big_a: Vec<f32> = (0..1536).map(|i| (i as f32) * 0.001 + 0.5).collect();
    let big_b: Vec<f32> = (0..1536).map(|i| (i as f32) * 0.002 - 0.25).collect();
    let time_ns = |low: &LoweredFunction, d: usize| -> f64 {
        let iters = ((10_000_000usize / d.max(1)).max(20_000)) as u64;
        let spec_1 = ExecSpec {
            buf_inputs: vec![pack_f32s(&big_a[..d]), pack_f32s(&big_b[..d])],
            bench_iters: 1,
            ..ExecSpec::default()
        };
        let spec_n = ExecSpec {
            buf_inputs: vec![pack_f32s(&big_a[..d]), pack_f32s(&big_b[..d])],
            bench_iters: iters,
            ..ExecSpec::default()
        };
        let e1 = compile_x86_64_exec(low, &spec_1).expect("e1");
        let en = compile_x86_64_exec(low, &spec_n).expect("en");
        let mut s1 = [0u64; 5];
        let mut sn = [0u64; 5];
        for k in 0..5 {
            let t0 = Instant::now();
            let _ = run_live_elf_exec("b1", &e1.elf_bytes);
            s1[k] = t0.elapsed().as_nanos() as u64;
            let t1 = Instant::now();
            let _ = run_live_elf_exec("bn", &en.elf_bytes);
            sn[k] = t1.elapsed().as_nanos() as u64;
        }
        s1.sort_unstable();
        sn.sort_unstable();
        (sn[2].saturating_sub(s1[2])) as f64 / (iters as f64)
    };
    for &d in &[32usize, 64, 128, 256, 512, 1536] {
        let eu_ns = time_ns(&low_l2, d);
        let dt_ns = time_ns(&low_dot, d);
        assert!(eu_ns > 0.0 && dt_ns > 0.0);
        eprintln!(
            "ZEN2_F32 d={d}: euclid_f32={eu_ns:.2}ns dot_f32={dt_ns:.2}ns ratio={:.3}x",
            eu_ns / dt_ns
        );
    }
}

fn build_popcnt_constpool_ir(name: &str, out_lanes: usize) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, U8);
    let mem = b.param("mem", MemToken);
    let idx = b.ci(root, U64, 0);
    let byte_val = b.pn(root, U8, Op::Load { buf: ba, idx, mem });
    let _pop = b.pn(root, U8, Op::Popcnt(byte_val));
    let _ = out_lanes;
    b.res(root, vec![]);
    b.finish(Vec::new())
}

fn build_vmovdqu_witness(f: &Function, lanes: u8, mask: [u8; 32]) -> EquivWitness {
    let vz = PhysReg::vec(0);
    let vlut = PhysReg::vec(1);
    let l_bit = u8::from(lanes == 32);
    // vpxor xmm0/ymm0, xmm0/ymm0, xmm0/ymm0 (4 bytes)
    let zero_bytes = vec![0xC5, if l_bit == 1 { 0xFD } else { 0xF9 }, 0xEF, 0xC0];
    // vmovdqu ymm1/xmm1, [rip+disp32]: C4 E1 (7A|7E) 6F 0D disp32 (9 bytes, map=1, pp=2, vvvv=0)
    let mut vmov_bytes = vec![
        0xC4,
        0xE1,
        0x78 | (l_bit << 2) | 0x02,
        0x6F,
        0x0D,
        0,
        0,
        0,
        0,
    ];
    let vz_bytes = vec![0xC5, 0xF8, 0x77];
    let ret_bytes = vec![0xC3];
    let code_len = zero_bytes.len() + vmov_bytes.len() + vz_bytes.len() + ret_bytes.len();
    let align = usize::from(lanes);
    let pad = (align - (code_len % align)) % align;
    let target_rel = code_len + pad;
    let disp = i32::try_from(target_rel as isize - (zero_bytes.len() + vmov_bytes.len()) as isize)
        .expect("disp32");
    vmov_bytes[5..9].copy_from_slice(&disp.to_le_bytes());

    let mut full = Vec::new();
    full.extend_from_slice(&zero_bytes);
    full.extend_from_slice(&vmov_bytes);
    full.extend_from_slice(&vz_bytes);
    full.extend_from_slice(&ret_bytes);
    full.resize(full.len() + pad, 0xCC);
    full.extend_from_slice(&mask[..align]);
    let (elf, code_offset) = build_elf64_rel_x86(&full);

    let mut buf_regs = BTreeMap::new();
    buf_regs.insert(0u8, PhysReg::gpr(7));
    EquivWitness {
        profile: PROF,
        reg_map: RegMap {
            profile: PROF,
            buf_regs,
            ..RegMap::default()
        },
        blocks: vec![BlockLoweringWitness {
            block_id: 0,
            region: f.root_region,
            byte_offset: 0,
            byte_len: code_len,
            instrs: vec![
                MachineInstr {
                    op: MachineOp::SimdBroadcastConst { dst: vz, lanes },
                    source_node: None,
                    byte_len: zero_bytes.len() as u8,
                },
                MachineInstr {
                    op: MachineOp::SimdConstMask {
                        kind: AluKind::Or,
                        dst: vlut,
                        lhs: vz,
                        mask,
                        lanes,
                    },
                    source_node: None,
                    byte_len: vmov_bytes.len() as u8,
                },
                MachineInstr {
                    op: MachineOp::NopMarker,
                    source_node: None,
                    byte_len: vz_bytes.len() as u8,
                },
                MachineInstr {
                    op: MachineOp::Ret { vals: vec![] },
                    source_node: None,
                    byte_len: ret_bytes.len() as u8,
                },
            ],
        }],
        layout: BinaryLayout {
            format: BinaryFormat::Elf64Rel,
            entry_offset: 0,
            code_offset,
            code_len,
            const_pool_len: pad + align,
            stack_nx: true,
            wx_enforced: true,
        },
        bytes: elf,
    }
}

fn build_const_mask_low(
    f: &Function,
    dst: PhysReg,
    lhs: PhysReg,
    mask: [u8; 32],
    lanes: u8,
) -> LoweredFunction {
    let mut rm = RegMap {
        profile: PROF,
        ..RegMap::default()
    };
    rm.buf_regs.insert(0, PhysReg::gpr(7));
    LoweredFunction {
        name: f.name.clone(),
        profile: PROF,
        primary_class: SelectedClass::VecU8x32,
        reg_map: rm,
        blocks: vec![LoweredBlock {
            id: 0,
            region: f.root_region,
            instrs: vec![
                LoweredInstr {
                    op: LoweredOp::Broadcast {
                        dst: lhs,
                        src: MachineOperand::Imm(0),
                        elem_ty: U8,
                        lanes,
                    },
                    class: SelectedClass::VecU8x32,
                    source_node: None,
                    witness_op: MachineOp::SimdBroadcastConst { dst: lhs, lanes },
                },
                LoweredInstr {
                    op: LoweredOp::SimdConstMask {
                        kind: AluKind::Or,
                        dst,
                        lhs,
                        mask,
                        lanes,
                    },
                    class: SelectedClass::VecU8x32,
                    source_node: None,
                    witness_op: MachineOp::SimdConstMask {
                        kind: AluKind::Or,
                        dst,
                        lhs,
                        mask,
                        lanes,
                    },
                },
                LoweredInstr {
                    op: LoweredOp::VZeroUpper,
                    class: SelectedClass::VecU8x32,
                    source_node: None,
                    witness_op: MachineOp::NopMarker,
                },
                LoweredInstr {
                    op: LoweredOp::Ret { vals: vec![] },
                    class: SelectedClass::VecU8x32,
                    source_node: None,
                    witness_op: MachineOp::Ret { vals: vec![] },
                },
            ],
            align16: false,
            is_loop_header: false,
        }],
        scalar_param_regs: Vec::new(),
        scalar_param_tys: Vec::new(),
        buf_count: 1,
        buf_elems: vec![U8],
        buf_lanes: vec![0],
        buf_block_bytes: vec![1],
        buf_readonly: vec![true],
        buf_dyn_len: vec![false],
        return_tys: Vec::new(),
        packed_info: None,
        has_theta: false,
    }
}

#[test]
fn law3_vmovdqu_rip_constpool_l0_l1_vpor_counterfactual_and_tcb_knockouts() {
    // Positive 1: Both l=1 (32B YMM) and l=0 (16B XMM) RIP-rel `vmovdqu [rip+disp32]` (pp=2, 0x6F)
    // compile via `compile_x86_64_object`, pass `check_lowering`, `decode_x86_stream`, and `objdump`
    // with 0 `(bad)` output.
    for lanes in [32u8, 16u8] {
        let f = build_popcnt_constpool_ir(&format!("vmovdqu_l{lanes}"), usize::from(lanes));
        let mut mask = [0u8; 32];
        mask[..16].copy_from_slice(&POPCNT_LUT_16);
        if lanes == 32 {
            mask[16..].copy_from_slice(&POPCNT_LUT_16);
        }
        let eq = build_vmovdqu_witness(&f, lanes, mask);
        check_lowering(&RvsdgModule::single(f.clone()), &eq)
            .unwrap_or_else(|e| panic!("lanes={lanes}: check_lowering failed: {e:?}"));
        let code = &eq.bytes[eq.layout.code_offset..eq.layout.code_offset + eq.layout.code_len];
        let decoded = decode_x86_stream(code).expect("decode_x86_stream");
        assert_eq!(decoded.len(), 4);

        let low = build_const_mask_low(&f, PhysReg::vec(1), PhysReg::vec(0), mask, lanes);
        let obj = compile_x86_64_object(&low).expect("compile POPCNT_LUT object");
        check_lowering(&RvsdgModule::single(f), &obj.witness)
            .expect("check_lowering compiled POPCNT_LUT");
        let dis = objdump_intel(&format!("vmovdqu_l{lanes}"), &obj);
        assert!(
            dis.contains("vmovdqu"),
            "expected vmovdqu in objdump:\n{dis}"
        );
        assert!(
            !dis.contains("vmovdqa"),
            "must not emit aligned vmovdqa:\n{dis}"
        );
    }

    // Positive 2: Z3 QF_BV witness_bisim proves compiled `vmovdqu ymm1, [rip+disp32]` (pp=2, 0x6F)
    // decoded by `decode_vex.rs` matches 32B const store (plus 1-byte pool tamper Counterexample).
    {
        let (b, root) = IrB::new("vmovdqu_z3_tv");
        let bout = b.buf("out", MutNoAlias, U8);
        let mut mem = b.param("mem", MemToken);
        for (k, &val) in POPCNT_LUT_16.iter().chain(POPCNT_LUT_16.iter()).enumerate() {
            let idx = b.ci(root, U64, k as i64);
            let c = b.ci(root, U8, i64::from(val));
            mem = b.pn(
                root,
                MemToken,
                Op::Store {
                    buf: bout,
                    idx,
                    val: c,
                    mem,
                },
            );
        }
        let ret0 = b.ci(root, U64, 0);
        b.res(root, vec![ret0]);
        let mut f_tv = b.finish(vec![U64]);
        f_tv.bufs[0].static_len = Some(32);

        let mut lut32 = [0u8; 32];
        lut32[..16].copy_from_slice(&POPCNT_LUT_16);
        lut32[16..].copy_from_slice(&POPCNT_LUT_16);
        let mut low_tv = build_const_mask_low(&f_tv, PhysReg::vec(1), PhysReg::vec(0), lut32, 32);
        low_tv.buf_readonly = vec![false];
        low_tv.return_tys = vec![U64];
        low_tv.blocks[0].instrs.insert(
            2,
            LoweredInstr {
                op: LoweredOp::Store {
                    buf: 0,
                    idx: None,
                    disp: 0,
                    src: PhysReg::vec(1),
                    elem_ty: U8,
                    vec_lanes: 32,
                },
                class: SelectedClass::VecU8x32,
                source_node: None,
                witness_op: MachineOp::Store {
                    buf: 0,
                    idx: MachineOperand::Imm(0),
                    src: PhysReg::vec(1),
                    elem_ty: U8,
                },
            },
        );
        low_tv.blocks[0].instrs.insert(
            3,
            LoweredInstr {
                op: LoweredOp::Mov {
                    dst: PhysReg::gpr(0),
                    src: MachineOperand::Imm(0),
                },
                class: SelectedClass::Scalar64,
                source_node: None,
                witness_op: MachineOp::Mov {
                    dst: PhysReg::gpr(0),
                    src: MachineOperand::Imm(0),
                },
            },
        );
        if let Some(last) = low_tv.blocks[0].instrs.last_mut() {
            last.op = LoweredOp::Ret {
                vals: vec![PhysReg::gpr(0)],
            };
            last.witness_op = MachineOp::Ret {
                vals: vec![PhysReg::gpr(0)],
            };
        }
        let obj_tv = compile_x86_64_object(&low_tv).expect("compile vmovdqu_z3_tv");
        let dis_tv = objdump_intel("vmovdqu_z3_tv", &obj_tv);
        assert!(dis_tv.contains("vmovdqu"), "expected vmovdqu:\n{dis_tv}");
        assert!(
            !dis_tv.contains("vmovdqa"),
            "must not emit vmovdqa:\n{dis_tv}"
        );
        let uw = emit_untrusted_witness_from_equiv(&f_tv, &obj_tv.witness)
            .expect("emit_untrusted_witness_from_equiv");
        let rep = verify_with_witness(&f_tv, &obj_tv.elf_bytes, &uw, Z3_TIMEOUT_MS)
            .expect("z3 witness_bisim");
        assert_eq!(rep.verdict, TvVerdict::ProvenEquivalent);
        let pool_at = obj_tv
            .elf_bytes
            .windows(lut32.len())
            .position(|w| w == lut32)
            .expect("POPCNT_LUT32 in ELF const pool");
        let mut bad_elf = obj_tv.elf_bytes.clone();
        bad_elf[pool_at + 5] ^= 0x01;
        let rep_bad = verify_with_witness(&f_tv, &bad_elf, &uw, Z3_TIMEOUT_MS).expect("z3 bad");
        assert!(matches!(rep_bad.verdict, TvVerdict::Counterexample(_)));
    }

    // Negative knockouts on fused `vsubps [mem]`
    {
        let (f, low) = lower_f32("euclid_f32_ko", true, 0);
        let obj = compile_x86_64_object(&low).expect("compile obj");
        let opt_mod = RvsdgModule::single(f);

        let mut bad_pp = obj.witness.clone();
        let mut patched = false;
        for blk in &bad_pp.blocks {
            let mut off = blk.byte_offset;
            for ins in &blk.instrs {
                if matches!(
                    ins.op,
                    MachineOp::Alu {
                        kind: AluKind::FSub,
                        rhs: MachineOperand::Mem { .. },
                        ..
                    }
                ) {
                    let abs = bad_pp.layout.code_offset + off;
                    bad_pp.bytes[abs + 2] |= 0x01;
                    patched = true;
                }
                off += usize::from(ins.byte_len);
            }
        }
        assert!(patched);
        assert!(
            check_lowering(&opt_mod, &bad_pp).is_err(),
            "TCB must reject vsubps [mem] with pp=1 (vsubpd) fail-closed"
        );

        let mut bad_l = obj.witness.clone();
        for blk in &bad_l.blocks {
            let mut off = blk.byte_offset;
            for ins in &blk.instrs {
                if matches!(
                    ins.op,
                    MachineOp::Alu {
                        kind: AluKind::FSub,
                        rhs: MachineOperand::Mem { .. },
                        ..
                    }
                ) {
                    let abs = bad_l.layout.code_offset + off;
                    bad_l.bytes[abs + 2] &= !0x04;
                }
                off += usize::from(ins.byte_len);
            }
        }
        assert!(
            check_lowering(&opt_mod, &bad_l).is_err(),
            "TCB must reject vsubps [mem] with L=0 fail-closed"
        );
    }

    // Negative Counterfactual: SimdConstMask::Or with `mask = [0x20; 32]` and `lhs != dst`
    // MUST emit `vpor` (0xEB), NEVER `vmovdqu` or `vmovdqa` (0x6F), and TCB must reject `0x6F` here.
    {
        let (b, root) = IrB::new("vpor_counterfactual");
        let bin = b.buf("in", ReadOnly, U8);
        let mem = b.param("mem", MemToken);
        let idx = b.ci(root, U64, 0);
        let x = b.pn(root, U8, Op::Load { buf: bin, idx, mem });
        let c20 = b.ci(root, U8, 0x20);
        let _or = b.pn(root, U8, Op::BitOr(x, c20));
        b.res(root, vec![]);
        let f_or = b.finish(Vec::new());

        let low = build_const_mask_low(&f_or, PhysReg::vec(1), PhysReg::vec(2), [0x20; 32], 32);
        let obj = compile_x86_64_object(&low).expect("compile vpor counterfactual");
        check_lowering(&RvsdgModule::single(f_or.clone()), &obj.witness)
            .expect("check_lowering must accept vpor for mask=[0x20; 32]");
        let mut off = obj.witness.blocks[0].byte_offset;
        let mut mask_off = None;
        for ins in &obj.witness.blocks[0].instrs {
            if matches!(ins.op, MachineOp::SimdConstMask { .. }) {
                mask_off = Some((off, usize::from(ins.byte_len)));
                break;
            }
            off += usize::from(ins.byte_len);
        }
        let (off, mlen) = mask_off.expect("SimdConstMask in witness");
        let insn = &obj.code_bytes[off..off + mlen];
        assert_eq!(
            insn[3], 0xEB,
            "SimdConstMask::Or [0x20; 32] with lhs != dst must emit vpor (0xEB), got {insn:02x?}"
        );
        let dis = objdump_intel("vpor_counterfactual", &obj);
        assert!(dis.contains("vpor"), "expected vpor in objdump:\n{dis}");
        assert!(
            !dis.contains("vmovdq"),
            "must never emit vmovdqu/vmovdqa on [0x20; 32]:\n{dis}"
        );

        let mut forged = obj.witness.clone();
        let abs = forged.layout.code_offset + off;
        forged.bytes[abs + 2] = 0x7E;
        forged.bytes[abs + 3] = 0x6F;
        assert!(
            check_lowering(&RvsdgModule::single(f_or), &forged).is_err(),
            "TCB must reject vmovdqu (0x6F) for non-POPCNT_LUT SimdConstMask::Or [0x20; 32]"
        );
    }

    // Negative knockouts on `vmovdqu [rip+disp32]`
    {
        let f = build_popcnt_constpool_ir("vmovdqu_ko", 32);
        let mut mask = [0u8; 32];
        mask[..16].copy_from_slice(&POPCNT_LUT_16);
        mask[16..].copy_from_slice(&POPCNT_LUT_16);
        let eq = build_vmovdqu_witness(&f, 32, mask);
        let opt_mod = RvsdgModule::single(f);
        let insn_abs = eq.layout.code_offset
            + eq.blocks[0].byte_offset
            + usize::from(eq.blocks[0].instrs[0].byte_len);

        let mut bad_vvvv = eq.clone();
        bad_vvvv.bytes[insn_abs + 2] &= !(1 << 3);
        assert!(
            check_lowering(&opt_mod, &bad_vvvv).is_err(),
            "TCB must reject vmovdqu [rip+disp32] with vvvv != 0"
        );

        let mut bad_pp = eq.clone();
        bad_pp.bytes[insn_abs + 2] = (bad_pp.bytes[insn_abs + 2] & !0x03) | 0x01;
        assert!(
            check_lowering(&opt_mod, &bad_pp).is_err(),
            "TCB must reject pp=1 (vmovdqa) on SimdConstMask vmovdqu"
        );

        let mut bad_l = eq.clone();
        bad_l.bytes[insn_abs + 2] &= !0x04;
        assert!(
            check_lowering(&opt_mod, &bad_l).is_err(),
            "TCB must reject L=0 when lanes=32 on vmovdqu [rip+disp32]"
        );

        let mut bad_same_reg = eq.clone();
        if let MachineOp::SimdConstMask { lhs, dst, .. } = &mut bad_same_reg.blocks[0].instrs[1].op
        {
            *lhs = *dst;
        }
        assert!(
            check_lowering(&opt_mod, &bad_same_reg).is_err(),
            "TCB must reject vmovdqu when lhs == dst on SimdConstMask::Or"
        );

        let mut bad_lut = eq.clone();
        if let MachineOp::SimdConstMask { mask, .. } = &mut bad_lut.blocks[0].instrs[1].op {
            mask[0] = 0x55;
        }
        let pool_end =
            bad_lut.layout.code_offset + bad_lut.layout.code_len + bad_lut.layout.const_pool_len;
        bad_lut.bytes[pool_end - 32] = 0x55;
        assert!(
            check_lowering(&opt_mod, &bad_lut).is_err(),
            "TCB must reject ungrounded byte in vmovdqu POPCNT_LUT"
        );

        let code = &eq.bytes[eq.layout.code_offset..eq.layout.code_offset + eq.layout.code_len];
        let insn_rel = usize::from(eq.blocks[0].instrs[0].byte_len);
        let mut bad_dec_vvvv = code.to_vec();
        bad_dec_vvvv[insn_rel + 2] &= !(1 << 3);
        assert!(
            decode_x86_stream(&bad_dec_vvvv).is_err(),
            "decode_vex must reject vmovdqu [rip+disp32] with vvvv != 0"
        );
        let mut bad_dec_pp1 = code.to_vec();
        bad_dec_pp1[insn_rel + 2] = (bad_dec_pp1[insn_rel + 2] & !0x03) | 0x01;
        assert!(
            decode_x86_stream(&bad_dec_pp1).is_err(),
            "decode_vex must reject vmovdqa [rip+disp32] (pp=1)"
        );
    }
}
