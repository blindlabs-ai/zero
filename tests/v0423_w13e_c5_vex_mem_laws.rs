#![forbid(unsafe_code)]

//! Wave v0.4.23 Lane 13E (`O_13E`) Laws: Compact 2-Byte `0xC5` VEX Encoding
//! for R/X/B-Eligible Memory-Operand ALU Ops (`+0` TCB):
//! - Law 1: `emit_vex_alu_mem_op` emits 2-byte `0xC5` VEX for BOTH `pp=0` (`vsubps 0x5C`)
//!   and `pp=1` (`vpxor 0xEF`, `vpaddq 0xD4`, `vpcmpeqb 0x74`) whenever
//!   `map == 1 && !w && base < 8 && index.is_none_or(|r| r < 8)` (including `vd >= 8`),
//!   and emits 3-byte `0xC4` VEX whenever `base >= 8` or `index >= 8` (`assert_ne!`),
//!   including full `euclid_f32` (`vsubps [mem]`) and `xor_popcnt` (`vpxor [mem]`).
//! - Law 2: Live `ET_EXEC` parity across `0xC5` (`base < 8`) vs `0xC4` (`base >= 8`)
//!   `vsubps [mem]` / `vpxor [mem]` kernels, full `euclid_f32` 0-ULP parity across
//!   `d = 0..=384`, `xor_popcnt` parity, and mutated-input `assert_ne!` counterfactuals.
//! - Law 3: End-to-end Z3 `QF_BV` emitted-byte TV (`ProvenEquivalent` + 1-byte mutant
//!   `Counterexample` rejection) on `0xC5` `vpxor [mem]` and `vsubps [mem]`, plus
//!   fail-closed TCB `check_lowering` 1-byte knockouts.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/objdump.rs"]
mod objdump;
#[path = "common/rng.rs"]
mod rng;

use std::cell::RefCell;
use std::collections::BTreeMap;

use exec::run_live_elf_exec;
use objdump::objdump_elf;
use rng::splitmix64;
use zero::asm::isle::monoid_avx2::try_lower_twobuf_reduce_spec;
use zero::asm::isle::{
    LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, SelectedClass, packed_base_reg_map,
};
use zero::asm::{
    CompiledX86, ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function,
};
use zero::ir::BufAccess::{MutNoAlias, ReadOnly};
use zero::ir::CmpKind::Ult;
use zero::ir::ElemTy::{Bool, F32, MemToken, Ptr, U8, U64};
use zero::ir::{
    AluKind, ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, MachineOp, MachineOperand,
    NodeId, Op, PhysReg, RegMap, RegionId, RegionKind, RvsdgModule, ValueDomain,
};
use zero::monoid::{
    TwoBufReduceOp, classify_twobuf_reduce_with_fp_flag, validate_twobuf_reduce_spec,
};
use zero::tcb::check_lowering;
use zero::tv::witness_bisim::{emit_untrusted_witness_from_equiv, verify_with_witness};
use zero::tv::x86_decode::decode_x86_stream;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 30_000;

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

    fn buf(&self, name: &str, access: BufAccess, elem_ty: ElemTy, static_len: Option<usize>) -> u8 {
        let mut f = self.0.borrow_mut();
        let id = f.bufs.len() as u8;
        f.add_buf(BufDecl {
            id,
            name: name.to_owned(),
            access,
            elem_ty,
            lanes: 0,
            static_len,
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: u16::from(id),
        });
        let _ = f.add_param(name, Ptr, ValueDomain::top());
        f.params.last_mut().expect("buf param").buf = Some(id);
        id
    }

    fn min_slice_len(&self, r: RegionId, a: u8, b: u8) -> NodeId {
        let la = self.pn(r, U64, Op::SliceLen(a));
        let lb = self.pn(r, U64, Op::SliceLen(b));
        self.pn(r, U64, Op::Min(la, lb))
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

#[derive(Clone, Copy)]
enum MemOpSpec {
    Alu(AluKind, SelectedClass, ElemTy, u8, u8),
    CmpEqU8,
}

fn build_mem_op_kernel(
    name: &str,
    spec: MemOpSpec,
    vd: PhysReg,
    vl: PhysReg,
    base_b_reg: PhysReg,
    idx_reg: Option<PhysReg>,
) -> (Function, LoweredFunction) {
    let (elem_ty, class, vec_lanes, elem_bytes) = match spec {
        MemOpSpec::Alu(_, cls, ety, lanes, eb) => (ety, cls, lanes, eb),
        MemOpSpec::CmpEqU8 => (U8, SelectedClass::VecU8x32, 32, 1),
    };
    let static_elems = if elem_bytes == 8 {
        8usize
    } else if elem_bytes == 4 {
        16usize
    } else {
        64usize
    };

    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, elem_ty, Some(static_elems));
    let bb = b.buf("b", ReadOnly, elem_ty, Some(static_elems));
    let bout = b.buf("out", MutNoAlias, elem_ty, Some(static_elems));
    let mut mem = b.param("mem", MemToken);
    let c0 = b.ci(root, U64, 0);
    for lane in 0..usize::from(vec_lanes) {
        let idx = b.ci(root, U64, lane as i64);
        let va = b.pn(root, elem_ty, Op::Load { buf: ba, idx, mem });
        let vb = b.pn(root, elem_ty, Op::Load { buf: bb, idx, mem });
        let res_lane = match spec {
            MemOpSpec::Alu(AluKind::FSub, ..) => b.pn(root, F32, Op::Sub(va, vb)),
            MemOpSpec::Alu(AluKind::Xor, ..) => b.pn(root, elem_ty, Op::BitXor(va, vb)),
            MemOpSpec::Alu(AluKind::Add, ..) => b.pn(root, elem_ty, Op::Add(va, vb)),
            MemOpSpec::Alu(kind, ..) => panic!("unsupported test AluKind {kind:?}"),
            MemOpSpec::CmpEqU8 => {
                let eq = b.pn(root, Bool, Op::Cmp(CmpKind::Eq, va, vb));
                let ff = b.ci(root, U8, 0xFF);
                let z = b.ci(root, U8, 0);
                b.pn(
                    root,
                    U8,
                    Op::Select {
                        cond: eq,
                        t_val: ff,
                        f_val: z,
                    },
                )
            }
        };
        mem = b.pn(
            root,
            MemToken,
            Op::Store {
                buf: bout,
                idx,
                val: res_lane,
                mem,
            },
        );
    }
    b.res(root, vec![c0]);
    let f = b.finish(vec![U64]);

    let mut buf_regs = BTreeMap::new();
    buf_regs.insert(0u8, PhysReg::gpr(2)); // RDX (< 8)
    buf_regs.insert(1u8, base_b_reg);
    buf_regs.insert(2u8, PhysReg::gpr(4)); // RDI (< 8)

    let mut instrs = Vec::new();
    if let Some(ir) = idx_reg {
        instrs.push(LoweredInstr {
            op: LoweredOp::Mov {
                dst: ir,
                src: MachineOperand::Imm(0),
            },
            class: SelectedClass::Scalar64,
            source_node: None,
            witness_op: MachineOp::Mov {
                dst: ir,
                src: MachineOperand::Imm(0),
            },
        });
    }
    instrs.push(LoweredInstr {
        op: LoweredOp::Load {
            dst: vl,
            buf: 0,
            idx: None,
            disp: 0,
            elem_ty,
            vec_lanes,
        },
        class,
        source_node: None,
        witness_op: MachineOp::Load {
            dst: vl,
            buf: 0,
            idx: MachineOperand::Imm(0),
            elem_ty,
        },
    });
    let rhs_mem = MachineOperand::Mem {
        buf: 1,
        index: idx_reg,
        disp: 0,
        elem_bytes,
    };
    let (mem_op, mem_wop) = match spec {
        MemOpSpec::Alu(kind, ..) => (
            LoweredOp::Alu {
                kind,
                dst: vd,
                lhs: vl,
                rhs: rhs_mem.clone(),
                elem_ty,
            },
            MachineOp::Alu {
                kind,
                dst: vd,
                lhs: vl,
                rhs: rhs_mem,
                width_bits: elem_ty.bits(),
            },
        ),
        MemOpSpec::CmpEqU8 => (
            LoweredOp::Cmp {
                kind: CmpKind::Eq,
                dst: vd,
                lhs: vl,
                rhs: rhs_mem.clone(),
                elem_ty,
                mask_only: false,
            },
            MachineOp::Cmp {
                kind: CmpKind::Eq,
                dst: vd,
                lhs: vl,
                rhs: rhs_mem,
            },
        ),
    };
    instrs.push(LoweredInstr {
        op: mem_op,
        class,
        source_node: None,
        witness_op: mem_wop,
    });
    instrs.push(LoweredInstr {
        op: LoweredOp::Store {
            buf: 2,
            idx: None,
            disp: 0,
            src: vd,
            elem_ty,
            vec_lanes,
        },
        class,
        source_node: None,
        witness_op: MachineOp::Store {
            buf: 2,
            idx: MachineOperand::Imm(0),
            src: vd,
            elem_ty,
        },
    });
    instrs.push(LoweredInstr {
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
    });
    instrs.push(LoweredInstr {
        op: LoweredOp::Ret {
            vals: vec![PhysReg::gpr(0)],
        },
        class: SelectedClass::Scalar64,
        source_node: None,
        witness_op: MachineOp::Ret {
            vals: vec![PhysReg::gpr(0)],
        },
    });

    let low = LoweredFunction {
        name: name.to_owned(),
        profile: PROF,
        primary_class: class,
        reg_map: RegMap {
            buf_regs,
            ..RegMap::default()
        },
        blocks: vec![LoweredBlock {
            id: 0,
            region: f.root_region,
            instrs,
            is_loop_header: false,
            align16: false,
        }],
        scalar_param_regs: Vec::new(),
        scalar_param_tys: Vec::new(),
        buf_count: 3,
        buf_elems: vec![elem_ty; 3],
        buf_lanes: vec![0; 3],
        buf_block_bytes: vec![0; 3],
        buf_readonly: vec![true, true, false],
        buf_dyn_len: vec![false; 3],
        return_tys: vec![U64],
        packed_info: None,
        has_theta: false,
    };
    (f, low)
}

fn find_mem_op_bytes(obj: &CompiledX86) -> Vec<u8> {
    let blk = &obj.witness.blocks[0];
    let mut off = blk.byte_offset;
    for ins in &blk.instrs {
        let len = usize::from(ins.byte_len);
        if matches!(
            ins.op,
            MachineOp::Alu {
                rhs: MachineOperand::Mem { .. },
                ..
            } | MachineOp::Cmp {
                rhs: MachineOperand::Mem { .. },
                ..
            }
        ) {
            return obj.code_bytes[off..off + len].to_vec();
        }
        off += len;
    }
    panic!("missing VEX Mem ALU/Cmp instruction in witness");
}

fn build_f32_reduce_ir(name: &str, is_l2: bool) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, F32, None);
    let bb = b.buf("b", ReadOnly, F32, None);
    let mem = b.param("mem", MemToken);
    let lim = b.min_slice_len(root, ba, bb);
    let c0_u64 = b.ci(root, U64, 0);
    let c0_f32 = b.cf32(root, 0);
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

fn lower_euclid_f32(name: &str) -> (Function, LoweredFunction) {
    let f = build_f32_reduce_ir(name, true);
    let spec = classify_twobuf_reduce_with_fp_flag(&f, None, true).expect("classify");
    assert_eq!(spec.op, TwoBufReduceOp::F32L2Sq);
    assert!(validate_twobuf_reduce_spec(&spec));
    let map = packed_base_reg_map(&f, PROF).expect("regmap");
    let low = try_lower_twobuf_reduce_spec(&f, &map, PROF, &spec).expect("lower");
    (f, low)
}

fn build_xor_popcnt_ir(name: &str, elem_ty: ElemTy, static_len: Option<usize>) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, elem_ty, static_len);
    let bb = b.buf("b", ReadOnly, elem_ty, static_len);
    let mem = b.param("mem", MemToken);
    let lim = b.min_slice_len(root, ba, bb);
    let c0_iv = b.ci(root, U64, 0);
    let c0_acc = b.ci(root, U64, 0);
    let pred = b.pn(root, Bool, Op::Cmp(Ult, c0_iv, lim));
    let tys = [U64, U64, MemToken];
    let (br_skip, br_run, run_args) = b.guarded_gamma_begin(root, &tys);
    let (tb, args) = b.theta(br_run, &tys);
    let (i, acc, tmem) = (args[0], args[1], args[2]);
    let la = b.pn(
        tb,
        elem_ty,
        Op::Load {
            buf: ba,
            idx: i,
            mem: tmem,
        },
    );
    let lb = b.pn(
        tb,
        elem_ty,
        Op::Load {
            buf: bb,
            idx: i,
            mem: tmem,
        },
    );
    let x = b.pn(tb, elem_ty, Op::BitXor(la, lb));
    let pc = b.pn(tb, elem_ty, Op::Popcnt(x));
    let pc64 = b.pn(
        tb,
        U64,
        Op::Cast {
            val: pc,
            to: U64,
            signed: false,
        },
    );
    let next_acc = b.pn(tb, U64, Op::Add(acc, pc64));
    let c1 = b.ci(tb, U64, 1);
    let next_i = b.pn(tb, U64, Op::Add(i, c1));
    let cond = b.pn(tb, Bool, Op::Cmp(Ult, next_i, lim));
    b.res(tb, vec![cond, next_i, next_acc, tmem]);
    let tproj = b.theta_node(br_run, tb, run_args, &tys);
    let proj = b.guarded_gamma_end(
        root,
        pred,
        vec![c0_iv, c0_acc, mem],
        br_skip,
        br_run,
        tproj,
        &tys,
    );
    b.res(root, vec![proj[1]]);
    b.finish(vec![U64])
}

fn ref_f32_l2_tree(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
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
    let mut scalar = s64[0] + s64[1];
    while i < n {
        let d = a[i] - b[i];
        scalar = d.mul_add(d, scalar);
        i += 1;
    }
    scalar
}

fn ref_xor_popcnt_u64(a: &[u8], b: &[u8]) -> u64 {
    a.chunks_exact(8)
        .zip(b.chunks_exact(8))
        .map(|(x, y)| {
            let xv = u64::from_le_bytes(x.try_into().unwrap());
            let yv = u64::from_le_bytes(y.try_into().unwrap());
            u64::from((xv ^ yv).count_ones())
        })
        .sum()
}

fn ref_xor_popcnt_u8(a: &[u8], b: &[u8]) -> u64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| u64::from((x ^ y).count_ones()))
        .sum()
}

#[test]
fn law1_c5_vex_mem_byte_emission_base_lt8_vs_ge8_and_index() {
    let cases = [
        (
            "fsub_pp0",
            MemOpSpec::Alu(AluKind::FSub, SelectedClass::VecF32x8, F32, 8, 4),
            0u8,
            0x5Cu8,
        ),
        (
            "pxor_pp1",
            MemOpSpec::Alu(AluKind::Xor, SelectedClass::VecI64x4, U64, 4, 8),
            1u8,
            0xEFu8,
        ),
        (
            "paddq_pp1",
            MemOpSpec::Alu(AluKind::Add, SelectedClass::VecI64x4, U64, 4, 8),
            1u8,
            0xD4u8,
        ),
        ("pcmpeqb_pp1", MemOpSpec::CmpEqU8, 1u8, 0x74u8),
    ];

    for (tag, spec, pp, opc) in cases {
        let r_rsi = PhysReg::gpr(3); // hw=6 < 8
        let r_rcx = PhysReg::gpr(1); // hw=1 < 8
        let r_r8 = PhysReg::gpr(5); // hw=8 >= 8
        let r_r9 = PhysReg::gpr(6); // hw=9 >= 8
        let vd_lo = PhysReg::vec(2);
        let vd_hi = PhysReg::vec(9);
        let vl = PhysReg::vec(1);

        // 1) base < 8, no index -> 2-byte 0xC5 VEX
        let (f_c5, low_c5) =
            build_mem_op_kernel(&format!("{tag}_c5"), spec, vd_lo, vl, r_rsi, None);
        let obj_c5 = compile_x86_64_object(&low_c5).expect("compile c5");
        check_lowering(&RvsdgModule::single(f_c5), &obj_c5.witness).expect("tcb c5");
        assert!(decode_x86_stream(&obj_c5.code_bytes).is_ok());
        let dis_c5 = objdump_elf(&format!("{tag}_c5"), &obj_c5.elf_bytes, true);
        assert!(!dis_c5.contains("(bad)"));
        let b_c5 = find_mem_op_bytes(&obj_c5);
        assert_eq!(
            b_c5[0], 0xC5,
            "{tag}: expected 0xC5 for base<8: {b_c5:02x?}"
        );
        let exp_b1_lo = 0x80 | ((!1u8 & 0x0F) << 3) | (1 << 2) | pp;
        assert_eq!(b_c5[1], exp_b1_lo, "{tag}: unexpected VEX2 b1: {b_c5:02x?}");
        assert_eq!(b_c5[2], opc, "{tag}: unexpected opcode: {b_c5:02x?}");

        // 2) base < 8, vd >= 8 -> still 2-byte 0xC5 VEX with R'=0 (b1[7]=0)
        let (f_hi, low_hi) =
            build_mem_op_kernel(&format!("{tag}_c5_vdhi"), spec, vd_hi, vl, r_rsi, None);
        let obj_hi = compile_x86_64_object(&low_hi).expect("compile c5 vd>=8");
        check_lowering(&RvsdgModule::single(f_hi), &obj_hi.witness).expect("tcb c5 vd>=8");
        let b_hi = find_mem_op_bytes(&obj_hi);
        assert_eq!(
            b_hi[0], 0xC5,
            "{tag}: vd>=8 with base<8 must still emit 0xC5: {b_hi:02x?}"
        );
        assert_eq!(b_hi[1] >> 7, 0, "{tag}: vd>=8 must set VEX2 ~R=0");

        // 3) base >= 8 -> 3-byte 0xC4 VEX, +1 byte longer than 0xC5
        let (f_c4, low_c4) = build_mem_op_kernel(&format!("{tag}_c4"), spec, vd_lo, vl, r_r8, None);
        let obj_c4 = compile_x86_64_object(&low_c4).expect("compile c4 base>=8");
        check_lowering(&RvsdgModule::single(f_c4), &obj_c4.witness).expect("tcb c4 base>=8");
        assert!(decode_x86_stream(&obj_c4.code_bytes).is_ok());
        let b_c4 = find_mem_op_bytes(&obj_c4);
        assert_eq!(
            b_c4[0], 0xC4,
            "{tag}: expected 0xC4 for base>=8: {b_c4:02x?}"
        );
        assert_ne!(b_c5[0], b_c4[0]);
        assert_eq!(b_c5.len() + 1, b_c4.len());

        // 4) base < 8, index < 8 -> 2-byte 0xC5 VEX
        let (f_ix_lo, low_ix_lo) = build_mem_op_kernel(
            &format!("{tag}_c5_ixlo"),
            spec,
            vd_lo,
            vl,
            r_rsi,
            Some(r_rcx),
        );
        let obj_ix_lo = compile_x86_64_object(&low_ix_lo).expect("compile c5 ix<8");
        check_lowering(&RvsdgModule::single(f_ix_lo), &obj_ix_lo.witness).expect("tcb c5 ix<8");
        let b_ix_lo = find_mem_op_bytes(&obj_ix_lo);
        assert_eq!(
            b_ix_lo[0], 0xC5,
            "{tag}: expected 0xC5 for idx<8: {b_ix_lo:02x?}"
        );

        // 5) base < 8, index >= 8 -> 3-byte 0xC4 VEX
        let (f_ix_hi, low_ix_hi) = build_mem_op_kernel(
            &format!("{tag}_c4_ixhi"),
            spec,
            vd_lo,
            vl,
            r_rsi,
            Some(r_r9),
        );
        let obj_ix_hi = compile_x86_64_object(&low_ix_hi).expect("compile c4 ix>=8");
        check_lowering(&RvsdgModule::single(f_ix_hi), &obj_ix_hi.witness).expect("tcb c4 ix>=8");
        let b_ix_hi = find_mem_op_bytes(&obj_ix_hi);
        assert_eq!(
            b_ix_hi[0], 0xC4,
            "{tag}: expected 0xC4 for idx>=8: {b_ix_hi:02x?}"
        );
        assert_ne!(b_ix_lo[0], b_ix_hi[0]);
        assert_eq!(b_ix_lo.len() + 1, b_ix_hi.len());
    }

    // Verify full `euclid_f32` loop emits 0xC5 VEX on every fused `vsubps [mem]`.
    let (f_euclid, low_euclid) = lower_euclid_f32("w13e_euclid_f32");
    let obj_euclid = compile_x86_64_object(&low_euclid).expect("compile euclid_f32");
    check_lowering(&RvsdgModule::single(f_euclid), &obj_euclid.witness).expect("tcb euclid_f32");
    assert_eq!(low_euclid.reg_map.spills, 0);
    assert_eq!(low_euclid.reg_map.frame_bytes, 0);
    let mut vsubps_c5_count = 0usize;
    for blk in &obj_euclid.witness.blocks {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            if matches!(
                ins.op,
                MachineOp::Alu {
                    kind: AluKind::FSub,
                    rhs: MachineOperand::Mem { .. },
                    ..
                }
            ) {
                let s = &obj_euclid.code_bytes[off..off + len];
                assert_eq!(
                    s[0], 0xC5,
                    "euclid_f32 vsubps [mem] must emit 0xC5: {s:02x?}"
                );
                assert_eq!(s[2], 0x5C);
                vsubps_c5_count += 1;
            }
            off += len;
        }
    }
    assert!(
        vsubps_c5_count >= 4,
        "expected >= 4 fused 0xC5 vsubps [mem] insns, got {vsubps_c5_count}"
    );

    // Verify full `xor_popcnt` (U64 and U8) emits 0xC5 VEX on every fused `vpxor [mem]`.
    for (tag, ty) in [("w13e_xor_u64", U64), ("w13e_xor_u8", U8)] {
        let f_xp = build_xor_popcnt_ir(tag, ty, None);
        let low_xp = select_function(&f_xp, None, None, PROF).expect("select xor_popcnt");
        let obj_xp = compile_x86_64_object(&low_xp).expect("compile xor_popcnt");
        check_lowering(&RvsdgModule::single(f_xp), &obj_xp.witness).expect("tcb xor_popcnt");
        assert_eq!(low_xp.reg_map.spills, 0);
        let mut vpxor_c5_count = 0usize;
        for blk in &obj_xp.witness.blocks {
            let mut off = blk.byte_offset;
            for ins in &blk.instrs {
                let len = usize::from(ins.byte_len);
                if matches!(
                    ins.op,
                    MachineOp::Alu {
                        kind: AluKind::Xor,
                        rhs: MachineOperand::Mem { .. },
                        ..
                    }
                ) {
                    let s = &obj_xp.code_bytes[off..off + len];
                    assert_eq!(s[0], 0xC5, "{tag}: vpxor [mem] must emit 0xC5: {s:02x?}");
                    assert_eq!(s[2], 0xEF);
                    vpxor_c5_count += 1;
                }
                off += len;
            }
        }
        assert!(
            vpxor_c5_count >= 1,
            "{tag}: expected fused 0xC5 vpxor [mem]"
        );
    }
}

#[test]
fn law2_c5_vex_mem_et_exec_parity_and_counterfactuals() {
    let mut seed = 0x13E0_C500_5EED_CAFEu64;

    // 1) Direct ET_EXEC parity between 0xC5 (base < 8) and 0xC4 (base >= 8) kernels.
    let a_f32: Vec<f32> = (0..16)
        .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.05)
        .collect();
    let mut b_f32: Vec<f32> = (0..16)
        .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.05)
        .collect();
    let pack_f32 = |xs: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };
    let (_, low_fsub_c5) = build_mem_op_kernel(
        "exec_fsub_c5",
        MemOpSpec::Alu(AluKind::FSub, SelectedClass::VecF32x8, F32, 8, 4),
        PhysReg::vec(2),
        PhysReg::vec(1),
        PhysReg::gpr(3),
        None,
    );
    let (_, low_fsub_c4) = build_mem_op_kernel(
        "exec_fsub_c4",
        MemOpSpec::Alu(AluKind::FSub, SelectedClass::VecF32x8, F32, 8, 4),
        PhysReg::vec(2),
        PhysReg::vec(1),
        PhysReg::gpr(5),
        None,
    );
    let spec_fsub = ExecSpec {
        buf_inputs: vec![pack_f32(&a_f32), pack_f32(&b_f32), vec![0u8; 64]],
        primary_out_buf: Some(2),
        ..ExecSpec::default()
    };
    let out_fsub_c5 = run_live_elf_exec(
        "exec_fsub_c5",
        &compile_x86_64_exec(&low_fsub_c5, &spec_fsub)
            .expect("exec fsub c5")
            .elf_bytes,
    );
    let out_fsub_c4 = run_live_elf_exec(
        "exec_fsub_c4",
        &compile_x86_64_exec(&low_fsub_c4, &spec_fsub)
            .expect("exec fsub c4")
            .elf_bytes,
    );
    assert_eq!(out_fsub_c5, out_fsub_c4, "0xC5 vs 0xC4 vsubps must match");
    for k in 0..8 {
        let got = f32::from_le_bytes(out_fsub_c5[k * 4..(k + 1) * 4].try_into().unwrap());
        let exp = a_f32[k] - b_f32[k];
        assert_eq!(got.to_bits(), exp.to_bits(), "vsubps lane {k} mismatch");
    }
    b_f32[3] += 2.25;
    let out_fsub_mut = run_live_elf_exec(
        "exec_fsub_c5_mut",
        &compile_x86_64_exec(
            &low_fsub_c5,
            &ExecSpec {
                buf_inputs: vec![pack_f32(&a_f32), pack_f32(&b_f32), vec![0u8; 64]],
                primary_out_buf: Some(2),
                ..ExecSpec::default()
            },
        )
        .expect("exec fsub mut")
        .elf_bytes,
    );
    assert_ne!(out_fsub_c5, out_fsub_mut);

    let a_u64: Vec<u8> = (0..64)
        .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
        .collect();
    let mut b_u64: Vec<u8> = (0..64)
        .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
        .collect();
    let (_, low_xor_c5) = build_mem_op_kernel(
        "exec_xor_c5",
        MemOpSpec::Alu(AluKind::Xor, SelectedClass::VecI64x4, U64, 4, 8),
        PhysReg::vec(2),
        PhysReg::vec(1),
        PhysReg::gpr(3),
        None,
    );
    let (_, low_xor_c4) = build_mem_op_kernel(
        "exec_xor_c4",
        MemOpSpec::Alu(AluKind::Xor, SelectedClass::VecI64x4, U64, 4, 8),
        PhysReg::vec(2),
        PhysReg::vec(1),
        PhysReg::gpr(5),
        None,
    );
    let spec_xor = ExecSpec {
        buf_inputs: vec![a_u64.clone(), b_u64.clone(), vec![0u8; 64]],
        primary_out_buf: Some(2),
        ..ExecSpec::default()
    };
    let out_xor_c5 = run_live_elf_exec(
        "exec_xor_c5",
        &compile_x86_64_exec(&low_xor_c5, &spec_xor)
            .expect("exec xor c5")
            .elf_bytes,
    );
    let out_xor_c4 = run_live_elf_exec(
        "exec_xor_c4",
        &compile_x86_64_exec(&low_xor_c4, &spec_xor)
            .expect("exec xor c4")
            .elf_bytes,
    );
    assert_eq!(out_xor_c5, out_xor_c4, "0xC5 vs 0xC4 vpxor must match");
    for k in 0..32 {
        assert_eq!(out_xor_c5[k], a_u64[k] ^ b_u64[k], "vpxor byte {k}");
    }
    b_u64[17] ^= 0x5A;
    let out_xor_mut = run_live_elf_exec(
        "exec_xor_c5_mut",
        &compile_x86_64_exec(
            &low_xor_c5,
            &ExecSpec {
                buf_inputs: vec![a_u64, b_u64, vec![0u8; 64]],
                primary_out_buf: Some(2),
                ..ExecSpec::default()
            },
        )
        .expect("exec xor mut")
        .elf_bytes,
    );
    assert_ne!(out_xor_c5, out_xor_mut);

    // 2) Full euclid_f32 ET_EXEC 0-ULP parity + counterfactuals across dims.
    let (_fe, low_euclid) = lower_euclid_f32("exec_euclid_c5");
    for d in [0usize, 1, 7, 8, 9, 15, 16, 31, 32, 33, 64, 128, 256, 384] {
        let av: Vec<f32> = (0..d)
            .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.01)
            .collect();
        let mut bv: Vec<f32> = (0..d)
            .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.01)
            .collect();
        let out = run_live_elf_exec(
            &format!("euclid_c5_d{d}"),
            &compile_x86_64_exec(
                &low_euclid,
                &ExecSpec {
                    buf_inputs: vec![pack_f32(&av), pack_f32(&bv)],
                    ..ExecSpec::default()
                },
            )
            .expect("exec euclid")
            .elf_bytes,
        );
        let got = f32::from_le_bytes(out[..4].try_into().unwrap());
        let exp = ref_f32_l2_tree(&av, &bv);
        assert_eq!(got.to_bits(), exp.to_bits(), "euclid d={d} bit mismatch");
        if d > 0 {
            bv[d - 1] += 3.25;
            let mut_out = run_live_elf_exec(
                &format!("euclid_c5_mut_d{d}"),
                &compile_x86_64_exec(
                    &low_euclid,
                    &ExecSpec {
                        buf_inputs: vec![pack_f32(&av), pack_f32(&bv)],
                        ..ExecSpec::default()
                    },
                )
                .expect("exec euclid mut")
                .elf_bytes,
            );
            assert_ne!(out[..4], mut_out[..4]);
        }
    }

    // 3) Full xor_popcnt (U64 + U8) ET_EXEC parity + counterfactuals.
    let f_u64 = build_xor_popcnt_ir("exec_xp_u64", U64, None);
    let low_u64 = select_function(&f_u64, None, None, PROF).expect("select u64");
    let f_u8 = build_xor_popcnt_ir("exec_xp_u8", U8, None);
    let low_u8 = select_function(&f_u8, None, None, PROF).expect("select u8");
    for d in [0usize, 1, 7, 8, 9, 16, 32, 64, 128] {
        let ax: Vec<u8> = (0..d * 8)
            .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
            .collect();
        let mut bx: Vec<u8> = (0..d * 8)
            .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
            .collect();
        let out64 = run_live_elf_exec(
            &format!("xp_u64_d{d}"),
            &compile_x86_64_exec(
                &low_u64,
                &ExecSpec {
                    buf_inputs: vec![ax.clone(), bx.clone()],
                    ..ExecSpec::default()
                },
            )
            .expect("exec xp u64")
            .elf_bytes,
        );
        assert_eq!(
            u64::from_le_bytes(out64[..8].try_into().unwrap()),
            ref_xor_popcnt_u64(&ax, &bx)
        );
        let out8 = run_live_elf_exec(
            &format!("xp_u8_d{d}"),
            &compile_x86_64_exec(
                &low_u8,
                &ExecSpec {
                    buf_inputs: vec![ax.clone(), bx.clone()],
                    ..ExecSpec::default()
                },
            )
            .expect("exec xp u8")
            .elf_bytes,
        );
        assert_eq!(
            u64::from_le_bytes(out8[..8].try_into().unwrap()),
            ref_xor_popcnt_u8(&ax, &bx)
        );
        if d > 0 {
            bx[d * 8 - 1] ^= 0x80;
            let mut8 = run_live_elf_exec(
                &format!("xp_u8_mut_d{d}"),
                &compile_x86_64_exec(
                    &low_u8,
                    &ExecSpec {
                        buf_inputs: vec![ax, bx],
                        ..ExecSpec::default()
                    },
                )
                .expect("exec xp u8 mut")
                .elf_bytes,
            );
            assert_ne!(out8[..8], mut8[..8]);
        }
    }
}

#[test]
fn law3_c5_vex_mem_z3_byte_tv_and_1byte_mutant_rejection() {
    // 1) End-to-end Z3 QF_BV byte-TV on xor_popcnt (U64 & U8 s16, containing 0xC5 vpxor [mem]).
    for (tag, ty, slen) in [("tv_xp_u64", U64, None), ("tv_xp_u8", U8, Some(16usize))] {
        let f = build_xor_popcnt_ir(tag, ty, slen);
        let low = select_function(&f, None, None, PROF).expect("select");
        let obj = compile_x86_64_object(&low).expect("compile obj");
        let rep =
            verify_emitted_kernel_bytes(&f, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
                .expect("z3 byte tv");
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag}: expected ProvenEquivalent"
        );

        let mut mut_code = obj.code_bytes.clone();
        let mut flipped = false;
        for blk in &obj.witness.blocks {
            let mut off = blk.byte_offset;
            for ins in &blk.instrs {
                let len = usize::from(ins.byte_len);
                if matches!(
                    ins.op,
                    MachineOp::Alu {
                        kind: AluKind::Xor,
                        rhs: MachineOperand::Mem { .. },
                        ..
                    }
                ) {
                    assert_eq!(mut_code[off], 0xC5);
                    mut_code[off + 2] = 0xEB; // flip vpxor (0xEF) -> vpor (0xEB)
                    flipped = true;
                    break;
                }
                off += len;
            }
            if flipped {
                break;
            }
        }
        assert!(flipped, "{tag}: missing 0xC5 vpxor [mem]");
        let rep_bad = verify_emitted_kernel_bytes(&f, &obj.witness, &mut_code, None, Z3_TIMEOUT_MS)
            .expect("z3 mutant");
        assert!(
            matches!(rep_bad.verdict, TvVerdict::Counterexample(_)),
            "{tag}: 1-byte mutant must produce Counterexample, got {:?}",
            rep_bad.verdict
        );
    }

    // 2) End-to-end Z3 witness_bisim on 0xC5 vsubps [mem] kernel + 1-byte ELF mutant kill.
    let (f_sub, low_sub) = build_mem_op_kernel(
        "tv_fsub_c5",
        MemOpSpec::Alu(AluKind::FSub, SelectedClass::VecF32x8, F32, 8, 4),
        PhysReg::vec(2),
        PhysReg::vec(1),
        PhysReg::gpr(3),
        None,
    );
    let obj_sub = compile_x86_64_object(&low_sub).expect("compile vsubps c5");
    let mem_bytes = find_mem_op_bytes(&obj_sub);
    assert_eq!(mem_bytes[0], 0xC5);
    assert_eq!(mem_bytes[2], 0x5C);
    let uw = emit_untrusted_witness_from_equiv(&f_sub, &obj_sub.witness)
        .expect("emit_untrusted_witness_from_equiv");
    let rep_sub = verify_with_witness(&f_sub, &obj_sub.elf_bytes, &uw, Z3_TIMEOUT_MS)
        .expect("verify_with_witness vsubps c5");
    assert_eq!(rep_sub.verdict, TvVerdict::ProvenEquivalent);

    let code_pos = obj_sub
        .elf_bytes
        .windows(obj_sub.code_bytes.len())
        .position(|w| w == obj_sub.code_bytes.as_slice())
        .expect("code_bytes in ELF");
    let vsub_off = obj_sub
        .code_bytes
        .windows(mem_bytes.len())
        .position(|w| w == mem_bytes.as_slice())
        .expect("0xC5 vsubps slice in code_bytes");
    let mut bad_elf = obj_sub.elf_bytes.clone();
    bad_elf[code_pos + vsub_off + 2] = 0x58; // mutate vsubps (0x5C) -> vaddps (0x58)
    let rep_sub_bad =
        verify_with_witness(&f_sub, &bad_elf, &uw, Z3_TIMEOUT_MS).expect("verify_with_witness mut");
    assert!(
        matches!(rep_sub_bad.verdict, TvVerdict::Counterexample(_)),
        "0xC5 vsubps 1-byte mutant must yield Counterexample, got {:?}",
        rep_sub_bad.verdict
    );

    // 3) Fail-closed TCB negative knockouts on 0xC5 vsubps [mem] (pp bit, L bit, opcode).
    let (f_euc, low_euc) = lower_euclid_f32("tcb_ko_euclid_c5");
    let obj_euc = compile_x86_64_object(&low_euc).expect("compile obj");
    let opt_mod = RvsdgModule::single(f_euc);
    for (label, byte_delta, xor_mask) in [
        ("pp=1 (vsubpd)", 1usize, 0x01u8),
        ("L=0 (128-bit)", 1usize, 0x04u8),
        ("opc=0x58 (vaddps)", 2usize, 0x04u8),
    ] {
        let mut bad_w = obj_euc.witness.clone();
        let mut mutated = false;
        for blk in &bad_w.blocks {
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
                    let abs = bad_w.layout.code_offset + off;
                    assert_eq!(bad_w.bytes[abs], 0xC5);
                    bad_w.bytes[abs + byte_delta] ^= xor_mask;
                    mutated = true;
                }
                off += usize::from(ins.byte_len);
            }
        }
        assert!(mutated, "{label}: missing vsubps [mem]");
        assert!(
            check_lowering(&opt_mod, &bad_w).is_err(),
            "TCB must reject 0xC5 vsubps [mem] mutant `{label}` fail-closed"
        );
    }
}
