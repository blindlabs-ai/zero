#![forbid(unsafe_code)]

//! Wave-11B Lane P3 (`O_P3`) Laws:
//! - Law 1: 8x-accumulator Zen 2 FMAC roofline (`T = 256`, `disp8` split in `vec8_main_blk`,
//!   streamlined `vec8_post_blk -> v1_hdr` fallthrough), `0` spills, `0` `rsp_mem`,
//!   `8` distinct `vfmadd231ps` accumulators, interleaved `vsubps [mem]`, and `check_lowering`
//!   + 1-byte mutant kill.
//! - Law 2: Live `ET_EXEC` 0-ULP parity across `d = 0..=1536` (`8x` + `4x`/`1x`/scalar tail
//!   cascade), IEEE-754 `NaN`/`+/-Inf`/`-0.0`/`d=0` edges, and counterfactual `assert_ne!`.
//! - Law 3: SplitMix64 accuracy audit (`max_ulp_vs_f64 <= treeFmaDepth8(d)` +
//!   `max_ulp_vs_qdrant_4acc`) and Z3 TV `ProvenEquivalent` + 1-byte mutant kills.
//! - Law 4: High-iteration Zen 2 latency roofline (`d = 32..=1536`) + Lean/0-`.olean` hygiene.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::time::Instant;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::isle::monoid_avx2::try_lower_twobuf_reduce_spec;
use zero::asm::isle::{LoweredFunction, LoweredOp, packed_base_reg_map};
use zero::asm::{
    ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function, verify_elf64_object,
};
use zero::fe::parse_rust_module;
use zero::ir::BufAccess::ReadOnly;
use zero::ir::CmpKind::{Uge, Ult};
use zero::ir::ElemTy::{Bool, F32, I32, MemToken, Ptr, U8, U64};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, ElemTy, Function, MachineOperand, NodeId, Op, RegionId,
    RegionKind, RvsdgModule, ValueDomain,
};
use zero::monoid::{
    TwoBufReduceOp, classify_twobuf_reduce_with_fp_flag, validate_twobuf_reduce_spec,
};
use zero::opt::prove_and_optimize;
use zero::tcb::check_lowering;
use zero::tv::smt2_fp::verify_ir_fp_against_bytes;
use zero::tv::x86_decode::decode_x86_stream;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 20_000;
const DISPATCH_8ACC_T: usize = 256;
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
        f.validate().expect("IR must validate");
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
    fn min_slice_len(&self, r: RegionId, ba: u8, bb: u8) -> NodeId {
        let la = self.pn(r, U64, Op::SliceLen(ba));
        let lb = self.pn(r, U64, Op::SliceLen(bb));
        self.pn(r, U64, Op::Min(la, lb))
    }
}

fn build_f32_reduce_ir(name: &str, is_l2: bool, init_bits: u32, neg_out: bool) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, F32);
    let bb = b.buf("b", ReadOnly, F32);
    let mem = b.param("mem", MemToken);
    let lim = b.min_slice_len(root, ba, bb);
    let c0_u64 = b.ci(root, U64, 0);
    let c0_f32 = b.cf32(root, init_bits);
    let pred = b.pn(root, Bool, Op::Cmp(Ult, c0_u64, lim));
    let mut f = b.0.borrow_mut();
    let br_skip = f.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let tys = [U64, F32, MemToken];
    let skip_args: Vec<NodeId> = tys
        .iter()
        .map(|&t| f.add_region_arg(br_skip, t, None))
        .collect();
    f.set_results(br_skip, skip_args);
    let br_run = f.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let run_args: Vec<NodeId> = tys
        .iter()
        .map(|&t| f.add_region_arg(br_run, t, None))
        .collect();
    let tb = f.new_region(br_run, RegionKind::ThetaBody { theta_node: 0 });
    let args: Vec<NodeId> = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
    drop(f);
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
    let th = b.pn(
        br_run,
        MemToken,
        Op::Theta {
            body: tb,
            inputs: run_args,
            output_tys: tys.to_vec(),
        },
    );
    if let Some(r) = b.0.borrow_mut().regions.get_mut(tb) {
        r.kind = RegionKind::ThetaBody { theta_node: th };
    }
    let tproj: Vec<NodeId> = (0..3)
        .map(|k| {
            b.pn(
                br_run,
                tys[k],
                Op::Project {
                    owner: th,
                    index: k,
                },
            )
        })
        .collect();
    b.res(br_run, tproj);
    let g = b.pn(
        root,
        tys[0],
        Op::Gamma {
            pred,
            inputs: vec![c0_u64, c0_f32, mem],
            branches: vec![br_skip, br_run],
            output_tys: tys.to_vec(),
        },
    );
    let gproj: Vec<NodeId> = (0..3)
        .map(|k| b.pn(root, tys[k], Op::Project { owner: g, index: k }))
        .collect();
    let out = if neg_out {
        b.pn(root, F32, Op::Neg(gproj[1]))
    } else {
        gproj[1]
    };
    b.res(root, vec![out]);
    b.finish(vec![F32])
}

fn build_sub_sq_u8_i32_ir(name: &str) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, U8);
    let bb = b.buf("b", ReadOnly, U8);
    let mem = b.param("mem", MemToken);
    let lim = b.min_slice_len(root, ba, bb);
    let c0_u64 = b.ci(root, U64, 0);
    let c0_i32 = b.ci(root, I32, 0);
    let pred = b.pn(root, Bool, Op::Cmp(Ult, c0_u64, lim));
    let mut f = b.0.borrow_mut();
    let br_skip = f.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let tys = [U64, I32, MemToken];
    let skip_args: Vec<NodeId> = tys
        .iter()
        .map(|&t| f.add_region_arg(br_skip, t, None))
        .collect();
    f.set_results(br_skip, skip_args);
    let br_run = f.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let run_args: Vec<NodeId> = tys
        .iter()
        .map(|&t| f.add_region_arg(br_run, t, None))
        .collect();
    let tb = f.new_region(br_run, RegionKind::ThetaBody { theta_node: 0 });
    let args: Vec<NodeId> = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
    drop(f);
    let (i, acc, tmem) = (args[0], args[1], args[2]);
    let la = b.pn(
        tb,
        U8,
        Op::Load {
            buf: ba,
            idx: i,
            mem: tmem,
        },
    );
    let lb = b.pn(
        tb,
        U8,
        Op::Load {
            buf: bb,
            idx: i,
            mem: tmem,
        },
    );
    let ca = b.pn(
        tb,
        I32,
        Op::Cast {
            val: la,
            to: I32,
            signed: false,
        },
    );
    let cb = b.pn(
        tb,
        I32,
        Op::Cast {
            val: lb,
            to: I32,
            signed: false,
        },
    );
    let diff = b.pn(tb, I32, Op::Sub(ca, cb));
    let sq = b.pn(tb, I32, Op::Mul(diff, diff));
    let next_acc = b.pn(tb, I32, Op::Add(acc, sq));
    let c1 = b.ci(tb, U64, 1);
    let next_i = b.pn(tb, U64, Op::Add(i, c1));
    let cond = b.pn(tb, Bool, Op::Cmp(Ult, next_i, lim));
    b.res(tb, vec![cond, next_i, next_acc, tmem]);
    let th = b.pn(
        br_run,
        MemToken,
        Op::Theta {
            body: tb,
            inputs: run_args,
            output_tys: tys.to_vec(),
        },
    );
    if let Some(r) = b.0.borrow_mut().regions.get_mut(tb) {
        r.kind = RegionKind::ThetaBody { theta_node: th };
    }
    let tproj: Vec<NodeId> = (0..3)
        .map(|k| {
            b.pn(
                br_run,
                tys[k],
                Op::Project {
                    owner: th,
                    index: k,
                },
            )
        })
        .collect();
    b.res(br_run, tproj);
    let g = b.pn(
        root,
        tys[0],
        Op::Gamma {
            pred,
            inputs: vec![c0_u64, c0_i32, mem],
            branches: vec![br_skip, br_run],
            output_tys: tys.to_vec(),
        },
    );
    let gproj: Vec<NodeId> = (0..3)
        .map(|k| b.pn(root, tys[k], Op::Project { owner: g, index: k }))
        .collect();
    b.res(root, vec![gproj[1]]);
    b.finish(vec![I32])
}

fn lower_f32(
    name: &str,
    is_l2: bool,
    init_bits: u32,
    neg_out: bool,
) -> (Function, LoweredFunction) {
    let f = build_f32_reduce_ir(name, is_l2, init_bits, neg_out);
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

fn objdump_bytes(tag: &str, bytes: &[u8], raw_bin: bool, code_len: usize) -> String {
    let ext = if raw_bin { "bin" } else { "o" };
    let path = std::env::temp_dir().join(format!("zero_p3_{tag}_{}.{ext}", std::process::id()));
    std::fs::write(&path, bytes).expect("write objdump input");
    let out = if raw_bin {
        Command::new("objdump")
            .args(["-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel"])
            .arg(&path)
            .output()
            .expect("objdump bin")
    } else {
        let stop = format!("--stop-address=0x{code_len:x}");
        Command::new("objdump")
            .args(["-d", "-M", "intel", &stop])
            .arg(&path)
            .output()
            .expect("objdump elf")
    };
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

fn ref_f32_tree(
    a: &[f32],
    b: &[f32],
    is_l2: bool,
    init: f32,
    neg_out: bool,
    thresh_8x: usize,
) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return if neg_out { -init } else { init };
    }
    let mut acc = [[0.0f32; 8]; 8];
    let mut i = 0usize;
    let term = |x: f32, y: f32, prev: f32| -> f32 {
        if is_l2 {
            let d = x - y;
            d.mul_add(d, prev)
        } else {
            x.mul_add(y, prev)
        }
    };
    if n >= thresh_8x {
        while i + 64 <= n {
            for k in 0..8 {
                let base = i + k * 8;
                for lane in 0..8 {
                    acc[k][lane] = term(a[base + lane], b[base + lane], acc[k][lane]);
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
                acc[k][lane] = term(a[base + lane], b[base + lane], acc[k][lane]);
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
            acc[0][lane] = term(a[i + lane], b[i + lane], acc[0][lane]);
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
        scalar = term(a[i], b[i], scalar);
        i += 1;
    }
    if neg_out { -scalar } else { scalar }
}

fn tree_fma_depth(d: usize) -> usize {
    d.div_ceil(32) + 5
}

fn tree_fma_depth8(d: usize) -> usize {
    d.div_ceil(64) + 6
}

fn ulp_distance_f32(a: f32, b: f32) -> u32 {
    if a.is_nan() || b.is_nan() {
        return u32::MAX;
    }
    if a == b {
        return 0;
    }
    let to_ordered = |x: f32| -> i32 {
        let bits = x.to_bits() as i32;
        if bits < 0 { i32::MIN - bits } else { bits }
    };
    to_ordered(a).abs_diff(to_ordered(b))
}

#[test]
fn law1_8acc_fmac_interleaved_disp8_zero_spills_and_tcb_mutant_kills() {
    for (tag, is_l2) in [("euclid_f32", true), ("dot_f32", false)] {
        let (f, low) = lower_f32(tag, is_l2, 0, false);
        let obj = compile_x86_64_object(&low).expect("compile_x86_64_object");
        check_lowering(&RvsdgModule::single(f.clone()), &obj.witness)
            .unwrap_or_else(|e| panic!("{tag}: check_lowering failed: {e:?}"));

        assert_eq!(low.reg_map.frame_bytes, 0, "{tag}: frame_bytes != 0");
        assert_eq!(low.reg_map.spills, 0, "{tag}: spills != 0");

        let full_dis = objdump_bytes(tag, &obj.elf_bytes, false, obj.code_bytes.len());
        for line in full_dis.lines() {
            if let Some((_, insn)) = line.to_ascii_lowercase().rsplit_once('\t') {
                assert!(!insn.contains("rsp"), "{tag}: rsp_mem found: {insn}");
                assert!(!insn.contains("[rbp"), "{tag}: rbp_mem found: {insn}");
            }
        }

        let has_256_dispatch = low.blocks.iter().any(|b| {
            b.instrs.iter().any(|ins| {
                matches!(
                    ins.op,
                    LoweredOp::CmpBranch {
                        kind: Uge,
                        rhs: MachineOperand::Imm(i),
                        ..
                    } if i == DISPATCH_8ACC_T as i64
                )
            })
        });
        assert!(
            has_256_dispatch,
            "{tag}: missing Uge {DISPATCH_8ACC_T} dispatch"
        );

        let vec8_main_blk = low
            .blocks
            .iter()
            .find(|b| {
                b.instrs
                    .iter()
                    .filter(|ins| matches!(ins.op, LoweredOp::Fma { .. }))
                    .count()
                    == 8
            })
            .expect("missing 8-FMA vec8_main_blk");
        let bw = obj
            .witness
            .blocks
            .iter()
            .find(|b| b.block_id == vec8_main_blk.id)
            .expect("witness vec8_main_blk");
        let loop_bytes = &obj.code_bytes[bw.byte_offset..bw.byte_offset + bw.byte_len];
        let decoded = decode_x86_stream(loop_bytes).expect("decode vec8_main_blk");
        assert_eq!(
            decoded.len(),
            28,
            "{tag}: expected 28 insns in disp8-split vec8_main_blk"
        );
        assert!(
            bw.byte_len <= 165,
            "{tag}: disp8-split vec8_main_blk byte_len {} > 165",
            bw.byte_len
        );

        let loop_dis = objdump_bytes(&format!("{tag}_v8"), loop_bytes, true, 0);
        let fma_lines: Vec<&str> = loop_dis
            .lines()
            .filter(|l| l.contains("vfmadd231ps"))
            .collect();
        assert_eq!(
            fma_lines.len(),
            8,
            "{tag}: expected 8 vfmadd231ps:\n{loop_dis}"
        );
        let mut fma_accs = BTreeSet::new();
        for l in &fma_lines {
            if let Some((_, rhs)) = l.split_once("vfmadd231ps")
                && let Some(reg) = rhs.trim().split(',').next()
            {
                fma_accs.insert(reg.trim().to_owned());
            }
        }
        assert_eq!(
            fma_accs.len(),
            8,
            "{tag}: need 8 distinct vfmadd231ps accs: {fma_accs:?}"
        );

        let add_32_count = loop_dis
            .lines()
            .filter(|l| l.contains("add") && l.contains(",0x20"))
            .count();
        assert_eq!(
            add_32_count, 2,
            "{tag}: expected 2 mid/end `add r, 0x20` for disp8 split"
        );
        for disp32_off in ["+0x80]", "+0xa0]", "+0xc0]", "+0xe0]"] {
            assert!(
                !loop_dis.contains(disp32_off),
                "{tag}: unexpected disp32 offset {disp32_off} in vec8_main_blk:\n{loop_dis}"
            );
        }

        if is_l2 {
            let vsubps_mem: Vec<&str> = loop_dis
                .lines()
                .filter(|l| l.contains("vsubps") && l.contains("YMMWORD PTR"))
                .collect();
            assert_eq!(
                vsubps_mem.len(),
                8,
                "{tag}: expected 8 interleaved vsubps [mem]"
            );
        } else {
            assert!(
                !loop_dis.contains("vsubps"),
                "{tag}: dot_f32 must emit 0 vsubps"
            );
        }

        // Streamlined vec8_post_blk immediately before v1_hdr with 0 trailing Jump.
        let vec8_post = &low.blocks[vec8_main_blk.id + 1];
        assert!(
            !matches!(
                vec8_post.instrs.last().map(|i| &i.op),
                Some(LoweredOp::Jump { .. })
            ),
            "{tag}: vec8_post_blk must fall through directly into v1_hdr"
        );
        assert_eq!(
            low.blocks[vec8_main_blk.id + 2]
                .instrs
                .iter()
                .filter(|i| matches!(
                    i.op,
                    LoweredOp::CmpBranch {
                        rhs: MachineOperand::Imm(8),
                        ..
                    }
                ))
                .count(),
            1,
            "{tag}: block immediately after vec8_post_blk must be v1_hdr"
        );

        // 1-byte mutant in vec8_main_blk must fail closed in check_lowering.
        let mut bad_w = obj.witness.clone();
        let abs_off = bad_w.layout.code_offset + bw.byte_offset + 2;
        bad_w.bytes[abs_off] ^= 0x01;
        assert!(
            check_lowering(&RvsdgModule::single(f), &bad_w).is_err(),
            "{tag}: 1-byte vec8_main_blk mutant must fail check_lowering"
        );
    }
}

#[test]
fn law2_8acc_and_tail_cascade_live_et_exec_parity_and_ieee754_edges() {
    let _guard = CORE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut seed = 0x0421_F320_8ACC_BEEFu64;
    let dims = [
        0usize, 1, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 96, 127, 128, 192, 255, 256, 257, 288, 319,
        320, 384, 512, 768, 1024, 1536,
    ];

    for (op_tag, is_l2, init_val, neg_out) in [
        ("euclid_p0", true, 0.0f32, false),
        ("euclid_init", true, 1.25f32, false),
        ("euclid_neg", true, 0.0f32, true),
        ("dot_p0", false, 0.0f32, false),
        ("dot_init", false, 1.25f32, false),
        ("dot_neg", false, 0.0f32, true),
    ] {
        let (_f, low) = lower_f32(op_tag, is_l2, init_val.to_bits(), neg_out);
        for &d in &dims {
            let a: Vec<f32> = (0..d)
                .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.01)
                .collect();
            let mut b: Vec<f32> = (0..d)
                .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.01)
                .collect();
            let got = read_f32_le(&run_live_elf_exec(
                &format!("{op_tag}_d{d}"),
                &compile_x86_64_exec(
                    &low,
                    &ExecSpec {
                        buf_inputs: vec![pack_f32s(&a), pack_f32s(&b)],
                        ..ExecSpec::default()
                    },
                )
                .expect("exec")
                .elf_bytes,
            ));
            let exp = ref_f32_tree(&a, &b, is_l2, init_val, neg_out, DISPATCH_8ACC_T);
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "{op_tag} d={d}: got={got} ({:#010x}) != exp={exp} ({:#010x})",
                got.to_bits(),
                exp.to_bits()
            );
            if d > 0 {
                b[d - 1] += 2.75;
                let mut_got = read_f32_le(&run_live_elf_exec(
                    &format!("{op_tag}_mut_d{d}"),
                    &compile_x86_64_exec(
                        &low,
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
                    mut_got.to_bits(),
                    "{op_tag} d={d}: mutated input counterfactual collision"
                );
            }
        }
    }

    // IEEE-754 special values across 8x and 4x/tail lanes.
    let (_fnz, low_nz) = lower_f32("euclid_neg0", true, (-0.0f32).to_bits(), false);
    let d0_neg0 = read_f32_le(&run_live_elf_exec(
        "euclid_d0_neg0",
        &compile_x86_64_exec(
            &low_nz,
            &ExecSpec {
                buf_inputs: vec![Vec::new(), Vec::new()],
                ..ExecSpec::default()
            },
        )
        .expect("d0")
        .elf_bytes,
    ));
    assert_eq!(d0_neg0.to_bits(), 0x8000_0000u32, "d=0 must preserve -0.0");

    let (_fl2, low_l2) = lower_f32("euclid_edges", true, 0, false);
    for (tag, idx, val) in [
        ("nan_0", 0usize, f32::NAN),
        ("nan_255", 255usize, f32::NAN),
        ("nan_256", 256usize, f32::NAN),
        ("nan_319", 319usize, f32::NAN),
        ("pinf_288", 288usize, f32::INFINITY),
        ("ninf_288", 288usize, f32::NEG_INFINITY),
    ] {
        let mut a = vec![1.0f32; 320];
        let b = vec![0.5f32; 320];
        a[idx] = val;
        let got = read_f32_le(&run_live_elf_exec(
            tag,
            &compile_x86_64_exec(
                &low_l2,
                &ExecSpec {
                    buf_inputs: vec![pack_f32s(&a), pack_f32s(&b)],
                    ..ExecSpec::default()
                },
            )
            .expect("edge exec")
            .elf_bytes,
        ));
        if val.is_nan() {
            assert!(got.is_nan(), "{tag}: expected NaN, got {got}");
        } else {
            assert!(
                got.is_infinite() && got.is_sign_positive(),
                "{tag}: expected +Inf"
            );
        }
    }
}

#[test]
fn law3_splitmix64_accuracy_audit_tree_fma_depth8_and_z3_tv() {
    let _guard = CORE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ 0x0421_F320u64;
    let u = 2.0f64.powi(-24);

    assert_eq!(tree_fma_depth8(1536), 30);
    assert_eq!(tree_fma_depth8(32), 7);
    assert_eq!(tree_fma_depth(32), 6);
    assert!(tree_fma_depth8(32) > tree_fma_depth(32));

    for (tag, is_l2, nonneg_dot) in [
        ("euclid_f32", true, false),
        ("dot_f32_nonneg", false, true),
        ("dot_f32_signed", false, false),
    ] {
        let (_f, low) = lower_f32(tag, is_l2, 0, false);
        for &d in &[32usize, 128, 256, 768, 1536] {
            let mut max_ulp_f64 = 0u32;
            let mut max_ulp_4acc = 0u32;
            for trial in 0..16 {
                let sample = |s: &mut u64| -> f32 {
                    if nonneg_dot {
                        ((splitmix64(s) % 10000) as f32 + 1.0) * 0.001
                    } else {
                        ((splitmix64(s) % 20001) as f32 - 10000.0) * 0.001
                    }
                };
                let a: Vec<f32> = (0..d).map(|_| sample(&mut seed)).collect();
                let b: Vec<f32> = (0..d).map(|_| sample(&mut seed)).collect();
                let got = read_f32_le(&run_live_elf_exec(
                    &format!("acc_{tag}_{d}_{trial}"),
                    &compile_x86_64_exec(
                        &low,
                        &ExecSpec {
                            buf_inputs: vec![pack_f32s(&a), pack_f32s(&b)],
                            ..ExecSpec::default()
                        },
                    )
                    .expect("acc exec")
                    .elf_bytes,
                ));
                let mut ref_f64 = 0.0f64;
                let mut abs_cond = 0.0f64;
                for (&x, &y) in a.iter().zip(&b) {
                    let (xf, yf) = (f64::from(x), f64::from(y));
                    let term = if is_l2 {
                        (xf - yf) * (xf - yf)
                    } else {
                        xf * yf
                    };
                    ref_f64 += term;
                    abs_cond += term.abs();
                }
                let ref_4acc = ref_f32_tree(&a, &b, is_l2, 0.0, false, usize::MAX);
                max_ulp_f64 = max_ulp_f64.max(ulp_distance_f32(got, ref_f64 as f32));
                max_ulp_4acc = max_ulp_4acc.max(ulp_distance_f32(got, ref_4acc));

                let k = (tree_fma_depth8(d) + usize::from(is_l2) * 2) as f64;
                let gamma_k = (k * u) / (1.0 - k * u);
                let abs_err = (f64::from(got) - ref_f64).abs();
                assert!(
                    abs_err <= gamma_k * abs_cond,
                    "{tag} d={d}: abs_err={abs_err:e} > Higham bound={:e}",
                    gamma_k * abs_cond
                );
            }
            let depth8 = tree_fma_depth8(d) as u32;
            if is_l2 || nonneg_dot {
                assert!(
                    max_ulp_f64 <= depth8,
                    "{tag} d={d}: max_ulp_vs_f64={max_ulp_f64} > treeFmaDepth8={depth8}"
                );
            }
            eprintln!(
                "ACCURACY_P3 {tag} d={d:4}: max_ulp_vs_f64={max_ulp_f64} (bound={depth8}) max_ulp_vs_qdrant_4acc={max_ulp_4acc}"
            );
        }
    }

    // Z3 QF_FP ProvenEquivalent + 1-bit mutant kills on FSub+FMA & FMA scalar kernels.
    for (tag, src) in [
        (
            "qf_fp_l2_step",
            "pub fn l2_step(a: f32, b: f32, c: f32) -> f32 { let d = a - b; d.mul_add(d, c) }",
        ),
        (
            "qf_fp_dot_step",
            "pub fn dot_step(a: f32, b: f32, c: f32) -> f32 { a.mul_add(b, c) }",
        ),
    ] {
        let m = parse_rust_module(src).expect("parse fp src");
        let f = m.functions[m.entry].clone();
        let opt = prove_and_optimize(&f, PROF).expect("opt fp");
        let lf = select_function(
            &opt.optimized.func,
            Some(&opt.post_fixpoint.witness),
            Some(&opt.reg_map),
            PROF,
        )
        .expect("select fp");
        let obj = compile_x86_64_object(&lf).expect("obj fp");
        verify_elf64_object(&obj.elf_bytes).expect("elf fp");
        let verdict = verify_ir_fp_against_bytes(&f, &obj.code_bytes, Z3_TIMEOUT_MS as u32)
            .expect("QF_FP verdict");
        assert_eq!(verdict, TvVerdict::ProvenEquivalent, "{tag}: QF_FP UNSAT");

        let mut killed = false;
        for pos in (0..obj.code_bytes.len()).rev() {
            for mask in [0x01u8, 0x02, 0x04, 0x08, 0x10, 0x20] {
                let mut bad = obj.code_bytes.clone();
                bad[pos] ^= mask;
                if let Ok(TvVerdict::Counterexample(model)) =
                    verify_ir_fp_against_bytes(&f, &bad, Z3_TIMEOUT_MS as u32)
                {
                    assert!(!model.is_empty());
                    killed = true;
                    break;
                }
            }
            if killed {
                break;
            }
        }
        assert!(killed, "{tag}: 1-bit flip must yield QF_FP Counterexample");
    }

    // Z3 QF_BV ProvenEquivalent + 1-byte mutant kill on twobuf_reduce kernel.
    let f_sq = build_sub_sq_u8_i32_ir("sub_sq_u8_i32_p3_tv");
    let low_sq = select_function(&f_sq, None, None, PROF).expect("select sub_sq");
    let obj_sq = compile_x86_64_object(&low_sq).expect("obj sub_sq");
    let rep_sq = verify_emitted_kernel_bytes(
        &f_sq,
        &obj_sq.witness,
        &obj_sq.code_bytes,
        None,
        Z3_TIMEOUT_MS,
    )
    .expect("Z3 QF_BV sub_sq");
    assert_eq!(rep_sq.verdict, TvVerdict::ProvenEquivalent);
    let text_len = obj_sq.witness.layout.code_len;
    let mut killed_sq = false;
    for probe_off in [text_len / 2, text_len - 4, 2] {
        let mut mut_bytes = obj_sq.code_bytes.clone();
        mut_bytes[probe_off] ^= 0x01;
        let rep_mut =
            verify_emitted_kernel_bytes(&f_sq, &obj_sq.witness, &mut_bytes, None, Z3_TIMEOUT_MS);
        if matches!(rep_mut, Ok(ref r) if matches!(r.verdict, TvVerdict::Counterexample { .. }))
            || rep_mut.is_err()
        {
            killed_sq = true;
            break;
        }
    }
    assert!(killed_sq, "sub_sq 1-byte mutant must fail Z3 QF_BV TV");
}

#[test]
fn law4_zen2_8acc_roofline_bench_and_0_olean_hygiene() {
    let _guard = CORE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let big_a: Vec<f32> = (0..1536).map(|i| (i as f32) * 0.001 + 0.5).collect();
    let big_b: Vec<f32> = (0..1536).map(|i| (i as f32) * 0.002 - 0.25).collect();
    let (_fl2, low_l2) = lower_f32("zen2_euclid", true, 0, false);
    let (_fdt, low_dot) = lower_f32("zen2_dot", false, 0, false);

    let time_ns = |low: &LoweredFunction, d: usize| -> f64 {
        let iters = ((100_000_000usize / d.max(1)).max(200_000)) as u64;
        let e1 = compile_x86_64_exec(
            low,
            &ExecSpec {
                buf_inputs: vec![pack_f32s(&big_a[..d]), pack_f32s(&big_b[..d])],
                bench_iters: 1,
                ..ExecSpec::default()
            },
        )
        .expect("e1");
        let en = compile_x86_64_exec(
            low,
            &ExecSpec {
                buf_inputs: vec![pack_f32s(&big_a[..d]), pack_f32s(&big_b[..d])],
                bench_iters: iters,
                ..ExecSpec::default()
            },
        )
        .expect("en");
        let mut s1 = [0u64; 7];
        let mut sn = [0u64; 7];
        for k in 0..7 {
            let t0 = Instant::now();
            let _ = run_live_elf_exec("b1", &e1.elf_bytes);
            s1[k] = t0.elapsed().as_nanos() as u64;
            let t1 = Instant::now();
            let _ = run_live_elf_exec("bn", &en.elf_bytes);
            sn[k] = t1.elapsed().as_nanos() as u64;
        }
        s1.sort_unstable();
        sn.sort_unstable();
        (sn[3].saturating_sub(s1[3])) as f64 / (iters as f64)
    };

    for &d in &[32usize, 64, 128, 256, 512, 768, 1536] {
        let eu = time_ns(&low_l2, d);
        let dt = time_ns(&low_dot, d);
        assert!(eu > 0.0 && dt > 0.0);
        eprintln!(
            "ZEN2_P3 d={d:4}: euclid_f32={eu:6.2}ns dot_f32={dt:6.2}ns ratio={:.3}x",
            eu / dt
        );
    }

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let aux_len = std::fs::metadata(root.join("src/asm/isle/monoid_avx2/ops/twobuf_reduce_aux.rs"))
        .expect("stat twobuf_reduce_aux.rs")
        .len();
    assert!(aux_len < 40_000, "twobuf_reduce_aux.rs {aux_len} >= 40,000");

    let lean_dir = root.join("lean");
    for entry in std::fs::read_dir(&lean_dir).expect("read lean/") {
        let p = entry.expect("dir entry").path();
        assert_ne!(
            p.extension().and_then(|e| e.to_str()),
            Some("olean"),
            "unexpected .olean artifact left in lean/: {}",
            p.display()
        );
    }
    let spec_src = std::fs::read_to_string(lean_dir.join("ZeroQdrantFpSpec.lean"))
        .expect("read ZeroQdrantFpSpec.lean");
    assert!(spec_src.len() < 39_500, "ZeroQdrantFpSpec.lean >= 39,500 B");
    assert!(
        spec_src.is_ascii(),
        "ZeroQdrantFpSpec.lean must be pure 7-bit ASCII"
    );
    for sym in [
        "def treeFmaDepth8",
        "theorem treeFmaDepth8_1536",
        "theorem treeFmaDepth8_lt_treeFmaDepth32",
        "theorem knockout_treeFmaDepth8_d32",
    ] {
        assert!(spec_src.contains(sym), "missing Lean theorem/def `{sym}`");
    }
}
