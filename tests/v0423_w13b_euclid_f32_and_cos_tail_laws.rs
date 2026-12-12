#![forbid(unsafe_code)]

//! Wave v0.4.23 Lane 13B (`W13B`) f32 Batched Scheduling, C5-VEX Scratch Ordering,
//! and Cosine3 `v_tmp < ymm8` Laws:
//! - Law 1: `v_scratch` allocated before `v_acc0..7` (`ymm1..4 < ymm8`), `0xC5` 2-byte VEX
//!   on all `vmovups` (`c5 fc 10 ...`), `R=X=B=1` on all `vsubps` (`c4 e1`), batched
//!   `4 Load -> 4 FSub -> 4 Fma` (`F32L2Sq`) and `4 Load -> 2 Fma` per 2-chunk pair
//!   (`F32FmaDot`) in `vec8_main_blk` (`28` insns, `<= 165` B, `0` disp32, `0` spills),
//!   plus `check_lowering` + 1-byte mutant kill.
//! - Law 2: `Cosine3U8I32` (`OutBuf` and `PackedRet`) places `v_tmp` `< ymm8` (`ymm3..5`),
//!   emitting `0xC5` 2-byte VEX on `vpaddd` into `v_dot0..v_n1_1` while preserving strict
//!   `(v_dot1, v_n1_1, v_n2_1)` sink after `Ult 32`, `0` spills, and Z3 QF_BV
//!   `ProvenEquivalent` + 1-byte mutant kill.
//! - Law 3: Live `ET_EXEC` parity across `d = 0..=1536`, Qdrant-range `ULP <= 1.7438` vs `f64`,
//!   exact `u8`/`i32` cosine parity, and counterfactual `assert_ne!`.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::cell::RefCell;
use std::process::Command;
use std::sync::Mutex;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::isle::monoid_avx2::try_lower_twobuf_reduce_spec;
use zero::asm::isle::{LoweredFunction, LoweredOp, packed_base_reg_map};
use zero::asm::{
    CompiledX86, ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function,
};
use zero::ir::BufAccess::{MutNoAlias, ReadOnly};
use zero::ir::CmpKind::Ult;
use zero::ir::ElemTy::{Bool, F32, I32, MemToken, Ptr, U8, U32, U64};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, ElemTy, Function, MachineOperand, NodeId, Op, RegionId,
    RegionKind, RvsdgModule, ValueDomain,
};
use zero::monoid::{
    TwoBufReduceOp, classify_twobuf_reduce_with_fp_flag, validate_twobuf_reduce_spec,
};
use zero::tcb::check_lowering;
use zero::tv::x86_decode::decode_x86_stream;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 30_000;
const DIMS: [usize; 18] = [
    0, 1, 7, 8, 9, 15, 16, 24, 31, 32, 33, 64, 128, 255, 256, 384, 768, 1536,
];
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

fn build_f32_reduce_ir(name: &str, is_l2: bool, neg_out: bool) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, F32);
    let bb = b.buf("b", ReadOnly, F32);
    let mem = b.param("mem", MemToken);
    let lim = b.min_slice_len(root, ba, bb);
    let c0_u64 = b.ci(root, U64, 0);
    let c0_f32 = b.cf32(root, 0);
    let pred = b.pn(root, Bool, Op::Cmp(Ult, c0_u64, lim));
    let tys = [U64, F32, MemToken];
    let (br_skip, br_run, run_args) = b.guarded_gamma_begin(root, &tys);
    let (tb, args) = b.theta(br_run, &tys);
    let (i, acc, tmem) = (args[0], args[1], args[2]);
    let va = b.pn(
        tb,
        F32,
        Op::Load {
            buf: ba,
            idx: i,
            mem: tmem,
        },
    );
    let vb = b.pn(
        tb,
        F32,
        Op::Load {
            buf: bb,
            idx: i,
            mem: tmem,
        },
    );
    let prod = if is_l2 {
        let diff = b.pn(tb, F32, Op::Sub(va, vb));
        b.pn(tb, F32, Op::Mul(diff, diff))
    } else {
        b.pn(tb, F32, Op::Mul(va, vb))
    };
    let next_acc = b.pn(tb, F32, Op::Add(acc, prod));
    let c1 = b.ci(tb, U64, 1);
    let nxt = b.pn(tb, U64, Op::Add(i, c1));
    let cont = b.pn(tb, Bool, Op::Cmp(Ult, nxt, lim));
    b.res(tb, vec![cont, nxt, next_acc, tmem]);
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
    let res_val = if neg_out {
        b.pn(root, F32, Op::Neg(proj[1]))
    } else {
        proj[1]
    };
    b.res(root, vec![res_val]);
    b.finish(vec![F32])
}

fn build_cosine3_u8_ir(name: &str, packed_ret: bool) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, U8);
    let bb = b.buf("b", ReadOnly, U8);
    let out_buf = (!packed_ret).then(|| b.buf("out", MutNoAlias, I32));
    let mem = b.param("mem", MemToken);
    let lim = b.min_slice_len(root, ba, bb);
    let c0_u64 = b.ci(root, U64, 0);
    let c0_i32 = b.ci(root, I32, 0);
    let pred = b.pn(root, Bool, Op::Cmp(Ult, c0_u64, lim));
    let tys = [U64, I32, I32, I32, MemToken];
    let (br_skip, br_run, run_args) = b.guarded_gamma_begin(root, &tys);
    let (tb, args) = b.theta(br_run, &tys);
    let (i, dot, n1, n2, tmem) = (args[0], args[1], args[2], args[3], args[4]);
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
    let ia = b.pn(
        tb,
        I32,
        Op::Cast {
            val: la,
            to: I32,
            signed: false,
        },
    );
    let ib = b.pn(
        tb,
        I32,
        Op::Cast {
            val: lb,
            to: I32,
            signed: false,
        },
    );
    let prod = b.pn(tb, I32, Op::Mul(ia, ib));
    let sq_a = b.pn(tb, I32, Op::Mul(ia, ia));
    let sq_b = b.pn(tb, I32, Op::Mul(ib, ib));
    let ndot = b.pn(tb, I32, Op::Add(dot, prod));
    let nn1 = b.pn(tb, I32, Op::Add(n1, sq_a));
    let nn2 = b.pn(tb, I32, Op::Add(n2, sq_b));
    let c1 = b.ci(tb, U64, 1);
    let nxt = b.pn(tb, U64, Op::Add(i, c1));
    let cont = b.pn(tb, Bool, Op::Cmp(Ult, nxt, lim));
    b.res(tb, vec![cont, nxt, ndot, nn1, nn2, tmem]);
    let tproj = b.theta_node(br_run, tb, run_args, &tys);
    let proj = b.guarded_gamma_end(
        root,
        pred,
        vec![c0_u64, c0_i32, c0_i32, c0_i32, mem],
        br_skip,
        br_run,
        tproj,
        &tys,
    );
    let (pdot, pn1, pn2, pmem) = (proj[1], proj[2], proj[3], proj[4]);
    if let Some(ob) = out_buf {
        let k0 = b.ci(root, U64, 0);
        let k1 = b.ci(root, U64, 1);
        let k2 = b.ci(root, U64, 2);
        let m1 = b.pn(
            root,
            MemToken,
            Op::Store {
                buf: ob,
                idx: k0,
                val: pdot,
                mem: pmem,
            },
        );
        let m2 = b.pn(
            root,
            MemToken,
            Op::Store {
                buf: ob,
                idx: k1,
                val: pn1,
                mem: m1,
            },
        );
        let _m3 = b.pn(
            root,
            MemToken,
            Op::Store {
                buf: ob,
                idx: k2,
                val: pn2,
                mem: m2,
            },
        );
        b.res(root, vec![]);
        b.finish(vec![])
    } else {
        let d32 = b.pn(
            root,
            U32,
            Op::Cast {
                val: pdot,
                to: U32,
                signed: false,
            },
        );
        let d64 = b.pn(
            root,
            U64,
            Op::Cast {
                val: d32,
                to: U64,
                signed: false,
            },
        );
        let n1_32 = b.pn(
            root,
            U32,
            Op::Cast {
                val: pn1,
                to: U32,
                signed: false,
            },
        );
        let n1_64 = b.pn(
            root,
            U64,
            Op::Cast {
                val: n1_32,
                to: U64,
                signed: false,
            },
        );
        let sh32 = b.ci(root, U64, 32);
        let hi = b.pn(root, U64, Op::Shl(n1_64, sh32));
        let packed = b.pn(root, U64, Op::BitOr(d64, hi));
        b.res(root, vec![packed, pn2]);
        b.finish(vec![U64, I32])
    }
}

fn lower_f32(tag: &str, is_l2: bool, neg_out: bool) -> (Function, LoweredFunction) {
    let f = build_f32_reduce_ir(tag, is_l2, neg_out);
    let spec = classify_twobuf_reduce_with_fp_flag(&f, None, true)
        .unwrap_or_else(|| panic!("{tag}: classify_twobuf_reduce_with_fp_flag None"));
    assert!(validate_twobuf_reduce_spec(&spec), "{tag}: invalid spec");
    assert_eq!(
        spec.op,
        if is_l2 {
            TwoBufReduceOp::F32L2Sq
        } else {
            TwoBufReduceOp::F32FmaDot
        }
    );
    let map = packed_base_reg_map(&f, PROF).expect("packed_base_reg_map");
    let low = try_lower_twobuf_reduce_spec(&f, &map, PROF, &spec)
        .unwrap_or_else(|| panic!("{tag}: try_lower_twobuf_reduce_spec None"));
    (f, low)
}

fn objdump_bytes(tag: &str, bytes: &[u8], raw_bin: bool, code_len: usize) -> String {
    let ext = if raw_bin { "bin" } else { "o" };
    let path = std::env::temp_dir().join(format!("zero_w13b_{tag}_{}.{ext}", std::process::id()));
    std::fs::write(&path, bytes).expect("write temp obj");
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
    assert!(out.status.success(), "{tag}: objdump failed");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(!text.contains("(bad)"), "{tag}: objdump (bad):\n{text}");
    text
}

fn check_no_spills(tag: &str, low: &LoweredFunction, obj: &CompiledX86) {
    assert_eq!(low.reg_map.frame_bytes, 0, "{tag}: frame_bytes != 0");
    assert_eq!(low.reg_map.spills, 0, "{tag}: spills != 0");
    let dis = objdump_bytes(tag, &obj.elf_bytes, false, obj.code_bytes.len());
    for line in dis.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some((_, insn)) = lower.rsplit_once('\t') {
            assert!(!insn.contains("rsp"), "{tag}: rsp_mem in `{insn}`");
            assert!(!insn.contains("[rbp"), "{tag}: rbp_mem in `{insn}`");
        }
    }
}

fn extract_insns_with_bytes(dis: &str) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    for line in dis.lines() {
        let trimmed = line.trim();
        let Some((addr_hex, rest)) = trimmed.split_once(':') else {
            continue;
        };
        if usize::from_str_radix(addr_hex.trim(), 16).is_err() {
            continue;
        }
        let Some((hex, insn)) = rest.trim_start_matches('\t').rsplit_once('\t') else {
            continue;
        };
        let bytes: Vec<u8> = hex
            .split_whitespace()
            .filter_map(|h| u8::from_str_radix(h, 16).ok())
            .collect();
        out.push((insn.trim().to_ascii_lowercase(), bytes));
    }
    out
}

fn check_scratch_ymm_lt_8(tag: &str, insn: &str) {
    assert!(
        insn.contains("ymm1,")
            || insn.contains("ymm2,")
            || insn.contains("ymm3,")
            || insn.contains("ymm4,"),
        "{tag}: scratch reg must be in ymm1..ymm4 (< ymm8): `{insn}`"
    );
    for hi in 8..16 {
        assert!(
            !insn.contains(&format!("ymm{hi},")),
            "{tag}: forbidden high scratch ymm{hi} in `{insn}`"
        );
    }
}

fn pack_f32s(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn read_f32_le(bytes: &[u8]) -> f32 {
    f32::from_le_bytes(bytes[..4].try_into().expect("4-byte f32"))
}

fn read_i64_le(bytes: &[u8]) -> i64 {
    i64::from_le_bytes(bytes[..8].try_into().expect("8-byte i64"))
}

fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().expect("8-byte u64"))
}

fn run_elf_exec(tag: &str, low: &LoweredFunction, spec: &ExecSpec) -> Vec<u8> {
    let exe = compile_x86_64_exec(low, spec).unwrap_or_else(|e| panic!("{tag}: exec: {e:?}"));
    run_live_elf_exec(tag, &exe.elf_bytes)
}

fn f32_ulp_vs_f64(got: f32, exact: f64) -> f64 {
    if got as f64 == exact {
        return 0.0;
    }
    let ax = exact.abs();
    let unit = if ax == 0.0 {
        f64::from_bits(0x36A0_0000_0000_0000)
    } else {
        let (_, exp) = {
            let bits = ax.to_bits();
            let e = ((bits >> 52) & 0x7FF) as i32 - 1022;
            (ax, e)
        };
        (2.0f64).powi((exp - 1 - 23).max(-149))
    };
    (f64::from(got) - exact).abs() / unit
}

#[test]
fn law1_f32_c5_vex_scratch_batched_schedule_and_zero_spills() {
    for (tag, is_l2, neg_out, expected_bytes) in [
        ("euclid_f32", true, true, 149usize),
        ("dot_f32", false, false, 149usize),
    ] {
        let (f, low) = lower_f32(tag, is_l2, neg_out);
        let obj = compile_x86_64_object(&low).expect("compile_x86_64_object");
        check_lowering(&RvsdgModule::single(f.clone()), &obj.witness)
            .unwrap_or_else(|e| panic!("{tag}: check_lowering: {e:?}"));
        check_no_spills(tag, &low, &obj);

        let vec8_main_blk = low
            .blocks
            .iter()
            .find(|b| {
                b.instrs
                    .iter()
                    .filter(|i| matches!(i.op, LoweredOp::Fma { .. }))
                    .count()
                    == 8
            })
            .expect("vec8_main_blk");
        let bw = obj
            .witness
            .blocks
            .iter()
            .find(|b| b.block_id == vec8_main_blk.id)
            .expect("witness vec8_main_blk");
        let loop_bytes = &obj.code_bytes[bw.byte_offset..bw.byte_offset + bw.byte_len];
        let decoded = decode_x86_stream(loop_bytes).expect("decode vec8_main_blk");
        assert_eq!(decoded.len(), 28, "{tag}: expected 28 insns");
        assert_eq!(
            bw.byte_len, expected_bytes,
            "{tag}: expected vec8_main_blk byte_len {expected_bytes}, got {}",
            bw.byte_len
        );

        let loop_dis = objdump_bytes(&format!("{tag}_v8"), loop_bytes, true, 0);
        let insns = extract_insns_with_bytes(&loop_dis);
        assert_eq!(insns.len(), 28, "{tag}: expected 28 decoded lines");

        for (idx, (insn, bytes)) in insns.iter().enumerate() {
            if insn.starts_with("vmovups") {
                check_scratch_ymm_lt_8(tag, insn);
                assert_eq!(
                    bytes[0], 0xC5,
                    "{tag}: insn {idx} `{insn}` must use 2-byte 0xC5 VEX, got {:02x?}",
                    bytes
                );
            }
            if insn.starts_with("vsubps") {
                check_scratch_ymm_lt_8(tag, insn);
                assert!(
                    bytes.len() >= 2 && bytes[0] == 0xC5,
                    "{tag}: insn {idx} `{insn}` must use 2-byte 0xC5 VEX, got {:02x?}",
                    bytes
                );
            }
        }

        // Verify batched instruction schedule in both 4-chunk halves.
        let mnem = |i: usize| -> &str { insns[i].0.split_whitespace().next().unwrap_or("") };
        if is_l2 {
            for half_start in [0usize, 13usize] {
                for j in 0..4 {
                    assert_eq!(mnem(half_start + j), "vmovups", "{tag} load {j}");
                    assert_eq!(mnem(half_start + 4 + j), "vsubps", "{tag} fsub {j}");
                    assert_eq!(mnem(half_start + 8 + j), "vfmadd231ps", "{tag} fma {j}");
                }
                assert_eq!(mnem(half_start + 12), "add", "{tag} half step");
            }
        } else {
            for half_start in [0usize, 13usize] {
                for pair in 0..2 {
                    let p = half_start + pair * 6;
                    for j in 0..4 {
                        assert_eq!(mnem(p + j), "vmovups", "{tag} pair load {j}");
                    }
                    assert_eq!(mnem(p + 4), "vfmadd231ps", "{tag} pair fma 0");
                    assert_eq!(mnem(p + 5), "vfmadd231ps", "{tag} pair fma 1");
                }
                assert_eq!(mnem(half_start + 12), "add", "{tag} half step");
            }
        }
        assert_eq!(mnem(26), "cmp", "{tag} loop cmp");
        assert_eq!(mnem(27), "jbe", "{tag} loop jbe");

        // Also check vec_main_blk (4-chunk loop) uses C5 2-byte VEX for scratch loads.
        let vec_main_blk = low
            .blocks
            .iter()
            .find(|b| {
                b.instrs
                    .iter()
                    .filter(|i| matches!(i.op, LoweredOp::Fma { .. }))
                    .count()
                    == 4
            })
            .expect("vec_main_blk");
        let bw4 = obj
            .witness
            .blocks
            .iter()
            .find(|b| b.block_id == vec_main_blk.id)
            .expect("witness vec_main_blk");
        let loop4_bytes = &obj.code_bytes[bw4.byte_offset..bw4.byte_offset + bw4.byte_len];
        let loop4_dis = objdump_bytes(&format!("{tag}_v4"), loop4_bytes, true, 0);
        for (insn, bytes) in extract_insns_with_bytes(&loop4_dis) {
            if insn.starts_with("vmovups") {
                check_scratch_ymm_lt_8(tag, &insn);
                assert_eq!(bytes[0], 0xC5, "{tag}: v4 `{insn}` must use 0xC5 VEX");
            }
            if insn.starts_with("vsubps") {
                check_scratch_ymm_lt_8(tag, &insn);
            }
        }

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
fn law2_cos3_c5_vex_v_tmp_below_ymm8_and_ult32_sink() {
    for (tag, packed_ret) in [("cos_buf", false), ("cos_pack", true)] {
        let f = build_cosine3_u8_ir(tag, packed_ret);
        let low = select_function(&f, None, None, PROF).expect("select cos3");
        let obj = compile_x86_64_object(&low).expect("compile cos3");
        check_no_spills(tag, &low, &obj);

        let vec_pre = low
            .blocks
            .iter()
            .find(|b| {
                b.instrs.iter().any(|i| {
                    matches!(
                        i.op,
                        LoweredOp::CmpBranch {
                            kind: Ult,
                            rhs: MachineOperand::Imm(32),
                            ..
                        }
                    )
                })
            })
            .expect("vec_pre_blk");
        let ult32_pos = vec_pre
            .instrs
            .iter()
            .position(|i| {
                matches!(
                    i.op,
                    LoweredOp::CmpBranch {
                        kind: Ult,
                        rhs: MachineOperand::Imm(32),
                        ..
                    }
                )
            })
            .expect("Ult 32 pos");
        let before_bcast = vec_pre.instrs[..ult32_pos]
            .iter()
            .filter(|i| matches!(i.op, LoweredOp::Broadcast { .. }))
            .count();
        let after_bcast = vec_pre.instrs[ult32_pos + 1..]
            .iter()
            .filter(|i| matches!(i.op, LoweredOp::Broadcast { .. }))
            .count();
        assert_eq!(before_bcast, 3, "{tag}: 3 accs before Ult 32");
        assert_eq!(after_bcast, 3, "{tag}: 3 accs sunk after Ult 32");

        let vec_main_blk = low
            .blocks
            .iter()
            .find(|b| {
                b.instrs
                    .iter()
                    .filter(|i| matches!(i.op, LoweredOp::Alu { .. }))
                    .count()
                    >= 12
            })
            .expect("cos3 32-byte vec_main_blk");
        let bw = obj
            .witness
            .blocks
            .iter()
            .find(|b| b.block_id == vec_main_blk.id)
            .expect("witness cos3 vec_main_blk");
        let loop_bytes = &obj.code_bytes[bw.byte_offset..bw.byte_offset + bw.byte_len];
        let loop_dis = objdump_bytes(&format!("{tag}_v32"), loop_bytes, true, 0);
        let insns = extract_insns_with_bytes(&loop_dis);

        let vpmaddwd_c5 = insns
            .iter()
            .filter(|(s, b)| s.starts_with("vpmaddwd") && b.first() == Some(&0xC5))
            .count();
        assert_eq!(
            vpmaddwd_c5, 6,
            "{tag}: all 6 vpmaddwd in vec_main_blk must use 0xC5 VEX"
        );
        // With v_tmp < ymm8 (ymm3..5), all 6 vpaddd (even v_n2_1 = ymm8 dst) use 0xC5 VEX!
        let vpaddd_c5 = insns
            .iter()
            .filter(|(s, b)| s.starts_with("vpaddd") && b.first() == Some(&0xC5))
            .count();
        assert_eq!(
            vpaddd_c5, 6,
            "{tag}: expected 6/6 vpaddd with 0xC5 VEX when v_tmp < ymm8:\n{loop_dis}"
        );
        for (insn, bytes) in &insns {
            if insn.starts_with("vpaddd") && (insn.contains("ymm0,") || insn.contains("ymm6,")) {
                assert_eq!(
                    bytes[0], 0xC5,
                    "{tag}: dot vpaddd `{insn}` must use 2-byte 0xC5 VEX"
                );
            }
        }

        let rep =
            verify_emitted_kernel_bytes(&f, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
                .unwrap_or_else(|e| panic!("{tag}: Z3 byte TV error: {e}"));
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag}: Z3 QF_BV emitted-byte TV must prove ProvenEquivalent"
        );

        let mut mut_bytes = obj.code_bytes.clone();
        mut_bytes[bw.byte_offset + 2] ^= 0x01;
        let mrep = verify_emitted_kernel_bytes(&f, &obj.witness, &mut_bytes, None, Z3_TIMEOUT_MS);
        assert!(
            matches!(mrep, Ok(ref r) if matches!(r.verdict, TvVerdict::Counterexample { .. }))
                || mrep.is_err(),
            "{tag}: 1-byte mutant in vec_main_blk must fail Z3 TV"
        );
    }
}

#[test]
fn law3_live_et_exec_parity_ulp_and_counterfactual() {
    let _guard = CORE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut seed = 0x13B0_0423_F32C_0513u64;

    let (_fl2, low_l2) = lower_f32("w13b_exec_l2", true, true);
    let (_fdot, low_dot) = lower_f32("w13b_exec_dot", false, false);
    let f_cos_buf = build_cosine3_u8_ir("w13b_exec_cos_buf", false);
    let low_cos_buf = select_function(&f_cos_buf, None, None, PROF).expect("cos_buf");
    let f_cos_pack = build_cosine3_u8_ir("w13b_exec_cos_pack", true);
    let low_cos_pack = select_function(&f_cos_pack, None, None, PROF).expect("cos_pack");

    let mut max_ulp = 0.0f64;
    for &d in &DIMS {
        let a: Vec<f32> = (0..d)
            .map(|_| ((splitmix64(&mut seed) % 10_000) as f32) * 1e-4)
            .collect();
        let mut b: Vec<f32> = (0..d)
            .map(|_| ((splitmix64(&mut seed) % 10_000) as f32) * 1e-4)
            .collect();

        for (tag, low, is_l2) in [("l2", &low_l2, true), ("dot", &low_dot, false)] {
            let got = read_f32_le(&run_elf_exec(
                &format!("w13b_{tag}_d{d}"),
                low,
                &ExecSpec {
                    buf_inputs: vec![pack_f32s(&a), pack_f32s(&b)],
                    ..ExecSpec::default()
                },
            ));
            let exact: f64 = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| {
                    let (xd, yd) = (f64::from(x), f64::from(y));
                    if is_l2 {
                        let diff = xd - yd;
                        -(diff * diff)
                    } else {
                        xd * yd
                    }
                })
                .sum();
            let ulp = f32_ulp_vs_f64(got, exact);
            assert!(
                ulp <= 1.7438,
                "{tag} d={d}: got={got} exact={exact} ulp={ulp} > 1.7438"
            );
            if ulp > max_ulp {
                max_ulp = ulp;
            }
            if d > 0 {
                let mut b_mut = b.clone();
                b_mut[d - 1] += 1.5;
                let got_mut = read_f32_le(&run_elf_exec(
                    &format!("w13b_{tag}_mut_d{d}"),
                    low,
                    &ExecSpec {
                        buf_inputs: vec![pack_f32s(&a), pack_f32s(&b_mut)],
                        ..ExecSpec::default()
                    },
                ));
                assert_ne!(
                    got.to_bits(),
                    got_mut.to_bits(),
                    "{tag} d={d} counterfactual"
                );
            }
        }
        let _ = &mut b;

        let ua: Vec<u8> = (0..d)
            .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
            .collect();
        let mut ub: Vec<u8> = (0..d)
            .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
            .collect();
        let exp_dot: i64 = ua
            .iter()
            .zip(&ub)
            .map(|(&x, &y)| i64::from(x) * i64::from(y))
            .sum();
        let exp_n1: i64 = ua.iter().map(|&x| i64::from(x) * i64::from(x)).sum();
        let exp_n2: i64 = ub.iter().map(|&y| i64::from(y) * i64::from(y)).sum();

        let out_buf = run_elf_exec(
            &format!("w13b_cos_buf_d{d}"),
            &low_cos_buf,
            &ExecSpec {
                buf_inputs: vec![ua.clone(), ub.clone(), vec![0u8; 12]],
                primary_out_buf: Some(2),
                ..ExecSpec::default()
            },
        );
        let g_dot = i64::from(i32::from_le_bytes(out_buf[0..4].try_into().unwrap()));
        let g_n1 = i64::from(i32::from_le_bytes(out_buf[4..8].try_into().unwrap()));
        let g_n2 = i64::from(i32::from_le_bytes(out_buf[8..12].try_into().unwrap()));
        assert_eq!(
            (g_dot, g_n1, g_n2),
            (exp_dot, exp_n1, exp_n2),
            "cos_buf d={d}"
        );

        let out_pack = run_elf_exec(
            &format!("w13b_cos_pack_d{d}"),
            &low_cos_pack,
            &ExecSpec {
                buf_inputs: vec![ua.clone(), ub.clone()],
                ..ExecSpec::default()
            },
        );
        let packed = read_u64_le(&out_pack[0..8]);
        let p_dot = i64::from((packed & 0xFFFF_FFFF) as u32 as i32);
        let p_n1 = i64::from(((packed >> 32) & 0xFFFF_FFFF) as u32 as i32);
        let p_n2 = read_i64_le(&out_pack[8..16]);
        assert_eq!(
            (p_dot, p_n1, p_n2),
            (exp_dot, exp_n1, exp_n2),
            "cos_pack d={d}"
        );

        if d > 0 {
            ub[d - 1] = ub[d - 1].wrapping_add(17);
            let mut_pack = run_elf_exec(
                &format!("w13b_cos_pack_mut_d{d}"),
                &low_cos_pack,
                &ExecSpec {
                    buf_inputs: vec![ua, ub],
                    ..ExecSpec::default()
                },
            );
            assert_ne!(out_pack, mut_pack, "cos_pack d={d} counterfactual");
        }
    }
    assert!(max_ulp <= 1.7438);
}
