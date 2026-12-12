#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/objdump.rs"]
mod objdump;
#[path = "common/rng.rs"]
mod rng;

use std::cell::RefCell;
use std::time::Instant;

use exec::run_live_elf_exec;
use objdump::objdump_elf;
use rng::splitmix64;
use zero::asm::{ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function};
use zero::ir::BufAccess::ReadOnly;
use zero::ir::CmpKind::{Lt, Ult};
use zero::ir::ElemTy::{Bool, I64, MemToken, Ptr, U8, U64};
use zero::ir::{
    ArchProfile, BufDecl, ElemTy, EquivWitness, Function, MachineOp, NodeId, Op, RegionId,
    RegionKind, ValueDomain,
};
use zero::tv::smt2::{bvadd, bvand, bveq, extract, smt_not, zero_extend};
use zero::tv::{SmtBuilder, TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 30_000;
const POPCNT_LUT_HI: u64 = 0x0403_0302_0302_0201;
const MUTATED_LUT_HI: u64 = 0x0303_0302_0302_0201;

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
        f.validate().expect("built IR must validate");
        f
    }

    fn ci(&self, r: RegionId, ty: ElemTy, v: i64) -> NodeId {
        self.0.borrow_mut().push_node(r, ty, Op::ConstInt(v))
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
        {
            let mut f = self.0.borrow_mut();
            f.set_results(br_run, run_results);
        }
        let gam = self.pn(
            p,
            tys[0],
            Op::Gamma {
                pred,
                inputs,
                branches: vec![br_skip, br_run],
                output_tys: tys.to_vec(),
            },
        );
        {
            let mut f = self.0.borrow_mut();
            for (bi, br) in [br_skip, br_run].into_iter().enumerate() {
                if let Some(r) = f.regions.get_mut(br) {
                    r.kind = RegionKind::GammaBranch {
                        gamma_node: gam,
                        branch_idx: bi,
                    };
                }
            }
        }
        (0..tys.len())
            .map(|i| {
                self.pn(
                    p,
                    tys[i],
                    Op::Project {
                        owner: gam,
                        index: i,
                    },
                )
            })
            .collect()
    }
}

fn build_xor_popcnt_ir_len(
    name: &str,
    elem_ty: ElemTy,
    signed_cmp: bool,
    init_acc: i64,
    static_len: Option<usize>,
) -> Function {
    let (b, root) = IrB::new(name);
    let add_buf = |bname: &str| -> u8 {
        let mut f = b.0.borrow_mut();
        let id = f.bufs.len() as u8;
        f.add_buf(BufDecl {
            id,
            name: bname.to_owned(),
            access: ReadOnly,
            elem_ty,
            lanes: 0,
            static_len,
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: id as u16,
        });
        let _ = f.add_param(bname, Ptr, ValueDomain::top());
        f.params.last_mut().expect("buf param").buf = Some(id);
        id
    };
    let ba = add_buf("a");
    let bb = add_buf("b");
    let lim_ty = if signed_cmp { I64 } else { U64 };
    let n_opt = signed_cmp.then(|| b.param("n", I64));
    let mem = b.param("mem", MemToken);
    let slice_min = b.min_slice_len(root, ba, bb);
    let slice_lim = if signed_cmp {
        b.pn(
            root,
            I64,
            Op::Cast {
                val: slice_min,
                to: I64,
                signed: false,
            },
        )
    } else {
        slice_min
    };
    let c0_iv = b.ci(root, lim_ty, 0);
    let c0_acc = b.ci(root, U64, init_acc);
    let pred = if let Some(n) = n_opt {
        let c_n = b.pn(root, Bool, Op::Cmp(Lt, c0_iv, n));
        let c_s = b.pn(root, Bool, Op::Cmp(Lt, c0_iv, slice_lim));
        b.pn(root, Bool, Op::BitAnd(c_n, c_s))
    } else {
        b.pn(root, Bool, Op::Cmp(Ult, c0_iv, slice_lim))
    };
    let tys = [lim_ty, U64, MemToken];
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
    let xr = b.pn(tb, elem_ty, Op::BitXor(la, lb));
    let xr_u64 = if elem_ty == U64 {
        xr
    } else {
        b.pn(
            tb,
            U64,
            Op::Cast {
                val: xr,
                to: U64,
                signed: false,
            },
        )
    };
    let pc = b.pn(tb, U64, Op::Popcnt(xr_u64));
    let next_acc = b.pn(tb, U64, Op::Add(acc, pc));
    let c1 = b.ci(tb, lim_ty, 1);
    let next_i = b.pn(tb, lim_ty, Op::Add(i, c1));
    let cond = if let Some(n) = n_opt {
        let c_n = b.pn(tb, Bool, Op::Cmp(Lt, next_i, n));
        let c_s = b.pn(tb, Bool, Op::Cmp(Lt, next_i, slice_lim));
        b.pn(tb, Bool, Op::BitAnd(c_n, c_s))
    } else {
        b.pn(tb, Bool, Op::Cmp(Ult, next_i, slice_lim))
    };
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

fn ref_xor_popcnt_u8(a: &[u8], b: &[u8]) -> u64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| u64::from((x ^ y).count_ones()))
        .sum()
}

fn ref_xor_popcnt_u64(a: &[u8], b: &[u8]) -> u64 {
    a.chunks_exact(8)
        .zip(b.chunks_exact(8))
        .map(|(ca, cb)| {
            let va = u64::from_le_bytes(ca.try_into().unwrap());
            let vb = u64::from_le_bytes(cb.try_into().unwrap());
            u64::from((va ^ vb).count_ones())
        })
        .sum()
}

fn patch_lut_hi_1byte(code: &[u8], pick_last: bool) -> Vec<u8> {
    let needle = POPCNT_LUT_HI.to_le_bytes();
    let repl = MUTATED_LUT_HI.to_le_bytes();
    let mut out = code.to_vec();
    let pos = if pick_last {
        out.windows(8)
            .rposition(|w| w == needle)
            .expect("POPCNT_LUT_HI in code/const pool")
    } else {
        out.windows(8)
            .position(|w| w == needle)
            .expect("POPCNT_LUT_HI in code/const pool")
    };
    out[pos + 7] = repl[7];
    assert_ne!(out[pos + 7], needle[7]);
    out
}

fn is_popcnt(s: &[u8]) -> bool {
    s.first() == Some(&0xF3) && s.windows(2).any(|w| w == [0x0F, 0xB8])
}

fn is_vpshufb(s: &[u8]) -> bool {
    (s.len() >= 5 && s[0] == 0xC4 && (s[1] & 0x1F) == 2 && s[3] == 0x00)
        || (s.len() >= 4 && s[0] == 0xC5 && s[2] == 0x00)
}

fn is_vpsadbw(s: &[u8]) -> bool {
    (s.len() >= 5 && s[0] == 0xC4 && (s[1] & 0x1F) == 1 && s[3] == 0xF6)
        || (s.len() >= 4 && s[0] == 0xC5 && (s[1] & 0x03) == 1 && s[2] == 0xF6)
}

fn is_vpaddb(s: &[u8]) -> bool {
    (s.len() >= 5 && s[0] == 0xC4 && (s[1] & 0x1F) == 1 && s[3] == 0xFC)
        || (s.len() >= 4 && s[0] == 0xC5 && (s[1] & 0x03) == 1 && s[2] == 0xFC)
}

fn is_vpaddq(s: &[u8]) -> bool {
    (s.len() >= 5 && s[0] == 0xC4 && (s[1] & 0x1F) == 1 && s[3] == 0xD4)
        || (s.len() >= 4 && s[0] == 0xC5 && (s[1] & 0x03) == 1 && s[2] == 0xD4)
}

fn patch_tail_add_to_sub_1byte(code: &[u8], witness: &EquivWitness) -> Vec<u8> {
    let mut out = code.to_vec();
    for blk in witness.blocks.iter().rev() {
        let mut off = blk.byte_offset;
        let mut saw_popcnt = false;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            let s = &out[off..off + len];
            if saw_popcnt && len >= 2 && (s[0] & 0xF0) == 0x40 && matches!(s[1], 0x01 | 0x03) {
                out[off + 1] = if s[1] == 0x01 { 0x29 } else { 0x2B };
                return out;
            }
            if is_popcnt(s) {
                saw_popcnt = true;
            }
            off += len;
        }
    }
    panic!("tail scalar add after popcnt not found in witness blocks");
}

#[test]
fn law1_vmovdqu_rip_pool_setup_and_zero_bad_objdump() {
    for (name, ty, slen) in [
        ("p1_u8_dyn", U8, None),
        ("p1_u64_dyn", U64, None),
        ("p1_u8_s16", U8, Some(16)),
        ("p1_u64_s16", U64, Some(16)),
    ] {
        let f = build_xor_popcnt_ir_len(name, ty, false, 0, slen);
        let low = select_function(&f, None, None, PROF).expect("select");
        let obj = compile_x86_64_object(&low).expect("obj");
        let dis = objdump_elf(name, &obj.elf_bytes, true);

        let bad_lines = dis.lines().filter(|l| l.contains("(bad)")).count();
        assert_eq!(bad_lines, 0, "{name}: objdump contains (bad):\n{dis}");

        let mut vmovdqu_rip = 0usize;
        let mut vpunpcklqdq = 0usize;
        let mut rsp_mem = 0usize;
        for line in dis.lines() {
            let lower = line.to_ascii_lowercase();
            let Some((_, insn)) = lower.rsplit_once('\t') else {
                continue;
            };
            let insn = insn.trim();
            if insn.starts_with("vmovdqu") && insn.contains("[rip") {
                vmovdqu_rip += 1;
            }
            if insn.starts_with("vpunpcklqdq") {
                vpunpcklqdq += 1;
            }
            if insn.contains("rsp") || insn.contains("[rbp") {
                rsp_mem += 1;
            }
        }
        assert!(
            vmovdqu_rip >= 1,
            "{name}: expected vmovdqu [rip+...], got 0 in:\n{dis}"
        );
        assert_eq!(vpunpcklqdq, 0, "{name}: unexpected vpunpcklqdq in:\n{dis}");
        assert_eq!(rsp_mem, 0, "{name}: unexpected stack traffic in:\n{dis}");

        let lut_mask_ops = obj
            .witness
            .blocks
            .iter()
            .flat_map(|b| b.instrs.iter())
            .filter(|ins| matches!(ins.op, MachineOp::SimdConstMask { .. }))
            .count();
        assert!(
            lut_mask_ops >= 1,
            "{name}: expected MachineOp::SimdConstMask for RIP LUT load"
        );
    }
}

#[test]
fn law2_deferred_vpaddb_loop_1_vpsadbw_1_vpaddq_per_4chunk_iter_and_parity() {
    for (name, ty) in [("p1_def_u8", U8), ("p1_def_u64", U64)] {
        let f = build_xor_popcnt_ir_len(name, ty, false, 0, None);
        let low = select_function(&f, None, None, PROF).expect("select");
        let obj = compile_x86_64_object(&low).expect("obj");
        let code = &obj.code_bytes;

        let mut found_main = false;
        let mut found_v1 = false;
        let mut main_vpsadbw = 0usize;
        let mut main_vpaddq = 0usize;
        let mut v1_vpsadbw = 0usize;
        let mut v1_vpaddq = 0usize;

        for blk in &obj.witness.blocks {
            let mut off = blk.byte_offset;
            let mut vpshufb = 0usize;
            let mut vpaddb = 0usize;
            let mut vpsadbw = 0usize;
            let mut vpaddq = 0usize;
            for ins in &blk.instrs {
                let len = usize::from(ins.byte_len);
                let s = &code[off..off + len];
                if is_vpshufb(s) {
                    vpshufb += 1;
                }
                if is_vpaddb(s) {
                    vpaddb += 1;
                }
                if is_vpsadbw(s) {
                    vpsadbw += 1;
                }
                if is_vpaddq(s) {
                    vpaddq += 1;
                }
                off += len;
            }
            if vpshufb == 8 {
                found_main = true;
                main_vpsadbw = vpsadbw;
                main_vpaddq = vpaddq;
                assert_eq!(
                    vpaddb, 7,
                    "{name}: 4-chunk loop must have 4 nibble + 3 deferred vpaddb = 7"
                );
                assert_eq!(
                    vpsadbw, 1,
                    "{name}: 4-chunk loop must have exactly 1 vpsadbw"
                );
                assert_eq!(vpaddq, 1, "{name}: 4-chunk loop must have exactly 1 vpaddq");
            } else if vpshufb == 2 && vpsadbw == 1 && vpaddq == 1 && vpaddb == 1 && !found_v1 {
                found_v1 = true;
                v1_vpsadbw = vpsadbw;
                v1_vpaddq = vpaddq;
            }
        }
        let expected_v1 = ty == U8;
        assert!(
            found_main,
            "{name}: missing 4-chunk vec_main_blk (8 vpshufb)"
        );
        assert_eq!(
            found_v1, expected_v1,
            "{name}: unexpected 1-chunk v1_blk presence"
        );
        if expected_v1 {
            assert_ne!(
                main_vpsadbw,
                4 * v1_vpsadbw,
                "{name}: vpsadbw was not deferred"
            );
            assert_ne!(
                main_vpaddq,
                4 * v1_vpaddq,
                "{name}: vpaddq was not deferred"
            );
        }

        let dis = objdump_elf(name, &obj.elf_bytes, true);
        let obj_vpsadbw = dis
            .lines()
            .filter(|l| l.to_ascii_lowercase().contains("\tvpsadbw"))
            .count();
        let (exp_sad, un_def_sad) = if ty == U8 { (3, 6) } else { (1, 4) };
        assert_eq!(
            obj_vpsadbw, exp_sad,
            "{name}: expected {exp_sad} vpsadbw in objdump, got {obj_vpsadbw}:\n{dis}"
        );
        assert_ne!(
            obj_vpsadbw, un_def_sad,
            "{name}: counterfactual {un_def_sad} vpsadbw failed"
        );

        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for d in [
            0usize, 1, 4, 15, 16, 31, 32, 64, 128, 129, 255, 256, 512, 1536,
        ] {
            let nbytes = if ty == U64 { d * 8 } else { d };
            let mut a = vec![0u8; nbytes];
            let mut b = vec![0u8; nbytes];
            for x in &mut a {
                *x = splitmix64(&mut seed) as u8;
            }
            for x in &mut b {
                *x = splitmix64(&mut seed) as u8;
            }
            let expected = if ty == U64 {
                ref_xor_popcnt_u64(&a, &b)
            } else {
                ref_xor_popcnt_u8(&a, &b)
            };
            let spec = ExecSpec {
                buf_inputs: vec![a, b],
                ..ExecSpec::default()
            };
            let ex = compile_x86_64_exec(&low, &spec).expect("exec");
            let out = run_live_elf_exec("parity", &ex.elf_bytes);
            let got = u64::from_le_bytes(out[..8].try_into().unwrap());
            assert_eq!(got, expected, "{name} d={d} mismatch");
        }
    }
}

#[test]
fn law3_all_5_targets_z3_tv_and_1byte_mutant_kills() {
    for (name, ty, slen, pick_last_lut) in [
        ("p1_u8_static16", U8, Some(16), true),
        ("p1_u8_static32", U8, Some(32), false),
        ("p1_u64_static16", U64, Some(16), false),
        ("p1_xor_popcnt_u64_tv", U64, None, false),
        ("p1_xor_popcnt_u8_tv", U8, None, true),
    ] {
        let t0 = Instant::now();
        let f = build_xor_popcnt_ir_len(name, ty, false, 0, slen);
        let low = select_function(&f, None, None, PROF).expect("select");
        let obj = compile_x86_64_object(&low).expect("obj");
        let rep =
            verify_emitted_kernel_bytes(&f, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
                .expect("tv");
        let ms = t0.elapsed().as_millis();
        eprintln!(
            "P1_Z3_TV {name}: {:?} wall={ms}ms z3_ms={} insns={} unrolls={}",
            rep.verdict, rep.z3_ms, rep.decoded_insns, rep.loop_unrolls
        );
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{name} failed: {rep:?}"
        );
        assert!(
            rep.z3_ms < 5_000,
            "{name} z3_ms exceeded 5s budget: {}",
            rep.z3_ms
        );

        let mut_code = if slen.is_none() {
            patch_tail_add_to_sub_1byte(&obj.code_bytes, &obj.witness)
        } else {
            patch_lut_hi_1byte(&obj.code_bytes, pick_last_lut)
        };
        let rep_mut = verify_emitted_kernel_bytes(&f, &obj.witness, &mut_code, None, Z3_TIMEOUT_MS)
            .expect("mut tv");
        assert!(
            matches!(rep_mut.verdict, TvVerdict::Counterexample(_)),
            "{name} mutant must return Counterexample, got {:?}",
            rep_mut.verdict
        );
    }
}

#[test]
fn law4_negative_soundness_counterfactual_ub_256_refuses_distribution() {
    let mut b = SmtBuilder::new();
    let x = b.declare_bv("x", 64);
    let mut terms_ub8 = Vec::new();
    for i in 0..32u16 {
        let byte_i = b.define_bv("bi", 8, &extract((i % 8) * 8 + 7, (i % 8) * 8, &x));
        let masked = b.define_bv("m8", 8, &bvand(&byte_i, "#x08"));
        terms_ub8.push(masked);
    }
    let term_ub7 = b.define_bv("m7", 8, &zero_extend(5, &extract(2, 0, &x)));

    let mut acc31 = terms_ub8[0].clone();
    for t in &terms_ub8[1..31] {
        acc31 = b.define_bv("s31", 8, &bvadd(&acc31, t));
    }

    // Positive control: 248 + 7 = 255 <= 255 MUST distribute and prove Z3 equivalence.
    let q_255 = zero_extend(56, &bvadd(&acc31, &term_ub7));
    let norm_255 = b.normalize_term(&q_255, Some(64));
    let undist_255 = format!("((_ zero_extend 56) (bvadd {acc31} {term_ub7}))");
    assert_ne!(
        norm_255, undist_255,
        "ub=255 (<= 255) must distribute zero_extend across bvadd"
    );
    let mut b_pos = b.clone();
    let rhs_255 = bvadd(&zero_extend(56, &acc31), &zero_extend(56, &term_ub7));
    b_pos.assert(&smt_not(&bveq(&norm_255, &rhs_255)));
    assert_eq!(
        b_pos.check_sat_with_timeout(5_000).expect("pos z3"),
        TvVerdict::ProvenEquivalent
    );

    // Negative soundness counterfactual: 248 + 8 = 256 >= 256 MUST REFUSE distribution!
    let q_256 = zero_extend(56, &bvadd(&acc31, &terms_ub8[31]));
    let norm_256 = b.normalize_term(&q_256, Some(64));
    let naive_dist_256 = b.normalize_term(
        &bvadd(&zero_extend(56, &acc31), &zero_extend(56, &terms_ub8[31])),
        Some(64),
    );
    assert!(
        norm_256.starts_with("((_ zero_extend 56) (bvadd "),
        "ub=256 MUST keep zero_extend outside overflowing 8-bit bvadd, got {norm_256}"
    );
    assert_ne!(
        norm_256, naive_dist_256,
        "ub=256 MUST refuse unsound zero_extend distribution"
    );

    let mut b_neg = b;
    b_neg.assert(&smt_not(&bveq(&norm_256, &naive_dist_256)));
    let neg_verdict = b_neg.check_sat_with_timeout(5_000).expect("neg z3");
    assert!(
        matches!(neg_verdict, TvVerdict::Counterexample(_)),
        "Z3 must find overflow counterexample when ub=256 is distributed, got {neg_verdict:?}"
    );
}
