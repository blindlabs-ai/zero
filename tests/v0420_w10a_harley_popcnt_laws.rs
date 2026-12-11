#![forbid(unsafe_code)]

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
    ArchProfile, BufDecl, ElemTy, Function, NodeId, Op, RegionId, RegionKind, ValueDomain,
};
use zero::tv::bisim::ops::mem_buf::BisimState;
use zero::tv::bisim::ops::step_smt::exec_step_bytes;
use zero::tv::smt2::{
    bv_u64, bv_u128, bvadd, bveq, concat, extract, smt_and, smt_ite, smt_not, zero_extend,
};
use zero::tv::{SmtBuilder, TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 30_000;
const POPCNT_LUT_LO: u64 = 0x0302_0201_0201_0100;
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

fn ref_xor_popcnt_u8(a: &[u8], b: &[u8], init_acc: u64) -> u64 {
    a.iter().zip(b.iter()).fold(init_acc, |acc, (&x, &y)| {
        acc + u64::from((x ^ y).count_ones())
    })
}

fn ref_xor_popcnt_u64(a: &[u8], b: &[u8], init_acc: u64) -> u64 {
    a.chunks_exact(8)
        .zip(b.chunks_exact(8))
        .fold(init_acc, |acc, (ca, cb)| {
            let va = u64::from_le_bytes(ca.try_into().unwrap());
            let vb = u64::from_le_bytes(cb.try_into().unwrap());
            acc + u64::from((va ^ vb).count_ones())
        })
}

fn swar_popcnt_u8(x: u8) -> u8 {
    let a = x - ((x >> 1) & 0x55);
    let b = (a & 0x33) + ((a >> 2) & 0x33);
    (b + (b >> 4)) & 0x0f
}

fn smt_sum4_nibble(ctrl_byte: &str) -> String {
    let b0 = zero_extend(7, &extract(0, 0, ctrl_byte));
    let b1 = zero_extend(7, &extract(1, 1, ctrl_byte));
    let b2 = zero_extend(7, &extract(2, 2, ctrl_byte));
    let b3 = zero_extend(7, &extract(3, 3, ctrl_byte));
    bvadd(&bvadd(&b0, &b1), &bvadd(&b2, &b3))
}

fn smt_lut16_u8(lut_lo: u64, lut_hi: u64, ctrl_byte: &str) -> String {
    let mut table = [0u8; 16];
    for (i, b) in lut_lo.to_le_bytes().into_iter().enumerate() {
        table[i] = b;
    }
    for (i, b) in lut_hi.to_le_bytes().into_iter().enumerate() {
        table[8 + i] = b;
    }
    let idx = extract(3, 0, ctrl_byte);
    let mut sel = bv_u64(u64::from(table[15]), 8);
    for (i, &val) in table[..15].iter().enumerate().rev() {
        sel = smt_ite(
            &bveq(&idx, &bv_u64(i as u64, 4)),
            &bv_u64(u64::from(val), 8),
            &sel,
        );
    }
    smt_ite(&bveq(&extract(7, 7, ctrl_byte), "#b1"), &bv_u64(0, 8), &sel)
}

fn smt_swar_popcnt_u8(x: &str) -> String {
    let x_hi = extract(7, 4, x);
    let x_lo = extract(3, 0, x);
    let lo_sum = smt_sum4_nibble(&zero_extend(4, &x_lo));
    let hi_sum = smt_sum4_nibble(&zero_extend(4, &x_hi));
    bvadd(&lo_sum, &hi_sum)
}

fn lut_vec256(b: &mut SmtBuilder, name: &str, lo: u64, hi: u64) -> String {
    let lane128 = (u128::from(hi) << 64) | u128::from(lo);
    b.define_bv(
        name,
        256,
        &concat(&bv_u128(lane128, 128), &bv_u128(lane128, 128)),
    )
}

fn patch_lut_hi_1byte(code: &[u8], pick_last: bool) -> Vec<u8> {
    let needle = POPCNT_LUT_HI.to_le_bytes();
    let repl = MUTATED_LUT_HI.to_le_bytes();
    let mut out = code.to_vec();
    let pos = if pick_last {
        out.windows(8)
            .rposition(|w| w == needle)
            .expect("POPCNT_LUT_HI immediate in code")
    } else {
        out.windows(8)
            .position(|w| w == needle)
            .expect("POPCNT_LUT_HI immediate in code")
    };
    out[pos + 7] = repl[7];
    assert_ne!(out[pos + 7], needle[7]);
    out
}

fn patch_tail_add_to_sub_1byte(code: &[u8], witness: &zero::ir::EquivWitness) -> Vec<u8> {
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

fn is_vex_ymm(s: &[u8]) -> bool {
    match *s.first().unwrap_or(&0) {
        0xC5 if s.len() >= 4 => (s[1] & 0x04) != 0,
        0xC4 if s.len() >= 5 => (s[2] & 0x04) != 0,
        _ => false,
    }
}

fn is_vzeroupper(s: &[u8]) -> bool {
    s == [0xC5, 0xF8, 0x77]
}

fn is_branch_insn(s: &[u8]) -> bool {
    matches!(s.first(), Some(0x70..=0x7F | 0xEB))
        || (s.len() >= 2 && s[0] == 0x0F && matches!(s[1], 0x80..=0x8F))
}

fn is_vpshufb(s: &[u8]) -> bool {
    (s.len() >= 5 && s[0] == 0xC4 && (s[1] & 0x1F) == 2 && s[3] == 0x00)
        || (s.len() >= 4 && s[0] == 0xC5 && s[2] == 0x00)
}

fn is_vpsadbw(s: &[u8]) -> bool {
    (s.len() >= 5 && s[0] == 0xC4 && (s[1] & 0x1F) == 1 && s[3] == 0xF6)
        || (s.len() >= 4 && s[0] == 0xC5 && (s[1] & 0x03) == 1 && s[2] == 0xF6)
}

fn is_popcnt(s: &[u8]) -> bool {
    s.first() == Some(&0xF3) && s.windows(2).any(|w| w == [0x0F, 0xB8])
}

#[test]
fn law1_exhaustive_256_sum4_swar_and_popcnt4_vs_16way_vpshufb() {
    let mut lut = [0u8; 16];
    for (i, b) in POPCNT_LUT_LO.to_le_bytes().into_iter().enumerate() {
        lut[i] = b;
    }
    for (i, b) in POPCNT_LUT_HI.to_le_bytes().into_iter().enumerate() {
        lut[8 + i] = b;
    }
    for ctrl in 0u8..=255 {
        let lo = ctrl & 0x0f;
        let hi = (ctrl >> 4) & 0x0f;
        let sum4_lo = (lo & 1) + ((lo >> 1) & 1) + ((lo >> 2) & 1) + ((lo >> 3) & 1);
        let sum4_hi = (hi & 1) + ((hi >> 1) & 1) + ((hi >> 2) & 1) + ((hi >> 3) & 1);
        assert_eq!(
            sum4_lo,
            swar_popcnt_u8(lo),
            "sum4_lo != SWAR at ctrl={ctrl}"
        );
        assert_eq!(
            sum4_lo,
            lo.count_ones() as u8,
            "sum4_lo != count_ones at ctrl={ctrl}"
        );
        assert_eq!(
            sum4_lo + sum4_hi,
            swar_popcnt_u8(ctrl),
            "byte sum4 != SWAR at ctrl={ctrl}"
        );
        assert_eq!(
            sum4_lo + sum4_hi,
            ctrl.count_ones() as u8,
            "byte sum4 != count_ones at ctrl={ctrl}"
        );
        let fast_popcnt4 = if (ctrl & 0x80) != 0 { 0 } else { sum4_lo };
        let gen_vpshufb = if (ctrl & 0x80) != 0 {
            0
        } else {
            lut[usize::from(lo)]
        };
        assert_eq!(
            fast_popcnt4, gen_vpshufb,
            "popcnt4 != 16-way vpshufb at ctrl={ctrl}"
        );
    }

    for (tag, is_ymm, step_bytes) in [
        ("xmm_l0", false, &[0xC4u8, 0xE2, 0x71, 0x00, 0xD0, 0xC3][..]),
        ("ymm_l1", true, &[0xC4u8, 0xE2, 0x75, 0x00, 0xD0, 0xC3][..]),
    ] {
        let mut b = SmtBuilder::new();
        let mut st = BisimState::new(&mut b, Vec::new(), 0, Vec::new());
        st.ymms[1] = lut_vec256(&mut b, "popcnt_lut", POPCNT_LUT_LO, POPCNT_LUT_HI);
        let ctrl_sym = st.ymms[0].clone();
        let n_insns = exec_step_bytes(&mut b, &mut st, step_bytes).expect("exec vpshufb");
        assert_eq!(n_insns, 2);

        let lanes = if is_ymm { 32u16 } else { 16u16 };
        let mut eqs = Vec::new();
        for lane in 0..lanes {
            let lo = lane * 8;
            let hi = lo + 7;
            let out_b = extract(hi, lo, &st.ymms[2]);
            let ctrl_b = extract(hi, lo, &ctrl_sym);
            let sum4_gated = smt_ite(
                &bveq(&extract(7, 7, &ctrl_b), "#b1"),
                &bv_u64(0, 8),
                &smt_sum4_nibble(&ctrl_b),
            );
            let gen16 = smt_lut16_u8(POPCNT_LUT_LO, POPCNT_LUT_HI, &ctrl_b);
            eqs.push(bveq(&out_b, &sum4_gated));
            eqs.push(bveq(&out_b, &gen16));
        }
        let lo_nib = extract(7, 0, &ctrl_sym);
        let lo_byte_z = zero_extend(4, &extract(3, 0, &lo_nib));
        let hi_byte_z = zero_extend(4, &extract(7, 4, &lo_nib));
        let sum_pair = bvadd(&smt_sum4_nibble(&lo_byte_z), &smt_sum4_nibble(&hi_byte_z));
        eqs.push(bveq(&sum_pair, &smt_swar_popcnt_u8(&lo_nib)));
        if !is_ymm {
            eqs.push(bveq(&extract(255, 128, &st.ymms[2]), &bv_u64(0, 128)));
        }
        b.assert(&smt_not(&smt_and(&eqs)));
        assert_eq!(
            b.check_sat().expect(tag),
            TvVerdict::ProvenEquivalent,
            "Law 1 Z3 QF_BV failed on {tag}"
        );
    }
}

#[test]
fn law2_mutated_lut_negative_knockout_disables_popcnt4_and_z3_sat() {
    let mut b = SmtBuilder::new();
    let mut st = BisimState::new(&mut b, Vec::new(), 0, Vec::new());
    st.ymms[1] = lut_vec256(&mut b, "mut_lut", POPCNT_LUT_LO, MUTATED_LUT_HI);
    let ctrl_sym = st.ymms[0].clone();
    let step256 = [0xC4u8, 0xE2, 0x75, 0x00, 0xD0, 0xC3];
    exec_step_bytes(&mut b, &mut st, &step256).expect("exec mutated vpshufb");

    let mut b_no_fastpath = b.clone();
    let out0 = extract(7, 0, &st.ymms[2]);
    let ctrl0 = extract(7, 0, &ctrl_sym);
    let sum4_gated = smt_ite(
        &bveq(&extract(7, 7, &ctrl0), "#b1"),
        &bv_u64(0, 8),
        &smt_sum4_nibble(&ctrl0),
    );
    b_no_fastpath.assert(&smt_not(&bveq(&out0, &sum4_gated)));
    assert!(
        matches!(
            b_no_fastpath.check_sat().expect("mutated lut vs sum4"),
            TvVerdict::Counterexample(_)
        ),
        "mutated LUT table[15]=3 must NOT trigger popcnt4 sum4 fast-path"
    );

    b.assert(&bveq(&ctrl0, &bv_u64(0x0F, 8)));
    b.assert(&smt_not(&bveq(&out0, &bv_u64(3, 8))));
    assert_eq!(
        b.check_sat().expect("mutated lut exact 3"),
        TvVerdict::ProvenEquivalent,
        "mutated LUT general 16-way lookup must evaluate table[15] == 3"
    );

    let f = build_xor_popcnt_ir_len("law2_mut_u8_static16", U8, false, 0, Some(16));
    let low = select_function(&f, None, None, PROF).expect("select");
    let obj = compile_x86_64_object(&low).expect("obj");
    let mut_code = patch_lut_hi_1byte(&obj.code_bytes, true);
    let rep = verify_emitted_kernel_bytes(&f, &obj.witness, &mut_code, None, Z3_TIMEOUT_MS)
        .expect("mut tv");
    assert!(
        matches!(rep.verdict, TvVerdict::Counterexample(_)),
        "Law 2 mutated-LUT kernel must return Counterexample (SAT), got {:?}",
        rep.verdict
    );
}

#[test]
fn law3_direct_z3_qfbv_equivalence_and_1byte_text_mutant_kills() {
    for (name, ty, slen, pick_last_lut) in [
        ("u8_static16", U8, Some(16), true),
        ("u8_static32", U8, Some(32), false),
        ("u64_static16", U64, Some(16), false),
        ("xor_popcnt_u64_tv", U64, None, false),
        ("xor_popcnt_u8_tv", U8, None, true),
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
            "LAW3_Z3_TV {name}: {:?} in {ms}ms (bytes={})",
            rep.verdict,
            obj.code_bytes.len()
        );
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{name} failed: {rep:?}"
        );
        assert!(ms < 30_000, "{name} exceeded 30s budget: {ms}ms");

        let mut_code = if slen.is_none() {
            patch_tail_add_to_sub_1byte(&obj.code_bytes, &obj.witness)
        } else {
            patch_lut_hi_1byte(&obj.code_bytes, pick_last_lut)
        };
        let t_mut = Instant::now();
        let rep_mut = verify_emitted_kernel_bytes(&f, &obj.witness, &mut_code, None, Z3_TIMEOUT_MS)
            .expect("mut tv");
        eprintln!(
            "LAW3_MUTANT {name}: {:?} in {}ms",
            rep_mut.verdict,
            t_mut.elapsed().as_millis()
        );
        assert!(
            matches!(rep_mut.verdict, TvVerdict::Counterexample(_)),
            "{name} 1-byte .text mutant must return Counterexample (SAT), got {:?}",
            rep_mut.verdict
        );
    }
}

#[test]
fn law4_splitmix64_et_exec_0ulp_parity_including_asymmetric_lengths_and_counterfactual() {
    let f_u8 = build_xor_popcnt_ir_len("xor_popcnt_u8_live", U8, false, 0, None);
    let low_u8 = select_function(&f_u8, None, None, PROF).expect("select u8");
    let f_u64 = build_xor_popcnt_ir_len("xor_popcnt_u64_live", U64, false, 0, None);
    let low_u64 = select_function(&f_u64, None, None, PROF).expect("select u64");

    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let max_u8 = 515usize;
    let a_u8: Vec<u8> = (0..max_u8)
        .map(|_| (splitmix64(&mut seed) & 0xff) as u8)
        .collect();
    let b_u8: Vec<u8> = (0..max_u8)
        .map(|_| (splitmix64(&mut seed) & 0xff) as u8)
        .collect();
    for d in 0..=max_u8 {
        let spec = ExecSpec {
            buf_inputs: vec![a_u8[..d].to_vec(), b_u8[..d].to_vec()],
            ..ExecSpec::default()
        };
        let ex = compile_x86_64_exec(&low_u8, &spec).expect("exec u8");
        let out = run_live_elf_exec("u8", &ex.elf_bytes);
        let got = u64::from_le_bytes(out[..8].try_into().unwrap());
        let exp = ref_xor_popcnt_u8(&a_u8[..d], &b_u8[..d], 0);
        assert_eq!(
            got, exp,
            "XorPopcntU8 mismatch at d={d}: got={got} exp={exp}"
        );
    }

    for (la, lb) in [
        (0usize, 17usize),
        (17, 0),
        (1, 33),
        (33, 1),
        (15, 16),
        (16, 15),
        (16, 129),
        (129, 16),
        (127, 256),
        (256, 127),
        (31, 500),
        (500, 31),
    ] {
        let spec = ExecSpec {
            buf_inputs: vec![a_u8[..la].to_vec(), b_u8[..lb].to_vec()],
            ..ExecSpec::default()
        };
        let ex = compile_x86_64_exec(&low_u8, &spec).expect("exec u8 asym");
        let out = run_live_elf_exec("u8_asym", &ex.elf_bytes);
        let got = u64::from_le_bytes(out[..8].try_into().unwrap());
        let exp = ref_xor_popcnt_u8(&a_u8[..la], &b_u8[..lb], 0);
        assert_eq!(got, exp, "XorPopcntU8 asym mismatch at ({la}, {lb})");
    }

    let max_u64 = 260usize;
    let a_u64: Vec<u8> = (0..max_u64 * 8)
        .map(|_| (splitmix64(&mut seed) & 0xff) as u8)
        .collect();
    let b_u64: Vec<u8> = (0..max_u64 * 8)
        .map(|_| (splitmix64(&mut seed) & 0xff) as u8)
        .collect();
    for d in 0..=max_u64 {
        let nbytes = d * 8;
        let spec = ExecSpec {
            buf_inputs: vec![a_u64[..nbytes].to_vec(), b_u64[..nbytes].to_vec()],
            ..ExecSpec::default()
        };
        let ex = compile_x86_64_exec(&low_u64, &spec).expect("exec u64");
        let out = run_live_elf_exec("u64", &ex.elf_bytes);
        let got = u64::from_le_bytes(out[..8].try_into().unwrap());
        let exp = ref_xor_popcnt_u64(&a_u64[..nbytes], &b_u64[..nbytes], 0);
        assert_eq!(
            got, exp,
            "XorPopcntU64 mismatch at d={d}: got={got} exp={exp}"
        );
    }

    for (la, lb) in [
        (0usize, 5usize),
        (5, 0),
        (3, 17),
        (17, 3),
        (15, 16),
        (16, 15),
        (16, 33),
        (33, 16),
    ] {
        let spec = ExecSpec {
            buf_inputs: vec![a_u64[..la * 8].to_vec(), b_u64[..lb * 8].to_vec()],
            ..ExecSpec::default()
        };
        let ex = compile_x86_64_exec(&low_u64, &spec).expect("exec u64 asym");
        let out = run_live_elf_exec("u64_asym", &ex.elf_bytes);
        let got = u64::from_le_bytes(out[..8].try_into().unwrap());
        let exp = ref_xor_popcnt_u64(&a_u64[..la * 8], &b_u64[..lb * 8], 0);
        assert_eq!(got, exp, "XorPopcntU64 asym mismatch at ({la}, {lb})");
    }

    // Signed n-bounded counterfactual + input mutation counterfactual.
    let f_u8_n = build_xor_popcnt_ir_len("xor_popcnt_u8_n", U8, true, 17, None);
    let low_u8_n = select_function(&f_u8_n, None, None, PROF).expect("select u8_n");
    let mut mut_a = a_u8[..150].to_vec();
    let spec_orig = ExecSpec {
        scalar_args: vec![137],
        buf_inputs: vec![mut_a.clone(), b_u8[..140].to_vec()],
        ..ExecSpec::default()
    };
    let ex_orig = compile_x86_64_exec(&low_u8_n, &spec_orig).expect("exec orig");
    let got_orig = u64::from_le_bytes(
        run_live_elf_exec("orig", &ex_orig.elf_bytes)[..8]
            .try_into()
            .unwrap(),
    );
    assert_eq!(got_orig, ref_xor_popcnt_u8(&mut_a[..137], &b_u8[..137], 17));
    mut_a[136] ^= 0x01;
    let spec_flip = ExecSpec {
        scalar_args: vec![137],
        buf_inputs: vec![mut_a.clone(), b_u8[..140].to_vec()],
        ..ExecSpec::default()
    };
    let ex_flip = compile_x86_64_exec(&low_u8_n, &spec_flip).expect("exec flip");
    let got_flip = u64::from_le_bytes(
        run_live_elf_exec("flip", &ex_flip.elf_bytes)[..8]
            .try_into()
            .unwrap(),
    );
    assert_ne!(
        got_flip, got_orig,
        "Law 4 counterfactual must observe 1-bit flip"
    );
}

#[test]
fn law5_elf64_objdump_and_shortpath_instruction_hygiene() {
    for (name, ty, signed) in [
        ("hyg_u8", U8, false),
        ("hyg_u8_n", U8, true),
        ("hyg_u64", U64, false),
        ("hyg_u64_n", U64, true),
    ] {
        let f = build_xor_popcnt_ir_len(name, ty, signed, 0, None);
        let low = select_function(&f, None, None, PROF).expect("select");
        let max_gprs = if signed { 11 } else { 8 };
        assert!(
            low.reg_map.peak_gprs <= max_gprs,
            "{name}: peak_gprs={} > {max_gprs}",
            low.reg_map.peak_gprs
        );
        assert_eq!(low.reg_map.spills, 0, "{name}: spills != 0");
        let obj = compile_x86_64_object(&low).expect("obj");
        let dis = objdump_elf(name, &obj.elf_bytes, true);
        let mut rsp_mem = 0usize;
        let mut push_pop = 0usize;
        let mut dis_vpshufb = 0usize;
        let mut dis_vpsadbw = 0usize;
        let mut dis_popcnt = 0usize;
        for line in dis.lines() {
            let lower = line.to_ascii_lowercase();
            let Some((_, insn)) = lower.rsplit_once('\t') else {
                continue;
            };
            let insn = insn.trim();
            if insn.contains("rsp") || insn.contains("[rbp") {
                rsp_mem += 1;
            }
            if insn.starts_with("push") || insn.starts_with("pop ") {
                push_pop += 1;
            }
            if insn.starts_with("vpshufb") {
                dis_vpshufb += 1;
            }
            if insn.starts_with("vpsadbw") {
                dis_vpsadbw += 1;
            }
            if insn.starts_with("popcnt") {
                dis_popcnt += 1;
            }
        }
        assert_eq!(
            rsp_mem, 0,
            "{name}: rsp_mem={rsp_mem} != 0 in objdump:\n{dis}"
        );
        if !signed {
            assert_eq!(
                push_pop, 0,
                "{name}: unexpected push/pop ({push_pop}) on unsigned kernel:\n{dis}"
            );
        }
        assert!(
            dis_vpshufb > 0 && dis_vpsadbw > 0 && dis_popcnt > 0,
            "{name}: missing ISA insn in objdump (vpshufb={dis_vpshufb}, vpsadbw={dis_vpsadbw}, popcnt={dis_popcnt})"
        );

        let start = obj.witness.layout.code_offset;
        let code = &obj.witness.bytes[start..start + obj.witness.layout.code_len];
        let mut seen_short_branch = false;
        let mut seen_vzeroupper = false;
        let mut has_vpshufb = false;
        let mut has_vpsadbw = false;
        let mut has_popcnt = false;
        let mut vzeroupper_blocks = Vec::new();
        for (blk_idx, blk) in obj.witness.blocks.iter().enumerate() {
            let mut off = blk.byte_offset;
            for ins in &blk.instrs {
                let len = usize::from(ins.byte_len);
                let s = &code[off..off + len];
                if blk_idx == 0 && !seen_short_branch {
                    assert!(
                        !is_vex_ymm(s) && !is_vzeroupper(s),
                        "{name}: YMM/vzeroupper before short-path branch in entry block"
                    );
                }
                if is_branch_insn(s) {
                    seen_short_branch = true;
                }
                if seen_vzeroupper {
                    assert!(
                        !is_vex_ymm(s),
                        "{name}: YMM emitted after vzeroupper at block {blk_idx}"
                    );
                }
                if is_vzeroupper(s) {
                    seen_vzeroupper = true;
                    vzeroupper_blocks.push(blk_idx);
                }
                has_vpshufb |= is_vpshufb(s);
                has_vpsadbw |= is_vpsadbw(s);
                has_popcnt |= is_popcnt(s);
                off += len;
            }
        }
        assert!(
            has_vpshufb && has_vpsadbw && has_popcnt,
            "{name}: missing raw VEX/popcnt opcodes"
        );
        assert_eq!(
            vzeroupper_blocks.len(),
            1,
            "{name}: expected single vzeroupper in vector hred block, got {vzeroupper_blocks:?}"
        );
        let vz_blk = vzeroupper_blocks[0];
        for blk_idx in (vz_blk + 1)..obj.witness.blocks.len() {
            let blk = &obj.witness.blocks[blk_idx];
            let mut off = blk.byte_offset;
            for ins in &blk.instrs {
                let len = usize::from(ins.byte_len);
                let s = &code[off..off + len];
                assert!(
                    !is_vzeroupper(s) && !is_vex_ymm(s),
                    "{name}: short-path/tail block {blk_idx} must have 0 vzeroupper and 0 YMM"
                );
                off += len;
            }
        }
    }
}

#[test]
fn law6_zen2_live_ns_timing_table() {
    let f_u8 = build_xor_popcnt_ir_len("zen2_u8", U8, false, 0, None);
    let low_u8 = select_function(&f_u8, None, None, PROF).expect("select u8");
    let f_u64 = build_xor_popcnt_ir_len("zen2_u64", U64, false, 0, None);
    let low_u64 = select_function(&f_u64, None, None, PROF).expect("select u64");

    let iters = 1_000_000u64;
    let time_exec = |low: &zero::asm::isle::LoweredFunction, a: &[u8], b: &[u8]| -> f64 {
        let spec_1 = ExecSpec {
            buf_inputs: vec![a.to_vec(), b.to_vec()],
            bench_iters: 1,
            ..ExecSpec::default()
        };
        let spec_n = ExecSpec {
            buf_inputs: vec![a.to_vec(), b.to_vec()],
            bench_iters: iters,
            ..ExecSpec::default()
        };
        let ex1 = compile_x86_64_exec(low, &spec_1).expect("ex1");
        let exn = compile_x86_64_exec(low, &spec_n).expect("exn");
        let mut s1 = [0u64; 5];
        let mut sn = [0u64; 5];
        for k in 0..5 {
            let t0 = Instant::now();
            let _ = run_live_elf_exec("b1", &ex1.elf_bytes);
            s1[k] = t0.elapsed().as_nanos() as u64;
            let t1 = Instant::now();
            let _ = run_live_elf_exec("bn", &exn.elf_bytes);
            sn[k] = t1.elapsed().as_nanos() as u64;
        }
        s1.sort_unstable();
        sn.sort_unstable();
        (sn[2].saturating_sub(s1[2])) as f64 / (iters as f64)
    };

    let big_a: Vec<u8> = (0..1536 * 8).map(|i| (i as u8).wrapping_mul(31)).collect();
    let big_b: Vec<u8> = (0..1536 * 8).map(|i| (i as u8).wrapping_mul(17)).collect();
    for &d in &[1usize, 4, 8, 16, 24, 32, 64, 128, 256, 512, 1536] {
        let u8_ns = time_exec(&low_u8, &big_a[..d], &big_b[..d]);
        let u64_ns = time_exec(&low_u64, &big_a[..d * 8], &big_b[..d * 8]);
        let scalar_u8_ns = {
            let calls = (200_000usize / d).max(2_000) as u64;
            let mut s = [0u64; 5];
            for sample in &mut s {
                let t0 = Instant::now();
                let mut acc = 0u64;
                for _ in 0..calls {
                    acc ^= ref_xor_popcnt_u8(
                        std::hint::black_box(&big_a[..d]),
                        std::hint::black_box(&big_b[..d]),
                        0,
                    );
                }
                std::hint::black_box(acc);
                *sample = t0.elapsed().as_nanos() as u64;
            }
            s.sort_unstable();
            s[2] as f64 / calls as f64
        };
        let scalar_u64_ns = {
            let calls = (100_000usize / d).max(1_000) as u64;
            let mut s = [0u64; 5];
            for sample in &mut s {
                let t0 = Instant::now();
                let mut acc = 0u64;
                for _ in 0..calls {
                    acc ^= ref_xor_popcnt_u64(
                        std::hint::black_box(&big_a[..d * 8]),
                        std::hint::black_box(&big_b[..d * 8]),
                        0,
                    );
                }
                std::hint::black_box(acc);
                *sample = t0.elapsed().as_nanos() as u64;
            }
            s.sort_unstable();
            s[2] as f64 / calls as f64
        };
        assert!(u8_ns > 0.0 && u64_ns > 0.0);
        eprintln!(
            "ZEN2 d={d}: Direct4_U8={u8_ns:.2}ns Scalar_U8={scalar_u8_ns:.2}ns Direct4_U64={u64_ns:.2}ns Scalar_U64={scalar_u64_ns:.2}ns"
        );
    }
}
