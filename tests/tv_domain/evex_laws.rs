#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use zero::asm::{
    EvexMem, TargetCpu, all_target_cpus, compile_function_for_target_cpu,
    encode_evex_mem_exact_disp, encode_evex_vbroadcastss_mem, encode_evex_vfmadd231ps,
    encode_evex_vmovss_load, encode_evex_vmovss_store, encode_evex_vmovups_load,
    encode_evex_vmovups_store, encode_evex_vxorps, evex4_bytes,
};
use zero::cli::bench_kernels::ZCC_PAETH_PRED8_SRC;
use zero::ir::{Function, Op};
use zero::tv::smt2_fp::{FP32_RNE, FP32_SORT};
use zero::tv::x86_decode::{DecodedEvexKind, DecodedMem, DecodedStreamInsn, decode_x86_stream};
use zero::tv::{TvVerdict, run_z3_query};

use super::buf::static_buf;
use super::helpers::{I64, IrB, MEM, RO, RW, U32, avx512_wit, btv};
use super::sgemm::{build_const_sgemm_ir, make_const_sgemm_witness};

const FP0: &str = "(_ +zero 8 24)";

fn em(base: u8, disp: i32) -> EvexMem {
    EvexMem {
        base,
        index: None,
        disp,
    }
}
fn dm(b: u8, disp: i32) -> Option<DecodedMem> {
    Some(DecodedMem {
        base: Some(b),
        index: None,
        disp,
    })
}
fn ev_mov(is_store: bool, reg: u8, b: u8, disp: i32, ll: u8, scalar_f32: bool) -> DecodedEvexKind {
    DecodedEvexKind::Mov {
        is_store,
        reg,
        rm_reg: None,
        rm_mem: dm(b, disp),
        ll,
        scalar_f32,
    }
}
fn lanes(ll: u8) -> usize {
    match ll {
        0 => 4,
        1 => 8,
        2 => 16,
        o => panic!("L'L={o}"),
    }
}

struct EvexFp {
    zmms: [[String; 16]; 32],
    consts: BTreeSet<String>,
}

impl EvexFp {
    fn new() -> Self {
        let mut consts = BTreeSet::new();
        let zmms = std::array::from_fn(|r| {
            std::array::from_fn(|k| {
                let s = format!("z{r}_l{k}");
                consts.insert(s.clone());
                s
            })
        });
        Self { zmms, consts }
    }
    fn set(&mut self, dst: u8, active: usize, vals: [String; 16]) {
        let d = usize::from(dst);
        for (k, v) in vals.into_iter().enumerate() {
            self.zmms[d][k] = if k < active { v } else { FP0.to_owned() };
        }
    }
    fn step(&mut self, insn: DecodedStreamInsn) {
        let Some(evex) = insn.evex else { return };
        use DecodedEvexKind::*;
        match evex {
            XorPs {
                dst,
                lhs,
                rm_reg,
                ll,
                ..
            } => {
                let nx = std::array::from_fn(|k| {
                    if rm_reg == Some(lhs) {
                        FP0.to_owned()
                    } else {
                        let s = format!("xor_mm_{dst}_{lhs}_{rm_reg:?}_l{k}");
                        self.consts.insert(s.clone());
                        s
                    }
                });
                self.set(dst, lanes(ll), nx);
            }
            Broadcast {
                dst,
                rm_mem: Some(m),
                lane_bits: 32,
                ll,
                ..
            } => {
                let b = m.base.map_or_else(|| "none".to_owned(), |x| x.to_string());
                let d = if m.disp < 0 {
                    format!("neg{}", m.disp.unsigned_abs())
                } else {
                    m.disp.to_string()
                };
                let sym = format!("mem_f32_b{b}_d{d}");
                self.consts.insert(sym.clone());
                self.set(dst, lanes(ll), std::array::from_fn(|_| sym.clone()));
            }
            Mov {
                is_store: false,
                reg,
                rm_reg: Some(src),
                ll,
                scalar_f32: false,
                ..
            } => {
                let nx = self.zmms[usize::from(src)].clone();
                self.set(reg, lanes(ll), nx);
            }
            Fmadd231Ps {
                dst,
                a,
                b_reg: Some(b),
                ll,
                ..
            } => {
                let (d, ai, bi) = (usize::from(dst), usize::from(a), usize::from(b));
                let nx = std::array::from_fn(|k| {
                    format!(
                        "(fp.fma {FP32_RNE} {} {} {})",
                        self.zmms[ai][k], self.zmms[bi][k], self.zmms[d][k]
                    )
                });
                self.set(dst, lanes(ll), nx);
            }
            o => panic!("evex: {o:?}"),
        }
    }
}

fn chk_fp(st: &EvexFp, dst: u8, spec: &[String; 16], extra: &[String], sat: bool) {
    let mut v = TvVerdict::ProvenEquivalent;
    for (k, sp) in spec.iter().enumerate() {
        let act = &st.zmms[usize::from(dst)][k];
        let mut smt = String::from("(set-logic QF_FP)\n");
        let it = st
            .consts
            .iter()
            .chain(extra.iter().filter(|e| !st.consts.contains(*e)));
        for s in it {
            if act.contains(s.as_str()) || sp.contains(s.as_str()) {
                smt.push_str(&format!("(declare-const {s} {FP32_SORT})\n"));
            }
        }
        smt.push_str(&format!("(assert (not (= {act} {sp})))\n(check-sat)\n"));
        let r = run_z3_query(&smt).unwrap();
        if r != TvVerdict::ProvenEquivalent {
            v = r;
            break;
        }
    }
    if sat {
        assert!(matches!(v, TvVerdict::Counterexample(_)));
    } else {
        assert_eq!(v, TvVerdict::ProvenEquivalent);
    }
}

fn u32x16_ir(name: &str, src_len: Option<usize>, mode: i64) -> Function {
    let mut f = Function::new(name);
    let (mut id, d32) = (0u8, U32.natural_domain());
    let src = src_len.map(|len| {
        let mut b = static_buf(id, "src", RO, U32, len, d32);
        b.lanes = 16;
        id += 1;
        f.add_buf(b)
    });
    let dst = f.add_buf(static_buf(id, "dst", RW, U32, 16, d32));
    let r = f.root_region;
    let mut b = IrB(&mut f, r);
    let mut mem = b.op(MEM, Op::MemInit);
    let fixed = match src {
        None => Some(b.ci(U32, 0)),
        Some(sb) if mode < 0 => {
            let si = b.ci(I64, -mode - 1);
            Some(b.ld(U32, mem, sb, si))
        }
        Some(_) => None,
    };
    for lane in 0..16 {
        let val = fixed.unwrap_or_else(|| {
            let si = b.ci(I64, mode + lane);
            b.ld(U32, mem, src.unwrap(), si)
        });
        let di = b.ci(I64, lane);
        mem = b.st(mem, dst, di, val);
    }
    f.set_results(r, Vec::new());
    f.validate().unwrap();
    f
}

#[test]
fn law1_sgemm_avx512_full_evex_stream_decode_zen5_and_sapphire_rapids() {
    use DecodedEvexKind::*;
    for (m, n, k) in [(64usize, 64usize, 64usize), (19, 57, 25)] {
        let f = build_const_sgemm_ir(m, n, k);
        let sw = make_const_sgemm_witness(&f, m, n, k);
        for cpu in [TargetCpu::Zen5, TargetCpu::XeonSapphireRapids] {
            let comp = compile_function_for_target_cpu(&f, Some(&sw), None, cpu).unwrap();
            assert!(comp.uses_avx512);
            let dec = decode_x86_stream(&comp.code_bytes).unwrap();
            assert_eq!(
                dec.iter().map(|i| i.len).sum::<usize>(),
                comp.code_bytes.len()
            );
            let (mut regs, mut disps) = (BTreeSet::new(), BTreeSet::new());
            let (mut xor, mut bc, mut fma, mut ups, mut ss) = (false, false, false, false, false);
            for insn in &dec {
                let Some(ev) = insn.evex else { continue };
                match ev {
                    VecAlu {
                        dst, lhs, rm_reg, ..
                    } => {
                        regs.extend([dst, lhs]);
                        regs.extend(rm_reg);
                    }
                    XorPs {
                        dst, lhs, rm_reg, ..
                    } => {
                        xor = true;
                        regs.extend([dst, lhs]);
                        regs.extend(rm_reg);
                    }
                    Broadcast {
                        dst,
                        rm_reg,
                        rm_mem,
                        from_gpr,
                        ..
                    } => {
                        bc = true;
                        regs.insert(dst);
                        if !from_gpr {
                            regs.extend(rm_reg);
                        }
                        disps.extend(rm_mem.map(|x| x.disp));
                    }
                    Fmadd231Ps { dst, a, b_reg, .. } => {
                        fma = true;
                        regs.extend([dst, a]);
                        regs.extend(b_reg);
                    }
                    Mov {
                        reg,
                        rm_reg,
                        rm_mem,
                        scalar_f32,
                        ..
                    } => {
                        regs.insert(reg);
                        regs.extend(rm_reg);
                        if scalar_f32 {
                            ss = true
                        } else {
                            ups = true
                        }
                        disps.extend(rm_mem.map(|x| x.disp));
                    }
                }
            }
            for r in 16u8..=27 {
                assert!(regs.contains(&r));
            }
            assert!(
                xor && bc
                    && fma
                    && ups
                    && (m != 19 || ss)
                    && disps.contains(&64)
                    && disps.contains(&128)
            );
        }
    }
    let mut s = Vec::new();
    for ch in [
        encode_evex_vmovups_load(20, em(12, 256), 2),
        encode_evex_vmovups_store(em(13, -128), 21, 2),
        encode_evex_vbroadcastss_mem(27, em(14, 32), 2),
        encode_evex_vmovss_load(18, em(7, 16)),
        encode_evex_vmovss_store(em(7, 20), 19),
    ] {
        s.extend_from_slice(&ch);
    }
    let b27 = Broadcast {
        dst: 27,
        rm_reg: None,
        rm_mem: dm(14, 32),
        from_gpr: false,
        lane_bits: 32,
        ll: 2,
    };
    let exp = [
        ev_mov(false, 20, 12, 256, 2, false),
        ev_mov(true, 21, 13, -128, 2, false),
        b27,
        ev_mov(false, 18, 7, 16, 0, true),
        ev_mov(true, 19, 7, 20, 0, true),
    ];
    let d = decode_x86_stream(&s).unwrap();
    assert_eq!(d.len(), exp.len());
    for (g, w) in d.iter().zip(exp) {
        assert_eq!(g.evex, Some(w));
    }
}

#[test]
fn law2_z3_qf_fp_and_qf_bv_evex_vxorps_vbroadcastss_vfmadd231ps_unsat() {
    use DecodedEvexKind::*;
    let f = build_const_sgemm_ir(64, 64, 64);
    let sw = make_const_sgemm_witness(&f, 64, 64, 64);
    let z5 = compile_function_for_target_cpu(&f, Some(&sw), None, TargetCpu::Zen5).unwrap();
    let st = decode_x86_stream(&z5.code_bytes).unwrap();
    let rx = st
        .iter()
        .find(|i| matches!(i.evex, Some(XorPs { .. })))
        .unwrap();
    let rf = st.iter().find(|i| matches!(i.evex, Some(Fmadd231Ps { dst, a, b_reg: Some(b), .. }) if dst >= 16 && a >= 16 && b >= 16)).unwrap();
    let dx = decode_x86_stream(&z5.code_bytes[rx.offset..rx.offset + rx.len]).unwrap()[0];
    let XorPs { dst: xd, .. } = dx.evex.unwrap() else {
        unreachable!()
    };
    let mut xfp = EvexFp::new();
    xfp.step(dx);
    let zsp = std::array::from_fn(|_| FP0.to_owned());
    chk_fp(&xfp, xd, &zsp, &[], false);
    let zero_ir = u32x16_ir("evex_zero", None, 0);
    let mut xbv = encode_evex_vxorps(19, 19, 19, 2).to_vec();
    xbv.extend_from_slice(&encode_evex_vmovups_store(em(7, 0), 19, 2));
    xbv.push(0xC3);
    btv(&zero_ir, &avx512_wit(&[(0, 7)]), &xbv, false);
    let b8 = encode_evex_vbroadcastss_mem(27, em(7, 32), 2);
    let mut bfp = EvexFp::new();
    bfp.step(decode_x86_stream(&b8).unwrap()[0]);
    let bsym = "mem_f32_b7_d32".to_owned();
    let bsp = std::array::from_fn(|_| bsym.clone());
    chk_fp(&bfp, 27, &bsp, &[bsym], false);
    let bir = u32x16_ir("evex_bcast", Some(128), -9);
    let bwit = avx512_wit(&[(0, 7), (1, 6)]);
    let e4 = evex4_bytes(27, 0, 7, 0, false, 2, 0, 1, 2);
    for exact in [false, true] {
        let mut bbv = if exact {
            encode_evex_mem_exact_disp(e4, 0x18, 27, em(7, 32))
        } else {
            b8.clone()
        };
        bbv.extend_from_slice(&encode_evex_vmovups_store(em(6, 0), 27, 2));
        bbv.push(0xC3);
        btv(&bir, &bwit, &bbv, false);
    }
    let df = decode_x86_stream(&z5.code_bytes[rf.offset..rf.offset + rf.len]).unwrap()[0];
    let Fmadd231Ps {
        dst: fd,
        a: fa,
        b_reg: Some(fb),
        ..
    } = df.evex.unwrap()
    else {
        unreachable!()
    };
    let mut ffp = EvexFp::new();
    ffp.step(df);
    let fsp =
        std::array::from_fn(|k| format!("(fp.fma {FP32_RNE} z{fa}_l{k} z{fb}_l{k} z{fd}_l{k})"));
    let dsp = std::array::from_fn(|k| {
        format!("(fp.add {FP32_RNE} (fp.mul {FP32_RNE} z{fa}_l{k} z{fb}_l{k}) z{fd}_l{k})")
    });
    chk_fp(&ffp, fd, &fsp, &[], false);
    chk_fp(&ffp, fd, &dsp, &[], true);
}

#[test]
fn law3_counterfactual_evex_prefix_bit_flips_and_disp8_vs_disp32_sat() {
    let fma_b = encode_evex_vfmadd231ps(22, 26, 24, 2);
    let clean = decode_x86_stream(&fma_b).unwrap()[0];
    let fsp = std::array::from_fn(|k| format!("(fp.fma {FP32_RNE} z26_l{k} z24_l{k} z22_l{k})"));
    let mut cfp = EvexFp::new();
    cfp.step(clean);
    chk_fp(&cfp, 22, &fsp, &[], false);
    for (idx, mask) in [(1usize, 0x10u8), (1, 0x40), (3, 0x08)] {
        let mut fl = fma_b;
        fl[idx] ^= mask;
        let dec = decode_x86_stream(&fl).unwrap()[0];
        assert_ne!(dec.evex, clean.evex);
        let mut fp = EvexFp::new();
        fp.step(dec);
        chk_fp(&fp, 22, &fsp, &[], true);
    }
    let b8 = encode_evex_vbroadcastss_mem(27, em(7, 32), 2);
    let e4 = evex4_bytes(27, 0, 7, 0, false, 2, 0, 1, 2);
    let b32 = encode_evex_mem_exact_disp(e4, 0x18, 27, em(7, 8));
    let db8 = decode_x86_stream(&b8).unwrap()[0];
    let db32 = decode_x86_stream(&b32).unwrap()[0];
    assert_ne!(db8.evex, db32.evex);
    let mut fpb = EvexFp::new();
    fpb.step(db32);
    let bsym = "mem_f32_b7_d32".to_owned();
    let bsp = std::array::from_fn(|_| bsym.clone());
    chk_fp(&fpb, 27, &bsp, &[bsym], true);
    let cir = u32x16_ir("evex_copy", Some(128), 64);
    let cwit = avx512_wit(&[(0, 7), (1, 6)]);
    let st = encode_evex_vmovups_store(em(6, 0), 20, 2);
    let mut gm = encode_evex_vmovups_load(20, em(7, 256), 2);
    gm.extend_from_slice(&st);
    gm.push(0xC3);
    btv(&cir, &cwit, &gm, false);
    let e4m = evex4_bytes(20, 0, 7, 0, false, 1, 0, 0, 2);
    let mut bm = encode_evex_mem_exact_disp(e4m, 0x10, 20, em(7, 4));
    assert_ne!(
        decode_x86_stream(&bm).unwrap()[0].evex,
        decode_x86_stream(&gm[..7]).unwrap()[0].evex
    );
    bm.extend_from_slice(&st);
    bm.push(0xC3);
    btv(&cir, &cwit, &bm, true);
}

#[test]
fn law4_all_11_target_cpus_decode_zero_errors_in_zero_tv() {
    let cpus = all_target_cpus();
    assert_eq!(cpus.len(), 11);
    let pm = zero::fe::parse_rust_module(ZCC_PAETH_PRED8_SRC).unwrap();
    pm.validate().unwrap();
    let paeth = &pm.functions[0];
    let s64 = build_const_sgemm_ir(64, 64, 64);
    let s19 = build_const_sgemm_ir(19, 57, 25);
    let w64 = make_const_sgemm_witness(&s64, 64, 64, 64);
    let w19 = make_const_sgemm_witness(&s19, 19, 57, 25);
    for &cpu in cpus {
        let opt = zero::opt::prove_and_optimize(paeth, cpu.arch_profile()).unwrap();
        let (of, ow, rm) = (&opt.optimized.func, Some(&opt.witness), Some(&opt.reg_map));
        let cp = compile_function_for_target_cpu(of, ow, rm, cpu).unwrap();
        let dp = decode_x86_stream(&cp.code_bytes).unwrap();
        assert_eq!(dp.iter().map(|i| i.len).sum::<usize>(), cp.code_bytes.len());
        btv(of, &cp.witness, &cp.code_bytes, false);
        if cpu.spec().evex_512 {
            for (f, sw) in [(&s64, &w64), (&s19, &w19)] {
                let cs = compile_function_for_target_cpu(f, Some(sw), None, cpu).unwrap();
                let ds = decode_x86_stream(&cs.code_bytes).unwrap();
                assert_eq!(ds.iter().map(|i| i.len).sum::<usize>(), cs.code_bytes.len());
                assert!(ds.iter().any(|i| i.evex.is_some()));
            }
        }
    }
}
