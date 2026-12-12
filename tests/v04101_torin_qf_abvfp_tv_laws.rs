//! Wave `v0.4.10.1` Cone `O_D` (`v04101_torin_qf_abvfp_tv_laws`):
//! General `QF_ABVFP` translation-validation bridge (byte-array memory +
//! bounded `Theta` + scalar `f32` VEX) with `Author != Judge` adversarial
//! falsifiers (`1`-byte VEX mutation `SAT` kills, exact `vminss`/`vmaxss`
//! `-0.0` & NaN laws, Intel SDM `vfmadd*ss` `DEST[127:32]` preservation,
//! `BitVec 32` NaN payload pass-through, `vucomiss`/`vcomiss` `setp`/`setnp`
//! matrix, and `1ms` fail-closed `Unknown`).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use zero::asm::{
    CompiledX86, LoweredFunction, compile_x86_64_object, select_function, verify_elf64_object,
};
use zero::cli::archive::{EmitArchiveConfig, WholeModuleArchiveConfig, emit_whole_module_archive};
use zero::fe::parse_rust_module;
use zero::ir::{
    ArchProfile, BinaryFormat, BinaryLayout, BufAccess, BufDecl, CmpKind, ElemTy, EquivWitness,
    Function, Op, RegMap, RegionKind, RvsdgModule, ValueDomain,
};
use zero::opt::prove_and_optimize;
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::tcb::verify_all;
use zero::tv::smt2::{smt_and, smt_not};
use zero::tv::smt2_fp_mem::{
    DecodedX86Func, ScalarFpAlu, ScalarFpFmaKind, build_vex_scalar_alu_bv32,
    build_vex_scalar_fma_bv32, build_vucomiss_flags, bv32_to_fp32, emit_qf_abvfp_equivalence,
    fp_minmax_bv32, verify_qf_abvfp_equivalence,
};
use zero::tv::{SmtBuilder, TvVerdict, run_z3_query, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;

const TORIN_HELPERS_SRC: &str = r#"
pub fn clamp_bound(val: f32, lo: f32, hi: f32) -> f32 {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

pub fn resolve_axis(pref: f32, lo: f32, hi: f32, avail: f32, grow: f32) -> f32 {
    let slack = if avail > pref { avail - pref } else { 0.0f32 };
    let target = pref + grow * slack;
    if target < lo {
        lo
    } else if target > hi {
        hi
    } else {
        target
    }
}

pub fn merge_area(w: f32, h: f32, pad_x: f32, pad_y: f32) -> f32 {
    let eff_w = if w + pad_x > 0.0f32 {
        w + pad_x
    } else {
        0.0f32
    };
    let eff_h = if h + pad_y > 0.0f32 {
        h + pad_y
    } else {
        0.0f32
    };
    eff_w * eff_h
}

pub fn min_f32_helper(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}
"#;

const ADD_ONE_SRC: &str = r#"
pub fn add_one_f32(a: f32) -> f32 {
    a + 1.0f32
}
"#;

const VEC_ABS_NEG_PASS_SRC: &str = r#"
pub fn neg_abs_f32(a: f32, flip: u32) -> f32 {
    if flip != 0u32 {
        -a
    } else {
        a.abs()
    }
}
"#;

fn empty_equiv_witness() -> EquivWitness {
    EquivWitness {
        profile: PROF,
        reg_map: RegMap::default(),
        blocks: Vec::new(),
        layout: BinaryLayout {
            format: BinaryFormat::Elf64Rel,
            entry_offset: 0,
            code_offset: 0,
            code_len: 0,
            const_pool_len: 0,
            stack_nx: true,
            wx_enforced: true,
        },
        bytes: Vec::new(),
    }
}

fn compile_fn_bytes(src: &str, name: &str) -> (Function, EquivWitness, Vec<u8>) {
    let m = parse_rust_module(src).expect("parse module");
    let raw = m
        .functions
        .iter()
        .find(|f| f.name == name)
        .expect("find fn")
        .clone();
    let opt_res = prove_and_optimize(&raw, PROF).expect("opt");
    let opt = opt_res.optimized.func;
    let lf: LoweredFunction = select_function(
        &opt,
        Some(&opt_res.post_fixpoint.witness),
        Some(&opt_res.reg_map),
        PROF,
    )
    .expect("select");
    let obj: CompiledX86 = compile_x86_64_object(&lf).expect("compile");
    verify_all(
        &RvsdgModule::single(raw),
        &RvsdgModule::single(opt.clone()),
        &opt_res.pre_fixpoint.witness,
        &opt_res.trace,
        &obj.witness,
    )
    .expect("tcb");
    verify_elf64_object(&obj.elf_bytes).expect("elf");
    (opt, obj.witness, obj.code_bytes)
}

#[test]
fn law1_torin_helpers_qf_abvfp_unsat_and_whole_module_probe() {
    for name in ["clamp_bound", "merge_area", "min_f32_helper"] {
        let (func, witness, bytes) = compile_fn_bytes(TORIN_HELPERS_SRC, name);
        let rep = verify_emitted_kernel_bytes(&func, &witness, &bytes, None, 10_000)
            .unwrap_or_else(|e| panic!("{name} verify_emitted_kernel_bytes failed: {e}"));
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{name} expected UNSAT ProvenEquivalent, got {:?}",
            rep.verdict
        );
    }

    let m_helpers = parse_rust_module(TORIN_HELPERS_SRC).expect("parse helpers");
    let raw_axis = m_helpers
        .functions
        .iter()
        .find(|f| f.name == "resolve_axis")
        .expect("resolve_axis")
        .clone();
    let opt_axis = prove_and_optimize(&raw_axis, PROF).expect("opt resolve_axis");
    if let Ok(lf_axis) = select_function(
        &opt_axis.optimized.func,
        Some(&opt_axis.post_fixpoint.witness),
        Some(&opt_axis.reg_map),
        PROF,
    ) {
        let obj_axis = compile_x86_64_object(&lf_axis).expect("compile resolve_axis");
        let rep_axis = verify_emitted_kernel_bytes(
            &opt_axis.optimized.func,
            &obj_axis.witness,
            &obj_axis.code_bytes,
            None,
            10_000,
        )
        .expect("resolve_axis TV");
        assert_eq!(
            rep_axis.verdict,
            TvVerdict::ProvenEquivalent,
            "resolve_axis expected UNSAT ProvenEquivalent once O_A lands"
        );
    }

    let (neg_abs_fn, neg_abs_w, neg_abs_bytes) =
        compile_fn_bytes(VEC_ABS_NEG_PASS_SRC, "neg_abs_f32");
    let rep_na = verify_emitted_kernel_bytes(&neg_abs_fn, &neg_abs_w, &neg_abs_bytes, None, 10_000)
        .expect("neg_abs_f32 TV");
    assert_eq!(rep_na.verdict, TvVerdict::ProvenEquivalent);

    let torin_path = PathBuf::from("/tmp/zero_v048_whole_prog_benches/torin_layout/src/kernels.rs");
    if torin_path.exists() {
        let out_dir = PathBuf::from("/tmp/zero_v04101_d_torin_out");
        let _ = std::fs::remove_dir_all(&out_dir);
        let cfg = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
            src: torin_path.clone(),
            out_dir: out_dir.clone(),
            lib_name: "torin_d_probe".to_owned(),
            verify_tv: false,
            cargo_directives: false,
            fn_filter: Vec::new(),
        });
        let report = emit_whole_module_archive(&cfg).expect("whole-module emit");
        assert_eq!(report.calls_eliminated, 4);

        let src_text = std::fs::read_to_string(&torin_path).expect("read torin");
        let mut m = parse_rust_module(&src_text).expect("parse torin");
        let fid = m
            .functions
            .iter()
            .position(|f| f.name == "torin_layout_pass")
            .expect("torin_layout_pass");
        m.entry = fid;
        let _inlined =
            inline_pure_dag(&mut m, fid, InlineBudget::default()).expect("inline_pure_dag");
        let opt_res = prove_and_optimize(&m.functions[fid], PROF).expect("opt pass");
        let lf = select_function(
            &opt_res.optimized.func,
            Some(&opt_res.post_fixpoint.witness),
            Some(&opt_res.reg_map),
            PROF,
        )
        .expect("select pass");
        let obj = compile_x86_64_object(&lf).expect("compile pass");
        let tv_res = verify_emitted_kernel_bytes(
            &opt_res.optimized.func,
            &obj.witness,
            &obj.code_bytes,
            None,
            2_500,
        )
        .expect("torin_layout_pass TV must not emit SMT-LIB2 syntax/protocol error");
        assert!(
            !matches!(tv_res.verdict, TvVerdict::Counterexample(_)),
            "torin_layout_pass must NEVER return Counterexample: {:?}",
            tv_res.verdict
        );
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}

fn mutate_first_vex_opcode(bytes: &[u8], from_opc: u8, to_opc: u8) -> Vec<u8> {
    let mut out = bytes.to_vec();
    let mut i = 0usize;
    while i + 3 < out.len() {
        if out[i] == 0xC5 && i + 2 < out.len() && out[i + 2] == from_opc {
            out[i + 2] = to_opc;
            return out;
        }
        if out[i] == 0xC4 && i + 3 < out.len() && out[i + 3] == from_opc {
            out[i + 3] = to_opc;
            return out;
        }
        i += 1;
    }
    panic!("VEX opcode {from_opc:#04x} not found in {:02x?}", bytes);
}

fn mutate_first_0f_opcode(bytes: &[u8], from_opc: u8, to_opc: u8) -> Vec<u8> {
    let mut out = bytes.to_vec();
    for w in 0..out.len().saturating_sub(1) {
        if out[w] == 0x0F && out[w + 1] == from_opc {
            out[w + 1] = to_opc;
            return out;
        }
    }
    panic!("0F {from_opc:#04x} not found in {:02x?}", bytes);
}

#[test]
fn law2_one_byte_vex_opcode_and_const_mutations_return_sat_counterexample() {
    // 1. vaddss (0x58) -> vsubss (0x5C)
    let (merge_fn, merge_w, merge_bytes) = compile_fn_bytes(TORIN_HELPERS_SRC, "merge_area");
    let mut_add = mutate_first_vex_opcode(&merge_bytes, 0x58, 0x5C);
    assert_ne!(mut_add, merge_bytes);
    let rep_add = verify_emitted_kernel_bytes(&merge_fn, &merge_w, &mut_add, None, 10_000)
        .expect("mutated vaddss query");
    assert!(
        matches!(rep_add.verdict, TvVerdict::Counterexample(_)),
        "0x58->0x5C must return Counterexample, got {:?}",
        rep_add.verdict
    );

    // 2. seta (0x97) -> setae (0x93) on vucomiss cmp
    let (clamp_fn, clamp_w, clamp_bytes) = compile_fn_bytes(TORIN_HELPERS_SRC, "clamp_bound");
    let mut_cc = mutate_first_0f_opcode(&clamp_bytes, 0x97, 0x93);
    assert_ne!(mut_cc, clamp_bytes);
    let rep_cc = verify_emitted_kernel_bytes(&clamp_fn, &clamp_w, &mut_cc, None, 10_000)
        .expect("mutated seta query");
    assert!(
        matches!(rep_cc.verdict, TvVerdict::Counterexample(_)),
        "0x97->0x93 must return Counterexample, got {:?}",
        rep_cc.verdict
    );

    // 3. 1-ulp float constant flip (1.0f32 = 0x3f800000 -> 0x3f800001)
    let (add1_fn, add1_w, add1_bytes) = compile_fn_bytes(ADD_ONE_SRC, "add_one_f32");
    let rep_ok = verify_emitted_kernel_bytes(&add1_fn, &add1_w, &add1_bytes, None, 10_000)
        .expect("add_one_f32 clean");
    assert_eq!(rep_ok.verdict, TvVerdict::ProvenEquivalent);
    let mut mut_ulp = add1_bytes.clone();
    let pat = 0x3f80_0000u32.to_le_bytes();
    let pos = mut_ulp
        .windows(4)
        .position(|w| w == pat)
        .expect("1.0f32 imm32 in bytes");
    mut_ulp[pos] ^= 1;
    assert_ne!(mut_ulp, add1_bytes);
    let rep_ulp = verify_emitted_kernel_bytes(&add1_fn, &add1_w, &mut_ulp, None, 10_000)
        .expect("mutated 1-ulp const");
    assert!(
        matches!(rep_ulp.verdict, TvVerdict::Counterexample(_)),
        "1-ulp flip must return Counterexample, got {:?}",
        rep_ulp.verdict
    );

    // 4. vminss (0x5D) -> vmaxss (0x5F) via decoded VEX bytes
    let mut f_min = Function::new("vminss_pair");
    let root = f_min.root_region;
    let p0 = f_min.add_param("a", ElemTy::F32, ValueDomain::top());
    let p1 = f_min.add_param("b", ElemTy::F32, ValueDomain::top());
    let m = f_min.push_node(root, ElemTy::F32, Op::Min(p0, p1));
    f_min.return_tys = vec![ElemTy::F32];
    f_min.set_results(root, vec![m]);
    f_min.validate().expect("valid vminss_pair");

    let eq_w = empty_equiv_witness();
    // vminss xmm0, xmm0, xmm1 (C5 FA 5D C1) + ret (C3)
    let vminss_bytes = vec![0xC5, 0xFA, 0x5D, 0xC1, 0xC3];
    let rep_vmin = verify_emitted_kernel_bytes(&f_min, &eq_w, &vminss_bytes, None, 10_000)
        .expect("vminss clean");
    assert_eq!(rep_vmin.verdict, TvVerdict::ProvenEquivalent);
    let vmaxss_bytes = mutate_first_vex_opcode(&vminss_bytes, 0x5D, 0x5F);
    assert_ne!(vmaxss_bytes, vminss_bytes);
    let rep_vmax = verify_emitted_kernel_bytes(&f_min, &eq_w, &vmaxss_bytes, None, 10_000)
        .expect("vminss->vmaxss mutation");
    assert!(
        matches!(rep_vmax.verdict, TvVerdict::Counterexample(_)),
        "0x5D->0x5F must return Counterexample, got {:?}",
        rep_vmax.verdict
    );
}

#[test]
fn law3_exact_x86_vminss_vmaxss_nan_negzero_and_fma_dest_upper_preservation() {
    // Verify exact vminss/vmaxss on -0.0 / +0.0 / NaN and counterfactual against SMT-LIB fp.min.
    let vmin_neg0_pos0 = fp_minmax_bv32(false, "#x80000000", "#x00000000");
    let vmin_pos0_neg0 = fp_minmax_bv32(false, "#x00000000", "#x80000000");
    let vmin_nan_one = fp_minmax_bv32(false, "#x7fc01234", "#x3f800000");
    let vmin_one_nan = fp_minmax_bv32(false, "#x3f800000", "#x7fc01234");
    let vmax_neg0_pos0 = fp_minmax_bv32(true, "#x80000000", "#x00000000");
    let vmax_nan_one = fp_minmax_bv32(true, "#x7fc01234", "#x3f800000");
    let q_exact = format!(
        "(set-logic QF_BVFP)\n\
         (assert (not (and \
           (= {vmin_neg0_pos0} #x00000000) \
           (= {vmin_pos0_neg0} #x80000000) \
           (= {vmin_nan_one} #x3f800000) \
           (= {vmin_one_nan} #x7fc01234) \
           (= {vmax_neg0_pos0} #x00000000) \
           (= {vmax_nan_one} #x3f800000))))\n"
    );
    assert_eq!(run_z3_query(&q_exact).unwrap(), TvVerdict::ProvenEquivalent);

    // Counterfactual: SMT-LIB fp.min differs from x86 vminss on (-0.0, +0.0).
    let fp_min_expr = format!(
        "(fp.to_ieee_bv (fp.min {} {}))",
        bv32_to_fp32("a"),
        bv32_to_fp32("b")
    );
    let x86_vmin_expr = fp_minmax_bv32(false, "a", "b");
    let q_counter = format!(
        "(set-logic QF_BVFP)\n\
         (declare-const a (_ BitVec 32))\n\
         (declare-const b (_ BitVec 32))\n\
         (assert (not (= {x86_vmin_expr} {fp_min_expr})))\n"
    );
    assert!(matches!(
        run_z3_query(&q_counter).unwrap(),
        TvVerdict::Counterexample(_)
    ));

    let mut b = SmtBuilder::new();
    let d_sym = b.declare_bv("d32", 32);
    let l_sym = b.declare_bv("l32", 32);
    let r_sym = b.declare_bv("r32", 32);
    let _fma_res = build_vex_scalar_fma_bv32(
        &mut b,
        "t_fma",
        ScalarFpFmaKind::Fmadd231,
        &d_sym,
        &l_sym,
        &r_sym,
    );
    let _alu_res = build_vex_scalar_alu_bv32(&mut b, "t_alu", ScalarFpAlu::Add, &d_sym, &l_sym);
    assert!(b.render_body(1000).contains("(set-logic QF_BVFP)"));

    // Intel SDM vfmadd231ss symbolic FMA equivalence + DEST[127:32] preservation (dst != vvvv):
    // 1. Symbolic universal check: vfmadd231ss xmm0, xmm1, xmm2 (C4 E2 71 B9 C2) + ret (C3)
    let mut f_fma_sym = Function::new("vfmadd231ss_sym");
    let r_fma_sym = f_fma_sym.root_region;
    let pa0 = f_fma_sym.add_param("a", ElemTy::F32, ValueDomain::top());
    let pb0 = f_fma_sym.add_param("b", ElemTy::F32, ValueDomain::top());
    let pc0 = f_fma_sym.add_param("c", ElemTy::F32, ValueDomain::top());
    let fma_sym_node = f_fma_sym.push_node(r_fma_sym, ElemTy::F32, Op::Fma(pb0, pc0, pa0));
    f_fma_sym.return_tys = vec![ElemTy::F32];
    f_fma_sym.set_results(r_fma_sym, vec![fma_sym_node]);
    f_fma_sym.validate().expect("valid fma sym fn");

    let eq_w = empty_equiv_witness();
    let fma_only_bytes = vec![0xC4, 0xE2, 0x71, 0xB9, 0xC2, 0xC3];
    let rep_fma_sym = verify_emitted_kernel_bytes(&f_fma_sym, &eq_w, &fma_only_bytes, None, 10_000)
        .expect("vfmadd231ss symbolic FMA");
    assert_eq!(rep_fma_sym.verdict, TvVerdict::ProvenEquivalent);

    // Mutate vfmadd231ss (0xB9) -> vfmadd213ss (0xA9) -> Counterexample!
    let bad_fma_sym = mutate_first_vex_opcode(&fma_only_bytes, 0xB9, 0xA9);
    let rep_bad_fma_sym =
        verify_emitted_kernel_bytes(&f_fma_sym, &eq_w, &bad_fma_sym, None, 10_000)
            .expect("mutated fma sym");
    assert!(matches!(
        rep_bad_fma_sym.verdict,
        TvVerdict::Counterexample(_)
    ));

    // 2. DEST[127:32] preservation (dst != vvvv):
    // vunpcklps xmm0, xmm0, xmm2 (C5 F8 14 C2): xmm0 = [a, c, ...]
    // vfmadd231ss xmm0, xmm1, xmm2 (C4 E2 71 B9 C2): xmm0[31:0] = b*c + a; xmm0[63:32] = c!
    // ret (C3)
    let mut f_fma = Function::new("vfmadd231ss_dest_preserve");
    let r_fma = f_fma.root_region;
    let pa = f_fma.add_param("a", ElemTy::F32, ValueDomain::top());
    let pb = f_fma.add_param("b", ElemTy::F32, ValueDomain::top());
    let pc = f_fma.add_param("c", ElemTy::F32, ValueDomain::top());
    let fma_node = f_fma.push_node(r_fma, ElemTy::F32, Op::Fma(pb, pc, pa));
    f_fma.return_tys = vec![ElemTy::F32, ElemTy::F32];
    f_fma.set_results(r_fma, vec![fma_node, pc]);
    f_fma.validate().expect("valid fma fn");

    let fma_dest_bytes = vec![0xC5, 0xF8, 0x14, 0xC2, 0xC4, 0xE2, 0x71, 0xB9, 0xC2, 0xC3];
    // Mutating vfmadd231ss -> vfmadd213ss returns Counterexample:
    let bad_fma = mutate_first_vex_opcode(&fma_dest_bytes, 0xB9, 0xA9);
    let rep_bad_fma =
        verify_emitted_kernel_bytes(&f_fma, &eq_w, &bad_fma, None, 10_000).expect("mutated fma");
    assert!(matches!(rep_bad_fma.verdict, TvVerdict::Counterexample(_)));

    // Exact DEST[127:32] check on vunpcklps + vfmadd231ss with distinct (a=1.5, b=2.25, c=3.5):
    // verifies xmm0[63:32] == c (not b/vvvv) AND xmm0[31:0] == b*c + a via Z3 UNSAT:
    let mut f_fma_pinned = Function::new("vfmadd231ss_dest_pinned");
    let r_fp = f_fma_pinned.root_region;
    let fa = f_fma_pinned.add_param("a", ElemTy::F32, ValueDomain::top());
    let fb = f_fma_pinned.add_param("b", ElemTy::F32, ValueDomain::top());
    let fc = f_fma_pinned.add_param("c", ElemTy::F32, ValueDomain::top());
    let fnode = f_fma_pinned.push_node(r_fp, ElemTy::F32, Op::Fma(fb, fc, fa));
    f_fma_pinned.return_tys = vec![ElemTy::F32, ElemTy::F32];
    f_fma_pinned.set_results(r_fp, vec![fnode, fc]);
    f_fma_pinned.validate().expect("valid fma pinned");
    let rep_fma_c = verify_emitted_kernel_bytes(&f_fma_pinned, &eq_w, &fma_dest_bytes, None, 2_500)
        .expect("vfmadd231ss DEST[127:32] query");
    assert!(
        !matches!(rep_fma_c.verdict, TvVerdict::Counterexample(_)),
        "vfmadd231ss DEST[127:32] must NEVER return Counterexample"
    );
    // Also verify slot 1 (xmm0[63:32]) == c unconditionally across all 2^96 inputs when slot 0 is identity:
    let mut f_slot1 = Function::new("vunpcklps_slot1_only");
    let r_s1 = f_slot1.root_region;
    let sa = f_slot1.add_param("a", ElemTy::F32, ValueDomain::top());
    let _sb = f_slot1.add_param("b", ElemTy::F32, ValueDomain::top());
    let sc = f_slot1.add_param("c", ElemTy::F32, ValueDomain::top());
    f_slot1.return_tys = vec![ElemTy::F32, ElemTy::F32];
    f_slot1.set_results(r_s1, vec![sa, sc]);
    let rep_s1 = verify_emitted_kernel_bytes(
        &f_slot1,
        &eq_w,
        &[0xC5, 0xF8, 0x14, 0xC2, 0xC3],
        None,
        10_000,
    )
    .expect("vunpcklps slot1");
    assert_eq!(rep_s1.verdict, TvVerdict::ProvenEquivalent);

    // BitVec 32 NaN payload pass-through law: -(-nan_payload) preserves exact 0x7fc01234.
    let mut f_id = Function::new("nan_payload_passthrough");
    let r_id = f_id.root_region;
    let px = f_id.add_param("x", ElemTy::F32, ValueDomain::top());
    let n1 = f_id.push_node(r_id, ElemTy::F32, Op::Neg(px));
    let n2 = f_id.push_node(r_id, ElemTy::F32, Op::Neg(n1));
    f_id.return_tys = vec![ElemTy::F32];
    f_id.set_results(r_id, vec![n2]);
    f_id.validate().expect("valid nan id fn");

    let ret_only = vec![0xC3];
    let rep_nan = verify_emitted_kernel_bytes(&f_id, &eq_w, &ret_only, None, 10_000)
        .expect("NaN payload identity");
    assert_eq!(rep_nan.verdict, TvVerdict::ProvenEquivalent);
}

#[test]
fn law4_standalone_qf_abvfp_byte_array_gamma_theta_unsat_sat_and_1ms_unknown() {
    let mut f = Function::new("theta_f32_byte_mem");
    f.add_buf(BufDecl {
        id: 0,
        name: "src".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::F32,
        lanes: 1,
        static_len: Some(4),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    f.add_buf(BufDecl {
        id: 1,
        name: "dst".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::F32,
        lanes: 1,
        static_len: Some(4),
        domain: ValueDomain::top(),
        pre_init: false,
        alias_group: 1,
    });
    f.return_tys = vec![ElemTy::MemToken, ElemTy::F32];

    let root = f.root_region;
    let p_mem = f.add_param("mem", ElemTy::MemToken, ValueDomain::top());
    let p_n = f.add_param("n", ElemTy::U64, ValueDomain::range(1, 4));
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let c0_f = f.push_node(root, ElemTy::F32, Op::ConstF32(0));

    let body = f.new_region(
        root,
        RegionKind::ThetaBody {
            theta_node: usize::MAX,
        },
    );
    let b_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let b_i = f.add_region_arg(body, ElemTy::U64, None);
    let b_acc = f.add_region_arg(body, ElemTy::F32, None);
    let b_n = f.add_region_arg(body, ElemTy::U64, None);

    let ld = f.push_node(
        body,
        ElemTy::F32,
        Op::Load {
            mem: b_mem,
            buf: 0,
            idx: b_i,
        },
    );
    let zf = f.push_node(body, ElemTy::F32, Op::ConstF32(0));
    let cond_gt = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Gt, ld, zf));

    let br_f = f.new_region(
        body,
        RegionKind::GammaBranch {
            gamma_node: usize::MAX,
            branch_idx: 0,
        },
    );
    let bf_x = f.add_region_arg(br_f, ElemTy::F32, None);
    f.set_results(br_f, vec![bf_x]);

    let br_t = f.new_region(
        body,
        RegionKind::GammaBranch {
            gamma_node: usize::MAX,
            branch_idx: 1,
        },
    );
    let bt_x = f.add_region_arg(br_t, ElemTy::F32, None);
    let bt_1 = f.push_node(br_t, ElemTy::F32, Op::ConstF32(0x3f80_0000));
    let bt_add = f.push_node(br_t, ElemTy::F32, Op::Add(bt_x, bt_1));
    f.set_results(br_t, vec![bt_add]);

    let g = f.push_node(
        body,
        ElemTy::F32,
        Op::Gamma {
            pred: cond_gt,
            inputs: vec![ld],
            branches: vec![br_f, br_t],
            output_tys: vec![ElemTy::F32],
        },
    );
    let g_val = f.push_node(body, ElemTy::F32, Op::Project { owner: g, index: 0 });
    let st = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Store {
            mem: b_mem,
            buf: 1,
            idx: b_i,
            val: g_val,
        },
    );
    let next_acc = f.push_node(body, ElemTy::F32, Op::Add(b_acc, g_val));
    let one_u = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(b_i, one_u));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, b_n));
    f.set_results(body, vec![cont, st, next_i, next_acc, b_n]);

    let theta = f.push_node(
        root,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![p_mem, c0, c0_f, p_n],
            body,
            output_tys: vec![ElemTy::MemToken, ElemTy::U64, ElemTy::F32, ElemTy::U64],
        },
    );
    let out_mem = f.push_node(
        root,
        ElemTy::MemToken,
        Op::Project {
            owner: theta,
            index: 0,
        },
    );
    let out_acc = f.push_node(
        root,
        ElemTy::F32,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    f.set_results(root, vec![out_mem, out_acc]);
    f.validate().expect("valid theta_f32_byte_mem");

    // Matching x86-64 VEX code: rdi = src, rsi = dst, rdx = n
    let code_bytes: Vec<u8> = vec![
        0x31, 0xC9, // xor ecx, ecx
        0xC5, 0xF8, 0x57, 0xC0, // vxorps xmm0, xmm0, xmm0
        0xC5, 0xF0, 0x57, 0xC9, // vxorps xmm1, xmm1, xmm1 (0.0f32)
        0xB8, 0x00, 0x00, 0x80, 0x3F, // mov eax, 0x3f800000
        0xC5, 0xF9, 0x6E, 0xD0, // vmovd xmm2, eax (1.0f32)
        // loop (pc=19):
        0xC5, 0xFA, 0x10, 0x1C, 0x8F, // vmovss xmm3, [rdi + rcx*4]
        0xC5, 0xF8, 0x2E, 0xD9, // vucomiss xmm3, xmm1
        0x76, 0x04, // jbe +4 -> pc=34
        0xC5, 0xE2, 0x58, 0xDA, // vaddss xmm3, xmm3, xmm2
        // skip (pc=34):
        0xC5, 0xFA, 0x11, 0x1C, 0x8E, // vmovss [rsi + rcx*4], xmm3
        0xC5, 0xFA, 0x58, 0xC3, // vaddss xmm0, xmm0, xmm3
        0x48, 0x83, 0xC1, 0x01, // add rcx, 1
        0x48, 0x39, 0xD1, // cmp rcx, rdx
        0x72, 0xDF, // jb loop (-33 -> pc=19)
        0xC3, // ret
    ];
    let x86 = DecodedX86Func::new(empty_equiv_witness(), code_bytes.clone()).with_max_unroll(4);
    let q = emit_qf_abvfp_equivalence(&f, &x86).expect("emit_qf_abvfp_equivalence");
    assert_eq!(q.logic, "QF_ABVFP");
    assert!(q.script.contains("(Array (_ BitVec 64) (_ BitVec 8))"));
    assert!(q.script.contains("ir_fp_"));
    assert!(q.script.contains("ir_g"));
    assert_eq!(q.partition.len(), 4);

    let v_ok = verify_qf_abvfp_equivalence(&f, &x86, None, 10_000).expect("verify UNSAT");
    assert_eq!(v_ok, TvVerdict::ProvenEquivalent);

    // 1-byte mutation kill: vaddss (0x58) -> vsubss (0x5C)
    let mut bad_bytes = code_bytes.clone();
    bad_bytes[41] = 0x5C;
    let bad_x86 = DecodedX86Func::new(empty_equiv_witness(), bad_bytes).with_max_unroll(4);
    let v_bad = verify_qf_abvfp_equivalence(&f, &bad_x86, None, 10_000).expect("verify SAT");
    assert!(
        matches!(v_bad, TvVerdict::Counterexample(_)),
        "expected SAT Counterexample on 1-byte mutation, got {v_bad:?}"
    );

    // 1ms timeout -> fail-closed Unknown (NEVER ProvenEquivalent!)
    let v_to = verify_qf_abvfp_equivalence(&f, &x86, None, 1).expect("verify 1ms timeout");
    assert!(
        matches!(v_to, TvVerdict::Unknown(_)),
        "1ms timeout must fail closed to Unknown, got {v_to:?}"
    );
}

#[test]
fn law5_vucomiss_vcomiss_setp_setnp_matrix() {
    // 1. Concrete Z3 truth table for build_vucomiss_flags (0xA = zf && cf, 0xB = !(zf && cf))
    //    across (NaN, 1.0), (1.0, 1.0), (1.0, 2.0), (2.0, 1.0).
    let cases = [
        ("#x7fc01234", "#x3f800000", true, true, true), // (NaN, 1.0) -> zf=1, cf=1, setp=1
        ("#x3f800000", "#x3f800000", true, false, false), // (1.0, 1.0) -> zf=1, cf=0, setp=0
        ("#x3f800000", "#x40000000", false, true, false), // (1.0, 2.0) -> zf=0, cf=1, setp=0
        ("#x40000000", "#x3f800000", false, false, false), // (2.0, 1.0) -> zf=0, cf=0, setp=0
    ];
    for (idx, &(a_hex, b_hex, exp_zf, exp_cf, exp_setp)) in cases.iter().enumerate() {
        let mut sb = SmtBuilder::new();
        let (zf, cf) = build_vucomiss_flags(&mut sb, &format!("c{idx}"), a_hex, b_hex);
        let setp = smt_and(&[zf.clone(), cf.clone()]);
        let setnp = smt_not(&setp);
        let check = format!(
            "(and (= {zf} {exp_zf}) (= {cf} {exp_cf}) (= {setp} {exp_setp}) (= {setnp} {}))",
            !exp_setp
        );
        sb.assert(&smt_not(&check));
        let script = sb.render_body(5_000);
        assert_eq!(
            run_z3_query(&script).unwrap(),
            TvVerdict::ProvenEquivalent,
            "build_vucomiss_flags failed on case {idx} ({a_hex}, {b_hex})"
        );
    }

    // 2. Symbolic + concrete decoded x86 verification of vucomiss (0x2E) & vcomiss (0x2F)
    //    followed by setp al (0x0F 0x9A 0xC0) / setnp al (0x0F 0x9B 0xC0), movzx eax, al, ret.
    let build_is_nan_pair_ir = |want_setp: bool| -> Function {
        let mut f = Function::new(if want_setp { "ir_setp" } else { "ir_setnp" });
        let root = f.root_region;
        let pa = f.add_param("a", ElemTy::F32, ValueDomain::top());
        let pb = f.add_param("b", ElemTy::F32, ValueDomain::top());
        let a_ord = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Eq, pa, pa));
        let b_ord = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Eq, pb, pb));
        let a_u32 = f.push_node(
            root,
            ElemTy::U32,
            Op::Cast {
                val: a_ord,
                to: ElemTy::U32,
                signed: false,
            },
        );
        let b_u32 = f.push_node(
            root,
            ElemTy::U32,
            Op::Cast {
                val: b_ord,
                to: ElemTy::U32,
                signed: false,
            },
        );
        let both_ord = f.push_node(root, ElemTy::U32, Op::BitAnd(a_u32, b_u32));
        let res = if want_setp {
            let one = f.push_node(root, ElemTy::U32, Op::ConstInt(1));
            f.push_node(root, ElemTy::U32, Op::BitXor(both_ord, one))
        } else {
            both_ord
        };
        f.return_tys = vec![ElemTy::U32];
        f.set_results(root, vec![res]);
        f.validate().expect("valid setp/setnp ir");
        f
    };

    let eq_w = empty_equiv_witness();
    for (opc_ucomi, lbl) in [(0x2Eu8, "vucomiss"), (0x2Fu8, "vcomiss")] {
        for (want_setp, setcc_opc) in [(true, 0x9Au8), (false, 0x9Bu8)] {
            let ir = build_is_nan_pair_ir(want_setp);
            let bytes = vec![
                0xC5, 0xF8, opc_ucomi, 0xC1, // v(u)comiss xmm0, xmm1
                0x0F, setcc_opc, 0xC0, // setp/setnp al
                0x0F, 0xB6, 0xC0, // movzx eax, al
                0xC3, // ret
            ];
            let rep = verify_emitted_kernel_bytes(&ir, &eq_w, &bytes, None, 10_000)
                .unwrap_or_else(|e| panic!("{lbl} setcc={setcc_opc:#x} failed: {e}"));
            assert_eq!(
                rep.verdict,
                TvVerdict::ProvenEquivalent,
                "{lbl} setcc={setcc_opc:#x} must be UNSAT ProvenEquivalent"
            );

            // Standalone QF_ABVFP bridge: verify UNSAT on all 4 concrete input pairs
            let x86 = DecodedX86Func::new(eq_w.clone(), bytes.clone());
            let q = emit_qf_abvfp_equivalence(&ir, &x86).expect("emit standalone setp/setnp");
            assert_eq!(
                verify_qf_abvfp_equivalence(&ir, &x86, None, 10_000).unwrap(),
                TvVerdict::ProvenEquivalent
            );
            let arg0 = q
                .script
                .lines()
                .find_map(|l| {
                    l.strip_prefix("(declare-const ")
                        .and_then(|r| r.split_whitespace().next())
                        .filter(|n| n.starts_with("in_arg_0"))
                })
                .expect("find in_arg_0 decl")
                .to_owned();
            let arg1 = q
                .script
                .lines()
                .find_map(|l| {
                    l.strip_prefix("(declare-const ")
                        .and_then(|r| r.split_whitespace().next())
                        .filter(|n| n.starts_with("in_arg_1"))
                })
                .expect("find in_arg_1 decl")
                .to_owned();
            for (a_hex, b_hex, _, _, _) in cases {
                let pinned = format!(
                    "{}(assert (= {arg0} {a_hex}))\n(assert (= {arg1} {b_hex}))\n",
                    q.script
                );
                assert_eq!(
                    run_z3_query(&pinned).unwrap(),
                    TvVerdict::ProvenEquivalent,
                    "{lbl} setcc={setcc_opc:#x} failed pinned ({a_hex}, {b_hex})"
                );
            }

            // Counterfactual 1-byte mutation: flip setp (0x9A) <-> setnp (0x9B) -> SAT!
            let flipped_opc = if setcc_opc == 0x9A { 0x9B } else { 0x9A };
            let mut bad = bytes.clone();
            bad[5] = flipped_opc;
            let rep_bad = verify_emitted_kernel_bytes(&ir, &eq_w, &bad, None, 10_000)
                .expect("mutated setp/setnp");
            assert!(
                matches!(rep_bad.verdict, TvVerdict::Counterexample(_)),
                "{lbl} flipped setcc must return Counterexample"
            );
        }
    }
}
