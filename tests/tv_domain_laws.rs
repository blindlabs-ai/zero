#![forbid(unsafe_code)]

//! Domain 2 (`tv`): Fuzz campaigns, KS-1 U64 TV, Wave-5 real-byte kernels,
//! online ELF bisimulation, step bisim, EVEX AVX-512 TV, and knockouts (44 tests).

#[path = "common/buf.rs"]
mod buf;
#[path = "common/rng.rs"]
mod rng;
#[path = "common/sgemm.rs"]
mod sgemm;

#[path = "tv_domain/evex_laws.rs"]
mod evex_laws;
#[path = "tv_domain/helpers.rs"]
mod helpers;
#[path = "tv_domain/lowering_knockouts.rs"]
mod lowering_knockouts;
#[path = "tv_domain/online_elf.rs"]
mod online_elf;
#[path = "tv_domain/step_bisim.rs"]
mod step_bisim;

use helpers::{I64, PROF, U64, build_ir, build_src, chk_b, chk_ir, chk_v, flip_sat, mk_fn};
use zero::cli::bench_kernels::{
    BACKWARD_DEQUE_IDX_SRC, BYTE_CMP_CT_SRC, CYCLIC_SLICE_ACC_SRC, IDCT8_1D_COMBINE_SRC,
    RANS_REFILL_BRANCHLESS_SRC, WTX_MASK_XOR8_U32_SRC, ZCC_PAETH_PRED8_SRC, ZCC_ZIGZAG_U8_8_SRC,
};
use zero::ir::{Op, ValueDomain};
use zero::tv::fuzz_rvsdg::{FuzzFamily, SplitMix64, generate_fuzz_cases};
use zero::tv::{SmtBuilder, Z3ProofScope, run_fuzz_tv_campaign};

const TRAIN_SEED: u64 = 0x5452_4149_4E5F_3035;

#[test]
fn generator_is_deterministic_and_covers_all_four_families() {
    let a = generate_fuzz_cases(TRAIN_SEED, 16);
    let b = generate_fuzz_cases(TRAIN_SEED, 16);
    let c = generate_fuzz_cases(TRAIN_SEED ^ 1, 16);
    assert_eq!(a.len(), 16);
    for (x, y) in a.iter().zip(&b) {
        assert_eq!((&x.func, &x.scalar_args), (&y.func, &y.scalar_args));
    }
    assert!(a.iter().zip(&c).any(|(x, y)| x.func != y.func));
    use FuzzFamily::*;
    for fam in [MixedScalar, NestedGamma, BoundedTheta, HighPressureSpill] {
        assert!(a.iter().any(|g| g.family == fam));
    }
    for g in &a {
        g.func.validate().unwrap();
    }
}

#[test]
fn train_seed_campaign_has_zero_sound_outliers() {
    let r = run_fuzz_tv_campaign(TRAIN_SEED, 32, PROF);
    let hdr = (r.seed, r.generated, r.sound_outliers, r.z3_decode_errors);
    assert_eq!(hdr, (TRAIN_SEED, 32, 0, 0));
    assert!(r.tcb_verified > 0 && r.z3_unsat > 0 && r.exec_parity_ok > 0);
    let pre = r.rejected_fail_closed - (r.compiled_ok - r.tcb_verified);
    assert_eq!(
        (r.compiled_ok + pre, r.tcb_verified + r.rejected_fail_closed),
        (32, 32)
    );
    let pfx = format!("zero_tv_fuzz_{}_", std::process::id());
    let dir = std::fs::read_dir(std::env::temp_dir()).ok();
    let leaked = dir.map_or(0, |d| {
        d.filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().starts_with(&pfx))
            .count()
    });
    assert_eq!(leaked, 0);
}

#[test]
fn ks1_smt2_assert_value_domain_u64_sat_and_counterfactual_unsat() {
    let nat = U64.natural_domain();
    assert_eq!(nat, ValueDomain::range(0, i128::from(u64::MAX)));
    let hi = ValueDomain::range(0, (1i128 << 63) + 7);
    let lo = ValueDomain::range(10, i128::from(u64::MAX));
    let cg = ValueDomain::congruent(0, i128::from(u64::MAX), 4, 3);
    let q = |d: ValueDomain, h: &str| {
        let mut b = SmtBuilder::new();
        let x = b.declare_bv("x", 64);
        b.assert_value_domain(&x, U64, d);
        b.assert(&format!("(= {x} {h})"));
        b.check_sat().unwrap()
    };
    let mx = "#xffffffffffffffff";
    let h7 = "#x8000000000000007";
    let h6 = "#x8000000000000006";
    let h9 = "#x0000000000000009";
    for (d, h, sat, lbl) in [
        (nat, mx, true, "max"),
        (nat, h7, true, "hi7"),
        (hi, h7, true, "hi incl"),
        (hi, mx, false, "hi oob"),
        (lo, mx, true, "lo incl"),
        (lo, h9, false, "lo oob"),
        (cg, mx, true, "cg max"),
        (cg, h7, true, "cg 3m4"),
        (cg, h6, false, "cg 2m4"),
    ] {
        chk_v(&q(d, h), sat, lbl);
    }
    assert_ne!(q(nat, mx), q(hi, mx));
}

#[test]
fn ks1_smt2_signed_i64_domain_and_congruence() {
    let dom = ValueDomain::congruent(-100, 100, 4, 3);
    for (h, sat) in [("#xffffffffffffffff", true), ("#x0000000000000067", false)] {
        let mut b = SmtBuilder::new();
        let x = b.declare_bv("x", 64);
        b.assert_value_domain(&x, I64, dom);
        b.assert(&format!("(= {x} {h})"));
        chk_v(&b.check_sat().unwrap(), sat, h);
    }
}

#[test]
fn ks1_ir_refinement_catches_signed_shr_bug_on_full_u64_high_bit() {
    let mk = |shr: bool| {
        let d = U64.natural_domain();
        mk_fn("u64_shift_check", &[("x", U64, d)], U64, |b, p| {
            let c1 = b.ci(U64, 1);
            b.op(
                U64,
                if shr {
                    Op::Shr(p[0], c1)
                } else {
                    Op::Ushr(p[0], c1)
                },
            )
        })
    };
    let (src, ok, bad) = (mk(false), mk(false), mk(true));
    chk_ir(&src, &ok, false);
    chk_ir(&src, &bad, true);
}

#[test]
fn ks1_fuzz_generator_emits_unmasked_high_bit_u64_values_and_full_domains() {
    let mut rng = SplitMix64::new(0xCF90_B967_C1A5_5C33);
    let (mut hi, mut mx, mut b63, mut v7) = (0usize, false, false, false);
    for _ in 0..256 {
        let v = rng.gen_arg_for_ty(U64) as u64;
        hi += usize::from((v >> 63) != 0);
        mx |= v == u64::MAX;
        b63 |= v == (1u64 << 63);
        v7 |= v == 0x8000_0000_0000_0007;
    }
    assert!(hi > 0 && mx && b63 && v7);
    let (mut saw, mut chi) = (false, 0usize);
    for c in generate_fuzz_cases(0xCF90_B967_C1A5_5C33, 64) {
        for (i, p) in c.func.params.iter().enumerate() {
            if p.ty == U64 {
                assert_eq!(p.domain, U64.natural_domain());
                saw = true;
                let g = c.scalar_args.get(i).copied().unwrap_or(0) as u64;
                chi += usize::from(g >= (1 << 63));
            }
        }
    }
    assert!(saw && chi > 0);
}

#[test]
fn all_eight_benchmark_kernels_prove_real_byte_qf_bv_unsat_with_honest_scope() {
    for (_n, src, bnd) in [
        ("rans", RANS_REFILL_BRANCHLESS_SRC, false),
        ("cmp", BYTE_CMP_CT_SRC, false),
        ("zz", ZCC_ZIGZAG_U8_8_SRC, false),
        ("paeth", ZCC_PAETH_PRED8_SRC, false),
        ("deque", BACKWARD_DEQUE_IDX_SRC, false),
        ("idct", IDCT8_1D_COMBINE_SRC, false),
        ("wtx", WTX_MASK_XOR8_U32_SRC, false),
        ("cyc", CYCLIC_SLICE_ACC_SRC, true),
    ] {
        let (_, b) = build_src(src);
        assert_eq!(b.opt.reg_map.spills, 0);
        let r = chk_b(&b, false);
        if bnd {
            assert!(
                matches!(r.proof_scope, Z3ProofScope::BoundedQFBV { max_unroll } if max_unroll > 0)
            );
        } else {
            assert_eq!(r.proof_scope, Z3ProofScope::UniversalQFBV);
        }
    }
}

#[test]
fn cold_spill_rsp_frame_proves_unsat_and_stack_slot_flip_is_sat() {
    let top = ValueDomain::top();
    let f = mk_fn(
        "cold_spill_20",
        &[("a", I64, top), ("b", I64, top)],
        I64,
        |b, p| {
            let mut live = Vec::new();
            for k in 0..20i64 {
                let (c, m) = (b.ci(I64, k * 37 + 11), b.ci(I64, 2 * k + 3));
                let x = b.op(I64, Op::BitXor(p[(k & 1) as usize], c));
                live.push(b.op(I64, Op::Mul(x, m)));
            }
            let mut acc = live[19];
            for k in (0..19).rev() {
                let op = if k % 2 == 0 {
                    Op::Add(acc, live[k])
                } else {
                    Op::Sub(acc, live[k])
                };
                acc = b.op(I64, op);
            }
            acc
        },
    );
    let b = build_ir(&f, None);
    assert_eq!((b.opt.reg_map.spills, b.opt.reg_map.hot_spills), (0, 0));
    assert_eq!(chk_b(&b, false).proof_scope, Z3ProofScope::UniversalQFBV);

    let mut clique_src = String::from(
        "pub fn clique16_spill(xs: &mut [u64], k: u64) -> u64 {\n    if xs.len() >= 17 {\n",
    );
    for i in 0..16usize {
        clique_src.push_str(&format!(
            "        let v{i} = xs[{i}].wrapping_add(k ^ {});\n",
            (i as u64) * 0x13 + 7
        ));
    }
    clique_src.push_str("        xs[16] = v0 ^ v15;\n        let mut acc = v0;\n");
    for i in 1..16usize {
        clique_src.push_str(&format!(
            "        acc = (acc.wrapping_add(v{i} ^ {})).wrapping_add(v{i} ^ (acc << 1));\n",
            (i as u64) * 17 + 3
        ));
    }
    clique_src.push_str("        acc\n    } else {\n        0\n    }\n}\n");
    let (_, cb_built) = build_src(&clique_src);
    let rm = &cb_built.opt.reg_map;
    assert!(rm.spills > 0 && rm.hot_spills == 0 && rm.frame_bytes % 16 == 0);
    let cb = &cb_built.compiled.code_bytes;
    let is_sp = |w: &[u8]| {
        (0x48..=0x4F).contains(&w[0])
            && matches!(w[1], 0x89 | 0x8B)
            && (w[2] & 0xC7) == 0x44
            && w[3] == 0x24
    };
    let sites: Vec<_> = cb
        .windows(5)
        .enumerate()
        .filter(|(_, w)| is_sp(w))
        .map(|(i, w)| (i + 4, w[1] == 0x8B))
        .collect();
    assert!(sites.iter().any(|s| s.1) && sites.iter().any(|s| !s.1));
    assert_eq!(
        chk_b(&cb_built, false).proof_scope,
        Z3ProofScope::UniversalQFBV
    );
    let loads: Vec<_> = sites
        .iter()
        .filter(|s| s.1)
        .map(|&(p, _)| (p, 0x08u8))
        .collect();
    flip_sat("clique16_spill", &cb_built, &loads);
}

#[test]
fn strip_mined_slice_loop_proves_unsat() {
    let f = zero::fe::parse_rust_module(CYCLIC_SLICE_ACC_SRC)
        .unwrap()
        .functions[0]
        .clone();
    let b = build_ir(&f, Some(8));
    assert!(matches!(
        chk_b(&b, false).proof_scope,
        Z3ProofScope::BoundedQFBV { .. }
    ));
}

#[test]
fn one_bit_flips_in_rex_vex_and_branch_bytes_are_sat() {
    let (_, rans) = build_src(RANS_REFILL_BRANCHLESS_SRC);
    let alu = [
        0x01, 0x09, 0x21, 0x29, 0x31, 0x89, 0x03, 0x0B, 0x23, 0x2B, 0x33,
    ];
    let rc = &rans.compiled.code_bytes;
    let rex: Vec<_> = rc
        .windows(3)
        .enumerate()
        .filter(|(_, w)| (0x40..=0x4F).contains(&w[0]) && alu.contains(&w[1]) && w[2] >= 0xC0)
        .map(|(i, _)| (i, 0x04u8))
        .collect();
    flip_sat("rans REX.R", &rans, &rex);
    let (_, paeth) = build_src(ZCC_PAETH_PRED8_SRC);
    let cb = &paeth.compiled.code_bytes;
    let vex: Vec<_> = cb
        .iter()
        .enumerate()
        .filter(|&(i, &x)| x == 0xC4 && i + 2 < cb.len())
        .map(|(i, _)| (i + 1, 0x80u8))
        .collect();
    flip_sat("paeth VEX.R", &paeth, &vex);
    let (_, cyc) = build_src(CYCLIC_SLICE_ACC_SRC);
    let cc = &cyc.compiled.code_bytes;
    let jcc: Vec<_> = cc
        .windows(2)
        .enumerate()
        .filter(|(_, w)| w[0] == 0x0F && (0x80..=0x8F).contains(&w[1]))
        .map(|(i, _)| (i + 1, 0x01u8))
        .collect();
    flip_sat("cyclic Jcc", &cyc, &jcc);
}

#[test]
fn cyclic_slice_acc_five_way_differential_bisection_budget_0_vs_2000() {
    let orig = zero::fe::parse_rust_module(CYCLIC_SLICE_ACC_SRC)
        .unwrap()
        .functions[0]
        .clone();
    let built = build_ir(&orig, None);
    let opt = &built.opt.optimized.func;
    let witness_xs = vec![0i64; 9];
    let witness_n = 0xc834_f414_dc07_6571u64 as i64;
    let mut b_orig = vec![witness_xs.clone()];
    let mut b_opt = vec![witness_xs.clone()];
    let orig_eval = orig.eval(&[witness_n], &mut b_orig).unwrap();
    let opt_eval = opt.eval(&[witness_n], &mut b_opt).unwrap();
    let low = zero::asm::select_function(
        opt,
        Some(&built.opt.witness),
        Some(&built.opt.reg_map),
        PROF,
    )
    .unwrap();
    let spec = zero::asm::ExecSpec {
        scalar_args: vec![witness_n],
        buf_inputs: vec![vec![0u8; 9 * 8]],
        ..Default::default()
    };
    let exe = zero::asm::compile_x86_64_exec(&low, &spec).unwrap();
    let (stdout, _) = zero::cli::run_elf_exec_atomic("cyc_bisect", &exe.elf_bytes).unwrap();
    let live_exec = i64::from_le_bytes(stdout[..8].try_into().unwrap());
    let rep_2000 = zero::tv::x86_decode::verify_emitted_kernel_bytes_with_probe_budget(
        opt,
        &built.compiled.witness,
        &built.compiled.code_bytes,
        None,
        20_000,
        Some(2_000),
    )
    .unwrap();
    let rep_0 = zero::tv::x86_decode::verify_emitted_kernel_bytes_with_probe_budget(
        opt,
        &built.compiled.witness,
        &built.compiled.code_bytes,
        None,
        20_000,
        Some(0),
    )
    .unwrap();
    eprintln!(
        "5WAY: orig={orig_eval:?} opt={opt_eval:?} live_exec={live_exec} b2000=({:?}, insns={}, unrolls={}) b0=({:?}, insns={}, unrolls={})",
        match &rep_2000.verdict {
            zero::tv::TvVerdict::ProvenEquivalent => "ProvenEquivalent".to_string(),
            zero::tv::TvVerdict::Unknown(s) => format!("Unknown({s})"),
            zero::tv::TvVerdict::Counterexample(m) => format!("Counterexample(len={})", m.len()),
        },
        rep_2000.decoded_insns,
        rep_2000.loop_unrolls,
        match &rep_0.verdict {
            zero::tv::TvVerdict::ProvenEquivalent => "ProvenEquivalent".to_string(),
            zero::tv::TvVerdict::Unknown(s) => format!("Unknown({s})"),
            zero::tv::TvVerdict::Counterexample(m) => format!("Counterexample(len={})", m.len()),
        },
        rep_0.decoded_insns,
        rep_0.loop_unrolls,
    );
    assert_eq!(orig_eval, vec![9]);
    assert_eq!(opt_eval, vec![9]);
    assert_eq!(live_exec, 9);
    assert_eq!(rep_2000.verdict, zero::tv::TvVerdict::ProvenEquivalent);
    assert_eq!(rep_0.verdict, zero::tv::TvVerdict::ProvenEquivalent);

    // Counterfactual 1-byte Jcc mutation must return Counterexample under BOTH budgets.
    let mut bad_bytes = built.compiled.code_bytes.clone();
    let jcc_pos = bad_bytes
        .windows(2)
        .position(|w| w[0] == 0x0F && (0x80..=0x8F).contains(&w[1]))
        .expect("jcc opcode");
    bad_bytes[jcc_pos + 1] ^= 0x01;
    let bad_2000 = zero::tv::x86_decode::verify_emitted_kernel_bytes_with_probe_budget(
        opt,
        &built.compiled.witness,
        &bad_bytes,
        None,
        20_000,
        Some(2_000),
    )
    .unwrap();
    let bad_0 = zero::tv::x86_decode::verify_emitted_kernel_bytes_with_probe_budget(
        opt,
        &built.compiled.witness,
        &bad_bytes,
        None,
        20_000,
        Some(0),
    )
    .unwrap();
    assert!(
        matches!(bad_2000.verdict, zero::tv::TvVerdict::Counterexample(ref m) if !m.is_empty()),
        "expected SAT under budget=2000, got {:?}",
        bad_2000.verdict
    );
    assert!(
        matches!(bad_0.verdict, zero::tv::TvVerdict::Counterexample(ref m) if !m.is_empty()),
        "expected SAT under budget=0, got {:?}",
        bad_0.verdict
    );
}
