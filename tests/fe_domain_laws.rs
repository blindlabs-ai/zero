#![forbid(unsafe_code)]

//! Domain 3 (`fe`): KS-2 MIR soundness, W6/W7 FE laws, SOMA/percolation/resolve,
//! MIR purity/E6 sentinels/const eval, and loop-norm/narrow/head-mass laws (52 tests).

#[path = "common/rng.rs"]
mod rng;
#[path = "common/workspace.rs"]
mod workspace;

#[path = "fe_domain/helpers.rs"]
mod helpers;
#[path = "fe_domain/loop_narrow_head.rs"]
mod loop_narrow_head;
#[path = "fe_domain/mir_sentinel_const.rs"]
mod mir_sentinel_const;
#[path = "fe_domain/soma_percolation.rs"]
mod soma_percolation;

use std::path::PathBuf;

use helpers::{
    cmir, cmirp, count_ops, effect_density_permille, ev, eval_entry_domains, find_fn, pmir, pmirp,
    prp, splitmix64, top_safety_witness, unguarded_ops, verify_mir_barrier, workspace_root,
};
use zero::audit::{CatalyzeOptions, catalyze_source};
use zero::fe::{
    compile_crate_via_rustc_mir, parse_domain_annotations, parse_rust_fn_permissive,
    parse_rust_kernel, parse_rust_module,
};
use zero::ir::{
    ArchProfile, DangerSignal, ElemTy, Function, ObligationKind, Op, ProofTier, RegionKind,
    RvsdgModule, ValueDomain,
};
use zero::opt::prove_and_optimize;
use zero::tcb::check_safety;

fn find_reg_crate(name: &str) -> Option<PathBuf> {
    let home = std::env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cargo")))?;
    let rd = std::fs::read_dir(home.join("registry").join("src")).ok()?;
    rd.flatten()
        .map(|e| e.path().join(name))
        .find(|p| p.is_dir())
}

#[test]
fn ks2_mir_host_effect_top_rejects_oob_div0_overflow_and_certifies_mir_barrier_tier() {
    let oob_m = "fn ks2_opt_oob(_1: &[u64; 4]) -> u64 { let mut _0: u64; let mut _2: std::option::Option<u64>; let mut _3: u64; bb0: { _2 = external_opt() -> [return: bb1, unwind continue]; } bb1: { _3 = copy ((_2 as Some).0: u64); _0 = copy (*_1)[_3]; return; } }";
    let div_m = "fn ks2_opt_div0() -> u64 { let mut _0: u64; let mut _2: std::option::Option<u64>; let mut _3: u64; bb0: { _2 = external_opt() -> [return: bb1, unwind continue]; } bb1: { _3 = copy ((_2 as Some).0: u64); _0 = Div(const 100_u64, copy _3); return; } }";
    let ov_m = "fn ks2_i64_add_ov_and_opaque(_1: i64, _2: i64) -> i64 { let mut _0: i64; let mut _3: (i64, bool); let mut _4: bool; let mut _5: i64; let mut _6: usize; bb0: { _3 = AddWithOverflow(copy _1, copy _2); assert(!move (_3.1: bool), \"attempt to compute `i64 + i64`, which would overflow\") -> [success: bb1, unwind continue]; } bb1: { _5 = const OPAQUE_CONST::VAL; _6 = PtrMetadata(copy _1); _0 = Add(copy (_3.0: i64), copy _5); return; } }";
    for (src, kind) in [(oob_m, 0u8), (div_m, 1), (ov_m, 2)] {
        let m = pmirp(src).unwrap();
        m.validate().unwrap();
        let f = &m.functions[0];
        assert!(effect_density_permille(f) > 0);
        let r = check_safety(&m, &top_safety_witness(f));
        let ok = match kind {
            0 => matches!(r, Err(DangerSignal::FaultOob { .. })),
            1 => matches!(r, Err(DangerSignal::FaultDiv0 { .. })),
            _ => matches!(r, Err(DangerSignal::FaultOverflow { .. })),
        };
        assert!(ok);
    }
    let bad_s =
        "pub fn ks2_bad_opaque(xs:&[u64])->u64{let v=ext_val(xs) as usize;xs[v]+(100/(v as u64))}";
    let good_s = "pub fn ks2_good_opaque(xs:&[u64])->u64{let v=ext_val(xs) as usize;if v<xs.len()&&v!=0{xs[v].wrapping_add(100/(v as u64))}else{0}}";
    let opts = CatalyzeOptions::self_audit();
    let bad = catalyze_source("ks2_bad.rs", bad_s, &opts);
    let good = catalyze_source("ks2_good.rs", good_s, &opts);
    assert!(bad.censored_fns == 1 && bad.tcb_compiled_fns == 0);
    assert!(good.censored_fns == 0 && good.tcb_compiled_fns == 1);
    assert!(good.obligations_checked > 0 && good.effect_density_permille > 0);
    let c = &good.certs[0];
    let mb = ProofTier::MirBarrierSafety;
    assert!(c.proof_tier == mb && c.trust_boundary.proof_tier == mb);
    assert!(c.proof_tier != ProofTier::BitExactQFBV && c.host_effects > 0);
    assert!(c.effect_density_permille > 0 && c.obligations_checked > 0);
    let rsrc = "#[inline(never)] fn external_opt()->Option<u64>{let p=std::process::id();if p==0{None}else{Some(u64::from(p))}} pub fn ks2_rustc_mir_guarded_opt(xs:&[u64])->u64{let v=match external_opt(){Some(x)=>x,None=>1};if(v as usize)<xs.len()&&v!=0{xs[v as usize].wrapping_add(100/v)}else{0}}";
    let mm = cmirp("ks2_rustc_mir", rsrc);
    let mf = find_fn(&mm, "ks2_rustc_mir_guarded_opt");
    assert!(effect_density_permille(mf) > 0);
    verify_mir_barrier(mf, opts.arch);
}

#[test]
fn ks2_bufptr_into_host_effect_passes_def_init_and_unguarded_fails_oob() {
    let safe_s = "fn safe_host_with_slice(xs:&[u8])->u8{let v=ext_val(xs) as usize;if v<xs.len(){xs[v]}else{0}}";
    let sf = prp(safe_s);
    let has_bp = sf.nodes.iter().any(|n| {
        matches!(&n.op, Op::HostEffect { args, .. }
            if args.iter().any(|&a| matches!(sf.nodes[a].op, Op::BufPtr(0))))
    });
    assert!(has_bp);
    let arch = ArchProfile::X86_64Avx2;
    let opt = zero::opt::prove_and_optimize(&sf, arch).unwrap();
    assert!(opt.reg_map.buf_regs.contains_key(&0));
    for n in &opt.optimized.func.nodes {
        if matches!(n.op, Op::BufPtr(_)) {
            assert!(!opt.reg_map.assignments.contains_key(&n.id));
            assert!(!opt.reg_map.stack_slots.contains_key(&n.id));
        }
    }
    verify_mir_barrier(&sf, arch);
    let bf = prp("fn unsafe_host_with_slice(xs:&[u8])->u8{xs[ext_val(xs) as usize]}");
    let bm = RvsdgModule::single(bf.clone());
    let br = check_safety(&bm, &top_safety_witness(&bf));
    assert!(matches!(br, Err(DangerSignal::FaultOob { .. })));
}

#[test]
fn w6_offline_mir_resolver_t0_t1_all_8_crates() {
    let md = workspace_root().to_path_buf();
    let mut zc = md.parent().unwrap().join("zero-check").join("src");
    if !zc.exists() {
        if let Ok(out) = std::process::Command::new("git")
            .args(["-C", &md.to_string_lossy(), "remote", "get-url", "origin"])
            .output()
        {
            if let Some(orig) = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).parent()
            {
                let cand = orig.join("zero-check").join("src");
                if cand.exists() {
                    zc = cand;
                }
            }
        }
    }
    let mut tgts = vec![
        ("zero", md),
        ("zero-check/src", zc),
        ("wtx", PathBuf::from("/tmp/wtx_repo/wtx")),
    ];
    for nm in [
        "bech32-0.11.1",
        "litemap-0.8.3",
        "toml_datetime-1.1.3+spec-1.1.0",
        "bitcoin_hashes-0.14.101",
        "tar-0.4.46",
    ] {
        if let Some(p) = find_reg_crate(nm) {
            tgts.push((nm, p));
        }
    }
    assert_eq!(tgts.len(), 8);
    for (lbl, path) in &tgts {
        assert!(path.exists());
        let low = compile_crate_via_rustc_mir(path).expect(lbl);
        assert!(!low.is_empty());
    }
}

#[test]
fn w6_array_repeat_literal_static_len_and_chunks_exact() {
    let src = "pub fn array_and_chunks(xs:&[i64])->i64{let r=[7i64;4];let l=[1i64,2,3,4];let mut s=r[0]+l[3];for c in xs.chunks_exact(4){s=s.wrapping_add(c[0]+c[1]+c[2]+c[3]);}for j in 0..xs.len(){s=s.wrapping_add(xs[j]);}s}";
    let f = prp(src);
    f.validate().unwrap();
    assert!(
        f.bufs
            .iter()
            .filter(|b| b.name.starts_with("arr_") && b.static_len == Some(4))
            .count()
            >= 2
    );
    assert!(
        f.bufs
            .iter()
            .any(|b| b.name.starts_with("chunk_") && b.static_len == Some(4))
    );
    let has_ra = f.regions.iter().any(|r| {
        matches!(r.kind, RegionKind::ThetaBody { .. })
            && r.nodes.iter().any(|&id| {
                matches!(f.nodes[id].op, Op::Cmp(_, l, _) if matches!(f.nodes[l].op, Op::RegionArg { .. }))
            })
    });
    assert!(has_ra);
    let fm = prp(
        "pub fn chunks_mut_sum(xs:&mut [i64])->i64{let mut a=0i64;for c in xs.chunks_exact_mut(4){a=a.wrapping_add(c[0]+c[3]);}a}",
    );
    fm.validate().unwrap();
    assert!(
        fm.bufs
            .iter()
            .any(|b| b.name.starts_with("chunk_") && b.static_len == Some(4))
    );
    let ms = "pub fn mir_repeat_and_chunks(xs:&[i64])->i64{let r=[5i64;4];let mut a=r[2];for c in xs.chunks_exact(4){a=a.wrapping_add(c[0]).wrapping_add(c[3]);}a}";
    let mm = cmirp("w6_rc", ms);
    mm.validate().unwrap();
    assert!(
        find_fn(&mm, "mir_repeat_and_chunks")
            .bufs
            .iter()
            .any(|b| b.static_len == Some(4))
    );
}

#[test]
fn w6_nonzero_and_assert_dominating_div_guards_dual_fe() {
    let src = "use std::num::{NonZeroU32,NonZeroUsize}; pub fn nz_param_div(a:u32,d:NonZeroU32)->u32{a/d.get()} pub fn nz_usize_div(a:u64,d:NonZeroUsize)->u64{a/(d.get() as u64)} pub fn nz_unchecked_div(a:u32,x:u32)->u32{let d=unsafe{NonZeroU32::new_unchecked(x)};a/d.get()} pub fn assert_div_rem(a:i64,d:i64)->i64{assert!(d!=0);let q=a/d;assert_ne!(d,0);q.wrapping_add(a%d)}";
    let mm = cmirp("w6_nz", src);
    mm.validate().unwrap();
    for nm in [
        "nz_param_div",
        "nz_usize_div",
        "nz_unchecked_div",
        "assert_div_rem",
    ] {
        let (t, u) = unguarded_ops(find_fn(&mm, nm), false);
        assert!(t >= 1 && u == 0);
    }
    let cases = [
        "pub fn nz_param_div(a:u32,d:NonZeroU32)->u32{a/d.get()}",
        "pub fn nz_usize_div(a:u64,d:NonZeroUsize)->u64{a/(d.get() as u64)}",
        "pub fn nz_unchecked_div(a:u32,x:u32)->u32{let d=unsafe{NonZeroU32::new_unchecked(x)};a/d.get()}",
        "pub fn assert_div_rem(a:i64,d:i64)->i64{assert!(d!=0);let q=a/d;assert_ne!(d,0);q.wrapping_add(a%d)}",
    ];
    let is_sa = |o: &Op| {
        matches!(
            o,
            Op::SafetyAssert {
                kind: ObligationKind::DivZero | ObligationKind::ExplicitAssert,
                ..
            }
        )
    };
    for s in cases {
        let tf = prp(s);
        tf.validate().unwrap();
        let (t, u) = unguarded_ops(&tf, false);
        assert!(t >= 1 && u == 0 && count_ops(&tf, is_sa) >= 1);
    }
    assert!(prp(cases[0]).params[1].domain.lo >= 1);
}

#[test]
fn w6_checked_saturating_wrapping_and_bitmask_shifts_dual_fe() {
    let ms = "pub fn checked_div_shl(a:u32,d:u32,s:u32)->u32{a.checked_div(d).unwrap_or(0).checked_shl(s).unwrap_or(0)} pub fn saturating_u32_u64(a:u32,b:u32,x:u64,y:u64)->u64{let s32=a.saturating_add(b).saturating_sub(1);x.saturating_add(y).wrapping_add(s32 as u64)} pub fn masked_shifts(x:u32,s:u32,y:u64)->u64{let a=x<<(s&31);let b=x.wrapping_shl(s);(a.wrapping_add(b) as u64).wrapping_add(y>>(s&63))}";
    let mm = cmir("w6_ab", ms);
    mm.validate().unwrap();
    let mc = find_fn(&mm, "checked_div_shl");
    assert!(
        unguarded_ops(mc, false).1 == 0 && count_ops(mc, |o| matches!(o, Op::Gamma { .. })) >= 2
    );
    let msat = find_fn(&mm, "saturating_u32_u64");
    let so = ev(msat, &[u32::MAX as i64, 50, u64::MAX as i64, 99]);
    assert_eq!(so[0] as u64, u64::MAX.wrapping_add(u64::from(u32::MAX - 1)));
    let msk = find_fn(&mm, "masked_shifts");
    assert!(count_ops(msk, |o| matches!(o, Op::Shl(..))) >= 2);
    assert!(count_ops(msk, |o| matches!(o, Op::Ushr(..))) >= 1 && unguarded_ops(msk, false).1 == 0);
    let tc = prp("pub fn c_chk(a:u32,d:u32,s:u32)->u32{a.checked_div(d).checked_shl(s)}");
    tc.validate().unwrap();
    assert!(
        count_ops(&tc, |o| matches!(o, Op::Gamma { .. })) >= 2 && unguarded_ops(&tc, false).1 == 0
    );
    let ts = prp(
        "pub fn c_sat(a:u32,b:u32,x:u64,y:u64)->u64{x.saturating_sub(y).wrapping_add(u64::from(a.saturating_add(b)))}",
    );
    ts.validate().unwrap();
    assert_eq!(
        ev(&ts, &[u32::MAX as i64, 10, 5, 99])[0],
        i64::from(u32::MAX)
    );
    let tm = prp(
        "pub fn c_msk(x:u32,s:u32,y:u64)->u64{u64::from((x<<(s&31)).wrapping_add(x.wrapping_shl(s))).wrapping_add(y>>(s&63))}",
    );
    tm.validate().unwrap();
    let is_sb = |o: &Op| {
        matches!(
            o,
            Op::SafetyAssert {
                kind: ObligationKind::ShiftBounds { .. },
                ..
            }
        )
    };
    assert!(unguarded_ops(&tm, false).1 == 0 && count_ops(&tm, is_sb) >= 3);
}

#[test]
fn w6_fail_closed_counterfactuals_never_synthesize_phantom_guards() {
    let src = "pub fn unguarded_hazards(xs:&[i64],i:usize,a:u32,b:u32,s:u32)->u32{let v=xs[i] as u32;let q=v/b;let r=q%b;let sh=r<<s;let bm=sh<<(s&63);bm.wrapping_add(a.get() as u32)}";
    let tf = prp(src);
    tf.validate().unwrap();
    let (tp, up) = unguarded_ops(&tf, false);
    assert!(tp >= 4 && up == tp);
    assert_eq!(count_ops(&tf, |o| matches!(o, Op::SafetyAssert { .. })), 0);
    assert!(count_ops(&tf, |o| matches!(o, Op::BoundsCheck { .. })) >= 1);
    assert!(tf.eval(&[99, 1, 2, 1], &mut [vec![1, 2, 3]]).is_err());
    assert!(tf.eval(&[0, 1, 0, 1], &mut [vec![10, 20, 30]]).is_err());
    assert!(tf.eval(&[0, 1, 2, 32], &mut [vec![10, 20, 30]]).is_err());
}

#[test]
fn w7_domain_annotation_i128_u64_max() {
    let src = "/// @domain x: 0..=18446744073709551615, y: 0..0xFFFF_FFFF_FFFF_FFFF\npub fn wide(x:u64,y:u64)->u64{x^y}";
    let map = parse_domain_annotations(src);
    let d = map.get("wide").unwrap();
    assert_eq!(
        d.get("x").copied(),
        Some(ValueDomain::range(0, u64::MAX as i128))
    );
    assert_eq!(
        d.get("y").copied(),
        Some(ValueDomain::range(0, (u64::MAX - 1) as i128))
    );
}

#[test]
fn w7_mir_opaque_option_and_overflow_never_emit_phantom_zero() {
    let opt_s = "fn opaque_option_div_and_oob(_1: &[u64]) -> u64 { let mut _0: u64; let mut _2: std::option::Option<u64>; let mut _3: u64; let mut _4: u64; let mut _5: u64; bb0: { _2 = external_opt() -> [return: bb1, unwind continue]; } bb1: { _3 = copy ((_2 as Some).0: u64); _4 = copy (*_1)[_3]; _5 = Div(const 100_u64, copy _3); _0 = Add(copy _4, copy _5); return; } }";
    let m = pmirp(opt_s).unwrap();
    m.validate().unwrap();
    let f = &m.functions[0];
    assert!(count_ops(f, |o| matches!(o, Op::HostEffect { .. })) >= 2);
    let err = f.eval(&[0], &mut [vec![7, 8, 9]]);
    assert!(matches!(err, Err(DangerSignal::FaultDiv0 { .. })));
    for reg in &f.regions {
        for &nid in &reg.nodes {
            if let Op::BoundsCheck { idx, .. } = f.nodes[nid].op {
                assert!(matches!(f.nodes[idx].op, Op::HostEffect { .. }));
            }
            if let Op::Div(_, rhs) = f.nodes[nid].op {
                assert!(matches!(f.nodes[rhs].op, Op::HostEffect { .. }));
            }
        }
    }
    let ov_s = "fn mir_i64_add_ov(_1: i64, _2: i64) -> (i64, bool) { let mut _0: (i64, bool); bb0: { _0 = AddWithOverflow(copy _1, copy _2); return; } }\nfn mir_i64_sub_ov(_1: i64, _2: i64) -> (i64, bool) { let mut _0: (i64, bool); bb0: { _0 = SubWithOverflow(copy _1, copy _2); return; } }";
    let om = pmir(ov_s).unwrap();
    om.validate().unwrap();
    let (ao, so) = (&om.functions[0], &om.functions[1]);
    assert_eq!(
        (ev(ao, &[i64::MAX, 1]), ev(ao, &[10, 20])),
        (vec![i64::MIN, 1], vec![30, 0])
    );
    assert_eq!(
        (ev(so, &[i64::MIN, 1]), ev(so, &[20, 10])),
        (vec![i64::MAX, 1], vec![10, 0])
    );
    let rs = "#[inline(never)] fn ext_opt()->Option<u64>{Some(0)} pub fn mir_opaque_option_payload(b:&[u64])->u64{let v=match ext_opt(){Some(x)=>x,None=>1};b[v as usize].wrapping_add(100/v)} pub fn mir_i64_checked_plus(a:i64,b:i64)->i64{a+b}";
    let rm = cmirp("w7_ms", rs);
    rm.validate().unwrap();
    let pf = find_fn(&rm, "mir_i64_checked_plus");
    assert!(pf.eval(&[i64::MAX, 1], &mut []).is_err() && ev(pf, &[10, 20]) == vec![30]);
}

#[test]
fn w7_mir_strict_rejects_and_permissive_emits_host_effect_on_all_fallbacks() {
    let cases = [
        (
            "const_opaque",
            "fn f0() -> i64 { let mut _0: i64; bb0: { _0 = const UNKNOWN_ASSOC::VAL; return; } }",
        ),
        (
            "ptr_metadata",
            "fn f1(_1: i64) -> usize { let mut _0: usize; bb0: { _0 = PtrMetadata(copy _1); return; } }",
        ),
        (
            "tuple_oob",
            "fn f2(_1: i64) -> i64 { let mut _0: i64; let mut _2: (i64,); bb0: { _2 = (copy _1,); _0 = copy (_2.3: i64); return; } }",
        ),
        (
            "tuple_cidx_oob",
            "fn f3(_1: i64) -> i64 { let mut _0: i64; let mut _2: (i64,); bb0: { _2 = (copy _1,); _0 = copy _2[2 of 1]; return; } }",
        ),
        (
            "enum_oob",
            "fn f4(_1: i64) -> i64 { let mut _0: i64; let mut _2: (i64,); bb0: { _2 = Some(copy _1); _0 = copy ((_2 as Some).2: i64); return; } }",
        ),
        (
            "missing_ret",
            "fn f5(_1: i64) -> i64 { let mut _0: i64; bb0: { return; } }",
        ),
        (
            "f32_mul_ov",
            "fn f6(_1: f32, _2: f32) -> (f32, bool) { let mut _0: (f32, bool); bb0: { _0 = MulWithOverflow(copy _1, copy _2); return; } }",
        ),
    ];
    for (lbl, src) in cases {
        assert!(pmir(src).is_err());
        let p = pmirp(src).expect(lbl);
        p.validate().unwrap();
        assert!(count_ops(&p.functions[0], |o| matches!(o, Op::HostEffect { .. })) >= 1);
    }
}

#[test]
fn w7_i64_wrap_free_select_overflow_predicates_bounded_concrete_and_unguarded() {
    let src = "fn mir_i64_add_ov(_1: i64, _2: i64) -> (i64, bool) { let mut _0: (i64, bool); bb0: { _0 = AddWithOverflow(copy _1, copy _2); return; } }\nfn mir_i64_sub_ov(_1: i64, _2: i64) -> (i64, bool) { let mut _0: (i64, bool); bb0: { _0 = SubWithOverflow(copy _1, copy _2); return; } }\nfn mir_i64_add_assert(_1: i64, _2: i64) -> i64 { let mut _0: i64; let mut _3: (i64, bool); bb0: { _3 = AddWithOverflow(copy _1, copy _2); assert(!move (_3.1: bool), \"attempt to compute `i64 + i64`, which would overflow\") -> [success: bb1, unwind continue]; } bb1: { _0 = copy (_3.0: i64); return; } }\nfn mir_i64_sub_assert(_1: i64, _2: i64) -> i64 { let mut _0: i64; let mut _3: (i64, bool); bb0: { _3 = SubWithOverflow(copy _1, copy _2); assert(!move (_3.1: bool), \"attempt to compute `i64 - i64`, which would overflow\") -> [success: bb1, unwind continue]; } bb1: { _0 = copy (_3.0: i64); return; } }";
    let m = pmir(src).unwrap();
    m.validate().unwrap();
    let (ao, so) = (&m.functions[0], &m.functions[1]);
    let (aa, sa) = (&m.functions[2], &m.functions[3]);
    let bnd = ValueDomain::range(-70_000_000_000, 70_000_000_000);
    for f in [ao, so] {
        let reg = &f.regions[f.root_region];
        let (vn, on) = (reg.results[0], reg.results[1]);
        assert!(!f.nodes[vn].checked_overflow);
        assert!(reg.nodes.iter().all(|&id| !f.nodes[id].checked_overflow));
        assert_eq!(
            eval_entry_domains(f, &[bnd, bnd]).domain(on),
            ValueDomain::exact(0)
        );
    }
    assert_eq!(ev(ao, &[i64::MAX, 1]), vec![i64::MIN, 1]);
    assert_eq!(ev(ao, &[i64::MIN, -1]), vec![i64::MAX, 1]);
    assert_eq!(ev(ao, &[i64::MIN, i64::MIN]), vec![0, 1]);
    assert_eq!(ev(ao, &[0, i64::MIN]), vec![i64::MIN, 0]);
    assert_eq!(ev(so, &[0, i64::MIN]), vec![i64::MIN, 1]);
    assert_eq!(ev(so, &[-1, i64::MIN]), vec![i64::MAX, 0]);
    assert_eq!(ev(so, &[i64::MIN, 1]), vec![i64::MAX, 1]);
    assert_eq!(ev(so, &[i64::MAX, -1]), vec![i64::MIN, 1]);
    let full = ElemTy::I64.natural_domain();
    for (ov_f, as_f, args) in [(ao, aa, [i64::MAX, 1]), (so, sa, [0, i64::MIN])] {
        let on = ov_f.regions[ov_f.root_region].results[1];
        assert_eq!(
            eval_entry_domains(ov_f, &[full, full]).domain(on),
            ValueDomain::range(0, 1)
        );
        let st = eval_entry_domains(as_f, &[full, full]);
        let reg = &as_f.regions[as_f.root_region];
        let cond = reg
            .nodes
            .iter()
            .find_map(|&id| match as_f.nodes[id].op {
                Op::SafetyAssert {
                    cond,
                    kind: ObligationKind::IntegerOverflow { .. },
                    ..
                } => Some(cond),
                _ => None,
            })
            .unwrap();
        assert!(st.domain(cond).contains(0) && as_f.eval(&args, &mut []).is_err());
    }
}

#[test]
fn w8_mir_utf8_char_and_string_constants_never_panic_on_byte_slices() {
    let (c4, c2, c3) = ("\u{1D6A9}", "\u{00E9}", "\u{2603}");
    let src = format!(
        "fn c_u1d6a9() -> char {{ let mut _0: char; bb0: {{ _0 = const '{c4}'; return; }} }}\n\
         fn c_a() -> char {{ let mut _0: char; bb0: {{ _0 = const 'A'; return; }} }}\n\
         fn c_u00e9() -> char {{ let mut _0: char; bb0: {{ _0 = const '{c2}'; return; }} }}\n\
         fn c_u2603() -> char {{ let mut _0: char; bb0: {{ _0 = const '{c3}'; return; }} }}\n\
         fn c_cast() -> u32 {{ let mut _0: u32; bb0: {{ _0 = const '{c4}' as u32 (IntToInt); return; }} }}\n\
         fn c_str() -> u32 {{ let mut _0: u32; let mut _1: (char, char); let mut _2: &str; bb0: {{ _2 = const \"{c4} as u32 -> = :,\"; _1 = (const ',', const '{c4}'); _0 = const '\\u{{1D6A9}}' as u32; return; }} }}\n\
         fn c_fb() -> u32 {{ let mut _0: u32; bb0: {{ _0 = const UNKNOWN_CHAR_CONST::VAL; return; }} }}"
    );
    let m = pmirp(&src).unwrap();
    m.validate().unwrap();
    let es = |nm: &str| {
        let out = ev(find_fn(&m, nm), &[]);
        assert_eq!(out.len(), 1);
        out[0]
    };
    let (v4, va, v2, v3) = (es("c_u1d6a9"), es("c_a"), es("c_u00e9"), es("c_u2603"));
    let (vc, ve, vf) = (es("c_cast"), es("c_str"), es("c_fb"));
    assert_eq!(
        (v4, va, v2, v3, vc, ve),
        (0x1D6A9, 0x41, 0x00E9, 0x2603, 0x1D6A9, 0x1D6A9)
    );
    assert!(v4 != va && v4 != vf && va != vf);
    let rsrc = "pub fn r4()->u32{'\\u{1D6A9}' as u32} pub fn ra()->u32{'A' as u32}";
    let rm = cmirp("w8_u8", rsrc);
    rm.validate().unwrap();
    let r4 = ev(find_fn(&rm, "r4"), &[])[0];
    let ra = ev(find_fn(&rm, "ra"), &[])[0];
    assert!(r4 == 0x1D6A9 && ra == 0x41 && r4 != ra);
}

fn tier_a_waist_ref(xs: &[u64], out: &mut [u64], d: u32, sh: u32) -> u64 {
    let mut acc = u64::from(if d != 0 { (sh ^ 0x9E37_79B9) / d } else { sh });
    let mut i = 0usize;
    while i < xs.len() && i < out.len() {
        let v = xs[i];
        let shv = (v << (sh & 63)) ^ (v >> ((sh ^ 7) & 63));
        out[i] = shv ^ (i as u64);
        acc = acc.wrapping_add(out[i]);
        i += 1;
    }
    acc
}

fn assert_waist_invariants(tag: &str, func: &Function) {
    let root = func.root_region;
    for b in 0..func.bufs.len() as u8 {
        let root_lens = func.regions[root]
            .nodes
            .iter()
            .filter(|&&id| matches!(func.nodes[id].op, Op::SliceLen(x) if x == b))
            .count();
        assert!(root_lens <= 1, "{tag}: multiple root SliceLen({b})");
        for (rid, reg) in func.regions.iter().enumerate() {
            if rid != root {
                assert!(
                    !reg.nodes
                        .iter()
                        .any(|&id| matches!(func.nodes[id].op, Op::SliceLen(x) if x == b)),
                    "{tag}: non-root SliceLen({b}) in region {rid}"
                );
            }
        }
    }
    assert!(
        func.regions[root]
            .nodes
            .iter()
            .any(|&id| matches!(func.nodes[id].op, Op::SliceLen(0))),
        "{tag}: missing hoisted root Op::SliceLen(0)"
    );
    assert!(count_ops(func, |o| matches!(o, Op::Theta { .. })) >= 1);
    assert!(count_ops(func, |o| matches!(o, Op::BoundsCheck { .. })) >= 1);
    assert!(count_ops(func, |o| matches!(o, Op::Load { .. })) >= 1);
    assert!(count_ops(func, |o| matches!(o, Op::Store { .. })) >= 1);
    assert!(count_ops(func, |o| matches!(o, Op::Div(..))) >= 1);
    assert!(count_ops(func, |o| matches!(o, Op::Shl(..))) >= 1);
    assert!(
        count_ops(func, |o| matches!(
            o,
            Op::SafetyAssert {
                kind: ObligationKind::ShiftBounds { .. },
                ..
            }
        )) >= 1
    );
    assert_eq!(
        unguarded_ops(func, false).1,
        0,
        "{tag}: unguarded div/shift"
    );
    for (rid, reg) in func.regions.iter().enumerate() {
        for (&op_id, &guard_id) in &reg.proof_guards {
            assert!(
                func.guard_dominates(rid, guard_id, op_id),
                "{tag}: guard {guard_id} does not dominate {op_id} in region {rid}"
            );
            if let (Some(gp), Some(op)) = (
                reg.nodes.iter().position(|&id| id == guard_id),
                reg.nodes.iter().position(|&id| id == op_id),
            ) {
                assert!(gp < op, "{tag}: guard_pos {gp} >= op_pos {op}");
            }
        }
        for &nid in &reg.nodes {
            if matches!(
                func.nodes[nid].op,
                Op::Load { .. } | Op::Store { .. } | Op::Div(..) | Op::Rem(..)
            ) {
                assert!(
                    reg.proof_guards.contains_key(&nid),
                    "{tag}: missing proof_guard for node {nid}"
                );
            }
        }
    }
    let opt = prove_and_optimize(func, ArchProfile::X86_64Avx2).unwrap();
    check_safety(
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.post_fixpoint.witness,
    )
    .unwrap();
}

#[test]
fn v040_fe_waist_equivalence_guards_opt_tcb_eval_and_knockouts() {
    let tier_a_src = r#"
pub fn tier_a_waist_kernel(xs: &[u64], out: &mut [u64], d: u32, sh: u32) -> u64 {
    let mut acc: u64 = (if d != 0 {
        (sh ^ 0x9E37_79B9) / d
    } else {
        sh
    }) as u64;
    let mut i: usize = 0;
    while i < xs.len() && i < out.len() {
        let v = xs[i];
        let shv = (v << (sh & 63)) ^ (v >> ((sh ^ 7) & 63));
        out[i] = shv ^ (i as u64);
        acc = acc.wrapping_add(out[i]);
        i += 1;
    }
    acc
}
"#;
    let kfe_mod = parse_rust_module(tier_a_src).expect("kernel_fe tier_a");
    let mir_mod = cmir("v040_waist_tier_a", tier_a_src);
    kfe_mod.validate().unwrap();
    mir_mod.validate().unwrap();
    let kfe_fn = find_fn(&kfe_mod, "tier_a_waist_kernel");
    let mir_fn = find_fn(&mir_mod, "tier_a_waist_kernel");
    assert_waist_invariants("kernel_fe", kfe_fn);
    assert_waist_invariants("mir_bridge", mir_fn);

    for case in 0..16u64 {
        let mut st = 0x9E37_79B9_7F4A_7C15 ^ case;
        let len = if case == 0 {
            0
        } else {
            ((splitmix64(&mut st) % 11) + 1) as usize
        };
        let mut xs = Vec::with_capacity(len);
        for _ in 0..len {
            xs.push(splitmix64(&mut st));
        }
        let mut out_ref = vec![0i64; len];
        let d = if case % 4 == 0 {
            0
        } else {
            ((splitmix64(&mut st) % 97) + 1) as u32
        };
        let sh = ((splitmix64(&mut st) % 128) as u32) | 64;
        let xs_u64: Vec<u64> = xs.clone();
        let mut ref_u64 = vec![0u64; len];
        let exp = tier_a_waist_ref(&xs_u64, &mut ref_u64, d, sh) as i64;
        for (dst, src) in out_ref.iter_mut().zip(&ref_u64) {
            *dst = *src as i64;
        }
        let mut bufs_kfe = vec![xs.iter().map(|&v| v as i64).collect(), vec![0i64; len]];
        let mut bufs_mir = vec![xs.iter().map(|&v| v as i64).collect(), vec![0i64; len]];
        let args = [d as i64, i64::from(sh)];
        let rk = kfe_fn.eval(&args, &mut bufs_kfe).unwrap();
        let rm = mir_fn.eval(&args, &mut bufs_mir).unwrap();
        assert_eq!(rk, vec![exp], "case {case} kfe ret");
        assert_eq!(rm, vec![exp], "case {case} mir ret");
        assert_eq!(bufs_kfe[1], out_ref, "case {case} kfe out");
        assert_eq!(bufs_mir[1], out_ref, "case {case} mir out");
    }

    let tier_c_kfe = "pub fn tier_c_ext(xs: &[u64]) -> u64 { let v = ext_val(xs) as usize; if v < xs.len() { xs[v] } else { 0 } }";
    assert!(parse_rust_kernel(tier_c_kfe).is_err());
    assert!(parse_rust_module(tier_c_kfe).is_err());
    let perm_kfe = parse_rust_fn_permissive(tier_c_kfe).unwrap();
    perm_kfe.validate().unwrap();
    assert!(count_ops(&perm_kfe, |o| matches!(o, Op::HostEffect { .. })) >= 1);

    let tier_c_mir = "#[inline(never)] fn ext_val(xs: &[u64]) -> u64 { (std::process::id() as u64) ^ (xs.len() as u64) } pub fn tier_c_ext(xs: &[u64]) -> u64 { let v = ext_val(xs) as usize; if v < xs.len() { xs[v] } else { 0 } }";
    assert!(
        zero::fe::compile_source_via_rustc_mir("v040_waist_tier_c_strict", tier_c_mir).is_err()
    );
    let perm_mir = cmirp("v040_waist_tier_c", tier_c_mir);
    perm_mir.validate().unwrap();
    assert!(
        count_ops(find_fn(&perm_mir, "tier_c_ext"), |o| matches!(
            o,
            Op::HostEffect { .. }
        )) >= 1
    );

    let unguarded = parse_rust_module("pub fn bad_div(x: u64, d: u64) -> u64 { x / d }").unwrap();
    let bad_fn = &unguarded.functions[0];
    assert!(matches!(
        check_safety(&unguarded, &top_safety_witness(bad_fn)),
        Err(DangerSignal::FaultDiv0 { .. })
    ));
    let mut stripped = kfe_fn.clone();
    for reg in &mut stripped.regions {
        reg.proof_guards.clear();
    }
    assert!(
        check_safety(
            &RvsdgModule::single(stripped.clone()),
            &top_safety_witness(&stripped)
        )
        .is_err()
    );
}

#[test]
fn law_h11_permissive_buf_ptr_return_preserves_ptr_type() {
    let acc_src = r#"
const ACC_NB: usize = 8;
const STRIPE_LEN: usize = 64;
const SECRET_CONSUME_RATE: usize = 8;

const fn accumulate_512(mut acc: [u64; ACC_NB], _input: &[u8], _input_offset: usize, _secret: &[u8], _secret_offset: usize) -> [u64; ACC_NB] {
    acc
}

#[inline(always)]
const fn accumulate_loop(mut acc: [u64; ACC_NB], input: &[u8], input_offset: usize, secret: &[u8], secret_offset: usize, nb_stripes: usize) -> [u64; ACC_NB] {
    let mut idx = 0;
    while idx < nb_stripes {
        acc = accumulate_512(acc, input, input_offset + idx * STRIPE_LEN, secret, secret_offset + idx * SECRET_CONSUME_RATE);
        idx += 1;
    }
    acc
}
"#;
    let acc_fn = parse_rust_fn_permissive(acc_src).expect("parse accumulate_loop");
    acc_fn.validate().expect("validate accumulate_loop");
    assert_eq!(acc_fn.return_tys, vec![ElemTy::Ptr]);
    assert!(
        !acc_fn
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::Cast { val, to, .. } if acc_fn.nodes[val].ty == ElemTy::Ptr && to != ElemTy::Ptr)),
        "accumulate_loop must never cast ElemTy::Ptr to integer"
    );

    let nested_buf = parse_rust_fn_permissive(
        "pub fn early_buf(mut acc: [u64; 8], flag: bool) -> [u64; 8] { if flag { return acc; } acc }",
    )
    .expect("parse early_buf");
    nested_buf.validate().expect("validate early_buf");
    assert_eq!(nested_buf.return_tys, vec![ElemTy::Ptr]);
    assert!(
        !nested_buf
            .nodes
            .iter()
            .any(|n| n.ty == ElemTy::Ptr && matches!(n.op, Op::ConstInt(_))),
        "has_nested_return must never emit ConstInt of type ElemTy::Ptr"
    );

    let opaque_buf =
        parse_rust_fn_permissive("pub fn opaque_buf(acc: [u64; 8]) -> OpaqueWrap { acc }")
            .expect("parse opaque_buf");
    opaque_buf.validate().expect("validate opaque_buf");
    assert_eq!(opaque_buf.return_tys, vec![ElemTy::Ptr]);

    let tuple_buf = parse_rust_fn_permissive(
        "pub fn tuple_buf(acc: [u64; 8], x: u64) -> (OpaqueWrap, u64) { (acc, x) }",
    )
    .expect("parse tuple_buf");
    tuple_buf.validate().expect("validate tuple_buf");
    assert_eq!(tuple_buf.return_tys, vec![ElemTy::Ptr, ElemTy::U64]);

    let vec_host =
        parse_rust_fn_permissive("pub fn vec_host_ret(x: u64) -> Vec<u64> { ext_make_vec(x) }")
            .expect("parse vec_host_ret");
    vec_host.validate().expect("validate vec_host_ret");
    assert_eq!(vec_host.return_tys, vec![ElemTy::I64]);
    assert_ne!(acc_fn.return_tys, vec_host.return_tys);
}

#[test]
fn law_h12_lexer_utf8_char_literals_and_symbols_panic_free() {
    let has_const = |f: &Function, val: i64| {
        f.nodes
            .iter()
            .any(|n| matches!(n.op, Op::ConstInt(v) if v == val))
    };

    let utf8_char_src = format!(
        "pub fn g(alt: bool) -> u32 {{ if alt {{ '{}' }} else {{ '{}' }} as u32 }}",
        '\u{2593}', '\u{2591}'
    );
    let ascii_char_src = "pub fn g(alt: bool) -> u32 { if alt { '#' } else { '.' } as u32 }";
    let utf8_fn = parse_rust_fn_permissive(&utf8_char_src).expect("parse utf8 char literals");
    utf8_fn.validate().expect("validate utf8 char literals");
    let ascii_fn = parse_rust_fn_permissive(ascii_char_src).expect("parse ascii char literals");
    ascii_fn.validate().expect("validate ascii char literals");
    assert!(has_const(&utf8_fn, 0x2593) && has_const(&utf8_fn, 0x2591));
    assert!(has_const(&ascii_fn, i64::from(b'#')) && has_const(&ascii_fn, i64::from(b'.')));
    assert!(!has_const(&utf8_fn, i64::from(b'#')));
    assert_ne!(utf8_fn.nodes.len(), 0);
    assert!(parse_rust_kernel(&utf8_char_src).is_err());

    let esc_src = r"pub fn esc_chars(k: u32) -> u32 { let _a = '\n'; let _b = '\\'; let _c = '\''; let _d = '\x7f'; let _e = '\u{2593}'; k }";
    let esc_fn = parse_rust_fn_permissive(esc_src).expect("parse escaped char literals");
    esc_fn.validate().expect("validate escaped char literals");
    assert!(parse_rust_kernel(esc_src).is_err());

    let sym_cases = [
        format!("pub fn sym_id_{}(x: u32) -> u32 {{ x }}", '\u{03B1}'),
        format!("pub fn sym_op(x: u32) -> bool {{ x {} 1 }}", '\u{2264}'),
        format!("/* unclosed {}", '\u{2593}'),
    ];
    for case in &sym_cases {
        let _ = parse_rust_kernel(case);
        let _ = parse_rust_fn_permissive(case);
        let _ = parse_rust_module(case);
    }

    let lt_src = "pub fn lt<'a>(x: &'a [u32], _y: &'_ u32) -> u32 { x[0] }";
    let ch_src = "pub fn ch(x: &[u32], alt: bool) -> u32 { if alt { 'a' as u32 } else { x[0] } }";
    let lt_fn = parse_rust_fn_permissive(lt_src).expect("parse lifetimes");
    let ch_fn = parse_rust_fn_permissive(ch_src).expect("parse char 'a'");
    lt_fn.validate().expect("validate lifetimes");
    ch_fn.validate().expect("validate char 'a'");
    assert!(!has_const(&lt_fn, i64::from(b'a')));
    assert!(has_const(&ch_fn, i64::from(b'a')));

    let grid_snippet = format!(
        "pub fn grid_fmt_probe(alt: bool, has_v: bool) -> u32 {{ let (p, a) = if alt {{ ('{}', '{}') }} else {{ ('#', '.') }}; if has_v {{ p as u32 }} else {{ a as u32 }} }}",
        '\u{2593}', '\u{2591}'
    );
    let grid_fn = parse_rust_fn_permissive(&grid_snippet).expect("parse inline grid_fmt_probe");
    grid_fn.validate().expect("validate inline grid_fmt_probe");
    let _ = parse_rust_module(&grid_snippet);
    let snippet_cert = catalyze_source(
        "grid_snippet.rs",
        &grid_snippet,
        &CatalyzeOptions::self_audit(),
    );
    assert!(snippet_cert.tcb_compiled_fns + snippet_cert.censored_fns >= 1);

    let grid_path = std::path::Path::new("/tmp/holdout12/pathfinding-4.17.0/src/grid.rs");
    if let Ok(grid_src) = std::fs::read_to_string(grid_path) {
        let _ = parse_rust_module(&grid_src);
        let _ = catalyze_source("grid.rs", &grid_src, &CatalyzeOptions::self_audit());
    }
}
