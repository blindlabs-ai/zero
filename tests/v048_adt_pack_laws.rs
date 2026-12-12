#![forbid(unsafe_code)]

#[path = "common/rng.rs"]
mod rng;

use rng::splitmix64;
use zero::ir::{ArchProfile, ElemTy, Function, Op, RvsdgModule};
use zero::opt::adt_pack::{
    AdtPackError, AdtSchema, BitInterval, FieldNiche, FieldSchema, MAX_VARIANT_FIELDS,
    PackedAdtPlan, TagEncoding, VariantPackingSolver, VariantSchema, build_decode_function,
    build_encode_function, build_gamma_roundtrip_function, build_roundtrip_function, low_bit_mask,
    solve_adt_packing, validate_plan,
};
use zero::opt::prove_and_optimize;
use zero::tcb::{check_rewrites, check_safety};

fn assert_disjoint_plan(plan: &PackedAdtPlan) {
    assert!(plan.total_bits <= 64);
    assert!(matches!(plan.carrier_ty, ElemTy::U32 | ElemTy::U64));
    assert!(validate_plan(plan).is_ok());
    for v in plan.active_variants() {
        let mut seen = v.tag_mask;
        for f in v.active_fields() {
            let f_mask = f.interval.mask64();
            assert_eq!(v.tag_mask & f_mask, 0, "tag_mask overlaps field_mask");
            assert_eq!(seen & f_mask, 0, "field_i overlaps prior mask");
            seen |= f_mask;
        }
    }
}

fn assert_zero_heap_alloc_ir(func: &Function) {
    for node in &func.nodes {
        assert!(
            !matches!(
                node.op,
                Op::Alloc { .. } | Op::Free { .. } | Op::HostEffect { .. }
            ),
            "unexpected heap/host allocation op in packed ADT IR: {:?}",
            node.op
        );
    }
}

fn verify_encode_decode_variant(plan: &PackedAdtPlan, v_idx: usize, inputs: &[i64]) {
    let enc_fn = build_encode_function("adt_enc", plan, v_idx).expect("build_encode_function");
    let dec_fn = build_decode_function("adt_dec", plan, v_idx).expect("build_decode_function");
    let rt_fn = build_roundtrip_function("adt_rt", plan, v_idx).expect("build_roundtrip_function");

    assert_zero_heap_alloc_ir(&enc_fn);
    assert_zero_heap_alloc_ir(&dec_fn);
    assert_zero_heap_alloc_ir(&rt_fn);

    let mut bufs: Vec<Vec<i64>> = Vec::new();
    let packed = enc_fn.eval(inputs, &mut bufs).expect("encode eval");
    assert_eq!(packed.len(), 1);
    let dec = dec_fn.eval(&packed, &mut bufs).expect("decode eval");
    let rt = rt_fn.eval(inputs, &mut bufs).expect("roundtrip eval");

    assert_eq!(dec[0], v_idx as i64, "decoded tag mismatch");
    assert_eq!(rt[0], v_idx as i64, "roundtrip tag mismatch");
    assert_eq!(dec.len(), 1 + inputs.len());
    assert_eq!(rt, dec);

    let variant = &plan.variants[v_idx];
    for (f_idx, &raw_in) in inputs.iter().enumerate() {
        let f_spec = &variant.fields[f_idx];
        let expected = f_spec.elem_ty.cast_i64(raw_in);
        let mask_expected = if f_spec.signed {
            expected
        } else {
            ((expected as u64) & low_bit_mask(f_spec.bit_width)) as i64
        };
        assert_eq!(
            dec[1 + f_idx],
            mask_expected,
            "field {f_idx} mismatch for variant {v_idx}"
        );
    }
}

#[test]
fn law1_good_option_u32_and_result_u32_u16_roundtrip() {
    // Option<u32>: None | Some(u32) -> 33 bits -> ElemTy::U64
    let opt_schema = AdtSchema::from_variants(&[
        VariantSchema::unit(),
        VariantSchema::from_slice(1, &[FieldSchema::unsigned(32)]).unwrap(),
    ])
    .unwrap();
    let opt_plan = VariantPackingSolver::solve(&opt_schema).expect("Option<u32> plan");
    assert_eq!(opt_plan.carrier_ty, ElemTy::U64);
    assert_eq!(opt_plan.total_bits, 33);
    assert!(!opt_plan.uses_niche);
    assert_disjoint_plan(&opt_plan);

    verify_encode_decode_variant(&opt_plan, 0, &[]);
    for val in [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX] {
        verify_encode_decode_variant(&opt_plan, 1, &[i64::from(val)]);
    }

    let gamma_opt =
        build_gamma_roundtrip_function("opt_u32_gamma", &opt_plan).expect("gamma opt<u32>");
    let opt_res = prove_and_optimize(&gamma_opt, ArchProfile::X86_64Avx2)
        .expect("prove_and_optimize Option<u32>");
    assert!(
        check_safety(
            &RvsdgModule::single(opt_res.optimized.func.clone()),
            &opt_res.witness
        )
        .is_ok()
    );
    assert!(
        check_rewrites(
            &RvsdgModule::single(gamma_opt.clone()),
            &RvsdgModule::single(opt_res.optimized.func.clone()),
            &opt_res.pre_fixpoint.witness,
            &opt_res.trace,
        )
        .is_ok()
    );

    let mut bufs: Vec<Vec<i64>> = Vec::new();
    let mut seed = 0xDEAD_BEEF_CAFE_BABEu64;
    for _ in 0..64 {
        let v = (splitmix64(&mut seed) & 0xFFFF_FFFF) as i64;
        let out0 = gamma_opt.eval(&[0, v], &mut bufs).unwrap();
        assert_eq!(out0[0], 0);
        let out1 = gamma_opt.eval(&[1, v], &mut bufs).unwrap();
        assert_eq!(out1, vec![1, v]);
    }

    // Result<u32, u16>: Ok(u32) | Err(u16) -> 33 bits -> ElemTy::U64
    let res_schema = AdtSchema::from_widths(&[&[32], &[16]]).unwrap();
    let res_plan = solve_adt_packing(&res_schema).expect("Result<u32, u16> plan");
    assert_eq!(res_plan.carrier_ty, ElemTy::U64);
    assert_eq!(res_plan.total_bits, 33);
    assert_disjoint_plan(&res_plan);

    let gamma_res =
        build_gamma_roundtrip_function("res_u32_u16_gamma", &res_plan).expect("gamma Result");
    for _ in 0..64 {
        let r = splitmix64(&mut seed);
        let ok_val = (r & 0xFFFF_FFFF) as i64;
        let err_val = ((r >> 32) & 0xFFFF) as i64;
        verify_encode_decode_variant(&res_plan, 0, &[ok_val]);
        verify_encode_decode_variant(&res_plan, 1, &[err_val]);
        assert_eq!(
            gamma_res.eval(&[0, ok_val], &mut bufs).unwrap(),
            vec![0, ok_val]
        );
        assert_eq!(
            gamma_res.eval(&[1, err_val], &mut bufs).unwrap(),
            vec![1, err_val]
        );
    }
}

#[test]
fn law2_good_u32_and_1000_splitmix64_variants_roundtrip() {
    // 4-variant enum fitting in ElemTy::U32 (2 tag bits + <= 30 payload bits).
    let u32_schema = AdtSchema::from_variants(&[
        VariantSchema::unit(),
        VariantSchema::from_slice(1, &[FieldSchema::signed(16)]).unwrap(),
        VariantSchema::from_slice(2, &[FieldSchema::unsigned(8), FieldSchema::unsigned(16)])
            .unwrap(),
        VariantSchema::from_slice(
            3,
            &[
                FieldSchema::unsigned(12),
                FieldSchema::from_elem_ty(ElemTy::Bool).unwrap(),
                FieldSchema::unsigned(7),
            ],
        )
        .unwrap(),
    ])
    .unwrap();
    let u32_plan = VariantPackingSolver::solve(&u32_schema).expect("U32 enum plan");
    assert_eq!(u32_plan.carrier_ty, ElemTy::U32);
    assert!(u32_plan.total_bits <= 32);
    assert_disjoint_plan(&u32_plan);

    verify_encode_decode_variant(&u32_plan, 0, &[]);
    verify_encode_decode_variant(&u32_plan, 1, &[-12345]);
    verify_encode_decode_variant(&u32_plan, 2, &[0xAB, 0xCDEF]);
    verify_encode_decode_variant(&u32_plan, 3, &[0x9AB, 1, 0x55]);

    // 1,000 SplitMix64 randomly generated <= 64b multi-variant schemas + bit-exact RVSDG eval!
    let mut seed = 0x0480_A070_2026_1206u64;
    let width_choices: [u8; 7] = [1, 4, 8, 12, 16, 24, 32];
    for case_idx in 0..1_000usize {
        let r0 = splitmix64(&mut seed);
        let n_vars = 2 + ((r0 as usize) % 7); // 2..=8 variants
        let tag_w = if n_vars <= 2 {
            1u8
        } else if n_vars <= 4 {
            2u8
        } else {
            3u8
        };
        let max_payload = 64u8 - tag_w;

        let mut variants = Vec::with_capacity(n_vars);
        let mut expected_inputs: Vec<Vec<i64>> = Vec::with_capacity(n_vars);
        for v_idx in 0..n_vars {
            let rv = splitmix64(&mut seed);
            let n_fields = (rv as usize) % 4; // 0..=3 fields
            let mut rem = max_payload;
            let mut f_schemas = Vec::with_capacity(n_fields);
            let mut f_vals = Vec::with_capacity(n_fields);
            for f_i in 0..n_fields {
                let rf = splitmix64(&mut seed);
                let raw_w = width_choices[(rf as usize) % width_choices.len()];
                let w = if raw_w <= rem {
                    raw_w
                } else if rem > 0 {
                    rem
                } else {
                    break;
                };
                rem -= w;
                let signed = (rf >> 8) & 1 == 1 && w >= 8;
                let fs = if signed {
                    FieldSchema::signed(w)
                } else {
                    FieldSchema::unsigned(w)
                };
                let mask = low_bit_mask(w);
                let val_bits = splitmix64(&mut seed) & mask;
                let typed_val = fs.elem_ty.cast_i64(if signed {
                    let shift = 64 - w;
                    ((val_bits << shift) as i64) >> shift
                } else {
                    val_bits as i64
                });
                f_schemas.push(fs);
                f_vals.push(typed_val);
                let _ = f_i;
            }
            variants.push(VariantSchema::from_slice(v_idx, &f_schemas).unwrap());
            expected_inputs.push(f_vals);
        }

        let schema = AdtSchema::from_variants(&variants).unwrap();
        let plan = VariantPackingSolver::solve(&schema)
            .unwrap_or_else(|e| panic!("SplitMix64 schema {case_idx} failed: {e:?}"));
        assert_disjoint_plan(&plan);

        let chosen_v = (splitmix64(&mut seed) as usize) % n_vars;
        verify_encode_decode_variant(&plan, chosen_v, &expected_inputs[chosen_v]);

        if case_idx % 25 == 0 {
            let g_fn = build_gamma_roundtrip_function("gamma_fuzz", &plan).unwrap();
            let mut g_args = vec![chosen_v as i64];
            let max_f = variants
                .iter()
                .map(|v| usize::from(v.field_count))
                .max()
                .unwrap_or(0);
            for i in 0..max_f {
                g_args.push(expected_inputs[chosen_v].get(i).copied().unwrap_or(0));
            }
            let mut bufs: Vec<Vec<i64>> = Vec::new();
            let g_out = g_fn.eval(&g_args, &mut bufs).unwrap();
            assert_eq!(g_out[0], chosen_v as i64);
            for (i, &val) in expected_inputs[chosen_v].iter().enumerate() {
                assert_eq!(g_out[1 + i], val);
            }
        }
    }
    let _ = MAX_VARIANT_FIELDS;
}

#[test]
fn law3_good_niche_reuse_nonzero_and_bounded() {
    // Option<NonZeroU32> packs into 32 bits (ElemTy::U32) via 0-sentinel niche.
    let nz32_schema = AdtSchema::from_variants(&[
        VariantSchema::unit(),
        VariantSchema::from_slice(
            1,
            &[FieldSchema::unsigned(32).with_niche(FieldNiche::NonZero)],
        )
        .unwrap(),
    ])
    .unwrap();
    let nz32_plan = VariantPackingSolver::solve(&nz32_schema).expect("Option<NonZeroU32>");
    assert_eq!(nz32_plan.carrier_ty, ElemTy::U32);
    assert_eq!(nz32_plan.total_bits, 32);
    assert!(nz32_plan.uses_niche);
    assert_disjoint_plan(&nz32_plan);
    verify_encode_decode_variant(&nz32_plan, 0, &[]);
    for val in [1i64, 42, 0x7FFF_FFFF, i64::from(u32::MAX)] {
        verify_encode_decode_variant(&nz32_plan, 1, &[val]);
    }

    // Option<NonZeroU64> packs into 64 bits (ElemTy::U64) via niche, whereas Option<u64> fails!
    let nz64_schema = AdtSchema::from_variants(&[
        VariantSchema::unit(),
        VariantSchema::from_slice(
            1,
            &[FieldSchema::unsigned(64).with_niche(FieldNiche::NonZero)],
        )
        .unwrap(),
    ])
    .unwrap();
    let nz64_plan = VariantPackingSolver::solve(&nz64_schema).expect("Option<NonZeroU64>");
    assert_eq!(nz64_plan.carrier_ty, ElemTy::U64);
    assert_eq!(nz64_plan.total_bits, 64);
    assert!(nz64_plan.uses_niche);
    assert_disjoint_plan(&nz64_plan);
    verify_encode_decode_variant(&nz64_plan, 0, &[]);
    verify_encode_decode_variant(&nz64_plan, 1, &[1]);
    verify_encode_decode_variant(&nz64_plan, 1, &[-1i64]); // 0xFFFF_FFFF_FFFF_FFFF

    // BoundedMax niche: Option<BoundedU8 { max_valid: 1 }> + 2 unit variants -> 8 bits in U32.
    let bounded_schema = AdtSchema::from_variants(&[
        VariantSchema::unit(),
        VariantSchema::unit(),
        VariantSchema::from_slice(
            2,
            &[FieldSchema::unsigned(8).with_niche(FieldNiche::BoundedMax { max_valid: 1 })],
        )
        .unwrap(),
    ])
    .unwrap();
    let bounded_plan = VariantPackingSolver::solve(&bounded_schema).expect("bounded niche");
    assert_eq!(bounded_plan.carrier_ty, ElemTy::U32);
    assert!(bounded_plan.uses_niche);
    assert_disjoint_plan(&bounded_plan);
    verify_encode_decode_variant(&bounded_plan, 0, &[]);
    verify_encode_decode_variant(&bounded_plan, 1, &[]);
    verify_encode_decode_variant(&bounded_plan, 2, &[0]);
    verify_encode_decode_variant(&bounded_plan, 2, &[1]);
}

#[test]
fn law4_sin_overlapping_intervals_and_over64b_rejected_and_corrupt_mask_assert_ne() {
    // SIN 1: tag_mask & field_mask != 0 MUST be rejected with Err.
    let valid_schema = AdtSchema::from_variants(&[
        VariantSchema::unit(),
        VariantSchema::from_slice(
            1,
            &[FieldSchema::unsigned(8).with_pinned(BitInterval::new(2, 10).unwrap())],
        )
        .unwrap(),
    ])
    .unwrap()
    .with_pinned_tag_interval(BitInterval::new(0, 2).unwrap())
    .with_prefer_niche(false);
    let valid_layout = VariantPackingSolver::solve(&valid_schema);

    let overlap_schema = AdtSchema::from_variants(&[
        VariantSchema::unit(),
        VariantSchema::from_slice(
            1,
            &[FieldSchema::unsigned(8).with_pinned(BitInterval::new(1, 9).unwrap())],
        )
        .unwrap(),
    ])
    .unwrap()
    .with_pinned_tag_interval(BitInterval::new(0, 2).unwrap())
    .with_prefer_niche(false);
    let overlap_layout = VariantPackingSolver::solve(&overlap_schema);
    assert!(valid_layout.is_ok());
    assert!(matches!(
        overlap_layout,
        Err(AdtPackError::OverlappingBitInterval { .. })
    ));
    assert_ne!(valid_layout.is_ok(), overlap_layout.is_ok());

    // SIN 2: Intra-variant field_i & field_j != 0 MUST be rejected with Err.
    let field_overlap_schema = AdtSchema::from_variants(&[
        VariantSchema::unit(),
        VariantSchema::from_slice(
            1,
            &[
                FieldSchema::unsigned(16).with_pinned(BitInterval::new(2, 18).unwrap()),
                FieldSchema::unsigned(16).with_pinned(BitInterval::new(10, 26).unwrap()),
            ],
        )
        .unwrap(),
    ])
    .unwrap()
    .with_pinned_tag_interval(BitInterval::new(0, 2).unwrap())
    .with_prefer_niche(false);
    assert!(matches!(
        VariantPackingSolver::solve(&field_overlap_schema),
        Err(AdtPackError::OverlappingBitInterval { .. })
    ));

    // SIN 3: > 64-bit payloads MUST be rejected with Err(Exceeds64Bits).
    let over64_opt_u64 = AdtSchema::from_widths(&[&[], &[64]]).unwrap();
    assert!(matches!(
        VariantPackingSolver::solve(&over64_opt_u64),
        Err(AdtPackError::Exceeds64Bits { .. })
    ));
    let over64_pair = AdtSchema::from_widths(&[&[32, 32], &[8]]).unwrap();
    assert!(matches!(
        VariantPackingSolver::solve(&over64_pair),
        Err(AdtPackError::Exceeds64Bits { .. })
    ));
    let over64_single_field = AdtSchema::from_widths(&[&[65]]).unwrap();
    assert!(matches!(
        VariantPackingSolver::solve(&over64_single_field),
        Err(AdtPackError::Exceeds64Bits { .. })
    ));

    // SIN 4: Hand-corrupted PackedAdtPlan with tag_mask & field_mask != 0 fails validate_plan & lowering.
    let mut corrupt_plan = valid_layout.unwrap();
    corrupt_plan.variants[1].fields[0].interval = BitInterval::new(1, 9).unwrap();
    if let TagEncoding::Explicit { tag_mask, .. } = corrupt_plan.variants[1].tag_encoding {
        assert_ne!(
            tag_mask & corrupt_plan.variants[1].fields[0].interval.mask64(),
            0
        );
    }
    assert!(matches!(
        validate_plan(&corrupt_plan),
        Err(AdtPackError::OverlappingBitInterval { .. })
    ));
    assert!(build_decode_function("bad_dec", &corrupt_plan, 1).is_err());

    // SIN 5: Corrupted mask / bit-flip decode diverges from original tag & payload (`assert_ne!`).
    let res_schema = AdtSchema::from_widths(&[&[32], &[16]]).unwrap();
    let res_plan = solve_adt_packing(&res_schema).unwrap();
    let enc_fn = build_encode_function("enc_ok", &res_plan, 0).unwrap();
    let dec_fn = build_decode_function("dec_ok", &res_plan, 0).unwrap();
    let mut bufs: Vec<Vec<i64>> = Vec::new();
    let orig_tag = 0i64;
    let orig_payload = 0x1234_5678i64;
    let packed = enc_fn.eval(&[orig_payload], &mut bufs).unwrap();
    let good_dec = dec_fn.eval(&packed, &mut bufs).unwrap();
    assert_eq!(good_dec[0], orig_tag);
    assert_eq!(good_dec[1], orig_payload);

    // Flip a bit inside tag_mask (corrupts discriminant) and inside payload mask (corrupts payload).
    let tag_corrupt = vec![packed[0] ^ (res_plan.variants[0].tag_mask as i64)];
    let bad_tag_dec = dec_fn.eval(&tag_corrupt, &mut bufs).unwrap();
    assert_ne!(bad_tag_dec[0], orig_tag);

    let payload_corrupt =
        vec![packed[0] ^ (res_plan.variants[0].fields[0].interval.mask64() as i64)];
    let bad_payload_dec = dec_fn.eval(&payload_corrupt, &mut bufs).unwrap();
    assert_ne!(bad_payload_dec[1], orig_payload);
}
