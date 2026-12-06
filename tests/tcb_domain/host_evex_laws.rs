#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use zero::ir::host_effect::{
    AuditedHostManifest, EffectClass, MIR_DROP, MIR_OPAQUE_TOP_ADT, MIR_UNSAFE_OBLIGATION,
    classify_host_effect_tag, naive_purity_ratio_90,
};
use zero::ir::{ArchProfile, ElemTy::F32, Function, RegMap, RvsdgModule};
use zero::tcb::check_lowering::host_call::{
    CalleeSavedReg, HostCallTrampolineSpec, HostTblReg, LoweredOpEntry, NOP_0X90, VZEROUPPER,
    check_host_call_trampoline_bytes, check_op_entry, check_tcb_credit, encode_epilogue,
    encode_indirect_host_table_call, encode_prologue, expected_trampoline_bytes, has_vzeroupper,
    is_valid_host_call_trampoline_bytes, tcb_credit,
};

use super::helpers::{
    Inst, LowRes, assert_lean_hygiene, chk, g, hex, imm, ld, nop, ret, ro_buf, st, v,
};

fn evex_scratch_case(frame: u32, cs_disp: Option<i32>, body: Vec<Inst>) -> LowRes {
    let mut f = Function::new("v045_evex_disp8_kernel");
    f.bufs.push(ro_buf(0, "src", F32, Some(64)));
    let root = f.root_region;
    f.set_results(root, vec![]);
    let callee_saved = cs_disp.map_or_else(Vec::new, |_| vec![g(8)]);
    let rm = RegMap {
        profile: ArchProfile::X86_64Avx512,
        buf_regs: BTreeMap::from([(0u8, g(4))]),
        callee_saved,
        frame_bytes: frame,
        peak_gprs: 2,
        peak_vecs: 1,
        ..Default::default()
    };
    let fb = (frame as i32).to_le_bytes();
    let cs_i = |opc, d: i32| {
        let c = d.to_le_bytes();
        nop(&[0x48, opc, 0x9C, 0x24, c[0], c[1], c[2], c[3]][..])
    };
    let mut ops = vec![
        nop("55"),
        nop("4889E5"),
        nop("4883E4E0"),
        nop(&[0x48, 0x81, 0xEC, fb[0], fb[1], fb[2], fb[3]][..]),
    ];
    if let Some(d) = cs_disp {
        ops.push(cs_i(0x89, d));
    }
    ops.push(ld(v(0), 0, imm(0), F32, "62F17C481007"));
    ops.extend(body);
    if let Some(d) = cs_disp {
        ops.push(cs_i(0x8B, d));
    }
    ops.extend([nop("C5F877"), nop("4889EC"), nop("5D"), ret(&[])]);
    chk(&RvsdgModule::single(f), root, rm, ops)
}

fn smem(is_store: bool, h: &str) -> Inst {
    if is_store {
        st(u8::MAX, imm(0), v(0), F32, h)
    } else {
        ld(v(0), u8::MAX, imm(0), F32, h)
    }
}

fn sp(
    op_tag: usize,
    host_table_len: usize,
    rsp_at_call: usize,
    saved_regs: Vec<CalleeSavedReg>,
    used_ymm: bool,
    tbl_reg: HostTblReg,
) -> HostCallTrampolineSpec {
    HostCallTrampolineSpec {
        op_tag,
        host_table_len,
        rsp_at_call,
        saved_regs,
        used_ymm,
        tbl_reg,
    }
}

#[test]
fn host_call_trampoline_positive_ymm_and_non_ymm_conform_to_lean_spec() {
    use CalleeSavedReg::{R12, R13, R14, R15, Rbp, Rbx};
    let (s_ymm, v_ymm) = (
        sp(1, 16, 64, vec![Rbx, R12], true, HostTblReg::R15),
        hex("53 4154 C5F877 41FF9708000000 415C 5B"),
    );
    assert_eq!(expected_trampoline_bytes(&s_ymm), Ok(v_ymm.clone()));
    assert!(has_vzeroupper(&v_ymm) && VZEROUPPER == [0xC5, 0xF8, 0x77]);
    assert!(
        check_host_call_trampoline_bytes(&s_ymm, &v_ymm).is_ok()
            && is_valid_host_call_trampoline_bytes(&s_ymm, &v_ymm)
    );

    let (s_no, v_no) = (
        sp(1, 16, 64, vec![Rbx], false, HostTblReg::R15),
        hex("53 41FF9708000000 5B"),
    );
    assert_eq!(expected_trampoline_bytes(&s_no), Ok(v_no.clone()));
    assert!(check_host_call_trampoline_bytes(&s_no, &v_no).is_ok());

    let all = [Rbx, Rbp, R12, R13, R14, R15];
    assert_eq!(
        (encode_prologue(&all), encode_epilogue(&all)),
        (
            hex("53 55 4154 4155 4156 4157"),
            hex("415F 415E 415D 415C 5D 5B")
        )
    );
    assert_eq!(
        (
            CalleeSavedReg::from_phys_reg(g(8)),
            CalleeSavedReg::from_phys_reg(g(0))
        ),
        (Some(Rbx), None)
    );

    for tbl in [HostTblReg::Rbx, HostTblReg::R14, HostTblReg::R15] {
        let s = sp(3, 8, 32, vec![Rbx, R14], false, tbl);
        let b = expected_trampoline_bytes(&s).expect("valid");
        assert!(check_host_call_trampoline_bytes(&s, &b).is_ok());
    }
}

#[test]
fn host_call_trampoline_negative_knockouts() {
    use CalleeSavedReg::{R12, Rbx};
    let base = sp(1, 16, 64, vec![Rbx], false, HostTblReg::R15);
    let mut nop_p = vec![NOP_0X90];
    nop_p.extend(expected_trampoline_bytes(&base).expect("base"));
    let (no_vz, oob_b, swp_b) = (
        hex("53 41FF9708000000 5B"),
        hex("53 41FF9780000000 5B"),
        hex("53 4154 C5F877 41FF9708000000 5B 415C"),
    );
    let cases = [
        ("nop_stub", base.clone(), vec![NOP_0X90]),
        ("nop_prefixed", base, nop_p),
        (
            "missing_vz",
            sp(1, 16, 64, vec![Rbx], true, HostTblReg::R15),
            no_vz.clone(),
        ),
        (
            "oob_tag",
            sp(16, 16, 64, vec![Rbx], false, HostTblReg::R15),
            oob_b,
        ),
        (
            "misalign_rsp",
            sp(1, 16, 72, vec![Rbx], false, HostTblReg::R15),
            no_vz,
        ),
        (
            "swapped_pops",
            sp(1, 16, 64, vec![Rbx, R12], true, HostTblReg::R15),
            swp_b,
        ),
    ];
    cases
        .into_iter()
        .for_each(|(n, s, b)| assert!(check_host_call_trampoline_bytes(&s, &b).is_err(), "{n}"));
    assert!(encode_indirect_host_table_call(HostTblReg::R15, 1usize << 28).is_err());
}

#[test]
fn lean_zero_host_effect_and_vex_mem_specs_hygiene() {
    let host_decls = [
        "def checkHostCallTrampolineBytes",
        "inductive EffectClass",
        "structure AuditedManifest",
        "def tcbCredit",
        "theorem host_call_bytes_sound",
        "theorem host_call_bytes_reject_nop_0x90",
        "theorem host_call_bytes_reject_missing_vzeroupper",
        "theorem host_call_bytes_reject_oob_tag",
        "theorem host_call_bytes_reject_unaligned_rsp",
        "theorem host_call_bytes_valid_examples_and_unbalanced_knockout",
        "theorem tri_regime_credit_sound_and_anti_nop",
        "theorem zero_host_effect_v0301_end_to_end",
    ];
    assert_lean_hygiene("ZeroHostEffectSpec.lean", true, &host_decls);
    assert_lean_hygiene(
        "ZeroVexMemSpec.lean",
        true,
        &[
            "theorem vex_alu_mem_sound",
            "theorem vex_modrm_base_knockouts",
            "theorem vex_alu_mem_knockouts",
        ],
    );
}

#[test]
fn tri_regime_tcb_credit_thin_wrapper_and_goodhart_knockouts() {
    let m = AuditedHostManifest::with_audited_tags(16, [1]);
    let spec = sp(1, 16, 64, vec![CalleeSavedReg::Rbx], false, HostTblReg::R15);
    let tr = hex("53 41FF9708000000 5B");
    let nat = LoweredOpEntry::native_pure(spec.clone());
    let thin = vec![
        nat.clone(),
        nat.clone(),
        LoweredOpEntry::capability_call(1, spec.clone(), tr.clone()),
    ];
    assert!(tcb_credit(&m, &thin) && check_tcb_credit(&m, &thin).is_ok());
    let thin_ir: Vec<_> = thin.iter().map(|o| o.to_lowered_host_op(&m)).collect();
    assert!(!naive_purity_ratio_90(&thin_ir));

    let mut pad = vec![nat; 1000];
    pad.push(LoweredOpEntry::unlowered_pure(
        MIR_OPAQUE_TOP_ADT,
        spec.clone(),
    ));
    assert!(!tcb_credit(&m, &pad) && check_tcb_credit(&m, &pad).is_err());
    let pad_ir: Vec<_> = pad.iter().map(|o| o.to_lowered_host_op(&m)).collect();
    assert!(naive_purity_ratio_90(&pad_ir));

    let unq = LoweredOpEntry::unsafe_obligation(MIR_UNSAFE_OBLIGATION, spec.clone(), false);
    assert!(!tcb_credit(&m, &[unq.clone()]) && check_op_entry(&m, &unq).is_err());
    assert!(tcb_credit(
        &m,
        &[LoweredOpEntry::unsafe_obligation(
            MIR_UNSAFE_OBLIGATION,
            spec.clone(),
            true
        )]
    ));

    let s2 = sp(2, 16, 64, vec![CalleeSavedReg::Rbx], false, HostTblReg::R15);
    let s8 = sp(1, 8, 64, vec![CalleeSavedReg::Rbx], false, HostTblReg::R15);
    let bads = [
        LoweredOpEntry::capability_call(2, s2, hex("53 41FF9710000000 5B")),
        LoweredOpEntry::capability_call(1, spec, vec![NOP_0X90]),
        LoweredOpEntry::capability_call(1, s8, tr),
    ];
    bads.into_iter()
        .for_each(|e| assert!(!tcb_credit(&m, &[e])));
    assert!(!tcb_credit(&m, &[]));
    assert_eq!(
        classify_host_effect_tag(MIR_DROP),
        EffectClass::CapabilityCall
    );
    assert_eq!(
        classify_host_effect_tag(MIR_OPAQUE_TOP_ADT),
        EffectClass::UnloweredPure
    );
    assert_eq!(
        classify_host_effect_tag(MIR_UNSAFE_OBLIGATION),
        EffectClass::UnsafeObligation
    );
}

#[test]
fn evex_disp8_n64_t1s_n4_and_disp32_unscaled_laws() {
    let d32 = "62F17C4810842440000000";
    for (lbl, st_flag, h) in [
        ("vmovups d8", false, "62F17C4810442401"),
        ("vmovups d32", false, d32),
        ("vmovups st d8", true, "62F17C4811442401"),
        ("vmovdqu32 d8", false, "62F17E486F442401"),
    ] {
        let op = smem(st_flag, h);
        assert!(
            evex_scratch_case(128, None, vec![op.clone()]).is_ok()
                && evex_scratch_case(96, None, vec![op]).is_err(),
            "{lbl}"
        );
    }
    // T1S N=4 (vbroadcastss, vpbroadcastd, vmovss load/store), disp32 unscaled, bad 0xFF.
    let bc16 = "62F27D4818442410";
    let cases = [
        (96, Some(64), false, "62F27D4818442401", true),
        (96, Some(64), false, "62F27D481844240F", true),
        (96, Some(64), false, bc16, false),
        (96, None, false, bc16, true),
        (96, Some(64), false, "62F27D485844240F", true),
        (96, Some(64), false, "62F27D4858442410", false),
        (96, Some(64), false, "62F17E081044240F", true),
        (96, Some(64), true, "62F17E481144240F", true),
        (96, Some(64), true, "62F17E4811442410", false),
        (128, None, false, d32, true),
        (128, None, false, "62F17C48FF442401", false),
    ];
    cases.into_iter().for_each(|(fr, cs, sf, h, exp)| {
        assert_eq!(
            evex_scratch_case(fr, cs, vec![smem(sf, h)]).is_ok(),
            exp,
            "f={fr}"
        )
    });
}
