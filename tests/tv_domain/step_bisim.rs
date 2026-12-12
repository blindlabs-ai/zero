#![forbid(unsafe_code)]

use zero::tv::bisim::{
    AccInMode, BisimTarget, DEFAULT_BISIM_Z3_TIMEOUT_MS, ScalarFoldOp, ScalarStepSpec,
    StepInputLayout, verify_step_bisim,
};
use zero::tv::smt2::{TvError, TvVerdict};

use super::helpers::{RAX, RCX, RDI, RDX, RSI, emit_v2, hex, mrm, push_disp, push_v2, push_v3};

fn slay(
    bits: u8,
    cnt: usize,
    out: Option<(u8, usize)>,
    acc: AccInMode,
    ex: Option<(u8, u16)>,
    pre: Vec<(u8, [u8; 32])>,
) -> StepInputLayout {
    StepInputLayout {
        elem_bits: bits,
        elem_count: cnt,
        in_ptr_reg: RDI,
        out_ptr_reg: out.map(|o| o.0),
        out_bytes_len: out.map_or(0, |o| o.1),
        acc_in_mode: acc,
        extra_sym: ex,
        preload_ymms: pre,
        const_bufs: Vec::new(),
    }
}

fn chk(
    code: &[u8],
    l: &StepInputLayout,
    sp: &ScalarStepSpec,
    t: &BisimTarget,
    ok: bool,
    fast: bool,
) {
    let r = verify_step_bisim(code, l, sp, t, None, DEFAULT_BISIM_Z3_TIMEOUT_MS).unwrap();
    if ok {
        assert_eq!(r.verdict, TvVerdict::ProvenEquivalent);
        assert!(!fast || r.z3_ms < 200);
    } else {
        assert!(matches!(r.verdict, TvVerdict::Counterexample(_)));
    }
}

fn finish(c: &mut Vec<u8>) {
    c.extend_from_slice(&[0xC5, 0xF8, 0x77, 0xC3]);
}

fn hsum(c: &mut Vec<u8>, opc: u8, zext16: bool) {
    c.extend_from_slice(&[0xC4, 0xE3, 0x7D, 0x39, mrm(0, 1), 0x01]);
    push_v2(c, 1, 0, 0, opc, 0, 1, None);
    for shuf in [0x4Eu8, 0xB1] {
        push_v2(c, 1, 0, 0, 0x70, 1, 0, None);
        c.push(shuf);
        push_v2(c, 1, 0, 0, opc, 0, 1, None);
    }
    push_v2(c, 1, 0, 0, 0x7E, 0, RAX, None);
    if zext16 {
        c.extend_from_slice(&[0x0F, 0xB7, mrm(RAX, RAX)]);
    }
    finish(c);
}

fn dup16(mut lut: [u8; 16], patch: Option<(usize, u8)>) -> [u8; 32] {
    if let Some((i, v)) = patch {
        lut[i] = v;
    }
    let mut o = [0u8; 32];
    o[..16].copy_from_slice(&lut);
    o[16..].copy_from_slice(&lut);
    o
}

#[test]
fn law1_utf8_ascii_scan_bisim_and_lane31_mask_knockouts() {
    let tail = hex("85C00F95C10FB6C94889D04809C8");
    let build = |l: u8, mask: Option<u32>| {
        let mut c = Vec::new();
        let ops = [
            (2, 1, 0, 0x6F, 0, RDI, Some(0)),
            (1, 1, 1, 0xEF, 1, 1, None),
            (1, 1, 0, 0xEB, 0, 1, None),
            (1, l, 0, 0xD7, RAX, 0, None),
        ];
        emit_v2(&mut c, &ops);
        if let Some(m) = mask {
            c.extend_from_slice(&[0x81, mrm(4, RAX)]);
            c.extend_from_slice(&(m as i32).to_le_bytes());
        }
        c.extend_from_slice(&tail);
        finish(&mut c);
        c
    };
    let lay = slay(8, 32, None, AccInMode::Gpr64(RDX), None, Vec::new());
    let sp = ScalarStepSpec::Fold(ScalarFoldOp::HighBitOr);
    let tgt = BisimTarget::Gpr64(RAX);
    chk(&build(1, None), &lay, &sp, &tgt, true, true);
    for (l, m) in [(1, Some(0x7FFF_FFFF)), (0, None), (1, Some(0xFFFE_FFFF))] {
        chk(&build(l, m), &lay, &sp, &tgt, false, false);
    }
}

#[test]
fn law2_xdp_cksum_vpaddd_bisim_and_vpaddw_overflow_knockout() {
    let lay = slay(16, 16, None, AccInMode::Gpr32(RSI), None, Vec::new());
    let sp = ScalarStepSpec::Fold(ScalarFoldOp::AddU32);
    let tgt = BisimTarget::Gpr64(RAX);
    let mut good = Vec::new();
    push_v2(&mut good, 1, 0, 0, 0x6E, 0, RSI, None);
    for (r, d) in [(1u8, 0i8), (2, 16)] {
        push_v3(&mut good, 2, 1, 1, 0, 0, 0x33, r, RDI, Some(d));
        push_v2(&mut good, 1, 1, 0, 0xFE, 0, r, None);
    }
    hsum(&mut good, 0xFE, false);
    chk(&good, &lay, &sp, &tgt, true, true);
    let mut unpck = Vec::new();
    let uops = [
        (1, 0, 0, 0x6E, 0, RSI, None),
        (1, 1, 3, 0xEF, 3, 3, None),
        (2, 1, 0, 0x6F, 1, RDI, Some(0)),
        (1, 1, 1, 0x61, 2, 3, None),
        (1, 1, 0, 0xFE, 0, 2, None),
        (1, 1, 1, 0x69, 2, 3, None),
        (1, 1, 0, 0xFE, 0, 2, None),
    ];
    emit_v2(&mut unpck, &uops);
    hsum(&mut unpck, 0xFE, false);
    chk(&unpck, &lay, &sp, &tgt, true, false);
    let mut bad = Vec::new();
    let bops = [
        (1, 0, 0, 0x6E, 0, RSI, None),
        (2, 1, 0, 0x6F, 1, RDI, Some(0)),
        (1, 1, 0, 0xFD, 0, 1, None),
    ];
    emit_v2(&mut bad, &bops);
    hsum(&mut bad, 0xFD, true);
    chk(&bad, &lay, &sp, &tgt, false, false);
}

#[test]
fn law3_cow_dirty_bitmap_popcnt_and_nibble_lut_knockout() {
    let build_pop = |bad: bool| {
        let mut c = vec![0x48, 0x89, mrm(RDX, RAX)];
        for k in 0..4i8 {
            c.extend_from_slice(&[0xF3, 0x48, 0x0F, 0xB8]);
            push_disp(&mut c, RCX, RDI, k * 8);
            if bad && k == 3 {
                c.extend_from_slice(&[0x48, 0xFF, mrm(1, RCX)]);
            }
            c.extend_from_slice(&[0x48, 0x01, mrm(RCX, RAX)]);
        }
        c.push(0xC3);
        c
    };
    let s_lay = slay(64, 4, None, AccInMode::Gpr64(RDX), None, Vec::new());
    let sp = ScalarStepSpec::Fold(ScalarFoldOp::PopcntAddU64);
    let tgt = BisimTarget::Gpr64(RAX);
    chk(&build_pop(false), &s_lay, &sp, &tgt, true, true);
    chk(&build_pop(true), &s_lay, &sp, &tgt, false, false);
    let mut nib = Vec::new();
    let n1 = [
        (2, 1, 0, 0x6F, 1, RDI, Some(0)),
        (1, 1, 1, 0xDB, 2, 5, None),
        (1, 1, 3, 0x71, 2, 1, None),
    ];
    emit_v2(&mut nib, &n1);
    nib.push(0x04);
    push_v2(&mut nib, 1, 1, 3, 0xDB, 3, 5, None);
    push_v3(&mut nib, 2, 1, 1, 0, 6, 0x00, 2, 2, None);
    push_v3(&mut nib, 2, 1, 1, 0, 6, 0x00, 3, 3, None);
    let n2 = [
        (1, 1, 2, 0xFC, 2, 3, None),
        (2, 1, 0, 0x7F, 2, RSI, Some(0)),
    ];
    emit_v2(&mut nib, &n2);
    finish(&mut nib);
    let lut = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];
    let (pm, ob) = (ScalarStepSpec::PopcntByteMap, BisimTarget::OutBufBytes);
    for (patch, ok) in [(None, true), (Some((15, 3)), false)] {
        let pre = vec![(5, [0x0F; 32]), (6, dup16(lut, patch))];
        let ml = slay(8, 32, Some((RSI, 32)), AccInMode::Zero, None, pre);
        chk(&nib, &ml, &pm, &ob, ok, ok);
    }
    let build_sad = |drop_hi: bool| {
        let mut c = Vec::new();
        let s1 = [
            (2, 1, 0, 0x6F, 2, RDI, Some(0)),
            (1, 1, 4, 0xEF, 4, 4, None),
            (1, 1, 2, 0xF6, 2, 4, None),
        ];
        emit_v2(&mut c, &s1);
        if !drop_hi {
            c.extend_from_slice(&[0xC4, 0xE3, 0x7D, 0x39, mrm(2, 3), 0x01]);
            push_v2(&mut c, 1, 0, 2, 0xD4, 2, 3, None);
        }
        push_v2(&mut c, 1, 0, 0, 0x70, 3, 2, None);
        c.push(0x4E);
        push_v2(&mut c, 1, 0, 2, 0xD4, 2, 3, None);
        push_v3(&mut c, 1, 1, 0, 1, 0, 0x7E, 2, RAX, None);
        c.extend_from_slice(&[0x48, 0x01, mrm(RDX, RAX)]);
        finish(&mut c);
        c
    };
    let sad_l = slay(8, 32, None, AccInMode::Gpr64(RDX), None, Vec::new());
    let sp_s = ScalarStepSpec::Fold(ScalarFoldOp::AddU64);
    chk(&build_sad(false), &sad_l, &sp_s, &tgt, true, true);
    chk(&build_sad(true), &sad_l, &sp_s, &tgt, false, false);
}

#[test]
fn law4_memchr_u8_vpcmpeqb_bisim_and_target_knockouts() {
    let lay = slay(8, 32, None, AccInMode::Zero, Some((RSI, 8)), Vec::new());
    let build = |flip: bool, bcast: bool| {
        let mut c = Vec::new();
        if flip {
            c.extend_from_slice(&[0x83, mrm(6, RSI), 0x01]);
        }
        push_v2(&mut c, 1, 0, 0, 0x6E, 1, RSI, None);
        if bcast {
            push_v3(&mut c, 2, 1, 1, 0, 0, 0x78, 1, 1, None);
        }
        let ops = [
            (2, 1, 0, 0x6F, 0, RDI, Some(0)),
            (1, 1, 0, 0x74, 0, 1, None),
            (1, 1, 0, 0xD7, RAX, 0, None),
        ];
        emit_v2(&mut c, &ops);
        finish(&mut c);
        c
    };
    let (sp, tgt) = (ScalarStepSpec::EqBitmask, BisimTarget::Gpr64(RAX));
    for (fl, bc, ok) in [
        (false, true, true),
        (true, true, false),
        (false, false, false),
    ] {
        chk(&build(fl, bc), &lay, &sp, &tgt, ok, ok);
    }
}

#[test]
fn law5_hex_encode_vpshufb_lut_bisim_and_alpha_knockout() {
    let mut c = Vec::new();
    let h1 = [
        (2, 0, 0, 0x6F, 0, RDI, Some(0)),
        (1, 0, 1, 0x71, 2, 0, None),
    ];
    emit_v2(&mut c, &h1);
    c.push(0x04);
    let h2 = [
        (1, 0, 1, 0xDB, 1, 5, None),
        (1, 0, 0, 0xDB, 2, 5, None),
        (1, 0, 1, 0x60, 3, 2, None),
        (1, 0, 1, 0x68, 4, 2, None),
    ];
    emit_v2(&mut c, &h2);
    c.extend_from_slice(&[0xC4, 0xE3, 0x65, 0x38, mrm(3, 4), 0x01]);
    push_v3(&mut c, 2, 1, 1, 0, 6, 0x00, 3, 3, None);
    push_v2(&mut c, 2, 1, 0, 0x7F, 3, RSI, Some(0));
    finish(&mut c);
    let hx = *b"0123456789abcdef";
    let (sp, ob) = (ScalarStepSpec::HexEncode, BisimTarget::OutBufBytes);
    for (patch, ok) in [(None, true), (Some((10, b'A')), false)] {
        let pre = vec![(5, [0x0F; 32]), (6, dup16(hx, patch))];
        let lay = slay(8, 16, Some((RSI, 32)), AccInMode::Zero, None, pre);
        chk(&c, &lay, &sp, &ob, ok, ok);
    }
}

#[test]
fn bisim_rejects_oob_overread_past_chunk_fail_closed() {
    let lay = slay(8, 32, None, AccInMode::Gpr64(RDX), None, Vec::new());
    let mut oob = Vec::new();
    push_v2(&mut oob, 2, 1, 0, 0x6F, 0, RDI, Some(1));
    oob.push(0xC3);
    let sp = ScalarStepSpec::Fold(ScalarFoldOp::HighBitOr);
    let tgt = BisimTarget::Gpr64(RAX);
    let err =
        verify_step_bisim(&oob, &lay, &sp, &tgt, None, DEFAULT_BISIM_Z3_TIMEOUT_MS).unwrap_err();
    assert!(matches!(err, TvError::LoweringStructure(_)));
}
