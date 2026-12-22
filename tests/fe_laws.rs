//! Live `rustc --emit=mir` + `kernel_fe` parity, loop reconstruction,
//! width preservation, and safety obligation counterfactual laws.

#![forbid(unsafe_code)]

#[path = "common/rng.rs"]
mod rng;

use std::path::Path;

use rng::splitmix64;
use zero::cli::bench_kernels::{
    ref_backward_deque_idx, ref_cyclic_slice_acc, ref_idct8_1d_combine, ref_rans_refill_branchless,
    ref_zcc_paeth_pred8, ref_zcc_zigzag_u8_8,
};
use zero::fe::{
    compile_crate_via_rustc_mir, compile_source_via_rustc_mir,
    compile_source_via_rustc_mir_permissive, parse_mir_crate_text, parse_mir_module_permissive,
    parse_rust_fn_permissive, parse_rust_module,
};
use zero::ir::{DangerSignal, ElemTy, Function, Op, RvsdgModule};

fn entry_fn(m: &RvsdgModule) -> &Function {
    &m.functions[m.entry]
}

fn count_op(func: &Function, pred: impl Fn(&Op) -> bool) -> usize {
    func.nodes.iter().filter(|n| pred(&n.op)).count()
}

fn ref_sum_slice(xs: &[i64]) -> i64 {
    let mut acc = 0i64;
    for k in 0..xs.len() {
        acc = acc.wrapping_add(xs[k]);
    }
    acc
}

fn assert_dual_fe_parity(
    name: &str,
    src: &str,
    scalar_args: &[i64],
    init_bufs: &[Vec<i64>],
    expected_ret: &[i64],
    expected_bufs: &[Vec<i64>],
) -> (Function, Function) {
    let mir_mod = compile_source_via_rustc_mir(name, src)
        .unwrap_or_else(|e| panic!("mir_bridge failed on {name}: {e}"));
    let kfe_mod =
        parse_rust_module(src).unwrap_or_else(|e| panic!("kernel_fe failed on {name}: {e}"));
    let mir_fn = entry_fn(&mir_mod).clone();
    let kfe_fn = entry_fn(&kfe_mod).clone();

    let mut mir_bufs = init_bufs.to_vec();
    let mir_ret = mir_fn
        .eval(scalar_args, &mut mir_bufs)
        .unwrap_or_else(|e| panic!("mir_bridge eval failed on {name}: {e}"));
    let mut kfe_bufs = init_bufs.to_vec();
    let kfe_ret = kfe_fn
        .eval(scalar_args, &mut kfe_bufs)
        .unwrap_or_else(|e| panic!("kernel_fe eval failed on {name}: {e}"));

    assert_eq!(mir_ret, expected_ret, "{name}: mir_bridge return mismatch");
    assert_eq!(kfe_ret, expected_ret, "{name}: kernel_fe return mismatch");
    assert_eq!(
        mir_bufs, expected_bufs,
        "{name}: mir_bridge buffer mismatch"
    );
    assert_eq!(kfe_bufs, expected_bufs, "{name}: kernel_fe buffer mismatch");
    (mir_fn, kfe_fn)
}

#[test]
fn law_counted_for_and_while_slice_loops() {
    let cyclic_src = r#"
pub fn cyclic_slice_acc(xs: &[i64], n: usize) -> i64 {
    let mut acc = 0i64;
    let mut i = 0usize;
    while i < n && i < xs.len() {
        acc = acc.wrapping_add(xs[i].wrapping_mul(3).wrapping_add(1));
        i += 1;
    }
    acc
}
"#;
    let sum_src = r#"
pub fn sum_slice(xs: &[i64]) -> i64 {
    let mut acc = 0i64;
    for k in 0..xs.len() {
        acc = acc.wrapping_add(xs[k]);
    }
    acc
}
"#;
    let straight_src = r#"
pub fn straight_add(a: i64, b: i64) -> i64 {
    a.wrapping_add(b)
}
"#;

    let xs = vec![10i64, -4, 7, 25, 0, -13];
    for n in [0usize, 3, 6, 99] {
        let exp = ref_cyclic_slice_acc(&xs, n);
        let (mir_fn, kfe_fn) = assert_dual_fe_parity(
            "cyclic_slice_acc",
            cyclic_src,
            &[n as i64],
            std::slice::from_ref(&xs),
            &[exp],
            std::slice::from_ref(&xs),
        );
        for (tag, f) in [("mir_bridge", &mir_fn), ("kernel_fe", &kfe_fn)] {
            assert!(
                count_op(f, |op| matches!(op, Op::Gamma { .. })) > 0,
                "{tag}: cyclic_slice_acc must emit Gamma"
            );
            assert!(
                count_op(f, |op| matches!(op, Op::Theta { .. })) > 0,
                "{tag}: cyclic_slice_acc must emit Theta"
            );
            assert!(
                count_op(f, |op| matches!(op, Op::SliceLen(_))) > 0,
                "{tag}: cyclic_slice_acc must emit SliceLen"
            );
        }
    }

    let sum_exp = ref_sum_slice(&xs);
    let (sum_mir, sum_kfe) = assert_dual_fe_parity(
        "sum_slice",
        sum_src,
        &[],
        std::slice::from_ref(&xs),
        &[sum_exp],
        std::slice::from_ref(&xs),
    );
    for (tag, f) in [("mir_bridge", &sum_mir), ("kernel_fe", &sum_kfe)] {
        assert!(
            count_op(f, |op| matches!(op, Op::Gamma { .. })) > 0,
            "{tag}: sum_slice must emit Gamma"
        );
        assert!(
            count_op(f, |op| matches!(op, Op::Theta { .. })) > 0,
            "{tag}: sum_slice must emit Theta"
        );
        assert!(
            count_op(f, |op| matches!(op, Op::SliceLen(_))) > 0,
            "{tag}: sum_slice must emit SliceLen"
        );
    }

    // Counterfactual knockout: cyclic loop Theta count > 0 vs straight-line == 0.
    let straight_mir = compile_source_via_rustc_mir("straight_add", straight_src)
        .expect("mir_bridge straight_add");
    let straight_kfe = parse_rust_module(straight_src).expect("kernel_fe straight_add");
    assert_ne!(
        count_op(&sum_mir, |op| matches!(op, Op::Theta { .. })),
        count_op(entry_fn(&straight_mir), |op| matches!(op, Op::Theta { .. })),
        "mir_bridge must distinguish cyclic loop from straight-line code"
    );
    assert_ne!(
        count_op(&sum_kfe, |op| matches!(op, Op::Theta { .. })),
        count_op(entry_fn(&straight_kfe), |op| matches!(op, Op::Theta { .. })),
        "kernel_fe must distinguish cyclic loop from straight-line code"
    );
}

#[test]
fn law_defect_obligations_preserved_counterfactual() {
    let oob_src = r#"
pub fn defect_oob(arr: &[u64; 16], i: usize) -> u64 {
    arr[i]
}
"#;
    let guarded_oob_src = r#"
pub fn guarded_oob(arr: &[u64; 16], i: usize) -> u64 {
    if i < 16 { arr[i] } else { 0 }
}
"#;
    let div0_src = r#"
pub fn defect_div0(x: i64, d: i64) -> i64 {
    x / d
}
"#;
    let guarded_div_src = r#"
pub fn guarded_div(x: i64, d: i64) -> i64 {
    if d == 0 { 0 } else { x / d }
}
"#;
    let shift_src = r#"
pub fn defect_shift(x: u64, s: u32) -> u64 {
    x << s
}
"#;

    let oob_mir = compile_source_via_rustc_mir("defect_oob", oob_src).expect("mir defect_oob");
    let oob_kfe = parse_rust_module(oob_src).expect("kfe defect_oob");
    let guard_oob_mir =
        compile_source_via_rustc_mir("guarded_oob", guarded_oob_src).expect("mir guarded_oob");
    let guard_oob_kfe = parse_rust_module(guarded_oob_src).expect("kfe guarded_oob");

    let arr: Vec<i64> = (100..116).collect();
    for (tag, bad, good) in [
        ("mir_bridge", entry_fn(&oob_mir), entry_fn(&guard_oob_mir)),
        ("kernel_fe", entry_fn(&oob_kfe), entry_fn(&guard_oob_kfe)),
    ] {
        assert!(
            count_op(bad, |op| matches!(
                op,
                Op::BoundsCheck { .. } | Op::SafetyAssert { .. }
            )) > 0,
            "{tag}: OOB bounds obligation was swallowed"
        );
        let mut b1 = vec![arr.clone()];
        let err = bad.eval(&[16], &mut b1);
        let mut b2 = vec![arr.clone()];
        let ok = good.eval(&[16], &mut b2);
        assert!(
            matches!(
                err,
                Err(DangerSignal::FaultOob { .. } | DangerSignal::TcbRefinementFailure { .. })
            ),
            "{tag}: defective OOB must fail on i=16, got {err:?}"
        );
        assert_eq!(ok, Ok(vec![0]), "{tag}: guarded OOB must return 0");
        assert_ne!(err.is_ok(), ok.is_ok());
    }

    let div_mir = compile_source_via_rustc_mir("defect_div0", div0_src).expect("mir defect_div0");
    let div_kfe = parse_rust_module(div0_src).expect("kfe defect_div0");
    let gdiv_mir =
        compile_source_via_rustc_mir("guarded_div", guarded_div_src).expect("mir guarded_div");
    let gdiv_kfe = parse_rust_module(guarded_div_src).expect("kfe guarded_div");
    for (tag, bad, good) in [
        ("mir_bridge", entry_fn(&div_mir), entry_fn(&gdiv_mir)),
        ("kernel_fe", entry_fn(&div_kfe), entry_fn(&gdiv_kfe)),
    ] {
        assert!(
            count_op(bad, |op| matches!(
                op,
                Op::Div(..) | Op::SafetyAssert { .. }
            )) > 0,
            "{tag}: Div0 obligation missing"
        );
        let err = bad.eval(&[42, 0], &mut []);
        let ok = good.eval(&[42, 0], &mut []);
        assert!(
            matches!(
                err,
                Err(DangerSignal::FaultDiv0 { .. } | DangerSignal::TcbRefinementFailure { .. })
            ),
            "{tag}: div by 0 must fault, got {err:?}"
        );
        assert_eq!(ok, Ok(vec![0]), "{tag}: guarded div must return 0");
        assert_ne!(err.is_ok(), ok.is_ok());
    }

    let sh_mir = compile_source_via_rustc_mir("defect_shift", shift_src).expect("mir defect_shift");
    let sh_kfe = parse_rust_module(shift_src).expect("kfe defect_shift");
    for (tag, bad) in [
        ("mir_bridge", entry_fn(&sh_mir)),
        ("kernel_fe", entry_fn(&sh_kfe)),
    ] {
        assert!(
            count_op(bad, |op| matches!(
                op,
                Op::Shl(..) | Op::SafetyAssert { .. }
            )) > 0,
            "{tag}: ShiftOverflow obligation missing"
        );
        let err = bad.eval(&[1, 64], &mut []);
        let ok = bad.eval(&[1, 3], &mut []);
        assert!(
            matches!(
                err,
                Err(DangerSignal::FaultShift { .. } | DangerSignal::TcbRefinementFailure { .. })
            ),
            "{tag}: shift by 64 must fault, got {err:?}"
        );
        assert_eq!(ok, Ok(vec![8]), "{tag}: valid shift must succeed");
        assert_ne!(err.is_ok(), ok.is_ok());
    }
}

#[test]
fn law_five_benchmark_kernels_bit_exact_parity() {
    let backward_src = r#"
/// @domain elem_idx: 0..=1000000, elem_idx_last: 0..=1000000
pub fn backward_deque_idx(elem_idx: &[u64; 8], elem_idx_last: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = elem_idx_last[k].wrapping_sub(elem_idx[k]) % 9223372036854775807u64;
    }
}
"#;
    let idct_src = r#"
/// @domain even: -1000000000..=1000000000, odd: -1000000000..=1000000000
pub fn idct8_1d_combine(even: &[i64; 4], odd: &[i64; 4], out: &mut [i32; 8]) {
    for k in 0..4usize {
        let a = even[k];
        let b = odd[k];
        if a >= -70_000_000_000 && b >= -70_000_000_000 && a <= 70_000_000_000 && b <= 70_000_000_000 {
            let s = a + b;
            let d = a - b;
            out[k] = if s > 2_147_483_647 {
                2_147_483_647
            } else if s < -2_147_483_648 {
                -2_147_483_648
            } else {
                s as i32
            };
            out[7 - k] = if d > 2_147_483_647 {
                2_147_483_647
            } else if d < -2_147_483_648 {
                -2_147_483_648
            } else {
                d as i32
            };
        } else {
            out[k] = 0;
            out[7 - k] = 0;
        }
    }
}
"#;
    let rans_src = r#"
/// @domain next: 0..=4294967295, word: 0..=65535
pub fn rans_refill_branchless(next: u32, word: u16) -> (u32, usize) {
    let need = if next < 32_768 { 1u32 } else { 0u32 };
    let mask = 0u32.wrapping_sub(need);
    let refill = (next << 16) | (word as u32);
    let state = next ^ ((refill ^ next) & mask);
    (state, (need as usize) << 1)
}
"#;
    let paeth_src = r#"
/// @domain w: 0..=255, n: 0..=255, nw: 0..=255
pub fn zcc_paeth_pred8(w: &[i32; 8], n: &[i32; 8], nw: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        let d_n = n[k] - nw[k];
        let pa = d_n.max(-d_n);
        let d_w = w[k] - nw[k];
        let pb = d_w.max(-d_w);
        let d_c = d_w + d_n;
        let pc = d_c.max(-d_c);
        let m_ab = (pa - pb - 1) >> 31;
        let m_ac = (pa - pc - 1) >> 31;
        let m_bc = (pb - pc - 1) >> 31;
        let sel_w = m_ab & m_ac;
        let n_or_nw = nw[k] ^ ((n[k] ^ nw[k]) & m_bc);
        out[k] = n_or_nw ^ ((w[k] ^ n_or_nw) & sel_w);
    }
}
"#;
    let zigzag_src = r#"
/// @domain err: -128..=127
pub fn zcc_zigzag_u8_8(err: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = ((err[k] << 1) ^ (err[k] >> 7)) & 255;
    }
}
"#;

    // 1. backward_deque_idx (both non-negative and wrapping u64 differences)
    let e_idx = [10u64, 55, 0, 999, 42, 7, 100_000, 1];
    let e_last = [25u64, 10, 0, 1000, 42, 3, 250_000, 99];
    let mut exp_u64 = [0u64; 8];
    ref_backward_deque_idx(&e_idx, &e_last, &mut exp_u64);
    assert_dual_fe_parity(
        "backward_deque_idx",
        backward_src,
        &[],
        &[
            e_idx.iter().map(|&x| x as i64).collect(),
            e_last.iter().map(|&x| x as i64).collect(),
            vec![0; 8],
        ],
        &[],
        &[
            e_idx.iter().map(|&x| x as i64).collect(),
            e_last.iter().map(|&x| x as i64).collect(),
            exp_u64.iter().map(|&x| x as i64).collect(),
        ],
    );

    // 2. idct8_1d_combine
    let even = [100i64, -50, 3_000_000_000, -3_000_000_000];
    let odd = [30i64, 25, 500_000_000, -500_000_000];
    let mut exp_idct = [0i32; 8];
    ref_idct8_1d_combine(&even, &odd, &mut exp_idct);
    assert_dual_fe_parity(
        "idct8_1d_combine",
        idct_src,
        &[],
        &[even.to_vec(), odd.to_vec(), vec![0; 8]],
        &[],
        &[
            even.to_vec(),
            odd.to_vec(),
            exp_idct.iter().map(|&x| i64::from(x)).collect(),
        ],
    );

    // 3. rans_refill_branchless (below and above 32_768 threshold)
    for (next, word) in [
        (1000u32, 0x1234u16),
        (40_000u32, 0xBEEFu16),
        (32_768u32, 0u16),
    ] {
        let (st, adv) = ref_rans_refill_branchless(next, word);
        assert_dual_fe_parity(
            "rans_refill_branchless",
            rans_src,
            &[i64::from(next), i64::from(word)],
            &[],
            &[i64::from(st), adv as i64],
            &[],
        );
    }

    // 4. zcc_paeth_pred8
    let w = [100i32, 180, 10, 255, 0, 128, 73, 210];
    let n = [110i32, 110, 200, 1, 255, 128, 70, 200];
    let nw = [95i32, 95, 50, 128, 0, 127, 72, 220];
    let mut exp_paeth = [0i32; 8];
    ref_zcc_paeth_pred8(&w, &n, &nw, &mut exp_paeth);
    assert_dual_fe_parity(
        "zcc_paeth_pred8",
        paeth_src,
        &[],
        &[
            w.iter().map(|&x| i64::from(x)).collect(),
            n.iter().map(|&x| i64::from(x)).collect(),
            nw.iter().map(|&x| i64::from(x)).collect(),
            vec![0; 8],
        ],
        &[],
        &[
            w.iter().map(|&x| i64::from(x)).collect(),
            n.iter().map(|&x| i64::from(x)).collect(),
            nw.iter().map(|&x| i64::from(x)).collect(),
            exp_paeth.iter().map(|&x| i64::from(x)).collect(),
        ],
    );

    // 5. zcc_zigzag_u8_8
    let err = [-1i32, 0, 1, -128, 127, 2, -2, 3];
    let mut exp_zz = [0i32; 8];
    ref_zcc_zigzag_u8_8(&err, &mut exp_zz);
    assert_dual_fe_parity(
        "zcc_zigzag_u8_8",
        zigzag_src,
        &[],
        &[err.iter().map(|&x| i64::from(x)).collect(), vec![0; 8]],
        &[],
        &[
            err.iter().map(|&x| i64::from(x)).collect(),
            exp_zz.iter().map(|&x| i64::from(x)).collect(),
        ],
    );
}

#[test]
fn law_narrow_u8_i16_elem_widths_preserved() {
    let narrow_u8_i16_src = r#"
pub fn narrow_pack_kernel(lhs: &[u8; 8], rhs: &[u8; 8], bias: &[i16; 8], out: &mut [u8; 8]) {
    for k in 0..8usize {
        let diff = (lhs[k] ^ rhs[k]) as i16;
        let shifted = diff + bias[k];
        out[k] = (shifted & 255i16) as u8;
    }
}
"#;
    let lhs = [10u8, 255, 0, 128, 77, 3, 99, 200];
    let rhs = [10u8, 1, 255, 127, 77, 4, 100, 55];
    let bias = [1i16, -2, 3, 4, 0, 10, -5, 7];
    let mut exp = [0u8; 8];
    for k in 0..8 {
        let diff = i16::from(lhs[k] ^ rhs[k]);
        exp[k] = ((diff + bias[k]) & 255) as u8;
    }
    let (mir_fn, kfe_fn) = assert_dual_fe_parity(
        "narrow_pack_kernel",
        narrow_u8_i16_src,
        &[],
        &[
            lhs.iter().map(|&x| i64::from(x)).collect(),
            rhs.iter().map(|&x| i64::from(x)).collect(),
            bias.iter().map(|&x| i64::from(x)).collect(),
            vec![0; 8],
        ],
        &[],
        &[
            lhs.iter().map(|&x| i64::from(x)).collect(),
            rhs.iter().map(|&x| i64::from(x)).collect(),
            bias.iter().map(|&x| i64::from(x)).collect(),
            exp.iter().map(|&x| i64::from(x)).collect(),
        ],
    );

    for (tag, f) in [("mir_bridge", &mir_fn), ("kernel_fe", &kfe_fn)] {
        assert_eq!(f.bufs[0].elem_ty, ElemTy::U8, "{tag}: lhs buf width");
        assert_eq!(f.bufs[2].elem_ty, ElemTy::I16, "{tag}: bias buf width");
        assert_eq!(f.bufs[3].elem_ty, ElemTy::U8, "{tag}: out buf width");
        assert!(
            f.nodes
                .iter()
                .any(|n| matches!(n.op, Op::Load { .. }) && n.ty == ElemTy::U8),
            "{tag}: must preserve ElemTy::U8 Load nodes"
        );
        assert!(
            f.nodes
                .iter()
                .any(|n| matches!(n.op, Op::Load { .. }) && n.ty == ElemTy::I16),
            "{tag}: must preserve ElemTy::I16 Load nodes"
        );
        assert!(
            f.nodes
                .iter()
                .any(|n| matches!(n.op, Op::Add(..)) && n.ty == ElemTy::I16),
            "{tag}: must preserve ElemTy::I16 arithmetic nodes"
        );
    }

    // Constant-time byte compare (`byte_cmp_ct`) preserves ElemTy::U8 end-to-end.
    let byte_cmp_src = r#"
pub fn byte_cmp_ct(lhs: &[u8; 8], rhs: &[u8; 8], out: &mut [u8; 8]) {
    for k in 0..8usize {
        let diff = lhs[k] ^ rhs[k];
        out[k] = if diff < 1 { 1u8 } else { 0u8 };
    }
}
"#;
    let lhs_cmp = [1u8, 2, 3, 4, 255, 0, 128, 8];
    let rhs_cmp = [1u8, 9, 3, 4, 255, 1, 128, 8];
    let exp_cmp = [1i64, 0, 1, 1, 1, 0, 1, 1];
    let (cmp_mir, cmp_kfe) = assert_dual_fe_parity(
        "byte_cmp_ct",
        byte_cmp_src,
        &[],
        &[
            lhs_cmp.iter().map(|&x| i64::from(x)).collect(),
            rhs_cmp.iter().map(|&x| i64::from(x)).collect(),
            vec![0; 8],
        ],
        &[],
        &[
            lhs_cmp.iter().map(|&x| i64::from(x)).collect(),
            rhs_cmp.iter().map(|&x| i64::from(x)).collect(),
            exp_cmp.to_vec(),
        ],
    );
    for (tag, f) in [("mir_bridge", &cmp_mir), ("kernel_fe", &cmp_kfe)] {
        assert_eq!(f.bufs[0].elem_ty, ElemTy::U8, "{tag}: byte_cmp_ct lhs");
        assert_eq!(f.bufs[2].elem_ty, ElemTy::U8, "{tag}: byte_cmp_ct out");
    }
}

#[test]
fn law_splitmix_random_parity_and_helper_inlining() {
    let paeth_src = r#"
pub fn zcc_paeth_pred8(w: &[i32; 8], n: &[i32; 8], nw: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        let d_n = n[k] - nw[k];
        let pa = d_n.max(-d_n);
        let d_w = w[k] - nw[k];
        let pb = d_w.max(-d_w);
        let d_c = d_w + d_n;
        let pc = d_c.max(-d_c);
        let m_ab = (pa - pb - 1) >> 31;
        let m_ac = (pa - pc - 1) >> 31;
        let m_bc = (pb - pc - 1) >> 31;
        let sel_w = m_ab & m_ac;
        let n_or_nw = nw[k] ^ ((n[k] ^ nw[k]) & m_bc);
        out[k] = n_or_nw ^ ((w[k] ^ n_or_nw) & sel_w);
    }
}
"#;
    let helper_src = r#"
fn sat_i32(x: i64) -> i32 {
    if x > 2_147_483_647 {
        2_147_483_647
    } else if x < -2_147_483_648 {
        -2_147_483_648
    } else {
        x as i32
    }
}

pub fn idct_helper_entry(a: i64, b: i64) -> i32 {
    sat_i32(a.wrapping_add(b))
}
"#;

    let paeth_mir = compile_source_via_rustc_mir("zcc_paeth_pred8", paeth_src).expect("mir paeth");
    let paeth_kfe = parse_rust_module(paeth_src).expect("kfe paeth");
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    for _ in 0..16 {
        let mut w = [0i32; 8];
        let mut n = [0i32; 8];
        let mut nw = [0i32; 8];
        for k in 0..8 {
            w[k] = (splitmix64(&mut rng) & 255) as i32;
            n[k] = (splitmix64(&mut rng) & 255) as i32;
            nw[k] = (splitmix64(&mut rng) & 255) as i32;
        }
        let mut exp = [0i32; 8];
        ref_zcc_paeth_pred8(&w, &n, &nw, &mut exp);
        let init_bufs = vec![
            w.iter().map(|&x| i64::from(x)).collect(),
            n.iter().map(|&x| i64::from(x)).collect(),
            nw.iter().map(|&x| i64::from(x)).collect(),
            vec![0; 8],
        ];
        let mut mb = init_bufs.clone();
        let mut kb = init_bufs;
        entry_fn(&paeth_mir).eval(&[], &mut mb).expect("mir eval");
        entry_fn(&paeth_kfe).eval(&[], &mut kb).expect("kfe eval");
        let exp_row: Vec<i64> = exp.iter().map(|&x| i64::from(x)).collect();
        assert_eq!(mb[3], exp_row);
        assert_eq!(kb[3], exp_row);
    }

    let kfe_helper = parse_rust_module(helper_src).expect("kfe helper_src");
    for (a, b, exp) in [
        (100i64, 50i64, 150i64),
        (3_000_000_000, 1, 2_147_483_647),
        (-3_000_000_000, -1, -2_147_483_648),
    ] {
        let got = entry_fn(&kfe_helper)
            .eval(&[a, b], &mut [])
            .expect("helper eval");
        assert_eq!(got, vec![exp]);
    }
}

#[test]
fn law_proof_guards_emitted_and_dominating() {
    let cyclic_src = r#"
pub fn cyclic_slice_acc(xs: &[i64], n: usize) -> i64 {
    let mut acc = 0i64;
    let mut i = 0usize;
    while i < n && i < xs.len() {
        acc = acc.wrapping_add(xs[i].wrapping_mul(3).wrapping_add(1));
        i += 1;
    }
    acc
}
"#;
    let guarded_div_src = r#"
pub fn guarded_div(x: i64, d: i64) -> i64 {
    if d != 0 {
        x / d
    } else {
        0
    }
}
"#;
    let guarded_store_src = r#"
pub fn guarded_store(out: &mut [i64; 4], i: usize, v: i64) {
    if i < 4 {
        out[i] = v;
    }
}
"#;

    for (name, src) in [
        ("cyclic_slice_acc", cyclic_src),
        ("guarded_div", guarded_div_src),
        ("guarded_store", guarded_store_src),
    ] {
        let mir_mod = compile_source_via_rustc_mir(name, src).expect("mir compile");
        let kfe_mod = parse_rust_module(src).expect("kfe parse");
        for (tag, func) in [
            ("mir_bridge", entry_fn(&mir_mod)),
            ("kernel_fe", entry_fn(&kfe_mod)),
        ] {
            let mut guard_count = 0usize;
            for (rid, reg) in func.regions.iter().enumerate() {
                for (&op_id, &guard_id) in &reg.proof_guards {
                    guard_count += 1;
                    assert!(
                        func.guard_dominates(rid, guard_id, op_id),
                        "{tag}::{name}: bound guard {guard_id} does not dominate {op_id} in region {rid}"
                    );
                }
                for &nid in &reg.nodes {
                    if matches!(
                        func.nodes[nid].op,
                        Op::Load { .. } | Op::Store { .. } | Op::Div(..) | Op::Rem(..)
                    ) {
                        assert!(
                            reg.proof_guards.contains_key(&nid),
                            "{tag}::{name}: partial op {nid} ({:?}) missing proof_guard in region {rid}",
                            func.nodes[nid].op
                        );
                    }
                }
            }
            assert!(
                guard_count > 0,
                "{tag}::{name}: expected non-empty proof_guards"
            );
        }
    }

    // Counterfactual: hoisting a guarded Load to the top of its region breaks guard_dominates.
    let mut hoisted = entry_fn(&parse_rust_module(cyclic_src).expect("kfe cyclic")).clone();
    let (rid, op_id, guard_id) = hoisted
        .regions
        .iter()
        .enumerate()
        .find_map(|(rid, r)| {
            r.proof_guards
                .iter()
                .find(|&(&op, _)| matches!(hoisted.nodes[op].op, Op::Load { .. }))
                .map(|(&op, &g)| (rid, op, g))
        })
        .expect("guarded Load present");
    let before = hoisted.guard_dominates(rid, guard_id, op_id);
    hoisted.regions[rid].nodes.retain(|&id| id != op_id);
    hoisted.regions[rid].nodes.insert(0, op_id);
    let after = hoisted.guard_dominates(rid, guard_id, op_id);
    assert!(before);
    assert!(!after);
    assert_ne!(before, after);
}

#[test]
fn law_permissive_mir_and_tier_c_host_effects() {
    let mir_src = r#"
pub struct Acc {
    pub val: i64,
    pub count: u32,
}

pub enum Msg {
    Add(i64),
    Mul(i64),
    Scale(i64, i64),
    Reset,
    Nop,
}

pub fn dispatch_enum_and_reborrow(acc: &mut Acc, msg: Msg, code: u32) -> i64 {
    let bias = match code {
        0 => 1,
        1 => 3,
        2 => 7,
        3 => 15,
        _ => 31,
    };
    let delta = match msg {
        Msg::Add(x) => x.wrapping_add(bias),
        Msg::Mul(x) => x.wrapping_mul(2).wrapping_add(bias),
        Msg::Scale(a, b) => a.wrapping_mul(b).wrapping_add(bias),
        Msg::Reset => 0,
        Msg::Nop => std::hint::black_box(bias),
    };
    let r = &mut acc.val;
    *r = r.wrapping_add(delta);
    acc.count = acc.count.wrapping_add(1);
    *r
}
"#;
    let mir_mod = compile_source_via_rustc_mir_permissive("permissive_dispatch", mir_src)
        .expect("permissive MIR lowering");
    mir_mod.validate().expect("RVSDG validation");
    let dispatch_fn = mir_mod
        .functions
        .iter()
        .find(|f| f.name == "dispatch_enum_and_reborrow")
        .expect("dispatch_enum_and_reborrow present");
    dispatch_fn.validate().expect("dispatch fn validates");
    assert!(
        count_op(dispatch_fn, |op| matches!(op, Op::Gamma { .. })) >= 2,
        "expected multi-way SwitchInt / match to emit nested Gamma nodes"
    );
    assert!(
        count_op(dispatch_fn, |op| matches!(op, Op::HostEffect { .. })) >= 1,
        "expected opaque/reborrow/call lowering to emit Op::HostEffect"
    );

    let tier_c_src = r#"
pub(crate) fn complex_real_world<T: Copy + Default>(
    &mut self,
    xs: &[i64],
    tag: Option<i64>,
    limit: usize,
) -> Result<i64, u32>
where
    T: Clone,
{
    let (mut acc, step) = (0i64, 2i64);
    if let Some(v) = tag {
        acc = acc.wrapping_add(v);
    }
    let mut k = 0usize;
    while k < limit && k < xs.len() {
        acc = acc.wrapping_add(xs[k]);
        k += 1;
    }
    let adjusted = match step {
        0 => acc,
        1..=3 => self.combine(acc, step),
        _ => std::cmp::max(acc, 0),
    };
    let _msg = format!("done: {}", adjusted);
    loop {
        if adjusted >= 0 {
            break;
        }
    }
    Ok(adjusted)
}
"#;
    let tier_c_fn = parse_rust_fn_permissive(tier_c_src).expect("Tier-C permissive parse");
    tier_c_fn.validate().expect("Tier-C fn validates");
    assert!(
        count_op(&tier_c_fn, |op| matches!(op, Op::HostEffect { .. })) >= 3,
        "expected HostEffect barriers for method/macro/if-let/Ok calls"
    );
    assert!(
        count_op(&tier_c_fn, |op| matches!(op, Op::BoundsCheck { .. })) >= 1,
        "expected real BoundsCheck in guarded slice loop"
    );
}

#[test]
fn law_permissive_counterfactual_no_phantom_guards() {
    let unguarded_src = r#"
pub fn unguarded_after_host(xs: &[i64], idx: usize, a: i64, b: i64, sh: u32) -> i64 {
    let h = std::hint::black_box(a);
    let v = xs[idx];
    let q = v / b;
    let s = (h as u32) << sh;
    q.wrapping_add(i64::from(s))
}
"#;
    let guarded_src = r#"
pub fn guarded_after_host(xs: &[i64], idx: usize, a: i64, b: i64, sh: u32) -> i64 {
    let h = std::hint::black_box(a);
    if idx < xs.len() && b != 0 && sh < 32 {
        let v = xs[idx];
        let q = v / b;
        let s = (h as u32) << sh;
        q.wrapping_add(i64::from(s))
    } else {
        0
    }
}
"#;

    let count_unguarded_partials = |func: &Function| -> (usize, usize, usize, usize) {
        let mut bc = 0usize;
        let mut div = 0usize;
        let mut shl = 0usize;
        let mut unguarded_div_shl = 0usize;
        for reg in &func.regions {
            for &nid in &reg.nodes {
                match func.nodes[nid].op {
                    Op::BoundsCheck { .. } => bc += 1,
                    Op::Div(..) => {
                        div += 1;
                        if !reg.proof_guards.contains_key(&nid) {
                            unguarded_div_shl += 1;
                        }
                    }
                    Op::Shl(..) => {
                        shl += 1;
                        if !reg.proof_guards.contains_key(&nid) {
                            unguarded_div_shl += 1;
                        }
                    }
                    _ => {}
                }
            }
        }
        (bc, div, shl, unguarded_div_shl)
    };

    // Tier C counterfactual: unguarded post-HostEffect hazards emit real ops with NO fake guard.
    let unguarded_fe = parse_rust_fn_permissive(unguarded_src).expect("Tier-C unguarded parse");
    let guarded_fe = parse_rust_fn_permissive(guarded_src).expect("Tier-C guarded parse");
    let (u_bc, u_div, u_shl, u_no_guard) = count_unguarded_partials(&unguarded_fe);
    let (g_bc, g_div, g_shl, g_no_guard) = count_unguarded_partials(&guarded_fe);
    assert!(u_bc >= 1 && u_div >= 1 && u_shl >= 1);
    assert!(g_bc >= 1 && g_div >= 1 && g_shl >= 1);
    assert!(
        u_no_guard >= 2,
        "unguarded div/shl must have NO phantom proof_guard"
    );
    assert_eq!(
        g_no_guard, 0,
        "guarded div/shl must carry real dominating guard"
    );
    assert_ne!(u_no_guard, g_no_guard);

    // Tier A/B MIR permissive counterfactual: unguarded post-HostEffect emits real BoundsCheck/Div/Shl
    // and fails closed at runtime on OOB / Div0 / ShiftOverflow with no phantom guard bypass.
    let unguarded_mir_mod = compile_source_via_rustc_mir_permissive("unguarded_mir", unguarded_src)
        .expect("permissive MIR unguarded");
    let guarded_mir_mod = compile_source_via_rustc_mir_permissive("guarded_mir", guarded_src)
        .expect("permissive MIR guarded");
    let unguarded_mir_fn = unguarded_mir_mod
        .functions
        .iter()
        .find(|f| f.name == "unguarded_after_host")
        .expect("unguarded_after_host present");
    let guarded_mir_fn = guarded_mir_mod
        .functions
        .iter()
        .find(|f| f.name == "guarded_after_host")
        .expect("guarded_after_host present");
    assert!(count_op(unguarded_mir_fn, |op| matches!(op, Op::HostEffect { .. })) >= 1);
    assert!(count_op(unguarded_mir_fn, |op| matches!(op, Op::BoundsCheck { .. })) >= 1);
    assert!(count_op(unguarded_mir_fn, |op| matches!(op, Op::Div(..))) >= 1);
    assert!(count_op(unguarded_mir_fn, |op| matches!(op, Op::Shl(..))) >= 1);
    for reg in &unguarded_mir_fn.regions {
        for &g in reg.proof_guards.values() {
            assert!(
                matches!(
                    unguarded_mir_fn.nodes[g].op,
                    Op::BoundsCheck { .. } | Op::SafetyAssert { .. }
                ),
                "unguarded MIR must never attach a phantom Cmp/ConstInt guard, got {:?}",
                unguarded_mir_fn.nodes[g].op
            );
        }
    }
    let oob_err = unguarded_mir_fn.eval(&[10, 7, 2, 1], &mut [vec![1, 2, 3]]);
    let div_err = unguarded_mir_fn.eval(&[0, 7, 0, 1], &mut [vec![1, 2, 3]]);
    let sh_err = unguarded_mir_fn.eval(&[0, 7, 2, 32], &mut [vec![1, 2, 3]]);
    let ok_guarded = guarded_mir_fn.eval(&[10, 7, 0, 32], &mut [vec![1, 2, 3]]);
    assert!(
        matches!(
            oob_err,
            Err(DangerSignal::FaultOob { .. } | DangerSignal::TcbRefinementFailure { .. })
        ),
        "got {oob_err:?}"
    );
    assert!(
        matches!(
            div_err,
            Err(DangerSignal::FaultDiv0 { .. } | DangerSignal::TcbRefinementFailure { .. })
        ),
        "got {div_err:?}"
    );
    assert!(
        matches!(
            sh_err,
            Err(DangerSignal::FaultShift { .. } | DangerSignal::TcbRefinementFailure { .. })
        ),
        "got {sh_err:?}"
    );
    assert_eq!(ok_guarded, Ok(vec![0]));
    assert_ne!(oob_err.is_ok(), ok_guarded.is_ok());

    // Also verify permissive MIR parsing on an explicit SwitchInt + Drop MIR snippet.
    let raw_mir = r#"
fn mir_switch_drop(_1: i64, _2: &mut i64) -> i64 {
    let mut _0: i64;
    let mut _3: i64;
    bb0: {
        switchInt(copy _1) -> [0: bb1, 1: bb2, 2: bb3, otherwise: bb4];
    }
    bb1: {
        _0 = const 10_i64;
        goto -> bb5;
    }
    bb2: {
        _0 = const 20_i64;
        goto -> bb5;
    }
    bb3: {
        _0 = const 30_i64;
        goto -> bb5;
    }
    bb4: {
        _3 = external_helper(copy _1) -> [return: bb6, unwind: bb7];
    }
    bb5: {
        return;
    }
    bb6: {
        _0 = copy _3;
        drop(_2) -> [return: bb5, unwind continue];
    }
    bb7 (cleanup): {
        resume;
    }
}
"#;
    let parsed = parse_mir_module_permissive(raw_mir).expect("raw permissive MIR");
    let f = &parsed.functions[0];
    f.validate().expect("raw MIR fn validates");
    assert!(count_op(f, |op| matches!(op, Op::Gamma { .. })) >= 3);
    assert!(count_op(f, |op| matches!(op, Op::HostEffect { .. })) >= 2);
}

#[test]
fn law_batch_crate_mir_zero_ir_coverage() {
    let zero_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lowered = compile_crate_via_rustc_mir(zero_dir).expect("batch zero MIR");
    assert!(
        lowered.len() >= 15,
        "expected substantial MIR function coverage across zero, got {}",
        lowered.len()
    );
    let mut host_fx_fns = 0usize;
    for (name, func) in &lowered {
        func.validate()
            .unwrap_or_else(|e| panic!("zero MIR fn `{name}` failed validate: {e}"));
        if count_op(func, |op| matches!(op, Op::HostEffect { .. })) > 0 {
            host_fx_fns += 1;
        }
    }
    assert!(
        host_fx_fns >= 5,
        "expected real Op::HostEffect nodes across zero MIR functions, got {host_fx_fns}"
    );
    assert!(zero::fe::mir_bridge::cached_mir_crate_count() >= 1);

    // Also verify `parse_mir_crate_text` directly on a multi-function MIR crate dump.
    let crate_dump = r#"
fn alpha(_1: i64) -> i64 {
    let mut _0: i64;
    bb0: {
        _0 = Add(copy _1, const 1_i64);
        return;
    }
}
fn beta(_1: i64) -> i64 {
    let mut _0: i64;
    bb0: {
        _0 = ext_call(copy _1) -> [return: bb1, unwind continue];
    }
    bb1: {
        return;
    }
}
"#;
    let crate_fns = parse_mir_crate_text(crate_dump).expect("parse_mir_crate_text");
    assert_eq!(crate_fns.len(), 2);
    assert!(count_op(&crate_fns[1].1, |op| matches!(op, Op::HostEffect { .. })) >= 1);
}

#[test]
fn law_batch_crate_mir_all_workspace_crates() {
    let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lowered = compile_crate_via_rustc_mir(crate_root)
        .unwrap_or_else(|e| panic!("batch MIR failed on unified zero crate: {e}"));
    assert!(
        !lowered.is_empty(),
        "expected non-empty MIR functions for unified zero crate"
    );
}

#[test]
fn law_cyclic_and_deep_mir_cfg_fails_closed() {
    let irreducible_cycle = r#"
fn irred_cycle(_1: i64) -> i64 {
    let mut _0: i64;
    bb0: {
        switchInt(copy _1) -> [0: bb1, otherwise: bb2];
    }
    bb1: {
        _0 = Add(copy _1, const 1_i64);
        switchInt(copy _1) -> [1: bb2, otherwise: bb3];
    }
    bb2: {
        _0 = Add(copy _1, const 2_i64);
        switchInt(copy _1) -> [2: bb1, otherwise: bb3];
    }
    bb3: {
        return;
    }
}
"#;
    let err = zero::fe::parse_mir_module(irreducible_cycle)
        .expect_err("irreducible MIR SwitchInt cycle must fail closed instead of overflowing");
    assert!(
        err.to_string().contains("recursion depth") || err.to_string().contains("step budget"),
        "unexpected error for irreducible cycle: {err}"
    );

    let deep_deref = "*".repeat(40);
    let deep_place_mir = format!(
        "fn deep_place(_1: i64) -> i64 {{\n    let mut _0: i64;\n    bb0: {{\n        _0 = copy {deep_deref}_1;\n        return;\n    }}\n}}\n"
    );
    let place_err = zero::fe::parse_mir_module(&deep_place_mir)
        .expect_err("deeply nested MIR place must fail closed");
    assert!(
        place_err.to_string().contains("recursion depth"),
        "unexpected error for deep place: {place_err}"
    );
}
