//! Canonical benchmark kernels, safety defect test cases, and reference Rust evaluators.

#![forbid(unsafe_code)]

use crate::ir::{
    BufAccess, BufDecl, CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind, ValueDomain,
};

#[derive(Clone, Copy, Debug)]
pub struct BenchKernelSpec {
    pub name: &'static str,
    pub source: &'static str,
    pub is_cyclic: bool,
}

const fn ks(name: &'static str, source: &'static str, is_cyclic: bool) -> BenchKernelSpec {
    BenchKernelSpec {
        name,
        source,
        is_cyclic,
    }
}

pub const BACKWARD_DEQUE_IDX_SRC: &str = r#"
/// @domain elem_idx: 0..=1000000, elem_idx_last: 0..=1000000
pub fn backward_deque_idx(elem_idx: &[u64; 8], elem_idx_last: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = elem_idx_last[k].wrapping_sub(elem_idx[k]) % 9223372036854775807u64;
    }
}
"#;

pub const BYTE_CMP_CT_SRC: &str = r#"
pub fn byte_cmp_ct(lhs: &[u8; 8], rhs: &[u8; 8], out: &mut [u8; 8]) {
    for k in 0..8usize {
        let diff = lhs[k] ^ rhs[k];
        out[k] = if diff < 1 { 1u8 } else { 0u8 };
    }
}
"#;

pub const IDCT8_1D_COMBINE_SRC: &str = r#"
/// @domain even: -70000000000..=70000000000, odd: -70000000000..=70000000000
pub fn idct8_1d_combine(even: &[i64; 4], odd: &[i64; 4], out: &mut [i32; 8]) {
    for k in 0..4usize {
        let a = even[k];
        let b = odd[k];
        if a >= -70_000_000_000 && b >= -70_000_000_000 && a <= 70_000_000_000 && b <= 70_000_000_000 {
            let s = a + b;
            let d = a - b;
            out[k] = if s > 2_147_483_647 { 2_147_483_647 } else if s < -2_147_483_648 { -2_147_483_648 } else { s as i32 };
            out[7 - k] = if d > 2_147_483_647 { 2_147_483_647 } else if d < -2_147_483_648 { -2_147_483_648 } else { d as i32 };
        } else {
            out[k] = 0;
            out[7 - k] = 0;
        }
    }
}
"#;

pub const RANS_REFILL_BRANCHLESS_SRC: &str = r#"
/// @domain next: 0..=4294967295, word: 0..=65535
pub fn rans_refill_branchless(next: u32, word: u16) -> (u32, usize) {
    let need = if next < 32_768 { 1u32 } else { 0u32 };
    let mask = 0u32.wrapping_sub(need);
    let refill = (next << 16) | (word as u32);
    let state = next ^ ((refill ^ next) & mask);
    (state, (need as usize) << 1)
}
"#;

pub const ZCC_PAETH_PRED8_SRC: &str = r#"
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

pub const ZCC_ZIGZAG_U8_8_SRC: &str = r#"
/// @domain err: -128..=127
pub fn zcc_zigzag_u8_8(err: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = ((err[k] << 1) ^ (err[k] >> 7)) & 255;
    }
}
"#;

pub const WTX_MASK_XOR8_U32_SRC: &str = r#"
pub fn wtx_mask_xor8_u32(src: &[u32; 8], out: &mut [u32; 8], mask: u32) {
    for k in 0..8usize {
        out[k] = src[k] ^ mask;
    }
}
"#;

pub const DAY_OF_YEAR_BITS_SRC: &str = r#"
pub fn day_of_year_bits(rest_num: &[u64; 8], out: &mut [u16; 8]) {
    for k in 0..8usize {
        out[k] = ((rest_num[k] >> 47) & 511) as u16;
    }
}
"#;

pub const CYCLIC_SLICE_ACC_SRC: &str = r#"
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

pub const FOUR_DEFECT_UNSAFE_SRC: &str = r#"
pub fn defect_oob(arr: &[u64; 16], i: usize) -> u64 { arr[i] }
pub fn defect_div0(x: i64, d: i64) -> i64 { x / d }
pub fn defect_shift(x: u64, s: u32) -> u64 { x << s }
pub fn defect_uninit_or_guard(arr: &[u64; 16], i: usize) -> u64 { if i < 16 { arr[i] } else { 0 } }
"#;

pub const BENCH_KERNELS: &[BenchKernelSpec] = &[
    ks("backward_deque_idx", BACKWARD_DEQUE_IDX_SRC, false),
    ks("byte_cmp_ct", BYTE_CMP_CT_SRC, false),
    ks("idct8_1d_combine", IDCT8_1D_COMBINE_SRC, false),
    ks("rans_refill_branchless", RANS_REFILL_BRANCHLESS_SRC, false),
    ks("zcc_paeth_pred8", ZCC_PAETH_PRED8_SRC, false),
    ks("zcc_zigzag_u8_8", ZCC_ZIGZAG_U8_8_SRC, false),
    ks("wtx_mask_xor8_u32", WTX_MASK_XOR8_U32_SRC, false),
    ks("cyclic_slice_acc", CYCLIC_SLICE_ACC_SRC, true),
];

pub const H2H_BENCH_KERNELS: &[BenchKernelSpec] = &[
    ks("backward_deque_idx", BACKWARD_DEQUE_IDX_SRC, false),
    ks("byte_cmp_ct", BYTE_CMP_CT_SRC, false),
    ks("idct8_1d_combine", IDCT8_1D_COMBINE_SRC, false),
    ks("rans_refill_branchless", RANS_REFILL_BRANCHLESS_SRC, false),
    ks("zcc_paeth_pred8", ZCC_PAETH_PRED8_SRC, false),
    ks("zcc_zigzag_u8_8", ZCC_ZIGZAG_U8_8_SRC, false),
    ks("wtx_mask_xor8_u32", WTX_MASK_XOR8_U32_SRC, false),
    ks("day_of_year_bits", DAY_OF_YEAR_BITS_SRC, false),
    ks("cyclic_slice_acc", CYCLIC_SLICE_ACC_SRC, true),
];

pub fn ref_backward_deque_idx(a: &[u64; 8], b: &[u64; 8], out: &mut [u64; 8]) {
    const MERSENNE_63: u64 = (1u64 << 63) - 1;
    for k in 0..8 {
        let x = b[k].wrapping_sub(a[k]);
        let s = (x & MERSENNE_63) + (x >> 63);
        out[k] = if s >= MERSENNE_63 { s - MERSENNE_63 } else { s };
    }
}

pub fn ref_byte_cmp_ct(lhs: &[u8; 8], rhs: &[u8; 8], out: &mut [u8; 8]) {
    for k in 0..8 {
        out[k] = u8::from((lhs[k] ^ rhs[k]) < 1);
    }
}

fn sat_i32(v: i64) -> i32 {
    if v > 2_147_483_647 {
        2_147_483_647
    } else if v < -2_147_483_648 {
        -2_147_483_648
    } else {
        v as i32
    }
}

pub fn ref_idct8_1d_combine(even: &[i64; 4], odd: &[i64; 4], out: &mut [i32; 8]) {
    let lim = -70_000_000_000..=70_000_000_000;
    for k in 0..4 {
        let (a, b) = (even[k], odd[k]);
        let ok = lim.contains(&a) && lim.contains(&b);
        out[k] = if ok { sat_i32(a + b) } else { 0 };
        out[7 - k] = if ok { sat_i32(a - b) } else { 0 };
    }
}

pub const fn ref_rans_refill_branchless(next: u32, word: u16) -> (u32, usize) {
    let need = if next < 32_768 { 1u32 } else { 0u32 };
    let mask = 0u32.wrapping_sub(need);
    let refill = (next << 16) | (word as u32);
    (next ^ ((refill ^ next) & mask), (need as usize) << 1)
}

pub fn ref_zcc_paeth_pred8(w: &[i32; 8], n: &[i32; 8], nw: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8 {
        let (dn, dw) = (n[k] - nw[k], w[k] - nw[k]);
        let (pa, pb, pc) = (dn.max(-dn), dw.max(-dw), (dw + dn).max(-(dw + dn)));
        let (mab, mac, mbc) = (
            (pa - pb - 1) >> 31,
            (pa - pc - 1) >> 31,
            (pb - pc - 1) >> 31,
        );
        let n_or_nw = nw[k] ^ ((n[k] ^ nw[k]) & mbc);
        out[k] = n_or_nw ^ ((w[k] ^ n_or_nw) & (mab & mac));
    }
}

pub fn ref_zcc_zigzag_u8_8(err: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8 {
        out[k] = ((err[k] << 1) ^ (err[k] >> 7)) & 255;
    }
}

pub fn ref_wtx_mask_xor8_u32(src: &[u32; 8], out: &mut [u32; 8], mask: u32) {
    for k in 0..8 {
        out[k] = src[k] ^ mask;
    }
}

pub fn ref_day_of_year_bits(rest_num: &[u64; 8], out: &mut [u16; 8]) {
    for k in 0..8 {
        out[k] = ((rest_num[k] >> 47) & 511) as u16;
    }
}

pub trait WrappingAffine3: Copy {
    fn affine3_step(acc: Self, x: Self) -> Self;
}

impl WrappingAffine3 for i64 {
    fn affine3_step(acc: Self, x: Self) -> Self {
        acc.wrapping_add(x.wrapping_mul(3).wrapping_add(1))
    }
}

impl WrappingAffine3 for i32 {
    fn affine3_step(acc: Self, x: Self) -> Self {
        acc.wrapping_add(x.wrapping_mul(3).wrapping_add(1))
    }
}

#[must_use]
pub fn fold_affine3_acc<T: WrappingAffine3 + Default>(xs: &[T], n: usize) -> T {
    xs.iter()
        .take(n)
        .copied()
        .fold(T::default(), T::affine3_step)
}

#[must_use]
pub fn ref_cyclic_slice_acc(xs: &[i64], n: usize) -> i64 {
    fold_affine3_acc(xs, n)
}

#[must_use]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn push_region_op_and_project(
    f: &mut Function,
    parent: RegionId,
    node_ty: ElemTy,
    op: Op,
    out_tys: &[ElemTy],
    proj_indices: &[usize],
    link_regions: impl FnOnce(&mut Function, NodeId),
) -> Vec<NodeId> {
    let owner = f.push_node(parent, node_ty, op);
    link_regions(f, owner);
    let mut projs = Vec::with_capacity(proj_indices.len());
    for &index in proj_indices {
        let ty = out_tys[index];
        projs.push(f.push_node(parent, ty, Op::Project { owner, index }));
    }
    projs
}

pub(crate) fn build_theta_in_region<F>(
    f: &mut Function,
    parent: RegionId,
    inputs: Vec<NodeId>,
    arg_tys: &[ElemTy],
    theta_ty: ElemTy,
    proj_indices: &[usize],
    build_body: F,
) -> Vec<NodeId>
where
    F: FnOnce(&mut Function, RegionId, &[NodeId]) -> Vec<NodeId>,
{
    let body = f.new_region(parent, RegionKind::ThetaBody { theta_node: 0 });
    let args: Vec<_> = arg_tys
        .iter()
        .map(|&t| f.add_region_arg(body, t, None))
        .collect();
    let res = build_body(f, body, &args);
    f.set_results(body, res);
    let op = Op::Theta {
        inputs,
        body,
        output_tys: arg_tys.to_vec(),
    };
    push_region_op_and_project(f, parent, theta_ty, op, arg_tys, proj_indices, |f, th| {
        f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    })
}

pub(crate) struct GammaIfElseSpec<'a> {
    pub parent: RegionId,
    pub pred: NodeId,
    pub inputs: Vec<NodeId>,
    pub arg_tys: &'a [ElemTy],
    pub output_tys: &'a [ElemTy],
    pub gamma_ty: ElemTy,
    pub proj_indices: &'a [usize],
}

pub(crate) fn build_gamma_if_else_raw<F0, F1>(
    f: &mut Function,
    s: GammaIfElseSpec<'_>,
    on_false: F0,
    on_true: F1,
) -> Vec<NodeId>
where
    F0: FnOnce(&mut Function, RegionId, &[NodeId]) -> Vec<NodeId>,
    F1: FnOnce(&mut Function, RegionId, &[NodeId]) -> Vec<NodeId>,
{
    let mk_br = |f: &mut Function, idx: usize| {
        let br = f.new_region(
            s.parent,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: idx,
            },
        );
        let args: Vec<_> = s
            .arg_tys
            .iter()
            .map(|&t| f.add_region_arg(br, t, None))
            .collect();
        (br, args)
    };
    let (br0, a0) = mk_br(f, 0);
    let r0 = on_false(f, br0, &a0);
    f.set_results(br0, r0);
    let (br1, a1) = mk_br(f, 1);
    let r1 = on_true(f, br1, &a1);
    f.set_results(br1, r1);
    let op = Op::Gamma {
        pred: s.pred,
        inputs: s.inputs,
        branches: vec![br0, br1],
        output_tys: s.output_tys.to_vec(),
    };
    push_region_op_and_project(
        f,
        s.parent,
        s.gamma_ty,
        op,
        s.output_tys,
        s.proj_indices,
        |f, gm| {
            f.regions[br0].kind = RegionKind::GammaBranch {
                gamma_node: gm,
                branch_idx: 0,
            };
            f.regions[br1].kind = RegionKind::GammaBranch {
                gamma_node: gm,
                branch_idx: 1,
            };
        },
    )
}

#[must_use]
pub fn build_cyclic_slice_acc_ir() -> Function {
    use ElemTy::{Bool, I64, MemToken, U64};
    let mut f = Function::new("cyclic_slice_acc");
    let buf = f.add_buf(BufDecl {
        id: 0,
        name: "xs".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: I64,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let np = f.add_param("n", U64, ValueDomain::range(0, i128::from(i64::MAX)));
    f.return_tys = vec![I64];
    let r = f.root_region;
    let m0 = f.push_node(r, MemToken, Op::MemInit);
    let len = f.push_node(r, U64, Op::SliceLen(buf));
    let (z, one, thr) = (
        f.push_node(r, I64, Op::ConstInt(0)),
        f.push_node(r, I64, Op::ConstInt(1)),
        f.push_node(r, I64, Op::ConstInt(3)),
    );
    let cond = f.push_node(r, Bool, Op::Cmp(CmpKind::Lt, np, len));
    let bnd = f.push_node(
        r,
        U64,
        Op::Select {
            cond,
            t_val: np,
            f_val: len,
        },
    );
    let pred = f.push_node(r, Bool, Op::Cmp(CmpKind::Lt, z, bnd));
    let gtys = [MemToken, I64, I64, I64, U64];
    let ttys = [I64, I64, U64, I64, I64, MemToken];
    let spec = GammaIfElseSpec {
        parent: r,
        pred,
        inputs: vec![m0, z, one, thr, bnd],
        arg_tys: &gtys,
        output_tys: &[I64],
        gamma_ty: I64,
        proj_indices: &[0],
    };
    let out = build_gamma_if_else_raw(
        &mut f,
        spec,
        |f, br, _| vec![f.push_node(br, I64, Op::ConstInt(0))],
        |f, br, a| {
            let inp = vec![a[1], a[1], a[4], a[2], a[3], a[0]];
            build_theta_in_region(f, br, inp, &ttys, I64, &[1], |f, bd, b| {
                let v = f.push_node(
                    bd,
                    I64,
                    Op::Load {
                        mem: b[5],
                        buf,
                        idx: b[0],
                    },
                );
                let sc = f.push_node(bd, I64, Op::Mul(v, b[4]));
                let tm = f.push_node(bd, I64, Op::Add(sc, b[3]));
                let na = f.push_node(bd, I64, Op::Add(b[1], tm));
                let ni = f.push_node(bd, I64, Op::Add(b[0], b[3]));
                let ct = f.push_node(bd, Bool, Op::Cmp(CmpKind::Lt, ni, b[2]));
                vec![ct, ni, na, b[2], b[3], b[4], b[5]]
            })
        },
    );
    f.set_results(r, out);
    f
}
