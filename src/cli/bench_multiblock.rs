//! Multi-block strip-mined slice benchmark kernels (`N = 64, 256, 1024, 4096`)
//! and deterministic Zen 2 cycle/element accounting helpers.

#![forbid(unsafe_code)]

use crate::ir::{
    BufAccess, BufDecl, CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind, ValueDomain,
};

use crate::cli::bench_kernels::{
    GammaIfElseSpec, build_gamma_if_else_raw, build_theta_in_region, fold_affine3_acc,
};

/// Slice lengths evaluated for strip-mined AVX2 loop amortization.
pub const MULTIBLOCK_LENS: &[usize] = &[64, 256, 1024, 4096];

/// Counted `i32` slice affine-accumulation kernel (`k = 16` lanes in AVX2 2x8 unroll).
pub const SLICE_ACC_I32_SRC: &str = r#"
pub fn slice_acc_i32(xs: &[i32], n: usize) -> i32 {
    let mut acc = 0i32;
    let mut i = 0usize;
    while i < n && i < xs.len() {
        acc = acc.wrapping_add(xs[i].wrapping_mul(3).wrapping_add(1));
        i += 1;
    }
    acc
}
"#;

/// Counted `u32` slice XOR-map kernel (`k = 16` lanes in AVX2 2x8 unroll).
pub const SLICE_XOR_MAP_U32_SRC: &str = r#"
pub fn slice_xor_map_u32(src: &[u32], out: &mut [u32], n: usize, mask: u32) -> usize {
    let mut i = 0usize;
    while i < n && i < src.len() && i < out.len() {
        out[i] = src[i] ^ mask;
        i += 1;
    }
    i
}
"#;

/// Reference Rust evaluation of `slice_acc_i32`.
#[must_use]
pub fn ref_slice_acc_i32(xs: &[i32], n: usize) -> i32 {
    fold_affine3_acc(xs, n)
}

/// Reference Rust evaluation of `slice_xor_map_u32`.
pub fn ref_slice_xor_map_u32(src: &[u32], out: &mut [u32], n: usize, mask: u32) -> usize {
    let mut i = 0usize;
    while i < n && i < src.len() && i < out.len() {
        out[i] = src[i] ^ mask;
        i += 1;
    }
    i
}

/// Deterministic `i64` test vector of length `n` for multi-block benchmarks.
#[must_use]
pub fn gen_i64_inputs(n: usize) -> Vec<i64> {
    (0..n)
        .map(|k| ((k as i64).wrapping_mul(17) ^ 0x55) - 19)
        .collect()
}

/// Deterministic `i32` test vector of length `n` for multi-block benchmarks.
#[must_use]
pub fn gen_i32_inputs(n: usize) -> Vec<i32> {
    (0..n)
        .map(|k| ((k as i32).wrapping_mul(13) ^ 0x2B) - 7)
        .collect()
}

/// Deterministic `u32` test vector of length `n` for multi-block benchmarks.
#[must_use]
pub fn gen_u32_inputs(n: usize) -> Vec<u32> {
    (0..n)
        .map(|k| (k as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A)
        .collect()
}

/// Parses Zen 2 nominal base clock in GHz from `/proc/cpuinfo` (fallback `3.8 GHz` for Ryzen 9 3900X).
#[must_use]
pub fn detect_zen2_ghz() -> f64 {
    if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in info.lines() {
            if let Some(rest) = line.strip_prefix("model name")
                && let Some(ghz_pos) = rest.find("GHz")
            {
                let before = rest[..ghz_pos].trim();
                if let Some(tok) = before.split_whitespace().last()
                    && let Ok(ghz) = tok.parse::<f64>()
                    && ghz > 0.5
                    && ghz < 10.0
                {
                    return ghz;
                }
            }
        }
    }
    3.8
}

struct CountedGammaThetaSpec<'a> {
    name: &'a str,
    bufs: &'a [(&'a str, BufAccess, ElemTy, Option<usize>, ValueDomain)],
    n_ty: ElemTy,
    n_domain: ValueDomain,
    return_tys: &'a [ElemTy],
    gamma_out_tys: &'a [ElemTy],
    gamma_ty: ElemTy,
    gamma_proj: &'a [usize],
    theta_arg_tys: &'a [ElemTy],
    theta_proj: &'a [usize],
    body_consts: &'a [(ElemTy, i64)],
    iv_slot: usize,
    lim_slot: usize,
    cmp_kind: CmpKind,
    acc_before_iv: bool,
}

fn build_counted_gamma_theta_ir<FLim, FEmpty, FLoopInit, FBody>(
    spec: CountedGammaThetaSpec<'_>,
    build_lim_and_guard: FLim,
    on_empty: FEmpty,
    loop_init: FLoopInit,
    build_body: FBody,
) -> Function
where
    FLim: FnOnce(&mut Function, RegionId, &[u8], NodeId) -> (NodeId, NodeId),
    FEmpty: FnOnce(&mut Function, RegionId, &[NodeId]) -> Vec<NodeId>,
    FLoopInit: FnOnce(&mut Function, RegionId, &[NodeId]) -> Vec<NodeId>,
    FBody: FnOnce(&mut Function, RegionId, &[u8], &[NodeId], &[NodeId]) -> (NodeId, Option<NodeId>),
{
    let mut f = Function::new(spec.name);
    let buf_ids: Vec<u8> = spec
        .bufs
        .iter()
        .enumerate()
        .map(|(i, &(bname, access, elem_ty, static_len, domain))| {
            f.add_buf(BufDecl {
                id: i as u8,
                name: bname.to_owned(),
                access,
                elem_ty,
                lanes: 0,
                static_len,
                domain,
                pre_init: true,
                alias_group: i as u16,
            })
        })
        .collect();
    let n_param = f.add_param("n", spec.n_ty, spec.n_domain);
    f.return_tys = spec.return_tys.to_vec();

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let (lim, guard) = build_lim_and_guard(&mut f, r, &buf_ids, n_param);
    let gamma_arg_tys = [ElemTy::MemToken, spec.n_ty];
    let gamma_proj = build_gamma_if_else_raw(
        &mut f,
        GammaIfElseSpec {
            parent: r,
            pred: guard,
            inputs: vec![mem0, lim],
            arg_tys: &gamma_arg_tys,
            output_tys: spec.gamma_out_tys,
            gamma_ty: spec.gamma_ty,
            proj_indices: spec.gamma_proj,
        },
        on_empty,
        |f, br_loop, bl| {
            let theta_inputs = loop_init(f, br_loop, bl);
            build_theta_in_region(
                f,
                br_loop,
                theta_inputs,
                spec.theta_arg_tys,
                spec.gamma_ty,
                spec.theta_proj,
                |f, body, tb| {
                    let cs: Vec<NodeId> = spec
                        .body_consts
                        .iter()
                        .map(|&(ty, v)| f.push_node(body, ty, Op::ConstInt(v)))
                        .collect();
                    let (next_mem, next_acc) = build_body(f, body, &buf_ids, tb, &cs);
                    let next_i = f.push_node(body, spec.n_ty, Op::Add(tb[spec.iv_slot], cs[0]));
                    let cont = f.push_node(
                        body,
                        ElemTy::Bool,
                        Op::Cmp(spec.cmp_kind, next_i, tb[spec.lim_slot]),
                    );
                    if spec.acc_before_iv {
                        vec![
                            cont,
                            next_mem,
                            next_i,
                            next_acc.expect("acc"),
                            tb[spec.lim_slot],
                        ]
                    } else {
                        vec![cont, next_mem, next_i, tb[spec.lim_slot]]
                    }
                },
            )
        },
    );
    f.set_results(
        r,
        if spec.return_tys.is_empty() {
            Vec::new()
        } else {
            gamma_proj
        },
    );
    f
}

/// Builds a strip-mined-ready RVSDG `Function` for `acc += xs[i] * 3 + 1` over `ElemTy::I64`
/// (`cyclic_slice_acc`, `k = 8` AVX2 lanes) or `ElemTy::I32` (`slice_acc_i32`, `k = 16` lanes).
#[must_use]
pub fn build_strip_mined_slice_acc_ir(name: &str, elem_ty: ElemTy) -> Function {
    let bufs = [(
        "xs",
        BufAccess::ReadOnly,
        elem_ty,
        None,
        ValueDomain::range(-100_000, 100_000),
    )];
    let return_tys = [elem_ty];
    let gamma_out_tys = [ElemTy::MemToken, elem_ty];
    let theta_arg_tys = [ElemTy::MemToken, ElemTy::I64, elem_ty, ElemTy::I64];
    let body_consts = [(ElemTy::I64, 1), (elem_ty, 1), (elem_ty, 3)];
    build_counted_gamma_theta_ir(
        CountedGammaThetaSpec {
            name,
            bufs: &bufs,
            n_ty: ElemTy::I64,
            n_domain: ValueDomain::range(0, 1_000_000),
            return_tys: &return_tys,
            gamma_out_tys: &gamma_out_tys,
            gamma_ty: elem_ty,
            gamma_proj: &[1],
            theta_arg_tys: &theta_arg_tys,
            theta_proj: &[0, 2],
            body_consts: &body_consts,
            iv_slot: 1,
            lim_slot: 3,
            cmp_kind: CmpKind::Lt,
            acc_before_iv: true,
        },
        |f, r, bufs, n_param| {
            let len_xs = f.push_node(r, ElemTy::I64, Op::SliceLen(bufs[0]));
            let lim = f.push_node(r, ElemTy::I64, Op::Min(n_param, len_xs));
            let c0_u = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
            let guard = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Gt, lim, c0_u));
            (lim, guard)
        },
        |f, br_zero, bz| {
            let bz_z = f.push_node(br_zero, elem_ty, Op::ConstInt(0));
            vec![bz[0], bz_z]
        },
        |f, br_loop, bl| {
            let bl_i0 = f.push_node(br_loop, ElemTy::I64, Op::ConstInt(0));
            let bl_acc0 = f.push_node(br_loop, elem_ty, Op::ConstInt(0));
            vec![bl[0], bl_i0, bl_acc0, bl[1]]
        },
        |f, body, bufs, tb, cs| {
            let x_val = f.push_node(
                body,
                elem_ty,
                Op::Load {
                    mem: tb[0],
                    buf: bufs[0],
                    idx: tb[1],
                },
            );
            let mul3 = f.push_node(body, elem_ty, Op::Mul(x_val, cs[2]));
            let plus1 = f.push_node(body, elem_ty, Op::Add(mul3, cs[1]));
            let next_acc = f.push_node(body, elem_ty, Op::Add(tb[2], plus1));
            (tb[0], Some(next_acc))
        },
    )
}

/// Builds a strip-mined-ready RVSDG `Function` for `out[i] = src[i] ^ mask` (`ElemTy::U32`,
/// `k = 16` AVX2 lanes).
#[must_use]
pub fn build_strip_mined_slice_xor_map_u32_ir(static_n: Option<usize>) -> Function {
    let mut f = Function::new("slice_xor_map_u32");
    let b_src = f.add_buf(BufDecl {
        id: 0,
        name: "src".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U32,
        lanes: 0,
        static_len: static_n,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let b_out = f.add_buf(BufDecl {
        id: 1,
        name: "out".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::U32,
        lanes: 0,
        static_len: static_n,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 1,
    });
    let n_param = f.add_param("n", ElemTy::I64, ValueDomain::range(1, 1_000_000));
    let mask_param = f.add_param("mask", ElemTy::U32, ValueDomain::top());
    f.return_tys = Vec::new();

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len_src = f.push_node(r, ElemTy::I64, Op::SliceLen(b_src));
    let len_out = f.push_node(r, ElemTy::I64, Op::SliceLen(b_out));
    let lim0 = f.push_node(r, ElemTy::I64, Op::Min(n_param, len_src));
    let lim = f.push_node(r, ElemTy::I64, Op::Min(lim0, len_out));
    let i0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));

    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let tb_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let tb_i = f.add_region_arg(body, ElemTy::I64, None);
    let tb_lim = f.add_region_arg(body, ElemTy::I64, None);
    let tb_mask = f.add_region_arg(body, ElemTy::U32, None);
    let bc1_u = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
    let val = f.push_node(
        body,
        ElemTy::U32,
        Op::Load {
            mem: tb_mem,
            buf: b_src,
            idx: tb_i,
        },
    );
    let xored = f.push_node(body, ElemTy::U32, Op::BitXor(val, tb_mask));
    let next_mem = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Store {
            mem: tb_mem,
            buf: b_out,
            idx: tb_i,
            val: xored,
        },
    );
    let next_i = f.push_node(body, ElemTy::I64, Op::Add(tb_i, bc1_u));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_i, tb_lim));
    f.set_results(body, vec![cont, next_mem, next_i, tb_lim, tb_mask]);

    let theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![mem0, i0, lim, mask_param],
            body,
            output_tys: vec![ElemTy::MemToken, ElemTy::I64, ElemTy::I64, ElemTy::U32],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    f.set_results(r, Vec::new());
    f
}

/// Deterministic `f32` matrix A (`m x k`) generator for SGEMM benchmarks.
#[must_use]
pub fn gen_sgemm_a(m: usize, k: usize) -> Vec<f32> {
    (0..(m * k))
        .map(|p| (((p * 7) % 19) as f32 - 9.0) * 0.125)
        .collect()
}

/// Deterministic `f32` matrix B (`k x n`) generator for SGEMM benchmarks.
#[must_use]
pub fn gen_sgemm_b(k: usize, n: usize) -> Vec<f32> {
    (0..(k * n))
        .map(|q| (((q * 11) % 17) as f32 - 8.0) * 0.125)
        .collect()
}

/// Cache-friendly `ikj` triple-loop `f32::mul_add` reference SGEMM (`C = A * B`).
pub fn ref_sgemm_ikj(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    c.fill(0.0);
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            let b_row = &b[p * n..(p + 1) * n];
            let c_row = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                c_row[j] = av.mul_add(b_row[j], c_row[j]);
            }
        }
    }
}

fn zip_map_u8(lhs: &[u8], rhs: &[u8], out: &mut [u8], n: usize, f: impl Fn(u8, u8) -> u8) {
    let lim = n.min(lhs.len()).min(rhs.len()).min(out.len());
    for i in 0..lim {
        out[i] = f(lhs[i], rhs[i]);
    }
}

/// Reference evaluation of `u8_theta_map_xor` (`out[i] = (lhs[i] ^ rhs[i]).wrapping_add(7)`).
pub fn ref_u8_theta_map_xor(lhs: &[u8], rhs: &[u8], out: &mut [u8], n: usize) {
    zip_map_u8(lhs, rhs, out, n, |a, b| (a ^ b).wrapping_add(7));
}

/// Reference evaluation of `byte_cmp_ct` across `n` lanes.
pub fn ref_byte_cmp_ct_n(lhs: &[u8], rhs: &[u8], out: &mut [u8]) {
    zip_map_u8(lhs, rhs, out, usize::MAX, |a, b| u8::from((a ^ b) < 1));
}

fn build_static_lane_kernel<FInit, FLane>(
    name: &str,
    lanes: u16,
    bufs: &[(&str, BufAccess, ElemTy, ValueDomain)],
    params: &[(&str, ElemTy, ValueDomain)],
    load_order: &[usize],
    init: FInit,
    mut emit_lane: FLane,
) -> Function
where
    FInit: FnOnce(&mut Function, RegionId, &[NodeId]) -> Vec<NodeId>,
    FLane: FnMut(&mut Function, RegionId, &[NodeId], &[NodeId]) -> NodeId,
{
    let mut f = Function::new(name);
    let mut buf_ids = Vec::with_capacity(bufs.len());
    let mut out_buf = 0u8;
    for (i, &(bname, access, elem_ty, domain)) in bufs.iter().enumerate() {
        let id = f.add_buf(BufDecl {
            id: i as u8,
            name: bname.to_owned(),
            access,
            elem_ty,
            lanes,
            static_len: Some(usize::from(lanes)),
            domain,
            pre_init: true,
            alias_group: i as u16,
        });
        if matches!(access, BufAccess::MutNoAlias) {
            out_buf = id;
        }
        buf_ids.push(id);
    }
    let param_ids: Vec<NodeId> = params
        .iter()
        .map(|&(pname, ty, dom)| f.add_param(pname, ty, dom))
        .collect();
    let r = f.root_region;
    let mut mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let extra = init(&mut f, r, &param_ids);
    for k in 0..i64::from(lanes) {
        let idx = f.push_node(r, ElemTy::U64, Op::ConstInt(k));
        let loads: Vec<NodeId> = load_order
            .iter()
            .map(|&bi| {
                f.push_node(
                    r,
                    bufs[bi].2,
                    Op::Load {
                        mem,
                        buf: buf_ids[bi],
                        idx,
                    },
                )
            })
            .collect();
        let val = emit_lane(&mut f, r, &loads, &extra);
        mem = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Store {
                mem,
                buf: out_buf,
                idx,
                val,
            },
        );
    }
    f.set_results(r, Vec::new());
    f
}

enum StaticLaneKind {
    ByteCmpCt128,
    BackwardDequeIdx16,
    WtxMaskXor32U32,
}

fn build_static_lane_ir(kind: StaticLaneKind) -> Function {
    let (name, lanes, bufs, params, load_order): (
        &str,
        u16,
        Vec<(&str, BufAccess, ElemTy, ValueDomain)>,
        Vec<(&str, ElemTy, ValueDomain)>,
        &[usize],
    ) = match kind {
        StaticLaneKind::ByteCmpCt128 => {
            let dom = ValueDomain::range(0, 255);
            (
                "byte_cmp_ct_128",
                128,
                vec![
                    ("lhs", BufAccess::ReadOnly, ElemTy::U8, dom),
                    ("rhs", BufAccess::ReadOnly, ElemTy::U8, dom),
                    ("out", BufAccess::MutNoAlias, ElemTy::U8, dom),
                ],
                Vec::new(),
                &[0, 1],
            )
        }
        StaticLaneKind::BackwardDequeIdx16 => {
            let dom = ValueDomain::range(0, 1_000_000);
            let out_dom = ValueDomain::range(0, i128::from(i64::MAX));
            (
                "backward_deque_idx_16",
                16,
                vec![
                    ("elem_idx", BufAccess::ReadOnly, ElemTy::U64, dom),
                    ("elem_idx_last", BufAccess::ReadOnly, ElemTy::U64, dom),
                    ("out", BufAccess::MutNoAlias, ElemTy::U64, out_dom),
                ],
                Vec::new(),
                &[1, 0],
            )
        }
        StaticLaneKind::WtxMaskXor32U32 => {
            let dom = ValueDomain::range(0, i128::from(u32::MAX));
            (
                "wtx_mask_xor_32_u32",
                32,
                vec![
                    ("src", BufAccess::ReadOnly, ElemTy::U32, dom),
                    ("dst", BufAccess::MutNoAlias, ElemTy::U32, dom),
                ],
                vec![("mask", ElemTy::U32, dom)],
                &[0],
            )
        }
    };
    build_static_lane_kernel(
        name,
        lanes,
        &bufs,
        &params,
        load_order,
        |f, r, param_ids| match kind {
            StaticLaneKind::ByteCmpCt128 => vec![
                f.push_node(r, ElemTy::U8, Op::ConstInt(1)),
                f.push_node(r, ElemTy::U8, Op::ConstInt(0)),
            ],
            StaticLaneKind::BackwardDequeIdx16 => Vec::new(),
            StaticLaneKind::WtxMaskXor32U32 => param_ids.to_vec(),
        },
        |f, r, loads, extra| match kind {
            StaticLaneKind::ByteCmpCt128 => {
                let diff = f.push_node(r, ElemTy::U8, Op::BitXor(loads[0], loads[1]));
                let cmp = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ult, diff, extra[0]));
                f.push_node(
                    r,
                    ElemTy::U8,
                    Op::Select {
                        cond: cmp,
                        t_val: extra[0],
                        f_val: extra[1],
                    },
                )
            }
            StaticLaneKind::BackwardDequeIdx16 => {
                let sub = f.push_node(r, ElemTy::U64, Op::Sub(loads[0], loads[1]));
                f.push_node(r, ElemTy::U64, Op::MersenneRem { val: sub, k: 63 })
            }
            StaticLaneKind::WtxMaskXor32U32 => {
                f.push_node(r, ElemTy::U32, Op::BitXor(loads[0], extra[0]))
            }
        },
    )
}

/// Builds a 4-block `u8x32` (`lanes = 128`) straight-line `byte_cmp_ct_128` RVSDG `Function`.
#[must_use]
pub fn build_byte_cmp_ct_128_ir() -> Function {
    build_static_lane_ir(StaticLaneKind::ByteCmpCt128)
}

/// Builds a 4-block `i64x4` (`lanes = 16`) `backward_deque_idx_16` RVSDG `Function`.
#[must_use]
pub fn build_backward_deque_idx_16_ir() -> Function {
    build_static_lane_ir(StaticLaneKind::BackwardDequeIdx16)
}

/// Builds a 4-block `u32x8` (`lanes = 32`) `wtx_mask_xor_32_u32` RVSDG `Function`.
#[must_use]
pub fn build_wtx_mask_xor_32_u32_ir() -> Function {
    build_static_lane_ir(StaticLaneKind::WtxMaskXor32U32)
}

/// Builds a counted `u8` `Op::Theta` map (`out[i] = (lhs[i] ^ rhs[i]).wrapping_add(7)`)
/// lowered by `zero-asm` onto `4 x u8x32` (`unroll_k = 128`) + scalar tail.
#[must_use]
pub fn build_u8_theta_map_xor_ir(static_n: Option<usize>) -> Function {
    let dom = ValueDomain::range(0, 255);
    let bufs = [
        ("lhs", BufAccess::ReadOnly, ElemTy::U8, static_n, dom),
        ("rhs", BufAccess::ReadOnly, ElemTy::U8, static_n, dom),
        ("out", BufAccess::MutNoAlias, ElemTy::U8, static_n, dom),
    ];
    let gamma_out_tys = [ElemTy::MemToken];
    let theta_arg_tys = [ElemTy::MemToken, ElemTy::U64, ElemTy::U64];
    let body_consts = [(ElemTy::U64, 1), (ElemTy::U8, 7)];
    build_counted_gamma_theta_ir(
        CountedGammaThetaSpec {
            name: "u8_theta_map_xor",
            bufs: &bufs,
            n_ty: ElemTy::U64,
            n_domain: ValueDomain::range(0, static_n.unwrap_or(4096) as i128),
            return_tys: &[],
            gamma_out_tys: &gamma_out_tys,
            gamma_ty: ElemTy::MemToken,
            gamma_proj: &[],
            theta_arg_tys: &theta_arg_tys,
            theta_proj: &[0],
            body_consts: &body_consts,
            iv_slot: 1,
            lim_slot: 2,
            cmp_kind: CmpKind::Ult,
            acc_before_iv: false,
        },
        |f, r, _, n_param| {
            let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
            let guard = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, n_param, c0));
            (n_param, guard)
        },
        |_f, _br_empty, be| vec![be[0]],
        |f, br_loop, bl| {
            let bl_i0 = f.push_node(br_loop, ElemTy::U64, Op::ConstInt(0));
            vec![bl[0], bl_i0, bl[1]]
        },
        |f, body, bufs, tb, cs| {
            let [x, y] = [bufs[0], bufs[1]].map(|buf| {
                f.push_node(
                    body,
                    ElemTy::U8,
                    Op::Load {
                        mem: tb[0],
                        buf,
                        idx: tb[1],
                    },
                )
            });
            let xr = f.push_node(body, ElemTy::U8, Op::BitXor(x, y));
            let sum = f.push_node(body, ElemTy::U8, Op::Add(xr, cs[1]));
            let st = f.push_node(
                body,
                ElemTy::MemToken,
                Op::Store {
                    mem: tb[0],
                    buf: bufs[2],
                    idx: tb[1],
                    val: sum,
                },
            );
            (st, None)
        },
    )
}

/// Builds a triple-nested `Op::Theta` `ElemTy::F32` SGEMM (`C = A * B`) RVSDG `Function`
/// with `ConstInt` dimensions (`m`, `n`, `k`) and static buffer extents so full
/// `zero-opt` + `zero-tcb::verify_all` discharges all 2D indexing obligations.
#[must_use]
pub fn build_sgemm_f32_const_ir(m: usize, n: usize, k: usize) -> Function {
    crate::asm::isle::build_sgemm_f32_const_ir(m, n, k)
}
