//! Deterministic SplitMix64 RVSDG generator covering all 4 `MonoidVecKind`
//! drawers, commutative operand/bound perturbations, edge lengths, and
//! non-monoid distractors.

use crate::ir::{BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, RegionKind, ValueDomain};

use crate::tv::fuzz_rvsdg::SplitMix64;

use super::gen_lut_ring::{build_lut_ring_or_distractor_case, push_gamma_pair, push_theta_loop};

const EDGE_LENS: [usize; 9] = [0, 1, 15, 16, 31, 32, 33, 128, 257];

/// Structural family of a generated monoid-fuzz test case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MonoidCaseFamily {
    AssocFoldBitOr,
    AssocFoldBitOrHighBit,
    AssocFoldBitAnd,
    AssocFoldBitXor,
    AssocFoldAddU16U32,
    AssocFoldAddU16U64,
    AssocFoldRfc1071,
    AssocFoldPopcnt,
    BytePredScanSelect,
    BytePredScanGamma,
    Lut16MapStride1,
    Lut16MapStride8,
    MaskedRingPow2,
    MaskedRingOddMask,
    MaskedRingSlowOob,
    DistractorSub,
    DistractorDiv,
    DistractorNonlinear,
    DistractorMultiState,
    DistractorWideU32Add,
}

const FAMILIES: [MonoidCaseFamily; 20] = [
    MonoidCaseFamily::AssocFoldBitOr,
    MonoidCaseFamily::AssocFoldBitOrHighBit,
    MonoidCaseFamily::AssocFoldBitAnd,
    MonoidCaseFamily::AssocFoldBitXor,
    MonoidCaseFamily::AssocFoldAddU16U32,
    MonoidCaseFamily::AssocFoldAddU16U64,
    MonoidCaseFamily::AssocFoldRfc1071,
    MonoidCaseFamily::AssocFoldPopcnt,
    MonoidCaseFamily::BytePredScanSelect,
    MonoidCaseFamily::BytePredScanGamma,
    MonoidCaseFamily::Lut16MapStride1,
    MonoidCaseFamily::Lut16MapStride8,
    MonoidCaseFamily::MaskedRingPow2,
    MonoidCaseFamily::MaskedRingOddMask,
    MonoidCaseFamily::MaskedRingSlowOob,
    MonoidCaseFamily::DistractorSub,
    MonoidCaseFamily::DistractorDiv,
    MonoidCaseFamily::DistractorNonlinear,
    MonoidCaseFamily::DistractorMultiState,
    MonoidCaseFamily::DistractorWideU32Add,
];

/// Generated RVSDG function paired with concrete execution inputs.
#[derive(Clone, Debug)]
pub(crate) struct MonoidFuzzCase {
    pub index: usize,
    pub func: Function,
    pub buf_inputs: Vec<Vec<i64>>,
    pub scalar_args: Vec<i64>,
}

pub(crate) fn make_buf(
    id: u8,
    name: &str,
    access: BufAccess,
    elem_ty: ElemTy,
    static_lanes: Option<u16>,
    dom: ValueDomain,
) -> BufDecl {
    BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty,
        lanes: static_lanes.unwrap_or(0),
        static_len: static_lanes.map(usize::from),
        domain: dom,
        pre_init: true,
        alias_group: u16::from(id),
    }
}

pub(crate) fn rand_vec(rng: &mut SplitMix64, len: usize, max_val: u64) -> Vec<i64> {
    (0..len)
        .map(|_| i64::try_from(rng.next_u64() % (max_val + 1)).unwrap_or(0))
        .collect()
}

pub fn build_assoc_fold(
    name: &str,
    elem_ty: ElemTy,
    acc_ty: ElemTy,
    init_val: i64,
    commute: bool,
    op_kind: u8,  // 0=Or, 1=And, 2=Xor, 3=Add, 4=Popcnt, 5=Sub, 6=Div, 7=Nonlinear
    epilogue: u8, // 0=Identity, 1=HighBitZeroBool, 2=Rfc1071Fold16
) -> Function {
    let mut f = Function::new(name);
    let b0 = f.add_buf(make_buf(
        0,
        "data",
        BufAccess::ReadOnly,
        elem_ty,
        None,
        ValueDomain::top(),
    ));
    let n_param = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
    let ret_ty = if epilogue == 1 {
        ElemTy::U8
    } else if epilogue == 2 {
        ElemTy::U16
    } else {
        acc_ty
    };
    f.return_tys = vec![ret_ty];

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len0 = f.push_node(r, ElemTy::U64, Op::SliceLen(b0));
    let lim = if commute {
        f.push_node(r, ElemTy::U64, Op::Min(len0, n_param))
    } else {
        f.push_node(r, ElemTy::U64, Op::Min(n_param, len0))
    };
    let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::U64, Op::ConstInt(1));
    let c_init = f.push_node(r, acc_ty, Op::ConstInt(init_val));
    let guard = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, lim, c0));

    let br_zero = f.new_region(
        r,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let bz_mem = f.add_region_arg(br_zero, ElemTy::MemToken, None);
    let _bz_lim = f.add_region_arg(br_zero, ElemTy::U64, None);
    let bz_init = f.add_region_arg(br_zero, acc_ty, None);
    f.set_results(br_zero, vec![bz_mem, bz_init]);

    let br_loop = f.new_region(
        r,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let bl_mem = f.add_region_arg(br_loop, ElemTy::MemToken, None);
    let bl_lim = f.add_region_arg(br_loop, ElemTy::U64, None);
    let bl_init = f.add_region_arg(br_loop, acc_ty, None);

    let body = f.new_region(br_loop, RegionKind::ThetaBody { theta_node: 0 });
    let tb_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let tb_i = f.add_region_arg(body, ElemTy::U64, None);
    let tb_acc = f.add_region_arg(body, acc_ty, None);
    let tb_lim = f.add_region_arg(body, ElemTy::U64, None);

    let ld = f.push_node(
        body,
        elem_ty,
        Op::Load {
            mem: tb_mem,
            buf: b0,
            idx: tb_i,
        },
    );
    let rhs_core = if op_kind == 4 {
        f.push_node(body, acc_ty, Op::Popcnt(ld))
    } else if elem_ty != acc_ty {
        f.push_node(
            body,
            acc_ty,
            Op::Cast {
                val: ld,
                to: acc_ty,
                signed: false,
            },
        )
    } else {
        ld
    };
    let (lhs, rhs) = if commute {
        (rhs_core, tb_acc)
    } else {
        (tb_acc, rhs_core)
    };
    let next_acc = match op_kind {
        0 => f.push_node(body, acc_ty, Op::BitOr(lhs, rhs)),
        1 => f.push_node(body, acc_ty, Op::BitAnd(lhs, rhs)),
        2 => f.push_node(body, acc_ty, Op::BitXor(lhs, rhs)),
        3 | 4 => f.push_node(body, acc_ty, Op::Add(lhs, rhs)),
        5 => f.push_node(body, acc_ty, Op::Sub(tb_acc, rhs_core)),
        6 => {
            let one = f.push_node(body, acc_ty, Op::ConstInt(1));
            let nz = f.push_node(body, acc_ty, Op::BitOr(rhs_core, one));
            f.push_node(body, acc_ty, Op::Div(tb_acc, nz))
        }
        _ => {
            let one = f.push_node(body, acc_ty, Op::ConstInt(1));
            let mul = f.push_node(body, acc_ty, Op::Mul(tb_acc, rhs_core));
            f.push_node(body, acc_ty, Op::Add(mul, one))
        }
    };
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(tb_i, c1));
    let cont = if commute {
        f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, tb_lim, next_i))
    } else {
        f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, tb_lim))
    };
    f.set_results(body, vec![cont, tb_mem, next_i, next_acc, tb_lim]);

    let theta = f.push_node(
        br_loop,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![bl_mem, c0, bl_init, bl_lim],
            body,
            output_tys: vec![ElemTy::MemToken, ElemTy::U64, acc_ty, ElemTy::U64],
        },
    );
    let th_mem = f.push_node(
        br_loop,
        ElemTy::MemToken,
        Op::Project {
            owner: theta,
            index: 0,
        },
    );
    let th_acc = f.push_node(
        br_loop,
        acc_ty,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    f.set_results(br_loop, vec![th_mem, th_acc]);

    let gamma = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Gamma {
            pred: guard,
            inputs: vec![mem0, lim, c_init],
            branches: vec![br_zero, br_loop],
            output_tys: vec![ElemTy::MemToken, acc_ty],
        },
    );
    let _gm = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Project {
            owner: gamma,
            index: 0,
        },
    );
    let raw_acc = f.push_node(
        r,
        acc_ty,
        Op::Project {
            owner: gamma,
            index: 1,
        },
    );
    let out = match epilogue {
        1 => {
            let c128 = f.push_node(r, ElemTy::U8, Op::ConstInt(128));
            let c0_8 = f.push_node(r, ElemTy::U8, Op::ConstInt(0));
            let c1_8 = f.push_node(r, ElemTy::U8, Op::ConstInt(1));
            let hi = f.push_node(r, ElemTy::U8, Op::BitAnd(raw_acc, c128));
            let is_z = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Eq, hi, c0_8));
            f.push_node(
                r,
                ElemTy::U8,
                Op::Select {
                    cond: is_z,
                    t_val: c1_8,
                    f_val: c0_8,
                },
            )
        }
        2 => {
            let c16 = f.push_node(r, acc_ty, Op::ConstInt(16));
            let mask16 = f.push_node(r, acc_ty, Op::ConstInt(0xFFFF));
            let lo0 = f.push_node(r, acc_ty, Op::BitAnd(raw_acc, mask16));
            let hi0 = f.push_node(r, acc_ty, Op::Ushr(raw_acc, c16));
            let s0 = f.push_node(r, acc_ty, Op::Add(lo0, hi0));
            let lo1 = f.push_node(r, acc_ty, Op::BitAnd(s0, mask16));
            let hi1 = f.push_node(r, acc_ty, Op::Ushr(s0, c16));
            let s1 = f.push_node(r, acc_ty, Op::Add(lo1, hi1));
            let inv = f.push_node(r, acc_ty, Op::BitXor(s1, mask16));
            f.push_node(
                r,
                ElemTy::U16,
                Op::Cast {
                    val: inv,
                    to: ElemTy::U16,
                    signed: false,
                },
            )
        }
        _ => raw_acc,
    };
    f.set_results(r, vec![out]);
    f
}

pub fn build_byte_pred_scan(name: &str, use_gamma: bool, commute: bool) -> Function {
    let mut f = Function::new(name);
    let b0 = f.add_buf(make_buf(
        0,
        "hay",
        BufAccess::ReadOnly,
        ElemTy::U8,
        None,
        ValueDomain::range(0, 255),
    ));
    let n_param = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
    let needle = f.add_param("needle", ElemTy::U8, ValueDomain::range(0, 255));
    f.return_tys = vec![ElemTy::U64];

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len0 = f.push_node(r, ElemTy::U64, Op::SliceLen(b0));
    let lim = f.push_node(r, ElemTy::U64, Op::Min(n_param, len0));
    let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::U64, Op::ConstInt(1));
    let guard = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, lim, c0));

    let projs = push_gamma_pair(
        &mut f,
        r,
        guard,
        vec![
            (mem0, ElemTy::MemToken),
            (lim, ElemTy::U64),
            (n_param, ElemTy::U64),
            (needle, ElemTy::U8),
        ],
        vec![ElemTy::MemToken, ElemTy::U64],
        |_, _, args| vec![args[0], args[2]],
        |func, br_loop, args| {
            let th_out = push_theta_loop(
                func,
                br_loop,
                vec![
                    (args[0], ElemTy::MemToken),
                    (c0, ElemTy::U64),
                    (args[2], ElemTy::U64),
                    (args[1], ElemTy::U64),
                    (args[2], ElemTy::U64),
                    (args[3], ElemTy::U8),
                ],
                |tb, body, t| {
                    let ld = tb.push_node(
                        body,
                        ElemTy::U8,
                        Op::Load {
                            mem: t[0],
                            buf: b0,
                            idx: t[1],
                        },
                    );
                    let eq_b = if commute {
                        tb.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Eq, t[5], ld))
                    } else {
                        tb.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Eq, ld, t[5]))
                    };
                    let still = tb.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Eq, t[2], t[4]));
                    let hit = tb.push_node(body, ElemTy::Bool, Op::BitAnd(eq_b, still));
                    let next_found = if use_gamma {
                        push_gamma_pair(
                            tb,
                            body,
                            hit,
                            vec![(t[2], ElemTy::U64), (t[1], ElemTy::U64)],
                            vec![ElemTy::U64],
                            |_, _, g| vec![g[0]],
                            |_, _, g| vec![g[1]],
                        )[0]
                    } else {
                        tb.push_node(
                            body,
                            ElemTy::U64,
                            Op::Select {
                                cond: hit,
                                t_val: t[1],
                                f_val: t[2],
                            },
                        )
                    };
                    let next_i = tb.push_node(body, ElemTy::U64, Op::Add(t[1], c1));
                    let cont =
                        tb.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, t[3]));
                    (cont, vec![t[0], next_i, next_found, t[3], t[4], t[5]])
                },
            );
            vec![th_out[0], th_out[2]]
        },
    );
    f.set_results(r, vec![projs[1]]);
    f
}

/// Generates `count` deterministic RVSDG cases covering all 4 `MonoidVecKind`
/// drawers, edge lengths, mask variants, and non-monoid distractors.
pub(crate) fn generate_monoid_fuzz_cases(seed: u64, count: usize) -> Vec<MonoidFuzzCase> {
    let mut rng = SplitMix64::new(seed ^ 0x4D4F_4E4F_4944_5456);
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let fam = FAMILIES[idx % FAMILIES.len()];
        let commute = (rng.next_u64() & 1) != 0;
        let len = if idx < FAMILIES.len() {
            128
        } else {
            EDGE_LENS[(rng.next_u64() as usize) % EDGE_LENS.len()]
        };
        let name = format!("mf_{idx}");
        let (func, buf_inputs, scalar_args) = if let Some(built) =
            build_lut_ring_or_distractor_case(fam, &name, len, commute, &mut rng)
        {
            built
        } else {
            match fam {
                MonoidCaseFamily::AssocFoldBitOr => (
                    build_assoc_fold(&name, ElemTy::U8, ElemTy::U8, 0, commute, 0, 0),
                    vec![rand_vec(&mut rng, len.max(1), 255)],
                    vec![len as i64],
                ),
                MonoidCaseFamily::AssocFoldBitOrHighBit => {
                    let mut v = rand_vec(&mut rng, len.max(1), 127);
                    if v.len() >= 33 && (rng.next_u64() & 1) == 0 {
                        v[0] |= 0x80;
                        v[32] |= 0x80;
                    }
                    (
                        build_assoc_fold(&name, ElemTy::U8, ElemTy::U8, 0, commute, 0, 1),
                        vec![v],
                        vec![len as i64],
                    )
                }
                MonoidCaseFamily::AssocFoldBitAnd => (
                    build_assoc_fold(&name, ElemTy::U8, ElemTy::U8, 0xFF, commute, 1, 0),
                    vec![rand_vec(&mut rng, len.max(1), 255)],
                    vec![len as i64],
                ),
                MonoidCaseFamily::AssocFoldBitXor => (
                    build_assoc_fold(&name, ElemTy::U8, ElemTy::U8, 0, commute, 2, 0),
                    vec![rand_vec(&mut rng, len.max(1), 255)],
                    vec![len as i64],
                ),
                MonoidCaseFamily::AssocFoldAddU16U32 => (
                    build_assoc_fold(&name, ElemTy::U16, ElemTy::U32, 0, commute, 3, 0),
                    vec![rand_vec(&mut rng, len.max(1), 65_535)],
                    vec![len as i64],
                ),
                MonoidCaseFamily::AssocFoldAddU16U64 => (
                    build_assoc_fold(&name, ElemTy::U16, ElemTy::U64, 0, commute, 3, 0),
                    vec![rand_vec(&mut rng, len.max(1), 65_535)],
                    vec![len as i64],
                ),
                MonoidCaseFamily::AssocFoldRfc1071 => (
                    build_assoc_fold(&name, ElemTy::U16, ElemTy::U32, 0, commute, 3, 2),
                    vec![rand_vec(&mut rng, len.max(1), 65_535)],
                    vec![len as i64],
                ),
                MonoidCaseFamily::AssocFoldPopcnt => (
                    build_assoc_fold(&name, ElemTy::U64, ElemTy::U64, 0, commute, 4, 0),
                    vec![rand_vec(&mut rng, len.max(1), u32::MAX as u64)],
                    vec![len as i64],
                ),
                MonoidCaseFamily::BytePredScanSelect | MonoidCaseFamily::BytePredScanGamma => {
                    let gamma = fam == MonoidCaseFamily::BytePredScanGamma;
                    let mut v = rand_vec(&mut rng, len.max(1), 120);
                    let needle = 0x41i64;
                    if v.len() >= 10 {
                        let mid = v.len() / 2;
                        v[mid] = needle;
                    }
                    (
                        build_byte_pred_scan(&name, gamma, commute),
                        vec![v],
                        vec![len as i64, needle],
                    )
                }
                _ => unreachable!(),
            }
        };
        out.push(MonoidFuzzCase {
            index: idx,
            func,
            buf_inputs,
            scalar_args,
        });
    }
    out
}
