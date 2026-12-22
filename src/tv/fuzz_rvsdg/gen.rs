//! Deterministic, zero-dependency RVSDG program generator for translation-validation
//! and execution-parity fuzzing across four structurally distinct families.

use zero_ir::{
    BufAccess, BufDecl, CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind, ValueDomain,
};

const INT_TYPES: [ElemTy; 8] = [
    ElemTy::I8,
    ElemTy::I16,
    ElemTy::I32,
    ElemTy::I64,
    ElemTy::U8,
    ElemTy::U16,
    ElemTy::U32,
    ElemTy::U64,
];

const CMP_KINDS: [CmpKind; 10] = [
    CmpKind::Eq,
    CmpKind::Ne,
    CmpKind::Lt,
    CmpKind::Le,
    CmpKind::Gt,
    CmpKind::Ge,
    CmpKind::Ult,
    CmpKind::Ule,
    CmpKind::Ugt,
    CmpKind::Uge,
];

/// Deterministic SplitMix64 PRNG seeded strictly by the caller.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes the generator state from `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the generator and returns the next 64-bit pseudorandom word.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Returns a uniform-ish index in `0..upper` (returns `0` when `upper == 0`).
    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() % (upper as u64)) as usize
    }

    /// Picks a random element from a non-empty slice.
    pub fn choose<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        let idx = self.gen_range(items.len());
        &items[idx]
    }

    /// Generates an `i64` strictly inside `lo..=hi`.
    pub fn gen_i64(&mut self, lo: i64, hi: i64) -> i64 {
        if lo >= hi {
            return lo;
        }
        let span = (i128::from(hi) - i128::from(lo) + 1) as u128;
        let offset = u128::from(self.next_u64()) % span;
        (i128::from(lo) + offset as i128) as i64
    }

    /// Generates a concrete input argument valid for `ty`.
    pub fn gen_arg_for_ty(&mut self, ty: ElemTy) -> i64 {
        if matches!(ty, ElemTy::U64) {
            let pick = self.gen_range(10);
            let uval = match pick {
                0 => 0u64,
                1 => 1u64,
                2 => u64::MAX,
                3 => 1u64 << 63,
                4 => (1u64 << 63) - 1,
                5 => 0x8000_0000_0000_0007u64,
                6 => self.next_u64() | (1u64 << 63),
                7 => u64::from(self.next_u64() as u32),
                _ => self.next_u64(),
            };
            return uval as i64;
        }
        let pick = self.gen_range(8);
        let raw = match pick {
            0 => 0,
            1 => 1,
            2 => -1,
            3 => self.gen_i64(-128, 127),
            4 => self.gen_i64(0, 65_535),
            5 => self.gen_i64(-1_000_000, 1_000_000),
            6 => i64::from(self.next_u64() as i32),
            _ => self.next_u64() as i64,
        };
        ty.cast_i64(raw)
    }
}

/// Four structurally distinct RVSDG fuzzing families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FuzzFamily {
    /// Mixed-width arithmetic, shifts, bitops, comparisons, selects, and casts (`u8..u64`/`i8..i64`).
    MixedScalar,
    /// Nested `Gamma` control-flow diamonds with data-dependent predicates.
    NestedGamma,
    /// Bounded counted `Theta` loops (scalar recurrences and strip-mineable slice loops).
    BoundedTheta,
    /// Wide graphs (`>14` simultaneously live values) exercising cold-path stack spills.
    HighPressureSpill,
}

impl FuzzFamily {
    /// Canonical stable family name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MixedScalar => "mixed_scalar",
            Self::NestedGamma => "nested_gamma",
            Self::BoundedTheta => "bounded_theta",
            Self::HighPressureSpill => "high_pressure_spill",
        }
    }
}

/// One generated RVSDG function paired with concrete test inputs.
#[derive(Clone, Debug)]
pub struct GeneratedCase {
    pub index: usize,
    pub family: FuzzFamily,
    pub func: Function,
    pub scalar_args: Vec<i64>,
    pub buf_inputs: Vec<Vec<i64>>,
}

/// Generates `count` deterministic RVSDG fuzz cases from `seed`.
#[must_use]
pub fn generate_fuzz_cases(seed: u64, count: usize) -> Vec<GeneratedCase> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        out.push(generate_fuzz_case(&mut rng, idx));
    }
    out
}

/// Generates a single deterministic RVSDG case cycling evenly across the 4 families.
pub fn generate_fuzz_case(rng: &mut SplitMix64, index: usize) -> GeneratedCase {
    let family = match index % 4 {
        0 => FuzzFamily::MixedScalar,
        1 => FuzzFamily::NestedGamma,
        2 => FuzzFamily::BoundedTheta,
        _ => FuzzFamily::HighPressureSpill,
    };
    match family {
        FuzzFamily::MixedScalar => gen_mixed_scalar(rng, index),
        FuzzFamily::NestedGamma => gen_nested_gamma(rng, index),
        FuzzFamily::BoundedTheta => gen_bounded_theta(rng, index),
        FuzzFamily::HighPressureSpill => gen_high_pressure_spill(rng, index),
    }
}

#[derive(Clone, Copy)]
struct TypedVal {
    id: NodeId,
    ty: ElemTy,
}

fn cast_to(func: &mut Function, region: RegionId, val: TypedVal, to: ElemTy) -> TypedVal {
    if val.ty == to {
        return val;
    }
    let id = func.push_node(
        region,
        to,
        Op::Cast {
            val: val.id,
            to,
            signed: to.is_signed(),
        },
    );
    TypedVal { id, ty: to }
}

fn emit_safe_shift_amt(
    func: &mut Function,
    region: RegionId,
    rng: &mut SplitMix64,
    src: TypedVal,
    target_ty: ElemTy,
) -> NodeId {
    let bits = i64::from(target_ty.bits().max(8));
    let mask = bits - 1;
    let casted = cast_to(func, region, src, target_ty);
    if rng.gen_range(3) == 0 {
        let imm = rng.gen_i64(0, mask);
        func.push_node(region, target_ty, Op::ConstInt(imm))
    } else {
        let mask_node = func.push_node(region, target_ty, Op::ConstInt(mask));
        func.push_node(region, target_ty, Op::BitAnd(casted.id, mask_node))
    }
}

fn emit_safe_divisor(
    func: &mut Function,
    region: RegionId,
    rng: &mut SplitMix64,
    src: TypedVal,
    target_ty: ElemTy,
) -> NodeId {
    if rng.gen_range(2) == 0 {
        let odd_consts = [3i64, 5, 7, 9, 11, 13, 15, 17];
        let c = *rng.choose(&odd_consts);
        func.push_node(region, target_ty, Op::ConstInt(c))
    } else {
        let casted = cast_to(func, region, src, target_ty);
        let mask = func.push_node(region, target_ty, Op::ConstInt(0x0F));
        let masked = func.push_node(region, target_ty, Op::BitAnd(casted.id, mask));
        let one = func.push_node(region, target_ty, Op::ConstInt(1));
        func.push_node(region, target_ty, Op::BitOr(masked, one))
    }
}

fn emit_random_pure_op(
    func: &mut Function,
    region: RegionId,
    rng: &mut SplitMix64,
    pool: &[TypedVal],
    out_ty: ElemTy,
) -> TypedVal {
    let a = cast_to(func, region, *rng.choose(pool), out_ty);
    let b = cast_to(func, region, *rng.choose(pool), out_ty);
    let choice = rng.gen_range(16);
    let id = match choice {
        0 => func.push_node(region, out_ty, Op::Add(a.id, b.id)),
        1 => func.push_node(region, out_ty, Op::Sub(a.id, b.id)),
        2 => func.push_node(region, out_ty, Op::Mul(a.id, b.id)),
        3 => func.push_node(region, out_ty, Op::BitAnd(a.id, b.id)),
        4 => func.push_node(region, out_ty, Op::BitOr(a.id, b.id)),
        5 => func.push_node(region, out_ty, Op::BitXor(a.id, b.id)),
        6 => {
            let sh = emit_safe_shift_amt(func, region, rng, b, out_ty);
            func.push_node(region, out_ty, Op::Shl(a.id, sh))
        }
        7 => {
            let sh = emit_safe_shift_amt(func, region, rng, b, out_ty);
            if out_ty.is_signed() {
                func.push_node(region, out_ty, Op::Shr(a.id, sh))
            } else {
                func.push_node(region, out_ty, Op::Ushr(a.id, sh))
            }
        }
        8 => {
            let div_ty = if matches!(out_ty, ElemTy::I8 | ElemTy::I16 | ElemTy::U8 | ElemTy::U16) {
                ElemTy::I32
            } else {
                out_ty
            };
            let da = cast_to(func, region, a, div_ty);
            let div = emit_safe_divisor(func, region, rng, b, div_ty);
            let q = if rng.gen_range(2) == 0 {
                func.push_node(region, div_ty, Op::Div(da.id, div))
            } else {
                func.push_node(region, div_ty, Op::Rem(da.id, div))
            };
            cast_to(func, region, TypedVal { id: q, ty: div_ty }, out_ty).id
        }
        9 => func.push_node(region, out_ty, Op::BitNot(a.id)),
        10 => func.push_node(region, out_ty, Op::Neg(a.id)),
        11 => {
            let cmp_kind = *rng.choose(&CMP_KINDS);
            let cmp = func.push_node(region, ElemTy::Bool, Op::Cmp(cmp_kind, a.id, b.id));
            let c_tv = cast_to(func, region, *rng.choose(pool), out_ty);
            func.push_node(
                region,
                out_ty,
                Op::Select {
                    cond: cmp,
                    t_val: a.id,
                    f_val: c_tv.id,
                },
            )
        }
        12 => {
            let wide = if rng.gen_range(2) == 0 {
                ElemTy::I64
            } else {
                ElemTy::U64
            };
            let wa = cast_to(func, region, a, wide);
            let wb = cast_to(func, region, b, wide);
            let op_res = if rng.gen_range(2) == 0 {
                func.push_node(region, wide, Op::Min(wa.id, wb.id))
            } else {
                func.push_node(region, wide, Op::Max(wa.id, wb.id))
            };
            cast_to(
                func,
                region,
                TypedVal {
                    id: op_res,
                    ty: wide,
                },
                out_ty,
            )
            .id
        }
        13 => {
            let sa = cast_to(func, region, a, ElemTy::I64);
            let abs_id = func.push_node(region, ElemTy::I64, Op::Abs(sa.id));
            cast_to(
                func,
                region,
                TypedVal {
                    id: abs_id,
                    ty: ElemTy::I64,
                },
                out_ty,
            )
            .id
        }
        14 => {
            let ua = cast_to(func, region, a, ElemTy::U64);
            let cnt = match rng.gen_range(3) {
                0 => func.push_node(region, ElemTy::U64, Op::Popcnt(ua.id)),
                1 => func.push_node(region, ElemTy::U64, Op::Tzcnt(ua.id)),
                _ => func.push_node(region, ElemTy::U64, Op::Lzcnt(ua.id)),
            };
            cast_to(
                func,
                region,
                TypedVal {
                    id: cnt,
                    ty: ElemTy::U64,
                },
                out_ty,
            )
            .id
        }
        _ => {
            let other_ty = *rng.choose(&INT_TYPES);
            let tmp = cast_to(func, region, a, other_ty);
            let c_val = rng.gen_i64(-64, 64);
            let c_node = func.push_node(region, other_ty, Op::ConstInt(c_val));
            let mixed = func.push_node(region, other_ty, Op::Add(tmp.id, c_node));
            cast_to(
                func,
                region,
                TypedVal {
                    id: mixed,
                    ty: other_ty,
                },
                out_ty,
            )
            .id
        }
    };
    TypedVal { id, ty: out_ty }
}

fn gen_mixed_scalar(rng: &mut SplitMix64, index: usize) -> GeneratedCase {
    let mut func = Function::new(format!("fuzz_mixed_{index}"));
    let root = func.root_region;
    let n_params = 2 + rng.gen_range(3); // 2..=4 scalar params
    let mut pool = Vec::new();
    let mut scalar_args = Vec::with_capacity(n_params);

    for p_idx in 0..n_params {
        let ty = *rng.choose(&INT_TYPES);
        let dom = ty.natural_domain();
        let pid = func.add_param(format!("p{p_idx}"), ty, dom);
        pool.push(TypedVal { id: pid, ty });
        scalar_args.push(rng.gen_arg_for_ty(ty));
    }

    let n_ops = 8 + rng.gen_range(12);
    for _ in 0..n_ops {
        let out_ty = *rng.choose(&INT_TYPES);
        let tv = emit_random_pure_op(&mut func, root, rng, &pool, out_ty);
        pool.push(tv);
    }

    let ret_count = 1 + rng.gen_range(2); // 1 or 2 return values
    let mut results = Vec::with_capacity(ret_count);
    let mut ret_tys = Vec::with_capacity(ret_count);
    for r_idx in 0..ret_count {
        let ret_ty = *rng.choose(&INT_TYPES);
        let base = pool[pool.len().saturating_sub(1 + r_idx)];
        let casted = cast_to(&mut func, root, base, ret_ty);
        results.push(casted.id);
        ret_tys.push(ret_ty);
    }
    func.return_tys = ret_tys;
    func.set_results(root, results);

    GeneratedCase {
        index,
        family: FuzzFamily::MixedScalar,
        func,
        scalar_args,
        buf_inputs: Vec::new(),
    }
}

fn build_gamma_branch_ops(
    func: &mut Function,
    branch: RegionId,
    rng: &mut SplitMix64,
    args: &[TypedVal],
    steps: usize,
) -> (TypedVal, TypedVal) {
    let mut pool = args.to_vec();
    for _ in 0..steps {
        let ty = if rng.gen_range(2) == 0 {
            ElemTy::I64
        } else {
            *rng.choose(&INT_TYPES)
        };
        let tv = emit_random_pure_op(func, branch, rng, &pool, ty);
        pool.push(tv);
    }
    let out0 = cast_to(func, branch, pool[pool.len() - 1], ElemTy::I64);
    let out1 = cast_to(func, branch, pool[pool.len() - 2], ElemTy::U64);
    (out0, out1)
}

fn gen_nested_gamma(rng: &mut SplitMix64, index: usize) -> GeneratedCase {
    let mut func = Function::new(format!("fuzz_gamma_{index}"));
    let root = func.root_region;
    let n_params = 3 + rng.gen_range(2); // 3..=4 params
    let mut param_vals = Vec::with_capacity(n_params);
    let mut scalar_args = Vec::with_capacity(n_params);

    for p_idx in 0..n_params {
        let ty = if p_idx < 2 {
            ElemTy::I64
        } else {
            *rng.choose(&INT_TYPES)
        };
        let dom = ty.natural_domain();
        let id = func.add_param(format!("p{p_idx}"), ty, dom);
        param_vals.push(TypedVal { id, ty });
        scalar_args.push(rng.gen_arg_for_ty(ty));
    }

    let p0 = cast_to(&mut func, root, param_vals[0], ElemTy::I64);
    let p1 = cast_to(&mut func, root, param_vals[1], ElemTy::I64);
    let p2 = cast_to(&mut func, root, param_vals[2], ElemTy::I64);

    let outer_cmp = *rng.choose(&CMP_KINDS);
    let outer_pred = func.push_node(root, ElemTy::Bool, Op::Cmp(outer_cmp, p0.id, p1.id));

    let g_inputs = vec![p0.id, p1.id, p2.id];
    let out_tys = vec![ElemTy::I64, ElemTy::U64];

    // Branch 0: contains an inner nested Gamma diamond.
    let br0 = func.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let b0_args: Vec<TypedVal> = (0..3)
        .map(|_| TypedVal {
            id: func.add_region_arg(br0, ElemTy::I64, None),
            ty: ElemTy::I64,
        })
        .collect();
    let inner_cmp = *rng.choose(&CMP_KINDS);
    let inner_pred = func.push_node(
        br0,
        ElemTy::Bool,
        Op::Cmp(inner_cmp, b0_args[1].id, b0_args[2].id),
    );
    let in_br0 = func.new_region(
        br0,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let in0_args: Vec<TypedVal> = (0..3)
        .map(|_| TypedVal {
            id: func.add_region_arg(in_br0, ElemTy::I64, None),
            ty: ElemTy::I64,
        })
        .collect();
    let (in0_r0, in0_r1) = build_gamma_branch_ops(&mut func, in_br0, rng, &in0_args, 4);
    func.set_results(in_br0, vec![in0_r0.id, in0_r1.id]);

    let in_br1 = func.new_region(
        br0,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let in1_args: Vec<TypedVal> = (0..3)
        .map(|_| TypedVal {
            id: func.add_region_arg(in_br1, ElemTy::I64, None),
            ty: ElemTy::I64,
        })
        .collect();
    let (in1_r0, in1_r1) = build_gamma_branch_ops(&mut func, in_br1, rng, &in1_args, 4);
    func.set_results(in_br1, vec![in1_r0.id, in1_r1.id]);

    let inner_gamma = func.push_node(
        br0,
        ElemTy::I64,
        Op::Gamma {
            pred: inner_pred,
            inputs: b0_args.iter().map(|v| v.id).collect(),
            branches: vec![in_br0, in_br1],
            output_tys: out_tys.clone(),
        },
    );
    let ig0 = func.push_node(
        br0,
        ElemTy::I64,
        Op::Project {
            owner: inner_gamma,
            index: 0,
        },
    );
    let ig1 = func.push_node(
        br0,
        ElemTy::U64,
        Op::Project {
            owner: inner_gamma,
            index: 1,
        },
    );
    let ig1_i = cast_to(
        &mut func,
        br0,
        TypedVal {
            id: ig1,
            ty: ElemTy::U64,
        },
        ElemTy::I64,
    );
    let comb0 = func.push_node(br0, ElemTy::I64, Op::Add(ig0, b0_args[0].id));
    let comb1 = func.push_node(br0, ElemTy::U64, Op::BitXor(ig1, ig1_i.id));
    func.set_results(br0, vec![comb0, comb1]);

    // Branch 1: distinct pure computation chain.
    let br1 = func.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let b1_args: Vec<TypedVal> = (0..3)
        .map(|_| TypedVal {
            id: func.add_region_arg(br1, ElemTy::I64, None),
            ty: ElemTy::I64,
        })
        .collect();
    let (b1_r0, b1_r1) = build_gamma_branch_ops(&mut func, br1, rng, &b1_args, 5);
    func.set_results(br1, vec![b1_r0.id, b1_r1.id]);

    let outer_gamma = func.push_node(
        root,
        ElemTy::I64,
        Op::Gamma {
            pred: outer_pred,
            inputs: g_inputs,
            branches: vec![br0, br1],
            output_tys: out_tys,
        },
    );
    let og0 = func.push_node(
        root,
        ElemTy::I64,
        Op::Project {
            owner: outer_gamma,
            index: 0,
        },
    );
    let og1 = func.push_node(
        root,
        ElemTy::U64,
        Op::Project {
            owner: outer_gamma,
            index: 1,
        },
    );
    let og1_i = cast_to(
        &mut func,
        root,
        TypedVal {
            id: og1,
            ty: ElemTy::U64,
        },
        ElemTy::I64,
    );
    let final_res = func.push_node(root, ElemTy::I64, Op::BitXor(og0, og1_i.id));
    func.return_tys = vec![ElemTy::I64];
    func.set_results(root, vec![final_res]);

    GeneratedCase {
        index,
        family: FuzzFamily::NestedGamma,
        func,
        scalar_args,
        buf_inputs: Vec::new(),
    }
}

fn gen_bounded_theta(rng: &mut SplitMix64, index: usize) -> GeneratedCase {
    // Alternate between concrete counted scalar/array Theta loops and dynamic slice-acc Theta loops.
    if rng.gen_range(2) == 0 {
        gen_theta_slice_loop(rng, index)
    } else {
        gen_theta_scalar_loop(rng, index)
    }
}

fn gen_theta_scalar_loop(rng: &mut SplitMix64, index: usize) -> GeneratedCase {
    let mut func = Function::new(format!("fuzz_theta_scalar_{index}"));
    let root = func.root_region;
    let x = func.add_param("x", ElemTy::I64, ElemTy::I64.natural_domain());
    let y = func.add_param("y", ElemTy::I64, ElemTy::I64.natural_domain());
    let scalar_args = vec![
        rng.gen_arg_for_ty(ElemTy::I64),
        rng.gen_arg_for_ty(ElemTy::I64),
    ];

    let trips = [4i64, 6, 8, 12, 16];
    let n_trips = *rng.choose(&trips);
    let i0 = func.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let lim = func.push_node(root, ElemTy::U64, Op::ConstInt(n_trips));
    let c1 = func.push_node(root, ElemTy::U64, Op::ConstInt(1));
    let acc0 = func.push_node(root, ElemTy::I64, Op::BitXor(x, y));

    let body = func.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let tb_i = func.add_region_arg(body, ElemTy::U64, None);
    let tb_acc = func.add_region_arg(body, ElemTy::I64, None);
    let tb_x = func.add_region_arg(body, ElemTy::I64, None);
    let tb_lim = func.add_region_arg(body, ElemTy::U64, None);

    let tb_i_i = cast_to(
        &mut func,
        body,
        TypedVal {
            id: tb_i,
            ty: ElemTy::U64,
        },
        ElemTy::I64,
    );
    let mul_k = func.push_node(body, ElemTy::I64, Op::ConstInt(rng.gen_i64(3, 19)));
    let term0 = func.push_node(body, ElemTy::I64, Op::Mul(tb_acc, mul_k));
    let term1 = func.push_node(body, ElemTy::I64, Op::Add(tb_x, tb_i_i.id));
    let next_acc = match rng.gen_range(3) {
        0 => func.push_node(body, ElemTy::I64, Op::Add(term0, term1)),
        1 => func.push_node(body, ElemTy::I64, Op::BitXor(term0, term1)),
        _ => func.push_node(body, ElemTy::I64, Op::Sub(term0, term1)),
    };
    let next_i = func.push_node(body, ElemTy::U64, Op::Add(tb_i, c1));
    let cont = func.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, tb_lim));
    func.set_results(body, vec![cont, next_i, next_acc, tb_x, tb_lim]);

    let theta = func.push_node(
        root,
        ElemTy::I64,
        Op::Theta {
            inputs: vec![i0, acc0, x, lim],
            body,
            output_tys: vec![ElemTy::U64, ElemTy::I64, ElemTy::I64, ElemTy::U64],
        },
    );
    let out_acc = func.push_node(
        root,
        ElemTy::I64,
        Op::Project {
            owner: theta,
            index: 1,
        },
    );
    func.return_tys = vec![ElemTy::I64];
    func.set_results(root, vec![out_acc]);

    GeneratedCase {
        index,
        family: FuzzFamily::BoundedTheta,
        func,
        scalar_args,
        buf_inputs: Vec::new(),
    }
}

fn gen_theta_slice_loop(rng: &mut SplitMix64, index: usize) -> GeneratedCase {
    let mut func = Function::new(format!("fuzz_theta_slice_{index}"));
    let root = func.root_region;
    let elem_ty = if rng.gen_range(2) == 0 {
        ElemTy::I32
    } else {
        ElemTy::I64
    };
    let slice_len = *[8usize, 16, 24].choose(rng);
    let b0 = func.add_buf(BufDecl {
        id: 0,
        name: "xs".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty,
        lanes: slice_len as u16,
        static_len: Some(slice_len),
        domain: ValueDomain::range(-10_000, 10_000),
        pre_init: true,
        alias_group: 0,
    });
    let seed_x = func.add_param("seed_x", ElemTy::I64, ValueDomain::range(-10_000, 10_000));
    let mem0 = func.push_node(root, ElemTy::MemToken, Op::MemInit);
    let lim = func.push_node(root, ElemTy::U64, Op::ConstInt(slice_len as i64));
    let i0 = func.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let c1 = func.push_node(root, ElemTy::U64, Op::ConstInt(1));
    let scale = func.push_node(root, ElemTy::I64, Op::ConstInt(rng.gen_i64(1, 7)));

    let body = func.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let tb_mem = func.add_region_arg(body, ElemTy::MemToken, None);
    let tb_i = func.add_region_arg(body, ElemTy::U64, None);
    let tb_acc = func.add_region_arg(body, ElemTy::I64, None);
    let tb_lim = func.add_region_arg(body, ElemTy::U64, None);

    let chk = func.push_node(
        body,
        ElemTy::U64,
        Op::BoundsCheck {
            idx: tb_i,
            len: tb_lim,
        },
    );
    let loaded = func.push_node(
        body,
        elem_ty,
        Op::Load {
            mem: tb_mem,
            buf: b0,
            idx: chk,
        },
    );
    let loaded_i64 = cast_to(
        &mut func,
        body,
        TypedVal {
            id: loaded,
            ty: elem_ty,
        },
        ElemTy::I64,
    );
    let weighted = func.push_node(body, ElemTy::I64, Op::Mul(loaded_i64.id, scale));
    let next_acc = if rng.gen_range(2) == 0 {
        func.push_node(body, ElemTy::I64, Op::Add(tb_acc, weighted))
    } else {
        func.push_node(body, ElemTy::I64, Op::BitXor(tb_acc, weighted))
    };
    let next_i = func.push_node(body, ElemTy::U64, Op::Add(tb_i, c1));
    let cont = func.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, tb_lim));
    func.set_results(body, vec![cont, tb_mem, next_i, next_acc, tb_lim]);

    let theta = func.push_node(
        root,
        ElemTy::I64,
        Op::Theta {
            inputs: vec![mem0, i0, seed_x, lim],
            body,
            output_tys: vec![ElemTy::MemToken, ElemTy::U64, ElemTy::I64, ElemTy::U64],
        },
    );
    let out_acc = func.push_node(
        root,
        ElemTy::I64,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    func.return_tys = vec![ElemTy::I64];
    func.set_results(root, vec![out_acc]);

    let mut xs_vals = Vec::with_capacity(slice_len);
    for _ in 0..slice_len {
        xs_vals.push(rng.gen_i64(-10_000, 10_000));
    }
    let scalar_args = vec![rng.gen_i64(-10_000, 10_000)];
    GeneratedCase {
        index,
        family: FuzzFamily::BoundedTheta,
        func,
        scalar_args,
        buf_inputs: vec![xs_vals],
    }
}

trait SliceRngExt<T> {
    fn choose<'a>(&'a self, rng: &mut SplitMix64) -> &'a T;
}

impl<T> SliceRngExt<T> for [T] {
    fn choose<'a>(&'a self, rng: &mut SplitMix64) -> &'a T {
        rng.choose(self)
    }
}

fn gen_high_pressure_spill(rng: &mut SplitMix64, index: usize) -> GeneratedCase {
    let mut func = Function::new(format!("fuzz_spill_{index}"));
    let root = func.root_region;
    let a = func.add_param("a", ElemTy::I64, ElemTy::I64.natural_domain());
    let b = func.add_param("b", ElemTy::I64, ElemTy::I64.natural_domain());
    let c = func.add_param("c", ElemTy::I64, ElemTy::I64.natural_domain());
    let scalar_args = vec![
        rng.gen_arg_for_ty(ElemTy::I64),
        rng.gen_arg_for_ty(ElemTy::I64),
        rng.gen_arg_for_ty(ElemTy::I64),
    ];

    let live_width = 16 + rng.gen_range(7); // 16..=22 simultaneously live values (>14 GPRs!)
    let mut layer0 = Vec::with_capacity(live_width);
    let mut mod3 = 0usize;
    for _ in 0..live_width {
        let k_c = func.push_node(root, ElemTy::I64, Op::ConstInt(rng.gen_i64(1, 255)));
        let mul_c = func.push_node(root, ElemTy::I64, Op::ConstInt(rng.gen_i64(3, 31)));
        let base = match mod3 {
            0 => func.push_node(root, ElemTy::I64, Op::Add(a, k_c)),
            1 => func.push_node(root, ElemTy::I64, Op::BitXor(b, k_c)),
            _ => func.push_node(root, ElemTy::I64, Op::Sub(c, k_c)),
        };
        mod3 += 1;
        if mod3 == 3 {
            mod3 = 0;
        }
        let mixed = func.push_node(root, ElemTy::I64, Op::Mul(base, mul_c));
        layer0.push(mixed);
    }

    // Second pass overlaps all `live_width` values before reducing them in reverse order.
    let mut layer1 = Vec::with_capacity(live_width);
    let mut partner_idx = 5usize;
    for &l0 in &layer0 {
        let partner = layer0[partner_idx];
        partner_idx += 1;
        if partner_idx == live_width {
            partner_idx = 0;
        }
        let combined = match rng.gen_range(3) {
            0 => func.push_node(root, ElemTy::I64, Op::Add(l0, partner)),
            1 => func.push_node(root, ElemTy::I64, Op::BitXor(l0, partner)),
            _ => func.push_node(root, ElemTy::I64, Op::Sub(l0, partner)),
        };
        layer1.push(combined);
    }

    let mut acc = layer1[live_width - 1];
    for idx in (0..(live_width - 1)).rev() {
        let term = func.push_node(root, ElemTy::I64, Op::BitXor(layer1[idx], layer0[idx]));
        acc = if idx % 2 == 0 {
            func.push_node(root, ElemTy::I64, Op::Add(acc, term))
        } else {
            func.push_node(root, ElemTy::I64, Op::BitXor(acc, term))
        };
    }

    func.return_tys = vec![ElemTy::I64];
    func.set_results(root, vec![acc]);

    GeneratedCase {
        index,
        family: FuzzFamily::HighPressureSpill,
        func,
        scalar_args,
        buf_inputs: Vec::new(),
    }
}
