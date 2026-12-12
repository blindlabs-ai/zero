//! Pure bit-exact RVSDG scalar encode/decode lowering for packed <= 64-bit ADTs.

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind, ValueDomain};
use crate::opt::adt_pack::solver::validate_plan;
use crate::opt::adt_pack::types::{
    AdtPackError, BitInterval, PackedAdtPlan, PackedFieldSpec, TagEncoding, low_bit_mask,
};

fn push_node(
    func: &mut Function,
    region: RegionId,
    ty: ElemTy,
    op: Op,
) -> Result<NodeId, AdtPackError> {
    Ok(func.push_node(region, ty, op))
}

fn push_const(
    func: &mut Function,
    region: RegionId,
    ty: ElemTy,
    val: i64,
) -> Result<NodeId, AdtPackError> {
    push_node(func, region, ty, Op::ConstInt(val))
}

fn cast_if_needed(
    func: &mut Function,
    region: RegionId,
    val: NodeId,
    to: ElemTy,
    signed: bool,
) -> Result<NodeId, AdtPackError> {
    if func.nodes.get(val).is_some_and(|n| n.ty == to) {
        return Ok(val);
    }
    push_node(func, region, to, Op::Cast { val, to, signed })
}

fn emit_extract_interval(
    func: &mut Function,
    region: RegionId,
    carrier_ty: ElemTy,
    packed_node: NodeId,
    interval: BitInterval,
) -> Result<NodeId, AdtPackError> {
    if interval.is_empty() {
        return push_const(func, region, carrier_ty, 0);
    }
    let src = cast_if_needed(func, region, packed_node, carrier_ty, false)?;
    let shifted = if interval.lo > 0 {
        let amt = push_const(func, region, carrier_ty, i64::from(interval.lo))?;
        push_node(func, region, carrier_ty, Op::Ushr(src, amt))?
    } else {
        src
    };
    let width = interval.width();
    if width >= carrier_ty.bits() {
        Ok(shifted)
    } else {
        let mask_val = low_bit_mask(width) as i64;
        let mask_node = push_const(func, region, carrier_ty, mask_val)?;
        push_node(func, region, carrier_ty, Op::BitAnd(shifted, mask_node))
    }
}

/// Emits pure RVSDG shift/mask/or nodes encoding `variant_idx` and `field_vals`
/// into a single scalar of type `plan.carrier_ty` (`ElemTy::U32` or `ElemTy::U64`).
pub fn emit_encode_variant_nodes(
    func: &mut Function,
    region: RegionId,
    plan: &PackedAdtPlan,
    variant_idx: usize,
    field_vals: &[NodeId],
) -> Result<NodeId, AdtPackError> {
    validate_plan(plan)?;
    let v_count = usize::from(plan.variant_count);
    if variant_idx >= v_count {
        return Err(AdtPackError::InvalidVariantIndex {
            variant_idx,
            count: v_count,
        });
    }
    let variant = &plan.variants[variant_idx];
    let expected_fields = usize::from(variant.field_count);
    if field_vals.len() != expected_fields {
        return Err(AdtPackError::FieldArityMismatch {
            variant_idx,
            expected: expected_fields,
            got: field_vals.len(),
        });
    }

    let cty = plan.carrier_ty;
    let init_bits: u64 = match variant.tag_encoding {
        TagEncoding::SingleVariant | TagEncoding::NichePayload { .. } => 0,
        TagEncoding::Explicit {
            interval, tag_bits, ..
        } => tag_bits << interval.lo,
        TagEncoding::NicheSentinel {
            niche_interval,
            sentinel,
        } => sentinel << niche_interval.lo,
    };

    let mut acc: Option<NodeId> = if init_bits != 0 || expected_fields == 0 {
        Some(push_const(func, region, cty, init_bits as i64)?)
    } else {
        None
    };

    for (f_spec, &val_node) in variant.active_fields().iter().zip(field_vals.iter()) {
        if f_spec.interval.is_empty() {
            continue;
        }
        let widened = cast_if_needed(func, region, val_node, cty, false)?;
        let masked = if f_spec.bit_width < cty.bits() {
            let mask_val = low_bit_mask(f_spec.bit_width) as i64;
            let mask_node = push_const(func, region, cty, mask_val)?;
            push_node(func, region, cty, Op::BitAnd(widened, mask_node))?
        } else {
            widened
        };
        let shifted = if f_spec.interval.lo > 0 {
            let amt = push_const(func, region, cty, i64::from(f_spec.interval.lo))?;
            push_node(func, region, cty, Op::Shl(masked, amt))?
        } else {
            masked
        };
        acc = Some(match acc {
            None => shifted,
            Some(prev) => push_node(func, region, cty, Op::BitOr(prev, shifted))?,
        });
    }

    let raw_out = match acc {
        Some(n) => n,
        None => push_const(func, region, cty, 0)?,
    };
    if cty == ElemTy::U32 {
        push_node(
            func,
            region,
            ElemTy::U32,
            Op::Cast {
                val: raw_out,
                to: ElemTy::U32,
                signed: false,
            },
        )
    } else {
        Ok(raw_out)
    }
}

/// Emits pure RVSDG shift/mask/compare/select nodes decoding the canonical `variant_idx` (`ElemTy::U64`).
pub fn emit_decode_tag_node(
    func: &mut Function,
    region: RegionId,
    plan: &PackedAdtPlan,
    packed_node: NodeId,
) -> Result<NodeId, AdtPackError> {
    validate_plan(plan)?;
    let variants = plan.active_variants();
    if variants.len() == 1 {
        return push_const(func, region, ElemTy::U64, 0);
    }

    if !plan.uses_niche {
        let tag_interval = variants[0].tag_interval;
        let raw_tag =
            emit_extract_interval(func, region, plan.carrier_ty, packed_node, tag_interval)?;
        let raw_u64 = cast_if_needed(func, region, raw_tag, ElemTy::U64, false)?;
        let identity_tags = variants
            .iter()
            .enumerate()
            .all(|(idx, v)| v.tag_bits == idx as u64);
        if identity_tags {
            return Ok(raw_u64);
        }
        let mut acc = push_const(func, region, ElemTy::U64, (variants.len() - 1) as i64)?;
        for (v_idx, v) in variants.iter().enumerate().rev().skip(1) {
            let expected = push_const(func, region, ElemTy::U64, v.tag_bits as i64)?;
            let is_match = push_node(
                func,
                region,
                ElemTy::Bool,
                Op::Cmp(CmpKind::Eq, raw_u64, expected),
            )?;
            let idx_const = push_const(func, region, ElemTy::U64, v_idx as i64)?;
            acc = push_node(
                func,
                region,
                ElemTy::U64,
                Op::Select {
                    cond: is_match,
                    t_val: idx_const,
                    f_val: acc,
                },
            )?;
        }
        return Ok(acc);
    }

    let mut payload_idx = 0usize;
    let mut niche_interval = BitInterval::EMPTY;
    for (idx, v) in variants.iter().enumerate() {
        if let TagEncoding::NichePayload {
            niche_interval: ni, ..
        } = v.tag_encoding
        {
            payload_idx = idx;
            niche_interval = ni;
            break;
        }
    }
    let niche_raw =
        emit_extract_interval(func, region, plan.carrier_ty, packed_node, niche_interval)?;
    let niche_u64 = cast_if_needed(func, region, niche_raw, ElemTy::U64, false)?;
    let mut acc = push_const(func, region, ElemTy::U64, payload_idx as i64)?;
    for (v_idx, v) in variants.iter().enumerate() {
        if let TagEncoding::NicheSentinel { sentinel, .. } = v.tag_encoding {
            let sent_node = push_const(func, region, ElemTy::U64, sentinel as i64)?;
            let is_sent = push_node(
                func,
                region,
                ElemTy::Bool,
                Op::Cmp(CmpKind::Eq, niche_u64, sent_node),
            )?;
            let idx_node = push_const(func, region, ElemTy::U64, v_idx as i64)?;
            acc = push_node(
                func,
                region,
                ElemTy::U64,
                Op::Select {
                    cond: is_sent,
                    t_val: idx_node,
                    f_val: acc,
                },
            )?;
        }
    }
    Ok(acc)
}

/// Emits pure RVSDG shift/mask/cast nodes extracting `field_idx` of `variant_idx`.
pub fn emit_decode_field_node(
    func: &mut Function,
    region: RegionId,
    plan: &PackedAdtPlan,
    packed_node: NodeId,
    variant_idx: usize,
    field_idx: usize,
) -> Result<NodeId, AdtPackError> {
    validate_plan(plan)?;
    let v_count = usize::from(plan.variant_count);
    if variant_idx >= v_count {
        return Err(AdtPackError::InvalidVariantIndex {
            variant_idx,
            count: v_count,
        });
    }
    let variant = &plan.variants[variant_idx];
    let f_count = usize::from(variant.field_count);
    if field_idx >= f_count {
        return Err(AdtPackError::InvalidFieldIndex {
            variant_idx,
            field_idx,
            count: f_count,
        });
    }
    let f_spec: PackedFieldSpec = variant.fields[field_idx];
    if f_spec.interval.is_empty() {
        return push_const(func, region, f_spec.elem_ty, 0);
    }

    let extracted =
        emit_extract_interval(func, region, plan.carrier_ty, packed_node, f_spec.interval)?;
    let std_signed = f_spec.signed
        && f_spec.bit_width == f_spec.elem_ty.bits()
        && matches!(
            f_spec.elem_ty,
            ElemTy::I8 | ElemTy::I16 | ElemTy::I32 | ElemTy::I64
        );
    if std_signed {
        return push_node(
            func,
            region,
            f_spec.elem_ty,
            Op::Cast {
                val: extracted,
                to: f_spec.elem_ty,
                signed: true,
            },
        );
    }
    if f_spec.signed && f_spec.bit_width < 64 {
        let as_i64 = cast_if_needed(func, region, extracted, ElemTy::I64, false)?;
        let shift_amt = push_const(func, region, ElemTy::I64, i64::from(64 - f_spec.bit_width))?;
        let shl = push_node(func, region, ElemTy::I64, Op::Shl(as_i64, shift_amt))?;
        let shr = push_node(func, region, ElemTy::I64, Op::Shr(shl, shift_amt))?;
        return cast_if_needed(func, region, shr, f_spec.elem_ty, true);
    }
    cast_if_needed(func, region, extracted, f_spec.elem_ty, f_spec.signed)
}

fn init_variant_func(
    name: &str,
    plan: &PackedAdtPlan,
    variant_idx: usize,
) -> Result<(Function, RegionId, usize), AdtPackError> {
    validate_plan(plan)?;
    let v_count = usize::from(plan.variant_count);
    if variant_idx >= v_count {
        return Err(AdtPackError::InvalidVariantIndex {
            variant_idx,
            count: v_count,
        });
    }
    let func = Function::new(name);
    let root = func.root_region;
    let f_count = usize::from(plan.variants[variant_idx].field_count);
    Ok((func, root, f_count))
}

fn finish_decode_results(
    func: &mut Function,
    root: RegionId,
    plan: &PackedAdtPlan,
    packed: NodeId,
    variant_idx: usize,
    f_count: usize,
) -> Result<(), AdtPackError> {
    func.return_tys.reserve(1 + f_count);
    func.return_tys.push(ElemTy::U64);
    for f in plan.variants[variant_idx].active_fields() {
        func.return_tys.push(f.elem_ty);
    }
    let mut results = Vec::with_capacity(func.return_tys.len());
    results.push(emit_decode_tag_node(func, root, plan, packed)?);
    for f_idx in 0..f_count {
        results.push(emit_decode_field_node(
            func,
            root,
            plan,
            packed,
            variant_idx,
            f_idx,
        )?);
    }
    func.set_results(root, results);
    func.validate().map_err(|_| AdtPackError::RvsdgBuildError)
}

fn build_encoded_variant_prefix(
    name: &str,
    plan: &PackedAdtPlan,
    variant_idx: usize,
) -> Result<(Function, RegionId, usize, NodeId), AdtPackError> {
    let (mut func, root, f_count) = init_variant_func(name, plan, variant_idx)?;
    let mut param_ids = Vec::with_capacity(f_count);
    for (idx, f) in plan.variants[variant_idx]
        .active_fields()
        .iter()
        .enumerate()
    {
        param_ids.push(func.add_param(format!("f{idx}"), f.elem_ty, f.elem_ty.natural_domain()));
    }
    let packed = emit_encode_variant_nodes(&mut func, root, plan, variant_idx, &param_ids)?;
    Ok((func, root, f_count, packed))
}

/// Builds a validated scalar RVSDG `Function` encoding `variant_idx` into `plan.carrier_ty`.
pub fn build_encode_function(
    name: &str,
    plan: &PackedAdtPlan,
    variant_idx: usize,
) -> Result<Function, AdtPackError> {
    let (mut func, root, _, encoded) = build_encoded_variant_prefix(name, plan, variant_idx)?;
    func.return_tys = vec![plan.carrier_ty];
    func.set_results(root, vec![encoded]);
    func.validate().map_err(|_| AdtPackError::RvsdgBuildError)?;
    Ok(func)
}

/// Builds a validated scalar RVSDG `Function` decoding `packed -> (variant_idx, fields...)`.
pub fn build_decode_function(
    name: &str,
    plan: &PackedAdtPlan,
    variant_idx: usize,
) -> Result<Function, AdtPackError> {
    let (mut func, root, f_count) = init_variant_func(name, plan, variant_idx)?;
    let packed = func.add_param("packed", plan.carrier_ty, plan.carrier_ty.natural_domain());
    finish_decode_results(&mut func, root, plan, packed, variant_idx, f_count)?;
    Ok(func)
}

/// Builds a single RVSDG `Function` performing `encode -> decode` round-trip for `variant_idx`.
pub fn build_roundtrip_function(
    name: &str,
    plan: &PackedAdtPlan,
    variant_idx: usize,
) -> Result<Function, AdtPackError> {
    let (mut func, root, f_count, packed) = build_encoded_variant_prefix(name, plan, variant_idx)?;
    finish_decode_results(&mut func, root, plan, packed, variant_idx, f_count)?;
    Ok(func)
}

/// Builds a multi-variant RVSDG `Function` using `Op::Gamma` to encode `(variant_idx, fields...)`
/// into `plan.carrier_ty` and then decode `(decoded_tag, decoded_fields...)` in one IR graph.
pub fn build_gamma_roundtrip_function(
    name: &str,
    plan: &PackedAdtPlan,
) -> Result<Function, AdtPackError> {
    validate_plan(plan)?;
    let variants = plan.active_variants();
    let max_fields = variants
        .iter()
        .map(|v| usize::from(v.field_count))
        .max()
        .unwrap_or(0);

    let mut func = Function::new(name);
    func.return_tys = vec![ElemTy::U64; 1 + max_fields];
    let root = func.root_region;
    let tag_param = func.add_param(
        "variant_idx",
        ElemTy::U64,
        ValueDomain::range(0, variants.len() as i128 - 1),
    );
    let mut field_params = Vec::with_capacity(max_fields);
    for idx in 0..max_fields {
        field_params.push(func.add_param(format!("arg{idx}"), ElemTy::U64, ValueDomain::top()));
    }

    let mut enc_branches = Vec::with_capacity(variants.len());
    for (v_idx, v) in variants.iter().enumerate() {
        let br = func.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: v_idx,
            },
        );
        let mut br_args = Vec::with_capacity(max_fields);
        for a_idx in 0..field_params.len() {
            let arg_id = func.add_region_arg(br, ElemTy::U64, None);
            if a_idx < usize::from(v.field_count) {
                let target_ty = v.fields[a_idx].elem_ty;
                let cast = cast_if_needed(&mut func, br, arg_id, target_ty, target_ty.is_signed())?;
                br_args.push(cast);
            }
        }
        let packed_v = emit_encode_variant_nodes(&mut func, br, plan, v_idx, &br_args)?;
        func.set_results(br, vec![packed_v]);
        enc_branches.push(br);
    }

    let enc_gamma = push_node(
        &mut func,
        root,
        plan.carrier_ty,
        Op::Gamma {
            pred: tag_param,
            inputs: field_params,
            branches: enc_branches.clone(),
            output_tys: vec![plan.carrier_ty],
        },
    )?;
    for (branch_idx, br) in enc_branches.into_iter().enumerate() {
        func.regions[br].kind = RegionKind::GammaBranch {
            gamma_node: enc_gamma,
            branch_idx,
        };
    }
    let packed = push_node(
        &mut func,
        root,
        plan.carrier_ty,
        Op::Project {
            owner: enc_gamma,
            index: 0,
        },
    )?;
    let decoded_tag = emit_decode_tag_node(&mut func, root, plan, packed)?;

    let mut dec_branches = Vec::with_capacity(variants.len());
    let dec_out_tys = vec![ElemTy::U64; max_fields];
    for (v_idx, v) in variants.iter().enumerate() {
        let br = func.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: v_idx,
            },
        );
        let br_packed = func.add_region_arg(br, plan.carrier_ty, None);
        let mut br_outs = Vec::with_capacity(max_fields);
        for f_idx in 0..max_fields {
            if f_idx < usize::from(v.field_count) {
                let val = emit_decode_field_node(&mut func, br, plan, br_packed, v_idx, f_idx)?;
                let as_u64 = cast_if_needed(&mut func, br, val, ElemTy::U64, false)?;
                br_outs.push(as_u64);
            } else {
                br_outs.push(push_const(&mut func, br, ElemTy::U64, 0)?);
            }
        }
        func.set_results(br, br_outs);
        dec_branches.push(br);
    }

    let mut results = Vec::with_capacity(1 + max_fields);
    results.push(decoded_tag);
    if max_fields > 0 {
        let dec_gamma = push_node(
            &mut func,
            root,
            ElemTy::U64,
            Op::Gamma {
                pred: decoded_tag,
                inputs: vec![packed],
                branches: dec_branches.clone(),
                output_tys: dec_out_tys,
            },
        )?;
        for (branch_idx, br) in dec_branches.into_iter().enumerate() {
            func.regions[br].kind = RegionKind::GammaBranch {
                gamma_node: dec_gamma,
                branch_idx,
            };
        }
        for index in 0..max_fields {
            results.push(push_node(
                &mut func,
                root,
                ElemTy::U64,
                Op::Project {
                    owner: dec_gamma,
                    index,
                },
            )?);
        }
    }
    func.set_results(root, results);
    func.validate().map_err(|_| AdtPackError::RvsdgBuildError)?;
    Ok(func)
}
