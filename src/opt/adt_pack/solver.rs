//! Zero-allocation disjoint bit-interval `VariantPackingSolver` and fail-closed validator.

use crate::ir::ElemTy;
use crate::opt::adt_pack::types::{
    AdtPackError, AdtSchema, BitInterval, FieldNiche, MAX_ADT_VARIANTS, MAX_SCALAR_BITS,
    MAX_VARIANT_FIELDS, PackedAdtPlan, PackedFieldSpec, PackedVariantSpec, TagEncoding,
    VariantSchema, ceil_log2_u8, max_unsigned_for_width,
};

/// Stateless zero-allocation bit-interval solver for `<= 64`-bit enums/ADTs.
#[derive(Clone, Copy, Debug, Default)]
pub struct VariantPackingSolver;

impl VariantPackingSolver {
    /// Solves an exact disjoint bit-interval layout packing `schema` into `U32` or `U64`.
    ///
    /// Performs zero heap allocations and fails closed (`Err`) on `> 64`-bit payloads,
    /// invalid bit intervals, or overlapping tag/field `BitInterval`s.
    pub fn solve(schema: &AdtSchema) -> Result<PackedAdtPlan, AdtPackError> {
        validate_schema_basics(schema)?;

        if schema.prefer_niche
            && schema.explicit_tag_width.is_none()
            && schema.pinned_tag_interval.is_none()
            && let Some(plan) = try_solve_niche(schema)?
        {
            validate_plan(&plan)?;
            return Ok(plan);
        }

        let plan = solve_explicit(schema)?;
        validate_plan(&plan)?;
        Ok(plan)
    }
}

/// Convenience entry point invoking `VariantPackingSolver::solve`.
pub fn solve_adt_packing(schema: &AdtSchema) -> Result<PackedAdtPlan, AdtPackError> {
    VariantPackingSolver::solve(schema)
}

/// Fail-closed verifier for any `PackedAdtPlan` (rejects overlaps, >64b layouts, bad carriers).
pub fn validate_plan(plan: &PackedAdtPlan) -> Result<(), AdtPackError> {
    let v_count = usize::from(plan.variant_count);
    if v_count == 0 {
        return Err(AdtPackError::EmptyAdt);
    }
    if v_count > MAX_ADT_VARIANTS {
        return Err(AdtPackError::TooManyVariants {
            count: v_count,
            max: MAX_ADT_VARIANTS,
        });
    }
    let carrier_bits = match plan.carrier_ty {
        ElemTy::U32 => 32u8,
        ElemTy::U64 => 64u8,
        other => {
            return Err(AdtPackError::InvalidCarrierType {
                carrier_ty: other,
                required_bits: plan.total_bits,
            });
        }
    };
    if plan.total_bits > MAX_SCALAR_BITS {
        return Err(AdtPackError::Exceeds64Bits {
            variant_idx: 0,
            required_bits: u16::from(plan.total_bits),
        });
    }
    if plan.total_bits > carrier_bits {
        return Err(AdtPackError::InvalidCarrierType {
            carrier_ty: plan.carrier_ty,
            required_bits: plan.total_bits,
        });
    }

    let variants = plan.active_variants();
    for (v_idx, v) in variants.iter().enumerate() {
        validate_variant_plan(plan, v_idx, v, carrier_bits)?;
    }

    if !plan.uses_niche && v_count > 1 {
        for i in 0..v_count {
            for j in (i + 1)..v_count {
                if variants[i].tag_bits == variants[j].tag_bits {
                    return Err(AdtPackError::DuplicateTagValue {
                        variant_a: i,
                        variant_b: j,
                        tag_bits: variants[i].tag_bits,
                    });
                }
            }
        }
    }
    Ok(())
}

fn validate_variant_plan(
    plan: &PackedAdtPlan,
    v_idx: usize,
    v: &PackedVariantSpec,
    carrier_bits: u8,
) -> Result<(), AdtPackError> {
    let f_count = usize::from(v.field_count);
    if f_count > MAX_VARIANT_FIELDS {
        return Err(AdtPackError::TooManyFields {
            variant_idx: v_idx,
            count: f_count,
            max: MAX_VARIANT_FIELDS,
        });
    }
    if !v.tag_interval.is_valid_in(carrier_bits) {
        return Err(AdtPackError::InvalidBitInterval {
            lo: v.tag_interval.lo,
            hi: v.tag_interval.hi,
            carrier_bits,
        });
    }
    let expected_tag_mask = v.tag_interval.mask64();
    if v.tag_mask != expected_tag_mask {
        return Err(AdtPackError::OverlappingBitInterval {
            variant_idx: v_idx,
            mask_a: v.tag_mask,
            mask_b: expected_tag_mask,
        });
    }

    match v.tag_encoding {
        TagEncoding::SingleVariant => {
            if plan.variant_count != 1 || v.tag_mask != 0 {
                return Err(AdtPackError::InsufficientTagWidth {
                    needed: ceil_log2_u8(usize::from(plan.variant_count)),
                    provided: 0,
                });
            }
        }
        TagEncoding::Explicit {
            interval,
            tag_bits,
            tag_mask,
        } => {
            if interval != v.tag_interval || tag_mask != v.tag_mask || tag_bits != v.tag_bits {
                return Err(AdtPackError::OverlappingBitInterval {
                    variant_idx: v_idx,
                    mask_a: tag_mask,
                    mask_b: v.tag_mask,
                });
            }
            let min_tag = ceil_log2_u8(usize::from(plan.variant_count));
            if interval.width() < min_tag {
                return Err(AdtPackError::InsufficientTagWidth {
                    needed: min_tag,
                    provided: interval.width(),
                });
            }
            if u128::from(tag_bits) > max_unsigned_for_width(interval.width()) {
                return Err(AdtPackError::TagValueOutOfRange {
                    variant_idx: v_idx,
                    tag_bits,
                    tag_width: interval.width(),
                });
            }
        }
        TagEncoding::NicheSentinel { niche_interval, .. }
        | TagEncoding::NichePayload { niche_interval, .. } => {
            if !niche_interval.is_valid_in(carrier_bits) || niche_interval.is_empty() {
                return Err(AdtPackError::InvalidBitInterval {
                    lo: niche_interval.lo,
                    hi: niche_interval.hi,
                    carrier_bits,
                });
            }
        }
    }

    let fields = v.active_fields();
    for (f_idx, f) in fields.iter().enumerate() {
        if !f.interval.is_valid_in(carrier_bits) {
            return Err(AdtPackError::InvalidBitInterval {
                lo: f.interval.lo,
                hi: f.interval.hi,
                carrier_bits,
            });
        }
        if f.interval.width() != f.bit_width {
            return Err(AdtPackError::FieldWidthMismatch {
                variant_idx: v_idx,
                field_idx: f_idx,
                expected: f.bit_width,
                got: f.interval.width(),
            });
        }
        let f_mask = f.interval.mask64();
        if (v.tag_mask & f_mask) != 0 {
            return Err(AdtPackError::OverlappingBitInterval {
                variant_idx: v_idx,
                mask_a: v.tag_mask,
                mask_b: f_mask,
            });
        }
        for other in &fields[(f_idx + 1)..] {
            let o_mask = other.interval.mask64();
            if (f_mask & o_mask) != 0 {
                return Err(AdtPackError::OverlappingBitInterval {
                    variant_idx: v_idx,
                    mask_a: f_mask,
                    mask_b: o_mask,
                });
            }
        }
    }
    Ok(())
}

fn validate_schema_basics(schema: &AdtSchema) -> Result<(), AdtPackError> {
    let v_count = usize::from(schema.variant_count);
    if v_count == 0 {
        return Err(AdtPackError::EmptyAdt);
    }
    if v_count > MAX_ADT_VARIANTS {
        return Err(AdtPackError::TooManyVariants {
            count: v_count,
            max: MAX_ADT_VARIANTS,
        });
    }
    for (v_idx, variant) in schema.active_variants().iter().enumerate() {
        let f_count = usize::from(variant.field_count);
        if f_count > MAX_VARIANT_FIELDS {
            return Err(AdtPackError::TooManyFields {
                variant_idx: v_idx,
                count: f_count,
                max: MAX_VARIANT_FIELDS,
            });
        }
        for (f_idx, field) in variant.active_fields().iter().enumerate() {
            if field.bit_width > MAX_SCALAR_BITS {
                return Err(AdtPackError::Exceeds64Bits {
                    variant_idx: v_idx,
                    required_bits: u16::from(field.bit_width),
                });
            }
            if let Some(FieldNiche::BoundedMax { max_valid }) = field.niche {
                let max_rep = max_unsigned_for_width(field.bit_width);
                if field.bit_width == 0 || u128::from(max_valid) >= max_rep {
                    return Err(AdtPackError::InvalidNicheSpec {
                        variant_idx: v_idx,
                        field_idx: f_idx,
                    });
                }
            }
            if matches!(field.niche, Some(FieldNiche::NonZero)) && field.bit_width == 0 {
                return Err(AdtPackError::InvalidNicheSpec {
                    variant_idx: v_idx,
                    field_idx: f_idx,
                });
            }
        }
    }
    Ok(())
}

fn try_solve_niche(schema: &AdtSchema) -> Result<Option<PackedAdtPlan>, AdtPackError> {
    let variants = schema.active_variants();
    if variants.len() < 2 {
        return Ok(None);
    }
    for v in variants {
        if v.pinned_tag_bits.is_some() {
            return Ok(None);
        }
        for f in v.active_fields() {
            if f.pinned_interval.is_some() {
                return Ok(None);
            }
        }
    }

    let mut payload_idx: Option<usize> = None;
    for (idx, v) in variants.iter().enumerate() {
        if v.field_count > 0 {
            if payload_idx.is_some() {
                return Ok(None);
            }
            payload_idx = Some(idx);
        }
    }
    let Some(p_idx) = payload_idx else {
        return Ok(None);
    };

    let p_var = &variants[p_idx];
    let mut sum_bits: u16 = 0;
    for f in p_var.active_fields() {
        sum_bits += u16::from(f.bit_width);
    }
    if sum_bits > u16::from(MAX_SCALAR_BITS) {
        return Ok(None);
    }

    let unit_count = variants.len() - 1;
    let mut chosen_niche: Option<(usize, FieldNiche, BitInterval)> = None;
    let mut cur_bit: u8 = 0;
    let mut packed_fields = [PackedFieldSpec::default(); MAX_VARIANT_FIELDS];
    for (f_idx, f) in p_var.active_fields().iter().enumerate() {
        let interval = BitInterval::new(cur_bit, cur_bit + f.bit_width)?;
        packed_fields[f_idx] = PackedFieldSpec {
            interval,
            bit_width: f.bit_width,
            signed: f.signed,
            elem_ty: f.elem_ty,
        };
        cur_bit += f.bit_width;

        if chosen_niche.is_none()
            && let Some(niche) = f.niche
            && !f.signed
        {
            let fits = match niche {
                FieldNiche::NonZero => unit_count == 1,
                FieldNiche::BoundedMax { max_valid } => {
                    let spare = max_unsigned_for_width(f.bit_width) - u128::from(max_valid);
                    spare >= unit_count as u128
                }
            };
            if fits {
                chosen_niche = Some((f_idx, niche, interval));
            }
        }
    }

    let Some((_, niche_kind, niche_interval)) = chosen_niche else {
        return Ok(None);
    };

    let total_bits = sum_bits as u8;
    let carrier_ty = if total_bits <= 32 {
        ElemTy::U32
    } else {
        ElemTy::U64
    };
    let mut out_variants = [PackedVariantSpec::default(); MAX_ADT_VARIANTS];
    let mut sentinel_cursor: u64 = match niche_kind {
        FieldNiche::NonZero => 0,
        FieldNiche::BoundedMax { max_valid } => max_valid + 1,
    };

    for (v_idx, out_slot) in out_variants.iter_mut().enumerate().take(variants.len()) {
        if v_idx == p_idx {
            *out_slot = PackedVariantSpec {
                variant_idx: v_idx,
                tag_bits: 0,
                tag_mask: 0,
                tag_interval: BitInterval::EMPTY,
                tag_encoding: TagEncoding::NichePayload {
                    niche_interval,
                    niche_kind,
                },
                field_count: p_var.field_count,
                fields: packed_fields,
            };
        } else {
            *out_slot = PackedVariantSpec {
                variant_idx: v_idx,
                tag_bits: sentinel_cursor,
                tag_mask: 0,
                tag_interval: BitInterval::EMPTY,
                tag_encoding: TagEncoding::NicheSentinel {
                    niche_interval,
                    sentinel: sentinel_cursor,
                },
                field_count: 0,
                fields: [PackedFieldSpec::default(); MAX_VARIANT_FIELDS],
            };
            sentinel_cursor += 1;
        }
    }

    Ok(Some(PackedAdtPlan {
        carrier_ty,
        total_bits,
        tag_width: 0,
        uses_niche: true,
        variant_count: schema.variant_count,
        variants: out_variants,
    }))
}

fn solve_explicit(schema: &AdtSchema) -> Result<PackedAdtPlan, AdtPackError> {
    let variants = schema.active_variants();
    let min_tag = ceil_log2_u8(variants.len());

    let tag_interval = resolve_tag_interval(schema, min_tag)?;
    let tag_width = tag_interval.width();
    let tag_mask = tag_interval.mask64();
    let tag_values = assign_tag_values(variants, tag_width)?;

    let mut max_hi = tag_interval.hi;
    let mut out_variants = [PackedVariantSpec::default(); MAX_ADT_VARIANTS];

    for (v_idx, v) in variants.iter().enumerate() {
        let mut used_mask = tag_mask;
        let mut out_fields = [PackedFieldSpec::default(); MAX_VARIANT_FIELDS];
        let mut total_field_bits: u16 = 0;

        for (f_idx, f) in v.active_fields().iter().enumerate() {
            let eff_w = f.effective_width();
            total_field_bits += u16::from(eff_w);
            if let Some(pi) = f.pinned_interval {
                if !pi.is_valid_in(MAX_SCALAR_BITS) {
                    return Err(AdtPackError::InvalidBitInterval {
                        lo: pi.lo,
                        hi: pi.hi,
                        carrier_bits: MAX_SCALAR_BITS,
                    });
                }
                if pi.width() != eff_w {
                    return Err(AdtPackError::FieldWidthMismatch {
                        variant_idx: v_idx,
                        field_idx: f_idx,
                        expected: eff_w,
                        got: pi.width(),
                    });
                }
                let p_mask = pi.mask64();
                if (used_mask & p_mask) != 0 {
                    return Err(AdtPackError::OverlappingBitInterval {
                        variant_idx: v_idx,
                        mask_a: used_mask,
                        mask_b: p_mask,
                    });
                }
                used_mask |= p_mask;
                if pi.hi > max_hi {
                    max_hi = pi.hi;
                }
                out_fields[f_idx] = PackedFieldSpec {
                    interval: pi,
                    bit_width: eff_w,
                    signed: f.signed,
                    elem_ty: f.elem_ty,
                };
            }
        }

        for (f_idx, f) in v.active_fields().iter().enumerate() {
            if f.pinned_interval.is_some() {
                continue;
            }
            let eff_w = f.effective_width();
            let interval = if eff_w == 0 {
                BitInterval::EMPTY
            } else {
                find_free_bit_interval(used_mask, eff_w).ok_or(AdtPackError::Exceeds64Bits {
                    variant_idx: v_idx,
                    required_bits: u16::from(tag_width) + total_field_bits,
                })?
            };
            used_mask |= interval.mask64();
            if interval.hi > max_hi {
                max_hi = interval.hi;
            }
            out_fields[f_idx] = PackedFieldSpec {
                interval,
                bit_width: eff_w,
                signed: f.signed,
                elem_ty: f.elem_ty,
            };
        }

        let tag_bits = tag_values[v_idx];
        let tag_encoding = if variants.len() == 1 && tag_width == 0 {
            TagEncoding::SingleVariant
        } else {
            TagEncoding::Explicit {
                interval: tag_interval,
                tag_bits,
                tag_mask,
            }
        };

        out_variants[v_idx] = PackedVariantSpec {
            variant_idx: v_idx,
            tag_bits,
            tag_mask,
            tag_interval,
            tag_encoding,
            field_count: v.field_count,
            fields: out_fields,
        };
    }

    let carrier_ty = if max_hi <= 32 {
        ElemTy::U32
    } else {
        ElemTy::U64
    };

    Ok(PackedAdtPlan {
        carrier_ty,
        total_bits: max_hi,
        tag_width,
        uses_niche: false,
        variant_count: schema.variant_count,
        variants: out_variants,
    })
}

fn resolve_tag_interval(schema: &AdtSchema, min_tag: u8) -> Result<BitInterval, AdtPackError> {
    if let Some(ti) = schema.pinned_tag_interval {
        if !ti.is_valid_in(MAX_SCALAR_BITS) {
            return Err(AdtPackError::InvalidBitInterval {
                lo: ti.lo,
                hi: ti.hi,
                carrier_bits: MAX_SCALAR_BITS,
            });
        }
        if let Some(req_w) = schema.explicit_tag_width
            && ti.width() != req_w
        {
            return Err(AdtPackError::InvalidBitInterval {
                lo: ti.lo,
                hi: ti.hi,
                carrier_bits: MAX_SCALAR_BITS,
            });
        }
        if ti.width() < min_tag {
            return Err(AdtPackError::InsufficientTagWidth {
                needed: min_tag,
                provided: ti.width(),
            });
        }
        return Ok(ti);
    }

    let tag_width = match schema.explicit_tag_width {
        Some(w) => {
            if w < min_tag {
                return Err(AdtPackError::InsufficientTagWidth {
                    needed: min_tag,
                    provided: w,
                });
            }
            if w > MAX_SCALAR_BITS {
                return Err(AdtPackError::Exceeds64Bits {
                    variant_idx: 0,
                    required_bits: u16::from(w),
                });
            }
            w
        }
        None => min_tag,
    };

    BitInterval::new(0, tag_width)
}

fn assign_tag_values(
    variants: &[VariantSchema],
    tag_width: u8,
) -> Result<[u64; MAX_ADT_VARIANTS], AdtPackError> {
    let mut tags = [0u64; MAX_ADT_VARIANTS];
    let mut used_mask: u64 = 0;
    let max_tag = max_unsigned_for_width(tag_width);

    for (v_idx, v) in variants.iter().enumerate() {
        if let Some(pinned) = v.pinned_tag_bits {
            if u128::from(pinned) > max_tag {
                return Err(AdtPackError::TagValueOutOfRange {
                    variant_idx: v_idx,
                    tag_bits: pinned,
                    tag_width,
                });
            }
            for prev in 0..v_idx {
                if variants[prev].pinned_tag_bits == Some(pinned) {
                    return Err(AdtPackError::DuplicateTagValue {
                        variant_a: prev,
                        variant_b: v_idx,
                        tag_bits: pinned,
                    });
                }
            }
            tags[v_idx] = pinned;
            if pinned < 64 {
                used_mask |= 1u64 << pinned;
            }
        }
    }

    let mut next_tag: u64 = 0;
    for (v_idx, v) in variants.iter().enumerate() {
        if v.pinned_tag_bits.is_some() {
            continue;
        }
        while next_tag < 64 && (used_mask & (1u64 << next_tag)) != 0 {
            next_tag += 1;
        }
        if u128::from(next_tag) > max_tag {
            return Err(AdtPackError::InsufficientTagWidth {
                needed: ceil_log2_u8(variants.len()),
                provided: tag_width,
            });
        }
        tags[v_idx] = next_tag;
        if next_tag < 64 {
            used_mask |= 1u64 << next_tag;
        }
        next_tag += 1;
    }

    Ok(tags)
}

fn find_free_bit_interval(used_mask: u64, width: u8) -> Option<BitInterval> {
    if width == 0 {
        return Some(BitInterval::EMPTY);
    }
    if width > MAX_SCALAR_BITS {
        return None;
    }
    let mut lo: u8 = 0;
    while lo + width <= MAX_SCALAR_BITS {
        let candidate = BitInterval { lo, hi: lo + width };
        if (used_mask & candidate.mask64()) == 0 {
            return Some(candidate);
        }
        lo += 1;
    }
    None
}
