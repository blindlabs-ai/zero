//! Algebraic types and schemas for <= 64-bit disjoint bit-interval ADT packing.

use crate::ir::ElemTy;

/// Maximum number of enum variants supported by the zero-alloc packing solver.
pub const MAX_ADT_VARIANTS: usize = 32;

/// Maximum number of payload fields per variant supported without heap allocation.
pub const MAX_VARIANT_FIELDS: usize = 8;

/// Maximum scalar carrier bit width (`ElemTy::U64`).
pub const MAX_SCALAR_BITS: u8 = 64;

/// Fail-closed errors returned by `VariantPackingSolver`, plan validation, and RVSDG lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdtPackError {
    EmptyAdt,
    TooManyVariants {
        count: usize,
        max: usize,
    },
    TooManyFields {
        variant_idx: usize,
        count: usize,
        max: usize,
    },
    Exceeds64Bits {
        variant_idx: usize,
        required_bits: u16,
    },
    InsufficientTagWidth {
        needed: u8,
        provided: u8,
    },
    InvalidBitInterval {
        lo: u8,
        hi: u8,
        carrier_bits: u8,
    },
    OverlappingBitInterval {
        variant_idx: usize,
        mask_a: u64,
        mask_b: u64,
    },
    FieldWidthMismatch {
        variant_idx: usize,
        field_idx: usize,
        expected: u8,
        got: u8,
    },
    DuplicateTagValue {
        variant_a: usize,
        variant_b: usize,
        tag_bits: u64,
    },
    TagValueOutOfRange {
        variant_idx: usize,
        tag_bits: u64,
        tag_width: u8,
    },
    InvalidCarrierType {
        carrier_ty: ElemTy,
        required_bits: u8,
    },
    InvalidNicheSpec {
        variant_idx: usize,
        field_idx: usize,
    },
    InvalidVariantIndex {
        variant_idx: usize,
        count: usize,
    },
    InvalidFieldIndex {
        variant_idx: usize,
        field_idx: usize,
        count: usize,
    },
    FieldArityMismatch {
        variant_idx: usize,
        expected: usize,
        got: usize,
    },
    UnsupportedFieldWidth {
        width: u8,
    },
    RvsdgBuildError,
}

/// Half-open bit interval `[lo, hi)` inside a <= 64-bit scalar carrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitInterval {
    pub lo: u8,
    pub hi: u8,
}

impl BitInterval {
    /// Empty bit interval `[0, 0)` with mask `0`.
    pub const EMPTY: Self = Self { lo: 0, hi: 0 };

    /// Constructs a validated bit interval `[lo, hi)` within `0..=64`.
    pub const fn new(lo: u8, hi: u8) -> Result<Self, AdtPackError> {
        if lo > hi || hi > MAX_SCALAR_BITS {
            return Err(AdtPackError::InvalidBitInterval {
                lo,
                hi,
                carrier_bits: MAX_SCALAR_BITS,
            });
        }
        Ok(Self { lo, hi })
    }

    /// Number of bits spanned by `[lo, hi)`.
    #[must_use]
    pub const fn width(self) -> u8 {
        if self.hi >= self.lo {
            self.hi - self.lo
        } else {
            0
        }
    }

    /// True if this interval contains zero bits.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.lo >= self.hi
    }

    /// True if `lo <= hi` and `hi <= carrier_bits <= 64`.
    #[must_use]
    pub const fn is_valid_in(self, carrier_bits: u8) -> bool {
        carrier_bits <= MAX_SCALAR_BITS && self.lo <= self.hi && self.hi <= carrier_bits
    }

    /// Exact 64-bit mask with bits `[lo, hi)` set to 1.
    #[must_use]
    pub const fn mask64(self) -> u64 {
        if self.lo >= self.hi || self.lo >= MAX_SCALAR_BITS {
            return 0;
        }
        let w = self.hi - self.lo;
        if self.lo as u16 + w as u16 > MAX_SCALAR_BITS as u16 {
            return 0;
        }
        let low_mask = low_bit_mask(w);
        low_mask << self.lo
    }

    /// True iff two bit intervals share at least one bit position.
    #[must_use]
    pub const fn overlaps(self, other: Self) -> bool {
        (self.mask64() & other.mask64()) != 0
    }
}

/// Low `w` bits set to `1` (`0` -> `0`, `64` -> `u64::MAX`).
#[must_use]
pub const fn low_bit_mask(width: u8) -> u64 {
    if width == 0 {
        0
    } else if width >= MAX_SCALAR_BITS {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

/// Maximum unsigned value representable in `width` bits (`0..=64`).
#[must_use]
pub const fn max_unsigned_for_width(width: u8) -> u128 {
    if width == 0 {
        0
    } else if width >= MAX_SCALAR_BITS {
        u64::MAX as u128
    } else {
        (1u128 << width) - 1
    }
}

/// Minimum bit count needed to represent `count` distinct states (`ceil(log2(count))`).
#[must_use]
pub const fn ceil_log2_u8(count: usize) -> u8 {
    if count <= 1 {
        0
    } else {
        let mut bits: u8 = 0;
        let mut cap: usize = 1;
        while cap < count {
            cap <<= 1;
            bits += 1;
        }
        bits
    }
}

/// Sound value-range niche attached to an ADT field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldNiche {
    /// Value `0` is forbidden (`1..=(2^w - 1)` valid); `0` can encode a unit variant.
    NonZero,
    /// Valid values are restricted to `0..=max_valid`, leaving `(max_valid + 1)..=(2^w - 1)` free.
    BoundedMax { max_valid: u64 },
}

/// Schema description for a single payload field within an enum variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldSchema {
    pub bit_width: u8,
    pub signed: bool,
    pub elem_ty: ElemTy,
    pub niche: Option<FieldNiche>,
    pub pinned_interval: Option<BitInterval>,
}

impl FieldSchema {
    /// Unsigned integer field of `bit_width` bits (`0..=64`).
    #[must_use]
    pub const fn unsigned(bit_width: u8) -> Self {
        Self {
            bit_width,
            signed: false,
            elem_ty: default_elem_ty(bit_width, false),
            niche: None,
            pinned_interval: None,
        }
    }

    /// Signed integer field of `bit_width` bits (`1..=64`).
    #[must_use]
    pub const fn signed(bit_width: u8) -> Self {
        Self {
            bit_width,
            signed: true,
            elem_ty: default_elem_ty(bit_width, true),
            niche: None,
            pinned_interval: None,
        }
    }

    /// Field schema derived directly from an RVSDG `ElemTy`.
    pub const fn from_elem_ty(ty: ElemTy) -> Result<Self, AdtPackError> {
        let bit_width = match ty {
            ElemTy::MemToken | ElemTy::Ptr => {
                return Err(AdtPackError::UnsupportedFieldWidth { width: ty.bits() });
            }
            ElemTy::Bool => 1,
            _ => ty.bits(),
        };
        Ok(Self {
            bit_width,
            signed: ty.is_signed(),
            elem_ty: ty,
            niche: None,
            pinned_interval: None,
        })
    }

    /// Attaches a sound value-range niche to this field.
    #[must_use]
    pub const fn with_niche(mut self, niche: FieldNiche) -> Self {
        self.niche = Some(niche);
        self
    }

    /// Pins this field to an explicit bit interval (fail-closed if overlapping).
    #[must_use]
    pub const fn with_pinned(mut self, interval: BitInterval) -> Self {
        self.pinned_interval = Some(interval);
        self
    }

    /// Effective bit width required when explicit tagging is used.
    #[must_use]
    pub const fn effective_width(self) -> u8 {
        match self.niche {
            Some(FieldNiche::BoundedMax { max_valid }) if self.bit_width > 0 => {
                if max_valid == 0 {
                    0
                } else {
                    let needed = (64 - max_valid.leading_zeros()) as u8;
                    if needed < self.bit_width {
                        needed
                    } else {
                        self.bit_width
                    }
                }
            }
            _ => self.bit_width,
        }
    }
}

impl Default for FieldSchema {
    fn default() -> Self {
        Self::unsigned(0)
    }
}

/// Maps `(bit_width, signed)` to the smallest matching unsigned/signed RVSDG `ElemTy`.
#[must_use]
pub const fn default_elem_ty(bit_width: u8, signed: bool) -> ElemTy {
    if signed {
        if bit_width <= 8 {
            ElemTy::I8
        } else if bit_width <= 16 {
            ElemTy::I16
        } else if bit_width <= 32 {
            ElemTy::I32
        } else {
            ElemTy::I64
        }
    } else if bit_width == 1 {
        ElemTy::Bool
    } else if bit_width <= 8 {
        ElemTy::U8
    } else if bit_width <= 16 {
        ElemTy::U16
    } else if bit_width <= 32 {
        ElemTy::U32
    } else {
        ElemTy::U64
    }
}

/// Schema description for one ADT variant (stack-allocated, up to `MAX_VARIANT_FIELDS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VariantSchema {
    pub field_count: u8,
    pub fields: [FieldSchema; MAX_VARIANT_FIELDS],
    pub pinned_tag_bits: Option<u64>,
}

impl Default for VariantSchema {
    fn default() -> Self {
        Self::unit()
    }
}

fn fill_fixed_prefix<T: Copy, const N: usize>(
    count: usize,
    init: T,
    too_many: AdtPackError,
    mut make_item: impl FnMut(usize) -> Result<T, AdtPackError>,
) -> Result<[T; N], AdtPackError> {
    if count > N {
        return Err(too_many);
    }
    let mut out = [init; N];
    for (idx, slot) in out.iter_mut().enumerate().take(count) {
        *slot = make_item(idx)?;
    }
    Ok(out)
}

impl VariantSchema {
    /// Unit variant carrying zero payload fields.
    #[must_use]
    pub const fn unit() -> Self {
        Self {
            field_count: 0,
            fields: [FieldSchema::unsigned(0); MAX_VARIANT_FIELDS],
            pinned_tag_bits: None,
        }
    }

    /// Builds a variant from a slice of `FieldSchema`s without heap allocation.
    pub fn from_slice(variant_idx: usize, slice: &[FieldSchema]) -> Result<Self, AdtPackError> {
        Self::build(variant_idx, slice.len(), |i| slice[i])
    }

    /// Builds a variant from unsigned payload bit widths without heap allocation.
    pub fn from_widths(variant_idx: usize, widths: &[u8]) -> Result<Self, AdtPackError> {
        Self::build(variant_idx, widths.len(), |i| {
            FieldSchema::unsigned(widths[i])
        })
    }

    fn build(
        variant_idx: usize,
        count: usize,
        mut f: impl FnMut(usize) -> FieldSchema,
    ) -> Result<Self, AdtPackError> {
        let too_many = AdtPackError::TooManyFields {
            variant_idx,
            count,
            max: MAX_VARIANT_FIELDS,
        };
        let fields = fill_fixed_prefix(count, FieldSchema::unsigned(0), too_many, |i| Ok(f(i)))?;
        Ok(Self {
            field_count: count as u8,
            fields,
            pinned_tag_bits: None,
        })
    }

    /// Pins an explicit discriminant value for this variant.
    #[must_use]
    pub const fn with_tag_bits(mut self, tag_bits: u64) -> Self {
        self.pinned_tag_bits = Some(tag_bits);
        self
    }

    /// Active slice of fields in this variant.
    #[must_use]
    pub fn active_fields(&self) -> &[FieldSchema] {
        &self.fields[..usize::from(self.field_count)]
    }
}

/// Complete ADT schema passed to `VariantPackingSolver` (stack-allocated, 0 heap bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdtSchema {
    pub variant_count: u8,
    pub variants: [VariantSchema; MAX_ADT_VARIANTS],
    pub explicit_tag_width: Option<u8>,
    pub pinned_tag_interval: Option<BitInterval>,
    pub prefer_niche: bool,
}

impl Default for AdtSchema {
    fn default() -> Self {
        Self {
            variant_count: 0,
            variants: [VariantSchema::unit(); MAX_ADT_VARIANTS],
            explicit_tag_width: None,
            pinned_tag_interval: None,
            prefer_niche: true,
        }
    }
}

impl AdtSchema {
    /// Builds an `AdtSchema` from a slice of `VariantSchema`s.
    pub fn from_variants(slice: &[VariantSchema]) -> Result<Self, AdtPackError> {
        Self::build(slice.len(), |i| Ok(slice[i]))
    }

    /// Builds an `AdtSchema` directly from per-variant unsigned payload bit widths.
    pub fn from_widths(variant_widths: &[&[u8]]) -> Result<Self, AdtPackError> {
        Self::build(variant_widths.len(), |i| {
            VariantSchema::from_widths(i, variant_widths[i])
        })
    }

    fn build(
        count: usize,
        f: impl FnMut(usize) -> Result<VariantSchema, AdtPackError>,
    ) -> Result<Self, AdtPackError> {
        if count == 0 {
            return Err(AdtPackError::EmptyAdt);
        }
        let too_many = AdtPackError::TooManyVariants {
            count,
            max: MAX_ADT_VARIANTS,
        };
        let variants = fill_fixed_prefix(count, VariantSchema::unit(), too_many, f)?;
        Ok(Self {
            variant_count: count as u8,
            variants,
            explicit_tag_width: None,
            pinned_tag_interval: None,
            prefer_niche: true,
        })
    }

    /// Requests a specific explicit tag width (`>= ceil(log2(variant_count))`).
    #[must_use]
    pub const fn with_tag_width(mut self, width: u8) -> Self {
        self.explicit_tag_width = Some(width);
        self
    }

    /// Pins the explicit tag to a fixed bit interval (validated for disjointness).
    #[must_use]
    pub const fn with_pinned_tag_interval(mut self, interval: BitInterval) -> Self {
        self.pinned_tag_interval = Some(interval);
        self
    }

    /// Controls whether sound value-range niche reuse is attempted before explicit tagging.
    #[must_use]
    pub const fn with_prefer_niche(mut self, prefer_niche: bool) -> Self {
        self.prefer_niche = prefer_niche;
        self
    }

    /// Active slice of variants in this schema.
    #[must_use]
    pub fn active_variants(&self) -> &[VariantSchema] {
        &self.variants[..usize::from(self.variant_count)]
    }
}

/// Discriminant encoding mode for one packed variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TagEncoding {
    /// Single-variant ADT requiring zero discriminant bits.
    SingleVariant,
    /// Explicit contiguous tag bits in `interval` equal to `tag_bits`.
    Explicit {
        interval: BitInterval,
        tag_bits: u64,
        tag_mask: u64,
    },
    /// Unit variant represented by `niche_interval == sentinel`.
    NicheSentinel {
        niche_interval: BitInterval,
        sentinel: u64,
    },
    /// Payload variant active whenever the niche field holds a valid non-sentinel value.
    NichePayload {
        niche_interval: BitInterval,
        niche_kind: FieldNiche,
    },
}

/// Solved bit-interval layout for one field inside a packed variant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackedFieldSpec {
    pub interval: BitInterval,
    pub bit_width: u8,
    pub signed: bool,
    pub elem_ty: ElemTy,
}

/// Solved bit-interval layout for one enum variant inside a `<= 64`-bit scalar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedVariantSpec {
    pub variant_idx: usize,
    pub tag_bits: u64,
    pub tag_mask: u64,
    pub tag_interval: BitInterval,
    pub tag_encoding: TagEncoding,
    pub field_count: u8,
    pub fields: [PackedFieldSpec; MAX_VARIANT_FIELDS],
}

impl Default for PackedVariantSpec {
    fn default() -> Self {
        Self {
            variant_idx: 0,
            tag_bits: 0,
            tag_mask: 0,
            tag_interval: BitInterval::EMPTY,
            tag_encoding: TagEncoding::SingleVariant,
            field_count: 0,
            fields: [PackedFieldSpec::default(); MAX_VARIANT_FIELDS],
        }
    }
}

impl PackedVariantSpec {
    /// Active slice of packed fields for this variant.
    #[must_use]
    pub fn active_fields(&self) -> &[PackedFieldSpec] {
        &self.fields[..usize::from(self.field_count)]
    }

    /// Union of all field masks for this variant.
    #[must_use]
    pub fn combined_field_mask(&self) -> u64 {
        let mut mask = 0u64;
        for f in self.active_fields() {
            mask |= f.interval.mask64();
        }
        mask
    }
}

/// Complete zero-allocation bit-interval packing plan for a `<= 64`-bit ADT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedAdtPlan {
    pub carrier_ty: ElemTy,
    pub total_bits: u8,
    pub tag_width: u8,
    pub uses_niche: bool,
    pub variant_count: u8,
    pub variants: [PackedVariantSpec; MAX_ADT_VARIANTS],
}

impl PackedAdtPlan {
    /// Active slice of packed variant plans.
    #[must_use]
    pub fn active_variants(&self) -> &[PackedVariantSpec] {
        &self.variants[..usize::from(self.variant_count)]
    }
}
