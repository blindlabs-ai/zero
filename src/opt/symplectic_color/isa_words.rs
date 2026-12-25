#![forbid(unsafe_code)]

//! Six-ISA target table and 24-word micro-operation vocabulary with
//! deterministic 8-word basis projection.

use std::cmp::Reverse;

use crate::ir::lattice::ArchProfile;

/// Supported backend ISA targets for color-typed RVSDG synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IsaId {
    X86_64Avx2,
    X86_64Avx512,
    Arm64Neon,
    AppleAgxG14x,
    Wasm32Simd128,
    SbpfV2,
}

impl IsaId {
    /// Canonical ordered list of all six supported target ISAs.
    pub const ALL: [IsaId; 6] = [
        Self::X86_64Avx2,
        Self::X86_64Avx512,
        Self::Arm64Neon,
        Self::AppleAgxG14x,
        Self::Wasm32Simd128,
        Self::SbpfV2,
    ];

    /// Parses a CLI or manifest ISA identifier string.
    #[must_use]
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s {
            "x86_64-avx2" | "avx2" | "x86_64_avx2" => Some(Self::X86_64Avx2),
            "x86_64-avx512" | "avx512" | "x86_64_avx512" => Some(Self::X86_64Avx512),
            "arm64-neon" | "neon" | "aarch64-neon" | "arm64_neon" => Some(Self::Arm64Neon),
            "apple-agx-g14x" | "agx" | "agx-g14x" | "apple_agx_g14x" => Some(Self::AppleAgxG14x),
            "wasm32-simd128" | "wasm-simd128" | "simd128" | "wasm32_simd128" => {
                Some(Self::Wasm32Simd128)
            }
            "sbpf-v2" | "sbpfv2" | "sbpf" | "sbpf_v2" => Some(Self::SbpfV2),
            _ => None,
        }
    }

    /// Canonical lowercase string identifier for this target ISA.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64Avx2 => "x86_64-avx2",
            Self::X86_64Avx512 => "x86_64-avx512",
            Self::Arm64Neon => "arm64-neon",
            Self::AppleAgxG14x => "apple-agx-g14x",
            Self::Wasm32Simd128 => "wasm32-simd128",
            Self::SbpfV2 => "sbpf-v2",
        }
    }

    /// Native 32-bit lane width per vector or SIMD-group register.
    #[must_use]
    pub const fn simd_lanes_u32(self) -> u32 {
        match self {
            Self::X86_64Avx2 => 8,
            Self::X86_64Avx512 => 16,
            Self::Arm64Neon => 4,
            Self::AppleAgxG14x => 32,
            Self::Wasm32Simd128 => 4,
            Self::SbpfV2 => 1,
        }
    }

    /// Maps CPU/WASM targets to their canonical `ArchProfile` budget.
    #[must_use]
    pub const fn arch_profile(self) -> Option<ArchProfile> {
        match self {
            Self::X86_64Avx2 => Some(ArchProfile::X86_64Avx2),
            Self::X86_64Avx512 => Some(ArchProfile::X86_64Avx512),
            Self::Arm64Neon => Some(ArchProfile::Aarch64Neon),
            Self::Wasm32Simd128 => Some(ArchProfile::Wasm32Simd128),
            Self::AppleAgxG14x | Self::SbpfV2 => None,
        }
    }

    /// Physical GPR budget grounded in `ArchProfile::budget()` (G14X cap: 30,
    /// sBPF v2 cap: 9).
    #[must_use]
    pub const fn max_gprs(self) -> u32 {
        match self.arch_profile() {
            Some(p) => p.budget().max_gprs as u32,
            None => match self {
                Self::AppleAgxG14x => 30,
                Self::SbpfV2 => 9,
                _ => 14,
            },
        }
    }

    /// Allocatable live register budget before spill pressure engages.
    #[must_use]
    pub const fn max_live_regs(self) -> u32 {
        match self {
            Self::X86_64Avx2 => 14,
            Self::X86_64Avx512 => 30,
            Self::Arm64Neon => 28,
            Self::AppleAgxG14x => 30,
            Self::Wasm32Simd128 => 32,
            Self::SbpfV2 => 9,
        }
    }

    /// Effective parallel issue ports available per cycle.
    #[must_use]
    pub const fn issue_ports(self) -> u32 {
        match self {
            Self::X86_64Avx2 => 4,
            Self::X86_64Avx512 => 4,
            Self::Arm64Neon => 4,
            Self::AppleAgxG14x => 4,
            Self::Wasm32Simd128 => 2,
            Self::SbpfV2 => 1,
        }
    }

    /// Returns `true` if the target supports hardware fused multiply-add.
    #[must_use]
    pub const fn has_native_fma(self) -> bool {
        matches!(
            self,
            Self::X86_64Avx2 | Self::X86_64Avx512 | Self::Arm64Neon | Self::AppleAgxG14x
        )
    }

    /// Returns `true` if the target exposes explicit threadgroup SRAM.
    #[must_use]
    pub const fn has_tg_sram(self) -> bool {
        matches!(self, Self::AppleAgxG14x)
    }

    /// Canonical 8-word SIMD/GPU/scalar core basis for filling basis slots.
    /// Every word in each array is guaranteed unique and `supported_on(self)`.
    #[must_use]
    pub const fn canonical_core_basis(self) -> [IsaWord; 8] {
        match self {
            Self::X86_64Avx2 => [
                IsaWord::VecLoad,
                IsaWord::VecStore,
                IsaWord::VecAdd,
                IsaWord::VecMul,
                IsaWord::VecFma,
                IsaWord::VecEqScan,
                IsaWord::VecShuffle,
                IsaWord::TreeReduce,
            ],
            Self::X86_64Avx512 => [
                IsaWord::BranchlessSelect,
                IsaWord::VecLoad,
                IsaWord::VecStore,
                IsaWord::VecAdd,
                IsaWord::VecFma,
                IsaWord::VecBitwise,
                IsaWord::VecEqScan,
                IsaWord::VecShuffle,
            ],
            Self::Arm64Neon => [
                IsaWord::BranchlessSelect,
                IsaWord::VecLoad,
                IsaWord::VecStore,
                IsaWord::VecAdd,
                IsaWord::VecMul,
                IsaWord::VecFma,
                IsaWord::VecShift,
                IsaWord::VecShuffle,
            ],
            Self::AppleAgxG14x => [
                IsaWord::VecFma,
                IsaWord::TgLoad,
                IsaWord::TgStore,
                IsaWord::TgBarrier,
                IsaWord::SimdReduce,
                IsaWord::SimdShuffle,
                IsaWord::AtomicRmw,
                IsaWord::FTranscend,
            ],
            Self::Wasm32Simd128 => [
                IsaWord::BranchlessSelect,
                IsaWord::VecLoad,
                IsaWord::VecStore,
                IsaWord::VecAdd,
                IsaWord::VecMul,
                IsaWord::VecBitwise,
                IsaWord::VecShift,
                IsaWord::VecShuffle,
            ],
            Self::SbpfV2 => [
                IsaWord::ScalarAlu,
                IsaWord::ScalarMul,
                IsaWord::ScalarDivMod,
                IsaWord::ScalarCmp,
                IsaWord::BranchlessSelect,
                IsaWord::BarrettShoup,
                IsaWord::AtomicRmw,
                IsaWord::CtrlBranch,
            ],
        }
    }
}

/// Complete 24-word ISA micro-operation vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IsaWord {
    ScalarAlu = 0,
    ScalarMul = 1,
    ScalarDivMod = 2,
    ScalarCmp = 3,
    BranchlessSelect = 4,
    BarrettShoup = 5,
    VecLoad = 6,
    VecStore = 7,
    VecAdd = 8,
    VecMul = 9,
    VecFma = 10,
    VecBitwise = 11,
    VecShift = 12,
    VecShuffle = 13,
    VecEqScan = 14,
    TreeReduce = 15,
    TgLoad = 16,
    TgStore = 17,
    TgBarrier = 18,
    SimdReduce = 19,
    SimdShuffle = 20,
    AtomicRmw = 21,
    FTranscend = 22,
    CtrlBranch = 23,
}

impl IsaWord {
    /// Ordered table of all 24 vocabulary micro-words.
    pub const ALL: [IsaWord; 24] = [
        Self::ScalarAlu,
        Self::ScalarMul,
        Self::ScalarDivMod,
        Self::ScalarCmp,
        Self::BranchlessSelect,
        Self::BarrettShoup,
        Self::VecLoad,
        Self::VecStore,
        Self::VecAdd,
        Self::VecMul,
        Self::VecFma,
        Self::VecBitwise,
        Self::VecShift,
        Self::VecShuffle,
        Self::VecEqScan,
        Self::TreeReduce,
        Self::TgLoad,
        Self::TgStore,
        Self::TgBarrier,
        Self::SimdReduce,
        Self::SimdShuffle,
        Self::AtomicRmw,
        Self::FTranscend,
        Self::CtrlBranch,
    ];

    /// Zero-based table index in `0..24`.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Canonical lowercase name of this micro-word.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ScalarAlu => "scalar_alu",
            Self::ScalarMul => "scalar_mul",
            Self::ScalarDivMod => "scalar_div_mod",
            Self::ScalarCmp => "scalar_cmp",
            Self::BranchlessSelect => "branchless_select",
            Self::BarrettShoup => "barrett_shoup",
            Self::VecLoad => "vec_load",
            Self::VecStore => "vec_store",
            Self::VecAdd => "vec_add",
            Self::VecMul => "vec_mul",
            Self::VecFma => "vec_fma",
            Self::VecBitwise => "vec_bitwise",
            Self::VecShift => "vec_shift",
            Self::VecShuffle => "vec_shuffle",
            Self::VecEqScan => "vec_eq_scan",
            Self::TreeReduce => "tree_reduce",
            Self::TgLoad => "tg_load",
            Self::TgStore => "tg_store",
            Self::TgBarrier => "tg_barrier",
            Self::SimdReduce => "simd_reduce",
            Self::SimdShuffle => "simd_shuffle",
            Self::AtomicRmw => "atomic_rmw",
            Self::FTranscend => "f_transcend",
            Self::CtrlBranch => "ctrl_branch",
        }
    }

    /// Returns `true` if this word mutates memory, synchronizes, or branches.
    #[must_use]
    pub const fn is_effectful(self) -> bool {
        matches!(
            self,
            Self::VecStore
                | Self::TgStore
                | Self::TgBarrier
                | Self::AtomicRmw
                | Self::CtrlBranch
        )
    }

    /// Returns `true` if this word accesses device or threadgroup memory.
    #[must_use]
    pub const fn is_memory(self) -> bool {
        matches!(
            self,
            Self::VecLoad | Self::VecStore | Self::TgLoad | Self::TgStore | Self::AtomicRmw
        )
    }

    /// Returns `true` if this word operates across SIMD lanes or GPU groups.
    #[must_use]
    pub const fn is_simd_or_gpu(self) -> bool {
        matches!(
            self,
            Self::VecLoad
                | Self::VecStore
                | Self::VecAdd
                | Self::VecMul
                | Self::VecFma
                | Self::VecBitwise
                | Self::VecShift
                | Self::VecShuffle
                | Self::VecEqScan
                | Self::TreeReduce
                | Self::TgLoad
                | Self::TgStore
                | Self::TgBarrier
                | Self::SimdReduce
                | Self::SimdShuffle
        )
    }

    /// Returns `true` if `isa` supports this micro-word natively.
    #[must_use]
    pub const fn supported_on(self, isa: IsaId) -> bool {
        match self {
            Self::ScalarAlu
            | Self::ScalarMul
            | Self::ScalarDivMod
            | Self::ScalarCmp
            | Self::BranchlessSelect
            | Self::BarrettShoup
            | Self::AtomicRmw
            | Self::CtrlBranch => true,
            Self::VecLoad
            | Self::VecStore
            | Self::VecAdd
            | Self::VecMul
            | Self::VecBitwise
            | Self::VecShift
            | Self::VecShuffle
            | Self::VecEqScan
            | Self::TreeReduce => !matches!(isa, IsaId::SbpfV2),
            Self::VecFma => isa.has_native_fma(),
            Self::TgLoad
            | Self::TgStore
            | Self::TgBarrier
            | Self::SimdReduce
            | Self::SimdShuffle => isa.has_tg_sram(),
            Self::FTranscend => matches!(
                isa,
                IsaId::X86_64Avx2
                    | IsaId::X86_64Avx512
                    | IsaId::Arm64Neon
                    | IsaId::AppleAgxG14x
            ),
        }
    }

    /// Execution port class: `0=ALU`, `1=FMA/MUL`, `2=MEM`, `3=SHUF/CTRL`.
    #[must_use]
    pub const fn port_class(self) -> u8 {
        match self {
            Self::ScalarAlu
            | Self::ScalarCmp
            | Self::BranchlessSelect
            | Self::VecAdd
            | Self::VecBitwise
            | Self::VecShift
            | Self::VecEqScan => 0,
            Self::ScalarMul
            | Self::ScalarDivMod
            | Self::BarrettShoup
            | Self::VecMul
            | Self::VecFma
            | Self::TreeReduce
            | Self::SimdReduce
            | Self::FTranscend => 1,
            Self::VecLoad | Self::VecStore | Self::TgLoad | Self::TgStore | Self::AtomicRmw => 2,
            Self::VecShuffle | Self::TgBarrier | Self::SimdShuffle | Self::CtrlBranch => 3,
        }
    }

    /// Approximate net live-register delta when emitting one instance.
    #[must_use]
    pub const fn reg_delta(self) -> i8 {
        match self {
            Self::VecLoad | Self::TgLoad => 1,
            Self::VecStore | Self::TgStore | Self::VecFma | Self::BranchlessSelect => -2,
            Self::BarrettShoup
            | Self::TreeReduce
            | Self::TgBarrier
            | Self::SimdReduce
            | Self::SimdShuffle
            | Self::FTranscend => 0,
            Self::ScalarAlu
            | Self::ScalarMul
            | Self::ScalarDivMod
            | Self::ScalarCmp
            | Self::VecAdd
            | Self::VecMul
            | Self::VecBitwise
            | Self::VecShift
            | Self::VecShuffle
            | Self::VecEqScan
            | Self::AtomicRmw
            | Self::CtrlBranch => -1,
        }
    }

    /// Estimated cycle latency on `isa` (strictly positive; emulated penalty
    /// applies when `!self.supported_on(isa)`).
    #[must_use]
    pub const fn latency_cycles(self, isa: IsaId) -> u64 {
        let base = match self {
            Self::ScalarAlu | Self::ScalarCmp | Self::BranchlessSelect => 1,
            Self::ScalarMul => 3,
            Self::ScalarDivMod => 26,
            Self::BarrettShoup => 6,
            Self::VecLoad => match isa {
                IsaId::AppleAgxG14x => 28,
                IsaId::SbpfV2 => 2,
                _ => 5,
            },
            Self::VecStore => match isa {
                IsaId::AppleAgxG14x => 16,
                IsaId::SbpfV2 => 2,
                _ => 4,
            },
            Self::VecAdd | Self::VecBitwise | Self::VecShift => 1,
            Self::VecMul => 4,
            Self::VecFma => match isa {
                IsaId::Wasm32Simd128 => 8,
                IsaId::SbpfV2 => 16,
                _ => 4,
            },
            Self::VecShuffle | Self::VecEqScan => match isa {
                IsaId::X86_64Avx512 => 3,
                IsaId::AppleAgxG14x => 2,
                _ => 2,
            },
            Self::TreeReduce => match isa {
                IsaId::X86_64Avx512 => 10,
                IsaId::X86_64Avx2 => 8,
                IsaId::AppleAgxG14x => 6,
                _ => 7,
            },
            Self::TgLoad => 4,
            Self::TgStore => 4,
            Self::TgBarrier => 12,
            Self::SimdReduce => 6,
            Self::SimdShuffle => 2,
            Self::AtomicRmw => match isa {
                IsaId::AppleAgxG14x => 36,
                IsaId::SbpfV2 => 24,
                _ => 20,
            },
            Self::FTranscend => match isa {
                IsaId::AppleAgxG14x => 8,
                IsaId::X86_64Avx2 | IsaId::X86_64Avx512 | IsaId::Arm64Neon => 14,
                IsaId::Wasm32Simd128 => 32,
                IsaId::SbpfV2 => 48,
            },
            Self::CtrlBranch => match isa {
                IsaId::AppleAgxG14x => 10,
                IsaId::SbpfV2 => 2,
                _ => 4,
            },
        };
        if self.supported_on(isa) {
            base
        } else {
            base.saturating_add(16)
        }
    }

    /// Estimated encoded instruction footprint in bytes on `isa`.
    #[must_use]
    pub const fn code_bytes(self, isa: IsaId) -> u64 {
        let base = match isa {
            IsaId::X86_64Avx2 => match self {
                Self::ScalarAlu | Self::ScalarCmp => 3,
                Self::ScalarMul | Self::ScalarDivMod | Self::BranchlessSelect => 4,
                Self::BarrettShoup => 12,
                Self::TreeReduce => 20,
                Self::FTranscend => 16,
                Self::AtomicRmw => 6,
                Self::CtrlBranch => 5,
                _ => 5,
            },
            IsaId::X86_64Avx512 => match self {
                Self::ScalarAlu | Self::ScalarCmp => 3,
                Self::ScalarMul | Self::ScalarDivMod | Self::BranchlessSelect => 4,
                Self::BarrettShoup => 12,
                Self::TreeReduce => 24,
                Self::FTranscend => 18,
                Self::AtomicRmw => 6,
                Self::CtrlBranch => 5,
                _ => 6,
            },
            IsaId::Arm64Neon => match self {
                Self::BarrettShoup => 12,
                Self::TreeReduce => 16,
                Self::FTranscend => 12,
                Self::AtomicRmw => 8,
                _ => 4,
            },
            IsaId::AppleAgxG14x => match self {
                Self::BarrettShoup => 24,
                Self::TreeReduce => 24,
                Self::TgBarrier => 4,
                Self::FTranscend => 8,
                Self::AtomicRmw => 12,
                Self::ScalarAlu | Self::ScalarCmp | Self::VecAdd => 6,
                _ => 8,
            },
            IsaId::Wasm32Simd128 => match self {
                Self::ScalarAlu | Self::ScalarCmp | Self::CtrlBranch => 2,
                Self::BarrettShoup => 10,
                Self::TreeReduce => 20,
                Self::FTranscend => 24,
                Self::VecLoad | Self::VecStore | Self::VecShuffle => 6,
                _ => 4,
            },
            IsaId::SbpfV2 => match self {
                Self::BarrettShoup => 24,
                Self::TreeReduce => 40,
                Self::FTranscend => 48,
                Self::AtomicRmw => 8,
                _ => 8,
            },
        };
        if self.supported_on(isa) {
            base
        } else {
            base.saturating_add(16)
        }
    }
}

/// Deterministic 8-word basis projected from an ISA's supported vocabulary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsaWordBasis {
    pub isa: IsaId,
    pub words: [IsaWord; 8],
    pub vocab_len: usize,
    pub coverage_permille: u64,
}

fn core_basis_rank(isa: IsaId, word: IsaWord) -> usize {
    let core = isa.canonical_core_basis();
    let mut i = 0usize;
    while i < core.len() {
        if core[i] == word {
            return i;
        }
        i += 1;
    }
    core.len()
}

/// Selects the deterministic 8-word basis for `(isa, word_hist)`:
/// highest-frequency supported words first, filling remaining slots from
/// `isa.canonical_core_basis()` with zero duplicates, sorted canonically by
/// `(Reverse(freq), core_rank, index)`.
#[must_use]
pub fn select_8word_basis(isa: IsaId, word_hist: &[u32; 24]) -> IsaWordBasis {
    let mut total_hist: u64 = 0;
    let mut candidates: Vec<(Reverse<u32>, usize, usize, IsaWord)> = Vec::with_capacity(24);
    let mut vocab_len: usize = 0;

    for word in IsaWord::ALL {
        let count = word_hist[word.index()];
        total_hist = total_hist.saturating_add(u64::from(count));
        if word.supported_on(isa) {
            vocab_len += 1;
            let rank = core_basis_rank(isa, word);
            candidates.push((Reverse(count), rank, word.index(), word));
        }
    }

    candidates.sort_by_key(|entry| (entry.0, entry.1, entry.2));

    let mut words = isa.canonical_core_basis();
    let mut covered: u64 = 0;
    let mut filled = 0usize;
    for entry in &candidates {
        if filled >= 8 {
            break;
        }
        let w = entry.3;
        let dup = words[..filled].iter().any(|&prev| prev == w);
        if !dup {
            words[filled] = w;
            covered = covered.saturating_add(u64::from(word_hist[w.index()]));
            filled += 1;
        }
    }

    let coverage_permille = if total_hist == 0 {
        0
    } else {
        covered.saturating_mul(1000) / total_hist
    };

    IsaWordBasis {
        isa,
        words,
        vocab_len,
        coverage_permille,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn isa_metadata_and_roundtrip_names() {
        let expected_lanes = [8u32, 16, 4, 32, 4, 1];
        let expected_regs = [14u32, 30, 28, 30, 32, 9];
        let expected_ports = [4u32, 4, 4, 4, 2, 1];
        for (i, isa) in IsaId::ALL.iter().copied().enumerate() {
            assert_eq!(isa.simd_lanes_u32(), expected_lanes[i]);
            assert_eq!(isa.max_live_regs(), expected_regs[i]);
            assert_eq!(isa.issue_ports(), expected_ports[i]);
            assert_eq!(IsaId::from_str_name(isa.as_str()), Some(isa));
            assert_eq!(isa.has_tg_sram(), isa == IsaId::AppleAgxG14x);
        }
        assert_eq!(IsaId::from_str_name("unknown-isa"), None);
        assert_eq!(IsaId::X86_64Avx2.max_gprs(), ArchProfile::X86_64Avx2.budget().max_gprs as u32);
        assert_eq!(IsaId::X86_64Avx512.max_gprs(), ArchProfile::X86_64Avx512.budget().max_gprs as u32);
        assert_eq!(IsaId::Arm64Neon.max_gprs(), ArchProfile::Aarch64Neon.budget().max_gprs as u32);
        assert_eq!(IsaId::Wasm32Simd128.max_gprs(), ArchProfile::Wasm32Simd128.budget().max_gprs as u32);
        assert_eq!(IsaId::AppleAgxG14x.max_gprs(), 30);
        assert_eq!(IsaId::SbpfV2.max_gprs(), 9);
    }

    #[test]
    fn all_24_words_have_unique_indices_and_valid_ports() {
        assert_eq!(IsaWord::ALL.len(), 24);
        let mut names = BTreeSet::new();
        for (i, word) in IsaWord::ALL.iter().copied().enumerate() {
            assert_eq!(word.index(), i);
            assert!(word.port_class() <= 3);
            assert!(names.insert(word.as_str()));
            for isa in IsaId::ALL {
                assert!(word.latency_cycles(isa) >= 1);
                assert!(word.code_bytes(isa) >= 1);
            }
        }
    }

    #[test]
    fn every_isa_produces_distinct_unique_supported_8word_basis() {
        let empty = [0u32; 24];
        let mut seen_bases: BTreeSet<[IsaWord; 8]> = BTreeSet::new();
        for isa in IsaId::ALL {
            let basis = select_8word_basis(isa, &empty);
            assert_eq!(basis.isa, isa);
            assert_eq!(basis.coverage_permille, 0);
            assert!(basis.vocab_len >= 8 && basis.vocab_len <= 24);
            let unique: BTreeSet<IsaWord> = basis.words.iter().copied().collect();
            assert_eq!(unique.len(), 8, "duplicate word in basis for {}", isa.as_str());
            for w in basis.words {
                assert!(
                    w.supported_on(isa),
                    "unsupported word {} selected for {}",
                    w.as_str(),
                    isa.as_str()
                );
            }
            assert!(
                seen_bases.insert(basis.words),
                "non-distinct 8-word basis for {}",
                isa.as_str()
            );
        }
    }

    #[test]
    fn counterfactual_histogram_shifts_basis_and_coverage() {
        let mut hist_a = [0u32; 24];
        let mut hist_b = [0u32; 24];
        hist_a[IsaWord::ScalarDivMod.index()] = 100;
        hist_b[IsaWord::BarrettShoup.index()] = 100;
        hist_b[IsaWord::TgBarrier.index()] = 50;

        let ba_avx = select_8word_basis(IsaId::X86_64Avx2, &hist_a);
        let bb_avx = select_8word_basis(IsaId::X86_64Avx2, &hist_b);
        assert_ne!(ba_avx.words, bb_avx.words);
        assert_eq!(ba_avx.words[0], IsaWord::ScalarDivMod);
        assert_eq!(bb_avx.words[0], IsaWord::BarrettShoup);
        assert_eq!(ba_avx.coverage_permille, 1000);
        // TgBarrier is unsupported on AVX2, so coverage drops strictly below 1000.
        assert!(bb_avx.coverage_permille < 1000);

        let bb_agx = select_8word_basis(IsaId::AppleAgxG14x, &hist_b);
        assert_eq!(bb_agx.coverage_permille, 1000);
        assert_ne!(bb_avx.words, bb_agx.words);
        assert_eq!(bb_agx.words[0], IsaWord::BarrettShoup);
        assert_eq!(bb_agx.words[1], IsaWord::TgBarrier);
    }

    #[test]
    fn unsupported_word_penalizes_latency_and_code_bytes() {
        let tg = IsaWord::TgBarrier;
        assert!(tg.supported_on(IsaId::AppleAgxG14x));
        assert!(!tg.supported_on(IsaId::X86_64Avx2));
        assert!(tg.latency_cycles(IsaId::X86_64Avx2) > tg.latency_cycles(IsaId::AppleAgxG14x));
        assert!(tg.code_bytes(IsaId::X86_64Avx2) > tg.code_bytes(IsaId::AppleAgxG14x));
    }
}
