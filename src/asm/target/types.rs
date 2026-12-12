//! Microarchitectural target types for `zero-asm`.

use crate::ir::ArchProfile;

/// Silicon vendor family for an x86-64 microarchitecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CpuVendor {
    Amd,
    Intel,
}

/// Supported x86-64 microarchitectures covering AMD Zen 1..5 and Intel Xeon SKX..GNR.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TargetCpu {
    Zen1,
    #[default]
    Zen2,
    Zen3,
    Zen4,
    Zen5,
    XeonSkylake,
    XeonCascadeLake,
    XeonIceLake,
    XeonSapphireRapids,
    XeonEmeraldRapids,
    XeonGraniteRapids,
}

/// SGEMM cache-blocking and register-tile schedule for a `TargetCpu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SgemmTileSchedule {
    pub mr: u8,
    pub nr: u8,
    pub kc: i64,
    pub mc: i64,
    pub nc: i64,
}

/// Quantitative hardware specification for a single x86-64 microarchitecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CpuSpec {
    pub cpu: TargetCpu,
    pub name: &'static str,
    pub vendor: CpuVendor,
    pub l1d_bytes: usize,
    pub l2_bytes: usize,
    pub l3_slice_bytes: usize,
    pub vec_bits: u16,
    pub native_vec_bits: u16,
    pub num_vec_regs: u8,
    pub fma_pipes: u8,
    pub load_pipes: u8,
    pub alu_ports: u8,
    pub store_pipes: u8,
    pub shuffle_pipes: u8,
    pub evex_512: bool,
    pub double_pumped_512: bool,
    pub sgemm_mr: u8,
    pub sgemm_nr: u8,
    pub sgemm_kc: i64,
    pub sgemm_mc: i64,
    pub sgemm_nc: i64,
}

impl CpuSpec {
    #[must_use]
    pub const fn arch_profile(&self) -> ArchProfile {
        if self.evex_512 {
            ArchProfile::X86_64Avx512
        } else {
            ArchProfile::X86_64Avx2
        }
    }

    #[must_use]
    pub const fn sgemm_schedule(&self) -> SgemmTileSchedule {
        SgemmTileSchedule {
            mr: self.sgemm_mr,
            nr: self.sgemm_nr,
            kc: self.sgemm_kc,
            mc: self.sgemm_mc,
            nc: self.sgemm_nc,
        }
    }
}

impl TargetCpu {
    #[must_use]
    pub const fn spec(self) -> &'static CpuSpec {
        super::ops::profile::cpu_spec(self)
    }

    #[must_use]
    pub const fn arch_profile(self) -> ArchProfile {
        self.spec().arch_profile()
    }
}
