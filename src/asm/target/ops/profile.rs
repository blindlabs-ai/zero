//! Target CPU profile lookup, parsing, and tile-schedule helpers.

use crate::ir::ArchProfile;

use super::super::consts::{ALL_TARGET_CPUS, CPU_SPECS};
use super::super::types::{CpuSpec, SgemmTileSchedule, TargetCpu};

#[must_use]
pub const fn all_target_cpus() -> &'static [TargetCpu; 11] {
    &ALL_TARGET_CPUS
}

#[must_use]
pub const fn cpu_spec(cpu: TargetCpu) -> &'static CpuSpec {
    &CPU_SPECS[cpu as usize]
}

#[must_use]
pub const fn cpu_arch_profile(cpu: TargetCpu) -> ArchProfile {
    cpu_spec(cpu).arch_profile()
}

#[must_use]
pub const fn sgemm_tile_schedule(cpu: TargetCpu) -> SgemmTileSchedule {
    cpu_spec(cpu).sgemm_schedule()
}

#[must_use]
pub fn parse_target_cpu(name: &str) -> Option<TargetCpu> {
    use TargetCpu::*;
    match name.trim().to_ascii_lowercase().as_str() {
        "zen1" | "znver1" => Some(Zen1),
        "zen2" | "znver2" => Some(Zen2),
        "zen3" | "znver3" => Some(Zen3),
        "zen4" | "znver4" => Some(Zen4),
        "zen5" | "znver5" => Some(Zen5),
        "xeon-skylake" | "skylake-avx512" | "skx" => Some(XeonSkylake),
        "xeon-cascadelake" | "cascadelake" | "clx" => Some(XeonCascadeLake),
        "xeon-icelake" | "icelake-server" | "icx" => Some(XeonIceLake),
        "xeon-sapphirerapids" | "sapphirerapids" | "spr" => Some(XeonSapphireRapids),
        "xeon-emeraldrapids" | "emeraldrapids" | "emr" => Some(XeonEmeraldRapids),
        "xeon-graniterapids" | "graniterapids" | "gnr" => Some(XeonGraniteRapids),
        _ => None,
    }
}
