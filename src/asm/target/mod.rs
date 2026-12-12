//! Target microarchitecture matrix for AMD Zen (`Zen1..Zen5`) and Intel Xeon
//! (`XeonSkylake..XeonGraniteRapids`) code generation and cost modeling.

pub mod consts;
pub mod ops;
pub mod types;

pub use consts::{ALL_TARGET_CPUS, CPU_SPECS};
pub use ops::profile::{
    all_target_cpus, cpu_arch_profile, cpu_spec, parse_target_cpu, sgemm_tile_schedule,
};
pub use types::{CpuSpec, CpuVendor, SgemmTileSchedule, TargetCpu};
