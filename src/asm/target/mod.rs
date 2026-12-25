//! Target microarchitecture matrix for AMD Zen (`Zen1..Zen5`), Intel Xeon
//! (`XeonSkylake..XeonGraniteRapids`), and Apple Silicon (`AppleM2Max` NEON + Metal 4 `i16`).

pub mod apple_m2_max;
pub mod apple_m2_max_distill;
pub mod consts;
pub mod ops;
pub mod types;

pub use apple_m2_max::{
    APPLE_M2_MAX_METAL4_I4, APPLE_M2_MAX_METAL4_T158, APPLE_M2_MAX_NEON, AppleM2MaxMetal4Spec,
    AppleM2MaxNeonSpec, emit_metal4_i16_kernel_suite, metal4_spec_admissible, neon_spec_admissible,
};
pub use apple_m2_max_distill::{
    APPLE_M2_MAX_DISTILL, AppleM2MaxDistillSpec, distill_spec_admissible,
    emit_metal4_plasma_distill_suite,
};
pub use consts::{ALL_TARGET_CPUS, CPU_SPECS};
pub use ops::profile::{
    all_target_cpus, cpu_arch_profile, cpu_spec, parse_target_cpu, sgemm_tile_schedule,
};
pub use types::{CpuSpec, CpuVendor, SgemmTileSchedule, TargetCpu};
