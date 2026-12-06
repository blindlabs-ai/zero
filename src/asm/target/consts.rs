//! Authoritative microarchitectural specification table for all 11 Zen and Xeon CPUs.

use super::types::{CpuSpec, CpuVendor, TargetCpu};
use TargetCpu::*;

pub const ALL_TARGET_CPUS: [TargetCpu; 11] = [
    Zen1,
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
];

const M: usize = 1024;
const V_MODES: [(u16, u16, u8, bool, bool); 4] = [
    (256, 128, 16, false, true),
    (256, 256, 16, false, false),
    (512, 256, 32, true, true),
    (512, 512, 32, true, false),
];
const CACHES: [(usize, usize, usize); 10] = [
    (32, 512, 8 * M),
    (32, 512, 16 * M),
    (32, 512, 32 * M),
    (32, M, 32 * M),
    (48, M, 32 * M),
    (32, M, 1408),
    (48, 1280, 1536),
    (48, 2 * M, 1920),
    (48, 2 * M, 5 * M),
    (48, 2 * M, 4 * M),
];
const TILES: [(u8, u8, i64, i64, i64); 11] = [
    (6, 16, 128, 72, 48),
    (4, 24, 512, 96, 48),
    (4, 24, 512, 96, 64),
    (8, 32, 256, 128, 64),
    (8, 32, 384, 160, 64),
    (8, 32, 256, 128, 64),
    (8, 32, 256, 128, 96),
    (8, 32, 384, 144, 64),
    (8, 32, 512, 192, 64),
    (8, 32, 512, 224, 64),
    (8, 32, 512, 256, 96),
];

const fn mk(cpu: TargetCpu, name: &'static str, ci: usize, vi: usize, p: u32) -> CpuSpec {
    let (c, v, t) = (CACHES[ci], V_MODES[vi], TILES[cpu as usize]);
    let vendor = if (cpu as usize) < 5 {
        CpuVendor::Amd
    } else {
        CpuVendor::Intel
    };
    CpuSpec {
        cpu,
        name,
        vendor,
        l1d_bytes: c.0 * 1024,
        l2_bytes: c.1 * 1024,
        l3_slice_bytes: c.2 * 1024,
        vec_bits: v.0,
        native_vec_bits: v.1,
        num_vec_regs: v.2,
        fma_pipes: ((p >> 16) & 0xF) as u8,
        load_pipes: ((p >> 12) & 0xF) as u8,
        alu_ports: ((p >> 8) & 0xF) as u8,
        store_pipes: ((p >> 4) & 0xF) as u8,
        shuffle_pipes: (p & 0xF) as u8,
        evex_512: v.3,
        double_pumped_512: v.4,
        sgemm_mr: t.0,
        sgemm_nr: t.1,
        sgemm_kc: t.2,
        sgemm_mc: t.3,
        sgemm_nc: t.4,
    }
}

pub const CPU_SPECS: [CpuSpec; 11] = [
    mk(Zen1, "zen1", 0, 0, 0x22411),
    mk(Zen2, "zen2", 1, 1, 0x22411),
    mk(Zen3, "zen3", 2, 1, 0x23422),
    mk(Zen4, "zen4", 3, 2, 0x23422),
    mk(Zen5, "zen5", 4, 3, 0x24622),
    mk(XeonSkylake, "xeon-skylake", 5, 3, 0x22412),
    mk(XeonCascadeLake, "xeon-cascadelake", 5, 3, 0x22412),
    mk(XeonIceLake, "xeon-icelake", 6, 3, 0x22422),
    mk(XeonSapphireRapids, "xeon-sapphirerapids", 7, 3, 0x23522),
    mk(XeonEmeraldRapids, "xeon-emeraldrapids", 8, 3, 0x23522),
    mk(XeonGraniteRapids, "xeon-graniterapids", 9, 3, 0x23622),
];
