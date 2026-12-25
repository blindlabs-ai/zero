// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Metal GPU Device Emulator (`AgxDevice`) + Seatbelt-bounded G14X AGX worker contract
//! (zero Xcode / zero `xcrun metal`): 3D grids, multi-SIMDgroup threadgroups, SRAM/barriers,
//! SIMD collectives, atomics, `0xcbfebabe` + constant-time `SHA-256` pin, and SBPL confinement.

use std::collections::BTreeMap;

use super::binarch::{FAT_MAGIC_BE, locate_agx_code};
use super::device_mem::{AgxBuffer, atomic_rmw_u32, read_mem_fmt, write_mem_fmt};
use super::eval::{AGX_NUM_REGS, AGX_SIMD_LANES};
use super::isa::{
    AGX_SR_GID_X, AGX_SR_GID_Y, AGX_SR_GID_Z, AGX_SR_GRID_SIZE_X, AGX_SR_GRID_SIZE_Y,
    AGX_SR_GRID_SIZE_Z, AGX_SR_LANE_ID, AGX_SR_LID_X, AGX_SR_LID_Y, AGX_SR_LID_Z, AGX_SR_SIMD_ID,
    AGX_SR_TG_ID_X, AGX_SR_TG_ID_Y, AGX_SR_TG_ID_Z, AGX_SR_TG_SIZE_X, AGX_SR_TG_SIZE_Y,
    AGX_SR_TG_SIZE_Z, AGX_SR_THREAD_IN_TG, AgxInsn, BITCNT_BITNOT, BITCNT_LZCNT, BITCNT_POPCNT,
    BITCNT_TZCNT, FCMP_OEQ, FCMP_OGE, FCMP_OGT, FCMP_OLE, FCMP_OLT, FCMP_ONE, ICMP_EQ, ICMP_GES,
    ICMP_GEU, ICMP_GTS, ICMP_GTU, ICMP_LES, ICMP_LEU, ICMP_LTS, ICMP_LTU, ICMP_NE, IDIV_MODE_SDIV,
    IDIV_MODE_SREM, IDIV_MODE_UDIV, IDIV_MODE_UREM, SHIFT_MODE_IMM_LEFT, SHIFT_MODE_REG_ASHR,
    SHIFT_MODE_REG_LEFT, SHIFT_MODE_REG_LSHR, SIMD_OP_BALLOT, SIMD_OP_BROADCAST, SIMD_OP_MAX_F32,
    SIMD_OP_MIN_F32, SIMD_OP_PREFIX_SUM_U32, SIMD_OP_SHUFFLE_DYN, SIMD_OP_SHUFFLE_XOR,
    SIMD_OP_SUM_F32, SIMD_OP_SUM_U32, UNIFORM_MODE_CONST_I32, UNIFORM_MODE_INVERT_MASK,
    UNIFORM_MODE_LOAD_SLOT, UNIFORM_MODE_MASK_AND_NZ, UNIFORM_MODE_POP_MASK,
    UNIFORM_MODE_PRED_EQ_ZERO, UNIFORM_MODE_PUSH_MASK_COPY, UNIFORM_MODE_PUSH_MASK_NZ,
    UNIFORM_MODE_RESET_MASK, decode_agx_insn, eval_agx_fcvt_mode, ldexp_f32_exact,
};

pub const AGX_MAX_TG_THREADS: usize = 1024;

/// 3D Metal compute dispatch geometry and threadgroup SRAM configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgxDispatchConfig {
    pub grid_tgs: [u32; 3],
    pub tg_threads: [u32; 3],
    pub grid_threads: [u32; 3],
    pub tg_sram_bytes: usize,
    pub fuel_per_simdgroup: usize,
}

impl AgxDispatchConfig {
    pub fn threadgroups(grid_tgs: [u32; 3], tg_threads: [u32; 3], tg_sram_bytes: usize) -> Self {
        let grid_threads = [
            grid_tgs[0].saturating_mul(tg_threads[0]),
            grid_tgs[1].saturating_mul(tg_threads[1]),
            grid_tgs[2].saturating_mul(tg_threads[2]),
        ];
        Self { grid_tgs, tg_threads, grid_threads, tg_sram_bytes, fuel_per_simdgroup: 50_000 }
    }

    pub fn threads(grid_threads: [u32; 3], tg_threads: [u32; 3], tg_sram_bytes: usize) -> Self {
        let grid_tgs = [
            grid_threads[0].div_ceil(tg_threads[0].max(1)),
            grid_threads[1].div_ceil(tg_threads[1].max(1)),
            grid_threads[2].div_ceil(tg_threads[2].max(1)),
        ];
        Self { grid_tgs, tg_threads, grid_threads, tg_sram_bytes, fuel_per_simdgroup: 50_000 }
    }
}

/// Execution telemetry returned by `AgxDevice::dispatch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgxDispatchStats {
    pub threadgroups_executed: u64,
    pub simdgroups_executed: u64,
    pub total_instructions: u64,
    pub barrier_rendezvous: u64,
}

struct SimdgroupState {
    r: [[u32; AGX_NUM_REGS]; AGX_SIMD_LANES],
    exec_mask: u32,
    exec_stack: Vec<u32>,
    simd_id: u32,
    lid_x: [u32; AGX_SIMD_LANES],
    lid_y: [u32; AGX_SIMD_LANES],
    lid_z: [u32; AGX_SIMD_LANES],
    gid_x: [u32; AGX_SIMD_LANES],
    gid_y: [u32; AGX_SIMD_LANES],
    gid_z: [u32; AGX_SIMD_LANES],
    flat_tid: [u32; AGX_SIMD_LANES],
    pc: usize,
    steps: usize,
    at_barrier: bool,
    halted: bool,
}

/// Emulated Apple Silicon Metal GPU device (`MTLDevice` + `MTLCommandQueue` equivalent).
#[derive(Clone, Debug)]
pub struct AgxDevice {
    pub buffers: BTreeMap<u8, AgxBuffer>,
    pub uniforms: [u32; 128],
}

impl Default for AgxDevice {
    fn default() -> Self {
        Self { buffers: BTreeMap::new(), uniforms: [0u32; 128] }
    }
}

impl AgxDevice {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bind_buffer(&mut self, slot: u8, buf: AgxBuffer) {
        self.buffers.insert(slot, buf);
    }

    pub fn set_uniforms(&mut self, values: &[u32]) -> Result<(), String> {
        if values.len() > 128 {
            return Err("AgxDevice supports at most 128 uniform u32 slots".into());
        }
        for (i, &v) in values.iter().enumerate() {
            self.uniforms[i] = v;
        }
        Ok(())
    }

    pub fn buffer(&self, slot: u8) -> Option<&AgxBuffer> {
        self.buffers.get(&slot)
    }

    /// Verify `0xcbfebabe` anti-downgrade magic + constant-time `SHA-256` pin before dispatch.
    pub fn dispatch_binarch_pinned(
        &mut self, binarch: &[u8], expected_sha256: &[u8; 32], cfg: AgxDispatchConfig,
    ) -> Result<AgxDispatchStats, String> {
        if binarch.get(0..4) != Some(&FAT_MAGIC_BE.to_be_bytes()[..]) {
            return Err("AgxDevice binarch magic rejected (expected 0xcbfebabe)".into());
        }
        if !ct_eq_bytes(&crate::ir::util::sha256_bytes(binarch), expected_sha256) {
            return Err("AgxDevice binarch SHA-256 pin mismatch".into());
        }
        self.dispatch_binarch(binarch, cfg)
    }

    /// Load an `MTLBinaryArchive`, extract `_agc.main` fail-closed, and dispatch on `AgxDevice`.
    pub fn dispatch_binarch(&mut self, binarch: &[u8], cfg: AgxDispatchConfig) -> Result<AgxDispatchStats, String> {
        let span = locate_agx_code(binarch)?;
        let start = span.file_off.checked_add(span.main_rel).ok_or("binarch offset overflow")?;
        let end = span.file_off.checked_add(span.size).ok_or("binarch size overflow")?;
        let code = binarch.get(start..end).ok_or("binarch _agc.main span out of bounds")?;
        self.dispatch(code, cfg)
    }

    /// Dispatch raw G14X AGX machine code across a full 3D Metal grid with multi-SIMDgroup
    /// threadgroups, shared `threadgroup` SRAM, real `TgBarrier` rendezvous, and SIMD collectives.
    pub fn dispatch(&mut self, code: &[u8], cfg: AgxDispatchConfig) -> Result<AgxDispatchStats, String> {
        let tg_total = (cfg.tg_threads[0] as usize)
            .checked_mul(cfg.tg_threads[1] as usize)
            .and_then(|v| v.checked_mul(cfg.tg_threads[2] as usize))
            .ok_or("threadgroup thread count overflow")?;
        if tg_total == 0 || tg_total > AGX_MAX_TG_THREADS {
            return Err(format!(
                "invalid threadgroup size {tg_total} (must be 1..={AGX_MAX_TG_THREADS})"
            ));
        }
        let mut stats = AgxDispatchStats {
            threadgroups_executed: 0,
            simdgroups_executed: 0,
            total_instructions: 0,
            barrier_rendezvous: 0,
        };
        for tgz in 0..cfg.grid_tgs[2] {
            for tgy in 0..cfg.grid_tgs[1] {
                for tgx in 0..cfg.grid_tgs[0] {
                    self.run_threadgroup(code, [tgx, tgy, tgz], cfg, tg_total, &mut stats)?;
                    stats.threadgroups_executed += 1;
                }
            }
        }
        Ok(stats)
    }

    fn run_threadgroup(
        &mut self,
        code: &[u8],
        tg_id: [u32; 3],
        cfg: AgxDispatchConfig,
        tg_total: usize,
        stats: &mut AgxDispatchStats,
    ) -> Result<(), String> {
        let n_sg = tg_total.div_ceil(AGX_SIMD_LANES);
        let mut sgs: Vec<SimdgroupState> = Vec::with_capacity(n_sg);
        for sg_idx in 0..n_sg {
            let mut st = SimdgroupState {
                r: [[0u32; AGX_NUM_REGS]; AGX_SIMD_LANES],
                exec_mask: 0,
                exec_stack: Vec::new(),
                simd_id: sg_idx as u32,
                lid_x: [0; AGX_SIMD_LANES],
                lid_y: [0; AGX_SIMD_LANES],
                lid_z: [0; AGX_SIMD_LANES],
                gid_x: [0; AGX_SIMD_LANES],
                gid_y: [0; AGX_SIMD_LANES],
                gid_z: [0; AGX_SIMD_LANES],
                flat_tid: [0; AGX_SIMD_LANES],
                pc: 0,
                steps: 0,
                at_barrier: false,
                halted: false,
            };
            let tx = cfg.tg_threads[0];
            let ty = cfg.tg_threads[1];
            let mut lx = 0u32;
            let mut ly = 0u32;
            let mut lz = 0u32;
            let base_flat = sg_idx * AGX_SIMD_LANES;
            // Advance (lx, ly, lz) cleanly to base_flat without runtime div/mod.
            for _ in 0..base_flat {
                lx += 1;
                if lx == tx {
                    lx = 0;
                    ly += 1;
                    if ly == ty {
                        ly = 0;
                        lz += 1;
                    }
                }
            }
            for lane in 0..AGX_SIMD_LANES {
                let flat = base_flat + lane;
                if flat >= tg_total {
                    continue;
                }
                let gx = tg_id[0] * tx + lx;
                let gy = tg_id[1] * ty + ly;
                let gz = tg_id[2] * cfg.tg_threads[2] + lz;
                if gx < cfg.grid_threads[0] && gy < cfg.grid_threads[1] && gz < cfg.grid_threads[2] {
                    st.exec_mask |= 1u32 << lane;
                }
                st.lid_x[lane] = lx;
                st.lid_y[lane] = ly;
                st.lid_z[lane] = lz;
                st.gid_x[lane] = gx;
                st.gid_y[lane] = gy;
                st.gid_z[lane] = gz;
                st.flat_tid[lane] = flat as u32;
                lx += 1;
                if lx == tx {
                    lx = 0;
                    ly += 1;
                    if ly == ty {
                        ly = 0;
                        lz += 1;
                    }
                }
            }
            if st.exec_mask == 0 {
                st.halted = true;
            }
            sgs.push(st);
        }
        stats.simdgroups_executed += n_sg as u64;

        let mut tg_sram = vec![0u8; cfg.tg_sram_bytes];
        loop {
            let mut all_halted = true;
            let mut active_non_halted = 0usize;
            let mut waiting_at_barrier = 0usize;

            for sg in &mut sgs {
                if sg.halted {
                    continue;
                }
                all_halted = false;
                active_non_halted += 1;
                if sg.at_barrier {
                    waiting_at_barrier += 1;
                    continue;
                }
                while !sg.halted && !sg.at_barrier {
                    if sg.steps >= cfg.fuel_per_simdgroup {
                        return Err(format!(
                            "AgxDevice fuel limit ({}) exceeded in tg={tg_id:?} sg={}",
                            cfg.fuel_per_simdgroup, sg.simd_id
                        ));
                    }
                    self.step_simdgroup(sg, code, &mut tg_sram, tg_id, cfg)?;
                    stats.total_instructions += 1;
                }
                if sg.at_barrier {
                    waiting_at_barrier += 1;
                }
            }

            if all_halted {
                break;
            }
            if waiting_at_barrier > 0 {
                if waiting_at_barrier != active_non_halted {
                    return Err(format!(
                        "AGX threadgroup_barrier divergence in tg={tg_id:?}: {waiting_at_barrier}/{active_non_halted} simdgroups reached barrier"
                    ));
                }
                for sg in &mut sgs {
                    sg.at_barrier = false;
                }
                stats.barrier_rendezvous += 1;
            }
        }
        Ok(())
    }

    fn step_simdgroup(
        &mut self,
        sg: &mut SimdgroupState,
        code: &[u8],
        tg_sram: &mut [u8],
        tg_id: [u32; 3],
        cfg: AgxDispatchConfig,
    ) -> Result<(), String> {
        if sg.pc >= code.len() {
            return Err("AgxDevice PC reached end of code without stop".into());
        }
        let (len, insn) = decode_agx_insn(code, sg.pc);
        if len == 0 {
            return Err("AgxDevice zero-length decode".into());
        }
        let chk = |r: u8| -> Result<usize, String> {
            let i = usize::from(r);
            if i >= AGX_NUM_REGS { Err(format!("reg r{r} OOB")) } else { Ok(i) }
        };
        match insn {
            AgxInsn::Stop => {
                sg.halted = true;
                sg.steps += 1;
                return Ok(());
            }
            AgxInsn::Trap => return Err(format!("AgxDevice trap at pc=0x{:x}", sg.pc)),
            AgxInsn::Wait { .. } => {}
            AgxInsn::TgBarrier => {
                sg.at_barrier = true;
                sg.pc += len;
                sg.steps += 1;
                return Ok(());
            }
            AgxInsn::GetSr { dst, sr } => {
                let d = chk(dst)?;
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 {
                        sg.r[l][d] = match sr {
                            AGX_SR_GID_X => sg.gid_x[l],
                            AGX_SR_GID_Y => sg.gid_y[l],
                            AGX_SR_GID_Z => sg.gid_z[l],
                            AGX_SR_LANE_ID => l as u32,
                            AGX_SR_TG_ID_X => tg_id[0],
                            AGX_SR_TG_ID_Y => tg_id[1],
                            AGX_SR_TG_ID_Z => tg_id[2],
                            AGX_SR_THREAD_IN_TG => sg.flat_tid[l],
                            AGX_SR_LID_X => sg.lid_x[l],
                            AGX_SR_LID_Y => sg.lid_y[l],
                            AGX_SR_LID_Z => sg.lid_z[l],
                            AGX_SR_TG_SIZE_X => cfg.tg_threads[0],
                            AGX_SR_TG_SIZE_Y => cfg.tg_threads[1],
                            AGX_SR_TG_SIZE_Z => cfg.tg_threads[2],
                            AGX_SR_GRID_SIZE_X => cfg.grid_threads[0],
                            AGX_SR_GRID_SIZE_Y => cfg.grid_threads[1],
                            AGX_SR_GRID_SIZE_Z => cfg.grid_threads[2],
                            AGX_SR_SIMD_ID => sg.simd_id,
                            other => return Err(format!("unsupported AGX sr{other}")),
                        };
                    }
                }
            }
            AgxInsn::DeviceLoad { dst, ubase, fmt, idx_reg, has_idx_reg } => {
                let d = chk(dst)?;
                let ir = if has_idx_reg { Some(chk(idx_reg)?) } else { None };
                let buf = self.buffers.get(&ubase).ok_or_else(|| format!("unbound device buf u{ubase}"))?;
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 {
                        let idx = ir.map_or(sg.gid_x[l] as usize, |r| sg.r[l][r] as usize);
                        sg.r[l][d] = read_mem_fmt(&buf.bytes, idx, fmt)?;
                    }
                }
            }
            AgxInsn::DeviceStore { src, ubase, fmt, idx_reg, has_idx_reg } => {
                let s = chk(src)?;
                let ir = if has_idx_reg { Some(chk(idx_reg)?) } else { None };
                let buf = self.buffers.get_mut(&ubase).ok_or_else(|| format!("unbound device buf u{ubase}"))?;
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 {
                        let idx = ir.map_or(sg.gid_x[l] as usize, |r| sg.r[l][r] as usize);
                        write_mem_fmt(&mut buf.bytes, idx, fmt, sg.r[l][s])?;
                    }
                }
            }
            AgxInsn::TgLoad { dst, idx_reg, fmt } => {
                let (d, ir) = (chk(dst)?, chk(idx_reg)?);
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 {
                        sg.r[l][d] = read_mem_fmt(tg_sram, sg.r[l][ir] as usize, fmt)?;
                    }
                }
            }
            AgxInsn::TgStore { src, idx_reg, fmt } => {
                let (s, ir) = (chk(src)?, chk(idx_reg)?);
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 {
                        write_mem_fmt(tg_sram, sg.r[l][ir] as usize, fmt, sg.r[l][s])?;
                    }
                }
            }
            AgxInsn::SimdOp { dst, src, lane_or_mask, op } => {
                let (d, s) = (chk(dst)?, chk(src)?);
                let mut src_vals = [0u32; AGX_SIMD_LANES];
                for l in 0..AGX_SIMD_LANES {
                    src_vals[l] = sg.r[l][s];
                }
                let mask = sg.exec_mask;
                let mut bcast = |val: u32| {
                    for l in 0..AGX_SIMD_LANES {
                        if ((mask >> l) & 1) == 1 { sg.r[l][d] = val; }
                    }
                };
                match op {
                    SIMD_OP_SUM_U32 => {
                        let mut acc = 0u32;
                        for l in 0..AGX_SIMD_LANES {
                            if ((mask >> l) & 1) == 1 { acc = acc.wrapping_add(src_vals[l]); }
                        }
                        bcast(acc);
                    }
                    SIMD_OP_SUM_F32 => {
                        let mut acc = 0.0f32;
                        for l in 0..AGX_SIMD_LANES {
                            if ((mask >> l) & 1) == 1 { acc += f32::from_bits(src_vals[l]); }
                        }
                        bcast(acc.to_bits());
                    }
                    SIMD_OP_MAX_F32 => {
                        let mut acc = f32::NEG_INFINITY;
                        for l in 0..AGX_SIMD_LANES {
                            if ((mask >> l) & 1) == 1 {
                                let v = f32::from_bits(src_vals[l]);
                                if v > acc { acc = v; }
                            }
                        }
                        bcast(acc.to_bits());
                    }
                    SIMD_OP_MIN_F32 => {
                        let mut acc = f32::INFINITY;
                        for l in 0..AGX_SIMD_LANES {
                            if ((mask >> l) & 1) == 1 {
                                let v = f32::from_bits(src_vals[l]);
                                if v < acc { acc = v; }
                            }
                        }
                        bcast(acc.to_bits());
                    }
                    SIMD_OP_BROADCAST => bcast(src_vals[usize::from(lane_or_mask & 31)]),
                    SIMD_OP_SHUFFLE_XOR => {
                        let xmask = usize::from(lane_or_mask & 31);
                        for l in 0..AGX_SIMD_LANES {
                            if ((mask >> l) & 1) == 1 { sg.r[l][d] = src_vals[l ^ xmask]; }
                        }
                    }
                    SIMD_OP_SHUFFLE_DYN => {
                        let lr = chk(lane_or_mask)?;
                        for l in 0..AGX_SIMD_LANES {
                            if ((mask >> l) & 1) == 1 {
                                let target = (sg.r[l][lr] & 31) as usize;
                                sg.r[l][d] = src_vals[target];
                            }
                        }
                    }
                    SIMD_OP_PREFIX_SUM_U32 => {
                        let mut acc = 0u32;
                        for l in 0..AGX_SIMD_LANES {
                            if ((mask >> l) & 1) == 1 {
                                sg.r[l][d] = acc;
                                acc = acc.wrapping_add(src_vals[l]);
                            }
                        }
                    }
                    SIMD_OP_BALLOT => {
                        let mut bm = 0u32;
                        for l in 0..AGX_SIMD_LANES {
                            if ((mask >> l) & 1) == 1 && src_vals[l] != 0 { bm |= 1u32 << l; }
                        }
                        bcast(bm);
                    }
                    other => return Err(format!("unsupported AGX simd_op {other}")),
                }
            }
            AgxInsn::AtomicOp { dst, ubase, idx_reg, val_reg, op, is_tg } => {
                let (d, ir, vr) = (chk(dst)?, chk(idx_reg)?, chk(val_reg)?);
                if is_tg {
                    for l in 0..AGX_SIMD_LANES {
                        if ((sg.exec_mask >> l) & 1) == 1 {
                            sg.r[l][d] = atomic_rmw_u32(tg_sram, sg.r[l][ir] as usize, sg.r[l][vr], op)?;
                        }
                    }
                } else {
                    let buf = self.buffers.get_mut(&ubase).ok_or_else(|| format!("unbound atomic buf u{ubase}"))?;
                    for l in 0..AGX_SIMD_LANES {
                        if ((sg.exec_mask >> l) & 1) == 1 {
                            sg.r[l][d] = atomic_rmw_u32(&mut buf.bytes, sg.r[l][ir] as usize, sg.r[l][vr], op)?;
                        }
                    }
                }
            }
            AgxInsn::IAdd { dst, src_a, src_b, .. }
            | AgxInsn::ISub { dst, src_a, src_b, .. }
            | AgxInsn::IMul { dst, src_a, src_b, .. }
            | AgxInsn::FAdd32 { dst, src_a, src_b, .. }
            | AgxInsn::FSub32 { dst, src_a, src_b, .. }
            | AgxInsn::FMul32 { dst, src_a, src_b, .. }
            | AgxInsn::FDiv32 { dst, src_a, src_b, .. }
            | AgxInsn::FMin32 { dst, src_a, src_b }
            | AgxInsn::FMax32 { dst, src_a, src_b }
            | AgxInsn::FLdexp32 { dst, src_x: src_a, src_exp: src_b } => {
                let (d, a, b) = (chk(dst)?, chk(src_a)?, chk(src_b)?);
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 {
                        let (ua, ub) = (sg.r[l][a], sg.r[l][b]);
                        let (fa, fb) = (f32::from_bits(ua), f32::from_bits(ub));
                        sg.r[l][d] = match insn {
                            AgxInsn::IAdd { .. } => ua.wrapping_add(ub),
                            AgxInsn::ISub { .. } => ua.wrapping_sub(ub),
                            AgxInsn::IMul { .. } => ua.wrapping_mul(ub),
                            AgxInsn::FAdd32 { .. } => (fa + fb).to_bits(),
                            AgxInsn::FSub32 { .. } => (fa - fb).to_bits(),
                            AgxInsn::FMul32 { .. } => (fa * fb).to_bits(),
                            AgxInsn::FDiv32 { .. } => core::ops::Div::div(fa, fb).to_bits(),
                            AgxInsn::FMin32 { .. } => fa.min(fb).to_bits(),
                            AgxInsn::FMax32 { .. } => fa.max(fb).to_bits(),
                            _ => ldexp_f32_exact(fa, ub as i32).to_bits(),
                        };
                    }
                }
            }
            AgxInsn::IMad { dst, src_a, src_b, src_c, .. }
            | AgxInsn::FFma32 { dst, src_a, src_b, src_c, .. } => {
                let (d, a, b, c) = (chk(dst)?, chk(src_a)?, chk(src_b)?, chk(src_c)?);
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 {
                        let (ua, ub, uc) = (sg.r[l][a], sg.r[l][b], sg.r[l][c]);
                        sg.r[l][d] = if matches!(insn, AgxInsn::IMad { .. }) {
                            ua.wrapping_mul(ub).wrapping_add(uc)
                        } else {
                            f32::from_bits(ua).mul_add(f32::from_bits(ub), f32::from_bits(uc)).to_bits()
                        };
                    }
                }
            }
            AgxInsn::IDiv { dst, src_a, src_b, mode } => {
                let (d, a, b) = (chk(dst)?, chk(src_a)?, chk(src_b)?);
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 {
                        let (ua, ub) = (sg.r[l][a], sg.r[l][b]);
                        if ub == 0 {
                            return Err("AGX integer division by zero".into());
                        }
                        sg.r[l][d] = match mode {
                            IDIV_MODE_SDIV => ((ua as i32).wrapping_div(ub as i32)) as u32,
                            IDIV_MODE_UDIV => ua.wrapping_div(ub),
                            IDIV_MODE_SREM => ((ua as i32).wrapping_rem(ub as i32)) as u32,
                            IDIV_MODE_UREM => ua.wrapping_rem(ub),
                            other => return Err(format!("unsupported AGX idiv mode {other}")),
                        };
                    }
                }
            }
            AgxInsn::IShl { dst, src_a, src_b, mode, sh, .. } => {
                let (d, a, b) = (chk(dst)?, chk(src_a)?, chk(src_b)?);
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 {
                        sg.r[l][d] = match mode {
                            SHIFT_MODE_IMM_LEFT => sg.r[l][a].wrapping_shl(u32::from(sh & 31)),
                            SHIFT_MODE_REG_LEFT => sg.r[l][a].wrapping_shl(sg.r[l][b] & 31),
                            SHIFT_MODE_REG_LSHR => sg.r[l][a].wrapping_shr(sg.r[l][b] & 31),
                            SHIFT_MODE_REG_ASHR => ((sg.r[l][a] as i32).wrapping_shr(sg.r[l][b] & 31)) as u32,
                            other => return Err(format!("unsupported AGX ishl mode {other}")),
                        };
                    }
                }
            }
            AgxInsn::BitOp { dst, src_a, src_b, lut, .. } => {
                let (d, a, b) = (chk(dst)?, chk(src_a)?, chk(src_b)?);
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 {
                        let (va, vb) = (sg.r[l][a], sg.r[l][b]);
                        let t00 = if (lut & 0x1) != 0 { !va & !vb } else { 0 };
                        let t01 = if (lut & 0x2) != 0 { !va & vb } else { 0 };
                        let t10 = if (lut & 0x4) != 0 { va & !vb } else { 0 };
                        let t11 = if (lut & 0x8) != 0 { va & vb } else { 0 };
                        sg.r[l][d] = t00 | t01 | t10 | t11;
                    }
                }
            }
            AgxInsn::BitCnt { dst, src, mode } => {
                let (d, s) = (chk(dst)?, chk(src)?);
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 {
                        let v = sg.r[l][s];
                        sg.r[l][d] = match mode {
                            BITCNT_POPCNT => v.count_ones(),
                            BITCNT_TZCNT => v.trailing_zeros(),
                            BITCNT_LZCNT => v.leading_zeros(),
                            BITCNT_BITNOT => !v,
                            other => return Err(format!("unsupported AGX bitcnt mode {other}")),
                        };
                    }
                }
            }
            AgxInsn::FCvt { dst, src, mode } => {
                let (d, s) = (chk(dst)?, chk(src)?);
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 {
                        sg.r[l][d] = eval_agx_fcvt_mode(sg.r[l][s], mode)?;
                    }
                }
            }
            AgxInsn::ICmp { dst, src_a, src_b, cond, .. }
            | AgxInsn::FCmp { dst, src_a, src_b, cond } => {
                let (d, a, b) = (chk(dst)?, chk(src_a)?, chk(src_b)?);
                let is_fp = matches!(insn, AgxInsn::FCmp { .. });
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 {
                        let (ua, ub) = (sg.r[l][a], sg.r[l][b]);
                        let res = if is_fp {
                            let (fa, fb) = (f32::from_bits(ua), f32::from_bits(ub));
                            match cond {
                                FCMP_OEQ => fa == fb, FCMP_ONE => fa != fb,
                                FCMP_OLT => fa < fb,  FCMP_OLE => fa <= fb,
                                FCMP_OGT => fa > fb,  FCMP_OGE => fa >= fb,
                                other => return Err(format!("unsupported AGX fcmp cond {other}")),
                            }
                        } else {
                            let (sa, sb) = (ua as i32, ub as i32);
                            match cond {
                                ICMP_EQ => ua == ub, ICMP_NE => ua != ub,
                                ICMP_LTS => sa < sb, ICMP_LES => sa <= sb,
                                ICMP_GTS => sa > sb, ICMP_GES => sa >= sb,
                                ICMP_LTU => ua < ub, ICMP_LEU => ua <= ub,
                                ICMP_GTU => ua > ub, ICMP_GEU => ua >= ub,
                                other => return Err(format!("unsupported AGX icmp cond {other}")),
                            }
                        };
                        sg.r[l][d] = u32::from(res);
                    }
                }
            }
            AgxInsn::Select { dst, cond, t_val, f_val, .. } => {
                let (d, c, t, f) = (chk(dst)?, chk(cond)?, chk(t_val)?, chk(f_val)?);
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 {
                        sg.r[l][d] = if sg.r[l][c] != 0 { sg.r[l][t] } else { sg.r[l][f] };
                    }
                }
            }
            AgxInsn::Mov { dst, src } => {
                let (d, s) = (chk(dst)?, chk(src)?);
                for l in 0..AGX_SIMD_LANES {
                    if ((sg.exec_mask >> l) & 1) == 1 { sg.r[l][d] = sg.r[l][s]; }
                }
            }
            AgxInsn::JmpRel { delta_bytes }
            | AgxInsn::JmpIfZero { delta_bytes, .. }
            | AgxInsn::JmpIfNonZero { delta_bytes, .. } => {
                let take = match insn {
                    AgxInsn::JmpRel { .. } => true,
                    AgxInsn::JmpIfZero { cond, .. } | AgxInsn::JmpIfNonZero { cond, .. } => {
                        let c = chk(cond)?;
                        let any_nz = (0..AGX_SIMD_LANES)
                            .any(|l| ((sg.exec_mask >> l) & 1) == 1 && sg.r[l][c] != 0);
                        if matches!(insn, AgxInsn::JmpIfZero { .. }) { !any_nz } else { any_nz }
                    }
                    _ => false,
                };
                if take {
                    let next = (sg.pc as isize)
                        .checked_add(delta_bytes as isize)
                        .ok_or("AgxDevice jump overflow")?;
                    if next < 0 || (next as usize) >= code.len() {
                        return Err(format!("AgxDevice jump {next} OOB"));
                    }
                    sg.pc = next as usize;
                    sg.steps += 1;
                    return Ok(());
                }
            }
            AgxInsn::StUniform { dst, slot, mode, imm32, .. } => {
                let narrow = |sg: &mut SimdgroupState, d: usize, eq_zero: bool| {
                    let mut m = 0u32;
                    for l in 0..AGX_SIMD_LANES {
                        let hit = if eq_zero { sg.r[l][d] == 0 } else { sg.r[l][d] != 0 };
                        if ((sg.exec_mask >> l) & 1) == 1 && hit { m |= 1u32 << l; }
                    }
                    sg.exec_mask = m;
                };
                match mode {
                    UNIFORM_MODE_CONST_I32 | UNIFORM_MODE_LOAD_SLOT => {
                        let d = chk(dst)?;
                        let v = if mode == UNIFORM_MODE_CONST_I32 { imm32 } else { self.uniforms[usize::from(slot & 0x7f)] };
                        for l in 0..AGX_SIMD_LANES {
                            if ((sg.exec_mask >> l) & 1) == 1 { sg.r[l][d] = v; }
                        }
                    }
                    UNIFORM_MODE_PRED_EQ_ZERO => narrow(sg, chk(dst)?, true),
                    UNIFORM_MODE_RESET_MASK => { sg.exec_mask = u32::MAX; sg.exec_stack.clear(); }
                    UNIFORM_MODE_PUSH_MASK_NZ => { let d = chk(dst)?; sg.exec_stack.push(sg.exec_mask); narrow(sg, d, false); }
                    UNIFORM_MODE_INVERT_MASK => { sg.exec_mask = sg.exec_stack.last().copied().unwrap_or(u32::MAX) & !sg.exec_mask; }
                    UNIFORM_MODE_POP_MASK => { sg.exec_mask = sg.exec_stack.pop().unwrap_or(u32::MAX); }
                    UNIFORM_MODE_PUSH_MASK_COPY => { sg.exec_stack.push(sg.exec_mask); }
                    UNIFORM_MODE_MASK_AND_NZ => narrow(sg, chk(dst)?, false),
                    other => return Err(format!("unsupported AGX st_uniform mode {other}")),
                }
            }
            AgxInsn::Raw16 { word } => {
                return Err(format!("unmapped AGX opcode 0x{word:04x} at pc=0x{:x}", sg.pc));
            }
            AgxInsn::Tail { byte } => {
                return Err(format!("truncated AGX tail 0x{byte:02x} at pc=0x{:x}", sg.pc));
            }
        }
        sg.pc += len;
        sg.steps += 1;
        Ok(())
    }
}

fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

pub use super::seatbelt::{
    build_macos_seatbelt_profile, build_seatbelt_agx_worker_argv,
    emit_pinned_agx_binarch_and_seatbelt_plan, verify_seatbelt_worker_receipt,
};

/// Execute a Seatbelt-confined `zero-agx-dispatch reload-exec` argv vector directly via
/// `/usr/bin/sandbox-exec` (zero shell), enforcing `(deny default)(deny network*)` and
/// `--expect-sha256` pre-spawn, then verifying `ZERO_AGX_GPU_OK` stdout receipt fail-closed.
pub fn run_seatbelt_agx_worker(
    argv: &[String],
    expected_sha256_hex: &str,
    expected_fn: &str,
) -> Result<String, String> {
    if argv.len() < 14
        || argv.first().map(String::as_str) != Some("/usr/bin/sandbox-exec")
        || argv.get(1).map(String::as_str) != Some("-p")
        || argv.get(4).map(String::as_str) != Some("reload-exec")
    {
        return Err("Seatbelt worker requires /usr/bin/sandbox-exec -p <sbpl> <bin> reload-exec".into());
    }
    let sbpl = argv.get(2).map(String::as_str).unwrap_or("");
    let disp = argv.get(3).map(String::as_str).unwrap_or("");
    let base = disp.rsplit('/').next().unwrap_or(disp);
    if !sbpl.contains("(deny default)(deny network*)")
        || matches!(base, "sh" | "bash" | "zsh" | "dash" | "fish" | "ash" | "ksh")
        || expected_sha256_hex.len() != 64
        || !argv.windows(2).any(|w| w[0] == "--expect-sha256" && ct_eq_bytes(w[1].as_bytes(), expected_sha256_hex.as_bytes()))
    {
        return Err("Seatbelt worker pre-spawn policy violation".into());
    }
    let out = std::process::Command::new("/usr/bin/sandbox-exec")
        .args(argv.get(1..).unwrap_or(&[]))
        .output()
        .map_err(|e| format!("sandbox-exec spawn failed: {e}"))?;
    if !out.status.success() {
        return Err(format!("sandbox-exec exited {:?}", out.status.code()));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    verify_seatbelt_worker_receipt(&stdout, expected_sha256_hex, expected_fn)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_seatbelt_agx_worker_prespawn_knockouts() {
        let hex = crate::ir::util::sha256_hex(b"pinned-g14x-binarch");
        let cfg = AgxDispatchConfig::threads([32, 1, 1], [32, 1, 1], 0);
        let good = build_seatbelt_agx_worker_argv(
            "/tmp/agx_sb",
            "/usr/local/bin/zero-agx-dispatch",
            "/tmp/agx_sb/k.metal",
            "add1_k",
            "/tmp/agx_sb/k.binarch",
            &hex,
            cfg,
        )
        .expect("argv");

        let e_sh = run_seatbelt_agx_worker(&["/bin/sh".into(), "-c".into(), "id".into()], &hex, "add1_k").unwrap_err();
        assert!(e_sh.contains("sandbox-exec"));

        let mut bad_sbpl = good.clone();
        bad_sbpl[2] = "(version 1)(allow default)".into();
        let e_sbpl = run_seatbelt_agx_worker(&bad_sbpl, &hex, "add1_k").unwrap_err();
        assert!(e_sbpl.contains("pre-spawn policy"));

        let mut bad_mode = good.clone();
        bad_mode[4] = "dispatch".into();
        assert!(run_seatbelt_agx_worker(&bad_mode, &hex, "add1_k").is_err());

        let mut bad_bin = good.clone();
        bad_bin[3] = "/bin/bash".into();
        assert!(run_seatbelt_agx_worker(&bad_bin, &hex, "add1_k").is_err());

        let other_hex = crate::ir::util::sha256_hex(b"different-binarch");
        let e_pin = run_seatbelt_agx_worker(&good, &other_hex, "add1_k").unwrap_err();
        assert_ne!(e_sh, e_pin);
        assert!(e_pin.contains("pre-spawn policy"));
    }
}
