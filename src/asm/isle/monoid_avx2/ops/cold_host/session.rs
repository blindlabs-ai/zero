use std::collections::BTreeMap;

use crate::ir::{Function, NodeId, PhysReg, RegClass, RegMap, RegionId};

use super::super::super::types::LowerCtx;
use super::env::ColdEnv;
use super::lower::emit_cold_range_impl;
use super::schedule::emit_cold_results_impl;
use crate::asm::isle::LoweredBlock;
use crate::asm::isle::batch_0d1d_scalar::root_arg_regs;

/// Shared adapter for lowering pre-loop / post-loop cold `HostEffect` and
/// cold `Gamma` regions from `simd_loop_emit` and `u8_theta_map`.
pub(in crate::asm::isle) struct ColdHostSession<'a> {
    pub(in crate::asm::isle::monoid_avx2::ops) ctx: LowerCtx,
    pub(in crate::asm::isle::monoid_avx2::ops) env: ColdEnv<'a>,
}

impl<'a> ColdHostSession<'a> {
    pub(in crate::asm::isle) fn new(
        func: &'a Function,
        map: &'a RegMap,
        blocks: Vec<LoweredBlock>,
    ) -> Self {
        let mut ctx = LowerCtx::new(func, map);
        ctx.blocks = blocks;
        // Reserve R15 (logical index 13) for HostBarrier dispatch table.
        ctx.used_gprs[13] = true;
        ctx.pinned_gprs[13] = true;
        let cache = root_arg_regs(func, map);
        Self {
            ctx,
            env: ColdEnv {
                func,
                map,
                cache,
                aliases: BTreeMap::new(),
                const_bools: BTreeMap::new(),
                allocs: Vec::new(),
                tracker: None,
            },
        }
    }

    pub(in crate::asm::isle) fn reserve_gpr(&mut self, r: PhysReg) {
        if r.class == RegClass::Gpr {
            let idx = usize::from(r.index);
            if idx < self.ctx.used_gprs.len() {
                self.ctx.used_gprs[idx] = true;
                self.ctx.pinned_gprs[idx] = true;
                self.ctx.param_gprs.retain(|&p| p != r);
                self.ctx.peak_g = self.ctx.peak_g.max(idx + 1);
            }
        }
    }

    pub(in crate::asm::isle) fn bind_node(&mut self, nid: NodeId, r: PhysReg) {
        self.env.cache.insert(nid, r);
        self.reserve_gpr(r);
    }

    pub(in crate::asm::isle) fn emit_range(
        &mut self,
        reg_id: RegionId,
        start_pos: usize,
        end_pos: usize,
        cur_blk: usize,
    ) -> Option<usize> {
        emit_cold_range_impl(
            &mut self.ctx,
            &mut self.env,
            reg_id,
            start_pos,
            end_pos,
            cur_blk,
        )
    }

    pub(in crate::asm::isle) fn emit_results(
        &mut self,
        reg_id: RegionId,
        start_pos: usize,
        cur_blk: usize,
    ) -> Option<(usize, Vec<Option<PhysReg>>)> {
        emit_cold_results_impl(&mut self.ctx, &mut self.env, reg_id, start_pos, cur_blk)
    }

    pub(in crate::asm::isle) fn used_gprs_mask(&self) -> [bool; 13] {
        let mut mask = [false; 13];
        mask.copy_from_slice(&self.ctx.used_gprs[..13]);
        mask
    }

    pub(in crate::asm::isle) fn cache(&self) -> &BTreeMap<NodeId, PhysReg> {
        &self.env.cache
    }

    pub(in crate::asm::isle) fn finish(self) -> Vec<LoweredBlock> {
        self.ctx.blocks
    }
}
