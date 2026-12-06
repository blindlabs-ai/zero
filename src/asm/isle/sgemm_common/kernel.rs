//! Shared `SgemmCore` microkernel emission (`emit_mr_tile` + `emit_k_step`).

use crate::ir::{AluKind, CmpKind, MachineOperand, PhysReg};

use super::super::sgemm_detect::DimRef;
use super::{SCRATCH_BUF, SgemmCore};

impl SgemmCore<'_> {
    fn emit_c_panel_mem(
        &mut self,
        blk: usize,
        mr: u8,
        nrv: u8,
        const_n_bytes: Option<i32>,
        is_store: bool,
    ) -> Option<()> {
        let n_op = self.dim_op(self.spec.n_dim)?;
        let (c_buf, c_node) = (self.spec.c_buf, self.spec.c_store_node);
        let (r_i, r_j, r_tmp) = (self.r_i, self.r_j, self.r_tmp);
        let (lanes, vb) = (self.arch.vec_lanes, self.arch.vec_bytes());

        self.alu(blk, AluKind::Mul, r_tmp, r_i, n_op);
        self.alu_r(blk, AluKind::Add, r_tmp, r_tmp, r_j);
        for row in 0..mr {
            let base = if let Some(nb) = const_n_bytes {
                i32::from(row) * nb
            } else {
                if row > 0 {
                    self.alu(blk, AluKind::Add, r_tmp, r_tmp, n_op);
                }
                0
            };
            for cv in 0..nrv {
                let reg = self.arch.accum_vec(row, cv, mr, nrv);
                let m = (c_buf, r_tmp, base + i32::from(cv) * vb);
                if is_store {
                    self.f32_st(blk, m, reg, lanes, c_node);
                } else {
                    self.f32_ld(blk, reg, m, lanes, c_node);
                }
            }
        }
        Some(())
    }

    fn emit_k_advance(
        &mut self,
        blk: usize,
        step_k: i64,
        pack_bytes: i64,
        r_a_hi: Option<PhysReg>,
        dec_k: bool,
        target: usize,
    ) {
        self.alu_i(blk, AluKind::Add, self.r_a0, self.r_a0, step_k);
        if let Some(r_hi) = r_a_hi {
            self.alu_i(blk, AluKind::Add, r_hi, r_hi, step_k);
        }
        self.alu_i(
            blk,
            AluKind::Add,
            self.r_pack_off,
            self.r_pack_off,
            pack_bytes,
        );
        if dec_k {
            self.alu_i(blk, AluKind::Sub, self.r_k, self.r_k, step_k);
        }
        self.jmp(blk, target);
    }

    fn emit_bcast_row(
        &mut self,
        blk: usize,
        row: u8,
        dst: PhysReg,
        u: i32,
        split_rows: u8,
        const_k_bytes: Option<i32>,
        r_a_hi: Option<PhysReg>,
        k_op: MachineOperand,
    ) {
        let a_disp = u * 4;
        let (idx, disp) = match (const_k_bytes, r_a_hi) {
            (Some(kb), Some(r_hi)) if row >= split_rows => {
                (r_hi, i32::from(row - split_rows) * kb + a_disp)
            }
            (Some(kb), _) => (self.r_a0, i32::from(row) * kb + a_disp),
            (None, _) if row == 0 => (self.r_a0, a_disp),
            (None, _) => {
                let lhs = if row == 1 { self.r_a0 } else { self.r_tmp };
                self.alu(blk, AluKind::Add, self.r_tmp, lhs, k_op);
                (self.r_tmp, a_disp)
            }
        };
        let (a_buf, a_node, lanes) = (self.spec.a_buf, self.spec.a_load_node, self.arch.vec_lanes);
        self.f32_bcast(blk, dst, (a_buf, idx, disp), lanes, a_node);
    }

    fn emit_k_step(
        &mut self,
        blk: usize,
        mr: u8,
        nrv: u8,
        u: i32,
        const_k_bytes: Option<i32>,
        r_a_hi: Option<PhysReg>,
    ) -> Option<()> {
        let k_op = self.dim_op(self.spec.k_dim)?;
        let (lanes, vb) = (self.arch.vec_lanes, self.arch.vec_bytes());
        let (b_disp, split) = (u * i32::from(nrv) * vb, self.arch.split_rows(mr));
        let (r_po, b_node, fma_node) = (self.r_pack_off, self.spec.b_load_node, self.spec.fma_node);

        if nrv == 3 {
            let vb0 = PhysReg::vec(self.arch.v_b_base);
            let vb1 = PhysReg::vec(self.arch.v_b_base + 1);
            let vb2 = PhysReg::vec(self.arch.v_b_base + 2);
            let va = PhysReg::vec(self.arch.v_a1);
            self.f32_ld(blk, vb0, (SCRATCH_BUF, r_po, b_disp), lanes, b_node);
            self.f32_ld(blk, vb1, (SCRATCH_BUF, r_po, b_disp + vb), lanes, b_node);
            self.emit_bcast_row(blk, 0, va, u, split, const_k_bytes, r_a_hi, k_op);
            self.f32_ld(
                blk,
                vb2,
                (SCRATCH_BUF, r_po, b_disp + 2 * vb),
                lanes,
                b_node,
            );
            for row in 0..mr {
                if row > 0 {
                    self.emit_bcast_row(blk, row, va, u, split, const_k_bytes, r_a_hi, k_op);
                }
                for (cv, rb) in [vb0, vb1, vb2].into_iter().enumerate() {
                    let acc = self.arch.accum_vec(row, cv as u8, mr, nrv);
                    self.f32_fma(blk, [acc, va, rb], lanes, fma_node);
                }
            }
            return Some(());
        }

        let (va0, va1) = (PhysReg::vec(self.arch.v_a0), PhysReg::vec(self.arch.v_a1));
        for cv in 0..nrv {
            let dst = PhysReg::vec(self.arch.v_b_base + cv);
            self.f32_ld(
                blk,
                dst,
                (SCRATCH_BUF, r_po, b_disp + i32::from(cv) * vb),
                lanes,
                b_node,
            );
        }
        self.emit_bcast_row(blk, 0, va0, u, split, const_k_bytes, r_a_hi, k_op);
        if mr >= 2 {
            self.emit_bcast_row(blk, 1, va1, u, split, const_k_bytes, r_a_hi, k_op);
        }
        for row in 0..mr {
            let va = if row % 2 == 0 { va0 } else { va1 };
            for cv in 0..nrv {
                let acc = self.arch.accum_vec(row, cv, mr, nrv);
                let rb = PhysReg::vec(self.arch.v_b_base + cv);
                self.f32_fma(blk, [acc, va, rb], lanes, fma_node);
            }
            if row + 2 < mr {
                self.emit_bcast_row(blk, row + 2, va, u, split, const_k_bytes, r_a_hi, k_op);
            }
        }
        Some(())
    }

    pub(in crate::asm::isle) fn emit_mr_tile(
        &mut self,
        mr: u8,
        nrv: u8,
        is_loop: bool,
        use_k8: bool,
        next_blk: usize,
    ) -> Option<usize> {
        let (root, k_body) = (self.spec.root_region, self.spec.k_body);
        let m_end = self.r_iend_opt.map_or_else(
            || self.dim_op(self.spec.m_dim),
            |r| Some(MachineOperand::Reg(r)),
        )?;
        let k_op = self.dim_op(self.spec.k_dim)?;
        let (r_kk, r_i, r_k, r_po, r_a0, r_tmp) = (
            self.r_kk,
            self.r_i,
            self.r_k,
            self.r_pack_off,
            self.r_a0,
            self.r_tmp,
        );
        let lanes = self.arch.vec_lanes;
        let row_bytes = i64::from(nrv) * i64::from(self.arch.vec_bytes());
        let k8_bytes = row_bytes * 8;
        let p_bytes = self
            .panel_limit_override
            .unwrap_or(self.kc_limit * row_bytes);
        let (pk8_lim, pk1_lim) = (p_bytes - k8_bytes + 1, p_bytes - row_bytes + 1);
        let ck_bytes = self.const_k_strides(mr);
        let split = self.arch.split_rows(mr);
        let r_a_hi = if mr > split && ck_bytes.is_some() {
            self.r_a_hi_opt
        } else {
            None
        };
        let single_kk = matches!(self.spec.k_dim, DimRef::Const(k) if k <= self.kc_limit);
        let cn_bytes = self.const_n_stride(i64::from(mr), nrv);
        let bottom_k8 = self.arch.bottom_tested_k8;
        let skip_k1 = use_k8 && bottom_k8 && self.is_k8_exact();
        let fast_k8 = if use_k8 {
            self.const_k8_pack_limit(nrv)
        } else {
            None
        };
        let fast_k1 = if !use_k8 {
            self.const_k1_pack_limit(nrv)
        } else {
            None
        };

        let b_i_chk = self.new_block(root, false, false);
        let b_i_chk2 = if self.mc_limit_opt.is_some() {
            self.new_block(root, false, false)
        } else {
            usize::MAX
        };
        let b_c_chk = if single_kk {
            usize::MAX
        } else {
            self.new_block(k_body, false, false)
        };
        let b_c_load = if single_kk {
            usize::MAX
        } else {
            self.new_block(k_body, false, false)
        };
        let b_c_zero = self.new_block(k_body, false, false);
        let b_k_prep = self.new_block(k_body, false, false);

        let (b_k8c, b_k8g, b_k8b, b_k1c, b_k1g, b_k1b, b_store) = if fast_k8.is_some() {
            if bottom_k8 {
                let k8b = self.new_block(k_body, true, true);
                (
                    usize::MAX,
                    k8b + 1,
                    k8b,
                    usize::MAX,
                    usize::MAX,
                    usize::MAX,
                    k8b + 2,
                )
            } else {
                let g = self.new_block(k_body, false, false);
                (
                    usize::MAX,
                    g,
                    g + 2,
                    usize::MAX,
                    usize::MAX,
                    usize::MAX,
                    g + 3,
                )
            }
        } else if fast_k1.is_some() {
            let g = self.new_block(k_body, false, false);
            (
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                g,
                g + 2,
                g + 3,
            )
        } else if skip_k1 {
            let k8b = self.new_block(k_body, true, true);
            (
                k8b + 1,
                k8b + 2,
                k8b,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                k8b + 3,
            )
        } else if use_k8 {
            if bottom_k8 {
                let k8b = self.new_block(k_body, true, true);
                let k1c = k8b + 3;
                (k8b + 1, k8b + 2, k8b, k1c, k1c + 1, k1c + 3, k1c + 4)
            } else {
                let k8c = self.new_block(k_body, false, false);
                let k8g = self.new_block(k_body, false, false);
                let k1c = k8g + 3;
                (k8c, k8g, k8g + 2, k1c, k1c + 1, k1c + 3, k1c + 4)
            }
        } else {
            let k1c = self.blocks.len();
            (
                usize::MAX,
                usize::MAX,
                usize::MAX,
                k1c,
                k1c + 1,
                k1c + 3,
                k1c + 4,
            )
        };

        if mr == 1 {
            self.cbr(b_i_chk, CmpKind::Uge, r_i, m_end, next_blk);
        } else {
            self.alu_i(b_i_chk, AluKind::Add, r_tmp, r_i, i64::from(mr));
            self.cbr(b_i_chk, CmpKind::Ugt, r_tmp, m_end, next_blk);
        }

        let b_after = if let Some(mc_lim) = self.mc_limit_opt {
            let r_ii = self.r_ii_opt?;
            self.jmp(b_i_chk, b_i_chk2);
            self.mov(b_i_chk2, r_tmp, MachineOperand::Reg(r_i));
            self.alu_r(b_i_chk2, AluKind::Sub, r_tmp, r_tmp, r_ii);
            self.alu_i(b_i_chk2, AluKind::Add, r_tmp, r_tmp, i64::from(mr));
            self.cbr_i(b_i_chk2, CmpKind::Ugt, r_tmp, mc_lim, next_blk);
            b_i_chk2
        } else {
            b_i_chk
        };

        if single_kk {
            self.jmp(b_after, b_c_zero);
        } else {
            self.jmp(b_after, b_c_chk);
            self.cbr_i(b_c_chk, CmpKind::Eq, r_kk, 0, b_c_zero);
            self.jmp(b_c_chk, b_c_load);
            self.emit_c_panel_mem(b_c_load, mr, nrv, cn_bytes, false)?;
            self.jmp(b_c_load, b_k_prep);
        }

        for row in 0..mr {
            for cv in 0..nrv {
                self.f32_zero(b_c_zero, self.arch.accum_vec(row, cv, mr, nrv), lanes);
            }
        }
        self.jmp(b_c_zero, b_k_prep);

        if fast_k8.is_none() && fast_k1.is_none() {
            self.emit_k_len(b_k_prep)?;
        }
        if let Some(r_bp) = self.r_bp_off_opt {
            self.mov(b_k_prep, r_po, MachineOperand::Reg(r_bp));
        } else {
            self.alu_r(b_k_prep, AluKind::Xor, r_po, r_po, r_po);
        }
        self.alu(b_k_prep, AluKind::Mul, r_a0, r_i, k_op);
        self.alu_r(b_k_prep, AluKind::Add, r_a0, r_a0, r_kk);
        if let (Some(r_hi), Some(kb)) = (r_a_hi, ck_bytes) {
            self.alu_i(
                b_k_prep,
                AluKind::Add,
                r_hi,
                r_a0,
                i64::from(kb / 4) * i64::from(split),
            );
        }
        if self.arch.prefetch_a_in_k_prep {
            let (ab, an) = (self.spec.a_buf, self.spec.a_load_node);
            self.prefetch(b_k_prep, (ab, Some(r_a0), 64), an);
            if let (Some(r_hi), Some(kb)) = (r_a_hi, ck_bytes) {
                self.prefetch(b_k_prep, (ab, Some(r_hi), 64 + kb), an);
            }
        }

        if let Some(lim) = fast_k8 {
            self.jmp(b_k_prep, b_k8g);
            if bottom_k8 {
                for u in 0i32..8 {
                    self.emit_k_step(b_k8b, mr, nrv, u, ck_bytes, r_a_hi)?;
                }
                self.emit_k_advance(b_k8b, 8, k8_bytes, r_a_hi, false, b_k8g);
                assert_eq!(self.new_block(k_body, false, false), b_k8g);
                self.cbr_i(b_k8g, CmpKind::Ult, r_po, lim, b_k8b);
                self.jmp(b_k8g, b_store);
            } else {
                self.emit_pack_guard_and_bridge(k_body, b_k8g, lim, b_k8b, b_store);
                assert_eq!(self.new_block(k_body, true, true), b_k8b);
                for u in 0i32..8 {
                    self.emit_k_step(b_k8b, mr, nrv, u, ck_bytes, r_a_hi)?;
                }
                self.emit_k_advance(b_k8b, 8, k8_bytes, r_a_hi, false, b_k8g);
            }
        } else if let Some(lim) = fast_k1 {
            self.jmp(b_k_prep, b_k1g);
            self.emit_pack_guard_and_bridge(k_body, b_k1g, lim, b_k1b, b_store);
            assert_eq!(self.new_block(k_body, false, true), b_k1b);
            self.emit_k_step(b_k1b, mr, nrv, 0, ck_bytes, r_a_hi)?;
            self.emit_k_advance(b_k1b, 1, row_bytes, r_a_hi, false, b_k1g);
        } else {
            let k8_exit = if skip_k1 { b_store } else { b_k1c };
            if use_k8 {
                self.jmp(b_k_prep, b_k8c);
                if bottom_k8 {
                    for u in 0i32..8 {
                        self.emit_k_step(b_k8b, mr, nrv, u, ck_bytes, r_a_hi)?;
                    }
                    self.emit_k_advance(b_k8b, 8, k8_bytes, r_a_hi, true, b_k8c);
                    assert_eq!(self.new_block(k_body, false, false), b_k8c);
                    self.cbr_i(b_k8c, CmpKind::Ult, r_k, 8, k8_exit);
                    self.jmp(b_k8c, b_k8g);
                    assert_eq!(self.new_block(k_body, false, false), b_k8g);
                    self.cbr_i(b_k8g, CmpKind::Ult, r_po, pk8_lim, b_k8b);
                    self.jmp(b_k8g, k8_exit);
                } else {
                    self.cbr_i(b_k8c, CmpKind::Ult, r_k, 8, b_k1c);
                    self.jmp(b_k8c, b_k8g);
                    self.emit_pack_guard_and_bridge(k_body, b_k8g, pk8_lim, b_k8b, b_k1c);
                    assert_eq!(self.new_block(k_body, true, true), b_k8b);
                    for u in 0i32..8 {
                        self.emit_k_step(b_k8b, mr, nrv, u, ck_bytes, r_a_hi)?;
                    }
                    self.emit_k_advance(b_k8b, 8, k8_bytes, r_a_hi, true, b_k8c);
                }
            } else {
                self.jmp(b_k_prep, b_k1c);
            }
            if !skip_k1 {
                assert_eq!(self.new_block(k_body, false, false), b_k1c);
                self.cbr_i(b_k1c, CmpKind::Eq, r_k, 0, b_store);
                self.jmp(b_k1c, b_k1g);
                assert_eq!(self.new_block(k_body, false, false), b_k1g);
                self.emit_pack_guard_and_bridge(k_body, b_k1g, pk1_lim, b_k1b, b_store);
                assert_eq!(self.new_block(k_body, !bottom_k8, true), b_k1b);
                self.emit_k_step(b_k1b, mr, nrv, 0, ck_bytes, r_a_hi)?;
                self.emit_k_advance(b_k1b, 1, row_bytes, r_a_hi, true, b_k1c);
            }
        }

        assert_eq!(self.new_block(k_body, false, false), b_store);
        self.emit_c_panel_mem(b_store, mr, nrv, cn_bytes, true)?;
        self.alu_i(b_store, AluKind::Add, r_i, r_i, i64::from(mr));
        self.jmp(b_store, if is_loop { b_i_chk } else { next_blk });
        Some(b_i_chk)
    }
}
