//! Shared `SgemmCore` B-packing (`emit_pack_b_2col`) and N-tail lowering (`emit_tail_j_panel`).

use crate::ir::{AluKind, CmpKind, MachineOperand, PhysReg};

use super::{SCRATCH_BUF, SgemmCore};

impl SgemmCore<'_> {
    pub(in crate::asm::isle) fn emit_pack_b_2col(
        &mut self,
        entry_blk: usize,
        done_blk: usize,
    ) -> Option<()> {
        let k_body = self.spec.k_body;
        let n_op = self.dim_op(self.spec.n_dim)?;
        let k_op = self.dim_op(self.spec.k_dim)?;
        let b_nt = self.spec.b_transposed;
        let (b_buf, b_node) = (self.spec.b_buf, self.spec.b_load_node);
        let (r_j, r_kk, r_k, r_po, r_b, r_tmp) = (
            self.r_j,
            self.r_kk,
            self.r_k,
            self.r_pack_off,
            self.r_a0,
            self.r_tmp,
        );
        let (lanes, vb) = (self.arch.vec_lanes, self.arch.vec_bytes());
        let nr_cols = usize::from(lanes) * 2;
        let row_bytes = i64::from(vb) * 2;
        let k8_bytes = row_bytes * 8;
        let pk8_lim = self.kc_limit * row_bytes - k8_bytes + 1;
        let pk1_lim = self.kc_limit * row_bytes - row_bytes + 1;
        let (v0, v1) = (
            PhysReg::vec(self.arch.v_b_base),
            PhysReg::vec(self.arch.v_b_base + 1),
        );
        let vs = [
            v0,
            v1,
            PhysReg::vec(self.arch.v_a0),
            PhysReg::vec(self.arch.v_a1),
        ];
        let cn_stride = if b_nt {
            None
        } else {
            self.const_n_stride(8, 2)
        };
        let fast_k8 = self.const_k8_pack_limit(2);

        if fast_k8.is_none() {
            self.emit_k_len(entry_blk)?;
        }
        self.alu_r(entry_blk, AluKind::Xor, r_po, r_po, r_po);
        if b_nt {
            self.alu(entry_blk, AluKind::Mul, r_b, r_j, k_op);
            self.alu_r(entry_blk, AluKind::Add, r_b, r_b, r_kk);
        } else {
            self.alu(entry_blk, AluKind::Mul, r_b, r_kk, n_op);
            self.alu_r(entry_blk, AluKind::Add, r_b, r_b, r_j);
        }

        let emit_k8 = |ctx: &mut Self, blk: usize, dec_k: bool| -> Option<()> {
            if b_nt {
                ctx.mov(blk, r_tmp, MachineOperand::Reg(r_b));
                for col in 0..nr_cols {
                    if (col & 3) == 0 {
                        ctx.prefetch(blk, (b_buf, Some(r_b), 64), b_node);
                    }
                    let col_off = (col as i32) * 4;
                    for half in [0i32, 4] {
                        for u in 0i32..4 {
                            ctx.f32_ld(blk, vs[u as usize], (b_buf, r_b, (half + u) * 4), 1, b_node);
                        }
                        for u in 0i32..4 {
                            ctx.f32_st(
                                blk,
                                (SCRATCH_BUF, r_po, (half + u) * (row_bytes as i32) + col_off),
                                vs[u as usize],
                                1,
                                b_node,
                            );
                        }
                    }
                    if col + 1 < nr_cols {
                        ctx.alu(blk, AluKind::Add, r_b, r_b, k_op);
                    }
                }
                ctx.alu_i(blk, AluKind::Add, r_tmp, r_tmp, 8);
                ctx.mov(blk, r_b, MachineOperand::Reg(r_tmp));
            } else if let Some(sb) = cn_stride {
                ctx.prefetch(blk, (b_buf, Some(r_b), sb.saturating_mul(8)), b_node);
                for u in 0i32..8 {
                    let (bd, sd) = (u * sb, u * (row_bytes as i32));
                    ctx.f32_ld(blk, v0, (b_buf, r_b, bd), lanes, b_node);
                    ctx.f32_ld(blk, v1, (b_buf, r_b, bd + vb), lanes, b_node);
                    ctx.f32_st(blk, (SCRATCH_BUF, r_po, sd), v0, lanes, b_node);
                    ctx.f32_st(blk, (SCRATCH_BUF, r_po, sd + vb), v1, lanes, b_node);
                }
                let MachineOperand::Imm(nv) = n_op else {
                    return None;
                };
                ctx.alu_i(blk, AluKind::Add, r_b, r_b, nv * 8);
            } else {
                for u in 0i32..8 {
                    let sd = u * (row_bytes as i32);
                    ctx.f32_ld(blk, v0, (b_buf, r_b, 0), lanes, b_node);
                    ctx.f32_ld(blk, v1, (b_buf, r_b, vb), lanes, b_node);
                    ctx.f32_st(blk, (SCRATCH_BUF, r_po, sd), v0, lanes, b_node);
                    ctx.f32_st(blk, (SCRATCH_BUF, r_po, sd + vb), v1, lanes, b_node);
                    ctx.alu(blk, AluKind::Add, r_b, r_b, n_op);
                }
            }
            ctx.alu_i(blk, AluKind::Add, r_po, r_po, k8_bytes);
            if dec_k {
                ctx.alu_i(blk, AluKind::Sub, r_k, r_k, 8);
            }
            Some(())
        };

        if let Some(lim) = fast_k8 {
            let b_g = self.new_block(k_body, false, false);
            let b_b = b_g + 2;
            self.jmp(entry_blk, b_g);
            self.emit_pack_guard_and_bridge(k_body, b_g, lim, b_b, done_blk);
            assert_eq!(self.new_block(k_body, true, true), b_b);
            emit_k8(self, b_b, false)?;
            self.jmp(b_b, b_g);
            return Some(());
        }

        let b_k8c = self.new_block(k_body, false, false);
        let b_k8g = self.new_block(k_body, false, false);
        let b_k8b = b_k8g + 2;
        let b_k1c = b_k8b + 1;
        let b_k1g = b_k1c + 1;
        let b_k1b = b_k1g + 2;

        self.jmp(entry_blk, b_k8c);
        self.cbr_i(b_k8c, CmpKind::Ult, r_k, 8, b_k1c);
        self.jmp(b_k8c, b_k8g);
        self.emit_pack_guard_and_bridge(k_body, b_k8g, pk8_lim, b_k8b, b_k1c);
        assert_eq!(self.new_block(k_body, true, true), b_k8b);
        emit_k8(self, b_k8b, true)?;
        self.jmp(b_k8b, b_k8c);

        assert_eq!(self.new_block(k_body, false, false), b_k1c);
        self.cbr_i(b_k1c, CmpKind::Eq, r_k, 0, done_blk);
        self.jmp(b_k1c, b_k1g);
        assert_eq!(self.new_block(k_body, false, false), b_k1g);
        self.emit_pack_guard_and_bridge(k_body, b_k1g, pk1_lim, b_k1b, done_blk);
        assert_eq!(self.new_block(k_body, true, true), b_k1b);

        if b_nt {
            self.mov(b_k1b, r_tmp, MachineOperand::Reg(r_b));
            for col in 0..nr_cols {
                self.f32_ld(b_k1b, v0, (b_buf, r_b, 0), 1, b_node);
                self.f32_st(b_k1b, (SCRATCH_BUF, r_po, (col as i32) * 4), v0, 1, b_node);
                if col + 1 < nr_cols {
                    self.alu(b_k1b, AluKind::Add, r_b, r_b, k_op);
                }
            }
            self.alu_i(b_k1b, AluKind::Add, r_tmp, r_tmp, 1);
            self.mov(b_k1b, r_b, MachineOperand::Reg(r_tmp));
        } else {
            self.f32_ld(b_k1b, v0, (b_buf, r_b, 0), lanes, b_node);
            self.f32_ld(b_k1b, v1, (b_buf, r_b, vb), lanes, b_node);
            self.f32_st(b_k1b, (SCRATCH_BUF, r_po, 0), v0, lanes, b_node);
            self.f32_st(b_k1b, (SCRATCH_BUF, r_po, vb), v1, lanes, b_node);
            self.alu(b_k1b, AluKind::Add, r_b, r_b, n_op);
        }
        self.alu_i(b_k1b, AluKind::Add, r_po, r_po, row_bytes);
        self.alu_i(b_k1b, AluKind::Sub, r_k, r_k, 1);
        self.jmp(b_k1b, b_k1c);
        Some(())
    }

    pub(in crate::asm::isle) fn emit_tail_j_panel(
        &mut self,
        nr: u8,
        next_outer: usize,
    ) -> Option<usize> {
        let (root, k_body) = (self.spec.root_region, self.spec.k_body);
        let (m_op, n_op, k_op) = (
            self.dim_op(self.spec.m_dim)?,
            self.dim_op(self.spec.n_dim)?,
            self.dim_op(self.spec.k_dim)?,
        );
        let (a_buf, b_buf, c_buf) = (self.spec.a_buf, self.spec.b_buf, self.spec.c_buf);
        let (r_j, r_kk, r_i, r_k, r_a, r_b, r_tmp) = (
            self.r_j,
            self.r_kk,
            self.r_i,
            self.r_k,
            self.r_a0,
            self.r_pack_off,
            self.r_tmp,
        );
        let (v_c, v_b, v_a) = (
            PhysReg::vec(0),
            PhysReg::vec(self.arch.v_b_base),
            PhysReg::vec(self.arch.v_a0),
        );
        let fma_lanes = if self.arch.scalar_as_vec { 8 } else { nr };

        let b_j_chk = self.new_block(root, false, false);
        let b_kk_init = self.new_block(root, false, false);
        let b_kk_hdr = self.new_block(root, false, false);
        let b_i_chk = self.new_block(root, false, false);
        let b_c_chk = self.new_block(k_body, false, false);
        let b_c_load = self.new_block(k_body, false, false);
        let b_c_zero = self.new_block(k_body, false, false);
        let b_k_prep = self.new_block(k_body, false, false);
        let b_k_chk = self.new_block(k_body, false, false);
        let b_k_body = self.new_block(k_body, false, true);
        let b_store = self.new_block(k_body, false, false);
        let b_kk_next = self.new_block(root, false, false);
        let b_j_next = self.new_block(root, false, false);

        if nr > 1 {
            self.alu_i(b_j_chk, AluKind::Add, r_tmp, r_j, i64::from(nr));
            self.cbr(b_j_chk, CmpKind::Ugt, r_tmp, n_op, next_outer);
        } else {
            self.cbr(b_j_chk, CmpKind::Uge, r_j, n_op, next_outer);
        }
        self.jmp(b_j_chk, b_kk_init);
        self.mov_i(b_kk_init, r_kk, 0);
        self.jmp(b_kk_init, b_kk_hdr);
        self.mov_i(b_kk_hdr, r_i, 0);
        self.jmp(b_kk_hdr, b_i_chk);

        self.cbr(b_i_chk, CmpKind::Uge, r_i, m_op, b_kk_next);
        self.jmp(b_i_chk, b_c_chk);
        self.cbr_i(b_c_chk, CmpKind::Eq, r_kk, 0, b_c_zero);
        self.jmp(b_c_chk, b_c_load);

        self.alu(b_c_load, AluKind::Mul, r_tmp, r_i, n_op);
        self.alu_r(b_c_load, AluKind::Add, r_tmp, r_tmp, r_j);
        self.f32_ld(b_c_load, v_c, (c_buf, r_tmp, 0), nr, self.spec.c_store_node);
        self.jmp(b_c_load, b_k_prep);

        self.f32_zero(b_c_zero, v_c, nr);
        self.jmp(b_c_zero, b_k_prep);

        self.emit_k_len(b_k_prep)?;
        self.alu(b_k_prep, AluKind::Mul, r_a, r_i, k_op);
        self.alu_r(b_k_prep, AluKind::Add, r_a, r_a, r_kk);
        if self.spec.b_transposed {
            self.alu(b_k_prep, AluKind::Mul, r_b, r_j, k_op);
            self.alu_r(b_k_prep, AluKind::Add, r_b, r_b, r_kk);
        } else {
            self.alu(b_k_prep, AluKind::Mul, r_b, r_kk, n_op);
            self.alu_r(b_k_prep, AluKind::Add, r_b, r_b, r_j);
        }
        self.jmp(b_k_prep, b_k_chk);

        self.cbr_i(b_k_chk, CmpKind::Eq, r_k, 0, b_store);
        self.jmp(b_k_chk, b_k_body);

        if nr == 1 && self.arch.bottom_tested_k8 {
            self.f32_ld(b_k_body, v_a, (a_buf, r_a, 0), 1, self.spec.a_load_node);
            self.f32_ld(b_k_body, v_b, (b_buf, r_b, 0), 1, self.spec.b_load_node);
        } else {
            self.f32_ld(b_k_body, v_b, (b_buf, r_b, 0), nr, self.spec.b_load_node);
            self.f32_bcast(
                b_k_body,
                v_a,
                (a_buf, r_a, 0),
                fma_lanes,
                self.spec.a_load_node,
            );
        }
        self.f32_fma(b_k_body, [v_c, v_a, v_b], fma_lanes, self.spec.fma_node);
        self.alu_i(b_k_body, AluKind::Add, r_a, r_a, 1);
        if self.spec.b_transposed {
            self.alu_i(b_k_body, AluKind::Add, r_b, r_b, 1);
        } else {
            self.alu(b_k_body, AluKind::Add, r_b, r_b, n_op);
        }
        self.alu_i(b_k_body, AluKind::Sub, r_k, r_k, 1);
        self.cbr_i(b_k_body, CmpKind::Ugt, r_k, 0, b_k_body);
        self.jmp(b_k_body, b_store);

        self.alu(b_store, AluKind::Mul, r_tmp, r_i, n_op);
        self.alu_r(b_store, AluKind::Add, r_tmp, r_tmp, r_j);
        self.f32_st(b_store, (c_buf, r_tmp, 0), v_c, nr, self.spec.c_store_node);
        self.alu_i(b_store, AluKind::Add, r_i, r_i, 1);
        self.jmp(b_store, b_i_chk);

        self.alu_i(b_kk_next, AluKind::Add, r_kk, r_kk, self.kc_limit);
        self.cbr(b_kk_next, CmpKind::Ult, r_kk, k_op, b_kk_hdr);
        self.jmp(b_kk_next, b_j_next);

        self.alu_i(b_j_next, AluKind::Add, r_j, r_j, i64::from(nr));
        self.jmp(b_j_next, b_j_chk);
        Some(b_j_chk)
    }
}
