use crate::ir::AxiomId;

/// Maps each `AxiomId` to its proved Lean 4 theorem name and formal hypothesis summary.
#[must_use]
pub const fn axiom_lean_spec(axiom: AxiomId) -> (&'static str, &'static str) {
    match axiom {
        AxiomId::BarrettUnsigned => (
            "ZeroAxioms.barrett_unsigned_div_exact",
            "d>=3, 0<=x<=max_x, m*d>=2^s, (max_x/d)*(m*d-2^s)+(d-1)*m < 2^s",
        ),
        AxiomId::BarrettSigned => (
            "ZeroAxioms.barrett_signed_tdiv_exact",
            "d>=3, |x|<=max_abs, m*d>=2^s, (max_abs/d)*(m*d-2^s)+(d-1)*m < 2^s",
        ),
        AxiomId::MersenneRem => (
            "ZeroAxioms.mersenne_reduce_exact",
            "2<=k<=63, M=2^k-1, 0<=x < 2^(2k)-1",
        ),
        AxiomId::CrtMeet => (
            "ZeroAxioms.crt_meet_iff",
            "0<m1, 0<m2, g=gcd(m1,m2), g|(r2-r1)",
        ),
        AxiomId::AddZero => ("ZeroAxioms.bv64_add_zero", "x + 0 = x"),
        AxiomId::SubZero => ("ZeroAxioms.bv64_sub_zero", "x - 0 = x"),
        AxiomId::SubSelf => ("ZeroAxioms.bv64_sub_self", "x - x = 0"),
        AxiomId::MulOne => ("ZeroAxioms.bv64_mul_one", "x * 1 = x"),
        AxiomId::MulZero => ("ZeroAxioms.bv64_mul_zero", "x * 0 = 0"),
        AxiomId::MulPow2 => ("ZeroAxioms.bv64_mul_pow2", "x * 2^k = x << k"),
        AxiomId::MulSmallConstShiftAdd => (
            "ZeroAxioms.bv64_mul_small_const_shift_add",
            "c in {3, 5, 7, 9} => x*3=(x<<1)+x, x*5=(x<<2)+x, x*7=(x<<3)-x, x*9=(x<<3)+x",
        ),
        AxiomId::DivPow2 => ("ZeroAxioms.bv64_div_pow2", "0<=x, x / 2^k = x >>> k"),
        AxiomId::RemPow2 => ("ZeroAxioms.bv64_rem_pow2", "0<=x, x % 2^k = x & (2^k - 1)"),
        AxiomId::ShiftZero => ("ZeroAxioms.bv64_shl_zero", "x << 0 = x / x >>> 0 = x"),
        AxiomId::ShiftCoalesce => (
            "ZeroAxioms.bv64_shift_coalesce_shl",
            "a+b < width => (x << a) << b = x << (a+b)",
        ),
        AxiomId::ShiftMask => (
            "ZeroAxioms.bv64_shift_mask_range",
            "((x >>> k) & (2^w - 1)) < 2^w",
        ),
        AxiomId::ShiftMaskAlign => (
            "ZeroAxioms.bv64_shift_mask_align_shl_ushr",
            "(x >>> k) << k = x & (!0 << k)",
        ),
        AxiomId::MaskRedundant => (
            "ZeroAxioms.bv64_mask_redundant",
            "0 <= x < 2^k => x & (2^k - 1) = x",
        ),
        AxiomId::XorSelf => ("ZeroAxioms.bv64_xor_self", "x ^ x = 0"),
        AxiomId::SelectConst => (
            "ZeroAxioms.select_const_true",
            "cond const bool => select(cond, t, f) = t | f",
        ),
        AxiomId::VpackusdwSafe => (
            "ZeroAxioms.vpackusdw_u16_exact",
            "0 <= x <= 65535 => min(max(x, 0), 65535) = x % 65536",
        ),
        AxiomId::VpackuswbSafe => (
            "ZeroAxioms.vpackuswb_u8_exact",
            "0 <= x <= 255 => min(max(x, 0), 255) = x % 256",
        ),
        AxiomId::StoreForward => (
            "ZeroAxioms.store_forward_same_addr",
            "matching addr with no intervening write to buf",
        ),
        AxiomId::DeadBranch => (
            "ZeroAxioms.select_const_true",
            "Gamma predicate proven constant",
        ),
        AxiomId::CseIdentical => ("ZeroAxioms.cse_identical", "x = x"),
        AxiomId::FmaFuse => ("ZeroAxioms.int_fma_exact", "a * b + c = fma(a, b, c)"),
        AxiomId::BoundsElim => (
            "ZeroAxioms.dbm_oob_discharge",
            "0 <= idx and idx - len <= -1 => 0 <= idx < len",
        ),
        AxiomId::PaethAbsDiff => (
            "ZeroAxioms.int_max_neg_eq_abs",
            "0 <= a,b,c <= 255 => paeth(a,b,c) in [0, 255]",
        ),
        AxiomId::ZigzagEncode => (
            "ZeroAxioms.bv64_zigzag_roundtrip",
            "-128 <= err <= 127 => 0 <= zigzag(err) <= 255",
        ),
        AxiomId::DbmTriangle => (
            "ZeroAxioms.dbm_triangle",
            "u - v <= c1 and v - w <= c2 => u - w <= c1 + c2",
        ),
        AxiomId::DbmOobDischarge => (
            "ZeroAxioms.dbm_oob_discharge",
            "0 <= idx and idx - len <= -k => 0 <= idx + i < len",
        ),
        AxiomId::PureGammaToSelect => (
            "ZeroAxioms.pure_gamma_to_select_sound",
            "0 <= pred => two-branch pure Gamma equals Select(pred, t_val, f_val)",
        ),
        AxiomId::SelectBoolIdentity => (
            "ZeroAxioms.select_bool_id_sound",
            "Select(Cmp(k,a,b),1,0)=Cmp(k,a,b) / Select(Cmp(k,a,b),0,1)=Cmp(k.negate(),a,b)",
        ),
        AxiomId::ConstTripThetaUnroll => (
            "ZeroAxioms.theta_const_unroll_sound",
            "init=0, step=+1, exit next<N, N in {4,8,16,32} => N-fold unroll",
        ),
        AxiomId::HostEffectBarrier => (
            "ZeroAxioms.host_effect_barrier_sound",
            "HostEffect preserves immutable SSA facts and forbids reordering memory ops across MemToken barrier",
        ),
        AxiomId::StripMineLoop => (
            "ZeroAxioms.strip_mine_theta_sound",
            "0 < N, 0 < k => N/k vector iterations of stride k + N%k scalar epilogue",
        ),
        AxiomId::ColdPathSpill => (
            "ZeroTcbSpec.cold_spill_slot_sound",
            "slot*8+8 <= frame_bytes, frame_bytes % 16 == 0, hot_spills == 0, non-aliasing",
        ),
        AxiomId::IsleBasisRule => (
            "ZeroAxioms.isle_basis_cost_sound",
            "minimum-cost equivalent ISLE basis rule preserves BitVec semantics",
        ),
        AxiomId::DisjointSliceCommute => (
            "ZeroAxioms.disjoint_mem_slice_commute_sound",
            "non-HostIo MemSliceTokens with ReadOnly/ReadOnly or disjoint alias_group commute",
        ),
        AxiomId::PureDagInline => (
            "ZeroAxioms.pure_dag_inline_sound",
            "acyclic pure callee region splice with disjoint caller buffers preserves RVSDG semantics",
        ),
    }
}
