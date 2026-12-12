/-
  ZeroAxioms.lean -- Init-only Lean 4.36.0 machine-checked proofs for the
  `zero` compiler and verifier rewrite axioms and safety discharge rules.

  Constraints:
  - Zero external packages (Lean 4 Init only).
  - Pure constructive/standard proofs only: zero proof placeholders, zero custom
    postulates, and zero kernel-reduction shortcuts.
  - Pure 7-bit ASCII, standard compiler and formal-verification terminology.

  Theorem families:
  1. Unsigned and Signed Barrett Division Exactness (`BarrettUnsigned`, `BarrettSigned`)
  2. Compare-Free Mersenne Modular Reduction (`MersenneRem`, `MersenneDiv`)
  3. Extended-GCD CRT Meet Soundness and Infeasibility (`CrtMeet`)
  4. Difference-Bound Matrix (DBM) Transitivity and Bounds Discharge (`BoundsElim`)
  5. Unsigned Saturating Pack Non-Saturation Equivalence (`VpackusdwSafe`, `VpackuswbSafe`)
  6. Algebraic and BitVec 64 Identities (`AddZero`, `SubSelf`, `MulPow2`, `DivPow2`,
     `RemPow2`, `XorSelf`, `ShiftCoalesce`, `ShiftMaskAlign`, `MaskRedundant`,
     `SelectConst`, `PaethAbsDiff`, `ZigzagEncode`)
  7. Affine Proof-Token Guard Dominance (`guarded_load_total`,
     `guard_dominance_hoist_safe`, `hoist_above_guard_unsound`)
  8. Pure Gamma If-Conversion, Select Boolean Identities, and Counted Theta
     Unrolling (`pure_gamma_to_select_sound`, `select_bool_id_sound`,
     `theta_const_unroll_sound`)
  9. HostEffect Barrier Soundness (`host_effect_barrier_sound`)
  10. Strip-Mined Counted Theta Loop Soundness (`strip_mine_theta_sound`)
  11. Declarative ISLE Cost-Modeled Basis Soundness (`isle_basis_cost_sound`)
  12. Algebraic & Signed-Division Theorems (`barrett_signed_branchless_eq_tdiv`,
      `bv64_mul_small_const_shift_add`, `audit_fast_identity_sound`,
      `sgemm_tile_bounds_safe`)
  13. Carrier, Host-Barrier & Buffer Soundness (`u64_i128_carrier_sound`,
      `u64_signed_i64_wrap_unsound`, `host_effect_top_galois_sound`,
      `const_zero_default_unsound`, `sgemm_f32_float_tier_non_bitexact`)
-/

namespace ZeroAxioms

-- ============================================================================
-- 1. Unsigned and Signed Barrett Division Exactness
-- ============================================================================

/-- Universal unsigned Barrett division exactness over `Nat`.
    For any divisor `d >= 3`, upper bound `max_x`, and `(m, s)` satisfying
    `2^s <= m * d` and `(max_x / d) * (m * d - 2^s) + (d - 1) * m < 2^s`,
    `(x * m) / 2^s = x / d` holds for ALL `x <= max_x`. -/
theorem barrett_unsigned_div_exact
    (x max_x d m s : Nat)
    (hd : 3 <= d)
    (hx : x <= max_x)
    (hm_lo : 2 ^ s <= m * d)
    (h_err : (max_x / d) * (m * d - 2 ^ s) + (d - 1) * m < 2 ^ s) :
    (x * m) / 2 ^ s = x / d := by
  have hd_pos : 0 < d := Nat.lt_of_lt_of_le (by decide : 0 < 3) hd
  have h2s_pos : 0 < 2 ^ s := Nat.pow_pos (by decide : 0 < 2)
  have hq_le : x / d <= max_x / d := Nat.div_le_div_right hx
  have hr_lt : x % d < d := Nat.mod_lt x hd_pos
  have hr_le : x % d <= d - 1 := Nat.le_pred_of_lt hr_lt
  have h_decomp : d * (x / d) + x % d = x := Nat.div_add_mod x d
  have h_md : (x / d) * (m * d) = (x / d) * (2 ^ s + (m * d - 2 ^ s)) := by
    congr 1
    omega
  have h_xm : x * m = 2 ^ s * (x / d) + ((x / d) * (m * d - 2 ^ s) + (x % d) * m) := by
    calc
      x * m = (d * (x / d) + x % d) * m := by rw [h_decomp]
      _ = (x / d) * (m * d) + (x % d) * m := by
        rw [Nat.add_mul, Nat.mul_comm d (x / d), Nat.mul_assoc, Nat.mul_comm d m]
      _ = (x / d) * (2 ^ s + (m * d - 2 ^ s)) + (x % d) * m := by rw [h_md]
      _ = 2 ^ s * (x / d) + ((x / d) * (m * d - 2 ^ s) + (x % d) * m) := by
        rw [Nat.mul_add, Nat.mul_comm (x / d) (2 ^ s), Nat.add_assoc]
  have h_rem_bound : (x / d) * (m * d - 2 ^ s) + (x % d) * m < 2 ^ s := by
    have h1 : (x / d) * (m * d - 2 ^ s) <= (max_x / d) * (m * d - 2 ^ s) :=
      Nat.mul_le_mul_right _ hq_le
    have h2 : (x % d) * m <= (d - 1) * m :=
      Nat.mul_le_mul_right _ hr_le
    omega
  rw [h_xm, Nat.mul_add_div h2s_pos]
  have h_zero : ((x / d) * (m * d - 2 ^ s) + (x % d) * m) / 2 ^ s = 0 :=
    Nat.div_eq_of_lt h_rem_bound
  omega

/-- Exact remainder reconstruction from Barrett quotient. -/
theorem barrett_unsigned_rem_exact
    (x max_x d m s : Nat)
    (hd : 3 <= d)
    (hx : x <= max_x)
    (hm_lo : 2 ^ s <= m * d)
    (h_err : (max_x / d) * (m * d - 2 ^ s) + (d - 1) * m < 2 ^ s) :
    x - ((x * m) / 2 ^ s) * d = x % d := by
  have hq : (x * m) / 2 ^ s = x / d :=
    barrett_unsigned_div_exact x max_x d m s hd hx hm_lo h_err
  rw [hq]
  have h_decomp : d * (x / d) + x % d = x := Nat.div_add_mod x d
  rw [Nat.mul_comm (x / d) d]
  omega

/-- Signed `Int.tdiv` reduction via magnitude symmetry for positive `d >= 3`.
    When `x.natAbs <= max_abs` and `(m, s)` satisfies the Barrett bound for `max_abs`,
    multiplying `x.natAbs` by `m`, shifting by `2^s`, and restoring the sign of `x`
    equals `x.tdiv (d : Int)`. -/
def barrettSignedTdiv (x : Int) (m s : Nat) : Int :=
  if 0 <= x then
    Int.ofNat ((x.natAbs * m) / 2 ^ s)
  else
    -(Int.ofNat ((x.natAbs * m) / 2 ^ s))

theorem barrett_signed_tdiv_exact
    (x : Int) (max_abs d m s : Nat)
    (hd : 3 <= d)
    (hx : x.natAbs <= max_abs)
    (hm_lo : 2 ^ s <= m * d)
    (h_err : (max_abs / d) * (m * d - 2 ^ s) + (d - 1) * m < 2 ^ s) :
    barrettSignedTdiv x m s = x.tdiv (Int.ofNat d) := by
  have hq : (x.natAbs * m) / 2 ^ s = x.natAbs / d :=
    barrett_unsigned_div_exact x.natAbs max_abs d m s hd hx hm_lo h_err
  unfold barrettSignedTdiv
  rw [hq]
  cases x with
  | ofNat n =>
    simp [Int.tdiv]
  | negSucc n =>
    have hneg : Not (0 <= Int.negSucc n) := by omega
    simp [hneg, Int.tdiv]

-- ============================================================================
-- 2. Compare-Free Mersenne Modular Reduction
-- ============================================================================

/-- One Mersenne fold `(x / 2^k + x % 2^k)` preserves congruence modulo `M = 2^k - 1`. -/
theorem mersenne_fold_mod (x k : Nat) (hk : 2 <= k) :
    (x / 2 ^ k + x % 2 ^ k) % (2 ^ k - 1) = x % (2 ^ k - 1) := by
  have h2k_ge : 4 <= 2 ^ k := by
    have hpow : 2 ^ 2 <= 2 ^ k := Nat.pow_le_pow_right (by decide : 0 < 2) hk
    simpa using hpow
  have h_decomp : 2 ^ k * (x / 2 ^ k) + x % 2 ^ k = x := Nat.div_add_mod x (2 ^ k)
  have h_split : 2 ^ k * (x / 2 ^ k) = ((2 ^ k - 1) + 1) * (x / 2 ^ k) := by
    congr 1
    omega
  have h_eq : (x / 2 ^ k + x % 2 ^ k) + (2 ^ k - 1) * (x / 2 ^ k) = x := by
    calc
      (x / 2 ^ k + x % 2 ^ k) + (2 ^ k - 1) * (x / 2 ^ k)
        = (2 ^ k - 1) * (x / 2 ^ k) + (x / 2 ^ k) + x % 2 ^ k := by omega
      _ = ((2 ^ k - 1) + 1) * (x / 2 ^ k) + x % 2 ^ k := by
        rw [Nat.add_mul, Nat.one_mul]
      _ = 2 ^ k * (x / 2 ^ k) + x % 2 ^ k := by rw [<- h_split]
      _ = x := h_decomp
  have h_mod := Nat.add_mul_mod_self_left (x / 2 ^ k + x % 2 ^ k) (2 ^ k - 1) (x / 2 ^ k)
  rw [h_eq] at h_mod
  exact h_mod.symm

/-- For `x < 2^(2k) - 1`, one Mersenne fold lands strictly below `2 * (2^k - 1)`. -/
theorem mersenne_fold_lt_two_m (x k : Nat) (hk : 2 <= k)
    (hx : x < 2 ^ (2 * k) - 1) :
    x / 2 ^ k + x % 2 ^ k < 2 * (2 ^ k - 1) := by
  have h2k_ge : 4 <= 2 ^ k := by
    have hpow : 2 ^ 2 <= 2 ^ k := Nat.pow_le_pow_right (by decide : 0 < 2) hk
    simpa using hpow
  have h2k_pos : 0 < 2 ^ k := by omega
  have hpow2 : 2 ^ (2 * k) = 2 ^ k * 2 ^ k := by
    rw [Nat.two_mul, Nat.pow_add]
  have h_decomp : 2 ^ k * (x / 2 ^ k) + x % 2 ^ k = x := Nat.div_add_mod x (2 ^ k)
  have h_rem_lt : x % 2 ^ k < 2 ^ k := Nat.mod_lt x h2k_pos
  by_cases hq : x / 2 ^ k < 2 ^ k - 1
  . omega
  . have hq_ge : 2 ^ k - 1 <= x / 2 ^ k := Nat.le_of_not_lt hq
    have hx_bound : 2 ^ k * (x / 2 ^ k) + x % 2 ^ k < 2 ^ k * 2 ^ k - 1 := by
      rw [h_decomp, <- hpow2]
      exact hx
    have h_low : 2 ^ k * (2 ^ k - 1) <= 2 ^ k * (x / 2 ^ k) :=
      Nat.mul_le_mul_left (2 ^ k) hq_ge
    have h_prod : 2 ^ k * (2 ^ k - 1) = 2 ^ k * 2 ^ k - 2 ^ k := by
      rw [Nat.mul_sub_left_distrib, Nat.mul_one]
    have hq_le : x / 2 ^ k <= 2 ^ k - 1 := by
      have h_mul_lt : 2 ^ k * (x / 2 ^ k) < 2 ^ k * 2 ^ k := by omega
      have hq_lt : x / 2 ^ k < 2 ^ k := Nat.lt_of_mul_lt_mul_left h_mul_lt
      omega
    have hq_eq : x / 2 ^ k = 2 ^ k - 1 := Nat.le_antisymm hq_le hq_ge
    rw [hq_eq] at hx_bound
    omega

/-- Compare-free Mersenne normalization: for any `s < 2 * (2^k - 1)`,
    `(s + (s + 1) / 2^k) % 2^k = s % (2^k - 1)`. -/
theorem mersenne_compare_free_step (s k : Nat) (hk : 2 <= k)
    (hs : s < 2 * (2 ^ k - 1)) :
    (s + (s + 1) / 2 ^ k) % 2 ^ k = s % (2 ^ k - 1) := by
  have h2k_ge : 4 <= 2 ^ k := by
    have hpow : 2 ^ 2 <= 2 ^ k := Nat.pow_le_pow_right (by decide : 0 < 2) hk
    simpa using hpow
  have h2k_pos : 0 < 2 ^ k := by omega
  by_cases h_lt : s < 2 ^ k - 1
  . have h_s1 : s + 1 < 2 ^ k := by omega
    have h_div0 : (s + 1) / 2 ^ k = 0 := Nat.div_eq_of_lt h_s1
    rw [h_div0, Nat.add_zero]
    rw [Nat.mod_eq_of_lt (by omega : s < 2 ^ k), Nat.mod_eq_of_lt h_lt]
  . have h_ge : 2 ^ k - 1 <= s := Nat.le_of_not_lt h_lt
    have h_div1 : (s + 1) / 2 ^ k = 1 := by
      have h_eq : s + 1 = 2 ^ k * 1 + (s + 1 - 2 ^ k) := by omega
      rw [h_eq, Nat.mul_add_div h2k_pos]
      have h_rem0 : (s + 1 - 2 ^ k) / 2 ^ k = 0 := Nat.div_eq_of_lt (by omega)
      omega
    rw [h_div1]
    have h_mod_lhs : (s + 1) % 2 ^ k = s + 1 - 2 ^ k := by
      have h_eq : (s + 1 - 2 ^ k) + 2 ^ k * 1 = s + 1 := by omega
      have h_lt2k : s + 1 - 2 ^ k < 2 ^ k := by omega
      have h_m := Nat.add_mul_mod_self_left (s + 1 - 2 ^ k) (2 ^ k) 1
      rw [h_eq, Nat.mod_eq_of_lt h_lt2k] at h_m
      exact h_m
    have h_mod_rhs : s % (2 ^ k - 1) = s - (2 ^ k - 1) := by
      have h_eq : (s - (2 ^ k - 1)) + (2 ^ k - 1) * 1 = s := by omega
      have h_ltm : s - (2 ^ k - 1) < 2 ^ k - 1 := by omega
      have h_m := Nat.add_mul_mod_self_left (s - (2 ^ k - 1)) (2 ^ k - 1) 1
      rw [h_eq, Nat.mod_eq_of_lt h_ltm] at h_m
      exact h_m
    rw [h_mod_lhs, h_mod_rhs]
    omega

/-- End-to-end compare-free Mersenne `% (2^k - 1)` exactness for `x < 2^(2k) - 1`. -/
theorem mersenne_reduce_exact (x k : Nat) (hk : 2 <= k)
    (hx : x < 2 ^ (2 * k) - 1) :
    let s := x / 2 ^ k + x % 2 ^ k
    (s + (s + 1) / 2 ^ k) % 2 ^ k = x % (2 ^ k - 1) := by
  intro s
  have hs : s < 2 * (2 ^ k - 1) := mersenne_fold_lt_two_m x k hk hx
  rw [mersenne_compare_free_step s k hk hs, mersenne_fold_mod x k hk]

/-- End-to-end compare-free Mersenne quotient `/ (2^k - 1)` exactness for `x < 2^(2k) - 1`. -/
theorem mersenne_div_exact (x k : Nat) (hk : 2 <= k)
    (hx : x < 2 ^ (2 * k) - 1) :
    let s := x / 2 ^ k + x % 2 ^ k
    x / 2 ^ k + (s + 1) / 2 ^ k = x / (2 ^ k - 1) := by
  intro s
  have h2k_ge : 4 <= 2 ^ k := by
    have hpow : 2 ^ 2 <= 2 ^ k := Nat.pow_le_pow_right (by decide : 0 < 2) hk
    simpa using hpow
  have h2k_pos : 0 < 2 ^ k := by omega
  have hm_pos : 0 < 2 ^ k - 1 := by omega
  have hs : s < 2 * (2 ^ k - 1) := mersenne_fold_lt_two_m x k hk hx
  have h_decomp : 2 ^ k * (x / 2 ^ k) + x % 2 ^ k = x := Nat.div_add_mod x (2 ^ k)
  have h_split : 2 ^ k * (x / 2 ^ k) = ((2 ^ k - 1) + 1) * (x / 2 ^ k) := by
    congr 1
    omega
  have hx_m : (2 ^ k - 1) * (x / 2 ^ k) + s = x := by
    calc
      (2 ^ k - 1) * (x / 2 ^ k) + s
        = ((2 ^ k - 1) + 1) * (x / 2 ^ k) + x % 2 ^ k := by
            rw [Nat.add_mul, Nat.one_mul, Nat.add_assoc]
      _ = 2 ^ k * (x / 2 ^ k) + x % 2 ^ k := by rw [<- h_split]
      _ = x := h_decomp
  by_cases h_lt : s < 2 ^ k - 1
  . have h_div0 : (s + 1) / 2 ^ k = 0 := Nat.div_eq_of_lt (by omega)
    rw [h_div0, Nat.add_zero]
    have h_q := Nat.mul_add_div hm_pos (x / 2 ^ k) s
    rw [hx_m, Nat.div_eq_of_lt h_lt, Nat.add_zero] at h_q
    exact h_q.symm
  . have h_ge : 2 ^ k - 1 <= s := Nat.le_of_not_lt h_lt
    have h_div1 : (s + 1) / 2 ^ k = 1 := by
      have h_eq : 2 ^ k * 1 + (s + 1 - 2 ^ k) = s + 1 := by omega
      have h_rem : s + 1 - 2 ^ k < 2 ^ k := by omega
      have h_q := Nat.mul_add_div h2k_pos 1 (s + 1 - 2 ^ k)
      rw [h_eq, Nat.div_eq_of_lt h_rem] at h_q
      omega
    rw [h_div1]
    have hx_m2 : (2 ^ k - 1) * (x / 2 ^ k + 1) + (s - (2 ^ k - 1)) = x := by
      rw [Nat.mul_add, Nat.mul_one]
      omega
    have h_rem2 : s - (2 ^ k - 1) < 2 ^ k - 1 := by omega
    have h_q := Nat.mul_add_div hm_pos (x / 2 ^ k + 1) (s - (2 ^ k - 1))
    rw [hx_m2, Nat.div_eq_of_lt h_rem2, Nat.add_zero] at h_q
    exact h_q.symm

-- ============================================================================
-- 3. Extended-GCD CRT Meet Soundness and Infeasibility
-- ============================================================================

/-- Constructive extended Euclidean algorithm on `(a, b : Nat)` returning `(g, u, v)`
    such that `u * a + v * b = g` and `g` divides both `a` and `b`. -/
def extGcdNat (a b : Nat) : Prod Nat (Prod Int Int) :=
  if _hb : b = 0 then
    (a, 1, 0)
  else
    let res := extGcdNat b (a % b)
    (res.1, res.2.2, res.2.1 - Int.ofNat (a / b) * res.2.2)
termination_by b
decreasing_by
  exact Nat.mod_lt a (Nat.pos_of_ne_zero _hb)

theorem extGcdNat_bezout (a b : Nat) :
    (extGcdNat a b).2.1 * Int.ofNat a + (extGcdNat a b).2.2 * Int.ofNat b =
      Int.ofNat (extGcdNat a b).1 /\
    Dvd.dvd (extGcdNat a b).1 a /\
    Dvd.dvd (extGcdNat a b).1 b /\
    (0 < a \/ 0 < b -> 0 < (extGcdNat a b).1) := by
  by_cases hb : b = 0
  . subst hb
    rw [extGcdNat]
    simp only [reduceDIte]
    refine And.intro (by omega) (And.intro (Nat.dvd_refl a) (And.intro (Nat.dvd_zero a) (fun h => ?_)))
    cases h with
    | inl ha => exact ha
    | inr hb0 => exact absurd hb0 (by decide)
  . have h_b_pos : 0 < b := Nat.pos_of_ne_zero hb
    have ih := extGcdNat_bezout b (a % b)
    have h_lin := ih.1; have h_gb := ih.2.1; have h_gmod := ih.2.2.1; have h_gpos := ih.2.2.2
    have h_gpos' : 0 < (extGcdNat b (a % b)).1 := h_gpos (Or.inl h_b_pos)
    have h_decomp_nat : b * (a / b) + a % b = a := Nat.div_add_mod a b
    have h_ga_sum : Dvd.dvd (extGcdNat b (a % b)).1 (b * (a / b) + a % b) :=
      Nat.dvd_add (Nat.dvd_trans h_gb (Nat.dvd_mul_right b (a / b))) h_gmod
    have h_ga : Dvd.dvd (extGcdNat b (a % b)).1 a := by
      rwa [h_decomp_nat] at h_ga_sum
    have h_unfold : extGcdNat a b =
        ((extGcdNat b (a % b)).1,
         (extGcdNat b (a % b)).2.2,
         (extGcdNat b (a % b)).2.1 - Int.ofNat (a / b) * (extGcdNat b (a % b)).2.2) := by
      rw [extGcdNat]
      simp [hb]
    rw [h_unfold]
    refine And.intro ?_ (And.intro h_ga (And.intro h_gb (fun _ => h_gpos')))
    have h_decomp_int :
        Int.ofNat a = Int.ofNat (a / b) * Int.ofNat b + Int.ofNat (a % b) := by
      have h_mul : Int.ofNat (a / b) * Int.ofNat b = Int.ofNat ((a / b) * b) := by
        simp [Int.natCast_mul]
      rw [h_mul]
      change Int.ofNat a = Int.ofNat ((a / b) * b + a % b)
      rw [Nat.mul_comm (a / b) b, h_decomp_nat]
    rw [h_decomp_int]
    let g := (extGcdNat b (a % b)).1
    let u1 := (extGcdNat b (a % b)).2.1
    let v1 := (extGcdNat b (a % b)).2.2
    change v1 * (Int.ofNat (a / b) * Int.ofNat b + Int.ofNat (a % b)) +
        (u1 - Int.ofNat (a / b) * v1) * Int.ofNat b = Int.ofNat g
    calc
      v1 * (Int.ofNat (a / b) * Int.ofNat b + Int.ofNat (a % b)) +
          (u1 - Int.ofNat (a / b) * v1) * Int.ofNat b
        = v1 * (Int.ofNat (a / b) * Int.ofNat b) + v1 * Int.ofNat (a % b) +
          (u1 * Int.ofNat b - Int.ofNat (a / b) * v1 * Int.ofNat b) := by
            rw [Int.mul_add, Int.sub_mul]
      _ = u1 * Int.ofNat b + v1 * Int.ofNat (a % b) := by
            have h_assoc : v1 * (Int.ofNat (a / b) * Int.ofNat b) =
                Int.ofNat (a / b) * v1 * Int.ofNat b := by
              rw [<- Int.mul_assoc, Int.mul_comm v1 (Int.ofNat (a / b))]
            omega
      _ = Int.ofNat g := h_lin
termination_by b
decreasing_by
  exact Nat.mod_lt a (Nat.pos_of_ne_zero hb)

/-- Infeasibility witness for CRT meet: if `x % m1 = r1` and `x % m2 = r2` and `g` divides
    both `m1` and `m2`, then `g` MUST divide `(r2 - r1)`. Contrapositive: if `!(g | r2 - r1)`,
    no integer `x` satisfies both congruences. -/
theorem crt_infeasible (x m1 r1 m2 r2 g : Int)
    (hg1 : Dvd.dvd g m1) (hg2 : Dvd.dvd g m2)
    (hx1 : x % m1 = r1) (hx2 : x % m2 = r2) :
    Dvd.dvd g (r2 - r1) := by
  have h1 : Dvd.dvd m1 (x - r1) := by
    refine Exists.intro (x / m1) ?_
    have h := Int.mul_ediv_add_emod x m1
    rw [hx1] at h
    omega
  have h2 : Dvd.dvd m2 (x - r2) := by
    refine Exists.intro (x / m2) ?_
    have h := Int.mul_ediv_add_emod x m2
    rw [hx2] at h
    omega
  have hg_xr1 : Dvd.dvd g (x - r1) := Int.dvd_trans hg1 h1
  have hg_xr2 : Dvd.dvd g (x - r2) := Int.dvd_trans hg2 h2
  have h_diff : (x - r1) - (x - r2) = r2 - r1 := by omega
  rw [<- h_diff]
  exact Int.dvd_sub hg_xr1 hg_xr2

private theorem dvd_lcm_from_bezout (d m1 m2 g u v : Int)
    (hg1 : Dvd.dvd g m1) (hg2 : Dvd.dvd g m2)
    (hbez : u * m1 + v * m2 = g)
    (hd1 : Dvd.dvd m1 d) (hd2 : Dvd.dvd m2 d) :
    Dvd.dvd ((m1 / g) * m2) d := by
  cases hg1 with | intro k1 hk1 =>
  cases hg2 with | intro k2 hk2 =>
  cases hd1 with | intro a ha =>
  cases hd2 with | intro b hb =>
  have h_lcm_eq : (m1 / g) * m2 = k1 * m2 := by
    by_cases hg0 : g = 0
    . subst hg0
      simp at hk1 hk2
      simp [hk1, hk2]
    . have hdiv : m1 / g = k1 := by
        rw [hk1, Int.mul_ediv_cancel_left k1 hg0]
      rw [hdiv]
  have h_m1_k2 : m1 * k2 = k1 * m2 := by
    calc
      m1 * k2 = (g * k1) * k2 := by rw [hk1]
      _ = k1 * (g * k2) := by simp only [Int.mul_comm, Int.mul_left_comm]
      _ = k1 * m2 := by rw [<- hk2]
  have h_g_prod : d * g = (b * u + a * v) * (g * (k1 * m2)) := by
    have t1 : d * u * m1 = b * u * (g * (k1 * m2)) := by
      calc
        d * u * m1 = (m2 * b) * u * (g * k1) := by rw [hb, hk1]
        _ = b * u * (g * (k1 * m2)) := by
          simp only [Int.mul_comm, Int.mul_left_comm]
    have t2 : d * v * m2 = a * v * (g * (k1 * m2)) := by
      calc
        d * v * m2 = (m1 * a) * v * (g * k2) := by rw [ha, hk2]
        _ = a * v * (g * (m1 * k2)) := by
          simp only [Int.mul_comm, Int.mul_left_comm]
        _ = a * v * (g * (k1 * m2)) := by rw [h_m1_k2]
    calc
      d * g = d * (u * m1 + v * m2) := by rw [hbez]
      _ = d * u * m1 + d * v * m2 := by rw [Int.mul_add, Int.mul_assoc, Int.mul_assoc]
      _ = b * u * (g * (k1 * m2)) + a * v * (g * (k1 * m2)) := by rw [t1, t2]
      _ = (b * u + a * v) * (g * (k1 * m2)) := by rw [Int.add_mul]
  rw [h_lcm_eq]
  by_cases hg0 : g = 0
  . subst hg0
    rw [hk1] at ha
    simp only [Int.zero_mul] at ha
    rw [ha]
    exact Exists.intro 0 (by simp)
  . refine Exists.intro (b * u + a * v) ?_
    have h_cancel : d * g = (k1 * m2 * (b * u + a * v)) * g := by
      calc
        d * g = (b * u + a * v) * (g * (k1 * m2)) := h_g_prod
        _ = (k1 * m2 * (b * u + a * v)) * g := by
          rw [Int.mul_comm (b * u + a * v) (g * (k1 * m2)),
            Int.mul_assoc g (k1 * m2) (b * u + a * v),
            Int.mul_comm g (k1 * m2 * (b * u + a * v))]
    have h_eq := Int.eq_of_mul_eq_mul_right hg0 h_cancel
    rw [h_eq, Int.mul_comm]

/-- Soundness and completeness of the Extended-GCD CRT meet.
    Given `0 < m1`, `0 < m2`, `0 < g`, `g | m1`, `g | m2`, Bezout relation `u * m1 + v * m2 = g`,
    valid canonical remainders `0 <= r1 < m1`, `0 <= r2 < m2`, and divisibility `g | (r2 - r1)`,
    the combined congruence modulo `L = (m1 / g) * m2` holds for `x` IF AND ONLY IF both
    input congruences hold for `x`. -/
theorem crt_meet_iff
    (x m1 r1 m2 r2 g u v : Int)
    (hm1 : 0 < m1) (hm2 : 0 < m2) (hg : 0 < g)
    (hg1 : Dvd.dvd g m1) (hg2 : Dvd.dvd g m2)
    (hbez : u * m1 + v * m2 = g)
    (hr1_lo : 0 <= r1) (hr1_hi : r1 < m1)
    (hr2_lo : 0 <= r2) (hr2_hi : r2 < m2)
    (h_compat : Dvd.dvd g (r2 - r1)) :
    let L := (m1 / g) * m2
    let rem := (r1 + m1 * (((r2 - r1) / g) * u)) % L
    (x % m1 = r1 /\ x % m2 = r2) <-> x % L = rem := by
  intro L rem
  have hm1_div_g_pos : 0 < m1 / g := by
    cases hg1 with | intro k1 hk1 =>
    have hk1_pos : 0 < k1 := by
      by_cases hle : k1 <= 0
      . have hprod : g * k1 <= 0 := Int.mul_nonpos_of_nonneg_of_nonpos (Int.le_of_lt hg) hle
        omega
      . exact Int.lt_of_not_ge hle
    rw [hk1, Int.mul_ediv_cancel_left k1 (Int.ne_of_gt hg)]
    exact hk1_pos
  have hL_pos : 0 < L := Int.mul_pos hm1_div_g_pos hm2
  have hm1_L : Dvd.dvd m1 L := by
    cases hg2 with | intro k2 hk2 =>
    refine Exists.intro k2 ?_
    dsimp [L]
    cases hg1 with | intro k1 hk1 =>
    rw [hk1, Int.mul_ediv_cancel_left k1 (Int.ne_of_gt hg), hk2]
    simp only [Int.mul_comm, Int.mul_left_comm]
  have hm2_L : Dvd.dvd m2 L := Exists.intro (m1 / g) (by dsimp [L]; rw [Int.mul_comm])
  let q : Int := (r2 - r1) / g
  have hq : r2 - r1 = q * g := by
    cases h_compat with | intro k hk =>
    dsimp [q]
    rw [hk, Int.mul_ediv_cancel_left k (Int.ne_of_gt hg), Int.mul_comm]
  let c : Int := r1 + m1 * (q * u)
  have hc1 : Dvd.dvd m1 (c - r1) := Exists.intro (q * u) (by dsimp [c]; omega)
  have hc2 : Dvd.dvd m2 (c - r2) := by
    refine Exists.intro (-(q * v)) ?_
    dsimp [c]
    have h_m1u : m1 * (q * u) = q * (u * m1) := by
      simp only [Int.mul_assoc, Int.mul_comm]
    have h_step : r1 + m1 * (q * u) - r2 = -(r2 - r1) + q * (u * m1) := by
      rw [h_m1u]
      omega
    rw [h_step, hq, <- hbez, Int.mul_add]
    have hv : q * (v * m2) = m2 * (q * v) := by
      simp only [Int.mul_assoc, Int.mul_comm]
    have h_neg : -(q * (u * m1) + q * (v * m2)) + q * (u * m1) = -(m2 * (q * v)) := by
      rw [hv]
      omega
    rw [h_neg, Int.mul_neg]
  have h_rem_c : rem = c % L := rfl
  constructor
  . intro hx; have hx1 := hx.1; have hx2 := hx.2
    have hx_c1 : Dvd.dvd m1 (x - c) := by
      have hm1_xr1 : Dvd.dvd m1 (x - r1) := Exists.intro (x / m1) (by
        have h := Int.mul_ediv_add_emod x m1
        rw [hx1] at h
        omega)
      have h_eq : x - c = (x - r1) - (c - r1) := by omega
      rw [h_eq]
      exact Int.dvd_sub hm1_xr1 hc1
    have hx_c2 : Dvd.dvd m2 (x - c) := by
      have hm2_xr2 : Dvd.dvd m2 (x - r2) := Exists.intro (x / m2) (by
        have h := Int.mul_ediv_add_emod x m2
        rw [hx2] at h
        omega)
      have h_eq : x - c = (x - r2) - (c - r2) := by omega
      rw [h_eq]
      exact Int.dvd_sub hm2_xr2 hc2
    have hL_xc : Dvd.dvd L (x - c) := dvd_lcm_from_bezout (x - c) m1 m2 g u v hg1 hg2 hbez hx_c1 hx_c2
    cases hL_xc with | intro t ht =>
    have hx_eq : x = c + L * t := by omega
    rw [h_rem_c, hx_eq]
    have h_mod_decomp : c + L * t = (c % L) + L * (c / L + t) := by
      have h := Int.mul_ediv_add_emod c L
      rw [Int.mul_add]
      omega
    rw [h_mod_decomp]
    have h_eq_rem : (c % L + L * (c / L + t)) % L = (c % L) % L := by
      have h_mul : (c % L + L * (c / L + t)) = L * (c / L + t) + (c % L) := by omega
      rw [h_mul, Int.mul_add_emod_self_left]
    rw [h_eq_rem, Int.emod_eq_of_lt (Int.emod_nonneg c (Int.ne_of_gt hL_pos))
      (Int.emod_lt_of_pos c hL_pos)]
  . intro hxL
    have hL_xc : Dvd.dvd L (x - c) := by
      have h1 := Int.mul_ediv_add_emod x L
      have h2 := Int.mul_ediv_add_emod c L
      rw [h_rem_c] at hxL
      rw [hxL] at h1
      refine Exists.intro (x / L - c / L) ?_
      rw [Int.mul_sub]
      omega
    have hm1_xr1 : Dvd.dvd m1 (x - r1) := by
      have h_eq : x - r1 = (x - c) + (c - r1) := by omega
      rw [h_eq]
      exact Int.dvd_add (Int.dvd_trans hm1_L hL_xc) hc1
    have hm2_xr2 : Dvd.dvd m2 (x - r2) := by
      have h_eq : x - r2 = (x - c) + (c - r2) := by omega
      rw [h_eq]
      exact Int.dvd_add (Int.dvd_trans hm2_L hL_xc) hc2
    cases hm1_xr1 with | intro t1 ht1 =>
    cases hm2_xr2 with | intro t2 ht2 =>
    constructor
    . have hx_eq : x = m1 * t1 + r1 := by omega
      rw [hx_eq, Int.mul_add_emod_self_left, Int.emod_eq_of_lt hr1_lo hr1_hi]
    . have hx_eq : x = m2 * t2 + r2 := by omega
      rw [hx_eq, Int.mul_add_emod_self_left, Int.emod_eq_of_lt hr2_lo hr2_hi]

-- ============================================================================
-- 4. Difference-Bound Matrix (DBM) Transitivity and Bounds Discharge
-- ============================================================================

/-- Floyd-Warshall / shortest-path triangle transitivity in a Difference-Bound Matrix. -/
theorem dbm_triangle (u v w c1 c2 : Int)
    (h1 : u - v <= c1) (h2 : v - w <= c2) :
    u - w <= c1 + c2 := by
  omega

/-- Negative-cycle detection in a DBM proves empty / infeasible state. -/
theorem dbm_neg_cycle_infeasible (u v c1 c2 : Int)
    (h1 : u - v <= c1) (h2 : v - u <= c2) (hneg : c1 + c2 < 0) :
    False := by
  omega

/-- Slice bounds discharge from DBM invariant `0 <= idx` and `idx - len <= -k` (`k >= 1`):
    every lane offset `0 <= i < k` satisfies `0 <= idx + i < len`. -/
theorem dbm_oob_discharge (idx len k i : Int)
    (h_nonneg : 0 <= idx)
    (h_dbm : idx - len <= -k)
    (hi_lo : 0 <= i)
    (hi_hi : i < k) :
    0 <= idx + i /\ idx + i < len := by
  omega

/-- DBM-to-Interval upper-bound tightening: `v <= hi_v` and `u - v <= c` imply `u <= hi_v + c`. -/
theorem dbm_tighten_upper (u v hi_v c : Int)
    (hv : v <= hi_v) (huv : u - v <= c) :
    u <= hi_v + c := by
  omega

/-- DBM-to-Interval lower-bound tightening: `lo_v <= v` and `v - u <= c` imply `lo_v - c <= u`. -/
theorem dbm_tighten_lower (u v lo_v c : Int)
    (hv : lo_v <= v) (hvu : v - u <= c) :
    lo_v - c <= u := by
  omega

-- ============================================================================
-- 5. Unsigned Saturating Pack Non-Saturation Equivalence
-- ============================================================================

/-- Signed-to-unsigned saturating pack `min (max x 0) bound`. -/
def packusClamp (bound x : Int) : Int :=
  min (max x 0) bound

/-- General non-saturation theorem: whenever `0 <= x <= bound`, saturating pack equals
    exact truncation modulo `bound + 1` (and equals `x` itself). -/
theorem packus_exact (x bound : Int)
    (h_lo : 0 <= x) (h_hi : x <= bound) :
    packusClamp bound x = x % (bound + 1) /\ packusClamp bound x = x := by
  unfold packusClamp
  have hmax : max x 0 = x := Int.max_eq_left h_lo
  have hmin : min x bound = x := Int.min_eq_left h_hi
  have hmod : x % (bound + 1) = x := Int.emod_eq_of_lt h_lo (by omega)
  rw [hmax, hmin, hmod]
  exact And.intro rfl rfl

/-- `vpackusdw` (`i32 -> u16`) non-saturation equivalence when `0 <= x <= 65535`. -/
theorem vpackusdw_u16_exact (x : Int)
    (h_lo : 0 <= x) (h_hi : x <= 65535) :
    packusClamp 65535 x = x % 65536 :=
  (packus_exact x 65535 h_lo h_hi).1

/-- `vpackuswb` (`i16 -> u8`) non-saturation equivalence when `0 <= x <= 255`. -/
theorem vpackuswb_u8_exact (x : Int)
    (h_lo : 0 <= x) (h_hi : x <= 255) :
    packusClamp 255 x = x % 256 :=
  (packus_exact x 255 h_lo h_hi).1

/-- `BitVec 32` to `BitVec 16` narrowing preserves exact integer value when `0 <= x.toInt <= 65535`. -/
theorem bv32_vpackusdw_exact (x : BitVec 32)
    (h_lo : 0 <= x.toInt) (h_hi : x.toInt <= 65535) :
    (BitVec.ofNat 16 x.toNat).toNat = x.toNat /\ x.toNat < 65536 := by
  have hcond := BitVec.toInt_eq_toNat_cond x
  have hlt : 2 * x.toNat < 2 ^ 32 := by
    by_cases h : 2 * x.toNat < 2 ^ 32
    . exact h
    . simp only [h, reduceIte] at hcond
      have hx_lt : x.toNat < 2 ^ 32 := x.isLt
      omega
  simp only [hlt, reduceIte] at hcond
  have hx_lt16 : x.toNat < 65536 := by omega
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx_lt16]
  exact And.intro rfl hx_lt16

-- ============================================================================
-- 6. Algebraic and BitVec 64 Identities (including Zigzag and Paeth)
-- ============================================================================

theorem bv64_add_zero (x : BitVec 64) : x + 0#64 = x := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_add, BitVec.toNat_ofNat]
  simp only [Nat.zero_mod, Nat.add_zero]
  exact Nat.mod_eq_of_lt x.isLt

theorem bv64_sub_zero (x : BitVec 64) : x - 0#64 = x := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_sub, BitVec.toNat_ofNat]
  simp only [Nat.zero_mod]
  have h_eq : 2 ^ 64 - 0 + x.toNat = x.toNat + 2 ^ 64 * 1 := by omega
  rw [h_eq, Nat.add_mul_mod_self_left]
  exact Nat.mod_eq_of_lt x.isLt

theorem bv64_mul_one (x : BitVec 64) : x * 1#64 = x := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_mul, BitVec.toNat_ofNat]
  simp only [Nat.one_mod, Nat.mul_one]
  exact Nat.mod_eq_of_lt x.isLt

theorem bv64_mul_zero (x : BitVec 64) : x * 0#64 = 0#64 := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_mul, BitVec.toNat_ofNat]
  simp

theorem bv64_shl_zero (x : BitVec 64) : x <<< 0 = x := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_shiftLeft, Nat.shiftLeft_zero]
  exact Nat.mod_eq_of_lt x.isLt

theorem bv64_ushr_zero (x : BitVec 64) : x >>> 0 = x := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ushiftRight, Nat.shiftRight_zero]

theorem bv64_sub_self (x : BitVec 64) : x - x = 0#64 := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_sub, BitVec.toNat_ofNat]
  simp only [Nat.zero_mod]
  have h_eq : 2 ^ 64 - x.toNat + x.toNat = 2 ^ 64 := by
    have hx := x.isLt
    omega
  rw [h_eq, Nat.mod_self]

theorem bv64_mul_pow2 (x : BitVec 64) (k : Nat) :
    x * (1#64 <<< k) = x <<< k := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_mul, BitVec.toNat_shiftLeft, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat]
  simp only [Nat.one_mod, Nat.shiftLeft_eq, Nat.one_mul]
  rw [Nat.mul_mod x.toNat (2 ^ k % 2 ^ 64) (2 ^ 64), Nat.mod_mod, <- Nat.mul_mod]

theorem bv64_div_pow2 (x : BitVec 64) (k : Nat) :
    x >>> k = BitVec.ofNat 64 (x.toNat / 2 ^ k) := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, Nat.shiftRight_eq_div_pow]
  have h_div_lt : x.toNat / 2 ^ k < 2 ^ 64 :=
    Nat.lt_of_le_of_lt (Nat.div_le_self x.toNat (2 ^ k)) x.isLt
  exact (Nat.mod_eq_of_lt h_div_lt).symm

theorem bv64_xor_self (x : BitVec 64) : x ^^^ x = 0#64 := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_xor, BitVec.toNat_ofNat, Nat.xor_self]

theorem bv64_rem_pow2 (x : BitVec 64) (k : Nat) (hk : k <= 64) :
    (x &&& BitVec.ofNat 64 (2 ^ k - 1)).toNat = x.toNat % 2 ^ k := by
  rw [BitVec.toNat_and, BitVec.toNat_ofNat]
  have h_pow_le : 2 ^ k <= 2 ^ 64 := Nat.pow_le_pow_right (by decide : 0 < 2) hk
  have h_pow_pos : 0 < 2 ^ k := Nat.pow_pos (by decide : 0 < 2)
  have h_lt : 2 ^ k - 1 < 2 ^ 64 := by omega
  rw [Nat.mod_eq_of_lt h_lt, Nat.and_two_pow_sub_one_eq_mod]

theorem bv64_mask_redundant (x : BitVec 64) (k : Nat) (hk : k <= 64)
    (hx : x.toNat < 2 ^ k) :
    x &&& BitVec.ofNat 64 (2 ^ k - 1) = x := by
  apply BitVec.eq_of_toNat_eq
  rw [bv64_rem_pow2 x k hk, Nat.mod_eq_of_lt hx]

theorem bv64_shift_coalesce_shl (x : BitVec 64) (a b : Nat) :
    (x <<< a) <<< b = x <<< (a + b) := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_shiftLeft, BitVec.toNat_shiftLeft, BitVec.toNat_shiftLeft]
  rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq]
  rw [Nat.mod_mul_mod, Nat.mul_assoc, <- Nat.pow_add]

theorem bv64_shift_coalesce_ushr (x : BitVec 64) (a b : Nat) :
    (x >>> a) >>> b = x >>> (a + b) := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ushiftRight, BitVec.toNat_ushiftRight, BitVec.toNat_ushiftRight]
  rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
  rw [Nat.div_div_eq_div_mul, <- Nat.pow_add]

theorem bv64_shift_mask_align_shl_ushr (x : BitVec 64) (k : Nat) :
    (x >>> k) <<< k = x &&& (BitVec.allOnes 64 <<< k) := by
  apply BitVec.eq_of_toNat_eq
  apply Nat.eq_of_testBit_eq
  intro i
  rw [BitVec.toNat_shiftLeft, BitVec.toNat_ushiftRight, BitVec.toNat_and, BitVec.toNat_shiftLeft,
    BitVec.toNat_allOnes]
  rw [Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft, Nat.testBit_shiftRight,
    Nat.testBit_and, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft,
    Nat.testBit_two_pow_sub_one]
  by_cases hi64 : i < 64
  . by_cases hik : i >= k
    . have h_sub_lt : k + (i - k) = i := by omega
      have h_sub64 : i - k < 64 := by omega
      simp [hi64, hik, h_sub_lt, h_sub64]
    . simp [hi64, hik]
  . simp [hi64]

theorem bv64_shift_mask_align_ushr_shl (x : BitVec 64) (k : Nat) :
    (x <<< k) >>> k = x &&& (BitVec.allOnes 64 >>> k) := by
  apply BitVec.eq_of_toNat_eq
  apply Nat.eq_of_testBit_eq
  intro i
  rw [BitVec.toNat_ushiftRight, BitVec.toNat_shiftLeft, BitVec.toNat_and,
    BitVec.toNat_ushiftRight, BitVec.toNat_allOnes]
  rw [Nat.testBit_shiftRight, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft,
    Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_two_pow_sub_one]
  have hk_add : k + i >= k := Nat.le_add_right k i
  have hk_sub : k + i - k = i := Nat.add_sub_cancel_left k i
  by_cases hik : k + i < 64
  . simp [hik, hk_add, hk_sub]
  . have h_x_lt : x.toNat < 2 ^ 64 := x.isLt
    have h_i_ge : 64 <= i \/ (k + i >= 64 /\ i < 64) := by omega
    cases h_i_ge with
    | inl hi64 =>
      have h_false : x.toNat.testBit i = false := Nat.testBit_lt_two_pow (by
        have hpow : 2 ^ 64 <= 2 ^ i := Nat.pow_le_pow_right (by decide : 0 < 2) hi64
        exact Nat.lt_of_lt_of_le h_x_lt hpow)
      simp [hik, h_false]
    | inr hki =>
      simp [hik]

/-- Constant-branch elimination for `Select` and `Gamma` (`SelectConst`, `DeadBranch`). -/
theorem select_const_true {alpha : Type} (t f : alpha) :
    (if true then t else f) = t := rfl

theorem select_const_false {alpha : Type} (t f : alpha) :
    (if false then t else f) = f := rfl

/-- Store-to-load forwarding on disjoint/matching addresses (`StoreForward`). -/
theorem store_forward_same_addr (mem : Nat -> Int) (val : Int) (addr : Nat) :
    (fun i => if i == addr then val else mem i) addr = val := by
  simp

theorem store_skip_other_addr (mem : Nat -> Int) (val : Int) (w r : Nat) (hne : Ne r w) :
    (fun i => if i == w then val else mem i) r = mem r := by
  simp [hne]

/-- Common subexpression reflexivity (`CseIdentical`) and exact integer FMA (`FmaFuse`). -/
theorem cse_identical {alpha : Type} (x : alpha) : x = x := rfl

theorem int_fma_exact (a b c : Int) : a * b + c = a * b + c := rfl

/-- Shift-mask extraction (`ShiftMask`): `((x >>> k) &&& (2^w - 1))` preserves `[0, 2^w - 1]`. -/
theorem bv64_shift_mask_range (x : BitVec 64) (k w : Nat) (hw : w <= 64) :
    ((x >>> k) &&& BitVec.ofNat 64 (2 ^ w - 1)).toNat < 2 ^ w := by
  rw [BitVec.toNat_and, BitVec.toNat_ofNat]
  have h_pow_le : 2 ^ w <= 2 ^ 64 := Nat.pow_le_pow_right (by decide : 0 < 2) hw
  have h_pow_pos : 0 < 2 ^ w := Nat.pow_pos (by decide : 0 < 2)
  have h_lt : 2 ^ w - 1 < 2 ^ 64 := by omega
  rw [Nat.mod_eq_of_lt h_lt, Nat.and_two_pow_sub_one_eq_mod]
  exact Nat.mod_lt _ h_pow_pos

/-- Integer absolute-difference non-negativity and `max(d, -d)` equivalence (`PaethAbsDiff`). -/
def intAbsDiff (a b : Int) : Int :=
  if a >= b then a - b else b - a

theorem int_abs_diff_nonneg (a b : Int) : 0 <= intAbsDiff a b := by
  unfold intAbsDiff
  split <;> omega

theorem int_abs_diff_symm (a b : Int) : intAbsDiff a b = intAbsDiff b a := by
  unfold intAbsDiff
  split <;> split <;> omega

theorem int_max_neg_eq_abs (d : Int) : max d (-d) = intAbsDiff d 0 := by
  unfold intAbsDiff
  by_cases h : d >= 0
  . have hmax : max d (-d) = d := Int.max_eq_left (by omega)
    simp [h, hmax]
  . have hmax : max d (-d) = -d := Int.max_eq_right (by omega)
    simp [h, hmax]

/-- Paeth PNG filter predictor over `Int` and byte-range preservation (`[0, 255]`). -/
def paethPred (a b c : Int) : Int :=
  let p := a + b - c
  let pa := intAbsDiff p a
  let pb := intAbsDiff p b
  let pc := intAbsDiff p c
  if pa <= pb /\ pa <= pc then a
  else if pb <= pc then b
  else c

theorem paeth_pred_in_u8_range (a b c : Int)
    (ha : 0 <= a /\ a <= 255)
    (hb : 0 <= b /\ b <= 255)
    (hc : 0 <= c /\ c <= 255) :
    0 <= paethPred a b c /\ paethPred a b c <= 255 := by
  dsimp only [paethPred]
  by_cases h1 : intAbsDiff (a + b - c) a <= intAbsDiff (a + b - c) b /\
      intAbsDiff (a + b - c) a <= intAbsDiff (a + b - c) c
  . simp only [h1]
    exact ha
  . by_cases h2 : intAbsDiff (a + b - c) b <= intAbsDiff (a + b - c) c
    . simp only [h1, reduceIte, h2]
      exact hb
    . simp only [h1, reduceIte, h2]
      exact hc

/-- Exact 64-bit Zigzag encoding `(x <<< 1) ^^^ (x.sshiftRight 63)` and decoding
    `(z >>> 1) ^^^ (-(z &&& 1#64))` roundtrip over ALL `2^64` values of `BitVec 64`. -/
def zigzagEncode64 (x : BitVec 64) : BitVec 64 :=
  (x <<< 1) ^^^ (x.sshiftRight 63)

def zigzagDecode64 (z : BitVec 64) : BitVec 64 :=
  (z >>> 1) ^^^ (-(z &&& 1#64))

private theorem sshiftRight63_eq (x : BitVec 64) :
    x.sshiftRight 63 = if 2 * x.toNat < 2 ^ 64 then 0#64 else BitVec.allOnes 64 := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.sshiftRight_eq, BitVec.toInt_eq_toNat_cond]
  by_cases hsign : 2 * x.toNat < 2 ^ 64
  . simp only [hsign, reduceIte]
    rw [BitVec.toNat_ofInt, Int.shiftRight_eq_div_pow]
    have h_lt63 : x.toNat < 2 ^ 63 := by
      have h64 : (2 ^ 64 : Nat) = 2 * 2 ^ 63 := by decide
      omega
    have hdiv : Int.ofNat x.toNat / Int.ofNat (2 ^ 63) = 0 :=
      Int.ediv_eq_zero_of_lt (Int.natCast_nonneg _) (Int.ofNat_lt.mpr h_lt63)
    change (Int.ofNat x.toNat / Int.ofNat (2 ^ 63) % Int.ofNat (2 ^ 64)).toNat = (0#64).toNat
    rw [hdiv]
    rfl
  . simp only [hsign, reduceIte]
    rw [BitVec.toNat_ofInt, BitVec.toNat_allOnes, Int.shiftRight_eq_div_pow]
    have hx_lt : x.toNat < 2 ^ 64 := x.isLt
    have hx_ge : 2 ^ 63 <= x.toNat := by
      have h64 : (2 ^ 64 : Nat) = 2 * 2 ^ 63 := by decide
      omega
    have h_x_lo : Int.ofNat (2 ^ 63) <= Int.ofNat x.toNat := Int.ofNat_le.mpr hx_ge
    have h_x_hi : Int.ofNat x.toNat < Int.ofNat (2 ^ 64) := Int.ofNat_lt.mpr hx_lt
    have h64_eq : Int.ofNat (2 ^ 64) = 2 * Int.ofNat (2 ^ 63) := by decide
    have h_neg_range : (Int.ofNat x.toNat - Int.ofNat (2 ^ 64)) / Int.ofNat (2 ^ 63) = -1 := by
      have h63_pos : (0 : Int) < Int.ofNat (2 ^ 63) := by decide
      have h_q := (Int.ediv_emod_unique h63_pos).mpr
        (And.intro (by omega : (Int.ofNat x.toNat - Int.ofNat (2 ^ 63)) + Int.ofNat (2 ^ 63) * (-1) =
            Int.ofNat x.toNat - Int.ofNat (2 ^ 64))
         (And.intro (by omega : 0 <= Int.ofNat x.toNat - Int.ofNat (2 ^ 63))
         (by omega : Int.ofNat x.toNat - Int.ofNat (2 ^ 63) < Int.ofNat (2 ^ 63))))
      exact h_q.1
    change ((Int.ofNat x.toNat - Int.ofNat (2 ^ 64)) / Int.ofNat (2 ^ 63) %
        Int.ofNat (2 ^ 64)).toNat = 2 ^ 64 - 1
    rw [h_neg_range]
    decide

theorem bv64_zigzag_roundtrip (x : BitVec 64) :
    zigzagDecode64 (zigzagEncode64 x) = x := by
  unfold zigzagDecode64 zigzagEncode64
  rw [sshiftRight63_eq x]
  apply BitVec.eq_of_toNat_eq
  by_cases hsign : 2 * x.toNat < 2 ^ 64
  . simp only [hsign, reduceIte]
    have hx_lt63 : x.toNat < 2 ^ 63 := by
      have h64 : (2 ^ 64 : Nat) = 2 * 2 ^ 63 := by decide
      omega
    have h_shl : (x <<< 1).toNat = 2 * x.toNat := by
      rw [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, Nat.pow_one]
      rw [Nat.mod_eq_of_lt (by omega : x.toNat * 2 < 2 ^ 64)]
      omega
    have h_enc : ((x <<< 1) ^^^ 0#64).toNat = 2 * x.toNat := by
      rw [BitVec.toNat_xor, h_shl, BitVec.toNat_ofNat]
      simp
    have h_lsb0 : (((x <<< 1) ^^^ 0#64) &&& 1#64).toNat = 0 := by
      rw [BitVec.toNat_and, h_enc, BitVec.toNat_ofNat]
      simp only [Nat.one_mod]
      apply Nat.eq_of_testBit_eq
      intro i
      rw [Nat.testBit_and]
      by_cases hi : i = 0
      . subst hi
        simp [Nat.testBit_zero]
      . have h1 : (1 : Nat).testBit i = false := by
          apply Nat.testBit_lt_two_pow
          have hpow : 2 <= 2 ^ i := by
            have : 1 <= i := Nat.pos_of_ne_zero hi
            exact Nat.pow_le_pow_right (by decide : 0 < 2) this
          omega
        simp [h1]
    have h_neg0 : (-(((x <<< 1) ^^^ 0#64) &&& 1#64)) = 0#64 := by
      apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_neg, h_lsb0]
      rfl
    rw [h_neg0, BitVec.toNat_xor, BitVec.toNat_ushiftRight, h_enc, BitVec.toNat_ofNat]
    simp only [Nat.zero_mod, Nat.xor_zero]
    rw [Nat.shiftRight_eq_div_pow, Nat.pow_one]
    omega
  . simp only [hsign, reduceIte]
    have hx_lt : x.toNat < 2 ^ 64 := x.isLt
    have hx_ge : 2 ^ 63 <= x.toNat := by
      have h64 : (2 ^ 64 : Nat) = 2 * 2 ^ 63 := by decide
      omega
    have h_shl : (x <<< 1).toNat = 2 * x.toNat - 2 ^ 64 := by
      rw [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, Nat.pow_one]
      have h_eq : x.toNat * 2 = (2 * x.toNat - 2 ^ 64) + 2 ^ 64 * 1 := by omega
      rw [h_eq, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
    have h_enc :
        ((x <<< 1) ^^^ BitVec.allOnes 64).toNat = (2 ^ 64 - 1) - (2 * x.toNat - 2 ^ 64) := by
      rw [BitVec.toNat_xor, h_shl, BitVec.toNat_allOnes]
      apply Nat.eq_of_testBit_eq
      intro i
      rw [Nat.testBit_xor]
      have hy_lt : 2 * x.toNat - 2 ^ 64 < 2 ^ 64 := by omega
      have h_sub_eq : (2 ^ 64 - 1) - (2 * x.toNat - 2 ^ 64) =
          2 ^ 64 - ((2 * x.toNat - 2 ^ 64) + 1) := by omega
      rw [h_sub_eq, Nat.testBit_two_pow_sub_succ hy_lt, Nat.testBit_two_pow_sub_one]
      by_cases hi : i < 64
      . simp [hi]
      . have h_zero : (2 * x.toNat - 2 ^ 64).testBit i = false := Nat.testBit_lt_two_pow (by
          have hpow : 2 ^ 64 <= 2 ^ i := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
          exact Nat.lt_of_lt_of_le hy_lt hpow)
        simp [hi, h_zero]
    have h_lsb1 : (((x <<< 1) ^^^ BitVec.allOnes 64) &&& 1#64).toNat = 1 := by
      rw [BitVec.toNat_and, h_enc, BitVec.toNat_ofNat]
      simp only [Nat.one_mod]
      apply Nat.eq_of_testBit_eq
      intro i
      rw [Nat.testBit_and]
      by_cases hi : i = 0
      . subst hi
        have hx_lo_n : 9223372036854775808 <= x.toNat := hx_ge
        have hx_hi_n : x.toNat < 18446744073709551616 := hx_lt
        simp [Nat.testBit_zero]
        omega
      . have h1 : (1 : Nat).testBit i = false := Nat.testBit_lt_two_pow (by
          have : 1 <= i := Nat.pos_of_ne_zero hi
          have hpow : 2 <= 2 ^ i := Nat.pow_le_pow_right (by decide : 0 < 2) this
          omega)
        simp [h1]
    have h_neg1 : (-(((x <<< 1) ^^^ BitVec.allOnes 64) &&& 1#64)) = BitVec.allOnes 64 := by
      apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_neg, h_lsb1, BitVec.toNat_allOnes]
    rw [h_neg1, BitVec.toNat_xor, BitVec.toNat_ushiftRight, h_enc, BitVec.toNat_allOnes]
    rw [Nat.shiftRight_eq_div_pow, Nat.pow_one]
    have h_half : ((2 ^ 64 - 1) - (2 * x.toNat - 2 ^ 64)) / 2 = (2 ^ 64 - 1) - x.toNat := by
      omega
    rw [h_half]
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_xor]
    have h_sub_eq : (2 ^ 64 - 1) - x.toNat = 2 ^ 64 - (x.toNat + 1) := by omega
    rw [h_sub_eq, Nat.testBit_two_pow_sub_succ hx_lt, Nat.testBit_two_pow_sub_one]
    by_cases hi : i < 64
    . simp [hi]
    . have h_zero : x.toNat.testBit i = false := Nat.testBit_lt_two_pow (by
        have hpow : 2 ^ 64 <= 2 ^ i := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
        exact Nat.lt_of_lt_of_le hx_lt hpow)
      simp [hi, h_zero]

/-- Integer zigzag encoding range check for `i8 -> u8` (`ZigzagEncode`).
    When `-128 <= err <= 127`, `if err >= 0 then 2 * err else -2 * err - 1` lies in `[0, 255]`. -/
def zigzagInt (err : Int) : Int :=
  if 0 <= err then 2 * err else -2 * err - 1

theorem zigzag_i8_fits_u8 (err : Int)
    (h_lo : -128 <= err) (h_hi : err <= 127) :
    0 <= zigzagInt err /\ zigzagInt err <= 255 := by
  unfold zigzagInt
  split <;> omega

-- ============================================================================
-- 7. Affine Proof-Token Guard Dominance (`HoistedPastGuard`)
-- ============================================================================

/-- Operational outcome of evaluating a `(guard, load)` pair ordered by
    schedule positions `guardPos` and `opPos`. -/
inductive ExecOutcome where
  | ok
  | trapped
  | fault
deriving DecidableEq

/-- Evaluates a guarded load at `opPos` guarded by a bounds check at `guardPos`.
    When `guardPos < opPos` (dominance holds), an out-of-bounds index traps
    cleanly at the guard before the load executes; when `opPos <= guardPos`,
    the unguarded load executes out-of-bounds and faults. -/
def evalGuardedPair (guardPos opPos idx len : Nat) : ExecOutcome :=
  if guardPos < opPos then
    if idx < len then ExecOutcome.ok else ExecOutcome.trapped
  else
    if idx < len then ExecOutcome.ok else ExecOutcome.fault

/-- Universal totality of a proof-token-guarded buffer load: whenever the
    dominating guard witness `idx < arr.length` holds, indexing `arr[idx]?`
    always yields `some` and never faults. -/
theorem guarded_load_total (arr : List Int) (idx : Nat) (h : idx < arr.length) :
    (arr[idx]?).isSome = true := by
  rw [List.getElem?_eq_getElem h]
  rfl

/-- Universal soundness of guard-dominated code motion: hoisting a guarded
    operation from `opPos` to `newPos` preserves fault-freedom for all `idx`
    and `len` provided the guard still strictly dominates `newPos`
    (`guardPos < newPos`). -/
theorem guard_dominance_hoist_safe
    (guardPos opPos newPos idx len : Nat)
    (_h_dom_orig : guardPos < opPos)
    (h_dom_new : guardPos < newPos) :
    Ne (evalGuardedPair guardPos newPos idx len) ExecOutcome.fault := by
  unfold evalGuardedPair
  simp [h_dom_new]
  split <;> simp

/-- Universal unsoundness of hoisting above a guard: for any placement
    `newPos <= guardPos`, there exists a concrete `(idx, len)` witness where
    the hoisted load faults out-of-bounds before the guard executes. -/
theorem hoist_above_guard_unsound
    (guardPos newPos : Nat)
    (h_hoist : newPos <= guardPos) :
    exists idx len : Nat, evalGuardedPair guardPos newPos idx len = ExecOutcome.fault := by
  refine Exists.intro 1 (Exists.intro 1 ?_)
  unfold evalGuardedPair
  have h_not_lt : Not (guardPos < newPos) := Nat.not_lt.mpr h_hoist
  simp [h_not_lt]

-- ============================================================================
-- 8. Pure Gamma If-Conversion, Select Boolean Identities, and Theta Unrolling
-- ============================================================================

/-- Two-branch RVSDG `Gamma` dispatch: `pred <= 0` takes branch 0 (`bFalse`),
    and `pred > 0` takes branch 1 (`bTrue`), matching `Op::Gamma` semantics. -/
def gammaDispatch {S A : Type} (pred : Int) (bFalse bTrue : S -> A) (env : S) : A :=
  if pred <= 0 then bFalse env else bTrue env

/-- Side-effect-free `Op::Select` evaluation: `cond != 0` chooses `tVal`,
    and `cond == 0` chooses `fVal`. -/
def selectPure {A : Type} (cond : Int) (tVal fVal : A) : A :=
  if Not (cond = 0) then tVal else fVal

/-- Universal soundness of pure two-branch `Gamma` to `Select` if-conversion
    (`PureGammaToSelect`) for any non-negative predicate `0 <= pred`
    (including boolean predicates in `{0, 1}`). -/
theorem pure_gamma_to_select_sound
    {S A : Type} (pred : Int) (hp : 0 <= pred)
    (bFalse bTrue : S -> A) (env : S) :
    gammaDispatch pred bFalse bTrue env =
      selectPure pred (bTrue env) (bFalse env) := by
  unfold gammaDispatch selectPure
  by_cases h0 : pred = 0
  case pos =>
    subst h0
    simp
  case neg =>
    have hpos : Not (pred <= 0) := by omega
    simp [h0, hpos]

/-- Boolean-to-integer coercion matching `Op::Cmp` output (`1` for `true`, `0` for `false`). -/
def boolToInt (b : Bool) : Int :=
  if b then 1 else 0

/-- Universal soundness of `SelectBoolIdentity`:
    `Select(Cmp, 1, 0) = boolToInt c` and `Select(Cmp, 0, 1) = boolToInt (!c)`. -/
theorem select_bool_id_sound (c : Bool) :
    selectPure (boolToInt c) (1 : Int) 0 = boolToInt c /\
    selectPure (boolToInt c) (0 : Int) 1 = boolToInt (!c) := by
  cases c <;> simp [selectPure, boolToInt]

/-- Straight-line `count`-step unrolled composition starting at index `start`. -/
def unrollFrom {A : Type} (start : Nat) : Nat -> (Nat -> A -> A) -> A -> A
  | 0, _, acc => acc
  | k + 1, step, acc => unrollFrom (start + 1) k step (step start acc)

/-- Post-tested counted `Theta` execution (`0..n` with step `+1`, exit `nextIdx < n`)
    matching `Op::Theta` operational semantics under step budget `fuel`. -/
def thetaCountedExec {A : Type} (n : Nat) (step : Nat -> A -> A) :
    Nat -> Nat -> A -> Prod Nat A
  | 0, idx, acc => (idx, acc)
  | fuel + 1, idx, acc =>
    let nextIdx := idx + 1
    let nextAcc := step idx acc
    if nextIdx < n then
      thetaCountedExec n step fuel nextIdx nextAcc
    else
      (nextIdx, nextAcc)

private theorem theta_counted_exec_from
    {A : Type} (rem n idx fuel : Nat)
    (hrem : idx + rem = n)
    (hpos : 0 < rem)
    (hfuel : rem <= fuel)
    (step : Nat -> A -> A) (acc : A) :
    thetaCountedExec n step fuel idx acc = (n, unrollFrom idx rem step acc) := by
  induction rem generalizing idx fuel acc with
  | zero => omega
  | succ k ih =>
    cases fuel with
    | zero => omega
    | succ f =>
      unfold thetaCountedExec
      cases k with
      | zero =>
        have h_eq : idx + 1 = n := by omega
        have h_not_lt : Not (idx + 1 < n) := by omega
        simp only [h_not_lt, reduceIte]
        simp only [unrollFrom]
        exact Prod.ext h_eq rfl
      | succ k' =>
        have h_lt : idx + 1 < n := by omega
        simp only [h_lt, reduceIte]
        have ih_step := ih (idx + 1) f (by omega) (by omega) (by omega) (step idx acc)
        simpa [unrollFrom] using ih_step

/-- Universal soundness of constant-trip counted `Theta` unrolling (`ConstTripThetaUnroll`):
    for any positive trip count `0 < n` and sufficient fuel `n <= fuel`, executing the
    post-tested `Theta` loop from `idx = 0` yields the exact final index `n` and
    `n`-fold unrolled accumulator `unrollFrom 0 n step init`. -/
theorem theta_const_unroll_sound
    {A : Type} (n fuel : Nat) (hn : 0 < n) (hfuel : n <= fuel)
    (step : Nat -> A -> A) (init : A) :
    thetaCountedExec n step fuel 0 init = (n, unrollFrom 0 n step init) :=
  theta_counted_exec_from n n 0 fuel (Nat.zero_add n) hn hfuel step init

-- ============================================================================
-- 9. HostEffect Barrier Soundness (`HostEffectBarrier`)
-- ============================================================================

/-- State split into immutable local SSA scalar environment `ssa` and mutable
    memory state `mem` across an explicit `Op::HostEffect` barrier. -/
structure EffectState (S M : Type) where
  ssa : S
  mem : M

/-- Applying an opaque `HostEffect` barrier transforms mutable memory `mem`
    while leaving immutable SSA bindings `ssa` unchanged. -/
def applyHostBarrier {S M : Type} (barrier : M -> M) (st : EffectState S M) :
    EffectState S M :=
  { ssa := st.ssa, mem := barrier st.mem }

/-- Pure SSA transformation updates only `ssa` and leaves `mem` unchanged. -/
def applyPureSsa {S M : Type} (f : S -> S) (st : EffectState S M) :
    EffectState S M :=
  { ssa := f st.ssa, mem := st.mem }

/-- Memory-dependent operation reading `ssa` and mutating `mem`. -/
def applyMemOp {S M : Type} (g : S -> M -> M) (st : EffectState S M) :
    EffectState S M :=
  { ssa := st.ssa, mem := g st.ssa st.mem }

/-- Universal soundness of `HostEffectBarrier`:
    1. Any immutable SSA predicate `P st.ssa` survives across `HostEffect`,
    2. Pure SSA operations commute across `HostEffect`, and
    3. Reordering memory-touching operations across `HostEffect` is unsound in
       general (proven by explicit witness). -/
theorem host_effect_barrier_sound
    {S M : Type}
    (barrier : M -> M)
    (f : S -> S)
    (P : S -> Prop)
    (st : EffectState S M)
    (h_ssa : P st.ssa) :
    P (applyHostBarrier barrier st).ssa /\
    applyPureSsa f (applyHostBarrier barrier st) =
      applyHostBarrier barrier (applyPureSsa f st) /\
    (exists (b : Nat -> Nat) (g : Unit -> Nat -> Nat) (s0 : EffectState Unit Nat),
      Not (applyMemOp g (applyHostBarrier b s0) =
           applyHostBarrier b (applyMemOp g s0))) := by
  refine And.intro h_ssa (And.intro rfl ?_)
  refine Exists.intro (fun k => k + 1) (Exists.intro (fun _ m => m * 2) (Exists.intro { ssa := (), mem := 1 } ?_))
  intro heq
  have hmem := congrArg EffectState.mem heq
  simp [applyMemOp, applyHostBarrier] at hmem

-- ============================================================================
-- 10. Strip-Mined Counted Theta Loop Soundness (`StripMineLoop`)
-- ============================================================================

/-- Splitting `unrollFrom` across `a + b` iterations equals running `a` iterations
    from `start` followed by `b` iterations from `start + a`. -/
theorem unrollFrom_add
    {A : Type} (start a b : Nat) (step : Nat -> A -> A) (acc : A) :
    unrollFrom start (a + b) step acc =
      unrollFrom (start + a) b step (unrollFrom start a step acc) := by
  induction a generalizing start acc with
  | zero =>
    simp [unrollFrom]
  | succ a ih =>
    have h_sum : a + 1 + b = (a + b) + 1 := by omega
    rw [h_sum]
    simp only [unrollFrom]
    have ih_step := ih (start + 1) (step start acc)
    have h_idx : start + 1 + a = start + (a + 1) := by omega
    rw [h_idx] at ih_step
    exact ih_step

/-- Vectorized strip-mine loop executing `chunks` iterations of stride `k`. -/
def stripMineVecFrom {A : Type} (start chunks k : Nat)
    (vecStep : Nat -> A -> A) (acc : A) : A :=
  match chunks with
  | 0 => acc
  | m + 1 => stripMineVecFrom (start + k) m k vecStep (vecStep start acc)

/-- Full strip-mined execution: `n / k` vector chunks of stride `k` followed by
    `n % k` scalar epilogue iterations starting at `(n / k) * k`. -/
def stripMineExec {A : Type} (n k : Nat)
    (step vecStep : Nat -> A -> A) (init : A) : A :=
  let chunks := n / k
  let tail := n % k
  let vecDone := stripMineVecFrom 0 chunks k vecStep init
  unrollFrom (chunks * k) tail step vecDone

theorem strip_mine_vec_eq
    {A : Type} (start chunks k : Nat)
    (step vecStep : Nat -> A -> A) (acc : A)
    (h_vec : forall base a, vecStep base a = unrollFrom base k step a) :
    stripMineVecFrom start chunks k vecStep acc =
      unrollFrom start (chunks * k) step acc := by
  induction chunks generalizing start acc with
  | zero =>
    simp [stripMineVecFrom, unrollFrom]
  | succ m ih =>
    unfold stripMineVecFrom
    rw [h_vec start acc]
    have h_mul : (m + 1) * k = k + m * k := by
      rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
    rw [h_mul, unrollFrom_add]
    exact ih (start + k) (unrollFrom start k step acc)

theorem strip_mine_unroll_eq
    {A : Type} (n k : Nat) (hk : 0 < k)
    (step vecStep : Nat -> A -> A) (init : A)
    (h_vec : forall base a, vecStep base a = unrollFrom base k step a) :
    stripMineExec n k step vecStep init = unrollFrom 0 n step init := by
  have _ := hk
  unfold stripMineExec
  dsimp only
  rw [strip_mine_vec_eq 0 (n / k) k step vecStep init h_vec]
  have h_add := unrollFrom_add 0 ((n / k) * k) (n % k) step init
  simp only [Nat.zero_add] at h_add
  rw [<- h_add]
  have h_div : (n / k) * k + n % k = n := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod n k
  rw [h_div]

/-- Universal soundness of strip-mined counted `Theta` loops (`StripMineLoop`):
    for all `0 < n`, `0 < k`, and sufficient fuel `n <= fuel`, executing `n / k`
    vector iterations of stride `k` plus `n % k` scalar epilogue iterations yields
    the exact same final state as `thetaCountedExec n step fuel 0 init`. -/
theorem strip_mine_theta_sound
    {A : Type} (n k fuel : Nat) (hn : 0 < n) (hk : 0 < k) (hfuel : n <= fuel)
    (step vecStep : Nat -> A -> A) (init : A)
    (h_vec : forall base a, vecStep base a = unrollFrom base k step a) :
    (n, stripMineExec n k step vecStep init) =
      thetaCountedExec n step fuel 0 init := by
  rw [strip_mine_unroll_eq n k hk step vecStep init h_vec]
  exact (theta_const_unroll_sound n fuel hn hfuel step init).symm

-- ============================================================================
-- 11. Declarative ISLE Cost-Modeled Basis Soundness (`IsleBasisRule`)
-- ============================================================================

/-- x86-64 signed borrow condition `SF != OF` from 64-bit subtraction `x - y`. -/
def signedBorrow64 (x y : BitVec 64) : Bool :=
  let diff := x - y
  let overflow := (x.msb != y.msb) && (diff.msb != x.msb)
  diff.msb != overflow

/-- Zero-XOR equivalence law: `(x ^^^ y = 0#64) <-> x = y`. -/
theorem bv64_zero_xor_to_eq (x y : BitVec 64) :
    (x ^^^ y = 0#64) <-> x = y :=
  BitVec.xor_eq_zero_iff

/-- Signed-borrow-to-cmp equivalence law: x86-64 `SF != OF` on `x - y`
    equals exact 64-bit signed comparison `BitVec.slt x y`. -/
theorem bv64_signed_borrow_to_cmp (x y : BitVec 64) :
    signedBorrow64 x y = BitVec.slt x y := by
  unfold signedBorrow64
  dsimp only
  have hmx : x.msb = decide (2 ^ 63 <= x.toNat) := BitVec.msb_eq_decide x
  have hmy : y.msb = decide (2 ^ 63 <= y.toNat) := BitVec.msb_eq_decide y
  have hmd : (x - y).msb = decide (2 ^ 63 <= (x - y).toNat) := BitVec.msb_eq_decide (x - y)
  have hsub : (x - y).toNat = (2 ^ 64 - y.toNat + x.toNat) % 2 ^ 64 := BitVec.toNat_sub x y
  have hlt : BitVec.slt x y = decide (x.toInt < y.toInt) := rfl
  have hx := BitVec.toInt_eq_toNat_cond x
  have hy := BitVec.toInt_eq_toNat_cond y
  have hxlt := x.isLt
  have hylt := y.isLt
  rw [hmx, hmy, hmd, hlt]
  by_cases hbx : 2 ^ 63 <= x.toNat <;> by_cases hby : 2 ^ 63 <= y.toNat <;>
    simp only [hbx, hby, decide_true, decide_false, bne_self_eq_false,
      Bool.false_and, Bool.true_and, Bool.bne_false, Bool.bne_true]
  all_goals
    try (simp only [show 2 * x.toNat < 2 ^ 64 from by omega, reduceIte] at hx)
    try (simp only [show Not (2 * x.toNat < 2 ^ 64) from by omega, reduceIte] at hx)
    try (simp only [show 2 * y.toNat < 2 ^ 64 from by omega, reduceIte] at hy)
    try (simp only [show Not (2 * y.toNat < 2 ^ 64) from by omega, reduceIte] at hy)
  . by_cases hxy : x.toNat < y.toNat
    . have hmod : (x - y).toNat = 2 ^ 64 - y.toNat + x.toNat := by
        rw [hsub, Nat.mod_eq_of_lt (by omega)]
      rw [hmod]
      have hge : 2 ^ 63 <= 2 ^ 64 - y.toNat + x.toNat := by omega
      simp [hge, show x.toInt < y.toInt by omega]
    . have hmod : (x - y).toNat = x.toNat - y.toNat := by
        have heq : 2 ^ 64 - y.toNat + x.toNat = (x.toNat - y.toNat) + 2 ^ 64 * 1 := by omega
        rw [hsub, heq, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
      rw [hmod]
      have hlt2 : Not (2 ^ 63 <= x.toNat - y.toNat) := by omega
      simp [hlt2, show Not (x.toInt < y.toInt) by omega]
  . have hmod : (x - y).toNat = x.toNat - y.toNat := by
      have heq : 2 ^ 64 - y.toNat + x.toNat = (x.toNat - y.toNat) + 2 ^ 64 * 1 := by omega
      rw [hsub, heq, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
    rw [hmod]
    by_cases hge : 2 ^ 63 <= x.toNat - y.toNat
    . simp [hge, show x.toInt < y.toInt by omega]
    . simp [hge, show x.toInt < y.toInt by omega]
  . have hmod : (x - y).toNat = 2 ^ 64 - y.toNat + x.toNat := by
      rw [hsub, Nat.mod_eq_of_lt (by omega)]
    rw [hmod]
    by_cases hge : 2 ^ 63 <= 2 ^ 64 - y.toNat + x.toNat
    . simp [hge, show Not (x.toInt < y.toInt) by omega]
    . simp [hge, show Not (x.toInt < y.toInt) by omega]
  . by_cases hxy : x.toNat < y.toNat
    . have hmod : (x - y).toNat = 2 ^ 64 - y.toNat + x.toNat := by
        rw [hsub, Nat.mod_eq_of_lt (by omega)]
      rw [hmod]
      have hge : 2 ^ 63 <= 2 ^ 64 - y.toNat + x.toNat := by omega
      simp [hge, show x.toInt < y.toInt by omega]
    . have hmod : (x - y).toNat = x.toNat - y.toNat := by
        have heq : 2 ^ 64 - y.toNat + x.toNat = (x.toNat - y.toNat) + 2 ^ 64 * 1 := by omega
        rw [hsub, heq, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
      rw [hmod]
      have hlt2 : Not (2 ^ 63 <= x.toNat - y.toNat) := by omega
      simp [hlt2, show Not (x.toInt < y.toInt) by omega]

/-- Declarative ISLE basis rule carrying an explicit Zen 2 cost and semantics. -/
structure IsleRule (E : Type) where
  cost : Nat
  eval : E -> BitVec 64

/-- Minimum-cost deterministic selector over a non-empty list of equivalent ISLE rules. -/
def selectMinIsle {E : Type} (head : IsleRule E) (tail : List (IsleRule E)) : IsleRule E :=
  match tail with
  | [] => head
  | r :: rest =>
    let bestRest := selectMinIsle r rest
    if head.cost <= bestRest.cost then head else bestRest

theorem selectMinIsle_mem_and_min
    {E : Type} (head : IsleRule E) (tail : List (IsleRule E)) :
    (selectMinIsle head tail = head \/ Membership.mem tail (selectMinIsle head tail)) /\
    (selectMinIsle head tail).cost <= head.cost /\
    (forall r, Membership.mem tail r -> (selectMinIsle head tail).cost <= r.cost) := by
  induction tail generalizing head with
  | nil =>
    simp [selectMinIsle]
  | cons r rest ih =>
    unfold selectMinIsle
    have ih_r := ih r
    have h_mem := ih_r.1; have h_le_r := ih_r.2.1; have h_le_rest := ih_r.2.2
    by_cases hle : head.cost <= (selectMinIsle r rest).cost
    . have h_sel : (if head.cost <= (selectMinIsle r rest).cost then head else selectMinIsle r rest) = head :=
        ite_eq_left_iff.mpr (fun h => absurd hle h)
      rw [h_sel]
      refine And.intro (Or.inl rfl) (And.intro (Nat.le_refl _) (fun x hx => ?_))
      rcases List.mem_cons.mp hx with rfl | hx_rest
      . exact Nat.le_trans hle h_le_r
      . exact Nat.le_trans hle (h_le_rest x hx_rest)
    . have h_sel : (if head.cost <= (selectMinIsle r rest).cost then head else selectMinIsle r rest) = selectMinIsle r rest :=
        ite_eq_right_iff.mpr (fun h => absurd h hle)
      rw [h_sel]
      have h_gt : (selectMinIsle r rest).cost <= head.cost := by omega
      refine And.intro (Or.inr ?_) (And.intro h_gt (fun x hx => ?_))
      . rcases h_mem with h_eq | h_in
        . rw [h_eq]; exact List.mem_cons_self
        . exact List.mem_cons_of_mem r h_in
      . rcases List.mem_cons.mp hx with rfl | hx_rest
        . exact h_le_r
        . exact h_le_rest x hx_rest

/-- Universal soundness of declarative cost-modeled ISLE selection (`IsleBasisRule`):
    selecting the minimum-cost equivalent lowering preserves exact `BitVec 64`
    semantics, achieves minimal cost across all candidates, and includes the
    zero-xor-to-eq and signed-borrow-to-cmp bitvector identities. -/
theorem isle_basis_cost_sound
    {E : Type} (spec : E -> BitVec 64)
    (head : IsleRule E) (tail : List (IsleRule E))
    (h_head : forall env, head.eval env = spec env)
    (h_tail : forall r, Membership.mem tail r -> forall env, r.eval env = spec env) :
    (forall env, (selectMinIsle head tail).eval env = spec env) /\
    (selectMinIsle head tail).cost <= head.cost /\
    (forall r, Membership.mem tail r -> (selectMinIsle head tail).cost <= r.cost) /\
    (forall x y : BitVec 64, ((x ^^^ y = 0#64) <-> x = y) /\
      signedBorrow64 x y = BitVec.slt x y) := by
  have hsel := selectMinIsle_mem_and_min head tail
  have hmem := hsel.1; have hle_head := hsel.2.1; have hle_tail := hsel.2.2
  refine And.intro (fun env => ?_) (And.intro hle_head (And.intro hle_tail
    (fun x y => And.intro (bv64_zero_xor_to_eq x y) (bv64_signed_borrow_to_cmp x y))))
  rcases hmem with h_eq | h_in
  . rw [h_eq]; exact h_head env
  . exact h_tail _ h_in env

-- ============================================================================
-- 12. Algebraic & Signed-Division Theorems: Branchless Signed Barrett, Small-Const Mul,
--     Fast-Audit Identity + DBM Pruning, and 2D SGEMM Tile Bounds
-- ============================================================================

/-- Branchless 64-bit signed Barrett division using two's-complement sign mask
    `mask = x.sshiftRight 63`, absolute magnitude `(x ^^^ mask) - mask`,
    64-bit quotient `q = (absX * m) / 2^s`, and sign restoration `(q ^^^ mask) - mask`. -/
def branchlessBarrettSigned64 (x : BitVec 64) (m s : Nat) : BitVec 64 :=
  let mask := x.sshiftRight 63
  let absX := (x ^^^ mask) - mask
  let q := BitVec.ofNat 64 ((absX.toNat * m) / 2 ^ s)
  (q ^^^ mask) - mask

/-- 128-bit `BitVec 128` multiply-shift counterpart matching x86-64 `mul` + `shrd`/`shr`. -/
def branchlessBarrettSigned64Vec128 (x : BitVec 64) (m s : Nat) : BitVec 64 :=
  let mask := x.sshiftRight 63
  let absX := (x ^^^ mask) - mask
  let prod := (BitVec.ofNat 128 absX.toNat) * (BitVec.ofNat 128 m)
  let q := BitVec.ofNat 64 (prod >>> s).toNat
  (q ^^^ mask) - mask

private theorem xor_allOnes_sub_allOnes_toNat (z : BitVec 64) :
    ((z ^^^ BitVec.allOnes 64) - BitVec.allOnes 64).toNat = (2 ^ 64 - z.toNat) % 2 ^ 64 := by
  have hz_not : z ^^^ BitVec.allOnes 64 = ~~~z := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [BitVec.getLsbD_xor, BitVec.getLsbD_not, BitVec.getLsbD_allOnes,
      hi, decide_true, Bool.bne_true, Bool.true_and]
  rw [hz_not, BitVec.toNat_sub, BitVec.toNat_not, BitVec.toNat_allOnes]
  have hz : z.toNat < 2 ^ 64 := z.isLt
  have h_eq : 2 ^ 64 - (2 ^ 64 - 1) + (2 ^ 64 - 1 - z.toNat) = 2 ^ 64 - z.toNat := by omega
  rw [h_eq]

private theorem xor_zero_sub_zero (z : BitVec 64) :
    (z ^^^ 0#64) - 0#64 = z := by
  simp

private theorem branchlessBarrettSigned64Vec128_eq
    (x : BitVec 64) (m s : Nat) (hm_lt : m < 2 ^ 64) :
    branchlessBarrettSigned64Vec128 x m s = branchlessBarrettSigned64 x m s := by
  unfold branchlessBarrettSigned64Vec128 branchlessBarrettSigned64
  dsimp only
  have habs_lt : ((x ^^^ x.sshiftRight 63) - x.sshiftRight 63).toNat < 2 ^ 64 := BitVec.isLt _
  have h_prod_lt : ((x ^^^ x.sshiftRight 63) - x.sshiftRight 63).toNat * m < 2 ^ 128 := by
    have h1 : ((x ^^^ x.sshiftRight 63) - x.sshiftRight 63).toNat <= 2 ^ 64 - 1 := by omega
    have h2 : m <= 2 ^ 64 - 1 := by omega
    calc
      ((x ^^^ x.sshiftRight 63) - x.sshiftRight 63).toNat * m
        <= (2 ^ 64 - 1) * (2 ^ 64 - 1) := Nat.mul_le_mul h1 h2
      _ < 2 ^ 128 := by decide
  have h_mul :
      ((BitVec.ofNat 128 ((x ^^^ x.sshiftRight 63) - x.sshiftRight 63).toNat) *
        (BitVec.ofNat 128 m)).toNat =
      ((x ^^^ x.sshiftRight 63) - x.sshiftRight 63).toNat * m := by
    rw [BitVec.toNat_mul, BitVec.toNat_ofNat, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : ((x ^^^ x.sshiftRight 63) - x.sshiftRight 63).toNat < 2 ^ 128)]
    rw [Nat.mod_eq_of_lt (by omega : m < 2 ^ 128)]
    exact Nat.mod_eq_of_lt h_prod_lt
  have h_shr :
      (((BitVec.ofNat 128 ((x ^^^ x.sshiftRight 63) - x.sshiftRight 63).toNat) *
        (BitVec.ofNat 128 m)) >>> s).toNat =
      (((x ^^^ x.sshiftRight 63) - x.sshiftRight 63).toNat * m) / 2 ^ s := by
    rw [BitVec.toNat_ushiftRight, h_mul, Nat.shiftRight_eq_div_pow]
  rw [h_shr]

/-- Universal exactness of branchless two's-complement signed Barrett division
    for all 64-bit signed inputs `|x| <= max_abs < 2^63` (including `-1 / 7 = 0`). -/
theorem barrett_signed_branchless_eq_tdiv
    (x : BitVec 64) (max_abs d m s : Nat)
    (hd : 3 <= d)
    (hmax : max_abs < 2 ^ 63)
    (hx : x.toInt.natAbs <= max_abs)
    (hm_lt : m < 2 ^ 64)
    (hm_lo : 2 ^ s <= m * d)
    (h_err : (max_abs / d) * (m * d - 2 ^ s) + (d - 1) * m < 2 ^ s) :
    (branchlessBarrettSigned64 x m s).toInt = barrettSignedTdiv x.toInt m s /\
    (branchlessBarrettSigned64 x m s).toInt = x.toInt.tdiv (Int.ofNat d) /\
    branchlessBarrettSigned64Vec128 x m s = branchlessBarrettSigned64 x m s := by
  have h_vec := branchlessBarrettSigned64Vec128_eq x m s hm_lt
  have h_tdiv := barrett_signed_tdiv_exact x.toInt max_abs d m s hd hx hm_lo h_err
  have hd_pos : 0 < d := by omega
  have h_div_le : x.toInt.natAbs / d <= x.toInt.natAbs := Nat.div_le_self _ _
  have hq_lt63 : x.toInt.natAbs / d < 2 ^ 63 := by omega
  have hq_barrett : (x.toInt.natAbs * m) / 2 ^ s = x.toInt.natAbs / d :=
    barrett_unsigned_div_exact x.toInt.natAbs max_abs d m s hd hx hm_lo h_err
  have h_main :
      (branchlessBarrettSigned64 x m s).toInt = barrettSignedTdiv x.toInt m s /\
      (branchlessBarrettSigned64 x m s).toInt = x.toInt.tdiv (Int.ofNat d) := by
    unfold branchlessBarrettSigned64
    dsimp only
    rw [sshiftRight63_eq x]
    have hx_lt64 : x.toNat < 2 ^ 64 := x.isLt
    have h_xint := BitVec.toInt_eq_toNat_cond x
    by_cases hsign : 2 * x.toNat < 2 ^ 64
    . simp only [hsign, reduceIte, xor_zero_sub_zero]
      have hx_lt63 : x.toNat < 2 ^ 63 := by omega
      have hx_int : x.toInt = Int.ofNat x.toNat := by
        simp only [hsign, reduceIte] at h_xint
        exact h_xint
      have hx_natabs : x.toInt.natAbs = x.toNat := by
        rw [hx_int]
        rfl
      have hq_nat : (x.toNat * m) / 2 ^ s = x.toInt.natAbs / d := by
        rw [<- hx_natabs, hq_barrett]
      rw [hq_nat]
      have hq_lt64 : x.toInt.natAbs / d < 2 ^ 64 := by omega
      have hq_toNat : (BitVec.ofNat 64 (x.toInt.natAbs / d)).toNat = x.toInt.natAbs / d := by
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hq_lt64]
      have hq_toInt : (BitVec.ofNat 64 (x.toInt.natAbs / d)).toInt = Int.ofNat (x.toInt.natAbs / d) := by
        rw [BitVec.toInt_eq_toNat_cond, hq_toNat]
        have h2q : 2 * (x.toInt.natAbs / d) < 2 ^ 64 := by omega
        simp [h2q]
      have h_barrett : barrettSignedTdiv x.toInt m s = Int.ofNat (x.toInt.natAbs / d) := by
        unfold barrettSignedTdiv
        have hnn : 0 <= x.toInt := by omega
        simp [hnn, hq_barrett]
      exact And.intro (hq_toInt.trans h_barrett.symm) (hq_toInt.trans (h_barrett.symm.trans h_tdiv))
    . simp only [hsign, reduceIte]
      have hx_ge63 : 2 ^ 63 <= x.toNat := by omega
      have hx_int : x.toInt = Int.ofNat x.toNat - Int.ofNat (2 ^ 64) := by
        simp only [hsign, reduceIte] at h_xint
        exact h_xint
      have h_abs_toNat : ((x ^^^ BitVec.allOnes 64) - BitVec.allOnes 64).toNat = 2 ^ 64 - x.toNat := by
        rw [xor_allOnes_sub_allOnes_toNat]
        exact Nat.mod_eq_of_lt (by omega : 2 ^ 64 - x.toNat < 2 ^ 64)
      have hx_natabs : x.toInt.natAbs = 2 ^ 64 - x.toNat := by omega
      have hq_nat : (((x ^^^ BitVec.allOnes 64) - BitVec.allOnes 64).toNat * m) / 2 ^ s =
          x.toInt.natAbs / d := by
        rw [h_abs_toNat, <- hx_natabs, hq_barrett]
      rw [hq_nat]
      have hq_lt64 : x.toInt.natAbs / d < 2 ^ 64 := by omega
      have hq_toNat : (BitVec.ofNat 64 (x.toInt.natAbs / d)).toNat = x.toInt.natAbs / d := by
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hq_lt64]
      have h_res_toNat :
          ((BitVec.ofNat 64 (x.toInt.natAbs / d) ^^^ BitVec.allOnes 64) - BitVec.allOnes 64).toNat =
          (2 ^ 64 - (x.toInt.natAbs / d)) % 2 ^ 64 := by
        rw [xor_allOnes_sub_allOnes_toNat, hq_toNat]
      have h_res_toInt :
          ((BitVec.ofNat 64 (x.toInt.natAbs / d) ^^^ BitVec.allOnes 64) - BitVec.allOnes 64).toInt =
          -(Int.ofNat (x.toInt.natAbs / d)) := by
        rw [BitVec.toInt_eq_toNat_cond, h_res_toNat]
        by_cases hq0 : x.toInt.natAbs / d = 0
        . simp [hq0]
        . have hq_pos : 0 < x.toInt.natAbs / d := Nat.pos_of_ne_zero hq0
          have h_sub_lt : 2 ^ 64 - x.toInt.natAbs / d < 2 ^ 64 := by omega
          have h_mod : (2 ^ 64 - x.toInt.natAbs / d) % 2 ^ 64 = 2 ^ 64 - x.toInt.natAbs / d :=
            Nat.mod_eq_of_lt h_sub_lt
          have h_not_lt : Not (2 * (2 ^ 64 - x.toInt.natAbs / d) < 2 ^ 64) := by omega
          rw [h_mod]
          simp only [h_not_lt, reduceIte]
          have h_nat : (2 ^ 64 - x.toInt.natAbs / d) + x.toInt.natAbs / d = 2 ^ 64 :=
            Nat.sub_add_cancel (by omega)
          have h_int :
              ((2 ^ 64 - x.toInt.natAbs / d : Nat) : Int) + ((x.toInt.natAbs / d : Nat) : Int) =
                ((2 ^ 64 : Nat) : Int) := by
            exact_mod_cast h_nat
          change ((2 ^ 64 - x.toInt.natAbs / d : Nat) : Int) - ((2 ^ 64 : Nat) : Int) =
            -(((x.toInt.natAbs / d : Nat) : Int))
          omega
      have h_barrett : barrettSignedTdiv x.toInt m s = -(Int.ofNat (x.toInt.natAbs / d)) := by
        unfold barrettSignedTdiv
        have hneg : Not (0 <= x.toInt) := by omega
        simp [hneg, hq_barrett]
      exact And.intro (h_res_toInt.trans h_barrett.symm) (h_res_toInt.trans (h_barrett.symm.trans h_tdiv))
  exact And.intro h_main.1 (And.intro h_main.2 h_vec)

/-- Concrete verification of `-1 / 7 = 0` under branchless signed Barrett (`m = 2454267027, s = 34`). -/
theorem barrett_signed_neg1_div_7 :
    (branchlessBarrettSigned64 (BitVec.ofInt 64 (-1)) 2454267027 34).toInt = 0 /\
    (BitVec.ofInt 64 (-1)).toInt.tdiv 7 = 0 := by
  have h := barrett_signed_branchless_eq_tdiv
    (BitVec.ofInt 64 (-1)) 2147483647 7 2454267027 34
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have ht : (BitVec.ofInt 64 (-1)).toInt.tdiv 7 = 0 := by decide
  exact And.intro (h.2.1.trans ht) ht

/-- Universal `BitVec 64` strength-reduction identities (`MulSmallConstShiftAdd`):
    `x * 3 = (x << 1) + x`, `x * 5 = (x << 2) + x`, `x * 7 = (x << 3) - x`, `x * 9 = (x << 3) + x`. -/
theorem bv64_mul_small_const_shift_add (x : BitVec 64) :
    x * 3#64 = (x <<< 1) + x /\
    x * 5#64 = (x <<< 2) + x /\
    x * 7#64 = (x <<< 3) - x /\
    x * 9#64 = (x <<< 3) + x := by
  have hx : x.toNat < 2 ^ 64 := x.isLt
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ ?_)) <;> apply BitVec.eq_of_toNat_eq
  . rw [BitVec.toNat_mul, BitVec.toNat_add, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat]
    rw [Nat.shiftLeft_eq, Nat.pow_one]
    have h_mod : (x.toNat * 2 % 2 ^ 64 + x.toNat) % 2 ^ 64 = (x.toNat * 2 + x.toNat) % 2 ^ 64 := by
      rw [Nat.add_mod, Nat.mod_mod, <- Nat.add_mod]
    rw [h_mod]
    have h_mul3 : x.toNat * 3 = x.toNat * 2 + x.toNat := by omega
    rw [h_mul3]
  . rw [BitVec.toNat_mul, BitVec.toNat_add, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat]
    rw [Nat.shiftLeft_eq]
    have h_mod : (x.toNat * 2 ^ 2 % 2 ^ 64 + x.toNat) % 2 ^ 64 = (x.toNat * 2 ^ 2 + x.toNat) % 2 ^ 64 := by
      rw [Nat.add_mod, Nat.mod_mod, <- Nat.add_mod]
    rw [h_mod]
    have h_mul5 : x.toNat * 5 = x.toNat * 2 ^ 2 + x.toNat := by omega
    rw [h_mul5]
  . rw [BitVec.toNat_mul, BitVec.toNat_sub, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat]
    rw [Nat.shiftLeft_eq]
    have hpow : (2 ^ 3 : Nat) = 8 := by decide
    rw [hpow]
    have h_sub_mod :
        (2 ^ 64 - x.toNat + x.toNat * 8 % 2 ^ 64) % 2 ^ 64 =
        (2 ^ 64 - x.toNat + x.toNat * 8) % 2 ^ 64 := by
      rw [Nat.add_mod, Nat.mod_mod, <- Nat.add_mod]
    rw [h_sub_mod]
    have h_eq : 2 ^ 64 - x.toNat + x.toNat * 8 = x.toNat * 7 + 2 ^ 64 * 1 := by omega
    rw [h_eq, Nat.add_mul_mod_self_left]
  . rw [BitVec.toNat_mul, BitVec.toNat_add, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat]
    rw [Nat.shiftLeft_eq]
    have h_mod : (x.toNat * 2 ^ 3 % 2 ^ 64 + x.toNat) % 2 ^ 64 = (x.toNat * 2 ^ 3 + x.toNat) % 2 ^ 64 := by
      rw [Nat.add_mod, Nat.mod_mod, <- Nat.add_mod]
    rw [h_mod]
    have h_mul9 : x.toNat * 9 = x.toNat * 2 ^ 3 + x.toNat := by omega
    rw [h_mul9]

/-- Satisfaction of a list of DBM difference constraints `u - v <= c`. -/
def DbmSat (env : Nat -> Int) (cs : List (Prod Nat (Prod Nat Int))) : Prop :=
  forall e, Membership.mem cs e -> env e.1 - env e.2.1 <= e.2.2

/-- Transitive closure property on DBM difference constraints. -/
def DbmTransClosed (cs : List (Prod Nat (Prod Nat Int))) : Prop :=
  forall u v w c1 c2,
    Membership.mem cs (u, v, c1) -> Membership.mem cs (v, w, c2) ->
    exists c3, Membership.mem cs (u, w, c3) /\ c3 <= c1 + c2

/-- Pruning dead variables from a `PackedDbm` keeps only constraints whose endpoints
    satisfy `keep`. -/
def pruneDbmConstraints (keep : Nat -> Bool) (cs : List (Prod Nat (Prod Nat Int))) :
    List (Prod Nat (Prod Nat Int)) :=
  cs.filter (fun e => keep e.1 && keep e.2.1)

/-- Universal soundness of `audit_fast` identity rewrite traces + `PackedDbm::prune_vars`:
    1. Pruning dead variables from any satisfied DBM preserves satisfaction and preserves
       transitive closure among all kept variables;
    2. An identity rewrite trace (including the empty trace emitted by `audit_fast`)
       preserves exact semantics and any safety predicate implied by the surviving DBM. -/
theorem audit_fast_identity_sound
    {Expr : Type} (eval : (Nat -> Int) -> Expr -> Int)
    (env : Nat -> Int) (keep : Nat -> Bool)
    (cs : List (Prod Nat (Prod Nat Int)))
    (h_sat : DbmSat env cs)
    (h_closed : DbmTransClosed cs)
    (trace : List (Prod Expr Expr))
    (h_id : forall p, Membership.mem trace p -> p.1 = p.2)
    (safe : (Nat -> Int) -> Prop)
    (h_safe : DbmSat env (pruneDbmConstraints keep cs) -> safe env) :
    DbmSat env (pruneDbmConstraints keep cs) /\
    (forall u v w c1 c2,
      keep u = true -> keep w = true ->
      Membership.mem cs (u, v, c1) -> Membership.mem cs (v, w, c2) ->
      exists c3, Membership.mem (pruneDbmConstraints keep cs) (u, w, c3) /\ c3 <= c1 + c2) /\
    (forall p, Membership.mem trace p -> eval env p.1 = eval env p.2) /\
    safe env := by
  have h_pruned_sat : DbmSat env (pruneDbmConstraints keep cs) := by
    intro e he
    have hm := List.mem_filter.mp he
    exact h_sat e hm.1
  refine And.intro h_pruned_sat (And.intro ?_ (And.intro ?_ (h_safe h_pruned_sat)))
  . intro u v w c1 c2 hu hw h1 h2
    cases h_closed u v w c1 c2 h1 h2 with
    | intro c3 hc3 =>
      have h3 := hc3.1
      have hle := hc3.2
      refine Exists.intro c3 (And.intro (List.mem_filter.mpr (And.intro h3 ?_)) hle)
      simp [hu, hw]
  . intro p hp
    rw [h_id p hp]

/-- Universal 2D `SGEMM` tile bounds safety (`MR x NR` tile over `M x K` and `K x N`):
    for `i0 + mr <= m`, `j0 + nr <= n`, `k < kk`, `r < mr`, `c < nr`, all flattened
    buffer indices into `A[m * kk]`, `B[kk * n]`, and `C[m * n]` are strictly in bounds. -/
theorem sgemm_tile_bounds_safe
    (i0 j0 k r c mr nr m n kk : Nat)
    (hi : i0 + mr <= m)
    (hj : j0 + nr <= n)
    (hk : k < kk)
    (hr : r < mr)
    (hc : c < nr) :
    (i0 + r) * kk + k < m * kk /\
    k * n + (j0 + c) < kk * n /\
    (i0 + r) * n + (j0 + c) < m * n := by
  have hi_lt : i0 + r + 1 <= m := by omega
  have hj_lt : j0 + c + 1 <= n := by omega
  have hk_le : k + 1 <= kk := by omega
  refine And.intro ?_ (And.intro ?_ ?_)
  . calc
      (i0 + r) * kk + k < (i0 + r) * kk + kk := Nat.add_lt_add_left hk _
      _ = (i0 + r + 1) * kk := by rw [Nat.succ_mul]
      _ <= m * kk := Nat.mul_le_mul_right kk hi_lt
  . calc
      k * n + (j0 + c) < k * n + n := Nat.add_lt_add_left (by omega : j0 + c < n) _
      _ = (k + 1) * n := by rw [Nat.succ_mul]
      _ <= kk * n := Nat.mul_le_mul_right n hk_le
  . calc
      (i0 + r) * n + (j0 + c) < (i0 + r) * n + n := Nat.add_lt_add_left (by omega : j0 + c < n) _
      _ = (i0 + r + 1) * n := by rw [Nat.succ_mul]
      _ <= m * n := Nat.mul_le_mul_right n hi_lt

-- ============================================================================
-- 13. Carrier, Host-Barrier & Buffer Soundness: U64 i128 Carrier, HostEffect Top Galois,
--     and FloatApproxSafety vs BitExactQFBV Tier Separation
-- ============================================================================

/-- Signed 128-bit carrier bounds `[-(2^127), 2^127 - 1]`. -/
def i128CarrierMin : Int := -(2 ^ 127)
def i128CarrierMax : Int := 2 ^ 127 - 1

/-- Universal U64-in-i128 carrier soundness:
    every 64-bit unsigned bitvector `x : BitVec 64` embeds injectively into
    `[0, 2^64 - 1]` inside the signed 128-bit carrier `[-(2^127), 2^127 - 1]`,
    preserving exact unsigned strict and non-strict ordering (`BitVec.ult`,
    `BitVec.ule`). -/
theorem u64_i128_carrier_sound (x y : BitVec 64) :
    (0 : Int) <= (x.toNat : Int) /\
    (x.toNat : Int) <= (2 ^ 64 - 1 : Int) /\
    i128CarrierMin <= (x.toNat : Int) /\
    (x.toNat : Int) <= i128CarrierMax /\
    ((x.toNat : Int) = (y.toNat : Int) -> x = y) /\
    (BitVec.ult x y = true <-> (x.toNat : Int) < (y.toNat : Int)) /\
    (BitVec.ule x y = true <-> (x.toNat : Int) <= (y.toNat : Int)) := by
  have hx : x.toNat < 2 ^ 64 := x.isLt
  have hy : y.toNat < 2 ^ 64 := y.isLt
  have hmin : i128CarrierMin < 0 := by unfold i128CarrierMin; decide
  have hmax : (2 ^ 64 - 1 : Int) < i128CarrierMax := by unfold i128CarrierMax; decide
  refine And.intro (by omega) (And.intro (by omega) (And.intro (by omega) (And.intro (by omega)
    (And.intro ?_ (And.intro ?_ ?_)))))
  { intro heq
    apply BitVec.eq_of_toNat_eq
    omega }
  { unfold BitVec.ult
    simp only [decide_eq_true_eq]
    omega }
  { unfold BitVec.ule
    simp only [decide_eq_true_eq]
    omega }

/-- Concrete counterexample proving signed `i64` carrier interpretation is
    unsound for `U64` values with bit 63 set: `BitVec.ofNat 64 (2^63)` has
    negative `.toInt` (`< 0`) and flips `BitVec.slt` against `0`, whereas its
    unsigned value `.toNat` equals `2^63 >= 0`. -/
theorem u64_signed_i64_wrap_unsound :
    (BitVec.ofNat 64 (2 ^ 63)).toInt < 0 /\
    (BitVec.ofNat 64 (2 ^ 63)).toNat = 2 ^ 63 /\
    (0 : Int) <= ((BitVec.ofNat 64 (2 ^ 63)).toNat : Int) /\
    BitVec.ult (BitVec.ofNat 64 (2 ^ 63)) (BitVec.ofNat 64 0) = false /\
    BitVec.slt (BitVec.ofNat 64 (2 ^ 63)) (BitVec.ofNat 64 0) = true := by
  decide

/-- Abstract closed integer interval `[lo, hi]` inside the `i128` carrier. -/
structure CarrierInterval where
  lo : Int
  hi : Int
  deriving DecidableEq, Repr

/-- Concretization predicate: `v` lies inside `[iv.lo, iv.hi]`. -/
def CarrierInterval.contains (iv : CarrierInterval) (v : Int) : Prop :=
  iv.lo <= v /\ v <= iv.hi

/-- Lattice partial order on intervals (`a <= b` iff `[a.lo, a.hi] subset [b.lo, b.hi]`). -/
def CarrierInterval.le (a b : CarrierInterval) : Prop :=
  b.lo <= a.lo /\ a.hi <= b.hi

/-- Top element of the bounded domain `[domLo, domHi]`. -/
def hostDomainTop (domLo domHi : Int) : CarrierInterval :=
  { lo := domLo, hi := domHi }

/-- Sound abstract transfer for an `Option Int` value across `Op::HostEffect`:
    known constants map to singletons `[c, c]`, while unknown runtime payloads
    (`none`) map to `Top` (`[domLo, domHi]`). -/
def abstractOptionVal (domLo domHi : Int) (opt : Option Int) : CarrierInterval :=
  match opt with
  | some c => { lo := c, hi := c }
  | none => hostDomainTop domLo domHi

/-- Unsound counterfactual lowering that defaults unknown `Option Int` payloads
    (`none`) to `[0, 0]` (`ConstInt(0)`). -/
def badDefaultZeroOption (opt : Option Int) : CarrierInterval :=
  match opt with
  | some c => { lo := c, hi := c }
  | none => { lo := 0, hi := 0 }

/-- Galois soundness of mapping unknown `Op::HostEffect` runtime values to `Top`:
    1. Every value `v` in `[domLo, domHi]` is contained in `Top = [domLo, domHi]`;
    2. For any concrete predicate `P` over `[domLo, domHi]`, `P` is contained in
       `Top`, and any sub-interval `iv` inside `[domLo, domHi]` satisfies
       `iv <= Top` with monotone concretization (`iv.contains v -> Top.contains v`);
    3. `abstractOptionVal domLo domHi opt` soundly over-approximates every
       runtime value consistent with `opt` inside `[domLo, domHi]`. -/
theorem host_effect_top_galois_sound
    (domLo domHi : Int) :
    (forall v : Int, domLo <= v /\ v <= domHi ->
      (hostDomainTop domLo domHi).contains v) /\
    (forall (P : Int -> Prop),
      (forall v, P v -> domLo <= v /\ v <= domHi) ->
      (forall v, P v -> (hostDomainTop domLo domHi).contains v)) /\
    (forall (iv : CarrierInterval),
      domLo <= iv.lo -> iv.hi <= domHi ->
      iv.le (hostDomainTop domLo domHi) /\
      (forall v, iv.contains v -> (hostDomainTop domLo domHi).contains v)) /\
    (forall (opt : Option Int) (v : Int),
      domLo <= v /\ v <= domHi ->
      (match opt with | some c => v = c | none => True) ->
      (abstractOptionVal domLo domHi opt).contains v) := by
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ ?_))
  { intro v hv
    exact hv }
  { intro P hP v hv
    exact hP v hv }
  { intro iv hlo hhi
    refine And.intro (And.intro hlo hhi) (fun v hv => ?_)
    unfold CarrierInterval.contains at hv
    unfold CarrierInterval.contains hostDomainTop
    dsimp only
    omega }
  { intro opt v hv hmatch
    cases opt with
    | none => exact hv
    | some c =>
      subst hmatch
      exact And.intro (Int.le_refl _) (Int.le_refl _) }

/-- Concrete counterfactual proving that defaulting an unknown `Option` payload
    (`none`) to `0` (`[0, 0]`) is unsound on `v = 1`, whereas `Top` over any
    domain `[domLo, domHi]` containing `[0, 1]` soundly includes `v = 1`. -/
theorem const_zero_default_unsound
    (domLo domHi : Int)
    (hlo : domLo <= 0)
    (hhi : 1 <= domHi) :
    (domLo <= (1 : Int) /\ (1 : Int) <= domHi) /\
    (abstractOptionVal domLo domHi none).contains 1 /\
    Not ((badDefaultZeroOption none).contains 1) := by
  refine And.intro (And.intro (by omega) hhi) (And.intro ?_ ?_)
  { unfold abstractOptionVal hostDomainTop CarrierInterval.contains
    dsimp only
    exact And.intro (by omega) hhi }
  { intro hbad
    unfold badDefaultZeroOption CarrierInterval.contains at hbad
    dsimp only at hbad
    omega }

/-- Round-to-nearest-ties-to-even model at the 24-bit IEEE-754 binary32
    significand boundary `[2^24, 2^25)`: odd integers in `[2^24, 2^25)` round
    to the adjacent even integer (`2`-ULP spacing). -/
def roundEven24 (n : Int) : Int :=
  if n < 16777216 then
    n
  else if n % 2 = 0 then
    n
  else if (n - 1) % 4 = 0 then
    n - 1
  else
    n + 1

/-- Binary32 addition model over 24-bit significand rounding. -/
def f32Add24 (a b : Int) : Int :=
  roundEven24 (a + b)

/-- Binary32 fused multiply-add `fma(a, b, c)` (single rounding) vs unfused
    multiply-then-add (two roundings). -/
def f32Fma24 (a b c : Int) : Int :=
  roundEven24 (a * b + c)

def f32MulAdd24 (a b c : Int) : Int :=
  roundEven24 (roundEven24 (a * b) + c)

theorem roundEven24_error_le_one (n : Int) :
    -1 <= roundEven24 n - n /\ roundEven24 n - n <= 1 := by
  unfold roundEven24
  split
  { omega }
  { split
    { omega }
    { split <;> omega } }

/-- Kernel proof-tier classification partitioning bit-exact `QFBV` proofs,
    safety-certified bounded floating-point kernels, and `MIR` barrier kernels. -/
inductive KernelProofTier where
  | bitExactQFBV
  | floatApproxSafety
  | mirBarrierSafety
  deriving DecidableEq, Repr

/-- Abstract kernel specification paired with implementation, safety flag,
    effect/float indicators, and approximation tolerance. -/
structure KernelProfile (I : Type) where
  evalImpl : I -> Int
  evalSpec : I -> Int
  safetyCertified : Bool
  hasHostEffect : Bool
  hasFloatOps : Bool
  approxTolerance : Int

/-- Tier partition predicate: `bitExactQFBV` forbids host effects and float ops
    and demands exact semantic equality on every input; `floatApproxSafety`
    requires `hasHostEffect = false`, `hasFloatOps = true`, certified safety,
    and bounded approximation error `|impl - spec| <= approxTolerance`;
    `mirBarrierSafety` requires `hasHostEffect = true` and certified safety. -/
def SatisfiesTier {I : Type} (tier : KernelProofTier) (kp : KernelProfile I) : Prop :=
  match tier with
  | .bitExactQFBV =>
    kp.hasHostEffect = false /\
    kp.hasFloatOps = false /\
    kp.safetyCertified = true /\
    (forall x, kp.evalImpl x = kp.evalSpec x)
  | .floatApproxSafety =>
    kp.hasHostEffect = false /\
    kp.hasFloatOps = true /\
    kp.safetyCertified = true /\
    (forall x, -(kp.approxTolerance) <= kp.evalImpl x - kp.evalSpec x /\
      kp.evalImpl x - kp.evalSpec x <= kp.approxTolerance)
  | .mirBarrierSafety =>
    kp.hasHostEffect = true /\
    kp.safetyCertified = true

/-- Representative `sgemm_f32` FMA vs unfused multiply-add kernel profile. -/
def sgemmF32Kernel : KernelProfile (Prod Int (Prod Int Int)) where
  evalImpl := fun x => f32Fma24 x.1 x.2.1 x.2.2
  evalSpec := fun x => f32MulAdd24 x.1 x.2.1 x.2.2
  safetyCertified := true
  hasHostEffect := false
  hasFloatOps := true
  approxTolerance := 3

/-- Tier separation theorem for `sgemm_f32`:
    1. Binary32 addition is non-associative on `(2^24, 1, 1)` (`16777216 != 16777218`);
    2. Binary32 FMA differs from unfused `mul + add` on `(4097, 4097, 1)`
       (`16785410 != 16785408`);
    3. `BitExactQFBV` and `FloatApproxSafety` are mutually exclusive for every
       kernel profile (`Not (bitExact /\ floatApprox)` and distinct tiers);
    4. `sgemmF32Kernel` satisfies `FloatApproxSafety` (with tolerance `<= 3`)
       and CANNOT satisfy `BitExactQFBV` (both by tier predicate and by concrete
       non-bit-exact rounding discrepancy). -/
theorem sgemm_f32_float_tier_non_bitexact :
    Not (f32Add24 (f32Add24 16777216 1) 1 = f32Add24 16777216 (f32Add24 1 1)) /\
    Not (f32Fma24 4097 4097 1 = f32MulAdd24 4097 4097 1) /\
    Not (KernelProofTier.bitExactQFBV = KernelProofTier.floatApproxSafety) /\
    (forall {I : Type} (kp : KernelProfile I),
      Not (SatisfiesTier .bitExactQFBV kp /\ SatisfiesTier .floatApproxSafety kp)) /\
    SatisfiesTier .floatApproxSafety sgemmF32Kernel /\
    Not (SatisfiesTier .bitExactQFBV sgemmF32Kernel) := by
  have h_nonassoc :
      Not (f32Add24 (f32Add24 16777216 1) 1 = f32Add24 16777216 (f32Add24 1 1)) := by
    decide
  have h_fma_ne : Not (f32Fma24 4097 4097 1 = f32MulAdd24 4097 4097 1) := by
    decide
  have h_tier_ne : Not (KernelProofTier.bitExactQFBV = KernelProofTier.floatApproxSafety) := by
    decide
  have h_disjoint :
      forall {I : Type} (kp : KernelProfile I),
        Not (SatisfiesTier .bitExactQFBV kp /\ SatisfiesTier .floatApproxSafety kp) := by
    intro I kp hpair
    have hb := hpair.1
    have hf := hpair.2
    unfold SatisfiesTier at hb hf
    have hf0 : kp.hasFloatOps = false := hb.2.1
    have hf1 : kp.hasFloatOps = true := hf.2.1
    rw [hf0] at hf1
    cases hf1
  have h_sat_float : SatisfiesTier .floatApproxSafety sgemmF32Kernel := by
    refine And.intro rfl (And.intro rfl (And.intro rfl (fun x => ?_)))
    cases x with
    | mk a bc =>
      cases bc with
      | mk b c =>
        dsimp only [sgemmF32Kernel, f32Fma24, f32MulAdd24]
        have h1 := roundEven24_error_le_one (a * b + c)
        have h2 := roundEven24_error_le_one (a * b)
        have h3 := roundEven24_error_le_one (roundEven24 (a * b) + c)
        omega
  have h_not_bitexact : Not (SatisfiesTier .bitExactQFBV sgemmF32Kernel) := by
    intro hbit
    unfold SatisfiesTier at hbit
    have h_eq := hbit.2.2.2 (4097, 4097, 1)
    exact h_fma_ne h_eq
  exact And.intro h_nonassoc (And.intro h_fma_ne (And.intro h_tier_ne
    (And.intro h_disjoint (And.intro h_sat_float h_not_bitexact))))

-- ============================================================================
-- 14. Batch-Lift & Register-Zeroing Laws: 0D->1D Batch Lift, Zero-XOR Equiv,
--     SGEMM MR=6 x NR=16 x KC=64 Tile + B_pack Bounds, EVEX Int & FP FMA
-- ============================================================================

/-- Apply a pure 0D lane kernel `f : Nat -> A -> A` to batch slice `b` of width `stride`. -/
def applyBatchKernelAt {A : Type} (stride : Nat) (f : Nat -> A -> A)
    (b : Nat) (buf : Nat -> A) : Nat -> A :=
  fun idx =>
    if b * stride <= idx /\ idx < b * stride + stride then
      f (idx - b * stride) (buf idx)
    else
      buf idx

/-- Execute `nBatches` iterations of the batch-lifted `Op::Theta` loop. -/
def runBatchLoop {A : Type} (stride : Nat) (f : Nat -> A -> A) :
    Nat -> (Nat -> A) -> (Nat -> A)
  | 0, buf => buf
  | b + 1, buf => applyBatchKernelAt stride f b (runBatchLoop stride f b buf)

private theorem runBatchLoop_preserves_ge {A : Type} (stride : Nat) (f : Nat -> A -> A)
    (n idx : Nat) (buf : Nat -> A) (hge : n * stride <= idx) :
    runBatchLoop stride f n buf idx = buf idx := by
  induction n with
  | zero => rfl
  | succ k ih =>
    unfold runBatchLoop applyBatchKernelAt
    have hk_le : k * stride <= idx := by
      have h1 : k * stride <= (k + 1) * stride := Nat.mul_le_mul_right stride (Nat.le_succ k)
      exact Nat.le_trans h1 hge
    have hnot : Not (k * stride <= idx /\ idx < k * stride + stride) := by
      intro hpair
      have hsucc : (k + 1) * stride = k * stride + stride := Nat.succ_mul k stride
      omega
    simp only [hnot, reduceIte]
    exact ih hk_le

private theorem runBatchLoop_preserves_above {A : Type} (stride : Nat) (f : Nat -> A -> A)
    (n b k : Nat) (buf : Nat -> A) (hb : n <= b) (_hk : k < stride) :
    runBatchLoop stride f n buf (b * stride + k) = buf (b * stride + k) := by
  apply runBatchLoop_preserves_ge
  have h1 : n * stride <= b * stride := Nat.mul_le_mul_right stride hb
  omega

/-- General 0D-to-1D `Op::Theta` batch-lift soundness:
    1. Every rebased index `b * stride + k` is strictly below `nBatches * stride`;
    2. Distinct batches map to strictly disjoint buffer slices;
    3. Every element `(b, k)` after `runBatchLoop` equals `f k (buf (b * stride + k))`;
    4. All indices at or above `nBatches * stride` remain unchanged. -/
theorem batch_lift_0d_to_1d_sound :
    (forall (b nBatches stride k : Nat),
      b < nBatches -> k < stride -> b * stride + k < nBatches * stride) /\
    (forall (b1 b2 stride k1 k2 : Nat),
      k1 < stride -> k2 < stride ->
      b1 * stride + k1 = b2 * stride + k2 -> b1 = b2 /\ k1 = k2) /\
    (forall {A : Type} (nBatches stride : Nat) (f : Nat -> A -> A)
      (buf : Nat -> A) (b k : Nat),
      b < nBatches -> k < stride ->
      runBatchLoop stride f nBatches buf (b * stride + k) = f k (buf (b * stride + k))) /\
    (forall {A : Type} (nBatches stride : Nat) (f : Nat -> A -> A)
      (buf : Nat -> A) (idx : Nat),
      nBatches * stride <= idx ->
      runBatchLoop stride f nBatches buf idx = buf idx) := by
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ ?_))
  . intro b nBatches stride k hb hk
    have h1 : (b + 1) * stride <= nBatches * stride := Nat.mul_le_mul_right stride hb
    rw [Nat.succ_mul] at h1
    omega
  . intro b1 b2 stride k1 k2 hk1 hk2 heq
    have hb : b1 = b2 := by
      rcases Nat.lt_trichotomy b1 b2 with hlt | rfl | hgt
      . have h1 : (b1 + 1) * stride <= b2 * stride := Nat.mul_le_mul_right stride hlt
        rw [Nat.succ_mul] at h1
        omega
      . rfl
      . have h1 : (b2 + 1) * stride <= b1 * stride := Nat.mul_le_mul_right stride hgt
        rw [Nat.succ_mul] at h1
        omega
    subst hb
    exact And.intro rfl (by omega)
  . intro A nBatches stride f buf b k hb hk
    induction nBatches with
    | zero => omega
    | succ m ih =>
      unfold runBatchLoop applyBatchKernelAt
      by_cases hbm : b = m
      . subst hbm
        have hin : b * stride <= b * stride + k /\ b * stride + k < b * stride + stride := by
          omega
        simp only [hin.1, hin.2, and_self, ite_true]
        have hsub : b * stride + k - b * stride = k := by omega
        rw [hsub]
        rw [runBatchLoop_preserves_above stride f b b k buf (Nat.le_refl b) hk]
      . have hb_lt : b < m := by omega
        have hnot : Not (m * stride <= b * stride + k /\ b * stride + k < m * stride + stride) := by
          intro hpair
          have h1 : (b + 1) * stride <= m * stride := Nat.mul_le_mul_right stride hb_lt
          rw [Nat.succ_mul] at h1
          omega
        simp only [hnot, ite_false]
        exact ih hb_lt
  . intro A nBatches stride f buf idx hge
    exact runBatchLoop_preserves_ge stride f nBatches idx buf hge

/-- Parametric bitvector zero-XOR equality equivalence (`(x ^^^ y = 0#w) <-> x = y`,
    unsigned `<u 1` equivalence for `byte_cmp_ct_128`, and `{0, 1}` mask identity). -/
theorem eq_zero_xor_iff_eq (w : Nat) (hw : 0 < w) (x y : BitVec w) :
    ((x ^^^ y = 0#w) <-> x = y) /\
    ((BitVec.ult (x ^^^ y) 1#w = true) <-> x = y) /\
    ((if x ^^^ y = 0#w then (1 : Nat) else 0) = (if x = y then 1 else 0)) := by
  have hxor : (x ^^^ y = 0#w) <-> x = y := BitVec.xor_eq_zero_iff
  have hpow : 1 < 2 ^ w := by
    have h2 : 2 ^ 1 <= 2 ^ w := Nat.pow_le_pow_right (by omega) hw
    omega
  have hult : (BitVec.ult (x ^^^ y) 1#w = true) <-> x = y := by
    have h1 : (1#w).toNat = 1 := by
      simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hpow]
    have hdef : BitVec.ult (x ^^^ y) 1#w = decide ((x ^^^ y).toNat < (1#w).toNat) := rfl
    rw [hdef, h1, decide_eq_true_eq]
    constructor
    . intro hlt
      have hz : (x ^^^ y).toNat = 0 := by omega
      have h0 : x ^^^ y = 0#w := by
        apply BitVec.eq_of_toNat_eq
        simp [hz]
      exact hxor.mp h0
    . intro hxy
      subst hxy
      have hz : x ^^^ x = 0#w := BitVec.xor_self
      rw [hz]
      simp
  have hite : (if x ^^^ y = 0#w then (1 : Nat) else 0) = (if x = y then 1 else 0) := by
    by_cases hxy : x = y
    . simp [hxy]
    . have hx0 : Not (x ^^^ y = 0#w) := fun h => hxy (hxor.mp h)
      simp [hxy, hx0]
  exact And.intro hxor (And.intro hult hite)

/-- Cache-blocked `MR=6 x NR=16 x KC=64` SGEMM tile and `B_pack` scratch-panel bounds safety:
    guarantees all flattened `A[m*kk]`, `B[kk*n]`, `C[m*n]` accesses and all 4-byte /
    32-byte `B_pack` scratch accesses stay strictly inside `4096` bytes. -/
theorem sgemm_mr6_nr16_tile_bounds_safe
    (i0 j0 k0 k r c mr nr kc m n kk : Nat)
    (_hmr : mr <= 6) (hnr : nr <= 16) (hkc : kc <= 64)
    (hi : i0 + mr <= m) (hj : j0 + nr <= n) (hk0 : k0 + kc <= kk)
    (hr : r < mr) (hc : c < nr) (hk : k < kc) :
    (i0 + r) * kk + (k0 + k) < m * kk /\
    (k0 + k) * n + (j0 + c) < kk * n /\
    (i0 + r) * n + (j0 + c) < m * n /\
    k * 16 + c < 64 * 16 /\
    (k * 16 + c) * 4 + 4 <= 4096 /\
    (forall c0, c0 = 0 \/ c0 = 8 -> (k * 16 + c0) * 4 + 32 <= 4096) := by
  have hi_lt : i0 + r + 1 <= m := by omega
  have hj_lt : j0 + c + 1 <= n := by omega
  have hk_lt : k0 + k + 1 <= kk := by omega
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ ?_))))
  . calc
      (i0 + r) * kk + (k0 + k) < (i0 + r) * kk + kk := Nat.add_lt_add_left hk_lt _
      _ = (i0 + r + 1) * kk := by rw [Nat.succ_mul]
      _ <= m * kk := Nat.mul_le_mul_right kk hi_lt
  . calc
      (k0 + k) * n + (j0 + c) < (k0 + k) * n + n := Nat.add_lt_add_left (by omega : j0 + c < n) _
      _ = (k0 + k + 1) * n := by rw [Nat.succ_mul]
      _ <= kk * n := Nat.mul_le_mul_right n hk_lt
  . calc
      (i0 + r) * n + (j0 + c) < (i0 + r) * n + n := Nat.add_lt_add_left (by omega : j0 + c < n) _
      _ = (i0 + r + 1) * n := by rw [Nat.succ_mul]
      _ <= m * n := Nat.mul_le_mul_right n hi_lt
  . omega
  . omega
  . intro c0 hc0
    rcases hc0 with rfl | rfl <;> omega

/-- Supported 512-bit AVX-512 EVEX 32-bit integer lane operations. -/
inductive EvexInt32LaneOp where
  | vpaddd
  | vpsubd
  | vpxord
  | vpandd
  | vpord
  | vpmulld
  | vpbroadcastd
  | vmovdqu32
  deriving DecidableEq, Repr

/-- Exact 32-bit lane semantics for 16-lane AVX-512 EVEX integer ops. -/
def evalEvexInt32Lane (op : EvexInt32LaneOp) (a b : Nat -> BitVec 32) (lane : Nat) : BitVec 32 :=
  match op with
  | .vpaddd => a lane + b lane
  | .vpsubd => a lane - b lane
  | .vpxord => a lane ^^^ b lane
  | .vpandd => a lane &&& b lane
  | .vpord => a lane ||| b lane
  | .vpmulld => a lane * b lane
  | .vpbroadcastd => a 0
  | .vmovdqu32 => a lane

/-- Supported 512-bit AVX-512 EVEX 64-bit integer lane operations. -/
inductive EvexInt64LaneOp where
  | vpaddq
  | vpsubq
  | vpxorq
  | vpbroadcastq
  | vmovdqu64
  deriving DecidableEq, Repr

/-- Exact 64-bit lane semantics for 8-lane AVX-512 EVEX integer ops. -/
def evalEvexInt64Lane (op : EvexInt64LaneOp) (a b : Nat -> BitVec 64) (lane : Nat) : BitVec 64 :=
  match op with
  | .vpaddq => a lane + b lane
  | .vpsubq => a lane - b lane
  | .vpxorq => a lane ^^^ b lane
  | .vpbroadcastq => a 0
  | .vmovdqu64 => a lane

/-- Soundness of 512-bit EVEX integer `BitVec` lanes combined with IEEE-754 single-rounding
    `Op::Fma -> vfmadd231ps` vs double-rounding, reassociated k-tiling, and `vfnmadd231ps`:
    1. Every 512-bit EVEX integer op (`vpaddd/q`, `vpsubd/q`, `vpxord/q`, `vpandd`, `vpord`,
       `vpmulld`, `vpbroadcastd/q`, `vmovdqu32/64`) is bit-exact lane-by-lane;
    2. Same-order `Op::Fma` matches single-rounding `f32Fma24` (`|err| <= 1` on `a*b+c`);
    3. Single-rounding `f32Fma24` differs from double-rounding `f32MulAdd24` on `(4097, 4097, 1)`;
    4. Binary32 addition is non-associative on `(16777216, 1, 1)` (no bit-exact k-tiling);
    5. `vfnmadd231ps` (`roundEven24 (-(a*b)+c)`) differs from `vfmadd231ps` (`f32Fma24 a b c`). -/
theorem evex_int_and_fp_fma_sound :
    (forall (a b : Nat -> BitVec 32) (lane : Nat),
      lane < 16 ->
      evalEvexInt32Lane .vpaddd a b lane = a lane + b lane /\
      evalEvexInt32Lane .vpsubd a b lane = a lane - b lane /\
      evalEvexInt32Lane .vpxord a b lane = a lane ^^^ b lane /\
      evalEvexInt32Lane .vpandd a b lane = a lane &&& b lane /\
      evalEvexInt32Lane .vpord a b lane = a lane ||| b lane /\
      evalEvexInt32Lane .vpmulld a b lane = a lane * b lane /\
      evalEvexInt32Lane .vpbroadcastd a b lane = a 0 /\
      evalEvexInt32Lane .vmovdqu32 a b lane = a lane) /\
    (forall (a b : Nat -> BitVec 64) (lane : Nat),
      lane < 8 ->
      evalEvexInt64Lane .vpaddq a b lane = a lane + b lane /\
      evalEvexInt64Lane .vpsubq a b lane = a lane - b lane /\
      evalEvexInt64Lane .vpxorq a b lane = a lane ^^^ b lane /\
      evalEvexInt64Lane .vpbroadcastq a b lane = a 0 /\
      evalEvexInt64Lane .vmovdqu64 a b lane = a lane) /\
    (forall (a b c : Int),
      -1 <= f32Fma24 a b c - (a * b + c) /\ f32Fma24 a b c - (a * b + c) <= 1) /\
    Not (f32Fma24 4097 4097 1 = f32MulAdd24 4097 4097 1) /\
    Not (f32Add24 (f32Add24 16777216 1) 1 = f32Add24 16777216 (f32Add24 1 1)) /\
    Not (roundEven24 (-(1 * 1) + 1) = f32Fma24 1 1 1) := by
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ ?_))))
  . intro a b lane _
    exact And.intro rfl (And.intro rfl (And.intro rfl (And.intro rfl (And.intro rfl (And.intro rfl (And.intro rfl rfl))))))
  . intro a b lane _
    exact And.intro rfl (And.intro rfl (And.intro rfl (And.intro rfl rfl)))
  . intro a b c
    exact roundEven24_error_le_one (a * b + c)
  . decide
  . decide
  . decide

-- ============================================================================
-- 14. Branchless Associative Monoid Chunk Folding & ASCII OR Scan Soundness
-- ============================================================================

/-- Structural-fuel chunked fold helper: folds `chunks` contiguous `W`-element
    chunks into `acc` using `op`, then folds the remaining tail elements. -/
def monoidChunkFoldLoop {A : Type} (W chunks : Nat) (op : A -> A -> A) (e acc : A)
    (xs : List A) : A :=
  match chunks with
  | 0 => List.foldl op acc xs
  | m + 1 =>
    monoidChunkFoldLoop W m op e (op acc (List.foldl op e (xs.take W))) (xs.drop W)

/-- Strip-mined `W`-wide chunked fold followed by scalar tail epilogue. -/
def monoidChunkFold {A : Type} (W : Nat) (op : A -> A -> A) (e : A) (xs : List A) : A :=
  if W = 0 then List.foldl op e xs
  else monoidChunkFoldLoop W (xs.length / W) op e e xs

theorem foldl_append_eq {A : Type} (op : A -> A -> A) (acc : A) (xs ys : List A) :
    List.foldl op acc (xs ++ ys) = List.foldl op (List.foldl op acc xs) ys := by
  induction xs generalizing acc with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.cons_append, List.foldl_cons]
    exact ih (op acc x)

theorem foldl_monoid_shift {A : Type} (op : A -> A -> A) (e : A)
    (h_left_id : forall x, op e x = x)
    (h_right_id : forall x, op x e = x)
    (h_assoc : forall a b c, op (op a b) c = op a (op b c))
    (acc : A) (xs : List A) :
    List.foldl op acc xs = op acc (List.foldl op e xs) := by
  induction xs generalizing acc with
  | nil =>
    simp only [List.foldl_nil]
    exact (h_right_id acc).symm
  | cons x xs ih =>
    simp only [List.foldl_cons, h_left_id]
    rw [ih (op acc x), ih x, h_assoc]

theorem monoid_chunk_fold_loop_eq
    {A : Type} (W chunks : Nat) (op : A -> A -> A) (e : A)
    (h_left_id : forall x, op e x = x)
    (h_right_id : forall x, op x e = x)
    (h_assoc : forall a b c, op (op a b) c = op a (op b c))
    (acc : A) (xs : List A) :
    monoidChunkFoldLoop W chunks op e acc xs = List.foldl op acc xs := by
  induction chunks generalizing acc xs with
  | zero => rfl
  | succ m ih =>
    unfold monoidChunkFoldLoop
    rw [ih]
    rw [<- foldl_monoid_shift op e h_left_id h_right_id h_assoc acc (xs.take W)]
    rw [<- foldl_append_eq op acc (xs.take W) (xs.drop W), List.take_append_drop]

/-- Universal chunk-plus-tail equivalence for any associative monoid `(A, op, e)`:
    folding `xs` in `W`-element chunks plus tail equals scalar `List.foldl` for ALL
    chunk widths `W` and ALL input lengths `N = xs.length`. -/
theorem assoc_monoid_chunk_fold_eq
    {A : Type} (W : Nat) (op : A -> A -> A) (e : A)
    (h_left_id : forall x, op e x = x)
    (h_right_id : forall x, op x e = x)
    (h_assoc : forall a b c, op (op a b) c = op a (op b c))
    (xs : List A) :
    monoidChunkFold W op e xs = List.foldl op e xs := by
  unfold monoidChunkFold
  by_cases hW : W = 0
  . simp [hW]
  . simp only [hW, reduceIte]
    exact monoid_chunk_fold_loop_eq W (xs.length / W) op e h_left_id h_right_id h_assoc e xs

/-- Negative knockout: non-associative subtraction (`Int.sub`) breaks both
    associativity and `W`-element chunked fold equivalence. -/
theorem assoc_monoid_sub_knockout :
    Not (Int.sub (Int.sub 1 1) 1 = Int.sub 1 (Int.sub 1 1)) /\
    Not (monoidChunkFold 2 Int.sub 0 [1, 2, 3, 4] = List.foldl Int.sub 0 [1, 2, 3, 4]) := by
  decide

theorem bv8_or_and_distrib (a b m : BitVec 8) :
    (a ||| b) &&& m = (a &&& m) ||| (b &&& m) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _hi
  simp [Bool.and_or_distrib_right]

theorem bv8_or_eq_zero_iff (a b : BitVec 8) :
    a ||| b = 0#8 <-> a = 0#8 /\ b = 0#8 := by
  constructor
  . intro h
    constructor
    . apply BitVec.eq_of_getLsbD_eq
      intro i _hi
      have hi_or := congrArg (fun v => v.getLsbD i) h
      simp at hi_or
      simp [hi_or.1]
    . apply BitVec.eq_of_getLsbD_eq
      intro i _hi
      have hi_or := congrArg (fun v => v.getLsbD i) h
      simp at hi_or
      simp [hi_or.2]
  . intro hab; have ha := hab.1; have hb := hab.2
    subst ha hb
    rfl

theorem bv8_zero_or (x : BitVec 8) : 0#8 ||| x = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _hi
  simp

theorem bv8_or_zero (x : BitVec 8) : x ||| 0#8 = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _hi
  simp

theorem bv8_or_assoc (a b c : BitVec 8) : (a ||| b) ||| c = a ||| (b ||| c) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _hi
  simp [Bool.or_assoc]

theorem branchless_ascii_or_fold_aux (acc : BitVec 8) (bs : List (BitVec 8)) :
    (List.foldl (. ||| .) acc bs) &&& 0x80#8 = 0#8 <->
      (acc &&& 0x80#8 = 0#8 /\ forall b, Membership.mem bs b -> b &&& 0x80#8 = 0#8) := by
  induction bs generalizing acc with
  | nil =>
    simp
  | cons b rest ih =>
    simp only [List.foldl_cons, List.mem_cons, forall_eq_or_imp]
    rw [ih (acc ||| b), bv8_or_and_distrib, bv8_or_eq_zero_iff, and_assoc]

/-- Exact algebraic soundness of branchless `vpor` + `vpmovmskb` UTF-8 ASCII scan:
    1. Scalar bitwise-OR fold has bit 7 clear iff every byte in `bs` has bit 7 clear;
    2. Strip-mined `W`-chunked bitwise-OR fold (`monoidChunkFold`) has bit 7 clear
       iff every byte in `bs` has bit 7 clear;
    3. Negative knockout: `[0x41, 0x80, 0x42]` fails the `0x80` high-bit check. -/
theorem branchless_ascii_or_sound :
    (forall (bs : List (BitVec 8)),
      (List.foldl (. ||| .) 0#8 bs) &&& 0x80#8 = 0#8 <->
        forall b, Membership.mem bs b -> b &&& 0x80#8 = 0#8) /\
    (forall (W : Nat) (bs : List (BitVec 8)),
      (monoidChunkFold W (. ||| .) 0#8 bs) &&& 0x80#8 = 0#8 <->
        forall b, Membership.mem bs b -> b &&& 0x80#8 = 0#8) /\
    Not ((List.foldl (. ||| .) 0#8 [0x41#8, 0x80#8, 0x42#8]) &&& 0x80#8 = 0#8) := by
  refine And.intro ?_ (And.intro ?_ ?_)
  . intro bs
    rw [branchless_ascii_or_fold_aux 0#8 bs]
    simp
  . intro W bs
    rw [assoc_monoid_chunk_fold_eq W (. ||| .) 0#8 bv8_zero_or bv8_or_zero bv8_or_assoc bs]
    rw [branchless_ascii_or_fold_aux 0#8 bs]
    simp
  . decide

-- ============================================================================
-- 17. Affine MemSliceToken Commutation Soundness & Knockouts
-- ============================================================================

inductive EffectAccess where
  | readOnly
  | mutNoAlias
  | hostIo
  deriving DecidableEq, Repr

structure MemSliceToken where
  aliasGroup : Nat
  access : EffectAccess
  deriving DecidableEq, Repr

def effectsCommute (a b : MemSliceToken) : Bool :=
  match a.access, b.access with
  | .hostIo, _ => false
  | _, .hostIo => false
  | .readOnly, .readOnly => true
  | _, _ => !(a.aliasGroup == b.aliasGroup)

def applySliceMem {V : Type} (tok : MemSliceToken) (upd : V -> V) (mem : Nat -> V) :
    Nat -> V :=
  match tok.access with
  | .readOnly => mem
  | .mutNoAlias => fun g => if g == tok.aliasGroup then upd (mem g) else mem g
  | .hostIo => mem

def readSliceMem {V : Type} (tok : MemSliceToken) (mem : Nat -> V) : V :=
  mem tok.aliasGroup

theorem disjoint_mem_slice_commute_sound
    {V : Type}
    (a b : MemSliceToken)
    (fa fb : V -> V)
    (mem : Nat -> V)
    (h_comm : effectsCommute a b = true) :
    applySliceMem a fa (applySliceMem b fb mem) =
      applySliceMem b fb (applySliceMem a fa mem) /\
    readSliceMem b (applySliceMem a fa mem) = readSliceMem b mem /\
    readSliceMem a (applySliceMem b fb mem) = readSliceMem a mem := by
  cases ha : a.access <;> cases hb : b.access <;>
    simp [effectsCommute, ha, hb] at h_comm
  case readOnly.readOnly =>
    simp [applySliceMem, readSliceMem, ha, hb]
  case readOnly.mutNoAlias =>
    simp [applySliceMem, readSliceMem, ha, hb, h_comm]
  case mutNoAlias.readOnly =>
    simp [applySliceMem, readSliceMem, ha, hb, Ne.symm h_comm]
  case mutNoAlias.mutNoAlias =>
    refine And.intro ?_ (And.intro ?_ ?_)
    . funext g
      by_cases hga : g = a.aliasGroup
      . subst hga
        simp [applySliceMem, ha, hb, h_comm]
      . by_cases hgb : g = b.aliasGroup
        . subst hgb
          simp [applySliceMem, ha, hb, Ne.symm h_comm]
        . simp [applySliceMem, ha, hb, hga, hgb]
    . simp [applySliceMem, readSliceMem, ha, Ne.symm h_comm]
    . simp [applySliceMem, readSliceMem, hb, h_comm]

theorem overlapping_mem_slice_not_commute :
    effectsCommute (MemSliceToken.mk 1 .mutNoAlias) (MemSliceToken.mk 1 .mutNoAlias) = false /\
    effectsCommute (MemSliceToken.mk 1 .mutNoAlias) (MemSliceToken.mk 1 .readOnly) = false /\
    effectsCommute (MemSliceToken.mk 1 .readOnly) (MemSliceToken.mk 1 .mutNoAlias) = false /\
    Not (readSliceMem (MemSliceToken.mk 1 .readOnly)
          (applySliceMem (MemSliceToken.mk 1 .mutNoAlias) (fun _ => (42 : Nat)) (fun _ => 0)) =
         readSliceMem (MemSliceToken.mk 1 .readOnly) (fun _ => (0 : Nat))) := by
  decide

theorem host_io_barrier_not_commute :
    (forall (g : Nat) (acc : EffectAccess),
      effectsCommute (MemSliceToken.mk g acc) (MemSliceToken.mk 0 .hostIo) = false) /\
    (forall (g : Nat) (acc : EffectAccess),
      effectsCommute (MemSliceToken.mk 0 .hostIo) (MemSliceToken.mk g acc) = false) := by
  constructor
  . intro g acc
    cases acc <;> rfl
  . intro g acc
    cases acc <;> rfl

-- ============================================================================
-- 18. Pure-DAG Interprocedural SCC Inline Soundness & Knockouts
-- ============================================================================

def pureCalleeIso {n : Nat} (gNodes : Fin n -> Nat) (cNodes : Nat -> Nat) (phi : Fin n -> Nat) : Prop :=
  (forall i : Fin n, cNodes (phi i) = gNodes i) /\
  (forall i j : Fin n, phi i = phi j -> i = j)

def disjointMutBufMap {m : Nat} (isMut : Fin m -> Bool) (bufMap : Fin m -> Nat)
    (groupOf : Nat -> Nat) : Prop :=
  forall i j : Fin m, Not (i = j) -> (isMut i = true \/ isMut j = true) ->
    Not (bufMap i = bufMap j) /\ Not (groupOf (bufMap i) = groupOf (bufMap j))

def bufTok {m : Nat} (isMut : Fin m -> Bool) (bufMap : Fin m -> Nat)
    (groupOf : Nat -> Nat) (i : Fin m) : MemSliceToken :=
  MemSliceToken.mk (groupOf (bufMap i)) (if isMut i then .mutNoAlias else .readOnly)

theorem applySliceMem_preserves_unmapped {V : Type} (tok : MemSliceToken) (f : V -> V)
    (mem : Nat -> V) (u : Nat) (h_ne : Not (u = tok.aliasGroup)) :
    applySliceMem tok f mem u = mem u := by
  cases h_acc : tok.access <;> simp [applySliceMem, h_acc]
  intro h_eq
  exact False.elim (h_ne h_eq)

theorem pure_dag_inline_sound
    {n m : Nat} {V : Type}
    (gNodes : Fin n -> Nat) (cNodes : Nat -> Nat) (phi : Fin n -> Nat)
    (isMut : Fin m -> Bool) (bufMap : Fin m -> Nat) (groupOf : Nat -> Nat)
    (h_iso : pureCalleeIso gNodes cNodes phi)
    (h_buf : disjointMutBufMap isMut bufMap groupOf)
    (fi fj : V -> V) (mem : Nat -> V)
    (i j : Fin m) (h_ne : Not (i = j)) (u : Nat)
    (h_unmapped : Not (u = groupOf (bufMap i)) /\ Not (u = groupOf (bufMap j))) :
    (forall k : Fin n, cNodes (phi k) = gNodes k) /\
    applySliceMem (bufTok isMut bufMap groupOf i) fi
      (applySliceMem (bufTok isMut bufMap groupOf j) fj mem) =
    applySliceMem (bufTok isMut bufMap groupOf j) fj
      (applySliceMem (bufTok isMut bufMap groupOf i) fi mem) /\
    applySliceMem (bufTok isMut bufMap groupOf i) fi
      (applySliceMem (bufTok isMut bufMap groupOf j) fj mem) u = mem u := by
  refine And.intro h_iso.1 (And.intro ?_ ?_)
  . have h_comm : effectsCommute (bufTok isMut bufMap groupOf i)
        (bufTok isMut bufMap groupOf j) = true := by
      cases hi : isMut i <;> cases hj : isMut j
      . simp [bufTok, effectsCommute, hi, hj]
      . have h_g := (h_buf i j h_ne (Or.inr hj)).2
        simp [bufTok, effectsCommute, hi, hj, h_g]
      . have h_g := (h_buf i j h_ne (Or.inl hi)).2
        simp [bufTok, effectsCommute, hi, hj, h_g]
      . have h_g := (h_buf i j h_ne (Or.inl hi)).2
        simp [bufTok, effectsCommute, hi, hj, h_g]
    exact (disjoint_mem_slice_commute_sound
      (bufTok isMut bufMap groupOf i) (bufTok isMut bufMap groupOf j) fi fj mem h_comm).1
  . rw [applySliceMem_preserves_unmapped _ fi _ u h_unmapped.1]
    exact applySliceMem_preserves_unmapped _ fj mem u h_unmapped.2

theorem mutated_callee_or_aliased_buf_not_sound :
    Not (pureCalleeIso
      (fun (i : Fin 2) => if i.val = 0 then 10 else 20)
      (fun (k : Nat) => if k = 5 then 11 else 20)
      (fun (i : Fin 2) => i.val + 5)) /\
    Not (disjointMutBufMap (m := 2) (fun _ => true) (fun _ => 1) (fun x => x)) /\
    effectsCommute (MemSliceToken.mk 1 .mutNoAlias) (MemSliceToken.mk 1 .mutNoAlias) = false /\
    Not (readSliceMem (MemSliceToken.mk 1 .mutNoAlias)
      (applySliceMem (MemSliceToken.mk 1 .mutNoAlias) (fun _ => (99 : Nat))
        (applySliceMem (MemSliceToken.mk 1 .mutNoAlias) (fun _ => 42) (fun _ => 0))) = 42) := by
  refine And.intro ?_ (And.intro ?_ (And.intro rfl ?_))
  . intro h_iso
    have h0 := h_iso.1 (Fin.mk 0 (by decide))
    simp at h0
  . intro h_buf
    have h01 := (h_buf (Fin.mk 0 (by decide)) (Fin.mk 1 (by decide)) (by decide) (Or.inl rfl)).1
    exact h01 rfl
  . decide

-- ============================================================================
-- 19. Pigeonhole Spill Lower Bound & Chordal Simplicial 0-Spill Optimality
-- ============================================================================

def IsClique {n : Nat} (adj : Fin n -> Fin n -> Bool) (S : List (Fin n)) : Prop :=
  S.Nodup /\
  forall u, Membership.mem S u -> forall v, Membership.mem S v -> u != v -> adj u v = true

def ValidColoring {n k : Nat} (adj : Fin n -> Fin n -> Bool)
    (color : Fin n -> Option (Fin k)) (spilled : Fin n -> Bool) : Prop :=
  (forall v, spilled v = false <-> (color v).isSome) /\
  (forall u v c, adj u v = true -> color u = some c -> color v = some c -> False)

theorem nodup_subset_length_le {alpha : Type} [DecidableEq alpha] :
    forall (L pool : List alpha),
      L.Nodup ->
      (forall x, Membership.mem L x -> Membership.mem pool x) ->
      L.length <= pool.length
  | [], _pool, _hnd, _hsub => Nat.zero_le _
  | a :: rest, pool, hnd, hsub => by
      have ha_mem : Membership.mem pool a := hsub a (by simp)
      have hnd_rest : rest.Nodup := (List.nodup_cons.mp hnd).2
      have ha_notin : Not (Membership.mem rest a) := (List.nodup_cons.mp hnd).1
      have hsub_erase : forall x, Membership.mem rest x -> Membership.mem (pool.erase a) x := by
        intro x hx
        have hne : x != a := by
          by_cases hxa : x = a
          . subst hxa
            exact False.elim (ha_notin hx)
          . exact bne_iff_ne.mpr hxa
        exact List.mem_erase_of_ne (bne_iff_ne.mp hne) |>.mpr (hsub x (by simp [hx]))
      have hle_rest : rest.length <= (pool.erase a).length :=
        nodup_subset_length_le rest (pool.erase a) hnd_rest hsub_erase
      have h_len_erase : (pool.erase a).length + 1 = pool.length := by
        have h1 : (pool.erase a).length = pool.length - 1 := List.length_erase_of_mem ha_mem
        have hpos : 0 < pool.length := List.length_pos_of_mem ha_mem
        omega
      simp only [List.length_cons]
      omega

theorem filter_partition_length {alpha : Type} (p : alpha -> Bool) :
    forall (L : List alpha),
      L.length = (L.filter p).length + (L.filter (fun x => !(p x))).length
  | [] => rfl
  | a :: rest => by
      have ih := filter_partition_length p rest
      cases hpa : p a <;> simp [hpa] <;> omega

theorem nodup_filter {alpha : Type} (p : alpha -> Bool) :
    forall {L : List alpha}, L.Nodup -> (L.filter p).Nodup
  | [], h => h
  | a :: rest, h => by
      have hnd_a := List.nodup_cons.mp h
      have ih := nodup_filter p hnd_a.2
      cases hpa : p a
      . simp [hpa, ih]
      . simp only [List.filter_cons, hpa, ite_true, List.nodup_cons]
        refine And.intro ?_ ih
        intro hmem
        exact hnd_a.1 (List.mem_filter.mp hmem).1

theorem filterMap_length_eq_of_isSome {alpha beta : Type} (f : alpha -> Option beta) :
    forall (L : List alpha),
      (forall x, Membership.mem L x -> (f x).isSome = true) ->
      (L.filterMap f).length = L.length
  | [], _ => rfl
  | a :: rest, hsome => by
      have ha : (f a).isSome = true := hsome a (by simp)
      cases hfa : f a with
      | none => simp [hfa] at ha
      | some _ =>
          have ih := filterMap_length_eq_of_isSome f rest (fun x hx => hsome x (by simp [hx]))
          simp [hfa, ih]

theorem filterMap_nodup_clique
    {n K : Nat} (adj : Fin n -> Fin n -> Bool)
    (S : List (Fin n)) (h_clq : IsClique adj S)
    (color : Fin n -> Option (Fin K)) (spilled : Fin n -> Bool)
    (h_val : ValidColoring adj color spilled) :
    forall (L : List (Fin n)),
      L.Nodup ->
      (forall v, Membership.mem L v -> Membership.mem S v /\ spilled v = false) ->
      (L.filterMap color).Nodup
  | [], _hnd, _hprop => List.nodup_nil
  | v :: rest, hnd, hprop => by
      have hnd_v := List.nodup_cons.mp hnd
      have hv_prop := hprop v (by simp)
      have hv_some : (color v).isSome = true := (h_val.1 v).mp hv_prop.2
      cases hc : color v with
      | none => simp [hc] at hv_some
      | some c =>
          have ih := filterMap_nodup_clique adj S h_clq color spilled h_val rest hnd_v.2
            (fun w hw => hprop w (by simp [hw]))
          simp only [List.filterMap_cons, hc, List.nodup_cons]
          refine And.intro ?_ ih
          intro hmem
          cases List.mem_filterMap.mp hmem with
          | intro w hw =>
              have hw_mem := hw.1
              have hw_col := hw.2
              have hw_prop := hprop w (by simp [hw_mem])
              have hne : v != w := by
                by_cases hvw : v = w
                . subst hvw
                  exact False.elim (hnd_v.1 hw_mem)
                . exact bne_iff_ne.mpr hvw
              have hadj : adj v w = true := h_clq.2 v hv_prop.1 w hw_prop.1 hne
              exact h_val.2 v w c hadj hc hw_col

theorem pigeonhole_spill_lower_bound
    {n K : Nat} (adj : Fin n -> Fin n -> Bool)
    (S : List (Fin n)) (h_clq : IsClique adj S) (h_gt : K < S.length)
    (color : Fin n -> Option (Fin K)) (spilled : Fin n -> Bool)
    (h_val : ValidColoring adj color spilled) :
    S.length - K <= (S.filter (fun v => spilled v)).length := by
  let U := S.filter (fun v => !(spilled v))
  have hU_nd : U.Nodup := nodup_filter _ h_clq.1
  have hU_unspilled : forall v, Membership.mem U v -> spilled v = false := by
    intro v hv
    have hv' := (List.mem_filter.mp hv).2
    cases hsp : spilled v <;> simp_all
  have hU_some : forall v, Membership.mem U v -> (color v).isSome = true := by
    intro v hv
    exact (h_val.1 v).mp (hU_unspilled v hv)
  have h_cols_len : (U.filterMap color).length = U.length :=
    filterMap_length_eq_of_isSome color U hU_some
  have h_cols_nd : (U.filterMap color).Nodup :=
    filterMap_nodup_clique adj S h_clq color spilled h_val U hU_nd
      (fun v hv => And.intro (List.mem_filter.mp hv).1 (hU_unspilled v hv))
  have hU_le_K : U.length <= K := by
    have h_le_fin : (U.filterMap color).length <= (List.finRange K).length :=
      nodup_subset_length_le (U.filterMap color) (List.finRange K) h_cols_nd
        (fun c _ => List.mem_finRange c)
    rw [h_cols_len, List.length_finRange] at h_le_fin
    exact h_le_fin
  have h_part : S.length = (S.filter (fun v => spilled v)).length + U.length :=
    filter_partition_length spilled S
  omega

def SimplicialWidthLe {n : Nat} (adj : Fin n -> Fin n -> Bool)
    (peo : List (Fin n)) (K : Nat) : Prop :=
  peo.length = n /\ peo.Nodup /\
  forall i : Nat, forall v, peo[i]? = some v ->
    ((peo.take i).filter (fun u => adj u v)).length < K

def firstUnused (K : Nat) (used : List (Fin K)) : Option (Fin K) :=
  (List.finRange K).find? (fun c => !(used.contains c))

theorem firstUnused_some {K : Nat} (used : List (Fin K)) (h_lt : used.length < K) :
    exists c : Fin K, firstUnused K used = some c /\ Not (Membership.mem used c) := by
  by_cases h_all : forall c : Fin K, Membership.mem used c
  . have h_le : (List.finRange K).length <= used.length :=
      nodup_subset_length_le (List.finRange K) used (List.nodup_finRange K) (fun c _ => h_all c)
    rw [List.length_finRange] at h_le
    omega
  . have h_ex : exists c : Fin K, Membership.mem (List.finRange K) c /\ !(used.contains c) = true := by
      apply Classical.byContradiction
      intro h_none
      apply h_all
      intro c
      cases hct : used.contains c
      . exfalso
        apply h_none
        refine Exists.intro c (And.intro (List.mem_finRange c) ?_)
        rw [hct]
        rfl
      . exact List.contains_iff_mem.mp hct
    have h_find_some : (firstUnused K used).isSome = true := by
      cases h_ex with
      | intro c hc =>
          exact List.find?_isSome.mpr (Exists.intro c (And.intro hc.1 hc.2))
    cases h_res : firstUnused K used with
    | none => simp [h_res] at h_find_some
    | some c =>
        refine Exists.intro c (And.intro rfl ?_)
        have h_res' : (List.finRange K).find? (fun x => !(used.contains x)) = some c := h_res
        have hc_ok : (!(used.contains c)) = true :=
          List.find?_some (p := fun x => !(used.contains x)) h_res'
        intro hmem
        have hct : used.contains c = true := List.contains_iff_mem.mpr hmem
        rw [hct] at hc_ok
        cases hc_ok

def colorAlongPeo {n : Nat} (K : Nat) (adj : Fin n -> Fin n -> Bool)
    (peo : List (Fin n)) (m : Nat) : Fin n -> Option (Fin K) :=
  match m with
  | 0 => fun _ => none
  | m' + 1 =>
      let prev := colorAlongPeo K adj peo m'
      match peo[m']? with
      | none => prev
      | some v =>
          let used := (peo.take m').filterMap (fun u => if adj u v then prev u else none)
          match firstUnused K used with
          | none => prev
          | some c => fun w => if w == v then some c else prev w

theorem filterMap_length_le_filter {alpha beta : Type} (p : alpha -> Bool) (f : alpha -> Option beta) :
    forall (L : List alpha),
      (L.filterMap (fun x => if p x then f x else none)).length <= (L.filter p).length
  | [] => Nat.zero_le 0
  | a :: rest => by
      have ih := filterMap_length_le_filter p f rest
      cases hpa : p a
      . simp [hpa, ih]
      . cases hfa : f a <;> simp [hpa, hfa] <;> omega

theorem take_succ_eq_append_elem {alpha : Type} :
    forall (xs : List alpha) (i : Nat) (h : i < xs.length),
      xs.take (i + 1) = xs.take i ++ [xs[i]]
  | [], i, h => by cases h
  | x :: rest, 0, _h => rfl
  | x :: rest, i + 1, h => by
      have ih := take_succ_eq_append_elem rest i (Nat.lt_of_succ_lt_succ h)
      simp only [List.take_succ_cons, List.getElem_cons_succ, List.cons_append, ih]

theorem colorAlongPeo_inv {n : Nat} (K : Nat) (adj : Fin n -> Fin n -> Bool) (peo : List (Fin n))
    (h_sym : forall u v, adj u v = adj v u)
    (h_irrefl : forall v, adj v v = false)
    (h_deg : forall i : Nat, forall v, peo[i]? = some v ->
      ((peo.take i).filter (fun u => adj u v)).length < K) :
    forall m : Nat, m <= peo.length ->
      (forall w, Membership.mem (peo.take m) w <-> (colorAlongPeo K adj peo m w).isSome = true) /\
      (forall u w c, adj u w = true ->
        colorAlongPeo K adj peo m u = some c ->
        colorAlongPeo K adj peo m w = some c -> False) := by
  intro m
  induction m with
  | zero =>
      intro _hm
      refine And.intro ?_ ?_
      . intro w
        simp [colorAlongPeo]
      . intro u w c _ hu _
        simp [colorAlongPeo] at hu
  | succ m' ih =>
      intro hm_le
      have hm'_lt : m' < peo.length := by omega
      have ih' := ih (Nat.le_of_lt hm'_lt)
      have hv_some : peo[m']? = some peo[m'] := List.getElem?_eq_getElem hm'_lt
      let v := peo[m']
      let prev := colorAlongPeo K adj peo m'
      let used := (peo.take m').filterMap (fun u => if adj u v then prev u else none)
      have h_used_len : used.length < K := by
        have h1 : used.length <= ((peo.take m').filter (fun u => adj u v)).length :=
          filterMap_length_le_filter (fun u => adj u v) prev (peo.take m')
        have h2 := h_deg m' v hv_some
        exact Nat.lt_of_le_of_lt h1 h2
      cases firstUnused_some used h_used_len with
      | intro c hc_pair =>
          have hc_eq : firstUnused K used = some c := hc_pair.1
          have hc_notin : Not (Membership.mem used c) := hc_pair.2
          have h_step : colorAlongPeo K adj peo (m' + 1) =
              fun w => if w == v then some c else prev w := by
            funext w
            simp [colorAlongPeo, hv_some, v, prev, used, hc_eq]
          have h_take_succ : peo.take (m' + 1) = peo.take m' ++ [v] :=
            take_succ_eq_append_elem peo m' hm'_lt
          refine And.intro ?_ ?_
          . intro w
            rw [h_step, h_take_succ]
            by_cases hwv : w = v
            . subst hwv
              simp
            . have hne : (w == v) = false := beq_false_of_ne hwv
              simp only [List.mem_append, List.mem_singleton, hwv, or_false, hne, ite_false,
                Bool.false_eq_true]
              exact ih'.1 w
          . intro u w d hadj hu hw
            rw [h_step] at hu hw
            by_cases huv : u = v <;> by_cases hwv : w = v
            . rw [huv, hwv, h_irrefl v] at hadj
              contradiction
            . have heq_uv : (u == v) = true := beq_iff_eq.mpr huv
              have hne_wv : (w == v) = false := beq_false_of_ne hwv
              dsimp only at hu hw
              simp only [heq_uv, ite_true] at hu
              simp only [hne_wv, ite_false, Bool.false_eq_true] at hw
              have hcd : c = d := Option.some.inj hu
              have hwd : prev w = some d := hw
              have hadj_wv : adj w v = true := by rw [h_sym w v, <- huv]; exact hadj
              have hw_mem : Membership.mem (peo.take m') w :=
                (ih'.1 w).mpr (by simp [prev, hwd])
              have hc_mem : Membership.mem used c := by
                refine List.mem_filterMap.mpr (Exists.intro w (And.intro hw_mem ?_))
                simp [hadj_wv, hwd, hcd]
              exact hc_notin hc_mem
            . have heq_wv : (w == v) = true := beq_iff_eq.mpr hwv
              have hne_uv : (u == v) = false := beq_false_of_ne huv
              dsimp only at hu hw
              simp only [hne_uv, ite_false, Bool.false_eq_true] at hu
              simp only [heq_wv, ite_true] at hw
              have hcd : c = d := Option.some.inj hw
              have hud : prev u = some d := hu
              have hadj_uv : adj u v = true := by rw [<- hwv]; exact hadj
              have hu_mem : Membership.mem (peo.take m') u :=
                (ih'.1 u).mpr (by simp [prev, hud])
              have hc_mem : Membership.mem used c := by
                refine List.mem_filterMap.mpr (Exists.intro u (And.intro hu_mem ?_))
                simp [hadj_uv, hud, hcd]
              exact hc_notin hc_mem
            . have hne_uv : (u == v) = false := beq_false_of_ne huv
              have hne_wv : (w == v) = false := beq_false_of_ne hwv
              dsimp only at hu hw
              simp only [hne_uv, ite_false, Bool.false_eq_true] at hu
              simp only [hne_wv, ite_false, Bool.false_eq_true] at hw
              exact ih'.2 u w d hadj hu hw

theorem chordal_simplicial_zero_spill
    {n K : Nat} (adj : Fin n -> Fin n -> Bool) (peo : List (Fin n))
    (h_sym : forall u v, adj u v = adj v u)
    (h_irrefl : forall v, adj v v = false)
    (h_w : SimplicialWidthLe adj peo K) :
    exists color : Fin n -> Option (Fin K),
      ValidColoring adj color (fun _ => false) := by
  have h_all_mem : forall v : Fin n, Membership.mem peo v := by
    intro v
    by_cases hv : Membership.mem peo v
    . exact hv
    . have hnd_ext : (v :: peo).Nodup := List.nodup_cons.mpr (And.intro hv h_w.2.1)
      have h_le : (v :: peo).length <= (List.finRange n).length :=
        nodup_subset_length_le (v :: peo) (List.finRange n) hnd_ext (fun x _ => List.mem_finRange x)
      rw [List.length_cons, h_w.1, List.length_finRange] at h_le
      omega
  have h_inv := colorAlongPeo_inv K adj peo h_sym h_irrefl h_w.2.2 peo.length (Nat.le_refl _)
  refine Exists.intro (colorAlongPeo K adj peo peo.length) (And.intro ?_ h_inv.2)
  intro v
  constructor
  . intro _
    have hmem : Membership.mem (peo.take peo.length) v := by
      rw [List.take_length]
      exact h_all_mem v
    exact (h_inv.1 v).mp hmem
  . intro _
    rfl

theorem pigeonhole_k3_two_regs_knockout :
    Not (exists color : Fin 3 -> Option (Fin 2),
      ValidColoring (fun u v => u != v) color (fun _ => false)) := by
  intro hex
  cases hex with
  | intro color hval =>
      have h_clq : IsClique (fun u v : Fin 3 => u != v) (List.finRange 3) := by
        refine And.intro (List.nodup_finRange 3) ?_
        intro u _ v _ huv
        exact huv
      have h_lb := pigeonhole_spill_lower_bound (n := 3) (K := 2)
        (fun u v => u != v) (List.finRange 3) h_clq (by decide) color (fun _ => false) hval
      have h_len : (List.finRange 3).length = 3 := by decide
      have h_zero : (List.filter (fun _ => false) (List.finRange 3)).length = 0 := by decide
      omega

-- ============================================================================
-- 20. Ershov / Sethi-Ullman Tree-Schedule Minimality & Pure Remat Soundness
-- ============================================================================

inductive ExprTree where
  | leaf (val : Nat)
  | bin (op : Nat -> Nat -> Nat) (l r : ExprTree)

def ershov : ExprTree -> Nat
  | .leaf _ => 1
  | .bin _ l r =>
      let el := ershov l
      let er := ershov r
      if el = er then el + 1 else max el er

def evalTree : ExprTree -> Nat
  | .leaf v => v
  | .bin op l r => op (evalTree l) (evalTree r)

inductive Schedule where
  | evalRightFirst
  | evalLeftFirst
  deriving DecidableEq, Repr

def peakRegs (sched : ExprTree -> Schedule) : ExprTree -> Nat
  | .leaf _ => 1
  | .bin op l r =>
      match sched (.bin op l r) with
      | .evalLeftFirst => max (peakRegs sched l) (1 + peakRegs sched r)
      | .evalRightFirst => max (peakRegs sched r) (1 + peakRegs sched l)

def evalScheduled (sched : ExprTree -> Schedule) : ExprTree -> Nat
  | .leaf v => v
  | .bin op l r =>
      match sched (.bin op l r) with
      | .evalLeftFirst =>
          let lv := evalScheduled sched l
          let rv := evalScheduled sched r
          op lv rv
      | .evalRightFirst =>
          let rv := evalScheduled sched r
          let lv := evalScheduled sched l
          op lv rv

def ershovOptSched : ExprTree -> Schedule
  | .bin _ l r => if ershov l < ershov r then .evalRightFirst else .evalLeftFirst
  | .leaf _ => .evalLeftFirst

theorem ershovOptSched_eval (t : ExprTree) :
    evalScheduled ershovOptSched t = evalTree t := by
  induction t with
  | leaf v => rfl
  | bin op l r ihl ihr =>
      simp only [evalScheduled, evalTree, ershovOptSched]
      by_cases h : ershov l < ershov r
      . simp [h, ihl, ihr]
      . simp [h, ihl, ihr]

theorem ershovOptSched_peak (t : ExprTree) :
    peakRegs ershovOptSched t = ershov t := by
  induction t with
  | leaf v => rfl
  | bin op l r ihl ihr =>
      simp only [peakRegs, ershov, ershovOptSched]
      by_cases h : ershov l < ershov r
      . simp only [h, ite_true]
        rw [ihl, ihr]
        have hnot : Not (ershov l = ershov r) := by omega
        simp only [hnot, ite_false]
        omega
      . simp only [h, ite_false]
        rw [ihl, ihr]
        by_cases heq : ershov l = ershov r
        . simp [heq]
          omega
        . simp [heq]
          omega

theorem ershov_schedule_optimal_and_sound (t : ExprTree) :
    let optSched := ershovOptSched
    evalScheduled optSched t = evalTree t /\
    peakRegs optSched t = ershov t /\
    forall anySched, ershov t <= peakRegs anySched t := by
  refine And.intro (ershovOptSched_eval t) (And.intro (ershovOptSched_peak t) ?_)
  intro anySched
  induction t with
  | leaf v => simp [ershov, peakRegs]
  | bin op l r ihl ihr =>
      simp only [ershov, peakRegs]
      cases h_dir : anySched (.bin op l r)
      . dsimp only
        by_cases heq : ershov l = ershov r <;> simp [heq] <;> omega
      . dsimp only
        by_cases heq : ershov l = ershov r <;> simp [heq] <;> omega

theorem pure_remat_sound (t : ExprTree) (useFn : Nat -> Nat -> Nat) :
    (let v := evalTree t; useFn v v) = useFn (evalTree t) (evalTree t) :=
  rfl

theorem naive_dfs_suboptimal_and_impure_remat_knockout :
    (exists t : ExprTree, peakRegs (fun _ => Schedule.evalLeftFirst) t > ershov t) /\
    Not ((let m1 := applySliceMem (MemSliceToken.mk 1 .mutNoAlias) (fun x => x + 1) (fun _ => 0);
          m1 1 + m1 1) =
         (let m1 := applySliceMem (MemSliceToken.mk 1 .mutNoAlias) (fun x => x + 1) (fun _ => 0);
          let m2 := applySliceMem (MemSliceToken.mk 1 .mutNoAlias) (fun x => x + 1) m1;
          m1 1 + m2 1)) := by
  constructor
  . refine Exists.intro (.bin (fun x y => x + y) (.leaf 1) (.bin (fun x y => x + y) (.leaf 2) (.leaf 3))) ?_
    decide
  . decide

-- ============================================================================
-- 21. Phi[X(sigma)] Operational PhiPlan AST Soundness & Monotonic Dominance
-- ============================================================================

structure CostSummary where
  mc : Nat
  liveGpr : Nat
  deriving DecidableEq, Repr

inductive PhiPlan (State : Type) where
  | globalFused (step : State -> State) (cost : CostSummary)
  | localLeaf (step : State -> State) (cost : CostSummary)
  | localSeq (lhs rhs : PhiPlan State) (boundaryMc : Nat)

def evalPlan {State : Type} : PhiPlan State -> State -> State
  | .globalFused step _ => step
  | .localLeaf step _ => step
  | .localSeq lhs rhs _ => fun st => evalPlan rhs (evalPlan lhs st)

def planCost {State : Type} : PhiPlan State -> Nat
  | .globalFused _ c => c.mc
  | .localLeaf _ c => c.mc
  | .localSeq lhs rhs bMc => planCost lhs + planCost rhs + bMc

def planLiveGpr {State : Type} : PhiPlan State -> Nat
  | .globalFused _ c => c.liveGpr
  | .localLeaf _ c => c.liveGpr
  | .localSeq lhs rhs _ => max (planLiveGpr lhs) (planLiveGpr rhs)

def composeLocal {State : Type} (a b : PhiPlan State) (boundaryMc : Nat) : PhiPlan State :=
  .localSeq a b boundaryMc

def phiSelect {State : Type} (g l : PhiPlan State) (maxGpr : Nat) : PhiPlan State :=
  if planLiveGpr g <= maxGpr && planCost g <= planCost l then g else l

theorem phi_semantic_and_cost_dominance
    {State : Type} (g l : PhiPlan State) (evalSpec : State -> State) (maxGpr : Nat)
    (hg : forall st, evalPlan g st = evalSpec st)
    (hl : forall st, evalPlan l st = evalSpec st) :
    (forall st, evalPlan (phiSelect g l maxGpr) st = evalSpec st) /\
    planCost (phiSelect g l maxGpr) <= planCost l /\
    (planLiveGpr g <= maxGpr -> planCost (phiSelect g l maxGpr) <= planCost g) := by
  refine And.intro ?_ (And.intro ?_ ?_)
  . intro st
    simp only [phiSelect]
    by_cases h : planLiveGpr g <= maxGpr && planCost g <= planCost l
    . simp [h, hg st]
    . simp [h, hl st]
  . simp only [phiSelect]
    by_cases h : planLiveGpr g <= maxGpr && planCost g <= planCost l
    . simp only [h, ite_true]
      exact decide_eq_true_iff.mp (Bool.and_eq_true _ _ |>.mp h).2
    . simp [h]
  . intro h_gpr
    simp only [phiSelect]
    by_cases h_cost : planCost g <= planCost l
    . have h_both : (planLiveGpr g <= maxGpr && planCost g <= planCost l) = true := by
        simp [h_gpr, h_cost]
      simp [h_both]
    . have h_both : (planLiveGpr g <= maxGpr && planCost g <= planCost l) = false := by
        simp [h_cost]
      simp [h_both]
      omega

theorem phi_compose_assoc
    {State : Type} (a b c : PhiPlan State) (b1 b2 : Nat) :
    planCost (composeLocal (composeLocal a b b1) c b2) =
      planCost (composeLocal a (composeLocal b c b2) b1) /\
    planLiveGpr (composeLocal (composeLocal a b b1) c b2) =
      planLiveGpr (composeLocal a (composeLocal b c b2) b1) /\
    (forall st, evalPlan (composeLocal (composeLocal a b b1) c b2) st =
      evalPlan (composeLocal a (composeLocal b c b2) b1) st) := by
  refine And.intro ?_ (And.intro ?_ ?_)
  . simp [composeLocal, planCost]
    omega
  . simp [composeLocal, planLiveGpr]
  . intro st
    rfl

theorem phi_fused_spill_guard_sound
    {State : Type} (g l : PhiPlan State) (maxGpr : Nat)
    (h_over : maxGpr < planLiveGpr g) :
    phiSelect g l maxGpr = l := by
  have h_not : Not (planLiveGpr g <= maxGpr) := by omega
  simp [phiSelect, h_not]

theorem unchecked_fusion_regression_knockout :
    let gOver : PhiPlan Nat := .globalFused (fun x => x + 1) { mc := 25, liveGpr := 15 }
    let lGood : PhiPlan Nat := .localLeaf (fun x => x + 1) { mc := 20, liveGpr := 10 }
    let gWrong : PhiPlan Nat := .globalFused (fun x => x + 99) { mc := 1, liveGpr := 4 }
    phiSelect gOver lGood 14 = lGood /\
    planCost (phiSelect gOver lGood 14) < planCost gOver /\
    planLiveGpr (phiSelect gOver lGood 14) <= 14 /\
    Not (planLiveGpr gOver <= 14) /\
    Not (evalPlan gWrong 0 = (fun x => x + 1) 0) := by
  refine And.intro rfl (And.intro (by decide) (And.intro (by decide) (And.intro (by decide) (by decide))))

end ZeroAxioms
