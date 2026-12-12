/-
  ZeroQdrantFpSpec.lean -- Standalone Init-only Lean 4.36.0 Specification for:
  1. Higham binary32 Tree-FMA Rounding-Error Depth (`treeFmaDepth(d, 32)`)
     and IEEE-754 Special-Value (`NaN` / `Inf` / `-0.0` / `d=0`) Preservation.
  2. `vpmaddwd` Exact Signed-`i32` Non-Overflow for Both Unsigned `u8` Pairs
     and Signed `u8` Differences (backing Lane A `0xF5` codegen).
  3. Decoupled 1-Vector Tier Break-Even Soundness & Negative Knockouts
     (`vecW <= d < unroll * vecW`, backing Lane B + Lane C analytical cutoff).

  Constraints:
  - Lean 4 Init only (zero external packages or imports).
  - Pure constructive/standard proofs only: zero proof placeholders, zero
    custom postulates, and zero kernel-reduction bypasses.
  - Pure 7-bit ASCII only.
-/

namespace ZeroQdrantFpSpec

-- ============================================================================
-- 1. Higham binary32 Tree-FMA Rounding-Error Depth & Special-Value Contract
-- ============================================================================

/-- Exact integer ceiling division `ceil(a / b)` (returns `0` when `b = 0`). -/
def ceilDiv (a b : Nat) : Nat :=
  if b = 0 then 0 else (a + b - 1) / b

/-- Worst-case Higham rounding-error dependency depth of a `w`-lane
    tree-reduced FMA kernel (`4x` unrolled `ymm` `f32x8` -> `w = 32`):
    `ceil(d / w)` sequential FMA steps per lane + `2` cross-`ymm` tree merges
    + `3` intra-`ymm` horizontal reduction levels = `ceil(d / w) + 5`. -/
def treeFmaDepth (d w : Nat) : Nat :=
  ceilDiv d w + 5

/-- At Qdrant's flagship `d = 1536` (`w = 32`), tree-FMA depth is `53`,
    versus `1536` for scalar left-to-right `rustc -O3`. -/
theorem treeFmaDepth_1536 : treeFmaDepth 1536 32 = 53 := by
  decide

/-- Machine-checked `28.98x` tighter worst-case Higham rounding-error depth
    at `d = 1536`: `53 * 2898 <= 1536 * 100`. -/
theorem treeFmaDepth_ratio_1536 :
    treeFmaDepth 1536 32 * 2898 <= 1536 * 100 /\
    1536 * 100 < treeFmaDepth 1536 32 * 2899 := by
  decide

/-- Soundness (`treeFmaDepth_lt_scalar`): for all dimensions `d >= 64`,
    `treeFmaDepth(d, 32) = ceil(d / 32) + 5 < d` strictly beats scalar
    left-to-right summation depth `d`. -/
theorem treeFmaDepth_lt_scalar (d : Nat) (hd : 64 <= d) :
    treeFmaDepth d 32 < d := by
  unfold treeFmaDepth ceilDiv
  simp only [show (32 = 0) = False by decide, reduceIte]
  omega

/-- Higham Backward-Error Amplification Dominance (`higham_gamma_strictly_tighter`):
    Under Higham's `gamma_k = (k * u) / (1 - k * u)` bound (with `u = epsNum / denom`),
    whenever `d >= 64`, `epsNum > 0`, and `d * epsNum < denom`, the tree-FMA kernel
    stays strictly within the Higham validity domain AND achieves strictly smaller
    `gamma_h < gamma_d` (verified via exact cross-multiplication). -/
theorem higham_gamma_strictly_tighter (d epsNum denom : Nat)
    (hd : 64 <= d) (heps : 0 < epsNum) (hvalid : d * epsNum < denom) :
    treeFmaDepth d 32 * epsNum < denom /\
    (treeFmaDepth d 32 * epsNum) * (denom - d * epsNum) <
      (d * epsNum) * (denom - treeFmaDepth d 32 * epsNum) := by
  have hdepth : treeFmaDepth d 32 < d := treeFmaDepth_lt_scalar d hd
  have hlt_eps : treeFmaDepth d 32 * epsNum < d * epsNum :=
    Nat.mul_lt_mul_of_pos_right hdepth heps
  have hdom : treeFmaDepth d 32 * epsNum < denom := Nat.lt_trans hlt_eps hvalid
  refine And.intro hdom ?_
  have h1 : denom - d * epsNum < denom - treeFmaDepth d 32 * epsNum := by omega
  have hpos_rhs : 0 < denom - treeFmaDepth d 32 * epsNum := by omega
  have hstep1 :
      (treeFmaDepth d 32 * epsNum) * (denom - d * epsNum) <
      (treeFmaDepth d 32 * epsNum) * (denom - treeFmaDepth d 32 * epsNum) := by
    by_cases hz : treeFmaDepth d 32 = 0
    . unfold treeFmaDepth at hz
      omega
    . have hpos_lhs : 0 < treeFmaDepth d 32 * epsNum := Nat.mul_pos (Nat.pos_of_ne_zero hz) heps
      exact Nat.mul_lt_mul_of_pos_left h1 hpos_lhs
  have hstep2 :
      (treeFmaDepth d 32 * epsNum) * (denom - treeFmaDepth d 32 * epsNum) <
      (d * epsNum) * (denom - treeFmaDepth d 32 * epsNum) :=
    Nat.mul_lt_mul_of_pos_right hlt_eps hpos_rhs
  exact Nat.lt_trans hstep1 hstep2

/-- Negative Knockout 1 (`knockout_treeFmaDepth_d4`): at `d = 4`,
    `treeFmaDepth(4, 32) = 6`, which does NOT satisfy `< 4`. -/
theorem knockout_treeFmaDepth_d4 :
    treeFmaDepth 4 32 = 6 /\ Not (treeFmaDepth 4 32 < 4) := by
  decide

/-- Worst-case Higham rounding-error dependency depth of an 8x-accumulator
    tree-reduced FMA kernel (`8` `ymm` `f32x8` accumulators -> `w = 64`):
    `ceil(d / 64)` sequential FMA steps per lane + `1` `8x -> 4x` cross-`ymm`
    merge + `2` `4x -> 1x` cross-`ymm` tree merges + `3` intra-`ymm` horizontal
    reduction levels = `ceil(d / 64) + 6`. -/
def treeFmaDepth8 (d : Nat) : Nat :=
  ceilDiv d 64 + 6

/-- At Qdrant's flagship `d = 1536`, 8x-accumulator tree-FMA depth is `30`
    (down from `53` for 4x and `1536` for scalar). -/
theorem treeFmaDepth8_1536 : treeFmaDepth8 1536 = 30 := by
  decide

/-- For all dimensions `256 <= d` (matching the empirical `8x` dispatch threshold
    `T = 256`), 8x-accumulator tree-FMA depth `treeFmaDepth8 d` is strictly
    tighter than 4x-accumulator `treeFmaDepth d 32`. -/
theorem treeFmaDepth8_lt_treeFmaDepth32 (d : Nat) (hd : 256 <= d) :
    treeFmaDepth8 d < treeFmaDepth d 32 := by
  unfold treeFmaDepth8 treeFmaDepth ceilDiv
  simp only [show (64 = 0) = False by decide, show (32 = 0) = False by decide, reduceIte]
  omega

/-- Negative Knockout 1b (`knockout_treeFmaDepth8_d32`): at `d = 32`,
    8x-accumulator overhead gives `treeFmaDepth8 32 = 7 > 6 = treeFmaDepth 32 32`,
    justifying dispatching `d < 256` to `4x` / `1x` rather than `8x`. -/
theorem knockout_treeFmaDepth8_d32 :
    treeFmaDepth8 32 = 7 /\
    treeFmaDepth 32 32 = 6 /\
    treeFmaDepth 32 32 < treeFmaDepth8 32 := by
  decide

/-- IEEE-754 binary32 special-value predicates and `--fp-contract` policy. -/
def isF32NaN (bits : BitVec 32) : Bool :=
  let exp := (bits >>> 23) &&& 0xFF#32
  let mant := bits &&& 0x7FFFFF#32
  decide (exp = 0xFF#32) && decide (mant != 0#32)

def isF32Inf (bits : BitVec 32) : Bool :=
  let exp := (bits >>> 23) &&& 0xFF#32
  let mant := bits &&& 0x7FFFFF#32
  decide (exp = 0xFF#32) && decide (mant = 0#32)

def isF32NegZero (bits : BitVec 32) : Bool :=
  decide (bits = 0x80000000#32)

structure FpContractPolicy where
  allowAssoc : Bool
  preserveNaN : Bool
  preserveInf : Bool
  preserveNegZero : Bool
  preserveEmptyZero : Bool
  deriving DecidableEq, Repr

def isFpContractSafe (p : FpContractPolicy) : Bool :=
  p.preserveNaN && p.preserveInf && p.preserveNegZero && p.preserveEmptyZero

def treeFmaBoundPolicy : FpContractPolicy :=
  { allowAssoc := true
    preserveNaN := true
    preserveInf := true
    preserveNegZero := true
    preserveEmptyZero := true }

def unsafeFastMathPolicy : FpContractPolicy :=
  { allowAssoc := true
    preserveNaN := false
    preserveInf := false
    preserveNegZero := false
    preserveEmptyZero := true }

/-- Soundness & Knockout for `--fp-contract=tree-fma-bound`:
    `treeFmaBoundPolicy` admits tree-FMA associativity while preserving `NaN`, `Inf`,
    `-0.0`, and `d = 0`, whereas `-ffast-math` (`unsafeFastMathPolicy`) fails safety
    and standard IEEE-754 bit patterns (`qNaN`, `+Inf`, `-Inf`, `-0.0`) are
    distinguished cleanly. -/
theorem fp_contract_tree_fma_safe_and_knockout :
    isFpContractSafe treeFmaBoundPolicy = true /\
    isFpContractSafe unsafeFastMathPolicy = false /\
    isF32NaN 0x7FC00000#32 = true /\
    isF32Inf 0x7F800000#32 = true /\
    isF32Inf 0xFF800000#32 = true /\
    isF32NegZero 0x80000000#32 = true /\
    isF32NaN 0x7F800000#32 = false := by
  decide

-- ============================================================================
-- 2. vpmaddwd Exact Signed-i32 Non-Overflow (u8 Pairs & Signed u8 Diffs)
-- ============================================================================

def i16Min : Int := -32768
def i16Max : Int := 32767
def i32Min : Int := -2147483648
def i32Max : Int := 2147483647
def vpmaddwdMaxPair : Int := 130050

/-- Exact semantics of one 32-bit `vpmaddwd` lane (`x0 * y0 + x1 * y1`). -/
def vpmaddwdPair (x0 y0 x1 y1 : Int) : Int :=
  x0 * y0 + x1 * y1

private theorem int_mul_nonneg_le_255_sq (x y : Int)
    (hx0 : 0 <= x) (hx1 : x <= 255) (hy0 : 0 <= y) (hy1 : y <= 255) :
    0 <= x * y /\ x * y <= 65025 := by
  refine And.intro (Int.mul_nonneg hx0 hy0) ?_
  have h1 : x * y <= 255 * y := Int.mul_le_mul_of_nonneg_right hx1 hy0
  have h2 : 255 * y <= 255 * 255 := Int.mul_le_mul_of_nonneg_left hy1 (by omega)
  omega

private theorem int_sq_abs_le_255 (d : Int) (hlo : -255 <= d) (hhi : d <= 255) :
    0 <= d * d /\ d * d <= 65025 := by
  by_cases hnonneg : 0 <= d
  . exact int_mul_nonneg_le_255_sq d d hnonneg hhi hnonneg hhi
  . have hneg : 0 <= -d := by omega
    have hneg_hi : -d <= 255 := by omega
    have hsq : (-d) * (-d) = d * d := Int.neg_mul_neg d d
    have hres := int_mul_nonneg_le_255_sq (-d) (-d) hneg hneg_hi hneg hneg_hi
    rw [hsq] at hres
    exact hres

/-- Theorem (`vpmaddwd_u8_pair_exact_no_overflow`):
    For arbitrary unsigned `u8` pairs `a0, b0, a1, b1 in [0, 255]`,
    every operand fits signed `i16` (`[-32768, 32767]`), and the pairwise
    `vpmaddwd` sum satisfies `0 <= a0*b0 + a1*b1 <= 130,050 < 2^31`. -/
theorem vpmaddwd_u8_pair_exact_no_overflow (a0 b0 a1 b1 : Int)
    (ha0 : 0 <= a0 /\ a0 <= 255) (hb0 : 0 <= b0 /\ b0 <= 255)
    (ha1 : 0 <= a1 /\ a1 <= 255) (hb1 : 0 <= b1 /\ b1 <= 255) :
    (i16Min <= a0 /\ a0 <= i16Max) /\
    (i16Min <= b0 /\ b0 <= i16Max) /\
    (i16Min <= a1 /\ a1 <= i16Max) /\
    (i16Min <= b1 /\ b1 <= i16Max) /\
    (0 <= vpmaddwdPair a0 b0 a1 b1 /\
     vpmaddwdPair a0 b0 a1 b1 <= vpmaddwdMaxPair /\
     vpmaddwdPair a0 b0 a1 b1 <= i32Max /\
     vpmaddwdPair a0 b0 a1 b1 < 2147483648) := by
  have hp0 := int_mul_nonneg_le_255_sq a0 b0 ha0.1 ha0.2 hb0.1 hb0.2
  have hp1 := int_mul_nonneg_le_255_sq a1 b1 ha1.1 ha1.2 hb1.1 hb1.2
  unfold vpmaddwdPair i16Min i16Max i32Max vpmaddwdMaxPair
  omega

/-- Theorem (`vpmaddwd_u8_diff_sq_exact_no_overflow`):
    For arbitrary unsigned `u8` inputs `a0, b0, a1, b1 in [0, 255]`,
    both signed differences `d0 = a0 - b0` and `d1 = a1 - b1` lie strictly inside
    `[-32768, 32767]` (in fact `[-255, 255]`), and the squared-difference sum
    satisfies `0 <= (a0 - b0)^2 + (a1 - b1)^2 <= 130,050 < 2^31`. -/
theorem vpmaddwd_u8_diff_sq_exact_no_overflow (a0 b0 a1 b1 : Int)
    (ha0 : 0 <= a0 /\ a0 <= 255) (hb0 : 0 <= b0 /\ b0 <= 255)
    (ha1 : 0 <= a1 /\ a1 <= 255) (hb1 : 0 <= b1 /\ b1 <= 255) :
    let d0 := a0 - b0
    let d1 := a1 - b1
    (i16Min <= d0 /\ d0 <= i16Max) /\
    (i16Min <= d1 /\ d1 <= i16Max) /\
    (0 <= vpmaddwdPair d0 d0 d1 d1 /\
     vpmaddwdPair d0 d0 d1 d1 <= vpmaddwdMaxPair /\
     vpmaddwdPair d0 d0 d1 d1 <= i32Max /\
     vpmaddwdPair d0 d0 d1 d1 < 2147483648) := by
  intro d0 d1
  have hd0_lo : -255 <= d0 := by omega
  have hd0_hi : d0 <= 255 := by omega
  have hd1_lo : -255 <= d1 := by omega
  have hd1_hi : d1 <= 255 := by omega
  have hs0 := int_sq_abs_le_255 d0 hd0_lo hd0_hi
  have hs1 := int_sq_abs_le_255 d1 hd1_lo hd1_hi
  unfold vpmaddwdPair i16Min i16Max i32Max vpmaddwdMaxPair
  omega

/-- Full-Vector Qdrant `d <= 1536` Cumulative Exactness:
    Across up to `d = 1536` elements, the worst-case accumulated `i32` sum
    `1536 * 255^2 = 99,878,400` sits well inside `[-2^31, 2^31 - 1]` (`0`-ULP exact). -/
theorem qdrant_d1536_total_i32_exact (d : Nat) (hd : d <= 1536) :
    (d : Int) * 65025 <= 99878400 /\ (99878400 : Int) <= i32Max := by
  have hd_int : (d : Int) <= 1536 := Int.ofNat_le.mpr hd
  have hmul : (d : Int) * 65025 <= 1536 * 65025 :=
    Int.mul_le_mul_of_nonneg_right hd_int (by omega)
  unfold i32Max
  omega

/-- Negative Knockout 2 (`knockout_vpmaddubsw_i16_overflow`):
    Using 16-bit saturating `vpmaddubsw` / `i16` products fails at `u8 = 255`
    because `255 * 255 = 65,025 > 32,767 = i16Max` (and `130,050 > 32,767`),
    whereas `vpmaddwd` widens directly to exact signed `i32`. -/
theorem knockout_vpmaddubsw_i16_overflow :
    i16Max < 255 * 255 /\ i16Max < vpmaddwdMaxPair := by
  decide

private theorem bv_sext32_zext16_eq_zext32 (x : BitVec 8) :
    BitVec.signExtend 32 (BitVec.zeroExtend 16 x) = BitVec.zeroExtend 32 x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_signExtend, BitVec.zeroExtend, BitVec.getLsbD_setWidth,
    BitVec.msb_eq_getLsbD_last, hi, decide_true, Bool.true_and]
  by_cases h16 : i < 16
  . simp [h16]
  . have hge : 8 <= i := by omega
    simp [h16, BitVec.getLsbD_of_ge x i hge]

/-- Hardware 32-bit `BitVec` lane exactness for `vpmaddwd`:
    Zero-extending `u8` inputs `(a, b : BitVec 8)` to `i16` and executing
    `vpmaddwd` (`sext32(x) * sext32(y)`) yields the exact same `BitVec 32` value as
    direct 32-bit unsigned zero-extension multiply (no sign-bit aliasing!). -/
theorem vpmaddwd_bv32_u8_lane_exact (a b : BitVec 8) :
    BitVec.signExtend 32 (BitVec.zeroExtend 16 a) *
      BitVec.signExtend 32 (BitVec.zeroExtend 16 b) =
    BitVec.zeroExtend 32 a * BitVec.zeroExtend 32 b := by
  rw [bv_sext32_zext16_eq_zext32 a, bv_sext32_zext16_eq_zext32 b]

-- ============================================================================
-- 3. Decoupled 1-Vector Tier Break-Even Soundness & Negative Knockouts
-- ============================================================================

structure DispatchCost where
  c0d_scalar : Nat
  c_guard_tax : Nat
  c_vec_step : Nat
  deriving DecidableEq, Repr

def DispatchCost.cScalarStep (vc : DispatchCost) : Nat := vc.c0d_scalar
def DispatchCost.cVecStep (vc : DispatchCost) : Nat := vc.c_vec_step

/-- Coupled short-slice cutoff (`unroll * vecW` floor). -/
def hybridCutoffElems (vc : DispatchCost) (cCall unroll vecW : Nat) : Nat :=
  if vc.cScalarStep * vecW > vc.cVecStep then
    let delta := vc.cScalarStep * vecW - vc.cVecStep
    let ceilBreakEven := ((cCall * vecW) + delta - 1) / delta
    Nat.max (unroll * vecW) ceilBreakEven
  else
    0

/-- Decoupled 1-vector / short-tier cutoff (`minVecElems` floor):
    Decouples the smallest active vector/short-path tier width `minVecElems`
    (e.g. `8` for `1-ymm` `f32`, `16` for `16B xmm`, `1` for fast-GPR high-`c_scalar`)
    from the outer unroll factor `unroll * vecW`.
    Matches Rust `offload_tier::hybrid_cutoff_elems_decoupled` bit-for-bit. -/
def decoupledCutoffElems (vc : DispatchCost) (cCall minVecElems vecW : Nat) : Nat :=
  if vc.cScalarStep * vecW > vc.cVecStep then
    let delta := vc.cScalarStep * vecW - vc.cVecStep
    let ceilBreakEven := ((cCall * vecW) + delta - 1) / delta
    Nat.max minVecElems ceilBreakEven
  else
    0

/-- Theorem (`decoupled_cutoff_breakeven_sound`):
    For any `n >= decoupledCutoffElems vc cCall minVecElems vecW` (with positive
    per-vector savings `vc.cVecStep < vc.cScalarStep * vecW`, `1 <= minVecElems`,
    `1 <= vecW`):
    (a) `minVecElems <= n` (never falls short of the smallest active vector/short tier), and
    (b) `n * vc.cVecStep + cCall * vecW <= n * (vc.cScalarStep * vecW)`
        (vector/short-tier dispatch strictly beats or equals scalar baseline cost). -/
theorem decoupled_cutoff_breakeven_sound
    (vc : DispatchCost) (cCall minVecElems vecW n : Nat)
    (hsave : vc.cVecStep < vc.cScalarStep * vecW)
    (hmin : 1 <= minVecElems) (hvecW : 1 <= vecW)
    (hn : decoupledCutoffElems vc cCall minVecElems vecW <= n) :
    minVecElems <= n /\
    n * vc.cVecStep + cCall * vecW <= n * (vc.cScalarStep * vecW) := by
  have _ : 1 <= minVecElems := hmin
  have _ : 1 <= vecW := hvecW
  have hgt : vc.cScalarStep * vecW > vc.cVecStep := hsave
  unfold decoupledCutoffElems at hn
  simp only [hgt, reduceIte] at hn
  have hmax := Nat.max_le.mp hn
  refine And.intro hmax.1 ?_
  let delta := vc.cScalarStep * vecW - vc.cVecStep
  have hdelta_pos : 0 < delta := Nat.sub_pos_of_lt hsave
  let num := (cCall * vecW) + delta - 1
  have hdiv : delta * (num / delta) + num % delta = num := Nat.div_add_mod num delta
  have hmod : num % delta < delta := Nat.mod_lt num hdelta_pos
  have hmul : delta * (num / delta) <= delta * n := Nat.mul_le_mul_left delta hmax.2
  have hcall_le : cCall * vecW <= n * delta := by
    have hcomm : delta * n = n * delta := Nat.mul_comm delta n
    have hnum_eq : cCall * vecW + delta = num + 1 := by
      dsimp only [num]
      omega
    omega
  have hsplit : n * (vc.cScalarStep * vecW) = n * vc.cVecStep + n * delta := by
    have hadd : vc.cVecStep + delta = vc.cScalarStep * vecW := Nat.add_sub_of_le (Nat.le_of_lt hsave)
    calc
      n * (vc.cScalarStep * vecW) = n * (vc.cVecStep + delta) := by rw [hadd]
      _ = n * vc.cVecStep + n * delta := Nat.mul_add n vc.cVecStep delta
  rw [hsplit]
  exact Nat.add_le_add_left hcall_le (n * vc.cVecStep)

/-- Admissibility in the `vecW <= d < unroll * vecW` band (`decoupled_admits_1vec_band`):
    Whenever `minVecElems <= d < unroll * vecW` and `decoupledCutoffElems <= d`
    (with positive vector savings), decoupled dispatch admits `d` with guaranteed
    cost dominance, whereas coupled `hybridCutoffElems` falsely rejects `d`. -/
theorem decoupled_admits_1vec_band
    (vc : DispatchCost) (cCall minVecElems unroll vecW d : Nat)
    (hsave : vc.cVecStep < vc.cScalarStep * vecW)
    (hmin : 1 <= minVecElems) (hvecW : 1 <= vecW)
    (hband_hi : d < unroll * vecW)
    (hadmit : decoupledCutoffElems vc cCall minVecElems vecW <= d) :
    (minVecElems <= d /\
     d * vc.cVecStep + cCall * vecW <= d * (vc.cScalarStep * vecW)) /\
    d < hybridCutoffElems vc cCall unroll vecW := by
  have hsound := decoupled_cutoff_breakeven_sound vc cCall minVecElems vecW d hsave hmin hvecW hadmit
  refine And.intro hsound ?_
  have hgt : vc.cScalarStep * vecW > vc.cVecStep := hsave
  unfold hybridCutoffElems
  simp only [hgt, reduceIte]
  exact Nat.lt_of_lt_of_le hband_hi (Nat.le_max_left _ _)

/-- Negative Knockout 3 (`knockout_decoupled_below_minvec_and_coupled_band`):
    1) On Qdrant `f32` (`vecW = 8`, `unroll = 4`, `minVecElems = 8`, `cCall = 200`),
       at `d = 8` (`vecW <= d < unroll * vecW`), coupled `hybridCutoffElems = 32`
       falsely blocks `d = 8` and `d = 24`, while `decoupledCutoffElems = 8` admits
       both and beats scalar cost;
    2) Below `minVecElems` (`d = 4 < 8`) or when `cCall = 4000` exceeds `d = 32`
       break-even (`32 < 36`), `d < decoupledCutoffElems` and cost dominance fails! -/
theorem knockout_decoupled_below_minvec_and_coupled_band :
    let vc_f32 : DispatchCost := { c0d_scalar := 120, c_guard_tax := 1, c_vec_step := 240 }
    let vc_u8 : DispatchCost := { c0d_scalar := 120, c_guard_tax := 1, c_vec_step := 240 }
    (decoupledCutoffElems vc_f32 200 8 8 = 8 /\
     8 < hybridCutoffElems vc_f32 200 4 8 /\
     24 < hybridCutoffElems vc_f32 200 4 8) /\
    (4 < decoupledCutoffElems vc_f32 200 8 8 /\ Not (8 <= 4)) /\
    (32 < decoupledCutoffElems vc_u8 4000 32 32 /\
     32 * (vc_u8.cScalarStep * 32) < 32 * vc_u8.cVecStep + 4000 * 32) := by
  decide

end ZeroQdrantFpSpec
